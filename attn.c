#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

enum {
	KVCHUNK  = 256,
	MAXATTNQ = 144,
};

typedef struct AttnCtx AttnCtx;
struct AttnCtx {
	AISession *s;
	AIRunState *st;
	LayerWeights *lw;
	Tensor *kcache;
	Tensor *vcache;
	ThreadBounds *b;
	vlong loff;
	vlong qdim;
	vlong kvdim;
	vlong slotstride;
	int nheads;
	int nkvheads;
	int gqa;
	int headsize;
	int fidx;
	int ismtp;
	int hasidx;
	int tid;
	int nactive;
	int *sense;
};

typedef struct GdnCtx GdnCtx;
struct GdnCtx {
	AISession *s;
	AIRunState *st;
	LayerWeights *lw;
	ThreadBounds *b;
	int lidx;
	int tid;
	int nactive;
	int *sense;
	int convdim;
	int valdim;
	int keydim;
	int nvheads;
	int dv;
	int r;
	int fuseyq8;
	float qscale;
};

static const u32int kvrhtmask[8] = {
	0xe31cf92bU, 0x35f576a4U, 0x5e8bfeb2U, 0xfd215dc0U,
	0x1387b6baU, 0xae64446bU, 0x79a83d7cU, 0xa1f80fbbU,
};

static const float kv4thresh[7] = {
	0.25822166f, 0.52240372f, 0.79954982f, 1.09928584f,
	1.43713880f, 1.84353185f, 2.40080333f,
};

static void
kvwht(float *x, int n)
{
	int h, i, j;

	for(h = 1; h < n; h <<= 1){
		for(i = 0; i < n; i += (h << 1)){
			for(j = i; j < i + h; j++){
				float u = x[j];
				float v = x[j + h];
				x[j] = u + v;
				x[j + h] = u - v;
			}
		}
	}
}

static void
kvrhtfwd(float *x, int n)
{
	float invsq = 1.0f / (float)sqrt((double)n);
	int i;

	for(i = 0; i < n; i++)
		if((kvrhtmask[i >> 5] >> (i & 31)) & 1U)
			x[i] = -x[i];
	kvwht(x, n);
	for(i = 0; i < n; i++)
		x[i] *= invsq;
}

static void
kvrhtinv(float *x, int n)
{
	float invsq = 1.0f / (float)sqrt((double)n);
	int i;

	/* Inverse of H_d * diag(s) / sqrt(d) is diag(s) * H_d / sqrt(d). */
	kvwht(x, n);
	for(i = 0; i < n; i++){
		float s = ((kvrhtmask[i >> 5] >> (i & 31)) & 1U) ? -invsq : invsq;
		x[i] *= s;
	}
}

static void
kvquantk(uchar *dst, float *src, int dhead)
{
	float tmp[256], amax = 0.0f, scale, invs;
	schar *kd;
	int i;

	memmove(tmp, src, (ulong)dhead * sizeof(float));
	kvrhtfwd(tmp, dhead);
	for(i = 0; i < dhead; i++){
		float av = (tmp[i] < 0.0f) ? -tmp[i] : tmp[i];
		if(av > amax)
			amax = av;
	}
	scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
	invs = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
	memmove(dst, &scale, 4);
	kd = (schar*)(dst + 4);
	for(i = 0; i < dhead; i++){
		float v = tmp[i] * invs;
		int q = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
		if(q > 127)
			q = 127;
		if(q < -127)
			q = -127;
		kd[i] = (schar)q;
	}
}

static void
kvquantv(uchar *dst, float *src, int dhead)
{
	float tmp[256], n2 = 0.0f, rms, invrms, num = 0.0f, den = 0.0f, vscale;
	uchar code[256];
	int i, b, j, nblk = dhead >> 5;

	memmove(tmp, src, (ulong)dhead * sizeof(float));
	kvrhtfwd(tmp, dhead);
	for(i = 0; i < dhead; i++)
		n2 += tmp[i] * tmp[i];
	rms = (float)sqrt((double)(n2 / dhead));
	if(rms <= 0.0f){
		vscale = 0.0f;
		memmove(dst, &vscale, 4);
		memset(dst + 4, 0, (ulong)(dhead >> 1));
		return;
	}
	invrms = 1.0f / rms;
	for(i = 0; i < dhead; i++){
		float v = tmp[i], av = (v < 0.0f ? -v : v) * invrms, cv;
		int m = (av > kv4thresh[0]) + (av > kv4thresh[1]) + (av > kv4thresh[2])
			+ (av > kv4thresh[3]) + (av > kv4thresh[4]) + (av > kv4thresh[5]) + (av > kv4thresh[6]);
		uchar c = (uchar)(m | (v < 0.0f ? 8 : 0));
		cv = kv4lut[c];
		num += v * cv;
		den += cv * cv;
		code[i] = c;
	}
	vscale = (den > 0.0f) ? (num / den) : 0.0f;
	memmove(dst, &vscale, 4);
	for(b = 0; b < nblk; b++){
		for(j = 0; j < 16; j++)
			dst[4 + b * 16 + j] = (uchar)(code[b * 32 + j] | (code[b * 32 + j + 16] << 4));
	}
}

static void
headnormbiasrope(Tensor *ht, Tensor *bmat, Tensor *normmat, int h, int headsize, int ropedim,
	float eps, float *cosp, float *sinp)
{
	Tensor rot;

	if(bmat->data != nil){
		Tensor bt = tensorslicevec(bmat, h * headsize, headsize);
		vecadd(ht, &bt);
	}
	if(normmat->data != nil){
		int off = (normmat->rows * normmat->cols == headsize) ? 0 : h * headsize;
		Tensor nt = tensorslicevec(normmat, off, headsize);
		float ss = vecsumsq(ht);
		float scale = 1.0f / (float)sqrt((double)(ss / headsize) + eps);
		rmsnorm(ht, ht, &nt, scale);
	}
	rot = tensorvec(ht->data, F32, ropedim);
	kernels.rope(&rot, cosp, sinp);
}

static void
projshard(Tensor *w, Tensor *dst, int r0, int r1, vlong stride, Tensor *in, vlong dim,
	int actkind, void **acts, int tid, uvlong *metric)
{
	Tensor wslice;
	uvlong c0;

	if(r1 <= r0)
		return;
	cycles(&c0);
	wslice = tensorshard(w, tid, r0, r1);
	matmuldispatch(&wslice, dst, r0, stride, in, dim, actkind, acts);
	if(metric != nil)
		cycleadd(metric, c0);
}

static void
attnprojkv(AttnCtx *c, int actkind, void **acts)
{
	vlong dim = c->s->ai->dmodel;
	ThreadBounds *b = c->b;
	Tensor v, bv;
	uvlong c0;
	int t;

	if(b->kv1 <= b->kv0)
		return;
	projshard(&c->lw->wk, &c->st->k, b->kv0, b->kv1, c->kvdim, &c->st->xb, dim, actkind, acts,
		c->tid, &pool.metrics[c->tid].cyclesk);
	projshard(&c->lw->wv, &c->st->v, b->kv0, b->kv1, c->kvdim, &c->st->xb, dim, actkind, acts,
		c->tid, &pool.metrics[c->tid].cyclesv);

	if(c->lw->bv.data != nil){
		cycles(&c0);
		bv = tensorslicevec(&c->lw->bv, b->kv0, b->kv1 - b->kv0);
		for(t = 0; t < pool.ntokens; t++){
			v = tensorsliceoffset(&c->st->v, (vlong)t * c->kvdim + b->kv0, b->kv1 - b->kv0);
			vecadd(&v, &bv);
		}
		cycleadd(&pool.metrics[c->tid].cyclesropenorm, c0);
	}
}

static void
attnprojidx(AttnCtx *c, int actkind, void **acts)
{
	AI *ai = c->s->ai;
	vlong idxqkdim = (vlong)(ai->idxnheads + ai->idxkvheads) * ai->idxheaddim;
	int ng16 = (int)(idxqkdim >> 4);
	int r0 = ((c->tid * ng16) / c->nactive) << 4;
	int r1 = (((c->tid + 1) * ng16) / c->nactive) << 4;
	Tensor wslice;

	if(r1 <= r0)
		return;
	wslice = tensorslicerows(&c->lw->idxqk, r0, r1);
	if(c->lw->idxqk.kind == c->lw->wq.kind)
		matmuldispatch(&wslice, &c->st->idxqk, r0, idxqkdim, &c->st->xb, ai->dmodel, actkind, acts);
	else
		matmuldispatch(&wslice, &c->st->idxqk, r0, idxqkdim, &c->st->xb, ai->dmodel, ACT_NONE, nil);
}

static void
attnproj(AttnCtx *c)
{
	AI *ai = c->s->ai;
	ThreadBounds *b = c->b;
	uchar localq8[128 * sizeof(V3XAct) + 64];
	void *acts[MOE_CHUNK];
	int actkind;

	actkind = prepact(c->lw->wq.kind, (float*)c->st->xb.data, ai->dmodel, localq8, c->st->xbq8, acts,
		c->tid, c->nactive, c->sense, &pool.metrics[c->tid].syncnormred);
	projshard(&c->lw->wq, ai->attn_output_gate ? &c->st->qg : &c->st->q, b->q0, b->q1,
		ai->attn_output_gate ? 2 * c->qdim : c->qdim, &c->st->xb, ai->dmodel, actkind, acts,
		c->tid, &pool.metrics[c->tid].cyclesq);
	attnprojkv(c, actkind, acts);
	if(c->hasidx)
		attnprojidx(c, actkind, acts);
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncproj);
}

static void
attnidxnormupdate(AttnCtx *c)
{
	AI *ai = c->s->ai;
	int nqh = (int)ai->idxnheads, hd = (int)ai->idxheaddim, comp = (int)ai->idxcompress;
	int half = (int)ai->ropedim / 2, nb = (pool.batchn > 1) ? pool.batchn : 1;
	int bi, tokoff = 0, u, t, h, pos, d, s;
	vlong qkdim = (vlong)(ai->idxnheads + ai->idxkvheads) * hd;
	vlong maxblks = (vlong)(ai->maxseq / comp);
	Tensor nobias;

	memset(&nobias, 0, sizeof(nobias));
	for(bi = 0; bi < nb; bi++){
		AISession *sb = (pool.batchn > 1) ? pool.batchsess[bi] : c->s;
		int bpos = (pool.batchn > 1) ? pool.batchpos[bi] : (int)pool.startpos;
		int bntok = (pool.batchn > 1) ? pool.batchntok[bi] : pool.ntokens;
		int bver = (pool.batchn > 1) ? (bntok > 1) : pool.verify_mode;
		int tot = bntok * nqh;
		u16int *kblk = (c->ismtp ? sb->mtpidxkblk : sb->idxkblk) + (vlong)c->fidx * maxblks * hd;
		float *kraw = (c->ismtp ? sb->mtpidxkraw : sb->idxkraw) + (vlong)c->fidx * comp * hd;

		for(u = c->tid; u < tot; u += c->nactive){
			Tensor qh;
			t = u / nqh;
			h = u % nqh;
			pos = bpos + t;
			qh = tensorsliceoffset(&c->st->idxqk, (vlong)(tokoff + t) * qkdim + (vlong)h * hd, hd);
			headnormbiasrope(&qh, &nobias, &c->lw->idxqnorm, 0, hd, (int)ai->ropedim,
				ai->rmsnormε, ai->ropecos + (vlong)pos * half, ai->ropesin + (vlong)pos * half);
		}
		if(c->tid == 0){
			float invcomp = 1.0f / (float)comp;
			float pooled[256];
			assert(hd <= (int)nelem(pooled));
			for(t = 0; t < bntok; t++){
				int slot;
				float *kr;
				pos = bpos + t;
				slot = pos % comp;
				kr = (float*)c->st->idxqk.data + (vlong)(tokoff + t) * qkdim + (vlong)nqh * hd;
				memmove(kraw + (vlong)slot * hd, kr, (ulong)hd * sizeof(float));
				if(slot == comp - 1){
					int b = pos / comp, bpos0 = b * comp;
					Tensor pt = tensorvec(pooled, F32, hd);
					u16int *dst = kblk + (vlong)b * hd;
					for(d = 0; d < hd; d++){
						float acc = 0.0f;
						for(s = 0; s < comp; s++)
							acc += kraw[(vlong)s * hd + d];
						pooled[d] = acc * invcomp;
					}
					headnormbiasrope(&pt, &nobias, &c->lw->idxknorm, 0, hd, (int)ai->ropedim,
						ai->rmsnormε, ai->ropecos + (vlong)bpos0 * half, ai->ropesin + (vlong)bpos0 * half);
					for(d = 0; d < hd; d++)
						dst[d] = f32tobf16(pooled[d]);
				}
				if(!c->ismtp && bver && t < bntok - 1 && sb->idxkrawbak != nil){
					vlong rtot = (vlong)c->st->nfull * comp * hd;
					memmove(sb->idxkrawbak + (vlong)t * rtot + (vlong)c->fidx * comp * hd,
						kraw, (ulong)(comp * hd) * sizeof(float));
				}
			}
		}
		tokoff += bntok;
	}
}

static void
attnnormrope(AttnCtx *c)
{
	AI *ai = c->s->ai;
	int nb = (pool.batchn > 1) ? pool.batchn : 1, bi, tokoff = 0;
	int h, t, pos, half = (int)ai->ropedim / 2;
	Tensor qh, kh;
	float *cosp, *sinp;
	uvlong c0;

	cycles(&c0);
	for(bi = 0; bi < nb; bi++){
		AISession *sb = (pool.batchn > 1) ? pool.batchsess[bi] : c->s;
		Tensor *kcache = (pool.batchn > 1) ? &sb->kcache : c->kcache;
		Tensor *vcache = (pool.batchn > 1) ? &sb->vcache : c->vcache;
		int bpos = (pool.batchn > 1) ? pool.batchpos[bi] : (int)pool.startpos;
		int bntok = (pool.batchn > 1) ? pool.batchntok[bi] : pool.ntokens;
		int kvbf16 = (sb->config.kvprec == KVBF16);
		vlong krowb = ai->krowb, vrowb = ai->vrowb;

		for(t = 0; t < bntok; t++){
			int gt = tokoff + t;
			pos = bpos + t;
			cosp = ai->ropecos + ((vlong)pos * half);
			sinp = ai->ropesin + ((vlong)pos * half);

			for(h = c->b->h0; h < c->b->h1; h++){
				qh = tensorsliceoffset(&c->st->q, (vlong)gt * c->qdim + (vlong)h * c->headsize, c->headsize);
				if(ai->attn_output_gate)
					memmove(qh.data, (float*)c->st->qg.data + (vlong)gt * 2 * c->qdim + (vlong)h * 2 * c->headsize, c->headsize * sizeof(float));
				headnormbiasrope(&qh, &c->lw->bq, &c->lw->q_norm, h, c->headsize, (int)ai->ropedim, ai->rmsnormε, cosp, sinp);
				if(!kvbf16)
					kvrhtfwd((float*)qh.data, c->headsize);
			}
			for(h = c->b->kvh0; h < c->b->kvh1; h++){
				vlong slot = c->loff + (vlong)h * ai->maxseq + pos;
				float *vp = (float*)c->st->v.data + (vlong)gt * c->kvdim + (vlong)h * c->headsize;
				kh = tensorsliceoffset(&c->st->k, (vlong)gt * c->kvdim + (vlong)h * c->headsize, c->headsize);
				headnormbiasrope(&kh, &c->lw->bk, &c->lw->k_norm, h, c->headsize, (int)ai->ropedim, ai->rmsnormε, cosp, sinp);
				if(kvbf16){
					u16int *kd = (u16int*)((uchar*)kcache->data + slot * krowb);
					u16int *vd = (u16int*)((uchar*)vcache->data + slot * vrowb);
					float *kp = (float*)kh.data;
					int d;
					for(d = 0; d < c->headsize; d++){
						kd[d] = f32tobf16(kp[d]);
						vd[d] = f32tobf16(vp[d]);
					}
				} else {
					kvquantk((uchar*)kcache->data + slot * krowb, (float*)kh.data, c->headsize);
					kvquantv((uchar*)vcache->data + slot * vrowb, vp, c->headsize);
				}
			}
		}
		tokoff += bntok;
	}
	if(c->hasidx)
		attnidxnormupdate(c);
	cycleadd(&pool.metrics[c->tid].cyclesropenorm, c0);
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncropenorm);
}

static void
attnscoresoftmax(float *sp, float *ml, float *op, int valid, int npos, int headsize, int direct)
{
	float cmax, csum, mold, lold, mnew;
	int p, d;

	if(valid <= 0){
		memset(sp, 0, (ulong)npos * sizeof(float));
		if(direct || ml[1] == 0.0f)
			memset(op, 0, (ulong)headsize * sizeof(float));
		if(direct){
			ml[0] = -1e30f;
			ml[1] = 0.0f;
		}
		return;
	}
	if(valid > npos)
		valid = npos;
	cmax = sp[0];
	for(p = 1; p < valid; p++)
		if(sp[p] > cmax)
			cmax = sp[p];
	if(direct || ml[1] == 0.0f){
		mnew = cmax;
		lold = 0.0f;
		memset(op, 0, (ulong)headsize * sizeof(float));
	} else {
		mold = ml[0];
		lold = ml[1];
		mnew = (cmax > mold) ? cmax : mold;
		if(mnew > mold){
			float alpha = fastexpf(mold - mnew);
			for(d = 0; d < headsize; d++)
				op[d] *= alpha;
			lold *= alpha;
		}
	}
	csum = kernels.attnsmvec(sp, valid, mnew);
	for(p = valid & ~7; p < valid; p++){
		float w = fastexpf(sp[p] - mnew);
		sp[p] = w;
		csum += w;
	}
	for(p = valid; p < npos; p++)
		sp[p] = 0.0f;
	ml[0] = mnew;
	ml[1] = lold + csum;
}

static void
attndotbf16gqa(float *scores, float **qs, uchar *kbase, int nq, int npos, int dhead, float scale)
{
	int q, p, d;
	float kv[256];

	assert(dhead <= (int)nelem(kv));
	for(p = 0; p < npos; p++){
		u16int *kp = (u16int*)(kbase + (vlong)p * 2 * dhead);
		for(d = 0; d < dhead; d++)
			kv[d] = bf16tof32(kp[d]);
		for(q = 0; q < nq; q++){
			float *qp = qs[q], dot = 0.0f;
			for(d = 0; d < dhead; d++)
				dot += qp[d] * kv[d];
			scores[(vlong)q * npos + p] = dot * scale;
		}
	}
}

static void
attnaccbf16gqa(float **outs, uchar *vbase, float *probs, int nq, int npos, int dhead)
{
	int q, p, d;
	float vv[256];

	assert(dhead <= (int)nelem(vv));
	for(p = 0; p < npos; p++){
		u16int *vp = (u16int*)(vbase + (vlong)p * 2 * dhead);
		for(d = 0; d < dhead; d++)
			vv[d] = bf16tof32(vp[d]);
		for(q = 0; q < nq; q++){
			float w = probs[(vlong)q * npos + p];
			float *op = outs[q];
			for(d = 0; d < dhead; d++)
				op[d] += w * vv[d];
		}
	}
}

/* The AVX2/AVX512 GQA kernels stride query groups of 4 (the AVX512
 * accumulator over 2) and silently drop any remainder, so ragged nq must
 * take the scalar kernels; one (nq & 3) test covers both. */
static void
attndotgqa(float *scores, float **qs, uchar *kbase, int nq, int npos, int dhead, float scale)
{
	if((nq & 3) != 0)
		cattndotkv8gqa(scores, qs, kbase, nq, npos, dhead, scale);
	else
		kernels.attndotkv8gqa(scores, qs, kbase, nq, npos, dhead, scale);
}

static void
attnaccgqa(float **outs, uchar *vbase, float *probs, int nq, int npos, int dhead)
{
	if((nq & 3) != 0)
		cattnacckv4gqa(outs, vbase, probs, nq, npos, dhead);
	else
		kernels.attnacckv4gqa(outs, vbase, probs, nq, npos, dhead);
}

static void
attntile(AttnCtx *c, int bpos, int tokoff, int boff, int bntok, int kvlen, int chunk, int nchunks, int task,
	float *scores, float *to, float *tml)
{
	int nq = bntok * c->gqa, direct = (nchunks <= MAXTHREADS);
	int kvh = task / nchunks, ci = task % nchunks, p0 = ci * chunk;
	int npos = kvlen - p0, bt, g, h, qi;
	vlong slot = c->loff + (vlong)kvh * c->s->ai->maxseq + p0;
	float invsqrt = 1.0f / (float)sqrt((double)c->headsize);
	float *uto = direct ? (c->st->attno + (vlong)ci * c->slotstride * c->headsize) : to;
	float *utml = direct ? (c->st->attnml + (vlong)ci * c->slotstride * 2) : tml;
	float *qs[MAXATTNQ], *os[MAXATTNQ];
	uvlong t2, t3;

	if(npos > chunk)
		npos = chunk;
	for(bt = 0; bt < bntok; bt++){
		for(g = 0; g < c->gqa; g++){
			qi = bt * c->gqa + g;
			h = kvh * c->gqa + g;
			qs[qi] = (float*)c->st->q.data + (vlong)(tokoff + boff + bt) * c->qdim + (vlong)h * c->headsize;
			os[qi] = uto + (vlong)(bt * c->nheads + h) * c->headsize;
		}
	}

	int kvbf16 = (c->s->config.kvprec == KVBF16);
	vlong krowb = c->s->ai->krowb, vrowb = c->s->ai->vrowb;

	cycles(&t2);
	if(kvbf16)
		attndotbf16gqa(scores, qs, (uchar*)c->kcache->data + slot * krowb, nq, npos, c->headsize, invsqrt);
	else
		attndotgqa(scores, qs, (uchar*)c->kcache->data + slot * krowb, nq, npos, c->headsize, invsqrt);
	cycles(&t3);
	pool.metrics[c->tid].cyclesattndot += (t3 - t2);

	for(bt = 0, qi = 0; bt < bntok; bt++){
		for(g = 0; g < c->gqa; g++, qi++){
			h = kvh * c->gqa + g;
			attnscoresoftmax(scores + (vlong)qi * npos, utml + 2 * (bt * c->nheads + h),
				os[qi], (bpos + boff + bt) - p0 + 1, npos, c->headsize, direct);
		}
	}
	cycles(&t2);
	pool.metrics[c->tid].cyclesattnsm += (t2 - t3);

	if(kvbf16)
		attnaccbf16gqa(os, (uchar*)c->vcache->data + slot * vrowb, scores, nq, npos, c->headsize);
	else
		attnaccgqa(os, (uchar*)c->vcache->data + slot * vrowb, scores, nq, npos, c->headsize);
	cycles(&t3);
	pool.metrics[c->tid].cyclesattnacc += (t3 - t2);
}

static void
attnreduce(AttnCtx *c, int tokoff, int boff, int bntok, int nchunks)
{
	int totalh = bntok * c->nheads, nred = (nchunks <= MAXTHREADS) ? nchunks : c->nactive;
	int m0 = (c->tid * totalh) / c->nactive, m1 = ((c->tid + 1) * totalh) / c->nactive;
	int slot, bt, h, i, d;

	for(slot = m0; slot < m1; slot++){
		float mmax = -1e30f, ltot = 0.0f, invl, *dst;

		bt = slot / c->nheads;
		h = slot % c->nheads;
		for(i = 0; i < nred; i++){
			float *iml = c->st->attnml + ((vlong)i * c->slotstride + slot) * 2;
			if(iml[1] > 0.0f && iml[0] > mmax)
				mmax = iml[0];
		}
		dst = (float*)c->st->xb.data + (vlong)(tokoff + boff + bt) * c->qdim + (vlong)h * c->headsize;
		memset(dst, 0, (ulong)c->headsize * sizeof(float));
		for(i = 0; i < nred; i++){
			float *iml = c->st->attnml + ((vlong)i * c->slotstride + slot) * 2;
			float scale, *src;
			if(iml[1] <= 0.0f)
				continue;
			scale = fastexpf(iml[0] - mmax);
			ltot += iml[1] * scale;
			src = c->st->attno + ((vlong)i * c->slotstride + slot) * c->headsize;
			for(d = 0; d < c->headsize; d++)
				dst[d] += src[d] * scale;
		}
		invl = (ltot > 0.0f) ? (1.0f / ltot) : 0.0f;
		for(d = 0; d < c->headsize; d++)
			dst[d] *= invl;
		if(c->s->config.kvprec != KVBF16)
			kvrhtinv(dst, c->headsize);
		if(c->s->ai->attn_output_gate){
			float *gp = (float*)c->st->qg.data + (vlong)(tokoff + boff + bt) * 2 * c->qdim + (vlong)h * 2 * c->headsize + c->headsize;
			for(d = 0; d < c->headsize; d++)
				dst[d] *= fastsigmoidf(gp[d]);
		}
	}
}

static void
attnsyncbarrier(AttnCtx *c)
{
	vlong w0;

	if(c->nactive <= 1)
		return;
	w0 = wallstart(c->tid);
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncattncore);
	if(c->tid == 0)
		pool.wall.attnsync += nsec() - w0;
}

static void
attnchunks(int kvlen, int nkvheads, int nactive, int *chunkout, int *nchunksout)
{
	int minchunks = (nactive + nkvheads - 1) / nkvheads;
	int chunk = KVCHUNK;

	if(kvlen < chunk * minchunks){
		chunk = (kvlen + minchunks - 1) / minchunks;
		if(chunk < 32)
			chunk = 32;
		if(chunk > KVCHUNK)
			chunk = KVCHUNK;
	}
	*chunkout = chunk;
	*nchunksout = (kvlen + chunk - 1) / chunk;
}

typedef struct IdxCand IdxCand;
struct IdxCand {
	float v;
	int id;
};

static void
idxheapsift(IdxCand *hp, int k, int cur)
{
	for(;;){
		int l = 2 * cur + 1, r = l + 1, sm = cur;
		IdxCand tmp;
		if(l < k && hp[l].v < hp[sm].v)
			sm = l;
		if(r < k && hp[r].v < hp[sm].v)
			sm = r;
		if(sm == cur)
			break;
		tmp = hp[cur];
		hp[cur] = hp[sm];
		hp[sm] = tmp;
		cur = sm;
	}
}

static void
idxsortints(int *a, int n)
{
	int gap, i, j, v;

	for(gap = n >> 1; gap > 0; gap >>= 1){
		for(i = gap; i < n; i++){
			v = a[i];
			for(j = i; j >= gap && a[j - gap] > v; j -= gap)
				a[j] = a[j - gap];
			a[j] = v;
		}
	}
}

static void
attnidxselect(AttnCtx *c, int bpos, int tokoff, int bntok)
{
	AI *ai = c->s->ai;
	int nqh = (int)ai->idxnheads, hd = (int)ai->idxheaddim, comp = (int)ai->idxcompress;
	int kblk = (int)(ai->idxbudget / ai->idxcompress);
	vlong qkdim = (vlong)(ai->idxnheads + ai->idxkvheads) * hd;
	vlong maxblks = (vlong)(ai->maxseq / comp);
	u16int *kblkbase = (c->ismtp ? c->s->mtpidxkblk : c->s->idxkblk) + (vlong)c->fidx * maxblks * hd;
	float invsqrt = 1.0f / (float)sqrt((double)hd);
	int t, b, h, d;

	for(t = 0; t < bntok; t++){
		int pos = bpos + t;
		int nblk = (pos + 1) / comp;
		int *top = c->st->idxtopblk + (vlong)t * kblk;

		if(nblk <= kblk){
			if(c->tid == 0)
				for(b = 0; b < nblk; b++)
					top[b] = b;
			continue;
		}
		for(b = c->tid; b < nblk; b += c->nactive){
			u16int *kb = kblkbase + (vlong)b * hd;
			float kv[256], sum = 0.0f;
			for(d = 0; d < hd; d++)
				kv[d] = bf16tof32(kb[d]);
			for(h = 0; h < nqh; h++){
				float *qh = (float*)c->st->idxqk.data + (vlong)(tokoff + t) * qkdim + (vlong)h * hd;
				float dot = 0.0f;
				for(d = 0; d < hd; d++)
					dot += qh[d] * kv[d];
				if(dot > 0.0f)
					sum += dot;
			}
			c->st->idxscores[b] = sum * invsqrt;
		}
		attnsyncbarrier(c);
		if(c->tid == 0){
			IdxCand hp[1024];
			assert(kblk <= (int)nelem(hp));
			for(b = 0; b < kblk; b++){
				hp[b].v = c->st->idxscores[b];
				hp[b].id = b;
			}
			for(b = kblk / 2 - 1; b >= 0; b--)
				idxheapsift(hp, kblk, b);
			for(b = kblk; b < nblk; b++){
				float sc = c->st->idxscores[b];
				if(sc > hp[0].v){
					hp[0].v = sc;
					hp[0].id = b;
					idxheapsift(hp, kblk, 0);
				}
			}
			for(b = 0; b < kblk; b++)
				top[b] = hp[b].id;
			idxsortints(top, kblk);
		}
		attnsyncbarrier(c);
	}
}

static void
attnsparsetile(AttnCtx *c, int tok, int nblk, int nsel, int nvis, int chunk, int nchunks, int task,
	int *top, float *scores, float *to, float *tml)
{
	enum { SPCHUNK = 64 };
	AI *ai = c->s->ai;
	int comp = (int)ai->idxcompress, blkend = nsel * comp;
	int direct = (nchunks <= MAXTHREADS);
	int kvh = task / nchunks, ci = task % nchunks, p0 = ci * chunk;
	int npos = nvis - p0, g, h, i;
	vlong krowb = ai->krowb, vrowb = ai->vrowb;
	vlong kvbase = c->loff + (vlong)kvh * ai->maxseq;
	int kvbf16 = (c->s->config.kvprec == KVBF16);
	uchar kbuf[SPCHUNK * 512], vbuf[SPCHUNK * 512];
	float invsqrt = 1.0f / (float)sqrt((double)c->headsize);
	float *uto = direct ? (c->st->attno + (vlong)ci * c->slotstride * c->headsize) : to;
	float *utml = direct ? (c->st->attnml + (vlong)ci * c->slotstride * 2) : tml;
	float *qs[MAXATTNQ], *os[MAXATTNQ];

	assert(chunk <= SPCHUNK && krowb <= 512 && vrowb <= 512);
	if(npos > chunk)
		npos = chunk;
	for(i = 0; i < npos; i++){
		int v = p0 + i, kvpos;
		if(v < blkend)
			kvpos = top[v / comp] * comp + (v % comp);
		else
			kvpos = nblk * comp + (v - blkend);
		memmove(kbuf + (vlong)i * krowb, (uchar*)c->kcache->data + (kvbase + kvpos) * krowb, (ulong)krowb);
		memmove(vbuf + (vlong)i * vrowb, (uchar*)c->vcache->data + (kvbase + kvpos) * vrowb, (ulong)vrowb);
	}
	for(g = 0; g < c->gqa; g++){
		h = kvh * c->gqa + g;
		qs[g] = (float*)c->st->q.data + (vlong)tok * c->qdim + (vlong)h * c->headsize;
		os[g] = uto + (vlong)h * c->headsize;
	}
	if(kvbf16)
		attndotbf16gqa(scores, qs, kbuf, c->gqa, npos, c->headsize, invsqrt);
	else
		attndotgqa(scores, qs, kbuf, c->gqa, npos, c->headsize, invsqrt);
	for(g = 0; g < c->gqa; g++){
		h = kvh * c->gqa + g;
		attnscoresoftmax(scores + (vlong)g * npos, utml + 2 * h, os[g], npos, npos, c->headsize, direct);
	}
	if(kvbf16)
		attnaccbf16gqa(os, vbuf, scores, c->gqa, npos, c->headsize);
	else
		attnaccgqa(os, vbuf, scores, c->gqa, npos, c->headsize);
}

static void
attncoresparse(AttnCtx *c, int bpos, int tokoff, int bntok)
{
	enum { SPCHUNK = 64 };
	AI *ai = c->s->ai;
	int comp = (int)ai->idxcompress, kblk = (int)(ai->idxbudget / ai->idxcompress);
	float *to = c->st->attno + (vlong)c->tid * c->slotstride * c->headsize;
	float *tml = c->st->attnml + (vlong)c->tid * c->slotstride * 2;
	float scores[MAXATTNQ * SPCHUNK];
	int t, slot, task;
	uvlong c0;

	attnidxselect(c, bpos, tokoff, bntok);
	for(t = 0; t < bntok; t++){
		int pos = bpos + t;
		int nblk = (pos + 1) / comp;
		int nsel = (nblk < kblk) ? nblk : kblk;
		int ntail = (pos + 1) % comp;
		int nvis = nsel * comp + ntail;
		int nchunks = (nvis + SPCHUNK - 1) / SPCHUNK;
		int ntasks = c->nkvheads * nchunks;
		int task0 = (c->tid * ntasks) / c->nactive;
		int task1 = ((c->tid + 1) * ntasks) / c->nactive;
		int *top = c->st->idxtopblk + (vlong)t * kblk;

		if(c->tid == 0)
			pool.wall.bytes_attn += (vlong)c->nkvheads * nvis * (ai->krowb + ai->vrowb);
		if(nchunks > MAXTHREADS){
			for(slot = 0; slot < c->nheads; slot++){
				tml[2 * slot + 0] = -1e30f;
				tml[2 * slot + 1] = 0.0f;
			}
		}
		cycles(&c0);
		for(task = task0; task < task1; task++)
			attnsparsetile(c, tokoff + t, nblk, nsel, nvis, SPCHUNK, nchunks, task, top, scores, to, tml);
		cycleadd(&pool.metrics[c->tid].cyclesattn, c0);
		attnsyncbarrier(c);

		cycles(&c0);
		attnreduce(c, tokoff, t, 1, nchunks);
		cycleadd(&pool.metrics[c->tid].cyclesattn, c0);
		attnsyncbarrier(c);
	}
}

static void
attncoresess(AttnCtx *c, int bpos, int tokoff, int bntok)
{
	float *to = c->st->attno + (vlong)c->tid * c->slotstride * c->headsize;
	float *tml = c->st->attnml + (vlong)c->tid * c->slotstride * 2;
	float scores[MAXATTNQ * KVCHUNK];
	int maxbntok = MTP_MAX_DRAFT + 1, boff, cur;
	uvlong t;

	if(c->hasidx && ((bpos + bntok) / (int)c->s->ai->idxcompress) > (int)(c->s->ai->idxbudget / c->s->ai->idxcompress)){
		attncoresparse(c, bpos, tokoff, bntok);
		return;
	}

	if(maxbntok * c->gqa > MAXATTNQ)
		maxbntok = MAXATTNQ / c->gqa;
	if(maxbntok < 1)
		maxbntok = 1;

	for(boff = 0; boff < bntok; boff += maxbntok){
		int kvlen, chunk, nchunks, ntasks, task0, task1, task, slot;

		cur = bntok - boff;
		if(cur > maxbntok)
			cur = maxbntok;
		kvlen = bpos + boff + cur;
		if(c->tid == 0)
			pool.wall.bytes_attn += (vlong)c->nkvheads * kvlen * (c->s->ai->krowb + c->s->ai->vrowb);
		attnchunks(kvlen, c->nkvheads, c->nactive, &chunk, &nchunks);
		if(nchunks > MAXTHREADS){
			for(slot = 0; slot < cur * c->nheads; slot++){
				tml[2 * slot + 0] = -1e30f;
				tml[2 * slot + 1] = 0.0f;
			}
		}

		ntasks = c->nkvheads * nchunks;
		task0 = (c->tid * ntasks) / c->nactive;
		task1 = ((c->tid + 1) * ntasks) / c->nactive;
		cycles(&t);
		for(task = task0; task < task1; task++)
			attntile(c, bpos, tokoff, boff, cur, kvlen, chunk, nchunks, task, scores, to, tml);
		cycleadd(&pool.metrics[c->tid].cyclesattn, t);
		attnsyncbarrier(c);

		cycles(&t);
		attnreduce(c, tokoff, boff, cur, nchunks);
		cycleadd(&pool.metrics[c->tid].cyclesattn, t);
		attnsyncbarrier(c);
	}
}

static void
attncore(AttnCtx *c)
{
	int nb = (pool.batchn > 1) ? pool.batchn : 1, bi, tokoff = 0;

	for(bi = 0; bi < nb; bi++){
		AttnCtx bc = *c;
		int bpos = (pool.batchn > 1) ? pool.batchpos[bi] : (int)pool.startpos;
		int bntok = (pool.batchn > 1) ? pool.batchntok[bi] : pool.ntokens;
		if(pool.batchn > 1){
			bc.s = pool.batchsess[bi];
			bc.kcache = &bc.s->kcache;
			bc.vcache = &bc.s->vcache;
		}
		attncoresess(&bc, bpos, tokoff, bntok);
		tokoff += bntok;
	}
}

static void
outprojres(AISession *s, Tensor *w, Tensor *in, vlong instride, int actkind, void **acts,
	uvlong *projcycles, int tid, int nactive, int *sense)
{
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = s->ai->dmodel;
	Tensor wslice, xb2, x;
	uvlong t0, t1, t2;
	int t;

	if(b->r1 > b->r0){
		wslice = tensorshard(w, tid, b->r0, b->r1);
		cycles(&t0);
		matmuldispatch(&wslice, &st->xb2, b->r0, dim, in, instride, actkind, acts);
		cycles(&t1);
		*projcycles += (t1 - t0);
		if(s->ai->arch != AQWEN4){
			for(t = 0; t < pool.ntokens; t++){
				xb2 = tensorsliceoffset(&st->xb2, (vlong)t * dim + b->r0, b->r1 - b->r0);
				x   = tensorsliceoffset(&st->x, (vlong)t * dim + b->r0, b->r1 - b->r0);
				vecadd(&x, &xb2);
			}
			cycles(&t2);
			pool.metrics[tid].cyclesres += (t2 - t1);
		}
	}
	barriersync(tid, nactive, sense, nil, &pool.metrics[tid].syncnormred);
}

static void
attnout(AttnCtx *c)
{
	uchar localq8[128 * sizeof(V3XAct) + 64];
	void *acts[MOE_CHUNK];
	int actkind;

	actkind = prepact(c->lw->wo.kind, (float*)c->st->xb.data, c->qdim, localq8, c->st->xbq8, acts,
		c->tid, c->nactive, c->sense, &pool.metrics[c->tid].syncnormred);
	outprojres(c->s, &c->lw->wo, &c->st->xb, c->qdim, actkind, acts,
		&pool.metrics[c->tid].cycleswo, c->tid, c->nactive, c->sense);
}

static void
attnctxinit(AttnCtx *c, AISession *s, LayerWeights *lw, Tensor *kcache, Tensor *vcache,
	vlong loff, int fidx, int ismtp, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;

	c->s = s;
	c->st = &s->state;
	c->lw = lw;
	c->kcache = kcache;
	c->vcache = vcache;
	c->b = &pool.bounds[tid];
	c->loff = loff;
	c->fidx = fidx;
	c->ismtp = ismtp;
	c->hasidx = (ai->arch == AQWEN4 && ai->idxnheads > 0 && lw->idxqk.data != nil);
	c->nheads = (int)ai->nheads;
	c->nkvheads = (int)ai->nkvheads;
	c->gqa = c->nheads / c->nkvheads;
	c->headsize = (int)ai->dhead;
	assert(c->headsize == 64 || c->headsize == 128 || c->headsize == 256);
	c->qdim = (vlong)c->nheads * c->headsize;
	c->kvdim = (vlong)c->nkvheads * c->headsize;
	c->slotstride = (vlong)(MTP_MAX_DRAFT + 1) * c->nheads;
	c->tid = tid;
	c->nactive = nactive;
	c->sense = localsense;
}

void
attnstep(AISession *s, LayerWeights *lw, Tensor *kcache, Tensor *vcache, vlong loff, int fidx, int ismtp, int tid, int nactive, int *localsense)
{
	AttnCtx c;
	vlong w0 = wallstart(tid);

	attnctxinit(&c, s, lw, kcache, vcache, loff, fidx, ismtp, tid, nactive, localsense);
	attnproj(&c);
	metricstep(tid, M_QKV, s, lw, &w0, 0);
	attnnormrope(&c);
	metricstep(tid, M_ROPENORM, s, lw, &w0, 0);
	attncore(&c);
	metricstep(tid, M_ATTNCORE, s, lw, &w0, 0);
	attnout(&c);
	metricstep(tid, M_WO, s, lw, &w0, 0);
}

static void
gdnqknormdecay(float *qh, float *khv, float *qraw, float *kraw, vlong dk, float qscale,
	float bval, float aval, float dtb, float alogv, float *betaout, float *decayout)
{
	float qss = 0.0f, kss = 0.0f, qinv, kinv, xa, sp, g;
	vlong i;

	for(i = 0; i < dk; i++){
		qss += qraw[i] * qraw[i];
		kss += kraw[i] * kraw[i];
	}
	qinv = (1.0f / (float)sqrt((double)(qss + 1e-6f))) * qscale;
	kinv = 1.0f / (float)sqrt((double)(kss + 1e-6f));
	for(i = 0; i < dk; i++){
		qh[i] = qraw[i] * qinv;
		khv[i] = kraw[i] * kinv;
	}
	*betaout = fastsigmoidf(bval);
	xa = aval + dtb;
	sp = (xa > 20.0f) ? xa : (xa < -80.0f) ? 0.0f : (float)log((double)(1.0f + fastexpf(xa)));
	g = -fastexpf(alogv) * sp;
	*decayout = (g < -80.0f) ? 0.0f : fastexpf(g);
}

static void
gdngatednorm(float *yh, float *zh, float *gnorm, vlong dv, float eps, int usesigmoid)
{
	float oss, oscale, swbuf[512];
	Tensor yt = tensorvec(yh, F32, (int)dv);
	Tensor nt = tensorvec(gnorm, F32, (int)dv);
	Tensor swin;
	vlong i;

	oss = vecsumsq(&yt);
	oscale = 1.0f / (float)sqrt((double)(oss / (float)dv + eps));
	rmsnorm(&yt, &yt, &nt, oscale);
	if(usesigmoid){
#ifdef ARCH6
		if(kernels.avx2 && (dv & 7) == 0){
			vecsigmoidmul_avx2(yh, zh, (int)dv);
			return;
		}
#endif
		for(i = 0; i < dv; i++)
			yh[i] *= fastsigmoidf(zh[i]);
		return;
	}
	memmove(swbuf, zh, (ulong)dv * sizeof(float));
	memmove(swbuf + dv, yh, (ulong)dv * sizeof(float));
	swin = tensorvec(swbuf, F32, (int)(2 * dv));
	swiglu(&yt, &swin);
}

static void
gdnprojab(GdnCtx *c)
{
	vlong dim = c->s->ai->dmodel;
	ThreadBounds *b = c->b;
	Tensor wslice;

	if(b->gdn_h1 <= b->gdn_h0)
		return;
	wslice = tensorslicerows(&c->lw->in_proj_b, b->gdn_h0, b->gdn_h1);
	matmuldispatch(&wslice, &c->st->gdn_b, b->gdn_h0, c->nvheads, &c->st->xb, dim, ACT_NONE, nil);
	wslice = tensorslicerows(&c->lw->in_proj_a, b->gdn_h0, b->gdn_h1);
	matmuldispatch(&wslice, &c->st->gdn_a, b->gdn_h0, c->nvheads, &c->st->xb, dim, ACT_NONE, nil);
}

static void
gdnproj(GdnCtx *c)
{
	vlong dim = c->s->ai->dmodel;
	ThreadBounds *b = c->b;
	uchar localq8[128 * sizeof(V3XAct) + 64];
	void *acts[MOE_CHUNK];
	int actkind;
	uvlong t;

	cycles(&t);
	actkind = prepact(c->lw->in_proj_qkv.kind, (float*)c->st->xb.data, dim, localq8, c->st->xbq8, acts,
		c->tid, c->nactive, c->sense, &pool.metrics[c->tid].syncgdnproj);
	projshard(&c->lw->in_proj_qkv, &c->st->gdn_qkv, b->gdn_qkv0, b->gdn_qkv1, c->convdim, &c->st->xb, dim, actkind, acts, c->tid, nil);
	projshard(&c->lw->in_proj_z, &c->st->gdn_z, b->gdn_z0, b->gdn_z1, c->valdim, &c->st->xb, dim, actkind, acts, c->tid, nil);
	gdnprojab(c);
	cycleadd(&pool.metrics[c->tid].cyclesgdnproj, t);
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncgdnproj);
}

static void
gdnconvstep(GdnCtx *c)
{
	int K = c->s->ai->linear_kernel, nb = (pool.batchn > 1) ? pool.batchn : 1;
	int bi, tokoff = 0, t, kk;
	ThreadBounds *b = c->b;
	float *cs, *cw, *qkv;
	uvlong c0;

	cycles(&c0);
	if(b->gdn_conv_r1 > b->gdn_conv_r0){
		cw = (float*)c->lw->conv1d_w.data;
		for(bi = 0; bi < nb; bi++){
			AISession *sb = (pool.batchn > 1) ? pool.batchsess[bi] : c->s;
			int bntok = (pool.batchn > 1) ? pool.batchntok[bi] : pool.ntokens;
			int bver = (pool.batchn > 1) ? (bntok > 1) : pool.verify_mode;
			cs = (float*)sb->state.gdn_conv.data + (vlong)c->lidx * c->convdim * (K - 1);
			for(t = 0; t < bntok; t++){
				qkv = (float*)c->st->gdn_qkv.data + (vlong)(tokoff + t) * c->convdim;
				gdnconv(qkv, cs, cw, c->convdim, b->gdn_conv_r0, b->gdn_conv_r1, K);
				if(bver && t < bntok - 1 && sb->gdn_conv_bak != nil){
					vlong ctot = (vlong)sb->state.gdn_conv.rows * sb->state.gdn_conv.cols;
					vlong rlen = b->gdn_conv_r1 - b->gdn_conv_r0;
					float *dst = sb->gdn_conv_bak + (vlong)t * ctot + (vlong)c->lidx * c->convdim * (K - 1);
					for(kk = 0; kk < K - 1; kk++)
						memmove(dst + (vlong)kk * c->convdim + b->gdn_conv_r0, cs + (vlong)kk * c->convdim + b->gdn_conv_r0, (ulong)rlen * sizeof(float));
				}
			}
			tokoff += bntok;
		}
	}
	cycleadd(&pool.metrics[c->tid].cyclesgdnconv, c0);
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncgdnconv);
}

static void
gdnstatebackup(AISession *sb, int bver, int bntok, int t, vlong off, float *S, vlong elems, int nt)
{
	vlong stot;
	float *dst;

	if(!bver || t >= bntok - 1 || sb->gdn_state_bak == nil)
		return;
	stot = (vlong)sb->state.gdn_state.rows * sb->state.gdn_state.cols;
	dst = sb->gdn_state_bak + (vlong)t * stot + off;
	if(nt)
		copynt(dst, S, (int)(elems * sizeof(float)));
	else
		memmove(dst, S, (ulong)(elems * sizeof(float)));
}

static void
gdnrecpaneled(GdnCtx *c)
{
	int nchunks = c->dv >> 5, tot = c->nvheads * nchunks;
	int idx0 = (c->tid * tot) / c->nactive, idx1 = ((c->tid + 1) * tot) / c->nactive;
	int nb = (pool.batchn > 1) ? pool.batchn : 1, bi, tokoff = 0;
	vlong panelsz = (vlong)c->dv * 32;
	float qh[256], khv[256];
	float *dtbias = (float*)c->lw->dt_bias.data, *alog = (float*)c->lw->A_log.data;
	int idx, h, ch, kh, t;

	for(bi = 0; bi < nb; bi++){
		AISession *sb = (pool.batchn > 1) ? pool.batchsess[bi] : c->s;
		int bntok = (pool.batchn > 1) ? pool.batchntok[bi] : pool.ntokens;
		int bver = (pool.batchn > 1) ? (bntok > 1) : pool.verify_mode;

		for(idx = idx0; idx < idx1; idx++){
			vlong j0, paneloff;
			float *S;

			h = idx / nchunks;
			ch = idx % nchunks;
			j0 = (vlong)ch << 5;
			kh = h / c->r;
			paneloff = ((vlong)c->lidx * tot + idx) * panelsz;
			S = (float*)sb->state.gdn_state.data + paneloff;

			for(t = 0; t < bntok; t++){
				int gt = tokoff + t;
				float *qkv = (float*)c->st->gdn_qkv.data + (vlong)gt * c->convdim;
				float *bp = (float*)c->st->gdn_b.data + (vlong)gt * c->nvheads;
				float *ap = (float*)c->st->gdn_a.data + (vlong)gt * c->nvheads;
				float *yp = (float*)c->st->gdn_y.data + (vlong)gt * c->valdim;
				float beta, decay;

				gdnqknormdecay(qh, khv, qkv + kh * c->dv, qkv + c->keydim + kh * c->dv, c->dv, c->qscale,
					bp[h], ap[h], dtbias[h], alog[h], &beta, &decay);
				gdnchunk(S, qh, khv, qkv + 2 * c->keydim + h * c->dv, yp + h * c->dv, c->dv, c->dv, j0, decay, beta);
				gdnstatebackup(sb, bver, bntok, t, paneloff, S, panelsz, 1);
			}
		}
		tokoff += bntok;
	}
}

static void
gdnnormquantfused(GdnCtx *c)
{
	float *gnorm = (float*)c->lw->lin_norm.data;
	int nsb = c->nvheads >> 2, totu = pool.ntokens * nsb, u, t, sb, hh, h;
	int usesigmoid = (c->s->ai->arch == AQWEN4);

	for(u = c->tid; u < totu; u += c->nactive){
		float *z, *yp;
		t = u / nsb;
		sb = u % nsb;
		z = (float*)c->st->gdn_z.data + (vlong)t * c->valdim;
		yp = (float*)c->st->gdn_y.data + (vlong)t * c->valdim;
		for(hh = 0; hh < 4; hh++){
			h = sb * 4 + hh;
			gdngatednorm(yp + h * c->dv, z + h * c->dv, gnorm, c->dv, c->s->ai->rmsnormε, usesigmoid);
		}
		quantizev3act(c->st->gdn_yq8 + ((vlong)t * nsb * 4 + sb * 4) * sizeof(V3XAct), yp + (vlong)sb * 512, 512);
	}
}

static void
gdnnormquant(GdnCtx *c)
{
	float *gnorm = (float*)c->lw->lin_norm.data;
	int usesigmoid = (c->s->ai->arch == AQWEN4);
	int h, t;

	if(c->fuseyq8){
		gdnnormquantfused(c);
		return;
	}
	for(h = c->b->gdn_h0; h < c->b->gdn_h1; h++){
		for(t = 0; t < pool.ntokens; t++){
			float *z = (float*)c->st->gdn_z.data + (vlong)t * c->valdim;
			float *yp = (float*)c->st->gdn_y.data + (vlong)t * c->valdim;
			gdngatednorm(yp + h * c->dv, z + h * c->dv, gnorm, c->dv, c->s->ai->rmsnormε, usesigmoid);
		}
	}
}

static void
gdnrecplain(GdnCtx *c)
{
	float qh[256], khv[256];
	float *dtbias = (float*)c->lw->dt_bias.data, *alog = (float*)c->lw->A_log.data, *gnorm = (float*)c->lw->lin_norm.data;
	int nb = (pool.batchn > 1) ? pool.batchn : 1, bi, tokoff = 0, h, kh, t;

	assert(c->s->ai->arch != AQWEN4);

	for(bi = 0; bi < nb; bi++){
		AISession *sb = (pool.batchn > 1) ? pool.batchsess[bi] : c->s;
		int bntok = (pool.batchn > 1) ? pool.batchntok[bi] : pool.ntokens;
		int bver = (pool.batchn > 1) ? (bntok > 1) : pool.verify_mode;

		for(h = c->b->gdn_h0; h < c->b->gdn_h1; h++){
			vlong soff = ((vlong)c->lidx * c->nvheads + h) * c->dv * c->dv;
			float *S = (float*)sb->state.gdn_state.data + soff;
			kh = h / c->r;
			for(t = 0; t < bntok; t++){
				int gt = tokoff + t;
				float *qkv = (float*)c->st->gdn_qkv.data + (vlong)gt * c->convdim;
				float *z = (float*)c->st->gdn_z.data + (vlong)gt * c->valdim;
				float *bp = (float*)c->st->gdn_b.data + (vlong)gt * c->nvheads;
				float *ap = (float*)c->st->gdn_a.data + (vlong)gt * c->nvheads;
				float *yp = (float*)c->st->gdn_y.data + (vlong)gt * c->valdim;
				float beta, decay;

				gdnqknormdecay(qh, khv, qkv + kh * c->dv, qkv + c->keydim + kh * c->dv, c->dv, c->qscale,
					bp[h], ap[h], dtbias[h], alog[h], &beta, &decay);
				gdnhead(S, qh, khv, qkv + 2 * c->keydim + h * c->dv, z + h * c->dv, gnorm, yp + h * c->dv,
					c->dv, c->dv, decay, beta, c->s->ai->rmsnormε);
				gdnstatebackup(sb, bver, bntok, t, soff, S, (vlong)c->dv * c->dv, 0);
			}
		}
		tokoff += bntok;
	}
}

static void
gdnrecstep(GdnCtx *c)
{
	uvlong t;

	assert(c->dv <= 256);
	cycles(&t);
	if(c->dv >= 32 && (c->dv & 31) == 0){
		gdnrecpaneled(c);
		cycleadd(&pool.metrics[c->tid].cyclesgdnrec, t);
		barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncgdnrec);

		cycles(&t);
		gdnnormquant(c);
		cycleadd(&pool.metrics[c->tid].cyclesgdnrec, t);
		barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncgdnrec);
		return;
	}
	gdnrecplain(c);
	cycleadd(&pool.metrics[c->tid].cyclesgdnrec, t);
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncgdnrec);
}

static void
gdnout(GdnCtx *c)
{
	int nsb = c->nvheads >> 2, t;
	void *yq8s[MOE_CHUNK];

	if(c->fuseyq8){
		for(t = 0; t < pool.ntokens; t++)
			yq8s[t] = c->st->gdn_yq8 + (vlong)t * (nsb * 4) * sizeof(V3XAct);
	}
	outprojres(c->s, &c->lw->out_proj, &c->st->gdn_y, c->valdim, c->fuseyq8 ? ACT_V3Q8 : ACT_NONE,
		c->fuseyq8 ? yq8s : nil, &pool.metrics[c->tid].cyclesgdnout, c->tid, c->nactive, c->sense);
}

static void
gdnctxinit(GdnCtx *c, AISession *s, LayerWeights *lw, int lidx, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	int stride = 0;

	c->s = s;
	c->st = &s->state;
	c->lw = lw;
	c->b = &pool.bounds[tid];
	c->lidx = lidx;
	c->tid = tid;
	c->nactive = nactive;
	c->sense = localsense;
	c->convdim = ai->linear_conv_dim;
	c->valdim = ai->linear_val_dim;
	c->keydim = (c->convdim - c->valdim) / 2;
	c->nvheads = ai->linear_nvheads;
	c->dv = ai->linear_d_v;
	c->r = c->nvheads / (c->keydim / c->dv);
	c->qscale = 1.0f / (float)sqrt((double)c->dv);
	c->fuseyq8 = (actprepkind(lw->out_proj.kind, c->valdim, &stride) == ACT_V3Q8 &&
		c->st->gdn_yq8 != nil && pool.ntokens >= 1 && pool.ntokens <= MOE_CHUNK &&
		c->dv == 128 && (c->nvheads & 3) == 0 && nactive > 1);
}

void
deltanetstep(AISession *s, LayerWeights *lw, int lidx, int tid, int nactive, int *localsense)
{
	GdnCtx c;
	vlong w0 = wallstart(tid);

	gdnctxinit(&c, s, lw, lidx, tid, nactive, localsense);
	gdnproj(&c);
	metricstep(tid, M_GDNPROJ, s, lw, &w0, 0);
	gdnconvstep(&c);
	metricstep(tid, M_GDNCONV, s, lw, &w0, 0);
	gdnrecstep(&c);
	metricstep(tid, M_GDNREC, s, lw, &w0, 0);
	gdnout(&c);
	metricstep(tid, M_GDNOUT, s, lw, &w0, 0);
}
