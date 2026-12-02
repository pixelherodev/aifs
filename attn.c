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

static void
f32tobf16vec(u16int *dst, float *src, int n)
{
	union { float f; u32int u; } v;
	u32int u;
	int i;

	for(i = 0; i < n; i++){
		v.f = src[i];
		u = v.u;
		if((u & 0x7fffffffU) > 0x7f800000U)
			dst[i] = (u16int)((u >> 16) | 0x0040U);
		else {
			u += 0x7fffU + ((u >> 16) & 1U);
			dst[i] = (u16int)(u >> 16);
		}
	}
}

static void
headnormbias(Tensor *ht, Tensor *bmat, Tensor *normmat, int h, int headsize, float eps)
{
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
}

static void
vcachewrite(AttnCtx *c, int r0, int r1)
{
	AI *ai = c->s->ai;
	int r, h, off, len, t, pos;

	for(r = r0; r < r1; r += len){
		h = r / c->headsize;
		off = r % c->headsize;
		len = c->headsize - off;
		if(r + len > r1)
			len = r1 - r;
		for(t = 0; t < pool.ntokens; t++){
			pos = pool.startpos + t;
			f32tobf16vec(
				(u16int*)c->vcache->data + c->loff + ((vlong)h * ai->maxseq + pos) * c->headsize + off,
				(float*)c->st->v.data + (vlong)t * c->kvdim + r,
				len);
		}
	}
}

static void
attnprojq(AttnCtx *c, int actkind, void **acts)
{
	AI *ai = c->s->ai;
	ThreadBounds *b = c->b;
	Tensor wq;
	uvlong t0, t1;

	if(b->q1 <= b->q0)
		return;
	cycles(&t0);
	wq = tensorshard(&c->lw->wq, c->tid, b->q0, b->q1);
	if(ai->attn_output_gate)
		matmuldispatch(&wq, &c->st->qg, b->q0, 2 * c->qdim, &c->st->xb, ai->dmodel, actkind, acts);
	else
		matmuldispatch(&wq, &c->st->q, b->q0, c->qdim, &c->st->xb, ai->dmodel, actkind, acts);
	cycles(&t1);
	pool.metrics[c->tid].cyclesq += (t1 - t0);
}

static void
attnprojkv(AttnCtx *c, int actkind, void **acts)
{
	vlong dim = c->s->ai->dmodel;
	ThreadBounds *b = c->b;
	Tensor wk, wv, v, bv;
	uvlong t0, t1;
	int t;

	if(b->kv1 <= b->kv0)
		return;
	cycles(&t0);
	wk = tensorshard(&c->lw->wk, c->tid, b->kv0, b->kv1);
	matmuldispatch(&wk, &c->st->k, b->kv0, c->kvdim, &c->st->xb, dim, actkind, acts);
	cycles(&t1);
	pool.metrics[c->tid].cyclesk += (t1 - t0);

	wv = tensorshard(&c->lw->wv, c->tid, b->kv0, b->kv1);
	cycles(&t0);
	matmuldispatch(&wv, &c->st->v, b->kv0, c->kvdim, &c->st->xb, dim, actkind, acts);
	cycles(&t1);
	pool.metrics[c->tid].cyclesv += (t1 - t0);

	if(c->lw->bv.data != nil){
		cycles(&t0);
		bv = tensorslicevec(&c->lw->bv, b->kv0, b->kv1 - b->kv0);
		for(t = 0; t < pool.ntokens; t++){
			v = tensorsliceoffset(&c->st->v, (vlong)t * c->kvdim + b->kv0, b->kv1 - b->kv0);
			vecadd(&v, &bv);
		}
		cycles(&t1);
		pool.metrics[c->tid].cyclesropenorm += (t1 - t0);
	}
	vcachewrite(c, b->kv0, b->kv1);
}

static void
attnproj(AttnCtx *c)
{
	uchar localq8[128 * sizeof(V3XAct) + 64];
	void *acts[MOE_CHUNK];
	int actkind;

	actkind = prepact(c->lw->wq.kind, (float*)c->st->xb.data, c->s->ai->dmodel, localq8, c->st->xbq8, acts,
		c->tid, c->nactive, c->sense, &pool.metrics[c->tid].syncnormred);
	attnprojq(c, actkind, acts);
	attnprojkv(c, actkind, acts);
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncproj);
}

static void
attnnormrope(AttnCtx *c)
{
	AI *ai = c->s->ai;
	int h, t, pos, half = (int)ai->ropedim / 2;
	Tensor qh, kh, qrot, krot;
	float *cosp, *sinp;
	uvlong t0, t1;

	cycles(&t0);
	for(t = 0; t < pool.ntokens; t++){
		pos = pool.startpos + t;
		cosp = ai->ropecos + ((vlong)pos * half);
		sinp = ai->ropesin + ((vlong)pos * half);

		for(h = c->b->h0; h < c->b->h1; h++){
			qh = tensorsliceoffset(&c->st->q, t * c->qdim + (vlong)h * c->headsize, c->headsize);
			if(ai->attn_output_gate)
				memmove(qh.data, (float*)c->st->qg.data + t * 2 * c->qdim + (vlong)h * 2 * c->headsize, c->headsize * sizeof(float));
			headnormbias(&qh, &c->lw->bq, &c->lw->q_norm, h, c->headsize, ai->rmsnormε);
			qrot = tensorvec(qh.data, F32, ai->ropedim);
			kernels.rope(&qrot, cosp, sinp);
		}
		for(h = c->b->kvh0; h < c->b->kvh1; h++){
			kh = tensorsliceoffset(&c->st->k, (vlong)t * c->kvdim + (vlong)h * c->headsize, c->headsize);
			headnormbias(&kh, &c->lw->bk, &c->lw->k_norm, h, c->headsize, ai->rmsnormε);
			krot = tensorvec(kh.data, F32, ai->ropedim);
			kernels.rope(&krot, cosp, sinp);
			f32tobf16vec(
				(u16int*)c->kcache->data + c->loff + ((vlong)h * ai->maxseq + pos) * c->headsize,
				(float*)kh.data, c->headsize);
		}
	}
	cycles(&t1);
	pool.metrics[c->tid].cyclesropenorm += (t1 - t0);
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
attntile(AttnCtx *c, int boff, int bntok, int kvlen, int chunk, int nchunks, int task,
	float *scores, float *to, float *tml)
{
	int nq = bntok * c->gqa, direct = (nchunks <= MAXTHREADS);
	int kvh = task / nchunks, ci = task % nchunks, p0 = ci * chunk;
	int npos = kvlen - p0, bt, g, h, qi;
	vlong koff = c->loff + ((vlong)kvh * c->s->ai->maxseq + p0) * c->headsize;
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
			qs[qi] = (float*)c->st->q.data + (vlong)(boff + bt) * c->qdim + (vlong)h * c->headsize;
			os[qi] = uto + (vlong)(bt * c->nheads + h) * c->headsize;
		}
	}

	cycles(&t2);
	kernels.attndotbf16gqa(scores, qs, (u16int*)c->kcache->data + koff, nq, npos, c->headsize, invsqrt);
	cycles(&t3);
	pool.metrics[c->tid].cyclesattndot += (t3 - t2);

	for(qi = 0; qi < nq; qi++){
		bt = qi / c->gqa;
		h = kvh * c->gqa + (qi % c->gqa);
		attnscoresoftmax(scores + (vlong)qi * npos, utml + 2 * (bt * c->nheads + h),
			os[qi], (pool.startpos + boff + bt) - p0 + 1, npos, c->headsize, direct);
	}
	cycles(&t2);
	pool.metrics[c->tid].cyclesattnsm += (t2 - t3);

	kernels.attnaccbf16gqa(os, (u16int*)c->vcache->data + koff, scores, nq, npos, c->headsize);
	cycles(&t3);
	pool.metrics[c->tid].cyclesattnacc += (t3 - t2);
}

static void
attnreduce(AttnCtx *c, int boff, int bntok, int nchunks)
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
		dst = (float*)c->st->xb.data + (vlong)(boff + bt) * c->qdim + (vlong)h * c->headsize;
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
		if(c->s->ai->attn_output_gate){
			float *gp = (float*)c->st->qg.data + (vlong)(boff + bt) * 2 * c->qdim + (vlong)h * 2 * c->headsize + c->headsize;
			for(d = 0; d < c->headsize; d++)
				dst[d] *= invl * fastsigmoidf(gp[d]);
		} else {
			for(d = 0; d < c->headsize; d++)
				dst[d] *= invl;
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

static void
attncore(AttnCtx *c)
{
	float *to = c->st->attno + (vlong)c->tid * c->slotstride * c->headsize;
	float *tml = c->st->attnml + (vlong)c->tid * c->slotstride * 2;
	float scores[MAXATTNQ * KVCHUNK];
	int maxbntok = MTP_MAX_DRAFT + 1, boff, bntok;
	uvlong t0, t1;

	if(maxbntok * c->gqa > MAXATTNQ)
		maxbntok = MAXATTNQ / c->gqa;
	if(maxbntok < 1)
		maxbntok = 1;

	for(boff = 0; boff < pool.ntokens; boff += maxbntok){
		int kvlen, chunk, nchunks, ntasks, task0, task1, task, slot;

		bntok = pool.ntokens - boff;
		if(bntok > maxbntok)
			bntok = maxbntok;
		kvlen = pool.startpos + boff + bntok;
		if(c->tid == 0)
			pool.wall.bytes_attn += (vlong)c->nkvheads * kvlen * c->headsize * 2 * (vlong)sizeof(u16int);
		attnchunks(kvlen, c->nkvheads, c->nactive, &chunk, &nchunks);
		if(nchunks > MAXTHREADS){
			for(slot = 0; slot < bntok * c->nheads; slot++){
				tml[2 * slot + 0] = -1e30f;
				tml[2 * slot + 1] = 0.0f;
			}
		}

		ntasks = c->nkvheads * nchunks;
		task0 = (c->tid * ntasks) / c->nactive;
		task1 = ((c->tid + 1) * ntasks) / c->nactive;
		cycles(&t0);
		for(task = task0; task < task1; task++)
			attntile(c, boff, bntok, kvlen, chunk, nchunks, task, scores, to, tml);
		cycles(&t1);
		pool.metrics[c->tid].cyclesattn += (t1 - t0);
		attnsyncbarrier(c);

		cycles(&t0);
		attnreduce(c, boff, bntok, nchunks);
		cycles(&t1);
		pool.metrics[c->tid].cyclesattn += (t1 - t0);
		attnsyncbarrier(c);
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
		for(t = 0; t < pool.ntokens; t++){
			xb2 = tensorsliceoffset(&st->xb2, (vlong)t * dim + b->r0, b->r1 - b->r0);
			x   = tensorsliceoffset(&st->x, (vlong)t * dim + b->r0, b->r1 - b->r0);
			vecadd(&x, &xb2);
		}
		cycles(&t2);
		*projcycles += (t1 - t0);
		pool.metrics[tid].cyclesres += (t2 - t1);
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
	vlong loff, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;

	c->s = s;
	c->st = &s->state;
	c->lw = lw;
	c->kcache = kcache;
	c->vcache = vcache;
	c->b = &pool.bounds[tid];
	c->loff = loff;
	c->nheads = (int)ai->nheads;
	c->nkvheads = (int)ai->nkvheads;
	c->gqa = c->nheads / c->nkvheads;
	c->headsize = (int)ai->dhead;
	c->qdim = (vlong)c->nheads * c->headsize;
	c->kvdim = (vlong)c->nkvheads * c->headsize;
	c->slotstride = (vlong)(MTP_MAX_DRAFT + 1) * c->nheads;
	c->tid = tid;
	c->nactive = nactive;
	c->sense = localsense;
}

void
attnstep(AISession *s, LayerWeights *lw, Tensor *kcache, Tensor *vcache, vlong loff, int tid, int nactive, int *localsense)
{
	AttnCtx c;
	vlong w0 = wallstart(tid);

	attnctxinit(&c, s, lw, kcache, vcache, loff, tid, nactive, localsense);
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
gdngatednorm(float *yh, float *zh, float *gnorm, vlong dv, float eps)
{
	float oss, oscale, swbuf[512];
	Tensor yt = tensorvec(yh, F32, (int)dv);
	Tensor nt = tensorvec(gnorm, F32, (int)dv);
	Tensor swin;

	oss = vecsumsq(&yt);
	oscale = 1.0f / (float)sqrt((double)(oss / (float)dv + eps));
	rmsnorm(&yt, &yt, &nt, oscale);
	memmove(swbuf, zh, (ulong)dv * sizeof(float));
	memmove(swbuf + dv, yh, (ulong)dv * sizeof(float));
	swin = tensorvec(swbuf, F32, (int)(2 * dv));
	swiglu(&yt, &swin);
}

static void
gdnprojshard(Tensor *w, Tensor *dst, int r0, int r1, int stride, Tensor *in, vlong dim,
	int actkind, void **acts, int tid)
{
	Tensor wslice;

	if(r1 <= r0)
		return;
	wslice = tensorshard(w, tid, r0, r1);
	matmuldispatch(&wslice, dst, r0, stride, in, dim, actkind, acts);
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
	uvlong t0, t1;

	cycles(&t0);
	actkind = prepact(c->lw->in_proj_qkv.kind, (float*)c->st->xb.data, dim, localq8, c->st->xbq8, acts,
		c->tid, c->nactive, c->sense, &pool.metrics[c->tid].syncgdnproj);
	gdnprojshard(&c->lw->in_proj_qkv, &c->st->gdn_qkv, b->gdn_qkv0, b->gdn_qkv1, c->convdim, &c->st->xb, dim, actkind, acts, c->tid);
	gdnprojshard(&c->lw->in_proj_z, &c->st->gdn_z, b->gdn_z0, b->gdn_z1, c->valdim, &c->st->xb, dim, actkind, acts, c->tid);
	gdnprojab(c);
	cycles(&t1);
	pool.metrics[c->tid].cyclesgdnproj += (t1 - t0);
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncgdnproj);
}

static void
gdnconvstep(GdnCtx *c)
{
	int K = c->s->ai->linear_kernel, t, kk;
	ThreadBounds *b = c->b;
	float *cs, *cw, *qkv;
	uvlong t0, t1;

	cycles(&t0);
	if(b->gdn_conv_r1 > b->gdn_conv_r0){
		cs = (float*)c->st->gdn_conv.data + (vlong)c->lidx * c->convdim * (K - 1);
		cw = (float*)c->lw->conv1d_w.data;
		for(t = 0; t < pool.ntokens; t++){
			qkv = (float*)c->st->gdn_qkv.data + (vlong)t * c->convdim;
			gdnconv(qkv, cs, cw, c->convdim, b->gdn_conv_r0, b->gdn_conv_r1, K);
			if(pool.verify_mode && t < pool.ntokens - 1 && c->s->gdn_conv_bak != nil){
				vlong ctot = (vlong)c->st->gdn_conv.rows * c->st->gdn_conv.cols;
				vlong rlen = b->gdn_conv_r1 - b->gdn_conv_r0;
				float *dst = c->s->gdn_conv_bak + (vlong)t * ctot + (vlong)c->lidx * c->convdim * (K - 1);
				for(kk = 0; kk < K - 1; kk++)
					memmove(dst + (vlong)kk * c->convdim + b->gdn_conv_r0, cs + (vlong)kk * c->convdim + b->gdn_conv_r0, (ulong)rlen * sizeof(float));
			}
		}
	}
	cycles(&t1);
	pool.metrics[c->tid].cyclesgdnconv += (t1 - t0);
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncgdnconv);
}

static void
gdnrecpaneled(GdnCtx *c)
{
	int nchunks = c->dv >> 5, tot = c->nvheads * nchunks;
	int idx0 = (c->tid * tot) / c->nactive, idx1 = ((c->tid + 1) * tot) / c->nactive;
	vlong panelsz = (vlong)c->dv * 32;
	float qh[256], khv[256];
	float *dtbias = (float*)c->lw->dt_bias.data, *alog = (float*)c->lw->A_log.data;
	int idx, h, ch, kh, t;

	for(idx = idx0; idx < idx1; idx++){
		vlong j0, paneloff;
		float *S;

		h = idx / nchunks;
		ch = idx % nchunks;
		j0 = (vlong)ch << 5;
		kh = h / c->r;
		paneloff = ((vlong)c->lidx * tot + idx) * panelsz;
		S = (float*)c->st->gdn_state.data + paneloff;

		for(t = 0; t < pool.ntokens; t++){
			float *qkv = (float*)c->st->gdn_qkv.data + (vlong)t * c->convdim;
			float *bp = (float*)c->st->gdn_b.data + (vlong)t * c->nvheads;
			float *ap = (float*)c->st->gdn_a.data + (vlong)t * c->nvheads;
			float *yp = (float*)c->st->gdn_y.data + (vlong)t * c->valdim;
			float beta, decay;

			gdnqknormdecay(qh, khv, qkv + kh * c->dv, qkv + c->keydim + kh * c->dv, c->dv, c->qscale,
				bp[h], ap[h], dtbias[h], alog[h], &beta, &decay);
			gdnchunk(S, qh, khv, qkv + 2 * c->keydim + h * c->dv, yp + h * c->dv, c->dv, c->dv, j0, decay, beta);
			if(pool.verify_mode && t < pool.ntokens - 1 && c->s->gdn_state_bak != nil){
				vlong stot = (vlong)c->st->gdn_state.rows * c->st->gdn_state.cols;
				copynt(c->s->gdn_state_bak + (vlong)t * stot + paneloff, S, (int)(panelsz * sizeof(float)));
			}
		}
	}
}

static void
gdnnormquantfused(GdnCtx *c)
{
	float *gnorm = (float*)c->lw->lin_norm.data;
	int nsb = c->nvheads >> 2, totu = pool.ntokens * nsb, u, t, sb, hh, h;

	for(u = c->tid; u < totu; u += c->nactive){
		float *z, *yp;
		t = u / nsb;
		sb = u % nsb;
		z = (float*)c->st->gdn_z.data + (vlong)t * c->valdim;
		yp = (float*)c->st->gdn_y.data + (vlong)t * c->valdim;
		for(hh = 0; hh < 4; hh++){
			h = sb * 4 + hh;
			gdngatednorm(yp + h * c->dv, z + h * c->dv, gnorm, c->dv, c->s->ai->rmsnormε);
		}
		quantizev3act(c->st->gdn_yq8 + ((vlong)t * nsb * 4 + sb * 4) * sizeof(V3XAct), yp + (vlong)sb * 512, 512);
	}
}

static void
gdnnormquant(GdnCtx *c)
{
	float *gnorm = (float*)c->lw->lin_norm.data;
	int h, t;

	if(c->fuseyq8){
		gdnnormquantfused(c);
		return;
	}
	for(h = c->b->gdn_h0; h < c->b->gdn_h1; h++){
		for(t = 0; t < pool.ntokens; t++){
			float *z = (float*)c->st->gdn_z.data + (vlong)t * c->valdim;
			float *yp = (float*)c->st->gdn_y.data + (vlong)t * c->valdim;
			gdngatednorm(yp + h * c->dv, z + h * c->dv, gnorm, c->dv, c->s->ai->rmsnormε);
		}
	}
}

static void
gdnrecplain(GdnCtx *c)
{
	float qh[256], khv[256];
	float *dtbias = (float*)c->lw->dt_bias.data, *alog = (float*)c->lw->A_log.data, *gnorm = (float*)c->lw->lin_norm.data;
	int h, kh, t;

	for(h = c->b->gdn_h0; h < c->b->gdn_h1; h++){
		float *S = (float*)c->st->gdn_state.data + ((vlong)c->lidx * c->nvheads + h) * c->dv * c->dv;
		kh = h / c->r;
		for(t = 0; t < pool.ntokens; t++){
			float *qkv = (float*)c->st->gdn_qkv.data + (vlong)t * c->convdim;
			float *z = (float*)c->st->gdn_z.data + (vlong)t * c->valdim;
			float *bp = (float*)c->st->gdn_b.data + (vlong)t * c->nvheads;
			float *ap = (float*)c->st->gdn_a.data + (vlong)t * c->nvheads;
			float *yp = (float*)c->st->gdn_y.data + (vlong)t * c->valdim;
			float beta, decay;

			gdnqknormdecay(qh, khv, qkv + kh * c->dv, qkv + c->keydim + kh * c->dv, c->dv, c->qscale,
				bp[h], ap[h], dtbias[h], alog[h], &beta, &decay);
			gdnhead(S, qh, khv, qkv + 2 * c->keydim + h * c->dv, z + h * c->dv, gnorm, yp + h * c->dv,
				c->dv, c->dv, decay, beta, c->s->ai->rmsnormε);
			if(pool.verify_mode && t < pool.ntokens - 1 && c->s->gdn_state_bak != nil){
				vlong stot = (vlong)c->st->gdn_state.rows * c->st->gdn_state.cols;
				float *dst = c->s->gdn_state_bak + (vlong)t * stot + ((vlong)c->lidx * c->nvheads + h) * c->dv * c->dv;
				memmove(dst, S, (ulong)(c->dv * c->dv * sizeof(float)));
			}
		}
	}
}

static void
gdnrecstep(GdnCtx *c)
{
	uvlong t0, t1;

	assert(c->dv <= 256);
	cycles(&t0);
	if(c->dv >= 32 && (c->dv & 31) == 0){
		gdnrecpaneled(c);
		cycles(&t1);
		pool.metrics[c->tid].cyclesgdnrec += (t1 - t0);
		barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncgdnrec);

		cycles(&t0);
		gdnnormquant(c);
		cycles(&t1);
		pool.metrics[c->tid].cyclesgdnrec += (t1 - t0);
		barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncgdnrec);
		return;
	}
	gdnrecplain(c);
	cycles(&t1);
	pool.metrics[c->tid].cyclesgdnrec += (t1 - t0);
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
