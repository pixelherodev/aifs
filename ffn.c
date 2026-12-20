#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

typedef struct MoeCtx MoeCtx;
struct MoeCtx {
	AISession *s;
	AIRunState *st;
	LayerWeights *lw;
	ThreadBounds *b;
	vlong dim;
	vlong moedim;
	int nused;
	int boff;
	int cnt;
	int actkind;
	int actstride;
	int w2ak;
	int w2str;
	int w2fused;
	int w2fusedok;
	uchar *actbuf;
	float *dst;
	int doshared;
	int tid;
	int nactive;
	int *sense;
};

float
fastsigmoidf(float x)
{
	if(x > 80.0f)
		return 1.0f;
	if(x < -80.0f)
		return 0.0f;
	return 1.0f / (1.0f + fastexpf(-x));
}

static void
actprepbatch(int actkind, uchar *dst, int dststride, float *src, vlong srcstride, int cols,
	int n, int tid, int nactive)
{
	int i;

	for(i = tid; i < n; i += nactive)
		actprep(actkind, dst + (vlong)i * dststride, src + (vlong)i * srcstride, cols);
}

int
prepact(int wkind, float *xbase, vlong dim, uchar *localbuf, uchar *stbuf, void **acts,
	int tid, int nactive, int *sense, uvlong *syncmetric)
{
	int actkind, stride, t;
	uchar *buf;

	if(pool.ntokens < 1 || pool.ntokens > MOE_CHUNK)
		return ACT_NONE;
	actkind = actprepkind(wkind, dim, &stride);
	if(actkind == ACT_NONE || (actkind == ACT_V3LUT && stbuf == nil))
		return ACT_NONE;
	if(pool.ntokens == 1){
		buf = align64(localbuf);
		acts[0] = buf;
		actprep(actkind, buf, xbase, (int)dim);
	} else {
		buf = stbuf;
		actprepbatch(actkind, buf, stride, xbase, dim, (int)dim, pool.ntokens, tid, nactive);
		barriersync(tid, nactive, sense, nil, syncmetric);
		for(t = 0; t < pool.ntokens; t++)
			acts[t] = buf + (vlong)t * stride;
	}
	return actkind;
}

void
matmuldispatch(Tensor *w, Tensor *out, int r0, vlong outstride, Tensor *in, vlong instride,
	int actkind, void **acts)
{
	float *outs[MOE_CHUNK], *xs[GEMM_CHUNK];
	int t, off, cnt, k;

	if(actkind != ACT_NONE && acts != nil){
		for(t = 0; t < pool.ntokens; t++)
			outs[t] = (float*)out->data + (vlong)t * outstride + r0;
		gemmbatch(outs, w, nil, acts, actkind, pool.ntokens);
		return;
	}
	for(off = 0; off < pool.ntokens; off += GEMM_CHUNK){
		cnt = pool.ntokens - off;
		if(cnt > GEMM_CHUNK)
			cnt = GEMM_CHUNK;
		for(k = 0; k < cnt; k++){
			xs[k] = (float*)in->data + (vlong)(off + k) * instride;
			outs[k] = (float*)out->data + (vlong)(off + k) * outstride + r0;
		}
		gemmbatch(outs, w, xs, nil, ACT_NONE, cnt);
	}
}

static int
pickmax(float *v, int n, float sentinel)
{
	float bestv = sentinel;
	int e, best = 0;

	for(e = 0; e < n; e++){
		if(v[e] > bestv){
			bestv = v[e];
			best = e;
		}
	}
	return best;
}

static void
moetopk(float *logits, int nexp, int nused, int normtopk, int *idx, float *wt)
{
	float maxv, sum;
	int e, k, j;

	maxv = logits[pickmax(logits, nexp, -1e30f)];
	sum = 0.0f;
	for(e = 0; e < nexp; e++){
		logits[e] = fastexpf(logits[e] - maxv);
		sum += logits[e];
	}
	if(sum > 0.0f){
		float invsum = 1.0f / sum;
		for(e = 0; e < nexp; e++)
			logits[e] *= invsum;
	}
	for(k = 0; k < nused; k++){
		idx[k] = 0;
		wt[k] = -1.0f;
	}
	for(e = 0; e < nexp; e++){
		float v = logits[e];
		if(v <= wt[nused - 1])
			continue;
		j = nused - 1;
		while(j > 0 && v > wt[j - 1]){
			wt[j] = wt[j - 1];
			idx[j] = idx[j - 1];
			j--;
		}
		wt[j] = v;
		idx[j] = e;
	}
	if(normtopk){
		sum = 0.0f;
		for(k = 0; k < nused; k++)
			sum += wt[k];
		if(sum > 0.0f){
			float invsum = 1.0f / sum;
			for(k = 0; k < nused; k++)
				wt[k] *= invsum;
		}
	}
}

static void
moeroutertopk(int tid, int nactive)
{
	AI *ai = pool.session->ai;
	AIRunState *st = &pool.session->state;
	int t, cnt = st->moe_batch_cnt > 0 ? st->moe_batch_cnt : 1;
	int nexp = (int)ai->nexperts, nused = (int)ai->nexperts_used;
	int normtopk = (ai->norm_topk_prob || ai->linear_nvheads > 0);

	for(t = tid; t < cnt; t += nactive)
		moetopk((float*)st->moe_logits.data + (vlong)t * nexp, nexp, nused, normtopk,
			st->moe_idx + t * nused, st->moe_w + t * nused);
}

void
moegroupexperts(AISession *s)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	int exp2u[512];
	int t, k, u, j, nu = 0, expert;
	int cnt = st->moe_batch_cnt > 0 ? st->moe_batch_cnt : 1;
	int nexp = (int)ai->nexperts;
	int nused = (int)ai->nexperts_used;
	int usemap = (nexp <= (int)nelem(exp2u));

	if(usemap){
		for(j = 0; j < nexp; j++)
			exp2u[j] = -1;
	}
	for(t = 0; t < cnt; t++){
		for(k = 0; k < nused; k++){
			expert = st->moe_idx[t * nused + k];
			if(usemap){
				u = exp2u[expert];
				if(u < 0){
					u = nu++;
					exp2u[expert] = u;
					st->moe_uexp[u] = expert;
					st->moe_ucnt[u] = 0;
				}
			} else {
				for(u = 0; u < nu; u++){
					if(st->moe_uexp[u] == expert)
						break;
				}
				if(u == nu){
					st->moe_uexp[nu] = expert;
					st->moe_ucnt[nu] = 0;
					nu++;
				}
			}
			j = st->moe_ucnt[u]++;
			st->moe_utok[u * MOE_CHUNK + j] = (u16int)t;
			st->moe_uslot[u * MOE_CHUNK + j] = (uchar)k;
		}
	}
	st->moe_nu = nu;
}

static void
moeroutergroup(void)
{
	pool.moecoldnext = 0;
	moegroupexperts(pool.session);
}

static void
moerouterreduction(void)
{
	pool.moecoldnext = 0;
	moeroutertopk(0, 1);
	moeroutergroup();
}

static void
moerouter(MoeCtx *c, int prepinput, uchar *localq8, V3ActLut *locallut)
{
	int nexp = (int)c->s->ai->nexperts, t;
	float *xs[MOE_CHUNK], *outs[MOE_CHUNK];
	Tensor gateslice;
	uvlong c0;

	if(c->b->gate1 > c->b->gate0){
		gateslice = tensorshard(&c->lw->gate, c->tid, c->b->gate0, c->b->gate1);
		for(t = 0; t < c->cnt; t++){
			xs[t] = (float*)c->st->xb.data + ((vlong)(c->boff + t) * c->dim);
			outs[t] = (float*)c->st->moe_logits.data + ((vlong)t * nexp) + c->b->gate0;
		}
		cycles(&c0);
		gemmbatch(outs, &gateslice, xs, nil, ACT_NONE, c->cnt);
		cycleadd(&pool.metrics[c->tid].cyclesrouter, c0);
	}

	if(c->cnt == 1){
		barriersync(c->tid, c->nactive, c->sense, moerouterreduction, &pool.metrics[c->tid].syncrouter);
		if(prepinput && c->actkind != ACT_NONE){
			c->actbuf = (c->actkind == ACT_V3LUT) ? (uchar*)locallut : align64(localq8);
			actprep(c->actkind, c->actbuf, (float*)c->st->xb.data + ((vlong)c->boff * c->dim), (int)c->dim);
		}
		return;
	}

	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncrouter);
	moeroutertopk(c->tid, c->nactive);
	if(prepinput && c->actkind != ACT_NONE){
		c->actbuf = (c->actkind == ACT_V3LUT) ? c->st->xblut : c->st->xbq8;
		actprepbatch(c->actkind, c->actbuf, c->actstride,
			(float*)c->st->xb.data + ((vlong)c->boff * c->dim), c->dim, (int)c->dim, c->cnt, c->tid, c->nactive);
	}
	barriersync(c->tid, c->nactive, c->sense, moeroutergroup, &pool.metrics[c->tid].syncrouter);
}

static void
moew13expert(MoeCtx *c, Tensor *w1s, Tensor *w3s, int br0, int br1,
	int nitems, u16int *toks, uchar *slots, float *hbdst, vlong hbstride,
	uchar *q8dst, int q8str)
{
	float hb2loc[GEMM_CHUNK * 2 * 128];
	float hbloc[128];
	float *xs[MOE_CHUNK], *outs[MOE_CHUNK], *uouts[MOE_CHUNK];
	void *acts[MOE_CHUNK];
	int r0, r1, nrows, off, sub, j, t, slotidx;
	Tensor w1, w3, hbsub, hb2sub;
	uvlong c0;

	for(r0 = br0; r0 < br1; r0 += 128){
		r1 = r0 + 128;
		if(r1 > br1)
			r1 = br1;
		nrows = r1 - r0;
		w1 = tensorslicerows(w1s, r0 - br0, r1 - br0);
		w3 = tensorslicerows(w3s, r0 - br0, r1 - br0);
		for(off = 0; off < nitems; off += GEMM_CHUNK){
			sub = nitems - off;
			if(sub > GEMM_CHUNK)
				sub = GEMM_CHUNK;
			for(j = 0; j < sub; j++){
				t = (toks != nil) ? (int)toks[off + j] : (off + j);
				xs[j] = (float*)c->st->xb.data + ((vlong)(c->boff + t) * c->dim);
				outs[j] = hb2loc + j * 2 * 128;
				uouts[j] = outs[j] + nrows;
				if(c->actkind != ACT_NONE)
					acts[j] = c->actbuf + (vlong)t * c->actstride;
			}
			cycles(&c0);
			gemmbatch(outs, &w1, xs, acts, c->actkind, sub);
			gemmbatch(uouts, &w3, xs, acts, c->actkind, sub);
			cycleadd(&pool.metrics[c->tid].cyclesswiglu, c0);

			for(j = 0; j < sub; j++){
				t = (toks != nil) ? (int)toks[off + j] : (off + j);
				slotidx = (slots != nil) ? (t * c->nused + (int)slots[off + j]) : (c->boff + t);
				hb2sub = tensorvec(outs[j], F32, 2 * nrows);
				hbsub = tensorvec((q8dst != nil) ? hbloc : (hbdst + ((vlong)slotidx * hbstride) + r0), F32, nrows);
				cycles(&c0);
				swiglu(&hbsub, &hb2sub);
				if(q8dst != nil)
					quantizev3act(q8dst + (vlong)slotidx * q8str + (vlong)(r0 >> 7) * (vlong)sizeof(V3XAct), hbloc, nrows);
				cycleadd(&pool.metrics[c->tid].cyclesact, c0);
			}
		}
	}
}

static void
moesharedgate(MoeCtx *c)
{
	Tensor xbsub, sgout;
	float sg;
	int t;

	if(c->tid != 0 || c->lw->shared_w2.data == nil)
		return;
	for(t = 0; t < c->cnt; t++){
		sg = 1.0f;
		if(c->lw->shared_gate.data != nil){
			xbsub = tensorvec((float*)c->st->xb.data + ((vlong)(c->boff + t) * c->dim), F32, c->dim);
			sgout = tensorvec(&sg, F32, 1);
			gemv(&sgout, &c->lw->shared_gate, &xbsub);
			sg = 1.0f / (1.0f + (float)exp(-(double)sg));
		}
		c->st->shared_gate_val[t] = sg;
	}
}

static void
moew13(MoeCtx *c)
{
	AIRunState *st = c->st;
	int u, expert;

	c->w2fused = (c->cnt > 1 && st->moe_nu >= 2 * c->nactive &&
		c->lw->ew1[0].shards == nil && c->w2fusedok && (c->moedim & 127) == 0);
	if(c->doshared && c->lw->sharedw1.data != nil && c->b->sharedr1 > c->b->sharedr0){
		Tensor sw1s = tensorshard(&c->lw->sharedw1, c->tid, c->b->sharedr0, c->b->sharedr1);
		Tensor sw3s = tensorshard(&c->lw->sharedw3, c->tid, c->b->sharedr0, c->b->sharedr1);
		moew13expert(c, &sw1s, &sw3s, c->b->sharedr0, c->b->sharedr1,
			c->cnt, nil, nil, (float*)st->hb.data, st->hb.cols, nil, 0);
	}
	if(st->moe_nu > 0 && c->lw->ew1[0].shards == nil){
		int step = (st->moe_nu >= 2 * c->nactive) ? 128 : 32;
		int nrt = ((int)c->moedim + step - 1) / step;
		int tot = st->moe_nu * nrt;
		int idx, rt, r0, r1;
		uchar *q8dst = c->w2fused ? st->w2q8 : nil;
		for(;;){
			Tensor ew1s, ew3s;
			idx = (int)ainc(&pool.moecoldnext) - 1;
			if(idx >= tot)
				break;
			u = idx / nrt;
			rt = idx % nrt;
			r0 = rt * step;
			r1 = r0 + step;
			if(r1 > (int)c->moedim)
				r1 = (int)c->moedim;
			expert = st->moe_uexp[u];
			ew1s = tensorslicerows(&c->lw->ew1[expert], r0, r1);
			ew3s = tensorslicerows(&c->lw->ew3[expert], r0, r1);
			moew13expert(c, &ew1s, &ew3s, r0, r1,
				st->moe_ucnt[u], st->moe_utok + u * MOE_CHUNK, st->moe_uslot + u * MOE_CHUNK,
				(float*)st->moe_hb.data, c->moedim, q8dst, c->w2str);
		}
	} else if(c->b->moeffnr1 > c->b->moeffnr0){
		for(u = 0; u < st->moe_nu; u++){
			Tensor ew1s, ew3s;
			expert = st->moe_uexp[u];
			ew1s = tensorshard(&c->lw->ew1[expert], c->tid, c->b->moeffnr0, c->b->moeffnr1);
			ew3s = tensorshard(&c->lw->ew3[expert], c->tid, c->b->moeffnr0, c->b->moeffnr1);
			moew13expert(c, &ew1s, &ew3s, c->b->moeffnr0, c->b->moeffnr1,
				st->moe_ucnt[u], st->moe_utok + u * MOE_CHUNK, st->moe_uslot + u * MOE_CHUNK,
				(float*)st->moe_hb.data, c->moedim, nil, 0);
		}
	}
	moesharedgate(c);
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncswiglu);
}

static void
moew2prep(MoeCtx *c, int w2ak, int w2str, int sw2ak, int sw2str,
	uchar *localw2, uchar *localsw2, uchar **w2bufout, uchar **sw2bufout)
{
	AIRunState *st = c->st;
	int totslots = c->cnt * c->nused;
	int localok = (c->cnt == 1 && w2ak != ACT_V3LUT && sw2ak != ACT_V3LUT &&
		(w2ak == ACT_NONE || c->nused * w2str <= (int)(128 * sizeof(V3XAct))) &&
		(sw2ak == ACT_NONE || sw2str <= (int)(128 * sizeof(V3XAct))));
	uchar *w2buf = nil, *sw2buf = nil;

	if(localok){
		if(w2ak != ACT_NONE){
			w2buf = align64(localw2);
			actprepbatch(w2ak, w2buf, w2str, (float*)st->moe_hb.data, c->moedim, (int)c->moedim, c->nused, 0, 1);
		}
		if(sw2ak != ACT_NONE){
			sw2buf = align64(localsw2);
			actprep(sw2ak, sw2buf, (float*)st->hb.data + ((vlong)c->boff * st->hb.cols), (int)c->lw->shared_w2.cols);
		}
	} else {
		int needprep = 0;
		if(w2ak != ACT_NONE){
			w2buf = (w2ak == ACT_V3LUT) ? st->w2lut : st->w2q8;
			if(!c->w2fused){
				actprepbatch(w2ak, w2buf, w2str, (float*)st->moe_hb.data, c->moedim, (int)c->moedim, totslots, c->tid, c->nactive);
				needprep = 1;
			}
		}
		if(sw2ak != ACT_NONE){
			sw2buf = (sw2ak == ACT_V3LUT) ? st->xblut : st->xbq8;
			actprepbatch(sw2ak, sw2buf, sw2str, (float*)st->hb.data + ((vlong)c->boff * st->hb.cols),
				st->hb.cols, (int)c->lw->shared_w2.cols, c->cnt, c->tid, c->nactive);
			needprep = 1;
		}
		if(needprep)
			barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncswiglu);
	}
	*w2bufout = w2buf;
	*sw2bufout = sw2buf;
}

static void
moew2expert(MoeCtx *c, Tensor *w2s, int r0, int r1, int ak, int astr, uchar *abuf,
	int nitems, u16int *toks, uchar *slots, float *xbase, vlong xstride, float *weights)
{
	int nrows = r1 - r0, off, sub, j, t, idx;
	float outloc[GEMM_CHUNK * 128];
	float *xs[MOE_CHUNK], *outs[MOE_CHUNK];
	void *acts[MOE_CHUNK];
	Tensor w2slice;
	uvlong c0;

	w2slice = tensorslicerows(w2s, r0 - c->b->r0, r1 - c->b->r0);
	for(off = 0; off < nitems; off += GEMM_CHUNK){
		sub = nitems - off;
		if(sub > GEMM_CHUNK)
			sub = GEMM_CHUNK;
		for(j = 0; j < sub; j++){
			t = (toks != nil) ? (int)toks[off + j] : (off + j);
			idx = (slots != nil) ? (t * c->nused + (int)slots[off + j]) : (c->boff + t);
			xs[j] = xbase + (vlong)idx * xstride;
			outs[j] = outloc + j * 128;
			if(ak != ACT_NONE)
				acts[j] = abuf + (vlong)((slots != nil) ? idx : t) * astr;
		}
		cycles(&c0);
		gemmbatch(outs, &w2slice, xs, acts, ak, sub);
		cycleadd(&pool.metrics[c->tid].cyclesw2, c0);

		cycles(&c0);
		for(j = 0; j < sub; j++){
			t = (toks != nil) ? (int)toks[off + j] : (off + j);
			idx = (slots != nil) ? (t * c->nused + (int)slots[off + j]) : t;
			vecaddscaled(c->dst + ((vlong)(c->boff + t) * c->dim) + r0, outs[j], nrows, weights[idx]);
		}
		cycleadd(&pool.metrics[c->tid].cyclesres, c0);
	}
}

static void
moew2(MoeCtx *c)
{
	AIRunState *st = c->st;
	int nu = st->moe_nu, w2str = 0, sw2str = 0, r0, r1, u;
	int w2ak = (nu > 0) ? actprepkind(c->lw->ew2[st->moe_uexp[0]].kind, c->moedim, &w2str) : ACT_NONE;
	int sw2ak = (c->doshared && c->lw->shared_w2.data != nil) ? actprepkind(c->lw->shared_w2.kind, c->lw->shared_w2.cols, &sw2str) : ACT_NONE;
	uchar localw2[128 * sizeof(V3XAct) + 64], localsw2[128 * sizeof(V3XAct) + 64];
	uchar *w2buf, *sw2buf;

	moew2prep(c, w2ak, w2str, sw2ak, sw2str, localw2, localsw2, &w2buf, &sw2buf);
	for(r0 = c->b->r0; r0 < c->b->r1; r0 += 128){
		r1 = r0 + 128;
		if(r1 > c->b->r1)
			r1 = c->b->r1;
		for(u = 0; u < nu; u++){
			Tensor ew2s = tensorshard(&c->lw->ew2[st->moe_uexp[u]], c->tid, c->b->r0, c->b->r1);
			moew2expert(c, &ew2s, r0, r1, w2ak, w2str, w2buf,
				st->moe_ucnt[u], st->moe_utok + u * MOE_CHUNK, st->moe_uslot + u * MOE_CHUNK,
				(float*)st->moe_hb.data, c->moedim, st->moe_w);
		}
		if(c->doshared && c->lw->shared_w2.data != nil){
			Tensor sw2s = tensorshard(&c->lw->shared_w2, c->tid, c->b->r0, c->b->r1);
			moew2expert(c, &sw2s, r0, r1, sw2ak, sw2str, sw2buf,
				c->cnt, nil, nil, (float*)st->hb.data, st->hb.cols, st->shared_gate_val);
		}
	}
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncffn);
}

static void
moectxinit(MoeCtx *c, AISession *s, LayerWeights *lw, float *dst, int doshared,
	int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	int i;

	memset(c, 0, sizeof(*c));
	c->s = s;
	c->st = &s->state;
	c->lw = lw;
	c->b = &pool.bounds[tid];
	c->dim = ai->dmodel;
	c->moedim = ai->moe_dff;
	c->nused = (int)ai->nexperts_used;
	c->actkind = actprepkind(lw->ew1[0].kind, c->dim, &c->actstride);
	c->w2ak = (lw->ew2 != nil) ? actprepkind(lw->ew2[0].kind, c->moedim, &c->w2str) : ACT_NONE;
	/* moew13 preps every expert's activations as one ACT_V3Q8 block when
	 * w2fused is set and moew2 then skips its own prep; a layer mixing ew2
	 * act formats (e.g. Q4_K128 + D2_5H_K64) would read buffers that were
	 * never written, so fusion requires every expert to agree. */
	c->w2fusedok = (lw->ew2 != nil);
	for(i = 0; i < (int)ai->nexperts && c->w2fusedok; i++){
		int w2str = 0;
		c->w2fusedok = (actprepkind(lw->ew2[i].kind, c->moedim, &w2str) == ACT_V3Q8);
	}
	c->dst = dst;
	c->doshared = doshared;
	c->tid = tid;
	c->nactive = nactive;
	c->sense = localsense;
}

static void
moechunk(MoeCtx *c, int prepinput, int zerodst, int routeraux, int waux, uchar *localq8, V3ActLut *locallut,
	void (*afterrouter)(void*, int), void *hookctx)
{
	vlong w0;
	int t;

	if(c->tid == 0)
		c->st->moe_batch_cnt = c->cnt;
	w0 = wallstart(c->tid);
	moerouter(c, prepinput, localq8, locallut);
	metricstep(c->tid, M_ROUTER, c->s, c->lw, &w0, routeraux);
	if(afterrouter != nil){
		if(c->tid == 0)
			afterrouter(hookctx, 0);
		barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncrouter);
		if(c->tid == 0)
			afterrouter(hookctx, 1);
	}
	if(afterrouter == nil || c->st->moe_nu > 0){
		moew13(c);
		metricstep(c->tid, M_MOEW13, c->s, c->lw, &w0, waux);
		if(zerodst && c->b->r1 > c->b->r0){
			for(t = 0; t < c->cnt; t++)
				memset(c->dst + ((vlong)(c->boff + t) * c->dim) + c->b->r0, 0, (ulong)(c->b->r1 - c->b->r0) * sizeof(float));
		}
		moew2(c);
		metricstep(c->tid, M_MOEW2, c->s, c->lw, &w0, waux);
	}
}

void
moeroutedstep(AISession *s, LayerWeights *lw, uchar *preq8, int preq8str, float *dst,
	int tid, int nactive, int *localsense, void (*afterrouter)(void*, int), void *hookctx)
{
	MoeCtx c;
	uchar localq8[128 * sizeof(V3XAct) + 64];
	V3ActLut locallut;
	int prepinput;

	moectxinit(&c, s, lw, dst, 0, tid, nactive, localsense);
	c.cnt = pool.ntokens;
	prepinput = (c.actkind != ACT_V3Q8);
	if(!prepinput){
		c.actbuf = preq8;
		c.actstride = preq8str;
	}
	moechunk(&c, prepinput, 1, 1, 0, localq8, &locallut, afterrouter, hookctx);
}

void
moeroutercpudecode(AISession *s, int cnt)
{
	AIRunState *st = &s->state;

	st->moe_batch_cnt = cnt;
	moeroutertopk(0, 1);
	moeroutergroup();
}

void
moeroutercpuparse(int tid, int nactive, int *localsense)
{
	moeroutertopk(tid, nactive);
	barriersync(tid, nactive, localsense, moeroutergroup, &pool.metrics[tid].syncrouter);
}

enum { COLDMAX = 32 };
static float coldacc[MAXTHREADS][COLDMAX * 2048];

static int
moecoldexp(MoeCtx *c)
{
	AIRunState *st = c->st;
	int nu = st->moe_nu, dim = (int)c->dim, moedim = (int)c->moedim;
	int cnt = c->cnt, w2str = c->w2str, u, r0, r1, nrows, j, t, ti;
	float *acc = coldacc[c->tid];
	float hb2loc[COLDMAX * 2 * 128], hbloc[128], w2outbuf[COLDMAX * 128];
	uchar w2q8raw[COLDMAX * 8 * sizeof(V3XAct) + 64], *w2q8 = align64(w2q8raw);
	float *outs[COLDMAX], *uouts[COLDMAX], *xs[COLDMAX], *w2outs[COLDMAX];
	void *acts[COLDMAX], *w2acts[COLDMAX];
	uvlong c0;

	if(cnt <= 0 || cnt > COLDMAX || dim > 2048 || moedim > 1024 || (moedim & 127) != 0)
		return 0;
	if(nu < c->nactive || nu > (int)nelem(pool.moecoldord) || c->lw->ew1[0].shards != nil || c->lw->ew2[0].shards != nil || !c->w2fusedok)
		return 0;

	memset(acc, 0, (ulong)(cnt * dim) * sizeof(float));
	for(;;){
		int expert, nitems, idx;
		u16int *toks;
		uchar *slots;

		idx = (int)ainc(&pool.moecoldnext) - 1;
		if(idx >= nu)
			break;
		u = pool.moecoldord[idx];
		expert = st->moe_uexp[u];
		nitems = st->moe_ucnt[u];
		assert(nitems > 0 && nitems <= COLDMAX);
		toks = st->moe_utok + u * MOE_CHUNK;
		slots = st->moe_uslot + u * MOE_CHUNK;

		for(r0 = 0; r0 < moedim; r0 += 128){
			Tensor w1, w3, hb2sub, hbsub;
			r1 = r0 + 128;
			nrows = r1 - r0;
			w1 = tensorslicerows(&c->lw->ew1[expert], r0, r1);
			w3 = tensorslicerows(&c->lw->ew3[expert], r0, r1);
			for(j = 0; j < nitems; j++){
				t = (int)toks[j];
				xs[j] = (float*)st->xb.data + (vlong)t * dim;
				outs[j] = hb2loc + j * 2 * 128;
				uouts[j] = outs[j] + nrows;
				if(c->actkind != ACT_NONE)
					acts[j] = c->actbuf + (vlong)t * c->actstride;
			}
			cycles(&c0);
			gemmbatch(outs, &w1, xs, acts, c->actkind, nitems);
			gemmbatch(uouts, &w3, xs, acts, c->actkind, nitems);
			cycleadd(&pool.metrics[c->tid].cyclesswiglu, c0);
			for(j = 0; j < nitems; j++){
				hb2sub = tensorvec(outs[j], F32, 2 * nrows);
				hbsub = tensorvec(hbloc, F32, nrows);
				cycles(&c0);
				swiglu(&hbsub, &hb2sub);
				quantizev3act(w2q8 + (vlong)j * w2str + (vlong)(r0 >> 7) * (vlong)sizeof(V3XAct), hbloc, nrows);
				cycleadd(&pool.metrics[c->tid].cyclesact, c0);
			}
		}

		for(j = 0; j < nitems; j++){
			w2acts[j] = w2q8 + (vlong)j * w2str;
			w2outs[j] = w2outbuf + j * 128;
		}
		for(r0 = 0; r0 < dim; r0 += 128){
			Tensor w2;
			r1 = r0 + 128;
			if(r1 > dim)
				r1 = dim;
			w2 = tensorslicerows(&c->lw->ew2[expert], r0, r1);
			cycles(&c0);
			gemmbatch(w2outs, &w2, nil, w2acts, ACT_V3Q8, nitems);
			cycleadd(&pool.metrics[c->tid].cyclesw2, c0);
			for(j = 0; j < nitems; j++){
				t = (int)toks[j];
				vecaddscaled(acc + t * dim + r0, w2outs[j], r1 - r0, st->moe_w[t * c->nused + (int)slots[j]]);
			}
		}
	}

	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncswiglu);
	if(c->b->r1 > c->b->r0){
		int nr = c->b->r1 - c->b->r0;
		for(t = 0; t < cnt; t++){
			float *dp = c->dst + (vlong)t * dim + c->b->r0;
			memmove(dp, coldacc[0] + t * dim + c->b->r0, (ulong)nr * sizeof(float));
			for(ti = 1; ti < c->nactive; ti++)
				vecaddscaled(dp, coldacc[ti] + t * dim + c->b->r0, nr, 1.0f);
		}
	}
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncffn);
	return 1;
}

void
moecoldstep(AISession *s, LayerWeights *lw, uchar *preq8, int preq8str, float *dst,
	int tid, int nactive, int *localsense)
{
	MoeCtx c;
	uchar localq8[128 * sizeof(V3XAct) + 64];
	V3ActLut locallut;
	vlong w0;
	int t;

	moectxinit(&c, s, lw, dst, 0, tid, nactive, localsense);
	c.cnt = pool.ntokens;
	if(c.actkind == ACT_V3Q8){
		c.actbuf = preq8;
		c.actstride = preq8str;
	} else if(c.actkind != ACT_NONE){
		if(c.cnt == 1){
			c.actbuf = (c.actkind == ACT_V3LUT) ? (uchar*)&locallut : align64(localq8);
			actprep(c.actkind, c.actbuf, (float*)c.st->xb.data, (int)c.dim);
		} else {
			c.actbuf = (c.actkind == ACT_V3LUT) ? c.st->xblut : c.st->xbq8;
			actprepbatch(c.actkind, c.actbuf, c.actstride,
				(float*)c.st->xb.data, c.dim, (int)c.dim, c.cnt, tid, nactive);
			barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncrouter);
		}
	}
	w0 = wallstart(tid);
	if(moecoldexp(&c)){
		metricstep(tid, M_MOEW13, s, lw, &w0, 0);
		return;
	}
	moew13(&c);
	metricstep(tid, M_MOEW13, s, lw, &w0, 0);
	if(c.b->r1 > c.b->r0){
		for(t = 0; t < c.cnt; t++)
			memset(c.dst + ((vlong)t * c.dim) + c.b->r0, 0, (ulong)(c.b->r1 - c.b->r0) * sizeof(float));
	}
	moew2(&c);
	metricstep(tid, M_MOEW2, s, lw, &w0, 0);
}

static void
moeffnstep(AISession *s, LayerWeights *lw, int tid, int nactive, int *localsense)
{
	MoeCtx c;
	uchar localq8[128 * sizeof(V3XAct) + 64];
	V3ActLut locallut;
	int boff, cnt, ishc = (s->ai->arch == AQWEN4);
	float *dst = ishc ? (float*)s->state.xb2.data : (float*)s->state.x.data;

	assert(lw->gate.data != nil && lw->ew1 != nil && lw->ew3 != nil && lw->ew2 != nil);
	moectxinit(&c, s, lw, dst, 1, tid, nactive, localsense);

	for(boff = 0; boff < pool.ntokens; boff += MOE_CHUNK){
		cnt = pool.ntokens - boff;
		if(cnt > MOE_CHUNK)
			cnt = MOE_CHUNK;
		c.boff = boff;
		c.cnt = cnt;
		moechunk(&c, 1, ishc, 0, 1, localq8, &locallut, nil, nil);
	}
}

static void
ffndensew13(AISession *s, LayerWeights *lw, int tid, int nactive, int *localsense)
{
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = s->ai->dmodel, hiddendim = s->ai->dff;
	Tensor w1s, w3s, gsub, usub, hbsub, hb2sub, xbsub;
	uvlong c0;
	int t, nrows = b->ffnr1 - b->ffnr0;

	if(nrows > 0){
		w1s = tensorshard(&lw->w1, tid, b->ffnr0, b->ffnr1);
		w3s = tensorshard(&lw->w3, tid, b->ffnr0, b->ffnr1);
		for(t = 0; t < pool.ntokens; t++){
			hb2sub = tensorvec((float*)st->hb2.data + (t * 2 * hiddendim) + (2 * b->ffnr0), F32, 2 * nrows);
			gsub   = tensorvec((float*)hb2sub.data, F32, nrows);
			usub   = tensorvec((float*)hb2sub.data + nrows, F32, nrows);
			xbsub  = tensorvec((float*)st->xb.data + (t * dim), F32, dim);
			hbsub  = tensorvec((float*)st->hb.data + (t * hiddendim) + b->ffnr0, F32, nrows);
			cycles(&c0);
			gemv(&gsub, &w1s, &xbsub);
			gemv(&usub, &w3s, &xbsub);
			cycleadd(&pool.metrics[tid].cyclesswiglu, c0);
			cycles(&c0);
			swiglu(&hbsub, &hb2sub);
			cycleadd(&pool.metrics[tid].cyclesact, c0);
		}
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncswiglu);
}

static void
ffndensew2(AISession *s, LayerWeights *lw, int tid, int nactive, int *localsense)
{
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = s->ai->dmodel, hiddendim = s->ai->dff;
	Tensor w2s, hbsub, xbsub, xsub;
	uvlong c0;
	int t, nrows = b->r1 - b->r0;

	if(nrows > 0){
		w2s = tensorshard(&lw->w2, tid, b->r0, b->r1);
		cycles(&c0);
		for(t = 0; t < pool.ntokens; t++){
			xbsub = tensorvec((float*)st->xb.data + (t * dim) + b->r0, F32, nrows);
			hbsub = tensorvec((float*)st->hb.data + (t * hiddendim), F32, hiddendim);
			gemv(&xbsub, &w2s, &hbsub);
		}
		cycleadd(&pool.metrics[tid].cyclesw2, c0);

		cycles(&c0);
		for(t = 0; t < pool.ntokens; t++){
			xbsub = tensorvec((float*)st->xb.data + (t * dim) + b->r0, F32, nrows);
			xsub  = tensorvec((float*)st->x.data + (t * dim) + b->r0, F32, nrows);
			vecadd(&xsub, &xbsub);
		}
		cycleadd(&pool.metrics[tid].cyclesres, c0);
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncffn);
}

void
ffnstep(AISession *s, LayerWeights *lw, int tid, int nactive, int *localsense)
{
	vlong w0;

	assert(s != nil && lw != nil);
	if(lw->is_moe){
		moeffnstep(s, lw, tid, nactive, localsense);
		return;
	}
	assert(lw->w1.data != nil && lw->w3.data != nil && lw->w2.data != nil);
	w0 = wallstart(tid);
	ffndensew13(s, lw, tid, nactive, localsense);
	metricstep(tid, M_W13, s, lw, &w0, 0);
	ffndensew2(s, lw, tid, nactive, localsense);
	metricstep(tid, M_W2, s, lw, &w0, 0);
}
