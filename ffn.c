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
		for(t = tid; t < pool.ntokens; t += nactive)
			actprep(actkind, buf + (vlong)t * stride, xbase + (vlong)t * dim, (int)dim);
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
	int e, k, best;

	if(normtopk){
		for(k = 0; k < nused; k++){
			best = pickmax(logits, nexp, -1e30f);
			idx[k] = best;
			wt[k] = logits[best];
			logits[best] = -1e30f;
		}
		maxv = wt[0];
		sum = 0.0f;
		for(k = 0; k < nused; k++){
			wt[k] = fastexpf(wt[k] - maxv);
			sum += wt[k];
		}
		if(sum > 0.0f){
			float invsum = 1.0f / sum;
			for(k = 0; k < nused; k++)
				wt[k] *= invsum;
		}
		return;
	}

	maxv = logits[pickmax(logits, nexp, -1e30f)];
	sum = 0.0f;
	for(e = 0; e < nexp; e++){
		logits[e] = fastexpf(logits[e] - maxv);
		sum += logits[e];
	}
	for(k = 0; k < nused; k++){
		best = pickmax(logits, nexp, -1.0f);
		idx[k] = best;
		wt[k] = logits[best] / sum;
		logits[best] = -1.0f;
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

static void
moeroutergroup(void)
{
	AI *ai = pool.session->ai;
	AIRunState *st = &pool.session->state;
	int t, k, u, j, nu = 0, expert;
	int cnt = st->moe_batch_cnt > 0 ? st->moe_batch_cnt : 1;
	int nused = (int)ai->nexperts_used;

	for(t = 0; t < cnt; t++){
		for(k = 0; k < nused; k++){
			expert = st->moe_idx[t * nused + k];
			for(u = 0; u < nu; u++){
				if(st->moe_uexp[u] == expert)
					break;
			}
			if(u == nu){
				st->moe_uexp[nu] = expert;
				st->moe_ucnt[nu] = 0;
				nu++;
			}
			j = st->moe_ucnt[u]++;
			st->moe_utok[u * MOE_CHUNK + j] = (u16int)t;
			st->moe_uslot[u * MOE_CHUNK + j] = (uchar)k;
		}
	}
	st->moe_nu = nu;
}

static void
moerouterreduction(void)
{
	moeroutertopk(0, 1);
	moeroutergroup();
}

static void
moerouter(MoeCtx *c, int prepinput, uchar *localq8, V3ActLut *locallut)
{
	int nexp = (int)c->s->ai->nexperts, t;
	float *xs[MOE_CHUNK], *outs[MOE_CHUNK];
	Tensor gateslice;
	uvlong t0, t1;

	if(c->b->gate1 > c->b->gate0){
		gateslice = tensorshard(&c->lw->gate, c->tid, c->b->gate0, c->b->gate1);
		for(t = 0; t < c->cnt; t++){
			xs[t] = (float*)c->st->xb.data + ((vlong)(c->boff + t) * c->dim);
			outs[t] = (float*)c->st->moe_logits.data + ((vlong)t * nexp) + c->b->gate0;
		}
		cycles(&t0);
		gemmbatch(outs, &gateslice, xs, nil, ACT_NONE, c->cnt);
		cycles(&t1);
		pool.metrics[c->tid].cyclesrouter += (t1 - t0);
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
		for(t = c->tid; t < c->cnt; t += c->nactive)
			actprep(c->actkind, c->actbuf + (vlong)t * c->actstride, (float*)c->st->xb.data + ((vlong)(c->boff + t) * c->dim), (int)c->dim);
	}
	barriersync(c->tid, c->nactive, c->sense, moeroutergroup, &pool.metrics[c->tid].syncrouter);
}

static void
moew13expert(MoeCtx *c, Tensor *w1s, Tensor *w3s, int br0, int br1,
	int nitems, u16int *toks, uchar *slots, float *hbdst, vlong hbstride)
{
	float hb2loc[GEMM_CHUNK * 2 * 128];
	float *xs[MOE_CHUNK], *outs[MOE_CHUNK], *uouts[MOE_CHUNK];
	void *acts[MOE_CHUNK];
	int r0, r1, nrows, off, sub, j, t, slotidx;
	Tensor w1, w3, hbsub, hb2sub;
	uvlong t0, t1;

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
			cycles(&t0);
			gemmbatch(outs, &w1, xs, acts, c->actkind, sub);
			gemmbatch(uouts, &w3, xs, acts, c->actkind, sub);
			cycles(&t1);
			pool.metrics[c->tid].cyclesswiglu += (t1 - t0);

			for(j = 0; j < sub; j++){
				t = (toks != nil) ? (int)toks[off + j] : (off + j);
				slotidx = (slots != nil) ? (t * c->nused + (int)slots[off + j]) : (c->boff + t);
				hb2sub = tensorvec(outs[j], F32, 2 * nrows);
				hbsub = tensorvec(hbdst + ((vlong)slotidx * hbstride) + r0, F32, nrows);
				cycles(&t0);
				swiglu(&hbsub, &hb2sub);
				cycles(&t1);
				pool.metrics[c->tid].cyclesact += (t1 - t0);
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

	if(c->doshared && c->lw->sharedw1.data != nil && c->b->sharedr1 > c->b->sharedr0){
		Tensor sw1s = tensorshard(&c->lw->sharedw1, c->tid, c->b->sharedr0, c->b->sharedr1);
		Tensor sw3s = tensorshard(&c->lw->sharedw3, c->tid, c->b->sharedr0, c->b->sharedr1);
		moew13expert(c, &sw1s, &sw3s, c->b->sharedr0, c->b->sharedr1,
			c->cnt, nil, nil, (float*)st->hb.data, st->hb.cols);
	}
	if(c->b->moeffnr1 > c->b->moeffnr0){
		for(u = 0; u < st->moe_nu; u++){
			Tensor ew1s, ew3s;
			expert = st->moe_uexp[u];
			ew1s = tensorshard(&c->lw->ew1[expert], c->tid, c->b->moeffnr0, c->b->moeffnr1);
			ew3s = tensorshard(&c->lw->ew3[expert], c->tid, c->b->moeffnr0, c->b->moeffnr1);
			moew13expert(c, &ew1s, &ew3s, c->b->moeffnr0, c->b->moeffnr1,
				st->moe_ucnt[u], st->moe_utok + u * MOE_CHUNK, st->moe_uslot + u * MOE_CHUNK,
				(float*)st->moe_hb.data, c->moedim);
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
	int slot, totslots = c->cnt * c->nused, t;
	int localok = (c->cnt == 1 && w2ak != ACT_V3LUT && sw2ak != ACT_V3LUT &&
		(w2ak == ACT_NONE || c->nused * w2str <= (int)(128 * sizeof(V3XAct))) &&
		(sw2ak == ACT_NONE || sw2str <= (int)(128 * sizeof(V3XAct))));
	uchar *w2buf = nil, *sw2buf = nil;

	if(localok){
		if(w2ak != ACT_NONE){
			w2buf = align64(localw2);
			for(slot = 0; slot < c->nused; slot++)
				actprep(w2ak, w2buf + (vlong)slot * w2str, (float*)st->moe_hb.data + ((vlong)slot * c->moedim), (int)c->moedim);
		}
		if(sw2ak != ACT_NONE){
			sw2buf = align64(localsw2);
			actprep(sw2ak, sw2buf, (float*)st->hb.data + ((vlong)c->boff * st->hb.cols), (int)c->lw->shared_w2.cols);
		}
	} else {
		if(w2ak != ACT_NONE){
			w2buf = (w2ak == ACT_V3LUT) ? st->w2lut : st->w2q8;
			for(slot = c->tid; slot < totslots; slot += c->nactive)
				actprep(w2ak, w2buf + (vlong)slot * w2str, (float*)st->moe_hb.data + ((vlong)slot * c->moedim), (int)c->moedim);
		}
		if(sw2ak != ACT_NONE){
			sw2buf = (sw2ak == ACT_V3LUT) ? st->xblut : st->xbq8;
			for(t = c->tid; t < c->cnt; t += c->nactive)
				actprep(sw2ak, sw2buf + (vlong)t * sw2str, (float*)st->hb.data + ((vlong)(c->boff + t) * st->hb.cols), (int)c->lw->shared_w2.cols);
		}
		if(w2ak != ACT_NONE || sw2ak != ACT_NONE)
			barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncswiglu);
	}
	*w2bufout = w2buf;
	*sw2bufout = sw2buf;
}

static void
moew2routed(MoeCtx *c, int r0, int r1, int w2ak, int w2str, uchar *w2buf)
{
	AIRunState *st = c->st;
	int nrows = r1 - r0, u, off, sub, j, t, k, expert, ecnt;
	float outloc[GEMM_CHUNK * 128];
	float *xs[MOE_CHUNK], *outs[MOE_CHUNK];
	void *acts[MOE_CHUNK];
	Tensor ew2s, w2slice;
	uvlong t0, t1;

	for(u = 0; u < st->moe_nu; u++){
		expert = st->moe_uexp[u];
		ecnt = st->moe_ucnt[u];
		ew2s = tensorshard(&c->lw->ew2[expert], c->tid, c->b->r0, c->b->r1);
		w2slice = tensorslicerows(&ew2s, r0 - c->b->r0, r1 - c->b->r0);
		for(off = 0; off < ecnt; off += GEMM_CHUNK){
			sub = ecnt - off;
			if(sub > GEMM_CHUNK)
				sub = GEMM_CHUNK;
			for(j = 0; j < sub; j++){
				t = st->moe_utok[u * MOE_CHUNK + off + j];
				k = st->moe_uslot[u * MOE_CHUNK + off + j];
				xs[j] = (float*)st->moe_hb.data + ((vlong)(t * c->nused + k) * c->moedim);
				outs[j] = outloc + j * 128;
				if(w2ak != ACT_NONE)
					acts[j] = w2buf + (vlong)(t * c->nused + k) * w2str;
			}
			cycles(&t0);
			gemmbatch(outs, &w2slice, xs, acts, w2ak, sub);
			cycles(&t1);
			pool.metrics[c->tid].cyclesw2 += (t1 - t0);

			cycles(&t0);
			for(j = 0; j < sub; j++){
				t = st->moe_utok[u * MOE_CHUNK + off + j];
				k = st->moe_uslot[u * MOE_CHUNK + off + j];
				vecaddscaled(c->dst + ((vlong)(c->boff + t) * c->dim) + r0, outs[j], nrows, st->moe_w[t * c->nused + k]);
			}
			cycles(&t1);
			pool.metrics[c->tid].cyclesres += (t1 - t0);
		}
	}
}

static void
moew2shared(MoeCtx *c, int r0, int r1, int sw2ak, int sw2str, uchar *sw2buf)
{
	AIRunState *st = c->st;
	int nrows = r1 - r0, off, sub, t;
	float outloc[GEMM_CHUNK * 128];
	float *xs[MOE_CHUNK], *outs[MOE_CHUNK];
	void *acts[MOE_CHUNK];
	Tensor sw2s, w2slice;
	uvlong t0, t1;

	sw2s = tensorshard(&c->lw->shared_w2, c->tid, c->b->r0, c->b->r1);
	w2slice = tensorslicerows(&sw2s, r0 - c->b->r0, r1 - c->b->r0);
	for(off = 0; off < c->cnt; off += GEMM_CHUNK){
		sub = c->cnt - off;
		if(sub > GEMM_CHUNK)
			sub = GEMM_CHUNK;
		for(t = 0; t < sub; t++){
			xs[t] = (float*)st->hb.data + ((vlong)(c->boff + off + t) * st->hb.cols);
			outs[t] = outloc + t * 128;
			if(sw2ak != ACT_NONE)
				acts[t] = sw2buf + (vlong)(off + t) * sw2str;
		}
		cycles(&t0);
		gemmbatch(outs, &w2slice, xs, acts, sw2ak, sub);
		cycles(&t1);
		pool.metrics[c->tid].cyclesw2 += (t1 - t0);

		cycles(&t0);
		for(t = 0; t < sub; t++)
			vecaddscaled(c->dst + ((vlong)(c->boff + off + t) * c->dim) + r0, outs[t], nrows, st->shared_gate_val[off + t]);
		cycles(&t1);
		pool.metrics[c->tid].cyclesres += (t1 - t0);
	}
}

static void
moew2(MoeCtx *c)
{
	int nu = c->st->moe_nu, w2str = 0, sw2str = 0, r0, r1;
	int w2ak = (nu > 0) ? actprepkind(c->lw->ew2[c->st->moe_uexp[0]].kind, c->moedim, &w2str) : ACT_NONE;
	int sw2ak = (c->doshared && c->lw->shared_w2.data != nil) ? actprepkind(c->lw->shared_w2.kind, c->lw->shared_w2.cols, &sw2str) : ACT_NONE;
	uchar localw2[128 * sizeof(V3XAct) + 64], localsw2[128 * sizeof(V3XAct) + 64];
	uchar *w2buf, *sw2buf;

	moew2prep(c, w2ak, w2str, sw2ak, sw2str, localw2, localsw2, &w2buf, &sw2buf);
	for(r0 = c->b->r0; r0 < c->b->r1; r0 += 128){
		r1 = r0 + 128;
		if(r1 > c->b->r1)
			r1 = c->b->r1;
		moew2routed(c, r0, r1, w2ak, w2str, w2buf);
		if(c->doshared && c->lw->shared_w2.data != nil)
			moew2shared(c, r0, r1, sw2ak, sw2str, sw2buf);
	}
	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncffn);
}

static void
moectxinit(MoeCtx *c, AISession *s, LayerWeights *lw, float *dst, int doshared,
	int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;

	memset(c, 0, sizeof(*c));
	c->s = s;
	c->st = &s->state;
	c->lw = lw;
	c->b = &pool.bounds[tid];
	c->dim = ai->dmodel;
	c->moedim = ai->moe_dff;
	c->nused = (int)ai->nexperts_used;
	c->actkind = actprepkind(lw->ew1[0].kind, c->dim, &c->actstride);
	c->dst = dst;
	c->doshared = doshared;
	c->tid = tid;
	c->nactive = nactive;
	c->sense = localsense;
}

void
moeroutedstep(AISession *s, LayerWeights *lw, uchar *preq8, int preq8str, float *dst,
	int tid, int nactive, int *localsense)
{
	MoeCtx c;
	uchar localq8[128 * sizeof(V3XAct) + 64];
	V3ActLut locallut;
	vlong w0;
	int t, prepinput;

	moectxinit(&c, s, lw, dst, 0, tid, nactive, localsense);
	c.cnt = pool.ntokens;
	prepinput = (c.actkind != ACT_V3Q8);
	if(!prepinput){
		c.actbuf = preq8;
		c.actstride = preq8str;
	}
	if(tid == 0)
		c.st->moe_batch_cnt = c.cnt;
	w0 = wallstart(tid);

	moerouter(&c, prepinput, localq8, &locallut);
	metricstep(tid, M_ROUTER, s, lw, &w0, 1);
	moew13(&c);
	metricstep(tid, M_MOEW13, s, lw, &w0, 0);
	if(c.b->r1 > c.b->r0){
		for(t = 0; t < c.cnt; t++)
			memset(dst + ((vlong)t * c.dim) + c.b->r0, 0, (ulong)(c.b->r1 - c.b->r0) * sizeof(float));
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
	vlong w0;
	int boff, cnt;

	assert(lw->gate.data != nil && lw->ew1 != nil && lw->ew3 != nil && lw->ew2 != nil);
	moectxinit(&c, s, lw, (float*)s->state.x.data, 1, tid, nactive, localsense);

	for(boff = 0; boff < pool.ntokens; boff += MOE_CHUNK){
		cnt = pool.ntokens - boff;
		if(cnt > MOE_CHUNK)
			cnt = MOE_CHUNK;
		c.boff = boff;
		c.cnt = cnt;
		if(tid == 0)
			c.st->moe_batch_cnt = cnt;
		w0 = wallstart(tid);

		moerouter(&c, 1, localq8, &locallut);
		metricstep(tid, M_ROUTER, s, lw, &w0, 0);
		moew13(&c);
		metricstep(tid, M_MOEW13, s, lw, &w0, 1);
		moew2(&c);
		metricstep(tid, M_MOEW2, s, lw, &w0, 1);
	}
}

static void
ffndensew13(AISession *s, LayerWeights *lw, int tid, int nactive, int *localsense)
{
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = s->ai->dmodel, hiddendim = s->ai->dff;
	Tensor w1s, w3s, gsub, usub, hbsub, hb2sub, xbsub;
	uvlong t0, t1;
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
			cycles(&t0);
			gemv(&gsub, &w1s, &xbsub);
			gemv(&usub, &w3s, &xbsub);
			cycles(&t1);
			pool.metrics[tid].cyclesswiglu += (t1 - t0);
			cycles(&t0);
			swiglu(&hbsub, &hb2sub);
			cycles(&t1);
			pool.metrics[tid].cyclesact += (t1 - t0);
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
	uvlong t0, t1;
	int t, nrows = b->r1 - b->r0;

	if(nrows > 0){
		w2s = tensorshard(&lw->w2, tid, b->r0, b->r1);
		cycles(&t0);
		for(t = 0; t < pool.ntokens; t++){
			xbsub = tensorvec((float*)st->xb.data + (t * dim) + b->r0, F32, nrows);
			hbsub = tensorvec((float*)st->hb.data + (t * hiddendim), F32, hiddendim);
			gemv(&xbsub, &w2s, &hbsub);
		}
		cycles(&t1);
		pool.metrics[tid].cyclesw2 += (t1 - t0);

		cycles(&t0);
		for(t = 0; t < pool.ntokens; t++){
			xbsub = tensorvec((float*)st->xb.data + (t * dim) + b->r0, F32, nrows);
			xsub  = tensorvec((float*)st->x.data + (t * dim) + b->r0, F32, nrows);
			vecadd(&xsub, &xbsub);
		}
		cycles(&t1);
		pool.metrics[tid].cyclesres += (t1 - t0);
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
