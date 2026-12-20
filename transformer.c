#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

enum {
	CLSVSTRIP = 128,
};

int
draftvocabrange(AI *ai, int draftvocab, int bypass, u32int *pend, u32int *sstart)
{
	u32int dvocab, spec0;

	if(ai == nil)
		return 0;
	dvocab = (u32int)draftvocab & ~15U;
	spec0 = ai->specstart & ~15U;
	if(!bypass && dvocab > 0 && dvocab < spec0 && ai->specstart <= ai->nvocab){
		*pend = dvocab;
		*sstart = spec0;
		return 1;
	}
	*pend = ai->nvocab;
	*sstart = ai->nvocab;
	return 0;
}

int
indraftgap(AI *ai, int draftvocab, u32int tok)
{
	u32int pend, sstart;

	return draftvocabrange(ai, draftvocab, 0, &pend, &sstart) && tok >= pend && tok < sstart;
}

static void
wcls1range(float *logits, Tensor *ws, int base0, int a0, int a1, Tensor *xb, int actkind, uchar *xbact)
{
	Tensor wslice, outsub;

	if(a1 <= a0)
		return;
	wslice = tensorslicerows(ws, a0 - base0, a1 - base0);
	if(actkind != ACT_NONE){
		gemvact(&wslice, logits + a0, xbact, actkind);
	} else {
		outsub = tensorvec(logits + a0, F32, a1 - a0);
		gemv(&outsub, &wslice, xb);
	}
}

static void
wcls1band(float *logits, Tensor *band, int b0, int b1, int split, u32int pend, u32int sstart,
	int nvocab, Tensor *xb, int actkind, uchar *xbact, int tid)
{
	Tensor ws;
	int a0, a1;

	if(b1 <= b0)
		return;
	ws = tensorshard(band, tid, b0, b1);
	if(!split){
		wcls1range(logits, &ws, b0, b0, b1, xb, actkind, xbact);
		return;
	}
	a0 = b0;
	a1 = (b1 < (int)pend) ? b1 : (int)pend;
	wcls1range(logits, &ws, b0, a0, a1, xb, actkind, xbact);

	a0 = (b0 > (int)sstart) ? b0 : (int)sstart;
	a1 = (b1 < nvocab) ? b1 : nvocab;
	wcls1range(logits, &ws, b0, a0, a1, xb, actkind, xbact);
}

static void
wcls1(float *logits, AI *ai, Tensor *xb, int allowsplit, int tid)
{
	uchar xbq8raw[128 * sizeof(V3XAct) + 64], *xbact = align64(xbq8raw);
	ThreadBounds *b = &pool.bounds[tid];
	Tensor *wcls = &ai->wcls;
	int bstride = 0, actkind, nvocab, split;
	u32int pend = 0, sstart = 0;

	nvocab = wcls->rows;
	split = allowsplit ? draftvocabrange(ai, pool.draftvocab, 0, &pend, &sstart) : 0;
	actkind = actprepkind(wcls->kind, wcls->cols, &bstride);
	if(actkind == ACT_V3LUT || bstride > (int)(128 * sizeof(V3XAct)))
		actkind = ACT_NONE;
	if(actkind != ACT_NONE)
		actprep(actkind, xbact, (float*)xb->data, wcls->cols);

	wcls1band(logits, &ai->wclslo, b->clsa0, b->clsa1, split, pend, sstart, nvocab, xb, actkind, xbact, tid);
	wcls1band(logits, &ai->wclshi, b->clsb0, b->clsb1, split, pend, sstart, nvocab, xb, actkind, xbact, tid);
}

static void
wclsbatchband(float *logits, Tensor *band, int b0, int b1, float *xbdata, int ntokens,
	int nvocab, int dim, int actkind, void **acts, int tid)
{
	Tensor ws, wslice;
	float *outs[GEMM_CHUNK], *xs[GEMM_CHUNK];
	void *as[GEMM_CHUNK];
	int s0, s1, off, cnt, k;

	if(b1 <= b0)
		return;
	ws = tensorshard(band, tid, b0, b1);
	for(s0 = 0; s0 < ws.rows; s0 += CLSVSTRIP){
		s1 = s0 + CLSVSTRIP;
		if(s1 > ws.rows)
			s1 = ws.rows;
		wslice = tensorslicerows(&ws, s0, s1);
		for(off = 0; off < ntokens; off += GEMM_CHUNK){
			cnt = ntokens - off;
			if(cnt > GEMM_CHUNK)
				cnt = GEMM_CHUNK;
			for(k = 0; k < cnt; k++){
				outs[k] = logits + (vlong)(off + k) * nvocab + b0 + s0;
				xs[k] = xbdata + (vlong)(off + k) * dim;
				if(actkind != ACT_NONE)
					as[k] = acts[off + k];
			}
			gemmbatch(outs, &wslice, actkind != ACT_NONE ? nil : xs,
				actkind != ACT_NONE ? as : nil, actkind, cnt);
		}
	}
}

static void
wclsbatch(float *logits, AI *ai, float *xbdata, int ntokens, int nvocab, int dim, int tid)
{
	uchar xbq8raw[(MTP_MAX_DRAFT + 1) * 128 * sizeof(V3XAct) + 64], *xbact = align64(xbq8raw);
	ThreadBounds *b = &pool.bounds[tid];
	Tensor *wcls = &ai->wcls;
	void *acts[GEMM_CHUNK];
	int bstride = 0, actkind, k;

	actkind = (ntokens <= (MTP_MAX_DRAFT + 1)) ? actprepkind(wcls->kind, dim, &bstride) : ACT_NONE;
	if(actkind == ACT_V3LUT || ntokens * bstride > (int)((MTP_MAX_DRAFT + 1) * 128 * sizeof(V3XAct)))
		actkind = ACT_NONE;
	if(actkind != ACT_NONE){
		for(k = 0; k < ntokens; k++){
			acts[k] = xbact + (vlong)k * bstride;
			actprep(actkind, acts[k], xbdata + (vlong)k * dim, dim);
		}
	}

	wclsbatchband(logits, &ai->wclslo, b->clsa0, b->clsa1, xbdata, ntokens, nvocab, dim, actkind, acts, tid);
	wclsbatchband(logits, &ai->wclshi, b->clsb0, b->clsb1, xbdata, ntokens, nvocab, dim, actkind, acts, tid);
}

void
wclsrun(float *logits, AI *ai, float *xbdata, int ntokens, int tid)
{
	if(ntokens > 1){
		wclsbatch(logits, ai, xbdata, ntokens, ai->nvocab, (int)ai->dmodel, tid);
	} else {
		Tensor xb = tensorvec(xbdata, F32, (int)ai->dmodel);
		wcls1(logits, ai, &xb, 0, tid);
	}
}

void
clsstep(AISession *s, float *logits, Tensor *xb, int ntokens, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	uvlong t;
	vlong w0 = wallstart(tid);

	cycles(&t);
	if(ntokens > 1)
		wclsbatch(logits, ai, (float*)xb->data, ntokens, ai->nvocab, (int)ai->dmodel, tid);
	else
		wcls1(logits, ai, xb, 1, tid);
	cycleadd(&pool.metrics[tid].cyclescls, t);

	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].synccls);
	metricstep(tid, M_CLS, s, nil, &w0, ntokens);
	if(tid == 0)
		pool.logitsout = logits;
}

static void
normreduction(void)
{
	float invdim = 1.0f / (float)pool.session->ai->dmodel;
	float eps = pool.session->ai->rmsnormε;
	int i, t, nb = pool.rmsnbatch;

	for(t = 0; t < nb; t++){
		float totalss = 0.0f;
		for(i = 0; i < pool.nactive; i++)
			totalss += pool.rmsss[i].ss[t];
		totalss = totalss * invdim + eps;
		pool.rmsscale[t] = 1.0f / (float)sqrt((double)totalss);
	}
}

static void
normsplit(Tensor *out, Tensor *in, Tensor *w, int ntokens, int tid, int nactive, int *localsense)
{
	ThreadBounds *b = &pool.bounds[tid];
	int r0 = b->r0, r1 = b->r1, dim = in->cols;
	int base, nb, t;
	Tensor insub, outsub, wsub;
	uvlong c0;

	for(base = 0; base < ntokens; base += 16){
		nb = ntokens - base;
		if(nb > 16)
			nb = 16;
		if(tid == 0)
			pool.rmsnbatch = nb;
		if(r1 > r0){
			cycles(&c0);
			for(t = 0; t < nb; t++){
				insub = tensorvec((float*)in->data + ((vlong)(base + t) * dim) + r0, F32, r1 - r0);
				pool.rmsss[tid].ss[t] = vecsumsq(&insub);
			}
			cycleadd(&pool.metrics[tid].cyclesnorm, c0);
		} else {
			for(t = 0; t < nb; t++)
				pool.rmsss[tid].ss[t] = 0.0f;
		}

		barriersync(tid, nactive, localsense, normreduction, &pool.metrics[tid].syncnormred);

		if(r1 > r0){
			wsub = tensorslicevec(w, r0, r1 - r0);
			cycles(&c0);
			for(t = 0; t < nb; t++){
				insub  = tensorvec((float*)in->data + ((vlong)(base + t) * dim) + r0, F32, r1 - r0);
				outsub = tensorvec((float*)out->data + ((vlong)(base + t) * dim) + r0, F32, r1 - r0);
				rmsnorm(&outsub, &insub, &wsub, pool.rmsscale[t]);
			}
			cycleadd(&pool.metrics[tid].cyclesnorm, c0);
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
	}
}

void
normstep(Tensor *out, Tensor *in, Tensor *w, int ntokens, int tid, int nactive, int *localsense)
{
	int t, dim = in->cols;
	uvlong c0;
	vlong w0;

	assert(out != nil && out->data != nil);
	assert(in != nil && in->data != nil);
	assert(w != nil && w->data != nil);

	w0 = wallstart(tid);

	if(nactive <= 1 || ntokens > 1 || dim != (int)pool.session->ai->dmodel || dim <= 8192){
		float invdim = 1.0f / (float)dim;
		float eps = pool.session->ai->rmsnormε;
		for(t = tid; t < ntokens; t += nactive){
			Tensor insub  = tensorvec((float*)in->data + ((vlong)t * dim), F32, dim);
			Tensor outsub = tensorvec((float*)out->data + ((vlong)t * dim), F32, dim);
			float ss, scale;
			cycles(&c0);
			ss = vecsumsq(&insub);
			scale = 1.0f / (float)sqrt((double)ss * invdim + (double)eps);
			rmsnorm(&outsub, &insub, w, scale);
			cycleadd(&pool.metrics[tid].cyclesnorm, c0);
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
	} else {
		normsplit(out, in, w, ntokens, tid, nactive, localsense);
	}
	metricnorm(tid, w, ntokens, &w0);
}

void
fullattnlayerstep(AISession *s, LayerWeights *lw, Tensor *kcache, Tensor *vcache, vlong loff, int fidx,
	int layer, int tid, int nactive, int *localsense)
{
	normstep(&s->state.xb, &s->state.x, &lw->rmsattweight, pool.ntokens, tid, nactive, localsense);
	if(layer >= 0)
		dflashtapcapture(s, layer, pool.ntokens, tid, nactive);
	attnstep(s, lw, kcache, vcache, loff, fidx, 0, tid, nactive, localsense);
	normstep(&s->state.xb, &s->state.x, &lw->rmsffnweight, pool.ntokens, tid, nactive, localsense);
	ffnstep(s, lw, tid, nactive, localsense);
}

vlong
mtphdim(AI *ai)
{
	return (ai->arch == AQWEN4) ? (vlong)ai->hccount * ai->dmodel : (vlong)ai->dmodel;
}

static void
grinit(AISession *s, int ntokens, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	vlong dim = ai->dmodel, hcdim = (vlong)ai->hccount * dim;
	float *src = (float*)st->x.data, *dst = (float*)st->hcx.data;
	int t, c;

	for(t = tid; t < ntokens; t += nactive){
		for(c = 0; c < (int)ai->hccount; c++)
			memmove(dst + (vlong)t * hcdim + (vlong)c * dim, src + (vlong)t * dim, (ulong)dim * sizeof(float));
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
}

void
grread(AISession *s, HyperConn *hc, float *hcxin, int ntokens, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = ai->dmodel, hcdim = (vlong)ai->hccount * dim;
	float invdim = 1.0f / (float)dim, invhc = 1.0f / (float)ai->hccount, eps = ai->rmsnormε;
	uchar localq8[128 * sizeof(V3XAct) + 64];
	void *acts[MOE_CHUNK];
	int actkind, actstride = 0, fusedq8, tot = ntokens * (int)ai->hccount, u, t, c, r, i;
	Tensor wslice;

	actkind = actprepkind(hc->wdown.kind, hcdim, &actstride);
	fusedq8 = (actkind == ACT_V3Q8 && (dim & 127) == 0 && st->xbq8 != nil);
	for(u = tid; u < tot; u += nactive){
		vlong off;
		Tensor insub, outsub, wsub;
		float ss, scale;

		t = u / (int)ai->hccount;
		c = u % (int)ai->hccount;
		off = (vlong)t * hcdim + (vlong)c * dim;
		insub = tensorvec(hcxin + off, F32, (int)dim);
		outsub = tensorvec((float*)st->hcnormed.data + off, F32, (int)dim);
		wsub = tensorslicevec(&hc->hcnorm, (int)((vlong)c * dim), (int)dim);
		ss = vecsumsq(&insub);
		scale = 1.0f / (float)sqrt((double)ss * invdim + (double)eps);
		rmsnorm(&outsub, &insub, &wsub, scale);
		if(fusedq8)
			quantizev3act(st->xbq8 + (vlong)t * actstride + (vlong)c * (dim >> 7) * (vlong)sizeof(V3XAct),
				(float*)outsub.data, (int)dim);
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

	if(fusedq8){
		for(t = 0; t < ntokens; t++)
			acts[t] = st->xbq8 + (vlong)t * actstride;
	} else {
		actkind = prepact(hc->wdown.kind, (float*)st->hcnormed.data, hcdim, localq8, st->xbq8, acts,
			tid, nactive, localsense, &pool.metrics[tid].syncnorm);
	}
	if(b->hcdown1 > b->hcdown0){
		wslice = tensorshard(&hc->wdown, tid, b->hcdown0, b->hcdown1);
		matmuldispatch(&wslice, &st->hcmid, b->hcdown0, ai->hclowrank, &st->hcnormed, hcdim, actkind, acts);
		for(t = 0; t < ntokens; t++){
			float *mp = (float*)st->hcmid.data + (vlong)t * ai->hclowrank;
			for(r = b->hcdown0; r < b->hcdown1; r++){
				float v = mp[r] * invhc;
				mp[r] = v * fastsigmoidf(v);
			}
		}
	}
	if(hc->winject.data != nil){
		if(ntokens >= nactive){
			for(t = tid; t < ntokens; t += nactive){
				Tensor xt = tensorvec((float*)st->hcnormed.data + (vlong)t * hcdim, F32, (int)hcdim);
				Tensor outt = tensorvec((float*)st->hcinj.data + (vlong)t * ai->hccount, F32, (int)ai->hccount);
				float *ip = (float*)st->hcinj.data + (vlong)t * ai->hccount;
				gemv(&outt, &hc->winject, &xt);
				for(c = 0; c < (int)ai->hccount; c++)
					ip[c] = 2.0f * fastsigmoidf(ip[c] * invhc);
			}
		} else {
			for(u = tid; u < tot; u += nactive){
				Tensor xt, wt, outt;
				float acc = 0.0f;

				t = u / (int)ai->hccount;
				c = u % (int)ai->hccount;
				xt = tensorvec((float*)st->hcnormed.data + (vlong)t * hcdim, F32, (int)hcdim);
				wt = tensorslicerows(&hc->winject, c, c + 1);
				outt = tensorvec(&acc, F32, 1);
				gemv(&outt, &wt, &xt);
				((float*)st->hcinj.data)[u] = 2.0f * fastsigmoidf(acc * invhc);
			}
		}
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

	actkind = prepact(hc->wup.kind, (float*)st->hcmid.data, ai->hclowrank, localq8, st->xbq8, acts,
		tid, nactive, localsense, &pool.metrics[tid].syncnorm);
	if(b->hcup1 > b->hcup0){
		wslice = tensorshard(&hc->wup, tid, b->hcup0, b->hcup1);
		matmuldispatch(&wslice, &st->hcgate, b->hcup0, hcdim, &st->hcmid, ai->hclowrank, actkind, acts);
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

	if(ntokens >= nactive){
		for(t = tid; t < ntokens; t += nactive){
			float *xp = (float*)st->xb.data + (vlong)t * dim;
			float *gp = (float*)st->hcgate.data + (vlong)t * hcdim;
			float *np = (float*)st->hcnormed.data + (vlong)t * hcdim;
			if(ai->hccount == 4){
				float *g0 = gp, *g1 = gp + dim, *g2 = gp + 2 * dim, *g3 = gp + 3 * dim;
				float *n0 = np, *n1 = np + dim, *n2 = np + 2 * dim, *n3 = np + 3 * dim;
#ifdef ARCH6
				if(kernels.avx2 && (dim & 7) == 0){
					hcmix4_avx2(xp, gp, np, (int)dim, (int)dim, invhc);
					continue;
				}
#endif
				for(i = 0; i < (int)dim; i++){
					float s0 = fastsigmoidf(g0[i]) * n0[i] + fastsigmoidf(g1[i]) * n1[i];
					float s1 = fastsigmoidf(g2[i]) * n2[i] + fastsigmoidf(g3[i]) * n3[i];
					xp[i] = (s0 + s1) * invhc;
				}
			} else {
				for(i = 0; i < (int)dim; i++){
					float sum = 0.0f;
					for(c = 0; c < (int)ai->hccount; c++){
						vlong idx = (vlong)c * dim + i;
						sum += fastsigmoidf(gp[idx]) * np[idx];
					}
					xp[i] = sum * invhc;
				}
			}
		}
	} else if(b->r1 > b->r0){
		int rn = (int)(b->r1 - b->r0);
		for(t = 0; t < ntokens; t++){
			float *xp = (float*)st->xb.data + (vlong)t * dim;
			float *gp = (float*)st->hcgate.data + (vlong)t * hcdim;
			float *np = (float*)st->hcnormed.data + (vlong)t * hcdim;
#ifdef ARCH6
			if(kernels.avx2 && ai->hccount == 4 && (rn & 7) == 0){
				hcmix4_avx2(xp + b->r0, gp + b->r0, np + b->r0, rn, (int)dim, invhc);
				continue;
			}
#endif
			for(i = b->r0; i < b->r1; i++){
				float sum = 0.0f;
				for(c = 0; c < (int)ai->hccount; c++){
					vlong idx = (vlong)c * dim + i;
					sum += fastsigmoidf(gp[idx]) * np[idx];
				}
				xp[i] = sum * invhc;
			}
		}
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
}

void
grwrite(AISession *s, int ntokens, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = ai->dmodel, hcdim = (vlong)ai->hccount * dim;
	float *hcx = (float*)st->hcx.data;
	float *xb2 = (float*)st->xb2.data;
	float *inj = (float*)st->hcinj.data;
	int t, c, n = b->r1 - b->r0;

	if(n > 0){
		for(t = 0; t < ntokens; t++){
			float *src = xb2 + (vlong)t * dim + b->r0;
			for(c = 0; c < (int)ai->hccount; c++)
				vecaddscaled(hcx + (vlong)t * hcdim + (vlong)c * dim + b->r0, src, n, inj[t * (int)ai->hccount + c]);
		}
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
}

static void
pledequantrow(float *dst, uchar *src, int kind, u32int rowdim)
{
	u32int g, j, ng = rowdim / 32;

	if(kind == PLE_BF16){
		for(j = 0; j < rowdim; j++){
			ushort h = (ushort)src[j * 2] | ((ushort)src[j * 2 + 1] << 8);
			dst[j] = bf16tof32(h);
		}
		return;
	}
	for(g = 0; g < ng; g++){
		float *out = dst + g * 32;
		if(kind == PLE_Q8K32){
			uchar *sp = src + g * 34;
			ushort sbf = (ushort)sp[0] | ((ushort)sp[1] << 8);
			float scale = bf16tof32(sbf);
			schar *qp = (schar*)(sp + 2);
			for(j = 0; j < 32; j++)
				out[j] = (float)qp[j] * scale;
		} else {
			uchar *sp = src + g * 18;
			ushort sbf = (ushort)sp[0] | ((ushort)sp[1] << 8);
			float scale = bf16tof32(sbf);
			for(j = 0; j < 16; j++){
				uchar b = sp[2 + j];
				out[j]      = (float)((int)(b & 0xf) - 8) * scale;
				out[j + 16] = (float)((int)(b >> 4)  - 8) * scale;
			}
		}
	}
}

void
plelookupwork(AISession *s, u32int *tokens, int ntokens, int tid, int nactive)
{
	AI *ai = s->ai;
	int ctxlen = (int)ai->plengram - 1;
	int nheads = (int)ai->pleheads;
	int totheads = ctxlen * nheads;
	int total = ntokens * totheads;
	int idx;
	uchar raw[512];

	assert(ai->plefd >= 0 && ai->plerowbytes <= sizeof(raw));
	for(idx = tid; idx < total; idx += nactive){
		int t = idx / totheads;
		int head = idx % totheads;
		int ng = 2 + head / nheads;
		int p, saweos = 0;
		u64int sh[8], mixed, row;
		vlong off;
		float *out = (float*)s->state.pleemb.data + (vlong)t * ai->pleembeddim;

		sh[0] = (u64int)tokens[t];
		for(p = 1; p < ng; p++){
			u32int prev = (t >= p) ? tokens[t - p] : s->pletokhist[ctxlen - (p - t)];
			if(prev == ai->eos)
				saweos = 1;
			sh[p] = saweos ? (u64int)ai->eos : (u64int)prev;
		}
		mixed = sh[0] * ai->plemult[0];
		for(p = 1; p < ng; p++)
			mixed ^= sh[p] * ai->plemult[p];
		row = (mixed % ai->plevocabs[head]) + ai->pleoffsets[head];
		off = (vlong)PLEHDRBYTES + (vlong)row * ai->plerowbytes;
		if(preadfull(ai->plefd, raw, ai->plerowbytes, off) < 0)
			sysfatal("plelookup: pread row %llud failed: %r", row);
		pledequantrow(out + (vlong)head * ai->plerowdim, raw, ai->plekind, ai->plerowdim);
	}
}

void
plelookupbatchwork(AISession **sess, u32int *tokens, int *ntoks, int nbatch, int tid, int nactive)
{
	AI *ai = sess[0]->ai;
	int ctxlen = (int)ai->plengram - 1;
	int nheads = (int)ai->pleheads;
	int totheads = ctxlen * nheads;
	int tottoks = 0, b, idx;
	int toksess[MAXBATCHTOK], toklocal[MAXBATCHTOK];
	uchar raw[512];

	for(b = 0; b < nbatch; b++){
		int k, nt = ntoks[b];
		for(k = 0; k < nt; k++){
			assert(tottoks < (int)nelem(toksess));
			toksess[tottoks] = b;
			toklocal[tottoks] = k;
			tottoks++;
		}
	}
	assert(ai->plefd >= 0 && ai->plerowbytes <= sizeof(raw));
	for(idx = tid; idx < tottoks * totheads; idx += nactive){
		int t = idx / totheads;
		int sb = toksess[t];
		int lt = toklocal[t];
		int head = idx % totheads;
		int ng = 2 + head / nheads;
		int p, saweos = 0;
		u64int sh[8], mixed, row;
		vlong off;
		float *out = (float*)sess[0]->state.pleemb.data + (vlong)t * ai->pleembeddim;

		sh[0] = (u64int)tokens[t];
		for(p = 1; p < ng; p++){
			u32int prev = (lt >= p) ? tokens[t - p] : sess[sb]->pletokhist[ctxlen - (p - lt)];
			if(prev == ai->eos)
				saweos = 1;
			sh[p] = saweos ? (u64int)ai->eos : (u64int)prev;
		}
		mixed = sh[0] * ai->plemult[0];
		for(p = 1; p < ng; p++)
			mixed ^= sh[p] * ai->plemult[p];
		row = (mixed % ai->plevocabs[head]) + ai->pleoffsets[head];
		off = (vlong)PLEHDRBYTES + (vlong)row * ai->plerowbytes;
		if(preadfull(ai->plefd, raw, ai->plerowbytes, off) < 0)
			sysfatal("plelookupbatch: pread row %llud failed: %r", row);
		pledequantrow(out + (vlong)head * ai->plerowdim, raw, ai->plekind, ai->plerowdim);
	}
}

void
plehistupdate(AISession *s, u32int *tokens, int ntokens, int verify)
{
	AI *ai = s->ai;
	int ctxlen = (int)ai->plengram - 1;
	u32int curhist[8];
	int t, k;

	memmove(curhist, s->pletokhist, sizeof(curhist));
	for(t = 0; t < ntokens; t++){
		for(k = 0; k < ctxlen - 1; k++)
			curhist[k] = curhist[k + 1];
		if(ctxlen > 0)
			curhist[ctxlen - 1] = tokens[t];
		if(verify && t < ntokens - 1)
			memmove(s->plehistbak[t], curhist, sizeof(curhist));
	}
	memmove(s->pletokhist, curhist, sizeof(curhist));
}

void
plehistupdatebatch(AISession **sess, u32int *tokens, int *ntoks, int nbatch)
{
	int b, off = 0;

	for(b = 0; b < nbatch; b++){
		int nt = ntoks[b];
		plehistupdate(sess[b], tokens + off, nt, nt > 1);
		off += nt;
	}
}

void
plelookup(AISession *s, u32int *tokens, int ntokens, int verify, int tid, int nactive, int *localsense)
{
	plelookupwork(s, tokens, ntokens, tid, nactive);
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
	if(tid == 0)
		plehistupdate(s, tokens, ntokens, verify);
}

void
plestep(AISession *s, LayerWeights *lw, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = ai->dmodel, hcdim = (vlong)ai->hccount * dim, edim = ai->pleembeddim;
	int ntokens = pool.ntokens, tot = ntokens * (int)ai->hccount;
	int K = (int)ai->pleconvk, D = (int)ai->plengram, statelen = (K - 1) * D;
	int u, t, c, k, actkind, actkindv;
	vlong i, ch;
	uchar localq8[sizeof(V3XAct) * 128 + 64], localq8v[sizeof(V3XAct) * 128 + 64];
	void *acts[MOE_CHUNK], *actsv[MOE_CHUNK];
	Tensor wslice;

	if(pool.batchn > 1){
		plelookupbatchwork(pool.batchsess, pool.tokens, pool.batchntok, pool.batchn, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
		if(tid == 0)
			plehistupdatebatch(pool.batchsess, pool.tokens, pool.batchntok, pool.batchn);
	} else {
		plelookup(s, pool.tokens, ntokens, pool.verify_mode, tid, nactive, localsense);
	}

	actkind = prepact(lw->plekey.kind, (float*)st->pleemb.data, edim, localq8, st->xbq8, acts,
		tid, nactive, localsense, &pool.metrics[tid].syncnorm);
	if(b->hcup1 > b->hcup0){
		wslice = tensorshard(&lw->plekey, tid, b->hcup0, b->hcup1);
		matmuldispatch(&wslice, &st->hcgate, b->hcup0, hcdim, &st->pleemb, edim, actkind, acts);
	}
	if(lw->pleval.kind == lw->plekey.kind){
		actkindv = actkind;
		memmove(actsv, acts, (ulong)ntokens * sizeof(void*));
	} else {
		/* prepact fences xbq8 fills, not reads: slower threads may still
		 * be inside plekey's matmul when pleval prep overwrites it */
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
		actkindv = prepact(lw->pleval.kind, (float*)st->pleemb.data, edim, localq8v, st->xbq8, actsv,
			tid, nactive, localsense, &pool.metrics[tid].syncnorm);
	}
	if(b->r1 > b->r0){
		wslice = tensorshard(&lw->pleval, tid, b->r0, b->r1);
		matmuldispatch(&wslice, &st->xb, b->r0, dim, &st->pleemb, edim, actkindv, actsv);
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

	for(u = tid; u < tot; u += nactive){
		float *kp, *qp, *vp, *gvp, *nkw, *nqw, *ncw;
		double ssk = 0.0, ssq = 0.0, dot = 0.0, ssgv = 0.0;
		float invk, invq, invgv, g, ag, gs, sig;
		Tensor kt, qt, gvt, ncwt;

		t = u / (int)ai->hccount;
		c = u % (int)ai->hccount;
		kp  = (float*)st->hcgate.data + (vlong)t * hcdim + (vlong)c * dim;
		qp  = (float*)st->hcx.data + (vlong)t * hcdim + (vlong)c * dim;
		vp  = (float*)st->xb.data + (vlong)t * dim;
		gvp = (float*)st->hcnormed.data + (vlong)t * hcdim + (vlong)c * dim;
		nkw = (float*)lw->plenormkey.data + (vlong)c * dim;
		nqw = (float*)lw->plenormquery.data + (vlong)c * dim;
		ncw = (float*)lw->plenormconv.data + (vlong)c * dim;

		kt = tensorvec(kp, F32, (int)dim);
		qt = tensorvec(qp, F32, (int)dim);
		gvt = tensorvec(gvp, F32, (int)dim);
		ncwt = tensorvec(ncw, F32, (int)dim);
		ssk = (double)vecsumsq(&kt);
		ssq = (double)vecsumsq(&qt);
		invk = 1.0f / (float)sqrt(ssk / (double)dim + (double)ai->rmsnormε);
		invq = 1.0f / (float)sqrt(ssq / (double)dim + (double)ai->rmsnormε);
		for(i = 0; i < dim; i++)
			dot += (double)(kp[i] * invk * nkw[i]) * (double)(qp[i] * invq * nqw[i]);

		g = (float)(dot / sqrt((double)dim));
		ag = (g < 0.0f) ? -g : g;
		gs = (g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f)) * (float)sqrt((double)(ag > 1e-6f ? ag : 1e-6f));
		sig = 1.0f / (1.0f + (float)exp((double)-gs));

		for(i = 0; i < dim; i++){
			float v = sig * vp[i];
			gvp[i] = v;
			ssgv += (double)v * (double)v;
		}
		invgv = 1.0f / (float)sqrt(ssgv / (double)dim + (double)ai->rmsnormε);
		rmsnorm(&kt, &gvt, &ncwt, invgv);
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

	if(b->hcup1 > b->hcup0){
		float *cw = (float*)lw->pleconvw.data;
		vlong rlen = b->hcup1 - b->hcup0;
		int nb = (pool.batchn > 1) ? pool.batchn : 1, bi, tokoff = 0;

		for(bi = 0; bi < nb; bi++){
			AISession *sb = (pool.batchn > 1) ? pool.batchsess[bi] : s;
			int bntok = (pool.batchn > 1) ? pool.batchntok[bi] : ntokens;
			int bver = (pool.batchn > 1) ? (bntok > 1) : pool.verify_mode;
			float *cs = sb->pleconv;

			for(t = 0; t < bntok; t++){
				int gt = tokoff + t;
				float *gn = (float*)st->hcgate.data + (vlong)gt * hcdim;
				float *gv = (float*)st->hcnormed.data + (vlong)gt * hcdim;
				float *hx = (float*)st->hcx.data + (vlong)gt * hcdim;
				for(ch = b->hcup0; ch < b->hcup1; ch++){
					float raw = gn[ch];
					float sum = raw * cw[(vlong)(K - 1) * hcdim + ch];
					for(k = 0; k < K - 1; k++)
						sum += cs[(vlong)(k * D) * hcdim + ch] * cw[(vlong)k * hcdim + ch];
					for(k = 0; k < statelen - 1; k++)
						cs[(vlong)k * hcdim + ch] = cs[(vlong)(k + 1) * hcdim + ch];
					if(statelen > 0)
						cs[(vlong)(statelen - 1) * hcdim + ch] = raw;
					hx[ch] += gv[ch] + sum * fastsigmoidf(sum);
				}
				if(bver && t < bntok - 1 && sb->pleconvbak != nil){
					float *dst = sb->pleconvbak + (vlong)t * statelen * hcdim;
					for(k = 0; k < statelen; k++)
						memmove(dst + (vlong)k * hcdim + b->hcup0, cs + (vlong)k * hcdim + b->hcup0, (ulong)rlen * sizeof(float));
				}
			}
			tokoff += bntok;
		}
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
}

static void
layerstep(AISession *s, int layer, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	LayerWeights *lw = &ai->layers[layer];
	vlong loff;

	if(ai->arch == AQWEN4){
		if(ai->layerple[layer] && ai->plefd >= 0)
			plestep(s, lw, tid, nactive, localsense);
		grread(s, &lw->attnhc, (float*)s->state.hcx.data, pool.ntokens, tid, nactive, localsense);
		dflashtapcapture(s, layer, pool.ntokens, tid, nactive);
		if(ai->layer_types[layer] == LAYER_LINEAR_ATTN){
			deltanetstep(s, lw, s->state.gdn_idx[layer], tid, nactive, localsense);
		} else {
			loff = (vlong)s->state.full_idx[layer] * ai->nkvheads * ai->maxseq;
			attnstep(s, lw, &s->kcache, &s->vcache, loff, s->state.full_idx[layer], 0, tid, nactive, localsense);
		}
		grwrite(s, pool.ntokens, tid, nactive, localsense);
		grread(s, &lw->mlphc, (float*)s->state.hcx.data, pool.ntokens, tid, nactive, localsense);
		ffnstep(s, lw, tid, nactive, localsense);
		grwrite(s, pool.ntokens, tid, nactive, localsense);
		return;
	}

	if(ai->layer_types[layer] == LAYER_LINEAR_ATTN){
		normstep(&s->state.xb, &s->state.x, &lw->rmsattweight, pool.ntokens, tid, nactive, localsense);
		dflashtapcapture(s, layer, pool.ntokens, tid, nactive);
		deltanetstep(s, lw, s->state.gdn_idx[layer], tid, nactive, localsense);
		normstep(&s->state.xb, &s->state.x, &lw->rmsffnweight, pool.ntokens, tid, nactive, localsense);
		ffnstep(s, lw, tid, nactive, localsense);
		return;
	}
	loff = (vlong)s->state.full_idx[layer] * ai->nkvheads * ai->maxseq;
	fullattnlayerstep(s, lw, &s->kcache, &s->vcache, loff, s->state.full_idx[layer], layer, tid, nactive, localsense);
}

static void
touchrange(uchar *p, uchar *end)
{
	volatile uchar sink;

	if(p == nil || end <= p)
		return;
	for(; p < end; p += 4096)
		sink = *p;
	sink = *(end - 1);
	USED(sink);
}

static void
touchslice(Tensor *t, int r0, int r1)
{
	uchar *p, *end;
	int ngroups;

	if(t == nil || t->data == nil || r1 <= r0)
		return;
	p = (uchar*)tensorslicerows(t, r0, r1).data;
	end = (uchar*)tensorslicerows(t, r1, r1).data;
	touchrange(p, end);
	if(t->d != nil){
		v3geom(t->kind, t->rows, t->cols, nil, &ngroups, nil);
		touchrange((uchar*)(t->d + ((vlong)(r0 >> 4) * ngroups) * 16), (uchar*)(t->d + ((vlong)(r1 >> 4) * ngroups) * 16));
	}
}

static void
touchrows(Tensor *t, int maxrows)
{
	int r;

	if(t == nil || t->data == nil || t->rows <= 0)
		return;
	r = (t->rows < maxrows) ? t->rows : maxrows;
	touchslice(t, 0, r);
}

static void
warmupgdn(AISession *s, ThreadBounds *b, int nbak, int tid, int nactive)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	int nvheads = ai->linear_nvheads, dv = ai->linear_d_v, dk = dv, l, t;
	int nunit, u0, u1;
	vlong statesz = (vlong)st->gdn_state.rows * st->gdn_state.cols;
	vlong convsz = (vlong)st->gdn_conv.rows * st->gdn_conv.cols, unitsz;

	if(tid == 0 && nbak > 0){
		if(s->gdn_state_bak != nil)
			memset(s->gdn_state_bak, 0, (ulong)((vlong)nbak * statesz * sizeof(float)));
		if(s->gdn_conv_bak != nil)
			memset(s->gdn_conv_bak, 0, (ulong)((vlong)nbak * convsz * sizeof(float)));
	}
	touchrows(&st->gdn_conv, st->gdn_conv.rows);
	if(s->gdn_conv_bak != nil && nbak > 0)
		touchrange((uchar*)s->gdn_conv_bak, (uchar*)(s->gdn_conv_bak + (vlong)nbak * convsz));

	if(dv >= 32 && (dv & 31) == 0){
		nunit = nvheads * (dv >> 5);
		u0 = (tid * nunit) / nactive;
		u1 = ((tid + 1) * nunit) / nactive;
		unitsz = (vlong)dk * 32;
	} else {
		nunit = nvheads;
		u0 = b->gdn_h0;
		u1 = b->gdn_h1;
		unitsz = (vlong)dk * dv;
	}
	if(u1 <= u0)
		return;
	for(l = 0; l < st->nlinear; l++){
		vlong off0 = ((vlong)l * nunit + u0) * unitsz;
		vlong off1 = ((vlong)l * nunit + u1) * unitsz;
		touchrange((uchar*)((float*)st->gdn_state.data + off0), (uchar*)((float*)st->gdn_state.data + off1));
		for(t = 0; s->gdn_state_bak != nil && t < nbak; t++)
			touchrange((uchar*)(s->gdn_state_bak + (vlong)t * statesz + off0),
				(uchar*)(s->gdn_state_bak + (vlong)t * statesz + off1));
	}
}

static void
warmupstate(AISession *s, ThreadBounds *b, int tid, int nactive)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	int ntouch = MTP_MAX_DRAFT + 1, nbak = (s->mtp_k > 0) ? MTP_MAX_DRAFT : 0, i;
	Tensor *ts[] = {
		&st->x, &st->xb, &st->xb2, &st->q, &st->k, &st->v, &st->qg, &st->hb, &st->hb2,
		&st->moe_logits, &st->moe_hb, &st->gdn_qkv, &st->gdn_z, &st->gdn_b, &st->gdn_a, &st->gdn_y,
		&st->hcx, &st->hcnormed, &st->hcmid, &st->hcgate, &st->hcinj,
	};

	for(i = 0; i < nelem(ts); i++)
		touchrows(ts[i], ntouch);
	touchrows(&st->logits, st->logits.rows);

	if(st->attno != nil)
		touchrange((uchar*)st->attno, (uchar*)st->attno + (vlong)nactive * ntouch * ai->nheads * ai->dhead * sizeof(float));
	if(st->attnml != nil)
		touchrange((uchar*)st->attnml, (uchar*)st->attnml + (vlong)nactive * ntouch * ai->nheads * 2 * sizeof(float));
	if(st->gdn_yq8 != nil)
		touchrange(st->gdn_yq8, st->gdn_yq8 + (vlong)ntouch * ((ai->linear_val_dim + 127) / 128) * sizeof(V3XAct));
	if(st->xbq8 != nil){
		vlong maxcols = (ai->dmodel > (vlong)ai->nheads * ai->dhead) ? ai->dmodel : (vlong)ai->nheads * ai->dhead;
		if(ai->linear_val_dim > maxcols) maxcols = ai->linear_val_dim;
		if(ai->shared_dff > maxcols) maxcols = ai->shared_dff;
		if(ai->moe_dff > maxcols) maxcols = ai->moe_dff;
		if((vlong)ai->hccount * ai->dmodel > maxcols) maxcols = (vlong)ai->hccount * ai->dmodel;
		touchrange(st->xbq8, st->xbq8 + (vlong)ntouch * (((maxcols + 127) / 128 + 1) * (vlong)sizeof(V3XAct)));
	}
	if(s->verify_logits != nil && nbak > 0)
		touchrange((uchar*)s->verify_logits, (uchar*)s->verify_logits + (vlong)(nbak + 1) * ai->nvocab * sizeof(float));
	if(s->mtp_h != nil)
		touchrange((uchar*)s->mtp_h, (uchar*)s->mtp_h + mtphdim(ai) * sizeof(float));
	if(s->mtp_fc_in != nil)
		touchrange((uchar*)s->mtp_fc_in, (uchar*)s->mtp_fc_in + (vlong)MTP_CHUNK * 2 * ai->dmodel * sizeof(float));
	if(st->gdn_state.data != nil)
		warmupgdn(s, b, nbak, tid, nactive);
}

static volatile u32int warmturn;

static void
warmupstep(int tid)
{
	while(warmturn != (u32int)tid)
		sleep(1);
	warmupstate(pool.session, &pool.bounds[tid], tid, pool.nactive);
	warmturn = (u32int)(tid + 1);
}

void
aiwarmup(AISession *s)
{
	u32int targetgen;
	int i;

	if(s == nil || s->ai == nil || pool.nthreads <= 1)
		return;

	pool.session = s;
	pool.nactive = pool.nthreads;
	pool.taskmode = TASK_WARMUP;
	warmturn = 0;
	poolsetgenerating(1);
	boundsinitai(s->ai, pool.nactive);
	targetgen = ++pool.taskgen;

	warmupstep(0);

	for(i = 1; i < pool.nactive; i++)
		mwait(&pool.donegen[i], targetgen);
	poolsetgenerating(0);
	pool.taskmode = TASK_FORWARD;
}

void
transformerstep(int tid, int nactive)
{
	AISession *s;
	AI *ai;
	AIRunState *st;
	int layer, localsense;
	vlong dim;
	Tensor xlast, xblast;

	if(pool.taskmode == TASK_MTP){
		mtpstep(tid, nactive);
		return;
	}
	if(pool.taskmode == TASK_WARMUP){
		warmupstep(tid);
		return;
	}
	if(pool.taskmode == TASK_LOAD){
		ailoadstep(tid);
		return;
	}
	if(pool.taskmode == TASK_DFCTX){
		localsense = pool.bar.releasesense;
		dflashctxstep(tid, nactive, &localsense);
		return;
	}
	if(pool.taskmode == TASK_DFDRAFT){
		localsense = pool.bar.releasesense;
		dflashdraftstep(tid, nactive, &localsense);
		return;
	}
	if(pool.taskmode == TASK_CHONK){
		localsense = pool.bar.releasesense;
		chonksteppar(tid, nactive, &localsense);
		return;
	}

	s = pool.session;
	assert(s != nil && s->ai != nil);
	ai = s->ai;
	st = &s->state;
	dim = ai->dmodel;
	localsense = pool.bar.releasesense;

	if(gpu.forward != nil){
		if(gpu.forward(s, tid, nactive, &localsense))
			return;
		/* GPU sessions skip allocating CPU KV/GDN buffers; never fall through to layerstep with nil caches. */
		if(s->gpusessid > 0 && s->kcache.data == nil){
			if(tid == 0){
				pool.logitsout = nil;
				if(st->logits.data != nil)
					memset(st->logits.data, 0, (ulong)ai->nvocab * sizeof(float));
			}
			return;
		}
	}

	if(ai->arch == AQWEN4)
		grinit(s, pool.ntokens, tid, nactive, &localsense);
	for(layer = 0; layer < (int)ai->nlayers; layer++)
		layerstep(s, layer, tid, nactive, &localsense);

	if(pool.batchn > 1){
		if(ai->arch == AQWEN4)
			grread(s, &ai->hcmix, (float*)st->hcx.data, pool.ntokens, tid, nactive, &localsense);
		else
			normstep(&st->xb, &st->x, &ai->rmsfinalweight, pool.ntokens, tid, nactive, &localsense);
		clsstep(s, pool.batchlogits, &st->xb, pool.ntokens, tid, nactive, &localsense);
		if(!pool.batchspec && ai->dflash != nil && cpudflashready(s))
			dflashctxinline(pool.batchsess, pool.batchpos, nil, nil, pool.batchn, pool.batchn, tid, nactive, &localsense);
		if(tid == 0){
			if(pool.batchspec)
				pool.wall.stepverify++;
			else
				pool.wall.stepdecode++;
		}
		return;
	}

	if(ai->arch == AQWEN4){
		vlong hcdim = (vlong)ai->hccount * dim;
		grread(s, &ai->hcmix, (float*)st->hcx.data, pool.ntokens, tid, nactive, &localsense);
		if(pool.verify_mode){
			clsstep(s, pool.verify_logits, &st->xb, pool.ntokens, tid, nactive, &localsense);
			if(tid == 0)
				pool.wall.stepverify++;
			return;
		}
		if(tid == 0 && ai->mtp_nlayers > 0 && s->mtp_h != nil){
			memmove(s->mtp_h, (float*)st->hcx.data + ((vlong)(pool.ntokens - 1) * hcdim), (ulong)hcdim * sizeof(float));
			s->mtp_h_valid = 1;
		}
		xblast = tensorvec((float*)st->xb.data + ((vlong)(pool.ntokens - 1) * dim), F32, dim);
		clsstep(s, (float*)st->logits.data, &xblast, 1, tid, nactive, &localsense);
		if(ai->dflash != nil && s->mtp_k > 0 && cpudflashready(s)){
			static AISession *df1s;
			static int df1p, df1n, df1o;
			if(tid == 0){
				df1s = s;
				df1p = (int)pool.startpos;
				df1n = pool.ntokens;
				df1o = 0;
			}
			dflashctxinline(&df1s, &df1p, &df1n, &df1o, 1, pool.ntokens, tid, nactive, &localsense);
		}
		if(tid == 0 && pool.ntokens == 1)
			pool.wall.stepdecode++;
		return;
	}

	if(pool.verify_mode){
		normstep(&st->xb, &st->x, &ai->rmsfinalweight, pool.ntokens, tid, nactive, &localsense);
		clsstep(s, pool.verify_logits, &st->xb, pool.ntokens, tid, nactive, &localsense);
		if(tid == 0)
			pool.wall.stepverify++;
		return;
	}

	if(ai->mtp_nlayers > 0 && pool.ntokens > 1){
		normstep(&st->xb, &st->x, &ai->rmsfinalweight, pool.ntokens, tid, nactive, &localsense);
		xblast = tensorvec((float*)st->xb.data + ((vlong)(pool.ntokens - 1) * dim), F32, dim);
	} else {
		xlast = tensorvec((float*)st->x.data + ((vlong)(pool.ntokens - 1) * dim), F32, dim);
		xblast = tensorvec(st->xb.data, F32, dim);
		normstep(&xblast, &xlast, &ai->rmsfinalweight, 1, tid, nactive, &localsense);
	}
	if(tid == 0 && ai->mtp_nlayers > 0 && s->mtp_h != nil){
		memmove(s->mtp_h, xblast.data, (ulong)dim * sizeof(float));
		s->mtp_h_valid = 1;
	}

	clsstep(s, (float*)st->logits.data, &xblast, 1, tid, nactive, &localsense);
	if(ai->dflash != nil && s->mtp_k > 0 && cpudflashready(s)){
		static AISession *df1s;
		static int df1p, df1n, df1o;
		if(tid == 0){
			df1s = s;
			df1p = (int)pool.startpos;
			df1n = pool.ntokens;
			df1o = 0;
		}
		dflashctxinline(&df1s, &df1p, &df1n, &df1o, 1, pool.ntokens, tid, nactive, &localsense);
	}
	if(tid == 0 && pool.ntokens == 1)
		pool.wall.stepdecode++;
}

void*
embedrow(AI *ai, u32int tok)
{
	vlong rowbytes = tensorbytes(ai->tokenembeddingtable.kind, 1, ai->dmodel);
	int i;

	if(ai->tokenembeddingtable.shards == nil)
		return (uchar*)ai->tokenembeddingtable.data + (vlong)tok * rowbytes;
	for(i = 0; i < ai->nshards; i++){
		ThreadBounds *b = &pool.bounds[i];
		if((int)tok >= b->clsa0 && (int)tok < b->clsa1)
			return (uchar*)ai->wclslo.shards[i].data + (vlong)((int)tok - b->clsa0) * rowbytes;
		if((int)tok >= b->clsb0 && (int)tok < b->clsb1)
			return (uchar*)ai->wclshi.shards[i].data + (vlong)((int)tok - b->clsb0) * rowbytes;
	}
	sysfatal("embedrow: token %ud out of range", tok);
	return nil;
}

void
embedandrun(AISession *s, u32int *tokens, int ntokens, int startpos)
{
	AI *ai = s->ai;
	vlong dim = ai->dmodel, t, i, e0;
	u32int targetgen;

	pool.session = s;
	pool.tokens = tokens;
	pool.ntokens = ntokens;
	pool.startpos = startpos;
	pool.nactive = pool.nthreads;
	boundsinitai(s->ai, pool.nactive);

	e0 = nsec();
	for(t = 0; t < ntokens; t++)
		tensorcopyf32((float*)s->state.x.data + (t * dim), embedrow(ai, tokens[t]), ai->tokenembeddingtable.kind, dim);
	metricstep(0, M_EMBED, s, nil, &e0, ntokens);

	poolsetgenerating(1);
	pool.pledone = 0;
	targetgen = ++pool.taskgen;
	transformerstep(0, pool.nactive);
	for(i = 1; i < pool.nactive; i++)
		mwait(&pool.donegen[i], targetgen);
}

float*
aiforward(AISession *s, u32int *tokens, int ntokens, int startpos)
{
	assert(s != nil && tokens != nil);
	assert(ntokens > 0 && (ntokens <= MOE_CHUNK || (s->ai->arch == ACHONK && s->gpusessid >= 0)) && ntokens <= s->ai->maxseq);
	assert(startpos >= 0 && startpos + ntokens <= s->ai->maxseq);

	if(s->ai->arch == ACHONK){
		float *lo = (float*)s->state.logits.data;
		if(chonkforward(s, tokens, ntokens, (u32int)startpos, lo) < 0)
			return nil;
		return lo;
	}
	pool.batchn = 0;
	pool.batchlogits = nil;
	embedandrun(s, tokens, ntokens, startpos);
	return pool.logitsout;
}

/* argmode: 0 = full logits readback into logitsout, 1 = GPU argmax into
 * pool.gpuargmaxout, 2 = GPU top-256 candidates into pool.gputopkv/gputopki.
 * Sole caller: aistepbatch in mtp.c. */
float*
aiforwardbatch(AISession **sess, u32int *tokens, int *startpos, int *ntoks, int nbatch, int argmode, float *logitsout)
{
	AI *ai;
	vlong dim, e0;
	int b, i, tot = 0, isspec = 0;
	u32int targetgen;

	assert(sess != nil && tokens != nil && startpos != nil && ntoks != nil);
	assert(nbatch >= 2 && nbatch <= MAXBATCH);
	assert(argmode >= 0 && argmode <= 2);
	assert(argmode != 0 || logitsout != nil);
	ai = sess[0]->ai;
	if(ai->arch == ACHONK){
		int off = 0;
		assert(logitsout != nil);
		for(b = 0; b < nbatch; b++){
			assert(sess[b] != nil);
			if(chonkforward(sess[b], tokens + off, ntoks[b], (u32int)startpos[b], logitsout + (vlong)off * ai->nvocab) < 0)
				return nil;
			off += ntoks[b];
		}
		return logitsout;
	}
	dim = ai->dmodel;

	for(b = 0; b < nbatch; b++){
		assert(sess[b] != nil);
		assert((sess[b]->gpusessid > 0) == (sess[0]->gpusessid > 0));
		assert(ntoks[b] >= 1 && ntoks[b] <= MTP_MAX_DRAFT + 1);
		assert(startpos[b] >= 0 && startpos[b] + ntoks[b] <= (int)ai->maxseq);
		pool.batchsess[b] = sess[b];
		pool.batchpos[b] = startpos[b];
		pool.batchntok[b] = ntoks[b];
		if(ntoks[b] > 1)
			isspec = 1;
		tot += ntoks[b];
	}
	assert(tot <= MOE_CHUNK && tot <= MAXBATCHTOK);

	pool.session = sess[0];
	pool.tokens = tokens;
	pool.ntokens = tot;
	pool.startpos = (u32int)startpos[0];
	pool.batchn = nbatch;
	pool.batchspec = isspec;
	pool.batchlogits = logitsout;
	pool.verify_mode = 0;
	pool.gpuargmax = argmode;
	pool.logitsout = nil;
	pool.nactive = pool.nthreads;
	boundsinitai(ai, pool.nactive);

	e0 = nsec();
	for(b = 0; b < tot; b++)
		tensorcopyf32((float*)sess[0]->state.x.data + ((vlong)b * dim), embedrow(ai, tokens[b]), ai->tokenembeddingtable.kind, dim);
	metricstep(0, M_EMBED, sess[0], nil, &e0, tot);

	poolsetgenerating(1);
	pool.pledone = 0;
	targetgen = ++pool.taskgen;
	transformerstep(0, pool.nactive);
	for(i = 1; i < pool.nactive; i++)
		mwait(&pool.donegen[i], targetgen);

	pool.batchn = 0;
	pool.batchspec = 0;
	pool.batchlogits = nil;
	pool.gpuargmax = 0;
	return pool.logitsout;
}
