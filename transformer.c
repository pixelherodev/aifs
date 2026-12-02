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
wcls1(float *logits, AI *ai, Tensor *xb, int tid)
{
	uchar xbq8raw[128 * sizeof(V3XAct) + 64], *xbact = align64(xbq8raw);
	ThreadBounds *b = &pool.bounds[tid];
	Tensor *wcls = &ai->wcls;
	int bstride = 0, actkind, nvocab, split;
	u32int pend, sstart;

	nvocab = wcls->rows;
	split = draftvocabrange(ai, pool.draftvocab, 0, &pend, &sstart);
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
	float *outs[GEMM_CHUNK], *xs[GEMM_CHUNK];
	Tensor ws, wslice;
	int s0, s1, off, cnt, k;

	if(b1 <= b0)
		return;
	ws = tensorshard(band, tid, b0, b1);
	for(s0 = 0; s0 < ws.rows; s0 += CLSVSTRIP){
		s1 = s0 + CLSVSTRIP;
		if(s1 > ws.rows)
			s1 = ws.rows;
		wslice = tensorslicerows(&ws, s0, s1);
		if(actkind != ACT_NONE){
			for(k = 0; k < ntokens; k++)
				outs[k] = logits + (vlong)k * nvocab + b0 + s0;
			gemmbatch(outs, &wslice, nil, acts, actkind, ntokens);
		} else {
			for(off = 0; off < ntokens; off += GEMM_CHUNK){
				cnt = ntokens - off;
				if(cnt > GEMM_CHUNK) cnt = GEMM_CHUNK;
				for(k = 0; k < cnt; k++){
					xs[k] = xbdata + (vlong)(off + k) * dim;
					outs[k] = logits + (vlong)(off + k) * nvocab + b0 + s0;
				}
				gemmbatch(outs, &wslice, xs, nil, ACT_NONE, cnt);
			}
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
clsstep(AISession *s, float *logits, Tensor *xb, int ntokens, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	uvlong t0, t1;
	vlong w0 = 0;

	w0 = wallstart(tid);
	cycles(&t0);
	if(ntokens > 1)
		wclsbatch(logits, ai, (float*)xb->data, ntokens, ai->nvocab, (int)ai->dmodel, tid);
	else
		wcls1(logits, ai, xb, tid);
	cycles(&t1);
	pool.metrics[tid].cyclescls += (t1 - t0);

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
	uvlong t0, t1;

	for(base = 0; base < ntokens; base += 16){
		nb = ntokens - base;
		if(nb > 16)
			nb = 16;
		if(tid == 0)
			pool.rmsnbatch = nb;
		if(r1 > r0){
			cycles(&t0);
			for(t = 0; t < nb; t++){
				insub = tensorvec((float*)in->data + ((vlong)(base + t) * dim) + r0, F32, r1 - r0);
				pool.rmsss[tid].ss[t] = vecsumsq(&insub);
			}
			cycles(&t1);
			pool.metrics[tid].cyclesnorm += (t1 - t0);
		} else {
			for(t = 0; t < nb; t++)
				pool.rmsss[tid].ss[t] = 0.0f;
		}

		barriersync(tid, nactive, localsense, normreduction, &pool.metrics[tid].syncnormred);

		if(r1 > r0){
			wsub = tensorslicevec(w, r0, r1 - r0);
			cycles(&t0);
			for(t = 0; t < nb; t++){
				insub  = tensorvec((float*)in->data + ((vlong)(base + t) * dim) + r0, F32, r1 - r0);
				outsub = tensorvec((float*)out->data + ((vlong)(base + t) * dim) + r0, F32, r1 - r0);
				rmsnorm(&outsub, &insub, &wsub, pool.rmsscale[t]);
			}
			cycles(&t1);
			pool.metrics[tid].cyclesnorm += (t1 - t0);
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
	}
}

void
normstep(Tensor *out, Tensor *in, Tensor *w, int ntokens, int tid, int nactive, int *localsense)
{
	int t, dim = in->cols;
	uvlong t0, t1;
	vlong w0 = 0;

	assert(out != nil && out->data != nil);
	assert(in != nil && in->data != nil);
	assert(w != nil && w->data != nil);

	w0 = wallstart(tid);

	if(nactive <= 1 || ntokens > 1 || dim <= 8192){
		float invdim = 1.0f / (float)dim;
		float eps = pool.session->ai->rmsnormε;
		for(t = tid; t < ntokens; t += nactive){
			Tensor insub  = tensorvec((float*)in->data + ((vlong)t * dim), F32, dim);
			Tensor outsub = tensorvec((float*)out->data + ((vlong)t * dim), F32, dim);
			float ss, scale;
			cycles(&t0);
			ss = vecsumsq(&insub);
			scale = 1.0f / (float)sqrt((double)ss * invdim + (double)eps);
			rmsnorm(&outsub, &insub, w, scale);
			cycles(&t1);
			pool.metrics[tid].cyclesnorm += (t1 - t0);
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
	} else {
		normsplit(out, in, w, ntokens, tid, nactive, localsense);
	}
	metricnorm(tid, w, ntokens, &w0);
}

static void
layerstep(AISession *s, int layer, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	LayerWeights *lw = &ai->layers[layer];
	vlong kvdim = (vlong)ai->nkvheads * ai->dhead, loff;

	normstep(&s->state.xb, &s->state.x, &lw->rmsattweight, pool.ntokens, tid, nactive, localsense);
	if(ai->layer_types[layer] == LAYER_LINEAR_ATTN){
		deltanetstep(s, lw, s->state.gdn_idx[layer], tid, nactive, localsense);
	} else {
		loff = (vlong)s->state.full_idx[layer] * ai->maxseq * kvdim;
		attnstep(s, lw, &s->kcache, &s->vcache, loff, tid, nactive, localsense);
	}
	normstep(&s->state.xb, &s->state.x, &lw->rmsffnweight, pool.ntokens, tid, nactive, localsense);
	ffnstep(s, lw, tid, nactive, localsense);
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
	vlong statesz = (vlong)st->gdn_state.rows * st->gdn_state.cols;
	vlong convsz = (vlong)st->gdn_conv.rows * st->gdn_conv.cols;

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
		int tot = nvheads * (dv >> 5);
		int idx0 = (tid * tot) / nactive, idx1 = ((tid + 1) * tot) / nactive;
		vlong panelsz = (vlong)dk * 32;
		for(l = 0; l < st->nlinear; l++){
			vlong off0 = ((vlong)l * tot + idx0) * panelsz;
			vlong off1 = ((vlong)l * tot + idx1) * panelsz;
			touchrange((uchar*)((float*)st->gdn_state.data + off0), (uchar*)((float*)st->gdn_state.data + off1));
			for(t = 0; s->gdn_state_bak != nil && t < nbak; t++)
				touchrange((uchar*)(s->gdn_state_bak + (vlong)t * statesz + off0),
					(uchar*)(s->gdn_state_bak + (vlong)t * statesz + off1));
		}
		return;
	}
	if(b->gdn_h1 > b->gdn_h0){
		for(l = 0; l < st->nlinear; l++){
			vlong off0 = ((vlong)l * nvheads + b->gdn_h0) * dk * dv;
			vlong off1 = ((vlong)l * nvheads + b->gdn_h1) * dk * dv;
			touchrange((uchar*)((float*)st->gdn_state.data + off0), (uchar*)((float*)st->gdn_state.data + off1));
			for(t = 0; s->gdn_state_bak != nil && t < nbak; t++)
				touchrange((uchar*)(s->gdn_state_bak + (vlong)t * statesz + off0),
					(uchar*)(s->gdn_state_bak + (vlong)t * statesz + off1));
		}
	}
}

static void
warmupstate(AISession *s, ThreadBounds *b, int tid, int nactive)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	int ntouch = MTP_MAX_DRAFT + 1;
	int nbak = (s->mtp_k > 0) ? MTP_MAX_DRAFT : 0;

	touchrows(&st->x, ntouch);
	touchrows(&st->xb, ntouch);
	touchrows(&st->xb2, ntouch);
	touchrows(&st->q, ntouch);
	touchrows(&st->k, ntouch);
	touchrows(&st->v, ntouch);
	touchrows(&st->qg, ntouch);
	touchrows(&st->hb, ntouch);
	touchrows(&st->hb2, ntouch);
	touchrows(&st->logits, st->logits.rows);
	touchrows(&st->moe_logits, ntouch);
	touchrows(&st->moe_hb, ntouch);
	touchrows(&st->gdn_qkv, ntouch);
	touchrows(&st->gdn_z, ntouch);
	touchrows(&st->gdn_b, ntouch);
	touchrows(&st->gdn_a, ntouch);
	touchrows(&st->gdn_y, ntouch);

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
		touchrange(st->xbq8, st->xbq8 + (vlong)ntouch * (((maxcols + 127) / 128 + 1) * (vlong)sizeof(V3XAct)));
	}
	if(s->verify_logits != nil && nbak > 0)
		touchrange((uchar*)s->verify_logits, (uchar*)s->verify_logits + (vlong)(nbak + 1) * ai->nvocab * sizeof(float));
	if(s->mtp_h != nil)
		touchrange((uchar*)s->mtp_h, (uchar*)s->mtp_h + (vlong)ai->dmodel * sizeof(float));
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
	boundsinit(s, pool.nactive);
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

	s = pool.session;
	assert(s != nil && s->ai != nil);
	ai = s->ai;
	st = &s->state;
	dim = ai->dmodel;
	localsense = pool.bar.releasesense;

	if(gpu.forward != nil && gpu.forward(s, tid, nactive, &localsense)){
		pool.donegen[tid] = pool.taskgen;
		return;
	}

	for(layer = 0; layer < (int)ai->nlayers; layer++)
		layerstep(s, layer, tid, nactive, &localsense);

	if(pool.verify_mode){
		normstep(&st->xb, &st->x, &ai->rmsfinalweight, pool.ntokens, tid, nactive, &localsense);
		clsstep(s, pool.verify_logits, &st->xb, pool.ntokens, tid, nactive, &localsense);
		pool.donegen[tid] = pool.taskgen;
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
	pool.donegen[tid] = pool.taskgen;
}

static void*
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
	pool.ntokens = ntokens;
	pool.startpos = startpos;
	pool.nactive = pool.nthreads;
	boundsinit(s, pool.nactive);

	e0 = nsec();
	for(t = 0; t < ntokens; t++)
		tensorcopyf32((float*)s->state.x.data + (t * dim), embedrow(ai, tokens[t]), ai->tokenembeddingtable.kind, dim);
	metricstep(0, M_EMBED, s, nil, &e0, ntokens);

	poolsetgenerating(1);
	targetgen = ++pool.taskgen;
	transformerstep(0, pool.nactive);
	for(i = 1; i < pool.nactive; i++)
		mwait(&pool.donegen[i], targetgen);
}

float*
aiforward(AISession *s, u32int *tokens, int ntokens, int startpos)
{
	assert(s != nil && tokens != nil);
	assert(ntokens > 0 && ntokens <= MOE_CHUNK && ntokens <= s->ai->maxseq);
	assert(startpos >= 0 && startpos + ntokens <= s->ai->maxseq);

	embedandrun(s, tokens, ntokens, startpos);
	return pool.logitsout;
}
