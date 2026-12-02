#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"
#include "gpu.h"

static void
uploadaux(Tensor *t)
{
	vlong n;
	float *tmp;

	if(t->data == nil || t->gpuid > 0)
		return;
	n = (vlong)t->rows * t->cols;
	if(t->kind == F32){
		t->gpuid = gpuuploadf32((float*)t->data, n);
	} else {
		tmp = malloc((ulong)(n * sizeof(float)));
		if(tmp == nil)
			sysfatal("uploadaux: OOM");
		tensorcopyf32(tmp, t->data, t->kind, n);
		t->gpuid = gpuuploadf32(tmp, n);
		free(tmp);
	}
	if(t->gpuid <= 0)
		sysfatal("gpuuploadf32 failed for aux tensor (%dx%d)", t->rows, t->cols);
}

static void
uploadlayeraux(LayerWeights *lw)
{
	uploadaux(&lw->rmsattweight);
	uploadaux(&lw->rmsffnweight);
	if(lw->type == LAYER_LINEAR_ATTN){
		uploadaux(&lw->in_proj_a);
		uploadaux(&lw->in_proj_b);
		uploadaux(&lw->conv1d_w);
		uploadaux(&lw->dt_bias);
		uploadaux(&lw->A_log);
		uploadaux(&lw->lin_norm);
	} else {
		uploadaux(&lw->q_norm);
		uploadaux(&lw->k_norm);
		uploadaux(&lw->bq);
		uploadaux(&lw->bk);
		uploadaux(&lw->bv);
	}
}

static void
reglayer(int ismtp, int layer, LayerWeights *lw)
{
	GpuLayerCfg lc;

	memset(&lc, 0, sizeof(lc));
	lc.islinear = (lw->type == LAYER_LINEAR_ATTN);
	lc.rmsatt = lw->rmsattweight.gpuid;
	lc.rmsffn = lw->rmsffnweight.gpuid;
	lc.shw1 = lw->sharedw1.gpuid;
	lc.shw3 = lw->sharedw3.gpuid;
	lc.shw2 = lw->shared_w2.gpuid;
	if(lc.islinear){
		lc.qkv = lw->in_proj_qkv.gpuid;
		lc.z = lw->in_proj_z.gpuid;
		lc.a = lw->in_proj_a.gpuid;
		lc.b = lw->in_proj_b.gpuid;
		lc.convw = lw->conv1d_w.gpuid;
		lc.dtbias = lw->dt_bias.gpuid;
		lc.alog = lw->A_log.gpuid;
		lc.linnorm = lw->lin_norm.gpuid;
		lc.outproj = lw->out_proj.gpuid;
	} else {
		lc.wq = lw->wq.gpuid;
		lc.wk = lw->wk.gpuid;
		lc.wv = lw->wv.gpuid;
		lc.wo = lw->wo.gpuid;
		lc.qnorm = lw->q_norm.gpuid;
		lc.knorm = lw->k_norm.gpuid;
		lc.bq = lw->bq.gpuid;
		lc.bk = lw->bk.gpuid;
		lc.bv = lw->bv.gpuid;
	}
	gpulayerreg(ismtp, layer, &lc);
}

static void
gpumodelreg(AI *ai)
{
	GpuModelCfg mc;
	u32int l;

	memset(&mc, 0, sizeof(mc));
	mc.dmodel = (int)ai->dmodel;
	mc.nvocab = (int)ai->nvocab;
	mc.nheads = (int)ai->nheads;
	mc.nkvheads = (int)ai->nkvheads;
	mc.dhead = (int)ai->dhead;
	mc.ropedim = (int)ai->ropedim;
	mc.attngate = (int)ai->attn_output_gate;
	mc.convdim = (int)ai->linear_conv_dim;
	mc.valdim = (int)ai->linear_val_dim;
	mc.nvheads = (int)ai->linear_nvheads;
	mc.dk = (int)ai->linear_d_v;
	mc.dv = (int)ai->linear_d_v;
	mc.K = (int)ai->linear_kernel;
	mc.eps = ai->rmsnormε;
	mc.ropecos = ai->gpuropecos;
	mc.ropesin = ai->gpuropesin;
	mc.rmsfinal = ai->rmsfinalweight.gpuid;
	mc.wcls = ai->wcls.gpuid;
	mc.mtpnorm = ai->mtp_norm.gpuid;
	mc.nlayers = (int)ai->nlayers;
	mc.mtpnlayers = (int)ai->mtp_nlayers;
	gpumodelinit(&mc);

	for(l = 0; l < ai->nlayers; l++)
		reglayer(0, (int)l, &ai->layers[l]);
	for(l = 0; l < ai->mtp_nlayers; l++)
		reglayer(1, (int)l, &ai->mtp_layers[l]);
}

static void
gpuloadaux(AI *ai)
{
	vlong ropen;
	u32int l;

	if(!gpuactive())
		return;
	for(l = 0; l < ai->nlayers; l++)
		uploadlayeraux(&ai->layers[l]);
	uploadaux(&ai->rmsfinalweight);
	for(l = 0; l < ai->mtp_nlayers; l++)
		uploadlayeraux(&ai->mtp_layers[l]);
	if(ai->mtp_nlayers > 0)
		uploadaux(&ai->mtp_norm);
	ropen = (vlong)ai->maxseq * (ai->ropedim / 2);
	ai->gpuropecos = gpuuploadf32(ai->ropecos, ropen);
	ai->gpuropesin = gpuuploadf32(ai->ropesin, ropen);
	gpumodelreg(ai);
}

static int
gpulayerready(LayerWeights *lw)
{
	if(!lw->is_moe || lw->rmsattweight.gpuid <= 0 || lw->rmsffnweight.gpuid <= 0)
		return 0;
	if(lw->type == LAYER_LINEAR_ATTN){
		return (lw->in_proj_qkv.gpuid > 0 && lw->in_proj_z.gpuid > 0 &&
			lw->in_proj_a.gpuid > 0 && lw->in_proj_b.gpuid > 0 &&
			lw->conv1d_w.gpuid > 0 && lw->dt_bias.gpuid > 0 &&
			lw->A_log.gpuid > 0 && lw->lin_norm.gpuid > 0 &&
			lw->out_proj.gpuid > 0);
	}
	return (lw->wq.gpuid > 0 && lw->wk.gpuid > 0 && lw->wv.gpuid > 0 && lw->wo.gpuid > 0);
}

static int
gpuspineready(AISession *s)
{
	AI *ai = s->ai;
	u32int l;

	if(s->gpusessid <= 0 || ai->gpuropecos <= 0 || ai->rmsfinalweight.gpuid <= 0 || ai->wcls.gpuid <= 0)
		return 0;
	for(l = 0; l < ai->nlayers; l++){
		if(!gpulayerready(&ai->layers[l]))
			return 0;
	}
	return 1;
}

static int
gpumtpready(AISession *s)
{
	AI *ai = s->ai;
	u32int l;

	if(s->gpusessid <= 0 || ai->gpuropecos <= 0 || ai->mtp_nlayers == 0 || ai->mtp_norm.gpuid <= 0)
		return 0;
	for(l = 0; l < ai->mtp_nlayers; l++){
		if(!gpulayerready(&ai->mtp_layers[l]))
			return 0;
	}
	return 1;
}

static void
gpusessinit(AISession *s, int nfull, int nlinear)
{
	AI *ai = s->ai;
	GpuSessionCfg gcfg;

	if(!gpuactive() || ai->gpuropecos <= 0)
		return;
	memset(&gcfg, 0, sizeof(gcfg));
	gcfg.nfull = nfull;
	gcfg.nkvheads = (int)ai->nkvheads;
	gcfg.maxseq = (int)ai->maxseq;
	gcfg.dhead = (int)ai->dhead;
	gcfg.nlinear = nlinear;
	gcfg.nvheads = (int)ai->linear_nvheads;
	gcfg.dk = (int)ai->linear_d_v;
	gcfg.dv = (int)ai->linear_d_v;
	gcfg.convdim = (int)ai->linear_conv_dim;
	gcfg.K = (int)ai->linear_kernel;
	gcfg.mtpnlayers = (int)ai->mtp_nlayers;
	gcfg.hasbak = (ai->mtp_nlayers > 0);
	s->gpusessid = gpusessioninit(&gcfg);
}

static void
gpusessreset(AISession *s)
{
	if(s->gpusessid > 0)
		gpusessionreset(s->gpusessid);
}

static void
gpusessfree(AISession *s)
{
	if(s->gpusessid > 0){
		gpusessionfree(s->gpusessid);
		s->gpusessid = 0;
	}
}

static void
gpusesssnapsave(AISession *s, AISessionSnapshot *snap)
{
	gpusnapsave(s->gpusessid, snap->gdnstate, snap->statesize, snap->gdnconv, snap->convsize);
}

static void
gpusesssnaprestore(AISession *s, AISessionSnapshot *snap)
{
	gpusnaprestore(s->gpusessid, snap->gdnstate, snap->statesize, snap->gdnconv, snap->convsize);
}

static void
gpusesskvsave(AISession *s, u16int *kv, u16int *mtpkv, int npos, int mtpnpos)
{
	gpusnapkvsave(s->gpusessid, kv, mtpkv, npos, mtpnpos);
}

static void
gpusesskvrestore(AISession *s, u16int *kv, u16int *mtpkv, int npos, int mtpnpos)
{
	gpusnapkvrestore(s->gpusessid, kv, mtpkv, npos, mtpnpos);
}

static void
gpusessgdnrollback(AISession *s, int slot)
{
	gpugdnrollback(s->gpusessid, slot);
}

static void
gpugdnrun(AISession *s, LayerWeights *lw, int layer, int lidx, int cnt, uchar *xbq8, int bstride)
{
	uvlong t0, t1;
	vlong w0 = nsec();

	cycles(&t0);
	gpugdnlayer(s->gpusessid, layer, lidx, cnt, pool.verify_mode, (float*)s->state.xb.data, xbq8, bstride);
	cycles(&t1);
	pool.metrics[0].cyclesgpu += (t1 - t0);
	metricstep(0, M_GPUGDN, s, lw, &w0, 0);
}

static void
gpuattnrun(AISession *s, LayerWeights *lw, int layer, int fidx, int ismtp, int cnt, uchar *xbq8, int bstride)
{
	uvlong t0, t1;
	vlong w0 = nsec();

	cycles(&t0);
	gpuattnlayer(s->gpusessid, layer, fidx, ismtp, pool.startpos, cnt, (float*)s->state.xb.data, xbq8, bstride);
	cycles(&t1);
	pool.metrics[0].cyclesgpu += (t1 - t0);
	metricstep(0, M_GPUATTN, s, lw, &w0, 0);
}

static void
gpufinalclsrun(AISession *s, int ismtp, int ntok, int allowsplit, float *xbout, float *logitsout, int argmax, int wantp1)
{
	AI *ai = s->ai;
	u32int pend = 0, sstart = 0;
	int split = 0, rows, r1a = 0, r0b = 0, r1b = 0;
	uvlong t0, t1;
	vlong w0;

	if(logitsout != nil){
		if(allowsplit && ntok == 1)
			split = draftvocabrange(ai, pool.draftvocab, 0, &pend, &sstart);
		r1a = split ? (int)pend : (int)ai->nvocab;
		r0b = split ? (int)sstart : 0;
		r1b = split ? (int)ai->nvocab : 0;
	}

	w0 = nsec();
	cycles(&t0);
	gpufinalnormcls(ismtp, ntok, r1a, r0b, r1b, argmax, wantp1, xbout, logitsout, pool.gpuargmaxout, &pool.gpup1out);
	cycles(&t1);
	pool.metrics[0].cyclesgpu += (t1 - t0);
	if(logitsout != nil){
		rows = split ? ((int)pend + (int)(ai->nvocab - sstart)) : ai->wcls.rows;
		metricstep(0, ismtp ? M_GPUMTPCLS : M_GPUCLS, s, nil, &w0, rows);
		pool.logitsout = logitsout;
	}
}

static void
gpulayerstep(AISession *s, LayerWeights *lw, int layer, int fidx, int lidx, int ismtp, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	vlong dim = ai->dmodel;
	int cnt = pool.ntokens, bstride = 0, hasshared;
	uchar *xbq8 = st->xbq8;

	assert(cnt <= MOE_CHUNK);
	actprepkind(Q8_K64, dim, &bstride);
	if(bstride == 0)
		bstride = (int)(((dim + 127) >> 7) * (vlong)sizeof(V3XAct));
	hasshared = (lw->sharedw1.gpuid > 0 && lw->sharedw3.gpuid > 0 && lw->shared_w2.gpuid > 0);

	if(tid == 0){
		if(lw->type == LAYER_LINEAR_ATTN)
			gpugdnrun(s, lw, layer, lidx, cnt, xbq8, bstride);
		else
			gpuattnrun(s, lw, layer, fidx, ismtp, cnt, xbq8, bstride);
		if(hasshared)
			metricstep(0, M_GPUSHARED, s, lw, nil, 0);
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);

	moeroutedstep(s, lw, xbq8, bstride, (float*)st->xb2.data, tid, nactive, localsense);
	if(tid == 0)
		gpumoecommit((float*)st->xb2.data, st->shared_gate_val, hasshared, (int)dim, cnt);
}

static void
gpufinalstep(AISession *s, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	vlong dim = ai->dmodel;
	Tensor xblast;

	if(pool.verify_mode){
		if(tid == 0)
			gpufinalclsrun(s, 0, pool.ntokens, 0, (float*)st->xb.data, pool.verify_logits, pool.gpuargmax, 0);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);
		return;
	}
	if(pool.ntokens == 1){
		if(tid == 0){
			gpufinalclsrun(s, 0, 1, 1, (float*)st->xb.data, (float*)st->logits.data, 0, 0);
			if(ai->mtp_nlayers > 0 && s->mtp_h != nil){
				memmove(s->mtp_h, st->xb.data, (ulong)dim * sizeof(float));
				s->mtp_h_valid = 1;
			}
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);
		return;
	}
	/* Prefill (ntokens > 1): norm all tokens on GPU, then wcls on last token */
	if(tid == 0){
		gpufinalclsrun(s, 0, pool.ntokens, 0, (float*)st->xb.data, nil, 0, 0);
		if(ai->mtp_nlayers > 0 && s->mtp_h != nil){
			memmove(s->mtp_h, (float*)st->xb.data + ((vlong)(pool.ntokens - 1) * dim), (ulong)dim * sizeof(float));
			s->mtp_h_valid = 1;
		}
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);
	xblast = tensorvec((float*)st->xb.data + ((vlong)(pool.ntokens - 1) * dim), F32, dim);
	if(tid == 0){
		int bstride = 0;
		uchar xbq8raw[128 * sizeof(V3XAct) + 64], *xbq8 = align64(xbq8raw);
		vlong w0 = nsec();
		uvlong t0, t1;

		cycles(&t0);
		actprepkind(ai->wcls.kind, ai->wcls.cols, &bstride);
		assert(bstride > 0 && bstride <= (int)(128 * sizeof(V3XAct)));
		quantizev3act(xbq8, (float*)xblast.data, (int)dim);
		gpucls((float*)st->logits.data, ai->nvocab, ai->wcls.gpuid, xbq8, bstride, 1, 0, ai->nvocab, 0, 0);
		cycles(&t1);
		pool.metrics[0].cyclescls += (t1 - t0);
		pool.wall.cls += nsec() - w0;
		pool.wall.bytes_cls += tensorbytes(ai->wcls.kind, ai->wcls.rows, ai->wcls.cols);
		pool.logitsout = (float*)st->logits.data;
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].synccls);
}

static int
gputransformerforward(AISession *s, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	int layer;

	if(!gpuspineready(s))
		return 0;
	if(tid == 0)
		gpuxupload((float*)st->x.data, (int)ai->dmodel, pool.ntokens);
	for(layer = 0; layer < (int)ai->nlayers; layer++)
		gpulayerstep(s, &ai->layers[layer], layer, st->full_idx[layer], st->gdn_idx[layer], 0, tid, nactive, localsense);
	gpufinalstep(s, tid, nactive, localsense);
	return 1;
}

static int
gputransformermtpfc(AISession *s, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	vlong dim = ai->dmodel, w0 = 0;
	int t;

	if(ai->mtp_fc.gpuid <= 0)
		return 0;
	if(tid == 0){
		uvlong t0, t1;
		int bstride = 0;
		uchar stackq8[16384], *fcq8, *fcq8a;
		vlong need;

		w0 = nsec();
		cycles(&t0);
		actprepkind(ai->mtp_fc.kind, 2 * dim, &bstride);
		assert(bstride > 0);
		need = (vlong)pool.ntokens * bstride + 64;
		fcq8 = (need <= (vlong)sizeof(stackq8)) ? stackq8 : malloc((ulong)need);
		if(fcq8 == nil)
			sysfatal("gpumtpfc: OOM fcq8");
		fcq8a = align64(fcq8);
		for(t = 0; t < pool.ntokens; t++)
			quantizev3act(fcq8a + (vlong)t * bstride, s->mtp_fc_in + (vlong)t * 2 * dim, (int)(2 * dim));
		gpugemv1((float*)st->x.data, dim, ai->mtp_fc.gpuid, fcq8a, bstride, pool.ntokens);
		if(fcq8 != stackq8)
			free(fcq8);
		cycles(&t1);
		pool.metrics[0].cyclesgpu += (t1 - t0);
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);
	metricstep(tid, M_GPUMTPFC, s, nil, &w0, 0);
	return 1;
}

static int
gputransformermtp(AISession *s, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	int l;

	if(!gpumtpready(s))
		return 0;
	if(tid == 0)
		gpuxupload((float*)st->x.data, (int)ai->dmodel, pool.ntokens);
	for(l = 0; l < (int)ai->mtp_nlayers; l++)
		gpulayerstep(s, &ai->mtp_layers[l], l, l, -1, 1, tid, nactive, localsense);
	if(!pool.mtp_prefill){
		if(tid == 0)
			gpufinalclsrun(s, 1, 1, 1, pool.mtp_h_out, (float*)st->logits.data, pool.gpuargmax, pool.gpuwantp1);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);
	}
	return 1;
}

void
gputransformerinit(void)
{
	gpu.init = gpuinit;
	gpu.active = gpuactive;
	gpu.supports = gpusupports;
	gpu.upload = gpuupload;
	gpu.uploadfd = gpuuploadfd;
	gpu.stats = gpustats;
	gpu.loadaux = gpuloadaux;
	gpu.sessinit = gpusessinit;
	gpu.sessreset = gpusessreset;
	gpu.sessfree = gpusessfree;
	gpu.snapsave = gpusesssnapsave;
	gpu.snaprestore = gpusesssnaprestore;
	gpu.snapkvsave = gpusesskvsave;
	gpu.snapkvrestore = gpusesskvrestore;
	gpu.gdnrollback = gpusessgdnrollback;
	gpu.spineready = gpuspineready;
	gpu.mtpready = gpumtpready;
	gpu.forward = gputransformerforward;
	gpu.mtpfc = gputransformermtpfc;
	gpu.mtp = gputransformermtp;
}
