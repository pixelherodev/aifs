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
uploadhcaux(HyperConn *hc)
{
	uploadaux(&hc->hcnorm);
	uploadaux(&hc->winject);
}

static void
uploadlayeraux(LayerWeights *lw)
{
	uploadaux(&lw->pleconvw);
	uploadaux(&lw->plenormconv);
	uploadaux(&lw->plenormkey);
	uploadaux(&lw->plenormquery);
	uploadaux(&lw->rmsattweight);
	uploadaux(&lw->rmsffnweight);
	uploadhcaux(&lw->attnhc);
	uploadhcaux(&lw->mlphc);
	if(lw->gate.data != nil && (lw->gate.kind == F32 || lw->gate.kind == F16 || lw->gate.kind == BF16))
		uploadaux(&lw->gate);
	if(lw->shared_gate.data != nil && (lw->shared_gate.kind == F32 || lw->shared_gate.kind == F16 || lw->shared_gate.kind == BF16))
		uploadaux(&lw->shared_gate);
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
		uploadaux(&lw->idxqnorm);
		uploadaux(&lw->idxknorm);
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
	lc.plekey       = lw->plekey.gpuid;
	lc.pleval       = lw->pleval.gpuid;
	lc.pleconvw     = lw->pleconvw.gpuid;
	lc.plenormconv  = lw->plenormconv.gpuid;
	lc.plenormkey   = lw->plenormkey.gpuid;
	lc.plenormquery = lw->plenormquery.gpuid;
	lc.rmsatt = lw->rmsattweight.gpuid;
	lc.rmsffn = lw->rmsffnweight.gpuid;
	lc.attnhcnorm = lw->attnhc.hcnorm.gpuid;
	lc.attnhcdown = lw->attnhc.wdown.gpuid;
	lc.attnhcup   = lw->attnhc.wup.gpuid;
	lc.attnhcinj  = lw->attnhc.winject.gpuid;
	lc.mlphcnorm  = lw->mlphc.hcnorm.gpuid;
	lc.mlphcdown  = lw->mlphc.wdown.gpuid;
	lc.mlphcup    = lw->mlphc.wup.gpuid;
	lc.mlphcinj   = lw->mlphc.winject.gpuid;
	lc.shw1 = lw->sharedw1.gpuid;
	lc.shw3 = lw->sharedw3.gpuid;
	lc.shw2 = lw->shared_w2.gpuid;
	lc.gate = lw->gate.gpuid;
	lc.shgate = lw->shared_gate.gpuid;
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
		lc.idxqk = lw->idxqk.gpuid;
		lc.idxqnorm = lw->idxqnorm.gpuid;
		lc.idxknorm = lw->idxknorm.gpuid;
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
	/* attntile (attn.c) sizes its qs/os stacks as MAXATTNQ(144) pointers;
	 * a GQA ratio above that silently overflows them mid-decode. Fail at
	 * model registration instead, where the geometry is still intact. */
	if(ai->nkvheads == 0 || (int)ai->nheads / (int)ai->nkvheads > ATTNMAXQ)
		sysfatal("bad gqa geometry: nheads %ud nkvheads %ud (limit %d)", ai->nheads, ai->nkvheads, ATTNMAXQ);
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
	mc.hccount = (int)ai->hccount;
	mc.hclowrank = (int)ai->hclowrank;
	mc.gdnsigmoid = (ai->arch == AQWEN4);
	mc.hcmixnorm = ai->hcmix.hcnorm.gpuid;
	mc.hcmixdown = ai->hcmix.wdown.gpuid;
	mc.hcmixup = ai->hcmix.wup.gpuid;
	mc.mtphcmixnorm = ai->mtphcmix.hcnorm.gpuid;
	mc.mtphcmixdown = ai->mtphcmix.wdown.gpuid;
	mc.mtphcmixup = ai->mtphcmix.wup.gpuid;
	mc.pleembeddim = (int)ai->pleembeddim;
	mc.pleconvk = (int)ai->pleconvk;
	mc.plengram = (int)ai->plengram;
	mc.idxnheads = (int)ai->idxnheads;
	mc.idxkvheads = (int)ai->idxkvheads;
	mc.idxheaddim = (int)ai->idxheaddim;
	mc.idxcompress = (int)ai->idxcompress;
	mc.idxbudget = (int)ai->idxbudget;
	mc.nexperts = (int)ai->nexperts;
	gpumodelinit(&mc);

	for(l = 0; l < ai->nlayers; l++)
		reglayer(0, (int)l, &ai->layers[l]);
	for(l = 0; l < ai->mtp_nlayers; l++)
		reglayer(1, (int)l, &ai->mtp_layers[l]);
	if(ai->dflash != nil){
		DFlashModel *df = ai->dflash;
		GpuDFlashCfg dc;
		u32int i;
		memset(&dc, 0, sizeof(dc));
		dc.nlayers = (int)df->nlayers;
		dc.dmodel = (int)df->dmodel;
		dc.dff = (int)df->dff;
		dc.nheads = (int)df->nheads;
		dc.nkvheads = (int)df->nkvheads;
		dc.dhead = (int)df->dhead;
		dc.sliding_window = (int)df->sliding_window;
		dc.block_size = (int)df->block_size;
		dc.conv_k = (int)df->conv_k;
		dc.conv_group_size = (int)df->conv_group_size;
		dc.ntargetlayers = (int)df->ntargetlayers;
		dc.is_causal = (int)df->is_causal;
		dc.rope_theta = df->rope_theta;
		dc.rmsnorm_eps = df->rmsnorm_eps;
		for(i = 0; i < df->ntargetlayers && i < 16; i++)
			dc.target_layer_ids[i] = (int)df->target_layer_ids[i];
		dc.fc = df->fc.gpuid;
		dc.hidden_norm = df->hidden_norm.gpuid;
		dc.norm = df->norm.gpuid;
		gpudflashinit(&dc);
		for(l = 0; l < df->nlayers; l++){
			DFlashLayer *dl = &df->layers[l];
			GpuDFlashLayerCfg dlc;
			memset(&dlc, 0, sizeof(dlc));
			dlc.input_norm = dl->input_norm.gpuid;
			dlc.attn_conv_base = dl->attn_conv_base.gpuid;
			dlc.attn_conv_proj = dl->attn_conv_proj.gpuid;
			dlc.wq = dl->wq.gpuid;
			dlc.wk = dl->wk.gpuid;
			dlc.wv = dl->wv.gpuid;
			dlc.wo = dl->wo.gpuid;
			dlc.q_norm = dl->q_norm.gpuid;
			dlc.k_norm = dl->k_norm.gpuid;
			dlc.post_attn_norm = dl->post_attn_norm.gpuid;
			dlc.mlp_conv_base = dl->mlp_conv_base.gpuid;
			dlc.mlp_conv_proj = dl->mlp_conv_proj.gpuid;
			dlc.w1 = dl->w1.gpuid;
			dlc.w3 = dl->w3.gpuid;
			dlc.w2 = dl->w2.gpuid;
			gpudflashlayerreg((int)l, &dlc);
		}
	}
}

static void
gpuregmoelayer(AI *ai, LayerWeights *lw, int clayer)
{
	u32int e;

	if(!lw->is_moe || lw->ew1 == nil || lw->ew3 == nil || lw->ew2 == nil)
		return;
	for(e = 0; e < ai->nexperts; e++){
		Tensor *t1 = &lw->ew1[e];
		Tensor *t3 = &lw->ew3[e];
		Tensor *t2 = &lw->ew2[e];
		int g1 = 0, ng1 = 0, g3 = 0, ng3 = 0, g2 = 0, ng2 = 0;
		vlong bb1 = 0, bb3 = 0, bb2 = 0;
		vlong tb1, tb3, tb2;

		if(t1->shards != nil || t3->shards != nil || t2->shards != nil)
			continue;
		if(t1->data == nil || t3->data == nil || t2->data == nil)
			continue;
		v3geom(t1->kind, t1->rows, t1->cols, &g1, &ng1, &bb1);
		v3geom(t3->kind, t3->rows, t3->cols, &g3, &ng3, &bb3);
		v3geom(t2->kind, t2->rows, t2->cols, &g2, &ng2, &bb2);
		tb1 = tensorbytes(t1->kind, t1->rows, t1->cols);
		tb3 = tensorbytes(t3->kind, t3->rows, t3->cols);
		tb2 = tensorbytes(t2->kind, t2->rows, t2->cols);
		gpumoecachereg(clayer, (int)e,
			t1->kind, t1->rows, t1->cols, g1, ng1, bb1, tb1, t1->data,
			t3->kind, t3->rows, t3->cols, g3, ng3, bb3, tb3, t3->data,
			t2->kind, t2->rows, t2->cols, g2, ng2, bb2, tb2, t2->data);
	}
}

static void
gpuregmoecache(AI *ai)
{
	u32int l;

	if(ai->nexperts == 0 || ai->moe_dff == 0)
		return;
	gpumoecacheinit((int)(ai->nlayers + ai->mtp_nlayers), (int)ai->nexperts, (int)ai->dmodel, (int)ai->moe_dff);
	for(l = 0; l < ai->nlayers; l++)
		gpuregmoelayer(ai, &ai->layers[l], (int)l);
	for(l = 0; l < ai->mtp_nlayers; l++)
		gpuregmoelayer(ai, &ai->mtp_layers[l], (int)(ai->nlayers + l));
	gpumoepfprepin();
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
	uploadhcaux(&ai->hcmix);
	for(l = 0; l < ai->mtp_nlayers; l++)
		uploadlayeraux(&ai->mtp_layers[l]);
	if(ai->mtp_nlayers > 0){
		if(ai->arch == AQWEN4)
			uploadhcaux(&ai->mtphcmix);
		else
			uploadaux(&ai->mtp_norm);
	}
	if(ai->dflash != nil){
		DFlashModel *df = ai->dflash;
		uploadaux(&df->hidden_norm);
		uploadaux(&df->norm);
		for(l = 0; l < df->nlayers; l++){
			DFlashLayer *dl = &df->layers[l];
			uploadaux(&dl->input_norm);
			uploadaux(&dl->attn_conv_base);
			uploadaux(&dl->q_norm);
			uploadaux(&dl->k_norm);
			uploadaux(&dl->post_attn_norm);
			uploadaux(&dl->mlp_conv_base);
		}
	}
	ropen = (vlong)ai->maxseq * (ai->ropedim / 2);
	ai->gpuropecos = gpuuploadf32(ai->ropecos, ropen);
	ai->gpuropesin = gpuuploadf32(ai->ropesin, ropen);
	gpumodelreg(ai);
	gpuregmoecache(ai);
}

static int
gpuhcready(HyperConn *hc, int needinj)
{
	if(hc->hcnorm.gpuid <= 0 || hc->wdown.gpuid <= 0 || hc->wup.gpuid <= 0)
		return 0;
	if(needinj && hc->winject.gpuid <= 0)
		return 0;
	return 1;
}

static int
gpulayerready(AI *ai, LayerWeights *lw)
{
	if(!lw->is_moe)
		return 0;
	if(ai->arch == AQWEN4){
		if(!gpuhcready(&lw->attnhc, 1) || !gpuhcready(&lw->mlphc, 1))
			return 0;
		if(ai->plefd >= 0 && lw->plekey.rows > 0){
			if(lw->plekey.gpuid <= 0 || lw->pleval.gpuid <= 0 ||
			   lw->pleconvw.gpuid <= 0 || lw->plenormconv.gpuid <= 0 ||
			   lw->plenormkey.gpuid <= 0 || lw->plenormquery.gpuid <= 0)
				return 0;
		}
	} else {
		if(lw->rmsattweight.gpuid <= 0 || lw->rmsffnweight.gpuid <= 0)
			return 0;
	}
	if(lw->type == LAYER_LINEAR_ATTN){
		return (lw->in_proj_qkv.gpuid > 0 && lw->in_proj_z.gpuid > 0 &&
			lw->in_proj_a.gpuid > 0 && lw->in_proj_b.gpuid > 0 &&
			lw->conv1d_w.gpuid > 0 && lw->dt_bias.gpuid > 0 &&
			lw->A_log.gpuid > 0 && lw->lin_norm.gpuid > 0 &&
			lw->out_proj.gpuid > 0);
	}
	if(ai->arch == AQWEN4 && ai->idxnheads > 0){
		if(lw->idxqk.gpuid <= 0 || lw->idxqnorm.gpuid <= 0 || lw->idxknorm.gpuid <= 0)
			return 0;
	}
	return (lw->wq.gpuid > 0 && lw->wk.gpuid > 0 && lw->wv.gpuid > 0 && lw->wo.gpuid > 0);
}

static int
gpulayersready(AI *ai, LayerWeights *layers, u32int n)
{
	u32int l;

	for(l = 0; l < n; l++)
		if(!gpulayerready(ai, &layers[l]))
			return 0;
	return 1;
}

static int
gpuspineready(AISession *s)
{
	AI *ai = s->ai;
	int finalok = (ai->arch == AQWEN4) ? gpuhcready(&ai->hcmix, 0) : (ai->rmsfinalweight.gpuid > 0);

	return s->gpusessid > 0 && ai->gpuropecos > 0 && finalok &&
		ai->wcls.gpuid > 0 && gpulayersready(ai, ai->layers, ai->nlayers);
}

static int
gpumtpready(AISession *s)
{
	AI *ai = s->ai;
	int finalok = (ai->arch == AQWEN4) ? gpuhcready(&ai->mtphcmix, 0) : (ai->mtp_norm.gpuid > 0);

	return s->gpusessid > 0 && ai->gpuropecos > 0 && ai->mtp_nlayers > 0 &&
		finalok && gpulayersready(ai, ai->mtp_layers, ai->mtp_nlayers);
}

static void
gpusessinit(AISession *s, int nfull, int nlinear)
{
	AI *ai = s->ai;

	if(!gpuactive() || ai->gpuropecos <= 0)
		return;
	s->gpusessid = gpusessioninit(nfull, s->maxseq > 0 ? s->maxseq : (int)ai->maxseq, nlinear, ai->mtp_nlayers > 0 || ai->dflash != nil, pleconvsize(ai), s->config.kvprec);
}

static int
gpusessrestore(AISession *s)
{
	if(s->gpusessid > 0)
		return gpusessionrestore(s->gpusessid);
	return 0;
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

static int
gpusesssnapsave(AISession *s, AISessionSnapshot *snap)
{
	return gpusnapsave(s->gpusessid, snap->gdnstate, snap->statesize, snap->gdnconv, snap->convsize,
		snap->pleconv, snap->pleconvsize, snap->idxkraw, snap->idxkrawsize, snap->mtpidxkraw, snap->mtpidxkrawsize);
}

static int
gpusesssnaprestore(AISession *s, AISessionSnapshot *snap)
{
	return gpusnaprestore(s->gpusessid, snap->gdnstate, snap->statesize, snap->gdnconv, snap->convsize,
		snap->pleconv, snap->pleconvsize, snap->idxkraw, snap->idxkrawsize, snap->mtpidxkraw, snap->mtpidxkrawsize);
}

static int
gpusesskvsave(AISession *s, uchar *kv, uchar *mtpkv, int npos, int mtpnpos)
{
	return gpusnapkvsave(s->gpusessid, kv, mtpkv, npos, mtpnpos);
}

static int
gpusesskvrestore(AISession *s, uchar *kv, uchar *mtpkv, int npos, int mtpnpos)
{
	return gpusnapkvrestore(s->gpusessid, kv, mtpkv, npos, mtpnpos);
}

static void
gpusessgdncommit(AISession *s, int slot, int rollbackaux)
{
	gpugdncommit(s->gpusessid, slot, rollbackaux);
}

static void
gpusessgdncommitslot(AISession *s, int bslot, int slot, int rollbackaux)
{
	gpugdncommitslot(s->gpusessid, bslot, slot, rollbackaux);
}

static void
gpusessmtpidxsync(AISession *s, int restore)
{
	gpumtpidxsync(s->gpusessid, restore);
}

static void
gpufinalclsrun(AISession *s, int ismtp, int ntok, int allowsplit, float *xbout, float *hcxout, float *logitsout, int argmax, int wantp1)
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
	gpufinalnormcls(ismtp, ntok, r1a, r0b, r1b, argmax, wantp1, xbout, hcxout, logitsout, pool.gpuargmaxout, &pool.gpup1out, pool.gputopkv, pool.gputopki);
	cycles(&t1);
	pool.metrics[0].cyclesgpu += (t1 - t0);
	if(logitsout != nil){
		rows = split ? ((int)pend + (int)(ai->nvocab - sstart)) : ai->wcls.rows;
		metricstep(0, ismtp ? M_GPUMTPCLS : M_GPUCLS, s, nil, &w0, rows);
		pool.logitsout = logitsout;
	}
}

typedef struct MoeHook MoeHook;
struct MoeHook {
	AISession *s;
	int layer;
	int ismtp;
	int cnt;
	int hashot;
};

static void
moerouterhook(void *arg, int phase)
{
	MoeHook *h = arg;
	AIRunState *st = &h->s->state;
	int wake;

	if(phase == 0){
		vlong w0 = nsec();
		wake = (!h->ismtp && h->layer == (int)h->s->ai->nlayers - 1);
		gpumoerecord(h->layer, st->moe_uexp, st->moe_ucnt, st->moe_nu, wake, h->cnt > 8);
		if(gpumoecacheactive()){
			if(gpumoemargin(h->layer, h->cnt, (int)h->s->ai->nexperts, (int)h->s->ai->nexperts_used,
				h->s->config.moetau, (float*)st->moe_logits.data, st->moe_idx, st->moe_w)){
				st->moe_batch_cnt = h->cnt;
				moegroupexperts(h->s);
			}
			h->hashot = gpumoepartition(h->layer, h->cnt, (int)h->s->ai->nexperts_used,
				MOE_CHUNK, st->moe_uexp, st->moe_ucnt, st->moe_uslot, st->moe_utok,
				st->moe_w, &st->moe_nu);
		}
		pool.wall.moehook += nsec() - w0;
	} else if(h->hashot > 0){
		vlong w0 = nsec();
		gpumoeenqueue(h->cnt, h->hashot, 0, 0);
		pool.wall.moehook += nsec() - w0;
	}
}

static int
gpuq8stride(vlong dim)
{
	int bstride = 0;

	actprepkind(Q8_K64, dim, &bstride);
	if(bstride == 0)
		bstride = (int)(((dim + 127) >> 7) * (vlong)sizeof(V3XAct));
	return bstride;
}

static void
gpubatchsessids(int *out)
{
	int b;

	for(b = 0; b < pool.batchn; b++)
		out[b] = pool.batchsess[b]->gpusessid;
}

static void
gpulayerstep(AISession *s, LayerWeights *lw, int layer, int fidx, int lidx, int ismtp, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	vlong dim = ai->dmodel;
	int cnt = pool.ntokens, bstride = gpuq8stride(dim), hasshared;
	uchar *xbq8 = st->xbq8;
	MoeHook mh;

	assert(cnt <= MOE_CHUNK);
	hasshared = (lw->sharedw1.gpuid > 0 && lw->sharedw3.gpuid > 0 && lw->shared_w2.gpuid > 0);
	mh.s = s;
	mh.layer = ismtp ? (int)ai->nlayers + layer : layer;
	mh.ismtp = ismtp;
	mh.cnt = cnt;
	mh.hashot = 0;

	if(tid == 0){
		uvlong t0, t1;
		vlong w0 = nsec();

		cycles(&t0);
		if(pool.batchn > 1){
			int sids[MAXBATCH];
			gpubatchsessids(sids);
			if(lw->type == LAYER_LINEAR_ATTN)
				gpugdnlayerbatch(sids, pool.batchntok, pool.batchn, layer, lidx, (float*)st->xb.data, xbq8, bstride, nil);
			else
				gpuattnlayerbatch(sids, pool.batchpos, pool.batchntok, pool.batchn, layer, fidx, (float*)st->xb.data, xbq8, bstride, nil);
		} else if(lw->type == LAYER_LINEAR_ATTN){
			gpugdnlayer(s->gpusessid, layer, lidx, cnt, pool.verify_mode, (float*)st->xb.data, xbq8, bstride, nil);
		} else {
			gpuattnlayer(s->gpusessid, layer, fidx, ismtp, pool.startpos, cnt, pool.verify_mode && !ismtp, (float*)st->xb.data, xbq8, bstride, nil);
		}
		cycles(&t1);
		pool.metrics[0].cyclesgpu += (t1 - t0);
		metricstep(0, lw->type == LAYER_LINEAR_ATTN ? M_GPUGDN : M_GPUATTN, s, lw, &w0, 0);
		if(hasshared)
			metricstep(0, M_GPUSHARED, s, lw, nil, 0);
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);

	moeroutedstep(s, lw, xbq8, bstride, (float*)st->xb2.data, tid, nactive, localsense, moerouterhook, &mh);
	if(tid == 0){
		vlong w0 = nsec(), dt;
		gpumoecommit((float*)st->xb2.data, st->shared_gate_val, hasshared, st->moe_nu > 0, mh.hashot > 0, (int)dim, cnt);
		dt = nsec() - w0;
		pool.wall.moecommit += dt;
		if(mh.hashot > 0)
			metricstep(0, M_GPUMOE, s, lw, nil, mh.hashot);
	}
}

static void
gpufinalstep(AISession *s, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	vlong dim = ai->dmodel;
	int isbatch = (pool.batchn > 1);
	int isprefill = (!pool.verify_mode && !isbatch && pool.ntokens > 1);

	if(tid == 0){
		float *logits = isbatch ? pool.batchlogits : pool.verify_mode ? pool.verify_logits : isprefill ? nil : (float*)st->logits.data;
		float *xbout = (isbatch || (ai->arch == AQWEN4 && !isprefill)) ? nil : (float*)st->xb.data;
		float *hcxout = (!isbatch && ai->arch == AQWEN4 && ai->mtp_nlayers > 0) ? (float*)st->hcx.data : nil;
		gpufinalclsrun(s, 0, pool.ntokens, !pool.verify_mode && !isbatch && pool.ntokens == 1,
			xbout, hcxout, logits, (pool.verify_mode || isbatch) ? pool.gpuargmax : 0, 0);
		if(!isbatch && !pool.verify_mode && ai->mtp_nlayers > 0 && s->mtp_h != nil){
			float *hsrc = (ai->arch == AQWEN4) ? (float*)st->hcx.data : (float*)st->xb.data;
			vlong hdim = mtphdim(ai);
			memmove(s->mtp_h, hsrc + ((vlong)(pool.ntokens - 1) * hdim), (ulong)hdim * sizeof(float));
			s->mtp_h_valid = 1;
		}
		if(isbatch && !pool.batchspec && ai->dflash != nil && gpudflashready()){
			int sids[MAXBATCH], b;
			gpubatchsessids(sids);
			gpudflashctxbatch(sids, pool.batchpos, nil, nil, pool.batchn, pool.batchn);
			for(b = 0; b < pool.batchn; b++){
				if(pool.batchsess[b]->mtp_k > 0)
					pool.batchsess[b]->dflash_ctx_pos = pool.batchpos[b] + 1;
			}
		} else if(!isbatch && !pool.verify_mode && ai->dflash != nil && s->mtp_k > 0 && gpudflashready() && s->gpusessid > 0){
			gpudflashctx(s->gpusessid, pool.startpos, pool.ntokens);
			s->dflash_ctx_pos = pool.startpos + pool.ntokens;
		}
		{
			vlong pw0 = nsec();
			gpumoepromesync(isprefill, pool.prefillinterleave);
			pool.wall.moepromo += nsec() - pw0;
		}
		if(pool.verify_mode || pool.batchspec)
			pool.wall.stepverify++;
		else if(!isprefill)
			pool.wall.stepdecode++;
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);
	if(!isprefill)
		return;
	if(tid == 0){
		int bstride = 0;
		uchar xbq8raw[128 * sizeof(V3XAct) + 64], *xbq8 = align64(xbq8raw);
		vlong w0 = nsec();
		uvlong t0, t1;

		cycles(&t0);
		actprepkind(ai->wcls.kind, ai->wcls.cols, &bstride);
		assert(bstride > 0 && bstride <= (int)(128 * sizeof(V3XAct)));
		quantizev3act(xbq8, (float*)st->xb.data + ((vlong)(pool.ntokens - 1) * dim), (int)dim);
		gpucls((float*)st->logits.data, ai->nvocab, ai->wcls.gpuid, xbq8, bstride, 1, 0, ai->nvocab, 0, 0);
		cycles(&t1);
		pool.metrics[0].cyclescls += (t1 - t0);
		pool.wall.cls += nsec() - w0;
		pool.wall.bytes_cls += tensorbytes(ai->wcls.kind, ai->wcls.rows, ai->wcls.cols);
		pool.logitsout = (float*)st->logits.data;
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].synccls);
}

static void
gpucoldworker(AISession *s, LayerWeights *layers, int bstride, int tid, int nactive, int *localsense)
{
	AIRunState *st = &s->state;
	int layer;

	for(;;){
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);
		layer = pool.gpucpulayer;
		if(layer == -1)
			break;
		if(layer == -2){
			moeroutercpuparse(tid, nactive, localsense);
			continue;
		}
		moecoldstep(s, &layers[layer], st->xbq8, bstride, (float*)st->xb2.data, tid, nactive, localsense);
	}
}

static void
gpufastmoelayer(AISession *s, LayerWeights *lw, int layer, int cachelayer, int fidx, int lidx,
	int ismtp, int bstride, int nactive, int *localsense, int pfslot)
{
	AIRunState *st = &s->state;
	vlong dim = s->ai->dmodel, w0;
	int cnt = pool.ntokens;
	int hasshared = (lw->sharedw1.gpuid > 0 && lw->sharedw3.gpuid > 0 && lw->shared_w2.gpuid > 0);
	MoeHook mh;
	uvlong t0, t1;

	mh.s = s;
	mh.layer = cachelayer;
	mh.ismtp = ismtp;
	mh.cnt = cnt;
	mh.hashot = 0;

	int dummy, needxb = (actprepkind(lw->ew1[0].kind, dim, &dummy) != ACT_V3Q8);
	int prefq8 = (!needxb && cnt <= 32);
	int gpuroute = (pfslot >= 0 && pool.batchn <= 1 && cnt >= 32 && (int)s->ai->nexperts <= 256 && (int)s->ai->nexperts_used <= 16);

	w0 = nsec();
	cycles(&t0);
	if(gpuroute)
		gpumoepfskiprouter(1);
	if(pool.batchn > 1){
		int sids[MAXBATCH];
		gpubatchsessids(sids);
		if(lw->type == LAYER_LINEAR_ATTN)
			gpugdnlayerbatch(sids, pool.batchntok, pool.batchn, layer, lidx, nil, prefq8 ? st->xbq8 : nil, prefq8 ? bstride : 0, (float*)st->moe_logits.data);
		else
			gpuattnlayerbatch(sids, pool.batchpos, pool.batchntok, pool.batchn, layer, fidx, nil, prefq8 ? st->xbq8 : nil, prefq8 ? bstride : 0, (float*)st->moe_logits.data);
	} else if(lw->type == LAYER_LINEAR_ATTN){
		gpugdnlayer(s->gpusessid, layer, lidx, cnt, pool.verify_mode, nil, prefq8 ? st->xbq8 : nil, prefq8 ? bstride : 0, gpuroute ? nil : (float*)st->moe_logits.data);
	} else {
		gpuattnlayer(s->gpusessid, layer, fidx, ismtp, pool.startpos, cnt, pool.verify_mode && !ismtp, nil, prefq8 ? st->xbq8 : nil, prefq8 ? bstride : 0, gpuroute ? nil : (float*)st->moe_logits.data);
	}
	cycles(&t1);
	pool.metrics[0].cyclesgpu += (t1 - t0);
	metricstep(0, lw->type == LAYER_LINEAR_ATTN ? M_GPUGDN : M_GPUATTN, s, lw, &w0, 0);
	if(hasshared)
		metricstep(0, M_GPUSHARED, s, lw, nil, 0);

	if(gpuroute){
		int normtopk = (s->ai->norm_topk_prob || s->ai->linear_nvheads > 0);
		if(gpumoepflayergpu(pfslot, cachelayer, cnt, (int)s->ai->nexperts_used, normtopk, hasshared) == 0){
			metricstep(0, M_GPUMOE, s, lw, nil, (int)s->ai->nexperts);
			return;
		}
		gpumoepfskiprouter(0);
	}

	w0 = nsec();
	if(cnt >= 32 && nactive > 1){
		st->moe_batch_cnt = cnt;
		pool.gpucpulayer = -2;
		barriersync(0, nactive, localsense, nil, &pool.metrics[0].syncgpu);
		moeroutercpuparse(0, nactive, localsense);
	} else {
		moeroutercpudecode(s, cnt);
	}
	pool.wall.router += nsec() - w0;
	if(pfslot >= 0){
		if(gpumoepflayer(pfslot, cachelayer, cnt, (int)s->ai->nexperts_used, MOE_CHUNK,
			st->moe_uexp, st->moe_ucnt, st->moe_uslot, st->moe_utok, st->moe_w, st->moe_nu,
			hasshared) == 0){
			metricstep(0, M_GPUMOE, s, lw, nil, st->moe_nu);
			return;
		}
	}
	moerouterhook(&mh, 0);
	if(st->moe_nu > 0){
		if(!prefq8){
			vlong rw0 = nsec();
			gpureadffnin(needxb ? (float*)st->xb.data : nil, st->xbq8, bstride, cnt);
			pool.wall.moehook += nsec() - rw0;
		}
		moerouterhook(&mh, 1);
		pool.gpucpulayer = layer;
		pool.moecoldnext = 0;
		if(st->moe_nu > 0 && st->moe_nu <= (int)nelem(pool.moecoldord)){
			int cnts[17], off[17], i, k, acc = 0;
			memset(cnts, 0, sizeof(cnts));
			for(i = 0; i < st->moe_nu; i++){
				k = st->moe_ucnt[i];
				if(k > 16) k = 16;
				cnts[k]++;
			}
			for(k = 16; k >= 1; k--){
				off[k] = acc;
				acc += cnts[k];
			}
			for(i = 0; i < st->moe_nu; i++){
				k = st->moe_ucnt[i];
				if(k > 16) k = 16;
				pool.moecoldord[off[k]++] = i;
			}
		}
		barriersync(0, nactive, localsense, nil, &pool.metrics[0].syncgpu);
		moecoldstep(s, lw, st->xbq8, bstride, (float*)st->xb2.data, 0, nactive, localsense);
		w0 = nsec();
		gpumoecommit((float*)st->xb2.data, nil, hasshared, 1, mh.hashot > 0, (int)dim, cnt);
		pool.wall.moecommit += nsec() - w0;
	} else if(mh.hashot > 0){
		w0 = nsec();
		gpumoeenqueue(cnt, mh.hashot, 1, hasshared);
		pool.wall.moehook += nsec() - w0;
	} else {
		w0 = nsec();
		gpumoecommit((float*)st->xb2.data, nil, hasshared, 0, 0, (int)dim, cnt);
		pool.wall.moecommit += nsec() - w0;
	}
	if(mh.hashot > 0)
		metricstep(0, M_GPUMOE, s, lw, nil, mh.hashot);
}

/* tid 0 publishes a restore failure here; every thread reads it after the
 * rendezvous barrier below */
static int gpurestorefail;

static int
gputransformerforward(AISession *s, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	int layer;

	if(!gpuspineready(s))
		return 0;
	if(tid == 0){
		int fail = 0, b;
		gpuerrclear();
		if(pool.batchn > 1){
			for(b = 0; b < pool.batchn; b++){
				if(gpusessionrestore(pool.batchsess[b]->gpusessid) < 0){
					fail = 1;
					break;
				}
			}
		} else {
			fail = (gpusessionrestore(s->gpusessid) < 0);
		}
		__atomic_store_n(&gpurestorefail, fail, __ATOMIC_RELEASE);
		if(!fail)
			gpuxupload((float*)st->x.data, (int)ai->dmodel, pool.ntokens, 1);
	}
	/* Negative knowledge: a bare `return 0` on tid 0 used to strand the
	 * workers in the first layer barriersync forever. The uniform rendezvous
	 * lets every thread observe the failure and leave the pool together; the
	 * caller's gpusessid>0/kcache.data==nil contract turns that into the
	 * usual clean turn abort. */
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);
	if(__atomic_load_n(&gpurestorefail, __ATOMIC_ACQUIRE))
		return 0;
	if(gpumoecacheactive() && ai->nlayers > 0 && ai->layers[0].gate.gpuid > 0 && pool.ntokens <= MOE_CHUNK){
		int bstride = gpuq8stride(ai->dmodel);
		int doasyncple = (ai->arch == AQWEN4 && ai->plefd >= 0 && ai->plelayer > 0 && nactive > 1);

		if(tid != 0){
			if(doasyncple){
				if(pool.batchn > 1)
					plelookupwork(pool.batchsess, pool.tokens, pool.batchntok, pool.batchn, tid - 1, nactive - 1);
				else {
					AISession *sessv[1];
					int ntoksv[1];

					sessv[0] = s;
					ntoksv[0] = pool.ntokens;
					plelookupwork(sessv, pool.tokens, ntoksv, 1, tid - 1, nactive - 1);
				}
				__atomic_add_fetch(&pool.pledone, 1, __ATOMIC_RELEASE);
			}
			gpucoldworker(s, ai->layers, bstride, tid, nactive, localsense);
		} else {
			int pfstream;
			if(pool.ntokens >= 2048 && pool.batchn <= 1)
				gpusessionensure(s->gpusessid, pool.startpos + pool.ntokens);
			pfstream = (pool.ntokens >= 2048 && pool.batchn <= 1 && gpumoepfbegin() == 0);
			if(pfstream)
				gpumoepfdma(0, 0);
			for(layer = 0; layer < (int)ai->nlayers; layer++){
				int pfslot = pfstream ? (layer & 1) : -1;
				/* C1: a latched GPU error must stop us issuing more work. Breaking
				 * at this layer boundary lets the gpucpulayer=-1 epilogue below
				 * release the cold workers uniformly; the barrier senses stay
				 * matched, instead of one fault amplifying into a per-layer
				 * timeout storm across every batched session. */
				if(gpuhaserr())
					break;
				if(pfstream && layer + 1 < (int)ai->nlayers)
					gpumoepfdma((layer + 1) & 1, layer + 1);
				if(ai->arch == AQWEN4 && ai->layerple[layer] && ai->plefd >= 0){
					vlong pw0 = nsec();
					if(doasyncple && layer == ai->plelayer){
						while(__atomic_load_n(&pool.pledone, __ATOMIC_ACQUIRE) < nactive - 1)
							;
						if(pool.batchn > 1)
							plehistupdatebatch(pool.batchsess, pool.tokens, pool.batchntok, pool.batchn);
						else
							plehistupdate(s, pool.tokens, pool.ntokens, pool.verify_mode);
					} else if(pool.batchn > 1){
						plelookupwork(pool.batchsess, pool.tokens, pool.batchntok, pool.batchn, 0, 1);
						plehistupdatebatch(pool.batchsess, pool.tokens, pool.batchntok, pool.batchn);
					} else {
						plelookup(s, pool.tokens, pool.ntokens, pool.verify_mode, 0, 1, localsense);
					}
					if(pool.batchn > 1){
						int sids[MAXBATCH];
						gpubatchsessids(sids);
						gpuplelayerbatch(sids, pool.batchntok, pool.batchn, layer, (float*)st->pleemb.data);
					} else {
						gpuplelayer(s->gpusessid, layer, (float*)st->pleemb.data, pool.ntokens, pool.verify_mode);
					}
					pool.wall.ple += nsec() - pw0;
				}
				gpufastmoelayer(s, &ai->layers[layer], layer, layer, st->full_idx[layer], st->gdn_idx[layer], 0, bstride, nactive, localsense, pfslot);
			}
			if(pfstream)
				gpumoepfend();
			pool.gpucpulayer = -1;
			barriersync(0, nactive, localsense, nil, &pool.metrics[0].syncgpu);
		}
	} else {
		for(layer = 0; layer < (int)ai->nlayers; layer++){
			if(ai->arch == AQWEN4 && ai->layerple[layer] && ai->plefd >= 0){
				if(pool.batchn > 1){
					plelookupwork(pool.batchsess, pool.tokens, pool.batchntok, pool.batchn, tid, nactive);
					barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
					if(tid == 0){
						int sids[MAXBATCH];
						gpubatchsessids(sids);
						plehistupdatebatch(pool.batchsess, pool.tokens, pool.batchntok, pool.batchn);
						gpuplelayerbatch(sids, pool.batchntok, pool.batchn, layer, (float*)st->pleemb.data);
					}
				} else {
					plelookup(s, pool.tokens, pool.ntokens, pool.verify_mode, tid, nactive, localsense);
					if(tid == 0)
						gpuplelayer(s->gpusessid, layer, (float*)st->pleemb.data, pool.ntokens, pool.verify_mode);
				}
			}
			gpulayerstep(s, &ai->layers[layer], layer, st->full_idx[layer], st->gdn_idx[layer], 0, tid, nactive, localsense);
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);
	}
	/* Skip gpufinalstep when a layer already latched gpu_err: every thread has
	 * passed the loop-exit barrier above, so the check is uniform and avoids
	 * issuing final CLS/DFlash2/promote work on a faulted GPU. */
	if(gpuhaserr())
		return 0;
	gpufinalstep(s, tid, nactive, localsense);
	if(gpuhaserr())
		return 0;
	return 1;
}

static int
gputransformermtpfc(AISession *s, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	vlong dim = ai->dmodel, w0 = 0;
	int t;

	/* Same guard gputransformermtp applies up front: without a ready mtp
	 * stack the gpu fc consumes stale hcnormed/x buffers. Returning 0 drops
	 * the whole step to the cpu path in mtpstep. */
	if(!gpumtpready(s))
		return 0;

	if(ai->arch == AQWEN4){
		if(ai->mtpfcembed.gpuid <= 0 || ai->mtpfchidden.gpuid <= 0)
			return 0;
		if(tid == 0){
			uvlong t0, t1;

			w0 = nsec();
			cycles(&t0);
			gpumtpfcq4(ai->mtpfcembed.gpuid, ai->mtpfchidden.gpuid, (float*)st->xb.data, (float*)st->hcnormed.data, pool.ntokens);
			cycles(&t1);
			pool.metrics[0].cyclesgpu += (t1 - t0);
		}
		metricstep(tid, M_GPUMTPFC, s, nil, &w0, 0);
		return 1;
	}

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
	if(tid == 0){
		if(ai->arch != AQWEN4)
			gpuxupload((float*)st->x.data, (int)ai->dmodel, pool.ntokens, 1);
	}
	if(gpumoecacheactive() && ai->mtp_nlayers > 0 && ai->mtp_layers[0].gate.gpuid > 0 && pool.ntokens <= MOE_CHUNK){
		int bstride = gpuq8stride(ai->dmodel);

		if(tid != 0){
			gpucoldworker(s, ai->mtp_layers, bstride, tid, nactive, localsense);
		} else {
			for(l = 0; l < (int)ai->mtp_nlayers; l++)
				gpufastmoelayer(s, &ai->mtp_layers[l], l, (int)ai->nlayers + l, l, -1, 1, bstride, nactive, localsense, -1);
			if(!pool.mtp_prefill){
				float *xbout = (ai->arch == AQWEN4) ? nil : pool.mtp_h_out;
				float *hcxout = (ai->arch == AQWEN4) ? pool.mtp_h_out : nil;
				gpufinalclsrun(s, 1, 1, 1, xbout, hcxout, (float*)st->logits.data, pool.gpuargmax, pool.gpuwantp1);
				pool.wall.stepmtp++;
			}
			pool.gpucpulayer = -1;
			barriersync(0, nactive, localsense, nil, &pool.metrics[0].syncgpu);
		}
		return 1;
	}
	for(l = 0; l < (int)ai->mtp_nlayers; l++)
		gpulayerstep(s, &ai->mtp_layers[l], l, l, -1, 1, tid, nactive, localsense);
	if(!pool.mtp_prefill){
		if(tid == 0){
			float *xbout = (ai->arch == AQWEN4) ? nil : pool.mtp_h_out;
			float *hcxout = (ai->arch == AQWEN4) ? pool.mtp_h_out : nil;
			gpufinalclsrun(s, 1, 1, 1, xbout, hcxout, (float*)st->logits.data, pool.gpuargmax, pool.gpuwantp1);
			pool.wall.stepmtp++;
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);
	}
	return 1;
}

static int
gpudflashsessready(AISession *s)
{
	return s != nil && s->gpusessid > 0 && s->ai->dflash != nil && gpudflashready() && gpuspineready(s);
}

static void
gpudflashsessctx(AISession *s, int startpos, int ntok)
{
	if(!gpudflashsessready(s) || ntok <= 0)
		return;
	gpudflashctx(s->gpusessid, startpos, ntok);
	s->dflash_ctx_pos = startpos + ntok;
}

static void
gpudflashsessctxbatch(AISession **sess, int *startpos, int *ntoks, int *tokoffs, int nbatch, int tot)
{
	int sids[MAXBATCH], b;

	if(nbatch <= 0 || tot <= 0 || !gpudflashready())
		return;
	for(b = 0; b < nbatch; b++)
		sids[b] = (sess[b] != nil && gpudflashsessready(sess[b])) ? sess[b]->gpusessid : 0;
	gpudflashctxbatch(sids, startpos, ntoks, tokoffs, nbatch, tot);
	for(b = 0; b < nbatch; b++){
		if(sids[b] > 0 && ntoks[b] > 0)
			sess[b]->dflash_ctx_pos = startpos[b] + ntoks[b];
	}
}

static void
gpudflashsessdraft(AISession *s, float *xembed, int ctxpos, int blk, float *predhout, float *topkv, int *topki)
{
	if(!gpudflashsessready(s))
		return;
	gpudflashdraft(s->gpusessid, xembed, ctxpos, blk, predhout, topkv, topki);
}

static void
gpudflashsessdraftbatch(AISession **sess, float *xembed, int *ctxpos, int *blks, int nbatch, float *predhout, float *topkv, int *topki)
{
	int sids[MAXSPECBATCH], b;

	if(nbatch <= 0 || nbatch > MAXSPECBATCH || !gpudflashready())
		return;
	for(b = 0; b < nbatch; b++){
		if(!gpudflashsessready(sess[b]))
			return;
		sids[b] = sess[b]->gpusessid;
	}
	gpudflashdraftbatch(sids, xembed, ctxpos, blks, nbatch, predhout, topkv, topki);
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
	gpu.moecachestats = gpumoecachestats;
	gpu.moehwns = gpumoehwns;
	gpu.profreset = gpuprofreset;
	gpu.profformat = gpuprofformat;
	gpu.loadaux = gpuloadaux;
	gpu.sessinit = gpusessinit;
	gpu.sessrestore = gpusessrestore;
	gpu.sessreset = gpusessreset;
	gpu.sessfree = gpusessfree;
	gpu.snapsave = gpusesssnapsave;
	gpu.snaprestore = gpusesssnaprestore;
	gpu.snapkvsave = gpusesskvsave;
	gpu.snapkvrestore = gpusesskvrestore;
	gpu.gdncommit = gpusessgdncommit;
	gpu.gdncommitslot = gpusessgdncommitslot;
	gpu.mtpidxsync = gpusessmtpidxsync;
	gpu.spineready = gpuspineready;
	gpu.mtpready = gpumtpready;
	gpu.forward = gputransformerforward;
	gpu.mtpfc = gputransformermtpfc;
	gpu.mtp = gputransformermtp;
	gpu.dflashready = gpudflashsessready;
	gpu.dflashctx = gpudflashsessctx;
	gpu.dflashctxbatch = gpudflashsessctxbatch;
	gpu.dflashdraft = gpudflashsessdraft;
	gpu.dflashdraftbatch = gpudflashsessdraftbatch;
}
