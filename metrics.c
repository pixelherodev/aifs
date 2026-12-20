#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"
#ifdef USE_GPU
#include "gpu.h"
#endif

vlong
tbytes(Tensor *t)
{
	if(t == nil || (t->data == nil && t->gpuid <= 0))
		return 0;
	return tensorbytes(t->kind, t->rows, t->cols);
}

vlong
wallstart(int tid)
{
	return (tid == 0) ? nsec() : 0;
}

void
cycleadd(uvlong *metric, uvlong t)
{
	uvlong t1;

	cycles(&t1);
	*metric += t1 - t;
}

static vlong
hcbytes(HyperConn *hc)
{
	return tbytes(&hc->hcnorm) + tbytes(&hc->wdown) + tbytes(&hc->wup) + tbytes(&hc->winject);
}

void
metricnorm(int tid, Tensor *w, int ntokens, vlong *w0)
{
	vlong w1;

	if(tid != 0)
		return;
	w1 = nsec();
	pool.wall.norm += w1 - *w0;
	pool.wall.bytes_norm += (vlong)ntokens * tbytes(w);
	*w0 = w1;
}

/* Per-turn metric baselines (M1): pool.wall/pool.metrics are monotonic for
 * the life of the process: the old zeroing resets are gone, so a formatter
 * that read them raw would report every turn as the sum of all turns. Each
 * turn holds a baseline slot; formatters emit current-minus-baseline.
 * Slots are taken/dropped by the scheduler thread only (turn lifecycle), so
 * no locking. A missing/invalid slot falls back to raw counters, which is
 * the legacy readout shape. */
enum { MAXBASELINE = MAXBATCH };

typedef struct MetricBaseline MetricBaseline;
struct MetricBaseline {
	WallMetric wall;
	ThreadMetric metrics[MAXTHREADS];
	double pfstats[11];
};

static int baselineused[MAXBASELINE];
static MetricBaseline baselineb[MAXBASELINE];
static WallMetric dwall;
static ThreadMetric dmetrics[MAXTHREADS];
static double dpfstats[11];

int
metricsbaselineacquire(void)
{
	int i;

	for(i = 0; i < MAXBASELINE; i++)
		if(!baselineused[i]){
			baselineused[i] = 1;
			return i;
		}
	return -1;
}

void
metricsbaselinetake(int slot)
{
	if(slot < 0 || slot >= MAXBASELINE || !baselineused[slot])
		return;
	baselineb[slot].wall = pool.wall;
	memcpy(baselineb[slot].metrics, pool.metrics, sizeof(baselineb[slot].metrics));
#ifdef USE_GPU
	gpuchonkpfstats(&baselineb[slot].pfstats[0], &baselineb[slot].pfstats[1],
		&baselineb[slot].pfstats[2], &baselineb[slot].pfstats[3],
		&baselineb[slot].pfstats[4], &baselineb[slot].pfstats[5],
		&baselineb[slot].pfstats[6], &baselineb[slot].pfstats[7],
		&baselineb[slot].pfstats[8], &baselineb[slot].pfstats[9],
		&baselineb[slot].pfstats[10]);
#else
	memset(baselineb[slot].pfstats, 0, sizeof(baselineb[slot].pfstats));
#endif
}

void
metricsbaselinedrop(int slot)
{
	if(slot >= 0 && slot < MAXBASELINE)
		baselineused[slot] = 0;
}

/* WallMetric is all-vlong; ThreadMetric is 34 uvlong fields plus a trailing
 * uchar pad[48] that nothing ever writes (cache-line spacing, dat.h), so a
 * wordwise subtract over the whole struct is exact; the pad words subtract
 * as zero. The build runs -fno-strict-aliasing and metrics.c already puns
 * pointers this way (metricfield). The >= clamp is belt-and-suspenders:
 * counters only ever grow and a baseline is a past snapshot, so it cannot
 * fire in practice. */
static void
metricsdeltas(int slot)
{
	vlong *cw, *bw, *dw;
	uvlong *cm, *bm, *dm;
	int i, f, nw, nm;

	cw = (vlong*)&pool.wall;
	dw = (vlong*)&dwall;
	nw = sizeof(WallMetric) / sizeof(vlong);
	bw = nil;
	if(slot >= 0 && slot < MAXBASELINE && baselineused[slot])
		bw = (vlong*)&baselineb[slot].wall;
	for(f = 0; f < nw; f++)
		dw[f] = (bw != nil && cw[f] < bw[f]) ? 0 : (bw != nil ? cw[f] - bw[f] : cw[f]);

	for(i = 0; i < MAXTHREADS; i++){
		cm = (uvlong*)&pool.metrics[i];
		dm = (uvlong*)&dmetrics[i];
		nm = sizeof(ThreadMetric) / sizeof(uvlong);
		bm = nil;
		if(bw != nil)
			bm = (uvlong*)&baselineb[slot].metrics[i];
		for(f = 0; f < nm; f++)
			dm[f] = (bm != nil && cm[f] < bm[f]) ? 0 : (bm != nil ? cm[f] - bm[f] : cm[f]);
	}
}


static vlong
ropenormbytes(AI *ai, LayerWeights *lw)
{
	return (vlong)ai->ropedim * sizeof(float) +
		tbytes(&lw->q_norm) + tbytes(&lw->k_norm) +
		tbytes(&lw->bq) + tbytes(&lw->bk) + tbytes(&lw->bv);
}

void
metricstep(int tid, int phase, AISession *s, LayerWeights *lw, vlong *w0, int aux)
{
	AI *ai;
	vlong w1, dt = 0;
	int cnt, nch, nch8, nch32, t;

	if(tid != 0)
		return;
	if(w0 != nil){
		w1 = nsec();
		dt = w1 - *w0;
		*w0 = w1;
	}
	ai = s->ai;
	cnt = pool.ntokens;
	nch = (cnt + GEMM_CHUNK - 1) / GEMM_CHUNK;
	nch8 = (cnt + 7) / 8;
	/* the q8 gemm switches to 32-token slices at ntok >= 16 */
	nch32 = (cnt >= 16) ? ((cnt + 31) / 32) : nch8;

	switch(phase){
	case M_EMBED:
		pool.wall.embed += dt;
		pool.wall.bytes_embed += (vlong)aux * tensorbytes(ai->tokenembeddingtable.kind, 1, ai->dmodel);
		break;
	case M_QKV:
		pool.wall.qkv += dt;
		pool.wall.bytes_qkv += (vlong)nch * (tbytes(&lw->wq) + tbytes(&lw->wk) + tbytes(&lw->wv));
		break;
	case M_ROPENORM:
		pool.wall.ropenorm += dt;
		pool.wall.bytes_ropenorm += (vlong)cnt * ropenormbytes(ai, lw);
		break;
	case M_ATTNCORE:
		pool.wall.attn += dt;
		break;
	case M_WO:
		pool.wall.wo += dt;
		pool.wall.bytes_wo += (vlong)nch * tbytes(&lw->wo);
		break;
	case M_GDNPROJ:
		pool.wall.gdn_proj += dt;
		pool.wall.bytes_gdn_proj += (vlong)nch * (tbytes(&lw->in_proj_qkv) + tbytes(&lw->in_proj_z) + tbytes(&lw->in_proj_b) + tbytes(&lw->in_proj_a));
		break;
	case M_GDNCONV: {
		vlong cstate = (vlong)ai->linear_conv_dim * (ai->linear_kernel - 1) * sizeof(float);
		pool.wall.gdn_conv += dt;
		pool.wall.bytes_gdn_conv += (vlong)cnt * tbytes(&lw->conv1d_w);
		pool.wall.bytes_gdn_conv_state += (vlong)cnt * 2 * cstate;
		if(pool.verify_mode && cnt > 1 && s->gdn_conv_bak != nil)
			pool.wall.bytes_gdn_conv_state += (vlong)(cnt - 1) * cstate;
		break;
	}
	case M_GDNREC: {
		vlong sbytes = (vlong)ai->linear_nvheads * ai->linear_d_v * ai->linear_d_v * sizeof(float);
		pool.wall.gdn_rec += dt;
		pool.wall.bytes_gdn_rec += (vlong)cnt * (tbytes(&lw->dt_bias) + tbytes(&lw->A_log) + tbytes(&lw->lin_norm));
		pool.wall.bytes_gdn_rec_state += (vlong)cnt * 2 * sbytes;
		if(pool.verify_mode && cnt > 1 && s->gdn_state_bak != nil)
			pool.wall.bytes_gdn_rec_state += (vlong)(cnt - 1) * sbytes;
		break;
	}
	case M_GDNOUT:
		pool.wall.gdn_out += dt;
		pool.wall.bytes_gdn_out += (vlong)nch * tbytes(&lw->out_proj);
		break;
	case M_ROUTER:
		pool.wall.router += dt;
		pool.wall.bytes_router += tbytes(&lw->gate);
		if(aux)
			pool.wall.bytes_router += (vlong)s->state.moe_batch_cnt * tbytes(&lw->shared_gate);
		break;
	case M_MOEW13:
		pool.wall.w13 += dt;
		pool.wall.bytes_w13 += (vlong)s->state.moe_nu * (tbytes(&lw->ew1[0]) + tbytes(&lw->ew3[0]));
		if(aux){
			pool.wall.bytes_w13 += tbytes(&lw->sharedw1) + tbytes(&lw->sharedw3);
			pool.wall.bytes_w13 += (vlong)s->state.moe_batch_cnt * tbytes(&lw->shared_gate);
		}
		break;
	case M_MOEW2:
		pool.wall.w2 += dt;
		pool.wall.bytes_w2 += (vlong)s->state.moe_nu * tbytes(&lw->ew2[0]);
		if(aux)
			pool.wall.bytes_w2 += tbytes(&lw->shared_w2);
		break;
	case M_W13:
		pool.wall.w13 += dt;
		pool.wall.bytes_w13 += (vlong)cnt * (tbytes(&lw->w1) + tbytes(&lw->w3));
		break;
	case M_W2:
		pool.wall.w2 += dt;
		pool.wall.bytes_w2 += (vlong)cnt * tbytes(&lw->w2);
		break;
	case M_CLS: {
		int rows = ai->wcls.rows, cnch = (aux + GEMM_CHUNK - 1) / GEMM_CHUNK;
		u32int pend, sstart;
		if(aux == 1 && draftvocabrange(ai, pool.draftvocab, 0, &pend, &sstart))
			rows = (int)pend + (int)(ai->nvocab - sstart);
		pool.wall.cls += dt;
		pool.wall.bytes_cls += (vlong)cnch * tensorbytes(ai->wcls.kind, rows, ai->wcls.cols);
		break;
	}
	case M_MTPFC:
		pool.wall.mtp_fc += dt;
		if(ai->arch == AQWEN4)
			pool.wall.bytes_mtp_fc += (vlong)cnt * (tbytes(&ai->mtpfcembed) + (vlong)ai->hccount * tbytes(&ai->mtpfchidden));
		else
			pool.wall.bytes_mtp_fc += (vlong)cnt * tbytes(&ai->mtp_fc);
		break;
	case M_GPUGDN: {
		vlong auxb = tbytes(&lw->rmsattweight) + tbytes(&lw->rmsffnweight) +
			hcbytes(&lw->attnhc) + hcbytes(&lw->mlphc) +
			tbytes(&lw->in_proj_a) + tbytes(&lw->in_proj_b) + tbytes(&lw->conv1d_w) +
			tbytes(&lw->dt_bias) + tbytes(&lw->A_log) + tbytes(&lw->lin_norm);
		vlong cstate = (vlong)(ai->linear_kernel - 1) * ai->linear_conv_dim * sizeof(float);
		vlong sbytes = (vlong)ai->linear_nvheads * ai->linear_d_v * ai->linear_d_v * sizeof(float);
		pool.wall.gpugdn += dt;
		pool.wall.bytesgpugdn += (vlong)nch32 * (tbytes(&lw->in_proj_qkv) + tbytes(&lw->in_proj_z) + tbytes(&lw->out_proj)) + (vlong)cnt * auxb;
		pool.wall.bytesgpugdnstate += (vlong)cnt * 2 * (cstate + sbytes);
		if(pool.verify_mode)
			pool.wall.bytesgpugdnstate += 2 * (cstate + sbytes);
		break;
	}
	case M_GPUATTN: {
		vlong auxb = tbytes(&lw->rmsattweight) + tbytes(&lw->rmsffnweight) +
			hcbytes(&lw->attnhc) + hcbytes(&lw->mlphc) + ropenormbytes(ai, lw);
		vlong kvb = 0;
		pool.wall.gpuattn += dt;
		pool.wall.bytesgpuattn += (vlong)nch32 * (tbytes(&lw->wq) + tbytes(&lw->wk) + tbytes(&lw->wv) + tbytes(&lw->wo)) + (vlong)cnt * auxb;
		for(t = 0; t < cnt; t++)
			kvb += (vlong)ai->nkvheads * (pool.startpos + t + 1) * (ai->krowb + ai->vrowb);
		pool.wall.bytesgpukv += kvb;
		break;
	}
	case M_GPUSHARED:
		pool.wall.bytesgpushared += (vlong)nch8 * (tbytes(&lw->sharedw1) + tbytes(&lw->sharedw3) + tbytes(&lw->shared_w2));
		break;
	case M_GPUCLS:
	case M_GPUMTPCLS: {
		Tensor *nw = (phase == M_GPUMTPCLS) ? &ai->mtp_norm : &ai->rmsfinalweight;
		vlong hb = (phase == M_GPUMTPCLS) ? hcbytes(&ai->mtphcmix) : hcbytes(&ai->hcmix);
		pool.wall.gpucls += dt;
		pool.wall.bytesgpucls += (vlong)nch8 * tensorbytes(ai->wcls.kind, aux, ai->wcls.cols) + (vlong)cnt * (tbytes(nw) + hb);
		break;
	}
	case M_GPUMTPFC:
		pool.wall.gpumtpfc += dt;
		if(ai->arch == AQWEN4)
			pool.wall.bytesgpumtpfc += (vlong)((cnt + 3) / 4) * tbytes(&ai->mtpfcembed) +
				(vlong)((cnt * (int)ai->hccount + 3) / 4) * tbytes(&ai->mtpfchidden);
		else
			pool.wall.bytesgpumtpfc += (vlong)((cnt + 3) / 4) * tbytes(&ai->mtp_fc);
		break;
	case M_GPUMOE:
		pool.wall.gpuhotmoe += dt;
		pool.wall.bytesgpuhotmoe += (vlong)aux * (tbytes(&lw->ew1[0]) + tbytes(&lw->ew3[0]) + tbytes(&lw->ew2[0]));
		break;
	}
}

/* GPU-side prof/moehwns resets only. The pool.memsets that used to live
 * here are gone: pool counters are monotonic now and per-turn windows come
 * from baseline slots (metricsdeltas). Zeroing them would break a live
 * turn's baseline (current < baseline). */
static void
metricsresetmode(int fullprof)
{
	if(gpu.moehwns != nil)
		gpu.moehwns(1);
	if(gpu.profreset != nil)
		gpu.profreset(fullprof);
}

void
metricsreset(void)
{
	metricsresetmode(0);
}

void
metricsresetprefill(void)
{
	metricsresetmode(1);
}

void
metricsresetmtp(AISession *session)
{
	if(session == nil)
		return;
	session->mtp_drafted = 0;
	session->mtp_accepted = 0;
	memset(session->mtp_drafted_pos, 0, sizeof(session->mtp_drafted_pos));
	memset(session->mtp_accepted_pos, 0, sizeof(session->mtp_accepted_pos));
}

#define MOFF(f) ((ulong)((uintptr)&((ThreadMetric*)0)->f))

static struct {
	char *name;
	ulong off;
} bartab[12] = {
	{ "Sync Post-NormReduct", MOFF(syncnormred) },
	{ "Sync Post-RMSNorm   ", MOFF(syncnorm) },
	{ "Sync Post-QKV Proj  ", MOFF(syncproj) },
	{ "Sync Post-RoPE/Norm ", MOFF(syncropenorm) },
	{ "Sync Post-AttnCore  ", MOFF(syncattncore) },
	{ "Sync Post-MoE Router", MOFF(syncrouter) },
	{ "Sync Post-SwiGLU    ", MOFF(syncswiglu) },
	{ "Sync Post-FFN       ", MOFF(syncffn) },
	{ "Sync Post-Wcls Logit", MOFF(synccls) },
	{ "Sync Post-GDN Proj  ", MOFF(syncgdnproj) },
	{ "Sync Post-GDN Conv  ", MOFF(syncgdnconv) },
	{ "Sync Post-GDN Rec   ", MOFF(syncgdnrec) },
};

static uvlong
metricfield(ThreadMetric *m, ulong off)
{
	return *(uvlong*)((uchar*)m + off);
}

static uvlong
threadmatmulcycles(ThreadMetric *m)
{
	return m->cyclesq + m->cyclesk + m->cyclesv + m->cycleswo + m->cyclesrouter +
		m->cyclesswiglu + m->cyclesw2 + m->cyclescls + m->cyclesgdnproj + m->cyclesgdnout;
}

static uvlong
threadsynccycles(ThreadMetric *m)
{
	uvlong sum = 0;
	int b;

	for(b = 0; b < nelem(bartab); b++)
		sum += metricfield(m, bartab[b].off);
	return sum;
}

static double
phasebw(vlong bytes, double ms)
{
	return (ms > 0.0) ? (((double)bytes / 1e9) / (ms / 1000.0)) : 0.0;
}

typedef struct PhaseRow PhaseRow;
struct PhaseRow {
	char *name;
	double ms;
	vlong bytes;
	int show;
	int showbw;
};

static char*
fmtphaserow(char *p, char *e, char *name, double ms, vlong ngen, double genms, double bw, int showbw)
{
	double pct = (genms > 0.0) ? (100.0 * ms / genms) : 0.0;
	double mspt = (ngen > 0) ? (ms / (double)ngen) : 0.0;

	if(showbw)
		return seprint(p, e, "%-22s : %10.2f  %9.3f   %8.2f%%   %9.2f\n",
			name, ms, mspt, pct, bw);
	return seprint(p, e, "%-22s : %10.2f  %9.3f   %8.2f%%        -\n",
		name, ms, mspt, pct);
}

static char*
fmtphaserows(char *p, char *e, PhaseRow *rows, int n, vlong ngen, double genms)
{
	int i;

	for(i = 0; i < n; i++)
		if(rows[i].show)
			p = fmtphaserow(p, e, rows[i].name, rows[i].ms, ngen, genms,
				rows[i].showbw ? phasebw(rows[i].bytes, rows[i].ms) : 0.0, rows[i].showbw);
	return p;
}

static void
metricsweightbytes(AI *model, vlong ngen, vlong *matmulout, vlong *otherout, vlong *routerout)
{
	vlong mmest = 0, otherest = 0, routerbytes = 0, matmulweightbytes, otherweightbytes, l;
	LayerWeights *lw;

	for(l = 0; l < model->nlayers; l++){
		lw = &model->layers[l];
		otherest += tbytes(&lw->rmsattweight) + tbytes(&lw->rmsffnweight) + hcbytes(&lw->attnhc) + hcbytes(&lw->mlphc);
		if(model->layer_types[l] == LAYER_LINEAR_ATTN){
			mmest += tbytes(&lw->in_proj_qkv) + tbytes(&lw->in_proj_z) + tbytes(&lw->in_proj_b) +
				tbytes(&lw->in_proj_a) + tbytes(&lw->out_proj);
			otherest += tbytes(&lw->conv1d_w) + tbytes(&lw->dt_bias) + tbytes(&lw->A_log) + tbytes(&lw->lin_norm);
		} else {
			mmest += tbytes(&lw->wq) + tbytes(&lw->wk) + tbytes(&lw->wv) + tbytes(&lw->wo);
			otherest += ropenormbytes(model, lw);
		}
		if(lw->is_moe){
			routerbytes += tbytes(&lw->gate);
			mmest += tbytes(&lw->gate) +
				model->nexperts_used * (tbytes(&lw->ew1[0]) + tbytes(&lw->ew3[0]) + tbytes(&lw->ew2[0])) +
				tbytes(&lw->sharedw1) + tbytes(&lw->sharedw3) + tbytes(&lw->shared_gate) + tbytes(&lw->shared_w2);
		} else {
			mmest += tbytes(&lw->w1) + tbytes(&lw->w3) + tbytes(&lw->w2);
		}
	}
	otherest += tbytes(&model->rmsfinalweight) + hcbytes(&model->hcmix);
	if(model->tokenembeddingtable.data != nil)
		otherest += tensorbytes(model->tokenembeddingtable.kind, 1, model->dmodel);
	mmest += tbytes(&model->wcls);

	matmulweightbytes = dwall.bytes_qkv + dwall.bytes_wo + dwall.bytes_gdn_proj +
		dwall.bytes_gdn_out + dwall.bytes_router + dwall.bytes_w13 +
		dwall.bytes_w2 + dwall.bytes_cls + dwall.bytes_mtp_fc +
		dwall.bytesgpuattn + dwall.bytesgpugdn + dwall.bytesgpushared +
		dwall.bytesgpucls + dwall.bytesgpumtpfc + dwall.bytesgpuhotmoe;
	if(matmulweightbytes == 0)
		matmulweightbytes = mmest * ngen;
	otherweightbytes = dwall.bytes_embed + dwall.bytes_norm +
		dwall.bytes_ropenorm + dwall.bytes_gdn_conv + dwall.bytes_gdn_rec;
	if(otherweightbytes == 0 && (dwall.gpuattn + dwall.gpugdn + dwall.gpucls) == 0)
		otherweightbytes = otherest * ngen;

	*matmulout = matmulweightbytes;
	*otherout = otherweightbytes;
	*routerout = routerbytes;
}

typedef struct CycleSummary CycleSummary;
struct CycleSummary {
	uvlong totcycles;
	uvlong totattndot, totattnsm, totattnacc;
	uvlong totsync, totcpumatmul, totsyncgpu;
	uvlong minsync, maxsync, minmatmul, maxmatmul;
	uvlong barsum[12], barmin[12], barmax[12];
};

static void
metricscollect(CycleSummary *cs, int nactive, int nbars)
{
	uvlong v, tsync, tmatmul;
	int i, b;

	memset(cs, 0, sizeof(*cs));
	cs->minsync = ~0ULL;
	cs->minmatmul = ~0ULL;
	for(b = 0; b < nbars; b++)
		cs->barmin[b] = ~0ULL;

	for(i = 0; i < nactive; i++){
		ThreadMetric *m = &dmetrics[i];
		cs->totattndot += m->cyclesattndot;
		cs->totattnsm  += m->cyclesattnsm;
		cs->totattnacc += m->cyclesattnacc;
		cs->totsyncgpu += m->syncgpu;
		cs->totcycles += threadmatmulcycles(m) +
			m->cyclesgdnconv + m->cyclesgdnrec + m->cyclesattn + m->cyclesropenorm +
			m->cyclesact + m->cyclesres + m->cyclesnorm + m->cyclesgpu + m->syncgpu;

		tsync = 0;
		for(b = 0; b < nbars; b++){
			v = metricfield(m, bartab[b].off);
			cs->barsum[b] += v;
			tsync += v;
			if(v < cs->barmin[b]) cs->barmin[b] = v;
			if(v > cs->barmax[b]) cs->barmax[b] = v;
		}
		cs->totsync += tsync;
		cs->totcycles += tsync;

		tmatmul = threadmatmulcycles(m);
		cs->totcpumatmul += tmatmul;
		if(tmatmul < cs->minmatmul) cs->minmatmul = tmatmul;
		if(tmatmul > cs->maxmatmul) cs->maxmatmul = tmatmul;
		if(tsync < cs->minsync) cs->minsync = tsync;
		if(tsync > cs->maxsync) cs->maxsync = tsync;
	}
	if(cs->totcycles == 0)
		cs->totcycles = 1;
}

static char*
fmtcpuphases(char *p, char *e, AI *model, CycleSummary *cs, vlong ngen, double genms,
	vlong matmulbytes, vlong routerbytes, double phasewallms, double bwoverall)
{
	double attnms = (double)(dwall.attn - dwall.attnsync) / 1e6;
	double matmulms = (double)(dwall.qkv + dwall.wo + dwall.gdn_proj + dwall.gdn_out +
		dwall.router + dwall.w13 + dwall.w2 + dwall.mtp_fc + dwall.cls) / 1e6;
	double dotms = 0.0, smms = 0.0, accms = 0.0;
	int hasgdn = (model->linear_conv_dim > 0 || model->ch_ngdp > 0);
	PhaseRow rows[] = {
		{ "RMSNorm",               (double)dwall.norm / 1e6,     dwall.bytes_norm,                                        1, 1 },
		{ "QKV Proj (Wq/Wk/Wv)",   (double)dwall.qkv / 1e6,      dwall.bytes_qkv,                                         1, 1 },
		{ "RoPE & Head Norm/Bias", (double)dwall.ropenorm / 1e6, dwall.bytes_ropenorm,                                    1, 1 },
		{ "AttnCore",              attnms,                           dwall.bytes_attn,                                        1, 1 },
		{ "AttnSync",              (double)dwall.attnsync / 1e6, 0,                                                           1, 0 },
		{ "Wo+Res",                (double)dwall.wo / 1e6,       dwall.bytes_wo,                                          1, 1 },
		{ "GDN Proj (QKVZBA)",     (double)dwall.gdn_proj / 1e6, dwall.bytes_gdn_proj,                                    hasgdn, 1 },
		{ "GDN Conv1d+SiLU",       (double)dwall.gdn_conv / 1e6, dwall.bytes_gdn_conv + dwall.bytes_gdn_conv_state,   hasgdn, 1 },
		{ "GDN Recurrence+Norm",   (double)dwall.gdn_rec / 1e6,  dwall.bytes_gdn_rec + dwall.bytes_gdn_rec_state,     hasgdn, 1 },
		{ "GDN Out+Res",           (double)dwall.gdn_out / 1e6,  dwall.bytes_gdn_out,                                     hasgdn, 1 },
		{ "MoE Router",            (double)dwall.router / 1e6,   dwall.bytes_router,                                      routerbytes > 0, 1 },
		{ "W13+SwiGLU",            (double)dwall.w13 / 1e6,      dwall.bytes_w13,                                         1, 1 },
		{ "W2+Res",                (double)dwall.w2 / 1e6,       dwall.bytes_w2,                                          1, 1 },
		{ "MTP FC Proj",           (double)dwall.mtp_fc / 1e6,   dwall.bytes_mtp_fc,                                      dwall.mtp_fc > 0, 1 },
		{ "DFlash2 (CPU)",         (double)dwall.dflash / 1e6,   0,                                                           dwall.dflash > 0, 0 },
		{ "Wcls (Logits)",         (double)dwall.cls / 1e6,      dwall.bytes_cls,                                         1, 1 },
	};

	if(cs->totattndot + cs->totattnsm + cs->totattnacc > 0){
		double attsum = (double)(cs->totattndot + cs->totattnsm + cs->totattnacc);
		dotms = attnms * ((double)cs->totattndot / attsum);
		smms  = attnms * ((double)cs->totattnsm  / attsum);
		accms = attnms * ((double)cs->totattnacc / attsum);
	}

	p = fmtphaserows(p, e, rows, nelem(rows), ngen, genms);
	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = fmtphaserow(p, e, "Total MatMul Phases", matmulms, ngen, genms, phasebw(matmulbytes, matmulms), 1);
	p = fmtphaserow(p, e, "Total Phased Wall", phasewallms, ngen, genms, bwoverall, 1);
	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = seprint(p, e, "Attention BREAKDOWN\n");
	p = seprint(p, e, "Dot                    : %10.2f  %9.3f   %8.2f%%        -      %14llud\n",
		dotms, dotms / (double)ngen, 100.0 * dotms / genms, cs->totattndot);
	p = seprint(p, e, "Softmax                : %10.2f  %9.3f   %8.2f%%        -      %14llud\n",
		smms, smms / (double)ngen, 100.0 * smms / genms, cs->totattnsm);
	p = seprint(p, e, "Acc                    : %10.2f  %9.3f   %8.2f%%        -      %14llud\n",
		accms, accms / (double)ngen, 100.0 * accms / genms, cs->totattnacc);
	return p;
}

static char*
fmtgpuphases(char *p, char *e, vlong ngen, double genms, vlong routerbytes,
	double gpuwallms, double cpuwallms, double phasewallms,
	vlong gpuvrambytes, vlong gpustatebytes, vlong cpuweightbytes, double bwoverall)
{
	double gpuhwmoems = (gpu.moehwns != nil) ? ((double)gpu.moehwns(1) / 1e6) : 0.0;
	PhaseRow rows[] = {
		{ "RMSNorm (CPU)",     (double)dwall.norm / 1e6,     dwall.bytes_norm,                                 dwall.norm > 0, 1 },
		{ "GPU Attn Spine",    (double)dwall.gpuattn / 1e6,  dwall.bytesgpuattn + dwall.bytesgpukv,        dwall.gpuattn > 0, 1 },
		{ "GPU GDN Spine",     (double)dwall.gpugdn / 1e6,   dwall.bytesgpugdn + dwall.bytesgpugdnstate,   dwall.gpugdn > 0, 1 },
		{ "MoE Router (CPU)",  (double)dwall.router / 1e6,   dwall.bytes_router,                               routerbytes > 0, 1 },
		{ "MoE Hook (CPU)",    (double)dwall.moehook / 1e6,  0,                                                    dwall.moehook > 0, 0 },
		{ "W13+SwiGLU (CPU)",  (double)dwall.w13 / 1e6,       dwall.bytes_w13,                                  1, 1 },
		{ "W2+Res (CPU)",      (double)dwall.w2 / 1e6,        dwall.bytes_w2,                                   1, 1 },
		{ "MoE Commit (CPU)",  (double)dwall.moecommit / 1e6, 0,                                                   dwall.moecommit > 0, 0 },
		{ "MoE Promo (Sync)",  (double)dwall.moepromo / 1e6,  0,                                                   dwall.moepromo > 0, 0 },
		{ "PLE (CPU+GPU)",     (double)dwall.ple / 1e6,       0,                                                   dwall.ple > 0, 0 },
		{ "GPU Hot MoE (HW)",  gpuhwmoems > 0.0 ? gpuhwmoems : ((double)dwall.gpuhotmoe / 1e6), dwall.bytesgpuhotmoe, dwall.bytesgpuhotmoe > 0, gpuhwmoems > 0.0 },
		{ "GPU MTP FC",        (double)dwall.gpumtpfc / 1e6,  dwall.bytesgpumtpfc,                              dwall.gpumtpfc > 0, 1 },
		{ "MTP FC Proj (CPU)", (double)dwall.mtp_fc / 1e6,   dwall.bytes_mtp_fc,                               dwall.gpumtpfc <= 0 && dwall.mtp_fc > 0, 1 },
		{ "GPU Final+Wcls",    (double)dwall.gpucls / 1e6,   dwall.bytesgpucls,                                dwall.gpucls > 0, 1 },
		{ "Wcls (CPU)",        (double)dwall.cls / 1e6,      dwall.bytes_cls,                                  dwall.gpucls <= 0 && dwall.cls > 0, 1 },
	};
	double unphasedms = genms - phasewallms;

	p = fmtphaserows(p, e, rows, nelem(rows), ngen, genms);
	if(unphasedms > 0.0)
		p = fmtphaserow(p, e, "Unphased/Sampling", unphasedms, ngen, genms, 0.0, 0);
	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = fmtphaserow(p, e, "Total GPU Phases", gpuwallms, ngen, genms, phasebw(gpuvrambytes + gpustatebytes, gpuwallms), 1);
	p = fmtphaserow(p, e, "Total CPU Phases", cpuwallms, ngen, genms, phasebw(cpuweightbytes, cpuwallms), 1);
	p = fmtphaserow(p, e, "Total Phased Wall", phasewallms, ngen, genms, bwoverall, 1);
	return p;
}

static char*
fmtbarriers(char *p, char *e, CycleSummary *cs, int nactive, int nbars, int hasgpu, double genms)
{
	double perthread = (double)cs->totcycles / (double)nactive;
	int b, i;

	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = seprint(p, e, "BARRIER SYNCHRONIZATION BREAKDOWN (%d threads):\n", nactive);
	for(b = 0; b < nbars; b++){
		double bms, bminms, bmaxms, bskew;
		if(hasgpu && cs->barsum[b] == 0)
			continue;
		bms    = genms * ((double)cs->barsum[b] / (double)cs->totcycles);
		bminms = genms * ((double)cs->barmin[b] / perthread);
		bmaxms = genms * ((double)cs->barmax[b] / perthread);
		bskew  = (bms > 0.0) ? (100.0 * (bmaxms - bminms) / bms) : 0.0;
		p = seprint(p, e, "  %s : %8.2f ms | %5.2f%% Wall | min %6.2f ms | max %6.2f ms | skew %5.1f%%\n",
			bartab[b].name, bms, 100.0 * (double)cs->barsum[b] / (double)cs->totcycles,
			bminms, bmaxms, bskew);
	}
	if(cs->totsyncgpu > 0 && nactive > 1){
		uvlong gmin = ~0ULL, gmax = 0, v;
		double gms, gminms, gmaxms;
		for(i = 1; i < nactive; i++){
			v = dmetrics[i].syncgpu;
			if(v < gmin) gmin = v;
			if(v > gmax) gmax = v;
		}
		gms    = genms * ((double)cs->totsyncgpu / perthread) / (double)(nactive - 1);
		gminms = genms * ((double)gmin / perthread);
		gmaxms = genms * ((double)gmax / perthread);
		p = seprint(p, e, "  %-20s : %8.2f ms | %5.2f%% Wall | min %6.2f ms | max %6.2f ms\n",
			"Wait for GPU", gms, 100.0 * gms / genms, gminms, gmaxms);
	}
	return p;
}

static char*
fmtskewrow(char *p, char *e, char *label, uvlong tot, uvlong minc, uvlong maxc,
	uvlong totcycles, double perthread, double genms)
{
	double avgms = genms * ((double)tot / (double)totcycles);
	double minms = genms * ((double)minc / perthread);
	double maxms = genms * ((double)maxc / perthread);
	double delta = maxms - minms;
	double skew = (avgms > 0.0) ? (100.0 * delta / avgms) : 0.0;

	return seprint(p, e, "  %-16s : min %6.2f ms | max %6.2f ms | delta %6.2f ms (%5.1f%% skew)\n",
		label, minms, maxms, delta, skew);
}

static char*
fmtperthread(char *p, char *e, char *hdr, int nactive, double genms, double perthread, uvlong (*fn)(ThreadMetric*))
{
	int i;

	p = seprint(p, e, "  %s\n   ", hdr);
	for(i = 0; i < nactive; i++){
		p = seprint(p, e, " T%02d:%6.1f", i, genms * ((double)fn(&dmetrics[i]) / perthread));
		if((i % 8) == 7)
			p = seprint(p, e, "\n   ");
	}
	return seprint(p, e, "\n");
}

static char*
fmtskew(char *p, char *e, CycleSummary *cs, int nactive, double genms)
{
	double perthread = (double)cs->totcycles / (double)nactive;

	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = seprint(p, e, "THREAD EXECUTION SKEW ANALYSIS (%d threads):\n", nactive);
	p = fmtskewrow(p, e, "MatMul Work Skew", cs->totcpumatmul, cs->minmatmul, cs->maxmatmul, cs->totcycles, perthread, genms);
	p = fmtskewrow(p, e, "Sync Wait Skew", cs->totsync, cs->minsync, cs->maxsync, cs->totcycles, perthread, genms);
	p = fmtperthread(p, e, "Per-Thread MatMul Work (ms):", nactive, genms, perthread, threadmatmulcycles);
	p = fmtperthread(p, e, "Per-Thread Sync Wait (ms):", nactive, genms, perthread, threadsynccycles);
	return seprint(p, e, "=========================================================================\n");
}

static char*
fmtmtp(char *p, char *e, AISession *session)
{
	int d;

	if(session->mtp_drafted <= 0)
		return p;
	p = seprint(p, e, "MTP Acceptance                : %lld/%lld (%.1f%%)",
		session->mtp_accepted, session->mtp_drafted,
		100.0 * (double)session->mtp_accepted / (double)session->mtp_drafted);
	for(d = 0; d < MTP_MAX_DRAFT; d++){
		if(session->mtp_drafted_pos[d] > 0){
			p = seprint(p, e, "%spos%d: %lld/%lld (%.1f%%)",
				d == 0 ? " [" : ", ",
				d + 1, session->mtp_accepted_pos[d], session->mtp_drafted_pos[d],
				100.0 * (double)session->mtp_accepted_pos[d] / (double)session->mtp_drafted_pos[d]);
		}
	}
	return seprint(p, e, "]\n");
}

typedef struct MetricTotals MetricTotals;
struct MetricTotals {
	double prefillsec, prefilltps, gensec, genms, mspertok, tps;
	double statebytes, bwoverall;
	vlong matmulbytes, totalbytes, routerbytes, gpustatebytes;
};

static void
metricstotals(MetricTotals *mt, AI *model, vlong nprefill, vlong ngen,
	vlong starttime, vlong prefilltime, vlong endtime)
{
	vlong otherbytes;

	memset(mt, 0, sizeof(*mt));
	mt->prefillsec = (double)(prefilltime - starttime) / 1e9;
	mt->prefilltps = (mt->prefillsec > 0.0 && nprefill > 0) ? ((double)nprefill / mt->prefillsec) : 0.0;
	mt->gensec = (double)(endtime - prefilltime) / 1e9;
	mt->genms = mt->gensec * 1000.0;
	mt->mspertok = (ngen > 0) ? (mt->genms / (double)ngen) : 0.0;
	mt->tps = (mt->gensec > 0.0 && ngen > 0) ? ((double)ngen / mt->gensec) : 0.0;
	if(ngen <= 0)
		return;
	metricsweightbytes(model, ngen, &mt->matmulbytes, &otherbytes, &mt->routerbytes);
	mt->totalbytes = mt->matmulbytes + otherbytes;
	mt->gpustatebytes = dwall.bytesgpukv + dwall.bytesgpugdnstate;
	mt->statebytes = (double)(dwall.bytes_attn + dwall.bytes_gdn_conv_state +
		dwall.bytes_gdn_rec_state + mt->gpustatebytes);
	mt->bwoverall = (mt->gensec > 0.0) ? ((((double)mt->totalbytes + mt->statebytes) / 1e9) / mt->gensec) : 0.0;
}

int
metricsformatprefill(char *buf, int cap, AI *model, vlong nprefill, vlong starttime, vlong prefilltime, int cachehit, int baseslot)
{
	CycleSummary cs;
	double prefillsec, prefillms, prefilltps, mspertok, statebytes, bwoverall;
	double gpuwallms, cpuwallms, phasewallms, embedms;
	vlong matmulbytes, otherbytes, totalbytes, routerbytes, gpustatebytes;
	vlong cpuweightbytes, gpuvrambytes, gpusharedbytes;
	int nbars, nactive, hasgpu;
	char *p, *e;

	assert(buf != nil && cap > 0 && model != nil);
	metricsdeltas(baseslot);
	{
		double cur[11];
		int pi;
#ifdef USE_GPU
		gpuchonkpfstats(&cur[0], &cur[1], &cur[2], &cur[3], &cur[4],
			&cur[5], &cur[6], &cur[7], &cur[8], &cur[9], &cur[10]);
#else
		memset(cur, 0, sizeof(cur));
#endif
		for(pi = 0; pi < 11; pi++){
			double b = (baseslot >= 0 && baseslot < MAXBASELINE && baselineused[baseslot])
				? baselineb[baseslot].pfstats[pi] : 0.0;
			dpfstats[pi] = (cur[pi] >= b) ? (cur[pi] - b) : cur[pi];
		}
	}
	p = buf;
	e = buf + cap;
	if(nprefill <= 0){
		*p = '\0';
		return 0;
	}

	prefillsec = (double)(prefilltime - starttime) / 1e9;
	prefillms = prefillsec * 1000.0;
	prefilltps = (prefillsec > 0.0) ? ((double)nprefill / prefillsec) : 0.0;
	mspertok = prefillms / (double)nprefill;

	metricsweightbytes(model, nprefill, &matmulbytes, &otherbytes, &routerbytes);
	totalbytes = matmulbytes + otherbytes;
	gpustatebytes = dwall.bytesgpukv + dwall.bytesgpugdnstate;
	statebytes = (double)(dwall.bytes_attn + dwall.bytes_gdn_conv_state +
		dwall.bytes_gdn_rec_state + gpustatebytes);
	bwoverall = (prefillsec > 0.0) ? ((((double)totalbytes + statebytes) / 1e9) / prefillsec) : 0.0;

	nbars = (model->linear_conv_dim > 0 || model->ch_ngdp > 0) ? 12 : 9;
	nactive = pool.nactive > 0 ? pool.nactive : 1;
	metricscollect(&cs, nactive, nbars);

	embedms = (double)dwall.embed / 1e6;
	gpuwallms = (double)(dwall.gpuattn + dwall.gpugdn + dwall.gpucls + dwall.gpumtpfc + dwall.gpuhotmoe) / 1e6;
	cpuwallms = (double)(dwall.embed + dwall.norm + dwall.qkv + dwall.ropenorm +
		dwall.attn + dwall.wo + dwall.gdn_proj + dwall.gdn_conv +
		dwall.gdn_rec + dwall.gdn_out + dwall.router + dwall.moehook +
		dwall.w13 + dwall.w2 + dwall.moecommit + dwall.moepromo + dwall.ple +
		dwall.mtp_fc + dwall.dflash + dwall.cls) / 1e6;
	hasgpu = (gpuwallms > 0.0);
	phasewallms = cpuwallms + gpuwallms;

	gpusharedbytes = dwall.bytesgpushared;
	gpuvrambytes = dwall.bytesgpuattn + dwall.bytesgpugdn + dwall.bytesgpucls + dwall.bytesgpumtpfc + dwall.bytesgpuhotmoe;
	cpuweightbytes = totalbytes - gpuvrambytes - gpusharedbytes;
	if(cpuweightbytes < 0)
		cpuweightbytes = 0;

	p = seprint(p, e, "\n================ PREFILL TIMING & BANDWIDTH BREAKDOWN ================\n");
	p = seprint(p, e, "Prefill Wall Time             : %10.3f s (%lld tokens, %.2f tok/s, %.2f ms/tok%s)\n",
		prefillsec, nprefill, prefilltps, mspertok, cachehit ? ", cache hit" : "");
	p = seprint(p, e, "Effective Memory Bandwidth    : %10.2f GB/s (Weights: %.2f GB, KV/State: %.2f MB)\n",
		bwoverall, (double)totalbytes / 1e9, statebytes / 1e6);
	if(hasgpu){
		p = seprint(p, e, "  CPU Phases (Host RAM)       : %10.2f GB/s (Weights: %.2f GB in %.2f ms)\n",
			phasebw(cpuweightbytes, cpuwallms), (double)cpuweightbytes / 1e9, cpuwallms);
		p = seprint(p, e, "  GPU Phases (VRAM)           : %10.2f GB/s (Weights: %.2f GB, KV/State: %.2f MB in %.2f ms; +%.2f GB Shared overlapped)\n",
			phasebw(gpuvrambytes + gpustatebytes, gpuwallms),
			(double)gpuvrambytes / 1e9, (double)gpustatebytes / 1e6, gpuwallms,
			(double)gpusharedbytes / 1e9);
	}
	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = seprint(p, e, "Phase (Thread-0 Wall)    Total (ms)   ms/token     %% Wall     BW (GB/s)\n");
	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = fmtphaserow(p, e, "Embed", embedms, nprefill, prefillms, phasebw(dwall.bytes_embed, embedms), 1);
	if(!hasgpu)
		p = fmtcpuphases(p, e, model, &cs, nprefill, prefillms, matmulbytes, routerbytes, phasewallms, bwoverall);
	else
		p = fmtgpuphases(p, e, nprefill, prefillms, routerbytes, gpuwallms, cpuwallms, phasewallms, gpuvrambytes, gpustatebytes, cpuweightbytes, bwoverall);
	if(gpu.moecachestats != nil){
		char mbuf[512];
		gpu.moecachestats(mbuf, sizeof(mbuf));
		if(mbuf[0] != '\0')
			p = seprint(p, e, "%s", mbuf);
	}
	if(gpu.profformat != nil && hasgpu){
		char pbuf[4096];
		gpu.profformat(pbuf, sizeof(pbuf), nprefill, prefillms);
		if(pbuf[0] != '\0')
			p = seprint(p, e, "%s", pbuf);
	}
	return (int)(p - buf);
}

int
metricsformat(char *buf, int cap, AI *model, AISession *session, vlong nprefill, vlong ngen, vlong starttime, vlong prefilltime, vlong endtime, int cachehit, int baseslot)
{
	CycleSummary cs;
	MetricTotals mt;
	double gpuwallms, cpuwallms, phasewallms, embedms;
	vlong cpuweightbytes, gpuvrambytes, gpusharedbytes;
	int nbars, nactive, hasgpu;
	char *p, *e;

	assert(buf != nil && cap > 0 && model != nil && session != nil);
	metricsdeltas(baseslot);
	{
		double cur[11];
		int pi;
#ifdef USE_GPU
		gpuchonkpfstats(&cur[0], &cur[1], &cur[2], &cur[3], &cur[4],
			&cur[5], &cur[6], &cur[7], &cur[8], &cur[9], &cur[10]);
#else
		memset(cur, 0, sizeof(cur));
#endif
		for(pi = 0; pi < 11; pi++){
			double b = (baseslot >= 0 && baseslot < MAXBASELINE && baselineused[baseslot])
				? baselineb[baseslot].pfstats[pi] : 0.0;
			dpfstats[pi] = (cur[pi] >= b) ? (cur[pi] - b) : cur[pi];
		}
	}
	p = buf;
	e = buf + cap;
	metricstotals(&mt, model, nprefill, ngen, starttime, prefilltime, endtime);

	if(ngen <= 0){
		p = seprint(p, e, "Prefill Wall Time             : %10.3f s (%lld tokens, %.2f tok/s%s)\n",
			mt.prefillsec, nprefill, mt.prefilltps, cachehit ? ", cache hit" : "");
		p = seprint(p, e, "Generation Throughput         : %10.2f tok/s (0 tokens)\n", 0.0);
		return (int)(p - buf);
	}

	nbars = (model->linear_conv_dim > 0 || model->ch_ngdp > 0) ? 12 : 9;
	nactive = pool.nactive > 0 ? pool.nactive : 1;
	metricscollect(&cs, nactive, nbars);

	embedms = (double)dwall.embed / 1e6;
	gpuwallms = (double)(dwall.gpuattn + dwall.gpugdn + dwall.gpucls + dwall.gpumtpfc + dwall.gpuhotmoe) / 1e6;
	cpuwallms = (double)(dwall.embed + dwall.norm + dwall.qkv + dwall.ropenorm +
		dwall.attn + dwall.wo + dwall.gdn_proj + dwall.gdn_conv +
		dwall.gdn_rec + dwall.gdn_out + dwall.router + dwall.moehook +
		dwall.w13 + dwall.w2 + dwall.moecommit + dwall.moepromo + dwall.ple +
		dwall.mtp_fc + dwall.dflash + dwall.cls) / 1e6;
	hasgpu = (gpuwallms > 0.0);
	phasewallms = cpuwallms + gpuwallms;

	gpusharedbytes = dwall.bytesgpushared;
	gpuvrambytes = dwall.bytesgpuattn + dwall.bytesgpugdn + dwall.bytesgpucls + dwall.bytesgpumtpfc + dwall.bytesgpuhotmoe;
	cpuweightbytes = mt.totalbytes - gpuvrambytes - gpusharedbytes;
	if(cpuweightbytes < 0)
		cpuweightbytes = 0;

	p = seprint(p, e, "\n================ WALL-CLOCK TIMING & BANDWIDTH BREAKDOWN ================\n");
	p = seprint(p, e, "Prefill Wall Time             : %10.3f s (%lld tokens, %.2f tok/s%s)\n",
		mt.prefillsec, nprefill, mt.prefilltps, cachehit ? ", cache hit" : "");
	p = seprint(p, e, "Total Generation Wall Time    : %10.2f ms (%.2f ms/token)\n", mt.genms, mt.mspertok);
	p = seprint(p, e, "Generation Throughput         : %10.2f tok/s (%lld tokens)\n", mt.tps, ngen);
	p = seprint(p, e, "Effective Memory Bandwidth    : %10.2f GB/s (Weights: %.2f GB, KV/State: %.2f MB)\n",
		mt.bwoverall, (double)mt.totalbytes / 1e9, mt.statebytes / 1e6);
	if(hasgpu){
		p = seprint(p, e, "  CPU Phases (Host RAM)       : %10.2f GB/s (Weights: %.2f GB in %.2f ms)\n",
			phasebw(cpuweightbytes, cpuwallms), (double)cpuweightbytes / 1e9, cpuwallms);
		p = seprint(p, e, "  GPU Phases (VRAM)           : %10.2f GB/s (Weights: %.2f GB, KV/State: %.2f MB in %.2f ms; +%.2f GB Shared overlapped)\n",
			phasebw(gpuvrambytes + mt.gpustatebytes, gpuwallms),
			(double)gpuvrambytes / 1e9, (double)mt.gpustatebytes / 1e6, gpuwallms,
			(double)gpusharedbytes / 1e9);
	}
	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = seprint(p, e, "Phase (Thread-0 Wall)    Total (ms)   ms/token     %% Wall     BW (GB/s)\n");
	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = fmtphaserow(p, e, "Embed", embedms, ngen, mt.genms, phasebw(dwall.bytes_embed, embedms), 1);
	if(!hasgpu)
		p = fmtcpuphases(p, e, model, &cs, ngen, mt.genms, mt.matmulbytes, mt.routerbytes, phasewallms, mt.bwoverall);
	else
		p = fmtgpuphases(p, e, ngen, mt.genms, mt.routerbytes, gpuwallms, cpuwallms, phasewallms, gpuvrambytes, mt.gpustatebytes, cpuweightbytes, mt.bwoverall);
	p = fmtbarriers(p, e, &cs, nactive, nbars, hasgpu, mt.genms);
	p = fmtskew(p, e, &cs, nactive, mt.genms);
	p = fmtmtp(p, e, session);
	if(dwall.stepverify > 0 || dwall.stepdecode > 0 || dwall.stepmtp > 0)
		p = seprint(p, e, "Forward Steps                 : verify=%lld, decode1=%lld, mtp=%lld\n",
			dwall.stepverify, dwall.stepdecode, dwall.stepmtp);
	if(gpu.moecachestats != nil){
		char mbuf[512];
		gpu.moecachestats(mbuf, sizeof(mbuf));
		if(mbuf[0] != '\0')
			p = seprint(p, e, "%s", mbuf);
	}
	if(gpu.profformat != nil && hasgpu){
		char pbuf[4096];
		gpu.profformat(pbuf, sizeof(pbuf), ngen, mt.genms);
		if(pbuf[0] != '\0')
			p = seprint(p, e, "%s", pbuf);
	}
	return (int)(p - buf);
}

int
metricsformatline(char *buf, int cap, int sid, int turn, vlong tsns, AI *model, AISession *session, vlong nprefill, vlong ngen, vlong starttime, vlong prefilltime, vlong endtime, int cachehit, int baseslot)
{
	MetricTotals mt;
	double mtppct;
	char *p;

	assert(buf != nil && cap > 0 && model != nil && session != nil);
	metricsdeltas(baseslot);
	{
		double cur[11];
		int pi;
#ifdef USE_GPU
		gpuchonkpfstats(&cur[0], &cur[1], &cur[2], &cur[3], &cur[4],
			&cur[5], &cur[6], &cur[7], &cur[8], &cur[9], &cur[10]);
#else
		memset(cur, 0, sizeof(cur));
#endif
		for(pi = 0; pi < 11; pi++){
			double b = (baseslot >= 0 && baseslot < MAXBASELINE && baselineused[baseslot])
				? baselineb[baseslot].pfstats[pi] : 0.0;
			dpfstats[pi] = (cur[pi] >= b) ? (cur[pi] - b) : cur[pi];
		}
	}
	metricstotals(&mt, model, nprefill, ngen, starttime, prefilltime, endtime);
	mtppct = (session->mtp_drafted > 0) ? (100.0 * (double)session->mtp_accepted / (double)session->mtp_drafted) : 0.0;

	p = seprint(buf, buf + cap,
		"ts=%lld.%03lld sid=%d turn=%d pos=%ud cache=%d prefill_tok=%lld prefill_s=%.3f prefill_tps=%.2f gen_tok=%lld gen_ms=%.2f gen_tps=%.2f bw_gbs=%.2f mtp_k=%d mtp_acc=%lld/%lld mtp_pct=%.1f\n",
		tsns / 1000000000LL, (tsns % 1000000000LL) / 1000000LL,
		sid, turn, session->pos, cachehit ? 1 : 0,
		nprefill, mt.prefillsec, mt.prefilltps,
		ngen, mt.genms, mt.tps, mt.bwoverall,
		session->mtp_k, session->mtp_accepted, session->mtp_drafted, mtppct);
	return (int)(p - buf);
}

static char *
csvemitbatch(char *p, char *e, int batchn, int *batchsids)
{
	int i;

	p = seprint(p, e, "%d,", batchn);
	for(i = 0; i < batchn; i++)
		p = seprint(p, e, (i > 0) ? ";%d" : "%d", batchsids[i]);
	return p;
}

int
metricscsvheader(char *buf, int cap)
{
	char *p;

	assert(buf != nil && cap > 0);
	p = seprint(buf, buf + cap,
		"ts_ns,sid,turn,ntok,wall_ns,prefill_ns,decode_ns,"
		"gpu_wait_ns,cpu_ffn_ns,batch_n,batch_sids,cache_hit,"
		"mtp_drafted,mtp_accepted,pos,"
		"moedma_ms,moedma_wait_ms,moedma_copy_ms,moedma_enq_ms,"
		"moerun_ms,moerun_q1_ms,moerun_w1_ms,moerun_q2_ms,moerun_w2_ms,moerun_red_ms,moerun_post_ms\n");
	return (int)(p - buf);
}

int
metricscsvformatline(char *buf, int cap, int sid, int turn, vlong tsns,
	AI *model, AISession *session, vlong nprefill, vlong ngen,
	vlong starttime, vlong prefilltime, vlong endtime, int cachehit,
	int batchn, int *batchsids, int baseslot)
{
	double gpuwaitns, cpuffnns;
	char *p;

	assert(buf != nil && cap > 0 && model != nil && session != nil);
	assert(batchn == 0 || batchsids != nil);
	(void)model;
	metricsdeltas(baseslot);
	{
		double cur[11];
		int pi;
#ifdef USE_GPU
		gpuchonkpfstats(&cur[0], &cur[1], &cur[2], &cur[3], &cur[4],
			&cur[5], &cur[6], &cur[7], &cur[8], &cur[9], &cur[10]);
#else
		memset(cur, 0, sizeof(cur));
#endif
		for(pi = 0; pi < 11; pi++){
			double b = (baseslot >= 0 && baseslot < MAXBASELINE && baselineused[baseslot])
				? baselineb[baseslot].pfstats[pi] : 0.0;
			dpfstats[pi] = (cur[pi] >= b) ? (cur[pi] - b) : cur[pi];
		}
	}

	gpuwaitns = (double)(dwall.gpuattn + dwall.gpugdn +
		dwall.gpucls + dwall.gpumtpfc + dwall.gpuhotmoe);
	cpuffnns = (double)(dwall.w13 + dwall.w2);

	p = seprint(buf, buf + cap,
		"%lld,%d,%d,%lld,%lld,%lld,%lld,"
		"%.0f,%.0f,",
		tsns, sid, turn,
		nprefill + ngen,
		endtime - starttime,
		prefilltime - starttime,
		endtime - prefilltime,
		gpuwaitns, cpuffnns);
	p = csvemitbatch(p, buf + cap, batchn, batchsids);
	p = seprint(p, buf + cap,
		",%d,%lld,%lld,%ud,"
		"%.3f,%.3f,%.3f,%.3f,"
		"%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
		cachehit ? 1 : 0,
		session->mtp_drafted, session->mtp_accepted,
		session->pos,
		dpfstats[0], dpfstats[1], dpfstats[2], dpfstats[3],
		dpfstats[4], dpfstats[5], dpfstats[6], dpfstats[7],
		dpfstats[8], dpfstats[9], dpfstats[10]);
	return (int)(p - buf);
}
