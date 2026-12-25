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

/* Per-turn metric baselines (M1): pool.wall and the GPU pfstats are monotonic
 * for the life of the process: the old zeroing resets are gone, so a formatter
 * that read them raw would report every turn as the sum of all turns. Each
 * turn holds a baseline slot; formatters emit current-minus-baseline.
 * Slots are taken/dropped by the scheduler thread only (turn lifecycle), so
 * no locking. A missing/invalid slot falls back to raw counters, which is
 * the legacy readout shape. */
enum { MAXBASELINE = MAXBATCH };

typedef struct MetricBaseline MetricBaseline;
struct MetricBaseline {
	WallMetric wall;
	double pfstats[11];
	uvlong metricsum[NTHREADMETRICS];
};

static int baselineused[MAXBASELINE];
static MetricBaseline baselineb[MAXBASELINE];
static WallMetric dwall;
static double dpfstats[11];
static uvlong dmetricsum[NTHREADMETRICS];

/* Sum the per-thread ThreadMetric counters across all threads into dst.
 * Wordwise punning of ThreadMetric as uvlong[]; safe under the
 * -fno-strict-aliasing this file already relies on. */
static void
metricssum(uvlong *dst)
{
	uvlong *m;
	int t, f;

	for(f = 0; f < NTHREADMETRICS; f++)
		dst[f] = 0;
	for(t = 0; t < MAXTHREADS; t++){
		m = (uvlong*)&pool.metrics[t];
		for(f = 0; f < NTHREADMETRICS; f++)
			dst[f] += m[f];
	}
}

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
	metricssum((uvlong*)&baselineb[slot].metricsum);
}

void
metricsbaselinedrop(int slot)
{
	if(slot >= 0 && slot < MAXBASELINE)
		baselineused[slot] = 0;
}

/* WallMetric is all-vlong, so a wordwise subtract over the whole struct is
 * exact. The build runs -fno-strict-aliasing and metrics.c puns pointers this
 * way. The >= clamp is belt-and-suspenders: counters only ever grow and a
 * baseline is a past snapshot, so it cannot fire in practice. */
static void
metricsdeltas(int slot)
{
	vlong *cw, *bw, *dw;
	int f, nw;

	cw = (vlong*)&pool.wall;
	dw = (vlong*)&dwall;
	nw = sizeof(WallMetric) / sizeof(vlong);
	bw = nil;
	if(slot >= 0 && slot < MAXBASELINE && baselineused[slot])
		bw = (vlong*)&baselineb[slot].wall;
	for(f = 0; f < nw; f++)
		dw[f] = (bw != nil && cw[f] < bw[f]) ? 0 : (bw != nil ? cw[f] - bw[f] : cw[f]);

	/* ThreadMetric counters are monotonic per thread, so summing across
	 * threads first and delta-ing the sums equals the sum of the per-thread
	 * deltas. Same punning caveat as above (-fno-strict-aliasing). */
	{
		uvlong *bm;

		metricssum(dmetricsum);
		if(bw != nil){
			bm = (uvlong*)&baselineb[slot].metricsum;
			for(f = 0; f < NTHREADMETRICS; f++)
				if(dmetricsum[f] < bm[f])
					dmetricsum[f] = 0;
				else
					dmetricsum[f] -= bm[f];
		}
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
		int chunked = (pool.batchn <= 1 && cnt > 16 && !pool.verify_mode && ai->linear_d_v == 128);
		vlong auxb = tbytes(&lw->rmsattweight) + tbytes(&lw->rmsffnweight) +
			tbytes(&lw->conv1d_w) + tbytes(&lw->dt_bias) + tbytes(&lw->A_log) + tbytes(&lw->lin_norm);
		vlong projb = tbytes(&lw->in_proj_qkv) + tbytes(&lw->in_proj_z) + tbytes(&lw->out_proj) +
			tbytes(&lw->in_proj_a) + tbytes(&lw->in_proj_b);
		vlong hcb = hcbytes(&lw->attnhc) + hcbytes(&lw->mlphc);
		vlong cstate = (vlong)(ai->linear_kernel - 1) * ai->linear_conv_dim * sizeof(float);
		vlong sbytes = (vlong)ai->linear_nvheads * ai->linear_d_v * ai->linear_d_v * sizeof(float);
		pool.wall.gpugdn += dt;
		pool.wall.bytesgpugdn += (vlong)nch32 * projb + (vlong)((cnt + 15) / 16) * hcb + auxb;
		pool.wall.bytesgpugdnstate += chunked ? (2 * (cstate + sbytes)) : ((vlong)cnt * 2 * (cstate + sbytes));
		if(pool.verify_mode)
			pool.wall.bytesgpugdnstate += 2 * (cstate + sbytes);
		break;
	}
	case M_GPUATTN: {
		vlong auxb = tbytes(&lw->rmsattweight) + tbytes(&lw->rmsffnweight) + ropenormbytes(ai, lw);
		vlong hcb = hcbytes(&lw->attnhc) + hcbytes(&lw->mlphc);
		vlong kvb = 0;
		pool.wall.gpuattn += dt;
		pool.wall.bytesgpuattn += (vlong)nch32 * (tbytes(&lw->wq) + tbytes(&lw->wk) + tbytes(&lw->wv) + tbytes(&lw->wo)) +
			(vlong)((cnt + 15) / 16) * hcb + auxb;
		for(t = 0; t < cnt; t++){
			int vis = pool.startpos + t + 1;
			if(ai->idxbudget > 0 && vis > ai->idxbudget)
				vis = ai->idxbudget;
			kvb += (vlong)ai->nkvheads * vis * (ai->krowb + ai->vrowb);
		}
		pool.wall.bytesgpukv += kvb;
		break;
	}
	case M_GPUSHARED:
		pool.wall.bytesgpushared += (vlong)nch32 * (tbytes(&lw->sharedw1) + tbytes(&lw->sharedw3) + tbytes(&lw->shared_w2));
		break;
	case M_GPUCLS:
	case M_GPUMTPCLS: {
		Tensor *nw = (phase == M_GPUMTPCLS) ? &ai->mtp_norm : &ai->rmsfinalweight;
		vlong hb = (phase == M_GPUMTPCLS) ? hcbytes(&ai->mtphcmix) : hcbytes(&ai->hcmix);
		pool.wall.gpucls += dt;
		pool.wall.bytesgpucls += (vlong)nch32 * tensorbytes(ai->wcls.kind, aux, ai->wcls.cols) + tbytes(nw) + hb;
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
		"moerun_ms,moerun_q1_ms,moerun_w1_ms,moerun_q2_ms,moerun_w2_ms,moerun_red_ms,moerun_post_ms,"
		"cyclesq,cyclesk,cyclesv,cycleswo,cyclesrouter,cyclesswiglu,cyclesw2,cyclescls,"
		"cyclesattn,cyclesattndot,cyclesattnsm,cyclesattnacc,cyclesropenorm,cyclesact,"
		"cyclesres,cyclesnorm,cyclesgdnproj,cyclesgdnconv,cyclesgdnrec,cyclesgdnout,cyclesgpu,"
		"syncnormred,syncnorm,syncproj,syncropenorm,syncattncore,syncrouter,syncswiglu,"
		"syncffn,synccls,syncgdnproj,syncgdnconv,syncgdnrec,syncgpu\n");
	return (int)(p - buf);
}

int
metricscsvformatline(char *buf, int cap, int sid, int turn, vlong tsns,
	AISession *session, vlong nprefill, vlong ngen,
	vlong starttime, vlong prefilltime, vlong endtime, int cachehit,
	int batchn, int *batchsids, int baseslot)
{
	double gpuwaitns, cpuffnns;
	char *p;
	int i;

	assert(buf != nil && cap > 0 && session != nil);
	assert(batchn == 0 || batchsids != nil);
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
		"%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f",
		cachehit ? 1 : 0,
		session->mtp_drafted, session->mtp_accepted,
		session->pos,
		dpfstats[0], dpfstats[1], dpfstats[2], dpfstats[3],
		dpfstats[4], dpfstats[5], dpfstats[6], dpfstats[7],
		dpfstats[8], dpfstats[9], dpfstats[10]);
	for(i = 0; i < NTHREADMETRICS; i++)
		p = seprint(p, buf + cap, ",%lld", (vlong)dmetricsum[i]);
	p = seprint(p, buf + cap, "\n");
	return (int)(p - buf);
}
