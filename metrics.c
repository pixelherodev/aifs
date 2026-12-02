#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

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
	vlong w1 = 0, dt = 0;
	int cnt, nch, nch8, t;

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
		pool.wall.bytes_mtp_fc += (vlong)cnt * tbytes(&ai->mtp_fc);
		break;
	case M_GPUGDN: {
		vlong auxb = tbytes(&lw->rmsattweight) + tbytes(&lw->rmsffnweight) +
			tbytes(&lw->in_proj_a) + tbytes(&lw->in_proj_b) + tbytes(&lw->conv1d_w) +
			tbytes(&lw->dt_bias) + tbytes(&lw->A_log) + tbytes(&lw->lin_norm);
		vlong cstate = (vlong)(ai->linear_kernel - 1) * ai->linear_conv_dim * sizeof(float);
		vlong sbytes = (vlong)ai->linear_nvheads * ai->linear_d_v * ai->linear_d_v * sizeof(float);
		pool.wall.gpugdn += dt;
		pool.wall.bytesgpugdn += (vlong)nch8 * (tbytes(&lw->in_proj_qkv) + tbytes(&lw->in_proj_z) + tbytes(&lw->out_proj)) + (vlong)cnt * auxb;
		pool.wall.bytesgpugdnstate += (vlong)cnt * 2 * (cstate + sbytes);
		if(pool.verify_mode)
			pool.wall.bytesgpugdnstate += 2 * (cstate + sbytes);
		break;
	}
	case M_GPUATTN: {
		vlong auxb = tbytes(&lw->rmsattweight) + tbytes(&lw->rmsffnweight) + ropenormbytes(ai, lw);
		vlong kvb = 0;
		pool.wall.gpuattn += dt;
		pool.wall.bytesgpuattn += (vlong)nch8 * (tbytes(&lw->wq) + tbytes(&lw->wk) + tbytes(&lw->wv) + tbytes(&lw->wo)) + (vlong)cnt * auxb;
		for(t = 0; t < cnt; t++)
			kvb += (vlong)ai->nkvheads * (pool.startpos + t + 1) * ai->dhead * 2 * (vlong)sizeof(u16int);
		pool.wall.bytesgpukv += kvb;
		break;
	}
	case M_GPUSHARED:
		pool.wall.bytesgpushared += (vlong)nch8 * (tbytes(&lw->sharedw1) + tbytes(&lw->sharedw3) + tbytes(&lw->shared_w2));
		break;
	case M_GPUCLS:
	case M_GPUMTPCLS: {
		Tensor *nw = (phase == M_GPUMTPCLS) ? &ai->mtp_norm : &ai->rmsfinalweight;
		pool.wall.gpucls += dt;
		pool.wall.bytesgpucls += (vlong)nch8 * tensorbytes(ai->wcls.kind, aux, ai->wcls.cols) + (vlong)cnt * tbytes(nw);
		break;
	}
	case M_GPUMTPFC:
		pool.wall.gpumtpfc += dt;
		pool.wall.bytesgpumtpfc += (vlong)((cnt + 3) / 4) * tbytes(&ai->mtp_fc);
		break;
	}
}

void
metricsreset(void)
{
	int i;

	for(i = 0; i < MAXTHREADS; i++)
		memset(&pool.metrics[i], 0, sizeof(ThreadMetric));
	memset(&pool.wall, 0, sizeof(WallMetric));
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

static uvlong
threadmatmulcycles(ThreadMetric *m)
{
	return m->cyclesq + m->cyclesk + m->cyclesv + m->cycleswo + m->cyclesrouter +
		m->cyclesswiglu + m->cyclesw2 + m->cyclescls + m->cyclesgdnproj + m->cyclesgdnout;
}

static uvlong
threadsynccycles(ThreadMetric *m)
{
	return m->syncnormred + m->syncnorm + m->syncproj + m->syncropenorm +
		m->syncattncore + m->syncrouter + m->syncswiglu + m->syncffn +
		m->synccls + m->syncgdnproj + m->syncgdnconv + m->syncgdnrec;
}

static double
phasebw(vlong bytes, double ms)
{
	return (ms > 0.0) ? (((double)bytes / 1e9) / (ms / 1000.0)) : 0.0;
}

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

static void
metricsweightbytes(AI *model, vlong ngen, vlong *matmulout, vlong *otherout, vlong *routerout)
{
	vlong embedbytes = 0, normbytes = 0, qbytes = 0, kbytes = 0, vbytes = 0, wobytes = 0, rnbytes = 0;
	vlong routerbytes = 0, swiglubytes = 0, w2bytes = 0, sharedw13bytes = 0, sharedw2bytes = 0, clsbytes;
	vlong gdnprojbytes = 0, gdnconvbytes = 0, gdnrecbytes = 0, gdnoutbytes = 0;
	vlong matmulweightbytes, otherweightbytes, l;
	LayerWeights *lw;

	for(l = 0; l < model->nlayers; l++){
		lw = &model->layers[l];
		normbytes += tbytes(&lw->rmsattweight) + tbytes(&lw->rmsffnweight);
		if(model->layer_types[l] == LAYER_LINEAR_ATTN){
			gdnprojbytes += tbytes(&lw->in_proj_qkv) + tbytes(&lw->in_proj_z) + tbytes(&lw->in_proj_b) + tbytes(&lw->in_proj_a);
			gdnconvbytes += tbytes(&lw->conv1d_w);
			gdnrecbytes += tbytes(&lw->dt_bias) + tbytes(&lw->A_log) + tbytes(&lw->lin_norm);
			gdnoutbytes += tbytes(&lw->out_proj);
		} else {
			qbytes += tbytes(&lw->wq);
			kbytes += tbytes(&lw->wk);
			vbytes += tbytes(&lw->wv);
			wobytes += tbytes(&lw->wo);
			rnbytes += ropenormbytes(model, lw);
		}
		if(lw->is_moe){
			routerbytes += tbytes(&lw->gate);
			swiglubytes += model->nexperts_used * (tbytes(&lw->ew1[0]) + tbytes(&lw->ew3[0]));
			w2bytes += model->nexperts_used * tbytes(&lw->ew2[0]);
			sharedw13bytes += tbytes(&lw->sharedw1) + tbytes(&lw->sharedw3) + tbytes(&lw->shared_gate);
			sharedw2bytes += tbytes(&lw->shared_w2);
		} else {
			swiglubytes += tbytes(&lw->w1) + tbytes(&lw->w3);
			w2bytes += tbytes(&lw->w2);
		}
	}
	normbytes += tbytes(&model->rmsfinalweight);
	if(model->tokenembeddingtable.data != nil)
		embedbytes = tensorbytes(model->tokenembeddingtable.kind, 1, model->dmodel);
	clsbytes = tbytes(&model->wcls);

	matmulweightbytes = pool.wall.bytes_qkv + pool.wall.bytes_wo + pool.wall.bytes_gdn_proj +
		pool.wall.bytes_gdn_out + pool.wall.bytes_router + pool.wall.bytes_w13 +
		pool.wall.bytes_w2 + pool.wall.bytes_cls + pool.wall.bytes_mtp_fc +
		pool.wall.bytesgpuattn + pool.wall.bytesgpugdn + pool.wall.bytesgpushared +
		pool.wall.bytesgpucls + pool.wall.bytesgpumtpfc;
	if(matmulweightbytes == 0)
		matmulweightbytes = (qbytes + kbytes + vbytes + wobytes + gdnprojbytes + gdnoutbytes + routerbytes + swiglubytes + w2bytes + sharedw13bytes + sharedw2bytes + clsbytes) * ngen;
	otherweightbytes = pool.wall.bytes_embed + pool.wall.bytes_norm +
		pool.wall.bytes_ropenorm + pool.wall.bytes_gdn_conv + pool.wall.bytes_gdn_rec;
	if(otherweightbytes == 0 && (pool.wall.gpuattn + pool.wall.gpugdn + pool.wall.gpucls) == 0)
		otherweightbytes = (embedbytes + normbytes + rnbytes + gdnconvbytes + gdnrecbytes) * ngen;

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
	uvlong vals[12], tsync, tmatmul;
	int i, b;

	memset(cs, 0, sizeof(*cs));
	cs->minsync = ~0ULL;
	cs->minmatmul = ~0ULL;
	for(b = 0; b < nbars; b++)
		cs->barmin[b] = ~0ULL;

	for(i = 0; i < nactive; i++){
		ThreadMetric *m = &pool.metrics[i];
		cs->totattndot += m->cyclesattndot;
		cs->totattnsm  += m->cyclesattnsm;
		cs->totattnacc += m->cyclesattnacc;
		cs->totsyncgpu += m->syncgpu;
		cs->totcycles += m->cyclesq + m->cyclesk + m->cyclesv + m->cycleswo +
			m->cyclesrouter + m->cyclesswiglu + m->cyclesw2 + m->cyclescls +
			m->cyclesgdnproj + m->cyclesgdnconv + m->cyclesgdnrec + m->cyclesgdnout +
			m->cyclesattn + m->cyclesropenorm + m->cyclesact + m->cyclesres +
			m->cyclesnorm + m->cyclesgpu + m->syncgpu;

		vals[0]  = m->syncnormred;
		vals[1]  = m->syncnorm;
		vals[2]  = m->syncproj;
		vals[3]  = m->syncropenorm;
		vals[4]  = m->syncattncore;
		vals[5]  = m->syncrouter;
		vals[6]  = m->syncswiglu;
		vals[7]  = m->syncffn;
		vals[8]  = m->synccls;
		vals[9]  = m->syncgdnproj;
		vals[10] = m->syncgdnconv;
		vals[11] = m->syncgdnrec;

		tsync = 0;
		for(b = 0; b < nbars; b++){
			cs->barsum[b] += vals[b];
			tsync += vals[b];
			if(vals[b] < cs->barmin[b]) cs->barmin[b] = vals[b];
			if(vals[b] > cs->barmax[b]) cs->barmax[b] = vals[b];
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
	double normms = (double)pool.wall.norm / 1e6;
	double qkvms = (double)pool.wall.qkv / 1e6;
	double ropenormms = (double)pool.wall.ropenorm / 1e6;
	double attnsyncms = (double)pool.wall.attnsync / 1e6;
	double attnms = (double)(pool.wall.attn - pool.wall.attnsync) / 1e6;
	double woms = (double)pool.wall.wo / 1e6;
	double gdnprojms = (double)pool.wall.gdn_proj / 1e6;
	double gdnconvms = (double)pool.wall.gdn_conv / 1e6;
	double gdnrecms = (double)pool.wall.gdn_rec / 1e6;
	double gdnoutms = (double)pool.wall.gdn_out / 1e6;
	double routerms = (double)pool.wall.router / 1e6;
	double w13ms = (double)pool.wall.w13 / 1e6;
	double w2ms = (double)pool.wall.w2 / 1e6;
	double mtpfcms = (double)pool.wall.mtp_fc / 1e6;
	double clsms = (double)pool.wall.cls / 1e6;
	double matmulms = qkvms + woms + gdnprojms + gdnoutms + routerms + w13ms + w2ms + mtpfcms + clsms;
	double dotms = 0.0, smms = 0.0, accms = 0.0;

	if(cs->totattndot + cs->totattnsm + cs->totattnacc > 0){
		double attsum = (double)(cs->totattndot + cs->totattnsm + cs->totattnacc);
		dotms = attnms * ((double)cs->totattndot / attsum);
		smms  = attnms * ((double)cs->totattnsm  / attsum);
		accms = attnms * ((double)cs->totattnacc / attsum);
	}

	p = fmtphaserow(p, e, "RMSNorm", normms, ngen, genms, phasebw(pool.wall.bytes_norm, normms), 1);
	p = fmtphaserow(p, e, "QKV Proj (Wq/Wk/Wv)", qkvms, ngen, genms, phasebw(pool.wall.bytes_qkv, qkvms), 1);
	p = fmtphaserow(p, e, "RoPE & Head Norm/Bias", ropenormms, ngen, genms, phasebw(pool.wall.bytes_ropenorm, ropenormms), 1);
	p = fmtphaserow(p, e, "AttnCore", attnms, ngen, genms, phasebw(pool.wall.bytes_attn, attnms), 1);
	p = fmtphaserow(p, e, "AttnSync", attnsyncms, ngen, genms, 0.0, 0);
	p = fmtphaserow(p, e, "Wo+Res", woms, ngen, genms, phasebw(pool.wall.bytes_wo, woms), 1);
	if(model->linear_conv_dim > 0){
		p = fmtphaserow(p, e, "GDN Proj (QKVZBA)", gdnprojms, ngen, genms, phasebw(pool.wall.bytes_gdn_proj, gdnprojms), 1);
		p = fmtphaserow(p, e, "GDN Conv1d+SiLU", gdnconvms, ngen, genms, phasebw(pool.wall.bytes_gdn_conv + pool.wall.bytes_gdn_conv_state, gdnconvms), 1);
		p = fmtphaserow(p, e, "GDN Recurrence+Norm", gdnrecms, ngen, genms, phasebw(pool.wall.bytes_gdn_rec + pool.wall.bytes_gdn_rec_state, gdnrecms), 1);
		p = fmtphaserow(p, e, "GDN Out+Res", gdnoutms, ngen, genms, phasebw(pool.wall.bytes_gdn_out, gdnoutms), 1);
	}
	if(routerbytes > 0)
		p = fmtphaserow(p, e, "MoE Router", routerms, ngen, genms, phasebw(pool.wall.bytes_router, routerms), 1);
	p = fmtphaserow(p, e, "W13+SwiGLU", w13ms, ngen, genms, phasebw(pool.wall.bytes_w13, w13ms), 1);
	p = fmtphaserow(p, e, "W2+Res", w2ms, ngen, genms, phasebw(pool.wall.bytes_w2, w2ms), 1);
	if(mtpfcms > 0.0)
		p = fmtphaserow(p, e, "MTP FC Proj", mtpfcms, ngen, genms, phasebw(pool.wall.bytes_mtp_fc, mtpfcms), 1);
	p = fmtphaserow(p, e, "Wcls (Logits)", clsms, ngen, genms, phasebw(pool.wall.bytes_cls, clsms), 1);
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
	double normms = (double)pool.wall.norm / 1e6;
	double gpuattnms = (double)pool.wall.gpuattn / 1e6;
	double gpugdnms = (double)pool.wall.gpugdn / 1e6;
	double routerms = (double)pool.wall.router / 1e6;
	double w13ms = (double)pool.wall.w13 / 1e6;
	double w2ms = (double)pool.wall.w2 / 1e6;
	double gpumtpfcms = (double)pool.wall.gpumtpfc / 1e6;
	double mtpfcms = (double)pool.wall.mtp_fc / 1e6;
	double gpuclsms = (double)pool.wall.gpucls / 1e6;
	double clsms = (double)pool.wall.cls / 1e6;

	if(normms > 0.0)
		p = fmtphaserow(p, e, "RMSNorm (CPU)", normms, ngen, genms, phasebw(pool.wall.bytes_norm, normms), 1);
	if(gpuattnms > 0.0)
		p = fmtphaserow(p, e, "GPU Attn Spine", gpuattnms, ngen, genms, phasebw(pool.wall.bytesgpuattn + pool.wall.bytesgpukv, gpuattnms), 1);
	if(gpugdnms > 0.0)
		p = fmtphaserow(p, e, "GPU GDN Spine", gpugdnms, ngen, genms, phasebw(pool.wall.bytesgpugdn + pool.wall.bytesgpugdnstate, gpugdnms), 1);
	if(routerbytes > 0)
		p = fmtphaserow(p, e, "MoE Router (CPU)", routerms, ngen, genms, phasebw(pool.wall.bytes_router, routerms), 1);
	p = fmtphaserow(p, e, "W13+SwiGLU (CPU)", w13ms, ngen, genms, phasebw(pool.wall.bytes_w13, w13ms), 1);
	p = fmtphaserow(p, e, "W2+Res (CPU)", w2ms, ngen, genms, phasebw(pool.wall.bytes_w2, w2ms), 1);
	if(gpumtpfcms > 0.0)
		p = fmtphaserow(p, e, "GPU MTP FC", gpumtpfcms, ngen, genms, phasebw(pool.wall.bytesgpumtpfc, gpumtpfcms), 1);
	else if(mtpfcms > 0.0)
		p = fmtphaserow(p, e, "MTP FC Proj (CPU)", mtpfcms, ngen, genms, phasebw(pool.wall.bytes_mtp_fc, mtpfcms), 1);
	if(gpuclsms > 0.0)
		p = fmtphaserow(p, e, "GPU Final+Wcls", gpuclsms, ngen, genms, phasebw(pool.wall.bytesgpucls, gpuclsms), 1);
	else if(clsms > 0.0)
		p = fmtphaserow(p, e, "Wcls (CPU)", clsms, ngen, genms, phasebw(pool.wall.bytes_cls, clsms), 1);
	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = fmtphaserow(p, e, "Total GPU Phases", gpuwallms, ngen, genms, phasebw(gpuvrambytes + gpustatebytes, gpuwallms), 1);
	p = fmtphaserow(p, e, "Total CPU Phases", cpuwallms, ngen, genms, phasebw(cpuweightbytes, cpuwallms), 1);
	p = fmtphaserow(p, e, "Total Phased Wall", phasewallms, ngen, genms, bwoverall, 1);
	return p;
}

static char*
fmtbarriers(char *p, char *e, CycleSummary *cs, int nactive, int nbars, int hasgpu, double genms)
{
	static char *barnames[12] = {
		"Sync Post-NormReduct",
		"Sync Post-RMSNorm   ",
		"Sync Post-QKV Proj  ",
		"Sync Post-RoPE/Norm ",
		"Sync Post-AttnCore  ",
		"Sync Post-MoE Router",
		"Sync Post-SwiGLU    ",
		"Sync Post-FFN       ",
		"Sync Post-Wcls Logit",
		"Sync Post-GDN Proj  ",
		"Sync Post-GDN Conv  ",
		"Sync Post-GDN Rec   "
	};
	double perthread = (double)(cs->totcycles / nactive);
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
			barnames[b], bms, 100.0 * (double)cs->barsum[b] / (double)cs->totcycles,
			bminms, bmaxms, bskew);
	}
	if(cs->totsyncgpu > 0 && nactive > 1){
		uvlong gmin = ~0ULL, gmax = 0, v;
		double gms, gminms, gmaxms;
		for(i = 1; i < nactive; i++){
			v = pool.metrics[i].syncgpu;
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
fmtskew(char *p, char *e, CycleSummary *cs, int nactive, double genms)
{
	double perthread = (double)(cs->totcycles / nactive);
	double avgmatmulms = genms * ((double)cs->totcpumatmul / (double)cs->totcycles);
	double syncms = genms * ((double)cs->totsync / (double)cs->totcycles);
	double minmatmulms = genms * ((double)cs->minmatmul / perthread);
	double maxmatmulms = genms * ((double)cs->maxmatmul / perthread);
	double deltamatmulms = maxmatmulms - minmatmulms;
	double skewmatmul = (avgmatmulms > 0.0) ? (100.0 * deltamatmulms / avgmatmulms) : 0.0;
	double minsyncms = genms * ((double)cs->minsync / perthread);
	double maxsyncms = genms * ((double)cs->maxsync / perthread);
	double deltasyncms = maxsyncms - minsyncms;
	double skewsync = (syncms > 0.0) ? (100.0 * deltasyncms / syncms) : 0.0;
	int i;

	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = seprint(p, e, "THREAD EXECUTION SKEW ANALYSIS (%d threads):\n", nactive);
	p = seprint(p, e, "  MatMul Work Skew : min %6.2f ms | max %6.2f ms | delta %6.2f ms (%5.1f%% skew)\n",
		minmatmulms, maxmatmulms, deltamatmulms, skewmatmul);
	p = seprint(p, e, "  Sync Wait Skew   : min %6.2f ms | max %6.2f ms | delta %6.2f ms (%5.1f%% skew)\n",
		minsyncms, maxsyncms, deltasyncms, skewsync);
	p = seprint(p, e, "  Per-Thread MatMul Work (ms):\n   ");
	for(i = 0; i < nactive; i++){
		p = seprint(p, e, " T%02d:%6.1f", i, genms * ((double)threadmatmulcycles(&pool.metrics[i]) / perthread));
		if((i % 8) == 7) p = seprint(p, e, "\n   ");
	}
	p = seprint(p, e, "\n  Per-Thread Sync Wait (ms):\n   ");
	for(i = 0; i < nactive; i++){
		p = seprint(p, e, " T%02d:%6.1f", i, genms * ((double)threadsynccycles(&pool.metrics[i]) / perthread));
		if((i % 8) == 7) p = seprint(p, e, "\n   ");
	}
	return seprint(p, e, "\n=========================================================================\n");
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

int
metricsformat(char *buf, int cap, AI *model, AISession *session, vlong nprefill, vlong ngen, vlong starttime, vlong prefilltime, vlong endtime, int cachehit)
{
	CycleSummary cs;
	double prefillsec, prefilltps, gensec, genms, mspertok, tps;
	double gpuwallms, cpuwallms, phasewallms, embedms, statebytes, bwoverall;
	vlong matmulbytes, otherbytes, totalbytes, routerbytes;
	vlong cpuweightbytes, gpuvrambytes, gpustatebytes, gpusharedbytes;
	int nbars, nactive, hasgpu;
	char *p, *e;

	assert(buf != nil && cap > 0 && model != nil && session != nil);
	p = buf;
	e = buf + cap;

	prefillsec = (double)(prefilltime - starttime) / 1e9;
	prefilltps = (prefillsec > 0.0 && nprefill > 0) ? ((double)nprefill / prefillsec) : 0.0;
	gensec = (double)(endtime - prefilltime) / 1e9;
	genms = gensec * 1000.0;
	mspertok = (ngen > 0) ? (genms / (double)ngen) : 0.0;
	tps = (gensec > 0.0 && ngen > 0) ? ((double)ngen / gensec) : 0.0;

	if(ngen <= 0){
		p = seprint(p, e, "Prefill Wall Time             : %10.3f s (%lld tokens, %.2f tok/s%s)\n",
			prefillsec, nprefill, prefilltps, cachehit ? ", cache hit" : "");
		p = seprint(p, e, "Generation Throughput         : %10.2f tok/s (0 tokens)\n", 0.0);
		return (int)(p - buf);
	}

	nbars = (model->linear_conv_dim > 0) ? 12 : 9;
	nactive = pool.nactive > 0 ? pool.nactive : 1;
	metricsweightbytes(model, ngen, &matmulbytes, &otherbytes, &routerbytes);
	totalbytes = matmulbytes + otherbytes;
	metricscollect(&cs, nactive, nbars);

	embedms = (double)pool.wall.embed / 1e6;
	gpuwallms = (double)(pool.wall.gpuattn + pool.wall.gpugdn + pool.wall.gpucls + pool.wall.gpumtpfc) / 1e6;
	cpuwallms = (double)(pool.wall.embed + pool.wall.norm + pool.wall.qkv + pool.wall.ropenorm +
		pool.wall.attn + pool.wall.wo + pool.wall.gdn_proj + pool.wall.gdn_conv +
		pool.wall.gdn_rec + pool.wall.gdn_out + pool.wall.router + pool.wall.w13 +
		pool.wall.w2 + pool.wall.mtp_fc + pool.wall.cls) / 1e6;
	hasgpu = (gpuwallms > 0.0);
	phasewallms = cpuwallms + gpuwallms;

	gpustatebytes = pool.wall.bytesgpukv + pool.wall.bytesgpugdnstate;
	statebytes = (double)(pool.wall.bytes_attn + pool.wall.bytes_gdn_conv_state +
		pool.wall.bytes_gdn_rec_state + gpustatebytes);
	bwoverall = (gensec > 0.0) ? ((((double)totalbytes + statebytes) / 1e9) / gensec) : 0.0;
	gpusharedbytes = pool.wall.bytesgpushared;
	gpuvrambytes = pool.wall.bytesgpuattn + pool.wall.bytesgpugdn + pool.wall.bytesgpucls + pool.wall.bytesgpumtpfc;
	cpuweightbytes = totalbytes - gpuvrambytes - gpusharedbytes;
	if(cpuweightbytes < 0)
		cpuweightbytes = 0;

	p = seprint(p, e, "\n================ WALL-CLOCK TIMING & BANDWIDTH BREAKDOWN ================\n");
	p = seprint(p, e, "Prefill Wall Time             : %10.3f s (%lld tokens, %.2f tok/s%s)\n",
		prefillsec, nprefill, prefilltps, cachehit ? ", cache hit" : "");
	p = seprint(p, e, "Total Generation Wall Time    : %10.2f ms (%.2f ms/token)\n", genms, mspertok);
	p = seprint(p, e, "Generation Throughput         : %10.2f tok/s (%lld tokens)\n", tps, ngen);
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
	p = fmtphaserow(p, e, "Embed", embedms, ngen, genms, phasebw(pool.wall.bytes_embed, embedms), 1);
	if(!hasgpu)
		p = fmtcpuphases(p, e, model, &cs, ngen, genms, matmulbytes, routerbytes, phasewallms, bwoverall);
	else
		p = fmtgpuphases(p, e, ngen, genms, routerbytes, gpuwallms, cpuwallms, phasewallms, gpuvrambytes, gpustatebytes, cpuweightbytes, bwoverall);
	p = fmtbarriers(p, e, &cs, nactive, nbars, hasgpu, genms);
	p = fmtskew(p, e, &cs, nactive, genms);
	p = fmtmtp(p, e, session);
	return (int)(p - buf);
}

int
metricsformatline(char *buf, int cap, int sid, int turn, vlong tsns, AI *model, AISession *session, vlong nprefill, vlong ngen, vlong starttime, vlong prefilltime, vlong endtime, int cachehit)
{
	vlong matmulweightbytes, otherweightbytes, totalweightbytes, routerbytes;
	double prefillsec, prefilltps, gensec, genms, tps, statebytes, bwoverall, mtppct;
	char *p, *e;

	assert(buf != nil && cap > 0 && model != nil && session != nil);
	p = buf;
	e = buf + cap;

	prefillsec = (double)(prefilltime - starttime) / 1e9;
	prefilltps = (prefillsec > 0.0 && nprefill > 0) ? ((double)nprefill / prefillsec) : 0.0;
	gensec = (double)(endtime - prefilltime) / 1e9;
	genms = gensec * 1000.0;
	tps = (gensec > 0.0 && ngen > 0) ? ((double)ngen / gensec) : 0.0;

	if(ngen > 0){
		metricsweightbytes(model, ngen, &matmulweightbytes, &otherweightbytes, &routerbytes);
		totalweightbytes = matmulweightbytes + otherweightbytes;
		statebytes = (double)(pool.wall.bytes_attn + pool.wall.bytes_gdn_conv_state + pool.wall.bytes_gdn_rec_state +
			pool.wall.bytesgpukv + pool.wall.bytesgpugdnstate);
		bwoverall = (gensec > 0.0) ? ((((double)totalweightbytes + statebytes) / 1e9) / gensec) : 0.0;
	} else {
		bwoverall = 0.0;
	}
	mtppct = (session->mtp_drafted > 0) ? (100.0 * (double)session->mtp_accepted / (double)session->mtp_drafted) : 0.0;

	p = seprint(p, e,
		"ts=%lld.%03lld sid=%d turn=%d pos=%ud cache=%d prefill_tok=%lld prefill_s=%.3f prefill_tps=%.2f gen_tok=%lld gen_ms=%.2f gen_tps=%.2f bw_gbs=%.2f mtp_k=%d mtp_acc=%lld/%lld mtp_pct=%.1f\n",
		tsns / 1000000000LL, (tsns % 1000000000LL) / 1000000LL,
		sid, turn, session->pos, cachehit ? 1 : 0,
		nprefill, prefillsec, prefilltps,
		ngen, genms, tps, bwoverall,
		session->mtp_k, session->mtp_accepted, session->mtp_drafted, mtppct);
	return (int)(p - buf);
}
