#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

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
	vlong embedbytes = 0, normbytes = 0, qbytes = 0, kbytes = 0, vbytes = 0, wobytes = 0, ropenormbytes = 0;
	vlong routerbytes = 0, swiglubytes = 0, w2bytes = 0, sharedw13bytes = 0, sharedw2bytes = 0, clsbytes;
	vlong gdnprojbytes = 0, gdnconvbytes = 0, gdnrecbytes = 0, gdnoutbytes = 0;
	vlong matmulweightbytes, otherweightbytes, l;
	LayerWeights *lw;

	for(l = 0; l < model->nlayers; l++){
		lw = &model->layers[l];
		if(lw->rmsattweight.data != nil)
			normbytes += tensorbytes(lw->rmsattweight.kind, lw->rmsattweight.rows, lw->rmsattweight.cols);
		if(lw->rmsffnweight.data != nil)
			normbytes += tensorbytes(lw->rmsffnweight.kind, lw->rmsffnweight.rows, lw->rmsffnweight.cols);
		if(model->layer_types[l] == LAYER_LINEAR_ATTN){
			gdnprojbytes += tensorbytes(lw->in_proj_qkv.kind, lw->in_proj_qkv.rows, lw->in_proj_qkv.cols);
			gdnprojbytes += tensorbytes(lw->in_proj_z.kind, lw->in_proj_z.rows, lw->in_proj_z.cols);
			gdnprojbytes += tensorbytes(lw->in_proj_b.kind, lw->in_proj_b.rows, lw->in_proj_b.cols);
			gdnprojbytes += tensorbytes(lw->in_proj_a.kind, lw->in_proj_a.rows, lw->in_proj_a.cols);
			if(lw->conv1d_w.data != nil)
				gdnconvbytes += tensorbytes(lw->conv1d_w.kind, lw->conv1d_w.rows, lw->conv1d_w.cols);
			if(lw->dt_bias.data != nil)
				gdnrecbytes += tensorbytes(lw->dt_bias.kind, lw->dt_bias.rows, lw->dt_bias.cols);
			if(lw->A_log.data != nil)
				gdnrecbytes += tensorbytes(lw->A_log.kind, lw->A_log.rows, lw->A_log.cols);
			if(lw->lin_norm.data != nil)
				gdnrecbytes += tensorbytes(lw->lin_norm.kind, lw->lin_norm.rows, lw->lin_norm.cols);
			gdnoutbytes += tensorbytes(lw->out_proj.kind, lw->out_proj.rows, lw->out_proj.cols);
		} else {
			qbytes += tensorbytes(lw->wq.kind, lw->wq.rows, lw->wq.cols);
			kbytes += tensorbytes(lw->wk.kind, lw->wk.rows, lw->wk.cols);
			vbytes += tensorbytes(lw->wv.kind, lw->wv.rows, lw->wv.cols);
			wobytes += tensorbytes(lw->wo.kind, lw->wo.rows, lw->wo.cols);
			ropenormbytes += (vlong)model->ropedim * sizeof(float);
			if(lw->q_norm.data != nil)
				ropenormbytes += tensorbytes(lw->q_norm.kind, lw->q_norm.rows, lw->q_norm.cols);
			if(lw->k_norm.data != nil)
				ropenormbytes += tensorbytes(lw->k_norm.kind, lw->k_norm.rows, lw->k_norm.cols);
			if(lw->bq.data != nil)
				ropenormbytes += tensorbytes(lw->bq.kind, lw->bq.rows, lw->bq.cols);
			if(lw->bk.data != nil)
				ropenormbytes += tensorbytes(lw->bk.kind, lw->bk.rows, lw->bk.cols);
			if(lw->bv.data != nil)
				ropenormbytes += tensorbytes(lw->bv.kind, lw->bv.rows, lw->bv.cols);
		}
		if(lw->is_moe){
			routerbytes += tensorbytes(lw->gate.kind, lw->gate.rows, lw->gate.cols);
			swiglubytes += model->nexperts_used * (tensorbytes(lw->ew1[0].kind, lw->ew1[0].rows, lw->ew1[0].cols) + tensorbytes(lw->ew3[0].kind, lw->ew3[0].rows, lw->ew3[0].cols));
			w2bytes += model->nexperts_used * tensorbytes(lw->ew2[0].kind, lw->ew2[0].rows, lw->ew2[0].cols);
			if(lw->sharedw1.data != nil)
				sharedw13bytes += tensorbytes(lw->sharedw1.kind, lw->sharedw1.rows, lw->sharedw1.cols) + tensorbytes(lw->sharedw3.kind, lw->sharedw3.rows, lw->sharedw3.cols);
			if(lw->shared_gate.data != nil)
				sharedw13bytes += tensorbytes(lw->shared_gate.kind, lw->shared_gate.rows, lw->shared_gate.cols);
			if(lw->shared_w2.data != nil)
				sharedw2bytes += tensorbytes(lw->shared_w2.kind, lw->shared_w2.rows, lw->shared_w2.cols);
		} else {
			swiglubytes += tensorbytes(lw->w1.kind, lw->w1.rows, lw->w1.cols) + tensorbytes(lw->w3.kind, lw->w3.rows, lw->w3.cols);
			w2bytes += tensorbytes(lw->w2.kind, lw->w2.rows, lw->w2.cols);
		}
	}
	if(model->rmsfinalweight.data != nil)
		normbytes += tensorbytes(model->rmsfinalweight.kind, model->rmsfinalweight.rows, model->rmsfinalweight.cols);
	if(model->tokenembeddingtable.data != nil)
		embedbytes = tensorbytes(model->tokenembeddingtable.kind, 1, model->dmodel);
	clsbytes = tensorbytes(model->wcls.kind, model->wcls.rows, model->wcls.cols);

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
		otherweightbytes = (embedbytes + normbytes + ropenormbytes + gdnconvbytes + gdnrecbytes) * ngen;

	*matmulout = matmulweightbytes;
	*otherout = otherweightbytes;
	*routerout = routerbytes;
}

int
metricsformat(char *buf, int cap, AI *model, AISession *session, vlong nprefill, vlong ngen, vlong starttime, vlong prefilltime, vlong endtime, int cachehit)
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
	uvlong totq = 0, totk = 0, totv = 0, totwo = 0, totrouter = 0, totswiglu = 0, totw2 = 0, totcls = 0;
	uvlong totgdnproj = 0, totgdnconv = 0, totgdnrec = 0, totgdnout = 0;
	uvlong totattn = 0, totattnacc = 0, totattndot = 0, totattnsm = 0, totropenorm = 0, totact = 0, totres = 0, totnorm = 0, totsync = 0;
	uvlong totgpu = 0, totsyncgpu = 0, totcpumatmul = 0, totcycles;
	uvlong barsum[12] = {0}, barmin[12], barmax[12] = {0};
	uvlong minsync, maxsync, minmatmul, maxmatmul;
	uvlong tmatmul, tsync, vals[12];
	double prefillsec, prefilltps, gensec, genms, mspertok, tps;
	double normms, qkvms, ropenormms, attnms, attnsyncms, woms, routerms, w13ms, w2ms, mtpfcms, clsms, matmulms, phasewallms;
	double embedms, gdnprojms, gdnconvms, gdnrecms, gdnoutms;
	double gpuattnms, gpugdnms, gpuclsms, gpumtpfcms, gpuwallms, cpuwallms;
	double dotms, smms, accms, syncms, avgmatmulms, bwoverall;
	double minsyncms, maxsyncms, deltasyncms, skewsync;
	double minmatmulms, maxmatmulms, deltamatmulms, skewmatmul;
	vlong matmulweightbytes, otherweightbytes, totalweightbytes, routerbytes;
	vlong cpuweightbytes, gpuvramweightbytes, gpustatebytes, gpusharedbytes;
	double kvbytes, statebytes;
	int i, b, d, nbars, nactive, hasgpu;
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
	metricsweightbytes(model, ngen, &matmulweightbytes, &otherweightbytes, &routerbytes);
	totalweightbytes = matmulweightbytes + otherweightbytes;

	minsync = ~0ULL; maxsync = 0;
	minmatmul = ~0ULL; maxmatmul = 0;
	for(b = 0; b < nbars; b++)
		barmin[b] = ~0ULL;

	for(i = 0; i < nactive; i++){
		ThreadMetric *m = &pool.metrics[i];
		totq        += m->cyclesq;
		totk        += m->cyclesk;
		totv        += m->cyclesv;
		totwo       += m->cycleswo;
		totrouter   += m->cyclesrouter;
		totswiglu   += m->cyclesswiglu;
		totw2       += m->cyclesw2;
		totcls      += m->cyclescls;
		totgdnproj  += m->cyclesgdnproj;
		totgdnconv  += m->cyclesgdnconv;
		totgdnrec   += m->cyclesgdnrec;
		totgdnout   += m->cyclesgdnout;
		totattn     += m->cyclesattn;
		totattndot  += m->cyclesattndot;
		totattnsm   += m->cyclesattnsm;
		totattnacc  += m->cyclesattnacc;
		totropenorm += m->cyclesropenorm;
		totact      += m->cyclesact;
		totres      += m->cyclesres;
		totnorm     += m->cyclesnorm;
		totgpu      += m->cyclesgpu;
		totsyncgpu  += m->syncgpu;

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
			barsum[b] += vals[b];
			tsync += vals[b];
			if(vals[b] < barmin[b]) barmin[b] = vals[b];
			if(vals[b] > barmax[b]) barmax[b] = vals[b];
		}
		totsync += tsync;

		tmatmul = threadmatmulcycles(m);
		totcpumatmul += tmatmul;
		if(tmatmul < minmatmul) minmatmul = tmatmul;
		if(tmatmul > maxmatmul) maxmatmul = tmatmul;
		if(tsync < minsync) minsync = tsync;
		if(tsync > maxsync) maxsync = tsync;
	}

	totcycles = totq + totk + totv + totwo + totrouter + totswiglu + totw2 + totcls +
		totgdnproj + totgdnconv + totgdnrec + totgdnout +
		totattn + totropenorm + totact + totres + totnorm + totsync + totgpu + totsyncgpu;
	if(totcycles == 0)
		totcycles = 1;

	normms     = (double)pool.wall.norm / 1e6;
	qkvms      = (double)pool.wall.qkv / 1e6;
	ropenormms = (double)pool.wall.ropenorm / 1e6;
	attnsyncms = (double)pool.wall.attnsync / 1e6;
	attnms     = (double)(pool.wall.attn - pool.wall.attnsync) / 1e6;
	woms       = (double)pool.wall.wo / 1e6;
	gdnprojms  = (double)pool.wall.gdn_proj / 1e6;
	gdnconvms  = (double)pool.wall.gdn_conv / 1e6;
	gdnrecms   = (double)pool.wall.gdn_rec / 1e6;
	gdnoutms   = (double)pool.wall.gdn_out / 1e6;
	routerms   = (double)pool.wall.router / 1e6;
	w13ms      = (double)pool.wall.w13 / 1e6;
	w2ms       = (double)pool.wall.w2 / 1e6;
	clsms      = (double)pool.wall.cls / 1e6;
	embedms    = (double)pool.wall.embed / 1e6;
	mtpfcms    = (double)pool.wall.mtp_fc / 1e6;
	gpuattnms  = (double)pool.wall.gpuattn / 1e6;
	gpugdnms   = (double)pool.wall.gpugdn / 1e6;
	gpuclsms   = (double)pool.wall.gpucls / 1e6;
	gpumtpfcms = (double)pool.wall.gpumtpfc / 1e6;
	gpuwallms  = gpuattnms + gpugdnms + gpuclsms + gpumtpfcms;
	cpuwallms  = embedms + normms + qkvms + ropenormms + attnms + attnsyncms + woms +
	             gdnprojms + gdnconvms + gdnrecms + gdnoutms +
	             routerms + w13ms + w2ms + mtpfcms + clsms;
	hasgpu     = (gpuwallms > 0.0);
	matmulms   = qkvms + woms + gdnprojms + gdnoutms + routerms + w13ms + w2ms + mtpfcms + clsms;
	phasewallms = cpuwallms + gpuwallms;

	if(totattndot + totattnsm + totattnacc > 0){
		double attsum = (double)(totattndot + totattnsm + totattnacc);
		dotms = attnms * ((double)totattndot / attsum);
		smms  = attnms * ((double)totattnsm  / attsum);
		accms = attnms * ((double)totattnacc / attsum);
	} else {
		dotms = smms = accms = 0.0;
	}
	syncms      = genms * ((double)totsync / (double)totcycles);
	avgmatmulms = genms * ((double)totcpumatmul / (double)totcycles);
	kvbytes     = (double)(pool.wall.bytes_attn + pool.wall.bytesgpukv);
	gpustatebytes = pool.wall.bytesgpukv + pool.wall.bytesgpugdnstate;
	statebytes  = kvbytes + (double)(pool.wall.bytes_gdn_conv_state + pool.wall.bytes_gdn_rec_state + pool.wall.bytesgpugdnstate);
	bwoverall   = (gensec > 0.0) ? ((((double)totalweightbytes + statebytes) / 1e9) / gensec) : 0.0;

	gpusharedbytes = pool.wall.bytesgpushared;
	gpuvramweightbytes = pool.wall.bytesgpuattn + pool.wall.bytesgpugdn + pool.wall.bytesgpucls + pool.wall.bytesgpumtpfc;
	cpuweightbytes = totalweightbytes - gpuvramweightbytes - gpusharedbytes;
	if(cpuweightbytes < 0)
		cpuweightbytes = 0;

	minmatmulms   = genms * ((double)minmatmul / (double)(totcycles / nactive));
	maxmatmulms   = genms * ((double)maxmatmul / (double)(totcycles / nactive));
	deltamatmulms = maxmatmulms - minmatmulms;
	skewmatmul    = (avgmatmulms > 0.0) ? (100.0 * deltamatmulms / avgmatmulms) : 0.0;

	minsyncms   = genms * ((double)minsync / (double)(totcycles / nactive));
	maxsyncms   = genms * ((double)maxsync / (double)(totcycles / nactive));
	deltasyncms = maxsyncms - minsyncms;
	skewsync    = (syncms > 0.0) ? (100.0 * deltasyncms / syncms) : 0.0;

	p = seprint(p, e, "\n================ WALL-CLOCK TIMING & BANDWIDTH BREAKDOWN ================\n");
	p = seprint(p, e, "Prefill Wall Time             : %10.3f s (%lld tokens, %.2f tok/s%s)\n",
		prefillsec, nprefill, prefilltps, cachehit ? ", cache hit" : "");
	p = seprint(p, e, "Total Generation Wall Time    : %10.2f ms (%.2f ms/token)\n", genms, mspertok);
	p = seprint(p, e, "Generation Throughput         : %10.2f tok/s (%lld tokens)\n", tps, ngen);
	p = seprint(p, e, "Effective Memory Bandwidth    : %10.2f GB/s (Weights: %.2f GB, KV/State: %.2f MB)\n",
		bwoverall, (double)totalweightbytes / 1e9, statebytes / 1e6);
	if(hasgpu){
		p = seprint(p, e, "  CPU Phases (Host RAM)       : %10.2f GB/s (Weights: %.2f GB in %.2f ms)\n",
			phasebw(cpuweightbytes, cpuwallms), (double)cpuweightbytes / 1e9, cpuwallms);
		p = seprint(p, e, "  GPU Phases (VRAM)           : %10.2f GB/s (Weights: %.2f GB, KV/State: %.2f MB in %.2f ms; +%.2f GB Shared overlapped)\n",
			phasebw(gpuvramweightbytes + gpustatebytes, gpuwallms),
			(double)gpuvramweightbytes / 1e9, (double)gpustatebytes / 1e6, gpuwallms,
			(double)gpusharedbytes / 1e9);
	}
	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = seprint(p, e, "Phase (Thread-0 Wall)    Total (ms)   ms/token     %% Wall     BW (GB/s)\n");
	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = fmtphaserow(p, e, "Embed", embedms, ngen, genms, phasebw(pool.wall.bytes_embed, embedms), 1);
	if(!hasgpu){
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
		p = fmtphaserow(p, e, "Total MatMul Phases", matmulms, ngen, genms, phasebw(matmulweightbytes, matmulms), 1);
		p = fmtphaserow(p, e, "Total Phased Wall", phasewallms, ngen, genms, bwoverall, 1);
		p = seprint(p, e, "-------------------------------------------------------------------------\n");
		p = seprint(p, e, "Attention BREAKDOWN\n");
		p = seprint(p, e, "Dot                    : %10.2f  %9.3f   %8.2f%%        -      %14llud\n",
			dotms, dotms / (double)ngen, 100.0 * dotms / genms, totattndot);
		p = seprint(p, e, "Softmax                : %10.2f  %9.3f   %8.2f%%        -      %14llud\n",
			smms, smms / (double)ngen, 100.0 * smms / genms, totattnsm);
		p = seprint(p, e, "Acc                    : %10.2f  %9.3f   %8.2f%%        -      %14llud\n",
			accms, accms / (double)ngen, 100.0 * accms / genms, totattnacc);
	} else {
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
		p = fmtphaserow(p, e, "Total GPU Phases", gpuwallms, ngen, genms, phasebw(gpuvramweightbytes + gpustatebytes, gpuwallms), 1);
		p = fmtphaserow(p, e, "Total CPU Phases", cpuwallms, ngen, genms, phasebw(cpuweightbytes, cpuwallms), 1);
		p = fmtphaserow(p, e, "Total Phased Wall", phasewallms, ngen, genms, bwoverall, 1);
	}
	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = seprint(p, e, "BARRIER SYNCHRONIZATION BREAKDOWN (%d threads):\n", nactive);
	for(b = 0; b < nbars; b++){
		double bms, bminms, bmaxms, bdeltams, bskew;
		if(hasgpu && barsum[b] == 0)
			continue;
		bms      = genms * ((double)barsum[b] / (double)totcycles);
		bminms   = genms * ((double)barmin[b] / (double)(totcycles / nactive));
		bmaxms   = genms * ((double)barmax[b] / (double)(totcycles / nactive));
		bdeltams = bmaxms - bminms;
		bskew    = (bms > 0.0) ? (100.0 * bdeltams / bms) : 0.0;

		p = seprint(p, e, "  %s : %8.2f ms | %5.2f%% Wall | min %6.2f ms | max %6.2f ms | skew %5.1f%%\n",
			barnames[b], bms, 100.0 * (double)barsum[b] / (double)totcycles,
			bminms, bmaxms, bskew);
	}
	if(totsyncgpu > 0 && nactive > 1){
		uvlong gmin = ~0ULL, gmax = 0, v;
		double gms, gminms, gmaxms;
		for(i = 1; i < nactive; i++){
			v = pool.metrics[i].syncgpu;
			if(v < gmin) gmin = v;
			if(v > gmax) gmax = v;
		}
		gms    = genms * ((double)totsyncgpu / (double)(totcycles / nactive)) / (double)(nactive - 1);
		gminms = genms * ((double)gmin / (double)(totcycles / nactive));
		gmaxms = genms * ((double)gmax / (double)(totcycles / nactive));
		p = seprint(p, e, "  %-20s : %8.2f ms | %5.2f%% Wall | min %6.2f ms | max %6.2f ms\n",
			"Wait for GPU", gms, 100.0 * gms / genms, gminms, gmaxms);
	}
	p = seprint(p, e, "-------------------------------------------------------------------------\n");
	p = seprint(p, e, "THREAD EXECUTION SKEW ANALYSIS (%d threads):\n", nactive);
	p = seprint(p, e, "  MatMul Work Skew : min %6.2f ms | max %6.2f ms | delta %6.2f ms (%5.1f%% skew)\n",
		minmatmulms, maxmatmulms, deltamatmulms, skewmatmul);
	p = seprint(p, e, "  Sync Wait Skew   : min %6.2f ms | max %6.2f ms | delta %6.2f ms (%5.1f%% skew)\n",
		minsyncms, maxsyncms, deltasyncms, skewsync);
	p = seprint(p, e, "  Per-Thread MatMul Work (ms):\n   ");
	for(i = 0; i < nactive; i++){
		double tms = genms * ((double)threadmatmulcycles(&pool.metrics[i]) / (double)(totcycles / nactive));
		p = seprint(p, e, " T%02d:%6.1f", i, tms);
		if((i % 8) == 7) p = seprint(p, e, "\n   ");
	}
	p = seprint(p, e, "\n  Per-Thread Sync Wait (ms):\n   ");
	for(i = 0; i < nactive; i++){
		double sms = genms * ((double)threadsynccycles(&pool.metrics[i]) / (double)(totcycles / nactive));
		p = seprint(p, e, " T%02d:%6.1f", i, sms);
		if((i % 8) == 7) p = seprint(p, e, "\n   ");
	}
	p = seprint(p, e, "\n=========================================================================\n");

	if(session->mtp_drafted > 0){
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
		p = seprint(p, e, "]\n");
	}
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
