#include <u.h>
#include <libc.h>
#include <fcall.h>
#include "dat.h"
#include "fns.h"

/*
 * Step 1 CPU reference forward pass for ACHONK (NemoChonk-Nano-95B-A7B-Preview).
 * Formulas match audit/chonk-impl-notes.md (verified against Mistral's vLLM fork).
 * Kept self-contained so existing AQWEN2..4 hot paths are untouched.
 */

static float
bf16f(ushort h)
{
	u32int u = (u32int)h << 16;
	float f;
	memmove(&f, &u, sizeof f);
	return f;
}

static ushort
f16bf(float f)
{
	u32int u;
	memmove(&u, &f, sizeof u);
	u += 0x7FFFu + ((u >> 16) & 1u);
	return (ushort)(u >> 16);
}

static float
chsig(float x)
{
	return 1.0f / (1.0f + expf(-x));
}

static float
chsilu(float x)
{
	return x * chsig(x);
}

static float
chsoftplus(float x)
{
	if(x > 20.0f)
		return x;
	return logf(1.0f + expf(x));
}

static float
chload1(Tensor *t, int i)
{
	if(t->kind == F32)
		return ((float*)t->data)[i];
	if(t->kind == BF16)
		return bf16f(((ushort*)t->data)[i]);
	sysfatal("chonk: unsupported scalar tensor kind %d", t->kind);
	return 0.0f;
}

static void
chgemv(float *out, Tensor *w, float *x)
{
	Tensor xt = tensorvec(x, F32, w->cols);
	Tensor ot = tensorvec(out, F32, w->rows);
	gemv(&ot, w, &xt);
}

static void
chrmsnorm(float *out, float *in, Tensor *w, int n, float eps)
{
	float ss = 0.0f, inv;
	int i;

	for(i = 0; i < n; i++)
		ss += in[i] * in[i];
	inv = 1.0f / sqrtf(ss / (float)n + eps);
	if(w->kind == BF16){
		ushort *wp = (ushort*)w->data;
		for(i = 0; i < n; i++)
			out[i] = in[i] * inv * bf16f(wp[i]);
	} else {
		float *wp = (float*)w->data;
		for(i = 0; i < n; i++)
			out[i] = in[i] * inv * wp[i];
	}
}

static void
chlayernorm(float *out, float *in, Tensor *w, Tensor *b, int n, float eps)
{
	float mean = 0.0f, var = 0.0f, d, inv;
	int i;

	for(i = 0; i < n; i++)
		mean += in[i];
	mean /= (float)n;
	for(i = 0; i < n; i++){
		d = in[i] - mean;
		var += d * d;
	}
	inv = 1.0f / sqrtf(var / (float)n + eps);
	for(i = 0; i < n; i++)
		out[i] = (in[i] - mean) * inv * chload1(w, i) + chload1(b, i);
}

static void
chclampedrelu2(float *x, int n, float clamp)
{
	int i;

	for(i = 0; i < n; i++){
		float c = clamp * tanhf(x[i] / clamp);
		c = bf16f(f16bf(c));	/* torch reference rounding point */
		x[i] = (c > 0.0f) ? c * c : 0.0f;
	}
}

static void
chwrread(float *out, float *streams, Tensor *rlogit, int nres, int d)
{
	float g[8];
	int k, i;

	assert(nres <= nelem(g));
	for(k = 0; k < nres; k++)
		g[k] = chsig(chload1(rlogit, k));
	for(i = 0; i < d; i++){
		float acc = 0.0f;
		for(k = 0; k < nres; k++)
			acc += g[k] * streams[(vlong)k * d + i];
		out[i] = acc;
	}
}

static void
chwrwrite(float *streams, float *u, Tensor *wlogit, Tensor *retlogit, int nres, int d)
{
	int k, i;
	float maxforget = 0.1f;

	for(k = 0; k < nres; k++){
		/* Checkpoint stores retention_logit with forget-gate sign. */
		float g = 1.0f - maxforget * chsig(chload1(retlogit, k));
		float w = 2.0f * chsig(chload1(wlogit, k));
		float *sk = streams + (vlong)k * d;
		for(i = 0; i < d; i++)
			sk[i] = sk[i] * g + w * u[i];
	}
}

static void
chonkstateinit(AISession *s, int needpos)
{
	AI *ai = s->ai;
	int cap, qdim, kdim, vdim, cdim, nfull, ngdp;

	if(s->ch_wrstreams == nil)
		s->ch_wrstreams = calloc((ulong)ai->nresiduals * ai->dmodel, sizeof(float));
	if(s->ch_gdpstate == nil){
		ngdp = ai->ch_ngdp;
		qdim = (int)(ai->gdp_nqkheads * ai->gdp_dk);
		kdim = qdim * (int)ai->gdp_nhouseholder;
		vdim = (int)(ai->gdp_nvheads * ai->gdp_dv * ai->gdp_nhouseholder);
		cdim = qdim + kdim + vdim;
		s->ch_gdpstate = calloc((ulong)ngdp * ai->gdp_nvheads * ai->gdp_dv * ai->gdp_dk, sizeof(float));
		s->ch_gdpconv = calloc((ulong)ngdp * cdim * (ai->gdp_convk - 1), sizeof(float));
	}
	if(needpos > s->ch_capseq){
		cap = s->ch_capseq ? s->ch_capseq : 1024;
		while(cap < needpos)
			cap *= 2;
		nfull = ai->ch_nfull;
		s->ch_kcache = realloc(s->ch_kcache, (ulong)nfull * cap * ai->dhead * sizeof(float));
		s->ch_vcache = realloc(s->ch_vcache, (ulong)nfull * cap * ai->dhead * sizeof(float));
		s->ch_idxcache = realloc(s->ch_idxcache, (ulong)nfull * cap * ai->dsa_dhead * sizeof(float));
		if(s->ch_kcache == nil || s->ch_vcache == nil || s->ch_idxcache == nil)
			sysfatal("chonk: oom growing kv/idx cache to %d", cap);
		s->ch_capseq = cap;
	}
}

void
chonkfree(AISession *s)
{
	if(s == nil)
		return;
	free(s->ch_kcache); s->ch_kcache = nil;
	free(s->ch_vcache); s->ch_vcache = nil;
	free(s->ch_idxcache); s->ch_idxcache = nil;
	free(s->ch_gdpstate); s->ch_gdpstate = nil;
	free(s->ch_gdpconv); s->ch_gdpconv = nil;
	free(s->ch_wrstreams); s->ch_wrstreams = nil;
	s->ch_capseq = 0;
}

static void
chconv1d(float *x, float *cs, Tensor *cw, int dim, int K)
{
	int c, j;
	float w[16];

	assert(K <= nelem(w));
	for(c = 0; c < dim; c++){
		float *st = cs + (vlong)c * (K - 1);
		float acc = 0.0f;
		if(cw->kind == BF16){
			ushort *wp = (ushort*)cw->data + (vlong)c * K;
			for(j = 0; j < K; j++)
				w[j] = bf16f(wp[j]);
		} else {
			float *wp = (float*)cw->data + (vlong)c * K;
			for(j = 0; j < K; j++)
				w[j] = wp[j];
		}
		for(j = 0; j < K - 1; j++)
			acc += st[j] * w[j];
		acc += x[c] * w[K - 1];
		for(j = 0; j < K - 2; j++)
			st[j] = st[j + 1];
		st[K - 2] = x[c];
		x[c] = chsilu(acc);
	}
}

static void
chgdp(AISession *s, AI *ai, LayerWeights *lw, int layer, float *xnorm, float *out)
{
	int gidx = ai->ch_gdpidx[layer];
	int nqk = (int)ai->gdp_nqkheads, nv = (int)ai->gdp_nvheads;
	int dk = (int)ai->gdp_dk, dv = (int)ai->gdp_dv;
	int K = (int)ai->gdp_convk, nh = (int)ai->gdp_nhouseholder;
	int qdim = nqk * dk, kdim = qdim * nh, vdim = nv * dv * nh;
	int odim = nv * dv, cdim = qdim + kdim + vdim;
	float *q, *k, *v, *gate, *decayl, *betal, *y, *cs, *st;
	float qscale = 1.0f / sqrtf((float)dk);
	int h, j, r, c;

	assert(gidx >= 0);
	q = calloc(qdim + kdim + vdim + odim + nv + nv * nh + odim, sizeof(float));
	if(q == nil)
		sysfatal("chonk: oom in gdp");
	k = q + qdim;
	v = k + kdim;
	gate = v + vdim;
	decayl = gate + odim;
	betal = decayl + nv;
	y = betal + nv * nh;

	chgemv(q, &lw->gdp_wq, xnorm);
	chgemv(k, &lw->gdp_wk, xnorm);
	chgemv(v, &lw->gdp_wv, xnorm);
	chgemv(gate, &lw->gdp_wogate, xnorm);
	chgemv(decayl, &lw->gdp_wdecay, xnorm);
	chgemv(betal, &lw->gdp_wbeta, xnorm);

	cs = s->ch_gdpconv + (vlong)gidx * cdim * (K - 1);
	chconv1d(q, cs, &lw->gdp_qconv, qdim, K);
	chconv1d(k, cs + (vlong)qdim * (K - 1), &lw->gdp_kconv, kdim, K);
	chconv1d(v, cs + (vlong)(qdim + kdim) * (K - 1), &lw->gdp_vconv, vdim, K);

	st = s->ch_gdpstate + (vlong)gidx * nv * dv * dk;
	for(h = 0; h < nv; h++){
		float *S = st + (vlong)h * dv * dk;
		float alog = chload1(&lw->gdp_alog, h);
		float dtb = chload1(&lw->gdp_dtbias, h);
		float logdec = -expf(alog) * chsoftplus(decayl[h] + dtb);
		float dec0 = expf(logdec);
		float *qh = q + (vlong)h * dk;
		float qn = 0.0f;
		for(c = 0; c < dk; c++)
			qn += qh[c] * qh[c];
		qn = qscale / sqrtf(qn + 1e-6f);

		for(j = 0; j < nh; j++){
			float *kj = k + ((vlong)h * nh + j) * dk;
			float *vj = v + ((vlong)h * nh + j) * dv;
			float beta = chsig(betal[h * nh + j]);
			float kn = 0.0f;
			for(c = 0; c < dk; c++)
				kn += kj[c] * kj[c];
			kn = 1.0f / sqrtf(kn + 1e-6f);
			if(j == 0){
				for(r = 0; r < dv * dk; r++)
					S[r] *= dec0;
			}
			for(r = 0; r < dv; r++){
				float *Sr = S + (vlong)r * dk;
				float dot = 0.0f, vp;
				for(c = 0; c < dk; c++)
					dot += Sr[c] * (kj[c] * kn);
				vp = vj[r] - dot;
				for(c = 0; c < dk; c++)
					Sr[c] += beta * vp * (kj[c] * kn);
			}
		}
		for(r = 0; r < dv; r++){
			float *Sr = S + (vlong)r * dk;
			float acc = 0.0f;
			for(c = 0; c < dk; c++)
				acc += Sr[c] * (qh[c] * qn);
			y[h * dv + r] = acc;
		}
	}

	/* RMSNormGated: gate-before-norm (norm_before_gate=False), silu gate */
	for(h = 0; h < nv; h++){
		float *yh = y + h * dv;
		float *gh = gate + h * dv;
		float ss = 0.0f, inv;
		for(r = 0; r < dv; r++){
			yh[r] = yh[r] * chsilu(gh[r]);
			ss += yh[r] * yh[r];
		}
		inv = 1.0f / sqrtf(ss / (float)dv + ai->rmsnormε);
		for(r = 0; r < dv; r++)
			yh[r] = yh[r] * inv * chload1(&lw->gdp_onorm, h * dv + r);
	}
	chgemv(out, &lw->gdp_wo, y);
	free(q);
}

static void
chattn(AISession *s, AI *ai, LayerWeights *lw, int layer, int pos, float *xnorm, float *out)
{
	int fidx = ai->ch_fullidx[layer];
	int nh = (int)ai->nheads, hd = (int)ai->dhead;
	int idxh = (int)ai->dsa_nheads, idxd = (int)ai->dsa_dhead;
	int topk = (int)ai->dsa_topk;
	int npos = pos + 1;
	float *q, *kc, *vc, *attno, *qin, *iq, *iw, *ik, *idxcache, *sc;
	float attnscale = 1.0f / sqrtf((float)hd);
	float wscale = (1.0f / sqrtf((float)idxd)) * (1.0f / sqrtf((float)idxh));
	int *sel, nsel, h, j, d, ih;

	assert(fidx >= 0);
	q = calloc(nh * hd + nh * hd + ai->dmodel + idxh * idxd + idxh + npos, sizeof(float));
	if(q == nil)
		sysfatal("chonk: oom in attn");
	attno = q + nh * hd;
	qin = attno + nh * hd;
	iq = qin + ai->dmodel;
	iw = iq + idxh * idxd;
	sc = iw + idxh;

	chgemv(q, &lw->wq, xnorm);
	kc = s->ch_kcache + ((vlong)fidx * s->ch_capseq + pos) * hd;
	vc = s->ch_vcache + ((vlong)fidx * s->ch_capseq + pos) * hd;
	chgemv(kc, &lw->wk, xnorm);
	chgemv(vc, &lw->wv, xnorm);

	/* DSA lightning indexer: LayerNorm (weight+bias, eps=dsa_normeps) */
	chlayernorm(qin, xnorm, &lw->dsa_qinw, &lw->dsa_qinb, (int)ai->dmodel, ai->dsa_normeps);
	chgemv(iq, &lw->dsa_wqb, qin);
	chgemv(iw, &lw->dsa_wproj, xnorm);
	idxcache = s->ch_idxcache + (vlong)fidx * s->ch_capseq * idxd;
	ik = idxcache + (vlong)pos * idxd;
	chgemv(ik, &lw->dsa_wk, xnorm);
	chlayernorm(ik, ik, &lw->dsa_knormw, &lw->dsa_knormb, idxd, ai->dsa_normeps);

	if(npos <= topk){
		nsel = npos;
		sel = nil;
	} else {
		sel = malloc((ulong)topk * sizeof(int));
		if(sel == nil)
			sysfatal("chonk: oom in dsa topk");
		for(j = 0; j < npos; j++){
			float *kj = idxcache + (vlong)j * idxd;
			float tot = 0.0f;
			for(ih = 0; ih < idxh; ih++){
				float *qih = iq + ih * idxd;
				float dot = 0.0f;
				for(d = 0; d < idxd; d++)
					dot += qih[d] * kj[d];
				if(dot > 0.0f)
					tot += iw[ih] * dot;
			}
			sc[j] = tot * wscale;
		}
		for(ih = 0; ih < topk; ih++){
			int bi = 0;
			float bv = -1e30f;
			for(j = 0; j < npos; j++){
				if(sc[j] > bv){
					bv = sc[j];
					bi = j;
				}
			}
			sel[ih] = bi;
			sc[bi] = -1e30f;
		}
		nsel = topk;
	}

	/* MQA (nkvheads=1, NoPE) over selected positions */
	for(h = 0; h < nh; h++){
		float *qh = q + h * hd;
		float *oh = attno + h * hd;
		float mx = -1e30f, sum = 0.0f;
		for(j = 0; j < nsel; j++){
			int pj = (sel != nil) ? sel[j] : j;
			float *kj = s->ch_kcache + ((vlong)fidx * s->ch_capseq + pj) * hd;
			float dot = 0.0f;
			for(d = 0; d < hd; d++)
				dot += qh[d] * kj[d];
			sc[j] = dot * attnscale;
			if(sc[j] > mx)
				mx = sc[j];
		}
		memset(oh, 0, (ulong)hd * sizeof(float));
		for(j = 0; j < nsel; j++){
			float e = expf(sc[j] - mx);
			int pj = (sel != nil) ? sel[j] : j;
			float *vj = s->ch_vcache + ((vlong)fidx * s->ch_capseq + pj) * hd;
			sum += e;
			for(d = 0; d < hd; d++)
				oh[d] += e * vj[d];
		}
		for(d = 0; d < hd; d++)
			oh[d] /= sum;
	}

	chgemv(out, &lw->wo, attno);
	free(sel);
	free(q);
}

static void
chdense(AI *ai, LayerWeights *lw, float *xnorm, float *out)
{
	float *h = calloc(ai->dff, sizeof(float));
	if(h == nil)
		sysfatal("chonk: oom in dense ffn");
	chgemv(h, &lw->w1, xnorm);
	chclampedrelu2(h, (int)ai->dff, ai->sqreluclamp);
	chgemv(out, &lw->w2, h);
	free(h);
}

static void
chmoe(AI *ai, LayerWeights *lw, float *scnorm, float *ffnnorm, float *out)
{
	int ne = (int)ai->nexperts, topk = (int)ai->nexperts_used;
	int lat = (int)ai->moe_latentdim, d = (int)ai->dmodel;
	int edff = (int)ai->moe_dff, sdff = (int)ai->shared_dff;
	float *glog, *sig, *latx, *latsum, *eh, *eout, *sh, *tmp;
	int *sel, i, j, bi;
	float *w, wsum = 0.0f;

	glog = calloc(ne + ne + lat + lat + edff + lat + sdff + d, sizeof(float));
	sel = malloc((ulong)topk * sizeof(int));
	w = malloc((ulong)topk * sizeof(float));
	if(glog == nil || sel == nil || w == nil)
		sysfatal("chonk: oom in moe");
	sig = glog + ne;
	latx = sig + ne;
	latsum = latx + lat;
	eh = latsum + lat;
	eout = eh + edff;
	sh = eout + lat;
	tmp = sh + sdff;

	/* Router: NORMALIZED_SIGMOID; bias in score space for selection only */
	chgemv(glog, &lw->gate, scnorm);
	for(i = 0; i < ne; i++)
		sig[i] = chsig(glog[i]);
	for(i = 0; i < topk; i++){
		float bv = -1e30f;
		bi = 0;
		for(j = 0; j < ne; j++){
			float key = sig[j] + chload1(&lw->lat_biases, j);
			int k, used = 0;
			for(k = 0; k < i; k++){
				if(sel[k] == j){
					used = 1;
					break;
				}
			}
			if(!used && key > bv){
				bv = key;
				bi = j;
			}
		}
		sel[i] = bi;
		w[i] = sig[bi];
		wsum += w[i];
	}
	for(i = 0; i < topk; i++)
		w[i] = (w[i] / wsum) * ai->moe_routedscale;

	chgemv(latx, &lw->lat_down, scnorm);
	for(i = 0; i < topk; i++){
		int eid = sel[i];
		chgemv(eh, &lw->mxw1[eid], latx);
		chclampedrelu2(eh, edff, ai->sqreluclamp);
		chgemv(eout, &lw->mxw2[eid], eh);
		for(j = 0; j < lat; j++)
			latsum[j] += w[i] * eout[j];
	}
	chrmsnorm(latsum, latsum, &lw->lat_norm, lat, ai->rmsnormε);
	chgemv(out, &lw->lat_up, latsum);

	/* Shared expert reads ffnnorm (post-mixer wide-residual read) */
	chgemv(sh, &lw->shr_w1, ffnnorm);
	chclampedrelu2(sh, sdff, ai->sqreluclamp);
	chgemv(tmp, &lw->shr_w2, sh);
	for(j = 0; j < d; j++)
		out[j] += tmp[j];

	free(w);
	free(sel);
	free(glog);
}

static int
chonkstep(AISession *s, u32int tok, u32int pos, float *logitsout)
{
	AI *ai = s->ai;
	int d = (int)ai->dmodel, nres = (int)ai->nresiduals, k, l;
	float *xnorm, *scnorm, *u, *emb;
	Tensor erow;

	assert(tok < ai->nvocab);
	chonkstateinit(s, (int)pos + 1);
	xnorm = calloc(d * 3, sizeof(float));
	if(xnorm == nil)
		sysfatal("chonk: oom in step");
	scnorm = xnorm + d;
	u = scnorm + d;

	/* wide_embedding=false: replicate embedding across all 3 streams */
	erow = tensorsliceoffset(&ai->tokenembeddingtable, (vlong)tok * d, d);
	tensorcopyf32(u, erow.data, erow.kind, d);
	emb = u;
	for(k = 0; k < nres; k++)
		memmove(s->ch_wrstreams + (vlong)k * d, emb, (ulong)d * sizeof(float));

	for(l = 0; l < (int)ai->nlayers; l++){
		LayerWeights *lw = &ai->layers[l];
		if(lw->is_moe){
			/* Shortcut read happens BEFORE the mixer writes back */
			chwrread(scnorm, s->ch_wrstreams, &lw->lat_reader, nres, d);
			chrmsnorm(scnorm, scnorm, &lw->lat_prenorm, d, ai->rmsnormε);
		}
		if(lw->type != LAYER_DENSE_FFN){
			chwrread(xnorm, s->ch_wrstreams, &lw->wr_aread, nres, d);
			chrmsnorm(xnorm, xnorm, &lw->rmsattweight, d, ai->rmsnormε);
			if(lw->type == LAYER_LINEAR_ATTN)
				chgdp(s, ai, lw, l, xnorm, u);
			else
				chattn(s, ai, lw, l, (int)pos, xnorm, u);
			chwrwrite(s->ch_wrstreams, u, &lw->wr_awrite, &lw->wr_aretain, nres, d);
		}
		if(lw->is_moe || lw->type == LAYER_DENSE_FFN){
			chwrread(xnorm, s->ch_wrstreams, &lw->wr_fread, nres, d);
			chrmsnorm(xnorm, xnorm, &lw->rmsffnweight, d, ai->rmsnormε);
			if(lw->is_moe)
				chmoe(ai, lw, scnorm, xnorm, u);
			else
				chdense(ai, lw, xnorm, u);
			chwrwrite(s->ch_wrstreams, u, &lw->wr_fwrite, &lw->wr_fretain, nres, d);
		}
	}

	chwrread(xnorm, s->ch_wrstreams, &ai->wr_readout, nres, d);
	chrmsnorm(xnorm, xnorm, &ai->rmsfinalweight, d, ai->rmsnormε);
	if(logitsout != nil)
		chgemv(logitsout, &ai->wcls, xnorm);
	free(xnorm);
	return 0;
}

int
chonkforward(AISession *s, u32int *tokens, int ntokens, u32int startpos, float *logitsout)
{
	int i;

	for(i = 0; i < ntokens; i++){
		float *lo = (i == ntokens - 1) ? logitsout : nil;
		if(chonkstep(s, tokens[i], startpos + (u32int)i, lo) < 0)
			return -1;
	}
	return 0;
}
