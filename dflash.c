#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

enum {
	DFCTXCHUNK = 64,
};

typedef struct DFScratch DFScratch;
struct DFScratch {
	float *x;
	float *xn;
	float *xc;
	float *proj;
	float *q;
	float *k;
	float *v;
	float *a;
	float *hb1;
	float *hb3;
	uchar *q8raw;
	uchar *q8;
	float *logits;
	int cap;
	int q8str;
	int vocabcap;
	int logitsrows;
};

static DFScratch dfsc;

static int
dfmaxq8stride(DFlashModel *df)
{
	int maxstr = 0, str = 0, l;
	vlong maxcols = (vlong)df->ntargetlayers * df->dmodel;
	vlong qdim = (vlong)df->nheads * df->dhead;
	Tensor *ts[10];

	if((vlong)df->dff > maxcols)
		maxcols = df->dff;
	if(qdim > maxcols)
		maxcols = qdim;
	str = (int)((((maxcols + 127) >> 7) + 1) * (vlong)sizeof(V3XAct));
	if(str > maxstr)
		maxstr = str;

	if(actprepkind(df->fc.kind, df->fc.cols, &str) != ACT_NONE && str > maxstr)
		maxstr = str;
	for(l = 0; l < (int)df->nlayers; l++){
		DFlashLayer *dl = &df->layers[l];
		int i;
		ts[0] = &dl->attn_conv_proj;
		ts[1] = &dl->wq;
		ts[2] = &dl->wk;
		ts[3] = &dl->wv;
		ts[4] = &dl->wo;
		ts[5] = &dl->mlp_conv_proj;
		ts[6] = &dl->w1;
		ts[7] = &dl->w3;
		ts[8] = &dl->w2;
		for(i = 0; i < 9; i++){
			if(actprepkind(ts[i]->kind, ts[i]->cols, &str) != ACT_NONE && str > maxstr)
				maxstr = str;
		}
	}
	return (maxstr + 63) & ~63;
}

static void
dfensurescratch(AI *ai, int needtok, int needpred)
{
	DFlashModel *df = ai->dflash;
	int cap = needtok < DFCTXCHUNK ? DFCTXCHUNK : needtok;
	int q8str = dfmaxq8stride(df);
	vlong dim = df->dmodel, dff = df->dff;
	vlong qdim = (vlong)df->nheads * df->dhead;
	vlong kvdim = (vlong)df->nkvheads * df->dhead;
	vlong projdim = (vlong)2 * df->conv_k * (df->dmodel / df->conv_group_size);

	if(dfsc.cap < cap || dfsc.q8str < q8str){
		free(dfsc.x);
		free(dfsc.xn);
		free(dfsc.xc);
		free(dfsc.proj);
		free(dfsc.q);
		free(dfsc.k);
		free(dfsc.v);
		free(dfsc.a);
		free(dfsc.hb1);
		free(dfsc.hb3);
		free(dfsc.q8raw);
		dfsc.x     = malloc((ulong)((vlong)cap * dim * sizeof(float)));
		dfsc.xn    = malloc((ulong)((vlong)cap * dim * sizeof(float)));
		dfsc.xc    = malloc((ulong)((vlong)cap * dim * sizeof(float)));
		dfsc.proj  = malloc((ulong)((vlong)cap * projdim * sizeof(float)));
		dfsc.q     = malloc((ulong)((vlong)cap * qdim * sizeof(float)));
		dfsc.k     = malloc((ulong)((vlong)cap * kvdim * sizeof(float)));
		dfsc.v     = malloc((ulong)((vlong)cap * kvdim * sizeof(float)));
		dfsc.a     = malloc((ulong)((vlong)cap * qdim * sizeof(float)));
		dfsc.hb1   = malloc((ulong)((vlong)cap * dff * sizeof(float)));
		dfsc.hb3   = malloc((ulong)((vlong)cap * dff * sizeof(float)));
		dfsc.q8raw = malloc((ulong)((vlong)cap * q8str + 64));
		if(dfsc.x == nil || dfsc.xn == nil || dfsc.xc == nil || dfsc.proj == nil ||
		   dfsc.q == nil || dfsc.k == nil || dfsc.v == nil || dfsc.a == nil ||
		   dfsc.hb1 == nil || dfsc.hb3 == nil || dfsc.q8raw == nil)
			sysfatal("dfensurescratch: OOM");
		dfsc.q8 = align64(dfsc.q8raw);
		dfsc.cap = cap;
		dfsc.q8str = q8str;
	}
	if(needpred > 0 && (dfsc.logitsrows < needpred || dfsc.vocabcap < (int)ai->nvocab)){
		int rows = needpred < MTP_MAX_DRAFT ? MTP_MAX_DRAFT : needpred;
		free(dfsc.logits);
		dfsc.logits = malloc((ulong)((vlong)rows * ai->nvocab * sizeof(float)));
		if(dfsc.logits == nil)
			sysfatal("dfensurescratch: OOM logits");
		dfsc.logitsrows = rows;
		dfsc.vocabcap = (int)ai->nvocab;
	}
}

static int
dflashtapidx(AI *ai, int layer)
{
	DFlashModel *df = ai->dflash;
	int k;

	if(df == nil)
		return -1;
	for(k = 0; k < (int)df->ntargetlayers; k++){
		if((int)df->target_layer_ids[k] + 1 == layer)
			return k;
	}
	return -1;
}

void
dflashtapcapture(AISession *s, int layer, int ntokens, int tid, int nactive)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = ai->dmodel;
	int k, ntaps, t, n = b->r1 - b->r0;

	USED(nactive);
	if(st->dftaps == nil || n <= 0)
		return;
	k = dflashtapidx(ai, layer);
	if(k < 0)
		return;
	ntaps = (int)ai->dflash->ntargetlayers;
	for(t = 0; t < ntokens; t++){
		float *src = (float*)st->xb.data + (vlong)t * dim + b->r0;
		float *dst = st->dftaps + ((vlong)t * ntaps + k) * dim + b->r0;
		memmove(dst, src, (ulong)n * sizeof(float));
	}
}

int
cpudflashready(AISession *s)
{
	return s != nil && s->gpusessid == 0 && s->ai != nil && s->ai->dflash != nil &&
		s->dfkcache != nil && s->dfvcache != nil && s->state.dftaps != nil;
}

static void
dfslice(int rows, int tid, int nactive, int *r0out, int *r1out)
{
	int align = ((rows & 15) == 0) ? 16 : 1;
	int ng = rows / align;

	*r0out = ((tid * ng) / nactive) * align;
	*r1out = (((tid + 1) * ng) / nactive) * align;
	if(tid == nactive - 1)
		*r1out = rows;
}

static int
dfprepact(Tensor *w, float *in, vlong instride, int ntok, void **acts, int tid, int nactive, int *localsense)
{
	int ak, str = 0, t;

	ak = actprepkind(w->kind, w->cols, &str);
	if(ak == ACT_NONE)
		return ACT_NONE;
	assert(str <= dfsc.q8str);
	for(t = tid; t < ntok; t += nactive)
		actprep(ak, dfsc.q8 + (vlong)t * str, in + (vlong)t * instride, w->cols);
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
	for(t = 0; t < ntok; t++)
		acts[t] = dfsc.q8 + (vlong)t * str;
	return ak;
}

static void
dfmatmul(Tensor *w, float *out, vlong outstride, float *in, vlong instride, int ak, void **acts,
	int ntok, int tid, int nactive)
{
	float *outs[GEMM_CHUNK], *xs[GEMM_CHUNK];
	void *as[GEMM_CHUNK];
	int r0, r1, off, cnt, k;
	Tensor ws;

	dfslice(w->rows, tid, nactive, &r0, &r1);
	if(r1 <= r0)
		return;
	ws = tensorslicerows(w, r0, r1);
	for(off = 0; off < ntok; off += GEMM_CHUNK){
		cnt = ntok - off;
		if(cnt > GEMM_CHUNK)
			cnt = GEMM_CHUNK;
		for(k = 0; k < cnt; k++){
			outs[k] = out + (vlong)(off + k) * outstride + r0;
			xs[k] = in + (vlong)(off + k) * instride;
			if(ak != ACT_NONE)
				as[k] = acts[off + k];
		}
		gemmbatch(outs, &ws, ak != ACT_NONE ? nil : xs, ak != ACT_NONE ? as : nil, ak, cnt);
	}
}

static void
dfrmsnorm(float *out, float *in, Tensor *w, int dim, float eps, int ntok, int tid, int nactive)
{
	float invdim = 1.0f / (float)dim;
	int t;

	for(t = tid; t < ntok; t += nactive){
		Tensor ins = tensorvec(in + (vlong)t * dim, F32, dim);
		Tensor outs = tensorvec(out + (vlong)t * dim, F32, dim);
		float ss = vecsumsq(&ins);
		float scale = 1.0f / (float)sqrt((double)ss * invdim + (double)eps);
		rmsnorm(&outs, &ins, w, scale);
	}
}

static void
dfropefill(DFlashModel *df, int pos, float *cosp, float *sinp)
{
	int i, half = (int)df->dhead >> 1;
	float fp = (float)pos;

	for(i = 0; i < half; i++){
		float f = fp * df->ropeinvf[i];
		cosp[i] = (float)cos((double)f);
		sinp[i] = (float)sin((double)f);
	}
}

static void
dfheadnormrope(float *vec, Tensor *nw, DFlashModel *df, float *cosp, float *sinp)
{
	int dhead = (int)df->dhead;
	Tensor ht = tensorvec(vec, F32, dhead);
	float ss = vecsumsq(&ht);
	float scale = 1.0f / (float)sqrt((double)ss / (double)dhead + (double)df->rmsnorm_eps);

	rmsnorm(&ht, &ht, nw, scale);
	kernels.rope(&ht, cosp, sinp);
}

static void
dfgroupedconv(float *out, float *x, float *proj, float *base,
	DFlashModel *df, int side, float *res, int add_res,
	int *blks, int nbatch, int tid, int nactive)
{
	int dim = (int)df->dmodel, grpsz = (int)df->conv_group_size;
	int ngroups = dim / grpsz, taps = (int)df->conv_k;
	int b, t, tokoff = 0, i0, i1, i, k;

	dfslice(dim, tid, nactive, &i0, &i1);
	if(i1 <= i0)
		return;
	for(b = 0; b < nbatch; b++){
		int blk = blks[b];
		for(t = 0; t < blk; t++){
			int gt = tokoff + t;
			float *op = out + (vlong)gt * dim;
			float *rp = add_res ? (res + (vlong)gt * dim) : nil;
			for(i = i0; i < i1; ){
				int grp = i / grpsz;
				int gend = (grp + 1) * grpsz;
				if(gend > i1)
					gend = i1;
				for(; i < gend; i++){
					float sum = 0.0f;
					for(k = 0; k < taps; k++){
						if(t >= k){
							float w = base[(vlong)(side * taps + k) * dim + i]
								+ proj[(vlong)(gt * 2 * taps + side * taps + k) * ngroups + grp];
							sum += w * x[(vlong)(gt - k) * dim + i];
						}
					}
					op[i] = add_res ? (rp[i] + sum) : sum;
				}
			}
		}
		tokoff += blk;
	}
}

static void
dfswattn(DFlashModel *df, int layer, AISession **sess, int *ctxpos, int *blks, int nbatch, int tot,
	int tid, int nactive)
{
	int nheads = (int)df->nheads, nkvheads = (int)df->nkvheads, gqa = nheads / nkvheads;
	int dhead = (int)df->dhead, swin = (int)df->sliding_window, iscausal = (int)df->is_causal;
	float scale = 1.0f / (float)sqrt((double)dhead);
	int tokoffs[MAXSPECBATCH], b, u, total = tot * nheads;

	assert(nbatch <= MAXSPECBATCH && dhead <= 256);
	for(b = 0, u = 0; b < nbatch; b++){
		tokoffs[b] = u;
		u += blks[b];
	}

	for(u = tid; u < total; u += nactive){
		int gt = u / nheads, h = u % nheads, kh = h / gqa;
		int lt = 0, blk = 0, cp = 0, toff = 0, p, j0, j, bend, ib, d;
		AISession *s = nil;
		float *qp = dfsc.q + ((vlong)gt * nheads + h) * dhead;
		float *op = dfsc.a + ((vlong)gt * nheads + h) * dhead;
		float acc[256], m = -1e30f, l = 0.0f, invl;
		vlong kvbase;

		for(b = 0; b < nbatch; b++){
			if(gt >= tokoffs[b] && gt < tokoffs[b] + blks[b]){
				s = sess[b];
				toff = tokoffs[b];
				lt = gt - toff;
				blk = blks[b];
				cp = ctxpos[b];
				break;
			}
		}
		assert(s != nil && s->dfkcache != nil && s->dfvcache != nil);
		memset(acc, 0, (ulong)dhead * sizeof(float));
		p = cp + lt;
		j0 = p - swin + 1;
		if(j0 < 0)
			j0 = 0;
		kvbase = ((vlong)layer * nkvheads + kh) * swin;
		for(j = j0; j < cp; j++){
			vlong slot = (kvbase + (j % swin)) * dhead;
			u16int *kp = s->dfkcache + slot;
			u16int *vp = s->dfvcache + slot;
			float dot = 0.0f, sc, mn, al, w;
			for(d = 0; d < dhead; d++)
				dot += qp[d] * bf16tof32(kp[d]);
			sc = dot * scale;
			mn = (m > sc) ? m : sc;
			al = (l > 0.0f) ? fastexpf(m - mn) : 0.0f;
			w = fastexpf(sc - mn);
			l = l * al + w;
			m = mn;
			for(d = 0; d < dhead; d++)
				acc[d] = acc[d] * al + w * bf16tof32(vp[d]);
		}
		bend = iscausal ? (lt + 1) : blk;
		for(ib = 0; ib < bend; ib++){
			vlong boff = ((vlong)(toff + ib) * nkvheads + kh) * dhead;
			float *kp = dfsc.k + boff;
			float *vp = dfsc.v + boff;
			float dot = 0.0f, sc, mn, al, w;
			for(d = 0; d < dhead; d++)
				dot += qp[d] * kp[d];
			sc = dot * scale;
			mn = (m > sc) ? m : sc;
			al = (l > 0.0f) ? fastexpf(m - mn) : 0.0f;
			w = fastexpf(sc - mn);
			l = l * al + w;
			m = mn;
			for(d = 0; d < dhead; d++)
				acc[d] = acc[d] * al + w * vp[d];
		}
		invl = (l > 0.0f) ? (1.0f / l) : 0.0f;
		for(d = 0; d < dhead; d++)
			op[d] = acc[d] * invl;
	}
}

typedef struct DFCand DFCand;
struct DFCand {
	float v;
	int id;
};

static void
dfheapsift(DFCand *hp, int k, int cur)
{
	for(;;){
		int l = 2 * cur + 1, r = l + 1, sm = cur;
		DFCand tmp;
		if(l < k && hp[l].v < hp[sm].v)
			sm = l;
		if(r < k && hp[r].v < hp[sm].v)
			sm = r;
		if(sm == cur)
			break;
		tmp = hp[cur];
		hp[cur] = hp[sm];
		hp[sm] = tmp;
		cur = sm;
	}
}

static void
dflashtopk256(float *lg, int nvocab, float *topkv, int *topki)
{
	DFCand hp[256];
	int i;

	assert(nvocab >= 256);
	for(i = 0; i < 256; i++){
		hp[i].v = lg[i];
		hp[i].id = i;
	}
	for(i = 127; i >= 0; i--)
		dfheapsift(hp, 256, i);
	for(i = 256; i < nvocab; i++){
		if(lg[i] > hp[0].v){
			hp[0].v = lg[i];
			hp[0].id = i;
			dfheapsift(hp, 256, 0);
		}
	}
	for(i = 0; i < 256; i++){
		topkv[i] = hp[i].v;
		topki[i] = hp[i].id;
	}
}

void
dflashctxstep(int tid, int nactive, int *localsense)
{
	AISession **sess = pool.dfsess;
	AI *ai = sess[0]->ai;
	DFlashModel *df = ai->dflash;
	float *taps = sess[0]->state.dftaps;
	int nbatch = pool.dfnbatch, tot = pool.dftot;
	int dim = (int)df->dmodel, nkvheads = (int)df->nkvheads, dhead = (int)df->dhead;
	int kvdim = nkvheads * dhead, swin = (int)df->sliding_window;
	vlong tapdim = (vlong)df->ntargetlayers * dim;
	void *acts[DFCTXCHUNK];
	int off, chunk, l, ak, akv, u, b, lt, d;
	vlong w0 = wallstart(tid);

	assert(df != nil && taps != nil && nbatch > 0 && tot > 0);
	if(tid == 0)
		dfensurescratch(ai, tot < DFCTXCHUNK ? tot : DFCTXCHUNK, 0);
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

	for(off = 0; off < tot; off += DFCTXCHUNK){
		chunk = tot - off;
		if(chunk > DFCTXCHUNK)
			chunk = DFCTXCHUNK;

		ak = dfprepact(&df->fc, taps + (vlong)off * tapdim, tapdim, chunk, acts, tid, nactive, localsense);
		dfmatmul(&df->fc, dfsc.x, dim, taps + (vlong)off * tapdim, tapdim, ak, acts, chunk, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

		dfrmsnorm(dfsc.xn, dfsc.x, &df->hidden_norm, dim, df->rmsnorm_eps, chunk, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

		for(l = 0; l < (int)df->nlayers; l++){
			DFlashLayer *dl = &df->layers[l];
			if(l == 0 || dl->wk.kind != df->layers[l - 1].wk.kind)
				ak = dfprepact(&dl->wk, dfsc.xn, dim, chunk, acts, tid, nactive, localsense);
			dfmatmul(&dl->wk, dfsc.k, kvdim, dfsc.xn, dim, ak, acts, chunk, tid, nactive);
			akv = (dl->wv.kind == dl->wk.kind) ? ak : ACT_NONE;
			dfmatmul(&dl->wv, dfsc.v, kvdim, dfsc.xn, dim, akv, akv != ACT_NONE ? acts : nil, chunk, tid, nactive);
			barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncproj);

			for(b = 0; b < nbatch; b++){
				AISession *sb = sess[b];
				int bntok = (pool.dfntok != nil) ? pool.dfntok[b] : 1;
				int tokoff = (pool.dftokoff != nil) ? pool.dftokoff[b] : b;
				int lo, hi, nsub, total;

				if(sb == nil || sb->dfkcache == nil || bntok <= 0)
					continue;
				lo = off - tokoff;
				if(lo < 0)
					lo = 0;
				hi = (off + chunk) - tokoff;
				if(hi > bntok)
					hi = bntok;
				nsub = hi - lo;
				if(nsub <= 0)
					continue;
				total = nsub * nkvheads;
				for(u = tid; u < total; u += nactive){
					int kh = u % nkvheads;
					int ct;
					int pos;
					float cosp[128], sinp[128];
					float *kp, *vp;
					u16int *dk, *dv;
					vlong dst;

					lt = lo + (u / nkvheads);
					ct = (tokoff + lt) - off;
					pos = pool.dfpos[b] + lt;
					dfropefill(df, pos, cosp, sinp);
					kp = dfsc.k + ((vlong)ct * nkvheads + kh) * dhead;
					vp = dfsc.v + ((vlong)ct * nkvheads + kh) * dhead;
					dfheadnormrope(kp, &dl->k_norm, df, cosp, sinp);
					dst = (((vlong)l * nkvheads + kh) * swin + (pos % swin)) * dhead;
					dk = sb->dfkcache + dst;
					dv = sb->dfvcache + dst;
					for(d = 0; d < dhead; d++){
						dk[d] = f32tobf16(kp[d]);
						dv[d] = f32tobf16(vp[d]);
					}
				}
			}
			barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncropenorm);
		}
	}
	if(tid == 0)
		pool.wall.dflash += nsec() - w0;
}

void
dflashctxinline(AISession **sess, int *startpos, int *ntoks, int *tokoffs, int nbatch, int tot,
	int tid, int nactive, int *localsense)
{
	int b;

	if(nbatch <= 0 || tot <= 0)
		return;
	if(tid == 0){
		pool.dfsess = sess;
		pool.dfpos = startpos;
		pool.dfntok = ntoks;
		pool.dftokoff = tokoffs;
		pool.dfnbatch = nbatch;
		pool.dftot = tot;
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
	dflashctxstep(tid, nactive, localsense);
	if(tid == 0){
		for(b = 0; b < nbatch; b++){
			int bn = (ntoks != nil) ? ntoks[b] : 1;
			if(sess[b] != nil && bn > 0)
				sess[b]->dflash_ctx_pos = startpos[b] + bn;
		}
	}
}

void
dflashdraftstep(int tid, int nactive, int *localsense)
{
	AISession **sess = pool.dfsess;
	AI *ai = sess[0]->ai;
	DFlashModel *df = ai->dflash;
	int nbatch = pool.dfnbatch, *blks = pool.dfntok, *ctxpos = pool.dfpos;
	int dim = (int)df->dmodel, dff = (int)df->dff;
	int nheads = (int)df->nheads, nkvheads = (int)df->nkvheads, dhead = (int)df->dhead;
	int qdim = nheads * dhead, kvdim = nkvheads * dhead;
	int projdim = 2 * (int)df->conv_k * (dim / (int)df->conv_group_size);
	int tot = 0, totpred = 0, b, l, t, u, ak, ak2, r0, r1, i, e;
	void *acts[DFCTXCHUNK];
	vlong w0 = wallstart(tid);

	for(b = 0; b < nbatch; b++){
		assert(blks[b] >= 2 && blks[b] <= DFLASH_MAX_BLK);
		tot += blks[b];
		totpred += blks[b] - 1;
	}
	assert(tot <= DFCTXCHUNK && totpred > 0);
	if(tid == 0){
		dfensurescratch(ai, tot, totpred);
		memmove(dfsc.x, pool.dfxembed, (ulong)((vlong)tot * dim * sizeof(float)));
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

	for(l = 0; l < (int)df->nlayers; l++){
		DFlashLayer *dl = &df->layers[l];
		int tokoff;

		/* 1. input_layernorm + attn_conv.prepare */
		dfrmsnorm(dfsc.xn, dfsc.x, &dl->input_norm, dim, df->rmsnorm_eps, tot, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
		ak = dfprepact(&dl->attn_conv_proj, dfsc.xn, dim, tot, acts, tid, nactive, localsense);
		dfmatmul(&dl->attn_conv_proj, dfsc.proj, projdim, dfsc.xn, dim, ak, acts, tot, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
		dfgroupedconv(dfsc.xc, dfsc.xn, dfsc.proj, (float*)dl->attn_conv_base.data,
			df, 0, nil, 0, blks, nbatch, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

		/* 2. QKV + QK-norm + RoPE + causal sliding-window attn + wo */
		ak = dfprepact(&dl->wq, dfsc.xc, dim, tot, acts, tid, nactive, localsense);
		dfmatmul(&dl->wq, dfsc.q, qdim, dfsc.xc, dim, ak, acts, tot, tid, nactive);
		ak2 = (dl->wk.kind == dl->wq.kind) ? ak : ACT_NONE;
		dfmatmul(&dl->wk, dfsc.k, kvdim, dfsc.xc, dim, ak2, ak2 != ACT_NONE ? acts : nil, tot, tid, nactive);
		ak2 = (dl->wv.kind == dl->wq.kind) ? ak : ACT_NONE;
		dfmatmul(&dl->wv, dfsc.v, kvdim, dfsc.xc, dim, ak2, ak2 != ACT_NONE ? acts : nil, tot, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncproj);

		tokoff = 0;
		for(b = 0; b < nbatch; b++){
			int blk = blks[b], nh = nheads + nkvheads, total = blk * nh;
			for(u = tid; u < total; u += nactive){
				int lt = u / nh, h = u % nh;
				float cosp[128], sinp[128];
				dfropefill(df, ctxpos[b] + lt, cosp, sinp);
				if(h < nheads)
					dfheadnormrope(dfsc.q + ((vlong)(tokoff + lt) * nheads + h) * dhead, &dl->q_norm, df, cosp, sinp);
				else
					dfheadnormrope(dfsc.k + ((vlong)(tokoff + lt) * nkvheads + (h - nheads)) * dhead, &dl->k_norm, df, cosp, sinp);
			}
			tokoff += blk;
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncropenorm);

		dfswattn(df, l, sess, ctxpos, blks, nbatch, tot, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncattncore);

		ak = dfprepact(&dl->wo, dfsc.a, qdim, tot, acts, tid, nactive, localsense);
		dfmatmul(&dl->wo, dfsc.xc, dim, dfsc.a, qdim, ak, acts, tot, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

		/* 3. attn_conv.finish + residual add -> dfsc.x */
		dfgroupedconv(dfsc.x, dfsc.xc, dfsc.proj, (float*)dl->attn_conv_base.data,
			df, 1, dfsc.x, 1, blks, nbatch, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

		/* 4. post_attn_norm + mlp_conv.prepare */
		dfrmsnorm(dfsc.xn, dfsc.x, &dl->post_attn_norm, dim, df->rmsnorm_eps, tot, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
		ak = dfprepact(&dl->mlp_conv_proj, dfsc.xn, dim, tot, acts, tid, nactive, localsense);
		dfmatmul(&dl->mlp_conv_proj, dfsc.proj, projdim, dfsc.xn, dim, ak, acts, tot, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
		dfgroupedconv(dfsc.xc, dfsc.xn, dfsc.proj, (float*)dl->mlp_conv_base.data,
			df, 0, nil, 0, blks, nbatch, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

		/* 5. MLP (w1, w3, SwiGLU, w2) */
		ak = dfprepact(&dl->w1, dfsc.xc, dim, tot, acts, tid, nactive, localsense);
		dfmatmul(&dl->w1, dfsc.hb1, dff, dfsc.xc, dim, ak, acts, tot, tid, nactive);
		ak2 = (dl->w3.kind == dl->w1.kind) ? ak : ACT_NONE;
		dfmatmul(&dl->w3, dfsc.hb3, dff, dfsc.xc, dim, ak2, ak2 != ACT_NONE ? acts : nil, tot, tid, nactive);
		dfslice(dff, tid, nactive, &r0, &r1);
		if(r1 > r0){
			for(t = 0; t < tot; t++){
				float *g = dfsc.hb1 + (vlong)t * dff;
				float *up = dfsc.hb3 + (vlong)t * dff;
				for(i = r0; i < r1; i++)
					g[i] = (g[i] * fastsigmoidf(g[i])) * up[i];
			}
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncswiglu);

		ak = dfprepact(&dl->w2, dfsc.hb1, dff, tot, acts, tid, nactive, localsense);
		dfmatmul(&dl->w2, dfsc.xc, dim, dfsc.hb1, dff, ak, acts, tot, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncffn);

		/* 6. mlp_conv.finish + residual add -> dfsc.x */
		dfgroupedconv(dfsc.x, dfsc.xc, dfsc.proj, (float*)dl->mlp_conv_base.data,
			df, 1, dfsc.x, 1, blks, nbatch, tid, nactive);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
	}

	/* Final norm + pack slots 1..blk-1 into predh + wcls + top-256 */
	dfrmsnorm(dfsc.xn, dfsc.x, &df->norm, dim, df->rmsnorm_eps, tot, tid, nactive);
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

	if(tid == 0){
		int tokoff = 0, predoff = 0;
		for(b = 0; b < nbatch; b++){
			int blk = blks[b], npred = blk - 1;
			memmove(pool.dfpredh + (vlong)predoff * dim,
				dfsc.xn + (vlong)(tokoff + 1) * dim,
				(ulong)((vlong)npred * dim * sizeof(float)));
			tokoff += blk;
			predoff += npred;
		}
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);

	wclsrun(dfsc.logits, ai, pool.dfpredh, totpred, tid);
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].synccls);

	for(e = tid; e < totpred; e += nactive)
		dflashtopk256(dfsc.logits + (vlong)e * ai->nvocab, (int)ai->nvocab,
			pool.dftopkv + (vlong)e * 256, pool.dftopki + (vlong)e * 256);
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].synccls);

	if(tid == 0)
		pool.wall.dflash += nsec() - w0;
}

static void
dfdispatch(AI *ai, int mode)
{
	u32int targetgen;
	int i;

	pool.nactive = pool.nthreads;
	boundsinitai(ai, pool.nactive);
	pool.taskmode = mode;
	poolsetgenerating(1);
	targetgen = ++pool.taskgen;
	transformerstep(0, pool.nactive);
	for(i = 1; i < pool.nactive; i++)
		mwait(&pool.donegen[i], targetgen);
	pool.taskmode = TASK_FORWARD;
}

void
cpudflashctxbatch(AISession **sess, int *startpos, int *ntoks, int *tokoffs, int nbatch, int tot)
{
	int b;

	if(nbatch <= 0 || tot <= 0 || sess == nil || !cpudflashready(sess[0]))
		return;
	pool.session = sess[0];
	pool.dfsess = sess;
	pool.dfpos = startpos;
	pool.dfntok = ntoks;
	pool.dftokoff = tokoffs;
	pool.dfnbatch = nbatch;
	pool.dftot = tot;
	dfdispatch(sess[0]->ai, TASK_DFCTX);
	for(b = 0; b < nbatch; b++){
		int bn = (ntoks != nil) ? ntoks[b] : 1;
		if(sess[b] != nil && bn > 0)
			sess[b]->dflash_ctx_pos = startpos[b] + bn;
	}
}

void
cpudflashctx(AISession *s, int startpos, int ntok)
{
	int zero = 0;

	if(!cpudflashready(s) || ntok <= 0)
		return;
	cpudflashctxbatch(&s, &startpos, &ntok, &zero, 1, ntok);
}

void
cpudflashdraftbatch(AISession **sess, float *xembed, int *ctxpos, int *blks, int nbatch,
	float *predhout, float *topkv, int *topki)
{
	if(nbatch <= 0 || nbatch > MAXSPECBATCH || sess == nil || !cpudflashready(sess[0]))
		return;
	pool.session = sess[0];
	pool.dfsess = sess;
	pool.dfxembed = xembed;
	pool.dfpos = ctxpos;
	pool.dfntok = blks;
	pool.dfnbatch = nbatch;
	pool.dfpredh = predhout;
	pool.dftopkv = topkv;
	pool.dftopki = topki;
	dfdispatch(sess[0]->ai, TASK_DFDRAFT);
}

void
cpudflashdraft(AISession *s, float *xembed, int ctxpos, int blk, float *predhout, float *topkv, int *topki)
{
	cpudflashdraftbatch(&s, xembed, &ctxpos, &blk, 1, predhout, topkv, topki);
}
