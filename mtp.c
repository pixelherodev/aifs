#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

typedef struct SampleCand SampleCand;
struct SampleCand {
	float v;
	u32int id;
};

static void
rephistpush(AISession *s, u32int tok)
{
	s->rep_hist[s->rep_pos] = tok;
	s->rep_pos = (s->rep_pos + 1) % REPPEN_WIN;
	if(s->rep_len < REPPEN_WIN)
		s->rep_len++;
}

static float
rngnextf(AISession *s)
{
	u64int x = s->rng_state;

	if(x == 0)
		x = 0x9e3779b97f4a7c15ULL;
	x ^= x >> 12;
	x ^= x << 25;
	x ^= x >> 27;
	s->rng_state = x;
	x *= 0x2545F4914F6CDD1DULL;
	return (float)((x >> 40) * (1.0 / 16777216.0));
}

static u32int
argmaxlogits(float *logits, int nvocab)
{
	int i, maxi = 0;
	float maxval = logits[0];

	for(i = 1; i < nvocab; i++){
		if(logits[i] > maxval){
			maxval = logits[i];
			maxi = i;
		}
	}
	return (u32int)maxi;
}

static void
heapsiftdown(SampleCand *heap, int k, int cur)
{
	int left, right, smallest;
	SampleCand tmp;

	for(;;){
		left = 2 * cur + 1;
		right = left + 1;
		smallest = cur;
		if(left < k && heap[left].v < heap[smallest].v)
			smallest = left;
		if(right < k && heap[right].v < heap[smallest].v)
			smallest = right;
		if(smallest == cur)
			break;
		tmp = heap[cur];
		heap[cur] = heap[smallest];
		heap[smallest] = tmp;
		cur = smallest;
	}
}

static void
applyreppen(AISession *s, float *logits, int nvocab)
{
	float reppen = s->config.reppen;
	u32int seen[REPPEN_WIN], tid;
	int i, j, nseen = 0, dup;

	if(reppen <= 1.0f || s->rep_len <= 0)
		return;
	for(i = 0; i < s->rep_len; i++){
		tid = s->rep_hist[i];
		if(tid >= (u32int)nvocab)
			continue;
		dup = 0;
		for(j = 0; j < nseen; j++){
			if(seen[j] == tid){
				dup = 1;
				break;
			}
		}
		if(dup)
			continue;
		seen[nseen++] = tid;
		if(logits[tid] > 0.0f)
			logits[tid] /= reppen;
		else
			logits[tid] *= reppen;
	}
}

static void
topkselect(float *logits, int nvocab, SampleCand *heap, int k)
{
	SampleCand tmp;
	int i, j;

	for(i = 0; i < k; i++){
		heap[i].v = logits[i];
		heap[i].id = (u32int)i;
	}
	for(i = k / 2 - 1; i >= 0; i--)
		heapsiftdown(heap, k, i);
	for(i = k; i < nvocab; i++){
		if(logits[i] > heap[0].v){
			heap[0].v = logits[i];
			heap[0].id = (u32int)i;
			heapsiftdown(heap, k, 0);
		}
	}
	for(i = 1; i < k; i++){
		tmp = heap[i];
		j = i - 1;
		while(j >= 0 && heap[j].v < tmp.v){
			heap[j + 1] = heap[j];
			j--;
		}
		heap[j + 1] = tmp;
	}
}

enum {
	TOPKMAX = 256,
};

typedef struct SampleDist SampleDist;
struct SampleDist {
	int n;
	SampleCand c[TOPKMAX];
};

static void
topkfromcands(const float *vals, const int *ids, int ncand, SampleCand *heap, int k)
{
	int i, j;
	SampleCand tmp;

	for(i = 0; i < k; i++){
		heap[i].v = vals[i];
		heap[i].id = (u32int)ids[i];
	}
	for(i = k / 2 - 1; i >= 0; i--)
		heapsiftdown(heap, k, i);
	for(i = k; i < ncand; i++){
		if(vals[i] > heap[0].v){
			heap[0].v = vals[i];
			heap[0].id = (u32int)ids[i];
			heapsiftdown(heap, k, 0);
		}
	}
	for(i = 1; i < k; i++){
		tmp = heap[i];
		j = i - 1;
		while(j >= 0 && heap[j].v < tmp.v){
			heap[j + 1] = heap[j];
			j--;
		}
		heap[j + 1] = tmp;
	}
}

static void
effsampling(AISession *s, float *tempout, float *toppout)
{
	float t = s->config.°, p = s->config.topp;

	if(s->config.phasesplit && t > 0.0f && s->config.topk != 1 && !s->config.nothink && s->ai->thinkend > 0){
		if(s->inthink){
			t = 1.0f;
			p = 0.95f;
		} else {
			t = 0.7f;
			p = 0.80f;
		}
	}
	if(tempout != nil)
		*tempout = t;
	if(toppout != nil)
		*toppout = p;
}

static void
toppdist(AISession *s, const SampleCand *heap, int k, float temp, SampleDist *out)
{
	float invtemp = 1.0f / temp, maxv = heap[0].v, sum = 0.0f;
	float minp = (s->ai->arch == ACHONK) ? 0.005f : 0.0f;
	float topp, cum = 0.0f, inv;
	int i, keep;

	effsampling(s, nil, &topp);
	assert(k > 0 && k <= TOPKMAX);
	for(i = 0; i < k; i++){
		float p = (float)exp((double)((heap[i].v - maxv) * invtemp));
		if(i > 0 && p < minp)
			break;
		out->c[i].id = heap[i].id;
		out->c[i].v = p;
		sum += p;
	}
	k = i;
	keep = k;
	if(topp <= 0.0f || topp > 1.0f)
		topp = 1.0f;
	if(topp < 1.0f){
		float cutoff = topp * sum;
		for(i = 0; i < k; i++){
			cum += out->c[i].v;
			keep = i + 1;
			if(cum >= cutoff)
				break;
		}
	} else {
		cum = sum;
	}
	inv = (cum > 0.0f) ? (1.0f / cum) : 0.0f;
	for(i = 0; i < keep; i++)
		out->c[i].v *= inv;
	out->n = keep;
}

static u32int
distsample(AISession *s, const SampleDist *d)
{
	float r = rngnextf(s), acc = 0.0f;
	int i;

	assert(d->n > 0);
	for(i = 0; i < d->n; i++){
		acc += d->c[i].v;
		if(acc >= r)
			return d->c[i].id;
	}
	return d->c[d->n - 1].id;
}

static float
distprob(const SampleDist *d, u32int id)
{
	int i;

	for(i = 0; i < d->n; i++){
		if(d->c[i].id == id)
			return d->c[i].v;
	}
	return 0.0f;
}

static int
specaccept(AISession *s, u32int dtok, const SampleDist *q, const SampleDist *p, u32int *outtok)
{
	float pd = distprob(p, dtok), qd = distprob(q, dtok);
	float rsum = 0.0f, r, acc = 0.0f;
	float rw[TOPKMAX];
	int i;

	if(qd > 0.0f && (pd >= qd || rngnextf(s) * qd < pd))
		return 1;
	for(i = 0; i < p->n; i++){
		float diff = p->c[i].v - distprob(q, p->c[i].id);
		rw[i] = (diff > 0.0f) ? diff : 0.0f;
		rsum += rw[i];
	}
	if(rsum <= 0.0f){
		*outtok = distsample(s, p);
		return 0;
	}
	r = rngnextf(s) * rsum;
	for(i = 0; i < p->n; i++){
		acc += rw[i];
		if(acc >= r){
			*outtok = p->c[i].id;
			return 0;
		}
	}
	*outtok = p->c[p->n - 1].id;
	return 0;
}

static void
distfromlogits(AISession *s, float *logits, int nvocab, int applyrep, SampleDist *out)
{
	int k = s->config.topk;
	float temp;
	SampleCand heap[TOPKMAX];

	effsampling(s, &temp, nil);
	if(applyrep)
		applyreppen(s, logits, nvocab);
	if(k <= 0 || k > TOPKMAX)
		k = TOPKMAX;
	if(k > nvocab)
		k = nvocab;
	topkselect(logits, nvocab, heap, k);
	toppdist(s, heap, k, temp, out);
}

static void
distfromgpu(AISession *s, const float *vals, const int *ids, int ncand, SampleDist *out)
{
	int k = s->config.topk;
	float temp;
	SampleCand heap[TOPKMAX];

	effsampling(s, &temp, nil);
	if(k <= 0 || k > ncand)
		k = ncand;
	if(k > TOPKMAX)
		k = TOPKMAX;
	topkfromcands(vals, ids, ncand, heap, k);
	toppdist(s, heap, k, temp, out);
}

static u32int
samplelogits(AISession *s, float *logits)
{
	int nvocab = s->ai->nvocab, k = s->config.topk;
	float temp;
	SampleDist d;

	effsampling(s, &temp, nil);
	applyreppen(s, logits, nvocab);
	if(temp <= 0.0f || k == 1)
		return argmaxlogits(logits, nvocab);
	distfromlogits(s, logits, nvocab, 0, &d);
	return distsample(s, &d);
}

static u32int
samplegputopk(AISession *s, const float *vals, const int *ids, int ncand)
{
	int k = s->config.topk;
	float temp;
	SampleCand heap[TOPKMAX];
	SampleDist d;

	effsampling(s, &temp, nil);
	if(k <= 0 || k > ncand)
		k = ncand;
	if(k > TOPKMAX)
		k = TOPKMAX;
	topkfromcands(vals, ids, ncand, heap, k);
	if(temp <= 0.0f || k == 1)
		return heap[0].id;
	toppdist(s, heap, k, temp, &d);
	return distsample(s, &d);
}

static u32int
aisample(AISession *s)
{
	assert(s != nil && s->state.logits.data != nil);
	return samplelogits(s, (float*)s->state.logits.data);
}

static void
mtpfusion4(AISession *s, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = ai->dmodel, hcdim = (vlong)ai->hccount * dim, w0 = 0;
	void *xacts[MTP_CHUNK], *hacts[MTP_CHUNK * 8];
	float *outs[MTP_CHUNK * 8];
	Tensor wslice;
	int actkind, stride, nhrows = pool.ntokens * (int)ai->hccount;
	int t, c, n = b->r1 - b->r0;

	if(gpu.mtpfc != nil && gpu.mtpfc(s, tid, nactive, localsense))
		return;

	w0 = wallstart(tid);
	actkind = actprepkind(ai->mtpfcembed.kind, dim, &stride);
	if(actkind != ACT_NONE && pool.ntokens <= MTP_CHUNK && nhrows <= MOE_CHUNK){
		for(t = tid; t < pool.ntokens; t += nactive)
			actprep(actkind, st->xbq8 + (vlong)t * stride, (float*)st->xb.data + (vlong)t * dim, (int)dim);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
		for(t = 0; t < pool.ntokens; t++)
			xacts[t] = st->xbq8 + (vlong)t * stride;
		if(n > 0){
			wslice = tensorshard(&ai->mtpfcembed, tid, b->r0, b->r1);
			for(t = 0; t < pool.ntokens; t++)
				outs[t] = (float*)st->xb2.data + (vlong)t * dim + b->r0;
			gemmbatch(outs, &wslice, nil, xacts, actkind, pool.ntokens);
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
		for(t = tid; t < nhrows; t += nactive)
			actprep(actkind, st->xbq8 + (vlong)t * stride, (float*)st->hcnormed.data + (vlong)t * dim, (int)dim);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
		for(t = 0; t < nhrows; t++)
			hacts[t] = st->xbq8 + (vlong)t * stride;
		if(n > 0){
			wslice = tensorshard(&ai->mtpfchidden, tid, b->r0, b->r1);
			for(t = 0; t < nhrows; t++)
				outs[t] = (float*)st->hcx.data + (vlong)t * dim + b->r0;
			gemmbatch(outs, &wslice, nil, hacts, actkind, nhrows);
		}
	} else if(n > 0){
		Tensor xsub, invec;
		wslice = tensorshard(&ai->mtpfcembed, tid, b->r0, b->r1);
		for(t = 0; t < pool.ntokens; t++){
			xsub = tensorvec((float*)st->xb2.data + (vlong)t * dim + b->r0, F32, n);
			invec = tensorvec((float*)st->xb.data + (vlong)t * dim, F32, dim);
			gemv(&xsub, &wslice, &invec);
		}
		wslice = tensorshard(&ai->mtpfchidden, tid, b->r0, b->r1);
		for(t = 0; t < nhrows; t++){
			xsub = tensorvec((float*)st->hcx.data + (vlong)t * dim + b->r0, F32, n);
			invec = tensorvec((float*)st->hcnormed.data + (vlong)t * dim, F32, dim);
			gemv(&xsub, &wslice, &invec);
		}
	}
	if(n > 0){
		for(t = 0; t < pool.ntokens; t++){
			float *ep = (float*)st->xb2.data + (vlong)t * dim + b->r0;
			for(c = 0; c < (int)ai->hccount; c++)
				vecaddscaled((float*)st->hcx.data + (vlong)t * hcdim + (vlong)c * dim + b->r0, ep, n, 1.0f);
		}
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
	metricstep(tid, M_MTPFC, s, nil, &w0, 0);
}

void
mtpstep(int tid, int nactive)
{
	AISession *s = pool.session;
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	LayerWeights *lw;
	int l, t, localsense = pool.bar.releasesense;
	vlong dim = ai->dmodel, hdim = mtphdim(ai), loff, w0 = 0;
	Tensor hint, xlast, xblast, wslice, xsub, fcvec;

	normstep(&st->xb, &st->x, &ai->mtp_pre_fc_norm_embed, pool.ntokens, tid, nactive, &localsense);
	hint = tensorvec(pool.mtp_h_in, F32, hdim);
	normstep(ai->arch == AQWEN4 ? &st->hcnormed : &st->xb2, &hint, &ai->mtp_pre_fc_norm_hidden, pool.ntokens, tid, nactive, &localsense);

	if(ai->arch == AQWEN4){
		mtpfusion4(s, tid, nactive, &localsense);
		if(gpu.mtp != nil && gpu.mtp(s, tid, nactive, &localsense))
			return;
		for(l = 0; l < (int)ai->mtp_nlayers; l++){
			lw = &ai->mtp_layers[l];
			loff = (vlong)l * ai->nkvheads * ai->maxseq;
			grread(s, &lw->attnhc, (float*)st->hcx.data, pool.ntokens, tid, nactive, &localsense);
			attnstep(s, lw, &s->mtp_kcache, &s->mtp_vcache, loff, l, 1, tid, nactive, &localsense);
			grwrite(s, pool.ntokens, tid, nactive, &localsense);
			grread(s, &lw->mlphc, (float*)st->hcx.data, pool.ntokens, tid, nactive, &localsense);
			ffnstep(s, lw, tid, nactive, &localsense);
			grwrite(s, pool.ntokens, tid, nactive, &localsense);
		}
		if(!pool.mtp_prefill){
			float *hlast = (float*)st->hcx.data + (vlong)(pool.ntokens - 1) * hdim;
			if(tid == 0 && pool.mtp_h_out != nil)
				memmove(pool.mtp_h_out, hlast, (ulong)hdim * sizeof(float));
			grread(s, &ai->mtphcmix, hlast, 1, tid, nactive, &localsense);
			xblast = tensorvec(st->xb.data, F32, dim);
			clsstep(s, (float*)st->logits.data, &xblast, 1, tid, nactive, &localsense);
		}
		return;
	}

	if(b->r1 > b->r0){
		for(t = 0; t < pool.ntokens; t++){
			float *fct = s->mtp_fc_in + (vlong)t * 2 * dim;
			memmove(fct + b->r0, (float*)st->xb.data + (vlong)t * dim + b->r0, (ulong)(b->r1 - b->r0) * sizeof(float));
			memmove(fct + dim + b->r0, (float*)st->xb2.data + (vlong)t * dim + b->r0, (ulong)(b->r1 - b->r0) * sizeof(float));
		}
	}
	barriersync(tid, nactive, &localsense, nil, &pool.metrics[tid].syncnorm);

	if(gpu.mtpfc == nil || !gpu.mtpfc(s, tid, nactive, &localsense)){
		w0 = wallstart(tid);
		if(b->r1 > b->r0){
			wslice = tensorshard(&ai->mtp_fc, tid, b->r0, b->r1);
			for(t = 0; t < pool.ntokens; t++){
				xsub = tensorvec((float*)st->x.data + (vlong)t * dim + b->r0, F32, b->r1 - b->r0);
				fcvec = tensorvec(s->mtp_fc_in + (vlong)t * 2 * dim, F32, 2 * dim);
				gemv(&xsub, &wslice, &fcvec);
			}
		}
		barriersync(tid, nactive, &localsense, nil, &pool.metrics[tid].syncnorm);
		metricstep(tid, M_MTPFC, s, nil, &w0, 0);
	}

	if(gpu.mtp != nil && gpu.mtp(s, tid, nactive, &localsense))
		return;

	for(l = 0; l < (int)ai->mtp_nlayers; l++){
		lw = &ai->mtp_layers[l];
		loff = (vlong)l * ai->nkvheads * ai->maxseq;
		fullattnlayerstep(s, lw, &s->mtp_kcache, &s->mtp_vcache, loff, l, -1, tid, nactive, &localsense);
	}

	if(!pool.mtp_prefill){
		xlast = tensorvec((float*)st->x.data + ((vlong)(pool.ntokens - 1) * dim), F32, dim);
		xblast = tensorvec(st->xb.data, F32, dim);
		normstep(&xblast, &xlast, &ai->mtp_norm, 1, tid, nactive, &localsense);
		if(tid == 0 && pool.mtp_h_out != nil)
			memmove(pool.mtp_h_out, xblast.data, (ulong)dim * sizeof(float));
		clsstep(s, (float*)st->logits.data, &xblast, 1, tid, nactive, &localsense);
	}
}

static void
mtprun(AISession *s, u32int *tokens, int ntokens, int mtppos, float *hin, float *hout, int prefillonly)
{
	pool.taskmode = TASK_MTP;
	pool.mtp_prefill = prefillonly;
	pool.draftvocab = (!prefillonly && !s->mtpbypass) ? s->draftvocab : 0;
	pool.mtp_h_in = hin;
	pool.mtp_h_out = hout;

	embedandrun(s, tokens, ntokens, mtppos);

	pool.taskmode = TASK_FORWARD;
	pool.mtp_prefill = 0;
	pool.draftvocab = 0;
}

int
aiprefillchunk(AISession *s, u32int *tokens, int ntokens)
{
	AI *ai = s->ai;
	vlong hdim = mtphdim(ai);
	float *prevh = nil, *hbuf = nil, *hsrc;
	int off, chunk, mtpchunk;

	assert(s != nil && tokens != nil && ntokens > 0 && (ntokens <= PREFILL_CHUNK || s->ai->arch == ACHONK));
	s->mtp_qhead = 0;
	s->mtp_qtail = 0;
	s->mtp_has_pending = 0;

	if(ai->arch != ACHONK && ai->mtp_nlayers > 0 && s->mtp_k > 0 && s->mtp_h_valid && s->mtp_h != nil){
		prevh = malloc((ulong)hdim * sizeof(float));
		if(prevh != nil)
			memmove(prevh, s->mtp_h, (ulong)hdim * sizeof(float));
	}
	if(aiforward(s, tokens, ntokens, s->pos) == nil){
		free(prevh);
		return -1;
	}
	if(ai->arch != ACHONK && ai->mtp_nlayers > 0 && s->mtp_k > 0){
		mtpchunk = (ai->hccount > 0 && MOE_CHUNK / (int)ai->hccount < MTP_CHUNK)
			? (MOE_CHUNK / (int)ai->hccount) : MTP_CHUNK;
		hsrc = (ai->arch == AQWEN4) ? (float*)s->state.hcx.data : (float*)s->state.xb.data;
		if(ntokens > 1){
			hbuf = malloc((ulong)((vlong)(ntokens - 1) * hdim * sizeof(float)));
			if(hbuf != nil)
				memmove(hbuf, hsrc, (ulong)((vlong)(ntokens - 1) * hdim * sizeof(float)));
		}
		if(prevh != nil && (ntokens == 1 || hbuf != nil))
			mtprun(s, &tokens[0], 1, s->pos - 1, prevh, nil, 1);
		if(hbuf != nil){
			for(off = 0; off < ntokens - 1; off += mtpchunk){
				chunk = ntokens - 1 - off;
				if(chunk > mtpchunk)
					chunk = mtpchunk;
				mtprun(s, &tokens[1 + off], chunk, s->pos + off, hbuf + (vlong)off * hdim, nil, 1);
			}
			free(hbuf);
		}
		s->mtp_pos = (int)s->pos + ntokens - 1;
	}
	free(prevh);

	s->pos += ntokens;
	for(off = 0; off < ntokens; off++){
		rephistpush(s, tokens[off]);
		if(s->tokhist != nil && s->pos - ntokens + off < s->ai->maxseq){
			u32int p = s->pos - ntokens + off;
			if((int)p != s->tokhistlen)
				s->tokhiststart = (int)p;
			s->tokhist[p] = tokens[off];
			s->tokhistlen = (int)p + 1;
		}
	}
	return 0;
}

int
aiprefill(AISession *s, u32int *tokens, int ntokens)
{
	int off, chunk, maxchunk;

	assert(s != nil && tokens != nil && ntokens > 0);
	/* Self-contained prefill (no interleaved decode): no promote throttling. */
	pool.prefillinterleave = 0;
	if((vlong)s->pos + ntokens > s->maxseq){
		fprint(2, "aifs: prefill rejected: pos %ud + %d tokens would exceed maxseq %d\n", s->pos, ntokens, s->maxseq);
		return -1;
	}
	for(off = 0; off < ntokens; off += chunk){
		if(s->abort)
			return PREFILLABORT;
		maxchunk = PREFILL_CHUNK;
#ifdef USE_GPU
		if(s->ai->arch == ACHONK){
			char *pe = getenv("AIGPU_PFB");
			maxchunk = 8192;
			if(pe != nil && atoi(pe) >= 256)
				maxchunk = atoi(pe);
			if(maxchunk > 8192)
				maxchunk = 8192;
		} else if(off == 0 && ntokens > PREFILLCOLDCHUNK && gpumoecachecold())
			maxchunk = PREFILLCOLDCHUNK;
#endif
		chunk = ntokens - off;
		if(chunk > maxchunk)
			chunk = maxchunk;
		if(aiprefillchunk(s, tokens + off, chunk) < 0)
			return -1;
	}
	return 0;
}

static u32int
draftcpupick(float *lg, u32int pend, u32int sstart, u32int nvocab, int wantp1, float *p1out)
{
	u32int r[2][2] = { { 0, pend }, { sstart, nvocab } }, i, best = 0;
	float maxv = lg[0], cut, sumexp = 0.0f;
	int k;

	for(k = 0; k < 2; k++){
		for(i = r[k][0]; i < r[k][1]; i++)
			if(lg[i] > maxv){ maxv = lg[i]; best = i; }
	}
	if(wantp1){
		cut = maxv - 12.0f;
		for(k = 0; k < 2; k++){
			for(i = r[k][0]; i < r[k][1]; i++)
				if(lg[i] > cut)
					sumexp += (float)exp((double)(lg[i] - maxv));
		}
		*p1out = (sumexp > 0.0f) ? (1.0f / sumexp) : 1.0f;
	}
	return best;
}

static void
mtpidxsync(AISession *s, int restore)
{
	vlong sz;

	if(s->ai->arch != AQWEN4 || s->ai->idxnheads == 0)
		return;
	if(s->gpusessid > 0 && gpu.mtpidxsync != nil){
		gpu.mtpidxsync(s, restore);
		return;
	}
	sz = idxkrawsize(s->ai, (int)s->ai->mtp_nlayers);
	if(s->mtpidxkraw != nil && s->mtpidxkrawbak != nil && sz > 0)
		memmove(restore ? s->mtpidxkraw : s->mtpidxkrawbak,
			restore ? s->mtpidxkrawbak : s->mtpidxkraw, (ulong)sz);
}

static int
mtpdraft(AISession *s, u32int *tok, SampleDist *qdist, int k)
{
	AI *ai = s->ai;
	vlong hdim = mtphdim(ai);
	float hcurbuf[2048], hnextbuf[2048], *hcur, *hnext, cump = 1.0f, p1 = 1.0f;
	float taueff = 0.45f * (1.25f - 0.5f * s->mtp_ema_acc);
	int stochastic = (s->config.° > 0.0f && s->config.topk != 1 && qdist != nil);
	int mtpgpu = (gpu.mtpready != nil && gpu.mtpready(s));
	int usegpuarg = (!stochastic && mtpgpu);
	/* The topk<=64 cap is stale: the GPU topk path returns 256 candidates
	 * (clstopkreduce via gpuargmax=2) and the consumption below calls
	 * distfromgpu with ncand=256. For any topk the 256-candidate path is
	 * exactly equivalent to full readback: distfromgpu caps the heap at
	 * min(topk,256), the distfromlogits fallback at min(topk,TOPKMAX=256,
	 * nvocab), and nvocab>=256 always, so both yield identical top-K
	 * candidates and distribution (top-256 is a superset of top-K for K<=256).
	 * Dropping it lets stochastic topk>64 sessions draft from the 2KB top-256
	 * readback instead of a full-vocab one per draft step. reppen>1 still
	 * needs full readback (penalty must apply before top-K selection). Keep in
	 * sync with the verify gate's usegputopk: grep topk<=64 finds exactly two. */
	int usegputopk = (stochastic && mtpgpu && s->config.reppen <= 1.0f && s->config.topk > 1);
	u32int pend, sstart, dtok;
	int d, ndraft = 0, saved = 0;

	if(hdim <= nelem(hcurbuf)){
		hcur = hcurbuf;
		hnext = hnextbuf;
	} else {
		hcur = malloc((ulong)hdim * sizeof(float));
		hnext = malloc((ulong)hdim * sizeof(float));
		if(hcur == nil || hnext == nil){
			free(hcur);
			free(hnext);
			return -1;
		}
	}
	memmove(hcur, s->mtp_h, (ulong)hdim * sizeof(float));
	if(taueff < 0.25f) taueff = 0.25f;
	if(taueff > 0.70f) taueff = 0.70f;
	draftvocabrange(ai, s->draftvocab, s->mtpbypass, &pend, &sstart);
	/* The split classifier (wcls1 on cpu, gpufinalclsrun on gpu) never scores the
	 * gap, so its slots hold stale or uninitialized values. Poison them once per
	 * call: nothing rewrites the gap during the draft loop, and the cpu
	 * distfromlogits path below scans the full row. */
	if(pend < sstart){
		float *lg = (float*)s->state.logits.data;
		u32int i;

		for(i = pend; i < sstart; i++)
			lg[i] = -1e30f;
	}

	for(d = 0; d < k; d++){
		int wantp1 = (!s->mtp_fixed && d + 1 < k && taueff > 0.0f);

		/* Snapshot MTP QSA raw keys after committed step d=0 before draft steps mutate them. */
		if(d == 1 && !saved){
			mtpidxsync(s, 0);
			saved = 1;
		}
		pool.gpuargmax = usegpuarg ? 1 : usegputopk ? 2 : 0;
		pool.gpuwantp1 = usegpuarg && wantp1;
		mtprun(s, &tok[d], 1, s->mtp_pos + d, hcur, hnext, 0);
		pool.gpuargmax = 0;
		pool.gpuwantp1 = 0;

		if(stochastic){
			if(usegputopk)
				distfromgpu(s, pool.gputopkv, pool.gputopki, 256, &qdist[d]);
			else
				distfromlogits(s, (float*)s->state.logits.data, (int)ai->nvocab, 1, &qdist[d]);
			dtok = distsample(s, &qdist[d]);
			p1 = distprob(&qdist[d], dtok);
		} else if(usegpuarg){
			dtok = (u32int)pool.gpuargmaxout[0];
			p1 = pool.gpup1out;
		} else {
			dtok = draftcpupick((float*)s->state.logits.data, pend, sstart, ai->nvocab, wantp1, &p1);
		}
		tok[1 + d] = dtok;
		ndraft++;
		if(dtok == ai->eos || dtok == ai->imend)
			break;
		if(wantp1){
			cump *= p1;
			if(cump < taueff)
				break;
		}
		memmove(hcur, hnext, (ulong)hdim * sizeof(float));
	}
	if(saved)
		mtpidxsync(s, 1);
	if(hcur != hcurbuf){
		free(hcur);
		free(hnext);
	}
	return ndraft;
}

static int
dflashselect(AISession *s, u32int *tok, SampleDist *qdist, int npred, float *predh, float *topkv, int *topki)
{
	AI *ai = s->ai;
	DFlashModel *df = ai->dflash;
	int dim = (int)df->dmodel, rank = (int)df->selector_rank, selk = (int)df->selector_top_k;
	float temp, selh[512], predrow[512], succrow[512], scores[DFLASH_MAX_TOPK];
	int stochastic;
	float cump = 1.0f, taueff = 0.25f * (1.25f - 0.5f * s->mtp_ema_acc);
	vlong pbytes = tensorbytes(df->sel_pred.kind, 1, rank);
	vlong sbytes = tensorbytes(df->sel_succ.kind, 1, rank);
	SampleCand heap[DFLASH_MAX_TOPK], sheap[DFLASH_MAX_TOPK];
	int e, c, r;

	effsampling(s, &temp, nil);
	stochastic = (temp > 0.0f && s->config.topk != 1 && qdist != nil);

	assert(selk > 0 && selk <= DFLASH_MAX_TOPK && rank > 0 && rank <= 512);
	assert(npred > 0 && npred < DFLASH_MAX_BLK);
	if(taueff < 0.12f) taueff = 0.12f;
	if(taueff > 0.35f) taueff = 0.35f;

	for(e = 0; e < npred; e++){
		Tensor hv = tensorvec(predh + (vlong)e * dim, F32, dim);
		Tensor ov = tensorvec(selh, F32, rank);
		u32int predid = tok[e], dtok;
		float p1 = 1.0f;

		topkfromcands(topkv + e * 256, topki + e * 256, 256, heap, selk);
		gemv(&ov, &df->sel_hproj, &hv);
		tensorcopyf32(predrow, (uchar*)df->sel_pred.data + (vlong)predid * pbytes, df->sel_pred.kind, rank);
		for(r = 0; r < rank; r++)
			predrow[r] *= selh[r];

		for(c = 0; c < selk; c++){
			float dot = 0.0f;
			tensorcopyf32(succrow, (uchar*)df->sel_succ.data + (vlong)heap[c].id * sbytes, df->sel_succ.kind, rank);
			for(r = 0; r < rank; r++)
				dot += predrow[r] * succrow[r];
			scores[c] = heap[c].v + dot;
		}

		if(!stochastic){
			int best = 0;
			for(c = 1; c < selk; c++)
				if(scores[c] > scores[best])
					best = c;
			dtok = heap[best].id;
			if(!s->mtp_fixed && e + 1 < npred){
				float maxs = scores[best], sum = 0.0f;
				for(c = 0; c < selk; c++)
					if(scores[c] > maxs - 12.0f)
						sum += (float)exp((double)(scores[c] - maxs));
				p1 = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
			}
		} else {
			int j;
			for(c = 0; c < selk; c++){
				SampleCand tmp;
				tmp.v = scores[c];
				tmp.id = heap[c].id;
				j = c - 1;
				while(j >= 0 && sheap[j].v < tmp.v){
					sheap[j + 1] = sheap[j];
					j--;
				}
				sheap[j + 1] = tmp;
			}
			toppdist(s, sheap, selk, temp, &qdist[e]);
			dtok = distsample(s, &qdist[e]);
			p1 = distprob(&qdist[e], dtok);
		}
		tok[1 + e] = dtok;
		if(dtok == ai->eos || dtok == ai->imend)
			return e + 1;
		if(!s->mtp_fixed && e + 1 < npred){
			cump *= p1;
			if(cump < taueff)
				return e + 1;
		}
	}
	return npred;
}

static void
tokhistpush(AISession *s, u32int pos, u32int tok)
{
	if(s->tokhist == nil || pos >= s->ai->maxseq)
		return;
	if((int)pos != s->tokhistlen)
		s->tokhiststart = (int)pos;
	s->tokhist[pos] = tok;
	s->tokhistlen = (int)pos + 1;
}

static int
ngramdraft(AISession *s, u32int *tok, SampleDist *qdist, int k)
{
	AI *ai = s->ai;
	int pos = (int)s->pos, start = s->tokhiststart, i, d, avail, ndraft;
	int stochastic = (s->config.° > 0.0f && s->config.topk != 1 && qdist != nil);
	/* Require a longer verbatim prefix under stochastic sampling so point-mass
	 * n-gram proposals only fire on high-confidence copies instead of displacing
	 * DFlash2's calibrated nucleus distribution. */
	int n = stochastic ? 6 : 4;
	u32int *h = s->tokhist;

	if(h == nil || s->tokhistlen != pos || pos - start < n + 3 || k < 3)
		return 0;
	for(i = pos - n - 3; i >= start; i--){
		if(h[i + n - 1] != tok[0])
			continue;
		for(d = 0; d < n - 1; d++)
			if(h[i + d] != h[pos - (n - 1) + d])
				break;
		if(d == n - 1){
			avail = pos - (i + n);
			ndraft = (avail < k) ? avail : k;
			for(d = 0; d < ndraft; d++){
				u32int dtok = h[i + n + d];
				tok[1 + d] = dtok;
				if(stochastic){
					qdist[d].n = 1;
					qdist[d].c[0].id = dtok;
					qdist[d].c[0].v = 1.0f;
				}
				if(dtok == ai->eos || dtok == ai->imend)
					return d + 1;
			}
			return ndraft;
		}
	}
	return 0;
}

static int
dflashready(AISession *s)
{
	if(s == nil || s->ai == nil || s->ai->dflash == nil)
		return 0;
	if(s->gpusessid > 0)
		return gpu.dflashready != nil && gpu.dflashready(s);
	return cpudflashready(s);
}

static int
dflashdraft(AISession *s, u32int *tok, SampleDist *qdist, int k)
{
	AI *ai = s->ai;
	DFlashModel *df = ai->dflash;
	int blk = k + 1, dim = (int)ai->dmodel, t, ndraft;
	float *xembed, *predh, *topkv;
	int *topki;

	assert(df != nil && blk >= 2 && blk <= DFLASH_MAX_BLK);
	xembed = malloc((ulong)((vlong)blk * dim * sizeof(float)));
	predh = malloc((ulong)((vlong)k * dim * sizeof(float)));
	topkv = malloc((ulong)((vlong)k * 256 * sizeof(float)));
	topki = malloc((ulong)((vlong)k * 256 * sizeof(int)));
	if(xembed == nil || predh == nil || topkv == nil || topki == nil){
		free(xembed);
		free(predh);
		free(topkv);
		free(topki);
		return -1;
	}
	tensorcopyf32(xembed, embedrow(ai, tok[0]), ai->tokenembeddingtable.kind, dim);
	for(t = 1; t < blk; t++)
		tensorcopyf32(xembed + (vlong)t * dim, embedrow(ai, df->mask_token_id), ai->tokenembeddingtable.kind, dim);

	if(s->gpusessid > 0 && gpu.dflashdraft != nil)
		gpu.dflashdraft(s, xembed, (int)s->pos, blk, predh, topkv, topki);
	else
		cpudflashdraft(s, xembed, (int)s->pos, blk, predh, topkv, topki);
	ndraft = dflashselect(s, tok, qdist, k, predh, topkv, topki);

	free(xembed);
	free(predh);
	free(topkv);
	free(topki);
	return ndraft;
}

static void
gdnrollback(AISession *s, int ncommit)
{
	vlong statesz, convsz, pconvsz, idxsz;

	assert(s->gpusessid <= 0);
	if(s->ai->plefd >= 0)
		memmove(s->pletokhist, s->plehistbak[ncommit], sizeof(s->pletokhist));
	pconvsz = pleconvsize(s->ai);
	if(s->pleconv != nil && s->pleconvbak != nil && pconvsz > 0)
		memmove(s->pleconv, (uchar*)s->pleconvbak + (vlong)ncommit * pconvsz, (ulong)pconvsz);
	idxsz = idxkrawsize(s->ai, s->state.nfull);
	if(s->idxkraw != nil && s->idxkrawbak != nil && idxsz > 0)
		memmove(s->idxkraw, (uchar*)s->idxkrawbak + (vlong)ncommit * idxsz, (ulong)idxsz);
	if(s->state.gdn_state.data == nil)
		return;
	statesz = (vlong)s->state.gdn_state.rows * s->state.gdn_state.cols * sizeof(float);
	convsz = (vlong)s->state.gdn_conv.rows * s->state.gdn_conv.cols * sizeof(float);
	if(s->gdn_state_bak != nil && statesz > 0)
		memmove(s->state.gdn_state.data, (uchar*)s->gdn_state_bak + (vlong)ncommit * statesz, (ulong)statesz);
	if(s->gdn_conv_bak != nil && convsz > 0)
		memmove(s->state.gdn_conv.data, (uchar*)s->gdn_conv_bak + (vlong)ncommit * convsz, (ulong)convsz);
}

static int
mtpverifycommit(AISession *s, u32int *tok, const SampleDist *qdist, int ndraft, int fromngram)
{
	AI *ai = s->ai;
	vlong hdim = mtphdim(ai);
	int d, nacc = 0, hiteos = 0, ncommit;
	int nextbypass = indraftgap(ai, s->draftvocab, tok[0]);
	int stochastic = (s->config.° > 0.0f && s->config.topk != 1 && qdist != nil);
	int usegpuarg = (!stochastic && (s->config.° <= 0.0f || s->config.topk == 1) && s->config.reppen <= 1.0f && gpu.spineready != nil && gpu.spineready(s));
	/* The topk<=64 cap is stale: the GPU topk path returns 256 candidates
	 * (clstopkreduce) and the consumption sites below pass ncand=256. For any
	 * topk the 256-candidate path is exactly equivalent to full readback:
	 * distfromgpu caps the heap at min(topk,256), distfromlogits at
	 * min(topk,TOPKMAX=256,nvocab), and nvocab>=256 always, so both yield the
	 * identical top-K candidates and distribution (top-256 is a superset of
	 * top-K for K<=256). Same argument as the draft gate's usegputopk and the
	 * batch verify path (aistepbatch); keep the two usegputopk gates in sync
	 * (grep topk<=64 finds exactly these two). Dropping it lets solo sessions
	 * with topk>64 take the 2KB top-256 readback instead of a full-vocab one
	 * per draft position. reppen>1 still needs full readback (penalty must
	 * apply before top-K selection); greedy is unaffected (usegpuarg). */
	int usegputopk = (!usegpuarg && s->config.reppen <= 1.0f && s->config.topk > 1 && gpu.spineready != nil && gpu.spineready(s));
	u32int target;
	float *href, *hsrc;

	pool.verify_mode = 1;
	pool.verify_logits = s->verify_logits;
	pool.gpuargmax = usegpuarg ? 1 : usegputopk ? 2 : 0;
	pool.gpuwantp1 = 0;
	if(aiforward(s, tok, 1 + ndraft, s->pos) == nil){
		pool.verify_mode = 0;
		pool.gpuargmax = 0;
		return -1;
	}
	pool.verify_mode = 0;
	pool.gpuargmax = 0;

	s->mtp_qhead = 0;
	s->mtp_qtail = 0;
	for(d = 0; d < ndraft; d++){
		int accepted;
		s->mtp_drafted_pos[d]++;
		if(stochastic){
			SampleDist pdist;
			if(usegputopk)
				distfromgpu(s, pool.gputopkv + d * 256, pool.gputopki + d * 256, 256, &pdist);
			else
				distfromlogits(s, s->verify_logits + (vlong)d * ai->nvocab, (int)ai->nvocab, 1, &pdist);
			accepted = specaccept(s, tok[1 + d], &qdist[d], &pdist, &target);
			if(accepted)
				target = tok[1 + d];
		} else {
			if(usegpuarg)
				target = (u32int)pool.gpuargmaxout[d];
			else if(usegputopk)
				target = samplegputopk(s, pool.gputopkv + d * 256, pool.gputopki + d * 256, 256);
			else
				target = samplelogits(s, s->verify_logits + (vlong)d * ai->nvocab);
			accepted = (target == tok[1 + d]);
		}
		if(indraftgap(ai, s->draftvocab, target))
			nextbypass = 1;
		if(accepted){
			s->mtp_queue[s->mtp_qtail++] = tok[1 + d];
			s->mtp_accepted_pos[d]++;
			nacc++;
			if(tok[1 + d] == ai->eos || tok[1 + d] == ai->imend){
				hiteos = 1;
				break;
			}
			rephistpush(s, tok[1 + d]);
			if(ai->thinkend > 0 && tok[1 + d] == ai->thinkend){
				s->inthink = 0;
				if(s->config.phasesplit)
					break;
			} else if(ai->thinkstart > 0 && tok[1 + d] == ai->thinkstart){
				s->inthink = 1;
			}
		} else {
			s->mtp_pending_tok = target;
			s->mtp_has_pending = 1;
			break;
		}
	}
	s->mtpbypass = nextbypass;
	/* Do not commit accepted EOS/imend into KV/DeltaNet state (matches non-MTP). */
	ncommit = hiteos ? (nacc - 1) : nacc;

	s->mtp_drafted += ndraft;
	s->mtp_accepted += nacc;
	if(ndraft > 0)
		s->mtp_ema_acc = 0.8f * s->mtp_ema_acc + 0.2f * ((float)nacc / (float)ndraft);

	if(s->gpusessid > 0){
		if(ncommit < ndraft && ai->plefd >= 0)
			memmove(s->pletokhist, s->plehistbak[ncommit], sizeof(s->pletokhist));
		if(ndraft > 0 && gpu.gdncommitslot != nil)
			gpu.gdncommitslot(s, 0, ncommit, ncommit < ndraft);
	} else if(ncommit < ndraft){
		gdnrollback(s, ncommit);
	}

	hsrc = (ai->arch == AQWEN4) ? (float*)s->state.hcx.data : (float*)s->state.xb.data;
	if(ai->mtp_nlayers > 0 && s->mtp_h != nil){
		memmove(s->mtp_h, hsrc + (vlong)ncommit * hdim, (ulong)hdim * sizeof(float));
		s->mtp_h_valid = 1;
	}
	if(usegpuarg){
		if(!hiteos && !s->mtp_has_pending){
			s->mtp_pending_tok = (u32int)pool.gpuargmaxout[ncommit];
			s->mtp_has_pending = 1;
		}
	} else if(usegputopk){
		if(!hiteos && !s->mtp_has_pending){
			s->mtp_pending_tok = samplegputopk(s, pool.gputopkv + ncommit * 256, pool.gputopki + ncommit * 256, 256);
			s->mtp_has_pending = 1;
		}
	} else {
		memmove(s->state.logits.data, s->verify_logits + (vlong)ncommit * ai->nvocab, (ulong)((vlong)ai->nvocab * sizeof(float)));
	}

	if(ai->dflash != nil && dflashready(s)){
		if(s->gpusessid > 0 && gpu.dflashctx != nil)
			gpu.dflashctx(s, (int)s->pos, 1 + ncommit);
		else
			cpudflashctx(s, (int)s->pos, 1 + ncommit);
		s->dflash_ctx_pos = (int)s->pos + 1 + ncommit;
	} else if(ai->mtp_nlayers > 0 && ncommit > 0){
		href = malloc((ulong)((vlong)ncommit * hdim * sizeof(float)));
		if(href != nil){
			memmove(href, hsrc, (ulong)((vlong)ncommit * hdim * sizeof(float)));
			mtprun(s, &tok[1], ncommit, s->pos, href, nil, 1);
			free(href);
		}
	}

	s->ngramskip = (fromngram && nacc == 0) ? 1 : 0;
	for(d = 0; d <= ncommit; d++)
		tokhistpush(s, s->pos + (u32int)d, tok[d]);
	s->pos += 1 + ncommit;
	s->mtp_pos = (int)s->pos - 1;
	return 0;
}

void
aisamplepending(AISession *s)
{
	assert(s != nil && s->state.logits.data != nil);
	if(!s->mtp_has_pending && s->mtp_qhead == s->mtp_qtail){
		s->mtp_pending_tok = aisample(s);
		s->mtp_has_pending = 1;
	}
}

static float *batchlogits;
static vlong batchlogitscap;
static int batchlogitsensure(vlong rows, vlong nvocab);

vlong
aistep(AISession *s)
{
	AI *ai = s->ai;
	u32int tok[MTP_MAX_DRAFT + 1];
	SampleDist qdist[MTP_MAX_DRAFT];
	int usedflash, usemtp, usespec, k, ndraft, fromngram;

	assert(s != nil && s->pos > 0 && s->pos < ai->maxseq);
	if(s->mtp_qhead < s->mtp_qtail)
		return (vlong)s->mtp_queue[s->mtp_qhead++];

	usedflash = (s->mtp_k > 0 && dflashready(s));
	usemtp = (!usedflash && ai->mtp_nlayers > 0 && s->mtp_k > 0 &&
		(ai->arch == ACHONK ? s->ch_mtph_valid : s->mtp_h_valid));
	usespec = usedflash || usemtp;
	tok[0] = s->mtp_has_pending ? s->mtp_pending_tok : aisample(s);
	s->mtp_has_pending = 0;
	if(tok[0] == ai->eos || tok[0] == ai->imend)
		return (vlong)tok[0];
	if(ai->thinkend > 0 && tok[0] == ai->thinkend)
		s->inthink = 0;
	else if(ai->thinkstart > 0 && tok[0] == ai->thinkstart)
		s->inthink = 1;
	rephistpush(s, tok[0]);
	if(usemtp && ai->arch != ACHONK && indraftgap(ai, s->draftvocab, tok[0]))
		s->mtpbypass = 1;

	k = usespec ? s->mtp_k : 0;
	if(usedflash && k > (int)ai->dflash->block_size - 1)
		k = (int)ai->dflash->block_size - 1;
	if(k > MTP_MAX_DRAFT)
		k = MTP_MAX_DRAFT;
	if((int)(s->pos + 1 + k) > (int)ai->maxseq)
		k = (int)ai->maxseq - (int)s->pos - 1;
	if(ai->arch == ACHONK && usemtp && k > 0){
		int j, acc = 0, nt;
		u32int nexttok;
		float *vlogits;
		s->mtp_qhead = 0;
		s->mtp_qtail = 0;
		ndraft = 0;
		if(chonkmtpstep(s, tok[0], k, tok + 1, &ndraft) < 0)
			return -1;
		nt = ndraft + 1;
		if(batchlogitsensure(nt, (vlong)ai->nvocab) < 0)
			return -1;
		vlogits = batchlogits;
		if(chonkverifyfwd(s, tok, nt, s->pos, vlogits) < 0)
			return -1;
		for(j = 0; j < nt; j++){
			tokhistpush(s, s->pos, tok[j]);
			s->pos++;
			memmove(s->state.logits.data, vlogits + (vlong)j * ai->nvocab, (ulong)ai->nvocab * sizeof(float));
			nexttok = aisample(s);
			if(j < ndraft){
				s->mtp_drafted_pos[j]++;
				if(nexttok == tok[j + 1]){
					s->mtp_accepted_pos[j]++;
					acc++;
					if(nexttok == ai->eos || nexttok == ai->imend)
						break;
					rephistpush(s, nexttok);
					if(s->mtp_qtail < nelem(s->mtp_queue))
						s->mtp_queue[s->mtp_qtail++] = nexttok;
					continue;
				}
			}
			s->mtp_pending_tok = nexttok;
			s->mtp_has_pending = 1;
			break;
		}
		if(acc < nt - 1)
			chonkverifyrollback(s, acc, nt);
		if(ndraft > 0){
			s->mtp_drafted += ndraft;
			s->mtp_accepted += acc;
		}
		return (vlong)tok[0];
	}
	if(k <= 0){
		if(aiforward(s, &tok[0], 1, s->pos) == nil)
			return -1;
		tokhistpush(s, s->pos, tok[0]);
		s->pos++;
		if(usemtp)
			s->mtp_pos = (int)s->pos - 1;
		return (vlong)tok[0];
	}

	fromngram = 0;
	ndraft = (!s->ngramskip) ? ngramdraft(s, tok, qdist, k) : 0;
	if(ndraft > 0)
		fromngram = 1;
	else
		ndraft = usedflash ? dflashdraft(s, tok, qdist, k) : mtpdraft(s, tok, qdist, k);
	if(ndraft < 0 || mtpverifycommit(s, tok, qdist, ndraft, fromngram) < 0)
		return -1;
	return (vlong)tok[0];
}

static int
batchtokbudget(void)
{
	static int cached = -1;
	if(cached < 0){
		char *e = getenv("AI_TOKBUDGET");
		int v = (e != nil && e[0] != '\0') ? atoi(e) : TOKBUDGET;
		if(v < 1)
			v = TOKBUDGET;
		if(v > MAXBATCHTOK)
			v = MAXBATCHTOK;
		cached = v;
	}
	return cached;
}

static int
batchlogitsensure(vlong rows, vlong nvocab)
{
	vlong need = rows * nvocab;
	float *nb;

	if(batchlogitscap >= need)
		return 0;
	nb = realloc(batchlogits, (ulong)need * sizeof(float));
	if(nb == nil)
		return -1;
	batchlogits = nb;
	batchlogitscap = need;
	return 0;
}

int
aistepbatch(AISession **sess, int nbatch, vlong *tokout)
{
	AI *ai;
	AISession *gsess[MAXBATCH];
	u32int gtok0[MAXBATCH], flattoks[MAXBATCHTOK];
	SampleDist qdist[MAXSPECBATCH][MTP_MAX_DRAFT];
	int gpos[MAXBATCH], gntok[MAXBATCH], gtoff[MAXBATCH], gndraft[MAXBATCH], gfromng[MAXBATCH], dfntok[MAXBATCH];
	int b, d, ng = 0, tot = 0, anyfull = 0, allgreedy = 1, argmode = 0, tokbudget = batchtokbudget();

	assert(sess != nil && tokout != nil && nbatch >= 2 && nbatch <= MAXBATCH);
	ai = sess[0]->ai;

	for(b = 0; b < nbatch; b++){
		AISession *s = sess[b];
		u32int t;

		assert(s != nil && s->pos > 0 && s->pos < ai->maxseq);
		assert(s->mtp_qhead == s->mtp_qtail && s->mtp_has_pending);
		t = s->mtp_pending_tok;
		s->mtp_has_pending = 0;
		tokout[b] = (vlong)t;
		if(t == ai->eos || t == ai->imend)
			continue;
		if(ai->thinkend > 0 && t == ai->thinkend)
			s->inthink = 0;
		else if(ai->thinkstart > 0 && t == ai->thinkstart)
			s->inthink = 1;
		rephistpush(s, t);
		gsess[ng] = s;
		gtok0[ng] = t;
		gpos[ng] = (int)s->pos;
		ng++;
	}

	if(ng == 0)
		return 0;
	if(ng == 1){
		if(aiforward(gsess[0], &gtok0[0], 1, gpos[0]) == nil)
			return -1;
		tokhistpush(gsess[0], (u32int)gpos[0], gtok0[0]);
		gsess[0]->pos++;
		gsess[0]->mtp_pending_tok = aisample(gsess[0]);
		gsess[0]->mtp_has_pending = 1;
		return 0;
	}

	/* Scale the draft budget with the number of active sessions. The fixed
	 * TOKBUDGET gave B=8 a single draft token per session (16/8-1), but the
	 * verify GEMMs are weight-bound: the dominant per-step cost is reading the
	 * weights once, not per-token compute, so extra verify tokens are nearly
	 * free while raising the acceptance ceiling. 4*ng keeps ~3 draft tokens
	 * per session at every batch size. Tradeoff: rejected drafts still ride
	 * the forward, so low-acceptance sessions burn the extra verify compute,
	 * and attention/KV-write cost grows linearly with total tokens; MAXBATCHTOK
	 * bounds both. AI_TOKBUDGET still overrides upward (batchtokbudget caps at
	 * MAXBATCHTOK). */
	if(4 * ng > tokbudget && 4 * ng <= MAXBATCHTOK)
		tokbudget = 4 * ng;

	{
		u32int ltok[MAXBATCH][MTP_MAX_DRAFT + 1];
		AISession *dfsess[MAXSPECBATCH];
		int dfmap[MAXSPECBATCH], dfctxpos[MAXSPECBATCH], dfblks[MAXSPECBATCH];
		int ndf = 0, dftot = 0, dfpredtot = 0, j;

		for(b = 0; b < ng; b++){
			AISession *s = gsess[b];
			int usedflash = (s->mtp_k > 0 && dflashready(s));
			int kb = 0, nd = 0, fromng = 0;

			/* Per-session eligibility for the GPU sampling path. The old gate
			 * (topk>1 && topk<=64) forced a full-vocab readback for the ENTIRE
			 * batch when one session fell outside: a topk=128 session or a lone
			 * greedy neighbour cost every session ~nvocab*4 bytes per token.
			 * The 256-candidate path is equivalent for any topk (both
			 * distfromgpu and distfromlogits cap at TOPKMAX=256, and top-K of
			 * top-256 is top-K of the full vocab) and for greedy (top-1 of
			 * top-256 is top-1 of the full vocab). Only reppen>1 truly needs
			 * the full distribution: repetition penalty must apply before
			 * top-K selection, and a penalised token can re-enter the top-K
			 * from outside the raw candidate set (possible once K >= 193 with
			 * REPPEN_WIN=64). Any reppen>1 session, or any session without the
			 * GPU final path, drops the batch to full readback. */
			if(!(s->config.reppen <= 1.0f && gpu.spineready != nil && gpu.spineready(s)))
				anyfull = 1;
			else if(!(s->config.° <= 0.0f || s->config.topk == 1))
				allgreedy = 0;

			if(ng <= MAXSPECBATCH && usedflash){
				int base = (tokbudget / ng) - 1;
				int rem = tokbudget % ng;
				kb = base + (b < rem ? 1 : 0);
				if(kb > s->mtp_k)
					kb = s->mtp_k;
				if(kb > (int)ai->dflash->block_size - 1)
					kb = (int)ai->dflash->block_size - 1;
				if(kb > MTP_MAX_DRAFT)
					kb = MTP_MAX_DRAFT;
				if(gpos[b] + 1 + kb > (int)ai->maxseq)
					kb = (int)ai->maxseq - gpos[b] - 1;
				if(kb < 0)
					kb = 0;
			}
			ltok[b][0] = gtok0[b];
			gndraft[b] = 0;
			gfromng[b] = 0;
			if(kb > 0){
				nd = (!s->ngramskip) ? ngramdraft(s, ltok[b], qdist[b], kb) : 0;
				if(nd > 0){
					fromng = 1;
					gndraft[b] = nd;
					gfromng[b] = fromng;
				} else {
					dfsess[ndf] = s;
					dfmap[ndf] = b;
					dfctxpos[ndf] = gpos[b];
					dfblks[ndf] = kb + 1;
					dftot += kb + 1;
					dfpredtot += kb;
					ndf++;
				}
			}
		}

		if(ndf > 0){
			DFlashModel *df = ai->dflash;
			int dim = (int)ai->dmodel, t, eoff = 0, poff = 0;
			float *xembed = malloc((ulong)((vlong)dftot * dim * sizeof(float)));
			float *predh = malloc((ulong)((vlong)dfpredtot * dim * sizeof(float)));
			float *topkv = malloc((ulong)((vlong)dfpredtot * 256 * sizeof(float)));
			int *topki = malloc((ulong)((vlong)dfpredtot * 256 * sizeof(int)));
			if(xembed == nil || predh == nil || topkv == nil || topki == nil){
				free(xembed);
				free(predh);
				free(topkv);
				free(topki);
				return -1;
			}
			for(j = 0; j < ndf; j++){
				int sb = dfmap[j], blk = dfblks[j];
				tensorcopyf32(xembed + (vlong)eoff * dim, embedrow(ai, ltok[sb][0]), ai->tokenembeddingtable.kind, dim);
				for(t = 1; t < blk; t++)
					tensorcopyf32(xembed + (vlong)(eoff + t) * dim, embedrow(ai, df->mask_token_id), ai->tokenembeddingtable.kind, dim);
				eoff += blk;
			}
			if(dfsess[0]->gpusessid > 0 && gpu.dflashdraftbatch != nil)
				gpu.dflashdraftbatch(dfsess, xembed, dfctxpos, dfblks, ndf, predh, topkv, topki);
			else
				cpudflashdraftbatch(dfsess, xembed, dfctxpos, dfblks, ndf, predh, topkv, topki);
			for(j = 0; j < ndf; j++){
				int sb = dfmap[j], kb = dfblks[j] - 1;
				gndraft[sb] = dflashselect(dfsess[j], ltok[sb], qdist[sb], kb,
					predh + (vlong)poff * dim, topkv + (vlong)poff * 256, topki + (vlong)poff * 256);
				poff += kb;
			}
			free(xembed);
			free(predh);
			free(topkv);
			free(topki);
		}

		for(b = 0; b < ng; b++){
			int nd = gndraft[b];
			gtoff[b] = tot;
			gntok[b] = 1 + nd;
			for(d = 0; d <= nd; d++)
				flattoks[tot++] = ltok[b][d];
		}
	}

	/* 0 = full logits readback, 1 = GPU argmax (4 B/token), 2 = GPU top-256
	 * candidates (2 KB/token). All-greedy batches take the argmax path; the
	 * candidate path serves mixed greedy/stochastic batches. */
	argmode = (anyfull || ai->arch == ACHONK) ? 0 : allgreedy ? 1 : 2;
	if(batchlogitsensure(tokbudget > MAXBATCH ? tokbudget : MAXBATCH, ai->nvocab) < 0)
		return -1;
	if(aiforwardbatch(gsess, flattoks, gpos, gntok, ng, argmode, batchlogits) == nil)
		return -1;

	for(b = 0; b < ng; b++){
		AISession *s = gsess[b];
		int off = gtoff[b], nd = gndraft[b];
		u32int *tb = flattoks + off;

		if(nd == 0){
			tokhistpush(s, (u32int)gpos[b], tb[0]);
			s->pos++;
			s->mtp_h_valid = 0;
			if(argmode == 1)
				s->mtp_pending_tok = (u32int)pool.gpuargmaxout[off];
			else if(argmode == 2)
				s->mtp_pending_tok = samplegputopk(s, pool.gputopkv + off * 256, pool.gputopki + off * 256, 256);
			else
				s->mtp_pending_tok = samplelogits(s, batchlogits + (vlong)off * ai->nvocab);
			s->mtp_has_pending = 1;
			dfntok[b] = 1;
			continue;
		}

		{
			int nacc = 0, hiteos = 0, ncommit;
			int stochastic = (s->config.° > 0.0f && s->config.topk != 1);
			u32int target;

			s->mtp_qhead = 0;
			s->mtp_qtail = 0;
			for(d = 0; d < nd; d++){
				int accepted;
				s->mtp_drafted_pos[d]++;
				if(stochastic){
					SampleDist pdist;
					/* argmode 1 implies every session is greedy, so a stochastic
					 * session can never appear in an argmax-mode batch. */
					assert(argmode != 1);
					if(argmode == 2)
						distfromgpu(s, pool.gputopkv + (off + d) * 256, pool.gputopki + (off + d) * 256, 256, &pdist);
					else
						distfromlogits(s, batchlogits + (vlong)(off + d) * ai->nvocab, (int)ai->nvocab, 1, &pdist);
					accepted = specaccept(s, tb[1 + d], &qdist[b][d], &pdist, &target);
					if(accepted)
						target = tb[1 + d];
				} else {
					if(argmode == 1)
						target = (u32int)pool.gpuargmaxout[off + d];
					else if(argmode == 2)
						target = samplegputopk(s, pool.gputopkv + (off + d) * 256, pool.gputopki + (off + d) * 256, 256);
					else
						target = samplelogits(s, batchlogits + (vlong)(off + d) * ai->nvocab);
					accepted = (target == tb[1 + d]);
				}
				if(accepted){
					s->mtp_queue[s->mtp_qtail++] = tb[1 + d];
					s->mtp_accepted_pos[d]++;
					nacc++;
					if(tb[1 + d] == ai->eos || tb[1 + d] == ai->imend){
						hiteos = 1;
						break;
					}
					rephistpush(s, tb[1 + d]);
					if(ai->thinkend > 0 && tb[1 + d] == ai->thinkend){
						s->inthink = 0;
						if(s->config.phasesplit)
							break;
					} else if(ai->thinkstart > 0 && tb[1 + d] == ai->thinkstart){
						s->inthink = 1;
					}
				} else {
					s->mtp_pending_tok = target;
					s->mtp_has_pending = 1;
					break;
				}
			}
			ncommit = hiteos ? (nacc - 1) : nacc;
			s->mtp_drafted += nd;
			s->mtp_accepted += nacc;
			s->mtp_ema_acc = 0.8f * s->mtp_ema_acc + 0.2f * ((float)nacc / (float)nd);

			if(s->gpusessid > 0){
				if(ncommit < nd && ai->arch == AQWEN4 && ai->plefd >= 0)
					memmove(s->pletokhist, s->plehistbak[ncommit], sizeof(s->pletokhist));
				if(gpu.gdncommitslot != nil)
					gpu.gdncommitslot(s, b, ncommit, ncommit < nd);
			} else if(ncommit < nd){
				gdnrollback(s, ncommit);
			}
			if(!hiteos && !s->mtp_has_pending){
				if(argmode == 1)
					s->mtp_pending_tok = (u32int)pool.gpuargmaxout[off + ncommit];
				else if(argmode == 2)
					s->mtp_pending_tok = samplegputopk(s, pool.gputopkv + (off + ncommit) * 256, pool.gputopki + (off + ncommit) * 256, 256);
				else
					s->mtp_pending_tok = samplelogits(s, batchlogits + (vlong)(off + ncommit) * ai->nvocab);
				s->mtp_has_pending = 1;
			}
			s->ngramskip = (gfromng[b] && nacc == 0) ? 1 : 0;
			for(d = 0; d <= ncommit; d++)
				tokhistpush(s, (u32int)(gpos[b] + d), tb[d]);
			s->pos += 1 + ncommit;
			s->mtp_pos = (int)s->pos - 1;
			s->mtp_h_valid = 0;
			dfntok[b] = 1 + ncommit;
		}
	}

	if(tot > ng && ai->dflash != nil){
		if(gsess[0]->gpusessid > 0 && gpu.dflashctxbatch != nil)
			gpu.dflashctxbatch(gsess, gpos, dfntok, gtoff, ng, tot);
		else if(cpudflashready(gsess[0]))
			cpudflashctxbatch(gsess, gpos, dfntok, gtoff, ng, tot);
	}
	return 0;
}
