#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

enum {
	PREFILL_CHUNK = MOE_CHUNK,
};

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

static u32int
toppsample(AISession *s, SampleCand *heap, int k, float temp)
{
	float invtemp = 1.0f / temp, maxv = heap[0].v, sum = 0.0f;
	float topp = s->config.topp, cum = 0.0f, r, acc = 0.0f;
	int i, keep = k;

	for(i = 0; i < k; i++){
		heap[i].v = (float)exp((double)((heap[i].v - maxv) * invtemp));
		sum += heap[i].v;
	}
	if(topp <= 0.0f || topp > 1.0f)
		topp = 1.0f;
	if(topp < 1.0f){
		float cutoff = topp * sum;
		for(i = 0; i < k; i++){
			cum += heap[i].v;
			keep = i + 1;
			if(cum >= cutoff)
				break;
		}
	} else {
		cum = sum;
	}
	r = rngnextf(s) * cum;
	for(i = 0; i < keep; i++){
		acc += heap[i].v;
		if(acc >= r)
			return heap[i].id;
	}
	return heap[keep - 1].id;
}

static u32int
samplelogits(AISession *s, float *logits)
{
	int nvocab = s->ai->nvocab, k = s->config.topk;
	float temp = s->config.°;
	SampleCand stackbuf[256], *heap;
	u32int tok;

	applyreppen(s, logits, nvocab);
	if(temp <= 0.0f || k == 1)
		return argmaxlogits(logits, nvocab);
	if(k <= 0)
		k = 256;
	if(k > nvocab)
		k = nvocab;
	heap = (k <= nelem(stackbuf)) ? stackbuf : malloc((ulong)k * sizeof(SampleCand));
	if(heap == nil)
		return argmaxlogits(logits, nvocab);
	topkselect(logits, nvocab, heap, k);
	tok = toppsample(s, heap, k, temp);
	if(heap != stackbuf)
		free(heap);
	return tok;
}

static u32int
aisample(AISession *s)
{
	assert(s != nil && s->state.logits.data != nil);
	return samplelogits(s, (float*)s->state.logits.data);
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
	vlong dim = ai->dmodel, kvdim = (vlong)ai->nkvheads * ai->dhead, loff, w0 = 0;
	Tensor hint, xlast, xblast, wslice, xsub, fcvec;

	normstep(&st->xb, &st->x, &ai->mtp_pre_fc_norm_embed, pool.ntokens, tid, nactive, &localsense);
	hint = tensorvec(pool.mtp_h_in, F32, dim);
	normstep(&st->xb2, &hint, &ai->mtp_pre_fc_norm_hidden, pool.ntokens, tid, nactive, &localsense);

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

	if(gpu.mtp != nil && gpu.mtp(s, tid, nactive, &localsense)){
		pool.donegen[tid] = pool.taskgen;
		return;
	}

	for(l = 0; l < (int)ai->mtp_nlayers; l++){
		lw = &ai->mtp_layers[l];
		loff = (vlong)l * ai->maxseq * kvdim;
		normstep(&st->xb, &st->x, &lw->rmsattweight, pool.ntokens, tid, nactive, &localsense);
		attnstep(s, lw, &s->mtp_kcache, &s->mtp_vcache, loff, tid, nactive, &localsense);
		normstep(&st->xb, &st->x, &lw->rmsffnweight, pool.ntokens, tid, nactive, &localsense);
		ffnstep(s, lw, tid, nactive, &localsense);
	}

	if(!pool.mtp_prefill){
		xlast = tensorvec((float*)st->x.data + ((vlong)(pool.ntokens - 1) * dim), F32, dim);
		xblast = tensorvec(st->xb.data, F32, dim);
		normstep(&xblast, &xlast, &ai->mtp_norm, 1, tid, nactive, &localsense);
		if(tid == 0 && pool.mtp_h_out != nil)
			memmove(pool.mtp_h_out, xblast.data, (ulong)dim * sizeof(float));
		clsstep(s, (float*)st->logits.data, &xblast, 1, tid, nactive, &localsense);
	}
	pool.donegen[tid] = pool.taskgen;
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

static int
aiprefillchunk(AISession *s, u32int *tokens, int ntokens)
{
	AI *ai = s->ai;
	vlong dim = ai->dmodel;
	float *prevh = nil, *hbuf = nil;
	int off, chunk;

	assert(s != nil && tokens != nil && ntokens > 0 && ntokens <= PREFILL_CHUNK);
	s->mtp_qhead = 0;
	s->mtp_qtail = 0;
	s->mtp_has_pending = 0;

	if(ai->mtp_nlayers > 0 && s->mtp_h_valid && s->mtp_h != nil){
		prevh = malloc((ulong)dim * sizeof(float));
		if(prevh != nil)
			memmove(prevh, s->mtp_h, (ulong)dim * sizeof(float));
	}
	if(aiforward(s, tokens, ntokens, s->pos) == nil){
		free(prevh);
		return -1;
	}
	if(ai->mtp_nlayers > 0){
		if(ntokens > 1){
			hbuf = malloc((ulong)((vlong)(ntokens - 1) * dim * sizeof(float)));
			if(hbuf != nil)
				memmove(hbuf, s->state.xb.data, (ulong)((vlong)(ntokens - 1) * dim * sizeof(float)));
		}
		if(prevh != nil && (ntokens == 1 || hbuf != nil))
			mtprun(s, &tokens[0], 1, s->pos - 1, prevh, nil, 1);
		if(hbuf != nil){
			for(off = 0; off < ntokens - 1; off += MTP_CHUNK){
				chunk = ntokens - 1 - off;
				if(chunk > MTP_CHUNK)
					chunk = MTP_CHUNK;
				mtprun(s, &tokens[1 + off], chunk, s->pos + off, hbuf + (vlong)off * dim, nil, 1);
			}
			free(hbuf);
		}
		s->mtp_pos = (int)s->pos + ntokens - 1;
	}
	free(prevh);

	s->pos += ntokens;
	for(off = 0; off < ntokens; off++)
		rephistpush(s, tokens[off]);
	return 0;
}

int
aiprefill(AISession *s, u32int *tokens, int ntokens)
{
	int off, chunk;

	assert(s != nil && tokens != nil && ntokens > 0);
	for(off = 0; off < ntokens; off += PREFILL_CHUNK){
		chunk = ntokens - off;
		if(chunk > PREFILL_CHUNK)
			chunk = PREFILL_CHUNK;
		if(aiprefillchunk(s, tokens + off, chunk) < 0)
			return -1;
	}
	return 0;
}

static u32int
draftcpupick(float *lg, u32int pend, u32int sstart, u32int nvocab, int wantp1, float *p1out)
{
	u32int i, best = 0;
	float maxv = lg[0], cut, sumexp = 0.0f;

	for(i = 1; i < pend; i++)
		if(lg[i] > maxv){ maxv = lg[i]; best = i; }
	for(i = sstart; i < nvocab; i++)
		if(lg[i] > maxv){ maxv = lg[i]; best = i; }
	if(wantp1){
		cut = maxv - 12.0f;
		for(i = 0; i < pend; i++)
			if(lg[i] > cut)
				sumexp += (float)exp((double)(lg[i] - maxv));
		for(i = sstart; i < nvocab; i++)
			if(lg[i] > cut)
				sumexp += (float)exp((double)(lg[i] - maxv));
		*p1out = (sumexp > 0.0f) ? (1.0f / sumexp) : 1.0f;
	}
	return best;
}

static int
mtpdraft(AISession *s, u32int *tok, int k)
{
	AI *ai = s->ai;
	vlong dim = ai->dmodel;
	float hcurbuf[2048], hnextbuf[2048], *hcur, *hnext, cump = 1.0f, p1 = 1.0f;
	float taueff = 0.45f * (1.25f - 0.5f * s->mtp_ema_acc);
	int usegpuarg = (gpu.mtpready != nil && gpu.mtpready(s));
	u32int pend, sstart, dtok;
	int d, ndraft = 0;

	if(dim <= nelem(hcurbuf)){
		hcur = hcurbuf;
		hnext = hnextbuf;
	} else {
		hcur = malloc((ulong)dim * sizeof(float));
		hnext = malloc((ulong)dim * sizeof(float));
		if(hcur == nil || hnext == nil){
			free(hcur);
			free(hnext);
			return -1;
		}
	}
	memmove(hcur, s->mtp_h, (ulong)dim * sizeof(float));
	if(taueff < 0.25f) taueff = 0.25f;
	if(taueff > 0.70f) taueff = 0.70f;
	draftvocabrange(ai, s->draftvocab, s->mtpbypass, &pend, &sstart);

	for(d = 0; d < k; d++){
		int wantp1 = (!s->mtp_fixed && d + 1 < k && taueff > 0.0f);

		pool.gpuargmax = usegpuarg;
		pool.gpuwantp1 = usegpuarg && wantp1;
		mtprun(s, &tok[d], 1, s->mtp_pos + d, hcur, hnext, 0);
		pool.gpuargmax = 0;
		pool.gpuwantp1 = 0;

		if(usegpuarg){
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
		memmove(hcur, hnext, (ulong)dim * sizeof(float));
	}
	if(hcur != hcurbuf){
		free(hcur);
		free(hnext);
	}
	return ndraft;
}

static void
gdnrollback(AISession *s, int ncommit)
{
	vlong statesz, convsz;

	if(s->gpusessid > 0 && gpu.gdnrollback != nil){
		gpu.gdnrollback(s, ncommit);
		return;
	}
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
mtpverifycommit(AISession *s, u32int *tok, int ndraft)
{
	AI *ai = s->ai;
	vlong dim = ai->dmodel;
	int d, nacc = 0, hiteos = 0, ncommit;
	int nextbypass = indraftgap(ai, s->draftvocab, tok[0]);
	int usegpuarg = (s->config.° <= 0.0f && s->config.reppen <= 1.0f && gpu.spineready != nil && gpu.spineready(s));
	u32int target;
	float *href;

	pool.verify_mode = 1;
	pool.verify_logits = s->verify_logits;
	pool.gpuargmax = usegpuarg;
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
		target = usegpuarg ? (u32int)pool.gpuargmaxout[d] : samplelogits(s, s->verify_logits + (vlong)d * ai->nvocab);
		if(indraftgap(ai, s->draftvocab, target))
			nextbypass = 1;
		if(target == tok[1 + d]){
			s->mtp_queue[s->mtp_qtail++] = tok[1 + d];
			s->mtp_accepted_pos[d]++;
			nacc++;
			if(tok[1 + d] == ai->eos || tok[1 + d] == ai->imend){
				hiteos = 1;
				break;
			}
			rephistpush(s, tok[1 + d]);
		} else {
			s->mtp_pending_tok = target;
			s->mtp_has_pending = 1;
			break;
		}
	}
	s->mtpbypass = nextbypass;
	/* Do not commit accepted EOS/imend into KV/DeltaNet state (matches non-MTP). */
	ncommit = hiteos ? (nacc - 1) : nacc;

	for(d = 0; d < ndraft; d++)
		s->mtp_drafted_pos[d]++;
	s->mtp_drafted += ndraft;
	s->mtp_accepted += nacc;
	if(ndraft > 0)
		s->mtp_ema_acc = 0.8f * s->mtp_ema_acc + 0.2f * ((float)nacc / (float)ndraft);

	if(ncommit < ndraft)
		gdnrollback(s, ncommit);

	memmove(s->mtp_h, (float*)s->state.xb.data + (vlong)ncommit * dim, (ulong)dim * sizeof(float));
	s->mtp_h_valid = 1;
	if(usegpuarg){
		if(!hiteos && !s->mtp_has_pending){
			s->mtp_pending_tok = (u32int)pool.gpuargmaxout[ncommit];
			s->mtp_has_pending = 1;
		}
	} else {
		memmove(s->state.logits.data, s->verify_logits + (vlong)ncommit * ai->nvocab, (ulong)((vlong)ai->nvocab * sizeof(float)));
	}

	if(ncommit > 0){
		href = malloc((ulong)((vlong)ncommit * dim * sizeof(float)));
		if(href != nil){
			memmove(href, s->state.xb.data, (ulong)((vlong)ncommit * dim * sizeof(float)));
			mtprun(s, &tok[1], ncommit, s->pos, href, nil, 1);
			free(href);
		}
	}

	s->pos += 1 + ncommit;
	s->mtp_pos = (int)s->pos - 1;
	return 0;
}

vlong
aistep(AISession *s)
{
	AI *ai = s->ai;
	u32int tok[MTP_MAX_DRAFT + 1];
	int k, ndraft;

	assert(s != nil && s->pos > 0 && s->pos < ai->maxseq);
	if(s->mtp_qhead < s->mtp_qtail)
		return (vlong)s->mtp_queue[s->mtp_qhead++];

	if(ai->mtp_nlayers <= 0 || s->mtp_k <= 0 || !s->mtp_h_valid){
		tok[0] = aisample(s);
		if(tok[0] == ai->eos || tok[0] == ai->imend)
			return (vlong)tok[0];
		rephistpush(s, tok[0]);
		if(aiforward(s, &tok[0], 1, s->pos) == nil)
			return -1;
		s->pos++;
		return (vlong)tok[0];
	}

	tok[0] = s->mtp_has_pending ? s->mtp_pending_tok : aisample(s);
	s->mtp_has_pending = 0;
	if(tok[0] == ai->eos || tok[0] == ai->imend)
		return (vlong)tok[0];
	rephistpush(s, tok[0]);
	if(indraftgap(ai, s->draftvocab, tok[0]))
		s->mtpbypass = 1;

	k = s->mtp_k;
	if(k > MTP_MAX_DRAFT)
		k = MTP_MAX_DRAFT;
	if((int)(s->pos + 1 + k) > (int)ai->maxseq)
		k = (int)ai->maxseq - (int)s->pos - 1;
	if(k <= 0){
		if(aiforward(s, &tok[0], 1, s->pos) == nil)
			return -1;
		s->pos++;
		s->mtp_pos = (int)s->pos - 1;
		return (vlong)tok[0];
	}

	ndraft = mtpdraft(s, tok, k);
	if(ndraft < 0 || mtpverifycommit(s, tok, ndraft) < 0)
		return -1;
	return (vlong)tok[0];
}
