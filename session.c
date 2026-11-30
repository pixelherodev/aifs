#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

static int mtpalloc(AISession *s, int usesbrk);

static void
rngseed(AISession *s)
{
	s->rng_state = (u64int)nsec() ^ ((u64int)getpid() << 32) ^ 0x9e3779b97f4a7c15ULL;
	if(s->rng_state == 0)
		s->rng_state = 1;
}

int
aisessioninit(AISession *s, AI *ai, AISessionConfig *cfg)
{
	vlong ksize, dk;
	int nfull, nlinear;
	void *kptr, *vptr;

	memset(s, 0, sizeof(AISession));
	s->ai = ai;
	if(cfg != nil)
		s->config = *cfg;

	s->pos = 0;
	rngseed(s);

	if(aiscratchinit(&s->state, &s->chunks, ai) < 0)
		return -1;

	nfull = s->state.nfull;
	nlinear = s->state.nlinear;
	if(gpuactive() && ai->gpuropecos > 0){
		s->gpusessid = gpusessioninit(nfull, (int)ai->nkvheads, (int)ai->maxseq, (int)ai->dhead,
			nlinear, (int)ai->linear_nvheads, (int)ai->linear_d_v, (int)ai->linear_d_v,
			(int)ai->linear_conv_dim, (int)ai->linear_kernel, (int)ai->mtp_nlayers, ai->mtp_nlayers > 0);
	}
	if(s->gpusessid > 0){
		s->kcache.kind = BF16;
		s->kcache.rows = (nfull > 0 ? nfull : 1);
		s->kcache.cols = (int)((vlong)ai->nkvheads * ai->maxseq * ai->dhead);
		s->vcache = s->kcache;
		if(nlinear > 0){
			dk = ai->linear_d_v;
			s->state.gdn_state.kind = F32;
			s->state.gdn_state.rows = nlinear;
			s->state.gdn_state.cols = (int)((vlong)ai->linear_nvheads * dk * dk);
			s->state.gdn_conv.kind = F32;
			s->state.gdn_conv.rows = nlinear;
			s->state.gdn_conv.cols = (int)((vlong)ai->linear_conv_dim * (ai->linear_kernel - 1));
		}
	} else {
		ksize = (vlong)(nfull > 0 ? nfull : 1) * ai->nkvheads * ai->maxseq * ai->dhead * sizeof(u16int);

		kptr = sbrk64(ksize);
		vptr = sbrk64(ksize);
		if(kptr == (void*)-1 || vptr == (void*)-1){
			werrstr("sbrk64 failed allocating KV cache");
			return -1;
		}

		s->kcache.kind = BF16;
		s->kcache.rows = (nfull > 0 ? nfull : 1);
		s->kcache.cols = (int)((vlong)ai->nkvheads * ai->maxseq * ai->dhead);
		s->kcache.data = kptr;
		s->vcache = s->kcache;
		s->vcache.data = vptr;

		if(nlinear > 0){
			dk = ai->linear_d_v;
			s->state.gdn_state = tensoralloc(F32, nlinear, (vlong)ai->linear_nvheads * dk * dk);
			s->state.gdn_conv  = tensoralloc(F32, nlinear, (vlong)ai->linear_conv_dim * (ai->linear_kernel - 1));
			if(s->state.gdn_state.data == (void*)-1 || s->state.gdn_conv.data == (void*)-1){
				werrstr("sbrk64 failed allocating DeltaNet RunState buffers");
				return -1;
			}
			memset(s->state.gdn_state.data, 0, (vlong)nlinear * ai->linear_nvheads * dk * dk * sizeof(float));
			memset(s->state.gdn_conv.data, 0, (vlong)nlinear * ai->linear_conv_dim * (ai->linear_kernel - 1) * sizeof(float));
		}
	}

	if(ai->mtp_nlayers > 0 && mtpalloc(s, 1) < 0)
		return -1;

	return 0;
}

void
aisessionreset(AISession *s)
{
	s->pos = 0;
	rngseed(s);
	s->mtp_pos = 0;
	s->mtp_h_valid = 0;
	s->mtp_qhead = 0;
	s->mtp_qtail = 0;
	s->mtp_has_pending = 0;
	s->mtpbypass = 0;
	s->mtp_ema_acc = 0.7f;
	s->mtp_drafted = 0;
	s->mtp_accepted = 0;
	s->rep_len = 0;
	s->rep_pos = 0;
	memset(s->mtp_drafted_pos, 0, sizeof(s->mtp_drafted_pos));
	memset(s->mtp_accepted_pos, 0, sizeof(s->mtp_accepted_pos));
	if(s->gpusessid > 0)
		gpusessionreset(s->gpusessid);
	if(s->state.gdn_state.data != nil)
		memset(s->state.gdn_state.data, 0, (vlong)s->state.gdn_state.rows * s->state.gdn_state.cols * sizeof(float));
	if(s->state.gdn_conv.data != nil)
		memset(s->state.gdn_conv.data, 0, (vlong)s->state.gdn_conv.rows * s->state.gdn_conv.cols * sizeof(float));
}

void
aisessionfree(AISession *s)
{
	if(s->gpusessid > 0){
		gpusessionfree(s->gpusessid);
		s->gpusessid = 0;
	}
}

static void*
alloc64(vlong sz, void **raw)
{
	uintptr p;
	void *q;

	if(sz <= 0)
		sz = 64;
	if(sz > 0x7fffffffLL){
		*raw = nil;
		q = sbrk64(sz);
		if(q == (void*)-1)
			return nil;
		return q;
	}
	*raw = malloc((ulong)(sz + 64));
	if(*raw == nil)
		return nil;
	p = ((uintptr)*raw + 63) & ~(uintptr)63;
	return (void*)p;
}

static void*
bufalloc(vlong sz, int usesbrk, void **raw)
{
	void *p;

	if(usesbrk){
		if(raw != nil)
			*raw = nil;
		p = sbrk64(sz);
		return (p == (void*)-1) ? nil : p;
	}
	if(raw != nil)
		return alloc64(sz, raw);
	return malloc((ulong)sz);
}

static int
mtpalloc(AISession *s, int usesbrk)
{
	AI *ai;
	vlong mksize, statesz, convsz;
	void *mkptr, *mvptr;

	ai = s->ai;
	if(ai->mtp_nlayers <= 0)
		return 0;

	s->mtp_k = 7;
	s->mtp_fixed = 0;
	s->draftvocab = 32768;
	s->mtpbypass = 0;
	s->mtp_ema_acc = 0.7f;
	if(s->gpusessid == 0){
		mksize = (vlong)ai->mtp_nlayers * ai->nkvheads * ai->maxseq * ai->dhead * sizeof(u16int);
		mkptr = bufalloc(mksize, usesbrk, &s->mtp_kcache_raw);
		mvptr = bufalloc(mksize, usesbrk, &s->mtp_vcache_raw);
		if(mkptr == nil || mvptr == nil){
			werrstr("OOM allocating MTP KV cache");
			return -1;
		}
		s->mtp_kcache.kind = BF16;
		s->mtp_kcache.rows = ai->mtp_nlayers;
		s->mtp_kcache.cols = (int)((vlong)ai->nkvheads * ai->maxseq * ai->dhead);
		s->mtp_kcache.data = mkptr;
		s->mtp_vcache = s->mtp_kcache;
		s->mtp_vcache.data = mvptr;
	}

	s->mtp_h = bufalloc((vlong)ai->dmodel * sizeof(float), usesbrk, nil);
	s->verify_logits = bufalloc((vlong)(MTP_MAX_DRAFT + 1) * ai->nvocab * sizeof(float), usesbrk, nil);
	s->mtp_fc_in = bufalloc((vlong)MTP_CHUNK * 2 * ai->dmodel * sizeof(float), usesbrk, nil);
	if(s->mtp_h == nil || s->verify_logits == nil || s->mtp_fc_in == nil){
		werrstr("OOM allocating MTP scratch buffers");
		return -1;
	}

	if(s->gpusessid == 0 && s->state.gdn_state.data != nil){
		statesz = (vlong)s->state.gdn_state.rows * s->state.gdn_state.cols * sizeof(float);
		convsz = (vlong)s->state.gdn_conv.rows * s->state.gdn_conv.cols * sizeof(float);
		if(statesz > 0){
			s->gdn_state_bak = bufalloc((vlong)MTP_MAX_DRAFT * statesz, usesbrk, nil);
			if(s->gdn_state_bak == nil){
				werrstr("OOM allocating MTP GDN state backup");
				return -1;
			}
		}
		if(convsz > 0){
			s->gdn_conv_bak = bufalloc((vlong)MTP_MAX_DRAFT * convsz, usesbrk, nil);
			if(s->gdn_conv_bak == nil){
				werrstr("OOM allocating MTP GDN conv backup");
				return -1;
			}
		}
	}
	return 0;
}

int
aiscratchinit(AIRunState *st, Chunk **chunks, AI *ai)
{
	vlong qdim, maxdim;
	int l, nfull, nlinear, maxbatch;

	memset(st, 0, sizeof(AIRunState));
	nfull = 0;
	nlinear = 0;
	for(l = 0; l < (int)ai->nlayers; l++){
		if(ai->layer_types[l] == LAYER_LINEAR_ATTN){
			st->full_idx[l] = -1;
			st->gdn_idx[l] = nlinear++;
		} else {
			st->full_idx[l] = nfull++;
			st->gdn_idx[l] = -1;
		}
	}
	st->nfull = nfull;
	st->nlinear = nlinear;

	qdim = (vlong)ai->nheads * ai->dhead;
	maxdim = (ai->dmodel > qdim) ? ai->dmodel : qdim;
	/*
	 * Forward passes are chunked to at most MOE_CHUNK tokens; sizing scratch
	 * buffers to ai->maxseq wastes tens of GiB of BSS virtual address space
	 * and trips Plan 9's 64 GiB per-segment limit on large-context models.
	 */
	maxbatch = (ai->maxseq < MOE_CHUNK) ? (int)ai->maxseq : MOE_CHUNK;

	st->x      = tensoralloc(F32, maxbatch, ai->dmodel);
	st->xb     = tensoralloc(F32, maxbatch, maxdim);
	st->xb2    = tensoralloc(F32, maxbatch, maxdim);
	st->q      = tensoralloc(F32, maxbatch, qdim);
	st->k      = tensoralloc(F32, maxbatch, ai->nkvheads * ai->dhead);
	st->v      = tensoralloc(F32, maxbatch, ai->nkvheads * ai->dhead);
	st->attno  = sbrk64((vlong)MAXTHREADS * (MTP_MAX_DRAFT + 1) * ai->nheads * ai->dhead * sizeof(float));
	st->attnml = sbrk64((vlong)MAXTHREADS * (MTP_MAX_DRAFT + 1) * ai->nheads * 2 * sizeof(float));
	st->hb     = tensoralloc(F32, maxbatch, ai->dff > ai->shared_dff ? ai->dff : ai->shared_dff);
	st->hb2    = tensoralloc(F32, maxbatch, 2 * (ai->dff > ai->shared_dff ? ai->dff : ai->shared_dff));
	st->logits = tensoralloc(F32, 1, ai->nvocab);

	if(st->x.data == (void*)-1 || st->xb.data == (void*)-1 || st->xb2.data == (void*)-1 ||
	   st->q.data == (void*)-1 || st->k.data == (void*)-1 || st->v.data == (void*)-1 ||
	   st->hb.data == (void*)-1 || st->hb2.data == (void*)-1 || st->logits.data == (void*)-1 ||
	   st->attno == (void*)-1 || st->attnml == (void*)-1){
		werrstr("sbrk64 failed allocating RunState execution buffers");
		return -1;
	}

	if(ai->attn_output_gate){
		st->qg = tensoralloc(F32, maxbatch, 2 * qdim);
		if(st->qg.data == (void*)-1){
			werrstr("sbrk64 failed allocating qg buffer");
			return -1;
		}
	}

	if(nlinear > 0){
		st->gdn_qkv = tensoralloc(F32, maxbatch, ai->linear_conv_dim);
		st->gdn_z   = tensoralloc(F32, maxbatch, ai->linear_val_dim);
		st->gdn_b   = tensoralloc(F32, maxbatch, ai->linear_nvheads);
		st->gdn_a   = tensoralloc(F32, maxbatch, ai->linear_nvheads);
		st->gdn_y   = tensoralloc(F32, maxbatch, ai->linear_val_dim);
		if(st->gdn_qkv.data == (void*)-1 || st->gdn_z.data == (void*)-1 ||
		   st->gdn_b.data == (void*)-1 || st->gdn_a.data == (void*)-1 ||
		   st->gdn_y.data == (void*)-1){
			werrstr("sbrk64 failed allocating DeltaNet scratch buffers");
			return -1;
		}
		st->gdn_yq8 = sbrk64((vlong)MOE_CHUNK * ((ai->linear_val_dim + 127) / 128) * sizeof(V3XAct) + 64);
		if(st->gdn_yq8 == (void*)-1){
			werrstr("sbrk64 failed allocating gdn_yq8");
			return -1;
		}
	}

	{
		vlong maxcols = maxdim;
		vlong bstr;
		if(qdim > maxcols) maxcols = qdim;
		if(ai->linear_val_dim > maxcols) maxcols = ai->linear_val_dim;
		if(ai->shared_dff > maxcols) maxcols = ai->shared_dff;
		if(ai->moe_dff > maxcols) maxcols = ai->moe_dff;
		bstr = (((maxcols + 127) / 128) + 1) * (vlong)sizeof(V3XAct);
		st->xbq8 = sbrk64((vlong)MOE_CHUNK * bstr + 64);
		if(st->xbq8 == (void*)-1){
			werrstr("sbrk64 failed allocating xbq8");
			return -1;
		}
	}

	if(ai->nexperts > 0){
		vlong bstr = (((ai->moe_dff + 127) / 128) + 1) * (vlong)sizeof(V3XAct);
		vlong w2luts = (vlong)sizeof(V3ActLut);
		st->moe_logits = tensoralloc(F32, MOE_CHUNK, ai->nexperts);
		st->moe_hb     = tensoralloc(F32, MOE_CHUNK * ai->nexperts_used, ai->moe_dff);
		st->moe_idx    = calloc(MOE_CHUNK * ai->nexperts_used, sizeof(int));
		st->moe_w      = calloc(MOE_CHUNK * ai->nexperts_used, sizeof(float));
		st->moe_utok   = calloc(256 * MOE_CHUNK, sizeof(u16int));
		st->moe_uslot  = calloc(256 * MOE_CHUNK, sizeof(uchar));
		st->w2q8       = sbrk64((vlong)MOE_CHUNK * ai->nexperts_used * bstr + 64);
		st->xblut      = sbrk64((vlong)MOE_CHUNK * sizeof(V3ActLut) + 64);
		st->w2lut      = sbrk64((vlong)MOE_CHUNK * ai->nexperts_used * (w2luts < 16384 ? w2luts : 16384) + 64);
		if(st->moe_logits.data == (void*)-1 || st->moe_hb.data == (void*)-1 ||
		   st->moe_idx == nil || st->moe_w == nil ||
		   st->moe_utok == nil || st->moe_uslot == nil ||
		   st->w2q8 == (void*)-1 || st->xblut == (void*)-1 || st->w2lut == (void*)-1){
			werrstr("failed allocating MoE RunState buffers");
			return -1;
		}
	}

	*chunks = calloc(ai->maxseq, sizeof(Chunk));
	if(*chunks == nil){
		werrstr("OOM allocating chunk memory");
		return -1;
	}
	return 0;
}

int
aisessioninitshared(AISession *s, AI *ai, AISessionConfig *cfg, AIRunState *scratch, Chunk *chunks)
{
	vlong ksize, vsize, dk, dv, statesz, convsz;
	void *kptr, *vptr, *sptr, *cptr;
	int nfull, nlinear;

	memset(s, 0, sizeof(AISession));
	s->ai = ai;
	if(cfg != nil)
		s->config = *cfg;
	s->pos = 0;
	rngseed(s);
	s->state = *scratch;
	s->chunks = chunks;

	nfull = scratch->nfull;
	nlinear = scratch->nlinear;
	if(gpuactive() && ai->gpuropecos > 0){
		s->gpusessid = gpusessioninit(nfull, (int)ai->nkvheads, (int)ai->maxseq, (int)ai->dhead,
			nlinear, (int)ai->linear_nvheads, (int)ai->linear_d_v, (int)ai->linear_d_v,
			(int)ai->linear_conv_dim, (int)ai->linear_kernel, (int)ai->mtp_nlayers, ai->mtp_nlayers > 0);
	}
	if(s->gpusessid > 0){
		s->kcache.kind = BF16;
		s->kcache.rows = (nfull > 0 ? nfull : 1);
		s->kcache.cols = (int)((vlong)ai->nkvheads * ai->maxseq * ai->dhead);
		s->vcache = s->kcache;
		if(nlinear > 0){
			dk = ai->linear_d_v;
			dv = ai->linear_d_v;
			s->state.gdn_state.kind = F32;
			s->state.gdn_state.rows = nlinear;
			s->state.gdn_state.cols = (int)(ai->linear_nvheads * dk * dv);
			s->state.gdn_conv.kind = F32;
			s->state.gdn_conv.rows = nlinear;
			s->state.gdn_conv.cols = (int)((vlong)ai->linear_conv_dim * (ai->linear_kernel - 1));
		}
	} else {
		ksize = (vlong)(nfull > 0 ? nfull : 1) * ai->nkvheads * ai->maxseq * ai->dhead * sizeof(u16int);
		vsize = ksize;

		kptr = alloc64(ksize, &s->kcache_raw);
		vptr = alloc64(vsize, &s->vcache_raw);
		if(kptr == nil || vptr == nil){
			aisessionfreeshared(s);
			werrstr("malloc failed allocating KV cache");
			return -1;
		}
		s->kcache.kind = BF16;
		s->kcache.rows = (nfull > 0 ? nfull : 1);
		s->kcache.cols = (int)((vlong)ai->nkvheads * ai->maxseq * ai->dhead);
		s->kcache.data = kptr;
		s->vcache = s->kcache;
		s->vcache.data = vptr;

		if(nlinear > 0){
			dk = ai->linear_d_v;
			dv = ai->linear_d_v;
			statesz = (vlong)nlinear * ai->linear_nvheads * dk * dv * sizeof(float);
			convsz = (vlong)nlinear * ai->linear_conv_dim * (ai->linear_kernel - 1) * sizeof(float);
			sptr = alloc64(statesz, &s->gdnstate_raw);
			cptr = alloc64(convsz, &s->gdnconv_raw);
			if(sptr == nil || cptr == nil){
				aisessionfreeshared(s);
				werrstr("malloc failed allocating DeltaNet session state");
				return -1;
			}
			memset(sptr, 0, (ulong)statesz);
			memset(cptr, 0, (ulong)convsz);
			s->state.gdn_state = tensorvec(sptr, F32, 0);
			s->state.gdn_state.rows = nlinear;
			s->state.gdn_state.cols = (int)(ai->linear_nvheads * dk * dv);
			s->state.gdn_conv = tensorvec(cptr, F32, 0);
			s->state.gdn_conv.rows = nlinear;
			s->state.gdn_conv.cols = (int)((vlong)ai->linear_conv_dim * (ai->linear_kernel - 1));
		}
	}
	if(ai->mtp_nlayers > 0 && mtpalloc(s, 0) < 0){
		aisessionfreeshared(s);
		return -1;
	}
	return 0;
}

void
aisessionfreeshared(AISession *s)
{
	if(s->gpusessid > 0)
		gpusessionfree(s->gpusessid);
	free(s->kcache_raw);
	free(s->vcache_raw);
	free(s->gdnstate_raw);
	free(s->gdnconv_raw);
	free(s->mtp_kcache_raw);
	free(s->mtp_vcache_raw);
	free(s->mtp_h);
	free(s->verify_logits);
	free(s->mtp_fc_in);
	free(s->gdn_state_bak);
	free(s->gdn_conv_bak);
	memset(s, 0, sizeof(AISession));
}

int
aisnapinitmodel(AI *ai, AIRunState *st, AISessionSnapshot *snap)
{
	vlong dk, dv;

	memset(snap, 0, sizeof(AISessionSnapshot));
	snap->sbrkalloc = 1;
	if(st->nlinear > 0){
		dk = ai->linear_d_v;
		dv = ai->linear_d_v;
		snap->convsize = (vlong)st->nlinear * ai->linear_conv_dim * (ai->linear_kernel - 1) * sizeof(float);
		if(snap->convsize > 0){
			snap->gdnconv = bufalloc(snap->convsize, 1, nil);
			if(snap->gdnconv == nil){
				werrstr("OOM allocating gdn_conv snapshot (%lld bytes): %r", snap->convsize);
				return -1;
			}
		}
		snap->statesize = (vlong)st->nlinear * ai->linear_nvheads * dk * dv * sizeof(float);
		if(snap->statesize > 0){
			snap->gdnstate = bufalloc(snap->statesize, 1, nil);
			if(snap->gdnstate == nil){
				werrstr("OOM allocating gdn_state snapshot (%lld bytes): %r", snap->statesize);
				return -1;
			}
		}
	}
	if(ai->mtp_nlayers > 0){
		snap->mtp_hsize = (vlong)ai->dmodel * sizeof(float);
		snap->mtp_h = bufalloc(snap->mtp_hsize, 1, nil);
		if(snap->mtp_h == nil){
			werrstr("OOM allocating mtp_h snapshot (%lld bytes): %r", snap->mtp_hsize);
			return -1;
		}
	}
	return 0;
}

int
aisnapinit(AISession *s, AISessionSnapshot *snap)
{
	return aisnapinitmodel(s->ai, &s->state, snap);
}

void
aisnapsave(AISession *s, AISessionSnapshot *snap)
{
	snap->pos = s->pos;
	snap->mtp_pos = s->mtp_pos;
	snap->mtp_h_valid = s->mtp_h_valid;
	snap->rep_len = s->rep_len;
	snap->rep_pos = s->rep_pos;
	memmove(snap->rep_hist, s->rep_hist, sizeof(s->rep_hist));
	if(snap->mtp_h != nil && s->mtp_h != nil && snap->mtp_hsize > 0)
		memmove(snap->mtp_h, s->mtp_h, (ulong)snap->mtp_hsize);
	if(s->gpusessid > 0){
		gpusnapsave(s->gpusessid, snap->gdnstate, snap->statesize, snap->gdnconv, snap->convsize);
	} else {
		if(snap->gdnconv != nil && s->state.gdn_conv.data != nil && snap->convsize > 0)
			memmove(snap->gdnconv, s->state.gdn_conv.data, snap->convsize);
		if(snap->gdnstate != nil && s->state.gdn_state.data != nil && snap->statesize > 0)
			memmove(snap->gdnstate, s->state.gdn_state.data, snap->statesize);
	}
}

void
aisnaprestore(AISession *s, AISessionSnapshot *snap)
{
	s->pos = snap->pos;
	s->mtp_pos = snap->mtp_pos;
	s->mtp_h_valid = snap->mtp_h_valid;
	s->rep_len = snap->rep_len;
	s->rep_pos = snap->rep_pos;
	memmove(s->rep_hist, snap->rep_hist, sizeof(s->rep_hist));
	s->mtp_qhead = 0;
	s->mtp_qtail = 0;
	s->mtp_has_pending = 0;
	s->mtpbypass = 0;
	if(snap->mtp_h != nil && s->mtp_h != nil && snap->mtp_hsize > 0)
		memmove(s->mtp_h, snap->mtp_h, (ulong)snap->mtp_hsize);
	if(s->gpusessid > 0){
		gpusnaprestore(s->gpusessid, snap->gdnstate, snap->statesize, snap->gdnconv, snap->convsize);
	} else {
		if(snap->gdnconv != nil && s->state.gdn_conv.data != nil && snap->convsize > 0)
			memmove(s->state.gdn_conv.data, snap->gdnconv, snap->convsize);
		if(snap->gdnstate != nil && s->state.gdn_state.data != nil && snap->statesize > 0)
			memmove(s->state.gdn_state.data, snap->gdnstate, snap->statesize);
	}
}

void
aisnapfree(AISessionSnapshot *snap)
{
	if(!snap->sbrkalloc){
		free(snap->gdnconv);
		free(snap->gdnstate);
		free(snap->mtp_h);
	}
	memset(snap, 0, sizeof(AISessionSnapshot));
}

static int
isthinktok(AI *ai, u32int tok, u32int special, char *tag)
{
	char *str;

	if(special != 0 && tok == special)
		return 1;
	str = aidecode(ai, tok);
	return str != nil && strstr(str, tag) != nil;
}

int
aistripthink(AISession *s, AISessionSnapshot *snap, u32int *gen, int ngen, u32int *nonthink)
{
	AI *ai;
	int i, thinkendidx, thinkstartidx, startidx, nnonthink;
	char *str;

	return 0;
	ai = s->ai;
	thinkendidx = -1;
	for(i = 0; i < ngen; i++){
		if(isthinktok(ai, gen[i], ai->thinkend, "</think>")){
			thinkendidx = i;
			break;
		}
	}
	if(thinkendidx < 0)
		return 0;

	thinkstartidx = -1;
	for(i = 0; i < thinkendidx; i++){
		if(isthinktok(ai, gen[i], ai->thinkstart, "<think>")){
			thinkstartidx = i;
			break;
		}
	}

	nnonthink = 0;
	if(thinkstartidx > 0){
		for(i = 0; i < thinkstartidx; i++)
			nonthink[nnonthink++] = gen[i];
	}

	startidx = thinkendidx + 1;
	while(startidx < ngen){
		str = aidecode(ai, gen[startidx]);
		if(str != nil && (strcmp(str, "\n") == 0 || strcmp(str, "\r\n") == 0))
			startidx++;
		else
			break;
	}

	for(i = startidx; i < ngen; i++)
		nonthink[nnonthink++] = gen[i];

	aisnaprestore(s, snap);
	if(nnonthink > 0){
		if(aiprefill(s, nonthink, nnonthink) < 0)
			return -1;
	}
	return 1;
}