#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

static void* bufalloc(vlong sz, int usesbrk, void **raw);
static int mtpalloc(AISession *s, int usesbrk);

static void
rngseed(AISession *s)
{
	s->rng_state = (u64int)nsec() ^ ((u64int)getpid() << 32) ^ 0x9e3779b97f4a7c15ULL;
	if(s->rng_state == 0)
		s->rng_state = 1;
}

static void
gdnsizes(AI *ai, int nlinear, vlong *statesz, vlong *convsz)
{
	vlong dk = ai->linear_d_v;

	*statesz = (vlong)nlinear * ai->linear_nvheads * dk * dk * sizeof(float);
	*convsz = (vlong)nlinear * ai->linear_conv_dim * (ai->linear_kernel - 1) * sizeof(float);
}

vlong
pleconvsize(AI *ai)
{
	if(ai->arch != AQWEN4 || ai->plelayer < 0 || ai->plefd < 0 || ai->pleconvk <= 1 || ai->plengram == 0)
		return 0;
	return (vlong)(ai->pleconvk - 1) * ai->plengram * ai->hccount * ai->dmodel * sizeof(float);
}

vlong
idxkrawsize(AI *ai, int nlayers)
{
	if(ai->arch != AQWEN4 || ai->idxnheads == 0 || ai->idxcompress == 0 || ai->idxheaddim == 0 || nlayers <= 0)
		return 0;
	return (vlong)nlayers * ai->idxcompress * ai->idxheaddim * sizeof(float);
}

vlong
idxkblksize(AI *ai, int nlayers)
{
	if(ai->arch != AQWEN4 || ai->idxnheads == 0 || ai->idxcompress == 0 || ai->idxheaddim == 0 || nlayers <= 0)
		return 0;
	return (vlong)nlayers * (ai->maxseq / ai->idxcompress) * ai->idxheaddim * sizeof(u16int);
}

static void
plehistreset(AISession *s)
{
	int i;

	for(i = 0; i < (int)nelem(s->pletokhist); i++)
		s->pletokhist[i] = s->ai->eos;
}

static void
sessionbaseinit(AISession *s, AI *ai, AISessionConfig *cfg)
{
	memset(s, 0, sizeof(AISession));
	s->ai = ai;
	if(cfg != nil)
		s->config = *cfg;
	s->maxseq = (int)ai->maxseq;
	rngseed(s);
	plehistreset(s);
}

/* cols is int across the aiomem interface; reject rather than truncate
 * silently — a wrapped column count corrupts every stride derived
 * from it. */
static int
sessioncols(vlong bytes)
{
	if(bytes > 0x7fffffff)
		sysfatal("aiomem column count %lld overflows int", bytes);
	return (int)bytes;
}

static int
sessioninitstate(AISession *s, int nfull, int nlinear, int usesbrk)
{
	AI *ai = s->ai;
	vlong ksize, vsize, statesz, convsz;
	void *kptr, *vptr, *sptr, *cptr;

	if(ai->arch == ACHONK)
		s->gpusessid = -1;
	else if(gpu.sessinit != nil)
		gpu.sessinit(s, nfull, nlinear);
	/* Fail fast when GPU offload is active and session init failed: falling
	 * through to s->gpusessid==0 silently allocates multi-GiB CPU KV and
	 * grinds prefill on CPU at pos 0. */
	if(gpu.active != nil && gpu.active() && ai->gpuropecos > 0 && s->gpusessid == 0){
		werrstr("GPU session allocation failed");
		return -1;
	}

	s->kcache.kind = I8;
	s->kcache.rows = (nfull > 0 ? nfull : 1);
	s->kcache.cols = sessioncols((vlong)ai->nkvheads * ai->maxseq * ai->krowb);
	s->vcache.kind = I8;
	s->vcache.rows = (nfull > 0 ? nfull : 1);
	s->vcache.cols = sessioncols((vlong)ai->nkvheads * ai->maxseq * ai->vrowb);

	if(nlinear > 0){
		vlong dk = ai->linear_d_v;
		s->state.gdn_state.kind = F32;
		s->state.gdn_state.rows = nlinear;
		s->state.gdn_state.cols = sessioncols((vlong)ai->linear_nvheads * dk * dk);
		s->state.gdn_conv.kind = F32;
		s->state.gdn_conv.rows = nlinear;
		s->state.gdn_conv.cols = sessioncols((vlong)ai->linear_conv_dim * (ai->linear_kernel - 1));
	}

	if(s->gpusessid == 0){
		ksize = (vlong)(nfull > 0 ? nfull : 1) * ai->nkvheads * ai->maxseq * ai->krowb;
		vsize = (vlong)(nfull > 0 ? nfull : 1) * ai->nkvheads * ai->maxseq * ai->vrowb;
		kptr = bufalloc(ksize, usesbrk, &s->kcache_raw);
		vptr = bufalloc(vsize, usesbrk, &s->vcache_raw);
		if(kptr == nil || vptr == nil){
			werrstr("failed allocating KV cache");
			return -1;
		}
		s->kcache.data = kptr;
		s->vcache.data = vptr;

		if(nlinear > 0){
			gdnsizes(ai, nlinear, &statesz, &convsz);
			sptr = bufalloc(statesz, usesbrk, &s->gdnstate_raw);
			cptr = bufalloc(convsz, usesbrk, &s->gdnconv_raw);
			if(sptr == nil || cptr == nil){
				werrstr("failed allocating DeltaNet state");
				return -1;
			}
			memset(sptr, 0, (ulong)statesz);
			memset(cptr, 0, (ulong)convsz);
			s->state.gdn_state.data = sptr;
			s->state.gdn_conv.data = cptr;
		}
		if(pleconvsize(ai) > 0){
			vlong psz = pleconvsize(ai);
			void *pptr = bufalloc(psz, usesbrk, &s->pleconvraw);
			if(pptr == nil){
				werrstr("failed allocating PLE conv state");
				return -1;
			}
			memset(pptr, 0, (ulong)psz);
			s->pleconv = pptr;
		}
		if(idxkblksize(ai, nfull) > 0){
			vlong bsz = idxkblksize(ai, nfull);
			vlong rsz = idxkrawsize(ai, nfull);
			void *bptr = bufalloc(bsz, usesbrk, &s->idxkblkraw);
			void *rptr = bufalloc(rsz, usesbrk, &s->idxkrawraw);
			if(bptr == nil || rptr == nil){
				werrstr("failed allocating QSA indexer cache");
				return -1;
			}
			memset(rptr, 0, (ulong)rsz);
			s->idxkblk = bptr;
			s->idxkraw = rptr;
		}
	}

	if((ai->mtp_nlayers > 0 || ai->dflash != nil) && mtpalloc(s, usesbrk) < 0)
		return -1;
	return 0;
}

int
aisessioninit(AISession *s, AI *ai, AISessionConfig *cfg)
{
	sessionbaseinit(s, ai, cfg);
	if(aiscratchinit(&s->state, &s->chunks, ai) < 0)
		return -1;
	return sessioninitstate(s, s->state.nfull, s->state.nlinear, 1);
}

void
aisessionreset(AISession *s)
{
	s->pos = 0;
	rngseed(s);
	s->mtp_pos = 0;
	s->dflash_ctx_pos = 0;
	s->tokhiststart = 0;
	s->tokhistlen = 0;
	s->ngramskip = 0;
	s->inthink = 0;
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
	if(s->ai->arch != ACHONK && s->gpusessid > 0 && gpu.sessreset != nil)
		gpu.sessreset(s);
	if(s->state.gdn_state.data != nil)
		memset(s->state.gdn_state.data, 0, (vlong)s->state.gdn_state.rows * s->state.gdn_state.cols * sizeof(float));
	if(s->state.gdn_conv.data != nil)
		memset(s->state.gdn_conv.data, 0, (vlong)s->state.gdn_conv.rows * s->state.gdn_conv.cols * sizeof(float));
	if(s->pleconv != nil && pleconvsize(s->ai) > 0)
		memset(s->pleconv, 0, (ulong)pleconvsize(s->ai));
	if(s->idxkraw != nil && idxkrawsize(s->ai, s->state.nfull) > 0)
		memset(s->idxkraw, 0, (ulong)idxkrawsize(s->ai, s->state.nfull));
	if(s->mtpidxkraw != nil && idxkrawsize(s->ai, (int)s->ai->mtp_nlayers) > 0)
		memset(s->mtpidxkraw, 0, (ulong)idxkrawsize(s->ai, (int)s->ai->mtp_nlayers));
	if(s->dfkcache != nil && s->ai->dflash != nil){
		DFlashModel *df = s->ai->dflash;
		vlong dfsz = (vlong)df->nlayers * df->nkvheads * df->sliding_window * df->dhead * sizeof(u16int);
		memset(s->dfkcache, 0, (ulong)dfsz);
		memset(s->dfvcache, 0, (ulong)dfsz);
	}
	plehistreset(s);
}

void
aisessionfree(AISession *s)
{
	if(s->ai != nil && s->ai->arch == ACHONK)
		chonkfree(s);
	else if(s->gpusessid > 0 && gpu.sessfree != nil)
		gpu.sessfree(s);
}

static void*
alloc64(vlong sz, void **raw)
{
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
	return align64(*raw);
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
allocverifybaks(AISession *s, int usesbrk)
{
	AI *ai = s->ai;
	vlong statesz, convsz;

	if(s->gpusessid != 0)
		return 0;
	if(s->state.gdn_state.data != nil){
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
	if(pleconvsize(ai) > 0){
		vlong psz = pleconvsize(ai);
		s->pleconvbak = bufalloc((vlong)MTP_MAX_DRAFT * psz, usesbrk, nil);
		if(s->pleconvbak == nil){
			werrstr("OOM allocating MTP PLE conv backup");
			return -1;
		}
		memset(s->pleconvbak, 0, (ulong)((vlong)MTP_MAX_DRAFT * psz));
	}
	if(idxkrawsize(ai, s->state.nfull) > 0){
		vlong rsz = idxkrawsize(ai, s->state.nfull);
		s->idxkrawbak = bufalloc((vlong)MTP_MAX_DRAFT * rsz, usesbrk, nil);
		if(s->idxkrawbak == nil){
			werrstr("OOM allocating MTP QSA raw backup");
			return -1;
		}
		memset(s->idxkrawbak, 0, (ulong)((vlong)MTP_MAX_DRAFT * rsz));
	}
	return 0;
}

static int
mtpalloc(AISession *s, int usesbrk)
{
	AI *ai;
	vlong mksize, mvsize;
	void *mkptr, *mvptr;

	ai = s->ai;
	if(ai->mtp_nlayers <= 0 && ai->dflash == nil)
		return 0;

	if(ai->dflash != nil && s->gpusessid == 0){
		DFlashModel *df = ai->dflash;
		vlong dfsz = (vlong)df->nlayers * df->nkvheads * df->sliding_window * df->dhead * sizeof(u16int);
		s->dfkcache = bufalloc(dfsz, usesbrk, &s->dfkcache_raw);
		s->dfvcache = bufalloc(dfsz, usesbrk, &s->dfvcache_raw);
		if(s->dfkcache == nil || s->dfvcache == nil){
			werrstr("OOM allocating DFlash2 KV cache");
			return -1;
		}
		memset(s->dfkcache, 0, (ulong)dfsz);
		memset(s->dfvcache, 0, (ulong)dfsz);
	}

	if(ai->dflash != nil && ai->mtp_nlayers <= 0){
		int dk = (int)ai->dflash->block_size - 1;
		if(dk > MTP_MAX_DRAFT)
			dk = MTP_MAX_DRAFT;
		s->mtp_k = dk;
		s->mtp_fixed = 0;
		s->draftvocab = 0;
		s->mtpbypass = 0;
		s->mtp_ema_acc = 0.7f;
		s->dflash_ctx_pos = 0;
		s->verify_logits = bufalloc((vlong)(MTP_MAX_DRAFT + 1) * ai->nvocab * sizeof(float), usesbrk, nil);
		s->tokhist = bufalloc((vlong)ai->maxseq * sizeof(u32int), usesbrk, nil);
		if(s->verify_logits == nil || s->tokhist == nil){
			werrstr("OOM allocating DFlash2 verify logits");
			return -1;
		}
		return allocverifybaks(s, usesbrk);
	}

	s->mtp_k = 7;
	s->mtp_fixed = 0;
	s->draftvocab = 32768;
	s->mtpbypass = 0;
	s->mtp_ema_acc = 0.7f;
	if(s->gpusessid == 0){
		mksize = (vlong)ai->mtp_nlayers * ai->nkvheads * ai->maxseq * ai->krowb;
		mvsize = (vlong)ai->mtp_nlayers * ai->nkvheads * ai->maxseq * ai->vrowb;
		mkptr = bufalloc(mksize, usesbrk, &s->mtp_kcache_raw);
		mvptr = bufalloc(mvsize, usesbrk, &s->mtp_vcache_raw);
		if(mkptr == nil || mvptr == nil){
			werrstr("OOM allocating MTP KV cache");
			return -1;
		}
		s->mtp_kcache.kind = I8;
		s->mtp_kcache.rows = ai->mtp_nlayers;
		s->mtp_kcache.cols = sessioncols((vlong)ai->nkvheads * ai->maxseq * ai->krowb);
		s->mtp_kcache.data = mkptr;
		s->mtp_vcache.kind = I8;
		s->mtp_vcache.rows = ai->mtp_nlayers;
		s->mtp_vcache.cols = sessioncols((vlong)ai->nkvheads * ai->maxseq * ai->vrowb);
		s->mtp_vcache.data = mvptr;
	}

	s->mtp_h = bufalloc(mtphdim(ai) * sizeof(float), usesbrk, nil);
	s->verify_logits = bufalloc((vlong)(MTP_MAX_DRAFT + 1) * ai->nvocab * sizeof(float), usesbrk, nil);
	s->mtp_fc_in = bufalloc((vlong)MTP_CHUNK * 2 * ai->dmodel * sizeof(float), usesbrk, nil);
	s->tokhist = bufalloc((vlong)ai->maxseq * sizeof(u32int), usesbrk, nil);
	if(s->mtp_h == nil || s->verify_logits == nil || s->mtp_fc_in == nil || s->tokhist == nil){
		werrstr("OOM allocating MTP scratch buffers");
		return -1;
	}

	if(allocverifybaks(s, usesbrk) < 0)
		return -1;
	if(s->gpusessid == 0 && idxkblksize(ai, (int)ai->mtp_nlayers) > 0){
		vlong mbsz = idxkblksize(ai, (int)ai->mtp_nlayers);
		vlong mrsz = idxkrawsize(ai, (int)ai->mtp_nlayers);
		s->mtpidxkblk = bufalloc(mbsz, usesbrk, &s->mtpidxkblkraw);
		s->mtpidxkraw = bufalloc(mrsz, usesbrk, &s->mtpidxkrawraw);
		s->mtpidxkrawbak = bufalloc(mrsz, usesbrk, nil);
		if(s->mtpidxkblk == nil || s->mtpidxkraw == nil || s->mtpidxkrawbak == nil){
			werrstr("OOM allocating MTP QSA cache");
			return -1;
		}
		memset(s->mtpidxkraw, 0, (ulong)mrsz);
		memset(s->mtpidxkrawbak, 0, (ulong)mrsz);
	}
	return 0;
}

static int
scratchinitcore(AIRunState *st, AI *ai, int maxbatch, vlong qdim, vlong maxdim)
{
	vlong ffnmax = (ai->dff > ai->shared_dff) ? ai->dff : ai->shared_dff;
	vlong maxcols = maxdim, bstr;

	st->x      = tensoralloc(F32, maxbatch, ai->dmodel);
	st->xb     = tensoralloc(F32, maxbatch, maxdim);
	st->xb2    = tensoralloc(F32, maxbatch, maxdim);
	st->q      = tensoralloc(F32, maxbatch, qdim);
	st->k      = tensoralloc(F32, maxbatch, ai->nkvheads * ai->dhead);
	st->v      = tensoralloc(F32, maxbatch, ai->nkvheads * ai->dhead);
	st->attno  = sbrk64((vlong)MAXTHREADS * (MTP_MAX_DRAFT + 1) * ai->nheads * ai->dhead * sizeof(float));
	st->attnml = sbrk64((vlong)MAXTHREADS * (MTP_MAX_DRAFT + 1) * ai->nheads * 2 * sizeof(float));
	st->hb     = tensoralloc(F32, maxbatch, ffnmax);
	st->hb2    = tensoralloc(F32, maxbatch, 2 * ffnmax);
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
	if(qdim > maxcols) maxcols = qdim;
	if(ai->linear_val_dim > maxcols) maxcols = ai->linear_val_dim;
	if(ai->shared_dff > maxcols) maxcols = ai->shared_dff;
	if(ai->moe_dff > maxcols) maxcols = ai->moe_dff;
	if(ai->hccount > 0){
		vlong hcdim = (vlong)ai->hccount * ai->dmodel;
		if(hcdim > maxcols)
			maxcols = hcdim;
		st->hcx      = tensoralloc(F32, maxbatch, hcdim);
		st->hcnormed = tensoralloc(F32, maxbatch, hcdim);
		st->hcmid    = tensoralloc(F32, maxbatch, ai->hclowrank);
		st->hcgate   = tensoralloc(F32, maxbatch, hcdim);
		st->hcinj    = tensoralloc(F32, maxbatch, ai->hccount);
		if(st->hcx.data == (void*)-1 || st->hcnormed.data == (void*)-1 ||
		   st->hcmid.data == (void*)-1 || st->hcgate.data == (void*)-1 ||
		   st->hcinj.data == (void*)-1){
			werrstr("sbrk64 failed allocating HC RunState buffers");
			return -1;
		}
	}
	if(ai->plefd >= 0 && ai->pleembeddim > 0){
		if((vlong)ai->pleembeddim > maxcols)
			maxcols = ai->pleembeddim;
		st->pleemb = tensoralloc(F32, maxbatch, ai->pleembeddim);
		if(st->pleemb.data == (void*)-1){
			werrstr("sbrk64 failed allocating PLE embedding buffer");
			return -1;
		}
	}
	if(ai->arch == AQWEN4 && ai->idxnheads > 0){
		vlong idxqkdim = (vlong)(ai->idxnheads + ai->idxkvheads) * ai->idxheaddim;
		vlong maxblks = ai->maxseq / ai->idxcompress;
		vlong kblk = ai->idxbudget / ai->idxcompress;
		st->idxqk = tensoralloc(F32, maxbatch, idxqkdim);
		st->idxscores = sbrk64((maxblks > 0 ? maxblks : 1) * sizeof(float));
		st->idxtopblk = sbrk64((vlong)maxbatch * (kblk > 0 ? kblk : 1) * sizeof(int));
		if(st->idxqk.data == (void*)-1 || st->idxscores == (void*)-1 || st->idxtopblk == (void*)-1){
			werrstr("sbrk64 failed allocating QSA scratch buffers");
			return -1;
		}
	}
	bstr = (((maxcols + 127) / 128) + 1) * (vlong)sizeof(V3XAct);
	st->xbq8 = sbrk64((vlong)MOE_CHUNK * bstr);
	if(st->xbq8 == (void*)-1){
		werrstr("sbrk64 failed allocating xbq8");
		return -1;
	}
	if(ai->dflash != nil && !(gpu.active != nil && gpu.active())){
		vlong tsz = (vlong)maxbatch * ai->dflash->ntargetlayers * ai->dflash->dmodel * sizeof(float);
		st->dftaps = sbrk64(tsz);
		if(st->dftaps == (void*)-1){
			werrstr("sbrk64 failed allocating dftaps");
			return -1;
		}
	}
	return 0;
}

static int
scratchinitgdn(AIRunState *st, AI *ai, int maxbatch)
{
	st->gdn_qkv = tensoralloc(F32, maxbatch, ai->linear_conv_dim);
	st->gdn_z   = tensoralloc(F32, maxbatch, ai->linear_val_dim);
	st->gdn_b   = tensoralloc(F32, maxbatch, ai->linear_nvheads);
	st->gdn_a   = tensoralloc(F32, maxbatch, ai->linear_nvheads);
	st->gdn_y   = tensoralloc(F32, maxbatch, ai->linear_val_dim);
	st->gdn_yq8 = sbrk64((vlong)MOE_CHUNK * ((ai->linear_val_dim + 127) / 128) * sizeof(V3XAct));
	if(st->gdn_qkv.data == (void*)-1 || st->gdn_z.data == (void*)-1 ||
	   st->gdn_b.data == (void*)-1 || st->gdn_a.data == (void*)-1 ||
	   st->gdn_y.data == (void*)-1 || st->gdn_yq8 == (void*)-1){
		werrstr("sbrk64 failed allocating DeltaNet scratch buffers");
		return -1;
	}
	return 0;
}

static int
scratchinitmoe(AIRunState *st, AI *ai)
{
	int w2str = 0;
	vlong bstr = (((ai->moe_dff + 127) / 128) + 1) * (vlong)sizeof(V3XAct);
	/* w2lut is only touched on the ACT_V3LUT path, which only D2_5H_K64
	 * can reach (v3actkind), so that kind yields the exact per-slot stride
	 * actprepbatch will write. The old fixed 16384 clamp silently overflowed
	 * neighboring slots once moe_dff >= 2048. */
	vlong w2luts = (vlong)sizeof(V3ActLut);
	if(actprepkind(D2_5H_K64, ai->moe_dff, &w2str) == ACT_V3LUT)
		w2luts = (vlong)w2str;

	st->moe_logits = tensoralloc(F32, MOE_CHUNK, ai->nexperts);
	st->moe_hb     = tensoralloc(F32, MOE_CHUNK * ai->nexperts_used, ai->moe_dff);
	st->moe_idx    = calloc(MOE_CHUNK * ai->nexperts_used, sizeof(int));
	st->moe_w      = calloc(MOE_CHUNK * ai->nexperts_used, sizeof(float));
	st->moe_utok   = calloc((vlong)ai->nexperts * MOE_CHUNK, sizeof(u16int));
	st->moe_uslot  = calloc((vlong)ai->nexperts * MOE_CHUNK, sizeof(uchar));
	st->moe_uexp   = calloc(ai->nexperts, sizeof(int));
	st->moe_ucnt   = calloc(ai->nexperts, sizeof(int));
	st->w2q8       = sbrk64((vlong)MOE_CHUNK * ai->nexperts_used * bstr);
	st->xblut      = sbrk64((vlong)MOE_CHUNK * sizeof(V3ActLut));
	st->w2lut      = sbrk64((vlong)MOE_CHUNK * ai->nexperts_used * w2luts);
	if(st->moe_logits.data == (void*)-1 || st->moe_hb.data == (void*)-1 ||
	   st->moe_idx == nil || st->moe_w == nil ||
	   st->moe_utok == nil || st->moe_uslot == nil ||
	   st->moe_uexp == nil || st->moe_ucnt == nil ||
	   st->w2q8 == (void*)-1 || st->xblut == (void*)-1 || st->w2lut == (void*)-1){
		werrstr("failed allocating MoE RunState buffers");
		return -1;
	}
	return 0;
}

int
aiscratchinit(AIRunState *st, Chunk **chunks, AI *ai)
{
	vlong qdim = (vlong)ai->nheads * ai->dhead;
	vlong maxdim = (ai->dmodel > qdim) ? ai->dmodel : qdim;
	int l, nfull = 0, nlinear = 0, maxbatch;

	memset(st, 0, sizeof(AIRunState));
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
	/*
	 * Forward passes are chunked to at most MOE_CHUNK tokens; sizing scratch
	 * buffers to ai->maxseq wastes tens of GiB of BSS virtual address space
	 * and trips Plan 9's 64 GiB per-segment limit on large-context models.
	 */
	maxbatch = (ai->maxseq < MOE_CHUNK) ? (int)ai->maxseq : MOE_CHUNK;

	if(scratchinitcore(st, ai, maxbatch, qdim, maxdim) < 0)
		return -1;
	if(nlinear > 0 && scratchinitgdn(st, ai, maxbatch) < 0)
		return -1;
	if(ai->nexperts > 0 && scratchinitmoe(st, ai) < 0)
		return -1;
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
	sessionbaseinit(s, ai, cfg);
	s->state = *scratch;
	s->chunks = chunks;

	if(sessioninitstate(s, scratch->nfull, scratch->nlinear, 0) < 0){
		aisessionfreeshared(s);
		return -1;
	}
	return 0;
}

void
aisessionfreeshared(AISession *s)
{
	if(s->ai != nil && s->ai->arch == ACHONK)
		chonkfree(s);
	else if(s->gpusessid > 0 && gpu.sessfree != nil)
		gpu.sessfree(s);
	free(s->kcache_raw);
	free(s->vcache_raw);
	free(s->gdnstate_raw);
	free(s->gdnconv_raw);
	free(s->mtp_kcache_raw);
	free(s->mtp_vcache_raw);
	free(s->mtp_h);
	free(s->verify_logits);
	free(s->mtp_fc_in);
	free(s->tokhist);
	free(s->gdn_state_bak);
	free(s->gdn_conv_bak);
	free(s->pleconvraw);
	free(s->pleconvbak);
	free(s->idxkblkraw);
	free(s->idxkrawraw);
	free(s->idxkrawbak);
	free(s->mtpidxkblkraw);
	free(s->mtpidxkrawraw);
	free(s->mtpidxkrawbak);
	free(s->dfkcache_raw);
	free(s->dfvcache_raw);
	memset(s, 0, sizeof(AISession));
}

static void*
snapalloc(vlong sz, char *what)
{
	void *p;

	if(sz <= 0)
		return nil;
	p = bufalloc(sz, 1, nil);
	if(p == nil)
		werrstr("OOM allocating %s snapshot (%lld bytes): %r", what, sz);
	return p;
}

int
aisnapinitmodel(AI *ai, AIRunState *st, AISessionSnapshot *snap)
{
	memset(snap, 0, sizeof(AISessionSnapshot));
	snap->sbrkalloc = 1;
	if(st->nlinear > 0){
		gdnsizes(ai, st->nlinear, &snap->statesize, &snap->convsize);
		if(snap->convsize > 0 && (snap->gdnconv = snapalloc(snap->convsize, "gdn_conv")) == nil)
			return -1;
		if(snap->statesize > 0 && (snap->gdnstate = snapalloc(snap->statesize, "gdn_state")) == nil)
			return -1;
	}
	if(ai->mtp_nlayers > 0){
		snap->mtp_hsize = mtphdim(ai) * sizeof(float);
		if((snap->mtp_h = snapalloc(snap->mtp_hsize, "mtp_h")) == nil)
			return -1;
	}
	snap->pleconvsize = pleconvsize(ai);
	if(snap->pleconvsize > 0 && (snap->pleconv = snapalloc(snap->pleconvsize, "ple_conv")) == nil)
		return -1;
	snap->idxkrawsize = idxkrawsize(ai, st->nfull);
	if(snap->idxkrawsize > 0 && (snap->idxkraw = snapalloc(snap->idxkrawsize, "idx_kraw")) == nil)
		return -1;
	snap->mtpidxkrawsize = idxkrawsize(ai, (int)ai->mtp_nlayers);
	if(snap->mtpidxkrawsize > 0 && (snap->mtpidxkraw = snapalloc(snap->mtpidxkrawsize, "mtp_idx_kraw")) == nil)
		return -1;
	return 0;
}

static int
snapxferbufs(AISession *s, AISessionSnapshot *snap, int save)
{
	if(s->ai != nil && s->ai->arch == ACHONK)
		return -1;
	if(s->gpusessid > 0){
		if(save){
			if(snap->mtp_h != nil && s->mtp_h != nil && snap->mtp_hsize > 0)
				memmove(snap->mtp_h, s->mtp_h, (ulong)snap->mtp_hsize);
			return gpu.snapsave(s, snap);
		}
		/* Restore is all-or-nothing. gpu.snaprestore is the only fallible
		 * step, and it reads the snapshot's own buffers (gpusesssnaprestore
		 * forwards snap->gdnstate/gdnconv/... and s->gpusessid, never s->mtp_h),
		 * so it runs before any host-buffer mutation: a failed restore leaves
		 * the session untouched instead of mtp_h=snapshot with pos stale. */
		if(gpu.snaprestore(s, snap) < 0)
			return -1;
		if(snap->mtp_h != nil && s->mtp_h != nil && snap->mtp_hsize > 0)
			memmove(s->mtp_h, snap->mtp_h, (ulong)snap->mtp_hsize);
		return 0;
	}
	if(snap->mtp_h != nil && s->mtp_h != nil && snap->mtp_hsize > 0)
		memmove(save ? snap->mtp_h : s->mtp_h, save ? s->mtp_h : snap->mtp_h, (ulong)snap->mtp_hsize);
	if(snap->gdnconv != nil && s->state.gdn_conv.data != nil && snap->convsize > 0)
		memmove(save ? snap->gdnconv : s->state.gdn_conv.data, save ? s->state.gdn_conv.data : snap->gdnconv, (ulong)snap->convsize);
	if(snap->gdnstate != nil && s->state.gdn_state.data != nil && snap->statesize > 0)
		memmove(save ? snap->gdnstate : s->state.gdn_state.data, save ? s->state.gdn_state.data : snap->gdnstate, (ulong)snap->statesize);
	if(snap->pleconv != nil && s->pleconv != nil && snap->pleconvsize > 0)
		memmove(save ? snap->pleconv : s->pleconv, save ? s->pleconv : snap->pleconv, (ulong)snap->pleconvsize);
	if(snap->idxkraw != nil && s->idxkraw != nil && snap->idxkrawsize > 0)
		memmove(save ? snap->idxkraw : s->idxkraw, save ? s->idxkraw : snap->idxkraw, (ulong)snap->idxkrawsize);
	if(snap->mtpidxkraw != nil && s->mtpidxkraw != nil && snap->mtpidxkrawsize > 0)
		memmove(save ? snap->mtpidxkraw : s->mtpidxkraw, save ? s->mtpidxkraw : snap->mtpidxkraw, (ulong)snap->mtpidxkrawsize);
	return 0;
}

int
aisnapsave(AISession *s, AISessionSnapshot *snap)
{
	if(snapxferbufs(s, snap, 1) < 0)
		return -1;
	snap->pos = s->pos;
	snap->mtp_pos = s->mtp_pos;
	snap->mtp_h_valid = s->mtp_h_valid;
	snap->rep_len = s->rep_len;
	snap->rep_pos = s->rep_pos;
	memmove(snap->rep_hist, s->rep_hist, sizeof(s->rep_hist));
	memmove(snap->pletokhist, s->pletokhist, sizeof(s->pletokhist));
	return 0;
}

int
aisnaprestore(AISession *s, AISessionSnapshot *snap)
{
	if(snapxferbufs(s, snap, 0) < 0)
		return -1;
	s->pos = snap->pos;
	s->mtp_pos = snap->mtp_pos;
	s->mtp_h_valid = snap->mtp_h_valid;
	s->rep_len = snap->rep_len;
	s->rep_pos = snap->rep_pos;
	memmove(s->rep_hist, snap->rep_hist, sizeof(s->rep_hist));
	memmove(s->pletokhist, snap->pletokhist, sizeof(s->pletokhist));
	s->mtp_qhead = 0;
	s->mtp_qtail = 0;
	s->mtp_has_pending = 0;
	s->mtpbypass = 0;
	return 0;
}

void
aisnapfree(AISessionSnapshot *snap)
{
	if(!snap->sbrkalloc){
		free(snap->gdnconv);
		free(snap->gdnstate);
		free(snap->pleconv);
		free(snap->idxkraw);
		free(snap->mtpidxkraw);
		free(snap->mtp_h);
	}
	memset(snap, 0, sizeof(AISessionSnapshot));
}