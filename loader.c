#include <u.h>
#include <libc.h>
#include <fcall.h>
#include <thread.h>
#ifdef PLAN9PORT
#include <sys/mman.h>
#endif
#include "dat.h"
#include "fns.h"

enum {
	SLABALIGN = 2 * 1024 * 1024,
	STAGESZ   = 64 * 1024 * 1024,
	MAXJOBS   = 256,
	METACHUNK = 4 * 1024 * 1024,
};

enum {
	SHARD_NONE = 0,
	SHARD_R,
	SHARD_Q,
	SHARD_KV,
	SHARD_FFN,
	SHARD_MOEFFN,
	SHARD_SHARED,
	SHARD_GDNQKV,
	SHARD_GDNZ,
	SHARD_GATE,
	SHARD_HCDOWN,
	SHARD_HCUP,
	SHARD_CLSA,
	SHARD_CLSB,
	SHARD_GPU = 0x100,
};

typedef struct ShardJob ShardJob;
struct ShardJob {
	Tensor *dst;
	int mode;
	int direct;
	uchar *src;
	vlong foff;
	vlong nbytes;
};

typedef struct LoadCtx LoadCtx;
struct LoadCtx {
	char *path;
	int fd;
	vlong fsz;
	vlong foff;
#ifdef PLAN9PORT
	uchar *mmapbase;
	int mmapfd;
#endif

	uchar *rbuf;
	vlong rpos;
	vlong rlen;

	int nshards;
	uchar *slabcur[MAXTHREADS];
	uchar *slabend[MAXTHREADS];

	uchar *metacur;
	uchar *metaend;

	ShardJob jobs[MAXJOBS];
	int njobs;
	int unsharded_rr;

	Lock errlk;
	int err;
	char errbuf[256];
};

static LoadCtx loadctx;

/* -W MTP sidecar: opened+validated by loadmtpsidecar, repointed to in loadtensors
 * for the MTP read window, then closed. mtpsave_* holds the main-file loadctx
 * state that is swapped out during that window. mtpsidecarsz is folded into the
 * weight-slab budget because MTP no longer rides in the main file but still loads
 * into the same slabs. */
static int mtpsidecarfd = -1;
static char *mtpsidecarpath;
static vlong mtpsidecarsz;
static int mtpsave_fd;
static vlong mtpsave_fsz, mtpsave_foff;
static char *mtpsave_path;

static void
loadseterr(char *fmt, ...)
{
	va_list arg;

	lock(&loadctx.errlk);
	if(!loadctx.err){
		loadctx.err = 1;
		va_start(arg, fmt);
		vsnprint(loadctx.errbuf, sizeof(loadctx.errbuf), fmt, arg);
		va_end(arg);
	}
	unlock(&loadctx.errlk);
}

static int
loadpread(int fd, uchar *dst, vlong n, vlong off)
{
	if(preadfull(fd, dst, n, off) < 0){
		loadseterr("pread %lld bytes at %lld / %lld: %r", n, off, loadctx.fsz);
		return -1;
	}
	return 0;
}

static int
shardread(int fd, ShardJob *j, uchar *dst, vlong off, vlong len)
{
	if(j->direct)
		return loadpread(fd, dst, len, j->foff + off);
	memmove(dst, j->src + off, (ulong)len);
	return 0;
}

static void
shardrange(int mode, int tid, int *r0out, int *r1out)
{
	ThreadBounds *b = &pool.bounds[tid];

	switch(mode){
	case SHARD_R:      *r0out = b->r0;        *r1out = b->r1;        break;
	case SHARD_Q:      *r0out = b->q0;        *r1out = b->q1;        break;
	case SHARD_KV:     *r0out = b->kv0;       *r1out = b->kv1;       break;
	case SHARD_FFN:    *r0out = b->ffnr0;     *r1out = b->ffnr1;     break;
	case SHARD_MOEFFN: *r0out = b->moeffnr0;  *r1out = b->moeffnr1;  break;
	case SHARD_SHARED: *r0out = b->sharedr0;  *r1out = b->sharedr1;  break;
	case SHARD_GDNQKV: *r0out = b->gdn_qkv0;  *r1out = b->gdn_qkv1;  break;
	case SHARD_GDNZ:   *r0out = b->gdn_z0;    *r1out = b->gdn_z1;    break;
	case SHARD_GATE:   *r0out = b->gate0;     *r1out = b->gate1;     break;
	case SHARD_HCDOWN: *r0out = b->hcdown0;   *r1out = b->hcdown1;   break;
	case SHARD_HCUP:   *r0out = b->hcup0;     *r1out = b->hcup1;     break;
	case SHARD_CLSA:   *r0out = b->clsa0;     *r1out = b->clsa1;     break;
	case SHARD_CLSB:   *r0out = b->clsb0;     *r1out = b->clsb1;     break;
	default:
		sysfatal("shardrange: unknown shard mode %d", mode);
	}
}

static uchar*
slaballoc(int tid, vlong n)
{
	uchar *p = align64(loadctx.slabcur[tid]);
	vlong need = (n + 63) & ~63LL;

	if(p + need > loadctx.slabend[tid])
		sysfatal("slaballoc: tid %d overflow (need %lld, avail %lld)", tid, need, (vlong)(loadctx.slabend[tid] - p));
	loadctx.slabcur[tid] = p + need;
	return p;
}

static Tensor*
allocshards(int nshards)
{
	vlong need = ((vlong)nshards * sizeof(Tensor) + 63) & ~63LL;
	uchar *p;

	if(loadctx.metacur == nil || loadctx.metacur + need > loadctx.metaend){
		vlong sz = (need > METACHUNK) ? need : METACHUNK;
		p = sbrk64(sz);
		if(p == (uchar*)-1)
			sysfatal("allocshards: sbrk64 failed");
		loadctx.metacur = p;
		loadctx.metaend = p + sz;
	}
	p = loadctx.metacur;
	loadctx.metacur += need;
	return (Tensor*)p;
}

static void
copyshard(ShardJob *j, int tid, int fd)
{
	Tensor *t = j->dst;
	Tensor *sh = &t->shards[tid];
	int r0 = 0, r1 = 0, nrows, ngroups;
	vlong off, len, totblk, blkoff, blklen, doff, dlen, srcdoff;
	uchar *dst;
	ushort *dstd;

	shardrange(j->mode, tid, &r0, &r1);
	if(r0 > t->rows) r0 = t->rows;
	if(r1 > t->rows) r1 = t->rows;
	nrows = r1 - r0;

	sh->kind = t->kind;
	sh->rows = nrows;
	sh->cols = t->cols;
	sh->data = nil;
	sh->d = nil;
	sh->shards = nil;
	sh->gpuid = 0;
	if(nrows <= 0)
		return;

	switch(t->kind){
	case F32:
	case F16:
	case BF16:
	case I32:
	case I8:
		off = (vlong)r0 * tensorbytes(t->kind, 1, t->cols);
		len = (vlong)nrows * tensorbytes(t->kind, 1, t->cols);
		dst = slaballoc(tid, len);
		if(shardread(fd, j, dst, off, len) < 0)
			return;
		sh->data = dst;
		break;
	case Q8_K64:
	case Q4_K128:
	case Z7_K128:
	case D2_5H_K64:
		assert((r0 & 15) == 0 && (r1 == t->rows || (r1 & 15) == 0));
		v3geom(t->kind, t->rows, t->cols, nil, &ngroups, &totblk);
		v3geom(t->kind, r0, t->cols, nil, nil, &blkoff);
		v3geom(t->kind, nrows, t->cols, nil, nil, &blklen);
		dlen = (ngroups > 0) ? (((vlong)(nrows >> 4) * ngroups) * 16 * 2) : 0;
		dst = slaballoc(tid, (dlen > 0 ? ((blklen + 63) & ~63LL) : blklen) + dlen);
		if(shardread(fd, j, dst, blkoff, blklen) < 0)
			return;
		if(dlen > 0){
			doff = ((vlong)(r0 >> 4) * ngroups) * 16 * 2;
			srcdoff = (totblk + 63) & ~63LL;
			dstd = (ushort*)(dst + ((blklen + 63) & ~63LL));
			if(shardread(fd, j, (uchar*)dstd, srcdoff + doff, dlen) < 0)
				return;
			sh->d = dstd;
		}
		sh->data = dst;
		break;
	default:
		sysfatal("copyshard: unsupported kind %d", t->kind);
	}
}

void
ailoadstep(int tid)
{
	int i, fd = -1, needfd = 0;

	for(i = 0; i < loadctx.njobs; i++){
		if(loadctx.jobs[i].direct){
			needfd = 1;
			break;
		}
	}
	if(needfd){
		fd = open(loadctx.path, OREAD);
		if(fd < 0){
			loadseterr("open %s: %r", loadctx.path);
			return;
		}
	}
	for(i = 0; i < loadctx.njobs && !loadctx.err; i++){
		ShardJob *j = &loadctx.jobs[i];
		if(j->mode == SHARD_NONE){
			if(j->direct){
				vlong b0 = (j->nbytes * tid) / loadctx.nshards;
				vlong b1 = (j->nbytes * (tid + 1)) / loadctx.nshards;
				if(b1 > b0)
					loadpread(fd, (uchar*)j->dst->data + b0, b1 - b0, j->foff + b0);
			} else if((i % loadctx.nshards) == tid){
				memmove(j->dst->data, j->src, (ulong)j->nbytes);
			}
			continue;
		}
		copyshard(j, tid, fd);
	}
	if(fd >= 0)
		close(fd);
}

static int
flushjobs(void)
{
	u32int targetgen;
	int i;

	if(loadctx.njobs == 0)
		return loadctx.err ? -1 : 0;

	if(loadctx.nshards <= 1){
		ailoadstep(0);
	} else {
		pool.nactive = loadctx.nshards;
		pool.taskmode = TASK_LOAD;
		targetgen = ++pool.taskgen;
		ailoadstep(0);
		for(i = 1; i < loadctx.nshards; i++)
			mwait(&pool.donegen[i], targetgen);
		pool.taskmode = TASK_FORWARD;
	}
	loadctx.njobs = 0;
	return loadctx.err ? -1 : 0;
}

static int
streamensure(vlong need)
{
	vlong rem, toread;

	assert(need <= STAGESZ);
	if(loadctx.rlen - loadctx.rpos >= need)
		return 0;

	/* Workers reference slices inside rbuf; finish pending copies before refilling. */
	if(flushjobs() < 0)
		return -1;

	rem = loadctx.rlen - loadctx.rpos;
	if(rem > 0 && loadctx.rpos > 0)
		memmove(loadctx.rbuf, loadctx.rbuf + loadctx.rpos, (ulong)rem);
	loadctx.rpos = 0;
	loadctx.rlen = rem;

	toread = loadctx.fsz - (loadctx.foff + rem);
	if(toread > STAGESZ - rem)
		toread = STAGESZ - rem;
	if(rem + toread < need){
		loadseterr("unexpected EOF at %lld (need %lld)", loadctx.foff, need);
		return -1;
	}
	if(toread > 0){
		if(loadpread(loadctx.fd, loadctx.rbuf + rem, toread, loadctx.foff + rem) < 0)
			return -1;
		loadctx.rlen = rem + toread;
	}
	return 0;
}

static int
streamalign64(void)
{
	vlong pad = ((loadctx.foff + 63) & ~63LL) - loadctx.foff;

	if(pad == 0)
		return 0;
	if(loadctx.rlen - loadctx.rpos >= pad){
		loadctx.rpos += pad;
		loadctx.foff += pad;
		return 0;
	}
	if(flushjobs() < 0)
		return -1;
	loadctx.rpos = 0;
	loadctx.rlen = 0;
	loadctx.foff += pad;
	return 0;
}

static int
streamreadgpu(Tensor *out, vlong nbytes)
{
	int gsize = 0, ngroups = 0, gid;
	vlong blkbytes = 0;

	v3geom(out->kind, out->rows, out->cols, &gsize, &ngroups, &blkbytes);
	if(nbytes > STAGESZ){
		if(flushjobs() < 0)
			return -1;
		gid = gpu.uploadfd(out->kind, out->rows, out->cols, gsize, ngroups,
			loadctx.fd, loadctx.foff, blkbytes, nbytes, loadctx.rbuf, STAGESZ);
		loadctx.foff += nbytes;
		loadctx.rpos = 0;
		loadctx.rlen = 0;
	} else {
		if(streamensure(nbytes) < 0)
			return -1;
		gid = gpu.upload(out->kind, out->rows, out->cols, gsize, ngroups,
			loadctx.rbuf + loadctx.rpos, blkbytes, nbytes);
		loadctx.rpos += nbytes;
		loadctx.foff += nbytes;
	}
	if(gid <= 0){
		loadseterr("gpuupload failed for tensor (%d x %d, kind %d)", out->rows, out->cols, out->kind);
		return -1;
	}
	out->gpuid = gid;
	out->data = nil;
	return 0;
}

static int
streamreadunsharded(Tensor *out, vlong nbytes)
{
	uchar *dst;
	ShardJob *j;

	if(nbytes > STAGESZ){
		dst = sbrk64(nbytes);
		if(dst == (uchar*)-1){
			loadseterr("sbrk64 failed allocating %lld bytes for tensor", nbytes);
			return -1;
		}
		out->data = dst;
		tensorsetd(out);
		if(flushjobs() < 0)
			return -1;
		j = &loadctx.jobs[loadctx.njobs++];
		j->dst = out; j->mode = SHARD_NONE; j->direct = 1; j->src = nil;
		j->foff = loadctx.foff; j->nbytes = nbytes;
		if(flushjobs() < 0)
			return -1;
		loadctx.foff += nbytes;
		loadctx.rpos = 0;
		loadctx.rlen = 0;
		return 0;
	}
	if(loadctx.njobs + 1 > MAXJOBS && flushjobs() < 0)
		return -1;
	if(streamensure(nbytes) < 0)
		return -1;
	/* njobs resets on every staging flush, which would let the early slabs
	 * absorb every tensor when a 64 MiB window holds fewer than nshards of
	 * them; a monotonic counter keeps the slabs balanced. */
	dst = slaballoc(loadctx.unsharded_rr++ % loadctx.nshards, nbytes);
	out->data = dst;
	tensorsetd(out);
	j = &loadctx.jobs[loadctx.njobs++];
	j->dst = out; j->mode = SHARD_NONE; j->direct = 0;
	j->src = loadctx.rbuf + loadctx.rpos;
	j->foff = loadctx.foff; j->nbytes = nbytes;
	loadctx.rpos += nbytes;
	loadctx.foff += nbytes;
	return 0;
}

static void
pushshardjobs(Tensor *out, int mode, int splitcls, int direct, uchar *src, vlong foff)
{
	ShardJob *j;

	j = &loadctx.jobs[loadctx.njobs++];
	j->dst = out; j->mode = mode; j->direct = direct; j->src = src; j->foff = foff;
	if(splitcls){
		j = &loadctx.jobs[loadctx.njobs++];
		j->dst = out + 1; j->mode = SHARD_CLSB; j->direct = direct; j->src = src; j->foff = foff;
	}
}

static int
streamreadsharded(Tensor *out, int mode, vlong nbytes)
{
	int splitcls = (mode == SHARD_CLSA);
	int need = splitcls ? 2 : 1;

	out->shards = allocshards(loadctx.nshards);
	out->data = out->shards;
	if(splitcls){
		/* Split wcls into [0, clssplit) and [clssplit, nvocab) so draftvocab is balanced. */
		Tensor *hi = out + 1;
		*hi = *out;
		hi->shards = allocshards(loadctx.nshards);
		hi->data = hi->shards;
	}
	if(nbytes > STAGESZ){
		if(flushjobs() < 0)
			return -1;
		pushshardjobs(out, mode, splitcls, 1, nil, loadctx.foff);
		if(flushjobs() < 0)
			return -1;
		loadctx.foff += nbytes;
		loadctx.rpos = 0;
		loadctx.rlen = 0;
		return 0;
	}
	if(loadctx.njobs + need > MAXJOBS && flushjobs() < 0)
		return -1;
	if(streamensure(nbytes) < 0)
		return -1;
	pushshardjobs(out, mode, splitcls, 0, loadctx.rbuf + loadctx.rpos, loadctx.foff);
	loadctx.rpos += nbytes;
	loadctx.foff += nbytes;
	return 0;
}

static int
streamreadtensor(Tensor *out, int mode)
{
	uchar *hdr;
	vlong nbytes;

	memset(out, 0, sizeof(*out));
#ifdef PLAN9PORT
	if(loadctx.mmapbase != nil && loadctx.fd == loadctx.mmapfd){
		loadctx.foff = (loadctx.foff + 63) & ~63LL;
		if(loadctx.foff + 64 > loadctx.fsz){
			loadseterr("unexpected EOF reading tensor header at %lld", loadctx.foff);
			return -1;
		}
		hdr = loadctx.mmapbase + loadctx.foff;
		out->kind = GBIT32(hdr);
		out->rows = GBIT32(hdr + 4);
		out->cols = GBIT32(hdr + 8);
		out->seed = GBIT32(hdr + 12);
		loadctx.foff += 64;
		loadctx.rpos = 0;
		loadctx.rlen = 0;
	} else
#endif
	{
		if(streamalign64() < 0 || streamensure(64) < 0)
			return -1;
		hdr = loadctx.rbuf + loadctx.rpos;
		out->kind = GBIT32(hdr);
		out->rows = GBIT32(hdr + 4);
		out->cols = GBIT32(hdr + 8);
		out->seed = GBIT32(hdr + 12);
		loadctx.rpos += 64;
		loadctx.foff += 64;
	}

	nbytes = tensorbytes(out->kind, out->rows, out->cols);
	if(loadctx.foff + nbytes > loadctx.fsz){
		loadseterr("tensor (%d x %d, kind %d) exceeds file size at %lld", out->rows, out->cols, out->kind, loadctx.foff);
		return -1;
	}
	if((mode & SHARD_GPU) && gpu.supports != nil && gpu.supports(out->kind, out->rows, out->cols))
		return streamreadgpu(out, nbytes);
	mode &= ~SHARD_GPU;
	if(mode == SHARD_NONE){
#ifdef PLAN9PORT
		if(loadctx.mmapbase != nil && loadctx.fd == loadctx.mmapfd){
			out->data = loadctx.mmapbase + loadctx.foff;
			tensorsetd(out);
			loadctx.foff += nbytes;
			loadctx.rpos = 0;
			loadctx.rlen = 0;
			return 0;
		}
#endif
		return streamreadunsharded(out, nbytes);
	}
	return streamreadsharded(out, mode, nbytes);
}

static void
initropecache(AI *ai)
{
	int half, pos, i;
	vlong nfloats;
	double freq, val;

	half = ai->ropedim / 2;
	nfloats = (vlong)ai->maxseq * half;

	ai->ropecos = malloc(nfloats * sizeof(float));
	ai->ropesin = malloc(nfloats * sizeof(float));
	if(ai->ropecos == nil || ai->ropesin == nil)
		sysfatal("initropecache: OOM allocating RoPE tables");

	for(pos = 0; pos < ai->maxseq; pos++){
		for(i = 0; i < half; i++){
			freq = 1.0 / pow((double)ai->ropeθ, (double)(2 * i) / (double)ai->ropedim);
			val = (double)pos * freq;
			ai->ropecos[(vlong)pos * half + i] = (float)cos(val);
			ai->ropesin[(vlong)pos * half + i] = (float)sin(val);
		}
	}
}

typedef struct TensorSpec TensorSpec;
struct TensorSpec {
	Tensor *t;
	int mode;
};

static int
readspecs(TensorSpec *sp, int n)
{
	int i;

	for(i = 0; i < n; i++)
		if(streamreadtensor(sp[i].t, sp[i].mode) < 0)
			return -1;
	return 0;
}

static int
hcread(HyperConn *hc, int hasinject)
{
	TensorSpec sp[] = {
		{ &hc->hcnorm,  SHARD_NONE },
		{ &hc->wdown,   SHARD_HCDOWN | SHARD_GPU },
		{ &hc->wup,     SHARD_HCUP | SHARD_GPU },
		{ &hc->winject, SHARD_NONE },
	};
	return readspecs(sp, hasinject ? 4 : 3);
}

/*
 * ACHONK wide-residual connection logits: reader.read_logit, writer.write_logit,
 * writer.discount.retention_logit, each [nresiduals]. Emitted as three tensors
 * per sublayer (attention_connection.* and ffn_connection.*); the runtime reads
 * them per sublayer alongside the wide-residual streams.
 */
static int
aichonkreadconn(Tensor *read, Tensor *write, Tensor *retain)
{
	TensorSpec sp[] = {
		{ read,   SHARD_NONE },
		{ write,  SHARD_NONE },
		{ retain, SHARD_NONE },
	};
	return readspecs(sp, nelem(sp));
}

/*
 * ACHONK per-sublayer stream order (the converter emits exactly this):
 *   [attention block, absent on LAYER_DENSE_FFN]
 *     attention_norm, then GDP (M) or full-attn+DSA (*) tensors,
 *     then attention_connection.{reader,writer,writer.discount}
 *   ffn_norm
 *   E MoE (layer_moe set, tensors live on the preceding M/* index per
 *   shortcut_moe_pos1) or dense w1/w2 (no w3: squared relu is single-leg)
 *   ffn_connection.{reader,writer,writer.discount}
 * Step 1 is CPU-only: every tensor reads unsharded (SHARD_NONE), no GPU upload.
 */
static int
aichonklayerread(AI *ai, int layer, int ismtp, int is_moe, LayerWeights *lw)
{
	int e;

	lw->type = ismtp ? LAYER_FULL_ATTN : ai->layer_types[layer];

	if(lw->type != LAYER_DENSE_FFN){
		if(streamreadtensor(&lw->rmsattweight, SHARD_NONE) < 0)
			return -1;
		if(lw->type == LAYER_LINEAR_ATTN){
			TensorSpec gdp[] = {
				{ &lw->gdp_qconv,  SHARD_NONE },
				{ &lw->gdp_kconv,  SHARD_NONE },
				{ &lw->gdp_vconv,  SHARD_NONE },
				{ &lw->gdp_alog,   SHARD_NONE },
				{ &lw->gdp_dtbias, SHARD_NONE },
				{ &lw->gdp_wdecay, SHARD_NONE },
				{ &lw->gdp_wbeta,  SHARD_NONE },
				{ &lw->gdp_wq,     SHARD_NONE },
				{ &lw->gdp_wk,     SHARD_NONE },
				{ &lw->gdp_wv,     SHARD_NONE },
				{ &lw->gdp_onorm,  SHARD_NONE },
				{ &lw->gdp_wogate, SHARD_NONE },
				{ &lw->gdp_wo,     SHARD_NONE },
			};
			if(readspecs(gdp, nelem(gdp)) < 0)
				return -1;
		} else {
			TensorSpec attn[] = {
				{ &lw->wq,         SHARD_NONE },
				{ &lw->wk,         SHARD_NONE },
				{ &lw->wv,         SHARD_NONE },
				{ &lw->wo,         SHARD_NONE },
				{ &lw->dsa_knormw, SHARD_NONE },
				{ &lw->dsa_knormb, SHARD_NONE },
				{ &lw->dsa_qinw,   SHARD_NONE },
				{ &lw->dsa_qinb,   SHARD_NONE },
				{ &lw->dsa_wproj,  SHARD_NONE },
				{ &lw->dsa_wk,     SHARD_NONE },
				{ &lw->dsa_wqb,    SHARD_NONE },
			};
			if(readspecs(attn, nelem(attn)) < 0)
				return -1;
		}
		if(!ismtp && aichonkreadconn(&lw->wr_aread, &lw->wr_awrite, &lw->wr_aretain) < 0)
			return -1;
	}

	lw->is_moe = is_moe;
	if(!is_moe && lw->type != LAYER_DENSE_FFN)
		return 0;

	if(streamreadtensor(&lw->rmsffnweight, SHARD_NONE) < 0)
		return -1;
	if(is_moe){
		if(streamreadtensor(&lw->lat_prenorm, SHARD_NONE) < 0)
			return -1;
		if(!ismtp && streamreadtensor(&lw->lat_reader, SHARD_NONE) < 0)
			return -1;
		TensorSpec pre[] = {
			{ &lw->gate,        SHARD_NONE },
			{ &lw->lat_biases,  SHARD_NONE },
			{ &lw->lat_down,    SHARD_NONE },
			{ &lw->lat_norm,    SHARD_NONE },
			{ &lw->lat_up,      SHARD_NONE },
		};
		if(readspecs(pre, nelem(pre)) < 0)
			return -1;
		lw->mxw1 = sbrk64((vlong)ai->nexperts * sizeof(Tensor));
		lw->mxw2 = sbrk64((vlong)ai->nexperts * sizeof(Tensor));
		if(lw->mxw1 == (void*)-1 || lw->mxw2 == (void*)-1){
			werrstr("sbrk64 failed for MXFP4 expert tensors");
			return -1;
		}
		for(e = 0; e < (int)ai->nexperts; e++){
			TensorSpec exp[] = {
				{ &lw->mxw1[e], SHARD_NONE },
				{ &lw->mxw2[e], SHARD_NONE },
			};
			if(readspecs(exp, nelem(exp)) < 0)
				return -1;
		}
		TensorSpec shr[] = {
			{ &lw->shr_w1, SHARD_NONE },
			{ &lw->shr_w2, SHARD_NONE },
		};
		if(readspecs(shr, nelem(shr)) < 0)
			return -1;
		/* Geometry gates at the boundary: the router is indexed by expert id
		 * (moecoldord[512] caps nexperts), and MXFP4 decode divides cols by
		 * 32 per scale block - a malformed file must die here, not mid-decode. */
		if(lw->gate.rows < (int)ai->nexperts || lw->gate.cols != (int)ai->dmodel){
			werrstr("ACHONK gate in layer %d does not match the model: rows %d cols %d, want rows >= %ud cols %ud",
				layer, lw->gate.rows, lw->gate.cols, ai->nexperts, ai->dmodel);
			return -1;
		}
		for(e = 0; e < (int)ai->nexperts; e++){
			if(ai->ch_quantfmt == 1){
				if(lw->mxw1[e].kind < RTR1 || lw->mxw1[e].kind > RTR2P5 ||
				   lw->mxw2[e].kind < RTR1 || lw->mxw2[e].kind > RTR2P5 ||
				   (lw->mxw1[e].cols & 127) != 0 || (lw->mxw2[e].cols & 127) != 0){
					werrstr("ACHONK LAMQ expert %d in layer %d is not RTR or has ragged cols: w1 %d %dx%d w2 %d %dx%d",
						e, layer, lw->mxw1[e].kind, lw->mxw1[e].rows, lw->mxw1[e].cols,
						lw->mxw2[e].kind, lw->mxw2[e].rows, lw->mxw2[e].cols);
					return -1;
				}
			} else if(lw->mxw1[e].kind != MXFP4 || lw->mxw2[e].kind != MXFP4 ||
			          (lw->mxw1[e].cols & 31) != 0 || (lw->mxw2[e].cols & 31) != 0){
				werrstr("ACHONK expert %d in layer %d is not MXFP4 or has ragged cols: w1 %d %dx%d w2 %d %dx%d",
					e, layer, lw->mxw1[e].kind, lw->mxw1[e].rows, lw->mxw1[e].cols,
					lw->mxw2[e].kind, lw->mxw2[e].rows, lw->mxw2[e].cols);
				return -1;
			}
		}
	}else{
		TensorSpec mlp[] = {
			{ &lw->w1, SHARD_NONE },
			{ &lw->w2, SHARD_NONE },
		};
		if(readspecs(mlp, nelem(mlp)) < 0)
			return -1;
	}

	if(ismtp)
		return 0;
	return aichonkreadconn(&lw->wr_fread, &lw->wr_fwrite, &lw->wr_fretain);
}

static int
layerread(AI *ai, int layer, int ismtp, int type, int is_moe, int hasbias, int hasqknorm, LayerWeights *lw)
{
	if(ai->arch == ACHONK)
		return aichonklayerread(ai, layer, ismtp, is_moe, lw);
	lw->type = type;
	if(!ismtp && ai->arch == AQWEN4 && ai->layerple[layer]){
		TensorSpec ple[] = {
			{ &lw->plekey,       SHARD_HCUP | SHARD_GPU },
			{ &lw->pleval,       SHARD_R | SHARD_GPU },
			{ &lw->pleconvw,     SHARD_NONE },
			{ &lw->plenormconv,  SHARD_NONE },
			{ &lw->plenormkey,   SHARD_NONE },
			{ &lw->plenormquery, SHARD_NONE },
		};
		if(readspecs(ple, nelem(ple)) < 0)
			return -1;
	}
	if(ai->arch == AQWEN4){
		if(hcread(&lw->attnhc, 1) < 0)
			return -1;
	} else {
		if(streamreadtensor(&lw->rmsattweight, SHARD_NONE) < 0)
			return -1;
	}

	if(lw->type == LAYER_LINEAR_ATTN){
		TensorSpec lin[] = {
			{ &lw->in_proj_qkv, SHARD_GDNQKV | SHARD_GPU },
			{ &lw->in_proj_z,   SHARD_GDNZ | SHARD_GPU },
			{ &lw->in_proj_a,   SHARD_NONE },
			{ &lw->in_proj_b,   SHARD_NONE },
			{ &lw->conv1d_w,    SHARD_NONE },
			{ &lw->dt_bias,     SHARD_NONE },
			{ &lw->A_log,       SHARD_NONE },
			{ &lw->lin_norm,    SHARD_NONE },
			{ &lw->out_proj,    SHARD_R | SHARD_GPU },
		};
		if(readspecs(lin, nelem(lin)) < 0)
			return -1;
	}else{
		TensorSpec attn[] = {
			{ &lw->wq, SHARD_Q | SHARD_GPU },
			{ &lw->wk, SHARD_KV | SHARD_GPU },
			{ &lw->wv, SHARD_KV | SHARD_GPU },
			{ &lw->wo, SHARD_R | SHARD_GPU },
		};
		TensorSpec qkn[] = { { &lw->q_norm, SHARD_NONE }, { &lw->k_norm, SHARD_NONE } };
		TensorSpec bias[] = { { &lw->bq, SHARD_NONE }, { &lw->bk, SHARD_NONE }, { &lw->bv, SHARD_NONE } };

		if(readspecs(attn, nelem(attn)) < 0)
			return -1;
		if(hasqknorm && readspecs(qkn, nelem(qkn)) < 0)
			return -1;
		if(ai->arch == AQWEN4 && ai->idxnheads > 0){
			TensorSpec idx[] = {
				{ &lw->idxqk,    SHARD_NONE | SHARD_GPU },
				{ &lw->idxqnorm, SHARD_NONE },
				{ &lw->idxknorm, SHARD_NONE },
			};
			if(readspecs(idx, nelem(idx)) < 0)
				return -1;
		}
		if(hasbias && readspecs(bias, nelem(bias)) < 0)
			return -1;
	}

	if(ai->arch == AQWEN4){
		if(hcread(&lw->mlphc, 1) < 0)
			return -1;
	} else {
		if(streamreadtensor(&lw->rmsffnweight, SHARD_NONE) < 0)
			return -1;
	}
	lw->is_moe = is_moe;
	if(lw->is_moe){
		int e;
		if(streamreadtensor(&lw->gate, (gpu.active != nil && gpu.active()) ? SHARD_NONE : SHARD_GATE) < 0)
			return -1;
		lw->ew1 = sbrk64((vlong)ai->nexperts * sizeof(Tensor));
		lw->ew3 = sbrk64((vlong)ai->nexperts * sizeof(Tensor));
		lw->ew2 = sbrk64((vlong)ai->nexperts * sizeof(Tensor));
		if(lw->ew1 == (void*)-1 || lw->ew3 == (void*)-1 || lw->ew2 == (void*)-1){
			werrstr("sbrk64 failed for MoE expert tensors");
			return -1;
		}
		for(e = 0; e < (int)ai->nexperts; e++){
#ifdef PLAN9PORT
			int smode = SHARD_NONE, smode2 = SHARD_NONE;
#else
			int smode = SHARD_MOEFFN, smode2 = SHARD_R;
#endif
			TensorSpec exp[] = {
				{ &lw->ew1[e], smode },
				{ &lw->ew3[e], smode },
				{ &lw->ew2[e], smode2 },
			};
			if(readspecs(exp, nelem(exp)) < 0)
				return -1;
		}
		if(ai->shared_dff > 0){
			TensorSpec sh[] = {
				{ &lw->shared_gate, SHARD_NONE },
				{ &lw->sharedw1,    SHARD_SHARED | SHARD_GPU },
				{ &lw->sharedw3,    SHARD_SHARED | SHARD_GPU },
				{ &lw->shared_w2,   SHARD_R | SHARD_GPU },
			};
			if(readspecs(sh, nelem(sh)) < 0)
				return -1;
		}
		/* Host-dim contract for the MoE hot cache: the grouped expert kernels
		 * launch with MODEL dims (cols=dmodel, output rows moedff) while each
		 * expert's slab layout is built from the expert tensor's own header
		 * dims. An expert whose dims differ from the model mis-strides the slab
		 * blocks -> wrong-expert reads or an OOB slab read (xe fault). The router
		 * gate is indexed the same way: the kernel strides wgate by dmodel and
		 * reads nexperts rows (the shared gate is a separate tensor, so there is
		 * no +1 here). Per-model geometry, so a malformed file is rejected at
		 * load rather than faulting mid-decode. */
		if(lw->gate.rows < (int)ai->nexperts || lw->gate.cols != (int)ai->dmodel){
			werrstr("MoE gate in layer %d does not match the model: rows %d cols %d, want rows >= %ud cols %ud",
				layer, lw->gate.rows, lw->gate.cols, ai->nexperts, ai->dmodel);
			return -1;
		}
		for(e = 0; e < (int)ai->nexperts; e++){
			if(lw->ew1[e].cols != (int)ai->dmodel || lw->ew1[e].rows < (int)ai->moe_dff ||
			   lw->ew3[e].cols != (int)ai->dmodel || lw->ew3[e].rows < (int)ai->moe_dff ||
			   lw->ew2[e].cols != (int)ai->moe_dff || lw->ew2[e].rows < (int)ai->dmodel){
				werrstr("MoE expert %d in layer %d does not match the model: w1 %dx%d w2 %dx%d, want w1/w3 cols %ud rows >= %ud and w2 cols %ud rows >= %ud",
					e, layer, lw->ew1[e].rows, lw->ew1[e].cols, lw->ew2[e].rows, lw->ew2[e].cols,
					ai->dmodel, ai->moe_dff, ai->moe_dff, ai->dmodel);
				return -1;
			}
		}
	}else{
		TensorSpec mlp[] = {
			{ &lw->w1, SHARD_FFN },
			{ &lw->w3, SHARD_FFN },
			{ &lw->w2, SHARD_R },
		};
		if(readspecs(mlp, nelem(mlp)) < 0)
			return -1;
	}
	return 0;
}

static void
ensuref32(Tensor *t)
{
	vlong n;
	float *buf;

	if(t->data == nil || t->kind == F32)
		return;
	n = (vlong)t->rows * t->cols;
	buf = sbrk64(n * sizeof(float));
	if(buf == (void*)-1)
		sysfatal("ensuref32: sbrk64 failed");
	tensorcopyf32(buf, t->data, t->kind, n);
	t->data = buf;
	t->kind = F32;
}

static void
addone(Tensor *t)
{
	float *p;
	vlong i, n;

	if(t->data == nil)
		return;
	ensuref32(t);
	p = (float*)t->data;
	n = (vlong)t->rows * t->cols;
	for(i = 0; i < n; i++)
		p[i] += 1.0f;
}

static void
fixuphc(HyperConn *hc)
{
	addone(&hc->hcnorm);
	ensuref32(&hc->winject);
}

static void
transposeconvw(Tensor *t)
{
	int cr, cc, rows, cols;
	float *src, *tmp;

	ensuref32(t);
	if(t->data == nil || t->cols <= 1)
		return;
	rows = t->rows;
	cols = t->cols;
	src = (float*)t->data;
	tmp = malloc((vlong)rows * cols * sizeof(float));
	if(tmp == nil)
		sysfatal("oom transposing conv1d_w");
	for(cr = 0; cr < rows; cr++)
		for(cc = 0; cc < cols; cc++)
			tmp[(vlong)cc * rows + cr] = src[(vlong)cr * cols + cc];
	memmove(src, tmp, (vlong)rows * cols * sizeof(float));
	free(tmp);
	t->rows = cols;
	t->cols = rows;
}

static void
fixupqwen35(AI *ai)
{
	int l;

	if(ai->arch != AQWEN35 && ai->arch != AQWEN4)
		return;
	if(ai->arch == AQWEN4)
		fixuphc(&ai->hcmix);
	else
		addone(&ai->rmsfinalweight);
	for(l = 0; l < (int)ai->nlayers; l++){
		LayerWeights *lw = &ai->layers[l];
		if(ai->arch == AQWEN4){
			fixuphc(&lw->attnhc);
			fixuphc(&lw->mlphc);
			if(ai->layerple[l]){
				transposeconvw(&lw->pleconvw);
				addone(&lw->plenormconv);
				addone(&lw->plenormkey);
				addone(&lw->plenormquery);
			}
		} else {
			addone(&lw->rmsattweight);
			addone(&lw->rmsffnweight);
		}
		addone(&lw->q_norm);
		addone(&lw->k_norm);
		addone(&lw->idxqnorm);
		addone(&lw->idxknorm);
		transposeconvw(&lw->conv1d_w);
		ensuref32(&lw->dt_bias);
		ensuref32(&lw->A_log);
		ensuref32(&lw->lin_norm);
	}
	if(ai->mtp_nlayers > 0){
		addone(&ai->mtp_pre_fc_norm_embed);
		addone(&ai->mtp_pre_fc_norm_hidden);
		if(ai->arch == AQWEN4)
			fixuphc(&ai->mtphcmix);
		else
			addone(&ai->mtp_norm);
		for(l = 0; l < (int)ai->mtp_nlayers; l++){
			LayerWeights *lw = &ai->mtp_layers[l];
			if(ai->arch == AQWEN4){
				fixuphc(&lw->attnhc);
				fixuphc(&lw->mlphc);
			} else {
				addone(&lw->rmsattweight);
				addone(&lw->rmsffnweight);
			}
			addone(&lw->q_norm);
			addone(&lw->k_norm);
			addone(&lw->idxqnorm);
			addone(&lw->idxknorm);
		}
	}
}

static void
fixupdflash(AI *ai)
{
	DFlashModel *df = ai->dflash;
	int l, i, half;

	if(df == nil)
		return;
	ensuref32(&df->hidden_norm);
	ensuref32(&df->norm);
	for(l = 0; l < (int)df->nlayers; l++){
		DFlashLayer *dl = &df->layers[l];
		ensuref32(&dl->input_norm);
		ensuref32(&dl->attn_conv_base);
		ensuref32(&dl->q_norm);
		ensuref32(&dl->k_norm);
		ensuref32(&dl->post_attn_norm);
		ensuref32(&dl->mlp_conv_base);
	}
	half = (int)df->dhead >> 1;
	assert(half > 0 && half <= (int)nelem(df->ropeinvf));
	for(i = 0; i < half; i++)
		df->ropeinvf[i] = (float)pow((double)df->rope_theta, -2.0 * (double)i / (double)df->dhead);
}

static u64int
r64(uchar **pp)
{
	u64int lo = r32(pp);
	u64int hi = r32(pp);
	return lo | (hi << 32);
}

static int
loadheader(AI *ai, int fd, char *aifile, int *hasbiasout, int *hasqknormout)
{
	uchar hdr[4096], *ptr;
	u32int magic, ver;
	int l;

	if(loadpread(fd, hdr, 4096, 0) < 0){
		werrstr("%s", loadctx.errbuf);
		return -1;
	}

	ptr = hdr;
	magic = r32(&ptr);
	ver = r32(&ptr);
	if(magic != AIMAGIC){
		werrstr("invalid magic 0x%ux in %s", magic, aifile);
		return -1;
	}
	if(ver != 3 && ver != 4){
		werrstr("invalid version %d in %s: only v3 and v4 are supported", ver, aifile);
		return -1;
	}

	ai->arch      = r32(&ptr);
	ai->dmodel    = r32(&ptr);
	ai->dff       = r32(&ptr);
	ai->nlayers   = r32(&ptr);
	ai->nheads    = r32(&ptr);
	ai->nkvheads  = r32(&ptr);
	ai->dhead     = r32(&ptr);
	ai->nvocab    = r32(&ptr);
	ai->maxseq    = r32(&ptr);

	/* Load-bearing geometry, gated at the boundary: attn.c derives
	 * c->gqa = nheads/nkvheads (SIGFPE when nkvheads is 0, silent kv-row
	 * misindexing when not divisible) and stacks qs/os[MAXATTNQ(144)] by
	 * that ratio; the per-layer header arrays (layer_types, layer_moe,
	 * layerple, full_idx, gdn_idx) are sized 128 while the layer loop
	 * reads layer_types[l] up to nlayers-1. Gate at load time so
	 * CPU-only builds - which never run gpumodelreg's registration
	 * assert - are covered too. Keep in sync with MAXATTNQ (attn.c) and
	 * ATTNMAXQ (gpu.h). */
	if(ai->nlayers == 0 || ai->nlayers > 128){
		werrstr("unsupported layer count in %s: nlayers %ud (max 128)", aifile, ai->nlayers);
		return -1;
	}
	if(ai->nheads == 0 || ai->nkvheads == 0 || ai->nheads % ai->nkvheads != 0){
		werrstr("invalid head geometry in %s: nheads %ud nkvheads %ud (both nonzero, evenly divisible)", aifile, ai->nheads, ai->nkvheads);
		return -1;
	}
	if(ai->nheads / ai->nkvheads > 144){
		werrstr("unsupported gqa geometry in %s: nheads %ud nkvheads %ud (max ratio 144)", aifile, ai->nheads, ai->nkvheads);
		return -1;
	}

	ai->bos        = r32(&ptr);
	ai->eos        = r32(&ptr);
	ai->imstart    = r32(&ptr);
	ai->imend      = r32(&ptr);
	ai->thinkstart = r32(&ptr);
	ai->thinkend   = r32(&ptr);

	ai->rmsnormε   = rf32(&ptr);
	ai->ropeθ      = rf32(&ptr);
	ai->reppen     = rf32(&ptr);
	ai->topp       = rf32(&ptr);
	ai->°          = rf32(&ptr);
	ai->topk       = r32(&ptr);

	ai->pretokflags = r32(&ptr);
	ai->nstrpool    = r32(&ptr);
	ai->nmerges     = r32(&ptr);
	ai->ntensors    = r32(&ptr);
	ai->tiedembed   = r32(&ptr);
	*hasbiasout     = r32(&ptr);
	*hasqknormout   = r32(&ptr);

	ai->linear_conv_dim = r32(&ptr);
	ai->linear_val_dim  = r32(&ptr);
	ai->linear_nvheads  = r32(&ptr);
	ai->linear_kernel   = r32(&ptr);
	ai->linear_d_v      = r32(&ptr);

	ai->nexperts        = r32(&ptr);
	ai->nexperts_used   = r32(&ptr);
	ai->moe_dff         = r32(&ptr);
	ai->norm_topk_prob  = r32(&ptr);

	for(l = 0; l < 128; l++)
		ai->layer_types[l] = *(ptr++);
	for(l = 0; l < 128; l++)
		ai->layer_moe[l] = *(ptr++);

	ai->partial_rotary_factor = rf32(&ptr);
	if(ai->partial_rotary_factor <= 0.0f)
		ai->partial_rotary_factor = 1.0f;
	ai->ropedim = (u32int)(ai->dhead * ai->partial_rotary_factor + 0.5f);
	if(ai->ropedim == 0 || ai->ropedim > ai->dhead)
		ai->ropedim = ai->dhead;
	ai->attn_output_gate    = r32(&ptr);
	ai->shared_dff          = r32(&ptr);
	/* v3 layout carries two reserved slots (were mtp_nlayers, mtp_dedicated_embed:
	 * MTP lives only in the -W sidecar). v4 deleted them physically; read and
	 * discard for v3 only so the trailing fields stay aligned. ai->mtp_nlayers
	 * stays 0 from the memset unless loadmtpsidecar sets it from the sidecar. */
	if(ver == 3){
		r32(&ptr);
		r32(&ptr);
	}
	if(ai->arch == AQWEN4){
		ai->hccount      = r32(&ptr);
		ai->hclowrank    = r32(&ptr);
		ai->idxnheads    = r32(&ptr);
		ai->idxkvheads   = r32(&ptr);
		ai->idxheaddim   = r32(&ptr);
		ai->idxcompress  = r32(&ptr);
		ai->idxbudget    = r32(&ptr);
		ai->pleembeddim  = r32(&ptr);
		ai->pleconvk     = r32(&ptr);
		ai->plengram     = r32(&ptr);
		ai->pleheads     = r32(&ptr);
		ai->plenshards   = r32(&ptr);
		ai->pletotalrows = r32(&ptr);
		ai->plerowdim    = r32(&ptr);
	} else {
		for(l = 0; l < 14; l++)
			r32(&ptr);
	}
	/* v4 appends 16 achonk fields after the qwen4 block, ahead of layerple;
	 * every v4 header carries them, so other readers must consume too. */
	if(ver == 4){
		if(ai->arch == ACHONK){
			ai->nresiduals       = r32(&ptr);
			ai->gdp_nqkheads     = r32(&ptr);
			ai->gdp_nvheads      = r32(&ptr);
			ai->gdp_dk           = r32(&ptr);
			ai->gdp_dv           = r32(&ptr);
			ai->gdp_convk        = r32(&ptr);
			ai->gdp_nhouseholder = r32(&ptr);
			ai->dsa_topk         = r32(&ptr);
			ai->dsa_nheads       = r32(&ptr);
			ai->dsa_dhead        = r32(&ptr);
			ai->dsa_normeps      = rf32(&ptr);
			ai->dsa_nope         = r32(&ptr);
			ai->moe_latentdim    = r32(&ptr);
			ai->moe_routedscale  = rf32(&ptr);
			ai->sqreluclamp      = rf32(&ptr);
			ai->moe_renorm       = r32(&ptr);
		} else {
			for(l = 0; l < 16; l++)
				r32(&ptr);
		}
	}
	if(ai->arch == AQWEN4){
		for(l = 0; l < 128; l++){
			ai->layerple[l] = *(ptr++);
			if(ai->layerple[l] && l < (int)ai->nlayers && ai->plelayer < 0)
				ai->plelayer = l;
		}
		for(l = 0; l < nelem(ai->plemult); l++)
			ai->plemult[l] = r64(&ptr);
		for(l = 0; l < nelem(ai->pleoffsets); l++)
			ai->pleoffsets[l] = r64(&ptr);
		for(l = 0; l < nelem(ai->plevocabs); l++)
			ai->plevocabs[l] = r64(&ptr);
		if(ai->hccount == 0 || ai->hclowrank == 0){
			werrstr("invalid qwen4_exp hyper-connection config (hccount=%ud hclowrank=%ud)", ai->hccount, ai->hclowrank);
			return -1;
		}
		/* attnprojidx splits the QSA indexer's idxqkdim =
		 * (idxnheads + idxkvheads) * idxheaddim into 16-row groups and
		 * silently drops a ragged remainder: those rows are never
		 * projected and the sparse scorer reads them uninitialized.
		 * Shipped indexer head dims are 16-multiples, so this only
		 * rejects a malformed file. */
		if(ai->idxnheads > 0 &&
		   (((vlong)(ai->idxnheads + ai->idxkvheads) * ai->idxheaddim) & 15) != 0){
			werrstr("unsupported qwen4_exp indexer geometry in %s: (idxnheads %ud + idxkvheads %ud) * idxheaddim %ud not a multiple of 16",
				aifile, ai->idxnheads, ai->idxkvheads, ai->idxheaddim);
			return -1;
		}
	}
	if(ai->arch == ACHONK){
		for(l = 0; l < 128; l++)
			ptr++;
		for(l = 0; l < nelem(ai->plemult) + nelem(ai->pleoffsets) + nelem(ai->plevocabs); l++)
			r64(&ptr);
		if(ver == 4)
			ai->ch_quantfmt = r32(&ptr);
		if(ai->ch_quantfmt > 1){
			werrstr("unsupported ACHONK ch_quantfmt %ud in %s", ai->ch_quantfmt, aifile);
			return -1;
		}
		if(ver != 4 || ai->nresiduals != 3 || ai->nkvheads != 1 ||
		   ai->gdp_nqkheads == 0 || ai->gdp_nvheads == 0 || ai->gdp_dk == 0 ||
		   ai->gdp_dv == 0 || ai->gdp_convk == 0 || ai->gdp_nhouseholder == 0 ||
		   ai->dsa_topk == 0 || ai->dsa_nheads == 0 || ai->dsa_dhead == 0 ||
		   ai->moe_latentdim == 0 || ai->moe_renorm != MOERENORM_NSIGMOID){
			werrstr("invalid ACHONK header in %s: ver %ud nresiduals %ud nkvheads %ud gdp(%ud %ud %ud %ud %ud %ud) dsa(%ud %ud %ud) moe(latent %ud renorm %ud)",
				aifile, ver, ai->nresiduals, ai->nkvheads,
				ai->gdp_nqkheads, ai->gdp_nvheads, ai->gdp_dk, ai->gdp_dv, ai->gdp_convk, ai->gdp_nhouseholder,
				ai->dsa_topk, ai->dsa_nheads, ai->dsa_dhead,
				ai->moe_latentdim, ai->moe_renorm);
			return -1;
		}
		ai->ch_nfull = 0;
		ai->ch_ngdp = 0;
		for(l = 0; l < (int)ai->nlayers; l++){
			ai->ch_fullidx[l] = -1;
			ai->ch_gdpidx[l] = -1;
			if(ai->layer_types[l] == LAYER_FULL_ATTN)
				ai->ch_fullidx[l] = ai->ch_nfull++;
			else if(ai->layer_types[l] == LAYER_LINEAR_ATTN)
				ai->ch_gdpidx[l] = ai->ch_ngdp++;
		}
		if(ai->thinkstart == 0 || ai->thinkstart >= ai->nvocab)
			ai->thinkstart = 34;	/* [THINK] */
		if(ai->thinkend == 0 || ai->thinkend >= ai->nvocab)
			ai->thinkend = 35;	/* [/THINK] */
	}
	return 0;
}

static int
loadvocab(AI *ai, int fd, vlong fsz, vlong *vszout)
{
	vlong vsz, tabsz;
	uchar *ptr, *mp, *tabs;
	u32int m, maxid, tid, specials[5];
	int i;

	vsz = (vlong)ai->nstrpool
		+ (vlong)ai->nvocab * sizeof(u32int)
		+ 256 * sizeof(u32int)
		+ (vlong)(ai->nvocab + 1) * sizeof(u32int)
		+ (vlong)ai->nmerges * 12;
	if(4096 + vsz > fsz){
		werrstr("vocab section (%lld bytes) exceeds file size", vsz);
		return -1;
	}

	ai->buf = sbrk64(vsz);
	if(ai->buf == (uchar*)-1){
		werrstr("sbrk64 failed allocating %lld bytes for vocab", vsz);
		return -1;
	}
	if(loadpread(fd, ai->buf, vsz, 4096) < 0){
		werrstr("%s", loadctx.errbuf);
		return -1;
	}

	ptr = ai->buf;
	ai->strpool = (char*)ptr;
	ptr += ai->nstrpool;
	/* The packed vocab section leaves the u32int tables at an arbitrary
	 * offset; cast them into an aligned allocation instead of in place. */
	tabsz = ((vlong)ai->nvocab + 256 + (vlong)ai->nvocab + 1) * sizeof(u32int);
	tabs = sbrk64(tabsz);
	if(tabs == (void*)-1){
		werrstr("sbrk64 failed allocating vocab tables (%lld bytes)", tabsz);
		return -1;
	}
	memmove(tabs, ptr, (ulong)tabsz);
	ai->tokoff = (u32int*)tabs;
	ai->bytetotok = (u32int*)((uchar*)tabs + (vlong)ai->nvocab * sizeof(u32int));
	ai->csroff = (u32int*)((uchar*)ai->bytetotok + 256 * sizeof(u32int));
	ptr += tabsz;
	ai->merges = ptr;

	maxid = 0;
	for(m = 0; m < 256; m++){
		if(ai->bytetotok[m] < ai->nvocab && ai->bytetotok[m] > maxid)
			maxid = ai->bytetotok[m];
	}
	for(m = 0; m < ai->nmerges; m++){
		mp = ai->merges + (vlong)m * 12;
		tid = GBIT32(mp + 8);
		if(tid < ai->nvocab && tid > maxid)
			maxid = tid;
	}
	ai->specstart = (maxid > 0 && maxid + 1 < ai->nvocab) ? (maxid + 1) : ai->nvocab;
	specials[0] = ai->eos;
	specials[1] = ai->imstart;
	specials[2] = ai->imend;
	specials[3] = ai->thinkstart;
	specials[4] = ai->thinkend;
	for(i = 0; i < nelem(specials); i++){
		if(specials[i] > 0 && specials[i] < ai->nvocab && specials[i] < ai->specstart)
			ai->specstart = specials[i];
	}
	if(ai->specstart < ai->nvocab)
		ai->specstart &= ~15U;
	ai->clssplit = (32768U < ai->specstart) ? 32768U : 0;
	*vszout = vsz;
	return 0;
}

static int
loadslabs(AI *ai, vlong fsz, vlong vsz)
{
	int i, nshards;
	vlong slabcap;
	uintptr raw;
	uchar *base;

	/*
	 * Allocate one contiguous 2 MiB-aligned weight slab per worker thread so
	 * every worker's row-slices live in disjoint L1 page tables (~100 MiB total
	 * across 32 Plan 9 procs instead of 3.2 GiB).
	 */
	nshards = (pool.nthreads > 0) ? pool.nthreads : 1;
	ai->nshards = nshards;
	boundsinitai(ai, nshards);

	slabcap = (fsz / nshards) + (fsz / nshards) / 4 + 64 * 1024 * 1024;
#ifdef PLAN9PORT
	if(loadctx.mmapbase != nil && ai->arch == ACHONK)
		slabcap = (mtpsidecarsz / nshards) + (mtpsidecarsz / nshards) / 4 + 64 * 1024 * 1024;
#endif
	slabcap = (slabcap + SLABALIGN - 1) & ~(vlong)(SLABALIGN - 1);
	raw = (uintptr)sbrk((vlong)nshards * slabcap + SLABALIGN);
	if((void*)raw == (void*)-1){
		werrstr("sbrk failed allocating %d x %lld byte weight slabs", nshards, slabcap);
		return -1;
	}
	base = (uchar*)((raw + SLABALIGN - 1) & ~(uintptr)(SLABALIGN - 1));
	for(i = 0; i < nshards; i++){
		loadctx.slabcur[i] = base + (vlong)i * slabcap;
		loadctx.slabend[i] = loadctx.slabcur[i] + slabcap;
	}

	loadctx.nshards = nshards;
	loadctx.foff = (4096 + vsz + 63) & ~63LL;
	loadctx.rbuf = malloc(STAGESZ + 64);
	if(loadctx.rbuf == nil){
		werrstr("OOM allocating %d byte load staging buffer", STAGESZ);
		return -1;
	}
	return 0;
}

static int
loadlayers(AI *ai, LayerWeights **out, int nlayers, int ismtp, int hasbias, int hasqknorm)
{
	LayerWeights *lw;
	int l;

	lw = sbrk64((vlong)nlayers * sizeof(LayerWeights));
	if(lw == (void*)-1){
		loadseterr("sbrk64 failed for LayerWeights array");
		return -1;
	}
	memset(lw, 0, (vlong)nlayers * sizeof(LayerWeights));
	*out = lw;
	for(l = 0; l < nlayers; l++){
		int type = ismtp ? LAYER_FULL_ATTN : ai->layer_types[l];
		int is_moe = ismtp ? (ai->nexperts > 0) : ai->layer_moe[l];
		if(layerread(ai, l, ismtp, type, is_moe, hasbias, hasqknorm, &lw[l]) < 0)
			return -1;
	}
	return 0;
}

/*
 * The sidecar window. loadctx is repointed onto the MTP sidecar for the MTP
 * read block, then restored: a second LoadCtx would double every hot-path
 * check, and the MTP block runs only after flushjobs() drains the main jobs,
 * so main and MTP never interleave. The flush in mtprepointbegin guarantees
 * that before the swap. streamensure reads via pread(loadctx.foff), so only
 * fd/fsz/foff/path matter; the staging cursors are reset to empty.
 */
static int
mtprepointbegin(int sfd){
	if(flushjobs() < 0)
		return -1;
	if(mtpsidecarsz < 4096){
		werrstr("MTP sidecar too small (%lld bytes)", mtpsidecarsz);
		return -1;
	}
	mtpsave_fd   = loadctx.fd;
	mtpsave_fsz  = loadctx.fsz;
	mtpsave_foff = loadctx.foff;
	mtpsave_path = loadctx.path;
	loadctx.rpos = 0;
	loadctx.rlen = 0;
	loadctx.fd   = sfd;
	loadctx.fsz  = mtpsidecarsz;
	loadctx.foff = 4096;		/* sidecar: header only, no vocab; blobs start 64-aligned */
	loadctx.path = mtpsidecarpath;
	return 0;
}

static void
mtprepointrestore(void){
	loadctx.fd   = mtpsave_fd;
	loadctx.fsz  = mtpsave_fsz;
	loadctx.foff = mtpsave_foff;
	loadctx.path = mtpsave_path;
	loadctx.rpos = 0;
	loadctx.rlen = 0;
}

/*
 * Open and validate the MTP sidecar before any slab allocation so its size can
 * be folded into the slab budget. Cross-checks the sidecar header against the
 * main model so a same-arch mismatch dies here, not deep in a tensor read. On
 * success sets ai->mtp_nlayers and stashes mtpsidecarsz/fd/path; loadtensors
 * keys the MTP read off mtpsidecarfd.
 */
static int
loadmtpsidecar(AI *ai, char *sidecar){
	char *path;
	uchar hdr[4096], *ptr;
	u32int magic, ver, mtpnlayers, arch, dmodel, nvocab, nexperts, nexpertsused, draftertype;
	int sfd;

	path = sidecar;		/* pathopen may rewrite this to a full path */
	sfd = pathopen("/lib/ai/model", &path, nil);
	if(sfd < 0){
		werrstr("unable to open MTP sidecar %s: %r", path);
		return -1;
	}
	if(loadpread(sfd, hdr, 4096, 0) < 0){
		werrstr("%s", loadctx.errbuf);
		goto bad;
	}
	/* header order matches mtpsidecaremit: magic, version, nlayers, arch,
	 * dmodel, nvocab, nexperts, nexperts_used, drafter_type */
	ptr = hdr;
	magic        = r32(&ptr);
	ver          = r32(&ptr);
	mtpnlayers   = r32(&ptr);
	arch         = r32(&ptr);
	dmodel       = r32(&ptr);
	nvocab       = r32(&ptr);
	nexperts     = r32(&ptr);
	nexpertsused = r32(&ptr);
	draftertype  = r32(&ptr);

	if(magic != MTPMAGIC){
		werrstr("invalid MTP sidecar magic 0x%ux in %s", magic, path);
		goto bad;
	}
	if(ver != 1){
		werrstr("unsupported MTP sidecar version %ud in %s (only v1)", ver, path);
		goto bad;
	}
	if(draftertype == DRAFTER_DFLASH2){
		DFlashModel *df;
		u32int i, rbits, ebits;
		if(dmodel != ai->dmodel || nvocab != ai->nvocab){
			werrstr("DFlash2 sidecar %s does not match model (dmodel %ud/%ud nvocab %ud/%ud)",
				path, dmodel, ai->dmodel, nvocab, ai->nvocab);
			goto bad;
		}
		if(mtpnlayers == 0){
			werrstr("DFlash2 sidecar %s declares 0 layers", path);
			goto bad;
		}
		df = sbrk64(sizeof(DFlashModel));
		if(df == (void*)-1){
			werrstr("sbrk64 failed for DFlashModel");
			goto bad;
		}
		memset(df, 0, sizeof(*df));
		df->nlayers        = mtpnlayers;
		df->dmodel         = dmodel;
		df->dff            = r32(&ptr);
		df->nheads         = r32(&ptr);
		df->nkvheads       = r32(&ptr);
		df->dhead          = r32(&ptr);
		df->sliding_window = r32(&ptr);
		df->block_size     = r32(&ptr);
		df->mask_token_id  = r32(&ptr);
		df->conv_k         = r32(&ptr);
		df->conv_group_size = r32(&ptr);
		df->selector_rank  = r32(&ptr);
		df->selector_top_k = r32(&ptr);
		df->ntargetlayers  = r32(&ptr);
		df->is_causal      = r32(&ptr);
		rbits              = r32(&ptr);
		ebits              = r32(&ptr);
		memmove(&df->rope_theta, &rbits, sizeof(float));
		memmove(&df->rmsnorm_eps, &ebits, sizeof(float));
		if(df->ntargetlayers == 0 || df->ntargetlayers > DFLASH_MAX_TAPS
		|| df->block_size < 2 || df->block_size > DFLASH_MAX_BLK
		|| df->selector_top_k == 0 || df->selector_top_k > DFLASH_MAX_TOPK){
			werrstr("invalid DFlash2 sidecar parameters in %s", path);
			goto bad;
		}
		/* Shape fields the draft kernels divide by or size fixed arrays
		 * with: dfswattn derives gqa = nheads/nkvheads (SIGFPE on zero,
		 * silent kv OOB when not divisible), j % swin and
		 * dmodel/conv_group_size divide again at runtime, the selector
		 * gemv sizes selh[512] from selector_rank, and the attention
		 * accumulator asserts dhead <= 256 mid-inference - a live-server
		 * abort. Reject all of it at load instead. */
		if(df->nheads == 0 || df->nkvheads == 0 || df->nheads % df->nkvheads != 0
		|| df->dhead == 0 || df->dhead > 256
		|| df->sliding_window == 0 || df->conv_group_size == 0
		|| df->selector_rank == 0 || df->selector_rank > 512){
			werrstr("invalid DFlash2 sidecar geometry in %s", path);
			goto bad;
		}
		for(i = 0; i < DFLASH_MAX_TAPS; i++)
			df->target_layer_ids[i] = r32(&ptr);
		for(i = 0; i < df->ntargetlayers; i++){
			if(df->target_layer_ids[i] + 1 >= ai->nlayers){
				werrstr("DFlash2 target_layer_id %ud out of range (nlayers=%ud)",
					df->target_layer_ids[i], ai->nlayers);
				goto bad;
			}
		}
		mtpsidecarsz = seek(sfd, 0, 2);
		if(mtpsidecarsz < 4096){
			werrstr("DFlash2 sidecar %s too small (%lld bytes)", path, mtpsidecarsz);
			goto bad;
		}
		ai->dflash     = df;
		mtpsidecarpath = path;
		mtpsidecarfd   = sfd;
		return 0;
	}
	if(draftertype != DRAFTER_MTP){
		werrstr("unsupported drafter type %ud in %s (0 = MTP, 1 = DFlash2)", draftertype, path);
		goto bad;
	}
	if(arch != ai->arch || dmodel != ai->dmodel || nvocab != ai->nvocab ||
	   nexperts != ai->nexperts || nexpertsused != ai->nexperts_used){
		werrstr("MTP sidecar %s does not match model (arch %ud/%ud dmodel %ud/%ud nvocab %ud/%ud experts %ud/%ud used %ud/%ud)",
			path, arch, ai->arch, dmodel, ai->dmodel, nvocab, ai->nvocab,
			nexperts, ai->nexperts, nexpertsused, ai->nexperts_used);
		goto bad;
	}
	if(mtpnlayers == 0){
		werrstr("MTP sidecar %s declares 0 MTP layers", path);
		goto bad;
	}

	ai->mtp_nlayers = mtpnlayers;
	mtpsidecarsz    = seek(sfd, 0, 2);
	if(mtpsidecarsz < 4096){
		werrstr("MTP sidecar %s too small (%lld bytes)", path, mtpsidecarsz);
		goto bad;
	}
	mtpsidecarpath = path;		/* persists for the worker's re-opens */
	mtpsidecarfd   = sfd;
	return 0;

bad:
	close(sfd);
	return -1;
}

static int
loadtensors(AI *ai, int hasbias, int hasqknorm)
{
	if(ai->tiedembed){
		if(streamreadtensor(&ai->wclslo, SHARD_CLSA) < 0)
			return -1;
		ai->tokenembeddingtable = ai->wclslo;
		ai->tokenembeddingtable.shards = ai->wclslo.shards;
		ai->tokenembeddingtable.data = ai->wclslo.shards;
	} else {
		if(streamreadtensor(&ai->tokenembeddingtable, SHARD_NONE) < 0)
			return -1;
	}
	if(ai->arch == ACHONK && ai->ch_quantfmt == 1){
		if(streamreadtensor(&ai->ch_cblm6, SHARD_NONE) < 0 ||
		   streamreadtensor(&ai->ch_cbrtr, SHARD_NONE) < 0)
			return -1;
		if(ai->ch_cblm6.kind != F16 || ai->ch_cblm6.rows != 1 || ai->ch_cblm6.cols != 64 ||
		   ai->ch_cbrtr.kind != F16 || ai->ch_cbrtr.rows != 1 || ai->ch_cbrtr.cols != 4096){
			werrstr("invalid ACHONK LAMQ codebooks: lm6 %d %dx%d rtr %d %dx%d",
				ai->ch_cblm6.kind, ai->ch_cblm6.rows, ai->ch_cblm6.cols,
				ai->ch_cbrtr.kind, ai->ch_cbrtr.rows, ai->ch_cbrtr.cols);
			return -1;
		}
	}

	if(loadlayers(ai, &ai->layers, (int)ai->nlayers, 0, hasbias, hasqknorm) < 0)
		return -1;

	if(ai->arch == AQWEN4){
		if(hcread(&ai->hcmix, 0) < 0)
			return -1;
	} else {
		if(streamreadtensor(&ai->rmsfinalweight, SHARD_NONE) < 0)
			return -1;
	}
	/* ACHONK final wide-residual readout: [nresiduals] logits combining the
	 * three streams before the final norm; emitted between norm and wcls. */
	if(ai->arch == ACHONK){
		if(streamreadtensor(&ai->wr_readout, SHARD_NONE) < 0)
			return -1;
	}
	/* Step 1 ACHONK is CPU-only: wcls stays on the CPU cls split (SHARD_CLSA)
	 * and is never uploaded; the GPU spine arrives in step 2. */
	if(ai->arch == ACHONK){
		if(!ai->tiedembed && streamreadtensor(&ai->wclslo, SHARD_NONE) < 0)
			return -1;
	} else if(!ai->tiedembed && streamreadtensor(&ai->wclslo, SHARD_CLSA | SHARD_GPU) < 0){
		return -1;
	}
	ai->wcls = ai->wclslo;
	/* The GPU cls gemm indexes nvocab rows into the wcls tensor (enqgemm
	 * r1=nvocab). A wcls tensor with fewer rows than nvocab reads weights OOB
	 * -> xe fault. Only the GPU-resident wcls is indexed this way: the
	 * tiedembed/CPU path splits wcls across wclslo/wclshi (SHARD_CLSA), so the
	 * check gates on the GPU tensor existing. */
	if(ai->wcls.gpuid > 0 && ai->wcls.rows < (int)ai->nvocab){
		werrstr("wcls tensor too small for the GPU cls gemm: rows %d < nvocab %ud", ai->wcls.rows, ai->nvocab);
		return -1;
	}

	if(mtpsidecarfd >= 0){
		/* Repoint the stream onto the sidecar for the MTP window. mtprepointbegin
		 * drains the main jobs first (the barrier the design relies on), then
		 * swaps loadctx onto the sidecar fd at foff 4096 (header only, no vocab). */
		if(mtprepointbegin(mtpsidecarfd) < 0)
			return -1;
		if(ai->dflash != nil){
			DFlashModel *df = ai->dflash;
			u32int l;
			TensorSpec dfhdr[] = {
				{ &df->fc,          SHARD_NONE | SHARD_GPU },
				{ &df->hidden_norm, SHARD_NONE },
				{ &df->norm,        SHARD_NONE },
				{ &df->sel_hproj,   SHARD_NONE },
				{ &df->sel_pred,    SHARD_NONE },
				{ &df->sel_succ,    SHARD_NONE },
			};
			if(readspecs(dfhdr, nelem(dfhdr)) < 0)
				return -1;
			df->layers = sbrk64((vlong)df->nlayers * sizeof(DFlashLayer));
			if(df->layers == (void*)-1){
				werrstr("sbrk64 failed for DFlashLayer");
				return -1;
			}
			memset(df->layers, 0, (ulong)((vlong)df->nlayers * sizeof(DFlashLayer)));
			for(l = 0; l < df->nlayers; l++){
				DFlashLayer *dl = &df->layers[l];
				TensorSpec dfl[] = {
					{ &dl->input_norm,     SHARD_NONE },
					{ &dl->attn_conv_base, SHARD_NONE },
					{ &dl->attn_conv_proj, SHARD_NONE | SHARD_GPU },
					{ &dl->wq,             SHARD_NONE | SHARD_GPU },
					{ &dl->wk,             SHARD_NONE | SHARD_GPU },
					{ &dl->wv,             SHARD_NONE | SHARD_GPU },
					{ &dl->wo,             SHARD_NONE | SHARD_GPU },
					{ &dl->q_norm,         SHARD_NONE },
					{ &dl->k_norm,         SHARD_NONE },
					{ &dl->post_attn_norm, SHARD_NONE },
					{ &dl->mlp_conv_base,  SHARD_NONE },
					{ &dl->mlp_conv_proj,  SHARD_NONE | SHARD_GPU },
					{ &dl->w1,             SHARD_NONE | SHARD_GPU },
					{ &dl->w3,             SHARD_NONE | SHARD_GPU },
					{ &dl->w2,             SHARD_NONE | SHARD_GPU },
				};
				if(readspecs(dfl, nelem(dfl)) < 0)
					return -1;
			}
		} else {
		if(ai->arch == AQWEN4){
			TensorSpec mtphdr[] = {
				{ &ai->mtp_pre_fc_norm_embed,  SHARD_NONE },
				{ &ai->mtp_pre_fc_norm_hidden, SHARD_NONE },
				{ &ai->mtpfcembed,             SHARD_R | SHARD_GPU },
				{ &ai->mtpfchidden,            SHARD_R | SHARD_GPU },
			};
			if(readspecs(mtphdr, nelem(mtphdr)) < 0)
				return -1;
			if(hcread(&ai->mtphcmix, 0) < 0)
				return -1;
			/* The MTP fc gemm projects both fc tensors with r1=dmodel
			 * (gpumtpfcq4 enqgemm ge/gh). Fewer rows than dmodel reads weights
			 * OOB -> xe fault. Per-model geometry, rejected at load. */
			if(ai->mtpfcembed.rows < (int)ai->dmodel || ai->mtpfchidden.rows < (int)ai->dmodel){
				werrstr("mtp fc tensor too small for the GPU gemm: mtpfcembed rows %d, mtpfchidden rows %d, want both >= dmodel %ud",
					ai->mtpfcembed.rows, ai->mtpfchidden.rows, ai->dmodel);
				return -1;
			}
		} else {
			int fcmode = (ai->arch == ACHONK) ? SHARD_NONE : SHARD_R | SHARD_GPU;
			TensorSpec mtphdr[] = {
				{ &ai->mtp_pre_fc_norm_embed,  SHARD_NONE },
				{ &ai->mtp_pre_fc_norm_hidden, SHARD_NONE },
				{ &ai->mtp_fc,                 fcmode },
				{ &ai->mtp_norm,               SHARD_NONE },
			};
			if(readspecs(mtphdr, nelem(mtphdr)) < 0)
				return -1;
		}
		if(loadlayers(ai, &ai->mtp_layers, (int)ai->mtp_nlayers, 1, hasbias, hasqknorm) < 0)
			return -1;
		}
		/* Drain the MTP jobs against the sidecar, restore the main fd, and close. */
		if(flushjobs() < 0)
			return -1;
		mtprepointrestore();
		close(mtpsidecarfd);
		mtpsidecarfd = -1;
	}

	return flushjobs();
}

int
aiload(AI *ai, char *aifile, char *mtpfile)
{
	int fd, hasbias, hasqknorm, ok;
	vlong sz, vsz;

	fd = pathopen("/lib/ai/model", &aifile, nil);
	if(fd < 0){
		werrstr("unable to open model file %s: %r", aifile);
		return -1;
	}
	sz = seek(fd, 0, 2);
	seek(fd, 0, 0);
	if(sz < 4096){
		close(fd);
		werrstr("file %s too small (%lld bytes)", aifile, sz);
		return -1;
	}

	memset(ai, 0, sizeof(AI));
	ai->plefd = -1;
	ai->plemap = nil;
	ai->plemapsz = 0;
	ai->plelayer = -1;
	memset(&loadctx, 0, sizeof(loadctx));
	loadctx.path = aifile;
	loadctx.fd = fd;
	loadctx.fsz = sz;
#ifdef PLAN9PORT
	{
		/* Do NOT pre-fault all 35 GiB of PTEs (neither MAP_POPULATE nor aiwarmup
		 * touchrange): unthrottling CPU WC writes into CL_MEM_ALLOC_HOST_PTR
		 * pf_stage_ptr contended with Arc B580 GDDR6/L2 during prefill, slowing
		 * 30k GPU HW Active 7.9s -> 9.0-9.6s (-400..650 tok/s) at 2850 MHz. */
		void *mp = mmap(nil, (size_t)sz, PROT_READ, MAP_PRIVATE, fd, 0);
		if(mp != MAP_FAILED){
			loadctx.mmapbase = (uchar*)mp;
			loadctx.mmapfd = fd;
		}
	}
#endif

	if(loadheader(ai, fd, aifile, &hasbias, &hasqknorm) < 0
	|| loadvocab(ai, fd, sz, &vsz) < 0){
		close(fd);
		return -1;
	}
	/* Open the MTP sidecar after the header (so ai->arch/dmodel/... are set for
	 * the cross-check) and before loadslabs, so its size folds into the slab
	 * budget. mtpsidecarsz stays 0 when no -W sidecar is given. */
	if(mtpfile != nil && loadmtpsidecar(ai, mtpfile) < 0){
		close(fd);
		return -1;
	}
	if(loadslabs(ai, sz + mtpsidecarsz, vsz) < 0){
		close(fd);
		return -1;
	}

	if(loadctx.nshards > 1)
		poolsetgenerating(1);
	ok = loadtensors(ai, hasbias, hasqknorm);
	if(loadctx.nshards > 1)
		poolsetgenerating(0);

	free(loadctx.rbuf);
	loadctx.rbuf = nil;
	close(fd);
	if(ok < 0){
		if(loadctx.err)
			werrstr("%s", loadctx.errbuf);
		return -1;
	}

	fixupqwen35(ai);
	fixupdflash(ai);
	initropecache(ai);
	/* ACHONK step 1 has no GPU spine; the GPU model registrar must not see it. */
	if(gpu.loadaux != nil && ai->arch != ACHONK)
		gpu.loadaux(ai);
	return 0;
}

int
aipleopen(AI *ai, char *plepath, char *aifile)
{
	uchar hdr[PLEHDRBYTES], *ptr;
	char auto_buf[512], *path, *ext;
	u32int kind, totalrows, rowdim, rowbytes, ngram, heads, embeddim, wantrb, ntot, i;
	vlong fsz, need;
	int fd, explicit = (plepath != nil);

	if(ai->arch != AQWEN4 || ai->plelayer < 0)
		return 0;
	if(plepath != nil && strcmp(plepath, "none") == 0)
		return 0;
	if(plepath != nil){
		path = plepath;
	} else {
		snprint(auto_buf, sizeof(auto_buf), "%s", aifile);
		ext = strrchr(auto_buf, '.');
		if(ext != nil && strcmp(ext, ".ai") == 0)
			snprint(ext, sizeof(auto_buf) - (ext - auto_buf), ".ple");
		else
			snprint(auto_buf, sizeof(auto_buf), "%s.ple", aifile);
		path = auto_buf;
	}

	fd = open(path, OREAD);
	if(fd < 0 && !explicit){
		/* aiload may have resolved aifile under /lib/ai/model, leaving
		 * the derived sidecar name relative; mirror that lookup */
		fd = pathopen("/lib/ai/model", &path, nil);
	}
	if(fd < 0){
		if(!explicit){
			fprint(2, "ple: sidecar %s not found; running without PLE\n", path);
			return 0;
		}
		werrstr("unable to open PLE file %s: %r", path);
		return -1;
	}
	fsz = seek(fd, 0, 2);
	if(fsz < PLEHDRBYTES || preadfull(fd, hdr, PLEHDRBYTES, 0) < 0){
		close(fd);
		werrstr("invalid PLE file %s (size=%lld)", path, fsz);
		return -1;
	}
	if(memcmp(hdr, "AIPLE001", 8) != 0){
		close(fd);
		werrstr("invalid PLE magic in %s", path);
		return -1;
	}
	ptr = hdr + 8;
	kind      = r32(&ptr);
	totalrows = r32(&ptr);
	rowdim    = r32(&ptr);
	rowbytes  = r32(&ptr);
	ngram     = r32(&ptr);
	heads     = r32(&ptr);
	embeddim  = r32(&ptr);
	r32(&ptr);

	if(kind == PLE_BF16)
		wantrb = rowdim * 2;
	else if(kind == PLE_Q8K32 && (rowdim % 32) == 0)
		wantrb = (rowdim / 32) * 34;
	else if(kind == PLE_Q4K32 && (rowdim % 32) == 0)
		wantrb = (rowdim / 32) * 18;
	else {
		close(fd);
		werrstr("unsupported PLE kind %ud (rowdim=%ud) in %s", kind, rowdim, path);
		return -1;
	}
	if(totalrows != ai->pletotalrows || rowdim != ai->plerowdim || rowbytes != wantrb ||
	   ngram != ai->plengram || heads != ai->pleheads || embeddim != ai->pleembeddim){
		close(fd);
		werrstr("PLE header mismatch in %s (got rows=%ud dim=%ud rb=%ud ngram=%ud heads=%ud emb=%ud)",
			path, totalrows, rowdim, rowbytes, ngram, heads, embeddim);
		return -1;
	}
	ntot = (ngram - 1) * heads;
	for(i = 0; i < nelem(ai->plemult); i++){
		u64int v = r64(&ptr);
		if(i < ngram && v != ai->plemult[i]){
			close(fd);
			werrstr("PLE multiplier mismatch at %ud in %s", i, path);
			return -1;
		}
	}
	for(i = 0; i < nelem(ai->pleoffsets); i++){
		u64int v = r64(&ptr);
		if(i < ntot && v != ai->pleoffsets[i]){
			close(fd);
			werrstr("PLE offset mismatch at %ud in %s", i, path);
			return -1;
		}
	}
	for(i = 0; i < nelem(ai->plevocabs); i++){
		u64int v = r64(&ptr);
		if(i < ntot && v != ai->plevocabs[i]){
			close(fd);
			werrstr("PLE vocab mismatch at %ud in %s", i, path);
			return -1;
		}
	}
	need = (vlong)PLEHDRBYTES + (vlong)totalrows * rowbytes;
	if(fsz < need){
		close(fd);
		werrstr("PLE file %s truncated (%lld < %lld bytes)", path, fsz, need);
		return -1;
	}

	ai->plefd = fd;
	ai->plekind = (int)kind;
	ai->plerowbytes = rowbytes;
#ifdef PLAN9PORT
	{
		void *mp = mmap(nil, (size_t)need, PROT_READ, MAP_PRIVATE, fd, 0);
		if(mp != MAP_FAILED){
			ai->plemap = (uchar*)mp;
			ai->plemapsz = (uvlong)need;
		}
	}
#endif
	fprint(2, "ple: loaded %s (%s, %ud rows x %ud, %.2f GiB)\n",
		path,
		kind == PLE_Q4K32 ? "q4_k32" : kind == PLE_Q8K32 ? "q8_k32" : "bf16",
		totalrows, rowdim, (double)need / (1024.0 * 1024.0 * 1024.0));
	return 0;
}

void
aifree(AI *ai)
{
#ifdef PLAN9PORT
	if(ai->plemap != nil){
		munmap(ai->plemap, (size_t)ai->plemapsz);
		ai->plemap = nil;
		ai->plemapsz = 0;
	}
#endif
	if(ai->plefd >= 0){
		close(ai->plefd);
		ai->plefd = -1;
	ai->plemap = nil;
	ai->plemapsz = 0;
	}
	if(ai->ropecos != nil)
		free(ai->ropecos);
	if(ai->ropesin != nil)
		free(ai->ropesin);
}
