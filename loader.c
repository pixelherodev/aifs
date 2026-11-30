#include <u.h>
#include <libc.h>
#include <fcall.h>
#include <thread.h>
#include "dat.h"
#include "fns.h"

enum {
	SLABALIGN = 2 * 1024 * 1024,
	STAGESZ   = 64 * 1024 * 1024,
	READCHUNK = 4 * 1024 * 1024,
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
};

typedef struct LoadCtx LoadCtx;
struct LoadCtx {
	char *path;
	int fd;
	vlong fsz;
	vlong foff;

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

	Lock errlk;
	int err;
	char errbuf[256];
};

static LoadCtx loadctx;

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
preadfull(int fd, uchar *dst, vlong n, vlong off)
{
	vlong done = 0, chunk;
	long r;

	while(done < n){
		chunk = n - done;
		if(chunk > READCHUNK)
			chunk = READCHUNK;
		r = pread(fd, dst + done, (long)chunk, off + done);
		if(r <= 0){
			if(r == 0)
				loadseterr("read truncated at %lld / %lld bytes", off + done, loadctx.fsz);
			else
				loadseterr("pread at %lld: %r", off + done);
			return -1;
		}
		done += r;
	}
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
		if(j->direct){
			if(preadfull(fd, dst, len, j->foff + off) < 0)
				return;
		} else {
			memmove(dst, j->src + off, (ulong)len);
		}
		sh->data = dst;
		break;
	case Q8_K64:
		assert((r0 & 15) == 0 && (r1 == t->rows || (r1 & 15) == 0));
		v3geom(t->kind, r0, t->cols, nil, nil, &blkoff);
		v3geom(t->kind, nrows, t->cols, nil, nil, &blklen);
		dst = slaballoc(tid, blklen);
		if(j->direct){
			if(preadfull(fd, dst, blklen, j->foff + blkoff) < 0)
				return;
		} else {
			memmove(dst, j->src + blkoff, (ulong)blklen);
		}
		sh->data = dst;
		break;
	case Q4_K128:
	case Z7_K128:
	case D2_5H_K64:
		assert((r0 & 15) == 0 && (r1 == t->rows || (r1 & 15) == 0));
		v3geom(t->kind, t->rows, t->cols, nil, &ngroups, &totblk);
		v3geom(t->kind, r0, t->cols, nil, nil, &blkoff);
		v3geom(t->kind, nrows, t->cols, nil, nil, &blklen);
		doff = ((vlong)(r0 >> 4) * ngroups) * 16 * 2;
		dlen = ((vlong)(nrows >> 4) * ngroups) * 16 * 2;
		srcdoff = (totblk + 63) & ~63LL;
		dst = slaballoc(tid, ((blklen + 63) & ~63LL) + dlen);
		dstd = (ushort*)(dst + ((blklen + 63) & ~63LL));
		if(j->direct){
			if(preadfull(fd, dst, blklen, j->foff + blkoff) < 0)
				return;
			if(preadfull(fd, (uchar*)dstd, dlen, j->foff + srcdoff + doff) < 0)
				return;
		} else {
			memmove(dst, j->src + blkoff, (ulong)blklen);
			memmove(dstd, j->src + srcdoff + doff, (ulong)dlen);
		}
		sh->data = dst;
		sh->d = dstd;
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
	for(i = 0; i < loadctx.njobs && !loadctx.err; i++)
		copyshard(&loadctx.jobs[i], tid, fd);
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
		pool.taskmode = 3;
		targetgen = ++pool.taskgen;
		ailoadstep(0);
		for(i = 1; i < loadctx.nshards; i++)
			mwait(&pool.donegen[i], targetgen);
		pool.taskmode = 0;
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
		if(preadfull(loadctx.fd, loadctx.rbuf + rem, toread, loadctx.foff + rem) < 0)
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
streamreadtensor(Tensor *out, int mode)
{
	uchar *hdr, *dst;
	vlong nbytes, avail, take;
	ShardJob *j;

	memset(out, 0, sizeof(*out));
	if(streamalign64() < 0)
		return -1;
	if(streamensure(64) < 0)
		return -1;

	hdr = loadctx.rbuf + loadctx.rpos;
	out->kind = GBIT32(hdr);
	out->rows = GBIT32(hdr + 4);
	out->cols = GBIT32(hdr + 8);
	loadctx.rpos += 64;
	loadctx.foff += 64;

	nbytes = tensorbytes(out->kind, out->rows, out->cols);
	if(loadctx.foff + nbytes > loadctx.fsz){
		loadseterr("tensor (%d x %d, kind %d) exceeds file size at %lld", out->rows, out->cols, out->kind, loadctx.foff);
		return -1;
	}

	if((mode & SHARD_GPU) && gpusupports(out->kind, out->rows, out->cols)){
		int gsize = 0, ngroups = 0, gid;
		vlong blkbytes = 0;
		v3geom(out->kind, out->rows, out->cols, &gsize, &ngroups, &blkbytes);
		if(nbytes > STAGESZ){
			if(flushjobs() < 0)
				return -1;
			gid = gpuuploadfd(out->kind, out->rows, out->cols, gsize, ngroups,
				loadctx.fd, loadctx.foff, blkbytes, nbytes, loadctx.rbuf, STAGESZ);
			loadctx.foff += nbytes;
			loadctx.rpos = 0;
			loadctx.rlen = 0;
		} else {
			if(streamensure(nbytes) < 0)
				return -1;
			gid = gpuupload(out->kind, out->rows, out->cols, gsize, ngroups,
				loadctx.rbuf + loadctx.rpos, blkbytes, nbytes);
			loadctx.rpos += nbytes;
			loadctx.foff += nbytes;
		}
		if(gid <= 0){
			loadseterr("gpuupload failed for tensor (%d x %d, kind %d)", out->rows, out->cols, out->kind);
			return -1;
		}
		out->gpuid = gid;
		out->data = (void*)(uintptr)gid;
		return 0;
	}
	mode &= ~SHARD_GPU;

	if(mode == SHARD_NONE){
		dst = sbrk64(nbytes);
		if(dst == (uchar*)-1){
			loadseterr("sbrk64 failed allocating %lld bytes for tensor", nbytes);
			return -1;
		}
		out->data = dst;
		if(out->kind == Q4_K128 || out->kind == Z7_K128 || out->kind == D2_5H_K64){
			vlong blkbytes;
			v3geom(out->kind, out->rows, out->cols, nil, nil, &blkbytes);
			out->d = (ushort*)(dst + ((blkbytes + 63) & ~63LL));
		}
		avail = loadctx.rlen - loadctx.rpos;
		take = (avail < nbytes) ? avail : nbytes;
		if(take > 0){
			memmove(dst, loadctx.rbuf + loadctx.rpos, (ulong)take);
			loadctx.rpos += take;
			loadctx.foff += take;
		}
		if(take < nbytes){
			if(flushjobs() < 0)
				return -1;
			loadctx.rpos = 0;
			loadctx.rlen = 0;
			if(preadfull(loadctx.fd, dst + take, nbytes - take, loadctx.foff) < 0)
				return -1;
			loadctx.foff += nbytes - take;
		}
		return 0;
	}

	if(mode == SHARD_CLSA){
		/* Split wcls into [0, clssplit) and [clssplit, nvocab) so draftvocab is balanced. */
		Tensor *lo = out;
		Tensor *hi = out + 1;
		*hi = *lo;
		lo->shards = allocshards(loadctx.nshards);
		lo->data = lo->shards;
		hi->shards = allocshards(loadctx.nshards);
		hi->data = hi->shards;
		if(nbytes > STAGESZ){
			if(flushjobs() < 0)
				return -1;
			j = &loadctx.jobs[loadctx.njobs++];
			j->dst = lo; j->mode = SHARD_CLSA; j->direct = 1; j->src = nil; j->foff = loadctx.foff;
			j = &loadctx.jobs[loadctx.njobs++];
			j->dst = hi; j->mode = SHARD_CLSB; j->direct = 1; j->src = nil; j->foff = loadctx.foff;
			if(flushjobs() < 0)
				return -1;
			loadctx.foff += nbytes;
			loadctx.rpos = 0;
			loadctx.rlen = 0;
			return 0;
		}
		if(loadctx.njobs + 2 > MAXJOBS){
			if(flushjobs() < 0)
				return -1;
		}
		if(streamensure(nbytes) < 0)
			return -1;
		j = &loadctx.jobs[loadctx.njobs++];
		j->dst = lo; j->mode = SHARD_CLSA; j->direct = 0; j->src = loadctx.rbuf + loadctx.rpos; j->foff = loadctx.foff;
		j = &loadctx.jobs[loadctx.njobs++];
		j->dst = hi; j->mode = SHARD_CLSB; j->direct = 0; j->src = loadctx.rbuf + loadctx.rpos; j->foff = loadctx.foff;
		loadctx.rpos += nbytes;
		loadctx.foff += nbytes;
		return 0;
	}

	out->shards = allocshards(loadctx.nshards);
	out->data = out->shards;

	if(nbytes > STAGESZ){
		if(flushjobs() < 0)
			return -1;
		j = &loadctx.jobs[loadctx.njobs++];
		j->dst = out;
		j->mode = mode;
		j->direct = 1;
		j->src = nil;
		j->foff = loadctx.foff;
		if(flushjobs() < 0)
			return -1;
		loadctx.foff += nbytes;
		loadctx.rpos = 0;
		loadctx.rlen = 0;
		return 0;
	}

	if(loadctx.njobs >= MAXJOBS){
		if(flushjobs() < 0)
			return -1;
	}
	if(streamensure(nbytes) < 0)
		return -1;

	j = &loadctx.jobs[loadctx.njobs++];
	j->dst = out;
	j->mode = mode;
	j->direct = 0;
	j->src = loadctx.rbuf + loadctx.rpos;
	j->foff = loadctx.foff;
	loadctx.rpos += nbytes;
	loadctx.foff += nbytes;
	return 0;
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

static int
layerread(AI *ai, int type, int is_moe, int hasbias, int hasqknorm, LayerWeights *lw)
{
	lw->type = type;
	if(streamreadtensor(&lw->rmsattweight, SHARD_NONE) < 0)
		return -1;

	if(lw->type == LAYER_LINEAR_ATTN){
		if(streamreadtensor(&lw->in_proj_qkv, SHARD_GDNQKV | SHARD_GPU) < 0) return -1;
		if(streamreadtensor(&lw->in_proj_z,   SHARD_GDNZ | SHARD_GPU) < 0)   return -1;
		if(streamreadtensor(&lw->in_proj_a,   SHARD_NONE) < 0)               return -1;
		if(streamreadtensor(&lw->in_proj_b,   SHARD_NONE) < 0)               return -1;
		if(streamreadtensor(&lw->conv1d_w,    SHARD_NONE) < 0)               return -1;
		if(streamreadtensor(&lw->dt_bias,     SHARD_NONE) < 0)               return -1;
		if(streamreadtensor(&lw->A_log,       SHARD_NONE) < 0)               return -1;
		if(streamreadtensor(&lw->lin_norm,    SHARD_NONE) < 0)               return -1;
		if(streamreadtensor(&lw->out_proj,    SHARD_R | SHARD_GPU) < 0)      return -1;
	}else{
		if(streamreadtensor(&lw->wq, SHARD_Q | SHARD_GPU) < 0)  return -1;
		if(streamreadtensor(&lw->wk, SHARD_KV | SHARD_GPU) < 0) return -1;
		if(streamreadtensor(&lw->wv, SHARD_KV | SHARD_GPU) < 0) return -1;
		if(streamreadtensor(&lw->wo, SHARD_R | SHARD_GPU) < 0)  return -1;

		if(hasqknorm){
			if(streamreadtensor(&lw->q_norm, SHARD_NONE) < 0) return -1;
			if(streamreadtensor(&lw->k_norm, SHARD_NONE) < 0) return -1;
		}

		if(hasbias){
			if(streamreadtensor(&lw->bq, SHARD_NONE) < 0) return -1;
			if(streamreadtensor(&lw->bk, SHARD_NONE) < 0) return -1;
			if(streamreadtensor(&lw->bv, SHARD_NONE) < 0) return -1;
		}
	}

	if(streamreadtensor(&lw->rmsffnweight, SHARD_NONE) < 0)
		return -1;
	lw->is_moe = is_moe;
	if(lw->is_moe){
		int e;
		if(streamreadtensor(&lw->gate, SHARD_GATE) < 0)
			return -1;
		lw->ew1 = sbrk64((vlong)ai->nexperts * sizeof(Tensor));
		lw->ew3 = sbrk64((vlong)ai->nexperts * sizeof(Tensor));
		lw->ew2 = sbrk64((vlong)ai->nexperts * sizeof(Tensor));
		if(lw->ew1 == (void*)-1 || lw->ew3 == (void*)-1 || lw->ew2 == (void*)-1){
			werrstr("sbrk64 failed for MoE expert tensors");
			return -1;
		}
		for(e = 0; e < (int)ai->nexperts; e++){
			if(streamreadtensor(&lw->ew1[e], SHARD_MOEFFN) < 0) return -1;
			if(streamreadtensor(&lw->ew3[e], SHARD_MOEFFN) < 0) return -1;
			if(streamreadtensor(&lw->ew2[e], SHARD_R) < 0)      return -1;
		}
		if(ai->shared_dff > 0){
			if(streamreadtensor(&lw->shared_gate, SHARD_NONE) < 0)               return -1;
			if(streamreadtensor(&lw->sharedw1,    SHARD_SHARED | SHARD_GPU) < 0) return -1;
			if(streamreadtensor(&lw->sharedw3,    SHARD_SHARED | SHARD_GPU) < 0) return -1;
			if(streamreadtensor(&lw->shared_w2,   SHARD_R | SHARD_GPU) < 0)      return -1;
		}
	}else{
		if(streamreadtensor(&lw->w1, SHARD_FFN) < 0) return -1;
		if(streamreadtensor(&lw->w3, SHARD_FFN) < 0) return -1;
		if(streamreadtensor(&lw->w2, SHARD_R) < 0)   return -1;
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
uploadaux(Tensor *t)
{
	if(t->data == nil || t->gpuid > 0)
		return;
	ensuref32(t);
	t->gpuid = gpuuploadf32((float*)t->data, (vlong)t->rows * t->cols);
}

static void
uploadlayeraux(LayerWeights *lw)
{
	uploadaux(&lw->rmsattweight);
	uploadaux(&lw->rmsffnweight);
	if(lw->type == LAYER_LINEAR_ATTN){
		uploadaux(&lw->in_proj_a);
		uploadaux(&lw->in_proj_b);
		uploadaux(&lw->conv1d_w);
		uploadaux(&lw->dt_bias);
		uploadaux(&lw->A_log);
		uploadaux(&lw->lin_norm);
	} else {
		uploadaux(&lw->q_norm);
		uploadaux(&lw->k_norm);
		uploadaux(&lw->bq);
		uploadaux(&lw->bk);
		uploadaux(&lw->bv);
	}
}

static void
gpuloadaux(AI *ai)
{
	int l;
	vlong ropen;

	if(!gpuactive())
		return;
	uploadaux(&ai->rmsfinalweight);
	for(l = 0; l < (int)ai->nlayers; l++)
		uploadlayeraux(&ai->layers[l]);
	if(ai->mtp_nlayers > 0){
		uploadaux(&ai->mtp_norm);
		for(l = 0; l < (int)ai->mtp_nlayers; l++)
			uploadlayeraux(&ai->mtp_layers[l]);
	}
	ropen = (vlong)ai->maxseq * (ai->ropedim / 2);
	ai->gpuropecos = gpuuploadf32(ai->ropecos, ropen);
	ai->gpuropesin = gpuuploadf32(ai->ropesin, ropen);
}

int
aiload(AI *ai, char *aifile)
{
	int fd, l, hasbias, hasqknorm, i, nshards;
	vlong sz, vsz, slabcap;
	uchar hdr[4096], *ptr, *base;
	uintptr raw;
	u32int magic, ver;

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
	memset(&loadctx, 0, sizeof(loadctx));
	loadctx.path = aifile;
	loadctx.fd = fd;
	loadctx.fsz = sz;

	if(preadfull(fd, hdr, 4096, 0) < 0){
		close(fd);
		werrstr("%s", loadctx.errbuf);
		return -1;
	}

	ptr = hdr;
	magic = r32(&ptr);
	ver = r32(&ptr);
	if(magic != AIMAGIC){
		close(fd);
		werrstr("invalid magic 0x%ux in %s", magic, aifile);
		return -1;
	}
	if(ver != 3){
		close(fd);
		werrstr("invalid version %d in %s: only v3 is supported", ver, aifile);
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
	hasbias         = r32(&ptr);
	hasqknorm       = r32(&ptr);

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
	ai->mtp_nlayers         = r32(&ptr);
	ai->mtp_dedicated_embed = r32(&ptr);

	vsz = (vlong)ai->nstrpool
		+ (vlong)ai->nvocab * sizeof(u32int)
		+ 256 * sizeof(u32int)
		+ (vlong)(ai->nvocab + 1) * sizeof(u32int)
		+ (vlong)ai->nmerges * 12;
	if(4096 + vsz > sz){
		close(fd);
		werrstr("vocab section (%lld bytes) exceeds file size", vsz);
		return -1;
	}

	ai->buf = sbrk64(vsz);
	if(ai->buf == (uchar*)-1){
		close(fd);
		werrstr("sbrk64 failed allocating %lld bytes for vocab", vsz);
		return -1;
	}
	if(preadfull(fd, ai->buf, vsz, 4096) < 0){
		close(fd);
		werrstr("%s", loadctx.errbuf);
		return -1;
	}

	ptr = ai->buf;
	ai->strpool = (char*)ptr;
	ptr += ai->nstrpool;

	ai->tokoff = (u32int*)ptr;
	ptr += (vlong)ai->nvocab * sizeof(u32int);

	ai->bytetotok = (u32int*)ptr;
	ptr += 256 * sizeof(u32int);

	ai->csroff = (u32int*)ptr;
	ptr += (vlong)(ai->nvocab + 1) * sizeof(u32int);

	ai->merges = ptr;
	ptr += (vlong)ai->nmerges * 12;

	{
		u32int m, maxid, tid;
		uchar *mp;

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
		/* Older v3 files missed "<think>" in safetensors.c; recover from vocab. */
		if(ai->thinkstart == 0 || ai->thinkstart >= ai->nvocab){
			for(tid = ai->specstart; tid < ai->nvocab; tid++){
				if(strcmp(ai->strpool + ai->tokoff[tid], "<think>") == 0){
					ai->thinkstart = tid;
					break;
				}
			}
		}
		if(ai->thinkend == 0 || ai->thinkend >= ai->nvocab){
			for(tid = ai->specstart; tid < ai->nvocab; tid++){
				if(strcmp(ai->strpool + ai->tokoff[tid], "</think>") == 0){
					ai->thinkend = tid;
					break;
				}
			}
		}
		if(ai->eos > 0 && ai->eos < ai->specstart)
			ai->specstart = ai->eos;
		if(ai->imstart > 0 && ai->imstart < ai->specstart)
			ai->specstart = ai->imstart;
		if(ai->imend > 0 && ai->imend < ai->specstart)
			ai->specstart = ai->imend;
		if(ai->thinkstart > 0 && ai->thinkstart < ai->nvocab && ai->thinkstart < ai->specstart)
			ai->specstart = ai->thinkstart;
		if(ai->thinkend > 0 && ai->thinkend < ai->nvocab && ai->thinkend < ai->specstart)
			ai->specstart = ai->thinkend;
		if(ai->specstart < ai->nvocab)
			ai->specstart &= ~15U;
		ai->clssplit = (32768U < ai->specstart) ? 32768U : 0;
	}

	/*
	 * Allocate one contiguous 2 MiB-aligned weight slab per worker thread so
	 * every worker's row-slices live in disjoint L1 page tables (~100 MiB total
	 * across 32 Plan 9 procs instead of 3.2 GiB).
	 */
	nshards = (pool.nthreads > 0) ? pool.nthreads : 1;
	ai->nshards = nshards;
	boundsinitai(ai, nshards);

	slabcap = (sz / nshards) + (sz / nshards) / 4 + 64 * 1024 * 1024;
	slabcap = (slabcap + SLABALIGN - 1) & ~(vlong)(SLABALIGN - 1);
	raw = (uintptr)sbrk((vlong)nshards * slabcap + SLABALIGN);
	if((void*)raw == (void*)-1){
		close(fd);
		werrstr("sbrk failed allocating %d x %lld byte weight slabs", nshards, slabcap);
		return -1;
	}
	base = (uchar*)((raw + SLABALIGN - 1) & ~(uintptr)(SLABALIGN - 1));
	for(i = 0; i < nshards; i++){
		ai->slabs[i] = base + (vlong)i * slabcap;
		ai->slabsz[i] = slabcap;
		loadctx.slabcur[i] = ai->slabs[i];
		loadctx.slabend[i] = ai->slabs[i] + slabcap;
	}

	loadctx.nshards = nshards;
	loadctx.foff = (4096 + vsz + 63) & ~63LL;
	loadctx.rbuf = malloc(STAGESZ + 64);
	if(loadctx.rbuf == nil){
		close(fd);
		werrstr("OOM allocating %d byte load staging buffer", STAGESZ);
		return -1;
	}

	if(nshards > 1)
		poolsetgenerating(1);

	if(ai->tiedembed){
		if(streamreadtensor(&ai->wclslo, SHARD_CLSA) < 0)
			goto fail;
		ai->tokenembeddingtable = ai->wclslo;
		ai->tokenembeddingtable.shards = ai->wclslo.shards;
		ai->tokenembeddingtable.data = ai->wclslo.shards;
	} else {
		if(streamreadtensor(&ai->tokenembeddingtable, SHARD_NONE) < 0)
			goto fail;
	}

	ai->layers = sbrk64((vlong)ai->nlayers * sizeof(LayerWeights));
	if(ai->layers == (void*)-1){
		loadseterr("sbrk64 failed for LayerWeights array");
		goto fail;
	}
	memset(ai->layers, 0, (vlong)ai->nlayers * sizeof(LayerWeights));

	for(l = 0; l < (int)ai->nlayers; l++){
		if(layerread(ai, ai->layer_types[l], ai->layer_moe[l], hasbias, hasqknorm, &ai->layers[l]) < 0)
			goto fail;
	}

	if(streamreadtensor(&ai->rmsfinalweight, SHARD_NONE) < 0)
		goto fail;
	if(!ai->tiedembed){
		if(streamreadtensor(&ai->wclslo, SHARD_CLSA | SHARD_GPU) < 0)
			goto fail;
	}
	ai->wcls = ai->wclslo;

	if(ai->mtp_nlayers > 0){
		if(streamreadtensor(&ai->mtp_pre_fc_norm_embed, SHARD_NONE) < 0)  goto fail;
		if(streamreadtensor(&ai->mtp_pre_fc_norm_hidden, SHARD_NONE) < 0) goto fail;
		if(streamreadtensor(&ai->mtp_fc, SHARD_R | SHARD_GPU) < 0)        goto fail;
		if(streamreadtensor(&ai->mtp_norm, SHARD_NONE) < 0)               goto fail;
		ai->mtp_layers = sbrk64((vlong)ai->mtp_nlayers * sizeof(LayerWeights));
		if(ai->mtp_layers == (void*)-1){
			loadseterr("sbrk64 failed for MTP LayerWeights array");
			goto fail;
		}
		memset(ai->mtp_layers, 0, (vlong)ai->mtp_nlayers * sizeof(LayerWeights));
		for(l = 0; l < (int)ai->mtp_nlayers; l++){
			if(layerread(ai, LAYER_FULL_ATTN, (ai->nexperts > 0), hasbias, hasqknorm, &ai->mtp_layers[l]) < 0)
				goto fail;
		}
	}

	if(flushjobs() < 0)
		goto fail;

	if(nshards > 1)
		poolsetgenerating(0);
	free(loadctx.rbuf);
	loadctx.rbuf = nil;
	close(fd);

	if(ai->arch == AQWEN35){
		addone(&ai->rmsfinalweight);
		for(l = 0; l < (int)ai->nlayers; l++){
			LayerWeights *lw = &ai->layers[l];
			addone(&lw->rmsattweight);
			addone(&lw->rmsffnweight);
			addone(&lw->q_norm);
			addone(&lw->k_norm);
			ensuref32(&lw->conv1d_w);
			if(lw->conv1d_w.data != nil && lw->conv1d_w.cols > 1){
				int cr, cc, rows, cols;
				float *src, *tmp;
				rows = lw->conv1d_w.rows;
				cols = lw->conv1d_w.cols;
				src = (float*)lw->conv1d_w.data;
				tmp = malloc((vlong)rows * cols * sizeof(float));
				if(tmp == nil)
					sysfatal("oom transposing conv1d_w");
				for(cr = 0; cr < rows; cr++)
					for(cc = 0; cc < cols; cc++)
						tmp[(vlong)cc * rows + cr] = src[(vlong)cr * cols + cc];
				memmove(src, tmp, (vlong)rows * cols * sizeof(float));
				free(tmp);
				lw->conv1d_w.rows = cols;
				lw->conv1d_w.cols = rows;
			}
			ensuref32(&lw->dt_bias);
			ensuref32(&lw->A_log);
			ensuref32(&lw->lin_norm);
		}
		if(ai->mtp_nlayers > 0){
			addone(&ai->mtp_pre_fc_norm_embed);
			addone(&ai->mtp_pre_fc_norm_hidden);
			addone(&ai->mtp_norm);
			for(l = 0; l < (int)ai->mtp_nlayers; l++){
				LayerWeights *lw = &ai->mtp_layers[l];
				addone(&lw->rmsattweight);
				addone(&lw->rmsffnweight);
				addone(&lw->q_norm);
				addone(&lw->k_norm);
			}
		}
	}

	initropecache(ai);
	gpuloadaux(ai);
	return 0;

fail:
	if(nshards > 1)
		poolsetgenerating(0);
	free(loadctx.rbuf);
	loadctx.rbuf = nil;
	close(fd);
	if(loadctx.err)
		werrstr("%s", loadctx.errbuf);
	return -1;
}

void
aifree(AI *ai)
{
	if(ai->ropecos != nil)
		free(ai->ropecos);
	if(ai->ropesin != nil)
		free(ai->ropesin);
}
