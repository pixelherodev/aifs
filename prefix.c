#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

enum {
	NPCACHE = 4,
	MINDISKCACHETOK = 512,
};

typedef struct PrefixCache PrefixCache;
typedef struct PrefixDiskHdr PrefixDiskHdr;

struct PrefixCache {
	int valid;
	uvlong lastused;
	u64int h1;
	u64int h2;
	ulong syslen;
	char *sysprompt;
	AISessionSnapshot snap;
	uchar *kv;
	vlong kvbytes;
	uchar *mtpkv;
	vlong mtpkvbytes;
};

struct PrefixDiskHdr {
	char magic[8];
	u64int h1;
	u64int h2;
	u64int syslen;
	u32int pos;
	u32int mtppos;
	u32int mtphvalid;
	u32int replen;
	u32int reppos;
	u32int nfull;
	u32int nkvheads;
	u32int dhead;
	u32int mtpnlayers;
	u32int idxheaddim;
	u32int idxcompress;
	u32int krowb;
	u32int vrowb;
	vlong convsize;
	vlong statesize;
	vlong pleconvsize;
	vlong idxkrawsize;
	vlong mtpidxkrawsize;
	vlong mtphsize;
	u32int rephist[REPPEN_WIN];
	u32int pletokhist[8];
};

static struct {
	QLock lk;
	int nfull;
	AISessionSnapshot *tmpl;
	char *modelpath;
	PrefixCache slots[NPCACHE];
	uvlong gen;
} pstore;

void
prefixinit(int nfull, AISessionSnapshot *tmpl, char *modelpath)
{
	memset(&pstore, 0, sizeof(pstore));
	pstore.nfull = nfull;
	pstore.tmpl = tmpl;
	pstore.modelpath = modelpath;
}

void
prefixhashbytes(u64int *h1, u64int *h2, void *data, ulong len)
{
	uchar *p = data;
	ulong i;
	u64int a = *h1, b = *h2;

	for(i = 0; i < len; i++){
		a ^= p[i];
		a *= 0x100000001b3ULL;
		b ^= (u64int)p[i] + (b >> 7);
		b *= 0x9e3779b97f4a7c15ULL;
	}
	*h1 = a;
	*h2 = b;
}

void
prefixhash(AI *ai, char *modelpath, char *sysprompt, ulong syslen, u64int *h1out, u64int *h2out)
{
	char *base;
	u32int dims[10];
	u64int h1 = 0xcbf29ce484222325ULL;
	u64int h2 = 0x517cc1b727220a95ULL;

	base = strrchr(modelpath, '/');
	base = base != nil ? base + 1 : modelpath;
	prefixhashbytes(&h1, &h2, base, strlen(base));

	dims[0] = ai->nvocab;
	dims[1] = ai->dmodel;
	dims[2] = ai->nlayers;
	dims[3] = ai->nkvheads;
	dims[4] = ai->dhead;
	dims[5] = ai->linear_d_v;
	dims[6] = ai->mtp_nlayers;
	dims[7] = (ai->plefd >= 0) ? 1 : 0;
	/* KV row widths encode the quant/bf16 mode: without them a snapshot
	 * written under one -Q mode validates and loads under the other,
	 * reinterpreting every KV/GDN row. */
	dims[8] = (u32int)ai->krowb;
	dims[9] = (u32int)ai->vrowb;
	prefixhashbytes(&h1, &h2, dims, sizeof(dims));
	prefixhashbytes(&h1, &h2, sysprompt, syslen);
	*h1out = h1;
	*h2out = h2;
}

static char*
prefixcachepath(u64int h1, u64int h2, int makedir)
{
	char *dir, *path;

	dir = cachedir();
	if(dir == nil)
		return nil;
	if(makedir && mkdirp(dir) < 0){
		fprint(2, "aifs: prefix cache mkdir %s failed: %r\n", dir);
		free(dir);
		return nil;
	}
	path = smprint("%s/%016llux%016llux.aisnap", dir, h1, h2);
	free(dir);
	return path;
}

static void
prefixkvdims(AI *ai, u32int pos, u32int mtppos, vlong *kvbytes, vlong *mtpkvbytes)
{
	if(ai->arch == ACHONK){
		vlong wr, st, cv, kv, idx;
		chonksnapdims(ai, (int)pos, &wr, &st, &cv, &kv, &idx);
		*kvbytes = wr + st + cv + 2 * kv + idx;
		*mtpkvbytes = 0;
		return;
	}
	vlong pairrow = ai->krowb + ai->vrowb;
	vlong idxrow = (ai->arch == AQWEN4 && ai->idxnheads > 0 && ai->idxcompress > 0) ? (vlong)ai->idxheaddim * sizeof(u16int) : 0;
	vlong nblk = (idxrow > 0) ? (vlong)(pos / ai->idxcompress) : 0;
	vlong mnblk = (idxrow > 0) ? (vlong)(mtppos / ai->idxcompress) : 0;

	*kvbytes = (vlong)pstore.nfull * ai->nkvheads * pos * pairrow + (vlong)pstore.nfull * nblk * idxrow;
	*mtpkvbytes = (vlong)ai->mtp_nlayers * ai->nkvheads * mtppos * pairrow + (vlong)ai->mtp_nlayers * mnblk * idxrow;
}

static int
prefixchonkcopy(AISession *s, uchar *buf, int pos, int save)
{
	vlong wr, st, cv, kv, idx;
	uchar *p = buf;

	chonksnapdims(s->ai, pos, &wr, &st, &cv, &kv, &idx);
	if(save)
		return chonksnapsave(s, pos, p, p + wr, p + wr + st, p + wr + st + cv, p + wr + st + cv + kv, p + wr + st + cv + 2 * kv);
	return chonksnaprestore(s, pos, p, p + wr, p + wr + st, p + wr + st + cv, p + wr + st + cv + kv, p + wr + st + cv + 2 * kv);
}

static void
prefixcacheclear(PrefixCache *pc)
{
	free(pc->sysprompt);
	pc->sysprompt = nil;
	free(pc->kv);
	pc->kv = nil;
	pc->kvbytes = 0;
	free(pc->mtpkv);
	pc->mtpkv = nil;
	pc->mtpkvbytes = 0;
	aisnapfree(&pc->snap);
	pc->valid = 0;
}

static int
allocbuf(void **dst, vlong sz)
{
	if(sz <= 0)
		return 0;
	*dst = malloc((ulong)sz);
	return (*dst != nil) ? 0 : -1;
}

static int
prefixcachealloc(PrefixCache *pc, vlong kvbytes, vlong mtpkvbytes, AISessionSnapshot *tmpl)
{
	pc->kvbytes = kvbytes;
	pc->mtpkvbytes = mtpkvbytes;
	pc->snap.convsize = tmpl->convsize;
	pc->snap.statesize = tmpl->statesize;
	pc->snap.pleconvsize = tmpl->pleconvsize;
	pc->snap.idxkrawsize = tmpl->idxkrawsize;
	pc->snap.mtpidxkrawsize = tmpl->mtpidxkrawsize;
	pc->snap.mtp_hsize = tmpl->mtp_hsize;
	if(allocbuf((void**)&pc->kv, kvbytes) < 0
	|| allocbuf((void**)&pc->mtpkv, mtpkvbytes) < 0
	|| allocbuf((void**)&pc->snap.gdnconv, tmpl->convsize) < 0
	|| allocbuf((void**)&pc->snap.gdnstate, tmpl->statesize) < 0
	|| allocbuf((void**)&pc->snap.pleconv, tmpl->pleconvsize) < 0
	|| allocbuf((void**)&pc->snap.idxkraw, tmpl->idxkrawsize) < 0
	|| allocbuf((void**)&pc->snap.mtpidxkraw, tmpl->mtpidxkrawsize) < 0
	|| allocbuf((void**)&pc->snap.mtp_h, tmpl->mtp_hsize) < 0)
		return -1;
	return 0;
}

static void
prefixkvplane(uchar **pp, uchar *kbase, uchar *vbase, int nlayers, int nkvheads, int npos, int maxseq, vlong krow, vlong vrow, int tocache)
{
	uchar *p = *pp;
	vlong kstride = (vlong)maxseq * krow, vstride = (vlong)maxseq * vrow;
	vlong kslice = (vlong)npos * krow, vslice = (vlong)npos * vrow;
	int l, h;

	for(l = 0; l < nlayers; l++){
		for(h = 0; h < nkvheads; h++){
			vlong koff = ((vlong)l * nkvheads + h) * kstride;
			vlong voff = ((vlong)l * nkvheads + h) * vstride;
			if(tocache){
				memmove(p, kbase + koff, (ulong)kslice);
				p += kslice;
				memmove(p, vbase + voff, (ulong)vslice);
				p += vslice;
			} else {
				memmove(kbase + koff, p, (ulong)kslice);
				p += kslice;
				memmove(vbase + voff, p, (ulong)vslice);
				p += vslice;
			}
		}
	}
	*pp = p;
}

static void
prefixidxplane(uchar **pp, u16int *blkbase, int nlayers, int npos, int maxseq, int idxcompress, int idxheaddim, int tocache)
{
	uchar *p = *pp;
	vlong nblk, maxblks, stride, slice;
	int l;

	if(blkbase == nil || nlayers <= 0 || idxcompress <= 0 || idxheaddim <= 0)
		return;
	nblk = (vlong)(npos / idxcompress);
	if(nblk <= 0)
		return;
	maxblks = (vlong)(maxseq / idxcompress);
	stride = maxblks * idxheaddim * sizeof(u16int);
	slice = nblk * idxheaddim * sizeof(u16int);
	for(l = 0; l < nlayers; l++){
		uchar *bp = (uchar*)blkbase + (vlong)l * stride;
		if(tocache)
			memmove(p, bp, (ulong)slice);
		else
			memmove(bp, p, (ulong)slice);
		p += slice;
	}
	*pp = p;
}

static void
prefixkvcopy(AISession *s, PrefixCache *pc, int tocache)
{
	AI *ai = s->ai;
	uchar *p;

	p = pc->kv;
	prefixkvplane(&p, (uchar*)s->kcache.data, (uchar*)s->vcache.data,
		pstore.nfull, (int)ai->nkvheads, pc->snap.pos, (int)ai->maxseq, ai->krowb, ai->vrowb, tocache);
	if(ai->arch == AQWEN4 && ai->idxnheads > 0)
		prefixidxplane(&p, s->idxkblk, pstore.nfull, (int)pc->snap.pos, (int)ai->maxseq,
			(int)ai->idxcompress, (int)ai->idxheaddim, tocache);

	if(ai->mtp_nlayers > 0 && pc->snap.mtp_pos > 0 && pc->mtpkv != nil){
		p = pc->mtpkv;
		prefixkvplane(&p, (uchar*)s->mtp_kcache.data, (uchar*)s->mtp_vcache.data,
			(int)ai->mtp_nlayers, (int)ai->nkvheads, pc->snap.mtp_pos, (int)ai->maxseq, ai->krowb, ai->vrowb, tocache);
		if(ai->arch == AQWEN4 && ai->idxnheads > 0)
			prefixidxplane(&p, s->mtpidxkblk, (int)ai->mtp_nlayers, pc->snap.mtp_pos, (int)ai->maxseq,
				(int)ai->idxcompress, (int)ai->idxheaddim, tocache);
	}
}

static int
ioif(int fd, void *buf, vlong n, int dowrite)
{
	if(n <= 0)
		return 0;
	return dowrite ? writenbytes(fd, buf, n) : readnbytes(fd, buf, n);
}

static int
prefixkvio(int fd, uchar *kbase, uchar *vbase, int nlayers, int nkvheads, int npos, int maxseq, vlong krow, vlong vrow, int dowrite)
{
	vlong kstride = (vlong)maxseq * krow, vstride = (vlong)maxseq * vrow;
	vlong kslice = (vlong)npos * krow, vslice = (vlong)npos * vrow;
	int l, h;

	if(kslice <= 0 && vslice <= 0)
		return 0;
	for(l = 0; l < nlayers; l++){
		for(h = 0; h < nkvheads; h++){
			vlong koff = ((vlong)l * nkvheads + h) * kstride;
			vlong voff = ((vlong)l * nkvheads + h) * vstride;
			if(ioif(fd, kbase + koff, kslice, dowrite) < 0
			|| ioif(fd, vbase + voff, vslice, dowrite) < 0)
				return -1;
		}
	}
	return 0;
}

static int
prefixidxio(int fd, u16int *blkbase, int nlayers, int npos, int maxseq, int idxcompress, int idxheaddim, int dowrite)
{
	vlong nblk, maxblks, stride, slice;
	int l;

	if(blkbase == nil || nlayers <= 0 || idxcompress <= 0 || idxheaddim <= 0)
		return 0;
	nblk = (vlong)(npos / idxcompress);
	if(nblk <= 0)
		return 0;
	maxblks = (vlong)(maxseq / idxcompress);
	stride = maxblks * idxheaddim * sizeof(u16int);
	slice = nblk * idxheaddim * sizeof(u16int);
	for(l = 0; l < nlayers; l++){
		if(ioif(fd, (uchar*)blkbase + (vlong)l * stride, slice, dowrite) < 0)
			return -1;
	}
	return 0;
}

static int
prefixkviopair(int fd, AISession *s, int npos, int mtppos, int dowrite)
{
	AI *ai = s->ai;

	if(prefixkvio(fd, (uchar*)s->kcache.data, (uchar*)s->vcache.data,
		pstore.nfull, (int)ai->nkvheads, npos, (int)ai->maxseq, ai->krowb, ai->vrowb, dowrite) < 0)
		return -1;
	if(ai->arch == AQWEN4 && ai->idxnheads > 0
	&& prefixidxio(fd, s->idxkblk, pstore.nfull, npos, (int)ai->maxseq,
		(int)ai->idxcompress, (int)ai->idxheaddim, dowrite) < 0)
		return -1;
	if(ai->mtp_nlayers > 0 && mtppos > 0){
		if(prefixkvio(fd, (uchar*)s->mtp_kcache.data, (uchar*)s->mtp_vcache.data,
			(int)ai->mtp_nlayers, (int)ai->nkvheads, mtppos, (int)ai->maxseq, ai->krowb, ai->vrowb, dowrite) < 0)
			return -1;
		if(ai->arch == AQWEN4 && ai->idxnheads > 0
		&& prefixidxio(fd, s->mtpidxkblk, (int)ai->mtp_nlayers, mtppos, (int)ai->maxseq,
			(int)ai->idxcompress, (int)ai->idxheaddim, dowrite) < 0)
			return -1;
	}
	return 0;
}

static int
prefixslotfill(PrefixCache *pc, AISession *s, u64int h1, u64int h2, char *sysprompt, ulong keylen, vlong kvbytes, vlong mtpkvbytes)
{
	prefixcacheclear(pc);
	pc->h1 = h1;
	pc->h2 = h2;
	pc->syslen = keylen;
	pc->sysprompt = sysprompt;
	if(prefixcachealloc(pc, kvbytes, mtpkvbytes, pstore.tmpl) < 0){
		prefixcacheclear(pc);
		return -1;
	}
	if(s->gpusessid > 0 && gpu.sessrestore != nil && gpu.sessrestore(s) < 0){
		/* An evicted session has NULL device buffers: the xfers below
		 * would read nothing and we would cache a slot of stale state.
		 * Pull the buffers back first; on failure drop the slot. */
		prefixcacheclear(pc);
		return -1;
	}
	if(s->ai->arch == ACHONK){
		if(prefixchonkcopy(s, pc->kv, (int)s->pos, 1) < 0){
			prefixcacheclear(pc);
			return -1;
		}
		pc->snap.pos = s->pos;
		pc->snap.rep_len = s->rep_len;
		pc->snap.rep_pos = s->rep_pos;
		memmove(pc->snap.rep_hist, s->rep_hist, sizeof(pc->snap.rep_hist));
		pc->valid = 1;
		return 0;
	}
	if(aisnapsave(s, &pc->snap) < 0){
		prefixcacheclear(pc);
		return -1;
	}
	if(s->gpusessid > 0){
		if(gpu.snapkvsave(s, pc->kv, pc->mtpkv, (int)s->pos, s->mtp_pos) < 0){
			prefixcacheclear(pc);
			return -1;
		}
	} else {
		prefixkvcopy(s, pc, 1);
	}
	pc->valid = 1;
	return 0;
}

/* maxseq is the target session's maxctx, not ai->maxseq: the GPU session
 * sizes its KV capseq from it, and a longer snapshot must miss rather
 * than bypass the per-session limit. */
static int
prefixcheckhdr(PrefixDiskHdr *hdr, AI *ai, int maxseq, u64int h1, u64int h2, ulong keylen)
{
	char *wantmagic = (ai->arch == ACHONK) ? "AISNAPCH" : "AISNAP05";

	return memcmp(hdr->magic, wantmagic, 8) == 0 && hdr->h1 == h1 && hdr->h2 == h2
		&& hdr->syslen == keylen && hdr->pos > 0 && hdr->pos <= maxseq
		&& hdr->mtppos <= maxseq
		&& hdr->nfull == (u32int)pstore.nfull && hdr->nkvheads == ai->nkvheads
		&& hdr->dhead == ai->dhead && hdr->mtpnlayers == ai->mtp_nlayers
		&& hdr->idxheaddim == ai->idxheaddim && hdr->idxcompress == ai->idxcompress
		&& hdr->krowb == (u32int)ai->krowb && hdr->vrowb == (u32int)ai->vrowb
		&& hdr->convsize == pstore.tmpl->convsize && hdr->statesize == pstore.tmpl->statesize
		&& hdr->pleconvsize == pstore.tmpl->pleconvsize
		&& hdr->idxkrawsize == pstore.tmpl->idxkrawsize
		&& hdr->mtpidxkrawsize == pstore.tmpl->mtpidxkrawsize
		&& hdr->mtphsize == pstore.tmpl->mtp_hsize;
}

static int
prefixreadpayload(int fd, AISession *s, PrefixDiskHdr *hdr, vlong kvbytes, vlong mtpkvbytes)
{
	if(s->ai->arch == ACHONK){
		uchar *kvbuf = malloc((ulong)kvbytes);
		int rc;
		if(kvbuf == nil)
			return -1;
		rc = readnbytes(fd, kvbuf, kvbytes);
		if(rc == 0)
			rc = prefixchonkcopy(s, kvbuf, (int)hdr->pos, 0);
		free(kvbuf);
		return rc;
	}
	if(s->gpusessid > 0){
		uchar *kvbuf, *mtpkvbuf;
		int ok;

		/* restore before touching disk or s->mtp_h: a failed restore
		 * must not waste the snapshot reads or half-mutate the session */
		if(gpu.sessrestore != nil && gpu.sessrestore(s) < 0)
			return -1;
		kvbuf = malloc((ulong)kvbytes);
		mtpkvbuf = (mtpkvbytes > 0 ? malloc((ulong)mtpkvbytes) : nil);
		ok = (kvbuf != nil && (mtpkvbytes == 0 || mtpkvbuf != nil)
			&& ioif(fd, kvbuf, kvbytes, 0) == 0
			&& ioif(fd, mtpkvbuf, mtpkvbytes, 0) == 0
			&& ioif(fd, pstore.tmpl->gdnconv, hdr->convsize, 0) == 0
			&& ioif(fd, pstore.tmpl->gdnstate, hdr->statesize, 0) == 0
			&& ioif(fd, pstore.tmpl->pleconv, hdr->pleconvsize, 0) == 0
			&& ioif(fd, pstore.tmpl->idxkraw, hdr->idxkrawsize, 0) == 0
			&& ioif(fd, pstore.tmpl->mtpidxkraw, hdr->mtpidxkrawsize, 0) == 0);
		/* GPU restore before the s->mtp_h read - patch 27's all-or-nothing
		 * shape on the disk path: gpu.snaprestore writes only the GPU-side
		 * buffers, never s->mtp_h, so a failed restore leaves mtp_h
		 * untouched instead of snapshot-GPU with stale host pos. Accepted
		 * residual: an I/O fault on this mtp_h read itself, after the GPU
		 * restore succeeded, still desyncs; a scratch-buffer read would
		 * close it but is over-engineering for a fault-conditional LOW. */
		if(ok){
			if(gpu.snapkvrestore(s, kvbuf, mtpkvbuf, (int)hdr->pos, (int)hdr->mtppos) < 0
			|| gpu.snaprestore(s, pstore.tmpl) < 0)
				ok = 0;
		}
		if(ok)
			ok = (ioif(fd, s->mtp_h, hdr->mtphsize, 0) == 0);
		free(kvbuf);
		free(mtpkvbuf);
		return ok ? 0 : -1;
	}
	if(prefixkviopair(fd, s, (int)hdr->pos, (int)hdr->mtppos, 0) < 0
	|| ioif(fd, s->state.gdn_conv.data, hdr->convsize, 0) < 0
	|| ioif(fd, s->state.gdn_state.data, hdr->statesize, 0) < 0
	|| ioif(fd, s->pleconv, hdr->pleconvsize, 0) < 0
	|| ioif(fd, s->idxkraw, hdr->idxkrawsize, 0) < 0
	|| ioif(fd, s->mtpidxkraw, hdr->mtpidxkrawsize, 0) < 0
	|| ioif(fd, s->mtp_h, hdr->mtphsize, 0) < 0)
		return -1;
	return 0;
}

static int
prefixreaddisk(PrefixCache *pc, AISession *s, u64int h1, u64int h2, char *key, ulong keylen)
{
	PrefixDiskHdr hdr;
	vlong kvbytes, mtpkvbytes;
	char *path, *disksys = nil;
	int fd;

	if(key == nil && keylen != 0)
		return 0;
	path = prefixcachepath(h1, h2, 0);
	if(path == nil)
		return 0;
	fd = open(path, OREAD);
	if(fd < 0){
		fprint(2, "aifs: prefix load %016llux%016llux miss: no disk snapshot (%r)\n", h1, h2);
		free(path);
		return 0;
	}
	free(path);

	if(readnbytes(fd, &hdr, sizeof(hdr)) < 0){
		fprint(2, "aifs: prefix load %016llux%016llux miss: header read failed (%r)\n", h1, h2);
		close(fd);
		return 0;
	}
	if(!prefixcheckhdr(&hdr, s->ai, s->maxseq, h1, h2, keylen)){
		fprint(2, "aifs: prefix load %016llux%016llux miss: header mismatch (magic %.8s pos %ud mtppos %ud syslen %llux)\n",
			h1, h2, hdr.magic, hdr.pos, hdr.mtppos, hdr.syslen);
		close(fd);
		return 0;
	}
	if(keylen > 0){
		disksys = malloc(keylen + 1);
		if(disksys == nil || readnbytes(fd, disksys, keylen) < 0){
			fprint(2, "aifs: prefix load %016llux%016llux miss: sysprompt read failed (%r)\n", h1, h2);
			free(disksys);
			close(fd);
			return 0;
		}
		if(memcmp(disksys, key, keylen) != 0){
			free(disksys);
			close(fd);
			fprint(2, "aifs: prefix load %016llux%016llux miss: sysprompt mismatch\n", h1, h2);
			return 0;
		}
		disksys[keylen] = '\0';
	}
	/* Stream directly into session buffers to avoid Plan 9's 2 GiB malloc cap. */
	prefixkvdims(s->ai, hdr.pos, hdr.mtppos, &kvbytes, &mtpkvbytes);
	if(prefixreadpayload(fd, s, &hdr, kvbytes, mtpkvbytes) < 0){
		fprint(2, "aifs: prefix load %016llux%016llux miss: payload read failed (%r)\n", h1, h2);
		free(disksys);
		close(fd);
		return 0;
	}
	close(fd);

	s->pos = hdr.pos;
	s->mtp_pos = (int)hdr.mtppos;
	s->mtp_h_valid = (int)hdr.mtphvalid;
	s->rep_len = (int)hdr.replen;
	s->rep_pos = (int)hdr.reppos;
	memmove(s->rep_hist, hdr.rephist, sizeof(s->rep_hist));
	memmove(s->pletokhist, hdr.pletokhist, sizeof(s->pletokhist));
	s->mtp_qhead = 0;
	s->mtp_qtail = 0;
	s->mtp_has_pending = 0;
	s->mtpbypass = 0;

	if(pc != nil)
		prefixslotfill(pc, s, h1, h2, disksys, keylen, kvbytes, mtpkvbytes);
	else
		free(disksys);
	fprint(2, "aifs: prefix load %016llux%016llux hit: %ud tokens from disk\n", h1, h2, s->pos);
	return 1;
}

static PrefixCache*
prefixpickslot(void)
{
	PrefixCache *best;
	int i;

	best = &pstore.slots[0];
	for(i = 0; i < NPCACHE; i++){
		if(!pstore.slots[i].valid)
			return &pstore.slots[i];
		if(pstore.slots[i].lastused < best->lastused)
			best = &pstore.slots[i];
	}
	return best;
}

static PrefixCache*
prefixfindslot(u64int h1, u64int h2, char *key, ulong keylen)
{
	PrefixCache *pc;
	int i;

	for(i = 0; i < NPCACHE; i++){
		pc = &pstore.slots[i];
		if(pc->valid && pc->h1 == h1 && pc->h2 == h2 && pc->syslen == keylen
		&& memcmp(pc->sysprompt, key, keylen) == 0)
			return pc;
	}
	return nil;
}

static int
prefixloadhashbody(AISession *s, u64int h1, u64int h2, char *key, ulong keylen)
{
	PrefixCache *pc;
	int hit;

	if(key != nil){
		pc = prefixfindslot(h1, h2, key, keylen);
		/* Validate against the target session's maxctx: slots are shared
		 * process-wide, and a snapshot from a larger-maxctx session would
		 * overflow this session's KV capacity. */
		if(pc != nil && pc->snap.pos <= s->maxseq && pc->snap.mtp_pos <= s->maxseq){
			/* Check before mutating: aisnaprestore rewrites the session,
			 * so a failed pull-back must leave it untouched and report a
			 * miss instead. */
			if(s->gpusessid > 0 && gpu.sessrestore != nil && gpu.sessrestore(s) < 0){
				fprint(2, "aifs: prefix load %016llux%016llux hit: gpu restore failed (%r)\n", h1, h2);
				return 0;
			}
			pc->lastused = ++pstore.gen;
			if(s->ai->arch == ACHONK){
				if(prefixchonkcopy(s, pc->kv, (int)pc->snap.pos, 0) < 0){
					fprint(2, "aifs: prefix load %016llux%016llux hit: chonk restore failed\n", h1, h2);
					return 0;
				}
				s->pos = pc->snap.pos;
				s->rep_len = pc->snap.rep_len;
				s->rep_pos = pc->snap.rep_pos;
				memmove(s->rep_hist, pc->snap.rep_hist, sizeof(s->rep_hist));
			} else if(s->gpusessid > 0){
				if(gpu.snapkvrestore(s, pc->kv, pc->mtpkv, (int)pc->snap.pos, pc->snap.mtp_pos) < 0
				|| aisnaprestore(s, &pc->snap) < 0){
					fprint(2, "aifs: prefix load %016llux%016llux hit: gpu kv restore failed\n", h1, h2);
					return 0;
				}
			} else {
				aisnaprestore(s, &pc->snap);
				prefixkvcopy(s, pc, 0);
			}
			fprint(2, "aifs: prefix load %016llux%016llux hit: %ud tokens from memory\n", h1, h2, pc->snap.pos);
			return 1;
		}
		pc = prefixpickslot();
		hit = prefixreaddisk(pc, s, h1, h2, key, keylen);
		if(hit > 0 && pc->valid)
			pc->lastused = ++pstore.gen;
		return hit;
	}

	return prefixreaddisk(nil, s, h1, h2, nil, 0);
}

int
prefixloadhash(AISession *s, u64int h1, u64int h2, char *key, ulong keylen)
{
	int hit;

	/* tmpl scratch buffers and the slot table are process-wide: ctl prefix
	 * loads arrive under srvstate.lk, turnprefill loads arrive without it,
	 * and both mutate the same state */
	qlock(&pstore.lk);
	hit = prefixloadhashbody(s, h1, h2, key, keylen);
	qunlock(&pstore.lk);
	return hit;
}

int
prefixload(AISession *s, char *sysprompt)
{
	u64int h1, h2;
	ulong syslen;

	syslen = strlen(sysprompt);
	prefixhash(s->ai, pstore.modelpath, sysprompt, syslen, &h1, &h2);
	if(s->ai->arch == ACHONK && s->config.effort > 0){
		uchar eb = (uchar)s->config.effort;
		prefixhashbytes(&h1, &h2, &eb, 1);
	}
	return prefixloadhash(s, h1, h2, sysprompt, syslen);
}

static char*
prefixwritedisk(AISession *s, u64int h1, u64int h2, char *key, ulong keylen, AISessionSnapshot *snap, uchar *kvpacked, uchar *mtpkvpacked)
{
	PrefixDiskHdr hdr;
	AI *ai = s->ai;
	vlong kvbytes, mtpkvbytes;
	char *path;
	int fd;

	if(s->pos < MINDISKCACHETOK){
		fprint(2, "aifs: prefix save skipped: pos %ud below %d tokens\n", s->pos, MINDISKCACHETOK);
		return nil;
	}
	path = prefixcachepath(h1, h2, 1);
	if(path == nil)
		return nil;
	fd = create(path, OWRITE, 0644);
	if(fd < 0){
		fprint(2, "aifs: prefix cache create %s failed: %r\n", path);
		free(path);
		return nil;
	}

	prefixkvdims(ai, s->pos, (u32int)s->mtp_pos, &kvbytes, &mtpkvbytes);

	memset(&hdr, 0, sizeof(hdr));
	memmove(hdr.magic, "AISNAP00", 8);
	hdr.h1 = h1;
	hdr.h2 = h2;
	hdr.syslen = keylen;
	hdr.pos = s->pos;
	hdr.mtppos = (u32int)s->mtp_pos;
	hdr.mtphvalid = (u32int)s->mtp_h_valid;
	hdr.replen = (u32int)s->rep_len;
	hdr.reppos = (u32int)s->rep_pos;
	hdr.nfull = (u32int)pstore.nfull;
	hdr.nkvheads = ai->nkvheads;
	hdr.dhead = ai->dhead;
	hdr.mtpnlayers = ai->mtp_nlayers;
	hdr.idxheaddim = ai->idxheaddim;
	hdr.idxcompress = ai->idxcompress;
	hdr.krowb = (u32int)ai->krowb;
	hdr.vrowb = (u32int)ai->vrowb;
	hdr.convsize = pstore.tmpl->convsize;
	hdr.statesize = pstore.tmpl->statesize;
	hdr.pleconvsize = pstore.tmpl->pleconvsize;
	hdr.idxkrawsize = pstore.tmpl->idxkrawsize;
	hdr.mtpidxkrawsize = pstore.tmpl->mtpidxkrawsize;
	hdr.mtphsize = pstore.tmpl->mtp_hsize;
	memmove(hdr.rephist, s->rep_hist, sizeof(hdr.rephist));
	memmove(hdr.pletokhist, s->pletokhist, sizeof(hdr.pletokhist));

	if(writenbytes(fd, &hdr, sizeof(hdr)) < 0
	|| ioif(fd, key, keylen, 1) < 0
	|| (ai->arch == ACHONK ? (
		ioif(fd, kvpacked, kvbytes, 1) < 0
	) : s->gpusessid > 0 ? (
		ioif(fd, kvpacked, kvbytes, 1) < 0
		|| ioif(fd, mtpkvpacked, mtpkvbytes, 1) < 0
		|| ioif(fd, snap->gdnconv, hdr.convsize, 1) < 0
		|| ioif(fd, snap->gdnstate, hdr.statesize, 1) < 0
		|| ioif(fd, snap->pleconv, hdr.pleconvsize, 1) < 0
		|| ioif(fd, snap->idxkraw, hdr.idxkrawsize, 1) < 0
		|| ioif(fd, snap->mtpidxkraw, hdr.mtpidxkrawsize, 1) < 0
	) : (
		prefixkviopair(fd, s, (int)s->pos, s->mtp_pos, 1) < 0
		|| ioif(fd, s->state.gdn_conv.data, hdr.convsize, 1) < 0
		|| ioif(fd, s->state.gdn_state.data, hdr.statesize, 1) < 0
		|| ioif(fd, s->pleconv, hdr.pleconvsize, 1) < 0
		|| ioif(fd, s->idxkraw, hdr.idxkrawsize, 1) < 0
		|| ioif(fd, s->mtpidxkraw, hdr.mtpidxkrawsize, 1) < 0
	))
	|| (ai->arch != ACHONK && ioif(fd, s->mtp_h, hdr.mtphsize, 1) < 0)
	|| seek(fd, 0, 0) < 0
	|| write(fd, (ai->arch == ACHONK) ? "AISNAPCH" : "AISNAP05", 8) != 8){
		fprint(2, "aifs: prefix cache write %s failed: %r\n", path);
		close(fd);
		remove(path);
		free(path);
		return nil;
	}
	close(fd);
	fprint(2, "aifs: saved prefix cache (%ud tokens) -> %s\n", s->pos, path);
	return path;
}

static char*
prefixsavehashbody(AISession *s, u64int h1, u64int h2, char *key, ulong keylen)
{
	PrefixCache *pc;
	AI *ai = s->ai;
	vlong kvbytes, mtpkvbytes;
	char *path, *sysdup = nil;

	if(s->pos == 0)
		return nil;
	if(key == nil && keylen != 0)
		return nil;

	prefixkvdims(ai, s->pos, (u32int)s->mtp_pos, &kvbytes, &mtpkvbytes);
	if(key == nil){
		if(ai->arch == ACHONK){
			uchar *kvbuf = malloc((ulong)kvbytes);
			if(kvbuf == nil)
				return nil;
			if(prefixchonkcopy(s, kvbuf, (int)s->pos, 1) < 0){
				fprint(2, "aifs: prefix save %016llux%016llux: chonk save failed\n", h1, h2);
				free(kvbuf);
				return nil;
			}
			path = prefixwritedisk(s, h1, h2, nil, 0, nil, kvbuf, nil);
			free(kvbuf);
			return path;
		}
		if(s->gpusessid > 0){
			uchar *kvbuf, *mtpkvbuf;
			kvbuf = malloc((ulong)kvbytes);
			mtpkvbuf = (mtpkvbytes > 0 ? malloc((ulong)mtpkvbytes) : nil);
			if(kvbuf == nil || (mtpkvbytes > 0 && mtpkvbuf == nil)){
				free(kvbuf);
				free(mtpkvbuf);
				return nil;
			}
			/* Save path reads directly from hostbuf[] if evicted; no VRAM restore needed. */
			if(aisnapsave(s, pstore.tmpl) < 0
			|| gpu.snapkvsave(s, kvbuf, mtpkvbuf, (int)s->pos, s->mtp_pos) < 0){
				fprint(2, "aifs: prefix save %016llux%016llux: gpu readback failed\n", h1, h2);
				free(kvbuf);
				free(mtpkvbuf);
				return nil;
			}
			path = prefixwritedisk(s, h1, h2, nil, 0, pstore.tmpl, kvbuf, mtpkvbuf);
			free(kvbuf);
			free(mtpkvbuf);
			return path;
		}
		return prefixwritedisk(s, h1, h2, nil, 0, nil, nil, nil);
	}

	pc = prefixfindslot(h1, h2, key, keylen);
	if(pc == nil)
		pc = prefixpickslot();
	if(keylen > 0){
		sysdup = malloc(keylen + 1);
		if(sysdup == nil)
			return nil;
		memmove(sysdup, key, keylen);
		sysdup[keylen] = '\0';
	}
	if(prefixslotfill(pc, s, h1, h2, sysdup, keylen, kvbytes, mtpkvbytes) < 0){
		fprint(2, "aifs: in-memory prefix cache alloc failed (%lld bytes)\n", kvbytes + mtpkvbytes);
		if(s->gpusessid > 0)
			return nil;
		return prefixwritedisk(s, h1, h2, key, keylen, nil, nil, nil);
	}
	pc->lastused = ++pstore.gen;
	return prefixwritedisk(s, h1, h2, key, keylen, &pc->snap, pc->kv, pc->mtpkv);
}

char*
prefixsavehash(AISession *s, u64int h1, u64int h2, char *key, ulong keylen)
{
	char *path;

	qlock(&pstore.lk);
	path = prefixsavehashbody(s, h1, h2, key, keylen);
	qunlock(&pstore.lk);
	return path;
}

void
prefixsave(AISession *s, char *sysprompt)
{
	u64int h1, h2;
	ulong syslen;

	syslen = strlen(sysprompt);
	prefixhash(s->ai, pstore.modelpath, sysprompt, syslen, &h1, &h2);
	if(s->ai->arch == ACHONK && s->config.effort > 0){
		uchar eb = (uchar)s->config.effort;
		prefixhashbytes(&h1, &h2, &eb, 1);
	}
	free(prefixsavehash(s, h1, h2, sysprompt, syslen));
}
