#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

enum {
	NPCACHE = 4,
	MINDISKCACHETOK = 512,
	MAXDISKCACHETOK = 98304,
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
	u16int *kv;
	vlong kvbytes;
	u16int *mtpkv;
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
	vlong convsize;
	vlong statesize;
	vlong mtphsize;
	u32int rephist[REPPEN_WIN];
};

static struct {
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
	u32int dims[7];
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
	*kvbytes = (vlong)2 * pstore.nfull * ai->nkvheads * pos * ai->dhead * sizeof(u16int);
	*mtpkvbytes = (vlong)2 * ai->mtp_nlayers * ai->nkvheads * mtppos * ai->dhead * sizeof(u16int);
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
prefixcachealloc(PrefixCache *pc, vlong kvbytes, vlong mtpkvbytes, AISessionSnapshot *tmpl)
{
	pc->kvbytes = kvbytes;
	if(kvbytes > 0){
		pc->kv = malloc((ulong)kvbytes);
		if(pc->kv == nil)
			return -1;
	}
	pc->mtpkvbytes = mtpkvbytes;
	if(mtpkvbytes > 0){
		pc->mtpkv = malloc((ulong)mtpkvbytes);
		if(pc->mtpkv == nil)
			return -1;
	}
	pc->snap.convsize = tmpl->convsize;
	if(tmpl->convsize > 0){
		pc->snap.gdnconv = malloc((ulong)tmpl->convsize);
		if(pc->snap.gdnconv == nil)
			return -1;
	}
	pc->snap.statesize = tmpl->statesize;
	if(tmpl->statesize > 0){
		pc->snap.gdnstate = malloc((ulong)tmpl->statesize);
		if(pc->snap.gdnstate == nil)
			return -1;
	}
	pc->snap.mtp_hsize = tmpl->mtp_hsize;
	if(tmpl->mtp_hsize > 0){
		pc->snap.mtp_h = malloc((ulong)tmpl->mtp_hsize);
		if(pc->snap.mtp_h == nil)
			return -1;
	}
	return 0;
}

static void
prefixkvplane(u16int **pp, u16int *kbase, u16int *vbase, int nlayers, int nkvheads, int npos, vlong rowstride, int dhead, int tocache)
{
	u16int *p = *pp;
	vlong slicebytes = (vlong)npos * dhead * sizeof(u16int);
	vlong step = (vlong)npos * dhead;
	int l, h;

	for(l = 0; l < nlayers; l++){
		for(h = 0; h < nkvheads; h++){
			vlong off = ((vlong)l * nkvheads + h) * rowstride;
			if(tocache){
				memmove(p, kbase + off, (ulong)slicebytes);
				p += step;
				memmove(p, vbase + off, (ulong)slicebytes);
				p += step;
			} else {
				memmove(kbase + off, p, (ulong)slicebytes);
				p += step;
				memmove(vbase + off, p, (ulong)slicebytes);
				p += step;
			}
		}
	}
	*pp = p;
}

static void
prefixkvcopy(AISession *s, PrefixCache *pc, int tocache)
{
	AI *ai = s->ai;
	vlong rowstride = (vlong)ai->maxseq * ai->dhead;
	u16int *p;

	p = pc->kv;
	prefixkvplane(&p, (u16int*)s->kcache.data, (u16int*)s->vcache.data,
		pstore.nfull, (int)ai->nkvheads, pc->snap.pos, rowstride, (int)ai->dhead, tocache);

	if(ai->mtp_nlayers > 0 && pc->snap.mtp_pos > 0 && pc->mtpkv != nil){
		p = pc->mtpkv;
		prefixkvplane(&p, (u16int*)s->mtp_kcache.data, (u16int*)s->mtp_vcache.data,
			(int)ai->mtp_nlayers, (int)ai->nkvheads, pc->snap.mtp_pos, rowstride, (int)ai->dhead, tocache);
	}
}

static int
prefixkvio(int fd, u16int *kbase, u16int *vbase, int nlayers, int nkvheads, int npos, vlong rowstride, int dhead, int dowrite)
{
	vlong slicebytes = (vlong)npos * dhead * sizeof(u16int);
	int l, h;

	if(slicebytes <= 0)
		return 0;
	for(l = 0; l < nlayers; l++){
		for(h = 0; h < nkvheads; h++){
			vlong off = ((vlong)l * nkvheads + h) * rowstride;
			if(dowrite){
				if(writenbytes(fd, kbase + off, slicebytes) < 0
				|| writenbytes(fd, vbase + off, slicebytes) < 0)
					return -1;
			} else {
				if(readnbytes(fd, kbase + off, slicebytes) < 0
				|| readnbytes(fd, vbase + off, slicebytes) < 0)
					return -1;
			}
		}
	}
	return 0;
}

static int
prefixcheckhdr(PrefixDiskHdr *hdr, AI *ai, u64int h1, u64int h2, ulong keylen)
{
	return memcmp(hdr->magic, "AISNAP01", 8) == 0 && hdr->h1 == h1 && hdr->h2 == h2
		&& hdr->syslen == keylen && hdr->pos > 0 && hdr->pos <= ai->maxseq
		&& hdr->mtppos <= ai->maxseq
		&& hdr->nfull == (u32int)pstore.nfull && hdr->nkvheads == ai->nkvheads
		&& hdr->dhead == ai->dhead && hdr->mtpnlayers == ai->mtp_nlayers
		&& hdr->convsize == pstore.tmpl->convsize && hdr->statesize == pstore.tmpl->statesize
		&& hdr->mtphsize == pstore.tmpl->mtp_hsize;
}

static int
prefixreadpayload(int fd, AISession *s, PrefixDiskHdr *hdr, vlong kvbytes, vlong mtpkvbytes)
{
	AI *ai = s->ai;
	vlong rowstride = (vlong)ai->maxseq * ai->dhead;

	if(s->gpusessid > 0){
		u16int *kvbuf = malloc((ulong)kvbytes);
		u16int *mtpkvbuf = (mtpkvbytes > 0 ? malloc((ulong)mtpkvbytes) : nil);
		int ok = (kvbuf != nil && (mtpkvbytes == 0 || mtpkvbuf != nil)
			&& readnbytes(fd, kvbuf, kvbytes) == 0
			&& (mtpkvbytes == 0 || readnbytes(fd, mtpkvbuf, mtpkvbytes) == 0)
			&& (hdr->convsize == 0 || readnbytes(fd, pstore.tmpl->gdnconv, hdr->convsize) == 0)
			&& (hdr->statesize == 0 || readnbytes(fd, pstore.tmpl->gdnstate, hdr->statesize) == 0)
			&& (hdr->mtphsize == 0 || readnbytes(fd, s->mtp_h, hdr->mtphsize) == 0));
		if(ok){
			gpu.snapkvrestore(s, kvbuf, mtpkvbuf, (int)hdr->pos, (int)hdr->mtppos);
			gpu.snaprestore(s, pstore.tmpl);
		}
		free(kvbuf);
		free(mtpkvbuf);
		return ok ? 0 : -1;
	}
	if(prefixkvio(fd, (u16int*)s->kcache.data, (u16int*)s->vcache.data,
		pstore.nfull, (int)ai->nkvheads, (int)hdr->pos, rowstride, (int)ai->dhead, 0) < 0)
		return -1;
	if(ai->mtp_nlayers > 0 && hdr->mtppos > 0 && prefixkvio(fd,
		(u16int*)s->mtp_kcache.data, (u16int*)s->mtp_vcache.data,
		(int)ai->mtp_nlayers, (int)ai->nkvheads, (int)hdr->mtppos, rowstride, (int)ai->dhead, 0) < 0)
		return -1;
	if((hdr->convsize > 0 && readnbytes(fd, s->state.gdn_conv.data, hdr->convsize) < 0)
	|| (hdr->statesize > 0 && readnbytes(fd, s->state.gdn_state.data, hdr->statesize) < 0)
	|| (hdr->mtphsize > 0 && readnbytes(fd, s->mtp_h, hdr->mtphsize) < 0))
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
	free(path);
	if(fd < 0)
		return 0;

	if(readnbytes(fd, &hdr, sizeof(hdr)) < 0 || !prefixcheckhdr(&hdr, s->ai, h1, h2, keylen)){
		close(fd);
		return 0;
	}
	if(keylen > 0){
		disksys = malloc(keylen + 1);
		if(disksys == nil || readnbytes(fd, disksys, keylen) < 0 || memcmp(disksys, key, keylen) != 0){
			free(disksys);
			close(fd);
			return 0;
		}
		disksys[keylen] = '\0';
	}
	/* Stream directly into session buffers to avoid Plan 9's 2 GiB malloc cap. */
	prefixkvdims(s->ai, hdr.pos, hdr.mtppos, &kvbytes, &mtpkvbytes);
	if(prefixreadpayload(fd, s, &hdr, kvbytes, mtpkvbytes) < 0){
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
	s->mtp_qhead = 0;
	s->mtp_qtail = 0;
	s->mtp_has_pending = 0;
	s->mtpbypass = 0;

	if(pc != nil){
		prefixcacheclear(pc);
		pc->h1 = h1;
		pc->h2 = h2;
		pc->syslen = keylen;
		pc->sysprompt = disksys;
		if(prefixcachealloc(pc, kvbytes, mtpkvbytes, pstore.tmpl) == 0){
			aisnapsave(s, &pc->snap);
			if(s->gpusessid > 0)
				gpu.snapkvsave(s, pc->kv, pc->mtpkv, (int)s->pos, s->mtp_pos);
			else
				prefixkvcopy(s, pc, 1);
			pc->valid = 1;
		} else {
			prefixcacheclear(pc);
		}
	} else {
		free(disksys);
	}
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

int
prefixloadhash(AISession *s, u64int h1, u64int h2, char *key, ulong keylen)
{
	PrefixCache *pc;
	AI *ai = s->ai;
	int hit;

	if(key != nil){
		pc = prefixfindslot(h1, h2, key, keylen);
		if(pc != nil && pc->snap.pos <= ai->maxseq){
			pc->lastused = ++pstore.gen;
			aisnaprestore(s, &pc->snap);
			if(s->gpusessid > 0)
				gpu.snapkvrestore(s, pc->kv, pc->mtpkv, (int)s->pos, s->mtp_pos);
			else
				prefixkvcopy(s, pc, 0);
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
prefixload(AISession *s, char *sysprompt)
{
	u64int h1, h2;
	ulong syslen;

	syslen = strlen(sysprompt);
	prefixhash(s->ai, pstore.modelpath, sysprompt, syslen, &h1, &h2);
	return prefixloadhash(s, h1, h2, sysprompt, syslen);
}

static char*
prefixwritedisk(AISession *s, u64int h1, u64int h2, char *key, ulong keylen, AISessionSnapshot *snap, u16int *kvpacked, u16int *mtpkvpacked)
{
	PrefixDiskHdr hdr;
	AI *ai = s->ai;
	vlong rowstride, kvbytes, mtpkvbytes;
	char *path;
	int fd;

	if(s->pos < MINDISKCACHETOK || s->pos > MAXDISKCACHETOK)
		return nil;
	path = prefixcachepath(h1, h2, 1);
	if(path == nil)
		return nil;
	fd = create(path, OWRITE, 0644);
	if(fd < 0){
		fprint(2, "aifs: prefix cache create %s failed: %r\n", path);
		free(path);
		return nil;
	}

	rowstride = (vlong)ai->maxseq * ai->dhead;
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
	hdr.convsize = pstore.tmpl->convsize;
	hdr.statesize = pstore.tmpl->statesize;
	hdr.mtphsize = pstore.tmpl->mtp_hsize;
	memmove(hdr.rephist, s->rep_hist, sizeof(hdr.rephist));

	if(writenbytes(fd, &hdr, sizeof(hdr)) < 0
	|| (keylen > 0 && writenbytes(fd, key, keylen) < 0)
	|| (s->gpusessid > 0 ? (
		writenbytes(fd, kvpacked, kvbytes) < 0
		|| (mtpkvbytes > 0 && writenbytes(fd, mtpkvpacked, mtpkvbytes) < 0)
		|| (hdr.convsize > 0 && writenbytes(fd, snap->gdnconv, hdr.convsize) < 0)
		|| (hdr.statesize > 0 && writenbytes(fd, snap->gdnstate, hdr.statesize) < 0)
	) : (
		prefixkvio(fd, (u16int*)s->kcache.data, (u16int*)s->vcache.data,
			pstore.nfull, (int)ai->nkvheads, (int)s->pos, rowstride, (int)ai->dhead, 1) < 0
		|| (ai->mtp_nlayers > 0 && s->mtp_pos > 0 && prefixkvio(fd,
			(u16int*)s->mtp_kcache.data, (u16int*)s->mtp_vcache.data,
			(int)ai->mtp_nlayers, (int)ai->nkvheads, s->mtp_pos, rowstride, (int)ai->dhead, 1) < 0)
		|| (hdr.convsize > 0 && writenbytes(fd, s->state.gdn_conv.data, hdr.convsize) < 0)
		|| (hdr.statesize > 0 && writenbytes(fd, s->state.gdn_state.data, hdr.statesize) < 0)
	))
	|| (hdr.mtphsize > 0 && writenbytes(fd, s->mtp_h, hdr.mtphsize) < 0)
	|| seek(fd, 0, 0) < 0
	|| write(fd, "AISNAP01", 8) != 8){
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

char*
prefixsavehash(AISession *s, u64int h1, u64int h2, char *key, ulong keylen)
{
	PrefixCache *pc;
	AI *ai = s->ai;
	vlong kvbytes, mtpkvbytes;
	char *path;

	if(s->pos == 0)
		return nil;
	if(key == nil && keylen != 0)
		return nil;

	prefixkvdims(ai, s->pos, (u32int)s->mtp_pos, &kvbytes, &mtpkvbytes);
	if(key == nil){
		if(s->gpusessid > 0){
			u16int *kvbuf, *mtpkvbuf;
			kvbuf = malloc((ulong)kvbytes);
			mtpkvbuf = (mtpkvbytes > 0 ? malloc((ulong)mtpkvbytes) : nil);
			if(kvbuf == nil || (mtpkvbytes > 0 && mtpkvbuf == nil)){
				free(kvbuf);
				free(mtpkvbuf);
				return nil;
			}
			aisnapsave(s, pstore.tmpl);
			gpu.snapkvsave(s, kvbuf, mtpkvbuf, (int)s->pos, s->mtp_pos);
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
	prefixcacheclear(pc);
	pc->h1 = h1;
	pc->h2 = h2;
	pc->syslen = keylen;
	if(keylen > 0){
		pc->sysprompt = malloc(keylen + 1);
		if(pc->sysprompt == nil)
			return nil;
		memmove(pc->sysprompt, key, keylen + 1);
	}
	if(prefixcachealloc(pc, kvbytes, mtpkvbytes, pstore.tmpl) < 0){
		fprint(2, "aifs: in-memory prefix cache alloc failed (%lld bytes)\n", kvbytes + mtpkvbytes);
		prefixcacheclear(pc);
		if(s->gpusessid > 0)
			return nil;
		return prefixwritedisk(s, h1, h2, key, keylen, nil, nil, nil);
	}
	aisnapsave(s, &pc->snap);
	if(s->gpusessid > 0)
		gpu.snapkvsave(s, pc->kv, pc->mtpkv, (int)s->pos, s->mtp_pos);
	else
		prefixkvcopy(s, pc, 1);
	pc->valid = 1;
	pc->lastused = ++pstore.gen;
	return prefixwritedisk(s, h1, h2, key, keylen, &pc->snap, pc->kv, pc->mtpkv);
}

void
prefixsave(AISession *s, char *sysprompt)
{
	u64int h1, h2;
	ulong syslen;

	syslen = strlen(sysprompt);
	prefixhash(s->ai, pstore.modelpath, sysprompt, syslen, &h1, &h2);
	free(prefixsavehash(s, h1, h2, sysprompt, syslen));
}
