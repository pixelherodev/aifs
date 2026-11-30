#include <u.h>
#include <libc.h>
#include <fcall.h>
#include <thread.h>
#include <9p.h>
#include "dat.h"
#include "fns.h"

enum {
	Qrootctl = 1,
	Qrootmetrics,
	Qclone,
	Qctl,
	Qprompt,
	Qsysprompt,
	Qresp,
	Qmetrics,
};

enum {
	FidPrompt = 1,
	FidClone,
};

enum {
	MAXPROMPT = 4 * 1024 * 1024,
	METRICSCAP = 16384,
	METRICSLOG = 256,
};

typedef struct PromptFid PromptFid;
typedef struct CloneFid CloneFid;
typedef struct WaitReq WaitReq;
typedef struct SrvResp SrvResp;
typedef struct Session Session;
typedef struct FileTag FileTag;
typedef struct ServerState ServerState;

struct SrvResp {
	QLock lk;
	Rendez rz;
	WaitReq *head;
	WaitReq *tail;
	int closing;
};

struct PromptFid {
	int type;
	char *buf;
	long len;
	long cap;
};

struct CloneFid {
	int type;
	Session *sess;
	int orclose;
	char idbuf[32];
};

struct WaitReq {
	Req *r;
	WaitReq *next;
};

struct FileTag {
	int kind;
	Session *sess;
};

struct Session {
	int id;
	int ref;
	int closing;

	AISession session;
	int first;
	int turn;
	u64int turnh1;
	u64int turnh2;
	int pending;
	int generating;
	int stop;
	int done;

	char *promptbuf;
	char *respbuf;
	long resplen;
	long respcap;
	char *metricsbuf;
	char *lastturnsnap;

	WaitReq *waithead;
	WaitReq *waittail;

	File *fdir;
	File *fctl;
	File *fprompt;
	File *fsysprompt;
	File *fresp;
	File *fmetrics;

	Session *next;
	Session *wnext;
};

typedef struct PrefixCache PrefixCache;
typedef struct PrefixDiskHdr PrefixDiskHdr;

enum {
	NPCACHE = 4,
	MINDISKCACHETOK = 512,
	MAXDISKCACHETOK = 98304,
};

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

struct ServerState {
	QLock lk;
	Rendez workrendez;

	AI model;
	AIRunState scratch;
	Chunk *chunks;
	AISessionSnapshot snap;
	PrefixCache pcache[NPCACHE];
	uvlong pcachegen;
	u32int *gentokens;
	u32int *nonthinktokens;

	int nextid;
	int nsessions;
	Session *sessions;
	Session *workhead;
	Session *worktail;

	char *metricslog[METRICSLOG];
	int metricshead;
	int metricscount;
};

static AISessionConfig config;
static int maxctx;
static int mtpk = -1;
static int usegpu = 0;
static char *srvname = "ai";
static char *mtpt = "/mnt/ai";
static char *listenaddr;
static ServerState srvstate;

int mainstacksize = 1024 * 1024;

static void
usage(void)
{
	fprint(2, "usage: ai/aifs [-D] [-S srvname] [-M mtpt] [-a addr] [-° temp] [-p topp] [-k topk] [-r reppen] [-n maxsteps] [-c maxctx] [-t threads] [-d mtpk] [-s sysprompt] -m model\n");
	threadexitsall("usage");
}

static void
argparse(int argc, char **argv)
{
	memset(&config, 0, sizeof(config));
	config.° = 0.7f;
	config.topp = 0.8f;
	config.topk = 20;
	config.reppen = 1.0f;
	config.nthreads = 1;
	config.maxsteps = 256;

	ARGBEGIN {
	case 'D':
		chatty9p++;
		break;
	case 'S':
		srvname = EARGF(usage());
		if(srvname[0] == '\0')
			srvname = nil;
		break;
	case 'M':
		mtpt = EARGF(usage());
		if(mtpt[0] == '\0')
			mtpt = nil;
		break;
	case 'a':
		listenaddr = EARGF(usage());
		break;
	case '°':
		config.° = (float)atof(EARGF(usage()));
		break;
	case 'p':
		config.topp = (float)atof(EARGF(usage()));
		break;
	case 'k':
		config.topk = atoi(EARGF(usage()));
		break;
	case 'r':
		config.reppen = (float)atof(EARGF(usage()));
		break;
	case 'n':
		config.maxsteps = atoi(EARGF(usage()));
		break;
	case 'c':
		maxctx = atoi(EARGF(usage()));
		break;
	case 't':
		config.nthreads = atoi(EARGF(usage()));
		break;
	case 'd':
		mtpk = atoi(EARGF(usage()));
		if(mtpk < 0 || mtpk > MTP_MAX_DRAFT)
			usage();
		break;
	case 'G':
		usegpu = 1;
		break;
	case 'm':
		config.model = EARGF(usage());
		break;
	case 's':
		config.sysprompt = strdup(EARGF(usage()));
		break;
	default:
		usage();
	} ARGEND;

	if(argc != 0 || config.model == nil)
		usage();
}

static FileTag*
newtag(int kind, Session *sess)
{
	FileTag *ft;

	ft = emalloc9p(sizeof(FileTag));
	ft->kind = kind;
	ft->sess = sess;
	if(sess != nil){
		qlock(&srvstate.lk);
		sess->ref++;
		qunlock(&srvstate.lk);
	}
	return ft;
}

static void
freesession(Session *s)
{
	Session **pp;
	WaitReq *w, *wn;

	for(pp = &srvstate.sessions; *pp != nil; pp = &(*pp)->next){
		if(*pp == s){
			*pp = s->next;
			srvstate.nsessions--;
			break;
		}
	}
	w = s->waithead;
	while(w != nil){
		wn = w->next;
		free(w);
		w = wn;
	}
	free(s->session.config.sysprompt);
	aisessionfreeshared(&s->session);
	free(s->promptbuf);
	free(s->respbuf);
	free(s->metricsbuf);
	free(s->lastturnsnap);
	free(s);
}

static void
decrefsess(Session *s)
{
	if(s == nil)
		return;
	s->ref--;
	if(s->ref <= 0)
		freesession(s);
}

static void
destroyfile(File *f)
{
	FileTag *ft;

	ft = f->aux;
	if(ft == nil)
		return;
	f->aux = nil;
	if(ft->sess != nil){
		qlock(&srvstate.lk);
		decrefsess(ft->sess);
		qunlock(&srvstate.lk);
	}
	free(ft);
}

static void
respappend(Session *s, char *str, long len)
{
	long newcap;
	char *nb;

	if(len <= 0)
		return;
	if(s->resplen + len + 1 > s->respcap){
		newcap = s->respcap > 0 ? s->respcap : 4096;
		while(newcap < s->resplen + len + 1)
			newcap *= 2;
		nb = realloc(s->respbuf, newcap);
		if(nb == nil)
			return;
		s->respbuf = nb;
		s->respcap = newcap;
	}
	memmove(s->respbuf + s->resplen, str, len);
	s->resplen += len;
	s->respbuf[s->resplen] = '\0';
}

static void
fillread(Session *s, Req *r)
{
	vlong off, avail;
	long count;

	off = r->ifcall.offset;
	count = r->ifcall.count;
	if(off < 0 || off >= s->resplen){
		r->ofcall.count = 0;
		return;
	}
	avail = s->resplen - off;
	if(count > avail)
		count = (long)avail;
	if(count > 0)
		memmove(r->ofcall.data, s->respbuf + off, count);
	r->ofcall.count = count;
}

static void
addwaiter(Session *s, Req *r)
{
	WaitReq *w;

	w = emalloc9p(sizeof(WaitReq));
	w->r = r;
	w->next = nil;
	if(s->waittail != nil)
		s->waittail->next = w;
	else
		s->waithead = w;
	s->waittail = w;
}

static int
removewaiter(Session *s, Req *r)
{
	WaitReq *w, *prev;

	prev = nil;
	for(w = s->waithead; w != nil; prev = w, w = w->next){
		if(w->r == r){
			if(prev != nil)
				prev->next = w->next;
			else
				s->waithead = w->next;
			if(s->waittail == w)
				s->waittail = prev;
			free(w);
			return 1;
		}
	}
	return 0;
}

/*
 * Each Srv runs in its own fd table (postsrv calls rfork(RFFDG); listensrv
 * accepts fds in listenproc). Never call respond() from threadmain/runturn;
 * hand ready WaitReqs to a per-Srv responder proc started inside srv(s).
 */
static void
srvrespproc(void *arg)
{
	SrvResp *sr = arg;
	WaitReq *w;

	for(;;){
		qlock(&sr->lk);
		while(sr->head == nil && !sr->closing)
			rsleep(&sr->rz);
		w = sr->head;
		if(w == nil){
			qunlock(&sr->lk);
			free(sr);
			return;
		}
		sr->head = w->next;
		if(sr->head == nil)
			sr->tail = nil;
		qunlock(&sr->lk);

		respond(w->r, nil);
		free(w);
	}
}

static void
fsstart(Srv *s)
{
	SrvResp *sr;

	sr = emalloc9p(sizeof(SrvResp));
	memset(sr, 0, sizeof(SrvResp));
	sr->rz.l = &sr->lk;
	s->aux = sr;
	proccreate(srvrespproc, sr, 32*1024);
}

static void
fsend(Srv *s)
{
	SrvResp *sr;

	sr = s->aux;
	s->aux = nil;
	if(sr != nil){
		qlock(&sr->lk);
		sr->closing = 1;
		rwakeup(&sr->rz);
		qunlock(&sr->lk);
	}
}

static void
enqueueresp(WaitReq *w)
{
	SrvResp *sr;

	sr = w->r->srv != nil ? w->r->srv->aux : nil;
	if(sr == nil){
		respond(w->r, nil);
		free(w);
		return;
	}
	w->next = nil;
	qlock(&sr->lk);
	if(sr->tail != nil)
		sr->tail->next = w;
	else
		sr->head = w;
	sr->tail = w;
	rwakeup(&sr->rz);
	qunlock(&sr->lk);
}

static void
drainwaiters(Session *s)
{
	WaitReq *w, *prev, *next;
	Req *r;

	prev = nil;
	w = s->waithead;
	while(w != nil){
		next = w->next;
		r = w->r;
		if(r->ifcall.offset < s->resplen || s->done){
			if(prev != nil)
				prev->next = next;
			else
				s->waithead = next;
			if(s->waittail == w)
				s->waittail = prev;
			fillread(s, r);
			enqueueresp(w);
		} else {
			prev = w;
		}
		w = next;
	}
}

static void
closesession(Session *s)
{
	File *fdir, *fctl, *fprompt, *fsysprompt, *fresp, *fmetrics;

	qlock(&srvstate.lk);
	if(s->closing){
		qunlock(&srvstate.lk);
		return;
	}
	s->closing = 1;
	s->stop = 1;
	s->done = 1;
	drainwaiters(s);

	fdir = s->fdir;
	fctl = s->fctl;
	fprompt = s->fprompt;
	fsysprompt = s->fsysprompt;
	fresp = s->fresp;
	fmetrics = s->fmetrics;
	s->fdir = nil;
	s->fctl = nil;
	s->fprompt = nil;
	s->fsysprompt = nil;
	s->fresp = nil;
	s->fmetrics = nil;
	qunlock(&srvstate.lk);

	if(fctl != nil)
		removefile(fctl);
	if(fprompt != nil)
		removefile(fprompt);
	if(fsysprompt != nil)
		removefile(fsysprompt);
	if(fresp != nil)
		removefile(fresp);
	if(fmetrics != nil)
		removefile(fmetrics);
	if(fdir != nil)
		removefile(fdir);

	qlock(&srvstate.lk);
	decrefsess(s);
	qunlock(&srvstate.lk);
}

static Session*
createsession(Srv *srv)
{
	Session *s;
	AISessionConfig cfg;
	char name[32];

	s = emalloc9p(sizeof(Session));
	memset(s, 0, sizeof(Session));
	cfg = config;
	if(config.sysprompt != nil)
		cfg.sysprompt = strdup(config.sysprompt);

	if(aisessioninitshared(&s->session, &srvstate.model, &cfg, &srvstate.scratch, srvstate.chunks) < 0){
		free(cfg.sysprompt);
		free(s);
		return nil;
	}
	if(mtpk >= 0)
		s->session.mtp_k = mtpk;

	s->ref = 1;
	s->first = 1;
	s->done = 1;

	qlock(&srvstate.lk);
	s->id = srvstate.nextid++;
	s->next = srvstate.sessions;
	srvstate.sessions = s;
	srvstate.nsessions++;
	snprint(name, sizeof(name), "%d", s->id);
	qunlock(&srvstate.lk);

	s->fdir = createfile(srv->tree->root, name, nil, DMDIR|0555, nil);
	if(s->fdir == nil){
		closesession(s);
		return nil;
	}

	s->fctl = createfile(s->fdir, "ctl", nil, 0666, newtag(Qctl, s));
	s->fprompt = createfile(s->fdir, "prompt", nil, 0666, newtag(Qprompt, s));
	s->fsysprompt = createfile(s->fdir, "sysprompt", nil, 0666, newtag(Qsysprompt, s));
	s->fresp = createfile(s->fdir, "response", nil, 0444, newtag(Qresp, s));
	s->fmetrics = createfile(s->fdir, "metrics", nil, 0444, newtag(Qmetrics, s));

	if(s->fctl == nil || s->fprompt == nil || s->fsysprompt == nil || s->fresp == nil || s->fmetrics == nil){
		closesession(s);
		return nil;
	}
	return s;
}

static void
fsopen(Req *r)
{
	FileTag *ft;
	Session *s;
	PromptFid *pf;
	CloneFid *cf;
	int mode;

	mode = r->ifcall.mode & OMASK;
	if(r->fid->file->qid.type & QTDIR){
		if(mode != OREAD){
			respond(r, "permission denied");
			return;
		}
		respond(r, nil);
		return;
	}

	ft = r->fid->file->aux;
	if(ft == nil){
		respond(r, "unknown file");
		return;
	}

	switch(ft->kind){
	case Qrootctl:
	case Qrootmetrics:
		if(mode != OREAD){
			respond(r, "permission denied");
			return;
		}
		respond(r, nil);
		break;
	case Qclone:
		if(mode != OREAD && mode != ORDWR){
			respond(r, "permission denied");
			return;
		}
		s = createsession(r->srv);
		if(s == nil){
			respond(r, "failed to create session");
			return;
		}
		cf = emalloc9p(sizeof(CloneFid));
		memset(cf, 0, sizeof(CloneFid));
		cf->type = FidClone;
		cf->orclose = (r->ifcall.mode & ORCLOSE) != 0;
		snprint(cf->idbuf, sizeof(cf->idbuf), "%d\n", s->id);
		qlock(&srvstate.lk);
		s->ref++;
		cf->sess = s;
		qunlock(&srvstate.lk);
		r->fid->aux = cf;
		respond(r, nil);
		break;
	case Qctl:
		if(mode != OREAD && mode != OWRITE && mode != ORDWR){
			respond(r, "permission denied");
			return;
		}
		respond(r, nil);
		break;
	case Qresp:
	case Qmetrics:
		if(mode != OREAD){
			respond(r, "permission denied");
			return;
		}
		respond(r, nil);
		break;
	case Qprompt:
	case Qsysprompt:
		if(mode != OWRITE && mode != ORDWR){
			respond(r, "permission denied");
			return;
		}
		s = ft->sess;
		qlock(&srvstate.lk);
		if(s->closing){
			qunlock(&srvstate.lk);
			respond(r, "session closed");
			return;
		}
		if(s->generating || s->pending){
			qunlock(&srvstate.lk);
			respond(r, "session busy");
			return;
		}
		if(ft->kind == Qprompt){
			s->resplen = 0;
			s->done = 0;
		}
		qunlock(&srvstate.lk);

		pf = emalloc9p(sizeof(PromptFid));
		memset(pf, 0, sizeof(PromptFid));
		pf->type = FidPrompt;
		r->fid->aux = pf;
		respond(r, nil);
		break;
	default:
		respond(r, "unknown file");
		break;
	}
}

static void
fsread(Req *r)
{
	FileTag *ft;
	Session *s;
	CloneFid *cf;
	char buf[512];
	char *st;

	ft = r->fid->file->aux;
	if(ft == nil){
		respond(r, "unknown file");
		return;
	}

	switch(ft->kind){
	case Qrootctl:
		qlock(&srvstate.lk);
		snprint(buf, sizeof(buf), "model %s\nsessions %d\nmaxseq %ud\nmtp %d\n",
			config.model, srvstate.nsessions, srvstate.model.maxseq, mtpk >= 0 ? mtpk : 7);
		qunlock(&srvstate.lk);
		readstr(r, buf);
		respond(r, nil);
		break;
	case Qrootmetrics:
		{
			char *mbuf, *p;
			long tot, len;
			int i, idx, start;

			qlock(&srvstate.lk);
			tot = 0;
			start = (srvstate.metricshead - srvstate.metricscount + METRICSLOG) % METRICSLOG;
			for(i = 0; i < srvstate.metricscount; i++){
				idx = (start + i) % METRICSLOG;
				if(srvstate.metricslog[idx] != nil)
					tot += strlen(srvstate.metricslog[idx]);
			}
			mbuf = emalloc9p(tot + 1);
			p = mbuf;
			for(i = 0; i < srvstate.metricscount; i++){
				idx = (start + i) % METRICSLOG;
				if(srvstate.metricslog[idx] != nil){
					len = strlen(srvstate.metricslog[idx]);
					memmove(p, srvstate.metricslog[idx], len);
					p += len;
				}
			}
			*p = '\0';
			qunlock(&srvstate.lk);
			readstr(r, mbuf);
			free(mbuf);
			respond(r, nil);
		}
		break;
	case Qclone:
		cf = r->fid->aux;
		if(cf == nil){
			respond(r, "bad fid");
			return;
		}
		readstr(r, cf->idbuf);
		respond(r, nil);
		break;
	case Qctl:
		s = ft->sess;
		qlock(&srvstate.lk);
		st = s->closing ? "closing" : (s->generating ? "generating" : (s->pending ? "pending" : "idle"));
		snprint(buf, sizeof(buf),
			"id %d\nmodel %s\nstate %s\npos %ud/%ud\nmaxsteps %d\nmtp %d\nturn %d\nprefix %016llux%016llux\n",
			s->id, config.model, st, s->session.pos, srvstate.model.maxseq,
			s->session.config.maxsteps, s->session.mtp_k, s->turn, s->turnh1, s->turnh2);
		qunlock(&srvstate.lk);
		readstr(r, buf);
		respond(r, nil);
		break;
	case Qmetrics:
		{
			char *mcopy;

			s = ft->sess;
			qlock(&srvstate.lk);
			mcopy = s->metricsbuf != nil ? strdup(s->metricsbuf) : nil;
			qunlock(&srvstate.lk);
			readstr(r, mcopy != nil ? mcopy : "");
			free(mcopy);
			respond(r, nil);
		}
		break;
	case Qresp:
		s = ft->sess;
		qlock(&srvstate.lk);
		if(r->ifcall.offset < s->resplen || s->done || s->closing){
			fillread(s, r);
			qunlock(&srvstate.lk);
			respond(r, nil);
		} else {
			addwaiter(s, r);
			qunlock(&srvstate.lk);
		}
		break;
	default:
		respond(r, "permission denied");
		break;
	}
}

static int prefixloadhash(AISession *s, u64int h1, u64int h2, char *key, ulong keylen);

static int
parsehex64(char *s, u64int *out)
{
	int i;
	u64int v = 0;
	uchar c;

	for(i = 0; i < 16; i++){
		c = (uchar)s[i];
		if(c >= '0' && c <= '9')
			v = (v << 4) | (c - '0');
		else if(c >= 'a' && c <= 'f')
			v = (v << 4) | (c - 'a' + 10);
		else if(c >= 'A' && c <= 'F')
			v = (v << 4) | (c - 'A' + 10);
		else
			return -1;
	}
	*out = v;
	return 0;
}

static char*
handlectl(Session *s, char *data, long count)
{
	Cmdbuf *cb;
	char *err;
	int n, doclose;

	err = nil;
	doclose = 0;
	cb = parsecmd(data, count);
	if(cb->nf == 0){
		free(cb);
		return nil;
	}

	if(strcmp(cb->f[0], "reset") == 0){
		qlock(&srvstate.lk);
		if(s->closing){
			err = "session closed";
		} else if(s->generating || s->pending){
			err = "session busy";
		} else {
			aisessionreset(&s->session);
			s->first = 1;
			s->turn = 0;
			s->turnh1 = 0;
			s->turnh2 = 0;
			s->resplen = 0;
			s->done = 1;
			free(s->metricsbuf);
			s->metricsbuf = nil;
			free(s->lastturnsnap);
			s->lastturnsnap = nil;
		}
		qunlock(&srvstate.lk);
	} else if(strcmp(cb->f[0], "stop") == 0){
		qlock(&srvstate.lk);
		s->stop = 1;
		qunlock(&srvstate.lk);
	} else if(strcmp(cb->f[0], "maxsteps") == 0){
		if(cb->nf < 2){
			err = "usage: maxsteps n";
		} else {
			n = atoi(cb->f[1]);
			qlock(&srvstate.lk);
			s->session.config.maxsteps = n;
			qunlock(&srvstate.lk);
		}
	} else if(strcmp(cb->f[0], "mtp") == 0){
		if(cb->nf < 2){
			err = "usage: mtp k";
		} else {
			n = atoi(cb->f[1]);
			if(n < 0 || n > MTP_MAX_DRAFT){
				err = "mtp out of range";
			} else {
				qlock(&srvstate.lk);
				if(s->closing)
					err = "session closed";
				else if(s->generating || s->pending)
					err = "session busy";
				else
					s->session.mtp_k = n;
				qunlock(&srvstate.lk);
			}
		}
	} else if(strcmp(cb->f[0], "sysprompt") == 0){
		if(cb->nf < 2){
			err = "usage: sysprompt text";
		} else {
			qlock(&srvstate.lk);
			free(s->session.config.sysprompt);
			s->session.config.sysprompt = strdup(cb->f[1]);
			qunlock(&srvstate.lk);
		}
	} else if(strcmp(cb->f[0], "think") == 0){
		if(cb->nf < 2){
			err = "usage: think 0|1";
		} else {
			n = atoi(cb->f[1]);
			qlock(&srvstate.lk);
			s->session.config.nothink = (n == 0);
			qunlock(&srvstate.lk);
		}
	} else if(strcmp(cb->f[0], "prefix") == 0){
		u64int h1, h2;
		int busy;

		if(cb->nf < 2 || strlen(cb->f[1]) != 32
		|| parsehex64(cb->f[1], &h1) < 0
		|| parsehex64(cb->f[1] + 16, &h2) < 0){
			err = "usage: prefix 32hexchars";
		} else {
			qlock(&srvstate.lk);
			busy = s->closing || s->generating || s->pending;
			qunlock(&srvstate.lk);
			if(busy){
				err = "session busy";
			} else if(prefixloadhash(&s->session, h1, h2, nil, 0) <= 0){
				err = "prefix not found";
			} else {
				qlock(&srvstate.lk);
				s->first = 0;
				s->turnh1 = h1;
				s->turnh2 = h2;
				qunlock(&srvstate.lk);
				fprint(2, "aifs: prefix cache hit (%ud tokens)\n", s->session.pos);
			}
		}
	} else if(strcmp(cb->f[0], "close") == 0 || strcmp(cb->f[0], "destroy") == 0){
		doclose = 1;
	} else {
		err = "unknown ctl command";
	}

	free(cb);
	if(doclose)
		closesession(s);
	return err;
}

static void
fswrite(Req *r)
{
	FileTag *ft;
	PromptFid *pf;
	long n, newcap;
	char *nb, *err;

	ft = r->fid->file->aux;
	if(ft == nil){
		respond(r, "unknown file");
		return;
	}

	switch(ft->kind){
	case Qctl:
		err = handlectl(ft->sess, r->ifcall.data, r->ifcall.count);
		if(err == nil)
			r->ofcall.count = r->ifcall.count;
		respond(r, err);
		break;
	case Qprompt:
	case Qsysprompt:
		pf = r->fid->aux;
		if(pf == nil || pf->type != FidPrompt){
			respond(r, "bad fid");
			return;
		}
		n = r->ifcall.count;
		if(pf->len + n + 1 > MAXPROMPT){
			respond(r, "prompt too large");
			return;
		}
		if(pf->len + n + 1 > pf->cap){
			newcap = pf->cap > 0 ? pf->cap : 1024;
			while(newcap < pf->len + n + 1)
				newcap *= 2;
			nb = erealloc9p(pf->buf, newcap);
			pf->buf = nb;
			pf->cap = newcap;
		}
		memmove(pf->buf + pf->len, r->ifcall.data, n);
		pf->len += n;
		pf->buf[pf->len] = '\0';
		r->ofcall.count = n;
		respond(r, nil);
		break;
	default:
		respond(r, "permission denied");
		break;
	}
}

static void
fsflush(Req *r)
{
	Session *s;
	int found;

	found = 0;
	qlock(&srvstate.lk);
	for(s = srvstate.sessions; s != nil; s = s->next){
		if(removewaiter(s, r->oldreq)){
			found = 1;
			break;
		}
	}
	qunlock(&srvstate.lk);
	if(found)
		respond(r->oldreq, "interrupted");
	respond(r, nil);
}

static void
fsdestroyfid(Fid *f)
{
	int *typep;
	PromptFid *pf;
	CloneFid *cf;
	FileTag *ft;
	Session *s;

	if(f->aux == nil)
		return;
	typep = f->aux;
	if(*typep == FidClone){
		cf = f->aux;
		f->aux = nil;
		s = cf->sess;
		if(cf->orclose && s != nil)
			closesession(s);
		if(s != nil){
			qlock(&srvstate.lk);
			decrefsess(s);
			qunlock(&srvstate.lk);
		}
		free(cf);
		return;
	}
	if(*typep != FidPrompt)
		return;

	pf = f->aux;
	f->aux = nil;
	ft = f->file != nil ? f->file->aux : nil;
	s = ft != nil ? ft->sess : nil;

	while(pf->len > 0 && (pf->buf[pf->len - 1] == '\n' || pf->buf[pf->len - 1] == '\r'))
		pf->len--;
	if(pf->buf != nil)
		pf->buf[pf->len] = '\0';

	if(s == nil){
		free(pf->buf);
		free(pf);
		return;
	}

	if(ft != nil && ft->kind == Qsysprompt){
		qlock(&srvstate.lk);
		if(!s->closing && !s->generating && !s->pending){
			free(s->session.config.sysprompt);
			s->session.config.sysprompt = (pf->len > 0) ? pf->buf : nil;
			if(pf->len == 0)
				free(pf->buf);
		} else {
			free(pf->buf);
		}
		qunlock(&srvstate.lk);
		free(pf);
		return;
	}

	qlock(&srvstate.lk);
	if(pf->len > 0 && !s->closing && !s->generating && !s->pending){
		free(s->promptbuf);
		s->promptbuf = pf->buf;
		s->pending = 1;
		s->wnext = nil;
		if(srvstate.worktail != nil)
			srvstate.worktail->wnext = s;
		else
			srvstate.workhead = s;
		srvstate.worktail = s;
		rwakeup(&srvstate.workrendez);
	} else {
		if(!s->generating && !s->pending){
			s->done = 1;
			drainwaiters(s);
		}
		free(pf->buf);
	}
	qunlock(&srvstate.lk);
	free(pf);
}

static Srv aisrv = {
	.start = fsstart,
	.end = fsend,
	.open = fsopen,
	.read = fsread,
	.write = fswrite,
	.flush = fsflush,
	.destroyfid = fsdestroyfid,
};

#ifdef PLAN9PORT
static void
srvproc(void *arg)
{
	Srv *s = arg;
	srv(s);
	close(s->infd);
	free(s);
}

static void
listensrvproc(void *arg)
{
	char *addr = arg;
	char adir[40], ldir[40];
	int acfd, lcfd, dfd;
	Srv *ns;

	acfd = announce(addr, adir);
	if(acfd < 0)
		sysfatal("announce %s: %r", addr);
	for(;;){
		lcfd = listen(adir, ldir);
		if(lcfd < 0)
			break;
		dfd = accept(lcfd, ldir);
		close(lcfd);
		if(dfd < 0)
			continue;
		/* Build a fresh Srv; copying aisrv directly duplicates its live rlock/wlock. */
		ns = emalloc9p(sizeof(Srv));
		memset(ns, 0, sizeof(Srv));
		ns->tree = aisrv.tree;
		ns->start = fsstart;
		ns->end = fsend;
		ns->open = fsopen;
		ns->read = fsread;
		ns->write = fswrite;
		ns->flush = fsflush;
		ns->destroyfid = fsdestroyfid;
		ns->infd = dfd;
		ns->outfd = dfd;
		proccreate(srvproc, ns, 64*1024);
	}
}
#endif

static int
readnbytes(int fd, void *buf, vlong n)
{
	uchar *p = buf;
	long r, chunk;

	while(n > 0){
		chunk = n > (1<<20) ? (1<<20) : (long)n;
		r = read(fd, p, chunk);
		if(r <= 0)
			return -1;
		p += r;
		n -= r;
	}
	return 0;
}

static int
writenbytes(int fd, void *buf, vlong n)
{
	uchar *p = buf;
	long w, chunk;

	while(n > 0){
		chunk = n > (1<<20) ? (1<<20) : (long)n;
		w = write(fd, p, chunk);
		if(w != chunk)
			return -1;
		p += w;
		n -= w;
	}
	return 0;
}

static void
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

static void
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
		srvstate.scratch.nfull, (int)ai->nkvheads, pc->snap.pos, rowstride, (int)ai->dhead, tocache);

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
prefixreaddisk(PrefixCache *pc, AISession *s, u64int h1, u64int h2, char *key, ulong keylen)
{
	PrefixDiskHdr hdr;
	AI *ai = s->ai;
	vlong rowstride, kvbytes, mtpkvbytes;
	char *dir, *path, *disksys;
	int fd, nfull;

	if(key == nil && keylen != 0)
		return 0;

	dir = cachedir();
	if(dir == nil)
		return 0;
	path = smprint("%s/%016llux%016llux.aisnap", dir, h1, h2);
	free(dir);
	if(path == nil)
		return 0;
	fd = open(path, OREAD);
	free(path);
	if(fd < 0)
		return 0;

	if(readnbytes(fd, &hdr, sizeof(hdr)) < 0){
		close(fd);
		return 0;
	}
	nfull = srvstate.scratch.nfull;
	if(memcmp(hdr.magic, "AISNAP01", 8) != 0 || hdr.h1 != h1 || hdr.h2 != h2
	|| hdr.syslen != keylen || hdr.pos == 0 || hdr.pos > ai->maxseq
	|| hdr.mtppos > ai->maxseq
	|| hdr.nfull != (u32int)nfull || hdr.nkvheads != ai->nkvheads
	|| hdr.dhead != ai->dhead || hdr.mtpnlayers != ai->mtp_nlayers
	|| hdr.convsize != srvstate.snap.convsize || hdr.statesize != srvstate.snap.statesize
	|| hdr.mtphsize != srvstate.snap.mtp_hsize){
		close(fd);
		return 0;
	}

	disksys = nil;
	if(keylen > 0){
		disksys = malloc(keylen + 1);
		if(disksys == nil){
			close(fd);
			return 0;
		}
		if(readnbytes(fd, disksys, keylen) < 0 || memcmp(disksys, key, keylen) != 0){
			free(disksys);
			close(fd);
			return 0;
		}
		disksys[keylen] = '\0';
	}

	/* Stream directly into session buffers to avoid Plan 9's 2 GiB malloc cap. */
	rowstride = (vlong)ai->maxseq * ai->dhead;
	kvbytes = (vlong)2 * nfull * ai->nkvheads * hdr.pos * ai->dhead * sizeof(u16int);
	mtpkvbytes = (vlong)2 * ai->mtp_nlayers * ai->nkvheads * hdr.mtppos * ai->dhead * sizeof(u16int);
	if(s->gpusessid > 0){
		u16int *kvbuf, *mtpkvbuf;
		kvbuf = malloc((ulong)kvbytes);
		mtpkvbuf = (mtpkvbytes > 0 ? malloc((ulong)mtpkvbytes) : nil);
		if(kvbuf == nil || (mtpkvbytes > 0 && mtpkvbuf == nil)
		|| readnbytes(fd, kvbuf, kvbytes) < 0
		|| (mtpkvbytes > 0 && readnbytes(fd, mtpkvbuf, mtpkvbytes) < 0)
		|| (hdr.convsize > 0 && readnbytes(fd, srvstate.snap.gdnconv, hdr.convsize) < 0)
		|| (hdr.statesize > 0 && readnbytes(fd, srvstate.snap.gdnstate, hdr.statesize) < 0)
		|| (hdr.mtphsize > 0 && readnbytes(fd, s->mtp_h, hdr.mtphsize) < 0)){
			free(kvbuf);
			free(mtpkvbuf);
			free(disksys);
			close(fd);
			return 0;
		}
		gpusnapkvrestore(s->gpusessid, kvbuf, mtpkvbuf, (int)hdr.pos, (int)hdr.mtppos);
		gpusnaprestore(s->gpusessid, srvstate.snap.gdnstate, hdr.statesize, srvstate.snap.gdnconv, hdr.convsize);
		free(kvbuf);
		free(mtpkvbuf);
	} else if(prefixkvio(fd, (u16int*)s->kcache.data, (u16int*)s->vcache.data,
		nfull, (int)ai->nkvheads, (int)hdr.pos, rowstride, (int)ai->dhead, 0) < 0
	|| (ai->mtp_nlayers > 0 && hdr.mtppos > 0 && prefixkvio(fd,
		(u16int*)s->mtp_kcache.data, (u16int*)s->mtp_vcache.data,
		(int)ai->mtp_nlayers, (int)ai->nkvheads, (int)hdr.mtppos, rowstride, (int)ai->dhead, 0) < 0)
	|| (hdr.convsize > 0 && readnbytes(fd, s->state.gdn_conv.data, hdr.convsize) < 0)
	|| (hdr.statesize > 0 && readnbytes(fd, s->state.gdn_state.data, hdr.statesize) < 0)
	|| (hdr.mtphsize > 0 && readnbytes(fd, s->mtp_h, hdr.mtphsize) < 0)){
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
		if(prefixcachealloc(pc, kvbytes, mtpkvbytes, &srvstate.snap) == 0){
			aisnapsave(s, &pc->snap);
			if(s->gpusessid > 0)
				gpusnapkvsave(s->gpusessid, pc->kv, pc->mtpkv, (int)s->pos, s->mtp_pos);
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

static PrefixCache *
prefixpickslot(void)
{
	PrefixCache *best;
	int i;

	best = &srvstate.pcache[0];
	for(i = 0; i < NPCACHE; i++){
		if(!srvstate.pcache[i].valid)
			return &srvstate.pcache[i];
		if(srvstate.pcache[i].lastused < best->lastused)
			best = &srvstate.pcache[i];
	}
	return best;
}

static PrefixCache*
prefixfindslot(u64int h1, u64int h2, char *key, ulong keylen)
{
	PrefixCache *pc;
	int i;

	for(i = 0; i < NPCACHE; i++){
		pc = &srvstate.pcache[i];
		if(pc->valid && pc->h1 == h1 && pc->h2 == h2 && pc->syslen == keylen
		&& memcmp(pc->sysprompt, key, keylen) == 0)
			return pc;
	}
	return nil;
}

static int
prefixloadhash(AISession *s, u64int h1, u64int h2, char *key, ulong keylen)
{
	PrefixCache *pc;
	AI *ai = s->ai;
	int hit;

	if(key != nil){
		pc = prefixfindslot(h1, h2, key, keylen);
		if(pc != nil && pc->snap.pos <= ai->maxseq){
			pc->lastused = ++srvstate.pcachegen;
			aisnaprestore(s, &pc->snap);
			if(s->gpusessid > 0)
				gpusnapkvrestore(s->gpusessid, pc->kv, pc->mtpkv, (int)s->pos, s->mtp_pos);
			else
				prefixkvcopy(s, pc, 0);
			return 1;
		}
		pc = prefixpickslot();
		hit = prefixreaddisk(pc, s, h1, h2, key, keylen);
		if(hit > 0 && pc->valid)
			pc->lastused = ++srvstate.pcachegen;
		return hit;
	}

	return prefixreaddisk(nil, s, h1, h2, nil, 0);
}

static int
prefixload(AISession *s, char *sysprompt)
{
	u64int h1, h2;
	ulong syslen;

	syslen = strlen(sysprompt);
	prefixhash(s->ai, config.model, sysprompt, syslen, &h1, &h2);
	return prefixloadhash(s, h1, h2, sysprompt, syslen);
}

static char*
prefixwritedisk(AISession *s, u64int h1, u64int h2, char *key, ulong keylen, u16int *kvpacked, u16int *mtpkvpacked)
{
	PrefixDiskHdr hdr;
	AI *ai = s->ai;
	vlong rowstride, kvbytes, mtpkvbytes;
	char *dir, *path;
	int fd, nfull;

	if(s->pos < MINDISKCACHETOK || s->pos > MAXDISKCACHETOK)
		return nil;
	dir = cachedir();
	if(dir == nil)
		return nil;
	if(mkdirp(dir) < 0){
		fprint(2, "aifs: prefix cache mkdir %s failed: %r\n", dir);
		free(dir);
		return nil;
	}
	path = smprint("%s/%016llux%016llux.aisnap", dir, h1, h2);
	free(dir);
	if(path == nil)
		return nil;
	fd = create(path, OWRITE, 0644);
	if(fd < 0){
		fprint(2, "aifs: prefix cache create %s failed: %r\n", path);
		free(path);
		return nil;
	}

	nfull = srvstate.scratch.nfull;
	rowstride = (vlong)ai->maxseq * ai->dhead;
	kvbytes = (vlong)2 * nfull * ai->nkvheads * s->pos * ai->dhead * sizeof(u16int);
	mtpkvbytes = (vlong)2 * ai->mtp_nlayers * ai->nkvheads * s->mtp_pos * ai->dhead * sizeof(u16int);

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
	hdr.nfull = (u32int)nfull;
	hdr.nkvheads = ai->nkvheads;
	hdr.dhead = ai->dhead;
	hdr.mtpnlayers = ai->mtp_nlayers;
	hdr.convsize = srvstate.snap.convsize;
	hdr.statesize = srvstate.snap.statesize;
	hdr.mtphsize = srvstate.snap.mtp_hsize;
	memmove(hdr.rephist, s->rep_hist, sizeof(hdr.rephist));

	if(writenbytes(fd, &hdr, sizeof(hdr)) < 0
	|| (keylen > 0 && writenbytes(fd, key, keylen) < 0)
	|| (s->gpusessid > 0 ? (
		writenbytes(fd, kvpacked, kvbytes) < 0
		|| (mtpkvbytes > 0 && writenbytes(fd, mtpkvpacked, mtpkvbytes) < 0)
		|| (hdr.convsize > 0 && writenbytes(fd, srvstate.snap.gdnconv, hdr.convsize) < 0)
		|| (hdr.statesize > 0 && writenbytes(fd, srvstate.snap.gdnstate, hdr.statesize) < 0)
	) : (
		prefixkvio(fd, (u16int*)s->kcache.data, (u16int*)s->vcache.data,
			nfull, (int)ai->nkvheads, (int)s->pos, rowstride, (int)ai->dhead, 1) < 0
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

static char*
prefixsavehash(AISession *s, u64int h1, u64int h2, char *key, ulong keylen)
{
	PrefixCache *pc;
	AI *ai = s->ai;
	vlong kvbytes, mtpkvbytes;
	char *path;
	int nfull;

	if(s->pos == 0)
		return nil;
	if(key == nil && keylen != 0)
		return nil;

	if(key == nil){
		if(s->gpusessid > 0){
			u16int *kvbuf, *mtpkvbuf;
			nfull = srvstate.scratch.nfull;
			kvbytes = (vlong)2 * nfull * ai->nkvheads * s->pos * ai->dhead * sizeof(u16int);
			mtpkvbytes = (vlong)2 * ai->mtp_nlayers * ai->nkvheads * s->mtp_pos * ai->dhead * sizeof(u16int);
			kvbuf = malloc((ulong)kvbytes);
			mtpkvbuf = (mtpkvbytes > 0 ? malloc((ulong)mtpkvbytes) : nil);
			if(kvbuf == nil || (mtpkvbytes > 0 && mtpkvbuf == nil)){
				free(kvbuf);
				free(mtpkvbuf);
				return nil;
			}
			aisnapsave(s, &srvstate.snap);
			gpusnapkvsave(s->gpusessid, kvbuf, mtpkvbuf, (int)s->pos, s->mtp_pos);
			path = prefixwritedisk(s, h1, h2, nil, 0, kvbuf, mtpkvbuf);
			free(kvbuf);
			free(mtpkvbuf);
			return path;
		}
		return prefixwritedisk(s, h1, h2, nil, 0, nil, nil);
	}

	nfull = srvstate.scratch.nfull;
	kvbytes = (vlong)2 * nfull * ai->nkvheads * s->pos * ai->dhead * sizeof(u16int);
	mtpkvbytes = (vlong)2 * ai->mtp_nlayers * ai->nkvheads * s->mtp_pos * ai->dhead * sizeof(u16int);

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
	if(prefixcachealloc(pc, kvbytes, mtpkvbytes, &srvstate.snap) < 0){
		fprint(2, "aifs: in-memory prefix cache alloc failed (%lld bytes)\n", kvbytes + mtpkvbytes);
		prefixcacheclear(pc);
		return prefixwritedisk(s, h1, h2, key, keylen, nil, nil);
	}
	aisnapsave(s, &pc->snap);
	if(s->gpusessid > 0){
		gpusnapkvsave(s->gpusessid, pc->kv, pc->mtpkv, (int)s->pos, s->mtp_pos);
		aisnapsave(s, &srvstate.snap);
	} else {
		prefixkvcopy(s, pc, 1);
	}
	pc->valid = 1;
	pc->lastused = ++srvstate.pcachegen;
	return prefixwritedisk(s, h1, h2, key, keylen, pc->kv, pc->mtpkv);
}

static void
prefixsave(AISession *s, char *sysprompt)
{
	u64int h1, h2;
	ulong syslen;

	syslen = strlen(sysprompt);
	prefixhash(s->ai, config.model, sysprompt, syslen, &h1, &h2);
	free(prefixsavehash(s, h1, h2, sysprompt, syslen));
}

static void
metricslogappend(char *line)
{
	int idx;

	idx = srvstate.metricshead;
	free(srvstate.metricslog[idx]);
	srvstate.metricslog[idx] = line;
	srvstate.metricshead = (idx + 1) % METRICSLOG;
	if(srvstate.metricscount < METRICSLOG)
		srvstate.metricscount++;
}

static void
runturn(Session *s, char *pbuf)
{
	vlong tok, ngen, tstart, tprefill, tend, pos0, nprefill;
	int i, maxs, stopnow, hit, cachehit, stripped, ntoks;
	u32int *toks;
	ulong syslen;
	char *str, *sys, *mbuf, *mline;

	pos0 = (vlong)s->session.pos;
	cachehit = 0;
	tstart = nsec();
	poolsetgenerating(1);
	if(s->first){
		sys = s->session.config.sysprompt;
		syslen = sys != nil ? strlen(sys) : 0;
		prefixhash(s->session.ai, config.model, sys != nil ? sys : "", syslen, &s->turnh1, &s->turnh2);
		if(sys != nil && sys[0] != '\0'){
			hit = prefixload(&s->session, sys);
			if(hit == 0){
				if(aichatsys(&s->session, sys) < 0)
					goto prefillerr;
				prefixsave(&s->session, sys);
			}
			if(hit > 0){
				cachehit = 1;
				pos0 = (vlong)s->session.pos;
				fprint(2, "aifs: prefix cache hit (%ud tokens)\n", s->session.pos);
			}
		}
		if(aichatuser(&s->session, pbuf, 0) < 0)
			goto prefillerr;
	} else {
		if(aichatuser(&s->session, pbuf, 1) < 0)
			goto prefillerr;
	}

	/* Snapshot before <think>\n so aistripthink rolls back to <|im_start|>assistant\n. */
	aisnapsave(&s->session, &srvstate.snap);
	if(aichatthink(&s->session) < 0)
		goto prefillerr;

	tprefill = nsec();
	nprefill = (vlong)s->session.pos - pos0;
	metricsreset();
	metricsresetmtp(&s->session);

	if(0){
prefillerr:
		poolsetgenerating(0);
		qlock(&srvstate.lk);
		respappend(s, "error: prefill failed\n", 22);
		s->done = 1;
		s->generating = 0;
		drainwaiters(s);
		qunlock(&srvstate.lk);
		return;
	}

	s->first = 0;
	s->turn++;

	maxs = s->session.config.maxsteps;
	if(maxs <= 0 || maxs > (int)srvstate.model.maxseq)
		maxs = srvstate.model.maxseq;

	ngen = 0;
	for(i = 0; i < maxs; i++){
		qlock(&srvstate.lk);
		stopnow = s->stop || s->closing;
		qunlock(&srvstate.lk);
		if(stopnow)
			break;

		tok = aistep(&s->session);
		if(tok < 0)
			break;
		if((u32int)tok == srvstate.model.eos || (u32int)tok == srvstate.model.imend)
			break;

		srvstate.gentokens[ngen++] = (u32int)tok;
		str = aidecode(&srvstate.model, (u32int)tok);
		if(str != nil && str[0] != '\0'){
			qlock(&srvstate.lk);
			respappend(s, str, strlen(str));
			drainwaiters(s);
			qunlock(&srvstate.lk);
		}
		if(s->session.pos >= srvstate.model.maxseq)
			break;
	}

	tend = nsec();
	mbuf = malloc(METRICSCAP);
	if(mbuf != nil)
		metricsformat(mbuf, METRICSCAP, &srvstate.model, &s->session, nprefill, ngen, tstart, tprefill, tend, cachehit);
	mline = malloc(512);
	if(mline != nil)
		metricsformatline(mline, 512, s->id, s->turn, tend, &srvstate.model, &s->session, nprefill, ngen, tstart, tprefill, tend, cachehit);
	metricsresetmtp(&s->session);

	qlock(&srvstate.lk);
	if(mbuf != nil){
		free(s->metricsbuf);
		s->metricsbuf = mbuf;
	}
	if(mline != nil)
		metricslogappend(mline);
	respappend(s, "\n", 1);
	stopnow = s->closing || s->stop;
	qunlock(&srvstate.lk);

	if(!stopnow){
		stripped = aistripthink(&s->session, &srvstate.snap, srvstate.gentokens, (int)ngen, srvstate.nonthinktokens);
		if(stripped < 0)
			fprint(2, "aifs: non-thinking prefill rollback failed: %r\n");
		if(stripped >= 0){
			prefixhashbytes(&s->turnh1, &s->turnh2, "\x01", 1);
			prefixhashbytes(&s->turnh1, &s->turnh2, pbuf, strlen(pbuf));
			prefixhashbytes(&s->turnh1, &s->turnh2, "\x02", 1);
			if(stripped > 0){
				ntoks = (int)(s->session.pos - srvstate.snap.pos);
				toks = srvstate.nonthinktokens;
			} else {
				ntoks = (int)ngen;
				toks = srvstate.gentokens;
			}
			for(i = 0; i < ntoks; i++){
				str = aidecode(s->session.ai, toks[i]);
				if(str != nil && str[0] != '\0')
					prefixhashbytes(&s->turnh1, &s->turnh2, str, strlen(str));
			}
			{
				char *snappath = prefixsavehash(&s->session, s->turnh1, s->turnh2, nil, 0);
				if(snappath != nil){
					if(s->lastturnsnap != nil && strcmp(s->lastturnsnap, snappath) != 0)
						remove(s->lastturnsnap);
					free(s->lastturnsnap);
					s->lastturnsnap = snappath;
				}
			}
		}
	}

	poolsetgenerating(0);
	qlock(&srvstate.lk);
	s->done = 1;
	s->generating = 0;
	drainwaiters(s);
	qunlock(&srvstate.lk);
}

void
threadmain(int argc, char **argv)
{
	vlong tstart, tload, tinit, tpool;
	Session *s;
	char *pbuf;

	tstart = nsec();
	argparse(argc, argv);
	dispatchinit();
	if(usegpu){
		v3lutsinit();
		if(gpuinit(v3q4sub2bi8[0], v3log5e8) < 0)
			sysfatal("failed to initialize GPU offload");
	}

	memset(&srvstate, 0, sizeof(srvstate));
	srvstate.workrendez.l = &srvstate.lk;

	poolinit(config.nthreads);
	tpool = nsec();

	if(aiload(&srvstate.model, config.model) < 0)
		sysfatal("failed to load model %s: %r", config.model);
	if(maxctx > 0 && maxctx < srvstate.model.maxseq)
		srvstate.model.maxseq = maxctx;
	tload = nsec();

	if(aiscratchinit(&srvstate.scratch, &srvstate.chunks, &srvstate.model) < 0)
		sysfatal("failed to initialize scratch buffers: %r");
	tinit = nsec();

	fprint(2, "aifs: loaded %s in %.3fs (pool %.3fs, scratch %.3fs)\n",
		config.model, (double)(tload - tpool) / 1e9,
		(double)(tpool - tstart) / 1e9, (double)(tinit - tload) / 1e9);

	if(aisnapinitmodel(&srvstate.model, &srvstate.scratch, &srvstate.snap) < 0)
		sysfatal("failed to initialize session snapshot: %r");
	srvstate.gentokens = mallocz((vlong)srvstate.model.maxseq * sizeof(u32int), 0);
	srvstate.nonthinktokens = mallocz((vlong)srvstate.model.maxseq * sizeof(u32int), 0);
	if(srvstate.gentokens == nil || srvstate.nonthinktokens == nil)
		sysfatal("OOM allocating token rollback buffers");

	aisrv.tree = alloctree(nil, nil, DMDIR|0777, destroyfile);
	closefile(createfile(aisrv.tree->root, "ctl", nil, 0444, newtag(Qrootctl, nil)));
	closefile(createfile(aisrv.tree->root, "metrics", nil, 0444, newtag(Qrootmetrics, nil)));
	closefile(createfile(aisrv.tree->root, "clone", nil, 0666, newtag(Qclone, nil)));

	if(listenaddr != nil){
		fprint(2, "aifs: listening on %s\n", listenaddr);
#ifdef PLAN9PORT
		proccreate(listensrvproc, listenaddr, 64*1024);
#else
		threadlistensrv(&aisrv, listenaddr);
#endif
	}
	if(srvname != nil || mtpt != nil){
		fprint(2, "aifs: serving srv=%s mtpt=%s\n",
			srvname ? srvname : "(none)", mtpt ? mtpt : "(none)");
		threadpostmountsrv(&aisrv, srvname, mtpt, MREPL);
	}

	for(;;){
		qlock(&srvstate.lk);
		while(srvstate.workhead == nil)
			rsleep(&srvstate.workrendez);
		s = srvstate.workhead;
		srvstate.workhead = s->wnext;
		if(srvstate.workhead == nil)
			srvstate.worktail = nil;
		s->wnext = nil;

		pbuf = s->promptbuf;
		s->promptbuf = nil;
		s->pending = 0;
		if(s->closing){
			qunlock(&srvstate.lk);
			free(pbuf);
			continue;
		}
		s->ref++;
		s->generating = 1;
		s->stop = 0;
		qunlock(&srvstate.lk);

		runturn(s, pbuf);
		free(pbuf);

		qlock(&srvstate.lk);
		decrefsess(s);
		qunlock(&srvstate.lk);
	}

	threadexitsall(nil);
}
