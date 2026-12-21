#include <u.h>
#include <libc.h>
#include <fcall.h>
#include <thread.h>
#include <9p.h>
#include "dat.h"
#include "fns.h"
#ifdef USE_GPU
#include "gpu.h"
#endif

enum {
	Qrootctl = 1,
	Qrootmetrics,
	Qrootlastmetrics,
	Qclone,
	Qctl,
	Qprompt,
	Qsysprompt,
	Qhistory,
	Qresp,
	Qmetrics,
	Qmetricscsv,
};

enum {
	FidPrompt = 1,
	FidClone,
};

enum {
	MAXPROMPT = 4 * 1024 * 1024,
	METRICSCAP = 32768,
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

enum {
	NSESSFILES = 6,
};

typedef struct HistTurn HistTurn;
struct HistTurn {
	char *role;
	char *text;
};

struct Session {
	int id;
	int ref;
	int closing;
	Srv *owner;	/* connection that created it; srvproc closes these when that connection dies */

	AISession session;
	int first;
	int turn;
	u64int turnh1;
	u64int turnh2;
	vlong pos0;
	u32int thinktokens;	/* most recent completed turn's split; stale during decode */
	u32int outputtokens;
	int pending;
	int generating;
	int prefill;
	int npromptfids;
	int stop;
	int done;
	int savepending;
	int inqueue;
	int saving;
	u64int saveh1;
	u64int saveh2;
	vlong lastactive;

	char *promptbuf;
	HistTurn *hist;
	int nhist;
	int histcap;
	char *respbuf;
	long resplen;
	long respcap;
	char *metricsbuf;
	char *lastturnsnap;

	WaitReq *waithead;
	WaitReq *waittail;

	File *fdir;
	File *files[NSESSFILES];

	Session *next;
	Session *wnext;
};

struct ServerState {
	QLock lk;
	Rendez workrendez;
	Rendez saverendez;
	Rendez saveqrendez;

	AI model;
	AIRunState scratch;
	Chunk *chunks;
	AISessionSnapshot snap;

	int nextid;
	int nsessions;
	Session *sessions;
	Session *workhead;
	Session *worktail;

	char *metricslog[METRICSLOG];
	int metricshead;
	int metricscount;
	char *lastmetrics;

	char *metricscsvlog[METRICSLOG];
	int metricscsvhead;
	int metricscsvcount;
};

static AISessionConfig config;
static int maxctx;
static int mtpk = -1;
/* ms a decoder may wait without emitting a token before prefill-first yields
 * one decode tick; 0 disables the guard (pure prefill-to-completion). */
static int pfslo = 0;
static int usegpu = 0;
static char *plepath;
static char *mtpfile;
static char *srvname = "ai";
static char *mtpt = "/mnt/ai";
static char *listenaddr;
static ServerState srvstate;

/* CSV time-series header row, filled once at startup (metricscsvheader from
 * metrics.c); prepended to every /metricscsv readout. */
static char metricshdr[256];

int mainstacksize = 1024 * 1024;

static void
usage(void)
{
	fprint(2, "usage: ai/aifs [-D] [-S srvname] [-M mtpt] [-a addr] [-° temp] [-p topp] [-k topk] [-r reppen] [-n maxsteps] [-c maxctx] [-t threads] [-d mtpk] [-U slo-ms] [-G] [-X] [-Q quant|bf16] [-T taufrac] [-E plefile|none] [-W mtpfile] [-s sysprompt] -m model\n");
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
	case 'U':
		pfslo = atoi(EARGF(usage()));
		if(pfslo < 0)
			usage();
		break;
	case 'G':
		usegpu = 1;
		break;
	case 'X':
		config.phasesplit = 1;
		break;
	case 'T':
		config.moetau = (float)atof(EARGF(usage()));
		break;
	case 'E':
		plepath = EARGF(usage());
		break;
	case 'W':
		mtpfile = EARGF(usage());
		break;
	case 'm':
		config.model = EARGF(usage());
		break;
	case 's':
		config.sysprompt = strdup(EARGF(usage()));
		break;
	case 'Q':
		{
			char *a = EARGF(usage());
			if(strcmp(a, "quant") == 0)
				config.kvprec = KVQUANT;
			else if(strcmp(a, "bf16") == 0)
				config.kvprec = KVBF16;
			else
				usage();
		}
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
freehist(Session *s)
{
	int i;

	for(i = 0; i < s->nhist; i++){
		free(s->hist[i].role);
		free(s->hist[i].text);
	}
	free(s->hist);
	s->hist = nil;
	s->nhist = 0;
	s->histcap = 0;
}

static void
appendhist(Session *s, char *buf)
{
	char *nl, *role;
	HistTurn *nh;
	int ncap;

	if(buf == nil || buf[0] == '\0')
		return;
	nl = strchr(buf, '\n');
	if(nl == nil)
		return;
	*nl = '\0';
	if(strcmp(buf, "user") == 0)
		role = "user";
	else if(strcmp(buf, "assistant") == 0 || strcmp(buf, "model") == 0)
		role = "assistant";
	else
		return;
	if(nl[1] == '\0')
		return;
	if(s->nhist >= s->histcap){
		ncap = s->histcap > 0 ? s->histcap * 2 : 16;
		nh = realloc(s->hist, ncap * sizeof(HistTurn));
		if(nh == nil)
			return;
		s->hist = nh;
		s->histcap = ncap;
	}
	s->hist[s->nhist].role = strdup(role);
	s->hist[s->nhist].text = strdup(nl + 1);
	if(s->hist[s->nhist].role == nil || s->hist[s->nhist].text == nil){
		free(s->hist[s->nhist].role);
		free(s->hist[s->nhist].text);
		return;
	}
	s->nhist++;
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
	freehist(s);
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
strbufappend(char **buf, long *len, long *cap, char *str, long n, long initcap, int use9p)
{
	long newcap;
	char *nb;

	if(n <= 0)
		return;
	if(*len + n + 1 > *cap){
		newcap = *cap > 0 ? *cap : initcap;
		while(newcap < *len + n + 1)
			newcap *= 2;
		nb = use9p ? erealloc9p(*buf, newcap) : realloc(*buf, newcap);
		if(nb == nil)
			return;
		*buf = nb;
		*cap = newcap;
	}
	memmove(*buf + *len, str, n);
	*len += n;
	(*buf)[*len] = '\0';
}

static void
respappend(Session *s, char *str, long len)
{
	strbufappend(&s->respbuf, &s->resplen, &s->respcap, str, len, 4096, 0);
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
	WaitReq *w, *wn;

	for(;;){
		qlock(&sr->lk);
		while(sr->head == nil && !sr->closing)
			rsleep(&sr->rz);
		
		if(sr->closing){
			w = sr->head;
			sr->head = nil;
			sr->tail = nil;
			qunlock(&sr->lk);
			while(w != nil){
				wn = w->next;
				free(w);
				w = wn;
			}
			free(sr);
			return;
		}

		w = sr->head;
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
	Session *sess;
	WaitReq *w, *prev, *next;

	/* Negative knowledge: clearing aux outside srvstate.lk let enqueueresp —
	 * which runs under that lock via drainwaiters — grab sr just before the
	 * clear and queue onto an SrvResp that srvrespproc frees as soon as it
	 * sees closing. Handoff, close signal, and waiter sweep share one
	 * srvstate.lk hold so the two sequences cannot interleave: an enqueuer
	 * either queues before this runs or sees aux == nil after it. */
	qlock(&srvstate.lk);
	sr = s->aux;
	s->aux = nil;
	if(sr != nil){
		qlock(&sr->lk);
		sr->closing = 1;
		rwakeup(&sr->rz);
		qunlock(&sr->lk);
	}
	for(sess = srvstate.sessions; sess != nil; sess = sess->next){
		prev = nil;
		w = sess->waithead;
		while(w != nil){
			next = w->next;
			if(w->r->srv == s){
				if(prev != nil)
					prev->next = next;
				else
					sess->waithead = next;
				if(sess->waittail == w)
					sess->waittail = prev;
				free(w);
			} else {
				prev = w;
			}
			w = next;
		}
	}
	qunlock(&srvstate.lk);
}

static void
enqueueresp(WaitReq *w)
{
	SrvResp *sr;

	sr = w->r->srv != nil ? w->r->srv->aux : nil;
	if(sr == nil){
		free(w);
		return;
	}
	w->next = nil;
	qlock(&sr->lk);
	if(sr->closing){
		qunlock(&sr->lk);
		free(w);
		return;
	}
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

static struct {
	char *name;
	ulong perm;
	int kind;
} sessfiles[NSESSFILES] = {
	{ "ctl",       0666, Qctl },
	{ "prompt",    0666, Qprompt },
	{ "sysprompt", 0666, Qsysprompt },
	{ "history",   0666, Qhistory },
	{ "response",  0444, Qresp },
	{ "metrics",   0444, Qmetrics },
};

static void
closesession(Session *s)
{
	File *fdir, *files[NSESSFILES];
	int i;

	qlock(&srvstate.lk);
	if(s->closing){
		qunlock(&srvstate.lk);
		return;
	}
	s->closing = 1;
	s->stop = 1;
	s->session.abort = 1;
	s->done = 1;
	drainwaiters(s);
	if(s->inqueue)
		rwakeup(&srvstate.saveqrendez);
#ifdef USE_GPU
	if(!s->generating && !s->saving && s->session.gpusessid > 0 && srvstate.model.arch != ACHONK){
		gpusessionfree(s->session.gpusessid);
		s->session.gpusessid = 0;
	}
#endif

	fdir = s->fdir;
	s->fdir = nil;
	for(i = 0; i < NSESSFILES; i++){
		files[i] = s->files[i];
		s->files[i] = nil;
	}
	qunlock(&srvstate.lk);

	for(i = 0; i < NSESSFILES; i++)
		if(files[i] != nil)
			removefile(files[i]);
	if(fdir != nil)
		removefile(fdir);

	qlock(&srvstate.lk);
	decrefsess(s);
	qunlock(&srvstate.lk);
}

static int
evictidlesession(void)
{
	Session *s, *victim = nil;

	qlock(&srvstate.lk);
	for(s = srvstate.sessions; s != nil; s = s->next){
		if(s->closing || s->generating || s->pending || s->saving || s->npromptfids > 0)
			continue;
		if(victim == nil || s->lastactive < victim->lastactive)
			victim = s;
	}
	if(victim == nil){
		qunlock(&srvstate.lk);
		return 0;
	}
	victim->ref++;
	qunlock(&srvstate.lk);

	fprint(2, "aifs: evicting idle session %d\n", victim->id);
	closesession(victim);

	qlock(&srvstate.lk);
	decrefsess(victim);
	qunlock(&srvstate.lk);
	return 1;
}

static Session*
createsession(Srv *srv)
{
	Session *s;
	AISessionConfig cfg;
	char name[32];
	int i;

	s = emalloc9p(sizeof(Session));
	memset(s, 0, sizeof(Session));
	cfg = config;
	if(config.sysprompt != nil)
		cfg.sysprompt = strdup(config.sysprompt);

	for(;;){
		if(aisessioninitshared(&s->session, &srvstate.model, &cfg, &srvstate.scratch, srvstate.chunks) < 0){
			if(evictidlesession())
				continue;
			free(cfg.sysprompt);
			free(s);
			return nil;
		}
#ifdef USE_GPU
		if(usegpu && srvstate.model.arch != ACHONK && s->session.gpusessid <= 0){
			aisessionfreeshared(&s->session);
			if(evictidlesession())
				continue;
			fprint(2, "aifs: no GPU session slots available (all sessions active)\n");
			free(cfg.sysprompt);
			free(s);
			return nil;
		}
#endif
		break;
	}
	if(mtpk >= 0)
		s->session.mtp_k = mtpk;
	s->session.maxseq = (int)srvstate.model.maxseq;

	s->ref = 1;
	s->first = 1;
	s->done = 1;
	s->owner = srv;
	s->lastactive = nsec();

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
	for(i = 0; i < NSESSFILES; i++){
		s->files[i] = createfile(s->fdir, sessfiles[i].name, nil, sessfiles[i].perm, newtag(sessfiles[i].kind, s));
		if(s->files[i] == nil){
			closesession(s);
			return nil;
		}
	}
	return s;
}

static void
fsopenclone(Req *r, int mode)
{
	Session *s;
	CloneFid *cf;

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
}

static void
waitsaving(Session *s)
{
	while(s->saving)
		rsleep(&srvstate.saverendez);
}

static void
fsopenprompt(Req *r, FileTag *ft, int mode)
{
	Session *s = ft->sess;
	PromptFid *pf;

	if(mode != OWRITE && mode != ORDWR){
		respond(r, "permission denied");
		return;
	}
	qlock(&srvstate.lk);
	waitsaving(s);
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
		if(s->npromptfids > 0){
			qunlock(&srvstate.lk);
			respond(r, "session busy");
			return;
		}
		s->npromptfids++;
		s->resplen = 0;
		s->done = 0;
		s->stop = 0;
		s->session.abort = 0;
	}
	qunlock(&srvstate.lk);

	pf = emalloc9p(sizeof(PromptFid));
	memset(pf, 0, sizeof(PromptFid));
	pf->type = FidPrompt;
	r->fid->aux = pf;
	respond(r, nil);
}

static void
fsopen(Req *r)
{
	FileTag *ft;
	int mode = r->ifcall.mode & OMASK;

	if(r->fid->file->qid.type & QTDIR){
		respond(r, (mode == OREAD) ? nil : "permission denied");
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
	case Qrootlastmetrics:
	case Qmetricscsv:
	case Qresp:
	case Qmetrics:
		respond(r, (mode == OREAD) ? nil : "permission denied");
		break;
	case Qctl:
		respond(r, (mode == OREAD || mode == OWRITE || mode == ORDWR) ? nil : "permission denied");
		break;
	case Qclone:
		fsopenclone(r, mode);
		break;
	case Qprompt:
	case Qsysprompt:
	case Qhistory:
		fsopenprompt(r, ft, mode);
		break;
	default:
		respond(r, "unknown file");
		break;
	}
}

static void
fsreadrootmetrics(Req *r)
{
	char *mbuf, *p;
	long tot = 0, len;
	int i, idx, start;

	qlock(&srvstate.lk);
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

static void
fsreadrootmetricscsv(Req *r)
{
	char *mbuf, *p;
	long tot, len;
	int i, idx, start, hdrlen;

	hdrlen = strlen(metricshdr);
	qlock(&srvstate.lk);
	tot = hdrlen;
	start = (srvstate.metricscsvhead - srvstate.metricscsvcount + METRICSLOG) % METRICSLOG;
	for(i = 0; i < srvstate.metricscsvcount; i++){
		idx = (start + i) % METRICSLOG;
		if(srvstate.metricscsvlog[idx] != nil)
			tot += strlen(srvstate.metricscsvlog[idx]);
	}
	mbuf = emalloc9p(tot + 1);
	p = mbuf;
	if(hdrlen > 0){
		memmove(p, metricshdr, hdrlen);
		p += hdrlen;
	}
	for(i = 0; i < srvstate.metricscsvcount; i++){
		idx = (start + i) % METRICSLOG;
		if(srvstate.metricscsvlog[idx] != nil){
			len = strlen(srvstate.metricscsvlog[idx]);
			memmove(p, srvstate.metricscsvlog[idx], len);
			p += len;
		}
	}
	*p = '\0';
	qunlock(&srvstate.lk);
	readstr(r, mbuf);
	free(mbuf);
	respond(r, nil);
}

static void
fsread(Req *r)
{
	FileTag *ft = r->fid->file->aux;
	Session *s;
	CloneFid *cf;
	char buf[2048], *st, *mcopy, *sp;

	if(ft == nil){
		respond(r, "unknown file");
		return;
	}
	switch(ft->kind){
	case Qrootctl:
		qlock(&srvstate.lk);
		snprint(buf, sizeof(buf), "model %s\narch %s\nsessions %d\nmaxseq %ud\nmtp %d\n",
			config.model,
			srvstate.model.arch == ACHONK ? "chonk" : srvstate.model.arch == AQWEN4 ? "qwen4" : "xformer",
			srvstate.nsessions, srvstate.model.maxseq, mtpk >= 0 ? mtpk : 7);
		qunlock(&srvstate.lk);
		readstr(r, buf);
		respond(r, nil);
		break;
	case Qrootmetrics:
		fsreadrootmetrics(r);
		break;
	case Qmetricscsv:
		fsreadrootmetricscsv(r);
		break;
	case Qrootlastmetrics:
		qlock(&srvstate.lk);
		mcopy = srvstate.lastmetrics != nil ? strdup(srvstate.lastmetrics) : nil;
		qunlock(&srvstate.lk);
		readstr(r, mcopy != nil ? mcopy : "");
		free(mcopy);
		respond(r, nil);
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
		st = s->closing ? "closing" : (s->generating ? (s->prefill ? "prefill" : "decode") : (s->pending ? "pending" : "idle"));
		sp = s->session.config.sysprompt != nil ? s->session.config.sysprompt : "(none)";
		snprint(buf, sizeof(buf),
			"id %d\nmodel %s\nstate %s\npos %ud/%ud\nmaxctx %d\nmaxsteps %d\nmtp %d\n"
			"temp %.4f\ntopp %.4f\ntopk %d\nreppen %.4f\nthink %d\n"
			"turn %d\nthinktokens %ud\noutputtokens %ud\ncached %lld\nprefix %016llux%016llux\nsysprompt %s\n",
			s->id, config.model, st, s->session.pos, (u32int)s->session.maxseq,
			s->session.maxseq, s->session.config.maxsteps, s->session.mtp_k,
			s->session.config.°, s->session.config.topp, s->session.config.topk,
			s->session.config.reppen, !s->session.config.nothink, s->turn, s->thinktokens, s->outputtokens, s->pos0, s->turnh1, s->turnh2,
			sp);
		qunlock(&srvstate.lk);
		readstr(r, buf);
		respond(r, nil);
		break;
	case Qmetrics:
		s = ft->sess;
		qlock(&srvstate.lk);
		mcopy = s->metricsbuf != nil ? strdup(s->metricsbuf) : nil;
		qunlock(&srvstate.lk);
		readstr(r, mcopy != nil ? mcopy : "");
		free(mcopy);
		respond(r, nil);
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

enum {
	CTL_LOCK = 1,
	CTL_IDLE = 2,
};

typedef struct CtlCmd CtlCmd;
struct CtlCmd {
	char *name;
	int flags;
	int minargs;
	char *usage;
	char* (*fn)(Session*, Cmdbuf*, int*);
};

static void
resetsessionstate(Session *s)
{
	aisessionreset(&s->session);
	s->first = 1;
	s->turn = 0;
	s->turnh1 = 0;
	s->turnh2 = 0;
	s->savepending = 0;
	s->pos0 = 0;
	s->thinktokens = 0;
	s->outputtokens = 0;
	freehist(s);
	free(s->metricsbuf);
	s->metricsbuf = nil;
	free(s->lastturnsnap);
	s->lastturnsnap = nil;
}

static void
resetsession(Session *s)
{
	resetsessionstate(s);
	s->resplen = 0;
	s->done = 1;
}

static char*
ctlreset(Session *s, Cmdbuf *cb, int *doclose)
{
	USED(cb);
	USED(doclose);
	resetsession(s);
	return nil;
}

static char*
ctlstop(Session *s, Cmdbuf *cb, int *doclose)
{
	USED(cb);
	USED(doclose);
	s->stop = 1;
	s->session.abort = 1;
	return nil;
}

static char*
ctlmaxsteps(Session *s, Cmdbuf *cb, int *doclose)
{
	USED(doclose);
	s->session.config.maxsteps = atoi(cb->f[1]);
	return nil;
}

static char*
ctlmtp(Session *s, Cmdbuf *cb, int *doclose)
{
	int n = atoi(cb->f[1]);

	USED(doclose);
	if(n < 0 || n > MTP_MAX_DRAFT)
		return "mtp out of range";
	if(s->session.mtp_k == 0 && n > 0 && s->session.pos > 0)
		return "mtp cannot be enabled after prefill";
	s->session.mtp_k = n;
	return nil;
}

static char*
ctlsysprompt(Session *s, Cmdbuf *cb, int *doclose)
{
	USED(doclose);
	/* CTL_IDLE: turnprefill reads config.sysprompt without srvstate.lk,
	 * so the free/swap must not race a running turn — the same idle
	 * check the Qsysprompt write path already applies. */
	free(s->session.config.sysprompt);
	s->session.config.sysprompt = strdup(cb->f[1]);
	return nil;
}

static char*
ctlthink(Session *s, Cmdbuf *cb, int *doclose)
{
	USED(doclose);
	s->session.config.nothink = (atoi(cb->f[1]) == 0);
	return nil;
}

static char*
ctleffort(Session *s, Cmdbuf *cb, int *doclose)
{
	static struct { char *name; int val; } tbl[] = {
		{ "default", 0 },
		{ "low",     1 },
		{ "high",    2 },
		{ "max",     3 },
	};
	int i;

	USED(doclose);
	for(i = 0; i < nelem(tbl); i++){
		if(cistrcmp(cb->f[1], tbl[i].name) == 0){
			s->session.config.effort = tbl[i].val;
			return nil;
		}
	}
	return "usage: effort default|low|high|max";
}

static char*
ctlphasesplit(Session *s, Cmdbuf *cb, int *doclose)
{
	USED(doclose);
	s->session.config.phasesplit = (atoi(cb->f[1]) != 0);
	return nil;
}

static char*
ctltemp(Session *s, Cmdbuf *cb, int *doclose)
{
	float t = (float)atof(cb->f[1]);

	USED(doclose);
	if(t < 0.0f)
		return "temp must be >= 0";
	s->session.config.° = t;
	return nil;
}

static char*
ctltopp(Session *s, Cmdbuf *cb, int *doclose)
{
	float f = (float)atof(cb->f[1]);

	USED(doclose);
	if(f <= 0.0f || f > 1.0f)
		return "topp must be in (0, 1]";
	s->session.config.topp = f;
	return nil;
}

static char*
ctltopk(Session *s, Cmdbuf *cb, int *doclose)
{
	int k = atoi(cb->f[1]);

	USED(doclose);
	if(k < 1)
		return "topk must be >= 1";
	s->session.config.topk = k;
	return nil;
}

static char*
ctlreppen(Session *s, Cmdbuf *cb, int *doclose)
{
	float f = (float)atof(cb->f[1]);

	USED(doclose);
	if(f < 1.0f)
		return "reppen must be >= 1";
	s->session.config.reppen = f;
	return nil;
}

static char*
ctlprefix(Session *s, Cmdbuf *cb, int *doclose)
{
	u64int h1, h2;

	USED(doclose);
	if(strlen(cb->f[1]) != 32 || parsehex64(cb->f[1], &h1) < 0 || parsehex64(cb->f[1] + 16, &h2) < 0)
		return "usage: prefix 32hexchars";
	/* dispatch holds srvstate.lk for the whole handler and CTL_IDLE has
	 * already rejected closing/busy sessions, so the load cannot race a
	 * prompt write starting a turn underneath it */
	if(prefixloadhash(&s->session, h1, h2, nil, 0) <= 0)
		return "prefix not found";
	s->first = 0;
	s->turnh1 = h1;
	s->turnh2 = h2;
	s->savepending = 0;
	fprint(2, "aifs: prefix cache hit (%ud tokens)\n", s->session.pos);
	return nil;
}

static char*
ctlmaxctx(Session *s, Cmdbuf *cb, int *doclose)
{
	int n;

	USED(doclose);
	/* gpusessid is allocated at clone time, not generation start, and the
	 * dispatch layer already rejects busy sessions (CTL_IDLE); the only
	 * in-handler signal that KV content exists is pos. */
	if(s->session.pos > 0)
		return "cannot change maxctx after generation started";
	n = atoi(cb->f[1]);
	if(n <= 0)
		return "maxctx must be > 0";
	if(n > (int)srvstate.model.maxseq)
		n = (int)srvstate.model.maxseq;
	s->session.maxseq = n;
	return nil;
}

static char*
ctlclose(Session *s, Cmdbuf *cb, int *doclose)
{
	USED(s);
	USED(cb);
	*doclose = 1;
	return nil;
}

static CtlCmd ctlcmds[] = {
	{ "reset",     CTL_LOCK|CTL_IDLE, 1, nil,                    ctlreset },
	{ "stop",      CTL_LOCK,          1, nil,                    ctlstop },
	{ "maxsteps",  CTL_LOCK,          2, "usage: maxsteps n",    ctlmaxsteps },
	{ "maxctx",    CTL_LOCK|CTL_IDLE, 2, "usage: maxctx n",      ctlmaxctx },
	{ "mtp",       CTL_LOCK|CTL_IDLE, 2, "usage: mtp k",         ctlmtp },
	{ "sysprompt", CTL_LOCK|CTL_IDLE, 2, "usage: sysprompt text", ctlsysprompt },
	{ "think",     CTL_LOCK,          2, "usage: think 0|1",     ctlthink },
	{ "effort",    CTL_LOCK|CTL_IDLE, 2, "usage: effort default|low|high|max", ctleffort },
	{ "phasesplit", CTL_LOCK,         2, "usage: phasesplit 0|1", ctlphasesplit },
	{ "temp",      CTL_LOCK,          2, "usage: temp f",        ctltemp },
	{ "topp",      CTL_LOCK,          2, "usage: topp f",        ctltopp },
	{ "topk",      CTL_LOCK,          2, "usage: topk n",        ctltopk },
	{ "reppen",    CTL_LOCK,          2, "usage: reppen f",      ctlreppen },
	{ "prefix",    CTL_LOCK|CTL_IDLE, 2, "usage: prefix 32hexchars", ctlprefix },
	{ "close",     0,                 1, nil,                    ctlclose },
	{ "destroy",   0,                 1, nil,                    ctlclose },
};

static char*
handlectl(Session *s, char *data, long count)
{
	Cmdbuf *cb;
	CtlCmd *c;
	char *err = "unknown ctl command";
	int i, doclose = 0;

	cb = parsecmd(data, count);
	if(cb->nf == 0){
		free(cb);
		return nil;
	}
	for(i = 0; i < nelem(ctlcmds); i++){
		c = &ctlcmds[i];
		if(strcmp(cb->f[0], c->name) != 0)
			continue;
		if(cb->nf < c->minargs){
			err = c->usage;
			break;
		}
		if(c->flags & CTL_LOCK){
			qlock(&srvstate.lk);
			if(c->flags & CTL_IDLE)
				waitsaving(s);
			if((c->flags & CTL_IDLE) && s->closing)
				err = "session closed";
			else if((c->flags & CTL_IDLE) && (s->generating || s->pending || s->npromptfids > 0))
				err = "session busy";
			else
				err = c->fn(s, cb, &doclose);
			qunlock(&srvstate.lk);
		} else {
			err = c->fn(s, cb, &doclose);
		}
		break;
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
	long n;
	char *err;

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
	case Qhistory:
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
		strbufappend(&pf->buf, &pf->len, &pf->cap, r->ifcall.data, n, 1024, 1);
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

	if(ft != nil && ft->kind == Qhistory){
		qlock(&srvstate.lk);
		if(!s->closing && !s->generating && !s->pending && pf->len > 0)
			appendhist(s, pf->buf);
		qunlock(&srvstate.lk);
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
	if(ft->kind == Qprompt)
		s->npromptfids--;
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

static void
fsremove(Req *r)
{
	respond(r, "permission denied");
}

static Srv aisrvtmpl = {
	.start = fsstart,
	.end = fsend,
	.open = fsopen,
	.read = fsread,
	.write = fswrite,
	.flush = fsflush,
	.remove = fsremove,
	.destroyfid = fsdestroyfid,
};
static Srv aisrv;

#ifdef PLAN9PORT
static void
srvproc(void *arg)
{
	Srv *s = arg;
	Session **list;
	Session *s2;
	int n, i;

	srv(s);
	close(s->infd);
	/* The connection is gone. The bridge only tells us to close a session
	 * when it evicts it gracefully; on exit or crash it sends nothing, so
	 * without this the session and its KV cache leak. Collect the owned
	 * sessions under the lock, taking a ref on each, then close them
	 * outside it: closesession re-locks and unlinks via freesession, so
	 * closing while iterating would corrupt the list, and without the
	 * ref a racing ctl close or eviction could free a session while we
	 * still hold the pointer. */
	n = 0;
	qlock(&srvstate.lk);
	for(s2 = srvstate.sessions; s2 != nil; s2 = s2->next)
		if(s2->owner == s)
			n++;
	list = nil;
	if(n > 0){
		list = emalloc9p(n * sizeof(Session*));
		i = 0;
		for(s2 = srvstate.sessions; s2 != nil; s2 = s2->next)
			if(s2->owner == s){
				list[i++] = s2;
				s2->ref++;
			}
	}
	qunlock(&srvstate.lk);
	for(i = 0; i < n; i++){
		/* Clear owner first: closesession may not free the session yet (the
		 * worker can hold a ref), and a lingering session must never match a
		 * future Srv that reuses this one's address. Drop the collection
		 * ref last: closesession may already have dropped every other one. */
		list[i]->owner = nil;
		closesession(list[i]);
		qlock(&srvstate.lk);
		decrefsess(list[i]);
		qunlock(&srvstate.lk);
	}
	free(list);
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
		*ns = aisrvtmpl;
		ns->tree = aisrv.tree;
		ns->infd = dfd;
		ns->outfd = dfd;
		proccreate(srvproc, ns, 64*1024);
	}
}
#endif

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

/* Caller holds srvstate.lk. Takes ownership of line. Overwrites the head
 * slot: a free slot before the ring fills, the oldest line after. */
static void
metricscsvappend(char *line)
{
	int idx;

	if(line == nil)
		return;
	idx = srvstate.metricscsvhead;
	free(srvstate.metricscsvlog[idx]);
	srvstate.metricscsvlog[idx] = line;
	srvstate.metricscsvhead = (idx + 1) % METRICSLOG;
	if(srvstate.metricscsvcount < METRICSLOG)
		srvstate.metricscsvcount++;
}

typedef struct ActiveTurn ActiveTurn;
struct ActiveTurn {
	Session *s;
	char *pbuf;
	u32int *gentokens;
	u32int *pftoks;
	int pfntok;
	int pfoff;
	int pfsysend;
	int pfcachehit;
	u64int sysh1;
	u64int sysh2;
	vlong tstart;
	vlong lasttokns;
	vlong tprefill;
	vlong pos0;
	vlong nprefill;
	vlong ngen;
	int maxs;
	int thinkphase;
	int thinktokens;
	int outputtokens;
	/* Batch membership stamped by scheddecodetick at the tick that produced
	 * this turn's tokens; pool.batchn is reset to 0 by aiforwardbatch before
	 * turnfinish runs, so it cannot be read there. */
	int batchn;
	int batchsids[MAXBATCH];
	char *pmbuf;
	int plen;
	int inprefill;
	/* Per-turn metrics baseline slot; -1 until turnbegin acquires
	 * it. memset would leave 0, a valid slot, so an unheld turn must never
	 * release one. */
	int baseslot;
};

/* Turn-end snapshots run in a dedicated background proc so disk I/O and
 * GPU readback never stall active decode sessions, and closed sessions in
 * the queue are reaped immediately without waiting for nactive == 0. */
enum { SAVEQUEUECAP = 64 };
static Session *savequeue[SAVEQUEUECAP];
static int saveqhead, saveqcount;

static void
savequeueaddlocked(Session *s)
{
	if(s->closing)
		return;
	s->saveh1 = s->turnh1;
	s->saveh2 = s->turnh2;
	if(s->inqueue){
		s->savepending = 1;
	}else if(saveqcount < SAVEQUEUECAP){
		s->inqueue = 1;
		s->savepending = 1;
		s->ref++;
		savequeue[(saveqhead + saveqcount) % SAVEQUEUECAP] = s;
		saveqcount++;
		rwakeup(&srvstate.saveqrendez);
	}else
		fprint(2, "aifs: save queue full (%d), dropping snapshot for id %d\n",
			saveqcount, s->id);
}

static void
saveproc(void *arg)
{
	USED(arg);
	for(;;){
		Session *s;
		u64int h1, h2;
		char *snappath, *oldsnap = nil;

		qlock(&srvstate.lk);
		while(saveqcount == 0)
			rsleep(&srvstate.saveqrendez);
		s = savequeue[saveqhead];
		saveqhead = (saveqhead + 1) % SAVEQUEUECAP;
		saveqcount--;
		s->inqueue = 0;
		/* Only skip if closed or already generating the next turn;
		 * npromptfids > 0 or pending have not mutated s->session yet. */
		if(!s->savepending || s->closing || s->generating){
			s->savepending = 0;
			decrefsess(s);
			qunlock(&srvstate.lk);
			continue;
		}
		s->savepending = 0;
		s->saving = 1;
		h1 = s->saveh1;
		h2 = s->saveh2;
		qunlock(&srvstate.lk);

		snappath = prefixsavehash(&s->session, h1, h2, nil, 0);

		qlock(&srvstate.lk);
		if(snappath != nil){
			if(s->lastturnsnap != nil && strcmp(s->lastturnsnap, snappath) != 0)
				oldsnap = s->lastturnsnap;
			else
				free(s->lastturnsnap);
			s->lastturnsnap = snappath;
		}
		s->saving = 0;
#ifdef USE_GPU
		if(s->closing && !s->generating && s->session.gpusessid > 0 && srvstate.model.arch != ACHONK){
			gpusessionfree(s->session.gpusessid);
			s->session.gpusessid = 0;
		}
#endif
		rwakeupall(&srvstate.saverendez);
		decrefsess(s);
		qunlock(&srvstate.lk);

		if(oldsnap != nil){
			fprint(2, "aifs: dropping superseded turn snapshot %s\n", oldsnap);
			remove(oldsnap);
			free(oldsnap);
		}
	}
}

static void
turnabortprefill(ActiveTurn *at, int ret)
{
	Session *s = at->s;

	qlock(&srvstate.lk);
	if(ret != PREFILLABORT){
		/* chunks written before the failure leave partial KV and
		 * recurrent state behind pos0; reset to stay consistent */
		if(s->session.pos > at->pos0)
			resetsession(s);
		respappend(s, "error: prefill failed\n", 22);
	} else {
		/* chunks before the abort already wrote KV and the recurrent
		 * state; only a full reset keeps the session consistent */
		resetsession(s);
		fprint(2, "aifs: prefill aborted; session reset\n");
	}
	s->prefill = 0;
	s->done = 1;
	s->generating = 0;
	drainwaiters(s);
#ifdef USE_GPU
	if(s->session.gpusessid > 0 && srvstate.model.arch != ACHONK)
		gpusessionpin(s->session.gpusessid, 0);
#endif
	decrefsess(s);
	qunlock(&srvstate.lk);

	/* A mid-prefill abort of a started turn (turnprefillstep) holds a
	 * slot; drop(-1) on a failed turnbegin is a no-op. */
	metricsbaselinedrop(at->baseslot);
	free(at->pftoks);
	free(at->gentokens);
	free(at->pmbuf);
	free(at->pbuf);
	memset(at, 0, sizeof(*at));
}

static int
turnbegin(ActiveTurn *at, Session *s, char *pbuf)
{
	char *sys = nil;
	char **roles = nil, **texts = nil;
	ulong syslen;
	int hit = 0, nhist = 0, ntok, i, stopnow;

	memset(at, 0, sizeof(*at));
	at->baseslot = -1;
	at->s = s;
	at->pbuf = pbuf;
	at->tstart = nsec();
	at->lasttokns = at->tstart;
	at->pos0 = (vlong)s->session.pos;

	qlock(&srvstate.lk);
	stopnow = s->stop || s->closing || s->session.abort;
	qunlock(&srvstate.lk);
	if(stopnow){
		turnabortprefill(at, PREFILLABORT);
		return -1;
	}

	if(s->first){
		sys = s->session.config.sysprompt;
		syslen = sys != nil ? strlen(sys) : 0;
		prefixhash(s->session.ai, config.model, sys != nil ? sys : "", syslen, &s->turnh1, &s->turnh2);
		at->sysh1 = s->turnh1;
		at->sysh2 = s->turnh2;
		if(sys != nil && sys[0] != '\0'){
			hit = prefixload(&s->session, sys);
			if(hit > 0){
				at->pfcachehit = 1;
				at->pos0 = (vlong)s->session.pos;
				fprint(2, "aifs: prefix cache hit (%ud tokens)\n", s->session.pos);
				sys = nil;
			}
		}
	}

	if(s->nhist > 0){
		nhist = s->nhist;
		roles = malloc(nhist * sizeof(char*));
		texts = malloc(nhist * sizeof(char*));
		if(roles == nil || texts == nil){
			free(roles);
			free(texts);
			freehist(s);
			turnabortprefill(at, -1);
			return -1;
		}
		for(i = 0; i < nhist; i++){
			roles[i] = s->hist[i].role;
			texts[i] = s->hist[i].text;
			prefixhashbytes(&s->turnh1, &s->turnh2, strcmp(roles[i], "user") == 0 ? "\x01" : "\x02", 1);
			prefixhashbytes(&s->turnh1, &s->turnh2, texts[i], strlen(texts[i]));
		}
	}

	ntok = aichatpackturn(&s->session, sys, roles, texts, nhist, pbuf, !s->first, &at->pftoks, &at->pfsysend);
	if(getenv("AIFS_DUMPTOK") != nil && ntok > 0){
		int k;
		fprint(2, "aifs: packturn ntok=%d sysend=%d nhist=%d pos=%ud usertext=%s\n", ntok, at->pfsysend, nhist, s->session.pos, pbuf);
		for(k = 0; k < ntok; k++)
			if(k < 6 || k + 12 >= ntok || (at->pfsysend > 0 && k + 4 >= at->pfsysend && k <= at->pfsysend + 4))
				fprint(2, "  [%d]=%ud\n", k, at->pftoks[k]);
	}
	free(roles);
	free(texts);
	if(nhist > 0)
		freehist(s);
	qlock(&srvstate.lk);
	stopnow = s->stop || s->closing || s->session.abort;
	qunlock(&srvstate.lk);
	if(stopnow){
		turnabortprefill(at, PREFILLABORT);
		return -1;
	}
	if(ntok <= 0 || (vlong)s->session.pos + ntok > s->session.maxseq){
		if(ntok > 0)
			fprint(2, "aifs: prefill rejected: pos %ud + %d tokens would exceed maxseq %d\n",
				s->session.pos, ntok, s->session.maxseq);
		turnabortprefill(at, -1);
		return -1;
	}

	at->gentokens = mallocz((vlong)s->session.maxseq * sizeof(u32int), 0);
	at->pfntok = ntok;
	at->pfoff = 0;
	at->inprefill = 1;
	/* Acquire only on the success path: the failure returns
	 * above route through turnabortprefill and must never touch the pool.
	 * An exhausted pool degrades to -1 and the formatters fall back to
	 * raw counters, the legacy readout shape. */
	at->baseslot = metricsbaselineacquire();
	metricsbaselinetake(at->baseslot);
	return 0;
}

/* interleave: this chunk runs because a decoder hit the prefill SLO guard;
 * pool.prefillinterleave caps the MoE promote burst so the gpulock-held DMA
 * upload cannot stall the decode tick that follows the chunk. */
static int
turnprefillstep(ActiveTurn *at, int hasdecoders, int interleave)
{
	Session *s = at->s;
	int stopnow, maxchunk, chunk;

	qlock(&srvstate.lk);
	stopnow = s->stop || s->closing || s->session.abort;
	qunlock(&srvstate.lk);
	if(stopnow){
		turnabortprefill(at, PREFILLABORT);
		return -1;
	}

	maxchunk = PREFILL_CHUNK;
#ifdef USE_GPU
	if(s->session.ai->arch == ACHONK && usegpu){
		char *pe = getenv("AIGPU_PFB");
		maxchunk = 2048;
		if(pe != nil && atoi(pe) >= 256)
			maxchunk = atoi(pe);
		if(maxchunk > 8192)
			maxchunk = 8192;
	} else if(at->pfoff == 0 && at->pfntok > PREFILLCOLDCHUNK && gpumoecachecold())
		maxchunk = PREFILLCOLDCHUNK;
#endif
	chunk = at->pfntok - at->pfoff;
	if(at->pfsysend > 0 && at->pfoff < at->pfsysend && at->pfoff + chunk > at->pfsysend)
		chunk = at->pfsysend - at->pfoff;
	if(chunk > maxchunk)
		chunk = maxchunk;
	/* SLO guard: cap the quantum so a starved decoder resumes after one
	 * PREFILLINTERLEAVE chunk (~0.6s at 109 tok/s) instead of a full
	 * PREFILL_CHUNK (~9.4s, 19x the 500ms threshold). */
	if(interleave && chunk > PREFILLINTERLEAVE)
		chunk = PREFILLINTERLEAVE;

	pool.prefillinterleave = interleave;
	pool.prefillmore = (at->pfoff + chunk < at->pfntok);
	if(aiprefillchunk(&s->session, at->pftoks + at->pfoff, chunk) < 0){
		pool.prefillmore = 0;
		turnabortprefill(at, -1);
		return -1;
	}
	pool.prefillmore = 0;
	at->pfoff += chunk;
	if(at->pfsysend > 0 && at->pfoff == at->pfsysend){
		prefixsave(&s->session, s->session.config.sysprompt);
		at->pfsysend = 0;
	}
	if(at->pfoff < at->pfntok)
		return 0;

	/* Prefill complete: sample the first pending token before any other session
	 * can overwrite the shared scratch logits buffer. */
	aisamplepending(&s->session);
	at->lasttokns = nsec();
	free(at->pftoks);
	at->pftoks = nil;
	at->tprefill = nsec();
	at->nprefill = (vlong)s->session.pos - at->pos0;
	s->pos0 = at->pos0;
	if(at->nprefill > 0){
		at->pmbuf = malloc(METRICSCAP / 2);
		if(at->pmbuf != nil)
			at->plen = metricsformatprefill(at->pmbuf, METRICSCAP / 2, &srvstate.model,
				at->nprefill, at->tstart, at->tprefill, at->pfcachehit, at->baseslot);
	}
	if(!hasdecoders){
		metricsreset();
		/* Rebaseline: the single-session text dump stays
		 * decode-window-only, byte-identical to the old zero point. */
		metricsbaselinetake(at->baseslot);
	}
	metricsresetmtp(&s->session);

	s->first = 0;
	s->turn++;
	at->maxs = s->session.config.maxsteps;
	if(at->maxs <= 0 || at->maxs > s->session.maxseq)
		at->maxs = s->session.maxseq;
	/* aichatpackturn() prefills <think>\n when thinking is enabled on models
	 * with a thinkstart token, so decode starts inside the think phase.
	 * Boundary tokens flip thinkphase without being counted. */
	at->thinkphase = (!s->session.config.nothink
		&& srvstate.model.thinkstart > 0
		&& srvstate.model.thinkstart < srvstate.model.nvocab);
	at->inprefill = 0;

	qlock(&srvstate.lk);
	s->prefill = 0;
	qunlock(&srvstate.lk);
	return 0;
}

static int
turnemittok(ActiveTurn *at, vlong tok)
{
	Session *s = at->s;
	char *str;

	if(tok < 0)
		return 1;
	if((u32int)tok == srvstate.model.eos || (u32int)tok == srvstate.model.imend)
		return 1;

	if(at->gentokens != nil && at->ngen < s->session.maxseq)
		at->gentokens[at->ngen] = (u32int)tok;
	at->lasttokns = nsec();
	at->ngen++;
	/* Emit structural boundary tokens as private-use sentinels instead of
	 * decoded text: U+E000 thinkend, U+E001 thinkstart, and (for ACHONK
	 * outside think phase) U+E002 [TOOL_CALLS], U+E003 [ARGS]. Literal tag
	 * text is ambiguous because the model can quote it while reasoning. */
	if((u32int)tok == srvstate.model.thinkend && srvstate.model.thinkend > 0){
		str = "\xEE\x80\x80";
		at->thinkphase = 0;
	} else if((u32int)tok == srvstate.model.thinkstart && srvstate.model.thinkstart > 0){
		str = "\xEE\x80\x81";
		at->thinkphase = 1;
	} else if(srvstate.model.arch == ACHONK && !at->thinkphase && (u32int)tok == 9){
		str = "\xEE\x80\x82";
	} else if(srvstate.model.arch == ACHONK && !at->thinkphase && (u32int)tok == 32){
		str = "\xEE\x80\x83";
	} else {
		str = aidecode(&srvstate.model, (u32int)tok);
		if(at->thinkphase)
			at->thinktokens++;
		else
			at->outputtokens++;
	}
	if(str != nil && str[0] != '\0'){
		qlock(&srvstate.lk);
		respappend(s, str, strlen(str));
		drainwaiters(s);
		qunlock(&srvstate.lk);
	}
	if(at->ngen >= at->maxs || s->session.pos >= s->session.maxseq)
		return 1;
	return 0;
}

static void
turnfinish(ActiveTurn *at)
{
	Session *s = at->s;
	vlong tend = nsec();
	char *mbuf, *mline, *cbuf;
	int stopnow;

	mbuf = malloc(METRICSCAP);
	if(mbuf != nil){
		if(at->pmbuf != nil && at->plen > 0){
			memmove(mbuf, at->pmbuf, at->plen);
			metricsformat(mbuf + at->plen, METRICSCAP - at->plen, &srvstate.model, &s->session,
				at->nprefill, at->ngen, at->tstart, at->tprefill, tend, at->pfcachehit, at->baseslot);
		} else {
			metricsformat(mbuf, METRICSCAP, &srvstate.model, &s->session,
				at->nprefill, at->ngen, at->tstart, at->tprefill, tend, at->pfcachehit, at->baseslot);
		}
	}
	free(at->pmbuf);
	at->pmbuf = nil;
	mline = malloc(512);
	if(mline != nil)
		metricsformatline(mline, 512, s->id, s->turn, tend, &srvstate.model, &s->session,
			at->nprefill, at->ngen, at->tstart, at->tprefill, tend, at->pfcachehit, at->baseslot);
	/* Before metricsresetmtp: the row carries this turn's mtp_drafted /
	 * mtp_accepted, which the reset zeroes. */
	cbuf = malloc(1024);
	if(cbuf != nil)
		metricscsvformatline(cbuf, 1024, s->id, s->turn, tend, &srvstate.model, &s->session,
			at->nprefill, at->ngen, at->tstart, at->tprefill, tend, at->pfcachehit,
			at->batchn, at->batchsids, at->baseslot);
	metricsbaselinedrop(at->baseslot);
	metricsresetmtp(&s->session);

	qlock(&srvstate.lk);
	s->thinktokens = at->thinktokens;
	s->outputtokens = at->outputtokens;
	if(mbuf != nil){
		free(s->metricsbuf);
		s->metricsbuf = mbuf;
		free(srvstate.lastmetrics);
		srvstate.lastmetrics = strdup(mbuf);
	}
	if(mline != nil)
		metricslogappend(mline);
	metricscsvappend(cbuf);
	respappend(s, "\n", 1);
	stopnow = s->closing || s->stop;
	qunlock(&srvstate.lk);

	if(!stopnow){
		char *str;
		int i;
		if(at->gentokens != nil){
			prefixhashbytes(&s->turnh1, &s->turnh2, "\x01", 1);
			prefixhashbytes(&s->turnh1, &s->turnh2, at->pbuf, strlen(at->pbuf));
			prefixhashbytes(&s->turnh1, &s->turnh2, "\x02", 1);
			for(i = 0; i < (int)at->ngen; i++){
				str = aidecode(s->session.ai, at->gentokens[i]);
				if(str != nil && str[0] != '\0')
					prefixhashbytes(&s->turnh1, &s->turnh2, str, strlen(str));
			}
		}
	}

#ifdef USE_GPU
	if(s->session.gpusessid > 0 && srvstate.model.arch != ACHONK)
		gpusessionpin(s->session.gpusessid, 0);
#endif
	qlock(&srvstate.lk);
	s->lastactive = nsec();
	s->done = 1;
	s->generating = 0;
	/* Enqueue before drainwaiters under the same lock so saveproc wakes
	 * with generating==0 before the client can race ahead on EOF. */
	if(!stopnow && at->gentokens != nil)
		savequeueaddlocked(s);
	drainwaiters(s);
#ifdef USE_GPU
	if(s->closing && !s->saving && s->session.gpusessid > 0 && srvstate.model.arch != ACHONK){
		gpusessionfree(s->session.gpusessid);
		s->session.gpusessid = 0;
	}
#endif
	decrefsess(s);
	qunlock(&srvstate.lk);

	free(at->pftoks);
	free(at->gentokens);
	free(at->pbuf);
	memset(at, 0, sizeof(*at));
}

static void
turnfailbatch(ActiveTurn *at)
{
	Session *s = at->s;
	int sid = s->id;

	/* Decode failed: the GPU forward may have already folded tokens into KV and
	 * recurrent state while host pos never advanced. Reset session state without
	 * zeroing resplen so the client's 9P reader at its current offset actually
	 * receives the error marker instead of silent EOF. */
	qlock(&srvstate.lk);
	resetsessionstate(s);
	if(s->resplen > 0)
		respappend(s, "\nerror: decode failed\n", 22);
	else
		respappend(s, "error: decode failed\n", 21);
	s->done = 1;
	s->generating = 0;
	drainwaiters(s);
#ifdef USE_GPU
	if(s->session.gpusessid > 0 && srvstate.model.arch != ACHONK)
		gpusessionpin(s->session.gpusessid, 0);
#endif
	decrefsess(s);
	qunlock(&srvstate.lk);
	fprint(2, "aifs: decode failed; session %d reset\n", sid);

	metricsbaselinedrop(at->baseslot);
	free(at->pftoks);
	free(at->gentokens);
	free(at->pmbuf);
	free(at->pbuf);
	memset(at, 0, sizeof(*at));
}

static void
schedcompact(ActiveTurn *slots, int *nactive)
{
	int i, w = 0;

	for(i = 0; i < *nactive; i++){
		if(slots[i].s != nil){
			if(w != i)
				slots[w] = slots[i];
			w++;
		}
	}
	*nactive = w;
}

static void
schedadmit(ActiveTurn *slots, int *nactive, int maxslots)
{
	Session *s;
	char *pbuf;
	int hadactive = (*nactive > 0);

	while(*nactive < maxslots){
		qlock(&srvstate.lk);
		if(srvstate.workhead == nil){
			qunlock(&srvstate.lk);
			break;
		}
		s = srvstate.workhead;
		/* Coalesce duplicate sysprompt prefix misses: wait for the active
		 * prefill to save the snapshot instead of running N duplicate prefills. */
		if(s->first && !s->closing && !s->stop && !s->session.abort &&
		   s->session.config.sysprompt != nil && s->session.config.sysprompt[0] != '\0'){
			u64int h1, h2;
			int i, dup = 0;
			prefixhash(s->session.ai, config.model, s->session.config.sysprompt,
				strlen(s->session.config.sysprompt), &h1, &h2);
			for(i = 0; i < *nactive; i++){
				if(slots[i].inprefill && slots[i].pfsysend > 0 &&
				   slots[i].sysh1 == h1 && slots[i].sysh2 == h2){
					dup = 1;
					break;
				}
			}
			if(dup){
				qunlock(&srvstate.lk);
				break;
			}
		}
		srvstate.workhead = s->wnext;
		if(srvstate.workhead == nil)
			srvstate.worktail = nil;
		s->wnext = nil;

		pbuf = s->promptbuf;
		s->promptbuf = nil;
		s->pending = 0;
		if(s->closing || s->stop || s->session.abort){
			s->stop = 0;
			s->session.abort = 0;
			s->done = 1;
			drainwaiters(s);
			qunlock(&srvstate.lk);
			free(pbuf);
			continue;
		}
		waitsaving(s);
		s->savepending = 0;
		s->ref++;
		s->generating = 1;
		s->prefill = 1;
		qunlock(&srvstate.lk);

		if(!hadactive){
			metricsresetprefill();
			hadactive = 1;
		}
		if(turnbegin(&slots[*nactive], s, pbuf) == 0){
#ifdef USE_GPU
			if(s->session.gpusessid > 0 && srvstate.model.arch != ACHONK)
				gpusessionpin(s->session.gpusessid, 1);
#endif
			(*nactive)++;
		}
	}
}

static void
scheddecodetick(ActiveTurn *slots, int *nactive)
{
	ActiveTurn *dec[MAXBATCH], *bat[MAXBATCH];
	AISession *bsess[MAXBATCH];
	vlong btoks[MAXBATCH];
	int i, j, ndec = 0, nbat = 0, stopnow;

	for(i = 0; i < *nactive; i++){
		if(slots[i].s == nil || slots[i].inprefill)
			continue;
		qlock(&srvstate.lk);
		stopnow = slots[i].s->stop || slots[i].s->closing;
		qunlock(&srvstate.lk);
		if(stopnow){
			turnfinish(&slots[i]);
			continue;
		}
		dec[ndec++] = &slots[i];
	}
	if(ndec == 0){
		schedcompact(slots, nactive);
		return;
	}
	if(ndec == 1){
		vlong tok = aistep(&dec[0]->s->session);
		dec[0]->batchn = 1;
		dec[0]->batchsids[0] = dec[0]->s->id;
		if(tok < 0)
			turnfailbatch(dec[0]);
		else if(turnemittok(dec[0], tok))
			turnfinish(dec[0]);
		schedcompact(slots, nactive);
		return;
	}

	/* B >= 2: drain any queued speculative tokens first so all surviving
	 * sessions enter aistepbatch() in lockstep. */
	for(i = 0; i < ndec; i++){
		AISession *as = &dec[i]->s->session;
		int done = 0;
		while(as->mtp_qhead < as->mtp_qtail){
			vlong tok = aistep(as);
			if(turnemittok(dec[i], tok)){
				turnfinish(dec[i]);
				done = 1;
				break;
			}
		}
		if(done)
			continue;
		aisamplepending(as);
		bat[nbat] = dec[i];
		bsess[nbat] = as;
		nbat++;
	}

	if(nbat == 1){
		vlong tok = aistep(bsess[0]);
		bat[0]->batchn = 1;
		bat[0]->batchsids[0] = bat[0]->s->id;
		if(tok < 0)
			turnfailbatch(bat[0]);
		else if(turnemittok(bat[0], tok))
			turnfinish(bat[0]);
	} else if(nbat >= 2){
		for(i = 0; i < nbat; i++){
			bat[i]->batchn = nbat;
			for(j = 0; j < nbat; j++)
				bat[i]->batchsids[j] = bat[j]->s->id;
		}
		if(aistepbatch(bsess, nbat, btoks) < 0){
			/* aistepbatch fills tokout for every member before the forward and
			 * skips eos/imend members out of it, so on failure those entries are
			 * clean and their turn is already done: finish them. Only the members
			 * that rode the failed forward need a reset. Without this split a
			 * co-batched EOS session gets torn down and reported as a decode
			 * failure it never experienced. */
			for(i = 0; i < nbat; i++){
				if((u32int)btoks[i] == srvstate.model.eos || (u32int)btoks[i] == srvstate.model.imend)
					turnfinish(bat[i]);
				else
					turnfailbatch(bat[i]);
			}
		} else {
			for(i = 0; i < nbat; i++){
				AISession *as = bsess[i];
				if(turnemittok(bat[i], btoks[i])){
					turnfinish(bat[i]);
					continue;
				}
				while(as->mtp_qhead < as->mtp_qtail){
					vlong qtok = aistep(as);
					if(turnemittok(bat[i], qtok)){
						turnfinish(bat[i]);
						break;
					}
				}
			}
		}
	}
	schedcompact(slots, nactive);
}

void
threadmain(int argc, char **argv)
{
	vlong tstart, tload, tinit, tpool;
	ActiveTurn slots[MAXBATCH];
	int nactive = 0, maxslots;

	tstart = nsec();
	argparse(argc, argv);
	dispatchinit();
	if(usegpu){
		if(gpu.init == nil)
			sysfatal("GPU offload not compiled in");
		if(gpu.init(v3q4sub2bi8[0], v3log5e8) < 0)
			sysfatal("failed to initialize GPU offload");
	}

	memset(&srvstate, 0, sizeof(srvstate));
	memset(slots, 0, sizeof(slots));
	metricscsvheader(metricshdr, sizeof(metricshdr));
	srvstate.workrendez.l = &srvstate.lk;
	srvstate.saverendez.l = &srvstate.lk;
	srvstate.saveqrendez.l = &srvstate.lk;

	poolinit(config.nthreads);
	tpool = nsec();

	if(aiload(&srvstate.model, config.model, mtpfile) < 0)
		sysfatal("failed to load model %s: %r", config.model);
	srvstate.model.krowb = (config.kvprec == KVBF16) ? 2 * (vlong)srvstate.model.dhead : KVKROWBYTES(srvstate.model.dhead);
	srvstate.model.vrowb = (config.kvprec == KVBF16) ? 2 * (vlong)srvstate.model.dhead : KVVROWBYTES(srvstate.model.dhead);
	if(aipleopen(&srvstate.model, plepath, config.model) < 0)
		sysfatal("failed to open PLE table: %r");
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
	prefixinit(srvstate.scratch.nfull, &srvstate.snap, config.model);
	maxslots = MAXBATCH;

	aisrv = aisrvtmpl;
	aisrv.tree = alloctree(nil, nil, DMDIR|0555, destroyfile);
	closefile(createfile(aisrv.tree->root, "ctl", nil, 0444, newtag(Qrootctl, nil)));
	closefile(createfile(aisrv.tree->root, "metrics", nil, 0444, newtag(Qrootmetrics, nil)));
	closefile(createfile(aisrv.tree->root, "metricscsv", nil, 0444, newtag(Qmetricscsv, nil)));
	closefile(createfile(aisrv.tree->root, "lastmetrics", nil, 0444, newtag(Qrootlastmetrics, nil)));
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

	proccreate(saveproc, nil, 512*1024);

	for(;;){
		int i, ndec = 0, npf = 0, pfidx = -1;

		if(nactive == 0){
			poolsetgenerating(0);
			qlock(&srvstate.lk);
			while(srvstate.workhead == nil)
				rsleep(&srvstate.workrendez);
			qunlock(&srvstate.lk);
			poolsetgenerating(1);
		}
		schedadmit(slots, &nactive, maxslots);
		if(nactive == 0)
			continue;

		for(i = 0; i < nactive; i++){
			if(slots[i].inprefill){
				if(pfidx < 0)
					pfidx = i;
				npf++;
			} else
				ndec++;
		}
		if(npf > 0){
			/* Run pending prefill to completion before resuming decode:
			 * round-robin interleaving kills throughput. Save any decoder's
			 * pending token before prefill overwrites scratch.logits.
			 * SLO guard (pfslo): if a decoder has gone pfslo ms without a
			 * token, run one prefill chunk and then one decode tick instead,
			 * so a single long prefill cannot freeze every decoder for its
			 * whole duration. The guard re-arms per tick: prefill-first
			 * resumes as soon as no decoder is still starving. */
			int starve = 0;
			vlong now = nsec();

			if(pfslo > 0){
				for(i = 0; i < nactive; i++){
					if(!slots[i].inprefill && now - slots[i].lasttokns > (vlong)pfslo * 1000000){
						starve = 1;
						break;
					}
				}
			}
			for(i = 0; i < nactive; i++){
				if(!slots[i].inprefill)
					aisamplepending(&slots[i].s->session);
			}
			if(turnprefillstep(&slots[pfidx], ndec > 0, starve) < 0){
				schedcompact(slots, &nactive);
				continue;
			}
			if(starve)
				scheddecodetick(slots, &nactive);
			continue;
		}
		scheddecodetick(slots, &nactive);
	}

	threadexitsall(nil);
}
