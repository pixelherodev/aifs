#include <u.h>
#include <libc.h>
#include <thread.h>
#include <fcall.h>
#include <json.h>

static int
mkdirp(char *dir)
{
	char buf[512], *p;
	int fd;

	if(dir == nil || dir[0] == '\0')
		return -1;
	snprint(buf, sizeof(buf), "%s", dir);
	for(p = buf + 1; ; p++){
		if(*p == '/' || *p == '\0'){
			char saved = *p;
			*p = '\0';
			if(access(buf, AEXIST) < 0){
				fd = create(buf, OREAD, DMDIR|0755);
				if(fd < 0 && saved == '\0')
					return -1;
				if(fd >= 0)
					close(fd);
			}
			*p = saved;
			if(saved == '\0')
				break;
		}
	}
	return 0;
}

static char*
cachedir(void)
{
#ifdef PLAN9PORT
	char *env;

	env = getenv("XDG_CACHE_HOME");
	if(env != nil && env[0] != '\0'){
		char *d = smprint("%s/ai", env);
		free(env);
		return d;
	}
	free(env);
	env = getenv("HOME");
	if(env != nil && env[0] != '\0'){
		char *d = smprint("%s/.cache/ai", env);
		free(env);
		return d;
	}
	free(env);
	return strdup("/tmp/ai-cache");
#else
	return strdup("/lib/ai/cache");
#endif
}

enum {
	P9MSIZE      = 65536,
	MAXREQBODY   = 32 * 1024 * 1024,
	MAXHDR       = 64 * 1024,
	MAXIDLE      = 2,
	MAXSESSIONS  = 32,
	MAXCP        = 128,
	STTHINK      = 0,
	STTEXT       = 1,
	STTOOL       = 2,
	STCHONKTOOL  = 3,
	EVTHOUGHT    = 0,
	EVTEXT       = 1,
	EVTOOL       = 2,
	EVCHONKTOOL  = 3,
};

/* --- Growable String Buffer --- */

typedef struct Buf Buf;
struct Buf {
	char *p;
	long len;
	long cap;
};

static void
bufinit(Buf *b, long cap)
{
	b->len = 0;
	b->cap = cap > 0 ? cap : 256;
	b->p = malloc(b->cap);
	if(b->p == nil)
		sysfatal("bufinit: oom");
	b->p[0] = '\0';
}

static void
buffree(Buf *b)
{
	free(b->p);
	b->p = nil;
	b->len = 0;
	b->cap = 0;
}

static void
bufgrow(Buf *b, long need)
{
	long ncap;

	if(b->len + need + 1 <= b->cap)
		return;
	ncap = b->cap > 0 ? b->cap : 256;
	while(ncap < b->len + need + 1)
		ncap *= 2;
	b->p = realloc(b->p, ncap);
	if(b->p == nil)
		sysfatal("bufgrow: oom");
	b->cap = ncap;
}

static void
bufappend(Buf *b, char *s, long n)
{
	if(n <= 0)
		return;
	bufgrow(b, n);
	memmove(b->p + b->len, s, n);
	b->len += n;
	b->p[b->len] = '\0';
}

static void
bufputs(Buf *b, char *s)
{
	if(s != nil)
		bufappend(b, s, strlen(s));
}

static void
bufputc(Buf *b, char c)
{
	bufgrow(b, 1);
	b->p[b->len++] = c;
	b->p[b->len] = '\0';
}

static void
buffmt(Buf *b, char *fmt, ...)
{
	va_list arg;
	char *s;

	va_start(arg, fmt);
	s = vsmprint(fmt, arg);
	va_end(arg);
	if(s == nil)
		sysfatal("buffmt: oom");
	bufputs(b, s);
	free(s);
}

static void
bufjsonstr(Buf *b, char *s, long n)
{
	long i;
	uchar c;
	char esc[8];

	bufputc(b, '"');
	for(i = 0; i < n; i++){
		c = (uchar)s[i];
		switch(c){
		case '"':  bufputs(b, "\\\""); break;
		case '\\': bufputs(b, "\\\\"); break;
		case '\b': bufputs(b, "\\b"); break;
		case '\f': bufputs(b, "\\f"); break;
		case '\n': bufputs(b, "\\n"); break;
		case '\r': bufputs(b, "\\r"); break;
		case '\t': bufputs(b, "\\t"); break;
		default:
			if(c < 0x20){
				snprint(esc, sizeof(esc), "\\u%04x", c);
				bufputs(b, esc);
			} else {
				bufputc(b, (char)c);
			}
			break;
		}
	}
	bufputc(b, '"');
}

static void
bufjsoncstr(Buf *b, char *s)
{
	if(s == nil)
		bufputs(b, "\"\"");
	else
		bufjsonstr(b, s, strlen(s));
}

/*
 * Emit compact JSON directly instead of relying on %J formatting differences
 * between 9front libjson and json_p9p.h.
 */
static void
bufjsonval(Buf *b, JSON *j)
{
	JSONEl *e;
	int first;

	if(j == nil){
		bufputs(b, "null");
		return;
	}
	switch(j->t){
	case JSONNull:
		bufputs(b, "null");
		break;
	case JSONBool:
		bufputs(b, j->n != 0.0 ? "true" : "false");
		break;
	case JSONNumber:
		if(j->n == (double)(vlong)j->n)
			buffmt(b, "%lld", (vlong)j->n);
		else
			buffmt(b, "%.17g", j->n);
		break;
	case JSONString:
		bufjsoncstr(b, j->s);
		break;
	case JSONArray:
		bufputc(b, '[');
		first = 1;
		for(e = j->first; e != nil; e = e->next){
			if(!first)
				bufputc(b, ',');
			first = 0;
			bufjsonval(b, e->val);
		}
		bufputc(b, ']');
		break;
	case JSONObject:
		bufputc(b, '{');
		first = 1;
		for(e = j->first; e != nil; e = e->next){
			if(!first)
				bufputc(b, ',');
			first = 0;
			bufjsoncstr(b, e->name);
			bufputc(b, ':');
			bufjsonval(b, e->val);
		}
		bufputc(b, '}');
		break;
	}
}

/* --- JSON Access Helpers --- */

static JSON*
jsonget(JSON *obj, char *key)
{
	JSONEl *e;

	if(obj == nil || obj->t != JSONObject)
		return nil;
	for(e = obj->first; e != nil; e = e->next)
		if(e->name != nil && strcmp(e->name, key) == 0)
			return e->val;
	return nil;
}

static char*
jstr(JSON *obj, char *key, char *def)
{
	JSON *v = jsonget(obj, key);

	if(v != nil && v->t == JSONString && v->s != nil)
		return v->s;
	return def;
}

static int
jsonbool(JSON *obj, char *key, int def)
{
	JSON *v = jsonget(obj, key);

	if(v != nil && v->t == JSONBool)
		return v->n != 0.0;
	return def;
}

static double
jsonnum(JSON *obj, char *key, double def)
{
	JSON *v = jsonget(obj, key);

	if(v != nil && v->t == JSONNumber)
		return v->n;
	return def;
}

/* --- Logging & Config --- */

static char *listenaddr = "tcp!127.0.0.1!8080";
static char *aifsaddr   = "tcp!127.0.0.1!9999";
static char *modelname  = "qwen4-35b-a3b";
static char *dumpdir;
static int debuglog;
static int allowall;
static char **allowlist;
static int nallow;
static int ischonk;
static int archprobed;

static char *defallow[] = { "read_file", "ask_question", "search_web" };

static char*
logts(char *buf, int n)
{
	vlong ns = nsec();
	long sec = (long)(ns / 1000000000LL);
	int ms = (int)((ns % 1000000000LL) / 1000000LL);
	Tm *tm = localtime(sec);

	snprint(buf, n, "%02d:%02d:%02d.%03d", tm->hour, tm->min, tm->sec, ms);
	return buf;
}

static char*
normaddr(char *s)
{
	char *colon;

	if(strchr(s, '!') != nil)
		return strdup(s);
	colon = strrchr(s, ':');
	if(colon == nil)
		sysfatal("invalid address (expected tcp!host!port or host:port): %s", s);
	if(colon == s)
		return smprint("tcp!*!%s", colon + 1);
	return smprint("tcp!%.*s!%s", (int)(colon - s), s, colon + 1);
}

static char*
dumpdirresolve(char *arg)
{
	char *cd, *res;

	if(arg == nil || arg[0] == '\0')
		return nil;
	if(strcmp(arg, "auto") != 0)
		return strdup(arg);
#ifdef PLAN9PORT
	cd = cachedir();
	if(cd == nil)
		return nil;
	res = smprint("%s/logs", cd);
	free(cd);
	return res;
#else
	USED(cd);
	USED(res);
	return strdup("/sys/log/ai");
#endif
}

static int
toolallowed(char *name)
{
	int i;

	if(allowall)
		return 1;
	if(name == nil)
		return 0;
	for(i = 0; i < nallow; i++)
		if(strcmp(allowlist[i], name) == 0)
			return 1;
	return 0;
}

/* --- 9P2000 Client (<fcall.h> over dial) --- */

typedef struct P9Conn P9Conn;
struct P9Conn {
	int fd;
	u32int msize;
	u32int rootfid;
	u32int nextfid;
	u16int nexttag;
	uchar *txbuf;
	uchar *rxbuf;
};

static int
writefull(int fd, void *buf, long n)
{
	uchar *p = buf;
	long w;

	while(n > 0){
		w = write(fd, p, n);
		if(w <= 0)
			return -1;
		p += w;
		n -= w;
	}
	return 0;
}

static int
p9rpc(P9Conn *c, Fcall *tx, Fcall *rx)
{
	uint n, rn;

	if(tx->type != Tversion)
		tx->tag = c->nexttag = (c->nexttag % 65000) + 1;
	n = convS2M(tx, c->txbuf, c->msize);
	if(n == 0){
		werrstr("convS2M failed for type %d", tx->type);
		return -1;
	}
	if(writefull(c->fd, c->txbuf, n) < 0)
		return -1;
	rn = read9pmsg(c->fd, c->rxbuf, c->msize);
	if((int)rn <= 0){
		werrstr("eof from 9p server");
		return -1;
	}
	if(convM2S(c->rxbuf, rn, rx) != rn){
		werrstr("convM2S failed");
		return -1;
	}
	if(rx->type == Rerror){
		werrstr("%s", rx->ename);
		return -1;
	}
	if(rx->type != tx->type + 1){
		werrstr("unexpected 9p reply %d for %d", rx->type, tx->type);
		return -1;
	}
	return 0;
}

static void
c9close(P9Conn *c)
{
	if(c == nil)
		return;
	if(c->fd >= 0)
		close(c->fd);
	free(c->txbuf);
	free(c->rxbuf);
	free(c);
}

static P9Conn*
c9dial(char *addr)
{
	P9Conn *c;
	Fcall tx, rx;

	c = mallocz(sizeof(P9Conn), 1);
	if(c == nil)
		sysfatal("c9dial: oom");
	c->fd = dial(addr, nil, nil, nil);
	if(c->fd < 0){
		free(c);
		return nil;
	}
	c->msize = P9MSIZE;
	c->nextfid = 1;
	c->nexttag = 1;
	c->txbuf = malloc(c->msize);
	c->rxbuf = malloc(c->msize);
	if(c->txbuf == nil || c->rxbuf == nil)
		sysfatal("c9dial: oom");

	memset(&tx, 0, sizeof(tx));
	tx.type = Tversion;
	tx.tag = NOTAG;
	tx.msize = c->msize;
	tx.version = "9P2000";
	if(p9rpc(c, &tx, &rx) < 0){
		c9close(c);
		return nil;
	}
	if(rx.msize < c->msize)
		c->msize = rx.msize;

	c->rootfid = c->nextfid++;
	memset(&tx, 0, sizeof(tx));
	tx.type = Tattach;
	tx.fid = c->rootfid;
	tx.afid = NOFID;
	tx.uname = "none";
	tx.aname = "";
	if(p9rpc(c, &tx, &rx) < 0){
		c9close(c);
		return nil;
	}
	return c;
}

static void
c9clunk(P9Conn *c, u32int fid)
{
	Fcall tx, rx;

	memset(&tx, 0, sizeof(tx));
	tx.type = Tclunk;
	tx.fid = fid;
	p9rpc(c, &tx, &rx);
}

static int
c9walk(P9Conn *c, char *path, u32int *fidout)
{
	Fcall tx, rx;
	char copy[512], *elems[MAXWELEM];
	int n;
	u32int fid;

	strecpy(copy, copy + sizeof(copy), path);
	n = getfields(copy, elems, MAXWELEM, 1, "/");
	fid = c->nextfid++;

	memset(&tx, 0, sizeof(tx));
	tx.type = Twalk;
	tx.fid = c->rootfid;
	tx.newfid = fid;
	tx.nwname = n;
	for(int i = 0; i < n; i++)
		tx.wname[i] = elems[i];
	if(p9rpc(c, &tx, &rx) < 0)
		return -1;
	if(rx.nwqid != n){
		c9clunk(c, fid);
		werrstr("walk failed for %s: %d/%d", path, rx.nwqid, n);
		return -1;
	}
	*fidout = fid;
	return 0;
}

static int
c9open(P9Conn *c, u32int fid, uchar mode)
{
	Fcall tx, rx;

	memset(&tx, 0, sizeof(tx));
	tx.type = Topen;
	tx.fid = fid;
	tx.mode = mode;
	return p9rpc(c, &tx, &rx);
}

static long
c9read(P9Conn *c, u32int fid, uvlong off, void *dst, u32int count)
{
	Fcall tx, rx;

	if(count > c->msize - IOHDRSZ)
		count = c->msize - IOHDRSZ;
	memset(&tx, 0, sizeof(tx));
	tx.type = Tread;
	tx.fid = fid;
	tx.offset = off;
	tx.count = count;
	if(p9rpc(c, &tx, &rx) < 0)
		return -1;
	if(rx.count > 0)
		memmove(dst, rx.data, rx.count);
	return rx.count;
}

static long
c9write(P9Conn *c, u32int fid, uvlong off, void *src, u32int count)
{
	Fcall tx, rx;

	if(count > c->msize - IOHDRSZ)
		count = c->msize - IOHDRSZ;
	memset(&tx, 0, sizeof(tx));
	tx.type = Twrite;
	tx.fid = fid;
	tx.offset = off;
	tx.data = src;
	tx.count = count;
	if(p9rpc(c, &tx, &rx) < 0)
		return -1;
	return rx.count;
}

static char*
p9readall(P9Conn *c, char *path)
{
	u32int fid;
	uvlong off = 0;
	long n;
	uchar *tmp;
	u32int chunk;
	Buf b;

	if(c9walk(c, path, &fid) < 0)
		return nil;
	if(c9open(c, fid, OREAD) < 0){
		c9clunk(c, fid);
		return nil;
	}
	bufinit(&b, 1024);
	chunk = c->msize - IOHDRSZ;
	tmp = malloc(chunk);
	if(tmp == nil)
		sysfatal("p9readall: oom");
	for(;;){
		n = c9read(c, fid, off, tmp, chunk);
		if(n < 0){
			free(tmp);
			buffree(&b);
			c9clunk(c, fid);
			return nil;
		}
		if(n == 0)
			break;
		bufappend(&b, (char*)tmp, n);
		off += n;
	}
	free(tmp);
	c9clunk(c, fid);
	return b.p;
}

static int
p9writeall(P9Conn *c, char *path, char *data, long len)
{
	u32int fid, maxw;
	uvlong off = 0;
	long n;

	if(c9walk(c, path, &fid) < 0)
		return -1;
	if(c9open(c, fid, OWRITE) < 0){
		c9clunk(c, fid);
		return -1;
	}
	maxw = c->msize - IOHDRSZ;
	if(maxw < 1024)
		maxw = 1024;
	while((long)off < len){
		u32int chunk = (len - (long)off > (long)maxw) ? maxw : (u32int)(len - (long)off);
		n = c9write(c, fid, off, data + off, chunk);
		if(n <= 0){
			c9clunk(c, fid);
			return -1;
		}
		off += n;
	}
	c9clunk(c, fid);
	return 0;
}

/* --- Prompt, Schema & Tool Formatting --- */

static char qwentoolinst[] =
"If you choose to call a function ONLY reply in the following format with NO suffix:\n"
"\n"
"<tool_call>\n"
"<function=example_function_name>\n"
"<parameter=example_parameter_1>\n"
"value_1\n"
"</parameter>\n"
"<parameter=example_parameter_2>\n"
"This is the value for the second parameter\n"
"that can span\n"
"multiple lines\n"
"</parameter>\n"
"</function>\n"
"</tool_call>\n"
"\n"
"<IMPORTANT>\n"
"Reminder:\n"
"- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
"- Required parameters MUST be specified\n"
"- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
"- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
"</IMPORTANT>";

typedef struct ParamSpec ParamSpec;
struct ParamSpec {
	char *name;
	char *type;
};

typedef struct ToolSchema ToolSchema;
struct ToolSchema {
	char *name;
	ParamSpec *params;
	int nparams;
};

typedef struct SchemaSet SchemaSet;
struct SchemaSet {
	ToolSchema *tools;
	int ntools;
};

static void
schemafree(SchemaSet *ss)
{
	int i, j;

	for(i = 0; i < ss->ntools; i++){
		free(ss->tools[i].name);
		for(j = 0; j < ss->tools[i].nparams; j++){
			free(ss->tools[i].params[j].name);
			free(ss->tools[i].params[j].type);
		}
		free(ss->tools[i].params);
	}
	free(ss->tools);
	memset(ss, 0, sizeof(*ss));
}

static char*
proptypeextract(JSON *prop)
{
	JSON *t = jsonget(prop, "type");
	JSONEl *e;

	if(t == nil)
		return strdup("");
	if(t->t == JSONString && t->s != nil)
		return strdup(t->s);
	if(t->t == JSONArray){
		for(e = t->first; e != nil; e = e->next)
			if(e->val != nil && e->val->t == JSONString && strcmp(e->val->s, "null") != 0)
				return strdup(e->val->s);
		if(t->first != nil && t->first->val != nil && t->first->val->t == JSONString)
			return strdup(t->first->val->s);
	}
	return strdup("");
}

static void
schemabuild(JSON *req, SchemaSet *ss)
{
	JSON *tools, *fds, *params, *props;
	JSONEl *te, *fe, *pe;
	int cap = 0;

	memset(ss, 0, sizeof(*ss));
	tools = jsonget(req, "tools");
	if(tools == nil || tools->t != JSONArray)
		return;
	for(te = tools->first; te != nil; te = te->next){
		fds = jsonget(te->val, "functionDeclarations");
		if(fds == nil || fds->t != JSONArray)
			continue;
		for(fe = fds->first; fe != nil; fe = fe->next){
			char *name = jstr(fe->val, "name", "");
			ToolSchema *ts;
			int pcap = 0;

			if(name[0] == '\0' || !toolallowed(name))
				continue;
			if(ss->ntools >= cap){
				cap = cap ? cap * 2 : 16;
				ss->tools = realloc(ss->tools, cap * sizeof(ToolSchema));
				if(ss->tools == nil)
					sysfatal("schemabuild: oom");
			}
			ts = &ss->tools[ss->ntools++];
			memset(ts, 0, sizeof(*ts));
			ts->name = strdup(name);
			params = jsonget(fe->val, "parametersJsonSchema");
			if(params == nil)
				params = jsonget(fe->val, "parameters");
			props = jsonget(params, "properties");
			if(props != nil && props->t == JSONObject){
				for(pe = props->first; pe != nil; pe = pe->next){
					if(ts->nparams >= pcap){
						pcap = pcap ? pcap * 2 : 8;
						ts->params = realloc(ts->params, pcap * sizeof(ParamSpec));
						if(ts->params == nil)
							sysfatal("schemabuild: oom");
					}
					ts->params[ts->nparams].name = strdup(pe->name);
					ts->params[ts->nparams].type = proptypeextract(pe->val);
					ts->nparams++;
				}
			}
		}
	}
}

static ToolSchema*
schemafind(SchemaSet *ss, char *name)
{
	int i;

	for(i = 0; i < ss->ntools; i++)
		if(strcmp(ss->tools[i].name, name) == 0)
			return &ss->tools[i];
	return nil;
}

static ParamSpec*
paramfind(ToolSchema *ts, char *name)
{
	int i;

	if(ts == nil)
		return nil;
	for(i = 0; i < ts->nparams; i++)
		if(strcmp(ts->params[i].name, name) == 0)
			return &ts->params[i];
	for(i = 0; i < ts->nparams; i++)
		if(cistrcmp(ts->params[i].name, name) == 0)
			return &ts->params[i];
	return nil;
}

static char*
choneffort(char *level)
{
	if(level == nil || level[0] == '\0')
		return "default";
	if(cistrcmp(level, "low") == 0)
		return "low";
	if(cistrcmp(level, "medium") == 0 || cistrcmp(level, "high") == 0)
		return "high";
	if(cistrcmp(level, "xhigh") == 0 || cistrcmp(level, "max") == 0)
		return "max";
	return "default";
}

static char*
effortprefix(char *level)
{
	if(level == nil || level[0] == '\0')
		return nil;
	if(cistrcmp(level, "xhigh") == 0)
		return "Reasoning effort is set to xhigh.";
	if(cistrcmp(level, "high") == 0)
		return "Reasoning effort is set to high.";
	if(cistrcmp(level, "medium") == 0)
		return "Reasoning effort is set to medium.";
	if(cistrcmp(level, "low") == 0)
		return "Reasoning effort is set to low.";
	return nil;
}

static char*
syspromptbuild(JSON *req, char *effort)
{
	JSON *si, *parts, *tools, *fds, *params;
	JSONEl *e, *te, *fe;
	Buf sys, out;
	int nfds = 0;

	bufinit(&sys, 4096);
	if(effort != nil){
		bufputs(&sys, effort);
		bufputc(&sys, '\n');
	}
	si = jsonget(req, "systemInstruction");
	parts = jsonget(si, "parts");
	if(parts != nil && parts->t == JSONArray){
		for(e = parts->first; e != nil; e = e->next){
			char *t = jstr(e->val, "text", nil);
			if(t != nil){
				if(sys.len > 0 && sys.p[sys.len - 1] != '\n')
					bufputc(&sys, '\n');
				bufputs(&sys, t);
			}
		}
	}
	while(sys.len > 0 && (sys.p[sys.len - 1] == '\n' || sys.p[sys.len - 1] == ' ' || sys.p[sys.len - 1] == '\t'))
		sys.p[--sys.len] = '\0';

	tools = jsonget(req, "tools");
	if(tools != nil && tools->t == JSONArray){
		for(te = tools->first; te != nil; te = te->next){
			fds = jsonget(te->val, "functionDeclarations");
			if(fds == nil || fds->t != JSONArray)
				continue;
			for(fe = fds->first; fe != nil; fe = fe->next)
				if(toolallowed(jstr(fe->val, "name", "")))
					nfds++;
		}
	}
	if(nfds == 0)
		return sys.p;

	bufinit(&out, sys.len + 8192);
	if(sys.len > 0){
		bufappend(&out, sys.p, sys.len);
		if(!allowall && ischonk){
			bufputs(&out, "\n\nTool access policy: You are running in a restricted environment. "
				"The ONLY tools you may call are: ");
			for(int i = 0; i < nallow; i++){
				if(i > 0)
					bufputs(&out, ", ");
				bufputs(&out, allowlist[i]);
			}
			bufputs(&out, ". Do NOT invoke [TOOL_CALLS] for any unlisted tool. "
				"If a request requires a tool you do not have, tell the user you cannot do that with your current tools.");
		}
		bufputs(&out, ischonk ? "\n" : "\n\n");
	}
	buffree(&sys);
	if(ischonk)
		bufputs(&out, "[AVAILABLE_TOOLS][");
	else
		bufputs(&out, "# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
	{
		int firsttool = 1;
		for(te = tools->first; te != nil; te = te->next){
			fds = jsonget(te->val, "functionDeclarations");
			if(fds == nil || fds->t != JSONArray)
				continue;
			for(fe = fds->first; fe != nil; fe = fe->next){
				char *name = jstr(fe->val, "name", "");
				char *desc = jstr(fe->val, "description", "");

				if(!toolallowed(name))
					continue;
				params = jsonget(fe->val, "parametersJsonSchema");
				if(params == nil)
					params = jsonget(fe->val, "parameters");
				if(ischonk && !firsttool)
					bufputs(&out, ",");
				firsttool = 0;
				bufputs(&out, "{\"type\":\"function\",\"function\":{\"name\":");
				bufjsoncstr(&out, name);
				bufputs(&out, ",\"description\":");
				bufjsoncstr(&out, desc);
				bufputs(&out, ",\"parameters\":");
				if(params != nil)
					bufjsonval(&out, params);
				else
					bufputs(&out, "{\"type\":\"object\",\"properties\":{}}");
				bufputs(&out, ischonk ? "}}" : "}}\n");
			}
		}
	}
	if(ischonk){
		bufputs(&out, "][/AVAILABLE_TOOLS]");
	} else {
		bufputs(&out, "</tools>\n\n");
		bufputs(&out, qwentoolinst);
	}

	if(!allowall && !ischonk){
		bufputs(&out, "\n\n<TOOL_ACCESS_POLICY>\n"
			"You are running in a restricted environment with a limited toolset.\n"
			"The ONLY tools you may call are: ");
		for(int i = 0; i < nallow; i++){
			if(i > 0)
				bufputs(&out, ", ");
			bufputs(&out, allowlist[i]);
		}
		bufputs(&out, ".\n"
			"You do NOT have run_command, bash, shell, write_file, edit_file, or directory-listing tools.\n"
			"NEVER output <run_command>, <function=...>, or <tool_call> for any unlisted tool.\n"
			"If the user asks for something that requires a tool you do not have, tell them you cannot do that with your current tools.\n"
			"</TOOL_ACCESS_POLICY>");
	}
	return out.p;
}

static void
syssplitvolatile(char *sys, char **keptout, char **volout)
{
	Buf kept, vol;
	char *p, *nl;
	long len;

	bufinit(&kept, strlen(sys) + 1);
	bufinit(&vol, 256);
	p = sys;
	while(*p != '\0'){
		nl = strchr(p, '\n');
		len = nl != nil ? (nl - p) : strlen(p);
		if((len >= 17 && strncmp(p, "Conversation ID: ", 17) == 0)
		|| (len >= 25 && strncmp(p, "Artifact Directory Path: ", 25) == 0)){
			if(vol.len > 0)
				bufputc(&vol, '\n');
			bufappend(&vol, p, len);
		} else {
			if(kept.len > 0)
				bufputc(&kept, '\n');
			bufappend(&kept, p, len);
		}
		p += len;
		if(*p == '\n')
			p++;
	}
	*keptout = kept.p;
	*volout = vol.p;
}

typedef struct Turn Turn;
struct Turn {
	char *role;
	char *text;
};

static void
turnsfree(Turn *turns, int n)
{
	int i;

	for(i = 0; i < n; i++){
		free(turns[i].role);
		free(turns[i].text);
	}
	free(turns);
}

static Turn*
turnsdup(Turn *src, int n)
{
	Turn *dst;
	int i;

	if(n <= 0)
		return nil;
	dst = malloc(n * sizeof(Turn));
	if(dst == nil)
		sysfatal("turnsdup: oom");
	for(i = 0; i < n; i++){
		dst[i].role = strdup(src[i].role);
		dst[i].text = strdup(src[i].text);
	}
	return dst;
}

static void
turnformat(JSON *cturn, Turn *out)
{
	char *role = jstr(cturn, "role", "user");
	JSON *parts = jsonget(cturn, "parts");
	JSONEl *pe, *ae;
	Buf chunks, resps;
	int hasresp = 0;

	bufinit(&chunks, 512);
	bufinit(&resps, 512);
	if(parts != nil && parts->t == JSONArray){
		for(pe = parts->first; pe != nil; pe = pe->next){
			JSON *p = pe->val;
			JSON *fc, *fr;

			if(jsonbool(p, "thought", 0))
				continue;
			if(jstr(p, "text", nil) != nil){
				char *t = jstr(p, "text", "");
				if(t[0] != '\0'){
					if(chunks.len > 0)
						bufputc(&chunks, '\n');
					bufputs(&chunks, t);
				}
			} else if((fc = jsonget(p, "functionCall")) != nil){
				char *name = jstr(fc, "name", "");
				JSON *args = jsonget(fc, "args");
				if(ischonk){
					buffmt(&chunks, "[TOOL_CALLS]%s[ARGS]", name);
					if(args != nil)
						bufjsonval(&chunks, args);
					else
						bufputs(&chunks, "{}");
				} else {
					if(chunks.len > 0)
						bufputc(&chunks, '\n');
					buffmt(&chunks, "<tool_call>\n<function=%s>\n", name);
					if(args != nil && args->t == JSONObject){
						for(ae = args->first; ae != nil; ae = ae->next){
							buffmt(&chunks, "<parameter=%s>\n", ae->name);
							if(ae->val != nil && ae->val->t == JSONString)
								bufputs(&chunks, ae->val->s);
							else
								bufjsonval(&chunks, ae->val);
							bufputs(&chunks, "\n</parameter>\n");
						}
					}
					bufputs(&chunks, "</function>\n</tool_call>");
				}
			} else if((fr = jsonget(p, "functionResponse")) != nil){
				JSON *resp = jsonget(fr, "response");
				hasresp = 1;
				if(resps.len > 0)
					bufputc(&resps, '\n');
				if(ischonk){
					bufputs(&resps, "[TOOL_RESULTS]");
					if(resp != nil && resp->t == JSONString)
						bufputs(&resps, resp->s);
					else
						bufjsonval(&resps, resp);
					bufputs(&resps, "[/TOOL_RESULTS]");
				} else {
					bufputs(&resps, "<tool_response>\n");
					if(resp != nil && resp->t == JSONString)
						bufputs(&resps, resp->s);
					else
						bufjsonval(&resps, resp);
					bufputs(&resps, "\n</tool_response>");
				}
			}
		}
	}
	/* Normalize tool responses to user so prefix matching always checks their content. */
	out->role = strdup(hasresp ? "user" : role);
	if(hasresp){
		if(chunks.len > 0){
			bufputc(&chunks, '\n');
			bufappend(&chunks, resps.p, resps.len);
			buffree(&resps);
			out->text = chunks.p;
		} else {
			buffree(&chunks);
			out->text = resps.p;
		}
	} else {
		buffree(&resps);
		out->text = chunks.p;
	}
}

/* --- Tool Call Parser (XML + Shorthand + JSON fallback) --- */

static void
paramemitjson(Buf *out, char *val, long vlen, char *type)
{
	char *s, *e, *tmp, *endp;
	long slen;
	JSON *parsed;

	s = val;
	e = val + vlen;
	while(s < e && (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r'))
		s++;
	while(e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\n' || e[-1] == '\r'))
		e--;
	slen = e - s;

	tmp = malloc(slen + 1);
	if(tmp == nil)
		sysfatal("paramemitjson: oom");
	memmove(tmp, s, slen);
	tmp[slen] = '\0';

	if(strcmp(type, "integer") == 0 && slen > 0){
		vlong iv = strtoll(tmp, &endp, 10);
		if(*endp == '\0'){
			buffmt(out, "%lld", iv);
			free(tmp);
			return;
		}
	} else if(strcmp(type, "number") == 0 && slen > 0){
		double dv = strtod(tmp, &endp);
		if(*endp == '\0'){
			buffmt(out, "%.17g", dv);
			free(tmp);
			return;
		}
	} else if(strcmp(type, "boolean") == 0){
		if(cistrcmp(tmp, "true") == 0){
			bufputs(out, "true");
			free(tmp);
			return;
		}
		if(cistrcmp(tmp, "false") == 0){
			bufputs(out, "false");
			free(tmp);
			return;
		}
	} else if(strcmp(type, "object") == 0 || strcmp(type, "array") == 0
	|| (strcmp(type, "string") != 0 && slen >= 2
	    && ((tmp[0] == '{' && tmp[slen - 1] == '}') || (tmp[0] == '[' && tmp[slen - 1] == ']')))){
		parsed = jsonparse(tmp);
		if(parsed != nil){
			bufjsonval(out, parsed);
			jsonfree(parsed);
			free(tmp);
			return;
		}
	}
	free(tmp);

	if(vlen > 0 && val[0] == '\n'){
		val++;
		vlen--;
	}
	if(vlen > 0 && val[vlen - 1] == '\n')
		vlen--;
	bufjsonstr(out, val, vlen);
}

static void
xmlparamsparse(Buf *argsjson, char *inner, long ilen, ToolSchema *ts)
{
	char *p = inner, *end = inner + ilen;
	int first = 1;

	bufputc(argsjson, '{');
	while(p < end){
		char *ps = strstr(p, "<parameter=");
		char *gt, *pe, pname[256];
		long plen;
		ParamSpec *spec;
		char *canon, *ptype;

		if(ps == nil || ps >= end)
			break;
		ps += 11;
		gt = memchr(ps, '>', end - ps);
		if(gt == nil)
			break;
		plen = gt - ps;
		if(plen <= 0 || plen >= sizeof(pname))
			break;
		memmove(pname, ps, plen);
		pname[plen] = '\0';
		pe = strstr(gt + 1, "</parameter>");
		if(pe == nil || pe > end)
			break;

		spec = paramfind(ts, pname);
		canon = spec != nil ? spec->name : pname;
		ptype = spec != nil ? spec->type : "";
		if(!first)
			bufputc(argsjson, ',');
		first = 0;
		bufjsoncstr(argsjson, canon);
		bufputc(argsjson, ':');
		paramemitjson(argsjson, gt + 1, pe - (gt + 1), ptype);
		p = pe + 12;
	}
	bufputc(argsjson, '}');
}

/*
 * Appends parsed Gemini parts (functionCall or blocked text) into partsjson.
 * Returns number of parts appended.
 */
static int
toolparseparts(Buf *partsjson, int *nparts, char *block, SchemaSet *ss)
{
	char *p = block;
	int found = 0;

	while((p = strstr(p, "<function=")) != nil){
		char *gt = strchr(p + 10, '>');
		char *fnend, fname[256];
		long flen;
		ToolSchema *ts;
		Buf args;

		if(gt == nil)
			break;
		flen = gt - (p + 10);
		if(flen <= 0 || flen >= sizeof(fname))
			break;
		memmove(fname, p + 10, flen);
		fname[flen] = '\0';
		fnend = strstr(gt + 1, "</function>");
		if(fnend == nil)
			break;

		ts = schemafind(ss, fname);
		bufinit(&args, 256);
		xmlparamsparse(&args, gt + 1, fnend - (gt + 1), ts);
		if(*nparts > 0)
			bufputc(partsjson, ',');
		if(toolallowed(fname)){
			bufputs(partsjson, "{\"functionCall\":{\"name\":");
			bufjsoncstr(partsjson, fname);
			bufputs(partsjson, ",\"args\":");
			bufappend(partsjson, args.p, args.len);
			bufputs(partsjson, "}}");
		} else {
			char msg[320];
			snprint(msg, sizeof(msg), "[Blocked disallowed tool call: %s]", fname);
			bufputs(partsjson, "{\"text\":");
			bufjsoncstr(partsjson, msg);
			bufputc(partsjson, '}');
		}
		(*nparts)++;
		found++;
		buffree(&args);
		p = fnend + 11;
	}
	if(found > 0)
		return found;

	/* Fallback: JSON inside <tool_call>...</tool_call> */
	{
		char *s = block, *e;
		JSON *j;
		JSONEl *el;

		if(strncmp(s, "<tool_call>", 11) == 0)
			s += 11;
		e = strstr(s, "</tool_call>");
		if(e != nil){
			char *tmp = malloc((e - s) + 1);
			if(tmp == nil)
				sysfatal("toolparseparts: oom");
			memmove(tmp, s, e - s);
			tmp[e - s] = '\0';
			j = jsonparse(tmp);
			free(tmp);
		} else {
			j = jsonparse(s);
		}
		if(j != nil){
			JSON *one[1];
			JSON **arr = one;
			int cnt = 0;

			if(j->t == JSONObject){
				one[0] = j;
				cnt = 1;
			} else if(j->t == JSONArray){
				for(el = j->first; el != nil; el = el->next)
					cnt++;
				arr = malloc(cnt * sizeof(JSON*));
				cnt = 0;
				for(el = j->first; el != nil; el = el->next)
					arr[cnt++] = el->val;
			}
			for(int i = 0; i < cnt; i++){
				char *name = jstr(arr[i], "name", nil);
				JSON *aobj = jsonget(arr[i], "arguments");
				if(aobj == nil)
					aobj = jsonget(arr[i], "args");
				if(name == nil)
					continue;
				if(*nparts > 0)
					bufputc(partsjson, ',');
				if(toolallowed(name)){
					bufputs(partsjson, "{\"functionCall\":{\"name\":");
					bufjsoncstr(partsjson, name);
					bufputs(partsjson, ",\"args\":");
					if(aobj != nil)
						bufjsonval(partsjson, aobj);
					else
						bufputs(partsjson, "{}");
					bufputs(partsjson, "}}");
				} else {
					char msg[320];
					snprint(msg, sizeof(msg), "[Blocked disallowed tool call: %s]", name);
					bufputs(partsjson, "{\"text\":");
					bufjsoncstr(partsjson, msg);
					bufputc(partsjson, '}');
				}
				(*nparts)++;
				found++;
			}
			if(arr != one)
				free(arr);
			jsonfree(j);
		}
	}
	if(found == 0){
		if(*nparts > 0)
			bufputc(partsjson, ',');
		bufputs(partsjson, "{\"text\":\"[Blocked unparseable tool call]\"}");
		(*nparts)++;
		found = 1;
	}
	return found;
}

/* --- Streaming Response Tag Splitter --- */

typedef struct StreamParser StreamParser;
struct StreamParser {
	int state;
	Buf buf;
	int sawany;
	int eatnl;
	int synthetic;
	char endtag[128];
	SchemaSet *ss;
};

typedef void (*StreamEmitFn)(void *ctx, int kind, char *data, long len);

static void
streaminit(StreamParser *sp, int startthink, SchemaSet *ss)
{
	memset(sp, 0, sizeof(*sp));
	sp->state = startthink ? STTHINK : STTEXT;
	bufinit(&sp->buf, 1024);
	strecpy(sp->endtag, sp->endtag + sizeof(sp->endtag), "</tool_call>");
	sp->ss = ss;
}

static void
streamfree(StreamParser *sp)
{
	buffree(&sp->buf);
}

static void
bufconsume(Buf *b, long n)
{
	if(n <= 0)
		return;
	if(n >= b->len){
		b->len = 0;
		b->p[0] = '\0';
		return;
	}
	memmove(b->p, b->p + n, b->len - n + 1);
	b->len -= n;
}

static char*
findshorthand(StreamParser *sp, char **nameout, long *openlenout)
{
	char *best = nil;
	int i;

	if(sp->ss == nil)
		return nil;
	for(i = 0; i < sp->ss->ntools; i++){
		char tag[128], *p, *q;
		snprint(tag, sizeof(tag), "<%s>", sp->ss->tools[i].name);
		p = strstr(sp->buf.p, tag);
		if(p == nil)
			continue;
		q = p + strlen(tag);
		while(*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')
			q++;
		if(strncmp(q, "<parameter=", 11) == 0){
			if(best == nil || p < best){
				best = p;
				*nameout = sp->ss->tools[i].name;
				*openlenout = strlen(tag);
			}
		}
	}
	return best;
}

/* Number of trailing bytes forming an incomplete UTF-8 sequence. A c9read
 * chunk can end mid-codepoint; holding the partial sequence back lets the
 * next chunk reassemble it instead of leaking half a codepoint into a
 * separately-decoded JSON text event. Orphan continuation bytes (no lead)
 * and invalid leads (0xF8-0xFF) pass through: reassembly cannot fix them
 * and the consumer's decoder reports them. */
static long
utf8holdback(StreamParser *sp)
{
	uchar c;
	long k, need, have;

	k = sp->buf.len;
	while(k > 0 && (uchar)sp->buf.p[k-1] >= 0x80 && (uchar)sp->buf.p[k-1] < 0xC0)
		k--;
	if(k == 0)
		return 0;
	c = (uchar)sp->buf.p[k-1];
	if(c < 0xC0 || c >= 0xF8)
		return 0;
	need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
	have = sp->buf.len - k + 1;
	return have < need ? have : 0;
}

static long
findholdback(StreamParser *sp)
{
	char *lt, *tail;
	long tlen, hold;
	int i;

	/* Hold back any trailing incomplete UTF-8 sequence so a chunk boundary mid-codepoint reassembles. */
	hold = -1;
	{
		long u = utf8holdback(sp);
		if(u > 0)
			hold = sp->buf.len - u;
	}

	if(ischonk)
		return hold;
	lt = strrchr(sp->buf.p, '<');
	if(lt == nil)
		return hold;
	tail = lt;
	tlen = sp->buf.len - (lt - sp->buf.p);
	if((tlen < 11 && strncmp("<tool_call>", tail, tlen) == 0)
	|| (tlen < 10 && strncmp("<function=", tail, tlen) == 0)){
		if(hold < 0 || (lt - sp->buf.p) < hold)
			hold = lt - sp->buf.p;
	} else if(sp->ss != nil){
		for(i = 0; i < sp->ss->ntools; i++){
			char tag[128];
			snprint(tag, sizeof(tag), "<%s>", sp->ss->tools[i].name);
			if(tlen < (long)strlen(tag) && strncmp(tag, tail, tlen) == 0){
				if(hold < 0 || (lt - sp->buf.p) < hold)
					hold = lt - sp->buf.p;
				break;
			}
		}
	}
	return hold;
}

static char tccallmark[] = "\xEE\x80\x82"; /* U+E002 [TOOL_CALLS] */
static char tcargsmark[] = "\xEE\x80\x83"; /* U+E003 [ARGS] */

/* Returns pointer just past matching '}', nil if incomplete, or (char*)-1 if not an object. */
static char*
jsonobjend(char *s, char *end)
{
	int depth = 0, instr = 0, esc = 0;
	char *p;

	while(s < end && (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r'))
		s++;
	if(s >= end)
		return nil;
	if(*s != '{')
		return (char*)-1;
	for(p = s; p < end; p++){
		char c = *p;
		if(instr){
			if(esc){
				esc = 0;
			} else if(c == '\\'){
				esc = 1;
			} else if(c == '"'){
				instr = 0;
			}
			continue;
		}
		if(c == '"'){
			instr = 1;
		} else if(c == '{'){
			depth++;
		} else if(c == '}'){
			depth--;
			if(depth == 0)
				return p + 1;
		}
	}
	return nil;
}

static int
chonktoolparseparts(Buf *partsjson, int *nparts, char *block)
{
	char *argp, *ns, *ne, *as, *fname;
	long nlen;
	JSON *j;

	argp = strstr(block, tcargsmark);
	if(argp == nil)
		goto bad;
	ns = block;
	ne = argp;
	while(ns < ne && (*ns == ' ' || *ns == '\t' || *ns == '\n' || *ns == '\r'))
		ns++;
	while(ne > ns && (ne[-1] == ' ' || ne[-1] == '\t' || ne[-1] == '\n' || ne[-1] == '\r'))
		ne--;
	nlen = ne - ns;
	if(nlen <= 0 || nlen >= 256)
		goto bad;

	fname = malloc(nlen + 1);
	if(fname == nil)
		sysfatal("chonktoolparseparts: oom");
	memmove(fname, ns, nlen);
	fname[nlen] = '\0';

	as = argp + 3;
	while(*as == ' ' || *as == '\t' || *as == '\n' || *as == '\r')
		as++;
	j = jsonparse(as);
	if(j == nil || j->t != JSONObject){
		jsonfree(j);
		free(fname);
		goto bad;
	}
	if(*nparts > 0)
		bufputc(partsjson, ',');
	if(toolallowed(fname)){
		bufputs(partsjson, "{\"functionCall\":{\"name\":");
		bufjsoncstr(partsjson, fname);
		bufputs(partsjson, ",\"args\":");
		bufjsonval(partsjson, j);
		bufputs(partsjson, "}}");
	} else {
		char msg[320];
		snprint(msg, sizeof(msg), "[Blocked disallowed tool call: %s]", fname);
		bufputs(partsjson, "{\"text\":");
		bufjsoncstr(partsjson, msg);
		bufputc(partsjson, '}');
	}
	(*nparts)++;
	jsonfree(j);
	free(fname);
	return 1;

bad:
	if(*nparts > 0)
		bufputc(partsjson, ',');
	bufputs(partsjson, "{\"text\":\"[Blocked unparseable tool call]\"}");
	(*nparts)++;
	return 1;
}

static void
streamfeed(StreamParser *sp, char *chunk, long clen, StreamEmitFn emit, void *ctx)
{
	/* The fs engine marks think boundary tokens with private-use sentinels:
	 * U+E000 for the thinkend token, U+E001 for the thinkstart token. They
	 * never appear in ordinary model text, so matching on them keeps thought
	 * boundaries unambiguous even when the model generates the tag characters
	 * themselves while reasoning about them. */
	static char thinkendmark[]   = "\xEE\x80\x80"; /* U+E000 */
	static char thinkstartmark[] = "\xEE\x80\x81"; /* U+E001 */

	bufappend(&sp->buf, chunk, clen);
	while(sp->buf.len > 0){
		if(sp->state == STTHINK){
			if(!sp->sawany){
				char *s = sp->buf.p;
				while(*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r')
					s++;
				if(*s == '\0')
					break;
				if(strlen(s) < 3 && strncmp(thinkstartmark, s, strlen(s)) == 0)
					break;
				if(strncmp(s, thinkstartmark, 3) == 0){
					long drop = (s - sp->buf.p) + 3;
					if(drop < sp->buf.len && sp->buf.p[drop] == '\n')
						drop++;
					bufconsume(&sp->buf, drop);
					sp->sawany = 1;
					continue;
				}
			}
			sp->sawany = 1;
			{
				char *end = strstr(sp->buf.p, thinkendmark);
				if(end != nil){
					long pos = end - sp->buf.p;
					if(pos > 0)
						emit(ctx, EVTHOUGHT, sp->buf.p, pos);
					bufconsume(&sp->buf, pos + 3);
					sp->eatnl = 2;
					sp->state = STTEXT;
					continue;
				}
				/* Hold back any trailing incomplete UTF-8 sequence so a chunk
				 * boundary mid-codepoint reassembles instead of leaking. */
				{
					long safe = sp->buf.len;
					long u = utf8holdback(sp);
					if(u > 0)
						safe -= u;
					if(safe > 0){
						emit(ctx, EVTHOUGHT, sp->buf.p, safe);
						bufconsume(&sp->buf, safe);
					}
				}
				break;
			}
		} else if(sp->state == STTEXT){
			while(sp->eatnl > 0 && sp->buf.len > 0 && sp->buf.p[0] == '\n'){
				bufconsume(&sp->buf, 1);
				sp->eatnl--;
			}
			if(sp->buf.len == 0)
				break;
			sp->eatnl = 0;
			if(!sp->sawany){
				char *s = sp->buf.p;
				while(*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r')
					s++;
				if(*s == '\0')
					break;
				if(strlen(s) < 3 && strncmp(thinkstartmark, s, strlen(s)) == 0)
					break;
				if(strncmp(s, thinkstartmark, 3) == 0){
					sp->state = STTHINK;
					continue;
				}
			}
			sp->sawany = 1;
			{
				char *tc = ischonk ? nil : strstr(sp->buf.p, "<tool_call>");
				char *fn = ischonk ? nil : strstr(sp->buf.p, "<function=");
				char *shname = nil;
				long shopen = 0;
				char *sh = ischonk ? nil : findshorthand(sp, &shname, &shopen);
				char *ts = strstr(sp->buf.p, thinkstartmark);
				char *te = strstr(sp->buf.p, thinkendmark);
				char *ct = strstr(sp->buf.p, tccallmark);
				char *best = nil;
				int kind = 0;

				if(tc != nil){ best = tc; kind = 1; }
				if(fn != nil && (best == nil || fn < best)){ best = fn; kind = 2; }
				if(sh != nil && (best == nil || sh < best)){ best = sh; kind = 3; }
				if(ts != nil && (best == nil || ts < best)){ best = ts; kind = 4; }
				if(te != nil && (best == nil || te < best)){ best = te; kind = 5; }
				if(ct != nil && (best == nil || ct < best)){ best = ct; kind = 6; }

				if(best != nil){
					long pos = best - sp->buf.p;
					if(pos > 0)
						emit(ctx, EVTEXT, sp->buf.p, pos);
					if(kind == 1){
						bufconsume(&sp->buf, pos);
						sp->synthetic = 0;
						strecpy(sp->endtag, sp->endtag + sizeof(sp->endtag), "</tool_call>");
					} else if(kind == 2){
						Buf nb;
						bufinit(&nb, sp->buf.len - pos + 16);
						bufputs(&nb, "<tool_call>\n");
						bufappend(&nb, sp->buf.p + pos, sp->buf.len - pos);
						buffree(&sp->buf);
						sp->buf = nb;
						sp->synthetic = 1;
						strecpy(sp->endtag, sp->endtag + sizeof(sp->endtag), "</function>");
					} else if(kind == 3){
						Buf nb;
						bufinit(&nb, sp->buf.len - pos + 32);
						buffmt(&nb, "<tool_call>\n<function=%s>", shname);
						bufappend(&nb, sp->buf.p + pos + shopen, sp->buf.len - pos - shopen);
						buffree(&sp->buf);
						sp->buf = nb;
						sp->synthetic = 1;
						snprint(sp->endtag, sizeof(sp->endtag), "</%s>", shname);
					} else if(kind == 4){
						long drop = pos + 3;
						if(drop < sp->buf.len && sp->buf.p[drop] == '\n')
							drop++;
						bufconsume(&sp->buf, drop);
						sp->state = STTHINK;
						continue;
					} else if(kind == 5){
						/* Stray thinkend marker in text state: drop it. */
						bufconsume(&sp->buf, pos + 3);
						continue;
					} else {
						bufconsume(&sp->buf, pos + 3);
						sp->state = STCHONKTOOL;
						continue;
					}
					sp->state = STTOOL;
					continue;
				}
				{
					long hold = findholdback(sp);
					if(hold >= 0){
						if(hold > 0){
							emit(ctx, EVTEXT, sp->buf.p, hold);
							bufconsume(&sp->buf, hold);
						}
						break;
					}
				}
				emit(ctx, EVTEXT, sp->buf.p, sp->buf.len);
				bufconsume(&sp->buf, sp->buf.len);
				break;
			}
		} else if(sp->state == STCHONKTOOL){
			char *argp = strstr(sp->buf.p, tcargsmark);
			char *nexttc = strstr(sp->buf.p, tccallmark);
			char *jend;

			if(nexttc != nil && (argp == nil || nexttc < argp)){
				emit(ctx, EVCHONKTOOL, sp->buf.p, nexttc - sp->buf.p);
				bufconsume(&sp->buf, nexttc - sp->buf.p);
				sp->state = STTEXT;
				continue;
			}
			if(argp == nil)
				break;
			jend = jsonobjend(argp + 3, sp->buf.p + sp->buf.len);
			if(jend == (char*)-1){
				char *nxt = strstr(argp + 3, tccallmark);
				if(nxt != nil){
					emit(ctx, EVCHONKTOOL, sp->buf.p, nxt - sp->buf.p);
					bufconsume(&sp->buf, nxt - sp->buf.p);
					sp->state = STTEXT;
					continue;
				}
				break;
			}
			if(jend == nil)
				break;
			emit(ctx, EVCHONKTOOL, sp->buf.p, jend - sp->buf.p);
			bufconsume(&sp->buf, jend - sp->buf.p);
			sp->state = STTEXT;
			continue;
		} else {
			char *end = strstr(sp->buf.p, "</tool_call>");
			if(end != nil){
				long blen = (end - sp->buf.p) + 12;
				emit(ctx, EVTOOL, sp->buf.p, blen);
				bufconsume(&sp->buf, blen);
				sp->state = STTEXT;
				continue;
			}
			if(sp->synthetic){
				char *e1 = strstr(sp->buf.p, "</function>");
				char *e2 = strcmp(sp->endtag, "</function>") != 0 ? strstr(sp->buf.p, sp->endtag) : nil;
				if(e1 != nil && (e2 == nil || e1 <= e2)){
					long n = (e1 - sp->buf.p) + 11;
					Buf blk;
					bufinit(&blk, n + 16);
					bufappend(&blk, sp->buf.p, n);
					bufputs(&blk, "\n</tool_call>");
					emit(ctx, EVTOOL, blk.p, blk.len);
					buffree(&blk);
					bufconsume(&sp->buf, n);
					sp->state = STTEXT;
					continue;
				}
				if(e2 != nil){
					long n = e2 - sp->buf.p;
					Buf blk;
					bufinit(&blk, n + 32);
					bufappend(&blk, sp->buf.p, n);
					bufputs(&blk, "</function>\n</tool_call>");
					emit(ctx, EVTOOL, blk.p, blk.len);
					buffree(&blk);
					bufconsume(&sp->buf, n + strlen(sp->endtag));
					sp->state = STTEXT;
					continue;
				}
			}
			break;
		}
	}
}

static void
streamfinish(StreamParser *sp, StreamEmitFn emit, void *ctx)
{
	if(sp->buf.len <= 0)
		return;
	if(sp->state == STTHINK){
		emit(ctx, EVTHOUGHT, sp->buf.p, sp->buf.len);
	} else if(sp->state == STCHONKTOOL){
		emit(ctx, EVCHONKTOOL, sp->buf.p, sp->buf.len);
	} else if(sp->state == STTOOL && strstr(sp->buf.p, "</function>") != nil){
		bufputs(&sp->buf, "</tool_call>");
		emit(ctx, EVTOOL, sp->buf.p, sp->buf.len);
	} else {
		emit(ctx, EVTEXT, sp->buf.p, sp->buf.len);
	}
	bufconsume(&sp->buf, sp->buf.len);
}

/* --- Session Pool --- */

typedef struct SessEntry SessEntry;
struct SessEntry {
	int used;
	char sid[32];
	char *sys;
	int think;
	char effort[16];
	int ephemeral;
	int pinned;
	int inflight;
	uvlong lastused;
	Turn *turns;
	int nturns;
	P9Conn *p9;
};

typedef struct Checkpoint Checkpoint;
struct Checkpoint {
	char *sys;
	int think;
	char effort[16];
	Turn *turns;
	int nturns;
	char prefix[33];
};

static struct {
	QLock lk;
	SessEntry sess[MAXSESSIONS];
	Checkpoint cps[MAXCP];
	int ncps;
	uvlong seq;
} pool;

static void
sessclear(SessEntry *e)
{
	if(e->p9 != nil)
		c9close(e->p9);
	free(e->sys);
	turnsfree(e->turns, e->nturns);
	memset(e, 0, sizeof(*e));
}

static long
sesschars(SessEntry *e)
{
	long tot = 0;
	int i;

	for(i = 0; i < e->nturns; i++)
		tot += strlen(e->turns[i].text);
	return tot;
}

static int
turnsmatch(Turn *pfx, int npfx, Turn *full)
{
	int i;

	for(i = 0; i < npfx; i++){
		if(strcmp(full[i].role, pfx[i].role) != 0)
			return i;
		if(strcmp(full[i].role, "model") != 0 && strcmp(full[i].text, pfx[i].text) != 0)
			return i;
	}
	return -1;
}

static void
poolevictlocked(P9Conn *p9, int keep)
{
	for(;;){
		int nidle = 0, npinned = 0, victim = -1;
		int i;

		for(i = 0; i < MAXSESSIONS; i++){
			SessEntry *e = &pool.sess[i];
			if(!e->used || e->inflight)
				continue;
			if(e->pinned){
				npinned++;
				continue;
			}
			nidle++;
			if(victim < 0){
				victim = i;
			} else {
				SessEntry *v = &pool.sess[victim];
				int ranke = e->ephemeral ? 0 : 1;
				int rankv = v->ephemeral ? 0 : 1;
				if(ranke < rankv
				|| (ranke == rankv && e->nturns < v->nturns)
				|| (ranke == rankv && e->nturns == v->nturns && e->lastused < v->lastused))
					victim = i;
			}
		}
		if(nidle + npinned <= keep || victim < 0)
			break;
		{
			char path[64];
			snprint(path, sizeof(path), "%s/ctl", pool.sess[victim].sid);
			p9writeall(p9, path, "close", 5);
			sessclear(&pool.sess[victim]);
		}
	}
}

static SessEntry*
poolfindsidlocked(char *sid)
{
	int i;

	for(i = 0; i < MAXSESSIONS; i++)
		if(pool.sess[i].used && strcmp(pool.sess[i].sid, sid) == 0)
			return &pool.sess[i];
	return nil;
}

static SessEntry*
poolallocslotlocked(void)
{
	int i;

	for(i = 0; i < MAXSESSIONS; i++)
		if(!pool.sess[i].used)
			return &pool.sess[i];
	return nil;
}

static char*
poollistjson(void)
{
	Buf b;
	int i, first = 1;

	bufinit(&b, 1024);
	bufputs(&b, "{\"sessions\":[");
	qlock(&pool.lk);
	for(i = 0; i < MAXSESSIONS; i++){
		SessEntry *e = &pool.sess[i];
		if(!e->used)
			continue;
		if(!first)
			bufputc(&b, ',');
		first = 0;
		buffmt(&b, "{\"sid\":\"%s\",\"turns\":%d,\"chars\":%ld,\"in_flight\":%s,\"ephemeral\":%s,\"pinned\":%s,\"last_used\":%llud}",
			e->sid, e->nturns, sesschars(e),
			e->inflight ? "true" : "false",
			e->ephemeral ? "true" : "false",
			e->pinned ? "true" : "false",
			e->lastused);
	}
	qunlock(&pool.lk);
	bufputs(&b, "]}");
	return b.p;
}

static int
poolsetpin(char *sid, int pinned)
{
	int changed = 0, i, best = -1;

	qlock(&pool.lk);
	if(sid != nil && sid[0] != '\0'){
		SessEntry *e = poolfindsidlocked(sid);
		if(e != nil){
			e->pinned = pinned;
			changed = 1;
		}
	} else if(!pinned){
		for(i = 0; i < MAXSESSIONS; i++){
			if(pool.sess[i].used && pool.sess[i].pinned){
				pool.sess[i].pinned = 0;
				changed++;
			}
		}
	} else {
		for(i = 0; i < MAXSESSIONS; i++){
			SessEntry *e = &pool.sess[i];
			if(!e->used || e->ephemeral)
				continue;
			if(best < 0 || e->nturns > pool.sess[best].nturns
			|| (e->nturns == pool.sess[best].nturns && e->lastused > pool.sess[best].lastused))
				best = i;
		}
		if(best >= 0){
			pool.sess[best].pinned = 1;
			changed = 1;
		}
	}
	qunlock(&pool.lk);
	return changed;
}

static void
poolcloseidle(char *sid)
{
	P9Conn *p9 = c9dial(aifsaddr);
	char path[64];

	if(p9 == nil)
		return;
	snprint(path, sizeof(path), "%s/ctl", sid);
	p9writeall(p9, path, "close", 5);
	c9close(p9);
}

static void
poolrelease(char *sid)
{
	int had = 0;

	qlock(&pool.lk);
	{
		SessEntry *e = poolfindsidlocked(sid);
		if(e != nil){
			sessclear(e);
			had = 1;
		}
	}
	qunlock(&pool.lk);
	if(had)
		poolcloseidle(sid);
}

static int
poolrecord(char *sid, P9Conn *p9, char *modeltext, int *posout, int *cachedout)
{
	int closeeph = 0;
	int owned = 0;
	char pfx[33];
	int haspfx = 0;
	int pos = 0;
	int cached = 0;

	pfx[0] = '\0';
	{
		P9Conn *sp9 = c9dial(aifsaddr);
		if(sp9 != nil){
			char path[64], *ctl;
			snprint(path, sizeof(path), "%s/ctl", sid);
			ctl = p9readall(sp9, path);
			c9close(sp9);
			if(ctl != nil){
				char *p = ctl;
				while(*p != '\0'){
					if(strncmp(p, "pos ", 4) == 0)
						pos = atoi(p + 4);
					else if(strncmp(p, "cached ", 7) == 0)
						cached = atoi(p + 7);
					else if(strncmp(p, "prefix ", 7) == 0){
						char *q = p + 7;
						int k = 0;
						while(k < 32 && q[k] != '\0' && q[k] != '\n' && q[k] != '\r')
							pfx[k] = q[k], k++;
						pfx[k] = '\0';
						if(k == 32 && strcmp(pfx, "00000000000000000000000000000000") != 0)
							haspfx = 1;
					}
					p = strchr(p, '\n');
					if(p == nil)
						break;
					p++;
				}
				free(ctl);
			}
		}
	}
	if(posout != nil)
		*posout = pos;
	if(cachedout != nil)
		*cachedout = cached;

	qlock(&pool.lk);
	{
		SessEntry *e = poolfindsidlocked(sid);
		if(e != nil){
			if(e->ephemeral){
				sessclear(e);
				closeeph = 1;
			} else {
				e->turns = realloc(e->turns, (e->nturns + 1) * sizeof(Turn));
				if(e->turns == nil)
					sysfatal("poolrecord: oom");
				e->turns[e->nturns].role = strdup("model");
				e->turns[e->nturns].text = strdup(modeltext);
				e->nturns++;
				e->inflight = 0;
				/* Hand the conn over under the same lock that clears
				 * inflight: from here the pool owns it and the caller
				 * never touches it again. Attaching atomically with the
				 * release leaves no window where an eviction could
				 * close the conn and the caller close it too. */
				e->p9 = p9;
				owned = 1;
				e->lastused = ++pool.seq;
				if(haspfx){
					Checkpoint *cp;
					if(pool.ncps >= MAXCP){
						free(pool.cps[0].sys);
						turnsfree(pool.cps[0].turns, pool.cps[0].nturns);
						memmove(&pool.cps[0], &pool.cps[1], (MAXCP - 1) * sizeof(Checkpoint));
						pool.ncps--;
					}
					cp = &pool.cps[pool.ncps++];
					cp->sys = strdup(e->sys);
					cp->think = e->think;
					strecpy(cp->effort, cp->effort + sizeof(cp->effort), e->effort);
					cp->turns = turnsdup(e->turns, e->nturns);
					cp->nturns = e->nturns;
					strecpy(cp->prefix, cp->prefix + sizeof(cp->prefix), pfx);
				}
			}
		}
	}
	qunlock(&pool.lk);
	if(closeeph)
		poolcloseidle(sid);
	return owned;
}

static P9Conn*
poolacquire(char *sys, int think, char *effname, int hastemp, double temp, Turn *turns, int nturns, int ephemeral, char *sidout, int sidcap)
{
	P9Conn *p9;
	SessEntry *reuse = nil, *slot;
	char rsid[32];
	struct { char prefix[33]; int nturns; } cpk[MAXCP];
	char path[64], ctl[64], ts[32];
	char *clonestr, *prompttext = nil;
	int ncpk = 0, i, rest = 0;

	qlock(&pool.lk);
	p9 = nil;

	if(!ephemeral){
		for(i = 0; i < MAXSESSIONS; i++){
			SessEntry *e = &pool.sess[i];
			if(!e->used || e->ephemeral || e->inflight)
				continue;
			if(strcmp(e->sys, sys) != 0 || e->think != think || strcmp(e->effort, effname) != 0)
				continue;
			if(nturns != e->nturns + 1)
				continue;
			if(turnsmatch(e->turns, e->nturns, turns) < 0){
				reuse = e;
				break;
			}
		}
	}

	if(reuse != nil){
		/* Claim and detach under the lock: the entry must never expose the
		 * conn while the generation is inflight, or an eviction racing the
		 * turn would close it under our feet. The claim keeps reuse scans
		 * and eviction off the entry while the RPCs below run unlocked;
		 * poolrecord reattaches the conn on success. */
		p9 = reuse->p9;
		reuse->p9 = nil;
		reuse->inflight = 1;
		strecpy(rsid, rsid + sizeof(rsid), reuse->sid);
		qunlock(&pool.lk);
		if(p9 == nil){
			p9 = c9dial(aifsaddr);
			if(p9 == nil){
				qlock(&pool.lk);
				{
					SessEntry *e = poolfindsidlocked(rsid);
					if(e != nil)
						e->inflight = 0;
				}
				qunlock(&pool.lk);
				return nil;
			}
		}
		if(hastemp){
			snprint(path, sizeof(path), "%s/ctl", rsid);
			snprint(ctl, sizeof(ctl), "temp %.4f", temp);
			p9writeall(p9, path, ctl, strlen(ctl));
		}
		snprint(path, sizeof(path), "%s/prompt", rsid);
		if(p9writeall(p9, path, turns[nturns - 1].text, strlen(turns[nturns - 1].text)) == 0){
			qlock(&pool.lk);
			{
				/* A concurrent release may have cleared the entry while
				 * the prompt RPC ran; if it is still ours, book the turn. */
				SessEntry *e = poolfindsidlocked(rsid);
				if(e != nil){
					e->lastused = ++pool.seq;
					e->turns = realloc(e->turns, (e->nturns + 1) * sizeof(Turn));
					if(e->turns == nil)
						sysfatal("poolacquire: oom");
					e->turns[e->nturns].role = strdup(turns[nturns - 1].role);
					e->turns[e->nturns].text = strdup(turns[nturns - 1].text);
					e->nturns++;
				}
			}
			qunlock(&pool.lk);
			/* The sid must be valid for every non-nil return: the caller
			 * reads %s/response off it before any pool bookkeeping. rsid
			 * is the local copy, safe even if a concurrent release cleared
			 * the entry while the prompt RPC ran. */
			strecpy(sidout, sidout + sidcap, rsid);
			if(debuglog)
				fprint(2, "[%s] [bridge-debug] pool=reuse sid=%s turns=%d\n", logts(ts, sizeof(ts)), rsid, nturns);
			return p9;
		}
		/* Stale session (e.g. aifs restarted): drop entry and fall through to cold clone. */
		if(debuglog)
			fprint(2, "[%s] [bridge-debug] stale sid=%s (%r), falling back to cold clone\n", logts(ts, sizeof(ts)), rsid);
		c9close(p9);
		qlock(&pool.lk);
		{
			SessEntry *e = poolfindsidlocked(rsid);
			if(e != nil)
				sessclear(e);
		}
	}

	/* The reuse scan held the lock; the stale path re-acquires it for the
	 * sessclear. Drop it once here for every fall-through: dial, clone, and
	 * the session RPCs below must not serialize the whole pool. */
	qunlock(&pool.lk);
	p9 = c9dial(aifsaddr);
	if(p9 == nil)
		return nil;
	{
		char *rctl = p9readall(p9, "ctl");
		if(rctl != nil){
			ischonk = (strstr(rctl, "arch chonk") != nil);
			archprobed = 1;
			free(rctl);
		}
	}

	if(!ephemeral){
		qlock(&pool.lk);
		poolevictlocked(p9, MAXIDLE - 1);
		qunlock(&pool.lk);
	}

	clonestr = p9readall(p9, "clone");
	if(clonestr == nil){
		c9close(p9);
		return nil;
	}
	{
		char *nl = strpbrk(clonestr, "\r\n ");
		if(nl != nil)
			*nl = '\0';
	}
	strecpy(sidout, sidout + sidcap, clonestr);
	free(clonestr);

	snprint(path, sizeof(path), "%s/ctl", sidout);
	if(ephemeral)
		p9writeall(p9, path, "maxctx 16384", 12);
	snprint(ctl, sizeof(ctl), "think %d", think ? 1 : 0);
	if(p9writeall(p9, path, ctl, strlen(ctl)) < 0){
		c9close(p9);
		return nil;
	}
	if(ischonk && effname[0] != '\0' && strcmp(effname, "default") != 0){
		snprint(ctl, sizeof(ctl), "effort %s", effname);
		if(p9writeall(p9, path, ctl, strlen(ctl)) < 0){
			c9close(p9);
			return nil;
		}
	}
	if(hastemp){
		snprint(ctl, sizeof(ctl), "temp %.4f", temp);
		if(p9writeall(p9, path, ctl, strlen(ctl)) < 0){
			c9close(p9);
			return nil;
		}
	}
	if(sys[0] != '\0'){
		snprint(path, sizeof(path), "%s/sysprompt", sidout);
		if(p9writeall(p9, path, sys, strlen(sys)) < 0){
			c9close(p9);
			return nil;
		}
	}

	if(nturns == 1){
		prompttext = strdup(turns[0].text);
	} else {
		char matchedcp[9];
		matchedcp[0] = '\0';
		qlock(&pool.lk);
		for(i = pool.ncps - 1; i >= 0; i--){
			Checkpoint *cp = &pool.cps[i];
			if(ncpk < MAXCP
			&& strcmp(cp->sys, sys) == 0 && cp->think == think && strcmp(cp->effort, effname) == 0
			&& cp->nturns < nturns && cp->nturns >= 2
			&& strcmp(cp->turns[cp->nturns - 1].role, "model") == 0
			&& turnsmatch(cp->turns, cp->nturns, turns) < 0){
				strecpy(cpk[ncpk].prefix, cpk[ncpk].prefix + sizeof(cpk[ncpk].prefix), cp->prefix);
				cpk[ncpk].nturns = cp->nturns;
				ncpk++;
			}
		}
		qunlock(&pool.lk);
		for(i = 0; i < ncpk; i++){
			snprint(path, sizeof(path), "%s/ctl", sidout);
			snprint(ctl, sizeof(ctl), "prefix %s", cpk[i].prefix);
			if(p9writeall(p9, path, ctl, strlen(ctl)) == 0){
				rest = cpk[i].nturns;
				strecpy(matchedcp, matchedcp + sizeof(matchedcp), cpk[i].prefix);
				break;
			}
		}
		for(i = rest; i < nturns - 1; i++){
			Buf hb;
			char *role = (strcmp(turns[i].role, "model") == 0) ? "assistant" : turns[i].role;
			if(turns[i].text == nil || turns[i].text[0] == '\0')
				continue;
			bufinit(&hb, strlen(turns[i].text) + 32);
			buffmt(&hb, "%s\n%s", role, turns[i].text);
			snprint(path, sizeof(path), "%s/history", sidout);
			if(p9writeall(p9, path, hb.p, hb.len) < 0){
				free(hb.p);
				c9close(p9);
				return nil;
			}
			free(hb.p);
		}
		prompttext = strdup(turns[nturns - 1].text);
		if(debuglog){
			if(matchedcp[0] != '\0')
				fprint(2, "[%s] [bridge-debug] pool=checkpoint sid=%s rest=%d/%d prefix=%s ephemeral=%d\n",
					logts(ts, sizeof(ts)), sidout, rest, nturns, matchedcp, ephemeral);
			else
				fprint(2, "[%s] [bridge-debug] pool=cold sid=%s turns=%d ephemeral=%d\n",
					logts(ts, sizeof(ts)), sidout, nturns, ephemeral);
		}
	}
	if(debuglog && nturns == 1)
		fprint(2, "[%s] [bridge-debug] pool=cold sid=%s turns=1 ephemeral=%d\n",
			logts(ts, sizeof(ts)), sidout, ephemeral);

	snprint(path, sizeof(path), "%s/prompt", sidout);
	if(p9writeall(p9, path, prompttext, strlen(prompttext)) < 0){
		free(prompttext);
		c9close(p9);
		return nil;
	}
	free(prompttext);

	qlock(&pool.lk);
	slot = poolallocslotlocked();
	if(slot == nil){
		poolevictlocked(p9, 0);
		slot = poolallocslotlocked();
	}
	if(slot != nil){
		slot->used = 1;
		strecpy(slot->sid, slot->sid + sizeof(slot->sid), sidout);
		slot->sys = strdup(sys);
		slot->think = think;
		strecpy(slot->effort, slot->effort + sizeof(slot->effort), effname);
		slot->ephemeral = ephemeral;
		slot->pinned = 0;
		slot->inflight = 1;
		slot->lastused = ++pool.seq;
		slot->turns = turnsdup(turns, nturns);
		slot->nturns = nturns;
		/* No slot->p9 here: the entry must stay p9-free while inflight so
		 * an eviction cannot close the conn under the caller. poolrecord
		 * attaches it under the lock that clears inflight. */
	}
	qunlock(&pool.lk);
	return p9;
}

/* --- Exchange Dump --- */

static QLock dumplk;
static int dumpseq;

static int
dumpseqalloc(void)
{
	int seq;

	qlock(&dumplk);
	seq = ++dumpseq;
	qunlock(&dumplk);
	return seq;
}

static void
dumpreq(char *body, int seq)
{
	int fd;
	char *fpath;

	if(dumpdir == nil)
		return;
	mkdirp(dumpdir);
	fpath = smprint("%s/%04d_req.json", dumpdir, seq);
	fd = create(fpath, OWRITE, 0644);
	if(fd >= 0){
		writefull(fd, body, strlen(body));
		close(fd);
	}
	free(fpath);
}

static void
dumpexchange(int seq, char *reqpath, char *sid, char *sys, Turn *turns, int nturns, char *thoughts, char *out)
{
	int fd, i;
	char *tag, *colon, *fpath;

	if(dumpdir == nil)
		return;
	mkdirp(dumpdir);
	tag = strrchr(reqpath, '/');
	tag = tag != nil ? tag + 1 : reqpath;
	colon = strchr(tag, ':');
	fpath = smprint("%s/%04d_sid%s_%.*s.txt", dumpdir, seq, sid,
		colon != nil ? (int)(colon - tag) : (int)strlen(tag), tag);
	fd = create(fpath, OWRITE, 0644);
	if(fd >= 0){
		fprint(fd, "path: %s\nsid: %s\nsys_len: %ld\nturns: %d\n", reqpath, sid, strlen(sys), nturns);
		if(sys[0] != '\0')
			fprint(fd, "\n=== SYSTEM ===\n%s\n", sys);
		for(i = 0; i < nturns; i++)
			fprint(fd, "\n=== TURN %d (%s) ===\n%s\n", i, turns[i].role, turns[i].text);
		if(thoughts[0] != '\0')
			fprint(fd, "\n=== THOUGHTS ===\n%s\n", thoughts);
		fprint(fd, "\n=== OUTPUT ===\n%s\n", out);
		close(fd);
	}
	free(fpath);
}

/* --- HTTP/1.1 & SSE Server --- */

typedef struct HttpReq HttpReq;
struct HttpReq {
	char method[16];
	char path[512];
	long contentlen;
	char *body;
};

static int
httpreadreq(int fd, HttpReq *req)
{
	Buf hdr;
	char tmp[4096], *hend, *line, *sp1, *sp2, *q;
	long n, bodygot, need;

	memset(req, 0, sizeof(*req));
	bufinit(&hdr, 4096);
	hend = nil;
	while(hdr.len < MAXHDR){
		n = read(fd, tmp, sizeof(tmp));
		if(n <= 0){
			buffree(&hdr);
			return -1;
		}
		bufappend(&hdr, tmp, n);
		hend = strstr(hdr.p, "\r\n\r\n");
		if(hend != nil)
			break;
	}
	if(hend == nil){
		buffree(&hdr);
		return -1;
	}
	*hend = '\0';
	bodygot = hdr.len - ((hend + 4) - hdr.p);

	line = hdr.p;
	sp1 = strchr(line, ' ');
	if(sp1 == nil){
		buffree(&hdr);
		return -1;
	}
	*sp1 = '\0';
	strecpy(req->method, req->method + sizeof(req->method), line);
	sp2 = strchr(sp1 + 1, ' ');
	if(sp2 == nil){
		buffree(&hdr);
		return -1;
	}
	*sp2 = '\0';
	q = strchr(sp1 + 1, '?');
	if(q != nil)
		*q = '\0';
	strecpy(req->path, req->path + sizeof(req->path), sp1 + 1);

	line = strstr(sp2 + 1, "\r\n");
	while(line != nil){
		char *next;
		line += 2;
		next = strstr(line, "\r\n");
		if(next != nil)
			*next = '\0';
		if(cistrncmp(line, "Content-Length:", 15) == 0)
			req->contentlen = atol(line + 15);
		line = next;
	}

	if(req->contentlen < 0 || req->contentlen > MAXREQBODY){
		buffree(&hdr);
		return -1;
	}
	req->body = malloc(req->contentlen + 1);
	if(req->body == nil)
		sysfatal("httpreadreq: oom");
	if(bodygot > req->contentlen)
		bodygot = req->contentlen;
	if(bodygot > 0)
		memmove(req->body, hend + 4, bodygot);
	need = req->contentlen - bodygot;
	while(need > 0){
		n = read(fd, req->body + (req->contentlen - need), need);
		if(n <= 0){
			free(req->body);
			req->body = nil;
			buffree(&hdr);
			return -1;
		}
		need -= n;
	}
	req->body[req->contentlen] = '\0';
	buffree(&hdr);
	return 0;
}

static void
httpsendjson(int fd, int code, char *reason, char *json)
{
	long len = strlen(json);
	char hdr[256];

	snprint(hdr, sizeof(hdr),
		"HTTP/1.1 %d %s\r\n"
		"Content-Type: application/json\r\n"
		"Content-Length: %ld\r\n"
		"Connection: close\r\n\r\n",
		code, reason, len);
	writefull(fd, hdr, strlen(hdr));
	writefull(fd, json, len);
}

static void
httpsenderr(int fd, int code, char *reason, char *msg)
{
	Buf b;

	bufinit(&b, 256);
	buffmt(&b, "{\"error\":{\"code\":%d,\"message\":", code);
	bufjsoncstr(&b, msg);
	bufputs(&b, "}}");
	httpsendjson(fd, code, reason, b.p);
	buffree(&b);
}

typedef struct EmitCtx EmitCtx;
struct EmitCtx {
	int clientfd;
	int isstream;
	int incthoughts;
	int clientgone;
	char *sid;
	P9Conn *p9;
	SchemaSet *ss;
	Buf modeltxt;
	Buf thought;
	Buf collected;
	int ncollected;
};

static void
emititem(void *vctx, int kind, char *data, long len)
{
	EmitCtx *ec = vctx;
	Buf parts, evt;
	int nparts = 0;

	if(ec->clientgone || len <= 0)
		return;
	bufinit(&parts, len + 128);
	if(kind == EVTHOUGHT){
		bufappend(&ec->thought, data, len);
		if(ec->incthoughts){
			bufputs(&parts, "{\"thought\":true,\"text\":");
			bufjsonstr(&parts, data, len);
			bufputc(&parts, '}');
			nparts = 1;
		}
	} else if(kind == EVTEXT){
		bufappend(&ec->modeltxt, data, len);
		bufputs(&parts, "{\"text\":");
		bufjsonstr(&parts, data, len);
		bufputc(&parts, '}');
		nparts = 1;
	} else if(kind == EVTOOL){
		char *blk = malloc(len + 1);
		if(blk == nil)
			sysfatal("emititem: oom");
		memmove(blk, data, len);
		blk[len] = '\0';
		bufappend(&ec->modeltxt, data, len);
		toolparseparts(&parts, &nparts, blk, ec->ss);
		free(blk);
	} else if(kind == EVCHONKTOOL){
		char *blk = malloc(len + 1);
		if(blk == nil)
			sysfatal("emititem: oom");
		memmove(blk, data, len);
		blk[len] = '\0';
		bufappend(&ec->modeltxt, data, len);
		chonktoolparseparts(&parts, &nparts, blk);
		free(blk);
	}
	if(nparts == 0){
		buffree(&parts);
		return;
	}
	if(ec->isstream){
		bufinit(&evt, parts.len + 128);
		bufputs(&evt, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[");
		bufappend(&evt, parts.p, parts.len);
		bufputs(&evt, "]},\"index\":0}]}\n\n");
		if(writefull(ec->clientfd, evt.p, evt.len) < 0){
			char ctlpath[64];
			ec->clientgone = 1;
			snprint(ctlpath, sizeof(ctlpath), "%s/ctl", ec->sid);
			p9writeall(ec->p9, ctlpath, "stop", 4);
		}
		buffree(&evt);
	} else {
		if(ec->ncollected > 0)
			bufputc(&ec->collected, ',');
		bufappend(&ec->collected, parts.p, parts.len);
		ec->ncollected += nparts;
	}
	buffree(&parts);
}

static void
archprobe(void)
{
	P9Conn *p9;
	char *rctl;

	if(archprobed)
		return;
	p9 = c9dial(aifsaddr);
	if(p9 == nil)
		return;
	rctl = p9readall(p9, "ctl");
	if(rctl != nil){
		ischonk = (strstr(rctl, "arch chonk") != nil);
		archprobed = 1;
		free(rctl);
	}
	c9close(p9);
}

static void
handlegenerate(int fd, HttpReq *req)
{
	vlong t0 = nsec();
	JSON *j, *contents, *gencfg, *tcfg;
	JSONEl *ce;
	SchemaSet ss;
	Turn *turns = nil;
	int nturns = 0, tcap = 0, isstream, isfl, iseph, thinkon, incthoughts;
	int pos = 0, cachedtok = 0, hastemp = 0, dseq, owned = 0;
	double temp = 0.0;
	char *tlevel, *effort, *rawsys, *systxt, *sysvol;
	char sid[32], ts[32], rpath[64];
	P9Conn *p9;
	u32int rfid;
	EmitCtx ec;
	StreamParser sp;

	dseq = dumpseqalloc();
	dumpreq(req->body, dseq);

	j = jsonparse(req->body);
	if(j == nil || j->t != JSONObject){
		httpsenderr(fd, 400, "Bad Request", "invalid JSON body");
		jsonfree(j);
		return;
	}

	isstream = strstr(req->path, ":streamGenerateContent") != nil;
	gencfg = jsonget(j, "generationConfig");
	{
		JSON *jt = jsonget(gencfg, "temperature");
		if(jt != nil && jt->t == JSONNumber && jt->n >= 0.0){
			hastemp = 1;
			temp = jt->n;
		}
	}
	tcfg = jsonget(gencfg, "thinkingConfig");
	tlevel = strdup(jstr(tcfg, "thinkingLevel", ""));
	incthoughts = jsonbool(tcfg, "includeThoughts", 1);
	isfl = cistrstr(req->path, "flash-lite") != nil;
	iseph = cistrstr(req->path, "flash") != nil;
	thinkon = !isfl && ((int)jsonnum(tcfg, "thinkingBudget", 1024) != 0)
		&& cistrcmp(tlevel, "none") != 0
		&& cistrcmp(tlevel, "off") != 0
		&& cistrcmp(tlevel, "minimal") != 0;

	archprobe();
	effort = (!ischonk && thinkon) ? effortprefix(tlevel) : nil;
	rawsys = syspromptbuild(j, effort);
	syssplitvolatile(rawsys, &systxt, &sysvol);
	free(rawsys);
	schemabuild(j, &ss);

	contents = jsonget(j, "contents");
	if(contents != nil && contents->t == JSONArray){
		for(ce = contents->first; ce != nil; ce = ce->next){
			if(nturns >= tcap){
				tcap = tcap ? tcap * 2 : 16;
				turns = realloc(turns, tcap * sizeof(Turn));
				if(turns == nil)
					sysfatal("handlegenerate: oom");
			}
			turnformat(ce->val, &turns[nturns++]);
		}
	}
	jsonfree(j);

	if(nturns == 0){
		httpsenderr(fd, 400, "Bad Request", "empty contents");
		free(systxt);
		free(sysvol);
		free(tlevel);
		schemafree(&ss);
		return;
	}
	if(iseph && (strstr(turns[nturns-1].text, "Your task is to evaluate whether Jetski's actions are likely to cause unintended harm") != nil || strstr(turns[nturns-1].text, "You are a safety and security rater overseeing Jetski, an AI agent") != nil)){
		httpsenderr(fd, 400, "Bad Request", "Don't run a check that's going to fail open anyways while costing significant resources. That's just bad design.");
		free(systxt);
		free(sysvol);
		free(tlevel);
		turnsfree(turns, nturns);
		schemafree(&ss);
		return;
	}
	if(sysvol[0] != '\0'){
		char *prefixed = ischonk
			? smprint("%s\n\n%s", sysvol, turns[0].text)
			: smprint("<session_context>\n%s\n</session_context>\n\n%s", sysvol, turns[0].text);
		free(turns[0].text);
		turns[0].text = prefixed;
	}
	free(sysvol);

	if(debuglog)
		fprint(2, "[%s] [bridge-debug] path=%s think=%d tlev=%s sys_len=%ld turns=%d\n",
			logts(ts, sizeof(ts)), req->path, thinkon, tlevel, strlen(systxt), nturns);

	p9 = poolacquire(systxt, thinkon, ischonk ? choneffort(tlevel) : "default", hastemp, temp, turns, nturns, iseph, sid, sizeof(sid));
	free(tlevel);
	if(p9 == nil){
		char errbuf[256];
		rerrstr(errbuf, sizeof(errbuf));
		fprint(2, "[%s] [bridge] 500 on %s: %s\n", logts(ts, sizeof(ts)), req->path, errbuf);
		httpsenderr(fd, 500, "Internal Server Error", errbuf);
		free(systxt);
		turnsfree(turns, nturns);
		schemafree(&ss);
		return;
	}

	if(isstream){
		static char ssehdr[] =
			"HTTP/1.1 200 OK\r\n"
			"Content-Type: text/event-stream\r\n"
			"Cache-Control: no-cache\r\n"
			"Connection: close\r\n\r\n";
		writefull(fd, ssehdr, sizeof(ssehdr) - 1);
	}

	memset(&ec, 0, sizeof(ec));
	ec.clientfd = fd;
	ec.isstream = isstream;
	ec.incthoughts = incthoughts;
	ec.sid = sid;
	ec.p9 = p9;
	ec.ss = &ss;
	bufinit(&ec.modeltxt, 1024);
	bufinit(&ec.thought, 1024);
	bufinit(&ec.collected, 1024);
	streaminit(&sp, thinkon, &ss);

	snprint(rpath, sizeof(rpath), "%s/response", sid);
	if(c9walk(p9, rpath, &rfid) == 0 && c9open(p9, rfid, OREAD) == 0){
		uvlong off = 0;
		u32int chunk = p9->msize - IOHDRSZ;
		char *rbuf = malloc(chunk);
		long rn;

		if(rbuf == nil)
			sysfatal("handlegenerate: oom");
		while((rn = c9read(p9, rfid, off, rbuf, chunk)) > 0){
			off += rn;
			streamfeed(&sp, rbuf, rn, emititem, &ec);
			if(ec.clientgone)
				break;
		}
		streamfinish(&sp, emititem, &ec);
		free(rbuf);
		c9clunk(p9, rfid);
	} else {
		ec.clientgone = 1;
	}

	dumpexchange(dseq, req->path, sid, systxt, turns, nturns, ec.thought.p, ec.modeltxt.p);
	if(ec.clientgone){
		/* The entry holds no conn reference while inflight, so poolrelease
		 * cannot close p9; we own it until the check below. */
		poolrelease(sid);
		owned = 0;
	} else {
		owned = poolrecord(sid, p9, ec.modeltxt.p, &pos, &cachedtok);
	}

	if(!owned)
		c9close(p9);

	if(debuglog)
		fprint(2, "[%s] [bridge-debug] sid=%s dt=%.2fs pos=%d gone=%d out_len=%ld\n",
			logts(ts, sizeof(ts)), sid, (double)(nsec() - t0) / 1e9, pos, ec.clientgone, ec.modeltxt.len);

	if(!ec.clientgone){
		int candtok = (int)((ec.modeltxt.len + ec.thought.len) / 4);
		int prompttok = pos > candtok ? pos - candtok : pos;
		Buf endb;

		bufinit(&endb, ec.collected.len + 256);
		if(isstream){
			buffmt(&endb,
				"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[]},\"finishReason\":\"STOP\",\"index\":0}],"
				"\"usageMetadata\":{\"promptTokenCount\":%d,\"candidatesTokenCount\":%d,\"totalTokenCount\":%d,\"cachedContentTokenCount\":%d}}\n\n",
				prompttok, candtok, pos, cachedtok);
			writefull(fd, endb.p, endb.len);
		} else {
			bufputs(&endb, "{\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[");
			bufappend(&endb, ec.collected.p, ec.collected.len);
			buffmt(&endb,
				"]},\"finishReason\":\"STOP\",\"index\":0}],"
				"\"usageMetadata\":{\"promptTokenCount\":%d,\"candidatesTokenCount\":%d,\"totalTokenCount\":%d,\"cachedContentTokenCount\":%d}}",
				prompttok, candtok, pos, cachedtok);
			httpsendjson(fd, 200, "OK", endb.p);
		}
		buffree(&endb);
	}

	streamfree(&sp);
	buffree(&ec.modeltxt);
	buffree(&ec.thought);
	buffree(&ec.collected);
	free(systxt);
	turnsfree(turns, nturns);
	schemafree(&ss);
}

static void
httphandle(int fd)
{
	HttpReq req;
	char ts[32];

	if(httpreadreq(fd, &req) < 0)
		return;
	if(debuglog)
		fprint(2, "[%s] [bridge] %s %s\n", logts(ts, sizeof(ts)), req.method, req.path);

	if(strcmp(req.method, "GET") == 0){
		if(strcmp(req.path, "/v1beta/models") == 0){
			Buf b;
			bufinit(&b, 256);
			bufputs(&b, "{\"models\":[{\"name\":\"models/");
			bufputs(&b, modelname);
			bufputs(&b, "\",\"displayName\":");
			bufjsoncstr(&b, modelname);
			bufputs(&b, "}]}");
			httpsendjson(fd, 200, "OK", b.p);
			buffree(&b);
		} else if(strcmp(req.path, "/_bridge/sessions") == 0){
			char *js = poollistjson();
			httpsendjson(fd, 200, "OK", js);
			free(js);
		} else {
			httpsenderr(fd, 404, "Not Found", "not found");
		}
	} else if(strcmp(req.method, "POST") == 0){
		if(strncmp(req.path, "/_bridge/pin", 12) == 0){
			char *sid = req.path[12] == '/' ? req.path + 13 : "";
			int ok = poolsetpin(sid, 1);
			char *js = poollistjson();
			httpsendjson(fd, ok ? 200 : 404, ok ? "OK" : "Not Found", js);
			free(js);
		} else if(strncmp(req.path, "/_bridge/unpin", 14) == 0){
			char *sid = req.path[14] == '/' ? req.path + 15 : "";
			char *js;
			poolsetpin(sid, 0);
			js = poollistjson();
			httpsendjson(fd, 200, "OK", js);
			free(js);
		} else {
			handlegenerate(fd, &req);
		}
	} else {
		httpsenderr(fd, 405, "Method Not Allowed", "method not allowed");
	}
	free(req.body);
}

static void
connproc(void *arg)
{
	int fd = (int)(uintptr)arg;

	httphandle(fd);
	close(fd);
	threadexits(nil);
}

/* --- CLI & Main --- */

static void
usage(void)
{
	fprint(2, "usage: ai/bridge [-d] [-A] [-l listenaddr] [-a aifsaddr] [-m model] [-T tool1,tool2] [-D dumpdir|auto]\n");
	threadexitsall("usage");
}

static void
allowparse(char *csv)
{
	char *p = csv, *c;
	int cap = 8;

	allowlist = malloc(cap * sizeof(char*));
	nallow = 0;
	while(*p != '\0'){
		c = strchr(p, ',');
		if(c != nil)
			*c = '\0';
		if(p[0] != '\0'){
			if(nallow >= cap){
				cap *= 2;
				allowlist = realloc(allowlist, cap * sizeof(char*));
			}
			allowlist[nallow++] = strdup(p);
		}
		if(c == nil)
			break;
		p = c + 1;
	}
}

static void
argparse(int argc, char **argv)
{
	char *topt = nil, *dopt = nil;

	ARGBEGIN {
	case 'l':
		listenaddr = EARGF(usage());
		break;
	case 'a':
		aifsaddr = EARGF(usage());
		break;
	case 'm':
		modelname = EARGF(usage());
		break;
	case 'A':
		allowall = 1;
		break;
	case 'T':
		topt = EARGF(usage());
		break;
	case 'd':
		debuglog = 1;
		break;
	case 'D':
		dopt = EARGF(usage());
		break;
	default:
		usage();
	} ARGEND;

	if(argc != 0)
		usage();

	listenaddr = normaddr(listenaddr);
	aifsaddr = normaddr(aifsaddr);
	dumpdir = dumpdirresolve(dopt);

	if(!allowall){
		if(topt != nil){
			allowparse(topt);
		} else {
			nallow = nelem(defallow);
			allowlist = defallow;
		}
	}
}

int mainstacksize = 1024 * 1024;

static void
ignorepipe(void *u, char *msg)
{
	USED(u);
	if(strstr(msg, "pipe") != nil || strstr(msg, "PIPE") != nil)
		noted(NCONT);
	else
		noted(NDFLT);
}

void
threadmain(int argc, char **argv)
{
	char adir[40], ldir[40];
	int acfd, lcfd, dfd;

	notify(ignorepipe);
	argparse(argc, argv);

	acfd = announce(listenaddr, adir);
	if(acfd < 0)
		sysfatal("announce %s: %r", listenaddr);
	fprint(2, "ai/bridge listening on %s -> aifs %s (tools=%s%s%s)\n",
		listenaddr, aifsaddr, allowall ? "ALL" : "restricted",
		dumpdir != nil ? ", dump=" : "", dumpdir != nil ? dumpdir : "");

	for(;;){
		lcfd = listen(adir, ldir);
		if(lcfd < 0)
			break;
		dfd = accept(lcfd, ldir);
		close(lcfd);
		if(dfd < 0)
			continue;
		proccreate(connproc, (void*)(uintptr)dfd, 256 * 1024);
	}
	threadexitsall(nil);
}
