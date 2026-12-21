#define _GNU_SOURCE
#include <assert.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/*
 * Standalone CPU-only runtime for Mistral-5-Nano-LookAtMyQuant-24GB
 * (/mnt/Tertiary/models/Chonk/Nano/24). Directly mmaps spine.safetensors,
 * embed_bf16/embed.bin, and the 28 experts_layer_XX.bin files (~24 GiB total).
 *
 * All three quant formats (q4_g64, lm6, rtr1p75..rtr2p5) and PyTorch MT19937
 * RHT sign vectors were verified against Official BF16/MXFP4 weights:
 *   q4_g64 row 0 cos = 0.995874
 *   lm6    row 0 cos = 0.999489
 *   rtr1p75 row 0 cos = 0.933472
 */

enum {
	DIM = 3072,
	NLAYERS = 44,
	CKPTLAYERS = 72,
	NHEADS = 16,
	NKVHEADS = 1,
	DHEAD = 256,
	DFF = 12288,
	VOCAB = 262144,
	NRES = 3,
	NEXPERTS = 512,
	TOPK = 10,
	MOELAT = 768,
	MOEDFF = 4096,
	SHRDFF = 4096,
	GDPNQK = 24,
	GDPNV = 24,
	GDPDK = 128,
	GDPDV = 64,
	GDPNH = 3,
	GDPCONVK = 4,
	DSATOPK = 2048,
	DSANHEADS = 4,
	DSADHEAD = 128,
	MAXTHREADS = 32,
	NGDP = 32,
	NFULL = 8,
	NDENSE = 4,
	NMOE = 28,
};

static const float RMSEC = 1e-5f;
static const float DSAEC = 1e-6f;
static const float ROUTEDSCALE = 3.16f;
static const float SQRELUCLAMP = 16.0f;
static const float MAXFORGET = 0.1f;

/* Hybrid pattern of length 72 -> 44 engine layers. */
static const char PATTERN[CKPTLAYERS + 1] =
	"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

enum {
	LTYPEGDP = 0,
	LTYPEFULL = 1,
	LTYPEDENSE = 2,
};

enum {
	TKBF16 = 0,
	TKF32 = 1,
	TKLM6 = 2,
	TKQ4G64 = 3,
};

typedef struct {
	int kind;
	int rows, cols;
	const void *data;
	const void *scales;
	const void *biases;
	uint32_t seed;
	float *signs;
} Mat;

typedef struct {
	int ckptidx;
	int type;
	int ismoe;
	int gidx, fidx, midx;
	Mat rmsatt, rmsffn;
	Mat wraread, wrawrite, wraretain;
	Mat wrfread, wrfwrite, wrfretain;
	/* GDP */
	Mat gqconv, gkconv, gvconv, galog, gdtbias, gwdecay, gwbeta;
	Mat gwq, gwk, gwv, gonorm, gwogate, gwo;
	/* Full DSA attention */
	Mat wq, wk, wv, wo;
	Mat dsakinw, dsakinb, dsaknw, dsaknb, dsawproj, dsawk, dsawqb;
	/* Dense FFN */
	Mat dw1, dw2;
	/* Shortcut MoE */
	Mat latprenorm, latreader, gate, latbiases, latdown, latnorm, latup;
	Mat shrw1, shrw2;
	uint8_t *expbase;
	uint32_t expoff[NEXPERTS];
	uint8_t exprate[NEXPERTS];
} Layer;

typedef struct {
	int nlayers;
	Layer layers[NLAYERS];
	uint16_t *embed;
	Mat rmsfinal, wrreadout, wcls;
	float cblm6[64];
	float cbrtr[4096];
	float paley12[12][12];
	float rtrsigns768[768];
	float rtrsigns4096[4096];
	int rtrrecbytes[8];
	int rtrcbytes[8];
	int rtrnwords[8];
	int rtrbo768[8][768];
	int rtrbo4096[8][4096];
	uint8_t *spinemap;
	size_t spinesz;
	uint8_t *embedmap;
	size_t embedsz;
	uint8_t *expmaps[NMOE];
	size_t expszs[NMOE];
} Model;

static Model gmod;

static void
die(const char *msg)
{
	fprintf(stderr, "chonk24: %s\n", msg);
	exit(1);
}

static inline float
bf16f(uint16_t h)
{
	uint32_t u = (uint32_t)h << 16;
	float f;
	memcpy(&f, &u, sizeof f);
	return f;
}

static inline float
f16f(uint16_t h)
{
	_Float16 f;
	memcpy(&f, &h, sizeof f);
	return (float)f;
}

static inline uint16_t
f16bf(float f)
{
	uint32_t u;
	memcpy(&u, &f, sizeof u);
	u += 0x7FFFu + ((u >> 16) & 1u);
	return (uint16_t)(u >> 16);
}

static inline float
chsig(float x)
{
	return 1.0f / (1.0f + expf(-x));
}

static inline float
chsilu(float x)
{
	return x * chsig(x);
}

static inline float
chsoftplus(float x)
{
	return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

static inline float
chload1(const Mat *m, int i)
{
	if(m->kind == TKF32)
		return ((const float*)m->data)[i];
	return bf16f(((const uint16_t*)m->data)[i]);
}

/* PyTorch ATen MT19937 sign generator matching torch.rand(n, dtype=float64) < 0.5. */
static void
rhtsigns(float *out, int n, uint32_t seed)
{
	uint32_t mt[624];
	int idx = 624, i;

	mt[0] = seed;
	for(i = 1; i < 624; i++)
		mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (uint32_t)i;
	for(i = 0; i < n; i++){
		uint32_t y, hi;
		int k;
		for(k = 0; k < 2; k++){
			if(idx >= 624){
				int j;
				for(j = 0; j < 624; j++){
					uint32_t w = (mt[j] & 0x80000000u) | (mt[(j + 1) % 624] & 0x7FFFFFFFu);
					mt[j] = mt[(j + 397) % 624] ^ (w >> 1) ^ ((w & 1u) ? 0x9908B0DFu : 0u);
				}
				idx = 0;
			}
			y = mt[idx++];
			y ^= (y >> 11);
			y ^= (y << 7) & 0x9D2C5680u;
			y ^= (y << 15) & 0xEFC60000u;
			y ^= (y >> 18);
			if(k == 0)
				hi = y;
		}
		out[i] = ((hi & (1u << 20)) == 0) ? -1.0f : 1.0f;
	}
}

static void
paley12init(float P[12][12])
{
	int q = 11, sq[11], i, j;
	float chi[11];

	memset(sq, 0, sizeof sq);
	for(i = 1; i < q; i++)
		sq[(i * i) % q] = 1;
	chi[0] = 0.0f;
	for(i = 1; i < q; i++)
		chi[i] = sq[i] ? 1.0f : -1.0f;
	memset(P, 0, 12 * 12 * sizeof(float));
	for(i = 0; i < 12; i++)
		P[i][i] = 1.0f;
	for(j = 1; j < 12; j++){
		P[0][j] = 1.0f;
		P[j][0] = -1.0f;
	}
	for(i = 1; i < 12; i++)
		for(j = 1; j < 12; j++)
			P[i][j] += chi[(j - 1 - (i - 1) + q) % q];
}

/* Forward RHT on input vector x: x_rot = (A @ reshape(x * signs) @ B.T). */
static void
rhtfwd(float *out, const float *x, const float *signs, int n)
{
	int i, j, k, h;
	float inv = 1.0f / sqrtf((float)n);

	if(n == 4096){
		for(i = 0; i < 4096; i++)
			out[i] = x[i] * signs[i];
		for(h = 1; h < 4096; h <<= 1){
			for(i = 0; i < 4096; i += (h << 1)){
				for(k = i; k < i + h; k++){
					float u = out[k], v = out[k + h];
					out[k] = u + v;
					out[k + h] = u - v;
				}
			}
		}
		for(i = 0; i < 4096; i++)
			out[i] *= inv;
		return;
	}
	assert(n == 768 || n == 1536 || n == 3072);
	{
		int r = n / 12;
		float tmp[4096];
		for(i = 0; i < r; i++){
			float srow[12];
			for(k = 0; k < 12; k++)
				srow[k] = x[i * 12 + k] * signs[i * 12 + k];
			for(j = 0; j < 12; j++){
				float acc = 0.0f;
				for(k = 0; k < 12; k++)
					acc += srow[k] * gmod.paley12[j][k];
				tmp[i * 12 + j] = acc;
			}
		}
		for(h = 1; h < r; h <<= 1){
			for(i = 0; i < r; i += (h << 1)){
				for(k = i; k < i + h; k++){
					float *u = tmp + k * 12;
					float *v = tmp + (k + h) * 12;
					for(j = 0; j < 12; j++){
						float a = u[j], b = v[j];
						u[j] = a + b;
						v[j] = a - b;
					}
				}
			}
		}
		for(i = 0; i < n; i++)
			out[i] = tmp[i] * inv;
	}
}

static void
rtrboinit(int *out, int n, const int *kseq, int klen)
{
	int periods = n / klen, p, s, total = 0, end = 0, i = 0;

	assert(n % klen == 0);
	for(s = 0; s < klen; s++)
		total += kseq[s];
	total *= periods;
	for(p = 0; p < periods; p++){
		for(s = 0; s < klen; s++){
			end += kseq[s];
			out[i++] = total - end;
		}
	}
}

static void
codebooksinit(const char *dir)
{
	char path[512];
	uint8_t *buf;
	struct stat st;
	int fd;
	size_t off = 0;

	snprintf(path, sizeof path, "%s/codebooks.pt", dir);
	fd = open(path, O_RDONLY);
	if(fd < 0) die("cannot open codebooks.pt");
	if(fstat(fd, &st) < 0) die("fstat codebooks.pt");
	buf = malloc((size_t)st.st_size);
	if(!buf || read(fd, buf, (size_t)st.st_size) != st.st_size) die("read codebooks.pt");
	close(fd);

	/* Walk ZIP central directory (0x02014b50) to support data-descriptor entries. */
	for(off = 0; off + 46 <= (size_t)st.st_size; off++){
		uint32_t sig, csz, lh;
		uint16_t meth, nlen, xlen, clen, lnlen, lxlen;
		char name[128];
		memcpy(&sig, buf + off, 4);
		if(sig != 0x02014b50u)
			continue;
		memcpy(&meth, buf + off + 10, 2);
		memcpy(&csz, buf + off + 20, 4);
		memcpy(&nlen, buf + off + 28, 2);
		memcpy(&xlen, buf + off + 30, 2);
		memcpy(&clen, buf + off + 32, 2);
		memcpy(&lh, buf + off + 42, 4);
		if(nlen == 0 || nlen >= sizeof name)
			continue;
		if(off + 46 + nlen > (size_t)st.st_size)
			break;
		memcpy(name, buf + off + 46, nlen);
		name[nlen] = '\0';
		assert(meth == 0);
		if(strcmp(name, "archive/data/0") == 0 || strcmp(name, "archive/data/4") == 0){
			const uint8_t *data;
			int i;
			memcpy(&lnlen, buf + lh + 26, 2);
			memcpy(&lxlen, buf + lh + 28, 2);
			data = buf + lh + 30 + lnlen + lxlen;
			if(strcmp(name, "archive/data/0") == 0){
				assert(csz == 64 * 2);
				for(i = 0; i < 64; i++){
					uint16_t h;
					memcpy(&h, data + i * 2, 2);
					gmod.cblm6[i] = f16f(h);
				}
			} else {
				assert(csz == 4096 * 2);
				for(i = 0; i < 4096; i++){
					uint16_t h;
					memcpy(&h, data + i * 2, 2);
					gmod.cbrtr[i] = f16f(h);
				}
			}
		}
		off += 45 + nlen + xlen + clen;
	}
	free(buf);
	assert(gmod.cblm6[0] < -3.0f);
	assert(gmod.cbrtr[0] != 0.0f);
}

/* Minimal JSON scanner helpers for manifest.json and safetensors header. */
static const char *
jsonskipws(const char *p)
{
	while(*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
		p++;
	return p;
}

static const char *
jsonskipval(const char *p)
{
	int d;
	p = jsonskipws(p);
	if(*p == '"'){
		p++;
		while(*p){
			if(*p == '\\' && p[1]) { p += 2; continue; }
			if(*p == '"') return p + 1;
			p++;
		}
		die("unterminated json string");
	}
	if(*p == '{' || *p == '['){
		char o = *p, c = (*p == '{') ? '}' : ']';
		d = 1;
		p++;
		while(*p && d > 0){
			if(*p == '"') { p = jsonskipval(p); continue; }
			if(*p == o) d++;
			else if(*p == c) d--;
			p++;
		}
		return p;
	}
	while(*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t')
		p++;
	return p;
}

static const char *
jsonfindkey(const char *obj, const char *key)
{
	const char *p = jsonskipws(obj);
	size_t kl = strlen(key);
	if(*p != '{') return NULL;
	p++;
	for(;;){
		const char *ks, *ke;
		p = jsonskipws(p);
		if(*p == '}') return NULL;
		if(*p != '"') die("expected json key");
		ks = ++p;
		while(*p && *p != '"') p++;
		ke = p++;
		p = jsonskipws(p);
		if(*p != ':') die("expected :");
		p = jsonskipws(p + 1);
		if((size_t)(ke - ks) == kl && memcmp(ks, key, kl) == 0)
			return p;
		p = jsonskipval(p);
		p = jsonskipws(p);
		if(*p == ',') p++;
	}
}

static char *
readall(const char *path, size_t *outsz)
{
	int fd = open(path, O_RDONLY);
	struct stat st;
	char *b;
	if(fd < 0) { fprintf(stderr, "open failed: %s\n", path); exit(1); }
	if(fstat(fd, &st) < 0) die("fstat failed");
	b = malloc((size_t)st.st_size + 1);
	if(!b) die("oom readall");
	if(read(fd, b, (size_t)st.st_size) != st.st_size) die("short read");
	b[st.st_size] = '\0';
	close(fd);
	if(outsz) *outsz = (size_t)st.st_size;
	return b;
}

static void *
mmapfile(const char *path, size_t *outsz)
{
	int fd = open(path, O_RDONLY);
	struct stat st;
	void *p;
	if(fd < 0) { fprintf(stderr, "open failed: %s\n", path); exit(1); }
	if(fstat(fd, &st) < 0) die("fstat failed");
	p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
	close(fd);
	if(p == MAP_FAILED) { fprintf(stderr, "mmap failed: %s\n", path); exit(1); }
	if(outsz) *outsz = (size_t)st.st_size;
	return p;
}

typedef struct {
	char name[128];
	int dt; /* 0=BF16, 1=F32, 2=F16, 3=U8, 4=I32 */
	int ndim;
	int shape[4];
	size_t off;
} STEnt;

static STEnt stent[2048];
static int nstent;
static uint8_t *stdata;

static const STEnt *
stfind(const char *name)
{
	int i;
	for(i = 0; i < nstent; i++)
		if(strcmp(stent[i].name, name) == 0)
			return &stent[i];
	return NULL;
}

static void
loadspineheader(const char *path)
{
	uint64_t hlen;
	char *hdr;
	const char *p;

	gmod.spinemap = mmapfile(path, &gmod.spinesz);
	memcpy(&hlen, gmod.spinemap, 8);
	hdr = malloc((size_t)hlen + 1);
	if(!hdr) die("oom hdr");
	memcpy(hdr, gmod.spinemap + 8, (size_t)hlen);
	hdr[hlen] = '\0';
	stdata = gmod.spinemap + 8 + hlen;

	p = jsonskipws(hdr);
	assert(*p == '{');
	p++;
	while(nstent < 2048){
		const char *ks, *ke, *val, *dp, *sp, *op;
		STEnt *e;
		p = jsonskipws(p);
		if(*p == '}') break;
		assert(*p == '"');
		ks = ++p;
		while(*p && *p != '"') p++;
		ke = p++;
		p = jsonskipws(p);
		assert(*p == ':');
		val = jsonskipws(p + 1);
		if((size_t)(ke - ks) == 12 && memcmp(ks, "__metadata__", 12) == 0){
			p = jsonskipws(jsonskipval(val));
			if(*p == ',') p++;
			continue;
		}
		e = &stent[nstent++];
		assert((size_t)(ke - ks) < sizeof e->name);
		memcpy(e->name, ks, (size_t)(ke - ks));
		e->name[ke - ks] = '\0';
		dp = jsonfindkey(val, "dtype");
		if(strncmp(dp, "\"BF16\"", 6) == 0) e->dt = 0;
		else if(strncmp(dp, "\"F32\"", 5) == 0) e->dt = 1;
		else if(strncmp(dp, "\"F16\"", 5) == 0) e->dt = 2;
		else if(strncmp(dp, "\"U8\"", 4) == 0) e->dt = 3;
		else if(strncmp(dp, "\"I32\"", 5) == 0) e->dt = 4;
		else die("unexpected spine dtype");
		sp = jsonfindkey(val, "shape");
		assert(*sp == '[');
		sp++;
		e->ndim = 0;
		while(1){
			sp = jsonskipws(sp);
			if(*sp == ']') break;
			e->shape[e->ndim++] = (int)strtol(sp, (char**)&sp, 10);
			sp = jsonskipws(sp);
			if(*sp == ',') sp++;
		}
		op = jsonfindkey(val, "data_offsets");
		assert(*op == '[');
		e->off = (size_t)strtoull(op + 1, NULL, 10);
		p = jsonskipws(jsonskipval(val));
		if(*p == ',') p++;
	}
	free(hdr);
}

static char *manifestbuf;
static const char *mmatrices;

static uint32_t
findseed(const char *name)
{
	const char *e = jsonfindkey(mmatrices, name);
	const char *s;
	if(!e) { fprintf(stderr, "missing seed for %s\n", name); exit(1); }
	s = jsonfindkey(e, "seed");
	if(!s) die("missing seed field");
	return (uint32_t)strtoul(s, NULL, 10);
}

static Mat
loadmat(const char *name)
{
	char cb[160], sb[160], bb[160];
	const STEnt *e, *es, *eb;
	Mat m;

	memset(&m, 0, sizeof m);
	e = stfind(name);
	if(e){
		m.kind = (e->dt == 1) ? TKF32 : TKBF16;
		m.rows = e->shape[0];
		m.cols = (e->ndim > 1) ? e->shape[1] : 1;
		m.data = stdata + e->off;
		return m;
	}
	snprintf(cb, sizeof cb, "%s.codes", name);
	snprintf(sb, sizeof sb, "%s.scales", name);
	snprintf(bb, sizeof bb, "%s.biases", name);
	e = stfind(cb);
	es = stfind(sb);
	eb = stfind(bb);
	if(!e || !es){
		fprintf(stderr, "missing tensor: %s\n", name);
		exit(1);
	}
	if(eb){
		m.kind = TKQ4G64;
		m.rows = es->shape[0];
		m.cols = es->shape[1] * 64;
		m.data = stdata + e->off;
		m.scales = stdata + es->off;
		m.biases = stdata + eb->off;
	} else {
		m.kind = TKLM6;
		m.rows = e->shape[0];
		m.cols = (e->shape[1] * 4) / 3;
		m.data = stdata + e->off;
		m.scales = stdata + es->off;
		m.seed = findseed(name);
		m.signs = malloc((size_t)m.cols * sizeof(float));
		if(!m.signs) die("oom signs");
		rhtsigns(m.signs, m.cols, m.seed);
	}
	return m;
}

static Mat
loadmatf(const char *fmt, int cl)
{
	char b[160];
	snprintf(b, sizeof b, fmt, cl);
	return loadmat(b);
}

static void
modelinit(const char *dir)
{
	char path[512];
	const char *mlayers, *spobj;
	int i, l = 0, g = 0, f = 0, mi = 0;
	static const int kseq3[] = {1, 2, 2, 2};
	static const int kseq4[] = {2};
	static const int kseq5[] = {2, 2, 2, 3};
	static const int kseq6[] = {2, 3};

	paley12init(gmod.paley12);
	rhtsigns(gmod.rtrsigns768, 768, 0);
	rhtsigns(gmod.rtrsigns4096, 4096, 0);

	gmod.rtrrecbytes[3] = 1385984; gmod.rtrcbytes[3] = 688128; gmod.rtrnwords[3] = 42;
	gmod.rtrrecbytes[4] = 1582592; gmod.rtrcbytes[4] = 786432; gmod.rtrnwords[4] = 48;
	gmod.rtrrecbytes[5] = 1779200; gmod.rtrcbytes[5] = 884736; gmod.rtrnwords[5] = 54;
	gmod.rtrrecbytes[6] = 1975808; gmod.rtrcbytes[6] = 983040; gmod.rtrnwords[6] = 60;
	rtrboinit(gmod.rtrbo768[3], 768, kseq3, 4);
	rtrboinit(gmod.rtrbo768[4], 768, kseq4, 1);
	rtrboinit(gmod.rtrbo768[5], 768, kseq5, 4);
	rtrboinit(gmod.rtrbo768[6], 768, kseq6, 2);
	rtrboinit(gmod.rtrbo4096[3], 4096, kseq3, 4);
	rtrboinit(gmod.rtrbo4096[4], 4096, kseq4, 1);
	rtrboinit(gmod.rtrbo4096[5], 4096, kseq5, 4);
	rtrboinit(gmod.rtrbo4096[6], 4096, kseq6, 2);

	codebooksinit(dir);

	snprintf(path, sizeof path, "%s/manifest.json", dir);
	manifestbuf = readall(path, NULL);
	spobj = jsonfindkey(manifestbuf, "spine");
	mmatrices = jsonfindkey(spobj, "matrices");
	mlayers = jsonfindkey(manifestbuf, "layers");
	assert(mmatrices && mlayers);

	snprintf(path, sizeof path, "%s/spine.safetensors", dir);
	loadspineheader(path);

	snprintf(path, sizeof path, "%s/embed_bf16/embed.bin", dir);
	gmod.embedmap = mmapfile(path, &gmod.embedsz);
	gmod.embed = (uint16_t*)gmod.embedmap;

	for(i = 0; i < CKPTLAYERS; i++){
		char c = PATTERN[i];
		Layer *lw;
		if(c == 'E'){
			gmod.layers[l - 1].ismoe = 1;
			continue;
		}
		lw = &gmod.layers[l++];
		lw->ckptidx = i;
		lw->gidx = lw->fidx = lw->midx = -1;
		if(c == 'M'){
			lw->type = LTYPEGDP;
			lw->gidx = g++;
			lw->rmsatt = loadmatf("layers.%d.attention_norm.weight", i);
			lw->gqconv = loadmatf("layers.%d.attention.q_conv1d.weight", i);
			lw->gkconv = loadmatf("layers.%d.attention.k_conv1d.weight", i);
			lw->gvconv = loadmatf("layers.%d.attention.v_conv1d.weight", i);
			lw->galog = loadmatf("layers.%d.attention.decay.A_log", i);
			lw->gdtbias = loadmatf("layers.%d.attention.decay.dt_bias", i);
			lw->gwdecay = loadmatf("layers.%d.attention.w_decay.weight", i);
			lw->gwbeta = loadmatf("layers.%d.attention.w_beta.weight", i);
			lw->gwq = loadmatf("layers.%d.attention.wq.weight", i);
			lw->gwk = loadmatf("layers.%d.attention.wk.weight", i);
			lw->gwv = loadmatf("layers.%d.attention.wv.weight", i);
			lw->gonorm = loadmatf("layers.%d.attention.o_norm.weight", i);
			lw->gwogate = loadmatf("layers.%d.attention.wo_gate.weight", i);
			lw->gwo = loadmatf("layers.%d.attention.wo.weight", i);
			lw->wraread = loadmatf("layers.%d.attention_connection.reader.read_logit", i);
			lw->wrawrite = loadmatf("layers.%d.attention_connection.writer.write_logit", i);
			lw->wraretain = loadmatf("layers.%d.attention_connection.writer.discount.retention_logit", i);
		} else if(c == '*'){
			lw->type = LTYPEFULL;
			lw->fidx = f++;
			lw->rmsatt = loadmatf("layers.%d.attention_norm.weight", i);
			lw->wq = loadmatf("layers.%d.attention.wq.weight", i);
			lw->wk = loadmatf("layers.%d.attention.wk.weight", i);
			lw->wv = loadmatf("layers.%d.attention.wv.weight", i);
			lw->wo = loadmatf("layers.%d.attention.wo.weight", i);
			lw->dsaknw = loadmatf("layers.%d.attention.indexer.k_norm.weight", i);
			lw->dsaknb = loadmatf("layers.%d.attention.indexer.k_norm.bias", i);
			lw->dsakinw = loadmatf("layers.%d.attention.indexer.q_input_norm.weight", i);
			lw->dsakinb = loadmatf("layers.%d.attention.indexer.q_input_norm.bias", i);
			lw->dsawproj = loadmatf("layers.%d.attention.indexer.weights_proj.weight", i);
			lw->dsawk = loadmatf("layers.%d.attention.indexer.wk.weight", i);
			lw->dsawqb = loadmatf("layers.%d.attention.indexer.wq_b.weight", i);
			lw->wraread = loadmatf("layers.%d.attention_connection.reader.read_logit", i);
			lw->wrawrite = loadmatf("layers.%d.attention_connection.writer.write_logit", i);
			lw->wraretain = loadmatf("layers.%d.attention_connection.writer.discount.retention_logit", i);
		} else if(c == '-'){
			lw->type = LTYPEDENSE;
			lw->rmsffn = loadmatf("layers.%d.ffn_norm.weight", i);
			lw->dw1 = loadmatf("layers.%d.ffn.ffn.w1.weight", i);
			lw->dw2 = loadmatf("layers.%d.ffn.ffn.w2.weight", i);
			lw->wrfread = loadmatf("layers.%d.ffn_connection.reader.read_logit", i);
			lw->wrfwrite = loadmatf("layers.%d.ffn_connection.writer.write_logit", i);
			lw->wrfretain = loadmatf("layers.%d.ffn_connection.writer.discount.retention_logit", i);
		} else {
			die("bad pattern char");
		}
	}
	assert(l == NLAYERS && g == NGDP && f == NFULL);
	gmod.nlayers = NLAYERS;

	for(i = 0; i < NLAYERS; i++){
		Layer *lw = &gmod.layers[i];
		if(lw->ismoe){
			char kbuf[16];
			const char *lo, *eo, *er;
			int e;
			lw->midx = mi++;
			lw->rmsffn = loadmatf("layers.%d.ffn_norm.weight", lw->ckptidx);
			lw->latprenorm = loadmatf("layers.%d.shortcut_moe_pre_norm.weight", lw->ckptidx);
			lw->latreader = loadmatf("layers.%d.shortcut_moe_reader.read_logit", lw->ckptidx);
			lw->gate = loadmatf("layers.%d.gate.weight", lw->ckptidx);
			lw->latbiases = loadmatf("layers.%d.router_biases", lw->ckptidx);
			lw->latdown = loadmatf("layers.%d.routed_expert_down_proj.weight", lw->ckptidx);
			lw->latnorm = loadmatf("layers.%d.routed_expert_norm.weight", lw->ckptidx);
			lw->latup = loadmatf("layers.%d.routed_expert_up_proj.weight", lw->ckptidx);
			lw->shrw1 = loadmatf("layers.%d.shared_experts.w1.weight", lw->ckptidx);
			lw->shrw2 = loadmatf("layers.%d.shared_experts.w2.weight", lw->ckptidx);
			lw->wrfread = loadmatf("layers.%d.ffn_connection.reader.read_logit", lw->ckptidx);
			lw->wrfwrite = loadmatf("layers.%d.ffn_connection.writer.write_logit", lw->ckptidx);
			lw->wrfretain = loadmatf("layers.%d.ffn_connection.writer.discount.retention_logit", lw->ckptidx);

			snprintf(path, sizeof path, "%s/experts_layer_%02d.bin", dir, lw->ckptidx);
			gmod.expmaps[lw->midx] = mmapfile(path, &gmod.expszs[lw->midx]);
			lw->expbase = gmod.expmaps[lw->midx];

			snprintf(kbuf, sizeof kbuf, "%d", lw->ckptidx);
			lo = jsonfindkey(mlayers, kbuf);
			assert(lo);
			eo = jsonfindkey(lo, "expert_offsets");
			er = jsonfindkey(lo, "expert_rate_ids");
			assert(eo && er && *eo == '[' && *er == '[');
			eo++; er++;
			for(e = 0; e < NEXPERTS; e++){
				lw->expoff[e] = (uint32_t)strtoul(eo, (char**)&eo, 10);
				if(*eo == ',') eo++;
				lw->exprate[e] = (uint8_t)strtoul(er, (char**)&er, 10);
				if(*er == ',') er++;
			}
		}
	}
	assert(mi == NMOE);

	gmod.rmsfinal = loadmat("norm.weight");
	gmod.wrreadout = loadmat("wide_residual_readout.read_logit");
	gmod.wcls = loadmat("output.weight");
	fprintf(stderr, "chonk24: loaded %d spine tensors, %d layers (%d GDP, %d full, %d MoE)\n",
		nstent, NLAYERS, NGDP, NFULL, NMOE);
}

static void
matvecrows(float *out, const Mat *m, const float *x, const float *xrot, int r0, int r1)
{
	int cols = m->cols, r, c;
	if(m->kind == TKBF16){
		const uint16_t *w = (const uint16_t*)m->data;
		for(r = r0; r < r1; r++){
			const uint16_t *wr = w + (size_t)r * cols;
			float acc = 0.0f;
			for(c = 0; c < cols; c++)
				acc += bf16f(wr[c]) * x[c];
			out[r] = acc;
		}
	} else if(m->kind == TKF32){
		const float *w = (const float*)m->data;
		for(r = r0; r < r1; r++){
			const float *wr = w + (size_t)r * cols;
			float acc = 0.0f;
			for(c = 0; c < cols; c++)
				acc += wr[c] * x[c];
			out[r] = acc;
		}
	} else if(m->kind == TKQ4G64){
		const uint8_t *raw = (const uint8_t*)m->data;
		const uint16_t *sc = (const uint16_t*)m->scales;
		const uint16_t *bi = (const uint16_t*)m->biases;
		int ng = cols >> 6;
		int rb = cols >> 1;
		for(r = r0; r < r1; r++){
			const uint8_t *rr = raw + (size_t)r * rb;
			const uint16_t *sr = sc + (size_t)r * ng;
			const uint16_t *br = bi + (size_t)r * ng;
			float acc = 0.0f;
			int g;
			for(g = 0; g < ng; g++){
				float s = bf16f(sr[g]), b = bf16f(br[g]), gs = 0.0f, xs = 0.0f;
				const uint8_t *rg = rr + (g << 5);
				const float *xg = x + (g << 6);
				for(c = 0; c < 32; c++){
					uint8_t byte = rg[c];
					float x0 = xg[c * 2], x1 = xg[c * 2 + 1];
					gs += (float)(byte & 15u) * x0 + (float)(byte >> 4) * x1;
					xs += x0 + x1;
				}
				acc += gs * s + xs * b;
			}
			out[r] = acc;
		}
	} else {
		/* TKLM6: 6-bit packed into 3 bytes per 4 weights, RHT input xrot. */
		const uint8_t *raw = (const uint8_t*)m->data;
		const uint16_t *sc = (const uint16_t*)m->scales;
		int rb = (cols * 3) >> 2;
		const float *cb = gmod.cblm6;
		for(r = r0; r < r1; r++){
			const uint8_t *rr = raw + (size_t)r * rb;
			float s = f16f(sc[r]), acc = 0.0f;
			int j = 0;
			for(c = 0; c < rb; c += 3, j += 4){
				uint32_t v = (uint32_t)rr[c] | ((uint32_t)rr[c + 1] << 8) | ((uint32_t)rr[c + 2] << 16);
				acc += cb[v & 63u] * xrot[j]
				     + cb[(v >> 6) & 63u] * xrot[j + 1]
				     + cb[(v >> 12) & 63u] * xrot[j + 2]
				     + cb[(v >> 18) & 63u] * xrot[j + 3];
			}
			out[r] = acc * s;
		}
	}
}

static void
rtrmatvec(float *out, const uint8_t *codes, const uint16_t *scales, const float *xrot, int rows, int cols, int rate, int r0, int r1)
{
	int nw = (cols == 768) ? gmod.rtrnwords[rate] : ((gmod.rtrnwords[rate] * 16) / 3);
	const int *bo = (cols == 768) ? gmod.rtrbo768[rate] : gmod.rtrbo4096[rate];
	const float *cb = gmod.cbrtr;
	int r, j;

	for(r = r0; r < r1; r++){
		const uint32_t *wp = (const uint32_t*)(codes + (size_t)r * (size_t)nw * 4);
		float s = f16f(scales[r]), acc = 0.0f;
		for(j = 0; j < cols; j++){
			int b = bo[j];
			int wi = b >> 5, sh = b & 31;
			uint32_t w0 = wp[wi];
			uint32_t w1 = (wi + 1 < nw) ? wp[wi + 1] : 0u;
			uint32_t code = (sh == 0) ? (w0 & 0xFFFu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xFFFu);
			acc += cb[code] * xrot[j];
		}
		out[r] = acc * s;
	}
}

/* Simple persistent thread pool for parallel matvec across all 12 cores. */
static pthread_t workers[MAXTHREADS];
static int nthreads = 12;
static pthread_mutex_t pmux = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pcond = PTHREAD_COND_INITIALIZER;
static pthread_cond_t pdone = PTHREAD_COND_INITIALIZER;
static int pgen, pdonecnt, pstop;
static int pmode; /* 0 = matvec, 1 = rtrw1, 2 = rtrw2 */
static const Mat *pmat;
static float *pout, *pxrot;
static const float *px;
static const Layer *player;
static int psel[TOPK];
static float pwt[TOPK];
static float pmeh[TOPK][MOEDFF];
static float pmehrot[TOPK][MOEDFF];
static float plattmp[MAXTHREADS][MOELAT];

static void
clampedrelu2(float *x, int n)
{
	float inv = 1.0f / SQRELUCLAMP;
	int i;
	for(i = 0; i < n; i++){
		float v = x[i], c;
		if(v <= 0.0f){ x[i] = 0.0f; continue; }
		c = SQRELUCLAMP * tanhf(v * inv);
		c = bf16f(f16bf(c));
		x[i] = (c > 0.0f) ? (c * c) : 0.0f;
	}
}

static void
dowork(int tid)
{
	if(pmode == 0){
		int rows = pmat->rows;
		int r0 = (int)(((int64_t)rows * tid) / nthreads);
		int r1 = (int)(((int64_t)rows * (tid + 1)) / nthreads);
		if(r0 < r1)
			matvecrows(pout, pmat, px, pxrot, r0, r1);
	} else if(pmode == 1){
		int k;
		for(k = tid; k < TOPK; k += nthreads){
			int eid = psel[k];
			int rate = player->exprate[eid];
			int cb = gmod.rtrcbytes[rate];
			const uint8_t *rec = player->expbase + player->expoff[eid];
			const uint8_t *w1c = rec;
			const uint16_t *w1s = (const uint16_t*)(rec + cb);
			rtrmatvec(pmeh[k], w1c, w1s, pxrot, MOEDFF, MOELAT, rate, 0, MOEDFF);
			clampedrelu2(pmeh[k], MOEDFF);
			rhtfwd(pmehrot[k], pmeh[k], gmod.rtrsigns4096, MOEDFF);
		}
	} else if(pmode == 2){
		int k;
		float *acc = plattmp[tid];
		memset(acc, 0, MOELAT * sizeof(float));
		for(k = tid; k < TOPK; k += nthreads){
			int eid = psel[k];
			int rate = player->exprate[eid];
			int cb = gmod.rtrcbytes[rate];
			const uint8_t *rec = player->expbase + player->expoff[eid];
			const uint8_t *w2c = rec + cb + MOEDFF * 2;
			const uint16_t *w2s = (const uint16_t*)(rec + 2 * cb + MOEDFF * 2);
			float eo[MOELAT];
			int j;
			rtrmatvec(eo, w2c, w2s, pmehrot[k], MOELAT, MOEDFF, rate, 0, MOELAT);
			for(j = 0; j < MOELAT; j++)
				acc[j] += pwt[k] * eo[j];
		}
	}
}

static void *
workerfn(void *arg)
{
	int tid = (int)(intptr_t)arg;
	int mygen = 0;
	for(;;){
		pthread_mutex_lock(&pmux);
		while(pgen == mygen && !pstop)
			pthread_cond_wait(&pcond, &pmux);
		if(pstop){
			pthread_mutex_unlock(&pmux);
			return NULL;
		}
		mygen = pgen;
		pthread_mutex_unlock(&pmux);
		dowork(tid);
		pthread_mutex_lock(&pmux);
		if(++pdonecnt == nthreads - 1)
			pthread_cond_signal(&pdone);
		pthread_mutex_unlock(&pmux);
	}
}

static void
dispatchpar(void)
{
	if(nthreads <= 1){
		dowork(0);
		return;
	}
	pthread_mutex_lock(&pmux);
	pdonecnt = 0;
	pgen++;
	pthread_cond_broadcast(&pcond);
	pthread_mutex_unlock(&pmux);
	dowork(0);
	pthread_mutex_lock(&pmux);
	while(pdonecnt < nthreads - 1)
		pthread_cond_wait(&pdone, &pmux);
	pthread_mutex_unlock(&pmux);
}

static float xrotbuf[4096];

static void
chmatvec(float *out, const Mat *m, const float *x)
{
	if(m->kind == TKLM6)
		rhtfwd(xrotbuf, x, m->signs, m->cols);
	pmat = m;
	pout = out;
	px = x;
	pxrot = xrotbuf;
	pmode = 0;
	dispatchpar();
}

static void
rmsnorm(float *out, const float *in, const Mat *w, int n, float eps)
{
	float ss = 0.0f, inv;
	int i;
	for(i = 0; i < n; i++)
		ss += in[i] * in[i];
	inv = 1.0f / sqrtf(ss / (float)n + eps);
	for(i = 0; i < n; i++)
		out[i] = in[i] * inv * chload1(w, i);
}

static void
layernorm(float *out, const float *in, const Mat *w, const Mat *b, int n, float eps)
{
	float mean = 0.0f, var = 0.0f, inv;
	int i;
	for(i = 0; i < n; i++) mean += in[i];
	mean /= (float)n;
	for(i = 0; i < n; i++){
		float d = in[i] - mean;
		var += d * d;
	}
	inv = 1.0f / sqrtf(var / (float)n + eps);
	for(i = 0; i < n; i++)
		out[i] = (in[i] - mean) * inv * chload1(w, i) + chload1(b, i);
}

static void
wrread(float *out, const float *streams, const Mat *rlogit)
{
	int k, i;
	float g[NRES];
	for(k = 0; k < NRES; k++) g[k] = chsig(chload1(rlogit, k));
	for(i = 0; i < DIM; i++){
		float s = 0.0f;
		for(k = 0; k < NRES; k++)
			s += g[k] * streams[k * DIM + i];
		out[i] = s;
	}
}

static void
wrwrite(float *streams, const float *u, const Mat *wlogit, const Mat *retlogit)
{
	int k, i;
	for(k = 0; k < NRES; k++){
		float g = 1.0f - MAXFORGET * chsig(chload1(retlogit, k));
		float w = 2.0f * chsig(chload1(wlogit, k));
		float *sk = streams + k * DIM;
		for(i = 0; i < DIM; i++)
			sk[i] = sk[i] * g + w * u[i];
	}
}

/* Session state */
static float wrstreams[NRES * DIM];
static float gdpstate[NGDP][GDPNV * GDPDV * GDPDK];
static float gdpconv[NGDP][(GDPNQK * GDPDK + GDPNQK * GDPDK * GDPNH + GDPNV * GDPDV * GDPNH) * (GDPCONVK - 1)];
static float *kcache[NFULL], *vcache[NFULL], *idxcache[NFULL];
static int kvcap;

static void
stateensure(int need)
{
	int f;
	if(kvcap >= need) return;
	int ncap = kvcap ? kvcap * 2 : 512;
	while(ncap < need) ncap *= 2;
	for(f = 0; f < NFULL; f++){
		kcache[f] = realloc(kcache[f], (size_t)ncap * DHEAD * sizeof(float));
		vcache[f] = realloc(vcache[f], (size_t)ncap * DHEAD * sizeof(float));
		idxcache[f] = realloc(idxcache[f], (size_t)ncap * DSADHEAD * sizeof(float));
		if(!kcache[f] || !vcache[f] || !idxcache[f]) die("oom kv cache");
	}
	kvcap = ncap;
}

static void
conv1dstep(float *out, const float *in, float *hist, const Mat *w, int dim)
{
	int c, k, K = GDPCONVK, H = K - 1;
	for(c = 0; c < dim; c++){
		float *hc = hist + (size_t)c * H;
		float acc = 0.0f;
		for(k = 0; k < H; k++)
			acc += hc[k] * chload1(w, c * K + k);
		acc += in[c] * chload1(w, c * K + H);
		for(k = 0; k < H - 1; k++)
			hc[k] = hc[k + 1];
		hc[H - 1] = in[c];
		out[c] = chsilu(acc);
	}
}

static void
gdpstep(const Layer *lw, const float *xnorm, float *out)
{
	enum {
		QDIM = GDPNQK * GDPDK,
		KDIM = QDIM * GDPNH,
		VDIM = GDPNV * GDPDV * GDPNH,
		ODIM = GDPNV * GDPDV,
		CDIM = QDIM + KDIM + VDIM,
	};
	static float q[QDIM], k[KDIM], v[VDIM], gate[ODIM], dec[GDPNV], beta[GDPNV * GDPNH], y[ODIM];
	float *hist = gdpconv[lw->gidx];
	float *state = gdpstate[lw->gidx];
	float qscale = 1.0f / sqrtf((float)GDPDK);
	int hv, hh, i, j;

	chmatvec(q, &lw->gwq, xnorm);
	chmatvec(k, &lw->gwk, xnorm);
	chmatvec(v, &lw->gwv, xnorm);
	chmatvec(gate, &lw->gwogate, xnorm);
	chmatvec(dec, &lw->gwdecay, xnorm);
	chmatvec(beta, &lw->gwbeta, xnorm);

	conv1dstep(q, q, hist, &lw->gqconv, QDIM);
	conv1dstep(k, k, hist + QDIM * (GDPCONVK - 1), &lw->gkconv, KDIM);
	conv1dstep(v, v, hist + (QDIM + KDIM) * (GDPCONVK - 1), &lw->gvconv, VDIM);

	for(hv = 0; hv < GDPNV; hv++){
		float *S = state + hv * GDPDV * GDPDK;
		float *qh = q + hv * GDPDK;
		float qss = 0.0f, qinv, g;
		for(i = 0; i < GDPDK; i++) qss += qh[i] * qh[i];
		qinv = qscale / sqrtf(qss + 1e-6f);
		g = expf(-expf(chload1(&lw->galog, hv)) * chsoftplus(dec[hv] + chload1(&lw->gdtbias, hv)));
		for(i = 0; i < GDPDV * GDPDK; i++) S[i] *= g;

		for(hh = 0; hh < GDPNH; hh++){
			float *kh = k + (hv * GDPNH + hh) * GDPDK;
			float *vh = v + (hv * GDPNH + hh) * GDPDV;
			float kss = 0.0f, kinv, b = chsig(beta[hv * GDPNH + hh]);
			for(i = 0; i < GDPDK; i++) kss += kh[i] * kh[i];
			kinv = 1.0f / sqrtf(kss + 1e-6f);
			for(i = 0; i < GDPDV; i++){
				float *Si = S + i * GDPDK;
				float dot = 0.0f, delta;
				for(j = 0; j < GDPDK; j++) dot += Si[j] * (kh[j] * kinv);
				delta = b * (vh[i] - dot);
				for(j = 0; j < GDPDK; j++) Si[j] += delta * (kh[j] * kinv);
			}
		}
		for(i = 0; i < GDPDV; i++){
			float *Si = S + i * GDPDK;
			float acc = 0.0f;
			for(j = 0; j < GDPDK; j++) acc += Si[j] * (qh[j] * qinv);
			y[hv * GDPDV + i] = acc;
		}
	}
	for(hv = 0; hv < GDPNV; hv++){
		float *yh = y + hv * GDPDV;
		float ss = 0.0f, inv;
		for(i = 0; i < GDPDV; i++){
			yh[i] *= chsilu(gate[hv * GDPDV + i]);
			ss += yh[i] * yh[i];
		}
		inv = 1.0f / sqrtf(ss / (float)GDPDV + RMSEC);
		for(i = 0; i < GDPDV; i++)
			yh[i] = yh[i] * inv * chload1(&lw->gonorm, hv * GDPDV + i);
	}
	chmatvec(out, &lw->gwo, y);
}

static void
attnstep(const Layer *lw, int pos, const float *xnorm, float *out)
{
	static float q[NHEADS * DHEAD], attno[NHEADS * DHEAD];
	static float qin[DIM], iq[DSANHEADS * DSADHEAD], iw[DSANHEADS];
	float *kc = kcache[lw->fidx] + (size_t)pos * DHEAD;
	float *vc = vcache[lw->fidx] + (size_t)pos * DHEAD;
	float *ic = idxcache[lw->fidx];
	float *ik = ic + (size_t)pos * DSADHEAD;
	float ascale = 1.0f / sqrtf((float)DHEAD);
	float wscale = (1.0f / sqrtf((float)DSADHEAD)) * (1.0f / sqrtf((float)DSANHEADS));
	int npos = pos + 1, h, j, d;
	int *sel = NULL, nsel = npos;

	chmatvec(q, &lw->wq, xnorm);
	chmatvec(kc, &lw->wk, xnorm);
	chmatvec(vc, &lw->wv, xnorm);

	layernorm(qin, xnorm, &lw->dsakinw, &lw->dsakinb, DIM, DSAEC);
	chmatvec(iq, &lw->dsawqb, qin);
	chmatvec(iw, &lw->dsawproj, xnorm);
	chmatvec(ik, &lw->dsawk, xnorm);
	layernorm(ik, ik, &lw->dsaknw, &lw->dsaknb, DSADHEAD, DSAEC);

	if(npos > DSATOPK){
		float *sc = malloc((size_t)npos * sizeof(float));
		sel = malloc((size_t)DSATOPK * sizeof(int));
		if(!sc || !sel) die("oom dsa");
		for(j = 0; j < npos; j++){
			float *kj = ic + (size_t)j * DSADHEAD;
			float tot = 0.0f;
			int ih;
			for(ih = 0; ih < DSANHEADS; ih++){
				float *qh = iq + ih * DSADHEAD;
				float dot = 0.0f;
				for(d = 0; d < DSADHEAD; d++) dot += qh[d] * kj[d];
				if(dot > 0.0f) tot += iw[ih] * wscale * dot;
			}
			sc[j] = tot;
		}
		for(j = 0; j < DSATOPK; j++){
			int bi = j;
			float bv = sc[j];
			int k;
			for(k = j + 1; k < npos; k++){
				if(sc[k] > bv){ bv = sc[k]; bi = k; }
			}
			sel[j] = bi;
			sc[bi] = -1e30f;
		}
		free(sc);
		nsel = DSATOPK;
	}

	for(h = 0; h < NHEADS; h++){
		float *qh = q + h * DHEAD;
		float *oh = attno + h * DHEAD;
		float m = -1e30f, z = 0.0f;
		memset(oh, 0, DHEAD * sizeof(float));
		for(j = 0; j < nsel; j++){
			int pi = sel ? sel[j] : j;
			float *kj = kcache[lw->fidx] + (size_t)pi * DHEAD;
			float *vj = vcache[lw->fidx] + (size_t)pi * DHEAD;
			float dot = 0.0f, e;
			for(d = 0; d < DHEAD; d++) dot += qh[d] * kj[d];
			dot *= ascale;
			if(dot > m){
				float r = expf(m - dot);
				z *= r;
				for(d = 0; d < DHEAD; d++) oh[d] *= r;
				m = dot;
			}
			e = expf(dot - m);
			z += e;
			for(d = 0; d < DHEAD; d++) oh[d] += e * vj[d];
		}
		float inv = 1.0f / z;
		for(d = 0; d < DHEAD; d++) oh[d] *= inv;
	}
	free(sel);
	chmatvec(out, &lw->wo, attno);
}

static void
moestep(const Layer *lw, const float *scnorm, const float *ffnnorm, float *out)
{
	static float glog[NEXPERTS], latx[MOELAT], latsum[MOELAT], sh[SHRDFF], tmp[DIM];
	float wsum = 0.0f;
	float score[NEXPERTS], sig[NEXPERTS];
	int i, j;

	chmatvec(glog, &lw->gate, scnorm);
	chmatvec(latx, &lw->latdown, scnorm);
	chmatvec(sh, &lw->shrw1, ffnnorm);
	clampedrelu2(sh, SHRDFF);

	for(i = 0; i < NEXPERTS; i++){
		sig[i] = chsig(glog[i]);
		score[i] = sig[i] + chload1(&lw->latbiases, i);
	}
	for(i = 0; i < TOPK; i++){
		int bi = -1;
		float bv = -1e30f;
		for(j = 0; j < NEXPERTS; j++){
			if(score[j] > bv){ bv = score[j]; bi = j; }
		}
		psel[i] = bi;
		pwt[i] = sig[bi];
		wsum += sig[bi];
		score[bi] = -1e30f;
	}
	for(i = 0; i < TOPK; i++)
		pwt[i] = (pwt[i] / (wsum + 1e-20f)) * ROUTEDSCALE;

	rhtfwd(xrotbuf, latx, gmod.rtrsigns768, MOELAT);
	player = lw;
	pxrot = xrotbuf;
	pmode = 1;
	dispatchpar();
	pmode = 2;
	dispatchpar();
	memset(latsum, 0, MOELAT * sizeof(float));
	for(i = 0; i < nthreads; i++)
		for(j = 0; j < MOELAT; j++)
			latsum[j] += plattmp[i][j];

	rmsnorm(latsum, latsum, &lw->latnorm, MOELAT, RMSEC);
	chmatvec(out, &lw->shrw2, sh);
	chmatvec(tmp, &lw->latup, latsum);
	for(i = 0; i < DIM; i++) out[i] += tmp[i];
}

static void
forward(uint32_t tok, int pos, float *logitsout)
{
	static float u[DIM], xnorm[DIM], scnorm[DIM], dh[DFF];
	int k, l, i;

	stateensure(pos + 1);
	for(i = 0; i < DIM; i++)
		u[i] = bf16f(gmod.embed[(size_t)tok * DIM + i]);
	for(k = 0; k < NRES; k++)
		memcpy(wrstreams + k * DIM, u, DIM * sizeof(float));

	for(l = 0; l < NLAYERS; l++){
		const Layer *lw = &gmod.layers[l];
		if(lw->ismoe){
			wrread(scnorm, wrstreams, &lw->latreader);
			rmsnorm(scnorm, scnorm, &lw->latprenorm, DIM, RMSEC);
		}
		if(lw->type != LTYPEDENSE){
			wrread(xnorm, wrstreams, &lw->wraread);
			rmsnorm(xnorm, xnorm, &lw->rmsatt, DIM, RMSEC);
			if(lw->type == LTYPEGDP)
				gdpstep(lw, xnorm, u);
			else
				attnstep(lw, pos, xnorm, u);
			wrwrite(wrstreams, u, &lw->wrawrite, &lw->wraretain);
		}
		if(lw->ismoe || lw->type == LTYPEDENSE){
			wrread(xnorm, wrstreams, &lw->wrfread);
			rmsnorm(xnorm, xnorm, &lw->rmsffn, DIM, RMSEC);
			if(lw->ismoe){
				moestep(lw, scnorm, xnorm, u);
			} else {
				chmatvec(dh, &lw->dw1, xnorm);
				clampedrelu2(dh, DFF);
				chmatvec(u, &lw->dw2, dh);
			}
			wrwrite(wrstreams, u, &lw->wrfwrite, &lw->wrfretain);
		}
	}
	if(logitsout){
		wrread(xnorm, wrstreams, &gmod.wrreadout);
		rmsnorm(xnorm, xnorm, &gmod.rmsfinal, DIM, RMSEC);
		chmatvec(logitsout, &gmod.wcls, xnorm);
	}
}

static double
nowms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

int
main(int argc, char **argv)
{
	const char *dir;
	int ngen, nptok, i, pos = 0;
	uint32_t *ptok;
	float *logits;
	double t0, t1, t2;

	if(argc < 5){
		fprintf(stderr, "usage: %s <24g_dir> <ngen> <nthreads> <tok0> [tok1 ...]\n", argv[0]);
		return 1;
	}
	dir = argv[1];
	ngen = atoi(argv[2]);
	nthreads = atoi(argv[3]);
	if(nthreads < 1) nthreads = 1;
	if(nthreads > MAXTHREADS) nthreads = MAXTHREADS;
	nptok = argc - 4;
	ptok = malloc((size_t)nptok * sizeof(uint32_t));
	for(i = 0; i < nptok; i++) ptok[i] = (uint32_t)strtoul(argv[4 + i], NULL, 10);

	t0 = nowms();
	modelinit(dir);
	for(i = 1; i < nthreads; i++)
		pthread_create(&workers[i], NULL, workerfn, (void*)(intptr_t)i);
	logits = malloc((size_t)VOCAB * sizeof(float));
	t1 = nowms();
	fprintf(stderr, "chonk24: init %.3fs (threads=%d, prompt=%d, gen=%d)\n", (t1 - t0) * 1e-3, nthreads, nptok, ngen);

	for(i = 0; i < nptok; i++){
		forward(ptok[i], pos++, (i == nptok - 1) ? logits : NULL);
	}
	t2 = nowms();
	fprintf(stderr, "chonk24: prefill %.2f ms (%.2f tok/s)\n", t2 - t1, nptok / ((t2 - t1) * 1e-3));

	for(i = 0; i < ngen; i++){
		int best = 0, j;
		float bv = logits[0];
		for(j = 1; j < VOCAB; j++){
			if(logits[j] > bv){ bv = logits[j]; best = j; }
		}
		printf("%d%c", best, (i + 1 == ngen) ? '\n' : ' ');
		fflush(stdout);
		if(i + 1 < ngen)
			forward((uint32_t)best, pos++, logits);
	}
	t1 = nowms();
	fprintf(stderr, "chonk24: decode %d tok in %.2f ms (%.2f tok/s, %.2f ms/tok)\n",
		ngen, t1 - t2, ngen / ((t1 - t2) * 1e-3), (t1 - t2) / ngen);

	pthread_mutex_lock(&pmux);
	pstop = 1;
	pthread_cond_broadcast(&pcond);
	pthread_mutex_unlock(&pmux);
	for(i = 1; i < nthreads; i++) pthread_join(workers[i], NULL);
	free(logits);
	free(ptok);
	return 0;
}
