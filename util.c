#include <u.h>
#include <libc.h>
#include <fcall.h>
#include "dat.h"
#include "fns.h"

/*
 * Threadripper 1950X /dev/kmesg boot order pairs SMT siblings as (cpu{k}, cpu{k+16})
 * for k = 0..15 (CCX0: 0..3, CCX1: 4..7 on die 0; CCX2: 8..11, CCX3: 12..15 on die 1).
 * Wiring tid -> cpu{tid} means -t 16 uses 16 distinct physical cores.
 */
void
corewire(int core)
{
	char path[32];
	int fd;

	snprint(path, sizeof(path), "/proc/%d/ctl", getpid());
	fd = open(path, OWRITE);
	if(fd < 0)
		sysfatal("corewire: wtf, can't open our %s file: %r!", path);
	if(fprint(fd, "wired %d", core) < 0)
		sysfatal("corewire: failed to wire to core %d: %r", core);
	close(fd);
}

uchar*
align64(uchar *p)
{
	uintptr u = (uintptr)p;
	return (uchar*)((u + 63) & ~(uintptr)63);
}

void*
sbrk64(vlong size)
{
	uintptr raw;

	raw = (uintptr)sbrk(size + 64);
	if((void*)raw == (void*)-1)
		return (void*)-1;

	return (void*)align64((uchar*)raw);
}

u32int
r32(uchar **pp)
{
	u32int u = GBIT32(*pp);
	*pp += 4;
	return u;
}

float
rf32(uchar **pp)
{
	u32int u = r32(pp);
	return *(float*)&u;
}

void
putu32s(uchar **p, int n, ...)
{
	va_list arg;
	u32int val;

	va_start(arg, n);
	while(n-- > 0){
		val = va_arg(arg, u32int);
		PBIT32(*p, val);
		(*p) += 4;
	}
	va_end(arg);
}

int
pathopen(char *base, char **namep, char *subfile)
{
	char path[256];
	int fd;

	assert(namep != nil && *namep != nil);

	if(subfile != nil)
		snprint(path, sizeof(path), "%s/%s", *namep, subfile);
	else
		snprint(path, sizeof(path), "%s", *namep);

	fd = open(path, OREAD);
	if(fd >= 0)
		return fd;

	if(subfile != nil)
		snprint(path, sizeof(path), "%s/%s/%s", base, *namep, subfile);
	else
		snprint(path, sizeof(path), "%s/%s", base, *namep);

	fd = open(path, OREAD);
	if(fd >= 0)
		*namep = smprint("%s/%s", base, *namep);

	return fd;
}

int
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

char*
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

ushort
f32tobf16(float f)
{
	u32int u = *(u32int*)&f;
	u32int round;

	if((u & 0x7F800000) == 0)
		return (ushort)((u >> 16) & 0x8000);
	if((u & 0x7FFFFFFF) > 0x7F800000)
		return (ushort)((u >> 16) | 0x0040);
	round = 0x7FFF + ((u >> 16) & 1);
	return (ushort)((u + round) >> 16);
}

float
bf16tof32(ushort h)
{
	u32int u;

	if((h & 0x7F80) == 0)
		u = (u32int)(h & 0x8000) << 16;
	else
		u = (u32int)h << 16;
	return *(float*)&u;
}

float
f16tof32(ushort h)
{
	u32int sign = (u32int)(h & 0x8000) << 16;
	int exp = (h >> 10) & 0x1F;
	u32int mant = h & 0x03FF;
	u32int u;

	if(exp == 0){
		if(mant == 0)
			u = sign;
		else {
			exp = 1 - 15 + 127;
			while((mant & 0x0400) == 0){
				mant <<= 1;
				exp--;
			}
			mant &= 0x03FF;
			u = sign | ((u32int)exp << 23) | (mant << 13);
		}
	} else if(exp == 31){
		u = sign | 0x7F800000 | ((u32int)mant << 13);
	} else {
		exp = exp - 15 + 127;
		u = sign | ((u32int)exp << 23) | ((u32int)mant << 13);
	}
	return *(float*)&u;
}

void
heapsiftdown(HeapCand *hp, int k, int cur)
{
	int left, right, smallest;
	HeapCand tmp;

	for(;;){
		left = 2 * cur + 1;
		right = left + 1;
		smallest = cur;
		if(left < k && hp[left].v < hp[smallest].v)
			smallest = left;
		if(right < k && hp[right].v < hp[smallest].v)
			smallest = right;
		if(smallest == cur)
			break;
		tmp = hp[cur];
		hp[cur] = hp[smallest];
		hp[smallest] = tmp;
		cur = smallest;
	}
}

/* Group routed (token, expert) pairs into LPT-sorted CSR arrays so each
 * active expert is processed once across all its tokens. Entries with
 * sel[idx] < 0 are skipped (already served from a hot cache). */
int
moecsrbuild(int nt, int topk, int stride, int ne, int *sel, float *wt,
	int *act, int *eoff, int *ecnt, int *etok, float *ewt, int *tslot)
{
	int nact = 0, run = 0, t, i, k, eid, key, kcnt, dst;

	memset(ecnt, 0, (ulong)ne * sizeof(int));
	for(t = 0; t < nt; t++){
		for(i = 0; i < topk; i++){
			eid = sel[t * stride + i];
			if(eid >= 0)
				ecnt[eid]++;
		}
	}
	for(i = 0; i < ne; i++){
		if(ecnt[i] > 0)
			act[nact++] = i;
	}
	for(i = 1; i < nact; i++){
		key = act[i];
		kcnt = ecnt[key];
		k = i - 1;
		while(k >= 0 && ecnt[act[k]] < kcnt){
			act[k + 1] = act[k];
			k--;
		}
		act[k + 1] = key;
	}
	for(i = 0; i < nact; i++){
		eid = act[i];
		eoff[eid] = run;
		run += ecnt[eid];
		ecnt[eid] = 0;
	}
	for(t = 0; t < nt; t++){
		for(i = 0; i < topk; i++){
			eid = sel[t * stride + i];
			if(eid < 0)
				continue;
			dst = eoff[eid] + ecnt[eid]++;
			etok[dst] = t;
			ewt[dst] = wt[t * stride + i];
			tslot[t * topk + i] = dst;
		}
	}
	return nact;
}

void
rht32(float *dst, float *src)
{
	float tmp[32], a, b;
	int h, i, j;

#ifdef ARCH6
	if(kernels.avx2){
		v3rht32_avx2(dst, src);
		return;
	}
#endif
	for(i = 0; i < 32; i++)
		tmp[i] = src[i];
	for(h = 1; h < 32; h <<= 1){
		for(i = 0; i < 32; i += (h << 1)){
			for(j = i; j < i + h; j++){
				a = tmp[j];
				b = tmp[j + h];
				tmp[j] = a + b;
				tmp[j + h] = a - b;
			}
		}
	}
	for(i = 0; i < 32; i++)
		dst[i] = tmp[i] * 0.17677669529663688f;
}

schar v3q4basei8[32] = {
	-127, -95, -74, -57, -43, -30, -18, -6, 6, 18, 30, 43, 57, 74, 95, 127,
	-127, -95, -74, -57, -43, -30, -18, -6, 6, 18, 30, 43, 57, 74, 95, 127
};

schar v3z7basei8[32] = {
	-90, -53, -25, 0, 25, 53, 90, 127, 0, 0, 0, 0, 0, 0, 0, 0,
	-90, -53, -25, 0, 25, 53, 90, 127, 0, 0, 0, 0, 0, 0, 0, 0
};

float v3log5e8[256];
float v3log5e8mid[256];

schar v3q4sub2bi8[4][16] = {
	{ -75, -56, -43, -33, -25, -18, -11,  -4,   4,  11,  18,  25,  33,  43,  56,  75 },
	{ -93, -70, -54, -42, -32, -22, -13,  -4,   4,  13,  22,  32,  42,  54,  70,  93 },
	{-110, -82, -64, -49, -37, -26, -16,  -5,   5,  16,  26,  37,  49,  64,  82, 110 },
	{-127, -95, -74, -57, -43, -30, -18,  -6,   6,  18,  30,  43,  57,  74,  95, 127 }
};

schar v3z7sub3bi8[8][8] = {
	{ -53, -31, -15,   0,  15,  31,  53,  75 },
	{ -66, -39, -18,   0,  18,  39,  66,  93 },
	{ -78, -46, -22,   0,  22,  46,  78, 110 },
	{ -90, -53, -25,   0,  25,  53,  90, 127 },
	{  53,  31,  15,   0, -15, -31, -53, -75 },
	{  66,  39,  18,   0, -18, -39, -66, -93 },
	{  78,  46,  22,   0, -22, -46, -78,-110 },
	{  90,  53,  25,   0, -25, -53, -90,-127 }
};

schar v3d25hlut[16][2] = {
	{ -42,  12}, {  25,  26}, { -67, 110}, {  12, -43},
	{ 126,   6}, {   2, 127}, { -81,  21}, { -10,  10},
	{-112,  62}, {-106, -63}, { -69, -19}, {  18,  71},
	{ -54,  53}, { -54, -55}, { -61,-108}, { -23,  81}
};

uchar v3lutq4u8[64];
uchar v3lutz7u8[64];
ushort v3lut2d5hu16[32];
float v3q4sub4f[4];
float v3z7sub8f[8];
float v3d25hcx[16];
float v3d25hcy[16];
float v3d25hcnorm2[16];
static int v3lutsready;

void
v3lutsinit(void)
{
	int s, i;

	if(v3lutsready)
		return;
	v3log5e8[0] = 0.0f;
	for(i = 1; i < 256; i++)
		v3log5e8[i] = (float)pow(2.0, -5.0 * (double)(255 - i) / 254.0);
	v3log5e8mid[0] = 0.0f;
	for(i = 1; i < 255; i++)
		v3log5e8mid[i] = 0.5f * (v3log5e8[i] + v3log5e8[i + 1]);
	v3log5e8mid[255] = 1e38f;
	for(s = 0; s < 4; s++){
		for(i = 0; i < 16; i++)
			v3lutq4u8[s * 16 + i] = (uchar)((int)v3q4sub2bi8[s][i] + 128);
	}
	for(s = 0; s < 8; s++){
		for(i = 0; i < 8; i++)
			v3lutz7u8[s * 8 + i] = (uchar)((int)v3z7sub3bi8[s][i] + 128);
	}
	for(i = 0; i < 16; i++){
		int c0 = v3d25hlut[i][0];
		int c1 = v3d25hlut[i][1];
		v3lut2d5hu16[i] = (ushort)((uchar)(c0 + 128) | ((ushort)(uchar)(c1 + 128) << 8));
		v3lut2d5hu16[16 + i] = (ushort)((uchar)(-c0 + 128) | ((ushort)(uchar)(-c1 + 128) << 8));
		v3d25hcx[i] = (float)c0;
		v3d25hcy[i] = (float)c1;
		v3d25hcnorm2[i] = (float)(c0 * c0 + c1 * c1);
	}
	v3q4sub4f[0] = 75.0f / 127.0f;
	v3q4sub4f[1] = 93.0f / 127.0f;
	v3q4sub4f[2] = 110.0f / 127.0f;
	v3q4sub4f[3] = 1.0f;
	for(i = 0; i < 4; i++){
		v3z7sub8f[i] = v3q4sub4f[i];
		v3z7sub8f[4 + i] = -v3q4sub4f[i];
	}
	v3lutsready = 1;
}

int
v3gsize(int cols)
{
	if(cols > 0 && (cols % 2048) == 0)
		return 2048;
	if(cols > 0 && (cols & 511) == 0)
		return 512;
	return cols;
}

static struct {
	int colshift;
	int blkbytes;
	int hasd;
} v3geomtab[Nkind] = {
	[Q8_K64]    = { 6, 1056, 0 },
	[Q4_K128]   = { 7, 1056, 1 },
	[Z7_K128]   = { 7,  808, 1 },
	[D2_5H_K64] = { 6,  336, 1 },
};

void
v3geom(int kind, int rows, int cols, int *gsizeout, int *ngroupsout, vlong *blkbytesout)
{
	int gsize;

	assert(kind >= 0 && kind < Nkind && v3geomtab[kind].blkbytes > 0);
	gsize = v3gsize(cols);
	if(gsizeout != nil)
		*gsizeout = gsize;
	if(ngroupsout != nil)
		*ngroupsout = (v3geomtab[kind].hasd && cols > 0 && gsize > 0) ? (cols / gsize) : 0;
	if(blkbytesout != nil)
		*blkbytesout = ((vlong)rows >> 4) * ((vlong)cols >> v3geomtab[kind].colshift) * v3geomtab[kind].blkbytes;
}

int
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

int
writenbytes(int fd, void *buf, vlong n)
{
	uchar *p = buf;
	long w, chunk;

	while(n > 0){
		chunk = n > (1<<20) ? (1<<20) : (long)n;
		w = write(fd, p, chunk);
		if(w <= 0)
			return -1;
		p += w;
		n -= w;
	}
	return 0;
}

int
preadfull(int fd, void *dst, vlong n, vlong off)
{
	uchar *p = dst;
	vlong got = 0;

	while(got < n){
		vlong chunk = n - got;
		long r;
		if(chunk > (1 << 24))
			chunk = 1 << 24;
		r = pread(fd, p + got, (long)chunk, off + got);
		if(r <= 0)
			return -1;
		got += r;
	}
	return 0;
}

int
pwritefull(int fd, void *src, vlong n, vlong off)
{
	uchar *p = src;
	vlong put = 0;

	while(put < n){
		vlong chunk = n - put;
		long w;
		if(chunk > (1 << 24))
			chunk = 1 << 24;
		w = pwrite(fd, p + put, (long)chunk, off + put);
		if(w <= 0)
			return -1;
		put += w;
	}
	return 0;
}
