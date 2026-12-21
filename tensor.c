#include <u.h>
#include <libc.h>
#include <fcall.h>
#include "dat.h"
#include "fns.h"

Kernels kernels;

static void quantq8k64(Tensor *src, Tensor *dst);
static void quantq4k128(Tensor *src, Tensor *dst);
static void quantz7k128(Tensor *src, Tensor *dst);
static void quantd25hk64(Tensor *src, Tensor *dst);

typedef struct KindInfo KindInfo;
struct KindInfo {
	int blkelems;
	int blkbytes;
	int v3cols;
	int hasd;
	void (*quantfn)(Tensor*, Tensor*);
};

static KindInfo kindinfo[Nkind] = {
	[BF16]      = { 1, 2,   0, 0, nil },
	[F16]       = { 1, 2,   0, 0, nil },
	[F32]       = { 1, 4,   0, 0, nil },
	[I32]       = { 1, 4,   0, 0, nil },
	[I8]        = { 1, 1,   0, 0, nil },
	[Q8_K64]    = { 0, 0,  64, 0, quantq8k64 },
	[Q4_K128]   = { 0, 0, 128, 1, quantq4k128 },
	[Z7_K128]   = { 0, 0, 128, 1, quantz7k128 },
	[D2_5H_K64] = { 0, 0,  64, 1, quantd25hk64 },
	/* 32 logical elements per block: 16 packed E2M1 nibble bytes + 1 UE8M0
	 * scale byte (total 17/32 B/elem). Stored contiguously as
	 * codes[rows * cols/2] | scales[rows * cols/32] so safetensors.c copies
	 * both tensors directly with no interleave. Never quantized. */
	[MXFP4]     = { 32, 17,  0, 0, nil },
	/* LAMQ mixed formats (zero-loss raw copies from Nano/24):
	 * Q4_G64: weight[rows*cols/2] | bf16 scales[rows*cols/64*2] | bf16 biases[rows*cols/64*2]
	 * LM6:    packed[rows*cols*3/4] | f16 scales[rows*2]  (hdr+12 holds u32 seed)
	 * RTR*:   codes[rows*cols*(4+r)/32] | f16 scales[rows*2] */
	[Q4_G64]    = { 0, 0, 0, 0, nil },
	[LM6]       = { 0, 0, 0, 0, nil },
	[RTR1]      = { 0, 0, 0, 0, nil },
	[RTR1P25]   = { 0, 0, 0, 0, nil },
	[RTR1P5]    = { 0, 0, 0, 0, nil },
	[RTR1P75]   = { 0, 0, 0, 0, nil },
	[RTR2]      = { 0, 0, 0, 0, nil },
	[RTR2P25]   = { 0, 0, 0, 0, nil },
	[RTR2P5]    = { 0, 0, 0, 0, nil },
};

void
tensorsetd(Tensor *t)
{
	vlong blkbytes;

	t->d = nil;
	if(t->kind >= 0 && t->kind < Nkind && kindinfo[t->kind].hasd && t->data != nil && t->data != (void*)-1){
		v3geom(t->kind, t->rows, t->cols, nil, nil, &blkbytes);
		t->d = (ushort*)((uchar*)t->data + ((blkbytes + 63) & ~63LL));
	}
}

static void*
tensorptr(Tensor *t, vlong elemsoff)
{
	KindInfo *ki;

	assert(t != nil && t->data != nil);
	assert(t->kind >= 0 && t->kind < Nkind);
	ki = &kindinfo[t->kind];
	if(ki->blkelems <= 0)
		sysfatal("tensorptr: unsupported kind %d", t->kind);
	return (uchar*)t->data + (elemsoff / ki->blkelems) * ki->blkbytes;
}

vlong
tensorbytes(int kind, int rows, int cols)
{
	KindInfo *ki;
	vlong blkbytes, dbytes;
	int ngroups;

	if(kind < 0 || kind >= Nkind)
		sysfatal("tensorbytes: unsupported kind %d", kind);
	ki = &kindinfo[kind];
	if(ki->blkelems > 0)
		return (((vlong)rows * cols + ki->blkelems - 1) / ki->blkelems) * ki->blkbytes;
	if(kind == Q4_G64){
		assert((cols & 63) == 0);
		return ((vlong)rows * cols * 9) / 16;
	}
	if(kind == LM6){
		assert((cols & 3) == 0);
		return ((vlong)rows * cols * 3) / 4 + (vlong)rows * 2;
	}
	if(kind >= RTR1 && kind <= RTR2P5){
		int r = kind - RTR1;
		assert((cols & 127) == 0);
		return ((vlong)rows * cols * (4 + r)) / 32 + (vlong)rows * 2;
	}
	if(ki->v3cols > 0){
		assert((rows & 15) == 0 && (cols & (ki->v3cols - 1)) == 0);
		v3geom(kind, rows, cols, nil, &ngroups, &blkbytes);
		dbytes = ki->hasd ? ((((vlong)rows * ngroups * 2) + 63) & ~63LL) : 0;
		return ((blkbytes + 63) & ~63LL) + dbytes;
	}
	sysfatal("tensorbytes: unsupported kind %d", kind);
	return 0;
}

Tensor
tensorvec(void *data, int kind, int n)
{
	Tensor v;

	assert(data != nil);
	assert(kind >= 0 && kind < Nkind);
	assert(n >= 0);

	v.kind = kind;
	v.rows = 1;
	v.cols = n;
	v.data = data;
	v.d = nil;
	v.shards = nil;
	v.gpuid = 0;
	return v;
}

Tensor
tensorslicerows(Tensor *t, int r0, int r1)
{
	KindInfo *ki;
	Tensor v;
	vlong blkbytes;
	int ngroups;

	assert(t != nil && t->data != nil);
	assert(r0 >= 0 && r1 >= r0 && r1 <= t->rows);
	assert(t->kind >= 0 && t->kind < Nkind);

	v.kind = t->kind;
	v.rows = r1 - r0;
	v.cols = t->cols;
	v.d = nil;
	v.shards = nil;
	v.gpuid = 0;

	ki = &kindinfo[t->kind];
	if(ki->blkelems > 0){
		v.data = tensorptr(t, (vlong)r0 * t->cols);
		return v;
	}
	if(ki->v3cols > 0){
		assert((r0 & 15) == 0 && (r1 == t->rows || (r1 & 15) == 0));
		v3geom(t->kind, r0, t->cols, nil, &ngroups, &blkbytes);
		v.data = (uchar*)t->data + blkbytes;
		if(ki->hasd){
			assert(t->d != nil);
			v.d = t->d + ((vlong)(r0 >> 4) * ngroups) * 16;
		}
		return v;
	}
	sysfatal("tensorslicerows: unsupported kind %d", t->kind);
	return v;
}

Tensor
tensorshard(Tensor *t, int tid, int r0, int r1)
{
	assert(t != nil);
	if(t->shards != nil){
		assert(tid >= 0 && tid < MAXTHREADS);
		assert(t->shards[tid].rows == r1 - r0);
		return t->shards[tid];
	}
	return tensorslicerows(t, r0, r1);
}

Tensor
tensorslicevec(Tensor *t, int off, int len)
{
	assert(t != nil && t->data != nil);
	assert(off >= 0 && len >= 0 && off + len <= t->rows * t->cols);
	return tensorsliceoffset(t, off, len);
}

Tensor
tensoralloc(int kind, int rows, int cols)
{
	Tensor t;

	t.kind = kind;
	t.rows = rows;
	t.cols = cols;
	t.data = sbrk64(tensorbytes(kind, rows, cols));
	t.shards = nil;
	t.gpuid = 0;
	tensorsetd(&t);
	return t;
}

Tensor
tensorsafetensorread(int fd, u64int offstart, u64int offend, u32int dtype, u32int ndim, u32int *shape)
{
	Tensor t;
	vlong len;

	t.kind = dtype;
	t.rows = (ndim >= 2) ? shape[0] : 1;
	t.cols = (ndim == 1) ? shape[0] : (ndim == 2) ? shape[1] : (ndim == 3) ? shape[1] * shape[2] : 1;
	t.d = nil;

	len = offend - offstart;
	t.data = malloc(len);
	if(t.data == nil)
		sysfatal("tensorsafetensorread: allocation failed");

	if(preadfull(fd, t.data, len, (vlong)offstart) < 0)
		sysfatal("tensorsafetensorread: read failed: %r");

	return t;
}

void
tensorcopyf32(float *dst, void *srcdata, int srckind, vlong n)
{
	vlong i;

	assert(dst != nil && srcdata != nil && n >= 0);

	if(srckind == BF16){
		ushort *s = (ushort*)srcdata;
		for(i = 0; i < n; i++)
			dst[i] = bf16tof32(s[i]);
	} else if(srckind == F16){
		ushort *s = (ushort*)srcdata;
		for(i = 0; i < n; i++)
			dst[i] = f16tof32(s[i]);
	} else if(srckind == F32){
		memmove(dst, srcdata, n * sizeof(float));
	} else {
		sysfatal("tensorcopyf32: unsupported kind %d", srckind);
	}
}

static int
v3log5enc(float ratio)
{
	int lo = 1, hi = 255, mid;

	if(ratio <= 0.0f)
		return 0;
	if(ratio >= 1.0f)
		return 255;
	while(lo < hi){
		mid = (lo + hi) >> 1;
		if(v3log5e8mid[mid] < ratio)
			lo = mid + 1;
		else
			hi = mid;
	}
	return lo;
}

static int
v3nearasc(float v, schar *lut, int n)
{
	int lo = 0, hi = n - 1, mid;
	float d0, d1;

	while(lo < hi){
		mid = (lo + hi) >> 1;
		if((float)lut[mid] < v)
			lo = mid + 1;
		else
			hi = mid;
	}
	if(lo > 0){
		d0 = v - (float)lut[lo - 1];
		if(d0 < 0.0f) d0 = -d0;
		d1 = v - (float)lut[lo];
		if(d1 < 0.0f) d1 = -d1;
		if(d0 <= d1)
			return lo - 1;
	}
	return lo;
}

static void
quantq8k64(Tensor *src, Tensor *dst)
{
	int rows = src->rows, cols = src->cols;
	int nrg = rows >> 4, nblk = cols >> 6;
	vlong rowbytes = (vlong)cols * tensorbytes(src->kind, 1, 1);
	float *rowbuf = malloc((vlong)cols * sizeof(float));
	uchar *out = (uchar*)dst->data;
	int rg, r, b, s, c;
	float wrot[64];

	assert(rowbuf != nil);
	memset(out, 0, tensorbytes(Q8_K64, rows, cols));
	for(rg = 0; rg < nrg; rg++){
		uchar *rgp = out + (vlong)rg * nblk * 1056;
		for(r = 0; r < 16; r++){
			tensorcopyf32(rowbuf, (uchar*)src->data + (vlong)(rg * 16 + r) * rowbytes, src->kind, cols);
			for(b = 0; b < nblk; b++){
				uchar *bp = rgp + (vlong)b * 1056;
				ushort *dp = (ushort*)bp;
				uchar *qp = bp + 32;
				float amax = 0.0f, d, deff, invd;
				int i;
				rht32(wrot, rowbuf + b * 64);
				rht32(wrot + 32, rowbuf + b * 64 + 32);
				for(i = 0; i < 64; i++){
					float a = (wrot[i] < 0.0f) ? -wrot[i] : wrot[i];
					if(a > amax) amax = a;
				}
				d = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
				dp[r] = f32tobf16(d);
				deff = bf16tof32(dp[r]);
				invd = (deff > 1e-18f) ? (1.0f / deff) : 0.0f;
				for(s = 0; s < 16; s++){
					uchar *sp = qp + s * 64 + r * 4;
					for(c = 0; c < 4; c++){
						float f = wrot[s * 4 + c] * invd;
						int q = (int)((f >= 0.0f) ? (f + 0.5f) : (f - 0.5f));
						if(q < -127) q = -127;
						if(q > 127) q = 127;
						sp[c] = (uchar)(q + 128);
					}
				}
			}
		}
	}
	free(rowbuf);
}

static float v3alphas[4] = { 1.00f, 0.94f, 0.88f, 0.82f };

static float
vecamax(float *w, int n)
{
	float amax = 0.0f;
	int i;

	for(i = 0; i < n; i++){
		float a = (w[i] < 0.0f) ? -w[i] : w[i];
		if(a > amax)
			amax = a;
	}
	return amax;
}

typedef float (*V3ScaleFn)(float *w);
typedef void (*V3PackFn)(uchar *bp, int r, float *w, float deff);
typedef float (*V3SubErrFn)(float *wt, float ds, int *bsubout);

static void
quantv3run(Tensor *src, Tensor *dst, int kind, int blkcols, int blkbytes, V3ScaleFn scalefn, V3PackFn packfn)
{
	int rows = src->rows, cols = src->cols;
	int nrg = rows >> 4, gsize, ng, nbpg, rg, r, g, b, c;
	vlong rowbytes = (vlong)cols * tensorbytes(src->kind, 1, 1);
	vlong blkperrg = cols / blkcols;
	float *rowbuf = malloc((vlong)cols * sizeof(float));
	float *wrot;
	uchar *out = (uchar*)dst->data;

	v3lutsinit();
	v3geom(kind, rows, cols, &gsize, &ng, nil);
	nbpg = gsize / blkcols;
	wrot = malloc((vlong)(gsize > 2048 ? gsize : 2048) * sizeof(float));
	assert(rowbuf != nil && wrot != nil && nbpg <= 128);
	memset(out, 0, tensorbytes(kind, rows, cols));

	for(rg = 0; rg < nrg; rg++){
		uchar *rgp = out + (vlong)rg * blkperrg * blkbytes;
		for(r = 0; r < 16; r++){
			tensorcopyf32(rowbuf, (uchar*)src->data + (vlong)(rg * 16 + r) * rowbytes, src->kind, cols);
			for(g = 0; g < ng; g++){
				float *gr = rowbuf + g * gsize;
				float grpds[128], maxd = 0.0f, dgrp;
				ushort dg16;
				for(c = 0; c < gsize; c += 32)
					rht32(wrot + c, gr + c);
				for(b = 0; b < nbpg; b++){
					grpds[b] = scalefn(wrot + b * blkcols);
					if(grpds[b] > maxd)
						maxd = grpds[b];
				}
				dg16 = (maxd < 1e-12f) ? 0 : f32tobf16(maxd);
				dst->d[((vlong)rg * ng + g) * 16 + r] = dg16;
				dgrp = bf16tof32(dg16);
				for(b = 0; b < nbpg; b++){
					uchar *bp = rgp + (vlong)(g * nbpg + b) * blkbytes;
					uchar qds = (maxd >= 1e-12f && grpds[b] > 1e-12f) ? (uchar)v3log5enc(grpds[b] / dgrp) : 0;
					bp[r] = qds;
					packfn(bp, r, wrot + b * blkcols, dgrp * v3log5e8[qds]);
				}
			}
		}
	}
	free(wrot);
	free(rowbuf);
}

static float
subblkscale(float *w, V3SubErrFn subfn)
{
	float amax = vecamax(w, 128), bestds, besterr = 1e38f;
	int s, t;

	if(amax < 1e-12f)
		return 0.0f;
	bestds = amax / 127.0f;
	for(s = 0; s < 4; s++){
		float ds = (amax * v3alphas[s]) / 127.0f, err = 0.0f;
		for(t = 0; t < 4; t++)
			err += subfn(w + t * 32, ds, nil);
		if(err < besterr){
			besterr = err;
			bestds = ds;
		}
	}
	return bestds;
}

static float
q4bestsub(float *wt, float ds, int *bsubout)
{
	float invd = 1.0f / ds, bte = 1e38f;
	int bsub = 3, sb, i;

	for(sb = 0; sb < 4; sb++){
		float te = 0.0f;
		for(i = 0; i < 32; i++){
			int idx = v3nearasc(wt[i] * invd, v3q4sub2bi8[sb], 16);
			float diff = wt[i] - ds * (float)v3q4sub2bi8[sb][idx];
			te += diff * diff;
		}
		if(te < bte){
			bte = te;
			bsub = sb;
		}
	}
	if(bsubout != nil)
		*bsubout = bsub;
	return bte;
}

static float
q4blkscale(float *w)
{
	return subblkscale(w, q4bestsub);
}

static void
q4blkpack(uchar *bp, int r, float *w, float deff)
{
	uchar *qp = bp + 32, subbyte = 0;
	float invd;
	int t, p, c, i;

	if(deff < 1e-18f){
		bp[16 + r] = 0;
		return;
	}
	invd = 1.0f / deff;
	for(t = 0; t < 4; t++){
		float *wt = w + t * 32;
		int bsub = 3;
		uchar q32[32];
		q4bestsub(wt, deff, &bsub);
		subbyte |= (uchar)(bsub << (t * 2));
		for(i = 0; i < 32; i++)
			q32[i] = (uchar)v3nearasc(wt[i] * invd, v3q4sub2bi8[bsub], 16);
		for(p = 0; p < 4; p++){
			uchar *sp = qp + (t * 4 + p) * 64 + r * 4;
			for(c = 0; c < 4; c++)
				sp[c] = (uchar)((q32[p * 8 + c] & 15) | ((q32[p * 8 + 4 + c] & 15) << 4));
		}
	}
	bp[16 + r] = subbyte;
}

static void
quantq4k128(Tensor *src, Tensor *dst)
{
	quantv3run(src, dst, Q4_K128, 128, 1056, q4blkscale, q4blkpack);
}

static void
put12in24(uchar *sp, int hi, u32int q12)
{
	u32int cur = (u32int)sp[0] | ((u32int)sp[1] << 8) | ((u32int)sp[2] << 16);

	if(hi == 0)
		cur = (cur & 0xFFF000U) | q12;
	else
		cur = (cur & 0x000FFFU) | (q12 << 12);
	sp[0] = (uchar)(cur & 0xFF);
	sp[1] = (uchar)((cur >> 8) & 0xFF);
	sp[2] = (uchar)((cur >> 16) & 0xFF);
}

static float
z7bestsub(float *wt, float ds, int *bsubout)
{
	float invd = 1.0f / ds, bte = 1e38f;
	int bsub = 3, sb, i;

	for(sb = 0; sb < 4; sb++){
		float tep = 0.0f, ten = 0.0f;
		for(i = 0; i < 32; i++){
			float v = wt[i] * invd;
			int ip = v3nearasc(v, v3z7sub3bi8[sb], 8);
			int in = v3nearasc(-v, v3z7sub3bi8[sb], 8);
			float dp = wt[i] - ds * (float)v3z7sub3bi8[sb][ip];
			float dn = wt[i] + ds * (float)v3z7sub3bi8[sb][in];
			tep += dp * dp;
			ten += dn * dn;
		}
		if(tep < bte){ bte = tep; bsub = sb; }
		if(ten < bte){ bte = ten; bsub = sb + 4; }
	}
	if(bsubout != nil)
		*bsubout = bsub;
	return bte;
}

static float
z7blkscale(float *w)
{
	return subblkscale(w, z7bestsub);
}

static void
z7blkpack(uchar *bp, int r, float *w, float deff)
{
	int pr = r >> 1, hi = r & 1, t, st, i;
	uchar *subp = bp + 16 + pr * 3, *qp = bp + 40;
	u32int s12 = 0;

	if(deff >= 1e-18f){
		float invd = 1.0f / deff;
		for(t = 0; t < 4; t++){
			float *wt = w + t * 32;
			int bsub = 3;
			uchar q32[32];
			z7bestsub(wt, deff, &bsub);
			s12 |= ((u32int)bsub << (t * 3));
			for(i = 0; i < 32; i++){
				float v = wt[i] * invd;
				if(bsub < 4)
					q32[i] = (uchar)v3nearasc(v, v3z7sub3bi8[bsub], 8);
				else
					q32[i] = (uchar)v3nearasc(-v, v3z7sub3bi8[bsub - 4], 8);
			}
			for(st = 0; st < 8; st++){
				u32int q12 = (u32int)q32[st * 4]
					| ((u32int)q32[st * 4 + 1] << 3)
					| ((u32int)q32[st * 4 + 2] << 6)
					| ((u32int)q32[st * 4 + 3] << 9);
				put12in24(qp + (t * 8 + st) * 24 + pr * 3, hi, q12);
			}
		}
	} else {
		/* zero block: pack index 3 (value 0) so dequant is exact 0 */
		u32int q12 = 3U | (3U << 3) | (3U << 6) | (3U << 9);
		for(t = 0; t < 4; t++)
			for(st = 0; st < 8; st++)
				put12in24(qp + (t * 8 + st) * 24 + pr * 3, hi, q12);
	}
	put12in24(subp, hi, s12);
}

static void
quantz7k128(Tensor *src, Tensor *dst)
{
	quantv3run(src, dst, Z7_K128, 128, 808, z7blkscale, z7blkpack);
}

static float
d25hbestpair(float x0, float x1, int *bkout, int *bsout)
{
	float bsc = 1e38f;
	int bk = 0, bs = 1, k;

	for(k = 0; k < 16; k++){
		float dot = x0 * v3d25hcx[k] + x1 * v3d25hcy[k];
		int sg = (dot >= 0.0f) ? 1 : -1;
		float ad = (dot >= 0.0f) ? dot : -dot;
		float sc = v3d25hcnorm2[k] - 2.0f * ad;
		if(sc < bsc){
			bsc = sc;
			bk = k;
			bs = sg;
		}
	}
	if(bkout != nil)
		*bkout = bk;
	if(bsout != nil)
		*bsout = bs;
	return bsc;
}

static float
d25hblkscale(float *w)
{
	float amax = vecamax(w, 64), bestds, besterr = 1e38f;
	int s, it, i;

	if(amax < 1e-12f)
		return 0.0f;
	bestds = amax / 127.0f;
	for(s = 0; s < 4; s++){
		float ds = (amax * v3alphas[s]) / 127.0f, err = 0.0f, invd;
		for(it = 0; it < 2; it++){
			float num = 0.0f, den = 0.0f;
			invd = 1.0f / ds;
			for(i = 0; i < 64; i += 2){
				int bk, bs;
				d25hbestpair(w[i] * invd, w[i + 1] * invd, &bk, &bs);
				num += (float)bs * (w[i] * v3d25hcx[bk] + w[i + 1] * v3d25hcy[bk]);
				den += v3d25hcnorm2[bk];
			}
			if(den > 1e-12f && num > 0.0f)
				ds = num / den;
		}
		invd = 1.0f / ds;
		for(i = 0; i < 64; i += 2){
			float x0 = w[i] * invd, x1 = w[i + 1] * invd;
			float bsc = d25hbestpair(x0, x1, nil, nil);
			err += (x0 * x0 + x1 * x1 + bsc) * ds * ds;
		}
		if(err < besterr){
			besterr = err;
			bestds = ds;
		}
	}
	return bestds;
}

static void
d25hblkpack(uchar *bp, int r, float *w, float deff)
{
	float invd;
	uchar *qp = bp + 16;
	int s, pr;

	if(deff < 1e-18f)
		return;
	invd = 1.0f / deff;
	for(s = 0; s < 16; s++){
		uchar *sp = qp + s * 20;
		int bk[2], bs[2];
		u32int sgmask = GBIT32(sp + 16);
		for(pr = 0; pr < 2; pr++)
			d25hbestpair(w[s * 4 + pr * 2] * invd, w[s * 4 + pr * 2 + 1] * invd, &bk[pr], &bs[pr]);
		sp[r] = (uchar)((bk[0] & 15) | ((bk[1] & 15) << 4));
		if(bs[0] < 0) sgmask |= (1U << (r * 2));
		if(bs[1] < 0) sgmask |= (1U << (r * 2 + 1));
		PBIT32(sp + 16, sgmask);
	}
}

static void
quantd25hk64(Tensor *src, Tensor *dst)
{
	quantv3run(src, dst, D2_5H_K64, 64, 336, d25hblkscale, d25hblkpack);
}

Tensor
tensorquantize(Tensor *src, int targetkind)
{
	KindInfo *ki;
	Tensor dst;

	assert(src != nil && src->data != nil);

	if(targetkind == src->kind || targetkind == F32)
		return *src;
	ki = (targetkind >= 0 && targetkind < Nkind) ? &kindinfo[targetkind] : nil;
	if(ki == nil || ki->quantfn == nil)
		sysfatal("tensorquantize: unsupported target kind %d", targetkind);
	if((src->rows & 15) != 0 || (src->cols & (ki->v3cols - 1)) != 0)
		sysfatal("tensorquantize: shape (%d,%d) not 16x%d aligned for kind %d", src->rows, src->cols, ki->v3cols, targetkind);

	dst.kind = targetkind;
	dst.rows = src->rows;
	dst.cols = src->cols;
	dst.data = malloc(tensorbytes(targetkind, dst.rows, dst.cols));
	if(dst.data == nil)
		sysfatal("tensorquantize: OOM allocating quantized tensor");
	tensorsetd(&dst);
	ki->quantfn(src, &dst);
	return dst;
}

void
cvecaddf32(Tensor *dst, Tensor *src)
{
	vlong i, n = (vlong)dst->rows * dst->cols;
	float *d = (float*)dst->data;
	float *s = (float*)src->data;

	for(i = 0; i < n; i++)
		d[i] += s[i];
}

void
cvecaddbf16(Tensor *dst, Tensor *src)
{
	vlong i, n = (vlong)dst->rows * dst->cols;
	float *d = (float*)dst->data;
	ushort *s = (ushort*)src->data;

	for(i = 0; i < n; i++)
		d[i] += bf16tof32(s[i]);
}

void
vecadd(Tensor *dst, Tensor *src)
{
	assert(dst != nil && dst->data != nil);
	assert(src != nil && src->data != nil);
	assert((vlong)dst->rows * dst->cols == (vlong)src->rows * src->cols);
	assert(src->kind >= 0 && src->kind < Nkind);

	kernels.vecadd[src->kind](dst, src);
}

float
cvecsumsqf32(Tensor *src)
{
	vlong i, n = (vlong)src->rows * src->cols;
	float *s = (float*)src->data;
	float sum = 0.0f;

	for(i = 0; i < n; i++)
		sum += s[i] * s[i];

	return sum;
}

float
cvecsumsqbf16(Tensor *src)
{
	vlong i, n = (vlong)src->rows * src->cols;
	ushort *s = (ushort*)src->data;
	float sum = 0.0f, f;

	for(i = 0; i < n; i++){
		f = bf16tof32(s[i]);
		sum += f * f;
	}

	return sum;
}

float
vecsumsq(Tensor *src)
{
	assert(src != nil && src->data != nil);
	assert(src->kind >= 0 && src->kind < Nkind);

	return kernels.vecsumsq[src->kind](src);
}

Tensor
tensorsliceoffset(Tensor *t, vlong off, int len)
{
	Tensor r;

	assert(t != nil);
	r.kind = t->kind;
	r.rows = 1;
	r.cols = len;
	r.data = tensorptr(t, off);
	r.d = nil;
	r.shards = nil;
	r.gpuid = 0;
	return r;
}
