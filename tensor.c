#include <u.h>
#include <libc.h>
#include <fcall.h>
#include "dat.h"
#include "fns.h"

Kernels kernels;

typedef struct KindInfo KindInfo;
struct KindInfo {
	int blkelems;
	int blkbytes;
};

static KindInfo kindinfo[Nkind] = {
	[BF16] = { 1, 2 },
	[F16]  = { 1, 2 },
	[F32]  = { 1, 4 },
	[I32]  = { 1, 4 },
	[I8]   = { 1, 1 },
};

static void
tensorsetd(Tensor *t)
{
	vlong blkbytes;

	t->d = nil;
	if((t->kind == Q4_K128 || t->kind == Z7_K128 || t->kind == D2_5H_K64) && t->data != nil && t->data != (void*)-1){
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
	vlong n = (vlong)rows * cols;
	vlong blkbytes, dbytes;
	int ngroups;

	if(kind >= 0 && kind < Nkind && kindinfo[kind].blkelems > 0){
		KindInfo *ki = &kindinfo[kind];
		return ((n + ki->blkelems - 1) / ki->blkelems) * ki->blkbytes;
	}
	switch(kind){
	case Q8_K64:
		assert((rows & 15) == 0 && (cols & 63) == 0);
		v3geom(kind, rows, cols, nil, nil, &blkbytes);
		return (blkbytes + 63) & ~63LL;
	case Q4_K128:
	case Z7_K128:
		assert((rows & 15) == 0 && (cols & 127) == 0);
		v3geom(kind, rows, cols, nil, &ngroups, &blkbytes);
		dbytes = (((vlong)rows * ngroups * 2) + 63) & ~63LL;
		return ((blkbytes + 63) & ~63LL) + dbytes;
	case D2_5H_K64:
		assert((rows & 15) == 0 && (cols & 63) == 0);
		v3geom(kind, rows, cols, nil, &ngroups, &blkbytes);
		dbytes = (((vlong)rows * ngroups * 2) + 63) & ~63LL;
		return ((blkbytes + 63) & ~63LL) + dbytes;
	default:
		sysfatal("tensorbytes: unsupported kind %d", kind);
	}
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
	Tensor v;
	vlong blkbytes;
	int ngroups;

	assert(t != nil && t->data != nil);
	assert(r0 >= 0 && r1 >= r0 && r1 <= t->rows);

	v.kind = t->kind;
	v.rows = r1 - r0;
	v.cols = t->cols;
	v.d = nil;
	v.shards = nil;
	v.gpuid = 0;

	if(t->kind >= 0 && t->kind < Nkind && kindinfo[t->kind].blkelems > 0){
		v.data = tensorptr(t, (vlong)r0 * t->cols);
		return v;
	}
	switch(t->kind){
	case Q8_K64:
		assert((r0 & 15) == 0 && (r1 == t->rows || (r1 & 15) == 0));
		v3geom(t->kind, r0, t->cols, nil, nil, &blkbytes);
		v.data = (uchar*)t->data + blkbytes;
		break;
	case Q4_K128:
	case Z7_K128:
	case D2_5H_K64:
		assert((r0 & 15) == 0 && (r1 == t->rows || (r1 & 15) == 0));
		assert(t->d != nil);
		v3geom(t->kind, r0, t->cols, nil, &ngroups, &blkbytes);
		v.data = (uchar*)t->data + blkbytes;
		v.d = t->d + ((vlong)(r0 >> 4) * ngroups) * 16;
		break;
	default:
		sysfatal("tensorslicerows: unsupported kind %d", t->kind);
		break;
	}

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
tensorread(uchar **pp)
{
	Tensor t;

	*pp = align64(*pp);
	t.kind = GBIT32(*pp); *pp += 4;
	t.rows = GBIT32(*pp); *pp += 4;
	t.cols = GBIT32(*pp); *pp += 4;
	*pp += 52;
	t.data = *pp;
	t.shards = nil;
	t.gpuid = 0;
	tensorsetd(&t);

	*pp = align64(*pp + tensorbytes(t.kind, t.rows, t.cols));
	return t;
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

static vlong
preadn(int fd, void *buf, vlong n, u64int off)
{
	uchar *p = buf;
	vlong tot = 0, chunk;
	long r;

	while(tot < n){
		chunk = n - tot;
		if(chunk > (1 << 24))
			chunk = 1 << 24;
		r = pread(fd, p + tot, (long)chunk, (vlong)(off + (u64int)tot));
		if(r <= 0)
			break;
		tot += r;
	}
	return tot;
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

	if(preadn(fd, t.data, len, offstart) != len)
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

static void
quantq4k128(Tensor *src, Tensor *dst)
{
	static float alphas[4] = { 1.00f, 0.94f, 0.88f, 0.82f };
	int rows = src->rows, cols = src->cols;
	int nrg = rows >> 4, gsize, ng, n128;
	vlong rowbytes = (vlong)cols * tensorbytes(src->kind, 1, 1);
	float *rowbuf = malloc((vlong)cols * sizeof(float));
	float *wrot = malloc((vlong)2048 * sizeof(float));
	uchar *out = (uchar*)dst->data;
	int rg, r, g, wg, t, p, c, s, sb, i;

	v3lutsinit();
	v3geom(Q4_K128, rows, cols, &gsize, &ng, nil);
	n128 = gsize >> 7;
	if(gsize > 2048){
		free(wrot);
		wrot = malloc((vlong)gsize * sizeof(float));
	}
	assert(rowbuf != nil && wrot != nil);
	memset(out, 0, tensorbytes(Q4_K128, rows, cols));
	for(rg = 0; rg < nrg; rg++){
		uchar *rgp = out + (vlong)rg * (cols >> 7) * 1056;
		for(r = 0; r < 16; r++){
			tensorcopyf32(rowbuf, (uchar*)src->data + (vlong)(rg * 16 + r) * rowbytes, src->kind, cols);
			for(g = 0; g < ng; g++){
				float *gr = rowbuf + g * gsize;
				float grpds[64], maxd = 0.0f, dgrp;
				ushort dg16;
				assert(n128 <= 64);
				for(c = 0; c < gsize; c += 32)
					rht32(wrot + c, gr + c);
				for(wg = 0; wg < n128; wg++){
					float *w = wrot + wg * 128;
					float amax = 0.0f, bestds, besterr = 1e38f;
					for(i = 0; i < 128; i++){
						float a = (w[i] < 0.0f) ? -w[i] : w[i];
						if(a > amax) amax = a;
					}
					if(amax < 1e-12f){
						grpds[wg] = 0.0f;
						continue;
					}
					bestds = amax / 127.0f;
					for(s = 0; s < 4; s++){
						float ds = (amax * alphas[s]) / 127.0f;
						float invd = 1.0f / ds, err = 0.0f;
						for(t = 0; t < 4; t++){
							float *wt = w + t * 32;
							float bte = 1e38f;
							for(sb = 0; sb < 4; sb++){
								float te = 0.0f;
								for(i = 0; i < 32; i++){
									int idx = v3nearasc(wt[i] * invd, v3q4sub2bi8[sb], 16);
									float diff = wt[i] - ds * (float)v3q4sub2bi8[sb][idx];
									te += diff * diff;
								}
								if(te < bte) bte = te;
							}
							err += bte;
						}
						if(err < besterr){
							besterr = err;
							bestds = ds;
						}
					}
					grpds[wg] = bestds;
					if(bestds > maxd) maxd = bestds;
				}
				dg16 = (maxd < 1e-12f) ? 0 : f32tobf16(maxd);
				dst->d[((vlong)rg * ng + g) * 16 + r] = dg16;
				dgrp = bf16tof32(dg16);
				for(wg = 0; wg < n128; wg++){
					uchar *bp = rgp + (vlong)(g * n128 + wg) * 1056;
					uchar *qp = bp + 32;
					float *w = wrot + wg * 128;
					uchar qds = (maxd >= 1e-12f && grpds[wg] > 1e-12f) ? (uchar)v3log5enc(grpds[wg] / dgrp) : 0;
					float deff = dgrp * v3log5e8[qds];
					uchar subbyte = 0;
					bp[r] = qds;
					if(deff < 1e-18f){
						bp[16 + r] = 0;
						continue;
					}
					{
						float invd = 1.0f / deff;
						for(t = 0; t < 4; t++){
							float *wt = w + t * 32;
							int bsub = 3;
							float bte = 1e38f;
							uchar q32[32];
							for(sb = 0; sb < 4; sb++){
								float te = 0.0f;
								for(i = 0; i < 32; i++){
									int idx = v3nearasc(wt[i] * invd, v3q4sub2bi8[sb], 16);
									float diff = wt[i] - deff * (float)v3q4sub2bi8[sb][idx];
									te += diff * diff;
								}
								if(te < bte){
									bte = te;
									bsub = sb;
								}
							}
							subbyte |= (uchar)(bsub << (t * 2));
							for(i = 0; i < 32; i++)
								q32[i] = (uchar)v3nearasc(wt[i] * invd, v3q4sub2bi8[bsub], 16);
							for(p = 0; p < 4; p++){
								uchar *sp = qp + (t * 4 + p) * 64 + r * 4;
								for(c = 0; c < 4; c++)
									sp[c] = (uchar)((q32[p * 8 + c] & 15) | ((q32[p * 8 + 4 + c] & 15) << 4));
							}
						}
					}
					bp[16 + r] = subbyte;
				}
			}
		}
	}
	free(wrot);
	free(rowbuf);
}

static void
quantz7k128(Tensor *src, Tensor *dst)
{
	static float alphas[4] = { 1.00f, 0.94f, 0.88f, 0.82f };
	int rows = src->rows, cols = src->cols;
	int nrg = rows >> 4, gsize, ng, n128;
	vlong rowbytes = (vlong)cols * tensorbytes(src->kind, 1, 1);
	float *rowbuf = malloc((vlong)cols * sizeof(float));
	float *wrot = malloc((vlong)2048 * sizeof(float));
	uchar *out = (uchar*)dst->data;
	int rg, r, g, wg, t, st, c, s, sb, i;

	v3lutsinit();
	v3geom(Z7_K128, rows, cols, &gsize, &ng, nil);
	n128 = gsize >> 7;
	if(gsize > 2048){
		free(wrot);
		wrot = malloc((vlong)gsize * sizeof(float));
	}
	assert(rowbuf != nil && wrot != nil);
	memset(out, 0, tensorbytes(Z7_K128, rows, cols));
	for(rg = 0; rg < nrg; rg++){
		uchar *rgp = out + (vlong)rg * (cols >> 7) * 808;
		for(r = 0; r < 16; r++){
			int pr = r >> 1, hi = r & 1;
			tensorcopyf32(rowbuf, (uchar*)src->data + (vlong)(rg * 16 + r) * rowbytes, src->kind, cols);
			for(g = 0; g < ng; g++){
				float *gr = rowbuf + g * gsize;
				float grpds[64], maxd = 0.0f, dgrp;
				ushort dg16;
				assert(n128 <= 64);
				for(c = 0; c < gsize; c += 32)
					rht32(wrot + c, gr + c);
				for(wg = 0; wg < n128; wg++){
					float *w = wrot + wg * 128;
					float amax = 0.0f, bestds, besterr = 1e38f;
					for(i = 0; i < 128; i++){
						float a = (w[i] < 0.0f) ? -w[i] : w[i];
						if(a > amax) amax = a;
					}
					if(amax < 1e-12f){
						grpds[wg] = 0.0f;
						continue;
					}
					bestds = amax / 127.0f;
					for(s = 0; s < 4; s++){
						float ds = (amax * alphas[s]) / 127.0f;
						float invd = 1.0f / ds, err = 0.0f;
						for(t = 0; t < 4; t++){
							float *wt = w + t * 32;
							float bte = 1e38f;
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
								if(tep < bte) bte = tep;
								if(ten < bte) bte = ten;
							}
							err += bte;
						}
						if(err < besterr){
							besterr = err;
							bestds = ds;
						}
					}
					grpds[wg] = bestds;
					if(bestds > maxd) maxd = bestds;
				}
				dg16 = (maxd < 1e-12f) ? 0 : f32tobf16(maxd);
				dst->d[((vlong)rg * ng + g) * 16 + r] = dg16;
				dgrp = bf16tof32(dg16);
				for(wg = 0; wg < n128; wg++){
					uchar *bp = rgp + (vlong)(g * n128 + wg) * 808;
					uchar *subp = bp + 16 + pr * 3;
					uchar *qp = bp + 40;
					float *w = wrot + wg * 128;
					uchar qds = (maxd >= 1e-12f && grpds[wg] > 1e-12f) ? (uchar)v3log5enc(grpds[wg] / dgrp) : 0;
					float deff = dgrp * v3log5e8[qds];
					u32int s12 = 0, v24;
					bp[r] = qds;
					if(deff >= 1e-18f){
						float invd = 1.0f / deff;
						for(t = 0; t < 4; t++){
							float *wt = w + t * 32;
							int bsub = 3;
							float bte = 1e38f;
							uchar q32[32];
							for(sb = 0; sb < 4; sb++){
								float tep = 0.0f, ten = 0.0f;
								for(i = 0; i < 32; i++){
									float v = wt[i] * invd;
									int ip = v3nearasc(v, v3z7sub3bi8[sb], 8);
									int in = v3nearasc(-v, v3z7sub3bi8[sb], 8);
									float dp = wt[i] - deff * (float)v3z7sub3bi8[sb][ip];
									float dn = wt[i] + deff * (float)v3z7sub3bi8[sb][in];
									tep += dp * dp;
									ten += dn * dn;
								}
								if(tep < bte){ bte = tep; bsub = sb; }
								if(ten < bte){ bte = ten; bsub = sb + 4; }
							}
							s12 |= ((u32int)bsub << (t * 3));
							for(i = 0; i < 32; i++){
								float v = wt[i] * invd;
								if(bsub < 4)
									q32[i] = (uchar)v3nearasc(v, v3z7sub3bi8[bsub], 8);
								else
									q32[i] = (uchar)v3nearasc(-v, v3z7sub3bi8[bsub - 4], 8);
							}
							for(st = 0; st < 8; st++){
								uchar *sp = qp + (t * 8 + st) * 24 + pr * 3;
								u32int q12 = (u32int)q32[st * 4]
									| ((u32int)q32[st * 4 + 1] << 3)
									| ((u32int)q32[st * 4 + 2] << 6)
									| ((u32int)q32[st * 4 + 3] << 9);
								u32int cur = (u32int)sp[0] | ((u32int)sp[1] << 8) | ((u32int)sp[2] << 16);
								if(hi == 0) cur = (cur & 0xFFF000U) | q12;
								else cur = (cur & 0x000FFFU) | (q12 << 12);
								sp[0] = (uchar)(cur & 0xFF);
								sp[1] = (uchar)((cur >> 8) & 0xFF);
								sp[2] = (uchar)((cur >> 16) & 0xFF);
							}
						}
					} else {
						/* zero block: pack index 3 (value 0) so dequant is exact 0 */
						for(t = 0; t < 4; t++){
							for(st = 0; st < 8; st++){
								uchar *sp = qp + (t * 8 + st) * 24 + pr * 3;
								u32int q12 = 3U | (3U << 3) | (3U << 6) | (3U << 9);
								u32int cur = (u32int)sp[0] | ((u32int)sp[1] << 8) | ((u32int)sp[2] << 16);
								if(hi == 0) cur = (cur & 0xFFF000U) | q12;
								else cur = (cur & 0x000FFFU) | (q12 << 12);
								sp[0] = (uchar)(cur & 0xFF);
								sp[1] = (uchar)((cur >> 8) & 0xFF);
								sp[2] = (uchar)((cur >> 16) & 0xFF);
							}
						}
					}
					v24 = (u32int)subp[0] | ((u32int)subp[1] << 8) | ((u32int)subp[2] << 16);
					if(hi == 0) v24 = (v24 & 0xFFF000U) | s12;
					else v24 = (v24 & 0x000FFFU) | (s12 << 12);
					subp[0] = (uchar)(v24 & 0xFF);
					subp[1] = (uchar)((v24 >> 8) & 0xFF);
					subp[2] = (uchar)((v24 >> 16) & 0xFF);
				}
			}
		}
	}
	free(wrot);
	free(rowbuf);
}

static void
quantd25hk64(Tensor *src, Tensor *dst)
{
	static float alphas[4] = { 1.00f, 0.94f, 0.88f, 0.82f };
	int rows = src->rows, cols = src->cols;
	int nrg = rows >> 4, gsize, ng, nbpg;
	vlong rowbytes = (vlong)cols * tensorbytes(src->kind, 1, 1);
	float *rowbuf = malloc((vlong)cols * sizeof(float));
	float *wrot = malloc((vlong)2048 * sizeof(float));
	float cnorm2[16];
	uchar *out = (uchar*)dst->data;
	int rg, r, g, b, s, it, i, k;

	v3lutsinit();
	for(k = 0; k < 16; k++)
		cnorm2[k] = v3d25hcx[k] * v3d25hcx[k] + v3d25hcy[k] * v3d25hcy[k];
	v3geom(D2_5H_K64, rows, cols, &gsize, &ng, nil);
	nbpg = gsize >> 6;
	if(gsize > 2048){
		free(wrot);
		wrot = malloc((vlong)gsize * sizeof(float));
	}
	assert(rowbuf != nil && wrot != nil);
	memset(out, 0, tensorbytes(D2_5H_K64, rows, cols));
	for(rg = 0; rg < nrg; rg++){
		uchar *rgp = out + (vlong)rg * (cols >> 6) * 336;
		for(r = 0; r < 16; r++){
			tensorcopyf32(rowbuf, (uchar*)src->data + (vlong)(rg * 16 + r) * rowbytes, src->kind, cols);
			for(g = 0; g < ng; g++){
				float *gr = rowbuf + g * gsize;
				float grpds[128], maxd = 0.0f, dgrp;
				ushort dg16;
				assert(nbpg <= 128);
				for(i = 0; i < gsize; i += 32)
					rht32(wrot + i, gr + i);
				for(b = 0; b < nbpg; b++){
					float *w = wrot + b * 64;
					float amax = 0.0f, bestds, besterr = 1e38f;
					for(i = 0; i < 64; i++){
						float a = (w[i] < 0.0f) ? -w[i] : w[i];
						if(a > amax) amax = a;
					}
					if(amax < 1e-12f){
						grpds[b] = 0.0f;
						continue;
					}
					bestds = amax / 127.0f;
					for(s = 0; s < 4; s++){
						float ds = (amax * alphas[s]) / 127.0f;
						for(it = 0; it < 2; it++){
							float num = 0.0f, den = 0.0f, invd = 1.0f / ds;
							for(i = 0; i < 64; i += 2){
								float x0 = w[i] * invd, x1 = w[i + 1] * invd;
								int bk = 0, bs = 1;
								float bsc = 1e38f;
								for(k = 0; k < 16; k++){
									float dot = x0 * v3d25hcx[k] + x1 * v3d25hcy[k];
									int sg = (dot >= 0.0f) ? 1 : -1;
									float ad = (dot >= 0.0f) ? dot : -dot;
									float sc = cnorm2[k] - 2.0f * ad;
									if(sc < bsc){ bsc = sc; bk = k; bs = sg; }
								}
								num += (float)bs * (w[i] * v3d25hcx[bk] + w[i + 1] * v3d25hcy[bk]);
								den += cnorm2[bk];
							}
							if(den > 1e-12f && num > 0.0f)
								ds = num / den;
						}
						{
							float err = 0.0f, invd = 1.0f / ds;
							for(i = 0; i < 64; i += 2){
								float x0 = w[i] * invd, x1 = w[i + 1] * invd;
								float x2 = x0 * x0 + x1 * x1;
								float bsc = 1e38f;
								for(k = 0; k < 16; k++){
									float dot = x0 * v3d25hcx[k] + x1 * v3d25hcy[k];
									float ad = (dot >= 0.0f) ? dot : -dot;
									float sc = cnorm2[k] - 2.0f * ad;
									if(sc < bsc) bsc = sc;
								}
								err += (x2 + bsc) * ds * ds;
							}
							if(err < besterr){
								besterr = err;
								bestds = ds;
							}
						}
					}
					grpds[b] = bestds;
					if(bestds > maxd) maxd = bestds;
				}
				dg16 = (maxd < 1e-12f) ? 0 : f32tobf16(maxd);
				dst->d[((vlong)rg * ng + g) * 16 + r] = dg16;
				dgrp = bf16tof32(dg16);
				for(b = 0; b < nbpg; b++){
					uchar *bp = rgp + (vlong)(g * nbpg + b) * 336;
					uchar *qp = bp + 16;
					float *w = wrot + b * 64;
					uchar qds = (maxd >= 1e-12f && grpds[b] > 1e-12f) ? (uchar)v3log5enc(grpds[b] / dgrp) : 0;
					float deff = dgrp * v3log5e8[qds];
					bp[r] = qds;
					if(deff < 1e-18f)
						continue;
					{
						float invd = 1.0f / deff;
						for(s = 0; s < 16; s++){
							uchar *sp = qp + s * 20;
							int bk[2], bs[2], pr;
							u32int sgmask = GBIT32(sp + 16);
							for(pr = 0; pr < 2; pr++){
								float x0 = w[s * 4 + pr * 2] * invd;
								float x1 = w[s * 4 + pr * 2 + 1] * invd;
								float bsc = 1e38f;
								bk[pr] = 0;
								bs[pr] = 1;
								for(k = 0; k < 16; k++){
									float dot = x0 * v3d25hcx[k] + x1 * v3d25hcy[k];
									int sg = (dot >= 0.0f) ? 1 : -1;
									float ad = (dot >= 0.0f) ? dot : -dot;
									float sc = cnorm2[k] - 2.0f * ad;
									if(sc < bsc){ bsc = sc; bk[pr] = k; bs[pr] = sg; }
								}
							}
							sp[r] = (uchar)((bk[0] & 15) | ((bk[1] & 15) << 4));
							if(bs[0] < 0) sgmask |= (1U << (r * 2));
							if(bs[1] < 0) sgmask |= (1U << (r * 2 + 1));
							PBIT32(sp + 16, sgmask);
						}
					}
				}
			}
		}
	}
	free(wrot);
	free(rowbuf);
}

Tensor
tensorquantize(Tensor *src, int targetkind)
{
	Tensor dst;

	assert(src != nil && src->data != nil);

	if(targetkind == src->kind || targetkind == F32)
		return *src;

	if(targetkind != Q8_K64 && targetkind != Q4_K128
	&& targetkind != Z7_K128 && targetkind != D2_5H_K64)
		sysfatal("tensorquantize: unsupported target kind %d", targetkind);

	if((targetkind == Q8_K64 || targetkind == D2_5H_K64)
	&& ((src->rows & 15) != 0 || (src->cols & 63) != 0))
		sysfatal("tensorquantize: shape (%d,%d) not 16x64 aligned for kind %d", src->rows, src->cols, targetkind);
	if((targetkind == Q4_K128 || targetkind == Z7_K128)
	&& ((src->rows & 15) != 0 || (src->cols & 127) != 0))
		sysfatal("tensorquantize: shape (%d,%d) not 16x128 aligned for kind %d", src->rows, src->cols, targetkind);

	dst.kind = targetkind;
	dst.rows = src->rows;
	dst.cols = src->cols;
	dst.data = malloc(tensorbytes(targetkind, dst.rows, dst.cols));
	if(dst.data == nil)
		sysfatal("tensorquantize: OOM allocating quantized tensor");
	tensorsetd(&dst);

	if(targetkind == Q8_K64)
		quantq8k64(src, &dst);
	else if(targetkind == Q4_K128)
		quantq4k128(src, &dst);
	else if(targetkind == Z7_K128)
		quantz7k128(src, &dst);
	else
		quantd25hk64(src, &dst);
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
	u32int u;

	for(i = 0; i < n; i++){
		u = (u32int)s[i] << 16;
		d[i] += *(float*)&u;
	}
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
	u32int u;

	for(i = 0; i < n; i++){
		u = (u32int)s[i] << 16;
		f = *(float*)&u;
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
