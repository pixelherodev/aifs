#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

static schar
roundclamp127(float f)
{
	int q = (int)((f >= 0.0f) ? (f + 0.5f) : (f - 0.5f));

	if(q > 127)
		q = 127;
	if(q < -127)
		q = -127;
	return (schar)q;
}

void
quantizev3act(void *dst, float *src, int cols)
{
	V3XAct *xb = (V3XAct*)dst;
	int nb = (cols + 127) >> 7;
	int b, i, len, half;
	float xr[128];

	assert((cols & 63) == 0);
	for(b = 0; b < nb; b++){
		float m = 0.0f, d, id;
		len = cols - (b << 7);
		if(len > 128)
			len = 128;
		for(i = 0; i < len; i += 32)
			rht32(xr + i, src + (b << 7) + i);
		for(i = len; i < 128; i++)
			xr[i] = 0.0f;
#ifdef ARCH6
		if(kernels.avx2){
			v3q8pack_avx2(&xb[b], xr, len);
			continue;
		}
#endif
		for(i = 0; i < len; i++){
			float a = (xr[i] < 0.0f) ? -xr[i] : xr[i];
			if(a > m) m = a;
		}
		d = m / 127.0f;
		xb[b].d[0] = d;
		xb[b].d[1] = (len > 64) ? d : 0.0f;
		id = (d > 1e-30f) ? (1.0f / d) : 0.0f;
		for(half = 0; half < 2; half++){
			int xs = 0;
			int base = half << 6;
			for(i = 0; i < 64; i++){
				schar q = roundclamp127(xr[base + i] * id);
				xb[b].qs[base + i] = q;
				xb[b].ax[base + i] = (uchar)((q < 0) ? -q : q);
				xs += q;
			}
			xb[b].xsum[half] = xs;
		}
	}
}

void
buildactlut2d5h(void *dst, float *src, int cols)
{
	V3ActLut *al = (V3ActLut*)dst;
	int nblk = cols >> 6;
	int b, p, j;
	float xr[64], tbuf[32][16];

	assert((cols & 63) == 0 && cols <= 4096);
	al->cols = cols;
	for(b = 0; b < nblk; b++){
		float am = 0.0f, d, invd;
		schar *outb = al->lut + b * 512;
		rht32(xr, src + (b << 6));
		rht32(xr + 32, src + (b << 6) + 32);
#ifdef ARCH6
		if(kernels.avx2){
			v3d25hpack_avx2(outb, &al->d[b], xr, v3d25hcx, v3d25hcy);
			continue;
		}
#endif
		for(p = 0; p < 32; p++){
			float x0 = xr[p * 2], x1 = xr[p * 2 + 1];
			for(j = 0; j < 16; j++){
				float v = x0 * v3d25hcx[j] + x1 * v3d25hcy[j];
				float av = (v < 0.0f) ? -v : v;
				tbuf[p][j] = v;
				if(av > am) am = av;
			}
		}
		d = am * (1.0f / 127.0f);
		al->d[b] = d;
		invd = (am > 1e-15f) ? (127.0f / am) : 0.0f;
		for(p = 0; p < 32; p++){
			for(j = 0; j < 16; j++)
				outb[p * 16 + j] = roundclamp127(tbuf[p][j] * invd);
		}
	}
}

void
cgemvq8k64(Tensor *out, Tensor *w, Tensor *x)
{
	V3XAct xb[256];
	uchar *wp = (uchar*)w->data;
	float *o = (float*)out->data;
	int nrg = w->rows >> 4, nblk = w->cols >> 6;
	int rg, b, s, r, c;

	assert((w->rows & 15) == 0 && (w->cols & 63) == 0 && ((w->cols + 127) >> 7) <= 256);
	quantizev3act(xb, (float*)x->data, w->cols);
	for(rg = 0; rg < nrg; rg++){
		float acc[16];
		memset(acc, 0, sizeof(acc));
		for(b = 0; b < nblk; b++){
			ushort *dp = (ushort*)wp;
			uchar *qp = wp + 32;
			int sb = b >> 1, half = b & 1;
			schar *xq = xb[sb].qs + (half << 6);
			float xd = xb[sb].d[half];
			int isum[16];
			memset(isum, 0, sizeof(isum));
			for(s = 0; s < 16; s++){
				uchar *sp = qp + s * 64;
				for(r = 0; r < 16; r++){
					for(c = 0; c < 4; c++)
						isum[r] += ((int)sp[r * 4 + c] - 128) * (int)xq[s * 4 + c];
				}
			}
			for(r = 0; r < 16; r++)
				acc[r] += (float)isum[r] * bf16tof32(dp[r]) * xd;
			wp += 1056;
		}
		for(r = 0; r < 16; r++)
			o[rg * 16 + r] = acc[r];
	}
}

typedef void (*V3BlockDot)(int *isum, uchar *wp, schar *xq);

static void
v3cgemv(Tensor *out, Tensor *w, Tensor *x, int blkshift, int blkbytes, V3BlockDot dot)
{
	V3XAct xb[256];
	uchar *wp = (uchar*)w->data;
	float *o = (float*)out->data;
	int gsize, ngroups, nbpg, nrg = w->rows >> 4;
	int rg, g, b, r;

	assert((w->rows & 15) == 0 && (w->cols & ((1 << blkshift) - 1)) == 0 && ((w->cols + 127) >> 7) <= 256);
	v3geom(w->kind, w->rows, w->cols, &gsize, &ngroups, nil);
	nbpg = gsize >> blkshift;
	quantizev3act(xb, (float*)x->data, w->cols);
	for(rg = 0; rg < nrg; rg++){
		float acc[16];
		memset(acc, 0, sizeof(acc));
		for(g = 0; g < ngroups; g++){
			ushort *dp = w->d + ((vlong)rg * ngroups + g) * 16;
			float dgrp[16];
			for(r = 0; r < 16; r++)
				dgrp[r] = bf16tof32(dp[r]);
			for(b = 0; b < nbpg; b++){
				int bi = g * nbpg + b;
				int isum[16];
				schar *xq;
				float xd;
				if(blkshift == 6){
					xq = xb[bi >> 1].qs + ((bi & 1) << 6);
					xd = xb[bi >> 1].d[bi & 1];
				}else{
					xq = xb[bi].qs;
					xd = xb[bi].d[0];
				}
				memset(isum, 0, sizeof(isum));
				dot(isum, wp, xq);
				for(r = 0; r < 16; r++)
					acc[r] += (float)isum[r] * dgrp[r] * v3log5e8[wp[r]] * xd;
				wp += blkbytes;
			}
		}
		for(r = 0; r < 16; r++)
			o[rg * 16 + r] = acc[r];
	}
}

static void
q4k128dot(int *isum, uchar *wp, schar *xq)
{
	uchar *sub = wp + 16, *qp = wp + 32;
	int tile, p, r, c;

	for(tile = 0; tile < 4; tile++){
		for(p = 0; p < 4; p++){
			uchar *sp = qp + (tile * 4 + p) * 64;
			int ko = tile * 32 + (p << 3);
			for(r = 0; r < 16; r++){
				int sb = (sub[r] >> (tile * 2)) & 3;
				for(c = 0; c < 4; c++){
					uchar by = sp[r * 4 + c];
					isum[r] += (int)v3q4sub2bi8[sb][by & 15] * (int)xq[ko + c];
					isum[r] += (int)v3q4sub2bi8[sb][by >> 4] * (int)xq[ko + 4 + c];
				}
			}
		}
	}
}

static void
z7k128dot(int *isum, uchar *wp, schar *xq)
{
	uchar *subp = wp + 16, *qp = wp + 40;
	ushort s12[16];
	int tile, s, pr, c;

	for(pr = 0; pr < 8; pr++){
		u32int v24 = (u32int)subp[pr * 3] | ((u32int)subp[pr * 3 + 1] << 8) | ((u32int)subp[pr * 3 + 2] << 16);
		s12[pr * 2] = (ushort)(v24 & 0xFFF);
		s12[pr * 2 + 1] = (ushort)((v24 >> 12) & 0xFFF);
	}
	for(tile = 0; tile < 4; tile++){
		for(s = 0; s < 8; s++){
			uchar *sp = qp + (tile * 8 + s) * 24;
			int ko = tile * 32 + (s << 2);
			for(pr = 0; pr < 8; pr++){
				u32int v24 = (u32int)sp[pr * 3] | ((u32int)sp[pr * 3 + 1] << 8) | ((u32int)sp[pr * 3 + 2] << 16);
				int r0 = pr * 2, r1 = r0 + 1;
				int sb0 = (s12[r0] >> (tile * 3)) & 7;
				int sb1 = (s12[r1] >> (tile * 3)) & 7;
				for(c = 0; c < 4; c++){
					isum[r0] += (int)v3z7sub3bi8[sb0][(v24 >> (c * 3)) & 7] * (int)xq[ko + c];
					isum[r1] += (int)v3z7sub3bi8[sb1][(v24 >> (12 + c * 3)) & 7] * (int)xq[ko + c];
				}
			}
		}
	}
}

static void
d25hk64dot(int *isum, uchar *wp, schar *xq)
{
	uchar *qp = wp + 16;
	int s, r;

	for(s = 0; s < 16; s++){
		uchar *sp = qp + s * 20;
		u32int sg = (u32int)sp[16] | ((u32int)sp[17] << 8) | ((u32int)sp[18] << 16) | ((u32int)sp[19] << 24);
		int ko = s << 2;
		for(r = 0; r < 16; r++){
			int k0 = sp[r] & 15;
			int k1 = sp[r] >> 4;
			int s0 = ((sg >> (r * 2)) & 1) ? -1 : 1;
			int s1 = ((sg >> (r * 2 + 1)) & 1) ? -1 : 1;
			isum[r] += s0 * ((int)v3d25hlut[k0][0] * (int)xq[ko + 0] + (int)v3d25hlut[k0][1] * (int)xq[ko + 1]);
			isum[r] += s1 * ((int)v3d25hlut[k1][0] * (int)xq[ko + 2] + (int)v3d25hlut[k1][1] * (int)xq[ko + 3]);
		}
	}
}

void
cgemvq4k128(Tensor *out, Tensor *w, Tensor *x)
{
	v3cgemv(out, w, x, 7, 1056, q4k128dot);
}

void
cgemvz7k128(Tensor *out, Tensor *w, Tensor *x)
{
	v3cgemv(out, w, x, 7, 808, z7k128dot);
}

void
cgemvd25hk64(Tensor *out, Tensor *w, Tensor *x)
{
	v3cgemv(out, w, x, 6, 336, d25hk64dot);
}

/*
 * Contiguous MXFP4 GEMV (audit/chonk-impl-notes.md Item 1):
 *   codes[rows * (cols/2)] followed by scales[rows * (cols/32)].
 *   Each byte packs even col in bits 3:0, odd col in bits 7:4 (OCP E2M1).
 *   Each UE8M0 scale byte covers 32 contiguous cols: 2^(e - 127).
 */
static float mxfp4lut[16] = {
	 0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
	-0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

void
cgemvmxfp4(Tensor *out, Tensor *w, Tensor *x)
{
	int rows, cols, cbytes, sbytes, r, b, j;
	uchar *codes, *scales, *cp, *sp;
	float *xp, *op, acc, bs, sc;

	assert(out != nil && w != nil && x != nil);
	assert(w->kind == MXFP4 && x->kind == F32 && out->kind == F32);
	rows = w->rows;
	cols = w->cols;
	assert((cols & 31) == 0);
	cbytes = cols >> 1;
	sbytes = cols >> 5;
	codes = (uchar*)w->data;
	scales = codes + (vlong)rows * cbytes;
	xp = (float*)x->data;
	op = (float*)out->data;

	for(r = 0; r < rows; r++){
		cp = codes + (vlong)r * cbytes;
		sp = scales + (vlong)r * sbytes;
		acc = 0.0f;
		for(b = 0; b < sbytes; b++){
			u32int u;
			uchar e = sp[b];
			uchar *cb = cp + b * 16;
			float *xb = xp + b * 32;
			float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
			assert(e != 255);
			u = (u32int)e << 23;
			memmove(&sc, &u, sizeof sc);
			for(j = 0; j < 16; j += 4){
				uchar c0 = cb[j + 0], c1 = cb[j + 1], c2 = cb[j + 2], c3 = cb[j + 3];
				s0 += mxfp4lut[c0 & 0xF] * xb[j * 2 + 0] + mxfp4lut[c0 >> 4] * xb[j * 2 + 1];
				s1 += mxfp4lut[c1 & 0xF] * xb[j * 2 + 2] + mxfp4lut[c1 >> 4] * xb[j * 2 + 3];
				s2 += mxfp4lut[c2 & 0xF] * xb[j * 2 + 4] + mxfp4lut[c2 >> 4] * xb[j * 2 + 5];
				s3 += mxfp4lut[c3 & 0xF] * xb[j * 2 + 6] + mxfp4lut[c3 >> 4] * xb[j * 2 + 7];
			}
			bs = (s0 + s1) + (s2 + s3);
			acc += bs * sc;
		}
		op[r] = acc;
	}
}

float
fastexpf(float x)
{
	float z, fn, r, p, scale;
	u32int emu;

	/* Negative knowledge: without the upper clamp, fn+127 crosses 255 and
	 * the exponent bits spill into the sign bit, so exp flips negative for
	 * x >~ 89; the silu caller divides by 1+fastexpf(-v) and blows up. */
	if(x > 88.0f){
		emu = 0x7F800000; /* +inf */
		memmove(&scale, &emu, sizeof scale);
		return scale;
	}
	if(x < -88.0f)
		return 0.0f;

	z = x * 1.4426950408889634f; /* log2(e) */
	fn = floor(z + 0.5f);
	r = z - fn;

	p = 1.0f + r * (0.69314718f + r * (0.24022651f + r * (0.05550411f + r * 0.00961812f)));

	emu = (u32int)(((long)fn + 127) << 23);
	memmove(&scale, &emu, sizeof scale);

	return p * scale;
}

void
crmsnormbf16(Tensor *out, Tensor *in, Tensor *w, float scale)
{
	float *o, *x;
	ushort *w16;
	int i, d;

	assert(out != nil && out->data != nil);
	assert(in != nil && in->data != nil);
	assert(w != nil && w->data != nil);

	o = (float*)out->data;
	x = (float*)in->data;
	w16 = (ushort*)w->data;
	d = in->rows * in->cols;
	assert(d > 0);

	for(i = 0; i < d; i++)
		o[i] = x[i] * bf16tof32(w16[i]) * scale;
}

void
crmsnormf32(Tensor *out, Tensor *in, Tensor *w, float scale)
{
	float *o, *x, *w32;
	int i, d;

	assert(out != nil && out->data != nil);
	assert(in != nil && in->data != nil);
	assert(w != nil && w->data != nil);

	o = (float*)out->data;
	x = (float*)in->data;
	w32 = (float*)w->data;
	d = in->rows * in->cols;
	assert(d > 0);

	for(i = 0; i < d; i++)
		o[i] = x[i] * w32[i] * scale;
}

void
cgemvbf16(Tensor *out, Tensor *w, Tensor *x)
{
	float *o, *xptr, sum;
	ushort *w16, *wrow;
	int r, c, rows, cols;

	assert(out != nil && out->data != nil);
	assert(w != nil && w->data != nil);
	assert(x != nil && x->data != nil);

	o = (float*)out->data;
	w16 = (ushort*)w->data;
	xptr = (float*)x->data;
	rows = w->rows;
	cols = w->cols;

	for(r = 0; r < rows; r++){
		wrow = w16 + (vlong)r * cols;
		sum = 0.0f;
		for(c = 0; c < cols; c++)
			sum += bf16tof32(wrow[c]) * xptr[c];
		o[r] = sum;
	}
}

void
cgemvf32(Tensor *out, Tensor *w, Tensor *x)
{
	float *o, *w32, *xptr, sum;
	int r, c, rows, cols;

	assert(out != nil && out->data != nil);
	assert(w != nil && w->data != nil);
	assert(x != nil && x->data != nil);

	o = (float*)out->data;
	w32 = (float*)w->data;
	xptr = (float*)x->data;
	rows = w->rows;
	cols = w->cols;

	for(r = 0; r < rows; r++){
		sum = 0.0f;
		for(c = 0; c < cols; c++)
			sum += w32[(vlong)r * cols + c] * xptr[c];
		o[r] = sum;
	}
}

void
cswiglu(Tensor *out, Tensor *in)
{
	float *o, *inp, val, silu;
	int i, n;

	assert(out != nil && out->data != nil);
	assert(in != nil && in->data != nil);
	assert(in->rows * in->cols == 2 * (out->rows * out->cols));

	o = (float*)out->data;
	inp = (float*)in->data;
	n = out->rows * out->cols;

	for(i = 0; i < n; i++){
		val = inp[i];
		if(val < -20.0f)
			silu = 0.0f;
		else if(val > 20.0f)
			silu = val;
		else
			silu = val / (1.0f + fastexpf(-val));

		o[i] = silu * inp[n + i];
	}
}
void
crope(Tensor *w, float *cosp, float *sinp)
{
	float *wp, fcr, fci, w0, w1;
	int i, half, head_dim;

	wp = w->data;
	head_dim = w->cols;

	assert(head_dim > 0 && (head_dim % 2) == 0);
	half = head_dim / 2;

	for(i = 0; i < half; i++){
		fcr = cosp[i];
		fci = sinp[i];
		w0 = wp[i]; w1 = wp[i + half];
		wp[i]        = w0 * fcr - w1 * fci;
		wp[i + half] = w0 * fci + w1 * fcr;
	}
}

void
cgdnconv(float *qkv, float *cs, float *cw, vlong convdim, vlong r0, vlong r1, vlong K)
{
	vlong c, k;
	float raw, sum;

	for(c = r0; c < r1; c++){
		raw = qkv[c];
		sum = 0.0f;
		for(k = 0; k < K - 1; k++)
			sum += cs[k * convdim + c] * cw[k * convdim + c];
		sum += raw * cw[(K - 1) * convdim + c];
		for(k = 0; k < K - 2; k++)
			cs[k * convdim + c] = cs[(k + 1) * convdim + c];
		if(K > 1)
			cs[(K - 2) * convdim + c] = raw;
		qkv[c] = (sum > 80.0f) ? sum : (sum < -80.0f) ? 0.0f : (sum / (1.0f + fastexpf(-sum)));
	}
}

static void
cgdnrecur(float *S, float *q, float *k, float *v, float *y, vlong dk, vlong w, float decay, float beta)
{
	float kvmem[256], delta[256];
	float *Si, ki, qi;
	double sv;
	vlong i, j;

	assert(w <= 256);
	for(j = 0; j < w; j++)
		kvmem[j] = 0.0f;
	for(i = 0; i < dk; i++){
		ki = k[i];
		Si = S + i * w;
		for(j = 0; j < w; j++){
			sv = (double)Si[j] * (double)decay;
			Si[j] = (sv > -1e-30 && sv < 1e-30) ? 0.0f : (float)sv;
			kvmem[j] += Si[j] * ki;
		}
	}
	for(j = 0; j < w; j++){
		delta[j] = beta * (v[j] - kvmem[j]);
		y[j] = 0.0f;
	}
	for(i = 0; i < dk; i++){
		ki = k[i];
		qi = q[i];
		Si = S + i * w;
		for(j = 0; j < w; j++){
			sv = (double)Si[j] + (double)ki * (double)delta[j];
			Si[j] = (sv > -1e-30 && sv < 1e-30) ? 0.0f : (float)sv;
			y[j] += Si[j] * qi;
		}
	}
}

void
cgdnhead(float *S, float *q, float *k, float *v, float *z, float *gnorm, float *y, vlong dk, vlong dv, float decay, float beta, float eps)
{
	float oss, oscale, zv, sigz;
	vlong j;

	cgdnrecur(S, q, k, v, y, dk, dv, decay, beta);

	oss = 0.0f;
	for(j = 0; j < dv; j++)
		oss += y[j] * y[j];
	oscale = 1.0f / (float)sqrt((double)(oss / (float)dv + eps));
	for(j = 0; j < dv; j++){
		zv = z[j];
		sigz = (zv > 80.0f) ? zv : (zv < -80.0f) ? 0.0f : (zv / (1.0f + fastexpf(-zv)));
		y[j] = y[j] * oscale * gnorm[j] * sigz;
	}
}

void
cgdnchunk(float *S, float *q, float *k, float *v, float *y, vlong dk, vlong dv, vlong j0, float decay, float beta)
{
	USED(dv);
	cgdnrecur(S, q, k, v + j0, y + j0, dk, 32, decay, beta);
}

const float kv4lut[16] = {
	 0.12839504f,  0.38804829f,  0.65675914f,  0.94234043f,
	 1.25623119f,  1.61804640f,  2.06901717f,  2.73258948f,
	-0.12839504f, -0.38804829f, -0.65675914f, -0.94234043f,
	-1.25623119f, -1.61804640f, -2.06901717f, -2.73258948f,
};

void
cattndotkv4gqa(float *scores, float **qs, uchar *kbase, int nq, int npos, int dhead, float scale)
{
	vlong stride = KVKROWBYTES(dhead);
	int p, q, b, j, nblk = dhead >> 5;
	uchar *kp, *kd, by;
	float *qp, kscale, ks, sum;

	for(p = 0; p < npos; p++){
		kp = kbase + (vlong)p * stride;
		memmove(&kscale, kp, 4);
		kd = kp + 4;
		ks = kscale * scale;
		for(q = 0; q < nq; q++){
			qp = qs[q];
			sum = 0.0f;
			for(b = 0; b < nblk; b++){
				for(j = 0; j < 16; j++){
					by = kd[b * 16 + j];
					sum += qp[b * 32 + j] * kv4lut[by & 15];
					sum += qp[b * 32 + j + 16] * kv4lut[by >> 4];
				}
			}
			scores[(vlong)q * npos + p] = sum * ks;
		}
	}
}

void
cattnacckv4gqa(float **outs, uchar *vbase, float *probs, int nq, int npos, int dhead)
{
	vlong stride = KVVROWBYTES(dhead);
	int p, q, b, j, nblk = dhead >> 5;
	uchar *vp, *vd, by;
	float *op, vscale, w;

	for(p = 0; p < npos; p++){
		vp = vbase + (vlong)p * stride;
		memmove(&vscale, vp, 4);
		vd = vp + 4;
		for(q = 0; q < nq; q++){
			w = probs[(vlong)q * npos + p] * vscale;
			op = outs[q];
			for(b = 0; b < nblk; b++){
				for(j = 0; j < 16; j++){
					by = vd[b * 16 + j];
					op[b * 32 + j] += w * kv4lut[by & 15];
					op[b * 32 + j + 16] += w * kv4lut[by >> 4];
				}
			}
		}
	}
}

float
cattnsmvec(float *p, int n, float mval)
{
	int i, n8 = n & ~7;
	float sum = 0.0f, w;

	for(i = 0; i < n8; i++){
		w = fastexpf(p[i] - mval);
		p[i] = w;
		sum += w;
	}
	return sum;
}




