#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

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
				float f = xr[base + i] * id;
				int q = (int)((f >= 0.0f) ? (f + 0.5f) : (f - 0.5f));
				if(q > 127) q = 127;
				if(q < -127) q = -127;
				xb[b].qs[base + i] = (schar)q;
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
			for(j = 0; j < 16; j++){
				float f = tbuf[p][j] * invd;
				int q = (int)((f >= 0.0f) ? (f + 0.5f) : (f - 0.5f));
				if(q > 127) q = 127;
				if(q < -127) q = -127;
				outb[p * 16 + j] = (schar)q;
			}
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

void
cgemvq4k128(Tensor *out, Tensor *w, Tensor *x)
{
	V3XAct xb[256];
	uchar *wp = (uchar*)w->data;
	float *o = (float*)out->data;
	int gsize, ngroups, n128g, nrg = w->rows >> 4;
	int rg, g, b, tile, p, r, c;

	assert((w->rows & 15) == 0 && (w->cols & 127) == 0 && (w->cols >> 7) <= 256);
	v3geom(Q4_K128, w->rows, w->cols, &gsize, &ngroups, nil);
	n128g = gsize >> 7;
	quantizev3act(xb, (float*)x->data, w->cols);
	for(rg = 0; rg < nrg; rg++){
		float acc[16];
		memset(acc, 0, sizeof(acc));
		for(g = 0; g < ngroups; g++){
			ushort *dp = w->d + ((vlong)rg * ngroups + g) * 16;
			float dgrp[16];
			for(r = 0; r < 16; r++)
				dgrp[r] = bf16tof32(dp[r]);
			for(b = 0; b < n128g; b++){
				int bi = g * n128g + b;
				uchar *ds = wp;
				uchar *sub = wp + 16;
				uchar *qp = wp + 32;
				schar *xq = xb[bi].qs;
				float xd = xb[bi].d[0];
				int isum[16];
				memset(isum, 0, sizeof(isum));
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
				for(r = 0; r < 16; r++)
					acc[r] += (float)isum[r] * dgrp[r] * v3log5e8[ds[r]] * xd;
				wp += 1056;
			}
		}
		for(r = 0; r < 16; r++)
			o[rg * 16 + r] = acc[r];
	}
}

void
cgemvz7k128(Tensor *out, Tensor *w, Tensor *x)
{
	V3XAct xb[256];
	uchar *wp = (uchar*)w->data;
	float *o = (float*)out->data;
	int gsize, ngroups, n128g, nrg = w->rows >> 4;
	int rg, g, b, tile, s, pr, r, c;

	assert((w->rows & 15) == 0 && (w->cols & 127) == 0 && (w->cols >> 7) <= 256);
	v3geom(Z7_K128, w->rows, w->cols, &gsize, &ngroups, nil);
	n128g = gsize >> 7;
	quantizev3act(xb, (float*)x->data, w->cols);
	for(rg = 0; rg < nrg; rg++){
		float acc[16];
		memset(acc, 0, sizeof(acc));
		for(g = 0; g < ngroups; g++){
			ushort *dp = w->d + ((vlong)rg * ngroups + g) * 16;
			float dgrp[16];
			for(r = 0; r < 16; r++)
				dgrp[r] = bf16tof32(dp[r]);
			for(b = 0; b < n128g; b++){
				int bi = g * n128g + b;
				uchar *ds = wp;
				uchar *subp = wp + 16;
				uchar *qp = wp + 40;
				ushort s12[16];
				schar *xq = xb[bi].qs;
				float xd = xb[bi].d[0];
				int isum[16];
				for(pr = 0; pr < 8; pr++){
					u32int v24 = (u32int)subp[pr * 3] | ((u32int)subp[pr * 3 + 1] << 8) | ((u32int)subp[pr * 3 + 2] << 16);
					s12[pr * 2] = (ushort)(v24 & 0xFFF);
					s12[pr * 2 + 1] = (ushort)((v24 >> 12) & 0xFFF);
				}
				memset(isum, 0, sizeof(isum));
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
				for(r = 0; r < 16; r++)
					acc[r] += (float)isum[r] * dgrp[r] * v3log5e8[ds[r]] * xd;
				wp += 808;
			}
		}
		for(r = 0; r < 16; r++)
			o[rg * 16 + r] = acc[r];
	}
}

void
cgemvd25hk64(Tensor *out, Tensor *w, Tensor *x)
{
	V3XAct xb[256];
	uchar *wp = (uchar*)w->data;
	float *o = (float*)out->data;
	int gsize, ngroups, nbpg, nrg = w->rows >> 4;
	int rg, g, b, s, r;

	assert((w->rows & 15) == 0 && (w->cols & 63) == 0 && ((w->cols + 127) >> 7) <= 256);
	v3geom(D2_5H_K64, w->rows, w->cols, &gsize, &ngroups, nil);
	nbpg = gsize >> 6;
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
				int sb = bi >> 1, half = bi & 1;
				uchar *ds = wp;
				uchar *qp = wp + 16;
				schar *xq = xb[sb].qs + (half << 6);
				float xd = xb[sb].d[half];
				int isum[16];
				memset(isum, 0, sizeof(isum));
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
				for(r = 0; r < 16; r++)
					acc[r] += (float)isum[r] * dgrp[r] * v3log5e8[ds[r]] * xd;
				wp += 336;
			}
		}
		for(r = 0; r < 16; r++)
			o[rg * 16 + r] = acc[r];
	}
}

float
fastexpf(float x)
{
	float z, fn, r, p, scale;
	long emu;

	if(x < -88.0f)
		return 0.0f;

	z = x * 1.4426950408889634f; /* log2(e) */
	fn = floor(z + 0.5f);
	r = z - fn;

	p = 1.0f + r * (0.69314718f + r * (0.24022651f + r * (0.05550411f + r * 0.00961812f)));

	emu = ((long)fn + 127) << 23;
	scale = *(float*)&emu;

	return p * scale;
}

void
crmsnormbf16(Tensor *out, Tensor *in, Tensor *w, float scale)
{
	float *o, *x;
	ushort *w16;
	int i, d;
	u32int u;
	float wf;

	assert(out != nil && out->data != nil);
	assert(in != nil && in->data != nil);
	assert(w != nil && w->data != nil);

	o = (float*)out->data;
	x = (float*)in->data;
	w16 = (ushort*)w->data;
	d = in->rows * in->cols;
	assert(d > 0);

	for(i = 0; i < d; i++){
		u = (u32int)w16[i] << 16;
		wf = *(float*)&u;
		o[i] = x[i] * wf * scale;
	}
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
	float *o, *xptr, sum, val;
	ushort *w16, *wrow;
	int r, c, rows, cols;
	u32int u;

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
		for(c = 0; c < cols; c++){
			u = (u32int)wrow[c] << 16;
			val = *(float*)&u;
			sum += val * xptr[c];
		}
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

void
cgdnhead(float *S, float *q, float *k, float *v, float *z, float *gnorm, float *y, vlong dk, vlong dv, float decay, float beta, float eps)
{
	float kvmem[256], delta[256];
	float *Si, ki, qi, oss, oscale, zv, sigz;
	double sv;
	vlong i, j;

	assert(dv <= 256);

	for(j = 0; j < dv; j++)
		kvmem[j] = 0.0f;
	for(i = 0; i < dk; i++){
		ki = k[i];
		Si = S + i * dv;
		for(j = 0; j < dv; j++){
			sv = (double)Si[j] * (double)decay;
			Si[j] = (sv > -1e-30 && sv < 1e-30) ? 0.0f : (float)sv;
			kvmem[j] += Si[j] * ki;
		}
	}

	for(j = 0; j < dv; j++){
		delta[j] = beta * (v[j] - kvmem[j]);
		y[j] = 0.0f;
	}
	for(i = 0; i < dk; i++){
		ki = k[i];
		qi = q[i];
		Si = S + i * dv;
		for(j = 0; j < dv; j++){
			sv = (double)Si[j] + (double)ki * (double)delta[j];
			Si[j] = (sv > -1e-30 && sv < 1e-30) ? 0.0f : (float)sv;
			y[j] += Si[j] * qi;
		}
	}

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
	float kvmem[32], delta[32];
	float *Si, ki, qi;
	double sv;
	vlong i, j;

	(void)dv;
	for(j = 0; j < 32; j++)
		kvmem[j] = 0.0f;
	for(i = 0; i < dk; i++){
		ki = k[i];
		Si = S + i * 32;
		for(j = 0; j < 32; j++){
			sv = (double)Si[j] * (double)decay;
			Si[j] = (sv > -1e-30 && sv < 1e-30) ? 0.0f : (float)sv;
			kvmem[j] += Si[j] * ki;
		}
	}
	for(j = 0; j < 32; j++){
		delta[j] = beta * (v[j0 + j] - kvmem[j]);
		y[j0 + j] = 0.0f;
	}
	for(i = 0; i < dk; i++){
		ki = k[i];
		qi = q[i];
		Si = S + i * 32;
		for(j = 0; j < 32; j++){
			sv = (double)Si[j] + (double)ki * (double)delta[j];
			Si[j] = (sv > -1e-30 && sv < 1e-30) ? 0.0f : (float)sv;
			y[j0 + j] += Si[j] * qi;
		}
	}
}

void
cattndotbf16gqa(float *scores, float **qs, u16int *kbase, int nq, int npos, int dhead, float scale)
{
	int p, q, d;
	u16int *kp;
	float *qp, sum;
	union { u32int u; float f; } cv;

	for(p = 0; p < npos; p++){
		kp = kbase + (vlong)p * dhead;
		for(q = 0; q < nq; q++){
			qp = qs[q];
			sum = 0.0f;
			for(d = 0; d < dhead; d++){
				cv.u = (u32int)kp[d] << 16;
				sum += qp[d] * cv.f;
			}
			scores[(vlong)q * npos + p] = sum * scale;
		}
	}
}

void
cattnaccbf16gqa(float **outs, u16int *vbase, float *probs, int nq, int npos, int dhead)
{
	int p, q, d;
	u16int *vp;
	float *op, w;
	union { u32int u; float f; } cv;

	for(p = 0; p < npos; p++){
		vp = vbase + (vlong)p * dhead;
		for(q = 0; q < nq; q++){
			w = probs[(vlong)q * npos + p];
			op = outs[q];
			for(d = 0; d < dhead; d++){
				cv.u = (u32int)vp[d] << 16;
				op[d] += w * cv.f;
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




