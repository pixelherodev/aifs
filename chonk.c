#include <u.h>
#include <libc.h>
#include <fcall.h>
#include "dat.h"
#include "fns.h"
#ifdef USE_GPU
#include "gpu.h"
#endif

/*
 * CPU forward pass for ACHONK (NemoChonk-Nano-95B-A7B-Preview).
 * Parallelized across pool.nthreads via TASK_CHONK with persistent scratch buffers.
 * Formulas match audit/chonk-impl-notes.md (including retention_logit sign and
 * post-expert routed_expert_norm corrections).
 */

static float
bf16f(ushort h)
{
	u32int u = (u32int)h << 16;
	float f;
	memmove(&f, &u, sizeof f);
	return f;
}

static ushort
f16bf(float f)
{
	u32int u;
	memmove(&u, &f, sizeof u);
	u += 0x7FFFu + ((u >> 16) & 1u);
	return (ushort)(u >> 16);
}

static float
chsig(float x)
{
	return 1.0f / (1.0f + expf(-x));
}

static float
chsilu(float x)
{
	return x * chsig(x);
}

static float
chsoftplus(float x)
{
	if(x > 20.0f)
		return x;
	return logf(1.0f + expf(x));
}

static float
f16f(ushort h)
{
	union { uint u; float f; } v;
	uint s = (h >> 15) & 1u;
	uint e = (h >> 10) & 31u;
	uint m = h & 1023u;
	if(e == 0){
		if(m == 0){
			v.u = s << 31;
			return v.f;
		}
		e = 1;
		while((m & 1024u) == 0){
			m <<= 1;
			e--;
		}
		m &= 1023u;
	} else if(e == 31){
		v.u = (s << 31) | 0x7f800000u | (m << 13);
		return v.f;
	}
	v.u = (s << 31) | ((e + 112u) << 23) | (m << 13);
	return v.f;
}

static float
chload1(Tensor *t, int i)
{
	if(t->kind == F32)
		return ((float*)t->data)[i];
	if(t->kind == BF16)
		return bf16f(((ushort*)t->data)[i]);
	sysfatal("chonk: unsupported scalar tensor kind %d", t->kind);
	return 0.0f;
}

enum {
	LAMQSMAX = 512,
};

typedef struct LamqSign LamqSign;
struct LamqSign {
	u32int seed;
	int n;
	float *signs;
};

#ifdef ARCH6
extern void lamqq4g64_avx2(float *out, uchar *data, int rows, int cols, float *x, int r0, int r1);
extern void lamqdot4_avx2(float *out4, float *w, float *x0, float *x1, float *x2, float *x3, int cols);
extern void lamqgemm4x3_avx2(float *out12, float **w4, float **x3, int cols);
#endif

static void
lamq_lm6_fast(float *out, uchar *data, int rows, int cols, float *xrot, float *cb, float (*cb2)[2], int r0, int r1)
{
	int rb = (cols * 3) >> 2;
	ushort *sc = (ushort*)(data + (vlong)rows * rb);
	int r;

	/* 4-row unroll + 12-bit 2-weight L1 LUT avoids microcoded Zen vgatherdps. */
	for(r = r0; r + 3 < r1; r += 4){
		uchar *p0 = data + (vlong)r * rb;
		uchar *p1 = p0 + rb;
		uchar *p2 = p1 + rb;
		uchar *p3 = p2 + rb;
		float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
		float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
		int c = 0, j = 0;

		for(; c + 4 <= rb; c += 3, j += 4){
			float x0 = xrot[j], x1 = xrot[j + 1], x2 = xrot[j + 2], x3 = xrot[j + 3];
			u32int v0, v1, v2, v3;
			float *p;
			memmove(&v0, p0 + c, 4); memmove(&v1, p1 + c, 4);
			memmove(&v2, p2 + c, 4); memmove(&v3, p3 + c, 4);
			p = cb2[v0 & 4095u]; a0 += p[0] * x0 + p[1] * x1;
			p = cb2[(v0 >> 12) & 4095u]; b0 += p[0] * x2 + p[1] * x3;
			p = cb2[v1 & 4095u]; a1 += p[0] * x0 + p[1] * x1;
			p = cb2[(v1 >> 12) & 4095u]; b1 += p[0] * x2 + p[1] * x3;
			p = cb2[v2 & 4095u]; a2 += p[0] * x0 + p[1] * x1;
			p = cb2[(v2 >> 12) & 4095u]; b2 += p[0] * x2 + p[1] * x3;
			p = cb2[v3 & 4095u]; a3 += p[0] * x0 + p[1] * x1;
			p = cb2[(v3 >> 12) & 4095u]; b3 += p[0] * x2 + p[1] * x3;
		}
		for(; c < rb; c += 3, j += 4){
			float x0 = xrot[j], x1 = xrot[j + 1], x2 = xrot[j + 2], x3 = xrot[j + 3];
			u32int v0 = (u32int)p0[c] | ((u32int)p0[c + 1] << 8) | ((u32int)p0[c + 2] << 16);
			u32int v1 = (u32int)p1[c] | ((u32int)p1[c + 1] << 8) | ((u32int)p1[c + 2] << 16);
			u32int v2 = (u32int)p2[c] | ((u32int)p2[c + 1] << 8) | ((u32int)p2[c + 2] << 16);
			u32int v3 = (u32int)p3[c] | ((u32int)p3[c + 1] << 8) | ((u32int)p3[c + 2] << 16);
			a0 += cb[v0 & 63u] * x0 + cb[(v0 >> 6) & 63u] * x1;
			b0 += cb[(v0 >> 12) & 63u] * x2 + cb[(v0 >> 18) & 63u] * x3;
			a1 += cb[v1 & 63u] * x0 + cb[(v1 >> 6) & 63u] * x1;
			b1 += cb[(v1 >> 12) & 63u] * x2 + cb[(v1 >> 18) & 63u] * x3;
			a2 += cb[v2 & 63u] * x0 + cb[(v2 >> 6) & 63u] * x1;
			b2 += cb[(v2 >> 12) & 63u] * x2 + cb[(v2 >> 18) & 63u] * x3;
			a3 += cb[v3 & 63u] * x0 + cb[(v3 >> 6) & 63u] * x1;
			b3 += cb[(v3 >> 12) & 63u] * x2 + cb[(v3 >> 18) & 63u] * x3;
		}
		out[r]     = (a0 + b0) * f16f(sc[r]);
		out[r + 1] = (a1 + b1) * f16f(sc[r + 1]);
		out[r + 2] = (a2 + b2) * f16f(sc[r + 2]);
		out[r + 3] = (a3 + b3) * f16f(sc[r + 3]);
	}
	for(; r < r1; r++){
		uchar *rr = data + (vlong)r * rb;
		float a = 0.0f, b = 0.0f;
		int c = 0, j = 0;

		for(; c + 4 <= rb; c += 3, j += 4){
			u32int v;
			float *p;
			memmove(&v, rr + c, 4);
			p = cb2[v & 4095u]; a += p[0] * xrot[j] + p[1] * xrot[j + 1];
			p = cb2[(v >> 12) & 4095u]; b += p[0] * xrot[j + 2] + p[1] * xrot[j + 3];
		}
		for(; c < rb; c += 3, j += 4){
			u32int v = (u32int)rr[c] | ((u32int)rr[c + 1] << 8) | ((u32int)rr[c + 2] << 16);
			a += cb[v & 63u] * xrot[j] + cb[(v >> 6) & 63u] * xrot[j + 1];
			b += cb[(v >> 12) & 63u] * xrot[j + 2] + cb[(v >> 18) & 63u] * xrot[j + 3];
		}
		out[r] = (a + b) * f16f(sc[r]);
	}
}

static void
lamq_rtr_fast(float *out, uchar *data, int rows, int cols, int nw, int rate,
              float *xrot, float *cb, int r0, int r1)
{
	static const int kseqs[7][4] = {
		{ 1, 1, 1, 1 },
		{ 1, 1, 1, 2 },
		{ 1, 2, 1, 2 },
		{ 1, 2, 2, 2 },
		{ 2, 2, 2, 2 },
		{ 2, 2, 2, 3 },
		{ 2, 3, 2, 3 },
	};
	const int *kseq = kseqs[rate];
	int k0 = kseq[0], k1 = kseq[1], k2 = kseq[2], k3 = kseq[3];
	int ksum = k0 + k1 + k2 + k3;
	int s0 = k1 + k2 + k3, s1 = k2 + k3, s2 = k3;
	int total = nw * 32;
	vlong rb = (vlong)nw * 4;
	ushort *sc = (ushort*)(data + (vlong)rows * rb);
	int r;

	for(r = r0; r + 3 < r1; r += 4){
		uchar *p0 = data + (vlong)r * rb;
		uchar *p1 = p0 + rb;
		uchar *p2 = p1 + rb;
		uchar *p3 = p2 + rb;
		float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
		int bit = total, j = 0;

		for(; j < cols && bit > total - 64; j += 4){
			int s;
			for(s = 0; s < 4; s++){
				int wi, sh;
				u32int *w;
				float xv = xrot[j + s];
				bit -= kseq[s];
				wi = bit >> 5;
				sh = bit & 31;
				w = (u32int*)p0; { u32int w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a0 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
				w = (u32int*)p1; { u32int w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a1 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
				w = (u32int*)p2; { u32int w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a2 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
				w = (u32int*)p3; { u32int w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a3 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
			}
		}
		for(; j + 3 < cols && bit >= ksum + 64; j += 4){
			int lo = bit - ksum;
			int boff = lo >> 3, bsh = lo & 7;
			uvlong v0, v1, v2, v3;
			float x0 = xrot[j], x1 = xrot[j + 1], x2 = xrot[j + 2], x3 = xrot[j + 3];
			memmove(&v0, p0 + boff, 8); memmove(&v1, p1 + boff, 8);
			memmove(&v2, p2 + boff, 8); memmove(&v3, p3 + boff, 8);
			v0 >>= bsh; v1 >>= bsh; v2 >>= bsh; v3 >>= bsh;
			a0 += cb[(v0 >> s0) & 0xfffu] * x0 + cb[(v0 >> s1) & 0xfffu] * x1 + cb[(v0 >> s2) & 0xfffu] * x2 + cb[v0 & 0xfffu] * x3;
			a1 += cb[(v1 >> s0) & 0xfffu] * x0 + cb[(v1 >> s1) & 0xfffu] * x1 + cb[(v1 >> s2) & 0xfffu] * x2 + cb[v1 & 0xfffu] * x3;
			a2 += cb[(v2 >> s0) & 0xfffu] * x0 + cb[(v2 >> s1) & 0xfffu] * x1 + cb[(v2 >> s2) & 0xfffu] * x2 + cb[v2 & 0xfffu] * x3;
			a3 += cb[(v3 >> s0) & 0xfffu] * x0 + cb[(v3 >> s1) & 0xfffu] * x1 + cb[(v3 >> s2) & 0xfffu] * x2 + cb[v3 & 0xfffu] * x3;
			bit = lo;
		}
		for(; j < cols; j += 4){
			int s;
			for(s = 0; s < 4; s++){
				int wi, sh;
				u32int *w;
				float xv = xrot[j + s];
				bit -= kseq[s];
				wi = bit >> 5;
				sh = bit & 31;
				w = (u32int*)p0; { u32int w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a0 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
				w = (u32int*)p1; { u32int w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a1 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
				w = (u32int*)p2; { u32int w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a2 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
				w = (u32int*)p3; { u32int w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a3 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
			}
		}
		out[r]     = a0 * f16f(sc[r]);
		out[r + 1] = a1 * f16f(sc[r + 1]);
		out[r + 2] = a2 * f16f(sc[r + 2]);
		out[r + 3] = a3 * f16f(sc[r + 3]);
	}
	for(; r < r1; r++){
		uchar *p = data + (vlong)r * rb;
		float a0 = 0.0f;
		int bit = total, j = 0;

		for(; j < cols; j += 4){
			int s;
			for(s = 0; s < 4; s++){
				int wi, sh;
				u32int *w = (u32int*)p;
				u32int w0, w1;
				bit -= kseq[s];
				wi = bit >> 5;
				sh = bit & 31;
				w0 = w[wi];
				w1 = (wi + 1 < nw) ? w[wi + 1] : 0u;
				a0 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xrot[j + s];
			}
		}
		out[r] = a0 * f16f(sc[r]);
	}
}

#define LAMQ_MAXB 512

static struct {
	int inited;
	int useavx2;
	AI *ai;
	float cblm6[64];
	float cblm6_2[4096][2];
	float cbrtr[4096];
	float paley12[12][12];
	float rtrsigns768[768];
	float rtrsigns4096[4096];
	int rtrnwords[7];
	int rtrbo768[7][768];
	int rtrbo4096[7][4096];
	LamqSign scache[LAMQSMAX];
	int nscache;
	Lock slk;
	float xrot_t[MAXTHREADS][4096];
	float *xrot_src_t[MAXTHREADS];
	u32int xrot_seed_t[MAXTHREADS];
	int xrot_n_t[MAXTHREADS];
	float moexrot1[768];
	float moeh[32][4096];
	float moehrot[32][4096];
	float *wrow_t[MAXTHREADS][4];
	int maxb;
	/* Batched prefill / MTP verify scratch (LAMQ_MAXB tokens). */
	int bready;
	float *bwr[LAMQ_MAXB];
	float *bxnorm[LAMQ_MAXB], *bscnorm[LAMQ_MAXB], *bu[LAMQ_MAXB], *bxrot[LAMQ_MAXB];
	float *bq[LAMQ_MAXB], *bk[LAMQ_MAXB], *bv[LAMQ_MAXB], *bgate[LAMQ_MAXB];
	float *bdecay[LAMQ_MAXB], *bbeta[LAMQ_MAXB], *by[LAMQ_MAXB];
	float *baq[LAMQ_MAXB], *battno[LAMQ_MAXB], *baqin[LAMQ_MAXB], *baiq[LAMQ_MAXB], *baiw[LAMQ_MAXB];
	float *bdfh[LAMQ_MAXB];
	float *bglog[LAMQ_MAXB], *blatx[LAMQ_MAXB], *blatxr[LAMQ_MAXB], *blatsum[LAMQ_MAXB];
	float *bsh[LAMQ_MAXB], *btmp[LAMQ_MAXB];
	float *beh[LAMQ_MAXB * 10], *behr[LAMQ_MAXB * 10];
	int bsel[LAMQ_MAXB][32];
	float bw[LAMQ_MAXB][32];
	/* Grouped expert lists for batched RTR MoE. */
	int beact[512], nbeact;
	int behoff[512], behcnt[512];
	int bepair_t[LAMQ_MAXB * 32], bepair_s[LAMQ_MAXB * 32];
	float bepair_w[LAMQ_MAXB * 32];
} lamq;

static void
lamqmt19937signs(float *out, int n, u32int seed)
{
	u32int mt[624];
	int idx = 624, i;

	mt[0] = seed;
	for(i = 1; i < 624; i++)
		mt[i] = 1812433253u * (mt[i - 1] ^ (mt[i - 1] >> 30)) + (u32int)i;
	for(i = 0; i < n; i++){
		u32int y, hi = 0;
		int k;
		for(k = 0; k < 2; k++){
			if(idx >= 624){
				int j;
				for(j = 0; j < 624; j++){
					u32int w = (mt[j] & 0x80000000u) | (mt[(j + 1) % 624] & 0x7FFFFFFFu);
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
lamqpaley12(float P[12][12])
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

static void
lamqboinit(int *bo, int cols, const int *kseq, int klen)
{
	int periods = cols / klen, p, s, total = 0, end = 0, i = 0;

	assert(cols % klen == 0);
	for(s = 0; s < klen; s++)
		total += kseq[s];
	total *= periods;
	for(p = 0; p < periods; p++){
		for(s = 0; s < klen; s++){
			end += kseq[s];
			bo[i++] = total - end;
		}
	}
}

static void
lamqinit(AI *ai)
{
	static const int kseq0[] = { 1 };
	static const int kseq1[] = { 1, 1, 1, 2 };
	static const int kseq2[] = { 1, 2 };
	static const int kseq3[] = { 1, 2, 2, 2 };
	static const int kseq4[] = { 2 };
	static const int kseq5[] = { 2, 2, 2, 3 };
	static const int kseq6[] = { 2, 3 };
	static const int *kseqs[7] = { kseq0, kseq1, kseq2, kseq3, kseq4, kseq5, kseq6 };
	static const int klens[7] = { 1, 4, 2, 4, 1, 4, 2 };
	int i, r;
	ushort *h;

	if(lamq.inited && lamq.ai == ai)
		return;
	lock(&lamq.slk);
	if(lamq.inited && lamq.ai == ai){
		unlock(&lamq.slk);
		return;
	}
	assert(ai->ch_cblm6.data != nil && ai->ch_cbrtr.data != nil);
	h = (ushort*)ai->ch_cblm6.data;
	for(i = 0; i < 64; i++)
		lamq.cblm6[i] = f16f(h[i]);
	for(i = 0; i < 4096; i++){
		lamq.cblm6_2[i][0] = lamq.cblm6[i & 63u];
		lamq.cblm6_2[i][1] = lamq.cblm6[(i >> 6) & 63u];
	}
	h = (ushort*)ai->ch_cbrtr.data;
	for(i = 0; i < 4096; i++)
		lamq.cbrtr[i] = f16f(h[i]);
	lamqpaley12(lamq.paley12);
	lamqmt19937signs(lamq.rtrsigns768, 768, 0u);
	lamqmt19937signs(lamq.rtrsigns4096, 4096, 0u);
	for(r = 0; r < 7; r++){
		lamq.rtrnwords[r] = (768 * (4 + r)) / 128;
		lamqboinit(lamq.rtrbo768[r], 768, kseqs[r], klens[r]);
		lamqboinit(lamq.rtrbo4096[r], 4096, kseqs[r], klens[r]);
	}
	for(i = 0; i < MAXTHREADS; i++)
		lamq.xrot_src_t[i] = nil;
	lamq.useavx2 = (getenv("CHLAMQ_SCALAR") == nil);
	lamq.maxb = LAMQ_MAXB;
	if(getenv("CHLAMQ_MAXB") != nil){
		int v = atoi(getenv("CHLAMQ_MAXB"));
		if(v >= 1 && v <= LAMQ_MAXB)
			lamq.maxb = v;
	}
	lamq.ai = ai;
	lamq.inited = 1;
	unlock(&lamq.slk);
}

static float*
lamqgetsigns(u32int seed, int n)
{
	int i;
	float *s;

	if(seed == 0u){
		if(n == 768)
			return lamq.rtrsigns768;
		if(n == 4096)
			return lamq.rtrsigns4096;
	}
	for(i = 0; i < lamq.nscache; i++){
		if(lamq.scache[i].seed == seed && lamq.scache[i].n == n)
			return lamq.scache[i].signs;
	}
	lock(&lamq.slk);
	for(i = 0; i < lamq.nscache; i++){
		if(lamq.scache[i].seed == seed && lamq.scache[i].n == n){
			s = lamq.scache[i].signs;
			unlock(&lamq.slk);
			return s;
		}
	}
	assert(lamq.nscache < LAMQSMAX);
	s = malloc((ulong)n * sizeof(float));
	if(s == nil)
		sysfatal("lamqgetsigns: oom");
	lamqmt19937signs(s, n, seed);
	lamq.scache[lamq.nscache].seed = seed;
	lamq.scache[lamq.nscache].n = n;
	lamq.scache[lamq.nscache].signs = s;
	lamq.nscache++;
	unlock(&lamq.slk);
	return s;
}

static void
lamqrhtfwd(float *out, float *x, float *signs, int n)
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
					acc += srow[k] * lamq.paley12[j][k];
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
lamqq4g64rows(float *out, uchar *data, int rows, int cols, float *x, int r0, int r1)
{
	int ng = cols >> 6;
	int rb = cols >> 1;
	ushort *sc = (ushort*)(data + (vlong)rows * rb);
	ushort *bi = sc + (vlong)rows * ng;
	int r, g, c;

	for(r = r0; r < r1; r++){
		uchar *rr = data + (vlong)r * rb;
		ushort *sr = sc + (vlong)r * ng;
		ushort *br = bi + (vlong)r * ng;
		float acc = 0.0f;
		for(g = 0; g < ng; g++){
			float s = bf16f(sr[g]), b = bf16f(br[g]), gs = 0.0f, xs = 0.0f;
			uchar *rg = rr + (g << 5);
			float *xg = x + (g << 6);
			for(c = 0; c < 32; c++){
				uchar byte = rg[c];
				float x0 = xg[c * 2], x1 = xg[c * 2 + 1];
				gs += (float)(byte & 15u) * x0 + (float)(byte >> 4) * x1;
				xs += x0 + x1;
			}
			acc += gs * s + xs * b;
		}
		out[r] = acc;
	}
}

static void
lamqlm6rows(float *out, uchar *data, int rows, int cols, float *xrot, int r0, int r1)
{
	int rb = (cols * 3) >> 2;
	ushort *sc = (ushort*)(data + (vlong)rows * rb);
	float *cb = lamq.cblm6;
	int r, c;

	for(r = r0; r < r1; r++){
		uchar *rr = data + (vlong)r * rb;
		float s = f16f(sc[r]), acc = 0.0f;
		int j = 0;
		for(c = 0; c < rb; c += 3, j += 4){
			u32int v = (u32int)rr[c] | ((u32int)rr[c + 1] << 8) | ((u32int)rr[c + 2] << 16);
			acc += cb[v & 63u] * xrot[j]
			     + cb[(v >> 6) & 63u] * xrot[j + 1]
			     + cb[(v >> 12) & 63u] * xrot[j + 2]
			     + cb[(v >> 18) & 63u] * xrot[j + 3];
		}
		out[r] = acc * s;
	}
}

static void
lamqrtrrows(float *out, uchar *data, int rows, int cols, int rate, float *xrot, int r0, int r1)
{
	int nw = (cols == 768) ? lamq.rtrnwords[rate] : ((lamq.rtrnwords[rate] * 16) / 3);
	ushort *sc = (ushort*)(data + (vlong)rows * nw * 4);
	int *bo = (cols == 768) ? lamq.rtrbo768[rate] : lamq.rtrbo4096[rate];
	float *cb = lamq.cbrtr;
	int r, j;

	for(r = r0; r < r1; r++){
		u32int *wp = (u32int*)(data + (vlong)r * nw * 4);
		float s = f16f(sc[r]), acc = 0.0f;
		for(j = 0; j < cols; j++){
			int b = bo[j];
			int wi = b >> 5, sh = b & 31;
			u32int w0 = wp[wi];
			u32int w1 = (wi + 1 < nw) ? wp[wi + 1] : 0u;
			u32int code = (sh == 0) ? (w0 & 0xFFFu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xFFFu);
			acc += cb[code] * xrot[j];
		}
		out[r] = acc * s;
	}
}

static int
lamqiskind(int kind)
{
	return kind == Q4_G64 || kind == LM6 || (kind >= RTR1 && kind <= RTR2P5);
}

static void
lamqgemvrows(float *out, Tensor *w, float *x, int r0, int r1, int tid)
{
	float *xrot;
	float *signs;

	if(w->kind == Q4_G64){
#ifdef ARCH6
		if(lamq.useavx2)
			lamqq4g64_avx2(out, (uchar*)w->data, w->rows, w->cols, x, r0, r1);
		else
#endif
			lamqq4g64rows(out, (uchar*)w->data, w->rows, w->cols, x, r0, r1);
		return;
	}
	if(lamq.xrot_src_t[tid] != x || lamq.xrot_seed_t[tid] != w->seed || lamq.xrot_n_t[tid] != w->cols){
		signs = lamqgetsigns(w->seed, w->cols);
		lamqrhtfwd(lamq.xrot_t[tid], x, signs, w->cols);
		lamq.xrot_src_t[tid] = x;
		lamq.xrot_seed_t[tid] = w->seed;
		lamq.xrot_n_t[tid] = w->cols;
	}
	xrot = lamq.xrot_t[tid];
	if(w->kind == LM6){
		if(lamq.useavx2)
			lamq_lm6_fast(out, (uchar*)w->data, w->rows, w->cols, xrot, lamq.cblm6, lamq.cblm6_2, r0, r1);
		else
			lamqlm6rows(out, (uchar*)w->data, w->rows, w->cols, xrot, r0, r1);
	} else {
		int rate = w->kind - RTR1;
		if(lamq.useavx2){
			int nw = (w->cols == 768) ? lamq.rtrnwords[rate] : ((lamq.rtrnwords[rate] * 16) / 3);
			lamq_rtr_fast(out, (uchar*)w->data, w->rows, w->cols, nw, rate, xrot, lamq.cbrtr, r0, r1);
		} else
			lamqrtrrows(out, (uchar*)w->data, w->rows, w->cols, rate, xrot, r0, r1);
	}
}

static void
chgemv(float *out, Tensor *w, float *x)
{
	Tensor xt, ot;

	if(lamqiskind(w->kind)){
		lamqgemvrows(out, w, x, 0, w->rows, 0);
		return;
	}
	xt = tensorvec(x, F32, w->cols);
	ot = tensorvec(out, F32, w->rows);
	gemv(&ot, w, &xt);
}

static void
chrowslice(int rows, int align, int tid, int nactive, int *r0out, int *r1out)
{
	int ng, mask = align - 1, r0, r1;

	if(align <= 1){
		r0 = (int)(((vlong)rows * tid) / nactive);
		r1 = (int)(((vlong)rows * (tid + 1)) / nactive);
	} else if((rows & mask) == 0){
		ng = rows / align;
		r0 = ((tid * ng) / nactive) * align;
		r1 = (((tid + 1) * ng) / nactive) * align;
	} else {
		r0 = (tid == 0) ? 0 : ((((rows * tid) / nactive) + mask) & ~mask);
		r1 = (tid == nactive - 1) ? rows : ((((rows * (tid + 1)) / nactive) + mask) & ~mask);
	}
	if(r0 > rows) r0 = rows;
	if(r1 > rows) r1 = rows;
	*r0out = r0;
	*r1out = r1;
}

static void
chgemvpar(float *out, Tensor *w, float *x, int tid, int nactive)
{
	int align = (w->kind == Q8_K64 || w->kind == Q4_K128 || w->kind == Z7_K128 || w->kind == D2_5H_K64) ? 16 : 1;
	int r0, r1;
	Tensor ws;

	if(lamqiskind(w->kind)){
		if(nactive <= 1 || w->rows < 32){
			if(tid == 0)
				lamqgemvrows(out, w, x, 0, w->rows, tid);
			return;
		}
		chrowslice(w->rows, 1, tid, nactive, &r0, &r1);
		if(r0 < r1)
			lamqgemvrows(out, w, x, r0, r1, tid);
		return;
	}
	if(nactive <= 1 || w->rows < 32){
		if(tid == 0)
			chgemv(out, w, x);
		return;
	}
	chrowslice(w->rows, align, tid, nactive, &r0, &r1);
	if(r0 >= r1)
		return;
	ws = tensorslicerows(w, r0, r1);
	chgemv(out + r0, &ws, x);
}

static void
chrmsnorm(float *out, float *in, Tensor *w, int n, float eps)
{
	float ss = 0.0f, inv;
	int i;

	for(i = 0; i < n; i++)
		ss += in[i] * in[i];
	inv = 1.0f / sqrtf(ss / (float)n + eps);
	if(w->kind == BF16){
		ushort *wp = (ushort*)w->data;
		for(i = 0; i < n; i++)
			out[i] = in[i] * inv * bf16f(wp[i]);
	} else {
		float *wp = (float*)w->data;
		for(i = 0; i < n; i++)
			out[i] = in[i] * inv * wp[i];
	}
}

static void
chlayernorm(float *out, float *in, Tensor *w, Tensor *b, int n, float eps)
{
	float mean = 0.0f, var = 0.0f, d, inv;
	int i;

	for(i = 0; i < n; i++)
		mean += in[i];
	mean /= (float)n;
	for(i = 0; i < n; i++){
		d = in[i] - mean;
		var += d * d;
	}
	inv = 1.0f / sqrtf(var / (float)n + eps);
	for(i = 0; i < n; i++)
		out[i] = (in[i] - mean) * inv * chload1(w, i) + chload1(b, i);
}

static void
chclampedrelu2(float *x, int n, float clamp)
{
	float invclamp = 1.0f / clamp;
	int i;

	for(i = 0; i < n; i++){
		float v = x[i], u, u2, num, den, c;
		if(v <= 0.0f){
			x[i] = 0.0f;
			continue;
		}
		u = v * invclamp;
		if(u >= 4.0f){
			c = clamp;
		} else {
			u2 = u * u;
			num = u * (135135.0f + u2 * (17325.0f + u2 * (378.0f + u2)));
			den = 135135.0f + u2 * (62370.0f + u2 * (3150.0f + 28.0f * u2));
			c = clamp * (num / den);
		}
		c = bf16f(f16bf(c));
		x[i] = (c > 0.0f) ? c * c : 0.0f;
	}
}

static void
chwrread(float *out, float *streams, Tensor *rlogit, int nres, int d)
{
	float g[8];
	int k, i;

	assert(nres <= nelem(g));
	for(k = 0; k < nres; k++)
		g[k] = chsig(chload1(rlogit, k));
	for(i = 0; i < d; i++){
		float acc = 0.0f;
		for(k = 0; k < nres; k++)
			acc += g[k] * streams[(vlong)k * d + i];
		out[i] = acc;
	}
}

static void
chwrwrite(float *streams, float *u, Tensor *wlogit, Tensor *retlogit, int nres, int d)
{
	int k, i;
	float maxforget = 0.1f;

	for(k = 0; k < nres; k++){
		/* Checkpoint stores retention_logit with forget-gate sign. */
		float g = 1.0f - maxforget * chsig(chload1(retlogit, k));
		float w = 2.0f * chsig(chload1(wlogit, k));
		float *sk = streams + (vlong)k * d;
		for(i = 0; i < d; i++)
			sk[i] = sk[i] * g + w * u[i];
	}
}

typedef struct ChonkWork ChonkWork;
struct ChonkWork {
	AISession *s;
	u32int *tokens;
	int ntokens;
	u32int startpos;
	float *logitsout;

	float *xnorm, *scnorm, *u;
	float *gq, *gk, *gv, *ggate, *gdecay, *gbeta, *gy;
	float *aq, *aattno, *aqin, *aiq, *aiw, *asc;
	int *asel, aselcap, asccap;
	float *dfh;
	float *mglog, *msig, *mlatx, *mlatsum, *msh, *mtmp;
	float *mlat_t[MAXTHREADS], *meh_t[MAXTHREADS], *meout_t[MAXTHREADS];
	int msel[32];
	float mw[32];
	AI *bufai;
#ifdef USE_GPU
	int gpumoe;
	int gpumiss[32], gpunmiss;
	float gpumissw[32];
	LayerWeights *gpulw;
	long gpujob1;
	uchar _pad1[64 - sizeof(long)];
	long gpujob2;
	uchar _pad2[64 - sizeof(long)];
	schar *mxq1;
	int *mxsum1;
	float *mxs1;
	schar *mxq2_t[MAXTHREADS];
	int *mxsum2_t[MAXTHREADS];
	float *mxs2_t[MAXTHREADS];
	int mxq2_stride, mxsum2_stride, mxs2_stride;
	int gpupf;
	int pf_nt, pf_nact;
	int *pf_act, *pf_eoff, *pf_ecnt, *pf_etok, *pf_tslot;
	float *pf_ewt;
	int *pf_sel;
	float *pf_wt;
	float *pf_bias;
	unsigned char *pf_cpdst;
	int pf_cpe0, pf_cpe1;
	void **pf_cpw1, **pf_cpw2;
	long long pf_cpstr, pf_cpw1b, pf_cpw2b;
	float *pf_embeds, *pf_mglog, *pf_mlatx, *pf_mlatsum;
	float *pf_latsum_t[MAXTHREADS];
	schar *pf_xq1;
	int *pf_xsum1;
	float *pf_xs1;
	int pf_cap_tok, pf_cap_pairs;
#endif
	int mtpmode;
	u32int mtp_tok;
	int mtp_pos;
	float *mtp_hin, *mtp_hout, *mtp_cat, *mtp_logits;
};

static ChonkWork cw;

static void
chonkbufinit(AI *ai, int nactive)
{
	int d = (int)ai->dmodel, qdim, kdim, vdim, odim, nv, nh, i;
	int anh = (int)ai->nheads, ahd = (int)ai->dhead;
	int idxh = (int)ai->dsa_nheads, idxd = (int)ai->dsa_dhead;
	int ne = (int)ai->nexperts, lat = (int)ai->moe_latentdim;
	int edff = (int)ai->moe_dff, sdff = (int)ai->shared_dff;

	if(cw.bufai == ai)
		return;
	free(cw.xnorm); free(cw.gq); free(cw.aq); free(cw.dfh); free(cw.mglog);
	for(i = 0; i < MAXTHREADS; i++){
		free(cw.mlat_t[i]); cw.mlat_t[i] = nil;
		cw.meh_t[i] = nil;
		cw.meout_t[i] = nil;
	}
	cw.xnorm = calloc(d * 3, sizeof(float));
	nv = (int)ai->gdp_nvheads;
	nh = (int)ai->gdp_nhouseholder;
	qdim = (int)(ai->gdp_nqkheads * ai->gdp_dk);
	kdim = qdim * nh;
	vdim = nv * (int)ai->gdp_dv * nh;
	odim = nv * (int)ai->gdp_dv;
	cw.gq = calloc(qdim + kdim + vdim + odim + nv + nv * nh + odim, sizeof(float));
	cw.gk = cw.gq + qdim;
	cw.gv = cw.gk + kdim;
	cw.ggate = cw.gv + vdim;
	cw.gdecay = cw.ggate + odim;
	cw.gbeta = cw.gdecay + nv;
	cw.gy = cw.gbeta + nv * nh;

	cw.aq = calloc(anh * ahd + anh * ahd + d + idxh * idxd + idxh, sizeof(float));
	cw.aattno = cw.aq + anh * ahd;
	cw.aqin = cw.aattno + anh * ahd;
	cw.aiq = cw.aqin + d;
	cw.aiw = cw.aiq + idxh * idxd;

	cw.dfh = calloc(ai->dff, sizeof(float));

	cw.mglog = calloc(ne + ne + lat + lat + sdff + d, sizeof(float));
	cw.msig = cw.mglog + ne;
	cw.mlatx = cw.msig + ne;
	cw.mlatsum = cw.mlatx + lat;
	cw.msh = cw.mlatsum + lat;
	cw.mtmp = cw.msh + sdff;
#ifdef USE_GPU
	if(lat > 0 && edff > 0){
		int nb1 = (lat + 31) >> 5;
		int nb2 = (edff + 31) >> 5;
		int topk = (int)ai->nexperts_used;
		if(topk <= 0 || topk > 32) topk = 32;
		cw.mxq1 = calloc((ulong)((nb1 + 3) & ~3) * 32, 1);
		cw.mxsum1 = calloc((ulong)((nb1 + 3) & ~3) * 8, sizeof(int));
		cw.mxs1 = calloc((ulong)((nb1 + 3) & ~3), sizeof(float));
		cw.mxq2_stride = ((nb2 + 3) & ~3) * 32;
		cw.mxsum2_stride = ((nb2 + 3) & ~3) * 8;
		cw.mxs2_stride = (nb2 + 3) & ~3;
		for(i = 0; i < MAXTHREADS; i++){
			cw.mxq2_t[i] = calloc((ulong)topk * cw.mxq2_stride, 1);
			cw.mxsum2_t[i] = calloc((ulong)topk * cw.mxsum2_stride, sizeof(int));
			cw.mxs2_t[i] = calloc((ulong)topk * cw.mxs2_stride, sizeof(float));
		}
	}
#endif

	cw.scnorm = cw.xnorm + d;
	cw.u = cw.scnorm + d;

	if(cw.xnorm == nil || cw.gq == nil || cw.aq == nil || cw.dfh == nil || cw.mglog == nil)
		sysfatal("chonk: oom allocating scratch buffers");

	for(i = 0; i < MAXTHREADS; i++){
		cw.mlat_t[i] = calloc(lat + edff + lat, sizeof(float));
		if(cw.mlat_t[i] == nil)
			sysfatal("chonk: oom allocating thread MoE scratch");
		cw.meh_t[i] = cw.mlat_t[i] + lat;
		cw.meout_t[i] = cw.meh_t[i] + edff;
	}
	USED(nactive);
	cw.bufai = ai;
}

static void
chonkstateinit(AISession *s, int needpos)
{
	AI *ai = s->ai;
	int cap, qdim, kdim, vdim, cdim, nfull, ngdp;

	if(s->ch_wrstreams == nil)
		s->ch_wrstreams = calloc((ulong)ai->nresiduals * ai->dmodel, sizeof(float));
	if(s->ch_gdpstate == nil){
		ngdp = ai->ch_ngdp;
		qdim = (int)(ai->gdp_nqkheads * ai->gdp_dk);
		kdim = qdim * (int)ai->gdp_nhouseholder;
		vdim = (int)(ai->gdp_nvheads * ai->gdp_dv * ai->gdp_nhouseholder);
		cdim = qdim + kdim + vdim;
		s->ch_gdpstate = calloc((ulong)ngdp * ai->gdp_nvheads * ai->gdp_dv * ai->gdp_dk, sizeof(float));
		s->ch_gdpconv = calloc((ulong)ngdp * cdim * (ai->gdp_convk - 1), sizeof(float));
	}
	if(needpos > s->ch_capseq){
		cap = s->ch_capseq ? s->ch_capseq : 1024;
		while(cap < needpos)
			cap *= 2;
		nfull = ai->ch_nfull;
		s->ch_kcache = realloc(s->ch_kcache, (ulong)nfull * cap * ai->dhead * sizeof(float));
		s->ch_vcache = realloc(s->ch_vcache, (ulong)nfull * cap * ai->dhead * sizeof(float));
		s->ch_idxcache = realloc(s->ch_idxcache, (ulong)nfull * cap * ai->dsa_dhead * sizeof(float));
		if(s->ch_kcache == nil || s->ch_vcache == nil || s->ch_idxcache == nil)
			sysfatal("chonk: oom growing kv/idx cache to %d", cap);
		s->ch_capseq = cap;
	}
	if(needpos > cw.asccap){
		cw.asccap = needpos < 1024 ? 1024 : needpos * 2;
		cw.asc = realloc(cw.asc, (ulong)cw.asccap * sizeof(float));
		if(cw.asc == nil)
			sysfatal("chonk: oom growing attn score buf");
	}
	if((int)ai->dsa_topk > cw.aselcap){
		cw.aselcap = (int)ai->dsa_topk;
		cw.asel = realloc(cw.asel, (ulong)cw.aselcap * sizeof(int));
		if(cw.asel == nil)
			sysfatal("chonk: oom growing dsa sel buf");
	}
}

void
chonkfree(AISession *s)
{
	if(s == nil)
		return;
#ifdef USE_GPU
	if(s->gpusessid >= 0 && gpuchonkready())
		gpuchonksessionfree(s->gpusessid);
	s->gpusessid = -1;
#endif
	free(s->ch_kcache); s->ch_kcache = nil;
	free(s->ch_vcache); s->ch_vcache = nil;
	free(s->ch_idxcache); s->ch_idxcache = nil;
	free(s->ch_gdpstate); s->ch_gdpstate = nil;
	free(s->ch_gdpconv); s->ch_gdpconv = nil;
	free(s->ch_wrstreams); s->ch_wrstreams = nil;
	s->ch_capseq = 0;
	free(s->ch_mtpkcache); s->ch_mtpkcache = nil;
	free(s->ch_mtpvcache); s->ch_mtpvcache = nil;
	free(s->ch_mtpidxcache); s->ch_mtpidxcache = nil;
	free(s->ch_mtph); s->ch_mtph = nil;
	free(s->ch_mtpwr); s->ch_mtpwr = nil;
	s->ch_mtpcapseq = 0;
	s->ch_mtph_valid = 0;
}

static void
chconv1dpar(float *x, float *cs, Tensor *cwgt, int dim, int K, int tid, int nactive)
{
	int c, c0, c1, j;
	float w[16];

	assert(K <= nelem(w));
	chrowslice(dim, 1, tid, nactive, &c0, &c1);
	for(c = c0; c < c1; c++){
		float *st = cs + (vlong)c * (K - 1);
		float acc = 0.0f;
		if(cwgt->kind == BF16){
			ushort *wp = (ushort*)cwgt->data + (vlong)c * K;
			for(j = 0; j < K; j++)
				w[j] = bf16f(wp[j]);
		} else {
			float *wp = (float*)cwgt->data + (vlong)c * K;
			for(j = 0; j < K; j++)
				w[j] = wp[j];
		}
		for(j = 0; j < K - 1; j++)
			acc += st[j] * w[j];
		acc += x[c] * w[K - 1];
		for(j = 0; j < K - 2; j++)
			st[j] = st[j + 1];
		st[K - 2] = x[c];
		x[c] = chsilu(acc);
	}
}

static void
chgdppar(AISession *s, AI *ai, LayerWeights *lw, int layer, float *xnorm, float *out, int tid, int nactive, int *sense)
{
	int gidx = ai->ch_gdpidx[layer];
	int nqk = (int)ai->gdp_nqkheads, nv = (int)ai->gdp_nvheads;
	int dk = (int)ai->gdp_dk, dv = (int)ai->gdp_dv;
	int K = (int)ai->gdp_convk, nh = (int)ai->gdp_nhouseholder;
	int qdim = nqk * dk, kdim = qdim * nh, vdim = nv * dv * nh;
	int cdim = qdim + kdim + vdim;
	float *q = cw.gq, *k = cw.gk, *v = cw.gv;
	float *gate = cw.ggate, *decayl = cw.gdecay, *betal = cw.gbeta, *y = cw.gy;
	float *cs, *st;
	float qscale = 1.0f / sqrtf((float)dk);
	int h, j, r, c;
	ThreadMetric *m = &pool.metrics[tid];
	vlong w0, w1;
	uvlong tc;

	assert(gidx >= 0);
	w0 = wallstart(tid);
	cycles(&tc);
	chgemvpar(q, &lw->gdp_wq, xnorm, tid, nactive);
	chgemvpar(k, &lw->gdp_wk, xnorm, tid, nactive);
	chgemvpar(v, &lw->gdp_wv, xnorm, tid, nactive);
	chgemvpar(gate, &lw->gdp_wogate, xnorm, tid, nactive);
	if(tid == 0){
		chgemv(decayl, &lw->gdp_wdecay, xnorm);
		chgemv(betal, &lw->gdp_wbeta, xnorm);
	}
	cycleadd(&m->cyclesgdnproj, tc);
	barriersync(tid, nactive, sense, nil, &m->syncgdnproj);
	if(tid == 0){
		w1 = nsec();
		pool.wall.gdn_proj += w1 - w0;
		pool.wall.bytes_gdn_proj += tbytes(&lw->gdp_wq) + tbytes(&lw->gdp_wk) + tbytes(&lw->gdp_wv) +
			tbytes(&lw->gdp_wogate) + tbytes(&lw->gdp_wdecay) + tbytes(&lw->gdp_wbeta);
		w0 = w1;
	}

	cs = s->ch_gdpconv + (vlong)gidx * cdim * (K - 1);
	cycles(&tc);
	chconv1dpar(q, cs, &lw->gdp_qconv, qdim, K, tid, nactive);
	chconv1dpar(k, cs + (vlong)qdim * (K - 1), &lw->gdp_kconv, kdim, K, tid, nactive);
	chconv1dpar(v, cs + (vlong)(qdim + kdim) * (K - 1), &lw->gdp_vconv, vdim, K, tid, nactive);
	cycleadd(&m->cyclesgdnconv, tc);
	barriersync(tid, nactive, sense, nil, &m->syncgdnconv);
	if(tid == 0){
		w1 = nsec();
		pool.wall.gdn_conv += w1 - w0;
		pool.wall.bytes_gdn_conv += tbytes(&lw->gdp_qconv) + tbytes(&lw->gdp_kconv) + tbytes(&lw->gdp_vconv);
		pool.wall.bytes_gdn_conv_state += (vlong)cdim * (K - 1) * 2 * sizeof(float);
		w0 = w1;
	}

	st = s->ch_gdpstate + (vlong)gidx * nv * dv * dk;
	cycles(&tc);
	for(h = tid; h < nv; h += nactive){
		float *S = st + (vlong)h * dv * dk;
		float alog = chload1(&lw->gdp_alog, h);
		float dtb = chload1(&lw->gdp_dtbias, h);
		float logdec = -expf(alog) * chsoftplus(decayl[h] + dtb);
		float dec0 = expf(logdec);
		float *qh = q + (vlong)h * dk;
		float qn = 0.0f;
		float *yh, *gh, ss = 0.0f, inv;

		for(c = 0; c < dk; c++)
			qn += qh[c] * qh[c];
		qn = qscale / sqrtf(qn + 1e-6f);

		for(j = 0; j < nh; j++){
			float *kj = k + ((vlong)h * nh + j) * dk;
			float *vj = v + ((vlong)h * nh + j) * dv;
			float beta = chsig(betal[h * nh + j]);
			float kn = 0.0f;
			for(c = 0; c < dk; c++)
				kn += kj[c] * kj[c];
			kn = 1.0f / sqrtf(kn + 1e-6f);
			if(j == 0){
				for(r = 0; r < dv * dk; r++)
					S[r] *= dec0;
			}
			for(r = 0; r < dv; r++){
				float *Sr = S + (vlong)r * dk;
				float dot = 0.0f, vp;
				for(c = 0; c < dk; c++)
					dot += Sr[c] * (kj[c] * kn);
				vp = vj[r] - dot;
				for(c = 0; c < dk; c++)
					Sr[c] += beta * vp * (kj[c] * kn);
			}
		}
		yh = y + h * dv;
		gh = gate + h * dv;
		for(r = 0; r < dv; r++){
			float *Sr = S + (vlong)r * dk;
			float acc = 0.0f;
			for(c = 0; c < dk; c++)
				acc += Sr[c] * (qh[c] * qn);
			yh[r] = acc * chsilu(gh[r]);
			ss += yh[r] * yh[r];
		}
		inv = 1.0f / sqrtf(ss / (float)dv + ai->rmsnormε);
		for(r = 0; r < dv; r++)
			yh[r] = yh[r] * inv * chload1(&lw->gdp_onorm, h * dv + r);
	}
	cycleadd(&m->cyclesgdnrec, tc);
	barriersync(tid, nactive, sense, nil, &m->syncgdnrec);
	if(tid == 0){
		w1 = nsec();
		pool.wall.gdn_rec += w1 - w0;
		pool.wall.bytes_gdn_rec += tbytes(&lw->gdp_alog) + tbytes(&lw->gdp_dtbias) + tbytes(&lw->gdp_onorm);
		pool.wall.bytes_gdn_rec_state += (vlong)nv * dv * dk * 2 * sizeof(float);
		w0 = w1;
	}
	cycles(&tc);
	chgemvpar(out, &lw->gdp_wo, y, tid, nactive);
	cycleadd(&m->cyclesgdnout, tc);
	barriersync(tid, nactive, sense, nil, &m->syncnorm);
	if(tid == 0){
		pool.wall.gdn_out += nsec() - w0;
		pool.wall.bytes_gdn_out += tbytes(&lw->gdp_wo);
	}
}

static void
chattnpar(AISession *s, AI *ai, LayerWeights *lw, int layer, int pos, float *xnorm, float *out, int tid, int nactive, int *sense)
{
	int fidx = cw.mtpmode ? 0 : ai->ch_fullidx[layer];
	int nh = (int)ai->nheads, hd = (int)ai->dhead;
	int idxh = (int)ai->dsa_nheads, idxd = (int)ai->dsa_dhead;
	int topk = (int)ai->dsa_topk;
	int npos = pos + 1;
	float *q = cw.aq, *attno = cw.aattno, *qin = cw.aqin, *iq = cw.aiq, *iw = cw.aiw, *sc = cw.asc;
	float *kc, *vc, *idxcache, *ik;
	float attnscale = 1.0f / sqrtf((float)hd);
	float wscale = (1.0f / sqrtf((float)idxd)) * (1.0f / sqrtf((float)idxh));
	int *sel, nsel, h, j, d, ih;
	ThreadMetric *m = &pool.metrics[tid];
	vlong w0, w1;
	uvlong tc;

	assert(fidx >= 0);
	kc = s->ch_kcache + ((vlong)fidx * s->ch_capseq + pos) * hd;
	vc = s->ch_vcache + ((vlong)fidx * s->ch_capseq + pos) * hd;
	idxcache = s->ch_idxcache + (vlong)fidx * s->ch_capseq * idxd;
	ik = idxcache + (vlong)pos * idxd;

	w0 = wallstart(tid);
	cycles(&tc);
	chgemvpar(q, &lw->wq, xnorm, tid, nactive);
	if(tid == 0){
		chgemv(kc, &lw->wk, xnorm);
		chgemv(vc, &lw->wv, xnorm);
		chlayernorm(qin, xnorm, &lw->dsa_qinw, &lw->dsa_qinb, (int)ai->dmodel, ai->dsa_normeps);
		chgemv(iq, &lw->dsa_wqb, qin);
		chgemv(iw, &lw->dsa_wproj, xnorm);
		chgemv(ik, &lw->dsa_wk, xnorm);
		chlayernorm(ik, ik, &lw->dsa_knormw, &lw->dsa_knormb, idxd, ai->dsa_normeps);
		if(npos > topk){
			for(j = 0; j < npos; j++){
				float *kj = idxcache + (vlong)j * idxd;
				float tot = 0.0f;
				for(ih = 0; ih < idxh; ih++){
					float *qih = iq + ih * idxd;
					float dot = 0.0f;
					for(d = 0; d < idxd; d++)
						dot += qih[d] * kj[d];
					if(dot > 0.0f)
						tot += iw[ih] * dot;
				}
				sc[j] = tot * wscale;
			}
			for(ih = 0; ih < topk; ih++){
				int bi = 0;
				float bv = -1e30f;
				for(j = 0; j < npos; j++){
					if(sc[j] > bv){
						bv = sc[j];
						bi = j;
					}
				}
				cw.asel[ih] = bi;
				sc[bi] = -1e30f;
			}
		}
	}
	cycleadd(&m->cyclesq, tc);
	barriersync(tid, nactive, sense, nil, &m->syncproj);
	if(tid == 0){
		w1 = nsec();
		pool.wall.qkv += w1 - w0;
		pool.wall.bytes_qkv += tbytes(&lw->wq) + tbytes(&lw->wk) + tbytes(&lw->wv) +
			tbytes(&lw->dsa_wqb) + tbytes(&lw->dsa_wproj) + tbytes(&lw->dsa_wk);
		w0 = w1;
	}

	if(npos <= topk){
		nsel = npos;
		sel = nil;
	} else {
		nsel = topk;
		sel = cw.asel;
	}

	cycles(&tc);
	for(h = tid; h < nh; h += nactive){
		float *qh = q + h * hd;
		float *oh = attno + h * hd;
		float mx = -1e30f, sum = 0.0f;
		float lsc[256];
		float *sp = (nsel <= nelem(lsc)) ? lsc : malloc((ulong)nsel * sizeof(float));
		if(sp == nil)
			sysfatal("chonk: oom in attn scores");
		for(j = 0; j < nsel; j++){
			int pj = (sel != nil) ? sel[j] : j;
			float *kj = s->ch_kcache + ((vlong)fidx * s->ch_capseq + pj) * hd;
			float dot = 0.0f;
			for(d = 0; d < hd; d++)
				dot += qh[d] * kj[d];
			sp[j] = dot * attnscale;
			if(sp[j] > mx)
				mx = sp[j];
		}
		memset(oh, 0, (ulong)hd * sizeof(float));
		for(j = 0; j < nsel; j++){
			float e = expf(sp[j] - mx);
			int pj = (sel != nil) ? sel[j] : j;
			float *vj = s->ch_vcache + ((vlong)fidx * s->ch_capseq + pj) * hd;
			sum += e;
			for(d = 0; d < hd; d++)
				oh[d] += e * vj[d];
		}
		for(d = 0; d < hd; d++)
			oh[d] /= sum;
		if(sp != lsc)
			free(sp);
	}
	cycleadd(&m->cyclesattn, tc);
	barriersync(tid, nactive, sense, nil, &m->syncattncore);
	if(tid == 0){
		w1 = nsec();
		pool.wall.attn += w1 - w0;
		pool.wall.bytes_attn += (vlong)nsel * hd * 2 * sizeof(float);
		w0 = w1;
	}
	cycles(&tc);
	chgemvpar(out, &lw->wo, attno, tid, nactive);
	cycleadd(&m->cycleswo, tc);
	barriersync(tid, nactive, sense, nil, &m->syncnorm);
	if(tid == 0){
		pool.wall.wo += nsec() - w0;
		pool.wall.bytes_wo += tbytes(&lw->wo);
	}
}

static void
chdensepar(AI *ai, LayerWeights *lw, float *xnorm, float *out, int tid, int nactive, int *sense)
{
	int r0, r1;
	ThreadMetric *m = &pool.metrics[tid];
	vlong w0, w1;
	uvlong tc;

	w0 = wallstart(tid);
	cycles(&tc);
	chgemvpar(cw.dfh, &lw->w1, xnorm, tid, nactive);
	cycleadd(&m->cyclesswiglu, tc);
	barriersync(tid, nactive, sense, nil, &m->syncswiglu);
	chrowslice((int)ai->dff, 1, tid, nactive, &r0, &r1);
	if(r0 < r1)
		chclampedrelu2(cw.dfh + r0, r1 - r0, ai->sqreluclamp);
	barriersync(tid, nactive, sense, nil, &m->syncswiglu);
	if(tid == 0){
		w1 = nsec();
		pool.wall.w13 += w1 - w0;
		pool.wall.bytes_w13 += tbytes(&lw->w1);
		w0 = w1;
	}
	cycles(&tc);
	chgemvpar(out, &lw->w2, cw.dfh, tid, nactive);
	cycleadd(&m->cyclesw2, tc);
	barriersync(tid, nactive, sense, nil, &m->syncffn);
	if(tid == 0){
		pool.wall.w2 += nsec() - w0;
		pool.wall.bytes_w2 += tbytes(&lw->w2);
	}
}

static void
chmoepar(AI *ai, LayerWeights *lw, float *scnorm, float *ffnnorm, float *out, int tid, int nactive, int *sense)
{
	int ne = (int)ai->nexperts, topk = (int)ai->nexperts_used;
	int lat = (int)ai->moe_latentdim, d = (int)ai->dmodel;
	int edff = (int)ai->moe_dff, sdff = (int)ai->shared_dff;
	float *latx = cw.mlatx, *latsum = cw.mlatsum, *sh = cw.msh, *tmp = cw.mtmp;
	float *tl = cw.mlat_t[tid], *eh = cw.meh_t[tid], *eout = cw.meout_t[tid];
	int i, j, bi, r0, r1;
	float wsum = 0.0f;
	ThreadMetric *m = &pool.metrics[tid];
	vlong w0, w1, ebytes = 0;
	uvlong tc;

	assert(topk <= nelem(cw.msel));
	w0 = wallstart(tid);
	cycles(&tc);
	chgemvpar(cw.mglog, &lw->gate, scnorm, tid, nactive);
	chgemvpar(latx, &lw->lat_down, scnorm, tid, nactive);
	chgemvpar(sh, &lw->shr_w1, ffnnorm, tid, nactive);
	cycleadd(&m->cyclesrouter, tc);
	barriersync(tid, nactive, sense, nil, &m->syncrouter);

	if(tid == 0){
		for(i = 0; i < ne; i++)
			cw.msig[i] = chsig(cw.mglog[i]);
		for(i = 0; i < topk; i++){
			float bv = -1e30f;
			bi = 0;
			for(j = 0; j < ne; j++){
				float key = cw.msig[j] + chload1(&lw->lat_biases, j);
				int k, used = 0;
				for(k = 0; k < i; k++){
					if(cw.msel[k] == j){
						used = 1;
						break;
					}
				}
				if(!used && key > bv){
					bv = key;
					bi = j;
				}
			}
			cw.msel[i] = bi;
			cw.mw[i] = cw.msig[bi];
			wsum += cw.mw[i];
		}
		for(i = 0; i < topk; i++)
			cw.mw[i] = (cw.mw[i] / wsum) * ai->moe_routedscale;
	}
	chrowslice(sdff, 1, tid, nactive, &r0, &r1);
	if(r0 < r1)
		chclampedrelu2(sh + r0, r1 - r0, ai->sqreluclamp);
	barriersync(tid, nactive, sense, nil, &m->syncrouter);
	if(tid == 0){
		w1 = nsec();
		pool.wall.router += w1 - w0;
		pool.wall.bytes_router += tbytes(&lw->gate) + tbytes(&lw->lat_down) + tbytes(&lw->shr_w1) + tbytes(&lw->lat_biases);
		w0 = w1;
	}

	cycles(&tc);
	memset(tl, 0, (ulong)lat * sizeof(float));
	if(ai->ch_quantfmt == 1){
		/* Row-parallel RTR across ALL threads eliminates idle T10..T11 and mixed-rate skew. */
		int tot1 = topk * edff, g0, g1;
		int tot2 = topk * lat;
		if(tid == 0)
			lamqrhtfwd(lamq.moexrot1, latx, lamq.rtrsigns768, lat);
		barriersync(tid, nactive, sense, nil, &m->syncrouter);
		chrowslice(tot1, 1, tid, nactive, &g0, &g1);
		while(g0 < g1){
			int k = g0 / edff;
			int r0w = g0 - k * edff;
			int r1w = (g1 - k * edff < edff) ? (g1 - k * edff) : edff;
			int eid = cw.msel[k];
			Tensor *w1t = &lw->mxw1[eid];
			int rate = w1t->kind - RTR1;
			if(lamq.useavx2)
				lamq_rtr_fast(lamq.moeh[k], (uchar*)w1t->data, edff, lat, lamq.rtrnwords[rate], rate,
					lamq.moexrot1, lamq.cbrtr, r0w, r1w);
			else
				lamqrtrrows(lamq.moeh[k], (uchar*)w1t->data, edff, lat, rate, lamq.moexrot1, r0w, r1w);
			g0 = k * edff + r1w;
		}
		barriersync(tid, nactive, sense, nil, &m->syncswiglu);
		for(i = tid; i < topk; i += nactive){
			chclampedrelu2(lamq.moeh[i], edff, ai->sqreluclamp);
			lamqrhtfwd(lamq.moehrot[i], lamq.moeh[i], lamq.rtrsigns4096, edff);
		}
		barriersync(tid, nactive, sense, nil, &m->syncswiglu);
		chrowslice(tot2, 1, tid, nactive, &g0, &g1);
		while(g0 < g1){
			int k = g0 / lat;
			int r0w = g0 - k * lat;
			int r1w = (g1 - k * lat < lat) ? (g1 - k * lat) : lat;
			int eid = cw.msel[k];
			float wi = cw.mw[k];
			Tensor *w2t = &lw->mxw2[eid];
			int rate = w2t->kind - RTR1;
			int nw2 = (lamq.rtrnwords[rate] * 16) / 3;
			if(lamq.useavx2)
				lamq_rtr_fast(eout, (uchar*)w2t->data, lat, edff, nw2, rate,
					lamq.moehrot[k], lamq.cbrtr, r0w, r1w);
			else
				lamqrtrrows(eout, (uchar*)w2t->data, lat, edff, rate, lamq.moehrot[k], r0w, r1w);
			for(j = r0w; j < r1w; j++)
				tl[j] += wi * eout[j];
			g0 = k * lat + r1w;
		}
	} else {
		for(i = tid; i < topk; i += nactive){
			int eid = cw.msel[i];
			float wi = cw.mw[i];
			chgemv(eh, &lw->mxw1[eid], latx);
			chclampedrelu2(eh, edff, ai->sqreluclamp);
			chgemv(eout, &lw->mxw2[eid], eh);
			for(j = 0; j < lat; j++)
				tl[j] += wi * eout[j];
		}
	}
	chgemvpar(tmp, &lw->shr_w2, sh, tid, nactive);
	cycleadd(&m->cyclesswiglu, tc);
	barriersync(tid, nactive, sense, nil, &m->syncswiglu);
	if(tid == 0){
		w1 = nsec();
		for(i = 0; i < topk; i++)
			ebytes += tbytes(&lw->mxw1[cw.msel[i]]) + tbytes(&lw->mxw2[cw.msel[i]]);
		pool.wall.w13 += w1 - w0;
		pool.wall.bytes_w13 += ebytes + tbytes(&lw->shr_w2);
		w0 = w1;
	}

	if(tid == 0){
		memset(latsum, 0, (ulong)lat * sizeof(float));
		for(i = 0; i < nactive; i++){
			float *ti = cw.mlat_t[i];
			for(j = 0; j < lat; j++)
				latsum[j] += ti[j];
		}
		chrmsnorm(latsum, latsum, &lw->lat_norm, lat, ai->rmsnormε);
	}
	barriersync(tid, nactive, sense, nil, &m->syncffn);

	cycles(&tc);
	chgemvpar(out, &lw->lat_up, latsum, tid, nactive);
	chrowslice(d, 1, tid, nactive, &r0, &r1);
	for(j = r0; j < r1; j++)
		out[j] += tmp[j];
	cycleadd(&m->cyclesw2, tc);
	barriersync(tid, nactive, sense, nil, &m->syncffn);
	if(tid == 0){
		pool.wall.w2 += nsec() - w0;
		pool.wall.bytes_w2 += tbytes(&lw->lat_up) + tbytes(&lw->lat_norm);
	}
}

#ifdef USE_GPU
#ifdef ARCH6
extern void mxfp4gemv_avx2(float *out, uchar *codes, uchar *scales, float *x, int rows, int cols);
extern void mxfp4gemv_avx512(float *out, uchar *codes, uchar *scales, float *x, int rows, int cols);
extern void mxfp4vnni_avx512(float *out, uchar *codes, uchar *scales, schar *xq, int *xsum, float *xs, int rows, int cols);
extern void mxfp4vnni4_avx512(float *out, int outstride, uchar *codes, uchar *scales, schar **xq4, int **xsum4, float **xs4, int rows, int cols);
#endif

static void
chmxfp4quantx_off(schar *xq, int *xsum, float *xs, float *x, int r0, int n)
{
	int b0 = r0 >> 5, nb = n >> 5;
	int b, i, j, m;

	assert((r0 & 127) == 0 && (n & 127) == 0);
	for(b = b0; b < b0 + nb; b++){
		float *xb = x + (b << 5);
		float amax = 0.0f, d, invd;
		int g = b >> 2, lane = b & 3;
		schar *xa = xq + (g << 7) + (lane << 4);
		schar *xbp = xa + 64;
		int *sa = xsum + (g << 5) + (lane << 2);
		int *sb = sa + 16;

		for(i = 0; i < 32; i++){
			float v = fabsf(xb[i]);
			if(v > amax)
				amax = v;
		}
		d = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
		invd = (d > 1e-18f) ? (1.0f / d) : 0.0f;
		xs[b] = d * 0.5f;
		for(j = 0; j < 4; j++){
			int sm = 0;
			for(m = 0; m < 4; m++){
				float t = xb[j * 4 + m] * invd;
				int q = (int)(t + (t >= 0.0f ? 0.5f : -0.5f));
				if(q > 127) q = 127;
				if(q < -127) q = -127;
				xa[j * 4 + m] = (schar)q;
				sm += q;
			}
			sa[j] = -12 * sm;
		}
		for(j = 0; j < 4; j++){
			int sm = 0;
			for(m = 0; m < 4; m++){
				float t = xb[16 + j * 4 + m] * invd;
				int q = (int)(t + (t >= 0.0f ? 0.5f : -0.5f));
				if(q > 127) q = 127;
				if(q < -127) q = -127;
				xbp[j * 4 + m] = (schar)q;
				sm += q;
			}
			sb[j] = -12 * sm;
		}
	}
}

static void
chmxfp4quantx(schar *xq, int *xsum, float *xs, float *x, int cols)
{
	chmxfp4quantx_off(xq, xsum, xs, x, 0, cols);
}

static void
chmxfp4vnnirows(float *out, Tensor *w, schar *xq, int *xsum, float *xs, int r0, int r1)
{
	int rows = w->rows, cols = w->cols, nb = cols >> 5, cbytes = nb << 4;
	uchar *codes = (uchar*)w->data + (vlong)r0 * cbytes;
	uchar *scales = (uchar*)w->data + (vlong)rows * cbytes + (vlong)r0 * nb;

#ifdef ARCH6
	mxfp4vnni_avx512(out, codes, scales, xq, xsum, xs, r1 - r0, cols);
#else
	USED(out); USED(codes); USED(scales); USED(xq); USED(xsum); USED(xs); USED(r1);
	sysfatal("chmxfp4vnnirows: requires AVX-512 VNNI");
#endif
}

static void
chmxfp4vnni4rows(float *out, int outstride, Tensor *w, schar **xq4, int **xsum4, float **xs4, int r0, int r1)
{
	int rows = w->rows, cols = w->cols, nb = cols >> 5, cbytes = nb << 4;
	uchar *codes = (uchar*)w->data + (vlong)r0 * cbytes;
	uchar *scales = (uchar*)w->data + (vlong)rows * cbytes + (vlong)r0 * nb;

#ifdef ARCH6
	mxfp4vnni4_avx512(out, outstride, codes, scales, xq4, xsum4, xs4, r1 - r0, cols);
#else
	USED(out); USED(outstride); USED(codes); USED(scales); USED(xq4); USED(xsum4); USED(xs4); USED(r1);
	sysfatal("chmxfp4vnni4rows: requires AVX-512 VNNI");
#endif
}

static void
chmxfp4rows(float *out, Tensor *w, float *x, int r0, int r1)
{
	int rows = w->rows, cols = w->cols, nb = cols >> 5, cbytes = nb << 4;
	uchar *codes = (uchar*)w->data + (vlong)r0 * cbytes;
	uchar *scales = (uchar*)w->data + (vlong)rows * cbytes + (vlong)r0 * nb;

#ifdef ARCH6
	if(kernels.avx512vnni){
		mxfp4gemv_avx512(out, codes, scales, x, r1 - r0, cols);
		return;
	}
	if(kernels.avx2){
		mxfp4gemv_avx2(out, codes, scales, x, r1 - r0, cols);
		return;
	}
#endif
	{
		Tensor wt = { .data = w->data, .kind = MXFP4, .rows = r1 - r0, .cols = cols };
		USED(codes); USED(scales); USED(wt);
		sysfatal("chmxfp4rows: requires AVX2/AVX-512");
	}
}
#endif

static void
lamq_dequant_row_lm6(float *wrow, uchar *rr, int cols, float *cb, float (*cb2)[2])
{
	int rb = (cols * 3) >> 2;
	int c = 0, j = 0;

	for(; c + 4 <= rb; c += 3, j += 4){
		u32int v;
		float *p0, *p1;
		memmove(&v, rr + c, 4);
		p0 = cb2[v & 4095u]; p1 = cb2[(v >> 12) & 4095u];
		wrow[j] = p0[0]; wrow[j + 1] = p0[1];
		wrow[j + 2] = p1[0]; wrow[j + 3] = p1[1];
	}
	for(; c < rb; c += 3, j += 4){
		u32int v = (u32int)rr[c] | ((u32int)rr[c + 1] << 8) | ((u32int)rr[c + 2] << 16);
		wrow[j] = cb[v & 63u]; wrow[j + 1] = cb[(v >> 6) & 63u];
		wrow[j + 2] = cb[(v >> 12) & 63u]; wrow[j + 3] = cb[(v >> 18) & 63u];
	}
}

static void
lamq_dequant_row_q4g64(float *wrow, uchar *rr, ushort *sr, ushort *br, int cols)
{
	int ng = cols >> 6, g, c;

	for(g = 0; g < ng; g++){
		float s = bf16f(sr[g]), bias = bf16f(br[g]);
		uchar *rg = rr + (g << 5);
		float *wg = wrow + (g << 6);
		for(c = 0; c < 32; c++){
			uchar byte = rg[c];
			wg[c * 2]     = (float)(byte & 15u) * s + bias;
			wg[c * 2 + 1] = (float)(byte >> 4)  * s + bias;
		}
	}
}

static void
lamq_dequant_row_rtr(float *wrow, uchar *p, int cols, int nw, int rate, float *cb)
{
	static const int kseqs[7][4] = {
		{ 1, 1, 1, 1 },
		{ 1, 1, 1, 2 },
		{ 1, 2, 1, 2 },
		{ 1, 2, 2, 2 },
		{ 2, 2, 2, 2 },
		{ 2, 2, 2, 3 },
		{ 2, 3, 2, 3 },
	};
	const int *kseq = kseqs[rate];
	int ksum = kseq[0] + kseq[1] + kseq[2] + kseq[3];
	int s0 = kseq[1] + kseq[2] + kseq[3], s1 = kseq[2] + kseq[3], s2 = kseq[3];
	int total = nw * 32, bit = total, j = 0;

	for(; j < cols && bit > total - 64; j += 4){
		int s;
		for(s = 0; s < 4; s++){
			int wi, sh; u32int *w = (u32int*)p; u32int w0, w1;
			bit -= kseq[s]; wi = bit >> 5; sh = bit & 31;
			w0 = w[wi]; w1 = (wi + 1 < nw) ? w[wi + 1] : 0u;
			wrow[j + s] = cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)];
		}
	}
	for(; j + 3 < cols && bit >= ksum + 64; j += 4){
		int lo = bit - ksum; uvlong v;
		memmove(&v, p + (lo >> 3), 8); v >>= (lo & 7);
		wrow[j]     = cb[(v >> s0) & 0xfffu];
		wrow[j + 1] = cb[(v >> s1) & 0xfffu];
		wrow[j + 2] = cb[(v >> s2) & 0xfffu];
		wrow[j + 3] = cb[v & 0xfffu];
		bit = lo;
	}
	for(; j < cols; j += 4){
		int s;
		for(s = 0; s < 4; s++){
			int wi, sh; u32int *w = (u32int*)p; u32int w0, w1;
			bit -= kseq[s]; wi = bit >> 5; sh = bit & 31;
			w0 = w[wi]; w1 = (wi + 1 < nw) ? w[wi + 1] : 0u;
			wrow[j + s] = cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)];
		}
	}
}

static void
lamq_apply_dot_batch(float **outs, int r, float *wrow, float **xs, int nt, int cols, float scale)
{
	int b0, bn, b;
	float o4[4];

#ifdef ARCH6
	if((cols & 7) == 0){
		for(b0 = 0; b0 < nt; b0 += 4){
			bn = nt - b0;
			if(bn > 4) bn = 4;
			lamqdot4_avx2(o4, wrow,
				xs[b0],
				xs[b0 + (bn > 1 ? 1 : 0)],
				xs[b0 + (bn > 2 ? 2 : 0)],
				xs[b0 + (bn > 3 ? 3 : 0)],
				cols);
			for(b = 0; b < bn; b++)
				outs[b0 + b][r] = o4[b] * scale;
		}
		return;
	}
#endif
	for(b = 0; b < nt; b++){
		float acc = 0.0f, *xb = xs[b];
		int c;
		for(c = 0; c < cols; c++)
			acc += wrow[c] * xb[c];
		outs[b][r] = acc * scale;
	}
}

static void
lamq_apply_dot4x3_batch(float **outs, int r, float **w4, float **xs, int nt, int cols, float s4[4])
{
	int b0, bn, rr;
	float o12[12];

#ifdef ARCH6
	if((cols & 7) == 0 && nt >= 3){
		for(b0 = 0; b0 + 2 < nt; b0 += 3){
			float *x3[3] = { xs[b0], xs[b0 + 1], xs[b0 + 2] };
			lamqgemm4x3_avx2(o12, w4, x3, cols);
			for(rr = 0; rr < 4; rr++){
				float sc = s4[rr];
				outs[b0][r + rr]     = o12[rr * 3]     * sc;
				outs[b0 + 1][r + rr] = o12[rr * 3 + 1] * sc;
				outs[b0 + 2][r + rr] = o12[rr * 3 + 2] * sc;
			}
		}
		bn = nt - b0;
		if(bn > 0){
			for(rr = 0; rr < 4; rr++)
				lamq_apply_dot_batch(outs, r + rr, w4[rr], xs + b0, bn, cols, s4[rr]);
		}
		return;
	}
#endif
	for(rr = 0; rr < 4; rr++)
		lamq_apply_dot_batch(outs, r + rr, w4[rr], xs, nt, cols, s4[rr]);
}

static void
lamq_lm6_batch(float **outs, uchar *data, int rows, int cols, float **xrots, int nt,
               float *cb, float (*cb2)[2], int r0, int r1, float *wrow[4])
{
	int rb = (cols * 3) >> 2;
	ushort *sc = (ushort*)(data + (vlong)rows * rb);
	int r;

	assert(nt <= LAMQ_MAXB && cols <= 12288);
	if(nt == 1){
		lamq_lm6_fast(outs[0], data, rows, cols, xrots[0], cb, cb2, r0, r1);
		return;
	}
	for(r = r0; r + 3 < r1; r += 4){
		float s4[4];
		int k;
		for(k = 0; k < 4; k++){
			lamq_dequant_row_lm6(wrow[k], data + (vlong)(r + k) * rb, cols, cb, cb2);
			s4[k] = f16f(sc[r + k]);
		}
		lamq_apply_dot4x3_batch(outs, r, wrow, xrots, nt, cols, s4);
	}
	for(; r < r1; r++){
		lamq_dequant_row_lm6(wrow[0], data + (vlong)r * rb, cols, cb, cb2);
		lamq_apply_dot_batch(outs, r, wrow[0], xrots, nt, cols, f16f(sc[r]));
	}
}

static void
lamq_q4g64_batch(float **outs, uchar *data, int rows, int cols, float **xs, int nt, int r0, int r1, float *wrow[4])
{
	int ng = cols >> 6;
	int rb = cols >> 1;
	ushort *sc = (ushort*)(data + (vlong)rows * rb);
	ushort *bi = sc + (vlong)rows * ng;
	float s4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
	int r;

	assert(nt <= LAMQ_MAXB && cols <= 12288);
	if(nt == 1){
#ifdef ARCH6
		if(lamq.useavx2)
			lamqq4g64_avx2(outs[0], data, rows, cols, xs[0], r0, r1);
		else
#endif
			lamqq4g64rows(outs[0], data, rows, cols, xs[0], r0, r1);
		return;
	}
	for(r = r0; r + 3 < r1; r += 4){
		int k;
		for(k = 0; k < 4; k++)
			lamq_dequant_row_q4g64(wrow[k], data + (vlong)(r + k) * rb,
				sc + (vlong)(r + k) * ng, bi + (vlong)(r + k) * ng, cols);
		lamq_apply_dot4x3_batch(outs, r, wrow, xs, nt, cols, s4);
	}
	for(; r < r1; r++){
		lamq_dequant_row_q4g64(wrow[0], data + (vlong)r * rb, sc + (vlong)r * ng, bi + (vlong)r * ng, cols);
		lamq_apply_dot_batch(outs, r, wrow[0], xs, nt, cols, 1.0f);
	}
}

static void
lamq_rtr_batch(float **outs, uchar *data, int rows, int cols, int nw, int rate,
               float **xrots, int nt, float *cb, int r0, int r1, float *wrow[4])
{
	vlong rb = (vlong)nw * 4;
	ushort *sc = (ushort*)(data + (vlong)rows * rb);
	int r;

	assert(nt <= LAMQ_MAXB && cols <= 12288);
	if(nt == 1){
		lamq_rtr_fast(outs[0], data, rows, cols, nw, rate, xrots[0], cb, r0, r1);
		return;
	}
	for(r = r0; r + 3 < r1; r += 4){
		float s4[4];
		int k;
		for(k = 0; k < 4; k++){
			lamq_dequant_row_rtr(wrow[k], data + (vlong)(r + k) * rb, cols, nw, rate, cb);
			s4[k] = f16f(sc[r + k]);
		}
		lamq_apply_dot4x3_batch(outs, r, wrow, xrots, nt, cols, s4);
	}
	for(; r < r1; r++){
		lamq_dequant_row_rtr(wrow[0], data + (vlong)r * rb, cols, nw, rate, cb);
		lamq_apply_dot_batch(outs, r, wrow[0], xrots, nt, cols, f16f(sc[r]));
	}
}

static void
lamq_dense_batch(float **outs, Tensor *w, float **xs, int nt, int r0, int r1, float *wrow[4])
{
	float s4[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
	int r, c, cols = w->cols, k;

	assert(nt <= LAMQ_MAXB && cols <= 12288);
	if(w->kind == BF16){
		ushort *wd = (ushort*)w->data;
		for(r = r0; r + 3 < r1; r += 4){
			for(k = 0; k < 4; k++){
				ushort *wr = wd + (vlong)(r + k) * cols;
				float *dst = wrow[k];
				for(c = 0; c < cols; c++)
					dst[c] = bf16f(wr[c]);
			}
			lamq_apply_dot4x3_batch(outs, r, wrow, xs, nt, cols, s4);
		}
		for(; r < r1; r++){
			ushort *wr = wd + (vlong)r * cols;
			float *dst = wrow[0];
			for(c = 0; c < cols; c++)
				dst[c] = bf16f(wr[c]);
			lamq_apply_dot_batch(outs, r, dst, xs, nt, cols, 1.0f);
		}
	} else if(w->kind == F32){
		float *wd = (float*)w->data;
		for(r = r0; r + 3 < r1; r += 4){
			float *wp[4];
			for(k = 0; k < 4; k++)
				wp[k] = wd + (vlong)(r + k) * cols;
			lamq_apply_dot4x3_batch(outs, r, wp, xs, nt, cols, s4);
		}
		for(; r < r1; r++)
			lamq_apply_dot_batch(outs, r, wd + (vlong)r * cols, xs, nt, cols, 1.0f);
	} else {
		sysfatal("lamq_dense_batch: unsupported kind %d", w->kind);
	}
}

static void
lamqbatchbufinit(AI *ai)
{
	int d = (int)ai->dmodel, nres = (int)ai->nresiduals;
	int qdim = (int)(ai->gdp_nqkheads * ai->gdp_dk);
	int kdim = qdim * (int)ai->gdp_nhouseholder;
	int vdim = (int)(ai->gdp_nvheads * ai->gdp_dv * ai->gdp_nhouseholder);
	int gdim = (int)(ai->gdp_nvheads * ai->gdp_dv);
	int adim = (int)(ai->nheads * ai->dhead);
	int dff = (int)ai->dff, lat = (int)ai->moe_latentdim, edff = (int)ai->moe_dff;
	int ne = (int)ai->nexperts, topk = (int)ai->nexperts_used;
	int b;

	if(lamq.bready)
		return;
	lock(&lamq.slk);
	if(lamq.bready){
		unlock(&lamq.slk);
		return;
	}
	for(b = 0; b < LAMQ_MAXB; b++){
		lamq.bwr[b] = calloc((ulong)nres * d, sizeof(float));
		lamq.bxnorm[b] = calloc((ulong)d, sizeof(float));
		lamq.bscnorm[b] = calloc((ulong)d, sizeof(float));
		lamq.bu[b] = calloc((ulong)d, sizeof(float));
		lamq.bxrot[b] = calloc(4096, sizeof(float));
		lamq.bq[b] = calloc((ulong)qdim, sizeof(float));
		lamq.bk[b] = calloc((ulong)kdim, sizeof(float));
		lamq.bv[b] = calloc((ulong)vdim, sizeof(float));
		lamq.bgate[b] = calloc((ulong)gdim, sizeof(float));
		lamq.bdecay[b] = calloc((ulong)ai->gdp_nvheads, sizeof(float));
		lamq.bbeta[b] = calloc((ulong)(ai->gdp_nvheads * ai->gdp_nhouseholder), sizeof(float));
		lamq.by[b] = calloc((ulong)gdim, sizeof(float));
		lamq.baq[b] = calloc((ulong)adim, sizeof(float));
		lamq.battno[b] = calloc((ulong)adim, sizeof(float));
		lamq.baqin[b] = calloc((ulong)ai->dmodel, sizeof(float));
		lamq.baiq[b] = calloc((ulong)(ai->dsa_nheads * ai->dsa_dhead), sizeof(float));
		lamq.baiw[b] = calloc((ulong)ai->dsa_nheads, sizeof(float));
		lamq.bdfh[b] = calloc((ulong)dff, sizeof(float));
		lamq.bglog[b] = calloc((ulong)ne, sizeof(float));
		lamq.blatx[b] = calloc((ulong)lat, sizeof(float));
		lamq.blatxr[b] = calloc((ulong)lat, sizeof(float));
		lamq.blatsum[b] = calloc((ulong)lat, sizeof(float));
		lamq.bsh[b] = calloc((ulong)ai->shared_dff, sizeof(float));
		lamq.btmp[b] = calloc((ulong)d, sizeof(float));
		assert(lamq.bwr[b] != nil && lamq.bdfh[b] != nil && lamq.bxrot[b] != nil);
	}
	for(b = 0; b < LAMQ_MAXB * topk; b++){
		lamq.beh[b] = calloc((ulong)edff, sizeof(float));
		lamq.behr[b] = calloc((ulong)edff, sizeof(float));
		assert(lamq.beh[b] != nil && lamq.behr[b] != nil);
	}
	for(b = 0; b < MAXTHREADS; b++){
		int k;
		for(k = 0; k < 4; k++){
			lamq.wrow_t[b][k] = malloc(12288 * sizeof(float));
			assert(lamq.wrow_t[b][k] != nil);
		}
	}
	lamq.bready = 1;
	unlock(&lamq.slk);
}

static void
lamqgemvbatchpar(float **outs, Tensor *w, float **xs, int nt, int tid, int nactive, int *sense, uvlong *syncslot)
{
	int r0, r1, b;

	if(w->kind == LM6){
		float *signs = lamqgetsigns(w->seed, w->cols);
		for(b = tid; b < nt; b += nactive)
			lamqrhtfwd(lamq.bxrot[b], xs[b], signs, w->cols);
		barriersync(tid, nactive, sense, nil, syncslot);
		chrowslice(w->rows, 1, tid, nactive, &r0, &r1);
		if(r0 < r1)
			lamq_lm6_batch(outs, (uchar*)w->data, w->rows, w->cols, lamq.bxrot, nt, lamq.cblm6, lamq.cblm6_2, r0, r1, lamq.wrow_t[tid]);
		return;
	}
	chrowslice(w->rows, 1, tid, nactive, &r0, &r1);
	if(r0 >= r1)
		return;
	if(w->kind == Q4_G64)
		lamq_q4g64_batch(outs, (uchar*)w->data, w->rows, w->cols, xs, nt, r0, r1, lamq.wrow_t[tid]);
	else
		lamq_dense_batch(outs, w, xs, nt, r0, r1, lamq.wrow_t[tid]);
}

static void
lamqbatchpar(int tid, int nactive, int *sense)
{
	AISession *s = cw.s;
	AI *ai = s->ai;
	int d = (int)ai->dmodel, nres = (int)ai->nresiduals;
	int nv = (int)ai->gdp_nvheads, dk = (int)ai->gdp_dk, dv = (int)ai->gdp_dv;
	int nh = (int)ai->gdp_nhouseholder, K = (int)ai->gdp_convk;
	int qdim = (int)(ai->gdp_nqkheads * dk), kdim = qdim * nh, vdim = nv * dv * nh;
	int cdim = qdim + kdim + vdim;
	int nheads = (int)ai->nheads, dhead = (int)ai->dhead;
	int ne = (int)ai->nexperts, topk = (int)ai->nexperts_used;
	int lat = (int)ai->moe_latentdim, edff = (int)ai->moe_dff, sdff = (int)ai->shared_dff;
	float qscale = 1.0f / sqrtf((float)dk);
	float attscale = 1.0f / sqrtf((float)dhead);
	ThreadMetric *m = &pool.metrics[tid];
	int base, nt, t, l, k, h, r, c, j, i;
	vlong w0, w1;
	uvlong tc;

	for(base = 0; base < cw.ntokens; base += lamq.maxb){
		nt = cw.ntokens - base;
		if(nt > lamq.maxb)
			nt = lamq.maxb;

		w0 = wallstart(tid);
		if(tid == 0){
			for(t = 0; t < nt; t++){
				u32int tok = cw.tokens[base + t];
				Tensor erow = tensorsliceoffset(&ai->tokenembeddingtable, (vlong)tok * d, d);
				tensorcopyf32(lamq.bu[t], erow.data, erow.kind, d);
				for(k = 0; k < nres; k++)
					memmove(lamq.bwr[t] + (vlong)k * d, lamq.bu[t], (ulong)d * sizeof(float));
			}
		}
		barriersync(tid, nactive, sense, nil, &m->syncnormred);
		if(tid == 0){
			pool.wall.embed += nsec() - w0;
			pool.wall.bytes_embed += (vlong)nt * tensorbytes(ai->tokenembeddingtable.kind, 1, d);
		}

		for(l = 0; l < (int)ai->nlayers; l++){
			LayerWeights *lw = &ai->layers[l];
			w0 = wallstart(tid);
			for(t = tid; t < nt; t += nactive){
				if(lw->is_moe){
					chwrread(lamq.bscnorm[t], lamq.bwr[t], &lw->lat_reader, nres, d);
					chrmsnorm(lamq.bscnorm[t], lamq.bscnorm[t], &lw->lat_prenorm, d, ai->rmsnormε);
				}
				if(lw->type != LAYER_DENSE_FFN){
					chwrread(lamq.bxnorm[t], lamq.bwr[t], &lw->wr_aread, nres, d);
					chrmsnorm(lamq.bxnorm[t], lamq.bxnorm[t], &lw->rmsattweight, d, ai->rmsnormε);
				}
			}
			barriersync(tid, nactive, sense, nil, &m->syncnorm);
			if(tid == 0){
				pool.wall.norm += nsec() - w0;
				if(lw->is_moe) pool.wall.bytes_norm += tbytes(&lw->lat_prenorm);
				if(lw->type != LAYER_DENSE_FFN) pool.wall.bytes_norm += tbytes(&lw->rmsattweight);
			}

			if(lw->type == LAYER_LINEAR_ATTN){
				int gidx = ai->ch_gdpidx[l];
				float *cs = s->ch_gdpconv + (vlong)gidx * cdim * (K - 1);
				float *st = s->ch_gdpstate + (vlong)gidx * nv * dv * dk;

				w0 = wallstart(tid);
				cycles(&tc);
				lamqgemvbatchpar(lamq.bq, &lw->gdp_wq, lamq.bxnorm, nt, tid, nactive, sense, &m->syncgdnproj);
				barriersync(tid, nactive, sense, nil, &m->syncgdnproj);
				lamqgemvbatchpar(lamq.bk, &lw->gdp_wk, lamq.bxnorm, nt, tid, nactive, sense, &m->syncgdnproj);
				barriersync(tid, nactive, sense, nil, &m->syncgdnproj);
				lamqgemvbatchpar(lamq.bv, &lw->gdp_wv, lamq.bxnorm, nt, tid, nactive, sense, &m->syncgdnproj);
				barriersync(tid, nactive, sense, nil, &m->syncgdnproj);
				lamqgemvbatchpar(lamq.bgate, &lw->gdp_wogate, lamq.bxnorm, nt, tid, nactive, sense, &m->syncgdnproj);
				barriersync(tid, nactive, sense, nil, &m->syncgdnproj);
				lamqgemvbatchpar(lamq.bdecay, &lw->gdp_wdecay, lamq.bxnorm, nt, tid, nactive, sense, &m->syncgdnproj);
				lamqgemvbatchpar(lamq.bbeta, &lw->gdp_wbeta, lamq.bxnorm, nt, tid, nactive, sense, &m->syncgdnproj);
				cycleadd(&m->cyclesgdnproj, tc);
				barriersync(tid, nactive, sense, nil, &m->syncgdnproj);
				if(tid == 0){
					w1 = nsec();
					pool.wall.gdn_proj += w1 - w0;
					pool.wall.bytes_gdn_proj += tbytes(&lw->gdp_wq) + tbytes(&lw->gdp_wk) + tbytes(&lw->gdp_wv) +
						tbytes(&lw->gdp_wogate) + tbytes(&lw->gdp_wdecay) + tbytes(&lw->gdp_wbeta);
					w0 = w1;
				}
				cycles(&tc);
				for(t = 0; t < nt; t++){
					chconv1dpar(lamq.bq[t], cs, &lw->gdp_qconv, qdim, K, tid, nactive);
					chconv1dpar(lamq.bk[t], cs + (vlong)qdim * (K - 1), &lw->gdp_kconv, kdim, K, tid, nactive);
					chconv1dpar(lamq.bv[t], cs + (vlong)(qdim + kdim) * (K - 1), &lw->gdp_vconv, vdim, K, tid, nactive);
					for(h = tid; h < nv; h += nactive){
						float *S = st + (vlong)h * dv * dk;
						float alog = chload1(&lw->gdp_alog, h);
						float dtb = chload1(&lw->gdp_dtbias, h);
						float logdec = -expf(alog) * chsoftplus(lamq.bdecay[t][h] + dtb);
						float dec0 = expf(logdec);
						float *qh = lamq.bq[t] + (vlong)h * dk;
						float qn = 0.0f, ss = 0.0f, inv;
						float *yh, *gh;
						for(c = 0; c < dk; c++) qn += qh[c] * qh[c];
						qn = qscale / sqrtf(qn + 1e-6f);
						for(j = 0; j < nh; j++){
							float *kj = lamq.bk[t] + ((vlong)h * nh + j) * dk;
							float *vj = lamq.bv[t] + ((vlong)h * nh + j) * dv;
							float beta = chsig(lamq.bbeta[t][h * nh + j]);
							float kn = 0.0f;
							for(c = 0; c < dk; c++) kn += kj[c] * kj[c];
							kn = 1.0f / sqrtf(kn + 1e-6f);
							if(j == 0)
								for(r = 0; r < dv * dk; r++) S[r] *= dec0;
							for(r = 0; r < dv; r++){
								float *Sr = S + (vlong)r * dk;
								float dot = 0.0f, vp;
								for(c = 0; c < dk; c++) dot += Sr[c] * (kj[c] * kn);
								vp = vj[r] - dot;
								for(c = 0; c < dk; c++) Sr[c] += beta * vp * (kj[c] * kn);
							}
						}
						yh = lamq.by[t] + h * dv;
						gh = lamq.bgate[t] + h * dv;
						for(r = 0; r < dv; r++){
							float *Sr = S + (vlong)r * dk;
							float acc = 0.0f;
							for(c = 0; c < dk; c++) acc += Sr[c] * (qh[c] * qn);
							yh[r] = acc * chsilu(gh[r]);
							ss += yh[r] * yh[r];
						}
						inv = 1.0f / sqrtf(ss / (float)dv + ai->rmsnormε);
						for(r = 0; r < dv; r++)
							yh[r] = yh[r] * inv * chload1(&lw->gdp_onorm, h * dv + r);
					}
					barriersync(tid, nactive, sense, nil, &m->syncgdnrec);
				}
				cycleadd(&m->cyclesgdnrec, tc);
				if(tid == 0){
					w1 = nsec();
					pool.wall.gdn_rec += w1 - w0;
					pool.wall.bytes_gdn_rec += (vlong)nt * (tbytes(&lw->gdp_alog) + tbytes(&lw->gdp_dtbias) + tbytes(&lw->gdp_onorm));
					pool.wall.bytes_gdn_rec_state += (vlong)nt * nv * dv * dk * 2 * sizeof(float);
					w0 = w1;
				}
				cycles(&tc);
				lamqgemvbatchpar(lamq.bu, &lw->gdp_wo, lamq.by, nt, tid, nactive, sense, &m->syncgdnproj);
				cycleadd(&m->cyclesgdnout, tc);
				barriersync(tid, nactive, sense, nil, &m->syncgdnproj);
				if(tid == 0){
					pool.wall.gdn_out += nsec() - w0;
					pool.wall.bytes_gdn_out += tbytes(&lw->gdp_wo);
					for(t = 0; t < nt; t++)
						chwrwrite(lamq.bwr[t], lamq.bu[t], &lw->wr_awrite, &lw->wr_aretain, nres, d);
				}
				barriersync(tid, nactive, sense, nil, &m->syncnormred);
			} else if(lw->type == LAYER_FULL_ATTN){
				int fidx = ai->ch_fullidx[l];
				int sl = s->ch_capseq;
				float *kbase = s->ch_kcache + (vlong)fidx * sl * dhead;
				float *vbase = s->ch_vcache + (vlong)fidx * sl * dhead;
				float *ibase = s->ch_idxcache + (vlong)fidx * sl * ai->dsa_dhead;
				int idxh = (int)ai->dsa_nheads, idxd = (int)ai->dsa_dhead;
				float *kcarr[LAMQ_MAXB], *vcarr[LAMQ_MAXB], *ikarr[LAMQ_MAXB];

				for(t = 0; t < nt; t++){
					u32int pos = cw.startpos + (u32int)(base + t);
					kcarr[t] = kbase + (vlong)pos * dhead;
					vcarr[t] = vbase + (vlong)pos * dhead;
					ikarr[t] = ibase + (vlong)pos * idxd;
				}
				w0 = wallstart(tid);
				cycles(&tc);
				lamqgemvbatchpar(lamq.baq, &lw->wq, lamq.bxnorm, nt, tid, nactive, sense, &m->syncproj);
				barriersync(tid, nactive, sense, nil, &m->syncproj);
				lamqgemvbatchpar(kcarr, &lw->wk, lamq.bxnorm, nt, tid, nactive, sense, &m->syncproj);
				lamqgemvbatchpar(vcarr, &lw->wv, lamq.bxnorm, nt, tid, nactive, sense, &m->syncproj);
				barriersync(tid, nactive, sense, nil, &m->syncproj);
				for(t = tid; t < nt; t += nactive)
					chlayernorm(lamq.baqin[t], lamq.bxnorm[t], &lw->dsa_qinw, &lw->dsa_qinb, d, ai->dsa_normeps);
				barriersync(tid, nactive, sense, nil, &m->syncproj);
				lamqgemvbatchpar(lamq.baiq, &lw->dsa_wqb, lamq.baqin, nt, tid, nactive, sense, &m->syncproj);
				lamqgemvbatchpar(lamq.baiw, &lw->dsa_wproj, lamq.bxnorm, nt, tid, nactive, sense, &m->syncproj);
				lamqgemvbatchpar(ikarr, &lw->dsa_wk, lamq.bxnorm, nt, tid, nactive, sense, &m->syncproj);
				barriersync(tid, nactive, sense, nil, &m->syncproj);
				if(tid == 0){
					for(t = 0; t < nt; t++)
						chlayernorm(ikarr[t], ikarr[t], &lw->dsa_knormw, &lw->dsa_knormb, idxd, ai->dsa_normeps);
					w1 = nsec();
					pool.wall.qkv += w1 - w0;
					pool.wall.bytes_qkv += tbytes(&lw->wq) + tbytes(&lw->wk) + tbytes(&lw->wv) +
						tbytes(&lw->dsa_wqb) + tbytes(&lw->dsa_wproj) + tbytes(&lw->dsa_wk);
					w0 = w1;
				}
				barriersync(tid, nactive, sense, nil, &m->syncproj);
				cycles(&tc);
				for(t = 0; t < nt; t++){
					int pos = (int)cw.startpos + base + t;
					int len = pos + 1;
					int topm = (int)ai->dsa_topk;
					if(topm > len) topm = len;
					if(len > topm){
						for(j = tid; j < len; j += nactive){
							float *ikj = ibase + (vlong)j * idxd;
							float sc = 0.0f;
							for(h = 0; h < idxh; h++){
								float *iqh = lamq.baiq[t] + h * idxd;
								float dot = 0.0f;
								for(c = 0; c < idxd; c++) dot += iqh[c] * ikj[c];
								if(dot > 0.0f) sc += lamq.baiw[t][h] * dot;
							}
							cw.asc[j] = sc;
						}
						barriersync(tid, nactive, sense, nil, &m->syncattncore);
						if(tid == 0){
							for(i = 0; i < topm; i++){
								float bv = -1e30f;
								int bi = 0;
								for(j = 0; j < len; j++){
									if(cw.asc[j] > bv){ bv = cw.asc[j]; bi = j; }
								}
								cw.asel[i] = bi;
								cw.asc[bi] = -1e30f;
							}
						}
						barriersync(tid, nactive, sense, nil, &m->syncattncore);
					}
					for(h = tid; h < nheads; h += nactive){
						float *qh = lamq.baq[t] + h * dhead;
						float *oh = lamq.battno[t] + h * dhead;
						float maxs = -1e30f, sum = 0.0f;
						int idx;
						for(c = 0; c < dhead; c++) oh[c] = 0.0f;
						for(i = 0; i < topm; i++){
							float *kj, *vj, dot = 0.0f, p, sc;
							idx = (len > topm) ? cw.asel[i] : i;
							kj = kbase + (vlong)idx * dhead;
							vj = vbase + (vlong)idx * dhead;
							for(c = 0; c < dhead; c++) dot += qh[c] * kj[c];
							sc = dot * attscale;
							if(sc > maxs){
								float corr = expf(maxs - sc);
								sum *= corr;
								for(c = 0; c < dhead; c++) oh[c] *= corr;
								maxs = sc;
							}
							p = expf(sc - maxs);
							sum += p;
							for(c = 0; c < dhead; c++) oh[c] += p * vj[c];
						}
						if(sum > 0.0f){
							float inv = 1.0f / sum;
							for(c = 0; c < dhead; c++) oh[c] *= inv;
						}
					}
					barriersync(tid, nactive, sense, nil, &m->syncattncore);
				}
				cycleadd(&m->cyclesattn, tc);
				if(tid == 0){
					w1 = nsec();
					pool.wall.attn += w1 - w0;
					w0 = w1;
				}
				cycles(&tc);
				lamqgemvbatchpar(lamq.bu, &lw->wo, lamq.battno, nt, tid, nactive, sense, &m->syncattncore);
				cycleadd(&m->cycleswo, tc);
				barriersync(tid, nactive, sense, nil, &m->syncattncore);
				if(tid == 0){
					pool.wall.wo += nsec() - w0;
					pool.wall.bytes_wo += tbytes(&lw->wo);
					for(t = 0; t < nt; t++)
						chwrwrite(lamq.bwr[t], lamq.bu[t], &lw->wr_awrite, &lw->wr_aretain, nres, d);
				}
				barriersync(tid, nactive, sense, nil, &m->syncnormred);
			}

			if(lw->is_moe || lw->type == LAYER_DENSE_FFN){
				w0 = wallstart(tid);
				for(t = tid; t < nt; t += nactive){
					chwrread(lamq.bxnorm[t], lamq.bwr[t], &lw->wr_fread, nres, d);
					chrmsnorm(lamq.bxnorm[t], lamq.bxnorm[t], &lw->rmsffnweight, d, ai->rmsnormε);
				}
				barriersync(tid, nactive, sense, nil, &m->syncnorm);
				if(tid == 0){
					pool.wall.norm += nsec() - w0;
					pool.wall.bytes_norm += tbytes(&lw->rmsffnweight);
					w0 = nsec();
				}

				if(lw->is_moe){
					vlong ebytes = 0;
					cycles(&tc);
					lamqgemvbatchpar(lamq.bglog, &lw->gate, lamq.bscnorm, nt, tid, nactive, sense, &m->syncrouter);
					lamqgemvbatchpar(lamq.blatx, &lw->lat_down, lamq.bscnorm, nt, tid, nactive, sense, &m->syncrouter);
					lamqgemvbatchpar(lamq.bsh, &lw->shr_w1, lamq.bxnorm, nt, tid, nactive, sense, &m->syncrouter);
					cycleadd(&m->cyclesrouter, tc);
					barriersync(tid, nactive, sense, nil, &m->syncrouter);
					if(tid == 0){
						int nact = 0, ppos = 0;
						for(t = 0; t < nt; t++){
							float wsum = 0.0f;
							for(i = 0; i < ne; i++)
								cw.msig[i] = chsig(lamq.bglog[t][i]);
							for(i = 0; i < topk; i++){
								float bv = -1e30f;
								int bi = 0;
								for(j = 0; j < ne; j++){
									float key = cw.msig[j] + chload1(&lw->lat_biases, j);
									int used = 0;
									for(k = 0; k < i; k++){
										if(lamq.bsel[t][k] == j){ used = 1; break; }
									}
									if(!used && key > bv){ bv = key; bi = j; }
								}
								lamq.bsel[t][i] = bi;
								lamq.bw[t][i] = cw.msig[bi];
								wsum += lamq.bw[t][i];
							}
							for(i = 0; i < topk; i++)
								lamq.bw[t][i] = (lamq.bw[t][i] / wsum) * ai->moe_routedscale;
							lamqrhtfwd(lamq.blatxr[t], lamq.blatx[t], lamq.rtrsigns768, lat);
							chclampedrelu2(lamq.bsh[t], sdff, ai->sqreluclamp);
						}
						/* Group token-expert pairs by unique expert id so each RTR expert is read ONCE! */
						memset(lamq.behcnt, 0, (ulong)ne * sizeof(int));
						for(t = 0; t < nt; t++)
							for(i = 0; i < topk; i++)
								lamq.behcnt[lamq.bsel[t][i]]++;
						for(i = 0; i < ne; i++){
							if(lamq.behcnt[i] > 0){
								lamq.beact[nact++] = i;
								lamq.behoff[i] = ppos;
								ppos += lamq.behcnt[i];
								lamq.behcnt[i] = 0;
							}
						}
						lamq.nbeact = nact;
						for(t = 0; t < nt; t++){
							for(i = 0; i < topk; i++){
								int eid = lamq.bsel[t][i];
								int dst = lamq.behoff[eid] + lamq.behcnt[eid]++;
								lamq.bepair_t[dst] = t;
								lamq.bepair_s[dst] = i;
								lamq.bepair_w[dst] = lamq.bw[t][i];
							}
						}
						w1 = nsec();
						pool.wall.router += w1 - w0;
						pool.wall.bytes_router += tbytes(&lw->gate) + tbytes(&lw->lat_down) + tbytes(&lw->shr_w1) + tbytes(&lw->lat_biases);
						w0 = w1;
					}
					barriersync(tid, nactive, sense, nil, &m->syncrouter);

					cycles(&tc);
					for(t = tid; t < nt; t += nactive)
						memset(lamq.blatsum[t], 0, (ulong)lat * sizeof(float));
					barriersync(tid, nactive, sense, nil, &m->syncswiglu);

					/* Parallel across active unique experts: each expert read ONCE for all tokens hitting it! */
					for(i = tid; i < lamq.nbeact; i += nactive){
						int eid = lamq.beact[i];
						int off = lamq.behoff[eid];
						int cnt = lamq.behcnt[eid];
						Tensor *w1t = &lw->mxw1[eid];
						Tensor *w2t = &lw->mxw2[eid];
						int rate = w1t->kind - RTR1;
						int nw1 = lamq.rtrnwords[rate];
						int nw2 = (nw1 * 16) / 3;
						float *x1p[LAMQ_MAXB], *h1p[LAMQ_MAXB], *h2p[LAMQ_MAXB], *o2p[LAMQ_MAXB];
						int p;
						for(p = 0; p < cnt; p++){
							int tp = lamq.bepair_t[off + p];
							int sp = lamq.bepair_s[off + p];
							int slot = tp * topk + sp;
							x1p[p] = lamq.blatxr[tp];
							h1p[p] = lamq.beh[slot];
							h2p[p] = lamq.behr[slot];
							o2p[p] = lamq.beh[slot];
						}
						lamq_rtr_batch(h1p, (uchar*)w1t->data, edff, lat, nw1, rate, x1p, cnt, lamq.cbrtr, 0, edff, lamq.wrow_t[tid]);
						for(p = 0; p < cnt; p++){
							chclampedrelu2(h1p[p], edff, ai->sqreluclamp);
							lamqrhtfwd(h2p[p], h1p[p], lamq.rtrsigns4096, edff);
						}
						lamq_rtr_batch(o2p, (uchar*)w2t->data, lat, edff, nw2, rate, h2p, cnt, lamq.cbrtr, 0, lat, lamq.wrow_t[tid]);
					}
					lamqgemvbatchpar(lamq.btmp, &lw->shr_w2, lamq.bsh, nt, tid, nactive, sense, &m->syncswiglu);
					cycleadd(&m->cyclesswiglu, tc);
					barriersync(tid, nactive, sense, nil, &m->syncswiglu);
					if(tid == 0){
						for(i = 0; i < lamq.nbeact; i++){
							int eid = lamq.beact[i];
							ebytes += tbytes(&lw->mxw1[eid]) + tbytes(&lw->mxw2[eid]);
						}
						for(i = 0; i < lamq.nbeact; i++){
							int eid = lamq.beact[i];
							int off = lamq.behoff[eid];
							int cnt = lamq.behcnt[eid];
							int p;
							for(p = 0; p < cnt; p++){
								int tp = lamq.bepair_t[off + p];
								int sp = lamq.bepair_s[off + p];
								float wi = lamq.bepair_w[off + p];
								float *src = lamq.beh[tp * topk + sp];
								float *dst = lamq.blatsum[tp];
								for(j = 0; j < lat; j++)
									dst[j] += wi * src[j];
							}
						}
						for(t = 0; t < nt; t++)
							chrmsnorm(lamq.blatsum[t], lamq.blatsum[t], &lw->lat_norm, lat, ai->rmsnormε);
						w1 = nsec();
						pool.wall.w13 += w1 - w0;
						pool.wall.bytes_w13 += ebytes + tbytes(&lw->shr_w2);
						w0 = w1;
					}
					barriersync(tid, nactive, sense, nil, &m->syncffn);
					cycles(&tc);
					lamqgemvbatchpar(lamq.bu, &lw->lat_up, lamq.blatsum, nt, tid, nactive, sense, &m->syncffn);
					barriersync(tid, nactive, sense, nil, &m->syncffn);
					cycleadd(&m->cyclesw2, tc);
					if(tid == 0){
						for(t = 0; t < nt; t++){
							for(j = 0; j < d; j++)
								lamq.bu[t][j] += lamq.btmp[t][j];
							chwrwrite(lamq.bwr[t], lamq.bu[t], &lw->wr_fwrite, &lw->wr_fretain, nres, d);
						}
						pool.wall.w2 += nsec() - w0;
						pool.wall.bytes_w2 += tbytes(&lw->lat_up);
					}
					barriersync(tid, nactive, sense, nil, &m->syncnormred);
				} else {
					cycles(&tc);
					lamqgemvbatchpar(lamq.bdfh, &lw->w1, lamq.bxnorm, nt, tid, nactive, sense, &m->syncswiglu);
					barriersync(tid, nactive, sense, nil, &m->syncswiglu);
					for(t = tid; t < nt; t += nactive)
						chclampedrelu2(lamq.bdfh[t], (int)ai->dff, ai->sqreluclamp);
					barriersync(tid, nactive, sense, nil, &m->syncswiglu);
					if(tid == 0){
						w1 = nsec();
						pool.wall.w13 += w1 - w0;
						pool.wall.bytes_w13 += tbytes(&lw->w1);
						w0 = w1;
					}
					lamqgemvbatchpar(lamq.bu, &lw->w2, lamq.bdfh, nt, tid, nactive, sense, &m->syncffn);
					cycleadd(&m->cyclesw2, tc);
					barriersync(tid, nactive, sense, nil, &m->syncffn);
					if(tid == 0){
						for(t = 0; t < nt; t++)
							chwrwrite(lamq.bwr[t], lamq.bu[t], &lw->wr_fwrite, &lw->wr_fretain, nres, d);
						pool.wall.w2 += nsec() - w0;
						pool.wall.bytes_w2 += tbytes(&lw->w2);
					}
					barriersync(tid, nactive, sense, nil, &m->syncnormred);
				}
			}
		}

		if(tid == 0)
			memmove(s->ch_wrstreams, lamq.bwr[nt - 1], (ulong)nres * d * sizeof(float));
		barriersync(tid, nactive, sense, nil, &m->syncnormred);
	}

	if(cw.logitsout != nil){
		w0 = wallstart(tid);
		if(tid == 0){
			chwrread(cw.xnorm, s->ch_wrstreams, &ai->wr_readout, nres, d);
			chrmsnorm(cw.xnorm, cw.xnorm, &ai->rmsfinalweight, d, ai->rmsnormε);
		}
		barriersync(tid, nactive, sense, nil, &m->syncnorm);
		if(tid == 0){
			vlong w1l = nsec();
			pool.wall.norm += w1l - w0;
			pool.wall.bytes_norm += tbytes(&ai->rmsfinalweight);
			w0 = w1l;
		}
		cycles(&tc);
		chgemvpar(cw.logitsout, &ai->wcls, cw.xnorm, tid, nactive);
		cycleadd(&m->cyclescls, tc);
		barriersync(tid, nactive, sense, nil, &m->synccls);
		if(tid == 0){
			pool.wall.cls += nsec() - w0;
			pool.wall.bytes_cls += tbytes(&ai->wcls);
		}
	}
}

#ifdef USE_GPU
static int chgpu_rtr_mode;
#endif

void
chonksteppar(int tid, int nactive, int *sense)
{
	AISession *s = cw.s;
	AI *ai = s->ai;
	int d = (int)ai->dmodel, nres = (int)ai->nresiduals;
	int t, k, l;
	float *xnorm = cw.xnorm, *scnorm = cw.scnorm, *u = cw.u;
	ThreadMetric *m = &pool.metrics[tid];
	vlong w0;
	uvlong tc;

	if(ai->ch_quantfmt == 1 && cw.ntokens >= 2 && lamq.useavx2){
		lamqbatchpar(tid, nactive, sense);
		return;
	}

#ifdef USE_GPU
	if(cw.gpupf == 4){
		int i, n = cw.pf_cpe1 - cw.pf_cpe0;
		for(i = tid; i < n; i += nactive){
			int e = cw.pf_cpe0 + i;
			size_t doff = (size_t)i * (size_t)cw.pf_cpstr;
			memcpy(cw.pf_cpdst + doff, cw.pf_cpw1[e], (size_t)cw.pf_cpw1b);
			memcpy(cw.pf_cpdst + doff + (size_t)cw.pf_cpw1b, cw.pf_cpw2[e], (size_t)cw.pf_cpw2b);
		}
		return;
	}
	if(cw.gpupf == 3){
		LayerWeights *lw = cw.gpulw;
		int ne = (int)ai->nexperts, topk = (int)ai->nexperts_used;
		int lat = (int)ai->moe_latentdim, nt = cw.pf_nt;
		int usevnni = kernels.avx512vnni && (lat & 127) == 0 && ((int)ai->moe_dff & 127) == 0;
		int xq1s = ((lat + 31) >> 5) * 32;
		int xs1s = (lat + 31) >> 5;
		int xsum1s = xs1s * 8;
		int t0 = (nt * tid) / nactive;
		int t1 = (nt * (tid + 1)) / nactive;
		int t, i, j, bi;
		float sig[512], key[512];

		assert(ne <= 512);
		for(t = t0; t < t1; t++){
			float *gl = cw.pf_mglog + (vlong)t * ne;
			int *st = cw.pf_sel + (vlong)t * topk;
			float *wt = cw.pf_wt + (vlong)t * topk;
			float wsum = 0.0f;
			for(j = 0; j < ne; j++){
				float sv = chsig(gl[j]);
				sig[j] = sv;
				key[j] = sv + cw.pf_bias[j];
			}
			for(i = 0; i < topk; i++){
				float bv = -1e30f;
				bi = 0;
				for(j = 0; j < ne; j++){
					if(key[j] > bv){
						bv = key[j];
						bi = j;
					}
				}
				key[bi] = -1e30f;
				st[i] = bi;
				wt[i] = sig[bi];
				wsum += sig[bi];
			}
			for(i = 0; i < topk; i++)
				wt[i] = (wt[i] / wsum) * ai->moe_routedscale;
			if(ai->ch_quantfmt == 0 && usevnni){
				chmxfp4quantx(cw.pf_xq1 + (vlong)t * xq1s,
					cw.pf_xsum1 + (vlong)t * xsum1s,
					cw.pf_xs1 + (vlong)t * xs1s,
					cw.pf_mlatx + (vlong)t * lat, lat);
			}
		}
		USED(lw);
		return;
	}
	if(cw.gpupf == 2){
		int tot = cw.pf_nt * (int)ai->moe_latentdim;
		int j0 = (tot * tid) / nactive;
		int j1 = (tot * (tid + 1)) / nactive;
		int i, j;
		for(j = j0; j < j1; j++){
			float sm = 0.0f;
			for(i = 0; i < nactive; i++)
				sm += cw.pf_latsum_t[i][j];
			cw.pf_mlatsum[j] = sm;
		}
		return;
	}
	if(cw.gpupf){
		LayerWeights *lw = cw.gpulw;
		int lat = (int)ai->moe_latentdim, edff = (int)ai->moe_dff;
		int nt = cw.pf_nt, nact = cw.pf_nact;
		int usevnni = kernels.avx512vnni && (lat & 127) == 0 && (edff & 127) == 0;
		float *eh = cw.meh_t[tid];
		float *eo = cw.meout_t[tid];
		float *ls = cw.pf_latsum_t[tid];
		int xq1s = ((lat + 31) >> 5) * 32;
		int xs1s = (lat + 31) >> 5;
		int xsum1s = xs1s * 8;
		int xq2s = ((edff + 31) >> 5) * 32;
		int xs2s = (edff + 31) >> 5;
		int xsum2s = xs2s * 8;
		float *eh4 = nil, *eo4 = nil;
		schar *xq2b = nil;
		int *xsum2b = nil;
		float *xs2b = nil;

		if(ai->ch_quantfmt == 1){
			enum { PF_RB = 16 };
			float *xrotb[PF_RB], *ehb[PF_RB], *hrotb[PF_RB], *eob[PF_RB];
			float *xrotp, *ehp, *hrotp, *eop;
			int q;
			assert(lat <= 768 && edff <= 4096);
			xrotp = malloc((ulong)PF_RB * (ulong)lat * sizeof(float));
			ehp = malloc((ulong)PF_RB * (ulong)edff * sizeof(float));
			hrotp = malloc((ulong)PF_RB * (ulong)edff * sizeof(float));
			eop = malloc((ulong)PF_RB * (ulong)lat * sizeof(float));
			if(xrotp == nil || ehp == nil || hrotp == nil || eop == nil)
				sysfatal("chonksteppar: out of memory (lamq pf)");
			for(q = 0; q < PF_RB; q++){
				xrotb[q] = xrotp + (vlong)q * lat;
				ehb[q] = ehp + (vlong)q * edff;
				hrotb[q] = hrotp + (vlong)q * edff;
				eob[q] = eop + (vlong)q * lat;
			}
			memset(ls, 0, (ulong)nt * (ulong)lat * sizeof(float));
			for(;;){
				int ai0 = (int)ainc(&cw.gpujob1) - 1;
				int eid, off, cnt, p, j;
				Tensor *w1t, *w2t;
				int rate1, rate2, nw1, nw2;
				if(ai0 >= nact)
					break;
				eid = cw.pf_act[ai0];
				off = cw.pf_eoff[eid];
				cnt = cw.pf_ecnt[eid];
				w1t = &lw->mxw1[eid];
				w2t = &lw->mxw2[eid];
				rate1 = w1t->kind - RTR1;
				rate2 = w2t->kind - RTR1;
				nw1 = lamq.rtrnwords[rate1];
				nw2 = (lamq.rtrnwords[rate2] * 16) / 3;
				for(p = 0; p < cnt; ){
					int nb = cnt - p;
					if(nb > PF_RB)
						nb = PF_RB;
					for(q = 0; q < nb; q++){
						int t = cw.pf_etok[off + p + q];
						lamqrhtfwd(xrotb[q], cw.pf_mlatx + (vlong)t * lat, lamq.rtrsigns768, lat);
					}
					lamq_rtr_batch(ehb, (uchar*)w1t->data, edff, lat, nw1, rate1, xrotb, nb, lamq.cbrtr, 0, edff, lamq.wrow_t[tid]);
					for(q = 0; q < nb; q++){
						chclampedrelu2(ehb[q], edff, ai->sqreluclamp);
						lamqrhtfwd(hrotb[q], ehb[q], lamq.rtrsigns4096, edff);
					}
					lamq_rtr_batch(eob, (uchar*)w2t->data, lat, edff, nw2, rate2, hrotb, nb, lamq.cbrtr, 0, lat, lamq.wrow_t[tid]);
					for(q = 0; q < nb; q++){
						int t = cw.pf_etok[off + p + q];
						float wi = cw.pf_ewt[off + p + q];
						float *dst = ls + (vlong)t * lat;
						float *eoq = eob[q];
						for(j = 0; j < lat; j++)
							dst[j] += wi * eoq[j];
					}
					p += nb;
				}
			}
			free(xrotp); free(ehp); free(hrotp); free(eop);
			return;
		}

		if(usevnni){
			eh4 = malloc((ulong)4 * (ulong)edff * sizeof(float));
			eo4 = malloc((ulong)4 * (ulong)lat * sizeof(float));
			xq2b = malloc((ulong)4 * (ulong)xq2s);
			xsum2b = malloc((ulong)4 * (ulong)xsum2s * sizeof(int));
			xs2b = malloc((ulong)4 * (ulong)xs2s * sizeof(float));
			if(eh4 == nil || eo4 == nil || xq2b == nil || xsum2b == nil || xs2b == nil)
				sysfatal("chonksteppar: out of memory");
		}
		memset(ls, 0, (ulong)nt * (ulong)lat * sizeof(float));
		for(;;){
			int ai0 = (int)ainc(&cw.gpujob1) - 1;
			int eid, off, cnt, p, j, q;
			if(ai0 >= nact)
				break;
			eid = cw.pf_act[ai0];
			off = cw.pf_eoff[eid];
			cnt = cw.pf_ecnt[eid];
			p = 0;
			if(usevnni){
				for(; p + 4 <= cnt; p += 4){
					schar *xq1p[4], *xq2p[4];
					int *xsum1p[4], *xsum2p[4];
					float *xs1p[4], *xs2p[4];
					for(q = 0; q < 4; q++){
						int t = cw.pf_etok[off + p + q];
						xq1p[q] = cw.pf_xq1 + (vlong)t * xq1s;
						xsum1p[q] = cw.pf_xsum1 + (vlong)t * xsum1s;
						xs1p[q] = cw.pf_xs1 + (vlong)t * xs1s;
						xq2p[q] = xq2b + (vlong)q * xq2s;
						xsum2p[q] = xsum2b + (vlong)q * xsum2s;
						xs2p[q] = xs2b + (vlong)q * xs2s;
					}
					chmxfp4vnni4rows(eh4, edff, &lw->mxw1[eid], xq1p, xsum1p, xs1p, 0, edff);
					for(q = 0; q < 4; q++){
						float *ehq = eh4 + (vlong)q * edff;
						chclampedrelu2(ehq, edff, ai->sqreluclamp);
						chmxfp4quantx(xq2p[q], xsum2p[q], xs2p[q], ehq, edff);
					}
					chmxfp4vnni4rows(eo4, lat, &lw->mxw2[eid], xq2p, xsum2p, xs2p, 0, lat);
					for(q = 0; q < 4; q++){
						int t = cw.pf_etok[off + p + q];
						float wi = cw.pf_ewt[off + p + q];
						float *dst = ls + (vlong)t * lat;
						float *eoq = eo4 + (vlong)q * lat;
						for(j = 0; j < lat; j++)
							dst[j] += wi * eoq[j];
					}
				}
			}
			for(; p < cnt; p++){
				int t = cw.pf_etok[off + p];
				float wi = cw.pf_ewt[off + p];
				float *dst = ls + (vlong)t * lat;
				if(usevnni){
					chmxfp4vnnirows(eh, &lw->mxw1[eid],
						cw.pf_xq1 + (vlong)t * xq1s,
						cw.pf_xsum1 + (vlong)t * xsum1s,
						cw.pf_xs1 + (vlong)t * xs1s, 0, edff);
					chclampedrelu2(eh, edff, ai->sqreluclamp);
					chmxfp4quantx(cw.mxq2_t[tid], cw.mxsum2_t[tid], cw.mxs2_t[tid], eh, edff);
					chmxfp4vnnirows(eo, &lw->mxw2[eid], cw.mxq2_t[tid], cw.mxsum2_t[tid], cw.mxs2_t[tid], 0, lat);
				} else {
					chmxfp4rows(eh, &lw->mxw1[eid], cw.pf_mlatx + (vlong)t * lat, 0, edff);
					chclampedrelu2(eh, edff, ai->sqreluclamp);
					chmxfp4rows(eo, &lw->mxw2[eid], eh, 0, lat);
				}
				for(j = 0; j < lat; j++)
					dst[j] += wi * eo[j];
			}
		}
		if(usevnni){
			free(eh4); free(eo4);
			free(xq2b); free(xsum2b); free(xs2b);
		}
		return;
	}
	if(cw.gpumoe){
		enum { CHW1BLK = 128, CHW2BLK = 16 };
		LayerWeights *lw = cw.gpulw;
		int nm = cw.gpunmiss, lat = (int)ai->moe_latentdim, edff = (int)ai->moe_dff;
		int tot1 = nm * edff;
		int p0, p1, p;

		if(ai->ch_quantfmt == 1 || chgpu_rtr_mode){
			int mi, j, g0, g1;
			if(tid == 0)
				lamqrhtfwd(lamq.moexrot1, cw.mlatx, lamq.rtrsigns768, lat);
			barriersync(tid, nactive, sense, nil, &m->syncrouter);
			chrowslice(tot1, 1, tid, nactive, &g0, &g1);
			while(g0 < g1){
				int k = g0 / edff;
				int r0w = g0 - k * edff;
				int r1w = (g1 - k * edff < edff) ? (g1 - k * edff) : edff;
				int eid = cw.gpumiss[k];
				Tensor *w1t = &lw->mxw1[eid];
				int rate = w1t->kind - RTR1;
				lamq_rtr_fast(lamq.moeh[k], (uchar*)w1t->data, edff, lat, lamq.rtrnwords[rate], rate,
					lamq.moexrot1, lamq.cbrtr, r0w, r1w);
				g0 = k * edff + r1w;
			}
			barriersync(tid, nactive, sense, nil, &m->syncswiglu);
			for(mi = tid; mi < nm; mi += nactive){
				chclampedrelu2(lamq.moeh[mi], edff, ai->sqreluclamp);
				lamqrhtfwd(lamq.moehrot[mi], lamq.moeh[mi], lamq.rtrsigns4096, edff);
			}
			barriersync(tid, nactive, sense, nil, &m->syncswiglu);
			chrowslice(lat, 1, tid, nactive, &p0, &p1);
			for(j = p0; j < p1; j++)
				cw.mlatsum[j] = 0.0f;
			for(mi = 0; mi < nm; mi++){
				int eid = cw.gpumiss[mi];
				float wi = cw.gpumissw[mi];
				Tensor *w2t = &lw->mxw2[eid];
				int rate = w2t->kind - RTR1;
				int nw2 = (lamq.rtrnwords[rate] * 16) / 3;
				if(p0 < p1){
					lamq_rtr_fast(cw.meout_t[tid], (uchar*)w2t->data, lat, edff, nw2, rate,
						lamq.moehrot[mi], lamq.cbrtr, p0, p1);
					for(j = p0; j < p1; j++)
						cw.mlatsum[j] += wi * cw.meout_t[tid][j];
				}
			}
			return;
		}

		int usevnni = kernels.avx512vnni && (lat & 127) == 0 && (edff & 127) == 0;
		for(;;){
			int j = (int)ainc(&cw.gpujob1) - 1;
			p0 = j * CHW1BLK;
			if(p0 >= tot1)
				break;
			p1 = p0 + CHW1BLK;
			if(p1 > tot1)
				p1 = tot1;
			for(p = p0; p < p1; ){
				int mi = p / edff;
				int r0 = p - mi * edff;
				int r1 = edff;
				int eid = cw.gpumiss[mi];
				if(p1 - p < r1 - r0)
					r1 = r0 + (p1 - p);
				if(usevnni){
					chmxfp4vnnirows(cw.meh_t[mi] + r0, &lw->mxw1[eid], cw.mxq1, cw.mxsum1, cw.mxs1, r0, r1);
					chclampedrelu2(cw.meh_t[mi] + r0, r1 - r0, ai->sqreluclamp);
					chmxfp4quantx_off(cw.mxq2_t[0] + (vlong)mi * cw.mxq2_stride,
						cw.mxsum2_t[0] + (vlong)mi * cw.mxsum2_stride,
						cw.mxs2_t[0] + (vlong)mi * cw.mxs2_stride,
						cw.meh_t[mi], r0, r1 - r0);
				} else {
					chmxfp4rows(cw.meh_t[mi] + r0, &lw->mxw1[eid], cw.mlatx, r0, r1);
					chclampedrelu2(cw.meh_t[mi] + r0, r1 - r0, ai->sqreluclamp);
				}
				p += r1 - r0;
			}
		}
		barriersync(tid, nactive, sense, nil, &m->syncswiglu);

		for(;;){
			int k = (int)ainc(&cw.gpujob2) - 1;
			int j, mi;
			p0 = k * CHW2BLK;
			if(p0 >= lat)
				break;
			p1 = p0 + CHW2BLK;
			if(p1 > lat)
				p1 = lat;
			for(j = p0; j < p1; j++)
				cw.mlatsum[j] = 0.0f;
			for(mi = 0; mi < nm; mi++){
				int eid = cw.gpumiss[mi];
				float wi = cw.gpumissw[mi];
				float *eo = cw.meout_t[tid];
				if(usevnni)
					chmxfp4vnnirows(eo, &lw->mxw2[eid],
						cw.mxq2_t[0] + (vlong)mi * cw.mxq2_stride,
						cw.mxsum2_t[0] + (vlong)mi * cw.mxsum2_stride,
						cw.mxs2_t[0] + (vlong)mi * cw.mxs2_stride,
						p0, p1);
				else
					chmxfp4rows(eo, &lw->mxw2[eid], cw.meh_t[mi], p0, p1);
				for(j = p0; j < p1; j++)
					cw.mlatsum[j] += wi * eo[j - p0];
			}
		}
		return;
	}
#endif

	if(cw.mtpmode){
		LayerWeights *lw = &ai->mtp_layers[0];
		int pos = cw.mtp_pos;
		if(tid == 0){
			Tensor erow = tensorsliceoffset(&ai->tokenembeddingtable, (vlong)cw.mtp_tok * d, d);
			float *en = cw.mtp_cat;
			float *hn = cw.mtp_cat + d;
			tensorcopyf32(en, erow.data, erow.kind, d);
			chrmsnorm(en, en, &ai->mtp_pre_fc_norm_embed, d, ai->rmsnormε);
			chrmsnorm(hn, cw.mtp_hin, &ai->mtp_pre_fc_norm_hidden, d, ai->rmsnormε);
		}
		barriersync(tid, nactive, sense, nil, &m->syncnorm);
		chgemvpar(cw.mtp_hout, &ai->mtp_fc, cw.mtp_cat, tid, nactive);
		barriersync(tid, nactive, sense, nil, &m->syncnormred);
		if(tid == 0){
			chrmsnorm(scnorm, cw.mtp_hout, &lw->lat_prenorm, d, ai->rmsnormε);
			chrmsnorm(xnorm, cw.mtp_hout, &lw->rmsattweight, d, ai->rmsnormε);
		}
		barriersync(tid, nactive, sense, nil, &m->syncnorm);
		chattnpar(s, ai, lw, 0, pos, xnorm, u, tid, nactive, sense);
		if(tid == 0){
			int j;
			for(j = 0; j < d; j++)
				cw.mtp_hout[j] += u[j];
			chrmsnorm(xnorm, cw.mtp_hout, &lw->rmsffnweight, d, ai->rmsnormε);
		}
		barriersync(tid, nactive, sense, nil, &m->syncnorm);
		chmoepar(ai, lw, scnorm, xnorm, u, tid, nactive, sense);
		if(tid == 0){
			int j;
			for(j = 0; j < d; j++)
				cw.mtp_hout[j] += u[j];
			chrmsnorm(xnorm, cw.mtp_hout, &ai->mtp_norm, d, ai->rmsnormε);
		}
		barriersync(tid, nactive, sense, nil, &m->syncnorm);
		return;
	}

	for(t = 0; t < cw.ntokens; t++){
		u32int tok = cw.tokens[t];
		u32int pos = cw.startpos + (u32int)t;

		w0 = wallstart(tid);
		if(tid == 0){
			Tensor erow = tensorsliceoffset(&ai->tokenembeddingtable, (vlong)tok * d, d);
			tensorcopyf32(u, erow.data, erow.kind, d);
			for(k = 0; k < nres; k++)
				memmove(s->ch_wrstreams + (vlong)k * d, u, (ulong)d * sizeof(float));
		}
		barriersync(tid, nactive, sense, nil, &m->syncnormred);
		if(tid == 0){
			pool.wall.embed += nsec() - w0;
			pool.wall.bytes_embed += tensorbytes(ai->tokenembeddingtable.kind, 1, d);
		}

		for(l = 0; l < (int)ai->nlayers; l++){
			LayerWeights *lw = &ai->layers[l];
			w0 = wallstart(tid);
			if(tid == 0){
				if(lw->is_moe){
					chwrread(scnorm, s->ch_wrstreams, &lw->lat_reader, nres, d);
					chrmsnorm(scnorm, scnorm, &lw->lat_prenorm, d, ai->rmsnormε);
				}
				if(lw->type != LAYER_DENSE_FFN){
					chwrread(xnorm, s->ch_wrstreams, &lw->wr_aread, nres, d);
					chrmsnorm(xnorm, xnorm, &lw->rmsattweight, d, ai->rmsnormε);
				}
			}
			barriersync(tid, nactive, sense, nil, &m->syncnorm);
			if(tid == 0){
				pool.wall.norm += nsec() - w0;
				if(lw->is_moe)
					pool.wall.bytes_norm += tbytes(&lw->lat_prenorm);
				if(lw->type != LAYER_DENSE_FFN)
					pool.wall.bytes_norm += tbytes(&lw->rmsattweight);
			}

			if(lw->type != LAYER_DENSE_FFN){
				if(lw->type == LAYER_LINEAR_ATTN)
					chgdppar(s, ai, lw, l, xnorm, u, tid, nactive, sense);
				else
					chattnpar(s, ai, lw, l, (int)pos, xnorm, u, tid, nactive, sense);
				if(tid == 0)
					chwrwrite(s->ch_wrstreams, u, &lw->wr_awrite, &lw->wr_aretain, nres, d);
				barriersync(tid, nactive, sense, nil, &m->syncnormred);
			}
			if(lw->is_moe || lw->type == LAYER_DENSE_FFN){
				w0 = wallstart(tid);
				if(tid == 0){
					chwrread(xnorm, s->ch_wrstreams, &lw->wr_fread, nres, d);
					chrmsnorm(xnorm, xnorm, &lw->rmsffnweight, d, ai->rmsnormε);
				}
				barriersync(tid, nactive, sense, nil, &m->syncnorm);
				if(tid == 0){
					pool.wall.norm += nsec() - w0;
					pool.wall.bytes_norm += tbytes(&lw->rmsffnweight);
				}
				if(lw->is_moe)
					chmoepar(ai, lw, scnorm, xnorm, u, tid, nactive, sense);
				else
					chdensepar(ai, lw, xnorm, u, tid, nactive, sense);
				if(tid == 0)
					chwrwrite(s->ch_wrstreams, u, &lw->wr_fwrite, &lw->wr_fretain, nres, d);
				barriersync(tid, nactive, sense, nil, &m->syncnormred);
			}
		}

		if(t == cw.ntokens - 1 && cw.logitsout != nil){
			w0 = wallstart(tid);
			if(tid == 0){
				chwrread(xnorm, s->ch_wrstreams, &ai->wr_readout, nres, d);
				chrmsnorm(xnorm, xnorm, &ai->rmsfinalweight, d, ai->rmsnormε);
			}
			barriersync(tid, nactive, sense, nil, &m->syncnorm);
			if(tid == 0){
				vlong w1 = nsec();
				pool.wall.norm += w1 - w0;
				pool.wall.bytes_norm += tbytes(&ai->rmsfinalweight);
				w0 = w1;
			}
			cycles(&tc);
			chgemvpar(cw.logitsout, &ai->wcls, xnorm, tid, nactive);
			cycleadd(&m->cyclescls, tc);
			barriersync(tid, nactive, sense, nil, &m->synccls);
			if(tid == 0){
				pool.wall.cls += nsec() - w0;
				pool.wall.bytes_cls += tbytes(&ai->wcls);
			}
		}
	}
}

#ifdef USE_GPU
static int chgpu_inited;
static AI *chgpu_ai;
static AI chgpu_rtr_model;
static AI *chgpu_rtr_ai;
static int chpf_freq[64 * 512];
static int chpf_freq_valid;

typedef struct ChFreqEnt ChFreqEnt;
struct ChFreqEnt { int cnt, layer, eid; };

static int
chfreqcmp(const void *a, const void *b)
{
	return ((const ChFreqEnt*)b)->cnt - ((const ChFreqEnt*)a)->cnt;
}

static void
chonkgpuwarmcache(AI *ai)
{
	int nl = (int)ai->nlayers, ne = (int)ai->nexperts;
	int l, e, n = 0, seeded = 0;
	ChFreqEnt *ents;
	vlong t0;

	if(!chpf_freq_valid || nl > 64 || ne > 512)
		return;
	ents = malloc((ulong)nl * (ulong)ne * sizeof(ChFreqEnt));
	if(ents == nil)
		return;
	for(l = 0; l < nl; l++){
		if(!ai->layers[l].is_moe)
			continue;
		for(e = 0; e < ne; e++){
			int c = chpf_freq[l * ne + e];
			if(c > 0){
				ents[n].cnt = c;
				ents[n].layer = l;
				ents[n].eid = e;
				n++;
			}
		}
	}
	if(n > 0){
		t0 = nsec();
		qsort(ents, (ulong)n, sizeof(ChFreqEnt), chfreqcmp);
		for(e = 0; e < n; e++){
			LayerWeights *lw = chgpu_rtr_mode ? &chgpu_rtr_ai->layers[ents[e].layer] : &ai->layers[ents[e].layer];
			int ok;
			if(ai->ch_quantfmt == 1 || chgpu_rtr_mode)
				ok = gpuchonklamqmoeseed(ents[e].layer, ents[e].eid,
					lw->mxw1[ents[e].eid].data, lw->mxw2[ents[e].eid].data,
					lw->mxw1[ents[e].eid].kind - RTR1);
			else
				ok = gpuchonkmoeseed(ents[e].layer, ents[e].eid,
					lw->mxw1[ents[e].eid].data, lw->mxw2[ents[e].eid].data);
			if(ok)
				seeded++;
		}
		if(seeded > 0){
			gpuchonkmoesync();
			fprint(2, "chonk moe prewarm: seeded %d/%d experts in %.3fs\n",
				seeded, n, (double)(nsec() - t0) * 1e-9);
		}
	}
	free(ents);
	memset(chpf_freq, 0, sizeof(chpf_freq));
	chpf_freq_valid = 0;
}

static int
chtup(Tensor *t)
{
	int kind = 0;

	if(t == nil || t->data == nil || t->rows <= 0 || t->cols <= 0)
		return 0;
	if(t->kind == BF16)
		kind = 0;
	else if(t->kind == F32)
		kind = 1;
	else if(t->kind == Q8_K64)
		kind = 2;
	else if(t->kind == Q4_G64)
		kind = 3;
	else if(t->kind == LM6)
		return gpuchonkupload_lm6(tbytes(t), t->data, t->cols, lamqgetsigns(t->seed, t->cols));
	else
		sysfatal("chonk gpu: unsupported tensor kind %d (%dx%d)", t->kind, t->rows, t->cols);
	return gpuchonkupload(kind, tbytes(t), t->data);
}

static int
chonkgpuinit(AI *ai)
{
	GpuChonkCfg cfg;
	GpuChonkLayerCfg lc;
	int l;

	if(chgpu_inited)
		return (chgpu_ai == ai && gpuchonkready()) ? 0 : -1;
	if(!gpuactive())
		return -1;
	chgpu_inited = 1;
	if(ai->ch_quantfmt == 1){
		lamqinit(ai);
		gpuchonklamqinit(lamq.cblm6, lamq.cbrtr, &lamq.paley12[0][0], lamq.rtrsigns768, lamq.rtrsigns4096);
	} else if(getenv("CHONK_RTR_EXPERTS") != nil){
		char *ep = getenv("CHONK_RTR_EXPERTS");
		int savent = pool.nthreads;
		memset(&chgpu_rtr_model, 0, sizeof(chgpu_rtr_model));
		pool.nthreads = 1;
		if(aiload(&chgpu_rtr_model, ep, nil) < 0){
			pool.nthreads = savent;
			sysfatal("chonk: failed to load CHONK_RTR_EXPERTS %s", ep);
		}
		pool.nthreads = savent;
		if(chgpu_rtr_model.ch_quantfmt != 1 ||
		   chgpu_rtr_model.nlayers != ai->nlayers ||
		   chgpu_rtr_model.nexperts != ai->nexperts ||
		   chgpu_rtr_model.moe_latentdim != ai->moe_latentdim ||
		   chgpu_rtr_model.moe_dff != ai->moe_dff)
			sysfatal("chonk: CHONK_RTR_EXPERTS %s geometry/format mismatch", ep);
		chgpu_rtr_ai = &chgpu_rtr_model;
		chgpu_rtr_mode = 1;
		lamqinit(chgpu_rtr_ai);
		gpuchonklamqinit(lamq.cblm6, lamq.cbrtr, &lamq.paley12[0][0], lamq.rtrsigns768, lamq.rtrsigns4096);
		fprint(2, "chonk: hybrid mode: lossless spine + RTR experts from %s\n", ep);
	}
	memset(&cfg, 0, sizeof(cfg));
	cfg.nlayers = (int)ai->nlayers;
	cfg.ngdp = ai->ch_ngdp;
	cfg.nfull = ai->ch_nfull;
	cfg.dmodel = (int)ai->dmodel;
	cfg.nvocab = (int)ai->nvocab;
	cfg.nres = (int)ai->nresiduals;
	cfg.nheads = (int)ai->nheads;
	cfg.dhead = (int)ai->dhead;
	cfg.gdp_nqk = (int)ai->gdp_nqkheads;
	cfg.gdp_nv = (int)ai->gdp_nvheads;
	cfg.gdp_dk = (int)ai->gdp_dk;
	cfg.gdp_dv = (int)ai->gdp_dv;
	cfg.gdp_convk = (int)ai->gdp_convk;
	cfg.gdp_nh = (int)ai->gdp_nhouseholder;
	cfg.dsa_nheads = (int)ai->dsa_nheads;
	cfg.dsa_dhead = (int)ai->dsa_dhead;
	cfg.dsa_topk = (int)ai->dsa_topk;
	cfg.dff = (int)ai->dff;
	cfg.nexperts = (int)ai->nexperts;
	cfg.moe_lat = (int)ai->moe_latentdim;
	cfg.shared_dff = (int)ai->shared_dff;
	cfg.rmsnormeps = ai->rmsnormε;
	cfg.dsa_normeps = ai->dsa_normeps;
	cfg.sqreluclamp = ai->sqreluclamp;
	cfg.rmsfinal = chtup(&ai->rmsfinalweight);
	cfg.wr_readout = chtup(&ai->wr_readout);
	cfg.wcls = chtup(&ai->wcls);
	if(gpuchonkinit(&cfg) < 0)
		return -1;
	for(l = 0; l < (int)ai->nlayers; l++){
		LayerWeights *lw = &ai->layers[l];
		memset(&lc, 0, sizeof(lc));
		lc.type = (lw->type == LAYER_LINEAR_ATTN) ? 1 : ((lw->type == LAYER_DENSE_FFN) ? 2 : 0);
		lc.is_moe = lw->is_moe;
		lc.gidx = ai->ch_gdpidx[l];
		lc.fidx = ai->ch_fullidx[l];
		if(lw->type != LAYER_DENSE_FFN){
			lc.wr_aread = chtup(&lw->wr_aread);
			lc.wr_awrite = chtup(&lw->wr_awrite);
			lc.wr_aretain = chtup(&lw->wr_aretain);
			lc.rmsatt = chtup(&lw->rmsattweight);
			if(lw->type == LAYER_LINEAR_ATTN){
				lc.gdp_wq = chtup(&lw->gdp_wq);
				lc.gdp_wk = chtup(&lw->gdp_wk);
				lc.gdp_wv = chtup(&lw->gdp_wv);
				lc.gdp_wogate = chtup(&lw->gdp_wogate);
				lc.gdp_wdecay = chtup(&lw->gdp_wdecay);
				lc.gdp_wbeta = chtup(&lw->gdp_wbeta);
				lc.gdp_wo = chtup(&lw->gdp_wo);
				lc.gdp_qconv = chtup(&lw->gdp_qconv);
				lc.gdp_kconv = chtup(&lw->gdp_kconv);
				lc.gdp_vconv = chtup(&lw->gdp_vconv);
				lc.gdp_alog = chtup(&lw->gdp_alog);
				lc.gdp_dtbias = chtup(&lw->gdp_dtbias);
				lc.gdp_onorm = chtup(&lw->gdp_onorm);
			} else {
				lc.wq = chtup(&lw->wq);
				lc.wk = chtup(&lw->wk);
				lc.wv = chtup(&lw->wv);
				lc.wo = chtup(&lw->wo);
				lc.dsa_qinw = chtup(&lw->dsa_qinw);
				lc.dsa_qinb = chtup(&lw->dsa_qinb);
				lc.dsa_wqb = chtup(&lw->dsa_wqb);
				lc.dsa_wproj = chtup(&lw->dsa_wproj);
				lc.dsa_wk = chtup(&lw->dsa_wk);
				lc.dsa_knormw = chtup(&lw->dsa_knormw);
				lc.dsa_knormb = chtup(&lw->dsa_knormb);
			}
		}
		if(lw->is_moe || lw->type == LAYER_DENSE_FFN){
			lc.wr_fread = chtup(&lw->wr_fread);
			lc.wr_fwrite = chtup(&lw->wr_fwrite);
			lc.wr_fretain = chtup(&lw->wr_fretain);
			lc.rmsffn = chtup(&lw->rmsffnweight);
			if(lw->is_moe){
				lc.lat_reader = chtup(&lw->lat_reader);
				lc.lat_prenorm = chtup(&lw->lat_prenorm);
				lc.gate = chtup(&lw->gate);
				lc.lat_biases = chtup(&lw->lat_biases);
				lc.lat_down = chtup(&lw->lat_down);
				lc.lat_norm = chtup(&lw->lat_norm);
				lc.lat_up = chtup(&lw->lat_up);
				lc.shr_w1 = chtup(&lw->shr_w1);
				lc.shr_w2 = chtup(&lw->shr_w2);
			} else {
				lc.w1 = chtup(&lw->w1);
				lc.w2 = chtup(&lw->w2);
			}
		}
		gpuchonklayerreg(l, &lc);
	}
	for(l = 0; l < (int)ai->nlayers; l++){
		LayerWeights *lw = &ai->layers[l];
		if(lw->is_moe){
			if(ai->ch_quantfmt == 1 || chgpu_rtr_mode){
				long long mw1 = tensorbytes(RTR2P5, (int)ai->moe_dff, (int)ai->moe_latentdim);
				long long mw2 = tensorbytes(RTR2P5, (int)ai->moe_latentdim, (int)ai->moe_dff);
				gpuchonkmoecacheinit((int)ai->nlayers, (int)ai->nexperts, (int)ai->moe_latentdim, (int)ai->moe_dff, mw1, mw2);
			} else {
				gpuchonkmoecacheinit((int)ai->nlayers, (int)ai->nexperts, (int)ai->moe_latentdim, (int)ai->moe_dff,
					tbytes(&lw->mxw1[0]), tbytes(&lw->mxw2[0]));
			}
			break;
		}
	}
	chgpu_ai = ai;
	return 0;
}

static void
chmoeroute(AI *ai, LayerWeights *lw)
{
	int ne = (int)ai->nexperts, topk = (int)ai->nexperts_used;
	int i, j, bi;
	float wsum = 0.0f;

	for(i = 0; i < ne; i++)
		cw.msig[i] = chsig(cw.mglog[i]);
	for(i = 0; i < topk; i++){
		float bv = -1e30f;
		bi = 0;
		for(j = 0; j < ne; j++){
			float key = cw.msig[j] + chload1(&lw->lat_biases, j);
			int k, used = 0;
			for(k = 0; k < i; k++){
				if(cw.msel[k] == j){
					used = 1;
					break;
				}
			}
			if(!used && key > bv){
				bv = key;
				bi = j;
			}
		}
		cw.msel[i] = bi;
		cw.mw[i] = cw.msig[bi];
		wsum += cw.mw[i];
	}
	for(i = 0; i < topk; i++)
		cw.mw[i] = (cw.mw[i] / wsum) * ai->moe_routedscale;
}

static void
chonkpfbufinit(AI *ai, int maxb, int nactive)
{
	int d = (int)ai->dmodel, ne = (int)ai->nexperts;
	int lat = (int)ai->moe_latentdim, topk = (int)ai->nexperts_used;
	int maxp = maxb * topk;
	int i, xq1s, xs1s, xsum1s;

	if(cw.pf_cap_tok >= maxb && cw.pf_cap_pairs >= maxp)
		return;
	free(cw.pf_embeds); free(cw.pf_mglog); free(cw.pf_mlatx); free(cw.pf_mlatsum);
	free(cw.pf_act); free(cw.pf_eoff); free(cw.pf_ecnt); free(cw.pf_etok); free(cw.pf_tslot); free(cw.pf_ewt);
	free(cw.pf_sel); free(cw.pf_wt); free(cw.pf_bias);
	free(cw.pf_xq1); free(cw.pf_xsum1); free(cw.pf_xs1);
	for(i = 0; i < MAXTHREADS; i++){
		free(cw.pf_latsum_t[i]);
		cw.pf_latsum_t[i] = nil;
	}
	cw.pf_embeds = calloc((ulong)maxb * d, sizeof(float));
	cw.pf_mglog = calloc((ulong)maxb * ne, sizeof(float));
	cw.pf_mlatx = calloc((ulong)maxb * lat, sizeof(float));
	cw.pf_mlatsum = calloc((ulong)maxb * lat, sizeof(float));
	cw.pf_act = calloc((ulong)ne, sizeof(int));
	cw.pf_eoff = calloc((ulong)ne, sizeof(int));
	cw.pf_ecnt = calloc((ulong)ne, sizeof(int));
	cw.pf_etok = calloc((ulong)maxp, sizeof(int));
	cw.pf_tslot = calloc((ulong)maxp, sizeof(int));
	cw.pf_ewt = calloc((ulong)maxp, sizeof(float));
	cw.pf_sel = calloc((ulong)maxp, sizeof(int));
	cw.pf_wt = calloc((ulong)maxp, sizeof(float));
	cw.pf_bias = calloc((ulong)ne, sizeof(float));
	xs1s = (lat + 31) >> 5;
	xq1s = xs1s * 32;
	xsum1s = xs1s * 8;
	cw.pf_xq1 = calloc((ulong)maxb * xq1s, 1);
	cw.pf_xsum1 = calloc((ulong)maxb * xsum1s, sizeof(int));
	cw.pf_xs1 = calloc((ulong)maxb * xs1s, sizeof(float));
	for(i = 0; i < nactive; i++)
		cw.pf_latsum_t[i] = calloc((ulong)maxb * lat, sizeof(float));
	cw.pf_cap_tok = maxb;
	cw.pf_cap_pairs = maxp;
}

static void
chonkparcopy(unsigned char *dst, int e0, int e1, void **w1, void **w2, long long str, long long w1b)
{
	int nactive = (pool.nthreads > 0) ? pool.nthreads : 1;
	int i, sense = 0;
	u32int targetgen;

	cw.gpupf = 4;
	cw.pf_cpdst = dst;
	cw.pf_cpe0 = e0;
	cw.pf_cpe1 = e1;
	cw.pf_cpw1 = w1;
	cw.pf_cpw2 = w2;
	cw.pf_cpstr = str;
	cw.pf_cpw1b = w1b;
	cw.pf_cpw2b = str - w1b;
	if(nactive <= 1){
		chonksteppar(0, 1, &sense);
		cw.gpupf = 0;
		return;
	}
	pool.taskmode = TASK_CHONK;
	pool.nactive = nactive;
	coherence();
	targetgen = pool.taskgen + 1;
	pool.taskgen = targetgen;
	sense = pool.bar.releasesense;
	chonksteppar(0, nactive, &sense);
	for(i = 1; i < nactive; i++)
		mwait(&pool.donegen[i], targetgen);
	pool.taskmode = TASK_FORWARD;
	cw.gpupf = 0;
}

static int
chonkgpusess(AISession *s)
{
	if(s->gpusessid < 0){
		int id = gpuchonksessionalloc();
		if(id < 0)
			sysfatal("chonk: no GPU session slots available");
		s->gpusessid = id;
	}
	return s->gpusessid;
}

static int
chonkgpuprefill(AISession *s, u32int *tokens, int ntokens, u32int startpos)
{
	enum { CHPFB_MAX = 8192 };
	int chpfb = CHPFB_MAX;
	AI *ai = s->ai;
	int d = (int)ai->dmodel, ne = (int)ai->nexperts;
	int topk = (int)ai->nexperts_used;
	int nactive = (pool.nthreads > 0) ? pool.nthreads : 1;
	int sid = chonkgpusess(s);
	int pos, l, t, i, sense;
	int usegpumoe, slotbuf = 0;
	void *w1ptrs[512], *w2ptrs[512];
	u32int targetgen;
	vlong w0;
	char *pe = getenv("AIGPU_PFB");

	if(pe != nil && atoi(pe) >= 256){
		chpfb = atoi(pe);
		if(chpfb > CHPFB_MAX) chpfb = CHPFB_MAX;
	} else if(ntokens < chpfb){
		chpfb = (ntokens + 63) & ~63;
		if(chpfb < 256) chpfb = 256;
	}
	if(gpuchonkpfinit(chpfb) < 0)
		return -1;
	chonkpfbufinit(ai, chpfb, nactive);
	cw.s = s;
	usegpumoe = (ai->ch_quantfmt == 0 && !chgpu_rtr_mode) && (ntokens >= 2048) && gpuchonkpfmoeready() && ne <= 512;
	if(ai->ch_quantfmt == 0 && !chgpu_rtr_mode && getenv("AIGPU_PFMOE") != nil && getenv("AIGPU_PFMOE")[0] == '1')
		usegpumoe = gpuchonkpfmoeready() && ne <= 512;
	for(pos = 0; pos < ntokens; pos += chpfb){
		int nt = ntokens - pos;
		if(nt > chpfb)
			nt = chpfb;
		slotbuf = 0;
		w0 = nsec();
		for(t = 0; t < nt; t++){
			Tensor erow = tensorsliceoffset(&ai->tokenembeddingtable, (vlong)tokens[pos + t] * d, d);
			tensorcopyf32(cw.pf_embeds + (vlong)t * d, erow.data, erow.kind, d);
		}
		gpuchonkpfstart(sid, cw.pf_embeds, nt, (int)startpos + pos + nt);
		pool.wall.embed += nsec() - w0;
		pool.wall.bytes_embed += (vlong)nt * tensorbytes(ai->tokenembeddingtable.kind, 1, d);

		for(l = 0; l < (int)ai->nlayers; l++){
			LayerWeights *lw = &ai->layers[l];
			if(lw->type != LAYER_DENSE_FFN){
				w0 = nsec();
				gpuchonkpfattn(sid, l, (int)startpos + pos, nt);
				if(lw->type == LAYER_LINEAR_ATTN){
					pool.wall.gpugdn += nsec() - w0;
					pool.wall.bytesgpugdn += tbytes(&lw->gdp_wq) + tbytes(&lw->gdp_wk) + tbytes(&lw->gdp_wv) +
						tbytes(&lw->gdp_wogate) + tbytes(&lw->gdp_wdecay) + tbytes(&lw->gdp_wbeta) +
						tbytes(&lw->gdp_wo) + tbytes(&lw->gdp_qconv) + tbytes(&lw->gdp_kconv) +
						tbytes(&lw->gdp_vconv) + tbytes(&lw->gdp_alog) + tbytes(&lw->gdp_dtbias) +
						tbytes(&lw->gdp_onorm);
				} else {
					pool.wall.gpuattn += nsec() - w0;
					pool.wall.bytesgpuattn += tbytes(&lw->wq) + tbytes(&lw->wk) + tbytes(&lw->wv) +
						tbytes(&lw->wo) + tbytes(&lw->dsa_wqb) + tbytes(&lw->dsa_wproj) +
						tbytes(&lw->dsa_wk) + tbytes(&lw->dsa_qinw) + tbytes(&lw->dsa_qinb) +
						tbytes(&lw->dsa_knormw) + tbytes(&lw->dsa_knormb);
				}
			}
			if(lw->is_moe){
				int nact = 0, run = 0;
				vlong ebytes = 0;
				static int sel[CHPFB_MAX][32];
				static float wt[CHPFB_MAX][32];

				w0 = nsec();
				gpuchonkpfmoepre(sid, l, nt, cw.pf_mglog, cw.pf_mlatx);
				pool.wall.router += nsec() - w0;
				pool.wall.bytes_router += tbytes(&lw->gate) + tbytes(&lw->lat_down);
				pool.wall.bytesgpushared += tbytes(&lw->shr_w1) + tbytes(&lw->shr_w2);

				w0 = nsec();
				for(i = 0; i < ne; i++)
					cw.pf_bias[i] = chload1(&lw->lat_biases, i);
				cw.gpupf = 3;
				cw.gpulw = lw;
				cw.pf_nt = nt;
				cw.s = s;
				pool.taskmode = TASK_CHONK;
				pool.nactive = nactive;
				coherence();
				targetgen = pool.taskgen + 1;
				pool.taskgen = targetgen;
				sense = pool.bar.releasesense;
				chonksteppar(0, nactive, &sense);
				for(i = 1; i < nactive; i++)
					mwait(&pool.donegen[i], targetgen);
				pool.taskmode = TASK_FORWARD;
				cw.gpupf = 0;
				int usecache = (ai->ch_quantfmt == 0 && !chgpu_rtr_mode && !usegpumoe && nt <= 4 && chgpu_inited);
				float *hotsums = nil;
				unsigned int cmasks[4];
				memset(cw.pf_ecnt, 0, (ulong)ne * sizeof(int));
				for(t = 0; t < nt; t++){
					int *st = cw.pf_sel + (vlong)t * topk;
					for(i = 0; i < topk; i++){
						sel[t][i] = st[i];
						wt[t][i] = cw.pf_wt[(vlong)t * topk + i];
					}
				}
				if(usecache){
					int lat = (int)ai->moe_latentdim;
					int allsel[4 * 32];
					float allwt[4 * 32];
					void *allw1[4 * 32], *allw2[4 * 32];
					hotsums = malloc((ulong)nt * (ulong)lat * sizeof(float));
					if(hotsums == nil)
						sysfatal("chonkgpuprefill: oom hotsums");
					memset(hotsums, 0, (ulong)nt * (ulong)lat * sizeof(float));
					for(t = 0; t < nt; t++){
						for(i = 0; i < topk; i++){
							int idx = t * topk + i;
							int eid = sel[t][i];
							allsel[idx] = eid;
							allwt[idx] = wt[t][i];
							allw1[idx] = lw->mxw1[eid].data;
							allw2[idx] = lw->mxw2[eid].data;
						}
					}
					gpuchonkpfmoebatch(l, nt, topk, allsel, allwt, allw1, allw2, cmasks, hotsums);
					for(t = 0; t < nt; t++){
						for(i = 0; i < topk; i++){
							if((cmasks[t] & (1u << i)) == 0)
								sel[t][i] = -1;
							else
								cw.pf_ecnt[sel[t][i]]++;
						}
					}
				} else {
					for(t = 0; t < nt; t++){
						for(i = 0; i < topk; i++)
							cw.pf_ecnt[sel[t][i]]++;
					}
				}
				for(i = 0; i < ne; i++){
					if(cw.pf_ecnt[i] > 0){
						cw.pf_act[nact++] = i;
						ebytes += tbytes(&lw->mxw1[i]) + tbytes(&lw->mxw2[i]);
					}
				}
				/* Sort active experts descending by token count (LPT) to reduce tail skew. */
				for(i = 1; i < nact; i++){
					int key = cw.pf_act[i];
					int kcnt = cw.pf_ecnt[key];
					int k = i - 1;
					while(k >= 0 && cw.pf_ecnt[cw.pf_act[k]] < kcnt){
						cw.pf_act[k + 1] = cw.pf_act[k];
						k--;
					}
					cw.pf_act[k + 1] = key;
				}
				/* Assign eoff in LPT act order so each wave is contiguous in meh/meout CSR. */
				for(i = 0; i < nact; i++){
					int eid = cw.pf_act[i];
					if(!usecache && l < 64 && ne <= 512){
						chpf_freq[l * ne + eid] += cw.pf_ecnt[eid];
						chpf_freq_valid = 1;
					}
					cw.pf_eoff[eid] = run;
					run += cw.pf_ecnt[eid];
					cw.pf_ecnt[eid] = 0;
				}
				for(t = 0; t < nt; t++){
					for(i = 0; i < topk; i++){
						int eid = sel[t][i];
						if(eid < 0)
							continue;
						int dst = cw.pf_eoff[eid] + cw.pf_ecnt[eid]++;
						cw.pf_etok[dst] = t;
						cw.pf_ewt[dst] = wt[t][i];
						cw.pf_tslot[t * topk + i] = dst;
					}
				}
				if(usegpumoe){
					static int h_tai[16384], h_tjb[16384];
					int nwave = (nact >= 64) ? 4 : ((nact >= 16) ? 2 : 1);
					int wstarts[5], wtbase[5], wpbase[5], wpcnt[4];
					int wi, nt_all = 0;
					if(nwave == 4){
						int w0n = 24;
						int rem = nact - w0n;
						wstarts[0] = 0;
						wstarts[1] = w0n;
						wstarts[2] = w0n + rem / 3;
						wstarts[3] = w0n + (2 * rem) / 3;
						wstarts[4] = nact;
					} else if(nwave == 2){
						wstarts[0] = 0;
						wstarts[1] = nact / 2;
						wstarts[2] = nact;
					} else {
						wstarts[0] = 0;
						wstarts[1] = nact;
					}
					for(i = 0; i < nact; i++){
						int eid = cw.pf_act[i];
						w1ptrs[i] = lw->mxw1[eid].data;
						w2ptrs[i] = lw->mxw2[eid].data;
					}
					for(wi = 0; wi < nwave; wi++){
						int a0 = wstarts[wi], a1 = wstarts[wi + 1];
						int pc = 0, jb;
						wtbase[wi] = nt_all;
						wpbase[wi] = (a0 < a1) ? cw.pf_eoff[cw.pf_act[a0]] : 0;
						for(i = a0; i < a1; i++){
							int eid = cw.pf_act[i];
							int cnt = cw.pf_ecnt[eid];
							pc += cnt;
							for(jb = 0; jb < cnt; jb += 32){
								if(nt_all < 16384){
									h_tai[nt_all] = i - a0;
									h_tjb[nt_all] = jb;
									nt_all++;
								}
							}
						}
						wpcnt[wi] = pc;
					}
					wtbase[nwave] = nt_all;
					gpuchonkpfmoebegin(nt, nact, topk, cw.pf_act, cw.pf_eoff, cw.pf_ecnt,
						cw.pf_etok, cw.pf_ewt, cw.pf_tslot, h_tai, h_tjb, nt_all);
					for(wi = 0; wi < nwave; wi++){
						int a0 = wstarts[wi], a1 = wstarts[wi + 1];
						int nw = a1 - a0;
						int ntw = wtbase[wi + 1] - wtbase[wi];
						if(nw <= 0) continue;
						gpuchonkpfmoedma(slotbuf, nw, w1ptrs + a0, w2ptrs + a0, chonkparcopy);
						gpuchonkpfmoewave(slotbuf, a0, wtbase[wi], ntw, wpbase[wi], wpcnt[wi]);
						slotbuf ^= 1;
					}
					pool.wall.moehook += nsec() - w0;
					w0 = nsec();
					gpuchonkpfmoefinish(l, nt, topk);
					pool.wall.w13 += nsec() - w0;
					pool.wall.bytes_w13 += ebytes;
				} else {
					if(ai->ch_quantfmt == 1){
						int rates[512];
						for(i = 0; i < nact; i++){
							int eid = cw.pf_act[i];
							w1ptrs[i] = lw->mxw1[eid].data;
							w2ptrs[i] = lw->mxw2[eid].data;
							rates[i] = lw->mxw1[eid].kind - RTR1;
						}
						pool.wall.moehook += nsec() - w0;
						w0 = nsec();
						gpuchonklamqpfmoe(sid, l, nt, nact, topk, cw.pf_act, cw.pf_eoff, cw.pf_ecnt,
							cw.pf_etok, cw.pf_ewt, cw.pf_tslot, w1ptrs, w2ptrs, rates);
						pool.wall.w13 += nsec() - w0;
						pool.wall.bytes_w13 += ebytes;
						w0 = nsec();
						gpuchonkpfmoepost(sid, l, nt, nil);
						pool.wall.moepromo += nsec() - w0;
						continue;
					}
					if(!usecache && ai->ch_quantfmt == 0 && !chgpu_rtr_mode){
						for(i = 0; i < nact; i++){
							int eid = cw.pf_act[i];
							if(cw.pf_ecnt[eid] >= 2)
								gpuchonkmoeseed(l, eid, lw->mxw1[eid].data, lw->mxw2[eid].data);
						}
					}
					pool.wall.moehook += nsec() - w0;

					w0 = nsec();
					if(nact > 0){
						cw.gpupf = 1;
						cw.gpulw = lw;
						cw.pf_nt = nt;
						cw.pf_nact = nact;
						cw.gpujob1 = 0;
						cw.s = s;
						pool.taskmode = TASK_CHONK;
						pool.nactive = nactive;
						coherence();
						targetgen = pool.taskgen + 1;
						pool.taskgen = targetgen;
						sense = pool.bar.releasesense;
						chonksteppar(0, nactive, &sense);
						for(i = 1; i < nactive; i++)
							mwait(&pool.donegen[i], targetgen);
						cw.gpupf = 2;
						coherence();
						targetgen = pool.taskgen + 1;
						pool.taskgen = targetgen;
						sense = pool.bar.releasesense;
						chonksteppar(0, nactive, &sense);
						for(i = 1; i < nactive; i++)
							mwait(&pool.donegen[i], targetgen);
						pool.taskmode = TASK_FORWARD;
						cw.gpupf = 0;
					} else {
						memset(cw.pf_mlatsum, 0, (ulong)nt * (ulong)ai->moe_latentdim * sizeof(float));
					}
					if(usecache && hotsums != nil){
						int j, tot = nt * (int)ai->moe_latentdim;
						gpuchonkpfmoewait();
						for(j = 0; j < tot; j++)
							cw.pf_mlatsum[j] += hotsums[j];
						free(hotsums);
						hotsums = nil;
					}
					pool.wall.w13 += nsec() - w0;
					pool.wall.bytes_w13 += ebytes;

					w0 = nsec();
					gpuchonkpfmoepost(sid, l, nt, cw.pf_mlatsum);
					pool.wall.w2 += nsec() - w0;
					pool.wall.bytes_w2 += tbytes(&lw->lat_up) + tbytes(&lw->lat_norm);
				}
			} else if(lw->type == LAYER_DENSE_FFN){
				w0 = nsec();
				gpuchonkpfdense(sid, l, nt);
				pool.wall.gpugdn += nsec() - w0;
				pool.wall.bytesgpugdn += tbytes(&lw->w1) + tbytes(&lw->w2);
			}
		}
		if(usegpumoe)
			gpuchonkpfmoesync();
		gpuchonkpfend(sid, nt);
	}
	return 0;
}

static int
chonkgpuforward(AISession *s, u32int *tokens, int ntokens, u32int startpos, float *logitsout)
{
	AI *ai = s->ai;
	int d = (int)ai->dmodel, nactive = (pool.nthreads > 0) ? pool.nthreads : 1;
	int sid = chonkgpusess(s);
	int t, l, i, sense;
	u32int targetgen;
	vlong w0;

	if(ntokens >= 4 && (logitsout == nil || pool.prefillmore))
		return chonkgpuprefill(s, tokens, ntokens, startpos);
	if(ntokens >= 4 && logitsout != nil){
		if(chonkgpuprefill(s, tokens, ntokens - 1, startpos) < 0)
			return -1;
		gpuchonkpffree();
		tokens += ntokens - 1;
		startpos += (u32int)(ntokens - 1);
		ntokens = 1;
	}
	if(chpf_freq_valid && logitsout != nil){
		gpuchonkpffree();
		chonkgpuwarmcache(ai);
	}

	for(t = 0; t < ntokens; t++){
		u32int tok = tokens[t];
		int pos = (int)(startpos + (u32int)t);
		Tensor erow = tensorsliceoffset(&ai->tokenembeddingtable, (vlong)tok * d, d);
		w0 = nsec();
		tensorcopyf32(cw.u, erow.data, erow.kind, d);
		gpuchonkstepstart(sid, cw.u, pos + 1);
		pool.wall.embed += nsec() - w0;
		pool.wall.bytes_embed += tensorbytes(ai->tokenembeddingtable.kind, 1, d);

		for(l = 0; l < (int)ai->nlayers; l++){
			LayerWeights *lw = &ai->layers[l];
			if(lw->type != LAYER_DENSE_FFN){
				w0 = nsec();
				gpuchonkattn(sid, l, pos);
				if(lw->type == LAYER_LINEAR_ATTN){
					pool.wall.gpugdn += nsec() - w0;
					pool.wall.bytesgpugdn += tbytes(&lw->gdp_wq) + tbytes(&lw->gdp_wk) + tbytes(&lw->gdp_wv) +
						tbytes(&lw->gdp_wogate) + tbytes(&lw->gdp_wdecay) + tbytes(&lw->gdp_wbeta) +
						tbytes(&lw->gdp_wo) + tbytes(&lw->gdp_qconv) + tbytes(&lw->gdp_kconv) +
						tbytes(&lw->gdp_vconv) + tbytes(&lw->gdp_alog) + tbytes(&lw->gdp_dtbias) +
						tbytes(&lw->gdp_onorm);
				} else {
					pool.wall.gpuattn += nsec() - w0;
					pool.wall.bytesgpuattn += tbytes(&lw->wq) + tbytes(&lw->wk) + tbytes(&lw->wv) +
						tbytes(&lw->wo) + tbytes(&lw->dsa_wqb) + tbytes(&lw->dsa_wproj) +
						tbytes(&lw->dsa_wk) + tbytes(&lw->dsa_qinw) + tbytes(&lw->dsa_qinb) +
						tbytes(&lw->dsa_knormw) + tbytes(&lw->dsa_knormb);
				}
			}
			if(lw->is_moe){
				vlong ebytes = 0, hbytes = 0;
				int topk = (int)ai->nexperts_used;
				w0 = nsec();
				gpuchonkmoepre(sid, l, cw.mglog, cw.mlatx, cw.mtmp);
				pool.wall.router += nsec() - w0;
				pool.wall.bytes_router += tbytes(&lw->gate) + tbytes(&lw->lat_down);
				pool.wall.bytesgpushared += tbytes(&lw->shr_w1) + tbytes(&lw->shr_w2);

				w0 = nsec();
				chmoeroute(ai, lw);
				pool.wall.moehook += nsec() - w0;
				{
					void *w1p[32], *w2p[32];
					unsigned int cmask;
					LayerWeights *elw = chgpu_rtr_mode ? &chgpu_rtr_ai->layers[l] : lw;
					w0 = nsec();
					for(i = 0; i < topk; i++){
						int eid = cw.msel[i];
						w1p[i] = elw->mxw1[eid].data;
						w2p[i] = elw->mxw2[eid].data;
					}
					if(ai->ch_quantfmt == 1 || chgpu_rtr_mode){
						int rates[32];
						for(i = 0; i < topk; i++)
							rates[i] = elw->mxw1[cw.msel[i]].kind - RTR1;
						cmask = gpuchonklamqmoerun(sid, l, cw.msel, cw.mw, topk, w1p, w2p, rates);
					} else {
						cmask = gpuchonkmoerun(sid, l, cw.msel, cw.mw, topk, w1p, w2p);
					}
					pool.wall.moepromo += nsec() - w0;
					cw.gpunmiss = 0;
					for(i = 0; i < topk; i++){
						if(cmask & (1u << i)){
							cw.gpumiss[cw.gpunmiss] = cw.msel[i];
							cw.gpumissw[cw.gpunmiss] = cw.mw[i];
							cw.gpunmiss++;
						} else {
							hbytes += tbytes(&elw->mxw1[cw.msel[i]]) + tbytes(&elw->mxw2[cw.msel[i]]);
						}
					}
				}
				pool.wall.bytesgpuhotmoe += hbytes;
				w0 = nsec();
				if(cw.gpunmiss > 0){
					LayerWeights *elw = chgpu_rtr_mode ? &chgpu_rtr_ai->layers[l] : lw;
					if(ai->ch_quantfmt == 0 && !chgpu_rtr_mode &&
					   kernels.avx512vnni && ((int)ai->moe_latentdim & 127) == 0 && ((int)ai->moe_dff & 127) == 0)
						chmxfp4quantx(cw.mxq1, cw.mxsum1, cw.mxs1, cw.mlatx, (int)ai->moe_latentdim);
					cw.gpumoe = 1;
					cw.gpulw = elw;
					cw.gpujob1 = 0;
					cw.gpujob2 = 0;
					cw.s = s;
					pool.taskmode = TASK_CHONK;
					pool.nactive = nactive;
					coherence();
					targetgen = pool.taskgen + 1;
					pool.taskgen = targetgen;
					sense = pool.bar.releasesense;
					chonksteppar(0, nactive, &sense);
					for(i = 1; i < nactive; i++)
						mwait(&pool.donegen[i], targetgen);
					pool.taskmode = TASK_FORWARD;
					cw.gpumoe = 0;
				} else {
					memset(cw.mlatsum, 0, (ulong)ai->moe_latentdim * sizeof(float));
				}
				for(i = 0; i < cw.gpunmiss; i++)
					ebytes += tbytes(&lw->mxw1[cw.gpumiss[i]]) + tbytes(&lw->mxw2[cw.gpumiss[i]]);
				pool.wall.w13 += nsec() - w0;
				pool.wall.bytes_w13 += ebytes;

				w0 = nsec();
				gpuchonkmoepost(sid, l, cw.mlatsum);
				pool.wall.w2 += nsec() - w0;
				pool.wall.bytes_w2 += tbytes(&lw->lat_up) + tbytes(&lw->lat_norm);
			} else if(lw->type == LAYER_DENSE_FFN){
				w0 = nsec();
				gpuchonkdense(sid, l);
				pool.wall.gpugdn += nsec() - w0;
				pool.wall.bytesgpugdn += tbytes(&lw->w1) + tbytes(&lw->w2);
			}
		}
		if(t == ntokens - 1 && logitsout != nil){
			w0 = nsec();
			gpuchonkcls(sid, logitsout);
			pool.wall.gpucls += nsec() - w0;
			pool.wall.bytesgpucls += tbytes(&ai->wcls);
			if(ai->mtp_nlayers > 0 && ai->mtp_layers != nil){
				if(s->ch_mtpwr == nil)
					s->ch_mtpwr = malloc((ulong)ai->nresiduals * d * sizeof(float));
				if(s->ch_mtph == nil)
					s->ch_mtph = malloc((ulong)d * sizeof(float));
				if(s->ch_mtpwr != nil && s->ch_mtph != nil){
					gpuchonkreadwr(sid, s->ch_mtpwr);
					chwrread(s->ch_mtph, s->ch_mtpwr, &ai->wr_readout, (int)ai->nresiduals, d);
					chrmsnorm(s->ch_mtph, s->ch_mtph, &ai->rmsfinalweight, d, ai->rmsnormε);
					s->ch_mtph_valid = 1;
				}
			}
		}
	}
	{
		long long hits = 0, tot = 0, bytes = 0;
		int used = 0, cap = 0;
		gpuchonkmoestats(&hits, &tot, &used, &cap, &bytes);
		if(tot > 0 && logitsout != nil && startpos == 0)
			fprint(2, "chonk moe cache: %lld/%lld hits (%.1f%%), %d/%d slots (%.2f GiB)\n",
				hits, tot, 100.0 * (double)hits / (double)tot, used, cap, (double)bytes / (1024.0 * 1024.0 * 1024.0));
	}
	return 0;
}
#endif

int
chonkforward(AISession *s, u32int *tokens, int ntokens, u32int startpos, float *logitsout)
{
	int nactive = (pool.nthreads > 0) ? pool.nthreads : 1;
	int sense, i;
	u32int targetgen;

	if(ntokens <= 0)
		return 0;
	chonkbufinit(s->ai, nactive);
	if(s->ai->ch_quantfmt == 1){
		lamqinit(s->ai);
		if(ntokens >= 2 && lamq.useavx2)
			lamqbatchbufinit(s->ai);
	}
#ifdef USE_GPU
	if(chonkgpuinit(s->ai) == 0 && gpuchonkready())
		return chonkgpuforward(s, tokens, ntokens, startpos, logitsout);
#endif
	chonkstateinit(s, (int)startpos + ntokens);

	cw.s = s;
	cw.tokens = tokens;
	cw.ntokens = ntokens;
	cw.startpos = startpos;
	cw.logitsout = logitsout;

	pool.taskmode = TASK_CHONK;
	pool.nactive = nactive;
	coherence();
	targetgen = pool.taskgen + 1;
	pool.taskgen = targetgen;

	sense = pool.bar.releasesense;
	chonksteppar(0, nactive, &sense);
	for(i = 1; i < nactive; i++)
		mwait(&pool.donegen[i], targetgen);
	pool.taskmode = TASK_FORWARD;
	return 0;
}

static void
chonkmtpstateinit(AISession *s, int needseq)
{
	AI *ai = s->ai;
	int hd = (int)ai->dhead, idxd = (int)ai->dsa_dhead;
	int cap;

	if(s->ch_mtpcapseq >= needseq)
		return;
	cap = s->ch_mtpcapseq ? s->ch_mtpcapseq * 2 : 512;
	while(cap < needseq)
		cap *= 2;
	if(s->ch_mtpkcache != nil){
		float *nk = calloc((ulong)cap * hd, sizeof(float));
		float *nv = calloc((ulong)cap * hd, sizeof(float));
		float *ni = calloc((ulong)cap * idxd, sizeof(float));
		if(nk == nil || nv == nil || ni == nil)
			sysfatal("chonkmtpstateinit: oom");
		memmove(nk, s->ch_mtpkcache, (ulong)s->ch_mtpcapseq * hd * sizeof(float));
		memmove(nv, s->ch_mtpvcache, (ulong)s->ch_mtpcapseq * hd * sizeof(float));
		memmove(ni, s->ch_mtpidxcache, (ulong)s->ch_mtpcapseq * idxd * sizeof(float));
		free(s->ch_mtpkcache); free(s->ch_mtpvcache); free(s->ch_mtpidxcache);
		s->ch_mtpkcache = nk; s->ch_mtpvcache = nv; s->ch_mtpidxcache = ni;
	} else {
		s->ch_mtpkcache = calloc((ulong)cap * hd, sizeof(float));
		s->ch_mtpvcache = calloc((ulong)cap * hd, sizeof(float));
		s->ch_mtpidxcache = calloc((ulong)cap * idxd, sizeof(float));
		if(s->ch_mtpkcache == nil || s->ch_mtpvcache == nil || s->ch_mtpidxcache == nil)
			sysfatal("chonkmtpstateinit: oom");
	}
	s->ch_mtpcapseq = cap;
}

int
chonkmtpstep(AISession *s, u32int tok0, int k, u32int *drafts, int *ndraftout)
{
	AI *ai = s->ai;
	int d = (int)ai->dmodel, nv = (int)ai->nvocab;
	int nactive = (pool.nthreads > 0) ? pool.nthreads : 1;
	AISession ms;
	int j, i, sense;
	u32int curtok = tok0, targetgen;
	float *hcur, *hnext;

	if(ndraftout != nil)
		*ndraftout = 0;
	if(ai->mtp_nlayers == 0 || ai->mtp_layers == nil || !s->ch_mtph_valid || s->ch_mtph == nil || k <= 0)
		return 0;

	chonkbufinit(ai, nactive);
	chonkmtpstateinit(s, (int)s->pos + k + 1);
	if(cw.mtp_cat == nil){
		cw.mtp_cat = malloc((ulong)2 * d * sizeof(float));
		cw.mtp_logits = malloc((ulong)nv * sizeof(float));
		if(cw.mtp_cat == nil || cw.mtp_logits == nil)
			sysfatal("chonkmtpstep: oom");
	}
	hcur = malloc((ulong)d * sizeof(float));
	hnext = malloc((ulong)d * sizeof(float));
	if(hcur == nil || hnext == nil)
		sysfatal("chonkmtpstep: oom");
	memmove(hcur, s->ch_mtph, (ulong)d * sizeof(float));

	ms = *s;
	ms.ch_kcache = s->ch_mtpkcache;
	ms.ch_vcache = s->ch_mtpvcache;
	ms.ch_idxcache = s->ch_mtpidxcache;
	ms.ch_capseq = s->ch_mtpcapseq;

	for(j = 0; j < k; j++){
		int best = 0;
		float bestv;
		cw.s = &ms;
		cw.mtpmode = 1;
		cw.mtp_tok = curtok;
		cw.mtp_pos = (int)s->pos + j;
		cw.mtp_hin = hcur;
		cw.mtp_hout = hnext;

		pool.taskmode = TASK_CHONK;
		pool.nactive = nactive;
		coherence();
		targetgen = pool.taskgen + 1;
		pool.taskgen = targetgen;
		sense = pool.bar.releasesense;
		chonksteppar(0, nactive, &sense);
		for(i = 1; i < nactive; i++)
			mwait(&pool.donegen[i], targetgen);
		pool.taskmode = TASK_FORWARD;
		cw.mtpmode = 0;

#ifdef USE_GPU
		if(gpuchonkready())
			gpuchonkclsv(cw.xnorm, cw.mtp_logits);
		else
#endif
		{
			Tensor ot = tensorvec(cw.mtp_logits, F32, nv);
			Tensor xt = tensorvec(cw.xnorm, F32, d);
			gemv(&ot, &ai->wcls, &xt);
		}
		bestv = cw.mtp_logits[0];
		for(i = 1; i < nv; i++){
			if(cw.mtp_logits[i] > bestv){
				bestv = cw.mtp_logits[i];
				best = i;
			}
		}
		drafts[j] = (u32int)best;
		curtok = (u32int)best;
		memmove(hcur, hnext, (ulong)d * sizeof(float));
	}
	free(hcur);
	free(hnext);
	if(ndraftout != nil)
		*ndraftout = k;
	return 0;
}

int
chonkverifyfwd(AISession *s, u32int *tokens, int nt, u32int startpos, float *logitsall)
{
#ifdef USE_GPU
	AI *ai = s->ai;
	int d = (int)ai->dmodel;
	int sid = chonkgpusess(s);
	if(sid < 0 || !gpuchonkready())
		return -1;
	if(chpf_freq_valid){
		gpuchonkpffree();
		chonkgpuwarmcache(ai);
	}
	if(gpuchonkverifybegin(sid, nt) < 0)
		return -1;
	if(chonkgpuprefill(s, tokens, nt, startpos) < 0)
		return -1;
	gpuchonkverifyend(sid, nt, logitsall);
	if(ai->mtp_nlayers > 0 && ai->mtp_layers != nil){
		if(s->ch_mtpwr == nil)
			s->ch_mtpwr = malloc((ulong)ai->nresiduals * d * sizeof(float));
		if(s->ch_mtph == nil)
			s->ch_mtph = malloc((ulong)d * sizeof(float));
		if(s->ch_mtpwr != nil && s->ch_mtph != nil){
			gpuchonkreadwr(sid, s->ch_mtpwr);
			chwrread(s->ch_mtph, s->ch_mtpwr, &ai->wr_readout, (int)ai->nresiduals, d);
			chrmsnorm(s->ch_mtph, s->ch_mtph, &ai->rmsfinalweight, d, ai->rmsnormε);
			s->ch_mtph_valid = 1;
		}
	}
	return 0;
#else
	USED(s); USED(tokens); USED(nt); USED(startpos); USED(logitsall);
	return -1;
#endif
}

void
chonkverifyrollback(AISession *s, int acc, int nt)
{
#ifdef USE_GPU
	AI *ai = s->ai;
	int d = (int)ai->dmodel;
	if(s->gpusessid < 0 || acc < 0 || acc >= nt - 1)
		return;
	gpuchonkverifyrestore(s->gpusessid, acc);
	if(ai->mtp_nlayers > 0 && ai->mtp_layers != nil && s->ch_mtpwr != nil && s->ch_mtph != nil){
		gpuchonkreadwr(s->gpusessid, s->ch_mtpwr);
		chwrread(s->ch_mtph, s->ch_mtpwr, &ai->wr_readout, (int)ai->nresiduals, d);
		chrmsnorm(s->ch_mtph, s->ch_mtph, &ai->rmsfinalweight, d, ai->rmsnormε);
		s->ch_mtph_valid = 1;
	}
#else
	USED(s); USED(acc); USED(nt);
#endif
}

void
chonksnapdims(AI *ai, int pos, vlong *wrbytes, vlong *stbytes, vlong *cvbytes, vlong *kvbytes, vlong *idxbytes)
{
	int ngdp = ai->ch_ngdp;
	int nfull = ai->ch_nfull;
	int qdim = (int)(ai->gdp_nqkheads * ai->gdp_dk);
	int kdim = qdim * (int)ai->gdp_nhouseholder;
	int vdim = (int)(ai->gdp_nvheads * ai->gdp_dv * ai->gdp_nhouseholder);
	int cdim = qdim + kdim + vdim;

	if(wrbytes != nil)
		*wrbytes = (vlong)ai->nresiduals * ai->dmodel * sizeof(float);
	if(stbytes != nil)
		*stbytes = (vlong)ngdp * ai->gdp_nvheads * ai->gdp_dv * ai->gdp_dk * sizeof(float);
	if(cvbytes != nil)
		*cvbytes = (vlong)ngdp * cdim * (ai->gdp_convk - 1) * sizeof(float);
	if(kvbytes != nil)
		*kvbytes = (vlong)nfull * pos * ai->dhead * sizeof(float);
	if(idxbytes != nil)
		*idxbytes = (vlong)nfull * pos * ai->dsa_dhead * sizeof(float);
}

int
chonksnapsave(AISession *s, int pos, void *wr, void *st, void *cv, void *kbuf, void *vbuf, void *idxbuf)
{
	AI *ai = s->ai;
	vlong wrsz, stsz, cvsz;
	int f;

#ifdef USE_GPU
	if(s->gpusessid >= 0 && gpuchonkready())
		return gpuchonksnapsave(s->gpusessid, pos, wr, st, cv, kbuf, vbuf, idxbuf);
#endif
	if(s->ch_wrstreams == nil || s->ch_gdpstate == nil || s->ch_gdpconv == nil || pos > s->ch_capseq)
		return -1;
	chonksnapdims(ai, pos, &wrsz, &stsz, &cvsz, nil, nil);
	memmove(wr, s->ch_wrstreams, (ulong)wrsz);
	memmove(st, s->ch_gdpstate, (ulong)stsz);
	memmove(cv, s->ch_gdpconv, (ulong)cvsz);
	if(pos > 0){
		vlong krow = (vlong)pos * ai->dhead * sizeof(float);
		vlong kcap = (vlong)s->ch_capseq * ai->dhead * sizeof(float);
		vlong irow = (vlong)pos * ai->dsa_dhead * sizeof(float);
		vlong icap = (vlong)s->ch_capseq * ai->dsa_dhead * sizeof(float);
		for(f = 0; f < ai->ch_nfull; f++){
			memmove((uchar*)kbuf + f * krow, (uchar*)s->ch_kcache + f * kcap, (ulong)krow);
			memmove((uchar*)vbuf + f * krow, (uchar*)s->ch_vcache + f * kcap, (ulong)krow);
			memmove((uchar*)idxbuf + f * irow, (uchar*)s->ch_idxcache + f * icap, (ulong)irow);
		}
	}
	return 0;
}

int
chonksnaprestore(AISession *s, int pos, void *wr, void *st, void *cv, void *kbuf, void *vbuf, void *idxbuf)
{
	AI *ai = s->ai;
	vlong wrsz, stsz, cvsz;
	int f;

#ifdef USE_GPU
	if(chonkgpuinit(ai) == 0 && gpuchonkready()){
		int sid = chonkgpusess(s);
		if(sid < 0)
			return -1;
		return gpuchonksnaprestore(sid, pos, wr, st, cv, kbuf, vbuf, idxbuf);
	}
#endif
	chonkstateinit(s, pos > 0 ? pos : 1);
	chonksnapdims(ai, pos, &wrsz, &stsz, &cvsz, nil, nil);
	memmove(s->ch_wrstreams, wr, (ulong)wrsz);
	memmove(s->ch_gdpstate, st, (ulong)stsz);
	memmove(s->ch_gdpconv, cv, (ulong)cvsz);
	if(pos > 0){
		vlong krow = (vlong)pos * ai->dhead * sizeof(float);
		vlong kcap = (vlong)s->ch_capseq * ai->dhead * sizeof(float);
		vlong irow = (vlong)pos * ai->dsa_dhead * sizeof(float);
		vlong icap = (vlong)s->ch_capseq * ai->dsa_dhead * sizeof(float);
		for(f = 0; f < ai->ch_nfull; f++){
			memmove((uchar*)s->ch_kcache + f * kcap, (uchar*)kbuf + f * krow, (ulong)krow);
			memmove((uchar*)s->ch_vcache + f * kcap, (uchar*)vbuf + f * krow, (ulong)krow);
			memmove((uchar*)s->ch_idxcache + f * icap, (uchar*)idxbuf + f * irow, (ulong)irow);
		}
	}
	return 0;
}
