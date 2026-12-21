#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static inline float
bf16tofloat(uint16_t h)
{
	uint32_t u = (uint32_t)h << 16;
	float f;
	memcpy(&f, &u, sizeof f);
	return f;
}

static inline float
f16tofloat(uint16_t h)
{
	return _cvtsh_ss(h);
}

static inline float
hsum256(__m256 v)
{
	__m128 lo = _mm256_castps256_ps128(v);
	__m128 hi = _mm256_extractf128_ps(v, 1);
	__m128 s = _mm_add_ps(lo, hi);
	s = _mm_hadd_ps(s, s);
	s = _mm_hadd_ps(s, s);
	return _mm_cvtss_f32(s);
}

void
lamq_q4g64_avx2(float *out, const uint8_t *data, int rows, int cols, const float *x, int r0, int r1)
{
	int ng = cols >> 6;
	int rb = cols >> 1;
	const uint16_t *sc = (const uint16_t*)(data + (size_t)rows * (size_t)rb);
	const uint16_t *bi = sc + (size_t)rows * (size_t)ng;
	const __m256i mask4 = _mm256_set1_epi32(0x0f);
	int r, g;

	for(r = r0; r < r1; r++){
		const uint8_t *rr = data + (size_t)r * (size_t)rb;
		const uint16_t *sr = sc + (size_t)r * (size_t)ng;
		const uint16_t *br = bi + (size_t)r * (size_t)ng;
		float acc = 0.0f;

		for(g = 0; g < ng; g++){
			const uint8_t *rg = rr + ((size_t)g << 5);
			const float *xg = x + ((size_t)g << 6);
			__m256 gs = _mm256_setzero_ps();
			__m256 xs = _mm256_setzero_ps();
			int c;

			for(c = 0; c < 32; c += 8){
				__m128i b8 = _mm_loadl_epi64((const __m128i*)(rg + c));
				__m256i b32 = _mm256_cvtepu8_epi32(b8);
				__m256 wlo = _mm256_cvtepi32_ps(_mm256_and_si256(b32, mask4));
				__m256 whi = _mm256_cvtepi32_ps(_mm256_srli_epi32(b32, 4));
				__m256 x0 = _mm256_loadu_ps(xg + c * 2);
				__m256 x1 = _mm256_loadu_ps(xg + c * 2 + 8);
				/* Deinterleave x0/x1 into even (lo nibble) and odd (hi nibble) lanes. */
				__m256 xe = _mm256_permutevar8x32_ps(
					_mm256_shuffle_ps(x0, x1, 0x88),
					_mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
				__m256 xo = _mm256_permutevar8x32_ps(
					_mm256_shuffle_ps(x0, x1, 0xdd),
					_mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7));
				gs = _mm256_fmadd_ps(wlo, xe, gs);
				gs = _mm256_fmadd_ps(whi, xo, gs);
				xs = _mm256_add_ps(xs, _mm256_add_ps(x0, x1));
			}
			acc += hsum256(gs) * bf16tofloat(sr[g]) + hsum256(xs) * bf16tofloat(br[g]);
		}
		out[r] = acc;
	}
}

void
lamq_lm6_avx2(float *out, const uint8_t *data, int rows, int cols, const float *xrot, const float *cb, const float (*cb2)[2], int r0, int r1)
{
	/* Pre-expanded 12-bit 2-weight LUT avoids Zen 4 microcoded vgatherdps.
	 * Passed in precomputed from lamqinit() (32 KiB, fits in L1D). */
	int rb = (cols * 3) >> 2;
	const uint16_t *sc = (const uint16_t*)(data + (size_t)rows * (size_t)rb);
	int r;

	/* 4-row unroll shares xrot in registers and runs 4 independent DRAM streams. */
	for(r = r0; r + 3 < r1; r += 4){
		const uint8_t *p0 = data + (size_t)r * (size_t)rb;
		const uint8_t *p1 = p0 + (size_t)rb;
		const uint8_t *p2 = p1 + (size_t)rb;
		const uint8_t *p3 = p2 + (size_t)rb;
		float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
		float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
		int c = 0, j = 0;

		for(; c + 4 <= rb; c += 3, j += 4){
			float x0 = xrot[j], x1 = xrot[j + 1], x2 = xrot[j + 2], x3 = xrot[j + 3];
			uint32_t v0, v1, v2, v3;
			const float *p;
			memcpy(&v0, p0 + c, 4); memcpy(&v1, p1 + c, 4);
			memcpy(&v2, p2 + c, 4); memcpy(&v3, p3 + c, 4);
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
			uint32_t v0 = (uint32_t)p0[c] | ((uint32_t)p0[c + 1] << 8) | ((uint32_t)p0[c + 2] << 16);
			uint32_t v1 = (uint32_t)p1[c] | ((uint32_t)p1[c + 1] << 8) | ((uint32_t)p1[c + 2] << 16);
			uint32_t v2 = (uint32_t)p2[c] | ((uint32_t)p2[c + 1] << 8) | ((uint32_t)p2[c + 2] << 16);
			uint32_t v3 = (uint32_t)p3[c] | ((uint32_t)p3[c + 1] << 8) | ((uint32_t)p3[c + 2] << 16);
			a0 += cb[v0 & 63u] * x0 + cb[(v0 >> 6) & 63u] * x1;
			b0 += cb[(v0 >> 12) & 63u] * x2 + cb[(v0 >> 18) & 63u] * x3;
			a1 += cb[v1 & 63u] * x0 + cb[(v1 >> 6) & 63u] * x1;
			b1 += cb[(v1 >> 12) & 63u] * x2 + cb[(v1 >> 18) & 63u] * x3;
			a2 += cb[v2 & 63u] * x0 + cb[(v2 >> 6) & 63u] * x1;
			b2 += cb[(v2 >> 12) & 63u] * x2 + cb[(v2 >> 18) & 63u] * x3;
			a3 += cb[v3 & 63u] * x0 + cb[(v3 >> 6) & 63u] * x1;
			b3 += cb[(v3 >> 12) & 63u] * x2 + cb[(v3 >> 18) & 63u] * x3;
		}
		out[r]     = (a0 + b0) * f16tofloat(sc[r]);
		out[r + 1] = (a1 + b1) * f16tofloat(sc[r + 1]);
		out[r + 2] = (a2 + b2) * f16tofloat(sc[r + 2]);
		out[r + 3] = (a3 + b3) * f16tofloat(sc[r + 3]);
	}
	for(; r < r1; r++){
		const uint8_t *rr = data + (size_t)r * (size_t)rb;
		float a = 0.0f, b = 0.0f;
		int c = 0, j = 0;

		for(; c + 4 <= rb; c += 3, j += 4){
			uint32_t v;
			const float *p;
			memcpy(&v, rr + c, 4);
			p = cb2[v & 4095u]; a += p[0] * xrot[j] + p[1] * xrot[j + 1];
			p = cb2[(v >> 12) & 4095u]; b += p[0] * xrot[j + 2] + p[1] * xrot[j + 3];
		}
		for(; c < rb; c += 3, j += 4){
			uint32_t v = (uint32_t)rr[c] | ((uint32_t)rr[c + 1] << 8) | ((uint32_t)rr[c + 2] << 16);
			a += cb[v & 63u] * xrot[j] + cb[(v >> 6) & 63u] * xrot[j + 1];
			b += cb[(v >> 12) & 63u] * xrot[j + 2] + cb[(v >> 18) & 63u] * xrot[j + 3];
		}
		out[r] = (a + b) * f16tofloat(sc[r]);
	}
}

void
lamq_rtr_avx2(float *out, const uint8_t *data, int rows, int cols, int nw, int rate,
              const float *xrot, const float *cb, int r0, int r1)
{
	/* Linear shift-register decode eliminates bo[] table and Zen 4 vpgatherdd/vgatherdps. */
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
	size_t rb = (size_t)nw * 4;
	const uint16_t *sc = (const uint16_t*)(data + (size_t)rows * rb);
	int r;

	for(r = r0; r + 3 < r1; r += 4){
		const uint8_t *p0 = data + (size_t)r * rb;
		const uint8_t *p1 = p0 + rb;
		const uint8_t *p2 = p1 + rb;
		const uint8_t *p3 = p2 + rb;
		float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
		int bit = total, j = 0;

		/* Head: near top of row buffer where a 64-bit load would cross row end. */
		for(; j < cols && bit > total - 64; j += 4){
			int s;
			for(s = 0; s < 4; s++){
				int wi, sh;
				const uint32_t *w;
				float xv = xrot[j + s];
				bit -= kseq[s];
				wi = bit >> 5;
				sh = bit & 31;
				w = (const uint32_t*)p0; { uint32_t w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a0 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
				w = (const uint32_t*)p1; { uint32_t w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a1 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
				w = (const uint32_t*)p2; { uint32_t w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a2 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
				w = (const uint32_t*)p3; { uint32_t w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a3 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
			}
		}
		/* Fast body: all 4 codes strictly inside a single unaligned 64-bit load per row. */
		for(; j + 3 < cols && bit >= ksum + 64; j += 4){
			int lo = bit - ksum;
			int boff = lo >> 3, bsh = lo & 7;
			uint64_t v0, v1, v2, v3;
			float x0 = xrot[j], x1 = xrot[j + 1], x2 = xrot[j + 2], x3 = xrot[j + 3];
			memcpy(&v0, p0 + boff, 8); memcpy(&v1, p1 + boff, 8);
			memcpy(&v2, p2 + boff, 8); memcpy(&v3, p3 + boff, 8);
			v0 >>= bsh; v1 >>= bsh; v2 >>= bsh; v3 >>= bsh;
			a0 += cb[(v0 >> s0) & 0xfffu] * x0 + cb[(v0 >> s1) & 0xfffu] * x1 + cb[(v0 >> s2) & 0xfffu] * x2 + cb[v0 & 0xfffu] * x3;
			a1 += cb[(v1 >> s0) & 0xfffu] * x0 + cb[(v1 >> s1) & 0xfffu] * x1 + cb[(v1 >> s2) & 0xfffu] * x2 + cb[v1 & 0xfffu] * x3;
			a2 += cb[(v2 >> s0) & 0xfffu] * x0 + cb[(v2 >> s1) & 0xfffu] * x1 + cb[(v2 >> s2) & 0xfffu] * x2 + cb[v2 & 0xfffu] * x3;
			a3 += cb[(v3 >> s0) & 0xfffu] * x0 + cb[(v3 >> s1) & 0xfffu] * x1 + cb[(v3 >> s2) & 0xfffu] * x2 + cb[v3 & 0xfffu] * x3;
			bit = lo;
		}
		/* Tail: near bit 0. */
		for(; j < cols; j += 4){
			int s;
			for(s = 0; s < 4; s++){
				int wi, sh;
				const uint32_t *w;
				float xv = xrot[j + s];
				bit -= kseq[s];
				wi = bit >> 5;
				sh = bit & 31;
				w = (const uint32_t*)p0; { uint32_t w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a0 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
				w = (const uint32_t*)p1; { uint32_t w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a1 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
				w = (const uint32_t*)p2; { uint32_t w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a2 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
				w = (const uint32_t*)p3; { uint32_t w0 = w[wi], w1 = (wi + 1 < nw) ? w[wi + 1] : 0u; a3 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xv; }
			}
		}
		out[r]     = a0 * f16tofloat(sc[r]);
		out[r + 1] = a1 * f16tofloat(sc[r + 1]);
		out[r + 2] = a2 * f16tofloat(sc[r + 2]);
		out[r + 3] = a3 * f16tofloat(sc[r + 3]);
	}
	for(; r < r1; r++){
		const uint8_t *p = data + (size_t)r * rb;
		float a0 = 0.0f;
		int bit = total, j = 0;

		for(; j < cols; j += 4){
			int s;
			for(s = 0; s < 4; s++){
				int wi, sh;
				const uint32_t *w = (const uint32_t*)p;
				uint32_t w0, w1;
				bit -= kseq[s];
				wi = bit >> 5;
				sh = bit & 31;
				w0 = w[wi];
				w1 = (wi + 1 < nw) ? w[wi + 1] : 0u;
				a0 += cb[(sh == 0) ? (w0 & 0xfffu) : (((w0 >> sh) | (w1 << (32 - sh))) & 0xfffu)] * xrot[j + s];
			}
		}
		out[r] = a0 * f16tofloat(sc[r]);
	}
}

void
lamq_rhtfwd_avx2(float *out, const float *x, const float *signs, int n, const float paley12[12][12])
{
	int i, j, k, h;
	float inv = 1.0f / sqrtf((float)n);
	__m256 vinv = _mm256_set1_ps(inv);

	if(n == 4096){
		for(i = 0; i < 4096; i += 8)
			_mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(signs + i)));
		for(h = 1; h < 8; h <<= 1){
			for(i = 0; i < 4096; i += (h << 1)){
				for(k = i; k < i + h; k++){
					float u = out[k], v = out[k + h];
					out[k] = u + v;
					out[k + h] = u - v;
				}
			}
		}
		for(h = 8; h < 4096; h <<= 1){
			for(i = 0; i < 4096; i += (h << 1)){
				for(k = i; k < i + h; k += 8){
					__m256 u = _mm256_loadu_ps(out + k);
					__m256 v = _mm256_loadu_ps(out + k + h);
					_mm256_storeu_ps(out + k, _mm256_add_ps(u, v));
					_mm256_storeu_ps(out + k + h, _mm256_sub_ps(u, v));
				}
			}
		}
		for(i = 0; i < 4096; i += 8)
			_mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(out + i), vinv));
		return;
	}
	{
		int r = n / 12;
		for(i = 0; i < r; i++){
			float srow[12];
			for(k = 0; k < 12; k++)
				srow[k] = x[i * 12 + k] * signs[i * 12 + k];
			for(j = 0; j < 12; j++){
				float acc = 0.0f;
				for(k = 0; k < 12; k++)
					acc += srow[k] * paley12[j][k];
				out[i * 12 + j] = acc;
			}
		}
		for(h = 1; h < r; h <<= 1){
			for(i = 0; i < r; i += (h << 1)){
				for(k = i; k < i + h; k++){
					float *u = out + k * 12;
					float *v = out + (k + h) * 12;
					__m256 u0 = _mm256_loadu_ps(u);
					__m256 v0 = _mm256_loadu_ps(v);
					__m128 u1 = _mm_loadu_ps(u + 8);
					__m128 v1 = _mm_loadu_ps(v + 8);
					_mm256_storeu_ps(u, _mm256_add_ps(u0, v0));
					_mm256_storeu_ps(v, _mm256_sub_ps(u0, v0));
					_mm_storeu_ps(u + 8, _mm_add_ps(u1, v1));
					_mm_storeu_ps(v + 8, _mm_sub_ps(u1, v1));
				}
			}
		}
		for(i = 0; i < n; i += 8)
			_mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(out + i), vinv));
	}
}
