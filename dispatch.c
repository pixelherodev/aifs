#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

static void
unimpl(void)
{
	sysfatal("unimplemented kernel invoked");
}

void cswiglu(Tensor *out, Tensor *in);
void crope(Tensor *w, float *cosp, float *sinp);
void cgemvbf16(Tensor *out, Tensor *w, Tensor *x);
void cgemvf32(Tensor *out, Tensor *w, Tensor *x);
void crmsnormbf16(Tensor *out, Tensor *in, Tensor *w, float scale);
void crmsnormf32(Tensor *out, Tensor *in, Tensor *w, float scale);
void cvecaddbf16(Tensor *dst, Tensor *src);
void cvecaddf32(Tensor *dst, Tensor *src);
float cvecsumsqbf16(Tensor *src);
float cvecsumsqf32(Tensor *src);
void cgdnconv(float *qkv, float *cs, float *cw, vlong convdim, vlong r0, vlong r1, vlong K);
void cgdnhead(float *S, float *q, float *k, float *v, float *z, float *gnorm, float *y, vlong dk, vlong dv, float decay, float beta, float eps);
void cgdnchunk(float *S, float *q, float *k, float *v, float *y, vlong dk, vlong dv, vlong j0, float decay, float beta);
static void ccopynt(void *dst, void *src, int nbytes) { memmove(dst, src, (ulong)nbytes); }
void cattndotbf16gqa(float *scores, float **qs, u16int *kbase, int nq, int npos, int dhead, float scale);
void cattnaccbf16gqa(float **outs, u16int *vbase, float *probs, int nq, int npos, int dhead);
float cattnsmvec(float *p, int n, float mval);

void gemvbf16_avx2(Tensor *out, Tensor *w, Tensor *x);
void vecaddf32_sse(Tensor *dst, Tensor *src);
void vecaddf32_avx2(Tensor *dst, Tensor *src);
void rmsnormf32_sse(Tensor *out, Tensor *in, Tensor *w, float scale);
void rmsnormf32_avx2(Tensor *out, Tensor *in, Tensor *w, float scale);
float vecsumsqf32_sse(Tensor *src);
float vecsumsqf32_avx2(Tensor *src);
void gdnconv_avx2(float *qkv, float *cs, float *cw, vlong convdim, vlong r0, vlong r1, vlong K);
void gdnhead_avx2(float *S, float *q, float *k, float *v, float *z, float *gnorm, float *y, vlong dk, vlong dv, float decay, float beta, float eps);
void gdnchunk_avx2(float *S, float *q, float *k, float *v, float *y, vlong dk, vlong dv, vlong j0, float decay, float beta);
void copynt_avx2(void *dst, void *src, int nbytes);
void attndotbf16gqa_avx2(float *scores, float **qs, u16int *kbase, int nq, int npos, int dhead, float scale);
void attnaccbf16gqa_avx2(float **outs, u16int *vbase, float *probs, int nq, int npos, int dhead);
float attnsmvec_avx2(float *p, int n, float mval);
void swiglu_avx2(Tensor *out, Tensor *in);

void
gemvq8k64_avx2(Tensor *out, Tensor *w, Tensor *x)
{
	uchar raw[256 * sizeof(V3XAct) + 64], *xq8;
	float *outs[1];
	void *xq8s[1];

	if((w->rows & 15) != 0 || (w->cols & 63) != 0 || ((w->cols + 127) >> 7) > 256){
		cgemvq8k64(out, w, x);
		return;
	}
	xq8 = align64(raw);
	quantizev3act(xq8, (float*)x->data, w->cols);
	outs[0] = (float*)out->data;
	xq8s[0] = xq8;
	v3q8k64_avx2(outs, w->data, xq8s, w->rows, w->cols, 1);
}

void
gemvq4k128_avx2(Tensor *out, Tensor *w, Tensor *x)
{
	uchar raw[256 * sizeof(V3XAct) + 64], *xq8;
	float *outs[1];
	void *xq8s[1];

	if((w->rows & 15) != 0 || (w->cols & 127) != 0 || (w->cols >> 7) > 256){
		cgemvq4k128(out, w, x);
		return;
	}
	xq8 = align64(raw);
	quantizev3act(xq8, (float*)x->data, w->cols);
	outs[0] = (float*)out->data;
	xq8s[0] = xq8;
	v3q4k128_avx2(outs, w->data, w->d, xq8s, w->rows, w->cols, v3gsize(w->cols), v3log5e8, v3q4basei8, v3q4sub4f, 1);
}

void
gemvz7k128_avx2(Tensor *out, Tensor *w, Tensor *x)
{
	uchar raw[256 * sizeof(V3XAct) + 64], *xq8;
	float *outs[1];
	void *xq8s[1];

	if((w->rows & 15) != 0 || (w->cols & 127) != 0 || (w->cols >> 7) > 256){
		cgemvz7k128(out, w, x);
		return;
	}
	xq8 = align64(raw);
	quantizev3act(xq8, (float*)x->data, w->cols);
	outs[0] = (float*)out->data;
	xq8s[0] = xq8;
	v3z7k128_avx2(outs, w->data, w->d, xq8s, w->rows, w->cols, v3gsize(w->cols), v3log5e8, v3z7basei8, v3z7sub8f, 1);
}

void
gemvd25hk64_avx2(Tensor *out, Tensor *w, Tensor *x)
{
	V3ActLut al;
	float *outs[1];
	void *luts[1];

	if((w->rows & 15) != 0 || (w->cols & 63) != 0 || w->cols > 4096){
		cgemvd25hk64(out, w, x);
		return;
	}
	buildactlut2d5h(&al, (float*)x->data, w->cols);
	outs[0] = (float*)out->data;
	luts[0] = &al;
	v3d25h_actlut_avx2(outs, w->data, w->d, luts, w->rows, w->cols, v3gsize(w->cols), v3log5e8, 1);
}

void
gemvq8k64_avx512(Tensor *out, Tensor *w, Tensor *x)
{
	uchar raw[256 * sizeof(V3XAct) + 64], *xq8;
	float *outs[1];
	void *xq8s[1];

	if((w->rows & 15) != 0 || (w->cols & 63) != 0 || ((w->cols + 127) >> 7) > 256){
		cgemvq8k64(out, w, x);
		return;
	}
	xq8 = align64(raw);
	quantizev3act(xq8, (float*)x->data, w->cols);
	outs[0] = (float*)out->data;
	xq8s[0] = xq8;
	v3q8k64_avx512(outs, w->data, xq8s, w->rows, w->cols, 1);
}

void
gemvq4k128_avx512(Tensor *out, Tensor *w, Tensor *x)
{
	uchar raw[256 * sizeof(V3XAct) + 64], *xq8;
	float *outs[1];
	void *xq8s[1];

	if((w->rows & 15) != 0 || (w->cols & 127) != 0 || (w->cols >> 7) > 256){
		cgemvq4k128(out, w, x);
		return;
	}
	xq8 = align64(raw);
	quantizev3act(xq8, (float*)x->data, w->cols);
	outs[0] = (float*)out->data;
	xq8s[0] = xq8;
	v3q4k128_avx512(outs, w->data, w->d, xq8s, w->rows, w->cols, v3gsize(w->cols), v3lutq4u8, 1);
}

void
gemvz7k128_avx512(Tensor *out, Tensor *w, Tensor *x)
{
	uchar raw[256 * sizeof(V3XAct) + 64], *xq8;
	float *outs[1];
	void *xq8s[1];

	if((w->rows & 15) != 0 || (w->cols & 127) != 0 || (w->cols >> 7) > 256){
		cgemvz7k128(out, w, x);
		return;
	}
	xq8 = align64(raw);
	quantizev3act(xq8, (float*)x->data, w->cols);
	outs[0] = (float*)out->data;
	xq8s[0] = xq8;
	v3z7k128_avx512(outs, w->data, w->d, xq8s, w->rows, w->cols, v3gsize(w->cols), v3lutz7u8, 1);
}

void
gemvd25hk64_avx512(Tensor *out, Tensor *w, Tensor *x)
{
	uchar raw[256 * sizeof(V3XAct) + 64], *xq8;
	float *outs[1];
	void *xq8s[1];

	if((w->rows & 15) != 0 || (w->cols & 63) != 0 || ((w->cols + 127) >> 7) > 256){
		cgemvd25hk64(out, w, x);
		return;
	}
	xq8 = align64(raw);
	quantizev3act(xq8, (float*)x->data, w->cols);
	outs[0] = (float*)out->data;
	xq8s[0] = xq8;
	v3d25h_avx512(outs, w->data, w->d, xq8s, w->rows, w->cols, v3gsize(w->cols), v3lut2d5hu16, 1);
}

void
gemv(Tensor *out, Tensor *w, Tensor *x)
{
	int xelems, outelems;

	assert(out != nil && out->data != nil);
	assert(w != nil && w->data != nil);
	assert(x != nil && x->data != nil);

	xelems = x->rows * x->cols;
	outelems = out->rows * out->cols;

	assert(w->cols == xelems);
	assert(w->rows == outelems);
	assert(w->kind >= 0 && w->kind < Nkind);

	kernels.gemv[w->kind](out, w, x);
}

void
swiglu(Tensor *out, Tensor *in)
{
	int inelems, outelems;

	assert(out != nil && out->data != nil);
	assert(in != nil && in->data != nil);

	outelems = out->rows * out->cols;
	inelems = in->rows * in->cols;

	assert(inelems == 2 * outelems);

	kernels.swiglu(out, in);
}

void
rmsnorm(Tensor *out, Tensor *in, Tensor *w, float scale)
{
	int d;

	assert(out != nil && out->data != nil);
	assert(in != nil && in->data != nil);
	assert(w != nil && w->data != nil);

	d = in->rows * in->cols;

	assert(out->rows * out->cols == d);
	assert(w->rows * w->cols == d);
	assert(w->kind >= 0 && w->kind < Nkind);

	kernels.rmsnorm[w->kind](out, in, w, scale);
}

static void
waitpause(volatile u32int *addr, u32int target)
{
	coherence();
	while(*addr != target)
		pause();
	readcoherence();
}

void
gdnconv(float *qkv, float *cs, float *cw, vlong convdim, vlong r0, vlong r1, vlong K)
{
	if(K != 4)
		cgdnconv(qkv, cs, cw, convdim, r0, r1, K);
	else
		kernels.gdnconv(qkv, cs, cw, convdim, r0, r1, K);
}

void
gdnhead(float *S, float *q, float *k, float *v, float *z, float *gnorm, float *y, vlong dk, vlong dv, float decay, float beta, float eps)
{
	if((dv & 31) != 0 || dv > 256)
		cgdnhead(S, q, k, v, z, gnorm, y, dk, dv, decay, beta, eps);
	else
		kernels.gdnhead(S, q, k, v, z, gnorm, y, dk, dv, decay, beta, eps);
}

void
gdnchunk(float *S, float *q, float *k, float *v, float *y, vlong dk, vlong dv, vlong j0, float decay, float beta)
{
	if((dv & 31) != 0 || (j0 & 31) != 0 || j0 + 32 > dv)
		cgdnchunk(S, q, k, v, y, dk, dv, j0, decay, beta);
	else
		kernels.gdnchunk(S, q, k, v, y, dk, dv, j0, decay, beta);
}

void
copynt(void *dst, void *src, int nbytes)
{
	if((((uintptr)dst & 31) != 0) || ((nbytes & 127) != 0))
		memmove(dst, src, (ulong)nbytes);
	else
		kernels.copynt(dst, src, nbytes);
}

void
attndotbf16gqa(float *scores, float **qs, u16int *kbase, int nq, int npos, int dhead, float scale)
{
	if((nq & 3) != 0 || (dhead & 15) != 0)
		cattndotbf16gqa(scores, qs, kbase, nq, npos, dhead, scale);
	else
		kernels.attndotbf16gqa(scores, qs, kbase, nq, npos, dhead, scale);
}

void
attnaccbf16gqa(float **outs, u16int *vbase, float *probs, int nq, int npos, int dhead)
{
	if((nq & 1) != 0 || (dhead & 31) != 0)
		cattnaccbf16gqa(outs, vbase, probs, nq, npos, dhead);
	else
		kernels.attnaccbf16gqa(outs, vbase, probs, nq, npos, dhead);
}

#ifdef ARCH6
// Zen 1 and newer only.
static void
waitmwaitx(volatile u32int *addr, u32int target)
{
	void monitorx(void*);
	void mwaitx(void);
	int spin = 230;
	coherence();
	while(spin > 0 && *addr != target){
		pause();
		coherence();
		spin -= 1;
	}
	while(*addr != target){
		monitorx((void*)addr);
		if(*addr == target)
			break;
		mwaitx();
	}
	readcoherence();
}
#endif

void (*mwait)(volatile u32int *addr, u32int target) = waitpause;

void
dispatchinit(void)
{
	int i;

	v3lutsinit();
	kernels.avx2 = 0;
	for(i = 0; i < Nkind; i++){
		kernels.gemv[i] = (void*)unimpl;
		kernels.rmsnorm[i] = (void*)unimpl;
		kernels.vecadd[i] = (void*)unimpl;
		kernels.vecsumsq[i] = (void*)unimpl;
	}

	kernels.swiglu   = cswiglu;
	kernels.rope     = crope;
	kernels.gdnconv  = cgdnconv;
	kernels.gdnhead  = cgdnhead;
	kernels.gdnchunk = cgdnchunk;
	kernels.copynt   = ccopynt;
	kernels.attndotbf16gqa = cattndotbf16gqa;
	kernels.attnaccbf16gqa = cattnaccbf16gqa;
	kernels.attnsmvec      = cattnsmvec;

#ifdef ARCH6
	kernels.vecadd[F32]  = vecaddf32_sse;
	kernels.rmsnorm[F32]  = rmsnormf32_sse;
	kernels.vecsumsq[F32]  = vecsumsqf32_sse;
#else
	kernels.vecadd[F32]  = cvecaddf32;
	kernels.rmsnorm[F32]  = crmsnormf32;
	kernels.vecsumsq[F32]  = cvecsumsqf32;
#endif
	kernels.gemv[BF16] = cgemvbf16;
	kernels.gemv[F32]  = cgemvf32;
	kernels.gemv[Q8_K64] = cgemvq8k64;
	kernels.gemv[Q4_K128] = cgemvq4k128;
	kernels.gemv[Z7_K128] = cgemvz7k128;
	kernels.gemv[D2_5H_K64] = cgemvd25hk64;

	kernels.rmsnorm[BF16] = crmsnormbf16;

	kernels.vecadd[BF16] = cvecaddbf16;

	kernels.vecsumsq[BF16] = cvecsumsqbf16;

#ifdef ARCH6
	Res r;
	int has_f16c_fma = 0;

	/* Leaf 1: Check AVX (bit 28), FMA3 (bit 12), F16C (bit 29), OSXSAVE (bit 27) */
	cpuid(1, 0, &r);
	if((r.cx & (1<<28)) != 0 && (r.cx & (1<<12)) != 0 &&
	   (r.cx & (1<<29)) != 0 && (r.cx & (1<<27)) != 0){
		has_f16c_fma = 1;
	}

	/* Leaf 7: Check AVX2 (bit 5) */
	cpuid(0, 0, &r);
	if(r.ax >= 7 && has_f16c_fma){
		cpuid(7, 0, &r);
		if((r.bx & (1<<5)) != 0){
			kernels.avx2 = 1;
			kernels.gemv[BF16] = gemvbf16_avx2;
			kernels.gemv[Q8_K64] = gemvq8k64_avx2;
			kernels.gemv[Q4_K128] = gemvq4k128_avx2;
			kernels.gemv[Z7_K128] = gemvz7k128_avx2;
			kernels.gemv[D2_5H_K64] = gemvd25hk64_avx2;
			kernels.swiglu     = swiglu_avx2;
			kernels.rmsnorm[F32] = rmsnormf32_avx2;
			kernels.vecadd[F32]  = vecaddf32_avx2;
			kernels.vecsumsq[F32] = vecsumsqf32_avx2;
			kernels.gdnconv    = gdnconv_avx2;
			kernels.gdnhead    = gdnhead_avx2;
			kernels.gdnchunk   = gdnchunk_avx2;
			kernels.copynt     = copynt_avx2;
			kernels.attndotbf16gqa = attndotbf16gqa_avx2;
			kernels.attnaccbf16gqa = attnaccbf16gqa_avx2;
			kernels.attnsmvec      = attnsmvec_avx2;

			/* Check AVX-512F (EBX 16), BW (EBX 30), VL (EBX 31), VNNI (ECX 11), OS ZMM state (XCR0 & 0xE6) */
			{
				char *fenv = getenv("AI_FORCE_AVX2");
				int forceavx2 = (fenv != nil && fenv[0] != '\0' && fenv[0] != '0');
				if(fenv != nil)
					free(fenv);
				if(!forceavx2 && (r.bx & (1<<16)) != 0 && (r.bx & (1<<30)) != 0 &&
				   (r.bx & (1<<31)) != 0 && (r.cx & (1<<11)) != 0 &&
				   (r.cx & (1<<1)) != 0 && (xgetbv0() & 0xE6) == 0xE6){
					kernels.avx512vnni = 1;
					kernels.gemv[Q8_K64] = gemvq8k64_avx512;
					kernels.gemv[Q4_K128] = gemvq4k128_avx512;
					kernels.gemv[Z7_K128] = gemvz7k128_avx512;
					kernels.gemv[D2_5H_K64] = gemvd25hk64_avx512;
					kernels.gdnchunk = gdnchunk_avx512;
					kernels.attndotbf16gqa = attndotbf16gqa_avx512;
					kernels.attnaccbf16gqa = attnaccbf16gqa_avx512;
					kernels.rmsnorm[F32] = rmsnormf32_avx512;
					kernels.vecadd[F32]  = vecaddf32_avx512;
					kernels.vecsumsq[F32] = vecsumsqf32_avx512;
					cpuid(7, 1, &r);
					if((r.ax & (1<<5)) != 0)
						kernels.avx512bf16 = 1;
				}
			}
		}
	}

	cpuid(0x80000000, 0, &r);
	if(r.ax >= 0x80000001){
		cpuid(0x80000001, 0, &r);
		if((r.cx & (1<<29)) != 0){
			mwait = waitmwaitx;
		}
	}
#endif
}
