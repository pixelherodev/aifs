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
void cattndotkv4gqa(float *scores, float **qs, uchar *kbase, int nq, int npos, int dhead, float scale);
void cattnacckv4gqa(float **outs, uchar *vbase, float *probs, int nq, int npos, int dhead);
float cattnsmvec(float *p, int n, float mval);

void gemvbf16_avx2(Tensor *out, Tensor *w, Tensor *x);
void vecaddf32_avx2(Tensor *dst, Tensor *src);
void vecaddscaled_avx2(float *dst, float *src, int n, float scale);
void rmsnormf32_avx2(Tensor *out, Tensor *in, Tensor *w, float scale);
float vecsumsqf32_avx2(Tensor *src);
void gdnconv_avx2(float *qkv, float *cs, float *cw, vlong convdim, vlong r0, vlong r1, vlong K);
void gdnhead_avx2(float *S, float *q, float *k, float *v, float *z, float *gnorm, float *y, vlong dk, vlong dv, float decay, float beta, float eps);
void gdnchunk_avx2(float *S, float *q, float *k, float *v, float *y, vlong dk, vlong dv, vlong j0, float decay, float beta);
void copynt_avx2(void *dst, void *src, int nbytes);
void attndotkv4gqa_avx2(float *scores, float **qs, uchar *kbase, int nq, int npos, int dhead, float scale);
void attnacckv4gqa_avx2(float **outs, uchar *vbase, float *probs, int nq, int npos, int dhead);
float attnsmvec_avx2(float *p, int n, float mval);
void swiglu_avx2(Tensor *out, Tensor *in);

static int
v3q8prep(Tensor *w, Tensor *x, int colmask, uchar *raw, void **xq8s)
{
	uchar *xq8;

	if((w->rows & 15) != 0 || (w->cols & colmask) != 0 || ((w->cols + 127) >> 7) > 256)
		return 0;
	xq8 = align64(raw);
	quantizev3act(xq8, (float*)x->data, w->cols);
	xq8s[0] = xq8;
	return 1;
}

static void
v3dispatch(Tensor *w, float **outs, void **acts, int gsize, int nt)
{
	if(kernels.avx512vnni){
		if(w->kind == Q8_K64)
			v3q8k64_avx512(outs, w->data, acts, w->rows, w->cols, nt);
		else if(w->kind == Q4_K128)
			v3q4k128_avx512(outs, w->data, w->d, acts, w->rows, w->cols, gsize, v3lutq4u8, nt);
		else if(w->kind == Z7_K128)
			v3z7k128_avx512(outs, w->data, w->d, acts, w->rows, w->cols, gsize, v3lutz7u8, nt);
		else if(w->kind == D2_5H_K64)
			v3d25h_avx512(outs, w->data, w->d, acts, w->rows, w->cols, gsize, v3lut2d5hu16, nt);
		else
			sysfatal("v3dispatch: unexpected kind %d on AVX-512", w->kind);
		return;
	}
	if(w->kind == Q8_K64)
		v3q8k64_avx2(outs, w->data, acts, w->rows, w->cols, nt);
	else if(w->kind == Q4_K128)
		v3q4k128_avx2(outs, w->data, w->d, acts, w->rows, w->cols, gsize, v3log5e8, v3q4basei8, v3q4sub4f, nt);
	else if(w->kind == Z7_K128)
		v3z7k128_avx2(outs, w->data, w->d, acts, w->rows, w->cols, gsize, v3log5e8, v3z7basei8, v3z7sub8f, nt);
	else if(w->kind == D2_5H_K64)
		v3d25h_actlut_avx2(outs, w->data, w->d, acts, w->rows, w->cols, gsize, v3log5e8, nt);
	else
		sysfatal("v3dispatch: unexpected kind %d on AVX2", w->kind);
}

static struct {
	int kind;
	int colmask;
	void (*cfn)(Tensor*, Tensor*, Tensor*);
} v3q8tab[] = {
	{ Q8_K64,    63,  cgemvq8k64 },
	{ Q4_K128,   127, cgemvq4k128 },
	{ Z7_K128,   127, cgemvz7k128 },
	{ D2_5H_K64, 63,  cgemvd25hk64 },
};

static void
gemvv3q8(Tensor *out, Tensor *w, Tensor *x)
{
	uchar raw[256 * sizeof(V3XAct) + 64];
	float *outs[1] = { (float*)out->data };
	void *xq8s[1];
	int i;

	for(i = 0; i < nelem(v3q8tab); i++){
		if(v3q8tab[i].kind != w->kind)
			continue;
		if(!v3q8prep(w, x, v3q8tab[i].colmask, raw, xq8s)){
			v3q8tab[i].cfn(out, w, x);
			return;
		}
		v3dispatch(w, outs, xq8s, v3gsize(w->cols), 1);
		return;
	}
	sysfatal("gemvv3q8: unexpected kind %d", w->kind);
}

static void
gemvd25hk64_avx2(Tensor *out, Tensor *w, Tensor *x)
{
	V3ActLut al;
	float *outs[1] = { (float*)out->data };
	void *luts[1] = { &al };

	if((w->rows & 15) != 0 || (w->cols & 63) != 0 || w->cols > 4096){
		cgemvd25hk64(out, w, x);
		return;
	}
	buildactlut2d5h(&al, (float*)x->data, w->cols);
	v3d25h_actlut_avx2(outs, w->data, w->d, luts, w->rows, w->cols, v3gsize(w->cols), v3log5e8, 1);
}

static void
cvecaddscaled(float *dst, float *src, int n, float scale)
{
	int i;

	for(i = 0; i < n; i++)
		dst[i] += scale * src[i];
}

void
vecaddscaled(float *dst, float *src, int n, float scale)
{
	if((n & 15) == 0)
		kernels.vecaddscaled(dst, src, n, scale);
	else
		cvecaddscaled(dst, src, n, scale);
}

static int
v3actkind(int wkind)
{
	if(!kernels.avx2)
		return ACT_NONE;
	if(wkind == D2_5H_K64 && !kernels.avx512vnni)
		return ACT_V3LUT;
	if(wkind == Q8_K64 || wkind == Q4_K128 || wkind == Z7_K128 || wkind == D2_5H_K64)
		return ACT_V3Q8;
	return ACT_NONE;
}

int
actprepkind(int wkind, vlong cols, int *strideout)
{
	int kind, colalign;

	*strideout = 0;
	kind = v3actkind(wkind);
	if(kind == ACT_V3LUT){
		if((cols & 63) != 0 || cols > 4096)
			return ACT_NONE;
		*strideout = (cols <= 2048) ? (int)((272 + (cols >> 1) * 16 + 63) & ~63LL) : (int)sizeof(V3ActLut);
		return ACT_V3LUT;
	}
	if(kind == ACT_V3Q8){
		colalign = (wkind == Q4_K128 || wkind == Z7_K128) ? 128 : 64;
		if((cols & (colalign - 1)) != 0 || ((cols + 127) >> 7) > 256)
			return ACT_NONE;
		*strideout = (int)(((cols + 127) >> 7) * (vlong)sizeof(V3XAct));
		return ACT_V3Q8;
	}
	return ACT_NONE;
}

void
actprep(int actkind, void *dst, float *src, int cols)
{
	if(actkind == ACT_V3Q8)
		quantizev3act(dst, src, cols);
	else if(actkind == ACT_V3LUT)
		buildactlut2d5h(dst, src, cols);
}

static void
gemmbatchv3(float **outs, Tensor *w, void **acts, int ntok)
{
	int off, c, k, gsize, step, nt;
	float *fouts[8];
	void *facts[8];

	gsize = v3gsize(w->cols);
	step = (kernels.avx512vnni && ntok >= 5) ? 8 : 4;
	for(off = 0; off < ntok; off += step){
		c = ntok - off;
		if(c > step)
			c = step;
		if(c == 1){
			v3dispatch(w, outs + off, acts + off, gsize, 1);
			continue;
		}
		nt = (c <= 4) ? 4 : 8;
		for(k = 0; k < nt; k++){
			fouts[k] = (k < c) ? outs[off + k] : outs[off];
			facts[k] = (k < c) ? acts[off + k] : acts[off];
		}
		v3dispatch(w, fouts, facts, gsize, nt);
	}
}

void
gemmbatch(float **outs, Tensor *w, float **xs, void **acts, int actkind, int ntok)
{
	int t, off, c, k, nblocks, step;
	float *fouts[4], *fxs[4];
	Tensor o, x;

	if(acts != nil && actkind != ACT_NONE && v3actkind(w->kind) == actkind){
		gemmbatchv3(outs, w, acts, ntok);
		return;
	}
	if(ntok > 1 && w->kind == BF16 && (w->cols & 31) == 0 && kernels.avx2){
		nblocks = w->cols >> 5;
		step = (kernels.avx512bf16 && ntok >= 5) ? 8 : 4;
		for(off = 0; off < ntok; off += step){
			c = ntok - off;
			if(c > step)
				c = step;
			if(c == 1 && step == 8){
				o = tensorvec(outs[off], F32, w->rows);
				x = tensorvec(xs[off], F32, w->cols);
				gemv(&o, w, &x);
				continue;
			}
			if(c <= 4){
				for(k = 0; k < 4; k++){
					fouts[k] = (k < c) ? outs[off + k] : outs[off];
					fxs[k] = (k < c) ? xs[off + k] : xs[off];
				}
				gemvbf16_4_avx2(fouts, w->data, w->rows, nblocks, fxs);
				continue;
			}
			gemvbf16_8_avx512(outs + off, w->data, w->rows, nblocks, xs + off, c);
		}
		return;
	}
	for(t = 0; t < ntok; t++){
		o = tensorvec(outs[t], F32, w->rows);
		x = tensorvec(xs[t], F32, w->cols);
		gemv(&o, w, &x);
	}
}

void
gemvact(Tensor *w, float *out, void *act, int actkind)
{
	float *outs[1] = { out };
	void *acts[1] = { act };

	gemmbatch(outs, w, nil, acts, actkind, 1);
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

#ifdef ARCH6
// Zen 1+ MONITORX/MWAITX wait. Spin 128 pauses (~4us at 3.5 GHz) catches
// short barrier waits; falls back to MONITORX/MWAITX for long waits.
static void
waitmwaitx(volatile u32int *addr, u32int target)
{
	void monitorx(void*);
	void mwaitx(void);
	int spin = 128;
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
GpuOps gpu;

static void
dispatchinitbase(void)
{
	int i;

	for(i = 0; i < Nkind; i++){
		kernels.gemv[i] = (void*)unimpl;
		kernels.rmsnorm[i] = (void*)unimpl;
		kernels.vecadd[i] = (void*)unimpl;
		kernels.vecsumsq[i] = (void*)unimpl;
	}
	kernels.swiglu = cswiglu;
	kernels.vecaddscaled = cvecaddscaled;
	kernels.rope = crope;
	kernels.gdnconv = cgdnconv;
	kernels.gdnhead = cgdnhead;
	kernels.gdnchunk = cgdnchunk;
	kernels.copynt = ccopynt;
	kernels.attndotkv4gqa = cattndotkv4gqa;
	kernels.attnacckv4gqa = cattnacckv4gqa;
	kernels.attnsmvec = cattnsmvec;
	kernels.vecadd[F32] = cvecaddf32;
	kernels.rmsnorm[F32] = crmsnormf32;
	kernels.vecsumsq[F32] = cvecsumsqf32;
	kernels.gemv[BF16] = cgemvbf16;
	kernels.gemv[F32] = cgemvf32;
	kernels.gemv[Q8_K64] = cgemvq8k64;
	kernels.gemv[Q4_K128] = cgemvq4k128;
	kernels.gemv[Z7_K128] = cgemvz7k128;
	kernels.gemv[D2_5H_K64] = cgemvd25hk64;
	kernels.gemv[MXFP4] = cgemvmxfp4;
	kernels.rmsnorm[BF16] = crmsnormbf16;
	kernels.vecadd[BF16] = cvecaddbf16;
	kernels.vecsumsq[BF16] = cvecsumsqbf16;
}

#ifdef ARCH6
extern void mxfp4gemv_avx2(float *out, uchar *codes, uchar *scales, float *x, int rows, int cols);
extern void mxfp4gemv_avx512(float *out, uchar *codes, uchar *scales, float *x, int rows, int cols);

static void
gemvmxfp4_avx2(Tensor *out, Tensor *w, Tensor *x)
{
	uchar *codes, *scales;

	assert(out->kind == F32 && x->kind == F32 && w->kind == MXFP4);
	assert(out->rows == 1 && out->cols == w->rows && x->rows == 1 && x->cols == w->cols);
	if((w->cols & 31) != 0){
		cgemvmxfp4(out, w, x);
		return;
	}
	codes = (uchar*)w->data;
	scales = codes + (vlong)w->rows * (w->cols >> 1);
	mxfp4gemv_avx2((float*)out->data, codes, scales, (float*)x->data, (int)w->rows, (int)w->cols);
}

static void
gemvmxfp4_avx512(Tensor *out, Tensor *w, Tensor *x)
{
	uchar *codes, *scales;

	assert(out->kind == F32 && x->kind == F32 && w->kind == MXFP4);
	assert(out->rows == 1 && out->cols == w->rows && x->rows == 1 && x->cols == w->cols);
	if((w->cols & 31) != 0){
		cgemvmxfp4(out, w, x);
		return;
	}
	codes = (uchar*)w->data;
	scales = codes + (vlong)w->rows * (w->cols >> 1);
	mxfp4gemv_avx512((float*)out->data, codes, scales, (float*)x->data, (int)w->rows, (int)w->cols);
}

static void
dispatchinitavx2(void)
{
	kernels.avx2 = 1;
	kernels.gemv[BF16] = gemvbf16_avx2;
	kernels.gemv[Q8_K64] = gemvv3q8;
	kernels.gemv[Q4_K128] = gemvv3q8;
	kernels.gemv[Z7_K128] = gemvv3q8;
	kernels.gemv[D2_5H_K64] = gemvd25hk64_avx2;
	kernels.gemv[MXFP4] = gemvmxfp4_avx2;
	kernels.swiglu = swiglu_avx2;
	kernels.rmsnorm[F32] = rmsnormf32_avx2;
	kernels.vecadd[F32] = vecaddf32_avx2;
	kernels.vecaddscaled = vecaddscaled_avx2;
	kernels.vecsumsq[F32] = vecsumsqf32_avx2;
	kernels.gdnconv = gdnconv_avx2;
	kernels.gdnhead = gdnhead_avx2;
	kernels.gdnchunk = gdnchunk_avx2;
	kernels.copynt = copynt_avx2;
	kernels.attndotkv4gqa = attndotkv4gqa_avx2;
	kernels.attnacckv4gqa = attnacckv4gqa_avx2;
	kernels.attnsmvec = attnsmvec_avx2;
}

static void
dispatchinitavx512(void)
{
	Res r;

	kernels.avx512vnni = 1;
	kernels.gemv[D2_5H_K64] = gemvv3q8;
	kernels.gemv[MXFP4] = gemvmxfp4_avx512;
	kernels.gdnchunk = gdnchunk_avx512;
	kernels.attndotkv4gqa = attndotkv4gqa_avx512;
	kernels.attnacckv4gqa = attnacckv4gqa_avx512;
	kernels.rmsnorm[F32] = rmsnormf32_avx512;
	kernels.vecadd[F32] = vecaddf32_avx512;
	kernels.vecaddscaled = vecaddscaled_avx512;
	kernels.vecsumsq[F32] = vecsumsqf32_avx512;
	cpuid(7, 1, &r);
	if((r.ax & (1<<5)) != 0)
		kernels.avx512bf16 = 1;
}

static void
dispatchdetectx86(void)
{
	Res r;
	int hasf16cfma;
	char *fenv;
	int forceavx2;

	cpuid(1, 0, &r);
	hasf16cfma = ((r.cx & (1<<28)) != 0 && (r.cx & (1<<12)) != 0 &&
		(r.cx & (1<<29)) != 0 && (r.cx & (1<<27)) != 0);
	cpuid(0, 0, &r);
	if(r.ax >= 7 && hasf16cfma){
		cpuid(7, 0, &r);
		if((r.bx & (1<<5)) != 0){
			dispatchinitavx2();
			fenv = getenv("AI_FORCE_AVX2");
			forceavx2 = (fenv != nil && fenv[0] != '\0' && fenv[0] != '0');
			free(fenv);
			if(!forceavx2 && (r.bx & (1<<16)) != 0 && (r.bx & (1<<17)) != 0 && (r.bx & (1<<30)) != 0 &&
			   (r.bx & (1<<31)) != 0 && (r.cx & (1<<11)) != 0 &&
			   (r.cx & (1<<1)) != 0 && (xgetbv0() & 0xE6) == 0xE6)
				dispatchinitavx512();
		}
	}
	cpuid(0x80000000, 0, &r);
	if(r.ax >= 0x80000001){
		cpuid(0x80000001, 0, &r);
		if((r.cx & (1<<29)) != 0)
			mwait = waitmwaitx;
	}
}
#endif

void
dispatchinit(void)
{
	memset(&gpu, 0, sizeof(gpu));
#ifdef USE_GPU
	gputransformerinit();
#endif
	v3lutsinit();
	kernels.avx2 = 0;
	dispatchinitbase();
#ifdef ARCH6
	dispatchdetectx86();
#endif
}
