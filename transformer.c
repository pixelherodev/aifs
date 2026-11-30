#include <u.h>
#include <libc.h>
#include "dat.h"
#include "fns.h"

extern ParallelPool pool;

enum {
	GEMM_CHUNK = 64,
};

static int
isv3kind(int kind)
{
	return kind == Q8_K64 || kind == Q4_K128 || kind == Z7_K128 || kind == D2_5H_K64;
}

static int
useq8kind(int kind)
{
	return isv3kind(kind);
}

static float
fastsigmoidf(float x)
{
	if(x > 80.0f)
		return 1.0f;
	if(x < -80.0f)
		return 0.0f;
	return 1.0f / (1.0f + fastexpf(-x));
}

static void
vecaddscaled(float *dst, float *src, int n, float scale)
{
	int i;

	if(kernels.avx512vnni && (n & 15) == 0){
		vecaddscaled_avx512(dst, src, n, scale);
		return;
	}
	for(i = 0; i < n; i++)
		dst[i] += scale * src[i];
}

static int
q8actcfg(int kind, vlong cols, int *nblocks, int *bstride)
{
	if(!kernels.avx2 || !isv3kind(kind))
		return 0;
	if((cols & 63) != 0 || ((cols + 127) >> 7) > 256)
		return 0;
	*nblocks = (int)cols;
	*bstride = (int)(((cols + 127) >> 7) * (vlong)sizeof(V3XAct));
	return 1;
}

static void
quantizeact(int kind, void *dst, float *src, int cols)
{
	USED(kind);
	quantizev3act(dst, src, cols);
}

static void
gemmbatchlut(float **outs, Tensor *w, void **luts, int ntok)
{
	int off, c, k, gsize;
	float *fouts[4];
	void *fluts[4];

	gsize = v3gsize(w->cols);
	for(off = 0; off < ntok; off += 4){
		c = ntok - off;
		if(c > 4)
			c = 4;
		if(c == 1){
			v3d25h_actlut_avx2(outs + off, w->data, w->d, luts + off, w->rows, w->cols, gsize, v3log5e8, 1);
			continue;
		}
		for(k = 0; k < 4; k++){
			fouts[k] = (k < c) ? outs[off + k] : outs[off];
			fluts[k] = (k < c) ? luts[off + k] : luts[off];
		}
		v3d25h_actlut_avx2(fouts, w->data, w->d, fluts, w->rows, w->cols, gsize, v3log5e8, 4);
	}
}

static void
gemmbatchq8(float **outs, Tensor *w, void **xq8s, int ntok)
{
	int off, c, k, gsize, step, nt;
	float *fouts[8];
	void *fxq8s[8];

	gsize = v3gsize(w->cols);
	if(kernels.avx512vnni){
		step = (ntok >= 5) ? 8 : 4;
		for(off = 0; off < ntok; off += step){
			c = ntok - off;
			if(c > step)
				c = step;
			if(c == 1){
				if(w->kind == Q8_K64)
					v3q8k64_avx512(outs + off, w->data, xq8s + off, w->rows, w->cols, 1);
				else if(w->kind == Q4_K128)
					v3q4k128_avx512(outs + off, w->data, w->d, xq8s + off, w->rows, w->cols, gsize, v3lutq4u8, 1);
				else if(w->kind == Z7_K128)
					v3z7k128_avx512(outs + off, w->data, w->d, xq8s + off, w->rows, w->cols, gsize, v3lutz7u8, 1);
				else if(w->kind == D2_5H_K64)
					v3d25h_avx512(outs + off, w->data, w->d, xq8s + off, w->rows, w->cols, gsize, v3lut2d5hu16, 1);
				else
					sysfatal("gemmbatchq8: unexpected kind %d on AVX-512", w->kind);
				continue;
			}
			nt = (c <= 4) ? 4 : 8;
			for(k = 0; k < nt; k++){
				fouts[k] = (k < c) ? outs[off + k] : outs[off];
				fxq8s[k] = (k < c) ? xq8s[off + k] : xq8s[off];
			}
			if(w->kind == Q8_K64)
				v3q8k64_avx512(fouts, w->data, fxq8s, w->rows, w->cols, nt);
			else if(w->kind == Q4_K128)
				v3q4k128_avx512(fouts, w->data, w->d, fxq8s, w->rows, w->cols, gsize, v3lutq4u8, nt);
			else if(w->kind == Z7_K128)
				v3z7k128_avx512(fouts, w->data, w->d, fxq8s, w->rows, w->cols, gsize, v3lutz7u8, nt);
			else if(w->kind == D2_5H_K64)
				v3d25h_avx512(fouts, w->data, w->d, fxq8s, w->rows, w->cols, gsize, v3lut2d5hu16, nt);
			else
				sysfatal("gemmbatchq8: unexpected kind %d on AVX-512", w->kind);
		}
		return;
	}
	for(off = 0; off < ntok; off += 4){
		c = ntok - off;
		if(c > 4)
			c = 4;
		if(c == 1){
			if(w->kind == Q8_K64)
				v3q8k64_avx2(outs + off, w->data, xq8s + off, w->rows, w->cols, 1);
			else if(w->kind == Q4_K128)
				v3q4k128_avx2(outs + off, w->data, w->d, xq8s + off, w->rows, w->cols, gsize, v3log5e8, v3q4basei8, v3q4sub4f, 1);
			else if(w->kind == Z7_K128)
				v3z7k128_avx2(outs + off, w->data, w->d, xq8s + off, w->rows, w->cols, gsize, v3log5e8, v3z7basei8, v3z7sub8f, 1);
			else
				sysfatal("gemmbatchq8: unexpected kind %d on AVX2", w->kind);
			continue;
		}
		for(k = 0; k < 4; k++){
			fouts[k] = (k < c) ? outs[off + k] : outs[off];
			fxq8s[k] = (k < c) ? xq8s[off + k] : xq8s[off];
		}
		if(w->kind == Q8_K64)
			v3q8k64_avx2(fouts, w->data, fxq8s, w->rows, w->cols, 4);
		else if(w->kind == Q4_K128)
			v3q4k128_avx2(fouts, w->data, w->d, fxq8s, w->rows, w->cols, gsize, v3log5e8, v3q4basei8, v3q4sub4f, 4);
		else if(w->kind == Z7_K128)
			v3z7k128_avx2(fouts, w->data, w->d, fxq8s, w->rows, w->cols, gsize, v3log5e8, v3z7basei8, v3z7sub8f, 4);
		else
			sysfatal("gemmbatchq8: unexpected kind %d on AVX2", w->kind);
	}
}

static void
gemvq8single(Tensor *w, float *out, void *xq8, int nblocks)
{
	float *outs[1];
	void *xq8s[1];

	USED(nblocks);
	outs[0] = out;
	xq8s[0] = xq8;
	gemmbatchq8(outs, w, xq8s, 1);
}

static void
gemmbatch(float **outs, Tensor *w, float **xs, int ntok)
{
	int t, off, c, k, nblocks, step;
	float *fouts[4], *fxs[4];
	Tensor o, x;

	if(ntok == 1){
		o = tensorvec(outs[0], F32, w->rows);
		x = tensorvec(xs[0], F32, w->cols);
		gemv(&o, w, &x);
		return;
	}
	if(w->kind == BF16 && (w->cols & 31) == 0 && kernels.avx2){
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

static int
q8compat(int qkind, int wkind)
{
	if(!isv3kind(qkind) || !isv3kind(wkind))
		return 0;
	if(wkind == D2_5H_K64 && !kernels.avx512vnni)
		return 0;
	return 1;
}

static void
moegemvpair(Tensor *w1, Tensor *w3, float **outs, float **uouts, float **xs, void **xq8s, void **luts, int n, int useq8, int uselut, int w13kind)
{
	if(uselut && w1->kind == D2_5H_K64)
		gemmbatchlut(outs, w1, luts, n);
	else if(useq8 && q8compat(w13kind, w1->kind))
		gemmbatchq8(outs, w1, xq8s, n);
	else
		gemmbatch(outs, w1, xs, n);
	if(uselut && w3->kind == D2_5H_K64)
		gemmbatchlut(uouts, w3, luts, n);
	else if(useq8 && q8compat(w13kind, w3->kind))
		gemmbatchq8(uouts, w3, xq8s, n);
	else
		gemmbatch(uouts, w3, xs, n);
}

static int
prepq8act(int qkind, float *xbase, vlong dim, uchar *localq8, uchar *stxbq8, void **xq8s, int *nblocks,
	int tid, int nactive, int *sense, uvlong *syncmetric)
{
	int bstride, t;
	uchar *xbq8;

	if(pool.ntokens < 1 || pool.ntokens > MOE_CHUNK || !q8actcfg(qkind, dim, nblocks, &bstride))
		return 0;
	if(pool.ntokens == 1){
		xbq8 = align64(localq8);
		xq8s[0] = xbq8;
		quantizeact(qkind, xq8s[0], xbase, *nblocks);
	} else {
		xbq8 = align64(stxbq8);
		for(t = tid; t < pool.ntokens; t += nactive)
			quantizeact(qkind, xbq8 + (vlong)t * bstride, xbase + (vlong)t * dim, *nblocks);
		barriersync(tid, nactive, sense, nil, syncmetric);
		for(t = 0; t < pool.ntokens; t++)
			xq8s[t] = xbq8 + (vlong)t * bstride;
	}
	return 1;
}

static void
matmuldispatch(Tensor *w, Tensor *out, int r0, vlong outstride, Tensor *in, vlong instride,
	int useq8, int qkind, void **xq8s)
{
	int t, off, cnt, k;

	if(useq8 && q8compat(qkind, w->kind)){
		float *outs[MOE_CHUNK];
		for(t = 0; t < pool.ntokens; t++)
			outs[t] = (float*)out->data + (vlong)t * outstride + r0;
		gemmbatchq8(outs, w, xq8s, pool.ntokens);
	} else if(pool.ntokens > 1){
		float *outs[GEMM_CHUNK], *xs[GEMM_CHUNK];
		for(off = 0; off < pool.ntokens; off += GEMM_CHUNK){
			cnt = pool.ntokens - off;
			if(cnt > GEMM_CHUNK) cnt = GEMM_CHUNK;
			for(k = 0; k < cnt; k++){
				xs[k] = (float*)in->data + (vlong)(off + k) * instride;
				outs[k] = (float*)out->data + (vlong)(off + k) * outstride + r0;
			}
			gemmbatch(outs, w, xs, cnt);
		}
	} else {
		Tensor x = tensorsliceoffset(in, 0, instride);
		Tensor y = tensorsliceoffset(out, r0, w->rows);
		gemv(&y, w, &x);
	}
}

enum {
	CLSVSTRIP = 128,
	KVCHUNK   = 256,
	MAXATTNQ  = 144,
};

static int
draftvocabrange(AI *ai, int draftvocab, int bypass, u32int *pend, u32int *sstart)
{
	u32int dvocab, spec0;

	if(ai == nil)
		return 0;
	dvocab = (u32int)draftvocab & ~15U;
	spec0 = ai->specstart & ~15U;
	if(!bypass && dvocab > 0 && dvocab < spec0 && ai->specstart <= ai->nvocab){
		*pend = dvocab;
		*sstart = spec0;
		return 1;
	}
	*pend = ai->nvocab;
	*sstart = ai->nvocab;
	return 0;
}

static int
indraftgap(AI *ai, int draftvocab, u32int tok)
{
	u32int pend, sstart;

	return draftvocabrange(ai, draftvocab, 0, &pend, &sstart) && tok >= pend && tok < sstart;
}

static void
f32tobf16vec(u16int *dst, float *src, int n)
{
	union { float f; u32int u; } v;
	u32int u;
	int i;

	for(i = 0; i < n; i++){
		v.f = src[i];
		u = v.u;
		if((u & 0x7fffffffU) > 0x7f800000U)
			dst[i] = (u16int)((u >> 16) | 0x0040U);
		else {
			u += 0x7fffU + ((u >> 16) & 1U);
			dst[i] = (u16int)(u >> 16);
		}
	}
}

static void
wcls1range(float *logits, Tensor *ws, int base0, int a0, int a1, Tensor *xb, int useq8, uchar *xbq8, int nblocks)
{
	Tensor wslice, outsub;

	if(a1 <= a0)
		return;
	wslice = tensorslicerows(ws, a0 - base0, a1 - base0);
	if(useq8){
		gemvq8single(&wslice, logits + a0, xbq8, nblocks);
	} else {
		outsub = tensorvec(logits + a0, F32, a1 - a0);
		gemv(&outsub, &wslice, xb);
	}
}

static void
wcls1band(float *logits, Tensor *band, int b0, int b1, int split, u32int pend, u32int sstart, int nvocab, Tensor *xb, int useq8, uchar *xbq8, int nblocks, int tid)
{
	Tensor ws;
	int a0, a1;

	if(b1 <= b0)
		return;
	ws = tensorshard(band, tid, b0, b1);
	if(!split){
		wcls1range(logits, &ws, b0, b0, b1, xb, useq8, xbq8, nblocks);
		return;
	}
	a0 = b0;
	a1 = (b1 < (int)pend) ? b1 : (int)pend;
	wcls1range(logits, &ws, b0, a0, a1, xb, useq8, xbq8, nblocks);

	a0 = (b0 > (int)sstart) ? b0 : (int)sstart;
	a1 = (b1 < nvocab) ? b1 : nvocab;
	wcls1range(logits, &ws, b0, a0, a1, xb, useq8, xbq8, nblocks);
}

static void
wcls1(float *logits, AI *ai, Tensor *xb, int tid)
{
	uchar xbq8raw[128 * sizeof(V3XAct) + 64], *xbq8 = align64(xbq8raw);
	ThreadBounds *b = &pool.bounds[tid];
	Tensor *wcls = &ai->wcls;
	int nblocks, bstride, useq8, nvocab, split;
	u32int pend, sstart;

	nvocab = wcls->rows;
	split = draftvocabrange(ai, pool.draftvocab, 0, &pend, &sstart);
	useq8 = (q8actcfg(wcls->kind, wcls->cols, &nblocks, &bstride) && bstride <= (int)(128 * sizeof(V3XAct)));
	if(useq8)
		quantizeact(wcls->kind, xbq8, (float*)xb->data, nblocks);

	wcls1band(logits, &ai->wclslo, b->clsa0, b->clsa1, split, pend, sstart, nvocab, xb, useq8, xbq8, nblocks, tid);
	wcls1band(logits, &ai->wclshi, b->clsb0, b->clsb1, split, pend, sstart, nvocab, xb, useq8, xbq8, nblocks, tid);
}

static void
wclsbatchband(float *logits, Tensor *band, int b0, int b1, float *xbdata, int ntokens, int nvocab, int dim, int useq8, void **xq8s, int tid)
{
	float *outs[GEMM_CHUNK], *xs[GEMM_CHUNK];
	Tensor ws, wslice;
	int s0, s1, off, cnt, k;

	if(b1 <= b0)
		return;
	ws = tensorshard(band, tid, b0, b1);
	for(s0 = 0; s0 < ws.rows; s0 += CLSVSTRIP){
		s1 = s0 + CLSVSTRIP;
		if(s1 > ws.rows)
			s1 = ws.rows;
		wslice = tensorslicerows(&ws, s0, s1);
		if(useq8){
			for(k = 0; k < ntokens; k++)
				outs[k] = logits + (vlong)k * nvocab + b0 + s0;
			gemmbatchq8(outs, &wslice, xq8s, ntokens);
		} else {
			for(off = 0; off < ntokens; off += GEMM_CHUNK){
				cnt = ntokens - off;
				if(cnt > GEMM_CHUNK) cnt = GEMM_CHUNK;
				for(k = 0; k < cnt; k++){
					xs[k] = xbdata + (vlong)(off + k) * dim;
					outs[k] = logits + (vlong)(off + k) * nvocab + b0 + s0;
				}
				gemmbatch(outs, &wslice, xs, cnt);
			}
		}
	}
}

static void
wclsbatch(float *logits, AI *ai, float *xbdata, int ntokens, int nvocab, int dim, int tid)
{
	uchar xbq8raw[(MTP_MAX_DRAFT + 1) * 128 * sizeof(V3XAct) + 64], *xbq8 = align64(xbq8raw);
	ThreadBounds *b = &pool.bounds[tid];
	Tensor *wcls = &ai->wcls;
	void *xq8s[GEMM_CHUNK];
	int nblocks, bstride, useq8, k;

	useq8 = (ntokens <= (MTP_MAX_DRAFT + 1) && q8actcfg(wcls->kind, dim, &nblocks, &bstride) &&
		ntokens * bstride <= (int)((MTP_MAX_DRAFT + 1) * 128 * sizeof(V3XAct)));
	if(useq8){
		for(k = 0; k < ntokens; k++){
			xq8s[k] = xbq8 + (vlong)k * bstride;
			quantizeact(wcls->kind, xq8s[k], xbdata + (vlong)k * dim, nblocks);
		}
	}

	wclsbatchband(logits, &ai->wclslo, b->clsa0, b->clsa1, xbdata, ntokens, nvocab, dim, useq8, xq8s, tid);
	wclsbatchband(logits, &ai->wclshi, b->clsb0, b->clsb1, xbdata, ntokens, nvocab, dim, useq8, xq8s, tid);
}

static void
clsstep(AISession *s, float *logits, Tensor *xb, int ntokens, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	uvlong t0, t1;
	vlong w0 = 0;

	if(tid == 0)
		w0 = nsec();
	cycles(&t0);
	if(ai->wcls.gpuid > 0){
		if(tid == 0){
			int nblocks = 0, bstride = 0, k;
			uchar xbq8raw[(MTP_MAX_DRAFT + 1) * 128 * sizeof(V3XAct) + 64];
			uchar *xbq8 = align64(xbq8raw);
			u32int pend = 0, sstart = 0;
			int split = (ntokens == 1) ? draftvocabrange(ai, pool.draftvocab, 0, &pend, &sstart) : 0;

			assert(ntokens <= (MTP_MAX_DRAFT + 1));
			assert(q8actcfg(ai->wcls.kind, ai->wcls.cols, &nblocks, &bstride));
			for(k = 0; k < ntokens; k++)
				quantizeact(ai->wcls.kind, xbq8 + (vlong)k * bstride, (float*)xb->data + (vlong)k * ai->dmodel, nblocks);
			if(split)
				gpucls(logits, ai->nvocab, ai->wcls.gpuid, xbq8, bstride, 1, 0, (int)pend, (int)sstart, ai->nvocab);
			else
				gpucls(logits, ai->nvocab, ai->wcls.gpuid, xbq8, bstride, ntokens, 0, ai->nvocab, 0, 0);
		}
	} else if(ntokens > 1){
		wclsbatch(logits, ai, (float*)xb->data, ntokens, ai->nvocab, (int)ai->dmodel, tid);
	} else {
		wcls1(logits, ai, xb, tid);
	}
	cycles(&t1);
	pool.metrics[tid].cyclescls += (t1 - t0);

	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].synccls);
	if(tid == 0){
		int rows = ai->wcls.rows;
		int nch = (ntokens + GEMM_CHUNK - 1) / GEMM_CHUNK;
		u32int pend, sstart;
		if(ntokens == 1 && draftvocabrange(ai, pool.draftvocab, 0, &pend, &sstart))
			rows = (int)pend + (int)(ai->nvocab - sstart);
		pool.wall.cls += nsec() - w0;
		pool.wall.bytes_cls += (vlong)nch * tensorbytes(ai->wcls.kind, rows, ai->wcls.cols);
		pool.logitsout = logits;
	}
}

static void
normreduction(void)
{
	float invdim = 1.0f / (float)pool.session->ai->dmodel;
	float eps = pool.session->ai->rmsnormε;
	int i, t, nb = pool.rmsnbatch;

	for(t = 0; t < nb; t++){
		float totalss = 0.0f;
		for(i = 0; i < pool.nactive; i++)
			totalss += pool.rmsss[i].ss[t];
		totalss = totalss * invdim + eps;
		pool.rmsscale[t] = 1.0f / (float)sqrt((double)totalss);
	}
}

static void
normstep(Tensor *out, Tensor *in, Tensor *w, int ntokens, int tid, int nactive, int *localsense)
{
	ThreadBounds *b;
	int t, base, nb, r0, r1, dim;
	Tensor in_sub, out_sub, w_sub;
	uvlong t0, t1;
	vlong w0 = 0;

	assert(out != nil && out->data != nil);
	assert(in != nil && in->data != nil);
	assert(w != nil && w->data != nil);

	if(tid == 0)
		w0 = nsec();

	b = &pool.bounds[tid];
	r0 = b->r0;
	r1 = b->r1;
	dim = in->cols;

	/*
	 * Input is always synchronized across threads before normstep.
	 * Normalize whole tokens per thread in a single barrier unless a single
	 * huge vector (dim > 8192) benefits from splitting across threads.
	 */
	if(nactive <= 1 || ntokens > 1 || dim <= 8192){
		float invdim = 1.0f / (float)dim;
		float eps = pool.session->ai->rmsnormε;
		for(t = tid; t < ntokens; t += nactive){
			float ss, scale;
			in_sub  = tensorvec((float*)in->data + ((vlong)t * dim), F32, dim);
			out_sub = tensorvec((float*)out->data + ((vlong)t * dim), F32, dim);
			cycles(&t0);
			ss = vecsumsq(&in_sub);
			scale = 1.0f / (float)sqrt((double)ss * invdim + (double)eps);
			rmsnorm(&out_sub, &in_sub, w, scale);
			cycles(&t1);
			pool.metrics[tid].cyclesnorm += (t1 - t0);
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
	} else {
		for(base = 0; base < ntokens; base += 16){
			nb = ntokens - base;
			if(nb > 16)
				nb = 16;
			if(tid == 0)
				pool.rmsnbatch = nb;
			if(r1 > r0){
				cycles(&t0);
				for(t = 0; t < nb; t++){
					in_sub = tensorvec((float*)in->data + ((vlong)(base + t) * dim) + r0, F32, r1 - r0);
					pool.rmsss[tid].ss[t] = vecsumsq(&in_sub);
				}
				cycles(&t1);
				pool.metrics[tid].cyclesnorm += (t1 - t0);
			} else {
				for(t = 0; t < nb; t++)
					pool.rmsss[tid].ss[t] = 0.0f;
			}

			barriersync(tid, nactive, localsense, normreduction, &pool.metrics[tid].syncnormred);

			if(r1 > r0){
				w_sub = tensorslicevec(w, r0, r1 - r0);
				cycles(&t0);
				for(t = 0; t < nb; t++){
					in_sub  = tensorvec((float*)in->data + ((vlong)(base + t) * dim) + r0, F32, r1 - r0);
					out_sub = tensorvec((float*)out->data + ((vlong)(base + t) * dim) + r0, F32, r1 - r0);
					rmsnorm(&out_sub, &in_sub, &w_sub, pool.rmsscale[t]);
				}
				cycles(&t1);
				pool.metrics[tid].cyclesnorm += (t1 - t0);
			}

			barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncnorm);
		}
	}

	if(tid == 0){
		pool.wall.norm += nsec() - w0;
		pool.wall.bytes_norm += (vlong)ntokens * tensorbytes(w->kind, w->rows, w->cols);
	}
}

static void
headnormbias(Tensor *h_t, Tensor *b_mat, Tensor *norm_mat, int h, int headsize, float eps)
{
	if(b_mat->data != nil){
		Tensor b_t = tensorslicevec(b_mat, h * headsize, headsize);
		vecadd(h_t, &b_t);
	}
	if(norm_mat->data != nil){
		int off = (norm_mat->rows * norm_mat->cols == headsize) ? 0 : h * headsize;
		Tensor n_t = tensorslicevec(norm_mat, off, headsize);
		float ss = vecsumsq(h_t);
		float scale = 1.0f / (float)sqrt((double)(ss / headsize) + eps);
		rmsnorm(h_t, h_t, &n_t, scale);
	}
}

typedef struct AttnCtx AttnCtx;
struct AttnCtx {
	AISession *s;
	LayerWeights *lw;
	Tensor *kcache;
	Tensor *vcache;
	ThreadBounds *b;
	vlong loff;
	int tid;
	int nactive;
	int *sense;
};

static void
attnproj(AttnCtx *c)
{
	AI *ai = c->s->ai;
	AIRunState *st = &c->s->state;
	ThreadBounds *b = c->b;
	Tensor wq, wk, wv, v, bv;
	int h, t, pos, r, off, len, useq8, nblocks, qkind;
	vlong dim = ai->dmodel, qdim = (vlong)ai->nheads * ai->dhead, headsize = ai->dhead;
	vlong kvdim = (vlong)ai->nkvheads * headsize;
	uvlong t0, t1;
	uchar localq8[128 * sizeof(V3XAct) + 64];
	void *xq8s[MOE_CHUNK];

	qkind = c->lw->wq.kind;
	useq8 = prepq8act(qkind, (float*)st->xb.data, dim, localq8, st->xbq8, xq8s, &nblocks,
		c->tid, c->nactive, c->sense, &pool.metrics[c->tid].syncnormred);

	if(c->lw->wq.gpuid > 0 && c->lw->wk.gpuid > 0 && c->lw->wv.gpuid > 0 && useq8){
		if(c->tid == 0){
			float *qout = ai->attn_output_gate ? (float*)st->qg.data : (float*)st->q.data;
			vlong qstr = ai->attn_output_gate ? 2 * qdim : qdim;
			int xstride = (pool.ntokens > 1) ? (int)((uchar*)xq8s[1] - (uchar*)xq8s[0]) : 0;

			cycles(&t0);
			gpugemv3(qout, qstr, c->lw->wq.gpuid,
				(float*)st->k.data, kvdim, c->lw->wk.gpuid,
				(float*)st->v.data, kvdim, c->lw->wv.gpuid,
				xq8s[0], xstride, pool.ntokens);
			cycles(&t1);
			pool.metrics[0].cyclesq += (t1 - t0);

			if(c->lw->bv.data != nil){
				cycles(&t0);
				bv = tensorslicevec(&c->lw->bv, 0, (int)kvdim);
				for(t = 0; t < pool.ntokens; t++){
					v = tensorsliceoffset(&st->v, (vlong)t * kvdim, (int)kvdim);
					vecadd(&v, &bv);
				}
				cycles(&t1);
				pool.metrics[0].cyclesropenorm += (t1 - t0);
			}
			for(h = 0; h < (int)ai->nkvheads; h++){
				for(t = 0; t < pool.ntokens; t++){
					pos = pool.startpos + t;
					f32tobf16vec(
						(u16int*)c->vcache->data + c->loff + ((vlong)h * ai->maxseq + pos) * headsize,
						(float*)st->v.data + (vlong)t * kvdim + (vlong)h * headsize,
						(int)headsize);
				}
			}
		}
		barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncproj);
		return;
	}

	if(b->q1 > b->q0){
		cycles(&t0);
		wq = tensorshard(&c->lw->wq, c->tid, b->q0, b->q1);
		if(ai->attn_output_gate)
			matmuldispatch(&wq, &st->qg, b->q0, 2 * qdim, &st->xb, dim, useq8, qkind, xq8s);
		else
			matmuldispatch(&wq, &st->q, b->q0, qdim, &st->xb, dim, useq8, qkind, xq8s);
		cycles(&t1);
		pool.metrics[c->tid].cyclesq += (t1 - t0);
	}

	if(b->kv1 > b->kv0){
		cycles(&t0);
		wk = tensorshard(&c->lw->wk, c->tid, b->kv0, b->kv1);
		matmuldispatch(&wk, &st->k, b->kv0, kvdim, &st->xb, dim, useq8, qkind, xq8s);
		cycles(&t1);
		pool.metrics[c->tid].cyclesk += (t1 - t0);

		wv = tensorshard(&c->lw->wv, c->tid, b->kv0, b->kv1);
		cycles(&t0);
		matmuldispatch(&wv, &st->v, b->kv0, kvdim, &st->xb, dim, useq8, qkind, xq8s);
		cycles(&t1);
		pool.metrics[c->tid].cyclesv += (t1 - t0);

		if(c->lw->bv.data != nil){
			cycles(&t0);
			bv = tensorslicevec(&c->lw->bv, b->kv0, b->kv1 - b->kv0);
			for(t = 0; t < pool.ntokens; t++){
				v = tensorsliceoffset(&st->v, (vlong)t * kvdim + b->kv0, b->kv1 - b->kv0);
				vecadd(&v, &bv);
			}
			cycles(&t1);
			pool.metrics[c->tid].cyclesropenorm += (t1 - t0);
		}
		for(r = b->kv0; r < b->kv1; r += len){
			h = r / headsize;
			off = r % headsize;
			len = headsize - off;
			if(r + len > b->kv1)
				len = b->kv1 - r;
			for(t = 0; t < pool.ntokens; t++){
				pos = pool.startpos + t;
				f32tobf16vec(
					(u16int*)c->vcache->data + c->loff + ((vlong)h * ai->maxseq + pos) * headsize + off,
					(float*)st->v.data + (vlong)t * kvdim + r,
					len);
			}
		}
	}

	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncproj);
}

static void
attnnormrope(AttnCtx *c)
{
	AI *ai = c->s->ai;
	AIRunState *st = &c->s->state;
	Tensor qh, kh, qh_rot, kh_rot;
	int h, t, pos, half;
	vlong headsize = ai->dhead, ropedim = ai->ropedim;
	vlong qdim = (vlong)ai->nheads * headsize, kvdim = (vlong)ai->nkvheads * headsize;
	float *cosp, *sinp;
	uvlong t0, t1;

	half = ropedim / 2;

	cycles(&t0);
	for(t = 0; t < pool.ntokens; t++){
		pos = pool.startpos + t;
		cosp = ai->ropecos + ((vlong)pos * half);
		sinp = ai->ropesin + ((vlong)pos * half);

		if(c->b->h1 > c->b->h0){
			for(h = c->b->h0; h < c->b->h1; h++){
				qh = tensorsliceoffset(&st->q, (t * qdim) + (h * headsize), headsize);
				if(ai->attn_output_gate){
					float *src = (float*)st->qg.data + (t * 2 * qdim) + (h * 2 * headsize);
					memmove(qh.data, src, headsize * sizeof(float));
				}
				headnormbias(&qh, &c->lw->bq, &c->lw->q_norm, h, headsize, ai->rmsnormε);
				qh_rot = tensorvec(qh.data, F32, ropedim);
				kernels.rope(&qh_rot, cosp, sinp);
			}
		}

		if(c->b->kvh1 > c->b->kvh0){
			for(h = c->b->kvh0; h < c->b->kvh1; h++){
				kh = tensorsliceoffset(&st->k, (vlong)t * kvdim + (vlong)h * headsize, headsize);
				headnormbias(&kh, &c->lw->bk, &c->lw->k_norm, h, headsize, ai->rmsnormε);
				kh_rot = tensorvec(kh.data, F32, ropedim);
				kernels.rope(&kh_rot, cosp, sinp);
				f32tobf16vec(
					(u16int*)c->kcache->data + c->loff + ((vlong)h * ai->maxseq + pos) * headsize,
					(float*)kh.data,
					(int)headsize);
			}
		}
	}
	cycles(&t1);
	pool.metrics[c->tid].cyclesropenorm += (t1 - t0);

	barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncropenorm);
}

static float
attnsoftmaxchunk(float *sp, int valid, int npos, float mval)
{
	float csum;
	int p;

	csum = kernels.attnsmvec(sp, valid, mval);
	for(p = valid & ~7; p < valid; p++){
		float w = fastexpf(sp[p] - mval);
		sp[p] = w;
		csum += w;
	}
	for(p = valid; p < npos; p++)
		sp[p] = 0.0f;
	return csum;
}

static void
attnreduce(AttnCtx *c, int boff, int bntok, int nchunks)
{
	AI *ai = c->s->ai;
	AIRunState *st = &c->s->state;
	int nheads = (int)ai->nheads;
	int headsize = (int)ai->dhead;
	vlong qdim = (vlong)nheads * headsize;
	vlong slotstride = (vlong)(MTP_MAX_DRAFT + 1) * nheads;
	int totalh = bntok * nheads;
	int nred = (nchunks <= MAXTHREADS) ? nchunks : c->nactive;
	int m0 = (c->tid * totalh) / c->nactive;
	int m1 = ((c->tid + 1) * totalh) / c->nactive;
	int slot, bt, h, i, d;

	for(slot = m0; slot < m1; slot++){
		float mmax = -1e30f, ltot = 0.0f, invl;
		float *dst;

		bt = slot / nheads;
		h = slot % nheads;
		for(i = 0; i < nred; i++){
			float *iml = st->attnml + ((vlong)i * slotstride + slot) * 2;
			if(iml[1] > 0.0f && iml[0] > mmax)
				mmax = iml[0];
		}
		dst = (float*)st->xb.data + (vlong)(boff + bt) * qdim + (vlong)h * headsize;
		memset(dst, 0, (ulong)headsize * sizeof(float));
		for(i = 0; i < nred; i++){
			float *iml = st->attnml + ((vlong)i * slotstride + slot) * 2;
			float scale, *src;
			if(iml[1] <= 0.0f)
				continue;
			scale = fastexpf(iml[0] - mmax);
			ltot += iml[1] * scale;
			src = st->attno + ((vlong)i * slotstride + slot) * headsize;
			for(d = 0; d < headsize; d++)
				dst[d] += src[d] * scale;
		}
		invl = (ltot > 0.0f) ? (1.0f / ltot) : 0.0f;
		if(ai->attn_output_gate){
			float *gp = (float*)st->qg.data + (vlong)(boff + bt) * 2 * qdim + (vlong)h * 2 * headsize + headsize;
			for(d = 0; d < headsize; d++)
				dst[d] *= invl * fastsigmoidf(gp[d]);
		} else {
			for(d = 0; d < headsize; d++)
				dst[d] *= invl;
		}
	}
}

/*
 * Split-KV FlashDecoding over BF16 KV cache.
 * Each stolen (kvh, chunk) tile streams K and V once from DRAM across all
 * bntok * gqa queries (e.g. 32 queries for 4-token verify with GQA=8),
 * keeping the 128 KB V chunk resident in L2 instead of re-reading KV 32x.
 */
static void
attncore(AttnCtx *c)
{
	AI *ai = c->s->ai;
	AIRunState *st = &c->s->state;
	int nheads = (int)ai->nheads, nkvheads = (int)ai->nkvheads;
	int gqa = nheads / nkvheads;
	int headsize = (int)ai->dhead;
	vlong qdim = (vlong)nheads * headsize;
	vlong slotstride = (vlong)(MTP_MAX_DRAFT + 1) * nheads;
	float invsqrtheadsize = 1.0f / (float)sqrt((double)headsize);
	int maxbntok, boff, bntok, nq;
	float *to, *tml;
	float scores[MAXATTNQ * KVCHUNK];
	float *qs[MAXATTNQ], *os[MAXATTNQ];
	uvlong t0, t1, t2, t3;

	maxbntok = MTP_MAX_DRAFT + 1;
	if(maxbntok * gqa > MAXATTNQ)
		maxbntok = MAXATTNQ / gqa;
	if(maxbntok < 1)
		maxbntok = 1;

	to = st->attno + (vlong)c->tid * slotstride * headsize;
	tml = st->attnml + (vlong)c->tid * slotstride * 2;

	for(boff = 0; boff < pool.ntokens; boff += maxbntok){
		int kvlen, chunk, nchunks, ntasks, minchunks;
		int slot, totalh, task, kvh, ci, p0, npos, bt, g, h, qi, p, d;

		bntok = pool.ntokens - boff;
		if(bntok > maxbntok)
			bntok = maxbntok;
		nq = bntok * gqa;
		totalh = bntok * nheads;

		cycles(&t0);

		kvlen = pool.startpos + boff + bntok;
		if(c->tid == 0)
			pool.wall.bytes_attn += (vlong)nkvheads * kvlen * headsize * 2 * (vlong)sizeof(u16int);
		minchunks = (c->nactive + nkvheads - 1) / nkvheads;
		chunk = KVCHUNK;
		if(kvlen < chunk * minchunks){
			chunk = (kvlen + minchunks - 1) / minchunks;
			if(chunk < 32)
				chunk = 32;
			if(chunk > KVCHUNK)
				chunk = KVCHUNK;
		}
		nchunks = (kvlen + chunk - 1) / chunk;
		ntasks = nkvheads * nchunks;
		if(nchunks > MAXTHREADS){
			for(slot = 0; slot < totalh; slot++){
				tml[2 * slot + 0] = -1e30f;
				tml[2 * slot + 1] = 0.0f;
			}
		}

		int task0 = (c->tid * ntasks) / c->nactive;
		int task1 = ((c->tid + 1) * ntasks) / c->nactive;
		for(task = task0; task < task1; task++){
			vlong koff;
			u16int *kb, *vb;
			float *uto, *utml;

			kvh = task / nchunks;
			ci = task % nchunks;
			p0 = ci * chunk;
			npos = kvlen - p0;
			if(npos > chunk)
				npos = chunk;

			if(nchunks <= MAXTHREADS){
				uto = st->attno + (vlong)ci * slotstride * headsize;
				utml = st->attnml + (vlong)ci * slotstride * 2;
			} else {
				uto = to;
				utml = tml;
			}

			for(bt = 0; bt < bntok; bt++){
				for(g = 0; g < gqa; g++){
					qi = bt * gqa + g;
					h = kvh * gqa + g;
					qs[qi] = (float*)st->q.data + (vlong)(boff + bt) * qdim + (vlong)h * headsize;
					os[qi] = uto + (vlong)(bt * nheads + h) * headsize;
				}
			}

			koff = c->loff + ((vlong)kvh * ai->maxseq + p0) * headsize;
			kb = (u16int*)c->kcache->data + koff;
			vb = (u16int*)c->vcache->data + koff;

			cycles(&t2);
			kernels.attndotbf16gqa(scores, qs, kb, nq, npos, headsize, invsqrtheadsize);
			cycles(&t3);
			pool.metrics[c->tid].cyclesattndot += (t3 - t2);

			for(qi = 0; qi < nq; qi++){
				float *sp, *ml, cmax, csum, mold, lold, mnew;
				int qpos, valid, direct = (nchunks <= MAXTHREADS);

				bt = qi / gqa;
				g = qi % gqa;
				h = kvh * gqa + g;
				qpos = pool.startpos + boff + bt;
				valid = qpos - p0 + 1;
				sp = scores + (vlong)qi * npos;
				ml = utml + 2 * (bt * nheads + h);

				if(valid <= 0){
					memset(sp, 0, (ulong)npos * sizeof(float));
					if(direct || ml[1] == 0.0f)
						memset(os[qi], 0, (ulong)headsize * sizeof(float));
					if(direct){
						ml[0] = -1e30f;
						ml[1] = 0.0f;
					}
					continue;
				}
				if(valid > npos)
					valid = npos;
				cmax = sp[0];
				for(p = 1; p < valid; p++){
					if(sp[p] > cmax)
						cmax = sp[p];
				}
				if(direct || ml[1] == 0.0f){
					mnew = cmax;
					lold = 0.0f;
					memset(os[qi], 0, (ulong)headsize * sizeof(float));
				} else {
					mold = ml[0];
					lold = ml[1];
					mnew = (cmax > mold) ? cmax : mold;
					if(mnew > mold){
						float alpha = fastexpf(mold - mnew);
						float *op = os[qi];
						for(d = 0; d < headsize; d++)
							op[d] *= alpha;
						lold *= alpha;
					}
				}
				csum = attnsoftmaxchunk(sp, valid, npos, mnew);
				ml[0] = mnew;
				ml[1] = lold + csum;
			}
			cycles(&t2);
			pool.metrics[c->tid].cyclesattnsm += (t2 - t3);

			kernels.attnaccbf16gqa(os, vb, scores, nq, npos, headsize);
			cycles(&t3);
			pool.metrics[c->tid].cyclesattnacc += (t3 - t2);
		}
		cycles(&t1);
		pool.metrics[c->tid].cyclesattn += (t1 - t0);

		if(c->nactive > 1){
			vlong w0 = (c->tid == 0) ? nsec() : 0;
			barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncattncore);
			if(c->tid == 0)
				pool.wall.attnsync += nsec() - w0;
		}

		cycles(&t0);
		attnreduce(c, boff, bntok, nchunks);
		cycles(&t1);
		pool.metrics[c->tid].cyclesattn += (t1 - t0);

		if(c->nactive > 1){
			vlong w0 = (c->tid == 0) ? nsec() : 0;
			barriersync(c->tid, c->nactive, c->sense, nil, &pool.metrics[c->tid].syncattncore);
			if(c->tid == 0)
				pool.wall.attnsync += nsec() - w0;
		}
	}
}

static void
outprojres(AISession *s, Tensor *w, Tensor *in, vlong instride, int useq8, int qkind, void **xq8s,
	uvlong *projcycles, int tid, int nactive, int *sense)
{
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = s->ai->dmodel;
	Tensor wslice, xb2, x;
	int t;
	uvlong t0, t1, t2;

	if(w->gpuid > 0){
		if(tid == 0){
			uchar localq8[128 * sizeof(V3XAct) + 64];
			void *xbase;
			int xstride = 0, nblocks = 0, bstride = 0;

			if(useq8){
				xbase = xq8s[0];
				if(pool.ntokens > 1)
					xstride = (int)((uchar*)xq8s[1] - (uchar*)xq8s[0]);
			} else {
				assert(q8actcfg(w->kind, instride, &nblocks, &bstride));
				xstride = bstride;
				xbase = (pool.ntokens == 1 && bstride <= (int)(128 * sizeof(V3XAct))) ? align64(localq8) : align64(st->xbq8);
				for(t = 0; t < pool.ntokens; t++)
					quantizeact(w->kind, (uchar*)xbase + (vlong)t * bstride, (float*)in->data + (vlong)t * instride, nblocks);
			}
			cycles(&t0);
			gpugemv1((float*)st->xb2.data, dim, w->gpuid, xbase, xstride, pool.ntokens);
			cycles(&t1);
			for(t = 0; t < pool.ntokens; t++){
				xb2 = tensorsliceoffset(&st->xb2, (vlong)t * dim, (int)dim);
				x   = tensorsliceoffset(&st->x, (vlong)t * dim, (int)dim);
				vecadd(&x, &xb2);
			}
			cycles(&t2);
			*projcycles += (t1 - t0);
			pool.metrics[0].cyclesres += (t2 - t1);
		}
		barriersync(tid, nactive, sense, nil, &pool.metrics[tid].syncnormred);
		return;
	}

	if(b->r1 > b->r0){
		wslice = tensorshard(w, tid, b->r0, b->r1);

		cycles(&t0);
		matmuldispatch(&wslice, &st->xb2, b->r0, dim, in, instride, useq8, qkind, xq8s);
		cycles(&t1);
		for(t = 0; t < pool.ntokens; t++){
			xb2 = tensorsliceoffset(&st->xb2, (vlong)t * dim + b->r0, b->r1 - b->r0);
			x   = tensorsliceoffset(&st->x, (vlong)t * dim + b->r0, b->r1 - b->r0);
			vecadd(&x, &xb2);
		}
		cycles(&t2);
		*projcycles += (t1 - t0);
		pool.metrics[tid].cyclesres += (t2 - t1);
	}

	barriersync(tid, nactive, sense, nil, &pool.metrics[tid].syncnormred);
}

static void
attnout(AttnCtx *c)
{
	AI *ai = c->s->ai;
	AIRunState *st = &c->s->state;
	int useq8, nblocks, wkind;
	vlong qdim = (vlong)ai->nheads * ai->dhead;
	uchar localq8[128 * sizeof(V3XAct) + 64];
	void *xq8s[MOE_CHUNK];

	wkind = c->lw->wo.kind;
	useq8 = (useq8kind(wkind) &&
		prepq8act(wkind, (float*)st->xb.data, qdim, localq8, st->xbq8, xq8s, &nblocks,
			c->tid, c->nactive, c->sense, &pool.metrics[c->tid].syncnormred));
	outprojres(c->s, &c->lw->wo, &st->xb, qdim, useq8, wkind, xq8s,
		&pool.metrics[c->tid].cycleswo, c->tid, c->nactive, c->sense);
}

static void
attnstep(AISession *s, LayerWeights *lw, Tensor *kcache, Tensor *vcache, vlong loff, int tid, int nactive, int *localsense)
{
	AttnCtx c = {s, lw, kcache, vcache, &pool.bounds[tid], loff, tid, nactive, localsense};
	vlong w0 = 0, w1;

	if(tid == 0)
		w0 = nsec();
	attnproj(&c);
	if(tid == 0){
		int nch = (pool.ntokens + GEMM_CHUNK - 1) / GEMM_CHUNK;
		w1 = nsec();
		pool.wall.qkv += w1 - w0;
		pool.wall.bytes_qkv += (vlong)nch * (
			tensorbytes(lw->wq.kind, lw->wq.rows, lw->wq.cols) +
			tensorbytes(lw->wk.kind, lw->wk.rows, lw->wk.cols) +
			tensorbytes(lw->wv.kind, lw->wv.rows, lw->wv.cols));
		w0 = w1;
	}
	attnnormrope(&c);
	if(tid == 0){
		vlong rnbytes = (vlong)s->ai->ropedim * sizeof(float);
		if(lw->q_norm.data != nil)
			rnbytes += tensorbytes(lw->q_norm.kind, lw->q_norm.rows, lw->q_norm.cols);
		if(lw->k_norm.data != nil)
			rnbytes += tensorbytes(lw->k_norm.kind, lw->k_norm.rows, lw->k_norm.cols);
		if(lw->bq.data != nil)
			rnbytes += tensorbytes(lw->bq.kind, lw->bq.rows, lw->bq.cols);
		if(lw->bk.data != nil)
			rnbytes += tensorbytes(lw->bk.kind, lw->bk.rows, lw->bk.cols);
		if(lw->bv.data != nil)
			rnbytes += tensorbytes(lw->bv.kind, lw->bv.rows, lw->bv.cols);
		w1 = nsec();
		pool.wall.ropenorm += w1 - w0;
		pool.wall.bytes_ropenorm += (vlong)pool.ntokens * rnbytes;
		w0 = w1;
	}
	attncore(&c);
	if(tid == 0){
		w1 = nsec();
		pool.wall.attn += w1 - w0;
		w0 = w1;
	}
	attnout(&c);
	if(tid == 0){
		int nch = (pool.ntokens + GEMM_CHUNK - 1) / GEMM_CHUNK;
		pool.wall.wo += nsec() - w0;
		pool.wall.bytes_wo += (vlong)nch * tensorbytes(lw->wo.kind, lw->wo.rows, lw->wo.cols);
	}
}

static void
moeroutertopk(int tid, int nactive)
{
	AI *ai = pool.session->ai;
	AIRunState *st = &pool.session->state;
	int t, cnt, e, k, best, nexp = (int)ai->nexperts, nused = (int)ai->nexperts_used;
	int normtopk = (ai->norm_topk_prob || ai->linear_nvheads > 0);
	float maxv, sum, bestv;
	float *logits, *wt;
	int *idx;

	cnt = st->moe_batch_cnt;
	if(cnt <= 0)
		cnt = 1;
	for(t = tid; t < cnt; t += nactive){
		logits = (float*)st->moe_logits.data + (vlong)t * nexp;
		idx = st->moe_idx + t * nused;
		wt = st->moe_w + t * nused;

		if(normtopk){
			for(k = 0; k < nused; k++){
				best = 0;
				bestv = -1e30f;
				for(e = 0; e < nexp; e++){
					if(logits[e] > bestv){
						bestv = logits[e];
						best = e;
					}
				}
				idx[k] = best;
				wt[k] = bestv;
				logits[best] = -1e30f;
			}
			maxv = wt[0];
			sum = 0.0f;
			for(k = 0; k < nused; k++){
				wt[k] = fastexpf(wt[k] - maxv);
				sum += wt[k];
			}
			if(sum > 0.0f){
				float invsum = 1.0f / sum;
				for(k = 0; k < nused; k++)
					wt[k] *= invsum;
			}
		} else {
			maxv = logits[0];
			for(e = 1; e < nexp; e++)
				if(logits[e] > maxv)
					maxv = logits[e];
			sum = 0.0f;
			for(e = 0; e < nexp; e++){
				logits[e] = fastexpf(logits[e] - maxv);
				sum += logits[e];
			}
			for(k = 0; k < nused; k++){
				best = 0;
				bestv = -1.0f;
				for(e = 0; e < nexp; e++){
					if(logits[e] > bestv){
						bestv = logits[e];
						best = e;
					}
				}
				idx[k] = best;
				wt[k] = bestv / sum;
				logits[best] = -1.0f;
			}
		}
	}
}

static void
moeroutergroup(void)
{
	AI *ai = pool.session->ai;
	AIRunState *st = &pool.session->state;
	int t, cnt, k, nused = (int)ai->nexperts_used;
	int u, nu = 0, expert, j;

	cnt = st->moe_batch_cnt;
	if(cnt <= 0)
		cnt = 1;
	for(t = 0; t < cnt; t++){
		for(k = 0; k < nused; k++){
			expert = st->moe_idx[t * nused + k];
			for(u = 0; u < nu; u++){
				if(st->moe_uexp[u] == expert)
					break;
			}
			if(u == nu){
				st->moe_uexp[nu] = expert;
				st->moe_ucnt[nu] = 0;
				nu++;
			}
			j = st->moe_ucnt[u]++;
			st->moe_utok[u * MOE_CHUNK + j] = (u16int)t;
			st->moe_uslot[u * MOE_CHUNK + j] = (uchar)k;
		}
	}
	st->moe_nu = nu;
}

static void
moerouterreduction(void)
{
	moeroutertopk(0, 1);
	moeroutergroup();
}

static uchar*
moerouterstep(AISession *s, LayerWeights *lw, int boff, int cnt, int useq8, int uselut, int w13kind, int nblocks, int bstride,
	uchar *localq8, V3ActLut *locallut, uchar **xblutout, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = ai->dmodel;
	int nexp = (int)ai->nexperts;
	int t;
	float *xs[MOE_CHUNK], *outs[MOE_CHUNK];
	Tensor gate_slice;
	uchar *xbq8, *xblut;
	uvlong t0, t1;

	if(b->gate1 > b->gate0){
		gate_slice = tensorshard(&lw->gate, tid, b->gate0, b->gate1);
		for(t = 0; t < cnt; t++){
			xs[t] = (float*)st->xb.data + ((vlong)(boff + t) * dim);
			outs[t] = (float*)st->moe_logits.data + ((vlong)t * nexp) + b->gate0;
		}
		cycles(&t0);
		gemmbatch(outs, &gate_slice, xs, cnt);
		cycles(&t1);
		pool.metrics[tid].cyclesrouter += (t1 - t0);
	}

	xbq8 = align64(localq8);
	xblut = (uchar*)locallut;
	if(cnt == 1){
		barriersync(tid, nactive, localsense, moerouterreduction, &pool.metrics[tid].syncrouter);
		if(useq8)
			quantizeact(w13kind, xbq8, (float*)st->xb.data + ((vlong)boff * dim), nblocks);
		if(uselut)
			buildactlut2d5h(xblut, (float*)st->xb.data + ((vlong)boff * dim), (int)dim);
	} else {
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncrouter);
		moeroutertopk(tid, nactive);
		if(useq8){
			xbq8 = align64(st->xbq8);
			for(t = tid; t < cnt; t += nactive)
				quantizeact(w13kind, xbq8 + (vlong)t * bstride, (float*)st->xb.data + ((vlong)(boff + t) * dim), nblocks);
		}
		if(uselut){
			xblut = align64(st->xblut);
			for(t = tid; t < cnt; t += nactive)
				buildactlut2d5h(xblut + (vlong)t * sizeof(V3ActLut), (float*)st->xb.data + ((vlong)(boff + t) * dim), (int)dim);
		}
		barriersync(tid, nactive, localsense, moeroutergroup, &pool.metrics[tid].syncrouter);
	}
	*xblutout = xblut;
	return xbq8;
}

static void
moew13step(AISession *s, LayerWeights *lw, int boff, int cnt, int nu, int useq8, int uselut, int w13kind,
	int bstride, uchar *xbq8, uchar *xblut, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = ai->dmodel, moedim = ai->moe_dff;
	int nused = (int)ai->nexperts_used;
	int *uexp = st->moe_uexp, *ucnt = st->moe_ucnt;
	u16int *utok = st->moe_utok;
	uchar *uslot = st->moe_uslot;
	float hb2loc[GEMM_CHUNK * 2 * 128];
	float *xs[MOE_CHUNK], *outs[MOE_CHUNK], *uouts[MOE_CHUNK];
	void *xq8s[MOE_CHUNK], *luts[MOE_CHUNK];
	int r0, r1, nrows, off, sub, t, j, u, k, expert, ecnt;
	Tensor w1_slice, w3_slice, hb_sub, hb2_sub, xb_sub, sg_out;
	float sg;
	uvlong t0, t1;

	/*
	 * Static per-thread row-slice partitioning over per-thread weight slabs:
	 * each worker reads only its own contiguous 2 MiB-aligned slab.
	 */
	if(lw->sharedw1.data != nil && lw->sharedw1.gpuid == 0 && b->sharedr1 > b->sharedr0){
		Tensor sw1s = tensorshard(&lw->sharedw1, tid, b->sharedr0, b->sharedr1);
		Tensor sw3s = tensorshard(&lw->sharedw3, tid, b->sharedr0, b->sharedr1);
		for(r0 = b->sharedr0; r0 < b->sharedr1; r0 += 128){
			r1 = r0 + 128;
			if(r1 > b->sharedr1) r1 = b->sharedr1;
			nrows = r1 - r0;
			w1_slice = tensorslicerows(&sw1s, r0 - b->sharedr0, r1 - b->sharedr0);
			w3_slice = tensorslicerows(&sw3s, r0 - b->sharedr0, r1 - b->sharedr0);
			for(off = 0; off < cnt; off += GEMM_CHUNK){
				sub = cnt - off;
				if(sub > GEMM_CHUNK) sub = GEMM_CHUNK;
				for(t = 0; t < sub; t++){
					xs[t] = (float*)st->xb.data + ((vlong)(boff + off + t) * dim);
					outs[t] = hb2loc + t * 2 * 128;
					uouts[t] = outs[t] + nrows;
					if(useq8)
						xq8s[t] = xbq8 + (vlong)(off + t) * bstride;
					if(uselut)
						luts[t] = xblut + (vlong)(off + t) * sizeof(V3ActLut);
				}
				cycles(&t0);
				moegemvpair(&w1_slice, &w3_slice, outs, uouts, xs, xq8s, luts, sub, useq8, uselut, w13kind);
				cycles(&t1);
				pool.metrics[tid].cyclesswiglu += (t1 - t0);

				for(t = 0; t < sub; t++){
					hb2_sub = tensorvec(outs[t], F32, 2 * nrows);
					hb_sub  = tensorvec((float*)st->hb.data + ((vlong)(boff + off + t) * st->hb.cols) + r0, F32, nrows);
					cycles(&t0);
					swiglu(&hb_sub, &hb2_sub);
					cycles(&t1);
					pool.metrics[tid].cyclesact += (t1 - t0);
				}
			}
		}
	}

	if(b->moeffnr1 > b->moeffnr0){
		for(u = 0; u < nu; u++){
			Tensor ew1s, ew3s;
			expert = uexp[u];
			ecnt = ucnt[u];
			ew1s = tensorshard(&lw->ew1[expert], tid, b->moeffnr0, b->moeffnr1);
			ew3s = tensorshard(&lw->ew3[expert], tid, b->moeffnr0, b->moeffnr1);
			for(r0 = b->moeffnr0; r0 < b->moeffnr1; r0 += 128){
				r1 = r0 + 128;
				if(r1 > b->moeffnr1) r1 = b->moeffnr1;
				nrows = r1 - r0;
				w1_slice = tensorslicerows(&ew1s, r0 - b->moeffnr0, r1 - b->moeffnr0);
				w3_slice = tensorslicerows(&ew3s, r0 - b->moeffnr0, r1 - b->moeffnr0);
				for(off = 0; off < ecnt; off += GEMM_CHUNK){
					sub = ecnt - off;
					if(sub > GEMM_CHUNK) sub = GEMM_CHUNK;
					for(j = 0; j < sub; j++){
						t = utok[u * MOE_CHUNK + off + j];
						xs[j] = (float*)st->xb.data + ((vlong)(boff + t) * dim);
						outs[j] = hb2loc + j * 2 * 128;
						uouts[j] = outs[j] + nrows;
						if(useq8)
							xq8s[j] = xbq8 + (vlong)t * bstride;
						if(uselut)
							luts[j] = xblut + (vlong)t * sizeof(V3ActLut);
					}
					cycles(&t0);
					moegemvpair(&w1_slice, &w3_slice, outs, uouts, xs, xq8s, luts, sub, useq8, uselut, w13kind);
					cycles(&t1);
					pool.metrics[tid].cyclesswiglu += (t1 - t0);

					for(j = 0; j < sub; j++){
						t = utok[u * MOE_CHUNK + off + j];
						k = uslot[u * MOE_CHUNK + off + j];
						hb2_sub = tensorvec(outs[j], F32, 2 * nrows);
						hb_sub  = tensorvec((float*)st->moe_hb.data + ((vlong)(t * nused + k) * moedim) + r0, F32, nrows);
						cycles(&t0);
						swiglu(&hb_sub, &hb2_sub);
						cycles(&t1);
						pool.metrics[tid].cyclesact += (t1 - t0);
					}
				}
			}
		}
	}

	if(tid == 0 && lw->shared_w2.data != nil){
		for(t = 0; t < cnt; t++){
			sg = 1.0f;
			if(lw->shared_gate.data != nil){
				xb_sub = tensorvec((float*)st->xb.data + ((vlong)(boff + t) * dim), F32, dim);
				sg_out = tensorvec(&sg, F32, 1);
				gemv(&sg_out, &lw->shared_gate, &xb_sub);
				sg = 1.0f / (1.0f + (float)exp(-(double)sg));
			}
			st->shared_gate_val[t] = sg;
		}
	}

	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncswiglu);
}

static void
moew2step(AISession *s, LayerWeights *lw, int boff, int cnt, int nu,
	uchar *xbq8, int gpumode, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = ai->dmodel, moedim = ai->moe_dff;
	int nused = (int)ai->nexperts_used;
	int *uexp = st->moe_uexp, *ucnt = st->moe_ucnt;
	u16int *utok = st->moe_utok;
	uchar *uslot = st->moe_uslot;
	float outloc[GEMM_CHUNK * 128];
	float *xs[MOE_CHUNK], *outs[MOE_CHUNK], *xp;
	float *dstbase = gpumode ? (float*)st->xb2.data : (float*)st->x.data;
	void *xq8s[MOE_CHUNK];
	uchar localw2q8[128 * sizeof(V3XAct) + 64], *w2q8;
	int w2kind = (nu > 0) ? lw->ew2[uexp[0]].kind : F32;
	int usew2lut = (nu > 0 && kernels.avx2 && !kernels.avx512vnni && w2kind == D2_5H_K64 && (moedim & 63) == 0 && moedim <= 2048);
	int n2b = 0, b2s = 0, sn2b = 0, sb2s = 0;
	int usew2q8 = (nu > 0 && !usew2lut && useq8kind(w2kind) && q8actcfg(w2kind, moedim, &n2b, &b2s));
	int sw2kind = (lw->shared_w2.data != nil) ? lw->shared_w2.kind : F32;
	int gpushared = (lw->sharedw1.gpuid > 0 && lw->sharedw3.gpuid > 0 && lw->shared_w2.gpuid > 0);
	int usesw2q8 = (!gpushared && lw->shared_w2.data != nil && useq8kind(sw2kind) &&
		q8actcfg(sw2kind, lw->shared_w2.cols, &sn2b, &sb2s));
	int r0, r1, nrows, off, sub, u, j, t, k, expert, ecnt;
	vlong w2lstride = (272 + (moedim >> 1) * 16 + 63) & ~63LL;
	uchar *w2lut = align64(st->w2lut);
	Tensor w2_slice;
	uvlong t0, t1;

	if(usew2lut){
		int slot, totslots = cnt * nused;
		for(slot = tid; slot < totslots; slot += nactive)
			buildactlut2d5h(w2lut + (vlong)slot * w2lstride, (float*)st->moe_hb.data + ((vlong)slot * moedim), (int)moedim);
		if(usesw2q8){
			if(cnt == 1)
				quantizeact(sw2kind, xbq8, (float*)st->hb.data + ((vlong)boff * st->hb.cols), sn2b);
			else {
				for(t = tid; t < cnt; t += nactive)
					quantizeact(sw2kind, xbq8 + (vlong)t * sb2s, (float*)st->hb.data + ((vlong)(boff + t) * st->hb.cols), sn2b);
			}
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncswiglu);
		w2q8 = nil;
	} else if(cnt == 1 && (!usew2q8 || nused * b2s <= (int)(128 * sizeof(V3XAct))) &&
	   (!usesw2q8 || sb2s <= (int)(128 * sizeof(V3XAct)))){
		w2q8 = align64(localw2q8);
		if(usew2q8){
			for(k = 0; k < nused; k++)
				quantizeact(w2kind, w2q8 + (vlong)k * b2s, (float*)st->moe_hb.data + ((vlong)k * moedim), n2b);
		}
		if(usesw2q8)
			quantizeact(sw2kind, xbq8, (float*)st->hb.data + ((vlong)boff * st->hb.cols), sn2b);
	} else {
		w2q8 = align64(st->w2q8);
		if(usew2q8){
			int slot, totslots = cnt * nused;
			for(slot = tid; slot < totslots; slot += nactive)
				quantizeact(w2kind, w2q8 + (vlong)slot * b2s, (float*)st->moe_hb.data + ((vlong)slot * moedim), n2b);
		}
		if(usesw2q8){
			for(t = tid; t < cnt; t += nactive)
				quantizeact(sw2kind, xbq8 + (vlong)t * sb2s, (float*)st->hb.data + ((vlong)(boff + t) * st->hb.cols), sn2b);
		}
		if(usew2q8 || usesw2q8)
			barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncswiglu);
	}

	if(gpumode && b->r1 > b->r0){
		for(t = 0; t < cnt; t++)
			memset(dstbase + ((vlong)(boff + t) * dim) + b->r0, 0, (ulong)(b->r1 - b->r0) * sizeof(float));
	}

	/*
	 * Static per-thread row slice [b->r0, b->r1) over per-thread weight slabs:
	 * writes directly into disjoint rows of dstbase without a reduction buffer.
	 */
	for(r0 = b->r0; r0 < b->r1; r0 += 128){
		r1 = r0 + 128;
		if(r1 > b->r1) r1 = b->r1;
		nrows = r1 - r0;

		for(u = 0; u < nu; u++){
			Tensor ew2s;
			expert = uexp[u];
			ecnt = ucnt[u];
			ew2s = tensorshard(&lw->ew2[expert], tid, b->r0, b->r1);
			w2_slice = tensorslicerows(&ew2s, r0 - b->r0, r1 - b->r0);
			for(off = 0; off < ecnt; off += GEMM_CHUNK){
				sub = ecnt - off;
				if(sub > GEMM_CHUNK) sub = GEMM_CHUNK;
				for(j = 0; j < sub; j++){
					t = utok[u * MOE_CHUNK + off + j];
					k = uslot[u * MOE_CHUNK + off + j];
					xs[j] = (float*)st->moe_hb.data + ((vlong)(t * nused + k) * moedim);
					outs[j] = outloc + j * 128;
					xq8s[j] = usew2lut ? (void*)(w2lut + (vlong)(t * nused + k) * w2lstride) : (void*)(w2q8 + (vlong)(t * nused + k) * b2s);
				}
				cycles(&t0);
				if(usew2lut && lw->ew2[expert].kind == D2_5H_K64)
					gemmbatchlut(outs, &w2_slice, xq8s, sub);
				else if(usew2q8 && lw->ew2[expert].kind == w2kind)
					gemmbatchq8(outs, &w2_slice, xq8s, sub);
				else
					gemmbatch(outs, &w2_slice, xs, sub);
				cycles(&t1);
				pool.metrics[tid].cyclesw2 += (t1 - t0);

				cycles(&t0);
				for(j = 0; j < sub; j++){
					t = utok[u * MOE_CHUNK + off + j];
					k = uslot[u * MOE_CHUNK + off + j];
					xp = dstbase + ((vlong)(boff + t) * dim) + r0;
					vecaddscaled(xp, outs[j], nrows, st->moe_w[t * nused + k]);
				}
				cycles(&t1);
				pool.metrics[tid].cyclesres += (t1 - t0);
			}
		}

		if(!gpushared && lw->shared_w2.data != nil){
			Tensor sw2s = tensorshard(&lw->shared_w2, tid, b->r0, b->r1);
			w2_slice = tensorslicerows(&sw2s, r0 - b->r0, r1 - b->r0);
			for(off = 0; off < cnt; off += GEMM_CHUNK){
				sub = cnt - off;
				if(sub > GEMM_CHUNK) sub = GEMM_CHUNK;
				for(t = 0; t < sub; t++){
					xs[t] = (float*)st->hb.data + ((vlong)(boff + off + t) * st->hb.cols);
					outs[t] = outloc + t * 128;
					xq8s[t] = xbq8 + (vlong)(off + t) * sb2s;
				}
				cycles(&t0);
				if(usesw2q8)
					gemmbatchq8(outs, &w2_slice, xq8s, sub);
				else
					gemmbatch(outs, &w2_slice, xs, sub);
				cycles(&t1);
				pool.metrics[tid].cyclesw2 += (t1 - t0);

				cycles(&t0);
				for(t = 0; t < sub; t++){
					xp = (float*)st->x.data + ((vlong)(boff + off + t) * dim) + r0;
					vecaddscaled(xp, outs[t], nrows, st->shared_gate_val[off + t]);
				}
				cycles(&t1);
				pool.metrics[tid].cyclesres += (t1 - t0);
			}
		}
	}
	if(!gpumode && gpushared && tid == 0)
		gpusharedfinish((float*)st->xb2.data, (int)dim, cnt);
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncffn);
	if(!gpumode && gpushared){
		if(b->r1 > b->r0){
			nrows = b->r1 - b->r0;
			for(t = 0; t < cnt; t++){
				xp = (float*)st->x.data + ((vlong)(boff + t) * dim) + b->r0;
				vecaddscaled(xp, (float*)st->xb2.data + (vlong)t * dim + b->r0, nrows, st->shared_gate_val[t]);
			}
		}
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncffn);
	}
}

static void
moeffnstep(AISession *s, LayerWeights *lw, int tid, int nactive, int *localsense)
{
	AI *ai;
	AIRunState *st;
	int boff, cnt, nu, useq8, uselut, nblocks, bstride, w13kind;
	vlong dim, w0 = 0, w1;
	uchar localq8[128 * sizeof(V3XAct) + 64], *xbq8, *xblut;
	V3ActLut locallut;

	assert(s != nil && lw != nil);
	assert(lw->gate.data != nil && lw->ew1 != nil && lw->ew3 != nil && lw->ew2 != nil);

	ai = s->ai;
	st = &s->state;
	dim = ai->dmodel;
	w13kind = lw->ew1[0].kind;
	useq8 = (useq8kind(w13kind) && q8actcfg(w13kind, dim, &nblocks, &bstride));
	uselut = (kernels.avx2 && !kernels.avx512vnni && w13kind == D2_5H_K64 && (dim & 63) == 0 && dim <= 4096);

	for(boff = 0; boff < pool.ntokens; boff += MOE_CHUNK){
		cnt = pool.ntokens - boff;
		if(cnt > MOE_CHUNK)
			cnt = MOE_CHUNK;

		if(tid == 0){
			w0 = nsec();
			st->moe_batch_cnt = cnt;
		}
		xbq8 = moerouterstep(s, lw, boff, cnt, useq8, uselut, w13kind, nblocks, bstride, localq8, &locallut, &xblut, tid, nactive, localsense);
		if(tid == 0){
			w1 = nsec();
			pool.wall.router += w1 - w0;
			pool.wall.bytes_router += tensorbytes(lw->gate.kind, lw->gate.rows, lw->gate.cols);
			w0 = w1;
		}

		nu = st->moe_nu;
		if(tid == 0 && lw->sharedw1.gpuid > 0 && lw->sharedw3.gpuid > 0 && lw->shared_w2.gpuid > 0){
			uchar *shq8 = xbq8;
			int shstr = bstride;
			if(!useq8){
				int snb = 0, sbs = 0, t;
				assert(q8actcfg(lw->sharedw1.kind, dim, &snb, &sbs));
				shq8 = (cnt == 1 && sbs <= (int)(128 * sizeof(V3XAct))) ? align64(localq8) : align64(st->xbq8);
				shstr = sbs;
				for(t = 0; t < cnt; t++)
					quantizeact(lw->sharedw1.kind, shq8 + (vlong)t * sbs, (float*)st->xb.data + (vlong)(boff + t) * dim, snb);
			}
			gpusharedstart(lw->sharedw1.gpuid, lw->sharedw3.gpuid, lw->shared_w2.gpuid, shq8, shstr, cnt);
		}
		moew13step(s, lw, boff, cnt, nu, useq8, uselut, w13kind, bstride, xbq8, xblut, tid, nactive, localsense);
		if(tid == 0){
			w1 = nsec();
			pool.wall.w13 += w1 - w0;
			pool.wall.bytes_w13 += (vlong)nu * (tensorbytes(lw->ew1[0].kind, lw->ew1[0].rows, lw->ew1[0].cols) + tensorbytes(lw->ew3[0].kind, lw->ew3[0].rows, lw->ew3[0].cols));
			if(lw->sharedw1.data != nil)
				pool.wall.bytes_w13 += tensorbytes(lw->sharedw1.kind, lw->sharedw1.rows, lw->sharedw1.cols) + tensorbytes(lw->sharedw3.kind, lw->sharedw3.rows, lw->sharedw3.cols);
			if(lw->shared_gate.data != nil)
				pool.wall.bytes_w13 += (vlong)cnt * tensorbytes(lw->shared_gate.kind, lw->shared_gate.rows, lw->shared_gate.cols);
			w0 = w1;
		}

		moew2step(s, lw, boff, cnt, nu, xbq8, 0, tid, nactive, localsense);

		if(tid == 0){
			pool.wall.w2 += nsec() - w0;
			pool.wall.bytes_w2 += (vlong)nu * tensorbytes(lw->ew2[0].kind, lw->ew2[0].rows, lw->ew2[0].cols);
			if(lw->shared_w2.data != nil)
				pool.wall.bytes_w2 += tensorbytes(lw->shared_w2.kind, lw->shared_w2.rows, lw->shared_w2.cols);
		}
	}
}

static void
ffnstep(AISession *s, LayerWeights *lw, int tid, int nactive, int *localsense)
{
	AI *ai;
	AIRunState *st;
	ThreadBounds *b;
	int t, nrows;
	vlong dim, hiddendim;
	Tensor w1_slice, w3_slice, w2_slice;
	Tensor g_sub, u_sub, hb_sub, hb2_sub, xb_sub, x_sub;
	uvlong t0, t1;
	vlong w0 = 0, w1;

	assert(s != nil && lw != nil);
	if(lw->is_moe){
		moeffnstep(s, lw, tid, nactive, localsense);
		return;
	}
	assert(lw->w1.data != nil && lw->w3.data != nil && lw->w2.data != nil);

	ai = s->ai;
	st = &s->state;
	b = &pool.bounds[tid];
	dim = ai->dmodel;
	hiddendim = ai->dff;

	w1_slice = tensorshard(&lw->w1, tid, b->ffnr0, b->ffnr1);
	w3_slice = tensorshard(&lw->w3, tid, b->ffnr0, b->ffnr1);
	w2_slice = tensorshard(&lw->w2, tid, b->r0, b->r1);

	if(tid == 0)
		w0 = nsec();

	/* 1. SwiGLU Gate/Up MatMul (W1, W3) + Activation */
	if(b->ffnr1 > b->ffnr0){
		nrows = b->ffnr1 - b->ffnr0;
		for(t = 0; t < pool.ntokens; t++){
			hb2_sub = tensorvec((float*)st->hb2.data + (t * 2 * hiddendim) + (2 * b->ffnr0), F32, 2 * nrows);
			g_sub   = tensorvec((float*)hb2_sub.data, F32, nrows);
			u_sub   = tensorvec((float*)hb2_sub.data + nrows, F32, nrows);
			xb_sub  = tensorvec((float*)st->xb.data + (t * dim), F32, dim);
			hb_sub  = tensorvec((float*)st->hb.data + (t * hiddendim) + b->ffnr0, F32, nrows);

			cycles(&t0);
			gemv(&g_sub, &w1_slice, &xb_sub);
			gemv(&u_sub, &w3_slice, &xb_sub);
			cycles(&t1);
			pool.metrics[tid].cyclesswiglu += (t1 - t0);

			cycles(&t0);
			swiglu(&hb_sub, &hb2_sub);
			cycles(&t1);
			pool.metrics[tid].cyclesact += (t1 - t0);
		}
	}

	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncswiglu);
	if(tid == 0){
		w1 = nsec();
		pool.wall.w13 += w1 - w0;
		pool.wall.bytes_w13 += (vlong)pool.ntokens * (tensorbytes(lw->w1.kind, lw->w1.rows, lw->w1.cols) + tensorbytes(lw->w3.kind, lw->w3.rows, lw->w3.cols));
		w0 = w1;
	}

	/* 2. Pure FFN Down MatMul (W2) */
	cycles(&t0);
	if(b->r1 > b->r0){
		for(t = 0; t < pool.ntokens; t++){
			xb_sub = tensorvec((float*)st->xb.data + (t * dim) + b->r0, F32, b->r1 - b->r0);
			hb_sub = tensorvec((float*)st->hb.data + (t * hiddendim), F32, hiddendim);

			gemv(&xb_sub, &w2_slice, &hb_sub);
		}
	}
	cycles(&t1);
	pool.metrics[tid].cyclesw2 += (t1 - t0);

	/* 3. Residual Vector Addition */
	cycles(&t0);
	if(b->r1 > b->r0){
		for(t = 0; t < pool.ntokens; t++){
			xb_sub = tensorvec((float*)st->xb.data + (t * dim) + b->r0, F32, b->r1 - b->r0);
			x_sub  = tensorvec((float*)st->x.data + (t * dim) + b->r0, F32, b->r1 - b->r0);
			vecadd(&x_sub, &xb_sub);
		}
	}
	cycles(&t1);
	pool.metrics[tid].cyclesres += (t1 - t0);

	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncffn);
	if(tid == 0){
		pool.wall.w2 += nsec() - w0;
		pool.wall.bytes_w2 += (vlong)pool.ntokens * tensorbytes(lw->w2.kind, lw->w2.rows, lw->w2.cols);
	}
}

static void
gdnqknormdecay(float *qh, float *khv, float *qraw, float *kraw, vlong dk, float qscale,
	float bval, float aval, float dtb, float alogv, float *betaout, float *decayout)
{
	float qss = 0.0f, kss = 0.0f, qinv, kinv, xa, sp, g;
	vlong i;

	for(i = 0; i < dk; i++){
		qss += qraw[i] * qraw[i];
		kss += kraw[i] * kraw[i];
	}
	qinv = (1.0f / (float)sqrt((double)(qss + 1e-6f))) * qscale;
	kinv = 1.0f / (float)sqrt((double)(kss + 1e-6f));
	for(i = 0; i < dk; i++){
		qh[i] = qraw[i] * qinv;
		khv[i] = kraw[i] * kinv;
	}
	*betaout = fastsigmoidf(bval);
	xa = aval + dtb;
	sp = (xa > 20.0f) ? xa : (xa < -80.0f) ? 0.0f : (float)log((double)(1.0f + fastexpf(xa)));
	g = -fastexpf(alogv) * sp;
	*decayout = (g < -80.0f) ? 0.0f : fastexpf(g);
}

static void
gdngatednorm(float *yh, float *zh, float *gnorm, vlong dv, float eps)
{
	float oss, oscale;
	float swbuf[512];
	Tensor yt, nt, swin;

	yt = tensorvec(yh, F32, (int)dv);
	nt = tensorvec(gnorm, F32, (int)dv);
	oss = vecsumsq(&yt);
	oscale = 1.0f / (float)sqrt((double)(oss / (float)dv + eps));
	rmsnorm(&yt, &yt, &nt, oscale);
	memmove(swbuf, zh, (ulong)dv * sizeof(float));
	memmove(swbuf + dv, yh, (ulong)dv * sizeof(float));
	swin = tensorvec(swbuf, F32, (int)(2 * dv));
	swiglu(&yt, &swin);
}

static void
gdnproj(AISession *s, LayerWeights *lw, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	vlong dim = ai->dmodel;
	int convdim = ai->linear_conv_dim, valdim = ai->linear_val_dim, nvheads = ai->linear_nvheads;
	int useq8, nblocks, qkind;
	Tensor wslice;
	uchar localq8[128 * sizeof(V3XAct) + 64];
	void *xq8s[MOE_CHUNK];
	uvlong t0, t1;

	cycles(&t0);
	qkind = lw->in_proj_qkv.kind;
	useq8 = prepq8act(qkind, (float*)st->xb.data, dim, localq8, st->xbq8, xq8s, &nblocks,
		tid, nactive, localsense, &pool.metrics[tid].syncgdnproj);
	if(lw->in_proj_qkv.gpuid > 0 && lw->in_proj_z.gpuid > 0 && useq8){
		if(tid == 0){
			int xstride = (pool.ntokens > 1) ? (int)((uchar*)xq8s[1] - (uchar*)xq8s[0]) : 0;
			gpugemv2((float*)st->gdn_qkv.data, convdim, lw->in_proj_qkv.gpuid,
				(float*)st->gdn_z.data, valdim, lw->in_proj_z.gpuid,
				xq8s[0], xstride, pool.ntokens);
		}
	} else {
		if(b->gdn_qkv1 > b->gdn_qkv0){
			wslice = tensorshard(&lw->in_proj_qkv, tid, b->gdn_qkv0, b->gdn_qkv1);
			matmuldispatch(&wslice, &st->gdn_qkv, b->gdn_qkv0, convdim, &st->xb, dim, useq8, qkind, xq8s);
		}
		if(b->gdn_z1 > b->gdn_z0){
			wslice = tensorshard(&lw->in_proj_z, tid, b->gdn_z0, b->gdn_z1);
			matmuldispatch(&wslice, &st->gdn_z, b->gdn_z0, valdim, &st->xb, dim, useq8, qkind, xq8s);
		}
	}
	if(b->gdn_h1 > b->gdn_h0){
		wslice = tensorslicerows(&lw->in_proj_b, b->gdn_h0, b->gdn_h1);
		matmuldispatch(&wslice, &st->gdn_b, b->gdn_h0, nvheads, &st->xb, dim, 0, 0, nil);
		wslice = tensorslicerows(&lw->in_proj_a, b->gdn_h0, b->gdn_h1);
		matmuldispatch(&wslice, &st->gdn_a, b->gdn_h0, nvheads, &st->xb, dim, 0, 0, nil);
	}
	cycles(&t1);
	pool.metrics[tid].cyclesgdnproj += (t1 - t0);

	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgdnproj);
}

static void
gdnconvstep(AISession *s, LayerWeights *lw, int lidx, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	int convdim = ai->linear_conv_dim, K = ai->linear_kernel, t, kk;
	float *cs, *cw, *qkv;
	uvlong t0, t1;

	cycles(&t0);
	if(b->gdn_conv_r1 > b->gdn_conv_r0){
		cs = (float*)st->gdn_conv.data + (vlong)lidx * convdim * (K - 1);
		cw = (float*)lw->conv1d_w.data;
		for(t = 0; t < pool.ntokens; t++){
			qkv = (float*)st->gdn_qkv.data + (vlong)t * convdim;
			gdnconv(qkv, cs, cw, convdim, b->gdn_conv_r0, b->gdn_conv_r1, K);
			if(pool.verify_mode && t < pool.ntokens - 1 && s->gdn_conv_bak != nil){
				vlong ctot = (vlong)st->gdn_conv.rows * st->gdn_conv.cols;
				vlong rlen = b->gdn_conv_r1 - b->gdn_conv_r0;
				float *dst = s->gdn_conv_bak + (vlong)t * ctot + (vlong)lidx * convdim * (K - 1);
				for(kk = 0; kk < K - 1; kk++)
					memmove(dst + (vlong)kk * convdim + b->gdn_conv_r0, cs + (vlong)kk * convdim + b->gdn_conv_r0, (ulong)rlen * sizeof(float));
			}
		}
	}
	cycles(&t1);
	pool.metrics[tid].cyclesgdnconv += (t1 - t0);

	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgdnconv);
}

static void
gdnrecstep(AISession *s, LayerWeights *lw, int lidx, int fuseyq8, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	ThreadBounds *b = &pool.bounds[tid];
	int convdim = ai->linear_conv_dim, valdim = ai->linear_val_dim;
	int keydim = (convdim - valdim) / 2, nvheads = ai->linear_nvheads;
	int dv = ai->linear_d_v, dk = dv, nkheads = keydim / dk, r = nvheads / nkheads;
	float qh[256], khv[256];
	float *dtbias = (float*)lw->dt_bias.data;
	float *alog = (float*)lw->A_log.data;
	float *gnorm = (float*)lw->lin_norm.data;
	float qscale = 1.0f / (float)sqrt((double)dk);
	float *qkv, *z, *bp, *ap, *yp, *S, beta, decay;
	int t, h, kh;
	uvlong t0, t1;

	assert(dk <= 256 && dv <= 256);
	cycles(&t0);

	if(dv >= 32 && (dv & 31) == 0){
		/*
		 * Store each head's state as (dv/32) contiguous [dk][32] panels (16 KiB each)
		 * and assign a static contiguous panel slice [idx0, idx1) per thread.
		 * Static ownership keeps each thread's panels L2/L3-resident, avoids Plan 9
		 * per-CPU BSEG page-fault contention on gdn_state and gdn_state_bak, and
		 * matches warmupstate() page ownership.
		 */
		int nchunks = dv >> 5;
		int tot = nvheads * nchunks;
		int idx, idx0, idx1, c;
		vlong j0, paneloff, panelsz = (vlong)dk * 32;

		idx0 = (tid * tot) / nactive;
		idx1 = ((tid + 1) * tot) / nactive;

		for(idx = idx0; idx < idx1; idx++){
			h = idx / nchunks;
			c = idx % nchunks;
			j0 = (vlong)c << 5;
			kh = h / r;
			paneloff = ((vlong)lidx * tot + idx) * panelsz;
			S = (float*)st->gdn_state.data + paneloff;

			for(t = 0; t < pool.ntokens; t++){
				qkv = (float*)st->gdn_qkv.data + (vlong)t * convdim;
				bp = (float*)st->gdn_b.data + (vlong)t * nvheads;
				ap = (float*)st->gdn_a.data + (vlong)t * nvheads;
				yp = (float*)st->gdn_y.data + (vlong)t * valdim;

				gdnqknormdecay(qh, khv, qkv + kh * dk, qkv + keydim + kh * dk, dk, qscale,
					bp[h], ap[h], dtbias[h], alog[h], &beta, &decay);
				gdnchunk(S, qh, khv, qkv + 2 * keydim + h * dv, yp + h * dv, dk, dv, j0, decay, beta);
				if(pool.verify_mode && t < pool.ntokens - 1 && s->gdn_state_bak != nil){
					vlong stot = (vlong)st->gdn_state.rows * st->gdn_state.cols;
					copynt(s->gdn_state_bak + (vlong)t * stot + paneloff, S, (int)(panelsz * sizeof(float)));
				}
			}
		}

		cycles(&t1);
		pool.metrics[tid].cyclesgdnrec += (t1 - t0);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgdnrec);

		/*
		 * Final per-head gated RMSNorm: y = y * oscale * gnorm * silu(z).
		 * When out_proj is K32 and 4 heads == 1 superblock (dv == 128), fuse
		 * per-superblock K32 activation quantization right here before syncgdnrec
		 * so out_proj skips 12x redundant RHT32 quantization of valdim=4096.
		 */
		cycles(&t0);
		if(fuseyq8){
			int nsb = nvheads >> 2;
			int totu = pool.ntokens * nsb;
			int u, sb, hh;
			uchar *yq8 = align64(st->gdn_yq8);
			for(u = tid; u < totu; u += nactive){
				t = u / nsb;
				sb = u % nsb;
				z = (float*)st->gdn_z.data + (vlong)t * valdim;
				yp = (float*)st->gdn_y.data + (vlong)t * valdim;
				for(hh = 0; hh < 4; hh++){
					h = sb * 4 + hh;
					gdngatednorm(yp + h * dv, z + h * dv, gnorm, dv, ai->rmsnormε);
				}
				quantizeact(lw->out_proj.kind, yq8 + ((vlong)t * nsb * 4 + sb * 4) * sizeof(V3XAct), yp + (vlong)sb * 512, 512);
			}
		} else {
			for(h = b->gdn_h0; h < b->gdn_h1; h++){
				for(t = 0; t < pool.ntokens; t++){
					z = (float*)st->gdn_z.data + (vlong)t * valdim;
					yp = (float*)st->gdn_y.data + (vlong)t * valdim;
					gdngatednorm(yp + h * dv, z + h * dv, gnorm, dv, ai->rmsnormε);
				}
			}
		}
		cycles(&t1);
		pool.metrics[tid].cyclesgdnrec += (t1 - t0);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgdnrec);
	} else {
		for(h = b->gdn_h0; h < b->gdn_h1; h++){
			kh = h / r;
			S = (float*)st->gdn_state.data + ((vlong)lidx * nvheads + h) * dk * dv;
			for(t = 0; t < pool.ntokens; t++){
				qkv = (float*)st->gdn_qkv.data + (vlong)t * convdim;
				z = (float*)st->gdn_z.data + (vlong)t * valdim;
				bp = (float*)st->gdn_b.data + (vlong)t * nvheads;
				ap = (float*)st->gdn_a.data + (vlong)t * nvheads;
				yp = (float*)st->gdn_y.data + (vlong)t * valdim;

				gdnqknormdecay(qh, khv, qkv + kh * dk, qkv + keydim + kh * dk, dk, qscale,
					bp[h], ap[h], dtbias[h], alog[h], &beta, &decay);
				gdnhead(S, qh, khv, qkv + 2 * keydim + h * dv, z + h * dv, gnorm, yp + h * dv,
					dk, dv, decay, beta, ai->rmsnormε);
				if(pool.verify_mode && t < pool.ntokens - 1 && s->gdn_state_bak != nil){
					vlong stot = (vlong)st->gdn_state.rows * st->gdn_state.cols;
					float *dst = s->gdn_state_bak + (vlong)t * stot + ((vlong)lidx * nvheads + h) * dk * dv;
					memmove(dst, S, (ulong)(dk * dv * sizeof(float)));
				}
			}
		}

		cycles(&t1);
		pool.metrics[tid].cyclesgdnrec += (t1 - t0);
		barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgdnrec);
	}
}

static void
gdnout(AISession *s, LayerWeights *lw, int fuseyq8, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	int valdim = ai->linear_val_dim, nsb = ai->linear_nvheads >> 2, t;
	void *yq8s[MOE_CHUNK];

	if(fuseyq8){
		uchar *yq8 = align64(st->gdn_yq8);
		for(t = 0; t < pool.ntokens; t++)
			yq8s[t] = yq8 + (vlong)t * (nsb * 4) * sizeof(V3XAct);
	}
	outprojres(s, &lw->out_proj, &st->gdn_y, valdim, fuseyq8, lw->out_proj.kind, yq8s,
		&pool.metrics[tid].cyclesgdnout, tid, nactive, localsense);
}

static void
deltanetstep(AISession *s, LayerWeights *lw, int lidx, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	int convdim = ai->linear_conv_dim, nvheads = ai->linear_nvheads, dv = ai->linear_d_v, K = ai->linear_kernel;
	int nblocks = 0, bstride = 0;
	int fuseyq8 = (q8actcfg(lw->out_proj.kind, ai->linear_val_dim, &nblocks, &bstride) && st->gdn_yq8 != nil &&
		pool.ntokens >= 1 && pool.ntokens <= MOE_CHUNK &&
		dv == 128 && (nvheads & 3) == 0 && nactive > 1);
	vlong w0 = 0, w1;

	if(tid == 0)
		w0 = nsec();
	gdnproj(s, lw, tid, nactive, localsense);
	if(tid == 0){
		int nch = (pool.ntokens + GEMM_CHUNK - 1) / GEMM_CHUNK;
		w1 = nsec();
		pool.wall.gdn_proj += w1 - w0;
		pool.wall.bytes_gdn_proj += (vlong)nch * (
			tensorbytes(lw->in_proj_qkv.kind, lw->in_proj_qkv.rows, lw->in_proj_qkv.cols) +
			tensorbytes(lw->in_proj_z.kind, lw->in_proj_z.rows, lw->in_proj_z.cols) +
			tensorbytes(lw->in_proj_b.kind, lw->in_proj_b.rows, lw->in_proj_b.cols) +
			tensorbytes(lw->in_proj_a.kind, lw->in_proj_a.rows, lw->in_proj_a.cols));
		w0 = w1;
	}

	gdnconvstep(s, lw, lidx, tid, nactive, localsense);
	if(tid == 0){
		vlong cstate = (vlong)convdim * (K - 1) * sizeof(float);
		w1 = nsec();
		pool.wall.gdn_conv += w1 - w0;
		pool.wall.bytes_gdn_conv += (vlong)pool.ntokens * tensorbytes(lw->conv1d_w.kind, lw->conv1d_w.rows, lw->conv1d_w.cols);
		pool.wall.bytes_gdn_conv_state += (vlong)pool.ntokens * 2 * cstate;
		if(pool.verify_mode && pool.ntokens > 1 && s->gdn_conv_bak != nil)
			pool.wall.bytes_gdn_conv_state += (vlong)(pool.ntokens - 1) * cstate;
		w0 = w1;
	}

	gdnrecstep(s, lw, lidx, fuseyq8, tid, nactive, localsense);
	if(tid == 0){
		vlong sbytes = (vlong)nvheads * dv * dv * sizeof(float);
		vlong wbytes = tensorbytes(lw->dt_bias.kind, lw->dt_bias.rows, lw->dt_bias.cols) +
			tensorbytes(lw->A_log.kind, lw->A_log.rows, lw->A_log.cols) +
			tensorbytes(lw->lin_norm.kind, lw->lin_norm.rows, lw->lin_norm.cols);
		w1 = nsec();
		pool.wall.gdn_rec += w1 - w0;
		pool.wall.bytes_gdn_rec += (vlong)pool.ntokens * wbytes;
		pool.wall.bytes_gdn_rec_state += (vlong)pool.ntokens * 2 * sbytes;
		if(pool.verify_mode && pool.ntokens > 1 && s->gdn_state_bak != nil)
			pool.wall.bytes_gdn_rec_state += (vlong)(pool.ntokens - 1) * sbytes;
		w0 = w1;
	}

	gdnout(s, lw, fuseyq8, tid, nactive, localsense);
	if(tid == 0){
		int nch = (pool.ntokens + GEMM_CHUNK - 1) / GEMM_CHUNK;
		pool.wall.gdn_out += nsec() - w0;
		pool.wall.bytes_gdn_out += (vlong)nch * tensorbytes(lw->out_proj.kind, lw->out_proj.rows, lw->out_proj.cols);
	}
}

static int
gpulayerready(LayerWeights *lw)
{
	if(!lw->is_moe || lw->rmsattweight.gpuid <= 0 || lw->rmsffnweight.gpuid <= 0)
		return 0;
	if(lw->type == LAYER_LINEAR_ATTN){
		return (lw->in_proj_qkv.gpuid > 0 && lw->in_proj_z.gpuid > 0 &&
			lw->in_proj_a.gpuid > 0 && lw->in_proj_b.gpuid > 0 &&
			lw->conv1d_w.gpuid > 0 && lw->dt_bias.gpuid > 0 &&
			lw->A_log.gpuid > 0 && lw->lin_norm.gpuid > 0 &&
			lw->out_proj.gpuid > 0);
	}
	return (lw->wq.gpuid > 0 && lw->wk.gpuid > 0 && lw->wv.gpuid > 0 && lw->wo.gpuid > 0);
}

static void
gpulayerstep(AISession *s, LayerWeights *lw, int fidx, int lidx, int ismtp, int tid, int nactive, int *localsense)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	vlong dim = ai->dmodel;
	int cnt = pool.ntokens;
	int w13kind = lw->ew1[0].kind;
	int nblocks = 0, bstride = 0, useq8, uselut, nu, has_shared;
	uchar localq8[128 * sizeof(V3XAct) + 64], *xbq8, *xblut;
	V3ActLut locallut;
	vlong w0 = 0, w1;

	assert(cnt <= MOE_CHUNK);
	useq8 = (useq8kind(w13kind) && q8actcfg(w13kind, dim, &nblocks, &bstride));
	uselut = (kernels.avx2 && !kernels.avx512vnni && w13kind == D2_5H_K64 && (dim & 63) == 0 && dim <= 4096);
	if(!useq8)
		assert(q8actcfg(Q8_K64, dim, &nblocks, &bstride));
	xbq8 = align64(st->xbq8);
	has_shared = (lw->sharedw1.gpuid > 0 && lw->sharedw3.gpuid > 0 && lw->shared_w2.gpuid > 0);

	if(tid == 0){
		uvlong t0, t1;
		int nch = (cnt + 7) / 8;
		cycles(&t0);
		w0 = nsec();
		if(lw->type == LAYER_LINEAR_ATTN){
			vlong cstate, sbytes, auxbytes;
			gpugdnlayer(s->gpusessid, lidx, lw->rmsattweight.gpuid,
				lw->in_proj_qkv.gpuid, lw->in_proj_z.gpuid, lw->in_proj_a.gpuid, lw->in_proj_b.gpuid,
				lw->conv1d_w.gpuid, lw->dt_bias.gpuid, lw->A_log.gpuid, lw->lin_norm.gpuid, lw->out_proj.gpuid,
				lw->rmsffnweight.gpuid, lw->sharedw1.gpuid, lw->sharedw3.gpuid, lw->shared_w2.gpuid,
				(int)dim, (int)ai->linear_conv_dim, (int)ai->linear_val_dim, (int)ai->linear_nvheads,
				(int)ai->linear_d_v, (int)ai->linear_d_v, (int)ai->linear_kernel,
				ai->rmsnormε, cnt, pool.verify_mode, (float*)st->xb.data, xbq8, bstride);
			cycles(&t1);
			w1 = nsec();
			pool.metrics[0].cyclesgpu += (t1 - t0);
			pool.wall.gpugdn += w1 - w0;
			auxbytes = tensorbytes(lw->rmsattweight.kind, lw->rmsattweight.rows, lw->rmsattweight.cols) +
				tensorbytes(lw->rmsffnweight.kind, lw->rmsffnweight.rows, lw->rmsffnweight.cols) +
				tensorbytes(lw->in_proj_a.kind, lw->in_proj_a.rows, lw->in_proj_a.cols) +
				tensorbytes(lw->in_proj_b.kind, lw->in_proj_b.rows, lw->in_proj_b.cols) +
				tensorbytes(lw->conv1d_w.kind, lw->conv1d_w.rows, lw->conv1d_w.cols) +
				tensorbytes(lw->dt_bias.kind, lw->dt_bias.rows, lw->dt_bias.cols) +
				tensorbytes(lw->A_log.kind, lw->A_log.rows, lw->A_log.cols) +
				tensorbytes(lw->lin_norm.kind, lw->lin_norm.rows, lw->lin_norm.cols);
			pool.wall.bytesgpugdn += (vlong)nch * (
				tensorbytes(lw->in_proj_qkv.kind, lw->in_proj_qkv.rows, lw->in_proj_qkv.cols) +
				tensorbytes(lw->in_proj_z.kind, lw->in_proj_z.rows, lw->in_proj_z.cols) +
				tensorbytes(lw->out_proj.kind, lw->out_proj.rows, lw->out_proj.cols)) +
				(vlong)cnt * auxbytes;
			cstate = (vlong)(ai->linear_kernel - 1) * ai->linear_conv_dim * (vlong)sizeof(float);
			sbytes = (vlong)ai->linear_nvheads * ai->linear_d_v * ai->linear_d_v * (vlong)sizeof(float);
			pool.wall.bytesgpugdnstate += (vlong)cnt * 2 * (cstate + sbytes);
			if(pool.verify_mode)
				pool.wall.bytesgpugdnstate += 2 * (cstate + sbytes);
		} else {
			vlong auxbytes, kvbytes = 0;
			int t;
			gpuattnlayer(s->gpusessid, fidx, ismtp, lw->rmsattweight.gpuid,
				lw->wq.gpuid, lw->wk.gpuid, lw->wv.gpuid, lw->wo.gpuid,
				lw->q_norm.gpuid, lw->k_norm.gpuid, lw->bq.gpuid, lw->bk.gpuid, lw->bv.gpuid,
				ai->gpuropecos, ai->gpuropesin,
				lw->rmsffnweight.gpuid, lw->sharedw1.gpuid, lw->sharedw3.gpuid, lw->shared_w2.gpuid,
				(int)dim, (int)ai->nheads, (int)ai->nkvheads, (int)ai->dhead, (int)ai->ropedim,
				(int)ai->attn_output_gate, ai->rmsnormε, pool.startpos, cnt,
				(float*)st->xb.data, xbq8, bstride);
			cycles(&t1);
			w1 = nsec();
			pool.metrics[0].cyclesgpu += (t1 - t0);
			pool.wall.gpuattn += w1 - w0;
			auxbytes = tensorbytes(lw->rmsattweight.kind, lw->rmsattweight.rows, lw->rmsattweight.cols) +
				tensorbytes(lw->rmsffnweight.kind, lw->rmsffnweight.rows, lw->rmsffnweight.cols) +
				(vlong)ai->ropedim * (vlong)sizeof(float);
			if(lw->q_norm.gpuid > 0) auxbytes += tensorbytes(lw->q_norm.kind, lw->q_norm.rows, lw->q_norm.cols);
			if(lw->k_norm.gpuid > 0) auxbytes += tensorbytes(lw->k_norm.kind, lw->k_norm.rows, lw->k_norm.cols);
			if(lw->bq.gpuid > 0) auxbytes += tensorbytes(lw->bq.kind, lw->bq.rows, lw->bq.cols);
			if(lw->bk.gpuid > 0) auxbytes += tensorbytes(lw->bk.kind, lw->bk.rows, lw->bk.cols);
			if(lw->bv.gpuid > 0) auxbytes += tensorbytes(lw->bv.kind, lw->bv.rows, lw->bv.cols);
			pool.wall.bytesgpuattn += (vlong)nch * (
				tensorbytes(lw->wq.kind, lw->wq.rows, lw->wq.cols) +
				tensorbytes(lw->wk.kind, lw->wk.rows, lw->wk.cols) +
				tensorbytes(lw->wv.kind, lw->wv.rows, lw->wv.cols) +
				tensorbytes(lw->wo.kind, lw->wo.rows, lw->wo.cols)) +
				(vlong)cnt * auxbytes;
			for(t = 0; t < cnt; t++)
				kvbytes += (vlong)ai->nkvheads * (pool.startpos + t + 1) * ai->dhead * 2 * (vlong)sizeof(u16int);
			pool.wall.bytesgpukv += kvbytes;
		}
		if(has_shared){
			pool.wall.bytesgpushared += (vlong)nch * (
				tensorbytes(lw->sharedw1.kind, lw->sharedw1.rows, lw->sharedw1.cols) +
				tensorbytes(lw->sharedw3.kind, lw->sharedw3.rows, lw->sharedw3.cols) +
				tensorbytes(lw->shared_w2.kind, lw->shared_w2.rows, lw->shared_w2.cols));
		}
		st->moe_batch_cnt = cnt;
		w0 = w1;
	}
	barriersync(tid, nactive, localsense, nil, &pool.metrics[tid].syncgpu);

	moerouterstep(s, lw, 0, cnt, 0, uselut, w13kind, nblocks, bstride, localq8, &locallut, &xblut, tid, nactive, localsense);
	if(tid == 0){
		w1 = nsec();
		pool.wall.router += w1 - w0;
		pool.wall.bytes_router += tensorbytes(lw->gate.kind, lw->gate.rows, lw->gate.cols);
		if(lw->shared_gate.data != nil)
			pool.wall.bytes_router += (vlong)cnt * tensorbytes(lw->shared_gate.kind, lw->shared_gate.rows, lw->shared_gate.cols);
		w0 = w1;
	}

	nu = st->moe_nu;
	moew13step(s, lw, 0, cnt, nu, useq8, uselut, w13kind, bstride, xbq8, xblut, tid, nactive, localsense);
	if(tid == 0){
		w1 = nsec();
		pool.wall.w13 += w1 - w0;
		pool.wall.bytes_w13 += (vlong)nu * (tensorbytes(lw->ew1[0].kind, lw->ew1[0].rows, lw->ew1[0].cols) + tensorbytes(lw->ew3[0].kind, lw->ew3[0].rows, lw->ew3[0].cols));
		w0 = w1;
	}

	moew2step(s, lw, 0, cnt, nu, xbq8, 1, tid, nactive, localsense);
	if(tid == 0){
		gpumoecommit((float*)st->xb2.data, st->shared_gate_val, has_shared, (int)dim, cnt);
		pool.wall.w2 += nsec() - w0;
		pool.wall.bytes_w2 += (vlong)nu * tensorbytes(lw->ew2[0].kind, lw->ew2[0].rows, lw->ew2[0].cols);
	}
}

static void
layerstep(AISession *s, int layer, int tid, int nactive, int *localsense)
{
	AI *ai;
	LayerWeights *lw;
	vlong kvdim, loff;

	ai = s->ai;
	lw = &ai->layers[layer];
	kvdim = (vlong)ai->nkvheads * ai->dhead;

	normstep(&s->state.xb, &s->state.x, &lw->rmsattweight, pool.ntokens, tid, nactive, localsense);
	if(ai->layer_types[layer] == LAYER_LINEAR_ATTN){
		deltanetstep(s, lw, s->state.gdn_idx[layer], tid, nactive, localsense);
	} else {
		loff = (vlong)s->state.full_idx[layer] * ai->maxseq * kvdim;
		attnstep(s, lw, &s->kcache, &s->vcache, loff, tid, nactive, localsense);
	}
	normstep(&s->state.xb, &s->state.x, &lw->rmsffnweight, pool.ntokens, tid, nactive, localsense);
	ffnstep(s, lw, tid, nactive, localsense);
}

static void
mtpstep(int tid, int nactive)
{
	AISession *s;
	AI *ai;
	AIRunState *st;
	ThreadBounds *b;
	LayerWeights *lw;
	int l, t, localsense;
	vlong dim, kvdim, loff;
	Tensor h_in_t, x_last, xb_last, wslice, xsub, fc_vec;
	float *fc_t;
	vlong w0 = 0;

	s = pool.session;
	ai = s->ai;
	st = &s->state;
	b = &pool.bounds[tid];
	dim = ai->dmodel;
	kvdim = (vlong)ai->nkvheads * ai->dhead;
	localsense = pool.bar.releasesense;

	normstep(&st->xb, &st->x, &ai->mtp_pre_fc_norm_embed, pool.ntokens, tid, nactive, &localsense);
	h_in_t = tensorvec(pool.mtp_h_in, F32, dim);
	normstep(&st->xb2, &h_in_t, &ai->mtp_pre_fc_norm_hidden, pool.ntokens, tid, nactive, &localsense);

	if(b->r1 > b->r0){
		for(t = 0; t < pool.ntokens; t++){
			fc_t = s->mtp_fc_in + (vlong)t * 2 * dim;
			memmove(fc_t + b->r0, (float*)st->xb.data + (vlong)t * dim + b->r0, (ulong)(b->r1 - b->r0) * sizeof(float));
			memmove(fc_t + dim + b->r0, (float*)st->xb2.data + (vlong)t * dim + b->r0, (ulong)(b->r1 - b->r0) * sizeof(float));
		}
	}
	barriersync(tid, nactive, &localsense, nil, &pool.metrics[tid].syncnorm);

	if(tid == 0)
		w0 = nsec();
	if(ai->mtp_fc.gpuid > 0){
		if(tid == 0){
			uvlong t0, t1;
			int nblocks = 0, bstride = 0;
			uchar *fcq8;
			cycles(&t0);
			assert(q8actcfg(ai->mtp_fc.kind, 2 * dim, &nblocks, &bstride));
			fcq8 = malloc((ulong)((vlong)pool.ntokens * bstride + 64));
			if(fcq8 == nil)
				sysfatal("mtpstep: OOM fcq8");
			for(t = 0; t < pool.ntokens; t++)
				quantizeact(ai->mtp_fc.kind, align64(fcq8) + (vlong)t * bstride, s->mtp_fc_in + (vlong)t * 2 * dim, nblocks);
			gpugemv1((float*)st->x.data, dim, ai->mtp_fc.gpuid, align64(fcq8), bstride, pool.ntokens);
			free(fcq8);
			cycles(&t1);
			pool.metrics[0].cyclesgpu += (t1 - t0);
		}
		barriersync(tid, nactive, &localsense, nil, &pool.metrics[tid].syncgpu);
		if(tid == 0){
			pool.wall.gpumtpfc += nsec() - w0;
			pool.wall.bytesgpumtpfc += (vlong)((pool.ntokens + 3) / 4) * tensorbytes(ai->mtp_fc.kind, ai->mtp_fc.rows, ai->mtp_fc.cols);
		}
	} else {
		if(b->r1 > b->r0){
			wslice = tensorshard(&ai->mtp_fc, tid, b->r0, b->r1);
			for(t = 0; t < pool.ntokens; t++){
				xsub = tensorvec((float*)st->x.data + (vlong)t * dim + b->r0, F32, b->r1 - b->r0);
				fc_vec = tensorvec(s->mtp_fc_in + (vlong)t * 2 * dim, F32, 2 * dim);
				gemv(&xsub, &wslice, &fc_vec);
			}
		}
		barriersync(tid, nactive, &localsense, nil, &pool.metrics[tid].syncnorm);
		if(tid == 0){
			pool.wall.mtp_fc += nsec() - w0;
			pool.wall.bytes_mtp_fc += (vlong)pool.ntokens * tensorbytes(ai->mtp_fc.kind, ai->mtp_fc.rows, ai->mtp_fc.cols);
		}
	}

	if(s->gpusessid > 0 && ai->mtp_nlayers > 0 && ai->mtp_norm.gpuid > 0 && gpulayerready(&ai->mtp_layers[0])){
		if(tid == 0)
			gpuxupload((float*)st->x.data, (int)dim, pool.ntokens);
		for(l = 0; l < ai->mtp_nlayers; l++)
			gpulayerstep(s, &ai->mtp_layers[l], l, -1, 1, tid, nactive, &localsense);
		if(!pool.mtp_prefill){
			if(tid == 0){
				uvlong t0, t1;
				u32int pend = 0, sstart = 0;
				int split = draftvocabrange(ai, pool.draftvocab, 0, &pend, &sstart);
				cycles(&t0);
				w0 = nsec();
				if(pool.gpuargmax){
					if(split)
						gpufinalnormclsargmax(ai->mtp_norm.gpuid, ai->wcls.gpuid, (int)dim, (int)ai->nvocab, ai->rmsnormε,
							1, 0, (int)pend, (int)sstart, (int)ai->nvocab, pool.gpuwantp1, pool.mtp_h_out, pool.gpuargmaxout, &pool.gpup1out);
					else
						gpufinalnormclsargmax(ai->mtp_norm.gpuid, ai->wcls.gpuid, (int)dim, (int)ai->nvocab, ai->rmsnormε,
							1, 0, (int)ai->nvocab, 0, 0, pool.gpuwantp1, pool.mtp_h_out, pool.gpuargmaxout, &pool.gpup1out);
				} else if(split)
					gpufinalnormcls(ai->mtp_norm.gpuid, ai->wcls.gpuid, (int)dim, (int)ai->nvocab, ai->rmsnormε,
						1, 0, (int)pend, (int)sstart, (int)ai->nvocab, pool.mtp_h_out, (float*)st->logits.data);
				else
					gpufinalnormcls(ai->mtp_norm.gpuid, ai->wcls.gpuid, (int)dim, (int)ai->nvocab, ai->rmsnormε,
						1, 0, (int)ai->nvocab, 0, 0, pool.mtp_h_out, (float*)st->logits.data);
				cycles(&t1);
				pool.metrics[0].cyclesgpu += (t1 - t0);
				pool.wall.gpucls += nsec() - w0;
				pool.wall.bytesgpucls += tensorbytes(ai->wcls.kind, split ? ((int)pend + (int)(ai->nvocab - sstart)) : ai->wcls.rows, ai->wcls.cols) +
					tensorbytes(ai->mtp_norm.kind, ai->mtp_norm.rows, ai->mtp_norm.cols);
				pool.logitsout = (float*)st->logits.data;
			}
			barriersync(tid, nactive, &localsense, nil, &pool.metrics[tid].syncgpu);
		}
		pool.donegen[tid] = pool.taskgen;
		return;
	}

	for(l = 0; l < ai->mtp_nlayers; l++){
		lw = &ai->mtp_layers[l];
		loff = (vlong)l * ai->maxseq * kvdim;
		normstep(&st->xb, &st->x, &lw->rmsattweight, pool.ntokens, tid, nactive, &localsense);
		attnstep(s, lw, &s->mtp_kcache, &s->mtp_vcache, loff, tid, nactive, &localsense);
		normstep(&st->xb, &st->x, &lw->rmsffnweight, pool.ntokens, tid, nactive, &localsense);
		ffnstep(s, lw, tid, nactive, &localsense);
	}

	if(!pool.mtp_prefill){
		x_last = tensorvec((float*)st->x.data + ((vlong)(pool.ntokens - 1) * dim), F32, dim);
		xb_last = tensorvec(st->xb.data, F32, dim);
		normstep(&xb_last, &x_last, &ai->mtp_norm, 1, tid, nactive, &localsense);
		if(tid == 0 && pool.mtp_h_out != nil)
			memmove(pool.mtp_h_out, xb_last.data, (ulong)dim * sizeof(float));
		clsstep(s, (float*)st->logits.data, &xb_last, 1, tid, nactive, &localsense);
	}

	pool.donegen[tid] = pool.taskgen;
}

static void
touchrange(uchar *p, uchar *end)
{
	volatile uchar sink;

	if(p == nil || end <= p)
		return;
	for(; p < end; p += 4096)
		sink = *p;
	sink = *(end - 1);
	USED(sink);
}

static void
touchslice(Tensor *t, int r0, int r1)
{
	uchar *p, *end;
	int ngroups;

	if(t == nil || t->data == nil || r1 <= r0)
		return;
	p = (uchar*)tensorslicerows(t, r0, r1).data;
	end = (uchar*)tensorslicerows(t, r1, r1).data;
	touchrange(p, end);
	if(t->d != nil){
		v3geom(t->kind, t->rows, t->cols, nil, &ngroups, nil);
		touchrange((uchar*)(t->d + ((vlong)(r0 >> 4) * ngroups) * 16), (uchar*)(t->d + ((vlong)(r1 >> 4) * ngroups) * 16));
	}
}

static void
touchtensor(Tensor *t)
{
	if(t != nil && t->data != nil && t->shards == nil && t->rows > 0)
		touchslice(t, 0, t->rows);
}

static void
touchrows(Tensor *t, int maxrows)
{
	int r;

	if(t == nil || t->data == nil || t->rows <= 0)
		return;
	r = (t->rows < maxrows) ? t->rows : maxrows;
	touchslice(t, 0, r);
}

static void
warmupstate(AISession *s, ThreadBounds *b, int tid, int nactive)
{
	AI *ai = s->ai;
	AIRunState *st = &s->state;
	int ntouch = MTP_MAX_DRAFT + 1;
	int nbak, l, t;

	/*
	 * Adaptive MTP can grow k up to MTP_MAX_DRAFT mid-session; warm all
	 * backup slots whenever MTP is enabled so higher k never faults on the fly.
	 */
	nbak = (s->mtp_k > 0) ? MTP_MAX_DRAFT : 0;

	touchrows(&st->x, ntouch);
	touchrows(&st->xb, ntouch);
	touchrows(&st->xb2, ntouch);
	touchrows(&st->q, ntouch);
	touchrows(&st->k, ntouch);
	touchrows(&st->v, ntouch);
	touchrows(&st->qg, ntouch);
	touchrows(&st->hb, ntouch);
	touchrows(&st->hb2, ntouch);
	touchtensor(&st->logits);
	touchrows(&st->moe_logits, ntouch);
	touchrows(&st->moe_hb, ntouch);
	touchrows(&st->gdn_qkv, ntouch);
	touchrows(&st->gdn_z, ntouch);
	touchrows(&st->gdn_b, ntouch);
	touchrows(&st->gdn_a, ntouch);
	touchrows(&st->gdn_y, ntouch);

	if(st->attno != nil){
		vlong sz = (vlong)nactive * ntouch * ai->nheads * ai->dhead * sizeof(float);
		touchrange((uchar*)st->attno, (uchar*)st->attno + sz);
	}
	if(st->attnml != nil){
		vlong sz = (vlong)nactive * ntouch * ai->nheads * 2 * sizeof(float);
		touchrange((uchar*)st->attnml, (uchar*)st->attnml + sz);
	}
	if(st->gdn_yq8 != nil){
		vlong sz = (vlong)ntouch * ((ai->linear_val_dim + 127) / 128) * sizeof(V3XAct) + 64;
		touchrange(st->gdn_yq8, st->gdn_yq8 + sz);
	}
	if(st->xbq8 != nil){
		vlong qdim = (vlong)ai->nheads * ai->dhead;
		vlong maxcols = (ai->dmodel > qdim) ? ai->dmodel : qdim;
		vlong bstr;
		if(ai->linear_val_dim > maxcols) maxcols = ai->linear_val_dim;
		if(ai->shared_dff > maxcols) maxcols = ai->shared_dff;
		if(ai->moe_dff > maxcols) maxcols = ai->moe_dff;
		bstr = ((maxcols + 127) / 128 + 1) * (vlong)sizeof(V3XAct);
		touchrange(st->xbq8, st->xbq8 + (vlong)ntouch * bstr + 64);
	}
	if(s->verify_logits != nil && nbak > 0){
		vlong sz = (vlong)(nbak + 1) * ai->nvocab * sizeof(float);
		touchrange((uchar*)s->verify_logits, (uchar*)s->verify_logits + sz);
	}
	if(s->mtp_h != nil)
		touchrange((uchar*)s->mtp_h, (uchar*)s->mtp_h + (vlong)ai->dmodel * sizeof(float));
	if(s->mtp_fc_in != nil)
		touchrange((uchar*)s->mtp_fc_in, (uchar*)s->mtp_fc_in + (vlong)MTP_CHUNK * 2 * ai->dmodel * sizeof(float));

	if(st->gdn_state.data != nil){
		int nvheads = ai->linear_nvheads;
		int dv = ai->linear_d_v, dk = dv;
		vlong statesz = (vlong)st->gdn_state.rows * st->gdn_state.cols;
		vlong convsz = (vlong)st->gdn_conv.rows * st->gdn_conv.cols;

		/*
		 * Zero-fault backup slots on thread 0 so both Plan 9 and Linux back
		 * them with writable pages and thread 0 has PTEs for rollback memmove.
		 */
		if(tid == 0){
			if(s->gdn_state_bak != nil && nbak > 0)
				memset(s->gdn_state_bak, 0, (ulong)((vlong)nbak * statesz * sizeof(float)));
			if(s->gdn_conv_bak != nil && nbak > 0)
				memset(s->gdn_conv_bak, 0, (ulong)((vlong)nbak * convsz * sizeof(float)));
		}

		touchtensor(&st->gdn_conv);
		if(s->gdn_conv_bak != nil && nbak > 0)
			touchrange((uchar*)s->gdn_conv_bak, (uchar*)(s->gdn_conv_bak + (vlong)nbak * convsz));

		if(dv >= 32 && (dv & 31) == 0){
			int nchunks = dv >> 5;
			int tot = nvheads * nchunks;
			int idx0 = (tid * tot) / nactive;
			int idx1 = ((tid + 1) * tot) / nactive;
			vlong panelsz = (vlong)dk * 32;

			for(l = 0; l < st->nlinear; l++){
				vlong off0 = ((vlong)l * tot + idx0) * panelsz;
				vlong off1 = ((vlong)l * tot + idx1) * panelsz;
				touchrange((uchar*)((float*)st->gdn_state.data + off0),
					(uchar*)((float*)st->gdn_state.data + off1));
				if(s->gdn_state_bak != nil){
					for(t = 0; t < nbak; t++)
						touchrange((uchar*)(s->gdn_state_bak + (vlong)t * statesz + off0),
							(uchar*)(s->gdn_state_bak + (vlong)t * statesz + off1));
				}
			}
		} else if(b->gdn_h1 > b->gdn_h0){
			for(l = 0; l < st->nlinear; l++){
				vlong off0 = ((vlong)l * nvheads + b->gdn_h0) * dk * dv;
				vlong off1 = ((vlong)l * nvheads + b->gdn_h1) * dk * dv;
				touchrange((uchar*)((float*)st->gdn_state.data + off0),
					(uchar*)((float*)st->gdn_state.data + off1));
				if(s->gdn_state_bak != nil){
					for(t = 0; t < nbak; t++)
						touchrange((uchar*)(s->gdn_state_bak + (vlong)t * statesz + off0),
							(uchar*)(s->gdn_state_bak + (vlong)t * statesz + off1));
				}
			}
		}
	}
}

static volatile u32int warmturn;

static void
warmupstep(int tid)
{
	ThreadBounds *b;

	while(warmturn != (u32int)tid)
		sleep(1);

	b = &pool.bounds[tid];
	warmupstate(pool.session, b, tid, pool.nactive);
	warmturn = (u32int)(tid + 1);
}

void
aiwarmup(AISession *s)
{
	u32int targetgen;
	int i;

	if(s == nil || s->ai == nil || pool.nthreads <= 1)
		return;

	pool.session = s;
	pool.nactive = pool.nthreads;
	pool.taskmode = 2;
	warmturn = 0;
	poolsetgenerating(1);
	boundsinit(s, pool.nactive);
	targetgen = ++pool.taskgen;

	warmupstep(0);

	for(i = 1; i < pool.nactive; i++)
		mwait(&pool.donegen[i], targetgen);
	poolsetgenerating(0);
	pool.taskmode = 0;
}

void
transformerstep(int tid, int nactive)
{
	AISession *s;
	AI *ai;
	AIRunState *st;
	int layer, localsense;
	vlong dim;
	Tensor x_last, xb_last;

	if(pool.taskmode == 1){
		mtpstep(tid, nactive);
		return;
	}
	if(pool.taskmode == 2){
		warmupstep(tid);
		return;
	}
	if(pool.taskmode == 3){
		ailoadstep(tid);
		return;
	}

	s = pool.session;
	assert(s != nil);

	ai = s->ai;
	st = &s->state;
	dim = ai->dmodel;
	localsense = pool.bar.releasesense;

	assert(ai != nil && st != nil);
	assert(st->x.data != nil && st->xb.data != nil && st->logits.data != nil);
	assert(ai->wcls.data != nil);
	assert(ai->wcls.cols == dim && ai->wcls.rows == ai->nvocab);

	if(s->gpusessid > 0 && ai->gpuropecos > 0 && ai->rmsfinalweight.gpuid > 0 && ai->wcls.gpuid > 0 && gpulayerready(&ai->layers[0])){
		vlong w0 = 0;
		if(tid == 0)
			gpuxupload((float*)st->x.data, (int)dim, pool.ntokens);
		for(layer = 0; layer < ai->nlayers; layer++)
			gpulayerstep(s, &ai->layers[layer], st->full_idx[layer], st->gdn_idx[layer], 0, tid, nactive, &localsense);

		if(pool.verify_mode){
			if(tid == 0){
				uvlong t0, t1;
				cycles(&t0);
				w0 = nsec();
				if(pool.gpuargmax)
					gpufinalnormclsargmax(ai->rmsfinalweight.gpuid, ai->wcls.gpuid, (int)dim, (int)ai->nvocab, ai->rmsnormε,
						pool.ntokens, 0, (int)ai->nvocab, 0, 0, 0, (float*)st->xb.data, pool.gpuargmaxout, nil);
				else
					gpufinalnormcls(ai->rmsfinalweight.gpuid, ai->wcls.gpuid, (int)dim, (int)ai->nvocab, ai->rmsnormε,
						pool.ntokens, 0, (int)ai->nvocab, 0, 0, (float*)st->xb.data, pool.verify_logits);
				cycles(&t1);
				pool.metrics[0].cyclesgpu += (t1 - t0);
				pool.wall.gpucls += nsec() - w0;
				pool.wall.bytesgpucls += (vlong)((pool.ntokens + 7) / 8) * tensorbytes(ai->wcls.kind, ai->wcls.rows, ai->wcls.cols) +
					(vlong)pool.ntokens * tensorbytes(ai->rmsfinalweight.kind, ai->rmsfinalweight.rows, ai->rmsfinalweight.cols);
				pool.logitsout = pool.verify_logits;
			}
			barriersync(tid, nactive, &localsense, nil, &pool.metrics[tid].syncgpu);
			pool.donegen[tid] = pool.taskgen;
			return;
		}
		if(pool.ntokens == 1){
			if(tid == 0){
				uvlong t0, t1;
				u32int pend = 0, sstart = 0;
				int split = draftvocabrange(ai, pool.draftvocab, 0, &pend, &sstart);
				cycles(&t0);
				w0 = nsec();
				if(split)
					gpufinalnormcls(ai->rmsfinalweight.gpuid, ai->wcls.gpuid, (int)dim, (int)ai->nvocab, ai->rmsnormε,
						1, 0, (int)pend, (int)sstart, (int)ai->nvocab, (float*)st->xb.data, (float*)st->logits.data);
				else
					gpufinalnormcls(ai->rmsfinalweight.gpuid, ai->wcls.gpuid, (int)dim, (int)ai->nvocab, ai->rmsnormε,
						1, 0, (int)ai->nvocab, 0, 0, (float*)st->xb.data, (float*)st->logits.data);
				if(ai->mtp_nlayers > 0 && s->mtp_h != nil){
					memmove(s->mtp_h, st->xb.data, (ulong)dim * sizeof(float));
					s->mtp_h_valid = 1;
				}
				cycles(&t1);
				pool.metrics[0].cyclesgpu += (t1 - t0);
				pool.wall.gpucls += nsec() - w0;
				pool.wall.bytesgpucls += tensorbytes(ai->wcls.kind, split ? ((int)pend + (int)(ai->nvocab - sstart)) : ai->wcls.rows, ai->wcls.cols) +
					tensorbytes(ai->rmsfinalweight.kind, ai->rmsfinalweight.rows, ai->rmsfinalweight.cols);
				pool.logitsout = (float*)st->logits.data;
			}
			barriersync(tid, nactive, &localsense, nil, &pool.metrics[tid].syncgpu);
			pool.donegen[tid] = pool.taskgen;
			return;
		}
		/* Prefill (ntokens > 1): norm all tokens on GPU, then wcls on last token */
		if(tid == 0){
			uvlong t0, t1;
			cycles(&t0);
			gpufinalnormcls(ai->rmsfinalweight.gpuid, 0, (int)dim, (int)ai->nvocab, ai->rmsnormε,
				pool.ntokens, 0, 0, 0, 0, (float*)st->xb.data, nil);
			if(ai->mtp_nlayers > 0 && s->mtp_h != nil){
				memmove(s->mtp_h, (float*)st->xb.data + ((vlong)(pool.ntokens - 1) * dim), (ulong)dim * sizeof(float));
				s->mtp_h_valid = 1;
			}
			cycles(&t1);
			pool.metrics[0].cyclesgpu += (t1 - t0);
		}
		barriersync(tid, nactive, &localsense, nil, &pool.metrics[tid].syncgpu);
		xb_last = tensorvec((float*)st->xb.data + ((vlong)(pool.ntokens - 1) * dim), F32, dim);
		clsstep(s, (float*)st->logits.data, &xb_last, 1, tid, nactive, &localsense);
		pool.donegen[tid] = pool.taskgen;
		return;
	}

	for(layer = 0; layer < ai->nlayers; layer++)
		layerstep(s, layer, tid, nactive, &localsense);

	if(pool.verify_mode){
		normstep(&st->xb, &st->x, &ai->rmsfinalweight, pool.ntokens, tid, nactive, &localsense);
		clsstep(s, pool.verify_logits, &st->xb, pool.ntokens, tid, nactive, &localsense);
		pool.donegen[tid] = pool.taskgen;
		return;
	}

	if(ai->mtp_nlayers > 0 && pool.ntokens > 1){
		normstep(&st->xb, &st->x, &ai->rmsfinalweight, pool.ntokens, tid, nactive, &localsense);
		xb_last = tensorvec((float*)st->xb.data + ((vlong)(pool.ntokens - 1) * dim), F32, dim);
	} else {
		x_last = tensorvec((float*)st->x.data + ((vlong)(pool.ntokens - 1) * dim), F32, dim);
		xb_last = tensorvec(st->xb.data, F32, dim);
		normstep(&xb_last, &x_last, &ai->rmsfinalweight, 1, tid, nactive, &localsense);
	}
	if(tid == 0 && ai->mtp_nlayers > 0 && s->mtp_h != nil){
		memmove(s->mtp_h, xb_last.data, (ulong)dim * sizeof(float));
		s->mtp_h_valid = 1;
	}

	clsstep(s, (float*)st->logits.data, &xb_last, 1, tid, nactive, &localsense);
	pool.donegen[tid] = pool.taskgen;
}

static void*
embedrow(AI *ai, u32int tok)
{
	vlong rowbytes = tensorbytes(ai->tokenembeddingtable.kind, 1, ai->dmodel);
	int i;

	if(ai->tokenembeddingtable.shards == nil)
		return (uchar*)ai->tokenembeddingtable.data + (vlong)tok * rowbytes;
	for(i = 0; i < ai->nshards; i++){
		ThreadBounds *b = &pool.bounds[i];
		if((int)tok >= b->clsa0 && (int)tok < b->clsa1)
			return (uchar*)ai->wclslo.shards[i].data + (vlong)((int)tok - b->clsa0) * rowbytes;
		if((int)tok >= b->clsb0 && (int)tok < b->clsb1)
			return (uchar*)ai->wclshi.shards[i].data + (vlong)((int)tok - b->clsb0) * rowbytes;
	}
	sysfatal("embedrow: token %ud out of range", tok);
	return nil;
}

static void
embedandrun(AISession *s, u32int *tokens, int ntokens, int startpos)
{
	AI *ai = s->ai;
	vlong dim = ai->dmodel, t, i, e0;
	u32int targetgen;

	pool.session = s;
	pool.ntokens = ntokens;
	pool.startpos = startpos;
	pool.nactive = pool.nthreads;
	boundsinit(s, pool.nactive);

	e0 = nsec();
	for(t = 0; t < ntokens; t++){
		void *srcrow = embedrow(ai, tokens[t]);
		float *xrow = (float*)s->state.x.data + (t * dim);
		tensorcopyf32(xrow, srcrow, ai->tokenembeddingtable.kind, dim);
	}
	pool.wall.embed += nsec() - e0;
	pool.wall.bytes_embed += (vlong)ntokens * tensorbytes(ai->tokenembeddingtable.kind, 1, dim);

	poolsetgenerating(1);
	targetgen = ++pool.taskgen;
	transformerstep(0, pool.nactive);
	for(i = 1; i < pool.nactive; i++)
		mwait(&pool.donegen[i], targetgen);
}

float*
aiforward(AISession *s, u32int *tokens, int ntokens, int startpos)
{
	AI *ai;

	assert(s != nil && tokens != nil);
	assert(ntokens > 0 && ntokens <= MOE_CHUNK && ntokens <= s->ai->maxseq);
	assert(startpos >= 0 && startpos + ntokens <= s->ai->maxseq);

	ai = s->ai;
	assert(ai->tokenembeddingtable.data != nil);
	assert(ai->tokenembeddingtable.cols == ai->dmodel);

	embedandrun(s, tokens, ntokens, startpos);
	return pool.logitsout;
}

typedef struct SampleCand SampleCand;
struct SampleCand {
	float v;
	u32int id;
};

static void
rephistpush(AISession *s, u32int tok)
{
	s->rep_hist[s->rep_pos] = tok;
	s->rep_pos = (s->rep_pos + 1) % REPPEN_WIN;
	if(s->rep_len < REPPEN_WIN)
		s->rep_len++;
}

static float
rngnextf(AISession *s)
{
	u64int x;

	x = s->rng_state;
	if(x == 0)
		x = 0x9e3779b97f4a7c15ULL;
	x ^= x >> 12;
	x ^= x << 25;
	x ^= x >> 27;
	s->rng_state = x;
	x *= 0x2545F4914F6CDD1DULL;
	return (float)((x >> 40) * (1.0 / 16777216.0));
}

static u32int
argmaxlogits(float *logits, int nvocab)
{
	int i, maxi;
	float maxval;

	maxi = 0;
	maxval = logits[0];
	for(i = 1; i < nvocab; i++){
		if(logits[i] > maxval){
			maxval = logits[i];
			maxi = i;
		}
	}
	return (u32int)maxi;
}

static void
heapsiftdown(SampleCand *heap, int k, int cur)
{
	int left, right, smallest;
	SampleCand tmp;

	for(;;){
		left = 2 * cur + 1;
		right = left + 1;
		smallest = cur;
		if(left < k && heap[left].v < heap[smallest].v)
			smallest = left;
		if(right < k && heap[right].v < heap[smallest].v)
			smallest = right;
		if(smallest == cur)
			break;
		tmp = heap[cur];
		heap[cur] = heap[smallest];
		heap[smallest] = tmp;
		cur = smallest;
	}
}

static u32int
samplelogits(AISession *s, float *logits)
{
	int nvocab, i, j, k, nseen, dup, keep;
	float temp, topp, reppen, invtemp, maxv, sum, cum, cutoff, r, acc, v;
	u32int seen[REPPEN_WIN], tid;
	SampleCand stackbuf[256], *heap, tmp;

	nvocab = s->ai->nvocab;
	reppen = s->config.reppen;
	if(reppen > 1.0f && s->rep_len > 0){
		nseen = 0;
		for(i = 0; i < s->rep_len; i++){
			tid = s->rep_hist[i];
			if(tid >= (u32int)nvocab)
				continue;
			dup = 0;
			for(j = 0; j < nseen; j++){
				if(seen[j] == tid){
					dup = 1;
					break;
				}
			}
			if(dup)
				continue;
			seen[nseen++] = tid;
			if(logits[tid] > 0.0f)
				logits[tid] /= reppen;
			else
				logits[tid] *= reppen;
		}
	}

	temp = s->config.°;
	k = s->config.topk;
	if(temp <= 0.0f || k == 1)
		return argmaxlogits(logits, nvocab);
	if(k <= 0)
		k = 256;
	if(k > nvocab)
		k = nvocab;

	if(k <= nelem(stackbuf)){
		heap = stackbuf;
	}else{
		heap = malloc((ulong)k * sizeof(SampleCand));
		if(heap == nil)
			return argmaxlogits(logits, nvocab);
	}

	for(i = 0; i < k; i++){
		heap[i].v = logits[i];
		heap[i].id = (u32int)i;
	}
	for(i = k / 2 - 1; i >= 0; i--)
		heapsiftdown(heap, k, i);

	for(i = k; i < nvocab; i++){
		v = logits[i];
		if(v > heap[0].v){
			heap[0].v = v;
			heap[0].id = (u32int)i;
			heapsiftdown(heap, k, 0);
		}
	}

	/* Sort candidates descending by logit */
	for(i = 1; i < k; i++){
		tmp = heap[i];
		j = i - 1;
		while(j >= 0 && heap[j].v < tmp.v){
			heap[j + 1] = heap[j];
			j--;
		}
		heap[j + 1] = tmp;
	}

	invtemp = 1.0f / temp;
	maxv = heap[0].v;
	sum = 0.0f;
	for(i = 0; i < k; i++){
		v = (float)exp((double)((heap[i].v - maxv) * invtemp));
		heap[i].v = v;
		sum += v;
	}

	topp = s->config.topp;
	if(topp <= 0.0f || topp > 1.0f)
		topp = 1.0f;

	cum = 0.0f;
	keep = k;
	if(topp < 1.0f){
		cutoff = topp * sum;
		for(i = 0; i < k; i++){
			cum += heap[i].v;
			keep = i + 1;
			if(cum >= cutoff)
				break;
		}
	}else{
		cum = sum;
	}

	r = rngnextf(s) * cum;
	acc = 0.0f;
	tid = heap[keep - 1].id;
	for(i = 0; i < keep; i++){
		acc += heap[i].v;
		if(acc >= r){
			tid = heap[i].id;
			break;
		}
	}

	if(heap != stackbuf)
		free(heap);
	return tid;
}

static u32int
aisample(AISession *s)
{
	assert(s != nil && s->state.logits.data != nil);
	return samplelogits(s, (float*)s->state.logits.data);
}

static void
mtprun(AISession *s, u32int *tokens, int ntokens, int mtp_pos, float *h_in, float *h_out, int prefill_only)
{
	pool.taskmode = 1;
	pool.mtp_prefill = prefill_only;
	pool.draftvocab = (!prefill_only && !s->mtpbypass) ? s->draftvocab : 0;
	pool.mtp_h_in = h_in;
	pool.mtp_h_out = h_out;

	embedandrun(s, tokens, ntokens, mtp_pos);

	pool.taskmode = 0;
	pool.mtp_prefill = 0;
	pool.draftvocab = 0;
}

enum {
	PREFILL_CHUNK = MOE_CHUNK,
};

static int
aiprefillchunk(AISession *s, u32int *tokens, int ntokens)
{
	AI *ai;
	float *prev_h, *h_buf;
	int prev_valid, off, chunk;
	vlong dim;

	assert(s != nil && tokens != nil && ntokens > 0 && ntokens <= PREFILL_CHUNK);
	ai = s->ai;
	dim = ai->dmodel;

	s->mtp_qhead = 0;
	s->mtp_qtail = 0;
	s->mtp_has_pending = 0;

	prev_valid = s->mtp_h_valid;
	prev_h = nil;
	if(ai->mtp_nlayers > 0 && prev_valid && s->mtp_h != nil){
		prev_h = malloc((ulong)dim * sizeof(float));
		if(prev_h != nil)
			memmove(prev_h, s->mtp_h, (ulong)dim * sizeof(float));
	}

	if(aiforward(s, tokens, ntokens, s->pos) == nil){
		free(prev_h);
		return -1;
	}

	if(ai->mtp_nlayers > 0){
		h_buf = nil;
		if(ntokens > 1){
			h_buf = malloc((ulong)((vlong)(ntokens - 1) * dim * sizeof(float)));
			if(h_buf != nil)
				memmove(h_buf, s->state.xb.data, (ulong)((vlong)(ntokens - 1) * dim * sizeof(float)));
		}
		if(prev_h != nil && (ntokens == 1 || h_buf != nil))
			mtprun(s, &tokens[0], 1, s->pos - 1, prev_h, nil, 1);
		if(h_buf != nil){
			for(off = 0; off < ntokens - 1; off += MTP_CHUNK){
				chunk = ntokens - 1 - off;
				if(chunk > MTP_CHUNK)
					chunk = MTP_CHUNK;
				mtprun(s, &tokens[1 + off], chunk, s->pos + off, h_buf + (vlong)off * dim, nil, 1);
			}
			free(h_buf);
		}
		s->mtp_pos = (int)s->pos + ntokens - 1;
	}
	free(prev_h);

	s->pos += ntokens;
	for(off = 0; off < ntokens; off++)
		rephistpush(s, tokens[off]);
	return 0;
}

int
aiprefill(AISession *s, u32int *tokens, int ntokens)
{
	int off, chunk;

	assert(s != nil && tokens != nil && ntokens > 0);
	for(off = 0; off < ntokens; off += PREFILL_CHUNK){
		chunk = ntokens - off;
		if(chunk > PREFILL_CHUNK)
			chunk = PREFILL_CHUNK;
		if(aiprefillchunk(s, tokens + off, chunk) < 0)
			return -1;
	}
	return 0;
}

static int
mtpdraft(AISession *s, u32int *tok, int k)
{
	AI *ai = s->ai;
	vlong dim = ai->dmodel;
	float *h_cur, *h_next, cump = 1.0f;
	float taueff = 0.45f * (1.25f - 0.5f * s->mtp_ema_acc);
	u32int pend, sstart, i, best, dtok;
	int d, ndraft = 0;

	h_cur = malloc((ulong)dim * sizeof(float));
	h_next = malloc((ulong)dim * sizeof(float));
	if(h_cur == nil || h_next == nil){
		free(h_cur);
		free(h_next);
		return -1;
	}
	memmove(h_cur, s->mtp_h, (ulong)dim * sizeof(float));

	if(taueff < 0.25f) taueff = 0.25f;
	if(taueff > 0.70f) taueff = 0.70f;
	draftvocabrange(ai, s->draftvocab, s->mtpbypass, &pend, &sstart);

	for(d = 0; d < k; d++){
		float *lg, maxv, sumexp, cut, p1;
		int usegpuarg = (s->gpusessid > 0 && ai->mtp_nlayers > 0 && ai->mtp_norm.gpuid > 0 && gpulayerready(&ai->mtp_layers[0]));

		if(usegpuarg){
			pool.gpuargmax = 1;
			pool.gpuwantp1 = (d + 1 < k && taueff > 0.0f);
			mtprun(s, &tok[d], 1, s->mtp_pos + d, h_cur, h_next, 0);
			pool.gpuargmax = 0;
			pool.gpuwantp1 = 0;
			dtok = (u32int)pool.gpuargmaxout[0];
			tok[1 + d] = dtok;
			ndraft++;
			if(dtok == ai->eos || dtok == ai->imend)
				break;
			if(d + 1 < k && taueff > 0.0f){
				cump *= pool.gpup1out;
				if(cump < taueff)
					break;
			}
			memmove(h_cur, h_next, (ulong)dim * sizeof(float));
			continue;
		}
		mtprun(s, &tok[d], 1, s->mtp_pos + d, h_cur, h_next, 0);
		lg = (float*)s->state.logits.data;
		best = 0;
		maxv = lg[0];
		for(i = 1; i < pend; i++){
			if(lg[i] > maxv){
				maxv = lg[i];
				best = i;
			}
		}
		for(i = sstart; i < ai->nvocab; i++){
			if(lg[i] > maxv){
				maxv = lg[i];
				best = i;
			}
		}
		dtok = best;
		tok[1 + d] = dtok;
		ndraft++;
		if(dtok == ai->eos || dtok == ai->imend)
			break;
		if(!s->mtp_fixed && d + 1 < k){
			cut = maxv - 12.0f;
			sumexp = 0.0f;
			for(i = 0; i < pend; i++){
				if(lg[i] > cut)
					sumexp += (float)exp((double)(lg[i] - maxv));
			}
			for(i = sstart; i < ai->nvocab; i++){
				if(lg[i] > cut)
					sumexp += (float)exp((double)(lg[i] - maxv));
			}
			p1 = (sumexp > 0.0f) ? (1.0f / sumexp) : 1.0f;
			cump *= p1;
			if(cump < taueff)
				break;
		}
		memmove(h_cur, h_next, (ulong)dim * sizeof(float));
	}
	free(h_cur);
	free(h_next);
	return ndraft;
}

static int
mtpverifycommit(AISession *s, u32int *tok, int ndraft)
{
	AI *ai = s->ai;
	vlong dim = ai->dmodel, statesz, convsz;
	int d, n_acc = 0, hiteos = 0, ncommit;
	int nextbypass = indraftgap(ai, s->draftvocab, tok[0]);
	int usegpuarg = (s->gpusessid > 0 && s->config.° <= 0.0f && s->config.reppen <= 1.0f &&
		ai->rmsfinalweight.gpuid > 0 && ai->wcls.gpuid > 0 && gpulayerready(&ai->layers[0]));
	u32int target_tok;
	float *h_ref;

	pool.verify_mode = 1;
	pool.verify_logits = s->verify_logits;
	pool.gpuargmax = usegpuarg;
	pool.gpuwantp1 = 0;
	if(aiforward(s, tok, 1 + ndraft, s->pos) == nil){
		pool.verify_mode = 0;
		pool.gpuargmax = 0;
		return -1;
	}
	pool.verify_mode = 0;
	pool.gpuargmax = 0;

	s->mtp_qhead = 0;
	s->mtp_qtail = 0;
	for(d = 0; d < ndraft; d++){
		target_tok = usegpuarg ? (u32int)pool.gpuargmaxout[d] : samplelogits(s, s->verify_logits + (vlong)d * ai->nvocab);
		if(indraftgap(ai, s->draftvocab, target_tok))
			nextbypass = 1;
		if(target_tok == tok[1 + d]){
			s->mtp_queue[s->mtp_qtail++] = tok[1 + d];
			s->mtp_accepted_pos[d]++;
			n_acc++;
			if(tok[1 + d] == ai->eos || tok[1 + d] == ai->imend){
				hiteos = 1;
				break;
			}
			rephistpush(s, tok[1 + d]);
		} else {
			s->mtp_pending_tok = target_tok;
			s->mtp_has_pending = 1;
			break;
		}
	}
	s->mtpbypass = nextbypass;
	/* Do not commit accepted EOS/imend into KV/DeltaNet state (matches non-MTP). */
	ncommit = hiteos ? (n_acc - 1) : n_acc;

	for(d = 0; d < ndraft; d++)
		s->mtp_drafted_pos[d]++;
	s->mtp_drafted += ndraft;
	s->mtp_accepted += n_acc;
	if(ndraft > 0)
		s->mtp_ema_acc = 0.8f * s->mtp_ema_acc + 0.2f * ((float)n_acc / (float)ndraft);

	if(ncommit < ndraft){
		if(s->gpusessid > 0){
			gpugdnrollback(s->gpusessid, ncommit);
		} else if(s->state.gdn_state.data != nil){
			statesz = (vlong)s->state.gdn_state.rows * s->state.gdn_state.cols * sizeof(float);
			convsz = (vlong)s->state.gdn_conv.rows * s->state.gdn_conv.cols * sizeof(float);
			if(s->gdn_state_bak != nil && statesz > 0)
				memmove(s->state.gdn_state.data, (uchar*)s->gdn_state_bak + (vlong)ncommit * statesz, (ulong)statesz);
			if(s->gdn_conv_bak != nil && convsz > 0)
				memmove(s->state.gdn_conv.data, (uchar*)s->gdn_conv_bak + (vlong)ncommit * convsz, (ulong)convsz);
		}
	}

	memmove(s->mtp_h, (float*)s->state.xb.data + (vlong)ncommit * dim, (ulong)dim * sizeof(float));
	s->mtp_h_valid = 1;
	if(usegpuarg){
		if(!hiteos && !s->mtp_has_pending){
			s->mtp_pending_tok = (u32int)pool.gpuargmaxout[ncommit];
			s->mtp_has_pending = 1;
		}
	} else {
		memmove(s->state.logits.data, s->verify_logits + (vlong)ncommit * ai->nvocab, (ulong)((vlong)ai->nvocab * sizeof(float)));
	}

	if(ncommit > 0){
		h_ref = malloc((ulong)((vlong)ncommit * dim * sizeof(float)));
		if(h_ref != nil){
			memmove(h_ref, s->state.xb.data, (ulong)((vlong)ncommit * dim * sizeof(float)));
			mtprun(s, &tok[1], ncommit, s->pos, h_ref, nil, 1);
			free(h_ref);
		}
	}

	s->pos += 1 + ncommit;
	s->mtp_pos = (int)s->pos - 1;
	return 0;
}

vlong
aistep(AISession *s)
{
	AI *ai;
	u32int tok[MTP_MAX_DRAFT + 1];
	int k, ndraft;

	assert(s != nil);
	assert(s->pos > 0 && s->pos < s->ai->maxseq);

	if(s->mtp_qhead < s->mtp_qtail)
		return (vlong)s->mtp_queue[s->mtp_qhead++];

	ai = s->ai;
	if(ai->mtp_nlayers <= 0 || s->mtp_k <= 0 || !s->mtp_h_valid){
		tok[0] = aisample(s);
		if(tok[0] == ai->eos || tok[0] == ai->imend)
			return (vlong)tok[0];
		rephistpush(s, tok[0]);
		if(aiforward(s, &tok[0], 1, s->pos) == nil)
			return -1;
		s->pos++;
		return (vlong)tok[0];
	}

	if(s->mtp_has_pending){
		tok[0] = s->mtp_pending_tok;
		s->mtp_has_pending = 0;
	} else {
		tok[0] = aisample(s);
	}
	if(tok[0] == ai->eos || tok[0] == ai->imend)
		return (vlong)tok[0];
	rephistpush(s, tok[0]);
	if(indraftgap(ai, s->draftvocab, tok[0]))
		s->mtpbypass = 1;

	k = s->mtp_k;
	if(k > MTP_MAX_DRAFT)
		k = MTP_MAX_DRAFT;
	if((int)(s->pos + 1 + k) > (int)ai->maxseq)
		k = (int)ai->maxseq - (int)s->pos - 1;
	if(k <= 0){
		if(aiforward(s, &tok[0], 1, s->pos) == nil)
			return -1;
		s->pos++;
		s->mtp_pos = (int)s->pos - 1;
		return (vlong)tok[0];
	}

	ndraft = mtpdraft(s, tok, k);
	if(ndraft < 0)
		return -1;
	if(mtpverifycommit(s, tok, ndraft) < 0)
		return -1;
	return (vlong)tok[0];
}