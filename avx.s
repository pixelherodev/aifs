/*
 * Fork of sse4 implementation; uses AVX2, FMA3, and F16C for a leaner implementation.
 *
 * A few benefits:
   - 256-bit registers => 8 elements at a time instead of 4
   - FMA: single-instruction for mult+add
   - F16->F32 is a single instruction!

 * VCVTPH2PS 0(BX), X4
 * VBROADCASTSS X4, Y4
 *
 * VPMOVSXBD 2(BX), Y2
 * VCVTDQ2PS Y2, Y2
 * VFMADD231PS 0(SI), Y2, Y8
 *
 * As with SSSE3 and SSE4, AVX2/FMA3 instructions are missing in 6a, so I use macros :/

 * Across a 32-element block, this reduces the total inner loop footprint
 * (scale decode + unpack + math + reductions) from 54 instructions (SSE4) down to 26.
 */

// PREFETCHNTA 0(BX); prevents weights from polluting L3. ~10% speedup overall.

#include "avx.h"

DATA	max_clamp(SB)/4, $0x42b00000
GLOBL	max_clamp(SB), $4
DATA	min_clamp(SB)/4, $0xc2b00000
GLOBL	min_clamp(SB), $4
DATA	log2e(SB)/4, $0x3fb8aa3b
GLOBL	log2e(SB), $4
DATA	half(SB)/4, $0x3f000000
GLOBL	half(SB), $4
DATA	one(SB)/4, $0x3f800000
GLOBL	one(SB), $4
DATA	bias_127(SB)/4, $127
GLOBL	bias_127(SB), $4
DATA	c1(SB)/4, $0x3f317218
GLOBL	c1(SB), $4
DATA	c2(SB)/4, $0x3e75fdf0
GLOBL	c2(SB), $4
DATA	c3(SB)/4, $0x3d635847
GLOBL	c3(SB), $4
DATA	c4(SB)/4, $0x3c1d9534
GLOBL	c4(SB), $4

#define HSUM_X(r) VMOVHLPS_X(1, r, r); VADDPS_X(r, r, 1); VSHUFPS_X(1, r, r, 0x1); VADDSS_X(r, r, 1)
#define HSUM_Y(r) VEXTRACTF128(1, r, 1); VADDPS_X(r, r, 1); HSUM_X(r)

#define GDN_SILU_INIT \
	MOVUPS min_clamp(SB), X9;  VBROADCASTSS_YX(9, 9); \
	MOVUPS log2e(SB), X10;     VBROADCASTSS_YX(10, 10); \
	MOVUPS half(SB), X11;      VBROADCASTSS_YX(11, 11); \
	MOVUPS one(SB), X12;       VBROADCASTSS_YX(12, 12); \
	MOVUPS bias_127(SB), X13;  VBROADCASTSS_YX(13, 13); \
	MOVUPS max_clamp(SB), X14; VBROADCASTSS_YX(14, 14)

/* Y1 = silu(Y1); clobbers Y2, Y3, Y4, Y5, Y6, Y8; expects GDN_SILU_INIT in Y9..Y14 */
#define SILU8_GDN \
	VXORPS_Y(8, 8, 8); VSUBPS_Y(8, 8, 1); VMAXPS_Y(8, 8, 9); VMINPS_Y(8, 8, 14); \
	VMULPS_Y(2, 8, 10); VADDPS_Y(3, 2, 11); VCVTTPS2DQ_Y(4, 3); VCVTDQ2PS_Y(5, 4); \
	VSUBPS_Y(3, 3, 5); VPSRLD_Y(3, 3, 0x1f); VPSUBD_Y(4, 4, 3); VCVTDQ2PS_Y(5, 4); VSUBPS_Y(2, 2, 5); \
	MOVUPS c4(SB), X6; VBROADCASTSS_YX(6, 6); VMULPS_Y(5, 6, 2); \
	MOVUPS c3(SB), X6; VBROADCASTSS_YX(6, 6); VADDPS_Y(5, 5, 6); VMULPS_Y(5, 5, 2); \
	MOVUPS c2(SB), X6; VBROADCASTSS_YX(6, 6); VADDPS_Y(5, 5, 6); VMULPS_Y(5, 5, 2); \
	MOVUPS c1(SB), X6; VBROADCASTSS_YX(6, 6); VADDPS_Y(5, 5, 6); VMULPS_Y(5, 5, 2); VADDPS_Y(5, 5, 12); \
	VPADDD_Y(4, 4, 13); VPSLLD_Y(4, 4, 0x17); VMULPS_Y(5, 5, 4); VADDPS_Y(5, 5, 12); VDIVPS_Y(1, 1, 5)

/* X5 = exp(X1); clobbers X2, X3, X6, R1, R2; expects X10=log2e, X11=half, X12=one */
#define EXP1_SCALAR(R1, R2) \
	MOVSS X1, X2; MULSS X10, X2; MOVSS X2, X3; ADDSS X11, X3; \
	CVTTSS2SL X3, R1; CVTSL2SS R1, X5; SUBSS X5, X3; MOVD X3, R2; SHRL $31, R2; SUBL R2, R1; \
	CVTSL2SS R1, X6; SUBSS X6, X2; \
	MOVSS X2, X5; MULSS c4(SB), X5; ADDSS c3(SB), X5; MULSS X2, X5; \
	ADDSS c2(SB), X5; MULSS X2, X5; ADDSS c1(SB), X5; MULSS X2, X5; ADDSS X12, X5; \
	ADDL $127, R1; SHLL $23, R1; MOVL R1, X3; MULSS X3, X5

#define GDN_P1_LOOP(LBL) \
LBL: \
	VBROADCASTSS_YM0(1, R_R11); \
	VMOVUPS_YLS0(2, R_R12); VMOVUPS_YLS8(3, R_R12, 32); VMOVUPS_YLS8(4, R_R12, 64); VMOVUPS_YLS8(5, R_R12, 96); \
	VMULPS_Y(2, 2, 0); VMULPS_Y(3, 3, 0); VMULPS_Y(4, 4, 0); VMULPS_Y(5, 5, 0); \
	VMOVUPS_YSS0(R_R12, 2); VMOVUPS_YSS8(R_R12, 32, 3); VMOVUPS_YSS8(R_R12, 64, 4); VMOVUPS_YSS8(R_R12, 96, 5); \
	VFMADD231PS_Y(8, 2, 1); VFMADD231PS_Y(9, 3, 1); VFMADD231PS_Y(10, 4, 1); VFMADD231PS_Y(11, 5, 1); \
	ADDQ $4, R11; ADDQ R15, R12; DECL R13; JNZ LBL

#define GDN_P2_LOOP(LBL) \
LBL: \
	VBROADCASTSS_YM0(0, R_R11); VBROADCASTSS_YM0(1, R_R14); \
	VMOVUPS_YLS0(2, R_R12); VMOVUPS_YLS8(3, R_R12, 32); VMOVUPS_YLS8(4, R_R12, 64); VMOVUPS_YLS8(5, R_R12, 96); \
	VFMADD231PS_Y(2, 12, 0); VFMADD231PS_Y(3, 13, 0); VFMADD231PS_Y(4, 14, 0); VFMADD231PS_Y(5, 15, 0); \
	VMOVUPS_YSS0(R_R12, 2); VMOVUPS_YSS8(R_R12, 32, 3); VMOVUPS_YSS8(R_R12, 64, 4); VMOVUPS_YSS8(R_R12, 96, 5); \
	VFMADD231PS_Y(8, 2, 1); VFMADD231PS_Y(9, 3, 1); VFMADD231PS_Y(10, 4, 1); VFMADD231PS_Y(11, 5, 1); \
	ADDQ $4, R11; ADDQ $4, R14; ADDQ R15, R12; DECL R13; JNZ LBL

TEXT gemvbf16_avx2(SB), 0, $0
	VZEROUPPER

	MOVQ	12(BP), BP	/* BP = out->data (float*) */

	MOVQ	w+8(FP), BX	/* BX = w */
	MOVL	4(BX), DI	/* DI = w->rows */
	MOVL	8(BX), R9	/* R9 = w->cols */
	MOVQ	12(BX), BX	/* BX = w->data (bfloat16*) */

	MOVQ	x+16(FP), R8	/* R8 = x */
	MOVQ	12(R8), R8	/* R8 = x->data (float*) */

	SHRL	$5, R9		/* R9 = nblocks = (w->cols / 32) */

	MOVL	$0, DX		/* DX = current row index i = 0 */

row2:
	VXORPS_Y(0, 0, 0)
	VXORPS_Y(3, 3, 3)
	VXORPS_Y(4, 4, 4)
	VXORPS_Y(5, 5, 5)
	MOVQ	R8, SI		/* SI = current x pointer */
	MOVL	R9, CX		/* CX = block loop counter (nblocks) */

block2:
	PREFETCHNTA_M32(R_BX, 1024)

	/* Sub-block 0 (BF16 weights 0..7 at 0(BX)) */
	VMOVUPS_YLD0(1, R_SI)
	VPMOVZXWD_YM0(2, R_BX)
	VPSLLD_Y(2, 2, 0x10)
	VFMADD231PS_Y(0, 2, 1)

	/* Sub-block 1 (BF16 weights 8..15 at 16(BX)) */
	VMOVUPS_YLD8(1, R_SI, 32)
	VPMOVZXWD_YM8(2, R_BX, 16)
	VPSLLD_Y(2, 2, 0x10)
	VFMADD231PS_Y(3, 2, 1)

	/* Sub-block 2 (BF16 weights 16..23 at 32(BX)) */
	VMOVUPS_YLD8(1, R_SI, 64)
	VPMOVZXWD_YM8(2, R_BX, 32)
	VPSLLD_Y(2, 2, 0x10)
	VFMADD231PS_Y(4, 2, 1)

	/* Sub-block 3 (BF16 weights 24..31 at 48(BX)) */
	VMOVUPS_YLD8(1, R_SI, 96)
	VPMOVZXWD_YM8(2, R_BX, 48)
	VPSLLD_Y(2, 2, 0x10)
	VFMADD231PS_Y(5, 2, 1)

	ADDQ	$64, BX		/* Advance weight pointer (64 bytes per 32-element block: 32 * 2 B) */
	ADDQ	$128, SI	/* Advance activation pointer (128 bytes per 32-element block: 32 * 4 B) */
	DECL	CX
	JNZ	block2

reduce2:
	VADDPS_Y(0, 0, 3)
	VADDPS_Y(0, 0, 4)
	VADDPS_Y(0, 0, 5)

	/* Horizontal reduction of Y0 to scalar X0 (executed ONCE per row) */
	VEXTRACTF128(1, 0, 0x1)
	VADDPS_X(0, 0, 1)
	HSUM_X(0)

	/* Store result directly to out->data using base BP */
	MOVLQSX	DX, AX
	MOVSS	X0, (BP)(AX*4)

	INCL	DX
	CMPL	DX, DI
	JNZ	row2

	VZEROUPPER
	RET

TEXT vecsumsqf32_avx2(SB), 0, $0
	VZEROUPPER

	MOVL	4(BP), AX
	IMULL	8(BP), AX
	MOVQ	12(BP), SI

	VXORPS_Y(0, 0, 0)
	TESTL	AX, AX
	JZ	vssq_done_avx

	MOVL	AX, DX
	SHRL	$5, DX			/* DX = N / 32 */
	ANDL	$31, AX
	TESTL	DX, DX
	JZ	vssq_vec8_prep_avx

	VXORPS_Y(1, 1, 1)
	VXORPS_Y(2, 2, 2)
	VXORPS_Y(3, 3, 3)

vssq_vec32_avx:
	VMOVUPS_YLD0(4, R_SI)
	VMOVUPS_YLD8(5, R_SI, 32)
	VMOVUPS_YLD8(6, R_SI, 64)
	VMOVUPS_YLD8(7, R_SI, 96)
	VFMADD231PS_Y(0, 4, 4)
	VFMADD231PS_Y(1, 5, 5)
	VFMADD231PS_Y(2, 6, 6)
	VFMADD231PS_Y(3, 7, 7)
	ADDQ	$128, SI
	DECL	DX
	JNZ	vssq_vec32_avx

	VADDPS_Y(0, 0, 1)
	VADDPS_Y(2, 2, 3)
	VADDPS_Y(0, 0, 2)

vssq_vec8_prep_avx:
	MOVL	AX, CX
	SHRL	$3, CX
	ANDL	$7, AX

	TESTL	CX, CX
	JZ	vssq_tail_prep_avx

vssq_vec_avx:
	VMOVUPS_YLD0(1, R_SI)
	VFMADD231PS_Y(0, 1, 1)
	ADDQ	$32, SI
	DECL	CX
	JNZ	vssq_vec_avx

vssq_tail_prep_avx:
	VEXTRACTF128(1, 0, 0x1)
	VADDPS_X(0, 0, 1)
	HSUM_X(0)

	TESTL	AX, AX
	JZ	vssq_done_avx

vssq_tail_avx:
	MOVSS	(SI), X1
	MULSS	X1, X1
	ADDSS	X1, X0
	ADDQ	$4, SI
	DECL	AX
	JNZ	vssq_tail_avx

vssq_done_avx:
	VZEROUPPER
	RET

TEXT rmsnormf32_avx2(SB), 0, $0
	VZEROUPPER

	MOVQ	12(BP), AX		/* AX = out->data */
	MOVQ	in+8(FP), DX
	MOVL	4(DX), CX
	IMULL	8(DX), CX		/* CX = N */
	MOVQ	12(DX), DX		/* DX = in->data */
	MOVQ	w+16(FP), R11
	MOVQ	12(R11), R11		/* R11 = w->data */

	MOVSS	scale+24(FP), X0
	VBROADCASTSS_YX(0, 0)

	MOVL	CX, R8
	SHRL	$5, R8			/* R8 = N / 32 */
	ANDL	$31, CX
	TESTL	R8, R8
	JZ	rmsn_vec8_prep_avx

rmsn_vec32_avx:
	VMOVUPS_YLD0(1, R_DX)
	VMOVUPS_YLD8(2, R_DX, 32)
	VMOVUPS_YLD8(3, R_DX, 64)
	VMOVUPS_YLD8(4, R_DX, 96)
	VMOVUPS_YLD0(5, R_R11)
	VMOVUPS_YLD8(6, R_R11, 32)
	VMOVUPS_YLD8(7, R_R11, 64)
	VMOVUPS_YLD8(8, R_R11, 96)
	VMULPS_Y(1, 1, 5)
	VMULPS_Y(2, 2, 6)
	VMULPS_Y(3, 3, 7)
	VMULPS_Y(4, 4, 8)
	VMULPS_Y(1, 1, 0)
	VMULPS_Y(2, 2, 0)
	VMULPS_Y(3, 3, 0)
	VMULPS_Y(4, 4, 0)
	VMOVUPS_YST0(R_AX, 1)
	VMOVUPS_YST8(R_AX, 32, 2)
	VMOVUPS_YST8(R_AX, 64, 3)
	VMOVUPS_YST8(R_AX, 96, 4)
	ADDQ	$128, DX
	ADDQ	$128, R11
	ADDQ	$128, AX
	DECL	R8
	JNZ	rmsn_vec32_avx

rmsn_vec8_prep_avx:
	MOVL	CX, R9
	SHRL	$3, R9
	ANDL	$7, CX

	TESTL	R9, R9
	JZ	rmsn_tail_prep_avx

rmsn_vec_avx:
	VMOVUPS_YLD0(3, R_DX)
	VMOVUPS_YLD0(2, R_R11)
	VMULPS_Y(2, 3, 2)
	VMULPS_Y(2, 2, 0)
	VMOVUPS_YST0(R_AX, 2)
	ADDQ	$32, DX
	ADDQ	$32, R11
	ADDQ	$32, AX
	DECL	R9
	JNZ	rmsn_vec_avx

rmsn_tail_prep_avx:
	TESTL	CX, CX
	JZ	rmsn_done_avx

rmsn_tail_avx:
	MOVSS	(DX), X1
	MULSS	(R11), X1
	MULSS	X0, X1
	MOVSS	X1, (AX)
	ADDQ	$4, DX
	ADDQ	$4, R11
	ADDQ	$4, AX
	DECL	CX
	JNZ	rmsn_tail_avx

rmsn_done_avx:
	VZEROUPPER
	RET

TEXT vecaddf32_avx2(SB), 0, $0
	VZEROUPPER

	MOVL	4(BP), AX
	IMULL	8(BP), AX		/* AX = N */
	MOVQ	12(BP), DX		/* DX = dst->data */
	MOVQ	src+8(FP), CX
	MOVQ	12(CX), CX		/* CX = src->data */

	MOVL	AX, R8
	SHRL	$3, R8
	ANDL	$7, AX

	TESTL	R8, R8
	JZ	vadd_tail_prep_avx

vadd_vec_avx:
	VMOVUPS_YLD0(2, R_DX)
	VMOVUPS_YLD0(1, R_CX)
	VADDPS_Y(2, 2, 1)
	VMOVUPS_YST0(R_DX, 2)
	ADDQ	$32, DX
	ADDQ	$32, CX
	DECL	R8
	JNZ	vadd_vec_avx

vadd_tail_prep_avx:
	TESTL	AX, AX
	JZ	vadd_done_avx

vadd_tail_avx:
	MOVSS	(DX), X0
	ADDSS	(CX), X0
	MOVSS	X0, (DX)
	ADDQ	$4, DX
	ADDQ	$4, CX
	DECL	AX
	JNZ	vadd_tail_avx

vadd_done_avx:
	VZEROUPPER
	RET

TEXT gdnconv_avx2(SB), 0, $0
	VZEROUPPER

	MOVQ	cs+8(FP), DI
	MOVQ	cw+16(FP), SI
	MOVQ	convdim+24(FP), DX
	SHLQ	$2, DX			/* DX = convdim * 4 bytes */
	MOVQ	r0+32(FP), AX
	MOVQ	r1+40(FP), CX
	SUBQ	AX, CX			/* CX = len = r1 - r0 */
	TESTQ	CX, CX
	JLE	gdnconv_done_avx

	SHLQ	$2, AX			/* AX = r0 * 4 bytes */
	MOVQ	BP, R11
	ADDQ	AX, R11			/* R11 = qkv + r0 */
	MOVQ	DI, R8
	ADDQ	AX, R8			/* R8 = cs[0] + r0 */
	MOVQ	R8, R9
	ADDQ	DX, R9			/* R9 = cs[1] + r0 */
	MOVQ	R9, R10
	ADDQ	DX, R10			/* R10 = cs[2] + r0 */

	MOVQ	SI, R12
	ADDQ	AX, R12			/* R12 = cw[0] + r0 */
	MOVQ	R12, R13
	ADDQ	DX, R13			/* R13 = cw[1] + r0 */
	MOVQ	R13, R14
	ADDQ	DX, R14			/* R14 = cw[2] + r0 */
	MOVQ	R14, R15
	ADDQ	DX, R15			/* R15 = cw[3] + r0 */

	GDN_SILU_INIT

	MOVQ	CX, BX
	SHRQ	$3, BX
	ANDQ	$7, CX

	TESTQ	BX, BX
	JZ	gdnconv_tail_prep_avx

gdnconv_vec_avx:
	VMOVUPS_YLD0(0, R_R8)
	VMOVUPS_YLD0(1, R_R9)
	VMOVUPS_YLD0(2, R_R10)
	VMOVUPS_YLD0(3, R_R11)

	VMOVUPS_YLS0(4, R_R12)
	VMOVUPS_YLD8(5, R_R13, 0)
	VMOVUPS_YLD0(6, R_R14)
	VMOVUPS_YLD0(7, R_R15)

	VMULPS_Y(4, 4, 0)
	VFMADD231PS_Y(4, 5, 1)
	VFMADD231PS_Y(4, 6, 2)
	VFMADD231PS_Y(4, 7, 3)

	VMOVUPS_YST0(R_R8, 1)
	VMOVUPS_YST0(R_R9, 2)
	VMOVUPS_YST0(R_R10, 3)

	VMOVAPS_Y(1, 4)
	SILU8_GDN
	VMOVUPS_YST0(R_R11, 1)

	ADDQ	$32, R8
	ADDQ	$32, R9
	ADDQ	$32, R10
	ADDQ	$32, R11
	ADDQ	$32, R12
	ADDQ	$32, R13
	ADDQ	$32, R14
	ADDQ	$32, R15
	DECQ	BX
	JNZ	gdnconv_vec_avx

gdnconv_tail_prep_avx:
	TESTQ	CX, CX
	JZ	gdnconv_done_avx

gdnconv_tail_avx:
	MOVSS	(R8), X0
	MOVSS	(R9), X1
	MOVSS	(R10), X2
	MOVSS	(R11), X3
	MOVSS	(R12), X4
	MULSS	X0, X4
	MOVSS	(R13), X5
	MULSS	X1, X5
	ADDSS	X5, X4
	MOVSS	(R14), X5
	MULSS	X2, X5
	ADDSS	X5, X4
	MOVSS	(R15), X5
	MULSS	X3, X5
	ADDSS	X5, X4

	MOVSS	X1, (R8)
	MOVSS	X2, (R9)
	MOVSS	X3, (R10)

	XORPS	X1, X1
	SUBSS	X4, X1
	MAXSS	X9, X1
	MINSS	X14, X1
	EXP1_SCALAR(AX, DX)
	ADDSS	X12, X5
	DIVSS	X5, X4
	MOVSS	X4, (R11)

	ADDQ	$4, R8
	ADDQ	$4, R9
	ADDQ	$4, R10
	ADDQ	$4, R11
	ADDQ	$4, R12
	ADDQ	$4, R13
	ADDQ	$4, R14
	ADDQ	$4, R15
	DECQ	CX
	JNZ	gdnconv_tail_avx

gdnconv_done_avx:
	VZEROUPPER
	RET

TEXT gdnhead_avx2(SB), 0, $1040
	VZEROUPPER

	/* Save MXCSR and enable FTZ + DAZ + DM (0x8140) */
	STMXCSR_S32(1024)
	MOVL	1024(SP), AX
	ORL	$0x8140, AX
	MOVL	AX, 0(SP)
	LDMXCSR_S0

	MOVQ	dk+56(FP), DI
	MOVQ	dv+64(FP), SI
	MOVQ	SI, R15
	SHLQ	$2, R15			/* R15 = dv * 4 bytes (row stride of S) */

	/* =========================================================
	 * PASS 1: S *= decay; kvmem += S * k; delta = beta * (v - kvmem)
	 * ========================================================= */
	XORQ	R10, R10		/* R10 = j0 * 4 */
gdn_p1_j:
	MOVSS	decay+72(FP), X0
	VBROADCASTSS_YX(0, 0)
	VXORPS_Y(8, 8, 8)
	VXORPS_Y(9, 9, 9)
	VXORPS_Y(10, 10, 10)
	VXORPS_Y(11, 11, 11)

	MOVQ	k+16(FP), R11
	MOVQ	BP, R12
	ADDQ	R10, R12
	MOVQ	DI, R13
	GDN_P1_LOOP(gdn_p1_i)

	MOVSS	beta+80(FP), X0
	VBROADCASTSS_YX(0, 0)
	MOVQ	v+24(FP), R11
	ADDQ	R10, R11
	VMOVUPS_YLD0(2, R_R11)
	VMOVUPS_YLD8(3, R_R11, 32)
	VMOVUPS_YLD8(4, R_R11, 64)
	VMOVUPS_YLD8(5, R_R11, 96)

	VSUBPS_Y(2, 2, 8)
	VSUBPS_Y(3, 3, 9)
	VSUBPS_Y(4, 4, 10)
	VSUBPS_Y(5, 5, 11)

	VMULPS_Y(2, 2, 0)
	VMULPS_Y(3, 3, 0)
	VMULPS_Y(4, 4, 0)
	VMULPS_Y(5, 5, 0)

	VMOVUPS_YSX0(R_R10, R_SP, 2)
	VMOVUPS_YSX8(R_R10, R_SP, 32, 3)
	VMOVUPS_YSX8(R_R10, R_SP, 64, 4)
	VMOVUPS_YSX8(R_R10, R_SP, 96, 5)

	ADDQ	$128, R10
	CMPQ	R10, R15
	JL	gdn_p1_j

	/* =========================================================
	 * PASS 2: S += k * delta; oh += S * q; oss += oh^2
	 * ========================================================= */
	VXORPS_Y(7, 7, 7)
	XORQ	R10, R10
gdn_p2_j:
	VMOVUPS_YLX0(12, R_R10, R_SP)
	VMOVUPS_YLX8(13, R_R10, R_SP, 32)
	VMOVUPS_YLX8(14, R_R10, R_SP, 64)
	VMOVUPS_YLX8(15, R_R10, R_SP, 96)

	VXORPS_Y(8, 8, 8)
	VXORPS_Y(9, 9, 9)
	VXORPS_Y(10, 10, 10)
	VXORPS_Y(11, 11, 11)

	MOVQ	k+16(FP), R11
	MOVQ	q+8(FP), R14
	MOVQ	BP, R12
	ADDQ	R10, R12
	MOVQ	DI, R13
	GDN_P2_LOOP(gdn_p2_i)

	MOVQ	y+48(FP), R11
	ADDQ	R10, R11
	VMOVUPS_YST0(R_R11, 8)
	VMOVUPS_YST8(R_R11, 32, 9)
	VMOVUPS_YST8(R_R11, 64, 10)
	VMOVUPS_YST8(R_R11, 96, 11)

	VFMADD231PS_Y(7, 8, 8)
	VFMADD231PS_Y(7, 9, 9)
	VFMADD231PS_Y(7, 10, 10)
	VFMADD231PS_Y(7, 11, 11)

	ADDQ	$128, R10
	CMPQ	R10, R15
	JL	gdn_p2_j

	/* =========================================================
	 * PASS 3: Gated RMSNorm: y = y * oscale * gnorm * silu(z)
	 * ========================================================= */
	HSUM_Y(7)

	CVTSL2SS SI, X0
	DIVSS	X0, X7
	ADDSS	eps+88(FP), X7
	SQRTSS	X7, X7
	MOVSS	one(SB), X15
	DIVSS	X7, X15
	VBROADCASTSS_YX(15, 15)		/* Y15 = oscale */
	GDN_SILU_INIT

	MOVQ	z+32(FP), CX
	MOVQ	gnorm+40(FP), AX
	MOVQ	y+48(FP), R11
	MOVQ	SI, R8
	SHRQ	$3, R8			/* R8 = dv / 8 */

gdn_p3_j:
	VMOVUPS_YLD0(1, R_CX)
	SILU8_GDN
	VMOVUPS_YLD0(2, R_R11)
	VMOVUPS_YLD0(3, R_AX)
	VMULPS_Y(2, 2, 15)
	VMULPS_Y(2, 2, 3)
	VMULPS_Y(2, 2, 1)
	VMOVUPS_YST0(R_R11, 2)

	ADDQ	$32, CX
	ADDQ	$32, AX
	ADDQ	$32, R11
	DECQ	R8
	JNZ	gdn_p3_j

	LDMXCSR_S32(1024)
	VZEROUPPER
	RET

/* void gdnchunk_avx2(float *S, float *q, float *k, float *v, float *y, vlong dk, vlong dv, vlong j0, float decay, float beta) */
TEXT gdnchunk_avx2(SB), 0, $16
	VZEROUPPER

	/* Save MXCSR and enable FTZ + DAZ + DM (0x8140) */
	STMXCSR_S8(8)
	MOVL	8(SP), AX
	ORL	$0x8140, AX
	MOVL	AX, 0(SP)
	LDMXCSR_S0

	MOVQ	dk+40(FP), DI
	MOVQ	$128, R15		/* R15 = 32 * 4 bytes (contiguous [dk][32] panel stride) */
	MOVQ	j0+56(FP), R10
	SHLQ	$2, R10			/* R10 = j0 * 4 bytes (offset into v and y) */

	/* Pass 1: S_panel *= decay; kvmem += S_panel * k; delta -> Y12..Y15 */
	MOVSS	decay+64(FP), X0
	VBROADCASTSS_YX(0, 0)
	VXORPS_Y(8, 8, 8); VXORPS_Y(9, 9, 9); VXORPS_Y(10, 10, 10); VXORPS_Y(11, 11, 11)
	MOVQ	k+16(FP), R11
	MOVQ	BP, R12
	MOVQ	DI, R13
	GDN_P1_LOOP(gdnc_p1_i)

	MOVSS	beta+72(FP), X0
	VBROADCASTSS_YX(0, 0)
	MOVQ	v+24(FP), R11
	ADDQ	R10, R11
	VMOVUPS_YLD0(2, R_R11); VMOVUPS_YLD8(3, R_R11, 32); VMOVUPS_YLD8(4, R_R11, 64); VMOVUPS_YLD8(5, R_R11, 96)
	VSUBPS_Y(2, 2, 8); VSUBPS_Y(3, 3, 9); VSUBPS_Y(4, 4, 10); VSUBPS_Y(5, 5, 11)
	VMULPS_Y(12, 2, 0); VMULPS_Y(13, 3, 0); VMULPS_Y(14, 4, 0); VMULPS_Y(15, 5, 0)

	/* Pass 2: S[:, j0..j0+31] += k * delta (from L1); oh += S * q -> y[j0..j0+31] */
	VXORPS_Y(8, 8, 8); VXORPS_Y(9, 9, 9); VXORPS_Y(10, 10, 10); VXORPS_Y(11, 11, 11)
	MOVQ	k+16(FP), R11
	MOVQ	q+8(FP), R14
	MOVQ	BP, R12
	MOVQ	DI, R13
	GDN_P2_LOOP(gdnc_p2_i)

	MOVQ	y+32(FP), R11
	ADDQ	R10, R11
	VMOVUPS_YST0(R_R11, 8); VMOVUPS_YST8(R_R11, 32, 9); VMOVUPS_YST8(R_R11, 64, 10); VMOVUPS_YST8(R_R11, 96, 11)

	LDMXCSR_S8(8)
	VZEROUPPER
	RET

TEXT swiglu_avx2(SB), 0, $0
	VZEROUPPER

	MOVL	4(BP), AX
	IMULL	8(BP), AX		/* AX = N */
	MOVQ	12(BP), DI		/* DI = float *o */
	MOVQ	in+8(FP), R11
	MOVQ	12(R11), R11		/* R11 = float *inp */

	TESTL	AX, AX
	JLE	swiglu_done_avx

	MOVL	AX, BX
	SHRL	$3, BX			/* BX = N / 8 */
	MOVL	AX, CX
	ANDL	$7, CX			/* CX = N % 8 */
	MOVLQSX	AX, R12
	LEAQ	(R11)(R12*4), R12	/* R12 = inp + N */

	MOVL	$0x41a00000, AX		/* 20.0f */
	MOVD	AX, X8
	VBROADCASTSS_YX(8, 8)
	MOVL	$0xc1a00000, AX		/* -20.0f */
	MOVD	AX, X9
	VBROADCASTSS_YX(9, 9)
	MOVUPS	log2e(SB), X10
	VBROADCASTSS_YX(10, 10)
	MOVUPS	one(SB), X12
	VBROADCASTSS_YX(12, 12)
	MOVUPS	bias_127(SB), X13
	VBROADCASTSS_YX(13, 13)
	MOVL	$0x80000000, AX
	MOVD	AX, X14
	VPBROADCASTD_YX(14, 14)
	MOVUPS	c4(SB), X6
	VBROADCASTSS_YX(6, 6)
	MOVUPS	c3(SB), X7
	VBROADCASTSS_YX(7, 7)
	MOVUPS	c2(SB), X11
	VBROADCASTSS_YX(11, 11)
	MOVUPS	c1(SB), X3
	VBROADCASTSS_YX(3, 3)

	TESTL	BX, BX
	JZ	swiglu_tail_prep_avx

swiglu_vec_avx:
	VMOVUPS_YLD0(0, R_R11)		/* Y0 = g */
	VMOVUPS_YLS0(15, R_R12)		/* Y15 = u */
	VXORPS_Y(1, 0, 14)		/* Y1 = -g */
	VMULPS_Y(0, 0, 15)		/* Y0 = g * u */

	VMAXPS_Y(1, 1, 9)
	VMINPS_Y(1, 1, 8)
	VMULPS_Y(2, 1, 10)		/* Y2 = (-g) * log2e */
	VROUNDPS_Y(5, 2, 0x8)		/* Y5 = round_nearest(y) */
	VCVTPS2DQ_Y(4, 5)			/* Y4 = (int)n */
	VSUBPS_Y(2, 2, 5)			/* Y2 = f = y - n in [-0.5, 0.5] */

	VMOVAPS_Y(5, 6)			/* Y5 = c4 */
	VFMADD213PS_Y(5, 2, 7)		/* c4*f + c3 */
	VFMADD213PS_Y(5, 2, 11)		/* ...*f + c2 */
	VFMADD213PS_Y(5, 2, 3)		/* ...*f + c1 */
	VFMADD213PS_Y(5, 2, 12)		/* ...*f + 1.0 = 2^f */

	VPADDD_Y(4, 4, 13)
	VPSLLD_Y(4, 4, 0x17)			/* Y4 = 2^n */
	VFMADD213PS_Y(5, 4, 12)		/* Y5 = 1.0 + exp(-g) */

	/* Full-precision 23-bit reciprocal via VRCPPS + 1 Newton-Raphson step */
	VRCPPS_Y(15, 5)			/* Y15 = r ≈ 1/d */
	VMULPS_Y(1, 15, 5)		/* Y1 = d * r */
	VSUBPS_Y(1, 12, 1)		/* Y1 = 1 - d * r */
	VFMADD213PS_Y(1, 15, 15)		/* Y1 = r + r * (1 - d * r) */
	VMULPS_Y(0, 0, 1)			/* Y0 = (g * u) / (1 + exp(-g)) */
	VMOVUPS_YST0(R_DI, 0)

	ADDQ	$32, R11
	ADDQ	$32, R12
	ADDQ	$32, DI
	DECL	BX
	JNZ	swiglu_vec_avx

swiglu_tail_prep_avx:
	TESTL	CX, CX
	JZ	swiglu_done_avx
	MOVSS	half(SB), X11

swiglu_tail_avx:
	MOVSS	0(R11), X0
	MOVSS	X0, X1
	XORPS	X14, X1
	MAXSS	X9, X1
	MINSS	X8, X1
	EXP1_SCALAR(R9, R10)
	ADDSS	X12, X5
	DIVSS	X5, X0
	MULSS	0(R12), X0
	MOVSS	X0, (DI)

	ADDQ	$4, R11
	ADDQ	$4, R12
	ADDQ	$4, DI
	DECL	CX
	JNZ	swiglu_tail_avx

swiglu_done_avx:
	VZEROUPPER
	RET

/* void gemvbf16_4_avx2(float **outs, void *wdata, int rows, int nblocks32, float **xs) */
TEXT gemvbf16_4_avx2(SB), 0, $0
	VZEROUPPER
	MOVQ	wdata+8(FP), BX
	MOVL	rows+16(FP), DI
	MOVL	nblocks32+24(FP), R9
	MOVQ	xs+32(FP), R10

	TESTL	DI, DI
	JLE	bf16_4_done
	TESTL	R9, R9
	JLE	bf16_4_done

	MOVQ	R9, R8
	SHLQ	$6, R8			/* R8 = rowstride = nblocks32 * 64 */
	XORL	DX, DX

	LEAL	-2(DI), AX
	CMPL	DX, AX
	JG	bf16_4_tail_check

bf16_4_row2:
	MOVQ	BX, R15
	ADDQ	R8, R15			/* R15 = row 1 */

	VXORPS_Y(8, 8, 8)
	VXORPS_Y(9, 9, 9)
	VXORPS_Y(10, 10, 10)
	VXORPS_Y(11, 11, 11)
	VXORPS_Y(12, 12, 12)
	VXORPS_Y(13, 13, 13)
	VXORPS_Y(14, 14, 14)
	VXORPS_Y(15, 15, 15)

	MOVQ	0(R10), R11
	MOVQ	8(R10), R12
	MOVQ	16(R10), R13
	MOVQ	24(R10), R14
	MOVL	R9, CX

bf16_4_blk2:
	PREFETCHNTA_M32(R_BX, 1024)
	PREFETCHNTA_R32(R_R15, 1024)

#define BF16_4_SUB2(WLD1, WLD2, X1, X2, X3, X4) \
	WLD1; VPSLLD_Y(4, 4, 0x10); WLD2; VPSLLD_Y(5, 5, 0x10); \
	X1; VFMADD231PS_Y(8, 0, 4);  VFMADD231PS_Y(12, 0, 5); \
	X2; VFMADD231PS_Y(9, 0, 4);  VFMADD231PS_Y(13, 0, 5); \
	X3; VFMADD231PS_Y(10, 0, 4); VFMADD231PS_Y(14, 0, 5); \
	X4; VFMADD231PS_Y(11, 0, 4); VFMADD231PS_Y(15, 0, 5)
#define BF16_4_SUB1(WLD, X1, X2, X3, X4) \
	WLD; VPSLLD_Y(2, 2, 0x10); \
	X1; VFMADD231PS_Y(0, 3, 2); X2; VFMADD231PS_Y(8, 3, 2); \
	X3; VFMADD231PS_Y(9, 3, 2); X4; VFMADD231PS_Y(10, 3, 2)

	BF16_4_SUB2(VPMOVZXWD_YM0(4, R_BX),     VPMOVZXWD_YM0(5, R_R15),     VMOVUPS_YLD0(0, R_R11),     VMOVUPS_YLS0(0, R_R12),     VMOVUPS_YLD8(0, R_R13, 0),  VMOVUPS_YLD0(0, R_R14))
	BF16_4_SUB2(VPMOVZXWD_YM8(4, R_BX, 16), VPMOVZXWD_YM8(5, R_R15, 16), VMOVUPS_YLD8(0, R_R11, 32), VMOVUPS_YLS8(0, R_R12, 32), VMOVUPS_YLD8(0, R_R13, 32), VMOVUPS_YLD8(0, R_R14, 32))
	BF16_4_SUB2(VPMOVZXWD_YM8(4, R_BX, 32), VPMOVZXWD_YM8(5, R_R15, 32), VMOVUPS_YLD8(0, R_R11, 64), VMOVUPS_YLS8(0, R_R12, 64), VMOVUPS_YLD8(0, R_R13, 64), VMOVUPS_YLD8(0, R_R14, 64))
	BF16_4_SUB2(VPMOVZXWD_YM8(4, R_BX, 48), VPMOVZXWD_YM8(5, R_R15, 48), VMOVUPS_YLD8(0, R_R11, 96), VMOVUPS_YLS8(0, R_R12, 96), VMOVUPS_YLD8(0, R_R13, 96), VMOVUPS_YLD8(0, R_R14, 96))

	ADDQ	$64, BX; ADDQ $64, R15
	ADDQ	$128, R11; ADDQ $128, R12; ADDQ $128, R13; ADDQ $128, R14
	DECL	CX
	JNZ	bf16_4_blk2

	HSUM_Y(8); HSUM_Y(9); HSUM_Y(10); HSUM_Y(11)
	HSUM_Y(12); HSUM_Y(13); HSUM_Y(14); HSUM_Y(15)

	MOVLQSX	DX, SI
	MOVQ	0(BP), AX;  LEAQ (AX)(SI*4), AX; MOVSS X8,  0(AX); MOVSS X12, 4(AX)
	MOVQ	8(BP), AX;  LEAQ (AX)(SI*4), AX; MOVSS X9,  0(AX); MOVSS X13, 4(AX)
	MOVQ	16(BP), AX; LEAQ (AX)(SI*4), AX; MOVSS X10, 0(AX); MOVSS X14, 4(AX)
	MOVQ	24(BP), AX; LEAQ (AX)(SI*4), AX; MOVSS X11, 0(AX); MOVSS X15, 4(AX)

	MOVQ	R15, BX
	ADDL	$2, DX
	LEAL	-2(DI), AX
	CMPL	DX, AX
	JLE	bf16_4_row2

bf16_4_tail_check:
	CMPL	DX, DI
	JGE	bf16_4_done

bf16_4_row:
	VXORPS_Y(0, 0, 0); VXORPS_Y(8, 8, 8); VXORPS_Y(9, 9, 9); VXORPS_Y(10, 10, 10)
	MOVQ	0(R10), R11; MOVQ 8(R10), R12; MOVQ 16(R10), R13; MOVQ 24(R10), R14
	MOVL	R9, CX

bf16_4_blk:
	PREFETCHNTA_M32(R_BX, 1024)
	BF16_4_SUB1(VPMOVZXWD_YM0(2, R_BX),     VMOVUPS_YLD0(3, R_R11),     VMOVUPS_YLS0(3, R_R12),     VMOVUPS_YLD8(3, R_R13, 0),  VMOVUPS_YLD0(3, R_R14))
	BF16_4_SUB1(VPMOVZXWD_YM8(2, R_BX, 16), VMOVUPS_YLD8(3, R_R11, 32), VMOVUPS_YLS8(3, R_R12, 32), VMOVUPS_YLD8(3, R_R13, 32), VMOVUPS_YLD8(3, R_R14, 32))
	BF16_4_SUB1(VPMOVZXWD_YM8(2, R_BX, 32), VMOVUPS_YLD8(3, R_R11, 64), VMOVUPS_YLS8(3, R_R12, 64), VMOVUPS_YLD8(3, R_R13, 64), VMOVUPS_YLD8(3, R_R14, 64))
	BF16_4_SUB1(VPMOVZXWD_YM8(2, R_BX, 48), VMOVUPS_YLD8(3, R_R11, 96), VMOVUPS_YLS8(3, R_R12, 96), VMOVUPS_YLD8(3, R_R13, 96), VMOVUPS_YLD8(3, R_R14, 96))

	ADDQ	$64, BX; ADDQ $128, R11; ADDQ $128, R12; ADDQ $128, R13; ADDQ $128, R14
	DECL	CX
	JNZ	bf16_4_blk

	HSUM_Y(0); HSUM_Y(8); HSUM_Y(9); HSUM_Y(10)

	MOVLQSX	DX, R15
	MOVQ	0(BP), AX;  LEAQ (AX)(R15*4), AX; MOVSS X0,  (AX)
	MOVQ	8(BP), AX;  LEAQ (AX)(R15*4), AX; MOVSS X8,  (AX)
	MOVQ	16(BP), AX; LEAQ (AX)(R15*4), AX; MOVSS X9,  (AX)
	MOVQ	24(BP), AX; LEAQ (AX)(R15*4), AX; MOVSS X10, (AX)

	INCL	DX
	CMPL	DX, DI
	JL	bf16_4_row

bf16_4_done:
	VZEROUPPER
	RET

/* void gemvq4_q8_4_avx2(float **outs, void *wdata, void **xq8s, int rows, int nblocks) */
TEXT copynt_avx2(SB), 0, $0
	MOVQ	BP, DI
	MOVQ	src+8(FP), SI
	MOVL	nbytes+16(FP), CX
	SHRL	$7, CX
	TESTL	CX, CX
	JLE	copynt_done
copynt_loop:
	VMOVUPS_YLD0(0, R_SI)
	VMOVUPS_YLD8(1, R_SI, 32)
	VMOVUPS_YLD8(2, R_SI, 64)
	VMOVUPS_YLD8(3, R_SI, 96)
	VMOVNTPS_YST0(R_DI, 0)
	VMOVNTPS_YST8(R_DI, 32, 1)
	VMOVNTPS_YST8(R_DI, 64, 2)
	VMOVNTPS_YST8(R_DI, 96, 3)
	ADDQ	$128, SI
	ADDQ	$128, DI
	DECL	CX
	JNZ	copynt_loop
	SFENCE
copynt_done:
	VZEROUPPER
	RET

DATA kv4pos_y(SB)/4, $0x3e0379fd
DATA kv4pos_y+4(SB)/4, $0x3ec6ae44
DATA kv4pos_y+8(SB)/4, $0x3f28215e
DATA kv4pos_y+12(SB)/4, $0x3f713d39
DATA kv4pos_y+16(SB)/4, $0x3fa0cc2f
DATA kv4pos_y+20(SB)/4, $0x3fcf1c25
DATA kv4pos_y+24(SB)/4, $0x40046ac7
DATA kv4pos_y+28(SB)/4, $0x402ee2bf
GLOBL kv4pos_y(SB), $32

DATA kv4m15_y(SB)/4, $0x0000000f
DATA kv4m15_y+4(SB)/4, $0x0000000f
DATA kv4m15_y+8(SB)/4, $0x0000000f
DATA kv4m15_y+12(SB)/4, $0x0000000f
DATA kv4m15_y+16(SB)/4, $0x0000000f
DATA kv4m15_y+20(SB)/4, $0x0000000f
DATA kv4m15_y+24(SB)/4, $0x0000000f
DATA kv4m15_y+28(SB)/4, $0x0000000f
GLOBL kv4m15_y(SB), $32

#define KV4_DEQ8_S(IDX, SREG, DST, OFF) \
	VPERMPS_Y(2, IDX, 6); VPSRLD_Y(IDX, IDX, 0x3); VPSLLD_Y(IDX, IDX, 0x1f); \
	VXORPS_Y(IDX, 2, IDX); VMULPS_Y(IDX, IDX, SREG); VMOVUPS_YST32(DST, OFF, IDX)

#define KV4_DEQ8_U(IDX, DST, OFF) \
	VPERMPS_Y(2, IDX, 6); VPSRLD_Y(IDX, IDX, 0x3); VPSLLD_Y(IDX, IDX, 0x1f); \
	VXORPS_Y(IDX, 2, IDX); VMOVUPS_YST8(DST, OFF, IDX)

TEXT attndotkv4gqa_avx2(SB), 0, $3136
	MOVQ	BP, 0(SP)
	MOVQ	kbase+16(FP), AX
	MOVQ	AX, 8(SP)
	MOVL	dhead+40(FP), AX
	MOVQ	AX, BX
	SHRQ	$1, BX
	ADDQ	$4, BX
	MOVQ	BX, 16(SP)		/* kstride = (dhead >> 1) + 4 bytes */
	LEAQ	(BX)(BX*2), DX
	MOVQ	DX, 48(SP)		/* kstride3 = 3 * kstride */
	MOVL	AX, DX
	SHRL	$5, DX
	TESTL	DX, DX
	JLE	adg_done
	MOVL	DX, 56(SP)		/* nblk = dhead >> 5 */
	MOVL	AX, DX
	SHRL	$3, DX
	MOVL	DX, 40(SP)		/* dhead >> 3 */
	MOVL	npos+32(FP), DX
	TESTL	DX, DX
	JLE	adg_done
	MOVL	DX, 32(SP)		/* p remaining */
	SHLQ	$2, DX
	MOVQ	DX, 24(SP)		/* sstride = npos * 4 bytes */
	MOVL	nq+24(FP), DX
	SHRL	$2, DX
	TESTL	DX, DX
	JLE	adg_done
	CMPL	AX, $256
	JG	adg_done

adg_p3:
	CMPL	32(SP), $3
	JL	adg_p1_entry

	/* Interleave scaled K[p+0], K[p+1], K[p+2] Q4 Lloyd-Max -> F32 into 64(SP) (96B/8 dims) */
	LEAQ	kv4pos_y(SB), AX
	VMOVUPS_YLD0(6, R_AX)
	LEAQ	kv4m15_y(SB), AX
	VMOVUPS_YLD0(7, R_AX)
	MOVQ	8(SP), R9
	MOVQ	16(SP), BX
	LEAQ	(R9)(BX*1), R10
	LEAQ	(R9)(BX*2), R11
	VBROADCASTSS_YM0(13, R_R9)
	VBROADCASTSS_YM0(14, R_R10)
	VBROADCASTSS_YM0(15, R_R11)
	ADDQ	$4, R9
	ADDQ	$4, R10
	ADDQ	$4, R11
	LEAQ	64(SP), DI
	MOVL	56(SP), CX
adg_cvt3:
	PREFETCHNTA_R32(R_R9, 1536)
	PREFETCHNTA_R32(R_R10, 1536)
	PREFETCHNTA_R32(R_R11, 1536)
	VPMOVZXBD_YM0(0, R_R9)
	VPAND_Y(1, 0, 7); KV4_DEQ8_S(1, 13, R_DI, 0)
	VPSRLD_Y(0, 0, 0x4); KV4_DEQ8_S(0, 13, R_DI, 192)
	VPMOVZXBD_YM8(0, R_R9, 8)
	VPAND_Y(1, 0, 7); KV4_DEQ8_S(1, 13, R_DI, 96)
	VPSRLD_Y(0, 0, 0x4); KV4_DEQ8_S(0, 13, R_DI, 288)

	VPMOVZXBD_YM0(0, R_R10)
	VPAND_Y(1, 0, 7); KV4_DEQ8_S(1, 14, R_DI, 32)
	VPSRLD_Y(0, 0, 0x4); KV4_DEQ8_S(0, 14, R_DI, 224)
	VPMOVZXBD_YM8(0, R_R10, 8)
	VPAND_Y(1, 0, 7); KV4_DEQ8_S(1, 14, R_DI, 128)
	VPSRLD_Y(0, 0, 0x4); KV4_DEQ8_S(0, 14, R_DI, 320)

	VPMOVZXBD_YM0(0, R_R11)
	VPAND_Y(1, 0, 7); KV4_DEQ8_S(1, 15, R_DI, 64)
	VPSRLD_Y(0, 0, 0x4); KV4_DEQ8_S(0, 15, R_DI, 256)
	VPMOVZXBD_YM8(0, R_R11, 8)
	VPAND_Y(1, 0, 7); KV4_DEQ8_S(1, 15, R_DI, 160)
	VPSRLD_Y(0, 0, 0x4); KV4_DEQ8_S(0, 15, R_DI, 352)

	ADDQ	$16, R9
	ADDQ	$16, R10
	ADDQ	$16, R11
	ADDQ	$384, DI
	DECL	CX
	JNZ	adg_cvt3

	MOVQ	qs+8(FP), SI
	MOVQ	0(SP), DI
	MOVL	nq+24(FP), R14
	SHRL	$2, R14

adg_q4_3:
	MOVQ	0(SI), R10
	MOVQ	8(SI), R11
	MOVQ	16(SI), R12
	MOVQ	24(SI), R13
	LEAQ	64(SP), R9
	MOVL	40(SP), CX
	VXORPS_Y(4, 4, 4)
	VXORPS_Y(5, 5, 5)
	VXORPS_Y(6, 6, 6)
	VXORPS_Y(7, 7, 7)
	VXORPS_Y(8, 8, 8)
	VXORPS_Y(9, 9, 9)
	VXORPS_Y(10, 10, 10)
	VXORPS_Y(11, 11, 11)
	VXORPS_Y(12, 12, 12)
	VXORPS_Y(13, 13, 13)
	VXORPS_Y(14, 14, 14)
	VXORPS_Y(15, 15, 15)

adg_d3:
	VMOVUPS_YLD0(0, R_R9)
	VMOVUPS_YLD8(1, R_R9, 32)
	VMOVUPS_YLD8(2, R_R9, 64)
	VMOVUPS_YLD0(3, R_R10)
	VFMADD231PS_Y(4, 0, 3)
	VFMADD231PS_Y(5, 1, 3)
	VFMADD231PS_Y(6, 2, 3)
	VMOVUPS_YLD0(3, R_R11)
	VFMADD231PS_Y(7, 0, 3)
	VFMADD231PS_Y(8, 1, 3)
	VFMADD231PS_Y(9, 2, 3)
	VMOVUPS_YLS0(3, R_R12)
	VFMADD231PS_Y(10, 0, 3)
	VFMADD231PS_Y(11, 1, 3)
	VFMADD231PS_Y(12, 2, 3)
	VMOVUPS_YLD8(3, R_R13, 0)
	VFMADD231PS_Y(13, 0, 3)
	VFMADD231PS_Y(14, 1, 3)
	VFMADD231PS_Y(15, 2, 3)
	ADDQ	$96, R9
	ADDQ	$32, R10
	ADDQ	$32, R11
	ADDQ	$32, R12
	ADDQ	$32, R13
	DECL	CX
	JNZ	adg_d3

	MOVSS	scale+48(FP), X2
	VBROADCASTSS_XX(2, 2)
	MOVQ	24(SP), DX

#define ADG_REDUCE3(A, B, C) \
	VUNPCKLPS_Y(0, A, B); VUNPCKHPS_Y(1, A, B); VADDPS_Y(A, 0, 1); \
	VUNPCKLPS_Y(0, C, C); VUNPCKHPS_Y(1, C, C); VADDPS_Y(C, 0, 1); \
	VUNPCKLPD_Y(0, A, C); VUNPCKHPD_Y(1, A, C); VADDPS_Y(0, 0, 1); \
	VEXTRACTF128(1, 0, 0x1); VADDPS_X(0, 0, 1); VMULPS_X(0, 0, 2); \
	MOVSS X0, 0(DI); VEXTRACTPS_AX(0, 0x1); MOVL AX, 4(DI); VEXTRACTPS_AX(0, 0x2); MOVL AX, 8(DI); ADDQ DX, DI

	ADG_REDUCE3(4, 5, 6)
	ADG_REDUCE3(7, 8, 9)
	ADG_REDUCE3(10, 11, 12)
	ADG_REDUCE3(13, 14, 15)

	ADDQ	$32, SI
	DECL	R14
	JNZ	adg_q4_3

	ADDQ	$12, 0(SP)
	MOVQ	48(SP), AX
	ADDQ	AX, 8(SP)
	SUBL	$3, 32(SP)
	JMP	adg_p3

adg_p1_entry:
	CMPL	32(SP), $0
	JLE	adg_done

adg_p:
	LEAQ	kv4pos_y(SB), AX
	VMOVUPS_YLD0(6, R_AX)
	LEAQ	kv4m15_y(SB), AX
	VMOVUPS_YLD0(7, R_AX)
	MOVQ	8(SP), R9
	MOVSS	0(R9), X11
	MULSS	scale+48(FP), X11
	VBROADCASTSS_XX(11, 11)
	ADDQ	$4, R9
	LEAQ	64(SP), DI
	MOVL	56(SP), CX
adg_cvt1:
	VPMOVZXBD_YM0(0, R_R9)
	VPAND_Y(1, 0, 7); KV4_DEQ8_U(1, R_DI, 0)
	VPSRLD_Y(0, 0, 0x4); KV4_DEQ8_U(0, R_DI, 64)
	VPMOVZXBD_YM8(0, R_R9, 8)
	VPAND_Y(1, 0, 7); KV4_DEQ8_U(1, R_DI, 32)
	VPSRLD_Y(0, 0, 0x4); KV4_DEQ8_U(0, R_DI, 96)
	ADDQ	$16, R9
	ADDQ	$128, DI
	DECL	CX
	JNZ	adg_cvt1

	MOVQ	qs+8(FP), SI
	MOVQ	0(SP), DI
	MOVL	nq+24(FP), R14
	SHRL	$2, R14

adg_q4:
	MOVQ	0(SI), R10
	MOVQ	8(SI), R11
	MOVQ	16(SI), R12
	MOVQ	24(SI), R13
	LEAQ	64(SP), R9
	MOVL	40(SP), CX
	VXORPS_Y(12, 12, 12)
	VXORPS_Y(13, 13, 13)
	VXORPS_Y(14, 14, 14)
	VXORPS_Y(15, 15, 15)

adg_d:
	VMOVUPS_YLD0(0, R_R9)
	VFMADD231PS_YM0(12, 0, R_R10)
	VFMADD231PS_YM0(13, 0, R_R11)
	VFMADD231PS_YS0(14, 0, R_R12)
	VFMADD231PS_YM8(15, 0, R_R13, 0)
	ADDQ	$32, R9
	ADDQ	$32, R10
	ADDQ	$32, R11
	ADDQ	$32, R12
	ADDQ	$32, R13
	DECL	CX
	JNZ	adg_d

	VUNPCKLPS_Y(0, 12, 13)
	VUNPCKHPS_Y(1, 12, 13)
	VADDPS_Y(12, 0, 1)
	VUNPCKLPS_Y(0, 14, 15)
	VUNPCKHPS_Y(1, 14, 15)
	VADDPS_Y(14, 0, 1)
	VUNPCKLPD_Y(0, 12, 14)
	VUNPCKHPD_Y(1, 12, 14)
	VADDPS_Y(0, 0, 1)
	VEXTRACTF128(1, 0, 0x1)
	VADDPS_X(0, 0, 1)
	VMULPS_X(0, 0, 11)

	MOVQ	24(SP), DX
	MOVSS	X0, 0(DI)
	VEXTRACTPS_AX(0, 0x1)
	MOVL	AX, (DI)(DX*1)
	LEAQ	(DI)(DX*2), BX
	VEXTRACTPS_AX(0, 0x2)
	MOVL	AX, 0(BX)
	VEXTRACTPS_AX(0, 0x3)
	MOVL	AX, (BX)(DX*1)
	LEAQ	(BX)(DX*2), DI

	ADDQ	$32, SI
	DECL	R14
	JNZ	adg_q4

	ADDQ	$4, 0(SP)
	MOVQ	16(SP), AX
	ADDQ	AX, 8(SP)
	DECL	32(SP)
	JNZ	adg_p

adg_done:
	VZEROUPPER
	RET

TEXT attnacckv4gqa_avx2(SB), 0, $16448
	MOVQ	BP, 0(SP)
	MOVL	dhead+40(FP), AX
	TESTL	AX, AX
	JLE	aag_done
	MOVQ	AX, BX
	SHRQ	$1, BX
	ADDQ	$4, BX
	MOVQ	BX, 8(SP)		/* vstride = (dhead >> 1) + 4 bytes */
	SHLQ	$2, AX
	MOVQ	AX, 40(SP)		/* dhead * 4 bytes */
	MOVL	npos+32(FP), AX
	TESTL	AX, AX
	JLE	aag_done
	SHLQ	$2, AX
	MOVQ	AX, 16(SP)		/* pstride = npos * 4 bytes */
	MOVL	nq+24(FP), AX
	SHRL	$2, AX
	TESTL	AX, AX
	JLE	aag_done
	MOVQ	$0, 24(SP)		/* doff_bytes */
	MOVQ	$0, 32(SP)		/* voff_bytes */

aag_d:
	/* Dequantize V[0..npos-1][d..d+15] Q4 Lloyd-Max -> F32 once into 64(SP) (<=16 KB L1D) */
	LEAQ	kv4pos_y(SB), AX
	VMOVUPS_YLD0(6, R_AX)
	LEAQ	kv4m15_y(SB), AX
	VMOVUPS_YLD0(7, R_AX)
	MOVQ	vbase+8(FP), R9
	LEAQ	4(R9), R8
	ADDQ	32(SP), R8
	MOVQ	8(SP), BX
	LEAQ	64(SP), DI
	MOVL	npos+32(FP), CX
	MOVQ	24(SP), AX
	TESTQ	$64, AX
	JNZ	aag_cvt_hi

aag_cvt_lo:
	PREFETCHT0_R32(R_R9, 2048)
	VBROADCASTSS_YM0(3, R_R9)
	VPMOVZXBD_YM0(4, R_R8)
	VPMOVZXBD_YM8(5, R_R8, 8)
	VPAND_Y(4, 4, 7)
	VPAND_Y(5, 5, 7)
	VPERMPS_Y(0, 4, 6)
	VPERMPS_Y(1, 5, 6)
	VPSRLD_Y(4, 4, 0x3)
	VPSLLD_Y(4, 4, 0x1f)
	VXORPS_Y(4, 0, 4)
	VMULPS_Y(4, 4, 3)
	VPSRLD_Y(5, 5, 0x3)
	VPSLLD_Y(5, 5, 0x1f)
	VXORPS_Y(5, 1, 5)
	VMULPS_Y(5, 5, 3)
	VMOVUPS_YST0(R_DI, 4)
	VMOVUPS_YST8(R_DI, 32, 5)
	ADDQ	BX, R9
	ADDQ	BX, R8
	ADDQ	$64, DI
	DECL	CX
	JNZ	aag_cvt_lo
	JMP	aag_cvt_done

aag_cvt_hi:
	PREFETCHT0_R32(R_R9, 2048)
	VBROADCASTSS_YM0(3, R_R9)
	VPMOVZXBD_YM0(4, R_R8)
	VPMOVZXBD_YM8(5, R_R8, 8)
	VPSRLD_Y(4, 4, 0x4)
	VPSRLD_Y(5, 5, 0x4)
	VPERMPS_Y(0, 4, 6)
	VPERMPS_Y(1, 5, 6)
	VPSRLD_Y(4, 4, 0x3)
	VPSLLD_Y(4, 4, 0x1f)
	VXORPS_Y(4, 0, 4)
	VMULPS_Y(4, 4, 3)
	VPSRLD_Y(5, 5, 0x3)
	VPSLLD_Y(5, 5, 0x1f)
	VXORPS_Y(5, 1, 5)
	VMULPS_Y(5, 5, 3)
	VMOVUPS_YST0(R_DI, 4)
	VMOVUPS_YST8(R_DI, 32, 5)
	ADDQ	BX, R9
	ADDQ	BX, R8
	ADDQ	$64, DI
	DECL	CX
	JNZ	aag_cvt_hi

aag_cvt_done:

	MOVQ	0(SP), SI
	MOVQ	probs+16(FP), R14
	MOVL	nq+24(FP), R15
	SHRL	$2, R15
	MOVQ	24(SP), AX

aag_q4:
	MOVQ	0(SI), R10
	ADDQ	AX, R10
	MOVQ	8(SI), R11
	ADDQ	AX, R11
	MOVQ	16(SI), R12
	ADDQ	AX, R12
	MOVQ	24(SI), R13
	ADDQ	AX, R13
	VMOVUPS_YLD0(8, R_R10)
	VMOVUPS_YLD8(9, R_R10, 32)
	VMOVUPS_YLD0(10, R_R11)
	VMOVUPS_YLD8(11, R_R11, 32)
	VMOVUPS_YLS0(12, R_R12)
	VMOVUPS_YLS8(13, R_R12, 32)
	VMOVUPS_YLD8(14, R_R13, 0)
	VMOVUPS_YLD8(15, R_R13, 32)

	LEAQ	64(SP), R9
	MOVQ	16(SP), DX
	MOVQ	R14, R10
	LEAQ	(R14)(DX*1), R11
	LEAQ	(R14)(DX*2), R12
	LEAQ	(R12)(DX*1), R13
	MOVL	npos+32(FP), CX
	SHRL	$1, CX
	TESTL	CX, CX
	JZ	aag_p1_chk

#define AAG_STEP(V0, V1, B0, B1, B2, B3) \
	V0; V1; B0; B1; B2; B3; \
	VFMADD231PS_Y(8, 0, 4);  VFMADD231PS_Y(9, 0, 5); \
	VFMADD231PS_Y(10, 1, 4); VFMADD231PS_Y(11, 1, 5); \
	VFMADD231PS_Y(12, 2, 4); VFMADD231PS_Y(13, 2, 5); \
	VFMADD231PS_Y(14, 3, 4); VFMADD231PS_Y(15, 3, 5)

aag_p2:
	AAG_STEP(VMOVUPS_YLD0(4, R_R9),     VMOVUPS_YLD8(5, R_R9, 32), VBROADCASTSS_YM0(0, R_R10),    VBROADCASTSS_YM0(1, R_R11),    VBROADCASTSS_YS0(2, R_R12),    VBROADCASTSS_YM8(3, R_R13, 0))
	AAG_STEP(VMOVUPS_YLD8(4, R_R9, 64), VMOVUPS_YLD8(5, R_R9, 96), VBROADCASTSS_YM8(0, R_R10, 4), VBROADCASTSS_YM8(1, R_R11, 4), VBROADCASTSS_YS8(2, R_R12, 4), VBROADCASTSS_YM8(3, R_R13, 4))
	ADDQ	$128, R9; ADDQ $8, R10; ADDQ $8, R11; ADDQ $8, R12; ADDQ $8, R13
	DECL	CX
	JNZ	aag_p2

aag_p1_chk:
	MOVL	npos+32(FP), CX
	ANDL	$1, CX
	JZ	aag_store
	AAG_STEP(VMOVUPS_YLD0(4, R_R9),     VMOVUPS_YLD8(5, R_R9, 32), VBROADCASTSS_YM0(0, R_R10),    VBROADCASTSS_YM0(1, R_R11),    VBROADCASTSS_YS0(2, R_R12),    VBROADCASTSS_YM8(3, R_R13, 0))

aag_store:
	MOVQ	24(SP), AX
	MOVQ	0(SI), R10
	ADDQ	AX, R10
	MOVQ	8(SI), R11
	ADDQ	AX, R11
	MOVQ	16(SI), R12
	ADDQ	AX, R12
	MOVQ	24(SI), R13
	ADDQ	AX, R13
	VMOVUPS_YST0(R_R10, 8)
	VMOVUPS_YST8(R_R10, 32, 9)
	VMOVUPS_YST0(R_R11, 10)
	VMOVUPS_YST8(R_R11, 32, 11)
	VMOVUPS_YSS0(R_R12, 12)
	VMOVUPS_YSS8(R_R12, 32, 13)
	VMOVUPS_YST8(R_R13, 0, 14)
	VMOVUPS_YST8(R_R13, 32, 15)

	ADDQ	$32, SI
	MOVQ	16(SP), DX
	LEAQ	(R14)(DX*4), R14
	DECL	R15
	JNZ	aag_q4

	MOVQ	24(SP), AX
	TESTQ	$64, AX
	JZ	aag_novinc
	ADDQ	$16, 32(SP)
aag_novinc:
	ADDQ	$64, 24(SP)
	MOVQ	24(SP), AX
	CMPQ	AX, 40(SP)
	JL	aag_d

aag_done:
	VZEROUPPER
	RET

/*
 * float attnsmvec_avx2(float *p, int n, float mval)
 * Vectorized p[i] = exp(p[i] - mval) for i in [0, n & ~7), returning partial sum.
 * Caller handles the 0..7 scalar tail.
 */
TEXT attnsmvec_avx2(SB), 0, $0
	MOVQ	BP, R11
	MOVL	n+8(FP), BX
	SHRL	$3, BX
	VXORPS_Y(15, 15, 15)
	TESTL	BX, BX
	JZ	asv_done

	MOVSS	mval+16(FP), X0
	VBROADCASTSS_YX(0, 0)
	MOVUPS	min_clamp(SB), X9
	VBROADCASTSS_YX(9, 9)
	MOVUPS	log2e(SB), X10
	VBROADCASTSS_YX(10, 10)
	MOVUPS	one(SB), X12
	VBROADCASTSS_YX(12, 12)
	MOVUPS	bias_127(SB), X13
	VBROADCASTSS_YX(13, 13)
	MOVUPS	c4(SB), X6
	VBROADCASTSS_YX(6, 6)
	MOVUPS	c3(SB), X7
	VBROADCASTSS_YX(7, 7)
	MOVUPS	c2(SB), X11
	VBROADCASTSS_YX(11, 11)
	MOVUPS	c1(SB), X3
	VBROADCASTSS_YX(3, 3)

asv_loop:
	VMOVUPS_YLD0(1, R_R11)
	VSUBPS_Y(1, 1, 0)
	VMAXPS_Y(1, 1, 9)
	VMULPS_Y(2, 1, 10)
	VROUNDPS_Y(5, 2, 0x8)
	VCVTPS2DQ_Y(4, 5)
	VSUBPS_Y(2, 2, 5)

	VMOVAPS_Y(5, 6)
	VFMADD213PS_Y(5, 2, 7)
	VFMADD213PS_Y(5, 2, 11)
	VFMADD213PS_Y(5, 2, 3)
	VFMADD213PS_Y(5, 2, 12)

	VPADDD_Y(4, 4, 13)
	VPSLLD_Y(4, 4, 0x17)
	VMULPS_Y(5, 5, 4)

	VMOVUPS_YST0(R_R11, 5)
	VADDPS_Y(15, 15, 5)

	ADDQ	$32, R11
	DECL	BX
	JNZ	asv_loop

asv_done:
	HSUM_Y(15)
	MOVSS	X15, X0
	VZEROUPPER
	RET

/* ---------- V3 N16K4 / N8K4 / ActLUT AVX2 Constants ---------- */
DATA v3_ones16(SB)/4, $0x00010001
GLOBL v3_ones16(SB), $4
DATA v3_m0f(SB)/4, $0x0f0f0f0f
DATA v3_m0f+4(SB)/4, $0x0f0f0f0f
DATA v3_m0f+8(SB)/4, $0x0f0f0f0f
DATA v3_m0f+12(SB)/4, $0x0f0f0f0f
GLOBL v3_m0f(SB), $16
DATA v3_b80(SB)/4, $0x80808080
DATA v3_b80+4(SB)/4, $0x80808080
DATA v3_b80+8(SB)/4, $0x80808080
DATA v3_b80+12(SB)/4, $0x80808080
DATA v3_b80+16(SB)/4, $0x80808080
DATA v3_b80+20(SB)/4, $0x80808080
DATA v3_b80+24(SB)/4, $0x80808080
DATA v3_b80+28(SB)/4, $0x80808080
GLOBL v3_b80(SB), $32
DATA v3_ones8(SB)/4, $0x01010101
DATA v3_ones8+4(SB)/4, $0x01010101
DATA v3_ones8+8(SB)/4, $0x01010101
DATA v3_ones8+12(SB)/4, $0x01010101
DATA v3_ones8+16(SB)/4, $0x01010101
DATA v3_ones8+20(SB)/4, $0x01010101
DATA v3_ones8+24(SB)/4, $0x01010101
DATA v3_ones8+28(SB)/4, $0x01010101
GLOBL v3_ones8(SB), $32
DATA v3_bias4096(SB)/4, $0x10001000
GLOBL v3_bias4096(SB), $4
DATA v3_rhtscale(SB)/4, $0x3e3504f3
GLOBL v3_rhtscale(SB), $4
DATA v3_m07_32(SB)/4, $0x00000007
DATA v3_m07_32+4(SB)/4, $0x00000007
DATA v3_m07_32+8(SB)/4, $0x00000007
DATA v3_m07_32+12(SB)/4, $0x00000007
DATA v3_m07_32+16(SB)/4, $0x00000007
DATA v3_m07_32+20(SB)/4, $0x00000007
DATA v3_m07_32+24(SB)/4, $0x00000007
DATA v3_m07_32+28(SB)/4, $0x00000007
GLOBL v3_m07_32(SB), $32
DATA v3_shuf16_z7(SB)/4, $0xffff0100
DATA v3_shuf16_z7+4(SB)/4, $0xffff0201
DATA v3_shuf16_z7+8(SB)/4, $0xffff0403
DATA v3_shuf16_z7+12(SB)/4, $0xffff0504
DATA v3_shuf16_z7+16(SB)/4, $0xffff0100
DATA v3_shuf16_z7+20(SB)/4, $0xffff0201
DATA v3_shuf16_z7+24(SB)/4, $0xffff0403
DATA v3_shuf16_z7+28(SB)/4, $0xffff0504
GLOBL v3_shuf16_z7(SB), $32
DATA v3_shodd_z7(SB)/4, $0x00000000
DATA v3_shodd_z7+4(SB)/4, $0x00000004
DATA v3_shodd_z7+8(SB)/4, $0x00000000
DATA v3_shodd_z7+12(SB)/4, $0x00000004
DATA v3_shodd_z7+16(SB)/4, $0x00000000
DATA v3_shodd_z7+20(SB)/4, $0x00000004
DATA v3_shodd_z7+24(SB)/4, $0x00000000
DATA v3_shodd_z7+28(SB)/4, $0x00000004
GLOBL v3_shodd_z7(SB), $32
DATA v3_shsg_2d5h(SB)/4, $0x00000000
DATA v3_shsg_2d5h+4(SB)/4, $0x01010101
DATA v3_shsg_2d5h+8(SB)/4, $0x02020202
DATA v3_shsg_2d5h+12(SB)/4, $0x03030303
DATA v3_shsg_2d5h+16(SB)/4, $0x00000000
DATA v3_shsg_2d5h+20(SB)/4, $0x01010101
DATA v3_shsg_2d5h+24(SB)/4, $0x02020202
DATA v3_shsg_2d5h+28(SB)/4, $0x03030303
GLOBL v3_shsg_2d5h(SB), $32
DATA v3_bmask_2d5h(SB)/4, $0x40100401
DATA v3_bmask_2d5h+4(SB)/4, $0x40100401
DATA v3_bmask_2d5h+8(SB)/4, $0x40100401
DATA v3_bmask_2d5h+12(SB)/4, $0x40100401
DATA v3_bmask_2d5h+16(SB)/4, $0x80200802
DATA v3_bmask_2d5h+20(SB)/4, $0x80200802
DATA v3_bmask_2d5h+24(SB)/4, $0x80200802
DATA v3_bmask_2d5h+28(SB)/4, $0x80200802
GLOBL v3_bmask_2d5h(SB), $32

/* void v3rht32_avx2(float *dst, float *src) — Zen 1 clean 32-pt RHT */
TEXT v3rht32_avx2(SB), 0, $0
	MOVQ BP, DI
	MOVQ src+8(FP), SI
	LEAQ v3_rhtscale(SB), AX
	VBROADCASTSS_YM0(7, R_AX)
	VMOVUPS_YLD0(0, R_SI)
	VMOVUPS_YLD8(1, R_SI, 32)
	VMOVUPS_YLD8(2, R_SI, 64)
	VMOVUPS_YLD8(3, R_SI, 96)
	/* Stage 1: stride 16 */
	VADDPS_Y(4, 0, 2)
	VSUBPS_Y(2, 0, 2)
	VADDPS_Y(5, 1, 3)
	VSUBPS_Y(3, 1, 3)
	/* Stage 2: stride 8 */
	VADDPS_Y(0, 4, 5)
	VSUBPS_Y(1, 4, 5)
	VADDPS_Y(4, 2, 3)
	VSUBPS_Y(3, 2, 3)
	VMOVAPS_Y(2, 4)
	/* Stage 3: stride 4 (VEXTRACTF128 + 128b ADD/SUB + VINSERTF128, 0 VPERM2F128) */
	VEXTRACTF128(4, 0, 0x1); VADDPS_X(5, 0, 4); VSUBPS_X(4, 0, 4); VINSERTF128(0, 5, 4, 0x1)
	VEXTRACTF128(4, 1, 0x1); VADDPS_X(5, 1, 4); VSUBPS_X(4, 1, 4); VINSERTF128(1, 5, 4, 0x1)
	VEXTRACTF128(4, 2, 0x1); VADDPS_X(5, 2, 4); VSUBPS_X(4, 2, 4); VINSERTF128(2, 5, 4, 0x1)
	VEXTRACTF128(4, 3, 0x1); VADDPS_X(5, 3, 4); VSUBPS_X(4, 3, 4); VINSERTF128(3, 5, 4, 0x1)
	/* Stage 4: stride 2 */
	VSHUFPS_Y(4, 0, 0, 0x4e); VADDPS_Y(5, 0, 4); VSUBPS_Y(4, 4, 0); VBLENDPS_Y(0, 5, 4, 0xcc)
	VSHUFPS_Y(4, 1, 1, 0x4e); VADDPS_Y(5, 1, 4); VSUBPS_Y(4, 4, 1); VBLENDPS_Y(1, 5, 4, 0xcc)
	VSHUFPS_Y(4, 2, 2, 0x4e); VADDPS_Y(5, 2, 4); VSUBPS_Y(4, 4, 2); VBLENDPS_Y(2, 5, 4, 0xcc)
	VSHUFPS_Y(4, 3, 3, 0x4e); VADDPS_Y(5, 3, 4); VSUBPS_Y(4, 4, 3); VBLENDPS_Y(3, 5, 4, 0xcc)
	/* Stage 5: stride 1 */
	VSHUFPS_Y(4, 0, 0, 0xb1); VADDPS_Y(5, 0, 4); VSUBPS_Y(4, 4, 0); VBLENDPS_Y(0, 5, 4, 0xaa)
	VSHUFPS_Y(4, 1, 1, 0xb1); VADDPS_Y(5, 1, 4); VSUBPS_Y(4, 4, 1); VBLENDPS_Y(1, 5, 4, 0xaa)
	VSHUFPS_Y(4, 2, 2, 0xb1); VADDPS_Y(5, 2, 4); VSUBPS_Y(4, 4, 2); VBLENDPS_Y(2, 5, 4, 0xaa)
	VSHUFPS_Y(4, 3, 3, 0xb1); VADDPS_Y(5, 3, 4); VSUBPS_Y(4, 4, 3); VBLENDPS_Y(3, 5, 4, 0xaa)
	/* Scale by 1/sqrt(32) and store */
	VMULPS_Y(0, 0, 7); VMOVUPS_YST0(R_DI, 0)
	VMULPS_Y(1, 1, 7); VMOVUPS_YST8(R_DI, 32, 1)
	VMULPS_Y(2, 2, 7); VMOVUPS_YST8(R_DI, 64, 2)
	VMULPS_Y(3, 3, 7); VMOVUPS_YST8(R_DI, 96, 3)
	VZEROUPPER
	RET

/* ---------- Shared V3 AVX2 kernel templates ---------- */
#define V3_ZERO_FACC_1 VXORPS_Y(8, 8, 8)
#define V3_ZERO_FACC_4 VXORPS_Y(8, 8, 8); VXORPS_Y(9, 9, 9); VXORPS_Y(10, 10, 10); VXORPS_Y(11, 11, 11)
#define V3_ZERO_IACC_1 VPXOR_Y(12, 12, 12)
#define V3_ZERO_IACC_4 VPXOR_Y(12, 12, 12); VPXOR_Y(13, 13, 13); VPXOR_Y(14, 14, 14); VPXOR_Y(15, 15, 15)
#define V3_LOAD_X_1    MOVQ 0(SI), R9; ADDQ AX, R9
#define V3_LOAD_X_4    MOVQ 0(SI), R9; ADDQ AX, R9; MOVQ 8(SI), R10; ADDQ AX, R10; MOVQ 16(SI), R11; ADDQ AX, R11; MOVQ 24(SI), R12; ADDQ AX, R12
#define V3_HSTORE_1    MOVQ 0(SI), AX; ADDQ DX, AX; VMOVUPS_YST0(R_AX, 8)
#define V3_HSTORE_4    MOVQ 0(SI), AX; ADDQ DX, AX; VMOVUPS_YST0(R_AX, 8); MOVQ 8(SI), AX; ADDQ DX, AX; VMOVUPS_YST0(R_AX, 9); MOVQ 16(SI), AX; ADDQ DX, AX; VMOVUPS_YST0(R_AX, 10); MOVQ 24(SI), AX; ADDQ DX, AX; VMOVUPS_YST0(R_AX, 11)

#define V3_DOT4(W, R, B0, B128, ACC) \
	B0(1, R); B128(2, R, 128); VPSIGNB_Y(3, W, 1); VPMADDUBSW_Y(3, 2, 3); VPMADDWD_Y(3, 3, 7); VPADDD_Y(ACC, ACC, 3)
#define V3_DOT4B(W, R, B4, B132, ACC) \
	B4(1, R, 4); B132(2, R, 132); VPSIGNB_Y(3, W, 1); VPMADDUBSW_Y(3, 2, 3); VPMADDWD_Y(3, 3, 7); VPADDD_Y(ACC, ACC, 3)

#define V3_Q8TOK_1 \
	V3_DOT4(0, R_R9, VPBROADCASTD_YM0, VPBROADCASTD_YM32, 12); ADDQ $4, R9
#define V3_Q8TOK_4 \
	V3_DOT4(0, R_R9,  VPBROADCASTD_YM0, VPBROADCASTD_YM32, 12); ADDQ $4, R9; \
	V3_DOT4(0, R_R10, VPBROADCASTD_YM0, VPBROADCASTD_YM32, 13); ADDQ $4, R10; \
	V3_DOT4(0, R_R11, VPBROADCASTD_YM0, VPBROADCASTD_YM32, 14); ADDQ $4, R11; \
	V3_DOT4(0, R_R12, VPBROADCASTD_YS0, VPBROADCASTD_YS32, 15); ADDQ $4, R12

#define V3_Q8D16_T0(R, B0, B128, ALO, AHI) \
	B0(1, R); B128(2, R, 128); \
	VPSIGNB_Y(3, 0, 1); VPSIGNB_Y(5, 4, 1); \
	VPMADDUBSW_Y(3, 2, 3); VPMADDUBSW_Y(5, 2, 5); \
	VPMADDWD_Y(3, 3, 7); VPMADDWD_Y(5, 5, 7); \
	VPADDD_Y(ALO, ALO, 3); VPADDD_Y(AHI, AHI, 5)

#define V3_Q8D16_T1(R, B4, B132, ALO, AHI) \
	B4(1, R, 4); B132(2, R, 132); \
	VPSIGNB_Y(3, 0, 1); VPSIGNB_Y(5, 4, 1); \
	VPMADDUBSW_Y(3, 2, 3); VPMADDUBSW_Y(5, 2, 5); \
	VPMADDWD_Y(3, 3, 7); VPMADDWD_Y(5, 5, 7); \
	VPADDD_Y(ALO, ALO, 3); VPADDD_Y(AHI, AHI, 5)

#define V3_Q8D16_4_S0 \
	V3_Q8D16_T0(R_R9,  VPBROADCASTD_YM0, VPBROADCASTD_YM32,  8, 12); \
	V3_Q8D16_T0(R_R10, VPBROADCASTD_YM0, VPBROADCASTD_YM32,  9, 13); \
	V3_Q8D16_T0(R_R11, VPBROADCASTD_YM0, VPBROADCASTD_YM32, 10, 14); \
	V3_Q8D16_T0(R_R12, VPBROADCASTD_YS0, VPBROADCASTD_YS32, 11, 15)

#define V3_Q8D16_4_S1 \
	V3_Q8D16_T1(R_R9,  VPBROADCASTD_YM8, VPBROADCASTD_YM32,  8, 12); \
	V3_Q8D16_T1(R_R10, VPBROADCASTD_YM8, VPBROADCASTD_YM32,  9, 13); \
	V3_Q8D16_T1(R_R11, VPBROADCASTD_YM8, VPBROADCASTD_YM32, 10, 14); \
	V3_Q8D16_T1(R_R12, VPBROADCASTD_YS8, VPBROADCASTD_YS32, 11, 15)

#define V3_Q8EPI16_T(OFF, ILO, IHI, FLO, FHI) \
	MOVQ OFF(SI), R9; ADDQ AX, R9; VBROADCASTSS_YM0(1, R_R9); \
	VMULPS_Y(2, 1, 4); VCVTDQ2PS_Y(0, ILO); VMOVUPS_YLS32(3, R_SP, FLO); VFMADD231PS_Y(3, 0, 2); VMOVUPS_YSS32(R_SP, FLO, 3); \
	VMULPS_Y(2, 1, 5); VCVTDQ2PS_Y(0, IHI); VMOVUPS_YLS32(3, R_SP, FHI); VFMADD231PS_Y(3, 0, 2); VMOVUPS_YSS32(R_SP, FHI, 3)

/* void v3q8pack_avx2(void *xb, float *xr, int len) */
TEXT v3q8pack_avx2(SB), 0, $0
	MOVQ	xr+8(FP), SI
	MOVL	len+16(FP), DX
	MOVL	$0x7fffffff, AX
	MOVD	AX, X15
	VPBROADCASTD_YX(15, 15)
	VXORPS_Y(0, 0, 0)
	MOVQ	SI, R8
	MOVQ	$4, CX
q8p_max:
	VMOVUPS_YLD0(1, R_R8);      VANDPS_Y(1, 1, 15); VMAXPS_Y(0, 0, 1)
	VMOVUPS_YLD8(2, R_R8, 32);  VANDPS_Y(2, 2, 15); VMAXPS_Y(0, 0, 2)
	VMOVUPS_YLD8(3, R_R8, 64);  VANDPS_Y(3, 3, 15); VMAXPS_Y(0, 0, 3)
	VMOVUPS_YLD8(4, R_R8, 96);  VANDPS_Y(4, 4, 15); VMAXPS_Y(0, 0, 4)
	ADDQ	$128, R8
	DECQ	CX
	JNZ	q8p_max
	VEXTRACTF128(1, 0, 1)
	VMAXPS_X(0, 0, 1)
	VSHUFPS_X(1, 0, 0, 0x4E)
	VMAXPS_X(0, 0, 1)
	VSHUFPS_X(1, 0, 0, 0xB1)
	VMAXPS_X(0, 0, 1)
	VBROADCASTSS_YX(0, 0)
	MOVL	$0x42fe0000, AX		/* +127.0f */
	MOVD	AX, X11
	VBROADCASTSS_YX(11, 11)
	MOVL	$0xc2fe0000, AX		/* -127.0f */
	MOVD	AX, X12
	VBROADCASTSS_YX(12, 12)
	VDIVPS_Y(1, 0, 11)		/* d = m / 127.0f */
	MOVSS	X1, 0(BP)
	CMPL	DX, $64
	JLE	q8p_d1z
	MOVSS	X1, 4(BP)
	JMP	q8p_id
q8p_d1z:
	MOVL	$0, 4(BP)
q8p_id:
	VEXTRACTPS_AX(1, 0)
	CMPL	AX, $0x0d9392ee		/* 1e-30f */
	JBE	q8p_idz
	MOVUPS	one(SB), X10
	VBROADCASTSS_YX(10, 10)
	VDIVPS_Y(10, 10, 1)		/* id = 1.0f / d */
	JMP	q8p_pack
q8p_idz:
	VXORPS_Y(10, 10, 10)
q8p_pack:
	LEAQ	v3_ones8(SB), AX;  VMOVDQU_YLD0(13, R_AX)
	LEAQ	v3_ones16(SB), AX; VPBROADCASTW_YM0(14, R_AX)
	MOVQ	SI, R8
	LEAQ	16(BP), R9
	LEAQ	144(BP), R10
	LEAQ	8(BP), R11
	MOVQ	$2, CX
q8p_half:
	VMOVUPS_YLD0(0, R_R8);     VMULPS_Y(0, 0, 10); VMINPS_Y(0, 0, 11); VMAXPS_Y(0, 0, 12); VCVTPS2DQ_Y(0, 0)
	VMOVUPS_YLD8(1, R_R8, 32); VMULPS_Y(1, 1, 10); VMINPS_Y(1, 1, 11); VMAXPS_Y(1, 1, 12); VCVTPS2DQ_Y(1, 1)
	VMOVUPS_YLD8(2, R_R8, 64); VMULPS_Y(2, 2, 10); VMINPS_Y(2, 2, 11); VMAXPS_Y(2, 2, 12); VCVTPS2DQ_Y(2, 2)
	VMOVUPS_YLD8(3, R_R8, 96); VMULPS_Y(3, 3, 10); VMINPS_Y(3, 3, 11); VMAXPS_Y(3, 3, 12); VCVTPS2DQ_Y(3, 3)
	VPACKSSDW_Y(0, 0, 1); VPERMQ_Y(0, 0, 0xD8)
	VPACKSSDW_Y(2, 2, 3); VPERMQ_Y(2, 2, 0xD8)
	VPACKSSWB_Y(8, 0, 2); VPERMQ_Y(8, 8, 0xD8)
	VMOVDQU_YST0(R_R9, 8)
	VPABSB_Y(9, 8)
	VMOVDQU_YST0(R_R10, 9)
	VPMADDUBSW_Y(6, 13, 8)
	ADDQ	$128, R8
	VMOVUPS_YLD0(0, R_R8);     VMULPS_Y(0, 0, 10); VMINPS_Y(0, 0, 11); VMAXPS_Y(0, 0, 12); VCVTPS2DQ_Y(0, 0)
	VMOVUPS_YLD8(1, R_R8, 32); VMULPS_Y(1, 1, 10); VMINPS_Y(1, 1, 11); VMAXPS_Y(1, 1, 12); VCVTPS2DQ_Y(1, 1)
	VMOVUPS_YLD8(2, R_R8, 64); VMULPS_Y(2, 2, 10); VMINPS_Y(2, 2, 11); VMAXPS_Y(2, 2, 12); VCVTPS2DQ_Y(2, 2)
	VMOVUPS_YLD8(3, R_R8, 96); VMULPS_Y(3, 3, 10); VMINPS_Y(3, 3, 11); VMAXPS_Y(3, 3, 12); VCVTPS2DQ_Y(3, 3)
	VPACKSSDW_Y(0, 0, 1); VPERMQ_Y(0, 0, 0xD8)
	VPACKSSDW_Y(2, 2, 3); VPERMQ_Y(2, 2, 0xD8)
	VPACKSSWB_Y(8, 0, 2); VPERMQ_Y(8, 8, 0xD8)
	VMOVDQU_YST8(R_R9, 32, 8)
	VPABSB_Y(9, 8)
	VMOVDQU_YST8(R_R10, 32, 9)
	VPMADDUBSW_Y(7, 13, 8)
	VPADDW_Y(6, 6, 7)
	VPMADDWD_Y(6, 6, 14)
	VEXTRACTI128(7, 6, 1)
	VPADDD_X(6, 6, 7)
	VPSHUFD_X(7, 6, 0x4E)
	VPADDD_X(6, 6, 7)
	VPSHUFD_X(7, 6, 0xB1)
	VPADDD_X(6, 6, 7)
	VEXTRACTPS_AX(6, 0)
	MOVL	AX, 0(R11)
	ADDQ	$128, R8
	ADDQ	$64, R9
	ADDQ	$64, R10
	ADDQ	$4, R11
	DECQ	CX
	JNZ	q8p_half
	VZEROUPPER
	RET

/* void v3d25hpack_avx2(schar *outb, float *d_out, float *xr, float *cx, float *cy) */
TEXT v3d25hpack_avx2(SB), 0, $2048
	MOVQ	BP, DI
	MOVQ	d_out+8(FP), R10
	MOVQ	xr+16(FP), SI
	MOVQ	cx+24(FP), AX
	VMOVUPS_YLD0(10, R_AX)
	VMOVUPS_YLD8(11, R_AX, 32)
	MOVQ	cy+32(FP), AX
	VMOVUPS_YLD0(12, R_AX)
	VMOVUPS_YLD8(13, R_AX, 32)
	MOVL	$0x7fffffff, AX
	MOVD	AX, X14
	VPBROADCASTD_YX(14, 14)
	VXORPS_Y(15, 15, 15)
	MOVQ	SP, R8
	MOVQ	$32, CX
d5p_p1:
	VBROADCASTSS_YM0(0, R_SI)
	VBROADCASTSS_YM8(1, R_SI, 4)
	VMULPS_Y(2, 0, 10); VFMADD231PS_Y(2, 1, 12); VMOVUPS_YST0(R_R8, 2)
	VMULPS_Y(3, 0, 11); VFMADD231PS_Y(3, 1, 13); VMOVUPS_YST8(R_R8, 32, 3)
	VANDPS_Y(2, 2, 14); VMAXPS_Y(15, 15, 2)
	VANDPS_Y(3, 3, 14); VMAXPS_Y(15, 15, 3)
	ADDQ	$8, SI
	ADDQ	$64, R8
	DECQ	CX
	JNZ	d5p_p1
	VEXTRACTF128(1, 15, 1)
	VMAXPS_X(0, 15, 1)
	VSHUFPS_X(1, 0, 0, 0x4E)
	VMAXPS_X(0, 0, 1)
	VSHUFPS_X(1, 0, 0, 0xB1)
	VMAXPS_X(0, 0, 1)
	VBROADCASTSS_YX(0, 0)
	MOVL	$0x42fe0000, AX		/* +127.0f */
	MOVD	AX, X11
	VBROADCASTSS_YX(11, 11)
	MOVL	$0xc2fe0000, AX		/* -127.0f */
	MOVD	AX, X12
	VBROADCASTSS_YX(12, 12)
	VDIVPS_Y(1, 0, 11)		/* d = am / 127.0f */
	MOVSS	X1, 0(R10)
	VEXTRACTPS_AX(0, 0)
	CMPL	AX, $0x26800000		/* ~1e-15f */
	JBE	d5p_idz
	VDIVPS_Y(10, 11, 0)		/* invd = 127.0f / am */
	JMP	d5p_p2prep
d5p_idz:
	VXORPS_Y(10, 10, 10)
d5p_p2prep:
	MOVQ	SP, R8
	MOVQ	$32, CX
d5p_p2:
	VMOVUPS_YLD0(0, R_R8);     VMULPS_Y(0, 0, 10); VMINPS_Y(0, 0, 11); VMAXPS_Y(0, 0, 12); VCVTPS2DQ_Y(0, 0)
	VMOVUPS_YLD8(1, R_R8, 32); VMULPS_Y(1, 1, 10); VMINPS_Y(1, 1, 11); VMAXPS_Y(1, 1, 12); VCVTPS2DQ_Y(1, 1)
	VPACKSSDW_Y(0, 0, 1)
	VPERMQ_Y(0, 0, 0xD8)
	VEXTRACTI128(1, 0, 1)
	VPACKSSWB_X(0, 0, 1)
	VMOVDQU_XST0(R_DI, 0)
	ADDQ	$64, R8
	ADDQ	$16, DI
	DECQ	CX
	JNZ	d5p_p2
	VZEROUPPER
	RET

#define AVX2_SIGMOID_INIT \
	MOVL $0x41a00000, AX; MOVD AX, X8;  VBROADCASTSS_YX(8, 8); \
	MOVL $0xc1a00000, AX; MOVD AX, X9;  VBROADCASTSS_YX(9, 9); \
	MOVUPS log2e(SB), X10;    VBROADCASTSS_YX(10, 10); \
	MOVUPS one(SB), X12;      VBROADCASTSS_YX(12, 12); \
	MOVUPS bias_127(SB), X13; VBROADCASTSS_YX(13, 13); \
	MOVL $0x80000000, AX; MOVD AX, X14; VPBROADCASTD_YX(14, 14); \
	MOVUPS c4(SB), X6;  VBROADCASTSS_YX(6, 6); \
	MOVUPS c3(SB), X7;  VBROADCASTSS_YX(7, 7); \
	MOVUPS c2(SB), X11; VBROADCASTSS_YX(11, 11); \
	MOVUPS c1(SB), X3;  VBROADCASTSS_YX(3, 3)

#define AVX2_SIGMOID_Y0_TO_Y1 \
	VXORPS_Y(1, 0, 14); \
	VMAXPS_Y(1, 1, 9); \
	VMINPS_Y(1, 1, 8); \
	VMULPS_Y(2, 1, 10); \
	VROUNDPS_Y(5, 2, 0x8); \
	VCVTPS2DQ_Y(4, 5); \
	VSUBPS_Y(2, 2, 5); \
	VMOVAPS_Y(5, 6); \
	VFMADD213PS_Y(5, 2, 7); \
	VFMADD213PS_Y(5, 2, 11); \
	VFMADD213PS_Y(5, 2, 3); \
	VFMADD213PS_Y(5, 2, 12); \
	VPADDD_Y(4, 4, 13); \
	VPSLLD_Y(4, 4, 0x17); \
	VFMADD213PS_Y(5, 4, 12); \
	VRCPPS_Y(15, 5); \
	VMULPS_Y(1, 15, 5); \
	VSUBPS_Y(1, 12, 1); \
	VFMADD213PS_Y(1, 15, 15)

/* void vecsigmoidmul_avx2(float *dst, float *gate, int n) */
TEXT vecsigmoidmul_avx2(SB), 0, $0
	MOVQ	BP, DI
	MOVQ	gate+8(FP), SI
	MOVL	n+16(FP), CX
	SHRL	$3, CX
	TESTL	CX, CX
	JLE	vsm2_done
	AVX2_SIGMOID_INIT
vsm2_loop:
	VMOVUPS_YLD0(0, R_SI)
	AVX2_SIGMOID_Y0_TO_Y1
	VMOVUPS_YLD0(2, R_DI)
	VMULPS_Y(2, 2, 1)
	VMOVUPS_YST0(R_DI, 2)
	ADDQ	$32, SI
	ADDQ	$32, DI
	DECL	CX
	JNZ	vsm2_loop
vsm2_done:
	VZEROUPPER
	RET

/* void hcmix4_avx2(float *xp, float *gp, float *np, int n, int stride, float invhc) */
TEXT hcmix4_avx2(SB), 0, $64
	MOVQ	BP, DI
	MOVQ	gp+8(FP), R8
	MOVQ	np+16(FP), R12
	MOVL	n+24(FP), CX
	SHRL	$3, CX
	TESTL	CX, CX
	JLE	hcm4_done
	MOVLQSX	stride+32(FP), DX
	SHLQ	$2, DX			/* stride in bytes */
	LEAQ	0(R8)(DX*1), R9
	LEAQ	0(R9)(DX*1), R10
	LEAQ	0(R10)(DX*1), R11
	LEAQ	0(R12)(DX*1), R13
	LEAQ	0(R13)(DX*1), R14
	LEAQ	0(R14)(DX*1), R15
	MOVSS	invhc+40(FP), X0
	VBROADCASTSS_YX(0, 0)
	VMOVUPS_YSS8(R_SP, 32, 0)
	AVX2_SIGMOID_INIT
hcm4_loop:
	VMOVUPS_YLD0(0, R_R8)
	AVX2_SIGMOID_Y0_TO_Y1
	VMOVUPS_YLS0(0, R_R12)
	VMULPS_Y(2, 1, 0)
	VMOVUPS_YSS0(R_SP, 2)
	VMOVUPS_YLD0(0, R_R9)
	AVX2_SIGMOID_Y0_TO_Y1
	VMOVUPS_YLD8(0, R_R13, 0)
	VMOVUPS_YLS0(2, R_SP)
	VFMADD231PS_Y(2, 1, 0)
	VMOVUPS_YSS0(R_SP, 2)
	VMOVUPS_YLD0(0, R_R10)
	AVX2_SIGMOID_Y0_TO_Y1
	VMOVUPS_YLD0(0, R_R14)
	VMOVUPS_YLS0(2, R_SP)
	VFMADD231PS_Y(2, 1, 0)
	VMOVUPS_YSS0(R_SP, 2)
	VMOVUPS_YLD0(0, R_R11)
	AVX2_SIGMOID_Y0_TO_Y1
	VMOVUPS_YLD0(0, R_R15)
	VMOVUPS_YLS0(2, R_SP)
	VFMADD231PS_Y(2, 1, 0)
	VMOVUPS_YLS8(0, R_SP, 32)
	VMULPS_Y(2, 2, 0)
	VMOVUPS_YST0(R_DI, 2)
	ADDQ	$32, DI
	ADDQ	$32, R8;  ADDQ $32, R9;  ADDQ $32, R10; ADDQ $32, R11
	ADDQ	$32, R12; ADDQ $32, R13; ADDQ $32, R14; ADDQ $32, R15
	DECL	CX
	JNZ	hcm4_loop
hcm4_done:
	VZEROUPPER
	RET

/* void vecaddscaled_avx2(float *dst, float *src, int n, float scale) */
TEXT vecaddscaled_avx2(SB), 0, $0
	MOVQ	BP, DI
	MOVQ	src+8(FP), SI
	MOVL	n+16(FP), CX
	SHRL	$4, CX
	TESTL	CX, CX
	JLE	vas2_done
	MOVSS	scale+24(FP), X0
	VBROADCASTSS_YX(0, 0)
vas2_loop:
	VMOVUPS_YLD0(1, R_SI)
	VMOVUPS_YLD0(2, R_DI)
	VFMADD231PS_Y(2, 1, 0)
	VMOVUPS_YST0(R_DI, 2)
	VMOVUPS_YLD8(3, R_SI, 32)
	VMOVUPS_YLD8(4, R_DI, 32)
	VFMADD231PS_Y(4, 3, 0)
	VMOVUPS_YST8(R_DI, 32, 4)
	ADDQ	$64, SI
	ADDQ	$64, DI
	DECL	CX
	JNZ	vas2_loop
vas2_done:
	VZEROUPPER
	RET

/* void v3q8k64_avx2(float **outs, void *wdata, void **xq8s, int rows, int cols, int ntok) */
TEXT v3q8k64_avx2(SB), 0, $384
	MOVQ BP, 256(SP)
	MOVQ wdata+8(FP), AX; MOVQ AX, 264(SP)
	MOVQ xq8s+16(FP), AX; MOVQ AX, 272(SP)
	MOVLQSX rows+24(FP), AX; MOVQ AX, 280(SP)
	MOVLQSX cols+32(FP), AX; SHRQ $6, AX; MOVQ AX, 288(SP)
	MOVLQSX ntok+40(FP), AX; MOVQ AX, 296(SP)
	LEAQ v3_b80(SB), AX; VMOVDQU_YLD0(6, R_AX)
	LEAQ v3_ones16(SB), AX; VPBROADCASTW_YM0(7, R_AX)
	CMPQ 296(SP), $1
	JG v3q8_4_entry
	/* ntok == 1: all 16 rows in one sequential pass, x broadcast once per 4 cols */
	MOVQ $0, 304(SP)
	MOVQ 272(SP), SI
	MOVQ 0(SI), R10
	MOVQ 264(SP), BX
q81r:
	MOVQ 304(SP), AX
	CMPQ AX, 280(SP)
	JGE v3q8_done
	VXORPS_Y(8, 8, 8)
	VXORPS_Y(9, 9, 9)
	LEAQ 16(R10), R9
	MOVQ R10, R11
	MOVQ $0, DX
q81b:
	CMPQ DX, 288(SP)
	JGE q81o
	LEAQ 32(BX), R8
	VPXOR_Y(12, 12, 12)
	VPXOR_Y(13, 13, 13)
	MOVQ $16, CX
q81s:
	PREFETCHNTA_R32(R_R8, 1024)
	VPBROADCASTD_YM0(1, R_R9)
	VPBROADCASTD_YM32(2, R_R9, 128)
	VMOVDQU_YLD0(0, R_R8)
	VPXOR_Y(0, 0, 6)
	VPSIGNB_Y(3, 0, 1)
	VPMADDUBSW_Y(3, 2, 3)
	VPMADDWD_Y(3, 3, 7)
	VPADDD_Y(12, 12, 3)
	VMOVDQU_YLD8(0, R_R8, 32)
	VPXOR_Y(0, 0, 6)
	VPSIGNB_Y(3, 0, 1)
	VPMADDUBSW_Y(3, 2, 3)
	VPMADDWD_Y(3, 3, 7)
	VPADDD_Y(13, 13, 3)
	ADDQ $64, R8
	ADDQ $4, R9
	DECQ CX
	JNZ q81s
	VBROADCASTSS_YM0(1, R_R11)
	VPMOVZXWD_YM0(4, R_BX)
	VPSLLD_Y(4, 4, 0x10)
	VMULPS_Y(4, 4, 1)
	VCVTDQ2PS_Y(0, 12)
	VFMADD231PS_Y(8, 0, 4)
	VPMOVZXWD_YM8(5, R_BX, 16)
	VPSLLD_Y(5, 5, 0x10)
	VMULPS_Y(5, 5, 1)
	VCVTDQ2PS_Y(0, 13)
	VFMADD231PS_Y(9, 0, 5)
	ADDQ $1056, BX
	TESTQ $1, DX
	JNZ q81odd
	ADDQ $4, R11
	INCQ DX
	JMP q81b
q81odd:
	ADDQ $144, R9
	ADDQ $268, R11
	INCQ DX
	JMP q81b
q81o:
	MOVQ 256(SP), SI
	MOVQ 0(SI), AX
	MOVQ 304(SP), CX
	SHLQ $2, CX
	ADDQ CX, AX
	VMOVUPS_YST0(R_AX, 8)
	VMOVUPS_YST8(R_AX, 32, 9)
	ADDQ $16, 304(SP)
	JMP q81r
v3q8_4_entry:
	/* ntok == 4: all 16 rows simultaneously, 2x unrolled, x broadcast once per 16 rows */
	MOVQ $0, 304(SP)
	MOVQ 264(SP), BX
q84r:
	MOVQ 304(SP), AX
	CMPQ AX, 280(SP)
	JGE v3q8_done
	VXORPS_Y(0, 0, 0)
	VMOVUPS_YSS32(R_SP,   0, 0); VMOVUPS_YSS32(R_SP,  32, 0)
	VMOVUPS_YSS32(R_SP,  64, 0); VMOVUPS_YSS32(R_SP,  96, 0)
	VMOVUPS_YSS32(R_SP, 128, 0); VMOVUPS_YSS32(R_SP, 160, 0)
	VMOVUPS_YSS32(R_SP, 192, 0); VMOVUPS_YSS32(R_SP, 224, 0)
	MOVQ $0, 312(SP)
	MOVQ $0, 320(SP)
q84b:
	MOVQ 312(SP), AX
	CMPQ AX, 288(SP)
	JGE q84o
	MOVQ 320(SP), AX
	MOVQ 312(SP), DX
	ANDQ $1, DX
	SHLQ $6, DX
	ADDQ DX, AX
	ADDQ $16, AX
	MOVQ 272(SP), SI
	V3_LOAD_X_4
	LEAQ 32(BX), R8
	VPXOR_Y(8, 8, 8);   VPXOR_Y(9, 9, 9);   VPXOR_Y(10, 10, 10); VPXOR_Y(11, 11, 11)
	VPXOR_Y(12, 12, 12); VPXOR_Y(13, 13, 13); VPXOR_Y(14, 14, 14); VPXOR_Y(15, 15, 15)
	MOVQ $8, CX
q84s:
	PREFETCHNTA_R32(R_R8, 1024)
	VMOVDQU_YLD0(0, R_R8);     VPXOR_Y(0, 0, 6)
	VMOVDQU_YLD8(4, R_R8, 32); VPXOR_Y(4, 4, 6)
	V3_Q8D16_4_S0
	VMOVDQU_YLD8(0, R_R8, 64); VPXOR_Y(0, 0, 6)
	VMOVDQU_YLD8(4, R_R8, 96); VPXOR_Y(4, 4, 6)
	V3_Q8D16_4_S1
	ADDQ $128, R8
	ADDQ $8, R9; ADDQ $8, R10; ADDQ $8, R11; ADDQ $8, R12
	DECQ CX
	JNZ q84s
	VPMOVZXWD_YM0(4, R_BX);     VPSLLD_Y(4, 4, 0x10)
	VPMOVZXWD_YM8(5, R_BX, 16); VPSLLD_Y(5, 5, 0x10)
	MOVQ 320(SP), AX
	MOVQ 312(SP), DX
	ANDQ $1, DX
	SHLQ $2, DX
	ADDQ DX, AX
	MOVQ 272(SP), SI
	V3_Q8EPI16_T( 0,  8, 12,  0, 128)
	V3_Q8EPI16_T( 8,  9, 13, 32, 160)
	V3_Q8EPI16_T(16, 10, 14, 64, 192)
	V3_Q8EPI16_T(24, 11, 15, 96, 224)
	ADDQ $1056, BX
	MOVQ 312(SP), AX
	TESTQ $1, AX
	JZ q84ev
	ADDQ $272, 320(SP)
q84ev:
	INCQ 312(SP)
	JMP q84b
q84o:
	MOVQ 304(SP), DX
	SHLQ $2, DX
	MOVQ 256(SP), SI
	MOVQ 0(SI), AX;  ADDQ DX, AX; VMOVUPS_YLS32(0, R_SP,  0); VMOVUPS_YST0(R_AX, 0); VMOVUPS_YLS32(1, R_SP, 128); VMOVUPS_YST8(R_AX, 32, 1)
	MOVQ 8(SI), AX;  ADDQ DX, AX; VMOVUPS_YLS32(0, R_SP, 32); VMOVUPS_YST0(R_AX, 0); VMOVUPS_YLS32(1, R_SP, 160); VMOVUPS_YST8(R_AX, 32, 1)
	MOVQ 16(SI), AX; ADDQ DX, AX; VMOVUPS_YLS32(0, R_SP, 64); VMOVUPS_YST0(R_AX, 0); VMOVUPS_YLS32(1, R_SP, 192); VMOVUPS_YST8(R_AX, 32, 1)
	MOVQ 24(SI), AX; ADDQ DX, AX; VMOVUPS_YLS32(0, R_SP, 96); VMOVUPS_YST0(R_AX, 0); VMOVUPS_YLS32(1, R_SP, 224); VMOVUPS_YST8(R_AX, 32, 1)
	ADDQ $16, 304(SP)
	JMP q84r
v3q8_done:
	VZEROUPPER
	RET

#define V3_ZERO_FBLK_1 VXORPS_Y(0, 0, 0); VMOVUPS_YSS32(R_SP, 224, 0)
#define V3_ZERO_FBLK_4 VXORPS_Y(0, 0, 0); VMOVUPS_YSS32(R_SP, 224, 0); VMOVUPS_YSS32(R_SP, 256, 0); VMOVUPS_YSS32(R_SP, 288, 0); VMOVUPS_YSS32(R_SP, 320, 0)
#define V3_K32EPI_T(IACC, FOFF) VCVTDQ2PS_Y(0, IACC); VMOVUPS_YLS32(2, R_SP, FOFF); VFMADD231PS_Y(2, 0, 1); VMOVUPS_YSS32(R_SP, FOFF, 2)
#define V3_K32EPI_1 V3_K32EPI_T(12, 224)
#define V3_K32EPI_4 V3_K32EPI_T(12, 224); V3_K32EPI_T(13, 256); V3_K32EPI_T(14, 288); V3_K32EPI_T(15, 320)
#define V3_K128EPI_T(XOFF, FOFF, FACC) MOVQ XOFF(SI), R9; ADDQ AX, R9; VBROADCASTSS_YM0(1, R_R9); VMULPS_Y(1, 1, 4); VMOVUPS_YLS32(2, R_SP, FOFF); VFMADD231PS_Y(FACC, 1, 2)
#define V3_K128EPI_1 V3_K128EPI_T(0, 224, 8)
#define V3_K128EPI_4 V3_K128EPI_T(0, 224, 8); V3_K128EPI_T(8, 256, 9); V3_K128EPI_T(16, 288, 10); V3_K128EPI_T(24, 320, 11)

#define V3_Q4TOK_1 \
	V3_DOT4(4, R_R9, VPBROADCASTD_YM0, VPBROADCASTD_YM32, 12); \
	V3_DOT4B(0, R_R9, VPBROADCASTD_YM8, VPBROADCASTD_YM32, 12); ADDQ $8, R9
#define V3_Q4TOK_4 \
	V3_DOT4(4, R_R9,  VPBROADCASTD_YM0, VPBROADCASTD_YM32, 12); V3_DOT4B(0, R_R9,  VPBROADCASTD_YM8, VPBROADCASTD_YM32, 12); ADDQ $8, R9; \
	V3_DOT4(4, R_R10, VPBROADCASTD_YM0, VPBROADCASTD_YM32, 13); V3_DOT4B(0, R_R10, VPBROADCASTD_YM8, VPBROADCASTD_YM32, 13); ADDQ $8, R10; \
	V3_DOT4(4, R_R11, VPBROADCASTD_YM0, VPBROADCASTD_YM32, 14); V3_DOT4B(0, R_R11, VPBROADCASTD_YM8, VPBROADCASTD_YM32, 14); ADDQ $8, R11; \
	V3_DOT4(4, R_R12, VPBROADCASTD_YS0, VPBROADCASTD_YS32, 15); V3_DOT4B(0, R_R12, VPBROADCASTD_YS8, VPBROADCASTD_YS32, 15); ADDQ $8, R12

#define V3Q4_SUBINIT \
	MOVQ 440(SP), DX; SHLQ $3, DX; LEAQ 16(BX)(DX*1), AX; MOVQ AX, 488(SP); \
	MOVQ 440(SP), DX; SHLQ $5, DX; LEAQ 32(BX)(DX*1), R8
/* PREFETCHNTA in the block loop mirrors the bf16 kernel above: contiguous weight stream, NTA avoids L3 pollution. */
#define V3Q4_INNER(PL, TOK) \
	MOVQ $4, CX; \
PL: \
	PREFETCHNTA_R32(R_R8, 1024); \
	VMOVDQU_YLD0(0, R_R8); \
	VPAND_Y(1, 0, 5); VPSHUFB_Y(4, 6, 1); \
	VPSRLW_Y(2, 0, 0x4); VPAND_Y(2, 2, 5); VPSHUFB_Y(0, 6, 2); \
	TOK; \
	ADDQ $64, R8; DECQ CX; JNZ PL
#define V3Q4_SUBSCALE(SL) \
	MOVQ 496(SP), CX; SHLQ $1, CX; \
	MOVQ 488(SP), SI; MOVQ 416(SP), DI; LEAQ 64(SP), R14; MOVQ $0, DX; \
SL: \
	MOVBLZX 0(SI)(DX*1), AX; SHRL CL, AX; ANDL $3, AX; \
	MOVL 0(DI)(AX*4), R13; MOVL R13, 0(R14)(DX*4); INCQ DX; CMPQ DX, $8; JL SL

/* Per-row prefetch: 24B/iter stride is sub-cache-line; inner-loop prefetch would be redundant. */
#define V3Z7_SUBINIT(UL) \
	MOVQ 440(SP), DX; IMULQ $12, DX; LEAQ 16(BX)(DX*1), SI; LEAQ 512(SP), R14; MOVQ $0, CX; \
UL: \
	MOVBLZX 0(SI), AX; MOVBLZX 1(SI), DX; SHLL $8, DX; ORL DX, AX; \
	MOVBLZX 2(SI), DX; SHLL $16, DX; ORL DX, AX; \
	MOVL AX, DX; ANDL $0xfff, DX; MOVL DX, 0(R14)(CX*8); \
	SHRL $12, AX; ANDL $0xfff, AX; MOVL AX, 4(R14)(CX*8); \
	ADDQ $3, SI; INCQ CX; CMPQ CX, $4; JL UL; \
	MOVQ 440(SP), DX; IMULQ $12, DX; LEAQ 40(BX)(DX*1), R8; \
	PREFETCHNTA_M32(R_BX, 848)
#define V3Z7_INNER(SL, TOK) \
	MOVQ $8, CX; \
SL: \
	VMOVQ_XLD0(0, R_R8); VMOVQ_XLD8(1, R_R8, 6); VINSERTI128(0, 0, 1, 0x1); \
	LEAQ v3_shuf16_z7(SB), AX; VMOVDQU_YLD0(1, R_AX); VPSHUFB_Y(0, 0, 1); \
	LEAQ v3_shodd_z7(SB), AX; VMOVDQU_YLD0(2, R_AX); VPSRLVD_Y(0, 0, 2); \
	VPAND_Y(1, 0, 5); \
	VPSLLD_Y(5, 5, 0x8); VPSLLD_Y(2, 0, 0x5); VPAND_Y(2, 2, 5); VPOR_Y(1, 1, 2); \
	VPSLLD_Y(5, 5, 0x8); VPSLLD_Y(3, 0, 0xa); VPAND_Y(3, 3, 5); VPOR_Y(1, 1, 3); \
	VPSLLD_Y(5, 5, 0x8); VPSLLD_Y(4, 0, 0xf); VPAND_Y(4, 4, 5); VPOR_Y(1, 1, 4); \
	VPSRLD_Y(5, 5, 0x18); VPSHUFB_Y(0, 6, 1); \
	TOK; \
	ADDQ $24, R8; DECQ CX; JNZ SL
#define V3Z7_SUBSCALE(SBL) \
	MOVQ 496(SP), CX; IMULQ $3, CX; \
	MOVQ 416(SP), DI; LEAQ 512(SP), SI; LEAQ 64(SP), R14; MOVQ $0, DX; \
SBL: \
	MOVL 0(SI)(DX*4), AX; SHRL CL, AX; ANDL $7, AX; \
	MOVL 0(DI)(AX*4), R13; MOVL R13, 0(R14)(DX*4); INCQ DX; CMPQ DX, $8; JL SBL

#define V3K128_PROLOGUE(DG, DD) \
	MOVQ BP, 352(SP); \
	MOVQ wdata+8(FP), AX;  MOVQ AX, 360(SP); \
	MOVQ d+16(FP), AX;     MOVQ AX, 368(SP); \
	MOVQ xq8s+24(FP), AX;  MOVQ AX, 376(SP); \
	MOVLQSX rows+32(FP), AX; MOVQ AX, 384(SP); \
	MOVLQSX cols+40(FP), AX; MOVLQSX gsize+48(FP), DX; \
	MOVQ DX, CX; SHRQ $7, CX; MOVQ CX, 400(SP); \
	MOVQ $0, CX; \
DG: \
	CMPQ AX, DX; JL DD; SUBQ DX, AX; INCQ CX; JMP DG; \
DD: \
	MOVQ CX, 392(SP); \
	MOVQ log5+56(FP), AX;  MOVQ AX, 408(SP); \
	MOVQ lut16+64(FP), AX; VBROADCASTI128_YM0(6, R_AX); \
	MOVQ sub4+72(FP), AX;  MOVQ AX, 416(SP); \
	MOVLQSX ntok+80(FP), AX; MOVQ AX, 480(SP); \
	LEAQ v3_ones16(SB), AX; VPBROADCASTW_YM0(7, R_AX)

#define V3K128_HEAD(RL, HL, GL, BL, L5, GN, HS, DONE, ZF, ZFB, LX) \
	MOVQ $0, 424(SP); MOVQ $0, 432(SP); \
RL: \
	MOVQ 424(SP), AX; CMPQ AX, 384(SP); JGE DONE; \
	MOVQ 360(SP), AX; MOVQ AX, 448(SP); MOVQ $0, 440(SP); \
HL: \
	ZF; MOVQ 448(SP), BX; MOVQ $0, 456(SP); \
GL: \
	MOVQ 456(SP), AX; CMPQ AX, 392(SP); JGE HS; \
	MOVQ 432(SP), AX; IMULQ 392(SP), AX; ADDQ 456(SP), AX; SHLQ $4, AX; \
	MOVQ 440(SP), DX; SHLQ $3, DX; ADDQ DX, AX; SHLQ $1, AX; ADDQ 368(SP), AX; \
	VPMOVZXWD_YM0(4, R_AX); VPSLLD_Y(4, 4, 0x10); VMOVUPS_YSS8(R_SP, 32, 4); \
	MOVQ $0, 464(SP); \
BL: \
	MOVQ 464(SP), AX; CMPQ AX, 400(SP); JGE GN; \
	MOVQ 456(SP), AX; IMULQ 400(SP), AX; ADDQ 464(SP), AX; IMULQ $272, AX; MOVQ AX, 472(SP); \
	MOVQ 440(SP), DX; SHLQ $3, DX; LEAQ 0(BX)(DX*1), SI; MOVQ 408(SP), DI; LEAQ 64(SP), R14; MOVQ $0, CX; \
L5: \
	MOVBLZX 0(SI)(CX*1), AX; MOVL 0(DI)(AX*4), R13; MOVL R13, 0(R14)(CX*4); INCQ CX; CMPQ CX, $8; JL L5; \
	VMOVUPS_YLS8(4, R_SP, 32); VMOVUPS_YLS8(1, R_SP, 64); VMULPS_Y(4, 1, 4); VMOVUPS_YSS0(R_SP, 4); \
	ZFB; \
	MOVQ 472(SP), AX; ADDQ $16, AX; MOVQ 376(SP), SI; LX; \
	MOVQ $0, 496(SP)
#define V3K128_TAIL(RL, HL, GL, BL, TL, GN, HS, BLKSTEP, K32, K128, ST) \
	VMOVUPS_YLS8(1, R_SP, 64); K32; \
	INCQ 496(SP); CMPQ 496(SP), $4; JL TL; \
	VMOVUPS_YLS0(4, R_SP); \
	MOVQ 472(SP), AX; MOVQ 376(SP), SI; K128; \
	ADDQ $BLKSTEP, BX; INCQ 464(SP); JMP BL; \
GN: \
	INCQ 456(SP); JMP GL; \
HS: \
	MOVQ 424(SP), DX; MOVQ 440(SP), AX; SHLQ $3, AX; ADDQ AX, DX; SHLQ $2, DX; \
	MOVQ 352(SP), SI; ST; \
	INCQ 440(SP); CMPQ 440(SP), $2; JL HL; \
	MOVQ BX, 360(SP); ADDQ $16, 424(SP); INCQ 432(SP); JMP RL

/* void v3q4k128_avx2(outs, wdata, d, xq8s, rows, cols, gsize, log5, lut16, sub4, ntok) */
TEXT v3q4k128_avx2(SB), 0, $512
	V3K128_PROLOGUE(v3q4_divg, v3q4_divdone)
	LEAQ v3_m0f(SB), AX; VBROADCASTI128_YM0(5, R_AX)
	CMPQ 480(SP), $1
	JG v3q4_4_entry
	V3K128_HEAD(q41r, q41h, q41g, q41b, q41l, q41n, q41o, v3q4_done, V3_ZERO_FACC_1, V3_ZERO_FBLK_1, V3_LOAD_X_1)
	V3Q4_SUBINIT
q41t:
	V3_ZERO_IACC_1; V3Q4_INNER(q41p, V3_Q4TOK_1); V3Q4_SUBSCALE(q41u)
	V3K128_TAIL(q41r, q41h, q41g, q41b, q41t, q41n, q41o, 1056, V3_K32EPI_1, V3_K128EPI_1, V3_HSTORE_1)
v3q4_4_entry:
	V3K128_HEAD(q44r, q44h, q44g, q44b, q44l, q44n, q44o, v3q4_done, V3_ZERO_FACC_4, V3_ZERO_FBLK_4, V3_LOAD_X_4)
	V3Q4_SUBINIT
q44t:
	V3_ZERO_IACC_4; V3Q4_INNER(q44p, V3_Q4TOK_4); V3Q4_SUBSCALE(q44u)
	V3K128_TAIL(q44r, q44h, q44g, q44b, q44t, q44n, q44o, 1056, V3_K32EPI_4, V3_K128EPI_4, V3_HSTORE_4)
v3q4_done:
	VZEROUPPER
	RET

/* void v3z7k128_avx2(outs, wdata, d, xq8s, rows, cols, gsize, log5, lut16, sub8, ntok) */
TEXT v3z7k128_avx2(SB), 0, $544
	V3K128_PROLOGUE(v3z7_divg, v3z7_divdone)
	LEAQ v3_m07_32(SB), AX; VMOVDQU_YLD0(5, R_AX)
	CMPQ 480(SP), $1
	JG v3z7_4_entry
	V3K128_HEAD(z71r, z71h, z71g, z71b, z71l, z71n, z71o, v3z7_done, V3_ZERO_FACC_1, V3_ZERO_FBLK_1, V3_LOAD_X_1)
	V3Z7_SUBINIT(z71w)
z71t:
	V3_ZERO_IACC_1; V3Z7_INNER(z71s, V3_Q8TOK_1); V3Z7_SUBSCALE(z71u)
	V3K128_TAIL(z71r, z71h, z71g, z71b, z71t, z71n, z71o, 808, V3_K32EPI_1, V3_K128EPI_1, V3_HSTORE_1)
v3z7_4_entry:
	V3K128_HEAD(z74r, z74h, z74g, z74b, z74l, z74n, z74o, v3z7_done, V3_ZERO_FACC_4, V3_ZERO_FBLK_4, V3_LOAD_X_4)
	V3Z7_SUBINIT(z74w)
z74t:
	V3_ZERO_IACC_4; V3Z7_INNER(z74s, V3_Q8TOK_4); V3Z7_SUBSCALE(z74u)
	V3K128_TAIL(z74r, z74h, z74g, z74b, z74t, z74n, z74o, 808, V3_K32EPI_4, V3_K128EPI_4, V3_HSTORE_4)
v3z7_done:
	VZEROUPPER
	RET

#define V3D5_ZERO_1 VXORPS_Y(0, 0, 0); VMOVUPS_YSS32(R_SP, 128, 0); VMOVUPS_YSS32(R_SP, 160, 0)
#define V3D5_ZERO_4 V3D5_ZERO_1; VMOVUPS_YSS32(R_SP, 192, 0); VMOVUPS_YSS32(R_SP, 224, 0); VMOVUPS_YSS32(R_SP, 256, 0); VMOVUPS_YSS32(R_SP, 288, 0); VMOVUPS_YSS32(R_SP, 320, 0); VMOVUPS_YSS32(R_SP, 352, 0)
#define V3D5_ZI_1   VPXOR_Y(8, 8, 8); VPXOR_Y(9, 9, 9)
#define V3D5_ZI_4   V3D5_ZI_1; VPXOR_Y(10, 10, 10); VPXOR_Y(11, 11, 11); VPXOR_Y(12, 12, 12); VPXOR_Y(13, 13, 13); VPXOR_Y(14, 14, 14); VPXOR_Y(15, 15, 15)
#define V3D5_TOK(LD, R, LO, HI) \
	LD(2, R); VPSHUFB_Y(2, 2, 0); VPSIGNB_Y(2, 2, 1); VPXOR_YM0(2, 2, R_AX); \
	VPUNPCKLBW_Y(3, 2, 5); VPADDW_Y(LO, LO, 3); VPUNPCKHBW_Y(2, 2, 5); VPADDW_Y(HI, HI, 2)
#define V3D5_TOKS_1 V3D5_TOK(VMOVDQU_YLD0, R_R9, 8, 9); ADDQ $32, R9
#define V3D5_TOKS_4 \
	V3D5_TOK(VMOVDQU_YLD0, R_R9,  8,  9); ADDQ $32, R9; \
	V3D5_TOK(VMOVDQU_YLD0, R_R10, 10, 11); ADDQ $32, R10; \
	V3D5_TOK(VMOVDQU_YLD0, R_R11, 12, 13); ADDQ $32, R11; \
	V3D5_TOK(VMOVDQU_YLS0, R_R12, 14, 15); ADDQ $32, R12
#define V3D5_EPI_T(LO, HI, SIOFF, F0, F1) \
	VEXTRACTI128(0, LO, 0x1); VPADDW_X(0, LO, 0); VPSUBW_X(0, 0, 3); \
	VEXTRACTI128(1, HI, 0x1); VPADDW_X(1, HI, 1); VPSUBW_X(1, 1, 3); \
	VPMOVSXWD_YX(0, 0); VCVTDQ2PS_Y(0, 0); VPMOVSXWD_YX(1, 1); VCVTDQ2PS_Y(1, 1); \
	MOVQ SIOFF(SI), R13; ADDQ AX, R13; VBROADCASTSS_YM8(2, R_R13, 0); \
	VMULPS_Y(6, 2, 4); VMULPS_Y(7, 2, 5); \
	VMOVUPS_YLS32(2, R_SP, F0); VFMADD231PS_Y(2, 0, 6); VMOVUPS_YSS32(R_SP, F0, 2); \
	VMOVUPS_YLS32(2, R_SP, F1); VFMADD231PS_Y(2, 1, 7); VMOVUPS_YSS32(R_SP, F1, 2)
#define V3D5_EPI_1 V3D5_EPI_T(8, 9, 0, 128, 160)
#define V3D5_EPI_4 V3D5_EPI_T(8, 9, 0, 128, 160); V3D5_EPI_T(10, 11, 8, 192, 224); V3D5_EPI_T(12, 13, 16, 256, 288); V3D5_EPI_T(14, 15, 24, 320, 352)
#define V3D5_ST_T(SIOFF, F0, F1) MOVQ SIOFF(SI), AX; ADDQ DX, AX; VMOVUPS_YLS32(0, R_SP, F0); VMOVUPS_YST0(R_AX, 0); VMOVUPS_YLS32(1, R_SP, F1); VMOVUPS_YST8(R_AX, 32, 1)
#define V3D5_ST_1 V3D5_ST_T(0, 128, 160)
#define V3D5_ST_4 V3D5_ST_T(0, 128, 160); V3D5_ST_T(8, 192, 224); V3D5_ST_T(16, 256, 288); V3D5_ST_T(24, 320, 352)

#define V3D5_HEAD(RL, GL, BL, L5, GN, RS, ZF, LX, ZI) \
	MOVQ $0, 520(SP); MOVQ $0, 528(SP); MOVQ 456(SP), BX; \
RL: \
	MOVQ 520(SP), AX; CMPQ AX, 480(SP); JGE v3d5_done; \
	ZF; MOVQ $0, 536(SP); \
GL: \
	MOVQ 536(SP), AX; CMPQ AX, 488(SP); JGE RS; \
	MOVQ 528(SP), AX; IMULQ 488(SP), AX; ADDQ 536(SP), AX; SHLQ $5, AX; ADDQ 464(SP), AX; \
	VPMOVZXWD_YM0(4, R_AX); VPSLLD_Y(4, 4, 0x10); VMOVUPS_YSS32(R_SP, 384, 4); \
	VPMOVZXWD_YM8(5, R_AX, 16); VPSLLD_Y(5, 5, 0x10); VMOVUPS_YSS32(R_SP, 416, 5); \
	MOVQ $0, 544(SP); \
BL: \
	MOVQ 544(SP), AX; CMPQ AX, 496(SP); JGE GN; \
	MOVQ 536(SP), AX; IMULQ 496(SP), AX; ADDQ 544(SP), AX; MOVQ AX, 552(SP); \
	MOVQ 504(SP), DI; LEAQ 0(SP), R14; MOVQ $0, CX; \
L5: \
	MOVBLZX 0(BX)(CX*1), AX; MOVL 0(DI)(AX*4), R13; MOVL R13, 0(R14)(CX*4); INCQ CX; CMPQ CX, $16; JL L5; \
	VMOVUPS_YLS32(4, R_SP, 384); VMOVUPS_YLS0(0, R_SP); VMULPS_Y(4, 0, 4); VMOVUPS_YSS8(R_SP, 64, 4); \
	VMOVUPS_YLS32(5, R_SP, 416); VMOVUPS_YLS8(1, R_SP, 32); VMULPS_Y(5, 1, 5); VMOVUPS_YSS8(R_SP, 96, 5); \
	LEAQ 16(BX), R8; PREFETCHNTA_M32(R_BX, 352); \
	MOVQ 552(SP), AX; SHLQ $9, AX; ADDQ $272, AX; MOVQ 472(SP), SI; LX; \
	LEAQ v3_ones8(SB), AX; VMOVDQU_YLD0(4, R_AX); \
	VPXOR_Y(5, 5, 5); \
	LEAQ v3_shsg_2d5h(SB), AX; VMOVDQU_YLD0(6, R_AX); \
	LEAQ v3_bmask_2d5h(SB), AX; VMOVDQU_YLD0(7, R_AX); \
	LEAQ v3_m0f(SB), DI; LEAQ v3_b80(SB), AX; \
	ZI; MOVQ $16, CX
#define V3D5_TAIL(RL, GL, BL, SL, GN, RS, TOK, EPI, ST) \
SL: \
	VMOVDQU_XLD0(0, R_R8); VMOVDQU_XLD0(3, R_DI); \
	VPAND_X(1, 0, 3); VPSRLW_X(2, 0, 0x4); VPAND_X(2, 2, 3); VINSERTI128(0, 1, 2, 0x1); \
	VPBROADCASTD_YM8(1, R_R8, 16); VPSHUFB_Y(1, 1, 6); \
	VPAND_Y(1, 1, 7); VPCMPEQB_Y(1, 1, 7); VPOR_Y(1, 1, 4); \
	TOK; \
	ADDQ $20, R8; DECQ CX; JNZ SL; \
	VMOVUPS_YLS8(4, R_SP, 64); VMOVUPS_YLS8(5, R_SP, 96); \
	LEAQ v3_bias4096(SB), AX; VPBROADCASTW_XM0(3, R_AX); \
	MOVQ 552(SP), AX; SHLQ $2, AX; ADDQ $16, AX; MOVQ 472(SP), SI; \
	EPI; \
	ADDQ $336, BX; INCQ 544(SP); JMP BL; \
GN: \
	INCQ 536(SP); JMP GL; \
RS: \
	MOVQ 520(SP), DX; SHLQ $2, DX; MOVQ 448(SP), SI; ST; \
	ADDQ $16, 520(SP); INCQ 528(SP); JMP RL

/* void v3d25h_actlut_avx2(outs, wdata, d, luts, rows, cols, gsize, log5, ntok) */
TEXT v3d25h_actlut_avx2(SB), 0, $576
	MOVQ BP, 448(SP)
	MOVQ wdata+8(FP), AX;  MOVQ AX, 456(SP)
	MOVQ d+16(FP), AX;     MOVQ AX, 464(SP)
	MOVQ luts+24(FP), AX;  MOVQ AX, 472(SP)
	MOVLQSX rows+32(FP), AX; MOVQ AX, 480(SP)
	MOVLQSX cols+40(FP), AX; MOVLQSX gsize+48(FP), DX
	MOVQ DX, CX; SHRQ $6, CX; MOVQ CX, 496(SP)
	MOVQ $0, CX
v3d5_divg:
	CMPQ AX, DX; JL v3d5_divdone; SUBQ DX, AX; INCQ CX; JMP v3d5_divg
v3d5_divdone:
	MOVQ CX, 488(SP)
	MOVQ log5+56(FP), AX;  MOVQ AX, 504(SP)
	MOVLQSX ntok+64(FP), AX; MOVQ AX, 512(SP)
	CMPQ 512(SP), $1
	JG v3d5_4_entry
	V3D5_HEAD(d51r, d51g, d51b, d51l, d51n, d51o, V3D5_ZERO_1, V3_LOAD_X_1, V3D5_ZI_1)
	V3D5_TAIL(d51r, d51g, d51b, d51s, d51n, d51o, V3D5_TOKS_1, V3D5_EPI_1, V3D5_ST_1)
v3d5_4_entry:
	V3D5_HEAD(d54r, d54g, d54b, d54l, d54n, d54o, V3D5_ZERO_4, V3_LOAD_X_4, V3D5_ZI_4)
	V3D5_TAIL(d54r, d54g, d54b, d54s, d54n, d54o, V3D5_TOKS_4, V3D5_EPI_4, V3D5_ST_4)
v3d5_done:
	VZEROUPPER
	RET

/* void mxfp4gemv_avx2(float *out, uchar *codes, uchar *scales, float *x, int rows, int cols) */
TEXT mxfp4gemv_avx2(SB), 0, $48
	MOVQ	BP, DI
	MOVQ	codes+8(FP), SI
	MOVQ	scales+16(FP), AX
	MOVQ	AX, 40(SP)		/* sp */
	MOVQ	x+24(FP), R8
	MOVL	rows+32(FP), R9
	TESTL	R9, R9
	JLE	mxa2_done
	MOVL	cols+40(FP), R10
	SHRL	$5, R10
	TESTL	R10, R10
	JLE	mxa2_done
	MOVQ	R10, R11
	SHLQ	$4, R11			/* cbytes = nb * 16 */

	/* lut2x = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12} */
	MOVQ	$0x0c08060403020100, AX
	MOVQ	AX, 0(SP)
	MOVQ	$0xf4f8fafcfdfeff00, AX
	MOVQ	AX, 8(SP)
	MOVQ	$0x0f0f0f0f0f0f0f0f, AX
	MOVQ	AX, 16(SP)
	MOVQ	AX, 24(SP)
	MOVL	$0x3f000000, 32(SP)
	LEAQ	0(SP), AX
	VMOVDQU_XLD0(14, R_AX)
	LEAQ	16(SP), AX
	VMOVDQU_XLD0(15, R_AX)
	MOVSS	32(SP), X13

mxa2_row:
	VXORPS_Y(0, 0, 0)
	VXORPS_Y(1, 1, 1)
	VXORPS_Y(2, 2, 2)
	VXORPS_Y(3, 3, 3)
	MOVQ	SI, CX
	MOVQ	40(SP), R15
	ADDQ	R10, 40(SP)
	MOVQ	R8, DX
	MOVQ	R10, R12

mxa2_blk:
	MOVBLZX	(R15), AX
	SHLL	$23, AX
	MOVL	AX, X5
	VBROADCASTSS_YX(5, 5)

	VMOVDQU_XLD0(6, R_CX)
	VPAND_X(7, 6, 15)
	VPSRLW_X(6, 6, 4)
	VPAND_X(6, 6, 15)
	VPSHUFB_X(7, 14, 7)
	VPSHUFB_X(6, 14, 6)
	VPUNPCKLBW_X(8, 7, 6)
	VPUNPCKHBW_X(9, 7, 6)

	VPMOVSXBD_YX(10, 8)
	VCVTDQ2PS_Y(10, 10)
	VMULPS_Y(10, 10, 5)
	VFMADD231PS_YM0(0, 10, R_DX)

	VPSRLDQ_X(8, 8, 8)
	VPMOVSXBD_YX(10, 8)
	VCVTDQ2PS_Y(10, 10)
	VMULPS_Y(10, 10, 5)
	VFMADD231PS_YM8(1, 10, R_DX, 32)

	VPMOVSXBD_YX(10, 9)
	VCVTDQ2PS_Y(10, 10)
	VMULPS_Y(10, 10, 5)
	VFMADD231PS_YM8(2, 10, R_DX, 64)

	VPSRLDQ_X(9, 9, 8)
	VPMOVSXBD_YX(10, 9)
	VCVTDQ2PS_Y(10, 10)
	VMULPS_Y(10, 10, 5)
	VFMADD231PS_YM8(3, 10, R_DX, 96)

	INCQ	R15
	ADDQ	$16, CX
	ADDQ	$128, DX
	DECQ	R12
	JNZ	mxa2_blk

	VADDPS_Y(0, 0, 1)
	VADDPS_Y(2, 2, 3)
	VADDPS_Y(0, 0, 2)
	VEXTRACTF128(1, 0, 1)
	VADDPS_X(0, 0, 1)
	VMOVHLPS_X(1, 0, 0)
	VADDPS_X(0, 0, 1)
	VSHUFPS_X(1, 0, 0, 0x55)
	VADDSS_X(0, 0, 1)
	MULSS	X13, X0
	MOVSS	X0, (DI)

	ADDQ	$4, DI
	ADDQ	R11, SI
	DECL	R9
	JNZ	mxa2_row

mxa2_done:
	VZEROUPPER
	RET

/* void lamqq4g64_avx2(float *out, uchar *data, int rows, int cols, float *x, int r0, int r1) */
TEXT lamqq4g64_avx2(SB), 0, $48
	MOVQ	BP, DI			/* out */
	MOVQ	data+8(FP), SI		/* data */
	MOVL	rows+16(FP), AX		/* rows (vlong stride base) */
	MOVL	cols+24(FP), R10	/* cols */
	MOVQ	x+32(FP), R8		/* x */
	MOVL	r0+40(FP), R9		/* r = r0 */
	MOVL	r1+48(FP), R11		/* r1 */
	CMPL	R9, R11
	JGE	lq4_done
	TESTL	R10, R10
	JLE	lq4_done

	/* ng = cols >> 6, rb = cols >> 1 */
	MOVQ	R10, R12
	SHRQ	$6, R12			/* ng */
	MOVQ	R10, R13
	SHRQ	$1, R13			/* rb = ng * 32 */

	/* scales = data + rows * rb; biases = scales + rows * ng * 2 */
	MOVQ	AX, CX
	IMULQ	R13, CX
	ADDQ	SI, CX			/* scales base */
	MOVQ	AX, DX
	IMULQ	R12, DX
	SHLQ	$1, DX
	ADDQ	CX, DX			/* biases base */

	/* advance out, data, scales, biases to row r0 */
	MOVQ	R9, AX
	SHLQ	$2, AX
	ADDQ	AX, DI			/* out + r0 */
	MOVQ	R9, AX
	IMULQ	R13, AX
	ADDQ	AX, SI			/* row data ptr */
	MOVQ	R9, AX
	IMULQ	R12, AX
	SHLQ	$1, AX
	ADDQ	AX, CX			/* row scales ptr */
	ADDQ	AX, DX			/* row biases ptr */

	/* X15 = 0x0f * 16 */
	MOVQ	$0x0f0f0f0f0f0f0f0f, AX
	MOVQ	AX, 0(SP)
	MOVQ	AX, 8(SP)
	LEAQ	0(SP), AX
	VMOVDQU_XLD0(15, R_AX)

	MOVQ	R12, 0(SP)		/* save ng */
	MOVQ	R13, 8(SP)		/* save rb */
	MOVQ	R8, 16(SP)		/* save x */
	MOVQ	CX, 24(SP)		/* save scales row ptr */
	MOVQ	DX, 32(SP)		/* save biases row ptr */
	MOVL	R11, 40(SP)		/* save r1 */
	MOVL	R9, 44(SP)		/* save r */

lq4_row:
	VXORPS_Y(13, 13, 13)		/* row acc */
	MOVQ	SI, R14			/* group byte ptr */
	MOVQ	16(SP), R8		/* x ptr */
	MOVQ	24(SP), CX		/* sr ptr */
	MOVQ	32(SP), DX		/* br ptr */
	MOVQ	0(SP), R12		/* g counter = ng */

lq4_grp:
	VXORPS_Y(0, 0, 0)		/* gs0 */
	VXORPS_Y(1, 1, 1)		/* gs1 */
	VXORPS_Y(2, 2, 2)		/* gs2 */
	VXORPS_Y(3, 3, 3)		/* gs3 */
	VXORPS_Y(4, 4, 4)		/* xs */

	/* First 16 bytes -> 32 weights */
	VMOVDQU_XLD0(6, R_R14)
	VPAND_X(7, 6, 15)		/* lo nibbles */
	VPSRLW_X(6, 6, 4)
	VPAND_X(6, 6, 15)		/* hi nibbles */
	VPUNPCKLBW_X(8, 7, 6)		/* weights 0..15 */
	VPUNPCKHBW_X(9, 7, 6)		/* weights 16..31 */

	VPMOVZXBD_YX(10, 8)
	VCVTDQ2PS_Y(10, 10)
	VMOVUPS_YLD0(11, R_R8)
	VFMADD231PS_Y(0, 10, 11)
	VADDPS_Y(4, 4, 11)

	VPSRLDQ_X(8, 8, 8)
	VPMOVZXBD_YX(10, 8)
	VCVTDQ2PS_Y(10, 10)
	VMOVUPS_YLD8(11, R_R8, 32)
	VFMADD231PS_Y(1, 10, 11)
	VADDPS_Y(4, 4, 11)

	VPMOVZXBD_YX(10, 9)
	VCVTDQ2PS_Y(10, 10)
	VMOVUPS_YLD8(11, R_R8, 64)
	VFMADD231PS_Y(2, 10, 11)
	VADDPS_Y(4, 4, 11)

	VPSRLDQ_X(9, 9, 8)
	VPMOVZXBD_YX(10, 9)
	VCVTDQ2PS_Y(10, 10)
	VMOVUPS_YLD8(11, R_R8, 96)
	VFMADD231PS_Y(3, 10, 11)
	VADDPS_Y(4, 4, 11)

	/* Second 16 bytes -> 32 weights */
	ADDQ	$16, R14
	ADDQ	$128, R8
	VMOVDQU_XLD0(6, R_R14)
	VPAND_X(7, 6, 15)
	VPSRLW_X(6, 6, 4)
	VPAND_X(6, 6, 15)
	VPUNPCKLBW_X(8, 7, 6)		/* weights 32..47 */
	VPUNPCKHBW_X(9, 7, 6)		/* weights 48..63 */

	VPMOVZXBD_YX(10, 8)
	VCVTDQ2PS_Y(10, 10)
	VMOVUPS_YLD0(11, R_R8)
	VFMADD231PS_Y(0, 10, 11)
	VADDPS_Y(4, 4, 11)

	VPSRLDQ_X(8, 8, 8)
	VPMOVZXBD_YX(10, 8)
	VCVTDQ2PS_Y(10, 10)
	VMOVUPS_YLD8(11, R_R8, 32)
	VFMADD231PS_Y(1, 10, 11)
	VADDPS_Y(4, 4, 11)

	VPMOVZXBD_YX(10, 9)
	VCVTDQ2PS_Y(10, 10)
	VMOVUPS_YLD8(11, R_R8, 64)
	VFMADD231PS_Y(2, 10, 11)
	VADDPS_Y(4, 4, 11)

	VPSRLDQ_X(9, 9, 8)
	VPMOVZXBD_YX(10, 9)
	VCVTDQ2PS_Y(10, 10)
	VMOVUPS_YLD8(11, R_R8, 96)
	VFMADD231PS_Y(3, 10, 11)
	VADDPS_Y(4, 4, 11)

	/* hsum gs (Y0..Y3) -> X0 */
	VADDPS_Y(0, 0, 1)
	VADDPS_Y(2, 2, 3)
	VADDPS_Y(0, 0, 2)
	VEXTRACTF128(1, 0, 1)
	VADDPS_X(0, 0, 1)
	VMOVHLPS_X(1, 0, 0)
	VADDPS_X(0, 0, 1)
	VSHUFPS_X(1, 0, 0, 0x55)
	VADDSS_X(0, 0, 1)

	/* hsum xs (Y4) -> X4 */
	VEXTRACTF128(1, 4, 1)
	VADDPS_X(4, 4, 1)
	VMOVHLPS_X(1, 4, 4)
	VADDPS_X(4, 4, 1)
	VSHUFPS_X(1, 4, 4, 0x55)
	VADDSS_X(4, 4, 1)

	/* scale (bf16 -> f32) and bias (bf16 -> f32) */
	MOVWLZX	(CX), AX
	SHLL	$16, AX
	MOVL	AX, X12
	MULSS	X12, X0
	MOVWLZX	(DX), AX
	SHLL	$16, AX
	MOVL	AX, X12
	MULSS	X12, X4
	ADDSS	X0, X13
	ADDSS	X4, X13

	ADDQ	$16, R14
	ADDQ	$128, R8
	ADDQ	$2, CX
	ADDQ	$2, DX
	DECQ	R12
	JNZ	lq4_grp

	MOVSS	X13, (DI)
	ADDQ	$4, DI
	ADDQ	8(SP), SI
	MOVQ	0(SP), AX
	SHLQ	$1, AX
	ADDQ	AX, 24(SP)
	ADDQ	AX, 32(SP)
	INCL	44(SP)
	MOVL	44(SP), AX
	CMPL	AX, 40(SP)
	JL	lq4_row

lq4_done:
	VZEROUPPER
	RET

/* void lamqdot4_avx2(float *out4, float *w, float *x0, float *x1, float *x2, float *x3, int cols) */
TEXT lamqdot4_avx2(SB), 0, $0
	MOVQ	BP, DI			/* out4 */
	MOVQ	w+8(FP), SI		/* w */
	MOVQ	x0+16(FP), R8		/* x0 */
	MOVQ	x1+24(FP), R9		/* x1 */
	MOVQ	x2+32(FP), R10		/* x2 */
	MOVQ	x3+40(FP), R11		/* x3 */
	MOVL	cols+48(FP), CX		/* cols */
	VXORPS_Y(0, 0, 0)
	VXORPS_Y(1, 1, 1)
	VXORPS_Y(2, 2, 2)
	VXORPS_Y(3, 3, 3)
	SHRL	$3, CX			/* cols / 8 */
	TESTL	CX, CX
	JLE	ld4_hsum

ld4_loop:
	VMOVUPS_YLD0(4, R_SI)		/* w[j..j+7] */
	VFMADD231PS_YM0(0, 4, R_R8)
	VFMADD231PS_YM0(1, 4, R_R9)
	VFMADD231PS_YM0(2, 4, R_R10)
	VFMADD231PS_YM0(3, 4, R_R11)
	ADDQ	$32, SI
	ADDQ	$32, R8
	ADDQ	$32, R9
	ADDQ	$32, R10
	ADDQ	$32, R11
	DECL	CX
	JNZ	ld4_loop

ld4_hsum:
	/* hsum Y0 -> out4[0] */
	VEXTRACTF128(4, 0, 1)
	VADDPS_X(0, 0, 4)
	VMOVHLPS_X(4, 0, 0)
	VADDPS_X(0, 0, 4)
	VSHUFPS_X(4, 0, 0, 0x55)
	VADDSS_X(0, 0, 4)
	MOVSS	X0, 0(DI)

	/* hsum Y1 -> out4[1] */
	VEXTRACTF128(4, 1, 1)
	VADDPS_X(1, 1, 4)
	VMOVHLPS_X(4, 1, 1)
	VADDPS_X(1, 1, 4)
	VSHUFPS_X(4, 1, 1, 0x55)
	VADDSS_X(1, 1, 4)
	MOVSS	X1, 4(DI)

	/* hsum Y2 -> out4[2] */
	VEXTRACTF128(4, 2, 1)
	VADDPS_X(2, 2, 4)
	VMOVHLPS_X(4, 2, 2)
	VADDPS_X(2, 2, 4)
	VSHUFPS_X(4, 2, 2, 0x55)
	VADDSS_X(2, 2, 4)
	MOVSS	X2, 8(DI)

	/* hsum Y3 -> out4[3] */
	VEXTRACTF128(4, 3, 1)
	VADDPS_X(3, 3, 4)
	VMOVHLPS_X(4, 3, 3)
	VADDPS_X(3, 3, 4)
	VSHUFPS_X(4, 3, 3, 0x55)
	VADDSS_X(3, 3, 4)
	MOVSS	X3, 12(DI)

	VZEROUPPER
	RET

/*
 * void lamqgemm4x3_avx2(float *out12, float **w4, float **x3, int cols)
 * 4 weight rows x 3 tokens in exact 16 YMM registers (Y0..Y11 acc, Y12..Y14 x, Y15 w).
 * Cuts L3 x-streaming traffic by 4x vs lamqdot4_avx2.
 * out12 layout: out12[r * 3 + t].
 */
TEXT lamqgemm4x3_avx2(SB), 0, $0
	MOVQ	BP, DI			/* out12 */
	MOVQ	w4+8(FP), AX
	MOVQ	0(AX), SI		/* w0 */
	MOVQ	8(AX), R8		/* w1 */
	MOVQ	16(AX), R9		/* w2 */
	MOVQ	24(AX), R10		/* w3 */
	MOVQ	x3+16(FP), AX
	MOVQ	0(AX), R11		/* x0 */
	MOVQ	8(AX), R14		/* x1 */
	MOVQ	16(AX), R15		/* x2 */
	MOVL	cols+24(FP), CX
	VXORPS_Y(0, 0, 0)
	VXORPS_Y(1, 1, 1)
	VXORPS_Y(2, 2, 2)
	VXORPS_Y(3, 3, 3)
	VXORPS_Y(4, 4, 4)
	VXORPS_Y(5, 5, 5)
	VXORPS_Y(6, 6, 6)
	VXORPS_Y(7, 7, 7)
	VXORPS_Y(8, 8, 8)
	VXORPS_Y(9, 9, 9)
	VXORPS_Y(10, 10, 10)
	VXORPS_Y(11, 11, 11)
	SHRL	$3, CX
	TESTL	CX, CX
	JLE	lg43_hsum

lg43_loop:
	VMOVUPS_YLD0(12, R_R11)		/* x0 */
	VMOVUPS_YLD0(13, R_R14)		/* x1 */
	VMOVUPS_YLD0(14, R_R15)		/* x2 */

	VMOVUPS_YLD0(15, R_SI)		/* w0 */
	VFMADD231PS_Y(0, 15, 12)
	VFMADD231PS_Y(1, 15, 13)
	VFMADD231PS_Y(2, 15, 14)

	VMOVUPS_YLD0(15, R_R8)		/* w1 */
	VFMADD231PS_Y(3, 15, 12)
	VFMADD231PS_Y(4, 15, 13)
	VFMADD231PS_Y(5, 15, 14)

	VMOVUPS_YLD0(15, R_R9)		/* w2 */
	VFMADD231PS_Y(6, 15, 12)
	VFMADD231PS_Y(7, 15, 13)
	VFMADD231PS_Y(8, 15, 14)

	VMOVUPS_YLD0(15, R_R10)		/* w3 */
	VFMADD231PS_Y(9, 15, 12)
	VFMADD231PS_Y(10, 15, 13)
	VFMADD231PS_Y(11, 15, 14)

	ADDQ	$32, SI
	ADDQ	$32, R8
	ADDQ	$32, R9
	ADDQ	$32, R10
	ADDQ	$32, R11
	ADDQ	$32, R14
	ADDQ	$32, R15
	DECL	CX
	JNZ	lg43_loop

lg43_hsum:
	VEXTRACTF128(15, 0, 1);  VADDPS_X(0, 0, 15);   VMOVHLPS_X(15, 0, 0);   VADDPS_X(0, 0, 15);   VSHUFPS_X(15, 0, 0, 0x55);   VADDSS_X(0, 0, 15);   MOVSS X0, 0(DI)
	VEXTRACTF128(15, 1, 1);  VADDPS_X(1, 1, 15);   VMOVHLPS_X(15, 1, 1);   VADDPS_X(1, 1, 15);   VSHUFPS_X(15, 1, 1, 0x55);   VADDSS_X(1, 1, 15);   MOVSS X1, 4(DI)
	VEXTRACTF128(15, 2, 1);  VADDPS_X(2, 2, 15);   VMOVHLPS_X(15, 2, 2);   VADDPS_X(2, 2, 15);   VSHUFPS_X(15, 2, 2, 0x55);   VADDSS_X(2, 2, 15);   MOVSS X2, 8(DI)
	VEXTRACTF128(15, 3, 1);  VADDPS_X(3, 3, 15);   VMOVHLPS_X(15, 3, 3);   VADDPS_X(3, 3, 15);   VSHUFPS_X(15, 3, 3, 0x55);   VADDSS_X(3, 3, 15);   MOVSS X3, 12(DI)
	VEXTRACTF128(15, 4, 1);  VADDPS_X(4, 4, 15);   VMOVHLPS_X(15, 4, 4);   VADDPS_X(4, 4, 15);   VSHUFPS_X(15, 4, 4, 0x55);   VADDSS_X(4, 4, 15);   MOVSS X4, 16(DI)
	VEXTRACTF128(15, 5, 1);  VADDPS_X(5, 5, 15);   VMOVHLPS_X(15, 5, 5);   VADDPS_X(5, 5, 15);   VSHUFPS_X(15, 5, 5, 0x55);   VADDSS_X(5, 5, 15);   MOVSS X5, 20(DI)
	VEXTRACTF128(15, 6, 1);  VADDPS_X(6, 6, 15);   VMOVHLPS_X(15, 6, 6);   VADDPS_X(6, 6, 15);   VSHUFPS_X(15, 6, 6, 0x55);   VADDSS_X(6, 6, 15);   MOVSS X6, 24(DI)
	VEXTRACTF128(15, 7, 1);  VADDPS_X(7, 7, 15);   VMOVHLPS_X(15, 7, 7);   VADDPS_X(7, 7, 15);   VSHUFPS_X(15, 7, 7, 0x55);   VADDSS_X(7, 7, 15);   MOVSS X7, 28(DI)
	VEXTRACTF128(15, 8, 1);  VADDPS_X(8, 8, 15);   VMOVHLPS_X(15, 8, 8);   VADDPS_X(8, 8, 15);   VSHUFPS_X(15, 8, 8, 0x55);   VADDSS_X(8, 8, 15);   MOVSS X8, 32(DI)
	VEXTRACTF128(15, 9, 1);  VADDPS_X(9, 9, 15);   VMOVHLPS_X(15, 9, 9);   VADDPS_X(9, 9, 15);   VSHUFPS_X(15, 9, 9, 0x55);   VADDSS_X(9, 9, 15);   MOVSS X9, 36(DI)
	VEXTRACTF128(15, 10, 1); VADDPS_X(10, 10, 15); VMOVHLPS_X(15, 10, 10); VADDPS_X(10, 10, 15); VSHUFPS_X(15, 10, 10, 0x55); VADDSS_X(10, 10, 15); MOVSS X10, 40(DI)
	VEXTRACTF128(15, 11, 1); VADDPS_X(11, 11, 15); VMOVHLPS_X(15, 11, 11); VADDPS_X(11, 11, 15); VSHUFPS_X(15, 11, 11, 0x55); VADDSS_X(11, 11, 15); MOVSS X11, 44(DI)

	VZEROUPPER
	RET
