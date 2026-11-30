/*
 * Fork of sse2/ssse3 implementations. Adds in SSE4.1 support.

   General goal: replace the entire loading and unpacking loop:

MOVO X4, X5
PSHUFB X1, X5
PSRAL $24, X5
CVTPL2PS X5, X5
MULPS 0(SI), X5
ADDPS	X5, X8

with a single SSE4.1 PMOVSXBL, which does a sign-extending move.

PMOVSXBL 2(BX), X5
MULPS 0(SI), X5
ADDPS	X5, X8

As with SSSE3, SSE4 instructions are missing in 6a, so I use macros :/

This also replaces the initial MOVUPS of 16 bytes into XMM registers, so this takes us from 25
instructions per 16 elements down to 12.

 */

#define PMOVSXBD_2_BX_X5  BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x21; BYTE $0x6b; BYTE $0x02
#define PMOVSXBD_6_BX_X5  BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x21; BYTE $0x6b; BYTE $0x06
#define PMOVSXBD_10_BX_X5 BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x21; BYTE $0x6b; BYTE $0x0a
#define PMOVSXBD_14_BX_X5 BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x21; BYTE $0x6b; BYTE $0x0e
#define PMOVSXBD_18_BX_X5 BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x21; BYTE $0x6b; BYTE $0x12
#define PMOVSXBD_22_BX_X5 BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x21; BYTE $0x6b; BYTE $0x16
#define PMOVSXBD_26_BX_X5 BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x21; BYTE $0x6b; BYTE $0x1a
#define PMOVSXBD_30_BX_X5 BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x21; BYTE $0x6b; BYTE $0x1e

#define SKIP_CACHE BYTE $0x0f; BYTE $0x18; BYTE $0x43; BYTE $0x00

TEXT gemvq8_sse4(SB), 0, $0
	MOVQ	12(BP), BP /* BP = out->data (float*) */

	MOVQ	w+8(FP), BX	/* BX = w */
	MOVL	4(BX), DI	/* DI = w->rows */
	MOVL	8(BX), R9	/* R9 = w->cols */
	MOVQ	12(BX), BX	/* BX = w->data (BlockQ8_0*) */

	MOVQ	x+16(FP), R8	/* R8 = x */
	MOVQ	12(R8), R8	/* R8 = x->data (float*) */

	SHRL	$5, R9 /* R9 = nblocks = (w->cols / 32) */

	MOVL	$0, DX		/* DX = current row index i = 0 */

row:
	XORPS	X0, X0		/* X0 = float32 row accumulator = 0 */
	MOVQ	R8, SI		/* SI = current x pointer */
	MOVL	R9, CX		/* CX = block loop counter (nblocks) */

block:
	SKIP_CACHE
	/* Branchless FP16 -> FP32 scale decoding into X3 */
	MOVWLZX	0(BX), AX

	MOVL	AX, R10
	ANDL	$0x8000, R10
	SHLL	$16, R10

	MOVL	AX, R11
	SHRL	$10, R11
	ANDL	$0x1f, R11

	XORL	R12, R12
	TESTL	R11, R11
	SETNE	R12
	NEGL	R12

	ADDL	$112, R11
	ANDL	R12, R11
	SHLL	$23, R11

	ANDL	$0x03ff, AX
	ANDL	R12, AX
	SHLL	$13, AX

	ORL	R10, AX
	ORL	R11, AX
	MOVD	AX, X3

	XORPS	X8, X8

	PMOVSXBD_2_BX_X5	/* PMOVSXBD 2(BX), X5 */
	CVTPL2PS X5, X5
	MULPS	0(SI), X5
	ADDPS	X5, X8

	PMOVSXBD_6_BX_X5	/* PMOVSXBD 6(BX), X5 */
	CVTPL2PS X5, X5
	MULPS	16(SI), X5
	ADDPS	X5, X8

	PMOVSXBD_10_BX_X5	/* PMOVSXBD 10(BX), X5 */
	CVTPL2PS X5, X5
	MULPS	32(SI), X5
	ADDPS	X5, X8

	PMOVSXBD_14_BX_X5	/* PMOVSXBD 14(BX), X5 */
	CVTPL2PS X5, X5
	MULPS	48(SI), X5
	ADDPS	X5, X8

	PMOVSXBD_18_BX_X5	/* PMOVSXBD 18(BX), X5 */
	CVTPL2PS X5, X5
	MULPS	64(SI), X5
	ADDPS	X5, X8

	PMOVSXBD_22_BX_X5	/* PMOVSXBD 22(BX), X5 */
	CVTPL2PS X5, X5
	MULPS	80(SI), X5
	ADDPS	X5, X8

	PMOVSXBD_26_BX_X5	/* PMOVSXBD 26(BX), X5 */
	CVTPL2PS X5, X5
	MULPS	96(SI), X5
	ADDPS	X5, X8

	PMOVSXBD_30_BX_X5	/* PMOVSXBD 30(BX), X5 */
	CVTPL2PS X5, X5
	MULPS	112(SI), X5
	ADDPS	X5, X8

	HADDPS	X8, X8
	HADDPS	X8, X8

	MULSS	X3, X8
	ADDSS	X8, X0

	ADDQ	$34, BX		/* Advance weight pointer (34 bytes per block) */
	ADDQ	$128, SI	/* Advance activation pointer (128 bytes per block) */
	DECL	CX
	JNZ	block

	/* Store result directly to out->data using base BP */
	MOVLQSX DX, AX
	MOVSS	X0, (BP)(AX*4)

	INCL	DX
	CMPL DX, DI
	JNZ	row

done:
	RET

/*
 * Implements SSE4.1 kernel for `void gemvq4(Tensor *out, Tensor *w, Tensor *x)`
 *   BP == out+0(FP)  -> Tensor *out (1st arg)
 *   w+8(FP)          -> Tensor *w   (2nd arg)
 *   x+16(FP)         -> Tensor *x   (3rd arg)
 *
 * Tensor structure layout:
 *   kind int32 @ 0
 *   rows int32 @ 4
 *   cols int32 @ 8
 *   data void* @ 12
 */

/*
 * Optimized SSE4.1 kernel for `void gemvq4(Tensor *out, Tensor *w, Tensor *x)`
 *   BP == out+0(FP)  -> Tensor *out (1st arg)
 *   w+8(FP)          -> Tensor *w   (2nd arg)
 *   x+16(FP)         -> Tensor *x   (3rd arg)
 *
 * Tensor structure layout:
 *   kind int32 @ 0
 *   rows int32 @ 4
 *   cols int32 @ 8
 *   data void* @ 12
 */

#define PMOVZXBD_2_BX_X5  BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x31; BYTE $0x6b; BYTE $0x02
#define PMOVZXBD_6_BX_X5  BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x31; BYTE $0x6b; BYTE $0x06
#define PMOVZXBD_10_BX_X5 BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x31; BYTE $0x6b; BYTE $0x0a
#define PMOVZXBD_14_BX_X5 BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x31; BYTE $0x6b; BYTE $0x0e

DATA const_eight_f32<>+0x00(SB)/4, $0x41000000 /* 8.0f */
DATA const_eight_f32<>+0x04(SB)/4, $0x41000000
DATA const_eight_f32<>+0x08(SB)/4, $0x41000000
DATA const_eight_f32<>+0x0c(SB)/4, $0x41000000
GLOBL const_eight_f32<>(SB), 8, $16

DATA const_low_nibble_mask<>+0x00(SB)/4, $0x0000000f
DATA const_low_nibble_mask<>+0x04(SB)/4, $0x0000000f
DATA const_low_nibble_mask<>+0x08(SB)/4, $0x0000000f
DATA const_low_nibble_mask<>+0x0c(SB)/4, $0x0000000f
GLOBL const_low_nibble_mask<>(SB), 8, $16

TEXT gemvq4_sse4(SB), 0, $0
	MOVQ	12(BP), BP		/* BP = out->data (float*) */

	MOVQ	w+8(FP), BX		/* BX = w */
	MOVL	4(BX), DI		/* DI = w->rows */
	MOVL	8(BX), R9		/* R9 = w->cols */
	MOVQ	12(BX), BX		/* BX = w->data (BlockQ4_0*) */

	MOVQ	x+16(FP), R8		/* R8 = x */
	MOVQ	12(R8), R8		/* R8 = x->data (float*) */

	SHRL	$5, R9			/* R9 = nblocks = (w->cols / 32) */

	/* Broadcast constants */
	MOVUPS	const_eight_f32<>(SB), X2
	MOVUPS	const_low_nibble_mask<>(SB), X15

	MOVL	$0, DX			/* DX = current row index i = 0 */

row4:
	XORPS	X0, X0			/* X0 = float32 row accumulator = 0 */
	MOVQ	R8, SI			/* SI = current x pointer */
	MOVL	R9, CX			/* CX = block loop counter (nblocks) */

block4:
	SKIP_CACHE

	/* Branchless FP16 -> FP32 scale decoding into X3 */
	MOVWLZX	0(BX), AX

	MOVL	AX, R10
	ANDL	$0x8000, R10
	SHLL	$16, R10

	MOVL	AX, R11
	SHRL	$10, R11
	ANDL	$0x1f, R11

	XORL	R12, R12
	TESTL	R11, R11
	SETNE	R12
	NEGL	R12

	ADDL	$112, R11
	ANDL	R12, R11
	SHLL	$23, R11

	ANDL	$0x03ff, AX
	ANDL	R12, AX
	SHLL	$13, AX

	ORL	R10, AX
	ORL	R11, AX
	MOVD	AX, X3

	/* Clear 4 block accumulators to pipeline FP adds */
	XORPS	X8, X8
	XORPS	X9, X9
	XORPS	X10, X10
	XORPS	X11, X11

	/* ------------------------------------------------------------- */
	/* Chunk 0: bytes 0..3 -> low: x[0..3], high: x[16..19]          */
	/* ------------------------------------------------------------- */
	PMOVZXBD_2_BX_X5
	MOVO	X5, X6
	PSRLL	$4, X5			/* High nibbles in X5 */
	PAND	X15, X6			/* Low nibbles in X6 */

	CVTPL2PS X6, X6
	CVTPL2PS X5, X5

	SUBPS	X2, X6
	SUBPS	X2, X5

	MULPS	0(SI), X6
	MULPS	64(SI), X5

	ADDPS	X6, X8
	ADDPS	X5, X9

	/* ------------------------------------------------------------- */
	/* Chunk 1: bytes 4..7 -> low: x[4..7], high: x[20..23]          */
	/* ------------------------------------------------------------- */
	PMOVZXBD_6_BX_X5
	MOVO	X5, X6
	PSRLL	$4, X5
	PAND	X15, X6

	CVTPL2PS X6, X6
	CVTPL2PS X5, X5

	SUBPS	X2, X6
	SUBPS	X2, X5

	MULPS	16(SI), X6
	MULPS	80(SI), X5

	ADDPS	X6, X10
	ADDPS	X5, X11

	/* ------------------------------------------------------------- */
	/* Chunk 2: bytes 8..11 -> low: x[8..11], high: x[24..27]        */
	/* ------------------------------------------------------------- */
	PMOVZXBD_10_BX_X5
	MOVO	X5, X6
	PSRLL	$4, X5
	PAND	X15, X6

	CVTPL2PS X6, X6
	CVTPL2PS X5, X5

	SUBPS	X2, X6
	SUBPS	X2, X5

	MULPS	32(SI), X6
	MULPS	96(SI), X5

	ADDPS	X6, X8
	ADDPS	X5, X9

	/* ------------------------------------------------------------- */
	/* Chunk 3: bytes 12..15 -> low: x[12..15], high: x[28..31]      */
	/* ------------------------------------------------------------- */
	PMOVZXBD_14_BX_X5
	MOVO	X5, X6
	PSRLL	$4, X5
	PAND	X15, X6

	CVTPL2PS X6, X6
	CVTPL2PS X5, X5

	SUBPS	X2, X6
	SUBPS	X2, X5

	MULPS	48(SI), X6
	MULPS	112(SI), X5

	ADDPS	X6, X10
	ADDPS	X5, X11

	/* Collapse 4 accumulators to X8 */
	ADDPS	X9, X8
	ADDPS	X11, X10
	ADDPS	X10, X8

	/* Horizontal reduction across block */
	HADDPS	X8, X8
	HADDPS	X8, X8

	MULSS	X3, X8
	ADDSS	X8, X0

	ADDQ	$18, BX			/* 18 bytes per Q4_0 block */
	ADDQ	$128, SI		/* 32 floats = 128 bytes per block */
	DECL	CX
	JNZ	block4

	/* Store result directly to out->data */
	MOVLQSX	DX, AX
	MOVSS	X0, (BP)(AX*4)

	INCL	DX
	CMPL	DX, DI
	JNZ	row4

	RET
