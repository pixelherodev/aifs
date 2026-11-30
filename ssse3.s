/*
 * Fork of sse2.s implementation. Adds in SSSE3 support - which basically just means using PSHUFB
   to set up registers on each iteration. See sse2.s for general notes.

   General goal: replace the several-instructions used for each 4 integers to be set up:

	MOVO	X4, X5
	PUNPCKLBW X5, X5
	PSRAW	$8, X5

	MOVO	X5, X6
	PUNPCKLWL X6, X6
	PSRAL	$16, X6
	CVTPL2PS X6, X6
	MOVUPS	0(SI), X7
	MULPS	X7, X6
	ADDPS	X6, X8

	MOVO	X5, X6
	PUNPCKHWL X6, X6
	PSRAL	$16, X6
	CVTPL2PS X6, X6
	MOVUPS	16(SI), X7
	MULPS	X7, X6
	ADDPS	X6, X8

   The old approach involved loading each set of four one at a time:
- First, we'd load eight of them into an XMM register.
- Then we'd unpack the lower four and process them
- Then we'd unpack the upper four and process them
- Then the second set of eight, the same way

We start with 
	MOVUPS	2(BX), X4

So 16 weights are all in X4; X4 is a vector if 16 i8s.

PSHUFB lets us shuffle bytes from a source register based on a mask. We'll need four masks,
one for each set of four. We load the masks into four XMM registers (...I left X1 and X2 unused
at some point in the prior implementation, so X1, X2, X9, X10).

Then general outline should be:

MOVO X4, X5
PSHUFB X1, X5
// This has X5 with the lower four; needs sign-extended still
PSRAL $24, X5
// Now X5 is i32; we need f32:
CVTPL2PS X5, X5
// And existing FMA:
MOVUPS 0(SI), X6
MULPS X5, X6
ADDPS	X6, X8

Seven instructions per set of four, vs 17 per 8.

...except, double checking instruction reference, MULPS can take the memory location as source as long as it's aligned.
Which it is. So, SSE2 version and this one both save another instruction _and_ register:

MOVO X4, X5
PSHUFB X1, X5
PSRAL $24, X5
CVTPL2PS X5, X5
MULPS 0(SI), X5
ADDPS	X5, X8

12 per 8 rather than 15 per 8. Also freezs up X6.

Mask 1 needs to take the lower four from a 32-byte and splay them out to

b0, 0, 0, 0, b1, 0, 0, 0, ...

So that's 0x00808080018080800280808003808080

...pshufb isn't supported by 6a [yet]. For now, macros :/

 */

#define PSHUFB_X1_X5  BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x00; BYTE $0xe9
#define PSHUFB_X2_X5  BYTE $0x66; BYTE $0x0f; BYTE $0x38; BYTE $0x00; BYTE $0xea
#define PSHUFB_X9_X5  BYTE $0x66; BYTE $0x41; BYTE $0x0f; BYTE $0x38; BYTE $0x00; BYTE $0xe9
#define PSHUFB_X10_X5 BYTE $0x66; BYTE $0x41; BYTE $0x0f; BYTE $0x38; BYTE $0x00; BYTE $0xea

DATA mask1+0(SB)/4,  $0x00808080
DATA mask1+4(SB)/4,  $0x01808080
DATA mask1+8(SB)/4,  $0x02808080
DATA mask1+12(SB)/4, $0x03808080
GLOBL mask1(SB), $16

DATA mask2+0(SB)/4,  $0x04808080
DATA mask2+4(SB)/4,  $0x05808080
DATA mask2+8(SB)/4,  $0x06808080
DATA mask2+12(SB)/4, $0x07808080
GLOBL mask2(SB), $16

DATA mask3+0(SB)/4,  $0x08808080
DATA mask3+4(SB)/4,  $0x09808080
DATA mask3+8(SB)/4,  $0x0a808080
DATA mask3+12(SB)/4, $0x0b808080
GLOBL mask3(SB), $16

DATA mask4+0(SB)/4,  $0x0c808080
DATA mask4+4(SB)/4,  $0x0d808080
DATA mask4+8(SB)/4,  $0x0e808080
DATA mask4+12(SB)/4, $0x0f808080
GLOBL mask4(SB), $16

TEXT gemvq8_ssse3(SB), 0, $0
	MOVQ	12(BP), BP /* BP = out->data (float*) */

	MOVQ	w+8(FP), BX	/* BX = w */
	MOVL	4(BX), DI	/* DI = w->rows */
	MOVL	8(BX), R9	/* R9 = w->cols */
	MOVQ	12(BX), BX	/* BX = w->data (BlockQ8_0*) */

	MOVQ	x+16(FP), R8	/* R8 = x */
	MOVQ	12(R8), R8	/* R8 = x->data (float*) */

	SHRL	$5, R9 /* R9 = nblocks = (w->cols / 32) */

	MOVL	$0, DX		/* DX = current row index i = 0 */

	MOVAPS mask1(SB), X1
	MOVAPS mask2(SB), X2
	MOVAPS mask3(SB), X9
	MOVAPS mask4(SB), X10

row:
	XORPS	X0, X0		/* X0 = float32 row accumulator = 0 */
	MOVQ	R8, SI		/* SI = current x pointer */
	MOVL	R9, CX		/* CX = block loop counter (nblocks) */

block:
	/* Branchless FP16 -> FP32 scale decoding */
	MOVWLZX	0(BX), AX	/* AX = raw fp16 scale */
	/* Extract sign bit: bit 15 -> bit 31 */
	MOVL	AX, R10
	ANDL	$0x8000, R10
	SHLL	$16, R10
	/* Extract 5-bit exponent: bits 10..14 */
	MOVL	AX, R11
	SHRL	$10, R11
	ANDL	$0x1f, R11	/* R11 = E16 */
	/* Test if exponent == 0. If E16 > 0, mask = 0xFFFFFFFF, else 0x00000000 */
	XORL	R12, R12
	TESTL	R11, R11
	SETNE	R12
	NEGL	R12
	/* Re-bias exponent: (E16 + 112) & mask */
	ADDL	$112, R11
	ANDL	R12, R11
	SHLL	$23, R11
	/* If exponent was zero, mask ensures we got a zero out; otherwise, we got the rebiased exponent */
	/* Fuck branching. */
	/* Extract 10-bit mantissa: bits 0..9 & mask */
	ANDL	$0x03ff, AX
	ANDL	R12, AX
	SHLL	$13, AX
	/* Recombine sign | exponent | mantissa */
	ORL	R10, AX
	ORL	R11, AX
	MOVD	AX, X3		/* X3 = scalar scale factor in FP32 */

	XORPS	X8, X8		/* Clear row/block accumulator */

	/* 1. Process qs[0..15] (offset 2) */
	MOVUPS	2(BX), X4

	/* qs[0..3] */
	MOVO	X4, X5
	PSHUFB_X1_X5
	PSRAL	$24, X5
	CVTPL2PS X5, X5
	MULPS	0(SI), X5
	ADDPS	X5, X8

	/* qs[4..7] */
	MOVO	X4, X5
	PSHUFB_X2_X5
	PSRAL	$24, X5
	CVTPL2PS X5, X5
	MULPS	16(SI), X5
	ADDPS	X5, X8

	/* qs[8..11] */
	MOVO	X4, X5
	PSHUFB_X9_X5
	PSRAL	$24, X5
	CVTPL2PS X5, X5
	MULPS	32(SI), X5
	ADDPS	X5, X8

	/* qs[12..15] */
	MOVO	X4, X5
	PSHUFB_X10_X5
	PSRAL	$24, X5
	CVTPL2PS X5, X5
	MULPS	48(SI), X5
	ADDPS	X5, X8

	/* 2. Process qs[16..31] (offset 18) */
	MOVUPS	18(BX), X4

	/* qs[16..19] */
	MOVO	X4, X5
	PSHUFB_X1_X5
	PSRAL	$24, X5
	CVTPL2PS X5, X5
	MULPS	64(SI), X5
	ADDPS	X5, X8

	/* qs[20..23] */
	MOVO	X4, X5
	PSHUFB_X2_X5
	PSRAL	$24, X5
	CVTPL2PS X5, X5
	MULPS	80(SI), X5
	ADDPS	X5, X8

	/* qs[24..27] */
	MOVO	X4, X5
	PSHUFB_X9_X5
	PSRAL	$24, X5
	CVTPL2PS X5, X5
	MULPS	96(SI), X5
	ADDPS	X5, X8

	/* qs[28..31] */
	MOVO	X4, X5
	PSHUFB_X10_X5
	PSRAL	$24, X5
	CVTPL2PS X5, X5
	MULPS	112(SI), X5
	ADDPS	X5, X8

	HADDPS	X8, X8
	HADDPS	X8, X8

	MULSS	X3, X8
	ADDSS	X8, X0

	ADDQ	$34, BX
	ADDQ	$128, SI
	DECL	CX
	JNZ	block

	MOVLQSX DX, AX
	MOVSS	X0, (BP)(AX*4)

	INCL	DX
	CMPL	DX, DI
	JNZ	row

	RET
