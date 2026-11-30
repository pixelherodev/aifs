#include "avx.h"

/*
 * Implements kernel for `void gemvq8(Tensor *out, Tensor *w, Tensor *x)`
 *   BP==out+0(FP)  -> Tensor *out (1st arg)
 *   w+8(FP)        -> Tensor *w   (2nd arg)
 *   x+16(FP)       -> Tensor *x   (3rd arg)
 *
 * Tensor structure layout:
 *   kind int32 @ 0
 *   rows int32 @ 4
 *   cols int32 @ 8
 *   data void* @ 12
 *
 * Heavily annotated and over-explained with pseudo-C because I don't trust my asm, this is the first
SSE I've handwritten.

 General algorithm:

	for(r = 0; r < rows; r++){
		o[r] = 0;
		for(c = 0; c < cols; c++)
			o[r] += w[r*cols+c] * x[c];
	}

Basically, we have a matrix ∈ ℝ[rows, cols]. An input vector ∈ ℝ[cols]. An output vector ∈ ℝ[rows].

Each row of the output vector is set to the dot product of the input vector and the correspending row of the matrix.

Now, we're implementing this for Q8_0, so there's overhead logic to deal with that. Basically,
weights are stored as blocks with a scale factor, and need unpacked on-the-fly. Using SSE, we get 128-bit registers.
With 8-bit weights, that means 16 weights per register. So we get a 16x reduction in compute needed
vs the C implementation - we load 16 weights at a time into SSE XMM registers, use vector multiplication and
accumulation instructions to operate on 16 at a time.

Intermediate translation: "for each row, zero the accumulator, multiply the columns of the current row with the columns
of the activation, sum those multiplicative results, that's the row output."

Q8_0 has F16 scale, then 32 int8 weights. So, we first convert the scale, and then handle all 32 weights in two sets,
since we operate on 16 per operation set. So each block is two main units of execution. Blocks are per-row. So e.g.
dim=1024, we have 64 blocks of 32 per row.

=> loop over rows, and within rows, loop over blocks

Each row goes over every column of `x`. Which means we snapshot x->data at initialization, and copy it for each row.

At the end of each block, we check if we've hit nblocks, and if so, we're done with the block loop.
At the end of each row, we check if we've hit w->rows, and if so, we're done and return.

The block loop is the main heart, then, and there's one more trick factor: activations are in float32. Which means
we need to convert weights to float32 before execution. ...which also means I was wrong about doing 16 at a time.
I'll need to try a gemvq8q8 next :/ But for now... okay, we operate on _4_ at a time.

So for each block:

• Convert scale factor on the fly, advance to weights.
• Load the first 4 weights into an XMM register
	• Convert them to float32
• Load the first 4 activation weights into an XMM register
• Multiply the two together
Repeat 7 times, we'll have done all 32 weights into 8 XMM registers?
• Load the second 16 weights into an XMM register
• Load the second 16 activation weights into an XMM register
• Multiply the two together

This yields 8 registers, each of which contains _4_ multiplication results.

So, we add the 4 registers together, and then do a horizontal add across the 4-vector to yield a single sum of all 32.


 */
TEXT vecaddf32_sse(SB), 0, $0
	MOVL	4(BP), AX	/* AX = dst->rows */
	IMULL	8(BP), AX	/* AX = n = rows * cols */
	MOVQ	12(BP), DI	/* DI = dst->data (float*) */

	MOVQ	src+8(FP), BX	/* BX = src (Tensor*) */
	MOVQ	12(BX), BX	/* BX = src->data (float*) */

	MOVL	AX, CX		/* Preserve n for scalar tail */
	SHRL	$4, AX		/* AX = nblocks = n / 16 */
	JZ	tail

loop16:
	SKIP_CACHE
	/* Sub-block 0: elements 0..3 */
	MOVUPS	0(BX), X2
	ADDPS	0(DI), X2
	MOVUPS	X2, 0(DI)

	/* Sub-block 1: elements 4..7 */
	MOVUPS	16(BX), X2
	ADDPS	16(DI), X2
	MOVUPS	X2, 16(DI)

	/* Sub-block 2: elements 8..11 */
	MOVUPS	32(BX), X2
	ADDPS	32(DI), X2
	MOVUPS	X2, 32(DI)

	/* Sub-block 3: elements 12..15 */
	MOVUPS	48(BX), X2
	ADDPS	48(DI), X2
	MOVUPS	X2, 48(DI)

	ADDQ	$64, BX		/* Advance src pointer (16 floats = 64 bytes) */
	ADDQ	$64, DI		/* Advance dst pointer (16 floats = 64 bytes) */
	DECL	AX
	JNZ	loop16

tail:
	/* 2. Handle scalar tail (n & 15) */
	ANDL	$15, CX
	JZ	done

tail_loop:
	MOVSS	0(BX), X2	/* Load FP32 float */
	ADDSS	0(DI), X2	/* Scalar float addition */
	MOVSS	X2, 0(DI)

	ADDQ	$4, BX
	ADDQ	$4, DI
	DECL	CX
	JNZ	tail_loop

done:
	RET

TEXT rmsnormf32_sse(SB), 0, $0
	/*
	 * Signature: void rmsnormf32_sse(Tensor *out, Tensor *in, Tensor *w, float scale)
	 *
	 * out+0(FP)    -> BP (Tensor *out)
	 * in+8(FP)     -> R8 (Tensor *in)
	 * w+16(FP)     -> R9 (Tensor *w)
	 * scale+24(FP) -> X0 (float scale)
	 */

	/* Broadcast scale across all 4 lanes of X0 */
	MOVSS	scale+24(FP), X0
	SHUFPS	$0x00, X0, X0		/* X0 = [scale, scale, scale, scale] */

	/* Extract dimensions and base pointers */
	MOVQ	in+8(FP), R8
	MOVL	4(R8), AX		/* AX = in->rows */
	IMULL	8(R8), AX		/* AX = n = rows * cols */

	MOVQ	12(BP), DI		/* DI = out->data (float*) */
	MOVQ	12(R8), SI		/* SI = in->data  (float*) */
	MOVQ	w+16(FP), R9
	MOVQ	12(R9), DX		/* DX = w->data   (float*) */

	MOVL	AX, CX			/* CX = preserve n for tail */
	SHRL	$4, AX			/* AX = n / 16 */
	JZ	rmstail

rmsloop16:
	/* Sub-block 0: elements 0..3 */
	MOVUPS	0(SI), X1
	MULPS	0(DX), X1
	MULPS	X0, X1
	MOVUPS	X1, 0(DI)

	/* Sub-block 1: elements 4..7 */
	MOVUPS	16(SI), X2
	MULPS	16(DX), X2
	MULPS	X0, X2
	MOVUPS	X2, 16(DI)

	/* Sub-block 2: elements 8..11 */
	MOVUPS	32(SI), X3
	MULPS	32(DX), X3
	MULPS	X0, X3
	MOVUPS	X3, 32(DI)

	/* Sub-block 3: elements 12..15 */
	MOVUPS	48(SI), X4
	MULPS	48(DX), X4
	MULPS	X0, X4
	MOVUPS	X4, 48(DI)

	ADDQ	$64, SI
	ADDQ	$64, DX
	ADDQ	$64, DI
	DECL	AX
	JNZ	rmsloop16

rmstail:
	ANDL	$15, CX
	JZ	rmsdone

rmstail_loop:
	MOVSS	0(SI), X1
	MULSS	0(DX), X1
	MULSS	X0, X1
	MOVSS	X1, 0(DI)

	ADDQ	$4, SI
	ADDQ	$4, DX
	ADDQ	$4, DI
	DECL	CX
	JNZ	rmstail_loop

rmsdone:
	RET

TEXT vecsumsqf32_sse(SB), 0, $0
	/*
	 * Signature: float vecsumsqf32_sse(Tensor *in)
	 * BP == in+0(FP) -> Tensor *in
	 * Returns sum of squares in X0
	 */
	MOVL	4(BP), AX		/* AX = in->rows */
	IMULL	8(BP), AX		/* AX = n = rows * cols */
	MOVQ	12(BP), SI		/* SI = in->data (float*) */

	XORPS	X0, X0
	XORPS	X1, X1
	XORPS	X2, X2
	XORPS	X3, X3

	MOVL	AX, CX
	SHRL	$4, AX			/* AX = n / 16 */
	JZ	vsstail

vssloop16:
	MOVUPS	0(SI), X4
	MULPS	X4, X4
	ADDPS	X4, X0

	MOVUPS	16(SI), X5
	MULPS	X5, X5
	ADDPS	X5, X1

	MOVUPS	32(SI), X6
	MULPS	X6, X6
	ADDPS	X6, X2

	MOVUPS	48(SI), X7
	MULPS	X7, X7
	ADDPS	X7, X3

	ADDQ	$64, SI
	DECL	AX
	JNZ	vssloop16

vsstail:
	ADDPS	X1, X0
	ADDPS	X3, X2
	ADDPS	X2, X0

	/* Horizontal sum of 4 floats in X0 */
	MOVHLPS	X0, X1			/* X1 = [x2, x3, ?, ?] */
	ADDPS	X1, X0			/* X0 = [x0+x2, x1+x3, ?, ?] */
	MOVUPS	X0, X1
	SHUFPS	$0x55, X1, X1		/* broadcast lane 1 to lane 0 */
	ADDSS	X1, X0			/* X0[0] = (x0+x2) + (x1+x3) */

	/* Scalar tail (n & 15) */
	ANDL	$15, CX
	JZ	vssdone

vsstail_loop:
	MOVSS	0(SI), X1
	MULSS	X1, X1
	ADDSS	X1, X0
	ADDQ	$4, SI
	DECL	CX
	JNZ	vsstail_loop

vssdone:
	RET
