TEXT cpuid(SB), 0, $0
	MOVL	BP, AX
	MOVL	cx+8(FP), CX
	CPUID
	MOVQ	r+16(FP), BP
	MOVL	AX, 0(BP)
	MOVL	BX, 4(BP)
	MOVL	CX, 8(BP)
	MOVL	DX, 12(BP)
	RET

TEXT pause(SB), 0, $0
    BYTE $0xf3; BYTE $0x90    /* PAUSE */
    RET

TEXT monitorx(SB), 0, $0
	MOVQ	BP, AX
	XORL	CX, CX
	XORL	DX, DX
	BYTE	$0x0F; BYTE $0x01; BYTE $0xFA
	RET

TEXT mwaitx(SB), 0, $0
	XORL	AX, AX
	XORL	CX, CX
	BYTE	$0x0F; BYTE $0x01; BYTE $0xFB
	RET

TEXT xgetbv0(SB), 0, $0
	XORL	CX, CX
	BYTE	$0x0F; BYTE $0x01; BYTE $0xD0
	SHLQ	$32, DX
	ORQ	DX, AX
	RET

TEXT fma_kernel_sse(SB), 0, $0
	MOVQ	BP, SI			/* SI = float *src (1st arg is passed in BP) */
	MOVL	nfloats+8(FP), CX	/* CX = nfloats (2nd arg, 8(FP)) */
	MOVL	pf_dist_floats+16(FP), DX/* DX = pf_dist_floats (3rd arg, 16(FP)) */

	/* Clear accumulators in XMM registers */
	XORPS	X0, X0
	XORPS	X1, X1
	XORPS	X2, X2
	XORPS	X3, X3

	XORQ	AX, AX			/* AX = j = 0 */

loop:
	CMPQ	AX, CX
	JGE	done

	/* Check if prefetching is enabled (pf_dist_floats > 0) */
	TESTL	DX, DX
	JZ	noprefetch

	/* Compute target address: DI = src + (j + pf_dist_floats) * 4 */
	MOVL	AX, DI
	ADDL	DX, DI
	LEAQ	(SI)(DI*4), DI
	BYTE	$0x0f; BYTE $0x18; BYTE $0x07	/* PREFETCHNTA 0(DI) */

noprefetch:
	/* Load 64 bytes (16 floats / 1 cache line) into X4-X7 */
	LEAQ	(SI)(AX*4), BX
	MOVUPS	0(BX), X4
	MOVUPS	16(BX), X5
	MOVUPS	32(BX), X6
	MOVUPS	48(BX), X7

	/* 128-bit SIMD Vector Math across register accumulators */
	ADDPS	X4, X0
	MULPS	X5, X0
	ADDPS	X6, X1
	MULPS	X7, X1
	ADDPS	X5, X2
	MULPS	X4, X2
	ADDPS	X7, X3
	MULPS	X6, X3

	ADDQ	$16, AX			/* Stride 16 floats (64 bytes) */
	JMP	loop

done:
	RET
