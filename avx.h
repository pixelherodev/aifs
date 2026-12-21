/*
 * Parameterized AVX/AVX2/FMA encoders for Plan 9 6a and p9asm2gas.py (GAS).
 * Expressions use only +, -, |, &, ^, <<, >>, () so both assemblers accept them.
 * Operand order follows Intel/C destination-first convention: OP(dst, src1, src2).
 */

#define R_AX  0
#define R_CX  1
#define R_DX  2
#define R_BX  3
#define R_SP  4
#define R_BP  5
#define R_SI  6
#define R_DI  7
#define R_R8  8
#define R_R9  9
#define R_R10 10
#define R_R11 11
#define R_R12 12
#define R_R13 13
#define R_R14 14
#define R_R15 15

#define VEX3(r, x, b, m, w, v, l, p) \
	BYTE $0xc4; \
	BYTE $((((((r)>>3)&1)^1)<<7) | (((((x)>>3)&1)^1)<<6) | (((((b)>>3)&1)^1)<<5) | (m)); \
	BYTE $(((w)<<7) | ((((v)&15)^15)<<3) | ((l)<<2) | (p))

#define D32(d) \
	BYTE $((d)&0xff); BYTE $(((d)>>8)&0xff); BYTE $(((d)>>16)&0xff); BYTE $(((d)>>24)&0xff)

#define M_RR(r, m)       BYTE $(0xc0 | (((r)&7)<<3) | ((m)&7))
#define M_0(r, b)        BYTE $((((r)&7)<<3) | ((b)&7))
#define M_8(r, b, d)     BYTE $(0x40 | (((r)&7)<<3) | ((b)&7)); BYTE $((d)&0xff)
#define M_32(r, b, d)    BYTE $(0x80 | (((r)&7)<<3) | ((b)&7)); D32(d)
#define M_S0(r)          BYTE $(0x04 | (((r)&7)<<3)); BYTE $0x24
#define M_S8(r, d)       BYTE $(0x44 | (((r)&7)<<3)); BYTE $0x24; BYTE $((d)&0xff)
#define M_S32(r, d)      BYTE $(0x84 | (((r)&7)<<3)); BYTE $0x24; D32(d)
#define M_X0(r, x, b)    BYTE $(0x04 | (((r)&7)<<3)); BYTE $((((x)&7)<<3) | ((b)&7))
#define M_X8(r, x, b, d) BYTE $(0x44 | (((r)&7)<<3)); BYTE $((((x)&7)<<3) | ((b)&7)); BYTE $((d)&0xff)

#define VRR(m,w,l,p,op,r,v,rm)     VEX3(r, 0, rm, m, w, v, l, p); BYTE $(op); M_RR(r, rm)
#define VRRI(m,w,l,p,op,r,v,rm,i)  VEX3(r, 0, rm, m, w, v, l, p); BYTE $(op); M_RR(r, rm); BYTE $(i)
#define VM0(m,w,l,p,op,r,v,b)      VEX3(r, 0, b, m, w, v, l, p); BYTE $(op); M_0(r, b)
#define VM8(m,w,l,p,op,r,v,b,d)    VEX3(r, 0, b, m, w, v, l, p); BYTE $(op); M_8(r, b, d)
#define VM32(m,w,l,p,op,r,v,b,d)   VEX3(r, 0, b, m, w, v, l, p); BYTE $(op); M_32(r, b, d)
#define VS0(m,w,l,p,op,r,v,b)      VEX3(r, 0, b, m, w, v, l, p); BYTE $(op); M_S0(r)
#define VS8(m,w,l,p,op,r,v,b,d)    VEX3(r, 0, b, m, w, v, l, p); BYTE $(op); M_S8(r, d)
#define VS32(m,w,l,p,op,r,v,b,d)   VEX3(r, 0, b, m, w, v, l, p); BYTE $(op); M_S32(r, d)
#define VX0(m,w,l,p,op,r,v,x,b)    VEX3(r, x, b, m, w, v, l, p); BYTE $(op); M_X0(r, x, b)
#define VX8(m,w,l,p,op,r,v,x,b,d)  VEX3(r, x, b, m, w, v, l, p); BYTE $(op); M_X8(r, x, b, d)

/* Floating-point arithmetic (YMM & XMM) */
#define VADDPS_Y(d,a,b)       VRR(1,0,1,0,0x58, d, a, b)
#define VADDPS_X(d,a,b)       VRR(1,0,0,0,0x58, d, a, b)
#define VADDSS_X(d,a,b)       VRR(1,0,0,2,0x58, d, a, b)
#define VSUBPS_Y(d,a,b)       VRR(1,0,1,0,0x5c, d, a, b)
#define VSUBPS_X(d,a,b)       VRR(1,0,0,0,0x5c, d, a, b)
#define VMULPS_Y(d,a,b)       VRR(1,0,1,0,0x59, d, a, b)
#define VMULPS_X(d,a,b)       VRR(1,0,0,0,0x59, d, a, b)
#define VDIVPS_Y(d,a,b)       VRR(1,0,1,0,0x5e, d, a, b)
#define VMAXPS_Y(d,a,b)       VRR(1,0,1,0,0x5f, d, a, b)
#define VMAXPS_X(d,a,b)       VRR(1,0,0,0,0x5f, d, a, b)
#define VMINPS_Y(d,a,b)       VRR(1,0,1,0,0x5d, d, a, b)
#define VRCPPS_Y(d,s)         VRR(1,0,1,0,0x53, d, 0, s)
#define VANDPS_Y(d,a,b)       VRR(1,0,1,0,0x54, d, a, b)
#define VXORPS_Y(d,a,b)       VRR(1,0,1,0,0x57, d, a, b)
#define VMOVAPS_Y(d,s)        VRR(1,0,1,0,0x28, d, 0, s)
#define VFMADD231PS_Y(d,a,b)  VRR(2,0,1,1,0xb8, d, a, b)
#define VFMADD231PS_YM0(d,a,b)    VM0(2,0,1,1,0xb8, d, a, b)
#define VFMADD231PS_YM8(d,a,b,o)  VM8(2,0,1,1,0xb8, d, a, b, o)
#define VFMADD231PS_YS0(d,a,b)    VS0(2,0,1,1,0xb8, d, a, b)
#define VFMADD231PS_YS8(d,a,b,o)  VS8(2,0,1,1,0xb8, d, a, b, o)
#define VFMADD213PS_Y(d,a,b)  VRR(2,0,1,1,0xa8, d, a, b)
#define VROUNDPS_Y(d,s,i)     VRRI(3,0,1,1,0x08, d, 0, s, i)
#define VCVTPS2DQ_Y(d,s)      VRR(1,0,1,1,0x5b, d, 0, s)
#define VCVTTPS2DQ_Y(d,s)     VRR(1,0,1,2,0x5b, d, 0, s)
#define VCVTDQ2PS_Y(d,s)      VRR(1,0,1,0,0x5b, d, 0, s)

/* Loads & stores */
#define VMOVUPS_YLD0(d,b)        VM0(1,0,1,0,0x10, d, 0, b)
#define VMOVUPS_YLD8(d,b,o)      VM8(1,0,1,0,0x10, d, 0, b, o)
#define VMOVUPS_YLD32(d,b,o)     VM32(1,0,1,0,0x10, d, 0, b, o)
#define VMOVUPS_YLS0(d,b)        VS0(1,0,1,0,0x10, d, 0, b)
#define VMOVUPS_YLS8(d,b,o)      VS8(1,0,1,0,0x10, d, 0, b, o)
#define VMOVUPS_YLS32(d,b,o)     VS32(1,0,1,0,0x10, d, 0, b, o)
#define VMOVUPS_YLX0(d,x,b)      VX0(1,0,1,0,0x10, d, 0, x, b)
#define VMOVUPS_YLX8(d,x,b,o)    VX8(1,0,1,0,0x10, d, 0, x, b, o)
#define VMOVUPS_YST0(b,s)        VM0(1,0,1,0,0x11, s, 0, b)
#define VMOVUPS_YST8(b,o,s)      VM8(1,0,1,0,0x11, s, 0, b, o)
#define VMOVUPS_YST32(b,o,s)     VM32(1,0,1,0,0x11, s, 0, b, o)
#define VMOVUPS_YSS0(b,s)        VS0(1,0,1,0,0x11, s, 0, b)
#define VMOVUPS_YSS8(b,o,s)      VS8(1,0,1,0,0x11, s, 0, b, o)
#define VMOVUPS_YSS32(b,o,s)     VS32(1,0,1,0,0x11, s, 0, b, o)
#define VMOVUPS_YSX0(x,b,s)      VX0(1,0,1,0,0x11, s, 0, x, b)
#define VMOVUPS_YSX8(x,b,o,s)    VX8(1,0,1,0,0x11, s, 0, x, b, o)
#define VMOVNTPS_YST0(b,s)       VM0(1,0,1,0,0x2b, s, 0, b)
#define VMOVNTPS_YST8(b,o,s)     VM8(1,0,1,0,0x2b, s, 0, b, o)
#define VMOVDQU_YLD0(d,b)        VM0(1,0,1,2,0x6f, d, 0, b)
#define VMOVDQU_YLD8(d,b,o)      VM8(1,0,1,2,0x6f, d, 0, b, o)
#define VMOVDQU_YLS0(d,b)        VS0(1,0,1,2,0x6f, d, 0, b)
#define VMOVDQU_YST0(b,s)        VM0(1,0,1,2,0x7f, s, 0, b)
#define VMOVDQU_YST8(b,o,s)      VM8(1,0,1,2,0x7f, s, 0, b, o)
#define VMOVDQU_XLD0(d,b)        VM0(1,0,0,2,0x6f, d, 0, b)
#define VMOVDQU_XST0(b,s)        VM0(1,0,0,2,0x7f, s, 0, b)
#define VMOVQ_XLD0(d,b)          VM0(1,0,0,2,0x7e, d, 0, b)
#define VMOVQ_XLD8(d,b,o)        VM8(1,0,0,2,0x7e, d, 0, b, o)
#define VMOVQ_XLS0(d,b)          VS0(1,0,0,2,0x7e, d, 0, b)
#define VMOVQ_XLS8(d,b,o)        VS8(1,0,0,2,0x7e, d, 0, b, o)

/* Broadcasts & widens */
#define VBROADCASTSS_YX(d,s)     VRR(2,0,1,1,0x18, d, 0, s)
#define VBROADCASTSS_XX(d,s)     VRR(2,0,0,1,0x18, d, 0, s)
#define VBROADCASTSS_YM0(d,b)    VM0(2,0,1,1,0x18, d, 0, b)
#define VBROADCASTSS_YM8(d,b,o)  VM8(2,0,1,1,0x18, d, 0, b, o)
#define VBROADCASTSS_YS0(d,b)    VS0(2,0,1,1,0x18, d, 0, b)
#define VBROADCASTSS_YS8(d,b,o)  VS8(2,0,1,1,0x18, d, 0, b, o)
#define VBROADCASTSS_YS32(d,b,o) VS32(2,0,1,1,0x18, d, 0, b, o)
#define VPBROADCASTD_YX(d,s)     VRR(2,0,1,1,0x58, d, 0, s)
#define VPBROADCASTD_YM0(d,b)    VM0(2,0,1,1,0x58, d, 0, b)
#define VPBROADCASTD_YM8(d,b,o)  VM8(2,0,1,1,0x58, d, 0, b, o)
#define VPBROADCASTD_YS0(d,b)    VS0(2,0,1,1,0x58, d, 0, b)
#define VPBROADCASTD_YS8(d,b,o)  VS8(2,0,1,1,0x58, d, 0, b, o)
#define VPBROADCASTD_YS32(d,b,o) VS32(2,0,1,1,0x58, d, 0, b, o)
#define VPBROADCASTD_YM32(d,b,o) VM32(2,0,1,1,0x58, d, 0, b, o)
#define VPBROADCASTW_XM0(d,b)    VM0(2,0,0,1,0x79, d, 0, b)
#define VPBROADCASTW_YM0(d,b)    VM0(2,0,1,1,0x79, d, 0, b)
#define VBROADCASTI128_YM0(d,b)  VM0(2,0,1,1,0x5a, d, 0, b)
#define VPMOVZXWD_YM0(d,b)       VM0(2,0,1,1,0x33, d, 0, b)
#define VPMOVZXWD_YM8(d,b,o)     VM8(2,0,1,1,0x33, d, 0, b, o)
#define VPMOVZXWD_YS0(d,b)       VS0(2,0,1,1,0x33, d, 0, b)
#define VPMOVZXWD_YS8(d,b,o)     VS8(2,0,1,1,0x33, d, 0, b, o)
#define VPMOVZXWD_YS32(d,b,o)    VS32(2,0,1,1,0x33, d, 0, b, o)
#define VPMOVSXBD_YM0(d,b)       VM0(2,0,1,1,0x21, d, 0, b)
#define VPMOVZXBD_YM0(d,b)       VM0(2,0,1,1,0x31, d, 0, b)
#define VPMOVZXBD_YM8(d,b,o)     VM8(2,0,1,1,0x31, d, 0, b, o)
#define VPERMPS_Y(d,a,b)         VRR(2,0,1,1,0x16, d, a, b)
#define VPMOVSXWD_YX(d,s)        VRR(2,0,1,1,0x23, d, 0, s)

/* Integer SIMD & shuffles */
#define VPXOR_Y(d,a,b)           VRR(1,0,1,1,0xef, d, a, b)
#define VPXOR_YM0(d,a,b)         VM0(1,0,1,1,0xef, d, a, b)
#define VPAND_Y(d,a,b)           VRR(1,0,1,1,0xdb, d, a, b)
#define VPAND_X(d,a,b)           VRR(1,0,0,1,0xdb, d, a, b)
#define VPOR_Y(d,a,b)            VRR(1,0,1,1,0xeb, d, a, b)
#define VPADDW_Y(d,a,b)          VRR(1,0,1,1,0xfd, d, a, b)
#define VPADDW_X(d,a,b)          VRR(1,0,0,1,0xfd, d, a, b)
#define VPSUBW_X(d,a,b)          VRR(1,0,0,1,0xf9, d, a, b)
#define VPADDD_Y(d,a,b)          VRR(1,0,1,1,0xfe, d, a, b)
#define VPADDD_X(d,a,b)          VRR(1,0,0,1,0xfe, d, a, b)
#define VPSUBD_Y(d,a,b)          VRR(1,0,1,1,0xfa, d, a, b)
#define VPABSB_Y(d,s)            VRR(2,0,1,1,0x1c, d, 0, s)
#define VPACKSSDW_Y(d,a,b)       VRR(1,0,1,1,0x6b, d, a, b)
#define VPACKSSWB_Y(d,a,b)       VRR(1,0,1,1,0x63, d, a, b)
#define VPACKSSWB_X(d,a,b)       VRR(1,0,0,1,0x63, d, a, b)
#define VPERMQ_Y(d,s,i)          VRRI(3,1,1,1,0x00, d, 0, s, i)
#define VPSHUFD_X(d,s,i)         VRRI(1,0,0,1,0x70, d, 0, s, i)
#define VPSIGNB_Y(d,a,b)         VRR(2,0,1,1,0x08, d, a, b)
#define VPCMPEQB_Y(d,a,b)        VRR(1,0,1,1,0x74, d, a, b)
#define VPMADDUBSW_Y(d,a,b)      VRR(2,0,1,1,0x04, d, a, b)
#define VPMADDWD_Y(d,a,b)        VRR(1,0,1,1,0xf5, d, a, b)
#define VPSHUFB_Y(d,a,b)         VRR(2,0,1,1,0x00, d, a, b)
#define VPSRLVD_Y(d,a,b)         VRR(2,0,1,1,0x45, d, a, b)
#define VPUNPCKLBW_Y(d,a,b)      VRR(1,0,1,1,0x60, d, a, b)
#define VPUNPCKHBW_Y(d,a,b)      VRR(1,0,1,1,0x68, d, a, b)
#define VPUNPCKLBW_X(d,a,b)      VRR(1,0,0,1,0x60, d, a, b)
#define VPUNPCKHBW_X(d,a,b)      VRR(1,0,0,1,0x68, d, a, b)
#define VPSHUFB_X(d,a,b)         VRR(2,0,0,1,0x00, d, a, b)
#define VPMOVSXBD_YX(d,s)        VRR(2,0,1,1,0x21, d, 0, s)
#define VPMOVZXBD_YX(d,s)        VRR(2,0,1,1,0x31, d, 0, s)
#define VPSRLDQ_X(d,s,i)         VRRI(1,0,0,1,0x73, 3, d, s, i)
#define VPSLLD_Y(d,s,i)          VRRI(1,0,1,1,0x72, 6, d, s, i)
#define VPSRLD_Y(d,s,i)          VRRI(1,0,1,1,0x72, 2, d, s, i)
#define VPSRLW_Y(d,s,i)          VRRI(1,0,1,1,0x71, 2, d, s, i)
#define VPSRLW_X(d,s,i)          VRRI(1,0,0,1,0x71, 2, d, s, i)

/* Swizzles, blends & lane extracts/inserts */
#define VUNPCKLPS_Y(d,a,b)       VRR(1,0,1,0,0x14, d, a, b)
#define VUNPCKHPS_Y(d,a,b)       VRR(1,0,1,0,0x15, d, a, b)
#define VUNPCKLPD_Y(d,a,b)       VRR(1,0,1,1,0x14, d, a, b)
#define VUNPCKHPD_Y(d,a,b)       VRR(1,0,1,1,0x15, d, a, b)
#define VSHUFPS_Y(d,a,b,i)       VRRI(1,0,1,0,0xc6, d, a, b, i)
#define VSHUFPS_X(d,a,b,i)       VRRI(1,0,0,0,0xc6, d, a, b, i)
#define VBLENDPS_Y(d,a,b,i)      VRRI(3,0,1,1,0x0c, d, a, b, i)
#define VMOVHLPS_X(d,a,b)        VRR(1,0,0,0,0x12, d, a, b)
#define VEXTRACTF128(d,s,i)      VRRI(3,0,1,1,0x19, s, 0, d, i)
#define VINSERTF128(d,a,b,i)     VRRI(3,0,1,1,0x18, d, a, b, i)
#define VEXTRACTI128(d,s,i)      VRRI(3,0,1,1,0x39, s, 0, d, i)
#define VINSERTI128(d,a,b,i)     VRRI(3,0,1,1,0x38, d, a, b, i)
#define VEXTRACTPS_AX(s,i)       VRRI(3,0,0,1,0x17, s, 0, 0, i)

/* Misc */
#define VZEROUPPER               BYTE $0xc5; BYTE $0xf8; BYTE $0x77
#define SFENCE                   BYTE $0x0f; BYTE $0xae; BYTE $0xf8
#define STMXCSR_S0               BYTE $0x0f; BYTE $0xae; M_S0(3)
#define STMXCSR_S8(o)            BYTE $0x0f; BYTE $0xae; M_S8(3, o)
#define STMXCSR_S32(o)           BYTE $0x0f; BYTE $0xae; M_S32(3, o)
#define LDMXCSR_S0               BYTE $0x0f; BYTE $0xae; M_S0(2)
#define LDMXCSR_S8(o)            BYTE $0x0f; BYTE $0xae; M_S8(2, o)
#define LDMXCSR_S32(o)           BYTE $0x0f; BYTE $0xae; M_S32(2, o)
#define PREFETCHNTA_M32(b,o)     BYTE $0x0f; BYTE $0x18; M_32(0, b, o)
#define PREFETCHNTA_R32(b,o)     BYTE $0x41; BYTE $0x0f; BYTE $0x18; M_32(0, b, o)
#define PREFETCHT0_R32(b,o)      BYTE $0x41; BYTE $0x0f; BYTE $0x18; M_32(1, b, o)
