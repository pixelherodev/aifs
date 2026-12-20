/*
 * Parameterized AVX-512 (EVEX + VEX) encoders for Plan 9 6a and p9asm2gas.py (GAS).
 * Builds on avx.h register constants and ModRM/VEX primitives.
 * Operand order follows Intel/C destination-first convention: OP(dst, src1, src2).
 */
#include "avx.h"

#define EVEX_H(m,w,L,p,br,r,v,b,xbit,k,z) \
	BYTE $0x62; \
	BYTE $((((((r)>>3)&1)^1)<<7) | ((xbit)<<6) | (((((b)>>3)&1)^1)<<5) | (((((r)>>4)&1)^1)<<4) | (m)); \
	BYTE $(((w)<<7) | ((((v)&15)^15)<<3) | 4 | (p)); \
	BYTE $(((z)<<7) | ((L)<<5) | ((br)<<4) | (((((v)>>4)&1)^1)<<3) | (k))

#define ERR(m,w,L,p,op,r,v,rm)         EVEX_H(m,w,L,p,0, r, v, rm, ((((rm)>>4)&1)^1), 0, 0); BYTE $(op); M_RR(r, rm)
#define ERRI(m,w,L,p,op,r,v,rm,i)      EVEX_H(m,w,L,p,0, r, v, rm, ((((rm)>>4)&1)^1), 0, 0); BYTE $(op); M_RR(r, rm); BYTE $(i)
#define ERRK(m,w,L,p,op,r,v,rm,k,z)    EVEX_H(m,w,L,p,0, r, v, rm, ((((rm)>>4)&1)^1), k, z); BYTE $(op); M_RR(r, rm)
#define EM0(m,w,L,p,br,op,r,v,b)       EVEX_H(m,w,L,p,br, r, v, b, 1, 0, 0); BYTE $(op); M_0(r, b)
#define EM8(m,w,L,p,br,op,r,v,b,d)     EVEX_H(m,w,L,p,br, r, v, b, 1, 0, 0); BYTE $(op); M_8(r, b, d)
#define EM32(m,w,L,p,br,op,r,v,b,d)    EVEX_H(m,w,L,p,br, r, v, b, 1, 0, 0); BYTE $(op); M_32(r, b, d)
#define ES0(m,w,L,p,br,op,r,v,b)       EVEX_H(m,w,L,p,br, r, v, b, 1, 0, 0); BYTE $(op); M_S0(r)
#define ES8(m,w,L,p,br,op,r,v,b,d)     EVEX_H(m,w,L,p,br, r, v, b, 1, 0, 0); BYTE $(op); M_S8(r, d)
#define ES32(m,w,L,p,br,op,r,v,b,d)    EVEX_H(m,w,L,p,br, r, v, b, 1, 0, 0); BYTE $(op); M_S32(r, d)

/* Extra VEX/scalar helpers used in avx512.s */
#define VMULSS_X(d,a,b)          VRR(1,0,0,2,0x59, d, a, b)
#define VFMADD231SS_X(d,a,b)     VRR(2,0,0,1,0xb9, d, a, b)
#define VHADDPS_X(d,a,b)         VRR(1,0,0,3,0x7c, d, a, b)
#define VMOVSS_XLD0(d,b)         VM0(1,0,0,2,0x10, d, 0, b)
#define VMOVSS_XLD8(d,b,o)       VM8(1,0,0,2,0x10, d, 0, b, o)
#define VMOVSS_XST0(b,s)         VM0(1,0,0,2,0x11, s, 0, b)
#define VMOVSS_XST8(b,o,s)       VM8(1,0,0,2,0x11, s, 0, b, o)
#define VMOVDQU_YLD8(d,b,o)      VM8(1,0,1,2,0x6f, d, 0, b, o)
#define VMOVDQU_YLS8(d,b,o)      VS8(1,0,1,2,0x6f, d, 0, b, o)
#define VPUNPCKLBW_X(d,a,b)      VRR(1,0,0,1,0x60, d, a, b)
#define VPUNPCKHBW_X(d,a,b)      VRR(1,0,0,1,0x68, d, a, b)
#define KMOVD_KM8(k,b,o)         VM8(1,1,0,1,0x90, k, 0, b, o)
#define KMOVD_KS8(k,b,o)         VS8(1,1,0,1,0x90, k, 0, b, o)
#define PREFETCHT0_M32(b,o)      BYTE $0x0f; BYTE $0x18; M_32(1, b, o)

/* ZMM floating-point arithmetic */
#define VXORPS_Z(d,a,b)          ERR(1,0,2,0,0x57, d, a, b)
#define VADDPS_Z(d,a,b)          ERR(1,0,2,0,0x58, d, a, b)
#define VADDPS_EY(d,a,b)         ERR(1,0,1,0,0x58, d, a, b)
#define VSUBPS_Z(d,a,b)          ERR(1,0,2,0,0x5c, d, a, b)
#define VMULPS_Z(d,a,b)          ERR(1,0,2,0,0x59, d, a, b)
#define VMULPS_ZKZ(d,k,a,b)      ERRK(1,0,2,0,0x59, d, a, b, k, 1)
#define VMULPS_ZBM0(d,a,b)       EM0(1,0,2,0,1,0x59, d, a, b)
#define VFMADD231PS_Z(d,a,b)     ERR(2,0,2,1,0xb8, d, a, b)
#define VDPBF16PS_Z(d,a,b)       ERR(2,0,2,2,0x52, d, a, b)
#define VCVTNE2PS2BF16_Z(d,a,b)  ERR(2,0,2,3,0x72, d, a, b)
#define VCVTDQ2PS_Z(d,s)         ERR(1,0,2,0,0x5b, d, 0, s)

/* ZMM loads, stores & broadcasts (byte offsets automatically scaled for EVEX disp8) */
#define VMOVUPS_ZLD0(d,b)        EM0(1,0,2,0,0,0x10, d, 0, b)
#define VMOVUPS_ZLD8(d,b,o)      EM8(1,0,2,0,0,0x10, d, 0, b, (o)>>6)
#define VMOVUPS_ZLD32(d,b,o)     EM32(1,0,2,0,0,0x10, d, 0, b, o)
#define VMOVUPS_ZLS0(d,b)        ES0(1,0,2,0,0,0x10, d, 0, b)
#define VMOVUPS_ZLS8(d,b,o)      ES8(1,0,2,0,0,0x10, d, 0, b, (o)>>6)
#define VMOVUPS_ZLS32(d,b,o)     ES32(1,0,2,0,0,0x10, d, 0, b, o)
#define VMOVUPS_ZST0(b,s)        EM0(1,0,2,0,0,0x11, s, 0, b)
#define VMOVUPS_ZST8(b,o,s)      EM8(1,0,2,0,0,0x11, s, 0, b, (o)>>6)
#define VMOVUPS_ZSS0(b,s)        ES0(1,0,2,0,0,0x11, s, 0, b)
#define VMOVUPS_ZSS8(b,o,s)      ES8(1,0,2,0,0,0x11, s, 0, b, (o)>>6)
#define VMOVDQU64_ZLD0(d,b)      EM0(1,1,2,2,0,0x6f, d, 0, b)
#define VMOVDQU64_ZLS0(d,b)      ES0(1,1,2,2,0,0x6f, d, 0, b)
#define VBROADCASTSS_ZX(d,s)     ERR(2,0,2,1,0x18, d, 0, s)
#define VBROADCASTSS_ZM0(d,b)    EM0(2,0,2,1,0,0x18, d, 0, b)
#define VBROADCASTSS_ZM8(d,b,o)  EM8(2,0,2,1,0,0x18, d, 0, b, (o)>>2)
#define VBROADCASTSS_ZS0(d,b)    ES0(2,0,2,1,0,0x18, d, 0, b)
#define VBROADCASTSS_ZS8(d,b,o)  ES8(2,0,2,1,0,0x18, d, 0, b, (o)>>2)
#define VPMOVZXWD_ZM0(d,b)       EM0(2,0,2,1,0,0x33, d, 0, b)
#define VPMOVZXWD_ZS0(d,b)       ES0(2,0,2,1,0,0x33, d, 0, b)
#define VPMOVSXBD_ZM0(d,b)       EM0(2,0,2,1,0,0x21, d, 0, b)
#define VPMOVSXBD_ZX(d,s)        ERR(2,0,2,1,0x21, d, 0, s)
#define VPMOVZXBD_ZM0(d,b)       EM0(2,0,2,1,0,0x31, d, 0, b)
#define VPMOVZXBD_ZM8(d,b,o)     EM8(2,0,2,1,0,0x31, d, 0, b, (o)>>4)
#define VPMOVZXBW_ZY(d,s)        ERR(2,0,2,1,0x30, d, 0, s)

/* ZMM integer, VNNI, permutes & extracts */
#define VPXORD_Z(d,a,b)          ERR(1,0,2,1,0xef, d, a, b)
#define VPANDD_Z(d,a,b)          ERR(1,0,2,1,0xdb, d, a, b)
#define VPORD_Z(d,a,b)           ERR(1,0,2,1,0xeb, d, a, b)
#define VPADDW_ZK(d,k,a,b)       ERRK(1,0,2,1,0xfd, d, a, b, k, 0)
#define VPSUBD_ZBM8(d,a,b,o)     EM8(1,0,2,1,1,0xfa, d, a, b, (o)>>2)
#define VPSUBD_ZBS8(d,a,b,o)     ES8(1,0,2,1,1,0xfa, d, a, b, (o)>>2)
#define VPDPBUSD_ZBM0(d,a,b)     EM0(2,0,2,1,1,0x50, d, a, b)
#define VPDPBUSD_ZBM8(d,a,b,o)   EM8(2,0,2,1,1,0x50, d, a, b, (o)>>2)
#define VPDPBUSD_ZBS0(d,a,b)     ES0(2,0,2,1,1,0x50, d, a, b)
#define VPDPBUSD_ZBS8(d,a,b,o)   ES8(2,0,2,1,1,0x50, d, a, b, (o)>>2)
#define VPSLLD_Z(d,s,i)          ERRI(1,0,2,1,0x72, 6, d, s, i)
#define VPSRLD_Z(d,s,i)          ERRI(1,0,2,1,0x72, 2, d, s, i)
#define VPSRLW_Z(d,s,i)          ERRI(1,0,2,1,0x71, 2, d, s, i)
#define VPSRLVD_Z(d,a,b)         ERR(2,0,2,1,0x45, d, a, b)
#define VPERMB_Z(d,a,b)          ERR(2,0,2,1,0x8d, d, a, b)
#define VPERMW_Z(d,a,b)          ERR(2,1,2,1,0x8d, d, a, b)
#define VPERMPS_Z(d,a,b)         ERR(2,0,2,1,0x16, d, a, b)
#define VPMULTISHIFTQB_Z(d,a,b)  ERR(2,1,2,1,0x83, d, a, b)
#define VPTESTMD_KZ(k,a,b)       ERR(2,0,2,1,0x27, k, a, b)
#define VEXTRACTF32X8(d,s,i)     ERRI(3,0,2,1,0x1b, s, 0, d, i)
