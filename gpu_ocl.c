#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum {
	GPU_Q8_K64 = 5,
	GPU_Q4_K128 = 6,
	MAXGPUTENSORS = 8192,
	MAXGPUSESSIONS = 16,
	MTP_MAX_DRAFT_GPU = 8,
	V3XACTSZ = 272,
	MAXATTNSPLITS = 64,
};

typedef struct GpuSession GpuSession;
struct GpuSession {
	int used;
	int nfull, nkvheads, maxseq, dhead;
	int nlinear, nvheads, dk, dv, convdim, K;
	int mtp_nlayers, has_bak;
	size_t statesz, convsz;
	cl_mem kcache, vcache;
	cl_mem mtp_kcache, mtp_vcache;
	cl_mem gdn_state, gdn_conv;
	long long vrambytes;
};

typedef struct GpuTensor GpuTensor;
struct GpuTensor {
	int kind;
	int rows;
	int cols;
	int gsize;
	int ngroups;
	long long blkbytes;
	long long doff;
	cl_mem buf;
};

static int gpuenabled;
static cl_platform_id gpuplat;
static cl_device_id gpudev;
static cl_context gpuctx;
static cl_command_queue gpuq;
static cl_program gpuprog;

static cl_kernel k_q8_t1;
static cl_kernel k_q8_t1_nosk;
static cl_kernel k_q8_tn;
static cl_kernel k_q8_tn_nosk;
static cl_kernel k_q8_t8;
static cl_kernel k_q8_t8_nosk;
static cl_kernel k_q8_qkv_t1;
static cl_kernel k_q8_qkv_tn;
static cl_kernel k_q8_qkv_t8;
static cl_kernel k_q4_t1;
static cl_kernel k_q4_t1_nosk;
static cl_kernel k_q4_tn;
static cl_kernel kq4t4nosk;
static cl_kernel k_q4_t8_nosk;
static cl_kernel k_swiglu_quant;
static cl_kernel k_rmsnorm_quant;
static cl_kernel k_quant_v3;
static cl_kernel k_gemv_f32_ab;
static cl_kernel k_gdn_conv1d;
static cl_kernel k_gdn_rec_panel;
static cl_kernel k_gdn_gated_norm_quant;
static cl_kernel k_attn_norm_rope_kv;
static cl_kernel kattncoresplit;
static cl_kernel kattncorereduce;
static cl_kernel k_vec_add_moe_shared;
static cl_kernel k_logits_max;
static cl_kernel k_logits_p1;

static cl_mem buf_q4lut;
static cl_mem buf_q4pair;
static cl_mem buf_log5e8;
static cl_mem buf_dummy;
static cl_mem dev_rmax;
static cl_mem dev_ridx;
static cl_mem dev_rsum;
static cl_mem pinned_obuf;
static float *pinned_optr;
static size_t pinned_ocap;

static cl_mem scratch_x;
static size_t scratch_x_cap;
static cl_mem scratch_o1, scratch_o2, scratch_o3;
static size_t scratch_o1_cap, scratch_o2_cap, scratch_o3_cap;
static cl_mem scratch_hb1, scratch_hb3, scratch_hbq8, scratch_sh_out;
static size_t scratch_hb1_cap, scratch_hb3_cap, scratch_hbq8_cap, scratch_sh_out_cap;
static cl_mem dev_x, dev_xb, dev_moe, dev_sh_gate, dev_q, dev_ga, dev_gb, dev_gy, dev_yq8;
static size_t dev_x_cap, dev_xb_cap, dev_moe_cap, dev_sh_gate_cap, dev_q_cap, dev_ga_cap, dev_gb_cap, dev_gy_cap, dev_yq8_cap;
static cl_mem devattnml, devattnacc;
static size_t devattnmlcap, devattnacccap;
static cl_mem gdnstatebak, gdnconvbak;
static size_t gdnstatebakcap, gdnconvbakcap;

static unsigned char *host_xbuf;
static size_t host_xbuf_cap;
static float *host_obuf;
static size_t host_obuf_cap;

static GpuTensor gputensors[MAXGPUTENSORS];
static int ngputensors;
static long long gpuvrambytes;
static GpuSession gpusessions[MAXGPUSESSIONS];

static const char *ocl_source =
"typedef struct {\n"
"    float d[2];\n"
"    int xsum[2];\n"
"    char qs[128];\n"
"    uchar ax[128];\n"
"} V3XAct;\n"
"\n"
"inline float bf16_to_f32(ushort u) {\n"
"    return as_float((uint)u << 16);\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemv_q8_k64_t1(\n"
"    __global float *out,\n"
"    __global const uchar *w,\n"
"    __global const V3XAct *x,\n"
"    int nblk,\n"
"    int rg0,\n"
"    int add_res)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int sg  = get_local_id(1);\n"
"    int rg_loc = get_group_id(0);\n"
"    int rg = rg0 + rg_loc;\n"
"    float acc = 0.0f;\n"
"    ulong rowbase = (ulong)rg * (ulong)nblk;\n"
"\n"
"    for (int b = sg; b < nblk; b += 4) {\n"
"        __global const uchar *bp = w + (rowbase + (ulong)b) * 1056UL;\n"
"        float wd = bf16_to_f32(((__global const ushort*)bp)[lid]);\n"
"        int sb = b >> 1;\n"
"        int h = b & 1;\n"
"        float xd = x[sb].d[h];\n"
"        int isum = -(x[sb].xsum[h] << 7);\n"
"        __global const char4 *xq = (__global const char4*)(x[sb].qs + (h << 6));\n"
"        __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"        #pragma unroll\n"
"        for (int s = 0; s < 16; s++) {\n"
"            isum = dot_acc_sat(qp[s * 16 + lid], xq[s], isum);\n"
"        }\n"
"        acc += (float)isum * wd * xd;\n"
"    }\n"
"\n"
"    __local float smem[4][16];\n"
"    smem[sg][lid] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (sg == 0) {\n"
"        float res = smem[0][lid] + smem[1][lid] + smem[2][lid] + smem[3][lid];\n"
"        int idx = rg_loc * 16 + lid;\n"
"        out[idx] = add_res ? (out[idx] + res) : res;\n"
"    }\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemv_q8_k64_t1_nosk(\n"
"    __global float *out,\n"
"    __global const uchar *w,\n"
"    __global const V3XAct *x,\n"
"    int nblk,\n"
"    int rg0,\n"
"    int nrg,\n"
"    int add_res)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int rg_loc = get_group_id(0) * 4 + get_local_id(1);\n"
"    if (rg_loc >= nrg) return;\n"
"    int rg = rg0 + rg_loc;\n"
"    float acc = 0.0f;\n"
"    ulong rowbase = (ulong)rg * (ulong)nblk;\n"
"\n"
"    for (int b = 0; b < nblk; b++) {\n"
"        __global const uchar *bp = w + (rowbase + (ulong)b) * 1056UL;\n"
"        float wd = bf16_to_f32(((__global const ushort*)bp)[lid]);\n"
"        int sb = b >> 1;\n"
"        int h = b & 1;\n"
"        float xd = x[sb].d[h];\n"
"        int isum = -(x[sb].xsum[h] << 7);\n"
"        __global const char4 *xq = (__global const char4*)(x[sb].qs + (h << 6));\n"
"        __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"        #pragma unroll\n"
"        for (int s = 0; s < 16; s++) {\n"
"            isum = dot_acc_sat(qp[s * 16 + lid], xq[s], isum);\n"
"        }\n"
"        acc += (float)isum * wd * xd;\n"
"    }\n"
"    int idx = rg_loc * 16 + lid;\n"
"    out[idx] = add_res ? (out[idx] + acc) : acc;\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemm_q8_k64_tn(\n"
"    __global float *out,\n"
"    int out_stride,\n"
"    __global const uchar *w,\n"
"    __global const V3XAct *x,\n"
"    int nblk,\n"
"    int nsb,\n"
"    int rg0,\n"
"    int ntok,\n"
"    int add_res)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int sg  = get_local_id(1);\n"
"    int rg_loc = get_group_id(0);\n"
"    int rg = rg0 + rg_loc;\n"
"    int t0 = get_group_id(2) * 4;\n"
"    int nt = min(4, ntok - t0);\n"
"    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
"    ulong rowbase = (ulong)rg * (ulong)nblk;\n"
"    __global const V3XAct *x0 = x + (ulong)t0 * (ulong)nsb;\n"
"    __global const V3XAct *x1 = (nt > 1) ? (x0 + nsb) : x0;\n"
"    __global const V3XAct *x2 = (nt > 2) ? (x0 + 2 * nsb) : x0;\n"
"    __global const V3XAct *x3 = (nt > 3) ? (x0 + 3 * nsb) : x0;\n"
"\n"
"    for (int b = sg; b < nblk; b += 4) {\n"
"        __global const uchar *bp = w + (rowbase + (ulong)b) * 1056UL;\n"
"        float wd = bf16_to_f32(((__global const ushort*)bp)[lid]);\n"
"        int sb = b >> 1;\n"
"        int h = b & 1;\n"
"        __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"        __global const char4 *xq0 = (__global const char4*)(x0[sb].qs + (h << 6));\n"
"        __global const char4 *xq1 = (__global const char4*)(x1[sb].qs + (h << 6));\n"
"        __global const char4 *xq2 = (__global const char4*)(x2[sb].qs + (h << 6));\n"
"        __global const char4 *xq3 = (__global const char4*)(x3[sb].qs + (h << 6));\n"
"        int s0 = -(x0[sb].xsum[h] << 7);\n"
"        int s1 = -(x1[sb].xsum[h] << 7);\n"
"        int s2 = -(x2[sb].xsum[h] << 7);\n"
"        int s3 = -(x3[sb].xsum[h] << 7);\n"
"        #pragma unroll\n"
"        for (int s = 0; s < 16; s++) {\n"
"            uchar4 w4 = qp[s * 16 + lid];\n"
"            s0 = dot_acc_sat(w4, xq0[s], s0);\n"
"            if (nt > 1) s1 = dot_acc_sat(w4, xq1[s], s1);\n"
"            if (nt > 2) s2 = dot_acc_sat(w4, xq2[s], s2);\n"
"            if (nt > 3) s3 = dot_acc_sat(w4, xq3[s], s3);\n"
"        }\n"
"        acc0 += (float)s0 * wd * x0[sb].d[h];\n"
"        if (nt > 1) acc1 += (float)s1 * wd * x1[sb].d[h];\n"
"        if (nt > 2) acc2 += (float)s2 * wd * x2[sb].d[h];\n"
"        if (nt > 3) acc3 += (float)s3 * wd * x3[sb].d[h];\n"
"    }\n"
"\n"
"    __local float smem[4][4][16];\n"
"    smem[0][sg][lid] = acc0;\n"
"    smem[1][sg][lid] = acc1;\n"
"    smem[2][sg][lid] = acc2;\n"
"    smem[3][sg][lid] = acc3;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (sg == 0) {\n"
"        int row = rg_loc * 16 + lid;\n"
"        float r0 = smem[0][0][lid] + smem[0][1][lid] + smem[0][2][lid] + smem[0][3][lid];\n"
"        ulong i0 = (ulong)t0 * (ulong)out_stride + (ulong)row;\n"
"        out[i0] = add_res ? (out[i0] + r0) : r0;\n"
"        if (nt > 1) {\n"
"            float r1 = smem[1][0][lid] + smem[1][1][lid] + smem[1][2][lid] + smem[1][3][lid];\n"
"            ulong i1 = (ulong)(t0 + 1) * (ulong)out_stride + (ulong)row;\n"
"            out[i1] = add_res ? (out[i1] + r1) : r1;\n"
"        }\n"
"        if (nt > 2) {\n"
"            float r2 = smem[2][0][lid] + smem[2][1][lid] + smem[2][2][lid] + smem[2][3][lid];\n"
"            ulong i2 = (ulong)(t0 + 2) * (ulong)out_stride + (ulong)row;\n"
"            out[i2] = add_res ? (out[i2] + r2) : r2;\n"
"        }\n"
"        if (nt > 3) {\n"
"            float r3 = smem[3][0][lid] + smem[3][1][lid] + smem[3][2][lid] + smem[3][3][lid];\n"
"            ulong i3 = (ulong)(t0 + 3) * (ulong)out_stride + (ulong)row;\n"
"            out[i3] = add_res ? (out[i3] + r3) : r3;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemm_q8_k64_tn_nosk(\n"
"    __global float *out,\n"
"    int out_stride,\n"
"    __global const uchar *w,\n"
"    __global const V3XAct *x,\n"
"    int nblk,\n"
"    int nsb,\n"
"    int rg0,\n"
"    int nrg,\n"
"    int ntok,\n"
"    int add_res)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int rg_loc = get_group_id(0) * 4 + get_local_id(1);\n"
"    if (rg_loc >= nrg) return;\n"
"    int rg = rg0 + rg_loc;\n"
"    int t0 = get_group_id(2) * 4;\n"
"    int nt = min(4, ntok - t0);\n"
"    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
"    ulong rowbase = (ulong)rg * (ulong)nblk;\n"
"    __global const V3XAct *x0 = x + (ulong)t0 * (ulong)nsb;\n"
"    __global const V3XAct *x1 = (nt > 1) ? (x0 + nsb) : x0;\n"
"    __global const V3XAct *x2 = (nt > 2) ? (x0 + 2 * nsb) : x0;\n"
"    __global const V3XAct *x3 = (nt > 3) ? (x0 + 3 * nsb) : x0;\n"
"\n"
"    for (int b = 0; b < nblk; b++) {\n"
"        __global const uchar *bp = w + (rowbase + (ulong)b) * 1056UL;\n"
"        float wd = bf16_to_f32(((__global const ushort*)bp)[lid]);\n"
"        int sb = b >> 1;\n"
"        int h = b & 1;\n"
"        __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"        __global const char4 *xq0 = (__global const char4*)(x0[sb].qs + (h << 6));\n"
"        __global const char4 *xq1 = (__global const char4*)(x1[sb].qs + (h << 6));\n"
"        __global const char4 *xq2 = (__global const char4*)(x2[sb].qs + (h << 6));\n"
"        __global const char4 *xq3 = (__global const char4*)(x3[sb].qs + (h << 6));\n"
"        int s0 = -(x0[sb].xsum[h] << 7), s1 = -(x1[sb].xsum[h] << 7);\n"
"        int s2 = -(x2[sb].xsum[h] << 7), s3 = -(x3[sb].xsum[h] << 7);\n"
"        #pragma unroll\n"
"        for (int s = 0; s < 16; s++) {\n"
"            uchar4 w4 = qp[s * 16 + lid];\n"
"            s0 = dot_acc_sat(w4, xq0[s], s0);\n"
"            s1 = dot_acc_sat(w4, xq1[s], s1);\n"
"            s2 = dot_acc_sat(w4, xq2[s], s2);\n"
"            s3 = dot_acc_sat(w4, xq3[s], s3);\n"
"        }\n"
"        acc0 += (float)s0 * wd * x0[sb].d[h];\n"
"        acc1 += (float)s1 * wd * x1[sb].d[h];\n"
"        acc2 += (float)s2 * wd * x2[sb].d[h];\n"
"        acc3 += (float)s3 * wd * x3[sb].d[h];\n"
"    }\n"
"    int row = rg_loc * 16 + lid;\n"
"    ulong i0 = (ulong)t0 * (ulong)out_stride + (ulong)row;\n"
"    out[i0] = add_res ? (out[i0] + acc0) : acc0;\n"
"    if (nt > 1) { ulong i1 = (ulong)(t0 + 1) * (ulong)out_stride + (ulong)row; out[i1] = add_res ? (out[i1] + acc1) : acc1; }\n"
"    if (nt > 2) { ulong i2 = (ulong)(t0 + 2) * (ulong)out_stride + (ulong)row; out[i2] = add_res ? (out[i2] + acc2) : acc2; }\n"
"    if (nt > 3) { ulong i3 = (ulong)(t0 + 3) * (ulong)out_stride + (ulong)row; out[i3] = add_res ? (out[i3] + acc3) : acc3; }\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemm_q8_k64_t8(\n"
"    __global float *out,\n"
"    int out_stride,\n"
"    __global const uchar *w,\n"
"    __global const V3XAct *x,\n"
"    int nblk,\n"
"    int nsb,\n"
"    int rg0,\n"
"    int ntok,\n"
"    int add_res)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int sg  = get_local_id(1);\n"
"    int rg_loc = get_group_id(0);\n"
"    int rg = rg0 + rg_loc;\n"
"    int t0 = get_group_id(2) * 8;\n"
"    int nt = min(8, ntok - t0);\n"
"    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
"    ulong rowbase = (ulong)rg * (ulong)nblk;\n"
"    __global const V3XAct *xp[8];\n"
"    #pragma unroll\n"
"    for (int k = 0; k < 8; k++)\n"
"        xp[k] = x + (ulong)(t0 + min(k, nt - 1)) * (ulong)nsb;\n"
"\n"
"    for (int b = sg; b < nblk; b += 4) {\n"
"        __global const uchar *bp = w + (rowbase + (ulong)b) * 1056UL;\n"
"        float wd = bf16_to_f32(((__global const ushort*)bp)[lid]);\n"
"        int sb = b >> 1;\n"
"        int h = b & 1;\n"
"        __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"        int isum[8];\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 8; k++) isum[k] = -(xp[k][sb].xsum[h] << 7);\n"
"        #pragma unroll\n"
"        for (int s = 0; s < 16; s++) {\n"
"            uchar4 w4 = qp[s * 16 + lid];\n"
"            #pragma unroll\n"
"            for (int k = 0; k < 8; k++)\n"
"                isum[k] = dot_acc_sat(w4, ((__global const char4*)(xp[k][sb].qs + (h << 6)))[s], isum[k]);\n"
"        }\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 8; k++)\n"
"            acc[k] += (float)isum[k] * wd * xp[k][sb].d[h];\n"
"    }\n"
"    __local float smem[8][4][16];\n"
"    #pragma unroll\n"
"    for (int k = 0; k < 8; k++) smem[k][sg][lid] = acc[k];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (sg == 0) {\n"
"        int row = rg_loc * 16 + lid;\n"
"        for (int k = 0; k < nt; k++) {\n"
"            float r = smem[k][0][lid] + smem[k][1][lid] + smem[k][2][lid] + smem[k][3][lid];\n"
"            ulong idx = (ulong)(t0 + k) * (ulong)out_stride + (ulong)row;\n"
"            out[idx] = add_res ? (out[idx] + r) : r;\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemm_q8_k64_t8_nosk(\n"
"    __global float *out,\n"
"    int out_stride,\n"
"    __global const uchar *w,\n"
"    __global const V3XAct *x,\n"
"    int nblk,\n"
"    int nsb,\n"
"    int rg0,\n"
"    int nrg,\n"
"    int ntok,\n"
"    int add_res)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int rg_loc = get_group_id(0) * 4 + get_local_id(1);\n"
"    if (rg_loc >= nrg) return;\n"
"    int rg = rg0 + rg_loc;\n"
"    int t0 = get_group_id(2) * 8;\n"
"    int nt = min(8, ntok - t0);\n"
"    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
"    ulong rowbase = (ulong)rg * (ulong)nblk;\n"
"    __global const V3XAct *xp[8];\n"
"    #pragma unroll\n"
"    for (int k = 0; k < 8; k++)\n"
"        xp[k] = x + (ulong)(t0 + min(k, nt - 1)) * (ulong)nsb;\n"
"\n"
"    for (int b = 0; b < nblk; b++) {\n"
"        __global const uchar *bp = w + (rowbase + (ulong)b) * 1056UL;\n"
"        float wd = bf16_to_f32(((__global const ushort*)bp)[lid]);\n"
"        int sb = b >> 1;\n"
"        int h = b & 1;\n"
"        __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"        int isum[8];\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 8; k++) isum[k] = -(xp[k][sb].xsum[h] << 7);\n"
"        #pragma unroll\n"
"        for (int s = 0; s < 16; s++) {\n"
"            uchar4 w4 = qp[s * 16 + lid];\n"
"            #pragma unroll\n"
"            for (int k = 0; k < 8; k++)\n"
"                isum[k] = dot_acc_sat(w4, ((__global const char4*)(xp[k][sb].qs + (h << 6)))[s], isum[k]);\n"
"        }\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 8; k++)\n"
"            acc[k] += (float)isum[k] * wd * xp[k][sb].d[h];\n"
"    }\n"
"    int row = rg_loc * 16 + lid;\n"
"    for (int k = 0; k < nt; k++) {\n"
"        ulong idx = (ulong)(t0 + k) * (ulong)out_stride + (ulong)row;\n"
"        out[idx] = add_res ? (out[idx] + acc[k]) : acc[k];\n"
"    }\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemv_q8_k64_qkv_t1(\n"
"    __global float *o1, __global const uchar *w1, int nrg1,\n"
"    __global float *o2, __global const uchar *w2, int nrg2,\n"
"    __global float *o3, __global const uchar *w3, int nrg3,\n"
"    __global const V3XAct *x,\n"
"    int nblk)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int rg  = get_group_id(0) * 4 + get_local_id(1);\n"
"    int ntot = nrg1 + nrg2 + nrg3;\n"
"    if (rg >= ntot) return;\n"
"    __global const uchar *w;\n"
"    __global float *out;\n"
"    int lrg;\n"
"    if (rg < nrg1) { w = w1; out = o1; lrg = rg; }\n"
"    else if (rg < nrg1 + nrg2) { w = w2; out = o2; lrg = rg - nrg1; }\n"
"    else { w = w3; out = o3; lrg = rg - nrg1 - nrg2; }\n"
"    float acc = 0.0f;\n"
"    ulong rowbase = (ulong)lrg * (ulong)nblk;\n"
"    for (int b = 0; b < nblk; b++) {\n"
"        __global const uchar *bp = w + (rowbase + (ulong)b) * 1056UL;\n"
"        float wd = bf16_to_f32(((__global const ushort*)bp)[lid]);\n"
"        int sb = b >> 1, h = b & 1;\n"
"        int isum = -(x[sb].xsum[h] << 7);\n"
"        __global const char4 *xq = (__global const char4*)(x[sb].qs + (h << 6));\n"
"        __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"        #pragma unroll\n"
"        for (int s = 0; s < 16; s++)\n"
"            isum = dot_acc_sat(qp[s * 16 + lid], xq[s], isum);\n"
"        acc += (float)isum * wd * x[sb].d[h];\n"
"    }\n"
"    out[lrg * 16 + lid] = acc;\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemm_q8_k64_qkv_tn(\n"
"    __global float *o1, int s1, __global const uchar *w1, int nrg1,\n"
"    __global float *o2, int s2, __global const uchar *w2, int nrg2,\n"
"    __global float *o3, int s3, __global const uchar *w3, int nrg3,\n"
"    __global const V3XAct *x,\n"
"    int nblk, int nsb, int ntok)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int rg  = get_group_id(0) * 4 + get_local_id(1);\n"
"    int ntot = nrg1 + nrg2 + nrg3;\n"
"    if (rg >= ntot) return;\n"
"    __global const uchar *w;\n"
"    __global float *out;\n"
"    int lrg, out_stride;\n"
"    if (rg < nrg1) { w = w1; out = o1; out_stride = s1; lrg = rg; }\n"
"    else if (rg < nrg1 + nrg2) { w = w2; out = o2; out_stride = s2; lrg = rg - nrg1; }\n"
"    else { w = w3; out = o3; out_stride = s3; lrg = rg - nrg1 - nrg2; }\n"
"    int t0 = get_group_id(2) * 4;\n"
"    int nt = min(4, ntok - t0);\n"
"    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
"    ulong rowbase = (ulong)lrg * (ulong)nblk;\n"
"    __global const V3XAct *x0 = x + (ulong)t0 * (ulong)nsb;\n"
"    __global const V3XAct *x1 = (nt > 1) ? (x0 + nsb) : x0;\n"
"    __global const V3XAct *x2 = (nt > 2) ? (x0 + 2 * nsb) : x0;\n"
"    __global const V3XAct *x3 = (nt > 3) ? (x0 + 3 * nsb) : x0;\n"
"    for (int b = 0; b < nblk; b++) {\n"
"        __global const uchar *bp = w + (rowbase + (ulong)b) * 1056UL;\n"
"        float wd = bf16_to_f32(((__global const ushort*)bp)[lid]);\n"
"        int sb = b >> 1, h = b & 1;\n"
"        __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"        __global const char4 *xq0 = (__global const char4*)(x0[sb].qs + (h << 6));\n"
"        __global const char4 *xq1 = (__global const char4*)(x1[sb].qs + (h << 6));\n"
"        __global const char4 *xq2 = (__global const char4*)(x2[sb].qs + (h << 6));\n"
"        __global const char4 *xq3 = (__global const char4*)(x3[sb].qs + (h << 6));\n"
"        int a0 = -(x0[sb].xsum[h] << 7), a1 = -(x1[sb].xsum[h] << 7);\n"
"        int a2 = -(x2[sb].xsum[h] << 7), a3 = -(x3[sb].xsum[h] << 7);\n"
"        #pragma unroll\n"
"        for (int s = 0; s < 16; s++) {\n"
"            uchar4 w4 = qp[s * 16 + lid];\n"
"            a0 = dot_acc_sat(w4, xq0[s], a0);\n"
"            a1 = dot_acc_sat(w4, xq1[s], a1);\n"
"            a2 = dot_acc_sat(w4, xq2[s], a2);\n"
"            a3 = dot_acc_sat(w4, xq3[s], a3);\n"
"        }\n"
"        acc0 += (float)a0 * wd * x0[sb].d[h];\n"
"        acc1 += (float)a1 * wd * x1[sb].d[h];\n"
"        acc2 += (float)a2 * wd * x2[sb].d[h];\n"
"        acc3 += (float)a3 * wd * x3[sb].d[h];\n"
"    }\n"
"    int row = lrg * 16 + lid;\n"
"    out[(ulong)t0 * (ulong)out_stride + (ulong)row] = acc0;\n"
"    if (nt > 1) out[(ulong)(t0 + 1) * (ulong)out_stride + (ulong)row] = acc1;\n"
"    if (nt > 2) out[(ulong)(t0 + 2) * (ulong)out_stride + (ulong)row] = acc2;\n"
"    if (nt > 3) out[(ulong)(t0 + 3) * (ulong)out_stride + (ulong)row] = acc3;\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemm_q8_k64_qkv_t8(\n"
"    __global float *o1, int s1, __global const uchar *w1, int nrg1,\n"
"    __global float *o2, int s2, __global const uchar *w2, int nrg2,\n"
"    __global float *o3, int s3, __global const uchar *w3, int nrg3,\n"
"    __global const V3XAct *x,\n"
"    int nblk, int nsb, int ntok)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int rg  = get_group_id(0) * 4 + get_local_id(1);\n"
"    int ntot = nrg1 + nrg2 + nrg3;\n"
"    if (rg >= ntot) return;\n"
"    __global const uchar *w;\n"
"    __global float *out;\n"
"    int lrg, out_stride;\n"
"    if (rg < nrg1) { w = w1; out = o1; out_stride = s1; lrg = rg; }\n"
"    else if (rg < nrg1 + nrg2) { w = w2; out = o2; out_stride = s2; lrg = rg - nrg1; }\n"
"    else { w = w3; out = o3; out_stride = s3; lrg = rg - nrg1 - nrg2; }\n"
"    int t0 = get_group_id(2) * 8;\n"
"    int nt = min(8, ntok - t0);\n"
"    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
"    ulong rowbase = (ulong)lrg * (ulong)nblk;\n"
"    __global const V3XAct *xp[8];\n"
"    #pragma unroll\n"
"    for (int k = 0; k < 8; k++)\n"
"        xp[k] = x + (ulong)(t0 + min(k, nt - 1)) * (ulong)nsb;\n"
"    for (int b = 0; b < nblk; b++) {\n"
"        __global const uchar *bp = w + (rowbase + (ulong)b) * 1056UL;\n"
"        float wd = bf16_to_f32(((__global const ushort*)bp)[lid]);\n"
"        int sb = b >> 1, h = b & 1;\n"
"        __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"        int isum[8];\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 8; k++) isum[k] = -(xp[k][sb].xsum[h] << 7);\n"
"        #pragma unroll\n"
"        for (int s = 0; s < 16; s++) {\n"
"            uchar4 w4 = qp[s * 16 + lid];\n"
"            #pragma unroll\n"
"            for (int k = 0; k < 8; k++)\n"
"                isum[k] = dot_acc_sat(w4, ((__global const char4*)(xp[k][sb].qs + (h << 6)))[s], isum[k]);\n"
"        }\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 8; k++)\n"
"            acc[k] += (float)isum[k] * wd * xp[k][sb].d[h];\n"
"    }\n"
"    int row = lrg * 16 + lid;\n"
"    for (int k = 0; k < nt; k++)\n"
"        out[(ulong)(t0 + k) * (ulong)out_stride + (ulong)row] = acc[k];\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemv_q4_k128_t1(\n"
"    __global float *out,\n"
"    __global const uchar *w,\n"
"    ulong doff,\n"
"    __global const V3XAct *x,\n"
"    __constant const char *q4lut,\n"
"    __constant const float *log5e8,\n"
"    int n128g,\n"
"    int ngroups,\n"
"    int rg0)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int sg  = get_local_id(1);\n"
"    int rg_loc = get_group_id(0);\n"
"    int rg = rg0 + rg_loc;\n"
"    int nblk = ngroups * n128g;\n"
"    __global const ushort *dtab = (__global const ushort*)(w + doff) + ((ulong)rg * (ulong)ngroups) * 16UL;\n"
"    ulong rowbase = (ulong)rg * (ulong)nblk;\n"
"    float acc = 0.0f;\n"
"\n"
"    for (int bi = sg; bi < nblk; bi += 4) {\n"
"        int g = bi / n128g;\n"
"        float dgrp = bf16_to_f32(dtab[g * 16 + lid]);\n"
"        __global const uchar *bp = w + (rowbase + (ulong)bi) * 1056UL;\n"
"        float ds = log5e8[bp[lid]];\n"
"        uchar subb = bp[16 + lid];\n"
"        __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"        __global const char4 *xq = (__global const char4*)(x[bi].qs);\n"
"        float xd = x[bi].d[0];\n"
"        int isum = 0;\n"
"        #pragma unroll\n"
"        for (int tile = 0; tile < 4; tile++) {\n"
"            int sb = ((subb >> (tile * 2)) & 3) * 16;\n"
"            #pragma unroll\n"
"            for (int p = 0; p < 4; p++) {\n"
"                uchar4 by = qp[(tile * 4 + p) * 16 + lid];\n"
"                char4 lo = (char4)(q4lut[sb + (by.s0 & 15)], q4lut[sb + (by.s1 & 15)], q4lut[sb + (by.s2 & 15)], q4lut[sb + (by.s3 & 15)]);\n"
"                char4 hi = (char4)(q4lut[sb + (by.s0 >> 4)], q4lut[sb + (by.s1 >> 4)], q4lut[sb + (by.s2 >> 4)], q4lut[sb + (by.s3 >> 4)]);\n"
"                int ko = tile * 8 + p * 2;\n"
"                isum = dot_acc_sat(lo, xq[ko], isum);\n"
"                isum = dot_acc_sat(hi, xq[ko + 1], isum);\n"
"            }\n"
"        }\n"
"        acc += (float)isum * dgrp * ds * xd;\n"
"    }\n"
"\n"
"    __local float smem[4][16];\n"
"    smem[sg][lid] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (sg == 0) {\n"
"        out[rg_loc * 16 + lid] = smem[0][lid] + smem[1][lid] + smem[2][lid] + smem[3][lid];\n"
"    }\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemv_q4_k128_t1_nosk(\n"
"    __global float *out,\n"
"    __global const uchar *w,\n"
"    ulong doff,\n"
"    __global const V3XAct *x,\n"
"    __constant const ushort *q4pair,\n"
"    __constant const float *log5e8,\n"
"    int n128g,\n"
"    int ngroups,\n"
"    int rg0,\n"
"    int nrg)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int sg  = get_local_id(1);\n"
"    int tid = sg * 16 + lid;\n"
"    __local ushort lq4p[1024];\n"
"    #pragma unroll\n"
"    for (int i = tid; i < 1024; i += 64)\n"
"        lq4p[i] = q4pair[i];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    int rg_loc = get_group_id(0) * 4 + sg;\n"
"    if (rg_loc >= nrg) return;\n"
"    int rg = rg0 + rg_loc;\n"
"    int nblk = ngroups * n128g;\n"
"    __global const ushort *dtab = (__global const ushort*)(w + doff) + ((ulong)rg * (ulong)ngroups) * 16UL;\n"
"    ulong rowbase = (ulong)rg * (ulong)nblk;\n"
"    float acc = 0.0f;\n"
"\n"
"    for (int g = 0; g < ngroups; g++) {\n"
"        float dgrp = bf16_to_f32(dtab[g * 16 + lid]);\n"
"        for (int j = 0; j < n128g; j++) {\n"
"            int bi = g * n128g + j;\n"
"            __global const uchar *bp = w + (rowbase + (ulong)bi) * 1056UL;\n"
"            float ds = log5e8[bp[lid]];\n"
"            uchar subb = bp[16 + lid];\n"
"            __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"            __global const char4 *xq = (__global const char4*)(x[bi].qs);\n"
"            float xd = x[bi].d[0];\n"
"            int isum = 0;\n"
"            #pragma unroll\n"
"            for (int tile = 0; tile < 4; tile++) {\n"
"                int sb = ((subb >> (tile * 2)) & 3) * 256;\n"
"                #pragma unroll\n"
"                for (int p = 0; p < 4; p++) {\n"
"                    uchar4 by = qp[(tile * 4 + p) * 16 + lid];\n"
"                    ushort p0 = lq4p[sb + by.s0];\n"
"                    ushort p1 = lq4p[sb + by.s1];\n"
"                    ushort p2 = lq4p[sb + by.s2];\n"
"                    ushort p3 = lq4p[sb + by.s3];\n"
"                    char4 lo = (char4)(as_char((uchar)p0), as_char((uchar)p1), as_char((uchar)p2), as_char((uchar)p3));\n"
"                    char4 hi = (char4)(as_char((uchar)(p0 >> 8)), as_char((uchar)(p1 >> 8)), as_char((uchar)(p2 >> 8)), as_char((uchar)(p3 >> 8)));\n"
"                    int ko = tile * 8 + p * 2;\n"
"                    isum = dot_acc_sat(lo, xq[ko], isum);\n"
"                    isum = dot_acc_sat(hi, xq[ko + 1], isum);\n"
"                }\n"
"            }\n"
"            acc += (float)isum * dgrp * ds * xd;\n"
"        }\n"
"    }\n"
"    out[rg_loc * 16 + lid] = acc;\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemm_q4_k128_tn(\n"
"    __global float *out,\n"
"    int out_stride,\n"
"    __global const uchar *w,\n"
"    ulong doff,\n"
"    __global const V3XAct *x,\n"
"    __constant const char *q4lut,\n"
"    __constant const float *log5e8,\n"
"    int n128g,\n"
"    int ngroups,\n"
"    int rg0,\n"
"    int ntok)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int sg  = get_local_id(1);\n"
"    int rg_loc = get_group_id(0);\n"
"    int rg = rg0 + rg_loc;\n"
"    int nblk = ngroups * n128g;\n"
"    int t0 = get_group_id(2) * 4;\n"
"    int nt = min(4, ntok - t0);\n"
"    __global const ushort *dtab = (__global const ushort*)(w + doff) + ((ulong)rg * (ulong)ngroups) * 16UL;\n"
"    ulong rowbase = (ulong)rg * (ulong)nblk;\n"
"    __global const V3XAct *x0 = x + (ulong)t0 * (ulong)nblk;\n"
"    __global const V3XAct *x1 = (nt > 1) ? (x0 + nblk) : x0;\n"
"    __global const V3XAct *x2 = (nt > 2) ? (x0 + 2 * nblk) : x0;\n"
"    __global const V3XAct *x3 = (nt > 3) ? (x0 + 3 * nblk) : x0;\n"
"    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
"\n"
"    for (int bi = sg; bi < nblk; bi += 4) {\n"
"        int g = bi / n128g;\n"
"        float dgrp = bf16_to_f32(dtab[g * 16 + lid]);\n"
"        __global const uchar *bp = w + (rowbase + (ulong)bi) * 1056UL;\n"
"        float wscale = dgrp * log5e8[bp[lid]];\n"
"        uchar subb = bp[16 + lid];\n"
"        __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"        __global const char4 *xq0 = (__global const char4*)(x0[bi].qs);\n"
"        __global const char4 *xq1 = (__global const char4*)(x1[bi].qs);\n"
"        __global const char4 *xq2 = (__global const char4*)(x2[bi].qs);\n"
"        __global const char4 *xq3 = (__global const char4*)(x3[bi].qs);\n"
"        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;\n"
"        #pragma unroll\n"
"        for (int tile = 0; tile < 4; tile++) {\n"
"            int sb = ((subb >> (tile * 2)) & 3) * 16;\n"
"            #pragma unroll\n"
"            for (int p = 0; p < 4; p++) {\n"
"                uchar4 by = qp[(tile * 4 + p) * 16 + lid];\n"
"                char4 lo = (char4)(q4lut[sb + (by.s0 & 15)], q4lut[sb + (by.s1 & 15)], q4lut[sb + (by.s2 & 15)], q4lut[sb + (by.s3 & 15)]);\n"
"                char4 hi = (char4)(q4lut[sb + (by.s0 >> 4)], q4lut[sb + (by.s1 >> 4)], q4lut[sb + (by.s2 >> 4)], q4lut[sb + (by.s3 >> 4)]);\n"
"                int ko = tile * 8 + p * 2;\n"
"                s0 = dot_acc_sat(lo, xq0[ko], s0); s0 = dot_acc_sat(hi, xq0[ko + 1], s0);\n"
"                s1 = dot_acc_sat(lo, xq1[ko], s1); s1 = dot_acc_sat(hi, xq1[ko + 1], s1);\n"
"                s2 = dot_acc_sat(lo, xq2[ko], s2); s2 = dot_acc_sat(hi, xq2[ko + 1], s2);\n"
"                s3 = dot_acc_sat(lo, xq3[ko], s3); s3 = dot_acc_sat(hi, xq3[ko + 1], s3);\n"
"            }\n"
"        }\n"
"        acc0 += (float)s0 * wscale * x0[bi].d[0];\n"
"        acc1 += (float)s1 * wscale * x1[bi].d[0];\n"
"        acc2 += (float)s2 * wscale * x2[bi].d[0];\n"
"        acc3 += (float)s3 * wscale * x3[bi].d[0];\n"
"    }\n"
"\n"
"    __local float smem[4][4][16];\n"
"    smem[0][sg][lid] = acc0;\n"
"    smem[1][sg][lid] = acc1;\n"
"    smem[2][sg][lid] = acc2;\n"
"    smem[3][sg][lid] = acc3;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (sg == 0) {\n"
"        int row = rg_loc * 16 + lid;\n"
"        out[(ulong)t0 * (ulong)out_stride + (ulong)row] = smem[0][0][lid] + smem[0][1][lid] + smem[0][2][lid] + smem[0][3][lid];\n"
"        if (nt > 1) out[(ulong)(t0 + 1) * (ulong)out_stride + (ulong)row] = smem[1][0][lid] + smem[1][1][lid] + smem[1][2][lid] + smem[1][3][lid];\n"
"        if (nt > 2) out[(ulong)(t0 + 2) * (ulong)out_stride + (ulong)row] = smem[2][0][lid] + smem[2][1][lid] + smem[2][2][lid] + smem[2][3][lid];\n"
"        if (nt > 3) out[(ulong)(t0 + 3) * (ulong)out_stride + (ulong)row] = smem[3][0][lid] + smem[3][1][lid] + smem[3][2][lid] + smem[3][3][lid];\n"
"    }\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemm_q4_k128_t8_nosk(\n"
"    __global float *out,\n"
"    int out_stride,\n"
"    __global const uchar *w,\n"
"    ulong doff,\n"
"    __global const V3XAct *x,\n"
"    __constant const ushort *q4pair,\n"
"    __constant const float *log5e8,\n"
"    int n128g,\n"
"    int ngroups,\n"
"    int rg0,\n"
"    int nrg,\n"
"    int ntok)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int sg  = get_local_id(1);\n"
"    int tid = sg * 16 + lid;\n"
"    __local ushort lq4p[1024];\n"
"    #pragma unroll\n"
"    for (int i = tid; i < 1024; i += 64)\n"
"        lq4p[i] = q4pair[i];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    int rg_loc = get_group_id(0) * 4 + sg;\n"
"    if (rg_loc >= nrg) return;\n"
"    int rg = rg0 + rg_loc;\n"
"    int nblk = ngroups * n128g;\n"
"    int t0 = get_group_id(2) * 8;\n"
"    int nt = min(8, ntok - t0);\n"
"    __global const ushort *dtab = (__global const ushort*)(w + doff) + ((ulong)rg * (ulong)ngroups) * 16UL;\n"
"    ulong rowbase = (ulong)rg * (ulong)nblk;\n"
"    __global const V3XAct *x0 = x + (ulong)t0 * (ulong)nblk;\n"
"    __global const V3XAct *x1 = x + (ulong)(t0 + min(1, nt - 1)) * (ulong)nblk;\n"
"    __global const V3XAct *x2 = x + (ulong)(t0 + min(2, nt - 1)) * (ulong)nblk;\n"
"    __global const V3XAct *x3 = x + (ulong)(t0 + min(3, nt - 1)) * (ulong)nblk;\n"
"    __global const V3XAct *x4 = x + (ulong)(t0 + min(4, nt - 1)) * (ulong)nblk;\n"
"    __global const V3XAct *x5 = x + (ulong)(t0 + min(5, nt - 1)) * (ulong)nblk;\n"
"    __global const V3XAct *x6 = x + (ulong)(t0 + min(6, nt - 1)) * (ulong)nblk;\n"
"    __global const V3XAct *x7 = x + (ulong)(t0 + min(7, nt - 1)) * (ulong)nblk;\n"
"    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;\n"
"\n"
"    for (int g = 0; g < ngroups; g++) {\n"
"        float dgrp = bf16_to_f32(dtab[g * 16 + lid]);\n"
"        for (int j = 0; j < n128g; j++) {\n"
"            int bi = g * n128g + j;\n"
"            __global const uchar *bp = w + (rowbase + (ulong)bi) * 1056UL;\n"
"            float wscale = dgrp * log5e8[bp[lid]];\n"
"            uchar subb = bp[16 + lid];\n"
"            __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"            __global const char4 *xq0 = (__global const char4*)(x0[bi].qs);\n"
"            __global const char4 *xq1 = (__global const char4*)(x1[bi].qs);\n"
"            __global const char4 *xq2 = (__global const char4*)(x2[bi].qs);\n"
"            __global const char4 *xq3 = (__global const char4*)(x3[bi].qs);\n"
"            __global const char4 *xq4 = (__global const char4*)(x4[bi].qs);\n"
"            __global const char4 *xq5 = (__global const char4*)(x5[bi].qs);\n"
"            __global const char4 *xq6 = (__global const char4*)(x6[bi].qs);\n"
"            __global const char4 *xq7 = (__global const char4*)(x7[bi].qs);\n"
"            int s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;\n"
"            #pragma unroll\n"
"            for (int tile = 0; tile < 4; tile++) {\n"
"                int sb = ((subb >> (tile * 2)) & 3) * 256;\n"
"                #pragma unroll\n"
"                for (int p = 0; p < 4; p++) {\n"
"                    uchar4 by = qp[(tile * 4 + p) * 16 + lid];\n"
"                    ushort p0 = lq4p[sb + by.s0];\n"
"                    ushort p1 = lq4p[sb + by.s1];\n"
"                    ushort p2 = lq4p[sb + by.s2];\n"
"                    ushort p3 = lq4p[sb + by.s3];\n"
"                    char4 lo = (char4)(as_char((uchar)p0), as_char((uchar)p1), as_char((uchar)p2), as_char((uchar)p3));\n"
"                    char4 hi = (char4)(as_char((uchar)(p0 >> 8)), as_char((uchar)(p1 >> 8)), as_char((uchar)(p2 >> 8)), as_char((uchar)(p3 >> 8)));\n"
"                    int ko = tile * 8 + p * 2;\n"
"                    s0 = dot_acc_sat(lo, xq0[ko], s0); s0 = dot_acc_sat(hi, xq0[ko + 1], s0);\n"
"                    s1 = dot_acc_sat(lo, xq1[ko], s1); s1 = dot_acc_sat(hi, xq1[ko + 1], s1);\n"
"                    s2 = dot_acc_sat(lo, xq2[ko], s2); s2 = dot_acc_sat(hi, xq2[ko + 1], s2);\n"
"                    s3 = dot_acc_sat(lo, xq3[ko], s3); s3 = dot_acc_sat(hi, xq3[ko + 1], s3);\n"
"                    s4 = dot_acc_sat(lo, xq4[ko], s4); s4 = dot_acc_sat(hi, xq4[ko + 1], s4);\n"
"                    s5 = dot_acc_sat(lo, xq5[ko], s5); s5 = dot_acc_sat(hi, xq5[ko + 1], s5);\n"
"                    s6 = dot_acc_sat(lo, xq6[ko], s6); s6 = dot_acc_sat(hi, xq6[ko + 1], s6);\n"
"                    s7 = dot_acc_sat(lo, xq7[ko], s7); s7 = dot_acc_sat(hi, xq7[ko + 1], s7);\n"
"                }\n"
"            }\n"
"            a0 += (float)s0 * wscale * x0[bi].d[0];\n"
"            a1 += (float)s1 * wscale * x1[bi].d[0];\n"
"            a2 += (float)s2 * wscale * x2[bi].d[0];\n"
"            a3 += (float)s3 * wscale * x3[bi].d[0];\n"
"            a4 += (float)s4 * wscale * x4[bi].d[0];\n"
"            a5 += (float)s5 * wscale * x5[bi].d[0];\n"
"            a6 += (float)s6 * wscale * x6[bi].d[0];\n"
"            a7 += (float)s7 * wscale * x7[bi].d[0];\n"
"        }\n"
"    }\n"
"    int row = rg_loc * 16 + lid;\n"
"    out[(ulong)t0 * (ulong)out_stride + (ulong)row] = a0;\n"
"    if (nt > 1) out[(ulong)(t0 + 1) * (ulong)out_stride + (ulong)row] = a1;\n"
"    if (nt > 2) out[(ulong)(t0 + 2) * (ulong)out_stride + (ulong)row] = a2;\n"
"    if (nt > 3) out[(ulong)(t0 + 3) * (ulong)out_stride + (ulong)row] = a3;\n"
"    if (nt > 4) out[(ulong)(t0 + 4) * (ulong)out_stride + (ulong)row] = a4;\n"
"    if (nt > 5) out[(ulong)(t0 + 5) * (ulong)out_stride + (ulong)row] = a5;\n"
"    if (nt > 6) out[(ulong)(t0 + 6) * (ulong)out_stride + (ulong)row] = a6;\n"
"    if (nt > 7) out[(ulong)(t0 + 7) * (ulong)out_stride + (ulong)row] = a7;\n"
"}\n"
"\n"
/* Keep q4pair SLM LUT: Q4_K128 uses 4 non-linear codebooks, not affine nibbles. */
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gemmq4k128t4nosk(\n"
"    __global float *out,\n"
"    int outstride,\n"
"    __global const uchar *w,\n"
"    ulong doff,\n"
"    __global const V3XAct *x,\n"
"    __constant const ushort *q4pair,\n"
"    __constant const float *log5e8,\n"
"    int n128g,\n"
"    int ngroups,\n"
"    int rg0,\n"
"    int nrg,\n"
"    int ntok)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int sg  = get_local_id(1);\n"
"    int tid = sg * 16 + lid;\n"
"    __local ushort lq4p[1024];\n"
"    #pragma unroll\n"
"    for (int i = tid; i < 1024; i += 64)\n"
"        lq4p[i] = q4pair[i];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    int rgloc = get_group_id(0) * 4 + sg;\n"
"    if (rgloc >= nrg) return;\n"
"    int rg = rg0 + rgloc;\n"
"    int nblk = ngroups * n128g;\n"
"    int t0 = get_group_id(2) * 4;\n"
"    int nt = min(4, ntok - t0);\n"
"    __global const ushort *dtab = (__global const ushort*)(w + doff) + ((ulong)rg * (ulong)ngroups) * 16UL;\n"
"    ulong rowbase = (ulong)rg * (ulong)nblk;\n"
"    __global const V3XAct *x0 = x + (ulong)t0 * (ulong)nblk;\n"
"    __global const V3XAct *x1 = x + (ulong)(t0 + min(1, nt - 1)) * (ulong)nblk;\n"
"    __global const V3XAct *x2 = x + (ulong)(t0 + min(2, nt - 1)) * (ulong)nblk;\n"
"    __global const V3XAct *x3 = x + (ulong)(t0 + min(3, nt - 1)) * (ulong)nblk;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
"\n"
"    for (int g = 0; g < ngroups; g++) {\n"
"        float dgrp = bf16_to_f32(dtab[g * 16 + lid]);\n"
"        for (int j = 0; j < n128g; j++) {\n"
"            int bi = g * n128g + j;\n"
"            __global const uchar *bp = w + (rowbase + (ulong)bi) * 1056UL;\n"
"            float wscale = dgrp * log5e8[bp[lid]];\n"
"            uchar subb = bp[16 + lid];\n"
"            __global const uchar4 *qp = (__global const uchar4*)(bp + 32);\n"
"            __global const char4 *xq0 = (__global const char4*)(x0[bi].qs);\n"
"            __global const char4 *xq1 = (__global const char4*)(x1[bi].qs);\n"
"            __global const char4 *xq2 = (__global const char4*)(x2[bi].qs);\n"
"            __global const char4 *xq3 = (__global const char4*)(x3[bi].qs);\n"
"            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;\n"
"            #pragma unroll\n"
"            for (int tile = 0; tile < 4; tile++) {\n"
"                int sb = ((subb >> (tile * 2)) & 3) * 256;\n"
"                #pragma unroll\n"
"                for (int p = 0; p < 4; p++) {\n"
"                    uchar4 by = qp[(tile * 4 + p) * 16 + lid];\n"
"                    ushort p0 = lq4p[sb + by.s0];\n"
"                    ushort p1 = lq4p[sb + by.s1];\n"
"                    ushort p2 = lq4p[sb + by.s2];\n"
"                    ushort p3 = lq4p[sb + by.s3];\n"
"                    char4 lo = (char4)(as_char((uchar)p0), as_char((uchar)p1), as_char((uchar)p2), as_char((uchar)p3));\n"
"                    char4 hi = (char4)(as_char((uchar)(p0 >> 8)), as_char((uchar)(p1 >> 8)), as_char((uchar)(p2 >> 8)), as_char((uchar)(p3 >> 8)));\n"
"                    int ko = tile * 8 + p * 2;\n"
"                    s0 = dot_acc_sat(lo, xq0[ko], s0); s0 = dot_acc_sat(hi, xq0[ko + 1], s0);\n"
"                    s1 = dot_acc_sat(lo, xq1[ko], s1); s1 = dot_acc_sat(hi, xq1[ko + 1], s1);\n"
"                    s2 = dot_acc_sat(lo, xq2[ko], s2); s2 = dot_acc_sat(hi, xq2[ko + 1], s2);\n"
"                    s3 = dot_acc_sat(lo, xq3[ko], s3); s3 = dot_acc_sat(hi, xq3[ko + 1], s3);\n"
"                }\n"
"            }\n"
"            a0 += (float)s0 * wscale * x0[bi].d[0];\n"
"            a1 += (float)s1 * wscale * x1[bi].d[0];\n"
"            a2 += (float)s2 * wscale * x2[bi].d[0];\n"
"            a3 += (float)s3 * wscale * x3[bi].d[0];\n"
"        }\n"
"    }\n"
"    int row = rgloc * 16 + lid;\n"
"    out[(ulong)t0 * (ulong)outstride + (ulong)row] = a0;\n"
"    if (nt > 1) out[(ulong)(t0 + 1) * (ulong)outstride + (ulong)row] = a1;\n"
"    if (nt > 2) out[(ulong)(t0 + 2) * (ulong)outstride + (ulong)row] = a2;\n"
"    if (nt > 3) out[(ulong)(t0 + 3) * (ulong)outstride + (ulong)row] = a3;\n"
"}\n"
"\n"
"inline float rht32_sg(float v, int lane) {\n"
"    #pragma unroll\n"
"    for (int h = 1; h < 32; h <<= 1) {\n"
"        float peer = sub_group_shuffle_xor(v, h);\n"
"        v = (lane & h) ? (peer - v) : (v + peer);\n"
"    }\n"
"    return v * 0.17677669529663688f;\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(32)))\n"
"__kernel void swiglu_rht32_quant(\n"
"    __global V3XAct *dst,\n"
"    __global const float *gate,\n"
"    __global const float *up,\n"
"    int cols)\n"
"{\n"
"    int lane = get_local_id(0);\n"
"    int sb   = get_group_id(0);\n"
"    int tok  = get_group_id(1);\n"
"    int nsb  = (cols + 127) >> 7;\n"
"    int base = tok * cols + sb * 128;\n"
"    float v[4];\n"
"    float amax = 0.0f;\n"
"\n"
"    #pragma unroll\n"
"    for (int k = 0; k < 4; k++) {\n"
"        int c = sb * 128 + k * 32 + lane;\n"
"        float val = 0.0f;\n"
"        if (c < cols) {\n"
"            float g = gate[base + k * 32 + lane];\n"
"            float u = up[base + k * 32 + lane];\n"
"            val = (g / (1.0f + exp(-g))) * u;\n"
"        }\n"
"        val = rht32_sg(val, lane);\n"
"        v[k] = val;\n"
"        amax = fmax(amax, fabs(val));\n"
"    }\n"
"\n"
"    float m = sub_group_reduce_max(amax);\n"
"    float d = m / 127.0f;\n"
"    float id = (d > 1e-30f) ? (1.0f / d) : 0.0f;\n"
"    __global V3XAct *out = dst + (ulong)tok * (ulong)nsb + (ulong)sb;\n"
"    int q[4];\n"
"    #pragma unroll\n"
"    for (int k = 0; k < 4; k++) {\n"
"        float f = v[k] * id;\n"
"        int qi = (int)((f >= 0.0f) ? (f + 0.5f) : (f - 0.5f));\n"
"        qi = clamp(qi, -127, 127);\n"
"        q[k] = qi;\n"
"        out->qs[k * 32 + lane] = (char)qi;\n"
"    }\n"
"    int xs0 = sub_group_reduce_add(q[0] + q[1]);\n"
"    int xs1 = sub_group_reduce_add(q[2] + q[3]);\n"
"    if (lane == 0) {\n"
"        int len = cols - sb * 128;\n"
"        out->d[0] = d;\n"
"        out->d[1] = (len > 64) ? d : 0.0f;\n"
"        out->xsum[0] = xs0;\n"
"        out->xsum[1] = xs1;\n"
"    }\n"
"}\n";

static const char *ocl_source_p2 =
"inline ushort f32_to_bf16(float f) {\n"
"    uint u = as_uint(f);\n"
"    uint r = 0x7FFFu + ((u >> 16) & 1u);\n"
"    return (ushort)((u + r) >> 16);\n"
"}\n"
"\n"
"inline float silu_f32(float x) {\n"
"    if (x > 80.0f) return x;\n"
"    if (x < -80.0f) return 0.0f;\n"
"    return x / (1.0f + exp(-x));\n"
"}\n"
"\n"
"inline float sigmoid_f32(float x) {\n"
"    if (x > 80.0f) return 1.0f;\n"
"    if (x < -80.0f) return 0.0f;\n"
"    return 1.0f / (1.0f + exp(-x));\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(32)))\n"
"__kernel void rmsnorm_quant_v3(\n"
"    __global float *out_f32,\n"
"    __global V3XAct *out_q8,\n"
"    __global const float *in,\n"
"    __global const float *w,\n"
"    int dim,\n"
"    float eps,\n"
"    int write_f32,\n"
"    int write_q8)\n"
"{\n"
"    int lid  = get_local_id(0);\n"
"    int lane = get_sub_group_local_id();\n"
"    int sg   = get_sub_group_id();\n"
"    int nsg  = get_num_sub_groups();\n"
"    int tok  = get_group_id(1);\n"
"    __global const float *xp = in + (ulong)tok * (ulong)dim;\n"
"    __global float *op = out_f32 + (ulong)tok * (ulong)dim;\n"
"    int nsb = (dim + 127) >> 7;\n"
"    float ss = 0.0f;\n"
"    for (int i = lid; i < dim; i += nsg * 32) {\n"
"        float v = xp[i];\n"
"        ss += v * v;\n"
"    }\n"
"    ss = sub_group_reduce_add(ss);\n"
"    __local float sgsum[16];\n"
"    if (lane == 0) sgsum[sg] = ss;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    float tot = 0.0f;\n"
"    for (int i = 0; i < nsg; i++) tot += sgsum[i];\n"
"    float scale = rsqrt(tot / (float)dim + eps);\n"
"    for (int sb = sg; sb < nsb; sb += nsg) {\n"
"        float v[4];\n"
"        float amax = 0.0f;\n"
"        #pragma unroll\n"
"        for (int k = 0; k < 4; k++) {\n"
"            int c = sb * 128 + k * 32 + lane;\n"
"            float val = 0.0f;\n"
"            if (c < dim) {\n"
"                val = xp[c] * scale * w[c];\n"
"                if (write_f32) op[c] = val;\n"
"            }\n"
"            if (write_q8) {\n"
"                val = rht32_sg(val, lane);\n"
"                v[k] = val;\n"
"                amax = fmax(amax, fabs(val));\n"
"            }\n"
"        }\n"
"        if (write_q8) {\n"
"            float m = sub_group_reduce_max(amax);\n"
"            float d = m / 127.0f;\n"
"            float id = (d > 1e-30f) ? (1.0f / d) : 0.0f;\n"
"            __global V3XAct *dst = out_q8 + (ulong)tok * (ulong)nsb + (ulong)sb;\n"
"            int q[4];\n"
"            #pragma unroll\n"
"            for (int k = 0; k < 4; k++) {\n"
"                float f = v[k] * id;\n"
"                int qi = (int)((f >= 0.0f) ? (f + 0.5f) : (f - 0.5f));\n"
"                qi = clamp(qi, -127, 127);\n"
"                q[k] = qi;\n"
"                dst->qs[k * 32 + lane] = (char)qi;\n"
"            }\n"
"            int xs0 = sub_group_reduce_add(q[0] + q[1]);\n"
"            int xs1 = sub_group_reduce_add(q[2] + q[3]);\n"
"            if (lane == 0) {\n"
"                int len = dim - sb * 128;\n"
"                dst->d[0] = d;\n"
"                dst->d[1] = (len > 64) ? d : 0.0f;\n"
"                dst->xsum[0] = xs0;\n"
"                dst->xsum[1] = xs1;\n"
"            }\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(32)))\n"
"__kernel void quant_v3(\n"
"    __global V3XAct *dst,\n"
"    __global const float *src,\n"
"    int cols)\n"
"{\n"
"    int lane = get_local_id(0);\n"
"    int sb   = get_group_id(0);\n"
"    int tok  = get_group_id(1);\n"
"    int nsb  = (cols + 127) >> 7;\n"
"    int base = tok * cols + sb * 128;\n"
"    float v[4];\n"
"    float amax = 0.0f;\n"
"\n"
"    #pragma unroll\n"
"    for (int k = 0; k < 4; k++) {\n"
"        int c = sb * 128 + k * 32 + lane;\n"
"        float val = (c < cols) ? src[base + k * 32 + lane] : 0.0f;\n"
"        val = rht32_sg(val, lane);\n"
"        v[k] = val;\n"
"        amax = fmax(amax, fabs(val));\n"
"    }\n"
"\n"
"    float m = sub_group_reduce_max(amax);\n"
"    float d = m / 127.0f;\n"
"    float id = (d > 1e-30f) ? (1.0f / d) : 0.0f;\n"
"    __global V3XAct *out = dst + (ulong)tok * (ulong)nsb + (ulong)sb;\n"
"    int q[4];\n"
"    #pragma unroll\n"
"    for (int k = 0; k < 4; k++) {\n"
"        float f = v[k] * id;\n"
"        int qi = (int)((f >= 0.0f) ? (f + 0.5f) : (f - 0.5f));\n"
"        qi = clamp(qi, -127, 127);\n"
"        q[k] = qi;\n"
"        out->qs[k * 32 + lane] = (char)qi;\n"
"    }\n"
"    int xs0 = sub_group_reduce_add(q[0] + q[1]);\n"
"    int xs1 = sub_group_reduce_add(q[2] + q[3]);\n"
"    if (lane == 0) {\n"
"        int len = cols - sb * 128;\n"
"        out->d[0] = d;\n"
"        out->d[1] = (len > 64) ? d : 0.0f;\n"
"        out->xsum[0] = xs0;\n"
"        out->xsum[1] = xs1;\n"
"    }\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(32)))\n"
"__kernel void gemvf32ab(\n"
"    __global float *outa,\n"
"    __global float *outb,\n"
"    __global const float *wa,\n"
"    __global const float *wb,\n"
"    __global const float *x,\n"
"    int rows,\n"
"    int cols)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int gid = get_group_id(0);\n"
"    int tok = get_group_id(1);\n"
"    int isb = (gid >= rows);\n"
"    int r = isb ? (gid - rows) : gid;\n"
"    int cols4 = cols >> 2;\n"
"    __global const float4 *wp = (__global const float4 *)((isb ? wb : wa) + (ulong)r * (ulong)cols);\n"
"    __global const float4 *xp = (__global const float4 *)(x + (ulong)tok * (ulong)cols);\n"
"    float4 acc = (float4)(0.0f);\n"
"    for (int c = lid; c < cols4; c += 32)\n"
"        acc = fma(wp[c], xp[c], acc);\n"
"    float sum = sub_group_reduce_add(acc.x + acc.y + acc.z + acc.w);\n"
"    if (lid == 0) {\n"
"        if (isb) outb[(ulong)tok * (ulong)rows + (ulong)r] = sum;\n"
"        else     outa[(ulong)tok * (ulong)rows + (ulong)r] = sum;\n"
"    }\n"
"}\n"
"\n"
"__kernel void gdn_conv1d(\n"
"    __global float *qkv,\n"
"    __global float *cs_all,\n"
"    __global const float *cw,\n"
"    __global float *cs_bak,\n"
"    ulong lidx_off,\n"
"    ulong tot_conv,\n"
"    int convdim,\n"
"    int K,\n"
"    int ntok,\n"
"    int verify)\n"
"{\n"
"    int c = get_global_id(0);\n"
"    if (c >= convdim) return;\n"
"    __global float *cs = cs_all + lidx_off;\n"
"    float st[8];\n"
"    for (int k = 0; k < K - 1; k++)\n"
"        st[k] = cs[(ulong)k * (ulong)convdim + (ulong)c];\n"
"    for (int t = 0; t < ntok; t++) {\n"
"        float raw = qkv[(ulong)t * (ulong)convdim + (ulong)c];\n"
"        float sum = 0.0f;\n"
"        for (int k = 0; k < K - 1; k++)\n"
"            sum += st[k] * cw[(ulong)k * (ulong)convdim + (ulong)c];\n"
"        sum += raw * cw[(ulong)(K - 1) * (ulong)convdim + (ulong)c];\n"
"        for (int k = 0; k < K - 2; k++)\n"
"            st[k] = st[k + 1];\n"
"        if (K > 1)\n"
"            st[K - 2] = raw;\n"
"        qkv[(ulong)t * (ulong)convdim + (ulong)c] = silu_f32(sum);\n"
"        if (verify && t < ntok - 1) {\n"
"            __global float *dst = cs_bak + (ulong)t * tot_conv + lidx_off;\n"
"            for (int k = 0; k < K - 1; k++)\n"
"                dst[(ulong)k * (ulong)convdim + (ulong)c] = st[k];\n"
"        }\n"
"    }\n"
"    for (int k = 0; k < K - 1; k++)\n"
"        cs[(ulong)k * (ulong)convdim + (ulong)c] = st[k];\n"
"}\n"
"\n"
/* Hold S panel + normalized q/k in SLM instead of private arrays (avoids IGC scratch spill)
 * and avoids 2x global S reads per token across ntok verify/prefill steps. */
"__attribute__((intel_reqd_sub_group_size(16)))\n"
"__kernel void gdnrecpanel(\n"
"    __global float *sall,\n"
"    __global float *sbak,\n"
"    __global const float *qkv,\n"
"    __global const float *a,\n"
"    __global const float *b,\n"
"    __global const float *dtbias,\n"
"    __global const float *alog,\n"
"    __global float *y,\n"
"    int lidx,\n"
"    int nlinear,\n"
"    int convdim,\n"
"    int valdim,\n"
"    int nvheads,\n"
"    int dk,\n"
"    int dv,\n"
"    int ntok,\n"
"    int verify)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int panel = get_group_id(0);\n"
"    int h = get_group_id(1);\n"
"    int j = panel * 16 + lid;\n"
"    int nkh = (convdim - valdim) / (2 * dk);\n"
"    int keydim = nkh * dk;\n"
"    int kh = h / (nvheads / nkh);\n"
"    ulong headelems = (ulong)dk * (ulong)dv;\n"
"    ulong hoff = ((ulong)lidx * (ulong)nvheads + (ulong)h) * headelems;\n"
"    ulong stot = (ulong)nlinear * (ulong)nvheads * headelems;\n"
"    __global float *s = sall + hoff;\n"
"    float qscale = rsqrt((float)dk);\n"
"    float dtb = dtbias[h];\n"
"    float alogv = alog[h];\n"
"    __local float sp[128][16];\n"
"    __local float lq[128];\n"
"    __local float lk[128];\n"
"\n"
"    for (int i = 0; i < dk; i++)\n"
"        sp[i][lid] = s[(ulong)i * (ulong)dv + (ulong)j];\n"
"\n"
"    for (int t = 0; t < ntok; t++) {\n"
"        __global const float *qkvt = qkv + (ulong)t * (ulong)convdim;\n"
"        float qss = 0.0f, kss = 0.0f;\n"
"        for (int i = lid; i < dk; i += 16) {\n"
"            float qr = qkvt[(ulong)kh * (ulong)dk + (ulong)i];\n"
"            float kr = qkvt[(ulong)keydim + (ulong)kh * (ulong)dk + (ulong)i];\n"
"            lq[i] = qr;\n"
"            lk[i] = kr;\n"
"            qss += qr * qr;\n"
"            kss += kr * kr;\n"
"        }\n"
"        qss = sub_group_reduce_add(qss);\n"
"        kss = sub_group_reduce_add(kss);\n"
"        float qinv = rsqrt(qss + 1e-6f) * qscale;\n"
"        float kinv = rsqrt(kss + 1e-6f);\n"
"        for (int i = lid; i < dk; i += 16) {\n"
"            lq[i] *= qinv;\n"
"            lk[i] *= kinv;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        float beta = sigmoid_f32(b[(ulong)t * (ulong)nvheads + (ulong)h]);\n"
"        float xa = a[(ulong)t * (ulong)nvheads + (ulong)h] + dtb;\n"
"        float spval = (xa > 20.0f) ? xa : ((xa < -80.0f) ? 0.0f : log(1.0f + exp(xa)));\n"
"        float g = -exp(alogv) * spval;\n"
"        float decay = (g < -80.0f) ? 0.0f : exp(g);\n"
"\n"
"        float kvmem = 0.0f;\n"
"        for (int i = 0; i < dk; i++) {\n"
"            float sv = sp[i][lid] * decay;\n"
"            sv = (fabs(sv) < 1e-30f) ? 0.0f : sv;\n"
"            sp[i][lid] = sv;\n"
"            kvmem = fma(sv, lk[i], kvmem);\n"
"        }\n"
"        float vj = qkvt[(ulong)(2 * keydim) + (ulong)h * (ulong)dv + (ulong)j];\n"
"        float delta = beta * (vj - kvmem);\n"
"        float yj = 0.0f;\n"
"        int savebak = (verify && t < ntok - 1);\n"
"        __global float *sb = savebak ? (sbak + (ulong)t * stot + hoff) : s;\n"
"        for (int i = 0; i < dk; i++) {\n"
"            float sv = sp[i][lid] + lk[i] * delta;\n"
"            sv = (fabs(sv) < 1e-30f) ? 0.0f : sv;\n"
"            sp[i][lid] = sv;\n"
"            if (savebak)\n"
"                sb[(ulong)i * (ulong)dv + (ulong)j] = sv;\n"
"            yj = fma(sv, lq[i], yj);\n"
"        }\n"
"        y[(ulong)t * (ulong)valdim + (ulong)h * (ulong)dv + (ulong)j] = yj;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    for (int i = 0; i < dk; i++)\n"
"        s[(ulong)i * (ulong)dv + (ulong)j] = sp[i][lid];\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(32)))\n"
"__kernel void gdn_gated_norm_quant(\n"
"    __global V3XAct *dst,\n"
"    __global const float *y,\n"
"    __global const float *z,\n"
"    __global const float *lin_norm,\n"
"    int valdim,\n"
"    int nvheads,\n"
"    float eps)\n"
"{\n"
"    int lane = get_local_id(0);\n"
"    int h    = get_group_id(0);\n"
"    int tok  = get_group_id(1);\n"
"    ulong base = (ulong)tok * (ulong)valdim + (ulong)h * 128UL;\n"
"    float v[4];\n"
"    float oss = 0.0f;\n"
"    #pragma unroll\n"
"    for (int k = 0; k < 4; k++) {\n"
"        float yj = y[base + (ulong)(k * 32 + lane)];\n"
"        v[k] = yj;\n"
"        oss += yj * yj;\n"
"    }\n"
"    oss = sub_group_reduce_add(oss);\n"
"    float oscale = rsqrt(oss / 128.0f + eps);\n"
"    float amax = 0.0f;\n"
"    #pragma unroll\n"
"    for (int k = 0; k < 4; k++) {\n"
"        int d = k * 32 + lane;\n"
"        float val = v[k] * oscale * lin_norm[d] * silu_f32(z[base + (ulong)d]);\n"
"        val = rht32_sg(val, lane);\n"
"        v[k] = val;\n"
"        amax = fmax(amax, fabs(val));\n"
"    }\n"
"    float m = sub_group_reduce_max(amax);\n"
"    float d = m / 127.0f;\n"
"    float id = (d > 1e-30f) ? (1.0f / d) : 0.0f;\n"
"    __global V3XAct *out = dst + (ulong)tok * (ulong)nvheads + (ulong)h;\n"
"    int q[4];\n"
"    #pragma unroll\n"
"    for (int k = 0; k < 4; k++) {\n"
"        float f = v[k] * id;\n"
"        int qi = (int)((f >= 0.0f) ? (f + 0.5f) : (f - 0.5f));\n"
"        qi = clamp(qi, -127, 127);\n"
"        q[k] = qi;\n"
"        out->qs[k * 32 + lane] = (char)qi;\n"
"    }\n"
"    int xs0 = sub_group_reduce_add(q[0] + q[1]);\n"
"    int xs1 = sub_group_reduce_add(q[2] + q[3]);\n"
"    if (lane == 0) {\n"
"        out->d[0] = d;\n"
"        out->d[1] = d;\n"
"        out->xsum[0] = xs0;\n"
"        out->xsum[1] = xs1;\n"
"    }\n"
"}\n"
"\n"
"__attribute__((intel_reqd_sub_group_size(32)))\n"
"__kernel void attn_norm_rope_kv(\n"
"    __global float *q_out,\n"
"    __global const float *q_in,\n"
"    __global const float *k_in,\n"
"    __global const float *v_in,\n"
"    __global ushort *kcache,\n"
"    __global ushort *vcache,\n"
"    __global const float *q_norm,\n"
"    __global const float *k_norm,\n"
"    __global const float *bq,\n"
"    __global const float *bk,\n"
"    __global const float *bv,\n"
"    __global const float *ropecos,\n"
"    __global const float *ropesin,\n"
"    int fidx,\n"
"    int nheads,\n"
"    int nkvheads,\n"
"    int dhead,\n"
"    int ropedim,\n"
"    int maxseq,\n"
"    int attngate,\n"
"    int flags,\n"
"    float eps,\n"
"    int startpos)\n"
"{\n"
"    int d   = get_local_id(0);\n"
"    int sg  = get_sub_group_id();\n"
"    int nsg = get_num_sub_groups();\n"
"    int idx = get_group_id(0);\n"
"    int tok = get_group_id(1);\n"
"    int pos = startpos + tok;\n"
"    int half_r = ropedim >> 1;\n"
"    __local float buf[256];\n"
"    __local float sgsum[8];\n"
"\n"
"    if (idx < nheads) {\n"
"        int h = idx;\n"
"        ulong qdim = (ulong)nheads * (ulong)dhead;\n"
"        float val = attngate\n"
"            ? q_in[(ulong)tok * 2UL * qdim + (ulong)h * 2UL * (ulong)dhead + (ulong)d]\n"
"            : q_in[(ulong)tok * qdim + (ulong)h * (ulong)dhead + (ulong)d];\n"
"        if (flags & 4) val += bq[(ulong)h * (ulong)dhead + (ulong)d];\n"
"        if (flags & 1) {\n"
"            float ss = sub_group_reduce_add(val * val);\n"
"            if (get_sub_group_local_id() == 0) sgsum[sg] = ss;\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"            float tot = 0.0f;\n"
"            for (int i = 0; i < nsg; i++) tot += sgsum[i];\n"
"            val = val * rsqrt(tot / (float)dhead + eps) * q_norm[d];\n"
"        }\n"
"        buf[d] = val;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (d < half_r) {\n"
"            float c = ropecos[(ulong)pos * (ulong)half_r + (ulong)d];\n"
"            float s = ropesin[(ulong)pos * (ulong)half_r + (ulong)d];\n"
"            float w0 = buf[d], w1 = buf[d + half_r];\n"
"            buf[d] = w0 * c - w1 * s;\n"
"            buf[d + half_r] = w0 * s + w1 * c;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        q_out[(ulong)tok * qdim + (ulong)h * (ulong)dhead + (ulong)d] = buf[d];\n"
"    } else {\n"
"        int kvh = idx - nheads;\n"
"        ulong kvdim = (ulong)nkvheads * (ulong)dhead;\n"
"        ulong loff = (ulong)fidx * (ulong)maxseq * kvdim;\n"
"        ulong coff = loff + ((ulong)kvh * (ulong)maxseq + (ulong)pos) * (ulong)dhead + (ulong)d;\n"
"        float kv = k_in[(ulong)tok * kvdim + (ulong)kvh * (ulong)dhead + (ulong)d];\n"
"        if (flags & 8) kv += bk[(ulong)kvh * (ulong)dhead + (ulong)d];\n"
"        if (flags & 2) {\n"
"            float ss = sub_group_reduce_add(kv * kv);\n"
"            if (get_sub_group_local_id() == 0) sgsum[sg] = ss;\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"            float tot = 0.0f;\n"
"            for (int i = 0; i < nsg; i++) tot += sgsum[i];\n"
"            kv = kv * rsqrt(tot / (float)dhead + eps) * k_norm[d];\n"
"        }\n"
"        buf[d] = kv;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (d < half_r) {\n"
"            float c = ropecos[(ulong)pos * (ulong)half_r + (ulong)d];\n"
"            float s = ropesin[(ulong)pos * (ulong)half_r + (ulong)d];\n"
"            float w0 = buf[d], w1 = buf[d + half_r];\n"
"            buf[d] = w0 * c - w1 * s;\n"
"            buf[d + half_r] = w0 * s + w1 * c;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        kcache[coff] = f32_to_bf16(buf[d]);\n"
"        float vv = v_in[(ulong)tok * kvdim + (ulong)kvh * (ulong)dhead + (ulong)d];\n"
"        if (flags & 16) vv += bv[(ulong)kvh * (ulong)dhead + (ulong)d];\n"
"        vcache[coff] = f32_to_bf16(vv);\n"
"    }\n"
"}\n"
"\n"
/* Keep q0..q3 and a0..a3 as explicit float2 registers rather than qv[8]/acc[8] so IGC
 * cannot spill them to scratch on runtime dhead; pack 2 BF16s per uint for bank-free SLM. */
"__attribute__((intel_reqd_sub_group_size(32)))\n"
"__kernel void attncoresplit(\n"
"    __global float *out,\n"
"    __global float *partml,\n"
"    __global float *partacc,\n"
"    __global const float *q,\n"
"    __global const float *qg,\n"
"    __global const ushort *kcache,\n"
"    __global const ushort *vcache,\n"
"    int fidx,\n"
"    int nheads,\n"
"    int nkvheads,\n"
"    int dhead,\n"
"    int maxseq,\n"
"    int attngate,\n"
"    int startpos,\n"
"    int nsplits,\n"
"    int qperkv)\n"
"{\n"
"    int lid  = get_local_id(0);\n"
"    int sg   = get_local_id(1);\n"
"    int nwgq = get_local_size(1);\n"
"    int sp   = get_group_id(0);\n"
"    int kvg  = get_group_id(1);\n"
"    int tok  = get_group_id(2);\n"
"    int gqa  = nheads / nkvheads;\n"
"    int kvh  = kvg / qperkv;\n"
"    int qoff = (kvg % qperkv) * nwgq + sg;\n"
"    int active = (qoff < gqa);\n"
"    int h = kvh * gqa + qoff;\n"
"    int qlen = startpos + tok + 1;\n"
"    int chunk = (qlen + nsplits - 1) / nsplits;\n"
"    int p0 = sp * chunk;\n"
"    int p1 = min(p0 + chunk, qlen);\n"
"\n"
"    if (p0 >= p1) {\n"
"        if (nsplits > 1 && active && lid == 0) {\n"
"            ulong pidx = ((ulong)tok * (ulong)nheads + (ulong)h) * (ulong)nsplits + (ulong)sp;\n"
"            partml[pidx * 2UL] = -1e30f;\n"
"            partml[pidx * 2UL + 1UL] = 0.0f;\n"
"        }\n"
"        return;\n"
"    }\n"
"\n"
"    ulong qdim = (ulong)nheads * (ulong)dhead;\n"
"    ulong kvdim = (ulong)nkvheads * (ulong)dhead;\n"
"    ulong kvbase = (ulong)fidx * (ulong)maxseq * kvdim + (ulong)kvh * (ulong)maxseq * (ulong)dhead;\n"
"    float scale = rsqrt((float)dhead);\n"
"    float2 q0 = (float2)(0.0f), q1 = (float2)(0.0f), q2 = (float2)(0.0f), q3 = (float2)(0.0f);\n"
"    float2 a0 = (float2)(0.0f), a1 = (float2)(0.0f), a2 = (float2)(0.0f), a3 = (float2)(0.0f);\n"
"    if (active) {\n"
"        __global const float2 *qp2 = (__global const float2 *)(q + (ulong)tok * qdim + (ulong)h * (ulong)dhead);\n"
"        q0 = qp2[lid];\n"
"        if (dhead > 64)  q1 = qp2[lid + 32];\n"
"        if (dhead > 128) { q2 = qp2[lid + 64]; q3 = qp2[lid + 96]; }\n"
"    }\n"
"\n"
"    __local uint lk[8][128];\n"
"    __local uint lv[8][128];\n"
"    float m = -1e30f;\n"
"    float l = 0.0f;\n"
"\n"
"    for (int pb = p0; pb < p1; pb += 8) {\n"
"        int tlen = min(8, p1 - pb);\n"
"        for (int t = sg; t < tlen; t += nwgq) {\n"
"            ulong poff = kvbase + (ulong)(pb + t) * (ulong)dhead;\n"
"            __global const uint *kp = (__global const uint *)(kcache + poff);\n"
"            __global const uint *vp = (__global const uint *)(vcache + poff);\n"
"            lk[t][lid] = kp[lid];\n"
"            lv[t][lid] = vp[lid];\n"
"            if (dhead > 64) {\n"
"                lk[t][lid + 32] = kp[lid + 32];\n"
"                lv[t][lid + 32] = vp[lid + 32];\n"
"            }\n"
"            if (dhead > 128) {\n"
"                lk[t][lid + 64] = kp[lid + 64];\n"
"                lv[t][lid + 64] = vp[lid + 64];\n"
"                lk[t][lid + 96] = kp[lid + 96];\n"
"                lv[t][lid + 96] = vp[lid + 96];\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        if (active) {\n"
"            for (int t = 0; t < tlen; t++) {\n"
"                uint uk0 = lk[t][lid];\n"
"                float dotp = fma(q0.x, as_float(uk0 << 16), q0.y * as_float(uk0 & 0xFFFF0000u));\n"
"                if (dhead > 64) {\n"
"                    uint uk1 = lk[t][lid + 32];\n"
"                    dotp = fma(q1.x, as_float(uk1 << 16), dotp);\n"
"                    dotp = fma(q1.y, as_float(uk1 & 0xFFFF0000u), dotp);\n"
"                }\n"
"                if (dhead > 128) {\n"
"                    uint uk2 = lk[t][lid + 64];\n"
"                    uint uk3 = lk[t][lid + 96];\n"
"                    dotp = fma(q2.x, as_float(uk2 << 16), dotp);\n"
"                    dotp = fma(q2.y, as_float(uk2 & 0xFFFF0000u), dotp);\n"
"                    dotp = fma(q3.x, as_float(uk3 << 16), dotp);\n"
"                    dotp = fma(q3.y, as_float(uk3 & 0xFFFF0000u), dotp);\n"
"                }\n"
"                float sc = sub_group_reduce_add(dotp) * scale;\n"
"                float mnew = fmax(m, sc);\n"
"                float alpha = native_exp(m - mnew);\n"
"                float w = native_exp(sc - mnew);\n"
"                l = l * alpha + w;\n"
"                m = mnew;\n"
"\n"
"                uint uv0 = lv[t][lid];\n"
"                a0.x = fma(w, as_float(uv0 << 16), a0.x * alpha);\n"
"                a0.y = fma(w, as_float(uv0 & 0xFFFF0000u), a0.y * alpha);\n"
"                if (dhead > 64) {\n"
"                    uint uv1 = lv[t][lid + 32];\n"
"                    a1.x = fma(w, as_float(uv1 << 16), a1.x * alpha);\n"
"                    a1.y = fma(w, as_float(uv1 & 0xFFFF0000u), a1.y * alpha);\n"
"                }\n"
"                if (dhead > 128) {\n"
"                    uint uv2 = lv[t][lid + 64];\n"
"                    uint uv3 = lv[t][lid + 96];\n"
"                    a2.x = fma(w, as_float(uv2 << 16), a2.x * alpha);\n"
"                    a2.y = fma(w, as_float(uv2 & 0xFFFF0000u), a2.y * alpha);\n"
"                    a3.x = fma(w, as_float(uv3 << 16), a3.x * alpha);\n"
"                    a3.y = fma(w, as_float(uv3 & 0xFFFF0000u), a3.y * alpha);\n"
"                }\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"\n"
"    if (!active) return;\n"
"    if (nsplits > 1) {\n"
"        ulong pidx = ((ulong)tok * (ulong)nheads + (ulong)h) * (ulong)nsplits + (ulong)sp;\n"
"        if (lid == 0) {\n"
"            partml[pidx * 2UL] = m;\n"
"            partml[pidx * 2UL + 1UL] = l;\n"
"        }\n"
"        __global float2 *pa2 = (__global float2 *)(partacc + pidx * (ulong)dhead);\n"
"        pa2[lid] = a0;\n"
"        if (dhead > 64)  pa2[lid + 32] = a1;\n"
"        if (dhead > 128) { pa2[lid + 64] = a2; pa2[lid + 96] = a3; }\n"
"        return;\n"
"    }\n"
"\n"
"    float invl = (l > 0.0f) ? (1.0f / l) : 0.0f;\n"
"    __global float2 *op2 = (__global float2 *)(out + (ulong)tok * qdim + (ulong)h * (ulong)dhead);\n"
"    if (attngate) {\n"
"        __global const float2 *gp2 = (__global const float2 *)(qg + (ulong)tok * 2UL * qdim + (ulong)h * 2UL * (ulong)dhead + (ulong)dhead);\n"
"        float2 g0 = gp2[lid];\n"
"        op2[lid] = (float2)(a0.x * invl * sigmoid_f32(g0.x), a0.y * invl * sigmoid_f32(g0.y));\n"
"        if (dhead > 64) {\n"
"            float2 g1 = gp2[lid + 32];\n"
"            op2[lid + 32] = (float2)(a1.x * invl * sigmoid_f32(g1.x), a1.y * invl * sigmoid_f32(g1.y));\n"
"        }\n"
"        if (dhead > 128) {\n"
"            float2 g2 = gp2[lid + 64];\n"
"            float2 g3 = gp2[lid + 96];\n"
"            op2[lid + 64] = (float2)(a2.x * invl * sigmoid_f32(g2.x), a2.y * invl * sigmoid_f32(g2.y));\n"
"            op2[lid + 96] = (float2)(a3.x * invl * sigmoid_f32(g3.x), a3.y * invl * sigmoid_f32(g3.y));\n"
"        }\n"
"    } else {\n"
"        op2[lid] = a0 * invl;\n"
"        if (dhead > 64)  op2[lid + 32] = a1 * invl;\n"
"        if (dhead > 128) { op2[lid + 64] = a2 * invl; op2[lid + 96] = a3 * invl; }\n"
"    }\n"
"}\n"
"\n"
"__kernel void attncorereduce(\n"
"    __global float *out,\n"
"    __global const float *partml,\n"
"    __global const float *partacc,\n"
"    __global const float *qg,\n"
"    int nheads,\n"
"    int dhead,\n"
"    int attngate,\n"
"    int nsplits)\n"
"{\n"
"    int d   = get_local_id(0);\n"
"    int h   = get_group_id(1);\n"
"    int tok = get_group_id(2);\n"
"    ulong base = ((ulong)tok * (ulong)nheads + (ulong)h) * (ulong)nsplits;\n"
"    __local float sm[64];\n"
"    __local float sl[64];\n"
"    if (d < nsplits) {\n"
"        sm[d] = partml[(base + (ulong)d) * 2UL];\n"
"        sl[d] = partml[(base + (ulong)d) * 2UL + 1UL];\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    float mg = -1e30f;\n"
"    for (int s = 0; s < nsplits; s++)\n"
"        if (sl[s] > 0.0f) mg = fmax(mg, sm[s]);\n"
"\n"
"    float ltot = 0.0f;\n"
"    float acc = 0.0f;\n"
"    for (int s = 0; s < nsplits; s++) {\n"
"        float ls = sl[s];\n"
"        if (ls > 0.0f) {\n"
"            float sc = native_exp(sm[s] - mg);\n"
"            ltot += ls * sc;\n"
"            acc = fma(partacc[(base + (ulong)s) * (ulong)dhead + (ulong)d], sc, acc);\n"
"        }\n"
"    }\n"
"    float val = (ltot > 0.0f) ? (acc / ltot) : 0.0f;\n"
"    ulong qdim = (ulong)nheads * (ulong)dhead;\n"
"    if (attngate) {\n"
"        float g = qg[(ulong)tok * 2UL * qdim + (ulong)h * 2UL * (ulong)dhead + (ulong)dhead + (ulong)d];\n"
"        val *= sigmoid_f32(g);\n"
"    }\n"
"    out[(ulong)tok * qdim + (ulong)h * (ulong)dhead + (ulong)d] = val;\n"
"}\n"
"\n"
"__kernel void vec_add(\n"
"    __global float *dst,\n"
"    __global const float *src,\n"
"    int n)\n"
"{\n"
"    int i = get_global_id(0);\n"
"    if (i < n) dst[i] += src[i];\n"
"}\n"
"\n"
"__kernel void vec_add_moe_shared(\n"
"    __global float *x,\n"
"    __global const float *moe,\n"
"    __global const float *sh,\n"
"    __global const float *sh_gate,\n"
"    int has_shared,\n"
"    int dim,\n"
"    int ntok)\n"
"{\n"
"    int i = get_global_id(0);\n"
"    int tok = get_global_id(1);\n"
"    if (i >= dim || tok >= ntok) return;\n"
"    ulong idx = (ulong)tok * (ulong)dim + (ulong)i;\n"
"    float v = moe[idx];\n"
"    if (has_shared) v += sh_gate[tok] * sh[idx];\n"
"    x[idx] += v;\n"
"}\n"
"\n"
"__kernel void logits_reduce_max(\n"
"    __global const float *o1,\n"
"    int na,\n"
"    int r0a,\n"
"    __global const float *o2,\n"
"    int nb,\n"
"    int r0b,\n"
"    __global float *rmax,\n"
"    __global int *ridx)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int wg  = get_group_id(0);\n"
"    int nw  = get_num_groups(0);\n"
"    int tok = get_group_id(1);\n"
"    int tot = na + nb;\n"
"    int stride = nw * 256;\n"
"    float bv = -1e38f;\n"
"    int bi = 0;\n"
"    for (int i = wg * 256 + lid; i < tot; i += stride) {\n"
"        float v = (i < na) ? o1[(ulong)tok * (ulong)na + (ulong)i] : o2[(ulong)tok * (ulong)nb + (ulong)(i - na)];\n"
"        int id  = (i < na) ? (r0a + i) : (r0b + (i - na));\n"
"        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }\n"
"    }\n"
"    __local float lmax[256];\n"
"    __local int lidx[256];\n"
"    lmax[lid] = bv;\n"
"    lidx[lid] = bi;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int s = 128; s > 0; s >>= 1) {\n"
"        if (lid < s) {\n"
"            float ov = lmax[lid + s];\n"
"            int oi = lidx[lid + s];\n"
"            if (ov > lmax[lid] || (ov == lmax[lid] && oi < lidx[lid])) {\n"
"                lmax[lid] = ov;\n"
"                lidx[lid] = oi;\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lid == 0) {\n"
"        rmax[tok * nw + wg] = lmax[0];\n"
"        ridx[tok * nw + wg] = lidx[0];\n"
"    }\n"
"}\n"
"\n"
"__kernel void logits_reduce_p1(\n"
"    __global const float *o1,\n"
"    int na,\n"
"    __global const float *o2,\n"
"    int nb,\n"
"    __global const float *rmax,\n"
"    int nparts,\n"
"    __global float *rsum)\n"
"{\n"
"    int lid = get_local_id(0);\n"
"    int wg  = get_group_id(0);\n"
"    int nw  = get_num_groups(0);\n"
"    __local float lmax[128];\n"
"    if (lid < 128) lmax[lid] = (lid < nparts) ? rmax[lid] : -1e38f;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int s = 64; s > 0; s >>= 1) {\n"
"        if (lid < s) lmax[lid] = fmax(lmax[lid], lmax[lid + s]);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    float maxv = lmax[0];\n"
"    float cut = maxv - 10.0f;\n"
"    int tot = na + nb;\n"
"    int stride = nw * 256;\n"
"    float acc = 0.0f;\n"
"    for (int i = wg * 256 + lid; i < tot; i += stride) {\n"
"        float v = (i < na) ? o1[i] : o2[i - na];\n"
"        if (v > cut) acc += exp(v - maxv);\n"
"    }\n"
"    __local float lsum[256];\n"
"    lsum[lid] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int s = 128; s > 0; s >>= 1) {\n"
"        if (lid < s) lsum[lid] += lsum[lid + s];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lid == 0) rsum[wg] = lsum[0];\n"
"}\n";

static void
cldie(const char *msg, cl_int err)
{
	fprintf(stderr, "gpu_ocl: %s (cl_int=%d)\n", msg, (int)err);
	exit(1);
}

static void
ensuredevbuf(cl_mem *buf, size_t *cap, size_t need, cl_mem_flags flags)
{
	cl_int err;

	if(*buf != NULL && *cap >= need)
		return;
	if(*buf != NULL)
		clReleaseMemObject(*buf);
	if(need < 65536)
		need = 65536;
	*buf = clCreateBuffer(gpuctx, flags, need, NULL, &err);
	if(err != CL_SUCCESS)
		cldie("clCreateBuffer scratch failed", err);
	*cap = need;
}

static void
ensurehostx(size_t need)
{
	if(host_xbuf != NULL && host_xbuf_cap >= need)
		return;
	free(host_xbuf);
	host_xbuf = malloc(need);
	if(host_xbuf == NULL){
		fprintf(stderr, "gpu_ocl: OOM host_xbuf %zu\n", need);
		exit(1);
	}
	host_xbuf_cap = need;
}

static void
ensurehosto(size_t need)
{
	if(host_obuf != NULL && host_obuf_cap >= need)
		return;
	free(host_obuf);
	host_obuf = malloc(need);
	if(host_obuf == NULL){
		fprintf(stderr, "gpu_ocl: OOM host_obuf %zu\n", need);
		exit(1);
	}
	host_obuf_cap = need;
}

int
gpuinit(signed char *q4sub, float *log5e8)
{
	cl_platform_id plats[16];
	cl_uint nplats = 0, i;
	cl_int err;
	char name[256];

	if(gpuenabled)
		return 0;

	err = clGetPlatformIDs(16, plats, &nplats);
	if(err != CL_SUCCESS || nplats == 0){
		fprintf(stderr, "gpu_ocl: no OpenCL platforms found (err=%d)\n", (int)err);
		return -1;
	}

	gpudev = NULL;
	for(i = 0; i < nplats; i++){
		cl_device_id devs[8];
		cl_uint ndevs = 0, j;
		if(clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 8, devs, &ndevs) != CL_SUCCESS)
			continue;
		for(j = 0; j < ndevs; j++){
			name[0] = '\0';
			clGetDeviceInfo(devs[j], CL_DEVICE_NAME, sizeof(name), name, NULL);
			if(gpudev == NULL || strstr(name, "Arc") != NULL || strstr(name, "Intel") != NULL){
				gpuplat = plats[i];
				gpudev = devs[j];
				if(strstr(name, "Arc") != NULL)
					break;
			}
		}
		if(gpudev != NULL && strstr(name, "Arc") != NULL)
			break;
	}
	if(gpudev == NULL){
		fprintf(stderr, "gpu_ocl: no OpenCL GPU device found\n");
		return -1;
	}

	name[0] = '\0';
	clGetDeviceInfo(gpudev, CL_DEVICE_NAME, sizeof(name), name, NULL);
	cl_ulong vram = 0;
	clGetDeviceInfo(gpudev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(vram), &vram, NULL);
	fprintf(stderr, "gpu_ocl: using %s (%.2f GiB VRAM)\n", name, (double)vram / (1024.0 * 1024.0 * 1024.0));

	gpuctx = clCreateContext(NULL, 1, &gpudev, NULL, NULL, &err);
	if(err != CL_SUCCESS)
		cldie("clCreateContext failed", err);

	cl_queue_properties qprops[3] = { CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0 };
	int wantprof = (getenv("GPU_PROF") != NULL);
	gpuq = clCreateCommandQueueWithProperties(gpuctx, gpudev, wantprof ? qprops : NULL, &err);
	if(err != CL_SUCCESS)
		cldie("clCreateCommandQueueWithProperties failed", err);

	const char *srcs[2] = { ocl_source, ocl_source_p2 };
	gpuprog = clCreateProgramWithSource(gpuctx, 2, srcs, NULL, &err);
	if(err != CL_SUCCESS)
		cldie("clCreateProgramWithSource failed", err);

	err = clBuildProgram(gpuprog, 1, &gpudev, "-cl-std=CL3.0", NULL, NULL);
	if(err != CL_SUCCESS){
		size_t logsz = 0;
		clGetProgramBuildInfo(gpuprog, gpudev, CL_PROGRAM_BUILD_LOG, 0, NULL, &logsz);
		char *log = malloc(logsz + 1);
		if(log != NULL){
			clGetProgramBuildInfo(gpuprog, gpudev, CL_PROGRAM_BUILD_LOG, logsz, log, NULL);
			log[logsz] = '\0';
			fprintf(stderr, "gpu_ocl: build log:\n%s\n", log);
			free(log);
		}
		cldie("clBuildProgram failed", err);
	}

	k_q8_t1 = clCreateKernel(gpuprog, "gemv_q8_k64_t1", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemv_q8_k64_t1", err);
	k_q8_t1_nosk = clCreateKernel(gpuprog, "gemv_q8_k64_t1_nosk", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemv_q8_k64_t1_nosk", err);
	k_q8_tn = clCreateKernel(gpuprog, "gemm_q8_k64_tn", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemm_q8_k64_tn", err);
	k_q8_tn_nosk = clCreateKernel(gpuprog, "gemm_q8_k64_tn_nosk", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemm_q8_k64_tn_nosk", err);
	k_q8_t8 = clCreateKernel(gpuprog, "gemm_q8_k64_t8", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemm_q8_k64_t8", err);
	k_q8_t8_nosk = clCreateKernel(gpuprog, "gemm_q8_k64_t8_nosk", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemm_q8_k64_t8_nosk", err);
	k_q8_qkv_t1 = clCreateKernel(gpuprog, "gemv_q8_k64_qkv_t1", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemv_q8_k64_qkv_t1", err);
	k_q8_qkv_tn = clCreateKernel(gpuprog, "gemm_q8_k64_qkv_tn", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemm_q8_k64_qkv_tn", err);
	k_q8_qkv_t8 = clCreateKernel(gpuprog, "gemm_q8_k64_qkv_t8", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemm_q8_k64_qkv_t8", err);
	k_q4_t1 = clCreateKernel(gpuprog, "gemv_q4_k128_t1", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemv_q4_k128_t1", err);
	k_q4_t1_nosk = clCreateKernel(gpuprog, "gemv_q4_k128_t1_nosk", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemv_q4_k128_t1_nosk", err);
	k_q4_tn = clCreateKernel(gpuprog, "gemm_q4_k128_tn", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemm_q4_k128_tn", err);
	kq4t4nosk = clCreateKernel(gpuprog, "gemmq4k128t4nosk", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemmq4k128t4nosk", err);
	k_q4_t8_nosk = clCreateKernel(gpuprog, "gemm_q4_k128_t8_nosk", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemm_q4_k128_t8_nosk", err);
	k_swiglu_quant = clCreateKernel(gpuprog, "swiglu_rht32_quant", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel swiglu_rht32_quant", err);
	k_rmsnorm_quant = clCreateKernel(gpuprog, "rmsnorm_quant_v3", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel rmsnorm_quant_v3", err);
	k_quant_v3 = clCreateKernel(gpuprog, "quant_v3", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel quant_v3", err);
	k_gemv_f32_ab = clCreateKernel(gpuprog, "gemvf32ab", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gemvf32ab", err);
	k_gdn_conv1d = clCreateKernel(gpuprog, "gdn_conv1d", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gdn_conv1d", err);
	k_gdn_rec_panel = clCreateKernel(gpuprog, "gdnrecpanel", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gdnrecpanel", err);
	k_gdn_gated_norm_quant = clCreateKernel(gpuprog, "gdn_gated_norm_quant", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel gdn_gated_norm_quant", err);
	k_attn_norm_rope_kv = clCreateKernel(gpuprog, "attn_norm_rope_kv", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel attn_norm_rope_kv", err);
	kattncoresplit = clCreateKernel(gpuprog, "attncoresplit", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel attncoresplit", err);
	kattncorereduce = clCreateKernel(gpuprog, "attncorereduce", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel attncorereduce", err);
	k_vec_add_moe_shared = clCreateKernel(gpuprog, "vec_add_moe_shared", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel vec_add_moe_shared", err);
	k_logits_max = clCreateKernel(gpuprog, "logits_reduce_max", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel logits_reduce_max", err);
	k_logits_p1 = clCreateKernel(gpuprog, "logits_reduce_p1", &err);
	if(err != CL_SUCCESS) cldie("clCreateKernel logits_reduce_p1", err);

	buf_q4lut = clCreateBuffer(gpuctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 64, q4sub, &err);
	if(err != CL_SUCCESS) cldie("clCreateBuffer buf_q4lut", err);
	{
		unsigned short q4pair[1024];
		int s, b;
		for(s = 0; s < 4; s++){
			for(b = 0; b < 256; b++){
				unsigned char lo = (unsigned char)q4sub[s * 16 + (b & 15)];
				unsigned char hi = (unsigned char)q4sub[s * 16 + (b >> 4)];
				q4pair[s * 256 + b] = (unsigned short)lo | ((unsigned short)hi << 8);
			}
		}
		buf_q4pair = clCreateBuffer(gpuctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(q4pair), q4pair, &err);
		if(err != CL_SUCCESS) cldie("clCreateBuffer buf_q4pair", err);
	}
	buf_log5e8 = clCreateBuffer(gpuctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 256 * sizeof(float), log5e8, &err);
	if(err != CL_SUCCESS) cldie("clCreateBuffer buf_log5e8", err);
	buf_dummy = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, 64, NULL, &err);
	if(err != CL_SUCCESS) cldie("clCreateBuffer buf_dummy", err);
	dev_rmax = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, 16 * 128 * sizeof(float), NULL, &err);
	if(err != CL_SUCCESS) cldie("clCreateBuffer dev_rmax", err);
	dev_ridx = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, 16 * 128 * sizeof(int), NULL, &err);
	if(err != CL_SUCCESS) cldie("clCreateBuffer dev_ridx", err);
	dev_rsum = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, 128 * sizeof(float), NULL, &err);
	if(err != CL_SUCCESS) cldie("clCreateBuffer dev_rsum", err);

	gpuenabled = 1;
	return 0;
}

int
gpuactive(void)
{
	return gpuenabled;
}

int
gpusupports(int kind, int rows, int cols)
{
	if(!gpuenabled)
		return 0;
	if(kind == GPU_Q8_K64)
		return ((rows & 15) == 0 && (cols & 63) == 0);
	if(kind == GPU_Q4_K128)
		return ((rows & 15) == 0 && (cols & 127) == 0);
	return 0;
}

int
gpuupload(int kind, int rows, int cols, int gsize, int ngroups, unsigned char *src, long long blkbytes, long long totbytes)
{
	cl_int err;
	GpuTensor *gt;

	if(!gpuenabled || ngputensors >= MAXGPUTENSORS)
		return 0;
	gt = &gputensors[ngputensors];
	gt->kind = kind;
	gt->rows = rows;
	gt->cols = cols;
	gt->gsize = gsize;
	gt->ngroups = ngroups;
	gt->blkbytes = blkbytes;
	gt->doff = (blkbytes + 63) & ~63LL;
	gt->buf = clCreateBuffer(gpuctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)totbytes, src, &err);
	if(err != CL_SUCCESS)
		cldie("gpuupload clCreateBuffer failed", err);
	gpuvrambytes += totbytes;
	ngputensors++;
	return ngputensors;
}

int
gpuuploadfd(int kind, int rows, int cols, int gsize, int ngroups, int fd, long long foff, long long blkbytes, long long totbytes, unsigned char *stage, long long stagesz)
{
	cl_int err;
	GpuTensor *gt;
	long long done = 0, chunk;

	if(!gpuenabled || ngputensors >= MAXGPUTENSORS)
		return 0;
	gt = &gputensors[ngputensors];
	gt->kind = kind;
	gt->rows = rows;
	gt->cols = cols;
	gt->gsize = gsize;
	gt->ngroups = ngroups;
	gt->blkbytes = blkbytes;
	gt->doff = (blkbytes + 63) & ~63LL;
	gt->buf = clCreateBuffer(gpuctx, CL_MEM_READ_ONLY, (size_t)totbytes, NULL, &err);
	if(err != CL_SUCCESS)
		cldie("gpuuploadfd clCreateBuffer failed", err);

	if(stagesz > 16 * 1024 * 1024)
		stagesz = 16 * 1024 * 1024;
	while(done < totbytes){
		chunk = totbytes - done;
		if(chunk > stagesz)
			chunk = stagesz;
		long long got = 0;
		while(got < chunk){
			ssize_t r = pread(fd, stage + got, (size_t)(chunk - got), (off_t)(foff + done + got));
			if(r <= 0)
				cldie("gpuuploadfd pread failed", (cl_int)r);
			got += r;
		}
		err = clEnqueueWriteBuffer(gpuq, gt->buf, CL_TRUE, (size_t)done, (size_t)chunk, stage, 0, NULL, NULL);
		if(err != CL_SUCCESS)
			cldie("gpuuploadfd clEnqueueWriteBuffer failed", err);
		done += chunk;
	}

	gpuvrambytes += totbytes;
	ngputensors++;
	return ngputensors;
}

void
gpustats(long long *vrambytes, int *ntensors)
{
	*vrambytes = gpuvrambytes;
	*ntensors = ngputensors;
}

static void
uploadx(void *xq8, int xq8stride, int cols, int ntok)
{
	int nsb = (cols + 127) >> 7;
	size_t rowbytes = (size_t)nsb * V3XACTSZ;
	size_t totbytes = (size_t)ntok * rowbytes;
	cl_int err;

	ensuredevbuf(&scratch_x, &scratch_x_cap, totbytes, CL_MEM_READ_ONLY);
	if(ntok == 1 || (size_t)xq8stride == rowbytes){
		err = clEnqueueWriteBuffer(gpuq, scratch_x, CL_TRUE, 0, totbytes, xq8, 0, NULL, NULL);
	} else {
		int t;
		ensurehostx(totbytes);
		for(t = 0; t < ntok; t++)
			memcpy(host_xbuf + (size_t)t * rowbytes, (unsigned char*)xq8 + (size_t)t * (size_t)xq8stride, rowbytes);
		err = clEnqueueWriteBuffer(gpuq, scratch_x, CL_TRUE, 0, totbytes, host_xbuf, 0, NULL, NULL);
	}
	if(err != CL_SUCCESS)
		cldie("uploadx clEnqueueWriteBuffer failed", err);
}

static void
enqueuegemm_ex(cl_mem outbuf, int outstride, GpuTensor *gt, cl_mem xbuf, int ntok, int r0, int r1, int add_res)
{
	int rg0 = r0 >> 4;
	int nrg = (r1 - r0) >> 4;
	cl_int err;

	if(nrg <= 0)
		return;

	if(gt->kind == GPU_Q8_K64){
		int nblk = gt->cols >> 6;
		int nsb = (gt->cols + 127) >> 7;
		int nosk = (nrg >= 256);
		if(ntok == 1 && nosk){
			size_t gsz[2] = { (size_t)((nrg + 3) / 4) * 16, 4 };
			size_t lsz[2] = { 16, 4 };
			err  = clSetKernelArg(k_q8_t1_nosk, 0, sizeof(cl_mem), &outbuf);
			err |= clSetKernelArg(k_q8_t1_nosk, 1, sizeof(cl_mem), &gt->buf);
			err |= clSetKernelArg(k_q8_t1_nosk, 2, sizeof(cl_mem), &xbuf);
			err |= clSetKernelArg(k_q8_t1_nosk, 3, sizeof(int), &nblk);
			err |= clSetKernelArg(k_q8_t1_nosk, 4, sizeof(int), &rg0);
			err |= clSetKernelArg(k_q8_t1_nosk, 5, sizeof(int), &nrg);
			err |= clSetKernelArg(k_q8_t1_nosk, 6, sizeof(int), &add_res);
			if(err != CL_SUCCESS) cldie("clSetKernelArg q8_t1_nosk", err);
			err = clEnqueueNDRangeKernel(gpuq, k_q8_t1_nosk, 2, NULL, gsz, lsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q8_t1_nosk", err);
		} else if(ntok == 1){
			size_t gsz[2] = { (size_t)nrg * 16, 4 };
			size_t lsz[2] = { 16, 4 };
			err  = clSetKernelArg(k_q8_t1, 0, sizeof(cl_mem), &outbuf);
			err |= clSetKernelArg(k_q8_t1, 1, sizeof(cl_mem), &gt->buf);
			err |= clSetKernelArg(k_q8_t1, 2, sizeof(cl_mem), &xbuf);
			err |= clSetKernelArg(k_q8_t1, 3, sizeof(int), &nblk);
			err |= clSetKernelArg(k_q8_t1, 4, sizeof(int), &rg0);
			err |= clSetKernelArg(k_q8_t1, 5, sizeof(int), &add_res);
			if(err != CL_SUCCESS) cldie("clSetKernelArg q8_t1", err);
			err = clEnqueueNDRangeKernel(gpuq, k_q8_t1, 2, NULL, gsz, lsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q8_t1", err);
		} else if(ntok > 4 && nosk){
			size_t gsz[3] = { (size_t)((nrg + 3) / 4) * 16, 4, (size_t)((ntok + 7) / 8) };
			size_t lsz[3] = { 16, 4, 1 };
			err  = clSetKernelArg(k_q8_t8_nosk, 0, sizeof(cl_mem), &outbuf);
			err |= clSetKernelArg(k_q8_t8_nosk, 1, sizeof(int), &outstride);
			err |= clSetKernelArg(k_q8_t8_nosk, 2, sizeof(cl_mem), &gt->buf);
			err |= clSetKernelArg(k_q8_t8_nosk, 3, sizeof(cl_mem), &xbuf);
			err |= clSetKernelArg(k_q8_t8_nosk, 4, sizeof(int), &nblk);
			err |= clSetKernelArg(k_q8_t8_nosk, 5, sizeof(int), &nsb);
			err |= clSetKernelArg(k_q8_t8_nosk, 6, sizeof(int), &rg0);
			err |= clSetKernelArg(k_q8_t8_nosk, 7, sizeof(int), &nrg);
			err |= clSetKernelArg(k_q8_t8_nosk, 8, sizeof(int), &ntok);
			err |= clSetKernelArg(k_q8_t8_nosk, 9, sizeof(int), &add_res);
			if(err != CL_SUCCESS) cldie("clSetKernelArg q8_t8_nosk", err);
			err = clEnqueueNDRangeKernel(gpuq, k_q8_t8_nosk, 3, NULL, gsz, lsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q8_t8_nosk", err);
		} else if(ntok > 4){
			size_t gsz[3] = { (size_t)nrg * 16, 4, (size_t)((ntok + 7) / 8) };
			size_t lsz[3] = { 16, 4, 1 };
			err  = clSetKernelArg(k_q8_t8, 0, sizeof(cl_mem), &outbuf);
			err |= clSetKernelArg(k_q8_t8, 1, sizeof(int), &outstride);
			err |= clSetKernelArg(k_q8_t8, 2, sizeof(cl_mem), &gt->buf);
			err |= clSetKernelArg(k_q8_t8, 3, sizeof(cl_mem), &xbuf);
			err |= clSetKernelArg(k_q8_t8, 4, sizeof(int), &nblk);
			err |= clSetKernelArg(k_q8_t8, 5, sizeof(int), &nsb);
			err |= clSetKernelArg(k_q8_t8, 6, sizeof(int), &rg0);
			err |= clSetKernelArg(k_q8_t8, 7, sizeof(int), &ntok);
			err |= clSetKernelArg(k_q8_t8, 8, sizeof(int), &add_res);
			if(err != CL_SUCCESS) cldie("clSetKernelArg q8_t8", err);
			err = clEnqueueNDRangeKernel(gpuq, k_q8_t8, 3, NULL, gsz, lsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q8_t8", err);
		} else if(nosk){
			size_t gsz[3] = { (size_t)((nrg + 3) / 4) * 16, 4, (size_t)((ntok + 3) / 4) };
			size_t lsz[3] = { 16, 4, 1 };
			err  = clSetKernelArg(k_q8_tn_nosk, 0, sizeof(cl_mem), &outbuf);
			err |= clSetKernelArg(k_q8_tn_nosk, 1, sizeof(int), &outstride);
			err |= clSetKernelArg(k_q8_tn_nosk, 2, sizeof(cl_mem), &gt->buf);
			err |= clSetKernelArg(k_q8_tn_nosk, 3, sizeof(cl_mem), &xbuf);
			err |= clSetKernelArg(k_q8_tn_nosk, 4, sizeof(int), &nblk);
			err |= clSetKernelArg(k_q8_tn_nosk, 5, sizeof(int), &nsb);
			err |= clSetKernelArg(k_q8_tn_nosk, 6, sizeof(int), &rg0);
			err |= clSetKernelArg(k_q8_tn_nosk, 7, sizeof(int), &nrg);
			err |= clSetKernelArg(k_q8_tn_nosk, 8, sizeof(int), &ntok);
			err |= clSetKernelArg(k_q8_tn_nosk, 9, sizeof(int), &add_res);
			if(err != CL_SUCCESS) cldie("clSetKernelArg q8_tn_nosk", err);
			err = clEnqueueNDRangeKernel(gpuq, k_q8_tn_nosk, 3, NULL, gsz, lsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q8_tn_nosk", err);
		} else {
			size_t gsz[3] = { (size_t)nrg * 16, 4, (size_t)((ntok + 3) / 4) };
			size_t lsz[3] = { 16, 4, 1 };
			err  = clSetKernelArg(k_q8_tn, 0, sizeof(cl_mem), &outbuf);
			err |= clSetKernelArg(k_q8_tn, 1, sizeof(int), &outstride);
			err |= clSetKernelArg(k_q8_tn, 2, sizeof(cl_mem), &gt->buf);
			err |= clSetKernelArg(k_q8_tn, 3, sizeof(cl_mem), &xbuf);
			err |= clSetKernelArg(k_q8_tn, 4, sizeof(int), &nblk);
			err |= clSetKernelArg(k_q8_tn, 5, sizeof(int), &nsb);
			err |= clSetKernelArg(k_q8_tn, 6, sizeof(int), &rg0);
			err |= clSetKernelArg(k_q8_tn, 7, sizeof(int), &ntok);
			err |= clSetKernelArg(k_q8_tn, 8, sizeof(int), &add_res);
			if(err != CL_SUCCESS) cldie("clSetKernelArg q8_tn", err);
			err = clEnqueueNDRangeKernel(gpuq, k_q8_tn, 3, NULL, gsz, lsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q8_tn", err);
		}
	} else if(gt->kind == GPU_Q4_K128){
		int n128g = gt->gsize >> 7;
		cl_ulong doff = (cl_ulong)gt->doff;
		int nosk = (nrg >= 256);
		if(ntok == 1 && nosk){
			size_t gsz[2] = { (size_t)((nrg + 3) / 4) * 16, 4 };
			size_t lsz[2] = { 16, 4 };
			err  = clSetKernelArg(k_q4_t1_nosk, 0, sizeof(cl_mem), &outbuf);
			err |= clSetKernelArg(k_q4_t1_nosk, 1, sizeof(cl_mem), &gt->buf);
			err |= clSetKernelArg(k_q4_t1_nosk, 2, sizeof(cl_ulong), &doff);
			err |= clSetKernelArg(k_q4_t1_nosk, 3, sizeof(cl_mem), &xbuf);
			err |= clSetKernelArg(k_q4_t1_nosk, 4, sizeof(cl_mem), &buf_q4pair);
			err |= clSetKernelArg(k_q4_t1_nosk, 5, sizeof(cl_mem), &buf_log5e8);
			err |= clSetKernelArg(k_q4_t1_nosk, 6, sizeof(int), &n128g);
			err |= clSetKernelArg(k_q4_t1_nosk, 7, sizeof(int), &gt->ngroups);
			err |= clSetKernelArg(k_q4_t1_nosk, 8, sizeof(int), &rg0);
			err |= clSetKernelArg(k_q4_t1_nosk, 9, sizeof(int), &nrg);
			if(err != CL_SUCCESS) cldie("clSetKernelArg q4_t1_nosk", err);
			err = clEnqueueNDRangeKernel(gpuq, k_q4_t1_nosk, 2, NULL, gsz, lsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q4_t1_nosk", err);
		} else if(ntok == 1){
			size_t gsz[2] = { (size_t)nrg * 16, 4 };
			size_t lsz[2] = { 16, 4 };
			err  = clSetKernelArg(k_q4_t1, 0, sizeof(cl_mem), &outbuf);
			err |= clSetKernelArg(k_q4_t1, 1, sizeof(cl_mem), &gt->buf);
			err |= clSetKernelArg(k_q4_t1, 2, sizeof(cl_ulong), &doff);
			err |= clSetKernelArg(k_q4_t1, 3, sizeof(cl_mem), &xbuf);
			err |= clSetKernelArg(k_q4_t1, 4, sizeof(cl_mem), &buf_q4lut);
			err |= clSetKernelArg(k_q4_t1, 5, sizeof(cl_mem), &buf_log5e8);
			err |= clSetKernelArg(k_q4_t1, 6, sizeof(int), &n128g);
			err |= clSetKernelArg(k_q4_t1, 7, sizeof(int), &gt->ngroups);
			err |= clSetKernelArg(k_q4_t1, 8, sizeof(int), &rg0);
			if(err != CL_SUCCESS) cldie("clSetKernelArg q4_t1", err);
			err = clEnqueueNDRangeKernel(gpuq, k_q4_t1, 2, NULL, gsz, lsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q4_t1", err);
		} else if(ntok > 4 && nosk){
			size_t gsz[3] = { (size_t)((nrg + 3) / 4) * 16, 4, (size_t)((ntok + 7) / 8) };
			size_t lsz[3] = { 16, 4, 1 };
			err  = clSetKernelArg(k_q4_t8_nosk, 0, sizeof(cl_mem), &outbuf);
			err |= clSetKernelArg(k_q4_t8_nosk, 1, sizeof(int), &outstride);
			err |= clSetKernelArg(k_q4_t8_nosk, 2, sizeof(cl_mem), &gt->buf);
			err |= clSetKernelArg(k_q4_t8_nosk, 3, sizeof(cl_ulong), &doff);
			err |= clSetKernelArg(k_q4_t8_nosk, 4, sizeof(cl_mem), &xbuf);
			err |= clSetKernelArg(k_q4_t8_nosk, 5, sizeof(cl_mem), &buf_q4pair);
			err |= clSetKernelArg(k_q4_t8_nosk, 6, sizeof(cl_mem), &buf_log5e8);
			err |= clSetKernelArg(k_q4_t8_nosk, 7, sizeof(int), &n128g);
			err |= clSetKernelArg(k_q4_t8_nosk, 8, sizeof(int), &gt->ngroups);
			err |= clSetKernelArg(k_q4_t8_nosk, 9, sizeof(int), &rg0);
			err |= clSetKernelArg(k_q4_t8_nosk, 10, sizeof(int), &nrg);
			err |= clSetKernelArg(k_q4_t8_nosk, 11, sizeof(int), &ntok);
			if(err != CL_SUCCESS) cldie("clSetKernelArg q4_t8_nosk", err);
			err = clEnqueueNDRangeKernel(gpuq, k_q4_t8_nosk, 3, NULL, gsz, lsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q4_t8_nosk", err);
		} else if(nosk){
			size_t gsz[3] = { (size_t)((nrg + 3) / 4) * 16, 4, (size_t)((ntok + 3) / 4) };
			size_t lsz[3] = { 16, 4, 1 };
			err  = clSetKernelArg(kq4t4nosk, 0, sizeof(cl_mem), &outbuf);
			err |= clSetKernelArg(kq4t4nosk, 1, sizeof(int), &outstride);
			err |= clSetKernelArg(kq4t4nosk, 2, sizeof(cl_mem), &gt->buf);
			err |= clSetKernelArg(kq4t4nosk, 3, sizeof(cl_ulong), &doff);
			err |= clSetKernelArg(kq4t4nosk, 4, sizeof(cl_mem), &xbuf);
			err |= clSetKernelArg(kq4t4nosk, 5, sizeof(cl_mem), &buf_q4pair);
			err |= clSetKernelArg(kq4t4nosk, 6, sizeof(cl_mem), &buf_log5e8);
			err |= clSetKernelArg(kq4t4nosk, 7, sizeof(int), &n128g);
			err |= clSetKernelArg(kq4t4nosk, 8, sizeof(int), &gt->ngroups);
			err |= clSetKernelArg(kq4t4nosk, 9, sizeof(int), &rg0);
			err |= clSetKernelArg(kq4t4nosk, 10, sizeof(int), &nrg);
			err |= clSetKernelArg(kq4t4nosk, 11, sizeof(int), &ntok);
			if(err != CL_SUCCESS) cldie("clSetKernelArg q4t4nosk", err);
			err = clEnqueueNDRangeKernel(gpuq, kq4t4nosk, 3, NULL, gsz, lsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q4t4nosk", err);
		} else {
			size_t gsz[3] = { (size_t)nrg * 16, 4, (size_t)((ntok + 3) / 4) };
			size_t lsz[3] = { 16, 4, 1 };
			err  = clSetKernelArg(k_q4_tn, 0, sizeof(cl_mem), &outbuf);
			err |= clSetKernelArg(k_q4_tn, 1, sizeof(int), &outstride);
			err |= clSetKernelArg(k_q4_tn, 2, sizeof(cl_mem), &gt->buf);
			err |= clSetKernelArg(k_q4_tn, 3, sizeof(cl_ulong), &doff);
			err |= clSetKernelArg(k_q4_tn, 4, sizeof(cl_mem), &xbuf);
			err |= clSetKernelArg(k_q4_tn, 5, sizeof(cl_mem), &buf_q4lut);
			err |= clSetKernelArg(k_q4_tn, 6, sizeof(cl_mem), &buf_log5e8);
			err |= clSetKernelArg(k_q4_tn, 7, sizeof(int), &n128g);
			err |= clSetKernelArg(k_q4_tn, 8, sizeof(int), &gt->ngroups);
			err |= clSetKernelArg(k_q4_tn, 9, sizeof(int), &rg0);
			err |= clSetKernelArg(k_q4_tn, 10, sizeof(int), &ntok);
			if(err != CL_SUCCESS) cldie("clSetKernelArg q4_tn", err);
			err = clEnqueueNDRangeKernel(gpuq, k_q4_tn, 3, NULL, gsz, lsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q4_tn", err);
		}
	} else {
		cldie("enqueuegemm unsupported kind", gt->kind);
	}
}

static void
enqueuegemm(cl_mem outbuf, int outstride, GpuTensor *gt, cl_mem xbuf, int ntok, int r0, int r1)
{
	enqueuegemm_ex(outbuf, outstride, gt, xbuf, ntok, r0, r1, 0);
}

static void
enqueuegemm_qkv(cl_mem o1, int s1, GpuTensor *g1, cl_mem o2, int s2, GpuTensor *g2, cl_mem o3, int s3, GpuTensor *g3, cl_mem xbuf, int ntok)
{
	int nrg1 = g1->rows >> 4;
	int nrg2 = (g2 != NULL) ? (g2->rows >> 4) : 0;
	int nrg3 = (g3 != NULL) ? (g3->rows >> 4) : 0;
	int ntot = nrg1 + nrg2 + nrg3;
	int nblk = g1->cols >> 6;
	int nsb = (g1->cols + 127) >> 7;
	cl_mem b2 = (g2 != NULL) ? g2->buf : buf_dummy;
	cl_mem b3 = (g3 != NULL) ? g3->buf : buf_dummy;
	cl_mem out2 = (g2 != NULL) ? o2 : buf_dummy;
	cl_mem out3 = (g3 != NULL) ? o3 : buf_dummy;
	cl_int err;

	if(ntok == 1){
		size_t gsz[2] = { (size_t)((ntot + 3) / 4) * 16, 4 };
		size_t lsz[2] = { 16, 4 };
		err  = clSetKernelArg(k_q8_qkv_t1, 0, sizeof(cl_mem), &o1);
		err |= clSetKernelArg(k_q8_qkv_t1, 1, sizeof(cl_mem), &g1->buf);
		err |= clSetKernelArg(k_q8_qkv_t1, 2, sizeof(int), &nrg1);
		err |= clSetKernelArg(k_q8_qkv_t1, 3, sizeof(cl_mem), &out2);
		err |= clSetKernelArg(k_q8_qkv_t1, 4, sizeof(cl_mem), &b2);
		err |= clSetKernelArg(k_q8_qkv_t1, 5, sizeof(int), &nrg2);
		err |= clSetKernelArg(k_q8_qkv_t1, 6, sizeof(cl_mem), &out3);
		err |= clSetKernelArg(k_q8_qkv_t1, 7, sizeof(cl_mem), &b3);
		err |= clSetKernelArg(k_q8_qkv_t1, 8, sizeof(int), &nrg3);
		err |= clSetKernelArg(k_q8_qkv_t1, 9, sizeof(cl_mem), &xbuf);
		err |= clSetKernelArg(k_q8_qkv_t1, 10, sizeof(int), &nblk);
		if(err != CL_SUCCESS) cldie("clSetKernelArg q8_qkv_t1", err);
		err = clEnqueueNDRangeKernel(gpuq, k_q8_qkv_t1, 2, NULL, gsz, lsz, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q8_qkv_t1", err);
	} else if(ntok > 4){
		size_t gsz[3] = { (size_t)((ntot + 3) / 4) * 16, 4, (size_t)((ntok + 7) / 8) };
		size_t lsz[3] = { 16, 4, 1 };
		err  = clSetKernelArg(k_q8_qkv_t8, 0, sizeof(cl_mem), &o1);
		err |= clSetKernelArg(k_q8_qkv_t8, 1, sizeof(int), &s1);
		err |= clSetKernelArg(k_q8_qkv_t8, 2, sizeof(cl_mem), &g1->buf);
		err |= clSetKernelArg(k_q8_qkv_t8, 3, sizeof(int), &nrg1);
		err |= clSetKernelArg(k_q8_qkv_t8, 4, sizeof(cl_mem), &out2);
		err |= clSetKernelArg(k_q8_qkv_t8, 5, sizeof(int), &s2);
		err |= clSetKernelArg(k_q8_qkv_t8, 6, sizeof(cl_mem), &b2);
		err |= clSetKernelArg(k_q8_qkv_t8, 7, sizeof(int), &nrg2);
		err |= clSetKernelArg(k_q8_qkv_t8, 8, sizeof(cl_mem), &out3);
		err |= clSetKernelArg(k_q8_qkv_t8, 9, sizeof(int), &s3);
		err |= clSetKernelArg(k_q8_qkv_t8, 10, sizeof(cl_mem), &b3);
		err |= clSetKernelArg(k_q8_qkv_t8, 11, sizeof(int), &nrg3);
		err |= clSetKernelArg(k_q8_qkv_t8, 12, sizeof(cl_mem), &xbuf);
		err |= clSetKernelArg(k_q8_qkv_t8, 13, sizeof(int), &nblk);
		err |= clSetKernelArg(k_q8_qkv_t8, 14, sizeof(int), &nsb);
		err |= clSetKernelArg(k_q8_qkv_t8, 15, sizeof(int), &ntok);
		if(err != CL_SUCCESS) cldie("clSetKernelArg q8_qkv_t8", err);
		err = clEnqueueNDRangeKernel(gpuq, k_q8_qkv_t8, 3, NULL, gsz, lsz, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q8_qkv_t8", err);
	} else {
		size_t gsz[3] = { (size_t)((ntot + 3) / 4) * 16, 4, (size_t)((ntok + 3) / 4) };
		size_t lsz[3] = { 16, 4, 1 };
		err  = clSetKernelArg(k_q8_qkv_tn, 0, sizeof(cl_mem), &o1);
		err |= clSetKernelArg(k_q8_qkv_tn, 1, sizeof(int), &s1);
		err |= clSetKernelArg(k_q8_qkv_tn, 2, sizeof(cl_mem), &g1->buf);
		err |= clSetKernelArg(k_q8_qkv_tn, 3, sizeof(int), &nrg1);
		err |= clSetKernelArg(k_q8_qkv_tn, 4, sizeof(cl_mem), &out2);
		err |= clSetKernelArg(k_q8_qkv_tn, 5, sizeof(int), &s2);
		err |= clSetKernelArg(k_q8_qkv_tn, 6, sizeof(cl_mem), &b2);
		err |= clSetKernelArg(k_q8_qkv_tn, 7, sizeof(int), &nrg2);
		err |= clSetKernelArg(k_q8_qkv_tn, 8, sizeof(cl_mem), &out3);
		err |= clSetKernelArg(k_q8_qkv_tn, 9, sizeof(int), &s3);
		err |= clSetKernelArg(k_q8_qkv_tn, 10, sizeof(cl_mem), &b3);
		err |= clSetKernelArg(k_q8_qkv_tn, 11, sizeof(int), &nrg3);
		err |= clSetKernelArg(k_q8_qkv_tn, 12, sizeof(cl_mem), &xbuf);
		err |= clSetKernelArg(k_q8_qkv_tn, 13, sizeof(int), &nblk);
		err |= clSetKernelArg(k_q8_qkv_tn, 14, sizeof(int), &nsb);
		err |= clSetKernelArg(k_q8_qkv_tn, 15, sizeof(int), &ntok);
		if(err != CL_SUCCESS) cldie("clSetKernelArg q8_qkv_tn", err);
		err = clEnqueueNDRangeKernel(gpuq, k_q8_qkv_tn, 3, NULL, gsz, lsz, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel q8_qkv_tn", err);
	}
}

static void
ensurepinnedo(size_t need)
{
	cl_int err;
	if(need <= pinned_ocap)
		return;
	if(pinned_optr != NULL){
		clEnqueueUnmapMemObject(gpuq, pinned_obuf, pinned_optr, 0, NULL, NULL);
		clFinish(gpuq);
		clReleaseMemObject(pinned_obuf);
		pinned_optr = NULL;
		pinned_obuf = NULL;
	}
	pinned_obuf = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, need, NULL, &err);
	if(err != CL_SUCCESS) cldie("ensurepinnedo clCreateBuffer", err);
	pinned_optr = (float*)clEnqueueMapBuffer(gpuq, pinned_obuf, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, need, 0, NULL, NULL, &err);
	if(err != CL_SUCCESS) cldie("ensurepinnedo clEnqueueMapBuffer", err);
	pinned_ocap = need;
}

static void
readout(float *dst, long long dststride, cl_mem devbuf, int rows, int ntok, cl_bool blocking)
{
	size_t bytes = (size_t)ntok * (size_t)rows * sizeof(float);
	cl_int err;

	if(ntok == 1 || dststride == (long long)rows){
		if(bytes >= 65536){
			ensurepinnedo(bytes);
			err = clEnqueueReadBuffer(gpuq, devbuf, CL_TRUE, 0, bytes, pinned_optr, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("readout pinned clEnqueueReadBuffer", err);
			memcpy(dst, pinned_optr, bytes);
		} else {
			err = clEnqueueReadBuffer(gpuq, devbuf, blocking, 0, bytes, dst, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("readout clEnqueueReadBuffer", err);
		}
	} else {
		int t;
		ensurepinnedo(bytes);
		err = clEnqueueReadBuffer(gpuq, devbuf, CL_TRUE, 0, bytes, pinned_optr, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("readout clEnqueueReadBuffer scatter", err);
		for(t = 0; t < ntok; t++)
			memcpy(dst + (size_t)t * (size_t)dststride, pinned_optr + (size_t)t * (size_t)rows, (size_t)rows * sizeof(float));
	}
}

void
gpugemv1(float *out, long long outstride, int gpuid, void *xq8, int xq8stride, int ntok)
{
	GpuTensor *gt = &gputensors[gpuid - 1];
	size_t obytes = (size_t)ntok * (size_t)gt->rows * sizeof(float);

	ensuredevbuf(&scratch_o1, &scratch_o1_cap, obytes, CL_MEM_WRITE_ONLY);
	uploadx(xq8, xq8stride, gt->cols, ntok);
	enqueuegemm(scratch_o1, gt->rows, gt, scratch_x, ntok, 0, gt->rows);
	readout(out, outstride, scratch_o1, gt->rows, ntok, CL_TRUE);
}

void
gpugemv2(float *o1, long long s1, int id1, float *o2, long long s2, int id2, void *xq8, int xq8stride, int ntok)
{
	GpuTensor *g1 = &gputensors[id1 - 1];
	GpuTensor *g2 = &gputensors[id2 - 1];

	ensuredevbuf(&scratch_o1, &scratch_o1_cap, (size_t)ntok * (size_t)g1->rows * sizeof(float), CL_MEM_WRITE_ONLY);
	ensuredevbuf(&scratch_o2, &scratch_o2_cap, (size_t)ntok * (size_t)g2->rows * sizeof(float), CL_MEM_WRITE_ONLY);
	uploadx(xq8, xq8stride, g1->cols, ntok);
	enqueuegemm(scratch_o1, g1->rows, g1, scratch_x, ntok, 0, g1->rows);
	enqueuegemm(scratch_o2, g2->rows, g2, scratch_x, ntok, 0, g2->rows);
	readout(o1, s1, scratch_o1, g1->rows, ntok, CL_FALSE);
	readout(o2, s2, scratch_o2, g2->rows, ntok, CL_TRUE);
}

void
gpugemv3(float *o1, long long s1, int id1, float *o2, long long s2, int id2, float *o3, long long s3, int id3, void *xq8, int xq8stride, int ntok)
{
	GpuTensor *g1 = &gputensors[id1 - 1];
	GpuTensor *g2 = &gputensors[id2 - 1];
	GpuTensor *g3 = &gputensors[id3 - 1];

	ensuredevbuf(&scratch_o1, &scratch_o1_cap, (size_t)ntok * (size_t)g1->rows * sizeof(float), CL_MEM_WRITE_ONLY);
	ensuredevbuf(&scratch_o2, &scratch_o2_cap, (size_t)ntok * (size_t)g2->rows * sizeof(float), CL_MEM_WRITE_ONLY);
	ensuredevbuf(&scratch_o3, &scratch_o3_cap, (size_t)ntok * (size_t)g3->rows * sizeof(float), CL_MEM_WRITE_ONLY);
	uploadx(xq8, xq8stride, g1->cols, ntok);
	enqueuegemm(scratch_o1, g1->rows, g1, scratch_x, ntok, 0, g1->rows);
	enqueuegemm(scratch_o2, g2->rows, g2, scratch_x, ntok, 0, g2->rows);
	enqueuegemm(scratch_o3, g3->rows, g3, scratch_x, ntok, 0, g3->rows);
	readout(o1, s1, scratch_o1, g1->rows, ntok, CL_FALSE);
	readout(o2, s2, scratch_o2, g2->rows, ntok, CL_FALSE);
	readout(o3, s3, scratch_o3, g3->rows, ntok, CL_TRUE);
}

void
gpusharedstart(int idw1, int idw3, int idw2, void *xq8, int xq8stride, int ntok)
{
	GpuTensor *gw1 = &gputensors[idw1 - 1];
	GpuTensor *gw3 = &gputensors[idw3 - 1];
	GpuTensor *gw2 = &gputensors[idw2 - 1];
	int sdim = gw1->rows;
	int nsb = (sdim + 127) >> 7;
	size_t hbbytes = (size_t)ntok * (size_t)sdim * sizeof(float);
	size_t hbq8bytes = (size_t)ntok * (size_t)nsb * V3XACTSZ;
	size_t outbytes = (size_t)ntok * (size_t)gw2->rows * sizeof(float);
	size_t gsz[2] = { (size_t)nsb * 32, (size_t)ntok };
	size_t lsz[2] = { 32, 1 };
	cl_int err;

	ensuredevbuf(&scratch_hb1, &scratch_hb1_cap, hbbytes, CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_hb3, &scratch_hb3_cap, hbbytes, CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_hbq8, &scratch_hbq8_cap, hbq8bytes, CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_sh_out, &scratch_sh_out_cap, outbytes, CL_MEM_WRITE_ONLY);

	uploadx(xq8, xq8stride, gw1->cols, ntok);
	enqueuegemm(scratch_hb1, sdim, gw1, scratch_x, ntok, 0, sdim);
	enqueuegemm(scratch_hb3, sdim, gw3, scratch_x, ntok, 0, sdim);

	err  = clSetKernelArg(k_swiglu_quant, 0, sizeof(cl_mem), &scratch_hbq8);
	err |= clSetKernelArg(k_swiglu_quant, 1, sizeof(cl_mem), &scratch_hb1);
	err |= clSetKernelArg(k_swiglu_quant, 2, sizeof(cl_mem), &scratch_hb3);
	err |= clSetKernelArg(k_swiglu_quant, 3, sizeof(int), &sdim);
	if(err != CL_SUCCESS) cldie("clSetKernelArg swiglu_rht32_quant", err);
	err = clEnqueueNDRangeKernel(gpuq, k_swiglu_quant, 2, NULL, gsz, lsz, 0, NULL, NULL);
	if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel swiglu_rht32_quant", err);

	enqueuegemm(scratch_sh_out, gw2->rows, gw2, scratch_hbq8, ntok, 0, gw2->rows);
	clFlush(gpuq);
}

void
gpusharedfinish(float *out, int dmodel, int ntok)
{
	size_t bytes = (size_t)ntok * (size_t)dmodel * sizeof(float);
	cl_int err;

	err = clEnqueueReadBuffer(gpuq, scratch_sh_out, CL_TRUE, 0, bytes, out, 0, NULL, NULL);
	if(err != CL_SUCCESS)
		cldie("gpusharedfinish clEnqueueReadBuffer", err);
}

void
gpucls(float *logits, int nvocab, int gpuid, void *xq8, int xq8stride, int ntok, int r0a, int r1a, int r0b, int r1b)
{
	GpuTensor *gt = &gputensors[gpuid - 1];
	int na = r1a - r0a;
	int nb = r1b - r0b;

	uploadx(xq8, xq8stride, gt->cols, ntok);
	if(na > 0){
		ensuredevbuf(&scratch_o1, &scratch_o1_cap, (size_t)ntok * (size_t)na * sizeof(float), CL_MEM_WRITE_ONLY);
		enqueuegemm(scratch_o1, na, gt, scratch_x, ntok, r0a, r1a);
	}
	if(nb > 0){
		ensuredevbuf(&scratch_o2, &scratch_o2_cap, (size_t)ntok * (size_t)nb * sizeof(float), CL_MEM_WRITE_ONLY);
		enqueuegemm(scratch_o2, nb, gt, scratch_x, ntok, r0b, r1b);
	}
	if(na > 0 && nb > 0){
		readout(logits + r0a, nvocab, scratch_o1, na, ntok, CL_FALSE);
		readout(logits + r0b, nvocab, scratch_o2, nb, ntok, CL_TRUE);
	} else if(na > 0){
		readout(logits + r0a, nvocab, scratch_o1, na, ntok, CL_TRUE);
	} else if(nb > 0){
		readout(logits + r0b, nvocab, scratch_o2, nb, ntok, CL_TRUE);
	}
}

int
gpuuploadf32(float *src, long long nfloats)
{
	cl_int err;
	GpuTensor *gt;
	size_t bytes;

	if(!gpuenabled || src == NULL || nfloats <= 0 || ngputensors >= MAXGPUTENSORS)
		return 0;
	bytes = (size_t)nfloats * sizeof(float);
	gt = &gputensors[ngputensors];
	memset(gt, 0, sizeof(*gt));
	gt->kind = 0;
	gt->rows = (int)nfloats;
	gt->cols = 1;
	gt->buf = clCreateBuffer(gpuctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, src, &err);
	if(err != CL_SUCCESS)
		cldie("gpuuploadf32 clCreateBuffer failed", err);
	gpuvrambytes += (long long)bytes;
	ngputensors++;
	return ngputensors;
}

static void
zero_dev_buf(cl_mem buf, size_t bytes)
{
	cl_uint z = 0;
	cl_int err;

	if(buf == NULL || bytes == 0)
		return;
	err = clEnqueueFillBuffer(gpuq, buf, &z, sizeof(z), 0, bytes, 0, NULL, NULL);
	if(err != CL_SUCCESS)
		cldie("zero_dev_buf clEnqueueFillBuffer", err);
}

int
gpusessioninit(int nfull, int nkvheads, int maxseq, int dhead, int nlinear, int nvheads, int dk, int dv, int convdim, int K, int mtp_nlayers, int has_bak)
{
	GpuSession *gs = NULL;
	int i, sid = 0;
	cl_int err;

	if(!gpuenabled)
		return 0;
	for(i = 0; i < MAXGPUSESSIONS; i++){
		if(!gpusessions[i].used){
			gs = &gpusessions[i];
			sid = i + 1;
			break;
		}
	}
	if(gs == NULL)
		cldie("gpusessioninit: too many sessions", -1);

	memset(gs, 0, sizeof(*gs));
	gs->used = 1;
	gs->nfull = nfull;
	gs->nkvheads = nkvheads;
	gs->maxseq = maxseq;
	gs->dhead = dhead;
	gs->nlinear = nlinear;
	gs->nvheads = nvheads;
	gs->dk = dk;
	gs->dv = dv;
	gs->convdim = convdim;
	gs->K = K;
	gs->mtp_nlayers = mtp_nlayers;
	gs->has_bak = has_bak;

	if(nfull > 0){
		size_t kvsz = (size_t)nfull * (size_t)nkvheads * (size_t)maxseq * (size_t)dhead * sizeof(uint16_t);
		gs->kcache = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, kvsz, NULL, &err);
		if(err != CL_SUCCESS) cldie("gpusessioninit kcache", err);
		gs->vcache = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, kvsz, NULL, &err);
		if(err != CL_SUCCESS) cldie("gpusessioninit vcache", err);
		gs->vrambytes += (long long)(2 * kvsz);
		gpuvrambytes += (long long)(2 * kvsz);
	}
	if(mtp_nlayers > 0){
		size_t mkvsz = (size_t)mtp_nlayers * (size_t)nkvheads * (size_t)maxseq * (size_t)dhead * sizeof(uint16_t);
		gs->mtp_kcache = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, mkvsz, NULL, &err);
		if(err != CL_SUCCESS) cldie("gpusessioninit mtp_kcache", err);
		gs->mtp_vcache = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, mkvsz, NULL, &err);
		if(err != CL_SUCCESS) cldie("gpusessioninit mtp_vcache", err);
		gs->vrambytes += (long long)(2 * mkvsz);
		gpuvrambytes += (long long)(2 * mkvsz);
	}
	if(nlinear > 0){
		gs->statesz = (size_t)nlinear * (size_t)nvheads * (size_t)dk * (size_t)dv * sizeof(float);
		gs->convsz = (size_t)nlinear * (size_t)convdim * (size_t)(K - 1) * sizeof(float);
		gs->gdn_state = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, gs->statesz, NULL, &err);
		if(err != CL_SUCCESS) cldie("gpusessioninit gdn_state", err);
		gs->gdn_conv = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, gs->convsz, NULL, &err);
		if(err != CL_SUCCESS) cldie("gpusessioninit gdn_conv", err);
		zero_dev_buf(gs->gdn_state, gs->statesz);
		zero_dev_buf(gs->gdn_conv, gs->convsz);
		gs->vrambytes += (long long)(gs->statesz + gs->convsz);
		gpuvrambytes += (long long)(gs->statesz + gs->convsz);
		if(has_bak){
			size_t bssz = (size_t)MTP_MAX_DRAFT_GPU * gs->statesz;
			size_t bcsz = (size_t)MTP_MAX_DRAFT_GPU * gs->convsz;
			size_t oldcap = gdnstatebakcap + gdnconvbakcap;
			ensuredevbuf(&gdnstatebak, &gdnstatebakcap, bssz, CL_MEM_READ_WRITE);
			ensuredevbuf(&gdnconvbak, &gdnconvbakcap, bcsz, CL_MEM_READ_WRITE);
			gpuvrambytes += (long long)((gdnstatebakcap + gdnconvbakcap) - oldcap);
		}
	}
	clFinish(gpuq);
	return sid;
}

void
gpusessionreset(int sessid)
{
	GpuSession *gs;

	if(!gpuenabled || sessid <= 0)
		return;
	gs = &gpusessions[sessid - 1];
	zero_dev_buf(gs->gdn_state, gs->statesz);
	zero_dev_buf(gs->gdn_conv, gs->convsz);
	clFinish(gpuq);
}

void
gpusessionfree(int sessid)
{
	GpuSession *gs;

	if(!gpuenabled || sessid <= 0)
		return;
	assert(sessid <= MAXGPUSESSIONS);
	gs = &gpusessions[sessid - 1];
	if(!gs->used)
		return;
	if(gs->kcache) clReleaseMemObject(gs->kcache);
	if(gs->vcache) clReleaseMemObject(gs->vcache);
	if(gs->mtp_kcache) clReleaseMemObject(gs->mtp_kcache);
	if(gs->mtp_vcache) clReleaseMemObject(gs->mtp_vcache);
	if(gs->gdn_state) clReleaseMemObject(gs->gdn_state);
	if(gs->gdn_conv) clReleaseMemObject(gs->gdn_conv);
	gpuvrambytes -= gs->vrambytes;
	memset(gs, 0, sizeof(*gs));
}

void
gpusnapsave(int sessid, float *gdnstate, long long statesz, float *gdnconv, long long convsz)
{
	GpuSession *gs;
	cl_int err;

	if(!gpuenabled || sessid <= 0)
		return;
	gs = &gpusessions[sessid - 1];
	if(gdnstate != NULL && gs->gdn_state != NULL && statesz > 0){
		err = clEnqueueReadBuffer(gpuq, gs->gdn_state, CL_TRUE, 0, (size_t)statesz, gdnstate, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("gpusnapsave gdn_state", err);
	}
	if(gdnconv != NULL && gs->gdn_conv != NULL && convsz > 0){
		err = clEnqueueReadBuffer(gpuq, gs->gdn_conv, CL_TRUE, 0, (size_t)convsz, gdnconv, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("gpusnapsave gdn_conv", err);
	}
}

void
gpusnaprestore(int sessid, float *gdnstate, long long statesz, float *gdnconv, long long convsz)
{
	GpuSession *gs;
	cl_int err;

	if(!gpuenabled || sessid <= 0)
		return;
	gs = &gpusessions[sessid - 1];
	if(gdnstate != NULL && gs->gdn_state != NULL && statesz > 0){
		err = clEnqueueWriteBuffer(gpuq, gs->gdn_state, CL_TRUE, 0, (size_t)statesz, gdnstate, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("gpusnaprestore gdn_state", err);
	}
	if(gdnconv != NULL && gs->gdn_conv != NULL && convsz > 0){
		err = clEnqueueWriteBuffer(gpuq, gs->gdn_conv, CL_TRUE, 0, (size_t)convsz, gdnconv, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("gpusnaprestore gdn_conv", err);
	}
}

void
gpugdnrollback(int sessid, int slot)
{
	GpuSession *gs;
	cl_int err;

	if(!gpuenabled || sessid <= 0)
		return;
	assert(sessid <= MAXGPUSESSIONS);
	assert(slot >= 0 && slot < MTP_MAX_DRAFT_GPU);
	gs = &gpusessions[sessid - 1];
	if(gs->has_bak && gdnstatebak != NULL && gs->statesz > 0){
		err = clEnqueueCopyBuffer(gpuq, gdnstatebak, gs->gdn_state, (size_t)slot * gs->statesz, 0, gs->statesz, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("gpugdnrollback gdn_state", err);
	}
	if(gs->has_bak && gdnconvbak != NULL && gs->convsz > 0){
		err = clEnqueueCopyBuffer(gpuq, gdnconvbak, gs->gdn_conv, (size_t)slot * gs->convsz, 0, gs->convsz, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("gpugdnrollback gdn_conv", err);
	}
}

static void
kvslicecopy(cl_mem kbuf, cl_mem vbuf, uint16_t *kvpacked, int nlayers, int nkvheads, int maxseq, int dhead, int npos, int tohost)
{
	size_t stride, span, off, hoff;
	int i, n;
	cl_int err;

	if(kbuf == NULL || vbuf == NULL || kvpacked == NULL || nlayers <= 0 || npos <= 0)
		return;
	assert(npos <= maxseq);
	stride = (size_t)maxseq * (size_t)dhead * sizeof(uint16_t);
	span = (size_t)npos * (size_t)dhead * sizeof(uint16_t);
	n = nlayers * nkvheads;
	for(i = 0; i < n; i++){
		off = (size_t)i * stride;
		hoff = (size_t)(2 * i) * span;
		if(tohost){
			err = clEnqueueReadBuffer(gpuq, kbuf, CL_FALSE, off, span, (unsigned char *)kvpacked + hoff, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("kvslicecopy k read failed", err);
			err = clEnqueueReadBuffer(gpuq, vbuf, CL_FALSE, off, span, (unsigned char *)kvpacked + hoff + span, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("kvslicecopy v read failed", err);
		} else {
			err = clEnqueueWriteBuffer(gpuq, kbuf, CL_FALSE, off, span, (const unsigned char *)kvpacked + hoff, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("kvslicecopy k write failed", err);
			err = clEnqueueWriteBuffer(gpuq, vbuf, CL_FALSE, off, span, (const unsigned char *)kvpacked + hoff + span, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("kvslicecopy v write failed", err);
		}
	}
}

void
gpusnapkvsave(int sessid, uint16_t *kvpacked, uint16_t *mtpkvpacked, int npos, int mtp_npos)
{
	GpuSession *gs;

	if(!gpuenabled || sessid <= 0 || npos <= 0)
		return;
	assert(sessid <= MAXGPUSESSIONS);
	gs = &gpusessions[sessid - 1];
	kvslicecopy(gs->kcache, gs->vcache, kvpacked, gs->nfull, gs->nkvheads, gs->maxseq, gs->dhead, npos, 1);
	if(mtp_npos > 0)
		kvslicecopy(gs->mtp_kcache, gs->mtp_vcache, mtpkvpacked, gs->mtp_nlayers, gs->nkvheads, gs->maxseq, gs->dhead, mtp_npos, 1);
	clFinish(gpuq);
}

void
gpusnapkvrestore(int sessid, uint16_t *kvpacked, uint16_t *mtpkvpacked, int npos, int mtp_npos)
{
	GpuSession *gs;

	if(!gpuenabled || sessid <= 0 || npos <= 0)
		return;
	assert(sessid <= MAXGPUSESSIONS);
	gs = &gpusessions[sessid - 1];
	kvslicecopy(gs->kcache, gs->vcache, kvpacked, gs->nfull, gs->nkvheads, gs->maxseq, gs->dhead, npos, 0);
	if(mtp_npos > 0)
		kvslicecopy(gs->mtp_kcache, gs->mtp_vcache, mtpkvpacked, gs->mtp_nlayers, gs->nkvheads, gs->maxseq, gs->dhead, mtp_npos, 0);
	clFinish(gpuq);
}

static cl_mem
gpubuf(int id)
{
	return (id > 0) ? gputensors[id - 1].buf : buf_dummy;
}

static void
enq_rmsnorm_quant(cl_mem out_f32, cl_mem out_q8, cl_mem inbuf, int id_w, int dim, float eps, int ntok, int write_f32, int write_q8)
{
	cl_mem wbuf = gpubuf(id_w);
	size_t gsz[2] = { 256, (size_t)ntok };
	size_t lsz[2] = { 256, 1 };
	cl_int err;

	err  = clSetKernelArg(k_rmsnorm_quant, 0, sizeof(cl_mem), &out_f32);
	err |= clSetKernelArg(k_rmsnorm_quant, 1, sizeof(cl_mem), &out_q8);
	err |= clSetKernelArg(k_rmsnorm_quant, 2, sizeof(cl_mem), &inbuf);
	err |= clSetKernelArg(k_rmsnorm_quant, 3, sizeof(cl_mem), &wbuf);
	err |= clSetKernelArg(k_rmsnorm_quant, 4, sizeof(int), &dim);
	err |= clSetKernelArg(k_rmsnorm_quant, 5, sizeof(float), &eps);
	err |= clSetKernelArg(k_rmsnorm_quant, 6, sizeof(int), &write_f32);
	err |= clSetKernelArg(k_rmsnorm_quant, 7, sizeof(int), &write_q8);
	if(err != CL_SUCCESS) cldie("clSetKernelArg rmsnorm_quant", err);
	err = clEnqueueNDRangeKernel(gpuq, k_rmsnorm_quant, 2, NULL, gsz, lsz, 0, NULL, NULL);
	if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel rmsnorm_quant", err);
}

static void
enq_quant_v3(cl_mem dst_q8, cl_mem src_f32, int cols, int ntok)
{
	int nsb = (cols + 127) >> 7;
	size_t gsz[2] = { (size_t)nsb * 32, (size_t)ntok };
	size_t lsz[2] = { 32, 1 };
	cl_int err;

	err  = clSetKernelArg(k_quant_v3, 0, sizeof(cl_mem), &dst_q8);
	err |= clSetKernelArg(k_quant_v3, 1, sizeof(cl_mem), &src_f32);
	err |= clSetKernelArg(k_quant_v3, 2, sizeof(int), &cols);
	if(err != CL_SUCCESS) cldie("clSetKernelArg quant_v3", err);
	err = clEnqueueNDRangeKernel(gpuq, k_quant_v3, 2, NULL, gsz, lsz, 0, NULL, NULL);
	if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel quant_v3", err);
}

static void
enq_gemv_f32_ab(cl_mem out_a, cl_mem out_b, int id_wa, int id_wb, cl_mem xbuf, int rows, int cols, int ntok)
{
	cl_mem wabuf = gpubuf(id_wa);
	cl_mem wbbuf = gpubuf(id_wb);
	size_t gsz[2] = { (size_t)(rows * 2) * 32, (size_t)ntok };
	size_t lsz[2] = { 32, 1 };
	cl_int err;

	assert((cols & 3) == 0);
	err  = clSetKernelArg(k_gemv_f32_ab, 0, sizeof(cl_mem), &out_a);
	err |= clSetKernelArg(k_gemv_f32_ab, 1, sizeof(cl_mem), &out_b);
	err |= clSetKernelArg(k_gemv_f32_ab, 2, sizeof(cl_mem), &wabuf);
	err |= clSetKernelArg(k_gemv_f32_ab, 3, sizeof(cl_mem), &wbbuf);
	err |= clSetKernelArg(k_gemv_f32_ab, 4, sizeof(cl_mem), &xbuf);
	err |= clSetKernelArg(k_gemv_f32_ab, 5, sizeof(int), &rows);
	err |= clSetKernelArg(k_gemv_f32_ab, 6, sizeof(int), &cols);
	if(err != CL_SUCCESS) cldie("clSetKernelArg gemvf32ab", err);
	err = clEnqueueNDRangeKernel(gpuq, k_gemv_f32_ab, 2, NULL, gsz, lsz, 0, NULL, NULL);
	if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel gemvf32ab", err);
}

static int
attnspcount(int nseq, int nkvgroups, int ntok)
{
	int nsplits, want;

	nsplits = (nseq + 127) / 128;
	if(nsplits < 1)
		nsplits = 1;
	want = 120 / (nkvgroups * ntok);
	if(want < 1)
		want = 1;
	if(nsplits > want)
		nsplits = want;
	if(nsplits > MAXATTNSPLITS)
		nsplits = MAXATTNSPLITS;
	return nsplits;
}

static void
attncorerun(cl_mem kc, cl_mem vc, int fidx, int nheads, int nkvheads, int dhead,
	int maxseq, int attngate, int startpos, int ntok, cl_event *evout)
{
	int gqa, nwgq, qperkv, nkvgroups, nsplits;
	size_t nparts;
	cl_mem pml, pacc;
	cl_int err;

	assert(dhead == 64 || dhead == 128 || dhead == 256);
	assert(nkvheads > 0 && (nheads % nkvheads) == 0);
	gqa = nheads / nkvheads;
	nwgq = (gqa <= 8) ? gqa : 8;
	qperkv = (gqa + nwgq - 1) / nwgq;
	nkvgroups = nkvheads * qperkv;
	nsplits = attnspcount(startpos + ntok, nkvgroups, ntok);

	if(nsplits > 1){
		nparts = (size_t)ntok * (size_t)nheads * (size_t)nsplits;
		ensuredevbuf(&devattnml, &devattnmlcap, nparts * 2 * sizeof(float), CL_MEM_READ_WRITE);
		ensuredevbuf(&devattnacc, &devattnacccap, nparts * (size_t)dhead * sizeof(float), CL_MEM_READ_WRITE);
		pml = devattnml;
		pacc = devattnacc;
	} else {
		pml = buf_dummy;
		pacc = buf_dummy;
	}

	{
		size_t gsz[3] = { (size_t)nsplits * 32, (size_t)nkvgroups * (size_t)nwgq, (size_t)ntok };
		size_t lsz[3] = { 32, (size_t)nwgq, 1 };

		err  = clSetKernelArg(kattncoresplit, 0, sizeof(cl_mem), &dev_gy);
		err |= clSetKernelArg(kattncoresplit, 1, sizeof(cl_mem), &pml);
		err |= clSetKernelArg(kattncoresplit, 2, sizeof(cl_mem), &pacc);
		err |= clSetKernelArg(kattncoresplit, 3, sizeof(cl_mem), &dev_q);
		err |= clSetKernelArg(kattncoresplit, 4, sizeof(cl_mem), &scratch_o1);
		err |= clSetKernelArg(kattncoresplit, 5, sizeof(cl_mem), &kc);
		err |= clSetKernelArg(kattncoresplit, 6, sizeof(cl_mem), &vc);
		err |= clSetKernelArg(kattncoresplit, 7, sizeof(int), &fidx);
		err |= clSetKernelArg(kattncoresplit, 8, sizeof(int), &nheads);
		err |= clSetKernelArg(kattncoresplit, 9, sizeof(int), &nkvheads);
		err |= clSetKernelArg(kattncoresplit, 10, sizeof(int), &dhead);
		err |= clSetKernelArg(kattncoresplit, 11, sizeof(int), &maxseq);
		err |= clSetKernelArg(kattncoresplit, 12, sizeof(int), &attngate);
		err |= clSetKernelArg(kattncoresplit, 13, sizeof(int), &startpos);
		err |= clSetKernelArg(kattncoresplit, 14, sizeof(int), &nsplits);
		err |= clSetKernelArg(kattncoresplit, 15, sizeof(int), &qperkv);
		if(err != CL_SUCCESS) cldie("clSetKernelArg attncoresplit", err);
		err = clEnqueueNDRangeKernel(gpuq, kattncoresplit, 3, NULL, gsz, lsz, 0, NULL,
			(nsplits == 1) ? evout : NULL);
		if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel attncoresplit", err);
	}

	if(nsplits > 1){
		size_t gsz[3] = { (size_t)dhead, (size_t)nheads, (size_t)ntok };
		size_t lsz[3] = { (size_t)dhead, 1, 1 };

		err  = clSetKernelArg(kattncorereduce, 0, sizeof(cl_mem), &dev_gy);
		err |= clSetKernelArg(kattncorereduce, 1, sizeof(cl_mem), &pml);
		err |= clSetKernelArg(kattncorereduce, 2, sizeof(cl_mem), &pacc);
		err |= clSetKernelArg(kattncorereduce, 3, sizeof(cl_mem), &scratch_o1);
		err |= clSetKernelArg(kattncorereduce, 4, sizeof(int), &nheads);
		err |= clSetKernelArg(kattncorereduce, 5, sizeof(int), &dhead);
		err |= clSetKernelArg(kattncorereduce, 6, sizeof(int), &attngate);
		err |= clSetKernelArg(kattncorereduce, 7, sizeof(int), &nsplits);
		if(err != CL_SUCCESS) cldie("clSetKernelArg attncorereduce", err);
		err = clEnqueueNDRangeKernel(gpuq, kattncorereduce, 3, NULL, gsz, lsz, 0, NULL, evout);
		if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel attncorereduce", err);
	}
}

static void
enq_shared_async(int idw1, int idw3, int idw2, cl_mem xq8buf, int ntok)
{
	GpuTensor *gw1 = &gputensors[idw1 - 1];
	GpuTensor *gw3 = &gputensors[idw3 - 1];
	GpuTensor *gw2 = &gputensors[idw2 - 1];
	int sdim = gw1->rows;
	int nsb = (sdim + 127) >> 7;
	size_t hbbytes = (size_t)ntok * (size_t)sdim * sizeof(float);
	size_t hbq8bytes = (size_t)ntok * (size_t)nsb * V3XACTSZ;
	size_t outbytes = (size_t)ntok * (size_t)gw2->rows * sizeof(float);
	size_t gsz[2] = { (size_t)nsb * 32, (size_t)ntok };
	size_t lsz[2] = { 32, 1 };
	cl_int err;

	ensuredevbuf(&scratch_hb1, &scratch_hb1_cap, hbbytes, CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_hb3, &scratch_hb3_cap, hbbytes, CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_hbq8, &scratch_hbq8_cap, hbq8bytes, CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_sh_out, &scratch_sh_out_cap, outbytes, CL_MEM_WRITE_ONLY);

	enqueuegemm(scratch_hb1, sdim, gw1, xq8buf, ntok, 0, sdim);
	enqueuegemm(scratch_hb3, sdim, gw3, xq8buf, ntok, 0, sdim);

	err  = clSetKernelArg(k_swiglu_quant, 0, sizeof(cl_mem), &scratch_hbq8);
	err |= clSetKernelArg(k_swiglu_quant, 1, sizeof(cl_mem), &scratch_hb1);
	err |= clSetKernelArg(k_swiglu_quant, 2, sizeof(cl_mem), &scratch_hb3);
	err |= clSetKernelArg(k_swiglu_quant, 3, sizeof(int), &sdim);
	if(err != CL_SUCCESS) cldie("clSetKernelArg swiglu_rht32_quant", err);
	err = clEnqueueNDRangeKernel(gpuq, k_swiglu_quant, 2, NULL, gsz, lsz, 0, NULL, NULL);
	if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel swiglu_rht32_quant", err);

	enqueuegemm(scratch_sh_out, gw2->rows, gw2, scratch_hbq8, ntok, 0, gw2->rows);
}

static void
finish_ffn_prep(int id_rmsffn, int id_shw1, int id_shw3, int id_shw2,
	int dmodel, float eps, int ntok, float *xb_out, void *xbq8_out, int xbq8_stride)
{
	int nsb = (dmodel + 127) >> 7;
	size_t xbbytes = (size_t)ntok * (size_t)dmodel * sizeof(float);
	size_t q8row = (size_t)nsb * V3XACTSZ;
	size_t q8tot = (size_t)ntok * q8row;
	cl_event ev_read = NULL;
	cl_int err;

	ensuredevbuf(&dev_xb, &dev_xb_cap, xbbytes, CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_x, &scratch_x_cap, q8tot, CL_MEM_READ_WRITE);

	enq_rmsnorm_quant(dev_xb, scratch_x, dev_x, id_rmsffn, dmodel, eps, ntok, 1, 1);

	err = clEnqueueReadBuffer(gpuq, dev_xb, CL_FALSE, 0, xbbytes, xb_out, 0, NULL, NULL);
	if(err != CL_SUCCESS) cldie("finish_ffn_prep read xb", err);
	if(ntok == 1 || (size_t)xbq8_stride == q8row){
		err = clEnqueueReadBuffer(gpuq, scratch_x, CL_FALSE, 0, q8tot, xbq8_out, 0, NULL, &ev_read);
		if(err != CL_SUCCESS) cldie("finish_ffn_prep read xbq8", err);
	} else {
		ensurehostx(q8tot);
		err = clEnqueueReadBuffer(gpuq, scratch_x, CL_FALSE, 0, q8tot, host_xbuf, 0, NULL, &ev_read);
		if(err != CL_SUCCESS) cldie("finish_ffn_prep read xbq8 bounce", err);
	}
	/* Flush readback batch before enqueuing shared_expert so ev_read completes immediately. */
	clFlush(gpuq);

	if(id_shw1 > 0 && id_shw3 > 0 && id_shw2 > 0){
		enq_shared_async(id_shw1, id_shw3, id_shw2, scratch_x, ntok);
		clFlush(gpuq);
	}
	clWaitForEvents(1, &ev_read);
	clReleaseEvent(ev_read);

	if(ntok > 1 && (size_t)xbq8_stride != q8row){
		int t;
		for(t = 0; t < ntok; t++)
			memcpy((unsigned char*)xbq8_out + (size_t)t * (size_t)xbq8_stride, host_xbuf + (size_t)t * q8row, q8row);
	}
}

void
gpuxupload(float *x, int dmodel, int ntok)
{
	size_t bytes = (size_t)ntok * (size_t)dmodel * sizeof(float);
	cl_int err;

	ensuredevbuf(&dev_x, &dev_x_cap, bytes, CL_MEM_READ_WRITE);
	err = clEnqueueWriteBuffer(gpuq, dev_x, CL_TRUE, 0, bytes, x, 0, NULL, NULL);
	if(err != CL_SUCCESS) cldie("gpuxupload", err);
}

void
gpugdnlayer(int sessid, int lidx, int id_rmsatt, int id_qkv, int id_z, int id_a, int id_b,
	int id_convw, int id_dtbias, int id_alog, int id_linnorm, int id_outproj,
	int id_rmsffn, int id_shw1, int id_shw3, int id_shw2,
	int dmodel, int convdim, int valdim, int nvheads, int dk, int dv, int K,
	float eps, int ntok, int verify, float *xb_out, void *xbq8_out, int xbq8_stride)
{
	GpuSession *gs = &gpusessions[sessid - 1];
	int nsb_d = (dmodel + 127) >> 7;
	int nsb_v = (valdim + 127) >> 7;
	cl_int err;

	ensuredevbuf(&dev_xb, &dev_xb_cap, (size_t)ntok * (size_t)dmodel * sizeof(float), CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_x, &scratch_x_cap, (size_t)ntok * (size_t)nsb_d * V3XACTSZ, CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_o1, &scratch_o1_cap, (size_t)ntok * (size_t)convdim * sizeof(float), CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_o2, &scratch_o2_cap, (size_t)ntok * (size_t)valdim * sizeof(float), CL_MEM_READ_WRITE);
	ensuredevbuf(&dev_ga, &dev_ga_cap, (size_t)ntok * (size_t)nvheads * sizeof(float), CL_MEM_READ_WRITE);
	ensuredevbuf(&dev_gb, &dev_gb_cap, (size_t)ntok * (size_t)nvheads * sizeof(float), CL_MEM_READ_WRITE);
	ensuredevbuf(&dev_gy, &dev_gy_cap, (size_t)ntok * (size_t)valdim * sizeof(float), CL_MEM_READ_WRITE);
	ensuredevbuf(&dev_yq8, &dev_yq8_cap, (size_t)ntok * (size_t)nsb_v * V3XACTSZ, CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_o3, &scratch_o3_cap, (size_t)ntok * (size_t)dmodel * sizeof(float), CL_MEM_READ_WRITE);

	enq_rmsnorm_quant(dev_xb, scratch_x, dev_x, id_rmsatt, dmodel, eps, ntok, 1, 1);

	enqueuegemm_qkv(scratch_o1, convdim, &gputensors[id_qkv - 1],
		scratch_o2, valdim, &gputensors[id_z - 1],
		buf_dummy, 0, NULL, scratch_x, ntok);
	enq_gemv_f32_ab(dev_ga, dev_gb, id_a, id_b, dev_xb, nvheads, dmodel, ntok);

	assert(!verify || ntok - 1 <= MTP_MAX_DRAFT_GPU);
	{
		cl_mem cwbuf = gpubuf(id_convw);
		cl_mem cbak = (gs->has_bak && gdnconvbak != NULL) ? gdnconvbak : buf_dummy;
		cl_ulong lidx_off = (cl_ulong)lidx * (cl_ulong)convdim * (cl_ulong)(K - 1);
		cl_ulong tot_conv = (cl_ulong)gs->nlinear * (cl_ulong)convdim * (cl_ulong)(K - 1);
		int vflag = (verify && gs->has_bak && gdnconvbak != NULL) ? 1 : 0;
		size_t gsz = ((size_t)convdim + 255) & ~255UL;
		size_t lsz = 256;

		err  = clSetKernelArg(k_gdn_conv1d, 0, sizeof(cl_mem), &scratch_o1);
		err |= clSetKernelArg(k_gdn_conv1d, 1, sizeof(cl_mem), &gs->gdn_conv);
		err |= clSetKernelArg(k_gdn_conv1d, 2, sizeof(cl_mem), &cwbuf);
		err |= clSetKernelArg(k_gdn_conv1d, 3, sizeof(cl_mem), &cbak);
		err |= clSetKernelArg(k_gdn_conv1d, 4, sizeof(cl_ulong), &lidx_off);
		err |= clSetKernelArg(k_gdn_conv1d, 5, sizeof(cl_ulong), &tot_conv);
		err |= clSetKernelArg(k_gdn_conv1d, 6, sizeof(int), &convdim);
		err |= clSetKernelArg(k_gdn_conv1d, 7, sizeof(int), &K);
		err |= clSetKernelArg(k_gdn_conv1d, 8, sizeof(int), &ntok);
		err |= clSetKernelArg(k_gdn_conv1d, 9, sizeof(int), &vflag);
		if(err != CL_SUCCESS) cldie("clSetKernelArg gdn_conv1d", err);
		err = clEnqueueNDRangeKernel(gpuq, k_gdn_conv1d, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel gdn_conv1d", err);
	}

	assert(dk <= 128 && (dk & 15) == 0);
	{
		cl_mem sbak = (gs->has_bak && gdnstatebak != NULL) ? gdnstatebak : buf_dummy;
		cl_mem dtbuf = gpubuf(id_dtbias);
		cl_mem albuf = gpubuf(id_alog);
		cl_mem lnbuf = gpubuf(id_linnorm);
		int vflag = (verify && gs->has_bak && gdnstatebak != NULL) ? 1 : 0;
		size_t gsz[2] = { (size_t)dv, (size_t)nvheads };
		size_t lsz[2] = { 16, 1 };

		err  = clSetKernelArg(k_gdn_rec_panel, 0, sizeof(cl_mem), &gs->gdn_state);
		err |= clSetKernelArg(k_gdn_rec_panel, 1, sizeof(cl_mem), &sbak);
		err |= clSetKernelArg(k_gdn_rec_panel, 2, sizeof(cl_mem), &scratch_o1);
		err |= clSetKernelArg(k_gdn_rec_panel, 3, sizeof(cl_mem), &dev_ga);
		err |= clSetKernelArg(k_gdn_rec_panel, 4, sizeof(cl_mem), &dev_gb);
		err |= clSetKernelArg(k_gdn_rec_panel, 5, sizeof(cl_mem), &dtbuf);
		err |= clSetKernelArg(k_gdn_rec_panel, 6, sizeof(cl_mem), &albuf);
		err |= clSetKernelArg(k_gdn_rec_panel, 7, sizeof(cl_mem), &dev_gy);
		err |= clSetKernelArg(k_gdn_rec_panel, 8, sizeof(int), &lidx);
		err |= clSetKernelArg(k_gdn_rec_panel, 9, sizeof(int), &gs->nlinear);
		err |= clSetKernelArg(k_gdn_rec_panel, 10, sizeof(int), &convdim);
		err |= clSetKernelArg(k_gdn_rec_panel, 11, sizeof(int), &valdim);
		err |= clSetKernelArg(k_gdn_rec_panel, 12, sizeof(int), &nvheads);
		err |= clSetKernelArg(k_gdn_rec_panel, 13, sizeof(int), &dk);
		err |= clSetKernelArg(k_gdn_rec_panel, 14, sizeof(int), &dv);
		err |= clSetKernelArg(k_gdn_rec_panel, 15, sizeof(int), &ntok);
		err |= clSetKernelArg(k_gdn_rec_panel, 16, sizeof(int), &vflag);
		if(err != CL_SUCCESS) cldie("clSetKernelArg gdn_rec_panel", err);
		err = clEnqueueNDRangeKernel(gpuq, k_gdn_rec_panel, 2, NULL, gsz, lsz, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel gdn_rec_panel", err);

		{
			size_t ngsz[2] = { (size_t)nvheads * 32, (size_t)ntok };
			size_t nlsz[2] = { 32, 1 };
			err  = clSetKernelArg(k_gdn_gated_norm_quant, 0, sizeof(cl_mem), &dev_yq8);
			err |= clSetKernelArg(k_gdn_gated_norm_quant, 1, sizeof(cl_mem), &dev_gy);
			err |= clSetKernelArg(k_gdn_gated_norm_quant, 2, sizeof(cl_mem), &scratch_o2);
			err |= clSetKernelArg(k_gdn_gated_norm_quant, 3, sizeof(cl_mem), &lnbuf);
			err |= clSetKernelArg(k_gdn_gated_norm_quant, 4, sizeof(int), &valdim);
			err |= clSetKernelArg(k_gdn_gated_norm_quant, 5, sizeof(int), &nvheads);
			err |= clSetKernelArg(k_gdn_gated_norm_quant, 6, sizeof(float), &eps);
			if(err != CL_SUCCESS) cldie("clSetKernelArg gdn_gated_norm_quant", err);
			err = clEnqueueNDRangeKernel(gpuq, k_gdn_gated_norm_quant, 2, NULL, ngsz, nlsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel gdn_gated_norm_quant", err);
		}
	}

	enqueuegemm_ex(dev_x, dmodel, &gputensors[id_outproj - 1], dev_yq8, ntok, 0, dmodel, 1);

	finish_ffn_prep(id_rmsffn, id_shw1, id_shw3, id_shw2, dmodel, eps, ntok, xb_out, xbq8_out, xbq8_stride);
}

void
gpuattnlayer(int sessid, int fidx, int ismtp, int id_rmsatt, int id_wq, int id_wk, int id_wv, int id_wo,
	int id_qnorm, int id_knorm, int id_bq, int id_bk, int id_bv, int id_ropecos, int id_ropesin,
	int id_rmsffn, int id_shw1, int id_shw3, int id_shw2,
	int dmodel, int nheads, int nkvheads, int dhead, int ropedim, int attngate,
	float eps, int startpos, int ntok, float *xb_out, void *xbq8_out, int xbq8_stride)
{
	GpuSession *gs = &gpusessions[sessid - 1];
	cl_mem kc = ismtp ? gs->mtp_kcache : gs->kcache;
	cl_mem vc = ismtp ? gs->mtp_vcache : gs->vcache;
	int qdim = nheads * dhead;
	int qin_dim = attngate ? 2 * qdim : qdim;
	int kvdim = nkvheads * dhead;
	int nsb_d = (dmodel + 127) >> 7;
	int nsb_q = (qdim + 127) >> 7;
	int flags = (id_qnorm > 0 ? 1 : 0) | (id_knorm > 0 ? 2 : 0) |
		(id_bq > 0 ? 4 : 0) | (id_bk > 0 ? 8 : 0) | (id_bv > 0 ? 16 : 0);
	cl_int err;

	ensuredevbuf(&dev_xb, &dev_xb_cap, (size_t)ntok * (size_t)dmodel * sizeof(float), CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_x, &scratch_x_cap, (size_t)ntok * (size_t)nsb_d * V3XACTSZ, CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_o1, &scratch_o1_cap, (size_t)ntok * (size_t)qin_dim * sizeof(float), CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_o2, &scratch_o2_cap, (size_t)ntok * (size_t)kvdim * sizeof(float), CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_o3, &scratch_o3_cap, (size_t)ntok * (size_t)kvdim * sizeof(float), CL_MEM_READ_WRITE);
	ensuredevbuf(&dev_q, &dev_q_cap, (size_t)ntok * (size_t)qdim * sizeof(float), CL_MEM_READ_WRITE);
	ensuredevbuf(&dev_gy, &dev_gy_cap, (size_t)ntok * (size_t)qdim * sizeof(float), CL_MEM_READ_WRITE);
	ensuredevbuf(&dev_yq8, &dev_yq8_cap, (size_t)ntok * (size_t)nsb_q * V3XACTSZ, CL_MEM_READ_WRITE);

	static int prof_attn_n1 = 0, prof_attn_n8 = 0;
	int doprof = (getenv("GPU_PROF") != NULL) && ((ntok == 1 && prof_attn_n1++ == 2) || (ntok > 4 && prof_attn_n8++ == 2));
	cl_event ev0 = NULL, ev1 = NULL, ev2 = NULL, ev3 = NULL, ev4 = NULL, ev5 = NULL, ev6 = NULL;
	if(doprof){ clFinish(gpuq); fprintf(stderr, "gpu_prof Attn (ntok=%d, pos=%d):\n", ntok, startpos); clEnqueueMarkerWithWaitList(gpuq, 0, NULL, &ev0); }
	enq_rmsnorm_quant(dev_xb, scratch_x, dev_x, id_rmsatt, dmodel, eps, ntok, 0, 1);
	if(doprof) clEnqueueMarkerWithWaitList(gpuq, 0, NULL, &ev1);

	enqueuegemm_qkv(scratch_o1, qin_dim, &gputensors[id_wq - 1],
		scratch_o2, kvdim, &gputensors[id_wk - 1],
		scratch_o3, kvdim, &gputensors[id_wv - 1], scratch_x, ntok);
	if(doprof) clEnqueueMarkerWithWaitList(gpuq, 0, NULL, &ev2);

	{
		cl_mem qnbuf = gpubuf(id_qnorm), knbuf = gpubuf(id_knorm);
		cl_mem bqbuf = gpubuf(id_bq), bkbuf = gpubuf(id_bk), bvbuf = gpubuf(id_bv);
		cl_mem rcbuf = gpubuf(id_ropecos), rsbuf = gpubuf(id_ropesin);
		size_t gsz[2] = { (size_t)(nheads + nkvheads) * (size_t)dhead, (size_t)ntok };
		size_t lsz[2] = { (size_t)dhead, 1 };

		err  = clSetKernelArg(k_attn_norm_rope_kv, 0, sizeof(cl_mem), &dev_q);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 1, sizeof(cl_mem), &scratch_o1);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 2, sizeof(cl_mem), &scratch_o2);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 3, sizeof(cl_mem), &scratch_o3);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 4, sizeof(cl_mem), &kc);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 5, sizeof(cl_mem), &vc);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 6, sizeof(cl_mem), &qnbuf);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 7, sizeof(cl_mem), &knbuf);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 8, sizeof(cl_mem), &bqbuf);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 9, sizeof(cl_mem), &bkbuf);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 10, sizeof(cl_mem), &bvbuf);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 11, sizeof(cl_mem), &rcbuf);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 12, sizeof(cl_mem), &rsbuf);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 13, sizeof(int), &fidx);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 14, sizeof(int), &nheads);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 15, sizeof(int), &nkvheads);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 16, sizeof(int), &dhead);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 17, sizeof(int), &ropedim);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 18, sizeof(int), &gs->maxseq);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 19, sizeof(int), &attngate);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 20, sizeof(int), &flags);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 21, sizeof(float), &eps);
		err |= clSetKernelArg(k_attn_norm_rope_kv, 22, sizeof(int), &startpos);
		if(err != CL_SUCCESS) cldie("clSetKernelArg attn_norm_rope_kv", err);
		err = clEnqueueNDRangeKernel(gpuq, k_attn_norm_rope_kv, 2, NULL, gsz, lsz, 0, NULL, doprof ? &ev3 : NULL);
		if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel attn_norm_rope_kv", err);
	}

	attncorerun(kc, vc, fidx, nheads, nkvheads, dhead, gs->maxseq, attngate, startpos, ntok,
		doprof ? &ev4 : NULL);

	enq_quant_v3(dev_yq8, dev_gy, qdim, ntok);
	if(doprof) clEnqueueMarkerWithWaitList(gpuq, 0, NULL, &ev5);
	enqueuegemm_ex(dev_x, dmodel, &gputensors[id_wo - 1], dev_yq8, ntok, 0, dmodel, 1);
	if(doprof) clEnqueueMarkerWithWaitList(gpuq, 0, NULL, &ev6);

	finish_ffn_prep(id_rmsffn, id_shw1, id_shw3, id_shw2, dmodel, eps, ntok, xb_out, xbq8_out, xbq8_stride);
	if(doprof){
		cl_ulong t0=0,t1=0,t2=0,t3=0,t4=0,t5=0,t6=0;
		clGetEventProfilingInfo(ev0, CL_PROFILING_COMMAND_END, 8, &t0, NULL);
		clGetEventProfilingInfo(ev1, CL_PROFILING_COMMAND_END, 8, &t1, NULL);
		clGetEventProfilingInfo(ev2, CL_PROFILING_COMMAND_END, 8, &t2, NULL);
		clGetEventProfilingInfo(ev3, CL_PROFILING_COMMAND_END, 8, &t3, NULL);
		clGetEventProfilingInfo(ev4, CL_PROFILING_COMMAND_END, 8, &t4, NULL);
		clGetEventProfilingInfo(ev5, CL_PROFILING_COMMAND_END, 8, &t5, NULL);
		clGetEventProfilingInfo(ev6, CL_PROFILING_COMMAND_END, 8, &t6, NULL);
		fprintf(stderr, "  rms=%.1f  qkv=%.1f  rope=%.1f  core=%.1f  quant=%.1f  wo=%.1f us\n",
			(t1-t0)/1e3, (t2-t1)/1e3, (t3-t2)/1e3, (t4-t3)/1e3, (t5-t4)/1e3, (t6-t5)/1e3);
		clReleaseEvent(ev0); clReleaseEvent(ev1); clReleaseEvent(ev2);
		clReleaseEvent(ev3); clReleaseEvent(ev4); clReleaseEvent(ev5); clReleaseEvent(ev6);
	}
}

void
gpumoecommit(float *moe_delta, float *sh_gate, int has_shared, int dmodel, int ntok)
{
	size_t mbytes = (size_t)ntok * (size_t)dmodel * sizeof(float);
	size_t gbytes = (size_t)ntok * sizeof(float);
	size_t gsz[2] = { ((size_t)dmodel + 255) & ~255UL, (size_t)ntok };
	size_t lsz[2] = { 256, 1 };
	cl_mem shbuf = has_shared ? scratch_sh_out : buf_dummy;
	cl_int err;

	ensuredevbuf(&dev_moe, &dev_moe_cap, mbytes, CL_MEM_READ_ONLY);
	ensuredevbuf(&dev_sh_gate, &dev_sh_gate_cap, gbytes, CL_MEM_READ_ONLY);
	err = clEnqueueWriteBuffer(gpuq, dev_moe, CL_FALSE, 0, mbytes, moe_delta, 0, NULL, NULL);
	if(err != CL_SUCCESS) cldie("gpumoecommit write moe", err);
	if(has_shared){
		err = clEnqueueWriteBuffer(gpuq, dev_sh_gate, CL_FALSE, 0, gbytes, sh_gate, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("gpumoecommit write sh_gate", err);
	}

	err  = clSetKernelArg(k_vec_add_moe_shared, 0, sizeof(cl_mem), &dev_x);
	err |= clSetKernelArg(k_vec_add_moe_shared, 1, sizeof(cl_mem), &dev_moe);
	err |= clSetKernelArg(k_vec_add_moe_shared, 2, sizeof(cl_mem), &shbuf);
	err |= clSetKernelArg(k_vec_add_moe_shared, 3, sizeof(cl_mem), &dev_sh_gate);
	err |= clSetKernelArg(k_vec_add_moe_shared, 4, sizeof(int), &has_shared);
	err |= clSetKernelArg(k_vec_add_moe_shared, 5, sizeof(int), &dmodel);
	err |= clSetKernelArg(k_vec_add_moe_shared, 6, sizeof(int), &ntok);
	if(err != CL_SUCCESS) cldie("clSetKernelArg vec_add_moe_shared", err);
	err = clEnqueueNDRangeKernel(gpuq, k_vec_add_moe_shared, 2, NULL, gsz, lsz, 0, NULL, NULL);
	if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel vec_add_moe_shared", err);
}

void
gpufinalnormcls(int id_rmsfinal, int id_wcls, int dmodel, int nvocab, float eps,
	int ntok, int r0a, int r1a, int r0b, int r1b, float *xb_out, float *logits_out)
{
	int nsb = (dmodel + 127) >> 7;
	size_t xbbytes = (size_t)ntok * (size_t)dmodel * sizeof(float);
	cl_int err;

	ensuredevbuf(&dev_xb, &dev_xb_cap, xbbytes, CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_x, &scratch_x_cap, (size_t)ntok * (size_t)nsb * V3XACTSZ, CL_MEM_READ_WRITE);

	int wantcls = (id_wcls > 0 && logits_out != NULL);
	enq_rmsnorm_quant(dev_xb, scratch_x, dev_x, id_rmsfinal, dmodel, eps, ntok, xb_out != NULL, wantcls);
	if(xb_out != NULL){
		err = clEnqueueReadBuffer(gpuq, dev_xb, CL_FALSE, 0, xbbytes, xb_out, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("gpufinalnormcls read xb", err);
	}
	if(wantcls){
		GpuTensor *gt = &gputensors[id_wcls - 1];
		int na = r1a - r0a;
		int nb = r1b - r0b;
		if(na > 0){
			ensuredevbuf(&scratch_o1, &scratch_o1_cap, (size_t)ntok * (size_t)na * sizeof(float), CL_MEM_WRITE_ONLY);
			enqueuegemm(scratch_o1, na, gt, scratch_x, ntok, r0a, r1a);
		}
		if(nb > 0){
			ensuredevbuf(&scratch_o2, &scratch_o2_cap, (size_t)ntok * (size_t)nb * sizeof(float), CL_MEM_WRITE_ONLY);
			enqueuegemm(scratch_o2, nb, gt, scratch_x, ntok, r0b, r1b);
		}
		if(na > 0 && nb > 0){
			readout(logits_out + r0a, nvocab, scratch_o1, na, ntok, CL_FALSE);
			readout(logits_out + r0b, nvocab, scratch_o2, nb, ntok, CL_TRUE);
		} else if(na > 0){
			readout(logits_out + r0a, nvocab, scratch_o1, na, ntok, CL_TRUE);
		} else if(nb > 0){
			readout(logits_out + r0b, nvocab, scratch_o2, nb, ntok, CL_TRUE);
		}
	} else {
		clFinish(gpuq);
	}
}

static void
prof_ev(const char *tag, cl_event ev)
{
	cl_ulong q = 0, s = 0, st = 0, en = 0;
	clWaitForEvents(1, &ev);
	clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_QUEUED, sizeof(q), &q, NULL);
	clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_SUBMIT, sizeof(s), &s, NULL);
	clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(st), &st, NULL);
	clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(en), &en, NULL);
	fprintf(stderr, "  prof %-22s: gpu=%7.1f us  (q->sub=%5.1f  sub->st=%5.1f)\n",
		tag, (double)(en - st) / 1e3, (double)(s - q) / 1e3, (double)(st - s) / 1e3);
	clReleaseEvent(ev);
}

void
gpufinalnormclsargmax(int id_rmsfinal, int id_wcls, int dmodel, int nvocab, float eps,
	int ntok, int r0a, int r1a, int r0b, int r1b, int want_p1,
	float *xb_out, int *argmax_out, float *p1_out)
{
	static int prof_n1 = 0, prof_n8 = 0;
	int doprof = (getenv("GPU_PROF") != NULL) && ((ntok == 1 && r1a == nvocab && prof_n1++ == 2) || (ntok > 4 && prof_n8++ == 2));
	cl_event ev_rms = NULL, ev_cls = NULL, ev_max = NULL, ev_p1 = NULL, ev_rd = NULL;
	int nsb = (dmodel + 127) >> 7;
	size_t xbbytes = (size_t)ntok * (size_t)dmodel * sizeof(float);
	GpuTensor *gt = &gputensors[id_wcls - 1];
	int na = r1a - r0a;
	int nb = r1b - r0b;
	int nparts = 128;
	cl_mem o1, o2;
	float hmax[16 * 128];
	int hidx[16 * 128];
	float hsum[128];
	cl_int err;
	int t, i;
	(void)nvocab;

	ensuredevbuf(&dev_xb, &dev_xb_cap, xbbytes, CL_MEM_READ_WRITE);
	ensuredevbuf(&scratch_x, &scratch_x_cap, (size_t)ntok * (size_t)nsb * V3XACTSZ, CL_MEM_READ_WRITE);

	if(doprof){
		clFinish(gpuq);
		fprintf(stderr, "gpu_prof Wcls (ntok=%d, na=%d, nb=%d, kind=%d):\n", ntok, na, nb, gt->kind);
	}
	enq_rmsnorm_quant(dev_xb, scratch_x, dev_x, id_rmsfinal, dmodel, eps, ntok, xb_out != NULL, 1);
	if(doprof){ clEnqueueMarkerWithWaitList(gpuq, 0, NULL, &ev_rms); }
	if(xb_out != NULL){
		err = clEnqueueReadBuffer(gpuq, dev_xb, CL_FALSE, 0, xbbytes, xb_out, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("gpufinalnormclsargmax read xb", err);
	}
	if(na > 0){
		ensuredevbuf(&scratch_o1, &scratch_o1_cap, (size_t)ntok * (size_t)na * sizeof(float), CL_MEM_READ_WRITE);
		enqueuegemm(scratch_o1, na, gt, scratch_x, ntok, r0a, r1a);
	}
	if(nb > 0){
		ensuredevbuf(&scratch_o2, &scratch_o2_cap, (size_t)ntok * (size_t)nb * sizeof(float), CL_MEM_READ_WRITE);
		enqueuegemm(scratch_o2, nb, gt, scratch_x, ntok, r0b, r1b);
	}
	if(doprof){ clEnqueueMarkerWithWaitList(gpuq, 0, NULL, &ev_cls); }
	o1 = (na > 0) ? scratch_o1 : buf_dummy;
	o2 = (nb > 0) ? scratch_o2 : buf_dummy;

	{
		size_t gsz[2] = { (size_t)nparts * 256, (size_t)ntok };
		size_t lsz[2] = { 256, 1 };
		err  = clSetKernelArg(k_logits_max, 0, sizeof(cl_mem), &o1);
		err |= clSetKernelArg(k_logits_max, 1, sizeof(int), &na);
		err |= clSetKernelArg(k_logits_max, 2, sizeof(int), &r0a);
		err |= clSetKernelArg(k_logits_max, 3, sizeof(cl_mem), &o2);
		err |= clSetKernelArg(k_logits_max, 4, sizeof(int), &nb);
		err |= clSetKernelArg(k_logits_max, 5, sizeof(int), &r0b);
		err |= clSetKernelArg(k_logits_max, 6, sizeof(cl_mem), &dev_rmax);
		err |= clSetKernelArg(k_logits_max, 7, sizeof(cl_mem), &dev_ridx);
		if(err != CL_SUCCESS) cldie("clSetKernelArg logits_reduce_max", err);
		err = clEnqueueNDRangeKernel(gpuq, k_logits_max, 2, NULL, gsz, lsz, 0, NULL, doprof ? &ev_max : NULL);
		if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel logits_reduce_max", err);
	}
	if(want_p1 && ntok == 1){
		size_t gsz = (size_t)nparts * 256;
		size_t lsz = 256;
		err  = clSetKernelArg(k_logits_p1, 0, sizeof(cl_mem), &o1);
		err |= clSetKernelArg(k_logits_p1, 1, sizeof(int), &na);
		err |= clSetKernelArg(k_logits_p1, 2, sizeof(cl_mem), &o2);
		err |= clSetKernelArg(k_logits_p1, 3, sizeof(int), &nb);
		err |= clSetKernelArg(k_logits_p1, 4, sizeof(cl_mem), &dev_rmax);
		err |= clSetKernelArg(k_logits_p1, 5, sizeof(int), &nparts);
		err |= clSetKernelArg(k_logits_p1, 6, sizeof(cl_mem), &dev_rsum);
		if(err != CL_SUCCESS) cldie("clSetKernelArg logits_reduce_p1", err);
		err = clEnqueueNDRangeKernel(gpuq, k_logits_p1, 1, NULL, &gsz, &lsz, 0, NULL, doprof ? &ev_p1 : NULL);
		if(err != CL_SUCCESS) cldie("clEnqueueNDRangeKernel logits_reduce_p1", err);
		err = clEnqueueReadBuffer(gpuq, dev_rmax, CL_FALSE, 0, (size_t)nparts * sizeof(float), hmax, 0, NULL, NULL);
		err |= clEnqueueReadBuffer(gpuq, dev_ridx, CL_FALSE, 0, (size_t)nparts * sizeof(int), hidx, 0, NULL, NULL);
		err |= clEnqueueReadBuffer(gpuq, dev_rsum, CL_TRUE, 0, (size_t)nparts * sizeof(float), hsum, 0, NULL, doprof ? &ev_rd : NULL);
		if(err != CL_SUCCESS) cldie("gpufinalnormclsargmax read p1", err);
	} else {
		err = clEnqueueReadBuffer(gpuq, dev_rmax, CL_FALSE, 0, (size_t)ntok * (size_t)nparts * sizeof(float), hmax, 0, NULL, NULL);
		err |= clEnqueueReadBuffer(gpuq, dev_ridx, CL_TRUE, 0, (size_t)ntok * (size_t)nparts * sizeof(int), hidx, 0, NULL, doprof ? &ev_rd : NULL);
		if(err != CL_SUCCESS) cldie("gpufinalnormclsargmax read max", err);
	}
	if(doprof){
		cl_ulong t_rms = 0, t_cls = 0, t_st = 0;
		clGetEventProfilingInfo(ev_rms, CL_PROFILING_COMMAND_START, sizeof(t_st), &t_st, NULL);
		clGetEventProfilingInfo(ev_rms, CL_PROFILING_COMMAND_END, sizeof(t_rms), &t_rms, NULL);
		clGetEventProfilingInfo(ev_cls, CL_PROFILING_COMMAND_END, sizeof(t_cls), &t_cls, NULL);
		fprintf(stderr, "  prof rmsnorm_end->cls_end : %7.1f us\n", (double)(t_cls - t_rms) / 1e3);
		clReleaseEvent(ev_rms);
		clReleaseEvent(ev_cls);
		if(ev_max) prof_ev("logits_max", ev_max);
		if(ev_p1) prof_ev("logits_p1", ev_p1);
		if(ev_rd) prof_ev("readback", ev_rd);
	}

	for(t = 0; t < ntok; t++){
		float bv = hmax[t * nparts];
		int bi = hidx[t * nparts];
		for(i = 1; i < nparts; i++){
			float v = hmax[t * nparts + i];
			int id = hidx[t * nparts + i];
			if(v > bv || (v == bv && id < bi)){
				bv = v;
				bi = id;
			}
		}
		argmax_out[t] = bi;
	}
	if(want_p1 && ntok == 1 && p1_out != NULL){
		float sumexp = 0.0f;
		for(i = 0; i < nparts; i++)
			sumexp += hsum[i];
		*p1_out = (sumexp > 0.0f) ? (1.0f / sumexp) : 1.0f;
	}
}
