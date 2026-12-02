#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "gpu.h"

enum {
	GPU_Q8_K64 = 5,
	GPU_Q4_K128 = 6,
	MAXGPUTENSORS = 8192,
	MAXGPUSESSIONS = 16,
	MTP_MAX_DRAFT_GPU = 8,
	V3XACTSZ = 272,
	MAXATTNSPLITS = 64,
	ATTNFLASHSLICE = 48,
	ATTNFLASHWORKCAP = 4194304,
};

typedef struct GpuSession GpuSession;
struct GpuSession {
	int used, nfull, maxseq, nlinear, has_bak;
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
static cl_kernel kattnflash;
static cl_kernel kattncorereduce;
static size_t attnflashmaxwg = 512;
static cl_kernel k_vec_add_moe_shared;
static cl_kernel k_logits_max;
static cl_kernel k_logits_p1;
static cl_kernel k_hc_expand;
static cl_kernel k_hc_group_rmsnorm_quant;
static cl_kernel k_hc_silu_scale_quant;
static cl_kernel k_hc_inject_weights;
static cl_kernel k_hc_mix_reduce_quant;
static cl_kernel k_hc_inject_add;
static cl_kernel k_hc_vec_add_moe_shared;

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

typedef struct DevBuf {
	cl_mem mem;
	size_t cap;
} DevBuf;

typedef struct ClArg {
	size_t sz;
	const void *val;
} ClArg;

#define AMEM(v) { sizeof(cl_mem), &(v) }
#define AINT(v) { sizeof(int), &(v) }
#define AFLT(v) { sizeof(float), &(v) }
#define AU64(v) { sizeof(cl_ulong), &(v) }

static DevBuf scratchx, scratcho1, scratcho2, scratcho3;
static DevBuf scratchhb1, scratchhb3, scratchhbq8, scratchshout;
static DevBuf devx, devxb, devmoe, devshgate, devq, devga, devgb, devgy, devyq8;
static DevBuf devattnml, devattnacc;
static DevBuf devhcnorm, devhcq8, devhcmid, devhcgate, devhcinj;
static DevBuf gdnstatebak, gdnconvbak;

static unsigned char *host_xbuf;
static size_t host_xbuf_cap;

static GpuTensor gputensors[MAXGPUTENSORS];
static int ngputensors;
static long long gpuvrambytes;
static long long gpuvramtotal;
static GpuSession gpusessions[MAXGPUSESSIONS];
static GpuModelCfg gpumodel;
static GpuLayerCfg *gpulayers;
static GpuLayerCfg *gpumtplayers;
/* Serializes gpuq, gpusessions[], and scratch buffers across 9P srvprocs and threadmain. */
static pthread_mutex_t gpulock = PTHREAD_MUTEX_INITIALIZER;

#include "gpu_kernels.h"

static void
cldie(const char *msg, cl_int err)
{
	fprintf(stderr, "gpu_ocl: %s (cl_int=%d)\n", msg, (int)err);
	exit(1);
}

static void
gpuflush(const char *what)
{
	cl_int err = clFlush(gpuq);
	if(err != CL_SUCCESS)
		cldie(what, err);
}

static void
gpufinish(const char *what)
{
	cl_int err = clFinish(gpuq);
	if(err != CL_SUCCESS)
		cldie(what, err);
}

static cl_mem
devbufensure(DevBuf *b, size_t need, cl_mem_flags flags)
{
	cl_int err;

	if(b->mem != NULL && b->cap >= need)
		return b->mem;
	if(b->mem != NULL)
		clReleaseMemObject(b->mem);
	if(need < 65536)
		need = 65536;
	b->mem = clCreateBuffer(gpuctx, flags, need, NULL, &err);
	if(err != CL_SUCCESS)
		cldie("clCreateBuffer scratch failed", err);
	b->cap = need;
	return b->mem;
}

static void
cllaunch(cl_kernel k, const char *name, cl_uint dim, const size_t *gsz, const size_t *lsz, const ClArg *args, int nargs, cl_event *evout)
{
	cl_int err = CL_SUCCESS;
	int i;

	for(i = 0; i < nargs; i++)
		err |= clSetKernelArg(k, (cl_uint)i, args[i].sz, args[i].val);
	if(err != CL_SUCCESS)
		cldie(name, err);
	err = clEnqueueNDRangeKernel(gpuq, k, dim, NULL, gsz, lsz, 0, NULL, evout);
	if(err != CL_SUCCESS)
		cldie(name, err);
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

static int
pickdevice(void)
{
	cl_platform_id plats[16];
	cl_uint nplats = 0, i;
	cl_int err;
	char name[256];
	cl_ulong vram = 0;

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
	clGetDeviceInfo(gpudev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(vram), &vram, NULL);
	gpuvramtotal = (long long)vram;
	fprintf(stderr, "gpu_ocl: using %s (%.2f GiB VRAM)\n", name, (double)vram / (1024.0 * 1024.0 * 1024.0));
	return 0;
}

static void
buildprogram(void)
{
	const char *srcs[2] = { ocl_source, ocl_source_p2 };
	cl_int err;

	gpuprog = clCreateProgramWithSource(gpuctx, 2, srcs, NULL, &err);
	if(err != CL_SUCCESS)
		cldie("clCreateProgramWithSource failed", err);
	err = clBuildProgram(gpuprog, 1, &gpudev, "-cl-std=CL3.0", NULL, NULL);
	if(err != CL_SUCCESS){
		size_t logsz = 0;
		char *log;
		clGetProgramBuildInfo(gpuprog, gpudev, CL_PROGRAM_BUILD_LOG, 0, NULL, &logsz);
		log = malloc(logsz + 1);
		if(log != NULL){
			clGetProgramBuildInfo(gpuprog, gpudev, CL_PROGRAM_BUILD_LOG, logsz, log, NULL);
			log[logsz] = '\0';
			fprintf(stderr, "gpu_ocl: build log:\n%s\n", log);
			free(log);
		}
		cldie("clBuildProgram failed", err);
	}
}

static void
initkernels(void)
{
	static struct {
		cl_kernel *dst;
		const char *name;
	} ktab[] = {
		{ &k_q8_t1,                "gemv_q8_k64_t1" },
		{ &k_q8_t1_nosk,           "gemv_q8_k64_t1_nosk" },
		{ &k_q8_tn,                "gemm_q8_k64_tn" },
		{ &k_q8_tn_nosk,           "gemm_q8_k64_tn_nosk" },
		{ &k_q8_t8,                "gemm_q8_k64_t8" },
		{ &k_q8_t8_nosk,           "gemm_q8_k64_t8_nosk" },
		{ &k_q8_qkv_t1,            "gemv_q8_k64_qkv_t1" },
		{ &k_q8_qkv_tn,            "gemm_q8_k64_qkv_tn" },
		{ &k_q8_qkv_t8,            "gemm_q8_k64_qkv_t8" },
		{ &k_q4_t1,                "gemv_q4_k128_t1" },
		{ &k_q4_t1_nosk,           "gemv_q4_k128_t1_nosk" },
		{ &k_q4_tn,                "gemm_q4_k128_tn" },
		{ &kq4t4nosk,              "gemmq4k128t4nosk" },
		{ &k_q4_t8_nosk,           "gemm_q4_k128_t8_nosk" },
		{ &k_swiglu_quant,         "swiglu_rht32_quant" },
		{ &k_rmsnorm_quant,        "rmsnorm_quant_v3" },
		{ &k_quant_v3,             "quant_v3" },
		{ &k_gemv_f32_ab,          "gemvf32ab" },
		{ &k_gdn_conv1d,           "gdn_conv1d" },
		{ &k_gdn_rec_panel,        "gdnrecpanel" },
		{ &k_gdn_gated_norm_quant, "gdn_gated_norm_quant" },
		{ &k_attn_norm_rope_kv,    "attn_norm_rope_kv" },
		{ &kattncoresplit,         "attncoresplit" },
		{ &kattnflash,             "attnflash" },
		{ &kattncorereduce,        "attncorereduce" },
		{ &k_vec_add_moe_shared,   "vec_add_moe_shared" },
		{ &k_logits_max,             "logits_reduce_max" },
		{ &k_logits_p1,              "logits_reduce_p1" },
		{ &k_hc_expand,              "hc_expand" },
		{ &k_hc_group_rmsnorm_quant, "hc_group_rmsnorm_quant" },
		{ &k_hc_silu_scale_quant,    "hc_silu_scale_quant" },
		{ &k_hc_inject_weights,      "hc_inject_weights" },
		{ &k_hc_mix_reduce_quant,    "hc_mix_reduce_quant" },
		{ &k_hc_inject_add,          "hc_inject_add" },
		{ &k_hc_vec_add_moe_shared,  "hc_vec_add_moe_shared" },
	};
	size_t ki;
	cl_int err;

	for(ki = 0; ki < sizeof(ktab) / sizeof(ktab[0]); ki++){
		*ktab[ki].dst = clCreateKernel(gpuprog, ktab[ki].name, &err);
		if(err != CL_SUCCESS)
			cldie(ktab[ki].name, err);
	}
	if(clGetKernelWorkGroupInfo(kattnflash, gpudev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(attnflashmaxwg), &attnflashmaxwg, NULL) != CL_SUCCESS || attnflashmaxwg < 256)
		attnflashmaxwg = 256;
}

static void
initluts(signed char *q4sub, float *log5e8)
{
	unsigned short q4pair[1024];
	int s, b;
	cl_int err;

	for(s = 0; s < 4; s++){
		for(b = 0; b < 256; b++){
			unsigned char lo = (unsigned char)q4sub[s * 16 + (b & 15)];
			unsigned char hi = (unsigned char)q4sub[s * 16 + (b >> 4)];
			q4pair[s * 256 + b] = (unsigned short)lo | ((unsigned short)hi << 8);
		}
	}
	buf_q4lut = clCreateBuffer(gpuctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 64, q4sub, &err);
	if(err != CL_SUCCESS) cldie("clCreateBuffer buf_q4lut", err);
	buf_q4pair = clCreateBuffer(gpuctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(q4pair), q4pair, &err);
	if(err != CL_SUCCESS) cldie("clCreateBuffer buf_q4pair", err);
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
}

int
gpuinit(signed char *q4sub, float *log5e8)
{
	cl_int err;

	if(gpuenabled)
		return 0;
	if(pickdevice() < 0)
		return -1;
	gpuctx = clCreateContext(NULL, 1, &gpudev, NULL, NULL, &err);
	if(err != CL_SUCCESS)
		cldie("clCreateContext failed", err);
	gpuq = clCreateCommandQueueWithProperties(gpuctx, gpudev, NULL, &err);
	if(err != CL_SUCCESS)
		cldie("clCreateCommandQueueWithProperties failed", err);
	buildprogram();
	initkernels();
	initluts(q4sub, log5e8);
	gpuenabled = 1;
	return 0;
}

void
gpumodelinit(GpuModelCfg *cfg)
{
	gpumodel = *cfg;
	free(gpulayers);
	free(gpumtplayers);
	gpulayers = (cfg->nlayers > 0) ? calloc((size_t)cfg->nlayers, sizeof(GpuLayerCfg)) : NULL;
	gpumtplayers = (cfg->mtpnlayers > 0) ? calloc((size_t)cfg->mtpnlayers, sizeof(GpuLayerCfg)) : NULL;
	if((cfg->nlayers > 0 && gpulayers == NULL) || (cfg->mtpnlayers > 0 && gpumtplayers == NULL)){
		fprintf(stderr, "gpu_ocl: OOM layer tables\n");
		exit(1);
	}
}

void
gpulayerreg(int ismtp, int layer, GpuLayerCfg *cfg)
{
	if(ismtp){
		assert(layer >= 0 && layer < gpumodel.mtpnlayers);
		gpumtplayers[layer] = *cfg;
	} else {
		assert(layer >= 0 && layer < gpumodel.nlayers);
		gpulayers[layer] = *cfg;
	}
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

static cl_mem
clbufnew(cl_mem_flags flags, size_t bytes, void *host, const char *what)
{
	cl_int err;
	cl_mem m = clCreateBuffer(gpuctx, flags, bytes, host, &err);

	if(err != CL_SUCCESS)
		cldie(what, err);
	return m;
}

static void
clread(cl_mem buf, cl_bool block, size_t off, size_t bytes, void *dst, const char *what)
{
	cl_int err = clEnqueueReadBuffer(gpuq, buf, block, off, bytes, dst, 0, NULL, NULL);

	if(err != CL_SUCCESS)
		cldie(what, err);
}

static void
clwrite(cl_mem buf, cl_bool block, size_t off, size_t bytes, const void *src, const char *what)
{
	cl_int err = clEnqueueWriteBuffer(gpuq, buf, block, off, bytes, src, 0, NULL, NULL);

	if(err != CL_SUCCESS)
		cldie(what, err);
}

static int
gputensoradd(int kind, int rows, int cols, int gsize, int ngroups, long long blkbytes, long long totbytes, cl_mem buf)
{
	GpuTensor *gt = &gputensors[ngputensors];

	memset(gt, 0, sizeof(*gt));
	gt->kind = kind;
	gt->rows = rows;
	gt->cols = cols;
	gt->gsize = gsize;
	gt->ngroups = ngroups;
	gt->blkbytes = blkbytes;
	gt->doff = (blkbytes + 63) & ~63LL;
	gt->buf = buf;
	gpuvrambytes += totbytes;
	return ++ngputensors;
}

int
gpuupload(int kind, int rows, int cols, int gsize, int ngroups, void *src, long long blkbytes, long long totbytes)
{
	if(!gpuenabled || ngputensors >= MAXGPUTENSORS)
		return 0;
	return gputensoradd(kind, rows, cols, gsize, ngroups, blkbytes, totbytes,
		clbufnew(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)totbytes, src, "gpuupload"));
}

int
gpuuploadfd(int kind, int rows, int cols, int gsize, int ngroups, int fd, long long foff, long long blkbytes, long long totbytes, void *stage, long long stagesz)
{
	cl_mem buf;
	long long done = 0, chunk;

	if(!gpuenabled || ngputensors >= MAXGPUTENSORS)
		return 0;
	buf = clbufnew(CL_MEM_READ_ONLY, (size_t)totbytes, NULL, "gpuuploadfd");
	if(stagesz > 16 * 1024 * 1024)
		stagesz = 16 * 1024 * 1024;
	while(done < totbytes){
		long long got = 0;
		chunk = totbytes - done;
		if(chunk > stagesz)
			chunk = stagesz;
		while(got < chunk){
			ssize_t r = pread(fd, (char*)stage + got, (size_t)(chunk - got), (off_t)(foff + done + got));
			if(r <= 0)
				cldie("gpuuploadfd pread failed", (cl_int)r);
			got += r;
		}
		clwrite(buf, CL_TRUE, (size_t)done, (size_t)chunk, stage, "gpuuploadfd write");
		done += chunk;
	}
	return gputensoradd(kind, rows, cols, gsize, ngroups, blkbytes, totbytes, buf);
}

void
gpustats(long long *vrambytes, int *ntensors)
{
	pthread_mutex_lock(&gpulock);
	*vrambytes = gpuvrambytes;
	*ntensors = ngputensors;
	pthread_mutex_unlock(&gpulock);
}

static void
uploadx(void *xq8, int xq8stride, int cols, int ntok)
{
	int nsb = (cols + 127) >> 7;
	size_t rowbytes = (size_t)nsb * V3XACTSZ;
	size_t totbytes = (size_t)ntok * rowbytes;
	cl_int err;

	devbufensure(&scratchx, totbytes, CL_MEM_READ_ONLY);
	if(ntok == 1 || (size_t)xq8stride == rowbytes){
		err = clEnqueueWriteBuffer(gpuq, scratchx.mem, CL_TRUE, 0, totbytes, xq8, 0, NULL, NULL);
	} else {
		int t;
		ensurehostx(totbytes);
		for(t = 0; t < ntok; t++)
			memcpy(host_xbuf + (size_t)t * rowbytes, (unsigned char*)xq8 + (size_t)t * (size_t)xq8stride, rowbytes);
		err = clEnqueueWriteBuffer(gpuq, scratchx.mem, CL_TRUE, 0, totbytes, host_xbuf, 0, NULL, NULL);
	}
	if(err != CL_SUCCESS)
		cldie("uploadx clEnqueueWriteBuffer failed", err);
}

static void
enqueuegemm_ex(cl_mem outbuf, int outstride, GpuTensor *gt, cl_mem xbuf, int ntok, int r0, int r1, int add_res)
{
	int rg0 = r0 >> 4;
	int nrg = (r1 - r0) >> 4;
	int nosk = (nrg >= 256);
	size_t gx = (size_t)(nosk ? ((nrg + 3) / 4) : nrg) * 16;
	size_t lsz[3] = { 16, 4, 1 };

	if(nrg <= 0)
		return;

	if(gt->kind == GPU_Q8_K64){
		int nblk = gt->cols >> 6;
		int nsb = (gt->cols + 127) >> 7;
		if(ntok == 1){
			size_t gsz[2] = { gx, 4 };
			if(nosk){
				ClArg a[] = { AMEM(outbuf), AMEM(gt->buf), AMEM(xbuf), AINT(nblk), AINT(rg0), AINT(nrg), AINT(add_res) };
				cllaunch(k_q8_t1_nosk, "q8_t1_nosk", 2, gsz, lsz, a, 7, NULL);
			} else {
				ClArg a[] = { AMEM(outbuf), AMEM(gt->buf), AMEM(xbuf), AINT(nblk), AINT(rg0), AINT(add_res) };
				cllaunch(k_q8_t1, "q8_t1", 2, gsz, lsz, a, 6, NULL);
			}
		} else {
			int t8 = (ntok > 4);
			size_t gsz[3] = { gx, 4, (size_t)(t8 ? ((ntok + 7) / 8) : ((ntok + 3) / 4)) };
			if(nosk){
				ClArg a[] = { AMEM(outbuf), AINT(outstride), AMEM(gt->buf), AMEM(xbuf), AINT(nblk), AINT(nsb), AINT(rg0), AINT(nrg), AINT(ntok), AINT(add_res) };
				cllaunch(t8 ? k_q8_t8_nosk : k_q8_tn_nosk, t8 ? "q8_t8_nosk" : "q8_tn_nosk", 3, gsz, lsz, a, 10, NULL);
			} else {
				ClArg a[] = { AMEM(outbuf), AINT(outstride), AMEM(gt->buf), AMEM(xbuf), AINT(nblk), AINT(nsb), AINT(rg0), AINT(ntok), AINT(add_res) };
				cllaunch(t8 ? k_q8_t8 : k_q8_tn, t8 ? "q8_t8" : "q8_tn", 3, gsz, lsz, a, 9, NULL);
			}
		}
	} else if(gt->kind == GPU_Q4_K128){
		int n128g = gt->gsize >> 7;
		cl_ulong doff = (cl_ulong)gt->doff;
		if(ntok == 1){
			size_t gsz[2] = { gx, 4 };
			if(nosk){
				ClArg a[] = { AMEM(outbuf), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_q4pair), AMEM(buf_log5e8), AINT(n128g), AINT(gt->ngroups), AINT(rg0), AINT(nrg) };
				cllaunch(k_q4_t1_nosk, "q4_t1_nosk", 2, gsz, lsz, a, 10, NULL);
			} else {
				ClArg a[] = { AMEM(outbuf), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_q4lut), AMEM(buf_log5e8), AINT(n128g), AINT(gt->ngroups), AINT(rg0) };
				cllaunch(k_q4_t1, "q4_t1", 2, gsz, lsz, a, 9, NULL);
			}
		} else if(nosk){
			int t8 = (ntok > 4);
			size_t gsz[3] = { gx, 4, (size_t)(t8 ? ((ntok + 7) / 8) : ((ntok + 3) / 4)) };
			ClArg a[] = { AMEM(outbuf), AINT(outstride), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_q4pair), AMEM(buf_log5e8), AINT(n128g), AINT(gt->ngroups), AINT(rg0), AINT(nrg), AINT(ntok) };
			cllaunch(t8 ? k_q4_t8_nosk : kq4t4nosk, t8 ? "q4_t8_nosk" : "q4t4nosk", 3, gsz, lsz, a, 12, NULL);
		} else {
			size_t gsz[3] = { gx, 4, (size_t)((ntok + 3) / 4) };
			ClArg a[] = { AMEM(outbuf), AINT(outstride), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_q4lut), AMEM(buf_log5e8), AINT(n128g), AINT(gt->ngroups), AINT(rg0), AINT(ntok) };
			cllaunch(k_q4_tn, "q4_tn", 3, gsz, lsz, a, 11, NULL);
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
	size_t lsz[3] = { 16, 4, 1 };

	if(ntok == 1){
		size_t gsz[2] = { (size_t)((ntot + 3) / 4) * 16, 4 };
		ClArg a[] = {
			AMEM(o1), AMEM(g1->buf), AINT(nrg1),
			AMEM(out2), AMEM(b2), AINT(nrg2),
			AMEM(out3), AMEM(b3), AINT(nrg3),
			AMEM(xbuf), AINT(nblk),
		};
		cllaunch(k_q8_qkv_t1, "q8_qkv_t1", 2, gsz, lsz, a, 11, NULL);
	} else {
		int t8 = (ntok > 4);
		size_t gsz[3] = { (size_t)((ntot + 3) / 4) * 16, 4, (size_t)(t8 ? ((ntok + 7) / 8) : ((ntok + 3) / 4)) };
		ClArg a[] = {
			AMEM(o1), AINT(s1), AMEM(g1->buf), AINT(nrg1),
			AMEM(out2), AINT(s2), AMEM(b2), AINT(nrg2),
			AMEM(out3), AINT(s3), AMEM(b3), AINT(nrg3),
			AMEM(xbuf), AINT(nblk), AINT(nsb), AINT(ntok),
		};
		cllaunch(t8 ? k_q8_qkv_t8 : k_q8_qkv_tn, t8 ? "q8_qkv_t8" : "q8_qkv_tn", 3, gsz, lsz, a, 16, NULL);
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
		gpufinish("ensurepinnedo clFinish");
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

	pthread_mutex_lock(&gpulock);
	devbufensure(&scratcho1, obytes, CL_MEM_WRITE_ONLY);
	uploadx(xq8, xq8stride, gt->cols, ntok);
	enqueuegemm(scratcho1.mem, gt->rows, gt, scratchx.mem, ntok, 0, gt->rows);
	readout(out, outstride, scratcho1.mem, gt->rows, ntok, CL_TRUE);
	pthread_mutex_unlock(&gpulock);
}

static void
clsgemmsplit(GpuTensor *gt, int ntok, int r0a, int r1a, int r0b, int r1b, cl_mem_flags oflags)
{
	int na = r1a - r0a, nb = r1b - r0b;

	if(na > 0){
		devbufensure(&scratcho1, (size_t)ntok * (size_t)na * sizeof(float), oflags);
		enqueuegemm(scratcho1.mem, na, gt, scratchx.mem, ntok, r0a, r1a);
	}
	if(nb > 0){
		devbufensure(&scratcho2, (size_t)ntok * (size_t)nb * sizeof(float), oflags);
		enqueuegemm(scratcho2.mem, nb, gt, scratchx.mem, ntok, r0b, r1b);
	}
}

static void
clsreadsplit(float *logits, int nvocab, int ntok, int r0a, int r1a, int r0b, int r1b)
{
	int na = r1a - r0a, nb = r1b - r0b;

	if(na > 0)
		readout(logits + r0a, nvocab, scratcho1.mem, na, ntok, nb > 0 ? CL_FALSE : CL_TRUE);
	if(nb > 0)
		readout(logits + r0b, nvocab, scratcho2.mem, nb, ntok, CL_TRUE);
}

void
gpucls(float *logits, int nvocab, int gpuid, void *xq8, int xq8stride, int ntok, int r0a, int r1a, int r0b, int r1b)
{
	GpuTensor *gt = &gputensors[gpuid - 1];

	pthread_mutex_lock(&gpulock);
	uploadx(xq8, xq8stride, gt->cols, ntok);
	clsgemmsplit(gt, ntok, r0a, r1a, r0b, r1b, CL_MEM_WRITE_ONLY);
	clsreadsplit(logits, nvocab, ntok, r0a, r1a, r0b, r1b);
	pthread_mutex_unlock(&gpulock);
}

int
gpuuploadf32(float *src, long long nfloats)
{
	size_t bytes;

	if(!gpuenabled || src == NULL || nfloats <= 0 || ngputensors >= MAXGPUTENSORS)
		return 0;
	bytes = (size_t)nfloats * sizeof(float);
	return gputensoradd(0, (int)nfloats, 1, 0, 0, 0, (long long)bytes,
		clbufnew(CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, src, "gpuuploadf32"));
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

static void
allocpair(GpuSession *gs, cl_mem *a, cl_mem *b, size_t sz, const char *wa, const char *wb)
{
	*a = clbufnew(CL_MEM_READ_WRITE, sz, NULL, wa);
	*b = clbufnew(CL_MEM_READ_WRITE, sz, NULL, wb);
	gs->vrambytes += (long long)(2 * sz);
	gpuvrambytes += (long long)(2 * sz);
}

int
gpusessioninit(int nfull, int maxseq, int nlinear, int hasbak)
{
	GpuModelCfg *m = &gpumodel;
	GpuSession *gs = NULL;
	int i, sid = 0, nused = 0;

	if(!gpuenabled)
		return 0;
	pthread_mutex_lock(&gpulock);
	for(i = 0; i < MAXGPUSESSIONS; i++){
		if(!gpusessions[i].used && gs == NULL){
			gs = &gpusessions[i];
			sid = i + 1;
		}
		if(gpusessions[i].used)
			nused++;
	}
	if(gs == NULL){
		pthread_mutex_unlock(&gpulock);
		cldie("gpusessioninit: too many sessions", -1);
	}

	memset(gs, 0, sizeof(*gs));
	gs->used = 1;
	gs->nfull = nfull;
	gs->maxseq = maxseq;
	gs->nlinear = nlinear;
	gs->has_bak = hasbak;

	if(nfull > 0)
		allocpair(gs, &gs->kcache, &gs->vcache,
			(size_t)nfull * (size_t)m->nkvheads * (size_t)maxseq * (size_t)m->dhead * sizeof(uint16_t),
			"gpusessioninit kcache", "gpusessioninit vcache");
	if(m->mtpnlayers > 0)
		allocpair(gs, &gs->mtp_kcache, &gs->mtp_vcache,
			(size_t)m->mtpnlayers * (size_t)m->nkvheads * (size_t)maxseq * (size_t)m->dhead * sizeof(uint16_t),
			"gpusessioninit mtp_kcache", "gpusessioninit mtp_vcache");
	if(nlinear > 0){
		gs->statesz = (size_t)nlinear * (size_t)m->nvheads * (size_t)m->dk * (size_t)m->dv * sizeof(float);
		gs->convsz = (size_t)nlinear * (size_t)m->convdim * (size_t)(m->K - 1) * sizeof(float);
		gs->gdn_state = clbufnew(CL_MEM_READ_WRITE, gs->statesz, NULL, "gpusessioninit gdn_state");
		gs->gdn_conv = clbufnew(CL_MEM_READ_WRITE, gs->convsz, NULL, "gpusessioninit gdn_conv");
		zero_dev_buf(gs->gdn_state, gs->statesz);
		zero_dev_buf(gs->gdn_conv, gs->convsz);
		gs->vrambytes += (long long)(gs->statesz + gs->convsz);
		gpuvrambytes += (long long)(gs->statesz + gs->convsz);
		if(hasbak){
			size_t oldcap = gdnstatebak.cap + gdnconvbak.cap;
			devbufensure(&gdnstatebak, (size_t)MTP_MAX_DRAFT_GPU * gs->statesz, CL_MEM_READ_WRITE);
			devbufensure(&gdnconvbak, (size_t)MTP_MAX_DRAFT_GPU * gs->convsz, CL_MEM_READ_WRITE);
			gpuvrambytes += (long long)((gdnstatebak.cap + gdnconvbak.cap) - oldcap);
		}
	}
	if(gpuvramtotal > 0 && gpuvrambytes > (gpuvramtotal * 85) / 100)
		fprintf(stderr, "gpu_ocl: warning: %.2f / %.2f GiB VRAM allocated across %d session(s); eviction may cause GPU timeouts\n",
			(double)gpuvrambytes / (1024.0 * 1024.0 * 1024.0),
			(double)gpuvramtotal / (1024.0 * 1024.0 * 1024.0), nused + 1);
	/* In-order queue guarantees zero_dev_buf completes before any kernel on this session; avoid stalling srvproc on clFinish. */
	gpuflush("gpusessioninit clFlush");
	pthread_mutex_unlock(&gpulock);
	return sid;
}

void
gpusessionreset(int sessid)
{
	GpuSession *gs;

	if(!gpuenabled || sessid <= 0)
		return;
	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];
	zero_dev_buf(gs->gdn_state, gs->statesz);
	zero_dev_buf(gs->gdn_conv, gs->convsz);
	gpuflush("gpusessionreset clFlush");
	pthread_mutex_unlock(&gpulock);
}

void
gpusessionfree(int sessid)
{
	GpuSession *gs;
	cl_mem bufs[6];
	int i;

	if(!gpuenabled || sessid <= 0)
		return;
	assert(sessid <= MAXGPUSESSIONS);
	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];
	if(!gs->used){
		pthread_mutex_unlock(&gpulock);
		return;
	}
	bufs[0] = gs->kcache; bufs[1] = gs->vcache;
	bufs[2] = gs->mtp_kcache; bufs[3] = gs->mtp_vcache;
	bufs[4] = gs->gdn_state; bufs[5] = gs->gdn_conv;
	for(i = 0; i < 6; i++)
		if(bufs[i])
			clReleaseMemObject(bufs[i]);
	gpuvrambytes -= gs->vrambytes;
	memset(gs, 0, sizeof(*gs));
	pthread_mutex_unlock(&gpulock);
}

static void
gpusnapxfer(int sessid, float *gdnstate, long long statesz, float *gdnconv, long long convsz, int tohost)
{
	GpuSession *gs;

	if(!gpuenabled || sessid <= 0)
		return;
	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];
	if(gdnstate != NULL && gs->gdn_state != NULL && statesz > 0){
		if(tohost) clread(gs->gdn_state, CL_TRUE, 0, (size_t)statesz, gdnstate, "gpusnapsave gdn_state");
		else clwrite(gs->gdn_state, CL_TRUE, 0, (size_t)statesz, gdnstate, "gpusnaprestore gdn_state");
	}
	if(gdnconv != NULL && gs->gdn_conv != NULL && convsz > 0){
		if(tohost) clread(gs->gdn_conv, CL_TRUE, 0, (size_t)convsz, gdnconv, "gpusnapsave gdn_conv");
		else clwrite(gs->gdn_conv, CL_TRUE, 0, (size_t)convsz, gdnconv, "gpusnaprestore gdn_conv");
	}
	pthread_mutex_unlock(&gpulock);
}

void
gpusnapsave(int sessid, float *gdnstate, long long statesz, float *gdnconv, long long convsz)
{
	gpusnapxfer(sessid, gdnstate, statesz, gdnconv, convsz, 1);
}

void
gpusnaprestore(int sessid, float *gdnstate, long long statesz, float *gdnconv, long long convsz)
{
	gpusnapxfer(sessid, gdnstate, statesz, gdnconv, convsz, 0);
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
	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];
	if(gs->has_bak && gdnstatebak.mem != NULL && gs->statesz > 0){
		err = clEnqueueCopyBuffer(gpuq, gdnstatebak.mem, gs->gdn_state, (size_t)slot * gs->statesz, 0, gs->statesz, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("gpugdnrollback gdn_state", err);
	}
	if(gs->has_bak && gdnconvbak.mem != NULL && gs->convsz > 0){
		err = clEnqueueCopyBuffer(gpuq, gdnconvbak.mem, gs->gdn_conv, (size_t)slot * gs->convsz, 0, gs->convsz, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("gpugdnrollback gdn_conv", err);
	}
	pthread_mutex_unlock(&gpulock);
}

static void
kvslicecopy(cl_mem kbuf, cl_mem vbuf, uint16_t *kvpacked, int nlayers, int nkvheads, int maxseq, int dhead, int npos, int tohost)
{
	size_t stride, span, off, hoff;
	int i, n;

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
			clread(kbuf, CL_FALSE, off, span, (unsigned char *)kvpacked + hoff, "kvslicecopy k read");
			clread(vbuf, CL_FALSE, off, span, (unsigned char *)kvpacked + hoff + span, "kvslicecopy v read");
		} else {
			clwrite(kbuf, CL_FALSE, off, span, (const unsigned char *)kvpacked + hoff, "kvslicecopy k write");
			clwrite(vbuf, CL_FALSE, off, span, (const unsigned char *)kvpacked + hoff + span, "kvslicecopy v write");
		}
	}
}

static void
gpusnapkvxfer(int sessid, uint16_t *kvpacked, uint16_t *mtpkvpacked, int npos, int mtp_npos, int tohost)
{
	GpuModelCfg *m = &gpumodel;
	GpuSession *gs;

	if(!gpuenabled || sessid <= 0 || npos <= 0)
		return;
	assert(sessid <= MAXGPUSESSIONS);
	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];
	kvslicecopy(gs->kcache, gs->vcache, kvpacked, gs->nfull, m->nkvheads, gs->maxseq, m->dhead, npos, tohost);
	if(mtp_npos > 0)
		kvslicecopy(gs->mtp_kcache, gs->mtp_vcache, mtpkvpacked, m->mtpnlayers, m->nkvheads, gs->maxseq, m->dhead, mtp_npos, tohost);
	gpufinish("gpusnapkvxfer clFinish");
	pthread_mutex_unlock(&gpulock);
}

void
gpusnapkvsave(int sessid, uint16_t *kvpacked, uint16_t *mtpkvpacked, int npos, int mtp_npos)
{
	gpusnapkvxfer(sessid, kvpacked, mtpkvpacked, npos, mtp_npos, 1);
}

void
gpusnapkvrestore(int sessid, uint16_t *kvpacked, uint16_t *mtpkvpacked, int npos, int mtp_npos)
{
	gpusnapkvxfer(sessid, kvpacked, mtpkvpacked, npos, mtp_npos, 0);
}

static cl_mem
gpubuf(int id)
{
	return (id > 0) ? gputensors[id - 1].buf : buf_dummy;
}

static void
enqrmsnorm(cl_mem outf32, cl_mem outq8, cl_mem inbuf, int idw, int dim, float eps, int ntok, int writef32, int writeq8)
{
	cl_mem wbuf = gpubuf(idw);
	size_t gsz[2] = { 256, (size_t)ntok };
	size_t lsz[2] = { 256, 1 };
	ClArg a[] = { AMEM(outf32), AMEM(outq8), AMEM(inbuf), AMEM(wbuf), AINT(dim), AFLT(eps), AINT(writef32), AINT(writeq8) };

	cllaunch(k_rmsnorm_quant, "rmsnorm_quant", 2, gsz, lsz, a, 8, NULL);
}

static void
enqhcread(cl_mem outf32, cl_mem outq8, cl_mem inbuf, int idnorm, int iddown, int idup, int idinj, int ntok, int writef32, int writeq8)
{
	GpuModelCfg *m = &gpumodel;
	int hcc = m->hccount;
	int hcdim = hcc * m->dmodel;
	float invhc = 1.0f / (float)hcc;
	int nsbhc = (hcdim + 127) >> 7;
	int nsbmid = (m->hclowrank + 127) >> 7;
	int nsbd = (m->dmodel + 127) >> 7;
	cl_mem wnorm = gpubuf(idnorm);

	assert(hcc > 0 && m->hclowrank > 0 && (m->dmodel & 127) == 0);
	devbufensure(&devhcnorm, (size_t)ntok * (size_t)hcdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devhcq8, (size_t)ntok * (size_t)nsbhc * V3XACTSZ, CL_MEM_READ_WRITE);
	devbufensure(&devhcmid, (size_t)ntok * (size_t)m->hclowrank * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devhcgate, (size_t)ntok * (size_t)hcdim * sizeof(float), CL_MEM_READ_WRITE);
	if(idinj > 0)
		devbufensure(&devhcinj, (size_t)ntok * (size_t)hcc * sizeof(float), CL_MEM_READ_WRITE);

	{
		size_t gsz[2] = { 256, (size_t)ntok * (size_t)hcc };
		size_t lsz[2] = { 256, 1 };
		ClArg a[] = { AMEM(devhcnorm.mem), AMEM(devhcq8.mem), AMEM(inbuf), AMEM(wnorm), AINT(m->dmodel), AINT(hcc), AFLT(m->eps) };
		cllaunch(k_hc_group_rmsnorm_quant, "hc_group_rmsnorm_quant", 2, gsz, lsz, a, 7, NULL);
	}
	enqueuegemm(devhcmid.mem, m->hclowrank, &gputensors[iddown - 1], devhcq8.mem, ntok, 0, m->hclowrank);
	if(idinj > 0){
		cl_mem winj = gpubuf(idinj);
		size_t gsz[2] = { (size_t)hcc * 256, (size_t)ntok };
		size_t lsz[2] = { 256, 1 };
		ClArg a[] = { AMEM(devhcinj.mem), AMEM(devhcnorm.mem), AMEM(winj), AINT(hcdim), AINT(hcc), AFLT(invhc) };
		cllaunch(k_hc_inject_weights, "hc_inject_weights", 2, gsz, lsz, a, 6, NULL);
	}
	{
		size_t gsz[2] = { (size_t)nsbmid * 32, (size_t)ntok };
		size_t lsz[2] = { 32, 1 };
		ClArg a[] = { AMEM(devhcq8.mem), AMEM(devhcmid.mem), AINT(m->hclowrank), AFLT(invhc) };
		cllaunch(k_hc_silu_scale_quant, "hc_silu_scale_quant", 2, gsz, lsz, a, 4, NULL);
	}
	enqueuegemm(devhcgate.mem, hcdim, &gputensors[idup - 1], devhcq8.mem, ntok, 0, hcdim);
	{
		size_t gsz[2] = { (size_t)nsbd * 32, (size_t)ntok };
		size_t lsz[2] = { 32, 1 };
		ClArg a[] = { AMEM(outf32), AMEM(outq8), AMEM(devhcgate.mem), AMEM(devhcnorm.mem), AINT(m->dmodel), AINT(hcc), AFLT(invhc), AINT(writef32), AINT(writeq8) };
		cllaunch(k_hc_mix_reduce_quant, "hc_mix_reduce_quant", 2, gsz, lsz, a, 9, NULL);
	}
}

static void
enqhcadd(cl_mem xbuf, cl_mem ybuf, cl_mem injbuf, int dim, int hccount, int ntok)
{
	size_t gsz[2] = { ((size_t)dim + 255) & ~255UL, (size_t)ntok };
	size_t lsz[2] = { 256, 1 };
	ClArg a[] = { AMEM(xbuf), AMEM(ybuf), AMEM(injbuf), AINT(dim), AINT(hccount), AINT(ntok) };

	cllaunch(k_hc_inject_add, "hc_inject_add", 2, gsz, lsz, a, 6, NULL);
}

static void
enqquantv3(cl_mem dstq8, cl_mem srcf32, int cols, int ntok)
{
	int nsb = (cols + 127) >> 7;
	size_t gsz[2] = { (size_t)nsb * 32, (size_t)ntok };
	size_t lsz[2] = { 32, 1 };
	ClArg a[] = { AMEM(dstq8), AMEM(srcf32), AINT(cols) };

	cllaunch(k_quant_v3, "quant_v3", 2, gsz, lsz, a, 3, NULL);
}

static void
enqgemvab(cl_mem outa, cl_mem outb, int idwa, int idwb, cl_mem xbuf, int rows, int cols, int ntok)
{
	cl_mem wabuf = gpubuf(idwa);
	cl_mem wbbuf = gpubuf(idwb);
	size_t gsz[2] = { (size_t)(rows * 2) * 32, (size_t)ntok };
	size_t lsz[2] = { 32, 1 };
	ClArg a[] = { AMEM(outa), AMEM(outb), AMEM(wabuf), AMEM(wbbuf), AMEM(xbuf), AINT(rows), AINT(cols) };

	assert((cols & 3) == 0);
	cllaunch(k_gemv_f32_ab, "gemvf32ab", 2, gsz, lsz, a, 7, NULL);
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
attncorerun(cl_mem kc, cl_mem vc, int fidx, int maxseq, int startpos, int ntok, cl_event *evout)
{
	GpuModelCfg *m = &gpumodel;
	int gqa, nwgq, qperkv, nkvgroups, useflash, slice, tokoff;

	assert(m->dhead == 64 || m->dhead == 128 || m->dhead == 256);
	assert(m->nkvheads > 0 && (m->nheads % m->nkvheads) == 0);
	gqa = m->nheads / m->nkvheads;
	nwgq = (gqa <= 8) ? gqa : 8;
	qperkv = (gqa + nwgq - 1) / nwgq;
	nkvgroups = m->nkvheads * qperkv;
	useflash = (ntok >= 4 && (size_t)(32 * nwgq) <= attnflashmaxwg);

	/*
	 * Slice large flashattention prefills into ~10-20 ms dispatches with clFlush between slices
	 * so Intel Xe preemption (preempt_timeout_us = 640 ms) never stalls on a single long walker.
	 */
	slice = (useflash && ntok > ATTNFLASHSLICE && (long long)ntok * (long long)(startpos + ntok) > ATTNFLASHWORKCAP)
		? ATTNFLASHSLICE : ntok;
	if(slice < ntok)
		gpuflush("attncorerun pre");

	for(tokoff = 0; tokoff < ntok; tokoff += slice){
		int cur = (tokoff + slice <= ntok) ? slice : (ntok - tokoff);
		int cursp = startpos + tokoff;
		int nsplits, ntsg, btok, ntoktiles;
		cl_event *curev = (tokoff + cur == ntok) ? evout : NULL;
		size_t nparts;
		cl_mem pml, pacc;

		if(useflash){
			int maxtsg = (int)(attnflashmaxwg / (size_t)(32 * nwgq));
			int ntpairs = (cur + 1) >> 1;
			if(maxtsg > 4)
				maxtsg = 4;
			if(maxtsg < 1)
				maxtsg = 1;
			ntsg = (ntpairs < maxtsg) ? ntpairs : maxtsg;
			if(ntsg < 1)
				ntsg = 1;
			btok = ntsg * 2;
			ntoktiles = (cur + btok - 1) / btok;
			nsplits = attnspcount(cursp + cur, nkvgroups, ntoktiles);
		} else {
			ntsg = 1;
			ntoktiles = cur;
			nsplits = attnspcount(cursp + cur, nkvgroups, cur);
		}

		if(nsplits > 1){
			nparts = (size_t)cur * (size_t)m->nheads * (size_t)nsplits;
			pml = devbufensure(&devattnml, nparts * 2 * sizeof(float), CL_MEM_READ_WRITE);
			pacc = devbufensure(&devattnacc, nparts * (size_t)m->dhead * sizeof(float), CL_MEM_READ_WRITE);
		} else {
			pml = buf_dummy;
			pacc = buf_dummy;
		}

		if(useflash){
			size_t gsz[3] = { (size_t)nsplits * 32, (size_t)nkvgroups * (size_t)nwgq, (size_t)ntoktiles * (size_t)ntsg };
			size_t lsz[3] = { 32, (size_t)nwgq, (size_t)ntsg };
			ClArg a[] = {
				AMEM(devgy.mem), AMEM(pml), AMEM(pacc), AMEM(devq.mem), AMEM(scratcho1.mem),
				AMEM(kc), AMEM(vc), AINT(fidx), AINT(m->nheads), AINT(m->nkvheads), AINT(m->dhead),
				AINT(maxseq), AINT(m->attngate), AINT(cursp), AINT(nsplits), AINT(qperkv), AINT(cur), AINT(tokoff),
			};
			cllaunch(kattnflash, "attnflash", 3, gsz, lsz, a, 18, (nsplits == 1) ? curev : NULL);
		} else {
			size_t gsz[3] = { (size_t)nsplits * 32, (size_t)nkvgroups * (size_t)nwgq, (size_t)cur };
			size_t lsz[3] = { 32, (size_t)nwgq, 1 };
			ClArg a[] = {
				AMEM(devgy.mem), AMEM(pml), AMEM(pacc), AMEM(devq.mem), AMEM(scratcho1.mem),
				AMEM(kc), AMEM(vc), AINT(fidx), AINT(m->nheads), AINT(m->nkvheads), AINT(m->dhead),
				AINT(maxseq), AINT(m->attngate), AINT(cursp), AINT(nsplits), AINT(qperkv),
			};
			cllaunch(kattncoresplit, "attncoresplit", 3, gsz, lsz, a, 16, (nsplits == 1) ? curev : NULL);
		}

		if(nsplits > 1){
			size_t gsz[3] = { (size_t)m->dhead, (size_t)m->nheads, (size_t)cur };
			size_t lsz[3] = { (size_t)m->dhead, 1, 1 };
			ClArg a[] = {
				AMEM(devgy.mem), AMEM(pml), AMEM(pacc), AMEM(scratcho1.mem),
				AINT(m->nheads), AINT(m->dhead), AINT(m->attngate), AINT(nsplits), AINT(tokoff),
			};
			cllaunch(kattncorereduce, "attncorereduce", 3, gsz, lsz, a, 9, curev);
		}
		if(slice < ntok)
			gpuflush("attncorerun slice");
	}
}

static void
enqsharedasync(GpuLayerCfg *lc, cl_mem xq8buf, int ntok)
{
	GpuTensor *gw1 = &gputensors[lc->shw1 - 1];
	GpuTensor *gw3 = &gputensors[lc->shw3 - 1];
	GpuTensor *gw2 = &gputensors[lc->shw2 - 1];
	int sdim = gw1->rows;
	int nsb = (sdim + 127) >> 7;
	size_t hbbytes = (size_t)ntok * (size_t)sdim * sizeof(float);
	size_t hbq8bytes = (size_t)ntok * (size_t)nsb * V3XACTSZ;
	size_t outbytes = (size_t)ntok * (size_t)gw2->rows * sizeof(float);
	size_t gsz[2] = { (size_t)nsb * 32, (size_t)ntok };
	size_t lsz[2] = { 32, 1 };

	devbufensure(&scratchhb1, hbbytes, CL_MEM_READ_WRITE);
	devbufensure(&scratchhb3, hbbytes, CL_MEM_READ_WRITE);
	devbufensure(&scratchhbq8, hbq8bytes, CL_MEM_READ_WRITE);
	devbufensure(&scratchshout, outbytes, CL_MEM_WRITE_ONLY);

	enqueuegemm(scratchhb1.mem, sdim, gw1, xq8buf, ntok, 0, sdim);
	enqueuegemm(scratchhb3.mem, sdim, gw3, xq8buf, ntok, 0, sdim);
	{
		ClArg a[] = { AMEM(scratchhbq8.mem), AMEM(scratchhb1.mem), AMEM(scratchhb3.mem), AINT(sdim) };
		cllaunch(k_swiglu_quant, "swiglu_rht32_quant", 2, gsz, lsz, a, 4, NULL);
	}
	enqueuegemm(scratchshout.mem, gw2->rows, gw2, scratchhbq8.mem, ntok, 0, gw2->rows);
}

static void
finishffnprep(GpuLayerCfg *lc, int ntok, float *xbout, void *xbq8out, int xbq8stride)
{
	GpuModelCfg *m = &gpumodel;
	int nsb = (m->dmodel + 127) >> 7;
	size_t xbbytes = (size_t)ntok * (size_t)m->dmodel * sizeof(float);
	size_t q8row = (size_t)nsb * V3XACTSZ;
	size_t q8tot = (size_t)ntok * q8row;
	cl_event evread = NULL;
	cl_int err;

	devbufensure(&devxb, xbbytes, CL_MEM_READ_WRITE);
	devbufensure(&scratchx, q8tot, CL_MEM_READ_WRITE);

	if(m->hccount > 0)
		enqhcread(devxb.mem, scratchx.mem, devx.mem, lc->mlphcnorm, lc->mlphcdown, lc->mlphcup, lc->mlphcinj, ntok, 1, 1);
	else
		enqrmsnorm(devxb.mem, scratchx.mem, devx.mem, lc->rmsffn, m->dmodel, m->eps, ntok, 1, 1);

	err = clEnqueueReadBuffer(gpuq, devxb.mem, CL_FALSE, 0, xbbytes, xbout, 0, NULL, NULL);
	if(err != CL_SUCCESS) cldie("finishffnprep read xb", err);
	if(ntok == 1 || (size_t)xbq8stride == q8row){
		err = clEnqueueReadBuffer(gpuq, scratchx.mem, CL_FALSE, 0, q8tot, xbq8out, 0, NULL, &evread);
		if(err != CL_SUCCESS) cldie("finishffnprep read xbq8", err);
	} else {
		ensurehostx(q8tot);
		err = clEnqueueReadBuffer(gpuq, scratchx.mem, CL_FALSE, 0, q8tot, host_xbuf, 0, NULL, &evread);
		if(err != CL_SUCCESS) cldie("finishffnprep read xbq8 bounce", err);
	}
	/* Flush readback batch before enqueuing shared_expert so evread completes immediately. */
	gpuflush("finishffnprep read flush");

	if(lc->shw1 > 0 && lc->shw3 > 0 && lc->shw2 > 0){
		enqsharedasync(lc, scratchx.mem, ntok);
		gpuflush("finishffnprep shared flush");
	}
	/* Release gpulock before waiting so 9P session init/free does not stall behind layer execution. */
	pthread_mutex_unlock(&gpulock);
	err = clWaitForEvents(1, &evread);
	clReleaseEvent(evread);
	if(err != CL_SUCCESS)
		cldie("finishffnprep clWaitForEvents", err);

	if(ntok > 1 && (size_t)xbq8stride != q8row){
		int t;
		for(t = 0; t < ntok; t++)
			memcpy((unsigned char*)xbq8out + (size_t)t * (size_t)xbq8stride, host_xbuf + (size_t)t * q8row, q8row);
	}
}

void
gpuxupload(float *x, int dmodel, int ntok)
{
	GpuModelCfg *m = &gpumodel;
	size_t bytes = (size_t)ntok * (size_t)dmodel * sizeof(float);
	cl_int err;

	pthread_mutex_lock(&gpulock);
	if(m->hccount > 0){
		size_t gsz[2] = { ((size_t)dmodel + 255) & ~255UL, (size_t)ntok };
		size_t lsz[2] = { 256, 1 };
		ClArg a[] = { AMEM(devx.mem), AMEM(devxb.mem), AINT(dmodel), AINT(m->hccount), AINT(ntok) };

		devbufensure(&devxb, bytes, CL_MEM_READ_WRITE);
		devbufensure(&devx, bytes * (size_t)m->hccount, CL_MEM_READ_WRITE);
		err = clEnqueueWriteBuffer(gpuq, devxb.mem, CL_TRUE, 0, bytes, x, 0, NULL, NULL);
		if(err != CL_SUCCESS){
			pthread_mutex_unlock(&gpulock);
			cldie("gpuxupload", err);
		}
		cllaunch(k_hc_expand, "hc_expand", 2, gsz, lsz, a, 5, NULL);
		pthread_mutex_unlock(&gpulock);
		return;
	}
	devbufensure(&devx, bytes, CL_MEM_READ_WRITE);
	err = clEnqueueWriteBuffer(gpuq, devx.mem, CL_TRUE, 0, bytes, x, 0, NULL, NULL);
	pthread_mutex_unlock(&gpulock);
	if(err != CL_SUCCESS) cldie("gpuxupload", err);
}

void
gpugdnlayer(int sessid, int layer, int lidx, int ntok, int verify, float *xbout, void *xbq8out, int xbq8stride)
{
	GpuSession *gs;
	GpuModelCfg *m = &gpumodel;
	GpuLayerCfg *lc = &gpulayers[layer];
	int nsbd = (m->dmodel + 127) >> 7;
	int nsbv = (m->valdim + 127) >> 7;

	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];

	devbufensure(&devxb, (size_t)ntok * (size_t)m->dmodel * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&scratchx, (size_t)ntok * (size_t)nsbd * V3XACTSZ, CL_MEM_READ_WRITE);
	devbufensure(&scratcho1, (size_t)ntok * (size_t)m->convdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&scratcho2, (size_t)ntok * (size_t)m->valdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devga, (size_t)ntok * (size_t)m->nvheads * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devgb, (size_t)ntok * (size_t)m->nvheads * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devgy, (size_t)ntok * (size_t)m->valdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devyq8, (size_t)ntok * (size_t)nsbv * V3XACTSZ, CL_MEM_READ_WRITE);
	devbufensure(&scratcho3, (size_t)ntok * (size_t)m->dmodel * sizeof(float), CL_MEM_READ_WRITE);

	if(m->hccount > 0)
		enqhcread(devxb.mem, scratchx.mem, devx.mem, lc->attnhcnorm, lc->attnhcdown, lc->attnhcup, lc->attnhcinj, ntok, 1, 1);
	else
		enqrmsnorm(devxb.mem, scratchx.mem, devx.mem, lc->rmsatt, m->dmodel, m->eps, ntok, 1, 1);

	enqueuegemm_qkv(scratcho1.mem, m->convdim, &gputensors[lc->qkv - 1],
		scratcho2.mem, m->valdim, &gputensors[lc->z - 1],
		buf_dummy, 0, NULL, scratchx.mem, ntok);
	enqgemvab(devga.mem, devgb.mem, lc->a, lc->b, devxb.mem, m->nvheads, m->dmodel, ntok);

	assert(!verify || ntok - 1 <= MTP_MAX_DRAFT_GPU);
	{
		cl_mem cwbuf = gpubuf(lc->convw);
		cl_mem cbak = (gs->has_bak && gdnconvbak.mem != NULL) ? gdnconvbak.mem : buf_dummy;
		cl_ulong lidxoff = (cl_ulong)lidx * (cl_ulong)m->convdim * (cl_ulong)(m->K - 1);
		cl_ulong totconv = (cl_ulong)gs->nlinear * (cl_ulong)m->convdim * (cl_ulong)(m->K - 1);
		int vflag = (verify && gs->has_bak && gdnconvbak.mem != NULL) ? 1 : 0;
		size_t gsz = ((size_t)m->convdim + 255) & ~255UL;
		size_t lsz = 256;
		ClArg a[] = {
			AMEM(scratcho1.mem), AMEM(gs->gdn_conv), AMEM(cwbuf), AMEM(cbak),
			AU64(lidxoff), AU64(totconv), AINT(m->convdim), AINT(m->K), AINT(ntok), AINT(vflag),
		};
		cllaunch(k_gdn_conv1d, "gdn_conv1d", 1, &gsz, &lsz, a, 10, NULL);
	}

	assert(m->dk <= 128 && (m->dk & 15) == 0);
	{
		cl_mem sbak = (gs->has_bak && gdnstatebak.mem != NULL) ? gdnstatebak.mem : buf_dummy;
		cl_mem dtbuf = gpubuf(lc->dtbias);
		cl_mem albuf = gpubuf(lc->alog);
		cl_mem lnbuf = gpubuf(lc->linnorm);
		int vflag = (verify && gs->has_bak && gdnstatebak.mem != NULL) ? 1 : 0;
		size_t gsz[2] = { (size_t)m->dv, (size_t)m->nvheads };
		size_t lsz[2] = { 16, 1 };
		ClArg a[] = {
			AMEM(gs->gdn_state), AMEM(sbak), AMEM(scratcho1.mem), AMEM(devga.mem), AMEM(devgb.mem),
			AMEM(dtbuf), AMEM(albuf), AMEM(devgy.mem),
			AINT(lidx), AINT(gs->nlinear), AINT(m->convdim), AINT(m->valdim),
			AINT(m->nvheads), AINT(m->dk), AINT(m->dv), AINT(ntok), AINT(vflag),
		};
		cllaunch(k_gdn_rec_panel, "gdn_rec_panel", 2, gsz, lsz, a, 17, NULL);

		{
			size_t ngsz[2] = { (size_t)m->nvheads * 32, (size_t)ntok };
			size_t nlsz[2] = { 32, 1 };
			ClArg na[] = { AMEM(devyq8.mem), AMEM(devgy.mem), AMEM(scratcho2.mem), AMEM(lnbuf), AINT(m->valdim), AINT(m->nvheads), AFLT(m->eps), AINT(m->gdnsigmoid) };
			cllaunch(k_gdn_gated_norm_quant, "gdn_gated_norm_quant", 2, ngsz, nlsz, na, 8, NULL);
		}
	}

	if(m->hccount > 0){
		enqueuegemm_ex(scratcho3.mem, m->dmodel, &gputensors[lc->outproj - 1], devyq8.mem, ntok, 0, m->dmodel, 0);
		enqhcadd(devx.mem, scratcho3.mem, devhcinj.mem, m->dmodel, m->hccount, ntok);
	} else {
		enqueuegemm_ex(devx.mem, m->dmodel, &gputensors[lc->outproj - 1], devyq8.mem, ntok, 0, m->dmodel, 1);
	}

	finishffnprep(lc, ntok, xbout, xbq8out, xbq8stride);
}

void
gpuattnlayer(int sessid, int layer, int fidx, int ismtp, int startpos, int ntok, float *xbout, void *xbq8out, int xbq8stride)
{
	GpuSession *gs;
	GpuModelCfg *m = &gpumodel;
	GpuLayerCfg *lc = ismtp ? &gpumtplayers[layer] : &gpulayers[layer];
	cl_mem kc, vc;
	int qdim = m->nheads * m->dhead;
	int qindim = m->attngate ? 2 * qdim : qdim;
	int kvdim = m->nkvheads * m->dhead;
	int nsbd = (m->dmodel + 127) >> 7;
	int nsbq = (qdim + 127) >> 7;
	int flags = (lc->qnorm > 0 ? 1 : 0) | (lc->knorm > 0 ? 2 : 0) |
		(lc->bq > 0 ? 4 : 0) | (lc->bk > 0 ? 8 : 0) | (lc->bv > 0 ? 16 : 0);

	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];
	kc = ismtp ? gs->mtp_kcache : gs->kcache;
	vc = ismtp ? gs->mtp_vcache : gs->vcache;

	devbufensure(&devxb, (size_t)ntok * (size_t)m->dmodel * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&scratchx, (size_t)ntok * (size_t)nsbd * V3XACTSZ, CL_MEM_READ_WRITE);
	devbufensure(&scratcho1, (size_t)ntok * (size_t)qindim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&scratcho2, (size_t)ntok * (size_t)kvdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&scratcho3, (size_t)ntok * (size_t)kvdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devq, (size_t)ntok * (size_t)qdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devgy, (size_t)ntok * (size_t)qdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devyq8, (size_t)ntok * (size_t)nsbq * V3XACTSZ, CL_MEM_READ_WRITE);

	if(m->hccount > 0)
		enqhcread(devxb.mem, scratchx.mem, devx.mem, lc->attnhcnorm, lc->attnhcdown, lc->attnhcup, lc->attnhcinj, ntok, 0, 1);
	else
		enqrmsnorm(devxb.mem, scratchx.mem, devx.mem, lc->rmsatt, m->dmodel, m->eps, ntok, 0, 1);

	enqueuegemm_qkv(scratcho1.mem, qindim, &gputensors[lc->wq - 1],
		scratcho2.mem, kvdim, &gputensors[lc->wk - 1],
		scratcho3.mem, kvdim, &gputensors[lc->wv - 1], scratchx.mem, ntok);

	{
		cl_mem qnbuf = gpubuf(lc->qnorm), knbuf = gpubuf(lc->knorm);
		cl_mem bqbuf = gpubuf(lc->bq), bkbuf = gpubuf(lc->bk), bvbuf = gpubuf(lc->bv);
		cl_mem rcbuf = gpubuf(m->ropecos), rsbuf = gpubuf(m->ropesin);
		size_t gsz[2] = { (size_t)(m->nheads + m->nkvheads) * (size_t)m->dhead, (size_t)ntok };
		size_t lsz[2] = { (size_t)m->dhead, 1 };
		ClArg a[] = {
			AMEM(devq.mem), AMEM(scratcho1.mem), AMEM(scratcho2.mem), AMEM(scratcho3.mem),
			AMEM(kc), AMEM(vc), AMEM(qnbuf), AMEM(knbuf), AMEM(bqbuf), AMEM(bkbuf), AMEM(bvbuf),
			AMEM(rcbuf), AMEM(rsbuf), AINT(fidx), AINT(m->nheads), AINT(m->nkvheads),
			AINT(m->dhead), AINT(m->ropedim), AINT(gs->maxseq), AINT(m->attngate),
			AINT(flags), AFLT(m->eps), AINT(startpos),
		};
		cllaunch(k_attn_norm_rope_kv, "attn_norm_rope_kv", 2, gsz, lsz, a, 23, NULL);
	}

	attncorerun(kc, vc, fidx, gs->maxseq, startpos, ntok, NULL);

	enqquantv3(devyq8.mem, devgy.mem, qdim, ntok);
	if(m->hccount > 0){
		enqueuegemm_ex(devxb.mem, m->dmodel, &gputensors[lc->wo - 1], devyq8.mem, ntok, 0, m->dmodel, 0);
		enqhcadd(devx.mem, devxb.mem, devhcinj.mem, m->dmodel, m->hccount, ntok);
	} else {
		enqueuegemm_ex(devx.mem, m->dmodel, &gputensors[lc->wo - 1], devyq8.mem, ntok, 0, m->dmodel, 1);
	}

	finishffnprep(lc, ntok, xbout, xbq8out, xbq8stride);
}

void
gpumoecommit(float *moedelta, float *shgate, int hasshared, int dmodel, int ntok)
{
	GpuModelCfg *m = &gpumodel;
	size_t mbytes = (size_t)ntok * (size_t)dmodel * sizeof(float);
	size_t gbytes = (size_t)ntok * sizeof(float);
	size_t gsz[2] = { ((size_t)dmodel + 255) & ~255UL, (size_t)ntok };
	size_t lsz[2] = { 256, 1 };
	cl_mem shbuf;
	cl_int err;

	pthread_mutex_lock(&gpulock);
	shbuf = hasshared ? scratchshout.mem : buf_dummy;
	devbufensure(&devmoe, mbytes, CL_MEM_READ_ONLY);
	devbufensure(&devshgate, gbytes, CL_MEM_READ_ONLY);
	err = clEnqueueWriteBuffer(gpuq, devmoe.mem, CL_FALSE, 0, mbytes, moedelta, 0, NULL, NULL);
	if(err != CL_SUCCESS) cldie("gpumoecommit write moe", err);
	if(hasshared){
		err = clEnqueueWriteBuffer(gpuq, devshgate.mem, CL_FALSE, 0, gbytes, shgate, 0, NULL, NULL);
		if(err != CL_SUCCESS) cldie("gpumoecommit write shgate", err);
	}
	if(m->hccount > 0){
		ClArg a[] = { AMEM(devx.mem), AMEM(devmoe.mem), AMEM(shbuf), AMEM(devshgate.mem), AMEM(devhcinj.mem), AINT(hasshared), AINT(dmodel), AINT(m->hccount), AINT(ntok) };
		cllaunch(k_hc_vec_add_moe_shared, "hc_vec_add_moe_shared", 2, gsz, lsz, a, 9, NULL);
	} else {
		ClArg a[] = { AMEM(devx.mem), AMEM(devmoe.mem), AMEM(shbuf), AMEM(devshgate.mem), AINT(hasshared), AINT(dmodel), AINT(ntok) };
		cllaunch(k_vec_add_moe_shared, "vec_add_moe_shared", 2, gsz, lsz, a, 7, NULL);
	}
	pthread_mutex_unlock(&gpulock);
}

static void
clsargmaxreduce(int na, int nb, int r0b, int ntok, int wantp1, int *argmaxout, float *p1out)
{
	int nparts = 128, r0a = 0, t, i;
	cl_mem o1 = (na > 0) ? scratcho1.mem : buf_dummy;
	cl_mem o2 = (nb > 0) ? scratcho2.mem : buf_dummy;
	float hmax[16 * 128], hsum[128];
	int hidx[16 * 128];
	size_t gsz[2] = { (size_t)nparts * 256, (size_t)ntok };
	size_t lsz[2] = { 256, 1 };
	ClArg ma[] = { AMEM(o1), AINT(na), AINT(r0a), AMEM(o2), AINT(nb), AINT(r0b), AMEM(dev_rmax), AMEM(dev_ridx) };
	cl_int err;

	cllaunch(k_logits_max, "logits_reduce_max", 2, gsz, lsz, ma, 8, NULL);
	if(wantp1 && ntok == 1){
		size_t pgsz = (size_t)nparts * 256, plsz = 256;
		ClArg pa[] = { AMEM(o1), AINT(na), AMEM(o2), AINT(nb), AMEM(dev_rmax), AINT(nparts), AMEM(dev_rsum) };
		cllaunch(k_logits_p1, "logits_reduce_p1", 1, &pgsz, &plsz, pa, 7, NULL);
		err = clEnqueueReadBuffer(gpuq, dev_rmax, CL_FALSE, 0, (size_t)nparts * sizeof(float), hmax, 0, NULL, NULL);
		err |= clEnqueueReadBuffer(gpuq, dev_ridx, CL_FALSE, 0, (size_t)nparts * sizeof(int), hidx, 0, NULL, NULL);
		err |= clEnqueueReadBuffer(gpuq, dev_rsum, CL_TRUE, 0, (size_t)nparts * sizeof(float), hsum, 0, NULL, NULL);
	} else {
		err = clEnqueueReadBuffer(gpuq, dev_rmax, CL_FALSE, 0, (size_t)ntok * (size_t)nparts * sizeof(float), hmax, 0, NULL, NULL);
		err |= clEnqueueReadBuffer(gpuq, dev_ridx, CL_TRUE, 0, (size_t)ntok * (size_t)nparts * sizeof(int), hidx, 0, NULL, NULL);
	}
	if(err != CL_SUCCESS)
		cldie("clsargmaxreduce read", err);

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
		argmaxout[t] = bi;
	}
	if(wantp1 && ntok == 1 && p1out != NULL){
		float sumexp = 0.0f;
		for(i = 0; i < nparts; i++)
			sumexp += hsum[i];
		*p1out = (sumexp > 0.0f) ? (1.0f / sumexp) : 1.0f;
	}
}

void
gpufinalnormcls(int ismtp, int ntok, int r1a, int r0b, int r1b, int argmax, int wantp1, float *xbout, float *logitsout, int *argmaxout, float *p1out)
{
	GpuModelCfg *m = &gpumodel;
	int rmsid = ismtp ? m->mtpnorm : m->rmsfinal;
	int nsb = (m->dmodel + 127) >> 7;
	size_t xbbytes = (size_t)ntok * (size_t)m->dmodel * sizeof(float);
	int wantcls = (m->wcls > 0 && (r1a > 0 || r1b > r0b) && (argmax ? argmaxout != NULL : logitsout != NULL));
	GpuTensor *gt;
	int na, nb;
	cl_mem_flags oflags;

	pthread_mutex_lock(&gpulock);
	devbufensure(&devxb, xbbytes, CL_MEM_READ_WRITE);
	devbufensure(&scratchx, (size_t)ntok * (size_t)nsb * V3XACTSZ, CL_MEM_READ_WRITE);

	if(m->hccount > 0 && !ismtp)
		enqhcread(devxb.mem, scratchx.mem, devx.mem, m->hcmixnorm, m->hcmixdown, m->hcmixup, 0, ntok, xbout != NULL, wantcls);
	else
		enqrmsnorm(devxb.mem, scratchx.mem, devx.mem, rmsid, m->dmodel, m->eps, ntok, xbout != NULL, wantcls);
	if(xbout != NULL)
		clread(devxb.mem, CL_FALSE, 0, xbbytes, xbout, "gpufinalnormcls read xb");
	if(!wantcls){
		gpufinish("gpufinalnormcls clFinish");
		pthread_mutex_unlock(&gpulock);
		return;
	}

	gt = &gputensors[m->wcls - 1];
	na = r1a;
	nb = r1b - r0b;
	oflags = argmax ? CL_MEM_READ_WRITE : CL_MEM_WRITE_ONLY;
	clsgemmsplit(gt, ntok, 0, r1a, r0b, r1b, oflags);
	if(argmax){
		clsargmaxreduce(na, nb, r0b, ntok, wantp1, argmaxout, p1out);
		pthread_mutex_unlock(&gpulock);
		return;
	}
	clsreadsplit(logitsout, m->nvocab, ntok, 0, r1a, r0b, r1b);
	pthread_mutex_unlock(&gpulock);
}
