#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <assert.h>
#include <dirent.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>
#include "gpu.h"
#include "chonk_ocl.h"

enum {
	GPU_Q8_K64 = 5,
	GPU_Q4_K128 = 6,
	GPU_Z7_K128 = 7,
	GPU_D2_5H_K64 = 8,
	MAXGPUTENSORS = 8192,
	MAXGPUSESSIONS = 16,
	MTP_MAX_DRAFT_GPU = 8,
	MAXBATCHTOK_GPU = 64,
	V3XACTSZ = 272,
	MAXATTNSPLITS = 64,
	ATTNFLASHSLICE = 48,
	ATTNFLASHWORKCAP = 4194304,
	/* gpuvramext() subtracts measured external xe VRAM, so MAXUSAGE only reserves ~7% (~820 MiB) driver headroom. */
	MAXUSAGE = 93,
};

enum {
	SESSNBUFS = 17,
	KVCSLOTS = 1024,
	KVCTAIL = 256,
	KVCCAP = KVCSLOTS * 4 + KVCTAIL,
};

typedef struct GpuSession GpuSession;
struct GpuSession {
	int used, nfull, maxseq, capseq, nlinear, has_bak, kvprec;
	size_t statesz, convsz, pleconvsz, idxkrawsz, mtpidxkrawsz, df_kvsz, krowb, vrowb;
	cl_mem kcache, vcache;
	cl_mem mtp_kcache, mtp_vcache;
	cl_mem gdn_state, gdn_conv, pleconv;
	cl_mem idxkblk, idxkraw;
	cl_mem mtpidxkblk, mtpidxkraw, mtpidxkrawbak;
	cl_mem df_kcache, df_vcache;
	cl_mem devcblk, devcage, devcslot;
	int devcslotblks;
	int kvcdevactive;
	long long vrambytes;
	int evicted;
	int pinned;
	int kvresident;
	unsigned char *hostkcache;
	unsigned char *hostvcache;
	int *kvcblk;
	unsigned int *kvcage;
	int *kvcslot;
	int kvcmaxblks;
	unsigned int kvcstep;
	unsigned long long kvchits, kvcmisses;
	unsigned long long lastuse;
	void *hostbuf[SESSNBUFS];
	size_t bufsz[SESSNBUFS];
};

typedef struct GpuTensor GpuTensor;
struct GpuTensor {
	int kind;
	int rows;
	int cols;
	int gsize;
	int ngroups;
	long long doff;
	cl_mem buf;
};

static int gpuenabled;
static int gpuprofen;
static cl_platform_id gpuplat;
static cl_device_id gpudev;
static cl_context gpuctx;
static cl_command_queue gpuq;
static cl_command_queue gpuxferq;
static cl_command_queue gpudmaq;
static size_t gpusubalign = 256;
static cl_program gpuprog;
static cl_program gpuprog128;

static cl_kernel k_q8_t1;
static cl_kernel k_q8_t1_nosk;
static cl_kernel k_q8_t8_xmx;
static cl_kernel k_q8_t8_nosk_xmx;
static cl_kernel k_q8_t32_xmx;
static cl_kernel k_q8_qkv_t1;
static cl_kernel k_q8_qkv_t8_xmx;
static cl_kernel k_q8_qkv_t32_xmx;
static cl_kernel k_q4_t1;
static cl_kernel k_q4_t1_nosk;
static cl_kernel k_q4_t8_xmx;
static cl_kernel kq4t4nosk;
static cl_kernel k_q4_t8_nosk;
static cl_kernel k_q4_qkv_t8_xmx;
static cl_kernel kz7t1, kz7t1nosk, kz7tn, kz7t4nosk, kz7t8nosk;
static cl_kernel kd25ht1, kd25ht1nosk, kd25htn, kd25ht4nosk, kd25ht8nosk;
static cl_kernel k_swiglu_quant;
static cl_kernel k_rmsnorm_quant;
static cl_kernel k_quant_v3;
static cl_kernel k_gemv_f32_ab;
static cl_kernel kmoegatef32;
static cl_kernel k_gdn_conv1d;
static cl_kernel k_gdn_conv1d_par;
static cl_kernel k_gdn_conv_commit;
static cl_kernel k_gdn_rec_panel;
static cl_kernel k_gdn_commit;
static cl_kernel k_gdn_chunk_prep;
static cl_kernel k_gdn_chunk_state;
static cl_kernel k_gdn_gated_norm_quant;
static cl_kernel k_attn_norm_rope_kv;
static cl_kernel kattncoresplit;
static cl_kernel kattnflash;
static cl_kernel kattnflashxmx;
static cl_kernel kattncorereduce;
static size_t attnflashmaxwg = 512;
static cl_kernel kgatherq8all;
static cl_kernel kscatteraddall;
static cl_kernel kscatteraddcommit;
static cl_kernel khcscatteraddcommit;
static cl_kernel kscatteraddacc, khcscatteraddacc;
static cl_kernel krepackz7inplace;
static cl_kernel krepackd25hinplace;
static cl_kernel kgrz7ew13, kgrz7ew13sw, kgrz7ew2, kgrd25hew13, kgrd25hew13sw, kgrd25hew2;
static cl_kernel kgrq4ew13, kgrq4ew13sw, kgrq4ew2, kgrq8ew13, kgrq8ew13sw, kgrq8ew2;
static cl_kernel k_vec_add_moe_shared;
static cl_kernel k_logits_max;
static cl_kernel klogitstopk;
static cl_kernel k_logits_p1;
static cl_kernel k_hc_expand;
static cl_kernel k_hc_group_rmsnorm_quant;
static cl_kernel k_hc_silu_scale_quant;
static cl_kernel khcdownq8ksplit1;
static cl_kernel khcdownq8ksplit4;
static cl_kernel khcupmixq8xmx16;
static cl_kernel khcupmixq8xmx8;
static cl_kernel k_hc_inject_weights;
static cl_kernel k_hc_mix_reduce_quant;
static cl_kernel k_hc_inject_add;
static cl_kernel kq8hcinjt1;
static cl_kernel kq8hcinjt8xmx;
static cl_kernel kq8hcinjt32xmx;
static cl_kernel kmoegatef32t16;
static cl_kernel kmoepftopk, kmoepfmeta, kmoepfscatter;
static cl_kernel kgrq4ew13t32, kgrq4ew2t32;
static cl_kernel kgrq8ew13t32, kgrq8ew2t32, kgrq8ew2t32acc, kgrq8ew13t32sub, kgrq8ew13t32swsub, kgrq8ew2t32accsub, kgatherq8sub;
static cl_kernel kgemvf32abt16;
static cl_kernel kq8pairskt1;
static cl_kernel kq8pairskt8xmx;
static cl_kernel k_hc_vec_add_moe_shared;
static cl_kernel k_df_tap_copy;
static cl_kernel k_df_grouped_conv;
static cl_kernel k_df_kv_norm_rope_store;
static cl_kernel k_df_qkv_norm_rope;
static cl_kernel k_df_sw_attn;
static cl_kernel k_df_sw_attn_split;
static cl_kernel k_df_sw_attn_reduce;
static cl_kernel kplegatenorm;
static cl_kernel kpleconvadd;
static cl_kernel kqsaqnormrope;
static cl_kernel kqsakupdate, kqsakupdate_par;
static cl_kernel kqsascore, kqsascore_t8, kqsascore_xmx;
static cl_kernel kqsatopk;
static cl_kernel kattncoresparse;
static cl_kernel kqsaunion;
static cl_kernel kqsalruresolve;
static cl_kernel kattnflashsparse;
static cl_kernel kattnflashsparsexmx;
static cl_kernel kattnflashsparsexmxf16;
static cl_kernel kkv4deqf16;
static cl_kernel kattndecsparsexmx;
static cl_kernel kmtpfcadd;
static cl_kernel kkvcachescatter;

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

/* Host staging for the async gpuxupload write; xwrev guards its reuse by the
 * next forward. File scope so gpushutdown can release them. */
static float *xstg;
static size_t xstgcap;
static cl_event xwrev;

typedef struct DevBuf {
	cl_mem mem;
	size_t cap;
} DevBuf;

typedef struct ArenaBuf {
	cl_mem mem;
	cl_mem parent;
	size_t off;
	size_t cap;
} ArenaBuf;

typedef struct ClArg {
	size_t sz;
	const void *val;
} ClArg;

#define AMEM(v) { sizeof(cl_mem), &(v) }
#define AINT(v) { sizeof(int), &(v) }
#define AFLT(v) { sizeof(float), &(v) }
#define AU64(v) { sizeof(cl_ulong), &(v) }

static DevBuf scratcharena;
static size_t arenaalign = 4096;
static DevBuf scratchx;
static ArenaBuf scratcho1, scratcho2, scratcho3;
static ArenaBuf scratchhb1, scratchhb3, scratchhbq8;
static DevBuf scratchshout;
static DevBuf devx, devxb, devmoe, devhotmoe, devtokidx, devtokoff, devtokrows, devtokw, devmoejobs, devmoelogits, devshgate, devga, devgb;
static ArenaBuf devq, devgy, devyq8;
static ArenaBuf devmoetmp, devhotxq8;
static DevBuf devattnml, devattnacc;
static ArenaBuf devidxqk;
static DevBuf devqsascores, devqsatopblk, devqsaublk, devqsaumask, devqsaucnt;
static DevBuf devlructr, devlrumiss, devlrudst;
static ArenaBuf devgdnw, devgdnu, devgdnqdec, devgdnkdec, devgdnqk, devgdnglast, devgdnconv;
static DevBuf devroutexp, devroutwt, devexpcnt, devexpcur, devexpbase;
static int gpupf_skipread;
static ArenaBuf devhcnorm, devhcq8, devhcmid, devhcgate;
static DevBuf devhcinj, devhcinjpart;
static cl_mem kvrdpin_mem;
static unsigned char *kvrdpin_ptr;
static size_t kvrdpin_cap;
static cl_event kvrdpin_ev;
static GpuSession *kvrdpin_gs;
static int kvrdpin_fidx, kvrdpin_sp0, kvrdpin_nkv;
static size_t kvrdpin_kb, kvrdpin_vb;
static int kvrdpin_pending, kvrdpin_layercap;
static DevBuf devknew, devvnew, devkstage, devvstage, devkvmissdst, devklayer, devvlayer;
static cl_mem plestagemem[128];
static unsigned char *plestage[128];
static size_t plestagecap[128];
static cl_event plestgewev[128];

static void gpuwarn(const char *msg, cl_int err);
static void *gpupinalloc(cl_mem_flags flags, size_t bytes, cl_command_queue q, cl_map_flags mapflags, cl_mem *outmem, cl_int *outerr);

static void
kvrdpinensure(size_t need)
{
	cl_int err = CL_SUCCESS;

	if(kvrdpin_ptr != NULL && kvrdpin_cap >= need)
		return;
	if(kvrdpin_mem != NULL){
		clEnqueueUnmapMemObject(gpuq, kvrdpin_mem, kvrdpin_ptr, 0, NULL, NULL);
		clFinish(gpuq);
		clReleaseMemObject(kvrdpin_mem);
		kvrdpin_mem = NULL;
		kvrdpin_ptr = NULL;
	}
	kvrdpin_ptr = (unsigned char*)gpupinalloc(CL_MEM_READ_WRITE, need, gpuq, CL_MAP_READ, &kvrdpin_mem, &err);
	kvrdpin_cap = (kvrdpin_ptr != NULL) ? need : 0;
}

static void
plestageensure(int slot, size_t need)
{
	cl_int perr = CL_SUCCESS;

	if(plestagecap[slot] >= need)
		return;
	if(plestagemem[slot] != NULL){
		clEnqueueUnmapMemObject(gpuq, plestagemem[slot], plestage[slot], 0, NULL, NULL);
		clFinish(gpuq);
		clReleaseMemObject(plestagemem[slot]);
		plestagemem[slot] = NULL;
		plestage[slot] = NULL;
	} else {
		free(plestage[slot]);
		plestage[slot] = NULL;
	}
	plestage[slot] = (unsigned char*)gpupinalloc(CL_MEM_READ_WRITE, need, gpuq, CL_MAP_WRITE, &plestagemem[slot], &perr);
	if(plestage[slot] == NULL)
		plestage[slot] = malloc(need);
	plestagecap[slot] = (plestage[slot] != NULL) ? need : 0;
}

/* Flush deferred devklayer/devvlayer D2H readback onto gpuq.
 * During streaming prefill (pf_active), calling clEnqueueReadBuffer inside
 * gpuattnlayerrun puts a BCS copy waiting on Attn Wo into the hardware copy
 * engine FIFO before pf_thr submits the current layer's 792 MB pf_slab DMA,
 * head-of-line blocking pfed for 200+ ms and causing 9 x 33.5 ms stalls on
 * attention layers L07..L39. Deferring until after pfdmawait(slotbuf) in
 * gpumoepflayergpu lets pfed run first on BCS with zero stall. */
static void
kvrdpinflush(void)
{
	int h;
	size_t ko;
	cl_int err = CL_SUCCESS;

	if(!kvrdpin_pending)
		return;
	kvrdpin_pending = 0;
	if(kvrdpin_ptr == NULL || kvrdpin_gs == NULL)
		return;
	ko = (size_t)kvrdpin_nkv * kvrdpin_kb;
	for(h = 0; h < kvrdpin_nkv; h++){
		size_t ksrc = ((size_t)h * (size_t)kvrdpin_layercap + (size_t)kvrdpin_sp0) * kvrdpin_gs->krowb;
		size_t vsrc = ((size_t)h * (size_t)kvrdpin_layercap + (size_t)kvrdpin_sp0) * kvrdpin_gs->vrowb;
		err |= clEnqueueReadBuffer(gpuq, devklayer.mem, CL_FALSE, ksrc, kvrdpin_kb,
			kvrdpin_ptr + (size_t)h * kvrdpin_kb, 0, NULL, NULL);
		err |= clEnqueueReadBuffer(gpuq, devvlayer.mem, CL_FALSE, vsrc, kvrdpin_vb,
			kvrdpin_ptr + ko + (size_t)h * kvrdpin_vb, 0, NULL,
			(h == kvrdpin_nkv - 1) ? &kvrdpin_ev : NULL);
	}
	if(err != CL_SUCCESS)
		gpuwarn("dramkv read kvlayer", err);
}

static void
kvrdpindrain(void)
{
	int h;
	kvrdpinflush();
	if(kvrdpin_ev == NULL)
		return;
	clWaitForEvents(1, &kvrdpin_ev);
	clReleaseEvent(kvrdpin_ev);
	kvrdpin_ev = NULL;
	if(kvrdpin_gs != NULL && kvrdpin_gs->hostkcache != NULL && kvrdpin_gs->hostvcache != NULL){
		size_t pkstr = (size_t)kvrdpin_gs->capseq * kvrdpin_gs->krowb;
		size_t pvstr = (size_t)kvrdpin_gs->capseq * kvrdpin_gs->vrowb;
		size_t pko = (size_t)kvrdpin_nkv * kvrdpin_kb;
		for(h = 0; h < kvrdpin_nkv; h++){
			size_t psl = (size_t)kvrdpin_fidx * (size_t)kvrdpin_nkv + (size_t)h;
			memcpy(kvrdpin_gs->hostkcache + psl * pkstr + (size_t)kvrdpin_sp0 * kvrdpin_gs->krowb,
				kvrdpin_ptr + (size_t)h * kvrdpin_kb, kvrdpin_kb);
			memcpy(kvrdpin_gs->hostvcache + psl * pvstr + (size_t)kvrdpin_sp0 * kvrdpin_gs->vrowb,
				kvrdpin_ptr + pko + (size_t)h * kvrdpin_vb, kvrdpin_vb);
		}
	}
	kvrdpin_gs = NULL;
}

static cl_mem kvpinbuf;
static unsigned char *kvpinptr;
static size_t kvpincap;
static int *kvmap, *kvmapgen, *kvublkbuf, *kvuniqbuf;
static int kvmapcap, kvublkcap, kvgen;
enum { MAXSPECBATCH = 8 };
static DevBuf gdnkbak[MAXSPECBATCH], gdndeltabak[MAXSPECBATCH], gdndecaybak[MAXSPECBATCH], gdnconvbak[MAXSPECBATCH], pleconvbak[MAXSPECBATCH], idxkrawbak[MAXSPECBATCH];
static GpuDFlashCfg gpudflash;
static GpuDFlashLayerCfg *gpudflashlayers;
static DevBuf devdftaps, devdfx, devdfxn, devdfxc, devdfproj, devdfq, devdfk, devdfv, devdfa, devdfhb1, devdfhb3, devdfq8;

static unsigned char *host_xbuf;
static size_t host_xbuf_cap;
static cl_mem moepin_buf[2];
static float *moepin_ptr[2];
static size_t moepin_cap;
static int moepin_idx;

static GpuTensor gputensors[MAXGPUTENSORS];
static int ngputensors;
static long long gpuvrambytes;
static long long gpuvramtotal;

static double
gpunowms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static long long
gpuvramscan(int selfonly)
{
	DIR *pd = NULL, *fd;
	struct dirent *pe, *fe;
	unsigned long long seen[256];
	int nseen = 0, selfpid = (int)getpid();
	long long total = 0;

	if(!selfonly){
		pd = opendir("/proc");
		if(pd == NULL)
			return -1;
	}
	for(;;){
		char path[320];
		int pid;
		if(selfonly){
			pid = selfpid;
			snprintf(path, sizeof(path), "/proc/self/fdinfo");
		} else {
			pe = readdir(pd);
			if(pe == NULL)
				break;
			pid = atoi(pe->d_name);
			if(pid <= 0 || pid == selfpid || pe->d_name[0] < '0' || pe->d_name[0] > '9')
				continue;
			snprintf(path, sizeof(path), "/proc/%d/fdinfo", pid);
		}
		fd = opendir(path);
		if(fd != NULL){
			while((fe = readdir(fd)) != NULL){
				char fpath[640], line[256];
				FILE *fp;
				int isxe = 0, haveid = 0, i, dup = 0;
				unsigned long long cid = 0;
				long long kib = 0;

				if(fe->d_name[0] == '.')
					continue;
				snprintf(fpath, sizeof(fpath), "%s/%s", path, fe->d_name);
				fp = fopen(fpath, "r");
				if(fp == NULL)
					continue;
				while(fgets(line, sizeof(line), fp) != NULL){
					if(strncmp(line, "drm-driver:", 11) == 0){
						char *p = line + 11;
						while(*p == ' ' || *p == '\t') p++;
						isxe = (strncmp(p, "xe", 2) == 0 && (p[2] == '\n' || p[2] == '\r' || p[2] == '\0' || p[2] == ' '));
					} else if(strncmp(line, "drm-client-id:", 14) == 0){
						cid = strtoull(line + 14, NULL, 10);
						haveid = 1;
					} else if(strncmp(line, "drm-resident-vram0:", 19) == 0){
						kib = strtoll(line + 19, NULL, 10);
					}
				}
				fclose(fp);
				if(!isxe || kib <= 0)
					continue;
				if(haveid){
					for(i = 0; i < nseen; i++)
						if(seen[i] == cid){ dup = 1; break; }
					if(dup)
						continue;
					if(nseen < (int)(sizeof(seen) / sizeof(seen[0])))
						seen[nseen++] = cid;
				}
				total += kib * 1024LL;
			}
			closedir(fd);
		}
		if(selfonly)
			break;
	}
	if(pd != NULL)
		closedir(pd);
	return total;
}

static double gpuvramselfms;
static long long gpuvramselfval;

static void
gpuvramselfinval(void)
{
	gpuvramselfms = 0.0;
}

static long long
gpuvramself(void)
{
	double nowms = gpunowms();
	long long v;

	if(gpuvramselfms > 0.0 && nowms - gpuvramselfms < 250.0)
		return gpuvramselfval;
	v = gpuvramscan(1);
	gpuvramselfval = (v > 0) ? v : 0;
	gpuvramselfms = nowms;
	return gpuvramselfval;
}

/* Even with CL_MEM_FORCE_HOST_MEMORY_INTEL on gpupinalloc, NEO may keep driver
 * allocations or untracked buffers resident in VRAM, so budget/shrink checks
 * use max(tracked, resident) to avoid CL_OUT_OF_RESOURCES. */
static long long
gpuvramused(void)
{
	long long self = gpuvramself();
	return (gpuvrambytes > self) ? gpuvrambytes : self;
}

static long long
gpuvramext(void)
{
	static long long cached;
	static double lastms;
	static int logged;
	static long long lastlogged;
	double nowms = gpunowms();
	long long total;

	if(lastms > 0.0 && nowms - lastms < 500.0)
		return cached;
	lastms = nowms;

	total = gpuvramscan(0);
	if(total < 0)
		return cached;
	cached = total;
	if(total >= (256LL << 20) && (!logged || total - lastlogged >= (256LL << 20) || lastlogged - total >= (256LL << 20))){
		long long lim = (gpuvramtotal * MAXUSAGE) / 100 - total;
		if(lim < 0) lim = 0;
		logged = 1;
		lastlogged = total;
		struct tm tmv;
		time_t nowt = time(NULL);
		localtime_r(&nowt, &tmv);
		fprintf(stderr, "[%02d:%02d:%02d] gpu_ocl: external xe VRAM in use: %.2f GiB (budget %.2f / %.2f GiB)\n",
			tmv.tm_hour, tmv.tm_min, tmv.tm_sec,
			(double)total / (1024.0 * 1024.0 * 1024.0),
			(double)lim / (1024.0 * 1024.0 * 1024.0),
			(double)gpuvramtotal / (1024.0 * 1024.0 * 1024.0));
	}
	return cached;
}

static long long
gpuvramlimit(void)
{
	long long lim;

	if(gpuvramtotal <= 0)
		return 0;
	lim = (gpuvramtotal * MAXUSAGE) / 100 - gpuvramext();
	return (lim > 0) ? lim : 0;
}

static void moecacheshrink(long long need);
static void chmoecacheshrink(long long need);
static long long chvramused(void);

static void
gpuvramreclaim(void)
{
	long long lim;

	if(gpuvramtotal <= 0)
		return;
	lim = gpuvramlimit();
	if(gpuvramused() + chvramused() <= lim)
		return;
	chmoecacheshrink(0);
	if(gpuvramused() + chvramused() > lim)
		moecacheshrink(0);
}
/* VRAM frees >= MOEREGROWTRIGGER latch moeregrow; gpumoepromesync consumes
 * it between steps and pre-allocates MoE slabs back toward the headroom,
 * then spends regrowleft steps on an elevated promote budget so a shrunk hot
 * cache refills instead of trickling at 1 expert per 32 steps. */
#define MOEREGROWTRIGGER (256LL * 1024 * 1024)
static int moeregrow;
static int regrowleft;
static GpuSession gpusessions[MAXGPUSESSIONS];
static GpuModelCfg gpumodel;
static GpuLayerCfg *gpulayers;
static GpuLayerCfg *gpumtplayers;
/* Serializes gpuq, gpusessions[], and scratch buffers across 9P srvprocs and threadmain. */
static pthread_mutex_t gpulock = PTHREAD_MUTEX_INITIALIZER;

#include "gpu_kernels.h"

static int gpu_err;

void
gpuerrclear(void)
{
	__atomic_store_n(&gpu_err, 0, __ATOMIC_RELEASE);
}

int
gpuhaserr(void)
{
	return __atomic_load_n(&gpu_err, __ATOMIC_ACQUIRE);
}

static void
cldie(const char *msg, cl_int err)
{
	fprintf(stderr, "gpu_ocl: %s (cl_int=%d)\n", msg, (int)err);
	exit(1);
}

static void
gpuwarn(const char *msg, cl_int err)
{
	fprintf(stderr, "gpu_ocl: error: %s (cl_int=%d)\n", msg, (int)err);
	__atomic_store_n(&gpu_err, 1, __ATOMIC_RELEASE);
}

enum {
	CLXFERCHUNK = (32UL << 20),
	GPUWDSECS = 60,
	GPUWDSLOTS = 16,
	GPUWDHIST = 8,
};

typedef struct {
	long long start;
	const char *op;
	int layer;
} GpuWdSlot;

typedef struct {
	const char *name;
	size_t g0, g1, g2;
	int sid;
} GpuWdLaunch;

static GpuWdSlot gpuwdslots[GPUWDSLOTS];
static GpuWdLaunch gpuwdhist[GPUWDHIST];
static unsigned int gpuwdhistpos;
static int gpuwdstarted;
static __thread int gpuwdslot = -1;
static __thread int gpuwddepth = 0;

static void
gpuwdrecord(const char *name, cl_uint dim, const size_t *gsz, int sid)
{
	unsigned int idx = __atomic_fetch_add(&gpuwdhistpos, 1, __ATOMIC_RELAXED) & (GPUWDHIST - 1);
	gpuwdhist[idx].name = name;
	gpuwdhist[idx].g0 = dim > 0 ? gsz[0] : 0;
	gpuwdhist[idx].g1 = dim > 1 ? gsz[1] : 0;
	gpuwdhist[idx].g2 = dim > 2 ? gsz[2] : 0;
	gpuwdhist[idx].sid = sid;
}

static long long
wdnowsec(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (long long)ts.tv_sec;
}

static void *
gpuwdthread(void *arg)
{
	struct timespec ts = { 1, 0 };
	(void)arg;
	for(;;){
		int i;
		long long now;
		nanosleep(&ts, NULL);
		now = wdnowsec();
		for(i = 0; i < GPUWDSLOTS; i++){
			long long st = __atomic_load_n(&gpuwdslots[i].start, __ATOMIC_ACQUIRE);
			if(st > 0 && (now - st) >= GPUWDSECS){
				const char *op = __atomic_load_n(&gpuwdslots[i].op, __ATOMIC_ACQUIRE);
				int layer = __atomic_load_n(&gpuwdslots[i].layer, __ATOMIC_ACQUIRE);
				unsigned int pos = __atomic_load_n(&gpuwdhistpos, __ATOMIC_ACQUIRE);
				int j;
				struct tm tmv;
				time_t nowt = time(NULL);
				localtime_r(&nowt, &tmv);
				fprintf(stderr, "[%02d:%02d:%02d] gpu_ocl: FATAL: OpenCL wait hung >=%ds in %s (layer=%d); last %d launches:\n",
					tmv.tm_hour, tmv.tm_min, tmv.tm_sec,
					GPUWDSECS, op ? op : "unknown", layer, GPUWDHIST);
				for(j = GPUWDHIST; j > 0; j--){
					GpuWdLaunch *h = &gpuwdhist[(pos - (unsigned int)j) & (GPUWDHIST - 1)];
					if(h->name != NULL)
						fprintf(stderr, "  [-%d] %s gsz=(%zu,%zu,%zu) sid=%d\n",
							j, h->name, h->g0, h->g1, h->g2, h->sid);
				}
				fflush(stderr);
				_exit(2);
			}
		}
	}
	return NULL;
}

static void
gpuwdarm(const char *op, int layer)
{
	if(!__atomic_load_n(&gpuwdstarted, __ATOMIC_ACQUIRE)){
		if(__atomic_exchange_n(&gpuwdstarted, 1, __ATOMIC_ACQ_REL) == 0){
			pthread_t th;
			if(pthread_create(&th, NULL, gpuwdthread, NULL) == 0)
				pthread_detach(th);
		}
	}
	if(gpuwddepth++ > 0)
		return;
	{
		long long now = wdnowsec();
		int i;
		if(now <= 0)
			now = 1;
		for(i = 0; i < GPUWDSLOTS; i++){
			long long zero = 0;
			if(__atomic_compare_exchange_n(&gpuwdslots[i].start, &zero, now, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)){
				__atomic_store_n(&gpuwdslots[i].op, op, __ATOMIC_RELAXED);
				__atomic_store_n(&gpuwdslots[i].layer, layer, __ATOMIC_RELAXED);
				gpuwdslot = i;
				break;
			}
		}
	}
}

static void
gpuwddisarm(void)
{
	if(gpuwddepth <= 0)
		return;
	if(--gpuwddepth > 0)
		return;
	if(gpuwdslot >= 0){
		__atomic_store_n(&gpuwdslots[gpuwdslot].start, 0, __ATOMIC_RELEASE);
		gpuwdslot = -1;
	}
}

static cl_int
gpuwaitevent(cl_event *ev, const char *what, int layer)
{
	cl_int err;
	gpuwdarm(what, layer);
	err = clWaitForEvents(1, ev);
	gpuwddisarm();
	return err;
}

static void
gpuflush(const char *what)
{
	cl_int err;
	gpuwdarm(what, -1);
	err = clFlush(gpuq);
	gpuwddisarm();
	if(err != CL_SUCCESS)
		gpuwarn(what, err);
}

static void
gpufinish(const char *what)
{
	cl_int err;
	gpuwdarm(what, -1);
	err = clFinish(gpuq);
	gpuwddisarm();
	if(err != CL_SUCCESS)
		gpuwarn(what, err);
}

static int gpuactivesid;
static unsigned long long gpuseq;
static void evict_idle_sessions_locked(long long need, int exclude_sid);
static void evict_lru_locked(long long need, int exclude_sid);
static int sessrestorelocked(int sessid);
static void moecacheshrink(long long need);
static int kvcacheinit(GpuSession *gs, int maxblks);
static void kvcachefree(GpuSession *gs);

static cl_mem
clbufalloc_retry(cl_mem_flags flags, size_t bytes, void *host, int exclude_sid, cl_int *errp)
{
	cl_int err = CL_SUCCESS;
	cl_mem m;

	m = clCreateBuffer(gpuctx, flags, bytes, host, &err);
	if(err == CL_SUCCESS && m != NULL){
		if(errp) *errp = CL_SUCCESS;
		return m;
	}
	evict_lru_locked((long long)bytes, exclude_sid);
	gpufinish("clbufalloc_retry evict");
	m = clCreateBuffer(gpuctx, flags, bytes, host, &err);
	if(err == CL_SUCCESS && m != NULL){
		if(errp) *errp = CL_SUCCESS;
		return m;
	}
	/* Last resort: reclaim all remaining MoE cache slabs before giving up. */
	moecacheshrink(gpuvramtotal > 0 ? gpuvramtotal : (long long)bytes);
	gpufinish("clbufalloc_retry shrink");
	m = clCreateBuffer(gpuctx, flags, bytes, host, &err);
	if(errp) *errp = err;
	return (err == CL_SUCCESS) ? m : NULL;
}

static cl_mem
devbufensure(DevBuf *b, size_t need, cl_mem_flags flags)
{
	cl_int err;

	if(b->mem != NULL && b->cap >= need)
		return b->mem;
	if(b->mem != NULL){
		clReleaseMemObject(b->mem);
		gpuvrambytes -= (long long)b->cap;
		b->mem = NULL;
		b->cap = 0;
	}
	if(need < 65536)
		need = 65536;
	if(gpuvramtotal > 0 && gpuvramused() + (long long)need > gpuvramlimit())
		moecacheshrink((long long)need);
	b->mem = clbufalloc_retry(flags, need, NULL, gpuactivesid, &err);
	if(b->mem == NULL)
		cldie("clCreateBuffer scratch failed", err);
	b->cap = need;
	gpuvrambytes += (long long)need;
	gpuvramselfinval();
	if(need >= (16UL << 20)){
		long long self = gpuvramself();
		long long diff = self - gpuvrambytes;
		if(diff >= (256LL << 20) || diff <= -(256LL << 20)){
			struct tm tmv;
			time_t nowt = time(NULL);
			localtime_r(&nowt, &tmv);
			fprintf(stderr, "[%02d:%02d:%02d] gpu_ocl: self xe VRAM resident=%.2f GiB tracked=%.2f GiB (limit %.2f GiB)\n",
				tmv.tm_hour, tmv.tm_min, tmv.tm_sec,
				(double)self / (1024.0 * 1024.0 * 1024.0),
				(double)gpuvrambytes / (1024.0 * 1024.0 * 1024.0),
				(double)gpuvramlimit() / (1024.0 * 1024.0 * 1024.0));
		}
	}
	return b->mem;
}

static size_t
arenaalignup(size_t n)
{
	return (n + arenaalign - 1) & ~(arenaalign - 1);
}

static ArenaBuf * const arenabufs[] = {
	&scratchhb1, &scratchhb3, &scratchhbq8,
	&scratcho1, &scratcho2, &scratcho3,
	&devmoetmp, &devhotxq8,
	&devgdnw, &devgdnu, &devgdnqdec, &devgdnkdec, &devgdnqk, &devgdnglast, &devgdnconv,
	&devq, &devgy, &devyq8, &devidxqk,
	&devhcnorm, &devhcq8, &devhcmid, &devhcgate,
};

static void
arenaensure(size_t need)
{
	int i;

	if(scratcharena.mem != NULL && scratcharena.cap >= need)
		return;
	if(scratcharena.mem != NULL){
		/* Drop all sub-buffers and drain queued work before replacing the parent so
		 * the driver frees the old allocation immediately instead of peaking at old+new. */
		for(i = 0; i < (int)(sizeof(arenabufs) / sizeof(arenabufs[0])); i++){
			ArenaBuf *b = arenabufs[i];
			if(b->mem != NULL){
				clReleaseMemObject(b->mem);
				b->mem = NULL;
				b->parent = NULL;
				b->off = 0;
				b->cap = 0;
			}
		}
		gpufinish("arenaensure grow");
	}
	devbufensure(&scratcharena, need, CL_MEM_READ_WRITE);
	if(getenv("AIGPU_PF_DBG") != NULL)
		fprintf(stderr, "gpu_ocl: scratcharena=%.1f MiB tracked=%.2f GiB self=%.2f GiB\n",
			(double)scratcharena.cap / (1024.0 * 1024.0),
			(double)gpuvrambytes / (1024.0 * 1024.0 * 1024.0),
			(double)gpuvramself() / (1024.0 * 1024.0 * 1024.0));
}

static void
gpuscratchtrim(void)
{
	DevBuf * const bufs[] = {
		&scratcharena, &devx, &devxb, &scratchx, &scratchshout,
		&devmoelogits, &devshgate, &devdftaps, &devdfq8,
		&devdfx, &devdfxn, &devdfk, &devdfv,
	};
	enum { TRIMTHRESH = (32UL << 20) };
	int i, any = 0;
	long long freed = 0;

	for(i = 0; i < (int)(sizeof(bufs) / sizeof(bufs[0])); i++){
		if(bufs[i]->mem != NULL && bufs[i]->cap > TRIMTHRESH){
			any = 1;
			break;
		}
	}
	if(!any)
		return;
	gpufinish("gpuscratchtrim");
	if(scratcharena.mem != NULL && scratcharena.cap > TRIMTHRESH){
		for(i = 0; i < (int)(sizeof(arenabufs) / sizeof(arenabufs[0])); i++){
			ArenaBuf *a = arenabufs[i];
			if(a->mem != NULL){
				clReleaseMemObject(a->mem);
				a->mem = NULL;
				a->parent = NULL;
				a->off = 0;
				a->cap = 0;
			}
		}
	}
	for(i = 0; i < (int)(sizeof(bufs) / sizeof(bufs[0])); i++){
		DevBuf *b = bufs[i];
		if(b->mem != NULL && b->cap > TRIMTHRESH){
			clReleaseMemObject(b->mem);
			gpuvrambytes -= (long long)b->cap;
			freed += (long long)b->cap;
			b->mem = NULL;
			b->cap = 0;
		}
	}
	if(freed > 0){
		gpuvramselfinval();
		if(freed >= MOEREGROWTRIGGER)
			moeregrow = 1;
	}
}

static cl_mem
arenasub(ArenaBuf *b, size_t off, size_t need)
{
	cl_buffer_region reg;
	cl_int err;

	if(need < 64)
		need = 64;
	assert(scratcharena.mem != NULL);
	assert((off & (arenaalign - 1)) == 0);
	assert(off + need <= scratcharena.cap);
	if(b->mem != NULL && b->parent == scratcharena.mem && b->off == off && b->cap >= need)
		return b->mem;
	if(b->mem != NULL){
		clReleaseMemObject(b->mem);
		b->mem = NULL;
		b->parent = NULL;
		b->off = 0;
		b->cap = 0;
	}
	reg.origin = off;
	reg.size = need;
	b->mem = clCreateSubBuffer(scratcharena.mem, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &reg, &err);
	if(b->mem == NULL || err != CL_SUCCESS)
		cldie("clCreateSubBuffer scratcharena failed", err);
	b->parent = scratcharena.mem;
	b->off = off;
	b->cap = need;
	return b->mem;
}

static void
arenamoebind(int tottoks, int moedff, int dmodel, int nsb, int insb, int needhb, int needhx, int needtmp)
{
	size_t shb = needhb ? arenaalignup((size_t)tottoks * (size_t)moedff * sizeof(float)) : 0;
	size_t shx = needhx ? arenaalignup((size_t)tottoks * (size_t)insb * V3XACTSZ) : 0;
	size_t stmp = needtmp ? arenaalignup((size_t)tottoks * (size_t)dmodel * sizeof(float)) : 0;
	size_t shbq8 = arenaalignup((size_t)tottoks * (size_t)nsb * V3XACTSZ);
	size_t oq8 = (2 * shb + shx > stmp) ? (2 * shb + shx) : stmp;
	size_t tot = oq8 + shbq8;

	arenaensure(tot);
	if(needhb){
		arenasub(&scratchhb1, 0, shb);
		arenasub(&scratchhb3, shb, shb);
	}
	if(needhx)
		arenasub(&devhotxq8, 2 * shb, shx);
	if(needtmp)
		/* devmoetmp is written by ew2 only after swiglu_rht32_quant finishes reading hb1/hb3. */
		arenasub(&devmoetmp, 0, stmp);
	arenasub(&scratchhbq8, oq8, shbq8);
}

enum {
	GPROFOTHER = 0,
	GPROFHCAUX,
	GPROFHCGEMM,
	GPROFGDNNORM,
	GPROFGDNINPROJ,
	GPROFGDNCONV,
	GPROFGDNREC,
	GPROFGDNSTATE,
	GPROFGDNGNORM,
	GPROFGDNOUTPROJ,
	GPROFATTNNORM,
	GPROFATTNQKV,
	GPROFATTNQSA,
	GPROFATTNROPE,
	GPROFATTNCORE,
	GPROFATTNWO,
	GPROFFFNNORM,
	GPROFSHARED,
	GPROFMOEEW13,
	GPROFMOEEW2,
	GPROFMOECOMMIT,
	GPROFMTPFC,
	GPROFCLS,
	GPROFDFLASH,
	GPROFPLE,
	GPROFXFER,
	GPROFNBUCKETS,
	GPROFCAP = 8192,
};

static const char *gprofnames[GPROFNBUCKETS] = {
	"Other GPU",
	"HC Norm/Aux",
	"HC Down/Up GEMM",
	"GDN Norm/HC",
	"GDN InProj",
	"GDN Conv1d",
	"GDN ChunkPrep",
	"GDN ChunkState",
	"GDN GateNorm",
	"GDN OutProj",
	"Attn Norm/HC",
	"Attn QKV",
	"Attn QSA/Idx",
	"Attn RoPE+KV",
	"Attn Core",
	"Attn Wo",
	"FFN Norm/HC",
	"Shared FFN",
	"Hot MoE W13+Act",
	"Hot MoE W2+Scat",
	"MoE Commit+HC",
	"MTP FC",
	"Final+Wcls",
	"DFlash2",
	"PLE Layer",
	"Host-GPU Xfer",
};

static struct {
	int active;
	int sampleon;
	int fullprof;
	int bucket;
	int head, tail;
	unsigned long long nsteps, nprofsteps;
	cl_event ev[GPROFCAP];
	unsigned char bkt[GPROFCAP];
	unsigned char sid[GPROFCAP];
	unsigned long long hwns[GPROFNBUCKETS];
	unsigned long long waitns[GPROFNBUCKETS];
	unsigned long long calls[GPROFNBUCKETS];
	unsigned long long gapns;
	unsigned long long gapcount;
	unsigned long long prevend;
	unsigned char prevsid;
	int prevbkt;
	unsigned char prevlayer;
	const char *prevkname;
	int haveprev;
	const char *kname[GPROFCAP];
	unsigned char klayer[GPROFCAP];
	unsigned long long kbytes[GPROFCAP];
	unsigned long long kops[GPROFCAP];
	unsigned char kopsf16[GPROFCAP];
	unsigned char curlayer;
	unsigned long long nextbytes;
	unsigned long long nextops;
	unsigned char nextopsf16;
	int freqmin, freqmax, freqn;
	long long freqsum;
} gpuprof;

static int
gpuactfreqmhz(void)
{
	FILE *f;
	int mhz = -1;

	f = fopen("/sys/class/drm/card0/device/tile0/gt0/freq0/act_freq", "r");
	if(f == NULL)
		return -1;
	if(fscanf(f, "%d", &mhz) != 1)
		mhz = -1;
	fclose(f);
	return mhz;
}

static void
gpuprofsamplefreq(void)
{
	int mhz = gpuactfreqmhz();

	if(mhz <= 0)
		return;
	if(gpuprof.freqn == 0 || mhz < gpuprof.freqmin)
		gpuprof.freqmin = mhz;
	if(mhz > gpuprof.freqmax)
		gpuprof.freqmax = mhz;
	gpuprof.freqsum += mhz;
	gpuprof.freqn++;
}

static struct {
	const char *name;
	unsigned long long ns;
	unsigned long long bytes;
	unsigned long long ops;
	unsigned char opsf16;
	unsigned long long calls;
} gprofk[64];
static int ngprofk;

static void
gprofkadd(const char *name, unsigned long long ns, unsigned long long bytes, unsigned long long ops, unsigned char opsf16)
{
	int i;
	if(name == NULL) return;
	for(i = 0; i < ngprofk; i++){
		if(gprofk[i].name == name){
			gprofk[i].ns += ns;
			gprofk[i].bytes += bytes;
			gprofk[i].ops += ops;
			gprofk[i].opsf16 |= opsf16;
			gprofk[i].calls++;
			return;
		}
	}
	if(ngprofk < 64){
		gprofk[ngprofk].name = name;
		gprofk[ngprofk].ns = ns;
		gprofk[ngprofk].bytes = bytes;
		gprofk[ngprofk].ops = ops;
		gprofk[ngprofk].opsf16 = opsf16;
		gprofk[ngprofk].calls = 1;
		ngprofk++;
	}
}

static void
gpuprofdrain(int waitall)
{
	if(gpuprof.active)
		gpuprofsamplefreq();
	while(gpuprof.tail != gpuprof.head){
		int idx = gpuprof.tail;
		cl_event ev = gpuprof.ev[idx];
		if(ev != NULL){
			cl_int st = CL_COMPLETE;
			cl_ulong ts = 0, t0 = 0, t1 = 0;
			if(!waitall){
				if(clGetEventInfo(ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(st), &st, NULL) != CL_SUCCESS || st != CL_COMPLETE)
					break;
			} else {
				gpuwaitevent(&ev, "cllaunch prof wait", -1);
			}
			if(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, NULL) == CL_SUCCESS &&
			   clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, NULL) == CL_SUCCESS &&
			   t1 >= t0){
				int b = gpuprof.bkt[idx];
				int s = gpuprof.sid[idx];
				gpuprof.hwns[b] += (unsigned long long)(t1 - t0);
				gpuprof.calls[b]++;
				if(getenv("AIGPU_PROF_K") != NULL)
					gprofkadd(gpuprof.kname[idx], (unsigned long long)(t1 - t0), gpuprof.kbytes[idx], gpuprof.kops[idx], gpuprof.kopsf16[idx]);
				if(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_SUBMIT, sizeof(ts), &ts, NULL) == CL_SUCCESS && t0 >= ts)
					gpuprof.waitns[b] += (unsigned long long)(t0 - ts);
				/* Each ring slot carries its step tag (set at push). A gap is
				 * counted only when the previous event came from the same step, so
				 * idle between forwards is never mistaken for a launch gap even
				 * when one drain call spans several sampled steps. */
				if(gpuprof.haveprev && s == (int)gpuprof.prevsid && t0 > gpuprof.prevend){
					unsigned long long gns = (unsigned long long)(t0 - gpuprof.prevend);
					gpuprof.gapns += gns;
					gpuprof.gapcount++;
					if(getenv("AIGPU_PF_DBG") != NULL && gns > 5000000ULL){
						double subms = (ts >= gpuprof.prevend) ? (double)(ts - gpuprof.prevend) * 1e-6 : -((double)(gpuprof.prevend - ts) * 1e-6);
						fprintf(stderr, "gap: %6.2f ms (sub=%+7.2f ms)  L%02d %s (%s) -> L%02d %s (%s)\n", (double)gns * 1e-6, subms,
							(int)gpuprof.prevlayer, gprofnames[gpuprof.prevbkt], gpuprof.prevkname ? gpuprof.prevkname : "?",
							(int)gpuprof.klayer[idx], gprofnames[b], gpuprof.kname[idx] ? gpuprof.kname[idx] : "?");
					}
				}
				gpuprof.prevend = (unsigned long long)t1;
				gpuprof.prevsid = (unsigned char)s;
				gpuprof.prevbkt = b;
				gpuprof.prevlayer = gpuprof.klayer[idx];
				gpuprof.prevkname = gpuprof.kname[idx];
				gpuprof.haveprev = 1;
			}
			clReleaseEvent(ev);
			gpuprof.ev[idx] = NULL;
		}
		gpuprof.tail = (idx + 1) & (GPROFCAP - 1);
	}
}

static void
gpuprofpush(cl_event ev, int bucket)
{
	int used, next;

	if(!gpuprof.sampleon || ev == NULL)
		return;
	used = (gpuprof.head - gpuprof.tail) & (GPROFCAP - 1);
	if(used > (GPROFCAP * 3) / 4)
		gpuprofdrain(0);
	next = (gpuprof.head + 1) & (GPROFCAP - 1);
	if(next == gpuprof.tail)
		gpuprofdrain(1);
	clRetainEvent(ev);
	gpuprof.ev[gpuprof.head] = ev;
	gpuprof.bkt[gpuprof.head] = (unsigned char)bucket;
	gpuprof.sid[gpuprof.head] = (unsigned char)(gpuprof.nsteps & 0xFF);
	gpuprof.kname[gpuprof.head] = NULL;
	gpuprof.kbytes[gpuprof.head] = 0;
	gpuprof.kops[gpuprof.head] = 0;
	gpuprof.kopsf16[gpuprof.head] = 0;
	gpuprof.head = next;
}

static int pf_active;

static void
cllaunch(cl_kernel k, const char *name, cl_uint dim, const size_t *gsz, const size_t *lsz, const ClArg *args, int nargs, cl_event *evout)
{
	cl_int err = CL_SUCCESS;
	cl_event ev = NULL;
	cl_event *evp = evout;
	int i;

	if(evout != NULL)
		*evout = NULL;
	if(gpuprof.sampleon && evp == NULL)
		evp = &ev;
	for(i = 0; i < nargs; i++)
		err |= clSetKernelArg(k, (cl_uint)i, args[i].sz, args[i].val);
	/* Transient arg/enqueue failures must not kill the whole 9P server (C2):
	 * latch gpu_err and drop the launch; the forward's gpuhaserr check aborts
	 * the turn instead of exit(1). */
	if(err != CL_SUCCESS){
		gpuwarn(name, err);
		return;
	}
	gpuwdrecord(name, dim, gsz, gpuactivesid);
	err = clEnqueueNDRangeKernel(gpuq, k, dim, NULL, gsz, lsz, 0, NULL, evp);
	if(err != CL_SUCCESS){
		gpuwarn(name, err);
		return;
	}
	/* Flush per kernel while streaming large prefills so xe/GuC never sees a
	 * multi-kernel batch that trips ccs preempt timeout at ntok=16384. */
	if(pf_active)
		clFlush(gpuq);
	if(gpuprof.sampleon && evp != NULL && *evp != NULL){
		int slot = gpuprof.head;
		unsigned long long nb = gpuprof.nextbytes;
		unsigned long long no = gpuprof.nextops;
		unsigned char nf = gpuprof.nextopsf16;
		gpuprof.nextbytes = 0;
		gpuprof.nextops = 0;
		gpuprof.nextopsf16 = 0;
		gpuprofpush(*evp, gpuprof.bucket);
		gpuprof.kname[slot] = name;
		gpuprof.klayer[slot] = gpuprof.curlayer;
		gpuprof.kbytes[slot] = nb;
		gpuprof.kops[slot] = no;
		gpuprof.kopsf16[slot] = nf;
	} else {
		gpuprof.nextbytes = 0;
		gpuprof.nextops = 0;
		gpuprof.nextopsf16 = 0;
	}
	if(ev != NULL)
		clReleaseEvent(ev);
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
	gpuprog128 = clCreateProgramWithSource(gpuctx, 2, srcs, NULL, &err);
	if(err == CL_SUCCESS){
		err = clBuildProgram(gpuprog128, 1, &gpudev, "-cl-std=CL3.0 -cl-intel-128-GRF-per-thread", NULL, NULL);
		if(err != CL_SUCCESS){
			fprintf(stderr, "gpu_ocl: 128-GRF build failed (%d), falling back to default GRF\n", (int)err);
			clReleaseProgram(gpuprog128);
			gpuprog128 = NULL;
		}
	} else {
		gpuprog128 = NULL;
	}
}

static void
initkernels(void)
{
	static struct {
		cl_kernel *dst;
		const char *name;
		int use128;
	} ktab[] = {
		{ &k_q8_t1,                "gemv_q8_k64_t1", 0 },
		{ &k_q8_t1_nosk,           "gemv_q8_k64_t1_nosk", 0 },
		{ &k_q8_t8_xmx,            "gemm_q8_k64_t8_xmx", 0 },
		{ &k_q8_t8_nosk_xmx,       "gemm_q8_k64_t8_nosk_xmx", 0 },
		{ &k_q8_t32_xmx,           "gemm_q8_k64_t32_xmx", 0 },
		{ &k_q8_qkv_t1,            "gemv_q8_k64_qkv_t1", 0 },
		{ &k_q8_qkv_t8_xmx,        "gemm_q8_k64_qkv_t8_xmx", 0 },
		{ &k_q8_qkv_t32_xmx,       "gemm_q8_k64_qkv_t32_xmx", 0 },
		{ &k_q4_t1,                "gemv_q4_k128_t1", 0 },
		{ &k_q4_t1_nosk,           "gemv_q4_k128_t1_nosk", 0 },
		{ &k_q4_t8_xmx,            "gemm_q4_k128_t8_xmx", 0 },
		{ &kq4t4nosk,              "gemmq4k128t4nosk", 0 },
		{ &k_q4_t8_nosk,           "gemm_q4_k128_t8_nosk", 0 },
		{ &k_q4_qkv_t8_xmx,        "gemm_q4_k128_qkv_t8_xmx", 0 },
		{ &kz7t1,                  "gemvz7k128t1", 0 },
		{ &kz7t1nosk,              "gemvz7k128t1nosk", 0 },
		{ &kz7tn,                  "gemmz7k128tn", 0 },
		{ &kz7t4nosk,              "gemmz7k128t4nosk", 0 },
		{ &kz7t8nosk,              "gemmz7k128t8nosk", 0 },
		{ &kd25ht1,                "gemvd25hk64t1", 0 },
		{ &kd25ht1nosk,            "gemvd25hk64t1nosk", 0 },
		{ &kd25htn,                "gemmd25hk64tn", 0 },
		{ &kd25ht4nosk,            "gemmd25hk64t4nosk", 0 },
		{ &kd25ht8nosk,            "gemmd25hk64t8nosk", 0 },
		{ &k_swiglu_quant,         "swiglu_rht32_quant", 0 },
		{ &k_rmsnorm_quant,        "rmsnorm_quant_v3", 0 },
		{ &k_quant_v3,             "quant_v3", 0 },
		{ &k_gemv_f32_ab,          "gemvf32ab", 0 },
		{ &kmoegatef32,            "moegatef32", 0 },
		{ &k_gdn_conv1d,           "gdn_conv1d", 0 },
		{ &k_gdn_conv1d_par,       "gdn_conv1d_par", 0 },
		{ &k_gdn_conv_commit,      "gdn_conv_commit", 0 },
		{ &k_gdn_rec_panel,        "gdnrecpanel", 0 },
		{ &k_gdn_commit,           "gdn_commit", 0 },
		{ &k_gdn_chunk_prep,       "gdn_chunk_prep", 0 },
		{ &k_gdn_chunk_state,      "gdn_chunk_state", 0 },
		{ &k_gdn_gated_norm_quant, "gdn_gated_norm_quant", 0 },
		{ &k_attn_norm_rope_kv,    "attn_norm_rope_kv", 0 },
		{ &kattncoresplit,         "attncoresplit", 0 },
		{ &kattnflash,             "attnflash", 0 },
		{ &kattnflashxmx,          "attnflashxmx", 0 },
		{ &kattncorereduce,        "attncorereduce", 0 },
		{ &kgatherq8all,           "gatherq8all", 0 },
		{ &kscatteraddall,         "scatteraddall", 0 },
		{ &kscatteraddcommit,      "scatteraddcommit", 0 },
		{ &khcscatteraddcommit,    "hcscatteraddcommit", 0 },
		{ &kscatteraddacc,         "scatteraddacc", 0 },
		{ &khcscatteraddacc,       "hcscatteraddacc", 0 },
		{ &krepackz7inplace,       "repackz7inplace", 0 },
		{ &krepackd25hinplace,     "repackd25hinplace", 0 },
		{ &kgrz7ew13,              "groupedz7ew13", 1 },
		{ &kgrz7ew13sw,            "groupedz7ew13sw", 1 },
		{ &kgrz7ew2,               "groupedz7ew2", 1 },
		{ &kgrd25hew13,            "groupedd25hew13", 1 },
		{ &kgrd25hew13sw,          "groupedd25hew13sw", 1 },
		{ &kgrd25hew2,             "groupedd25hew2", 1 },
		{ &kgrq4ew13,              "groupedq4ew13", 1 },
		{ &kgrq4ew13sw,            "groupedq4ew13sw", 1 },
		{ &kgrq4ew2,               "groupedq4ew2", 1 },
		{ &kgrq8ew13,              "groupedq8ew13", 1 },
		{ &kgrq8ew13sw,            "groupedq8ew13sw", 1 },
		{ &kgrq8ew2,               "groupedq8ew2", 1 },
		{ &k_vec_add_moe_shared,   "vec_add_moe_shared", 0 },
		{ &k_logits_max,             "logits_reduce_max", 0 },
		{ &klogitstopk,              "logitsreducetopk", 0 },
		{ &k_logits_p1,              "logits_reduce_p1", 0 },
		{ &k_hc_expand,              "hc_expand", 0 },
		{ &k_hc_group_rmsnorm_quant, "hc_group_rmsnorm_quant", 0 },
		{ &k_hc_silu_scale_quant,    "hc_silu_scale_quant", 0 },
		{ &khcdownq8ksplit1,         "hcdownq8ksplit1", 0 },
		{ &khcdownq8ksplit4,         "hcdownq8ksplit4", 0 },
		{ &khcupmixq8xmx16,          "hcupmixq8xmx16", 0 },
		{ &khcupmixq8xmx8,           "hcupmixq8xmx8", 0 },
		{ &k_hc_inject_weights,      "hc_inject_weights", 0 },
		{ &k_hc_mix_reduce_quant,    "hc_mix_reduce_quant", 0 },
		{ &k_hc_inject_add,          "hc_inject_add", 0 },
		{ &kq8hcinjt1,               "q8hcinjt1", 0 },
		{ &kq8hcinjt8xmx,            "q8hcinjt8xmx", 0 },
		{ &kq8hcinjt32xmx,           "q8hcinjt32xmx", 0 },
		{ &kmoegatef32t16,           "moegatef32t16", 0 },
		{ &kmoepftopk,               "moepftopk", 0 },
		{ &kmoepfmeta,               "moepfmeta", 0 },
		{ &kmoepfscatter,            "moepfscatter", 0 },
		{ &kgrq4ew13t32,             "groupedq4ew13t32", 0 },
		{ &kgrq4ew2t32,              "groupedq4ew2t32", 0 },
		{ &kgrq8ew13t32,             "groupedq8ew13t32", 0 },
		{ &kgrq8ew2t32,              "groupedq8ew2t32", 0 },
		{ &kgrq8ew2t32acc,           "groupedq8ew2t32acc", 0 },
		{ &kgrq8ew13t32sub,          "groupedq8ew13t32sub", 0 },
		{ &kgrq8ew13t32swsub,        "groupedq8ew13t32swsub", 0 },
		{ &kgrq8ew2t32accsub,        "groupedq8ew2t32accsub", 0 },
		{ &kgatherq8sub,             "gatherq8sub", 0 },
		{ &kgemvf32abt16,            "gemvf32abt16", 0 },
		{ &kq8pairskt1,              "q8pairskt1", 0 },
		{ &kq8pairskt8xmx,           "q8pairskt8xmx", 0 },
		{ &k_hc_vec_add_moe_shared,  "hc_vec_add_moe_shared", 0 },
		{ &k_df_tap_copy,            "df_tap_copy", 0 },
		{ &k_df_grouped_conv,        "df_grouped_conv", 0 },
		{ &k_df_kv_norm_rope_store,  "df_kv_norm_rope_store", 0 },
		{ &k_df_qkv_norm_rope,       "df_qkv_norm_rope", 0 },
		{ &k_df_sw_attn,             "df_sw_attn", 0 },
		{ &k_df_sw_attn_split,       "df_sw_attn_split", 0 },
		{ &k_df_sw_attn_reduce,      "df_sw_attn_reduce", 0 },
		{ &kplegatenorm,             "plegatenorm", 0 },
		{ &kpleconvadd,              "pleconvadd", 0 },
		{ &kqsaqnormrope,            "qsaqnormrope", 0 },
		{ &kqsakupdate,              "qsakupdate", 0 },
		{ &kqsakupdate_par,          "qsakupdate_par", 0 },
		{ &kqsascore,                "qsascore", 0 },
		{ &kqsascore_t8,             "qsascore_t8", 0 },
		{ &kqsascore_xmx,            "qsascore_xmx", 0 },
		{ &kqsatopk,                 "qsatopk", 0 },
		{ &kattncoresparse,          "attncoresparse", 0 },
		{ &kqsaunion,                "qsaunion", 0 },
		{ &kqsalruresolve,           "qsalruresolve", 0 },
		{ &kattnflashsparse,         "attnflashsparse", 0 },
		{ &kattnflashsparsexmx,      "attnflashsparsexmx", 0 },
		{ &kattnflashsparsexmxf16,   "attnflashsparsexmxf16", 0 },
		{ &kkv4deqf16,               "kv4deqf16", 0 },
		{ &kattndecsparsexmx,        "attndecsparsexmx", 0 },
		{ &kmtpfcadd,                "mtpfcadd", 0 },
		{ &kkvcachescatter,          "kvcachescatter", 0 },
	};
	size_t ki;
	cl_int err;

	for(ki = 0; ki < sizeof(ktab) / sizeof(ktab[0]); ki++){
		cl_program p = (ktab[ki].use128 && gpuprog128 != NULL) ? gpuprog128 : gpuprog;
		*ktab[ki].dst = clCreateKernel(p, ktab[ki].name, &err);
		if(err != CL_SUCCESS)
			cldie(ktab[ki].name, err);
		if(getenv("AIGPU_KINFO") != NULL){
			size_t maxwg = 0;
			cl_ulong slm = 0, priv = 0, spill = 0;
			clGetKernelWorkGroupInfo(*ktab[ki].dst, gpudev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(maxwg), &maxwg, NULL);
			clGetKernelWorkGroupInfo(*ktab[ki].dst, gpudev, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(slm), &slm, NULL);
			clGetKernelWorkGroupInfo(*ktab[ki].dst, gpudev, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(priv), &priv, NULL);
			clGetKernelWorkGroupInfo(*ktab[ki].dst, gpudev, 0x4109, sizeof(spill), &spill, NULL);
			fprintf(stderr, "kinfo %-28s use128=%d maxwg=%4zu slm=%6llu priv=%5llu spill=%5llu\n",
				ktab[ki].name, ktab[ki].use128, maxwg,
				(unsigned long long)slm, (unsigned long long)priv, (unsigned long long)spill);
		}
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
	dev_rmax = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, MAXBATCHTOK_GPU * 256 * sizeof(float), NULL, &err);
	if(err != CL_SUCCESS) cldie("clCreateBuffer dev_rmax", err);
	dev_ridx = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, MAXBATCHTOK_GPU * 256 * sizeof(int), NULL, &err);
	if(err != CL_SUCCESS) cldie("clCreateBuffer dev_ridx", err);
	dev_rsum = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE, 128 * sizeof(float), NULL, &err);
	if(err != CL_SUCCESS) cldie("clCreateBuffer dev_rsum", err);
}

int
gpuinit(signed char *q4sub, float *log5e8)
{
	cl_int err;

	cl_uint alignbits = 0;

	if(gpuenabled)
		return 0;
	if(pickdevice() < 0)
		return -1;
	if(clGetDeviceInfo(gpudev, CL_DEVICE_MEM_BASE_ADDR_ALIGN, sizeof(alignbits), &alignbits, NULL) == CL_SUCCESS){
		size_t a = (size_t)alignbits >> 3;
		if(a > gpusubalign)
			gpusubalign = a;
	}
	gpuctx = clCreateContext(NULL, 1, &gpudev, NULL, NULL, &err);
	if(err != CL_SUCCESS)
		cldie("clCreateContext failed", err);
	gpuprofen = (getenv("AIGPU_PROF") != NULL || getenv("AIGPU_FULLPROF") != NULL);
	{
		cl_queue_properties qprops[] = { CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0 };
		gpuq = clCreateCommandQueueWithProperties(gpuctx, gpudev, gpuprofen ? qprops : NULL, &err);
	}
	if(err != CL_SUCCESS)
		cldie("clCreateCommandQueueWithProperties failed", err);
	gpuxferq = clCreateCommandQueueWithProperties(gpuctx, gpudev, NULL, &err);
	if(err != CL_SUCCESS)
		cldie("clCreateCommandQueueWithProperties xfer failed", err);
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
		if(layer == 0 && gpumodel.hccount > 0 && cfg->attnhcdown > 0 && cfg->attnhcup > 0){
			GpuTensor *dn = &gputensors[cfg->attnhcdown - 1];
			GpuTensor *up = &gputensors[cfg->attnhcup - 1];
			fprintf(stderr, "gpu_ocl: hc=%d lowrank=%d down=%dx%d(k=%d) up=%dx%d(k=%d) qsa=%d/%d nexp=%d gate=%d\n",
				gpumodel.hccount, gpumodel.hclowrank, dn->rows, dn->cols, dn->kind,
				up->rows, up->cols, up->kind, gpumodel.idxbudget, gpumodel.idxcompress,
				gpumodel.nexperts, cfg->gate);
		}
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
	if(kind == GPU_Q4_K128 || kind == GPU_Z7_K128)
		return ((rows & 15) == 0 && (cols & 127) == 0);
	if(kind == GPU_D2_5H_K64)
		return ((rows & 15) == 0 && (cols & 63) == 0);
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

#ifndef CL_MEM_FORCE_HOST_MEMORY_INTEL
#define CL_MEM_FORCE_HOST_MEMORY_INTEL (1UL << 20)
#endif

/* Pass CL_MEM_FORCE_HOST_MEMORY_INTEL so Intel NEO places pinned DMA staging
 * buffers (pf_stage_buf, plestage, kvrdpin, moeprom) in system RAM instead of
 * discrete VRAM; without it, ~1.9 GiB of staging buffers stay resident in VRAM
 * and starve the decode MoE hot cache. */
static void *
gpupinalloc(cl_mem_flags flags, size_t bytes, cl_command_queue q, cl_map_flags mflags, cl_mem *memout, cl_int *errout)
{
	cl_int err = CL_SUCCESS;
	cl_mem m;
	void *p;

	m = clCreateBuffer(gpuctx, flags | CL_MEM_ALLOC_HOST_PTR | CL_MEM_FORCE_HOST_MEMORY_INTEL, bytes, NULL, &err);
	if(err == CL_INVALID_VALUE)
		m = clCreateBuffer(gpuctx, flags | CL_MEM_ALLOC_HOST_PTR, bytes, NULL, &err);
	if(err != CL_SUCCESS || m == NULL){
		*memout = NULL;
		if(errout != NULL) *errout = err;
		return NULL;
	}
	p = clEnqueueMapBuffer(q, m, CL_TRUE, mflags, 0, bytes, 0, NULL, NULL, &err);
	if(err != CL_SUCCESS || p == NULL){
		clReleaseMemObject(m);
		*memout = NULL;
		if(errout != NULL) *errout = err;
		return NULL;
	}
	*memout = m;
	if(errout != NULL) *errout = CL_SUCCESS;
	return p;
}

/* Chunk pageable H2D/D2H transfers to <= 32 MiB to stay below Intel NEO's
 * 64 MiB 2 MiB-aligned userptr/VM_BIND threshold (intel/compute-runtime#1010),
 * avoiding xe hmm_range_fault timeouts under host compaction/reclaim. */
static int
clread(cl_mem buf, cl_bool block, size_t off, size_t bytes, void *dst, const char *what)
{
	unsigned char *p = (unsigned char *)dst;
	size_t done = 0;

	if(bytes == 0)
		return 0;
	while(done < bytes){
		size_t chunk = bytes - done;
		cl_bool last;
		cl_int err;
		if(chunk > CLXFERCHUNK)
			chunk = CLXFERCHUNK;
		last = (done + chunk == bytes) ? block : CL_FALSE;
		if(last)
			gpuwdarm(what, -1);
		err = clEnqueueReadBuffer(gpuq, buf, last, off + done, chunk, p + done, 0, NULL, NULL);
		if(last)
			gpuwddisarm();
		if(err != CL_SUCCESS){
			gpuwarn(what, err);
			return -1;
		}
		done += chunk;
	}
	return 0;
}

static int
clwrite(cl_mem buf, cl_bool block, size_t off, size_t bytes, const void *src, const char *what)
{
	const unsigned char *p = (const unsigned char *)src;
	size_t done = 0;

	if(bytes == 0)
		return 0;
	while(done < bytes){
		size_t chunk = bytes - done;
		cl_bool last;
		cl_int err;
		if(chunk > CLXFERCHUNK)
			chunk = CLXFERCHUNK;
		last = (done + chunk == bytes) ? block : CL_FALSE;
		if(last)
			gpuwdarm(what, -1);
		err = clEnqueueWriteBuffer(gpuq, buf, last, off + done, chunk, p + done, 0, NULL, NULL);
		if(last)
			gpuwddisarm();
		if(err != CL_SUCCESS){
			gpuwarn(what, err);
			return -1;
		}
		done += chunk;
	}
	return 0;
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
		if(clwrite(buf, CL_TRUE, (size_t)done, (size_t)chunk, stage, "gpuuploadfd write") < 0)
			cldie("gpuuploadfd write", -1);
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
		gpuwdarm("uploadx clEnqueueWriteBuffer", -1);
		err = clEnqueueWriteBuffer(gpuq, scratchx.mem, CL_TRUE, 0, totbytes, xq8, 0, NULL, NULL);
		gpuwddisarm();
	} else {
		int t;
		ensurehostx(totbytes);
		for(t = 0; t < ntok; t++)
			memcpy(host_xbuf + (size_t)t * rowbytes, (unsigned char*)xq8 + (size_t)t * (size_t)xq8stride, rowbytes);
		gpuwdarm("uploadx clEnqueueWriteBuffer", -1);
		err = clEnqueueWriteBuffer(gpuq, scratchx.mem, CL_TRUE, 0, totbytes, host_xbuf, 0, NULL, NULL);
		gpuwddisarm();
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
		} else if(ntok >= 32){
			size_t gsz[3] = { (size_t)((ntok + 63) / 64) * 16, 16, (size_t)((nrg + 15) / 16) };
			size_t l32[3] = { 16, 16, 1 };
			ClArg a[] = { AMEM(outbuf), AINT(outstride), AMEM(gt->buf), AMEM(xbuf), AINT(nblk), AINT(nsb), AINT(rg0), AINT(nrg), AINT(ntok), AINT(add_res) };
			gpuprof.nextbytes = (unsigned long long)nrg * (unsigned long long)nblk * 1056ULL
				+ (unsigned long long)ntok * ((unsigned long long)nsb * V3XACTSZ + (unsigned long long)nrg * 64ULL);
			gpuprof.nextops = 2ULL * (unsigned long long)ntok * (unsigned long long)nrg * 16ULL * (unsigned long long)nblk * 64ULL;
			gpuprof.nextopsf16 = 0;
			cllaunch(k_q8_t32_xmx, "q8_t32_xmx", 3, gsz, l32, a, 10, NULL);
		} else {
			size_t gsz[3] = { gx, 4, (size_t)((ntok + 7) / 8) };
			if(nosk){
				ClArg a[] = { AMEM(outbuf), AINT(outstride), AMEM(gt->buf), AMEM(xbuf), AINT(nblk), AINT(nsb), AINT(rg0), AINT(nrg), AINT(ntok), AINT(add_res) };
				cllaunch(k_q8_t8_nosk_xmx, "q8_t8_nosk_xmx", 3, gsz, lsz, a, 10, NULL);
			} else {
				ClArg a[] = { AMEM(outbuf), AINT(outstride), AMEM(gt->buf), AMEM(xbuf), AINT(nblk), AINT(nsb), AINT(rg0), AINT(ntok), AINT(add_res) };
				cllaunch(k_q8_t8_xmx, "q8_t8_xmx", 3, gsz, lsz, a, 9, NULL);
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
			size_t gsz[3] = { gx, 4, (size_t)((ntok + 7) / 8) };
			ClArg a[] = { AMEM(outbuf), AINT(outstride), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_q4pair), AMEM(buf_log5e8), AINT(n128g), AINT(gt->ngroups), AINT(rg0), AINT(ntok) };
			cllaunch(k_q4_t8_xmx, "q4_t8_xmx", 3, gsz, lsz, a, 11, NULL);
		}
	} else if(gt->kind == GPU_Z7_K128){
		int n128g = gt->gsize >> 7;
		cl_ulong doff = (cl_ulong)gt->doff;
		if(ntok == 1){
			size_t gsz[2] = { gx, 4 };
			if(nosk){
				ClArg a[] = { AMEM(outbuf), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_log5e8), AINT(n128g), AINT(gt->ngroups), AINT(rg0), AINT(nrg) };
				cllaunch(kz7t1nosk, "gemvz7k128t1nosk", 2, gsz, lsz, a, 9, NULL);
			} else {
				ClArg a[] = { AMEM(outbuf), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_log5e8), AINT(n128g), AINT(gt->ngroups), AINT(rg0) };
				cllaunch(kz7t1, "gemvz7k128t1", 2, gsz, lsz, a, 8, NULL);
			}
		} else if(nosk){
			int t8 = (ntok > 4);
			size_t gsz[3] = { gx, 4, (size_t)(t8 ? ((ntok + 7) / 8) : ((ntok + 3) / 4)) };
			ClArg a[] = { AMEM(outbuf), AINT(outstride), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_log5e8), AINT(n128g), AINT(gt->ngroups), AINT(rg0), AINT(nrg), AINT(ntok) };
			cllaunch(t8 ? kz7t8nosk : kz7t4nosk, t8 ? "gemmz7k128t8nosk" : "gemmz7k128t4nosk", 3, gsz, lsz, a, 11, NULL);
		} else {
			size_t gsz[3] = { gx, 4, (size_t)((ntok + 3) / 4) };
			ClArg a[] = { AMEM(outbuf), AINT(outstride), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_log5e8), AINT(n128g), AINT(gt->ngroups), AINT(rg0), AINT(ntok) };
			cllaunch(kz7tn, "gemmz7k128tn", 3, gsz, lsz, a, 10, NULL);
		}
	} else if(gt->kind == GPU_D2_5H_K64){
		int n64g = gt->gsize >> 6;
		cl_ulong doff = (cl_ulong)gt->doff;
		if(ntok == 1){
			size_t gsz[2] = { gx, 4 };
			if(nosk){
				ClArg a[] = { AMEM(outbuf), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_log5e8), AINT(n64g), AINT(gt->ngroups), AINT(rg0), AINT(nrg) };
				cllaunch(kd25ht1nosk, "gemvd25hk64t1nosk", 2, gsz, lsz, a, 9, NULL);
			} else {
				ClArg a[] = { AMEM(outbuf), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_log5e8), AINT(n64g), AINT(gt->ngroups), AINT(rg0) };
				cllaunch(kd25ht1, "gemvd25hk64t1", 2, gsz, lsz, a, 8, NULL);
			}
		} else if(nosk){
			int t8 = (ntok > 4);
			size_t gsz[3] = { gx, 4, (size_t)(t8 ? ((ntok + 7) / 8) : ((ntok + 3) / 4)) };
			ClArg a[] = { AMEM(outbuf), AINT(outstride), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_log5e8), AINT(n64g), AINT(gt->ngroups), AINT(rg0), AINT(nrg), AINT(ntok) };
			cllaunch(t8 ? kd25ht8nosk : kd25ht4nosk, t8 ? "gemmd25hk64t8nosk" : "gemmd25hk64t4nosk", 3, gsz, lsz, a, 11, NULL);
		} else {
			size_t gsz[3] = { gx, 4, (size_t)((ntok + 3) / 4) };
			ClArg a[] = { AMEM(outbuf), AINT(outstride), AMEM(gt->buf), AU64(doff), AMEM(xbuf), AMEM(buf_log5e8), AINT(n64g), AINT(gt->ngroups), AINT(rg0), AINT(ntok) };
			cllaunch(kd25htn, "gemmd25hk64tn", 3, gsz, lsz, a, 10, NULL);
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
	int nrg1, nrg2, nrg3, ntot, nblk, nsb;
	cl_mem b2, b3, out2, out3;
	size_t lsz[3] = { 16, 4, 1 };

	if(g1->kind == GPU_Q4_K128 && (g2 == NULL || g2->kind == GPU_Q4_K128) && (g3 == NULL || g3->kind == GPU_Q4_K128) && ntok > 1){
		int n128g = g1->gsize >> 7;
		cl_ulong d1 = (cl_ulong)g1->doff;
		cl_ulong d2 = (g2 != NULL) ? (cl_ulong)g2->doff : 0;
		cl_ulong d3 = (g3 != NULL) ? (cl_ulong)g3->doff : 0;
		size_t gsz[3];
		nrg1 = g1->rows >> 4;
		nrg2 = (g2 != NULL) ? (g2->rows >> 4) : 0;
		nrg3 = (g3 != NULL) ? (g3->rows >> 4) : 0;
		ntot = nrg1 + nrg2 + nrg3;
		b2 = (g2 != NULL) ? g2->buf : buf_dummy;
		b3 = (g3 != NULL) ? g3->buf : buf_dummy;
		out2 = (g2 != NULL) ? o2 : buf_dummy;
		out3 = (g3 != NULL) ? o3 : buf_dummy;
		gsz[0] = (size_t)((ntot + 3) / 4) * 16;
		gsz[1] = 4;
		gsz[2] = (size_t)((ntok + 7) / 8);
		{
			ClArg a[] = {
				AMEM(o1), AINT(s1), AMEM(g1->buf), AU64(d1), AINT(nrg1),
				AMEM(out2), AINT(s2), AMEM(b2), AU64(d2), AINT(nrg2),
				AMEM(out3), AINT(s3), AMEM(b3), AU64(d3), AINT(nrg3),
				AMEM(xbuf), AMEM(buf_q4pair), AMEM(buf_log5e8),
				AINT(n128g), AINT(g1->ngroups), AINT(ntok),
			};
			cllaunch(k_q4_qkv_t8_xmx, "q4_qkv_t8_xmx", 3, gsz, lsz, a, 21, NULL);
		}
		return;
	}
	if(g1->kind != GPU_Q8_K64 || (g2 != NULL && g2->kind != GPU_Q8_K64) || (g3 != NULL && g3->kind != GPU_Q8_K64)){
		enqueuegemm(o1, s1, g1, xbuf, ntok, 0, g1->rows);
		if(g2 != NULL)
			enqueuegemm(o2, s2, g2, xbuf, ntok, 0, g2->rows);
		if(g3 != NULL)
			enqueuegemm(o3, s3, g3, xbuf, ntok, 0, g3->rows);
		return;
	}
	nrg1 = g1->rows >> 4;
	nrg2 = (g2 != NULL) ? (g2->rows >> 4) : 0;
	nrg3 = (g3 != NULL) ? (g3->rows >> 4) : 0;
	ntot = nrg1 + nrg2 + nrg3;
	nblk = g1->cols >> 6;
	nsb = (g1->cols + 127) >> 7;
	b2 = (g2 != NULL) ? g2->buf : buf_dummy;
	b3 = (g3 != NULL) ? g3->buf : buf_dummy;
	out2 = (g2 != NULL) ? o2 : buf_dummy;
	out3 = (g3 != NULL) ? o3 : buf_dummy;

	if(ntok == 1){
		size_t gsz[2] = { (size_t)((ntot + 3) / 4) * 16, 4 };
		ClArg a[] = {
			AMEM(o1), AMEM(g1->buf), AINT(nrg1),
			AMEM(out2), AMEM(b2), AINT(nrg2),
			AMEM(out3), AMEM(b3), AINT(nrg3),
			AMEM(xbuf), AINT(nblk),
		};
		cllaunch(k_q8_qkv_t1, "q8_qkv_t1", 2, gsz, lsz, a, 11, NULL);
	} else if(ntok >= 32){
		size_t gsz[3] = { (size_t)((ntok + 63) / 64) * 16, 16, (size_t)((ntot + 15) / 16) };
		size_t l32[3] = { 16, 16, 1 };
		ClArg a[] = {
			AMEM(o1), AINT(s1), AMEM(g1->buf), AINT(nrg1),
			AMEM(out2), AINT(s2), AMEM(b2), AINT(nrg2),
			AMEM(out3), AINT(s3), AMEM(b3), AINT(nrg3),
			AMEM(xbuf), AINT(nblk), AINT(nsb), AINT(ntok),
		};
		gpuprof.nextbytes = (unsigned long long)ntot * (unsigned long long)nblk * 1056ULL
			+ (unsigned long long)ntok * ((unsigned long long)nsb * V3XACTSZ + (unsigned long long)ntot * 64ULL);
		gpuprof.nextops = 2ULL * (unsigned long long)ntok * (unsigned long long)ntot * 16ULL * (unsigned long long)nblk * 64ULL;
		gpuprof.nextopsf16 = 0;
		cllaunch(k_q8_qkv_t32_xmx, "q8_qkv_t32_xmx", 3, gsz, l32, a, 16, NULL);
	} else {
		size_t gsz[3] = { (size_t)((ntot + 3) / 4) * 16, 4, (size_t)((ntok + 7) / 8) };
		ClArg a[] = {
			AMEM(o1), AINT(s1), AMEM(g1->buf), AINT(nrg1),
			AMEM(out2), AINT(s2), AMEM(b2), AINT(nrg2),
			AMEM(out3), AINT(s3), AMEM(b3), AINT(nrg3),
			AMEM(xbuf), AINT(nblk), AINT(nsb), AINT(ntok),
		};
		cllaunch(k_q8_qkv_t8_xmx, "q8_qkv_t8_xmx", 3, gsz, lsz, a, 16, NULL);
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
		pinned_ocap = 0;
	}
	pinned_optr = (float*)gpupinalloc(CL_MEM_READ_WRITE, need, gpuq, CL_MAP_READ | CL_MAP_WRITE, &pinned_obuf, &err);
	if(pinned_optr == NULL){
		gpuwarn("ensurepinnedo gpupinalloc", err);
		pinned_ocap = 0;
		return;
	}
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
			if(pinned_optr != NULL){
				gpuwdarm("readout pinned", -1);
				err = clEnqueueReadBuffer(gpuq, devbuf, CL_TRUE, 0, bytes, pinned_optr, 0, NULL, NULL);
				gpuwddisarm();
				if(err != CL_SUCCESS){
					gpuwarn("readout pinned clEnqueueReadBuffer", err);
					return;
				}
				memcpy(dst, pinned_optr, bytes);
				return;
			}
			/* Pinned map failed (e.g. VRAM contention): clear transient error and read directly into dst. */
			gpuerrclear();
		}
		if(blocking)
			gpuwdarm("readout", -1);
		err = clEnqueueReadBuffer(gpuq, devbuf, blocking, 0, bytes, dst, 0, NULL, NULL);
		if(blocking)
			gpuwddisarm();
		if(err != CL_SUCCESS){
			gpuwarn("readout clEnqueueReadBuffer", err);
			return;
		}
	} else {
		int t;
		ensurepinnedo(bytes);
		if(pinned_optr != NULL){
			gpuwdarm("readout scatter pinned", -1);
			err = clEnqueueReadBuffer(gpuq, devbuf, CL_TRUE, 0, bytes, pinned_optr, 0, NULL, NULL);
			gpuwddisarm();
			if(err != CL_SUCCESS){
				gpuwarn("readout clEnqueueReadBuffer scatter", err);
				return;
			}
			for(t = 0; t < ntok; t++)
				memcpy(dst + (size_t)t * (size_t)dststride, pinned_optr + (size_t)t * (size_t)rows, (size_t)rows * sizeof(float));
		} else {
			float *tmp = (float*)malloc(bytes);
			gpuerrclear();
			if(tmp == NULL){
				gpuwarn("readout malloc", CL_OUT_OF_HOST_MEMORY);
				return;
			}
			gpuwdarm("readout scatter", -1);
			err = clEnqueueReadBuffer(gpuq, devbuf, CL_TRUE, 0, bytes, tmp, 0, NULL, NULL);
			gpuwddisarm();
			if(err != CL_SUCCESS){
				free(tmp);
				gpuwarn("readout clEnqueueReadBuffer scatter", err);
				return;
			}
			for(t = 0; t < ntok; t++)
				memcpy(dst + (size_t)t * (size_t)dststride, tmp + (size_t)t * (size_t)rows, (size_t)rows * sizeof(float));
			free(tmp);
		}
	}
}

void
gpugemv1(float *out, long long outstride, int gpuid, void *xq8, int xq8stride, int ntok)
{
	GpuTensor *gt = &gputensors[gpuid - 1];
	size_t obytes = (size_t)ntok * (size_t)gt->rows * sizeof(float);

	pthread_mutex_lock(&gpulock);
	gpuprof.bucket = GPROFMTPFC;
	arenaensure(arenaalignup(obytes));
	arenasub(&scratcho1, 0, obytes);
	uploadx(xq8, xq8stride, gt->cols, ntok);
	enqueuegemm(scratcho1.mem, gt->rows, gt, scratchx.mem, ntok, 0, gt->rows);
	readout(out, outstride, scratcho1.mem, gt->rows, ntok, CL_TRUE);
	gpuprof.bucket = GPROFOTHER;
	pthread_mutex_unlock(&gpulock);
}

static void enqquantv3(cl_mem dstq8, cl_mem srcf32, int cols, int ntok);

void
gpumtpfcq4(int embid, int hidid, float *xb, float *hcnorm, int ntok)
{
	GpuModelCfg *m = &gpumodel;
	GpuTensor *ge = &gputensors[embid - 1];
	GpuTensor *gh = &gputensors[hidid - 1];
	int dim = m->dmodel, hcc = m->hccount;
	int nhrows = ntok * hcc;
	int nsb = (dim + 127) >> 7;
	size_t embbytes = (size_t)ntok * (size_t)dim * sizeof(float);
	size_t hbytes = (size_t)nhrows * (size_t)dim * sizeof(float);
	size_t gsz[2] = { ((size_t)dim + 255UL) & ~255UL, (size_t)ntok };
	size_t lsz[2] = { 256UL, 1UL };
	cl_int err;

	pthread_mutex_lock(&gpulock);
	gpuvramreclaim();
	if(gpuprof.active){
		gpuprof.sampleon = (gpuprof.fullprof || (gpuprof.nsteps % 7ULL) == 0);
		gpuprof.nsteps++;
		if(gpuprof.sampleon)
			gpuprof.nprofsteps++;
	}
	gpuprof.bucket = GPROFMTPFC;
	devbufensure(&devxb, embbytes, CL_MEM_READ_WRITE);
	devbufensure(&devx, (size_t)nhrows * (size_t)dim * sizeof(cl_ushort), CL_MEM_READ_WRITE);
	arenaensure(arenaalignup(hbytes) + arenaalignup(embbytes));
	arenasub(&devhcnorm, 0, hbytes);
	arenasub(&scratcho1, arenaalignup(hbytes), embbytes);
	devbufensure(&scratchx, (size_t)nhrows * (size_t)nsb * V3XACTSZ, CL_MEM_READ_WRITE);

	{
		static float *mtpstgemb;
		static size_t mtpstgembcap;
		static float *mtpstgh;
		static size_t mtpstghcap;
		static cl_event mtpwrev;

		if(mtpwrev != NULL){
			gpuwaitevent(&mtpwrev, "mtpwrev wait", -1);
			clReleaseEvent(mtpwrev);
			mtpwrev = NULL;
		}
		if(embbytes > mtpstgembcap){
			float *p = realloc(mtpstgemb, embbytes);
			if(p != NULL){
				mtpstgemb = p;
				mtpstgembcap = embbytes;
			}
		}
		if(hbytes > mtpstghcap){
			float *p = realloc(mtpstgh, hbytes);
			if(p != NULL){
				mtpstgh = p;
				mtpstghcap = hbytes;
			}
		}
		if(mtpstgemb != NULL && mtpstgh != NULL && mtpstgembcap >= embbytes && mtpstghcap >= hbytes){
			memcpy(mtpstgemb, xb, embbytes);
			memcpy(mtpstgh, hcnorm, hbytes);
			err = clEnqueueWriteBuffer(gpuq, devxb.mem, CL_FALSE, 0, embbytes, mtpstgemb, 0, NULL, NULL);
			err |= clEnqueueWriteBuffer(gpuq, devhcnorm.mem, CL_FALSE, 0, hbytes, mtpstgh, 0, NULL, &mtpwrev);
		} else {
			err = clEnqueueWriteBuffer(gpuq, devxb.mem, CL_TRUE, 0, embbytes, xb, 0, NULL, NULL);
			err |= clEnqueueWriteBuffer(gpuq, devhcnorm.mem, CL_TRUE, 0, hbytes, hcnorm, 0, NULL, NULL);
		}
	}
	if(err != CL_SUCCESS){
		gpuwarn("gpumtpfcq4 write", err);
		pthread_mutex_unlock(&gpulock);
		return;
	}
	enqquantv3(scratchx.mem, devxb.mem, dim, ntok);
	enqueuegemm(scratcho1.mem, dim, ge, scratchx.mem, ntok, 0, dim);
	enqquantv3(scratchx.mem, devhcnorm.mem, dim, nhrows);
	enqueuegemm(devhcnorm.mem, dim, gh, scratchx.mem, nhrows, 0, dim);
	{
		ClArg a[] = { AMEM(devx.mem), AMEM(devhcnorm.mem), AMEM(scratcho1.mem), AINT(dim), AINT(hcc), AINT(ntok) };
		cllaunch(kmtpfcadd, "mtpfcadd", 2, gsz, lsz, a, 6, NULL);
	}
	gpuprof.bucket = GPROFOTHER;
	pthread_mutex_unlock(&gpulock);
}

static void
clsgemmsplit(GpuTensor *gt, int ntok, int r0a, int r1a, int r0b, int r1b, cl_mem_flags oflags)
{
	int na = r1a - r0a, nb = r1b - r0b;

	(void)oflags;
	{
		size_t sa = na > 0 ? (size_t)ntok * (size_t)na * sizeof(float) : 0;
		size_t sb = nb > 0 ? (size_t)ntok * (size_t)nb * sizeof(float) : 0;
		if(sa + sb > 0)
			arenaensure(arenaalignup(sa) + arenaalignup(sb));
		if(na > 0){
			arenasub(&scratcho1, 0, sa);
			enqueuegemm(scratcho1.mem, na, gt, scratchx.mem, ntok, r0a, r1a);
		}
		if(nb > 0){
			arenasub(&scratcho2, arenaalignup(sa), sb);
			enqueuegemm(scratcho2.mem, nb, gt, scratchx.mem, ntok, r0b, r1b);
		}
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

static int
allockvpair(GpuSession *gs, int sid, cl_mem *kc, cl_mem *vc, size_t ksz, size_t vsz, const char *wk, const char *wv)
{
	cl_int err;

	*kc = clbufalloc_retry(CL_MEM_READ_WRITE, ksz, NULL, sid, &err);
	if(*kc == NULL){
		gpuwarn(wk, err);
		return -1;
	}
	*vc = clbufalloc_retry(CL_MEM_READ_WRITE, vsz, NULL, sid, &err);
	if(*vc == NULL){
		gpuwarn(wv, err);
		clReleaseMemObject(*kc);
		*kc = NULL;
		return -1;
	}
	gs->vrambytes += (long long)(ksz + vsz);
	gpuvrambytes += (long long)(ksz + vsz);
	return 0;
}

static void sessbufs(GpuSession *gs, cl_mem **devp);

int
gpusessioninit(int nfull, int maxseq, int nlinear, int hasbak, long long pleconvsz, int kvprec)
{
	GpuModelCfg *m = &gpumodel;
	GpuSession *gs = NULL;
	int i, sid = 0, nused = 0;

	if(!gpuenabled)
		return 0;
	assert(m->dhead == 64 || m->dhead == 128 || m->dhead == 256);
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
		fprintf(stderr, "gpu_ocl: gpusessioninit: too many sessions (%d)\n", MAXGPUSESSIONS);
		return 0;
	}

	memset(gs, 0, sizeof(*gs));
	gs->used = 1;
	gs->lastuse = ++gpuseq;
	gs->nfull = nfull;
	gs->maxseq = maxseq;
	gs->capseq = maxseq > 16384 ? 16384 : maxseq;
	if(m->idxcompress > 0 && gs->capseq < maxseq){
		int rem = gs->capseq % m->idxcompress;
		if(rem != 0){
			gs->capseq += m->idxcompress - rem;
			if(gs->capseq > maxseq)
				gs->capseq = maxseq;
		}
	}
	gs->nlinear = nlinear;
	gs->has_bak = hasbak;
	assert(kvprec == KVQUANT || kvprec == KVBF16);
	gs->kvprec = kvprec;
	if(kvprec == KVBF16){
		gs->krowb = gs->vrowb = 2 * (size_t)m->dhead;
	} else {
		gs->krowb = (size_t)(m->dhead >> 1) + 4;
		gs->vrowb = (size_t)(m->dhead >> 1) + 4;
	}
	/* Evict LRU idle sessions before allocating: without this, a new
	 * session on a full GPU hit cldie inside clbufnew instead of reclaiming
	 * VRAM. Sizes mirror the allocations below - keep in sync. The shared
	 * MTP bak rings are excluded: they are sized MTP_MAX_DRAFT_GPU * per-session
	 * state and only grow on the first session init. exclude_sid guards the
	 * fresh slot: used=1 with lastuse 0 would otherwise make it the victim. */
	{
		long long need = 0;
		size_t maxblks = 0;
		if(m->idxnheads > 0 && m->idxcompress > 0 && m->idxheaddim > 0)
			maxblks = (size_t)(gs->capseq / m->idxcompress);
		if(nfull > 0){
			need += (long long)nfull * m->nkvheads * gs->capseq * (gs->krowb + gs->vrowb);
			if(maxblks > 0)
				need += (long long)nfull * maxblks * m->idxheaddim * sizeof(unsigned short)
					+ (long long)nfull * m->idxcompress * m->idxheaddim * sizeof(float);
		}
		if(m->mtpnlayers > 0){
			need += (long long)m->mtpnlayers * m->nkvheads * gs->capseq * (gs->krowb + gs->vrowb);
			if(maxblks > 0)
				need += (long long)m->mtpnlayers * maxblks * m->idxheaddim * sizeof(unsigned short)
					+ 2 * (long long)m->mtpnlayers * m->idxcompress * m->idxheaddim * sizeof(float);
		}
		if(nlinear > 0)
			need += (long long)nlinear * m->nvheads * m->dk * m->dv * sizeof(float)
				+ (long long)nlinear * m->convdim * (m->K - 1) * sizeof(float);
		if(pleconvsz > 0)
			need += pleconvsz;
		if(gpudflash.nlayers > 0)
			need += 2LL * gpudflash.nlayers * gpudflash.nkvheads * gpudflash.sliding_window * gpudflash.dhead * (long long)sizeof(unsigned short);
		{
			long long kvneed = (nfull > 0) ? ((long long)nfull * m->nkvheads * gs->capseq * (long long)(gs->krowb + gs->vrowb)) : 0;
			long long kvcneed = (nfull > 0) ? ((long long)nfull * m->nkvheads * KVCCAP * (long long)(gs->krowb + gs->vrowb)) : 0;
			gs->kvresident = 1;
			if(nfull > 0 && m->idxnheads > 0 && gs->kvprec != KVBF16)
				gs->kvresident = 0;
			if(!gs->kvresident)
				need -= (kvneed - kvcneed);
			if(need > 0)
				evict_lru_locked(need, sid);
		}
	}

	{
		if(nfull > 0){
			size_t ksz = (size_t)nfull * (size_t)m->nkvheads * (size_t)gs->capseq * gs->krowb;
			size_t vsz = (size_t)nfull * (size_t)m->nkvheads * (size_t)gs->capseq * gs->vrowb;
			if(gs->kvresident){
				if(allockvpair(gs, sid, &gs->kcache, &gs->vcache, ksz, vsz,
						"gpusessioninit kcache", "gpusessioninit vcache") < 0)
					goto initfail;
			} else {
				size_t cksz = (size_t)nfull * (size_t)m->nkvheads * (size_t)KVCCAP * gs->krowb;
				size_t cvsz = (size_t)nfull * (size_t)m->nkvheads * (size_t)KVCCAP * gs->vrowb;
				int comp = (m->idxcompress > 0) ? m->idxcompress : 4;
				gs->hostkcache = calloc(1, ksz);
				gs->hostvcache = calloc(1, vsz);
				if(gs->hostkcache == NULL || gs->hostvcache == NULL)
					goto initfail;
				if(allockvpair(gs, sid, &gs->kcache, &gs->vcache, cksz, cvsz,
						"gpusessioninit kcache_c", "gpusessioninit vcache_c") < 0)
					goto initfail;
				if(kvcacheinit(gs, (gs->capseq + comp - 1) / comp) < 0)
					goto initfail;
			}
		}
		if(m->mtpnlayers > 0 && allockvpair(gs, sid, &gs->mtp_kcache, &gs->mtp_vcache,
				(size_t)m->mtpnlayers * (size_t)m->nkvheads * (size_t)gs->capseq * gs->krowb,
				(size_t)m->mtpnlayers * (size_t)m->nkvheads * (size_t)gs->capseq * gs->vrowb,
				"gpusessioninit mtp_kcache", "gpusessioninit mtp_vcache") < 0)
			goto initfail;
	}
	if(nlinear > 0){
		cl_int err;
		gs->statesz = (size_t)nlinear * (size_t)m->nvheads * (size_t)m->dk * (size_t)m->dv * sizeof(float);
		gs->convsz = (size_t)nlinear * (size_t)m->convdim * (size_t)(m->K - 1) * sizeof(float);
		gs->gdn_state = clbufalloc_retry(CL_MEM_READ_WRITE, gs->statesz, NULL, sid, &err);
		if(gs->gdn_state == NULL){ gpuwarn("gpusessioninit gdn_state", err); goto initfail; }
		gs->gdn_conv = clbufalloc_retry(CL_MEM_READ_WRITE, gs->convsz, NULL, sid, &err);
		if(gs->gdn_conv == NULL){ gpuwarn("gpusessioninit gdn_conv", err); goto initfail; }
		zero_dev_buf(gs->gdn_state, gs->statesz);
		zero_dev_buf(gs->gdn_conv, gs->convsz);
		gs->vrambytes += (long long)(gs->statesz + gs->convsz);
		gpuvrambytes += (long long)(gs->statesz + gs->convsz);
		if(hasbak){
			size_t nlh = (size_t)nlinear * (size_t)m->nvheads;
			size_t nslots = (size_t)(MTP_MAX_DRAFT_GPU + 1);
			devbufensure(&gdnkbak[0], nslots * nlh * (size_t)m->dk * sizeof(float), CL_MEM_READ_WRITE);
			devbufensure(&gdndeltabak[0], nslots * nlh * (size_t)m->dv * sizeof(float), CL_MEM_READ_WRITE);
			devbufensure(&gdndecaybak[0], nslots * nlh * sizeof(float), CL_MEM_READ_WRITE);
			devbufensure(&gdnconvbak[0], nslots * (size_t)nlinear * (size_t)m->convdim * sizeof(float), CL_MEM_READ_WRITE);
		}
	}
	if(pleconvsz > 0){
		cl_int err;
		gs->pleconvsz = (size_t)pleconvsz;
		gs->pleconv = clbufalloc_retry(CL_MEM_READ_WRITE, gs->pleconvsz, NULL, sid, &err);
		if(gs->pleconv == NULL){ gpuwarn("gpusessioninit pleconv", err); goto initfail; }
		zero_dev_buf(gs->pleconv, gs->pleconvsz);
		gs->vrambytes += (long long)gs->pleconvsz;
		gpuvrambytes += (long long)gs->pleconvsz;
		if(hasbak)
			devbufensure(&pleconvbak[0], (size_t)MTP_MAX_DRAFT_GPU * gs->pleconvsz, CL_MEM_READ_WRITE);
	}
	if(m->idxnheads > 0 && m->idxcompress > 0 && m->idxheaddim > 0){
		size_t maxblks = (size_t)(gs->capseq / m->idxcompress);
		cl_int err;
		if(nfull > 0){
			size_t bsz = (size_t)nfull * maxblks * (size_t)m->idxheaddim * sizeof(unsigned short);
			size_t rsz = (size_t)nfull * (size_t)m->idxcompress * (size_t)m->idxheaddim * sizeof(float);
			gs->idxkrawsz = rsz;
			gs->idxkblk = clbufalloc_retry(CL_MEM_READ_WRITE, bsz, NULL, sid, &err);
			if(gs->idxkblk == NULL){ gpuwarn("gpusessioninit idxkblk", err); goto initfail; }
			gs->idxkraw = clbufalloc_retry(CL_MEM_READ_WRITE, rsz, NULL, sid, &err);
			if(gs->idxkraw == NULL){ gpuwarn("gpusessioninit idxkraw", err); goto initfail; }
			zero_dev_buf(gs->idxkraw, rsz);
			gs->vrambytes += (long long)(bsz + rsz);
			gpuvrambytes += (long long)(bsz + rsz);
			if(hasbak)
				devbufensure(&idxkrawbak[0], (size_t)MTP_MAX_DRAFT_GPU * rsz, CL_MEM_READ_WRITE);
		}
		if(m->mtpnlayers > 0){
			size_t mbsz = (size_t)m->mtpnlayers * maxblks * (size_t)m->idxheaddim * sizeof(unsigned short);
			size_t mrsz = (size_t)m->mtpnlayers * (size_t)m->idxcompress * (size_t)m->idxheaddim * sizeof(float);
			gs->mtpidxkrawsz = mrsz;
			gs->mtpidxkblk = clbufalloc_retry(CL_MEM_READ_WRITE, mbsz, NULL, sid, &err);
			if(gs->mtpidxkblk == NULL){ gpuwarn("gpusessioninit mtpidxkblk", err); goto initfail; }
			gs->mtpidxkraw = clbufalloc_retry(CL_MEM_READ_WRITE, mrsz, NULL, sid, &err);
			if(gs->mtpidxkraw == NULL){ gpuwarn("gpusessioninit mtpidxkraw", err); goto initfail; }
			gs->mtpidxkrawbak = clbufalloc_retry(CL_MEM_READ_WRITE, mrsz, NULL, sid, &err);
			if(gs->mtpidxkrawbak == NULL){ gpuwarn("gpusessioninit mtpidxkrawbak", err); goto initfail; }
			zero_dev_buf(gs->mtpidxkraw, mrsz);
			zero_dev_buf(gs->mtpidxkrawbak, mrsz);
			gs->vrambytes += (long long)(mbsz + 2 * mrsz);
			gpuvrambytes += (long long)(mbsz + 2 * mrsz);
		}
	}
	if(gpudflash.nlayers > 0){
		size_t dfsz = (size_t)gpudflash.nlayers * (size_t)gpudflash.nkvheads * (size_t)gpudflash.sliding_window * (size_t)gpudflash.dhead * sizeof(unsigned short);
		gs->df_kvsz = dfsz;
		if(allockvpair(gs, sid, &gs->df_kcache, &gs->df_vcache, dfsz, dfsz, "gpusessioninit df_kcache", "gpusessioninit df_vcache") < 0)
			goto initfail;
	}
	if(gpuvramtotal > 0 && gpuvrambytes > gpuvramlimit() - (gpuvramtotal * 5) / 100)
		fprintf(stderr, "gpu_ocl: warning: %.2f / %.2f GiB VRAM allocated across %d session(s); eviction may cause GPU timeouts\n",
			(double)gpuvrambytes / (1024.0 * 1024.0 * 1024.0),
			(double)gpuvramtotal / (1024.0 * 1024.0 * 1024.0), nused + 1);
	/* In-order queue guarantees zero_dev_buf completes before any kernel on this session; avoid stalling srvproc on clFinish. */
	gpuflush("gpusessioninit clFlush");
	pthread_mutex_unlock(&gpulock);
	return sid;

initfail:
	{
		cl_mem *devp[SESSNBUFS];
		sessbufs(gs, devp);
		for(i = 0; i < SESSNBUFS; i++){
			if(*devp[i] != NULL)
				clReleaseMemObject(*devp[i]);
		}
		if(kvrdpin_gs == gs)
		kvrdpindrain();
	free(gs->hostkcache);
		free(gs->hostvcache);
		kvcachefree(gs);
		gpuvrambytes -= gs->vrambytes;
		memset(gs, 0, sizeof(*gs));
		pthread_mutex_unlock(&gpulock);
		return 0;
	}
}

static void
sessbufs(GpuSession *gs, cl_mem **devp)
{
	devp[0] = &gs->kcache;
	devp[1] = &gs->vcache;
	devp[2] = &gs->mtp_kcache;
	devp[3] = &gs->mtp_vcache;
	devp[4] = &gs->gdn_state;
	devp[5] = &gs->gdn_conv;
	devp[6] = &gs->pleconv;
	devp[7] = &gs->idxkblk;
	devp[8] = &gs->idxkraw;
	devp[9] = &gs->mtpidxkblk;
	devp[10] = &gs->mtpidxkraw;
	devp[11] = &gs->mtpidxkrawbak;
	devp[12] = &gs->df_kcache;
	devp[13] = &gs->df_vcache;
	devp[14] = &gs->devcblk;
	devp[15] = &gs->devcage;
	devp[16] = &gs->devcslot;
}

static int
sess_evict_locked(int sid)
{
	GpuSession *gs = &gpusessions[sid - 1];
	cl_mem *devp[SESSNBUFS];
	void *tmpbuf[SESSNBUFS];
	size_t tmpsz[SESSNBUFS];
	int i;

	if(!gs->used || gs->evicted)
		return 0;
	memset(tmpbuf, 0, sizeof(tmpbuf));
	memset(tmpsz, 0, sizeof(tmpsz));
	sessbufs(gs, devp);
	/* Stage all reads into host RAM before releasing any device buffer so a
	 * mid-eviction read/malloc failure leaves the session intact on GPU. */
	for(i = 0; i < SESSNBUFS; i++){
		size_t sz = 0;
		cl_int err;
		if(*devp[i] == NULL)
			continue;
		err = clGetMemObjectInfo(*devp[i], CL_MEM_SIZE, sizeof(size_t), &sz, NULL);
		if(err != CL_SUCCESS || sz == 0){
			gpuwarn("sess_evict clGetMemObjectInfo", err);
			goto evictfail;
		}
		tmpbuf[i] = malloc(sz);
		if(tmpbuf[i] == NULL){
			gpuwarn("sess_evict oom", -1);
			goto evictfail;
		}
		if(clread(*devp[i], CL_TRUE, 0, sz, tmpbuf[i], "sess_evict clread") < 0)
			goto evictfail;
		tmpsz[i] = sz;
	}
	for(i = 0; i < SESSNBUFS; i++){
		if(*devp[i] != NULL){
			clReleaseMemObject(*devp[i]);
			*devp[i] = NULL;
		}
		gs->hostbuf[i] = tmpbuf[i];
		gs->bufsz[i] = tmpsz[i];
	}
	gs->evicted = 1;
	if(gs->vrambytes >= MOEREGROWTRIGGER)
		moeregrow = 1;
	gpuvrambytes -= gs->vrambytes;
	fprintf(stderr, "gpu_ocl: evicted session %d (%.2f GiB) to host RAM\n",
		sid, (double)gs->vrambytes / (1024.0 * 1024.0 * 1024.0));
	return 0;

evictfail:
	for(i = 0; i < SESSNBUFS; i++)
		free(tmpbuf[i]);
	return -1;
}

static void
evict_idle_sessions_locked(long long need, int exclude_sid)
{
	while(gpuvramtotal > 0){
		if(gpuvramused() + need <= gpuvramlimit())
			break;
		int best = -1;
		unsigned long long bestuse = ~0ULL;
		int i;
		for(i = 0; i < MAXGPUSESSIONS; i++){
			GpuSession *gs = &gpusessions[i];
			if(!gs->used || gs->evicted || gs->pinned || (i + 1) == exclude_sid)
				continue;
			if(gs->lastuse < bestuse){
				bestuse = gs->lastuse;
				best = i + 1;
			}
		}
		if(best < 0)
			break;
		if(sess_evict_locked(best) < 0)
			break;
	}
}

static void
kvcachefree(GpuSession *gs)
{
	free(gs->kvcblk);
	free(gs->kvcage);
	free(gs->kvcslot);
	gs->kvcblk = NULL;
	gs->kvcage = NULL;
	gs->kvcslot = NULL;
	gs->kvcmaxblks = 0;
	gs->kvcstep = 0;
}

/* Device-resident mirror of the host LRU arrays - slot->block (cblk),
 * per-slot age stamps (cage), block->slot (cslot) - so a device kernel can
 * run the block-cache policy without reading the arrays back over PCIe.
 * Allocated once in kvcacheinit and initialized to the same empty state as
 * the host arrays; the host arrays remain authoritative until a device-side
 * resolve lands. Registered in sessbufs, so eviction reads the mirror back
 * to host RAM and restore re-uploads it like any other session buffer.
 * devcslotblks pins the cslot mirror's capacity at allocation time: a later
 * kvcachegrow extends only the host cslot, so sizing any mirror operation
 * from the live kvcmaxblks would overflow the buffer once capseq grows past
 * init. Mirror failure is not fatal: the host LRU path keeps working exactly
 * as before. */
static int
kvcachemirrorinit(GpuSession *gs)
{
	size_t bbytes = (size_t)gs->nfull * (size_t)KVCSLOTS * sizeof(int);
	size_t sbytes = (size_t)gs->nfull * (size_t)gs->kvcmaxblks * sizeof(int);
	size_t abytes = (size_t)gs->nfull * (size_t)KVCSLOTS * sizeof(unsigned int);
	unsigned char *hinit;
	cl_int err = CL_SUCCESS;

	hinit = malloc(bbytes + sbytes + abytes);
	if(hinit == NULL)
		return -1;
	/* 0xFF fills the cblk/cslot int regions with -1 (empty); the age region
	 * follows the two int blocks and is zeroed. */
	memset(hinit, 0xFF, bbytes + sbytes);
	memset(hinit + bbytes + sbytes, 0, abytes);
	gs->devcblk = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, bbytes, hinit, &err);
	gs->devcslot = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sbytes, hinit + bbytes, &err);
	gs->devcage = clCreateBuffer(gpuctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, abytes, hinit + bbytes + sbytes, &err);
	free(hinit);
	if(err != CL_SUCCESS || gs->devcblk == NULL || gs->devcage == NULL || gs->devcslot == NULL){
		if(gs->devcblk != NULL)
			clReleaseMemObject(gs->devcblk);
		if(gs->devcage != NULL)
			clReleaseMemObject(gs->devcage);
		if(gs->devcslot != NULL)
			clReleaseMemObject(gs->devcslot);
		gs->devcblk = NULL;
		gs->devcage = NULL;
		gs->devcslot = NULL;
		return -1;
	}
	gs->devcslotblks = gs->kvcmaxblks;
	gs->vrambytes += (long long)(bbytes + sbytes + abytes);
	gpuvrambytes += (long long)(bbytes + sbytes + abytes);
	return 0;
}

/* Reset the device mirror to the same empty state kvcacheclear just applied
 * to the host arrays. NULL-safe: the mirror only exists after kvcacheinit.
 * Sizes come from devcslotblks, not the live kvcmaxblks: kvcachegrow can
 * raise kvcmaxblks after the mirror was allocated, and a fill sized from the
 * grown value would exceed the cslot buffer and fail, leaving stale device
 * LRU state behind a reset. */
static void
kvcachemirrorreset(GpuSession *gs)
{
	cl_uint m1 = ~0U, z = 0;
	size_t bbytes = (size_t)gs->nfull * (size_t)KVCSLOTS * sizeof(int);
	size_t abytes = (size_t)gs->nfull * (size_t)KVCSLOTS * sizeof(unsigned int);
	size_t sbytes = (size_t)gs->nfull * (size_t)gs->devcslotblks * sizeof(int);
	cl_int err;

	if(gs->devcblk == NULL && gs->devcage == NULL && gs->devcslot == NULL)
		return;
	if(gs->devcblk != NULL){
		err = clEnqueueFillBuffer(gpuq, gs->devcblk, &m1, sizeof(m1), 0, bbytes, 0, NULL, NULL);
		if(err != CL_SUCCESS)
			gpuwarn("kvcachemirrorreset cblk", err);
	}
	if(gs->devcage != NULL){
		err = clEnqueueFillBuffer(gpuq, gs->devcage, &z, sizeof(z), 0, abytes, 0, NULL, NULL);
		if(err != CL_SUCCESS)
			gpuwarn("kvcachemirrorreset cage", err);
	}
	if(gs->devcslot != NULL){
		err = clEnqueueFillBuffer(gpuq, gs->devcslot, &m1, sizeof(m1), 0, sbytes, 0, NULL, NULL);
		if(err != CL_SUCCESS)
			gpuwarn("kvcachemirrorreset cslot", err);
	}
}

/* Fill an evicted mirror host copy: ones=1 writes the int -1 empty pattern,
 * 0 writes the zero age pattern. Sizes are multiples of sizeof(unsigned int). */
static void
kvcachemirrorfill(void *dst, size_t bytes, int ones)
{
	unsigned int *p = dst;
	unsigned int v = ones ? ~0U : 0U;
	size_t i, n = bytes / sizeof(unsigned int);

	for(i = 0; i < n; i++)
		p[i] = v;
}

static void
kvcacheclear(GpuSession *gs)
{
	int i, n;
	if(gs->kvcblk == NULL)
		return;
	n = gs->nfull * KVCSLOTS;
	for(i = 0; i < n; i++){
		gs->kvcblk[i] = -1;
		gs->kvcage[i] = 0;
	}
	if(gs->kvcslot != NULL){
		n = gs->nfull * gs->kvcmaxblks;
		for(i = 0; i < n; i++)
			gs->kvcslot[i] = -1;
	}
	gs->kvcstep = 0;
	kvcachemirrorreset(gs);
}

static int
kvcacheinit(GpuSession *gs, int maxblks)
{
	if(maxblks < KVCSLOTS)
		maxblks = KVCSLOTS;
	gs->kvcblk = malloc((size_t)gs->nfull * (size_t)KVCSLOTS * sizeof(int));
	gs->kvcage = calloc((size_t)gs->nfull * (size_t)KVCSLOTS, sizeof(unsigned int));
	gs->kvcslot = malloc((size_t)gs->nfull * (size_t)maxblks * sizeof(int));
	if(gs->kvcblk == NULL || gs->kvcage == NULL || gs->kvcslot == NULL){
		kvcachefree(gs);
		return -1;
	}
	gs->kvcmaxblks = maxblks;
	kvcacheclear(gs);
	if(kvcachemirrorinit(gs) != 0)
		fprintf(stderr, "gpu_ocl: kvcacheinit: LRU device mirror unavailable\n");
	return 0;
}

static int
kvcachegrow(GpuSession *gs, int needblks)
{
	int *nslot, l, i;
	if(gs->kvcslot == NULL || needblks <= gs->kvcmaxblks)
		return 0;
	nslot = malloc((size_t)gs->nfull * (size_t)needblks * sizeof(int));
	if(nslot == NULL)
		return -1;
	for(l = 0; l < gs->nfull; l++){
		int *dst = nslot + l * needblks;
		int *src = gs->kvcslot + l * gs->kvcmaxblks;
		memcpy(dst, src, (size_t)gs->kvcmaxblks * sizeof(int));
		for(i = gs->kvcmaxblks; i < needblks; i++)
			dst[i] = -1;
	}
	free(gs->kvcslot);
	gs->kvcslot = nslot;
	gs->kvcmaxblks = needblks;
	return 0;
}

static void
kvcacheinval(GpuSession *gs, int fidx, int sp, int ntok, int comp)
{
	int b0, b1, b;
	int *cblk, *cslot;
	unsigned int *cage;

	if(gs->kvcblk == NULL || gs->kvcslot == NULL || ntok <= 0 || comp <= 0)
		return;
	b0 = sp / comp;
	b1 = (sp + ntok - 1) / comp;
	if(b1 >= gs->kvcmaxblks)
		b1 = gs->kvcmaxblks - 1;
	cblk = gs->kvcblk + fidx * KVCSLOTS;
	cage = gs->kvcage + fidx * KVCSLOTS;
	cslot = gs->kvcslot + fidx * gs->kvcmaxblks;
	for(b = b0; b <= b1; b++){
		int s = cslot[b];
		if(s >= 0){
			cblk[s] = -1;
			cage[s] = 0;
			cslot[b] = -1;
		}
	}
}

static void
evict_lru_locked(long long need, int exclude_sid)
{
	/* Evict idle sessions first before shrinking MoE hot cache slabs. */
	evict_idle_sessions_locked(need, exclude_sid);
	moecacheshrink(need);
}

static int
sessrestorelocked(int sessid)
{
	GpuSession *gs = &gpusessions[sessid - 1];
	cl_mem *devp[SESSNBUFS];
	cl_mem tmpdev[SESSNBUFS];
	int i;

	if(!gs->used)
		return -1;
	if(!gs->evicted){
		gs->lastuse = ++gpuseq;
		gpuactivesid = sessid;
		return 0;
	}
	evict_lru_locked(gs->vrambytes, sessid);
	memset(tmpdev, 0, sizeof(tmpdev));
	sessbufs(gs, devp);
	/* Allocate all device buffers before freeing hostbuf so a partial OOM
	 * leaves the evicted session intact in host RAM with zero leaked VRAM. */
	for(i = 0; i < SESSNBUFS; i++){
		cl_int err;
		if(gs->hostbuf[i] == NULL || gs->bufsz[i] == 0)
			continue;
		tmpdev[i] = clbufalloc_retry(CL_MEM_READ_WRITE, gs->bufsz[i], NULL, sessid, &err);
		if(tmpdev[i] == NULL || clwrite(tmpdev[i], CL_TRUE, 0, gs->bufsz[i], gs->hostbuf[i], "gpusessionrestore write") < 0){
			if(tmpdev[i] == NULL)
				gpuwarn("gpusessionrestore clCreateBuffer", err);
			for(i = 0; i < SESSNBUFS; i++)
				if(tmpdev[i] != NULL)
					clReleaseMemObject(tmpdev[i]);
			return -1;
		}
	}
	for(i = 0; i < SESSNBUFS; i++){
		if(tmpdev[i] != NULL){
			*devp[i] = tmpdev[i];
			free(gs->hostbuf[i]);
			gs->hostbuf[i] = NULL;
		}
	}
	gs->evicted = 0;
	gpuvrambytes += gs->vrambytes;
	gs->lastuse = ++gpuseq;
	gpuactivesid = sessid;
	fprintf(stderr, "gpu_ocl: restored session %d (%.2f GiB) from host RAM\n",
		sessid, (double)gs->vrambytes / (1024.0 * 1024.0 * 1024.0));
	return 0;
}

int
gpusessionrestore(int sessid)
{
	int r;

	if(!gpuenabled || sessid <= 0)
		return 0;
	assert(sessid <= MAXGPUSESSIONS);
	pthread_mutex_lock(&gpulock);
	r = sessrestorelocked(sessid);
	pthread_mutex_unlock(&gpulock);
	return r;
}

void
gpusessionpin(int sessid, int pinned)
{
	if(!gpuenabled || sessid <= 0 || sessid > MAXGPUSESSIONS)
		return;
	pthread_mutex_lock(&gpulock);
	if(gpusessions[sessid - 1].used)
		gpusessions[sessid - 1].pinned = pinned ? 1 : 0;
	pthread_mutex_unlock(&gpulock);
}

void
gpusessionreset(int sessid)
{
	GpuSession *gs;

	if(!gpuenabled || sessid <= 0)
		return;
	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];
	kvcacheclear(gs);
	if(gs->evicted){
		/* Device pointers are NULL while evicted, so zero_dev_buf below
		 * would no-op and the next restore would resurrect the prior
		 * conversation's state from hostbuf. Zero the host copies.
		 * Indices match sessbufs: gdn_state, gdn_conv, pleconv,
		 * idxkraw, mtpidxkraw. */
		static const int zidx[5] = { 4, 5, 6, 8, 10 };
		int j;

		for(j = 0; j < 5; j++)
			if(gs->hostbuf[zidx[j]] != NULL)
				memset(gs->hostbuf[zidx[j]], 0, gs->bufsz[zidx[j]]);
		/* Mirror host copies of the LRU arrays (sessbufs indices 14-16:
		 * devcblk, devcage, devcslot) need the -1/0 empty pattern, not zero
		 * fill, so a later restore cannot resurrect the prior conversation's
		 * block cache. */
		if(gs->hostbuf[14] != NULL)
			kvcachemirrorfill(gs->hostbuf[14], gs->bufsz[14], 1);
		if(gs->hostbuf[15] != NULL)
			kvcachemirrorfill(gs->hostbuf[15], gs->bufsz[15], 0);
		if(gs->hostbuf[16] != NULL)
			kvcachemirrorfill(gs->hostbuf[16], gs->bufsz[16], 1);
		pthread_mutex_unlock(&gpulock);
		return;
	}
	zero_dev_buf(gs->gdn_state, gs->statesz);
	zero_dev_buf(gs->gdn_conv, gs->convsz);
	zero_dev_buf(gs->pleconv, gs->pleconvsz);
	zero_dev_buf(gs->idxkraw, gs->idxkrawsz);
	zero_dev_buf(gs->mtpidxkraw, gs->mtpidxkrawsz);
	gpuflush("gpusessionreset clFlush");
	pthread_mutex_unlock(&gpulock);
}

void
gpusessionfree(int sessid)
{
	GpuSession *gs;
	cl_mem *devp[SESSNBUFS];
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
	sessbufs(gs, devp);
	for(i = 0; i < SESSNBUFS; i++){
		if(*devp[i])
			clReleaseMemObject(*devp[i]);
		if(gs->hostbuf[i])
			free(gs->hostbuf[i]);
	}
	if(gs->kvchits + gs->kvcmisses > 0){
		unsigned long long tot = gs->kvchits + gs->kvcmisses;
		fprintf(stderr, "gpu_ocl: session %d KV block cache: %llu/%llu hits (%.1f%%)\n",
			sessid, gs->kvchits, tot, 100.0 * (double)gs->kvchits / (double)tot);
	}
	if(gs->hostkcache != NULL || gs->hostvcache != NULL)
		gpufinish("gpusessionfree dramkv");
	if(kvrdpin_gs == gs)
		kvrdpindrain();
	free(gs->hostkcache);
	free(gs->hostvcache);
	gs->hostkcache = NULL;
	gs->hostvcache = NULL;
	kvcachefree(gs);
	/* An evicted session already had its VRAM subtracted at eviction
	 * time; subtracting it again here would drive gpuvrambytes negative
	 * and make future allocations overcommit. */
	if(!gs->evicted){
		if(gs->vrambytes >= MOEREGROWTRIGGER)
			moeregrow = 1;
		gpuvrambytes -= gs->vrambytes;
	}
	if(gpuactivesid == sessid)
		gpuactivesid = 0;
	memset(gs, 0, sizeof(*gs));
	pthread_mutex_unlock(&gpulock);
}

static int
gpusnapxfer(int sessid, float *gdnstate, long long statesz, float *gdnconv, long long convsz,
	float *pleconv, long long pleconvsz, float *idxkraw, long long idxkrawsz,
	float *mtpidxkraw, long long mtpidxkrawsz, int tohost)
{
	GpuSession *gs;
	int err = 0;

	if(!gpuenabled || sessid <= 0)
		return 0;
	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];
	if(!gs->used){
		pthread_mutex_unlock(&gpulock);
		return -1;
	}
	/* Evicted snapshot reads come straight from hostbuf[] without restoring
	 * VRAM, avoiding evict/restore cascades and large transfers during .aisnap drains. */
	if(tohost && gs->evicted){
		if(gdnstate != NULL && statesz > 0 && gs->hostbuf[4] != NULL && gs->bufsz[4] >= (size_t)statesz)
			memcpy(gdnstate, gs->hostbuf[4], (size_t)statesz);
		if(gdnconv != NULL && convsz > 0 && gs->hostbuf[5] != NULL && gs->bufsz[5] >= (size_t)convsz)
			memcpy(gdnconv, gs->hostbuf[5], (size_t)convsz);
		if(pleconv != NULL && pleconvsz > 0 && gs->hostbuf[6] != NULL && gs->bufsz[6] >= (size_t)pleconvsz)
			memcpy(pleconv, gs->hostbuf[6], (size_t)pleconvsz);
		if(idxkraw != NULL && idxkrawsz > 0 && gs->hostbuf[8] != NULL && gs->bufsz[8] >= (size_t)idxkrawsz)
			memcpy(idxkraw, gs->hostbuf[8], (size_t)idxkrawsz);
		if(mtpidxkraw != NULL && mtpidxkrawsz > 0 && gs->hostbuf[10] != NULL && gs->bufsz[10] >= (size_t)mtpidxkrawsz)
			memcpy(mtpidxkraw, gs->hostbuf[10], (size_t)mtpidxkrawsz);
		pthread_mutex_unlock(&gpulock);
		return 0;
	}
	if(sessrestorelocked(sessid) < 0){
		pthread_mutex_unlock(&gpulock);
		return -1;
	}
	if(gdnstate != NULL && gs->gdn_state != NULL && statesz > 0){
		err |= tohost ? clread(gs->gdn_state, CL_TRUE, 0, (size_t)statesz, gdnstate, "gpusnapsave gdn_state")
			: clwrite(gs->gdn_state, CL_TRUE, 0, (size_t)statesz, gdnstate, "gpusnaprestore gdn_state");
	}
	if(gdnconv != NULL && gs->gdn_conv != NULL && convsz > 0){
		err |= tohost ? clread(gs->gdn_conv, CL_TRUE, 0, (size_t)convsz, gdnconv, "gpusnapsave gdn_conv")
			: clwrite(gs->gdn_conv, CL_TRUE, 0, (size_t)convsz, gdnconv, "gpusnaprestore gdn_conv");
	}
	if(pleconv != NULL && gs->pleconv != NULL && pleconvsz > 0){
		err |= tohost ? clread(gs->pleconv, CL_TRUE, 0, (size_t)pleconvsz, pleconv, "gpusnapsave pleconv")
			: clwrite(gs->pleconv, CL_TRUE, 0, (size_t)pleconvsz, pleconv, "gpusnaprestore pleconv");
	}
	if(idxkraw != NULL && gs->idxkraw != NULL && idxkrawsz > 0){
		err |= tohost ? clread(gs->idxkraw, CL_TRUE, 0, (size_t)idxkrawsz, idxkraw, "gpusnapsave idxkraw")
			: clwrite(gs->idxkraw, CL_TRUE, 0, (size_t)idxkrawsz, idxkraw, "gpusnaprestore idxkraw");
	}
	if(mtpidxkraw != NULL && gs->mtpidxkraw != NULL && mtpidxkrawsz > 0){
		err |= tohost ? clread(gs->mtpidxkraw, CL_TRUE, 0, (size_t)mtpidxkrawsz, mtpidxkraw, "gpusnapsave mtpidxkraw")
			: clwrite(gs->mtpidxkraw, CL_TRUE, 0, (size_t)mtpidxkrawsz, mtpidxkraw, "gpusnaprestore mtpidxkraw");
	}
	pthread_mutex_unlock(&gpulock);
	return err ? -1 : 0;
}

int
gpusnapsave(int sessid, float *gdnstate, long long statesz, float *gdnconv, long long convsz,
	float *pleconv, long long pleconvsz, float *idxkraw, long long idxkrawsz,
	float *mtpidxkraw, long long mtpidxkrawsz)
{
	return gpusnapxfer(sessid, gdnstate, statesz, gdnconv, convsz, pleconv, pleconvsz, idxkraw, idxkrawsz, mtpidxkraw, mtpidxkrawsz, 1);
}

int
gpusnaprestore(int sessid, float *gdnstate, long long statesz, float *gdnconv, long long convsz,
	float *pleconv, long long pleconvsz, float *idxkraw, long long idxkrawsz,
	float *mtpidxkraw, long long mtpidxkrawsz)
{
	return gpusnapxfer(sessid, gdnstate, statesz, gdnconv, convsz, pleconv, pleconvsz, idxkraw, idxkrawsz, mtpidxkraw, mtpidxkrawsz, 0);
}

static void
ensurebakslot(GpuSession *gs, int bslot)
{
	GpuModelCfg *m = &gpumodel;

	assert(bslot >= 0 && bslot < MAXSPECBATCH);
	if(!gs->has_bak)
		return;
	if(gs->statesz > 0 && gdnkbak[bslot].mem == NULL){
		size_t nlh = (size_t)gs->nlinear * (size_t)m->nvheads;
		size_t nslots = (size_t)(MTP_MAX_DRAFT_GPU + 1);
		devbufensure(&gdnkbak[bslot], nslots * nlh * (size_t)m->dk * sizeof(float), CL_MEM_READ_WRITE);
		devbufensure(&gdndeltabak[bslot], nslots * nlh * (size_t)m->dv * sizeof(float), CL_MEM_READ_WRITE);
		devbufensure(&gdndecaybak[bslot], nslots * nlh * sizeof(float), CL_MEM_READ_WRITE);
	}
	if(gs->convsz > 0 && gdnconvbak[bslot].mem == NULL){
		size_t nslots = (size_t)(MTP_MAX_DRAFT_GPU + 1);
		devbufensure(&gdnconvbak[bslot], nslots * (size_t)gs->nlinear * (size_t)m->convdim * sizeof(float), CL_MEM_READ_WRITE);
	}
	if(gs->pleconvsz > 0 && pleconvbak[bslot].mem == NULL)
		devbufensure(&pleconvbak[bslot], (size_t)MTP_MAX_DRAFT_GPU * gs->pleconvsz, CL_MEM_READ_WRITE);
	if(gs->idxkrawsz > 0 && idxkrawbak[bslot].mem == NULL)
		devbufensure(&idxkrawbak[bslot], (size_t)MTP_MAX_DRAFT_GPU * gs->idxkrawsz, CL_MEM_READ_WRITE);
}

void
gpugdncommitslot(int sessid, int bslot, int slot, int rollbackaux)
{
	GpuSession *gs;
	GpuModelCfg *m = &gpumodel;
	cl_int err;

	if(!gpuenabled || sessid <= 0)
		return;
	assert(sessid <= MAXGPUSESSIONS);
	assert(bslot >= 0 && bslot < MAXSPECBATCH);
	assert(slot >= 0 && slot <= MTP_MAX_DRAFT_GPU);
	assert(!rollbackaux || slot < MTP_MAX_DRAFT_GPU);
	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];
	if(gs->has_bak && gdnkbak[bslot].mem != NULL && gs->statesz > 0){
		size_t gsz[2] = { (size_t)((m->dv + 15) >> 4) * 16, (size_t)gs->nlinear * (size_t)m->nvheads * 8 };
		size_t lsz[2] = { 16, 8 };
		ClArg a[] = {
			AMEM(gs->gdn_state),
			AMEM(gdnkbak[bslot].mem), AMEM(gdndeltabak[bslot].mem), AMEM(gdndecaybak[bslot].mem),
			AINT(gs->nlinear), AINT(m->nvheads), AINT(m->dk), AINT(m->dv), AINT(slot),
		};
		gpuprof.bucket = GPROFGDNREC;
		cllaunch(k_gdn_commit, "gdn_commit", 2, gsz, lsz, a, 9, NULL);
	}
	if(gs->has_bak && gdnconvbak[bslot].mem != NULL && gs->convsz > 0){
		size_t gsz[2] = { ((size_t)m->convdim + 255) & ~255UL, (size_t)gs->nlinear };
		size_t lsz[2] = { 256, 1 };
		ClArg a[] = {
			AMEM(gs->gdn_conv), AMEM(gdnconvbak[bslot].mem),
			AINT(gs->nlinear), AINT(m->convdim), AINT(m->K), AINT(slot),
		};
		gpuprof.bucket = GPROFGDNCONV;
		cllaunch(k_gdn_conv_commit, "gdn_conv_commit", 2, gsz, lsz, a, 6, NULL);
	}
	if(rollbackaux){
		if(gs->has_bak && pleconvbak[bslot].mem != NULL && gs->pleconv != NULL && gs->pleconvsz > 0){
			err = clEnqueueCopyBuffer(gpuq, pleconvbak[bslot].mem, gs->pleconv, (size_t)slot * gs->pleconvsz, 0, gs->pleconvsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) gpuwarn("gpugdncommit pleconv", err);
		}
		if(gs->has_bak && idxkrawbak[bslot].mem != NULL && gs->idxkraw != NULL && gs->idxkrawsz > 0){
			err = clEnqueueCopyBuffer(gpuq, idxkrawbak[bslot].mem, gs->idxkraw, (size_t)slot * gs->idxkrawsz, 0, gs->idxkrawsz, 0, NULL, NULL);
			if(err != CL_SUCCESS) gpuwarn("gpugdncommit idxkraw", err);
		}
	}
	pthread_mutex_unlock(&gpulock);
}

void
gpugdncommit(int sessid, int slot, int rollbackaux)
{
	gpugdncommitslot(sessid, 0, slot, rollbackaux);
}

void
gpumtpidxsync(int sessid, int restore)
{
	GpuSession *gs;
	cl_int err;

	if(!gpuenabled || sessid <= 0)
		return;
	assert(sessid <= MAXGPUSESSIONS);
	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];
	if(gs->mtpidxkraw != NULL && gs->mtpidxkrawbak != NULL && gs->mtpidxkrawsz > 0){
		cl_mem src = restore ? gs->mtpidxkrawbak : gs->mtpidxkraw;
		cl_mem dst = restore ? gs->mtpidxkraw : gs->mtpidxkrawbak;
		err = clEnqueueCopyBuffer(gpuq, src, dst, 0, 0, gs->mtpidxkrawsz, 0, NULL, NULL);
		if(err != CL_SUCCESS) gpuwarn("gpumtpidxsync", err);
	}
	pthread_mutex_unlock(&gpulock);
}

static int
kvslicecopy(cl_mem kbuf, cl_mem vbuf, unsigned char *kvpacked, int nlayers, int nkvheads, int maxseq, size_t krowb, size_t vrowb, int npos, int tohost)
{
	size_t kstride, vstride, kspan, vspan, pstride, koff, voff, poff;
	int i, n, err = 0;

	if(kbuf == NULL || vbuf == NULL || kvpacked == NULL || nlayers <= 0 || npos <= 0)
		return 0;
	assert(npos <= maxseq);
	kstride = (size_t)maxseq * krowb;
	vstride = (size_t)maxseq * vrowb;
	kspan = (size_t)npos * krowb;
	vspan = (size_t)npos * vrowb;
	pstride = kspan + vspan;
	n = nlayers * nkvheads;
	for(i = 0; i < n; i++){
		koff = (size_t)i * kstride;
		voff = (size_t)i * vstride;
		poff = (size_t)i * pstride;
		/* Blocking per head keeps NEO's pageable staging pool bounded to one
		 * slice instead of queuing 1+ GiB of CL_FALSE transfers (CL_OUT_OF_RESOURCES). */
		if(tohost){
			err |= clread(kbuf, CL_TRUE, koff, kspan, kvpacked + poff, "kvslicecopy k read");
			err |= clread(vbuf, CL_TRUE, voff, vspan, kvpacked + poff + kspan, "kvslicecopy v read");
		} else {
			err |= clwrite(kbuf, CL_TRUE, koff, kspan, kvpacked + poff, "kvslicecopy k write");
			err |= clwrite(vbuf, CL_TRUE, voff, vspan, kvpacked + poff + kspan, "kvslicecopy v write");
		}
		if(err)
			break;
	}
	return err ? -1 : 0;
}

static int
idxslicecopy(cl_mem blkbuf, unsigned char *dst, int nlayers, int maxseq, int comp, int hd, int npos, int tohost)
{
	size_t nblk, maxblks, stride, span;
	int l, err = 0;

	if(blkbuf == NULL || dst == NULL || nlayers <= 0 || comp <= 0 || hd <= 0)
		return 0;
	nblk = (size_t)(npos / comp);
	if(nblk == 0)
		return 0;
	maxblks = (size_t)(maxseq / comp);
	stride = maxblks * (size_t)hd * sizeof(unsigned short);
	span = nblk * (size_t)hd * sizeof(unsigned short);
	for(l = 0; l < nlayers; l++){
		if(tohost)
			err |= clread(blkbuf, CL_TRUE, (size_t)l * stride, span, dst + (size_t)l * span, "idxslicecopy read");
		else
			err |= clwrite(blkbuf, CL_TRUE, (size_t)l * stride, span, dst + (size_t)l * span, "idxslicecopy write");
		if(err)
			break;
	}
	return err ? -1 : 0;
}

static int
gpusessionensurecap(int sessid, GpuSession *gs, int needpos)
{
	GpuModelCfg *m = &gpumodel;
	int oldcap = gs->capseq, newcap;
	size_t krowb = gs->krowb, vrowb = gs->vrowb;
	struct {
		cl_mem *slot;
		size_t nslice;
		size_t oldstride;
		size_t newstride;
	} items[6];
	cl_mem nb[6];
	int nitems, i;
	long long delta, peakneed;

	if(needpos <= oldcap)
		return 0;
	if(needpos > gs->maxseq){
		gpuwarn("gpusessionensurecap exceeds maxseq", -1);
		return -1;
	}
	newcap = oldcap > 0 ? oldcap : 16384;
	while(newcap < needpos && newcap < gs->maxseq){
		if(newcap > gs->maxseq / 2)
			newcap = gs->maxseq;
		else
			newcap *= 2;
	}
	if(m->idxcompress > 0 && newcap < gs->maxseq){
		int rem = newcap % m->idxcompress;
		if(rem != 0){
			newcap += m->idxcompress - rem;
			if(newcap > gs->maxseq)
				newcap = gs->maxseq;
		}
	}

	nitems = 0;
	delta = 0;
	peakneed = 0;
	if(gs->kvresident && gs->kcache != NULL && gs->nfull > 0){
		items[nitems++] = (typeof(items[0])){ &gs->kcache, (size_t)gs->nfull * (size_t)m->nkvheads, (size_t)oldcap * krowb, (size_t)newcap * krowb };
		items[nitems++] = (typeof(items[0])){ &gs->vcache, (size_t)gs->nfull * (size_t)m->nkvheads, (size_t)oldcap * vrowb, (size_t)newcap * vrowb };
	}
	if(gs->mtp_kcache != NULL && m->mtpnlayers > 0){
		items[nitems++] = (typeof(items[0])){ &gs->mtp_kcache, (size_t)m->mtpnlayers * (size_t)m->nkvheads, (size_t)oldcap * krowb, (size_t)newcap * krowb };
		items[nitems++] = (typeof(items[0])){ &gs->mtp_vcache, (size_t)m->mtpnlayers * (size_t)m->nkvheads, (size_t)oldcap * vrowb, (size_t)newcap * vrowb };
	}
	if(m->idxnheads > 0 && m->idxcompress > 0 && m->idxheaddim > 0){
		size_t oldblks = (size_t)(oldcap / m->idxcompress);
		size_t newblks = (size_t)(newcap / m->idxcompress);
		size_t blkrow = (size_t)m->idxheaddim * sizeof(unsigned short);
		if(newblks > oldblks){
			if(gs->idxkblk != NULL && gs->nfull > 0)
				items[nitems++] = (typeof(items[0])){ &gs->idxkblk, (size_t)gs->nfull, oldblks * blkrow, newblks * blkrow };
			if(gs->mtpidxkblk != NULL && m->mtpnlayers > 0)
				items[nitems++] = (typeof(items[0])){ &gs->mtpidxkblk, (size_t)m->mtpnlayers, oldblks * blkrow, newblks * blkrow };
		}
	}
	for(i = 0; i < nitems; i++){
		delta += (long long)(items[i].nslice * (items[i].newstride - items[i].oldstride));
		peakneed += (long long)(items[i].nslice * items[i].newstride);
	}
	/* All new buffers are allocated before any old buffer is released so the
	 * swap stays atomic; evict for peakneed (full new size), not delta. */
	if(peakneed > 0)
		evict_lru_locked(peakneed, sessid);

	memset(nb, 0, sizeof(nb));
	for(i = 0; i < nitems; i++){
		cl_int err;
		size_t org[3] = { 0, 0, 0 };
		size_t reg[3] = { items[i].oldstride, items[i].nslice, 1 };
		size_t newsz = items[i].nslice * items[i].newstride;
		nb[i] = clbufalloc_retry(CL_MEM_READ_WRITE, newsz, NULL, sessid, &err);
		if(nb[i] == NULL){
			gpuwarn("gpusessionensurecap clCreateBuffer", err);
			goto fail;
		}
		if(items[i].oldstride > 0){
			err = clEnqueueCopyBufferRect(gpuq, *items[i].slot, nb[i], org, org, reg,
				items[i].oldstride, 0, items[i].newstride, 0, 0, NULL, NULL);
			if(err != CL_SUCCESS){
				gpuwarn("gpusessionensurecap clEnqueueCopyBufferRect", err);
				goto fail;
			}
		}
	}
	if(!gs->kvresident && gs->nfull > 0){
		int comp = (m->idxcompress > 0) ? m->idxcompress : 4;
		size_t nsl = (size_t)gs->nfull * (size_t)m->nkvheads;
		size_t oldks = (size_t)oldcap * krowb, newks = (size_t)newcap * krowb;
		size_t oldvs = (size_t)oldcap * vrowb, newvs = (size_t)newcap * vrowb;
		unsigned char *nhk = calloc(1, nsl * newks);
		unsigned char *nhv = calloc(1, nsl * newvs);
		size_t si;
		if(nhk == NULL || nhv == NULL || kvcachegrow(gs, (newcap + comp - 1) / comp) < 0){
			free(nhk);
			free(nhv);
			goto fail;
		}
		gpufinish("gpusessionensurecap dramkv");
		for(si = 0; si < nsl; si++){
			if(gs->hostkcache != NULL)
				memcpy(nhk + si * newks, gs->hostkcache + si * oldks, oldks);
			if(gs->hostvcache != NULL)
				memcpy(nhv + si * newvs, gs->hostvcache + si * oldvs, oldvs);
		}
		if(kvrdpin_gs == gs)
		kvrdpindrain();
	free(gs->hostkcache);
		free(gs->hostvcache);
		gs->hostkcache = nhk;
		gs->hostvcache = nhv;
	}
	for(i = 0; i < nitems; i++){
		clReleaseMemObject(*items[i].slot);
		*items[i].slot = nb[i];
	}
	gs->vrambytes += delta;
	gpuvrambytes += delta;
	gs->capseq = newcap;
	return 0;

fail:
	for(i = 0; i < nitems; i++)
		if(nb[i] != NULL)
			clReleaseMemObject(nb[i]);
	return -1;
}

void
gpusessionensure(int sessid, int needpos)
{
	GpuSession *gs;

	if(sessid <= 0 || sessid > (int)(sizeof(gpusessions) / sizeof(gpusessions[0])))
		return;
	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];
	if(gs->used)
		gpusessionensurecap(sessid, gs, needpos);
	pthread_mutex_unlock(&gpulock);
}

static int
gpusnapkvxfer(int sessid, unsigned char *kvpacked, unsigned char *mtpkvpacked, int npos, int mtp_npos, int tohost)
{
	GpuModelCfg *m = &gpumodel;
	GpuSession *gs;
	size_t pairrow;
	int err = 0;
	cl_int ferr;

	if(!gpuenabled || sessid <= 0 || npos <= 0)
		return 0;
	assert(sessid <= MAXGPUSESSIONS);
	pthread_mutex_lock(&gpulock);
	gs = &gpusessions[sessid - 1];
	if(!gs->used){
		pthread_mutex_unlock(&gpulock);
		return -1;
	}
	pairrow = gs->krowb + gs->vrowb;
	if(tohost && gs->evicted){
		int l, h;
		size_t klen = (size_t)npos * gs->krowb, vlen = (size_t)npos * gs->vrowb;
		size_t kstr = (size_t)gs->capseq * gs->krowb, vstr = (size_t)gs->capseq * gs->vrowb;
		unsigned char *ksrc = gs->kvresident ? (unsigned char *)gs->hostbuf[0] : gs->hostkcache;
		unsigned char *vsrc = gs->kvresident ? (unsigned char *)gs->hostbuf[1] : gs->hostvcache;
		unsigned char *p = kvpacked;
		if(ksrc != NULL && vsrc != NULL){
			for(l = 0; l < gs->nfull; l++){
				for(h = 0; h < m->nkvheads; h++){
					size_t sl = (size_t)l * (size_t)m->nkvheads + (size_t)h;
					memcpy(p, ksrc + sl * kstr, klen);
					memcpy(p + klen, vsrc + sl * vstr, vlen);
					p += klen + vlen;
				}
			}
		}
		if(m->idxnheads > 0 && gs->hostbuf[7] != NULL){
			int nblks = npos / m->idxcompress;
			int maxblks = gs->capseq / m->idxcompress;
			size_t bbytes = (size_t)nblks * (size_t)m->idxheaddim * sizeof(unsigned short);
			size_t bstr = (size_t)maxblks * (size_t)m->idxheaddim * sizeof(unsigned short);
			unsigned char *ip = kvpacked + (size_t)gs->nfull * (size_t)m->nkvheads * (size_t)npos * pairrow;
			unsigned char *isrc = (unsigned char *)gs->hostbuf[7];
			if(nblks > 0){
				for(l = 0; l < gs->nfull; l++){
					memcpy(ip, isrc + (size_t)l * bstr, bbytes);
					ip += bbytes;
				}
			}
		}
		if(mtp_npos > 0 && mtpkvpacked != NULL){
			size_t mklen = (size_t)mtp_npos * gs->krowb, mvlen = (size_t)mtp_npos * gs->vrowb;
			unsigned char *mp = mtpkvpacked;
			unsigned char *mksrc = (unsigned char *)gs->hostbuf[2];
			unsigned char *mvsrc = (unsigned char *)gs->hostbuf[3];
			if(mksrc != NULL && mvsrc != NULL){
				for(l = 0; l < m->mtpnlayers; l++){
					for(h = 0; h < m->nkvheads; h++){
						size_t sl = (size_t)l * (size_t)m->nkvheads + (size_t)h;
						memcpy(mp, mksrc + sl * kstr, mklen);
						memcpy(mp + mklen, mvsrc + sl * vstr, mvlen);
						mp += mklen + mvlen;
					}
				}
			}
			if(m->idxnheads > 0 && gs->hostbuf[9] != NULL){
				int nblks = mtp_npos / m->idxcompress;
				int maxblks = gs->capseq / m->idxcompress;
				size_t bbytes = (size_t)nblks * (size_t)m->idxheaddim * sizeof(unsigned short);
				size_t bstr = (size_t)maxblks * (size_t)m->idxheaddim * sizeof(unsigned short);
				unsigned char *ip = mtpkvpacked + (size_t)m->mtpnlayers * (size_t)m->nkvheads * (size_t)mtp_npos * pairrow;
				unsigned char *isrc = (unsigned char *)gs->hostbuf[9];
				if(nblks > 0){
					for(l = 0; l < m->mtpnlayers; l++){
						memcpy(ip, isrc + (size_t)l * bstr, bbytes);
						ip += bbytes;
					}
				}
			}
		}
		pthread_mutex_unlock(&gpulock);
		return 0;
	}
	if(sessrestorelocked(sessid) < 0){
		pthread_mutex_unlock(&gpulock);
		return -1;
	}
	if(!tohost){
		int need = npos > mtp_npos ? npos : mtp_npos;
		if(gpusessionensurecap(sessid, gs, need) < 0){
			pthread_mutex_unlock(&gpulock);
			return -1;
		}
	}
	if(gs->kvresident){
		err |= kvslicecopy(gs->kcache, gs->vcache, kvpacked, gs->nfull, m->nkvheads, gs->capseq, gs->krowb, gs->vrowb, npos, tohost);
	} else if(gs->hostkcache != NULL && gs->hostvcache != NULL){
		int l, h;
		size_t klen = (size_t)npos * gs->krowb, vlen = (size_t)npos * gs->vrowb;
		size_t kstr = (size_t)gs->capseq * gs->krowb, vstr = (size_t)gs->capseq * gs->vrowb;
		unsigned char *p = kvpacked;
		if(tohost){
			gpuwdarm("gpusnapkvxfer dramkv", -1);
			ferr = clFinish(gpuq);
			gpuwddisarm();
			if(ferr != CL_SUCCESS){
				gpuwarn("gpusnapkvxfer dramkv", ferr);
				err = -1;
			}
		}
		for(l = 0; l < gs->nfull; l++){
			for(h = 0; h < m->nkvheads; h++){
				size_t sl = (size_t)l * (size_t)m->nkvheads + (size_t)h;
				if(tohost){
					memcpy(p, gs->hostkcache + sl * kstr, klen);
					memcpy(p + klen, gs->hostvcache + sl * vstr, vlen);
				} else {
					memcpy(gs->hostkcache + sl * kstr, p, klen);
					memcpy(gs->hostvcache + sl * vstr, p + klen, vlen);
				}
				p += klen + vlen;
			}
		}
		if(!tohost){
			int densecap = (m->idxbudget > 0 && m->idxcompress > 0) ? (m->idxbudget + m->idxcompress) : (KVCSLOTS * 4);
			if(densecap > KVCSLOTS * 4)
				densecap = KVCSLOTS * 4;
			kvcacheclear(gs);
			/* Mirror short prefixes into VRAM so usedirect stays valid below the QSA threshold. */
			if(npos <= densecap && gs->kcache != NULL && gs->vcache != NULL){
				size_t ckstr = (size_t)KVCCAP * gs->krowb, cvstr = (size_t)KVCCAP * gs->vrowb;
				for(l = 0; l < gs->nfull; l++){
					for(h = 0; h < m->nkvheads; h++){
						size_t sl = (size_t)l * (size_t)m->nkvheads + (size_t)h;
						err |= clwrite(gs->kcache, CL_FALSE, sl * ckstr, klen, gs->hostkcache + sl * kstr, "gpusnapkvxfer kcache");
						err |= clwrite(gs->vcache, CL_FALSE, sl * cvstr, vlen, gs->hostvcache + sl * vstr, "gpusnapkvxfer vcache");
					}
				}
			}
		}
	}
	if(m->idxnheads > 0 && gs->idxkblk != NULL)
		err |= idxslicecopy(gs->idxkblk, kvpacked + (size_t)gs->nfull * (size_t)m->nkvheads * (size_t)npos * pairrow,
			gs->nfull, gs->capseq, m->idxcompress, m->idxheaddim, npos, tohost);
	if(mtp_npos > 0){
		err |= kvslicecopy(gs->mtp_kcache, gs->mtp_vcache, mtpkvpacked, m->mtpnlayers, m->nkvheads, gs->capseq, gs->krowb, gs->vrowb, mtp_npos, tohost);
		if(m->idxnheads > 0 && gs->mtpidxkblk != NULL)
			err |= idxslicecopy(gs->mtpidxkblk, mtpkvpacked + (size_t)m->mtpnlayers * (size_t)m->nkvheads * (size_t)mtp_npos * pairrow,
				m->mtpnlayers, gs->capseq, m->idxcompress, m->idxheaddim, mtp_npos, tohost);
	}
	gpuwdarm("gpusnapkvxfer clFinish", -1);
	ferr = clFinish(gpuq);
	gpuwddisarm();
	if(ferr != CL_SUCCESS){
		gpuwarn("gpusnapkvxfer clFinish", ferr);
		err = -1;
	}
	pthread_mutex_unlock(&gpulock);
	return err ? -1 : 0;
}

int
gpusnapkvsave(int sessid, unsigned char *kvpacked, unsigned char *mtpkvpacked, int npos, int mtp_npos)
{
	return gpusnapkvxfer(sessid, kvpacked, mtpkvpacked, npos, mtp_npos, 1);
}

int
gpusnapkvrestore(int sessid, unsigned char *kvpacked, unsigned char *mtpkvpacked, int npos, int mtp_npos)
{
	return gpusnapkvxfer(sessid, kvpacked, mtpkvpacked, npos, mtp_npos, 0);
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
enqhcreadone(cl_mem outf32, cl_mem outq8, cl_mem inbuf, cl_mem injout, cl_mem injpart, int idnorm, int iddown, int idup, int idinj, int ntok, int writef32, int writeq8)
{
	GpuModelCfg *m = &gpumodel;
	int hcc = m->hccount;
	int hcdim = hcc * m->dmodel;
	float invhc = 1.0f / (float)hcc;
	int nsbhc = (hcdim + 127) >> 7;
	int nsbmid = (m->hclowrank + 127) >> 7;
	int nsbd = (m->dmodel + 127) >> 7;
	cl_mem wnorm = gpubuf(idnorm);

	GpuTensor *gdn = &gputensors[iddown - 1];
	GpuTensor *gup = &gputensors[idup - 1];
	int ksplit = 1;
	if(gdn->kind == GPU_Q8_K64 && ntok <= 8 && (gdn->rows >> 4) <= 32 && (gdn->cols >> 6) >= 32)
		ksplit = 8;

	assert(hcc > 0 && m->hclowrank > 0 && (m->dmodel & 127) == 0);
	{
		size_t sn = (size_t)ntok * (size_t)hcdim * sizeof(cl_half);
		size_t sq = (size_t)ntok * (size_t)nsbhc * V3XACTSZ;
		size_t sm = (size_t)ksplit * (size_t)ntok * (size_t)m->hclowrank * sizeof(float);
		int usefused16 = (gup->kind == GPU_Q8_K64 && (m->hclowrank & 63) == 0 && ntok >= 32);
		int usefused8 = (!usefused16 && gup->kind == GPU_Q8_K64 && (m->hclowrank & 63) == 0 && (m->hclowrank >> 6) <= 4 && ntok >= 1 && ntok <= 8);
		int usefused = usefused16 || usefused8;
		size_t sg = usefused ? 0 : (size_t)ntok * (size_t)hcdim * sizeof(float);
		size_t o1 = arenaalignup(sn), o2 = o1 + arenaalignup(sq), o3 = o2 + arenaalignup(sm);
		arenaensure(o3 + (sg > 0 ? arenaalignup(sg) : 0));
		arenasub(&devhcnorm, 0, sn);
		arenasub(&devhcq8, o1, sq);
		arenasub(&devhcmid, o2, sm);
		if(sg > 0)
			arenasub(&devhcgate, o3, sg);
	}

	{
		int prevb = gpuprof.bucket;
		int fuseinj = (idinj > 0 && hcc <= 4) ? 1 : 0;
		cl_mem winj = (idinj > 0) ? gpubuf(idinj) : buf_dummy;
		cl_mem ipart = fuseinj ? injpart : buf_dummy;
		cl_mem iout = fuseinj ? injout : buf_dummy;
		gpuprof.bucket = GPROFHCAUX;
		{
			size_t gsz[2] = { 256, (size_t)ntok * (size_t)hcc };
			size_t lsz[2] = { 256, 1 };
			ClArg a[] = { AMEM(devhcnorm.mem), AMEM(devhcq8.mem), AMEM(inbuf), AMEM(wnorm), AMEM(ipart), AMEM(winj), AINT(m->dmodel), AINT(hcc), AFLT(m->eps), AINT(fuseinj) };
			gpuprof.nextbytes = (unsigned long long)ntok * (unsigned long long)hcc * ((unsigned long long)m->dmodel * 4ULL + (unsigned long long)(m->dmodel >> 6) * V3XACTSZ)
				+ (unsigned long long)hcc * (unsigned long long)m->dmodel * 4ULL;
			cllaunch(k_hc_group_rmsnorm_quant, "hc_group_rmsnorm_quant", 2, gsz, lsz, a, 10, NULL);
		}
		gpuprof.bucket = GPROFHCGEMM;
		if(ksplit > 1){
			int nrg = gdn->rows >> 4;
			int nblk = gdn->cols >> 6;
			size_t lsz[3] = { 16, 4, 1 };
			if(ntok == 1){
				size_t gsz[3] = { (size_t)nrg * 16UL, 4UL, (size_t)ksplit };
				ClArg a[] = { AMEM(devhcmid.mem), AMEM(gdn->buf), AMEM(devhcq8.mem), AINT(nblk), AINT(ksplit), AINT(m->hclowrank) };
				cllaunch(khcdownq8ksplit1, "hcdownq8ksplit1", 3, gsz, lsz, a, 6, NULL);
			} else {
				size_t ntg = (size_t)((ntok + 7) >> 3);
				size_t gsz[3] = { (size_t)nrg * 16UL, 4UL, (size_t)ksplit * ntg };
				ClArg a[] = { AMEM(devhcmid.mem), AMEM(gdn->buf), AMEM(devhcq8.mem), AINT(nblk), AINT(nsbhc), AINT(ksplit), AINT(m->hclowrank), AINT(ntok) };
				cllaunch(khcdownq8ksplit4, "hcdownq8ksplit4", 3, gsz, lsz, a, 8, NULL);
			}
		} else {
			enqueuegemm(devhcmid.mem, m->hclowrank, gdn, devhcq8.mem, ntok, 0, m->hclowrank);
		}
		gpuprof.bucket = GPROFHCAUX;
		if(idinj > 0 && !fuseinj){
			size_t gsz[2] = { (size_t)hcc * 256, (size_t)ntok };
			size_t lsz[2] = { 256, 1 };
			ClArg a[] = { AMEM(devhcinj.mem), AMEM(devhcnorm.mem), AMEM(winj), AINT(hcdim), AINT(hcc), AFLT(invhc) };
			cllaunch(k_hc_inject_weights, "hc_inject_weights", 2, gsz, lsz, a, 6, NULL);
		}
		{
			size_t gsz[2] = { (size_t)nsbmid * 32, (size_t)ntok };
			size_t lsz[2] = { 32, 1 };
			ClArg a[] = { AMEM(devhcq8.mem), AMEM(devhcmid.mem), AMEM(iout), AMEM(ipart), AINT(m->hclowrank), AFLT(invhc), AINT(ksplit), AINT(ntok), AINT(hcc), AINT(fuseinj) };
			cllaunch(k_hc_silu_scale_quant, "hc_silu_scale_quant", 2, gsz, lsz, a, 10, NULL);
		}
		/* Only fuse W_up + hc_mix_reduce_quant for ntok >= 32 where nsbd * ceil(ntok/16) >= 32 WGs saturate all 20 Xe-cores. */
		if(gup->kind == GPU_Q8_K64 && (m->hclowrank & 63) == 0 && ntok >= 32){
			int nblkup = m->hclowrank >> 6;
			size_t lsz[3] = { 16, 8, 1 };
			size_t gsz[3] = { (size_t)nsbd * 16UL, 8UL, (size_t)((ntok + 15) >> 4) };
			ClArg a[] = {
				AMEM(outf32), AMEM(outq8), AMEM(gup->buf), AMEM(devhcq8.mem), AMEM(devhcnorm.mem),
				AINT(m->dmodel), AINT(nblkup), AINT(nsbmid), AINT(hcc), AFLT(invhc), AINT(ntok), AINT(writef32), AINT(writeq8)
			};
			gpuprof.bucket = GPROFHCGEMM;
			gpuprof.nextbytes = (unsigned long long)hcc * (unsigned long long)(m->dmodel >> 4) * (unsigned long long)nblkup * 1056ULL
				+ (unsigned long long)ntok * (unsigned long long)hcc * (unsigned long long)m->dmodel * 2ULL
				+ (unsigned long long)ntok * (unsigned long long)nsbmid * V3XACTSZ
				+ (unsigned long long)ntok * ((unsigned long long)writef32 * (unsigned long long)m->dmodel * 4ULL + (unsigned long long)writeq8 * (unsigned long long)nsbd * V3XACTSZ);
			gpuprof.nextops = 2ULL * (unsigned long long)ntok * (unsigned long long)hcc * (unsigned long long)m->dmodel * (unsigned long long)nblkup * 64ULL;
			gpuprof.nextopsf16 = 0;
			cllaunch(khcupmixq8xmx16, "hcupmixq8xmx16", 3, gsz, lsz, a, 13, NULL);
		/* ntok=1 is valid: the kernel zero-fills the 7 inactive token slots
	 * (lx/ld/lxsum) and every write guards on nt, so m=1 contributes nothing
	 * to the DPAS beyond slot 0. ntok 9-31 would need z=(ntok+7)>>3 groups;
	 * left unfused per the xmx16 occupancy rationale above. */
		} else if(gup->kind == GPU_Q8_K64 && (m->hclowrank & 63) == 0 && (m->hclowrank >> 6) <= 4 && ntok >= 1 && ntok <= 8){
			int nblkup = m->hclowrank >> 6;
			size_t lsz[3] = { 16, 8, 1 };
			size_t gsz[3] = { (size_t)nsbd * 16UL, 8UL, 1UL };
			ClArg a[] = {
				AMEM(outf32), AMEM(outq8), AMEM(gup->buf), AMEM(devhcq8.mem), AMEM(devhcnorm.mem),
				AINT(m->dmodel), AINT(nblkup), AINT(nsbmid), AINT(hcc), AFLT(invhc), AINT(ntok), AINT(writef32), AINT(writeq8)
			};
			gpuprof.bucket = GPROFHCGEMM;
			cllaunch(khcupmixq8xmx8, "hcupmixq8xmx8", 3, gsz, lsz, a, 13, NULL);
		} else {
			gpuprof.bucket = GPROFHCGEMM;
			enqueuegemm(devhcgate.mem, hcdim, gup, devhcq8.mem, ntok, 0, hcdim);
			gpuprof.bucket = GPROFHCAUX;
			{
				size_t gsz[2] = { (size_t)nsbd * 32, (size_t)ntok };
				size_t lsz[2] = { 32, 1 };
				ClArg a[] = { AMEM(outf32), AMEM(outq8), AMEM(devhcgate.mem), AMEM(devhcnorm.mem), AINT(m->dmodel), AINT(hcc), AFLT(invhc), AINT(writef32), AINT(writeq8) };
				cllaunch(k_hc_mix_reduce_quant, "hc_mix_reduce_quant", 2, gsz, lsz, a, 9, NULL);
			}
		}
		gpuprof.bucket = prevb;
	}
}

static void
enqhcread(cl_mem outf32, cl_mem outq8, cl_mem inbuf, int idnorm, int iddown, int idup, int idinj, int ntok, int writef32, int writeq8)
{
	enum { HCSUB = 8192 };
	GpuModelCfg *m = &gpumodel;
	int hcc = m->hccount;
	int nsbd = (m->dmodel + 127) >> 7;
	int off;

	if(idinj > 0){
		devbufensure(&devhcinj, (size_t)ntok * (size_t)hcc * sizeof(float), CL_MEM_READ_WRITE);
		if(hcc <= 4)
			devbufensure(&devhcinjpart, (size_t)ntok * (size_t)hcc * (size_t)hcc * sizeof(float), CL_MEM_READ_WRITE);
	}
	if(ntok <= HCSUB){
		enqhcreadone(outf32, outq8, inbuf,
			idinj > 0 ? devhcinj.mem : buf_dummy,
			(idinj > 0 && hcc <= 4) ? devhcinjpart.mem : buf_dummy,
			idnorm, iddown, idup, idinj, ntok, writef32, writeq8);
		return;
	}
	for(off = 0; off < ntok; off += HCSUB){
		int sub = (ntok - off < HCSUB) ? (ntok - off) : HCSUB;
		cl_int serr = CL_SUCCESS;
		size_t f32row = (size_t)m->dmodel * sizeof(float);
		size_t q8row = (size_t)nsbd * V3XACTSZ;
		size_t inrow = (size_t)hcc * (size_t)m->dmodel * sizeof(cl_ushort);
		cl_buffer_region rf = { (size_t)off * f32row, (size_t)sub * f32row };
		cl_buffer_region rq = { (size_t)off * q8row, (size_t)sub * q8row };
		cl_buffer_region ri = { (size_t)off * inrow, (size_t)sub * inrow };
		cl_mem sf = clCreateSubBuffer(outf32, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rf, &serr);
		cl_mem sq = clCreateSubBuffer(outq8, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rq, &serr);
		cl_mem sin = clCreateSubBuffer(inbuf, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &ri, &serr);
		cl_mem sio = buf_dummy, sip = buf_dummy;
		if(serr != CL_SUCCESS) cldie("clCreateSubBuffer enqhcread", serr);
		if(idinj > 0){
			size_t iorow = (size_t)hcc * sizeof(float);
			cl_buffer_region rio = { (size_t)off * iorow, (size_t)sub * iorow };
			sio = clCreateSubBuffer(devhcinj.mem, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rio, &serr);
			if(serr != CL_SUCCESS) cldie("clCreateSubBuffer enqhcread inj", serr);
			if(hcc <= 4){
				size_t iprow = (size_t)hcc * (size_t)hcc * sizeof(float);
				cl_buffer_region rip = { (size_t)off * iprow, (size_t)sub * iprow };
				sip = clCreateSubBuffer(devhcinjpart.mem, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rip, &serr);
				if(serr != CL_SUCCESS) cldie("clCreateSubBuffer enqhcread ipart", serr);
			}
		}
		enqhcreadone(sf, sq, sin, sio, sip, idnorm, iddown, idup, idinj, sub, writef32, writeq8);
		clReleaseMemObject(sf);
		clReleaseMemObject(sq);
		clReleaseMemObject(sin);
		if(idinj > 0){
			clReleaseMemObject(sio);
			if(hcc <= 4)
				clReleaseMemObject(sip);
		}
	}
}

static void
enqhcadd(cl_mem xbuf, cl_mem ybuf, cl_mem injbuf, int dim, int hccount, int ntok)
{
	size_t gsz[2] = { ((size_t)dim + 255) & ~255UL, (size_t)ntok };
	size_t lsz[2] = { 256, 1 };
	ClArg a[] = { AMEM(xbuf), AMEM(ybuf), AMEM(injbuf), AINT(dim), AINT(hccount), AINT(ntok) };

	gpuprof.nextbytes = (unsigned long long)ntok * (2ULL * (unsigned long long)hccount * (unsigned long long)dim * 2ULL + (unsigned long long)dim * 4ULL + (unsigned long long)hccount * 4ULL);
	cllaunch(k_hc_inject_add, "hc_inject_add", 2, gsz, lsz, a, 6, NULL);
}

static void
enqgemmhcinj(cl_mem xbuf, cl_mem tmpbuf, GpuTensor *gt, cl_mem xq8buf, cl_mem injbuf, int dim, int hccount, int ntok)
{
	int nrg = dim >> 4;
	if(gt->kind == GPU_Q8_K64 && ntok <= 31 && nrg < 256){
		int nblk = gt->cols >> 6;
		int nsb = (gt->cols + 127) >> 7;
		size_t lsz[3] = { 16, 4, 1 };
		if(ntok == 1){
			size_t gsz[2] = { (size_t)nrg * 16UL, 4UL };
			ClArg a[] = { AMEM(xbuf), AMEM(gt->buf), AMEM(xq8buf), AMEM(injbuf), AINT(nblk), AINT(dim), AINT(hccount) };
			cllaunch(kq8hcinjt1, "q8hcinjt1", 2, gsz, lsz, a, 7, NULL);
		} else {
			size_t gsz[3] = { (size_t)nrg * 16UL, 4UL, (size_t)((ntok + 7) >> 3) };
			ClArg a[] = { AMEM(xbuf), AMEM(gt->buf), AMEM(xq8buf), AMEM(injbuf), AINT(nblk), AINT(nsb), AINT(dim), AINT(hccount), AINT(ntok) };
			cllaunch(kq8hcinjt8xmx, "q8hcinjt8xmx", 3, gsz, lsz, a, 9, NULL);
		}
		return;
	}
	if(gt->kind == GPU_Q8_K64 && ntok >= 32){
		int nblk = gt->cols >> 6;
		int nsb = (gt->cols + 127) >> 7;
		size_t gsz[3] = { (size_t)((ntok + 63) / 64) * 16, 16, (size_t)((nrg + 15) / 16) };
		size_t l32[3] = { 16, 16, 1 };
		ClArg a[] = { AMEM(xbuf), AMEM(gt->buf), AMEM(xq8buf), AMEM(injbuf), AINT(nblk), AINT(nsb), AINT(dim), AINT(hccount), AINT(nrg), AINT(ntok) };
		gpuprof.nextbytes = (unsigned long long)nrg * (unsigned long long)nblk * 1056ULL
			+ (unsigned long long)ntok * ((unsigned long long)nsb * V3XACTSZ + 2ULL * (unsigned long long)hccount * (unsigned long long)dim * 2ULL + (unsigned long long)hccount * 4ULL);
		gpuprof.nextops = 2ULL * (unsigned long long)ntok * (unsigned long long)nrg * 16ULL * (unsigned long long)nblk * 64ULL;
		gpuprof.nextopsf16 = 0;
		cllaunch(kq8hcinjt32xmx, "q8hcinjt32xmx", 3, gsz, l32, a, 10, NULL);
		return;
	}
	enqueuegemm_ex(tmpbuf, dim, gt, xq8buf, ntok, 0, dim, 0);
	enqhcadd(xbuf, tmpbuf, injbuf, dim, hccount, ntok);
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
	if(ntok >= 8 && (cols & 63) == 0){
		int nrg = (rows * 2 + 15) >> 4;
		size_t tgsz[2] = { (size_t)((nrg + 15) >> 4) * 16UL, 16UL * (size_t)((ntok + 31) >> 5) };
		size_t tlsz[2] = { 16UL, 16UL };
		ClArg ta[] = { AMEM(outa), AMEM(outb), AMEM(wabuf), AMEM(wbbuf), AMEM(xbuf), AINT(rows), AINT(cols), AINT(ntok) };
		gpuprof.nextbytes = (unsigned long long)(2 * rows) * (unsigned long long)cols * 4ULL
			+ (unsigned long long)ntok * (unsigned long long)(cols + 2 * rows) * 4ULL;
		gpuprof.nextops = 2ULL * (unsigned long long)ntok * (unsigned long long)(2 * rows) * (unsigned long long)cols;
		gpuprof.nextopsf16 = 1;
		cllaunch(kgemvf32abt16, "gemvf32abt16", 2, tgsz, tlsz, ta, 8, NULL);
		return;
	}
	cllaunch(k_gemv_f32_ab, "gemvf32ab", 2, gsz, lsz, a, 7, NULL);
}

static int
attnspcount(int nseq, int nkvgroups, int ntok)
{
	int nsplits, want;

	nsplits = (nseq + 63) / 64;
	if(nsplits < 1)
		nsplits = 1;
	want = 160 / (nkvgroups * ntok);
	if(want < 1)
		want = 1;
	if(nsplits > want)
		nsplits = want;
	if(nsplits > MAXATTNSPLITS)
		nsplits = MAXATTNSPLITS;
	return nsplits;
}

static int
attnnwgq(int gqa)
{
	int d;

	for(d = (gqa < 8 ? gqa : 8); d > 1; d--)
		if((gqa % d) == 0)
			return d;
	return (gqa <= 8) ? gqa : 8;
}

static void
attncorerun(cl_mem kc, cl_mem vc, int fidx, int maxseq, int startpos, int ntok, int basetok, int kvprec, cl_event *evout)
{
	GpuModelCfg *m = &gpumodel;
	int gqa, nwgq, qperkv, nkvgroups, useflash, slice, off;
	int kvbf16 = (kvprec == KVBF16);

	assert(m->dhead == 64 || m->dhead == 128 || m->dhead == 256);
	assert(m->nkvheads > 0 && (m->nheads % m->nkvheads) == 0);
	gqa = m->nheads / m->nkvheads;
	nwgq = attnnwgq(gqa);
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

	for(off = 0; off < ntok; off += slice){
		int cur = (off + slice <= ntok) ? slice : (ntok - off);
		int cursp = startpos + off;
		int tokoff = basetok + off;
		int nsplits, ntsg, btok, ntoktiles;
		cl_event *curev = (off + cur == ntok) ? evout : NULL;
		size_t nparts;
		cl_mem pml, pacc;

		if(useflash && gqa == 8 && m->dhead == 256 && kvprec != KVBF16){
			ntoktiles = (cur + 3) >> 2;
			nsplits = attnspcount(cursp + cur, m->nkvheads, ntoktiles);
			if(nsplits > 1){
				nparts = (size_t)cur * (size_t)m->nheads * (size_t)nsplits;
				pml = devbufensure(&devattnml, nparts * 2 * sizeof(float), CL_MEM_READ_WRITE);
				pacc = devbufensure(&devattnacc, nparts * (size_t)m->dhead * sizeof(float), CL_MEM_READ_WRITE);
			} else {
				pml = buf_dummy;
				pacc = buf_dummy;
			}
			{
				size_t gsz[3] = { (size_t)nsplits * 16UL, (size_t)ntoktiles * 4UL, (size_t)m->nkvheads * 4UL };
				size_t lsz[3] = { 16UL, 4UL, 4UL };
				ClArg a[] = {
					AMEM(devgy.mem), AMEM(pml), AMEM(pacc), AMEM(devq.mem), AMEM(scratcho1.mem),
					AMEM(kc), AMEM(vc),
					AINT(fidx), AINT(m->nheads), AINT(m->nkvheads),
					AINT(maxseq), AINT(m->attngate), AINT(cursp), AINT(nsplits), AINT(cur), AINT(tokoff),
				};
				cllaunch(kattnflashxmx, "attnflashxmx", 3, gsz, lsz, a, 16, (nsplits == 1) ? curev : NULL);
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
			continue;
		}
		if(useflash){
			int maxtsg = (int)(attnflashmaxwg / (size_t)(32 * nwgq));
			int ntpairs = (cur + 1) >> 1;
			if(maxtsg > 2)
				maxtsg = 2;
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
                                AINT(kvbf16),
			};
			cllaunch(kattnflash, "attnflash", 3, gsz, lsz, a, 19, (nsplits == 1) ? curev : NULL);
		} else {
			size_t gsz[3] = { (size_t)nsplits * 32, (size_t)nkvgroups * (size_t)nwgq, (size_t)cur };
			size_t lsz[3] = { 32, (size_t)nwgq, 1 };
			ClArg a[] = {
				AMEM(devgy.mem), AMEM(pml), AMEM(pacc), AMEM(devq.mem), AMEM(scratcho1.mem),
				AMEM(kc), AMEM(vc), AINT(fidx), AINT(m->nheads), AINT(m->nkvheads), AINT(m->dhead),
				AINT(maxseq), AINT(m->attngate), AINT(cursp), AINT(nsplits), AINT(qperkv),
				AINT(kvbf16), AINT(tokoff),
			};
			cllaunch(kattncoresplit, "attncoresplit", 3, gsz, lsz, a, 18, (nsplits == 1) ? curev : NULL);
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

static unsigned char*
kvpinensure(size_t need)
{
	cl_int err;

	if(need <= kvpincap && kvpinptr != NULL)
		return kvpinptr;
	if(kvpinptr != NULL){
		clEnqueueUnmapMemObject(gpuq, kvpinbuf, kvpinptr, 0, NULL, NULL);
		gpufinish("kvpinensure unmap");
		kvpinptr = NULL;
	}
	if(kvpinbuf != NULL){
		clReleaseMemObject(kvpinbuf);
		kvpinbuf = NULL;
	}
	kvpincap = 0;
	if(need < 4UL * 1024UL * 1024UL)
		need = 4UL * 1024UL * 1024UL;
	kvpinptr = (unsigned char *)gpupinalloc(CL_MEM_READ_WRITE, need, gpuq, CL_MAP_READ | CL_MAP_WRITE, &kvpinbuf, &err);
	if(kvpinptr == NULL)
		return NULL;
	kvpincap = need;
	return kvpinptr;
}

static unsigned char*
kvstageensure(size_t need)
{
	static unsigned char *host;
	static size_t cap;
	unsigned char *p = kvpinensure(need);

	if(p != NULL)
		return p;
	if(need <= cap && host != NULL)
		return host;
	if(host != NULL)
		gpufinish("kvstageensure");
	p = realloc(host, need);
	if(p == NULL)
		return NULL;
	host = p;
	cap = need;
	return host;
}

static void
kvmapensure(int nblks)
{
	if(nblks <= kvmapcap)
		return;
	free(kvmap);
	free(kvmapgen);
	kvmapcap = nblks + 1024;
	kvmap = calloc((size_t)kvmapcap, sizeof(int));
	kvmapgen = calloc((size_t)kvmapcap, sizeof(int));
	assert(kvmap != NULL && kvmapgen != NULL);
}

static void
kvublkensure(int n)
{
	if(n <= kvublkcap)
		return;
	if(kvublkbuf != NULL)
		gpufinish("kvublkensure");
	free(kvublkbuf);
	free(kvuniqbuf);
	kvublkcap = n + 1024;
	kvublkbuf = malloc((size_t)kvublkcap * sizeof(int));
	kvuniqbuf = malloc((size_t)kvublkcap * sizeof(int));
	assert(kvublkbuf != NULL && kvuniqbuf != NULL);
}

static void
kvcachefill_sparse(GpuSession *gs, int fidx, int comp, int maxnblk, int cursp, int cur,
	int ngrps, int stride, int *cnts, cl_mem devidxbuf,
	cl_mem *outkc, cl_mem *outvc, int *outfidx, int *outmaxseq, int *outtaildelta)
{
	GpuModelCfg *m = &gpumodel;
	int g, i, nuniq = 0, tail0, tailend, ntail, h;
	size_t idxbytes = (size_t)ngrps * (size_t)stride * sizeof(int);
	size_t kblkbytes = (size_t)comp * gs->krowb;
	size_t vblkbytes = (size_t)comp * gs->vrowb;
	size_t kstr = (size_t)gs->capseq * gs->krowb;
	size_t vstr = (size_t)gs->capseq * gs->vrowb;
	cl_int err = CL_SUCCESS;

	kvmapensure(maxnblk + 1);
	if(++kvgen == 0){
		memset(kvmapgen, 0, (size_t)kvmapcap * sizeof(int));
		kvgen = 1;
	}
	for(g = 0; g < ngrps; g++){
		int nu = (cnts != NULL) ? cnts[g] : ((cursp + g + 1) / comp);
		int *ub = kvublkbuf + g * stride;
		if(nu > stride)
			nu = stride;
		for(i = 0; i < nu; i++){
			int blk = ub[i];
			if(blk < 0 || blk >= maxnblk)
				continue;
			if(kvmapgen[blk] != kvgen){
				kvmapgen[blk] = kvgen;
				kvmap[blk] = nuniq;
				kvuniqbuf[nuniq++] = blk;
			}
		}
	}
	tail0 = ((cursp + 1) / comp) * comp;
	tailend = cursp + cur;
	ntail = (tailend > tail0) ? (tailend - tail0) : 0;

	if(nuniq <= KVCSLOTS && ntail <= KVCTAIL && gs->kcache != NULL && gs->kvcblk != NULL && kvcachegrow(gs, maxnblk + 1) == 0){
		int *cblk = gs->kvcblk + fidx * KVCSLOTS;
		unsigned int *cage = gs->kvcage + fidx * KVCSLOTS;
		int *cslot = gs->kvcslot + fidx * gs->kvcmaxblks;
		int missblk[KVCSLOTS], missdst[KVCSLOTS];
		int nmiss = 0, s;
		unsigned int step = ++gs->kvcstep;

		if(step == 0){
			memset(gs->kvcage, 0, (size_t)gs->nfull * (size_t)KVCSLOTS * sizeof(unsigned int));
			step = gs->kvcstep = 1;
		}
		for(i = 0; i < nuniq; i++){
			int blk = kvuniqbuf[i];
			s = cslot[blk];
			if(s >= 0){
				cage[s] = step;
				kvmap[blk] = s;
				gs->kvchits++;
			} else {
				kvmap[blk] = -1;
			}
		}
		for(i = 0; i < nuniq; i++){
			int blk = kvuniqbuf[i], bests = -1;
			unsigned int bestage = ~0U;
			if(kvmap[blk] >= 0)
				continue;
			gs->kvcmisses++;
			for(s = 0; s < KVCSLOTS; s++){
				if(cage[s] == step)
					continue;
				if(cblk[s] < 0){
					bests = s;
					break;
				}
				if(cage[s] < bestage){
					bestage = cage[s];
					bests = s;
				}
			}
			assert(bests >= 0);
			if(cblk[bests] >= 0)
				cslot[cblk[bests]] = -1;
			cblk[bests] = blk;
			cslot[blk] = bests;
			cage[bests] = step;
			kvmap[blk] = bests;
			missblk[nmiss] = blk;
			missdst[nmiss] = bests;
			nmiss++;
		}
		for(g = 0; g < ngrps; g++){
			int nu = (cnts != NULL) ? cnts[g] : ((cursp + g + 1) / comp);
			int *ub = kvublkbuf + g * stride;
			if(nu > stride)
				nu = stride;
			for(i = 0; i < nu; i++)
				if(ub[i] >= 0 && ub[i] < maxnblk)
					ub[i] = kvmap[ub[i]];
				else
					ub[i] = 0;
		}
		gpuprof.bucket = GPROFXFER;
		err |= clEnqueueWriteBuffer(gpuq, devidxbuf, CL_FALSE, 0, idxbytes, kvublkbuf, 0, NULL, NULL);
		if(nmiss > 0 || ntail > 0){
			int sstride = nmiss * comp + ntail;
			size_t ktot = (size_t)m->nkvheads * (size_t)sstride * gs->krowb;
			size_t vtot = (size_t)m->nkvheads * (size_t)sstride * gs->vrowb;
			size_t dstoff = (ktot + vtot + 63UL) & ~63UL;
			size_t dstbytes = (size_t)nmiss * sizeof(int);
			unsigned char *pin = kvstageensure(dstoff + dstbytes);
			unsigned char *kp, *vp;
			int *dp;
			int krowu = (int)(gs->krowb >> 2), vrowu = (int)(gs->vrowb >> 2), ccap = KVCCAP;
			int tailbase = KVCSLOTS * comp;
			int nwg = nmiss + (ntail > 0 ? 1 : 0);
			size_t sgsz[2] = { (size_t)nwg * 64UL, (size_t)m->nkvheads };
			size_t slsz[2] = { 64UL, 1UL };
			cl_mem dstbuf = buf_dummy;

			if(pin == NULL){
				gpuwarn("kvcachefill_sparse oom", CL_OUT_OF_HOST_MEMORY);
				*outkc = gs->kcache;
				*outvc = gs->vcache;
				*outfidx = fidx;
				*outmaxseq = KVCCAP;
				*outtaildelta = KVCSLOTS * comp - tail0;
				return;
			}
			kp = pin;
			vp = pin + ktot;
			dp = (int *)(pin + dstoff);
			devbufensure(&devkstage, ktot, CL_MEM_READ_ONLY);
			devbufensure(&devvstage, vtot, CL_MEM_READ_ONLY);
			if(nmiss > 0){
				/* Stage missdst in pinned memory: CL_FALSE write outlives stack missdst[]. */
				memcpy(dp, missdst, dstbytes);
				dstbuf = devbufensure(&devkvmissdst, dstbytes, CL_MEM_READ_ONLY);
				err |= clEnqueueWriteBuffer(gpuq, dstbuf, CL_FALSE, 0, dstbytes, dp, 0, NULL, NULL);
			}
			for(h = 0; h < m->nkvheads; h++){
				size_t sl = (size_t)fidx * (size_t)m->nkvheads + (size_t)h;
				unsigned char *sk = gs->hostkcache + sl * kstr;
				unsigned char *sv = gs->hostvcache + sl * vstr;
				unsigned char *dk = kp + (size_t)h * (size_t)sstride * gs->krowb;
				unsigned char *dv = vp + (size_t)h * (size_t)sstride * gs->vrowb;
				for(i = 0; i < nmiss; i++){
					size_t boff = (size_t)missblk[i] * (size_t)comp;
					memcpy(dk + (size_t)i * kblkbytes, sk + boff * gs->krowb, kblkbytes);
					memcpy(dv + (size_t)i * vblkbytes, sv + boff * gs->vrowb, vblkbytes);
				}
				if(ntail > 0){
					memcpy(dk + (size_t)(nmiss * comp) * gs->krowb, sk + (size_t)tail0 * gs->krowb, (size_t)ntail * gs->krowb);
					memcpy(dv + (size_t)(nmiss * comp) * gs->vrowb, sv + (size_t)tail0 * gs->vrowb, (size_t)ntail * gs->vrowb);
				}
			}
			err |= clEnqueueWriteBuffer(gpuq, devkstage.mem, CL_FALSE, 0, ktot, kp, 0, NULL, NULL);
			err |= clEnqueueWriteBuffer(gpuq, devvstage.mem, CL_FALSE, 0, vtot, vp, 0, NULL, NULL);
			{
				ClArg sa[] = {
					AMEM(gs->kcache), AMEM(gs->vcache), AMEM(devkstage.mem), AMEM(devvstage.mem),
					AMEM(dstbuf), AINT(fidx), AINT(m->nkvheads), AINT(ccap),
					AINT(krowu), AINT(vrowu), AINT(comp), AINT(nmiss), AINT(ntail), AINT(tailbase),
				};
				cllaunch(kkvcachescatter, "kvcachescatter", 2, sgsz, slsz, sa, 14, NULL);
			}
		}
		if(err != CL_SUCCESS)
			gpuwarn("kvcachefill_sparse cached", err);
		*outkc = gs->kcache;
		*outvc = gs->vcache;
		*outfidx = fidx;
		*outmaxseq = KVCCAP;
		*outtaildelta = KVCSLOTS * comp - tail0;
		return;
	}

	/* Fallback when slice unique blocks exceed KVCSLOTS (e.g. large prefill chunk):
	 * pack all unique blocks + tail contiguously into devkstage/devvstage. */
	{
		int tailbase = nuniq * comp;
		int stagecap = (tailbase + ntail > 0) ? (tailbase + ntail) : 1;
		size_t ktot = (size_t)m->nkvheads * (size_t)stagecap * gs->krowb;
		size_t vtot = (size_t)m->nkvheads * (size_t)stagecap * gs->vrowb;
		unsigned char *pin, *kp, *vp;

		for(g = 0; g < ngrps; g++){
			int nu = (cnts != NULL) ? cnts[g] : ((cursp + g + 1) / comp);
			int *ub = kvublkbuf + g * stride;
			if(nu > stride)
				nu = stride;
			for(i = 0; i < nu; i++)
				if(ub[i] >= 0 && ub[i] < maxnblk)
					ub[i] = kvmap[ub[i]];
				else
					ub[i] = 0;
		}
		devbufensure(&devkstage, ktot, CL_MEM_READ_ONLY);
		devbufensure(&devvstage, vtot, CL_MEM_READ_ONLY);
		pin = kvstageensure(ktot + vtot);
		if(pin == NULL){
			gpuwarn("kvcachefill_sparse packed oom", CL_OUT_OF_HOST_MEMORY);
			*outkc = devkstage.mem;
			*outvc = devvstage.mem;
			*outfidx = 0;
			*outmaxseq = stagecap;
			*outtaildelta = tailbase - tail0;
			return;
		}
		kp = pin;
		vp = pin + ktot;
		for(h = 0; h < m->nkvheads; h++){
			size_t sl = (size_t)fidx * (size_t)m->nkvheads + (size_t)h;
			unsigned char *sk = gs->hostkcache + sl * kstr;
			unsigned char *sv = gs->hostvcache + sl * vstr;
			unsigned char *dk = kp + (size_t)h * (size_t)stagecap * gs->krowb;
			unsigned char *dv = vp + (size_t)h * (size_t)stagecap * gs->vrowb;
			for(i = 0; i < nuniq; i++){
				size_t boff = (size_t)kvuniqbuf[i] * (size_t)comp;
				memcpy(dk + (size_t)i * kblkbytes, sk + boff * gs->krowb, kblkbytes);
				memcpy(dv + (size_t)i * vblkbytes, sv + boff * gs->vrowb, vblkbytes);
			}
			if(ntail > 0){
				memcpy(dk + (size_t)tailbase * gs->krowb, sk + (size_t)tail0 * gs->krowb, (size_t)ntail * gs->krowb);
				memcpy(dv + (size_t)tailbase * gs->vrowb, sv + (size_t)tail0 * gs->vrowb, (size_t)ntail * gs->vrowb);
			}
		}
		gpuprof.bucket = GPROFXFER;
		err |= clEnqueueWriteBuffer(gpuq, devkstage.mem, CL_FALSE, 0, ktot, kp, 0, NULL, NULL);
		err |= clEnqueueWriteBuffer(gpuq, devvstage.mem, CL_FALSE, 0, vtot, vp, 0, NULL, NULL);
		err |= clEnqueueWriteBuffer(gpuq, devidxbuf, CL_FALSE, 0, idxbytes, kvublkbuf, 0, NULL, NULL);
		if(err != CL_SUCCESS)
			gpuwarn("kvcachefill_sparse packed", err);
		*outkc = devkstage.mem;
		*outvc = devvstage.mem;
		*outfidx = 0;
		*outmaxseq = stagecap;
		*outtaildelta = tailbase - tail0;
	}
}

/* Release the device LRU mirror and its VRAM accounting. Safe to call
 * with any subset of the three buffers NULL. */
static void
kvcachemirrordrop(GpuSession *gs)
{
	size_t bbytes = (size_t)gs->nfull * (size_t)KVCSLOTS * sizeof(int);
	size_t abytes = (size_t)gs->nfull * (size_t)KVCSLOTS * sizeof(unsigned int);
	size_t sbytes = (size_t)gs->nfull * (size_t)gs->devcslotblks * sizeof(int);

	/* Subtract each buffer only when it is actually released, so the accounting
	 * honors the any-subset-NULL contract above and a partial-NULL or repeated
	 * call cannot subtract VRAM that was never added (or twice). */
	if(gs->devcblk != NULL){
		clReleaseMemObject(gs->devcblk);
		gpuvrambytes -= (long long)bbytes;
		gs->vrambytes -= (long long)bbytes;
	}
	if(gs->devcage != NULL){
		clReleaseMemObject(gs->devcage);
		gpuvrambytes -= (long long)abytes;
		gs->vrambytes -= (long long)abytes;
	}
	if(gs->devcslot != NULL){
		clReleaseMemObject(gs->devcslot);
		gpuvrambytes -= (long long)sbytes;
		gs->vrambytes -= (long long)sbytes;
	}
	gs->devcblk = NULL;
	gs->devcage = NULL;
	gs->devcslot = NULL;
}

/* Pull the authoritative device mirror back into the host LRU arrays so the
 * host path can take over consistently, then drop the mirror. Only sound
 * when the device path has been running (kvcdevactive): the host arrays have
 * been stale since then, and an empty mirror would clobber live host state. */
static void
kvcachedevresync(GpuSession *gs)
{
	size_t bbytes = (size_t)gs->nfull * (size_t)KVCSLOTS * sizeof(int);
	size_t abytes = (size_t)gs->nfull * (size_t)KVCSLOTS * sizeof(unsigned int);
	cl_int err;
	int l, i, *dst;

	if(gs->kvcblk != NULL && gs->kvcage != NULL && gs->kvcslot != NULL){
		err  = clEnqueueReadBuffer(gpuq, gs->devcblk, CL_TRUE, 0, bbytes, gs->kvcblk, 0, NULL, NULL);
		err |= clEnqueueReadBuffer(gpuq, gs->devcage, CL_TRUE, 0, abytes, gs->kvcage, 0, NULL, NULL);
		/* devcslot rows are devcslotblks wide, but kvcslot rows are kvcmaxblks
		 * wide: kvcachegrow widens the host cslot (gpusessionensurecap calls it)
		 * without touching the mirror, so the strides diverge once capseq
		 * outgrows the init-time mirror. A single flat read packs the narrower
		 * device rows into the front of the host buffer, misaligning every
		 * layer >= 1 and overwriting layer 0's tail. Read each device row into
		 * its own host row and mark the host-only tail free (-1), the fill
		 * kvcachegrow uses for the slots it adds. */
		for(l = 0; l < gs->nfull; l++){
			dst = gs->kvcslot + (size_t)l * (size_t)gs->kvcmaxblks;
			err |= clEnqueueReadBuffer(gpuq, gs->devcslot, CL_TRUE,
				(size_t)l * (size_t)gs->devcslotblks * sizeof(int),
				(size_t)gs->devcslotblks * sizeof(int), dst, 0, NULL, NULL);
			for(i = gs->devcslotblks; i < gs->kvcmaxblks; i++)
				dst[i] = -1;
		}
		if(err != CL_SUCCESS)
			gpuwarn("kvcachedevresync", err);
	}
	kvcachemirrordrop(gs);
}

/* Device-resolved KV block-cache fill. One qsalruresolve launch
 * replaces the blocking ublk/topblk readback + host LRU fast path of
 * kvcachefill_sparse: the kernel dedups, runs the LRU, and remaps the block indices
 * in place on the device. The host synchronizes once on three pipelined small
 * readbacks (counters + miss lists), gathers only genuinely-missed blocks from
 * DRAM into the pinned ring, and uploads them asynchronously; cache hits never
 * cross PCIe.
 *
 * Returns 1 when the device path completed (outputs set); 0 for a clean
 * fallback to the host path (gate or kernel overflow - mirror state untouched
 * or resynced); <0 is a hard error, already latched - the mirror may have been
 * mutated, so the caller must abort the slice instead of running the host path
 * against inconsistent state.
 *
 * ucnt is the device-side per-group count buffer. hostcnts == NULL means ucnt
 * is already correct (flash path: qsaunion wrote devqsaucnt); otherwise the
 * counts are uploaded from hostcnts first (decode path: nu = (cursp+g+1)/comp,
 * the same formula the host path derives). fidx selects this layer's mirror
 * slice; the kernel derives the per-layer bases internally (fidx, cslotcap). */
static int
kvcachedevfill(GpuSession *gs, int fidx, int comp, int maxnblk, int cursp, int cur,
	int ngrp, int stride, cl_mem ublk, cl_mem ucnt, const int *hostcnts,
	cl_mem *outkc, cl_mem *outvc, int *outfidx, int *outmaxseq, int *outtaildelta)
{
	GpuModelCfg *m = &gpumodel;
	int tail0, tailend, ntail, nmiss, nuniq, i, h;
	int ctrs[3];
	int missblk[KVCSLOTS], missdst[KVCSLOTS];
	size_t cagebytes, kstr, vstr, kblkbytes, vblkbytes;
	size_t sstride, ktot, vtot, dstoff, dstbytes;
	unsigned char *pin, *kp, *vp;
	int *dp;
	cl_mem dstbuf = buf_dummy;
	int krowu, vrowu, ccap = KVCCAP;
	int tailbase = KVCSLOTS * comp;
	cl_uint zero = 0;
	unsigned int step;
	cl_int err;

	tail0 = ((cursp + 1) / comp) * comp;
	tailend = cursp + cur;
	ntail = (tailend > tail0) ? (tailend - tail0) : 0;
	if(gs->devcblk == NULL || gs->devcage == NULL || gs->devcslot == NULL)
		return 0;
	if(maxnblk > gs->devcslotblks || maxnblk > 131072 || ntail > KVCTAIL){
		/* capseq can only outgrow the init-time mirror via gpusessionensurecap.
		 * Resync the (stale) host arrays from the authoritative mirror when the
		 * device path has been running, otherwise just drop the empty mirror;
		 * either way the session stays on the host LRU from here on. */
		if(gs->kvcdevactive)
			kvcachedevresync(gs);
		else
			kvcachemirrordrop(gs);
		gs->kvcdevactive = 0;
		return 0;
	}
	if(hostcnts != NULL){
		devbufensure(&devqsaucnt, (size_t)ngrp * sizeof(int), CL_MEM_READ_WRITE);
		ucnt = devqsaucnt.mem;	/* devbufensure may have (re)allocated on a fresh boot; the by-value param is stale until re-read */
		err = clEnqueueWriteBuffer(gpuq, devqsaucnt.mem, CL_FALSE, 0, (size_t)ngrp * sizeof(int), hostcnts, 0, NULL, NULL);
		if(err != CL_SUCCESS){
			gpuwarn("kvcachedevfill ucnt", err);
			return -1;
		}
	}
	step = ++gs->kvcstep;
	if(step == 0){
		cagebytes = (size_t)gs->nfull * (size_t)KVCSLOTS * sizeof(unsigned int);
		err = clEnqueueFillBuffer(gpuq, gs->devcage, &zero, sizeof(zero), 0, cagebytes, 0, NULL, NULL);
		if(err != CL_SUCCESS){
			gpuwarn("kvcachedevfill cage reset", err);
			return -1;
		}
		step = gs->kvcstep = 1;
	}
	devbufensure(&devlructr, sizeof(ctrs), CL_MEM_READ_WRITE);
	devbufensure(&devlrumiss, (size_t)KVCSLOTS * sizeof(int), CL_MEM_READ_WRITE);
	devbufensure(&devlrudst, (size_t)KVCSLOTS * sizeof(int), CL_MEM_READ_WRITE);
	gpuprof.bucket = GPROFXFER;
	{
		size_t gsz[1] = { 256UL };
		size_t lsz[1] = { 256UL };
		int stepi = (int)step;
		ClArg a[] = {
			AMEM(ublk), AMEM(ucnt), AMEM(gs->devcblk), AMEM(gs->devcage), AMEM(gs->devcslot),
			AMEM(devlrumiss.mem), AMEM(devlrudst.mem), AMEM(devlructr.mem),
			AINT(maxnblk), AINT(stride), AINT(ngrp), AINT(stepi), AINT(fidx), AINT(gs->devcslotblks)
		};
		cllaunch(kqsalruresolve, "qsalruresolve", 1, gsz, lsz, a, 14, NULL);
	}
	/* Two pipelined miss reads plus one blocking read of the counters: the
	 * in-order queue completes all three back-to-back, so the CPU pays a
	 * round-trip. The fixed 4KB miss reads cover any nmiss <= KVCSLOTS. */
	gpuwdarm("kvcachedevfill readback", fidx);
	err  = clEnqueueReadBuffer(gpuq, devlrumiss.mem, CL_FALSE, 0, (size_t)KVCSLOTS * sizeof(int), missblk, 0, NULL, NULL);
	err |= clEnqueueReadBuffer(gpuq, devlrudst.mem, CL_FALSE, 0, (size_t)KVCSLOTS * sizeof(int), missdst, 0, NULL, NULL);
	err |= clEnqueueReadBuffer(gpuq, devlructr.mem, CL_TRUE, 0, sizeof(ctrs), ctrs, 0, NULL, NULL);
	gpuwddisarm();
	if(err != CL_SUCCESS){
		/* Drain before returning: the failed batch may have enqueued reads
		 * whose stack destinations must not outlive this frame. */
		gpufinish("kvcachedevfill readback");
		gpuwarn("kvcachedevfill readback", err);
		return -1;
	}
	nuniq = ctrs[0];
	nmiss = ctrs[1];
	if(ctrs[2] != 0){
		/* Kernel bailed during dedup before touching any LRU state; the host
		 * path recomputes everything from the indices it reads back itself.
		 * Cross-file invariant: the kernel dedup bail threshold is 1024 ==
		 * KVCSLOTS == the host fast-path gate (nuniq <= KVCSLOTS), so an
		 * overflow here forces the host fresh-staging packing branch, which
		 * never trusts cslot. Changing either 1024 independently (the kernel
		 * nuniq>=1024 bail, or KVCSLOTS) can make this fallback read stale
		 * slots - keep them equal. */
		return 0;
	}
	gs->kvchits += (unsigned long long)(nuniq - nmiss);
	gs->kvcmisses += (unsigned long long)nmiss;
	if(nmiss == 0 && ntail == 0){
		*outkc = gs->kcache;
		*outvc = gs->vcache;
		*outfidx = fidx;
		*outmaxseq = KVCCAP;
		*outtaildelta = tailbase - tail0;
		gs->kvcdevactive = 1;
		return 1;
	}
	sstride = (size_t)nmiss * (size_t)comp + (size_t)ntail;
	ktot = (size_t)m->nkvheads * sstride * gs->krowb;
	vtot = (size_t)m->nkvheads * sstride * gs->vrowb;
	dstoff = (ktot + vtot + 63UL) & ~63UL;
	dstbytes = (size_t)nmiss * sizeof(int);
	pin = kvstageensure(dstoff + dstbytes);
	if(pin == NULL){
		gpuwarn("kvcachedevfill stage oom", CL_OUT_OF_HOST_MEMORY);
		return -1;
	}
	kstr = (size_t)gs->capseq * gs->krowb;
	vstr = (size_t)gs->capseq * gs->vrowb;
	kblkbytes = (size_t)comp * gs->krowb;
	vblkbytes = (size_t)comp * gs->vrowb;
	krowu = (int)(gs->krowb >> 2);
	vrowu = (int)(gs->vrowb >> 2);
	kp = pin;
	vp = pin + ktot;
	dp = (int *)(pin + dstoff);
	devbufensure(&devkstage, ktot, CL_MEM_READ_ONLY);
	devbufensure(&devvstage, vtot, CL_MEM_READ_ONLY);
	if(nmiss > 0){
		/* Stage missdst in the pinned ring: the CL_FALSE write outlives this frame. */
		memcpy(dp, missdst, dstbytes);
		dstbuf = devbufensure(&devkvmissdst, dstbytes, CL_MEM_READ_ONLY);
		err = clEnqueueWriteBuffer(gpuq, dstbuf, CL_FALSE, 0, dstbytes, dp, 0, NULL, NULL);
		if(err != CL_SUCCESS){
			gpuwarn("kvcachedevfill dst write", err);
			return -1;
		}
	}
	for(h = 0; h < m->nkvheads; h++){
		size_t sl = (size_t)fidx * (size_t)m->nkvheads + (size_t)h;
		unsigned char *sk = gs->hostkcache + sl * kstr;
		unsigned char *sv = gs->hostvcache + sl * vstr;
		unsigned char *dk = kp + (size_t)h * sstride * gs->krowb;
		unsigned char *dv = vp + (size_t)h * sstride * gs->vrowb;
		for(i = 0; i < nmiss; i++){
			size_t boff = (size_t)missblk[i] * (size_t)comp;
			memcpy(dk + (size_t)i * kblkbytes, sk + boff * gs->krowb, kblkbytes);
			memcpy(dv + (size_t)i * vblkbytes, sv + boff * gs->vrowb, vblkbytes);
		}
		if(ntail > 0){
			memcpy(dk + (size_t)(nmiss * comp) * gs->krowb, sk + (size_t)tail0 * gs->krowb, (size_t)ntail * gs->krowb);
			memcpy(dv + (size_t)(nmiss * comp) * gs->vrowb, sv + (size_t)tail0 * gs->vrowb, (size_t)ntail * gs->vrowb);
		}
	}
	err  = clEnqueueWriteBuffer(gpuq, devkstage.mem, CL_FALSE, 0, ktot, kp, 0, NULL, NULL);
	err |= clEnqueueWriteBuffer(gpuq, devvstage.mem, CL_FALSE, 0, vtot, vp, 0, NULL, NULL);
	if(err != CL_SUCCESS){
		gpuwarn("kvcachedevfill upload", err);
		return -1;
	}
	{
		size_t nwg = (size_t)nmiss + (ntail > 0 ? 1 : 0);
		size_t sgsz[2] = { nwg * 64UL, (size_t)m->nkvheads };
		size_t slsz[2] = { 64UL, 1UL };
		ClArg sa[] = {
			AMEM(gs->kcache), AMEM(gs->vcache), AMEM(devkstage.mem), AMEM(devvstage.mem),
			AMEM(dstbuf), AINT(fidx), AINT(m->nkvheads), AINT(ccap),
			AINT(krowu), AINT(vrowu), AINT(comp), AINT(nmiss), AINT(ntail), AINT(tailbase),
		};
		cllaunch(kkvcachescatter, "kvcachescatter", 2, sgsz, slsz, sa, 14, NULL);
	}
	*outkc = gs->kcache;
	*outvc = gs->vcache;
	*outfidx = fidx;
	*outmaxseq = KVCCAP;
	*outtaildelta = tailbase - tail0;
	gs->kvcdevactive = 1;
	return 1;
}

static void
attncoresparserun(cl_mem kc, cl_mem vc, cl_mem idxkblk, int fidx, int maxseq, int startpos, int ntok, int basetok, int kvprec, GpuSession *dramgs, cl_event *evout)
{
	enum { QSASLICE = 1024, QSASLICEDRAM = 1024 };
	GpuModelCfg *m = &gpumodel;
	int gqa = m->nheads / m->nkvheads;
	int nwgq = attnnwgq(gqa);
	int qperkv = (gqa + nwgq - 1) / nwgq;
	int nkvgroups = m->nkvheads * qperkv;
	int comp = m->idxcompress, kblk = m->idxbudget / m->idxcompress;
	int maxblks = maxseq / comp;
	int qkdim = (m->idxnheads + m->idxkvheads) * m->idxheaddim;
	/* DRAM-KV (non-resident) prefill caps the slice at 64 tokens so the 4-token
	 * tail stays inside KVCTAIL and the block union inside KVCSLOTS, keeping
	 * kvcachefill_sparse on the block-cache fast path instead of falling into
	 * the single-threaded packed DDR5 gather (R1). */
	int slicemax = (dramgs != NULL) ? QSASLICEDRAM : QSASLICE;
	int slice = (ntok > slicemax) ? slicemax : ntok;
	int off;

	assert(kblk <= 1024);
	if(slice < ntok)
		gpuflush("attncoresparserun pre");

	int usef16 = 0;
	int kvlen = startpos + ntok;
	int kvpairs = (kvlen + 1) >> 1;
	cl_ulong v16off = 0, ksoff = 0;
	if(dramgs == NULL && gqa == 8 && m->dhead == 256 && kvprec != KVBF16 && comp == 4 && ntok >= 256 && devxb.mem != NULL){
		size_t k16b = (size_t)m->nkvheads * (size_t)(kvpairs * 2) * 256UL * 2UL;
		size_t v16b = (size_t)m->nkvheads * (size_t)kvpairs * 256UL * 4UL;
		size_t ksb = (size_t)m->nkvheads * (size_t)(kvpairs * 2) * 4UL;
		if(k16b + v16b + ksb <= devxb.cap){
			size_t dgsz[3] = { 32UL, (size_t)((kvpairs + 7) / 8) * 8UL, (size_t)m->nkvheads };
			size_t dlsz[3] = { 32UL, 8UL, 1UL };
			v16off = (cl_ulong)k16b;
			ksoff = (cl_ulong)(k16b + v16b);
			ClArg da[] = {
				AMEM(devxb.mem), AMEM(kc), AMEM(vc),
				AINT(fidx), AINT(m->nkvheads), AINT(maxseq), AINT(kvlen), AINT(kvpairs),
				AU64(v16off), AU64(ksoff),
			};
			gpuprof.bucket = GPROFATTNCORE;
			gpuprof.nextbytes = (unsigned long long)m->nkvheads * (unsigned long long)kvlen * 264ULL + (unsigned long long)(k16b + v16b + ksb);
			cllaunch(kkv4deqf16, "kv4deqf16", 3, dgsz, dlsz, da, 10, NULL);
			usef16 = 1;
		}
	}

	for(off = 0; off < ntok; off += slice){
		int cur = (off + slice <= ntok) ? slice : (ntok - off);
		int cursp = startpos + off;
		int tokoff = basetok + off;
		int maxnblk = (cursp + cur) / comp;
		int useflash = (cur >= 2 && comp <= 4 && maxnblk <= 65536 && (size_t)(32 * nwgq * 2) <= attnflashmaxwg);
		int ngrp = (cur + 3) >> 2;
		int nvis = (maxnblk < kblk ? maxnblk : kblk) * comp + (comp - 1);
		int nsplits = attnspcount(nvis, nkvgroups, useflash ? ngrp : cur);
		if(useflash){
			int maxblksplits = ((nvis / comp) + 3) / 4;
			if(maxblksplits < 1)
				maxblksplits = 1;
			if(nsplits > maxblksplits)
				nsplits = maxblksplits;
		}
		cl_event *curev = (off + cur == ntok) ? evout : NULL;
		cl_mem pml = buf_dummy, pacc = buf_dummy;

		if(useflash && dramgs == NULL && maxnblk <= kblk && gqa == 8 && m->dhead == 256 && kvprec != KVBF16){
			size_t xgsz[3] = { (size_t)nsplits * 16UL, (size_t)ngrp * 4UL, (size_t)m->nkvheads * 4UL };
			size_t xlsz[3] = { 16UL, 4UL, 4UL };
			if(nsplits > 1){
				size_t nparts = (size_t)cur * (size_t)m->nheads * (size_t)nsplits;
				pml = devbufensure(&devattnml, nparts * 2 * sizeof(float), CL_MEM_READ_WRITE);
				pacc = devbufensure(&devattnacc, nparts * (size_t)m->dhead * sizeof(float), CL_MEM_READ_WRITE);
			}
			ClArg a[] = {
				AMEM(devgy.mem), AMEM(pml), AMEM(pacc), AMEM(devq.mem), AMEM(scratcho1.mem),
				AMEM(kc), AMEM(vc),
				AINT(fidx), AINT(m->nheads), AINT(m->nkvheads),
				AINT(maxseq), AINT(m->attngate), AINT(cursp), AINT(nsplits), AINT(cur), AINT(tokoff),
			};
			gpuprof.bucket = GPROFATTNCORE;
			cllaunch(kattnflashxmx, "attnflashxmx", 3, xgsz, xlsz, a, 16, (nsplits == 1) ? curev : NULL);
		} else {
		devbufensure(&devqsascores, (size_t)cur * (size_t)(maxnblk > 0 ? maxnblk : 1) * sizeof(float), CL_MEM_READ_WRITE);
		devbufensure(&devqsatopblk, (size_t)cur * (size_t)kblk * sizeof(int), CL_MEM_READ_WRITE);

		gpuprof.bucket = GPROFATTNQSA;
		if(maxnblk > kblk){
			if(cur >= 8 && m->idxheaddim == 128){
				size_t nbg = ((size_t)maxnblk + 127UL) / 128UL;
				size_t sgsz[3] = { nbg * 16UL, 8UL, ((size_t)cur + 15UL) / 16UL };
				size_t slsz[3] = { 16UL, 8UL, 1UL };
				ClArg sa[] = {
					AMEM(devqsascores.mem), AMEM(devidxqk.mem), AMEM(idxkblk),
					AINT(fidx), AINT(maxblks), AINT(m->idxnheads), AINT(qkdim),
					AINT(m->idxheaddim), AINT(comp), AINT(cursp), AINT(maxnblk), AINT(tokoff), AINT(cur),
				};
				gpuprof.nextbytes = (unsigned long long)maxnblk * (unsigned long long)m->idxheaddim * 2ULL
					+ (unsigned long long)cur * ((unsigned long long)qkdim * 4ULL + (unsigned long long)maxnblk * 4ULL);
				gpuprof.nextops = 2ULL * (unsigned long long)cur * (unsigned long long)m->idxnheads * (unsigned long long)maxnblk * 128ULL;
				gpuprof.nextopsf16 = 1;
				cllaunch(kqsascore_xmx, "qsascore_xmx", 3, sgsz, slsz, sa, 13, NULL);
			} else {
				size_t nbg = ((size_t)maxnblk + 7UL) / 8UL;
				size_t sgsz[3] = { nbg * 32UL, 8UL, (size_t)cur };
				size_t slsz[3] = { 32UL, 8UL, 1UL };
				ClArg sa[] = {
					AMEM(devqsascores.mem), AMEM(devidxqk.mem), AMEM(idxkblk),
					AINT(fidx), AINT(maxblks), AINT(m->idxnheads), AINT(qkdim),
					AINT(m->idxheaddim), AINT(comp), AINT(cursp), AINT(maxnblk), AINT(tokoff),
				};
				gpuprof.nextbytes = (unsigned long long)maxnblk * (unsigned long long)m->idxheaddim * 2ULL
					+ (unsigned long long)cur * ((unsigned long long)qkdim * 4ULL + (unsigned long long)maxnblk * 4ULL);
				cllaunch(kqsascore, "qsascore", 3, sgsz, slsz, sa, 12, NULL);
			}
		}
		{
			size_t tgsz[2] = { 256UL, (size_t)cur };
			size_t tlsz[2] = { 256UL, 1UL };
			ClArg ta[] = {
				AMEM(devqsatopblk.mem), AMEM(devqsascores.mem),
				AINT(comp), AINT(kblk), AINT(cursp), AINT(maxnblk),
			};
			gpuprof.nextbytes = (unsigned long long)cur * ((unsigned long long)maxnblk + (unsigned long long)kblk) * 4ULL;
			cllaunch(kqsatopk, "qsatopk", 2, tgsz, tlsz, ta, 6, NULL);
		}
		if(nsplits > 1){
			size_t nparts = (size_t)cur * (size_t)m->nheads * (size_t)nsplits;
			pml = devbufensure(&devattnml, nparts * 2 * sizeof(float), CL_MEM_READ_WRITE);
			pacc = devbufensure(&devattnacc, nparts * (size_t)m->dhead * sizeof(float), CL_MEM_READ_WRITE);
		}
		if(useflash){
			int maxu = 4 * kblk;
			size_t ugsz[2] = { 256UL, (size_t)ngrp };
			size_t ulsz[2] = { 256UL, 1UL };
			size_t gsz[3] = { (size_t)nsplits * 32UL, (size_t)nkvgroups * (size_t)nwgq, (size_t)ngrp * 2UL };
			size_t lsz[3] = { 32UL, (size_t)nwgq, 2UL };
			devbufensure(&devqsaublk, (size_t)ngrp * (size_t)maxu * sizeof(int), CL_MEM_READ_WRITE);
			devbufensure(&devqsaumask, (size_t)ngrp * (size_t)maxu, CL_MEM_READ_WRITE);
			devbufensure(&devqsaucnt, (size_t)ngrp * sizeof(int), CL_MEM_READ_WRITE);
			{
				ClArg ua[] = {
					AMEM(devqsaublk.mem), AMEM(devqsaumask.mem), AMEM(devqsaucnt.mem),
					AMEM(devqsatopblk.mem), AINT(comp), AINT(kblk), AINT(cursp),
					AINT(cur), AINT(maxnblk), AINT(maxu),
				};
				cllaunch(kqsaunion, "qsaunion", 2, ugsz, ulsz, ua, 10, NULL);
			}
			cl_mem usekc = kc, usevc = vc;
			int usefidx = fidx, usemaxseq = maxseq, taildelta = 0;
			if(dramgs != NULL){
				int r = kvcachedevfill(dramgs, fidx, comp, maxnblk, cursp, cur, ngrp, maxu,
					devqsaublk.mem, devqsaucnt.mem, NULL,
					&usekc, &usevc, &usefidx, &usemaxseq, &taildelta);
				if(r < 0)
					return;
				if(r == 0){
					int ucnts[QSASLICE / 4 + 4];
					cl_int err;

					kvublkensure(ngrp * maxu);
					gpuprof.bucket = GPROFXFER;
					gpuwdarm("dramkv read ublk", -1);
					err = clEnqueueReadBuffer(gpuq, devqsaucnt.mem, CL_FALSE, 0, (size_t)ngrp * sizeof(int), ucnts, 0, NULL, NULL);
					err |= clEnqueueReadBuffer(gpuq, devqsaublk.mem, CL_TRUE, 0, (size_t)ngrp * (size_t)maxu * sizeof(int), kvublkbuf, 0, NULL, NULL);
					gpuwddisarm();
					if(err != CL_SUCCESS){
						gpuwarn("dramkv read ublk", err);
						return;
					}
					kvcachefill_sparse(dramgs, fidx, comp, maxnblk, cursp, cur, ngrp, maxu, ucnts, devqsaublk.mem,
						&usekc, &usevc, &usefidx, &usemaxseq, &taildelta);
				}
				if(gpuhaserr())
					return;
			}
			gpuprof.bucket = GPROFATTNCORE;
			if(gqa == 8 && m->dhead == 256 && kvprec != KVBF16){
				size_t xgsz[3] = { (size_t)nsplits * 16UL, (size_t)ngrp * 4UL, (size_t)m->nkvheads * 4UL };
				size_t xlsz[3] = { 16UL, 4UL, 4UL };
				ClArg a[] = {
					AMEM(devgy.mem), AMEM(pml), AMEM(pacc), AMEM(devq.mem), AMEM(scratcho1.mem),
					AMEM(usekc), AMEM(usevc), AMEM(devqsaublk.mem), AMEM(devqsaumask.mem), AMEM(devqsaucnt.mem),
					AINT(usefidx), AINT(m->nheads), AINT(m->nkvheads),
					AINT(usemaxseq), AINT(m->attngate), AINT(cursp), AINT(nsplits),
					AINT(comp), AINT(maxu), AINT(cur), AINT(tokoff), AINT(taildelta),
				};
				unsigned long long ub = (unsigned long long)ngrp * (unsigned long long)(maxnblk < kblk ? maxnblk : kblk);
				if(gpuprof.sampleon && getenv("AIGPU_PROF_UCNT") != NULL){
					int ubuf[QSASLICE / 4 + 4];
					if(ngrp <= (int)(sizeof(ubuf) / sizeof(ubuf[0])) &&
					   clEnqueueReadBuffer(gpuq, devqsaucnt.mem, CL_TRUE, 0, (size_t)ngrp * sizeof(int), ubuf, 0, NULL, NULL) == CL_SUCCESS){
						unsigned long long usum = 0;
						int umin = ubuf[0], umax = ubuf[0], gi;
						for(gi = 0; gi < ngrp; gi++){
							usum += (unsigned long long)ubuf[gi];
							if(ubuf[gi] < umin) umin = ubuf[gi];
							if(ubuf[gi] > umax) umax = ubuf[gi];
						}
						if(fidx == 0)
							fprintf(stderr, "qsa_ucnt f0 sp=%d cur=%d ngrp=%d kblk=%d maxnblk=%d sum=%llu mean=%.1f (%.2fx) min=%d max=%d\n",
								cursp, cur, ngrp, kblk, maxnblk, usum, (double)usum / (double)ngrp,
								(double)usum / ((double)ngrp * (double)(maxnblk < kblk ? maxnblk : kblk)), umin, umax);
						ub = usum;
					}
				}
				if(usef16){
					ClArg fa[] = {
						AMEM(devgy.mem), AMEM(pml), AMEM(pacc), AMEM(devq.mem), AMEM(scratcho1.mem),
						AMEM(devxb.mem), AMEM(devqsaublk.mem), AMEM(devqsaumask.mem), AMEM(devqsaucnt.mem),
						AINT(m->nheads), AINT(kvpairs), AU64(v16off), AU64(ksoff),
						AINT(m->attngate), AINT(cursp), AINT(nsplits),
						AINT(maxu), AINT(cur), AINT(tokoff),
					};
					gpuprof.nextbytes = (unsigned long long)m->nkvheads * ub * (unsigned long long)comp * 1028ULL
						+ (unsigned long long)cur * (unsigned long long)m->nheads * 256ULL * 4ULL * (m->attngate ? 3ULL : 2ULL);
					gpuprof.nextops = 4ULL * (unsigned long long)cur * (unsigned long long)m->nheads * ub * (unsigned long long)comp * 256ULL / (unsigned long long)ngrp;
					gpuprof.nextopsf16 = 1;
					cllaunch(kattnflashsparsexmxf16, "attnflashsparsexmxf16", 3, xgsz, xlsz, fa, 19, (nsplits == 1) ? curev : NULL);
				} else {
					gpuprof.nextbytes = (unsigned long long)m->nkvheads * ub * (unsigned long long)comp * 264ULL
						+ (unsigned long long)cur * (unsigned long long)m->nheads * 256ULL * 4ULL * (m->attngate ? 3ULL : 2ULL);
					gpuprof.nextops = 4ULL * (unsigned long long)cur * (unsigned long long)m->nheads * ub * (unsigned long long)comp * 256ULL / (unsigned long long)ngrp;
					gpuprof.nextopsf16 = 1;
					cllaunch(kattnflashsparsexmx, "attnflashsparsexmx", 3, xgsz, xlsz, a, 22, (nsplits == 1) ? curev : NULL);
				}
			} else {
				ClArg a[] = {
					AMEM(devgy.mem), AMEM(pml), AMEM(pacc), AMEM(devq.mem), AMEM(scratcho1.mem),
					AMEM(usekc), AMEM(usevc), AMEM(devqsaublk.mem), AMEM(devqsaumask.mem), AMEM(devqsaucnt.mem),
					AINT(usefidx), AINT(m->nheads), AINT(m->nkvheads), AINT(m->dhead),
					AINT(usemaxseq), AINT(m->attngate), AINT(cursp), AINT(nsplits), AINT(qperkv),
					AINT(comp), AINT(maxu), AINT(cur), AINT(tokoff), AINT(taildelta),
				};
				cllaunch(kattnflashsparse, "attnflashsparse", 3, gsz, lsz, a, 24, (nsplits == 1) ? curev : NULL);
			}
		} else {
			cl_mem usekc = kc, usevc = vc;
			int usefidx = fidx, usemaxseq = maxseq, taildelta = 0;
			if(dramgs != NULL){
				int ucnts[QSASLICE / 4 + 4];
				int g, r;

				for(g = 0; g < cur; g++)
					ucnts[g] = (cursp + g + 1) / comp;
				r = kvcachedevfill(dramgs, fidx, comp, maxnblk, cursp, cur, cur, kblk,
					devqsatopblk.mem, devqsaucnt.mem, ucnts,
					&usekc, &usevc, &usefidx, &usemaxseq, &taildelta);
				if(r < 0)
					return;
				if(r == 0){
					cl_int err;

					kvublkensure(cur * kblk);
					gpuprof.bucket = GPROFXFER;
					gpuwdarm("dramkv read topblk", -1);
					err = clEnqueueReadBuffer(gpuq, devqsatopblk.mem, CL_TRUE, 0, (size_t)cur * (size_t)kblk * sizeof(int), kvublkbuf, 0, NULL, NULL);
					gpuwddisarm();
					if(err != CL_SUCCESS){
						gpuwarn("dramkv read topblk", err);
						return;
					}
					kvcachefill_sparse(dramgs, fidx, comp, maxnblk, cursp, cur, cur, kblk, NULL, devqsatopblk.mem,
						&usekc, &usevc, &usefidx, &usemaxseq, &taildelta);
				}
				if(gpuhaserr())
					return;
			}
			if(cur == 1 && gqa == 8 && m->dhead == 256 && comp <= 4 && kvprec != KVBF16){
				size_t xgsz[3] = { (size_t)nsplits * 16UL, (size_t)m->nkvheads * 2UL, 1UL };
				size_t xlsz[3] = { 16UL, 2UL, 1UL };
				gpuprof.bucket = GPROFATTNCORE;
				{
					ClArg a[] = {
						AMEM(devgy.mem), AMEM(pml), AMEM(pacc), AMEM(devq.mem), AMEM(scratcho1.mem),
						AMEM(usekc), AMEM(usevc), AMEM(devqsatopblk.mem),
						AINT(usefidx), AINT(m->nheads), AINT(m->nkvheads),
						AINT(usemaxseq), AINT(m->attngate), AINT(cursp), AINT(nsplits),
						AINT(comp), AINT(kblk), AINT(tokoff), AINT(taildelta),
					};
					cllaunch(kattndecsparsexmx, "attndecsparsexmx", 3, xgsz, xlsz, a, 19, (nsplits == 1) ? curev : NULL);
				}
			} else {
				gpuprof.bucket = GPROFATTNCORE;
				size_t gsz[3] = { (size_t)nsplits * 32UL, (size_t)nkvgroups * (size_t)nwgq, (size_t)cur };
				size_t lsz[3] = { 32UL, (size_t)nwgq, 1UL };
				ClArg a[] = {
					AMEM(devgy.mem), AMEM(pml), AMEM(pacc), AMEM(devq.mem), AMEM(scratcho1.mem),
					AMEM(usekc), AMEM(usevc), AMEM(devqsatopblk.mem),
					AINT(usefidx), AINT(m->nheads), AINT(m->nkvheads), AINT(m->dhead),
					AINT(usemaxseq), AINT(m->attngate), AINT(cursp), AINT(nsplits), AINT(qperkv),
					AINT(comp), AINT(kblk), AINT(tokoff), AINT(taildelta),
				};
				cllaunch(kattncoresparse, "attncoresparse", 3, gsz, lsz, a, 21, (nsplits == 1) ? curev : NULL);
			}
		}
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
			gpuflush("attncoresparserun slice");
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

	{
		size_t o1 = arenaalignup(hbbytes), o2 = o1 + arenaalignup(hbbytes);
		arenaensure(o2 + arenaalignup(hbq8bytes));
		arenasub(&scratchhb1, 0, hbbytes);
		arenasub(&scratchhb3, o1, hbbytes);
		arenasub(&scratchhbq8, o2, hbq8bytes);
	}
	devbufensure(&scratchshout, outbytes, CL_MEM_WRITE_ONLY);

	gpuprof.bucket = GPROFSHARED;
	if(gw1->kind == GPU_Q8_K64 && gw3->kind == GPU_Q8_K64 && ntok <= 31 && (sdim >> 4) < 256){
		int nrg = sdim >> 4;
		int nblk = gw1->cols >> 6;
		int nsbx = (gw1->cols + 127) >> 7;
		size_t plsz[3] = { 16, 4, 1 };
		if(ntok == 1){
			size_t pgsz[2] = { (size_t)(nrg * 2) * 16UL, 4UL };
			ClArg pa[] = { AMEM(scratchhb1.mem), AMEM(gw1->buf), AINT(nrg), AMEM(scratchhb3.mem), AMEM(gw3->buf), AINT(nrg), AMEM(xq8buf), AINT(nblk) };
			cllaunch(kq8pairskt1, "q8pairskt1", 2, pgsz, plsz, pa, 8, NULL);
		} else {
			size_t pgsz[3] = { (size_t)(nrg * 2) * 16UL, 4UL, (size_t)((ntok + 7) >> 3) };
			ClArg pa[] = { AMEM(scratchhb1.mem), AINT(sdim), AMEM(gw1->buf), AINT(nrg), AMEM(scratchhb3.mem), AINT(sdim), AMEM(gw3->buf), AINT(nrg), AMEM(xq8buf), AINT(nblk), AINT(nsbx), AINT(ntok) };
			cllaunch(kq8pairskt8xmx, "q8pairskt8xmx", 3, pgsz, plsz, pa, 12, NULL);
		}
	} else {
		enqueuegemm(scratchhb1.mem, sdim, gw1, xq8buf, ntok, 0, sdim);
		enqueuegemm(scratchhb3.mem, sdim, gw3, xq8buf, ntok, 0, sdim);
	}
	{
		ClArg a[] = { AMEM(scratchhbq8.mem), AMEM(scratchhb1.mem), AMEM(scratchhb3.mem), AINT(sdim) };
		cllaunch(k_swiglu_quant, "swiglu_rht32_quant", 2, gsz, lsz, a, 4, NULL);
	}
	enqueuegemm(scratchshout.mem, gw2->rows, gw2, scratchhbq8.mem, ntok, 0, gw2->rows);
	gpuprof.bucket = GPROFOTHER;
}

static void
finishffnprep(GpuLayerCfg *lc, int ntok, float *xbout, void *xbq8out, int xbq8stride, float *logitsout)
{
	GpuModelCfg *m = &gpumodel;
	int nsb = (m->dmodel + 127) >> 7;
	size_t xbbytes = (size_t)ntok * (size_t)m->dmodel * sizeof(float);
	size_t q8row = (size_t)nsb * V3XACTSZ;
	size_t q8tot = (size_t)ntok * q8row;
	cl_event evread = NULL;
	cl_int err;

	gpuwdarm("finishffnprep", -1);
	devbufensure(&devxb, xbbytes, CL_MEM_READ_WRITE);
	devbufensure(&scratchx, q8tot, CL_MEM_READ_WRITE);

	gpuprof.bucket = GPROFFFNNORM;
	if(m->hccount > 0)
		enqhcread(devxb.mem, scratchx.mem, devx.mem, lc->mlphcnorm, lc->mlphcdown, lc->mlphcup, lc->mlphcinj, ntok, 1, 1);
	else
		enqrmsnorm(devxb.mem, scratchx.mem, devx.mem, lc->rmsffn, m->dmodel, m->eps, ntok, 1, 1);

	if((logitsout != NULL || gpupf_skipread) && lc->gate > 0 && m->nexperts > 0){
		size_t lbytes = (size_t)ntok * (size_t)m->nexperts * sizeof(float);
		size_t gbytes = (size_t)ntok * sizeof(float);
		int hasshg = (lc->shgate > 0);
		cl_mem wg = gpubuf(lc->gate);
		cl_mem wsh = hasshg ? gpubuf(lc->shgate) : buf_dummy;
		size_t gsz[2] = { (size_t)(m->nexperts + (hasshg ? 1 : 0)) * 32UL, (size_t)ntok };
		size_t lsz[2] = { 32UL, 1UL };

		devbufensure(&devmoelogits, lbytes, CL_MEM_READ_WRITE);
		devbufensure(&devshgate, gbytes, CL_MEM_READ_WRITE);
		gpuprof.bucket = GPROFMOECOMMIT;
		if(ntok >= 8 && (m->dmodel & 63) == 0){
			int nrows = m->nexperts;
			int nrg = (nrows + 15) >> 4;
			size_t tgsz[2] = { (size_t)((nrg + 15) >> 4) * 16UL, 16UL * (size_t)((ntok + 31) >> 5) };
			size_t tlsz[2] = { 16UL, 16UL };
			ClArg a[] = {
				AMEM(devmoelogits.mem), AMEM(devshgate.mem), AMEM(wg), AMEM(wsh), AMEM(devxb.mem),
				AINT(m->nexperts), AINT(m->dmodel), AINT(hasshg), AINT(ntok),
			};
			gpuprof.nextbytes = (unsigned long long)nrows * (unsigned long long)m->dmodel * 4ULL
				+ (unsigned long long)ntok * (unsigned long long)(m->dmodel + m->nexperts) * 4ULL;
			gpuprof.nextops = 2ULL * (unsigned long long)ntok * (unsigned long long)nrows * (unsigned long long)m->dmodel;
			gpuprof.nextopsf16 = 1;
			cllaunch(kmoegatef32t16, "moegatef32t16", 2, tgsz, tlsz, a, 9, NULL);
		} else {
			ClArg a[] = {
				AMEM(devmoelogits.mem), AMEM(devshgate.mem), AMEM(wg), AMEM(wsh), AMEM(devxb.mem),
				AINT(m->nexperts), AINT(m->dmodel), AINT(hasshg),
			};
			cllaunch(kmoegatef32, "moegatef32", 2, gsz, lsz, a, 8, NULL);
		}
		if(gpupf_skipread){
			gpupf_skipread = 0;
			if(lc->shw1 > 0 && lc->shw3 > 0 && lc->shw2 > 0)
				enqsharedasync(lc, scratchx.mem, ntok);
			/* Flush per layer during large streaming prefills so xe/GuC never sees
			 * a multi-second un-flushed command buffer that trips ccs reset. */
			clFlush(gpuq);
			pthread_mutex_unlock(&gpulock);
			gpuwddisarm();
			return;
		}
		int bounceq8 = 0;
		if(xbq8out != NULL){
			unsigned char *dst = (unsigned char *)xbq8out;
			size_t done = 0;
			cl_event evq8 = NULL;
			if(ntok > 1 && (size_t)xbq8stride != q8row){
				ensurehostx(q8tot);
				bounceq8 = 1;
				dst = (unsigned char *)host_xbuf;
			}
			/* Chunk to <= CLXFERCHUNK (32 MiB): at ntok=16384 q8tot is 68 MiB,
			 * which crosses NEO's 64 MiB userptr threshold and triggers xe bcs -EFAULT. */
			err = CL_SUCCESS;
			while(done < q8tot && err == CL_SUCCESS){
				size_t ch = q8tot - done;
				cl_event *evp = NULL;
				if(ch > CLXFERCHUNK)
					ch = CLXFERCHUNK;
				if(done + ch == q8tot && gpuprof.active)
					evp = &evq8;
				err = clEnqueueReadBuffer(gpuq, scratchx.mem, CL_FALSE, done, ch, dst + done, 0, NULL, evp);
				done += ch;
			}
			if(evq8 != NULL){
				gpuprofpush(evq8, GPROFXFER);
				clReleaseEvent(evq8);
			}
			/* Do not bail here: the router-logits read below is the critical
			 * data. Skipping it left stale expert-dispatch logits for the whole
			 * batch; gpuwarn has already latched gpu_err, so the forward still
			 * aborts via its gpuhaserr check. */
			if(err != CL_SUCCESS){
				gpuwarn("finishffnprep read xbq8 piggyback", err);
				bounceq8 = 0;
			}
		}
		err = clEnqueueReadBuffer(gpuq, devmoelogits.mem, CL_FALSE, 0, lbytes, logitsout, 0, NULL, &evread);
		if(err != CL_SUCCESS){
			gpuwarn("finishffnprep read moelogits", err);
			pthread_mutex_unlock(&gpulock);
			gpuwddisarm();
			return;
		}
		if(gpuprof.active && evread != NULL)
			gpuprofpush(evread, GPROFXFER);
		gpuflush("finishffnprep router flush");
		if(lc->shw1 > 0 && lc->shw3 > 0 && lc->shw2 > 0){
			enqsharedasync(lc, scratchx.mem, ntok);
			gpuflush("finishffnprep shared flush");
		}
		pthread_mutex_unlock(&gpulock);
		err = gpuwaitevent(&evread, "finishffnprep router wait", -1);
		clReleaseEvent(evread);
		if(err != CL_SUCCESS)
			gpuwarn("finishffnprep router wait", err);
		if(bounceq8){
			int t;
			for(t = 0; t < ntok; t++)
				memcpy((unsigned char*)xbq8out + (size_t)t * (size_t)xbq8stride, host_xbuf + (size_t)t * q8row, q8row);
		}
		gpuwddisarm();
		return;
	}

	{
		cl_event evxb = NULL;
		err = clEnqueueReadBuffer(gpuq, devxb.mem, CL_FALSE, 0, xbbytes, xbout, 0, NULL, gpuprof.active ? &evxb : NULL);
		if(evxb != NULL){
			gpuprofpush(evxb, GPROFXFER);
			clReleaseEvent(evxb);
		}
	}
	if(err != CL_SUCCESS){
		gpuwarn("finishffnprep read xb", err);
		pthread_mutex_unlock(&gpulock);
		gpuwddisarm();
		return;
	}
	if(ntok == 1 || (size_t)xbq8stride == q8row){
		err = clEnqueueReadBuffer(gpuq, scratchx.mem, CL_FALSE, 0, q8tot, xbq8out, 0, NULL, &evread);
		if(err != CL_SUCCESS){
			gpuwarn("finishffnprep read xbq8", err);
			pthread_mutex_unlock(&gpulock);
			gpuwddisarm();
			return;
		}
	} else {
		ensurehostx(q8tot);
		err = clEnqueueReadBuffer(gpuq, scratchx.mem, CL_FALSE, 0, q8tot, host_xbuf, 0, NULL, &evread);
		if(err != CL_SUCCESS){
			gpuwarn("finishffnprep read xbq8 bounce", err);
			pthread_mutex_unlock(&gpulock);
			gpuwddisarm();
			return;
		}
	}
	if(gpuprof.active && evread != NULL)
		gpuprofpush(evread, GPROFXFER);
	/* Flush readback batch before enqueuing shared_expert so evread completes immediately. */
	gpuflush("finishffnprep read flush");

	if(lc->shw1 > 0 && lc->shw3 > 0 && lc->shw2 > 0){
		enqsharedasync(lc, scratchx.mem, ntok);
		gpuflush("finishffnprep shared flush");
	}
	/* Release gpulock before waiting so 9P session init/free does not stall behind layer execution. */
	pthread_mutex_unlock(&gpulock);
	err = gpuwaitevent(&evread, "finishffnprep clWaitForEvents", -1);
	clReleaseEvent(evread);
	if(err != CL_SUCCESS){
		gpuwarn("finishffnprep clWaitForEvents", err);
		gpuwddisarm();
		return;
	}

	if(ntok > 1 && (size_t)xbq8stride != q8row){
		int t;
		for(t = 0; t < ntok; t++)
			memcpy((unsigned char*)xbq8out + (size_t)t * (size_t)xbq8stride, host_xbuf + (size_t)t * q8row, q8row);
	}
	gpuwddisarm();
}

void
gpureadffnin(float *xbout, void *xbq8out, int xbq8stride, int ntok)
{
	GpuModelCfg *m = &gpumodel;
	int nsb = (m->dmodel + 127) >> 7;
	size_t xbbytes = (size_t)ntok * (size_t)m->dmodel * sizeof(float);
	size_t q8row = (size_t)nsb * V3XACTSZ;
	size_t q8tot = (size_t)ntok * q8row;
	cl_event evread = NULL;
	cl_int err;

	pthread_mutex_lock(&gpulock);
	if(xbout != NULL){
		err = clEnqueueReadBuffer(gpuq, devxb.mem, CL_FALSE, 0, xbbytes, xbout, 0, NULL, NULL);
		if(err != CL_SUCCESS){
			gpuwarn("gpureadffnin read xb", err);
			pthread_mutex_unlock(&gpulock);
			return;
		}
	}
	if(ntok == 1 || (size_t)xbq8stride == q8row){
		err = clEnqueueReadBuffer(gpuq, scratchx.mem, CL_FALSE, 0, q8tot, xbq8out, 0, NULL, &evread);
	} else {
		ensurehostx(q8tot);
		err = clEnqueueReadBuffer(gpuq, scratchx.mem, CL_FALSE, 0, q8tot, host_xbuf, 0, NULL, &evread);
	}
	if(err != CL_SUCCESS){
		gpuwarn("gpureadffnin read xbq8", err);
		pthread_mutex_unlock(&gpulock);
		return;
	}
	if(gpuprof.active && evread != NULL)
		gpuprofpush(evread, GPROFXFER);
	gpuflush("gpureadffnin flush");
	pthread_mutex_unlock(&gpulock);
	err = gpuwaitevent(&evread, "finishffnprep clWaitForEvents", -1);
	clReleaseEvent(evread);
	if(err != CL_SUCCESS){
		gpuwarn("gpureadffnin wait", err);
		return;
	}
	if(ntok > 1 && (size_t)xbq8stride != q8row){
		int t;
		for(t = 0; t < ntok; t++)
			memcpy((unsigned char*)xbq8out + (size_t)t * (size_t)xbq8stride, host_xbuf + (size_t)t * q8row, q8row);
	}
}

/* Release the async-upload staging resources: wait for any in-flight staging
 * write, release its event, and free the staging buffer. Safe to call with no
 * uploads in flight. The engine normally runs until process exit and the OS
 * reclaims these, but an explicit teardown keeps the pending event reference
 * from leaking if the GPU context is ever recreated. */
void
gpushutdown(void)
{
	pthread_mutex_lock(&gpulock);
	if(xwrev != NULL){
		clWaitForEvents(1, &xwrev);
		clReleaseEvent(xwrev);
		xwrev = NULL;
	}
	free(xstg);
	xstg = NULL;
	xstgcap = 0;
	pthread_mutex_unlock(&gpulock);
}

void
gpuxupload(float *x, int width, int ntok, int expand)
{
	GpuModelCfg *m = &gpumodel;
	size_t bytes = (size_t)ntok * (size_t)width * sizeof(float);
	cl_int err;

	pthread_mutex_lock(&gpulock);
	gpuvramreclaim();
	if(gpuprof.active){
		gpuprof.sampleon = (gpuprof.fullprof || (gpuprof.nsteps % 7ULL) == 0);
		gpuprof.nsteps++;
		if(gpuprof.sampleon)
			gpuprof.nprofsteps++;
	}
	/* Async upload through a host staging buffer (mtpstg/plestage shape). The
	 * blocking CL_TRUE write stalled the issuing thread for the whole PCIe
	 * transfer on every forward; the in-order queue already guarantees the
	 * write lands before any kernel that consumes devx/devxb, so the event
	 * here only guards the staging buffer against reuse by the next forward.
	 * A full layer of queued work sits between two uploads, so the wait is
	 * normally free. Staging alloc failure falls back to the blocking write
	 * straight from the caller's buffer. */
	if(xwrev != NULL){
		clWaitForEvents(1, &xwrev);
		clReleaseEvent(xwrev);
		xwrev = NULL;
	}
	if(bytes > xstgcap){
		float *p = realloc(xstg, bytes);
		if(p != NULL){
			xstg = p;
			xstgcap = bytes;
		}
	}
	if(m->hccount > 0 && expand){
		size_t gsz[2] = { ((size_t)width + 255) & ~255UL, (size_t)ntok };
		size_t lsz[2] = { 256, 1 };

		devbufensure(&devxb, bytes, CL_MEM_READ_WRITE);
		devbufensure(&devx, (size_t)ntok * (size_t)width * (size_t)m->hccount * sizeof(cl_ushort), CL_MEM_READ_WRITE);
		if(xstg != NULL && xstgcap >= bytes){
			memcpy(xstg, x, bytes);
			err = clEnqueueWriteBuffer(gpuq, devxb.mem, CL_FALSE, 0, bytes, xstg, 0, NULL, &xwrev);
		} else {
			err = clEnqueueWriteBuffer(gpuq, devxb.mem, CL_TRUE, 0, bytes, x, 0, NULL, NULL);
		}
		if(err != CL_SUCCESS){
			pthread_mutex_unlock(&gpulock);
			gpuwarn("gpuxupload", err);
			return;
		}
		{
			ClArg a[] = { AMEM(devx.mem), AMEM(devxb.mem), AINT(width), AINT(m->hccount), AINT(ntok) };
			cllaunch(k_hc_expand, "hc_expand", 2, gsz, lsz, a, 5, NULL);
		}
		pthread_mutex_unlock(&gpulock);
		return;
	}
	assert(m->hccount == 0);
	devbufensure(&devx, bytes, CL_MEM_READ_WRITE);
	if(xstg != NULL && xstgcap >= bytes){
		memcpy(xstg, x, bytes);
		err = clEnqueueWriteBuffer(gpuq, devx.mem, CL_FALSE, 0, bytes, xstg, 0, NULL, &xwrev);
	} else {
		err = clEnqueueWriteBuffer(gpuq, devx.mem, CL_TRUE, 0, bytes, x, 0, NULL, NULL);
	}
	pthread_mutex_unlock(&gpulock);
	if(err != CL_SUCCESS) gpuwarn("gpuxupload", err);
}

static void
gpuplelayerrun(int *sessids, int *ntoks, int nbatch, int layer, float *pleemb, int verify)
{
	GpuSession *gs;
	GpuModelCfg *m = &gpumodel;
	GpuLayerCfg *lc = &gpulayers[layer];
	int edim = m->pleembeddim, dim = m->dmodel, hcdim = m->hccount * dim;
	int nsbe = (edim + 127) >> 7;
	int K = m->pleconvk, D = m->plengram;
	int b, tot = 0, tokoff;
	size_t embbytes, valbytes;
	cl_int err;

	for(b = 0; b < nbatch; b++)
		tot += (ntoks != NULL) ? ntoks[b] : 1;
	embbytes = (size_t)tot * (size_t)edim * sizeof(float);
	valbytes = (size_t)tot * (size_t)dim * sizeof(float);

	assert((K - 1) * D <= 16);
	pthread_mutex_lock(&gpulock);

	enum { PLESUB = 8192 };
	int useplesub = (nbatch == 1 && !verify && tot > PLESUB);
	int wtot = useplesub ? PLESUB : tot;
	size_t whcbytes = (size_t)wtot * (size_t)hcdim * sizeof(float);

	devbufensure(&devxb, embbytes > valbytes ? embbytes : valbytes, CL_MEM_READ_WRITE);
	devbufensure(&scratchx, (size_t)tot * (size_t)nsbe * V3XACTSZ, CL_MEM_READ_WRITE);
	arenaensure(2 * arenaalignup(whcbytes));
	arenasub(&devhcgate, 0, whcbytes);
	arenasub(&devhcnorm, arenaalignup(whcbytes), whcbytes);

	{
		/* Staging buffer per layer so clEnqueueWriteBuffer can be non-blocking without
		 * draining the previous layer's async Shared FFN + Hot MoE + MoE Commit. The write
		 * is async: it reads plestage[slot] after this call returns, so the next forward for
		 * the same slot waits on plestgewev[slot] before memcpy/realloc can mutate the
		 * buffer (else the DMA reads torn data, or realloc frees it mid-write). Same
		 * per-buffer event pattern as mtpwrev in gpumtpfcq4. */
		int slot = layer & 127;
		if(plestgewev[slot] != NULL){
			gpuwaitevent(&plestgewev[slot], "plestgewev wait", layer);
			clReleaseEvent(plestgewev[slot]);
			plestgewev[slot] = NULL;
		}
		plestageensure(slot, embbytes);
		if(plestagecap[slot] >= embbytes){
			memcpy(plestage[slot], pleemb, embbytes);
			err = clEnqueueWriteBuffer(gpuq, devxb.mem, CL_FALSE, 0, embbytes, plestage[slot], 0, NULL, &plestgewev[slot]);
		} else {
			err = clEnqueueWriteBuffer(gpuq, devxb.mem, CL_TRUE, 0, embbytes, pleemb, 0, NULL, NULL);
		}
	}
	if(err != CL_SUCCESS){
		pthread_mutex_unlock(&gpulock);
		gpuwarn("gpuplelayer write pleemb", err);
		return;
	}
	gpuprof.bucket = GPROFPLE;
	enqquantv3(scratchx.mem, devxb.mem, edim, tot);
	{
		int poff;
		cl_mem nkw = gpubuf(lc->plenormkey);
		cl_mem nqw = gpubuf(lc->plenormquery);
		cl_mem ncw = gpubuf(lc->plenormconv);
		cl_mem cwbuf = gpubuf(lc->pleconvw);
		for(poff = 0; poff < tot; poff += wtot){
			int ptot = useplesub ? ((tot - poff < PLESUB) ? (tot - poff) : PLESUB) : tot;
			cl_mem px = devx.mem, pxb = devxb.mem, psx = scratchx.mem;
			int pown = 0;
			if(useplesub){
				cl_int serr = CL_SUCCESS;
				size_t xrowb = (size_t)hcdim * sizeof(cl_ushort);
				size_t xbrowb = (size_t)dim * sizeof(float);
				size_t sxrowb = (size_t)nsbe * V3XACTSZ;
				cl_buffer_region rx = { (size_t)poff * xrowb, (size_t)ptot * xrowb };
				cl_buffer_region rxb = { (size_t)poff * xbrowb, (size_t)ptot * xbrowb };
				cl_buffer_region rsx = { (size_t)poff * sxrowb, (size_t)ptot * sxrowb };
				px = clCreateSubBuffer(devx.mem, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rx, &serr);
				if(serr != CL_SUCCESS) cldie("clCreateSubBuffer ple x", serr);
				pxb = clCreateSubBuffer(devxb.mem, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rxb, &serr);
				if(serr != CL_SUCCESS) cldie("clCreateSubBuffer ple xb", serr);
				psx = clCreateSubBuffer(scratchx.mem, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rsx, &serr);
				if(serr != CL_SUCCESS) cldie("clCreateSubBuffer ple sx", serr);
				pown = 1;
			}
			enqueuegemm_qkv(devhcgate.mem, hcdim, &gputensors[lc->plekey - 1],
				pxb, dim, &gputensors[lc->pleval - 1],
				buf_dummy, 0, NULL, psx, ptot);
			{
				size_t gsz[2] = { 256, (size_t)m->hccount * (size_t)ptot };
				size_t lsz[2] = { 256, 1 };
				ClArg a[] = {
					AMEM(devhcgate.mem), AMEM(px), AMEM(pxb),
					AMEM(nkw), AMEM(nqw), AMEM(ncw), AMEM(devhcnorm.mem),
					AINT(dim), AINT(m->hccount), AFLT(m->eps),
				};
				cllaunch(kplegatenorm, "plegatenorm", 2, gsz, lsz, a, 10, NULL);
			}
			{
				size_t gsz = ((size_t)hcdim + 255) & ~255UL;
				size_t lsz = 256;
				tokoff = 0;
				for(b = 0; b < nbatch; b++){
					int bntok = useplesub ? ptot : ((ntoks != NULL) ? ntoks[b] : 1);
					int bver = (nbatch > 1) ? (bntok > 1) : verify;
					int bslot = (nbatch > 1 && bver) ? b : 0;
					gs = &gpusessions[sessids[b] - 1];
					assert(gs->pleconv != NULL);
					assert(!bver || bntok - 1 <= MTP_MAX_DRAFT_GPU);
					if(bver && bslot > 0)
						ensurebakslot(gs, bslot);
					cl_mem cbak = (gs->has_bak && pleconvbak[bslot].mem != NULL) ? pleconvbak[bslot].mem : buf_dummy;
					int vflag = (bver && gs->has_bak && pleconvbak[bslot].mem != NULL) ? 1 : 0;
					ClArg a[] = {
						AMEM(px), AMEM(devhcnorm.mem), AMEM(devhcgate.mem),
						AMEM(gs->pleconv), AMEM(cwbuf), AMEM(cbak),
						AINT(hcdim), AINT(K), AINT(D), AINT(bntok), AINT(vflag), AINT(tokoff),
					};
					cllaunch(kpleconvadd, "pleconvadd", 1, &gsz, &lsz, a, 12, NULL);
					tokoff += bntok;
				}
			}
			if(pown){
				clReleaseMemObject(px);
				clReleaseMemObject(pxb);
				clReleaseMemObject(psx);
			}
		}
	}
	pthread_mutex_unlock(&gpulock);
}

void
gpuplelayer(int sessid, int layer, float *pleemb, int ntok, int verify)
{
	gpuplelayerrun(&sessid, &ntok, 1, layer, pleemb, verify);
}

void
gpuplelayerbatch(int *sessids, int *ntoks, int nbatch, int layer, float *pleemb)
{
	gpuplelayerrun(sessids, ntoks, nbatch, layer, pleemb, 0);
}

static int
isdftaplayer(int layer)
{
	int k;

	for(k = 0; k < gpudflash.ntargetlayers; k++){
		if(gpudflash.target_layer_ids[k] + 1 == layer)
			return k;
	}
	return -1;
}

static void
enqdftap(int layer, cl_mem srcxb, int ntok)
{
	int k = isdftaplayer(layer);
	int dim, ntaps;
	size_t gsz[2], lsz[2] = { 256, 1 };

	if(k < 0 || gpudflash.nlayers <= 0)
		return;
	dim = gpudflash.dmodel;
	ntaps = gpudflash.ntargetlayers;
	devbufensure(&devdftaps, (size_t)ntok * (size_t)ntaps * (size_t)dim * sizeof(float), CL_MEM_READ_WRITE);
	gsz[0] = ((size_t)dim + 255) & ~255UL;
	gsz[1] = (size_t)ntok;
	{
		ClArg a[] = { AMEM(devdftaps.mem), AMEM(srcxb), AINT(dim), AINT(ntaps), AINT(k), AINT(ntok) };
		cllaunch(k_df_tap_copy, "df_tap_copy", 2, gsz, lsz, a, 6, NULL);
	}
}

static void
gpugdnlayerrun(int *sessids, int *ntoks, int nbatch, int layer, int lidx, int verify, float *xbout, void *xbq8out, int xbq8stride, float *logitsout)
{
	GpuSession *gs;
	GpuModelCfg *m = &gpumodel;
	GpuLayerCfg *lc = &gpulayers[layer];
	int nsbd = (m->dmodel + 127) >> 7;
	int nsbv = (m->valdim + 127) >> 7;
	int b, tot = 0, tokoff;

	for(b = 0; b < nbatch; b++)
		tot += (ntoks != NULL) ? ntoks[b] : 1;

	pthread_mutex_lock(&gpulock);

	enum { GDNBATCH = 8192 };
	int usegdnb = (nbatch == 1 && !verify && tot > GDNBATCH && m->dk == 128 && m->dv == 128 && (m->convdim & 3) == 0 && (m->K - 1) >= 0);
	int wtot = usegdnb ? GDNBATCH : tot;
	int goff;

	devbufensure(&devxb, (size_t)tot * (size_t)m->dmodel * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&scratchx, (size_t)tot * (size_t)nsbd * V3XACTSZ, CL_MEM_READ_WRITE);
	devbufensure(&devga, (size_t)wtot * (size_t)m->nvheads * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devgb, (size_t)wtot * (size_t)m->nvheads * sizeof(float), CL_MEM_READ_WRITE);

	gpuprof.bucket = GPROFGDNNORM;
	if(m->hccount > 0)
		enqhcread(devxb.mem, scratchx.mem, devx.mem, lc->attnhcnorm, lc->attnhcdown, lc->attnhcup, lc->attnhcinj, tot, 1, 1);
	else
		enqrmsnorm(devxb.mem, scratchx.mem, devx.mem, lc->rmsatt, m->dmodel, m->eps, tot, 1, 1);
	enqdftap(layer, devxb.mem, tot);

	{
		size_t o1sz = (size_t)wtot * (size_t)m->convdim * sizeof(float);
		size_t o2sz = (size_t)wtot * (size_t)m->valdim * sizeof(float);
		size_t o3sz = (size_t)wtot * (size_t)m->dmodel * sizeof(float);
		size_t gysz = (size_t)wtot * (size_t)m->valdim * sizeof(cl_ushort);
		size_t yq8sz = (size_t)wtot * (size_t)nsbv * V3XACTSZ;
		size_t csz = 0, hvsz = 0, qksz = 0, glsz = 0;
		size_t oo2 = 0;
		size_t oconv = arenaalignup(o2sz);
		size_t ostage, omid, oend, oout;
		if(nbatch == 1 && !verify && wtot > 16 && m->dk == 128 && m->dv == 128){
			enum { GDNSUBCHUNK = 4096 };
			int wsub = (wtot < GDNSUBCHUNK) ? wtot : GDNSUBCHUNK;
			if((m->convdim & 3) == 0 && (m->K - 1) >= 0 && wtot >= (m->K - 1))
				csz = arenaalignup((size_t)wtot * (size_t)m->convdim * sizeof(cl_ushort));
			{
				int nchunks = (wsub + 63) >> 6;
				hvsz = arenaalignup((size_t)m->nvheads * (size_t)(nchunks * 64) * 128UL * sizeof(float));
				qksz = arenaalignup((size_t)m->nvheads * (size_t)nchunks * 4096UL * sizeof(float));
				glsz = arenaalignup((size_t)m->nvheads * (size_t)nchunks * sizeof(float));
			}
		}
		/* Lifetime stages inside GDN:
		 *  1. inproj/conv1d: o2 (z) | devgdnconv (dst) | o1 (src)
		 *  2. chunk_prep:    o2 (z) | devgdnconv (src) | devgdnw..glast (dst, over dead o1)
		 *  3. chunk_state:   o2 (z) | devgy (dst, over dead devgdnconv) | devgdnw..glast (src)
		 *  4. gnorm/outproj: o2 (z) | devgy (src) | devyq8 + o3 (dst, over dead devgdn*) */
		omid = (csz > arenaalignup(gysz)) ? csz : arenaalignup(gysz);
		ostage = oconv + omid;
		oend = arenaalignup(o1sz);
		if(4 * hvsz + qksz + glsz > oend)
			oend = 4 * hvsz + qksz + glsz;
		oout = arenaalignup(yq8sz) + arenaalignup(o3sz);
		if(oout > oend)
			oend = oout;
		arenaensure(ostage + oend);
		arenasub(&scratcho2, oo2, o2sz);
		arenasub(&scratcho1, ostage, o1sz);
		arenasub(&devgy, oconv, gysz);
		arenasub(&devyq8, ostage, yq8sz);
		arenasub(&scratcho3, ostage + arenaalignup(yq8sz), o3sz);
	}

	for(goff = 0; goff < tot; goff += wtot){
		int gtot = usegdnb ? ((tot - goff < GDNBATCH) ? (tot - goff) : GDNBATCH) : tot;
		cl_mem gx = devx.mem, gxb = devxb.mem, gsx = scratchx.mem, ginj = devhcinj.mem;
		int gown = 0;
		if(usegdnb){
			cl_int serr = CL_SUCCESS;
			size_t xrowb = (m->hccount > 0) ? (size_t)m->dmodel * (size_t)m->hccount * sizeof(cl_ushort) : (size_t)m->dmodel * sizeof(float);
			size_t xbrowb = (size_t)m->dmodel * sizeof(float);
			size_t sxrowb = (size_t)nsbd * V3XACTSZ;
			cl_buffer_region rx = { (size_t)goff * xrowb, (size_t)gtot * xrowb };
			cl_buffer_region rxb = { (size_t)goff * xbrowb, (size_t)gtot * xbrowb };
			cl_buffer_region rsx = { (size_t)goff * sxrowb, (size_t)gtot * sxrowb };
			gx = clCreateSubBuffer(devx.mem, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rx, &serr);
			if(serr != CL_SUCCESS) cldie("clCreateSubBuffer gdnb x", serr);
			gxb = clCreateSubBuffer(devxb.mem, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rxb, &serr);
			if(serr != CL_SUCCESS) cldie("clCreateSubBuffer gdnb xb", serr);
			gsx = clCreateSubBuffer(scratchx.mem, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rsx, &serr);
			if(serr != CL_SUCCESS) cldie("clCreateSubBuffer gdnb sx", serr);
			if(m->hccount > 0){
				size_t irowb = (size_t)m->hccount * sizeof(float);
				cl_buffer_region rinj = { (size_t)goff * irowb, (size_t)gtot * irowb };
				ginj = clCreateSubBuffer(devhcinj.mem, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rinj, &serr);
				if(serr != CL_SUCCESS) cldie("clCreateSubBuffer gdnb inj", serr);
			}
			gown = 1;
		}

		gpuprof.bucket = GPROFGDNINPROJ;
		enqueuegemm_qkv(scratcho1.mem, m->convdim, &gputensors[lc->qkv - 1],
			scratcho2.mem, m->valdim, &gputensors[lc->z - 1],
			buf_dummy, 0, NULL, gsx, gtot);
		enqgemvab(devga.mem, devgb.mem, lc->a, lc->b, gxb, m->nvheads, m->dmodel, gtot);

		cl_mem qkvbuf = scratcho1.mem;
		gpuprof.bucket = GPROFGDNCONV;
		{
			cl_mem cwbuf = gpubuf(lc->convw);
			size_t convbytes = (size_t)gtot * (size_t)m->convdim * sizeof(cl_ushort);
			int km1 = m->K - 1;
			if(nbatch == 1 && !verify && gtot > 16 && m->dk == 128 && m->dv == 128 && (m->convdim & 3) == 0 && km1 >= 0 && gtot >= km1){
				size_t gsz[2] = { ((size_t)(m->convdim >> 2) + 255) & ~255UL, (size_t)gtot };
				size_t lsz[2] = { 256UL, 1UL };
				gs = &gpusessions[sessids[0] - 1];
				arenasub(&devgdnconv, arenaalignup((size_t)wtot * (size_t)m->valdim * sizeof(float)), convbytes);
				{
					ClArg a[] = {
						AMEM(devgdnconv.mem), AMEM(scratcho1.mem), AMEM(gs->gdn_conv), AMEM(cwbuf),
						AINT(lidx), AINT(m->convdim), AINT(m->K), AINT(gtot),
					};
					gpuprof.nextbytes = (unsigned long long)gtot * (unsigned long long)m->convdim * 6ULL + (unsigned long long)m->K * (unsigned long long)m->convdim * 4ULL;
					cllaunch(k_gdn_conv1d_par, "gdn_conv1d_par", 2, gsz, lsz, a, 8, NULL);
				}
				if(km1 > 0){
					cl_int err = clEnqueueCopyBuffer(gpuq, scratcho1.mem, gs->gdn_conv,
						(size_t)(gtot - km1) * (size_t)m->convdim * sizeof(float),
						(size_t)lidx * (size_t)km1 * (size_t)m->convdim * sizeof(float),
						(size_t)km1 * (size_t)m->convdim * sizeof(float), 0, NULL, NULL);
					if(err != CL_SUCCESS)
						gpuwarn("gdn_conv1d_par save state", err);
				}
				qkvbuf = devgdnconv.mem;
			} else {
				size_t gsz = ((size_t)m->convdim + 255) & ~255UL;
				size_t lsz = 256;
				tokoff = 0;
				for(b = 0; b < nbatch; b++){
					int bntok = (ntoks != NULL) ? ntoks[b] : 1;
					int bver = (nbatch > 1) ? (bntok > 1) : (verify && bntok > 1);
					int bslot = (nbatch > 1 && bver) ? b : 0;
					gs = &gpusessions[sessids[b] - 1];
					assert(!bver || bntok - 1 <= MTP_MAX_DRAFT_GPU);
					if(bver)
						ensurebakslot(gs, bslot);
					cl_mem cbak = (gs->has_bak && gdnconvbak[bslot].mem != NULL) ? gdnconvbak[bslot].mem : buf_dummy;
					int vflag = (bver && gs->has_bak && gdnconvbak[bslot].mem != NULL) ? 1 : 0;
					ClArg a[] = {
						AMEM(scratcho1.mem), AMEM(gs->gdn_conv), AMEM(cwbuf), AMEM(cbak),
						AINT(lidx), AINT(gs->nlinear), AINT(m->convdim), AINT(m->K), AINT(bntok), AINT(vflag), AINT(tokoff),
					};
					cllaunch(k_gdn_conv1d, "gdn_conv1d", 1, &gsz, &lsz, a, 11, NULL);
					tokoff += bntok;
				}
			}
		}

		assert(m->dk <= 128 && (m->dk & 15) == 0);
		gpuprof.bucket = GPROFGDNREC;
		{
			cl_mem dtbuf = gpubuf(lc->dtbias);
			cl_mem albuf = gpubuf(lc->alog);
			cl_mem lnbuf = gpubuf(lc->linnorm);
			if(nbatch == 1 && gtot > 16 && !verify && m->dk == 128 && m->dv == 128){
				enum { GDNSUBCHUNK = 4096 };
				int wsub = (gtot < GDNSUBCHUNK) ? gtot : GDNSUBCHUNK;
				int wnchunks = (wsub + 63) >> 6;
				size_t hvsz = (size_t)m->nvheads * (size_t)(wnchunks * 64) * 128UL * sizeof(float);
				size_t qksz = (size_t)m->nvheads * (size_t)wnchunks * 4096UL * sizeof(float);
				size_t glsz = (size_t)m->nvheads * (size_t)wnchunks * sizeof(float);
				size_t plsz[2] = { 256UL, 1UL };
				size_t sgsz[2] = { 16UL, (size_t)(32 * m->nvheads) };
				size_t slsz[2] = { 16UL, 8UL };
				int off;

				/* devgy aliases devgdnconv at off=0; both are BF16 and valdim <= convdim keeps
				 * gy[off..off+sub] strictly behind conv[off+sub..] on every sub-chunk iteration. */
				assert((size_t)m->valdim <= (size_t)m->convdim);
				assert(qkvbuf == devgdnconv.mem);
				gs = &gpusessions[sessids[0] - 1];
				{
					size_t o2a = arenaalignup((size_t)wtot * (size_t)m->valdim * sizeof(float));
					size_t gya = arenaalignup((size_t)wtot * (size_t)m->valdim * sizeof(cl_ushort));
					size_t csz = ((m->convdim & 3) == 0 && (m->K - 1) >= 0 && wtot >= (m->K - 1))
						? arenaalignup((size_t)wtot * (size_t)m->convdim * sizeof(cl_ushort)) : 0;
					size_t o = o2a + ((csz > gya) ? csz : gya);
					size_t ahv = arenaalignup(hvsz), aqk = arenaalignup(qksz);
					arenasub(&devgdnw, o, hvsz);
					arenasub(&devgdnu, o + ahv, hvsz);
					arenasub(&devgdnqdec, o + 2 * ahv, hvsz);
					arenasub(&devgdnkdec, o + 3 * ahv, hvsz);
					arenasub(&devgdnqk, o + 4 * ahv, qksz);
					arenasub(&devgdnglast, o + 4 * ahv + aqk, glsz);
				}
				for(off = 0; off < gtot; off += GDNSUBCHUNK){
					int subtot = (gtot - off < GDNSUBCHUNK) ? (gtot - off) : GDNSUBCHUNK;
					int nchunks = (subtot + 63) >> 6;
					size_t subhv = (size_t)m->nvheads * (size_t)subtot * 128UL * sizeof(float);
					size_t subqk = (size_t)m->nvheads * (size_t)nchunks * 4096UL * sizeof(float);
					size_t pgsz[2] = { 256UL, (size_t)m->nvheads * (size_t)nchunks };
					cl_mem sqkv = qkvbuf, sga = devga.mem, sgb = devgb.mem, sgy = devgy.mem;
					int owned = 0;

					if(gtot > GDNSUBCHUNK){
						cl_int serr = CL_SUCCESS;
						cl_mem qpar = devgdnconv.parent;
						size_t qbase = devgdnconv.off;
						cl_buffer_region rq = { qbase + (size_t)off * (size_t)m->convdim * sizeof(cl_ushort), (size_t)subtot * (size_t)m->convdim * sizeof(cl_ushort) };
						cl_buffer_region rab = { (size_t)off * (size_t)m->nvheads * sizeof(float), (size_t)subtot * (size_t)m->nvheads * sizeof(float) };
						cl_buffer_region ry = { devgy.off + (size_t)off * (size_t)m->valdim * sizeof(cl_ushort), (size_t)subtot * (size_t)m->valdim * sizeof(cl_ushort) };
						sqkv = clCreateSubBuffer(qpar, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rq, &serr);
						if(serr != CL_SUCCESS) cldie("clCreateSubBuffer gdn qkv", serr);
						sga = clCreateSubBuffer(devga.mem, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rab, &serr);
						if(serr != CL_SUCCESS) cldie("clCreateSubBuffer gdn ga", serr);
						sgb = clCreateSubBuffer(devgb.mem, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rab, &serr);
						if(serr != CL_SUCCESS) cldie("clCreateSubBuffer gdn gb", serr);
						sgy = clCreateSubBuffer(devgy.parent, CL_MEM_WRITE_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &ry, &serr);
						if(serr != CL_SUCCESS) cldie("clCreateSubBuffer gdn gy", serr);
						owned = 1;
					}
					gpuprof.bucket = GPROFGDNREC;
					{
						ClArg pa[] = {
							AMEM(devgdnw.mem), AMEM(devgdnu.mem), AMEM(devgdnqdec.mem), AMEM(devgdnkdec.mem),
							AMEM(devgdnqk.mem), AMEM(devgdnglast.mem),
							AMEM(sqkv), AMEM(sga), AMEM(sgb), AMEM(dtbuf), AMEM(albuf),
							AINT(m->convdim), AINT(m->valdim), AINT(m->nvheads), AINT(subtot), AINT(nchunks),
						};
						gpuprof.nextbytes = (unsigned long long)subtot * (unsigned long long)m->convdim * 2ULL + 4ULL * subhv + subqk;
						cllaunch(k_gdn_chunk_prep, "gdn_chunk_prep", 2, pgsz, plsz, pa, 16, NULL);
					}
					gpuprof.bucket = GPROFGDNSTATE;
					{
						ClArg sa[] = {
							AMEM(gs->gdn_state), AMEM(sgy),
							AMEM(devgdnw.mem), AMEM(devgdnu.mem), AMEM(devgdnqdec.mem), AMEM(devgdnkdec.mem),
							AMEM(devgdnqk.mem), AMEM(devgdnglast.mem),
							AINT(lidx), AINT(gs->nlinear), AINT(m->valdim), AINT(m->nvheads), AINT(subtot), AINT(nchunks),
						};
						gpuprof.nextbytes = 2ULL * (unsigned long long)m->nvheads * 16384ULL * 4ULL + 4ULL * subhv + subqk + (unsigned long long)subtot * (unsigned long long)m->valdim * 2ULL;
						cllaunch(k_gdn_chunk_state, "gdn_chunk_state", 2, sgsz, slsz, sa, 14, NULL);
					}
					if(owned){
						clReleaseMemObject(sqkv);
						clReleaseMemObject(sga);
						clReleaseMemObject(sgb);
						clReleaseMemObject(sgy);
					}
				}
			} else {
				size_t gsz[2] = { (size_t)((m->dv + 15) >> 4) * 16, (size_t)m->nvheads * 8 };
				size_t lsz[2] = { 16, 8 };
				tokoff = 0;
				for(b = 0; b < nbatch; b++){
					int bntok = (ntoks != NULL) ? ntoks[b] : 1;
					int bver = (nbatch > 1) ? (bntok > 1) : (verify && bntok > 1);
					int bslot = (nbatch > 1 && bver) ? b : 0;
					gs = &gpusessions[sessids[b] - 1];
					if(bver)
						ensurebakslot(gs, bslot);
					cl_mem kbak = (gs->has_bak && gdnkbak[bslot].mem != NULL) ? gdnkbak[bslot].mem : buf_dummy;
					cl_mem delbak = (gs->has_bak && gdndeltabak[bslot].mem != NULL) ? gdndeltabak[bslot].mem : buf_dummy;
					cl_mem decbak = (gs->has_bak && gdndecaybak[bslot].mem != NULL) ? gdndecaybak[bslot].mem : buf_dummy;
					int vflag = (bver && gs->has_bak && gdnkbak[bslot].mem != NULL) ? 1 : 0;
					ClArg a[] = {
						AMEM(gs->gdn_state), AMEM(kbak), AMEM(delbak), AMEM(decbak),
						AMEM(scratcho1.mem), AMEM(devga.mem), AMEM(devgb.mem),
						AMEM(dtbuf), AMEM(albuf), AMEM(devgy.mem),
						AINT(lidx), AINT(gs->nlinear), AINT(m->convdim), AINT(m->valdim),
						AINT(m->nvheads), AINT(m->dk), AINT(m->dv), AINT(bntok), AINT(vflag), AINT(tokoff),
					};
					cllaunch(k_gdn_rec_panel, "gdn_rec_panel", 2, gsz, lsz, a, 20, NULL);
					tokoff += bntok;
				}
			}

			gpuprof.bucket = GPROFGDNGNORM;
			{
				size_t nhpad = ((size_t)m->nvheads + 7UL) & ~7UL;
				size_t ngsz[3] = { 32, nhpad, (size_t)gtot };
				size_t nlsz[3] = { 32, 8, 1 };
				ClArg na[] = { AMEM(devyq8.mem), AMEM(devgy.mem), AMEM(scratcho2.mem), AMEM(lnbuf), AINT(m->valdim), AINT(m->nvheads), AFLT(m->eps), AINT(m->gdnsigmoid) };
				gpuprof.nextbytes = (unsigned long long)gtot * ((unsigned long long)m->valdim * 6ULL + (unsigned long long)m->nvheads * V3XACTSZ) + 512ULL;
				cllaunch(k_gdn_gated_norm_quant, "gdn_gated_norm_quant", 3, ngsz, nlsz, na, 8, NULL);
			}
		}

		gpuprof.bucket = GPROFGDNOUTPROJ;
		if(m->hccount > 0)
			enqgemmhcinj(gx, scratcho3.mem, &gputensors[lc->outproj - 1], devyq8.mem, ginj, m->dmodel, m->hccount, gtot);
		else
			enqueuegemm_ex(gx, m->dmodel, &gputensors[lc->outproj - 1], devyq8.mem, gtot, 0, m->dmodel, 1);

		if(gown){
			clReleaseMemObject(gx);
			clReleaseMemObject(gxb);
			clReleaseMemObject(gsx);
			if(m->hccount > 0)
				clReleaseMemObject(ginj);
		}
	}

	finishffnprep(lc, tot, xbout, xbq8out, xbq8stride, logitsout);
}

void
gpugdnlayer(int sessid, int layer, int lidx, int ntok, int verify, float *xbout, void *xbq8out, int xbq8stride, float *logitsout)
{
	gpugdnlayerrun(&sessid, &ntok, 1, layer, lidx, verify, xbout, xbq8out, xbq8stride, logitsout);
}

void
gpugdnlayerbatch(int *sessids, int *ntoks, int nbatch, int layer, int lidx, float *xbout, void *xbq8out, int xbq8stride, float *logitsout)
{
	gpugdnlayerrun(sessids, ntoks, nbatch, layer, lidx, 0, xbout, xbq8out, xbq8stride, logitsout);
}

static void
gpuattnlayerrun(int *sessids, int *startpos, int *ntoks, int nbatch, int layer, int fidx, int ismtp, int verify, float *xbout, void *xbq8out, int xbq8stride, float *logitsout)
{
	GpuSession *gs;
	GpuModelCfg *m = &gpumodel;
	GpuLayerCfg *lc = ismtp ? &gpumtplayers[layer] : &gpulayers[layer];
	int qdim = m->nheads * m->dhead;
	int qindim = m->attngate ? 2 * qdim : qdim;
	int kvdim = m->nkvheads * m->dhead;
	int nsbd = (m->dmodel + 127) >> 7;
	int nsbq = (qdim + 127) >> 7;
	int hasidx = (m->idxnheads > 0 && lc->idxqk > 0);
	int baseflags = (lc->qnorm > 0 ? 1 : 0) | (lc->knorm > 0 ? 2 : 0) |
		(lc->bq > 0 ? 4 : 0) | (lc->bk > 0 ? 8 : 0) | (lc->bv > 0 ? 16 : 0);
	int b, tot = 0, tokoff;

	for(b = 0; b < nbatch; b++)
		tot += (ntoks != NULL) ? ntoks[b] : 1;

	pthread_mutex_lock(&gpulock);
	for(b = 0; b < nbatch; b++){
		int bntok = (ntoks != NULL) ? ntoks[b] : 1;
		gs = &gpusessions[sessids[b] - 1];
		if(gpusessionensurecap(sessids[b], gs, startpos[b] + bntok) < 0){
			pthread_mutex_unlock(&gpulock);
			return;
		}
	}

	devbufensure(&devxb, (size_t)tot * (size_t)m->dmodel * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&scratchx, (size_t)tot * (size_t)nsbd * V3XACTSZ, CL_MEM_READ_WRITE);

	gpuprof.bucket = GPROFATTNNORM;
	{
		int wantf32 = (!ismtp && isdftaplayer(layer) >= 0) ? 1 : 0;
		if(m->hccount > 0)
			enqhcread(devxb.mem, scratchx.mem, devx.mem, lc->attnhcnorm, lc->attnhcdown, lc->attnhcup, lc->attnhcinj, tot, wantf32, 1);
		else
			enqrmsnorm(devxb.mem, scratchx.mem, devx.mem, lc->rmsatt, m->dmodel, m->eps, tot, wantf32, 1);
		if(wantf32)
			enqdftap(layer, devxb.mem, tot);
	}

	{
		enum { ATTNBATCH = 8192 };
		int useattnb = (nbatch == 1 && !verify && tot > ATTNBATCH);
		int wtot = useattnb ? ATTNBATCH : tot;
		int aoff, usekvlayer = 0, kvlayercap = 0;

		if(nbatch == 1 && !verify && !ismtp && hasidx && tot >= 256){
			gs = &gpusessions[sessids[0] - 1];
			if(!gs->kvresident && gs->kvprec != KVBF16){
				int needcap = startpos[0] + tot;
				size_t kbytes = (size_t)m->nkvheads * (size_t)needcap * gs->krowb;
				size_t vbytes = (size_t)m->nkvheads * (size_t)needcap * gs->vrowb;
				size_t kadd = (kbytes > devklayer.cap) ? kbytes : 0;
				size_t vadd = (vbytes > devvlayer.cap) ? vbytes : 0;
				if(gpuvramused() + (long long)(kadd + vadd) <= gpuvramlimit()){
					int h;
					cl_int uerr = CL_SUCCESS;
					devbufensure(&devklayer, kbytes, CL_MEM_READ_WRITE);
					devbufensure(&devvlayer, vbytes, CL_MEM_READ_WRITE);
					if(startpos[0] > 0){
						size_t kstr = (size_t)gs->capseq * gs->krowb, vstr = (size_t)gs->capseq * gs->vrowb;
						size_t kpre = (size_t)startpos[0] * gs->krowb, vpre = (size_t)startpos[0] * gs->vrowb;
						for(h = 0; h < m->nkvheads; h++){
							size_t sl = (size_t)fidx * (size_t)m->nkvheads + (size_t)h;
							uerr |= clEnqueueWriteBuffer(gpuq, devklayer.mem, CL_FALSE,
								(size_t)h * (size_t)needcap * gs->krowb, kpre,
								gs->hostkcache + sl * kstr, 0, NULL, NULL);
							uerr |= clEnqueueWriteBuffer(gpuq, devvlayer.mem, CL_FALSE,
								(size_t)h * (size_t)needcap * gs->vrowb, vpre,
								gs->hostvcache + sl * vstr, 0, NULL, NULL);
						}
					}
					if(uerr == CL_SUCCESS){
						usekvlayer = 1;
						kvlayercap = needcap;
					} else {
						gpuwarn("kvlayer preload", uerr);
					}
				}
			}
		}

		{
			size_t o1sz = (size_t)wtot * (size_t)qindim * sizeof(float);
			size_t o2sz = (size_t)wtot * (size_t)kvdim * sizeof(float);
			size_t o3sz = o2sz;
			size_t qsz = (size_t)wtot * (size_t)qdim * sizeof(float);
			size_t gysz = qsz;
			size_t yq8sz = (size_t)wtot * (size_t)nsbq * V3XACTSZ;
			size_t idxsz = hasidx ? (size_t)wtot * (size_t)((m->idxnheads + m->idxkvheads) * m->idxheaddim) * sizeof(float) : 0;
			size_t oo1 = 0, oo2 = arenaalignup(o1sz), oo3 = oo2 + arenaalignup(o2sz);
			size_t oq = oo3 + arenaalignup(o3sz), ogy = oq + arenaalignup(qsz), oyq8 = ogy + arenaalignup(gysz), oidx = oyq8 + arenaalignup(yq8sz);
			arenaensure(oidx + (hasidx ? arenaalignup(idxsz) : 0));
			arenasub(&scratcho1, oo1, o1sz);
			arenasub(&scratcho2, oo2, o2sz);
			arenasub(&scratcho3, oo3, o3sz);
			arenasub(&devq, oq, qsz);
			arenasub(&devgy, ogy, gysz);
			arenasub(&devyq8, oyq8, yq8sz);
			if(hasidx)
				arenasub(&devidxqk, oidx, idxsz);
		}

		for(aoff = 0; aoff < tot; aoff += wtot){
			int atot = useattnb ? ((tot - aoff < ATTNBATCH) ? (tot - aoff) : ATTNBATCH) : tot;
			cl_mem ax = devx.mem, axb = devxb.mem, asx = scratchx.mem, ainj = devhcinj.mem;
			int aown = 0;
			if(useattnb){
				cl_int serr = CL_SUCCESS;
				size_t xrowb = (m->hccount > 0) ? (size_t)m->dmodel * (size_t)m->hccount * sizeof(cl_ushort) : (size_t)m->dmodel * sizeof(float);
				size_t xbrowb = (size_t)m->dmodel * sizeof(float);
				size_t sxrowb = (size_t)nsbd * V3XACTSZ;
				cl_buffer_region rx = { (size_t)aoff * xrowb, (size_t)atot * xrowb };
				cl_buffer_region rxb = { (size_t)aoff * xbrowb, (size_t)atot * xbrowb };
				cl_buffer_region rsx = { (size_t)aoff * sxrowb, (size_t)atot * sxrowb };
				ax = clCreateSubBuffer(devx.mem, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rx, &serr);
				if(serr != CL_SUCCESS) cldie("clCreateSubBuffer attnb x", serr);
				axb = clCreateSubBuffer(devxb.mem, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rxb, &serr);
				if(serr != CL_SUCCESS) cldie("clCreateSubBuffer attnb xb", serr);
				asx = clCreateSubBuffer(scratchx.mem, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rsx, &serr);
				if(serr != CL_SUCCESS) cldie("clCreateSubBuffer attnb sx", serr);
				if(m->hccount > 0){
					size_t irowb = (size_t)m->hccount * sizeof(float);
					cl_buffer_region rinj = { (size_t)aoff * irowb, (size_t)atot * irowb };
					ainj = clCreateSubBuffer(devhcinj.mem, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &rinj, &serr);
					if(serr != CL_SUCCESS) cldie("clCreateSubBuffer attnb inj", serr);
				}
				aown = 1;
			}

			gpuprof.bucket = GPROFATTNNORM;
			/* QKV projection */
			gpuprof.bucket = GPROFATTNQKV;
			enqueuegemm_qkv(scratcho1.mem, qindim, &gputensors[lc->wq - 1],
				scratcho2.mem, kvdim, &gputensors[lc->wk - 1],
				scratcho3.mem, kvdim, &gputensors[lc->wv - 1], asx, atot);

			if(hasidx){
				gpuprof.bucket = GPROFATTNQSA;
				int idxqkdim = (m->idxnheads + m->idxkvheads) * m->idxheaddim;
				cl_mem qnbuf = gpubuf(lc->idxqnorm), knbuf = gpubuf(lc->idxknorm);
				cl_mem rcbuf = gpubuf(m->ropecos), rsbuf = gpubuf(m->ropesin);
				size_t qlsz[2] = { (size_t)m->idxheaddim, 1 };
				size_t kgsz = (size_t)m->idxheaddim;

				enqueuegemm(devidxqk.mem, idxqkdim, &gputensors[lc->idxqk - 1], asx, atot, 0, idxqkdim);
				tokoff = 0;
				for(b = 0; b < nbatch; b++){
					int bntok = useattnb ? atot : ((ntoks != NULL) ? ntoks[b] : 1);
					int bver = (nbatch > 1) ? (bntok > 1) : verify;
					int bslot = (nbatch > 1 && bver) ? b : 0;
					int sp = startpos[b] + (useattnb ? aoff : 0);
					size_t qgsz[2] = { (size_t)m->idxnheads * (size_t)m->idxheaddim, (size_t)bntok };
					gs = &gpusessions[sessids[b] - 1];
					if(bver && bslot > 0)
						ensurebakslot(gs, bslot);
					int maxblks = gs->capseq / m->idxcompress;
					cl_mem ikraw = ismtp ? gs->mtpidxkraw : gs->idxkraw;
					cl_mem ikblk = ismtp ? gs->mtpidxkblk : gs->idxkblk;
					cl_mem ikbak = (!ismtp && gs->has_bak && idxkrawbak[bslot].mem != NULL) ? idxkrawbak[bslot].mem : buf_dummy;
					int vflag = (!ismtp && bver && gs->has_bak && idxkrawbak[bslot].mem != NULL) ? 1 : 0;

					assert(!vflag || bntok - 1 <= MTP_MAX_DRAFT_GPU);
					{
						ClArg qa[] = {
							AMEM(devidxqk.mem), AMEM(qnbuf), AMEM(rcbuf), AMEM(rsbuf),
							AINT(m->idxnheads), AINT(idxqkdim), AINT(m->idxheaddim),
							AINT(m->ropedim), AFLT(m->eps), AINT(sp), AINT(tokoff),
						};
						cllaunch(kqsaqnormrope, "qsaqnormrope", 2, qgsz, qlsz, qa, 11, NULL);
					}
					{
						int comp = m->idxcompress;
						int b0 = sp / comp;
						int endpos = sp + bntok;
						int bfull = endpos / comp;
						int nblk_done = bfull - b0;
						if(!vflag && bntok > comp && nblk_done > 0){
							size_t pgsz[2] = { (size_t)m->idxheaddim, (size_t)nblk_done };
							size_t plsz[2] = { (size_t)m->idxheaddim, 1UL };
							int ttail = bfull * comp - sp;
							int ntail = endpos - bfull * comp;
							ClArg pa[] = {
								AMEM(devidxqk.mem), AMEM(knbuf), AMEM(rcbuf), AMEM(rsbuf),
								AMEM(ikraw), AMEM(ikblk),
								AINT(fidx), AINT(m->idxnheads), AINT(idxqkdim),
								AINT(m->idxheaddim), AINT(comp), AINT(maxblks),
								AINT(m->ropedim), AFLT(m->eps), AINT(sp), AINT(bntok), AINT(tokoff), AINT(b0),
							};
							gpuprof.nextbytes = (unsigned long long)bntok * ((unsigned long long)idxqkdim * 4ULL + (unsigned long long)m->idxheaddim * 2ULL);
							cllaunch(kqsakupdate_par, "qsakupdate_par", 2, pgsz, plsz, pa, 18, NULL);
							if(ntail > 0){
								int tsp = bfull * comp;
								int tto = tokoff + ttail;
								ClArg ka[] = {
									AMEM(devidxqk.mem), AMEM(knbuf), AMEM(rcbuf), AMEM(rsbuf),
									AMEM(ikraw), AMEM(ikblk), AMEM(ikbak),
									AINT(fidx), AINT(gs->nfull), AINT(m->idxnheads), AINT(idxqkdim),
									AINT(m->idxheaddim), AINT(comp), AINT(maxblks),
									AINT(m->ropedim), AFLT(m->eps), AINT(tsp), AINT(ntail), AINT(vflag), AINT(tto),
								};
								cllaunch(kqsakupdate, "qsakupdate", 1, &kgsz, &kgsz, ka, 20, NULL);
							}
						} else {
							ClArg ka[] = {
								AMEM(devidxqk.mem), AMEM(knbuf), AMEM(rcbuf), AMEM(rsbuf),
								AMEM(ikraw), AMEM(ikblk), AMEM(ikbak),
								AINT(fidx), AINT(gs->nfull), AINT(m->idxnheads), AINT(idxqkdim),
								AINT(m->idxheaddim), AINT(comp), AINT(maxblks),
								AINT(m->ropedim), AFLT(m->eps), AINT(sp), AINT(bntok), AINT(vflag), AINT(tokoff),
							};
							gpuprof.nextbytes = (unsigned long long)bntok * ((unsigned long long)idxqkdim * 4ULL + (unsigned long long)m->idxheaddim * 2ULL);
							cllaunch(kqsakupdate, "qsakupdate", 1, &kgsz, &kgsz, ka, 20, NULL);
						}
					}
					tokoff += bntok;
				}
			}

			gpuprof.bucket = GPROFATTNROPE;
			{
				cl_mem qnbuf = gpubuf(lc->qnorm), knbuf = gpubuf(lc->knorm);
				cl_mem bqbuf = gpubuf(lc->bq), bkbuf = gpubuf(lc->bk), bvbuf = gpubuf(lc->bv);
				cl_mem rcbuf = gpubuf(m->ropecos), rsbuf = gpubuf(m->ropesin);
				size_t lsz[2] = { (size_t)m->dhead, 1 };
				tokoff = 0;
				for(b = 0; b < nbatch; b++){
					int bntok = useattnb ? atot : ((ntoks != NULL) ? ntoks[b] : 1);
					int sp = startpos[b] + (useattnb ? aoff : 0);
					size_t gsz[2] = { (size_t)(m->nheads + m->nkvheads) * (size_t)m->dhead, (size_t)bntok };
					cl_mem kc, vc;
					int flags, wfi = fidx, wcap, usedirect = 0;
					gpuactivesid = sessids[b];
					gs = &gpusessions[sessids[b] - 1];
					flags = baseflags | (gs->kvprec == KVBF16 ? 32 : 0);
					if(usekvlayer){
						kc = devklayer.mem;
						vc = devvlayer.mem;
						wfi = 0;
						wcap = kvlayercap;
					} else if(!ismtp && !gs->kvresident){
						/* Once sparse scatter has touched kcache (kvcstep > 0), a rollback back
						 * below idxbudget cannot use dense direct reads on scrambled slots. */
						int dosparse = (hasidx && gs->kvprec != KVBF16 &&
							((sp + bntok) / m->idxcompress > m->idxbudget / m->idxcompress ||
							 gs->kvcstep > 0 || (sp + bntok) > KVCSLOTS * 4));
						usedirect = (!dosparse && (sp + bntok) <= KVCSLOTS * 4 && gs->kvcstep == 0);
						if(usedirect){
							kc = gs->kcache;
							vc = gs->vcache;
							wcap = KVCCAP;
						} else {
							size_t knb = (size_t)m->nkvheads * (size_t)atot * gs->krowb;
							size_t vnb = (size_t)m->nkvheads * (size_t)atot * gs->vrowb;
							kc = devbufensure(&devknew, knb, CL_MEM_READ_WRITE);
							vc = devbufensure(&devvnew, vnb, CL_MEM_READ_WRITE);
							wfi = 0;
							wcap = atot;
							flags |= 64;
						}
					} else {
						kc = ismtp ? gs->mtp_kcache : gs->kcache;
						vc = ismtp ? gs->mtp_vcache : gs->vcache;
						wcap = gs->capseq;
					}
					ClArg a[] = {
						AMEM(devq.mem), AMEM(scratcho1.mem), AMEM(scratcho2.mem), AMEM(scratcho3.mem),
						AMEM(kc), AMEM(vc), AMEM(qnbuf), AMEM(knbuf), AMEM(bqbuf), AMEM(bkbuf), AMEM(bvbuf),
						AMEM(rcbuf), AMEM(rsbuf), AINT(wfi), AINT(m->nheads), AINT(m->nkvheads),
						AINT(m->dhead), AINT(m->ropedim), AINT(wcap), AINT(m->attngate),
						AINT(flags), AFLT(m->eps), AINT(sp), AINT(tokoff),
					};
					gpuprof.nextbytes = (unsigned long long)bntok * ((unsigned long long)(m->nheads * 2 + m->nkvheads * 2) * (unsigned long long)m->dhead * 4ULL + (unsigned long long)m->nkvheads * (unsigned long long)m->dhead);
					cllaunch(k_attn_norm_rope_kv, "attn_norm_rope_kv", 2, gsz, lsz, a, 24, NULL);
					if(!usekvlayer && !ismtp && !gs->kvresident){
						int h;
						size_t kstr = (size_t)gs->capseq * gs->krowb, vstr = (size_t)gs->capseq * gs->vrowb;
						size_t kb = (size_t)bntok * gs->krowb, vb = (size_t)bntok * gs->vrowb;
						cl_int err = CL_SUCCESS;
						for(h = 0; h < m->nkvheads; h++){
							size_t sl = (size_t)fidx * (size_t)m->nkvheads + (size_t)h;
							size_t ksrc = usedirect ? ((sl * (size_t)KVCCAP + (size_t)sp) * gs->krowb)
								: (((size_t)h * (size_t)atot + (size_t)tokoff) * gs->krowb);
							size_t vsrc = usedirect ? ((sl * (size_t)KVCCAP + (size_t)sp) * gs->vrowb)
								: (((size_t)h * (size_t)atot + (size_t)tokoff) * gs->vrowb);
							err |= clEnqueueReadBuffer(gpuq, kc, CL_FALSE, ksrc, kb,
								gs->hostkcache + sl * kstr + (size_t)sp * gs->krowb, 0, NULL, NULL);
							err |= clEnqueueReadBuffer(gpuq, vc, CL_FALSE, vsrc, vb,
								gs->hostvcache + sl * vstr + (size_t)sp * gs->vrowb, 0, NULL, NULL);
						}
						if(err != CL_SUCCESS)
							gpuwarn("dramkv read new kv", err);
						kvcacheinval(gs, fidx, sp, bntok, m->idxcompress > 0 ? m->idxcompress : 4);
					}
					tokoff += bntok;
				}
			}

			gpuprof.bucket = GPROFATTNCORE;
			tokoff = 0;
			for(b = 0; b < nbatch; b++){
				int bntok = useattnb ? atot : ((ntoks != NULL) ? ntoks[b] : 1);
				int sp = startpos[b] + (useattnb ? aoff : 0);
				cl_mem kc, vc;
				int dosparse;
				gpuactivesid = sessids[b];
				gs = &gpusessions[sessids[b] - 1];
				kc = ismtp ? gs->mtp_kcache : gs->kcache;
				vc = ismtp ? gs->mtp_vcache : gs->vcache;
				dosparse = (hasidx && gs->kvprec != KVBF16 &&
					((sp + bntok) / m->idxcompress > m->idxbudget / m->idxcompress ||
					 (!ismtp && !gs->kvresident && (gs->kvcstep > 0 || (sp + bntok) > KVCSLOTS * 4))));
				if(usekvlayer){
					if(dosparse)
						attncoresparserun(devklayer.mem, devvlayer.mem, gs->idxkblk, 0, kvlayercap, sp, bntok, tokoff, gs->kvprec, NULL, NULL);
					else
						attncorerun(devklayer.mem, devvlayer.mem, 0, kvlayercap, sp, bntok, tokoff, gs->kvprec, NULL);
				} else if(dosparse)
					attncoresparserun(kc, vc, ismtp ? gs->mtpidxkblk : gs->idxkblk, fidx, gs->capseq, sp, bntok, tokoff, gs->kvprec, (!ismtp && !gs->kvresident) ? gs : NULL, NULL);
				else
					attncorerun(kc, vc, fidx, (!ismtp && !gs->kvresident) ? KVCCAP : gs->capseq, sp, bntok, tokoff, gs->kvprec, NULL);
				tokoff += bntok;
			}

			gpuprof.bucket = GPROFATTNWO;
			enqquantv3(devyq8.mem, devgy.mem, qdim, atot);
			if(m->hccount > 0)
				enqgemmhcinj(ax, axb, &gputensors[lc->wo - 1], devyq8.mem, ainj, m->dmodel, m->hccount, atot);
			else
				enqueuegemm_ex(ax, m->dmodel, &gputensors[lc->wo - 1], devyq8.mem, atot, 0, m->dmodel, 1);

			if(aown){
				clReleaseMemObject(ax);
				clReleaseMemObject(axb);
				clReleaseMemObject(asx);
				if(m->hccount > 0)
					clReleaseMemObject(ainj);
			}
		}
		if(usekvlayer){
			int h, sp0 = startpos[0];
			GpuSession *kgs = &gpusessions[sessids[0] - 1];
			size_t kstr = (size_t)kgs->capseq * kgs->krowb, vstr = (size_t)kgs->capseq * kgs->vrowb;
			size_t kb = (size_t)tot * kgs->krowb, vb = (size_t)tot * kgs->vrowb;
			size_t need = (size_t)m->nkvheads * (kb + vb);
			cl_int err = CL_SUCCESS;
			kvrdpindrain();
			kvrdpinensure(need);
			if(kvrdpin_ptr != NULL){
				/* Keep KV readback on gpuq: moving it to gpudmaq serialized it with
				 * pf_slab DMA on gpudmaq and stretched L07..L39 gaps 33.5 -> 41.8 ms.
				 * When pf_active, defer enqueueing until after pfdmawait(slotbuf) in
				 * gpumoepflayergpu so it cannot head-of-line block pfed on the BCS. */
				kvrdpin_gs = kgs;
				kvrdpin_fidx = fidx;
				kvrdpin_sp0 = sp0;
				kvrdpin_nkv = m->nkvheads;
				kvrdpin_kb = kb;
				kvrdpin_vb = vb;
				kvrdpin_layercap = kvlayercap;
				kvrdpin_pending = 1;
				if(!pf_active)
					kvrdpinflush();
			} else {
				for(h = 0; h < m->nkvheads; h++){
					size_t sl = (size_t)fidx * (size_t)m->nkvheads + (size_t)h;
					size_t ksrc = ((size_t)h * (size_t)kvlayercap + (size_t)sp0) * kgs->krowb;
					size_t vsrc = ((size_t)h * (size_t)kvlayercap + (size_t)sp0) * kgs->vrowb;
					err |= clEnqueueReadBuffer(gpuq, devklayer.mem, CL_FALSE, ksrc, kb,
						kgs->hostkcache + sl * kstr + (size_t)sp0 * kgs->krowb, 0, NULL, NULL);
					err |= clEnqueueReadBuffer(gpuq, devvlayer.mem, CL_FALSE, vsrc, vb,
						kgs->hostvcache + sl * vstr + (size_t)sp0 * kgs->vrowb, 0, NULL, NULL);
				}
			}
			if(err != CL_SUCCESS)
				gpuwarn("dramkv read kvlayer", err);
			kvcacheinval(kgs, fidx, sp0, tot, m->idxcompress > 0 ? m->idxcompress : 4);
		} else {
			kvrdpindrain();
		}
	}

	finishffnprep(lc, tot, xbout, xbq8out, xbq8stride, logitsout);
}

void
gpuattnlayer(int sessid, int layer, int fidx, int ismtp, int startpos, int ntok, int verify, float *xbout, void *xbq8out, int xbq8stride, float *logitsout)
{
	gpuattnlayerrun(&sessid, &startpos, &ntok, 1, layer, fidx, ismtp, verify, xbout, xbq8out, xbq8stride, logitsout);
}

void
gpuattnlayerbatch(int *sessids, int *startpos, int *ntoks, int nbatch, int layer, int fidx, float *xbout, void *xbq8out, int xbq8stride, float *logitsout)
{
	gpuattnlayerrun(sessids, startpos, ntoks, nbatch, layer, fidx, 0, 0, xbout, xbq8out, xbq8stride, logitsout);
}

enum {
	MOESLOTEMPTY = 0,
	MOESLOTLOADING = 1,
	MOESLOTREADY = 2,
	MOEMAXSLOTS = 7168,
	MOEMAXHOT = 256,
	MOEMAXTOKS = 524288,
	MOEMAXJOBS = 65536,
	MOEPROFCAP = 128,
	MOEMAXSLABS = 8,
	MOEKVHEADROOM = 256LL * 1024 * 1024,
};

#define MOESLABSZ (768ULL * 1024 * 1024)

typedef struct MoeExpSrc MoeExpSrc;
struct MoeExpSrc {
	int supported;
	int kind1, rows1, cols1, g1, ng1;
	long long bb1, tb1;
	void *d1;
	int kind3, rows3, cols3, g3, ng3;
	long long bb3, tb3;
	void *d3;
	int kind2, rows2, cols2, g2, ng2;
	long long bb2, tb2;
	void *d2;
	size_t off1, off3, off2, totbytes;
};

typedef struct MoeCacheSlot MoeCacheSlot;
struct MoeCacheSlot {
	int state;
	int layer;
	int expert;
	int slab;
	unsigned int score;
	long long vrambytes;
	size_t slaboff;
	size_t capbytes;
	GpuTensor ew1, ew3, ew2;
};

typedef struct MoeHotJob MoeHotJob;
struct MoeHotJob {
	int slab;
	int nitems;
	int tokoff;
	size_t slaboff;
	size_t off1, off3, off2;
	GpuTensor ew1, ew3, ew2;
};

typedef struct MoeJobMeta MoeJobMeta;
struct MoeJobMeta {
	cl_ulong w1;
	cl_ulong doff1;
	cl_ulong w3;
	cl_ulong doff3;
	cl_ulong w2;
	cl_ulong doff2;
	int kind1;
	int kind3;
	int kind2;
	int n128g1;
	int ng1;
	int n128g2;
	int ng2;
	int tokoff;
	int m;
	int slab;
};

static cl_mem moeslabs[MOEMAXSLABS];
static size_t moeslabused[MOEMAXSLABS];
static size_t moeslabcap[MOEMAXSLABS];

static struct {
	int enabled, nlayers, nexperts, dmodel, moedff;
	int nsupported, nslots, statreg, vramfull;
	unsigned int tokcount;
	unsigned long long stathits, statmisses, statpromotes, statshrinks, statpromns;
	unsigned long long turnhits, turnmisses, turnpromotes, turnpromns;
	unsigned long long statsubspf, statsubsdec, turnsubs;
	int tottoks;
	MoeHotJob hot[MOEMAXHOT];
	int hottoks[MOEMAXTOKS];
	float hotwts[MOEMAXTOKS];
	MoeExpSrc *srcs;
	unsigned int *hits;
	int *expslot;
	MoeCacheSlot *slots;
	pthread_mutex_t lock;
} moecache = {
	.lock = PTHREAD_MUTEX_INITIALIZER,
};

void
gpumoecachestats(char *buf, int sz)
{
	int used = 0, i;
	long long vb = 0;
	unsigned long long tot, ttot;
	double pct = 0.0, tpct = 0.0;

	if(buf == NULL || sz <= 0)
		return;
	buf[0] = '\0';
	if(!moecache.enabled)
		return;
	pthread_mutex_lock(&moecache.lock);
	for(i = 0; i < moecache.nslots; i++){
		if(moecache.slots[i].state == MOESLOTREADY){
			used++;
			vb += moecache.slots[i].vrambytes;
		}
	}
	tot = moecache.stathits + moecache.statmisses;
	if(tot > 0)
		pct = 100.0 * (double)moecache.stathits / (double)tot;
	ttot = moecache.turnhits + moecache.turnmisses;
	if(ttot > 0)
		tpct = 100.0 * (double)moecache.turnhits / (double)ttot;
	snprintf(buf, (size_t)sz,
		"GPU MoE Hot Cache             : turn %llu/%llu (%.1f%%) | total %llu/%llu (%.1f%%) | slots=%d/%d (%.2f GiB) | turnprom=%llu (%.1f ms) totprom=%llu (%.1f ms) shrink=%llu | subs=%llu (pre=%llu dec=%llu) turnsubs=%llu\n",
		moecache.turnhits, ttot, tpct,
		moecache.stathits, tot, pct, used, moecache.nslots,
		(double)vb / (1024.0 * 1024.0 * 1024.0),
		moecache.turnpromotes, (double)moecache.turnpromns * 1e-6,
		moecache.statpromotes, (double)moecache.statpromns * 1e-6, moecache.statshrinks,
		moecache.statsubspf + moecache.statsubsdec, moecache.statsubspf, moecache.statsubsdec, moecache.turnsubs);
	pthread_mutex_unlock(&moecache.lock);
}

void
gpuprofreset(int full)
{
	(void)full;
	if(!gpuenabled)
		return;
	if(gpuprofen){
		pthread_mutex_lock(&gpulock);
		gpuprofdrain(1);
		memset(gpuprof.hwns, 0, sizeof(gpuprof.hwns));
		memset(gpuprof.waitns, 0, sizeof(gpuprof.waitns));
		memset(gpuprof.calls, 0, sizeof(gpuprof.calls));
		gpuprof.gapns = 0;
		gpuprof.gapcount = 0;
		gpuprof.haveprev = 0;
		gpuprof.prevend = 0;
		gpuprof.prevsid = 0;
		gpuprof.bucket = GPROFOTHER;
		gpuprof.fullprof = 1;
		gpuprof.nsteps = 0;
		gpuprof.nprofsteps = 0;
		gpuprof.freqmin = 0;
		gpuprof.freqmax = 0;
		gpuprof.freqn = 0;
		gpuprof.freqsum = 0;
		gpuprof.active = 1;
		gpuprof.sampleon = 1;
		pthread_mutex_unlock(&gpulock);
	}

	pthread_mutex_lock(&moecache.lock);
	moecache.turnhits = 0;
	moecache.turnmisses = 0;
	moecache.turnpromotes = 0;
	moecache.turnpromns = 0;
	moecache.turnsubs = 0;
	pthread_mutex_unlock(&moecache.lock);
}

void
gpuprofformat(char *buf, int sz, long long ngen, double genms)
{
	unsigned long long hw[GPROFNBUCKETS], wt[GPROFNBUCKETS], cnt[GPROFNBUCKETS];
	unsigned long long tothw = 0, totcalls = 0, ns, nps, gns, gcnt;
	int fmin, fmax, fn;
	long long fsum;
	double scale = 1.0;
	int i, n = 0;

	if(buf == NULL || sz <= 0)
		return;
	buf[0] = '\0';
	if(!gpuenabled || !gpuprofen || ngen <= 0 || genms <= 0.0)
		return;
	pthread_mutex_lock(&gpulock);
	gpuprofdrain(1);
	memcpy(hw, gpuprof.hwns, sizeof(hw));
	memcpy(wt, gpuprof.waitns, sizeof(wt));
	memcpy(cnt, gpuprof.calls, sizeof(cnt));
	ns = gpuprof.nsteps;
	nps = gpuprof.nprofsteps;
	gns = gpuprof.gapns;
	gcnt = gpuprof.gapcount;
	fmin = gpuprof.freqmin;
	fmax = gpuprof.freqmax;
	fn = gpuprof.freqn;
	fsum = gpuprof.freqsum;
	gpuprof.active = 0;
	gpuprof.sampleon = 0;
	pthread_mutex_unlock(&gpulock);

	if(nps > 0 && ns > nps)
		scale = (double)ns / (double)nps;
	for(i = 0; i < GPROFNBUCKETS; i++){
		tothw += hw[i];
		totcalls += cnt[i];
	}
	if(totcalls == 0)
		return;
	n += snprintf(buf + n, (size_t)(sz - n),
		"-------------------------------------------------------------------------\n"
		"GPU HW KERNEL BREAKDOWN (OpenCL Profiling, %llu/%llu steps sampled):\n"
		"Kernel Group             HW (ms)   ms/token     %% Wall    Calls  Avg(us) QWait(ms)\n"
		"-------------------------------------------------------------------------\n",
		nps, ns);
	for(i = 1; i < GPROFNBUCKETS && n < sz - 128; i++){
		double ms, mpt, pct, avgus, qms;
		if(cnt[i] == 0)
			continue;
		ms = (double)hw[i] * 1e-6 * scale;
		mpt = ms / (double)ngen;
		pct = 100.0 * ms / genms;
		avgus = ((double)hw[i] * 1e-3) / (double)cnt[i];
		qms = (double)wt[i] * 1e-6 * scale;
		n += snprintf(buf + n, (size_t)(sz - n),
			"%-22s : %8.2f %9.3f   %6.2f%%  %7llu %8.1f %9.2f\n",
			gprofnames[i], ms, mpt, pct, (unsigned long long)((double)cnt[i] * scale + 0.5), avgus, qms);
	}
	if(cnt[0] > 0 && n < sz - 128){
		double ms = (double)hw[0] * 1e-6 * scale;
		n += snprintf(buf + n, (size_t)(sz - n),
			"%-22s : %8.2f %9.3f   %6.2f%%  %7llu %8.1f %9.2f\n",
			gprofnames[0], ms, ms / (double)ngen, 100.0 * ms / genms,
			(unsigned long long)((double)cnt[0] * scale + 0.5), ((double)hw[0] * 1e-3) / (double)cnt[0], (double)wt[0] * 1e-6 * scale);
	}
	if(n < sz - 128){
		double totms = (double)tothw * 1e-6 * scale;
		n += snprintf(buf + n, (size_t)(sz - n),
			"-------------------------------------------------------------------------\n"
			"%-22s : %8.2f %9.3f   %6.2f%%  %7llu\n",
			"Total GPU HW Active", totms, totms / (double)ngen, 100.0 * totms / genms,
			(unsigned long long)((double)totcalls * scale + 0.5));
	}
	if(gcnt > 0 && n < sz - 128){
		double gapms = (double)gns * 1e-6 * scale;
		double avggap = (double)gns / (double)gcnt;
		n += snprintf(buf + n, (size_t)(sz - n),
			"%-22s : %8.2f ms  mean gap %6.1f us  (%llu gaps)\n",
			"Inter-kernel Gap", gapms, avggap * 1e-3,
			(unsigned long long)((double)gcnt * scale + 0.5));
	}
	if(fn > 0 && n < sz - 128){
		n += snprintf(buf + n, (size_t)(sz - n),
			"%-22s : avg %lld MHz (min %d, max %d, n=%d)\n",
			"GPU Clock (act)", (fsum + fn / 2) / fn, fmin, fmax, fn);
	}
	if(getenv("AIGPU_PROF_K") != NULL && ngprofk > 0){
		int i, j;
		for(i = 0; i < ngprofk; i++)
			for(j = i + 1; j < ngprofk; j++)
				if(gprofk[j].ns > gprofk[i].ns){
					const char *tn = gprofk[i].name;
					unsigned long long tns = gprofk[i].ns, tb = gprofk[i].bytes, to = gprofk[i].ops, tc = gprofk[i].calls;
					unsigned char tf = gprofk[i].opsf16;
					gprofk[i] = gprofk[j];
					gprofk[j].name = tn; gprofk[j].ns = tns; gprofk[j].bytes = tb; gprofk[j].ops = to; gprofk[j].opsf16 = tf; gprofk[j].calls = tc;
				}
		fprintf(stderr, "--- TOP KERNELS (GDDR6 peak 456 GB/s; XMX peak 233 TOPS i8 / 116.5 TFLOP/s f16) ---\n");
		for(i = 0; i < ngprofk && i < 24; i++){
			double ms = (double)gprofk[i].ns / 1e6;
			double avgus = gprofk[i].calls ? (ms * 1e3) / (double)gprofk[i].calls : 0.0;
			if(gprofk[i].bytes > 0 && ms > 0.0){
				double gb = (double)gprofk[i].bytes / 1e9;
				double gbs = gb / (ms * 1e-3);
				if(gprofk[i].ops > 0){
					double tops = ((double)gprofk[i].ops / 1e12) / (ms * 1e-3);
					double peak = gprofk[i].opsf16 ? 116.5 : 233.0;
					fprintf(stderr, "  %-24s %8.2f ms  %5llu calls  %7.1f us  %6.2f GB %6.1f GB/s (%4.1f%%)  %5.1f %s (%4.1f%%)\n",
						gprofk[i].name, ms, gprofk[i].calls, avgus,
						gb, gbs, gbs * 100.0 / 456.0,
						tops, gprofk[i].opsf16 ? "TF/s" : "TOPS", tops * 100.0 / peak);
				} else {
					fprintf(stderr, "  %-24s %8.2f ms  %5llu calls  %7.1f us  %6.2f GB %6.1f GB/s (%4.1f%%)\n",
						gprofk[i].name, ms, gprofk[i].calls, avgus,
						gb, gbs, gbs * 100.0 / 456.0);
				}
			} else {
				fprintf(stderr, "  %-24s %8.2f ms  %5llu calls  %7.1f us\n",
					gprofk[i].name, ms, gprofk[i].calls, avgus);
			}
		}
		ngprofk = 0;
	}
}

static void
moecachestats(void)
{
	char buf[512];
	gpumoecachestats(buf, sizeof(buf));
	if(buf[0] != '\0')
		fprintf(stderr, "%s", buf);
}

static size_t
alignupsz(size_t v, size_t a)
{
	return (v + a - 1) & ~(a - 1);
}

static cl_int
moerepackgpu(cl_mem slab, size_t off, int kind, int rows, int cols)
{
	cl_kernel k;
	cl_ulong boff = (cl_ulong)off;
	int nblk;
	size_t gsz, lsz = 64;
	cl_int err;

	if(kind == GPU_Z7_K128){
		k = krepackz7inplace;
		nblk = (rows >> 4) * (cols >> 7);
	} else if(kind == GPU_D2_5H_K64){
		k = krepackd25hinplace;
		nblk = (rows >> 4) * (cols >> 6);
	} else {
		return CL_SUCCESS;
	}
	if(k == NULL || nblk <= 0)
		return CL_SUCCESS;
	gsz = (((size_t)nblk + 3UL) / 4UL) * 64UL;
	err = clSetKernelArg(k, 0, sizeof(cl_mem), &slab);
	err |= clSetKernelArg(k, 1, sizeof(cl_ulong), &boff);
	err |= clSetKernelArg(k, 2, sizeof(int), &nblk);
	if(err != CL_SUCCESS)
		return err;
	return clEnqueueNDRangeKernel(gpuxferq, k, 1, NULL, &gsz, &lsz, 0, NULL, NULL);
}

static void
moetensorfill(GpuTensor *gt, int kind, int rows, int cols, int gsize, int ngroups, long long blkbytes)
{
	memset(gt, 0, sizeof(*gt));
	gt->kind = kind;
	gt->rows = rows;
	gt->cols = cols;
	gt->gsize = gsize;
	gt->ngroups = ngroups;
	gt->doff = (blkbytes + 63) & ~63LL;
}

static int
moeslaballoc(size_t bytes, int *slabp, size_t *offp)
{
	size_t aligned = alignupsz(bytes, 256);
	int k;

	for(k = 0; k < MOEMAXSLABS; k++){
		if(moeslabs[k] != NULL && moeslabused[k] + aligned <= moeslabcap[k]){
			*slabp = k;
			*offp = moeslabused[k];
			moeslabused[k] += aligned;
			return 0;
		}
	}
	for(k = 0; k < MOEMAXSLABS; k++){
		if(moeslabs[k] == NULL){
			cl_int err = CL_SUCCESS;
			cl_mem m;
			size_t slabsz = MOESLABSZ;
			if(gpuvramtotal > 0){
				long long cap = gpuvramlimit() - gpuvramused() - MOEKVHEADROOM;
				if(cap < (long long)slabsz && gpuactivesid > 0){
					evict_idle_sessions_locked((long long)slabsz + MOEKVHEADROOM, gpuactivesid);
					cap = gpuvramlimit() - gpuvramused() - MOEKVHEADROOM;
				}
				if(cap < (long long)aligned || cap < 64LL * 1024 * 1024)
					return -1;
				if((size_t)cap < slabsz)
					slabsz = (size_t)cap & ~255ULL;
			}
			m = clCreateBuffer(gpuctx, CL_MEM_READ_ONLY, slabsz, NULL, &err);
			if(m == NULL || err != CL_SUCCESS){
				if(m != NULL)
					clReleaseMemObject(m);
				return -1;
			}
			moeslabs[k] = m;
			moeslabcap[k] = slabsz;
			moeslabused[k] = aligned;
			gpuvrambytes += (long long)slabsz;
			gpuvramselfinval();
			*slabp = k;
			*offp = 0;
			return 0;
		}
	}
	return -1;
}

static void chmoecacheshrink(long long need);
static int moeslabpin;

static void
moecacheshrink(long long need)
{
	int k;

	if(!moecache.enabled || moecache.nslots <= 0 || moeslabpin){
		chmoecacheshrink(need);
		return;
	}
	while(gpuvramtotal > 0){
		if(gpuvramused() + need <= gpuvramlimit())
			break;
		int dropk = -1, busy = 0, i;
		cl_mem mem;

		pthread_mutex_lock(&moecache.lock);
		for(i = 0; i < moecache.nslots; i++){
			if(moecache.slots[i].state == MOESLOTLOADING){
				busy = 1;
				break;
			}
		}
		if(!busy){
			for(k = MOEMAXSLABS - 1; k >= 0; k--){
				if(moeslabs[k] != NULL){
					dropk = k;
					break;
				}
			}
			if(dropk >= 0){
				for(i = 0; i < moecache.nslots; i++){
					MoeCacheSlot *sl = &moecache.slots[i];
					if(sl->slab != dropk)
						continue;
					if(sl->state == MOESLOTREADY){
						int idx = sl->layer * moecache.nexperts + sl->expert;
						if(idx >= 0 && idx < moecache.nlayers * moecache.nexperts)
							moecache.expslot[idx] = -1;
					}
					memset(sl, 0, sizeof(*sl));
					sl->state = MOESLOTEMPTY;
					sl->slab = -1;
				}
			}
		}
		pthread_mutex_unlock(&moecache.lock);
		if(dropk < 0)
			break;
		gpufinish("moecacheshrink clFinish");
		mem = moeslabs[dropk];
		moeslabs[dropk] = NULL;
		gpuvrambytes -= (long long)moeslabcap[dropk];
		moeslabused[dropk] = 0;
		moeslabcap[dropk] = 0;
		clReleaseMemObject(mem);
		gpuvramselfinval();
		moecache.vramfull = 0;
		moecache.statshrinks++;
	}
	chmoecacheshrink(need);
}

/* VRAM freed (session finish/evict/demote) - pre-allocate slabs back toward
 * the headroom so the promote machinery can refill the hot cache without
 * waiting for the 1-expert-per-32-steps trickle. Runs from gpumoepromesync
 * under gpulock: the between-steps hook where slab allocation is allowed to
 * run. Each slab is created directly rather than through moeslaballoc, which
 * is the promote-time carve allocator and marks the whole requested run used;
 * a regrow slab holds nothing yet, so routing it through moeslaballoc would
 * leave it dead VRAM and a rewind would make the next iteration re-carve the
 * same slab instead of creating the next one. A used=0 slab is exactly what
 * the first promote carves into. Only runs while a full slab fits the
 * headroom, so it never triggers moeslaballoc's evict/demote side effects. */
static void
moecacheregrow(void)
{
	int nslab = 0, k;

	if(!moecache.enabled || moecache.nslots <= 0)
		return;
	for(k = 0; k < MOEMAXSLABS; k++){
		long long cap;
		cl_int err = CL_SUCCESS;
		cl_mem m;

		if(moeslabs[k] != NULL)
			continue;
		if(gpuvramtotal <= 0)
			break;
		cap = gpuvramlimit() - gpuvramused() - MOEKVHEADROOM;
		if(cap < (long long)MOESLABSZ)
			break;
		m = clCreateBuffer(gpuctx, CL_MEM_READ_ONLY, (size_t)MOESLABSZ, NULL, &err);
		if(m == NULL || err != CL_SUCCESS){
			if(m != NULL)
				clReleaseMemObject(m);
			break;
		}
		moeslabs[k] = m;
		moeslabcap[k] = MOESLABSZ;
		moeslabused[k] = 0;
		gpuvrambytes += (long long)MOESLABSZ;
		gpuvramselfinval();
		nslab++;
	}
	if(nslab > 0){
		pthread_mutex_lock(&moecache.lock);
		moecache.vramfull = 0;
		pthread_mutex_unlock(&moecache.lock);
		regrowleft = 256;
	}
}

static struct {
	cl_event ev0[MOEPROFCAP];
	cl_event ev1[MOEPROFCAP];
	int head, tail;
	unsigned long long hwns;
} moeprof;

static void
moeprofdrain(int waitall)
{
	while(moeprof.tail != moeprof.head){
		int idx = moeprof.tail;
		cl_event e0 = moeprof.ev0[idx];
		cl_event e1 = moeprof.ev1[idx];
		cl_int st = CL_QUEUED;
		cl_ulong t0 = 0, t1 = 0;

		if(e1 != NULL){
			if(clGetEventInfo(e1, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(st), &st, NULL) != CL_SUCCESS)
				st = CL_COMPLETE;
			if(st != CL_COMPLETE){
				if(!waitall)
					break;
				gpuwaitevent(&e1, "moecache e1", -1);
			}
			if(e0 != NULL &&
			   clGetEventProfilingInfo(e0, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, NULL) == CL_SUCCESS &&
			   clGetEventProfilingInfo(e1, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, NULL) == CL_SUCCESS &&
			   t1 > t0){
				moeprof.hwns += (unsigned long long)(t1 - t0);
			}
		}
		if(e0 != NULL)
			clReleaseEvent(e0);
		if(e1 != NULL)
			clReleaseEvent(e1);
		moeprof.ev0[idx] = NULL;
		moeprof.ev1[idx] = NULL;
		moeprof.tail = (idx + 1) & (MOEPROFCAP - 1);
	}
}

long long
gpumoehwns(int reset)
{
	unsigned long long ns;

	if(!gpuenabled)
		return 0;
	pthread_mutex_lock(&gpulock);
	gpuvramreclaim();
	if(gpuprof.active){
		double scale = (gpuprof.nprofsteps > 0 && gpuprof.nsteps > gpuprof.nprofsteps) ? ((double)gpuprof.nsteps / (double)gpuprof.nprofsteps) : 1.0;
		gpuprofdrain(1);
		ns = (unsigned long long)((double)(gpuprof.hwns[GPROFMOEEW13] + gpuprof.hwns[GPROFMOEEW2]) * scale);
	} else {
		moeprofdrain(1);
		ns = moeprof.hwns;
		if(reset)
			moeprof.hwns = 0;
	}
	pthread_mutex_unlock(&gpulock);
	return (long long)ns;
}

typedef struct MoePromItem MoePromItem;
struct MoePromItem {
	int bestidx;
	int bestslot;
	int slab;
	size_t slaboff;
	size_t capbytes;
	MoeExpSrc *src;
};

typedef struct MoePromCand MoePromCand;
struct MoePromCand {
	int idx;
	unsigned int hits;
};

enum {
	MOEPINBYTES = 32 * 1024 * 1024,
	MOEPINBUFS = 2,
};

static struct {
	cl_mem pinbuf[MOEPINBUFS];
	unsigned char *pinptr[MOEPINBUFS];
	int pininit;
} moeprom;

/*
 * Persistently mapped CL_MEM_ALLOC_HOST_PTR staging buffers hit ~13.2 GB/s PCIe
 * on Arc B580 vs ~8-11 GB/s for unpinned mmap pointers (NEO stages unpinned host
 * pointers synchronously) and ~6.8 GB/s for CL_MEM_USE_HOST_PTR. Running gpuxferq
 * concurrently with gpuq compute/reads was rejected: NEO contends the two queues
 * on Arc B580 (promo slowed 608 -> 1434 ms and GPU phases regressed +414 ms).
 */
static int
moepininit(void)
{
	int i;
	cl_int err;

	if(moeprom.pininit != 0)
		return moeprom.pininit > 0;
	for(i = 0; i < MOEPINBUFS; i++){
		moeprom.pinptr[i] = gpupinalloc(CL_MEM_READ_ONLY, MOEPINBYTES, gpuxferq, CL_MAP_WRITE, &moeprom.pinbuf[i], &err);
		if(moeprom.pinptr[i] == NULL){
			moeprom.pininit = -1;
			return 0;
		}
	}
	moeprom.pininit = 1;
	return 1;
}

static void
moeprompublish(MoePromItem *items, int n, cl_int err)
{
	int b;

	if(n <= 0)
		return;
	pthread_mutex_lock(&moecache.lock);
	if(err != CL_SUCCESS){
		for(b = 0; b < n; b++){
			moecache.slots[items[b].bestslot].state = MOESLOTEMPTY;
			moecache.expslot[items[b].bestidx] = -1;
		}
		pthread_mutex_unlock(&moecache.lock);
		return;
	}
	for(b = 0; b < n; b++){
		MoeCacheSlot *sl = &moecache.slots[items[b].bestslot];
		MoeExpSrc *s = items[b].src;
		sl->slab = items[b].slab;
		sl->slaboff = items[b].slaboff;
		sl->capbytes = items[b].capbytes;
		sl->vrambytes = (long long)s->totbytes;
		moetensorfill(&sl->ew1, s->kind1, s->rows1, s->cols1, s->g1, s->ng1, s->bb1);
		moetensorfill(&sl->ew3, s->kind3, s->rows3, s->cols3, s->g3, s->ng3, s->bb3);
		moetensorfill(&sl->ew2, s->kind2, s->rows2, s->cols2, s->g2, s->ng2, s->bb2);
		sl->state = MOESLOTREADY;
		moecache.expslot[items[b].bestidx] = items[b].bestslot;
		moecache.statpromotes++;
		moecache.turnpromotes++;
	}
	pthread_mutex_unlock(&moecache.lock);
}

static int
moepromupload(MoePromItem *plan, int nplan)
{
	int usepin = moepininit();
	int cur = 0, pos = 0, done = 0, i;
	cl_event ev[MOEPINBUFS] = { NULL, NULL };
	MoePromItem *pitems[MOEPINBUFS] = { NULL, NULL };
	int pcnt[MOEPINBUFS] = { 0, 0 };
	cl_int perr[MOEPINBUFS] = { CL_SUCCESS, CL_SUCCESS };

	while(pos < nplan){
		int start = pos;
		cl_int err = CL_SUCCESS;

		if(pcnt[cur] > 0){
			cl_int werr = perr[cur];
			if(ev[cur] != NULL){
				if(werr == CL_SUCCESS)
					werr = gpuwaitevent(&ev[cur], "moecache ev[cur]", -1);
				clReleaseEvent(ev[cur]);
				ev[cur] = NULL;
			}
			moeprompublish(pitems[cur], pcnt[cur], werr);
			if(werr == CL_SUCCESS)
				done += pcnt[cur];
			pcnt[cur] = 0;
			perr[cur] = CL_SUCCESS;
		}

		if(usepin){
			unsigned char *dst = moeprom.pinptr[cur];
			int slabid = plan[start].slab;
			size_t runbase = plan[start].slaboff;
			size_t runend = runbase;
			size_t nextoff = runbase;
			int nburst = 0;

			/* Coalesce strictly contiguous slab runs into one DMA transfer per burst. */
			while(pos < nplan && nburst < 64){
				MoePromItem *it = &plan[pos];
				MoeExpSrc *src = it->src;
				size_t endoff = it->slaboff + src->totbytes;
				if(nburst > 0 && (it->slab != slabid || it->slaboff != nextoff || endoff - runbase > MOEPINBYTES))
					break;
				if(nburst == 0 && src->totbytes > MOEPINBYTES)
					break;
				{
					size_t rel = it->slaboff - runbase;
					memcpy(dst + rel + src->off1, src->d1, (size_t)src->tb1);
					memcpy(dst + rel + src->off3, src->d3, (size_t)src->tb3);
					memcpy(dst + rel + src->off2, src->d2, (size_t)src->tb2);
				}
				runend = endoff;
				nextoff = it->slaboff + it->capbytes;
				nburst++;
				pos++;
			}
			if(nburst > 0){
				cl_mem slab = moeslabs[slabid];
				err = clEnqueueWriteBuffer(gpuxferq, slab, CL_FALSE, runbase, runend - runbase, dst, 0, NULL, NULL);
				for(i = 0; i < nburst; i++){
					MoePromItem *it = &plan[start + i];
					MoeExpSrc *src = it->src;
					size_t base = it->slaboff;
					err |= moerepackgpu(slab, base + src->off1, src->kind1, src->rows1, src->cols1);
					err |= moerepackgpu(slab, base + src->off3, src->kind3, src->rows3, src->cols3);
					err |= moerepackgpu(slab, base + src->off2, src->kind2, src->rows2, src->cols2);
				}
				if(err == CL_SUCCESS){
					err = clEnqueueMarkerWithWaitList(gpuxferq, 0, NULL, &ev[cur]);
					clFlush(gpuxferq);
				}
				pitems[cur] = &plan[start];
				pcnt[cur] = nburst;
				perr[cur] = err;
				cur ^= 1;
				continue;
			}
		}

		{
			MoePromItem *it = &plan[pos];
			MoeExpSrc *src = it->src;
			cl_mem slab = moeslabs[it->slab];
			size_t base = it->slaboff;
			err |= clEnqueueWriteBuffer(gpuxferq, slab, CL_FALSE, base + src->off1, (size_t)src->tb1, src->d1, 0, NULL, NULL);
			err |= clEnqueueWriteBuffer(gpuxferq, slab, CL_FALSE, base + src->off3, (size_t)src->tb3, src->d3, 0, NULL, NULL);
			err |= clEnqueueWriteBuffer(gpuxferq, slab, CL_FALSE, base + src->off2, (size_t)src->tb2, src->d2, 0, NULL, NULL);
			err |= moerepackgpu(slab, base + src->off1, src->kind1, src->rows1, src->cols1);
			err |= moerepackgpu(slab, base + src->off3, src->kind3, src->rows3, src->cols3);
			err |= moerepackgpu(slab, base + src->off2, src->kind2, src->rows2, src->cols2);
			if(err == CL_SUCCESS){
				gpuwdarm("moecache gpuxferq clFinish", -1);
				err = clFinish(gpuxferq);
				gpuwddisarm();
			}
			moeprompublish(it, 1, err);
			if(err == CL_SUCCESS)
				done++;
			pos++;
		}
	}

	for(i = 0; i < MOEPINBUFS; i++){
		int s = (cur + i) & 1;
		if(pcnt[s] > 0){
			cl_int werr = perr[s];
			if(ev[s] != NULL){
				if(werr == CL_SUCCESS)
					werr = gpuwaitevent(&ev[s], "moecache ev[s]", -1);
				clReleaseEvent(ev[s]);
				ev[s] = NULL;
			}
			moeprompublish(pitems[s], pcnt[s], werr);
			if(werr == CL_SUCCESS)
				done += pcnt[s];
			pcnt[s] = 0;
		}
	}
	return done;
}

static int
moepromcmpcand(const void *a, const void *b)
{
	const MoePromCand *ca = (const MoePromCand*)a;
	const MoePromCand *cb = (const MoePromCand*)b;
	if(cb->hits > ca->hits) return 1;
	if(cb->hits < ca->hits) return -1;
	return ca->idx - cb->idx;
}

static int
moecacheplan(MoePromItem *plan, int maxn)
{
	int tot = moecache.nlayers * moecache.nexperts;
	MoePromCand *cands;
	int ncands = 0, nplan = 0, i, ci, didfinish = 0;

	if(maxn <= 0 || tot <= 0)
		return 0;
	cands = malloc((size_t)tot * sizeof(MoePromCand));
	if(cands == NULL)
		return 0;

	pthread_mutex_lock(&moecache.lock);
	for(i = 0; i < tot; i++){
		if(!moecache.srcs[i].supported || moecache.expslot[i] != -1 || moecache.hits[i] == 0)
			continue;
		cands[ncands].idx = i;
		cands[ncands].hits = moecache.hits[i];
		ncands++;
	}
	pthread_mutex_unlock(&moecache.lock);

	if(ncands == 0){
		free(cands);
		return 0;
	}
	qsort(cands, (size_t)ncands, sizeof(MoePromCand), moepromcmpcand);

	for(ci = 0; ci < ncands && nplan < maxn; ci++){
		int bestidx = cands[ci].idx, bestslot = -1;
		unsigned int besthit = cands[ci].hits;
		int bestl = bestidx / moecache.nexperts;
		int beste = bestidx % moecache.nexperts;
		int oldslab = -1, newslab = -1;
		size_t oldoff = 0, oldcap = 0, newoff = 0, newcap = 0;
		MoeExpSrc *src;

		src = &moecache.srcs[bestidx];
		pthread_mutex_lock(&moecache.lock);
		if(moecache.expslot[bestidx] != -1){
			pthread_mutex_unlock(&moecache.lock);
			continue;
		}
		for(i = 0; i < moecache.nslots; i++){
			MoeCacheSlot *sl = &moecache.slots[i];
			if(sl->state == MOESLOTEMPTY && sl->slab >= 0 && sl->capbytes >= src->totbytes){
				bestslot = i;
				break;
			}
		}
		if(bestslot < 0 && !moecache.vramfull){
			for(i = 0; i < moecache.nslots; i++){
				if(moecache.slots[i].state == MOESLOTEMPTY){
					bestslot = i;
					break;
				}
			}
		}
		if(bestslot < 0){
			unsigned int minscore = ~0U;
			for(i = 0; i < moecache.nslots; i++){
				MoeCacheSlot *sl = &moecache.slots[i];
				unsigned int sc;
				int oldidx;
				if(sl->state != MOESLOTREADY)
					continue;
				if(moecache.vramfull && (sl->slab < 0 || sl->capbytes < src->totbytes))
					continue;
				oldidx = sl->layer * moecache.nexperts + sl->expert;
				sc = (oldidx >= 0 && oldidx < tot) ? moecache.hits[oldidx] : sl->score;
				if(sc < minscore){
					minscore = sc;
					bestslot = i;
				}
			}
			if(bestslot < 0 || minscore * 4 >= besthit){
				pthread_mutex_unlock(&moecache.lock);
				break;
			}
		}
		{
			MoeCacheSlot *sl = &moecache.slots[bestslot];
			if(sl->state == MOESLOTREADY){
				int oldidx = sl->layer * moecache.nexperts + sl->expert;
				if(oldidx >= 0 && oldidx < tot)
					moecache.expslot[oldidx] = -1;
			}
			oldslab = sl->slab;
			oldoff = sl->slaboff;
			oldcap = sl->capbytes;
			sl->vrambytes = 0;
			sl->state = MOESLOTLOADING;
			sl->layer = bestl;
			sl->expert = beste;
			sl->score = besthit;
			moecache.expslot[bestidx] = -2;
		}
		pthread_mutex_unlock(&moecache.lock);

		if(oldslab >= 0 && !didfinish){
			gpufinish("moecacheshrink clFinish");
			didfinish = 1;
		}
		if(oldslab >= 0 && oldcap >= src->totbytes){
			newslab = oldslab;
			newoff = oldoff;
			newcap = oldcap;
		} else {
			if(moeslaballoc(src->totbytes, &newslab, &newoff) < 0){
				pthread_mutex_lock(&moecache.lock);
				moecache.slots[bestslot].state = MOESLOTEMPTY;
				moecache.expslot[bestidx] = -1;
				moecache.vramfull = 1;
				pthread_mutex_unlock(&moecache.lock);
				/* Retry this candidate via the eviction path now that VRAM is full. */
				ci--;
				continue;
			}
			newcap = alignupsz(src->totbytes, 256);
			pthread_mutex_lock(&moecache.lock);
			moecache.slots[bestslot].slab = newslab;
			moecache.slots[bestslot].slaboff = newoff;
			moecache.slots[bestslot].capbytes = newcap;
			pthread_mutex_unlock(&moecache.lock);
		}

		plan[nplan].bestidx = bestidx;
		plan[nplan].bestslot = bestslot;
		plan[nplan].slab = newslab;
		plan[nplan].slaboff = newoff;
		plan[nplan].capbytes = newcap;
		plan[nplan].src = src;
		nplan++;
	}
	free(cands);
	return nplan;
}

void
gpumoepromesync(int isprefill, int interleave)
{
	static unsigned int decstep;
	static unsigned long long winhits, winmiss;
	static unsigned int winsteps, winmissy;
	int budget, nplan;
	MoePromItem *plan;
	struct timespec ts0, ts1;

	if(!gpumoecacheactive())
		return;
	if(isprefill){
		budget = moecache.vramfull ? 256 : moecache.nslots;
		/* Interleaved prefill (decode sessions queued): cap the promote burst so
		 * the gpulock-held DMA upload cannot stall the waiting decoders (R4). */
		if(interleave && budget > 32)
			budget = 32;
	} else {
		decstep++;
		if(regrowleft > 0 && !moecache.vramfull){
			regrowleft--;
			if((decstep & 7U) != 0)
				return;
			budget = 8;
		} else if(!moecache.vramfull && moecache.statpromotes < (unsigned long long)moecache.nslots){
			/* While the cache is still filling, every promote converts into a
			 * future hit, so the refill rate should follow lookup demand instead
			 * of the old fixed 4-per-16-step trickle that kept warmup open for
			 * an epoch and held the hit rate depressed. Resample the rolling
			 * hit/miss window every 16 decode steps: recent miss rate >= 25% (or
			 * an empty window) promotes 8 experts every 8 steps, otherwise the
			 * trickle stands. Both budgets stay bounded so the gpulock-held
			 * pinned-copy + enqueue burst cannot stall decoders. */
			winsteps++;
			if(winsteps >= 16){
				unsigned long long dh = moecache.stathits - winhits;
				unsigned long long dm = moecache.statmisses - winmiss;
				winhits = moecache.stathits;
				winmiss = moecache.statmisses;
				winsteps = 0;
				winmissy = (dh + dm == 0) || (dm * 4 >= dh + dm);
			}
			if(winmissy){
				if((decstep & 7U) != 0)
					return;
				budget = 8;
			} else {
				if((decstep & 15U) != 0)
					return;
				budget = 4;
			}
		} else if((decstep & 31U) == 0){
			budget = 1;
		} else {
			return;
		}
	}

	plan = malloc((size_t)budget * sizeof(MoePromItem));
	if(plan == NULL)
		return;
	/* Hold gpulock across eviction clFinish(gpuq) and DMA upload so another session cannot read a slab mid-overwrite. */
	pthread_mutex_lock(&gpulock);
	if(isprefill)
		gpuscratchtrim();
	if(moeregrow){
		moeregrow = 0;
		moecacheregrow();
	}
	nplan = moecacheplan(plan, budget);
	if(nplan > 0){
		clock_gettime(CLOCK_MONOTONIC, &ts0);
		moepromupload(plan, nplan);
		clock_gettime(CLOCK_MONOTONIC, &ts1);
		{
			unsigned long long dt = (unsigned long long)((ts1.tv_sec - ts0.tv_sec) * 1000000000LL + (ts1.tv_nsec - ts0.tv_nsec));
			pthread_mutex_lock(&moecache.lock);
			moecache.statpromns += dt;
			moecache.turnpromns += dt;
			pthread_mutex_unlock(&moecache.lock);
		}
	}
	pthread_mutex_unlock(&gpulock);
	free(plan);
}

void
gpumoecacheinit(int nlayers, int nexperts, int dmodel, int moedff)
{
	int tot, maxs, i;

	if(!gpuenabled || nlayers <= 0 || nexperts <= 0 || moedff <= 0 || getenv("AIGPU_NOMOE") != NULL)
		return;
	tot = nlayers * nexperts;
	maxs = tot < MOEMAXSLOTS ? tot : MOEMAXSLOTS;
	pthread_mutex_lock(&moecache.lock);
	moecache.nlayers = nlayers;
	moecache.nexperts = nexperts;
	moecache.dmodel = dmodel;
	moecache.moedff = moedff;
	moecache.nslots = maxs;
	moecache.nsupported = 0;
	moecache.srcs = calloc((size_t)tot, sizeof(MoeExpSrc));
	moecache.hits = calloc((size_t)tot, sizeof(unsigned int));
	moecache.expslot = malloc((size_t)tot * sizeof(int));
	moecache.slots = calloc((size_t)maxs, sizeof(MoeCacheSlot));
	if(moecache.srcs == NULL || moecache.hits == NULL || moecache.expslot == NULL || moecache.slots == NULL){
		free(moecache.srcs);
		free(moecache.hits);
		free(moecache.expslot);
		free(moecache.slots);
		moecache.srcs = NULL;
		moecache.enabled = 0;
		pthread_mutex_unlock(&moecache.lock);
		return;
	}
	for(i = 0; i < tot; i++)
		moecache.expslot[i] = -1;
	for(i = 0; i < maxs; i++)
		moecache.slots[i].slab = -1;
	moecache.enabled = 1;
	if(!moecache.statreg){
		moecache.statreg = 1;
		atexit(moecachestats);
	}
	pthread_mutex_unlock(&moecache.lock);
	moepininit();
}

void
gpumoecachereg(int layer, int expert,
	int kind1, int rows1, int cols1, int g1, int ng1, long long bb1, long long tb1, void *d1,
	int kind3, int rows3, int cols3, int g3, int ng3, long long bb3, long long tb3, void *d3,
	int kind2, int rows2, int cols2, int g2, int ng2, long long bb2, long long tb2, void *d2)
{
	MoeExpSrc *s;
	int idx;

	if(!moecache.enabled || layer < 0 || layer >= moecache.nlayers || expert < 0 || expert >= moecache.nexperts)
		return;
	idx = layer * moecache.nexperts + expert;
	s = &moecache.srcs[idx];
	if(d1 == NULL || d3 == NULL || d2 == NULL)
		return;
	if(!gpusupports(kind1, rows1, cols1) || !gpusupports(kind3, rows3, cols3) || !gpusupports(kind2, rows2, cols2))
		return;
	s->kind1 = kind1; s->rows1 = rows1; s->cols1 = cols1; s->g1 = g1; s->ng1 = ng1; s->bb1 = bb1; s->tb1 = tb1; s->d1 = d1;
	s->kind3 = kind3; s->rows3 = rows3; s->cols3 = cols3; s->g3 = g3; s->ng3 = ng3; s->bb3 = bb3; s->tb3 = tb3; s->d3 = d3;
	s->kind2 = kind2; s->rows2 = rows2; s->cols2 = cols2; s->g2 = g2; s->ng2 = ng2; s->bb2 = bb2; s->tb2 = tb2; s->d2 = d2;
	s->off1 = 0;
	s->off3 = alignupsz((size_t)tb1, gpusubalign);
	s->off2 = alignupsz(s->off3 + (size_t)tb3, gpusubalign);
	s->totbytes = s->off2 + (size_t)tb2;
	s->supported = 1;
	moecache.nsupported++;
}

int
gpumoecacheactive(void)
{
	return gpuenabled && moecache.enabled && moecache.nsupported > 0;
}

int
gpumoecachecold(void)
{
	return gpumoecacheactive() && moecache.statpromotes == 0;
}

void
gpumoerecord(int layer, int *uexp, int *ucnt, int nu, int wake, int isprefill)
{
	int u, tot, i;

	if(!gpumoecacheactive() || layer < 0 || layer >= moecache.nlayers || nu <= 0)
		return;
	pthread_mutex_lock(&moecache.lock);
	for(u = 0; u < nu; u++){
		int e = uexp[u];
		int c = (ucnt != NULL && ucnt[u] > 0) ? ucnt[u] : 1;
		if(e >= 0 && e < moecache.nexperts)
			moecache.hits[layer * moecache.nexperts + e] += (unsigned int)c;
	}
	if((++moecache.tokcount & 1023U) == 0){
		tot = moecache.nlayers * moecache.nexperts;
		for(i = 0; i < tot; i++)
			moecache.hits[i] >>= 1;
		for(i = 0; i < moecache.nslots; i++)
			moecache.slots[i].score >>= 1;
	}
	(void)wake;
	(void)isprefill;
	pthread_mutex_unlock(&moecache.lock);
}

int
gpumoemargin(int layer, int ntok, int nexp, int nused, float tau, float *probs, int *idx, float *w)
{
	int changed = 0, nsub = 0, t, k, e, r, nres = 0, base, i, n;
	unsigned char sel[512], isres[512];
	int resexp[512];

	if(tau <= 0.0f || !gpumoecacheactive() || ntok <= 0 || nexp <= 0 || nexp > 512 || layer < 0 || layer >= moecache.nlayers)
		return 0;

	/* idx comes from moetopk(); out-of-range is corruption, not a miss, so disable rather than substitute */
	n = ntok * nused;
	for(i = 0; i < n; i++){
		int ce = idx[i];
		assert(ce >= 0 && ce < nexp);
		if(ce < 0 || ce >= nexp)
			return 0;
	}

	pthread_mutex_lock(&moecache.lock);
	base = layer * moecache.nexperts;
	for(e = 0; e < nexp; e++){
		int esi = moecache.expslot[base + e];
		if(esi >= 0 && moecache.slots[esi].state == MOESLOTREADY){
			isres[e] = 1;
			resexp[nres++] = e;
		} else {
			isres[e] = 0;
		}
	}
	if(nres == 0){
		pthread_mutex_unlock(&moecache.lock);
		return 0;
	}
	for(t = 0; t < ntok; t++){
		float *tp = probs + t * nexp;
		int *tidx = idx + t * nused;
		float *tw = w + t * nused;
		float sumtrue = 0.0f;
		int tchg = 0, hasmiss = 0;

		for(k = 0; k < nused; k++){
			int ce = tidx[k];
			if(ce < 0 || ce >= nexp || !isres[ce]){
				hasmiss = 1;
				break;
			}
		}
		if(!hasmiss)
			continue;
		memset(sel, 0, (size_t)nexp);
		for(k = 0; k < nused; k++){
			sumtrue += tw[k];
			if(tidx[k] >= 0 && tidx[k] < nexp)
				sel[tidx[k]] = 1;
		}
		for(k = 0; k < nused; k++){
			int ce = tidx[k];
			int bestres = -1;
			float bestp = -1.0f;

			if(ce >= 0 && ce < nexp && isres[ce])
				continue;
			for(r = 0; r < nres; r++){
				e = resexp[r];
				if(!sel[e] && tp[e] > bestp){
					bestp = tp[e];
					bestres = e;
				}
			}
			if(bestres >= 0 && bestp >= tp[ce] * (1.0f - tau)){
				sel[ce] = 0;
				sel[bestres] = 1;
				tidx[k] = bestres;
				nsub++;
				tchg = 1;
			}
		}
		if(tchg){
			float cursum = 0.0f;
			for(k = 0; k < nused; k++){
				tw[k] = tp[tidx[k]];
				cursum += tw[k];
			}
			if(cursum > 0.0f){
				float sc = sumtrue / cursum;
				for(k = 0; k < nused; k++)
					tw[k] *= sc;
			}
			changed = 1;
		}
	}
	if(nsub > 0){
		moecache.turnsubs += nsub;
		if(ntok > 8)
			moecache.statsubspf += nsub;
		else
			moecache.statsubsdec += nsub;
	}
	pthread_mutex_unlock(&moecache.lock);
	return changed;
}

int
gpumoepartition(int layer, int ntok, int nused, int chunkstride, int *uexp, int *ucnt, unsigned char *uslot, unsigned short *utok, float *w, int *nuio)
{
	int nu = *nuio, nhot = 0, ncold = 0, tottoks = 0, u, j;

	if(!gpumoecacheactive() || ntok <= 0 || nu <= 0 || layer < 0 || layer >= moecache.nlayers)
		return 0;

	pthread_mutex_lock(&moecache.lock);
	for(u = 0; u < nu; u++){
		int e = uexp[u];
		int cnt = ucnt[u];
		int idx = layer * moecache.nexperts + e;
		int si = (e >= 0 && e < moecache.nexperts) ? moecache.expslot[idx] : -1;
		if(si >= 0 && moecache.slots[si].state == MOESLOTREADY && nhot < MOEMAXHOT && tottoks + cnt <= MOEMAXTOKS){
			MoeCacheSlot *sl = &moecache.slots[si];
			MoeExpSrc *src = &moecache.srcs[idx];
			sl->score = moecache.hits[idx];
			moecache.hot[nhot].slab = sl->slab;
			moecache.hot[nhot].nitems = cnt;
			moecache.hot[nhot].tokoff = tottoks;
			moecache.hot[nhot].slaboff = sl->slaboff;
			moecache.hot[nhot].off1 = src->off1;
			moecache.hot[nhot].off3 = src->off3;
			moecache.hot[nhot].off2 = src->off2;
			if(ntok == 1){
				moecache.hottoks[tottoks] = 0;
				moecache.hotwts[tottoks] = w[uslot[u * chunkstride]];
				tottoks += 1;
			} else {
				for(j = 0; j < cnt; j++){
					int t = (int)utok[u * chunkstride + j];
					int sloti = (int)uslot[u * chunkstride + j];
					moecache.hottoks[tottoks] = t;
					moecache.hotwts[tottoks] = w[t * nused + sloti];
					tottoks++;
				}
			}
			moecache.hot[nhot].ew1 = sl->ew1;
			moecache.hot[nhot].ew3 = sl->ew3;
			moecache.hot[nhot].ew2 = sl->ew2;
			moecache.stathits += (unsigned long long)cnt;
			moecache.turnhits += (unsigned long long)cnt;
			nhot++;
		} else {
			moecache.statmisses += (unsigned long long)cnt;
			moecache.turnmisses += (unsigned long long)cnt;
			if(ncold != u){
				uexp[ncold] = e;
				ucnt[ncold] = cnt;
				for(j = 0; j < cnt; j++){
					uslot[ncold * chunkstride + j] = uslot[u * chunkstride + j];
					utok[ncold * chunkstride + j] = utok[u * chunkstride + j];
				}
			}
			ncold++;
		}
	}
	*nuio = ncold;
	moecache.tottoks = tottoks;
	pthread_mutex_unlock(&moecache.lock);
	return nhot;
}

static void
launchew13swkind(cl_kernel k, const char *name, int kind, int ntok1, int nsb, int cols, int nhot)
{
	size_t gsz[2] = { (size_t)nsb * 16UL, 8UL * (size_t)nhot };
	size_t lsz[2] = { 16UL, 8UL };
	cl_mem xbuf = ntok1 ? scratchx.mem : devhotxq8.mem;
	cl_mem s0 = moeslabs[0] ? moeslabs[0] : buf_dummy;
	cl_mem s1 = moeslabs[1] ? moeslabs[1] : buf_dummy;
	cl_mem s2 = moeslabs[2] ? moeslabs[2] : buf_dummy;
	cl_mem s3 = moeslabs[3] ? moeslabs[3] : buf_dummy;
	cl_mem s4 = moeslabs[4] ? moeslabs[4] : buf_dummy;
	cl_mem s5 = moeslabs[5] ? moeslabs[5] : buf_dummy;
	cl_mem s6 = moeslabs[6] ? moeslabs[6] : buf_dummy;
	cl_mem s7 = moeslabs[7] ? moeslabs[7] : buf_dummy;

	if(kind == GPU_Q4_K128){
		ClArg a[] = { AMEM(scratchhbq8.mem), AMEM(devmoejobs.mem), AMEM(xbuf), AINT(ntok1), AINT(nsb), AINT(cols), AMEM(s0), AMEM(s1), AMEM(s2), AMEM(s3), AMEM(s4), AMEM(s5), AMEM(s6), AMEM(s7), AMEM(buf_q4pair), AMEM(buf_log5e8) };
		cllaunch(k, name, 2, gsz, lsz, a, 16, NULL);
	} else if(kind == GPU_Z7_K128 || kind == GPU_D2_5H_K64){
		ClArg a[] = { AMEM(scratchhbq8.mem), AMEM(devmoejobs.mem), AMEM(xbuf), AINT(ntok1), AINT(nsb), AINT(cols), AMEM(s0), AMEM(s1), AMEM(s2), AMEM(s3), AMEM(s4), AMEM(s5), AMEM(s6), AMEM(s7), AMEM(buf_log5e8) };
		cllaunch(k, name, 2, gsz, lsz, a, 15, NULL);
	} else {
		ClArg a[] = { AMEM(scratchhbq8.mem), AMEM(devmoejobs.mem), AMEM(xbuf), AINT(ntok1), AINT(nsb), AINT(cols), AMEM(s0), AMEM(s1), AMEM(s2), AMEM(s3), AMEM(s4), AMEM(s5), AMEM(s6), AMEM(s7) };
		cllaunch(k, name, 2, gsz, lsz, a, 14, NULL);
	}
}

static void
launchew13kind(cl_kernel k, const char *name, int kind, int ntok1, int outstride, int nrg, int cols, int nhot, cl_mem coldslab)
{
	size_t gsz[3] = { (size_t)((nrg + 3) / 4) * 16, 4 * (size_t)nhot, 2 };
	size_t lsz[3] = { 16, 4, 1 };
	cl_mem xbuf = ntok1 ? scratchx.mem : devhotxq8.mem;
	cl_mem dm = buf_dummy;
	cl_mem s0 = coldslab ? coldslab : (moeslabs[0] ? moeslabs[0] : dm);
	cl_mem s1 = coldslab ? dm : (moeslabs[1] ? moeslabs[1] : dm);
	cl_mem s2 = coldslab ? dm : (moeslabs[2] ? moeslabs[2] : dm);
	cl_mem s3 = coldslab ? dm : (moeslabs[3] ? moeslabs[3] : dm);
	cl_mem s4 = coldslab ? dm : (moeslabs[4] ? moeslabs[4] : dm);
	cl_mem s5 = coldslab ? dm : (moeslabs[5] ? moeslabs[5] : dm);
	cl_mem s6 = coldslab ? dm : (moeslabs[6] ? moeslabs[6] : dm);
	cl_mem s7 = coldslab ? dm : (moeslabs[7] ? moeslabs[7] : dm);

	if(kind == GPU_Q4_K128){
		ClArg a[] = { AMEM(scratchhb1.mem), AMEM(scratchhb3.mem), AMEM(devmoejobs.mem), AMEM(xbuf), AINT(ntok1), AINT(outstride), AINT(nrg), AINT(cols), AMEM(s0), AMEM(s1), AMEM(s2), AMEM(s3), AMEM(s4), AMEM(s5), AMEM(s6), AMEM(s7), AMEM(buf_q4pair), AMEM(buf_log5e8) };
		cllaunch(k, name, 3, gsz, lsz, a, 18, NULL);
	} else if(kind == GPU_Z7_K128 || kind == GPU_D2_5H_K64){
		ClArg a[] = { AMEM(scratchhb1.mem), AMEM(scratchhb3.mem), AMEM(devmoejobs.mem), AMEM(xbuf), AINT(ntok1), AINT(outstride), AINT(nrg), AINT(cols), AMEM(s0), AMEM(s1), AMEM(s2), AMEM(s3), AMEM(s4), AMEM(s5), AMEM(s6), AMEM(s7), AMEM(buf_log5e8) };
		cllaunch(k, name, 3, gsz, lsz, a, 17, NULL);
	} else {
		ClArg a[] = { AMEM(scratchhb1.mem), AMEM(scratchhb3.mem), AMEM(devmoejobs.mem), AMEM(xbuf), AINT(ntok1), AINT(outstride), AINT(nrg), AINT(cols), AMEM(s0), AMEM(s1), AMEM(s2), AMEM(s3), AMEM(s4), AMEM(s5), AMEM(s6), AMEM(s7) };
		cllaunch(k, name, 3, gsz, lsz, a, 16, NULL);
	}
}

static void
launchew2kind(cl_kernel k, const char *name, int kind, int outstride, int nrg, int cols, int nhot, cl_mem coldslab)
{
	size_t gsz[3] = { (size_t)((nrg + 3) / 4) * 16, 4, (size_t)nhot };
	size_t lsz[3] = { 16, 4, 1 };
	cl_mem dm = buf_dummy;
	cl_mem s0 = coldslab ? coldslab : (moeslabs[0] ? moeslabs[0] : dm);
	cl_mem s1 = coldslab ? dm : (moeslabs[1] ? moeslabs[1] : dm);
	cl_mem s2 = coldslab ? dm : (moeslabs[2] ? moeslabs[2] : dm);
	cl_mem s3 = coldslab ? dm : (moeslabs[3] ? moeslabs[3] : dm);
	cl_mem s4 = coldslab ? dm : (moeslabs[4] ? moeslabs[4] : dm);
	cl_mem s5 = coldslab ? dm : (moeslabs[5] ? moeslabs[5] : dm);
	cl_mem s6 = coldslab ? dm : (moeslabs[6] ? moeslabs[6] : dm);
	cl_mem s7 = coldslab ? dm : (moeslabs[7] ? moeslabs[7] : dm);

	if(kind == GPU_Q4_K128){
		ClArg a[] = { AMEM(devmoetmp.mem), AMEM(devmoejobs.mem), AMEM(scratchhbq8.mem), AINT(outstride), AINT(nrg), AINT(cols), AMEM(s0), AMEM(s1), AMEM(s2), AMEM(s3), AMEM(s4), AMEM(s5), AMEM(s6), AMEM(s7), AMEM(buf_q4pair), AMEM(buf_log5e8) };
		cllaunch(k, name, 3, gsz, lsz, a, 16, NULL);
	} else if(kind == GPU_Z7_K128 || kind == GPU_D2_5H_K64){
		ClArg a[] = { AMEM(devmoetmp.mem), AMEM(devmoejobs.mem), AMEM(scratchhbq8.mem), AINT(outstride), AINT(nrg), AINT(cols), AMEM(s0), AMEM(s1), AMEM(s2), AMEM(s3), AMEM(s4), AMEM(s5), AMEM(s6), AMEM(s7), AMEM(buf_log5e8) };
		cllaunch(k, name, 3, gsz, lsz, a, 15, NULL);
	} else {
		ClArg a[] = { AMEM(devmoetmp.mem), AMEM(devmoejobs.mem), AMEM(scratchhbq8.mem), AINT(outstride), AINT(nrg), AINT(cols), AMEM(s0), AMEM(s1), AMEM(s2), AMEM(s3), AMEM(s4), AMEM(s5), AMEM(s6), AMEM(s7) };
		cllaunch(k, name, 3, gsz, lsz, a, 14, NULL);
	}
}

static void
moebuildtokcsr(int ntok, int tottoks, const int *hottoks, int *tokoff, int *tokcur, int *tokrows)
{
	int t, r;

	memset(tokoff, 0, (size_t)(ntok + 1) * sizeof(int));
	for(r = 0; r < tottoks; r++)
		tokoff[hottoks[r] + 1]++;
	for(t = 0; t < ntok; t++)
		tokoff[t + 1] += tokoff[t];
	memcpy(tokcur, tokoff, (size_t)ntok * sizeof(int));
	for(r = 0; r < tottoks; r++)
		tokrows[tokcur[hottoks[r]]++] = r;
}

void
gpumoeenqueue(int ntok, int nhot, int commit, int hasshared)
{
	static MoeJobMeta jobs[MOEMAXJOBS];
	static int *hosttokoff, *hosttokcur, *hosttokrows;
	static int hosttokcap, hostrowcap;
	GpuModelCfg *m = &gpumodel;
	int dmodel = moecache.dmodel, moedff = moecache.moedff;
	int tottoks = moecache.tottoks;
	int nsb, insb, j, njobs = 0, mask13 = 0, mask2 = 0, fused13;
	int nrg13 = moedff >> 4, nrg2 = dmodel >> 4;
	size_t outbytes;
	cl_int err;

	if(nhot <= 0 || tottoks <= 0)
		return;

	if(ntok + 1 > hosttokcap){
		int ncap = ntok + 1;
		int *no = realloc(hosttokoff, (size_t)ncap * sizeof(int));
		int *nc = realloc(hosttokcur, (size_t)ncap * sizeof(int));
		if(no == NULL || nc == NULL)
			return;
		hosttokoff = no;
		hosttokcur = nc;
		hosttokcap = ncap;
	}
	if(tottoks > hostrowcap){
		int *nr = realloc(hosttokrows, (size_t)tottoks * sizeof(int));
		if(nr == NULL)
			return;
		hosttokrows = nr;
		hostrowcap = tottoks;
	}
	moebuildtokcsr(ntok, tottoks, moecache.hottoks, hosttokoff, hosttokcur, hosttokrows);

	for(j = 0; j < nhot; j++){
		MoeHotJob *hj = &moecache.hot[j];
		MoeJobMeta base;
		int off, rem;

		base.w1 = (cl_ulong)(hj->slaboff + hj->off1);
		base.doff1 = (cl_ulong)hj->ew1.doff;
		base.w3 = (cl_ulong)(hj->slaboff + hj->off3);
		base.doff3 = (cl_ulong)hj->ew3.doff;
		base.w2 = (cl_ulong)(hj->slaboff + hj->off2);
		base.doff2 = (cl_ulong)hj->ew2.doff;
		base.kind1 = hj->ew1.kind;
		base.kind3 = hj->ew3.kind;
		base.kind2 = hj->ew2.kind;
		base.n128g1 = (hj->ew1.kind == GPU_D2_5H_K64) ? (hj->ew1.gsize >> 6) : (hj->ew1.gsize >> 7);
		base.ng1 = hj->ew1.ngroups;
		base.n128g2 = (hj->ew2.kind == GPU_D2_5H_K64) ? (hj->ew2.gsize >> 6) : (hj->ew2.gsize >> 7);
		base.ng2 = hj->ew2.ngroups;
		base.slab = hj->slab;
		mask13 |= (1 << hj->ew1.kind) | (1 << hj->ew3.kind);
		mask2 |= (1 << hj->ew2.kind);

		off = 0;
		rem = hj->nitems;
		while(rem > 0){
			int chunk = (rem > 16 && njobs + (nhot - j) < MOEMAXJOBS) ? 16 : rem;
			jobs[njobs] = base;
			jobs[njobs].tokoff = hj->tokoff + off;
			jobs[njobs].m = chunk;
			njobs++;
			off += chunk;
			rem -= chunk;
		}
	}

	/* Unfused grouped EW13 + swiglu_rht32_quant launches 4x more WGs (16*nhot vs 4*nhot)
	 * with half the register pressure, lifting Hot MoE BW +22-30% over grouped*ew13sw. */
	fused13 = 0;
	nsb = (moedff + 127) >> 7;
	insb = (dmodel + 127) >> 7;
	outbytes = (size_t)ntok * (size_t)dmodel * sizeof(float);

	pthread_mutex_lock(&gpulock);
	/* jobs[] already holds slab indices into moeslabs[]; pin slabs so scratch
	 * growth here cannot shrink a live slab and leave kernels reading buf_dummy. */
	moeslabpin = 1;
	arenamoebind(tottoks, moedff, dmodel, nsb, insb, !fused13, ntok > 1, 1);
	devbufensure(&devhotmoe, outbytes, CL_MEM_READ_WRITE);
	devbufensure(&devmoejobs, (size_t)njobs * sizeof(MoeJobMeta), CL_MEM_READ_WRITE);
	devbufensure(&devtokidx, (size_t)tottoks * sizeof(int), CL_MEM_READ_WRITE);
	devbufensure(&devtokoff, (size_t)(ntok + 1) * sizeof(int), CL_MEM_READ_WRITE);
	devbufensure(&devtokrows, (size_t)tottoks * sizeof(int), CL_MEM_READ_WRITE);
	devbufensure(&devtokw, (size_t)tottoks * sizeof(float), CL_MEM_READ_WRITE);
	moeslabpin = 0;

	err = clEnqueueWriteBuffer(gpuq, devmoejobs.mem, CL_FALSE, 0, (size_t)njobs * sizeof(MoeJobMeta), jobs, 0, NULL, NULL);
	err |= clEnqueueWriteBuffer(gpuq, devtokidx.mem, CL_FALSE, 0, (size_t)tottoks * sizeof(int), moecache.hottoks, 0, NULL, NULL);
	err |= clEnqueueWriteBuffer(gpuq, devtokoff.mem, CL_FALSE, 0, (size_t)(ntok + 1) * sizeof(int), hosttokoff, 0, NULL, NULL);
	err |= clEnqueueWriteBuffer(gpuq, devtokrows.mem, CL_FALSE, 0, (size_t)tottoks * sizeof(int), hosttokrows, 0, NULL, NULL);
	err |= clEnqueueWriteBuffer(gpuq, devtokw.mem, CL_FALSE, 0, (size_t)tottoks * sizeof(float), moecache.hotwts, 0, NULL, NULL);
	if(err != CL_SUCCESS){
		gpuwarn("gpumoeenqueue write", err);
		pthread_mutex_unlock(&gpulock);
		return;
	}
	if(gpuprofen && !gpuprof.active){
		moeprofdrain(0);
		{
			int next = (moeprof.head + 1) & (MOEPROFCAP - 1);
			if(next == moeprof.tail)
				moeprofdrain(1);
			clEnqueueMarkerWithWaitList(gpuq, 0, NULL, &moeprof.ev0[moeprof.head]);
		}
	}

	if(ntok > 1){
		int rowu32 = insb * (V3XACTSZ >> 2);
		size_t ggsz[2] = { ((size_t)rowu32 + 63) & ~63UL, (size_t)tottoks };
		size_t glsz[2] = { 64, 1 };
		{
			ClArg ga[] = { AMEM(devhotxq8.mem), AMEM(scratchx.mem), AMEM(devtokidx.mem), AINT(rowu32), AINT(tottoks) };
			cllaunch(kgatherq8all, "gatherq8all", 2, ggsz, glsz, ga, 5, NULL);
		}
	}

	gpuprof.bucket = GPROFMOEEW13;
	if(fused13){
		if(mask13 & (1 << GPU_Z7_K128))
			launchew13swkind(kgrz7ew13sw, "groupedz7ew13sw", GPU_Z7_K128, ntok == 1, nsb, dmodel, njobs);
		if(mask13 & (1 << GPU_D2_5H_K64))
			launchew13swkind(kgrd25hew13sw, "groupedd25hew13sw", GPU_D2_5H_K64, ntok == 1, nsb, dmodel, njobs);
		if(mask13 & (1 << GPU_Q4_K128))
			launchew13swkind(kgrq4ew13sw, "groupedq4ew13sw", GPU_Q4_K128, ntok == 1, nsb, dmodel, njobs);
		if(mask13 & (1 << GPU_Q8_K64))
			launchew13swkind(kgrq8ew13sw, "groupedq8ew13sw", GPU_Q8_K64, ntok == 1, nsb, dmodel, njobs);
	} else {
		if(mask13 & (1 << GPU_Z7_K128))
			launchew13kind(kgrz7ew13, "grouped_z7_ew13", GPU_Z7_K128, ntok == 1, moedff, nrg13, dmodel, njobs, NULL);
		if(mask13 & (1 << GPU_D2_5H_K64))
			launchew13kind(kgrd25hew13, "grouped_d25h_ew13", GPU_D2_5H_K64, ntok == 1, moedff, nrg13, dmodel, njobs, NULL);
		if(mask13 & (1 << GPU_Q4_K128))
			launchew13kind(kgrq4ew13, "grouped_q4_ew13", GPU_Q4_K128, ntok == 1, moedff, nrg13, dmodel, njobs, NULL);
		if(mask13 & (1 << GPU_Q8_K64))
			launchew13kind(kgrq8ew13, "grouped_q8_ew13", GPU_Q8_K64, ntok == 1, moedff, nrg13, dmodel, njobs, NULL);

		{
			size_t sgsz[2] = { (size_t)nsb * 32, (size_t)tottoks };
			size_t slsz[2] = { 32, 1 };
			ClArg a[] = { AMEM(scratchhbq8.mem), AMEM(scratchhb1.mem), AMEM(scratchhb3.mem), AINT(moedff) };
			cllaunch(k_swiglu_quant, "swiglu_rht32_quant", 2, sgsz, slsz, a, 4, NULL);
		}
	}

	gpuprof.bucket = GPROFMOEEW2;
	if(mask2 & (1 << GPU_Z7_K128))
		launchew2kind(kgrz7ew2, "grouped_z7_ew2", GPU_Z7_K128, dmodel, nrg2, moedff, njobs, NULL);
	if(mask2 & (1 << GPU_D2_5H_K64))
		launchew2kind(kgrd25hew2, "grouped_d25h_ew2", GPU_D2_5H_K64, dmodel, nrg2, moedff, njobs, NULL);
	if(mask2 & (1 << GPU_Q4_K128))
		launchew2kind(kgrq4ew2, "grouped_q4_ew2", GPU_Q4_K128, dmodel, nrg2, moedff, njobs, NULL);
	if(mask2 & (1 << GPU_Q8_K64))
		launchew2kind(kgrq8ew2, "grouped_q8_ew2", GPU_Q8_K64, dmodel, nrg2, moedff, njobs, NULL);

	if(commit){
		size_t cgsz[2] = { ((size_t)dmodel + 255) & ~255UL, (size_t)ntok };
		size_t clsz[2] = { 256, 1 };
		cl_mem shbuf = hasshared ? scratchshout.mem : buf_dummy;
		gpuprof.bucket = GPROFMOECOMMIT;
		if(m->hccount > 0){
			size_t hgsz[2] = { ((size_t)(dmodel >> 2) + 255) & ~255UL, (size_t)ntok };
			ClArg ca[] = { AMEM(devx.mem), AMEM(devmoetmp.mem), AMEM(devtokoff.mem), AMEM(devtokrows.mem), AMEM(devtokw.mem), AMEM(shbuf), AMEM(devshgate.mem), AMEM(devhcinj.mem), AINT(hasshared), AINT(dmodel), AINT(m->hccount), AINT(ntok) };
			gpuprof.nextbytes = (unsigned long long)tottoks * (unsigned long long)dmodel * 4ULL
				+ (unsigned long long)ntok * (2ULL * (unsigned long long)m->hccount + (hasshared ? 1ULL : 0ULL)) * (unsigned long long)dmodel * 4ULL;
			cllaunch(khcscatteraddcommit, "hcscatteraddcommit", 2, hgsz, clsz, ca, 12, NULL);
		} else {
			ClArg ca[] = { AMEM(devx.mem), AMEM(devmoetmp.mem), AMEM(devtokoff.mem), AMEM(devtokrows.mem), AMEM(devtokw.mem), AMEM(shbuf), AMEM(devshgate.mem), AINT(hasshared), AINT(dmodel), AINT(ntok) };
			cllaunch(kscatteraddcommit, "scatteraddcommit", 2, cgsz, clsz, ca, 10, NULL);
		}
	} else {
		size_t agsz[2] = { ((size_t)dmodel + 255) & ~255UL, (size_t)ntok };
		size_t alsz[2] = { 256, 1 };
		ClArg a[] = { AMEM(devhotmoe.mem), AMEM(devmoetmp.mem), AMEM(devtokoff.mem), AMEM(devtokrows.mem), AMEM(devtokw.mem), AINT(dmodel), AINT(ntok) };
		cllaunch(kscatteraddall, "scatteraddall", 2, agsz, alsz, a, 7, NULL);
	}
	if(gpuprofen && !gpuprof.active){
		clEnqueueMarkerWithWaitList(gpuq, 0, NULL, &moeprof.ev1[moeprof.head]);
		moeprof.head = (moeprof.head + 1) & (MOEPROFCAP - 1);
	}

	pthread_mutex_unlock(&gpulock);
}

static int
ensuremoepin(size_t need)
{
	int i;
	cl_int err;

	if(need <= moepin_cap && moepin_ptr[0] != NULL)
		return 1;
	for(i = 0; i < 2; i++){
		if(moepin_ptr[i] != NULL){
			clEnqueueUnmapMemObject(gpuq, moepin_buf[i], moepin_ptr[i], 0, NULL, NULL);
			moepin_ptr[i] = NULL;
		}
		if(moepin_buf[i] != NULL){
			clReleaseMemObject(moepin_buf[i]);
			moepin_buf[i] = NULL;
		}
	}
	moepin_cap = 0;
	for(i = 0; i < 2; i++){
		moepin_ptr[i] = (float*)gpupinalloc(CL_MEM_READ_ONLY, need, gpuq, CL_MAP_WRITE, &moepin_buf[i], &err);
		if(moepin_ptr[i] == NULL)
			return 0;
	}
	moepin_cap = need;
	return 1;
}

void
gpumoecommit(float *moedelta, float *shgate, int hasshared, int hascold, int hashot, int dmodel, int ntok)
{
	GpuModelCfg *m = &gpumodel;
	size_t mbytes = (size_t)ntok * (size_t)dmodel * sizeof(float);
	size_t gbytes = (size_t)ntok * sizeof(float);
	size_t gsz[2] = { ((size_t)dmodel + 255) & ~255UL, (size_t)ntok };
	size_t lsz[2] = { 256, 1 };
	cl_mem moebuf, hotbuf, shbuf;
	cl_int err;

	pthread_mutex_lock(&gpulock);
	gpuprof.bucket = GPROFMOECOMMIT;
	shbuf = hasshared ? scratchshout.mem : buf_dummy;
	hotbuf = hashot ? devhotmoe.mem : buf_dummy;
	if(hascold){
		devbufensure(&devmoe, mbytes, CL_MEM_READ_ONLY);
		if(ensuremoepin(mbytes)){
			int slot = moepin_idx++ & 1;
			memcpy(moepin_ptr[slot], moedelta, mbytes);
			err = clEnqueueWriteBuffer(gpuq, devmoe.mem, CL_FALSE, 0, mbytes, moepin_ptr[slot], 0, NULL, NULL);
		} else {
			err = clEnqueueWriteBuffer(gpuq, devmoe.mem, CL_FALSE, 0, mbytes, moedelta, 0, NULL, NULL);
		}
		if(err != CL_SUCCESS){
			gpuwarn("gpumoecommit write moe", err);
			pthread_mutex_unlock(&gpulock);
			return;
		}
		moebuf = devmoe.mem;
	} else {
		moebuf = buf_dummy;
	}
	devbufensure(&devshgate, gbytes, CL_MEM_READ_WRITE);
	if(hasshared && shgate != NULL){
		err = clEnqueueWriteBuffer(gpuq, devshgate.mem, CL_FALSE, 0, gbytes, shgate, 0, NULL, NULL);
		if(err != CL_SUCCESS){
			gpuwarn("gpumoecommit write shgate", err);
			pthread_mutex_unlock(&gpulock);
			return;
		}
	}
	if(m->hccount > 0){
		ClArg a[] = { AMEM(devx.mem), AMEM(moebuf), AMEM(hotbuf), AMEM(shbuf), AMEM(devshgate.mem), AMEM(devhcinj.mem), AINT(hasshared), AINT(hascold), AINT(hashot), AINT(dmodel), AINT(m->hccount), AINT(ntok) };
		cllaunch(k_hc_vec_add_moe_shared, "hc_vec_add_moe_shared", 2, gsz, lsz, a, 12, NULL);
	} else {
		ClArg a[] = { AMEM(devx.mem), AMEM(moebuf), AMEM(hotbuf), AMEM(shbuf), AMEM(devshgate.mem), AINT(hasshared), AINT(hascold), AINT(hashot), AINT(dmodel), AINT(ntok) };
		cllaunch(k_vec_add_moe_shared, "vec_add_moe_shared", 2, gsz, lsz, a, 10, NULL);
	}
	pthread_mutex_unlock(&gpulock);
}

static void
clsargmaxreduce(int na, int nb, int r0b, int ntok, int wantp1, int *argmaxout, float *p1out)
{
	int nparts = 128, r0a = 0, t, i;
	cl_mem o1 = (na > 0) ? scratcho1.mem : buf_dummy;
	cl_mem o2 = (nb > 0) ? scratcho2.mem : buf_dummy;
	float hmax[MAXBATCHTOK_GPU * 128], hsum[128];
	int hidx[MAXBATCHTOK_GPU * 128];
	size_t gsz[2] = { (size_t)nparts * 256, (size_t)ntok };
	size_t lsz[2] = { 256, 1 };
	ClArg ma[] = { AMEM(o1), AINT(na), AINT(r0a), AMEM(o2), AINT(nb), AINT(r0b), AMEM(dev_rmax), AMEM(dev_ridx) };
	cl_int err;

	assert(ntok <= MAXBATCHTOK_GPU);
	cllaunch(k_logits_max, "logits_reduce_max", 2, gsz, lsz, ma, 8, NULL);
	if(wantp1 && ntok == 1){
		size_t pgsz = (size_t)nparts * 256, plsz = 256;
		ClArg pa[] = { AMEM(o1), AINT(na), AMEM(o2), AINT(nb), AMEM(dev_rmax), AINT(nparts), AMEM(dev_rsum) };
		cllaunch(k_logits_p1, "logits_reduce_p1", 1, &pgsz, &plsz, pa, 7, NULL);
		gpuwdarm("clsargmax read", -1);
		err = clEnqueueReadBuffer(gpuq, dev_rmax, CL_FALSE, 0, (size_t)nparts * sizeof(float), hmax, 0, NULL, NULL);
		err |= clEnqueueReadBuffer(gpuq, dev_ridx, CL_FALSE, 0, (size_t)nparts * sizeof(int), hidx, 0, NULL, NULL);
		err |= clEnqueueReadBuffer(gpuq, dev_rsum, CL_TRUE, 0, (size_t)nparts * sizeof(float), hsum, 0, NULL, NULL);
		gpuwddisarm();
	} else {
		gpuwdarm("clsargmax batch read", -1);
		err = clEnqueueReadBuffer(gpuq, dev_rmax, CL_FALSE, 0, (size_t)ntok * (size_t)nparts * sizeof(float), hmax, 0, NULL, NULL);
		err |= clEnqueueReadBuffer(gpuq, dev_ridx, CL_TRUE, 0, (size_t)ntok * (size_t)nparts * sizeof(int), hidx, 0, NULL, NULL);
		gpuwddisarm();
	}
	if(err != CL_SUCCESS){
		gpuwarn("clsargmaxreduce read", err);
		return;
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
		argmaxout[t] = bi;
	}
	if(wantp1 && ntok == 1 && p1out != NULL){
		float sumexp = 0.0f;
		for(i = 0; i < nparts; i++)
			sumexp += hsum[i];
		*p1out = (sumexp > 0.0f) ? (1.0f / sumexp) : 1.0f;
	}
}

static void
clstopkreduce(int na, int nb, int r0b, int ntok, float *topkv, int *topki)
{
	int nparts = 64, r0a = 0;
	cl_mem o1 = (na > 0) ? scratcho1.mem : buf_dummy;
	cl_mem o2 = (nb > 0) ? scratcho2.mem : buf_dummy;
	size_t gsz[2] = { (size_t)nparts * 256, (size_t)ntok };
	size_t lsz[2] = { 256, 1 };
	size_t ncand = (size_t)ntok * (size_t)nparts * 4;
	ClArg ma[] = { AMEM(o1), AINT(na), AINT(r0a), AMEM(o2), AINT(nb), AINT(r0b), AMEM(dev_rmax), AMEM(dev_ridx) };
	cl_int err;

	assert(ntok <= MAXBATCHTOK_GPU);
	cllaunch(klogitstopk, "logitsreducetopk", 2, gsz, lsz, ma, 8, NULL);
	gpuwdarm("clstopk read", -1);
	err = clEnqueueReadBuffer(gpuq, dev_rmax, CL_FALSE, 0, ncand * sizeof(float), topkv, 0, NULL, NULL);
	err |= clEnqueueReadBuffer(gpuq, dev_ridx, CL_TRUE, 0, ncand * sizeof(int), topki, 0, NULL, NULL);
	gpuwddisarm();
	if(err != CL_SUCCESS)
		gpuwarn("clstopkreduce read", err);
}

void
gpufinalnormcls(int ismtp, int ntok, int r1a, int r0b, int r1b, int argmax, int wantp1, float *xbout, float *hcxout, float *logitsout, int *argmaxout, float *p1out, float *topkv, int *topki)
{
	GpuModelCfg *m = &gpumodel;
	int rmsid = ismtp ? m->mtpnorm : m->rmsfinal;
	int hcnorm = ismtp ? m->mtphcmixnorm : m->hcmixnorm;
	int hcdown = ismtp ? m->mtphcmixdown : m->hcmixdown;
	int hcup = ismtp ? m->mtphcmixup : m->hcmixup;
	int nsb = (m->dmodel + 127) >> 7;
	size_t xbbytes = (size_t)ntok * (size_t)m->dmodel * sizeof(float);
	int wantcls = (m->wcls > 0 && (r1a > 0 || r1b > r0b) &&
		(argmax == 1 ? argmaxout != NULL : argmax == 2 ? (topkv != NULL && topki != NULL) : logitsout != NULL));
	GpuTensor *gt;
	int na, nb;
	cl_mem_flags oflags;

	pthread_mutex_lock(&gpulock);
	gpuprof.bucket = GPROFCLS;
	if(!wantcls && ntok > 1){
		/* Prefill only consumes the last token (for logits + MTP h_t); reading all
		 * ntok tokens copied ~2.7 GiB over PCIe (~205 ms) and ran final norm on
		 * thousands of dead tokens. */
		size_t dimb = (size_t)m->dmodel * sizeof(float);
		size_t hcdimb = (m->hccount > 0) ? (size_t)m->hccount * (size_t)m->dmodel * sizeof(cl_ushort) : dimb;
		size_t lastoff = (size_t)(ntok - 1) * hcdimb;
		cl_buffer_region reg = { lastoff, hcdimb };
		cl_int serr = CL_SUCCESS;
		cl_mem xlast = clCreateSubBuffer(devx.mem, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &reg, &serr);
		if(serr != CL_SUCCESS)
			cldie("gpufinalnormcls subbuf", serr);
		devbufensure(&devxb, dimb, CL_MEM_READ_WRITE);
		devbufensure(&scratchx, (size_t)nsb * V3XACTSZ, CL_MEM_READ_WRITE);
		if(hcxout != NULL){
			assert(m->hccount > 0);
			clread(devx.mem, CL_FALSE, lastoff, hcdimb,
				hcxout + (size_t)(ntok - 1) * (size_t)m->hccount * (size_t)m->dmodel,
				"gpufinalnormcls read hcx last");
		}
		if(m->hccount > 0)
			enqhcread(devxb.mem, scratchx.mem, xlast, hcnorm, hcdown, hcup, 0, 1, xbout != NULL, 0);
		else
			enqrmsnorm(devxb.mem, scratchx.mem, xlast, rmsid, m->dmodel, m->eps, 1, xbout != NULL, 0);
		if(xbout != NULL)
			clread(devxb.mem, CL_FALSE, 0, dimb,
				xbout + (size_t)(ntok - 1) * (size_t)m->dmodel,
				"gpufinalnormcls read xb last");
		gpufinish("gpufinalnormcls clFinish");
		if(hcxout != NULL){
			float *dst = hcxout + (size_t)(ntok - 1) * (size_t)m->hccount * (size_t)m->dmodel;
			const uint16_t *src = (const uint16_t *)dst;
			size_t i = (size_t)m->hccount * (size_t)m->dmodel;
			while(i-- > 0){
				uint32_t u = (uint32_t)src[i] << 16;
				memcpy(&dst[i], &u, sizeof(float));
			}
		}
		clReleaseMemObject(xlast);
		pthread_mutex_unlock(&gpulock);
		return;
	}
	devbufensure(&devxb, xbbytes, CL_MEM_READ_WRITE);
	devbufensure(&scratchx, (size_t)ntok * (size_t)nsb * V3XACTSZ, CL_MEM_READ_WRITE);

	if(hcxout != NULL){
		assert(m->hccount > 0);
		clread(devx.mem, CL_FALSE, 0, (size_t)ntok * (size_t)m->hccount * (size_t)m->dmodel * sizeof(cl_ushort), hcxout, "gpufinalnormcls read hcx");
	}
	if(m->hccount > 0)
		enqhcread(devxb.mem, scratchx.mem, devx.mem, hcnorm, hcdown, hcup, 0, ntok, xbout != NULL, wantcls);
	else
		enqrmsnorm(devxb.mem, scratchx.mem, devx.mem, rmsid, m->dmodel, m->eps, ntok, xbout != NULL, wantcls);
	if(xbout != NULL)
		clread(devxb.mem, CL_FALSE, 0, xbbytes, xbout, "gpufinalnormcls read xb");
	if(!wantcls){
		gpufinish("gpufinalnormcls clFinish");
		if(hcxout != NULL){
			const uint16_t *src = (const uint16_t *)hcxout;
			size_t i = (size_t)ntok * (size_t)m->hccount * (size_t)m->dmodel;
			while(i-- > 0){
				uint32_t u = (uint32_t)src[i] << 16;
				memcpy(&hcxout[i], &u, sizeof(float));
			}
		}
		pthread_mutex_unlock(&gpulock);
		return;
	}

	gt = &gputensors[m->wcls - 1];
	na = r1a;
	nb = r1b - r0b;
	oflags = argmax ? CL_MEM_READ_WRITE : CL_MEM_WRITE_ONLY;
	clsgemmsplit(gt, ntok, 0, r1a, r0b, r1b, oflags);
	if(argmax == 1){
		clsargmaxreduce(na, nb, r0b, ntok, wantp1, argmaxout, p1out);
	} else if(argmax == 2){
		clstopkreduce(na, nb, r0b, ntok, topkv, topki);
	} else {
		clsreadsplit(logitsout, m->nvocab, ntok, 0, r1a, r0b, r1b);
	}
	if(hcxout != NULL){
		const uint16_t *src = (const uint16_t *)hcxout;
		size_t i = (size_t)ntok * (size_t)m->hccount * (size_t)m->dmodel;
		while(i-- > 0){
			uint32_t u = (uint32_t)src[i] << 16;
			memcpy(&hcxout[i], &u, sizeof(float));
		}
	}
	pthread_mutex_unlock(&gpulock);
}

void
gpudflashinit(GpuDFlashCfg *cfg)
{
	if(!gpuenabled || cfg == NULL || cfg->nlayers <= 0)
		return;
	pthread_mutex_lock(&gpulock);
	gpudflash = *cfg;
	free(gpudflashlayers);
	gpudflashlayers = calloc((size_t)cfg->nlayers, sizeof(GpuDFlashLayerCfg));
	pthread_mutex_unlock(&gpulock);
}

void
gpudflashlayerreg(int layer, GpuDFlashLayerCfg *lc)
{
	if(!gpuenabled || gpudflashlayers == NULL || layer < 0 || layer >= gpudflash.nlayers)
		return;
	pthread_mutex_lock(&gpulock);
	gpudflashlayers[layer] = *lc;
	pthread_mutex_unlock(&gpulock);
}

int
gpudflashready(void)
{
	return gpuenabled && gpudflash.nlayers > 0 && gpudflash.fc > 0 && gpudflashlayers != NULL;
}

static void
gpudflashctxrun(int *sessids, int *startpos, int *ntoks, int *tokoffs, int nbatch, int tot)
{
	GpuDFlashCfg *df = &gpudflash;
	GpuSession *gs;
	int dim, kvdim, tapdim, nsbtap, l, b;

	if(!gpudflashready() || nbatch <= 0 || tot <= 0)
		return;
	pthread_mutex_lock(&gpulock);
	gpuprof.bucket = GPROFDFLASH;
	dim = df->dmodel;
	kvdim = df->nkvheads * df->dhead;
	tapdim = df->ntargetlayers * dim;
	nsbtap = (tapdim + 127) >> 7;

	devbufensure(&devdfq8, (size_t)tot * (size_t)nsbtap * V3XACTSZ, CL_MEM_READ_WRITE);
	devbufensure(&devdfx, (size_t)tot * (size_t)dim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devdfxn, (size_t)tot * (size_t)dim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devdfk, (size_t)tot * (size_t)kvdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devdfv, (size_t)tot * (size_t)kvdim * sizeof(float), CL_MEM_READ_WRITE);

	enqquantv3(devdfq8.mem, devdftaps.mem, tapdim, tot);
	enqueuegemm(devdfx.mem, dim, &gputensors[df->fc - 1], devdfq8.mem, tot, 0, dim);
	enqrmsnorm(devdfxn.mem, devdfq8.mem, devdfx.mem, df->hidden_norm, dim, df->rmsnorm_eps, tot, 0, 1);

	for(l = 0; l < df->nlayers; l++){
		GpuDFlashLayerCfg *lc = &gpudflashlayers[l];
		cl_mem knbuf = gpubuf(lc->k_norm);
		size_t lsz[2] = { 32, 1 };

		enqueuegemm_qkv(devdfk.mem, kvdim, &gputensors[lc->wk - 1],
			devdfv.mem, kvdim, &gputensors[lc->wv - 1],
			buf_dummy, 0, NULL, devdfq8.mem, tot);
		for(b = 0; b < nbatch; b++){
			int bntok = (ntoks != NULL) ? ntoks[b] : 1;
			int tokoff = (tokoffs != NULL) ? tokoffs[b] : b;
			size_t gsz[2] = { 32, (size_t)bntok * (size_t)df->nkvheads };
			if(sessids[b] <= 0 || bntok <= 0)
				continue;
			gs = &gpusessions[sessids[b] - 1];
			if(!gs->used || gs->evicted || gs->df_kcache == NULL)
				continue;
			ClArg a[] = {
				AMEM(gs->df_kcache), AMEM(gs->df_vcache),
				AMEM(devdfk.mem), AMEM(devdfv.mem), AMEM(knbuf),
				AINT(l), AINT(df->nkvheads), AINT(df->dhead), AINT(df->sliding_window),
				AINT(startpos[b]), AINT(bntok), AFLT(df->rope_theta), AFLT(df->rmsnorm_eps), AINT(tokoff),
			};
			cllaunch(k_df_kv_norm_rope_store, "df_kv_norm_rope_store", 2, gsz, lsz, a, 14, NULL);
		}
	}
	pthread_mutex_unlock(&gpulock);
}

void
gpudflashctx(int sessid, int startpos, int ntok)
{
	int zero = 0;
	gpudflashctxrun(&sessid, &startpos, &ntok, &zero, 1, ntok);
}

void
gpudflashctxbatch(int *sessids, int *startpos, int *ntoks, int *tokoffs, int nbatch, int tot)
{
	gpudflashctxrun(sessids, startpos, ntoks, tokoffs, nbatch, tot);
}

static void
gpudflashdraftrun(int *sessids, float *xembed, int *ctxpos, int *blks, int nbatch, float *predhout, float *topkv, int *topki)
{
	GpuModelCfg *m = &gpumodel;
	GpuDFlashCfg *df = &gpudflash;
	GpuSession *gs;
	int dim, dff, qdim, kvdim, ngroups, projdim, nsbd, nsbf, l, b;
	int tot = 0, totpred = 0, tokoff, predoff;
	size_t xbytes;
	cl_int err;

	if(!gpudflashready() || nbatch <= 0)
		return;
	for(b = 0; b < nbatch; b++){
		if(sessids[b] <= 0 || blks[b] < 2)
			return;
		tot += blks[b];
		totpred += blks[b] - 1;
	}
	pthread_mutex_lock(&gpulock);
	/* sess_evict releases and NULLs every sessbufs slot (df_kcache/df_vcache
	 * included), so an evicted session's AMEM(gs->df_kcache) below would bind a
	 * NULL cl_mem into df_sw_attn/df_sw_attn_split. ctxrun guards per session;
	 * the draft token packing is all-or-nothing, so gate the whole call under
	 * the lock (the caller's gpudflashsessready/gpuspineready check model
	 * readiness, not GPU eviction state, and never reach this session's cache). */
	for(b = 0; b < nbatch; b++){
		gs = &gpusessions[sessids[b] - 1];
		if(!gs->used || gs->evicted || gs->df_kcache == NULL){
			/* Zero the host outputs dflashselect consumes unconditionally:
			 * a bail must not leave malloc'd garbage for topkfromcands to cast
			 * into unvalidated ids (OOB sel_succ read). id=0 / score=0 is a
			 * valid, verification-rejected draft - safe degradation, no UB. */
			memset(predhout, 0, (size_t)totpred * (size_t)df->dmodel * sizeof(float));
			memset(topkv, 0, (size_t)totpred * 256 * sizeof(float));
			memset(topki, 0, (size_t)totpred * 256 * sizeof(int));
			pthread_mutex_unlock(&gpulock);
			return;
		}
	}
	gpuprof.bucket = GPROFDFLASH;
	dim = df->dmodel;
	dff = df->dff;
	qdim = df->nheads * df->dhead;
	kvdim = df->nkvheads * df->dhead;
	ngroups = dim / df->conv_group_size;
	projdim = 2 * df->conv_k * ngroups;
	nsbd = (dim + 127) >> 7;
	nsbf = (dff + 127) >> 7;
	xbytes = (size_t)tot * (size_t)dim * sizeof(float);

	devbufensure(&devdfx, xbytes, CL_MEM_READ_WRITE);
	devbufensure(&devdfxn, xbytes, CL_MEM_READ_WRITE);
	devbufensure(&devdfxc, xbytes, CL_MEM_READ_WRITE);
	devbufensure(&devdfproj, (size_t)tot * (size_t)projdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devdfq, (size_t)tot * (size_t)qdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devdfk, (size_t)tot * (size_t)kvdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devdfv, (size_t)tot * (size_t)kvdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devdfa, (size_t)tot * (size_t)qdim * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devdfhb1, (size_t)tot * (size_t)dff * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devdfhb3, (size_t)tot * (size_t)dff * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devdfq8, (size_t)tot * (size_t)(nsbf > nsbd ? nsbf : nsbd) * V3XACTSZ, CL_MEM_READ_WRITE);

	err = clEnqueueWriteBuffer(gpuq, devdfx.mem, CL_FALSE, 0, xbytes, xembed, 0, NULL, NULL);
	if(err != CL_SUCCESS)
		gpuwarn("gpudflashdraft write x", err);

	for(l = 0; l < df->nlayers; l++){
		GpuDFlashLayerCfg *lc = &gpudflashlayers[l];
		cl_mem abase = gpubuf(lc->attn_conv_base);
		cl_mem mbase = gpubuf(lc->mlp_conv_base);
		cl_mem qnbuf = gpubuf(lc->q_norm);
		cl_mem knbuf = gpubuf(lc->k_norm);
		size_t ldim[2] = { 256, 1 };
		int zero = 0, one = 1;

		/* 1. input_layernorm + attn_conv.prepare */
		enqrmsnorm(devdfxn.mem, devdfq8.mem, devdfx.mem, lc->input_norm, dim, df->rmsnorm_eps, tot, 1, 1);
		enqueuegemm(devdfproj.mem, projdim, &gputensors[lc->attn_conv_proj - 1], devdfq8.mem, tot, 0, projdim);
		tokoff = 0;
		for(b = 0; b < nbatch; b++){
			int blk = blks[b];
			size_t gdim[2] = { ((size_t)dim + 255) & ~255UL, (size_t)blk };
			ClArg a[] = {
				AMEM(devdfxc.mem), AMEM(devdfxn.mem), AMEM(devdfproj.mem), AMEM(abase),
				AINT(dim), AINT(ngroups), AINT(df->conv_group_size), AINT(df->conv_k),
				AINT(zero), AINT(blk), AMEM(buf_dummy), AINT(zero), AINT(tokoff),
			};
			cllaunch(k_df_grouped_conv, "df_grouped_conv", 2, gdim, ldim, a, 13, NULL);
			tokoff += blk;
		}
		/* 2. QKV + QK-norm + RoPE + causal sliding-window attn + wo */
		enqquantv3(devdfq8.mem, devdfxc.mem, dim, tot);
		enqueuegemm_qkv(devdfq.mem, qdim, &gputensors[lc->wq - 1],
			devdfk.mem, kvdim, &gputensors[lc->wk - 1],
			devdfv.mem, kvdim, &gputensors[lc->wv - 1], devdfq8.mem, tot);
		tokoff = 0;
		for(b = 0; b < nbatch; b++){
			int blk = blks[b];
			int cp = ctxpos[b];
			size_t gr[2] = { 32, (size_t)blk * (size_t)(df->nheads + df->nkvheads) };
			size_t lr[2] = { 32, 1 };
			ClArg a[] = {
				AMEM(devdfq.mem), AMEM(devdfk.mem), AMEM(qnbuf), AMEM(knbuf),
				AINT(df->nheads), AINT(df->nkvheads), AINT(df->dhead),
				AINT(cp), AINT(blk), AFLT(df->rope_theta), AFLT(df->rmsnorm_eps), AINT(tokoff),
			};
			cllaunch(k_df_qkv_norm_rope, "df_qkv_norm_rope", 2, gr, lr, a, 12, NULL);
			tokoff += blk;
		}
		tokoff = 0;
		for(b = 0; b < nbatch; b++){
			int blk = blks[b];
			int cp = ctxpos[b];
			int jmin = cp - df->sliding_window + 1;
			int ctxlen;
			gs = &gpusessions[sessids[b] - 1];
			if(jmin < 0) jmin = 0;
			ctxlen = cp - jmin;
			if(ctxlen > 128){
				int chunk = 64;
				int nsplits = (ctxlen + chunk - 1) / chunk;
				int ntb = (blk + 7) >> 3;
				size_t pmlsz = (size_t)blk * (size_t)df->nheads * (size_t)nsplits * 2UL * sizeof(float);
				size_t posz  = (size_t)blk * (size_t)df->nheads * (size_t)nsplits * (size_t)df->dhead * sizeof(float);
				size_t gsz[3] = { 32, (size_t)(ntb * df->nheads) * 8UL, (size_t)nsplits };
				size_t lsz[3] = { 32, 8, 1 };
				size_t gr2[2] = { 32, (size_t)blk * (size_t)df->nheads };
				size_t lr2[2] = { 32, 1 };

				devbufensure(&devattnml, pmlsz, CL_MEM_READ_WRITE);
				devbufensure(&devattnacc, posz, CL_MEM_READ_WRITE);
				{
					ClArg as[] = {
						AMEM(devattnacc.mem), AMEM(devattnml.mem), AMEM(devdfq.mem),
						AMEM(gs->df_kcache), AMEM(gs->df_vcache),
						AINT(l), AINT(df->nheads), AINT(df->nkvheads), AINT(df->dhead),
						AINT(df->sliding_window), AINT(cp), AINT(blk),
						AINT(jmin), AINT(chunk), AINT(nsplits), AINT(tokoff),
					};
					cllaunch(k_df_sw_attn_split, "df_sw_attn_split", 3, gsz, lsz, as, 16, NULL);
				}
				{
					ClArg ar[] = {
						AMEM(devdfa.mem), AMEM(devdfq.mem), AMEM(devdfk.mem), AMEM(devdfv.mem),
						AMEM(devattnacc.mem), AMEM(devattnml.mem),
						AINT(df->nheads), AINT(df->nkvheads), AINT(df->dhead),
						AINT(blk), AINT(nsplits), AINT(df->is_causal), AINT(tokoff),
					};
					cllaunch(k_df_sw_attn_reduce, "df_sw_attn_reduce", 2, gr2, lr2, ar, 13, NULL);
				}
			} else {
				size_t ga[2] = { 32, (size_t)blk * (size_t)df->nheads };
				size_t la[2] = { 32, 1 };
				ClArg a[] = {
					AMEM(devdfa.mem), AMEM(devdfq.mem), AMEM(devdfk.mem), AMEM(devdfv.mem),
					AMEM(gs->df_kcache), AMEM(gs->df_vcache),
					AINT(l), AINT(df->nheads), AINT(df->nkvheads), AINT(df->dhead),
					AINT(df->sliding_window), AINT(cp), AINT(blk), AINT(df->is_causal), AINT(tokoff),
				};
				cllaunch(k_df_sw_attn, "df_sw_attn", 2, ga, la, a, 15, NULL);
			}
			tokoff += blk;
		}
		enqquantv3(devdfq8.mem, devdfa.mem, qdim, tot);
		enqueuegemm(devdfxc.mem, dim, &gputensors[lc->wo - 1], devdfq8.mem, tot, 0, dim);
		/* 3. attn_conv.finish + residual add -> devdfx */
		tokoff = 0;
		for(b = 0; b < nbatch; b++){
			int blk = blks[b];
			size_t gdim[2] = { ((size_t)dim + 255) & ~255UL, (size_t)blk };
			ClArg a[] = {
				AMEM(devdfx.mem), AMEM(devdfxc.mem), AMEM(devdfproj.mem), AMEM(abase),
				AINT(dim), AINT(ngroups), AINT(df->conv_group_size), AINT(df->conv_k),
				AINT(one), AINT(blk), AMEM(devdfx.mem), AINT(one), AINT(tokoff),
			};
			cllaunch(k_df_grouped_conv, "df_grouped_conv", 2, gdim, ldim, a, 13, NULL);
			tokoff += blk;
		}
		/* 4. post_attn_norm + mlp_conv.prepare */
		enqrmsnorm(devdfxn.mem, devdfq8.mem, devdfx.mem, lc->post_attn_norm, dim, df->rmsnorm_eps, tot, 1, 1);
		enqueuegemm(devdfproj.mem, projdim, &gputensors[lc->mlp_conv_proj - 1], devdfq8.mem, tot, 0, projdim);
		tokoff = 0;
		for(b = 0; b < nbatch; b++){
			int blk = blks[b];
			size_t gdim[2] = { ((size_t)dim + 255) & ~255UL, (size_t)blk };
			ClArg a[] = {
				AMEM(devdfxc.mem), AMEM(devdfxn.mem), AMEM(devdfproj.mem), AMEM(mbase),
				AINT(dim), AINT(ngroups), AINT(df->conv_group_size), AINT(df->conv_k),
				AINT(zero), AINT(blk), AMEM(buf_dummy), AINT(zero), AINT(tokoff),
			};
			cllaunch(k_df_grouped_conv, "df_grouped_conv", 2, gdim, ldim, a, 13, NULL);
			tokoff += blk;
		}
		/* 5. MLP (w1, w3, swiglu+quant, w2) */
		enqquantv3(devdfq8.mem, devdfxc.mem, dim, tot);
		enqueuegemm_qkv(devdfhb1.mem, dff, &gputensors[lc->w1 - 1],
			devdfhb3.mem, dff, &gputensors[lc->w3 - 1],
			buf_dummy, 0, NULL, devdfq8.mem, tot);
		{
			size_t gsw[2] = { (size_t)nsbf * 32UL, (size_t)tot };
			size_t lsw[2] = { 32, 1 };
			ClArg a[] = { AMEM(devdfq8.mem), AMEM(devdfhb1.mem), AMEM(devdfhb3.mem), AINT(dff) };
			cllaunch(k_swiglu_quant, "swiglu_rht32_quant", 2, gsw, lsw, a, 4, NULL);
		}
		enqueuegemm(devdfxc.mem, dim, &gputensors[lc->w2 - 1], devdfq8.mem, tot, 0, dim);
		/* 6. mlp_conv.finish + residual add -> devdfx */
		tokoff = 0;
		for(b = 0; b < nbatch; b++){
			int blk = blks[b];
			size_t gdim[2] = { ((size_t)dim + 255) & ~255UL, (size_t)blk };
			ClArg a[] = {
				AMEM(devdfx.mem), AMEM(devdfxc.mem), AMEM(devdfproj.mem), AMEM(mbase),
				AINT(dim), AINT(ngroups), AINT(df->conv_group_size), AINT(df->conv_k),
				AINT(one), AINT(blk), AMEM(devdfx.mem), AINT(one), AINT(tokoff),
			};
			cllaunch(k_df_grouped_conv, "df_grouped_conv", 2, gdim, ldim, a, 13, NULL);
			tokoff += blk;
		}
	}

	/* Final norm + fused V3 quantize; read back slots 1..blk-1 per session and pack their Q8 activations into scratchx. */
	enqrmsnorm(devdfxn.mem, devdfq8.mem, devdfx.mem, df->norm, dim, df->rmsnorm_eps, tot, 1, 1);
	devbufensure(&scratchx, (size_t)totpred * (size_t)nsbd * V3XACTSZ, CL_MEM_READ_WRITE);
	tokoff = 0;
	predoff = 0;
	for(b = 0; b < nbatch; b++){
		int blk = blks[b];
		int npred = blk - 1;
		err = clEnqueueReadBuffer(gpuq, devdfxn.mem, CL_FALSE, (size_t)(tokoff + 1) * (size_t)dim * sizeof(float),
			(size_t)npred * (size_t)dim * sizeof(float), predhout + (size_t)predoff * (size_t)dim, 0, NULL, NULL);
		if(err != CL_SUCCESS)
			gpuwarn("gpudflashdraft read predh", err);
		err = clEnqueueCopyBuffer(gpuq, devdfq8.mem, scratchx.mem,
			(size_t)(tokoff + 1) * (size_t)nsbd * V3XACTSZ,
			(size_t)predoff * (size_t)nsbd * V3XACTSZ,
			(size_t)npred * (size_t)nsbd * V3XACTSZ, 0, NULL, NULL);
		if(err != CL_SUCCESS)
			gpuwarn("gpudflashdraft copy q8", err);
		tokoff += blk;
		predoff += npred;
	}
	clsgemmsplit(&gputensors[m->wcls - 1], totpred, 0, m->nvocab, 0, 0, CL_MEM_READ_WRITE);
	clstopkreduce(m->nvocab, 0, 0, totpred, topkv, topki);
	pthread_mutex_unlock(&gpulock);
}

void
gpudflashdraft(int sessid, float *xembed, int ctxpos, int blk, float *predhout, float *topkv, int *topki)
{
	gpudflashdraftrun(&sessid, xembed, &ctxpos, &blk, 1, predhout, topkv, topki);
}

void
gpudflashdraftbatch(int *sessids, float *xembed, int *ctxpos, int *blks, int nbatch, float *predhout, float *topkv, int *topki)
{
	gpudflashdraftrun(sessids, xembed, ctxpos, blks, nbatch, predhout, topkv, topki);
}

/* ---------- Chonk GPU spine (isolated from Qwen4/Llama paths) ---------- */

enum { MAXCHONKTENSORS = 2048, MAXCHONKSESS = 16 };

typedef struct ChonkBuf ChonkBuf;
struct ChonkBuf {
	cl_mem mem;
	cl_mem signs;	/* LM6 per-tensor RHT signs (F32 [cols]) */
	int isf32;
	long long bytes;
};

typedef struct ChonkSess ChonkSess;
struct ChonkSess {
	int used, capseq;
	cl_mem wrstreams, gdpstate, gdpconv;
	cl_mem idxcache;
	float *hostk, *hostv;
};

static GpuChonkCfg chcfg;
static GpuChonkLayerCfg *chlayers;
static ChonkBuf chtensors[MAXCHONKTENSORS];
static int nchtensors;
static ChonkSess chsess[MAXCHONKSESS];
static cl_program chprog;
static cl_kernel chk_gemv_bf16, chk_gemv_f32, chk_gemv_q8k64;
static cl_kernel chk_clamped_relu2, chk_vec_add, chk_moe_w1_relu2, chk_moe_w2_sum, chk_moe_w1_relu2_d, chk_moe_w2_sum_d;
static cl_kernel chk_moe_pf_w1_relu2, chk_moe_pf_w2, chk_moe_pf_reduce, chk_quant32_i8;
static cl_kernel chk_conv1d_qkv, chk_gdp, chk_dsa_score, chk_attn, chk_attn_split, chk_attn_merge;
static cl_kernel chk_gemv_q4g64, chk_rhtfwd_lamq, chk_gemv_lm6, chk_moe_rtr_w1_relu2, chk_moe_rtr_w2_sum;
static cl_kernel chk_gemm_q4g64_xmx, chk_gemm_lm6_xmx;
static cl_kernel chk_moe_rtr_pf_w1_xmx, chk_moe_rtr_pf_w2_xmx;
static int ch_lamq_mode;
static cl_mem ch_lamq_cblm6, ch_lamq_cbrtr, ch_lamq_paley12, ch_lamq_s768, ch_lamq_s4096;
static cl_mem ch_lamq_cblm6_bf16, ch_lamq_cbrtr_bf16;
static cl_mem ch_lamq_xrot, ch_lamq_ehrot;
static cl_mem ch_lamq_xrot_b;
static size_t ch_lamq_xrot_bcap;
static cl_mem ch_lamq_xrot_src, ch_lamq_xrot_sg;
static int ch_lamq_xrot_cols, ch_lamq_xrot_nt;
static cl_mem ch_lamq_slbuf, ch_lamq_wtbuf;
static cl_mem chp_rtr_xrot1, chp_rtr_eh, chp_rtr_hrot, chp_rtr_meout;
static cl_mem chp_rtr_etok, chp_rtr_ewt, chp_rtr_tslot, chp_rtr_stage[2];
static size_t chp_rtr_xrot1_cap, chp_rtr_meout_cap, chp_rtr_idx_cap;
static int *ch_lamq_slotrate;
static cl_mem ch_lamq_slotrate_gpu;
static cl_mem ch_aopart, ch_ampart, ch_alpart;
static int ch_ansplit = 64;
static cl_mem ch_kstage, ch_vstage, ch_knew, ch_vnew, ch_kvpin, ch_selstage;
static float *ch_kvpinptr;
static int ch_kvstagecap, ch_kvnewcap, ch_selhostcap, ch_selstagecap;
static int *ch_selhost, *ch_kvremap, *ch_kvuniq;
static int ch_kvremapcap, ch_kvuniqcap;
static cl_kernel chk_rht32_q8_b, chk_gemm_q8k64, chk_gemm_q8k64_s, chk_gemm_bf16, chk_gemm_bf16_s, chk_gemm_f32;
static cl_kernel chk_wr_init_b, chk_wr_read_rms_b, chk_wr_write_b, chk_rmsnorm_b;
static cl_kernel chk_conv1d_qkv_pf, chk_gdp_pf, chk_gdp_chunk_prep, chk_gdp_chunk_state, chk_gdp_onorm_pf, chk_layernorm_b, chk_attn_pf;
static cl_kernel chk_dsa_score_pf, chk_dsa_topk_pf, chk_attn_sparse_pf;
static int chready;

static int chpf_maxb;
static cl_mem chp_wr, chp_u, chp_xnorm, chp_scnorm;
static cl_mem chp_gq, chp_gk, chp_gv, chp_ggate, chp_gdecay, chp_gbeta, chp_gy;
static cl_mem chp_gw, chp_gu, chp_gqdec, chp_gkdec, chp_gqk, chp_gglast;
static int chp_gdp_mt;
static cl_event chpf_evdma[2], chpf_evcomp[2], chpf_rev[2];
static cl_mem chpf_ring_mem[2];
static unsigned char *chpf_ring[2];
static cl_mem chp_act, chp_eoff, chp_ecnt, chp_etok, chp_ewt, chp_tslot, chp_meh_csr, chp_meout_csr;
static cl_mem chp_tile_ai, chp_tile_jb;
static int chp_tile_cap;
static cl_mem chp_mxq1, chp_mxd1, chp_mxq2, chp_mxd2;
static int chp_moe_maxb, chp_moe_maxp;
static cl_mem chp_aq, chp_aattno, chp_aqin, chp_aiq, chp_aiw, chp_dfh;
static cl_mem chp_dsa_sc, chp_dsa_sel;
static int chp_dsa_sc_cap, chp_dsa_sel_cap;
static cl_mem chp_mglog, chp_mlatx, chp_mlatsum, chp_msh, chp_mtmp;
static cl_mem chp_xqs, chp_xds, chp_xxsums, chp_xsrc;
static int chp_xcols;

static cl_mem ch_u, ch_xnorm, ch_scnorm, ch_gq, ch_gk, ch_gv, ch_ggate, ch_gdecay, ch_gbeta, ch_gy;
static cl_mem ch_aq, ch_aattno, ch_aqin, ch_aiq, ch_aiw, ch_asc, ch_asel, ch_dfh;
static cl_mem ch_mglog, ch_mlatx, ch_mlatsum, ch_mlatsum_gpu, ch_meh, ch_moe_offs, ch_moe_wts, ch_msh, ch_mtmp, ch_logits, ch_xrht, ch_xrht_src;
static cl_mem ch_xqs, ch_xds, ch_xxsums;
static int ch_xrht_cols;
enum { CHVER_MAX = 4 };
static int ch_ver_active, ch_ver_nt;
static cl_mem ch_ver_st[CHVER_MAX - 1], ch_ver_cv[CHVER_MAX - 1], ch_ver_logits, ch_ver_hotsum, ch_ver_meh;

enum { MAXCHSLABS = 8 };
static cl_mem chmoeslabs[MAXCHSLABS];
static long long chmoeslabbytes[MAXCHSLABS];
static int chmoenslabs, chmoeperslab;
static int chmoeinitnslabs, chmoeinitcap;
static int chmoecap, chmoeused, chmoenl, chmoene, chmoelat, chmoedff;
static long long chmoew1b, chmoew2b, chmoestride;
static int *chmoeslot, *chmoehits, *chmoeslotkey;
static long long chmoehitcnt, chmoetotcnt;
static int ch_asccap;

enum {
	CHP_RHT = 0, CHP_GEMM_Q8, CHP_GEMM_BF16, CHP_GEMM_F32,
	CHP_CONV1D, CHP_GDP, CHP_GDP_PREP, CHP_GDP_STATE, CHP_LN, CHP_DSA, CHP_ATTN, CHP_WR_R, CHP_WR_W,
	CHP_MOE_W1, CHP_MOE_W2, CHP_MOE_RED,
	CHP_NK
};
static const char *chpfprofnames[CHP_NK] = {
	"rht32_q8_b", "gemm_q8k64", "gemm_bf16", "gemm_f32",
	"conv1d_pf", "gdp_pf", "gdp_prep", "gdp_state", "layernorm_b", "dsa_score", "attn_off", "wr_read", "wr_write",
	"moe_pf_w1", "moe_pf_w2", "moe_pf_red"
};
static unsigned long long chpfprofns[CHP_NK];
static int chpfprofcnt[CHP_NK];

static cl_int
chenqprof(int kind, cl_kernel k, cl_uint wdim, const size_t *gsz, const size_t *lsz)
{
	cl_event ev = NULL;
	cl_int err;
	if(!gpuprofen)
		return clEnqueueNDRangeKernel(gpuq, k, wdim, NULL, gsz, lsz, 0, NULL, NULL);
	err = clEnqueueNDRangeKernel(gpuq, k, wdim, NULL, gsz, lsz, 0, NULL, &ev);
	if(err == CL_SUCCESS && ev != NULL){
		cl_ulong t0 = 0, t1 = 0;
		clWaitForEvents(1, &ev);
		if(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, NULL) == CL_SUCCESS &&
		   clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, NULL) == CL_SUCCESS &&
		   t1 >= t0){
			chpfprofns[kind] += (unsigned long long)(t1 - t0);
			chpfprofcnt[kind]++;
		}
		clReleaseEvent(ev);
	}
	return err;
}

static cl_int
chlaunch(int kind, cl_kernel k, const char *name, cl_uint wdim, const size_t *gsz, const size_t *lsz, const ClArg *args, int nargs)
{
	cl_int err = CL_SUCCESS;
	int i;

	for(i = 0; i < nargs; i++)
		err |= clSetKernelArg(k, (cl_uint)i, args[i].sz, args[i].val);
	if(err != CL_SUCCESS){
		gpuwarn(name, err);
		return err;
	}
	err = (kind >= 0) ? chenqprof(kind, k, wdim, gsz, lsz) : clEnqueueNDRangeKernel(gpuq, k, wdim, NULL, gsz, lsz, 0, NULL, NULL);
	if(err != CL_SUCCESS)
		gpuwarn(name, err);
	return err;
}

static void
chbuildprog(void)
{
	const char *src = chonk_ocl_src;
	cl_int err;

	if(chprog != NULL)
		return;
	chprog = clCreateProgramWithSource(gpuctx, 1, &src, NULL, &err);
	if(err != CL_SUCCESS)
		cldie("chonk clCreateProgramWithSource", err);
	err = clBuildProgram(chprog, 1, &gpudev, "-cl-std=CL3.0", NULL, NULL);
	if(err != CL_SUCCESS){
		size_t logsz = 0;
		char *log;
		clGetProgramBuildInfo(chprog, gpudev, CL_PROGRAM_BUILD_LOG, 0, NULL, &logsz);
		log = malloc(logsz + 1);
		if(log != NULL){
			clGetProgramBuildInfo(chprog, gpudev, CL_PROGRAM_BUILD_LOG, logsz, log, NULL);
			log[logsz] = '\0';
			fprintf(stderr, "gpu_ocl: chonk build log:\n%s\n", log);
			free(log);
		}
		cldie("chonk clBuildProgram", err);
	}
#define CHK(var, name) do { var = clCreateKernel(chprog, name, &err); if(err != CL_SUCCESS) cldie("chonk kernel " name, err); } while(0)
	CHK(chk_gemv_bf16, "ch_gemv_bf16");
	CHK(chk_gemv_f32, "ch_gemv_f32");
	CHK(chk_gemv_q8k64, "ch_gemv_q8k64");
	CHK(chk_clamped_relu2, "ch_clamped_relu2");
	CHK(chk_vec_add, "ch_vec_add");
	CHK(chk_moe_w1_relu2, "ch_moe_w1_relu2");
	CHK(chk_moe_w2_sum, "ch_moe_w2_sum");
	CHK(chk_moe_w1_relu2_d, "ch_moe_w1_relu2_d");
	CHK(chk_moe_w2_sum_d, "ch_moe_w2_sum_d");
	CHK(chk_moe_pf_w1_relu2, "ch_moe_pf_w1_relu2");
	CHK(chk_moe_pf_w2, "ch_moe_pf_w2");
	CHK(chk_moe_pf_reduce, "ch_moe_pf_reduce");
	CHK(chk_quant32_i8, "ch_quant32_i8");
	CHK(chk_conv1d_qkv, "ch_conv1d_qkv");
	CHK(chk_gdp, "ch_gdp_step");
	CHK(chk_dsa_score, "ch_dsa_score");
	CHK(chk_attn, "ch_attn_step");
	CHK(chk_attn_split, "ch_attn_split");
	CHK(chk_attn_merge, "ch_attn_merge");
	CHK(chk_gemv_q4g64, "ch_gemv_q4g64");
	CHK(chk_rhtfwd_lamq, "ch_rhtfwd_lamq");
	CHK(chk_gemv_lm6, "ch_gemv_lm6");
	CHK(chk_moe_rtr_w1_relu2, "ch_moe_rtr_w1_relu2");
	CHK(chk_moe_rtr_w2_sum, "ch_moe_rtr_w2_sum");
	CHK(chk_gemm_q4g64_xmx, "ch_gemm_q4g64_xmx");
	CHK(chk_gemm_lm6_xmx, "ch_gemm_lm6_xmx");
	CHK(chk_moe_rtr_pf_w1_xmx, "ch_moe_rtr_pf_w1_xmx");
	CHK(chk_moe_rtr_pf_w2_xmx, "ch_moe_rtr_pf_w2_xmx");
	CHK(chk_rht32_q8_b, "ch_rht32_q8_b");
	CHK(chk_gemm_q8k64, "ch_gemm_q8k64");
	CHK(chk_gemm_q8k64_s, "ch_gemm_q8k64_s");
	CHK(chk_gemm_bf16, "ch_gemm_bf16");
	CHK(chk_gemm_bf16_s, "ch_gemm_bf16_s");
	CHK(chk_gemm_f32, "ch_gemm_f32");
	CHK(chk_wr_init_b, "ch_wr_init_b");
	CHK(chk_wr_read_rms_b, "ch_wr_read_rms_b");
	CHK(chk_wr_write_b, "ch_wr_write_b");
	CHK(chk_rmsnorm_b, "ch_rmsnorm_b");
	CHK(chk_conv1d_qkv_pf, "ch_conv1d_qkv_pf");
	CHK(chk_gdp_pf, "ch_gdp_pf");
	CHK(chk_gdp_chunk_prep, "ch_gdp_chunk_prep");
	CHK(chk_gdp_chunk_state, "ch_gdp_chunk_state");
	CHK(chk_gdp_onorm_pf, "ch_gdp_onorm_pf");
	CHK(chk_layernorm_b, "ch_layernorm_b");
	CHK(chk_attn_pf, "ch_attn_pf");
	CHK(chk_dsa_score_pf, "ch_dsa_score_pf");
	CHK(chk_dsa_topk_pf, "ch_dsa_topk_pf");
	CHK(chk_attn_sparse_pf, "ch_attn_sparse_pf");
#undef CHK
}

static cl_mem
chmem(int id)
{
	return (id > 0 && id <= nchtensors) ? chtensors[id - 1].mem : NULL;
}

static int
chf32(int id)
{
	return (id > 0 && id <= nchtensors) ? (chtensors[id - 1].isf32 == 1) : 0;
}

static int
chkind(int id)
{
	return (id > 0 && id <= nchtensors) ? chtensors[id - 1].isf32 : 0;
}

int
gpuchonkupload(int kind, long long nbytes, void *src)
{
	ChonkBuf *cb;
	int id;

	if(!gpuenabled || src == NULL || nbytes <= 0 || nchtensors >= MAXCHONKTENSORS)
		return 0;
	pthread_mutex_lock(&gpulock);
	cb = &chtensors[nchtensors];
	cb->mem = clbufnew(CL_MEM_READ_WRITE, (size_t)nbytes, NULL, "chonk upload alloc");
	cb->isf32 = kind;
	cb->bytes = nbytes;
	if(clwrite(cb->mem, CL_FALSE, 0, (size_t)nbytes, src, "chonk upload write") < 0){
		clReleaseMemObject(cb->mem);
		cb->mem = NULL;
		pthread_mutex_unlock(&gpulock);
		return 0;
	}
	id = ++nchtensors;
	pthread_mutex_unlock(&gpulock);
	return id;
}

int
gpuchonkupload_lm6(long long nbytes, void *src, int cols, float *signs)
{
	ChonkBuf *cb;
	int id;

	if(!gpuenabled || src == NULL || signs == NULL || nbytes <= 0 || cols <= 0 || nchtensors >= MAXCHONKTENSORS)
		return 0;
	pthread_mutex_lock(&gpulock);
	cb = &chtensors[nchtensors];
	cb->mem = clbufnew(CL_MEM_READ_WRITE, (size_t)nbytes, NULL, "chonk lm6 alloc");
	cb->signs = clbufnew(CL_MEM_READ_WRITE, (size_t)cols * 4, NULL, "chonk lm6 signs alloc");
	cb->isf32 = 4;
	cb->bytes = nbytes;
	if(clwrite(cb->mem, CL_FALSE, 0, (size_t)nbytes, src, "chonk lm6 write") < 0 ||
	   clwrite(cb->signs, CL_FALSE, 0, (size_t)cols * 4, signs, "chonk lm6 signs write") < 0){
		clReleaseMemObject(cb->mem);
		clReleaseMemObject(cb->signs);
		cb->mem = NULL;
		cb->signs = NULL;
		pthread_mutex_unlock(&gpulock);
		return 0;
	}
	id = ++nchtensors;
	pthread_mutex_unlock(&gpulock);
	return id;
}

void
gpuchonklamqinit(float *cblm6, float *cbrtr, float *paley12, float *signs768, float *signs4096)
{
	unsigned short lm6bf[64], rtrbf[4096];
	int i;

	if(!gpuenabled)
		return;
	for(i = 0; i < 64; i++){
		unsigned int u;
		memcpy(&u, &cblm6[i], 4);
		lm6bf[i] = (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
	}
	for(i = 0; i < 4096; i++){
		unsigned int u;
		memcpy(&u, &cbrtr[i], 4);
		rtrbf[i] = (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
	}
	pthread_mutex_lock(&gpulock);
	if(!ch_lamq_cblm6){
		ch_lamq_cblm6 = clbufnew(CL_MEM_READ_WRITE, 64 * 4, NULL, "lamq cblm6");
		ch_lamq_cbrtr = clbufnew(CL_MEM_READ_WRITE, 4096 * 4, NULL, "lamq cbrtr");
		ch_lamq_cblm6_bf16 = clbufnew(CL_MEM_READ_ONLY, 64 * 2, NULL, "lamq cblm6 bf16");
		ch_lamq_cbrtr_bf16 = clbufnew(CL_MEM_READ_ONLY, 4096 * 2, NULL, "lamq cbrtr bf16");
		ch_lamq_paley12 = clbufnew(CL_MEM_READ_WRITE, 144 * 4, NULL, "lamq paley12");
		ch_lamq_s768 = clbufnew(CL_MEM_READ_WRITE, 768 * 4, NULL, "lamq s768");
		ch_lamq_s4096 = clbufnew(CL_MEM_READ_WRITE, 4096 * 4, NULL, "lamq s4096");
		ch_lamq_xrot = clbufnew(CL_MEM_READ_WRITE, 4096 * 4, NULL, "lamq xrot");
		ch_lamq_ehrot = clbufnew(CL_MEM_READ_WRITE, 16 * 4096 * 4, NULL, "lamq ehrot");
		ch_lamq_slbuf = clbufnew(CL_MEM_READ_ONLY, 512 * 16 * sizeof(int), NULL, "lamq sl");
		ch_lamq_wtbuf = clbufnew(CL_MEM_READ_ONLY, 512 * 16 * sizeof(float), NULL, "lamq wt");
	}
	clwrite(ch_lamq_cblm6, CL_FALSE, 0, 64 * 4, cblm6, "lamq cblm6 wr");
	clwrite(ch_lamq_cbrtr, CL_FALSE, 0, 4096 * 4, cbrtr, "lamq cbrtr wr");
	clwrite(ch_lamq_cblm6_bf16, CL_TRUE, 0, 64 * 2, lm6bf, "lamq cblm6 bf16 wr");
	clwrite(ch_lamq_cbrtr_bf16, CL_TRUE, 0, 4096 * 2, rtrbf, "lamq cbrtr bf16 wr");
	clwrite(ch_lamq_paley12, CL_FALSE, 0, 144 * 4, paley12, "lamq paley12 wr");
	clwrite(ch_lamq_s768, CL_FALSE, 0, 768 * 4, signs768, "lamq s768 wr");
	clwrite(ch_lamq_s4096, CL_FALSE, 0, 4096 * 4, signs4096, "lamq s4096 wr");
	ch_lamq_mode = 1;
	pthread_mutex_unlock(&gpulock);
}

int
gpuchonkinit(GpuChonkCfg *cfg)
{
	int d, qdim, kdim, vdim, odim;

	if(!gpuenabled || cfg == NULL || cfg->nlayers <= 0 || cfg->dhead > 256 || cfg->nres > 8)
		return -1;
	pthread_mutex_lock(&gpulock);
	chbuildprog();
	chcfg = *cfg;
	free(chlayers);
	chlayers = calloc((size_t)cfg->nlayers, sizeof(GpuChonkLayerCfg));
	d = cfg->dmodel;
	qdim = cfg->gdp_nqk * cfg->gdp_dk;
	kdim = qdim * cfg->gdp_nh;
	vdim = cfg->gdp_nv * cfg->gdp_dv * cfg->gdp_nh;
	odim = cfg->gdp_nv * cfg->gdp_dv;

	ch_u = clbufnew(CL_MEM_READ_WRITE, (size_t)d * 4, NULL, "ch_u");
	ch_xnorm = clbufnew(CL_MEM_READ_WRITE, (size_t)d * 4, NULL, "ch_xnorm");
	ch_scnorm = clbufnew(CL_MEM_READ_WRITE, (size_t)d * 4, NULL, "ch_scnorm");
	ch_gq = clbufnew(CL_MEM_READ_WRITE, (size_t)qdim * 4, NULL, "ch_gq");
	ch_gk = clbufnew(CL_MEM_READ_WRITE, (size_t)kdim * 4, NULL, "ch_gk");
	ch_gv = clbufnew(CL_MEM_READ_WRITE, (size_t)vdim * 4, NULL, "ch_gv");
	ch_ggate = clbufnew(CL_MEM_READ_WRITE, (size_t)odim * 4, NULL, "ch_ggate");
	ch_gdecay = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->gdp_nv * 4, NULL, "ch_gdecay");
	ch_gbeta = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->gdp_nv * cfg->gdp_nh * 4, NULL, "ch_gbeta");
	ch_gy = clbufnew(CL_MEM_READ_WRITE, (size_t)odim * 4, NULL, "ch_gy");
	ch_aq = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->nheads * cfg->dhead * 4, NULL, "ch_aq");
	ch_aattno = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->nheads * cfg->dhead * 4, NULL, "ch_aattno");
	ch_aqin = clbufnew(CL_MEM_READ_WRITE, (size_t)d * 4, NULL, "ch_aqin");
	ch_aiq = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->dsa_nheads * cfg->dsa_dhead * 4, NULL, "ch_aiq");
	ch_aiw = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->dsa_nheads * 4, NULL, "ch_aiw");
	ch_aopart = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->nheads * (size_t)ch_ansplit * (size_t)cfg->dhead * 4, NULL, "ch_aopart");
	ch_ampart = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->nheads * (size_t)ch_ansplit * 4, NULL, "ch_ampart");
	ch_alpart = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->nheads * (size_t)ch_ansplit * 4, NULL, "ch_alpart");
	ch_asel = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->dsa_topk * 4, NULL, "ch_asel");
	ch_dfh = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->dff * 4, NULL, "ch_dfh");
	ch_mglog = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->nexperts * 4, NULL, "ch_mglog");
	ch_mlatx = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->moe_lat * 4, NULL, "ch_mlatx");
	ch_mlatsum = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->moe_lat * 4, NULL, "ch_mlatsum");
	ch_mlatsum_gpu = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->moe_lat * 4, NULL, "ch_mlatsum_gpu");
	ch_moe_offs = clbufnew(CL_MEM_READ_WRITE, 32 * sizeof(cl_ulong), NULL, "ch_moe_offs");
	ch_moe_wts = clbufnew(CL_MEM_READ_WRITE, 32 * sizeof(float), NULL, "ch_moe_wts");
	ch_msh = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->shared_dff * 4, NULL, "ch_msh");
	ch_mtmp = clbufnew(CL_MEM_READ_WRITE, (size_t)d * 4, NULL, "ch_mtmp");
	ch_logits = clbufnew(CL_MEM_READ_WRITE, (size_t)cfg->nvocab * 4, NULL, "ch_logits");
	{
		int maxc = d;
		if(cfg->dff > maxc) maxc = cfg->dff;
		if(cfg->shared_dff > maxc) maxc = cfg->shared_dff;
		if(odim > maxc) maxc = odim;
		if(cfg->nheads * cfg->dhead > maxc) maxc = cfg->nheads * cfg->dhead;
		if(cfg->moe_lat > maxc) maxc = cfg->moe_lat;
		ch_xrht = clbufnew(CL_MEM_READ_WRITE, (size_t)maxc * 4, NULL, "ch_xrht");
		ch_xqs = clbufnew(CL_MEM_READ_WRITE, (size_t)maxc, NULL, "ch_xqs");
		ch_xds = clbufnew(CL_MEM_READ_WRITE, (size_t)((maxc + 63) >> 6) * 4, NULL, "ch_xds");
		ch_xxsums = clbufnew(CL_MEM_READ_WRITE, (size_t)((maxc + 63) >> 6) * 4, NULL, "ch_xxsums");
	}
	chready = 1;
	pthread_mutex_unlock(&gpulock);
	return 0;
}

void
gpuchonklayerreg(int layer, GpuChonkLayerCfg *lc)
{
	if(!chready || layer < 0 || layer >= chcfg.nlayers || lc == NULL)
		return;
	pthread_mutex_lock(&gpulock);
	chlayers[layer] = *lc;
	pthread_mutex_unlock(&gpulock);
}

int
gpuchonkready(void)
{
	return gpuenabled && chready;
}

int
gpuchonksessionalloc(void)
{
	int i;

	if(!chready)
		return -1;
	pthread_mutex_lock(&gpulock);
	for(i = 0; i < MAXCHONKSESS; i++){
		if(!chsess[i].used){
			chsess[i].used = 1;
			chsess[i].capseq = 0;
			pthread_mutex_unlock(&gpulock);
			return i;
		}
	}
	pthread_mutex_unlock(&gpulock);
	return -1;
}

void
gpuchonksessionfree(int sessid)
{
	ChonkSess *cs;

	if(sessid < 0 || sessid >= MAXCHONKSESS)
		return;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	if(cs->wrstreams) clReleaseMemObject(cs->wrstreams);
	if(cs->gdpstate) clReleaseMemObject(cs->gdpstate);
	if(cs->gdpconv) clReleaseMemObject(cs->gdpconv);
	if(cs->idxcache) clReleaseMemObject(cs->idxcache);
	free(cs->hostk);
	free(cs->hostv);
	memset(cs, 0, sizeof(*cs));
	pthread_mutex_unlock(&gpulock);
}

static void chsessensure(ChonkSess *cs, int needpos);

int
gpuchonksnapsave(int sessid, int pos, void *wr, void *st, void *cv, void *kbuf, void *vbuf, void *idxbuf)
{
	ChonkSess *cs;
	int qdim, kdim, vdim, cdim, f;
	size_t wrsz, stsz, cvsz, krow, kcaprow, irow, icaprow;

	if(sessid < 0 || sessid >= MAXCHONKSESS || pos < 0)
		return -1;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	if(!cs->used || cs->wrstreams == NULL || pos > cs->capseq){
		pthread_mutex_unlock(&gpulock);
		return -1;
	}
	qdim = chcfg.gdp_nqk * chcfg.gdp_dk;
	kdim = qdim * chcfg.gdp_nh;
	vdim = chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_nh;
	cdim = qdim + kdim + vdim;
	wrsz = (size_t)chcfg.nres * chcfg.dmodel * 4;
	stsz = (size_t)chcfg.ngdp * chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_dk * 4;
	cvsz = (size_t)chcfg.ngdp * cdim * (chcfg.gdp_convk - 1) * 4;

	gpufinish("gpuchonksnapsave");
	if(clread(cs->wrstreams, CL_TRUE, 0, wrsz, wr, "chsnap wr") < 0
	|| clread(cs->gdpstate, CL_TRUE, 0, stsz, st, "chsnap st") < 0
	|| clread(cs->gdpconv, CL_TRUE, 0, cvsz, cv, "chsnap cv") < 0){
		pthread_mutex_unlock(&gpulock);
		return -1;
	}
	if(pos > 0){
		krow = (size_t)pos * chcfg.dhead * 4;
		kcaprow = (size_t)cs->capseq * chcfg.dhead * 4;
		irow = (size_t)pos * chcfg.dsa_dhead * 4;
		icaprow = (size_t)cs->capseq * chcfg.dsa_dhead * 4;
		for(f = 0; f < chcfg.nfull; f++){
			if(cs->hostk != NULL && kbuf != NULL)
				memcpy((unsigned char*)kbuf + (size_t)f * krow, (unsigned char*)cs->hostk + (size_t)f * kcaprow, krow);
			if(cs->hostv != NULL && vbuf != NULL)
				memcpy((unsigned char*)vbuf + (size_t)f * krow, (unsigned char*)cs->hostv + (size_t)f * kcaprow, krow);
			if(clread(cs->idxcache, CL_TRUE, (size_t)f * icaprow, irow, (unsigned char*)idxbuf + (size_t)f * irow, "chsnap idx") < 0){
				pthread_mutex_unlock(&gpulock);
				return -1;
			}
		}
	}
	pthread_mutex_unlock(&gpulock);
	return 0;
}

int
gpuchonksnaprestore(int sessid, int pos, void *wr, void *st, void *cv, void *kbuf, void *vbuf, void *idxbuf)
{
	ChonkSess *cs;
	int qdim, kdim, vdim, cdim, f;
	size_t wrsz, stsz, cvsz, krow, kcaprow, irow, icaprow;

	if(sessid < 0 || sessid >= MAXCHONKSESS || pos < 0)
		return -1;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	chsessensure(cs, pos > 0 ? pos : 1);
	qdim = chcfg.gdp_nqk * chcfg.gdp_dk;
	kdim = qdim * chcfg.gdp_nh;
	vdim = chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_nh;
	cdim = qdim + kdim + vdim;
	wrsz = (size_t)chcfg.nres * chcfg.dmodel * 4;
	stsz = (size_t)chcfg.ngdp * chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_dk * 4;
	cvsz = (size_t)chcfg.ngdp * cdim * (chcfg.gdp_convk - 1) * 4;

	gpufinish("gpuchonksnaprestore");
	if(clwrite(cs->wrstreams, CL_TRUE, 0, wrsz, wr, "chrest wr") < 0
	|| clwrite(cs->gdpstate, CL_TRUE, 0, stsz, st, "chrest st") < 0
	|| clwrite(cs->gdpconv, CL_TRUE, 0, cvsz, cv, "chrest cv") < 0){
		pthread_mutex_unlock(&gpulock);
		return -1;
	}
	if(pos > 0){
		krow = (size_t)pos * chcfg.dhead * 4;
		kcaprow = (size_t)cs->capseq * chcfg.dhead * 4;
		irow = (size_t)pos * chcfg.dsa_dhead * 4;
		icaprow = (size_t)cs->capseq * chcfg.dsa_dhead * 4;
		for(f = 0; f < chcfg.nfull; f++){
			if(cs->hostk != NULL && kbuf != NULL)
				memcpy((unsigned char*)cs->hostk + (size_t)f * kcaprow, (unsigned char*)kbuf + (size_t)f * krow, krow);
			if(cs->hostv != NULL && vbuf != NULL)
				memcpy((unsigned char*)cs->hostv + (size_t)f * kcaprow, (unsigned char*)vbuf + (size_t)f * krow, krow);
			if(clwrite(cs->idxcache, CL_TRUE, (size_t)f * icaprow, irow, (unsigned char*)idxbuf + (size_t)f * irow, "chrest idx") < 0){
				pthread_mutex_unlock(&gpulock);
				return -1;
			}
		}
	}
	pthread_mutex_unlock(&gpulock);
	return 0;
}

static void
chgemv(cl_mem out, int tid, cl_mem x, int rows, int cols)
{
	int kd = chkind(tid);
	cl_kernel k = (kd == 2) ? chk_gemv_q8k64 : ((kd == 1) ? chk_gemv_f32 : chk_gemv_bf16);
	cl_mem w = chmem(tid);
	cl_mem xin = x;
	size_t lsz, gsz;

	if(kd == 3){
		/* Q4_G64: 1 subgroup/row, 8 subgroups/WG */
		lsz = 128;
		gsz = (size_t)((rows + 7) >> 3) * lsz;
		{
			ClArg a[] = { AMEM(out), AMEM(w), AMEM(x), AINT(rows), AINT(cols) };
			chlaunch(CHP_GEMM_Q8, chk_gemv_q4g64, "ch_gemv_q4g64", 1, &gsz, &lsz, a, 5);
		}
		if(out == ch_xrht_src) ch_xrht_src = NULL;
		return;
	}
	if(kd == 4){
		/* LM6: forward RHT in SLM + coalesced codebook GEMV with cblm6 in SLM */
		cl_mem sg = chtensors[tid - 1].signs;
		size_t rl = 256, rg = 256;
		int zero = 0;
		ClArg ra[] = { AMEM(ch_lamq_xrot), AMEM(x), AMEM(sg), AMEM(ch_lamq_paley12), AINT(cols), AINT(zero), AINT(zero) };
		if(chlaunch(CHP_RHT, chk_rhtfwd_lamq, "ch_rhtfwd_lamq", 1, &rg, &rl, ra, 7) != CL_SUCCESS)
			return;
		lsz = 128;
		gsz = (size_t)((rows + 7) >> 3) * lsz;
		{
			ClArg ga[] = { AMEM(out), AMEM(w), AMEM(ch_lamq_xrot), AMEM(ch_lamq_cblm6), AINT(rows), AINT(cols) };
			chlaunch(CHP_GEMM_Q8, chk_gemv_lm6, "ch_gemv_lm6", 1, &gsz, &lsz, ga, 6);
		}
		if(out == ch_xrht_src) ch_xrht_src = NULL;
		return;
	}
	if(kd == 2){
		int nrg = (rows + 15) >> 4;
		if(x != ch_xrht_src || cols != ch_xrht_cols){
			int nb64 = cols >> 6;
			size_t rl[2] = { 64, 1 }, rg[2] = { (size_t)nb64 * 64, 1 };
			ClArg ra[] = { AMEM(ch_xqs), AMEM(ch_xds), AMEM(ch_xxsums), AMEM(x), AINT(nb64), AINT(cols) };
			if(chlaunch(CHP_RHT, chk_rht32_q8_b, "chk_rht32_q8_b", 2, rg, rl, ra, 6) != CL_SUCCESS)
				return;
			ch_xrht_src = x;
			ch_xrht_cols = cols;
		}
		lsz = 64;
		gsz = (size_t)nrg * lsz;
		{
			ClArg ga[] = { AMEM(out), AMEM(w), AMEM(ch_xqs), AMEM(ch_xds), AMEM(ch_xxsums), AINT(rows), AINT(cols) };
			chlaunch(CHP_GEMM_Q8, k, "chgemv", 1, &gsz, &lsz, ga, 7);
		}
		if(out == ch_xrht_src) ch_xrht_src = NULL;
		return;
	} else if(kd == 0){
		lsz = 128;
		gsz = (size_t)((rows + 7) >> 3) * lsz;
	} else {
		lsz = 256;
		gsz = (size_t)rows * lsz;
	}
	{
		ClArg a[] = { AMEM(out), AMEM(w), AMEM(xin), AINT(rows), AINT(cols) };
		chlaunch(kd == 0 ? CHP_GEMM_BF16 : CHP_GEMM_F32, k, "chgemv", 1, &gsz, &lsz, a, 5);
	}
	if(out == ch_xrht_src) ch_xrht_src = NULL;
}

static void
chwrreadrms(cl_mem out, cl_mem streams, int rtid, int wtid, int nres, int d, float eps)
{
	cl_mem rm = chmem(rtid), wm = chmem(wtid);
	int rf = chf32(rtid), wf = chf32(wtid);
	size_t lsz[2] = { 256, 1 }, gsz[2] = { 256, 1 };
	ClArg a[] = { AMEM(out), AMEM(streams), AMEM(rm), AINT(rf), AMEM(wm), AINT(wf), AINT(nres), AINT(d), AFLT(eps) };

	chlaunch(CHP_WR_R, chk_wr_read_rms_b, "chwrreadrms", 2, gsz, lsz, a, 9);
	if(out == ch_xrht_src) ch_xrht_src = NULL;
}

static void
chwrwrite(cl_mem streams, cl_mem u, int wtid, int rettid, int nres, int d)
{
	cl_mem wm = chmem(wtid), rm = chmem(rettid);
	int wf = chf32(wtid), rf = chf32(rettid);
	size_t gsz[2] = { (size_t)d, 1 };
	ClArg a[] = { AMEM(streams), AMEM(u), AMEM(wm), AINT(wf), AMEM(rm), AINT(rf), AINT(nres), AINT(d) };

	chlaunch(CHP_WR_W, chk_wr_write_b, "chwrwrite", 2, gsz, NULL, a, 8);
}

static void
chrmsnorm(cl_mem out, cl_mem in, int wtid, int d, float eps)
{
	cl_mem wm = chmem(wtid);
	int wf = chf32(wtid);
	size_t lsz[2] = { 256, 1 }, gsz[2] = { 256, 1 };
	ClArg a[] = { AMEM(out), AMEM(in), AMEM(wm), AINT(wf), AINT(d), AFLT(eps) };

	chlaunch(-1, chk_rmsnorm_b, "chrmsnorm", 2, gsz, lsz, a, 6);
	if(out == ch_xrht_src) ch_xrht_src = NULL;
}

static void
chlayernorm(cl_mem out, cl_mem in, int wtid, int btid, int n, float eps)
{
	cl_mem wm = chmem(wtid), bm = chmem(btid);
	int wf = chf32(wtid), bf = chf32(btid);
	size_t lsz[2] = { 256, 1 }, gsz[2] = { 256, 1 };
	cl_ulong zero = 0;
	ClArg a[] = { AMEM(out), AU64(zero), AMEM(in), AU64(zero), AMEM(wm), AINT(wf), AMEM(bm), AINT(bf), AINT(n), AFLT(eps) };

	chlaunch(-1, chk_layernorm_b, "chlayernorm", 2, gsz, lsz, a, 10);
}

static void
chcrelu2(cl_mem x, int n, float clampv)
{
	size_t gsz = (size_t)n;
	ClArg a[] = { AMEM(x), AINT(n), AFLT(clampv) };

	chlaunch(-1, chk_clamped_relu2, "chcrelu2", 1, &gsz, NULL, a, 3);
	if(x == ch_xrht_src) ch_xrht_src = NULL;
}

static void
chkvstageensure(int minrows)
{
	int hd = chcfg.dhead;
	int need = (minrows < 16384) ? 16384 : minrows;
	if(chcfg.dsa_topk > need)
		need = chcfg.dsa_topk;
	if(need > ch_kvstagecap){
		cl_int err = CL_SUCCESS;
		size_t bsz = (size_t)need * (size_t)hd * 4;
		if(ch_kvpin != NULL && ch_kvpinptr != NULL){
			clEnqueueUnmapMemObject(gpuq, ch_kvpin, ch_kvpinptr, 0, NULL, NULL);
			ch_kvpinptr = NULL;
		}
		if(ch_kvpin != NULL) clReleaseMemObject(ch_kvpin);
		if(ch_kstage != NULL) clReleaseMemObject(ch_kstage);
		if(ch_vstage != NULL) clReleaseMemObject(ch_vstage);
		ch_kstage = clbufnew(CL_MEM_READ_WRITE, bsz, NULL, "ch kstage");
		ch_vstage = clbufnew(CL_MEM_READ_WRITE, bsz, NULL, "ch vstage");
		ch_kvpinptr = (float*)gpupinalloc(CL_MEM_READ_WRITE, bsz * 2, gpuq, CL_MAP_WRITE, &ch_kvpin, &err);
		if(ch_kvpinptr == NULL)
			cldie("ch kvpin alloc", err);
		ch_kvstagecap = need;
	}
}

static void
chkvnewensure(int minrows)
{
	int hd = chcfg.dhead;
	if(minrows > ch_kvnewcap){
		size_t bsz = (size_t)minrows * (size_t)hd * 4;
		if(ch_knew != NULL) clReleaseMemObject(ch_knew);
		if(ch_vnew != NULL) clReleaseMemObject(ch_vnew);
		ch_knew = clbufnew(CL_MEM_READ_WRITE, bsz, NULL, "ch knew");
		ch_vnew = clbufnew(CL_MEM_READ_WRITE, bsz, NULL, "ch vnew");
		ch_kvnewcap = minrows;
	}
}

static void
chselhostensure(int nints)
{
	if(nints > ch_selhostcap){
		free(ch_selhost);
		ch_selhost = (int*)malloc((size_t)nints * sizeof(int));
		if(ch_selhost == NULL)
			cldie("ch selhost alloc", CL_OUT_OF_HOST_MEMORY);
		ch_selhostcap = nints;
	}
}

static void
chselstageensure(int nints)
{
	if(nints > ch_selstagecap){
		if(ch_selstage != NULL) clReleaseMemObject(ch_selstage);
		ch_selstage = clbufnew(CL_MEM_READ_WRITE, (size_t)nints * sizeof(int), NULL, "ch selstage");
		ch_selstagecap = nints;
	}
}

static void
chkvpushrows(const float *hk, const float *hv, const int *rows, int nrows, int hd)
{
	size_t rowb = (size_t)hd * 4;
	size_t half = (size_t)ch_kvstagecap * (size_t)hd;
	size_t totb = (size_t)nrows * rowb;
	int i;
	cl_int err;
	if(nrows <= 0)
		return;
	if(rows == NULL){
		memcpy(ch_kvpinptr, hk, totb);
		memcpy(ch_kvpinptr + half, hv, totb);
	} else {
		for(i = 0; i < nrows; i++){
			int pj = rows[i];
			memcpy(ch_kvpinptr + (size_t)i * (size_t)hd, hk + (size_t)pj * (size_t)hd, rowb);
			memcpy(ch_kvpinptr + half + (size_t)i * (size_t)hd, hv + (size_t)pj * (size_t)hd, rowb);
		}
	}
	err = clEnqueueCopyBuffer(gpuq, ch_kvpin, ch_kstage, 0, 0, totb, 0, NULL, NULL);
	err |= clEnqueueCopyBuffer(gpuq, ch_kvpin, ch_vstage, half * 4, 0, totb, 0, NULL, NULL);
	if(err != CL_SUCCESS)
		gpuwarn("chkvpushrows copy", err);
	/* Ensure DMA completes before the caller reuses ch_kvpinptr on the next layer/chunk. */
	clFinish(gpuq);
}

static void
chsessensure(ChonkSess *cs, int needpos)
{
	int qdim = chcfg.gdp_nqk * chcfg.gdp_dk;
	int kdim = qdim * chcfg.gdp_nh;
	int vdim = chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_nh;
	int cdim = qdim + kdim + vdim;

	if(cs->wrstreams == NULL){
		float z = 0.0f;
		size_t stsz = (size_t)chcfg.ngdp * chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_dk * 4;
		size_t cvsz = (size_t)chcfg.ngdp * cdim * (chcfg.gdp_convk - 1) * 4;
		cs->wrstreams = clbufnew(CL_MEM_READ_WRITE, (size_t)chcfg.nres * chcfg.dmodel * 4, NULL, "ch wrstreams");
		cs->gdpstate = clbufnew(CL_MEM_READ_WRITE, stsz, NULL, "ch gdpstate");
		cs->gdpconv = clbufnew(CL_MEM_READ_WRITE, cvsz, NULL, "ch gdpconv");
		clEnqueueFillBuffer(gpuq, cs->gdpstate, &z, 4, 0, stsz, 0, NULL, NULL);
		clEnqueueFillBuffer(gpuq, cs->gdpconv, &z, 4, 0, cvsz, 0, NULL, NULL);
		cs->used = 1;
	}
	chkvstageensure(chcfg.dsa_topk);
	chkvnewensure(1);
	if(needpos > cs->capseq){
		int ncap = cs->capseq ? cs->capseq : 1024;
		size_t kbsz, ibsz;
		float *nhk, *nhv;
		cl_mem ni;
		if(needpos <= 32768){
			while(ncap < needpos) ncap *= 2;
		} else {
			ncap = (needpos + 8191) & ~8191;
		}
		kbsz = (size_t)chcfg.nfull * (size_t)ncap * (size_t)chcfg.dhead * 4;
		ibsz = (size_t)chcfg.nfull * (size_t)ncap * (size_t)chcfg.dsa_dhead * 4;
		chmoecacheshrink((long long)ibsz);
		nhk = (float*)malloc(kbsz);
		nhv = (float*)malloc(kbsz);
		if(nhk == NULL || nhv == NULL){
			free(nhk);
			free(nhv);
			cldie("ch host kv alloc", CL_OUT_OF_HOST_MEMORY);
		}
		ni = clbufnew(CL_MEM_READ_WRITE, ibsz, NULL, "ch idxcache");
		if(cs->capseq > 0){
			int f;
			size_t krow = (size_t)cs->capseq * (size_t)chcfg.dhead * 4;
			size_t nkrow = (size_t)ncap * (size_t)chcfg.dhead * 4;
			size_t irow = (size_t)cs->capseq * (size_t)chcfg.dsa_dhead * 4;
			size_t nirow = (size_t)ncap * (size_t)chcfg.dsa_dhead * 4;
			for(f = 0; f < chcfg.nfull; f++){
				memcpy((unsigned char*)nhk + (size_t)f * nkrow, (unsigned char*)cs->hostk + (size_t)f * krow, krow);
				memcpy((unsigned char*)nhv + (size_t)f * nkrow, (unsigned char*)cs->hostv + (size_t)f * krow, krow);
				clEnqueueCopyBuffer(gpuq, cs->idxcache, ni, (size_t)f * irow, (size_t)f * nirow, irow, 0, NULL, NULL);
			}
			free(cs->hostk);
			free(cs->hostv);
			clReleaseMemObject(cs->idxcache);
		}
		cs->hostk = nhk;
		cs->hostv = nhv;
		cs->idxcache = ni;
		cs->capseq = ncap;
	}
	if(needpos > ch_asccap){
		if(ch_asc) clReleaseMemObject(ch_asc);
		ch_asccap = (needpos < 1024) ? 1024 : needpos * 2;
		ch_asc = clbufnew(CL_MEM_READ_WRITE, (size_t)ch_asccap * 4, NULL, "ch_asc");
	}
}

void
gpuchonkstepstart(int sessid, float *embed, int needpos)
{
	ChonkSess *cs;
	size_t gsz = (size_t)chcfg.dmodel;

	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS)
		return;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	chsessensure(cs, needpos);
	clwrite(ch_u, CL_FALSE, 0, (size_t)chcfg.dmodel * 4, embed, "ch embed write");
	ch_xrht_src = NULL;
	size_t gsz2[2] = { gsz, 1 };
	ClArg a[] = { AMEM(cs->wrstreams), AMEM(ch_u), AINT(chcfg.nres), AINT(chcfg.dmodel) };
	chlaunch(-1, chk_wr_init_b, "chk_wr_init_b", 2, gsz2, NULL, a, 4);
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkattn(int sessid, int layer, int pos)
{
	ChonkSess *cs;
	GpuChonkLayerCfg *lc;
	cl_int err;

	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS || layer < 0 || layer >= chcfg.nlayers)
		return;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	lc = &chlayers[layer];
	chwrreadrms(ch_xnorm, cs->wrstreams, lc->wr_aread, lc->rmsatt, chcfg.nres, chcfg.dmodel, chcfg.rmsnormeps);
	if(lc->is_moe)
		chwrreadrms(ch_scnorm, cs->wrstreams, lc->lat_reader, lc->lat_prenorm, chcfg.nres, chcfg.dmodel, chcfg.rmsnormeps);
	if(lc->type == 1){
		int qdim = chcfg.gdp_nqk * chcfg.gdp_dk;
		int kdim = qdim * chcfg.gdp_nh;
		int vdim = chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_nh;
		int odim = chcfg.gdp_nv * chcfg.gdp_dv;
		int cdim = qdim + kdim + vdim;
		int K = chcfg.gdp_convk;
		size_t cvbase = (size_t)lc->gidx * cdim * (K - 1) * 4;
		cl_buffer_region rcv = { cvbase, (size_t)cdim * (K - 1) * 4 };
		cl_mem cqv = clCreateSubBuffer(cs->gdpconv, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rcv, &err);
		if(err != CL_SUCCESS) gpuwarn("ch subbuf cqv", err);
		cl_buffer_region rst = { (size_t)lc->gidx * chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_dk * 4,
			(size_t)chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_dk * 4 };
		cl_mem cst = clCreateSubBuffer(cs->gdpstate, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rst, &err);
		if(err != CL_SUCCESS) gpuwarn("ch subbuf cst", err);
		cl_mem qcm = chmem(lc->gdp_qconv), kcm = chmem(lc->gdp_kconv), vcm = chmem(lc->gdp_vconv);
		int qcf = chf32(lc->gdp_qconv), kcf = chf32(lc->gdp_kconv), vcf = chf32(lc->gdp_vconv);
		cl_mem am = chmem(lc->gdp_alog), dm = chmem(lc->gdp_dtbias), om = chmem(lc->gdp_onorm);
		int af = chf32(lc->gdp_alog), df = chf32(lc->gdp_dtbias), of = chf32(lc->gdp_onorm);
		size_t cgsz = (size_t)cdim;
		size_t lsz = 128, gsz = (size_t)chcfg.gdp_nv * 128;

		chgemv(ch_gq, lc->gdp_wq, ch_xnorm, qdim, chcfg.dmodel);
		chgemv(ch_gk, lc->gdp_wk, ch_xnorm, kdim, chcfg.dmodel);
		chgemv(ch_gv, lc->gdp_wv, ch_xnorm, vdim, chcfg.dmodel);
		chgemv(ch_ggate, lc->gdp_wogate, ch_xnorm, odim, chcfg.dmodel);
		chgemv(ch_gdecay, lc->gdp_wdecay, ch_xnorm, chcfg.gdp_nv, chcfg.dmodel);
		chgemv(ch_gbeta, lc->gdp_wbeta, ch_xnorm, chcfg.gdp_nv * chcfg.gdp_nh, chcfg.dmodel);
		{
			ClArg ca[] = {
				AMEM(ch_gq), AMEM(ch_gk), AMEM(ch_gv), AMEM(cqv),
				AMEM(qcm), AINT(qcf), AMEM(kcm), AINT(kcf), AMEM(vcm), AINT(vcf),
				AINT(qdim), AINT(kdim), AINT(vdim), AINT(K),
			};
			chlaunch(-1, chk_conv1d_qkv, "chk_conv1d_qkv", 1, &cgsz, NULL, ca, 14);
		}
		{
			ClArg ga[] = {
				AMEM(cst), AMEM(ch_gy), AMEM(ch_gq), AMEM(ch_gk), AMEM(ch_gv),
				AMEM(ch_ggate), AMEM(ch_gdecay), AMEM(ch_gbeta),
				AMEM(am), AINT(af), AMEM(dm), AINT(df), AMEM(om), AINT(of),
				AINT(chcfg.gdp_nv), AINT(chcfg.gdp_dk), AINT(chcfg.gdp_dv), AINT(chcfg.gdp_nh),
				AFLT(chcfg.rmsnormeps),
			};
			chlaunch(CHP_GDP, chk_gdp, "chk_gdp", 1, &gsz, &lsz, ga, 19);
		}
		chgemv(ch_u, lc->gdp_wo, ch_gy, chcfg.dmodel, odim);
		clReleaseMemObject(cqv); clReleaseMemObject(cst);
	} else {
		int hd = chcfg.dhead, nh = chcfg.nheads, idxh = chcfg.dsa_nheads, idxd = chcfg.dsa_dhead;
		int npos = pos + 1, topk = chcfg.dsa_topk, usesel = (npos > topk), nsel = usesel ? topk : npos;
		float attnscale = 1.0f / sqrtf((float)hd);
		float wscale = (1.0f / sqrtf((float)idxd)) * (1.0f / sqrtf((float)idxh));
		float *hk = cs->hostk + (size_t)lc->fidx * (size_t)cs->capseq * (size_t)hd;
		float *hv = cs->hostv + (size_t)lc->fidx * (size_t)cs->capseq * (size_t)hd;
		cl_buffer_region ric = { (size_t)lc->fidx * cs->capseq * idxd * 4, (size_t)cs->capseq * idxd * 4 };
		cl_buffer_region rip = { ric.origin + (size_t)pos * idxd * 4, (size_t)idxd * 4 };
		cl_mem ic = clCreateSubBuffer(cs->idxcache, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &ric, &err);
		if(err != CL_SUCCESS) gpuwarn("ch subbuf ic", err);
		cl_mem ip = clCreateSubBuffer(cs->idxcache, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &rip, &err);
		if(err != CL_SUCCESS) gpuwarn("ch subbuf ip", err);
		size_t lsz = 16, gsz = (size_t)nh * 16;
		int stageusesel = 0;

		chkvstageensure(nsel);
		chkvnewensure(1);
		chgemv(ch_aq, lc->wq, ch_xnorm, nh * hd, chcfg.dmodel);
		chgemv(ch_knew, lc->wk, ch_xnorm, hd, chcfg.dmodel);
		chgemv(ch_vnew, lc->wv, ch_xnorm, hd, chcfg.dmodel);
		clread(ch_knew, CL_FALSE, 0, (size_t)hd * 4, hk + (size_t)pos * (size_t)hd, "ch knew read");
		clread(ch_vnew, CL_TRUE, 0, (size_t)hd * 4, hv + (size_t)pos * (size_t)hd, "ch vnew read");
		chlayernorm(ch_aqin, ch_xnorm, lc->dsa_qinw, lc->dsa_qinb, chcfg.dmodel, chcfg.dsa_normeps);
		chgemv(ch_aiq, lc->dsa_wqb, ch_aqin, idxh * idxd, chcfg.dmodel);
		chgemv(ch_aiw, lc->dsa_wproj, ch_xnorm, idxh, chcfg.dmodel);
		chgemv(ip, lc->dsa_wk, ch_xnorm, idxd, chcfg.dmodel);
		chlayernorm(ip, ip, lc->dsa_knormw, lc->dsa_knormb, idxd, chcfg.dsa_normeps);
		if(usesel){
			size_t sgsz = (size_t)npos;
			size_t tg[2] = { 256, 1 }, tl[2] = { 256, 1 };
			int tbase = 0, pos0 = npos - 1;
			ClArg sa[] = { AMEM(ch_asc), AMEM(ch_aiq), AMEM(ch_aiw), AMEM(ic), AINT(npos), AINT(idxh), AINT(idxd), AFLT(wscale) };
			ClArg ta[] = { AMEM(ch_asel), AMEM(ch_asc), AINT(tbase), AINT(pos0), AINT(npos), AINT(topk) };
			chlaunch(CHP_DSA, chk_dsa_score, "chk_dsa_score", 1, &sgsz, NULL, sa, 8);
			chlaunch(CHP_DSA, chk_dsa_topk_pf, "chk_dsa_topk_pf decode", 2, tg, tl, ta, 6);
			chselhostensure(nsel);
			clread(ch_asel, CL_TRUE, 0, (size_t)nsel * sizeof(int), ch_selhost, "ch dsa sel read");
			chkvpushrows(hk, hv, ch_selhost, nsel, hd);
		} else {
			chkvpushrows(hk, hv, NULL, nsel, hd);
		}
		if(nsel > 256 && ch_aopart != NULL){
			size_t spg[2] = { (size_t)nh * 16, (size_t)ch_ansplit }, spl[2] = { 16, 1 };
			ClArg sa[] = {
				AMEM(ch_aopart), AMEM(ch_ampart), AMEM(ch_alpart),
				AMEM(ch_aq), AMEM(ch_kstage), AMEM(ch_vstage), AMEM(ch_asel),
				AINT(nsel), AINT(nh), AINT(hd), AINT(stageusesel), AFLT(attnscale), AINT(ch_ansplit),
			};
			ClArg ma[] = { AMEM(ch_aattno), AMEM(ch_aopart), AMEM(ch_ampart), AMEM(ch_alpart), AINT(nh), AINT(hd), AINT(ch_ansplit) };
			chlaunch(CHP_ATTN, chk_attn_split, "chk_attn_split", 2, spg, spl, sa, 13);
			chlaunch(CHP_ATTN, chk_attn_merge, "chk_attn_merge", 1, &gsz, &lsz, ma, 7);
		} else {
			ClArg aa[] = {
				AMEM(ch_aattno), AMEM(ch_aq), AMEM(ch_kstage), AMEM(ch_vstage), AMEM(ch_asel),
				AINT(nsel), AINT(nh), AINT(hd), AINT(stageusesel), AFLT(attnscale),
			};
			chlaunch(CHP_ATTN, chk_attn, "chk_attn", 1, &gsz, &lsz, aa, 10);
		}
		chgemv(ch_u, lc->wo, ch_aattno, chcfg.dmodel, nh * hd);
		clReleaseMemObject(ic);
		clReleaseMemObject(ip);
	}
	chwrwrite(cs->wrstreams, ch_u, lc->wr_awrite, lc->wr_aretain, chcfg.nres, chcfg.dmodel);
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkdense(int sessid, int layer)
{
	ChonkSess *cs;
	GpuChonkLayerCfg *lc;

	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS || layer < 0 || layer >= chcfg.nlayers)
		return;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	lc = &chlayers[layer];
	chwrreadrms(ch_xnorm, cs->wrstreams, lc->wr_fread, lc->rmsffn, chcfg.nres, chcfg.dmodel, chcfg.rmsnormeps);
	chgemv(ch_dfh, lc->w1, ch_xnorm, chcfg.dff, chcfg.dmodel);
	chcrelu2(ch_dfh, chcfg.dff, chcfg.sqreluclamp);
	chgemv(ch_u, lc->w2, ch_dfh, chcfg.dmodel, chcfg.dff);
	chwrwrite(cs->wrstreams, ch_u, lc->wr_fwrite, lc->wr_fretain, chcfg.nres, chcfg.dmodel);
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkmoepre(int sessid, int layer, float *mglog, float *latx, float *shtmp)
{
	ChonkSess *cs;
	GpuChonkLayerCfg *lc;
	cl_event ev = NULL;
	cl_int err;
	(void)shtmp;

	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS || layer < 0 || layer >= chcfg.nlayers)
		return;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	lc = &chlayers[layer];
	chwrreadrms(ch_xnorm, cs->wrstreams, lc->wr_fread, lc->rmsffn, chcfg.nres, chcfg.dmodel, chcfg.rmsnormeps);
	chgemv(ch_mglog, lc->gate, ch_scnorm, chcfg.nexperts, chcfg.dmodel);
	chgemv(ch_mlatx, lc->lat_down, ch_scnorm, chcfg.moe_lat, chcfg.dmodel);
	err = clEnqueueReadBuffer(gpuq, ch_mglog, CL_FALSE, 0, (size_t)chcfg.nexperts * 4, mglog, 0, NULL, NULL);
	if(err != CL_SUCCESS) gpuwarn("ch moe mglog", err);
	err = clEnqueueReadBuffer(gpuq, ch_mlatx, CL_FALSE, 0, (size_t)chcfg.moe_lat * 4, latx, 0, NULL, &ev);
	if(err != CL_SUCCESS) gpuwarn("ch moe latx", err);
	/* Shared expert runs on GPU overlapped with CPU MXFP4 misses. */
	chgemv(ch_msh, lc->shr_w1, ch_xnorm, chcfg.shared_dff, chcfg.dmodel);
	chcrelu2(ch_msh, chcfg.shared_dff, chcfg.sqreluclamp);
	chgemv(ch_mtmp, lc->shr_w2, ch_msh, chcfg.dmodel, chcfg.shared_dff);
	clFlush(gpuq);
	pthread_mutex_unlock(&gpulock);
	if(ev != NULL){
		clWaitForEvents(1, &ev);
		clReleaseEvent(ev);
	}
}

void
gpuchonkmoecacheinit(int nlayers, int nexperts, int moe_lat, int moe_dff, long long w1bytes, long long w2bytes)
{
	long long spinebytes = 0, budget, stride;
	cl_ulong maxalloc = 0;
	int i, total, perslab, nslabs;

	if(!chready || chmoecap > 0 || nlayers <= 0 || nexperts <= 0)
		return;
	pthread_mutex_lock(&gpulock);
	for(i = 0; i < nchtensors; i++)
		spinebytes += chtensors[i].bytes;
	clGetDeviceInfo(gpudev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(maxalloc), &maxalloc, NULL);
	/* Match MAXUSAGE so init does not allocate slabs that chmoecacheshrink() immediately frees. */
	budget = gpuvramlimit() - spinebytes;
	if(gpuvramtotal - spinebytes - (2560LL << 20) < budget)
		budget = gpuvramtotal - spinebytes - (2560LL << 20);
	if(budget <= 0){
		pthread_mutex_unlock(&gpulock);
		return;
	}
	stride = (w1bytes + w2bytes + 4095LL) & ~4095LL;
	total = (int)(budget / stride);
	if(total > nlayers * nexperts)
		total = nlayers * nexperts;
	if(total <= 0){
		pthread_mutex_unlock(&gpulock);
		return;
	}
	perslab = (int)((long long)(maxalloc > (2048ULL << 20) ? (2048ULL << 20) : maxalloc) / stride);
	if(perslab > 512) perslab = 512;
	if(perslab < 1) perslab = 1;
	nslabs = (total + perslab - 1) / perslab;
	if(nslabs > MAXCHSLABS){
		nslabs = MAXCHSLABS;
		total = nslabs * perslab;
	}
	for(i = 0; i < nslabs; i++){
		int cnt = (i == nslabs - 1) ? (total - i * perslab) : perslab;
		chmoeslabbytes[i] = (long long)cnt * (long long)stride;
		chmoeslabs[i] = clbufnew(CL_MEM_READ_WRITE, (size_t)chmoeslabbytes[i], NULL, "ch moe slab");
	}
	ch_meh = clbufnew(CL_MEM_READ_WRITE, 32UL * (size_t)moe_dff * 4, NULL, "ch_meh");
	chmoenslabs = nslabs;
	chmoeperslab = perslab;
	chmoecap = total;
	chmoeinitnslabs = nslabs;
	chmoeinitcap = total;
	chmoeused = 0;
	chmoenl = nlayers;
	chmoene = nexperts;
	chmoelat = moe_lat;
	chmoedff = moe_dff;
	chmoew1b = w1bytes;
	chmoew2b = w2bytes;
	chmoestride = stride;
	chmoeslot = malloc((size_t)nlayers * (size_t)nexperts * sizeof(int));
	chmoehits = calloc((size_t)nlayers * (size_t)nexperts, sizeof(int));
	chmoeslotkey = malloc((size_t)total * sizeof(int));
	if(ch_lamq_mode){
		ch_lamq_slotrate = calloc((size_t)total, sizeof(int));
		ch_lamq_slotrate_gpu = clbufnew(CL_MEM_READ_WRITE, (size_t)total * sizeof(int), NULL, "lamq slotrate");
	}
	for(i = 0; i < nlayers * nexperts; i++)
		chmoeslot[i] = -1;
	for(i = 0; i < total; i++)
		chmoeslotkey[i] = -1;
	fprintf(stderr, "gpu_ocl: chonk MoE cache ready: %d slots (%.2f GiB VRAM, spine %.2f GiB)\n",
		chmoecap, (double)chmoecap * (double)stride / (1024.0 * 1024.0 * 1024.0),
		(double)spinebytes / (1024.0 * 1024.0 * 1024.0));
	pthread_mutex_unlock(&gpulock);
}

unsigned int
gpuchonkmoerun(int sessid, int layer, int *sel, float *wt, int topk, void **w1ptrs, void **w2ptrs)
{
	unsigned int cpumask = 0;
	static cl_ulong offs[MAXCHSLABS][32];
	static float wts[MAXCHSLABS][32];
	int cnt[MAXCHSLABS];
	float z = 0.0f;
	int i, si, anyhot = 0, nprom = 0;
	(void)sessid;

	if(!chready || chmoecap <= 0 || layer < 0 || layer >= chmoenl)
		return (topk >= 32) ? ~0u : ((1u << topk) - 1u);
	memset(cnt, 0, sizeof(cnt));
	pthread_mutex_lock(&gpulock);
	for(i = 0; i < topk; i++){
		int eid = sel[i];
		int key = layer * chmoene + eid;
		int slot = chmoeslot[key];
		chmoetotcnt++;
		chmoehits[key]++;
		if(slot >= 0){
			int s = slot / chmoeperslab;
			int so = slot % chmoeperslab;
			chmoehitcnt++;
			offs[s][cnt[s]] = (cl_ulong)so * (cl_ulong)chmoestride;
			wts[s][cnt[s]] = wt[i];
			cnt[s]++;
			anyhot = 1;
		} else {
			cpumask |= (1u << i);
		}
	}
	clEnqueueFillBuffer(gpuq, ch_mlatsum_gpu, &z, 4, 0, (size_t)chmoelat * 4, 0, NULL, NULL);
	if(anyhot){
		typedef struct { cl_ulong o[16]; float w[16]; } ChMoeBatch;
		cl_ulong w1b = (cl_ulong)chmoew1b;
		for(si = 0; si < chmoenslabs; si++){
			int off0 = 0;
			while(off0 < cnt[si]){
				int nh = cnt[si] - off0;
				ChMoeBatch mb;
				size_t l1[2] = { 128, 1 }, g1[2];
				size_t l2 = 128, g2 = (size_t)((chmoelat + 7) >> 3) * 128;
				int k;
				if(nh > 16) nh = 16;
				memset(&mb, 0, sizeof(mb));
				for(k = 0; k < nh; k++){
					mb.o[k] = offs[si][off0 + k];
					mb.w[k] = wts[si][off0 + k];
				}
				g1[0] = (size_t)((chmoedff + 7) >> 3) * 128;
				g1[1] = (size_t)nh;
				{
					ClArg w1a[] = {
						AMEM(ch_meh), AMEM(chmoeslabs[si]), { sizeof(mb), &mb },
						AMEM(ch_mlatx), AINT(chmoedff), AINT(chmoelat), AFLT(chcfg.sqreluclamp),
					};
					ClArg w2a[] = {
						AMEM(ch_mlatsum_gpu), AMEM(chmoeslabs[si]), { sizeof(mb), &mb },
						AMEM(ch_meh), AINT(chmoelat), AINT(chmoedff), AINT(nh), AU64(w1b),
					};
					chlaunch(CHP_MOE_W1, chk_moe_w1_relu2, "chk_moe_w1_relu2", 2, g1, l1, w1a, 7);
					chlaunch(CHP_MOE_W2, chk_moe_w2_sum, "chk_moe_w2_sum", 1, &g2, &l2, w2a, 8);
				}
				off0 += nh;
			}
		}
		clFlush(gpuq);
	}
	/* Warm initial slots fast, then do bounded O(1) LFU eviction without PCIe thrash. */
	{
		static int vernoprom = -1;
		int maxprom;
		if(vernoprom < 0){
			char *ve = getenv("AIGPU_VERNOPROM");
			vernoprom = (ve != NULL && atoi(ve) != 0);
		}
		maxprom = ch_ver_active ? (vernoprom ? 0 : 1) : 10;
		for(i = 0; i < topk && chmoeused < chmoecap && nprom < maxprom; i++){
			if((cpumask & (1u << i)) == 0)
				continue;
			int eid = sel[i];
			int key = layer * chmoene + eid;
			int ns = chmoeused++;
			int s = ns / chmoeperslab, so = ns % chmoeperslab;
			cl_ulong base = (cl_ulong)so * (cl_ulong)chmoestride;
			clwrite(chmoeslabs[s], CL_FALSE, (size_t)base, (size_t)chmoew1b, w1ptrs[i], "ch moe w1");
			clwrite(chmoeslabs[s], CL_FALSE, (size_t)(base + (cl_ulong)chmoew1b), (size_t)chmoew2b, w2ptrs[i], "ch moe w2");
			chmoeslot[key] = ns;
			chmoeslotkey[ns] = key;
			nprom++;
		}
	}
	if(chmoeused >= chmoecap && chmoecap > 0 && nprom == 0){
		static int evhand;
		int besti = -1, bestkey = -1, besth = 0;
		for(i = 0; i < topk; i++){
			if((cpumask & (1u << i)) == 0)
				continue;
			int key = layer * chmoene + sel[i];
			if(chmoehits[key] > besth){
				besth = chmoehits[key];
				besti = i;
				bestkey = key;
			}
		}
		if(besti >= 0 && besth >= 3){
			int vslot = -1, vh = 0x7fffffff, k;
			for(k = 0; k < 24; k++){
				int sidx = (evhand + k) % chmoecap;
				int vk = chmoeslotkey[sidx];
				if(vk >= 0 && chmoehits[vk] < vh){
					vh = chmoehits[vk];
					vslot = sidx;
				}
			}
			evhand = (evhand + 24) % chmoecap;
			if(vslot >= 0 && besth >= vh + 2){
				int vkey = chmoeslotkey[vslot];
				int s = vslot / chmoeperslab, so = vslot % chmoeperslab;
				cl_ulong base = (cl_ulong)so * (cl_ulong)chmoestride;
				chmoeslot[vkey] = -1;
				chmoeslot[bestkey] = vslot;
				chmoeslotkey[vslot] = bestkey;
				clwrite(chmoeslabs[s], CL_FALSE, (size_t)base, (size_t)chmoew1b, w1ptrs[besti], "ch moe ev w1");
				clwrite(chmoeslabs[s], CL_FALSE, (size_t)(base + (cl_ulong)chmoew1b), (size_t)chmoew2b, w2ptrs[besti], "ch moe ev w2");
			}
		}
	}
	pthread_mutex_unlock(&gpulock);
	return cpumask;
}

unsigned int
gpuchonklamqmoerun(int sessid, int layer, int *sel, float *wt, int topk, void **w1ptrs, void **w2ptrs, int *rates)
{
	unsigned int cpumask = 0;
	int slots_s[MAXCHSLABS][32];
	float wts_s[MAXCHSLABS][32];
	int cnt[MAXCHSLABS];
	float z = 0.0f;
	int i, si, anyhot = 0;
	cl_mem mlatx = ch_mlatx;
	(void)sessid;

	if(!chready || !ch_lamq_mode || chmoecap <= 0 || layer < 0 || layer >= chmoenl)
		return (topk >= 32) ? ~0u : ((1u << topk) - 1u);
	memset(cnt, 0, sizeof(cnt));
	pthread_mutex_lock(&gpulock);
	for(i = 0; i < topk; i++){
		int eid = sel[i];
		int key = layer * chmoene + eid;
		int slot = chmoeslot[key];
		chmoetotcnt++;
		chmoehits[key]++;
		if(slot >= 0){
			int s = slot / chmoeperslab;
			chmoehitcnt++;
			slots_s[s][cnt[s]] = slot;
			wts_s[s][cnt[s]] = wt[i];
			cnt[s]++;
			anyhot = 1;
		} else {
			cpumask |= (1u << i);
		}
	}
	clEnqueueFillBuffer(gpuq, ch_mlatsum_gpu, &z, 4, 0, (size_t)chmoelat * 4, 0, NULL, NULL);
	if(anyhot){
		size_t rl = 256, rg = 256;
		int zero = 0;
		/* Pre-rotate latx (768) once for all routed experts! */
		{
			ClArg ra[] = { AMEM(ch_lamq_xrot), AMEM(mlatx), AMEM(ch_lamq_s768), AMEM(ch_lamq_paley12), AINT(chmoelat), AINT(zero), AINT(zero) };
			chlaunch(CHP_RHT, chk_rhtfwd_lamq, "lamq rht latx", 1, &rg, &rl, ra, 7);
		}

		for(si = 0; si < chmoenslabs; si++){
			int off0 = 0;
			int slotbase = si * chmoeperslab;
			while(off0 < cnt[si]){
				int nh = cnt[si] - off0;
				static int sl_ring[512][16];
				static float wt_ring[512][16];
				static int ringidx;
				int rslot;
				int sloff;
				size_t l1[2] = { 256, 1 }, g1[2];
				size_t l2 = 256, g2 = (size_t)((chmoelat + 15) >> 4) * 256;
				size_t rhtg;
				cl_ulong stride = (cl_ulong)chmoestride;
				cl_ulong w2off = (cl_ulong)chmoew1b;
				int k;
				if(ringidx >= 512){
					clFinish(gpuq);
					ringidx = 0;
				}
				rslot = ringidx++;
				sloff = rslot * 16;
				if(nh > 16) nh = 16;
				rhtg = (size_t)nh * rl;
				for(k = 0; k < nh; k++){
					sl_ring[rslot][k] = slots_s[si][off0 + k];
					wt_ring[rslot][k] = wts_s[si][off0 + k];
				}
				clEnqueueWriteBuffer(gpuq, ch_lamq_slbuf, CL_FALSE, (size_t)sloff * sizeof(int), (size_t)nh * sizeof(int), sl_ring[rslot], 0, NULL, NULL);
				clEnqueueWriteBuffer(gpuq, ch_lamq_wtbuf, CL_FALSE, (size_t)sloff * sizeof(float), (size_t)nh * sizeof(float), wt_ring[rslot], 0, NULL, NULL);
				g1[0] = (size_t)((chmoedff + 15) >> 4) * 256;
				g1[1] = (size_t)nh;
				{
					ClArg w1a[] = {
						AMEM(ch_meh), AMEM(chmoeslabs[si]), AMEM(ch_lamq_slbuf), AMEM(ch_lamq_slotrate_gpu),
						AMEM(ch_lamq_xrot), AMEM(ch_lamq_cbrtr), AU64(stride), AINT(slotbase), AINT(sloff),
						AINT(chmoedff), AINT(chmoelat), AFLT(chcfg.sqreluclamp),
					};
					ClArg ra[] = { AMEM(ch_lamq_ehrot), AMEM(ch_meh), AMEM(ch_lamq_s4096), AMEM(ch_lamq_paley12), AINT(chmoedff), AINT(zero), AINT(zero) };
					ClArg w2a[] = {
						AMEM(ch_mlatsum_gpu), AMEM(chmoeslabs[si]), AMEM(ch_lamq_slbuf), AMEM(ch_lamq_slotrate_gpu),
						AMEM(ch_lamq_wtbuf), AMEM(ch_lamq_ehrot), AMEM(ch_lamq_cbrtr), AU64(stride), AU64(w2off),
						AINT(slotbase), AINT(sloff), AINT(nh), AINT(chmoelat), AINT(chmoedff),
					};
					chlaunch(CHP_MOE_W1, chk_moe_rtr_w1_relu2, "lamq rtr w1", 2, g1, l1, w1a, 12);
					/* Rotate all nh active expert hidden vectors (4096) in parallel in ONE launch. */
					chlaunch(CHP_RHT, chk_rhtfwd_lamq, "lamq rht eh", 1, &rhtg, &rl, ra, 7);
					chlaunch(CHP_MOE_W2, chk_moe_rtr_w2_sum, "lamq rtr w2", 1, &g2, &l2, w2a, 14);
				}
				off0 += nh;
			}
		}
	}
	/* Promote missing experts asynchronously using exact per-rate sizes. */
	for(i = 0; i < topk; i++){
		int eid, key, ns, s, so, rate;
		long long w1b, w2b;
		size_t doff;
		if(!(cpumask & (1u << i)))
			continue;
		eid = sel[i];
		key = layer * chmoene + eid;
		rate = rates[i];
		if(chmoeslot[key] >= 0)
			continue;
		w1b = ((long long)chmoedff * chmoelat * (4 + rate)) / 32 + (long long)chmoedff * 2;
		w2b = ((long long)chmoelat * chmoedff * (4 + rate)) / 32 + (long long)chmoelat * 2;
		if(chmoeused < chmoecap){
			ns = chmoeused++;
		} else {
			int bests = -1, besth = 0x7fffffff, k;
			static int evhand;
			for(k = 0; k < 24; k++){
				int cand = evhand;
				int ck;
				if(++evhand >= chmoecap) evhand = 0;
				ck = chmoeslotkey[cand];
				if(ck >= 0 && chmoehits[ck] < besth){
					besth = chmoehits[ck];
					bests = cand;
				}
			}
			if(bests < 0 || chmoehits[key] <= besth)
				continue;
			ns = bests;
			if(chmoeslotkey[ns] >= 0)
				chmoeslot[chmoeslotkey[ns]] = -1;
		}
		s = ns / chmoeperslab;
		so = ns % chmoeperslab;
		doff = (size_t)so * (size_t)chmoestride;
		clEnqueueWriteBuffer(gpuq, chmoeslabs[s], CL_FALSE, doff, (size_t)w1b, w1ptrs[i], 0, NULL, NULL);
		clEnqueueWriteBuffer(gpuq, chmoeslabs[s], CL_FALSE, doff + (size_t)chmoew1b, (size_t)w2b, w2ptrs[i], 0, NULL, NULL);
		ch_lamq_slotrate[ns] = rate;
		clEnqueueWriteBuffer(gpuq, ch_lamq_slotrate_gpu, CL_FALSE, (size_t)ns * sizeof(int), sizeof(int), &ch_lamq_slotrate[ns], 0, NULL, NULL);
		chmoeslot[key] = ns;
		chmoeslotkey[ns] = key;
	}
	pthread_mutex_unlock(&gpulock);
	return cpumask;
}

int
gpuchonkmoeseed(int layer, int eid, void *w1ptr, void *w2ptr)
{
	int key, ns, s, so;
	cl_ulong base;

	if(!chready || chmoecap <= 0 || chmoeused >= chmoecap || layer < 0 || layer >= chmoenl || eid < 0 || eid >= chmoene)
		return 0;
	pthread_mutex_lock(&gpulock);
	key = layer * chmoene + eid;
	if(chmoeslot[key] >= 0 || chmoeused >= chmoecap){
		pthread_mutex_unlock(&gpulock);
		return 0;
	}
	ns = chmoeused++;
	s = ns / chmoeperslab;
	so = ns % chmoeperslab;
	base = (cl_ulong)so * (cl_ulong)chmoestride;
	clwrite(chmoeslabs[s], CL_FALSE, (size_t)base, (size_t)chmoew1b, w1ptr, "ch seed w1");
	clwrite(chmoeslabs[s], CL_FALSE, (size_t)(base + (cl_ulong)chmoew1b), (size_t)chmoew2b, w2ptr, "ch seed w2");
	chmoeslot[key] = ns;
	chmoeslotkey[ns] = key;
	pthread_mutex_unlock(&gpulock);
	return 1;
}

int
gpuchonklamqmoeseed(int layer, int eid, void *w1ptr, void *w2ptr, int rate)
{
	int key, ns, s, so;
	long long w1b, w2b;
	cl_ulong base;

	if(!chready || !ch_lamq_mode || chmoecap <= 0 || chmoeused >= chmoecap || layer < 0 || layer >= chmoenl || eid < 0 || eid >= chmoene)
		return 0;
	if(rate < 0 || rate > 6)
		return 0;
	pthread_mutex_lock(&gpulock);
	key = layer * chmoene + eid;
	if(chmoeslot[key] >= 0 || chmoeused >= chmoecap){
		pthread_mutex_unlock(&gpulock);
		return 0;
	}
	w1b = ((long long)chmoedff * chmoelat * (4 + rate)) / 32 + (long long)chmoedff * 2;
	w2b = ((long long)chmoelat * chmoedff * (4 + rate)) / 32 + (long long)chmoelat * 2;
	ns = chmoeused++;
	s = ns / chmoeperslab;
	so = ns % chmoeperslab;
	base = (cl_ulong)so * (cl_ulong)chmoestride;
	clwrite(chmoeslabs[s], CL_FALSE, (size_t)base, (size_t)w1b, w1ptr, "lamq seed w1");
	clwrite(chmoeslabs[s], CL_FALSE, (size_t)(base + (cl_ulong)chmoew1b), (size_t)w2b, w2ptr, "lamq seed w2");
	ch_lamq_slotrate[ns] = rate;
	clEnqueueWriteBuffer(gpuq, ch_lamq_slotrate_gpu, CL_FALSE, (size_t)ns * sizeof(int), sizeof(int), &ch_lamq_slotrate[ns], 0, NULL, NULL);
	chmoeslot[key] = ns;
	chmoeslotkey[ns] = key;
	pthread_mutex_unlock(&gpulock);
	return 1;
}

void
gpuchonkmoesync(void)
{
	if(!chready)
		return;
	pthread_mutex_lock(&gpulock);
	kvrdpinflush();
	clFinish(gpuq);
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkmoestats(long long *hits, long long *total, int *used, int *cap, long long *bytes)
{
	if(hits) *hits = chmoehitcnt;
	if(total) *total = chmoetotcnt;
	if(used) *used = chmoeused;
	if(cap) *cap = chmoecap;
	if(bytes) *bytes = (long long)chmoeused * chmoestride;
}

void
gpuchonkmoepost(int sessid, int layer, float *latsum)
{
	ChonkSess *cs;
	GpuChonkLayerCfg *lc;
	size_t gsz = (size_t)chcfg.dmodel;

	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS || layer < 0 || layer >= chcfg.nlayers)
		return;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	lc = &chlayers[layer];
	clwrite(ch_mlatsum, CL_FALSE, 0, (size_t)chcfg.moe_lat * 4, latsum, "ch moe latsum");
	ch_xrht_src = NULL;
	if(chmoecap > 0){
		size_t lgsz = (size_t)chcfg.moe_lat;
		ClArg la[] = { AMEM(ch_mlatsum), AMEM(ch_mlatsum_gpu), AINT(chcfg.moe_lat) };
		chlaunch(-1, chk_vec_add, "chk_vec_add moe", 1, &lgsz, NULL, la, 3);
	}
	chrmsnorm(ch_mlatsum, ch_mlatsum, lc->lat_norm, chcfg.moe_lat, chcfg.rmsnormeps);
	chgemv(ch_u, lc->lat_up, ch_mlatsum, chcfg.dmodel, chcfg.moe_lat);
	{
		ClArg ua[] = { AMEM(ch_u), AMEM(ch_mtmp), AINT(chcfg.dmodel) };
		chlaunch(-1, chk_vec_add, "chk_vec_add", 1, &gsz, NULL, ua, 3);
	}
	chwrwrite(cs->wrstreams, ch_u, lc->wr_fwrite, lc->wr_fretain, chcfg.nres, chcfg.dmodel);
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkcls(int sessid, float *logitsout)
{
	ChonkSess *cs;

	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS)
		return;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	chwrreadrms(ch_xnorm, cs->wrstreams, chcfg.wr_readout, chcfg.rmsfinal, chcfg.nres, chcfg.dmodel, chcfg.rmsnormeps);
	chgemv(ch_logits, chcfg.wcls, ch_xnorm, chcfg.nvocab, chcfg.dmodel);
	clread(ch_logits, CL_TRUE, 0, (size_t)chcfg.nvocab * 4, logitsout, "ch logits read");
	if(gpuprofen){
		static int clsstep;
		clsstep++;
		if(clsstep == 16 || clsstep == 64){
			unsigned long long tot = 0;
			int k;
			fprintf(stderr, "=== CHONK DECODE GPU KERNEL PROFILE (step=%d) ===\n", clsstep);
			for(k = 0; k < CHP_NK; k++) tot += chpfprofns[k];
			for(k = 0; k < CHP_NK; k++){
				if(chpfprofcnt[k] == 0) continue;
				fprintf(stderr, "  %-14s : %8.2f ms (%5.1f%%)  %5d calls  %7.3f ms/call\n",
					chpfprofnames[k], (double)chpfprofns[k] * 1e-6,
					tot ? 100.0 * (double)chpfprofns[k] / (double)tot : 0.0,
					chpfprofcnt[k], (double)chpfprofns[k] * 1e-6 / (double)chpfprofcnt[k]);
			}
			fprintf(stderr, "  %-14s : %8.2f ms\n", "TOTAL", (double)tot * 1e-6);
		}
		if(clsstep == 1){
			memset(chpfprofns, 0, sizeof(chpfprofns));
			memset(chpfprofcnt, 0, sizeof(chpfprofcnt));
		}
	}
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkreadwr(int sessid, float *wrout)
{
	ChonkSess *cs;
	size_t nb;

	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS || wrout == NULL)
		return;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	nb = (size_t)chcfg.nres * (size_t)chcfg.dmodel * sizeof(float);
	clread(cs->wrstreams, CL_TRUE, 0, nb, wrout, "ch wr read");
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkclsv(float *hn, float *logitsout)
{
	if(!chready || hn == NULL || logitsout == NULL)
		return;
	pthread_mutex_lock(&gpulock);
	clwrite(ch_xnorm, CL_FALSE, 0, (size_t)chcfg.dmodel * sizeof(float), hn, "ch clsv write");
	ch_xrht_src = NULL;
	chgemv(ch_logits, chcfg.wcls, ch_xnorm, chcfg.nvocab, chcfg.dmodel);
	clread(ch_logits, CL_TRUE, 0, (size_t)chcfg.nvocab * sizeof(float), logitsout, "ch clsv read");
	pthread_mutex_unlock(&gpulock);
}

static int
chonkverifystub;

static void
chgemm(cl_mem out, int tid, cl_mem x, int rows, int cols, int nt)
{
	int kd = chkind(tid);
	cl_mem w = chmem(tid);
	size_t lsz, gsz[2];

	if(nt <= 0 || rows <= 0 || cols <= 0)
		return;
	if(kd == 3){
		/* Q4_G64 Xe2 XMX DPAS GEMM: TM=32 tokens x TN=64 rows */
		size_t bl[2] = { 64, 1 };
		ClArg a[] = { AMEM(out), AMEM(w), AMEM(x), AINT(rows), AINT(cols), AINT(nt) };
		gsz[0] = (size_t)((nt + 31) >> 5) * 64;
		gsz[1] = (size_t)((rows + 63) >> 6);
		chlaunch(CHP_GEMM_Q8, chk_gemm_q4g64_xmx, "chk_gemm_q4g64_xmx", 2, gsz, bl, a, 6);
		if(out == chp_xsrc) chp_xsrc = NULL;
		if(out == ch_lamq_xrot_src) ch_lamq_xrot_src = NULL;
		return;
	}
	if(kd == 4){
		/* LM6 Xe2 XMX DPAS GEMM: batched forward RHT (cached per x/signs) + TM=8 x TN=64 DPAS */
		cl_mem sg = chtensors[tid - 1].signs;
		size_t need = (size_t)nt * (size_t)cols * sizeof(float);
		if(need > ch_lamq_xrot_bcap){
			if(ch_lamq_xrot_b) clReleaseMemObject(ch_lamq_xrot_b);
			ch_lamq_xrot_b = clbufnew(CL_MEM_READ_WRITE, need, NULL, "lamq xrot_b");
			ch_lamq_xrot_bcap = need;
			ch_lamq_xrot_src = NULL;
		}
		if(x != ch_lamq_xrot_src || sg != ch_lamq_xrot_sg || cols != ch_lamq_xrot_cols || nt != ch_lamq_xrot_nt){
			size_t rl = 256, rg = (size_t)nt * 256;
			int zero = 0;
			ClArg ra[] = { AMEM(ch_lamq_xrot_b), AMEM(x), AMEM(sg), AMEM(ch_lamq_paley12), AINT(cols), AINT(zero), AINT(zero) };
			if(chlaunch(CHP_RHT, chk_rhtfwd_lamq, "lamq rht batch", 1, &rg, &rl, ra, 7) != CL_SUCCESS)
				return;
			ch_lamq_xrot_src = x;
			ch_lamq_xrot_sg = sg;
			ch_lamq_xrot_cols = cols;
			ch_lamq_xrot_nt = nt;
		}
		{
			size_t bl[2] = { 64, 1 };
			ClArg ga[] = { AMEM(out), AMEM(w), AMEM(ch_lamq_xrot_b), AMEM(ch_lamq_cblm6_bf16), AINT(rows), AINT(cols), AINT(nt) };
			gsz[0] = (size_t)((nt + 31) >> 5) * 64;
			gsz[1] = (size_t)((rows + 63) >> 6);
			chlaunch(CHP_GEMM_Q8, chk_gemm_lm6_xmx, "chk_gemm_lm6_xmx", 2, gsz, bl, ga, 7);
		}
		if(out == chp_xsrc) chp_xsrc = NULL;
		if(out == ch_lamq_xrot_src) ch_lamq_xrot_src = NULL;
		return;
	}
	if(kd == 2){
		int nrg = (rows + 15) >> 4;
		if(x != chp_xsrc || cols != chp_xcols){
			int nb64 = cols >> 6;
			size_t rl[2] = { 64, 1 }, rg[2] = { (size_t)nb64 * 64, (size_t)nt };
			ClArg ra[] = { AMEM(chp_xqs), AMEM(chp_xds), AMEM(chp_xxsums), AMEM(x), AINT(nb64), AINT(cols) };
			if(chlaunch(CHP_RHT, chk_rht32_q8_b, "chk_rht32_q8_b", 2, rg, rl, ra, 6) != CL_SUCCESS)
				return;
			chp_xsrc = x;
			chp_xcols = cols;
		}
		{
			ClArg ga[] = { AMEM(out), AMEM(w), AMEM(chp_xqs), AMEM(chp_xds), AMEM(chp_xxsums), AINT(rows), AINT(cols), AINT(nt) };
			if(nt <= 8){
				size_t sl = 64, sg = (size_t)nrg * 64;
				chlaunch(CHP_GEMM_Q8, chk_gemm_q8k64_s, "chk_gemm_q8k64_s", 1, &sg, &sl, ga, 8);
			} else {
				size_t bl[2] = { 256, 1 }, bg[2] = { (size_t)((nt + 31) >> 5) * 256, (size_t)((nrg + 15) >> 4) };
				chlaunch(CHP_GEMM_Q8, chk_gemm_q8k64, "chk_gemm_q8k64", 2, bg, bl, ga, 8);
			}
		}
		if(out == chp_xsrc) chp_xsrc = NULL;
		return;
	}
	if(kd == 0){
		ClArg a[] = { AMEM(out), AMEM(w), AMEM(x), AINT(rows), AINT(cols), AINT(nt) };
		if(nt <= 4){
			size_t sl = 64, sg = (size_t)rows * 64;
			chlaunch(CHP_GEMM_BF16, chk_gemm_bf16_s, "chk_gemm_bf16_s", 1, &sg, &sl, a, 6);
		} else {
			size_t bl[2] = { 64, 1 };
			gsz[0] = (size_t)((nt + 15) >> 4) * 64;
			gsz[1] = (size_t)((rows + 63) >> 6);
			chlaunch(CHP_GEMM_BF16, chk_gemm_bf16, "chk_gemm_bf16", 2, gsz, bl, a, 6);
		}
		if(out == chp_xsrc) chp_xsrc = NULL;
		return;
	}
	lsz = 256;
	{
		size_t bl[2] = { lsz, 1 };
		ClArg a[] = { AMEM(out), AMEM(w), AMEM(x), AINT(rows), AINT(cols), AINT(nt) };
		gsz[0] = (size_t)rows * lsz;
		gsz[1] = (size_t)nt;
		chlaunch(-1, chk_gemm_f32, "chk_gemm_f32", 2, gsz, bl, a, 6);
	}
	if(out == chp_xsrc) chp_xsrc = NULL;
}

static void
chwrreadrms_b(cl_mem out, cl_mem streams, int rtid, int wtid, int nres, int d, float eps, int nt)
{
	cl_mem rm = chmem(rtid), wm = chmem(wtid);
	int rf = chf32(rtid), wf = chf32(wtid);
	size_t bl[2] = { 256, 1 }, bg[2] = { 256, (size_t)nt };
	ClArg a[] = { AMEM(out), AMEM(streams), AMEM(rm), AINT(rf), AMEM(wm), AINT(wf), AINT(nres), AINT(d), AFLT(eps) };

	chlaunch(-1, chk_wr_read_rms_b, "chk_wr_read_rms_b", 2, bg, bl, a, 9);
	if(out == chp_xsrc) chp_xsrc = NULL;
}

static void
chwrwrite_b(cl_mem streams, cl_mem u, int wtid, int rettid, int nres, int d, int nt)
{
	cl_mem wm = chmem(wtid), rm = chmem(rettid);
	int wf = chf32(wtid), rf = chf32(rettid);
	size_t bg[2] = { (size_t)d, (size_t)nt };
	ClArg a[] = { AMEM(streams), AMEM(u), AMEM(wm), AINT(wf), AMEM(rm), AINT(rf), AINT(nres), AINT(d) };

	chlaunch(-1, chk_wr_write_b, "chk_wr_write_b", 2, bg, NULL, a, 8);
}

static void
chrmsnorm_b(cl_mem out, cl_mem in, int wtid, int d, float eps, int nt)
{
	cl_mem wm = chmem(wtid);
	int wf = chf32(wtid);
	size_t bl[2] = { 256, 1 }, bg[2] = { 256, (size_t)nt };
	ClArg a[] = { AMEM(out), AMEM(in), AMEM(wm), AINT(wf), AINT(d), AFLT(eps) };

	chlaunch(-1, chk_rmsnorm_b, "chk_rmsnorm_b", 2, bg, bl, a, 6);
	if(out == chp_xsrc) chp_xsrc = NULL;
}

static cl_mem
chsub(cl_mem buf, size_t off, size_t sz, const char *what)
{
	cl_buffer_region r = { off, sz };
	cl_int err;
	cl_mem s = clCreateSubBuffer(buf, CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION, &r, &err);
	if(err != CL_SUCCESS) gpuwarn(what, err);
	return s;
}

static void
chpffree_locked(void)
{
	if(chpf_maxb <= 0)
		return;
	clFinish(gpuq);
#define REL(b) do { if((b) != NULL){ clReleaseMemObject(b); (b) = NULL; } } while(0)
	REL(chp_wr); REL(chp_u); REL(chp_xnorm); REL(chp_scnorm);
	REL(chp_gq); REL(chp_gk); REL(chp_gv); REL(chp_ggate);
	REL(chp_gdecay); REL(chp_gbeta); REL(chp_gy);
	REL(chp_gw); REL(chp_gu); REL(chp_gqdec); REL(chp_gkdec);
	REL(chp_gqk); REL(chp_gglast);
	REL(chp_aq); REL(chp_aattno); REL(chp_aqin);
	REL(chp_aiq); REL(chp_aiw); REL(chp_dfh);
	REL(chp_mglog); REL(chp_mlatx); REL(chp_mlatsum);
	REL(chp_msh); REL(chp_mtmp);
	REL(chp_xqs); REL(chp_xds); REL(chp_xxsums);
	REL(chp_dsa_sc); REL(chp_dsa_sel);
	REL(chp_act); REL(chp_eoff); REL(chp_ecnt); REL(chp_etok);
	REL(chp_ewt); REL(chp_tslot); REL(chp_meh_csr); REL(chp_meout_csr);
	REL(chp_tile_ai); REL(chp_tile_jb);
	REL(chp_mxq1); REL(chp_mxd1); REL(chp_mxq2); REL(chp_mxd2);
#undef REL
	chpf_maxb = 0;
	chp_gdp_mt = 0;
	chp_dsa_sc_cap = 0;
	chp_dsa_sel_cap = 0;
	chp_tile_cap = 0;
	chp_moe_maxb = 0;
	chp_moe_maxp = 0;
	chp_xsrc = NULL;
}

int
gpuchonkpfinit(int maxb)
{
	int d = chcfg.dmodel;
	int qdim = chcfg.gdp_nqk * chcfg.gdp_dk;
	int kdim = qdim * chcfg.gdp_nh;
	int vdim = chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_nh;
	int odim = chcfg.gdp_nv * chcfg.gdp_dv;
	int maxc = d;

	if(!chready || maxb <= 0)
		return -1;
	if(chpf_maxb >= maxb)
		return 0;
	pthread_mutex_lock(&gpulock);
	if(chpf_maxb >= maxb){
		pthread_mutex_unlock(&gpulock);
		return 0;
	}
	if(chpf_maxb > 0)
		chpffree_locked();
	chp_wr = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chcfg.nres * (size_t)d * 4, NULL, "chp_wr");
	chp_u = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)d * 4, NULL, "chp_u");
	chp_xnorm = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)d * 4, NULL, "chp_xnorm");
	chp_scnorm = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)d * 4, NULL, "chp_scnorm");
	chp_gq = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)qdim * 4, NULL, "chp_gq");
	chp_gk = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)kdim * 4, NULL, "chp_gk");
	chp_gv = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)vdim * 4, NULL, "chp_gv");
	chp_ggate = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)odim * 4, NULL, "chp_ggate");
	chp_gdecay = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chcfg.gdp_nv * 4, NULL, "chp_gdecay");
	chp_gbeta = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chcfg.gdp_nv * (size_t)chcfg.gdp_nh * 4, NULL, "chp_gbeta");
	chp_gy = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)odim * 4, NULL, "chp_gy");
	if(chcfg.gdp_dk == 128 && (chcfg.gdp_dv == 64 || chcfg.gdp_dv == 128) && chcfg.gdp_nh > 0){
		int mt = 2048, nc;
		char *me = getenv("AIGPU_GDPMT");
		if(me != NULL && atoi(me) >= 64){
			mt = (atoi(me) + 63) & ~63;
			if(mt > 8192) mt = 8192;
		}
		nc = mt / 64;
		size_t vbytes = (size_t)chcfg.gdp_nv * (size_t)mt * 128 * 4;
		size_t ubytes = (size_t)chcfg.gdp_nv * (size_t)mt * (size_t)chcfg.gdp_dv * 4;
		chp_gw = clbufnew(CL_MEM_READ_WRITE, vbytes, NULL, "chp_gw");
		chp_gu = clbufnew(CL_MEM_READ_WRITE, ubytes, NULL, "chp_gu");
		chp_gqdec = clbufnew(CL_MEM_READ_WRITE, vbytes, NULL, "chp_gqdec");
		chp_gkdec = clbufnew(CL_MEM_READ_WRITE, vbytes, NULL, "chp_gkdec");
		chp_gqk = clbufnew(CL_MEM_READ_WRITE, (size_t)chcfg.gdp_nv * (size_t)nc * 4096 * 4, NULL, "chp_gqk");
		chp_gglast = clbufnew(CL_MEM_READ_WRITE, (size_t)chcfg.gdp_nv * (size_t)nc * 4, NULL, "chp_gglast");
		chp_gdp_mt = mt;
	}
	if(gpudmaq == NULL){
		cl_int derr = CL_SUCCESS;
		gpudmaq = clCreateCommandQueueWithProperties(gpuctx, gpudev, NULL, &derr);
		if(derr != CL_SUCCESS)
			gpudmaq = NULL;
	}
	/* Free idle decode MoE slabs [2..] during large prefill to keep >1.5 GiB VRAM headroom. */
	if(maxb > 1024 && chmoenslabs > 2){
		int si;
		for(si = 0; si < chmoecap; si++){
			int key = chmoeslotkey[si];
			if(key >= 0){
				chmoeslot[key] = -1;
				chmoeslotkey[si] = -1;
			}
		}
		chmoeused = 0;
		clFinish(gpuq);
		for(si = 2; si < chmoenslabs; si++){
			clReleaseMemObject(chmoeslabs[si]);
			chmoeslabs[si] = NULL;
			chmoeslabbytes[si] = 0;
		}
		chmoenslabs = 2;
		chmoecap = 2 * chmoeperslab;
		fprintf(stderr, "gpu_ocl: reclaimed extra MoE slabs for maxb=%d (keeping %d slots = %.2f GiB ring)\n",
			maxb, chmoecap, (double)chmoecap * (double)chmoestride / (1024.0 * 1024.0 * 1024.0));
	}
	if(!ch_lamq_mode && chmoenslabs >= 2 && chmoeperslab >= chmoene && chmoene > 0 && chmoelat > 0 && chmoedff > 0 && gpudmaq != NULL){
		int maxp = maxb * 10;
		chp_act = clbufnew(CL_MEM_READ_WRITE, (size_t)chmoene * 4, NULL, "chp_act");
		chp_eoff = clbufnew(CL_MEM_READ_WRITE, (size_t)chmoene * 4, NULL, "chp_eoff");
		chp_ecnt = clbufnew(CL_MEM_READ_WRITE, (size_t)chmoene * 4, NULL, "chp_ecnt");
		chp_etok = clbufnew(CL_MEM_READ_WRITE, (size_t)maxp * 4, NULL, "chp_etok");
		chp_ewt = clbufnew(CL_MEM_READ_WRITE, (size_t)maxp * 4, NULL, "chp_ewt");
		chp_tslot = clbufnew(CL_MEM_READ_WRITE, (size_t)maxp * 4, NULL, "chp_tslot");
		chp_meh_csr = clbufnew(CL_MEM_READ_WRITE, (size_t)maxp * (size_t)chmoedff * 4, NULL, "chp_meh_csr");
		chp_meout_csr = clbufnew(CL_MEM_READ_WRITE, (size_t)maxp * (size_t)chmoelat * 4, NULL, "chp_meout_csr");
		chp_mxq1 = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chmoelat, NULL, "chp_mxq1");
		chp_mxd1 = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)(chmoelat >> 5) * 4, NULL, "chp_mxd1");
		chp_mxq2 = clbufnew(CL_MEM_READ_WRITE, (size_t)maxp * (size_t)chmoedff, NULL, "chp_mxq2");
		chp_mxd2 = clbufnew(CL_MEM_READ_WRITE, (size_t)maxp * (size_t)(chmoedff >> 5) * 4, NULL, "chp_mxd2");
		chp_moe_maxb = maxb;
		chp_moe_maxp = maxp;
	}
	chp_aq = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chcfg.nheads * (size_t)chcfg.dhead * 4, NULL, "chp_aq");
	chp_aattno = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chcfg.nheads * (size_t)chcfg.dhead * 4, NULL, "chp_aattno");
	chp_aqin = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)d * 4, NULL, "chp_aqin");
	chp_aiq = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chcfg.dsa_nheads * (size_t)chcfg.dsa_dhead * 4, NULL, "chp_aiq");
	chp_aiw = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chcfg.dsa_nheads * 4, NULL, "chp_aiw");
	chp_dfh = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chcfg.dff * 4, NULL, "chp_dfh");
	chp_mglog = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chcfg.nexperts * 4, NULL, "chp_mglog");
	chp_mlatx = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chcfg.moe_lat * 4, NULL, "chp_mlatx");
	chp_mlatsum = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chcfg.moe_lat * 4, NULL, "chp_mlatsum");
	chp_msh = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)chcfg.shared_dff * 4, NULL, "chp_msh");
	chp_mtmp = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)d * 4, NULL, "chp_mtmp");
	if(chcfg.dff > maxc) maxc = chcfg.dff;
	if(chcfg.shared_dff > maxc) maxc = chcfg.shared_dff;
	if(odim > maxc) maxc = odim;
	if(chcfg.nheads * chcfg.dhead > maxc) maxc = chcfg.nheads * chcfg.dhead;
	if(chcfg.moe_lat > maxc) maxc = chcfg.moe_lat;
	chp_xqs = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)maxc, NULL, "chp_xqs");
	chp_xds = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)((maxc + 63) >> 6) * 4, NULL, "chp_xds");
	chp_xxsums = clbufnew(CL_MEM_READ_WRITE, (size_t)maxb * (size_t)((maxc + 63) >> 6) * 4, NULL, "chp_xxsums");
	{
		size_t totb = (size_t)maxb * (
			(size_t)(chcfg.nres * d + d * 3 + qdim + kdim + vdim + odim * 2 +
			chcfg.gdp_nv + chcfg.gdp_nv * chcfg.gdp_nh +
			chcfg.nheads * chcfg.dhead * 2 + d +
			chcfg.dsa_nheads * chcfg.dsa_dhead + chcfg.dsa_nheads +
			chcfg.dff + chcfg.nexperts + chcfg.moe_lat * 2 + chcfg.shared_dff + d) * 4 +
			(size_t)maxc + (size_t)((maxc + 63) >> 6) * 8);
		fprintf(stderr, "gpu_ocl: chonk prefill scratch: maxb=%d (%.1f MiB VRAM)\n",
			maxb, (double)totb / (1024.0 * 1024.0));
	}
	chpf_maxb = maxb;
	pthread_mutex_unlock(&gpulock);
	return 0;
}

void
gpuchonkpfstart(int sessid, float *embeds, int nt, int needpos)
{
	ChonkSess *cs;
	size_t bg[2] = { (size_t)chcfg.dmodel, (size_t)nt };

	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS || nt <= 0 || nt > chpf_maxb)
		return;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	chsessensure(cs, needpos);
	clwrite(chp_u, CL_FALSE, 0, (size_t)nt * (size_t)chcfg.dmodel * 4, embeds, "chpf embed write");
	chp_xsrc = NULL;
	{
		ClArg a[] = { AMEM(chp_wr), AMEM(chp_u), AINT(chcfg.nres), AINT(chcfg.dmodel) };
		chlaunch(-1, chk_wr_init_b, "chk_wr_init_b", 2, bg, NULL, a, 4);
	}
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkpfattn(int sessid, int layer, int pos0, int nt)
{
	ChonkSess *cs;
	GpuChonkLayerCfg *lc;

	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS || layer < 0 || layer >= chcfg.nlayers)
		return;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	lc = &chlayers[layer];
	chwrreadrms_b(chp_xnorm, chp_wr, lc->wr_aread, lc->rmsatt, chcfg.nres, chcfg.dmodel, chcfg.rmsnormeps, nt);
	if(lc->is_moe)
		chwrreadrms_b(chp_scnorm, chp_wr, lc->lat_reader, lc->lat_prenorm, chcfg.nres, chcfg.dmodel, chcfg.rmsnormeps, nt);
	if(lc->type == 1){
		int qdim = chcfg.gdp_nqk * chcfg.gdp_dk;
		int kdim = qdim * chcfg.gdp_nh;
		int vdim = chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_nh;
		int odim = chcfg.gdp_nv * chcfg.gdp_dv;
		int cdim = qdim + kdim + vdim;
		int K = chcfg.gdp_convk;
		cl_mem cqv = chsub(cs->gdpconv, (size_t)lc->gidx * cdim * (K - 1) * 4, (size_t)cdim * (K - 1) * 4, "chpf cqv");
		cl_mem cst = chsub(cs->gdpstate, (size_t)lc->gidx * chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_dk * 4,
			(size_t)chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_dk * 4, "chpf cst");
		cl_mem qcm = chmem(lc->gdp_qconv), kcm = chmem(lc->gdp_kconv), vcm = chmem(lc->gdp_vconv);
		int qcf = chf32(lc->gdp_qconv), kcf = chf32(lc->gdp_kconv), vcf = chf32(lc->gdp_vconv);
		cl_mem am = chmem(lc->gdp_alog), dm = chmem(lc->gdp_dtbias), om = chmem(lc->gdp_onorm);
		int af = chf32(lc->gdp_alog), df = chf32(lc->gdp_dtbias), of = chf32(lc->gdp_onorm);
		size_t cgsz = (size_t)cdim;
		size_t lsz[2] = { 128, 1 }, gsz[2] = { (size_t)((chcfg.gdp_dv + 7) >> 3) * 128, (size_t)chcfg.gdp_nv };
		size_t onl[2] = { 64, 1 }, ong[2] = { (size_t)((chcfg.gdp_nv + 3) >> 2) * 64, (size_t)nt };

		chgemm(chp_gq, lc->gdp_wq, chp_xnorm, qdim, chcfg.dmodel, nt);
		chgemm(chp_gk, lc->gdp_wk, chp_xnorm, kdim, chcfg.dmodel, nt);
		chgemm(chp_gv, lc->gdp_wv, chp_xnorm, vdim, chcfg.dmodel, nt);
		chgemm(chp_ggate, lc->gdp_wogate, chp_xnorm, odim, chcfg.dmodel, nt);
		chgemm(chp_gdecay, lc->gdp_wdecay, chp_xnorm, chcfg.gdp_nv, chcfg.dmodel, nt);
		chgemm(chp_gbeta, lc->gdp_wbeta, chp_xnorm, chcfg.gdp_nv * chcfg.gdp_nh, chcfg.dmodel, nt);
		if(ch_ver_active && nt <= CHVER_MAX){
			int ti, one = 1;
			size_t st1 = (size_t)chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_dk * 4;
			size_t cv1 = (size_t)cdim * (K - 1) * 4;
			size_t s_ong[2] = { (size_t)((chcfg.gdp_nv + 3) >> 2) * 64, 1 };
			for(ti = 0; ti < nt; ti++){
				clEnqueueCopyBuffer(gpuq, chp_gq, ch_gq, (size_t)ti * qdim * 4, 0, (size_t)qdim * 4, 0, NULL, NULL);
				clEnqueueCopyBuffer(gpuq, chp_gk, ch_gk, (size_t)ti * kdim * 4, 0, (size_t)kdim * 4, 0, NULL, NULL);
				clEnqueueCopyBuffer(gpuq, chp_gv, ch_gv, (size_t)ti * vdim * 4, 0, (size_t)vdim * 4, 0, NULL, NULL);
				clEnqueueCopyBuffer(gpuq, chp_ggate, ch_ggate, (size_t)ti * odim * 4, 0, (size_t)odim * 4, 0, NULL, NULL);
				clEnqueueCopyBuffer(gpuq, chp_gdecay, ch_gdecay, (size_t)ti * chcfg.gdp_nv * 4, 0, (size_t)chcfg.gdp_nv * 4, 0, NULL, NULL);
				clEnqueueCopyBuffer(gpuq, chp_gbeta, ch_gbeta, (size_t)ti * chcfg.gdp_nv * chcfg.gdp_nh * 4, 0, (size_t)chcfg.gdp_nv * chcfg.gdp_nh * 4, 0, NULL, NULL);

				{
					ClArg ca[] = {
						AMEM(ch_gq), AMEM(ch_gk), AMEM(ch_gv), AMEM(cqv),
						AMEM(qcm), AINT(qcf), AMEM(kcm), AINT(kcf), AMEM(vcm), AINT(vcf),
						AINT(qdim), AINT(kdim), AINT(vdim), AINT(K), AINT(one),
					};
					ClArg ga[] = {
						AMEM(cst), AMEM(ch_gy), AMEM(ch_gq), AMEM(ch_gk), AMEM(ch_gv),
						AMEM(ch_ggate), AMEM(ch_gdecay), AMEM(ch_gbeta),
						AMEM(am), AINT(af), AMEM(dm), AINT(df),
						AINT(chcfg.gdp_nv), AINT(chcfg.gdp_dk), AINT(chcfg.gdp_dv), AINT(chcfg.gdp_nh), AINT(one),
					};
					ClArg oa[] = {
						AMEM(ch_gy), AMEM(om), AINT(of), AINT(chcfg.gdp_nv), AINT(chcfg.gdp_dv), AFLT(chcfg.rmsnormeps), AINT(one),
					};
					chlaunch(CHP_CONV1D, chk_conv1d_qkv_pf, "chver conv1d", 1, &cgsz, NULL, ca, 15);
					chlaunch(CHP_GDP, chk_gdp_pf, "chver gdp", 2, gsz, lsz, ga, 17);
					chlaunch(CHP_GDP, chk_gdp_onorm_pf, "chver gdp onorm", 2, s_ong, onl, oa, 7);
				}

				clEnqueueCopyBuffer(gpuq, ch_gy, chp_gy, 0, (size_t)ti * odim * 4, (size_t)odim * 4, 0, NULL, NULL);
				if(ti < nt - 1){
					clEnqueueCopyBuffer(gpuq, cst, ch_ver_st[ti], 0, (size_t)lc->gidx * st1, st1, 0, NULL, NULL);
					clEnqueueCopyBuffer(gpuq, cqv, ch_ver_cv[ti], 0, (size_t)lc->gidx * cv1, cv1, 0, NULL, NULL);
				}
			}
			chgemm(chp_u, lc->gdp_wo, chp_gy, chcfg.dmodel, odim, nt);
			clReleaseMemObject(cqv); clReleaseMemObject(cst);
		} else {
		{
			ClArg ca[] = {
				AMEM(chp_gq), AMEM(chp_gk), AMEM(chp_gv), AMEM(cqv),
				AMEM(qcm), AINT(qcf), AMEM(kcm), AINT(kcf), AMEM(vcm), AINT(vcf),
				AINT(qdim), AINT(kdim), AINT(vdim), AINT(K), AINT(nt),
			};
			chlaunch(CHP_CONV1D, chk_conv1d_qkv_pf, "chpf conv1d", 1, &cgsz, NULL, ca, 15);
		}
		if(chp_gdp_mt > 0 && chcfg.gdp_dk == 128){
			int tstep = chp_gdp_mt / chcfg.gdp_nh;
			int tb;
			for(tb = 0; tb < nt; tb += tstep){
				int tn = (nt - tb < tstep) ? (nt - tb) : tstep;
				int mt = tn * chcfg.gdp_nh;
				int nchunks = (mt + 63) / 64;
				size_t pl[2] = { 256, 1 }, pg[2] = { 256, (size_t)chcfg.gdp_nv * (size_t)nchunks };
				size_t sl[2] = { 16, 8 }, sg2[2] = { 16, (size_t)chcfg.gdp_nv * (size_t)(chcfg.gdp_dv >> 4) * 8 };
				ClArg pa[] = {
					AMEM(chp_gw), AMEM(chp_gu), AMEM(chp_gqdec), AMEM(chp_gkdec), AMEM(chp_gqk), AMEM(chp_gglast),
					AMEM(chp_gq), AMEM(chp_gk), AMEM(chp_gv), AMEM(chp_gdecay), AMEM(chp_gbeta),
					AMEM(am), AINT(af), AMEM(dm), AINT(df),
					AINT(chcfg.gdp_nv), AINT(chcfg.gdp_dv), AINT(chcfg.gdp_nh), AINT(tb), AINT(nt), AINT(mt), AINT(nchunks),
				};
				ClArg sa[] = {
					AMEM(cst), AMEM(chp_gy), AMEM(chp_ggate),
					AMEM(chp_gw), AMEM(chp_gu), AMEM(chp_gqdec), AMEM(chp_gkdec), AMEM(chp_gqk), AMEM(chp_gglast),
					AINT(chcfg.gdp_nv), AINT(chcfg.gdp_dv), AINT(chcfg.gdp_nh), AINT(tb), AINT(nt), AINT(mt), AINT(nchunks),
				};
				chlaunch(CHP_GDP_PREP, chk_gdp_chunk_prep, "chpf gdp chunk prep", 2, pg, pl, pa, 22);
				chlaunch(CHP_GDP_STATE, chk_gdp_chunk_state, "chpf gdp chunk state", 2, sg2, sl, sa, 16);
			}
		} else {
			ClArg ga[] = {
				AMEM(cst), AMEM(chp_gy), AMEM(chp_gq), AMEM(chp_gk), AMEM(chp_gv),
				AMEM(chp_ggate), AMEM(chp_gdecay), AMEM(chp_gbeta),
				AMEM(am), AINT(af), AMEM(dm), AINT(df),
				AINT(chcfg.gdp_nv), AINT(chcfg.gdp_dk), AINT(chcfg.gdp_dv), AINT(chcfg.gdp_nh), AINT(nt),
			};
			chlaunch(CHP_GDP, chk_gdp_pf, "chpf gdp", 2, gsz, lsz, ga, 17);
		}
		{
			ClArg oa[] = {
				AMEM(chp_gy), AMEM(om), AINT(of), AINT(chcfg.gdp_nv), AINT(chcfg.gdp_dv), AFLT(chcfg.rmsnormeps), AINT(nt),
			};
			chlaunch(CHP_GDP, chk_gdp_onorm_pf, "chpf gdp onorm", 2, ong, onl, oa, 7);
		}
		chgemm(chp_u, lc->gdp_wo, chp_gy, chcfg.dmodel, odim, nt);
		clReleaseMemObject(cqv); clReleaseMemObject(cst);
		}
	} else {
		int hd = chcfg.dhead, nh = chcfg.nheads, idxh = chcfg.dsa_nheads, idxd = chcfg.dsa_dhead;
		int topk = chcfg.dsa_topk;
		float attnscale = 1.0f / sqrtf((float)hd);
		float wscale = (1.0f / sqrtf((float)idxd)) * (1.0f / sqrtf((float)idxh));
		float *hk = cs->hostk + (size_t)lc->fidx * (size_t)cs->capseq * (size_t)hd;
		float *hv = cs->hostv + (size_t)lc->fidx * (size_t)cs->capseq * (size_t)hd;
		size_t ibase = (size_t)lc->fidx * cs->capseq * idxd * 4;
		cl_mem ic = chsub(cs->idxcache, ibase, (size_t)cs->capseq * idxd * 4, "chpf ic");
		cl_mem ip = chsub(cs->idxcache, ibase + (size_t)pos0 * idxd * 4, (size_t)nt * idxd * 4, "chpf ip");

		chkvstageensure(topk);
		chkvnewensure(nt);
		chgemm(chp_aq, lc->wq, chp_xnorm, nh * hd, chcfg.dmodel, nt);
		chgemm(ch_knew, lc->wk, chp_xnorm, hd, chcfg.dmodel, nt);
		chgemm(ch_vnew, lc->wv, chp_xnorm, hd, chcfg.dmodel, nt);
		clread(ch_knew, CL_FALSE, 0, (size_t)nt * (size_t)hd * 4, hk + (size_t)pos0 * (size_t)hd, "chpf knew read");
		clread(ch_vnew, CL_TRUE, 0, (size_t)nt * (size_t)hd * 4, hv + (size_t)pos0 * (size_t)hd, "chpf vnew read");
		{
			cl_mem qwm = chmem(lc->dsa_qinw), qbm = chmem(lc->dsa_qinb);
			int qwf = chf32(lc->dsa_qinw), qbf = chf32(lc->dsa_qinb);
			cl_mem kwm = chmem(lc->dsa_knormw), kbm = chmem(lc->dsa_knormb);
			int kwf = chf32(lc->dsa_knormw), kbf = chf32(lc->dsa_knormb);
			cl_ulong zero = 0, ipoff = (cl_ulong)pos0 * (cl_ulong)idxd;
			size_t lnl[2] = { 128, 1 }, lng[2] = { 128, (size_t)nt };

			ClArg qa[] = { AMEM(chp_aqin), AU64(zero), AMEM(chp_xnorm), AU64(zero), AMEM(qwm), AINT(qwf), AMEM(qbm), AINT(qbf), AINT(chcfg.dmodel), AFLT(chcfg.dsa_normeps) };
			ClArg ka[] = { AMEM(ic), AU64(ipoff), AMEM(ic), AU64(ipoff), AMEM(kwm), AINT(kwf), AMEM(kbm), AINT(kbf), AINT(idxd), AFLT(chcfg.dsa_normeps) };
			chlaunch(CHP_LN, chk_layernorm_b, "chpf ln qin", 2, lng, lnl, qa, 10);
			chgemm(chp_aiq, lc->dsa_wqb, chp_aqin, idxh * idxd, chcfg.dmodel, nt);
			chgemm(chp_aiw, lc->dsa_wproj, chp_xnorm, idxh, chcfg.dmodel, nt);
			chgemm(ip, lc->dsa_wk, chp_xnorm, idxd, chcfg.dmodel, nt);
			chlaunch(CHP_LN, chk_layernorm_b, "chpf ln k", 2, lng, lnl, ka, 10);
		}
		if(pos0 + nt <= topk){
			size_t al[2] = { 16, 1 }, ag[2] = { (size_t)nh * 16, (size_t)nt };
			ClArg aa[] = { AMEM(chp_aattno), AMEM(chp_aq), AMEM(ch_kstage), AMEM(ch_vstage), AINT(pos0), AINT(nh), AINT(hd), AFLT(attnscale) };
			chkvpushrows(hk, hv, NULL, pos0 + nt, hd);
			chlaunch(CHP_ATTN, chk_attn_pf, "chpf attn_pf", 2, ag, al, aa, 8);
		} else {
			enum { DSA_BT = 64 };
			int maxnpos = pos0 + nt;
			int need_sc = DSA_BT * maxnpos;
			int need_sel = DSA_BT * topk;
			int tbase;
			if(need_sc > chp_dsa_sc_cap){
				if(chp_dsa_sc != NULL) clReleaseMemObject(chp_dsa_sc);
				chp_dsa_sc = clbufnew(CL_MEM_READ_WRITE, (size_t)need_sc * 4, NULL, "chp_dsa_sc");
				chp_dsa_sc_cap = need_sc;
			}
			if(need_sel > chp_dsa_sel_cap){
				if(chp_dsa_sel != NULL) clReleaseMemObject(chp_dsa_sel);
				chp_dsa_sel = clbufnew(CL_MEM_READ_WRITE, (size_t)need_sel * 4, NULL, "chp_dsa_sel");
				chp_dsa_sel_cap = need_sel;
			}
			chselhostensure(need_sel);
			chselstageensure(need_sel);
			if(maxnpos > ch_kvremapcap){
				free(ch_kvremap);
				ch_kvremap = (int*)malloc((size_t)maxnpos * sizeof(int));
				if(ch_kvremap == NULL) cldie("ch kvremap alloc", CL_OUT_OF_HOST_MEMORY);
				ch_kvremapcap = maxnpos;
			}
			if(ch_kvstagecap > ch_kvuniqcap){
				free(ch_kvuniq);
				ch_kvuniq = (int*)malloc((size_t)ch_kvstagecap * sizeof(int));
				if(ch_kvuniq == NULL) cldie("ch kvuniq alloc", CL_OUT_OF_HOST_MEMORY);
				ch_kvuniqcap = ch_kvstagecap;
			}
			for(tbase = 0; tbase < nt; tbase += DSA_BT){
				int bt = (nt - tbase < DSA_BT) ? (nt - tbase) : DSA_BT;
				int bmaxnpos = pos0 + tbase + bt;
				int dense_end = (pos0 + tbase < topk) ? (topk - pos0 - tbase) : 0;
				int s0;
				size_t sl[2] = { 128, 1 };
				size_t sg[2] = { (size_t)((bmaxnpos + 127) >> 7) * 128, (size_t)((bt + 7) >> 3) };
				size_t tl[2] = { 256, 1 };
				size_t tg[2] = { 256, (size_t)bt };
				size_t al[2] = { 16, 4 };
				if(dense_end > bt)
					dense_end = bt;
				if(dense_end > 0){
					size_t agd[2] = { (size_t)((nh + 3) >> 2) * 16, (size_t)dense_end * 4 };
					ClArg aa[] = {
						AMEM(chp_aattno), AMEM(chp_aq), AMEM(ch_kstage), AMEM(ch_vstage), AMEM(ch_selstage),
						AINT(tbase), AINT(pos0), AINT(nh), AINT(hd), AINT(topk), AFLT(attnscale),
					};
					chkvpushrows(hk, hv, NULL, topk, hd);
					chlaunch(CHP_ATTN, chk_attn_sparse_pf, "chpf attn_sparse_pf dense", 2, agd, al, aa, 11);
				}
				if(bmaxnpos > topk){
					{
						ClArg sa[] = {
							AMEM(chp_dsa_sc), AMEM(chp_aiq), AMEM(chp_aiw), AMEM(ic),
							AINT(tbase), AINT(pos0), AINT(bmaxnpos), AINT(maxnpos),
							AINT(idxh), AINT(idxd), AFLT(wscale), AINT(bt),
						};
						ClArg ta[] = { AMEM(chp_dsa_sel), AMEM(chp_dsa_sc), AINT(tbase), AINT(pos0), AINT(maxnpos), AINT(topk) };
						chlaunch(CHP_DSA, chk_dsa_score_pf, "chpf dsa_score_pf", 2, sg, sl, sa, 12);
						chlaunch(CHP_DSA, chk_dsa_topk_pf, "chpf dsa_topk_pf", 2, tg, tl, ta, 6);
					}

					clread(chp_dsa_sel, CL_TRUE, 0, (size_t)bt * (size_t)topk * sizeof(int), ch_selhost, "chpf dsa sel read");
					for(s0 = dense_end; s0 < bt; ){
						int nuniq = 0, s1 = s0, ti, j;
						int sub_tbase = tbase + s0;
						memset(ch_kvremap, -1, (size_t)bmaxnpos * sizeof(int));
						while(s1 < bt){
							int *srcsel = ch_selhost + (size_t)s1 * (size_t)topk;
							int add = 0;
							for(j = 0; j < topk; j++){
								int pj = srcsel[j];
								if(ch_kvremap[pj] == -1){
									ch_kvremap[pj] = -2;
									add++;
								}
							}
							if(s1 > s0 && nuniq + add > ch_kvstagecap){
								for(j = 0; j < topk; j++){
									int pj = srcsel[j];
									if(ch_kvremap[pj] == -2)
										ch_kvremap[pj] = -1;
								}
								break;
							}
							for(j = 0; j < topk; j++){
								int pj = srcsel[j];
								if(ch_kvremap[pj] == -2){
									ch_kvremap[pj] = nuniq;
									ch_kvuniq[nuniq++] = pj;
								}
							}
							s1++;
						}
						chkvpushrows(hk, hv, ch_kvuniq, nuniq, hd);
						for(ti = s0; ti < s1; ti++){
							int *srcsel = ch_selhost + (size_t)ti * (size_t)topk;
							for(j = 0; j < topk; j++)
								srcsel[j] = ch_kvremap[srcsel[j]];
						}
						clwrite(ch_selstage, CL_TRUE, 0, (size_t)(s1 - s0) * (size_t)topk * sizeof(int),
							ch_selhost + (size_t)s0 * (size_t)topk, "chpf selstage write");
						{
							size_t ags[2] = { (size_t)((nh + 3) >> 2) * 16, (size_t)(s1 - s0) * 4 };
							ClArg aa[] = {
								AMEM(chp_aattno), AMEM(chp_aq), AMEM(ch_kstage), AMEM(ch_vstage), AMEM(ch_selstage),
								AINT(sub_tbase), AINT(pos0), AINT(nh), AINT(hd), AINT(topk), AFLT(attnscale),
							};
							chlaunch(CHP_ATTN, chk_attn_sparse_pf, "chpf attn_sparse_pf", 2, ags, al, aa, 11);
						}
						s0 = s1;
					}
				}
			}
		}
		chgemm(chp_u, lc->wo, chp_aattno, chcfg.dmodel, nh * hd, nt);
		clReleaseMemObject(ic);
		clReleaseMemObject(ip);
	}
	chwrwrite_b(chp_wr, chp_u, lc->wr_awrite, lc->wr_aretain, chcfg.nres, chcfg.dmodel, nt);
	if(getenv("AIGPU_MOE_DBG") && getenv("AIGPU_MOE_DBG")[0] >= '3'){ struct timespec ts0, ts1; clock_gettime(CLOCK_MONOTONIC, &ts0); clFinish(gpuq); clock_gettime(CLOCK_MONOTONIC, &ts1); fprintf(stderr, "pfattn L=%d type=%d ms=%.1f\n", layer, lc->type, (ts1.tv_sec - ts0.tv_sec)*1000.0 + (ts1.tv_nsec - ts0.tv_nsec)*1e-6); }
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkpfdense(int sessid, int layer, int nt)
{
	GpuChonkLayerCfg *lc;
	(void)sessid;

	if(!chready || layer < 0 || layer >= chcfg.nlayers)
		return;
	pthread_mutex_lock(&gpulock);
	lc = &chlayers[layer];
	chwrreadrms_b(chp_xnorm, chp_wr, lc->wr_fread, lc->rmsffn, chcfg.nres, chcfg.dmodel, chcfg.rmsnormeps, nt);
	chgemm(chp_dfh, lc->w1, chp_xnorm, chcfg.dff, chcfg.dmodel, nt);
	chcrelu2(chp_dfh, nt * chcfg.dff, chcfg.sqreluclamp);
	chgemm(chp_u, lc->w2, chp_dfh, chcfg.dmodel, chcfg.dff, nt);
	chwrwrite_b(chp_wr, chp_u, lc->wr_fwrite, lc->wr_fretain, chcfg.nres, chcfg.dmodel, nt);
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkpfmoepre(int sessid, int layer, int nt, float *mglog, float *latx)
{
	GpuChonkLayerCfg *lc;
	cl_event ev = NULL;
	cl_int err;
	(void)sessid;

	if(!chready || layer < 0 || layer >= chcfg.nlayers)
		return;
	pthread_mutex_lock(&gpulock);
	lc = &chlayers[layer];
	chwrreadrms_b(chp_xnorm, chp_wr, lc->wr_fread, lc->rmsffn, chcfg.nres, chcfg.dmodel, chcfg.rmsnormeps, nt);
	chgemm(chp_mglog, lc->gate, chp_scnorm, chcfg.nexperts, chcfg.dmodel, nt);
	chgemm(chp_mlatx, lc->lat_down, chp_scnorm, chcfg.moe_lat, chcfg.dmodel, nt);
	err = clEnqueueReadBuffer(gpuq, chp_mglog, CL_FALSE, 0, (size_t)nt * chcfg.nexperts * 4, mglog, 0, NULL, NULL);
	if(err != CL_SUCCESS) gpuwarn("chpf mglog", err);
	err = clEnqueueReadBuffer(gpuq, chp_mlatx, CL_FALSE, 0, (size_t)nt * chcfg.moe_lat * 4, latx, 0, NULL, &ev);
	if(err != CL_SUCCESS) gpuwarn("chpf latx", err);
	if(getenv("AIGPU_MOE_DBG") && getenv("AIGPU_MOE_DBG")[0] >= '3'){ struct timespec ts0, ts1; clock_gettime(CLOCK_MONOTONIC, &ts0); clFinish(gpuq); clock_gettime(CLOCK_MONOTONIC, &ts1); fprintf(stderr, "pfmoepre_ro L=%d ms=%.1f\n", layer, (ts1.tv_sec - ts0.tv_sec)*1000.0 + (ts1.tv_nsec - ts0.tv_nsec)*1e-6); }
	chgemm(chp_msh, lc->shr_w1, chp_xnorm, chcfg.shared_dff, chcfg.dmodel, nt);
	chcrelu2(chp_msh, nt * chcfg.shared_dff, chcfg.sqreluclamp);
	chgemm(chp_mtmp, lc->shr_w2, chp_msh, chcfg.dmodel, chcfg.shared_dff, nt);
	if(getenv("AIGPU_MOE_DBG") && getenv("AIGPU_MOE_DBG")[0] >= '3'){ struct timespec ts0, ts1; clock_gettime(CLOCK_MONOTONIC, &ts0); clFinish(gpuq); clock_gettime(CLOCK_MONOTONIC, &ts1); fprintf(stderr, "pfmoepre_sh L=%d ms=%.1f\n", layer, (ts1.tv_sec - ts0.tv_sec)*1000.0 + (ts1.tv_nsec - ts0.tv_nsec)*1e-6); }
	clFlush(gpuq);
	pthread_mutex_unlock(&gpulock);
	if(ev != NULL){
		clWaitForEvents(1, &ev);
		clReleaseEvent(ev);
	}
}

int
gpuchonkpfmoeready(void)
{
	const char *e = getenv("AIGPU_NOPFMOE");
	if(e != NULL && e[0] != '\0' && e[0] != '0')
		return 0;
	return chready && gpudmaq != NULL && chmoenslabs >= 2 && chmoeperslab >= chmoene && chp_moe_maxb > 0;
}

static double chpfstat_dmatot, chpfstat_dmawait, chpfstat_dmacopy, chpfstat_dmaenq;
static double chpfstat_runtot, chpfstat_runq1, chpfstat_runw1, chpfstat_runq2, chpfstat_runw2, chpfstat_runred, chpfstat_runpost;

static int
chmoedbg(void)
{
	static int cached = -1;
	if(cached < 0){
		const char *e = getenv("AIGPU_MOE_DBG");
		cached = (e != NULL && e[0] >= '1' && e[0] <= '9') ? (e[0] - '0') : 0;
	}
	return cached;
}

typedef struct PfDmaCopyCtx PfDmaCopyCtx;
struct PfDmaCopyCtx {
	void **w1ptrs, **w2ptrs;
	long long str, w1b, w2b;
	void (*parcopy)(unsigned char *dst, int e0, int e1, void **w1, void **w2, long long str, long long w1b);
};

static void
chpfdmacopy(unsigned char *dst, int e0, int e1, void *arg)
{
	PfDmaCopyCtx *c = (PfDmaCopyCtx*)arg;
	int i;

	if(c->parcopy != NULL){
		c->parcopy(dst, e0, e1, c->w1ptrs, c->w2ptrs, c->str, c->w1b);
		return;
	}
	for(i = e0; i < e1; i++){
		size_t doff = (size_t)(i - e0) * (size_t)c->str;
		memcpy(dst + doff, c->w1ptrs[i], (size_t)c->w1b);
		memcpy(dst + doff + (size_t)c->w1b, c->w2ptrs[i], (size_t)c->w2b);
	}
}

/* Generic double-buffered async MoE prefill DMA streamer on gpudmaq.
 * Shared backbone for streaming expert blobs of fixed stride into slab
 * buffers while the previous layer's compute runs on the alternate slab. */
static void
pfringensure(size_t ringsz)
{
	int ri0;

	if(chpf_ring[0] != NULL && chpf_ring[1] != NULL)
		return;
	pthread_mutex_lock(&gpulock);
	for(ri0 = 0; ri0 < 2; ri0++){
		cl_int merr = CL_SUCCESS;
		if(chpf_ring[ri0] != NULL)
			continue;
		chpf_ring[ri0] = (unsigned char*)gpupinalloc(CL_MEM_READ_WRITE, ringsz, gpudmaq, CL_MAP_WRITE, &chpf_ring_mem[ri0], &merr);
		if(chpf_ring[ri0] == NULL)
			chpf_ring[ri0] = malloc(ringsz);
	}
	pthread_mutex_unlock(&gpulock);
}

static cl_int
pfdmarun(cl_mem slab, int nexp, long long str,
	cl_event *evcomp, cl_event *evdma,
	void (*copyfn)(unsigned char *dst, int e0, int e1, void *ctx), void *copyctx,
	double *waitout, double *copyout, double *enqout)
{
	size_t ringsz = 64ULL << 20;
	int eid, per, ri = 0;
	cl_int err = CL_SUCCESS;
	double twait = 0.0, tcopy = 0.0, tenq = 0.0;

	pfringensure(ringsz);
	per = (int)(ringsz / (size_t)str);
	if(per < 1)
		per = 1;

	pthread_mutex_lock(&gpulock);
	if(evcomp != NULL && *evcomp != NULL){
		clEnqueueBarrierWithWaitList(gpudmaq, 1, evcomp, NULL);
		clReleaseEvent(*evcomp);
		*evcomp = NULL;
	}
	pthread_mutex_unlock(&gpulock);

	for(eid = 0; eid < nexp; eid += per){
		int e1 = (eid + per < nexp) ? (eid + per) : nexp;
		size_t sz = (size_t)(e1 - eid) * (size_t)str;
		size_t off = (size_t)eid * (size_t)str;
		cl_event wev = NULL;
		double ta, tb;

		pthread_mutex_lock(&gpulock);
		wev = chpf_rev[ri];
		chpf_rev[ri] = NULL;
		pthread_mutex_unlock(&gpulock);
		if(wev != NULL){
			ta = gpunowms();
			clWaitForEvents(1, &wev);
			clReleaseEvent(wev);
			twait += gpunowms() - ta;
		}
		ta = gpunowms();
		copyfn(chpf_ring[ri], eid, e1, copyctx);
		tb = gpunowms();
		tcopy += tb - ta;
		pthread_mutex_lock(&gpulock);
		err |= clEnqueueWriteBuffer(gpudmaq, slab, CL_FALSE, off, sz,
			chpf_ring[ri], 0, NULL, &chpf_rev[ri]);
		clFlush(gpudmaq);
		pthread_mutex_unlock(&gpulock);
		tenq += gpunowms() - tb;
		ri ^= 1;
	}
	pthread_mutex_lock(&gpulock);
	if(evdma != NULL){
		if(*evdma != NULL)
			clReleaseEvent(*evdma);
		*evdma = NULL;
		clEnqueueMarkerWithWaitList(gpudmaq, 0, NULL, evdma);
	}
	clFlush(gpudmaq);
	pthread_mutex_unlock(&gpulock);

	if(waitout) *waitout = twait;
	if(copyout) *copyout = tcopy;
	if(enqout) *enqout = tenq;
	return err;
}

typedef struct QwenPfLayerCtx QwenPfLayerCtx;
struct QwenPfLayerCtx {
	int layer;
	size_t *offs;
	long long str;
};

enum { PF_NSLABS = 2 };
static cl_mem pf_slab[PF_NSLABS];
static size_t pf_slabsz;
static size_t *pf_expoff[PF_NSLABS];
static cl_event pf_evdma[PF_NSLABS], pf_evcomp[PF_NSLABS];

static void
qwenpflayercopy(unsigned char *dst, int e0, int e1, void *arg)
{
	QwenPfLayerCtx *c = (QwenPfLayerCtx*)arg;
	int e, base = c->layer * moecache.nexperts;
	size_t off0 = c->offs[e0];

	for(e = e0; e < e1; e++){
		MoeExpSrc *src = &moecache.srcs[base + e];
		unsigned char *p = dst + (c->offs[e] - off0);
		memcpy(p + src->off1, src->d1, (size_t)src->tb1);
		memcpy(p + src->off3, src->d3, (size_t)src->tb3);
		memcpy(p + src->off2, src->d2, (size_t)src->tb2);
	}
}

static pthread_t pf_thr;
static pthread_mutex_t pf_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pf_cond = PTHREAD_COND_INITIALIZER;
static int pf_thr_on;
static int pf_stop;
static int pf_qhead, pf_qtail, pf_qcount;
static int pf_qslot[PF_NSLABS * 2];
static int pf_qlayer[PF_NSLABS * 2];
static int pf_slotbusy[PF_NSLABS];
static double pf_dbg_copy, pf_dbg_wait, pf_dbg_mwait, pf_dbg_lock, pf_dbg_enq;

static void gpumoepfdmarun(int slotbuf, int layer);

static void *
pfdmathr(void *arg)
{
	(void)arg;
	for(;;){
		int slot, layer;
		pthread_mutex_lock(&pf_mu);
		while(pf_qcount == 0 && !pf_stop)
			pthread_cond_wait(&pf_cond, &pf_mu);
		if(pf_qcount == 0 && pf_stop){
			pthread_mutex_unlock(&pf_mu);
			break;
		}
		slot = pf_qslot[pf_qtail];
		layer = pf_qlayer[pf_qtail];
		pf_qtail = (pf_qtail + 1) % (PF_NSLABS * 2);
		pf_qcount--;
		pthread_mutex_unlock(&pf_mu);

		gpumoepfdmarun(slot, layer);

		pthread_mutex_lock(&pf_mu);
		pf_slotbusy[slot] = 0;
		pthread_cond_broadcast(&pf_cond);
		pthread_mutex_unlock(&pf_mu);
	}
	return NULL;
}

static void pfstageensure(int slotbuf, size_t need);

void
gpumoepfprepin(void)
{
	long long maxlay = 0;
	int l, e, ne = moecache.nexperts;

	if(!gpumoecacheactive() || ne <= 0 || ne > MOEMAXHOT)
		return;
	if(getenv("AIGPU_PFSTREAM") != NULL && getenv("AIGPU_PFSTREAM")[0] == '0')
		return;
	for(l = 0; l < moecache.nlayers; l++){
		long long lay = 0;
		for(e = 0; e < ne; e++){
			MoeExpSrc *src = &moecache.srcs[l * ne + e];
			if(!src->supported)
				return;
			lay += (long long)((src->totbytes + 255) & ~255ULL);
		}
		if(lay > maxlay)
			maxlay = lay;
	}
	if(maxlay <= 0)
		return;
	pthread_mutex_lock(&gpulock);
	if(gpudmaq == NULL){
		cl_int derr = CL_SUCCESS;
		gpudmaq = clCreateCommandQueueWithProperties(gpuctx, gpudev, NULL, &derr);
		if(derr != CL_SUCCESS || gpudmaq == NULL)
			gpudmaq = NULL;
	}
	/* Pre-pin PLE staging and KV readback buffers at engine start so the first
	 * prefill matches steady-state turn-2+ latency without mid-forward gpupinalloc stalls. */
	if(gpuq != NULL){
		GpuModelCfg *m = &gpumodel;
		if(m->pleembeddim > 0){
			size_t pleneed = 32768UL * (size_t)m->pleembeddim * sizeof(float);
			for(l = 0; l < m->nlayers; l++)
				if(gpulayers[l].plekey > 0)
					plestageensure(l & 127, pleneed);
		}
		if(m->nkvheads > 0 && m->dhead > 0){
			size_t kvneed = 32768UL * (size_t)m->nkvheads * 2UL * ((size_t)(m->dhead >> 1) + 4UL);
			kvrdpinensure(kvneed);
		}
	}
	pthread_mutex_unlock(&gpulock);
	if(gpudmaq != NULL){
		for(l = 0; l < PF_NSLABS; l++)
			pfstageensure(l, (size_t)maxlay);
	}
}

/* Shrink decode MoE cache by just enough VRAM for PF_NSLABS full-layer tick-tock
 * slabs, leaving the rest of the decode cache warm (no Chonk-style rewarm).
 * Returns 0 on success, -1 if unavailable or disabled. */
int
gpumoepfbegin(void)
{
	long long maxlay = 0, need;
	int l, e, ne = moecache.nexperts;
	cl_int err = CL_SUCCESS;

	if(pf_active)
		return 0;
	if(!gpumoecacheactive() || ne <= 0 || ne > MOEMAXHOT)
		return -1;
	if(getenv("AIGPU_PFSTREAM") != NULL && getenv("AIGPU_PFSTREAM")[0] == '0')
		return -1;
	for(l = 0; l < moecache.nlayers; l++){
		long long lay = 0;
		for(e = 0; e < ne; e++){
			MoeExpSrc *src = &moecache.srcs[l * ne + e];
			if(!src->supported)
				return -1;
			lay += (long long)((src->totbytes + 255) & ~255ULL);
		}
		if(lay > maxlay)
			maxlay = lay;
	}
	if(maxlay <= 0)
		return -1;
	need = maxlay;

	pthread_mutex_lock(&gpulock);
	if(gpudmaq == NULL){
		cl_int derr = CL_SUCCESS;
		gpudmaq = clCreateCommandQueueWithProperties(gpuctx, gpudev, NULL, &derr);
		if(derr != CL_SUCCESS || gpudmaq == NULL){
			gpudmaq = NULL;
			pthread_mutex_unlock(&gpulock);
			return -1;
		}
	}
	if(gpuvramtotal > 0){
		if(gpuvramused() + need * PF_NSLABS > gpuvramlimit())
			moecacheshrink(need * PF_NSLABS);
		if(gpuvramused() + need * PF_NSLABS > gpuvramlimit()){
			pthread_mutex_unlock(&gpulock);
			return -1;
		}
	}
	for(l = 0; l < PF_NSLABS; l++){
		pf_slab[l] = clCreateBuffer(gpuctx, CL_MEM_READ_ONLY, (size_t)need, NULL, &err);
		if(pf_slab[l] == NULL || err != CL_SUCCESS)
			break;
	}
	if(l < PF_NSLABS){
		while(--l >= 0){
			clReleaseMemObject(pf_slab[l]);
			pf_slab[l] = NULL;
		}
		pthread_mutex_unlock(&gpulock);
		return -1;
	}
	for(l = 0; l < PF_NSLABS; l++){
		pf_expoff[l] = (size_t*)malloc((size_t)ne * sizeof(size_t));
		if(pf_expoff[l] == NULL){
			int j;
			for(j = 0; j < PF_NSLABS; j++){
				free(pf_expoff[j]); pf_expoff[j] = NULL;
				clReleaseMemObject(pf_slab[j]); pf_slab[j] = NULL;
			}
			pthread_mutex_unlock(&gpulock);
			return -1;
		}
	}
	pf_slabsz = (size_t)need;
	gpuvrambytes += need * PF_NSLABS;
	/* Pre-size scratcharena to its peak streaming size before layer 0 so
	 * arenaensure() never triggers a mid-forward gpufinish + realloc stall. */
	{
		GpuModelCfg *m = &gpumodel;
		size_t plewant = 0, moewant = 0, want = 0;
		if(m->pleembeddim > 0 && m->hccount > 0)
			plewant = 2UL * arenaalignup(8192UL * (size_t)m->hccount * (size_t)m->dmodel * sizeof(float));
		if(moecache.moedff > 0){
			int nsb = (moecache.moedff + 127) >> 7;
			size_t hb = 65536UL * (size_t)moecache.moedff * sizeof(float);
			size_t hbq8 = 65536UL * (size_t)nsb * V3XACTSZ;
			moewant = 2UL * arenaalignup(hb) + arenaalignup(hbq8);
		}
		want = (plewant > moewant) ? plewant : moewant;
		if(want > scratcharena.cap && (gpuvramtotal <= 0 || gpuvramused() + (long long)(want - scratcharena.cap) <= gpuvramlimit()))
			arenaensure(want);
	}
	pf_active = 1;
	pf_stop = 0;
	pf_qhead = pf_qtail = pf_qcount = 0;
	pf_dbg_copy = pf_dbg_wait = pf_dbg_mwait = pf_dbg_lock = pf_dbg_enq = 0.0;
	memset(pf_slotbusy, 0, sizeof(pf_slotbusy));
	if(pthread_create(&pf_thr, NULL, pfdmathr, NULL) == 0)
		pf_thr_on = 1;
	fprintf(stderr, "gpu_ocl: Qwen4 prefill ring ready (%dx%.0f MiB VRAM, async=%d, decode cache kept warm)\n",
		PF_NSLABS, (double)need / (1024.0 * 1024.0), pf_thr_on);
	pthread_mutex_unlock(&gpulock);
	return 0;
}

static void
pfdmawait(int slotbuf)
{
	double t0 = 0.0;
	int dbg = (getenv("AIGPU_PF_DBG") != NULL);

	if(!pf_thr_on)
		return;
	pthread_mutex_lock(&pf_mu);
	if(pf_slotbusy[slotbuf]){
		if(dbg) t0 = gpunowms();
		while(pf_slotbusy[slotbuf] && !gpuhaserr()){
			struct timespec ts;
			clock_gettime(CLOCK_REALTIME, &ts);
			ts.tv_sec += 1;
			pthread_cond_timedwait(&pf_cond, &pf_mu, &ts);
		}
		if(dbg) pf_dbg_mwait += gpunowms() - t0;
	}
	pthread_mutex_unlock(&pf_mu);
}

/* Double-buffered pinned staging: pre-pinned in gpumoepfprepin() at model load
 * (avoiding the +215ms mid-forward gpupinalloc stall on layer 1) so CPU memcpy
 * (66ms/layer) overlaps with PCIe H2D DMA (58ms/layer), cutting the 4k-16k floor
 * from ~5.5s (serial 124ms/layer) to ~3.5s (~2.85s once PTEs are warm).
 * NOTE: direct clEnqueueWriteBuffer from read-only file mmap (zero-copy span)
 * hit enq=66.6s (1.66s/layer, 475 MB/s) in Intel NEO vs 8.6ms with gpupinalloc;
 * posix_memalign staging also regressed (enq=790ms + copy=3.55s). */
static cl_mem pf_stage_mem[PF_NSLABS];
static unsigned char *pf_stage_ptr[PF_NSLABS];
static size_t pf_stage_cap[PF_NSLABS];
static cl_event pf_stage_ev[PF_NSLABS];

static void
pfstageensure(int slotbuf, size_t need)
{
	cl_int merr = CL_SUCCESS;
	if(pf_stage_ptr[slotbuf] != NULL && pf_stage_cap[slotbuf] >= need)
		return;
	pthread_mutex_lock(&gpulock);
	if(pf_stage_ptr[slotbuf] == NULL || pf_stage_cap[slotbuf] < need){
		if(pf_stage_mem[slotbuf] != NULL){
			clEnqueueUnmapMemObject(gpudmaq, pf_stage_mem[slotbuf], pf_stage_ptr[slotbuf], 0, NULL, NULL);
			clFinish(gpudmaq);
			clReleaseMemObject(pf_stage_mem[slotbuf]);
			pf_stage_mem[slotbuf] = NULL;
			pf_stage_ptr[slotbuf] = NULL;
		} else {
			free(pf_stage_ptr[slotbuf]);
			pf_stage_ptr[slotbuf] = NULL;
		}
		pf_stage_ptr[slotbuf] = (unsigned char*)gpupinalloc(CL_MEM_READ_WRITE, need, gpudmaq, CL_MAP_WRITE, &pf_stage_mem[slotbuf], &merr);
		if(pf_stage_ptr[slotbuf] == NULL)
			pf_stage_ptr[slotbuf] = malloc(need);
		pf_stage_cap[slotbuf] = (pf_stage_ptr[slotbuf] != NULL) ? need : 0;
	}
	pthread_mutex_unlock(&gpulock);
}

static void
gpumoepfdmarun(int slotbuf, int layer)
{
	int e, ne = moecache.nexperts;
	size_t off = 0;
	QwenPfLayerCtx cctx;
	cl_int err = CL_SUCCESS;
	cl_event ec = NULL, ed = NULL;
	int dbg = (getenv("AIGPU_PF_DBG") != NULL);

	if(!pf_active || slotbuf < 0 || slotbuf >= PF_NSLABS || layer < 0 || layer >= moecache.nlayers)
		return;
	if(gpuhaserr()){
		if(pf_stage_ev[slotbuf] != NULL){
			clReleaseEvent(pf_stage_ev[slotbuf]);
			pf_stage_ev[slotbuf] = NULL;
		}
		pthread_mutex_lock(&pf_mu);
		if(pf_evcomp[slotbuf] != NULL){
			clReleaseEvent(pf_evcomp[slotbuf]);
			pf_evcomp[slotbuf] = NULL;
		}
		pthread_mutex_unlock(&pf_mu);
		return;
	}
	for(e = 0; e < ne; e++){
		MoeExpSrc *src = &moecache.srcs[layer * ne + e];
		pf_expoff[slotbuf][e] = off;
		off += (src->totbytes + 255) & ~255ULL;
	}
	pfstageensure(slotbuf, off);
	if(pf_stage_ptr[slotbuf] == NULL){
		gpuwarn("pfstageensure oom", CL_OUT_OF_HOST_MEMORY);
		return;
	}
	if(pf_stage_ev[slotbuf] != NULL){
		double t0 = dbg ? gpunowms() : 0.0;
		cl_int werr;
		gpuwdarm("pf_stage_ev wait", layer);
		werr = clWaitForEvents(1, &pf_stage_ev[slotbuf]);
		gpuwddisarm();
		clReleaseEvent(pf_stage_ev[slotbuf]);
		pf_stage_ev[slotbuf] = NULL;
		if(dbg) pf_dbg_wait += gpunowms() - t0;
		if(werr != CL_SUCCESS){
			gpuwarn("pf_stage_ev wait", werr);
			return;
		}
	}
	cctx.layer = layer;
	cctx.offs = pf_expoff[slotbuf];
	cctx.str = 0;
	{
		double t0 = dbg ? gpunowms() : 0.0;
		qwenpflayercopy(pf_stage_ptr[slotbuf], 0, ne, &cctx);
		if(dbg) pf_dbg_copy += gpunowms() - t0;
	}
	pthread_mutex_lock(&pf_mu);
	ec = pf_evcomp[slotbuf];
	pf_evcomp[slotbuf] = NULL;
	pthread_mutex_unlock(&pf_mu);
	{
		double t0 = dbg ? gpunowms() : 0.0;
		if(ec != NULL){
			err |= clEnqueueWriteBuffer(gpudmaq, pf_slab[slotbuf], CL_FALSE, 0, off,
				pf_stage_ptr[slotbuf], 1, &ec, &ed);
			clReleaseEvent(ec);
		} else {
			err |= clEnqueueWriteBuffer(gpudmaq, pf_slab[slotbuf], CL_FALSE, 0, off,
				pf_stage_ptr[slotbuf], 0, NULL, &ed);
		}
		clFlush(gpudmaq);
		if(dbg) pf_dbg_enq += gpunowms() - t0;
	}
	if(err != CL_SUCCESS)
		gpuwarn("gpumoepfdma", err);
	if(ed != NULL){
		clRetainEvent(ed);
		pf_stage_ev[slotbuf] = ed;
	}
	pthread_mutex_lock(&pf_mu);
	if(pf_evdma[slotbuf] != NULL)
		clReleaseEvent(pf_evdma[slotbuf]);
	pf_evdma[slotbuf] = ed;
	pthread_mutex_unlock(&pf_mu);
}

void
gpumoepfdma(int slotbuf, int layer)
{
	if(!pf_active || slotbuf < 0 || slotbuf >= PF_NSLABS || layer < 0 || layer >= moecache.nlayers)
		return;
	if(!pf_thr_on){
		gpumoepfdmarun(slotbuf, layer);
		return;
	}
	if(pf_thr_on && gpuhaserr())
		return;
	pthread_mutex_lock(&pf_mu);
	while(pf_slotbusy[slotbuf] && !gpuhaserr()){
		struct timespec ts;
		clock_gettime(CLOCK_REALTIME, &ts);
		ts.tv_sec += 1;
		pthread_cond_timedwait(&pf_cond, &pf_mu, &ts);
	}
	if(gpuhaserr()){
		pthread_mutex_unlock(&pf_mu);
		return;
	}
	pf_slotbusy[slotbuf] = 1;
	pf_qslot[pf_qhead] = slotbuf;
	pf_qlayer[pf_qhead] = layer;
	pf_qhead = (pf_qhead + 1) % (PF_NSLABS * 2);
	pf_qcount++;
	pthread_cond_broadcast(&pf_cond);
	pthread_mutex_unlock(&pf_mu);
}

void
gpumoepfskiprouter(int skip)
{
	gpupf_skipread = skip;
}

int
gpumoepflayergpu(int slotbuf, int layer, int ntok, int nused, int normtopk, int hasshared)
{
	static MoeJobMeta expbase[MOEMAXHOT];
	GpuModelCfg *m = &gpumodel;
	int ne = moecache.nexperts;
	int dmodel = moecache.dmodel, moedff = moecache.moedff;
	int nsb = (moedff + 127) >> 7, insb = (dmodel + 127) >> 7;
	int nrg13 = moedff >> 4, nrg2 = dmodel >> 4;
	int tottoks = ntok * nused;
	int maxjobs = (tottoks >> 4) + ne;
	int mask13 = 0, mask2 = 0, e;
	cl_int err;

	if(!pf_active || slotbuf < 0 || slotbuf >= PF_NSLABS || ne <= 0 || ne > 256 || nused <= 0 || nused > 16)
		return -1;
	if(tottoks <= 0 || tottoks > MOEMAXTOKS || maxjobs > MOEMAXJOBS)
		return -1;
	pfdmawait(slotbuf);

	for(e = 0; e < ne; e++){
		MoeExpSrc *src = &moecache.srcs[layer * ne + e];
		size_t slaboff = pf_expoff[slotbuf][e];
		MoeJobMeta base;
		base.w1 = (cl_ulong)(slaboff + src->off1);
		base.doff1 = (cl_ulong)((src->bb1 + 63) & ~63LL);
		base.w3 = (cl_ulong)(slaboff + src->off3);
		base.doff3 = (cl_ulong)((src->bb3 + 63) & ~63LL);
		base.w2 = (cl_ulong)(slaboff + src->off2);
		base.doff2 = (cl_ulong)((src->bb2 + 63) & ~63LL);
		base.kind1 = src->kind1;
		base.kind3 = src->kind3;
		base.kind2 = src->kind2;
		base.n128g1 = (src->kind1 == GPU_D2_5H_K64) ? (src->g1 >> 6) : (src->g1 >> 7);
		base.ng1 = src->ng1;
		base.n128g2 = (src->kind2 == GPU_D2_5H_K64) ? (src->g2 >> 6) : (src->g2 >> 7);
		base.ng2 = src->ng2;
		base.tokoff = 0;
		base.m = 0;
		base.slab = 0;
		expbase[e] = base;
		mask13 |= (1 << src->kind1) | (1 << src->kind3);
		mask2 |= (1 << src->kind2);
	}

	pthread_mutex_lock(&gpulock);
	kvrdpinflush();
	gpuprof.curlayer = (unsigned char)layer;
	cl_event pfed = NULL;
	{
		pthread_mutex_lock(&pf_mu);
		pfed = pf_evdma[slotbuf];
		pf_evdma[slotbuf] = NULL;
		pthread_mutex_unlock(&pf_mu);
	}
	int useq4t32 = (mask13 == (1 << GPU_Q4_K128) && mask2 == (1 << GPU_Q4_K128));
	int useq8t32 = (mask13 == (1 << GPU_Q8_K64) && mask2 == (1 << GPU_Q8_K64));
	int jchunk = (useq4t32 || useq8t32) ? 32 : 16;
	maxjobs = (tottoks / jchunk) + ne;
	if(maxjobs > MOEMAXJOBS){
		pthread_mutex_unlock(&gpulock);
		return -1;
	}
	devbufensure(&devroutexp, (size_t)tottoks * sizeof(int), CL_MEM_READ_WRITE);
	devbufensure(&devroutwt, (size_t)tottoks * sizeof(float), CL_MEM_READ_WRITE);
	if(devexpcnt.mem == NULL || devexpcnt.cap < (size_t)ne * sizeof(int)){
		int zeros[256];
		memset(zeros, 0, sizeof(zeros));
		devbufensure(&devexpcnt, (size_t)ne * sizeof(int), CL_MEM_READ_WRITE);
		clEnqueueWriteBuffer(gpuq, devexpcnt.mem, CL_FALSE, 0, (size_t)ne * sizeof(int), zeros, 0, NULL, NULL);
	}
	devbufensure(&devexpcur, (size_t)ne * sizeof(int), CL_MEM_READ_WRITE);
	devbufensure(&devexpbase, (size_t)ne * sizeof(MoeJobMeta), CL_MEM_READ_WRITE);
	enum { MOESUBTOK = 65536 };
	int moesub = (useq8t32 && tottoks > MOESUBTOK);
	int moebindtoks = moesub ? MOESUBTOK : tottoks;
	arenamoebind(moebindtoks, moedff, dmodel, nsb, insb, !useq8t32, !useq8t32, !useq8t32);
	if(useq8t32)
		devbufensure(&devxb, (size_t)ntok * (size_t)dmodel * sizeof(float), CL_MEM_READ_WRITE);
	devbufensure(&devmoejobs, (size_t)maxjobs * sizeof(MoeJobMeta), CL_MEM_READ_WRITE);
	devbufensure(&devtokidx, (size_t)tottoks * sizeof(int), CL_MEM_READ_WRITE);
	devbufensure(&devtokoff, (size_t)(ntok + 1) * sizeof(int), CL_MEM_READ_WRITE);
	devbufensure(&devtokrows, (size_t)tottoks * sizeof(int), CL_MEM_READ_WRITE);
	devbufensure(&devtokw, (size_t)tottoks * sizeof(float), CL_MEM_READ_WRITE);

	err = clEnqueueWriteBuffer(gpuq, devexpbase.mem, CL_FALSE, 0, (size_t)ne * sizeof(MoeJobMeta), expbase, 0, NULL, NULL);
	if(err != CL_SUCCESS)
		gpuwarn("gpumoepflayergpu write", err);

	gpuprof.bucket = GPROFMOECOMMIT;
	{
		size_t tgsz[2] = { (size_t)((ntok + 3) >> 2) * 32UL, 4UL };
		size_t tlsz[2] = { 32UL, 4UL };
		ClArg ta[] = {
			AMEM(devroutexp.mem), AMEM(devroutwt.mem), AMEM(devexpcnt.mem), AMEM(devtokoff.mem),
			AMEM(devmoelogits.mem), AINT(ne), AINT(nused), AINT(normtopk), AINT(ntok),
		};
		cllaunch(kmoepftopk, "moepftopk", 2, tgsz, tlsz, ta, 9, NULL);
	}
	{
		size_t mgsz = 256UL, mlsz = 256UL;
		ClArg ma[] = {
			AMEM(devmoejobs.mem), AMEM(devexpcnt.mem), AMEM(devexpcur.mem), AMEM(devexpbase.mem),
			AINT(ne), AINT(maxjobs), AINT(jchunk),
		};
		cllaunch(kmoepfmeta, "moepfmeta", 1, &mgsz, &mlsz, ma, 7, NULL);
	}
	{
		size_t sgsz = ((size_t)tottoks + 255UL) & ~255UL, slsz = 256UL;
		ClArg sa[] = {
			AMEM(devtokidx.mem), AMEM(devtokw.mem), AMEM(devtokrows.mem), AMEM(devexpcur.mem),
			AMEM(devroutexp.mem), AMEM(devroutwt.mem), AINT(nused), AINT(tottoks),
		};
		cllaunch(kmoepfscatter, "moepfscatter", 1, &sgsz, &slsz, sa, 8, NULL);
	}
	if(!useq8t32){
		int rowu32 = insb * (V3XACTSZ >> 2);
		size_t ggsz[2] = { ((size_t)rowu32 + 63) & ~63UL, (size_t)tottoks };
		size_t glsz[2] = { 64, 1 };
		ClArg ga[] = { AMEM(devhotxq8.mem), AMEM(scratchx.mem), AMEM(devtokidx.mem), AINT(rowu32), AINT(tottoks) };
		gpuprof.nextbytes = (unsigned long long)tottoks * (2ULL * (unsigned long long)rowu32 * 4ULL + 4ULL);
		cllaunch(kgatherq8all, "gatherq8all", 2, ggsz, glsz, ga, 5, NULL);
	}

	if(useq8t32){
		float zero = 0.0f;
		size_t outbytes = (size_t)ntok * (size_t)dmodel * sizeof(float);
		int tbase;
		/* Alias devxb as the MoE atomic accumulator (devxb is dead outside norm/prep). */
		clEnqueueFillBuffer(gpuq, devxb.mem, &zero, sizeof(zero), 0, outbytes, 0, NULL, NULL);
		for(tbase = 0; tbase < tottoks; tbase += moebindtoks){
			int subn = (tottoks - tbase < moebindtoks) ? (tottoks - tbase) : moebindtoks;
			int tend = tbase + subn;
			gpuprof.bucket = GPROFMOEEW13;
			if(pfed != NULL){
				clEnqueueBarrierWithWaitList(gpuq, 1, &pfed, NULL);
				clReleaseEvent(pfed);
				pfed = NULL;
			}
			{
				/* Fused W1+W3+SwiGLU+RHT32+Q8: 1 WG per (sb, expert), sg 0..7=W1, sg 8..15=W3
				 * sharing lx in SLM (18.4 KB union with lsw[32][128]). Eliminates gatherq8all,
				 * scratchhb1/scratchhb3 FP32 R+W (~42 GB), and swiglu_rht32_quant launches. */
				size_t gsz[3] = { (size_t)nsb * 16UL, 16UL * (size_t)maxjobs, 1UL };
				size_t lsz[3] = { 16UL, 16UL, 1UL };
				ClArg a[] = { AMEM(scratchhbq8.mem), AMEM(devmoejobs.mem), AMEM(scratchx.mem), AMEM(devtokidx.mem), AINT(nsb), AINT(nrg13), AINT(dmodel), AMEM(pf_slab[slotbuf]), AINT(tbase), AINT(tend) };
				gpuprof.nextbytes = (tbase == 0 ? (unsigned long long)moecache.nexperts * 2ULL * (unsigned long long)nrg13 * (unsigned long long)(dmodel >> 6) * 1056ULL : 0ULL)
					+ (unsigned long long)subn * ((unsigned long long)nsb * V3XACTSZ + (unsigned long long)insb * V3XACTSZ + 4ULL);
				gpuprof.nextops = 2ULL * (unsigned long long)subn * 2ULL * (unsigned long long)moedff * (unsigned long long)dmodel;
				gpuprof.nextopsf16 = 0;
				cllaunch(kgrq8ew13t32swsub, "groupedq8ew13t32swsub", 3, gsz, lsz, a, 10, NULL);
			}
			gpuprof.bucket = GPROFMOEEW2;
			{
				size_t gsz[3] = { (size_t)((nrg2 + 15) / 16) * 16, 16, (size_t)maxjobs };
				size_t lsz[3] = { 16, 16, 1 };
				if(moesub){
					ClArg a[] = { AMEM(devxb.mem), AMEM(devmoejobs.mem), AMEM(scratchhbq8.mem), AMEM(devtokidx.mem), AMEM(devtokw.mem), AINT(dmodel), AINT(nrg2), AINT(moedff), AMEM(pf_slab[slotbuf]), AINT(tbase), AINT(tend) };
					gpuprof.nextbytes = (tbase == 0 ? (unsigned long long)moecache.nexperts * (unsigned long long)nrg2 * (unsigned long long)(moedff >> 6) * 1056ULL : 0ULL)
						+ (unsigned long long)subn * ((unsigned long long)nsb * V3XACTSZ + 8ULL + 2ULL * (unsigned long long)dmodel * 4ULL);
					gpuprof.nextops = 2ULL * (unsigned long long)subn * (unsigned long long)dmodel * (unsigned long long)moedff;
					gpuprof.nextopsf16 = 0;
					cllaunch(kgrq8ew2t32accsub, "grouped_q8_ew2_t32_acc_sub", 3, gsz, lsz, a, 11, NULL);
				} else {
					ClArg a[] = { AMEM(devxb.mem), AMEM(devmoejobs.mem), AMEM(scratchhbq8.mem), AMEM(devtokidx.mem), AMEM(devtokw.mem), AINT(dmodel), AINT(nrg2), AINT(moedff), AMEM(pf_slab[slotbuf]) };
					gpuprof.nextbytes = (unsigned long long)moecache.nexperts * (unsigned long long)nrg2 * (unsigned long long)(moedff >> 6) * 1056ULL
						+ (unsigned long long)tottoks * ((unsigned long long)nsb * V3XACTSZ + 8ULL) + outbytes;
					gpuprof.nextops = 2ULL * (unsigned long long)tottoks * (unsigned long long)dmodel * (unsigned long long)moedff;
					gpuprof.nextopsf16 = 0;
					cllaunch(kgrq8ew2t32acc, "grouped_q8_ew2_t32_acc", 3, gsz, lsz, a, 9, NULL);
				}
			}
		}
	} else {
		if(pfed != NULL){
			clEnqueueBarrierWithWaitList(gpuq, 1, &pfed, NULL);
			clReleaseEvent(pfed);
			pfed = NULL;
		}
		gpuprof.bucket = GPROFMOEEW13;
		if(mask13 & (1 << GPU_Q4_K128) && useq4t32){
			launchew13kind(kgrq4ew13t32, "grouped_q4_ew13_t32", GPU_Q4_K128, 0, moedff, nrg13, dmodel, maxjobs, pf_slab[slotbuf]);
		} else {
			if(mask13 & (1 << GPU_Z7_K128))
				launchew13kind(kgrz7ew13, "grouped_z7_ew13", GPU_Z7_K128, 0, moedff, nrg13, dmodel, maxjobs, pf_slab[slotbuf]);
			if(mask13 & (1 << GPU_D2_5H_K64))
				launchew13kind(kgrd25hew13, "grouped_d25h_ew13", GPU_D2_5H_K64, 0, moedff, nrg13, dmodel, maxjobs, pf_slab[slotbuf]);
			if(mask13 & (1 << GPU_Q4_K128))
				launchew13kind(kgrq4ew13, "grouped_q4_ew13", GPU_Q4_K128, 0, moedff, nrg13, dmodel, maxjobs, pf_slab[slotbuf]);
			if(mask13 & (1 << GPU_Q8_K64))
				launchew13kind(kgrq8ew13, "grouped_q8_ew13", GPU_Q8_K64, 0, moedff, nrg13, dmodel, maxjobs, pf_slab[slotbuf]);
		}
		{
			size_t sgsz[2] = { (size_t)nsb * 32, (size_t)tottoks };
			size_t slsz[2] = { 32, 1 };
			ClArg a[] = { AMEM(scratchhbq8.mem), AMEM(scratchhb1.mem), AMEM(scratchhb3.mem), AINT(moedff) };
			gpuprof.nextbytes = (unsigned long long)tottoks * (2ULL * (unsigned long long)moedff * 4ULL + (unsigned long long)nsb * V3XACTSZ);
			cllaunch(k_swiglu_quant, "swiglu_rht32_quant", 2, sgsz, slsz, a, 4, NULL);
		}
		gpuprof.bucket = GPROFMOEEW2;
		if(useq4t32){
			launchew2kind(kgrq4ew2t32, "grouped_q4_ew2_t32", GPU_Q4_K128, dmodel, nrg2, moedff, maxjobs, pf_slab[slotbuf]);
		} else {
			if(mask2 & (1 << GPU_Z7_K128))
				launchew2kind(kgrz7ew2, "grouped_z7_ew2", GPU_Z7_K128, dmodel, nrg2, moedff, maxjobs, pf_slab[slotbuf]);
			if(mask2 & (1 << GPU_D2_5H_K64))
				launchew2kind(kgrd25hew2, "grouped_d25h_ew2", GPU_D2_5H_K64, dmodel, nrg2, moedff, maxjobs, pf_slab[slotbuf]);
			if(mask2 & (1 << GPU_Q4_K128))
				launchew2kind(kgrq4ew2, "grouped_q4_ew2", GPU_Q4_K128, dmodel, nrg2, moedff, maxjobs, pf_slab[slotbuf]);
			if(mask2 & (1 << GPU_Q8_K64))
				launchew2kind(kgrq8ew2, "grouped_q8_ew2", GPU_Q8_K64, dmodel, nrg2, moedff, maxjobs, pf_slab[slotbuf]);
		}
	}

	{
		size_t clsz[2] = { 256, 1 };
		cl_mem shbuf = hasshared ? scratchshout.mem : buf_dummy;
		gpuprof.bucket = GPROFMOECOMMIT;
		if(useq8t32){
			if(m->hccount > 0){
				size_t hgsz[2] = { ((size_t)(dmodel >> 2) + 255) & ~255UL, (size_t)ntok };
				ClArg ca[] = { AMEM(devx.mem), AMEM(devxb.mem), AMEM(shbuf), AMEM(devshgate.mem), AMEM(devhcinj.mem), AINT(hasshared), AINT(dmodel), AINT(m->hccount), AINT(ntok) };
				gpuprof.nextbytes = (unsigned long long)ntok * ((1ULL + (hasshared ? 1ULL : 0ULL)) * 4ULL + 2ULL * (unsigned long long)m->hccount * 2ULL) * (unsigned long long)dmodel;
				cllaunch(khcscatteraddacc, "hcscatteraddacc", 2, hgsz, clsz, ca, 9, NULL);
			} else {
				size_t cgsz[2] = { ((size_t)dmodel + 255) & ~255UL, (size_t)ntok };
				ClArg ca[] = { AMEM(devx.mem), AMEM(devxb.mem), AMEM(shbuf), AMEM(devshgate.mem), AINT(hasshared), AINT(dmodel), AINT(ntok) };
				cllaunch(kscatteraddacc, "scatteraddacc", 2, cgsz, clsz, ca, 7, NULL);
			}
		} else if(m->hccount > 0){
			size_t hgsz[2] = { ((size_t)(dmodel >> 2) + 255) & ~255UL, (size_t)ntok };
			ClArg ca[] = { AMEM(devx.mem), AMEM(devmoetmp.mem), AMEM(devtokoff.mem), AMEM(devtokrows.mem), AMEM(devtokw.mem), AMEM(shbuf), AMEM(devshgate.mem), AMEM(devhcinj.mem), AINT(hasshared), AINT(dmodel), AINT(m->hccount), AINT(ntok) };
			gpuprof.nextbytes = (unsigned long long)tottoks * (unsigned long long)dmodel * 4ULL
				+ (unsigned long long)ntok * (2ULL * (unsigned long long)m->hccount * 2ULL + (hasshared ? 4ULL : 0ULL)) * (unsigned long long)dmodel;
			cllaunch(khcscatteraddcommit, "hcscatteraddcommit", 2, hgsz, clsz, ca, 12, NULL);
		} else {
			size_t cgsz[2] = { ((size_t)dmodel + 255) & ~255UL, (size_t)ntok };
			ClArg ca[] = { AMEM(devx.mem), AMEM(devmoetmp.mem), AMEM(devtokoff.mem), AMEM(devtokrows.mem), AMEM(devtokw.mem), AMEM(shbuf), AMEM(devshgate.mem), AINT(hasshared), AINT(dmodel), AINT(ntok) };
			cllaunch(kscatteraddcommit, "scatteraddcommit", 2, cgsz, clsz, ca, 10, NULL);
		}
	}
	{
		cl_event ec = NULL;
		clEnqueueMarkerWithWaitList(gpuq, 0, NULL, &ec);
		clFlush(gpuq);
		pthread_mutex_lock(&pf_mu);
		if(pf_evcomp[slotbuf] != NULL)
			clReleaseEvent(pf_evcomp[slotbuf]);
		pf_evcomp[slotbuf] = ec;
		pthread_mutex_unlock(&pf_mu);
	}
	pthread_mutex_unlock(&gpulock);
	return 0;
}

int
gpumoepflayer(int slotbuf, int layer, int ntok, int nused, int chunkstride,
	int *uexp, int *ucnt, unsigned char *uslot, unsigned short *utok, float *w, int nu,
	int hasshared)
{
	static MoeJobMeta jobs[MOEMAXJOBS];
	static int *hosttokoff, *hosttokcur, *hosttokrows, *ptoks;
	static float *pwts;
	static int hosttokcap, hostrowcap, pcap;
	GpuModelCfg *m = &gpumodel;
	int dmodel = moecache.dmodel, moedff = moecache.moedff;
	int nsb = (moedff + 127) >> 7, insb = (dmodel + 127) >> 7;
	int nrg13 = moedff >> 4, nrg2 = dmodel >> 4;
	int tottoks = 0, njobs = 0, mask13 = 0, mask2 = 0, u, k;
	int ne = moecache.nexperts;
	cl_int err;

	if(!pf_active || slotbuf < 0 || slotbuf >= PF_NSLABS || nu <= 0)
		return -1;
	pfdmawait(slotbuf);
	for(u = 0; u < nu; u++)
		tottoks += ucnt[u];
	if(tottoks <= 0 || tottoks > MOEMAXTOKS)
		return -1;

	pthread_mutex_lock(&gpulock);
	if(ntok + 1 > hosttokcap){
		int ncap = ntok + 1;
		int *no = realloc(hosttokoff, (size_t)ncap * sizeof(int));
		int *nc = realloc(hosttokcur, (size_t)ncap * sizeof(int));
		if(no == NULL || nc == NULL){ pthread_mutex_unlock(&gpulock); return -1; }
		hosttokoff = no; hosttokcur = nc; hosttokcap = ncap;
	}
	if(tottoks > hostrowcap){
		int *nr = realloc(hosttokrows, (size_t)tottoks * sizeof(int));
		if(nr == NULL){ pthread_mutex_unlock(&gpulock); return -1; }
		hosttokrows = nr; hostrowcap = tottoks;
	}
	if(tottoks > pcap){
		int *nt = realloc(ptoks, (size_t)tottoks * sizeof(int));
		float *nw = realloc(pwts, (size_t)tottoks * sizeof(float));
		if(nt == NULL || nw == NULL){ pthread_mutex_unlock(&gpulock); return -1; }
		ptoks = nt; pwts = nw; pcap = tottoks;
	}

	{
		int toff = 0;
		for(u = 0; u < nu; u++){
			int e = uexp[u];
			int cnt = ucnt[u];
			MoeExpSrc *src = &moecache.srcs[layer * ne + e];
			size_t slaboff = pf_expoff[slotbuf][e];
			MoeJobMeta base;
			int off = 0, rem = cnt;

			for(k = 0; k < cnt; k++){
				int t = (int)utok[u * chunkstride + k];
				int sloti = (int)uslot[u * chunkstride + k];
				ptoks[toff + k] = t;
				pwts[toff + k] = w[t * nused + sloti];
			}
			base.w1 = (cl_ulong)(slaboff + src->off1);
			base.doff1 = (cl_ulong)((src->bb1 + 63) & ~63LL);
			base.w3 = (cl_ulong)(slaboff + src->off3);
			base.doff3 = (cl_ulong)((src->bb3 + 63) & ~63LL);
			base.w2 = (cl_ulong)(slaboff + src->off2);
			base.doff2 = (cl_ulong)((src->bb2 + 63) & ~63LL);
			base.kind1 = src->kind1;
			base.kind3 = src->kind3;
			base.kind2 = src->kind2;
			base.n128g1 = (src->kind1 == GPU_D2_5H_K64) ? (src->g1 >> 6) : (src->g1 >> 7);
			base.ng1 = src->ng1;
			base.n128g2 = (src->kind2 == GPU_D2_5H_K64) ? (src->g2 >> 6) : (src->g2 >> 7);
			base.ng2 = src->ng2;
			base.slab = 0;
			mask13 |= (1 << src->kind1) | (1 << src->kind3);
			mask2 |= (1 << src->kind2);

			while(rem > 0){
				int chunk = (rem > 16 && njobs + (nu - u) < MOEMAXJOBS) ? 16 : rem;
				jobs[njobs] = base;
				jobs[njobs].tokoff = toff + off;
				jobs[njobs].m = chunk;
				njobs++;
				off += chunk;
				rem -= chunk;
			}
			toff += cnt;
		}
	}
	moebuildtokcsr(ntok, tottoks, ptoks, hosttokoff, hosttokcur, hosttokrows);

	{
		cl_event ed;
		pthread_mutex_lock(&pf_mu);
		ed = pf_evdma[slotbuf];
		pf_evdma[slotbuf] = NULL;
		pthread_mutex_unlock(&pf_mu);
		if(ed != NULL){
			clEnqueueBarrierWithWaitList(gpuq, 1, &ed, NULL);
			clReleaseEvent(ed);
		}
	}
	arenamoebind(tottoks, moedff, dmodel, nsb, insb, 1, 1, 1);
	devbufensure(&devmoejobs, (size_t)njobs * sizeof(MoeJobMeta), CL_MEM_READ_WRITE);
	devbufensure(&devtokidx, (size_t)tottoks * sizeof(int), CL_MEM_READ_WRITE);
	devbufensure(&devtokoff, (size_t)(ntok + 1) * sizeof(int), CL_MEM_READ_WRITE);
	devbufensure(&devtokrows, (size_t)tottoks * sizeof(int), CL_MEM_READ_WRITE);
	devbufensure(&devtokw, (size_t)tottoks * sizeof(float), CL_MEM_READ_WRITE);

	err = clEnqueueWriteBuffer(gpuq, devmoejobs.mem, CL_FALSE, 0, (size_t)njobs * sizeof(MoeJobMeta), jobs, 0, NULL, NULL);
	err |= clEnqueueWriteBuffer(gpuq, devtokidx.mem, CL_FALSE, 0, (size_t)tottoks * sizeof(int), ptoks, 0, NULL, NULL);
	err |= clEnqueueWriteBuffer(gpuq, devtokoff.mem, CL_FALSE, 0, (size_t)(ntok + 1) * sizeof(int), hosttokoff, 0, NULL, NULL);
	err |= clEnqueueWriteBuffer(gpuq, devtokrows.mem, CL_FALSE, 0, (size_t)tottoks * sizeof(int), hosttokrows, 0, NULL, NULL);
	err |= clEnqueueWriteBuffer(gpuq, devtokw.mem, CL_FALSE, 0, (size_t)tottoks * sizeof(float), pwts, 0, NULL, NULL);
	if(err != CL_SUCCESS)
		gpuwarn("gpumoepflayer write", err);

	{
		int rowu32 = insb * (V3XACTSZ >> 2);
		size_t ggsz[2] = { ((size_t)rowu32 + 63) & ~63UL, (size_t)tottoks };
		size_t glsz[2] = { 64, 1 };
		ClArg ga[] = { AMEM(devhotxq8.mem), AMEM(scratchx.mem), AMEM(devtokidx.mem), AINT(rowu32), AINT(tottoks) };
		gpuprof.nextbytes = (unsigned long long)tottoks * (2ULL * (unsigned long long)rowu32 * 4ULL + 4ULL);
		cllaunch(kgatherq8all, "gatherq8all", 2, ggsz, glsz, ga, 5, NULL);
	}

	gpuprof.bucket = GPROFMOEEW13;
	if(mask13 & (1 << GPU_Z7_K128))
		launchew13kind(kgrz7ew13, "grouped_z7_ew13", GPU_Z7_K128, 0, moedff, nrg13, dmodel, njobs, pf_slab[slotbuf]);
	if(mask13 & (1 << GPU_D2_5H_K64))
		launchew13kind(kgrd25hew13, "grouped_d25h_ew13", GPU_D2_5H_K64, 0, moedff, nrg13, dmodel, njobs, pf_slab[slotbuf]);
	if(mask13 & (1 << GPU_Q4_K128))
		launchew13kind(kgrq4ew13, "grouped_q4_ew13", GPU_Q4_K128, 0, moedff, nrg13, dmodel, njobs, pf_slab[slotbuf]);
	if(mask13 & (1 << GPU_Q8_K64))
		launchew13kind(kgrq8ew13, "grouped_q8_ew13", GPU_Q8_K64, 0, moedff, nrg13, dmodel, njobs, pf_slab[slotbuf]);
	{
		size_t sgsz[2] = { (size_t)nsb * 32, (size_t)tottoks };
		size_t slsz[2] = { 32, 1 };
		ClArg a[] = { AMEM(scratchhbq8.mem), AMEM(scratchhb1.mem), AMEM(scratchhb3.mem), AINT(moedff) };
		gpuprof.nextbytes = (unsigned long long)tottoks * (2ULL * (unsigned long long)moedff * 4ULL + (unsigned long long)nsb * V3XACTSZ);
		cllaunch(k_swiglu_quant, "swiglu_rht32_quant", 2, sgsz, slsz, a, 4, NULL);
	}

	gpuprof.bucket = GPROFMOEEW2;
	if(mask2 & (1 << GPU_Z7_K128))
		launchew2kind(kgrz7ew2, "grouped_z7_ew2", GPU_Z7_K128, dmodel, nrg2, moedff, njobs, pf_slab[slotbuf]);
	if(mask2 & (1 << GPU_D2_5H_K64))
		launchew2kind(kgrd25hew2, "grouped_d25h_ew2", GPU_D2_5H_K64, dmodel, nrg2, moedff, njobs, pf_slab[slotbuf]);
	if(mask2 & (1 << GPU_Q4_K128))
		launchew2kind(kgrq4ew2, "grouped_q4_ew2", GPU_Q4_K128, dmodel, nrg2, moedff, njobs, pf_slab[slotbuf]);
	if(mask2 & (1 << GPU_Q8_K64))
		launchew2kind(kgrq8ew2, "grouped_q8_ew2", GPU_Q8_K64, dmodel, nrg2, moedff, njobs, pf_slab[slotbuf]);

	{
		size_t cgsz[2] = { ((size_t)dmodel + 255) & ~255UL, (size_t)ntok };
		size_t clsz[2] = { 256, 1 };
		cl_mem shbuf = hasshared ? scratchshout.mem : buf_dummy;
		gpuprof.bucket = GPROFMOECOMMIT;
		if(m->hccount > 0){
			size_t hgsz[2] = { ((size_t)(dmodel >> 2) + 255) & ~255UL, (size_t)ntok };
			ClArg ca[] = { AMEM(devx.mem), AMEM(devmoetmp.mem), AMEM(devtokoff.mem), AMEM(devtokrows.mem), AMEM(devtokw.mem), AMEM(shbuf), AMEM(devshgate.mem), AMEM(devhcinj.mem), AINT(hasshared), AINT(dmodel), AINT(m->hccount), AINT(ntok) };
			gpuprof.nextbytes = (unsigned long long)tottoks * (unsigned long long)dmodel * 4ULL
				+ (unsigned long long)ntok * (2ULL * (unsigned long long)m->hccount + (hasshared ? 1ULL : 0ULL)) * (unsigned long long)dmodel * 4ULL;
			cllaunch(khcscatteraddcommit, "hcscatteraddcommit", 2, hgsz, clsz, ca, 12, NULL);
		} else {
			ClArg ca[] = { AMEM(devx.mem), AMEM(devmoetmp.mem), AMEM(devtokoff.mem), AMEM(devtokrows.mem), AMEM(devtokw.mem), AMEM(shbuf), AMEM(devshgate.mem), AINT(hasshared), AINT(dmodel), AINT(ntok) };
			cllaunch(kscatteraddcommit, "scatteraddcommit", 2, cgsz, clsz, ca, 10, NULL);
		}
	}
	{
		cl_event ec = NULL;
		clEnqueueMarkerWithWaitList(gpuq, 0, NULL, &ec);
		clFlush(gpuq);
		pthread_mutex_lock(&pf_mu);
		if(pf_evcomp[slotbuf] != NULL)
			clReleaseEvent(pf_evcomp[slotbuf]);
		pf_evcomp[slotbuf] = ec;
		pthread_mutex_unlock(&pf_mu);
	}
	pthread_mutex_unlock(&gpulock);
	return 0;
}

void
gpumoepfend(void)
{
	int i;

	if(!pf_active)
		return;
	if(pf_thr_on){
		pthread_mutex_lock(&pf_mu);
		pf_stop = 1;
		pthread_cond_broadcast(&pf_cond);
		pthread_mutex_unlock(&pf_mu);
		pthread_join(pf_thr, NULL);
		pf_thr_on = 0;
	}
	if(getenv("AIGPU_PF_DBG") != NULL)
		fprintf(stderr, "gpu_ocl: pf_dma copy=%.1f wev=%.1f lock=%.1f enq=%.1f main_wait=%.1f ms\n",
			pf_dbg_copy, pf_dbg_wait, pf_dbg_lock, pf_dbg_enq, pf_dbg_mwait);
	pthread_mutex_lock(&gpulock);
	kvrdpinflush();
	clFinish(gpuq);
	if(gpudmaq != NULL)
		clFinish(gpudmaq);
	for(i = 0; i < PF_NSLABS; i++){
		if(pf_stage_ev[i] != NULL){ clReleaseEvent(pf_stage_ev[i]); pf_stage_ev[i] = NULL; }
		if(pf_evdma[i] != NULL){ clReleaseEvent(pf_evdma[i]); pf_evdma[i] = NULL; }
		if(pf_evcomp[i] != NULL){ clReleaseEvent(pf_evcomp[i]); pf_evcomp[i] = NULL; }
		if(pf_slab[i] != NULL){ clReleaseMemObject(pf_slab[i]); pf_slab[i] = NULL; }
		free(pf_expoff[i]);
		pf_expoff[i] = NULL;
	}
	gpuvrambytes -= (long long)(pf_slabsz * PF_NSLABS);
	gpuvramselfinval();
	pf_slabsz = 0;
	pf_active = 0;
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkpfmoedma(int slotbuf, int nexp, void **w1ptrs, void **w2ptrs,
	void (*parcopy)(unsigned char *dst, int e0, int e1, void **w1, void **w2, long long str, long long w1b))
{
	int i, dbg = chmoedbg();
	double t0 = 0.0, tcopy = 0.0, twait = 0.0, tenq = 0.0;
	PfDmaCopyCtx cctx;
	cl_int err;

	if(!chready || gpudmaq == NULL || slotbuf < 0 || slotbuf >= 2 || nexp <= 0)
		return;
	if(nexp > chmoeperslab)
		nexp = chmoeperslab;
	t0 = gpunowms();

	pthread_mutex_lock(&gpulock);
	for(i = 0; i < chmoeperslab; i++){
		int slot = slotbuf * chmoeperslab + i;
		int key = chmoeslotkey[slot];
		if(key >= 0){
			chmoeslot[key] = -1;
			chmoeslotkey[slot] = -1;
			chmoeused--;
		}
	}
	pthread_mutex_unlock(&gpulock);

	cctx.w1ptrs = w1ptrs;
	cctx.w2ptrs = w2ptrs;
	cctx.str = chmoestride;
	cctx.w1b = chmoew1b;
	cctx.w2b = chmoew2b;
	cctx.parcopy = parcopy;
	err = pfdmarun(chmoeslabs[slotbuf], nexp, chmoestride,
		&chpf_evcomp[slotbuf], &chpf_evdma[slotbuf],
		chpfdmacopy, &cctx, &twait, &tcopy, &tenq);
	if(err != CL_SUCCESS)
		gpuwarn("chpf moe dma", err);
	{
		double dt = gpunowms() - t0;
		chpfstat_dmatot += dt;
		chpfstat_dmawait += twait;
		chpfstat_dmacopy += tcopy;
		chpfstat_dmaenq += tenq;
		if(dbg)
			fprintf(stderr, "moedma sb=%d n=%d tot=%.1fms wait=%.1fms copy=%.1fms enq=%.1fms\n",
				slotbuf, nexp, dt, twait, tcopy, tenq);
	}
}

void
gpuchonkpfmoebegin(int nt, int nact, int topk, int *act, int *eoff, int *ecnt,
	int *etok, float *ewt, int *tslot, int *tile_ai, int *tile_jb, int ntiles)
{
	int npairs = nt * topk;
	int nb1 = chmoelat >> 5;
	int voff = 0;
	size_t ql[2] = { 64, 1 };
	size_t q1g[2] = { (size_t)((nb1 + 3) >> 2) * 64, (size_t)nt };

	if(!chready)
		return;
	pthread_mutex_lock(&gpulock);
	if(npairs > chp_moe_maxp){
		if(chp_etok) clReleaseMemObject(chp_etok);
		if(chp_ewt) clReleaseMemObject(chp_ewt);
		if(chp_tslot) clReleaseMemObject(chp_tslot);
		if(chp_meh_csr) clReleaseMemObject(chp_meh_csr);
		if(chp_meout_csr) clReleaseMemObject(chp_meout_csr);
		if(chp_mxq2) clReleaseMemObject(chp_mxq2);
		if(chp_mxd2) clReleaseMemObject(chp_mxd2);
		chp_etok = clbufnew(CL_MEM_READ_WRITE, (size_t)npairs * 4, NULL, "chp_etok");
		chp_ewt = clbufnew(CL_MEM_READ_WRITE, (size_t)npairs * 4, NULL, "chp_ewt");
		chp_tslot = clbufnew(CL_MEM_READ_WRITE, (size_t)npairs * 4, NULL, "chp_tslot");
		chp_meh_csr = clbufnew(CL_MEM_READ_WRITE, (size_t)npairs * (size_t)chmoedff * 4, NULL, "chp_meh_csr");
		chp_meout_csr = clbufnew(CL_MEM_READ_WRITE, (size_t)npairs * (size_t)chmoelat * 4, NULL, "chp_meout_csr");
		chp_mxq2 = clbufnew(CL_MEM_READ_WRITE, (size_t)npairs * (size_t)chmoedff, NULL, "chp_mxq2");
		chp_mxd2 = clbufnew(CL_MEM_READ_WRITE, (size_t)npairs * (size_t)(chmoedff >> 5) * 4, NULL, "chp_mxd2");
		chp_moe_maxp = npairs;
	}
	if(ntiles > chp_tile_cap){
		if(chp_tile_ai) clReleaseMemObject(chp_tile_ai);
		if(chp_tile_jb) clReleaseMemObject(chp_tile_jb);
		chp_tile_cap = (ntiles < 4096) ? 4096 : ntiles * 2;
		chp_tile_ai = clbufnew(CL_MEM_READ_WRITE, (size_t)chp_tile_cap * 4, NULL, "chp_tile_ai");
		chp_tile_jb = clbufnew(CL_MEM_READ_WRITE, (size_t)chp_tile_cap * 4, NULL, "chp_tile_jb");
	}
	clwrite(chp_act, CL_FALSE, 0, (size_t)nact * 4, act, "chp_act");
	clwrite(chp_eoff, CL_FALSE, 0, (size_t)chmoene * 4, eoff, "chp_eoff");
	clwrite(chp_ecnt, CL_FALSE, 0, (size_t)chmoene * 4, ecnt, "chp_ecnt");
	clwrite(chp_etok, CL_FALSE, 0, (size_t)npairs * 4, etok, "chp_etok");
	clwrite(chp_ewt, CL_FALSE, 0, (size_t)npairs * 4, ewt, "chp_ewt");
	clwrite(chp_tslot, CL_FALSE, 0, (size_t)npairs * 4, tslot, "chp_tslot");
	if(ntiles > 0){
		clwrite(chp_tile_ai, CL_FALSE, 0, (size_t)ntiles * 4, tile_ai, "chp_tile_ai");
		clwrite(chp_tile_jb, CL_FALSE, 0, (size_t)ntiles * 4, tile_jb, "chp_tile_jb");
	}
	{
		ClArg qa[] = { AMEM(chp_mxq1), AMEM(chp_mxd1), AMEM(chp_mlatx), AINT(nb1), AINT(nt), AINT(voff) };
		chlaunch(-1, chk_quant32_i8, "chpf q1", 2, q1g, ql, qa, 6);
	}
	clFlush(gpuq);
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkpfmoewave(int slotbuf, int abase, int tbase, int ntiles_w, int pair0, int npairs_w)
{
	int nb2 = chmoedff >> 5;
	size_t ql[2] = { 64, 1 };
	size_t q2g[2] = { (size_t)((nb2 + 3) >> 2) * 64, (size_t)npairs_w };
	size_t l1[2] = { 256, 1 }, g1[2] = { (size_t)((chmoedff + 255) >> 8) * 256, (size_t)ntiles_w };
	size_t l2[2] = { 256, 1 }, g2[2] = { (size_t)((chmoelat + 255) >> 8) * 256, (size_t)ntiles_w };
	cl_ulong str = (cl_ulong)chmoestride, w1b = (cl_ulong)chmoew1b;

	if(!chready || slotbuf < 0 || slotbuf >= 2 || ntiles_w <= 0 || npairs_w <= 0)
		return;
	pthread_mutex_lock(&gpulock);
	if(chpf_evdma[slotbuf] != NULL){
		clEnqueueBarrierWithWaitList(gpuq, 1, &chpf_evdma[slotbuf], NULL);
		clReleaseEvent(chpf_evdma[slotbuf]);
		chpf_evdma[slotbuf] = NULL;
	}
	{
		ClArg w1a[] = {
			AMEM(chp_meh_csr), AMEM(chmoeslabs[slotbuf]), AMEM(chp_act), AMEM(chp_eoff), AMEM(chp_ecnt),
			AMEM(chp_etok), AMEM(chp_tile_ai), AMEM(chp_tile_jb), AMEM(chp_mxq1), AMEM(chp_mxd1),
			AINT(chmoedff), AINT(chmoelat), AU64(str), AFLT(chcfg.sqreluclamp), AINT(abase), AINT(tbase),
		};
		ClArg q2a[] = { AMEM(chp_mxq2), AMEM(chp_mxd2), AMEM(chp_meh_csr), AINT(nb2), AINT(npairs_w), AINT(pair0) };
		ClArg w2a[] = {
			AMEM(chp_meout_csr), AMEM(chmoeslabs[slotbuf]), AMEM(chp_act), AMEM(chp_eoff), AMEM(chp_ecnt),
			AMEM(chp_ewt), AMEM(chp_tile_ai), AMEM(chp_tile_jb), AMEM(chp_mxq2), AMEM(chp_mxd2),
			AINT(chmoelat), AINT(chmoedff), AU64(str), AU64(w1b), AINT(abase), AINT(tbase),
		};
		chlaunch(CHP_MOE_W1, chk_moe_pf_w1_relu2, "chpf moe w1", 2, g1, l1, w1a, 16);
		chlaunch(-1, chk_quant32_i8, "chpf q2", 2, q2g, ql, q2a, 6);
		chlaunch(CHP_MOE_W2, chk_moe_pf_w2, "chpf moe w2", 2, g2, l2, w2a, 16);
	}

	if(chpf_evcomp[slotbuf] != NULL)
		clReleaseEvent(chpf_evcomp[slotbuf]);
	chpf_evcomp[slotbuf] = NULL;
	clEnqueueMarkerWithWaitList(gpuq, 0, NULL, &chpf_evcomp[slotbuf]);
	clFlush(gpuq);
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkpfmoefinish(int layer, int nt, int topk)
{
	GpuChonkLayerCfg *lc;
	size_t gr = (size_t)nt * (size_t)chmoelat;

	if(!chready || layer < 0 || layer >= chcfg.nlayers)
		return;
	pthread_mutex_lock(&gpulock);
	lc = &chlayers[layer];
	{
		ClArg ra[] = { AMEM(chp_mlatsum), AMEM(chp_meout_csr), AMEM(chp_tslot), AINT(nt), AINT(chmoelat), AINT(topk) };
		chlaunch(CHP_MOE_RED, chk_moe_pf_reduce, "chpf moe reduce", 1, &gr, NULL, ra, 6);
	}
	chp_xsrc = NULL;
	chrmsnorm_b(chp_mlatsum, chp_mlatsum, lc->lat_norm, chcfg.moe_lat, chcfg.rmsnormeps, nt);
	chgemm(chp_u, lc->lat_up, chp_mlatsum, chcfg.dmodel, chcfg.moe_lat, nt);
	{
		size_t vgsz = (size_t)nt * (size_t)chcfg.dmodel;
		int gn = (int)vgsz;
		ClArg va[] = { AMEM(chp_u), AMEM(chp_mtmp), AINT(gn) };
		chlaunch(-1, chk_vec_add, "chpf vec_add", 1, &vgsz, NULL, va, 3);
	}
	chwrwrite_b(chp_wr, chp_u, lc->wr_fwrite, lc->wr_fretain, chcfg.nres, chcfg.dmodel, nt);
	clFlush(gpuq);
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkpfstats(double *dmatot, double *dmawait, double *dmacopy, double *dmaenq,
	double *runtot, double *runq1, double *runw1, double *runq2, double *runw2, double *runred, double *runpost)
{
	if(dmatot) *dmatot = chpfstat_dmatot;
	if(dmawait) *dmawait = chpfstat_dmawait;
	if(dmacopy) *dmacopy = chpfstat_dmacopy;
	if(dmaenq) *dmaenq = chpfstat_dmaenq;
	if(runtot) *runtot = chpfstat_runtot;
	if(runq1) *runq1 = chpfstat_runq1;
	if(runw1) *runw1 = chpfstat_runw1;
	if(runq2) *runq2 = chpfstat_runq2;
	if(runw2) *runw2 = chpfstat_runw2;
	if(runred) *runred = chpfstat_runred;
	if(runpost) *runpost = chpfstat_runpost;
}

void
gpuchonkpfmoesync(void)
{
	int i;
	pthread_mutex_lock(&gpulock);
	if(gpudmaq != NULL)
		clFinish(gpudmaq);
	clFinish(gpuq);
	for(i = 0; i < 2; i++){
		if(chpf_rev[i] != NULL){ clReleaseEvent(chpf_rev[i]); chpf_rev[i] = NULL; }
		if(chpf_evdma[i] != NULL){ clReleaseEvent(chpf_evdma[i]); chpf_evdma[i] = NULL; }
		if(chpf_evcomp[i] != NULL){ clReleaseEvent(chpf_evcomp[i]); chpf_evcomp[i] = NULL; }
	}
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonklamqpfmoe(int sessid, int layer, int nt, int nact, int topk,
	int *act, int *eoff, int *ecnt, int *etok, float *ewt, int *tslot,
	void **w1ptrs, void **w2ptrs, int *rates)
{
	enum { CHUNK = 256 };
	int lat = chmoelat, dff = chmoedff;
	size_t pairs = (size_t)nt * (size_t)topk;
	size_t need_x1 = (size_t)nt * (size_t)lat * 4;
	size_t need_mo = pairs * (size_t)lat * 4;
	size_t need_ix = pairs * 4;
	int i, sb = 0;
	int zero = 0;
	size_t rl = 256, rg = (size_t)nt * 256;
	(void)sessid;

	if(!chready || !ch_lamq_mode || nt <= 0 || nact <= 0)
		return;
	pthread_mutex_lock(&gpulock);
	if(need_x1 > chp_rtr_xrot1_cap){
		if(chp_rtr_xrot1) clReleaseMemObject(chp_rtr_xrot1);
		chp_rtr_xrot1 = clbufnew(CL_MEM_READ_WRITE, need_x1, NULL, "rtr pf xrot1");
		chp_rtr_xrot1_cap = need_x1;
	}
	if(!chp_rtr_eh)
		chp_rtr_eh = clbufnew(CL_MEM_READ_WRITE, (size_t)CHUNK * (size_t)dff * 4, NULL, "rtr pf eh");
	if(!chp_rtr_hrot)
		chp_rtr_hrot = clbufnew(CL_MEM_READ_WRITE, (size_t)CHUNK * (size_t)dff * 4, NULL, "rtr pf hrot");
	if(!chp_rtr_stage[0]){
		chp_rtr_stage[0] = clbufnew(CL_MEM_READ_ONLY, (size_t)chmoestride, NULL, "rtr pf st0");
		chp_rtr_stage[1] = clbufnew(CL_MEM_READ_ONLY, (size_t)chmoestride, NULL, "rtr pf st1");
	}
	if(need_mo > chp_rtr_meout_cap){
		if(chp_rtr_meout) clReleaseMemObject(chp_rtr_meout);
		chp_rtr_meout = clbufnew(CL_MEM_READ_WRITE, need_mo, NULL, "rtr pf meout");
		chp_rtr_meout_cap = need_mo;
	}
	if(need_ix > chp_rtr_idx_cap){
		if(chp_rtr_etok) clReleaseMemObject(chp_rtr_etok);
		if(chp_rtr_ewt) clReleaseMemObject(chp_rtr_ewt);
		if(chp_rtr_tslot) clReleaseMemObject(chp_rtr_tslot);
		chp_rtr_etok = clbufnew(CL_MEM_READ_ONLY, need_ix, NULL, "rtr pf etok");
		chp_rtr_ewt = clbufnew(CL_MEM_READ_ONLY, need_ix, NULL, "rtr pf ewt");
		chp_rtr_tslot = clbufnew(CL_MEM_READ_ONLY, need_ix, NULL, "rtr pf tslot");
		chp_rtr_idx_cap = need_ix;
	}
	clwrite(chp_rtr_etok, CL_FALSE, 0, need_ix, etok, "rtr pf etok wr");
	clwrite(chp_rtr_ewt, CL_FALSE, 0, need_ix, ewt, "rtr pf ewt wr");
	clwrite(chp_rtr_tslot, CL_FALSE, 0, need_ix, tslot, "rtr pf tslot wr");

	{
		ClArg ra[] = { AMEM(chp_rtr_xrot1), AMEM(chp_mlatx), AMEM(ch_lamq_s768), AMEM(ch_lamq_paley12), AINT(lat), AINT(zero), AINT(zero) };
		chlaunch(CHP_RHT, chk_rhtfwd_lamq, "rtr pf rht x1", 1, &rg, &rl, ra, 7);
	}

	for(i = 0; i < nact; i++){
		int eid = act[i];
		int off = eoff[eid];
		int cnt = ecnt[eid];
		int rate = rates[i];
		int key = layer * chmoene + eid;
		int slot = chmoeslot[key];
		cl_mem wpool;
		cl_ulong w1off, w2off;
		int p;
		if(cnt <= 0)
			continue;
		if(slot >= 0){
			int s = slot / chmoeperslab;
			int so = slot % chmoeperslab;
			wpool = chmoeslabs[s];
			w1off = (cl_ulong)so * (cl_ulong)chmoestride;
			w2off = w1off + (cl_ulong)chmoew1b;
		} else {
			long long w1b = ((long long)dff * lat * (4 + rate)) / 32 + (long long)dff * 2;
			long long w2b = ((long long)lat * dff * (4 + rate)) / 32 + (long long)lat * 2;
			wpool = chp_rtr_stage[sb];
			w1off = 0;
			w2off = (cl_ulong)chmoew1b;
			clEnqueueWriteBuffer(gpuq, wpool, CL_FALSE, 0, (size_t)w1b, w1ptrs[i], 0, NULL, NULL);
			clEnqueueWriteBuffer(gpuq, wpool, CL_FALSE, (size_t)chmoew1b, (size_t)w2b, w2ptrs[i], 0, NULL, NULL);
			sb ^= 1;
		}
		for(p = 0; p < cnt; p += CHUNK){
			int nb = cnt - p;
			int eo = off + p;
			size_t bl[2] = { 64, 1 };
			size_t g1[2], g2[2], rhtg;
			if(nb > CHUNK) nb = CHUNK;
			g1[0] = (size_t)((nb + 7) >> 3) * 64;
			g1[1] = (size_t)((dff + 63) >> 6);
			g2[0] = (size_t)((nb + 7) >> 3) * 64;
			g2[1] = (size_t)((lat + 63) >> 6);
			rhtg = (size_t)nb * 256;

			{
				ClArg w1a[] = {
					AMEM(chp_rtr_eh), AMEM(wpool), AU64(w1off), AMEM(chp_rtr_xrot1), AMEM(chp_rtr_etok),
					AMEM(ch_lamq_cbrtr_bf16), AINT(eo), AINT(nb), AINT(rate), AINT(dff), AINT(lat), AFLT(chcfg.sqreluclamp),
				};
				ClArg ra[] = { AMEM(chp_rtr_hrot), AMEM(chp_rtr_eh), AMEM(ch_lamq_s4096), AMEM(ch_lamq_paley12), AINT(dff), AINT(zero), AINT(zero) };
				ClArg w2a[] = {
					AMEM(chp_rtr_meout), AMEM(wpool), AU64(w2off), AMEM(chp_rtr_hrot), AMEM(chp_rtr_ewt),
					AMEM(ch_lamq_cbrtr_bf16), AINT(eo), AINT(nb), AINT(rate), AINT(lat), AINT(dff),
				};
				chlaunch(CHP_MOE_W1, chk_moe_rtr_pf_w1_xmx, "rtr pf w1 xmx", 2, g1, bl, w1a, 12);
				chlaunch(CHP_RHT, chk_rhtfwd_lamq, "rtr pf rht h", 1, &rhtg, &rl, ra, 7);
				chlaunch(CHP_MOE_W2, chk_moe_rtr_pf_w2_xmx, "rtr pf w2 xmx", 2, g2, bl, w2a, 11);
			}
		}
	}
	{
		size_t rgsz = (size_t)nt * (size_t)lat;
		ClArg ra[] = { AMEM(chp_mlatsum), AMEM(chp_rtr_meout), AMEM(chp_rtr_tslot), AINT(nt), AINT(lat), AINT(topk) };
		chlaunch(CHP_MOE_RED, chk_moe_pf_reduce, "rtr pf reduce", 1, &rgsz, NULL, ra, 6);
	}
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkpfmoepost(int sessid, int layer, int nt, float *latsum)
{
	GpuChonkLayerCfg *lc;
	size_t gsz = (size_t)nt * (size_t)chcfg.dmodel;
	(void)sessid;

	if(!chready || layer < 0 || layer >= chcfg.nlayers)
		return;
	pthread_mutex_lock(&gpulock);
	lc = &chlayers[layer];
	if(latsum != NULL)
		clwrite(chp_mlatsum, CL_FALSE, 0, (size_t)nt * chcfg.moe_lat * 4, latsum, "chpf latsum");
	chp_xsrc = NULL;
	chrmsnorm_b(chp_mlatsum, chp_mlatsum, lc->lat_norm, chcfg.moe_lat, chcfg.rmsnormeps, nt);
	chgemm(chp_u, lc->lat_up, chp_mlatsum, chcfg.dmodel, chcfg.moe_lat, nt);
	{
		int gn = (int)gsz;
		ClArg va[] = { AMEM(chp_u), AMEM(chp_mtmp), AINT(gn) };
		chlaunch(-1, chk_vec_add, "chpf vec_add", 1, &gsz, NULL, va, 3);
	}
	chwrwrite_b(chp_wr, chp_u, lc->wr_fwrite, lc->wr_fretain, chcfg.nres, chcfg.dmodel, nt);
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkpfend(int sessid, int nt)
{
	ChonkSess *cs;
	size_t sz = (size_t)chcfg.nres * (size_t)chcfg.dmodel * 4;

	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS || nt <= 0)
		return;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	clEnqueueCopyBuffer(gpuq, chp_wr, cs->wrstreams, (size_t)(nt - 1) * sz, 0, sz, 0, NULL, NULL);
	if(gpuprofen){
		unsigned long long tot = 0;
		int k;
		fprintf(stderr, "=== CHONK PREFILL GPU KERNEL PROFILE (nt=%d) ===\n", nt);
		for(k = 0; k < CHP_NK; k++) tot += chpfprofns[k];
		for(k = 0; k < CHP_NK; k++){
			if(chpfprofcnt[k] == 0) continue;
			fprintf(stderr, "  %-14s : %8.2f ms (%5.1f%%)  %5d calls  %7.3f ms/call\n",
				chpfprofnames[k],
				(double)chpfprofns[k] * 1e-6,
				tot ? 100.0 * (double)chpfprofns[k] / (double)tot : 0.0,
				chpfprofcnt[k],
				(double)chpfprofns[k] * 1e-6 / (double)chpfprofcnt[k]);
		}
		fprintf(stderr, "  %-14s : %8.2f ms\n", "TOTAL", (double)tot * 1e-6);
		memset(chpfprofns, 0, sizeof(chpfprofns));
		memset(chpfprofcnt, 0, sizeof(chpfprofcnt));
	}
	ch_xrht_src = NULL;
	pthread_mutex_unlock(&gpulock);
}

int
gpuchonkverifybegin(int sessid, int nt)
{
	int i;
	size_t stsz, cvsz, lsz;

	(void)chonkverifystub;
	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS || nt < 1 || nt > CHVER_MAX)
		return -1;
	pthread_mutex_lock(&gpulock);
	if(ch_ver_logits == NULL){
		int qdim = chcfg.gdp_nqk * chcfg.gdp_dk;
		int kdim = qdim * chcfg.gdp_nh;
		int vdim = chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_nh;
		int cdim = qdim + kdim + vdim;
		stsz = (size_t)chcfg.ngdp * chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_dk * 4;
		cvsz = (size_t)chcfg.ngdp * cdim * (chcfg.gdp_convk - 1) * 4;
		lsz = (size_t)CHVER_MAX * (size_t)chcfg.nvocab * 4;
		for(i = 0; i < CHVER_MAX - 1; i++){
			ch_ver_st[i] = clbufnew(CL_MEM_READ_WRITE, stsz, NULL, "ch ver st");
			ch_ver_cv[i] = clbufnew(CL_MEM_READ_WRITE, cvsz, NULL, "ch ver cv");
			if(ch_ver_st[i] == NULL || ch_ver_cv[i] == NULL){
				pthread_mutex_unlock(&gpulock);
				return -1;
			}
		}
		ch_ver_logits = clbufnew(CL_MEM_READ_WRITE, lsz, NULL, "ch ver logits");
		ch_ver_hotsum = clbufnew(CL_MEM_READ_WRITE, (size_t)CHVER_MAX * (size_t)chcfg.moe_lat * 4, NULL, "ch ver hotsum");
		ch_ver_meh = clbufnew(CL_MEM_READ_WRITE, (size_t)16 * (size_t)CHVER_MAX * (size_t)chmoedff * 4, NULL, "ch ver meh");
		if(ch_ver_logits == NULL || ch_ver_hotsum == NULL || ch_ver_meh == NULL){
			pthread_mutex_unlock(&gpulock);
			return -1;
		}
	}
	ch_ver_active = 1;
	ch_ver_nt = nt;
	pthread_mutex_unlock(&gpulock);
	return 0;
}

void
gpuchonkverifyend(int sessid, int nt, float *logitsout)
{
	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS || nt < 1 || nt > CHVER_MAX)
		return;
	pthread_mutex_lock(&gpulock);
	chwrreadrms_b(chp_xnorm, chp_wr, chcfg.wr_readout, chcfg.rmsfinal, chcfg.nres, chcfg.dmodel, chcfg.rmsnormeps, nt);
	chp_xsrc = NULL;
	{
		struct timespec t0, t1;
		if(gpuprofen) clock_gettime(CLOCK_MONOTONIC, &t0);
		chgemm(ch_ver_logits, chcfg.wcls, chp_xnorm, chcfg.nvocab, chcfg.dmodel, nt);
		clread(ch_ver_logits, CL_TRUE, 0, (size_t)nt * (size_t)chcfg.nvocab * 4, logitsout, "ch ver logits");
		if(gpuprofen){
			static int vwcnt;
			static double vwms;
			clock_gettime(CLOCK_MONOTONIC, &t1);
			vwms += (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
			vwcnt++;
			if(vwcnt == 16)
				fprintf(stderr, "  [verify] wcls+read avg: %.2f ms/call (nt=%d)\n", vwms / vwcnt, nt);
		}
	}
	ch_ver_active = 0;
	ch_ver_nt = 0;
	ch_xrht_src = NULL;
	pthread_mutex_unlock(&gpulock);
}

typedef struct {
	cl_event ev;
	cl_mem hostmem;
	unsigned char *hostptr;
	int pending, slot, newkey;
} ChPromoSlot;
static ChPromoSlot chpromo[2];
static int chpromoidx;

static void
chpromopoll(void)
{
	int p;
	for(p = 0; p < 2; p++){
		cl_int st = CL_COMPLETE;
		if(!chpromo[p].pending)
			continue;
		if(clGetEventInfo(chpromo[p].ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(st), &st, NULL) != CL_SUCCESS)
			st = CL_COMPLETE;
		if(st == CL_COMPLETE || st < 0){
			clReleaseEvent(chpromo[p].ev);
			chpromo[p].ev = NULL;
			chpromo[p].pending = 0;
			if(st == CL_COMPLETE){
				chmoeslot[chpromo[p].newkey] = chpromo[p].slot;
				chmoeslotkey[chpromo[p].slot] = chpromo[p].newkey;
			}
		}
	}
}

static int
chpromoenqueue(int slot, int newkey, void *w1ptr, void *w2ptr)
{
	ChPromoSlot *p = &chpromo[chpromoidx & 1];
	int s, so;
	cl_ulong base;
	cl_int err;

	if(gpudmaq == NULL)
		return 0;
	chpromopoll();
	if(p->pending)
		return 0;
	if(p->hostmem == NULL){
		cl_int merr = CL_SUCCESS;
		p->hostmem = clCreateBuffer(gpuctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, (size_t)chmoestride, NULL, &merr);
		if(merr != CL_SUCCESS || p->hostmem == NULL)
			return 0;
		p->hostptr = (unsigned char*)clEnqueueMapBuffer(gpudmaq, p->hostmem, CL_TRUE, CL_MAP_WRITE, 0, (size_t)chmoestride, 0, NULL, NULL, &merr);
		if(merr != CL_SUCCESS || p->hostptr == NULL){
			clReleaseMemObject(p->hostmem);
			p->hostmem = NULL;
			return 0;
		}
	}
	memcpy(p->hostptr, w1ptr, (size_t)chmoew1b);
	memcpy(p->hostptr + (size_t)chmoew1b, w2ptr, (size_t)chmoew2b);
	s = slot / chmoeperslab;
	so = slot % chmoeperslab;
	base = (cl_ulong)so * (cl_ulong)chmoestride;
	err = clEnqueueWriteBuffer(gpudmaq, chmoeslabs[s], CL_FALSE, (size_t)base, (size_t)(chmoew1b + chmoew2b), p->hostptr, 0, NULL, &p->ev);
	if(err != CL_SUCCESS)
		return 0;
	clFlush(gpudmaq);
	p->slot = slot;
	p->newkey = newkey;
	p->pending = 1;
	chpromoidx++;
	return 1;
}

void
gpuchonkpfmoebatch(int layer, int nt, int topk, int *allsel, float *allwt, void **allw1, void **allw2, unsigned int *cmasks, float *hotsums)
{
	static cl_ulong offs[MAXCHSLABS][128];
	static float wts[MAXCHSLABS][128];
	static int toks[MAXCHSLABS][128];
	static int vernoprom = -1;
	int cnt[MAXCHSLABS];
	int t, i, si, anyhot = 0, nprom = 0, maxprom;
	float z = 0.0f;
	size_t nb;

	if(vernoprom < 0){
		char *ve = getenv("AIGPU_VERNOPROM");
		vernoprom = (ve != NULL && atoi(ve) != 0);
	}
	for(t = 0; t < nt; t++)
		cmasks[t] = (topk >= 32) ? ~0u : ((1u << topk) - 1u);
	if(!chready || chmoecap <= 0 || layer < 0 || layer >= chmoenl || nt <= 0 || nt > CHVER_MAX || ch_ver_hotsum == NULL)
		return;
	memset(cnt, 0, sizeof(cnt));
	nb = (size_t)nt * (size_t)chmoelat * 4;
	pthread_mutex_lock(&gpulock);
	chpromopoll();
	for(t = 0; t < nt; t++){
		cmasks[t] = 0;
		for(i = 0; i < topk; i++){
			int idx = t * topk + i;
			int eid = allsel[idx];
			int key = layer * chmoene + eid;
			int slot = chmoeslot[key];
			chmoetotcnt++;
			chmoehits[key]++;
			if(slot >= 0){
				int s = slot / chmoeperslab;
				int so = slot % chmoeperslab;
				if(cnt[s] < 128){
					chmoehitcnt++;
					offs[s][cnt[s]] = (cl_ulong)so * (cl_ulong)chmoestride;
					wts[s][cnt[s]] = allwt[idx];
					toks[s][cnt[s]] = t;
					cnt[s]++;
					anyhot = 1;
				} else {
					cmasks[t] |= (1u << i);
				}
			} else {
				cmasks[t] |= (1u << i);
			}
		}
	}
	clEnqueueFillBuffer(gpuq, ch_ver_hotsum, &z, 4, 0, nb, 0, NULL, NULL);
	if(anyhot){
		typedef struct { cl_ulong o[16]; float w0[16], w1[16], w2[16], w3[16]; cl_uint m[16]; } ChMoeDBatch;
		cl_ulong w1b = (cl_ulong)chmoew1b;
		for(si = 0; si < chmoenslabs; si++){
			int n = cnt[si], a, b, nu = 0, off0 = 0;
			static cl_ulong uoffs[128];
			static float uw[128][4];
			static cl_uint um[128];
			/* Sort by expert offset, then collapse duplicates across tokens into bitmasks. */
			for(a = 1; a < n; a++){
				cl_ulong ko = offs[si][a];
				float kw = wts[si][a];
				int kt = toks[si][a];
				b = a - 1;
				while(b >= 0 && offs[si][b] > ko){
					offs[si][b + 1] = offs[si][b];
					wts[si][b + 1] = wts[si][b];
					toks[si][b + 1] = toks[si][b];
					b--;
				}
				offs[si][b + 1] = ko;
				wts[si][b + 1] = kw;
				toks[si][b + 1] = kt;
			}
			for(a = 0; a < n; a++){
				int ti = toks[si][a];
				if(nu > 0 && uoffs[nu - 1] == offs[si][a]){
					uw[nu - 1][ti] += wts[si][a];
					um[nu - 1] |= (1u << ti);
				} else {
					uoffs[nu] = offs[si][a];
					uw[nu][0] = uw[nu][1] = uw[nu][2] = uw[nu][3] = 0.0f;
					uw[nu][ti] = wts[si][a];
					um[nu] = (1u << ti);
					nu++;
				}
			}
			while(off0 < nu){
				int nh = nu - off0;
				ChMoeDBatch mb;
				size_t l1[2] = { 128, 1 }, g1[2];
				size_t l2 = 128, g2 = (size_t)((chmoelat + 7) >> 3) * 128;
				int k;
				if(nh > 16) nh = 16;
				memset(&mb, 0, sizeof(mb));
				for(k = 0; k < nh; k++){
					mb.o[k] = uoffs[off0 + k];
					mb.w0[k] = uw[off0 + k][0];
					mb.w1[k] = uw[off0 + k][1];
					mb.w2[k] = uw[off0 + k][2];
					mb.w3[k] = uw[off0 + k][3];
					mb.m[k] = um[off0 + k];
				}
				g1[0] = (size_t)((chmoedff + 7) >> 3) * 128;
				g1[1] = (size_t)nh;
				{
					ClArg w1a[] = {
						AMEM(ch_ver_meh), AMEM(chmoeslabs[si]), { sizeof(mb), &mb },
						AMEM(chp_mlatx), AINT(chmoedff), AINT(chmoelat), AFLT(chcfg.sqreluclamp),
					};
					ClArg w2a[] = {
						AMEM(ch_ver_hotsum), AMEM(chmoeslabs[si]), { sizeof(mb), &mb },
						AMEM(ch_ver_meh), AINT(chmoelat), AINT(chmoedff), AINT(nh), AINT(nt), AU64(w1b),
					};
					chlaunch(CHP_MOE_W1, chk_moe_w1_relu2_d, "chk_moe_w1_relu2_d", 2, g1, l1, w1a, 7);
					chlaunch(CHP_MOE_W2, chk_moe_w2_sum_d, "chk_moe_w2_sum_d", 1, &g2, &l2, w2a, 9);
				}
				off0 += nh;
			}
		}
	}
	maxprom = vernoprom ? 0 : 1;
	for(t = 0; t < nt && chmoeused < chmoecap && nprom < maxprom; t++){
		for(i = 0; i < topk && chmoeused < chmoecap && nprom < maxprom; i++){
			if((cmasks[t] & (1u << i)) == 0)
				continue;
			int idx = t * topk + i;
			int eid = allsel[idx];
			int key = layer * chmoene + eid;
			if(chmoeslot[key] >= 0)
				continue;
			if((chpromo[0].pending && chpromo[0].newkey == key) || (chpromo[1].pending && chpromo[1].newkey == key))
				continue;
			if(gpudmaq != NULL){
				int ns = chmoeused;
				if(chpromoenqueue(ns, key, allw1[idx], allw2[idx])){
					chmoeused++;
					nprom++;
				}
			} else {
				int ns = chmoeused++;
				int s = ns / chmoeperslab, so = ns % chmoeperslab;
				cl_ulong base = (cl_ulong)so * (cl_ulong)chmoestride;
				clwrite(chmoeslabs[s], CL_FALSE, (size_t)base, (size_t)chmoew1b, allw1[idx], "ch moe b w1");
				clwrite(chmoeslabs[s], CL_FALSE, (size_t)(base + (cl_ulong)chmoew1b), (size_t)chmoew2b, allw2[idx], "ch moe b w2");
				chmoeslot[key] = ns;
				chmoeslotkey[ns] = key;
				nprom++;
			}
		}
	}
	if(!vernoprom && chmoeused >= chmoecap && chmoecap > 0 && nprom == 0){
		static int bevhand;
		int bestidx = -1, bestkey = -1, besth = 0;
		for(t = 0; t < nt; t++){
			for(i = 0; i < topk; i++){
				if((cmasks[t] & (1u << i)) == 0)
					continue;
				int idx = t * topk + i;
				int key = layer * chmoene + allsel[idx];
				if((chpromo[0].pending && chpromo[0].newkey == key) || (chpromo[1].pending && chpromo[1].newkey == key))
					continue;
				if(chmoehits[key] > besth){
					besth = chmoehits[key];
					bestidx = idx;
					bestkey = key;
				}
			}
		}
		if(bestidx >= 0 && besth >= 3){
			int vslot = -1, vh = 0x7fffffff, k;
			for(k = 0; k < 24; k++){
				int sidx = (bevhand + k) % chmoecap;
				int vk = chmoeslotkey[sidx];
				if((chpromo[0].pending && chpromo[0].slot == sidx) || (chpromo[1].pending && chpromo[1].slot == sidx))
					continue;
				if(vk >= 0 && chmoehits[vk] < vh){
					vh = chmoehits[vk];
					vslot = sidx;
				}
			}
			bevhand = (bevhand + 24) % chmoecap;
			if(vslot >= 0 && besth >= vh + 2){
				int vkey = chmoeslotkey[vslot];
				if(gpudmaq != NULL){
					/* Enqueue async DMA after ensuring gpuq retired prior reads of vslot. */
					chmoeslot[vkey] = -1;
					chmoeslotkey[vslot] = -1;
					clFlush(gpuq);
					if(!chpromoenqueue(vslot, bestkey, allw1[bestidx], allw2[bestidx])){
						chmoeslot[vkey] = vslot;
						chmoeslotkey[vslot] = vkey;
					}
				} else {
					int s = vslot / chmoeperslab, so = vslot % chmoeperslab;
					cl_ulong base = (cl_ulong)so * (cl_ulong)chmoestride;
					chmoeslot[vkey] = -1;
					chmoeslot[bestkey] = vslot;
					chmoeslotkey[vslot] = bestkey;
					clwrite(chmoeslabs[s], CL_FALSE, (size_t)base, (size_t)chmoew1b, allw1[bestidx], "ch moe b ev w1");
					clwrite(chmoeslabs[s], CL_FALSE, (size_t)(base + (cl_ulong)chmoew1b), (size_t)chmoew2b, allw2[bestidx], "ch moe b ev w2");
				}
			}
		}
	}
	clread(ch_ver_hotsum, CL_FALSE, 0, nb, hotsums, "chpf hot moe b");
	clFlush(gpuq);
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkpfmoewait(void)
{
	if(!chready)
		return;
	pthread_mutex_lock(&gpulock);
	kvrdpinflush();
	clFinish(gpuq);
	pthread_mutex_unlock(&gpulock);
}

void
gpuchonkverifyrestore(int sessid, int acc)
{
	ChonkSess *cs;
	int qdim, kdim, vdim, cdim;
	size_t stsz, cvsz, wrsz;

	if(!chready || sessid < 0 || sessid >= MAXCHONKSESS || acc < 0 || acc >= CHVER_MAX - 1)
		return;
	pthread_mutex_lock(&gpulock);
	cs = &chsess[sessid];
	qdim = chcfg.gdp_nqk * chcfg.gdp_dk;
	kdim = qdim * chcfg.gdp_nh;
	vdim = chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_nh;
	cdim = qdim + kdim + vdim;
	stsz = (size_t)chcfg.ngdp * chcfg.gdp_nv * chcfg.gdp_dv * chcfg.gdp_dk * 4;
	cvsz = (size_t)chcfg.ngdp * cdim * (chcfg.gdp_convk - 1) * 4;
	wrsz = (size_t)chcfg.nres * (size_t)chcfg.dmodel * 4;
	clEnqueueCopyBuffer(gpuq, ch_ver_st[acc], cs->gdpstate, 0, 0, stsz, 0, NULL, NULL);
	clEnqueueCopyBuffer(gpuq, ch_ver_cv[acc], cs->gdpconv, 0, 0, cvsz, 0, NULL, NULL);
	clEnqueueCopyBuffer(gpuq, chp_wr, cs->wrstreams, (size_t)acc * wrsz, 0, wrsz, 0, NULL, NULL);
	pthread_mutex_unlock(&gpulock);
}

static long long chvramused(void);

void
gpuchonkpffree(void)
{
	if(!chready)
		return;
	pthread_mutex_lock(&gpulock);
	if(chpf_maxb > 0)
		chpffree_locked();
	/* Restore decode MoE slabs reclaimed during large prefill, respecting VRAM budget. */
	if(chmoenslabs < chmoeinitnslabs && chmoeperslab > 0 && chmoestride > 0){
		long long limit = (gpuvramtotal > 0) ? gpuvramlimit() : 0;
		long long used = gpuvrambytes + chvramused();
		int si, restored = 0;
		for(si = chmoenslabs; si < chmoeinitnslabs; si++){
			int cnt = (si == chmoeinitnslabs - 1) ? (chmoeinitcap - si * chmoeperslab) : chmoeperslab;
			long long sbytes = (long long)cnt * (long long)chmoestride;
			if(limit > 0 && used + sbytes > limit)
				break;
			chmoeslabbytes[si] = sbytes;
			chmoeslabs[si] = clbufnew(CL_MEM_READ_WRITE, (size_t)sbytes, NULL, "ch moe slab");
			used += sbytes;
			chmoenslabs = si + 1;
			chmoecap = (chmoenslabs == chmoeinitnslabs) ? chmoeinitcap : chmoenslabs * chmoeperslab;
			restored++;
		}
		if(restored > 0){
			fprintf(stderr, "gpu_ocl: restored MoE slabs for decode (%d slots = %.2f GiB ring)\n",
				chmoecap, (double)chmoecap * (double)chmoestride / (1024.0 * 1024.0 * 1024.0));
		}
	}
	pthread_mutex_unlock(&gpulock);
}

static long long
chvramused(void)
{
	long long tot = 0;
	int i;

	for(i = 0; i < nchtensors; i++)
		tot += chtensors[i].bytes;
	for(i = 0; i < chmoenslabs; i++)
		tot += chmoeslabbytes[i];
	for(i = 0; i < MAXCHONKSESS; i++){
		ChonkSess *cs = &chsess[i];
		if(cs->capseq > 0)
			tot += (long long)chcfg.nfull * cs->capseq * chcfg.dsa_dhead * 4;
	}
	if(ch_kvstagecap > 0)
		tot += (long long)ch_kvstagecap * chcfg.dhead * 4 * 2;
	if(ch_kvnewcap > 0)
		tot += (long long)ch_kvnewcap * chcfg.dhead * 4 * 2;
	return tot;
}

static void
chmoecacheshrink(long long need)
{
	while(chready && gpuvramtotal > 0 && gpuvrambytes + chvramused() + need > gpuvramlimit() && chmoenslabs > 0){
		int dropk = chmoenslabs - 1;
		int i;
		cl_mem mem = chmoeslabs[dropk];
		if(mem == NULL){
			chmoeslabbytes[dropk] = 0;
			chmoenslabs = dropk;
			continue;
		}
		gpufinish("chmoecacheshrink clFinish");
		for(i = 0; i < chmoecap; i++){
			int key = chmoeslotkey[i];
			if(key >= 0){
				chmoeslot[key] = -1;
				chmoeslotkey[i] = -1;
			}
		}
		chmoeused = 0;
		chmoeslabs[dropk] = NULL;
		chmoeslabbytes[dropk] = 0;
		chmoenslabs = dropk;
		chmoecap = dropk * chmoeperslab;
		clReleaseMemObject(mem);
		fprintf(stderr, "gpu_ocl: shrunk chonk MoE cache (%d slots = %.2f GiB ring)\n",
			chmoecap, (double)chmoecap * (double)chmoestride / (1024.0 * 1024.0 * 1024.0));
	}
}
