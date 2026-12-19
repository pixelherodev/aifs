#include <u.h>
#include <libc.h>
#include <thread.h>
#include "dat.h"
#include "fns.h"

ParallelPool pool;

static void
slicebounds(int totalrows, int tid, int nactive, int align, int *r0out, int *r1out)
{
	int r0, r1, ng, mask;

	mask = align - 1;
	if((totalrows & mask) == 0){
		ng = totalrows / align;
		r0 = ((tid * ng) / nactive) * align;
		r1 = (((tid + 1) * ng) / nactive) * align;
	} else {
		r0 = (tid == 0) ? 0 : (((totalrows * tid) / nactive) + mask) & ~mask;
		r1 = (tid == nactive - 1) ? totalrows : (((totalrows * (tid + 1)) / nactive) + mask) & ~mask;
	}

	if(r0 > totalrows) r0 = totalrows;
	if(r1 > totalrows) r1 = totalrows;

	*r0out = r0;
	*r1out = r1;
}

static void
headbounds(int totalheads, int tid, int nactive, int *h0out, int *h1out)
{
	*h0out = (totalheads * tid) / nactive;
	*h1out = (totalheads * (tid + 1)) / nactive;
}

static void
initcommonbounds(AI *ai, int tid, int nactive, ThreadBounds *b)
{
	int qrows, kvdim, galign;

	qrows = ai->attn_output_gate ? (int)(2 * ai->nheads * ai->dhead) : (int)(ai->nheads * ai->dhead);
	kvdim = (int)(ai->nkvheads * ai->dhead);

	slicebounds(ai->dmodel, tid, nactive, 16, &b->r0, &b->r1);
	slicebounds(qrows, tid, nactive, 16, &b->q0, &b->q1);
	slicebounds(kvdim, tid, nactive, 16, &b->kv0, &b->kv1);
	slicebounds(ai->dff, tid, nactive, 16, &b->ffnr0, &b->ffnr1);
	slicebounds(ai->moe_dff, tid, nactive, 16, &b->moeffnr0, &b->moeffnr1);
	slicebounds(ai->shared_dff, tid, nactive, 16, &b->sharedr0, &b->sharedr1);
	if(ai->linear_conv_dim > 0){
		slicebounds(ai->linear_conv_dim, tid, nactive, 16, &b->gdn_qkv0, &b->gdn_qkv1);
		slicebounds(ai->linear_val_dim, tid, nactive, 16, &b->gdn_z0, &b->gdn_z1);
		slicebounds(ai->linear_conv_dim, tid, nactive, 8, &b->gdn_conv_r0, &b->gdn_conv_r1);
		headbounds(ai->linear_nvheads, tid, nactive, &b->gdn_h0, &b->gdn_h1);
	}
	if(ai->nexperts > 0){
		galign = ((ai->nexperts & 7) == 0) ? 8 : 1;
		slicebounds(ai->nexperts, tid, nactive, galign, &b->gate0, &b->gate1);
	}
	if(ai->hccount > 0){
		slicebounds(ai->hclowrank, tid, nactive, 16, &b->hcdown0, &b->hcdown1);
		slicebounds((int)(ai->hccount * ai->dmodel), tid, nactive, 16, &b->hcup0, &b->hcup1);
	}
	if(ai->clssplit > 0 && ai->clssplit < ai->nvocab){
		slicebounds(ai->clssplit, tid, nactive, 16, &b->clsa0, &b->clsa1);
		slicebounds(ai->nvocab - ai->clssplit, tid, nactive, 16, &b->clsb0, &b->clsb1);
		b->clsb0 += ai->clssplit;
		b->clsb1 += ai->clssplit;
	} else {
		b->clsa0 = b->clsa1 = 0;
		slicebounds(ai->nvocab, tid, nactive, 16, &b->clsb0, &b->clsb1);
	}
}

void
boundsinitai(AI *ai, int nactive)
{
	ThreadBounds *b;
	int tid, g, t0, t1, nt, qh0, qh1, nqg, gtid;

	memset(pool.bounds, 0, sizeof(pool.bounds));
	/* Sharded embedding tables are laid out per shard, and embedrow
	 * indexes pool.bounds[i] by shard i; running with a thread count
	 * other than nshards would silently select the wrong rows. */
	if(ai->tokenembeddingtable.shards != nil)
		assert(ai->nshards == nactive);
	for(tid = 0; tid < nactive; tid++)
		initcommonbounds(ai, tid, nactive, &pool.bounds[tid]);

	if(ai->nkvheads <= 0 || nactive < ai->nkvheads){
		for(tid = 0; tid < nactive; tid++){
			b = &pool.bounds[tid];
			headbounds(ai->nheads, tid, nactive, &b->h0, &b->h1);
			headbounds(ai->nkvheads, tid, nactive, &b->kvh0, &b->kvh1);
		}
		return;
	}

	/*
	 * CCX-aligned GQA: partition threads by KV head group so each CCX owns
	 * contiguous KV heads and their associated Q heads (shared L3 for KV cache).
	 */
	for(g = 0; g < ai->nkvheads; g++){
		t0 = (nactive * g) / ai->nkvheads;
		t1 = (nactive * (g + 1)) / ai->nkvheads;
		nt = t1 - t0;
		qh0 = (ai->nheads * g) / ai->nkvheads;
		qh1 = (ai->nheads * (g + 1)) / ai->nkvheads;
		nqg = qh1 - qh0;

		for(tid = t0; tid < t1; tid++){
			b = &pool.bounds[tid];
			gtid = tid - t0;
			if(nqg < nt){
				if(gtid < nqg){
					b->h0 = qh0 + gtid;
					b->h1 = b->h0 + 1;
				}
			} else {
				b->h0 = qh0 + (nqg * gtid) / nt;
				b->h1 = qh0 + (nqg * (gtid + 1)) / nt;
			}

			if(nt == 1 || gtid == nt - 1){
				b->kvh0 = g;
				b->kvh1 = g + 1;
			}
		}
	}
}

/* Countdown barrier: one atomic increment per thread; the last arriver
 * (ainc == nactive) resets, runs the reduction, and releases. tid 0's wait
 * is O(1) rather than a scan of nactive arrival slots, and release fires the
 * moment the straggler lands. barcount is long because ainc() takes long*.
 * The reset precedes the releasesense store (TSO order), so no thread can
 * re-enter before the reset is visible. The releaser has already published
 * the release, so it skips the redundant wait. struct Barrier's arrive[]
 * slots are left unused; the struct is unchanged so no dat.h edit is needed. */
static long barcount;

void
barriersync(int tid, int nactive, int *localsense, void (*reduction)(void), uvlong *metric)
{
	u32int s;
	uvlong t;

	if(nactive <= 1){
		if(reduction != nil)
			reduction();
		return;
	}

	cycles(&t);
	*localsense = !*localsense;
	s = (u32int)*localsense;

	coherence();
	if(ainc(&barcount) == nactive){
		barcount = 0;
		if(reduction != nil)
			reduction();
		coherence();
		pool.bar.releasesense = s;
	} else {
		mwait(&pool.bar.releasesense, s);
	}
	if(metric != nil)
		cycleadd(metric, t);
}

#ifdef PLAN9PORT
/*
 * ccxcore maps a worker tid onto a logical CPU. The native-plan9 formula
 * (compiled when PLAN9PORT is undefined) hardcodes the Threadripper 1950X's
 * 32-logical-CPU layout with SMT siblings at +16; on a host with fewer CPUs it
 * returns numbers past the end (a 24-CPU host maps tid 20..23 to CPU 24..27),
 * sched_setaffinity fails EINVAL, and those workers run unpinned. This path
 * reads the real topology from sysfs and builds a CCX-aware order: online CPUs
 * grouped by shared L3, one physical core per group first (so the first ncores
 * tids land on distinct cores, contiguous per CCD for the GQA KV-head
 * partition), then SMT siblings. Every returned number is a real online CPU.
 * A physical core is identified by (L3 id, core id), valid for the
 * single-package hosts this targets. Built once on first use; a sysfs read or
 * parse failure degrades to the identity, which corewire's range check already
 * makes safe.
 */
#define CCXMAXCPU 256

static int ccxorder[CCXMAXCPU];
static int ccxn;
static int ccxbuilt;

static int
ccxreadint(char *path)
{
	int fd, n;
	char buf[48];

	fd = open(path, OREAD);
	if(fd < 0)
		return -1;
	n = read(fd, buf, sizeof(buf) - 1);
	close(fd);
	if(n <= 0)
		return -1;
	buf[n] = 0;
	return atoi(buf);
}

/* Expand a sysfs cpu list ("0-23", "0-5,12-17") into cpus[], ascending. */
static int
ccxparsetlist(char *s, int *cpus, int max)
{
	int n = 0;
	char *p;

	for(p = s; *p != 0 && n < max; ){
		int a, b;

		a = atoi(p);
		while(*p != 0 && *p != ',' && *p != '-')
			p++;
		if(*p == '-'){
			p++;
			b = atoi(p);
			while(*p != 0 && *p != ',')
				p++;
		} else {
			b = a;
		}
		for(; a <= b && n < max; a++)
			cpus[n++] = a;
		if(*p == ',')
			p++;
	}
	return n;
}

static int
ccxbuild(void)
{
	char path[80], list[256];
	int fd, n, i, j, ncpu;
	int cpus[CCXMAXCPU], l3[CCXMAXCPU], cor[CCXMAXCPU];
	int sib[CCXMAXCPU], idx[CCXMAXCPU], t;

	fd = open("/sys/devices/system/cpu/online", OREAD);
	if(fd < 0)
		return -1;
	n = read(fd, list, sizeof(list) - 1);
	close(fd);
	if(n <= 0)
		return -1;
	list[n] = 0;
	ncpu = ccxparsetlist(list, cpus, CCXMAXCPU);
	if(ncpu <= 0)
		return -1;
	for(i = 0; i < ncpu; i++){
		snprint(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cache/index3/id", cpus[i]);
		if((l3[i] = ccxreadint(path)) < 0)
			return -1;
		snprint(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpus[i]);
		if((cor[i] = ccxreadint(path)) < 0)
			return -1;
	}
	/* a cpu is an SMT sibling once a lower-numbered cpu claims its (l3, core) */
	for(i = 0; i < ncpu; i++){
		sib[i] = 0;
		for(j = 0; j < i; j++)
			if(l3[j] == l3[i] && cor[j] == cor[i]){
				sib[i] = 1;
				break;
			}
	}
	/* insertion sort by (sibling, l3, core, cpu); cpus[] is already cpu-ordered */
	for(i = 0; i < ncpu; i++)
		idx[i] = i;
	for(i = 1; i < ncpu; i++){
		j = i;
		while(j > 0){
			int a = idx[j], b = idx[j - 1];
			int less;

			if(sib[a] != sib[b])
				less = sib[a] < sib[b];
			else if(l3[a] != l3[b])
				less = l3[a] < l3[b];
			else if(cor[a] != cor[b])
				less = cor[a] < cor[b];
			else
				less = cpus[a] < cpus[b];
			if(!less)
				break;
			t = idx[j]; idx[j] = idx[j - 1]; idx[j - 1] = t;
			j--;
		}
	}
	for(i = 0; i < ncpu; i++)
		ccxorder[i] = cpus[idx[i]];
	ccxn = ncpu;
	return 0;
}

static int
ccxcore(int tid, int nthreads)
{
	USED(nthreads);
	if(!ccxbuilt){
		ccxbuilt = 1;
		ccxbuild();
	}
	if(ccxn > 0 && tid < ccxn)
		return ccxorder[tid];
	return tid;
}
#else
static int
ccxcore(int tid, int nthreads)
{
	int ccx, w;

	if(nthreads <= 16)
		return tid;
	ccx = tid / 8;
	w = tid % 8;
	return (w < 4) ? (ccx * 4 + w) : (16 + ccx * 4 + (w - 4));
}
#endif

static void
workerproc(void *arg)
{
	int tid = (int)(uintptr)arg;
	u32int lastgen = 0;

	corewire(ccxcore(tid, pool.nthreads));

	while(1){
		while(!pool.isgenerating)
			sleep(1);

		mwait(&pool.taskgen, lastgen + 1);

		lastgen = pool.taskgen;
		transformerstep(tid, pool.nactive);
		coherence();
		pool.donegen[tid] = lastgen;
	}
}

void
poolsetgenerating(int active)
{
	pool.isgenerating = active;
}

void
poolinit(int nthreads)
{
	int i;

	corewire(0);
	memset(&pool, 0, sizeof(pool));

	if(nthreads <= 1)
		nthreads = 1;
	if(nthreads > 32)
		nthreads = 32;

	pool.nthreads = nthreads;

#ifdef PLAN9PORT
	/* Build the CCX cpu order single-threaded, before any worker exists, so
	 * ccxcore reads a fully-populated order and never races on the lazy
	 * build. A sysfs failure leaves ccxn=0 and ccxcore falls back to the
	 * identity mapping. */
	if(!ccxbuilt){
		ccxbuilt = 1;
		ccxbuild();
	}
#endif
	for(i = 1; i < nthreads; i++)
		proccreate(workerproc, (void*)(uintptr)i, 1024 * 1024);
}