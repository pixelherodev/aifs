#include <u.h>
#include <libc.h>
#include <thread.h>
#include "dat.h"
#include "fns.h"

#define MAX_THREADS 32
#define STACK_SIZE (64*1024)
#define NWORK_MAX 0x2000000 /* 128 MiB max per thread */
#define SPIN_LIMIT 500

#define DIST_NONE  0
#define DIST_1024B 1024

extern void pause(void);
extern void monitorx(void *addr);
extern void mwaitx(void);
extern void fma_kernel_sse(float *src, int nfloats, int pf_dist_floats);

typedef struct {
    volatile uvlong val;
    uchar pad[128 - sizeof(uvlong)];
} PaddedFlag;

/* =========================================================================
 * HYBRID MASTER-WORKER BARRIER
 * ========================================================================= */
typedef struct {
    volatile u32int val;
    uchar pad[64 - sizeof(u32int)];
} ArrivalSlot;

typedef struct {
    ArrivalSlot arrive[MAX_THREADS];
    volatile u32int release_sense;
    uchar pad_rel[64 - sizeof(u32int)];
} HybridBarrier;

static HybridBarrier g_bar_hybrid;

static inline void
wait_sense_hybrid(volatile u32int *addr, u32int target)
{
    int spin;

    for(spin = 0; spin < SPIN_LIMIT; spin++){
        if(*addr == target)
            return;
        pause();
    }

    while(*addr != target){
        pause();
    }
}

void
barrier_hybrid(int tid, int nactive, int *local_sense)
{
    int i;
    u32int s;

    if(nactive <= 1)
        return;

    *local_sense = !*local_sense;
    s = (u32int)*local_sense;

    if(tid == 0){
        for(i = 1; i < nactive; i++)
            wait_sense_hybrid(&g_bar_hybrid.arrive[i].val, s);

        g_bar_hybrid.release_sense = s;
    } else {
        g_bar_hybrid.arrive[tid].val = s;
        wait_sense_hybrid(&g_bar_hybrid.release_sense, s);
    }
}

/* =========================================================================
 * BENCHMARK HARNESS
 * ========================================================================= */
typedef struct {
    float *buf;
} ThreadWork;

static ThreadWork work[MAX_THREADS];
static PaddedFlag g_finished[MAX_THREADS];

static uvlong *g_t_comp_start[MAX_THREADS];
static uvlong *g_t_arr[MAX_THREADS];
static uvlong *g_t_exit[MAX_THREADS];
static double g_cycles_per_ns = 1.0;

typedef struct {
    int tid;
    int nactive;
    int prefetch_dist_bytes;
    int work_bytes;
    int warmup_iters;
    int measure_iters;
} ThreadArg;

static ThreadArg g_thread_args[MAX_THREADS];

typedef struct {
    double avg_compute_ns;
    double avg_total_ns;
    double avg_skew_ns;
    double avg_sync_dur_ns;
    double avg_hold_ns;
    double throughput_gib_s;
} RunMetrics;

void
worker_main(void *varg)
{
    ThreadArg *arg = (ThreadArg*)varg;
    int tid = arg->tid;
    int nactive = arg->nactive;
    int pf_dist_bytes = arg->prefetch_dist_bytes;
    int pf_dist_floats = pf_dist_bytes / sizeof(float);
    int work_bytes = arg->work_bytes;
    int warmup = arg->warmup_iters;
    int total = warmup + arg->measure_iters;
    int nfloats = work_bytes / sizeof(float);
    int iter, local_sense = 0;
    float *src;
    uvlong t_start, t0, t1;

    src = work[tid].buf;
    corewire(tid);

    for(iter = 0; iter < total; iter++){
        cycles(&t_start);

        if(nfloats > 0)
            fma_kernel_sse(src, nfloats, pf_dist_floats);

        cycles(&t0);
        barrier_hybrid(tid, nactive, &local_sense);
        cycles(&t1);

        if(iter >= warmup){
            int m = iter - warmup;
            g_t_comp_start[tid][m] = t_start;
            g_t_arr[tid][m] = t0;
            g_t_exit[tid][m] = t1;
        }
    }

    g_finished[tid].val = 1;
    if(tid != 0)
        threadexits(nil);
}

static void
calibrate_time(void)
{
    uvlong c1, c2, n1, n2;

    cycles(&c1);
    n1 = nsec();
    sleep(100);
    cycles(&c2);
    n2 = nsec();

    g_cycles_per_ns = (double)(c2 - c1) / (double)(n2 - n1);
}

static void
run_benchmark(int nactive, int pf_dist, int work_bytes, int warmup, int measure, RunMetrics *out_m)
{
    int i, m;
    uvlong sum_comp = 0, sum_total = 0, sum_skew = 0, sum_sync_dur = 0, sum_hold = 0;
    uvlong min_start, min_arr, max_arr, max_exit;
    uvlong comp_time, total_time, skew, sync_dur, hold;
    double total_sec, total_bytes;

    memset(&g_bar_hybrid, 0, sizeof(g_bar_hybrid));
    memset(g_finished, 0, sizeof(g_finished));

    for(i = 0; i < nactive; i++){
        g_thread_args[i].tid = i;
        g_thread_args[i].nactive = nactive;
        g_thread_args[i].prefetch_dist_bytes = pf_dist;
        g_thread_args[i].work_bytes = work_bytes;
        g_thread_args[i].warmup_iters = warmup;
        g_thread_args[i].measure_iters = measure;
    }

    for(i = 1; i < nactive; i++)
        proccreate(worker_main, &g_thread_args[i], STACK_SIZE);

    worker_main(&g_thread_args[0]);

    for(i = 1; i < nactive; i++){
        while(g_finished[i].val == 0)
            yield();
    }

    for(m = 0; m < measure; m++){
        min_start = g_t_comp_start[0][m];
        min_arr = g_t_arr[0][m];
        max_arr = g_t_arr[0][m];
        max_exit = g_t_exit[0][m];

        for(i = 1; i < nactive; i++){
            if(g_t_comp_start[i][m] < min_start) min_start = g_t_comp_start[i][m];
            if(g_t_arr[i][m] < min_arr)           min_arr = g_t_arr[i][m];
            if(g_t_arr[i][m] > max_arr)           max_arr = g_t_arr[i][m];
            if(g_t_exit[i][m] > max_exit)         max_exit = g_t_exit[i][m];
        }

        comp_time = max_arr - min_start;
        total_time = max_exit - min_start;
        skew = max_arr - min_arr;
        sync_dur = max_exit - max_arr;
        hold = max_exit - min_arr;

        sum_comp += comp_time;
        sum_total += total_time;
        sum_skew += skew;
        sum_sync_dur += sync_dur;
        sum_hold += hold;
    }

    out_m->avg_compute_ns = ((double)sum_comp / measure) / g_cycles_per_ns;
    out_m->avg_total_ns = ((double)sum_total / measure) / g_cycles_per_ns;
    out_m->avg_skew_ns = ((double)sum_skew / measure) / g_cycles_per_ns;
    out_m->avg_sync_dur_ns = ((double)sum_sync_dur / measure) / g_cycles_per_ns;
    out_m->avg_hold_ns = ((double)sum_hold / measure) / g_cycles_per_ns;

    total_bytes = (double)work_bytes * (double)nactive;
    total_sec = out_m->avg_total_ns / 1e9;
    out_m->throughput_gib_s = (total_sec > 0.0) ? ((total_bytes / (1024.0 * 1024.0 * 1024.0)) / total_sec) : 0.0;
}

void
threadmain(int argc, char *argv[])
{
    int thread_counts[] = {8, 16, 24, 32};
    int nthread_counts = sizeof(thread_counts) / sizeof(thread_counts[0]);

    int workloads[] = {
        1 * 1024 * 1024,    /* 1 MiB */
        16 * 1024 * 1024,   /* 16 MiB */
        64 * 1024 * 1024,   /* 64 MiB */
        128 * 1024 * 1024   /* 128 MiB */
    };
    char *work_names[] = { "1 MiB", "16 MiB", "64 MiB", "128 MiB" };
    int nworkloads = sizeof(workloads) / sizeof(workloads[0]);

    int pf_distances[] = { DIST_NONE, DIST_1024B };
    char *pf_names[] = { "Disabled", "1024B (16L)" };
    int npf = sizeof(pf_distances) / sizeof(pf_distances[0]);

    int max_measure = 2000;
    int i, t_idx, w, p, m_idx;

    USED(argc, argv);
    calibrate_time();

    for(i = 0; i < MAX_THREADS; i++){
        work[i].buf = mallocz(sizeof(float) * (NWORK_MAX + 1024), 1);
        g_t_comp_start[i] = mallocz(sizeof(uvlong) * max_measure, 1);
        g_t_arr[i] = mallocz(sizeof(uvlong) * max_measure, 1);
        g_t_exit[i] = mallocz(sizeof(uvlong) * max_measure, 1);

        if(work[i].buf == nil || g_t_comp_start[i] == nil || g_t_arr[i] == nil || g_t_exit[i] == nil)
            sysfatal("out of memory allocating thread buffers");

        for(m_idx = 0; m_idx < NWORK_MAX; m_idx += 1024)
            work[i].buf[m_idx] = (float)(i + m_idx);
    }

    fprint(1, "=========================================================================================================================\n");
    fprint(1, " 2800 MHz TARGETED BENCHMARK: DISABLED vs 1024B PREFETCHNTA (THREAD & SCALE SWEEP)\n");
    fprint(1, "=========================================================================================================================\n\n");

    for(t_idx = 0; t_idx < nthread_counts; t_idx++){
        int nthreads = thread_counts[t_idx];

        fprint(1, "--- THREAD COUNT: %d ---\n", nthreads);
        for(w = 0; w < nworkloads; w++){
            int bytes = workloads[w];
            int warmup = (bytes >= 16*1024*1024) ? 10 : 100;
            int measure = (bytes >= 16*1024*1024) ? 50 : 500;

            fprint(1, "Workload %s (%.1f MiB total):\n", work_names[w], ((double)bytes * nthreads) / (1024.0 * 1024.0));
            fprint(1, "| Prefetch Dist   | Compute Time | Total Time   | Throughput         | Avg Skew    | Sync Latency | Hold Time   |\n");
            fprint(1, "|-----------------|--------------|--------------|--------------------|-------------|--------------|-------------|\n");

            for(p = 0; p < npf; p++){
                RunMetrics m_hyb;

                run_benchmark(nthreads, pf_distances[p], bytes, warmup, measure, &m_hyb);

                fprint(1, "| %-15s | %10.1fus | %10.1fus | %18.2f GiB/s| %9.1fns | %10.1fns | %9.1fns |\n",
                    pf_names[p], m_hyb.avg_compute_ns / 1000.0, m_hyb.avg_total_ns / 1000.0,
                    m_hyb.throughput_gib_s, m_hyb.avg_skew_ns, m_hyb.avg_sync_dur_ns, m_hyb.avg_hold_ns);
            }
            fprint(1, "-------------------------------------------------------------------------------------------------------------------------\n");
        }
        fprint(1, "\n");
    }

    threadexitsall(nil);
}