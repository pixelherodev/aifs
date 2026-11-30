/* Engine Lifecycle & Inference API */
int aiload(AI *ai, char *aifile);
void aifree(AI *ai);

int aisessioninit(AISession *s, AI *ai, AISessionConfig *cfg);
void aisessionfree(AISession *s);
void aisessionreset(AISession *s);

int aiscratchinit(AIRunState *st, Chunk **chunks, AI *ai);
int aisessioninitshared(AISession *s, AI *ai, AISessionConfig *cfg, AIRunState *scratch, Chunk *chunks);
void aisessionfreeshared(AISession *s);
int aisnapinitmodel(AI *ai, AIRunState *st, AISessionSnapshot *snap);

int aisnapinit(AISession *s, AISessionSnapshot *snap);
void aisnapsave(AISession *s, AISessionSnapshot *snap);
void aisnaprestore(AISession *s, AISessionSnapshot *snap);
void aisnapfree(AISessionSnapshot *snap);
int aistripthink(AISession *s, AISessionSnapshot *snap, u32int *gen, int ngen, u32int *nonthink);

int aitokenize(AISession *s, char *text, u32int *tokbuf, int maxbuf);
char* aidecode(AI *ai, u32int token);

int aiprefill(AISession *s, u32int *tokens, int ntokens);
vlong aistep(AISession *s);
void aiwarmup(AISession *s);
float* aiforward(AISession *s, u32int *tokens, int ntokens, int startpos);

/* Tensor Lifecycle, Unpacking & Vector Operations */
void putu32s(uchar **p, int n, ...);
vlong tensorbytes(int kind, int rows, int cols);
Tensor tensorvec(void *data, int kind, int n);
Tensor tensorslicerows(Tensor *t, int r0, int r1);
Tensor tensorshard(Tensor *t, int tid, int r0, int r1);
Tensor tensorslicevec(Tensor *t, int off, int len);
Tensor tensorread(uchar **pp);
Tensor tensoralloc(int kind, int rows, int cols);
Tensor tensorsafetensorread(int fd, u64int offstart, u64int offend, u32int dtype, u32int ndim, u32int *shape);
void tensorcopyf32(float *dst, void *srcdata, int srckind, vlong n);
Tensor tensorsliceoffset(Tensor *t, vlong off, int len);
Tensor tensorquantize(Tensor *src, int targetkind);
void gemv(Tensor *out, Tensor *w, Tensor *x);
void swiglu(Tensor *out, Tensor *in);
float fastexpf(float x);
void rmsnorm(Tensor *out, Tensor *in, Tensor *w, float scale);
void vecadd(Tensor *dst, Tensor *src);
float vecsumsq(Tensor *src);
void gdnconv(float *qkv, float *cs, float *cw, vlong convdim, vlong r0, vlong r1, vlong K);
void gdnhead(float *S, float *q, float *k, float *v, float *z, float *gnorm, float *y, vlong dk, vlong dv, float decay, float beta, float eps);
void gdnchunk(float *S, float *q, float *k, float *v, float *y, vlong dk, vlong dv, vlong j0, float decay, float beta);
void copynt(void *dst, void *src, int nbytes);
void attndotbf16gqa(float *scores, float **qs, u16int *kbase, int nq, int npos, int dhead, float scale);
void attnaccbf16gqa(float **outs, u16int *vbase, float *probs, int nq, int npos, int dhead);

/* Thread Pool & Parallel Execution */
void poolinit(int nthreads);
void poolsetgenerating(int active);
void barriersync(int tid, int nactive, int *localsense, void (*reduction)(void), uvlong *metric);
void boundsinitai(AI *ai, int nactive);
void boundsinit(AISession *s, int nactive);
void ailoadstep(int tid);
void transformerstep(int tid, int nactive);

/* ChatML Prompt Buffer & Packaging API */
int aichatsys(AISession *s, char *sysprompt);
int aichatuser(AISession *s, char *usertext, int needimend);
int aichatthink(AISession *s);
int aichatprompt(AISession *s, char *sysprompt, char *usertext);

/* Timing, Bandwidth & MTP Metrics */
void metricsreset(void);
void metricsresetmtp(AISession *session);
int metricsformat(char *buf, int cap, AI *model, AISession *session, vlong nprefill, vlong ngen, vlong starttime, vlong prefilltime, vlong endtime, int cachehit);
int metricsformatline(char *buf, int cap, int sid, int turn, vlong tsns, AI *model, AISession *session, vlong nprefill, vlong ngen, vlong starttime, vlong prefilltime, vlong endtime, int cachehit);

/* Low-level Plan 9 Architecture Helpers */
void dispatchinit(void);
void gemvbf16_4_avx2(float **outs, void *wdata, int rows, int nblocks32, float **xs);
void gemvbf16_8_avx512(float **outs, void *wdata, int rows, int nblocks32, float **xs, int ntok);
void gdnchunk_avx512(float *S, float *q, float *k, float *v, float *y, vlong dk, vlong dv, vlong j0, float decay, float beta);
void vecaddscaled_avx512(float *dst, float *src, int n, float scale);
void attndotbf16gqa_avx512(float *scores, float **qs, u16int *kbase, int nq, int npos, int dhead, float scale);
void attnaccbf16gqa_avx512(float **outs, u16int *vbase, float *probs, int nq, int npos, int dhead);
float vecsumsqf32_avx512(Tensor *src);
void vecaddf32_avx512(Tensor *dst, Tensor *src);
void rmsnormf32_avx512(Tensor *out, Tensor *in, Tensor *w, float scale);
ushort f32tobf16(float f);
float bf16tof32(ushort h);
ushort f32tof16(float f);
float f16tof32(ushort h);
void rht32(float *dst, float *src);
void v3lutsinit(void);
int v3gsize(int cols);
void v3geom(int kind, int rows, int cols, int *gsizeout, int *ngroupsout, vlong *blkbytesout);
void quantizev3act(void *dst, float *src, int cols);
void buildactlut2d5h(void *dst, float *src, int cols);
void cgemvq8k64(Tensor *out, Tensor *w, Tensor *x);
void cgemvq4k128(Tensor *out, Tensor *w, Tensor *x);
void cgemvz7k128(Tensor *out, Tensor *w, Tensor *x);
void cgemvd25hk64(Tensor *out, Tensor *w, Tensor *x);
void v3rht32_avx2(float *dst, float *src);
void v3q8k64_avx2(float **outs, void *wdata, void **xq8s, int rows, int cols, int ntok);
void v3q4k128_avx2(float **outs, void *wdata, ushort *d, void **xq8s, int rows, int cols, int gsize, float *log5, schar *lut16, float *sub4, int ntok);
void v3z7k128_avx2(float **outs, void *wdata, ushort *d, void **xq8s, int rows, int cols, int gsize, float *log5, schar *lut16, float *sub8, int ntok);
void v3d25h_actlut_avx2(float **outs, void *wdata, ushort *d, void **luts, int rows, int cols, int gsize, float *log5, int ntok);
void gemvq8k64_avx2(Tensor *out, Tensor *w, Tensor *x);
void gemvq4k128_avx2(Tensor *out, Tensor *w, Tensor *x);
void gemvz7k128_avx2(Tensor *out, Tensor *w, Tensor *x);
void gemvd25hk64_avx2(Tensor *out, Tensor *w, Tensor *x);
void v3q8k64_avx512(float **outs, void *wdata, void **xq8s, int rows, int cols, int ntok);
void v3q4k128_avx512(float **outs, void *wdata, ushort *d, void **xq8s, int rows, int cols, int gsize, uchar *lut64_u8, int ntok);
void v3z7k128_avx512(float **outs, void *wdata, ushort *d, void **xq8s, int rows, int cols, int gsize, uchar *lut64_u8, int ntok);
void v3d25h_avx512(float **outs, void *wdata, ushort *d, void **xq8s, int rows, int cols, int gsize, ushort *lut32_u16, int ntok);
void gemvq8k64_avx512(Tensor *out, Tensor *w, Tensor *x);
void gemvq4k128_avx512(Tensor *out, Tensor *w, Tensor *x);
void gemvz7k128_avx512(Tensor *out, Tensor *w, Tensor *x);
void gemvd25hk64_avx512(Tensor *out, Tensor *w, Tensor *x);
extern float v3log5e8[256];
extern float v3log5e8mid[256];
extern schar v3q4basei8[32];
extern schar v3z7basei8[32];
extern schar v3q4sub2bi8[4][16];
extern schar v3z7sub3bi8[8][8];
extern schar v3d25hlut[16][2];
extern uchar v3lutq4u8[64];
extern uchar v3lutz7u8[64];
extern ushort v3lut2d5hu16[32];
extern float v3q4sub4f[4];
extern float v3z7sub8f[8];
extern float v3d25hcx[16];
extern float v3d25hcy[16];
void corewire(int core);
void pause(void);
void cpuid(ulong ax, ulong cx, Res *r);
uvlong xgetbv0(void);
uchar* align64(uchar *p);
void* sbrk64(vlong n);
u32int r32(uchar **pp);
float rf32(uchar **pp);
int pathopen(char *base, char **name, char *subfile);
int mkdirp(char *dir);
char* cachedir(void);
#ifdef ARCH6
#define readcoherence() /* no-op under TSO */
#else
#define readcoherence() coherence()
#endif

/* Optional Linux OpenCL spine offload (disabled on Plan 9) */
#ifdef USE_GPU
int gpuinit(schar *q4sub, float *log5e8);
int gpuactive(void);
int gpusupports(int kind, int rows, int cols);
int gpuupload(int kind, int rows, int cols, int gsize, int ngroups, uchar *src, vlong blkbytes, vlong totbytes);
int gpuuploadfd(int kind, int rows, int cols, int gsize, int ngroups, int fd, vlong foff, vlong blkbytes, vlong totbytes, uchar *stage, vlong stagesz);
int gpuuploadf32(float *src, vlong nfloats);
void gpustats(vlong *vrambytes, int *ntensors);
int gpusessioninit(int nfull, int nkvheads, int maxseq, int dhead, int nlinear, int nvheads, int dk, int dv, int convdim, int K, int mtp_nlayers, int has_bak);
void gpusessionreset(int sessid);
void gpusessionfree(int sessid);
void gpusnapsave(int sessid, float *gdnstate, vlong statesz, float *gdnconv, vlong convsz);
void gpusnaprestore(int sessid, float *gdnstate, vlong statesz, float *gdnconv, vlong convsz);
void gpusnapkvsave(int sessid, u16int *kvpacked, u16int *mtpkvpacked, int npos, int mtp_npos);
void gpusnapkvrestore(int sessid, u16int *kvpacked, u16int *mtpkvpacked, int npos, int mtp_npos);
void gpugdnrollback(int sessid, int slot);
void gpuxupload(float *x, int dmodel, int ntok);
void gpugdnlayer(int sessid, int lidx, int id_rmsatt, int id_qkv, int id_z, int id_a, int id_b,
	int id_convw, int id_dtbias, int id_alog, int id_linnorm, int id_outproj,
	int id_rmsffn, int id_shw1, int id_shw3, int id_shw2,
	int dmodel, int convdim, int valdim, int nvheads, int dk, int dv, int K,
	float eps, int ntok, int verify, float *xb_out, void *xbq8_out, int xbq8_stride);
void gpuattnlayer(int sessid, int fidx, int ismtp, int id_rmsatt, int id_wq, int id_wk, int id_wv, int id_wo,
	int id_qnorm, int id_knorm, int id_bq, int id_bk, int id_bv, int id_ropecos, int id_ropesin,
	int id_rmsffn, int id_shw1, int id_shw3, int id_shw2,
	int dmodel, int nheads, int nkvheads, int dhead, int ropedim, int attngate,
	float eps, int startpos, int ntok, float *xb_out, void *xbq8_out, int xbq8_stride);
void gpumoecommit(float *moe_delta, float *sh_gate, int has_shared, int dmodel, int ntok);
void gpufinalnormcls(int id_rmsfinal, int id_wcls, int dmodel, int nvocab, float eps,
	int ntok, int r0a, int r1a, int r0b, int r1b, float *xb_out, float *logits_out);
void gpufinalnormclsargmax(int id_rmsfinal, int id_wcls, int dmodel, int nvocab, float eps,
	int ntok, int r0a, int r1a, int r0b, int r1b, int want_p1,
	float *xb_out, int *argmax_out, float *p1_out);
void gpugemv1(float *out, vlong outstride, int gpuid, void *xq8, int xq8stride, int ntok);
void gpugemv2(float *o1, vlong s1, int id1, float *o2, vlong s2, int id2, void *xq8, int xq8stride, int ntok);
void gpugemv3(float *o1, vlong s1, int id1, float *o2, vlong s2, int id2, float *o3, vlong s3, int id3, void *xq8, int xq8stride, int ntok);
void gpusharedstart(int idw1, int idw3, int idw2, void *xq8, int xq8stride, int ntok);
void gpusharedfinish(float *out, int dmodel, int ntok);
void gpucls(float *logits, int nvocab, int gpuid, void *xq8, int xq8stride, int ntok, int r0a, int r1a, int r0b, int r1b);
#else
#define gpuinit(q, l) (-1)
#define gpuactive() (0)
#define gpusupports(k, r, c) (0)
#define gpuupload(k, r, c, g, ng, s, bb, tb) (0)
#define gpuuploadfd(k, r, c, g, ng, fd, fo, bb, tb, st, ss) (0)
#define gpuuploadf32(s, n) (0)
#define gpustats(vb, nt) do { *(vb) = 0; *(nt) = 0; } while(0)
#define gpusessioninit(nf, nkv, ms, dh, nl, nvh, dk, dv, cd, K, mn, hb) (0)
#define gpusessionreset(id) ((void)0)
#define gpusessionfree(id) ((void)0)
#define gpusnapsave(id, gs, ss, gc, cs) ((void)0)
#define gpusnaprestore(id, gs, ss, gc, cs) ((void)0)
#define gpusnapkvsave(id, kv, mkv, np, mnp) ((void)0)
#define gpusnapkvrestore(id, kv, mkv, np, mnp) ((void)0)
#define gpugdnrollback(id, sl) ((void)0)
#define gpuxupload(x, d, n) ((void)0)
#define gpugdnlayer(si, li, ra, qkv, z, a, b, cw, dt, al, ln, op, rf, s1, s3, s2, dm, cd, vd, nvh, dk, dv, K, ep, nt, vf, xo, xq, xs) ((void)0)
#define gpuattnlayer(si, fi, im, ra, wq, wk, wv, wo, qn, kn, bq, bk, bv, rc, rs, rf, s1, s3, s2, dm, nh, nkv, dh, rd, ag, ep, sp, nt, xo, xq, xs) ((void)0)
#define gpumoecommit(md, sg, hs, dm, nt) ((void)0)
#define gpufinalnormcls(rf, wc, dm, nv, ep, nt, r0a, r1a, r0b, r1b, xo, lo) ((void)0)
#define gpufinalnormclsargmax(rf, wc, dm, nv, ep, nt, r0a, r1a, r0b, r1b, wp, xo, ao, po) ((void)0)
#define gpugemv1(o, os, id, x, xs, n) ((void)0)
#define gpugemv2(o1, s1, id1, o2, s2, id2, x, xs, n) ((void)0)
#define gpugemv3(o1, s1, id1, o2, s2, id2, o3, s3, id3, x, xs, n) ((void)0)
#define gpusharedstart(w1, w3, w2, x, xs, n) ((void)0)
#define gpusharedfinish(o, d, n) ((void)0)
#define gpucls(l, nv, id, x, xs, n, r0a, r1a, r0b, r1b) ((void)0)
#endif
