/* Engine Lifecycle & Inference API */
int aiload(AI *ai, char *aifile, char *mtpfile);
int aipleopen(AI *ai, char *plepath, char *aifile);
void aifree(AI *ai);

int aisessioninit(AISession *s, AI *ai, AISessionConfig *cfg);
void aisessionfree(AISession *s);
void aisessionreset(AISession *s);

int aiscratchinit(AIRunState *st, Chunk **chunks, AI *ai);
int aisessioninitshared(AISession *s, AI *ai, AISessionConfig *cfg, AIRunState *scratch, Chunk *chunks);
void aisessionfreeshared(AISession *s);
int aisnapinitmodel(AI *ai, AIRunState *st, AISessionSnapshot *snap);
int aisnapsave(AISession *s, AISessionSnapshot *snap);
int aisnaprestore(AISession *s, AISessionSnapshot *snap);
void aisnapfree(AISessionSnapshot *snap);

int aitokenize(AISession *s, char *text, u32int *tokbuf, int maxbuf);
char* aidecode(AI *ai, u32int token);

int aiprefillchunk(AISession *s, u32int *tokens, int ntokens);
int aiprefill(AISession *s, u32int *tokens, int ntokens);
void aisamplepending(AISession *s);
vlong aistep(AISession *s);
/* aistepbatch's local qdist[MAXSPECBATCH][MTP_MAX_DRAFT] (mtp.c) is
 * indexed by batch slot b < nbatch <= MAXBATCH; MAXSPECBATCH must stay
 * >= MAXBATCH in dat.h or that declaration under-allocates rows. */
int aistepbatch(AISession **sess, int nbatch, vlong *tokout);
void aiwarmup(AISession *s);
float* aiforward(AISession *s, u32int *tokens, int ntokens, int startpos);
float* aiforwardbatch(AISession **sess, u32int *tokens, int *startpos, int *ntoks, int nbatch, int usegputopk, float *logitsout);

/* Tensor Lifecycle, Unpacking & Vector Operations */
void putu32s(uchar **p, int n, ...);
int readnbytes(int fd, void *buf, vlong n);
int writenbytes(int fd, void *buf, vlong n);
int preadfull(int fd, void *dst, vlong n, vlong off);
int pwritefull(int fd, void *src, vlong n, vlong off);
vlong tensorbytes(int kind, int rows, int cols);
Tensor tensorvec(void *data, int kind, int n);
Tensor tensorslicerows(Tensor *t, int r0, int r1);
Tensor tensorshard(Tensor *t, int tid, int r0, int r1);
void tensorsetd(Tensor *t);
Tensor tensorslicevec(Tensor *t, int off, int len);
Tensor tensoralloc(int kind, int rows, int cols);
Tensor tensorsafetensorread(int fd, u64int offstart, u64int offend, u32int dtype, u32int ndim, u32int *shape);
void tensorcopyf32(float *dst, void *srcdata, int srckind, vlong n);
Tensor tensorsliceoffset(Tensor *t, vlong off, int len);
Tensor tensorquantize(Tensor *src, int targetkind);
void gemv(Tensor *out, Tensor *w, Tensor *x);
int actprepkind(int wkind, vlong cols, int *strideout);
void actprep(int actkind, void *dst, float *src, int cols);
void gemmbatch(float **outs, Tensor *w, float **xs, void **acts, int actkind, int ntok);
void gemvact(Tensor *w, float *out, void *act, int actkind);
void vecaddscaled(float *dst, float *src, int n, float scale);
void swiglu(Tensor *out, Tensor *in);
float fastexpf(float x);
void rmsnorm(Tensor *out, Tensor *in, Tensor *w, float scale);
void vecadd(Tensor *dst, Tensor *src);
float vecsumsq(Tensor *src);
void gdnconv(float *qkv, float *cs, float *cw, vlong convdim, vlong r0, vlong r1, vlong K);
void gdnhead(float *S, float *q, float *k, float *v, float *z, float *gnorm, float *y, vlong dk, vlong dv, float decay, float beta, float eps);
void gdnchunk(float *S, float *q, float *k, float *v, float *y, vlong dk, vlong dv, vlong j0, float decay, float beta);
void copynt(void *dst, void *src, int nbytes);
void cgemvmxfp4(Tensor *out, Tensor *w, Tensor *x);
void chonkfree(AISession *s);
void chonksnapdims(AI *ai, int pos, vlong *wrbytes, vlong *stbytes, vlong *cvbytes, vlong *kvbytes, vlong *idxbytes);
int chonksnapsave(AISession *s, int pos, void *wr, void *st, void *cv, void *kbuf, void *vbuf, void *idxbuf);
int chonksnaprestore(AISession *s, int pos, void *wr, void *st, void *cv, void *kbuf, void *vbuf, void *idxbuf);
int chonkforward(AISession *s, u32int *tokens, int ntokens, u32int startpos, float *logitsout);
int chonkmtpstep(AISession *s, u32int tok0, int k, u32int *drafts, int *ndraftout);
int chonkverifyfwd(AISession *s, u32int *tokens, int nt, u32int startpos, float *logitsall);
void chonkverifyrollback(AISession *s, int acc, int nt);
void chonksteppar(int tid, int nactive, int *localsense);

/* Thread Pool & Parallel Execution */
void poolinit(int nthreads);
void poolsetgenerating(int active);
void barriersync(int tid, int nactive, int *localsense, void (*reduction)(void), uvlong *metric);
void boundsinitai(AI *ai, int nactive);
void ailoadstep(int tid);
void transformerstep(int tid, int nactive);

/* Transformer Internal Modules (ffn.c, attn.c, mtp.c, transformer.c) */
float fastsigmoidf(float x);
int prepact(int wkind, float *xbase, vlong dim, uchar *localbuf, uchar *stbuf, void **acts,
	int tid, int nactive, int *sense, uvlong *syncmetric);
void matmuldispatch(Tensor *w, Tensor *out, int r0, vlong outstride, Tensor *in, vlong instride,
	int actkind, void **acts);
void moeroutedstep(AISession *s, LayerWeights *lw, uchar *preq8, int preq8str, float *dst,
	int tid, int nactive, int *localsense, void (*afterrouter)(void*, int), void *hookctx);
void moeroutercpudecode(AISession *s, int cnt);
void moeroutercpuparse(int tid, int nactive, int *localsense);
void moegroupexperts(AISession *s);
void moecoldstep(AISession *s, LayerWeights *lw, uchar *preq8, int preq8str, float *dst,
	int tid, int nactive, int *localsense);
void ffnstep(AISession *s, LayerWeights *lw, int tid, int nactive, int *localsense);
void attnstep(AISession *s, LayerWeights *lw, Tensor *kcache, Tensor *vcache, vlong loff, int fidx, int ismtp, int tid, int nactive, int *localsense);
void deltanetstep(AISession *s, LayerWeights *lw, int lidx, int tid, int nactive, int *localsense);
int draftvocabrange(AI *ai, int draftvocab, int bypass, u32int *pend, u32int *sstart);
int indraftgap(AI *ai, int draftvocab, u32int tok);
void normstep(Tensor *out, Tensor *in, Tensor *w, int ntokens, int tid, int nactive, int *localsense);
vlong mtphdim(AI *ai);
void grread(AISession *s, HyperConn *hc, float *hcxin, int ntokens, int tid, int nactive, int *localsense);
void grwrite(AISession *s, int ntokens, int tid, int nactive, int *localsense);
vlong pleconvsize(AI *ai);
vlong idxkrawsize(AI *ai, int nlayers);
vlong idxkblksize(AI *ai, int nlayers);
void plelookupwork(AISession *s, u32int *tokens, int ntokens, int tid, int nactive);
void plelookupbatchwork(AISession **sess, u32int *tokens, int *ntoks, int nbatch, int tid, int nactive);
void plehistupdate(AISession *s, u32int *tokens, int ntokens, int verify);
void plehistupdatebatch(AISession **sess, u32int *tokens, int *ntoks, int nbatch);
void plelookup(AISession *s, u32int *tokens, int ntokens, int verify, int tid, int nactive, int *localsense);
void plestep(AISession *s, LayerWeights *lw, int tid, int nactive, int *localsense);
void fullattnlayerstep(AISession *s, LayerWeights *lw, Tensor *kcache, Tensor *vcache, vlong loff, int fidx, int layer, int tid, int nactive, int *localsense);
void wclsrun(float *logits, AI *ai, float *xbdata, int ntokens, int tid);
void clsstep(AISession *s, float *logits, Tensor *xb, int ntokens, int tid, int nactive, int *localsense);
void* embedrow(AI *ai, u32int tok);
void embedandrun(AISession *s, u32int *tokens, int ntokens, int startpos);
void mtpstep(int tid, int nactive);
int cpudflashready(AISession *s);
void dflashtapcapture(AISession *s, int layer, int ntokens, int tid, int nactive);
void dflashctxstep(int tid, int nactive, int *localsense);
void dflashctxinline(AISession **sess, int *startpos, int *ntoks, int *tokoffs, int nbatch, int tot, int tid, int nactive, int *localsense);
void dflashdraftstep(int tid, int nactive, int *localsense);
void cpudflashctx(AISession *s, int startpos, int ntok);
void cpudflashctxbatch(AISession **sess, int *startpos, int *ntoks, int *tokoffs, int nbatch, int tot);
void cpudflashdraft(AISession *s, float *xembed, int ctxpos, int blk, float *predhout, float *topkv, int *topki);
void cpudflashdraftbatch(AISession **sess, float *xembed, int *ctxpos, int *blks, int nbatch, float *predhout, float *topkv, int *topki);
#ifdef USE_GPU
void gputransformerinit(void);
int gpumoecachecold(void);
#endif

/* ChatML Prompt Buffer & Packaging API */
int aichatsys(AISession *s, char *sysprompt);
int aichathistory(AISession *s, char **roles, char **texts, int n, int needimend);
int aichatuser(AISession *s, char *usertext, int needimend);
int aichatthink(AISession *s);
int aichatpackturn(AISession *s, char *sysprompt, char **roles, char **texts, int nhist, char *usertext, int needimend, u32int **tokout, int *sysendout);
int aichatprompt(AISession *s, char *sysprompt, char *usertext);

/* Prefix & Disk Snapshot Cache (prefix.c) */
void prefixinit(int nfull, AISessionSnapshot *tmpl, char *modelpath);
void prefixhashbytes(u64int *h1, u64int *h2, void *data, ulong len);
void prefixhash(AI *ai, char *modelpath, char *sysprompt, ulong syslen, u64int *h1out, u64int *h2out);
int prefixloadhash(AISession *s, u64int h1, u64int h2, char *key, ulong keylen);
int prefixload(AISession *s, char *sysprompt);
char* prefixsavehash(AISession *s, u64int h1, u64int h2, char *key, ulong keylen);
void prefixsave(AISession *s, char *sysprompt);

/* Timing, Bandwidth & MTP Metrics */
vlong tbytes(Tensor *t);
vlong wallstart(int tid);
void cycleadd(uvlong *metric, uvlong t);
void metricnorm(int tid, Tensor *w, int ntokens, vlong *w0);
void metricstep(int tid, int phase, AISession *s, LayerWeights *lw, vlong *w0, int aux);
void metricsreset(void);
void metricsresetprefill(void);
void metricsresetmtp(AISession *session);
int metricsbaselineacquire(void);
void metricsbaselinetake(int slot);
void metricsbaselinedrop(int slot);
int metricsformatprefill(char *buf, int cap, AI *model, vlong nprefill, vlong starttime, vlong prefilltime, int cachehit, int baseslot);
int metricsformat(char *buf, int cap, AI *model, AISession *session, vlong nprefill, vlong ngen, vlong starttime, vlong prefilltime, vlong endtime, int cachehit, int baseslot);
int metricsformatline(char *buf, int cap, int sid, int turn, vlong tsns, AI *model, AISession *session, vlong nprefill, vlong ngen, vlong starttime, vlong prefilltime, vlong endtime, int cachehit, int baseslot);
int metricscsvheader(char *buf, int cap);
int metricscsvformatline(char *buf, int cap, int sid, int turn, vlong tsns, AI *model, AISession *session, vlong nprefill, vlong ngen, vlong starttime, vlong prefilltime, vlong endtime, int cachehit, int batchn, int *batchsids, int baseslot);

/* Low-level Plan 9 Architecture Helpers */
void dispatchinit(void);
void gemvbf16_4_avx2(float **outs, void *wdata, int rows, int nblocks32, float **xs);
void gemvbf16_8_avx512(float **outs, void *wdata, int rows, int nblocks32, float **xs, int ntok);
void gdnchunk_avx512(float *S, float *q, float *k, float *v, float *y, vlong dk, vlong dv, vlong j0, float decay, float beta);
void vecaddscaled_avx512(float *dst, float *src, int n, float scale);
void attndotkv4gqa_avx512(float *scores, float **qs, uchar *kbase, int nq, int npos, int dhead, float scale);
void attnacckv4gqa_avx512(float **outs, uchar *vbase, float *probs, int nq, int npos, int dhead);
void cattndotkv4gqa(float *scores, float **qs, uchar *kbase, int nq, int npos, int dhead, float scale);
void cattnacckv4gqa(float **outs, uchar *vbase, float *probs, int nq, int npos, int dhead);
extern const float kv4lut[16];
float vecsumsqf32_avx512(Tensor *src);
void vecaddf32_avx512(Tensor *dst, Tensor *src);
void rmsnormf32_avx512(Tensor *out, Tensor *in, Tensor *w, float scale);
ushort f32tobf16(float f);
float bf16tof32(ushort h);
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
void v3q8pack_avx2(void *xb, float *xr, int len);
void v3d25hpack_avx2(schar *outb, float *d_out, float *xr, float *cx, float *cy);
void vecsigmoidmul_avx2(float *dst, float *gate, int n);
void hcmix4_avx2(float *xp, float *gp, float *np, int n, int stride, float invhc);
void v3q8k64_avx2(float **outs, void *wdata, void **xq8s, int rows, int cols, int ntok);
void v3q4k128_avx2(float **outs, void *wdata, ushort *d, void **xq8s, int rows, int cols, int gsize, float *log5, schar *lut16, float *sub4, int ntok);
void v3z7k128_avx2(float **outs, void *wdata, ushort *d, void **xq8s, int rows, int cols, int gsize, float *log5, schar *lut16, float *sub8, int ntok);
void v3d25h_actlut_avx2(float **outs, void *wdata, ushort *d, void **luts, int rows, int cols, int gsize, float *log5, int ntok);
void v3q8k64_avx512(float **outs, void *wdata, void **xq8s, int rows, int cols, int ntok);
void v3q4k128_avx512(float **outs, void *wdata, ushort *d, void **xq8s, int rows, int cols, int gsize, uchar *lut64_u8, int ntok);
void v3z7k128_avx512(float **outs, void *wdata, ushort *d, void **xq8s, int rows, int cols, int gsize, uchar *lut64_u8, int ntok);
void v3d25h_avx512(float **outs, void *wdata, ushort *d, void **xq8s, int rows, int cols, int gsize, ushort *lut32_u16, int ntok);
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
extern float v3d25hcnorm2[16];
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
