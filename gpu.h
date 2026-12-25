typedef struct GpuModelCfg GpuModelCfg;
typedef struct GpuLayerCfg GpuLayerCfg;

#ifndef KVPREC_ENUM
#define KVPREC_ENUM
enum {
	KVQUANT,
	KVBF16,
};
#endif

/* attn.c's attntile stacks qs/os pointer arrays sized MAXATTNQ(144);
 * a GQA ratio (nheads/nkvheads) above this overflows them. Keep in
 * sync with the MAXATTNQ enum in attn.c. */
#define ATTNMAXQ 144

struct GpuModelCfg {
	int dmodel;
	int nvocab;
	int nheads;
	int nkvheads;
	int dhead;
	int ropedim;
	int attngate;
	int convdim;
	int valdim;
	int nvheads;
	int dk;
	int dv;
	int K;
	float eps;
	int ropecos;
	int ropesin;
	int rmsfinal;
	int wcls;
	int mtpnorm;
	int nlayers;
	int mtpnlayers;
	int hccount;
	int hclowrank;
	int gdnsigmoid;
	int hcmixnorm;
	int hcmixdown;
	int hcmixup;
	int mtphcmixnorm;
	int mtphcmixdown;
	int mtphcmixup;
	int pleembeddim;
	int pleconvk;
	int plengram;
	int idxnheads;
	int idxkvheads;
	int idxheaddim;
	int idxcompress;
	int idxbudget;
	int nexperts;
};

struct GpuLayerCfg {
	int islinear;
	int plekey;
	int pleval;
	int pleconvw;
	int plenormconv;
	int plenormkey;
	int plenormquery;
	int rmsatt;
	int rmsffn;
	int attnhcnorm;
	int attnhcdown;
	int attnhcup;
	int attnhcinj;
	int mlphcnorm;
	int mlphcdown;
	int mlphcup;
	int mlphcinj;
	int shw1;
	int shw3;
	int shw2;
	int gate;
	int shgate;
	int qkv;
	int z;
	int a;
	int b;
	int convw;
	int dtbias;
	int alog;
	int linnorm;
	int outproj;
	int wq;
	int wk;
	int wv;
	int wo;
	int qnorm;
	int knorm;
	int idxqk;
	int idxqnorm;
	int idxknorm;
	int bq;
	int bk;
	int bv;
};

int gpuinit(signed char *q4lut, float *log5lut);
int gpuactive(void);
int gpusupports(int kind, int rows, int cols);
int gpuupload(int kind, int rows, int cols, int gsize, int ngroups, void *src, long long bbytes, long long tbytes);
int gpuuploadfd(int kind, int rows, int cols, int gsize, int ngroups, int fd, long long fileoff, long long bbytes, long long tbytes, void *stage, long long stagesz);
int gpuuploadf32(float *src, long long nfloats);
void gpumodelinit(GpuModelCfg *cfg);
void gpulayerreg(int ismtp, int layer, GpuLayerCfg *cfg);
void gpustats(long long *vrambytes, int *ntensors);
int gpusessioninit(int nfull, int maxseq, int nlinear, int hasbak, long long pleconvsz, int kvprec);
void gpusessionreset(int sessid);
void gpusessionfree(int sessid);
int gpusnapsave(int sessid, float *gdnstate, long long statesz, float *gdnconv, long long convsz, float *pleconv, long long pleconvsz, float *idxkraw, long long idxkrawsz, float *mtpidxkraw, long long mtpidxkrawsz);
int gpusnaprestore(int sessid, float *gdnstate, long long statesz, float *gdnconv, long long convsz, float *pleconv, long long pleconvsz, float *idxkraw, long long idxkrawsz, float *mtpidxkraw, long long mtpidxkrawsz);
int gpusnapkvsave(int sessid, unsigned char *kvpacked, unsigned char *mtpkvpacked, int npos, int mtpnpos);
int gpusnapkvrestore(int sessid, unsigned char *kvpacked, unsigned char *mtpkvpacked, int npos, int mtpnpos);
void gpugdncommit(int sessid, int slot, int rollbackaux);
void gpugdncommitslot(int sessid, int bslot, int slot, int rollbackaux);
void gpumtpidxsync(int sessid, int restore);
void gpuxupload(float *x, int width, int ntok, int expand);
void gpushutdown(void);
int gpuhaserr(void);
void gpuerrclear(void);
int gpusessionrestore(int sessid);
void gpusessionpin(int sessid, int pinned);
void gpuplelayer(int sessid, int layer, float *pleemb, int ntok, int verify);
void gpuplelayerbatch(int *sessids, int *ntoks, int nbatch, int layer, float *pleemb);
void gpugdnlayer(int sessid, int layer, int lidx, int ntok, int verify, float *xbout, void *xbq8out, int xbq8stride, float *logitsout);
void gpugdnlayerbatch(int *sessids, int *ntoks, int nbatch, int layer, int lidx, float *xbout, void *xbq8out, int xbq8stride, float *logitsout);
void gpuattnlayer(int sessid, int layer, int fidx, int ismtp, int startpos, int ntok, int verify, float *xbout, void *xbq8out, int xbq8stride, float *logitsout);
void gpuattnlayerbatch(int *sessids, int *startpos, int *ntoks, int nbatch, int layer, int fidx, float *xbout, void *xbq8out, int xbq8stride, float *logitsout);
void gpureadffnin(float *xbout, void *xbq8out, int xbq8stride, int ntok);
void gpumoecacheinit(int nlayers, int nexperts, int dmodel, int moedff);
void gpumoecachereg(int layer, int expert,
	int kind1, int rows1, int cols1, int g1, int ng1, long long bb1, long long tb1, void *d1,
	int kind3, int rows3, int cols3, int g3, int ng3, long long bb3, long long tb3, void *d3,
	int kind2, int rows2, int cols2, int g2, int ng2, long long bb2, long long tb2, void *d2);
void gpumoepromesync(int isprefill, int interleave);
int gpumoecacheactive(void);
int gpumoecachecold(void);
void gpumoerecord(int layer, int *uexp, int *ucnt, int nu, int wake, int isprefill);
int gpumoemargin(int layer, int ntok, int nexp, int nused, float tau, float *probs, int *idx, float *w);
int gpumoepartition(int layer, int ntok, int nused, int chunkstride, int *uexp, int *ucnt, unsigned char *uslot, unsigned short *utok, float *w, int *nuio);
void gpumoeenqueue(int ntok, int nhot, int commit, int hasshared);
int gpumoecoldgpu(int layer, int ntok, int nused, int chunkstride, int *uexp, int *ucnt, unsigned char *uslot, unsigned short *utok, float *w, int nu, int hasshared, int hashot);
void gpumoecachestats(char *buf, int sz);
long long gpumoehwns(int reset);
void gpuprofreset(int full);
void gpuprofformat(char *buf, int sz, long long ngen, double genms);
void gpumoecommit(float *moedelta, float *shgate, int hasshared, int hascold, int hashot, int dmodel, int ntok);
void gpufinalnormcls(int ismtp, int ntok, int r1a, int r0b, int r1b, int argmax, int wantp1, float *xbout, float *hcxout, float *logitsout, int *argmaxout, float *p1out, float *topkv, int *topki);
void gpugemv1(float *out, long long outstride, int gpuid, void *xq8, int xq8stride, int ntok);
void gpumtpfcq4(int embid, int hidid, float *xb, float *hcnorm, int ntok);
void gpucls(float *logits, int nvocab, int gpuid, void *xq8, int xq8stride, int ntok, int r0a, int r1a, int r0b, int r1b);

typedef struct GpuDFlashLayerCfg GpuDFlashLayerCfg;
struct GpuDFlashLayerCfg {
	int input_norm, attn_conv_base, attn_conv_proj;
	int wq, wk, wv, wo, q_norm, k_norm;
	int post_attn_norm, mlp_conv_base, mlp_conv_proj;
	int w1, w3, w2;
};

typedef struct GpuDFlashCfg GpuDFlashCfg;
struct GpuDFlashCfg {
	int nlayers, dmodel, dff, nheads, nkvheads, dhead;
	int sliding_window, block_size, conv_k, conv_group_size;
	int ntargetlayers, is_causal;
	float rope_theta, rmsnorm_eps;
	int target_layer_ids[16];
	int fc, hidden_norm, norm;
};

void gpudflashinit(GpuDFlashCfg *cfg);
void gpudflashlayerreg(int layer, GpuDFlashLayerCfg *lc);
int gpudflashready(void);
void gpudflashctx(int sessid, int startpos, int ntok);
void gpudflashctxbatch(int *sessids, int *startpos, int *ntoks, int *tokoffs, int nbatch, int tot);
void gpudflashdraft(int sessid, float *xembed, int ctxpos, int blk, float *predhout, float *topkv, int *topki);
void gpudflashdraftbatch(int *sessids, float *xembed, int *ctxpos, int *blks, int nbatch, float *predhout, float *topkv, int *topki);

typedef struct GpuChonkCfg GpuChonkCfg;
struct GpuChonkCfg {
	int nlayers, ngdp, nfull, dmodel, nvocab, nres;
	int nheads, dhead;
	int gdp_nqk, gdp_nv, gdp_dk, gdp_dv, gdp_convk, gdp_nh;
	int dsa_nheads, dsa_dhead, dsa_topk;
	int dff, nexperts, moe_lat, shared_dff;
	int rmsfinal, wr_readout, wcls;
	float rmsnormeps, dsa_normeps, sqreluclamp;
};

typedef struct GpuChonkLayerCfg GpuChonkLayerCfg;
struct GpuChonkLayerCfg {
	int type, is_moe, gidx, fidx;
	int wr_aread, wr_awrite, wr_aretain, rmsatt;
	int gdp_wq, gdp_wk, gdp_wv, gdp_wogate, gdp_wdecay, gdp_wbeta, gdp_wo;
	int gdp_qconv, gdp_kconv, gdp_vconv, gdp_alog, gdp_dtbias, gdp_onorm;
	int wq, wk, wv, wo;
	int dsa_qinw, dsa_qinb, dsa_wqb, dsa_wproj, dsa_wk, dsa_knormw, dsa_knormb;
	int wr_fread, wr_fwrite, wr_fretain, rmsffn;
	int lat_reader, lat_prenorm, gate, lat_biases, lat_down, lat_norm, lat_up;
	int shr_w1, shr_w2;
	int w1, w2;
};

int gpuchonkupload(int isf32, long long nbytes, void *src);
int gpuchonkupload_lm6(long long nbytes, void *src, int cols, float *signs);
void gpuchonklamqinit(float *cblm6, float *cbrtr, float *paley12, float *signs768, float *signs4096);
int gpuchonkinit(GpuChonkCfg *cfg);
void gpuchonklayerreg(int layer, GpuChonkLayerCfg *lc);
int gpuchonkready(void);
int gpuchonksessionalloc(void);
void gpuchonksessionfree(int sessid);
int gpuchonksnapsave(int sessid, int pos, void *wr, void *st, void *cv, void *kbuf, void *vbuf, void *idxbuf);
int gpuchonksnaprestore(int sessid, int pos, void *wr, void *st, void *cv, void *kbuf, void *vbuf, void *idxbuf);
void gpuchonkstepstart(int sessid, float *embed, int needpos);
void gpuchonkattn(int sessid, int layer, int pos);
void gpuchonkdense(int sessid, int layer);
void gpuchonkmoepre(int sessid, int layer, float *mglog, float *latx, float *shtmp);
void gpuchonkmoecacheinit(int nlayers, int nexperts, int moe_lat, int moe_dff, long long w1bytes, long long w2bytes);
unsigned int gpuchonkmoerun(int sessid, int layer, int *sel, float *wt, int topk, void **w1ptrs, void **w2ptrs);
unsigned int gpuchonklamqmoerun(int sessid, int layer, int *sel, float *wt, int topk, void **w1ptrs, void **w2ptrs, int *rates);
int gpuchonkmoeseed(int layer, int eid, void *w1ptr, void *w2ptr);
int gpuchonklamqmoeseed(int layer, int eid, void *w1ptr, void *w2ptr, int rate);
void gpuchonkmoesync(void);
void gpuchonkmoepost(int sessid, int layer, float *latsum);
void gpuchonkmoestats(long long *hits, long long *total, int *used, int *cap, long long *bytes);
void gpuchonkcls(int sessid, float *logitsout);
void gpuchonkreadwr(int sessid, float *wrout);
void gpuchonkclsv(float *hn, float *logitsout);
int gpuchonkverifybegin(int sessid, int nt);
void gpuchonkverifyend(int sessid, int nt, float *logitsout);
void gpuchonkverifyrestore(int sessid, int acc);
unsigned int gpuchonkpfmoecache(int sessid, int layer, int t, int *sel, float *wt, int topk, void **w1ptrs, void **w2ptrs, float *hotsum, int sync);
void gpuchonkpfmoebatch(int layer, int nt, int topk, int *allsel, float *allwt, void **allw1, void **allw2, unsigned int *cmasks, float *hotsums);
void gpuchonkpfmoewait(void);
int gpuchonkpfinit(int maxb);
void gpuchonkpfstart(int sessid, float *embeds, int nt, int needpos);
void gpuchonkpfattn(int sessid, int layer, int pos0, int nt);
void gpuchonkpfdense(int sessid, int layer, int nt);
void gpuchonkpfmoepre(int sessid, int layer, int nt, float *mglog, float *latx);
int gpuchonkpfmoeready(void);
void gpuchonkpfmoedma(int slotbuf, int nexp, void **w1ptrs, void **w2ptrs,
	void (*parcopy)(unsigned char *dst, int e0, int e1, void **w1, void **w2, long long str, long long w1b));
void gpuchonkpfmoerun(int sessid, int layer, int slotbuf, int nt, int nact, int topk,
	int *act, int *eoff, int *ecnt, int *etok, float *ewt, int *tslot);
void gpuchonkpfmoebegin(int nt, int nact, int topk, int *act, int *eoff, int *ecnt,
	int *etok, float *ewt, int *tslot, int *tile_ai, int *tile_jb, int ntiles);
void gpuchonkpfmoewave(int slotbuf, int abase, int tbase, int ntiles_w, int pair0, int npairs_w);
void gpuchonkpfmoefinish(int layer, int nt, int topk);
void gpuchonklamqpfmoe(int sessid, int layer, int nt, int nact, int topk,
	int *act, int *eoff, int *ecnt, int *etok, float *ewt, int *tslot,
	void **w1ptrs, void **w2ptrs, int *rates);
void gpuchonkpfmoesync(void);
void gpuchonkpfstats(double *dmatot, double *dmawait, double *dmacopy, double *dmaenq,
	double *runtot, double *runq1, double *runw1, double *runq2, double *runw2, double *runred, double *runpost);
void gpuchonkpfmoepost(int sessid, int layer, int nt, float *latsum);
void gpuchonkpfend(int sessid, int nt);
void gpuchonkpffree(void);
