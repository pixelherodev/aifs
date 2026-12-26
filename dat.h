typedef struct AI AI;
typedef struct LayerWeights LayerWeights;
typedef struct AIRunState AIRunState;
typedef struct AISession AISession;
typedef struct AISessionConfig AISessionConfig;
typedef struct AISessionSnapshot AISessionSnapshot;
typedef struct Tensor Tensor;
typedef struct HyperConn HyperConn;
typedef struct Chunk Chunk;
typedef struct Res Res;
typedef struct Barrier Barrier;
typedef struct HeapCand HeapCand;
typedef struct ThreadMetric ThreadMetric;
typedef struct WallMetric WallMetric;
typedef struct PaddedSS PaddedSS;
typedef struct ThreadBounds ThreadBounds;
typedef struct ParallelPool ParallelPool;
typedef struct Kernels Kernels;
typedef struct V3XAct V3XAct;
typedef struct V3ActLut V3ActLut;

#define AIMAGIC 0x49414f4e
#define MTPMAGIC 0x4d414f4e /* "NOAM": standalone MTP/drafter sidecar */
#define KVKROWBYTES(d) (((vlong)(d) >> 1) + 4)
#define KVVROWBYTES(d) (((vlong)(d) >> 1) + 4)
#define PREFILLABORT -2	/* aiprefill: stop requested between chunks; not a failure */

#ifndef KVPREC_ENUM
#define KVPREC_ENUM
enum {
	KVQUANT,
	KVBF16,
};
#endif

enum {
	DRAFTER_MTP = 0,
	DRAFTER_DFLASH2 = 1,
	DFLASH_MAX_TAPS = 16,
	DFLASH_MAX_BLK = 16,
	DFLASH_MAX_TOPK = 32,
};

typedef struct DFlashLayer DFlashLayer;
typedef struct DFlashModel DFlashModel;

enum {
	MAXTHREADS = 32,
};

enum {
	AQWEN2 = 1,
	AQWEN3,
	AQWEN35,
	AQWEN4,
	ACHONK,
};

enum {
	F32,
	F16,
	BF16,
	I32,
	I8,
	Q8_K64,
	Q4_K128,
	Z7_K128,
	D2_5H_K64,
	MXFP4,
	Q4_G64,
	LM6,
	RTR1,
	RTR1P25,
	RTR1P5,
	RTR1P75,
	RTR2,
	RTR2P25,
	RTR2P5,
	Nkind
};

enum {
	LAYER_FULL_ATTN,
	LAYER_LINEAR_ATTN,
	LAYER_DENSE_FFN,	/* ACHONK: FFN-only layer, no attention block (pattern '-') */
};

enum {
	MOERENORM_NSIGMOID = 0,	/* chonk renorm_strategy "NORMALIZED_SIGMOID" */
};

enum {
	PLE_BF16 = 0,
	PLE_Q8K32,
	PLE_Q4K32,
	PLEHDRBYTES = 4096,
};

#pragma pack on
struct Tensor {
	int kind;
	int rows;
	int cols;
	void *data;
	ushort *d;
	Tensor *shards;
	int gpuid;
	u32int seed;
};
#pragma pack off

struct HyperConn {
	Tensor hcnorm;
	Tensor wdown;
	Tensor wup;
	Tensor winject;
};

struct LayerWeights {
	int type;
	Tensor plekey, pleval, pleconvw, plenormconv, plenormkey, plenormquery;
	Tensor rmsattweight;
	HyperConn attnhc;
	Tensor wq, wk, wv, wo;
	Tensor q_norm, k_norm;
	Tensor idxqk, idxqnorm, idxknorm;
	Tensor bq, bk, bv;

	Tensor in_proj_qkv, in_proj_z, in_proj_a, in_proj_b;
	Tensor conv1d_w, dt_bias, A_log, lin_norm;
	Tensor out_proj;

	Tensor rmsffnweight;
	HyperConn mlphc;
	Tensor w1, w3, w2;
	int is_moe;
	Tensor gate;
	Tensor *ew1, *ew3;
	Tensor *ew2;
	Tensor shared_gate, sharedw1, sharedw3, shared_w2;

	/* ACHONK. Checkpoint keys that map onto fields above are not re-declared:
	 * attention_norm.weight -> rmsattweight, ffn_norm.weight -> rmsffnweight,
	 * norm.weight -> rmsfinalweight, output.weight -> wcls, gate.weight -> gate,
	 * ffn.ffn.w{1,2} -> w1/w2 (no w3: squared relu has no gate leg),
	 * * layers' attention.{wq,wk,wv,wo} -> wq/wk/wv/wo. */
	Tensor wr_aread, wr_awrite, wr_aretain;	/* attention_connection.*_logit [3] */
	Tensor wr_fread, wr_fwrite, wr_fretain;	/* ffn_connection.*_logit [3] */
	Tensor gdp_qconv, gdp_kconv, gdp_vconv;	/* attention.{q,k,v}_conv1d (GDP) */
	Tensor gdp_alog, gdp_dtbias;		/* attention.decay.{A_log,dt_bias} */
	Tensor gdp_wbeta, gdp_wdecay, gdp_wq, gdp_wk, gdp_wv;
	Tensor gdp_wo, gdp_wogate, gdp_onorm;
	Tensor dsa_knormw, dsa_knormb, dsa_qinw, dsa_qinb;	/* indexer norms (weight+bias) */
	Tensor dsa_wproj, dsa_wk, dsa_wqb;
	Tensor lat_prenorm, lat_reader, lat_biases, lat_down, lat_up, lat_norm;
	Tensor shr_w1, shr_w2;		/* shared expert (no w3, no gate) */
	Tensor *mxw1, *mxw2;		/* nexperts MXFP4 routed experts */
};

struct DFlashLayer {
	Tensor input_norm;
	Tensor attn_conv_base;
	Tensor attn_conv_proj;
	Tensor wq, wk, wv, wo;
	Tensor q_norm, k_norm;
	Tensor post_attn_norm;
	Tensor mlp_conv_base;
	Tensor mlp_conv_proj;
	Tensor w1, w3, w2;
};

struct DFlashModel {
	u32int nlayers;
	u32int dmodel, dff, nheads, nkvheads, dhead;
	u32int sliding_window, block_size, mask_token_id;
	u32int conv_k, conv_group_size;
	u32int selector_rank, selector_top_k;
	u32int ntargetlayers, is_causal;
	float rope_theta, rmsnorm_eps;
	u32int target_layer_ids[DFLASH_MAX_TAPS];
	float ropeinvf[128];

	Tensor fc;
	Tensor hidden_norm;
	Tensor norm;
	Tensor sel_hproj;
	Tensor sel_pred;
	Tensor sel_succ;
	DFlashLayer *layers;
};

struct AI {
	uchar *buf;
	int nshards;

	u32int arch;
	u32int dmodel, dff, nlayers, nheads, nkvheads, dhead, nvocab, maxseq;
	vlong krowb, vrowb;	/* mode-aware KV row bytes (bf16: 2*dhead); set after aiload */
	u32int bos, eos, imstart, imend, thinkstart, thinkend;
	float rmsnormε, ropeθ, reppen, topp, °;
	u32int topk;
	u32int pretokflags, nstrpool, nmerges, ntensors, tiedembed;

	u32int linear_conv_dim, linear_val_dim, linear_nvheads, linear_kernel, linear_d_v;
	u32int nexperts, nexperts_used, moe_dff, norm_topk_prob;
	uchar layer_types[128];
	uchar layer_moe[128];
	float partial_rotary_factor;
	u32int ropedim;
	u32int attn_output_gate, shared_dff, mtp_nlayers;
	u32int specstart;
	u32int clssplit;

	u32int hccount, hclowrank;
	u32int idxnheads, idxkvheads, idxheaddim, idxcompress, idxbudget;
	u32int pleembeddim, pleconvk, plengram, pleheads, plenshards, pletotalrows, plerowdim;
	uchar layerple[128];
	u64int plemult[8];
	u64int pleoffsets[32];
	u64int plevocabs[32];
	int plefd;
	uchar *plemap;
	uvlong plemapsz;
	int plekind;
	u32int plerowbytes;
	int plelayer;

	/* ACHONK header block (v4; zero for every earlier arch). The per-sublayer
	 * wide-residual logits are tensors, not header scalars: 72 layers x 3 logits
	 * x 3 streams would not fit the 4096-byte header alongside the PLE arrays. */
	u32int nresiduals;
	u32int gdp_nqkheads, gdp_nvheads, gdp_dk, gdp_dv, gdp_convk, gdp_nhouseholder;
	u32int dsa_topk, dsa_nheads, dsa_dhead, dsa_nope;
	u32int moe_latentdim, moe_renorm;
	float dsa_normeps, moe_routedscale, sqreluclamp;
	u32int ch_quantfmt;		/* 0 = MXFP4 lossless, 1 = LAMQ mixed (q4_g64/lm6/rtr*) */
	Tensor ch_cblm6, ch_cbrtr;	/* LAMQ codebooks (F16 [1,64] and [1,4096]) */
	int ch_fullidx[128], ch_gdpidx[128];
	int ch_nfull, ch_ngdp;

	char *strpool;
	u32int *tokoff;
	u32int *csroff;
	uchar *merges;
	u32int *bytetotok;

	Tensor tokenembeddingtable;
	Tensor rmsfinalweight;
	Tensor wr_readout;	/* ACHONK wide_residual_readout.read_logit [3] */
	HyperConn hcmix;
	Tensor wcls;
	Tensor wclslo;
	Tensor wclshi;
	LayerWeights *layers;

	Tensor mtp_pre_fc_norm_embed;
	Tensor mtp_pre_fc_norm_hidden;
	Tensor mtp_fc;
	Tensor mtp_norm;
	Tensor mtpfcembed;
	Tensor mtpfchidden;
	HyperConn mtphcmix;
	LayerWeights *mtp_layers;
	DFlashModel *dflash;

	// Precomputed on startup to improve performance. Deterministic across model fields,
	// no need to compute it per session let alone per step!
	float *ropecos;
	float *ropesin;
	int gpuropecos;
	int gpuropesin;
};

#ifndef MOE_CHUNK
#define MOE_CHUNK 65536
#endif
#ifndef GEMM_CHUNK
#define GEMM_CHUNK 64
#endif

struct AIRunState {
	Tensor x;
	Tensor xb, xb2;
	Tensor q, k, v, qg;
	Tensor hb, hb2;
	Tensor logits;
	Tensor moe_logits;
	Tensor moe_hb;
	int *moe_idx;
	float *moe_w;
	u16int *moe_utok;
	uchar *moe_uslot;
	int *moe_uexp;
	int *moe_ucnt;
	int moe_nu;
	Tensor hcx;
	Tensor hcnormed;
	Tensor hcmid;
	Tensor hcgate;
	Tensor hcinj;
	Tensor pleemb;
	Tensor idxqk;
	float *idxscores;
	int *idxtopblk;
	uchar *xbq8;
	uchar *w2q8;
	uchar *xblut;
	uchar *w2lut;
	float *attno;
	float *attnml;
	Tensor gdn_qkv, gdn_z, gdn_b, gdn_a, gdn_y;
	uchar *gdn_yq8;
	Tensor gdn_state, gdn_conv;
	int nfull, nlinear;
	int full_idx[128];
	int gdn_idx[128];
	int moe_batch_cnt;
	float shared_gate_val[MOE_CHUNK];
	float *dftaps;
};

struct AISessionConfig {
	float °, topp, reppen, moetau;
	int topk, nthreads, maxsteps;
	int nothink;
	int effort;	/* ACHONK: 0=default, 1=low, 2=high, 3=max */
	int phasesplit;
	int kvprec;
	char *model, *sysprompt;
};

struct Chunk {
	char *p;
	int len;
};

enum {
	MTP_MAX_DRAFT = 8,
	MTP_CHUNK = 256,
	REPPEN_WIN = 64,
};

struct AISession {
	AI *ai;
	AISessionConfig config;

	u32int pos;
	int abort;	/* fs layer sets to break a long prefill; checked between chunks, since a chunk's forward pass can't be interrupted */

	Tensor kcache, vcache;
	AIRunState state;

	Chunk *chunks;

	void *kcache_raw;
	void *vcache_raw;
	void *gdnstate_raw;
	void *gdnconv_raw;

	Tensor mtp_kcache, mtp_vcache;
	void *mtp_kcache_raw;
	void *mtp_vcache_raw;
	float *mtp_h;
	int mtp_h_valid;
	int mtp_pos;
	int dflash_ctx_pos;
	u16int *dfkcache;
	void *dfkcache_raw;
	u16int *dfvcache;
	void *dfvcache_raw;
	u32int *tokhist;
	int tokhiststart;
	int tokhistlen;
	int ngramskip;
	int inthink;
	int mtp_k;
	int mtp_fixed;
	int draftvocab;
	int mtpbypass;
	float mtp_ema_acc;
	u32int mtp_queue[MTP_MAX_DRAFT + 1];
	int mtp_qhead;
	int mtp_qtail;
	u32int mtp_pending_tok;
	int mtp_has_pending;
	float *verify_logits;
	float *mtp_fc_in;
	float *gdn_state_bak;
	float *gdn_conv_bak;
	float *pleconv;
	void *pleconvraw;
	float *pleconvbak;
	u32int pletokhist[8];
	u32int plehistbak[MTP_MAX_DRAFT][8];
	u16int *idxkblk;
	void *idxkblkraw;
	float *idxkraw;
	void *idxkrawraw;
	float *idxkrawbak;
	u16int *mtpidxkblk;
	void *mtpidxkblkraw;
	float *mtpidxkraw;
	void *mtpidxkrawraw;
	float *mtpidxkrawbak;
	vlong mtp_drafted;
	vlong mtp_accepted;
	vlong mtp_drafted_pos[MTP_MAX_DRAFT];
	vlong mtp_accepted_pos[MTP_MAX_DRAFT];

	u32int rep_hist[REPPEN_WIN];
	int rep_len;
	int rep_pos;
	u64int rng_state;
	int gpusessid;
	int maxseq;

	/* ACHONK session state (allocated lazily in chonk.c). */
	float *ch_kcache, *ch_vcache, *ch_idxcache;
	float *ch_gdpstate, *ch_gdpconv;
	float *ch_wrstreams;
	int ch_capseq;
	float *ch_mtpkcache, *ch_mtpvcache, *ch_mtpidxcache;
	int ch_mtpcapseq;
	float *ch_mtph, *ch_mtpwr;
	int ch_mtph_valid;
};

struct AISessionSnapshot {
	u32int pos;
	float *gdnstate;
	vlong statesize;
	float *gdnconv;
	vlong convsize;
	float *pleconv;
	vlong pleconvsize;
	u32int pletokhist[8];
	float *idxkraw;
	vlong idxkrawsize;
	float *mtpidxkraw;
	vlong mtpidxkrawsize;
	float *mtp_h;
	vlong mtp_hsize;
	int mtp_h_valid;
	int mtp_pos;
	u32int rep_hist[REPPEN_WIN];
	int rep_len;
	int rep_pos;
	int sbrkalloc;
};

struct Res {
	ulong ax, bx, cx, dx;
};

enum {
	PRETOK_CONTRACT   = (1<<0),
	PRETOK_LETTERS    = (1<<1),
	PRETOK_NUM1       = (1<<2),
	PRETOK_NUM3       = (1<<3),
	PRETOK_PUNCT      = (1<<4),
	PRETOK_NEWLINE    = (1<<5),
	PRETOK_SPACETRAIL = (1<<6),
	PRETOK_SPACE      = (1<<7),
	PRETOK_BYTE_LEVEL = (1<<8),
	PRETOK_LETTERSM      = (1<<9),
	PRETOK_PUNCTM        = (1<<10),
	PRETOK_IGNORE_MERGES = (1<<11),
	PRETOK_RAWBYTE      = (1<<12),	/* tekken: vocab[0..255] are raw bytes; decode emits token bytes verbatim, no ByteLevel inverse */
	PRETOK_TKUPLOW      = (1<<13),	/* tekken v15 pretok branches */
	PRETOK_TKLOWUP      = (1<<14),
	PRETOK_TKNUM3G      = (1<<15),
	PRETOK_TKNUM2       = (1<<16),
	PRETOK_TKPUNCT      = (1<<17),

	PRETOK_KNOWN = PRETOK_CONTRACT | PRETOK_LETTERS | PRETOK_NUM1 |
	               PRETOK_NUM3 | PRETOK_PUNCT | PRETOK_NEWLINE |
	               PRETOK_SPACETRAIL | PRETOK_SPACE | PRETOK_BYTE_LEVEL |
	               PRETOK_LETTERSM | PRETOK_PUNCTM | PRETOK_IGNORE_MERGES |
	               PRETOK_RAWBYTE | PRETOK_TKUPLOW | PRETOK_TKLOWUP |
	               PRETOK_TKNUM3G | PRETOK_TKNUM2 | PRETOK_TKPUNCT,
};

struct Barrier {
	volatile u32int releasesense;
	uchar padrel[64 - sizeof(u32int)];
};

struct HeapCand {
	float v;
	u32int id;
};

struct ThreadMetric {
	uvlong cyclesq;        /* Wq MatMul */
	uvlong cyclesk;        /* Wk MatMul */
	uvlong cyclesv;        /* Wv MatMul */
	uvlong cycleswo;       /* Output MatMul (Wo) */
	uvlong cyclesrouter;   /* MoE Router Gate MatMul */
	uvlong cyclesswiglu;   /* Up/Gate MatMuls (W1, W3) */
	uvlong cyclesw2;       /* FFN Down MatMul (W2) */
	uvlong cyclescls;      /* Vocabulary Logits MatMul (Wcls) */
	uvlong cyclesattn;     /* Core Attention Math (attndot, softmax, attnacc) */
	uvlong cyclesattndot;     /* Core Attention Math (attndot, softmax, attnacc) */
	uvlong cyclesattnsm;     /* Core Attention Math (attndot, softmax, attnacc) */
	uvlong cyclesattnacc;     /* Core Attention Math (attndot, softmax, attnacc) */
	uvlong cyclesropenorm; /* RoPE & Head Norm/Bias Math */
	uvlong cyclesact;      /* SwiGLU Activation Function Math */
	uvlong cyclesres;      /* Residual Vector Additions */
	uvlong cyclesnorm;     /* Layer RMSNorms */
	uvlong cyclesgdnproj;  /* GDN Projections (in_proj_qkv/z/b/a) */
	uvlong cyclesgdnconv;  /* GDN Causal Conv1d + SiLU */
	uvlong cyclesgdnrec;   /* GDN Recurrence + Gated RMSNorm */
	uvlong cyclesgdnout;   /* GDN Output MatMul (out_proj) */
	uvlong cyclesgpu;      /* GPU Spine / Wcls Wait (Thread 0) */

	/* Fine-grained barrier synchronization metrics */
	uvlong syncnormred;   /* Wait time during RMSNorm reduction */
	uvlong syncnorm;      /* Wait time after RMSNorm */
	uvlong syncproj;      /* Wait time after Wq/Wk/Wv projections */
	uvlong syncropenorm;  /* Wait time after RoPE & Head Norm */
	uvlong syncattncore;  /* Wait time after Attn Core Math */
	uvlong syncrouter;    /* Wait time after MoE Router Gate */
	uvlong syncswiglu;    /* Wait time after SwiGLU activation math */
	uvlong syncffn;       /* Wait time after FFN Down (W2) */
	uvlong synccls;       /* Wait time after Logits MatMul (Wcls) */
	uvlong syncgdnproj;   /* Wait time after GDN Projections */
	uvlong syncgdnconv;   /* Wait time after GDN Conv1d + SiLU */
	uvlong syncgdnrec;    /* Wait time after GDN Recurrence */
	uvlong syncgpu;       /* Worker barrier wait during GPU phases */
	/* 34 uvlong fields = 272 bytes; pad to 320 (5 cache lines) so adjacent
	 * ThreadMetric entries in pool.metrics[] never share a cache line. */
	uchar pad[48];
};

/* count of the leading uvlong counters in ThreadMetric (pad excluded);
 * the per-thread metrics CSV columns map onto these, in order. */
#define NTHREADMETRICS ((sizeof(struct ThreadMetric) - sizeof(((struct ThreadMetric*)0)->pad)) / sizeof(uvlong))

struct WallMetric {
	vlong norm;
	vlong qkv;
	vlong ropenorm;
	vlong attn;
	vlong attnsync;
	vlong wo;
	vlong router;
	vlong w13;
	vlong w2;
	vlong cls;
	vlong gdn_proj;
	vlong gdn_conv;
	vlong gdn_rec;
	vlong gdn_out;
	vlong embed;
	vlong mtp_fc;
	vlong dflash;
	vlong gpuattn;
	vlong gpugdn;
	vlong gpucls;
	vlong gpumtpfc;
	vlong gpuhotmoe;
	vlong moehook;
	vlong moecommit;
	vlong moepromo;
	vlong ple;
	vlong stepdecode;
	vlong stepverify;
	vlong stepmtp;
	vlong bytes_embed;
	vlong bytes_norm;
	vlong bytes_qkv;
	vlong bytes_ropenorm;
	vlong bytes_wo;
	vlong bytes_gdn_proj;
	vlong bytes_gdn_conv;
	vlong bytes_gdn_conv_state;
	vlong bytes_gdn_rec;
	vlong bytes_gdn_rec_state;
	vlong bytes_gdn_out;
	vlong bytes_router;
	vlong bytes_w13;
	vlong bytes_w2;
	vlong bytes_cls;
	vlong bytes_mtp_fc;
	vlong bytes_attn;
	vlong bytesgpuattn;
	vlong bytesgpugdn;
	vlong bytesgpushared;
	vlong bytesgpucls;
	vlong bytesgpumtpfc;
	vlong bytesgpuhotmoe;
	vlong bytesgpukv;
	vlong bytesgpugdnstate;
};

struct PaddedSS {
	float ss[16];
};

struct ThreadBounds {
	int r0, r1;
	int q0, q1;
	int kv0, kv1;
	int ffnr0, ffnr1;
	int moeffnr0, moeffnr1;
	int sharedr0, sharedr1;
	int h0, h1;
	int kvh0, kvh1;
	int gdn_qkv0, gdn_qkv1;
	int gdn_z0, gdn_z1;
	int gdn_conv_r0, gdn_conv_r1;
	int gdn_h0, gdn_h1;
	int gate0, gate1;
	int hcdown0, hcdown1;
	int hcup0, hcup1;
	int clsa0, clsa1;
	int clsb0, clsb1;
};

enum {
	TASK_FORWARD = 0,
	TASK_MTP = 1,
	TASK_WARMUP = 2,
	TASK_LOAD = 3,
	TASK_DFCTX = 4,
	TASK_DFDRAFT = 5,
	TASK_CHONK = 6,
};

enum {
	MAXBATCH = 8,
	MAXSPECBATCH = 8,
	MAXBATCHTOK = 64,
	TOKBUDGET = 16,
	PREFILL_CHUNK = MOE_CHUNK,
	PREFILLCOLDCHUNK = 256,
	/* Interleaved prefill quantum: keep chunks small so a queued decode session
	 * gets a step between prefill chunks instead of waiting a full 256-token
	 * chunk (the prefill/decode speed cliff). */
	PREFILLINTERLEAVE = 64,
};

struct ParallelPool {
	int nthreads;
	int nactive;
	volatile int isgenerating;

	volatile u32int taskgen;
	volatile u32int donegen[MAXTHREADS];

	AISession *session;
	u32int *tokens;
	int ntokens;
	u32int startpos;
	float *logitsout;
	/* Set by the serving scheduler when a prefill chunk runs with decode
	 * sessions queued, so the GPU final step throttles MoE promote bursts. */
	int prefillinterleave;
	int prefillmore;

	int batchn;
	int batchspec;
	AISession *batchsess[MAXBATCH];
	int batchpos[MAXBATCH];
	int batchntok[MAXBATCH];
	float *batchlogits;

	int taskmode;
	int verify_mode;
	int mtp_prefill;
	int draftvocab;
	int gpuargmax;
	int gpuwantp1;
	volatile int gpucpulayer;
	long moecoldnext;
	int moecoldord[512];
	int pledone;
	int gpuargmaxout[MAXBATCHTOK];
	float gpup1out;
	float gputopkv[MAXBATCHTOK * 256];
	int gputopki[MAXBATCHTOK * 256];
	float *mtp_h_in;
	float *mtp_h_out;
	float *verify_logits;

	AISession **dfsess;
	float *dfxembed;
	int *dfpos;
	int *dfntok;
	int *dftokoff;
	int dfnbatch;
	int dftot;
	float *dfpredh;
	float *dftopkv;
	int *dftopki;

	PaddedSS rmsss[MAXTHREADS];
	float rmsscale[16];
	int rmsnbatch;

	Barrier bar;
	/* 64-byte aligned: with 320-byte entries the array base must be a cache
	 * line multiple, else pool's default 8-byte alignment can leave adjacent
	 * entries sharing a boundary line. */
	ThreadMetric metrics[MAXTHREADS] __attribute__((aligned(64)));
	WallMetric wall;
	ThreadBounds bounds[MAXTHREADS];
};

enum {
	ACT_NONE  = 0,
	ACT_V3Q8  = 1,
	ACT_V3LUT = 2,
};

enum {
	M_EMBED,
	M_QKV,
	M_ROPENORM,
	M_ATTNCORE,
	M_WO,
	M_GDNPROJ,
	M_GDNCONV,
	M_GDNREC,
	M_GDNOUT,
	M_ROUTER,
	M_MOEW13,
	M_MOEW2,
	M_W13,
	M_W2,
	M_CLS,
	M_MTPFC,
	M_GPUGDN,
	M_GPUATTN,
	M_GPUSHARED,
	M_GPUCLS,
	M_GPUMTPCLS,
	M_GPUMTPFC,
	M_GPUMOE,
};

struct Kernels {
	int avx2;
	int avx512vnni;
	int avx512bf16;
	void (*gemv[Nkind])(Tensor *out, Tensor *w, Tensor *x);
	void (*rmsnorm[Nkind])(Tensor *out, Tensor *in, Tensor *w, float scale);
	void (*vecadd[Nkind])(Tensor *dst, Tensor *src);
	void (*vecaddscaled)(float *dst, float *src, int n, float scale);
	float (*vecsumsq[Nkind])(Tensor *src);
	void (*swiglu)(Tensor *out, Tensor *in);
	void (*rope)(Tensor *w, float *cosp, float *sinp);
	void (*gdnconv)(float *qkv, float *cs, float *cw, vlong convdim, vlong r0, vlong r1, vlong K);
	void (*gdnhead)(float *S, float *q, float *k, float *v, float *z, float *gnorm, float *y, vlong dk, vlong dv, float decay, float beta, float eps);
	void (*gdnchunk)(float *S, float *q, float *k, float *v, float *y, vlong dk, vlong dv, vlong j0, float decay, float beta);
	void (*copynt)(void *dst, void *src, int nbytes);
	void (*attndotkv4gqa)(float *scores, float **qs, uchar *kbase, int nq, int npos, int dhead, float scale);
	void (*attnacckv4gqa)(float **outs, uchar *vbase, float *probs, int nq, int npos, int dhead);
	float (*attnsmvec)(float *p, int n, float mval);
};

typedef struct GpuOps GpuOps;
struct GpuOps {
	int  (*init)(schar *q4sub, float *log5e8);
	int  (*active)(void);
	int  (*supports)(int kind, int rows, int cols);
	int  (*upload)(int kind, int rows, int cols, int gsize, int ngroups, void *src, vlong blkbytes, vlong totbytes);
	int  (*uploadfd)(int kind, int rows, int cols, int gsize, int ngroups, int fd, vlong foff, vlong blkbytes, vlong totbytes, void *buf, vlong bufsz);
	void (*stats)(vlong *vrambytes, int *ntensors);
	void (*moecachestats)(char *buf, int sz);
	vlong (*moehwns)(int reset);
	void (*profreset)(int full);
	void (*profformat)(char *buf, int sz, vlong ngen, double genms);
	void (*loadaux)(AI *ai);
	void (*sessinit)(AISession *s, int nfull, int nlinear);
	int  (*sessrestore)(AISession *s);
	void (*sessreset)(AISession *s);
	void (*sessfree)(AISession *s);
	int  (*snapsave)(AISession *s, AISessionSnapshot *snap);
	int  (*snaprestore)(AISession *s, AISessionSnapshot *snap);
	int  (*snapkvsave)(AISession *s, uchar *kv, uchar *mtpkv, int npos, int mtpnpos);
	int  (*snapkvrestore)(AISession *s, uchar *kv, uchar *mtpkv, int npos, int mtpnpos);
	void (*gdncommit)(AISession *s, int slot, int rollbackaux);
	void (*gdncommitslot)(AISession *s, int bslot, int slot, int rollbackaux);
	void (*mtpidxsync)(AISession *s, int restore);
	int  (*spineready)(AISession *s);
	int  (*mtpready)(AISession *s);
	int  (*forward)(AISession *s, int tid, int nactive, int *localsense);
	int  (*mtpfc)(AISession *s, int tid, int nactive, int *localsense);
	int  (*mtp)(AISession *s, int tid, int nactive, int *localsense);
	int  (*dflashready)(AISession *s);
	void (*dflashctx)(AISession *s, int startpos, int ntok);
	void (*dflashctxbatch)(AISession **sess, int *startpos, int *ntoks, int *tokoffs, int nbatch, int tot);
	void (*dflashdraft)(AISession *s, float *xembed, int ctxpos, int blk, float *predhout, float *topkv, int *topki);
	void (*dflashdraftbatch)(AISession **sess, float *xembed, int *ctxpos, int *blks, int nbatch, float *predhout, float *topkv, int *topki);
};

extern ParallelPool pool;
extern Kernels kernels;
extern GpuOps gpu;
extern void (*mwait)(volatile u32int *addr, u32int target);

struct V3XAct {
	float d[2];
	int xsum[2];
	schar qs[128];
	uchar ax[128];
};

struct V3ActLut {
	int cols;
	int pad[3];
	float d[64];
	schar lut[2048 * 16];
};
