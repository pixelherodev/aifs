#include <u.h>
#include <libc.h>
#include <thread.h>
#include <fcall.h>
#include <json.h>
#include "dat.h"
#include "fns.h"

static void
usage(void)
{
	fprint(2, "usage: ai/safetensors [-q lossless|balanced|speed|compact|f32|<kind>] [-M q8|q4|q3] [-P out.ple] [-p q4|q8|bf16] [-t threads] [-S out.mtp] <model source> [name]\n");
	threadexitsall("usage");
}

enum {
	QMODEF32 = 0,
	QMODELOSSLESS,
	QMODEBALANCED,
	QMODESPEED,
	QMODECOMPACT,
	QMODEFIXED,
	QMODEAUTO = -1,
};

enum {
	MTPQ8 = 0,
	MTPQ4,
	MTPQ3,
};

AI ai;
char *inpath, *outpath, *pleout;
char *prefix = "model";
static int quantkind = Q8_K64;
static int quantmode = QMODELOSSLESS;
static int mtpmode = MTPQ4;
static int mtpexplicit = 0;
static int plekind = PLE_Q4K32;
static int nworkers = 16;
static char *mtpsidecar = nil;

static void
expect(int cond, char *fmt, ...)
{
	va_list arg;
	char buf[256];

	if(!cond){
		va_start(arg, fmt);
		vsnprint(buf, sizeof buf, fmt, arg);
		va_end(arg);
		sysfatal("%s", buf);
	}
}

static void
jsonexpecttype(JSONEl *e, int t)
{
	expect(e != nil && e->val != nil, "missing JSON element %s", e ? e->name : "nil");
	expect(e->val->t == t, "type mismatch at %s", e->name);
}

static void
jsonexpectstr(JSONEl *e, char *want)
{
	jsonexpecttype(e, JSONString);
	expect(strcmp(e->val->s, want) == 0, "%s: expected '%s', got '%s'", e->name, want, e->val->s);
}

static struct { char *name; int mode; int kind; } quantopts[] = {
	{"f32",      QMODEF32,      F32},
	{"lossless", QMODELOSSLESS, Q8_K64},
	{"balanced", QMODEBALANCED, Q4_K128},
	{"speed",    QMODESPEED,    Z7_K128},
	{"compact",  QMODECOMPACT,  D2_5H_K64},
	{"q8_k64",   QMODEFIXED,    Q8_K64},
	{"q4_k128",  QMODEFIXED,    Q4_K128},
	{"z7_k128",  QMODEFIXED,    Z7_K128},
	{"d2_5h_k64", QMODEFIXED,   D2_5H_K64},
};

static struct { char *name; int mode; } mtpopts[] = {
	{"q8", MTPQ8},
	{"q4", MTPQ4},
	{"q3", MTPQ3},
};

static struct { char *name; int kind; } pleopts[] = {
	{"q4",   PLE_Q4K32},
	{"q8",   PLE_Q8K32},
	{"bf16", PLE_BF16},
};

static void
argparse(int argc, char **argv)
{
	char *qstr, *mstr, *pstr;
	int i;

	ARGBEGIN {
	case 'q':
		qstr = EARGF(usage());
		for(i = 0; i < nelem(quantopts); i++){
			if(cistrcmp(qstr, quantopts[i].name) == 0){
				quantmode = quantopts[i].mode;
				quantkind = quantopts[i].kind;
				break;
			}
		}
		if(i == nelem(quantopts))
			sysfatal("unsupported quantization type: %s", qstr);
		break;
	case 'M':
		mstr = EARGF(usage());
		for(i = 0; i < nelem(mtpopts); i++){
			if(cistrcmp(mstr, mtpopts[i].name) == 0){
				mtpmode = mtpopts[i].mode;
				mtpexplicit = 1;
				break;
			}
		}
		if(i == nelem(mtpopts))
			sysfatal("unsupported MTP quantization type: %s", mstr);
		break;
	case 'P':
		pleout = EARGF(usage());
		break;
	case 'p':
		pstr = EARGF(usage());
		for(i = 0; i < nelem(pleopts); i++){
			if(cistrcmp(pstr, pleopts[i].name) == 0){
				plekind = pleopts[i].kind;
				break;
			}
		}
		if(i == nelem(pleopts))
			sysfatal("unsupported PLE quantization type: %s", pstr);
		break;
	case 't':
		nworkers = atoi(EARGF(usage()));
		if(nworkers < 1)
			nworkers = 1;
		if(nworkers > 64)
			nworkers = 64;
		break;
	case 'S':
		mtpsidecar = EARGF(usage());
		break;
	default:
		usage();
	} ARGEND

	if(mtpsidecar != nil && mtpsidecar[0] == '\0')
		sysfatal("empty -S sidecar path");

	if(pleout != nil || mtpsidecar != nil){
		if(argc != 1 && argc != 2)
			usage();
		inpath = argv[0];
		outpath = (argc == 2) ? argv[1] : nil;
	} else {
		if(argc != 2)
			usage();
		inpath = argv[0];
		outpath = argv[1];
	}
}

static void
inpathresolve(void)
{
	int fd;

	fd = pathopen("/lib/ai/safetensors", &inpath, "config.json");
	if(fd < 0)
		fd = pathopen("/lib/ai/safetensors", &inpath, "params.json");
	if(fd < 0)
		sysfatal("unable to find valid model directory or config.json/params.json for %s", inpath);
	close(fd);
}

static void
modelinit(void)
{
	memset(&ai, 0, sizeof(ai));
	ai.arch = (u32int)-1;
	ai.° = -1;
	ai.reppen = -1;
	ai.partial_rotary_factor = 1.0f;
}

enum {
	CArch, CBos, CEos, CDHead, CHiddenAct, CDmodel, CDff, CMaxNSeq,
	CModelType, CNHeads, CNLayers, CNKVHeads, CRmsNormε, CRopeθ, CRopeFactor, CTiedEmbed, CNVocab,
	CBool, CDecSparse, CLinKernel, CLinDK, CLinNKH, CLinNVH, CLinDV,
	CMoeDff, CMtpLayers, CNExp, CNExpTok, CSharedDff,
	CHcCount, CHcLowrank, CIdxNHeads, CIdxKVHeads, CIdxHeadDim, CIdxCompress, CIdxBudget,
	CPleEmbedDim, CPleConvK, CPleNgram, CPleHeads, CPleNShards, COutputGateType
};

static int haslayertypes, nplelayers;
static u32int cfglinkernel, cfglindk, cfglinnkheads, cfglindv, cfglinnvheads;
static u32int cfgsparsestep;

#include "cfgtable.h"

static void
jsonfileload(char *which, JSON **out)
{
	char path[512], *buf;
	int fd, n;
	Dir *d;

	snprint(path, sizeof path, "%s/%s.json", inpath, which);
	fd = open(path, OREAD);
	expect(fd >= 0, "unable to open %s: %r", path);

	d = dirfstat(fd);
	expect(d != nil, "dirfstat failed on %s: %r", path);
	n = (int)d->length;
	free(d);
	expect(n > 0 && n <= 32 * 1024 * 1024, "%s.json size out of range: %d", which, n);

	buf = malloc(n + 1);
	expect(buf != nil, "oom reading %s.json", which);
	expect(readn(fd, buf, n) == n, "failed to read %s.json: %r", which);
	buf[n] = 0;
	close(fd);

	*out = jsonparse(buf);
	free(buf);
	expect(*out != nil && (*out)->t == JSONObject, "%s.json invalid or root is not an object", which);
}

static void
configsetarch(int arch)
{
	if(ai.arch == (u32int)-1)
		ai.arch = arch;
	else if(ai.arch != arch)
		sysfatal("conflicting architecture specifications in config.json");
}

static int
archfromstr(char *s)
{
	if(strstr(s, "Qwen4Exp") != nil || strstr(s, "qwen4_exp") != nil || strstr(s, "qwen4_moe") || strstr(s, "Qwen4") != nil) return AQWEN4;
	if(strstr(s, "Qwen2_5") != nil || strcmp(s, "qwen2_5") == 0 || strstr(s, "Qwen2") != nil || strcmp(s, "qwen2") == 0) return AQWEN2;
	if(strstr(s, "Qwen3_5") != nil || strstr(s, "qwen3_5") != nil) return AQWEN35;
	if(strstr(s, "Qwen3") != nil || strcmp(s, "qwen3") == 0|| strcmp(s, "qwen3_moe") == 0) return AQWEN3;
	return -1;
}

static void
configkeyset(JSONEl *e)
{
	u64int w[5];
	CfgEntry *k;
	int a, idx;
	JSONEl *el;

	if(strcmp(e->name, "text_config") == 0){
		jsonexpecttype(e, JSONObject);
		for(el = e->val->first; el != nil; el = el->next)
			configkeyset(el);
		return;
	}
	if(strcmp(e->name, "layer_types") == 0){
		jsonexpecttype(e, JSONArray);
		idx = 0;
		for(el = e->val->first; el != nil && idx < nelem(ai.layer_types); el = el->next){
			if(el->val != nil && el->val->t == JSONString){
				if(strcmp(el->val->s, "linear_attention") == 0)
					ai.layer_types[idx] = LAYER_LINEAR_ATTN;
				else
					ai.layer_types[idx] = LAYER_FULL_ATTN;
			}
			idx++;
		}
		haslayertypes = 1;
		return;
	}
	if(strcmp(e->name, "ple_layer_ids") == 0){
		jsonexpecttype(e, JSONArray);
		for(el = e->val->first; el != nil; el = el->next){
			expect(el->val != nil && el->val->t == JSONNumber, "ple_layer_ids element not number");
			idx = (int)el->val->n;
			expect((double)idx == el->val->n && idx >= 1 && idx <= nelem(ai.layerple), "ple_layer_id out of range: %g", el->val->n);
			ai.layerple[idx - 1] = 1;
		}
		return;
	}
	if(strcmp(e->name, "mtp") == 0){
		jsonexpecttype(e, JSONObject);
		for(el = e->val->first; el != nil; el = el->next){
			if(strcmp(el->name, "num_hidden_layers") == 0){
				jsonexpecttype(el, JSONNumber);
				if(ai.mtp_nlayers == 0)
					ai.mtp_nlayers = (u32int)el->val->n;
				else
					expect(ai.mtp_nlayers == (u32int)el->val->n, "conflicting mtp.num_hidden_layers");
			} else if(strcmp(el->name, "layer_types") == 0){
				JSONEl *lt;
				jsonexpecttype(el, JSONArray);
				for(lt = el->val->first; lt != nil; lt = lt->next){
					expect(lt->val != nil && lt->val->t == JSONString, "mtp.layer_types element not string");
					expect(strcmp(lt->val->s, "full_attention") == 0, "unsupported mtp.layer_types entry: %s", lt->val->s);
				}
			} else if(strcmp(el->name, "rope_theta") == 0){
				jsonexpecttype(el, JSONNumber);
				if(ai.ropeθ == 0.0f)
					ai.ropeθ = el->val->n;
			} else if(strcmp(el->name, "hybrid") == 0){
				jsonexpecttype(el, JSONBool);
			} else if(strcmp(el->name, "mtp_use_hidden_state_from_layer") == 0){
				expect(el->val != nil && (el->val->t == JSONNull || el->val->t == JSONNumber), "invalid mtp_use_hidden_state_from_layer");
			} else
				sysfatal("unrecognized key in config.json mtp: %s", el->name);
		}
		return;
	}
	if(strcmp(e->name, "mlp_only_layers") == 0){
		jsonexpecttype(e, JSONArray);
		for(el = e->val->first; el != nil; el = el->next)
			expect(el->val != nil && el->val->t == JSONNumber, "mlp_only_layers element not number");
		return;
	}
	if(strcmp(e->name, "rope_parameters") == 0){
		jsonexpecttype(e, JSONObject);
		for(el = e->val->first; el != nil; el = el->next){
			if(strcmp(el->name, "rope_theta") == 0){
				jsonexpecttype(el, JSONNumber);
				ai.ropeθ = el->val->n;
			} else if(strcmp(el->name, "partial_rotary_factor") == 0){
				jsonexpecttype(el, JSONNumber);
				ai.partial_rotary_factor = el->val->n;
			}
		}
		return;
	}

	memset(w, 0, sizeof w);
	strncpy((char*)w, e->name, 39);

	k = &config.table[((w[0] ^ w[1] ^ w[2] ^ w[3] ^ w[4]) * CFGHASH_MULT) >> CFGHASH_SHIFT];
	if(w[0] != k->w[0] || w[1] != k->w[1] || w[2] != k->w[2] || w[3] != k->w[3] || w[4] != k->w[4])
		sysfatal("unrecognized key in config.json: %s", e->name);

	if(k->flag == CBool){
		jsonexpecttype(e, JSONBool);
		if(k->ptr != nil)
			*(u32int*)k->ptr = (e->val->n != 0.0);
		return;
	}

	if(k->ptr != nil){
		if(k->flag & CFG_FLOAT)
			*(float*)k->ptr = e->val->n;
		else
			*(u32int*)k->ptr = (u32int)e->val->n;
		return;
	}

	switch(k->flag){
	case -1:
		break;
	case CArch:
		expect(e->val->t == JSONArray && e->val->first != nil && e->val->first->val->t == JSONString && e->val->first->next == nil, "invalid architectures JSON");
		a = archfromstr(e->val->first->val->s);
		expect(a >= 0, "unrecognized architecture: %s", e->val->first->val->s);
		configsetarch(a);
		break;
	case CModelType:
		jsonexpecttype(e, JSONString);
		a = archfromstr(e->val->s);
		expect(a >= 0, "unknown model_type: %s", e->val->s);
		configsetarch(a);
		break;
	case CHiddenAct:
		jsonexpecttype(e, JSONString);
		expect(strcmp(e->val->s, "silu") == 0, "unsupported hidden_act: %s", e->val->s);
		break;
	case COutputGateType:
		jsonexpectstr(e, "sigmoid");
		ai.attn_output_gate = 1;
		break;
	default:
		sysfatal("unhandled config flag %d for key %s", k->flag, e->name);
	}
}

/*
 * achonk (NemoChonk) configuration. The official checkpoint ships a megatron
 * params.json in place of config.json. Strict on everything the .ai header
 * depends on - a params change that invalidates an assumption dies here - but
 * the sections step 1 does not model (vision_encoder, mtp, quantization,
 * converted) are type-checked and skipped, per CHONK.md scope.
 */
static u32int achonkckpt[128];	/* engine layer -> checkpoint layer index */
static u32int achonkpatlen;	/* params.json n_layers */
static u32int achonkne;	/* E layers folded into their hosts */
static u32int tekkenbase;	/* first non-special token id (== num special tokens) */

static JSONEl *
jsonfind(JSONEl *first, char *key)
{
	JSONEl *e;

	for(e = first; e != nil; e = e->next)
		if(strcmp(e->name, key) == 0)
			return e;
	return nil;
}

static JSONEl *
listget(JSONEl *first, char *key, char *ctx)
{
	JSONEl *e = jsonfind(first, key);

	expect(e != nil, "params.json %s missing key: %s", ctx, key);
	return e;
}

static double
listnum(JSONEl *first, char *key, char *ctx)
{
	JSONEl *e = listget(first, key, ctx);

	jsonexpecttype(e, JSONNumber);
	return e->val->n;
}

static char *
liststr(JSONEl *first, char *key, char *ctx)
{
	JSONEl *e = listget(first, key, ctx);

	jsonexpecttype(e, JSONString);
	return e->val->s;
}

static int
listbool(JSONEl *first, char *key, char *ctx)
{
	JSONEl *e = listget(first, key, ctx);

	jsonexpecttype(e, JSONBool);
	return e->val->n != 0.0;
}

static void
listnull(JSONEl *first, char *key, char *ctx)
{
	JSONEl *e = listget(first, key, ctx);

	expect(e->val == nil || e->val->t == JSONNull, "params.json %s key %s must be null", ctx, key);
}

static void
achonkdsa(JSONEl *o)
{
	JSONEl *first = o->val->first;

	ai.dsa_topk   = (u32int)listnum(first, "topk", "dsa");
	ai.dsa_nheads = (u32int)listnum(first, "n_heads", "dsa");
	ai.dsa_dhead  = (u32int)listnum(first, "head_dim", "dsa");
	expect(listnum(first, "rope_head_dim", "dsa") == 0.0, "dsa is not NoPE");
	ai.dsa_normeps = (float)listnum(first, "norm_eps", "dsa");
	ai.dsa_nope = 1;
	/* match_nope, ssmax_scaling, sharing, fp8_indexer, fp8_kv_cache: out of step-1 scope */
}

static void
achonkmoe(JSONEl *o)
{
	JSONEl *first = o->val->first;

	ai.nexperts       = (u32int)listnum(first, "num_experts", "moe");
	ai.nexperts_used  = (u32int)listnum(first, "num_experts_per_tok", "moe");
	ai.moe_routedscale = (float)listnum(first, "routed_scale", "moe");
	ai.moe_dff        = (u32int)listnum(first, "expert_hidden_dim", "moe");
	expect(listnum(first, "num_shared_experts", "moe") == 1.0, "moe: expected exactly 1 shared expert");
	ai.moe_latentdim  = (u32int)listnum(first, "expert_latent_dim", "moe");
	expect(listbool(first, "expert_latent_rms_norm", "moe"), "moe: expert_latent_rms_norm must be true");
	expect(listbool(first, "shortcut_moe_pos1", "moe"), "moe: shortcut_moe_pos1 must be true");
	expect(strcmp(liststr(first, "experts_fake_quant", "moe"), "mxfp4") == 0, "moe: experts_fake_quant must be mxfp4");
	expect(strcmp(liststr(first, "renorm_strategy", "moe"), "NORMALIZED_SIGMOID") == 0, "moe: unsupported renorm_strategy");
	ai.moe_renorm = MOERENORM_NSIGMOID;
	ai.shared_dff = ai.moe_dff;
	/* These pin the assumptions that make hybrid_layer_pattern the sole authority
	 * on which layers are dense/MoE, and that router_biases exist and are used. */
	expect(listnum(first, "route_every_n", "moe") == 1.0, "moe: route_every_n must be 1");
	expect(listnum(first, "first_k_dense_replace", "moe") == 0.0, "moe: first_k_dense_replace must be 0");
	expect(listbool(first, "use_load_balancing_bias", "moe"), "moe: use_load_balancing_bias must be true");
	expect(strcmp(liststr(first, "router_bias_space", "moe"), "score") == 0, "moe: unsupported router_bias_space");
}

static void
achonkgdp(JSONEl *o)
{
	JSONEl *first = o->val->first;

	ai.gdp_nqkheads     = (u32int)listnum(first, "n_qk_heads", "gdp");
	ai.gdp_nvheads      = (u32int)listnum(first, "n_v_heads", "gdp");
	ai.gdp_dk           = (u32int)listnum(first, "qk_head_dim", "gdp");
	ai.gdp_dv           = (u32int)listnum(first, "v_head_dim", "gdp");
	ai.gdp_convk        = (u32int)listnum(first, "conv_kernel_size", "gdp");
	expect(strcmp(liststr(first, "output_gate", "gdp"), "mamba2") == 0, "gdp: unsupported output_gate");
	ai.gdp_nhouseholder = (u32int)listnum(first, "num_householder", "gdp");
	{
		JSONEl *decay = listget(first, "decay", "gdp");

		jsonexpecttype(decay, JSONObject);
		expect(strcmp(liststr(decay->val->first, "activation", "gdp.decay"), "softplus") == 0, "gdp.decay: unsupported activation");
	}
}

static void
achonkresidual(JSONEl *o)
{
	JSONEl *first = o->val->first;
	JSONEl *wide;

	listnull(first, "residual_discount", "residual");
	wide = listget(first, "wide_residual", "residual");
	jsonexpecttype(wide, JSONObject);
	ai.nresiduals = (u32int)listnum(wide->val->first, "num_residuals", "wide_residual");
	expect(!listbool(wide->val->first, "wide_embedding", "wide_residual"), "wide_residual: wide_embedding must be false");
	listnum(wide->val->first, "write_init_scale", "wide_residual");
	{
		JSONEl *ret = listget(wide->val->first, "retention", "wide_residual");

		jsonexpecttype(ret, JSONObject);
		listnum(ret->val->first, "init", "wide_residual.retention");
		listnum(ret->val->first, "max_forget", "wide_residual.retention");
	}
}

/*
 * hybrid_layer_pattern maps checkpoint layers onto engine layers. 'E' layers
 * hold no tensors of their own (shortcut_moe_pos1): they mark the preceding
 * M/* host as MoE and are dropped from the engine layer count.
 */
static void
achonkpattern(JSONEl *o)
{
	char *pat = liststr(o, "hybrid_layer_pattern", "root");
	int i, j = 0;

	for(i = 0; pat[i] != '\0'; i++){
		char c = pat[i];

		if(c == 'E'){
			expect(j > 0, "pattern position 0 is E");
			expect(pat[i-1] != 'E', "consecutive E at %d", i);
			expect(ai.layer_moe[j-1] == 0, "layer %ud already carries MoE", (u32int)(j-1));
			ai.layer_moe[j-1] = 1;
			achonkne++;
			continue;
		}
		expect(j < nelem(achonkckpt), "more than %d layers", nelem(achonkckpt));
		achonkckpt[j] = (u32int)i;
		switch(c){
		case 'M':
			ai.layer_types[j] = LAYER_LINEAR_ATTN;
			break;
		case '*':
			ai.layer_types[j] = LAYER_FULL_ATTN;
			break;
		case '-':
			ai.layer_types[j] = LAYER_DENSE_FFN;
			break;
		default:
			sysfatal("bad hybrid_layer_pattern char '%c' at %d", c, i);
		}
		j++;
	}
	ai.nlayers = (u32int)j;
}

static void
achonkmtp(JSONEl *o)
{
	JSONEl *e;

	for(e = o->val->first; e != nil; e = e->next){
		if(strcmp(e->name, "n_layers") == 0){
			jsonexpecttype(e, JSONNumber);
			ai.mtp_nlayers = (u32int)e->val->n;
		} else if(strcmp(e->name, "depth") == 0){
			jsonexpecttype(e, JSONNumber);
		} else if(strcmp(e->name, "is_moe") == 0){
			jsonexpecttype(e, JSONBool);
			expect(e->val->n != 0.0, "achonk mtp: is_moe must be true");
		} else if(strcmp(e->name, "shortcut_moe") == 0){
			jsonexpecttype(e, JSONBool);
			expect(e->val->n != 0.0, "achonk mtp: shortcut_moe must be true");
		} else if(strcmp(e->name, "nope") == 0){
			jsonexpecttype(e, JSONString);
			expect(strcmp(e->val->s, "nope") == 0, "achonk mtp: unsupported nope");
		} else if(strcmp(e->name, "target_activation_layers") == 0 ||
		          strcmp(e->name, "norm_strategy") == 0){
			jsonexpecttype(e, JSONString);
		} else if(strcmp(e->name, "ragged_attention") == 0 ||
		          strcmp(e->name, "dspark") == 0){
			expect(e->val == nil || e->val->t == JSONNull, "achonk mtp: %s must be null", e->name);
		} else if(strcmp(e->name, "dsa") == 0){
			jsonexpecttype(e, JSONObject);
		} else
			sysfatal("unrecognized key in params.json mtp: %s", e->name);
	}
	expect(ai.mtp_nlayers == 1, "achonk mtp: expected n_layers == 1, got %ud", ai.mtp_nlayers);
}

static void
achonkparamkey(JSONEl *e)
{
	if(strcmp(e->name, "dim") == 0)                  { jsonexpecttype(e, JSONNumber); ai.dmodel = (u32int)e->val->n; }
	else if(strcmp(e->name, "n_layers") == 0)        { jsonexpecttype(e, JSONNumber); achonkpatlen = (u32int)e->val->n; }
	else if(strcmp(e->name, "head_dim") == 0)        { jsonexpecttype(e, JSONNumber); ai.dhead = (u32int)e->val->n; }
	else if(strcmp(e->name, "hidden_dim") == 0)      { jsonexpecttype(e, JSONNumber); ai.dff = (u32int)e->val->n; }
	else if(strcmp(e->name, "n_heads") == 0)         { jsonexpecttype(e, JSONNumber); ai.nheads = (u32int)e->val->n; }
	else if(strcmp(e->name, "n_kv_heads") == 0)      { jsonexpecttype(e, JSONNumber); ai.nkvheads = (u32int)e->val->n; }
	else if(strcmp(e->name, "rope_theta") == 0)      { jsonexpecttype(e, JSONNumber); ai.ropeθ = (float)e->val->n; }
	else if(strcmp(e->name, "norm_eps") == 0)        { jsonexpecttype(e, JSONNumber); ai.rmsnormε = (float)e->val->n; }
	else if(strcmp(e->name, "vocab_size") == 0)      { jsonexpecttype(e, JSONNumber); ai.nvocab = (u32int)e->val->n; }
	else if(strcmp(e->name, "max_position_embeddings") == 0) { jsonexpecttype(e, JSONNumber); ai.maxseq = (u32int)e->val->n; }
	else if(strcmp(e->name, "tied_embeddings") == 0) { jsonexpecttype(e, JSONBool); expect(e->val->n == 0.0, "tied_embeddings must be false"); ai.tiedembed = 0; }
	else if(strcmp(e->name, "squared_relu_tanh_clamp_scale") == 0) { jsonexpecttype(e, JSONNumber); ai.sqreluclamp = (float)e->val->n; }
	else if(strcmp(e->name, "nope") == 0)            { jsonexpecttype(e, JSONString); expect(strcmp(e->val->s, "nope") == 0, "unsupported nope mode"); }
	else if(strcmp(e->name, "layer_naming_convention") == 0) { jsonexpecttype(e, JSONString); expect(strcmp(e->val->s, "megatron") == 0, "unsupported layer_naming_convention"); }
	else if(strcmp(e->name, "ffn_type") == 0)        { jsonexpecttype(e, JSONString); expect(strcmp(e->val->s, "squared_relu") == 0, "unsupported ffn_type"); }
	else if(strcmp(e->name, "hybrid_layer_pattern") == 0) achonkpattern(e);
	else if(strcmp(e->name, "dsa") == 0)             { jsonexpecttype(e, JSONObject); achonkdsa(e); }
	else if(strcmp(e->name, "moe") == 0)             { jsonexpecttype(e, JSONObject); achonkmoe(e); }
	else if(strcmp(e->name, "gdp") == 0)             { jsonexpecttype(e, JSONObject); achonkgdp(e); }
	else if(strcmp(e->name, "residual") == 0)        { jsonexpecttype(e, JSONObject); achonkresidual(e); }
	/* null placeholders and out-of-scope sections: type-checked, not modelled */
	else if(strcmp(e->name, "ragged_attention") == 0 || strcmp(e->name, "softmax_tanh_gating") == 0 ||
	         strcmp(e->name, "llama_4_scaling") == 0 || strcmp(e->name, "q_lora_rank") == 0 ||
	         strcmp(e->name, "qk_rope_head_dim") == 0 || strcmp(e->name, "qk_nope_head_dim") == 0 ||
	         strcmp(e->name, "kv_lora_rank") == 0 || strcmp(e->name, "v_head_dim") == 0 ||
	         strcmp(e->name, "yarn") == 0 || strcmp(e->name, "kv_sharing") == 0)
		expect(e->val == nil || e->val->t == JSONNull, "params.json key %s must be null", e->name);
	else if(strcmp(e->name, "ssmax_scaling") == 0 || strcmp(e->name, "lerope") == 0 ||
	         strcmp(e->name, "unemb_logits_in_fp32") == 0)
		jsonexpecttype(e, JSONBool);
	else if(strcmp(e->name, "mtp") == 0)             { jsonexpecttype(e, JSONObject); achonkmtp(e); }
	else if(strcmp(e->name, "vision_encoder") == 0 ||
	         strcmp(e->name, "quantization") == 0 || strcmp(e->name, "converted") == 0)
		jsonexpecttype(e, JSONObject);
	else
		sysfatal("unrecognized key in params.json: %s", e->name);
}

static void
achonkparamsparse(void)
{
	JSON *j;
	JSONEl *e;

	jsonfileload("params", &j);
	configsetarch(ACHONK);
	for(e = j->first; e != nil; e = e->next)
		achonkparamkey(e);
	jsonfree(j);

	expect(achonkpatlen > 0, "params.json has no n_layers");
	expect(ai.nlayers + achonkne == achonkpatlen,
		"achonk: %ud engine layers + %ud E layers != n_layers %ud", ai.nlayers, achonkne, achonkpatlen);
	/* tekken specials 0=<unk> 1=<s> 2=</s> 3=[INST] 4=[/INST] 34=[THINK] 35=[/THINK] */
	ai.bos = 1;
	ai.eos = 2;
	ai.thinkstart = 34;
	ai.thinkend = 35;
}

static void
configparse(void)
{
	JSONEl *e;

	{
		char path[512];
		int fd;

		snprint(path, sizeof path, "%s/config.json", inpath);
		fd = open(path, OREAD);
		if(fd >= 0){
			close(fd);
			jsonfileload("config", &config.j);
			for(e = config.j->first; e != nil; e = e->next)
				configkeyset(e);
			jsonfree(config.j);
			config.j = nil;
		} else {
			/* megatron-style params.json (achonk); no config.json present */
			achonkparamsparse();
		}
	}

	if(ai.dhead == 0)
		ai.dhead = ai.dmodel / ai.nheads;

	if(cfglinkernel > 0)
		ai.linear_kernel = cfglinkernel;
	if(cfglindv > 0)
		ai.linear_d_v = cfglindv;
	if(cfglinnvheads > 0)
		ai.linear_nvheads = cfglinnvheads;
	if(cfglinnvheads > 0 && cfglindv > 0){
		ai.linear_val_dim = cfglinnvheads * cfglindv;
		if(cfglinnkheads > 0 && cfglindk > 0)
			ai.linear_conv_dim = 2 * cfglinnkheads * cfglindk + ai.linear_val_dim;
	}
}

static void
configvalidate(void)
{
	int i, hasple = 0;

	expect(ai.arch != (u32int)-1, "no arch specified");
	expect(ai.dmodel > 0 && (ai.dff > 0 || ai.moe_dff > 0) && ai.dhead > 0 && ai.nlayers > 0, "invalid dimensions");
	expect(ai.nheads > 0 && ai.nkvheads > 0 && ai.nvocab > 0 && ai.maxseq > 0, "invalid head/vocab config");
	expect(ai.nheads % ai.nkvheads == 0, "GQA error: nheads (%ud) not divisible by nkvheads (%ud)", ai.nheads, ai.nkvheads);
	expect(ai.rmsnormε > 0.0f && ai.ropeθ > 0.0f, "invalid norm/rope parameters");
	expect(ai.dhead % 8 == 0, "dhead (%ud) not aligned to 8-element AVX2 vector boundary", ai.dhead);
	if(ai.arch == AQWEN4){
		expect(ai.hccount > 0 && ai.hclowrank > 0, "missing hc config");
		expect((ai.hclowrank & 63) == 0 && ((ai.hccount * ai.dmodel) & 63) == 0, "unaligned hc dimensions");
		expect(ai.idxnheads > 0 && ai.idxkvheads > 0 && ai.idxheaddim > 0 && ai.idxcompress > 0 && ai.idxbudget > 0, "missing qsa indexer config");
		for(i = 0; i < (int)ai.nlayers; i++)
			if(ai.layerple[i])
				hasple = 1;
		if(hasple){
			expect(ai.pleembeddim > 0 && ai.pleconvk > 0 && ai.plengram >= 2 && ai.plengram <= 8 && ai.pleheads > 0 && ai.plenshards > 0, "invalid ple config");
			expect((ai.plengram - 1) * ai.pleheads <= 32, "too many ple ngram heads");
		}
	}
	if(ai.arch == ACHONK){
		expect(ai.nresiduals == 3, "achonk: nresiduals must be 3");
		expect(ai.nkvheads == 1, "achonk: nkvheads must be 1 (MQA)");
		expect(ai.gdp_nqkheads > 0 && ai.gdp_nvheads > 0 && ai.gdp_dk > 0 && ai.gdp_dv > 0 && ai.gdp_convk > 0 && ai.gdp_nhouseholder > 0, "achonk: missing gdp config");
		expect(ai.dsa_topk > 0 && ai.dsa_nheads > 0 && ai.dsa_dhead > 0 && ai.dsa_nope == 1 && ai.dsa_normeps > 0.0f, "achonk: missing dsa config");
		expect(ai.moe_latentdim > 0 && ai.moe_routedscale > 0.0f && ai.sqreluclamp > 0.0f && ai.moe_renorm == MOERENORM_NSIGMOID, "achonk: missing moe config");
		expect(ai.nexperts > 0 && ai.nexperts <= 512 && ai.nexperts_used > 0 && ai.nexperts_used <= ai.nexperts, "achonk: bad expert config");
		expect(ai.moe_dff > 0 && ai.shared_dff > 0, "achonk: missing expert dims");
	}
}

typedef struct MergeNode MergeNode;
struct MergeNode {
	u32int rtoken, rank;
	MergeNode *next;
};

typedef struct VocabHash VocabHash;
struct VocabHash {
	u32int id;
	VocabHash *next;
};

static struct {
	char *strpool;
	u32int nstrpool, *tokoff;
	MergeNode **csr;
	VocabHash **htbl;
	u32int hmask;
} tokenizer;

static u32int
strhash(char *s)
{
	u32int h;

	for(h = 2166136261U; *s; s++)
		h = (h ^ (uchar)*s) * 16777619U;
	return h;
}

static void
vocabhashinit(void)
{
	u32int sz = 1;

	while(sz < ai.nvocab * 2)
		sz <<= 1;
	tokenizer.hmask = sz - 1;
	tokenizer.htbl = calloc(sz, sizeof(VocabHash*));
	expect(tokenizer.htbl != nil, "vocab hash table allocation failed");
}

static u32int
vocablookup(char *s)
{
	u32int h = strhash(s) & tokenizer.hmask;
	VocabHash *e;

	for(e = tokenizer.htbl[h]; e != nil; e = e->next)
		if(strcmp(tokenizer.strpool + tokenizer.tokoff[e->id], s) == 0)
			return e->id;
	return (u32int)-1;
}

static void
tokenadd(u32int id, char *s)
{
	u32int len, h;
	VocabHash *node;

	expect(id < ai.nvocab, "token ID %ud exceeds nvocab %ud", id, ai.nvocab);
	expect(tokenizer.tokoff[id] == (u32int)-1, "duplicate token ID %ud", id);

	len = strlen(s) + 1;
	expect(tokenizer.nstrpool + len <= ai.nvocab * 32, "strpool overflow");

	tokenizer.tokoff[id] = tokenizer.nstrpool;
	memmove(tokenizer.strpool + tokenizer.nstrpool, s, len);
	tokenizer.nstrpool += len;

	node = malloc(sizeof(VocabHash));
	expect(node != nil, "vocab hash node allocation failed");
	node->id = id;
	h = strhash(s) & tokenizer.hmask;
	node->next = tokenizer.htbl[h];
	tokenizer.htbl[h] = node;
}

static char *addedbools[] = {
	"single_word", "lstrip", "rstrip", "normalized", "special",
};

static void
tokextractaddedtoken(JSON *v)
{
	JSONEl *e;
	u32int id = 0;
	char *tok = nil;
	int i, hasid = 0;

	expect(v != nil && v->t == JSONObject, "added_tokens entry not an object");

	for(e = v->first; e != nil; e = e->next){
		if(strcmp(e->name, "id") == 0){
			jsonexpecttype(e, JSONNumber);
			id = (u32int)e->val->n;
			expect(id < ai.nvocab, "added token ID %ud exceeds nvocab", id);
			hasid = 1;
		} else if(strcmp(e->name, "content") == 0){
			jsonexpecttype(e, JSONString);
			tok = e->val->s;
		} else {
			for(i = 0; i < nelem(addedbools); i++){
				if(strcmp(e->name, addedbools[i]) == 0){
					jsonexpecttype(e, JSONBool);
					break;
				}
			}
			if(i == nelem(addedbools))
				sysfatal("unrecognized key in added_tokens: %s", e->name);
		}
	}
	expect(hasid && tok != nil, "added_token missing id or content");
	tokenadd(id, tok);
}

static void
tokextractvocab(JSON *v)
{
	JSONEl *e;

	expect(v != nil && v->t == JSONObject, "model.vocab not an object");
	for(e = v->first; e != nil; e = e->next){
		jsonexpecttype(e, JSONNumber);
		tokenadd((u32int)e->val->n, e->name);
	}
}

static void
tokextractmerge(JSON *v, u32int rank)
{
	char *lhs, *rhs, *sp = nil;
	u32int ltok, rtok;
	MergeNode *node;

	expect(v != nil, "nil merge entry");

	if(v->t == JSONString){
		sp = strchr(v->s, ' ');
		expect(sp != nil, "invalid merge string format: %s", v->s);
		*sp = '\0';
		lhs = v->s;
		rhs = sp + 1;
	}else if(v->t == JSONArray && v->first != nil && v->first->next != nil){
		jsonexpecttype(v->first, JSONString);
		jsonexpecttype(v->first->next, JSONString);
		lhs = v->first->val->s;
		rhs = v->first->next->val->s;
	}else{
		sysfatal("merge entry format unsupported");
		return;
	}

	ltok = vocablookup(lhs);
	rtok = vocablookup(rhs);

	expect(ltok != (u32int)-1 && rtok != (u32int)-1, "unknown merge components: %s + %s", lhs, rhs);

	if(sp != nil)
		*sp = ' ';

	node = malloc(sizeof(MergeNode));
	expect(node != nil, "out of memory for merge node");
	node->rtoken = rtok;
	node->rank = rank;
	node->next = tokenizer.csr[ltok];
	tokenizer.csr[ltok] = node;
	ai.nmerges++;
}

static void
tokextractmodel(JSON *v)
{
	JSONEl *e, *m;
	u32int rank;

	expect(v != nil && v->t == JSONObject, "model not an object");

	for(e = v->first; e != nil; e = e->next){
		if(strcmp(e->name, "type") == 0)
			jsonexpectstr(e, "BPE");
		else if(strcmp(e->name, "vocab") == 0)
			tokextractvocab(e->val);
		else if(strcmp(e->name, "merges") == 0){
			expect(e->val != nil && e->val->t == JSONArray, "model.merges not array");
			rank = 0;
			for(m = e->val->first; m != nil; m = m->next)
				tokextractmerge(m->val, rank++);
		} else if(strcmp(e->name, "ignore_merges") == 0){
			jsonexpecttype(e, JSONBool);
			if(e->val->n != 0.0)
				ai.pretokflags |= PRETOK_IGNORE_MERGES;
		} else if(strcmp(e->name, "byte_fallback") == 0 || strcmp(e->name, "fuse_unk") == 0){
			jsonexpecttype(e, JSONBool);
			expect(e->val->n == 0.0, "%s unsupported", e->name);
		} else if(strcmp(e->name, "dropout") == 0 || strcmp(e->name, "unk_token") == 0 || strcmp(e->name, "continuing_subword_prefix") == 0 || strcmp(e->name, "end_of_word_suffix") == 0){
			expect(e->val->t == JSONNull || (e->val->t == JSONNumber && e->val->n == 0.0) || (e->val->t == JSONString && e->val->s[0] == '\0'), "unsupported token modifier value");
		} else
			sysfatal("unrecognized model key: %s", e->name);
	}
}

/*
 * Plan 9 has no PCRE, so tokenizer pre-tokenization regexes are not evaluated
 * dynamically at runtime. Instead, safetensors.c matches known regex alternation
 * branches here and records their PRETOK_* bit flags in the .ai header;
 * loader.c loads ai->pretokflags and tokenizer.c executes hardcoded C matchers.
 */
static struct {
	char *pat;
	u32int flag;
} branches[] = {
	{ "(?i:'s|'t|'re|'ve|'m|'ll|'d)", PRETOK_CONTRACT },
	{ "[^\\r\\n\\p{L}\\p{N}]?\\p{L}+", PRETOK_LETTERS },
	{ "[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+", PRETOK_LETTERSM },
	{ "\\p{N}", PRETOK_NUM1 },
	{ "\\p{N}{1,3}", PRETOK_NUM3 },
	{ " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*", PRETOK_PUNCT },
	{ " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*", PRETOK_PUNCTM },
	{ "\\s*[\\r\\n]+", PRETOK_NEWLINE },
	{ "\\s+(?!\\S)", PRETOK_SPACETRAIL },
	{ "\\s+", PRETOK_SPACE },
	/* tekken v15 branches; exact strings from tekken.json config.pattern */
	{ "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+" , PRETOK_TKUPLOW },
	{ "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*" , PRETOK_TKLOWUP },
	{ "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))" , PRETOK_TKNUM3G },
	{ "\\p{N}{1,2}" , PRETOK_TKNUM2 },
	{ " ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*" , PRETOK_TKPUNCT },
};

static void
pretokflagsadd(char *s)
{
	char *p, *start, branch[256];
	int depth, len, i;

	depth = 0;
	start = s;
	for(p = start; ; p++){
		if(*p == '\\' && p[1] != '\0'){ p++; continue; }
		if(*p == '(') depth++;
		else if(*p == ')') depth--;

		if((*p == '|' && depth == 0) || *p == '\0'){
			len = p - start;
			expect(len < sizeof branch, "regex branch string too long");
			memmove(branch, start, len);
			branch[len] = '\0';

			for(i = 0; i < nelem(branches); i++){
				if(strcmp(branch, branches[i].pat) == 0){
					ai.pretokflags |= branches[i].flag;
					break;
				}
			}
			expect(i < nelem(branches), "unsupported pretokenizer regex branch: %s", branch);

			if(*p == '\0') break;
			start = p + 1;
		}
	}
}

static void
tokextractsplitpattern(JSON *v)
{
	JSONEl *e;

	expect(v != nil && v->t == JSONObject, "pattern not an object");
	for(e = v->first; e != nil; e = e->next){
		if(strcmp(e->name, "Regex") == 0){
			jsonexpecttype(e, JSONString);
			pretokflagsadd(e->val->s);
			expect(ai.pretokflags != 0, "pretokenizer regex returned empty mask");
		} else
			sysfatal("unrecognized key in pattern: %s", e->name);
	}
}

static int
b64val(int c)
{
	if(c >= 'A' && c <= 'Z') return c - 'A';
	if(c >= 'a' && c <= 'z') return c - 'a' + 26;
	if(c >= '0' && c <= '9') return c - '0' + 52;
	if(c == '+') return 62;
	if(c == '/') return 63;
	sysfatal("invalid base64 digit");
	return -1;
}

/* standard-alphabet base64 with '=' padding; returns decoded byte count */
static int
b64decode(char *s, uchar *dst, int max)
{
	int acc = 0, nbits = 0, k = 0;

	for(; *s != '\0'; s++){
		if(*s == '=') break;
		acc = (acc << 6) | b64val((uchar)*s);
		if((nbits += 6) >= 8){
			nbits -= 8;
			expect(k < max, "base64 decode overflow");
			dst[k++] = (acc >> nbits) & 0xFF;
		}
	}
	expect(nbits < 6, "truncated base64 input");
	return k;
}

static JSONEl *
tfind(JSONEl *first, char *key)
{
	JSONEl *e = jsonfind(first, key);

	expect(e != nil, "tekken.json missing key: %s", key);
	return e;
}

/*
 * tekken v15 (byte-level). Token payloads are raw bytes stored base64; ids
 * [0, num_special) are specials, and the merge vocab starts at tekkenbase,
 * whose lowest 256 entries are the single bytes, so byte b is token
 * b + tekkenbase. Token bytes are decoded verbatim: the 0x00 token decodes to
 * an empty C string but stays a valid one-byte token via the id table, and
 * the runtime merge loop works over ids, never re-deriving bytes from text.
 */
static void
tekkenparse(void)
{
	JSON *j;
	JSONEl *e, *item, *cfg;
	int nvo = 0, nsp = 0, nn;
	uchar buf[2048];

	jsonfileload("tekken", &j);

	for(e = j->first; e != nil; e = e->next){
		if(strcmp(e->name, "config") == 0 || strcmp(e->name, "vocab") == 0 ||
		   strcmp(e->name, "special_tokens") == 0)
			continue;
		if(strcmp(e->name, "image") == 0 || strcmp(e->name, "model_settings_builder") == 0)
			continue;	/* vendor sections outside step-1 scope */
		sysfatal("unrecognized key in tekken.json: %s", e->name);
	}

	cfg = tfind(j->first, "config");
	e = tfind(cfg->val->first, "version");
	jsonexpecttype(e, JSONString);
	expect(strcmp(e->val->s, "v15") == 0, "unsupported tekken.json version: %s", e->val->s);
	e = tfind(cfg->val->first, "num_vocab_tokens");
	jsonexpecttype(e, JSONNumber);
	expect(e->val->n == ai.nvocab, "tekken num_vocab_tokens %g != nvocab %ud", e->val->n, ai.nvocab);
	e = tfind(cfg->val->first, "default_num_special_tokens");
	jsonexpecttype(e, JSONNumber);
	expect(e->val->n > 0 && e->val->n < 10000, "bad default_num_special_tokens %g", e->val->n);
	tekkenbase = (u32int)e->val->n;
	e = tfind(cfg->val->first, "pattern");
	if(e->val != nil && e->val->t == JSONString){
		pretokflagsadd(e->val->s);
	} else {
		expect(e->val != nil && e->val->t == JSONObject, "tekken config.pattern not string or object");
		e = tfind(e->val->first, "Regex");
		jsonexpecttype(e, JSONString);
		pretokflagsadd(e->val->s);
	}
	ai.pretokflags |= PRETOK_RAWBYTE;

	e = tfind(j->first, "vocab");
	expect(e->val != nil && e->val->t == JSONArray, "tekken vocab not array");
	for(item = e->val->first; item != nil; item = item->next){
		expect(item->val != nil && item->val->t == JSONObject, "vocab item not object");
		e = tfind(item->val->first, "rank");
		jsonexpecttype(e, JSONNumber);
		expect(e->val->n == nvo, "vocab rank %g out of order at %d", e->val->n, nvo);
		expect(nvo + tekkenbase < ai.nvocab, "vocab overflows nvocab");
		e = tfind(item->val->first, "token_bytes");
		jsonexpecttype(e, JSONString);
		nn = b64decode(e->val->s, buf, sizeof buf - 1);
		expect(nn > 0, "empty token_bytes");
		buf[nn] = '\0';
		if(nvo < 256)
			expect(nn == 1 && buf[0] == nvo, "vocab entry %d is not its raw byte", nvo);
		tokenadd(nvo + tekkenbase, (char*)buf);
		nvo++;
	}
	expect(nvo == ai.nvocab - tekkenbase, "vocab has %d entries, expected %d", nvo, ai.nvocab - tekkenbase);

	e = tfind(j->first, "special_tokens");
	expect(e->val != nil && e->val->t == JSONArray, "tekken special_tokens not array");
	for(item = e->val->first; item != nil; item = item->next){
		expect(item->val != nil && item->val->t == JSONObject, "special item not object");
		e = tfind(item->val->first, "rank");
		jsonexpecttype(e, JSONNumber);
		expect(e->val->n == nsp, "special rank %g out of order", e->val->n);
		expect(nsp < tekkenbase, "too many special tokens");
		e = tfind(item->val->first, "token_str");
		jsonexpecttype(e, JSONString);
		tokenadd(nsp, e->val->s);
		nsp++;
	}
	expect(nsp == tekkenbase, "special_tokens has %d entries, expected %d", nsp, tekkenbase);
	/* headeremit and chat.c anchor imstart/imend/bos/eos to these ranks */
	expect(strcmp(tokenizer.strpool + tokenizer.tokoff[0], "<unk>") == 0 &&
	       strcmp(tokenizer.strpool + tokenizer.tokoff[1], "<s>") == 0 &&
	       strcmp(tokenizer.strpool + tokenizer.tokoff[2], "</s>") == 0 &&
	       strcmp(tokenizer.strpool + tokenizer.tokoff[3], "[INST]") == 0 &&
	       strcmp(tokenizer.strpool + tokenizer.tokoff[4], "[/INST]") == 0,
	       "unexpected special token layout");
	jsonfree(j);
}

static void
tokextractbytelevel(JSON *v)
{
	JSONEl *e;

	expect(v != nil && v->t == JSONObject, "bytelevel object expected");
	for(e = v->first; e != nil; e = e->next){
		if(strcmp(e->name, "type") == 0)
			jsonexpectstr(e, "ByteLevel");
		else if(strcmp(e->name, "add_prefix_space") == 0 || strcmp(e->name, "trim_offsets") == 0 || strcmp(e->name, "use_regex") == 0){
			jsonexpecttype(e, JSONBool);
			expect(e->val->n == 0.0, "%s must be false", e->name);
		} else
			sysfatal("unrecognized key: %s", e->name);
	}
}

static void
tokextractpretok(JSON *v)
{
	JSONEl *e, *p, *item;
	int idx = 0;

	expect(v != nil && v->t == JSONObject, "pre_tokenizer not an object");
	for(e = v->first; e != nil; e = e->next){
		if(strcmp(e->name, "type") == 0)
			jsonexpectstr(e, "Sequence");
		else if(strcmp(e->name, "pretokenizers") == 0){
			expect(e->val != nil && e->val->t == JSONArray, "pretokenizers not array");
			for(p = e->val->first; p != nil; p = p->next){
				expect(p->val != nil && p->val->t == JSONObject, "pretokenizer item not object");
				if(idx == 0){
					for(item = p->val->first; item != nil; item = item->next){
						if(strcmp(item->name, "type") == 0) jsonexpectstr(item, "Split");
						else if(strcmp(item->name, "pattern") == 0) tokextractsplitpattern(item->val);
						else if(strcmp(item->name, "behavior") == 0) jsonexpectstr(item, "Isolated");
						else if(strcmp(item->name, "invert") == 0){ jsonexpecttype(item, JSONBool); expect(item->val->n == 0.0, "invert must be false"); }
					}
				} else if(idx == 1){
					tokextractbytelevel(p->val);
					ai.pretokflags |= PRETOK_BYTE_LEVEL;
				}
				idx++;
			}
			expect(idx == 2, "expected exactly 2 pretokenizers in sequence, got %d", idx);
		} else
			sysfatal("unrecognized key in pre_tokenizer: %s", e->name);
	}
}

static void
tokenizerextract(void)
{
	JSON *j;
	JSONEl *e, *a;

	jsonfileload("tokenizer", &j);

	for(e = j->first; e != nil; e = e->next){
		if(strcmp(e->name, "version") == 0) jsonexpectstr(e, "1.0");
		else if(strcmp(e->name, "truncation") == 0 || strcmp(e->name, "padding") == 0) expect(e->val->t == JSONNull || e->val->t == JSONObject, "invalid truncation/padding");
		else if(strcmp(e->name, "model") == 0) tokextractmodel(e->val);
		else if(strcmp(e->name, "normalizer") == 0){
			expect(e->val != nil && ((e->val->t == JSONObject && e->val->first != nil) || e->val->t == JSONNull), "normalizer not object");
			if(e->val->t != JSONNull)
				jsonexpectstr(e->val->first, "NFC");
		}
		else if(strcmp(e->name, "pre_tokenizer") == 0) tokextractpretok(e->val);
		else if(strcmp(e->name, "post_processor") == 0){
			expect(e->val != nil && (e->val->t == JSONNull || e->val->t == JSONObject), "post_processor not object");
			if(e->val->t != JSONNull)
				tokextractbytelevel(e->val);
		}
		else if(strcmp(e->name, "decoder") == 0) tokextractbytelevel(e->val);
		else if(strcmp(e->name, "added_tokens") == 0){
			expect(e->val != nil && e->val->t == JSONArray, "added_tokens not array");
			for(a = e->val->first; a != nil; a = a->next)
				tokextractaddedtoken(a->val);
		} else
			sysfatal("unrecognized key in tokenizer.json: %s", e->name);
	}
	jsonfree(j);
}

static void
tokenizerparse(void)
{
	u32int i, nunused = 0;

	tokenizer.tokoff = malloc(ai.nvocab * sizeof(u32int));
	memset(tokenizer.tokoff, 0xFF, ai.nvocab * sizeof(u32int));

	tokenizer.strpool = malloc(ai.nvocab * 32);
	tokenizer.nstrpool = 0;
	tokenizer.csr = calloc(ai.nvocab, sizeof(MergeNode*));

	vocabhashinit();
	if(ai.arch == ACHONK)
		tekkenparse();
	else
		tokenizerextract();

	for(i = 0; i < ai.nvocab; i++)
		if(tokenizer.tokoff[i] == (u32int)-1)
			nunused++;
	expect(nunused < 1000, "too many unpopulated vocab slots (%ud)", nunused);
}

typedef struct Shard Shard;
struct Shard {
	char *name;
	int fd;
};

typedef struct STTensor STTensor;
struct STTensor {
	char *name;
	int shardidx;
	u32int dtype, ndim, shape[8];
	u64int offstart, offend;
};

enum { MAXSHARDS = 256 };

static struct {
	JSON *indexj;
	Shard shards[MAXSHARDS];
	int nshards;
	STTensor *tensors;
	u32int ntensors, tcap;
} st;

static STTensor*
sttensorfind(char *name)
{
	u32int i;

	for(i = 0; i < st.ntensors; i++)
		if(strcmp(st.tensors[i].name, name) == 0)
			return &st.tensors[i];
	return nil;
}

static STTensor*
sttensorfindfmt(char *fmt, ...)
{
	va_list arg;
	char buf[256];

	va_start(arg, fmt);
	vsnprint(buf, sizeof buf, fmt, arg);
	va_end(arg);
	return sttensorfind(buf);
}

static STTensor*
checktensor(char *fmt, ...)
{
	va_list arg;
	char buf[256];
	STTensor *t;

	va_start(arg, fmt);
	vsnprint(buf, sizeof buf, fmt, arg);
	va_end(arg);
	t = sttensorfind(buf);
	expect(t != nil, "missing expected tensor: %s", buf);
	return t;
}

static int
shardadd(char *name)
{
	int i;

	for(i = 0; i < st.nshards; i++)
		if(strcmp(st.shards[i].name, name) == 0)
			return i;
	expect(st.nshards < MAXSHARDS, "exceeded max %d shards", MAXSHARDS);
	st.shards[st.nshards].name = strdup(name);
	st.shards[st.nshards].fd = -1;
	return st.nshards++;
}

enum { DT_I64 = 100 };

static struct { char *name; u32int type; } dtypes[] = {
	{"F32", F32}, {"F16", F16}, {"BF16", BF16}, {"I32", I32}, {"I8", I8},
	/* U8 -> I8: achonk MXFP4 code/scale bytes are raw 1-byte storage; signedness never used. */
	{"U8", I8}, {"I64", DT_I64}
};

static void
stheaderparse(int sidx)
{
	char path[512], *hdrbuf;
	uchar lenbuf[8];
	u64int hdrlen, dataoff;
	JSON *j;
	JSONEl *e, *dim, *off, *s;
	STTensor *t;
	vlong n;
	int i;

	snprint(path, sizeof path, "%s/%s", inpath, st.shards[sidx].name);
	st.shards[sidx].fd = open(path, OREAD);
	expect(st.shards[sidx].fd >= 0, "unable to open shard file %s: %r", st.shards[sidx].name);

	expect(readn(st.shards[sidx].fd, lenbuf, 8) == 8, "failed to read length from %s: %r", st.shards[sidx].name);
	hdrlen = GBIT64(lenbuf);
	dataoff = 8 + hdrlen;

	hdrbuf = malloc(hdrlen + 1);
	expect(hdrbuf != nil, "oom reading safetensors header");
	n = readn(st.shards[sidx].fd, hdrbuf, hdrlen);
	expect(n == (vlong)hdrlen, "short read on JSON header in %s", st.shards[sidx].name);
	hdrbuf[hdrlen] = '\0';

	j = jsonparse(hdrbuf);
	free(hdrbuf);
	expect(j != nil && j->t == JSONObject, "malformed JSON header in %s", st.shards[sidx].name);

	for(e = j->first; e != nil; e = e->next){
		if(strcmp(e->name, "__metadata__") == 0)
			continue;

		if(st.ntensors >= st.tcap){
			st.tcap = st.tcap ? st.tcap * 2 : 256;
			st.tensors = realloc(st.tensors, st.tcap * sizeof(STTensor));
		}

		t = &st.tensors[st.ntensors++];
		memset(t, 0, sizeof(*t));
		t->name = strdup(e->name);
		t->shardidx = sidx;

		for(dim = e->val->first; dim != nil; dim = dim->next){
			if(strcmp(dim->name, "dtype") == 0){
				jsonexpecttype(dim, JSONString);
				for(i = 0; i < nelem(dtypes); i++){
					if(strcmp(dim->val->s, dtypes[i].name) == 0){
						t->dtype = dtypes[i].type;
						break;
					}
				}
				expect(i < nelem(dtypes), "unsupported safetensors dtype: %s", dim->val->s);
			} else if(strcmp(dim->name, "shape") == 0){
				for(s = dim->val->first; s != nil; s = s->next){
					jsonexpecttype(s, JSONNumber);
					expect(t->ndim < nelem(t->shape), "tensor %s ndim exceeds %d", t->name, nelem(t->shape));
					t->shape[t->ndim++] = (u32int)s->val->n;
				}
			} else if(strcmp(dim->name, "data_offsets") == 0){
				off = dim->val->first;
				jsonexpecttype(off, JSONNumber);
				jsonexpecttype(off->next, JSONNumber);
				t->offstart = dataoff + (u64int)off->val->n;
				t->offend = dataoff + (u64int)off->next->val->n;
			}
		}
	}
	jsonfree(j);
	close(st.shards[sidx].fd);
	st.shards[sidx].fd = -1;
}

static void
stindexparse(void)
{
	JSONEl *e, *w;

	for(e = st.indexj->first; e != nil; e = e->next){
		if(strcmp(e->name, "weight_map") == 0){
			expect(e->val != nil && e->val->t == JSONObject, "weight_map not object");
			for(w = e->val->first; w != nil; w = w->next){
				jsonexpecttype(w, JSONString);
				shardadd(w->val->s);
			}
		}
	}
}

static char *fullattn[] = {"q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"};
static char *biasattn[] = {"q_proj.bias", "k_proj.bias", "v_proj.bias"};
static char *linattn[]  = {"in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight", "conv1d.weight", "dt_bias", "A_log", "norm.weight", "out_proj.weight"};
static char *mlpnames[] = {"gate_proj.weight", "up_proj.weight", "down_proj.weight"};
static char *hcnames[] = {"hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight", "block_inject_weight.weight"};
static char *hcmixnames[] = {"hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"};
static char *idxnames[] = {"index_qk_proj.weight", "q_layernorm.weight", "k_layernorm.weight"};
static char *plenames[] = {"key_proj.weight", "value_proj.weight", "conv1d.weight", "norm_conv.weight", "norm_key.weight", "norm_query.weight"};

static void
safetensorsinit(void)
{
	char path[512];
	Dir *d;
	int i;

	snprint(path, sizeof path, "%s/model.safetensors.index.json", inpath);
	d = dirstat(path);
	if(d != nil){
		free(d);
		jsonfileload("model.safetensors.index", &st.indexj);
		stindexparse();
		jsonfree(st.indexj);
		st.indexj = nil;
	} else {
		snprint(path, sizeof path, "%s/consolidated.safetensors.index.json", inpath);
		d = dirstat(path);
		if(d != nil){
			free(d);
			jsonfileload("consolidated.safetensors.index", &st.indexj);
			stindexparse();
			jsonfree(st.indexj);
			st.indexj = nil;
		} else
			shardadd("model.safetensors");
	}

	for(i = 0; i < st.nshards; i++)
		stheaderparse(i);
}

static int outfd = -1;
static int mtpoutfd = -1;

static u32int
lookupspecial(char *alt1, char *alt2)
{
	u32int tok = vocablookup(alt1);
	return (tok != (u32int)-1) ? tok : vocablookup(alt2);
}

static void
mtpsidecaremit(void)
{
	uchar buf[4096], *p;
	char path[512];

	expect(ai.mtp_nlayers > 0, "model has no MTP layers; nothing to emit to the sidecar");
	if(mtpsidecar[0] == '/' || mtpsidecar[0] == '.')
		snprint(path, sizeof path, "%s", mtpsidecar);
	else
		snprint(path, sizeof path, "/lib/ai/model/%s", mtpsidecar);
	mtpoutfd = create(path, OWRITE, 0666);
	expect(mtpoutfd >= 0, "unable to create MTP sidecar %s: %r", path);

	/* Sidecar header: magic "NOAM", then version, mtp_nlayers, arch, dmodel,
	 * nvocab, nexperts, nexperts_used, drafter_type. The arch/dmodel/nvocab/
	 * nexperts fields are cross-checked against the main model so a mismatched
	 * pair dies at header check instead of mid tensor read. drafter_type is
	 * reserved (0 = MTP, 1 = DFlash); the loader must match this order exactly. */
	memset(buf, 0, sizeof buf);
	p = buf;
	memmove(p, "NOAM", 4); p += 4;
	putu32s(&p, 8, 1, ai.mtp_nlayers, ai.arch,
		ai.dmodel, ai.nvocab, ai.nexperts, ai.nexperts_used, 0);
	expect(write(mtpoutfd, buf, sizeof buf) == sizeof buf, "MTP sidecar header write failed: %r");
	print("MTP sidecar: %s\n", path);
}

static void
headeremit(void)
{
	uchar buf[4096], *p;
	u32int imstart, imend, thinkstart, thinkend, hasbias, hasqknorm, layer, full0;
	float temp, topp, reppen;

	char path[512];

	if(outpath[0] == '/' || outpath[0] == '.')
		snprint(path, sizeof path, "%s", outpath);
	else
		snprint(path, sizeof path, "/lib/ai/model/%s", outpath);
	outfd = create(path, OWRITE, 0666);
	expect(outfd >= 0, "unable to create output model %s: %r", path);

	memset(buf, 0, sizeof buf);
	p = buf;

	memmove(p, "NOAI", 4); p += 4;
	putu32s(&p, 1, 4);

	imstart = vocablookup("<|im_start|>");
	imend = vocablookup("<|im_end|>");
	thinkstart = lookupspecial("<think>", "<|thought|>");
	if(thinkstart == (u32int)-1)
		thinkstart = vocablookup("<|think|>");
	thinkend = lookupspecial("</think>", "</thought>");

	reppen = (ai.reppen < 1.0f) ? 1.0f : ai.reppen;
	topp = (ai.topp <= 0.0f) ? 0.8f : ai.topp;
	temp = (ai.° <= 0.0f) ? 0.7f : ai.°;

	full0 = 0;
	for(layer = 0; layer < ai.nlayers; layer++){
		if(ai.layer_types[layer] == LAYER_FULL_ATTN){
			full0 = layer;
			break;
		}
	}
	hasbias = (sttensorfindfmt("%s.layers.%ud.self_attn.q_proj.bias", prefix, full0) != nil);
	hasqknorm = (sttensorfindfmt("%s.layers.%ud.self_attn.q_norm.weight", prefix, full0) != nil);

	putu32s(&p, 37,
		ai.arch, ai.dmodel, ai.dff, ai.nlayers, ai.nheads, ai.nkvheads, ai.dhead, ai.nvocab, ai.maxseq,
		ai.bos, ai.eos, imstart, imend, thinkstart, thinkend,
		*(u32int*)&ai.rmsnormε, *(u32int*)&ai.ropeθ, *(u32int*)&reppen, *(u32int*)&topp, *(u32int*)&temp, ai.topk ? ai.topk : 20,
		ai.pretokflags, tokenizer.nstrpool, ai.nmerges, st.ntensors, ai.tiedembed, hasbias, hasqknorm,
		ai.linear_conv_dim, ai.linear_val_dim, ai.linear_nvheads, ai.linear_kernel, ai.linear_d_v,
		ai.nexperts, ai.nexperts_used, ai.moe_dff, ai.norm_topk_prob);

	for(layer = 0; layer < 128; layer++)
		*p++ = (layer < ai.nlayers) ? ai.layer_types[layer] : 0;
	for(layer = 0; layer < 128; layer++)
		*p++ = (layer < ai.nlayers) ? ai.layer_moe[layer] : 0;

	/* v4 deleted the two reserved slots (were mtp_nlayers, mtp_dedicated_embed):
	 * MTP lives only in the sidecar, never here */
	putu32s(&p, 3, *(u32int*)&ai.partial_rotary_factor, ai.attn_output_gate, ai.shared_dff);
	putu32s(&p, 14, ai.hccount, ai.hclowrank, ai.idxnheads, ai.idxkvheads, ai.idxheaddim, ai.idxcompress, ai.idxbudget,
		ai.pleembeddim, ai.pleconvk, ai.plengram, ai.pleheads, ai.plenshards, ai.pletotalrows, ai.plerowdim);
	putu32s(&p, 16, ai.nresiduals, ai.gdp_nqkheads, ai.gdp_nvheads, ai.gdp_dk, ai.gdp_dv, ai.gdp_convk, ai.gdp_nhouseholder,
		ai.dsa_topk, ai.dsa_nheads, ai.dsa_dhead, *(u32int*)&ai.dsa_normeps, ai.dsa_nope, ai.moe_latentdim,
		*(u32int*)&ai.moe_routedscale, *(u32int*)&ai.sqreluclamp, ai.moe_renorm);
	for(layer = 0; layer < 128; layer++)
		*p++ = (layer < ai.nlayers) ? ai.layerple[layer] : 0;
	for(layer = 0; layer < nelem(ai.plemult); layer++){
		PBIT64(p, ai.plemult[layer]);
		p += 8;
	}
	for(layer = 0; layer < nelem(ai.pleoffsets); layer++){
		PBIT64(p, ai.pleoffsets[layer]);
		p += 8;
	}
	for(layer = 0; layer < nelem(ai.plevocabs); layer++){
		PBIT64(p, ai.plevocabs[layer]);
		p += 8;
	}
	putu32s(&p, 1, ai.ch_quantfmt);
	expect(p <= buf + sizeof(buf), "header overflow");

	expect(write(outfd, buf, sizeof buf) == sizeof buf, "headeremit write failed: %r");
	if(mtpsidecar != nil)
		mtpsidecaremit();
}

static void
emitwriteu32s(u32int *vals, u32int n, char *what)
{
	uchar *buf, *p;
	u32int i;
	vlong sz = (vlong)n * 4;

	buf = malloc(sz);
	expect(buf != nil, "oom in %s", what);
	p = buf;
	for(i = 0; i < n; i++)
		putu32s(&p, 1, vals[i]);
	expect(write(outfd, buf, sz) == sz, "%s write failed: %r", what);
	free(buf);
}

static void
vocabemit(void)
{
	print("emitting vocabulary rules...\n");
	if(tokenizer.nstrpool > 0)
		expect(write(outfd, tokenizer.strpool, tokenizer.nstrpool) == (vlong)tokenizer.nstrpool, "vocabemit strpool write failed: %r");
	emitwriteu32s(tokenizer.tokoff, ai.nvocab, "vocabemit tokoff");
}

static void
bytetableemit(void)
{
	uchar buf[256 * 4], *p = buf;
	char s[8];
	u32int i, tok;
	int n;
	Rune r;

	print("emitting byte-to-token map...\n");
	if(ai.arch == ACHONK){
		/* tekken: byte b is token b + tekkenbase by construction, verified
		 * at parse time, so there is no lookup here */
		for(i = 0; i < 256; i++)
			putu32s(&p, 1, i + tekkenbase);
	} else {
		n = 0;
		for(i = 0; i < 256; i++){
			r = (Rune)i;
			if(!((i >= '!' && i <= '~') || (i >= 0xA1 && i <= 0xAC) || (i >= 0xAE && i <= 0xFF)))
				r = (Rune)(256 + n++);

			s[runetochar(s, &r)] = '\0';
			tok = vocablookup(s);
			putu32s(&p, 1, (tok != (u32int)-1) ? tok : i);
		}
	}
	expect(write(outfd, buf, sizeof(buf)) == sizeof(buf), "bytetotokemit write failed: %r");
}

static void
mergesemit(void)
{
	static uchar zero64[64];
	u32int *csroff, i, total = 0, target;
	uchar *buf, *p;
	MergeNode *m;
	char merged[1024];
	vlong pos, pad;

	print("emitting merge rules...\n");
	csroff = malloc((ai.nvocab + 1) * sizeof(u32int));
	for(i = 0; i < ai.nvocab; i++){
		csroff[i] = total;
		for(m = tokenizer.csr[i]; m != nil; m = m->next)
			total++;
	}
	csroff[ai.nvocab] = total;
	expect(total == ai.nmerges, "merge count mismatch");

	emitwriteu32s(csroff, ai.nvocab + 1, "csroff");
	free(csroff);

	if(total > 0){
		buf = malloc(total * 12);
		p = buf;
		for(i = 0; i < ai.nvocab; i++){
			for(m = tokenizer.csr[i]; m != nil; m = m->next){
				snprint(merged, sizeof merged, "%s%s", &tokenizer.strpool[tokenizer.tokoff[i]], &tokenizer.strpool[tokenizer.tokoff[m->rtoken]]);
				target = vocablookup(merged);
				expect(target != -1, "merged vocab entry %s not found", merged);
				putu32s(&p, 3, m->rtoken, m->rank, target);
			}
		}
		expect(write(outfd, buf, total * 12) == (vlong)(total * 12), "merges write failed: %r");
		free(buf);
	}

	pos = 4096 + tokenizer.nstrpool + (vlong)ai.nvocab * 4 + 1024 + (vlong)(ai.nvocab + 1) * 4 + (vlong)ai.nmerges * 12;
	pad = ((pos + 63) & ~63) - pos;
	if(pad > 0)
		expect(write(outfd, zero64, pad) == pad, "merge padding write failed: %r");
	print("merge rules emitted.\n");
}

static float
tensorrhtk(Tensor *t)
{
	int r, c, rows = t->rows, cols = t->cols, step;
	float *rowbuf, tmp[32];
	double m2 = 0.0, m4 = 0.0;
	vlong n = 0, rowbytes;

	if(rows < 1 || cols < 32 || (cols & 31) != 0)
		return 3.0f;
	rowbytes = (vlong)cols * tensorbytes(t->kind, 1, 1);
	rowbuf = malloc((vlong)cols * sizeof(float));
	expect(rowbuf != nil, "oom in tensorrhtk");

	/* Sample up to 256 rows for fast exact kurtosis estimation without double-reading disk */
	step = (rows > 256) ? (rows / 256) : 1;
	for(r = 0; r < rows; r += step){
		tensorcopyf32(rowbuf, (uchar*)t->data + (vlong)r * rowbytes, t->kind, cols);
		for(c = 0; c < cols; c += 32){
			int i;
			rht32(tmp, rowbuf + c);
			for(i = 0; i < 32; i++){
				double v = (double)tmp[i];
				double v2 = v * v;
				m2 += v2;
				m4 += v2 * v2;
				n++;
			}
		}
	}
	free(rowbuf);
	if(n == 0 || m2 <= 1e-30)
		return 3.0f;
	m2 /= (double)n;
	m4 /= (double)n;
	return (float)(m4 / (m2 * m2));
}

static int
shapefitsv3(int kind, int rows, int cols)
{
	if((rows & 15) != 0)
		return 0;
	if(kind == Q8_K64 || kind == D2_5H_K64)
		return (cols & 63) == 0;
	if(kind == Q4_K128 || kind == Z7_K128)
		return (cols & 127) == 0;
	return 0;
}

static int
v3fallback(int target, int rows, int cols)
{
	if(shapefitsv3(target, rows, cols))
		return target;
	if((rows & 15) == 0 && (cols & 63) == 0)
		return Q8_K64;
	return BF16;
}

static int
hasany(char *s, char **pats, int n)
{
	int i;

	for(i = 0; i < n; i++)
		if(strstr(s, pats[i]) != nil)
			return 1;
	return 0;
}

static int
ismtplayer(char *name)
{
	return strncmp(name, "mtp.layers.", 11) == 0 || strncmp(name, "mtp_layers.", 11) == 0 ||
		strstr(name, ".mtp.layers.") != nil;
}

static int
isspinetensor(char *name)
{
	static char *pats[] = { "self_attn.", "linear_attn.", "shared_expert.", "hyper_connection", ".ple.", "mtp.fc_" };
	return hasany(name, pats, nelem(pats));
}

static int
iscompactband(char *name, int layer)
{
	float frac, lo;

	if(layer <= 1 || (ai.nlayers > 0 && layer >= (int)ai.nlayers - 1))
		return 0;
	frac = (ai.nlayers > 0) ? ((float)layer / (float)ai.nlayers) : 0.0f;
	lo = (strstr(name, "down_proj") != nil) ? 0.45f : 0.15f;
	return frac >= lo && frac < 0.875f;
}

static int
tensorquantrule(char *name, STTensor *st, int layer, float rhtk)
{
	static char *f32pats[] = {
		"norm", "bias", "A_log", "dt_bias", "conv1d",
		"shared_expert_gate", "in_proj_a", "in_proj_b", "mtp.fc.", "block_inject_weight",
	};
	int rows, cols, target;
	int isfirst, issecond, islast;

	if(quantmode == QMODEF32 || st->ndim < 2 || hasany(name, f32pats, nelem(f32pats)))
		return F32;

	rows = (int)st->shape[0];
	cols = (int)st->shape[st->ndim - 1];

	if(strstr(name, "embed_tokens") != nil || strstr(name, "tok_embeddings") != nil ||
	   strstr(name, "mlp.gate.") != nil || strcmp(name + (strlen(name) > 12 ? strlen(name) - 12 : 0), ".gate.weight") == 0)
		return (quantmode != QMODEFIXED) ? BF16 : F32;

	if(quantmode == QMODEFIXED){
		if(strstr(name, "lm_head.") != nil)
			return v3fallback(Q8_K64, rows, cols);
		return v3fallback(quantkind, rows, cols);
	}

	if(ismtplayer(name)){
		if((quantmode == QMODELOSSLESS && !mtpexplicit) || isspinetensor(name) || (mtpexplicit && mtpmode == MTPQ8))
			target = Q8_K64;
		else if(mtpexplicit && mtpmode == MTPQ3)
			target = Z7_K128;
		else
			target = Q4_K128;
		return v3fallback(target, rows, cols);
	}

	if(strstr(name, "lm_head.") != nil)
		return v3fallback((quantmode == QMODELOSSLESS || quantmode == QMODEBALANCED) ? Q8_K64 : Q4_K128, rows, cols);

	isfirst = (layer == 0);
	issecond = (layer == 1);
	islast = (ai.nlayers > 0 && layer == (int)ai.nlayers - 1);

	if(quantmode == QMODELOSSLESS || isfirst || isspinetensor(name))
		target = Q8_K64;
	else if(quantmode == QMODEBALANCED || issecond || islast)
		target = Q4_K128;
	else if(quantmode == QMODECOMPACT && iscompactband(name, layer) && rhtk <= 4.5f)
		target = D2_5H_K64;
	else
		target = Z7_K128;

	return v3fallback(target, rows, cols);
}

static int
needsrhtk(char *name, int layer)
{
	static char *skippats[] = { "lm_head.", "embed_tokens", "mlp.gate." };

	if(quantmode != QMODECOMPACT || ismtplayer(name) || isspinetensor(name) || hasany(name, skippats, nelem(skippats)))
		return 0;
	return iscompactband(name, layer);
}

enum {
	EMITWIN   = 512,
	READWIN   = 256,
	OUTBUFSZ  = 4 * 1024 * 1024,
	READBYTES = 512 * 1024 * 1024,
	NREADERS  = 16,
	RAW_EMPTY   = 0,
	RAW_READING = 1,
	RAW_READY   = 2,
	RAW_CLAIMED = 3,
};

typedef struct EmitJob EmitJob;
struct EmitJob {
	int quant;
	int layer;
	STTensor *a;
	STTensor *b;	/* achonk MXFP4 scale tensor paired with codes in a; nil otherwise */
};

typedef struct RawJob RawJob;
struct RawJob {
	Tensor a;
	vlong bytes;
};

static struct {
	Lock lk;
	EmitJob *jobs;
	int njobs;
	int cap;
	int nextread;
	int rawbase;
	int nextwrite;
	int lastlayer;
	vlong readbytes;
	int rawstate[READWIN];
	RawJob raw[READWIN];
	int done[EMITWIN];
	Tensor out[EMITWIN];
	int nrunning;
} epool;

typedef struct OutBuf OutBuf;
struct OutBuf {
	int fd;
	uchar *buf;
	vlong pos;
	vlong cap;
};

static OutBuf outb;
static OutBuf mtpoutb;
static OutBuf *emitdest; /* target buffer for the current emit pass */

static void
writeall(int fd, void *buf, vlong n)
{
	if(writenbytes(fd, buf, n) < 0)
		sysfatal("writeall: write failed: %r");
}

static void
outbufinit(OutBuf *ob, int fd)
{
	ob->fd = fd;
	ob->cap = OUTBUFSZ;
	ob->pos = 0;
	ob->buf = malloc(ob->cap);
	expect(ob->buf != nil, "oom allocating output buffer");
}

static void
outbufflush(OutBuf *ob)
{
	if(ob->pos > 0){
		writeall(ob->fd, ob->buf, ob->pos);
		ob->pos = 0;
	}
}

static void
outbufwrite(OutBuf *ob, void *data, vlong n)
{
	uchar *p;
	vlong space;

	p = data;
	if(ob->pos + n <= ob->cap){
		memmove(ob->buf + ob->pos, p, n);
		ob->pos += n;
		return;
	}
	if(ob->pos > 0){
		space = ob->cap - ob->pos;
		memmove(ob->buf + ob->pos, p, space);
		ob->pos = ob->cap;
		outbufflush(ob);
		p += space;
		n -= space;
	}
	if(n >= ob->cap){
		writeall(ob->fd, p, n);
		return;
	}
	if(n > 0){
		memmove(ob->buf, p, n);
		ob->pos = n;
	}
}

static void
outbufwritetensor(OutBuf *ob, Tensor *t)
{
	uchar hdr[64], *p;
	vlong bytes, padded, pad;
	static uchar zero[64];

	p = hdr;
	memset(hdr, 0, sizeof(hdr));
	putu32s(&p, 3, t->kind, t->rows, t->cols);
	outbufwrite(ob, hdr, sizeof(hdr));

	bytes = tensorbytes(t->kind, t->rows, t->cols);
	outbufwrite(ob, t->data, bytes);

	padded = (bytes + 63) & ~63ULL;
	pad = padded - bytes;
	if(pad > 0)
		outbufwrite(ob, zero, pad);
}

typedef struct FdCache FdCache;
struct FdCache {
	int sidx[4];
	int fd[4];
	int next;
};

static int
workerfd(FdCache *fc, int sidx)
{
	char pbuf[512];
	int i, slot;

	for(i = 0; i < nelem(fc->sidx); i++){
		if(fc->sidx[i] == sidx)
			return fc->fd[i];
	}
	slot = fc->next;
	fc->next = (fc->next + 1) & 3;
	if(fc->fd[slot] >= 0){
		close(fc->fd[slot]);
		fc->fd[slot] = -1;
		fc->sidx[slot] = -1;
	}
	snprint(pbuf, sizeof(pbuf), "%s/%s", inpath, st.shards[sidx].name);
	fc->fd[slot] = open(pbuf, OREAD);
	expect(fc->fd[slot] >= 0, "worker unable to open shard %s: %r", pbuf);
	fc->sidx[slot] = sidx;
	return fc->fd[slot];
}

static void
jobpush(int quant, int layer, STTensor *a)
{
	EmitJob *j;

	if(epool.njobs >= epool.cap){
		epool.cap = epool.cap ? epool.cap * 2 : 256;
		epool.jobs = realloc(epool.jobs, epool.cap * sizeof(EmitJob));
		expect(epool.jobs != nil, "oom growing emit job queue");
	}
	j = &epool.jobs[epool.njobs++];
	j->quant = quant;
	j->layer = layer;
	j->a = a;
	j->b = nil;
}

static RawJob
jobread(EmitJob *j, FdCache *fc)
{
	STTensor *sta;
	RawJob rj;
	vlong lena;
	int fda;

	memset(&rj, 0, sizeof(rj));
	sta = j->a;
	expect(sta->dtype < Nkind, "cannot emit non-weight dtype %ud for %s", sta->dtype, sta->name);
	fda = workerfd(fc, sta->shardidx);
	lena = (vlong)(sta->offend - sta->offstart);
	if(j->b != nil){
		/* achonk MXFP4: the codes tensor and its separate scale tensor become
		 * one contiguous codes-then-scales blob, the .ai MXFP4 storage layout.
		 * Logical shapes were validated in the converter's validate pass; the
		 * pairing is re-checked here because this runs per job in a worker. */
		STTensor *stb = j->b;
		Tensor ta, tb;
		uchar *blob;
		vlong cbytes, sbytes;

		expect(sta->dtype == I8 && stb->dtype == I8, "MXFP4 parts must be byte tensors: %s, %s", sta->name, stb->name);
		expect(sta->ndim == 2 && stb->ndim == 2, "MXFP4 parts must be 2D: %s, %s", sta->name, stb->name);
		ta = tensorsafetensorread(fda, sta->offstart, sta->offend, sta->dtype, sta->ndim, sta->shape);
		tb = tensorsafetensorread(workerfd(fc, stb->shardidx), stb->offstart, stb->offend, stb->dtype, stb->ndim, stb->shape);
		expect(tb.rows == ta.rows && tb.cols * 16 == ta.cols,
			"MXFP4 scale shape mismatch: %s [%ud, %ud] vs codes %s [%ud, %ud]",
			stb->name, tb.rows, tb.cols, sta->name, ta.rows, ta.cols);
		cbytes = (vlong)ta.rows * ta.cols;
		sbytes = (vlong)tb.rows * tb.cols;
		blob = malloc(cbytes + sbytes);
		expect(blob != nil, "oom allocating MXFP4 blob for %s", sta->name);
		memmove(blob, ta.data, cbytes);
		memmove(blob + cbytes, tb.data, sbytes);
		free(ta.data);
		free(tb.data);
		rj.a.kind = MXFP4;
		rj.a.rows = ta.rows;
		rj.a.cols = ta.cols * 2;
		rj.a.d = nil;
		rj.a.data = blob;
		rj.bytes = lena + (vlong)(stb->offend - stb->offstart);
		return rj;
	}
	rj.a = tensorsafetensorread(fda, sta->offstart, sta->offend, sta->dtype, sta->ndim, sta->shape);
	rj.bytes = lena;
	return rj;
}

static Tensor
jobquant(EmitJob *j, RawJob *rj)
{
	Tensor qt;
	int qkind = j->quant;

	/* MXFP4 arrives pre-packed (codes+scales concatenated in jobread); never quantized. */
	if(rj->a.kind == MXFP4)
		return rj->a;

	if(qkind == QMODEAUTO){
		float rhtk = tensorrhtk(&rj->a);
		qkind = tensorquantrule(j->a->name, j->a, j->layer, rhtk);
	}
	if(qkind == BF16 && rj->a.kind == BF16)
		return rj->a;
	if(qkind != F32 && qkind != rj->a.kind){
		qt = tensorquantize(&rj->a, qkind);
		if(qt.data != rj->a.data)
			free(rj->a.data);
		return qt;
	}
	return rj->a;
}

static void
emitreader(void)
{
	int i, idx;
	FdCache fc;
	RawJob rj;
	vlong jbytes;
	EmitJob *j;

	for(i = 0; i < nelem(fc.fd); i++){
		fc.sidx[i] = -1;
		fc.fd[i] = -1;
	}
	fc.next = 0;

	for(;;){
		lock(&epool.lk);
		if(epool.nextread >= epool.njobs){
			unlock(&epool.lk);
			break;
		}
		if(epool.nextread - epool.rawbase >= READWIN ||
		   (epool.readbytes >= READBYTES && epool.nextread > epool.rawbase)){
			unlock(&epool.lk);
			sleep(1);
			continue;
		}
		idx = epool.nextread++;
		epool.rawstate[idx % READWIN] = RAW_READING;
		j = &epool.jobs[idx];
		jbytes = (vlong)(j->a->offend - j->a->offstart);
		epool.readbytes += jbytes;
		unlock(&epool.lk);

		rj = jobread(j, &fc);

		lock(&epool.lk);
		epool.raw[idx % READWIN] = rj;
		epool.rawstate[idx % READWIN] = RAW_READY;
		unlock(&epool.lk);
	}

	for(i = 0; i < nelem(fc.fd); i++){
		if(fc.fd[i] >= 0)
			close(fc.fd[i]);
	}
}

static void
emitworker(void)
{
	int k, idx, found;
	RawJob rj;
	Tensor res;

	for(;;){
		lock(&epool.lk);
		if(epool.rawbase >= epool.njobs){
			unlock(&epool.lk);
			return;
		}
		found = 0;
		idx = 0;
		for(k = epool.rawbase; k < epool.nextread; k++){
			if(k - epool.nextwrite >= EMITWIN)
				break;
			if(epool.rawstate[k % READWIN] == RAW_READY){
				idx = k;
				found = 1;
				break;
			}
		}
		if(!found){
			unlock(&epool.lk);
			sleep(1);
			continue;
		}
		rj = epool.raw[idx % READWIN];
		epool.rawstate[idx % READWIN] = RAW_CLAIMED;
		epool.readbytes -= rj.bytes;
		while(epool.rawbase < epool.nextread && epool.rawstate[epool.rawbase % READWIN] == RAW_CLAIMED){
			epool.rawstate[epool.rawbase % READWIN] = RAW_EMPTY;
			epool.rawbase++;
		}
		unlock(&epool.lk);

		res = jobquant(&epool.jobs[idx], &rj);

		lock(&epool.lk);
		epool.out[idx % EMITWIN] = res;
		epool.done[idx % EMITWIN] = 1;
		unlock(&epool.lk);
	}
}

enum {
	SUBEMBED = 0,
	SUBHC,
	SUBPLE,
	SUBATTN,
	SUBSHARED,
	SUBMLP,
	SUBOTHER,
	SUBMTP,
	NSUBSYS,
};

static int qcount[Nkind];
static vlong qelems[Nkind];
static vlong qbytes[Nkind];
static vlong subelems[NSUBSYS];
static vlong subbytes[NSUBSYS];
static vlong subactelems[NSUBSYS];
static vlong subactbytes[NSUBSYS];
static char *kindnames[Nkind] = {
	"F32", "F16", "BF16", "I32", "I8",
	"Q8_K64", "Q4_K128", "Z7_K128", "D2_5H_K64", "MXFP4",
};
static char *subnames[NSUBSYS] = {
	"Embed/Head", "HyperConn", "PLE", "Attention", "SharedExp", "MLP/Experts", "Other/Norm", "MTP",
};

static int
tensorsubsys(char *name)
{
	if(strncmp(name, "mtp.", 4) == 0 || strstr(name, ".mtp.") != nil)
		return SUBMTP;
	if(strstr(name, "embed_tokens") != nil || strstr(name, "lm_head") != nil)
		return SUBEMBED;
	if(strstr(name, "hyper_connection") != nil)
		return SUBHC;
	if(strstr(name, ".ple.") != nil)
		return SUBPLE;
	if(strstr(name, "self_attn.") != nil || strstr(name, "linear_attn.") != nil)
		return SUBATTN;
	if(strstr(name, "shared_expert") != nil)
		return SUBSHARED;
	if(strstr(name, "mlp.") != nil)
		return SUBMLP;
	return SUBOTHER;
}

static void
quantstatsprint(void)
{
	int k, s;
	vlong totelem = 0, totbyte = 0, actelem = 0, actbyte = 0;

	fprint(2, "quant stats (%s, nexperts=%d, active=%d, nlayers=%d):\n",
		ai.nexperts > 0 ? "MoE" : "Dense", ai.nexperts,
		ai.nexperts > 0 ? ai.nexperts_used : 1, ai.nlayers);
	for(k = 0; k < Nkind; k++){
		if(qcount[k] == 0)
			continue;
		totelem += qelems[k];
		totbyte += qbytes[k];
		fprint(2, "  %-8s : %4d tensors | %8.2f MiB | %.2f bpw\n",
			kindnames[k], qcount[k], (double)qbytes[k] / (1024.0 * 1024.0),
			qelems[k] > 0 ? 8.0 * (double)qbytes[k] / (double)qelems[k] : 0.0);
	}
	fprint(2, "  subsystems:\n");
	for(s = 0; s < NSUBSYS; s++){
		if(subelems[s] == 0)
			continue;
		if(s != SUBMTP){
			actelem += subactelems[s];
			actbyte += subactbytes[s];
		}
		fprint(2, "    %-11s : %8.2f MiB (%s %7.2f MiB) | %.2f bpw (active %.2f bpw)\n",
			subnames[s], (double)subbytes[s] / (1024.0 * 1024.0),
			s == SUBMTP ? "draft " : "active",
			(double)subactbytes[s] / (1024.0 * 1024.0),
			8.0 * (double)subbytes[s] / (double)subelems[s],
			subactelems[s] > 0 ? 8.0 * (double)subactbytes[s] / (double)subactelems[s] : 0.0);
	}
	fprint(2, "  TOTAL    : %8.2f MiB (main active %7.2f MiB) | %.2f bpw (main active %.2f bpw)\n",
		(double)totbyte / (1024.0 * 1024.0),
		(double)actbyte / (1024.0 * 1024.0),
		totelem > 0 ? 8.0 * (double)totbyte / (double)totelem : 0.0,
		actelem > 0 ? 8.0 * (double)actbyte / (double)actelem : 0.0);
}

static void
emitwriter(void)
{
	OutBuf *ob = emitdest;
	int w;
	Tensor wres;

	for(;;){
		lock(&epool.lk);
		if(epool.nextwrite >= epool.njobs){
			unlock(&epool.lk);
			outbufflush(ob);
			return;
		}
		if(!epool.done[epool.nextwrite % EMITWIN]){
			unlock(&epool.lk);
			sleep(1);
			continue;
		}
		while(epool.nextwrite < epool.njobs && epool.done[epool.nextwrite % EMITWIN]){
			w = epool.nextwrite;
			wres = epool.out[w % EMITWIN];
			epool.done[w % EMITWIN] = 0;
			epool.nextwrite++;
			if(epool.jobs[w].layer >= 0 && epool.jobs[w].layer != epool.lastlayer){
				epool.lastlayer = epool.jobs[w].layer;
				print("%d...", epool.lastlayer);
			}
			unlock(&epool.lk);

			if(wres.kind >= 0 && wres.kind < Nkind){
				vlong ne = (vlong)wres.rows * (vlong)wres.cols;
				vlong nb = tensorbytes(wres.kind, wres.rows, wres.cols);
				char *tname = epool.jobs[w].a != nil ? epool.jobs[w].a->name : "";
				int sub = tensorsubsys(tname);
				double actfrac = 1.0;
				if(strstr(tname, "embed_tokens") != nil && !ai.tiedembed && wres.rows > 0)
					actfrac = 1.0 / (double)wres.rows;
				else if((sub == SUBMLP || (sub == SUBMTP && strstr(tname, "mlp.experts.") != nil)) && ai.nexperts > 0 && ai.nexperts_used > 0)
					actfrac = (double)ai.nexperts_used / (double)ai.nexperts;
				qcount[wres.kind]++;
				qelems[wres.kind] += ne;
				qbytes[wres.kind] += nb;
				subelems[sub] += ne;
				subbytes[sub] += nb;
				subactelems[sub] += (vlong)((double)ne * actfrac);
				subactbytes[sub] += (vlong)((double)nb * actfrac);
			}
			outbufwritetensor(ob, &wres);
			free(wres.data);

			lock(&epool.lk);
		}
		unlock(&epool.lk);
	}
}

static void
p9runproc(void *arg)
{
	((void(*)(void))arg)();
	lock(&epool.lk);
	epool.nrunning--;
	unlock(&epool.lk);
	threadexits(nil);
}

static void
emitall(OutBuf *ob)
{
	int i, nr;

	emitdest = ob;
	epool.lastlayer = -1;
	if(ob->buf == nil)
		outbufinit(ob, ob->fd);
	nr = (epool.njobs < NREADERS) ? epool.njobs : NREADERS;
	if(nr < 1)
		nr = 1;

	epool.nrunning = 1 + nr + (nworkers - 1);
	proccreate(p9runproc, emitwriter, 65536);
	for(i = 0; i < nr; i++)
		proccreate(p9runproc, emitreader, 65536);
	for(i = 1; i < nworkers; i++)
		proccreate(p9runproc, emitworker, 256*1024);
	emitworker();
	for(;;){
		int rem;
		lock(&epool.lk);
		rem = epool.nrunning;
		unlock(&epool.lk);
		if(rem <= 0)
			break;
		sleep(1);
	}
	outbufflush(ob);
	free(ob->buf);
	ob->buf = nil;
}

static void
planbyname(int emit, int layer, char *fmt, ...)
{
	va_list arg;
	char buf[256];
	STTensor *stt;
	int q;

	va_start(arg, fmt);
	vsnprint(buf, sizeof buf, fmt, arg);
	va_end(arg);

	stt = checktensor("%s", buf);
	if(!emit)
		return;
	q = needsrhtk(buf, layer) ? QMODEAUTO : tensorquantrule(buf, stt, layer, 3.0f);
	jobpush(q, layer, stt);
}

static void
planlist(int emit, int jlayer, char *base, u32int layer, char *sub, char **names, int n)
{
	int k;

	for(k = 0; k < n; k++)
		planbyname(emit, jlayer, "%s.layers.%ud.%s.%s", base, layer, sub, names[k]);
}

static void
checkshape3(STTensor *t, char *what, u32int d0, u32int d1, u32int d2)
{
	if(t->ndim != 3 || t->shape[0] != d0 || t->shape[1] != d1 || t->shape[2] != d2)
		sysfatal("unexpected %s shape: ndim=%d [%ud, %ud, %ud] expected [%ud, %ud, %ud]",
			what, t->ndim, t->shape[0], t->shape[1], t->shape[2], d0, d1, d2);
}

static STTensor*
stslice2d(STTensor *src, u32int rows, u32int cols, uvlong offstart, uvlong bytes)
{
	STTensor *t = mallocz(sizeof(STTensor), 1);

	expect(t != nil, "oom allocating STTensor slice");
	*t = *src;
	t->ndim = 2;
	t->shape[0] = rows;
	t->shape[1] = cols;
	t->offstart = offstart;
	t->offend = offstart + bytes;
	return t;
}

static void
streadi64(STTensor *t, u64int *dst, u32int n)
{
	char pbuf[512];
	uchar *raw;
	int fd;
	u32int i;

	expect(t->dtype == DT_I64, "expected I64 dtype for %s", t->name);
	expect(t->ndim == 1 && t->shape[0] == n, "unexpected shape for %s (want [%ud])", t->name, n);
	expect(t->offend - t->offstart == (u64int)n * 8, "byte length mismatch for %s", t->name);

	raw = malloc((ulong)n * 8);
	expect(raw != nil, "oom reading %s", t->name);
	snprint(pbuf, sizeof(pbuf), "%s/%s", inpath, st.shards[t->shardidx].name);
	fd = open(pbuf, OREAD);
	expect(fd >= 0, "open %s failed: %r", pbuf);
	expect(preadfull(fd, raw, (vlong)n * 8, (vlong)t->offstart) == 0, "pread %s failed: %r", t->name);
	close(fd);

	for(i = 0; i < n; i++)
		dst[i] = GBIT64(raw + (vlong)i * 8);
	free(raw);
}

static void
plemetaread(char *base, u32int layer)
{
	u32int i, ntot, shardrows = 0, rowdim = 0;
	STTensor *tmult, *toff, *tvoc, *tsh;

	ntot = (ai.plengram - 1) * ai.pleheads;
	tmult = checktensor("%s.layers.%ud.ple.ple_embedding.layer_multipliers", base, layer);
	toff  = checktensor("%s.layers.%ud.ple.ple_embedding.ngram_heads_offsets", base, layer);
	tvoc  = checktensor("%s.layers.%ud.ple.ple_embedding.ngram_heads_vocab_sizes", base, layer);

	streadi64(tmult, ai.plemult, ai.plengram);
	streadi64(toff, ai.pleoffsets, ntot);
	streadi64(tvoc, ai.plevocabs, ntot);

	expect(ai.pleoffsets[0] == 0, "ple ngram_heads_offsets[0] != 0");
	for(i = 1; i < ntot; i++)
		expect(ai.pleoffsets[i] == ai.pleoffsets[i - 1] + ai.plevocabs[i - 1], "non-contiguous ple offsets at %ud", i);

	for(i = 0; i < ai.plenshards; i++){
		tsh = checktensor("%s.layers.%ud.ple.ple_embedding.ngram_embedding.shard_%ud.weight", base, layer, i);
		expect(tsh->ndim == 2, "ple shard %ud not 2D", i);
		if(i == 0){
			shardrows = tsh->shape[0];
			rowdim = tsh->shape[1];
			expect(shardrows > 0 && rowdim * ntot == ai.pleembeddim, "ple shard dims [%ud, %ud] mismatch ple_embed_dim %ud", shardrows, rowdim, ai.pleembeddim);
		} else {
			expect(tsh->shape[0] == shardrows && tsh->shape[1] == rowdim, "ple shard %ud shape mismatch", i);
		}
	}
	ai.pletotalrows = ai.plenshards * shardrows;
	ai.plerowdim = rowdim;
	expect((u64int)ai.pletotalrows >= ai.pleoffsets[ntot - 1] + ai.plevocabs[ntot - 1], "ple shard rows %ud < offset+vocab", ai.pletotalrows);
}

static void
layerplan(u32int layer, int ismtp, int emit)
{
	int hasbias = (ai.arch == AQWEN2), hasqknorm = !hasbias;
	int jlayer = ismtp ? -1 : (int)layer;
	char *base = ismtp ? "mtp" : prefix;
	STTensor *tqkv, *tconv, *stgu, *stdn;

	if(!ismtp && ai.arch == AQWEN4){
		int hasple = (sttensorfindfmt("%s.layers.%ud.ple.key_proj.weight", base, layer) != nil);
		if(!emit){
			expect(hasple == (ai.layerple[layer] != 0), "layer %ud ple presence mismatch with config", layer);
			if(hasple){
				nplelayers++;
				expect(nplelayers <= 1, "multiple ple layers unsupported");
				plemetaread(base, layer);
			}
		}
		if(hasple)
			planlist(emit, jlayer, base, layer, "ple", plenames, nelem(plenames));
	}

	if(ai.arch == AQWEN4)
		planlist(emit, jlayer, base, layer, "attn_hyper_connection", hcnames, nelem(hcnames));
	else
		planbyname(emit, jlayer, "%s.layers.%ud.input_layernorm.weight", base, layer);

	tqkv = ismtp ? nil : sttensorfindfmt("%s.layers.%ud.linear_attn.in_proj_qkv.weight", base, layer);
	if(tqkv != nil){
		if(!emit){
			if(haslayertypes)
				expect(ai.layer_types[layer] == LAYER_LINEAR_ATTN, "layer %ud has linear_attn tensors but config.json layer_types is not linear_attention", layer);
			else
				ai.layer_types[layer] = LAYER_LINEAR_ATTN;
			if(ai.linear_conv_dim == 0){
				ai.linear_conv_dim = tqkv->shape[0];
				ai.linear_val_dim  = checktensor("%s.layers.%ud.linear_attn.in_proj_z.weight", base, layer)->shape[0];
				ai.linear_nvheads  = checktensor("%s.layers.%ud.linear_attn.in_proj_a.weight", base, layer)->shape[0];
				tconv              = checktensor("%s.layers.%ud.linear_attn.conv1d.weight", base, layer);
				ai.linear_kernel   = tconv->shape[tconv->ndim - 1];
				ai.linear_d_v      = checktensor("%s.layers.%ud.linear_attn.norm.weight", base, layer)->shape[0];
			}
		}
		planlist(emit, jlayer, base, layer, "linear_attn", linattn, nelem(linattn));
	} else {
		if(!emit && !ismtp){
			if(haslayertypes)
				expect(ai.layer_types[layer] == LAYER_FULL_ATTN, "layer %ud lacks linear_attn tensors but config.json layer_types is linear_attention", layer);
			else
				ai.layer_types[layer] = LAYER_FULL_ATTN;
		}
		planlist(emit, jlayer, base, layer, "self_attn", fullattn, nelem(fullattn));
		if(hasqknorm){
			planbyname(emit, jlayer, "%s.layers.%ud.self_attn.q_norm.weight", base, layer);
			planbyname(emit, jlayer, "%s.layers.%ud.self_attn.k_norm.weight", base, layer);
		}
		if(ai.idxnheads > 0)
			planlist(emit, jlayer, base, layer, "self_attn.indexer", idxnames, nelem(idxnames));
		if(hasbias)
			planlist(emit, jlayer, base, layer, "self_attn", biasattn, nelem(biasattn));
	}

	if(ai.arch == AQWEN4)
		planlist(emit, jlayer, base, layer, "mlp_hyper_connection", hcnames, nelem(hcnames));
	else
		planbyname(emit, jlayer, "%s.layers.%ud.post_attention_layernorm.weight", base, layer);

	if(sttensorfindfmt("%s.layers.%ud.mlp.gate.weight", base, layer) != nil){
		u32int e;
		if(!emit && !ismtp)
			ai.layer_moe[layer] = 1;
		planbyname(emit, jlayer, "%s.layers.%ud.mlp.gate.weight", base, layer);

		stgu = sttensorfindfmt("%s.layers.%ud.mlp.experts.gate_up_proj", base, layer);
		if(stgu != nil){
			stdn = checktensor("%s.layers.%ud.mlp.experts.down_proj", base, layer);
			checkshape3(stgu, "gate_up_proj", ai.nexperts, 2 * ai.moe_dff, ai.dmodel);
			checkshape3(stdn, "down_proj", ai.nexperts, ai.dmodel, ai.moe_dff);
			if(emit){
				uvlong guhalf = (uvlong)ai.moe_dff * ai.dmodel * ((stgu->dtype == F32) ? 4 : 2);
				uvlong dnslice = (uvlong)ai.dmodel * ai.moe_dff * ((stdn->dtype == F32) ? 4 : 2);
				int autogu = needsrhtk(stgu->name, jlayer);
				int autodn = needsrhtk(stdn->name, jlayer);
				for(e = 0; e < ai.nexperts; e++){
					uvlong goff = stgu->offstart + (uvlong)e * 2 * guhalf;
					STTensor *sg = stslice2d(stgu, ai.moe_dff, ai.dmodel, goff, guhalf);
					STTensor *su = stslice2d(stgu, ai.moe_dff, ai.dmodel, goff + guhalf, guhalf);
					STTensor *sd = stslice2d(stdn, ai.dmodel, ai.moe_dff, stdn->offstart + (uvlong)e * dnslice, dnslice);
					jobpush(autogu ? QMODEAUTO : tensorquantrule(sg->name, sg, jlayer, 3.0f), jlayer, sg);
					jobpush(autogu ? QMODEAUTO : tensorquantrule(su->name, su, jlayer, 3.0f), jlayer, su);
					jobpush(autodn ? QMODEAUTO : tensorquantrule(sd->name, sd, jlayer, 3.0f), jlayer, sd);
				}
			}
		} else {
			for(e = 0; e < ai.nexperts; e++){
				char sub[64];
				snprint(sub, sizeof sub, "mlp.experts.%ud", e);
				planlist(emit, jlayer, base, layer, sub, mlpnames, nelem(mlpnames));
			}
		}
		if(ai.shared_dff > 0){
			planbyname(emit, jlayer, "%s.layers.%ud.mlp.shared_expert_gate.weight", base, layer);
			planlist(emit, jlayer, base, layer, "mlp.shared_expert", mlpnames, nelem(mlpnames));
		}
	} else {
		if(!emit && !ismtp)
			ai.layer_moe[layer] = 0;
		planlist(emit, jlayer, base, layer, "mlp", mlpnames, nelem(mlpnames));
	}
}

static void
achonkpushpair(int emit, int layer, char *wfmt, char *sfmt, u32int cl, u32int e)
{
	char wb[256], sb[256];
	STTensor *tw, *ts;
	EmitJob *j;

	snprint(wb, sizeof wb, wfmt, cl, e);
	snprint(sb, sizeof sb, sfmt, cl, e);
	tw = checktensor("%s", wb);
	ts = checktensor("%s", sb);
	if(!emit)
		return;
	if(epool.njobs >= epool.cap){
		epool.cap = epool.cap ? epool.cap * 2 : 1024;
		epool.jobs = realloc(epool.jobs, epool.cap * sizeof(EmitJob));
		expect(epool.jobs != nil, "oom growing emit job queue");
	}
	j = &epool.jobs[epool.njobs++];
	j->quant = MXFP4;
	j->layer = layer;
	j->a = tw;
	j->b = ts;
}

static void
achonkplanconn(int emit, int layer, u32int cl, char *kind)
{
	planbyname(emit, layer, "layers.%ud.%s.reader.read_logit", cl, kind);
	planbyname(emit, layer, "layers.%ud.%s.writer.write_logit", cl, kind);
	planbyname(emit, layer, "layers.%ud.%s.writer.discount.retention_logit", cl, kind);
}

static void
achonklayerplan(u32int layer, int emit)
{
	u32int cl = achonkckpt[layer], e;
	int ltype = ai.layer_types[layer];
	int is_moe = ai.layer_moe[layer];
	int jl = (int)layer;

	if(ltype != LAYER_DENSE_FFN){
		planbyname(emit, jl, "layers.%ud.attention_norm.weight", cl);
		if(ltype == LAYER_LINEAR_ATTN){
			planbyname(emit, jl, "layers.%ud.attention.q_conv1d.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.k_conv1d.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.v_conv1d.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.decay.A_log", cl);
			planbyname(emit, jl, "layers.%ud.attention.decay.dt_bias", cl);
			planbyname(emit, jl, "layers.%ud.attention.w_decay.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.w_beta.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.wq.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.wk.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.wv.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.o_norm.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.wo_gate.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.wo.weight", cl);
		} else {
			planbyname(emit, jl, "layers.%ud.attention.wq.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.wk.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.wv.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.wo.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.indexer.k_norm.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.indexer.k_norm.bias", cl);
			planbyname(emit, jl, "layers.%ud.attention.indexer.q_input_norm.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.indexer.q_input_norm.bias", cl);
			planbyname(emit, jl, "layers.%ud.attention.indexer.weights_proj.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.indexer.wk.weight", cl);
			planbyname(emit, jl, "layers.%ud.attention.indexer.wq_b.weight", cl);
		}
		achonkplanconn(emit, jl, cl, "attention_connection");
	}
	if(!is_moe && ltype != LAYER_DENSE_FFN)
		return;
	planbyname(emit, jl, "layers.%ud.ffn_norm.weight", cl);
	if(is_moe){
		planbyname(emit, jl, "layers.%ud.shortcut_moe_pre_norm.weight", cl);
		planbyname(emit, jl, "layers.%ud.shortcut_moe_reader.read_logit", cl);
		planbyname(emit, jl, "layers.%ud.gate.weight", cl);
		planbyname(emit, jl, "layers.%ud.router_biases", cl);
		planbyname(emit, jl, "layers.%ud.routed_expert_down_proj.weight", cl);
		planbyname(emit, jl, "layers.%ud.routed_expert_norm.weight", cl);
		planbyname(emit, jl, "layers.%ud.routed_expert_up_proj.weight", cl);
		for(e = 0; e < ai.nexperts; e++){
			achonkpushpair(emit, jl,
				"layers.%ud.experts.%ud.w1.weight",
				"layers.%ud.experts.%ud.w1.weight_scale", cl, e);
			achonkpushpair(emit, jl,
				"layers.%ud.experts.%ud.w2.weight",
				"layers.%ud.experts.%ud.w2.weight_scale", cl, e);
		}
		planbyname(emit, jl, "layers.%ud.shared_experts.w1.weight", cl);
		planbyname(emit, jl, "layers.%ud.shared_experts.w2.weight", cl);
	} else {
		planbyname(emit, jl, "layers.%ud.ffn.ffn.w1.weight", cl);
		planbyname(emit, jl, "layers.%ud.ffn.ffn.w2.weight", cl);
	}
	achonkplanconn(emit, jl, cl, "ffn_connection");
}

static void
achonkmtpplan(int emit)
{
	u32int e;

	/* Header tensors: exact order expected by loader.c achonkmtp sidecar read. */
	planbyname(emit, -1, "mtp_norm_e.weight");
	planbyname(emit, -1, "mtp_norm_h.weight");
	planbyname(emit, -1, "mtp_linear.weight");
	planbyname(emit, -1, "mtp_norm.weight");

	/* mtp_layers.0: DSA attention + shortcut MXFP4 MoE, no wide-residual ports. */
	planbyname(emit, 0, "mtp_layers.0.attention_norm.weight");
	planbyname(emit, 0, "mtp_layers.0.attention.wq.weight");
	planbyname(emit, 0, "mtp_layers.0.attention.wk.weight");
	planbyname(emit, 0, "mtp_layers.0.attention.wv.weight");
	planbyname(emit, 0, "mtp_layers.0.attention.wo.weight");
	planbyname(emit, 0, "mtp_layers.0.attention.indexer.k_norm.weight");
	planbyname(emit, 0, "mtp_layers.0.attention.indexer.k_norm.bias");
	planbyname(emit, 0, "mtp_layers.0.attention.indexer.q_input_norm.weight");
	planbyname(emit, 0, "mtp_layers.0.attention.indexer.q_input_norm.bias");
	planbyname(emit, 0, "mtp_layers.0.attention.indexer.weights_proj.weight");
	planbyname(emit, 0, "mtp_layers.0.attention.indexer.wk.weight");
	planbyname(emit, 0, "mtp_layers.0.attention.indexer.wq_b.weight");

	planbyname(emit, 0, "mtp_layers.0.ffn_norm.weight");
	planbyname(emit, 0, "mtp_layers.0.shortcut_moe_pre_norm.weight");
	planbyname(emit, 0, "mtp_layers.0.gate.weight");
	planbyname(emit, 0, "mtp_layers.0.router_biases");
	planbyname(emit, 0, "mtp_layers.0.routed_expert_down_proj.weight");
	planbyname(emit, 0, "mtp_layers.0.routed_expert_norm.weight");
	planbyname(emit, 0, "mtp_layers.0.routed_expert_up_proj.weight");
	for(e = 0; e < ai.nexperts; e++){
		achonkpushpair(emit, 0,
			"mtp_layers.%ud.experts.%ud.w1.weight",
			"mtp_layers.%ud.experts.%ud.w1.weight_scale", 0, e);
		achonkpushpair(emit, 0,
			"mtp_layers.%ud.experts.%ud.w2.weight",
			"mtp_layers.%ud.experts.%ud.w2.weight_scale", 0, e);
	}
	planbyname(emit, 0, "mtp_layers.0.shared_experts.w1.weight");
	planbyname(emit, 0, "mtp_layers.0.shared_experts.w2.weight");
}

static void
achonkmodelplan(int emit)
{
	u32int layer;

	if(emit){
		memset(&epool, 0, sizeof(epool));
		if(outpath != nil)
			print("emitting ACHONK embeddings...\n");
	}
	if(outpath != nil || !emit){
		planbyname(emit, -1, "tok_embeddings.weight");
		for(layer = 0; layer < ai.nlayers; layer++)
			achonklayerplan(layer, emit);
		if(emit){
			print("Emitting %d tensors across %d workers: layer ", epool.njobs, nworkers);
			outb.fd = outfd;
			emitall(&outb);
			print("done!\nEmitting ACHONK final norm & head...\n");
			free(epool.jobs);
			memset(&epool, 0, sizeof(epool));
		}
		planbyname(emit, -1, "norm.weight");
		planbyname(emit, -1, "wide_residual_readout.read_logit");
		planbyname(emit, -1, "output.weight");
		if(emit){
			outb.fd = outfd;
			emitall(&outb);
			free(epool.jobs);
			memset(&epool, 0, sizeof(epool));
		}
	}
	if(mtpsidecar != nil && ai.mtp_nlayers > 0){
		if(emit){
			print("emitting ACHONK MTP sidecar...\n");
			memset(&epool, 0, sizeof(epool));
		}
		achonkmtpplan(emit);
		if(emit){
			mtpoutb.fd = mtpoutfd;
			emitall(&mtpoutb);
			free(epool.jobs);
			memset(&epool, 0, sizeof(epool));
			print("ACHONK MTP sidecar done!\n");
		}
	}
	if(!emit)
		fprint(2, "ACHONK validated: %ud engine layers (from %ud ckpt layers), %d tensors\n",
			ai.nlayers, achonkpatlen, st.ntensors);
}

static void
modelplan(int emit)
{
	u32int layer;

	if(ai.arch == ACHONK){
		achonkmodelplan(emit);
		return;
	}

	if(!emit){
		if(sttensorfind("model.language_model.embed_tokens.weight") != nil)
			prefix = "model.language_model";
		if(!ai.tiedembed)
			expect(sttensorfind("lm_head.weight") != nil || sttensorfindfmt("%s.lm_head.weight", prefix) != nil, "missing lm_head.weight");
	}

	if(emit){
		memset(&epool, 0, sizeof(epool));
		if(outpath != nil)
			print("emitting embeddings...\n");
	}
	/* The validate pass (!emit) must still plan the main model so layerplan
	 * reads PLE meta (plemetaread) and runs consistency checks, even when no
	 * main model is emitted -- standalone -P and MTP-only -S both run with
	 * outpath==nil. Gating this purely on outpath starved pleemit(). */
	if(outpath != nil || !emit){
		planbyname(emit, -1, "%s.embed_tokens.weight", prefix);
		for(layer = 0; layer < ai.nlayers; layer++)
			layerplan(layer, 0, emit);

		if(emit){
			print("Emitting %d tensors across %d workers: layer ", epool.njobs, nworkers);
			outb.fd = outfd;
			emitall(&outb);
			print("done!\nEmitting final normalization weights...\n");
			free(epool.jobs);
			memset(&epool, 0, sizeof(epool));
		}

		if(ai.arch == AQWEN4){
			int k;
			for(k = 0; k < nelem(hcmixnames); k++)
				planbyname(emit, -1, "%s.hyper_connection_mixer.%s", prefix, hcmixnames[k]);
		} else
			planbyname(emit, -1, "%s.norm.weight", prefix);
		if(!ai.tiedembed){
			if(sttensorfind("lm_head.weight") != nil)
				planbyname(emit, -1, "lm_head.weight");
			else
				planbyname(emit, -1, "%s.lm_head.weight", prefix);
		}
		if(emit){
			outb.fd = outfd;
			emitall(&outb);
			free(epool.jobs);
			memset(&epool, 0, sizeof(epool));
		}
	}
	if(mtpsidecar != nil){
		planbyname(emit, -1, "mtp.pre_fc_norm_embedding.weight");
		planbyname(emit, -1, "mtp.pre_fc_norm_hidden.weight");
		if(ai.arch == AQWEN4){
			int k;
			planbyname(emit, -1, "mtp.fc_embedding.weight");
			planbyname(emit, -1, "mtp.fc_hidden.weight");
			for(k = 0; k < nelem(hcmixnames); k++)
				planbyname(emit, -1, "mtp.hyper_connection_mixer.%s", hcmixnames[k]);
		} else {
			planbyname(emit, -1, "mtp.fc.weight");
			planbyname(emit, -1, "mtp.norm.weight");
		}
		for(layer = 0; layer < ai.mtp_nlayers; layer++)
			layerplan(layer, 1, emit);
		if(emit){
			/* mtpsidecar != nil (the gate above) means mtpsidecaremit already ran
			 * and created mtpoutfd, so it is valid here. */
			mtpoutb.fd = mtpoutfd;
			emitall(&mtpoutb);
			free(epool.jobs);
			memset(&epool, 0, sizeof(epool));
		}
	}
	if(!emit)
		fprint(2, "%d tensors validated\n", st.ntensors);
}

static struct {
	Lock lk;
	u32int nextshard;
	u32int done;
	u32int nrunning;
	u32int layer;
	u32int shardrows;
	u32int rowbytes;
	int fd;
} plepool;

static u32int
plerowbytes(int kind, u32int rowdim)
{
	if(kind == PLE_BF16)
		return rowdim * 2;
	expect((rowdim % 32) == 0, "ple rowdim %ud not divisible by 32", rowdim);
	if(kind == PLE_Q8K32)
		return (rowdim / 32) * 34;
	if(kind == PLE_Q4K32)
		return (rowdim / 32) * 18;
	sysfatal("unknown ple kind %d", kind);
	return 0;
}

static void
plequantrow(uchar *dst, uchar *src, int srcdtype, u32int rowdim, int kind)
{
	float vals[256];
	u32int g, j, ng = rowdim / 32;

	expect(rowdim <= nelem(vals), "ple rowdim %ud exceeds %d", rowdim, nelem(vals));
	if(kind == PLE_BF16 && srcdtype == BF16){
		memmove(dst, src, (ulong)rowdim * 2);
		return;
	}
	if(srcdtype == BF16){
		for(j = 0; j < rowdim; j++){
			ushort h = (ushort)src[j * 2] | ((ushort)src[j * 2 + 1] << 8);
			vals[j] = bf16tof32(h);
		}
	} else if(srcdtype == F32){
		memmove(vals, src, (ulong)rowdim * sizeof(float));
	} else {
		sysfatal("unsupported ple shard dtype %d", srcdtype);
	}
	if(kind == PLE_BF16){
		for(j = 0; j < rowdim; j++){
			ushort h = f32tobf16(vals[j]);
			dst[j * 2] = (uchar)(h & 0xff);
			dst[j * 2 + 1] = (uchar)(h >> 8);
		}
		return;
	}
	for(g = 0; g < ng; g++){
		float *vp = vals + g * 32;
		float minv = 0.0f, maxv = 0.0f, s0, s1, scale, deff, invs;
		ushort sbf;

		for(j = 0; j < 32; j++){
			if(vp[j] < minv) minv = vp[j];
			if(vp[j] > maxv) maxv = vp[j];
		}
		if(kind == PLE_Q8K32){
			uchar *out = dst + g * 34;
			s0 = maxv / 127.0f;
			s1 = -minv / 128.0f;
			scale = (s0 > s1) ? s0 : s1;
			sbf = (scale > 0.0f) ? f32tobf16(scale) : 0;
			deff = bf16tof32(sbf);
			invs = (deff > 0.0f) ? (1.0f / deff) : 0.0f;
			out[0] = (uchar)(sbf & 0xff);
			out[1] = (uchar)(sbf >> 8);
			for(j = 0; j < 32; j++){
				float a = vp[j] * invs;
				int q = (int)(a >= 0.0f ? a + 0.5f : a - 0.5f);
				if(q < -128) q = -128;
				else if(q > 127) q = 127;
				((schar*)(out + 2))[j] = (schar)q;
			}
		} else {
			uchar *out = dst + g * 18;
			s0 = maxv / 7.0f;
			s1 = -minv / 8.0f;
			scale = (s0 > s1) ? s0 : s1;
			sbf = (scale > 0.0f) ? f32tobf16(scale) : 0;
			deff = bf16tof32(sbf);
			invs = (deff > 0.0f) ? (1.0f / deff) : 0.0f;
			out[0] = (uchar)(sbf & 0xff);
			out[1] = (uchar)(sbf >> 8);
			for(j = 0; j < 16; j++){
				float a = vp[j] * invs;
				float b = vp[j + 16] * invs;
				int qa = (int)(a >= 0.0f ? a + 0.5f : a - 0.5f);
				int qb = (int)(b >= 0.0f ? b + 0.5f : b - 0.5f);
				if(qa < -8) qa = -8;
				else if(qa > 7) qa = 7;
				if(qb < -8) qb = -8;
				else if(qb > 7) qb = 7;
				out[2 + j] = (uchar)(((qa + 8) & 0xf) | (((qb + 8) & 0xf) << 4));
			}
		}
	}
}

static void
pleworker(void)
{
	enum { CHUNKROWS = 4096 };
	u32int rowdim = ai.plerowdim, rowbytes = plepool.rowbytes, shardrows = plepool.shardrows;
	uchar *inbuf, *outbuf;
	char pbuf[512];

	inbuf = malloc((ulong)((vlong)CHUNKROWS * rowdim * 4));
	outbuf = malloc((ulong)((vlong)CHUNKROWS * rowbytes));
	expect(inbuf != nil && outbuf != nil, "oom in pleworker");

	for(;;){
		u32int s, r0, rc, r, esz, done;
		STTensor *tsh;
		int sfd;

		lock(&plepool.lk);
		if(plepool.nextshard >= ai.plenshards){
			unlock(&plepool.lk);
			break;
		}
		s = plepool.nextshard++;
		unlock(&plepool.lk);

		tsh = checktensor("%s.layers.%ud.ple.ple_embedding.ngram_embedding.shard_%ud.weight",
			prefix, plepool.layer, s);
		esz = (tsh->dtype == F32) ? 4 : 2;
		expect(tsh->dtype == BF16 || tsh->dtype == F32, "ple shard %ud unsupported dtype %d", s, tsh->dtype);
		expect(tsh->offend - tsh->offstart == (u64int)shardrows * rowdim * esz, "ple shard %ud size mismatch", s);

		snprint(pbuf, sizeof(pbuf), "%s/%s", inpath, st.shards[tsh->shardidx].name);
		sfd = open(pbuf, OREAD);
		expect(sfd >= 0, "open %s failed: %r", pbuf);

		for(r0 = 0; r0 < shardrows; r0 += CHUNKROWS){
			vlong inoff, inlen, outoff, outlen;
			rc = shardrows - r0;
			if(rc > CHUNKROWS)
				rc = CHUNKROWS;
			inoff = (vlong)tsh->offstart + (vlong)r0 * rowdim * esz;
			inlen = (vlong)rc * rowdim * esz;
			expect(preadfull(sfd, inbuf, inlen, inoff) == 0, "pread ple shard %ud row %ud failed: %r", s, r0);
			for(r = 0; r < rc; r++)
				plequantrow(outbuf + (vlong)r * rowbytes, inbuf + (vlong)r * rowdim * esz,
					tsh->dtype, rowdim, plekind);
			outoff = (vlong)PLEHDRBYTES + ((vlong)s * shardrows + r0) * rowbytes;
			outlen = (vlong)rc * rowbytes;
			expect(pwritefull(plepool.fd, outbuf, outlen, outoff) == 0, "pwrite ple shard %ud row %ud failed: %r", s, r0);
		}
		close(sfd);

		lock(&plepool.lk);
		done = ++plepool.done;
		if((done % 8) == 0 || done == ai.plenshards)
			print("%ud/%ud ", done, ai.plenshards);
		unlock(&plepool.lk);
	}
	free(inbuf);
	free(outbuf);
}

static void
plerunproc(void *arg)
{
	USED(arg);
	pleworker();
	lock(&plepool.lk);
	plepool.nrunning--;
	unlock(&plepool.lk);
	threadexits(nil);
}

static void
pleemit(void)
{
	uchar hdr[PLEHDRBYTES], *p;
	u32int l, i, rowbytes, nw;
	int plelayer = -1;
	vlong t0, totbytes;
	char *kname = (plekind == PLE_Q4K32) ? "q4_k32" : (plekind == PLE_Q8K32) ? "q8_k32" : "bf16";

	for(l = 0; l < ai.nlayers; l++){
		if(ai.layerple[l]){
			plelayer = (int)l;
			break;
		}
	}
	expect(plelayer >= 0 && ai.plenshards > 0 && ai.pletotalrows > 0, "model has no PLE embedding table");
	expect((ai.pletotalrows % ai.plenshards) == 0, "ple totalrows not divisible by plenshards");
	rowbytes = plerowbytes(plekind, ai.plerowdim);
	totbytes = (vlong)PLEHDRBYTES + (vlong)ai.pletotalrows * rowbytes;

	memset(&plepool, 0, sizeof(plepool));
	plepool.layer = (u32int)plelayer;
	plepool.shardrows = ai.pletotalrows / ai.plenshards;
	plepool.rowbytes = rowbytes;
	plepool.fd = create(pleout, OWRITE, 0666);
	expect(plepool.fd >= 0, "create %s failed: %r", pleout);

	memset(hdr, 0, sizeof(hdr));
	memmove(hdr, "AIPLE000", 8);
	p = hdr + 8;
	putu32s(&p, 8, (u32int)plekind, ai.pletotalrows, ai.plerowdim, rowbytes,
		ai.plengram, ai.pleheads, ai.pleembeddim, 0U);
	for(i = 0; i < nelem(ai.plemult); i++){
		PBIT64(p, ai.plemult[i]);
		p += 8;
	}
	for(i = 0; i < nelem(ai.pleoffsets); i++){
		PBIT64(p, ai.pleoffsets[i]);
		p += 8;
	}
	for(i = 0; i < nelem(ai.plevocabs); i++){
		PBIT64(p, ai.plevocabs[i]);
		p += 8;
	}
	expect(p <= hdr + sizeof(hdr), "ple header overflow");
	expect(pwritefull(plepool.fd, hdr, sizeof(hdr), 0) == 0, "write ple header failed: %r");

	nw = (u32int)nworkers;
	if(nw > ai.plenshards)
		nw = ai.plenshards;
	if(nw < 1)
		nw = 1;
	print("Emitting PLE table (%s, %ud rows x %ud, %ud B/row = %.2f GiB) across %ud workers: ",
		kname, ai.pletotalrows, ai.plerowdim, rowbytes, (double)totbytes / (1024.0 * 1024.0 * 1024.0), nw);

	t0 = nsec();
	plepool.nrunning = nw - 1;
	for(i = 1; i < nw; i++)
		proccreate(plerunproc, nil, 128*1024);
	pleworker();
	for(;;){
		u32int rem;
		lock(&plepool.lk);
		rem = plepool.nrunning;
		unlock(&plepool.lk);
		if(rem == 0)
			break;
		sleep(1);
	}
	expect(pwritefull(plepool.fd, "AIPLE001", 8, 0) == 0, "finalize ple magic failed: %r");
	close(plepool.fd);
	print("done in %.1fs -> %s\n", (double)(nsec() - t0) / 1e9, pleout);
}

static u32int
f32bits(float f)
{
	u32int u;
	memmove(&u, &f, sizeof(u));
	return u;
}

static u32int
dfgetu32(JSON *j, char *key, u32int def)
{
	JSON *v = jsonbyname(j, key);
	return (v != nil && v->t == JSONNumber) ? (u32int)v->n : def;
}

static float
dfgetf32(JSON *j, char *key, float def)
{
	JSON *v = jsonbyname(j, key);
	return (v != nil && v->t == JSONNumber) ? (float)v->n : def;
}

static void
dfpush(int q, int layer, char *fmt, ...)
{
	va_list arg;
	char buf[256];
	STTensor *stt;

	va_start(arg, fmt);
	vsnprint(buf, sizeof buf, fmt, arg);
	va_end(arg);

	stt = checktensor("%s", buf);
	if(stt->ndim == 3){
		/* Flatten [2, taps, hidden] base_kernel into 2D [2*taps, hidden]. */
		stt->shape[0] = stt->shape[0] * stt->shape[1];
		stt->shape[1] = stt->shape[2];
		stt->ndim = 2;
	}
	jobpush(q, layer, stt);
}

static int
dflashmaybeconvert(void)
{
	JSON *j, *archs, *dfc, *tids;
	JSONEl *e;
	int isdf2 = 0, wq;
	u32int nlayers, dmodel, dff, nvocab, nheads, nkvheads, dhead;
	u32int swin, blk, maskid, convk, convgrp, selrank, seltopk, iscausal;
	u32int ntids = 0, targetids[DFLASH_MAX_TAPS], l, i;
	float ropeth, eps;
	uchar hdr[4096], *p;
	char path[512];
	OutBuf dfob;

	{
		char cfgp[512];
		int cfd;
		snprint(cfgp, sizeof cfgp, "%s/config.json", inpath);
		cfd = open(cfgp, OREAD);
		if(cfd < 0)
			return 0;
		close(cfd);
	}
	jsonfileload("config", &j);
	archs = jsonbyname(j, "architectures");
	if(archs != nil && archs->t == JSONArray){
		for(e = archs->first; e != nil; e = e->next){
			if(e->val->t == JSONString && strcmp(e->val->s, "DFlash2DraftModel") == 0)
				isdf2 = 1;
		}
	}
	if(!isdf2){
		jsonfree(j);
		return 0;
	}

	expect(mtpsidecar != nil, "DFlash2 conversion requires -S <out.mtp>");
	nlayers = dfgetu32(j, "num_hidden_layers", 0);
	dmodel = dfgetu32(j, "hidden_size", 0);
	dff = dfgetu32(j, "intermediate_size", 0);
	nvocab = dfgetu32(j, "vocab_size", 0);
	nheads = dfgetu32(j, "num_attention_heads", 0);
	nkvheads = dfgetu32(j, "num_key_value_heads", 0);
	dhead = dfgetu32(j, "head_dim", nheads > 0 ? dmodel / nheads : 0);
	swin = dfgetu32(j, "sliding_window", 2048);
	ropeth = dfgetf32(j, "rope_theta", 10000000.0f);
	eps = dfgetf32(j, "rms_norm_eps", 1e-6f);
	iscausal = 1;
	{
		JSON *cv = jsonbyname(j, "is_causal");
		if(cv != nil && cv->t == JSONBool)
			iscausal = (u32int)cv->n;
	}
	dfc = jsonbyname(j, "dflash_config");
	expect(dfc != nil && dfc->t == JSONObject, "DFlash2 config.json missing dflash_config");
	blk = dfgetu32(dfc, "block_size", 8);
	maskid = dfgetu32(dfc, "mask_token_id", 0);
	convk = dfgetu32(dfc, "conv_kernel_size", 2);
	convgrp = dfgetu32(dfc, "conv_group_size", 16);
	selrank = dfgetu32(dfc, "selector_rank", 256);
	seltopk = dfgetu32(dfc, "selector_top_k", 16);
	memset(targetids, 0, sizeof(targetids));
	tids = jsonbyname(dfc, "target_layer_ids");
	expect(tids != nil && tids->t == JSONArray, "DFlash2 missing target_layer_ids");
	for(e = tids->first; e != nil; e = e->next){
		expect(ntids < DFLASH_MAX_TAPS, "too many DFlash2 target_layer_ids");
		expect(e->val->t == JSONNumber, "non-numeric target_layer_id");
		targetids[ntids++] = (u32int)e->val->n;
	}
	jsonfree(j);

	expect(nlayers > 0 && dmodel > 0 && dff > 0 && nvocab > 0 && nheads > 0 && nkvheads > 0 && dhead > 0,
		"invalid DFlash2 dimensions");
	expect(blk >= 2 && blk <= DFLASH_MAX_BLK && seltopk >= 1 && seltopk <= DFLASH_MAX_TOPK,
		"invalid DFlash2 block/selector config");

	v3lutsinit();
	safetensorsinit();

	if(mtpsidecar[0] == '/' || mtpsidecar[0] == '.')
		snprint(path, sizeof path, "%s", mtpsidecar);
	else
		snprint(path, sizeof path, "/lib/ai/model/%s", mtpsidecar);
	mtpoutfd = create(path, OWRITE, 0666);
	expect(mtpoutfd >= 0, "unable to create DFlash2 sidecar %s: %r", path);

	memset(hdr, 0, sizeof hdr);
	p = hdr;
	memmove(p, "NOAM", 4); p += 4;
	putu32s(&p, 8, 1U, nlayers, 0U, dmodel, nvocab, 0U, 0U, (u32int)DRAFTER_DFLASH2);
	putu32s(&p, 15, dff, nheads, nkvheads, dhead, swin, blk, maskid, convk, convgrp,
		selrank, seltopk, ntids, iscausal, f32bits(ropeth), f32bits(eps));
	for(i = 0; i < DFLASH_MAX_TAPS; i++)
		putu32s(&p, 1, targetids[i]);
	expect(write(mtpoutfd, hdr, sizeof hdr) == sizeof hdr, "DFlash2 header write failed: %r");

	if(mtpexplicit){
		if(mtpmode == MTPQ8)
			wq = Q8_K64;
		else if(mtpmode == MTPQ3)
			wq = Z7_K128;
		else
			wq = Q4_K128;
	} else
		wq = (quantmode == QMODEFIXED) ? quantkind : Q8_K64;
	print("DFlash2 sidecar: %s (%ud layers, d=%ud, dff=%ud, blk=%ud, swin=%ud, taps=%ud, quant=%d)\n",
		path, nlayers, dmodel, dff, blk, swin, ntids, wq);

	epool.njobs = 0;
	dfpush(wq, -1, "fc.weight");
	dfpush(F32, -1, "hidden_norm.weight");
	dfpush(F32, -1, "norm.weight");
	dfpush(F32, -1, "candidate_selector.hidden_projection.weight");
	dfpush(BF16, -1, "candidate_selector.predecessor_codebook");
	dfpush(BF16, -1, "candidate_selector.successor_codebook");
	for(l = 0; l < nlayers; l++){
		dfpush(F32, (int)l, "layers.%ud.input_layernorm.weight", l);
		dfpush(F32, (int)l, "layers.%ud.attention_conv.base_kernel", l);
		dfpush(wq,  (int)l, "layers.%ud.attention_conv.kernel_projection.weight", l);
		dfpush(wq,  (int)l, "layers.%ud.self_attn.q_proj.weight", l);
		dfpush(wq,  (int)l, "layers.%ud.self_attn.k_proj.weight", l);
		dfpush(wq,  (int)l, "layers.%ud.self_attn.v_proj.weight", l);
		dfpush(wq,  (int)l, "layers.%ud.self_attn.o_proj.weight", l);
		dfpush(F32, (int)l, "layers.%ud.self_attn.q_norm.weight", l);
		dfpush(F32, (int)l, "layers.%ud.self_attn.k_norm.weight", l);
		dfpush(F32, (int)l, "layers.%ud.post_attention_layernorm.weight", l);
		dfpush(F32, (int)l, "layers.%ud.mlp_conv.base_kernel", l);
		dfpush(wq,  (int)l, "layers.%ud.mlp_conv.kernel_projection.weight", l);
		dfpush(wq,  (int)l, "layers.%ud.mlp.gate_proj.weight", l);
		dfpush(wq,  (int)l, "layers.%ud.mlp.up_proj.weight", l);
		dfpush(wq,  (int)l, "layers.%ud.mlp.down_proj.weight", l);
	}

	memset(&dfob, 0, sizeof dfob);
	dfob.fd = mtpoutfd;
	emitall(&dfob);
	close(mtpoutfd);
	quantstatsprint();
	return 1;
}

typedef struct C24ST C24ST;
struct C24ST {
	char name[128];
	int dt;		/* BF16, F32, F16, I8, I32 */
	int ndim;
	int shape[4];
	vlong off;
	vlong len;
};

static struct {
	int spinefd;
	vlong datastart;
	C24ST *ents;
	int nents;
	JSON *manifest;
	JSON *spinemats;
	uchar *iobuf;
	vlong iobsz;
	vlong outpos;
} c24;

static C24ST*
c24find(char *name)
{
	int i;

	for(i = 0; i < c24.nents; i++)
		if(strcmp(c24.ents[i].name, name) == 0)
			return &c24.ents[i];
	return nil;
}

static void
c24align64(void)
{
	static uchar zero64[64];
	vlong pad = ((c24.outpos + 63) & ~63LL) - c24.outpos;

	if(pad > 0){
		expect(write(outfd, zero64, pad) == pad, "c24 align write failed: %r");
		c24.outpos += pad;
	}
}

static void
c24hdr(int kind, int rows, int cols, u32int seed)
{
	uchar hdr[64];

	c24align64();
	memset(hdr, 0, sizeof hdr);
	PBIT32(hdr, (u32int)kind);
	PBIT32(hdr + 4, (u32int)rows);
	PBIT32(hdr + 8, (u32int)cols);
	PBIT32(hdr + 12, seed);
	expect(write(outfd, hdr, sizeof hdr) == sizeof hdr, "c24 hdr write failed: %r");
	c24.outpos += 64;
}

static void
c24copyfd(int fd, vlong off, vlong nbytes)
{
	while(nbytes > 0){
		vlong chunk = (nbytes > c24.iobsz) ? c24.iobsz : nbytes;
		expect(preadfull(fd, c24.iobuf, chunk, off) == 0, "c24 pread failed: %r");
		expect(write(outfd, c24.iobuf, chunk) == chunk, "c24 write failed: %r");
		off += chunk;
		nbytes -= chunk;
		c24.outpos += chunk;
	}
}

static void
c24codebooks(char *path, uchar cblm6[128], uchar cbrtr[8192])
{
	int fd, got0 = 0, got4 = 0;
	Dir *d;
	uchar *buf;
	vlong sz, off;

	fd = open(path, OREAD);
	expect(fd >= 0, "c24 open %s failed: %r", path);
	d = dirfstat(fd);
	expect(d != nil, "c24 dirfstat %s failed: %r", path);
	sz = d->length;
	free(d);
	buf = malloc(sz);
	expect(buf != nil, "c24 oom codebooks");
	expect(preadfull(fd, buf, sz, 0) == 0, "c24 read %s failed: %r", path);
	close(fd);

	for(off = 0; off + 46 <= sz; off++){
		u32int sig = GBIT32(buf + off), csz, lh;
		u16int meth, nlen, xlen, clen, lnlen, lxlen;
		char name[128];

		if(sig != 0x02014b50u)
			continue;
		meth = GBIT16(buf + off + 10);
		csz = GBIT32(buf + off + 20);
		nlen = GBIT16(buf + off + 28);
		xlen = GBIT16(buf + off + 30);
		clen = GBIT16(buf + off + 32);
		lh = GBIT32(buf + off + 42);
		if(nlen == 0 || nlen >= sizeof name || off + 46 + nlen > sz)
			continue;
		memmove(name, buf + off + 46, nlen);
		name[nlen] = '\0';
		expect(meth == 0, "c24 codebooks.pt entry %s is compressed", name);
		if(strcmp(name, "archive/data/0") == 0 || strcmp(name, "archive/data/4") == 0){
			expect((vlong)lh + 30 <= sz, "c24 bad local header in codebooks.pt");
			lnlen = GBIT16(buf + lh + 26);
			lxlen = GBIT16(buf + lh + 28);
			if(strcmp(name, "archive/data/0") == 0){
				expect(csz == 128 && (vlong)lh + 30 + lnlen + lxlen + 128 <= sz, "c24 bad lm6 codebook");
				memmove(cblm6, buf + lh + 30 + lnlen + lxlen, 128);
				got0 = 1;
			} else {
				expect(csz == 8192 && (vlong)lh + 30 + lnlen + lxlen + 8192 <= sz, "c24 bad rtr codebook");
				memmove(cbrtr, buf + lh + 30 + lnlen + lxlen, 8192);
				got4 = 1;
			}
		}
		off += 45 + nlen + xlen + clen;
	}
	free(buf);
	expect(got0 && got4, "c24 missing codebooks in %s (got0=%d got4=%d)", path, got0, got4);
}

static void
c24spineinit(char *path)
{
	uchar lenbuf[8];
	uvlong hlen;
	char *hdr;
	JSON *j;
	JSONEl *e;
	int cap = 0;

	c24.spinefd = open(path, OREAD);
	expect(c24.spinefd >= 0, "c24 open %s failed: %r", path);
	expect(preadfull(c24.spinefd, lenbuf, 8, 0) == 0, "c24 read spine header len failed: %r");
	hlen = (uvlong)GBIT64(lenbuf);
	hdr = malloc(hlen + 1);
	expect(hdr != nil, "c24 oom spine header");
	expect(preadfull(c24.spinefd, (uchar*)hdr, (vlong)hlen, 8) == 0, "c24 read spine header failed: %r");
	hdr[hlen] = '\0';
	c24.datastart = 8 + (vlong)hlen;

	j = jsonparse(hdr);
	free(hdr);
	expect(j != nil && j->t == JSONObject, "c24 bad spine safetensors JSON");
	for(e = j->first; e != nil; e = e->next){
		JSONEl *dte, *she, *ofe, *se;
		C24ST *t;
		vlong s0, s1;

		if(strcmp(e->name, "__metadata__") == 0)
			continue;
		if(c24.nents >= cap){
			cap = cap ? cap * 2 : 512;
			c24.ents = realloc(c24.ents, cap * sizeof(C24ST));
			expect(c24.ents != nil, "c24 oom spine ents");
		}
		t = &c24.ents[c24.nents++];
		memset(t, 0, sizeof *t);
		snprint(t->name, sizeof t->name, "%s", e->name);
		dte = listget(e->val->first, "dtype", e->name);
		if(strcmp(dte->val->s, "BF16") == 0) t->dt = BF16;
		else if(strcmp(dte->val->s, "F32") == 0) t->dt = F32;
		else if(strcmp(dte->val->s, "F16") == 0) t->dt = F16;
		else if(strcmp(dte->val->s, "U8") == 0) t->dt = I8;
		else if(strcmp(dte->val->s, "I32") == 0) t->dt = I32;
		else sysfatal("c24 unsupported dtype %s for %s", dte->val->s, e->name);
		she = listget(e->val->first, "shape", e->name);
		for(se = she->val->first; se != nil; se = se->next){
			expect(t->ndim < 4, "c24 >4 dims for %s", e->name);
			t->shape[t->ndim++] = (int)se->val->n;
		}
		ofe = listget(e->val->first, "data_offsets", e->name);
		s0 = (vlong)ofe->val->first->val->n;
		s1 = (vlong)ofe->val->first->next->val->n;
		t->off = c24.datastart + s0;
		t->len = s1 - s0;
	}
	jsonfree(j);
}

static void
c24emitmat(char *fmt, ...)
{
	va_list arg;
	char name[128], aux[160];
	C24ST *t, *ts, *tb;
	int rows, cols;
	JSONEl *me;

	va_start(arg, fmt);
	vsnprint(name, sizeof name, fmt, arg);
	va_end(arg);

	t = c24find(name);
	if(t != nil){
		if(t->ndim == 1){
			rows = 1;
			cols = t->shape[0];
		} else if(t->ndim == 2){
			rows = t->shape[0];
			cols = t->shape[1];
		} else if(t->ndim == 3){
			rows = t->shape[0];
			cols = t->shape[1] * t->shape[2];
		} else {
			sysfatal("c24 unsupported ndim %d for %s", t->ndim, name);
			return;
		}
		expect(t->len == tensorbytes(t->dt, rows, cols), "c24 size mismatch for %s", name);
		c24hdr(t->dt, rows, cols, 0);
		c24copyfd(c24.spinefd, t->off, t->len);
		return;
	}

	/* Both q4_g64 and lm6 store <name>.codes and <name>.scales; q4_g64 adds <name>.biases. */
	snprint(aux, sizeof aux, "%s.codes", name);
	t = c24find(aux);
	expect(t != nil, "c24 missing spine tensor %s", name);

	snprint(aux, sizeof aux, "%s.scales", name);
	ts = c24find(aux);
	expect(ts != nil, "c24 missing scales for %s", name);

	snprint(aux, sizeof aux, "%s.biases", name);
	tb = c24find(aux);
	if(tb != nil){
		/* q4_g64: codes[rows*cols/2] | bf16 scales | bf16 biases */
		rows = ts->shape[0];
		cols = ts->shape[1] * 64;
		expect(t->len + ts->len + tb->len == tensorbytes(Q4_G64, rows, cols),
			"c24 q4_g64 size mismatch for %s (%dx%d)", name, rows, cols);
		c24hdr(Q4_G64, rows, cols, 0);
		c24copyfd(c24.spinefd, t->off, t->len);
		c24copyfd(c24.spinefd, ts->off, ts->len);
		c24copyfd(c24.spinefd, tb->off, tb->len);
		return;
	}

	/* lm6: codes[rows*cols*3/4] | f16 scales[rows*2], seed from manifest.spine.matrices */
	rows = t->shape[0];
	cols = (t->shape[1] * 4) / 3;
	me = jsonfind(c24.spinemats->first, name);
	expect(me != nil && me->val->t == JSONObject, "c24 missing manifest spine.matrices entry for %s", name);
	{
		u32int seed = (u32int)listnum(me->val->first, "seed", name);
		expect(t->len + ts->len == tensorbytes(LM6, rows, cols),
			"c24 lm6 size mismatch for %s (%dx%d)", name, rows, cols);
		c24hdr(LM6, rows, cols, seed);
		c24copyfd(c24.spinefd, t->off, t->len);
		c24copyfd(c24.spinefd, ts->off, ts->len);
	}
}

static void
c24emitconn(u32int cl, char *kind)
{
	c24emitmat("layers.%ud.%s.reader.read_logit", cl, kind);
	c24emitmat("layers.%ud.%s.writer.write_logit", cl, kind);
	c24emitmat("layers.%ud.%s.writer.discount.retention_logit", cl, kind);
}

static void
c24emitexperts(u32int cl)
{
	char kbuf[16], path[512];
	JSONEl *lo, *eo, *er, *oe, *re;
	int fd, e;
	u32int *offs;
	uchar *rates;

	snprint(kbuf, sizeof kbuf, "%ud", cl);
	lo = listget(jsonfind(c24.manifest->first, "layers")->val->first, kbuf, "manifest.layers");
	eo = listget(lo->val->first, "expert_offsets", kbuf);
	er = listget(lo->val->first, "expert_rate_ids", kbuf);

	offs = malloc(ai.nexperts * sizeof(u32int));
	rates = malloc(ai.nexperts);
	expect(offs != nil && rates != nil, "c24 oom expert index");
	oe = eo->val->first;
	re = er->val->first;
	for(e = 0; e < (int)ai.nexperts; e++){
		expect(oe != nil && re != nil, "c24 short expert index for layer %ud", cl);
		offs[e] = (u32int)oe->val->n;
		rates[e] = (uchar)re->val->n;
		expect(rates[e] <= 6, "c24 bad expert rate %d in layer %ud", rates[e], cl);
		oe = oe->next;
		re = re->next;
	}

	snprint(path, sizeof path, "%s/experts_layer_%02ud.bin", inpath, cl);
	fd = open(path, OREAD);
	expect(fd >= 0, "c24 open %s failed: %r", path);
	for(e = 0; e < (int)ai.nexperts; e++){
		int r = rates[e];
		int kind = RTR1 + r;
		vlong w1b = tensorbytes(kind, (int)ai.moe_dff, (int)ai.moe_latentdim);
		vlong w2b = tensorbytes(kind, (int)ai.moe_latentdim, (int)ai.moe_dff);
		c24hdr(kind, (int)ai.moe_dff, (int)ai.moe_latentdim, 0);
		c24copyfd(fd, (vlong)offs[e], w1b);
		c24hdr(kind, (int)ai.moe_latentdim, (int)ai.moe_dff, 0);
		c24copyfd(fd, (vlong)offs[e] + w1b, w2b);
	}
	close(fd);
	free(offs);
	free(rates);
}

static int
chonk24maybeconvert(void)
{
	char path[512];
	JSONEl *fe, *se;
	uchar cblm6[128], cbrtr[8192];
	u32int layer;
	int efd;
	vlong t0;

	snprint(path, sizeof path, "%s/manifest.json", inpath);
	if(access(path, AEXIST) < 0)
		return 0;
	jsonfileload("manifest", &c24.manifest);
	fe = jsonfind(c24.manifest->first, "format");
	if(fe == nil || fe->val->t != JSONString || strcmp(fe->val->s, "mistral5-nano-lamq-mixed-v1") != 0){
		jsonfree(c24.manifest);
		c24.manifest = nil;
		return 0;
	}
	expect(outpath != nil, "chonk24 conversion requires output path");

	t0 = nsec();
	modelinit();
	configparse();
	configvalidate();
	ai.ch_quantfmt = 1;
	se = listget(c24.manifest->first, "spine", "manifest");
	c24.spinemats = listget(se->val->first, "matrices", "manifest.spine")->val;

	tokenizerparse();
	c24.iobsz = 16 * 1024 * 1024;
	c24.iobuf = malloc(c24.iobsz);
	expect(c24.iobuf != nil, "c24 oom iobuf");

	snprint(path, sizeof path, "%s/codebooks.pt", inpath);
	c24codebooks(path, cblm6, cbrtr);
	snprint(path, sizeof path, "%s/spine.safetensors", inpath);
	c24spineinit(path);

	headeremit();
	vocabemit();
	bytetableemit();
	mergesemit();
	c24.outpos = seek(outfd, 0, 1);

	/* Embeddings */
	print("emitting CHONK24 embeddings...\n");
	snprint(path, sizeof path, "%s/embed_bf16/embed.bin", inpath);
	efd = open(path, OREAD);
	expect(efd >= 0, "c24 open %s failed: %r", path);
	c24hdr(BF16, (int)ai.nvocab, (int)ai.dmodel, 0);
	c24copyfd(efd, 0, tensorbytes(BF16, (int)ai.nvocab, (int)ai.dmodel));
	close(efd);

	/* Codebooks */
	c24hdr(F16, 1, 64, 0);
	expect(write(outfd, cblm6, sizeof cblm6) == sizeof cblm6, "c24 write lm6 cb failed: %r");
	c24.outpos += sizeof cblm6;
	c24hdr(F16, 1, 4096, 0);
	expect(write(outfd, cbrtr, sizeof cbrtr) == sizeof cbrtr, "c24 write rtr cb failed: %r");
	c24.outpos += sizeof cbrtr;

	/* Layers in exact aichonklayerread() order */
	print("emitting CHONK24 %ud layers...\n", ai.nlayers);
	for(layer = 0; layer < ai.nlayers; layer++){
		u32int cl = achonkckpt[layer];
		int ltype = ai.layer_types[layer];
		int is_moe = ai.layer_moe[layer];

		if(ltype != LAYER_DENSE_FFN){
			c24emitmat("layers.%ud.attention_norm.weight", cl);
			if(ltype == LAYER_LINEAR_ATTN){
				c24emitmat("layers.%ud.attention.q_conv1d.weight", cl);
				c24emitmat("layers.%ud.attention.k_conv1d.weight", cl);
				c24emitmat("layers.%ud.attention.v_conv1d.weight", cl);
				c24emitmat("layers.%ud.attention.decay.A_log", cl);
				c24emitmat("layers.%ud.attention.decay.dt_bias", cl);
				c24emitmat("layers.%ud.attention.w_decay.weight", cl);
				c24emitmat("layers.%ud.attention.w_beta.weight", cl);
				c24emitmat("layers.%ud.attention.wq.weight", cl);
				c24emitmat("layers.%ud.attention.wk.weight", cl);
				c24emitmat("layers.%ud.attention.wv.weight", cl);
				c24emitmat("layers.%ud.attention.o_norm.weight", cl);
				c24emitmat("layers.%ud.attention.wo_gate.weight", cl);
				c24emitmat("layers.%ud.attention.wo.weight", cl);
			} else {
				c24emitmat("layers.%ud.attention.wq.weight", cl);
				c24emitmat("layers.%ud.attention.wk.weight", cl);
				c24emitmat("layers.%ud.attention.wv.weight", cl);
				c24emitmat("layers.%ud.attention.wo.weight", cl);
				c24emitmat("layers.%ud.attention.indexer.k_norm.weight", cl);
				c24emitmat("layers.%ud.attention.indexer.k_norm.bias", cl);
				c24emitmat("layers.%ud.attention.indexer.q_input_norm.weight", cl);
				c24emitmat("layers.%ud.attention.indexer.q_input_norm.bias", cl);
				c24emitmat("layers.%ud.attention.indexer.weights_proj.weight", cl);
				c24emitmat("layers.%ud.attention.indexer.wk.weight", cl);
				c24emitmat("layers.%ud.attention.indexer.wq_b.weight", cl);
			}
			c24emitconn(cl, "attention_connection");
		}
		if(!is_moe && ltype != LAYER_DENSE_FFN)
			continue;
		c24emitmat("layers.%ud.ffn_norm.weight", cl);
		if(is_moe){
			c24emitmat("layers.%ud.shortcut_moe_pre_norm.weight", cl);
			c24emitmat("layers.%ud.shortcut_moe_reader.read_logit", cl);
			c24emitmat("layers.%ud.gate.weight", cl);
			c24emitmat("layers.%ud.router_biases", cl);
			c24emitmat("layers.%ud.routed_expert_down_proj.weight", cl);
			c24emitmat("layers.%ud.routed_expert_norm.weight", cl);
			c24emitmat("layers.%ud.routed_expert_up_proj.weight", cl);
			c24emitexperts(cl);
			c24emitmat("layers.%ud.shared_experts.w1.weight", cl);
			c24emitmat("layers.%ud.shared_experts.w2.weight", cl);
			print("  layer %ud (ckpt %ud, MoE) done\n", layer, cl);
		} else {
			c24emitmat("layers.%ud.ffn.ffn.w1.weight", cl);
			c24emitmat("layers.%ud.ffn.ffn.w2.weight", cl);
		}
		c24emitconn(cl, "ffn_connection");
	}

	print("emitting CHONK24 final norm & head...\n");
	c24emitmat("norm.weight");
	c24emitmat("wide_residual_readout.read_logit");
	c24emitmat("output.weight");
	close(outfd);
	close(c24.spinefd);
	free(c24.ents);
	free(c24.iobuf);
	jsonfree(c24.manifest);
	print("CHONK24 conversion done in %.1fs -> %s (%.2f GiB)\n",
		(double)(nsec() - t0) / 1e9, outpath, (double)c24.outpos / (1024.0 * 1024.0 * 1024.0));
	return 1;
}

int mainstacksize = 1024*1024;
void
threadmain(int argc, char **argv)
{
	argparse(argc, argv);
	inpathresolve();
	if(dflashmaybeconvert())
		threadexitsall(nil);
	if(chonk24maybeconvert())
		threadexitsall(nil);
	modelinit();
	configparse();
	configvalidate();
	/* A -S sidecar requires MTP layers to fill it. An MTP model with no -S is
	 * fine: sidecar generation is simply skipped. Checked before any output file
	 * is created so a bad -S strands nothing. */
	expect(mtpsidecar == nil || ai.mtp_nlayers > 0,
		"-S sidecar requested but model has no MTP layers (mtp_nlayers == 0)");
	v3lutsinit();
	if(outpath != nil)
		tokenizerparse();
	safetensorsinit();
	modelplan(0);
	if(outpath != nil){
		headeremit();
		vocabemit();
		bytetableemit();
		mergesemit();
		modelplan(1);
		if(mtpsidecar != nil)
			close(mtpoutfd);
		quantstatsprint();
	} else if(mtpsidecar != nil){
		/* MTP-only: no main model, just the drafter sidecar. */
		mtpsidecaremit();
		modelplan(1);
		close(mtpoutfd);
		quantstatsprint();
	}
	if(pleout != nil)
		pleemit();
	threadexitsall(nil);
}