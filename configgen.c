#include <u.h>
#include <libc.h>

#define SLOTBITS 8
#define NSLOTS   (1 << SLOTBITS)

typedef struct Key Key;
struct Key {
	char *name;
	char *flag;
	char *ptr;
	uvlong w[5];
};

static Key keys[] = {
	{"_name_or_path",                      "-1",                     "nil"},
	{"architectures",                      "CArch",                  "nil"},
	{"attention_bias",                     "CBool",                  "nil"},
	{"attention_dropout",                  "-1",                     "nil"},
	{"attn_output_gate",                   "CBool",                  "&ai.attn_output_gate"},
	{"bos_token_id",                       "CBos",                   "&ai.bos"},
	{"decoder_sparse_step",                "CDecSparse",             "&cfgsparsestep"},
	{"dtype",                              "-1",                     "nil"},
	{"eos_token_id",                       "CEos",                   "&ai.eos"},
	{"full_attention_interval",            "-1",                     "nil"},
	{"hc_count",                           "CHcCount",               "&ai.hccount"},
	{"hc_lowrank",                         "CHcLowrank",             "&ai.hclowrank"},
	{"head_dim",                           "CDHead",                 "&ai.dhead"},
	{"heads_per_ngram",                    "CPleHeads",              "&ai.pleheads"},
	{"hidden_act",                         "CHiddenAct",             "nil"},
	{"hidden_size",                        "CDmodel",                "&ai.dmodel"},
	{"image_token_id",                     "-1",                     "nil"},
	{"indexer_budget",                     "CIdxBudget",             "&ai.idxbudget"},
	{"indexer_compress_ratio",             "CIdxCompress",           "&ai.idxcompress"},
	{"indexer_head_dim",                   "CIdxHeadDim",            "&ai.idxheaddim"},
	{"indexer_kv_heads",                   "CIdxKVHeads",            "&ai.idxkvheads"},
	{"indexer_n_heads",                    "CIdxNHeads",             "&ai.idxnheads"},
	{"initializer_range",                  "-1",                     "nil"},
	{"intermediate_size",                  "CDff",                   "&ai.dff"},
	{"language_model_only",                "-1",                     "nil"},
	{"linear_conv_kernel_dim",             "CLinKernel",             "&cfglinkernel"},
	{"linear_key_head_dim",                "CLinDK",                 "&cfglindk"},
	{"linear_num_key_heads",               "CLinNKH",                "&cfglinnkheads"},
	{"linear_num_value_heads",             "CLinNVH",                "&cfglinnvheads"},
	{"linear_value_head_dim",              "CLinDV",                 "&cfglindv"},
	{"make_ngram_vocab_size_divisible_by", "-1",                     "nil"},
	{"mamba_ssm_dtype",                    "-1",                     "nil"},
	{"max_position_embeddings",            "CMaxNSeq",               "&ai.maxseq"},
	{"max_window_layers",                  "-1",                     "nil"},
	{"model_name",                         "-1",                     "nil"},
	{"model_type",                         "CModelType",             "nil"},
	{"moe_intermediate_size",              "CMoeDff",                "&ai.moe_dff"},
	{"mtp_num_hidden_layers",              "CMtpLayers",             "&ai.mtp_nlayers"},
	{"mtp_use_dedicated_embeddings",       "CBool",                  "&ai.mtp_dedicated_embed"},
	{"ngram_size",                         "CPleNgram",              "&ai.plengram"},
	{"ngram_vocab_size_base",              "-1",                     "nil"},
	{"norm_topk_prob",                     "CBool",                  "&ai.norm_topk_prob"},
	{"num_attention_heads",                "CNHeads",                "&ai.nheads"},
	{"num_experts",                        "CNExp",                  "&ai.nexperts"},
	{"num_experts_per_tok",                "CNExpTok",               "&ai.nexperts_used"},
	{"num_hidden_layers",                  "CNLayers",               "&ai.nlayers"},
	{"num_key_value_heads",                "CNKVHeads",              "&ai.nkvheads"},
	{"output_gate_type",                   "COutputGateType",        "nil"},
	{"output_router_logits",               "-1",                     "nil"},
	{"pad_token_id",                       "-1",                     "nil"},
	{"partial_rotary_factor",              "CRopeFactor | CFG_FLOAT", "&ai.partial_rotary_factor"},
	{"ple_conv_kernel_size",               "CPleConvK",              "&ai.pleconvk"},
	{"ple_embed_dim",                      "CPleEmbedDim",           "&ai.pleembeddim"},
	{"rms_norm_eps",                       "CRmsNormε | CFG_FLOAT",  "&ai.rmsnormε"},
	{"rope_scaling",                       "-1",                     "nil"},
	{"rope_theta",                         "CRopeθ | CFG_FLOAT",     "&ai.ropeθ"},
	{"router_aux_loss_coef",               "-1",                     "nil"},
	{"shared_expert_intermediate_size",    "CSharedDff",             "&ai.shared_dff"},
	{"sliding_window",                     "-1",                     "nil"},
	{"split_ngram_parts",                  "CPleNShards",            "&ai.plenshards"},
	{"tie_word_embeddings",                "CTiedEmbed",             "&ai.tiedembed"},
	{"torch_dtype",                        "-1",                     "nil"},
	{"transformers_version",               "-1",                     "nil"},
	{"unsloth_version",                    "-1",                     "nil"},
	{"use_cache",                          "-1",                     "nil"},
	{"use_sliding_window",                 "-1",                     "nil"},
	{"video_token_id",                     "-1",                     "nil"},
	{"vision_config",                      "-1",                     "nil"},
	{"vision_end_token_id",                "-1",                     "nil"},
	{"vision_start_token_id",              "-1",                     "nil"},
	{"vocab_size",                         "CNVocab",                "&ai.nvocab"},
	{nil, nil, nil, {0}}
};

static uvlong
xorshift64(uvlong *s)
{
	uvlong x = *s;
	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	return *s = x;
}

void
main(void)
{
	uvlong seed, cand, idx;
	Key *k;
	Key *slots[NSLOTS];
	int i, collision, nkeys;

	nkeys = 0;
	for(k = keys; k->name != nil; k++){
		memset(k->w, 0, sizeof k->w);
		strncpy((char*)k->w, k->name, 39);
		nkeys++;
	}

	seed = 0x8a5b4c3d2e1f00d5ULL;

	for(;;){
		cand = xorshift64(&seed) | 1ULL;
		memset(slots, 0, sizeof slots);
		collision = 0;

		for(i = 0; i < nkeys; i++){
			idx = ((keys[i].w[0] ^ keys[i].w[1] ^ keys[i].w[2] ^ keys[i].w[3] ^ keys[i].w[4]) * cand) >> (64 - SLOTBITS);
			if(slots[idx] != nil){
				collision = 1;
				break;
			}
			slots[idx] = &keys[i];
		}

		if(!collision)
			break;
	}

	print("#define CFGHASH_MULT  0x%lluxULL\n", cand);
	print("#define CFGHASH_SHIFT %d\n", 64 - SLOTBITS);
	print("#define CFG_FLOAT     0x80000000U\n\n");

	print("typedef struct CfgEntry CfgEntry;\n");
	print("struct CfgEntry {\n");
	print("\tu64int w[5];\n");
	print("\tvoid *ptr;\n");
	print("\tu32int flag;\n");
	print("};\n\n");

	print("static struct {\n");
	print("\tJSON *j;\n");
	print("\tCfgEntry table[%d];\n", NSLOTS);
	print("} config = {\n");
	print("\t.table = {\n");
	for(i = 0; i < NSLOTS; i++){
		if(slots[i] != nil){
			print("\t\t[%3d] = {{0x%lluxULL, 0x%lluxULL, 0x%lluxULL, 0x%lluxULL, 0x%lluxULL}, %s, %s},\n",
				i, slots[i]->w[0], slots[i]->w[1], slots[i]->w[2], slots[i]->w[3], slots[i]->w[4],
				slots[i]->ptr, slots[i]->flag);
		}
	}
	print("\t},\n");
	print("};\n");

	exits(nil);
}
