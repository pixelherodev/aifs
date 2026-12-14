This is a specification for the Plan 9 AI model format (`.ai`). I doubt that this is going to be important, since the intersection of people who like AI and people who use Plan 9 is probably just me, but ah well.

# Format, high level

We need to include absolutely everything that is needed in order to execute a model; this format is a single, standalone file. This means that we need:

* All model weights, for every layer
* The vocabulary and rules for tokenization
* Pretokenization
* Configuration and parameters (rotary factor, RoPE θ, RMS ε, ...)
* Architecture information
* chat template information
* default system prompt?

Most of it lives in the single `.ai` file, with two exceptions that can split into
sidecar files: the MTP/drafter weights (`.mtp`) and the PLE n-gram embedding table
(`.ple`). See Sidecars below.

# Config

Relevant fields from config.json, for import from safetensors:

From qwen2.5, qwen3, qwen3.5, qwen4:

* architecture (AQWEN2, AQWEN3, AQWEN35, AQWEN4)
* dimension sizes (dmodel, dff, nlayers, nheads, nkvheads, headdim); useful for xrefing, tensors are source of truth, but needed by `aisessioninit()` to size state buffers
* linear attention parameters (linear_conv_dim, linear_val_dim, linear_nvheads, linear_kernel, linear_d_v)
* bos, eos, imstart, imend, thinkstart, thinkend (hardcoded token IDs in header)
* rmsnormeps, ropetheta: important parameters
* repetitionpenalty, topp, topk, temperature: default sampling params
* tiedembed, hasbias, hasqknorm: structural execution flags
* layer_types: per-layer attention architecture selection (full attention vs linear attention)

qwen4 additions:

* MoE: nexperts, nexperts_used, moe_dff, norm_topk_prob; per-layer layer_moe flags
* hyper-connections: hccount, hclowrank
* index attention: idxnheads, idxkvheads, idxheaddim, idxcompress, idxbudget
* PLE: pleembeddim, pleconvk, plengram, pleheads, plenshards, pletotalrows, plerowdim; per-layer layerple flags
* partial_rotary_factor, attn_output_gate, shared_dff

# Tokenization

Tokenization pipeline, to oversimplify:

Normalization => pretokenizer 1 => ...pretokenizer N => tokenizer => post processor. For models under current consideration (qwen2.5, 3, 3.5), post processor is a nop, and the only normalization is unicode canonicalization; it seems reasonable to skip that on plan 9, where we probably won't run into abnormal UTF-8, especially user generated. Worth changing long term, though.

On the reverse side, decoding / detokenizing also requires processing through a reverse ByteLevel. Models under consideration all use a static implementation, no flags needed.

This means that we need enough information to configure pretokenization and tokenization only. There's two pretokenizers in all models I'm looking at: first, chunking (which is done via regexes), and then byte level mapping. Chunking can be implemented manually, and drop the regex. The regexes are a set of branches to accept as starting chunks - contractions, digits, etc. We can manually map the sets of chunks accepted via the regexes to branches we'll take, and have a bit set for which chunks a given model uses. We can then "parse" the regex to match the structures we're aware of, and reject any that use chunking we don't recognize.

Since qwen3.5 changes the chunks used (like strict single digit isolation \p{N}), we can support both qwen2.5 and 3.5 chunking styles via explicit flags in the header.

We'll also hardcode bytelevel pretokenization and decoding, for now. Again, can adapt as needed.

For now, we parse every field from the JSON, assert that they specify the behaviors we support where needed, and extract configuration.

For BPE merging, we have a set of rules: ltoken + rtoken == resulttoken. The order of the rules determines their priority.

We want to be able to apply merges rapidly. To facilitate rapid lookup of possible merges by token ID, we start by building up a set of all merges: (ltoken, rtoken, result, rank). We sort by ltoken, and construct a table. We start by mapping from token zero to merge rule zero. For each token, we write its merge rules to the main list, and increment the offset by its count. If there are none, we do not advance.

Because array slice lookups require an upper boundary for the last token slice, the offset table stores nvocab + 1 entries, with offset[nvocab] = nmerges.

So for instance, given token 0 has 3 merges, token 1 and 2 have none, and token 3 has 3 merges:

table: [0, 3, 3, 3, 6]

We can thus quickly look up the full set of merge rules for a token by looking at *its* index in the offset table, *and the next one*. Token 0 starts at merge rule #0, and has 3-0 == 3 rules. Tokens 1 and 2 start and end at rule #3; they have no merges. Token 3 starts at #3 and ends at #6; it too has 3 merges.

This gives an O(1) lookup for all merges - and since ltoken is now implicit in the lookup path, we can drop it from the merge rule, so all we need is the rtoken, the rank, and the target token.

# Details

Beginning of the file is a 4096-byte header block:

* magic [4]byte: "NOAI"
* version uint32 set to 3
* 37 uint32 parameters:
  * arch uint32 [enum: 1=AQWEN2, 2=AQWEN3, 3=AQWEN35, 4=AQWEN4]
  * dmodel, dff, nlayers, nheads, nkvheads, dhead, nvocab, maxseq uint32
  * bos, eos, imstart, imend, thinkstart, thinkend uint32 (token IDs, 0xFFFFFFFF if unused)
  * rmsnormeps, ropetheta float32 (stored as raw uint32 bit patterns)
  * repetitionpenalty, topp, temperature float32, topk uint32
  * pretokflags uint32 (bitmask flags for chunk acceptance)
  * nstrpool uint32
  * nmerges uint32
  * ntensors uint32
  * tiedembed, hasbias, hasqknorm uint32
  * linear_conv_dim, linear_val_dim, linear_nvheads, linear_kernel, linear_d_v uint32
  * nexperts, nexperts_used, moe_dff, norm_topk_prob uint32
* layer_types [128]byte (array of uint8 flags: 0=LAYER_FULL_ATTN, 1=LAYER_LINEAR_ATTN)
* layer_moe [128]byte (per-layer MoE flag)
* 5 uint32: partial_rotary_factor (float32 bits), attn_output_gate, shared_dff, and two
  reserved slots that formerly held `mtp_nlayers` and `mtp_dedicated_embed` — written as
  0, read and discarded on load, kept only for layout stability. MTP weights live only
  in the sidecar now; `mtp_dedicated_embed` is dead. **When the format is next broken
  for any other reason, physically delete these reserved slots instead of carrying them
  forward.**
* 14 uint32 (always written; read only when arch == AQWEN4, zero otherwise):
  hccount, hclowrank, idxnheads, idxkvheads, idxheaddim, idxcompress, idxbudget,
  pleembeddim, pleconvk, plengram, pleheads, plenshards, pletotalrows, plerowdim
* layerple [128]byte (per-layer PLE flag)
* plemult [8], pleoffsets [32], plevocabs [32] uint64 (PLE n-gram head multipliers, row
  offsets, and vocab sizes; beyond the meaningful counts — ngram for plemult,
  (ngram-1)*heads for the other two — they are zero padding keeping the arrays fixed-size)
* padding to 4096 bytes

After the header block:

1. Vocabulary string pool (`strpool`): `nstrpool` bytes of raw characters with embedded null terminators.
2. Vocabulary descriptor table (`tokoff`): `nvocab * uint32`. Each entry is a byte offset into `strpool`.
3. Byte-to-token lookup table (`bytetotok`): `256 * uint32` (1024 bytes) mapping raw byte values to token IDs.
4. Merge CSR offset table (`csroff`): `(nvocab + 1) * uint32`. Rapid lookup table pointing into the merge rules array.
5. Merge rules (`merges`): `nmerges * 12` bytes. Each rule consists of 3 uint32s: `rtoken`, `rank`, `target`.
6. Padding to 64-byte alignment boundary.

Tensors are written inline sequentially. Each tensor consists of a 64-byte header followed immediately by payload bytes:

* Tensor header (64 bytes):
  * kind uint32 [enum: 0=F32, 1=F16, 2=BF16, 3=I32, 4=I8, 5=Q8_K64, 6=Q4_K128, 7=Z7_K128, 8=D2_5H_K64]
  * rows uint32
  * cols uint32
  * 52 zero/reserved bytes
* Tensor payload: raw tensor element bytes, padded to 64-byte alignment boundaries.

Tensors are ordered strictly by architectural sequence. `layerread()` in loader.c is
the source of truth for the per-layer order:

1. `tokenembeddingtable` (token embeddings)
2. Layer 0 through `nlayers - 1` blocks, each:
   * PLE tensors (only when `layerple[layer]` is set, AQWEN4): `plekey`, `pleval`, `pleconvw`, `plenormconv`, `plenormkey`, `plenormquery`
   * Attention block:
     * AQWEN4: hyper-connection weights `hcnorm`, `wdown`, `wup`, `winject` (these replace `rmsattweight`)
     * otherwise: `rmsattweight`
     * Full attention (`LAYER_FULL_ATTN`): `wq`, `wk`, `wv`, `wo` (plus `q_norm`, `k_norm` if `hasqknorm` is set; plus `idxqk`, `idxqnorm`, `idxknorm` when AQWEN4 with index heads; plus `bq`, `bk`, `bv` if `hasbias` is set)
     * Linear attention (`LAYER_LINEAR_ATTN`): `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `conv1d_w`, `dt_bias`, `A_log`, `lin_norm`, `out_proj`
   * FFN block:
     * AQWEN4: hyper-connection weights `hcnorm`, `wdown`, `wup`, `winject` (these replace `rmsffnweight`)
     * otherwise: `rmsffnweight`
     * MoE (`layer_moe[layer]` set): `gate`, then per expert `ew1`, `ew3`, `ew2` (expert-major: all three tensors of each expert in sequence); if `shared_dff > 0`, then `shared_gate`, `sharedw1`, `sharedw3`, `shared_w2`
     * dense: `w1`, `w3`, `w2`
3. Final normalization: AQWEN4 emits the hyper-connection mixer tensors (`hc_norm.weight`, `input_mix_weight_down.weight`, `input_mix_weight_up.weight` under `hyper_connection_mixer`); other architectures emit `rmsfinalweight`
4. Output vocabulary head (`wcls`), omitted from file stream if `tiedembed` is 1

# Sidecars

Two auxiliary files can accompany the main `.ai` model. Both are optional, and both
are cross-checked against the main header at load time, so a mismatched pair fails
at the header check instead of mid tensor read.

## MTP drafter sidecar (`.mtp`, magic "NOAM", version 1)

Holds the multi-token-prediction (drafter) weights: emitted by `safetensors -S
<out.mtp>`, loaded by `fs`/`infer` via `-W <sidecar>` (auto-derived from the model
path, or `none` to disable). The main file's MTP header slots are zeroed; the
sidecar is the sole MTP mechanism. 4096-byte header, then the tensor sequence in
the same 64-byte-header format as the main file:

* magic [4]byte: "NOAM"
* version uint32 set to 1
* mtp_nlayers, arch, dmodel, nvocab, nexperts, nexperts_used uint32 (the last five
  are cross-checked against the main model)
* drafter_type uint32 (0 = MTP, 1 = DFlash2; other values are rejected)
* When `drafter_type == 1` (DFlash2), additional header fields immediately follow:
  `dff, nheads, nkvheads, dhead, sliding_window, block_size, mask_token_id, conv_k, conv_group_size, selector_rank, selector_top_k, ntargetlayers, is_causal` (13 uint32), `rope_theta, rmsnorm_eps` (2 float32 bits), and `target_layer_ids[16]` (16 uint32). Tensors follow in order: 6 global (`fc`, `hidden_norm`, `norm`, `sel_hproj`, `sel_pred`, `sel_succ`) then `nlayers * 15` per-layer (`input_norm`, `attn_conv_base`, `attn_conv_proj`, `wq`, `wk`, `wv`, `wo`, `q_norm`, `k_norm`, `post_attn_norm`, `mlp_conv_base`, `mlp_conv_proj`, `w1`, `w3`, `w2`).
* padding to 4096 bytes

Tensor sequence: `mtp.pre_fc_norm_embedding`, `mtp.pre_fc_norm_hidden`, then for
AQWEN4 `mtp.fc_embedding`, `mtp.fc_hidden`, and the three `mtp.hyper_connection_mixer.*`
tensors (other architectures: `mtp.fc`, `mtp.norm`), then `mtp_nlayers` layer blocks
in the same per-layer order as the main file (`layerread` with ismtp=1: the PLE
tensors are skipped; the hyper-connection and MoE/dense layout is identical).

## PLE n-gram embedding table (`.ple`, magic "AIPLE001")

Holds the per-layer-embedding n-gram table for AQWEN4 PLE layers: emitted by
`safetensors -P <out.ple>` (quantized independently via `-p bf16|q8|q4`), loaded via
`-E <plefile>|none` (auto-derived from the model path when not given). 4096-byte
header, then `totalrows` rows of `rowbytes` bytes each, shard-major (shard 0's rows,
then shard 1's, ...):

* magic [8]byte: "AIPLE001"
* kind uint32 [enum: 0=PLE_BF16, 1=PLE_Q8K32, 2=PLE_Q4K32]
* totalrows, rowdim, rowbytes uint32 (rowbytes: BF16 = rowdim*2, Q8K32 = rowdim/32*34,
  Q4K32 = rowdim/32*18; rowdim must be divisible by 32 for the K-quant kinds)
* ngram, heads, embeddim uint32, then one reserved uint32
* plemult [8], pleoffsets [32], plevocabs [32] uint64 (same arrays as the main header's
  PLE section, cross-checked against it)
* padding to 4096 bytes
* row data: `totalrows * rowbytes`

The writer emits rows with the magic set to "AIPLE000" as a placeholder and overwrites
it with "AIPLE001" only after every row lands, so a file still showing "AIPLE000" is a
truncated write. The runtime reads rows on demand from the sidecar fd (CPU path: a
`pread` at the row offset), so the table needs no resident copy; the main `.ai` file
carries only the per-layer PLE projection tensors.
