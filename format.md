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

# Config

Relevant fields from config.json, for import from safetensors:

From qwen2.5, qwen3, qwen3.5:

* architecture (AQWEN2, AQWEN3, AQWEN35)
* dimension sizes (dmodel, dff, nlayers, nheads, nkvheads, headdim); useful for xrefing, tensors are source of truth, but needed by `aisessioninit()` to size state buffers
* linear attention parameters (linear_conv_dim, linear_val_dim, linear_nvheads, linear_kernel, linear_d_v)
* bos, eos, imstart, imend, thinkstart, thinkend (hardcoded token IDs in header)
* rmsnormeps, ropetheta: important parameters
* repetitionpenalty, topp, topk, temperature: default sampling params
* tiedembed, hasbias, hasqknorm: structural execution flags
* layer_types: per-layer attention architecture selection (full attention vs linear attention)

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
* version uint32 set to 1
* 33 uint32 parameters:
  * arch uint32 [enum: 1=AQWEN2, 2=AQWEN3, 3=AQWEN35]
  * dmodel, dff, nlayers, nheads, nkvheads, dhead, nvocab, maxseq uint32
  * bos, eos, imstart, imend, thinkstart, thinkend uint32 (token IDs, 0xFFFFFFFF if unused)
  * rmsnormeps, ropetheta float32 (stored as raw uint32 bit patterns)
  * repetitionpenalty, topp, temperature, topk float32 / uint32
  * pretokflags uint32 (bitmask flags for chunk acceptance)
  * nstrpool uint32
  * nmerges uint32
  * ntensors uint32
  * tiedembed, hasbias, hasqknorm uint32
  * linear_conv_dim, linear_val_dim, linear_nvheads, linear_kernel, linear_d_v uint32
* layer_types [128]byte (array of uint8 flags: 0=LAYER_FULL_ATTN, 1=LAYER_LINEAR_ATTN)
* padding to 4096 bytes

**Note (MTP sidecar; header slots reserved):** MTP weights no longer live in the main
`.ai` file — they are emitted to a separate sidecar and loaded opt-in via `-W`. The
header uint32 slots that formerly held `mtp_nlayers` and `mtp_dedicated_embed` are now
written as 0 and ignored on load, kept only for layout stability. `mtp_dedicated_embed`
is dead (write-only everywhere) and is being dropped from the `AI` struct entirely.
**When the format is next broken for any other reason, physically delete these reserved
header slots instead of carrying them forward.** (Heads up: this header spec is stale —
it predates MTP, PLE, the hyper-connection fields, and the current quant kinds.)

After the header block:

1. Vocabulary string pool (`strpool`): `nstrpool` bytes of raw characters with embedded null terminators.
2. Vocabulary descriptor table (`tokoff`): `nvocab * uint32`. Each entry is a byte offset into `strpool`.
3. Byte-to-token lookup table (`bytetotok`): `256 * uint32` (1024 bytes) mapping raw byte values to token IDs.
4. Merge CSR offset table (`csroff`): `(nvocab + 1) * uint32`. Rapid lookup table pointing into the merge rules array.
5. Merge rules (`merges`): `nmerges * 12` bytes. Each rule consists of 3 uint32s: `rtoken`, `rank`, `target`.
6. Padding to 64-byte alignment boundary.

Tensors are written inline sequentially. Each tensor consists of a 64-byte header followed immediately by payload bytes:

* Tensor header (64 bytes):
  * kind uint32 [enum: 0=F32, 1=F16, 2=BF16, 3=I32, 4=I8, 5=Q4_0, 6=Q8_0]
  * rows uint32
  * cols uint32
  * 52 zero/reserved bytes
* Tensor payload: raw tensor element bytes, padded to 64-byte alignment boundaries.

Tensors are ordered strictly by architectural sequence:

1. `tokenembeddingtable` (token embeddings)
2. Layer 0 through `nlayers - 1` blocks:
   * Attention weights:
     * Full attention (`LAYER_FULL_ATTN`): `rmsattweight`, `wq`, `wk`, `wv`, `wo` (plus `q_norm`, `k_norm` if `hasqknorm` is set; `bq`, `bk`, `bv` if `hasbias` is set)
     * Linear attention (`LAYER_LINEAR_ATTN`): `rmsattweight`, `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `conv1d_w`, `dt_bias`, `A_log`, `lin_norm`, `out_proj`
   * FFN weights: `rmsffnweight`, `w1`, `w3`, `w2`
3. Final RMSNorm weights (`rmsfinalweight`)
4. Output vocabulary head (`wcls`), omitted from file stream if `tiedembed` is 1
