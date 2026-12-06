# Before upstreaming

No pull request is planned yet. This file lists the work to do first, then a possible split for when it is time, and
what was tried and dropped so that nobody repeats it.

## Work to do first

### Rebase and dependencies

- The branch merges upstream `master` (last on 2026-12-06, `d80eed8d8`; before that `72a780e6a`, `115deee8e` and
  `8ca5a8008`), so the commit hashes below stay valid. What the merge of 2026-12-06 changed for the branch:
  - Upstream's MoE cache reads the uploaded experts of mmap'd model files with direct I/O when they do not fit in RAM
    (#33698). The branch's host copies can move (the exclusive core), so an upload goes to that reader only while its
    host copy is still where the mapping put it, for the cache misses and for the experts of large batches; the
    background admissions upload from the host copies as before. The branch's load modes that pin the experts (`dio`,
    `mlock`) do not mmap them, so the reader stays off there.
  - Upstream's few-row MMQ for F8_E4M3 weights (#33584) is chosen after the branch's row kernel for float weights
    (`GGML_CUDA_MMVF_ROWS`, opt-in), which takes no quantized type.
  - The d2t draft-vocabulary trim of Qwen 3.5 MTP heads (#29143) applies to an MTP file that carries a `d2t` tensor; the
    branch's `--spec-draft-vocab` trims at run time and is a separate switch.
- What the merge of 2026-12-04 changed for the branch:
  - Upstream's decision API (#33305) replaces `decision_order` / `decision_group` with `span` / `span_type` /
    `attn_scope`; the branch's `pad` entries follow them, and `llama_batch_ext_set_pad` and `llama_prefetch_token` stay.
  - The flash-attention bias API is renamed (#33178: `fattn_bias_indexed`, `bias` / `bias_idxs`). The branch's biased
    single token on the tensor-core kernel and its node order for the one-kernel relative table keep their job under
    the new names; the compact sparse path converts only the listed `kv_rows` rows (#33427).
  - Upstream's in-place short-conv fusion (#33504) replaces the branch's `state_in_place`, without its one-slot
    condition: a verification batch with several rollback slots keeps the fused kernel (test cases added).
  - Upstream's flat `CONCAT` kernel (#33389, dim 0 up to 128) and float4 `depth_mix` (#33507) replace the branch's.
  - Qwen4 support (#33626), cherry-picked before the merge, came in twice: the dense FFN block is kept once.
- What the merge of 2026-11-28 changed for the branch:
  - The MoE cache's graph code moved out of `llm_graph_context` into `llama_moe_cache::build_lookup` / `build_experts`
    (#32157); host mode posts its request around them in `build_moe_ffn`, and a layer with weight or input scales
    (#32669) stays out of host mode, as one with biases does. The slot map reads the experts per token from the lookup
    (#33133), which the branch's plan takes too.
  - The tensor-core flash attention takes its K/V types as template parameters (#32901): the branch's in-place loaders
    of a q5_1 / q8_0 cache are the instances with `type_K == type_V`, whose rows are addressed in bytes, and its kv_rows
    instances (`use_rows`) are what upstream calls `KV_indirection`, chosen per kernel instead of on Turing and newer
    for every kernel. The K/V block rotation of #32407 runs with multi-stage loading only, so never for a quantized
    cache.
  - Upstream rolls the Qwen 3.5 family back by replay (#31669). The branch keeps the snapshots for it unless
    `LLAMA_RS_REPLAY=1`, as its state marks live in the snapshot groups.
  - `llama-memory-hybrid-idx.cpp` keeps the branch's k-pool layout update: upstream's prefix kept over an edit
    (#32137) does the same as the branch's, and its scoring of the ubatch sequences' pools only (#32519) is not taken.
  - The fusion code moved to `ggml-cuda/fusion.cu` (#33087), with the branch's amax fusion and the zeroed rows of
    negative ids after the fused gate/up/GLU kernels. Upstream's row reduction of `POOL_1D` (same job) replaced the
    branch's.
- Upstream
  now has #30640, #30965 and #31243 (the k-pool selection built over the cache cells, whatever the kq_mask shape): the
  branch builds its selection the same way and adds the query chunks of #30815's earlier version. #30815 (open) has
  since moved the chunks into code shared with glm5-next: resolve against it once it lands.
- The MoE work builds on #30966 (`--moe-cache-cpu-share`), now merged upstream with #31233 (ClassLRU) and #31888: since
  the merge of 2026-11-12 the branch carries upstream's cache policy and CPU part, with its pending and exclusive slots,
  tail skip and background admissions added to the policy. Host mode bypasses that path in the measured setup, and it
  has not been run on the device since the merge.
- #26631 (merged) makes a -1 id in `MUL_MAT_ID` a skipped slot with a zero result row on every backend but CUDA
  (`[TAG_MUL_MAT_ID_SKIP]`). The branch's CUDA path skips negative ids for a result marked by
  `ggml_mul_mat_id_set_negative_ids`, after the fused gate/up/GLU kernels too: made unconditional, it would cover CUDA
  and the mark could go.
- Upstream's MMQ lays the tiles of `MUL_MAT_ID` out as tile specs (#31047), which replaced the branch's tile map; the
  branch's counting sort of the ids writes them, for the fused gate/up/GLU kernel (#31188, #29948) as for the unfused
  one.
- Upstream's unified cache attends through `kv_rows` (#29510), which the branch's in-place loaders of a quantized cache
  do not take: a quantized cache keeps the dense mask. The loaders would need the row indirection first.
- Upstream's MTP reads the target rows from a device buffer (#31927); the branch keeps the host rows while the
  background catch-up is on, as it reads the rows of a batch while the target decodes the next one.
- #30448 (AVX2 IQ3_S/IQ3_XXS dot products) is no longer on GitHub (404 on 2026-10-28); the branch keeps its two commits.
- #30380 (trimmed draft vocabulary) was closed upstream: talk to its author before building on it.

### Switches

- Turn the environment variables that stay into parameters (`llama_context_params`, `common_params`, command-line
  options with documented defaults); [reference.md](reference.md) lists them all.
- Drop the switches whose experiment ended: `LLAMA_SPEC_PAD` (superseded by graph slots), `LLAMA_MOE_HOST_POLICY=graph`,
  `LLAMA_MOE_CACHE_ASYNC` (superseded by host mode), `GGML_CUDA_HOST_BUFFER_CACHE`, and decide which profiling switches
  (`LLAMA_PROFILE_UBATCH`, `GGML_SCHED_PROFILE`, `LLAMA_KPOOL_CHECK`) are worth keeping.
- Make the clear wins the default where they are safe (the counting sort of the ids already is).

### Portability

- Host mode needs mapped host memory and device-side waiting on it: CUDA only today (proc addresses). Decide what other
  backends do (fall back to the plain cache path) and check HIP.
- The cache phases need VMM buffers (CUDA). The exclusive core needs memfd and `fallocate` (Linux); elsewhere it must
  stay off cleanly.
- The host kernels (`ggml_cpu_row8_*`) and #30448 are AVX2: add the scalar path at least, and check ARM.
- Host mode supports plain MoE layers (separate gate, up and down, no biases or scales) and a few activation clamps;
  every other layer falls back. Besides `qwen4exp`, the MoE work runs Ornith-1.5-122B (`qwen35moe`: 256 experts, top-8,
  DeltaNet with full attention every fourth layer, a separate MTP drafter); other architectures remain to check.
- Host mode assumes a single device holds the cached layers; multi-GPU expert caches need a decision.

### Tests and validation

- `test-backend-ops` cases for `ggml_lightning_indexer_ext`, `ggml_mul_mat_id_set_negative_ids`, MMQ at many tokens with
  the sort of the ids, the compact sparse flash attention, and the quantized-to-F16 CPY.
- The host ops (`GGML_OP_MOE_HOST_POST/WAIT`) block on host threads: they need a harness of their own (a host service
  answering in a test).
- Unit tests for the cache bookkeeping: the service policy, the phases, and the exclusive core's invariants (every expert
  either cached in an exclusive slot with no host copy, or with exactly one host copy; spares never referenced).
- State marks against cut batches: a test needs a small hybrid model (a standalone program compared the states, the
  final logits, the tokens after them and the marks restored: bit-identical on the CPU, within the noise of the batch
  shapes on CUDA).
- Perplexity and KL divergence for every approximation (tail skip) and every path that changes the arithmetic (host mode,
  the host share of large batches), on standard sets and on more than one model.

### Code

- `src/llama-moe-cache.cpp` grew by 2,400 lines: split it (policy, phases, prefetch coupling, host coupling, exclusive
  core) before review.
- Comments and naming to upstream's style; no experiment leftovers.
- Thread safety documented where it rests on protocol rather than locks (the host location table, read by the host
  workers while the service thread moves copies).

### Known issues

- Short follow-up turns are slower than Strata's: a turn of up to 256 tokens runs in the small phase, 128-token batches
  whose misses the host computes, now in one pass (Flash-Next 1.08 s for +100 tokens against 0.72 s, 1.20 to 1.23 s for
  +300 against 0.96 s; Ornith-1.5-122B about 1.65 / 1.65 s, see
  [measurements.md](measurements.md#one-pass-per-turn)). The three checkpoints of a turn are copied to host memory
  before its first token, about 0.1 s. From 1000 tokens on, the measured host share and the lent memory make the branch
  faster than Strata (see [measurements.md](measurements.md#measured-host-share-and-lent-memory)).
- The host's row8 kernels have no unpacker for the K-quants: their `vec_dot` is already among the cheapest of the host's
  types, and an unpacker carrying their minimums did not beat it (see
  [measurements.md](measurements.md#iq2_xs-on-the-host)).
- The start loads all 47.7 GiB of experts before the exclusive core releases its share: loading the exclusive experts
  straight into the cache would remove that peak.
- The exclusive core needs the cache profile, so the very first session has none.
- Over a long session, exchanges scatter the host copies, so large-batch uploads go in smaller pieces (at most about
  2.5 % slower, measured for 0.7 MB pieces against large ones).
- The recurrent snapshots of a sequence are lost when the cache moves its cell: a ubatch gathers its sequences into
  consecutive cells, and the cell it moves out keeps only its last state (`src_cell.rs_max = 0` in
  `llama_memory_recurrent::find_slot`). A batch that holds one slot's draft verification and another slot's prompt is
  split into two ubatches; when the second one moves the first slot's cell, the rejection of a draft token cannot roll
  it back, and the server aborts in `common_context_seq_rm` ("failed to remove sequence 1 with p0=1236"). Seen with
  Qwen4-35B-A3B, MTP drafts, three slots and requests with tools, on the installed build as on the merge of 2026-12-06.
  `LLAMA_RS_REPLAY=1` does not abort, at the cost of the state marks (follow-ups about 1 s slower, see
  [measurements.md](measurements.md#the-merge-of-upstream-d80eed8d8)). The fix is to move the snapshot planes with the
  cell, or to keep spare cells so that a gather moves no cell with live snapshots.
- Server (upstream, not this branch's changes): with `--kv-unified`, a text batch that finds no room purges the first idle
  slot in index order, which is often the live session, and an image chunk does not purge and retry at all, so a long
  agent session failed on a screenshot while two stale slots held 120K cells. A small server PR: least recently used
  slot first, and make room before an image chunk.

## A possible split, later

Independent of the rest, small:

1. QSA key pool reserved per KV stream (`7ba73dd54`, one line).
2. A backend sampler chain like the one it replaces keeps the scheduler's reservation (`77ad0af04`); every `-bs` user
   pays 30–45 ms per request without it.
3. CUDA MMQ for `MUL_MAT_ID` at many tokens: counting sort of the ids (part of `e2ff90695`; upstream's tile specs
   replaced its tile map).
4. CUDA MMVF for few long rows (part of `e1cd4e00f`).
5. CPY from a contiguous quantized tensor to F16 (part of `e2ff90695`).
6. Server: balanced prompt chunks (part of `acab26f2b`), checkpoint tail as a parameter (`f222e5947`).

`qwen4exp`, after the QSA rebase:

7. QSA chunk scratch freed, K/V converted once per layer (`c44d385f4`, part of `65dc51115`).
8. k-pool layout updated incrementally, tables kept across ubatches, build state in the memory (part of `65dc51115`,
   `b1351e725`, `a93fd2f96`).
9. Lightning indexer on tensor cores and reading pooled keys in place (`0bfe8cb7a`, `d5379bd75`).
10. Compact sparse flash attention and its single-token path (part of `e2ff90695`).
11. N-gram rows: raw gather, threads, `MADV_RANDOM`, read-ahead of drafted tokens (part of `65dc51115`, `27adb1e7d`).
12. MTP layer cropped to its output rows (`b669e4293`).

Speculative decoding, general:

13. Graph slots and `ggml_backend_sched_new_shared` (`e51d84af8`).
14. Cumulative draft stop as a parameter, with the draft trace (`ce345f505`, `027048e39`).
15. Asynchronous catch-up of prompt chunks and the context wait/defer helpers (parts of `acab26f2b`, `8fa30b1ee`).
16. State marks and a turn in one pass (`d14f39714`, `3e6618196`).

Expert offload, after #30966, best preceded by a design discussion upstream (graph ops that wait on host threads, mapped
mailboxes, a service thread that must make no CUDA call):

17. Expert prefetch for large batches (`0e80359ad` to `ddd0cfe81`, part of `65dc51115`).
18. Host mode, its ops and the row8 host kernels (`e1cd4e00f`, `2b37cca0f`, `1f42db592`).
19. Service-thread policy, cache phases on VMM buffers, re-admission of lent slots, the large phase's buffers in the
    lent memory (`a29262c1e`, `991413bff`, part of `8060a31c7`, `b83aeb575`).
20. Cache profile (part of `8060a31c7`).
21. Large batches shared with the host, the share measured (`d8b10a771`, `70d3d4ba7`, `3cce2f756`).
22. Tail skip, opt-in (`012d9f7ef`).
23. Exclusive core and memfd host buffers (`170656bca`).

## Tried and dropped

| Idea | Result |
|---|---|
| ik_llama.cpp instead of llama.cpp | slower on this model in every test |
| QSA query chunks without freeing each chunk's scratch | larger compute buffer, not smaller |
| Expert prefetch v2 (cached experts copied by the worker, out-of-order staging) | slower than v1 |
| Four prefetch slots | prefill collapsed to about 800 tok/s |
| Faster cache adaptation (64–128 swaps per window) | the uploads delayed the graphs' own transfers: net loss |
| Small-phase batches of 256 to 1024 tokens for mid-size prompts | no better than the large phase |
| Queued user-input copies with one synchronization per split | decode within noise, prefill −6 % |
| Padded verifications | beaten by graph slots without padding |
| Drafting the next window during the verification | slightly negative overall |
| Folding the catch-up into the first draft step | at most 0.3 ms per step |
| n-gram drafts ahead of the MTP | uncapped windows broke the verification shape; capped, no drafts |
| Five-token verifications (`n_max 4`) | cost more than their extra drafts return |
| Hottest-first re-admission after large batches | no visible change |
| Exclusive core by giving back and refilling each expert's host copy | 2 GiB of kernel memory for 73,700 registrations; a long-window tier raised misses from 19 to 26 % |
| Evicted experts taking back their old host slot | 0.6 % of downloads saved (5 % with 64 spares) |
| Transparent huge pages on the host experts | the compaction got the whole login session killed by systemd-oomd |
| Lower-rank draft vocabulary scorer, fewer dynamic rows | not adopted: needs a proper A/B (single runs: 0.80–0.81 ms per draft step instead of 0.89, rows 0 loses 1–3 % accepted drafts on code) |
