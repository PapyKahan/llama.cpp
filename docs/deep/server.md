# Server

Changes to `llama-server` that are not about the drafter (see [speculative.md](speculative.md) for those).

## KV admission

With `--kv-unified`, the slots share one KV cache of `--ctx-size` cells, and each slot may use all of it. Upstream gives
the cells to whoever asks first: when the running requests together outgrow the cache, the server retries the batch in
smaller sub-batches and then fails every request being processed with "Context size has been exceeded", and the clients
that retry start over from an empty cache. An agent session meets it as soon as its subagents run at once: a main
conversation of 59K that kept working beside three subagents that grew to 64K, 100K and 88K failed all three, again on
every retry. The RAM prompt cache with `--cache-idle-slots` only frees the slots that wait; these were all running.

`--kv-admission` (on by default; only with a unified cache and more than one slot) gives the cache to the tasks in the
order they took their slot, as exllamav3's generator and vLLM's scheduler do:

- Each task reserves the cells it holds once it has the room its next step needs: its whole prompt while that is
  processed, then its tokens plus one verification (the sampled token, the draft and the pads).
- A new task starts only when no task before it waits and its reservation fits beside theirs. Otherwise it takes its
  slot suspended: the slot's previous state goes to the prompt cache, and the task's prompt comes back from it when the
  task is admitted (without a prompt cache, the slot's cells are saved as below).
- Before each step, the tasks are walked in order. When the reservations outgrow the cache, the first task that no
  longer fits and every task after it are suspended: the target's and the drafter's state of the slot is copied to host
  memory (`llama_state_seq_get_data_ext`) and its cells are freed. Nothing else of the slot changes, so its sampler,
  draft, checkpoints and the drafter's carried-over rows wait with it.
- A suspended task is resumed, in order, once its reservation and one more batch of cells (`-b`) fit, so that the tasks
  before it do not suspend it again at once; the restore may place its cells anywhere.
- The idle slots give their cells first (saved to the prompt cache when there is one) whenever the running tasks need
  them, which also makes room before an image chunk, whose decode never retried on a full cache.
- The suspended states count against `--cache-ram`: the prompt cache drops its oldest entries to keep both together
  within it.

The first task in the order always runs, so the server always makes progress. Parent and child tasks (`n_cmpl > 1`),
embeddings, reranking, decisions, TTS and realtime slots are never suspended; they count in the reservations, and a
task that still does not fit beside them waits. The cost is room left unused while an earlier task waits for more than
the free cells, and a pause for the suspended client (its stream stays open).

The log reports each event at the info level (`waits for room in the KV cache`, `suspended: ... MiB in host memory`,
`resumed`), and `/slots` gives `is_suspended` per slot.
