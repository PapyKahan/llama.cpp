# Server

Changes to `llama-server` that are not about the drafter (see [speculative.md](speculative.md) for those).

## KV admission

With `--kv-unified`, the slots share one KV cache of `--ctx-size` cells, and each slot may use all of it. Upstream gives
the cells to whoever asks first: when the running requests together outgrow the cache, the server retries the batch in
smaller sub-batches and then fails every request being processed with "Context size has been exceeded", and the clients
that retry start over from an empty cache. An agent session meets it as soon as its subagents run at once: a main
conversation of 59K that kept working beside three subagents that grew to 64K, 100K and 88K failed all three, again on
every retry. The RAM prompt cache with `--cache-idle-slots` only frees the slots that wait; these were all running.

`--kv-admission` (on by default with a unified cache and more than one slot, for every model whose memory is bounded by
cells; off for a model without memory or with recurrent states only) gives the cache to the tasks in the order they
took their slot, as exllamav3's generator and vLLM's scheduler do:

- Each task reserves the cells it holds once it has the room its next step needs: its whole prompt while that is
  processed, then its tokens plus one verification (the sampled token, the draft and the pads). A child of an
  `n_cmpl > 1` request reserves only the cells past the prefix it shares with its parent.
- A new task starts only when no task before it waits and its reservation fits beside theirs with a margin of
  `min(-b, n_ctx / 16)` cells. Otherwise it takes its slot and waits suspended: once launched (a launch that fails leaves
  the slot as it was), the slot's previous state goes to the prompt cache, where the task's prompt is loaded from when
  it is admitted; without a prompt cache, the cells the task can reuse wait in host memory, or are freed when it shares
  nothing with them. A parent task and its children, never suspended, wait in the queue instead.
- At the start of each iteration of the server loop, the tasks are walked in order. When the reservations outgrow the
  cache, the first task that no longer fits and every task after it are suspended: the target's and the drafter's
  state of the slot is copied to host memory (`llama_state_seq_get_data_ext`) and its cells are freed. Nothing else of
  the slot changes, so its sampler, draft, checkpoints and the drafter's carried-over rows wait with it.
- A suspended task is resumed, in order, once its reservation fits with the same margin, so that the tasks before it,
  which grow, do not suspend it again at once; the restore may place its cells anywhere. While cells it needs are still
  held by a task outside the reservations, it waits; it fails only when nothing else holds cells.
- The idle slots give their cells first, the least recently used first and only as many as needed, saved to the prompt
  cache when there is one; a state loaded from the cache may be longer than the task's prompt, so every idle slot makes
  room for it.
- The suspended states count against `--cache-ram`: the prompt cache drops its oldest entries to keep both together
  within it. A task that ends while suspended (its client left) leaves its state to the prompt cache, as an ended task
  leaves its cells to its slot.

The first task in the order always runs, so the server always makes progress. Parent and child tasks, embeddings,
reranking, decisions, TTS and realtime slots are never suspended; they count in the reservations as their prompt and
tokens, which for TTS and realtime slots is less than they hold, and the restore waits for the cells they hold. The
costs: room left unused while an earlier task waits for more than the free cells; a pause for the suspended client,
whose stream stays open (a task waiting before it starts has not sent its headers, as one waiting for a free slot);
the wait counts in its `t_max_predict_ms` and its timings; the host memory of the suspended states, at most the cache
of every other slot. A fatal decode error still fails every task, the suspended ones included.

The log reports each event at the info level (`waits for room in the KV cache`, `suspended: ... MiB in host memory`,
`resumed`), and `/slots` gives `is_suspended` per slot.
