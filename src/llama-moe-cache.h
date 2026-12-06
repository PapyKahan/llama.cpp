#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // called before each graph compute
    void begin();

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // whether expert e of the host weight w is in the cache of the device of backend
    bool cached(ggml_backend_t backend, const ggml_tensor * w, int64_t e) const;

    // the host copy of expert e of the host weight w, which the cache may move (LLAMA_MOE_CACHE_EXCLUSIVE); nullptr if
    // the expert has none, it is then in the cache
    const void * host_data(const ggml_tensor * w, int64_t e) const;

    // with the exclusive core, the device that must compute the experts of the host weight w that no slot or host part
    // takes: their host copies are not where w places them, so the CPU cannot read them from w, and the device gets
    // them through copy_experts and host_data instead; nullptr without the exclusive core or for a weight not cached
    ggml_backend_t excl_backend(const ggml_tensor * w) const;

    // host mode (LLAMA_MOE_HOST): for small batches the device computes the cached experts of a layer and the host the
    // others (llama-moe-host), a layer posts its request and waits for the answer with these
    struct host_part {
        ggml_backend_t backend   = nullptr;
        ggml_tensor *  state     = nullptr; // I32 on the device, the state of the mailbox
        void *         mailbox   = nullptr;
        int32_t        offs[5]   = {};      // the ids, slots, weights, input and slot table in the mailbox
        int32_t        off_y     = 0;       // the answer in the mailbox
        int32_t        off_yh    = 0;       // batches: the answer in half precision, and the flags of its rows
        int32_t        off_yflag = 0;
        int32_t        n_expert  = 0;
        int32_t        zero_base = 0;       // the first zero slot of the bank of the layer
    };

    // false if layer il does not run in host mode for n_tokens
    bool get_host_part(int32_t il, int64_t n_tokens, host_part & hp) const;

    // host mode with phases: large batches of up to max_batch tokens may share the experts the core lacks with the host
    void init_batch(int32_t max_batch);

    // before the graph of a large batch of n_tokens (0 before any other graph): which experts the host computes for it;
    // upload_rate: the bytes per second the expert uploads get, 0 if not measured
    void begin_batch(int64_t n_tokens, double upload_rate);

    // whether the batch begun wants end_batch, once its graph is done: seconds from the start of its graph to the end of
    // the device's work, the bytes uploaded for it
    bool end_batch_wanted() const;
    void end_batch(double seconds, int64_t bytes_uploaded, double upload_rate);

    // whether the batch begun is shared with the host: its graph posts to the host, so no graph without the posts is
    // reused for it, nor one with them for a batch that is not
    bool batch_shared() const;

    // false if layer il does not share its n_tokens with the host; the part posts with ggml_moe_host_post_batch
    bool get_batch_part(int32_t il, int64_t n_tokens, host_part & hp) const;

    // whether the host computes expert e of the host weight w in the current large batch, so it is not uploaded
    bool host_computes(const ggml_tensor * w, int64_t e) const;

    // phases (LLAMA_MOE_CACHE_PREFILL_MIB): the cache lends part of its memory while large batches run
    bool has_phases() const;

    // before the batches of the other phase: large batches run with the core of the cache and the memory it lends,
    // small ones in host mode with the whole cache; the context then reserves its compute buffers for the phase
    void set_phase(bool large);

    // phases: the buffer type of the backend's compute buffers, which places them in the memory the cache lends while
    // lend(true), from the end of set_phase(true) to the start of the change back; nullptr if none
    ggml_backend_buffer_type_t lent_buft(ggml_backend_t backend) const;
    void lend(bool on);

    // for large batches: queue an upload of size bytes at offset of the host experts w to the copy dst of w with direct I/O
    // returns false if direct I/O is not enabled
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size);

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(ggml_backend_t backend);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
