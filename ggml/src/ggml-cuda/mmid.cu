#include "common.cuh"
#include "mmid.cuh"

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

template <bool increment_nex_prev, bool write_to_store>
static __device__ __forceinline__ void check_experts(
        mm_ids_helper_store * store, int & nex_prev, int & it_compact,
        const int expert, const int it, const int iex, const int expert_found) {
    if (increment_nex_prev) {
        nex_prev += expert_found >= 0 && expert_found < expert; // a negative id skips its slot
    }

    if (write_to_store) {
        const ggml_cuda_thread_mask_t iex_used = ggml_cuda_ballot(expert_found == expert);
        const ggml_cuda_thread_mask_t mask = (ggml_cuda_thread_mask_t(1) << threadIdx.x) - 1;
        const int it_compact_offset = ggml_cuda_popc(iex_used & mask);

        if (expert_found == expert) {
            store[it_compact + it_compact_offset] = mm_ids_helper_store(it, iex);
        }

        it_compact += ggml_cuda_popc(iex_used);
    }
}

static __device__ __forceinline__ void dump_store(
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst,
        const int n_expert_used, const int nchannels_y, const int sis1, const bool write_inverse,
        const mm_ids_helper_store * __restrict__ store, const int nex_prev, int & n_dumped, const int it_compact) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const mm_ids_helper_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + n_dumped + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + n_dumped + itc;
        } else {
            ids_src1[nex_prev + n_dumped + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }
    n_dumped += it_compact;
}

constexpr int n_unroll = 4; // Manually unroll this many loop iterations for better performance.

// Helper function for mul_mat_id, converts ids to a more convenient format.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// The first (n_tokens*n_expert_used + J - 1) / tile_width elements of tile_spec contain the specication for
//   matrix multiplication tiles at token positions which are exactly divided by tile_width.
// Additionally the following n_expert elements of tile_spec may contain additional tiles that fall between these seams.
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const uint3 tile_width,
        const int si1, const int sis1, const bool write_inverse, const int ne_store) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    const int expert = blockIdx.x; // The expert this CUDA block handles.

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int n_dumped   = 0; // Number of data values that have been dumped to output buffers.
    int it_compact = 0; // Running index for the compact slice of this expert.

    // Step 1:   Iterate over n_tokens, increment nex_prev to determine the output indices, fill up store.
    // Step 1.5: If the store does not have enough space to hold all values, iterate over the rest of the tokens just to increment nex_prev.
    // Step 2:   Dump the stored values using nex_prev to get the correct output indices.
    // Step 3:   If we were not able to process all values, resume at the index up to which we were able to dump the output and re-do.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        int it = 0;
        for (; it < n_tokens && it_compact + max(warp_size, n_expert_used) <= ne_store; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it_dumped = it;
        for (; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (int it = it_dumped; it < n_tokens; ++it) {
            for (int iex0 = 0; iex0 < n_expert_used; iex0 += warp_size) {
                const int iex = iex0 + threadIdx.x;
                const int expert_found = iex < n_expert_used ? ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + max(warp_size, n_expert_used) >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.

        int it0 = 0;
        for (; it0 < n_tokens && it_compact + n_unroll*warp_size <= ne_store; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }
        int it0_dumped = it0;
        for (; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = true;
                constexpr bool write_to_store     = false;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
            }
        }

        nex_prev = warp_reduce_sum<warp_size>(nex_prev);
        ggml_cuda_syncwarp();
        dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        it_compact = 0;

        for (it0 = it0_dumped; it0 < n_tokens; it0 += n_unroll*warp_size/neu_padded) {
#pragma unroll
            for (int it1 = 0; it1 < n_unroll*warp_size/neu_padded; it1 += warp_size/neu_padded) {
                const int it = it0 + it1 + threadIdx.x / neu_padded;
                const int expert_found = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                    ids[it*si1 + iex] : INT_MAX;

                constexpr bool increment_nex_prev = false;
                constexpr bool write_to_store     = true;
                check_experts<increment_nex_prev, write_to_store>
                    (store, nex_prev, it_compact, expert, it, iex, expert_found);
                if (it_compact + warp_size >= ne_store) {
                    ggml_cuda_syncwarp();
                    dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
                    it_compact = 0;
                }
            }
        }
        if (it_compact > 0) {
            ggml_cuda_syncwarp();
            dump_store(ids_src1, ids_dst, n_expert_used, nchannels_y, sis1, write_inverse, store, nex_prev, n_dumped, it_compact);
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    int col_low  = nex_prev;
    int col_high = nex_prev + min(int(tile_width.z), n_dumped);

    // The while loop covers all tiles at the seams containing the column with % tile_width == 0.
    while (col_high > fastdiv(col_low + tile_width.z - 1, tile_width) * tile_width.z) {
        tile_spec[fastdiv(col_low + tile_width.z - 1, tile_width)]
            = {expert, col_low, col_high, /*padding =*/ 0};

        col_low  = col_high;
        col_high = min(col_high + int(tile_width.z), nex_prev + n_dumped);
    }

    // Finally, at most one extra tile_spec between the seams per expert.
    tile_spec[fastdiv(n_tokens*n_expert_used + tile_width.z - 1, tile_width) + expert]
        = {expert, col_low, col_high, /*padding =*/ 0};
}

template <int n_expert_used_template>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT(mm_ids_helper<n_expert_used_template>, smpbo);

    const uint3 tile_width_fd = init_fastdiv_values(tile_width);

    const dim3 num_blocks(n_experts, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t ne_shared_pad = n_expert_used_template == 0 ? std::max(n_expert_used_var, warp_size) : n_unroll*warp_size;
    const size_t nbytes_store_core = std::min(smpbo - ne_shared_pad * sizeof(mm_ids_helper_store), n_tokens * sizeof(mm_ids_helper_store));
    const size_t nbytes_shared = nbytes_store_core + ne_shared_pad * sizeof(mm_ids_helper_store);
    const size_t ne_store = nbytes_shared / sizeof(mm_ids_helper_store);
    mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, tile_spec, n_tokens, n_expert_used_var, nchannels_y, tile_width_fd, si1, sis1, write_inverse, ne_store);
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    switch (n_expert_used) {
        case  2:
            launch_mm_ids_helper< 2>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case  4:
            launch_mm_ids_helper< 4>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case  6:
            launch_mm_ids_helper< 6>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case  8:
            launch_mm_ids_helper< 8>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case 10:
            launch_mm_ids_helper<10>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case 16:
            launch_mm_ids_helper<16>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        case 32:
            launch_mm_ids_helper<32>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
        default:
            launch_mm_ids_helper< 0>(ids, ids_src1, ids_dst, tile_spec,
                n_experts, n_tokens, n_expert_used, nchannels_y, tile_width, si1, sis1, write_inverse, stream);
            break;
    }
}

// Many tokens: a stable counting sort, the same layout as mm_ids_helper. A warp counts the entries of a segment of
// MMID_SEG tokens per expert, one block turns the counts into the tiles of each expert and the first position of each
// segment's entries of each expert, and each warp then writes its entries in token order.
static constexpr int MMID_SEG   = 32; // tokens per segment, one warp each
static constexpr int MMID_WARPS = 8;  // warps per block

static __global__ void mm_ids_sort_count(
        const int32_t * __restrict__ ids, int32_t * __restrict__ counts, const int n_experts, const int n_tokens,
        const int n_expert_used, const int si1) {
    extern __shared__ int mm_ids_sort_count_data[];
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    int * wc = mm_ids_sort_count_data + warp*n_experts;

    for (int e = lane; e < n_experts; e += WARP_SIZE) {
        wc[e] = 0;
    }
    __syncwarp();

    const int seg = blockIdx.x*MMID_WARPS + warp;
    const int it0 = seg*MMID_SEG;
    if (it0 >= n_tokens) {
        return;
    }
    const int n_entries = min(MMID_SEG, n_tokens - it0)*n_expert_used;
    for (int k = lane; k < n_entries; k += WARP_SIZE) {
        const int e = ids[(it0 + k/n_expert_used)*si1 + k % n_expert_used];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&wc[e], 1);
        }
    }
    __syncwarp();

    for (int e = lane; e < n_experts; e += WARP_SIZE) {
        counts[(size_t) seg*n_experts + e] = wc[e];
    }
}

// one thread per expert: the counts of each segment become the position of its first entry
static __global__ void mm_ids_sort_scan(
        int32_t * __restrict__ counts, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, const int n_experts, const int n_seg,
        const int n_entries, const int tile_width) {
    __shared__ int warp_sums[32];

    const int e    = threadIdx.x;
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    int tot = 0;
    if (e < n_experts) {
        for (int s = 0; s < n_seg; ++s) {
            tot += counts[(size_t) s*n_experts + e];
        }
    }

    int incl = tot;
#pragma unroll
    for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
        const int v = __shfl_up_sync(0xFFFFFFFF, incl, offset, WARP_SIZE);
        if (lane >= offset) {
            incl += v;
        }
    }
    if (lane == WARP_SIZE - 1) {
        warp_sums[warp] = incl;
    }
    __syncthreads();
    if (warp == 0) {
        const int w = lane < (int) (blockDim.x/WARP_SIZE) ? warp_sums[lane] : 0;
        int wincl = w;
#pragma unroll
        for (int offset = 1; offset < WARP_SIZE; offset <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFF, wincl, offset, WARP_SIZE);
            if (lane >= offset) {
                wincl += v;
            }
        }
        warp_sums[lane] = wincl - w;
    }
    __syncthreads();

    if (e >= n_experts) {
        return;
    }
    const int base = warp_sums[warp] + incl - tot;

    // the tiles of the expert, see mm_ids_helper
    int col_low  = base;
    int col_high = base + min(tile_width, tot);
    while (col_high > (col_low + tile_width - 1)/tile_width*tile_width) {
        tile_spec[(col_low + tile_width - 1)/tile_width] = {e, col_low, col_high, /*padding =*/ 0};

        col_low  = col_high;
        col_high = min(col_high + tile_width, base + tot);
    }
    tile_spec[(n_entries + tile_width - 1)/tile_width + e] = {e, col_low, col_high, /*padding =*/ 0};

    int run = base;
    for (int s = 0; s < n_seg; ++s) {
        const int c = counts[(size_t) s*n_experts + e];
        counts[(size_t) s*n_experts + e] = run;
        run += c;
    }
}

static __global__ void mm_ids_sort_scatter(
        const int32_t * __restrict__ ids, const int32_t * __restrict__ offsets, int32_t * __restrict__ ids_src1,
        int32_t * __restrict__ ids_dst, const int n_experts, const int n_tokens, const int n_expert_used,
        const int nchannels_y, const int si1, const int sis1, const bool write_inverse) {
    extern __shared__ int mm_ids_sort_scatter_data[];
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;

    const int seg = blockIdx.x*MMID_WARPS + warp;
    const int it0 = seg*MMID_SEG;
    if (it0 >= n_tokens) {
        return;
    }
    int * run = mm_ids_sort_scatter_data + warp*n_experts;
    for (int e = lane; e < n_experts; e += WARP_SIZE) {
        run[e] = offsets[(size_t) seg*n_experts + e];
    }
    __syncwarp();

    const int n_entries = min(MMID_SEG, n_tokens - it0)*n_expert_used;
    for (int k0 = 0; k0 < n_entries; k0 += WARP_SIZE) {
        const int k = k0 + lane;
        int it  = 0;
        int iex = 0;
        int e   = -1;
        if (k < n_entries) {
            it  = it0 + k/n_expert_used;
            iex = k % n_expert_used;
            e   = ids[it*si1 + iex];
            if (e < 0 || e >= n_experts) {
                e = -1;
            }
        }
        // the entries of one expert in this step take consecutive positions in lane order
        const unsigned int peers = __match_any_sync(0xFFFFFFFF, e);
        const int pos = e >= 0 ? run[e] + __popc(peers & ((1u << lane) - 1)) : 0;
        __syncwarp();
        if (e >= 0 && (peers >> lane) == 1u) {
            run[e] += __popc(peers);
        }
        __syncwarp();
        if (e >= 0) {
            ids_dst[pos] = it*n_expert_used + iex;
            if (write_inverse) {
                ids_src1[it*n_expert_used + iex] = pos;
            } else {
                ids_src1[pos] = it*sis1 + iex % nchannels_y;
            }
        }
    }
}

size_t ggml_cuda_mm_ids_sort_tmp_size(const int n_experts, const int n_tokens) {
    if (n_tokens < 512 || n_experts > 1024) {
        return 0;
    }
    const int n_seg = (n_tokens + MMID_SEG - 1)/MMID_SEG;
    return (size_t) n_seg*n_experts;
}

void ggml_cuda_launch_mm_ids_sort(
        const int32_t * __restrict__ ids,
        int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        int32_t * __restrict__ tmp,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int tile_width,
        const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    GGML_ASSERT(ggml_cuda_mm_ids_sort_tmp_size(n_experts, n_tokens) > 0);
    const int    n_seg    = (n_tokens + MMID_SEG - 1)/MMID_SEG;
    const int    n_blocks = (n_seg + MMID_WARPS - 1)/MMID_WARPS;
    const dim3   block_dims(WARP_SIZE, MMID_WARPS, 1);
    const size_t nbytes_shared = (size_t) MMID_WARPS*n_experts*sizeof(int);

    mm_ids_sort_count<<<n_blocks, block_dims, nbytes_shared, stream>>>(ids, tmp, n_experts, n_tokens, n_expert_used, si1);
    mm_ids_sort_scan<<<1, GGML_PAD(n_experts, WARP_SIZE), 0, stream>>>(tmp, tile_spec, n_experts, n_seg, n_tokens*n_expert_used, tile_width);
    mm_ids_sort_scatter<<<n_blocks, block_dims, nbytes_shared, stream>>>
        (ids, tmp, ids_src1, ids_dst, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse);
}
