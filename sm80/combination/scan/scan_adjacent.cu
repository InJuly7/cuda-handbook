/* demo-meta
{
  "id": "sm80.combination.scan.scan_adjacent",
  "title": "Adjacent-block single-pass scan",
  "stage": "sm80",
  "kind": "combination",
  "topic": "scan",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "A logical block index is assigned through an atomic counter. Release/acquire publication transfers one prefix between neighboring resident blocks."
  ],
  "prerequisites": [
    "sm80.combination.scan.scan_cooperative",
    "sm80.cuda.synchronization.threadfence",
    "sm80.cuda.memory.atomic_add"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    272,
    275
  ],
  "warp_reason": "Four cooperative resident blocks publish adjacent prefix totals."
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda/atomic>

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void scan_adjacent_kernel(const int* in, int* out, int* counter, int* prefix, int* flags) {
    int t = threadIdx.x;
    // 按 CTA 到达顺序分配逻辑 tile, 建立相邻 tile 的依赖链.
    int tile = t == 0 ? atomicAdd(counter, 1) : 0;
    tile = __shfl_sync(0xffffffff, tile, 0);
    int i = tile * 32 + t, sum = i < 101 ? in[i] : 0;
    for (int stride = 1; stride < 32; stride *= 2) {
        int p = __shfl_up_sync(0xffffffff, sum, stride);
        if (t >= stride) sum += p;
    }
    int total = __shfl_sync(0xffffffff, sum, 31), offset = 0;
    if (t == 0) {
        cuda::atomic_ref<int, cuda::thread_scope_device> previous(flags[tile]);
        // 通过 acquire 等待前一个前缀和, 再使用 release 向下一个 tile 发布新前缀和.
        while (previous.load(cuda::memory_order_acquire) == 0) {
        }
        offset = prefix[tile];
        prefix[tile + 1] = offset + total;
        cuda::atomic_ref<int, cuda::thread_scope_device> next(flags[tile + 1]);
        next.store(1, cuda::memory_order_release);
    }
    offset = __shfl_sync(0xffffffff, offset, 0);
    if (i < 101) out[i] = sum + offset;
}
int main() {
    int source[101], host[101], initial_flags[5] = {1, 0, 0, 0, 0};
    int *in = nullptr, *out = nullptr, *counter = nullptr, *prefix = nullptr, *flags = nullptr;
    for (int i = 0; i < 101; ++i) source[i] = i % 7 - 2;
    CUDA_CHECK(cudaMalloc(&in, sizeof(source)));
    CUDA_CHECK(cudaMalloc(&out, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&counter, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&prefix, 5 * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&flags, sizeof(initial_flags)));
    CUDA_CHECK(cudaMemcpy(in, source, sizeof(source), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(flags, initial_flags, sizeof(initial_flags), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(counter, 0, sizeof(int)));
    CUDA_CHECK(cudaMemset(prefix, 0, 5 * sizeof(int)));
    void* args[] = {&in, &out, &counter, &prefix, &flags};
    CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(scan_adjacent_kernel), dim3(4), dim3(32), args, 0, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, out, sizeof(host), cudaMemcpyDeviceToHost));
    int sum = 0;
    verify::generated(host, [&](int i) { return sum += source[i]; });
    int final_count = 0;
    CUDA_CHECK(cudaMemcpy(&final_count, counter, sizeof(int), cudaMemcpyDeviceToHost));
    verify::require(final_count == 4);
    CUDA_CHECK(cudaFree(in));
    CUDA_CHECK(cudaFree(out));
    CUDA_CHECK(cudaFree(counter));
    CUDA_CHECK(cudaFree(prefix));
    CUDA_CHECK(cudaFree(flags));
}
