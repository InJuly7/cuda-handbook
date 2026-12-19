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
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#include <cuda/atomic>
__global__ void demo(const int* in, int* out, int* counter, int* prefix, int* flags) {
    int t = threadIdx.x;
    int tile = t == 0 ? atomicAdd(counter, 1) : 0;
    tile = __shfl_sync(0xffffffff, tile, 0);
    int i = tile * 32 + t, sum = i < 101 ? in[i] : 0;
    for (int stride = 1; stride < 32; stride *= 2) {
        int p = __shfl_up_sync(0xffffffff, sum, stride);
        if (t >= stride)
            sum += p;
    }
    int total = __shfl_sync(0xffffffff, sum, 31), offset = 0;
    if (t == 0) {
        cuda::atomic_ref<int, cuda::thread_scope_device> previous(flags[tile]);
        while (previous.load(cuda::memory_order_acquire) == 0) {
        }
        offset = prefix[tile];
        prefix[tile + 1] = offset + total;
        cuda::atomic_ref<int, cuda::thread_scope_device> next(flags[tile + 1]);
        next.store(1, cuda::memory_order_release);
    }
    offset = __shfl_sync(0xffffffff, offset, 0);
    if (i < 101)
        out[i] = sum + offset;
}
int main() {
    int source[101], host[101], initial_flags[5] = {1, 0, 0, 0, 0};
    int *in = nullptr, *out = nullptr, *counter = nullptr, *prefix = nullptr, *flags = nullptr;
    for (int i = 0; i < 101; ++i)
        source[i] = i % 7 - 2;
    check(cudaMalloc(&in, sizeof(source)));
    check(cudaMalloc(&out, sizeof(host)));
    check(cudaMalloc(&counter, sizeof(int)));
    check(cudaMalloc(&prefix, 5 * sizeof(int)));
    check(cudaMalloc(&flags, sizeof(initial_flags)));
    check(cudaMemcpy(in, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemcpy(flags, initial_flags, sizeof(initial_flags), cudaMemcpyHostToDevice));
    check(cudaMemset(counter, 0, sizeof(int)));
    check(cudaMemset(prefix, 0, 5 * sizeof(int)));
    void* args[] = {&in, &out, &counter, &prefix, &flags};
    check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(demo), dim3(4), dim3(32), args, 0, nullptr));
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(host, out, sizeof(host), cudaMemcpyDeviceToHost));
    int sum = 0;
    for (int i = 0; i < 101; ++i) {
        sum += source[i];
        assert(host[i] == sum);
    }
    int final_count = 0;
    check(cudaMemcpy(&final_count, counter, sizeof(int), cudaMemcpyDeviceToHost));
    assert(final_count == 4);
    check(cudaFree(in));
    check(cudaFree(out));
    check(cudaFree(counter));
    check(cudaFree(prefix));
    check(cudaFree(flags));
}
