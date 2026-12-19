/* demo-meta
{
  "id": "sm80.combination.async.stream_pipeline",
  "title": "Double-buffered CUDA streams",
  "stage": "sm80",
  "kind": "combination",
  "topic": "async",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Two pinned host buffers and two device buffers allow independent transfer/compute chains. Each stream is synchronized before reusing its slot."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.pinned_host_alloc",
    "sm80.cuda.runtime.stream_flags",
    "sm80.cuda.runtime.stream_wait_event"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    469,
    476
  ]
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

__global__ void compute(int* p, int offset) {
    int t = threadIdx.x;
    p[t] = p[t] * 2 + offset;
}
int main() {
    int *host[2]{}, *device[2]{};
    cudaStream_t streams[2]{};
    for (int slot = 0; slot < 2; ++slot) {
        check(cudaHostAlloc(&host[slot], 32 * sizeof(int), cudaHostAllocDefault));
        check(cudaMalloc(&device[slot], 32 * sizeof(int)));
        check(cudaStreamCreateWithFlags(&streams[slot], cudaStreamNonBlocking));
    }
    for (int round = 0; round < 4; ++round) {
        int slot = round % 2;
        check(cudaStreamSynchronize(streams[slot]));
        if (round >= 2)
            for (int i = 0; i < 32; ++i)
                assert(host[slot][i] == 2 * i + 3 * (round - 2));
        for (int i = 0; i < 32; ++i)
            host[slot][i] = i + round;
        check(cudaMemcpyAsync(device[slot], host[slot], 32 * sizeof(int), cudaMemcpyHostToDevice, streams[slot]));
        compute<<<1, 32, 0, streams[slot]>>>(device[slot], round);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(host[slot], device[slot], 32 * sizeof(int), cudaMemcpyDeviceToHost, streams[slot]));
    }
    for (int slot = 0; slot < 2; ++slot) {
        check(cudaStreamSynchronize(streams[slot]));
        for (int i = 0; i < 32; ++i)
            assert(host[slot][i] == 2 * i + 3 * (slot + 2));
        check(cudaStreamDestroy(streams[slot]));
        check(cudaFree(device[slot]));
        check(cudaFreeHost(host[slot]));
    }
}
