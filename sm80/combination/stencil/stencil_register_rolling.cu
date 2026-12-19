/* demo-meta
{
  "id": "sm80.combination.stencil.stencil_register_rolling",
  "title": "Rolling stencil register tile",
  "stage": "sm80",
  "kind": "combination",
  "topic": "stencil",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "One thread sweeps z; previous, current and next input values are rolled through registers across iterations."
  ],
  "prerequisites": [
    "sm80.combination.stencil.stencil_shared_plane",
    "sm80.cuda.memory.thread_private"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    201,
    205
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

__global__ void demo(const int* in, int* out) {
    __shared__ int plane[30];
    int t = threadIdx.x, x = t % 6, y = t / 6;
    int previous = 0, current = (t < 30) ? in[t] : 0, next = (t < 30) ? in[t + 30] : 0;
    for (int z = 0; z < 5; ++z) {
        if (t < 30)
            plane[t] = current;
        __syncthreads();
        if (t < 30) {
            int value = current;
            if (x > 0 && x < 5 && y > 0 && y < 4 && z > 0 && z < 4)
                value = 2 * current + plane[t - 1] + plane[t + 1] + plane[t - 6] + plane[t + 6] + previous + next;
            out[z * 30 + t] = value;
        }
        __syncthreads();
        previous = current;
        current = next;
        next = (t < 30 && z + 2 < 5) ? in[(z + 2) * 30 + t] : 0;
    }
}
int main() {
    int source[150]{}, result[150]{};
    int *input = nullptr, *output = nullptr;
    for (int i = 0; i < 150; ++i)
        source[i] = (i * 7) % 19;
    check(cudaMalloc(&input, sizeof(source)));
    check(cudaMalloc(&output, sizeof(result)));
    check(cudaMemcpy(input, source, sizeof(source), cudaMemcpyHostToDevice));
    check(cudaMemset(output, 0, sizeof(result)));
    demo<<<1, 32>>>(input, output);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, output, sizeof(result), cudaMemcpyDeviceToHost));
    for (int z = 0; z < 5; ++z)
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < 6; ++x) {
                int i = z * 30 + y * 6 + x;
                int ref = source[i];
                if (x > 0 && x < 5 && y > 0 && y < 4 && z > 0 && z < 4)
                    ref = 2 * source[i] + source[i - 1] + source[i + 1] + source[i - 6] + source[i + 6] +
                          source[i - 30] + source[i + 30];
                assert(result[i] == ref);
            }
    check(cudaFree(input));
    check(cudaFree(output));
}
