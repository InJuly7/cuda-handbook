/* demo-meta
{
  "id": "sm80.combination.stencil.stencil_shared_plane",
  "title": "Shared-memory stencil plane",
  "stage": "sm80",
  "kind": "combination",
  "topic": "stencil",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Each block stages one complete xy plane and reads adjacent z planes; all lanes synchronize before using shared neighbors."
  ],
  "prerequisites": [
    "sm80.combination.stencil.stencil_3d",
    "sm80.cuda.synchronization.syncthreads"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    197,
    200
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
    int t = threadIdx.x, z = blockIdx.x;
    if (t < 30)
        plane[t] = in[z * 30 + t];
    __syncthreads();
    if (t >= 30)
        return;
    int x = t % 6, y = t / 6, i = z * 30 + t, value = plane[t];
    if (x > 0 && x < 5 && y > 0 && y < 4 && z > 0 && z < 4)
        value = 2 * value + plane[t - 1] + plane[t + 1] + plane[t - 6] + plane[t + 6] + in[i - 30] + in[i + 30];
    out[i] = value;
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
    demo<<<5, 32>>>(input, output);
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
