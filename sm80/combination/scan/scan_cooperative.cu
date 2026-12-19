/* demo-meta
{
  "id": "sm80.combination.scan.scan_cooperative",
  "title": "Single-launch cooperative scan",
  "stage": "sm80",
  "kind": "combination",
  "topic": "scan",
  "target": "sm_80",
  "learned": false,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Block scans publish totals to global memory; a grid barrier allows all blocks to add prefix offsets without unsafe scheduling assumptions."
  ],
  "prerequisites": [
    "sm80.combination.scan.scan_hierarchical",
    "sm80.cuda.synchronization.cooperative_grid"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-programming-guide/"
  ],
  "pmpp_pdf_pages": [
    272,
    275
  ],
  "warp_reason": "Four cooperative blocks contribute one prefix each."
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

#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__global__ void demo(const int* in, int* out, int* totals) {
    auto grid = cg::this_grid();
    int t = threadIdx.x, i = blockIdx.x * 32 + t, sum = i < 101 ? in[i] : 0;
    for (int stride = 1; stride < 32; stride *= 2) {
        int p = __shfl_up_sync(0xffffffff, sum, stride);
        if (t >= stride)
            sum += p;
    }
    if (t == 31)
        totals[blockIdx.x] = sum;
    grid.sync();
    for (int j = 0; j < int(blockIdx.x); ++j)
        sum += totals[j];
    if (i < 101)
        out[i] = sum;
}
int main() {
    int source[101], result[101], *in = nullptr, *out = nullptr, *totals = nullptr;
    for (int i = 0; i < 101; ++i)
        source[i] = (i * 3) % 8 - 2;
    check(cudaMalloc(&in, sizeof(source)));
    check(cudaMalloc(&out, sizeof(result)));
    check(cudaMalloc(&totals, 4 * sizeof(int)));
    check(cudaMemcpy(in, source, sizeof(source), cudaMemcpyHostToDevice));
    void* args[] = {&in, &out, &totals};
    check(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(demo), dim3(4), dim3(32), args, 0, nullptr));
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, out, sizeof(result), cudaMemcpyDeviceToHost));
    int sum = 0;
    for (int i = 0; i < 101; ++i) {
        sum += source[i];
        assert(result[i] == sum);
    }
    check(cudaFree(in));
    check(cudaFree(out));
    check(cudaFree(totals));
}
