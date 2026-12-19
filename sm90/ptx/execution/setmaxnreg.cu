/* demo-meta
{
  "id": "sm90.ptx.execution.setmaxnreg",
  "title": "Warpgroup register budget",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "execution",
  "target": "sm_90a",
  "learned": false,
  "primitives": [
    "setmaxnreg.dec",
    "setmaxnreg.inc"
  ],
  "variants": [
    "setmaxnreg.dec.sync.aligned.u32",
    "setmaxnreg.inc.sync.aligned.u32"
  ],
  "knowledge_points": [
    "Two warpgroups transfer register budget: producer reduces its limit to 32 and consumer raises its limit to 192. A live 128-register array forces a sufficiently large initial register budget."
  ],
  "prerequisites": [
    "sm90.ptx.matrix.wgmma_ss",
    "sm80.cuda.execution.launch_bounds"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/"
  ],
  "warp_reason": "Two warpgroups participate in register allocation."
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

__global__ __launch_bounds__(256, 2) void setmaxnreg_kernel(float* out) {
    unsigned lane = threadIdx.x;
    if (lane < 128) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
        out[lane] = float(lane);
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 192;" ::: "memory");
        float r[128];
#pragma unroll
        for (int i = 0; i < 128; ++i) r[i] = float(lane + i);
#pragma unroll
        for (int i = 0; i < 128; ++i) asm volatile("" : "+f"(r[i]));
        float sum = 0;
#pragma unroll
        for (int i = 0; i < 128; ++i) sum += r[i];
        out[lane] = sum;
    }
}
int main() {
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes, setmaxnreg_kernel));
    verify::require(attributes.numRegs >= 112 && attributes.numRegs < 192);
    float *device = nullptr, result[256]{};
    check(cudaMalloc(&device, sizeof(result)));
    setmaxnreg_kernel<<<1, 256>>>(device);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    check(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) { return (i < 128 ? float(i) : float(128 * i + 8128)); });
    check(cudaFree(device));
}
