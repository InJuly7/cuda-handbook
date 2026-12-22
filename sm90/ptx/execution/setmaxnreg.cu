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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// setmaxnreg.{dec,inc}.sync.aligned.u32 count 在 warpgroup 内调整每线程寄存器上限.
// count 必须为 24~256 之间 8 的倍数, "n" 为立即数; 同一 warpgroup 的所有 warp 必须执行同类操作.
// dec 向 CTA 寄存器池返还资源, inc 可能等待池中有足够寄存器.
#define SETMAXNREG_DEC(count) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(count) : "memory")
#define SETMAXNREG_INC(count) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(count) : "memory")
#define COMPILER_KEEP_REGISTER(R) asm volatile("" : "+f"(R))

__global__ __launch_bounds__(256, 2) void setmaxnreg_kernel(float* out) {
    unsigned lane = threadIdx.x;
    // 256 个线程组成两个 warpgroup, 前 128 个线程降到 32 regs/thread, 后 128 个线程升到 192.
    // __launch_bounds__(256,2) 约束编译器分配初始寄存器数, 为动态调配保留空间.
    if (lane < 128) {
        SETMAXNREG_DEC(32);
        out[lane] = float(lane);
    } else {
        SETMAXNREG_INC(192);
        // 让 consumer 同时保有 128 个 float 寄存器值; 空 asm 的读写约束防止编译器消掉这些值.
        float r[128];
#pragma unroll
        for (int i = 0; i < 128; ++i) r[i] = float(lane + i);
#pragma unroll
        for (int i = 0; i < 128; ++i) COMPILER_KEEP_REGISTER(r[i]);
        float sum = 0;
#pragma unroll
        for (int i = 0; i < 128; ++i) sum += r[i];
        out[lane] = sum;
    }
}
int main() {
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, setmaxnreg_kernel));
    verify::require(attributes.numRegs >= 112 && attributes.numRegs < 192);
    float *device = nullptr, result[256]{};
    CUDA_CHECK(cudaMalloc(&device, sizeof(result)));
    setmaxnreg_kernel<<<1, 256>>>(device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) { return (i < 128 ? float(i) : float(128 * i + 8128)); });
    CUDA_CHECK(cudaFree(device));
}
