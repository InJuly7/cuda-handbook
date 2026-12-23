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

// setmaxnreg.{dec,inc}.sync.aligned.u32 count 为整个 warpgroup (4 个相邻 warp) 设置每线程新的寄存器数量上限.
// count 必须为 24..256 之间 8 的倍数, "n" 指定立即数; 组内全部 warp 共同执行相同指令.
// dec 减少数量并将释放的寄存器送回 CTA 寄存器池, inc 增加数量, 必要时等待池中资源足够.
// inc 得到的新寄存器内容未定义, 必须在使用前初始化.
#define SETMAXNREG_DEC(count) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(count) : "memory")
#define SETMAXNREG_INC(count) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(count) : "memory")
#define COMPILER_KEEP_REGISTER(R) asm volatile("" : "+f"(R))

__global__ __launch_bounds__(256, 2) void setmaxnreg_kernel(const float* in, float* out) {
    unsigned lane = threadIdx.x;
    // 256 个线程组成两个 warpgroup:
    // group0 (T0..127)   DEC(32)  -> 释放寄存器到 CTA 池
    // group1 (T128..255) INC(192) -> 从 CTA 池领取寄存器
    // 调整后共需 128*32+128*192=28672 个 32 bit 寄存器, 平均每线程 112 个.
    // __launch_bounds__(256,2) 提供每 block 最大 256 线程, 期望每 SM 至少 2 个常驻 block 的编译约束.
    if (lane < 128) {
        SETMAXNREG_DEC(32);
        out[lane] = float(lane);
    } else {
        SETMAXNREG_INC(192);
        // consumer 从 global input 加载 128 个 float 值 r[j]=lane+j, 空 asm 的 "+f" 约束要求编译器保留对应寄存器值.
        // T128 例如计算 128+129+...+255=24512, 一般结果为 128*lane+8128.
        float r[128];
#pragma unroll
        for (int i = 0; i < 128; ++i) r[i] = in[(lane - 128) * 128 + i];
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
    // numRegs 是 kernel 的静态每线程寄存器分配信息, 检查其满足最低平均需求, 又低于 consumer 的动态目标 192.
    verify::require(attributes.numRegs >= 112 && attributes.numRegs < 192);
    float *device = nullptr, result[256]{};
    float host_in[128 * 128];
    for (int i = 0; i < 128 * 128; ++i) host_in[i] = float(i / 128 + 128 + i % 128);
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(result)));
    setmaxnreg_kernel<<<1, 256>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(result, device, sizeof(result), cudaMemcpyDeviceToHost));
    verify::generated(result, [&](int i) { return (i < 128 ? float(i) : float(128 * i + 8128)); });
    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
