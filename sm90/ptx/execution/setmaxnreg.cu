/* demo-meta
{
  "id": "sm90.ptx.execution.setmaxnreg",
  "title": "Warpgroup register budget",
  "stage": "sm90",
  "kind": "ptx",
  "topic": "execution",
  "target": "sm_90a",
  "learned": true,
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

// CUDA_CHECK(call): 检查 CUDA Runtime API 调用结果.
// 执行 call 一次, 若返回值不是 cudaSuccess, 则打印文件名, 行号和错误信息并退出程序.
// call: 返回 cudaError_t 的 CUDA Runtime API 调用表达式.
#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

// setmaxnreg.dec.sync.aligned.u32 count: 降低每线程的寄存器上限.
// 整个 warpgroup 一致执行, 每个线程将上限降到 count, 释放的寄存器归还 CTA 寄存器池.
// count (%0, "n"): 调整后每线程的 32 位寄存器数量, 取 24..256 中 8 的倍数, 传入立即数 32.
#define SETMAXNREG_DEC(count) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(count) : "memory")
// setmaxnreg.inc.sync.aligned.u32 count: 提高每线程的寄存器上限.
// 整个 warpgroup 一致执行, 每个线程向 CTA 寄存器池申请寄存器, 将上限增至 count, 池中资源不足时等待. 新寄存器需先赋值再读取.
// count (%0, "n"): 调整后每线程的 32 位寄存器数量, 取 24..256 中 8 的倍数, 传入立即数 192.
#define SETMAXNREG_INC(count) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(count) : "memory")
// COMPILER_KEEP_REGISTER(R): 保留浮点值的寄存器依赖.
// 空 asm 将 R 声明为读写操作数, 编译器必须把 R 的当前值传给 asm, 后续求和必须使用 asm 返回的 R.
// 编译器要考虑 asm 可能改写 R, 但空 asm 实际上没有修改它.
// R (%0, "+f"): 单个可读写的 32 位浮点变量, 消费者线程传入 r[i].
#define COMPILER_KEEP_REGISTER(R) asm volatile("" : "+f"(R))

// __launch_bounds__(256,2) 提供每 block 最大 256 线程, 期望每 SM 至少 2 个常驻 block 的编译约束.
__global__ __launch_bounds__(256, 2) void setmaxnreg_kernel(const float* in, float* out) {
    // 这里 lane 保存的是 block 内的线程号 0..255. 每 32 个线程组成一个 warp, 每四个连续的warp组成一个warpgroup, 起始 warp 编号必须是 4 的倍数
    // warpgroup 的大小和分组边界都固定. 同一个 CTA 内, 每组 4 个连续 warp, 共 128 个线程,
    // 例如 T127 属于 warp 3, T128 属于 warp 4. 分界线正好落在两个 warpgroup 之间.
    // 每组 128 个线程必须一致执行同一条寄存器调整指令.
    // 两组通过线程块内共享的寄存器池交换额度.
    unsigned lane = threadIdx.x;
    // 256 个线程组成两个 warpgroup:
    // group0 (T0..127)   DEC(32)  -> 释放寄存器到 CTA 池
    // group1 (T128..255) INC(192) -> 从 CTA 池领取寄存器
    // 调整后共需 128*32+128*192=28672 个 32 bit 寄存器, 平均每线程 112 个.
    if (lane < 128) {
        // 32 是组内每个线程调整后的上限. 例如原来每线程分配 112 个, 这组共归还 128*(112-32)=10240 个.
        SETMAXNREG_DEC(32);
        out[lane] = float(lane);
    } else {
        // 按同一假设, 第二组需要再领 128*(192-112)=10240 个. 池中数量不足时, 这一组会等待.
        // 领取的是存放数据的空间. T128 要自己从 in[0..127] 读出 128..255, 再求和写到 out[128].
        SETMAXNREG_INC(192);
        // consumer 从 global input 加载 128 个 float 值
        // r[j] = lane + j, 空 asm 的 "+f" 约束要求编译器保留对应寄存器值.
        // T128 例如计算 128 + 129 +...+ 255 = 24512, 一般结果为 128 * lane + 8128.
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
