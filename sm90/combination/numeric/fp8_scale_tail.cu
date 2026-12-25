/* demo-meta
{
  "id": "sm90.combination.numeric.fp8_scale_tail",
  "title": "Scaled FP8 vector body plus scalar tail",
  "stage": "sm90",
  "kind": "combination",
  "topic": "numeric",
  "target": "sm_90",
  "learned": true,
  "primitives": [],
  "variants": [],
  "knowledge_points": [
    "Four-element vector conversion and scalar cleanup cover a non-aligned logical length without writing its sentinel."
  ],
  "prerequisites": [
    "sm90.cuda.numeric.fp8x4_conversion",
    "sm80.combination.execution.predicated_tail"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cuda_fp8.h>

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

#define LDST_FP8X4(value) (reinterpret_cast<__nv_fp8x4_e4m3*>(&(value))[0])

__global__ void fp8_scale_tail_kernel(const float* in, float scale, float* out) {
    int i = threadIdx.x;
    // __align__(4) 保证数组起始地址是 4 的倍数, 4B 对齐
    __shared__ __align__(4) __nv_fp8_e4m3 q[20];
    if (i < 20) q[i] = __nv_fp8_e4m3(-1.f);
    // 初始化 20 个字节, q[19]=-1 是额外边界哨兵, 所有初始化完成后才开始量化写入.
    __syncwarp();
    // 共有 19 个有效数据 (下标 0..18), 输入 [1,2,...,19], 量化乘数为 0.5.
    // 主体 16 项用 4 个 FP8x4 packed store: T0 -> q[0..3], T1 -> q[4..7], T2 -> q[8..11], T3 -> q[12..15].
    // 例如 T0 将 [0.5,1,1.5,2] 转为 E4M3 编码 [0x30,0x38,0x3C,0x40], packed=0x403C3830.
    // 每个 FP8x4 占 4 B, shared q 保证 4 B 对齐, 每次写入连续的 4 个 FP8.
    if (i < 4) {
        int j = 4 * i;
        __nv_fp8x4_e4m3 v(make_float4(in[j] * scale, in[j + 1] * scale, in[j + 2] * scale, in[j + 3] * scale));
        LDST_FP8X4(q[j]) = v;
    }
    // tail 只有 3 项: T0 写 q[16], T1 写 q[17], T2 写 q[18], 量化输入 8.5,9,9.5 舍入为 8,9,10.
    // 单个 FP8 写入避免第 5 次完整 FP8x4 store 覆盖 q[19] 的哨兵; E4M3 舍入误差由 host 验证.
    if (i < 3) q[16 + i] = __nv_fp8_e4m3(in[16 + i] * scale);
    __syncwarp();
    // 第二次 __syncwarp() 等齐向量写入和尾部写入, 例如 T18 现在能读到 T2 写入的 q[18]=10.
    // 前 20 个 lane 各自解码一个 FP8, 验证包括尾部以及未被覆盖的哨兵 q[19].
    if (i < 20) out[i] = float(q[i]);
}
int main() {
    float host[20]{}, *device = nullptr;
    float host_in[19];
    for (int i = 0; i < 19; ++i) host_in[i] = i + 1;
    float* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fp8_scale_tail_kernel<<<1, 32>>>(device_in, .5f, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(19, [&](int i) { return std::abs(host[i] - (i + 1) * .5f) <= 0.5f; });
    verify::require(host[19] == -1);

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
