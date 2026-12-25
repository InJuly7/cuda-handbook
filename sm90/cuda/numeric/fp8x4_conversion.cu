/* demo-meta
{
  "id": "sm90.cuda.numeric.fp8x4_conversion",
  "title": "Packed FP8 x4 conversion",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "numeric",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "__nv_fp8x4_e4m3"
  ],
  "variants": [],
  "knowledge_points": [
    "A packed E4M3 vector round trips four exactly representable float and BF16 inputs."
  ],
  "prerequisites": [
    "sm90.cuda.numeric.fp8x2_conversion"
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
#include <cuda_bf16.h>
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

__global__ void fp8x4_conversion_kernel(const float4* in, float* out) {
    float4 x = in[threadIdx.x];
    // __nv_fp8x4_e4m3 是四个 8 bit E4M3 分量打包的 32 位类型.
    // T0..T31 各处理一组. 令 i = threadIdx.x, x = i % 4, Ti 将第 i 组的 4 个分量写入 out[4*i..4*i+3].
    // 奇数 lane: float4(x,x+1,-x,x+2) 直接转换 FP8;
    // 偶数 lane: 先将四个值分成两个 BF16 pair, 再转 FP8.
    // 例 T1 (x=1) 的输入为 [1,2,-1,3], E4M3 编码为 [0x38,0x40,0xB8,0x44].
    // 位编号: 31..24  23..16  15..8  7..0
    // 字节:     0x44    0xB8   0x40  0x38, packed 值为 0x44B84038.
    // T2 (x=2) 的两个 BF16 pair 为 (2,3) 和 (-2,4), 依次构造低/高两个 FP8 分量对.
    __nv_fp8x4_e4m3 p = threadIdx.x % 2 ? __nv_fp8x4_e4m3(x) : __nv_fp8x4_e4m3(__floats2bfloat162_rn(x.x, x.y), __floats2bfloat162_rn(x.z, x.w));
    // 转换为 float4 将 packed 的四个 FP8 分量按从低字节到高字节解码为 x,y,z,w.
    // 输入的四个分量都能精确表示, 输出 out[4*i..4*i+3] 与转换前的四个数一致.
    float4 y = static_cast<float4>(p);
    out[4 * threadIdx.x] = y.x;
    out[4 * threadIdx.x + 1] = y.y;
    out[4 * threadIdx.x + 2] = y.z;
    out[4 * threadIdx.x + 3] = y.w;
}
int main() {
    float host[128]{}, *device = nullptr;
    float4 host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = make_float4(float(i % 4), float(i % 4 + 1), -float(i % 4), float(i % 4 + 2));
    float4* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&device, sizeof(host)));

    fp8x4_conversion_kernel<<<1, 32>>>(device_in, device);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) {
        float x = float(i / 4 % 4);
        switch (i % 4) {
            case 0:
                return x;
            case 1:
                return x + 1;
            case 2:
                return -x;
            default:
                return x + 2;
        }
    });

    CUDA_CHECK(cudaFree(device));
    CUDA_CHECK(cudaFree(device_in));
}
