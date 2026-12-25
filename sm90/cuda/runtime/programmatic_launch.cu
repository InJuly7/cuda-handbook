/* demo-meta
{
  "id": "sm90.cuda.runtime.programmatic_launch",
  "title": "Programmatic dependent launch",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_90",
  "learned": true,
  "primitives": [
    "cudaLaunchKernelEx",
    "cudaLaunchAttributeProgrammaticStreamSerialization",
    "cudaTriggerProgrammaticLaunchCompletion",
    "cudaGridDependencySynchronize"
  ],
  "variants": [],
  "knowledge_points": [
    "A secondary kernel waits for a primary grid before consuming its output using the programmatic serialization launch attribute."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.stream"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html",
    "https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/index.html"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>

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

__global__ void pdl_produce(const int* in, int* p) {
    p[threadIdx.x] = in[threadIdx.x];
    // primary 的每个线程先写入 p[i]=i+7. 线程调用 cudaTriggerProgrammaticLaunchCompletion() 报告所在 block 已到达触发点.
    // CUDA 驱动负责判断所有 primary block 已触发 (或已退出) 后,
    // 调度器可以启动 secondary, 并不保证一定重叠执行.
    cudaTriggerProgrammaticLaunchCompletion();
}
__global__ void pdl_consume(int* p) {
    int lane = threadIdx.x;
    // secondary 允许在 primary 完成之前, 触发 Launch Completion 后启动, 但在读取 p[lane] 之前必须等待其依赖的数据可用.
    // cudaGridDependencySynchronize() 等待同一 stream 中相关的 primary grid 完成并使其内存写入可见.
    cudaGridDependencySynchronize();
    // 例如 T5 等到 p[5]=12 可见后再写回 36. 整个 warp 将 p[i] 从 i+7 更新为 3*(i+7).
    p[lane] *= 3;
}
int main() {
    int *p = nullptr, host[32]{};
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i + 7;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cudaLaunchAttribute attr{};
    // cudaLaunchAttributeProgrammaticStreamSerialization 开启 Programmatic Dependent Launch (PDL).
    // programmaticStreamSerializationAllowed=1 允许该 kernel 在同一 stream 的此前 kernel 尚未结束时启动.
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1);
    config.blockDim = dim3(32);
    config.stream = s;
    config.attrs = &attr;
    config.numAttrs = 1;
    // 同一个 stream 提交 primary 和 secondary, 可重叠的时序:
    // produce: 写 p[0..31] -> trigger -> 退出
    // consume:                   提前启动 -> dependency synchronize -> p[i]*=3 -> 退出
    // secondary 先调用 cudaGridDependencySynchronize() 等待 primary 写完 p, 再将各项乘以 3. 最终 p=[21,24,...,114].
    CUDA_CHECK(cudaLaunchKernelEx(&config, pdl_produce, device_in, p));
    CUDA_CHECK(cudaLaunchKernelEx(&config, pdl_consume, p));
    // host 等待整条 stream 的两个 kernel 完成, 再回传并验证结果.
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return (i + 7) * 3; });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaStreamDestroy(s));
}
