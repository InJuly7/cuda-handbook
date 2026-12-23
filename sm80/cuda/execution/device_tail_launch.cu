/* demo-meta
{
  "id": "sm80.cuda.execution.device_tail_launch",
  "title": "CDP2 tail launch",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "cudaStreamTailLaunch"
  ],
  "variants": [],
  "knowledge_points": [
    "A tail-launch child executes after prior child work completes; it can safely consume global memory written by those children."
  ],
  "prerequisites": [
    "sm80.cuda.execution.device_launch"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/dynamic-parallelism.html"
  ],
  "pmpp_pdf_pages": [
    484,
    486,
    496,
    498
  ],
  "rdc": true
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

__global__ void device_tail_launch_produce_kernel(const int* in, int* p) {
    // producer 写入 p[0~31] = {1, 2, ..., 32}.
    p[threadIdx.x] = in[threadIdx.x];
}
__global__ void device_tail_launch_consume_kernel(int* p) {
    // consumer 读取 producer 结果, 写入 p[32~63] = {3, 6, ..., 96}.
    // T0 读 p[0]=1, 写 p[32]=3. T31 读 p[31]=32, 写 p[63]=96.
    p[32 + threadIdx.x] = p[threadIdx.x] * 3;
}
__global__ void device_tail_launch_parent_kernel(const int* in, int* p) {
    if (threadIdx.x == 0) {
        // 仅 parent 的 T0 提交 producer 子 grid, 该 launch 是异步的.
        device_tail_launch_produce_kernel<<<1, 32>>>(in, p);
        // <<<gridDim, blockDim, sharedMem, stream>>> 的第四个参数选中 CDP2 的尾部启动 stream.
        // cudaStreamTailLaunch 会等待当前 parent grid 的所有普通 stream 中的子任务, 以及 parent 自身的工作完成, 才启动 consumer.
        // producer -> consumer 的读写依赖由 tail launch 保证, parent 无需在 device 端阻塞等待.
        device_tail_launch_consume_kernel<<<1, 32, 0, cudaStreamTailLaunch>>>(p);
    }
}
int main() {
    int host[64]{}, *p = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    // Host 默认 stream
    //   |
    //   +-- 启动 parent kernel
    //   |       |
    //   |       +-- T0 提交 producer 到 device 默认 stream
    //   |       +-- T0 提交 consumer 到 tail stream
    //   |       |
    //   |       +-- parent 所有线程执行结束 ----+
    //   |                                       |
    //   |           producer 写入 p[0~31]       |
    //   |           producer 执行结束 ----------+
    //   |                                       |
    //   |                                       v
    //   |                             consumer 开始执行
    //   |                             读取 p[0~31]
    //   |                             写入 p[32~63]
    //   |                                       |
    //   +-- cudaDeviceSynchronize() 返回 <------+
    // PS: parent 自身的线程与 producer kernel 的执行完成顺序没有保证.
    device_tail_launch_parent_kernel<<<1, 32>>>(device_in, p);
    CUDA_CHECK(cudaGetLastError());
    // host 等待 parent 及 producer/consumer 全部完成, 才复制 64 个 int 回 CPU.
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::check_indices(32, [&](int i) { return host[i] == i + 1 && host[32 + i] == 3 * (i + 1); });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_in));
}
