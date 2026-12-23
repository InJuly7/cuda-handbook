/* demo-meta
{
  "id": "sm80.cuda.execution.device_named_stream",
  "title": "Device-created named stream",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": true,
  "primitives": [
    "device cudaStreamCreateWithFlags",
    "device cudaStreamDestroy"
  ],
  "variants": [],
  "knowledge_points": [
    "A parent creates a nonblocking device stream and submits two ordered children to it; host synchronization observes their composed result."
  ],
  "prerequisites": [
    "sm80.cuda.execution.device_launch",
    "sm80.cuda.runtime.stream_flags"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/archive/13.2.2/cuda-programming-guide/04-special-topics/dynamic-parallelism.html"
  ],
  "pmpp_pdf_pages": [
    485,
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

__global__ void device_named_stream_set_values_kernel(const int* in, int* out) { out[threadIdx.x] = in[threadIdx.x]; }
__global__ void device_named_stream_multiply_kernel(int* out) { out[threadIdx.x] *= 3; }
__global__ void device_named_stream_parent_kernel(const int* in, int* out, int* status) {
    if (threadIdx.x != 0) return;
    cudaStream_t stream{};
    // 父 kernel 的 T0 在 GPU 上创建一个命名 stream (cudaStreamNonBlocking 为 device 端创建时使用的 flag).
    // 两个 child 对同一 out[0..31] 执行有数据依赖的操作, 因此提交到同一条 stream.
    // 第一个 child: out = [1,2,3,...,32]
    // 第二个 child: out = [3,6,9,...,96] (每项乘 3)
    // 同一 stream 按提交顺序执行, 第一个 child 完成后第二个才能读取这些值.
    cudaError_t error = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (error == cudaSuccess) {
        device_named_stream_set_values_kernel<<<1, 32, 0, stream>>>(in, out);
        error = cudaGetLastError();
        if (error == cudaSuccess) {
            device_named_stream_multiply_kernel<<<1, 32, 0, stream>>>(out);
            error = cudaGetLastError();
        }
        // cudaStreamDestroy 销毁句柄, 已提交的 child 继续执行, 待其完成后回收 stream 资源.
        cudaError_t destroy = cudaStreamDestroy(stream);
        if (error == cudaSuccess) error = destroy;
    }
    // 把创建 stream, 提交 child 或销毁 stream 的错误码返回 host, 供同步后检查.
    *status = error;
    // parent 与 child 的线程完成顺序未定义
}
int main() {
    int host[32]{}, status = -1, *p = nullptr, *d_status = nullptr;
    int host_in[32];
    for (int i = 0; i < 32; ++i) host_in[i] = i + 1;
    int* device_in = nullptr;
    CUDA_CHECK(cudaMalloc(&device_in, sizeof(host_in)));
    CUDA_CHECK(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&d_status, sizeof(int)));
    device_named_stream_parent_kernel<<<1, 32>>>(device_in, p, d_status);
    CUDA_CHECK(cudaGetLastError());
    // cudaDeviceSynchronize() 在 host 等待此前提交的 GPU 工作完成, 包括 parent grid.
    // CUDA Dynamic Parallelism 保证 parent 自身的线程和全部 child grid 都完成后, parent grid 才算完成 (隐式同步).
    // 因此此调用成功返回时, 两个 child 均已完成, 可以从 device 回传最终结果.
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&status, d_status, sizeof(status), cudaMemcpyDeviceToHost));
    verify::require(status == cudaSuccess);
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return 3 * (i + 1); });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(device_in));
    CUDA_CHECK(cudaFree(d_status));
}
