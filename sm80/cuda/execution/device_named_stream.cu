/* demo-meta
{
  "id": "sm80.cuda.execution.device_named_stream",
  "title": "Device-created named stream",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "execution",
  "target": "sm_80",
  "learned": false,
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

__global__ void device_named_stream_set_values_kernel(int* out) { out[threadIdx.x] = threadIdx.x + 1; }
__global__ void device_named_stream_multiply_kernel(int* out) { out[threadIdx.x] *= 3; }
__global__ void device_named_stream_parent_kernel(int* out, int* status) {
    if (threadIdx.x != 0) return;
    cudaStream_t stream{};
    // 创建 device 端 stream, 保证操作同一个 out 的两个子 kernel 按提交顺序执行.
    cudaError_t error = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (error == cudaSuccess) {
        device_named_stream_set_values_kernel<<<1, 32, 0, stream>>>(out);
        error = cudaGetLastError();
        if (error == cudaSuccess) {
            device_named_stream_multiply_kernel<<<1, 32, 0, stream>>>(out);
            error = cudaGetLastError();
        }
        cudaError_t destroy = cudaStreamDestroy(stream);
        if (error == cudaSuccess) error = destroy;
    }
    *status = error;
}
int main() {
    int host[32]{}, status = -1, *p = nullptr, *d_status = nullptr;
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    CUDA_CHECK(cudaMalloc(&d_status, sizeof(int)));
    device_named_stream_parent_kernel<<<1, 32>>>(p, d_status);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&status, d_status, sizeof(status), cudaMemcpyDeviceToHost));
    verify::require(status == cudaSuccess);
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [&](int i) { return 3 * (i + 1); });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(d_status));
}
