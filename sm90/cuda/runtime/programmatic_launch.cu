/* demo-meta
{
  "id": "sm90.cuda.runtime.programmatic_launch",
  "title": "Programmatic dependent launch",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_90",
  "learned": false,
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

#define CUDA_CHECK(call)                                                                                    \
    do {                                                                                                    \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::exit(EXIT_FAILURE);                                                                        \
        }                                                                                                   \
    } while (0)

__global__ void pdl_produce(int* p) {
    p[threadIdx.x] = threadIdx.x + 7;
    cudaTriggerProgrammaticLaunchCompletion();
}
__global__ void pdl_consume(int* p) {
    int lane = threadIdx.x;
    cudaGridDependencySynchronize();
    p[lane] *= 3;
}
int main() {
    int *p = nullptr, host[32]{};
    cudaStream_t s;
    CUDA_CHECK(cudaStreamCreate(&s));
    CUDA_CHECK(cudaMalloc(&p, sizeof(host)));
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(1);
    config.blockDim = dim3(32);
    config.stream = s;
    config.attrs = &attr;
    config.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, pdl_produce, p));
    CUDA_CHECK(cudaLaunchKernelEx(&config, pdl_consume, p));
    CUDA_CHECK(cudaStreamSynchronize(s));
    CUDA_CHECK(cudaMemcpy(host, p, sizeof(host), cudaMemcpyDeviceToHost));
    verify::generated(host, [](int i) { return (i + 7) * 3; });
    CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaStreamDestroy(s));
}
