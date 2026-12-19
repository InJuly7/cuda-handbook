/* demo-meta
{
  "id": "sm90.cuda.runtime.driver_entry_point",
  "title": "Driver entry point lookup",
  "stage": "sm90",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_90",
  "learned": false,
  "primitives": [
    "cudaGetDriverEntryPointByVersion"
  ],
  "variants": [],
  "knowledge_points": [
    "Versioned lookup returns a callable pointer for cuTensorMapEncodeTiled."
  ],
  "prerequisites": [
    "sm90.cuda.tma.tensor_map"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ]
}
*/

#include <cuda_runtime.h>
#include "verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

#include <cuda.h>
int main() {
    void* pointer = nullptr;
    cudaDriverEntryPointQueryResult query{};
    cudaError_t status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &pointer, 12000, 0, &query);
    verify::require(status == cudaSuccess);
    verify::require(query == cudaDriverEntryPointSuccess && pointer != nullptr);
}
