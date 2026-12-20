/* demo-meta
{
  "id": "sm80.cuda.runtime.peer_access_query",
  "title": "Peer-access capability",
  "stage": "sm80",
  "kind": "cuda",
  "topic": "runtime",
  "target": "sm_80",
  "learned": false,
  "primitives": [
    "cudaDeviceCanAccessPeer"
  ],
  "variants": [],
  "knowledge_points": [
    "Peer-access support is queried per device pair; single-device systems have no distinct pairs to query."
  ],
  "prerequisites": [
    "sm80.cuda.runtime.get_device"
  ],
  "references": [
    "https://docs.nvidia.com/cuda/cuda-runtime-api/"
  ],
  "pmpp_pdf_pages": [
    508,
    478
  ]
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

int main() {
    int count = 0, original = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    CUDA_CHECK(cudaGetDevice(&original));
    verify::require(count > 0 && original >= 0 && original < count);
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < count; ++j) {
            if (i == j) continue;
            int supported = -1;
            // 查询 device i 是否能够直接访问 device j 分配的内存.
            CUDA_CHECK(cudaDeviceCanAccessPeer(&supported, i, j));
            verify::require(supported == 0 || supported == 1);
        }
    }
}
