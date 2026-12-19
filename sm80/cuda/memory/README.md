# Ampere / SM80 / cuda / memory

已学习 0 / 11

- [ ] [Shared memory](shared_memory.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.shared_memory -->
  - Each block has its own shared array; each lane reads its initialized element.
  - 先修 [thread_index](../execution/thread_index.cu)
- [ ] [Dynamic shared memory](dynamic_shared.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.dynamic_shared -->
  - Launch third parameter specifies dynamic shared memory bytes.
  - 先修 [shared_memory](shared_memory.cu)
- [ ] [Shared address conversion](cvta_generic_to_shared.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.cvta_generic_to_shared -->
  - Converting two adjacent shared addresses produces byte offsets four bytes apart.
  - 先修 [shared_memory](shared_memory.cu)
- [ ] [atomicAdd](atomic_add.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_add -->
  - Atomic addition serializes updates to a single address.
  - 先修 [memset](../runtime/memset.cu), [thread_index](../execution/thread_index.cu)
- [ ] [atomicMax](atomic_max.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_max -->
  - Atomic maximum retains the largest submitted operand.
  - 先修 [memset](../runtime/memset.cu), [thread_index](../execution/thread_index.cu)
- [ ] [atomicMin](atomic_min.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_min -->
  - Atomic minimum retains the smallest submitted operand.
  - 先修 [memset](../runtime/memset.cu), [thread_index](../execution/thread_index.cu)
- [ ] [atomicCAS](atomic_cas.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_cas -->
  - Atomic compare-and-swap changes the value only if it equals the expected value.
  - 先修 [memset](../runtime/memset.cu), [thread_index](../execution/thread_index.cu)
- [ ] [atomicExch](atomic_exch.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.atomic_exch -->
  - Atomic exchange stores a new value.
  - 先修 [memset](../runtime/memset.cu), [thread_index](../execution/thread_index.cu)
- [ ] [CUDA data alignment](alignment.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.alignment -->
  - Explicit alignment ensures a vector-sized structure has the expected size and alignment.
  - 先修 [shared_memory](shared_memory.cu)
- [ ] [Vectorized memory access](vector_load.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.vector_load -->
  - Aligned vector loads and stores preserve all four components.
  - 先修 [alignment](alignment.cu), [memcpy](../runtime/memcpy.cu)
- [ ] [Restrict-qualified pointers](restrict_pointer.cu) · `sm_80`  <!-- lesson: sm80.cuda.memory.restrict_pointer -->
  - Independent input and output allocations meet the no-alias contract; kernel results agree with an ordinary reference.
  - 先修 [memcpy](../runtime/memcpy.cu)
