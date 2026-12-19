# Ampere / SM80 / ptx / memory

已学习 0 / 7

- [ ] [Global load](ld_global.cu) - `sm_80`  <!-- lesson: sm80.ptx.memory.ld_global -->
  - ld.global reads aligned global memory by its 64-bit address.
  - 先修 [memcpy](../../cuda/runtime/memcpy.cu)
- [ ] [Global store](st_global.cu) - `sm_80`  <!-- lesson: sm80.ptx.memory.st_global -->
  - st.global writes to an address in global memory.
  - 先修 [ld_global](ld_global.cu)
- [ ] [Shared load](ld_shared.cu) - `sm_80`  <!-- lesson: sm80.ptx.memory.ld_shared -->
  - ld.shared accesses a shared-memory byte address.
  - 先修 [cvta_generic_to_shared](../../cuda/memory/cvta_generic_to_shared.cu), [syncwarp](../../cuda/synchronization/syncwarp.cu)
- [ ] [Shared store](st_shared.cu) - `sm_80`  <!-- lesson: sm80.ptx.memory.st_shared -->
  - st.shared writes to a shared-memory byte address.
  - 先修 [ld_shared](ld_shared.cu)
- [ ] [Volatile vector global load](ld_global_volatile.cu) - `sm_80`  <!-- lesson: sm80.ptx.memory.ld_global_volatile -->
  - An aligned vector volatile load preserves four input words in order.
  - 先修 [ld_global](ld_global.cu)
- [ ] [Cache-global vector load](ld_global_cg_vector.cu) - `sm_80`  <!-- lesson: sm80.ptx.memory.ld_global_cg_vector -->
  - A 16-byte vector loaded with .cg returns four independent aligned words.
  - 先修 [ld_global](ld_global.cu), [vector_load](../../cuda/memory/vector_load.cu)
- [ ] [Release reduction counter](red_release_counter.cu) - `sm_80`  <!-- lesson: sm80.ptx.memory.red_release_counter -->
  - A release atomic reduction increments a counter without returning the previous value.
  - 先修 [atomic_add](../../cuda/memory/atomic_add.cu)
