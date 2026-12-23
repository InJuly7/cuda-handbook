# Ampere / SM80 / ptx / memory

已学习 7 / 7

- [x] [Global load](ld_global.cu) - `sm_80` 12-21 11:08 <!-- lesson: sm80.ptx.memory.ld_global -->
  - ld.global reads aligned global memory by its 64-bit address, with each lane loading a distinct input element using its thread index.
  - 先修 [memcpy](../../cuda/runtime/memcpy.cu)
- [x] [Global store](st_global.cu) - `sm_80` 12-21 11:30 <!-- lesson: sm80.ptx.memory.st_global -->
  - st.global writes a 32-bit value to an aligned global-memory address, with each lane storing its input value at the corresponding output index.
  - 先修 [ld_global](ld_global.cu)
- [x] [Shared load](ld_shared.cu) - `sm_80` 12-21 11:30 <!-- lesson: sm80.ptx.memory.ld_shared -->
  - ld.shared reads a 32-bit value from a shared-memory byte address, with each lane loading its staged input element and writing it to the corresponding output index.
  - 先修 [cvta_generic_to_shared](../../cuda/memory/cvta_generic_to_shared.cu), [syncwarp](../../cuda/synchronization/syncwarp.cu)
- [x] [Shared store](st_shared.cu) - `sm_80` 12-21 11:30 <!-- lesson: sm80.ptx.memory.st_shared -->
  - st.shared writes a 32-bit input value to a shared-memory byte address selected by the thread index, then adjacent lanes exchange the stored values and write them to global memory.
  - 先修 [ld_shared](ld_shared.cu)
- [x] [Volatile vector global load](ld_global_volatile.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.memory.ld_global_volatile -->
  - An aligned vector volatile load preserves four input words in order.
  - 先修 [ld_global](ld_global.cu)
- [x] [Cache-global vector load](ld_global_cg_vector.cu) - `sm_80` 12-22 19:28 <!-- lesson: sm80.ptx.memory.ld_global_cg_vector -->
  - A 16-byte vector loaded with .cg returns four independent aligned words.
  - 先修 [ld_global](ld_global.cu), [vector_load](../../cuda/memory/vector_load.cu)
- [x] [Release reduction counter](red_release_counter.cu) - `sm_80` 12-23 20:29 <!-- lesson: sm80.ptx.memory.red_release_counter -->
  - A release atomic reduction increments a counter without returning the previous value. / An acquire load observing the final counter value synchronizes with all producer release increments before reading their payloads.
  - 先修 [atomic_add](../../cuda/memory/atomic_add.cu)
