# Ampere / SM80 / cuda / runtime

已学习 0 / 11

- [ ] [Device allocation and free](malloc.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.malloc -->
  - cudaMalloc allocates device storage; cudaFree releases it.
- [ ] [Host and device copies](memcpy.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.memcpy -->
  - cudaMemcpy transfers bytes in both directions, preserving values.
  - 先修 [malloc](malloc.cu)
- [ ] [Byte initialization](memset.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.memset -->
  - cudaMemset repeats one byte, not an integer value.
  - 先修 [memcpy](memcpy.cu)
- [ ] [Device selection](get_device.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.get_device -->
  - cudaSetDevice changes the current device; cudaGetDevice retrieves it.
- [ ] [Runtime error state](last_error.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.last_error -->
  - cudaGetLastError returns and clears the per-thread last error state.
  - 先修 [get_device](get_device.cu)
- [ ] [Device synchronization](device_synchronize.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.device_synchronize -->
  - cudaDeviceSynchronize waits for previously submitted device work and reports asynchronous failures.
  - 先修 [memcpy](memcpy.cu), [last_error](last_error.cu)
- [ ] [Device properties](device_properties.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.device_properties -->
  - Runtime properties report compute capability and warp size; attributes agree with properties.
  - 先修 [get_device](get_device.cu), [warp_size](../execution/warp_size.cu)
- [ ] [Stream lifecycle and synchronization](stream.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.stream -->
  - Operations enqueued to a stream complete before cudaStreamSynchronize returns.
  - 先修 [memset](memset.cu)
- [ ] [CUDA event timing](event.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.event -->
  - Events recorded in a stream establish ordering and report elapsed milliseconds.
  - 先修 [stream](stream.cu)
- [ ] [Kernel function attributes](function_attributes.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.function_attributes -->
  - cudaFuncGetAttributes returns launch limits; cudaFuncSetAttribute configures dynamic shared memory.
  - 先修 [device_properties](device_properties.cu)
- [ ] [Active blocks per multiprocessor](occupancy.cu) · `sm_80`  <!-- lesson: sm80.cuda.runtime.occupancy -->
  - Occupancy API reports a positive bound for a valid block size.
  - 先修 [function_attributes](function_attributes.cu)
