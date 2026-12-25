// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Foundry project
//
// test_smem_restore.py: report the dynamic shared memory size of each restored launch.

#include <cuda.h>
#include <cuda_runtime.h>

__global__ void smem_probe(int* out) {
  unsigned bytes;
  asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(bytes));
  *out = static_cast<int>(bytes);
}

extern "C" int oversized_limit() {
#if CUDA_VERSION >= 13040
  int bytes = 0;
  CUresult r =
      cuDeviceGetAttribute(&bytes, CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK, 0);
  if (r == CUDA_ERROR_INVALID_VALUE)  // older driver
    return 0;
  return r == CUDA_SUCCESS ? bytes : -1;
#else
  return 0;
#endif
}

extern "C" int enable_oversized_smem() {
#if CUDA_VERSION >= 13040
  cudaFunction_t f;
  cudaError_t r = cudaGetFuncBySymbol(&f, reinterpret_cast<const void*>(smem_probe));
  if (r != cudaSuccess)
    return static_cast<int>(r);
  return static_cast<int>(cuFuncSetAttribute(reinterpret_cast<CUfunction>(f),
                                             CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE,
                                             CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY));
#else
  return static_cast<int>(cudaErrorNotSupported);
#endif
}

extern "C" int launch_smem_probe(int* out, int bytes, void* stream) {
  smem_probe<<<1, 1, bytes, static_cast<cudaStream_t>(stream)>>>(out);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int launch_with_smem_mode(int* out, int bytes, void* stream, int mode) {
#if CUDA_VERSION >= 13040
  cudaFunction_t f;
  cudaError_t r = cudaGetFuncBySymbol(&f, reinterpret_cast<const void*>(smem_probe));
  if (r != cudaSuccess)
    return static_cast<int>(r);
  CUlaunchAttribute attr{};
  attr.id = CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE;
  attr.value.sharedMemoryMode = static_cast<CUsharedMemoryMode>(mode);
  CUlaunchConfig config{
      1, 1, 1, 1, 1, 1, static_cast<unsigned>(bytes), static_cast<CUstream>(stream), &attr, 1};
  void* args[] = {&out};
  return static_cast<int>(
      cuLaunchKernelEx(&config, reinterpret_cast<CUfunction>(f), args, nullptr));
#else
  return static_cast<int>(cudaErrorNotSupported);
#endif
}
