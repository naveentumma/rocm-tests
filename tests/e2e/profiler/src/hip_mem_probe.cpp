// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Prints device memory info and tries a few allocation types; used to check a ROCm install on a node.
#include <hip/hip_runtime.h>
#include <cstdio>

int main() {
    int dev = 0;
    hipDeviceProp_t p;
    printf("getDeviceProperties=%s\n", hipGetErrorString(hipGetDeviceProperties(&p, dev)));
    printf("name=%s gcnArch=%s integrated=%d managedMemory=%d totalGlobalMem=%zu\n", p.name, p.gcnArchName,
           p.integrated, p.managedMemory, p.totalGlobalMem);
    size_t freeb = 0, total = 0;
    printf("memGetInfo=%s free=%zu total=%zu\n", hipGetErrorString(hipMemGetInfo(&freeb, &total)), freeb, total);
    for (size_t sz : {size_t(4096), size_t(1) << 20, size_t(1) << 30}) {
        void* d = nullptr;
        hipError_t e = hipMalloc(&d, sz);
        hipError_t m = e == hipSuccess ? hipMemset(d, 0, sz) : e;
        printf("hipMalloc(%zu)=%s memset=%s\n", sz, hipGetErrorString(e), hipGetErrorString(m));
        if (d) (void)hipFree(d);
        void* h = nullptr;
        e = hipHostMalloc(&h, sz);
        printf("hipHostMalloc(%zu)=%s\n", sz, hipGetErrorString(e));
        if (h) (void)hipHostFree(h);
    }
    return 0;
}
