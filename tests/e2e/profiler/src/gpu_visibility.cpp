// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Effect of the duplicate registration on a running GPU program: does it still compute correctly, and do sysfs and
// amd-smi see it?
//   gpu_visibility THREADS   parent: fork; the child starts THREADS idle threads, opens /dev/kfd (O_CLOEXEC) and execs
//                            "gpu_visibility --gpu"
//   gpu_visibility --gpu     exec'd image: opens /dev/kfd at once, adds 1 to 1M ints on the GPU, checks every value,
//                            then checks /sys/class/kfd/kfd/proc/<pid> and `amd-smi process --json` for its own pid;
//                            with HOLD_S=n it then keeps the GPU buffer allocated for n seconds (prints READY first)
#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
__global__ void add1(int *a, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] += 1; }
static void *idle(void *) { pause(); return nullptr; }
static int entry(pid_t p) { char s[64]; struct stat st; snprintf(s, sizeof s, "/sys/class/kfd/kfd/proc/%d", (int)p); return stat(s, &st) == 0; }
int main(int argc, char **argv) {
  if (argc == 2 && !strcmp(argv[1], "--gpu")) {
    int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    pid_t me = getpid();
    const int n = 1 << 20; int *d; int *h = (int *)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) h[i] = i;
    hipError_t e1 = hipMalloc(&d, n * sizeof(int));
    hipMemcpy(d, h, n * sizeof(int), hipMemcpyHostToDevice);
    add1<<<n / 256, 256>>>(d, n);
    hipError_t e2 = hipDeviceSynchronize();
    hipMemcpy(h, d, n * sizeof(int), hipMemcpyDeviceToHost);
    long bad = 0; for (int i = 0; i < n; i++) bad += (h[i] != i + 1);
    char cmd[256];
    snprintf(cmd, sizeof cmd, "amd-smi process --json 2>/dev/null | grep -c '\"pid\": %d,'", (int)me);
    FILE *f = popen(cmd, "r"); int seen = 0; if (f) { if (fscanf(f, "%d", &seen) != 1) seen = 0; pclose(f); }
    printf("GPU pid=%d kfd_fd=%d hipMalloc=%s kernel=%s wrong_values=%ld sysfs_proc_entry=%d amd_smi_lists_pid=%d\n",
           (int)me, fd >= 0, hipGetErrorString(e1), hipGetErrorString(e2), bad, entry(me), seen > 0);
    fflush(stdout);
    const char *hold = getenv("HOLD_S");
    if (hold) { printf("READY pid=%d holding %s s with the GPU buffer allocated\n", (int)me, hold); fflush(stdout); sleep(atoi(hold)); }
    hipFree(d); return bad != 0;
  }
  int threads = argc > 1 ? atoi(argv[1]) : 0;
  pid_t c = fork();
  if (c == 0) {
    for (int i = 0; i < threads; i++) { pthread_t t; pthread_create(&t, nullptr, idle, nullptr); }
    int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC); (void)fd;
    execl("/proc/self/exe", argv[0], "--gpu", (char *)nullptr); _exit(127);
  }
  int st; waitpid(c, &st, 0); return WIFEXITED(st) ? WEXITSTATUS(st) : 128;
}
