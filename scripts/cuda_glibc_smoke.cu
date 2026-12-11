#include <math.h>
#include <nvml.h>

__global__ void cuda_compat_smoke(float *output) {
    output[0] = sinpif(0.25f);
}

int main() {
    int device_count = 0;
    return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0 ? 0 : 1;
}
