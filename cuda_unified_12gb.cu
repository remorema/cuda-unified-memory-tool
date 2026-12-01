#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>


#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                 \
        printf("CUDA error: %s (%s:%d)\n",                  \
               cudaGetErrorString(err), __FILE__, __LINE__); \
        exit(1);                                              \
    }                                                         \
} while(0)



__global__ void warmup(float* memory, size_t elements)
{
    size_t idx =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < elements)
    {
        memory[idx] = 1.0f;
    }
}



void printVRAM()
{
    size_t freeMem = 0;
    size_t totalMem = 0;

    CUDA_CHECK(cudaMemGetInfo(
        &freeMem,
        &totalMem
    ));


    printf("VRAM total : %.2f GB\n",
        totalMem / 1024.0 / 1024.0 / 1024.0);

    printf("VRAM usada : %.2f GB\n",
        (totalMem - freeMem) /
        1024.0 / 1024.0 / 1024.0);

    printf("VRAM livre : %.2f GB\n\n",
        freeMem /
        1024.0 / 1024.0 / 1024.0);
}



int main()
{
    int device = 0;


    CUDA_CHECK(cudaSetDevice(device));


    cudaDeviceProp prop{};

    CUDA_CHECK(cudaGetDeviceProperties(
        &prop,
        device
    ));


    printf("GPU: %s\n\n",
        prop.name);



    printf("Estado inicial:\n");
    printVRAM();



    const size_t ALLOC_GB = 12;


    size_t bytes =
        ALLOC_GB *
        1024ULL *
        1024ULL *
        1024ULL;


    size_t elements =
        bytes / sizeof(float);



    float* unified = nullptr;



    printf("A reservar %zu GB Unified Memory...\n\n",
        ALLOC_GB);



    CUDA_CHECK(cudaMallocManaged(
        &unified,
        bytes
    ));



    printf("Reserva concluida.\n\n");



    printf("A activar paginas na GPU...\n");



    int threads = 256;

    int blocks =
        (int)((elements + threads - 1)
        / threads);



    warmup<<<blocks, threads>>>(
        unified,
        elements
    );



    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaDeviceSynchronize());



    printf("\nMemoria activa.\n\n");


    printVRAM();



    printf("Primeiro valor: %.1f\n",
        unified[0]);



    printf("\nMantendo memoria alocada.\n");
    printf("Pressiona ENTER para libertar...\n");


    getchar();



    CUDA_CHECK(cudaFree(unified));


    printf("Memoria libertada.\n");


    return 0;
}