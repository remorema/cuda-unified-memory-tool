######## CUDA Unified Memory Allocation Tests ########

Small CUDA C++ utilities that allocate and touch large amounts of NVIDIA CUDA Unified Memory.

The project contains three independent programs:

| Source file | Requested allocation |
|---|---:|
| `cuda_unified_12gb.cu` | 12 GiB |
| `cuda_unified_24gb.cu` | 24 GiB |
| `cuda_unified_40gb.cu` | 40 GiB |

Each program performs the same test. The only functional difference between the three source files is the allocation size.

## What does it do?

Each executable:

1. Selects CUDA device `0` (the first CUDA device).
2. Reads and displays the GPU name.
3. Displays the initial total, used and free GPU memory reported by `cudaMemGetInfo()`.
4. Requests a Unified Memory allocation using `cudaMallocManaged()`.
5. Launches a CUDA kernel that writes `1.0f` to every element in the allocation.
6. Synchronizes the device and displays GPU memory information again.
7. Prints the first value as a simple check that the memory was written.
8. Keeps the allocation alive until ENTER is pressed, then releases it with `cudaFree()`.

The kernel writes to the entire allocation so that the memory is actually accessed by the GPU; the program does not merely request an allocation and exit.

## Important: Unified Memory is not the same as dedicated VRAM

CUDA Unified Memory provides a managed memory address space accessible by the CPU and GPU. It does **not** mean that the entire requested allocation is guaranteed to remain resident in the GPU's physical VRAM.

Depending on the GPU, driver, CUDA runtime and system configuration, CUDA may migrate memory between system RAM and GPU memory, or manage oversubscription through paging. Consequently:

- A 24 GiB or 40 GiB allocation does not imply that a GPU with that much physical VRAM is present.
- The allocation may fail if the system cannot provide the required managed memory resources.
- The kernel may encounter an error while touching the allocation, even if the allocation call itself succeeded.
- The VRAM figures printed by `cudaMemGetInfo()` report the CUDA device's memory information; they should not be interpreted as a direct measurement of how much of the Unified Memory allocation is permanently resident in VRAM.

These programs are allocation and memory-access tests, not benchmarks. They do not measure bandwidth, latency or performance.

######## REQUIREMENTS ########

### Hardware

- An NVIDIA GPU supported by the installed CUDA driver and CUDA Toolkit.
- Enough system resources and a compatible CUDA Unified Memory implementation to handle the requested allocation.

The 12, 24 and 40 GiB figures are requested allocation sizes, not minimum dedicated-VRAM requirements. Actual feasibility depends on the platform and its available memory resources.

### Software

- NVIDIA graphics driver compatible with the installed CUDA Toolkit.
- NVIDIA CUDA Toolkit, including the CUDA compiler (`nvcc`) and CUDA runtime headers/libraries.
- On Windows, a Microsoft Visual C++ toolchain supported by the selected CUDA Toolkit version.

No third-party libraries or Python packages are required.

######## INSTALLATION ########

### 1. Install or update the NVIDIA driver

Install an NVIDIA driver that is compatible with the CUDA Toolkit version you intend to use.

You can check that the driver recognises your GPU by opening Command Prompt or PowerShell and running:

```powershell
nvidia-smi
```

### 2. Install the CUDA Toolkit

Download and install the NVIDIA CUDA Toolkit:

<https://developer.nvidia.com/cuda-downloads>

Choose the installer for your operating system and follow NVIDIA's installation instructions.

After installation, open a new terminal and check that the CUDA compiler is available:

```powershell
nvcc --version
```

If `nvcc` is not recognised, check that the CUDA Toolkit `bin` directory is in your `PATH`, or use the CUDA-enabled development command prompt installed with your toolchain.

### 3. Install the Microsoft C++ build tools (Windows)

On Windows, `nvcc` uses a supported Microsoft C++ compiler to compile host code.

Install the Visual Studio Build Tools or Visual Studio with the **Desktop development with C++** workload. Make sure the selected compiler version is supported by your installed CUDA Toolkit.

NVIDIA's CUDA installation guide documents the supported compiler versions:

<https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/>

######## COMPILATION ########

Open **x64 Native Tools Command Prompt for Visual Studio** (or another terminal where the supported MSVC compiler environment is configured).

Change directory to the folder containing the `.cu` files:

```powershell
cd path\to\cuda-unified-memory
```

Compile each program separately with `nvcc`:

### 12 GiB version

```powershell
nvcc -O2 -o cuda_unified_12gb.exe cuda_unified_12gb.cu
```

### 24 GiB version

```powershell
nvcc -O2 -o cuda_unified_24gb.exe cuda_unified_24gb.cu
```

### 40 GiB version

```powershell
nvcc -O2 -o cuda_unified_40gb.exe cuda_unified_40gb.cu
```

The `-O2` option enables compiler optimisations. No additional libraries need to be specified: the CUDA runtime is used through the standard CUDA compilation process.

## Execution

Run the executable corresponding to the allocation size you want to test.

```powershell
.\cuda_unified_12gb.exe
```

Or:

```powershell
.\cuda_unified_24gb.exe
```

Or:

```powershell
.\cuda_unified_40gb.exe
```

The program displays the GPU name and memory information before and after the kernel accesses the allocation.

When the message below appears:

```text
Press ENTER to release...
```

press ENTER to free the Unified Memory allocation and exit.

**Save your work before running large allocation tests.** These programs deliberately request and access large amounts of memory. Depending on the system, this can put substantial pressure on GPU memory and system RAM, affect other GPU applications, or cause an allocation or execution failure.

## Source layout

```text
.
├── cuda_unified_12gb.cu
├── cuda_unified_24gb.cu
└── cuda_unified_40gb.cu
```

Each `.cu` file is a standalone program and can be compiled independently.

######## TROUBLESHOOTING ########

### `nvcc` is not recognised

The CUDA Toolkit compiler is either not installed or its `bin` directory is not available in the current `PATH`. Open a new terminal after installation, or use a CUDA/Visual Studio developer command prompt.

### The compiler cannot find a supported host compiler

On Windows, check that the Microsoft C++ Build Tools are installed and that their version is supported by your CUDA Toolkit release. Run the build from a Visual Studio developer command prompt.

### CUDA reports that no device is available

Check that the NVIDIA driver is installed correctly and that the GPU is visible in:

```powershell
nvidia-smi
```

The programs use CUDA device `0`. They do not currently provide a command-line option to select another device.

### The allocation or kernel execution fails

The requested allocation may exceed the resources available to the CUDA Unified Memory implementation on the current system. A successful `cudaMallocManaged()` call alone does not guarantee that the subsequent GPU access will complete successfully.

Try a smaller allocation first, close applications using the GPU, and check the CUDA error printed by the program.

## Technical notes

- The allocation sizes are calculated using `1024 × 1024 × 1024` bytes per unit. Thus, the source constants `12`, `24` and `40` represent **GiB**, even though the console output labels them as `GB`.
- The allocation uses `float` elements (4 bytes each).
- The CUDA kernel uses 256 threads per block.
- The programs select device index `0`.
- The allocation remains active until the user presses ENTER.
- The programs do not change GPU settings, modify GPU firmware or overclock the GPU.

## License and Proprietary Software Disclaimer

No license is specified in this repository. All rights are reserved by the author unless a license is explicitly added. No permission is granted for redistribution, modification, or commercial use without the author's explicit consent.

Unless otherwise stated, all source code and original materials contained in this repository are the original work of the author and are protected by applicable copyright laws. No third-party code has been incorporated into this project unless explicitly identified.

## NVIDIA Copyright 

All NVIDIA software, technologies, tools, libraries, drivers, CUDA components, and related materials used by or associated with this project are the property of NVIDIA Corporation and are protected by applicable copyright and other intellectual property laws. NVIDIA, CUDA, CUDA Toolkit, CUDA Unified Memory, and related names and trademarks are owned by NVIDIA Corporation.

This repository uses NVIDIA software and technologies. All rights to NVIDIA software and materials remain with NVIDIA Corporation. This project does not claim ownership of NVIDIA software, technologies, or trademarks.

This project is an independent set of test utilities and is not affiliated with, endorsed by, or sponsored by NVIDIA Corporation.
