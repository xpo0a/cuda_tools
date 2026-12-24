# cuda_tools

The [matrix multiplication example](0_matrixMul/) compares a CPU implementation
with two CUDA kernels. One kernel reads directly from global memory. The other
loads tiles into shared memory.

## Build and run

You need a CUDA-capable GPU, the CUDA Toolkit and Make.

**Before building**, place a compatible `error.cuh` in `0_matrixMul/` or on
the compiler's include path. [matrixMul.cu](0_matrixMul/matrixMul.cu) uses
the header's `CHECK(...)` macro for CUDA runtime calls. The repository does
not include this header, so a fresh clone alone will fail to compile.

From the repository root, once the header is available, run

```sh
cd 0_matrixMul
make
./matrix_mul
```

The [Makefile](0_matrixMul/Makefile) defaults to `/usr/local/cuda/bin/nvcc`.
If `nvcc` is on your PATH, you can use `make CC=nvcc` instead of editing the file.

## Reading the results

- GPU times are in milliseconds and CPU time is in seconds. Both GPU timings
  include a copy back to the host. Only the first also includes the input
  transfers to the GPU.
- The default inputs are 1000 × 500 and 500 × 1000. The shared-memory kernel
  assumes square matrices and receives only `n = 500`, so it does not write
  the full 1000 × 1000 result.
- The second input contains zeros. The final check compares the shared-memory
  output with zero. Even a `Pass!!!` message does not verify that both kernels
  match the CPU on general inputs.
