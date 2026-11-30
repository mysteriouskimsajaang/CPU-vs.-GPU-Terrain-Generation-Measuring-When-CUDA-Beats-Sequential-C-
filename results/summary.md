# Results summary

Made by `viewer/plots.py` from the CSV files in this folder. Times are medians in milliseconds.

## Environment

```text
=== Environment ===
Run started        : 2026-11-30 14:47:16 (mode: all)
CPU                : Intel(R) Core(TM) i5-8400 CPU @ 2.80GHz
CPU logical cores  : 6
OpenMP             : on, 6 threads for the all-cores CPU version
Host compiler      : MSVC 195136260 (_MSC_VER 1951)
Build              : Release (optimized)
GPU                : NVIDIA GeForce GTX 1660 SUPER
GPU details        : compute capability 7.5, 22 SMs, 6.0 GB
CUDA toolkit       : 13.5 (compiled with), runtime 13.5, driver supports CUDA 13.5
Managed prefetch   : not available on this system (concurrent managed access)
GPU a*b+c merging  : off (--fmad=false is working)
GPU one-time setup : 178.72 ms (start-up + cudaMalloc, not part of any timing)
CPU a*b+c merging  : off
Math               : 32-bit float on CPU and GPU, same functions (terrain.h)
Seeds              : 3762183612631 (main), 42 (second test seed)
Timing             : 1 warm-up run (thrown away) + 30 timed runs per case
Baseline block     : 16 x 16 (256 threads per block)
Speedup            : CPU median time / GPU median time
GPU total time     : copy table in + kernel + copy heights back
```

## RQ1: world size (time in ms, speedup = CPU time / GPU total time)

GPU = the global-memory version (the baseline). The memory types are compared under RQ3.

**plains** (2 octaves)

| World | CPU 1 core | CPU all cores | GPU kernel | GPU total | vs 1 core | vs all cores | Faster |
|---|---:|---:|---:|---:|---:|---:|---|
| 16 x 16 | 0.0102 | 0.0055 | 0.0039 | 0.0884 | 0.1x | 0.1x | CPU |
| 32 x 32 | 0.0413 | 0.0169 | 0.0038 | 0.0550 | 0.8x | 0.3x | CPU |
| 48 x 48 | 0.0906 | 0.0340 | 0.0041 | 0.0542 | 1.7x | 0.6x | GPU vs 1 core only |
| 64 x 64 | 0.16 | 0.0301 | 0.0041 | 0.0581 | 2.7x | 0.5x | GPU vs 1 core only |
| 256 x 256 | 2.60 | 0.52 | 0.0069 | 0.12 | 20.9x | 4.2x | GPU |
| 1024 x 1024 | 43.0 | 10.8 | 0.0658 | 0.92 | 46.7x | 11.8x | GPU |
| 4096 x 4096 | 695 | 181 | 0.97 | 14.6 | 47.6x | 12.4x | GPU |

**hilly** (2 octaves)

| World | CPU 1 core | CPU all cores | GPU kernel | GPU total | vs 1 core | vs all cores | Faster |
|---|---:|---:|---:|---:|---:|---:|---|
| 16 x 16 | 0.0102 | 0.0027 | 0.0037 | 0.0541 | 0.2x | 0.0x | CPU |
| 32 x 32 | 0.0403 | 0.0086 | 0.0038 | 0.0571 | 0.7x | 0.2x | CPU |
| 48 x 48 | 0.0948 | 0.0190 | 0.0038 | 0.0539 | 1.8x | 0.4x | GPU vs 1 core only |
| 64 x 64 | 0.17 | 0.0312 | 0.0041 | 0.0550 | 3.0x | 0.6x | GPU vs 1 core only |
| 256 x 256 | 2.71 | 0.64 | 0.0073 | 0.12 | 21.9x | 5.2x | GPU |
| 1024 x 1024 | 44.3 | 11.3 | 0.0669 | 0.95 | 46.5x | 11.9x | GPU |
| 4096 x 4096 | 716 | 179 | 1.00 | 14.7 | 48.8x | 12.2x | GPU |

**mountains** (6 octaves)

| World | CPU 1 core | CPU all cores | GPU kernel | GPU total | vs 1 core | vs all cores | Faster |
|---|---:|---:|---:|---:|---:|---:|---|
| 16 x 16 | 0.0286 | 0.0063 | 0.0058 | 0.0534 | 0.5x | 0.1x | CPU |
| 32 x 32 | 0.12 | 0.0238 | 0.0061 | 0.0880 | 1.4x | 0.3x | GPU vs 1 core only |
| 48 x 48 | 0.27 | 0.0503 | 0.0061 | 0.0565 | 4.8x | 0.9x | GPU vs 1 core only |
| 64 x 64 | 0.49 | 0.13 | 0.0061 | 0.0548 | 8.9x | 2.4x | GPU |
| 256 x 256 | 7.93 | 2.18 | 0.0155 | 0.13 | 60.7x | 16.7x | GPU |
| 1024 x 1024 | 131 | 38.1 | 0.18 | 1.15 | 114.4x | 33.1x | GPU |
| 4096 x 4096 | 2151 | 568 | 2.84 | 16.9 | 127.3x | 33.6x | GPU |

## RQ4: cost of copying data (GPU, ms)

**plains**

| World | Bytes copied back | Copy table in | Kernel | Copy heights back | Total | Copying share |
|---|---:|---:|---:|---:|---:|---:|
| 16 x 16 | 1,024 | 0.0452 | 0.0039 | 0.0395 | 0.0884 | 95.9% |
| 32 x 32 | 4,096 | 0.0266 | 0.0038 | 0.0247 | 0.0550 | 93.0% |
| 48 x 48 | 9,216 | 0.0254 | 0.0041 | 0.0248 | 0.0542 | 92.9% |
| 64 x 64 | 16,384 | 0.0263 | 0.0041 | 0.0277 | 0.0581 | 92.8% |
| 256 x 256 | 262,144 | 0.0263 | 0.0069 | 0.0903 | 0.12 | 94.3% |
| 1024 x 1024 | 4,194,304 | 0.0285 | 0.0658 | 0.82 | 0.92 | 92.9% |
| 4096 x 4096 | 67,108,864 | 0.0562 | 0.97 | 13.6 | 14.6 | 93.3% |

**hilly**

| World | Bytes copied back | Copy table in | Kernel | Copy heights back | Total | Copying share |
|---|---:|---:|---:|---:|---:|---:|
| 16 x 16 | 1,024 | 0.0257 | 0.0037 | 0.0246 | 0.0541 | 93.6% |
| 32 x 32 | 4,096 | 0.0257 | 0.0038 | 0.0280 | 0.0571 | 93.4% |
| 48 x 48 | 9,216 | 0.0260 | 0.0038 | 0.0246 | 0.0539 | 93.2% |
| 64 x 64 | 16,384 | 0.0263 | 0.0041 | 0.0249 | 0.0550 | 93.0% |
| 256 x 256 | 262,144 | 0.0261 | 0.0073 | 0.0899 | 0.12 | 94.0% |
| 1024 x 1024 | 4,194,304 | 0.0284 | 0.0669 | 0.86 | 0.95 | 93.0% |
| 4096 x 4096 | 67,108,864 | 0.0403 | 1.00 | 13.6 | 14.7 | 93.2% |

**mountains**

| World | Bytes copied back | Copy table in | Kernel | Copy heights back | Total | Copying share |
|---|---:|---:|---:|---:|---:|---:|
| 16 x 16 | 1,024 | 0.0255 | 0.0058 | 0.0225 | 0.0534 | 89.9% |
| 32 x 32 | 4,096 | 0.0487 | 0.0061 | 0.0332 | 0.0880 | 93.0% |
| 48 x 48 | 9,216 | 0.0255 | 0.0061 | 0.0248 | 0.0565 | 88.9% |
| 64 x 64 | 16,384 | 0.0243 | 0.0061 | 0.0239 | 0.0548 | 88.8% |
| 256 x 256 | 262,144 | 0.0259 | 0.0155 | 0.0897 | 0.13 | 88.4% |
| 1024 x 1024 | 4,194,304 | 0.0569 | 0.18 | 0.91 | 1.15 | 83.9% |
| 4096 x 4096 | 67,108,864 | 0.0663 | 2.84 | 14.0 | 16.9 | 83.2% |

## RQ2: octaves (hilly, 1024 x 1024, ms)

| Octaves | CPU 1 core | CPU all cores | GPU kernel | GPU total | vs 1 core | vs all cores | Copying share |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 26.6 | 5.35 | 0.0412 | 0.92 | 28.8x | 5.8x | 95.5% |
| 2 | 44.3 | 11.3 | 0.0669 | 0.97 | 45.7x | 11.7x | 93.1% |
| 4 | 86.6 | 24.2 | 0.13 | 1.07 | 80.8x | 22.5x | 88.3% |
| 6 | 156 | 39.1 | 0.21 | 1.25 | 124.8x | 31.3x | 83.3% |
| 8 | 258 | 53.4 | 0.33 | 1.30 | 198.0x | 41.0x | 75.0% |

## RQ3 (first half): threads per block (hilly, GPU kernel time, ms)

| World | Block | Threads per block | Global | Constant | Shared | Global total | vs 1 core (global, total) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1024 x 1024 | 8 x 8 | 64 | 0.0657 | 0.0660 | 0.0873 | 0.95 | 46.7x |
| 1024 x 1024 | 16 x 16 | 256 | 0.0671 | 0.0664 | 0.0825 | 0.92 | 48.1x |
| 1024 x 1024 | 32 x 16 | 512 | 0.0713 | 0.0735 | 0.0860 | 1.00 | 44.4x |
| 1024 x 1024 | 32 x 32 | 1024 | 0.0773 | 0.0813 | 0.0874 | 1.03 | 43.1x |
| 4096 x 4096 | 8 x 8 | 64 | 1.00 | 0.99 | 1.34 | 14.6 | 49.0x |
| 4096 x 4096 | 16 x 16 | 256 | 1.01 | 1.01 | 1.26 | 14.6 | 49.1x |
| 4096 x 4096 | 32 x 16 | 512 | 1.08 | 1.12 | 1.31 | 14.9 | 48.0x |
| 4096 x 4096 | 32 x 32 | 1024 | 1.17 | 1.24 | 1.33 | 15.0 | 47.7x |

## RQ3 (second half): lookup-table memory type (GPU kernel time, ms, 16 x 16 blocks)

Ratio = kernel time / global-memory kernel time (above 1.00 = slower than global).

| Terrain | Octaves | World | Global | Constant | Shared | Constant ratio | Shared ratio |
|---|---:|---|---:|---:|---:|---:|---:|
| plains | 2 | 16 x 16 | 0.0039 | 0.0036 | 0.0041 | 0.92 | 1.04 |
| plains | 2 | 32 x 32 | 0.0038 | 0.0036 | 0.0041 | 0.95 | 1.07 |
| plains | 2 | 48 x 48 | 0.0041 | 0.0037 | 0.0041 | 0.90 | 1.00 |
| plains | 2 | 64 x 64 | 0.0041 | 0.0041 | 0.0041 | 1.00 | 1.01 |
| plains | 2 | 256 x 256 | 0.0069 | 0.0076 | 0.0082 | 1.10 | 1.20 |
| plains | 2 | 1024 x 1024 | 0.0658 | 0.0655 | 0.0821 | 1.00 | 1.25 |
| plains | 2 | 4096 x 4096 | 0.97 | 0.97 | 1.23 | 1.00 | 1.27 |
| hilly | 2 | 16 x 16 | 0.0037 | 0.0039 | 0.0040 | 1.03 | 1.07 |
| hilly | 2 | 32 x 32 | 0.0038 | 0.0041 | 0.0040 | 1.08 | 1.06 |
| hilly | 2 | 48 x 48 | 0.0038 | 0.0036 | 0.0041 | 0.95 | 1.07 |
| hilly | 2 | 64 x 64 | 0.0041 | 0.0040 | 0.0041 | 0.97 | 1.01 |
| hilly | 2 | 256 x 256 | 0.0073 | 0.0075 | 0.0084 | 1.03 | 1.15 |
| hilly | 2 | 1024 x 1024 | 0.0669 | 0.0670 | 0.0826 | 1.00 | 1.23 |
| hilly | 2 | 4096 x 4096 | 1.00 | 1.00 | 1.25 | 1.00 | 1.25 |
| mountains | 6 | 16 x 16 | 0.0058 | 0.0053 | 0.0055 | 0.90 | 0.93 |
| mountains | 6 | 32 x 32 | 0.0061 | 0.0061 | 0.0058 | 1.00 | 0.95 |
| mountains | 6 | 48 x 48 | 0.0061 | 0.0059 | 0.0060 | 0.96 | 0.98 |
| mountains | 6 | 64 x 64 | 0.0061 | 0.0058 | 0.0061 | 0.95 | 0.99 |
| mountains | 6 | 256 x 256 | 0.0155 | 0.0158 | 0.0164 | 1.02 | 1.06 |
| mountains | 6 | 1024 x 1024 | 0.18 | 0.19 | 0.20 | 1.03 | 1.09 |
| mountains | 6 | 4096 x 4096 | 2.84 | 2.90 | 3.11 | 1.02 | 1.10 |

Octave sweep (hilly, 1024 x 1024):

| Terrain | Octaves | World | Global | Constant | Shared | Constant ratio | Shared ratio |
|---|---:|---|---:|---:|---:|---:|---:|
| hilly | 1 | 1024 x 1024 | 0.0412 | 0.0409 | 0.0564 | 0.99 | 1.37 |
| hilly | 2 | 1024 x 1024 | 0.0669 | 0.0659 | 0.0820 | 0.99 | 1.23 |
| hilly | 4 | 1024 x 1024 | 0.13 | 0.13 | 0.14 | 1.01 | 1.12 |
| hilly | 6 | 1024 x 1024 | 0.21 | 0.25 | 0.22 | 1.20 | 1.07 |
| hilly | 8 | 1024 x 1024 | 0.33 | 0.71 | 0.34 | 2.17 | 1.05 |

## GPU statistics: atomics vs. shared-memory reduction (hilly, ms)

Lowest, highest and total height, clamped columns, steepest step and sum of steps. GPU total = reset the result + kernel + copy the result (40 bytes) back. CPU path = copy all heights back + computeStats on 1 core.

| World | Atomics kernel | Reduction kernel | Reduction faster by | Atomics total | Reduction total | Copy back + CPU | Reduction vs copy + CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16 x 16 | 0.0035 | 0.0042 | 0.9x | 0.0526 | 0.0533 | 0.0252 | 0.5x |
| 32 x 32 | 0.0042 | 0.0041 | 1.0x | 0.0874 | 0.0874 | 0.0384 | 0.4x |
| 48 x 48 | 0.0058 | 0.0042 | 1.4x | 0.0526 | 0.0544 | 0.0320 | 0.6x |
| 64 x 64 | 0.0077 | 0.0042 | 1.9x | 0.0569 | 0.0540 | 0.0379 | 0.7x |
| 256 x 256 | 0.0786 | 0.0101 | 7.8x | 0.12 | 0.0568 | 0.29 | 5.2x |
| 1024 x 1024 | 1.21 | 0.11 | 11.2x | 1.34 | 0.16 | 4.02 | 26.0x |
| 4096 x 4096 | 19.2 | 1.59 | 12.1x | 19.3 | 1.73 | 64.9 | 37.5x |

## Correctness: CPU vs. GPU on the edge-case sizes

**486 of 486 cases passed.** Each size is run with 2 seeds, 3 origins and 3 terrain types. "Idle threads" were launched but had no column, so the bounds check stopped them.

| World | Grid of blocks | Threads launched | Idle threads | Cases | Passed | Largest height difference | Columns that differ |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 x 1 | 1 x 1 | 256 | 255 | 54 | 54 | 0 | 0 |
| 3 x 3 | 1 x 1 | 256 | 247 | 54 | 54 | 0 | 0 |
| 2 x 100 | 1 x 7 | 1,792 | 1,592 | 54 | 54 | 0 | 0 |
| 100 x 2 | 7 x 1 | 1,792 | 1,592 | 54 | 54 | 0 | 0 |
| 15 x 17 | 1 x 2 | 512 | 257 | 54 | 54 | 0 | 0 |
| 17 x 5 | 2 x 1 | 512 | 427 | 54 | 54 | 0 | 0 |
| 255 x 257 | 16 x 17 | 69,632 | 4,097 | 54 | 54 | 0 | 0 |
| 1001 x 777 | 63 x 49 | 790,272 | 12,495 | 54 | 54 | 0 | 0 |
| 4097 x 4097 | 257 x 257 | 16,908,544 | 123,135 | 54 | 54 | 0 | 0 |

Per GPU version:

| GPU version | Cases | Passed | Largest height difference |
|---|---:|---:|---:|
| gpu_global (global memory) | 162 | 162 | 0 |
| gpu_constant (constant memory) | 162 | 162 | 0 |
| gpu_shared (shared memory) | 162 | 162 | 0 |

## Correctness: GPU statistics vs. CPU computeStats

**324 of 324 cases passed.** Lowest, highest, sum, steepest step, sum of steps and clamped count must be exactly equal to the CPU.

| World | Blocks (256 threads) | Idle threads | Atomics passed | Reduction passed |
|---|---:|---:|---:|---:|
| 1 x 1 | 1 | 255 | 18 / 18 | 18 / 18 |
| 3 x 3 | 1 | 247 | 18 / 18 | 18 / 18 |
| 2 x 100 | 1 | 56 | 18 / 18 | 18 / 18 |
| 100 x 2 | 1 | 56 | 18 / 18 | 18 / 18 |
| 15 x 17 | 1 | 1 | 18 / 18 | 18 / 18 |
| 17 x 5 | 1 | 171 | 18 / 18 | 18 / 18 |
| 255 x 257 | 256 | 1 | 18 / 18 | 18 / 18 |
| 1001 x 777 | 3,039 | 207 | 18 / 18 | 18 / 18 |
| 4097 x 4097 | 65,569 | 255 | 18 / 18 | 18 / 18 |

## Terrain stats (1024 x 1024, main seed)

| Type | Octaves | Made by | Matches CPU | Lowest | Highest | Average | Steepest step | Limit | Smooth | Clamped columns |
|---|---:|---|---|---:|---:|---:|---:|---:|---|---:|
| plains | 2 | gpu_global | yes | 54 | 73 | 63.10 | 1 | 2 | pass | 0 |
| hilly | 2 | gpu_global | yes | 40 | 102 | 71.34 | 2 | 4 | pass | 0 |
| mountains | 6 | gpu_global | yes | 93 | 188 | 148.29 | 3 | 8 | pass | 0 |

