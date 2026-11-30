# Results summary

Made by `viewer/plots.py` from the CSV files in this folder. Times are medians in milliseconds.

## Environment

```text
=== Environment ===
Run started        : 2026-11-30 13:40:05 (mode: all)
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
GPU one-time setup : 410.09 ms (start-up + cudaMalloc, not part of any timing)
CPU a*b+c merging  : off
Math               : 32-bit float on CPU and GPU, same functions (terrain.h)
Seeds              : 3762183612631 (main), 42 (second test seed)
Timing             : 1 warm-up run (thrown away) + 30 timed runs per case
Baseline block     : 16 x 16 (256 threads per block)
Speedup            : CPU median time / GPU median time
GPU total time     : copy table in + kernel + copy heights back
```

## RQ1: world size (time in ms, speedup = CPU time / GPU total time)

**plains** (2 octaves)

| World | CPU 1 core | CPU all cores | GPU kernel | GPU total | vs 1 core | vs all cores | Faster |
|---|---:|---:|---:|---:|---:|---:|---|
| 16 x 16 | 0.0103 | 0.0057 | 0.0038 | 0.0540 | 0.2x | 0.1x | CPU |
| 32 x 32 | 0.0406 | 0.0161 | 0.0039 | 0.0684 | 0.6x | 0.2x | CPU |
| 48 x 48 | 0.0915 | 0.0498 | 0.0038 | 0.0553 | 1.7x | 0.9x | GPU vs 1 core only |
| 64 x 64 | 0.16 | 0.0568 | 0.0037 | 0.0584 | 2.8x | 1.0x | GPU vs 1 core only |
| 256 x 256 | 2.66 | 0.47 | 0.0071 | 0.13 | 21.0x | 3.7x | GPU |
| 1024 x 1024 | 42.5 | 10.5 | 0.0656 | 0.91 | 46.9x | 11.6x | GPU |
| 4096 x 4096 | 718 | 168 | 0.97 | 14.4 | 49.7x | 11.6x | GPU |

**hilly** (4 octaves)

| World | CPU 1 core | CPU all cores | GPU kernel | GPU total | vs 1 core | vs all cores | Faster |
|---|---:|---:|---:|---:|---:|---:|---|
| 16 x 16 | 0.0204 | 0.0046 | 0.0049 | 0.0547 | 0.4x | 0.1x | CPU |
| 32 x 32 | 0.0769 | 0.0157 | 0.0049 | 0.0542 | 1.4x | 0.3x | GPU vs 1 core only |
| 48 x 48 | 0.18 | 0.0450 | 0.0049 | 0.0546 | 3.3x | 0.8x | GPU vs 1 core only |
| 64 x 64 | 0.31 | 0.0814 | 0.0049 | 0.0573 | 5.4x | 1.4x | GPU |
| 256 x 256 | 5.03 | 1.41 | 0.0112 | 0.13 | 38.5x | 10.8x | GPU |
| 1024 x 1024 | 83.1 | 23.1 | 0.12 | 1.02 | 81.6x | 22.7x | GPU |
| 4096 x 4096 | 1394 | 351 | 1.87 | 15.5 | 90.2x | 22.7x | GPU |

**mountains** (6 octaves)

| World | CPU 1 core | CPU all cores | GPU kernel | GPU total | vs 1 core | vs all cores | Faster |
|---|---:|---:|---:|---:|---:|---:|---|
| 16 x 16 | 0.0282 | 0.0111 | 0.0057 | 0.0540 | 0.5x | 0.2x | CPU |
| 32 x 32 | 0.12 | 0.0234 | 0.0061 | 0.0568 | 2.1x | 0.4x | GPU vs 1 core only |
| 48 x 48 | 0.27 | 0.0751 | 0.0061 | 0.0577 | 4.7x | 1.3x | GPU |
| 64 x 64 | 0.49 | 0.13 | 0.0061 | 0.0578 | 8.5x | 2.3x | GPU |
| 256 x 256 | 7.83 | 2.16 | 0.0152 | 0.15 | 52.2x | 14.4x | GPU |
| 1024 x 1024 | 130 | 36.7 | 0.18 | 1.12 | 115.4x | 32.7x | GPU |
| 4096 x 4096 | 2175 | 549 | 2.83 | 16.3 | 133.1x | 33.6x | GPU |

## RQ4: cost of copying data (GPU, ms)

**plains**

| World | Bytes copied back | Copy table in | Kernel | Copy heights back | Total | Copying share |
|---|---:|---:|---:|---:|---:|---:|
| 16 x 16 | 1,024 | 0.0265 | 0.0038 | 0.0244 | 0.0540 | 93.6% |
| 32 x 32 | 4,096 | 0.0345 | 0.0039 | 0.0277 | 0.0684 | 94.0% |
| 48 x 48 | 9,216 | 0.0268 | 0.0038 | 0.0246 | 0.0553 | 92.9% |
| 64 x 64 | 16,384 | 0.0263 | 0.0037 | 0.0285 | 0.0584 | 94.0% |
| 256 x 256 | 262,144 | 0.0275 | 0.0071 | 0.0926 | 0.13 | 94.9% |
| 1024 x 1024 | 4,194,304 | 0.0292 | 0.0656 | 0.81 | 0.91 | 92.8% |
| 4096 x 4096 | 67,108,864 | 0.0441 | 0.97 | 13.4 | 14.4 | 93.3% |

**hilly**

| World | Bytes copied back | Copy table in | Kernel | Copy heights back | Total | Copying share |
|---|---:|---:|---:|---:|---:|---:|
| 16 x 16 | 1,024 | 0.0266 | 0.0049 | 0.0231 | 0.0547 | 90.9% |
| 32 x 32 | 4,096 | 0.0261 | 0.0049 | 0.0223 | 0.0542 | 90.1% |
| 48 x 48 | 9,216 | 0.0264 | 0.0049 | 0.0236 | 0.0546 | 91.2% |
| 64 x 64 | 16,384 | 0.0260 | 0.0049 | 0.0266 | 0.0573 | 91.7% |
| 256 x 256 | 262,144 | 0.0277 | 0.0112 | 0.0917 | 0.13 | 91.6% |
| 1024 x 1024 | 4,194,304 | 0.0303 | 0.12 | 0.85 | 1.02 | 88.0% |
| 4096 x 4096 | 67,108,864 | 0.0398 | 1.87 | 13.5 | 15.5 | 87.8% |

**mountains**

| World | Bytes copied back | Copy table in | Kernel | Copy heights back | Total | Copying share |
|---|---:|---:|---:|---:|---:|---:|
| 16 x 16 | 1,024 | 0.0261 | 0.0057 | 0.0225 | 0.0540 | 90.1% |
| 32 x 32 | 4,096 | 0.0261 | 0.0061 | 0.0246 | 0.0568 | 89.2% |
| 48 x 48 | 9,216 | 0.0262 | 0.0061 | 0.0259 | 0.0577 | 90.0% |
| 64 x 64 | 16,384 | 0.0263 | 0.0061 | 0.0253 | 0.0578 | 89.3% |
| 256 x 256 | 262,144 | 0.0279 | 0.0152 | 0.11 | 0.15 | 89.9% |
| 1024 x 1024 | 4,194,304 | 0.0550 | 0.18 | 0.89 | 1.12 | 83.6% |
| 4096 x 4096 | 67,108,864 | 0.0421 | 2.83 | 13.5 | 16.3 | 82.6% |

## RQ2: octaves (hilly, 1024 x 1024, ms)

| Octaves | CPU 1 core | CPU all cores | GPU kernel | GPU total | vs 1 core | vs all cores | Copying share |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 26.1 | 4.85 | 0.0409 | 0.98 | 26.6x | 4.9x | 95.8% |
| 2 | 43.8 | 11.0 | 0.0657 | 1.01 | 43.6x | 10.9x | 93.4% |
| 4 | 83.1 | 23.1 | 0.12 | 1.04 | 79.6x | 22.2x | 88.3% |
| 6 | 147 | 37.9 | 0.20 | 1.13 | 130.5x | 33.7x | 82.4% |
| 8 | 253 | 51.7 | 0.31 | 1.16 | 218.3x | 44.7x | 73.0% |

## RQ3 (first half): threads per block (hilly, GPU, ms)

| World | Block | Threads per block | Kernel | Total | vs 1 core (total) |
|---|---|---:|---:|---:|---:|
| 1024 x 1024 | 8 x 8 | 64 | 0.12 | 1.04 | 79.9x |
| 1024 x 1024 | 16 x 16 | 256 | 0.12 | 0.99 | 84.0x |
| 1024 x 1024 | 32 x 16 | 512 | 0.13 | 1.09 | 76.1x |
| 1024 x 1024 | 32 x 32 | 1024 | 0.14 | 1.13 | 73.7x |
| 4096 x 4096 | 8 x 8 | 64 | 1.83 | 16.9 | 82.3x |
| 4096 x 4096 | 16 x 16 | 256 | 1.89 | 17.2 | 81.2x |
| 4096 x 4096 | 32 x 16 | 512 | 2.03 | 16.6 | 83.8x |
| 4096 x 4096 | 32 x 32 | 1024 | 2.14 | 16.7 | 83.7x |

## Correctness: CPU vs. GPU on the edge-case sizes

**162 of 162 cases passed.** Each size is run with 2 seeds, 3 origins and 3 terrain types. "Idle threads" were launched but had no column, so the bounds check stopped them.

| World | Grid of blocks | Threads launched | Idle threads | Cases | Passed | Largest height difference | Columns that differ |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 x 1 | 1 x 1 | 256 | 255 | 18 | 18 | 0 | 0 |
| 3 x 3 | 1 x 1 | 256 | 247 | 18 | 18 | 0 | 0 |
| 2 x 100 | 1 x 7 | 1,792 | 1,592 | 18 | 18 | 0 | 0 |
| 100 x 2 | 7 x 1 | 1,792 | 1,592 | 18 | 18 | 0 | 0 |
| 15 x 17 | 1 x 2 | 512 | 257 | 18 | 18 | 0 | 0 |
| 17 x 5 | 2 x 1 | 512 | 427 | 18 | 18 | 0 | 0 |
| 255 x 257 | 16 x 17 | 69,632 | 4,097 | 18 | 18 | 0 | 0 |
| 1001 x 777 | 63 x 49 | 790,272 | 12,495 | 18 | 18 | 0 | 0 |
| 4097 x 4097 | 257 x 257 | 16,908,544 | 123,135 | 18 | 18 | 0 | 0 |

## Terrain stats (1024 x 1024, main seed)

| Type | Octaves | Made by | Matches CPU | Lowest | Highest | Average | Steepest step | Limit | Smooth | Clamped columns |
|---|---:|---|---|---:|---:|---:|---:|---:|---|---:|
| plains | 2 | gpu_global | yes | 59 | 68 | 63.18 | 1 | 2 | pass | 0 |
| hilly | 4 | gpu_global | yes | 59 | 84 | 71.29 | 1 | 4 | pass | 0 |
| mountains | 6 | gpu_global | yes | 93 | 188 | 148.29 | 3 | 8 | pass | 0 |

