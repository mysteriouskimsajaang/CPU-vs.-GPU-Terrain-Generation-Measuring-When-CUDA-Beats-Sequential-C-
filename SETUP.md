# How to build and run (Windows, Visual Studio + CUDA)

## Files

| File | What it is |
|---|---|
| `src/terrain.h` | The terrain math (lookup table, Perlin noise, octaves, height). Shared by the CPU and GPU. |
| `src/main.cu` | CPU versions (1 core and all cores), three GPU versions (lookup table in global, constant or shared memory), GPU statistics (atomics and shared-memory reduction), correctness tests, timing, CSV and picture output |
| `viewer/plots.py` | Makes the graphs and `results/summary.md` from the CSV files |
| `viewer/viewer.py` | Rotatable 3D viewer for the saved heights |
| `results/` | Everything the program and `plots.py` produce. This folder is committed so the whole group can read it. |

## One-time setup

Install in this order: **Visual Studio** (with "Desktop development with C++"), then the **CUDA Toolkit**.

1. Visual Studio → **Create a new project** → search "CUDA" → **CUDA 13.x Runtime** → name it `TerrainGen`.
2. In **Solution Explorer**, delete the sample `kernel.cu`. Then right-click the project → **Add → Existing Item** → pick `src/main.cu` and `src/terrain.h`.
3. In the toolbar, set **Release** and **x64**.
4. Right-click the project → **Properties** (with Configuration: Release, Platform: x64):
   - **CUDA C/C++ → Device → Code Generation**: `compute_75,sm_75` (GTX 1660 Super)
   - **CUDA C/C++ → Command Line → Additional Options**: `--fmad=false`
     (keeps the GPU's rounding the same as the CPU's; required by our proposal)
   - **CUDA C/C++ → Host → Additional Compiler Options**: `/openmp`
     (turns on the all-cores CPU version)
5. Press **Ctrl+F5** to build and run.

## Running

With no arguments it runs everything (about 10 minutes; close other programs first so the timings are clean).
To run one part only, set **Properties → Debugging → Command Arguments** to one of these:

| Argument | What it does | Research question |
|---|---|---|
| `maps` | Heightmaps and terrain stats for the three terrain types | |
| `test` | CPU vs. GPU correctness on every edge-case size, for all three GPU versions and both GPU statistics versions | |
| `bench` | Timing on the seven world sizes, all three terrain types | RQ1, RQ4 |
| `octaves` | Timing with 1, 2, 4, 6 and 8 octaves (hilly, 1024 × 1024) | RQ2 |
| `blocks` | Timing with 64, 256, 512 and 1024 threads per block (hilly) | RQ3 |
| `stats` | Timing of the GPU statistics: atomics vs. shared-memory reduction vs. copying back + CPU (hilly) | |

`bench`, `octaves` and `blocks` time every GPU version: `gpu_global`, `gpu_constant` and `gpu_shared` (RQ3, memory type).

Then make the graphs:

```
py -m pip install numpy matplotlib
py viewer\plots.py
```

## What ends up in `results/`

| File | What it holds |
|---|---|
| `environment.txt` | CPU, GPU, CUDA and compiler versions, settings, and a check that `--fmad=false` is working |
| `log_<mode>.txt` | A copy of everything the program printed |
| `stats.csv` | Lowest, highest and average height and smoothness of each terrain type |
| `correctness.csv` | One row per test case: CPU vs. GPU difference, repeat check, overrun check, smoothness |
| `correctness_summary.csv` | One row per world size: threads launched, idle threads, cases passed |
| `correctness_stats.csv` | One row per stats test case: CPU and GPU lowest, highest, sum, steepest step, sum of steps, clamped count, for both stats versions |
| `benchmark_sizes.csv`, `benchmark_octaves.csv`, `benchmark_blocks.csv` | Median, average, minimum and standard deviation of each version, the copy-in / kernel / copy-back split, and the speedups |
| `benchmark_stats.csv` | GPU statistics: kernel and total time of the atomics and reduction versions, the CPU `computeStats` time and the time to copy the heights back |
| `raw_sizes.csv`, `raw_octaves.csv`, `raw_blocks.csv` | Every single timed run |
| `<type>_1024x1024.bin` and `.bmp` | Heights for the 3D viewer and a grayscale picture |
| `plots/*.png` | The graphs and PNG heightmaps (from `plots.py`): `time_vs_size`, `speedup_vs_size`, `gpu_time_breakdown` (RQ1, RQ4), `octaves` (RQ2), `blocks` and `memory` (RQ3), `stats` (GPU statistics), `heightmaps` |
| `summary.md` | All the main numbers as Markdown tables, ready to paste into the README (from `plots.py`) |

### Reading the timing columns

- `median_ms` for a GPU row is the **total**: copy table in + kernel + copy heights back.
- `h2d_median_ms` = copying the 512-byte table to the GPU. `d2h_median_ms` = copying all the heights back.
- `transfer_pct` = share of the GPU total spent copying.
- `speedup_vs_1core_total` and `speedup_vs_allcores_total` = CPU median / GPU total median. The `_kernel` versions leave the copies out.
- `version` = `cpu_1core`, `cpu_all_cores`, or the GPU version (`gpu_global`, `gpu_constant`, `gpu_shared`). They differ only in where the 512-byte lookup table is kept; the copies are the same.
- In `benchmark_stats.csv`: `total_median_ms` = reset the result + stats kernel + copy the 40-byte result back. `speedup_vs_copy_plus_cpu` = (copy all heights back + CPU `computeStats`) / GPU stats total.

## Sharing results with the group

After a run, commit the results folder so groupmates can see it on GitHub:

```
git add results src viewer SETUP.md .gitignore
git commit -m "Final results"
git push
```

## 3D viewer

```
py -m pip install numpy pyvista matplotlib
py viewer\viewer.py results\hilly_1024x1024.bin
```

Drag to rotate, scroll to zoom. Blue is low, red is high.

The viewer shows true scale (1 block wide = 1 block tall). To exaggerate the heights, raise `zscale` in `viewer/viewer.py` (for example `zscale=4`).

## GPU versions in `src/main.cu`

| Version | Kernel | Where the lookup table is read from |
|---|---|---|
| `gpu_global` | `terrainKernelGlobal` | global memory (the baseline) |
| `gpu_constant` | `terrainKernelConstant` | constant memory (`c_perm`, filled with `cudaMemcpyToSymbol`) |
| `gpu_shared` | `terrainKernelShared` | shared memory (each block copies it in, then `__syncthreads()`, then the bounds check) |

GPU statistics (run on the heights already on the GPU): `statsKernelAtomic` (one atomic per column) and `statsKernelReduce` (shared-memory reduction per block, then one atomic per block).

To add another GPU version: add a name to `GpuVariant` and `variantName()`, write the kernel, add one `case` in `launchTerrain()` (and in `uploadPerm()` if the table goes somewhere new), and add the name to `TEST_VARIANTS` and `BENCH_VARIANTS`. The tests, timing, CSV files and graphs pick it up automatically.

## If something goes wrong

- **"CUDA 13.x Runtime" template missing**: CUDA was installed before Visual Studio. Re-run the CUDA installer.
- **"OpenMP : OFF" in `environment.txt`**: the `/openmp` option in step 4 is missing.
- **"GPU a\*b+c merging : ON"** in `environment.txt`: the `--fmad=false` option in step 4 is missing.
- **"Build : DEBUG"** in `environment.txt`: switch the toolbar to Release and rebuild.
- Anything else: copy the full error from the **Output** window and send it.
