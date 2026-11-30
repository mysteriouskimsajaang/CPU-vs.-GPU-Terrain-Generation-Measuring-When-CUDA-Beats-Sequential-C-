# CPU vs. GPU Terrain Generation: Measuring When CUDA Beats Sequential C++

**CEPARCO Integrating Project**

**Group members:** Matthew Fabregas, Kane Ibanez, Bowen Li, Jat Teoxon

This README has three parts, newest first:

- [Final report (Milestone #3)](#final-report-milestone-3-week-13): the finished project and all final results
- [Mid-project update (Milestone #2)](#mid-project-update-milestone-2-week-10): what was built and measured at the mid-milestone
- [Original proposal (Revised Milestone #1)](#original-proposal-revised-milestone-1): our approved plan

How to build and run the program: [`SETUP.md`](SETUP.md)

---

# Final report (Milestone #3, Week 13)

**Demo video:** *(link to be added)*

## 1. Introduction

The main idea of our project is to compare terrain generation on the CPU vs. the GPU. Imagine an x-y-z space: x and z are the coordinates you see when looking top-down, while y is the height. Our code finds the y value (the ground height) of every (x, z) column, following a set of rules for each terrain type: plains, hilly and mountains.

Our main inspiration is Minecraft, including its seed system: the same seed always generates the same world. We also noticed that Minecraft generates its terrain on the CPU, and uses the GPU mostly for drawing the world on screen. Our assumption was that the CPU is the better choice for this kind of computation. However, a GPU has over a thousand cores (our GTX 1660 SUPER has 1408), so we wanted to find out whether it can generate terrain too, and when it beats the CPU.

Terrain generation should suit a GPU well, because each column's height depends only on the seed and its own (x, z) position. No column needs another column's result, so every column can be computed at the same time, with one GPU thread per column. We compare five versions that produce exactly the same terrain: a sequential C++ version on 1 CPU core, the same code on all 6 CPU cores, and three CUDA versions that keep the noise lookup table in different GPU memory types. We measure how their speed changes with world size, terrain detail and GPU settings, and how much of the GPU's time is spent just copying data.

## 2. Research Questions

We have four research questions so that we have evidence for the comparison between the CPU and the GPU. Under each, we added a short summary of our findings; more detailed explanations can be found in the Methodology and Results sections.

### A. RQ1: At what world size does the GPU start to win?

- The GPU beats 1 CPU core from 32 x 32 (mountains) and 48 x 48 (plains, hilly).
- The GPU beats 6 CPU cores from 64 x 64 (mountains) and 256 x 256 (plains, hilly).
- At 4096 x 4096, it is up to 127x faster than 1 core (mountains).

### B. RQ2: How does the speedup change with more octaves (more work per column) and with the terrain type?

- More octaves give the GPU a bigger advantage: 28.8x at 1 octave and 198.0x at 8 octaves, against 1 CPU core (hilly, 1024 x 1024, copies included).
- Mountains (6 octaves and ridged noise) get the biggest speedups of the three terrain types

### C. RQ3: Does the number of threads per block matter, and does it matter where the lookup table is kept (global, constant or shared memory)?

- 64 to 256 threads per block is fastest; 1024 threads per block is about 17% slower.
- Global memory is the best location for our lookup table.
- Constant memory is equal to global at low octaves, but 2.17× slower at 8 octaves.
- Shared memory is about 25% slower (plains and hilly, 4096 × 4096).

### D. RQ4: How much of the GPU's time is spent just copying data?

- Copying is 83% to 96% of the GPU's total time. For example, computing the heights of a 4096 × 4096 world takes 1.00ms, but copying them back to the CPU takes 13.62ms.

## 3. Design Methodology

This section explains the design decisions we made and the parameters we chose. In short, the program takes a seed, a world size, an origin and a terrain type as input. It turns the seed into a lookup table, computes each column's height with Perlin noise and octaves, and outputs the height map, its statistics and the timings.

### A. Why terrain generation suits a GPU

Terrain generation is a good fit for a GPU for four reasons:

- Independent work: no column needs another column's height, so no thread ever waits for another, and every column can get its own GPU thread.
- The same instructions for every column: every thread runs the same code, which suits the GPU's warps of 32 threads that execute one instruction together.
- A lot of math per byte: each column does dozens of arithmetic steps and lookup-table reads, but writes only 4 bytes (one integer height).
- Tiny input: the GPU only needs the 512-byte lookup table and a few numbers (world size, origin and terrain settings).

The one weak point is the output. Every column's 4-byte height has to be copied back to the CPU over PCIe, which is 64 MB for a 4096 × 4096 world. RQ4 measures how much this costs.

### B. Terrain types

The base heights are based on Minecraft (its sea level is at Y63), and we tuned the other settings by hand until the terrain looked convincing. Plains have only small height differences, like rolling grassland. Hilly is based on the Chocolate Hills, so the terrain is smoother and the rounded mounds are more prominent. Mountains use ridged noise, which turns the smooth noise into sharp peaks that form ridges and mountain ranges. To tune the settings, we generated test maps, checked them at true scale in the 3D viewer, then lowered hilly from 4 octaves to 2 and doubled its amplitude from 24 to 52, so it looks more like the Chocolate Hills.

| Type | Base | Amplitude | Base Frequency | Octaves | Ridged | Height range | Average height |
|---|---|---|---|---|---|---|---|
| plains | 64 | 16 | 0.005 | 2 | No | Y54 to Y73 | 63.10 |
| hilly | 72 | 52 | 0.010 | 2 | No | Y40 to Y102 | 71.34 |
| mountains | 100 | 90 | 0.004 | 6 | Yes | Y93 to Y188 | 148.29 |

The Base is the average height, Amplitude is how far the terrain may rise or fall from it, Base Frequency sets how wide the hills are (smaller = wider), Octaves is the number of noise layers added together, and Ridged means the noise is turned into sharp ridges.

The terrain is not as tall as Base ± Amplitude would allow, because the octaves partly cancel each other out, so the octave sum (fBm) rarely reaches -1 or 1. The heights also stay well inside Minecraft's world limits of Y-64 to Y319, so no column is ever clamped.

We also check that the terrain is smooth enough. For every column, the step is the larger height difference to its right neighbour and to the neighbour below it. The steepest step on the whole map (dmax) must stay within a limit for each terrain type: 2 blocks for plains, 4 for hilly and 8 for mountains. The final maps' steepest steps are 1, 2 and 3 blocks, so all three pass.

<p align="center">
  <img src="results/figures/plains_1024x1024.png" width="32%" alt="Plains">
  <img src="results/figures/hilly_1024x1024.png" width="32%" alt="Hilly">
  <img src="results/figures/mountains_1024x1024.png" width="32%" alt="Mountains">
</p>

*The three final terrain types in our 3D viewer: plains, hilly and mountains (true scale).*

### C. How the work is split on the GPU

Since every column is independent, we give each column its own GPU thread. Imagine the world as a grid seen from above: one small square is one column, and one column is one thread. The function that every thread runs is called a kernel. In our kernel there is no loop over the world like in the CPU version; each thread computes only its own column and then stops.

The GPU does not manage threads one by one. It groups them into blocks, and all the blocks of one launch together make up the grid. We use blocks of 16 x 16 = 256 threads, so each block covers a 16 x 16 patch of the world, and the grid has as many blocks as it takes to cover the whole world. We picked this block size because it matches Minecraft’s chunk size, which is also 16 x 16 columns.

Each thread finds its column from two numbers CUDA gives it: which block it is in (blockIdx) and where it is inside that block (threadIdx). For example, thread (5, 3) of block (2, 1) computes the column at x = 2 x 16 + 5 = 37 and z = 1 x 16 + 3 = 19. This is the main part of our GPU code:

```cpp
__global__ void terrainKernelGlobal(int* out, int W, int H, int x0, int z0,
                                    TerrainParams p, const uint8_t* perm) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;   // my column's x
    int z = blockIdx.y * blockDim.y + threadIdx.y;   // my column's z
    if (x < W && z < H)                              // bounds check
        out[(size_t)z * W + x] = heightAt(x0, z0, x, z, p, perm);
}
```

The number of blocks is rounded up, so the whole world is always covered: (W + 15) / 16 blocks across and (H + 15) / 16 blocks down. When the world size is not a multiple of 16, the blocks at the edge stick out past the world. For example, a 40 x 20 world needs 3 x 2 = 6 blocks, which is 1,536 threads for only 800 columns. That is why every thread first checks if (x < W && z < H): threads outside the world do nothing. Without this check, they would write past the end of the height array and corrupt memory. In our biggest test world, 4097 x 4097, 123,135 of the 16.9 million launched threads are idle because of this, and our tests check that every column is still correct.

![](results/figures/grid_blocks.png)

Figure: How threads map to columns, and why some threads are idle

We chose 16 x 16 = 256 threads per block as our baseline. The GPU runs threads in groups of 32 called warps, so 256 threads is exactly 8 full warps, and each of the GTX 1660 SUPER's 22 streaming multiprocessors can hold 4 of these blocks at the same time. For RQ3, we also tested 64, 512 and 1024 threads per block.

### D. The CPU and GPU versions

To make the comparison fair, all five versions compute exactly the same heights with the same terrain code (terrain.h). The function that computes one column's height, heightAt(), is marked __host__ __device__, which tells the compiler to build it for both the CPU and the GPU. So the CPU and the GPU can run the same math, just in a different way.

We have two CPU versions:

- CPU, 1 core (sequential): a normal double for loop that goes through every column one by one. This is our baseline. Minecraft also runs most of its game logic on one main thread, because the world is updated in “ticks” and those updates have to happen in a fixed order, so splitting them across cores can cause timing problems. Newer versions do spread some of the chunk work across other threads, though.
- CPU, all 6 cores (parallel on the CPU): the same loop, but with one extra line on top, #pragma omp parallel for. This line comes from OpenMP, a feature built into the C++ compiler that splits a loop between the CPU cores for us. Basically, it cuts the rows of the world into 6 parts, and each of the 6 cores of our i5-8400 works on its own part at the same time:

```cpp
#pragma omp parallel for                // split the rows between the cores
for (int z = 0; z < H; z++)             // each core gets about H / 6 rows
    for (int x = 0; x < W; x++)
        out[(size_t)z * W + x] = heightAt(x0, z0, x, z, p, perm);
```

It ends up about 4 times faster than 1 core, not 6, mostly because the 6 cores share the same memory and caches, and the CPU runs at a slightly lower clock speed when all cores are busy.

The three GPU versions all use the one-thread-per-column kernel from part C. The only thing that changes between them is where the 512-byte lookup table (the shuffled table made from the seed) is kept while the kernel runs. Every column reads this table many times, so we wanted to see if a faster type of memory would make the GPU faster (RQ3):

- Global memory (gpu_global): the table stays in the GPU's main memory, the same place as the height array. This is the simplest version and our GPU baseline.
- Constant memory (gpu_constant): the table is stored in constant memory, a small read-only memory with its own cache. This cache is very fast when all 32 threads of a warp read the same entry, because it can send one value to all of them at once. The table is copied there with cudaMemcpyToSymbol instead of cudaMemcpy, and the kernel itself stays the same.
- Shared memory (gpu_shared): shared memory is a small, very fast memory inside each streaming multiprocessor, shared by the threads of one block. At the start of each block, the threads copy the table into it together, and then every thread reads the table from that fast copy.

The shared-memory version needed the most care. All 256 threads of a block help copy the table (2 entries each), then wait at __syncthreads() until the whole table is copied, and only after that do the bounds check. The order matters: if a thread outside the world stopped before __syncthreads(), the other threads in its block would wait for it forever and the program could hang. Its part of the table would also never be copied. This is the main part of the shared-memory kernel:

```cpp
__shared__ uint8_t s_perm[512];                    // one copy per block
int tid = threadIdx.y * blockDim.x + threadIdx.x;  // my number, 0 to 255
int nThreads = blockDim.x * blockDim.y;            // 256 threads
for (int i = tid; i < 512; i += nThreads)          // 1: everyone copies
    s_perm[i] = perm[i];                           //    a few entries
__syncthreads();                                   // 2: wait for all
// (x and z are computed the same way as in part C)
if (x < W && z < H)                                // 3: bounds check
    out[(size_t)z * W + x] = heightAt(x0, z0, x, z, p, s_perm);
```

We compare how fast the three GPU versions are in the Results section (RQ3).

### E. GPU statistics: atomics and reduction

Besides the heights, we also wanted the GPU to compute statistics of each map: the lowest, highest and average height, how many columns hit the world limits, and the smoothness from part B (the steepest step and the average step). Before, only the CPU did this, after copying the whole map back. Now two GPU kernels do it on the heights that are already on the GPU, so only a small 40-byte result is copied back instead of the whole map (64 MB for a 4096 x 4096 world).

The hard part is that millions of threads have to add their values into the same few numbers. If every thread just did sum = sum + height at the same time, they would all read the old sum and overwrite each other's work, so most of the additions would get lost. This is called a race condition: the threads run in no fixed order, so the result depends on which thread happens to read and write first, and it can be different every time we run it. We tried two ways to fix it:

- Atomics only (statsKernelAtomic): every thread adds its own column straight into the one global result using atomicMin, atomicMax and atomicAdd. An atomic operation does the read, the change and the write as one step that no other thread can interrupt, so nothing gets lost. The downside is that the threads have to take turns, and with 16.8 million threads all updating the same 6 numbers, that is a very long line.
- Shared-memory reduction (statsKernelReduce): each block of 256 threads first combines its own values in shared memory, and then only one thread per block adds the block's result to the global result. At 4096 x 4096, each of the 6 numbers then gets about 65,000 atomic updates instead of 16.8 million.

Inside each block, the reduction works in halving rounds. First, every thread puts its value in shared memory. Then threads 0 to 127 each add the value 128 places after theirs, then threads 0 to 63 add the value 64 places after theirs, and so on. After 8 rounds, thread 0 holds the total of the whole block. After every round, all threads wait at __syncthreads(), so nobody reads a value that is still being changed. The same rounds work for the minimum and the maximum, using min or max instead of +:

```cpp
// only the sum is shown; min, max and the others work the same way
if (i < n) sSum[t] = h[i];             // 1: my column's height ...
else       sSum[t] = 0;                //    ... or 0 if I have no column
__syncthreads();
for (int s = 128; s > 0; s >>= 1) {    // 2: halve: 128, 64, ..., 1
    if (t < s) sSum[t] += sSum[t + s];
    __syncthreads();
}
if (t == 0)                            // 3: one atomic per block
    atomicAdd(&out->hsum, (unsigned long long)sSum[0]);
```

Partial blocks matter here too. In the reduction kernel, threads without a column cannot just stop early like in part C, because every thread has to reach every __syncthreads(), or the block could hang. So they stay and put in a neutral value that cannot change the answer: 0 for the sums, a very high number for the minimum and a very low number for the maximum. The atomics kernel has no __syncthreads(), so there, threads outside the world can simply stop.

The sums use 64-bit numbers, because the total height of a 4097 x 4097 map (16.8 million columns) can go past the 32-bit limit of about 2.1 billion. Also, since all of these values are whole numbers, the order in which the threads add them does not change the result, so the GPU's statistics must be exactly equal to the CPU's. We compare the speed of both versions in the Results section.

### F. From seed to height: how a map is made

Every map starts from one number, the seed. The same seed always gives the same world, just like in Minecraft. To show how it works, we follow our main seed, 3762183612631, all the way to the height of one column: (x = 123, z = 45) on the hilly map. Every number below comes from our actual program.

**Step 1: Seed → lookup table.** The seed starts a pseudo-random number generator (std::mt19937_64). It gives a long list of random-looking numbers, but the list is always the same for the same seed. We start with the numbers 0 to 255 in order and shuffle them with a Fisher-Yates shuffle: going from the end of the list (i = 255) down to i = 1, we take the next random number, divide it by i + 1, and the remainder j tells us which number swaps places with the one at position i. These are the first three swaps for our seed:

| Step | Random number from mt19937_64 | Remainder after dividing by i + 1 (= j) | Swap |
|---|---|---|---|
| i = 255 | 16472071124929696426 | 170 | positions 255 ↔ 170 |
| i = 254 | 12266438717525094793 | 43 | positions 254 ↔ 43 |
| i = 253 | 2185540709151824273 | 251 | positions 253 ↔ 251 |

…and so on, 255 swaps in total. The finished table starts with 220, 137, 182, 51, 230, 66, 79, 63, 59, 33, and so on. We store it twice in a row (512 entries), so a lookup like perm[255 + 1] never goes past the end of the table. This is done only once, on the CPU, and the same table is copied to the GPU.

**Step 2: Lookup table → noise (Perlin noise).** Imagine a grid laid over the world, with grid lines every 1 / frequency columns, which is every 100 columns for hilly's first octave. Our column is at x = 123 × 0.010 = 1.23 and z = 45 × 0.010 = 0.45 in grid units, so it is inside grid square (1, 0), 0.23 of the way across and 0.45 of the way down.

Each of the square's 4 corners gets a random-looking direction from the table. For the corner (1, 0), the lookup is perm[perm[1] + 0] = perm[137] = 211, and the last 3 bits of 211 (211 & 7 = 3) pick one of 8 directions. The other three corners give 30, 50 and 8. Each corner then pushes the value up or down depending on where our column is compared to that corner's direction, which gives −0.45, −1.22, −0.55 and −0.77.

These four values are blended together with the fade curve, which makes the noise smooth instead of jagged: 0.23 across becomes 0.084, and 0.45 down becomes 0.407. Blending across gives −0.514 along the top edge and −0.568 along the bottom edge, and blending those two down gives the first octave's value: −0.536. Because neighbouring columns are in the same grid square with almost the same position, they get almost the same value, so there are no sudden jumps.

**Step 3: Noise → octaves.** Hilly uses 2 octaves. The second octave doubles the frequency (0.020, so the grid squares are only 50 columns wide) and halves the weight (0.5). Every octave is also shifted by a fixed amount (17.37 and 31.91 grid units per octave), so the layers do not line up on the same grid corners:

| Octave | Frequency | Weight | Position in grid units (x, z) | Grid square | Noise value |
|---|---|---|---|---|---|
| 1 | 0.010 | 1 | (1.23, 0.45) | (1, 0) | −0.536 |
| 2 | 0.020 | 0.5 | (19.83, 32.81) | (19, 32) | −0.097 |

Adding them up gives −0.536 + 0.5 × (−0.097) = −0.585, and dividing by the total weight (1 + 0.5 = 1.5) gives −0.390, so the result always stays between −1 and 1. For mountains, each octave's value is first flipped with 1 − 2 × |value| before it is added, which turns the round bumps into sharp ridges.

**Step 4: Octaves → height.** Finally, height = floor(Base + Amplitude × noise) = floor(72 + 52 × (−0.390)) = floor(51.73) = 51, using hilly's settings from part B. The height is also kept between Y−64 and Y319, but 51 is well inside. So column (123, 45) is at Y51, about 20 blocks below hilly's average height, in a dip between two hills. This is exactly the height saved in our final hilly map (results/hilly_1024x1024.bin), and the CPU and all three GPU versions compute the same 51.

Steps 2 to 4 only need the column's own (x, z) position, the table and the terrain settings, and never another column's height. That is why every column can be computed on its own, by its own GPU thread.

## 4. Testing Methodology

We tested two things. First, does the GPU give exactly the right answer? Second, are our speed measurements fair? All the tests and benchmarks are built into our program, so one run does everything and saves the results as CSV files.

### A. Correctness tests

We didn't just look at the terrain and say it looks right. Every GPU version is compared column by column with the CPU version, on 162 different settings. These are all the combinations of 9 world sizes, 2 seeds, 3 origins and 3 terrain types (9 x 2 x 3 x 3 = 162):

- World sizes: we picked 9 sizes on purpose (see the table below). Most of them are not multiples of 16, so the GPU gets partial blocks, very thin worlds, and a world with more than 16 million columns.

| World size | Why we picked it |
|---|---|
| 1 x 1 | The smallest possible world: 1 column, so 255 of the 256 threads in the block are idle |
| 3 x 3 | A tiny world that fits inside one block |
| 2 x 100 | Very thin and tall |
| 100 x 2 | Very wide and short |
| 15 x 17 | Just under and just over 16 (one block) |
| 17 x 5 | One column more than a block is wide |
| 255 x 257 | Just under and just over 256 |
| 1001 x 777 | Odd sizes with partial blocks on two sides |
| 4097 x 4097 | The biggest: 16.8 million columns, one more than 4096 in each direction |

- Seeds: our main seed (3762183612631) and a second test seed (42), so we know it works for more than one world.
- Origins: (0, 0), (-5000, 3000) and (1000000, -1000000), so we also test negative and very far-away coordinates, like walking really far from spawn in Minecraft.

For each case, the test checks five things:

- Poison first (finding blank columns): before the kernel runs, we fill the whole height array with a marker value. If the GPU skipped a column, the marker would still be there and the test would fail.
- Same heights as the CPU: we allowed a difference of at most 1 block in at most 0.01% of the columns, in case the floating-point rounding is different, but in the end the difference was 0 everywhere. This is also thanks to turning off one GPU math shortcut, which we explain below.
- Same answer twice: two GPU runs must give identical results, as a double check.
- Nothing written outside the array: we put 64 extra guard values right after the array, and they must stay untouched. If any of them changed, a thread wrote somewhere it shouldn't, so this proves that the bounds check from part C works.
- Smooth enough: the steepest step must stay within the terrain type's limit from part B, so there are no weird walls or spikes in the terrain. Mountains get a looser limit (8 blocks) because steep cliffs are normal there, and they still stay well under it.

The GPU statistics from part E are tested on the same 162 settings. Their six results are whole numbers, so they must be exactly the same as the CPU's, not just close.

To make the CPU and GPU heights match exactly, we had to turn off one GPU compiler setting. By default, the GPU compiler merges a x b + c into one fused multiply-add instruction, which rounds the result only once instead of twice. That is slightly more accurate, but it means the GPU's numbers can come out a tiny bit different from the CPU's. With --fmad=false, the GPU rounds exactly like the CPU, and our program checks at start-up that this setting is really on.

Results: all 486 height cases passed (162 for each of the 3 GPU versions), and all 324 statistics cases passed (162 for each of the 2 versions). Out of 951,991,434 compared columns, 0 were different.

### B. Benchmarks

For the speed tests, we wanted the comparison to be fair, so we followed the same rules every time:

- Same PC, same seed and same settings for every version: Intel Core i5-8400 (6 cores), GTX 1660 SUPER, Windows 10, CUDA 13.5, and Visual Studio 2026 (version 18.11.1) with a Release build. We use Release because a Debug build turns off the compiler's optimizations, which would make the CPU look much slower than it really is.
- Each case runs once as a warm-up that we throw away, then 30 more times, and we report the median (the middle value), so one random slow run doesn't change the result. The warm-up run is often slower because of one-time delays, like loading the code and data into memory and caches for the first time, not because of the computing itself.
- Before each GPU case, the GPU runs for 0.5 seconds first, because it goes into power-saving mode while the CPU versions are being timed.
- The GPU is timed with CUDA events, which are time markers that the GPU itself records. This gives us three separate times for every run: copying the lookup table in, the kernel (computing the heights), and copying the heights back. We need the two copies because the CPU and the GPU have separate memory: the table is made on the CPU from the seed, so it has to be sent to the GPU first, and the finished heights end up in the GPU's memory, so they have to be sent back before the CPU can save or check them.
- The CPU versions are timed with C++'s steady clock (std::chrono::steady_clock), which measures the real time that passed.
- Starting the GPU and reserving its memory (about 0.2 seconds) happens once at the start and is not part of any timing.

Our main speedup is the CPU time divided by the GPU's total time, including the copies, so the comparison is fair to the CPU. We also show the kernel-only speedup, which shows how fast the GPU would be if copying were free.

We ran four experiments:

- World size (RQ1, RQ4): 7 sizes from 16 x 16 to 4096 x 4096, for all three terrain types and all five versions.
- Octaves (RQ2): 1, 2, 4, 6 and 8 octaves, hilly, 1024 x 1024.
- Threads per block (RQ3): 64, 256, 512 and 1024 threads per block, for all three GPU versions, hilly, at 1024 x 1024 and 4096 x 4096.
- GPU statistics: atomics vs. reduction vs. copying the heights back and computing them on the CPU, hilly, all 7 sizes.

Everything is saved as CSV files in the results folder, and our Python script (viewer/plots.py) turns them into the graphs and tables in the Results section. A full run takes about 10 minutes.

## 5. Screenshots

This section shows our program running on our test PC. Each screenshot is labeled with the command we ran.

### A. `TerrainGen\x64\Release\TerrainGen.exe maps`

![The environment check (CPU, GPU, CUDA 13.5, FMA turned off) and the three final 1024 x 1024 maps with their heights and smoothness.](results/screenshots/maps.jpg)

*The environment check (CPU, GPU, CUDA 13.5, FMA turned off) and the three final 1024 x 1024 maps with their heights and smoothness.*

### B. `TerrainGen\x64\Release\TerrainGen.exe test`

![All 486 height tests and all 324 statistics tests passed, with a height difference of 0.](results/screenshots/test.jpg)

*All 486 height tests and all 324 statistics tests passed, with a height difference of 0.*

### C. `TerrainGen\x64\Release\TerrainGen.exe bench`

![World-size benchmark: CPU 1 core (sequential), CPU 6 cores and the three GPU versions, with the copy and kernel times and the speedups.](results/screenshots/bench.jpg)

*World-size benchmark: CPU 1 core (sequential), CPU 6 cores and the three GPU versions, with the copy and kernel times and the speedups.*

### D. `TerrainGen\x64\Release\TerrainGen.exe octaves`

![Octave benchmark (RQ2): hilly, 1024 x 1024, from 1 to 8 octaves.](results/screenshots/octaves.png)

*Octave benchmark (RQ2): hilly, 1024 x 1024, from 1 to 8 octaves.*

### E. `TerrainGen\x64\Release\TerrainGen.exe blocks`

![Threads-per-block benchmark (RQ3): 64 to 1024 threads per block, for all three GPU versions.](results/screenshots/blocks.png)

*Threads-per-block benchmark (RQ3): 64 to 1024 threads per block, for all three GPU versions.*

### F. `TerrainGen\x64\Release\TerrainGen.exe stats`

![GPU statistics: atomics vs. shared-memory reduction vs. copying the heights back and computing them on the CPU.](results/screenshots/stats.jpg)

*GPU statistics: atomics vs. shared-memory reduction vs. copying the heights back and computing them on the CPU.*

### G. `py viewer\viewer.py results\plains_1024x1024.bin`

![The final plains terrain in our 3D viewer (true scale).](results/figures/plains_1024x1024.png)

*The final plains terrain in our 3D viewer (true scale).*

### H. `py viewer\viewer.py results\hilly_1024x1024.bin`

![The final hilly terrain in our 3D viewer (true scale).](results/figures/hilly_1024x1024.png)

*The final hilly terrain in our 3D viewer (true scale).*

### I. `py viewer\viewer.py results\mountains_1024x1024.bin`

![The final mountains terrain in our 3D viewer (true scale).](results/figures/mountains_1024x1024.png)

*The final mountains terrain in our 3D viewer (true scale).*

### J. `py viewer\plots.py`

![plots.py turning the CSV files into the graphs and summary tables.](results/screenshots/plots.png)

*plots.py turning the CSV files into the graphs and summary tables.*

### K. Visual Studio Build confirmation

![The program builds without errors in Visual Studio (Release, x64).](results/screenshots/vs_build.png)

*The program builds without errors in Visual Studio (Release, x64).*

### L. Visual Studio project settings (--fmad=false)

![Our CUDA settings in Visual Studio, including --fmad=false, so the GPU rounds the same way as the CPU.](results/screenshots/vs_settings.png)

*Our CUDA settings in Visual Studio, including --fmad=false, so the GPU rounds the same way as the CPU.*

## 6. Results and Discussion

In this section, “GPU” means our global-memory version (our GPU baseline), unless we are comparing memory types. All times are medians of 30 runs, and all speedups include the copies unless we say otherwise.

### A. Correctness

Before looking at speed, we checked that the GPU's terrain is actually correct. All 486 height test cases and all 324 statistics test cases passed. Out of 951,991,434 compared columns, 0 were different, so all three GPU versions make exactly the same terrain as the CPU, bit for bit, including the partial blocks and the far-away origins. This also shows that floating-point math does not have to make the CPU and GPU disagree. With the same code, the same 32-bit precision and --fmad=false, the CPU and the GPU produce exactly the same values.

### B. RQ1: When does the GPU start to win?

This was our main question: we wanted to find out how big the world has to be before the GPU becomes faster than the CPU. The table below shows the GPU's speedup against 1 CPU core and against all 6 cores, for every world size and terrain type. Speedup is the CPU time divided by the GPU's total time (copies included), so anything below 1x means the CPU was faster.

| World size | Plains (1 core / 6 cores) | Hilly (1 core / 6 cores) | Mountains (1 core / 6 cores) |
|---|---|---|---|
| 16 x 16 | 0.1x / 0.1x | 0.2x / 0.05x | 0.5x / 0.1x |
| 32 x 32 | 0.8x / 0.3x | 0.7x / 0.2x | 1.4x / 0.3x |
| 48 x 48 | 1.7x / 0.6x | 1.8x / 0.4x | 4.8x / 0.9x |
| 64 x 64 | 2.7x / 0.5x | 3.0x / 0.6x | 8.9x / 2.4x |
| 256 x 256 | 20.9x / 4.2x | 21.9x / 5.2x | 60.7x / 16.7x |
| 1024 x 1024 | 46.7x / 11.8x | 46.5x / 11.9x | 114.4x / 33.1x |
| 4096 x 4096 | 47.6x / 12.4x | 48.8x / 12.2x | 127.3x / 33.6x |

![Time to make one world for each version, by world size (log scale).](results/plots/time_vs_size.png)

*Time to make one world for each version, by world size (log scale).*

![GPU speedup including the copies, against 1 CPU core and against all 6 cores.](results/plots/speedup_vs_size.png)

*GPU speedup including the copies, against 1 CPU core and against all 6 cores.*

For small worlds, the CPU wins. Every GPU run has a fixed cost of about 0.05 ms, mostly from the two copies (copying the table in and copying the heights back, about 0.025 ms each, even when there is almost nothing to copy) and from launching the kernel. 1 CPU core makes a whole 16 x 16 plains world in only 0.010 ms, so the GPU loses before it even starts.

Once the world is big enough to pay back that fixed cost, the GPU wins, massively. It beats 1 CPU core from 32 x 32 for mountains and 48 x 48 for plains and hilly, and it beats all 6 cores from 64 x 64 for mountains and 256 x 256 for plains and hilly. Mountains cross over first because every column needs more work (6 octaves and ridged noise instead of 2 octaves), so the CPU gets slow sooner.

At 4096 x 4096, the GPU is 47.6 to 127.3 times faster than 1 core and 12.2 to 33.6 times faster than 6 cores. Above 1024 x 1024, the speedup almost stops growing (plains: 46.7x, then 47.6x), because the time to copy the heights back grows at the same rate as the CPU's work. Part C explains this.

So the GPU pays off more and more as the world gets bigger, but the speedup eventually flattens out. The fixed cost stops mattering, but the time to copy the heights back keeps growing just as fast as the CPU's work, so the GPU can't pull further ahead.

### C. RQ4: Copying is most of the GPU's time

Part B showed that the speedup stops growing for big worlds. This part explains why. For every GPU run, we timed three steps separately: copying the lookup table in, the kernel (computing the heights), and copying the heights back to the CPU. The picture below shows one run at 4096 x 4096 (hilly):

![One GPU run, hilly 4096 x 4096: copying the heights back takes much longer than computing them.](results/figures/gpu_timeline.png)

*One GPU run, hilly 4096 x 4096: copying the heights back takes much longer than computing them.*

Copying the table in takes 0.04 ms, the kernel takes 1.00 ms, and copying the heights back takes 13.62 ms. So the GPU spends more than 13 times longer moving the heights than computing them. If the copies were free, the kernel alone would be 714 times faster than 1 CPU core, but with the copies it is 48.8 times faster. Imagine you are building with Lego: snapping the whole build together (the kernel) takes 1 ms, but carrying the finished build to the other room (back to the CPU) takes 13.6 ms.

![Share of the GPU's total time spent copying, for every world size and terrain type.](results/plots/gpu_time_breakdown.png)

*Share of the GPU's total time spent copying, for every world size and terrain type.*

It is the same at every world size: copying is 83% to 96% of the GPU's total time. Mountains have the lowest share (83% at 4096 x 4096), because each column needs more math, so the kernel takes longer and the copy is a smaller part of the total.

The reason is the road between the CPU and the GPU. Inside the GPU, memory moves at up to 336 GB/s, but the heights have to travel to the CPU's memory through the PCIe slot on the motherboard. For our 64 MB of heights, we measured about 4.9 GB/s, which is almost 70 times slower. Every column produces 4 bytes that have to make this trip, so the copy time grows at exactly the same rate as the world size, and so does the CPU's work. That is why the speedup in part B flattens out.

So for our project, moving the data decides the GPU's total time, not the computation time. If the heights did not have to come back to the CPU, for example if a game drew them straight from the GPU's memory, or if we only needed a few numbers about them like in part G, the GPU's advantage would be about 15 times bigger. Unfortunately, our program needs the heights back on the CPU (to check them against the CPU version and to save them for the viewer), so this copy is our bottleneck.

### D. RQ2: More octaves, bigger GPU advantage

Our second question was what happens when every column needs more work. Each octave is one more layer of noise, so more octaves means more math for every column. To test only this, we kept the world at 1024 x 1024 and the terrain at hilly, and only changed the number of octaves from 1 to 8. All times are in milliseconds:

| Octaves | CPU 1 core | CPU 6 cores | GPU kernel | GPU total | vs 1 core | vs 6 cores | Copy share |
|---|---|---|---|---|---|---|---|
| 1 | 26.56 | 5.35 | 0.041 | 0.92 | 28.8x | 5.8x | 95.5% |
| 2 | 44.27 | 11.28 | 0.067 | 0.97 | 45.7x | 11.7x | 93.1% |
| 4 | 86.62 | 24.15 | 0.125 | 1.07 | 80.8x | 22.5x | 88.3% |
| 6 | 155.77 | 39.07 | 0.208 | 1.25 | 124.8x | 31.3x | 83.3% |
| 8 | 257.86 | 53.36 | 0.326 | 1.30 | 198.0x | 41.0x | 75.0% |

![Left: time to make one world for each version (log scale). Right: the GPU's speedup with the copies included.](results/plots/octaves.png)

*Left: time to make one world for each version (log scale). Right: the GPU's speedup with the copies included.*

The CPU's time grows almost in step with the number of octaves. Going from 1 to 8 octaves, 1 CPU core goes from 26.6 ms to 257.9 ms, almost 10 times slower, because it has to compute every octave for every column, one after the other. The GPU kernel also gets slower (0.041 ms to 0.326 ms), but the GPU's total time barely moves, from 0.92 ms to only 1.30 ms.

This is because of what we found in part C. More octaves does not change the number of heights, so copying them back takes about the same time (around 0.9 ms for the 4 MB of heights) no matter how many octaves we use. The extra octaves only add to the kernel, which is the small part of the GPU's time. So the copy share drops from 95.5% to 75.0%, and the speedup grows from 28.8x to 198x against 1 core, and from 5.8x to 41x against all 6 cores.

The copy is basically just a fixed delivery fee. If we only order a little, the delivery fee is most of the bill, but the bigger the order, the less the fee matters. This is also why mountains, which use 6 octaves and ridged noise while plains and hilly only use 2, reach 127.3x against 1 core, while the other two only reach around 48x.

So the more work each column needs, the more the GPU pulls ahead. Real game terrain usually stacks many more layers of noise than our hilly preset, so that is exactly where the GPU is most worth it. For example, games like Minecraft also use extra layers of noise to decide the biomes, such as snow, grassland and desert, on top of the height itself.

### E. RQ3: Does the number of threads per block matter?

The first half of our third question was about the block size. In part C of the Design Methodology, we chose 16 x 16 blocks (256 threads), the same size as a Minecraft chunk. To check if this was a good choice, we also tried 8 x 8 (64 threads), 32 x 16 (512 threads) and 32 x 32 (1024 threads, the most CUDA allows in one block), on hilly at 1024 x 1024 and 4096 x 4096. The table shows our global-memory version (times in ms):

| Block | Threads per block | Kernel, 1024 x 1024 | Kernel, 4096 x 4096 | Total, 4096 x 4096 | vs 1 core (4096) |
|---|---|---|---|---|---|
| 8 x 8 | 64 | 0.066 | 1.00 | 14.6 | 49.0x |
| 16 x 16 | 256 | 0.067 | 1.01 | 14.6 | 49.1x |
| 32 x 16 | 512 | 0.071 | 1.08 | 14.9 | 48.0x |
| 32 x 32 | 1024 | 0.077 | 1.17 | 15.0 | 47.7x |

![Kernel time for each block size and lookup-table memory type (hilly). Part F covers the memory types, so here we only look at the blue bars (global memory).](results/plots/blocks.png)

*Kernel time for each block size and lookup-table memory type (hilly). Part F covers the memory types, so here we only look at the blue bars (global memory).*

8 x 8 and 16 x 16 are basically tied, and the bigger blocks get slower. At 4096 x 4096, 32 x 16 is about 7% slower than 16 x 16, and 32 x 32 (1024 threads) is about 17% slower than the fastest size, 8 x 8. The 1024 x 1024 world shows the same pattern.

We believe this happens because of how the blocks are handed out to the SMs. An SM (streaming multiprocessor) is basically one of the GPU's mini-processors: our GTX 1660 SUPER has 22 of them, each with 64 CUDA cores, and the GPU gives every block to one SM to run. Each SM can hold at most 1024 threads at a time. With 16 x 16 blocks, an SM holds 4 blocks, and when one block finishes, a new one can immediately start in its place. With 32 x 32 blocks, one block fills the entire SM, so the SM can only start the next block when all 32 warps of the current block are done. Some warps finish a bit earlier than others, so for a moment, part of the SM sits idle while it waits for the slowest warp.

Imagine splitting a class into groups for a task. If the groups are too small, the teacher can only keep track of so many groups at once (an SM can hold at most 16 blocks), so some seats stay empty. We did not test blocks that small, since 8 x 8 is the smallest size that still fills an SM (16 x 64 = 1024 threads). If the whole class is one big group, one slow person drags the entire group, and nobody can start the next task until they finish. A few medium groups is the sweet spot: if one group is slow, the other groups just keep going. We did not measure this directly (that would need a profiler), so this is our best explanation of the numbers.

In the end, the block size barely changes the total time. At 4096 x 4096, all four sizes are between 47.7x and 49.1x faster than 1 CPU core, because copying (part C) is still most of the GPU's time. So 16 x 16 was a good choice: it is one of the two fastest, and it matches Minecraft's 16 x 16 chunks, which makes the code easy to picture.

### F. RQ3: Where should the lookup table be kept?

The second half of RQ3 was about where to keep the 512-entry lookup table (the shuffled list of numbers made from the seed, which the noise uses to pick its random-looking directions): in global memory, in constant memory, or in shared memory (part D of the Design Methodology explains the three versions). Everything else in the three kernels is the same, so any difference in time comes only from where the table is read from. The table shows the kernel times in ms, with 16 x 16 blocks:

| Test | Global | Constant | Shared |
|---|---|---|---|
| Plains, 4096 x 4096 (2 octaves) | 0.97 | 0.97 | 1.23 |
| Hilly, 4096 x 4096 (2 octaves) | 1.00 | 1.00 | 1.25 |
| Mountains, 4096 x 4096 (6 octaves) | 2.84 | 2.90 | 3.11 |
| Hilly, 1024 x 1024, 1 octave | 0.041 | 0.041 | 0.056 |
| Hilly, 1024 x 1024, 6 octaves | 0.208 | 0.248 | 0.223 |
| Hilly, 1024 x 1024, 8 octaves | 0.326 | 0.707 | 0.340 |

![Left: kernel time for each memory type at 4096 x 4096. Right: kernel time as we add octaves (hilly, 1024 x 1024).](results/plots/memory.png)

*Left: kernel time for each memory type at 4096 x 4096. Right: kernel time as we add octaves (hilly, 1024 x 1024).*

Global memory was the fastest, or tied for the fastest, in every test. This surprised us at first, since constant and shared memory are supposed to be the faster and more optimal memories.

Constant memory ties with global from 1 to 4 octaves, but at 8 octaves it is 2.17 times slower (0.707 ms vs. 0.326 ms). Constant memory is only fast when all 32 threads of a warp read the same entry, because then it reads that entry once and broadcasts it to all of them. When the threads need different entries, the reads are served one after another. Each octave doubles the frequency, so the noise cells get smaller. At octave 1, one cell is 100 columns wide, so neighbouring threads all read the same entries. By octave 8, a cell is less than 1 column wide, so almost every thread in the warp needs different entries, as the picture below shows.

![How many different noise cells 16 neighbouring columns land in, at octaves 1, 6 and 8 (hilly).](results/figures/constant_cells.png)

*How many different noise cells 16 neighbouring columns land in, at octaves 1, 6 and 8 (hilly).*

To better understand this, imagine a teacher answering questions from the class. If everyone asks the same question, she answers once and everyone hears it. If all 32 students ask different questions, she has to answer them one by one. This also explains why mountains barely change (2.90 ms with constant vs. 2.84 ms with global): their base frequency is lower (0.004 instead of 0.010), so even at their 6th octave, a cell is still about 8 columns wide, and neighbouring threads still mostly read the same entries.

Shared memory, on the other hand, is about 25% slower for plains and hilly at 4096 x 4096. Our table is only 512 bytes, so in global memory it most likely stays in the GPU's fast cache after the first few reads, and reading it from shared memory is not any faster. But the shared version has an extra job: every block first copies the whole table into shared memory and waits at __syncthreads() before it can start. A 4096 x 4096 world has 65,536 blocks, so this copy happens 65,536 times. For mountains, the extra copy matters less (about 10% slower), because each column does more math, so the copy is a smaller part of each block's time. So shared memory is slower because the cached table in global memory is already about as fast to read, and copying the table into shared memory for every block just wastes time.

For our project, we conclude that global memory was the simplest and best one. The special memories only help when the way the data is read fits them: constant memory when the whole warp reads the same entry, and shared memory when data is reused a lot and is not already in the cache. Our table fit neither, and we only found that out by measuring. So with only one small, fixed table that every block reads, global memory is the best choice. Shared memory would be worth it for data that a block reuses many times and that is too big to stay in the cache, or for threads that work together, like the reduction in part G. Constant memory would be worth it for values that every thread reads at the same time, like the terrain settings (A, B and f0), which are the same for every column. CUDA already keeps kernel parameters like these in constant memory.

### G. GPU statistics: atomics vs. reduction

Besides the heights, we also made the GPU compute the statistics of each map (part E of the Design Methodology): the lowest, highest and total height, the number of clamped columns, the steepest step and the sum of all steps. We use these values to describe each terrain type (for example, to check the smoothness limits from part B of the Design Methodology) and to check the GPU's results against the CPU's. We compared three ways: the GPU with atomics, the GPU with a shared-memory reduction, and the normal way, which is copying all the heights back and computing the statistics on 1 CPU core. Times are in ms, on hilly:

| World | Atomics kernel | Reduction kernel | Reduction faster by | Reduction total | Copy back + CPU | Reduction vs. copy + CPU |
|---|---|---|---|---|---|---|
| 16 x 16 | 0.0035 | 0.0042 | 0.9x | 0.053 | 0.025 | 0.5x |
| 64 x 64 | 0.0077 | 0.0042 | 1.9x | 0.054 | 0.038 | 0.7x |
| 256 x 256 | 0.079 | 0.010 | 7.8x | 0.057 | 0.29 | 5.2x |
| 1024 x 1024 | 1.21 | 0.108 | 11.2x | 0.155 | 4.02 | 26.0x |
| 4096 x 4096 | 19.16 | 1.59 | 12.1x | 1.73 | 64.85 | 37.5x |

![GPU statistics: atomics vs. shared-memory reduction vs. copying the heights back and computing them on the CPU (hilly).](results/plots/stats.png)

*GPU statistics: atomics vs. shared-memory reduction vs. copying the heights back and computing them on the CPU (hilly).*

We observed that both GPU versions are correct: all 324 statistics tests matched the CPU exactly. For tiny worlds, atomics and the reduction take about the same time, but from 256 x 256 the reduction pulls ahead, and at 4096 x 4096 it is 12.1 times faster (1.59 ms vs. 19.16 ms). With atomics, every thread adds its values straight into the 6 global results, so at 4096 x 4096 about 16.8 million threads line up to update the same few numbers, one at a time. With the reduction, each block of 256 threads first combines its own values in shared memory, so only one thread per block updates the global results, about 65,000 updates instead of 16.8 million.

We can describe atomics as an election where all 16.8 million voters drop their ballots into one ballot box, one person at a time. The reduction on the other hand is like how every barangay counts its own votes first and then sends only its total to the main count.

However, the bigger win is against the CPU. This is the situation part C talked about, where the heights do not have to come back. Instead of copying 64 MB of heights back, the GPU only sends back the 40-byte result. So at 4096 x 4096, the reduction takes 1.73 ms in total, which is 37.5 times faster than copying the heights back and computing the statistics on the CPU (64.85 ms). For worlds of 64 x 64 and below, the CPU way still wins because of the same fixed GPU cost from part B. In other words, we only copy back a 40-byte result that already contains every statistic we need, instead of sending the entire map back and having the CPU go through every column.

This also connects to part F. Shared memory was slower for the lookup table, but here it is the reason the reduction is so fast, because the threads of a block actually work together and reuse each other's results. So shared memory is not simply fast or slow, it depends on the job.

### H. Summary of findings

To wrap up this section, here are our expounded answers to the research questions.

- RQ1 (when the GPU starts to win): the CPU wins for tiny worlds because of the GPU's fixed cost of about 0.05 ms. The GPU beats 1 CPU core from 32 x 32 (mountains) or 48 x 48 (plains and hilly), and all 6 cores from 64 x 64 (mountains) or 256 x 256 (plains and hilly). At 4096 x 4096, it is 47.6 to 127.3 times faster than 1 core and 12.2 to 33.6 times faster than 6 cores. In short, the GPU computes much faster, but it pays a fixed cost on every run, while the CPU's time keeps growing with the map size. So the GPU only wins once the world is big enough for the CPU's work to outgrow that fixed cost.
- RQ2 (more octaves): more work per column helps the GPU. Going from 1 to 8 octaves, the speedup against 1 core grows from 28.8x to 198x, because the CPU's time grows with every octave while the GPU's total time barely moves. Both the CPU and the GPU have to compute every octave for every column, but the GPU does it for thousands of columns at the same time, so each extra octave only adds a little to its kernel time. Meanwhile, the copy back, which is the GPU's real bottleneck, stays the same, because more octaves does not mean more heights.
- RQ3 (threads per block): the block size barely matters. 8 x 8 and 16 x 16 are tied for the fastest, and 32 x 32 (1024 threads) is about 17% slower, but the total speedup only changes between 47.7x and 49.1x. We need a good balance: blocks big enough to fill an SM (blocks that are too small leave empty seats), but not so big that one slow warp can drag the entire block.
- RQ3 (memory type): global memory was the best place for our small lookup table. Constant memory is 2.17 times slower at 8 octaves, and shared memory is about 25% slower. This is because the table is small and the same for every thread, so it already stays in the GPU's cache. It is like the Eiffel Tower: everyone in Paris can already see it, so building a copy of it in every neighbourhood (shared memory) just wastes time. Shared memory is better when each group needs its own data, like each group having its own landmark. Constant memory only works well when the whole warp looks at the same spot at the same time, which stops being true at high octaves.
- RQ4 (copying): copying is 83% to 96% of the GPU's total time, and it is why the speedup flattens out above 1024 x 1024. At 4096 x 4096, the kernel alone is 714 times faster than 1 core, but only 48.8 times faster with the copies. The GPU is fast because every thread computes its own column at the same time, but the heights still have to come back, because the CPU is where our program actually uses them (checking them, saving them and showing them in the viewer).
- GPU statistics: the shared-memory reduction is 12.1 times faster than atomics, and since only 40 bytes come back, it is 37.5 times faster than copying the heights back and computing the statistics on the CPU. Each block first adds up its own part in shared memory, so we basically have a hierarchy, like the barangay count in part G. This is more organized than every single thread waiting in line to update the same global numbers with atomics.

Overall, the GPU wins by a lot once the world is big enough, but our biggest limit was not the GPU's math, it was moving the data between the GPU and the CPU.

## 7. AHA moments

We were quite surprised by the results. We expected the GPU to be faster at computing, which was true, but its main problem was copying the heights back to the CPU. This taught us that the GPU wins the most when the data stays on it. For example, games render on the GPU and send the image straight to the screen, without copying it back to the CPU. The CPU is still the main processor: it runs the OS and our program and decides what the GPU does, so it is really about balancing the work between the two.

We also did not expect the CPU to win at all, but it was faster for small maps. Every GPU run has a fixed cost of about 0.05 ms for launching the kernel and starting the two copies, even when there is almost nothing to copy, while 1 CPU core finishes a whole 16 x 16 map in only 0.010 ms.

We were confused about why global memory was the fastest place for the lookup table, since constant and shared memory are supposed to be the "fast" memories. It turns out that because the table is small and the same for every thread, it already stays in the GPU's cache. Shared memory only helped when the threads worked together, like in the statistics reduction.

We also learned that one line in the wrong place can freeze the GPU. In the shared-memory kernel, the bounds check has to come after __syncthreads(). When the world size is not a multiple of 16, the last blocks hang over the edge of the world, so some of their threads are outside it. If those threads quit early because of the bounds check, they never reach __syncthreads(), and the rest of the block waits for them forever, so the program would hang.

We expected bigger blocks to be faster, but 1024-thread blocks were about 17% slower. One block fills a whole SM, so one slow warp can hold up the entire block, which is why it is better to have a balance.

We expected very small differences between the CPU's and the GPU's math, because the GPU normally uses FMA, which merges a × b + c into one step with only one rounding, while the CPU rounds twice. After turning FMA off with --fmad=false, the results matched exactly: 0 out of 951,991,434 columns were different.

When we first looked at the 3D models, we were confused about why the mountains looked so pointy. We had forgotten to adjust the z-scale, a multiplier for height, so every map was drawn 4 times taller. After setting it to 1, we also retuned plains (they looked too flat) and hilly (it did not look like the round, smooth curves of real hills).

We also found out that prefetching managed memory (cudaMemPrefetchAsync), which works on Google Colab's Linux machines, is not available on Windows, even though our GPU supports it. So we used normal cudaMalloc and cudaMemcpy instead.

Octaves are basically layers: each one adds smaller and weaker bumps that push the height up or down. For mountains, we flipped the noise to make sharp ridges, which gives an average slope of about 40 degrees.

## 8. Limitations

Prefetching is not available on Windows. Our GPU supports cudaMemPrefetchAsync, but the Windows driver does not allow it for managed memory. So we used cudaMalloc and cudaMemcpy instead. This did not affect our results, since explicit copies are what we timed anyway.

We only tested on one machine (Intel i5-8400 and GTX 1660 SUPER, PCIe 3.0). The exact numbers, like where the GPU starts to win and how big the speedups are, will be different on other CPUs, GPUs and motherboards. A faster PCIe connection would also make the copy back cheaper.

Copying back is our biggest bottleneck, and we cannot avoid it in this program. The heights have to come back to the CPU so we can check them, save them and show them in the viewer, so copying stays 83% to 96% of the GPU's total time.

Our timings do not include the GPU's one-time setup (about 0.2 s for starting the GPU and allocating memory). This is fair for a program that makes many maps, like a game, but if we only needed one small map, the CPU would be faster overall.

Some of our explanations are our best explanations, not measured. For example, why 1024-thread blocks are slower (part E) and why shared memory is slower (part F). The measurements themselves show these results clearly, but confirming the reasons would need a profiler like NVIDIA Nsight Compute, which we did not use.

We only generate heights. Real games like Minecraft also generate caves, biomes, ores and structures like villages. These were outside the scope of this project. They would probably favour the GPU even more, since they add more noise per column (like RQ2), but 3D caves would also mean much more data to copy back.

## 9. Conclusion

In conclusion, the answer to "when does CUDA beat sequential C++?" is that it depends on the job. For our terrain generator, the GPU beat 1 CPU core once the world was 32 x 32 to 48 x 48 columns, and all 6 cores at 64 x 64 to 256 x 256. At 4096 x 4096, it was 47.6 to 127.3 times faster than 1 core. The GPU pulled further ahead when each column needed more math (198x at 8 octaves), and it did best when the data did not have to come back to the CPU (37.5x for the statistics).

In general, the GPU is best when there is a lot of the same, independent work, like computing millions of columns that do not need each other. The CPU is better for small jobs, where the GPU's fixed cost is bigger than the work itself, and for jobs where each step needs the result of the step before it, which cannot be split across thousands of threads. So the best results come from using both: the CPU runs the program and decides what to do, and the GPU does the heavy, repetitive math, ideally keeping the results on the GPU instead of sending them back.

## 10. AI usage declaration

We used the following AI tools in this project:

| Tool | What we used it for |
|---|---|
| Claude (Anthropic) | Reviewing the repo against the project requirements; verifying our C++ and CUDA syntax while refactoring the test harness, timing loop and CSV output code in src/main.cu; writing viewer/plots.py and SETUP.md; drafting the mid-project update from our raw result files; creating graphs and diagrams to help us understand the results; helping us when we ran into compilation errors; answering our questions about mismatched columns between the CPU and GPU results; helping us turn the terrain output into 3D-printable models; drafting parts of the final report and checking it against our results; and fact-checking concepts. Claude assisted us on debugging the kernels such as constant-memory, shared-memory and GPU statistics kernels (atomics and reductions) when we were getting weird results and wanted explanations on why we are getting those values |
| Gemini (Google) | Double-checking CUDA API and OpenMP #pragma syntax whenever we ran into compiler errors or unexpected behavior; helping us understand why CPU and GPU floating-point outputs slightly differed during early prototyping (which led us to specify --fmad=false in our proposal), and why PCIe memory transfers dominated our GTX 1660 SUPER runtime; generating initial 3D plotting boilerplate for viewer/viewer.py; refining and proofreading our Milestone #1 proposal and this update.|

The terrain math in `src/terrain.h` and the height kernel's design (one thread per column with a bounds check) were not changed by the Claude-assisted work above. All builds and measurements were run by the group on the test PC in section 2.


## 11. References

C2ME. (n.d.). *Concurrent chunk management engine* [Mod]. CurseForge. https://www.curseforge.com/minecraft/mc-mods/c2me

Green, S. (2005). Implementing improved Perlin noise. In M. Pharr (Ed.), *GPU Gems 2* (pp. 409–416). Addison-Wesley. https://developer.nvidia.com/gpugems/GPUGems2/gpugems2_chapter26.html

Minecraft height limit 2026 – How high can you build? (Y=-64 to 319). (n.d.). BlockMosaic. https://mcimagetool.com/blog/minecraft-height-limit/

NVIDIA Corporation. (n.d.). *CUDA C++ programming guide*. https://docs.nvidia.com/cuda/cuda-c-programming-guide/

Patel, A. J. (2015). *Making maps with noise functions*. Red Blob Games. https://www.redblobgames.com/maps/terrain-from-noise/

Perlin, K. (2002). Improving noise. *ACM Transactions on Graphics, 21*(3), 681–682. https://doi.org/10.1145/566654.566636


---

# Mid-project update (Milestone #2, Week 10)

> **Note:** this is our mid-project update, kept as it was submitted. Its numbers and graphs are from the mid-milestone run (the graphs are saved in [`results/mid_milestone/`](results/mid_milestone/)). The final numbers are in the Final report above.

**Demo video:** https://drive.google.com/file/d/1LpOSZzUjmj0VkShZRxVjjGx1XbWRmzWr/view?usp=sharing

The CPU version and the first CUDA version (lookup table in global memory) are working for all three terrain types. On our test PC the two versions produce identical heights in all 162 correctness cases. The GPU becomes faster than one CPU core at about 32 × 32 to 48 × 48 columns, and at 4096 × 4096 it is 48× to 125× faster with data copies included. Copying data, not the kernel, takes most of the GPU's time.

## 1. Milestone checklist

| Promised for Week 10 | Status |
|---|---|
| CPU version and first CUDA version (global memory) generate plains and hilly heightmaps | Done. Mountains also works. |
| CPU and GPU outputs match within tolerance on all edge-case sizes | Done. 162 of 162 cases pass with 0 columns different. |
| First CPU vs. GPU timings for at least three world sizes | Done for seven sizes and all three terrain types. |
| First version of the 3D viewer | Done (`viewer/viewer.py`). |

Done ahead of schedule: a multi-core (OpenMP) CPU version, the octave test (RQ2), the threads-per-block test (first half of RQ3), smoothness checks on every test case, and the graphs.

## 2. Test PC and build

| Item | Details |
|---|---|
| CPU | Intel Core i5-8400 @ 2.80 GHz (6 cores, 6 threads) |
| GPU | NVIDIA GeForce GTX 1660 SUPER (compute capability 7.5, 22 SMs, 6 GB) |
| RAM and OS | 16 GB, Windows 10 |
| Software | CUDA Toolkit 13.5, MSVC 19.51 (Visual Studio 2026), NVIDIA driver 617.42 |
| Build | Release, x64, `--fmad=false`, OpenMP on (6 threads), no fast-math |
| Timing | 1 warm-up run (thrown away) and 30 timed runs per case. We report the median. |

All results come from this one PC. The program writes these details to [`results/environment.txt`](results/environment.txt) on every run. Build steps are in [`SETUP.md`](SETUP.md).

**How to read the times.** "GPU total" is copying the lookup table in, running the kernel, and copying the heights back. "GPU kernel" is the math only. Speedup is the CPU median divided by the GPU median, and we always use GPU total unless we say "kernel only".

## 3. Results so far

### Generated terrain

![3D view of the mountains terrain](results/mid_milestone/3d_viewer.png)

![The three terrain types](results/mid_milestone/heightmaps.png)

| Type | Octaves | Lowest | Highest | Average | Steepest step | Limit | Clamped columns |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plains | 2 | 59 | 68 | 63.18 | 1 | 2 | 0 |
| Hilly | 4 | 59 | 84 | 71.29 | 1 | 4 | 0 |
| Mountains | 6 | 93 | 188 | 148.29 | 3 | 8 | 0 |

These are 1024 × 1024 maps made by the GPU with the main seed. Every terrain type stays inside its smoothness limit. Across all 162 correctness cases the steepest step is 1 for plains, 1 for hilly and 4 for mountains.

As the proposal predicted, the terrain is flatter than the full B ± A range, because the noise layers partly cancel. Mountains sit high (average 148) because ridged noise is mostly positive. We have not retuned the numbers yet.

### RQ1: at what world size does the GPU become faster?

![Time by world size](results/mid_milestone/time_vs_size.png)

![Speedup by world size](results/mid_milestone/speedup_vs_size.png)

Hilly terrain (4 octaves), times in milliseconds:

| World | CPU 1 core | CPU 6 cores | GPU kernel | GPU total | vs 1 core | vs 6 cores | Faster |
|---|---:|---:|---:|---:|---:|---:|---|
| 16 × 16 | 0.0201 | 0.0047 | 0.0047 | 0.0531 | 0.4× | 0.1× | CPU |
| 32 × 32 | 0.0784 | 0.0156 | 0.0049 | 0.0585 | 1.3× | 0.3× | GPU vs 1 core only |
| 48 × 48 | 0.18 | 0.0320 | 0.0050 | 0.0542 | 3.3× | 0.6× | GPU vs 1 core only |
| 64 × 64 | 0.32 | 0.10 | 0.0049 | 0.0538 | 5.9× | 1.9× | GPU |
| 256 × 256 | 5.06 | 1.44 | 0.0109 | 0.13 | 39.9× | 11.4× | GPU |
| 1024 × 1024 | 83.5 | 24.2 | 0.12 | 0.95 | 87.6× | 25.4× | GPU |
| 4096 × 4096 | 1353 | 388 | 1.87 | 15.9 | 84.8× | 24.3× | GPU |

The smallest tested size where the GPU wins:

| Terrain | Against 1 CPU core | Against all 6 CPU cores |
|---|---|---|
| Plains (2 octaves) | 48 × 48 | 256 × 256 |
| Hilly (4 octaves) | 32 × 32 | 64 × 64 |
| Mountains (6 octaves) | 32 × 32 | 48 × 48 |

- **One Minecraft chunk (16 × 16) is too small for the GPU.** One CPU core is about 2 to 5 times faster there, because the GPU pays a fixed cost of about 0.05 ms per run for its two copies.
- **The more work per column, the earlier the GPU wins.** Mountains cross over sooner than plains.
- **The speedup levels off at large sizes.** From 1024 × 1024 to 4096 × 4096 it barely changes, because the copy back grows at the same rate as the CPU's work.
- At 4096 × 4096 the GPU total is 47.6× (plains), 84.8× (hilly) and 124.7× (mountains) faster than one core, and 12.4×, 24.3× and 34.4× faster than six cores.

Tables for plains and mountains are in [`results/summary.md`](results/summary.md).

### RQ4: how much of the GPU's time is copying data?

This also answers the reviewer's point on **full-height map transfer costs**.

![Where the GPU's time goes](results/mid_milestone/gpu_time_breakdown.png)

One GPU run has three parts: copying the 512-byte lookup table to the GPU, running the kernel, and copying the whole height array back (4 bytes per column). We time each part separately with CUDA events.

| World (hilly) | Bytes copied back | Copy table in | Kernel | Copy heights back | GPU total | Copying share |
|---|---:|---:|---:|---:|---:|---:|
| 16 × 16 | 1,024 | 0.025 ms | 0.005 ms | 0.023 ms | 0.053 ms | 91.1% |
| 256 × 256 | 262,144 | 0.026 ms | 0.011 ms | 0.090 ms | 0.13 ms | 90.8% |
| 1024 × 1024 | 4,194,304 | 0.026 ms | 0.12 ms | 0.81 ms | 0.95 ms | 87.3% |
| 4096 × 4096 | 67,108,864 | 0.12 ms | 1.87 ms | 14.0 ms | 15.9 ms | 88.3% |

Copying takes 83% to 96% of the GPU's total time across all sizes and terrain types. The kernel is never the slow part.

- **Small worlds:** each copy costs about 0.025 ms no matter how little data it moves. Two copies give the GPU a floor of about 0.05 ms per run.
- **Large worlds:** the copy back grows with the number of columns, at about 5 GB per second. At 4096 × 4096 it moves 64 MB and takes 14 ms, while the kernel takes under 3 ms.
- **Effect on speedup:** for hilly at 4096 × 4096 the GPU is 85× faster than one CPU core with copies included, and about 725× faster counting the kernel alone. We report the first number as our main result, because a program that needs the heights on the CPU has to pay for the copy.

The host buffer is ordinary pageable memory.

### RQ2 (early result): octaves

![Octaves](results/mid_milestone/octaves.png)

Hilly terrain, 1024 × 1024, times in milliseconds:

| Octaves | CPU 1 core | CPU 6 cores | GPU kernel | GPU total | vs 1 core | vs 6 cores | Copying share |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 26.0 | 5.34 | 0.0411 | 0.92 | 28.2× | 5.8× | 95.5% |
| 2 | 43.5 | 11.5 | 0.0656 | 0.92 | 47.4× | 12.6× | 92.8% |
| 4 | 83.5 | 24.2 | 0.12 | 1.07 | 77.9× | 22.6× | 88.6% |
| 6 | 145 | 39.9 | 0.20 | 1.13 | 128.3× | 35.3× | 82.5% |
| 8 | 246 | 63.1 | 0.31 | 1.37 | 179.5× | 46.1× | 77.2% |

Going from 1 to 8 octaves makes the CPU about 9 times slower but adds only 0.45 ms to the GPU total, so the speedup rises from 28× to 180×. More work per column favors the GPU because the copy cost stays the same.

### RQ3 (early result): threads per block

![Threads per block](results/mid_milestone/blocks.png)

| World (hilly) | 8 × 8 (64) | 16 × 16 (256) | 32 × 16 (512) | 32 × 32 (1024) |
|---|---:|---:|---:|---:|
| 1024 × 1024, kernel | 0.12 ms | 0.12 ms | 0.13 ms | 0.14 ms |
| 4096 × 4096, kernel | 1.84 ms | 1.89 ms | 2.03 ms | 2.32 ms |

Smaller blocks are slightly faster for this kernel. At 4096 × 4096, 1024 threads per block is about 26% slower than 64. The effect on total time is small because copying dominates. The lookup-table memory test (global, constant, shared) is Week 13 work.

## 4. Points raised in the proposal review

### Full-height map transfer costs

Answered under RQ4 above.

### Floating-point agreement between CPU and GPU

Our proposal allowed a small tolerance: heights could differ by at most 1 on at most 0.01% of columns. We did not need it. The CPU and GPU outputs are identical.

| Check | Result |
|---|---|
| Test cases (9 sizes × 2 seeds × 3 origins × 3 terrain types) | 162 |
| Cases passed | 162 |
| Columns compared | 317,330,478 |
| Columns where CPU and GPU differ | 0 |
| Largest height difference | 0 |
| Cases where two GPU runs gave different output | 0 |

The outputs match exactly for four reasons:

- **Same code.** The CPU and the GPU kernel both call the same functions in `src/terrain.h`. There is no second copy of the formulas that could drift.
- **Same number type.** All of the noise math uses 32-bit `float` on both sides, and the final height is floored and clamped by the same code.
- **No fused multiply-add on the GPU.** By default the CUDA compiler merges `a * b + c` into one operation that rounds once instead of twice, which can change the last bit of a result. We compile with `--fmad=false` to turn this off. The program also checks this on the real GPU at start-up and writes the result to `results/environment.txt` ("GPU a*b+c merging : off"). The same check on the CPU also reports off.
- **No fast-math on the CPU.** The host compiler keeps its default strict floating-point rules.

The test origins include (1,000,000, -1,000,000), where `float` has fewer digits left for the fractional part of a coordinate. The terrain is coarser there, but the CPU and GPU lose the same precision in the same way, so they still match.

These results are for our test PC and build settings. Every case is listed in [`results/correctness.csv`](results/correctness.csv).

### Synchronization for partial blocks

A world whose width or height is not a multiple of 16 leaves some blocks only partly filled. The GPU still launches full 16 × 16 blocks, so some threads have no column to work on.

**What we do now (Week 10).** The height kernel uses one thread per column. Each thread reads the shared lookup table, computes one height, and writes one array slot that no other thread touches. Threads share no working data, so the kernel needs no `__syncthreads()` and no atomics. A thread outside the world is stopped by a bounds check (`if (x < W && z < H)`) and does nothing.

| World | Grid of blocks | Threads launched | Idle threads | Cases passed |
|---|---|---:|---:|---:|
| 1 × 1 | 1 × 1 | 256 | 255 | 18 of 18 |
| 3 × 3 | 1 × 1 | 256 | 247 | 18 of 18 |
| 2 × 100 | 1 × 7 | 1,792 | 1,592 | 18 of 18 |
| 100 × 2 | 7 × 1 | 1,792 | 1,592 | 18 of 18 |
| 15 × 17 | 1 × 2 | 512 | 257 | 18 of 18 |
| 17 × 5 | 2 × 1 | 512 | 427 | 18 of 18 |
| 255 × 257 | 16 × 17 | 69,632 | 4,097 | 18 of 18 |
| 1001 × 777 | 63 × 49 | 790,272 | 12,495 | 18 of 18 |
| 4097 × 4097 | 257 × 257 | 16,908,544 | 123,135 | 18 of 18 |

The test also proves the idle threads wrote nothing. Before each run the GPU array and 64 guard values after it are filled with a marker. After the run, every column must hold a real height and every guard value must be unchanged. All 162 cases pass both checks.

**What we will do in Week 13.** The statistics kernels (highest, lowest and average height, and steepest step) combine values inside each block using shared memory, and that does need `__syncthreads()`. Our rules for partial blocks:

- **No early return.** Every thread in a block must reach the same `__syncthreads()` calls. A thread outside the world therefore stays in the kernel instead of returning at the bounds check.
- **Neutral values.** A thread outside the world puts a value in shared memory that cannot change the answer: 0 for the sum and the steepest step, the smallest integer for the maximum, and the largest integer for the minimum. The reduction then runs over all 256 slots with no special case.
- **Between blocks.** Each block adds its result to the global result with atomic operations (`atomicAdd`, `atomicMax`, `atomicMin`).
- **Neighbors across block edges.** The steepest-step kernel runs after the height kernel has finished, so a neighbor in another block is read from the finished height array. A column at the world edge skips the neighbor that does not exist.

Heights are integers, so the sum, maximum and minimum do not depend on the order threads finish in. We expect the GPU statistics to match the CPU exactly and will test this on the same nine edge-case sizes.

## 5. Changes since the approved proposal

| Change | Why |
|---|---|
| Dropped the managed-memory comparison (`cudaMallocManaged` with and without prefetch) | Prefetching managed memory is not available on our Windows system (`results/environment.txt` reports it as not available). We use `cudaMalloc` and `cudaMemcpy`, which also lets us time each copy directly for RQ4. |
| Added a multi-core CPU version (OpenMP, 6 threads) | So the GPU is also compared against the whole CPU, not only one core. This was an "if we have time" item. |
| Added 32 × 32 and 48 × 48 to the benchmark sizes | The GPU starts winning between 16 × 16 and 64 × 64, and the proposal had no size in between. |
| 30 timed runs and medians, instead of 10 runs and averages | Small sizes take microseconds and are noisy. The CSV files still hold the average, minimum and standard deviation, and every single run. |
| The GPU is built with `--fmad=false` only, not `nvcc -O3 --fmad=false` | We use the Visual Studio CUDA project defaults (Release). |
| Tests change one setting at a time from a baseline | Instead of trying every combination of size, octaves and block size. |
| One-time GPU setup is reported separately | Start-up and `cudaMalloc` happen once and are not part of any timed run. |

## 6. Left for Week 13

- Constant-memory and shared-memory versions of the lookup table (second half of RQ3)
- GPU statistics: maximum, minimum and sum with atomics and with a shared-memory reduction, and the smoothness kernel, all checked against the CPU
- Retune the terrain numbers if we want taller or more varied terrain
- Final graphs, write-up and repo cleanup

## 7. Where everything is

| Path | What it is |
|---|---|
| `src/terrain.h`, `src/main.cu` | The terrain math, CPU and GPU versions, tests and timing |
| `viewer/viewer.py`, `viewer/plots.py` | 3D viewer and graph maker |
| [`results/summary.md`](results/summary.md) | Every result table in one place |
| `results/plots/` | The graphs and heightmap pictures |
| `results/*.csv` | Summaries and every single timed run |
| [`results/log_all.txt`](results/log_all.txt) | Everything the program printed on the run reported here |
| [`SETUP.md`](SETUP.md) | How to build and run |

## 8. Prior work we build on

We do not claim a new terrain algorithm. Our generator is built on published work, cited in full in the References at the end of the proposal:

- **Perlin (2002)**: the improved noise function (fade curve, gradients and permutation-table lookups) that our `noise()` is adapted from.
- **Green (2005)**: improved Perlin noise on a GPU with shaders, and the idea of sharing one permutation table between implementations so they give the same results.
- **Patel (2015)**: layering octaves and using ridged noise to shape terrain.
- **C2ME (n.d.)** and Minecraft itself: the motivation, and the 16 × 16 chunk and the Y = -64 to 319 height range.
- **NVIDIA CUDA C++ Programming Guide** and our course lectures: the thread, block and memory model.

## 9. AI usage declaration

We used the following AI tools in this project:

| Tool | What we used it for |
|---|---|
| Claude (Anthropic) | Reviewing the repo against the project requirements; verifying our C++ and CUDA syntax while refactoring the test harness, timing loop, and CSV output code in `src/main.cu`; writing `viewer/plots.py` and `SETUP.md`; drafting this mid-project update from our raw result files. |
| Gemini (Google) | Double-checking CUDA API and OpenMP #pragma syntax whenever we ran into compiler errors or unexpected behavior; helping us understand why CPU and GPU floating-point outputs slightly differed during early prototyping (which led us to specify --fmad=false in our proposal), and why PCIe memory transfers dominated our GTX 1660 SUPER runtime; generating initial 3D plotting boilerplate for viewer/viewer.py; refining and proofreading our Milestone #1 proposal and this update.|

The terrain math in `src/terrain.h` and the height kernel's design (one thread per column with a bounds check) were not changed by the Claude-assisted work above. All builds and measurements were run by the group on the test PC in section 2. The Week 13 kernels (constant and shared memory, and the statistics reductions) will be written by the group.

---

# Original proposal (Revised Milestone #1)

This is our approved proposal, to show our initial plan. We corrected the software versions and build flags to match what we used during our mid milestone.

## Abstract

In Minecraft, the world is made from a seed. For every (x, z) spot, or column, the game uses layered noise (similar to Perlin noise) to decide how high the ground is. Each column only needs its own coordinates, the seed, and a small lookup table, so every column can be worked out on its own. That is what makes it a good fit for parallel computing.

We will build a simple version of this that only makes the height of each spot: no caves, structures or villages. We will develop two versions of the terrain generator. which is sequential C++ version and a CUDA version that processes terrain columns in parallel. Both will be tested on the same computer to compare their performance. We will check that both give the same heights, then time them on different world sizes and terrain types (plains, hilly and mountains) to find out when the GPU actually becomes faster, and why.

**Note:** This section contains our original approved proposal and is kept in its original future tense to show our initial project plan. The completed implementations, actual test results, and changes from the proposal are documented in the Milestone #2 update above. Remaining tasks are listed under "Left for Week 13."

## 1. Project Description

Minecraft generates terrain one 16 × 16 chunk (256 columns) at a time, and performance mods such as C2ME spread this work over several CPU cores. A chunk is a small job for a GPU, because launching a kernel and copying data has a fixed cost. But if we generate a large world at once, the GPU may end up faster than the CPU. We will not copy Minecraft's generator exactly. We use it as a reference to build our own heightmap generator and measure how it performs.

Our research questions are below. They may be adjusted as we learn more during our project creation.

1. **RQ1:** At what world size (16 × 16 up to 4096 × 4096 columns) does the GPU become faster than the CPU?
2. **RQ2:** How does the speedup change with the number of noise octaves and the terrain type?
3. **RQ3:** Does it matter where we keep the lookup table (global, constant or shared memory), and how many threads we put in each block?
4. **RQ4:** How much of the GPU's total time is just copying data to and from the GPU?

We also check that the terrain is smooth, meaning no sudden cliffs between neighboring columns.

### Inputs

Nothing is loaded from a file. Everything is set by numbers we type in:

| Input | Values |
|---|---|
| Seed | 64-bit integer. Default `3762183612631`. A second seed, `42`, is used in correctness tests. |
| World size (W × H columns) | See the size tables below. |
| World origin (x0, z0) | (0, 0) by default. Tests also use (-5000, 3000) and (1000000, -1000000) for negative and far-away coordinates. |
| Terrain type | Plains, hilly, or mountains (see section 2). |
| Octaves | Default per terrain type. For RQ2 we also try 1, 2, 4, 6 and 8 octaves on the hilly type. |
| Block size | 16 × 16 (256 threads) by default. For RQ3 we also try 8 × 8, 32 × 16 and 32 × 32. |

**A note on the last two rows.** Using more octaves creates more details in the terrain, while fewer octaves produces smoother terrain. The number of octaves also affects the computation time. Block size doesn't change the terrain at all. It only changes how the threads are grouped: many small groups or a few big ones.

**Benchmark sizes** (used for timing, from one Minecraft chunk up to a Large world):

| Test | World size | Columns | Chunks (16 × 16) |
|---|---:|---:|---:|
| One chunk | 16 × 16 | 256 | 1 |
| Tiny | 64 × 64 | 4,096 | 16 |
| Small | 256 × 256 | 65,536 | 256 |
| Medium | 1024 × 1024 | 1,048,576 | 4,096 |
| Large | 4096 × 4096 | 16,777,216 | 65,536 |

**Edge-case sizes** (used for correctness and bounds checking). All the benchmark sizes are multiples of 16, so they never leave a partly filled block. These test whether our bounds check actually works:

| Size | Why |
|---|---|
| 1 × 1, 3 × 3 | Smaller than one block. A 1 × 1 world has no neighbors. |
| 2 × 100, 100 × 2 | Very thin: one side smaller than a block, the other very long. |
| 15 × 17, 17 × 5 | One side smaller than a block and one side larger. |
| 255 × 257 | Just under and just over a multiple of 16. |
| 1001 × 777 | An odd-sized world that isn't square. |
| 4097 × 4097 | One past the largest benchmark size. |

### Outputs

- A saved heightmap for each run, plus a grayscale picture of it
- A rotatable 3D terrain viewer (Python, using the saved heights shrunk to about 512 × 512), colored from blue (low) to red (high). It is not part of any timing.
- The run time of the CPU version and the GPU version (GPU kernel time, and total GPU time including copying data)
- A check that the CPU and GPU outputs match, and a smoothness report per terrain type
- The speedup, saved in a CSV file and shown in graphs for RQ1 to RQ4

## 2. What we will parallelize and how

This part describes which parts of the program can run in parallel, and how we split the work between many workers instead of one doing all the calculations.

| Step | CPU (sequential) | GPU (CUDA) |
|---|---|---|
| 1. Height of every column | Nested loop over all columns | One kernel, one thread per column |
| 2. Max, min and sum of heights | One loop over the height array | Reduction kernel (atomics, and a shared-memory version) |
| 3. Smoothness check | One loop comparing each column to its right and lower neighbor | One kernel, then the same reduction |

In step 1, each column's result does not depend on any other column, so they can all be done at the same time. 

Step 2 finds the highest point, the lowest point, and the total of all the heights. Using atomic operations allows multiple GPU threads to update the same result safely, but it may reduce performance due to contention. So we also try a shared-memory version: the threads are split into groups (blocks), each group finds its own highest, lowest and total, and then we combine the group answers.

Step 3 checks if the terrain is smooth by comparing each column to its neighbors. Each column needs its neighbors' heights to already exist, so this only starts after all the heights are generated.

### Our plan for the GPU version

- **One thread per column.** Each thread works out which column it owns from its block number and its position in the block. We launch enough blocks to cover the whole world, rounding up. Some threads in the last blocks fall outside the world, so each thread first checks `if (x < W && z < H)` and does nothing if it is outside. The odd edge-case sizes test this. Each GPU thread calculates the height of one terrain column. Threads outside the world boundaries are skipped using a bounds check.
- **Same function on CPU and GPU.** We write the height function once with `__host__ __device__`, so both versions run the same math. 
- **Permutation table.** We build it once on the CPU from the seed (512 bytes) and copy it to the GPU. We test three places to keep it: global, constant and shared memory. Constant memory is fast when all threads read the same spot, but our threads read different spots, so we treat it as something to test, not as a sure speedup. Both versions use this same table, which is built on the CPU, so their outputs match and the comparison is fair.
- **Block size.** We test 64, 256, 512 and 1024 threads per block (8 × 8, 16 × 16, 32 × 16, 32 × 32).
- **Max, min and sum.** First version: every thread uses `atomicMax`, `atomicMin` and `atomicAdd` on one value. Second version: each block combines its own values in shared memory (waiting with `__syncthreads()` until the whole block is done), then writes one result with one atomic. Our lecture says many atomics on one spot slow things down, so we expect the second version to be faster, which is why we will test that.
- **Data transfer.** We compare copying the data ourselves (`cudaMalloc` and `cudaMemcpy`) with letting CUDA do it (`cudaMallocManaged`, with and without prefetch). The heights stay on the GPU while steps 2 and 3 run. We copy the full height array back only to compare with the CPU or to save it.
- We follow the CUDA thread, block and memory model from the CUDA C++ Programming Guide (NVIDIA, n.d.) and our lecture.

### The terrain formulas

The CPU and GPU versions use the same formulas and numbers. Only the way they run is different: the CPU goes through the columns one at a time, and the GPU gives each column its own thread.

**A. Seed and permutation table.** The seed is a 64-bit number. We use it to start a pseudo-random generator, then use that to shuffle the numbers 0 to 255 into a lookup table (the permutation table). The same seed always gives the same table. The table is built once on the CPU and copied to the GPU, so both versions use the identical table. We repeat it to 512 entries so lookups don't need to wrap around.

```text
rng = mt19937_64(seed)
p = [0, 1, 2, ..., 255]
for i = 255 down to 1:  j = rng() mod (i + 1);  swap(p[i], p[j])
perm[i] = p[i mod 256] for i = 0..511
```

We use a Fisher-Yates shuffle. We start from the end of the list and swap each number with a randomly chosen number from the part of the list before it. The random numbers come from `mt19937_64`, a standard C++ generator that gives the same numbers for the same seed on any computer. This way, if other group members run the code, they get the exact same terrain, so our results can be compared fairly. 

**B. 2D Perlin noise (adapted from the improved version, Perlin 2002).**

Perlin noise uses gradient vectors at grid points to generate smooth terrain values. The values from the surrounding corners are interpolated to calculate the height of each terrain column. Imagine graph paper where every crossing has an arrow chosen from the permutation table. To get a value for a point, we look at the four crossings (corners) around the square it sits in. Each one pushes the value a little depending on how the point lines up with its arrow, then we blend the four pushes smoothly into one number. The fade curve keeps the blending smooth, so there are no sharp edges between squares. More octaves add small bumps on top, like rocky features. The result is a value between about -1 and 1. Nearby points give nearby values, so neighboring columns get similar heights.

```text
fade(t)       = 6t^5 - 15t^4 + 10t^3
lerp(t, a, b) = a + t * (b - a)
grad(h, x, z), using h mod 8:
  0: x     1: -x     2: z     3: -z
  4: x+z   5: -x+z   6: x-z   7: -x-z

noise(x, z):
  xi = floor(x); zi = floor(z)
  X = xi AND 255; Z = zi AND 255
  xf = x - xi; zf = z - zi
  u = fade(xf); v = fade(zf)
  aa = perm[perm[X] + Z]       ba = perm[perm[X+1] + Z]
  ab = perm[perm[X] + Z + 1]   bb = perm[perm[X+1] + Z + 1]
  return lerp(v, lerp(u, grad(aa, xf, zf),   grad(ba, xf-1, zf)),
                 lerp(u, grad(ab, xf, zf-1), grad(bb, xf-1, zf-1)))
```

The result is a smooth value between about -1 and 1. Nearby inputs give nearby outputs, so neighboring columns get similar heights.

**C. Octaves and terrain height.** Octaves combine multiple noise layers with different frequencies and amplitudes. Lower frequencies generate large terrain features, while higher frequencies add smaller details. The first layer is the big smooth shape, and each layer after it has twice the detail (lacunarity 2.0) and half the strength (persistence 0.5). We add the layers together, so we get a big hill with small bumps on it. Mountains also use **ridged** noise, which flips each layer so the places where the noise is near 0 become sharp ridges. With a low base frequency, we expect this to give long mountain ranges instead of random spikes.

```text
fbm(xw, zw):
  sum = 0; amp = 1; freq = f0
  for o = 0 .. N-1:
    n = noise(xw*freq + 17.37*o, zw*freq + 31.91*o)   // sample one zoom level
    if ridged: n = 1 - 2 * abs(n)                      // flip into sharp ridges
    sum += amp * n                                     // add it, scaled by its strength
    freq = freq * 2.0; amp = amp * 0.5                 // next layer: 2x detail, half strength
  return sum * invNorm   // invNorm = 1 / (2 * (1 - 0.5^N)), keeps it near -1 to 1

xw = x0 + x;  zw = z0 + z
h  = clamp( floor( B + A * fbm(float(xw), float(zw)) ), -64, 319 )
```

Recent Minecraft versions have a world 384 blocks tall, from Y = -64 to Y = 319 ("Minecraft height limit 2026", n.d.), so we use that as our height limit. The three terrain types only differ in these settings (B = base height, A = amplitude in blocks, f0 = base frequency, N = octaves):

| Type | Noise | B | A | f0 | N | Height range (B ± A) | Smoothness limit |
|---|---|---:|---:|---:|---:|---|---|
| Plains | normal | 64 | 8 | 0.004 | 2 | 56 to 72 | ≤ 2 blocks |
| Hilly | normal | 72 | 24 | 0.008 | 4 | 48 to 96 | ≤ 4 blocks |
| Mountains | ridged | 100 | 90 | 0.004 | 6 | 10 to 190 | ≤ 8 blocks |

Smoothness limit means the largest height difference between two neighboring columns. These limits are our targets, checked at each terrain type’s normal number of octaves (plains 2, hilly 4, mountains 6). If a terrain type goes over its limit during testing, we adjust its numbers and report it. The 1 to 8 octave test for RQ2 is only about timing.

We will also look at the heightmap picture and the highest and lowest heights to make sure each terrain type looks like its name (plains flat, hilly rolling, mountains tall and ridged). Since we are adding several layers of noise together, the highs and lows of different layers can partly cancel each other out, so the terrain may come out flatter than we expect, like a plain with a few bumps. If that happens, for example if the mountain features get washed out, we will adjust the numbers. Patel (2015) says to expect this kind of hand-tuning when generating terrain from noise.

**D. Precision, rounding and clamping.**

- All the noise math uses 32-bit `float` on both the CPU and GPU, so they do the same kind of math. Heights are whole numbers (`int`), and totals are 64-bit because a big world adds up to more than a normal `int` can hold.
- We round down with `floorf`, then convert to `int`. We use floor because it handles negative heights the same way every time. Heights are clamped to [-64, 319], and we report how many columns were clamped (expected 0).
- Our CPU and GPU should give exactly the same heights. We still allow a 1 block difference in case of tiny rounding differences, but we expect 0.
- To keep both sides doing the same math, the GPU is compiled in the Visual Studio CUDA Release x64 configuration with --fmad=false, which turns off fused multiply-add, and the CPU is built in Release mode without fast-math. Both shortcuts would make some numbers round slightly differently, so we leave them off.
- For the grayscale picture only, a height h is scaled to 0 to 255 using `round(255 * (h - hmin) / (hmax - hmin))`. There can be up to 384 different heights but only 256 grays, so a few heights may share a gray. If hmax = hmin, the picture is all one gray. This is just for display and is not part of the comparison.

**E. Statistics.** We compute `hmax` (highest column), `hmin` (lowest column), `hsum` (all heights added up) and the average height. For smoothness, each column gets `d = max(|h(x,z) - h(x+1,z)|, |h(x,z) - h(x,z+1)|)`, which is how much its height differs from the neighbor next to it and the neighbor behind it. We only use neighbors that exist, so a 1 × 1 world has d = 0. We report `dmax` (the steepest spot) and the average d.

### What will not be parallelized

- **Building the permutation table from the seed.** It's only 256 values and is done once on the CPU. We build it the same way for both versions so the CPU and GPU get the same output, which makes comparing and testing on other computers easier.
- **Allocating memory and copying data between the CPU and GPU.** This includes copying the permutation table to the GPU. It's part of the GPU's total time, so we measure it separately (RQ4).
- **Saving files, the 3D viewer, comparing CPU and GPU results, the timing statistics, the CSV file and the graphs.** These only help us check and show the results. They are not what we are measuring.

**If we have time:** a multi-core (OpenMP) CPU version as an extra reference, grass/dirt/stone layers per column, a simple "snowy" color for high ground, and a 3D-printed model of a small piece of the terrain. These are not part of the main scope or the milestones. Caves, structures and blending between terrain types are out of scope.

## 3. Related studies

Green (2005) already ran improved Perlin noise on a GPU using shaders, and the result exactly matched the CPU version, so GPU noise is not new. The chapter also says the permutation table can be shared between implementations so they give the same results, which is what we do by building our table once and copying it to the GPU.

For Minecraft, the C2ME mod speeds up chunk generation by using more CPU cores (C2ME, n.d.).

Patel (2015) is a tutorial that uses the same octave and ridged-noise approach as ours, and notes that noise alone has no large-scale features like rivers.

### How ours is different

The existing GPU noise work targets shading and texturing in graphics APIs (mostly 3D noise), and C2ME targets multi-core CPUs. Our project uses CUDA to generate a whole heightmap and focuses on measuring: the world size where the GPU wins, the effect of work per column, memory type and block size, and the cost of copying data. We report both kernel time and total time including transfers, and we use the same PC for the CPU and GPU. We do not claim a new terrain algorithm.

Minecraft does not say why it generates terrain on the CPU, but we think there are a few reasons. The world is made in small 16 × 16 chunks, which is not much work for a GPU, and the results have to go back to the CPU anyway for things like mobs and collisions. Structures also have a lot of `if` conditions, which GPUs handle badly because threads that take different paths slow each other down. Servers may also have no GPU. These are possible reasons for using CPU-based terrain generation. Our project will investigate whether CUDA becomes more efficient when the number of generated terrain columns increases.

## 4. Our setup

| Item | Details |
|---|---|
| CPU | Intel Core i5-8400 (6 cores, 6 threads) |
| GPU | NVIDIA GeForce GTX 1660 Super (Turing, compute capability 7.5, 22 SMs, 1,408 CUDA cores, 6 GB) |
| RAM and OS | 16 GB, Windows 10 |
| Software | Visual Studio 2026 (MSVC 19.51), CUDA Toolkit 13.5, NVIDIA driver 617.42 |
| Languages | C++ (CPU version), CUDA C++ (GPU version), Python (viewer and graphs only) |

All results come from this one PC, so the CPU and GPU are compared on the same machine. Google Colab is not used for any reported result. If we ever test on another machine, its results go in a separate table.

## 5. How we will test and measure

- The CPU and GPU versions run the same seed, terrain type and world size, one after the other on the same PC.
- We time the CPU with `std::chrono` and the GPU with CUDA events. We report kernel time (just the GPU math) and total time (copy to GPU, kernels, copy back).
- Each test has one warm-up run, which we throw away, and then 10 timed runs. We report the average, the minimum and the standard deviation.
- Speedup = CPU average time / GPU average time. We always say whether it uses kernel time or total time.

**Correctness checks** (run on every edge-case size, both seeds (3762183612631 and 42) and all three origins):

| Check | Pass criterion |
|---|---|
| Heights, CPU vs GPU | Largest difference ≤ 1 block and at most 0.01% of columns different. We expect 0 and will report the real numbers. |
| Max, min, sum, smoothness (GPU vs CPU on the same heights) | Exactly equal (integers) |
| Two GPU runs, same input | Identical heights |
| Smoothness | `dmax` of each terrain type ≤ its limit in section C |

## 6. Schedule and mid-project milestone

| Week | Objectives |
|---|---|
| Week 7 | Milestone #1: Revised proposal |
| Week 10 | Milestone #2 (mid-project demo): The CPU version and the first CUDA version (global memory) both generate heightmaps for the plains and hilly terrain types, and their outputs match within our tolerance (section 5) on all the edge-case sizes. We have our first CPU vs. GPU timings for at least three world sizes. A first version of the 3D viewer is used to check that the heights look like terrain, so we can adjust the noise numbers. |
| Week 13 | Milestone #3 (final submission and demo): A polished, working project for all three terrain types (including mountains) and all five world sizes. This includes the constant and shared memory versions, the octave and block-size tests, the statistics and smoothness checks, all correctness tests passed, the results CSV and graphs, the write-up, and the finished GitHub repo. |

## References

C2ME. (n.d.). *Concurrent chunk management engine* [Mod]. CurseForge. https://www.curseforge.com/minecraft/mc-mods/c2me

Green, S. (2005). Implementing improved Perlin noise. In M. Pharr (Ed.), *GPU Gems 2* (pp. 409–416). Addison-Wesley. https://developer.nvidia.com/gpugems/GPUGems2/gpugems2_chapter26.html

Minecraft height limit 2026 – How high can you build? (Y=-64 to 319). (n.d.). BlockMosaic. https://mcimagetool.com/blog/minecraft-height-limit/

NVIDIA Corporation. (n.d.). *CUDA C++ programming guide*. https://docs.nvidia.com/cuda/cuda-c-programming-guide/

Patel, A. J. (2015). *Making maps with noise functions*. Red Blob Games. https://www.redblobgames.com/maps/terrain-from-noise/

Perlin, K. (2002). Improving noise. *ACM Transactions on Graphics, 21*(3), 681–682. https://doi.org/10.1145/566654.566636
