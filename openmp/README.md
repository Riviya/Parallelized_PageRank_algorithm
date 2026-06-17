# PageRank — OpenMP Parallel Implementation

## Requirements
- GCC with OpenMP support (`gcc -fopenmp`)
- Linux / WSL2 / macOS

## Compile
```bash
make
```
Or manually:
```bash
gcc -O2 -fopenmp -o pagerank_omp pagerank_omp.c -lm
```

## Run

### Single run (auto-detects max threads)
```bash
./pagerank_omp
```

### Specify thread count
```bash
./pagerank_omp 1
./pagerank_omp 2
./pagerank_omp 4
./pagerank_omp 8
./pagerank_omp 16
```

### Run full benchmark sweep
```bash
make benchmark
```

## Parallelization Strategy
- Graph stored in **CSC (pull) format** — each thread owns one destination
  node and independently pulls contributions from incoming neighbours.
- `#pragma omp parallel for reduction(+:dangling_sum)` — dangling sum
- `#pragma omp parallel for schedule(dynamic, 64)` — rank update loop
- `#pragma omp parallel for reduction(+:diff)` — convergence check

## Configuration
Edit constants at top of `pagerank_omp.c`:
- `NUM_NODES`  — number of nodes (default: 10000)
- `AVG_DEGREE` — average out-degree (default: 10)

## Expected Output
```
=== OpenMP Parallel PageRank ===
Nodes       : 10000
Threads     : 4
...
Converged after 43 iterations
Execution time : 87.2341 ms

[BENCHMARK] threads=4  time_ms=87.2341  iterations=43
```

## Benchmark Results Table (fill during testing)
| Threads | Time (ms) | Speedup |
|---------|-----------|---------|
| 1       |           | 1.00    |
| 2       |           |         |
| 4       |           |         |
| 8       |           |         |
| 16      |           |         |
