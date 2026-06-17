# PageRank — Serial Implementation

## Requirements
- GCC (any version supporting C99)
- Linux / WSL2 / macOS

## Compile
```bash
make
```
Or manually:
```bash
gcc -O2 -o pagerank_serial pagerank_serial.c -lm
```

## Run
```bash
./pagerank_serial
```

## Configuration
Edit the following constants at the top of `pagerank_serial.c`:
- `NUM_NODES`  — number of graph nodes (default: 10000)
- `AVG_DEGREE` — average outgoing edges per node (default: 10)
- `DAMPING`    — damping factor (default: 0.85)
- `TOLERANCE`  — convergence threshold (default: 1e-6)

## Expected Output
- Convergence iteration count
- Execution time in milliseconds
- Top 10 nodes by PageRank score
- Rank sum verification (~1.0)
