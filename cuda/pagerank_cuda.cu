/*
 * pagerank_cuda.cu
 * CUDA Parallel PageRank — SE3082 Assignment 03
 * A A R A I Perera - IT237646350
 * Compile : nvcc -O2 -o pagerank_cuda pagerank_cuda.cu
 * Run     : ./pagerank_cuda <block_size>
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/reduce.h>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>

#define NUM_NODES  1000000
#define AVG_DEGREE 10
#define MAX_ITER   100
#define DAMPING    0.85f
#define TOLERANCE  1e-6f

typedef struct { int *dest; int count; } OutEdges;

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } } while(0)

/* ── Graph generator (same seed as serial/OMP/MPI) ── */
void generate_graph(int n, OutEdges *graph) {
    srand(42);
    for (int i = 0; i < n; i++) {
        if (i == n - 1) { graph[i].dest = NULL; graph[i].count = 0; continue; }
        int deg = (rand() % (AVG_DEGREE * 2)) + 1;
        graph[i].dest = (int *)malloc(deg * sizeof(int));
        graph[i].count = deg;
        for (int j = 0; j < deg; j++) {
            int t; do { t = rand() % n; } while (t == i);
            graph[i].dest[j] = t;
        }
    }
}

/* ── Build CSC (incoming edges) from CSR (outgoing edges) ── */
void build_csc(int n, OutEdges *csr,
               int **col_ptr_out, int **row_idx_out, int *total_out) {
    int total = 0;
    for (int i = 0; i < n; i++) total += csr[i].count;
    *total_out = total;
    int *col_ptr = (int *)calloc(n + 1, sizeof(int));
    int *row_idx = (int *)malloc(total * sizeof(int));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < csr[i].count; j++)
            col_ptr[csr[i].dest[j] + 1]++;
    for (int i = 1; i <= n; i++) col_ptr[i] += col_ptr[i - 1];
    int *cur = (int *)malloc(n * sizeof(int));
    memcpy(cur, col_ptr, n * sizeof(int));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < csr[i].count; j++)
            row_idx[cur[csr[i].dest[j]]++] = i;
    free(cur);
    *col_ptr_out = col_ptr;
    *row_idx_out = row_idx;
}

void free_csr(int n, OutEdges *g) {
    for (int i = 0; i < n; i++) if (g[i].dest) free(g[i].dest);
}

/* ════════════════════════════════════
 * CUDA KERNELS
 * ════════════════════════════════════ */

/* Kernel 1: mark dangling node ranks (for reduction) */
__global__ void dangling_rank_kernel(int n, float *d_rank,
                                     float *d_out_deg, float *d_dangling) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    d_dangling[tid] = (d_out_deg[tid] == 0.0f) ? d_rank[tid] : 0.0f;
}

/* Kernel 2: main rank update — one thread per destination node (pull model) */
__global__ void pagerank_update_kernel(int n, int *d_col_ptr, int *d_row_idx,
                                       float *d_rank, float *d_new_rank,
                                       float *d_out_deg, float base, float damping) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    float sum = base;
    for (int e = d_col_ptr[tid]; e < d_col_ptr[tid + 1]; e++) {
        int src = d_row_idx[e];
        if (d_out_deg[src] > 0.0f)
            sum += damping * d_rank[src] / d_out_deg[src];
    }
    d_new_rank[tid] = sum;
}

/* Kernel 3: element-wise |new - old| for convergence check */
__global__ void abs_diff_kernel(int n, float *d_rank,
                                float *d_new_rank, float *d_diff) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;
    d_diff[tid] = fabsf(d_new_rank[tid] - d_rank[tid]);
}

/* ════════════════════════════════════
 * HOST DRIVER
 * ════════════════════════════════════ */
int pagerank_cuda(int n, int *h_col_ptr, int *h_row_idx, int total_edges,
                  float *h_out_deg, float *h_rank, int block_size) {

    int   *d_col_ptr, *d_row_idx;
    float *d_rank, *d_new_rank, *d_out_deg, *d_dangling, *d_diff_arr;

    CUDA_CHECK(cudaMalloc(&d_col_ptr,  (n + 1)     * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_row_idx,  total_edges * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_rank,     n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_new_rank, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_deg,  n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dangling, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_diff_arr, n * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_col_ptr, h_col_ptr, (n+1)*sizeof(int),      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_row_idx, h_row_idx, total_edges*sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_out_deg, h_out_deg, n*sizeof(float),         cudaMemcpyHostToDevice));

    thrust::device_ptr<float> dp_rank(d_rank);
    thrust::device_ptr<float> dp_new_rank(d_new_rank);
    thrust::device_ptr<float> dp_dangling(d_dangling);
    thrust::device_ptr<float> dp_diff(d_diff_arr);

    thrust::fill(thrust::device, dp_rank, dp_rank + n, 1.0f / n);

    int grid_size    = (n + block_size - 1) / block_size;
    int converged_at = MAX_ITER;

    for (int iter = 0; iter < MAX_ITER; iter++) {

        /* Step 1: dangling sum */
        dangling_rank_kernel<<<grid_size, block_size>>>(n, d_rank, d_out_deg, d_dangling);
        CUDA_CHECK(cudaDeviceSynchronize());
        float dangling_sum = thrust::reduce(thrust::device, dp_dangling, dp_dangling + n,
                                            0.0f, thrust::plus<float>());

        /* Step 2: base score */
        float base = (1.0f - DAMPING) / n + DAMPING * dangling_sum / n;

        /* Step 3: rank update */
        pagerank_update_kernel<<<grid_size, block_size>>>(
            n, d_col_ptr, d_row_idx, d_rank, d_new_rank, d_out_deg, base, DAMPING);
        CUDA_CHECK(cudaDeviceSynchronize());

        /* Step 4: convergence diff */
        abs_diff_kernel<<<grid_size, block_size>>>(n, d_rank, d_new_rank, d_diff_arr);
        CUDA_CHECK(cudaDeviceSynchronize());
        float diff = thrust::reduce(thrust::device, dp_diff, dp_diff + n,
                                    0.0f, thrust::plus<float>());

        /* Step 5: swap */
        thrust::copy(thrust::device, dp_new_rank, dp_new_rank + n, dp_rank);

        if (diff < TOLERANCE) { converged_at = iter + 1; break; }
    }

    CUDA_CHECK(cudaMemcpy(h_rank, d_rank, n * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_col_ptr); cudaFree(d_row_idx); cudaFree(d_rank);
    cudaFree(d_new_rank); cudaFree(d_out_deg);
    cudaFree(d_dangling); cudaFree(d_diff_arr);

    return converged_at;
}

/* ── Main ── */
int main(int argc, char *argv[]) {
    int block_size = (argc >= 2) ? atoi(argv[1]) : 256;
    int n = NUM_NODES;

    int device; cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    printf("=== CUDA Parallel PageRank ===\n");
    printf("GPU        : %s\n", prop.name);
    printf("SMs        : %d\n", prop.multiProcessorCount);
    printf("Nodes      : %d\n", n);
    printf("Avg Degree : %d\n", AVG_DEGREE);
    printf("Block Size : %d threads\n", block_size);
    printf("Grid Size  : %d blocks\n", (n + block_size - 1) / block_size);
    printf("Damping    : %.2f\n", DAMPING);
    printf("Tolerance  : %.0e\n\n", TOLERANCE);

    OutEdges *csr = (OutEdges *)malloc(n * sizeof(OutEdges));
    generate_graph(n, csr);

    int *h_col_ptr, *h_row_idx, total_edges;
    build_csc(n, csr, &h_col_ptr, &h_row_idx, &total_edges);
    printf("Total edges: %d\n\n", total_edges);

    float *h_out_deg = (float *)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) h_out_deg[i] = (float)csr[i].count;

    float *h_rank = (float *)malloc(n * sizeof(float));

    /* CUDA event timing */
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));

    int iters = pagerank_cuda(n, h_col_ptr, h_row_idx, total_edges,
                               h_out_deg, h_rank, block_size);

    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));

    printf("Converged after %d iterations\n", iters);
    printf("Execution time : %.4f ms\n\n", ms);

    /* Top 10 */
    printf("Top 10 nodes by PageRank:\n");
    printf("%-8s %-14s\n", "Node", "Rank");
    printf("-------- --------------\n");
    float *rc = (float *)malloc(n * sizeof(float));
    memcpy(rc, h_rank, n * sizeof(float));
    for (int k = 0; k < 10; k++) {
        float best = -1.0f; int bn = 0;
        for (int i = 0; i < n; i++) if (rc[i] > best) { best = rc[i]; bn = i; }
        printf("%-8d %.10f\n", bn, best);
        rc[bn] = -1.0f;
    }
    free(rc);

    /* Rank sum */
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += h_rank[i];
    printf("\nRank sum : %.8f  (expected ~1.0)\n", sum);

    printf("\n[BENCHMARK] block_size=%d  grid_size=%d  time_ms=%.4f  iterations=%d\n",
           block_size, (n + block_size - 1) / block_size, ms, iters);

    free_csr(n, csr); free(csr);
    free(h_col_ptr); free(h_row_idx);
    free(h_out_deg); free(h_rank);
    cudaEventDestroy(t0); cudaEventDestroy(t1);

    return EXIT_SUCCESS;
}
