/*
 * pagerank_omp.c
 * OpenMP Parallel PageRank Implementation — SE3082 Parallel Computing Assignment 03
 *
 * Algorithm  : PageRank with dangling node handling and teleportation
 * Strategy   : CSC (pull-based) parallelism — each thread owns a slice of
 *              destination nodes and independently pulls contributions from
 *              incoming neighbours. Eliminates write conflicts entirely.
 * Author     : A A R A I Perera - IT23746350
 *
 * Compile    : gcc -O2 -fopenmp -o pagerank_omp pagerank_omp.c -lm
 * Run        : OMP_NUM_THREADS=4 ./pagerank_omp
 *

 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <omp.h>

/* ─── Configuration ─────────────────────────────────────────── */
#define NUM_NODES   1000000   /* must match serial for fair comparison  */
#define AVG_DEGREE  10      /* average outgoing edges per node        */
#define MAX_ITER    100     /* maximum PageRank iterations            */
#define DAMPING     0.85    /* standard damping factor                */
#define TOLERANCE   1e-6    /* L1 convergence threshold               */
/* ─────────────────────────────────────────────────────────────── */


/* CSR: outgoing edges (used to build graph + out-degree) */
typedef struct {
    int *dest;
    int  count;   /* out-degree */
} OutEdges;

/* CSC: incoming edges stored as two arrays
 *   col_ptr[v]   = start index in row_idx[] for node v's incoming edges
 *   col_ptr[v+1] = end   index
 *   row_idx[k]   = source node of the k-th incoming edge
 */
typedef struct {
    int *col_ptr;   /* size: n+1 */
    int *row_idx;   /* size: total edges */
    int  total_edges;
} CSCGraph;

/* ── Timing helper ──────────────────────────────────────────── */
double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* ── Random graph generator (CSR) ───────────────────────────── */
void generate_graph(int n, OutEdges *graph) {
    srand(42); /* fixed seed — same graph as serial for verification */

    for (int i = 0; i < n; i++) {
        if (i == n - 1) {           /* intentional dangling node */
            graph[i].dest  = NULL;
            graph[i].count = 0;
            continue;
        }
        int deg = (rand() % (AVG_DEGREE * 2)) + 1;
        graph[i].dest  = (int *)malloc(deg * sizeof(int));
        graph[i].count = deg;
        for (int j = 0; j < deg; j++) {
            int target;
            do { target = rand() % n; } while (target == i);
            graph[i].dest[j] = target;
        }
    }
}

/* ── Convert CSR → CSC ──────────────────────────────────────── */
/*
 * Builds the transposed (incoming-edge) representation.
 * Step 1: count how many incoming edges each node has → col_ptr
 * Step 2: prefix-sum col_ptr to get start offsets
 * Step 3: fill row_idx by iterating CSR edges
 */
CSCGraph build_csc(int n, OutEdges *csr) {
    CSCGraph csc;

    /* count total edges */
    int total = 0;
    for (int i = 0; i < n; i++) {
        total += csr[i].count;
    }
    csc.total_edges = total;

    csc.col_ptr = (int *)calloc(n + 1, sizeof(int));
    csc.row_idx = (int *)malloc(total  * sizeof(int));

    /* pass 1: count in-degree of each node */
    for (int i = 0; i < n; i++)
        for (int j = 0; j < csr[i].count; j++)
            csc.col_ptr[csr[i].dest[j] + 1]++;

    /* pass 2: prefix sum → start offsets */
    for (int i = 1; i <= n; i++)
        csc.col_ptr[i] += csc.col_ptr[i - 1];

    /* pass 3: fill row_idx (use col_ptr as running cursor) */
    int *cursor = (int *)malloc(n * sizeof(int));
    memcpy(cursor, csc.col_ptr, n * sizeof(int));

    for (int i = 0; i < n; i++)
        for (int j = 0; j < csr[i].count; j++) {
            int dest = csr[i].dest[j];
            csc.row_idx[cursor[dest]++] = i;
        }

    free(cursor);
    return csc;
}

/* ── Free helpers ───────────────────────────────────────────── */
void free_csr(int n, OutEdges *graph) {
    for (int i = 0; i < n; i++)
        if (graph[i].dest) free(graph[i].dest);
}

void free_csc(CSCGraph *csc) {
    free(csc->col_ptr);
    free(csc->row_idx);
}

/* ── OpenMP PageRank (pull / CSC model) ─────────────────────── */

int pagerank_omp(int n,
                 OutEdges  *csr,
                 CSCGraph  *csc,
                 double    *rank,
                 int        num_threads)
{
    omp_set_num_threads(num_threads);

    double *new_rank   = (double *)malloc(n * sizeof(double));
    double *out_degree = (double *)malloc(n * sizeof(double)); /* stored as double to avoid int division */

    /* Pre-compute out-degrees (serial, done once) */
    for (int i = 0; i < n; i++)
        out_degree[i] = (double)csr[i].count;

    /* Uniform initialisation */
    double init = 1.0 / n;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        rank[i] = init;

    int converged_at = MAX_ITER;

    for (int iter = 0; iter < MAX_ITER; iter++) {

        /* ── Step 1: dangling sum (parallel reduction) ── */
        double dangling_sum = 0.0;

        #pragma omp parallel for reduction(+:dangling_sum) schedule(static)
        for (int i = 0; i < n; i++)
            if (out_degree[i] == 0.0)
                dangling_sum += rank[i];

        /* ── Step 2: base teleportation score ── */
        double base = (1.0 - DAMPING) / n + DAMPING * dangling_sum / n;

        /* ── Step 3: pull-based rank update (embarrassingly parallel) ──
         *
         * Each thread handles a contiguous block of destination nodes.
         * For node i, it iterates over all incoming neighbours (from CSC)
         * and accumulates their normalised rank contribution.
         * No two threads touch the same new_rank[i] — zero conflicts.
         */
        #pragma omp parallel for schedule(dynamic, 64)
        for (int i = 0; i < n; i++) {
            double sum = base;
            for (int e = csc->col_ptr[i]; e < csc->col_ptr[i + 1]; e++) {
                int src = csc->row_idx[e];
                if (out_degree[src] > 0.0)
                    sum += DAMPING * rank[src] / out_degree[src];
            }
            new_rank[i] = sum;
        }

        /* ── Step 4: convergence check (parallel reduction) ── */
        double diff = 0.0;

        #pragma omp parallel for reduction(+:diff) schedule(static)
        for (int i = 0; i < n; i++)
            diff += fabs(new_rank[i] - rank[i]);

        /* ── Step 5: swap buffers (parallel loop) ── */
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++)
            rank[i] = new_rank[i];

        if (diff < TOLERANCE) {
            converged_at = iter + 1;
            break;
        }
    }

    free(new_rank);
    free(out_degree);
    return converged_at;
}

/* ── Main ───────────────────────────────────────────────────── */
int main(int argc, char *argv[]) {

    /* Accept thread count as optional CLI argument
     * Usage: ./pagerank_omp 8   (defaults to OMP_NUM_THREADS or 1) */
    int num_threads = 1;
    if (argc >= 2) {
        num_threads = atoi(argv[1]);
        if (num_threads < 1) num_threads = 1;
    } else {
        num_threads = omp_get_max_threads();
    }

    int n = NUM_NODES;

    printf("=== OpenMP Parallel PageRank ===\n");
    printf("Nodes       : %d\n", n);
    printf("Avg Degree  : %d\n", AVG_DEGREE);
    printf("Threads     : %d\n", num_threads);
    printf("Damping     : %.2f\n", DAMPING);
    printf("Tolerance   : %.0e\n\n", TOLERANCE);

    /* ── Build graph ── */
    OutEdges *csr = (OutEdges *)malloc(n * sizeof(OutEdges));
    printf("Generating graph...\n");
    generate_graph(n, csr);

    printf("Building CSC (transposed) graph...\n");
    CSCGraph csc = build_csc(n, csr);
    printf("Total edges : %d\n\n", csc.total_edges);

    /* ── Run PageRank ── */
    double *rank = (double *)malloc(n * sizeof(double));

    printf("Running OpenMP PageRank with %d thread(s)...\n", num_threads);
    double t_start = get_time_ms();
    int iters = pagerank_omp(n, csr, &csc, rank, num_threads);
    double t_end = get_time_ms();

    double elapsed = t_end - t_start;

    printf("Converged after %d iterations\n", iters);
    printf("Execution time : %.4f ms\n\n", elapsed);

    /* ── Top 10 results ── */
    printf("Top 10 nodes by PageRank:\n");
    printf("%-8s %-14s\n", "Node", "Rank");
    printf("-------- --------------\n");

    double *rank_copy = (double *)malloc(n * sizeof(double));
    memcpy(rank_copy, rank, n * sizeof(double));

    for (int k = 0; k < 10; k++) {
        double best = -1.0; int best_node = 0;
        for (int i = 0; i < n; i++)
            if (rank_copy[i] > best) { best = rank_copy[i]; best_node = i; }
        printf("%-8d %.10f\n", best_node, best);
        rank_copy[best_node] = -1.0;
    }

    /* ── Verify rank sum ── */
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += rank[i];
    printf("\nRank sum : %.8f  (expected ~1.0)\n", sum);

    /* ── CSV-friendly benchmark line (easy to copy into spreadsheet) ── */
    printf("\n[BENCHMARK] threads=%d  time_ms=%.4f  iterations=%d\n",
           num_threads, elapsed, iters);

    /* ── Cleanup ── */
    free_csr(n, csr);
    free_csc(&csc);
    free(csr);
    free(rank);
    free(rank_copy);

    return EXIT_SUCCESS;
}
