/*
 * pagerank_mpi.c
 * MPI Parallel PageRank Implementation — SE3082 Parallel Computing Assignment 03
 *
 * Algorithm  : PageRank with dangling node handling and teleportation
 * Strategy   : Row-partitioned graph distribution — each MPI process owns
 *              a contiguous block of nodes (rows). Each process computes
 *              local rank contributions, then MPI_Allreduce synchronises
 *              the full rank vector across all processes every iteration.
 *
 * Author     : A A R A I Perera - IT23746350
 *
 * Compile    : mpicc -O2 -o pagerank_mpi pagerank_mpi.c -lm
 * Run        : mpirun -np 4 ./pagerank_mpi
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <mpi.h>

/* ─── Configuration ─────────────────────────────────────────── */
#define NUM_NODES   1000000   /* must match serial/OpenMP for comparison */
#define AVG_DEGREE  10      /* average outgoing edges per node         */
#define MAX_ITER    100     /* maximum PageRank iterations             */
#define DAMPING     0.85    /* standard damping factor                 */
#define TOLERANCE   1e-6    /* L1 convergence threshold                */
/* ─────────────────────────────────────────────────────────────── */


/* CSR outgoing edge list */
typedef struct {
    int *dest;
    int  count;
} OutEdges;

/* ── Timing helper (wall clock) ─────────────────────────────── */
double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* ── Graph generator (identical seed to serial/OpenMP) ──────── */
/*
 * ALL processes call this — each builds the full graph locally.
 * This avoids a large MPI_Scatter of variable-length edge lists
 * which requires complex serialization. For a real distributed
 * system you would read from file; for this assignment generating
 * with a fixed seed on each process is equivalent and simpler.
 */
void generate_graph(int n, OutEdges *graph) {
    srand(42);
    for (int i = 0; i < n; i++) {
        if (i == n - 1) {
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

/* ── Free graph ─────────────────────────────────────────────── */
void free_graph(int n, OutEdges *graph) {
    for (int i = 0; i < n; i++)
        if (graph[i].dest) free(graph[i].dest);
}

/* ── MPI PageRank ───────────────────────────────────────────── */
/*
 * Parameters:
 *   n           total number of nodes
 *   graph       full CSR graph (all processes have a copy)
 *   rank        output rank array (size n), filled on all processes
 *   rank_id     this process's MPI rank
 *   num_procs   total number of MPI processes
 *
 * Returns: iteration count at convergence
 */
int pagerank_mpi(int n, OutEdges *graph, double *rank,
                 int rank_id, int num_procs)
{
    /* ── Partition: determine which nodes this process owns ── */
    int chunk     = n / num_procs;
    int local_start = rank_id * chunk;
    int local_end;

    /* Last process takes any remainder nodes */
    if (rank_id == num_procs - 1)
        local_end = n;
    else
        local_end = local_start + chunk;

    int local_n = local_end - local_start;

    /* ── Allocate working arrays ── */
    double *new_rank      = (double *)calloc(n, sizeof(double));
    double *local_contrib = (double *)calloc(n, sizeof(double));
    double *out_degree    = (double *)malloc(n * sizeof(double));

    if (!new_rank || !local_contrib || !out_degree) {
        fprintf(stderr, "[Rank %d] Memory allocation failed\n", rank_id);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Pre-compute out-degrees for all nodes (same on all processes) */
    for (int i = 0; i < n; i++)
        out_degree[i] = (double)graph[i].count;

    /* ── Uniform initialisation ── */
    double init = 1.0 / n;
    for (int i = 0; i < n; i++)
        rank[i] = init;

    int converged_at = MAX_ITER;

    /* ════════════════════════════════════════════════════════
     * MAIN ITERATION LOOP
     * ════════════════════════════════════════════════════════ */
    for (int iter = 0; iter < MAX_ITER; iter++) {

        /* ── Step 1: local dangling sum
         *
         * Each process sums dangling rank only for ITS nodes.
         * MPI_Allreduce(SUM) gives every process the global total.
         */
        double local_dangling = 0.0;
        for (int i = local_start; i < local_end; i++)
            if (out_degree[i] == 0.0)
                local_dangling += rank[i];

        double global_dangling = 0.0;
        MPI_Allreduce(&local_dangling, &global_dangling,
                      1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        /* ── Step 2: compute base teleportation score ── */
        double base = (1.0 - DAMPING) / n
                    + DAMPING * global_dangling / n;

        /* ── Step 3: build local contribution array (push model)
         *
         */
        memset(local_contrib, 0, n * sizeof(double));

        /* Base teleportation — each process sets only its own slice
         * (avoids double-counting when Allreduce sums across processes) */
        for (int i = local_start; i < local_end; i++)
            local_contrib[i] = base;

        /* Push rank along outgoing edges of owned nodes */
        for (int i = local_start; i < local_end; i++) {
            if (out_degree[i] == 0.0) continue;
            double contrib = DAMPING * rank[i] / out_degree[i];
            for (int j = 0; j < graph[i].count; j++)
                local_contrib[graph[i].dest[j]] += contrib;
        }

        /* ── Step 4: global reduction — sum all partial contributions
         *
         * MPI_Allreduce with MPI_SUM adds up local_contrib from every
         * process and stores the result in new_rank on ALL processes.
         * After this call, every process has the complete updated rank.
         */
        MPI_Allreduce(local_contrib, new_rank,
                      n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        /* ── Step 5: local convergence contribution
         *
         * Each process computes diff only for its slice.
         * Global L1 diff = sum of all local diffs.
         */
        double local_diff = 0.0;
        for (int i = local_start; i < local_end; i++)
            local_diff += fabs(new_rank[i] - rank[i]);

        double global_diff = 0.0;
        MPI_Allreduce(&local_diff, &global_diff,
                      1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        /* ── Step 6: update rank vector (all processes, full array) ── */
        memcpy(rank, new_rank, n * sizeof(double));

        /* ── Step 7: convergence check (same result on all processes) ── */
        if (global_diff < TOLERANCE) {
            converged_at = iter + 1;
            break;
        }
    }

    free(new_rank);
    free(local_contrib);
    free(out_degree);

    return converged_at;
}

/* ── Main ───────────────────────────────────────────────────── */
int main(int argc, char *argv[]) {

    MPI_Init(&argc, &argv);

    int rank_id, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_id);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    int n = NUM_NODES;

    /* ── Only rank 0 prints headers ── */
    if (rank_id == 0) {
        printf("=== MPI Parallel PageRank ===\n");
        printf("Nodes      : %d\n", n);
        printf("Avg Degree : %d\n", AVG_DEGREE);
        printf("Processes  : %d\n", num_procs);
        printf("Damping    : %.2f\n", DAMPING);
        printf("Tolerance  : %.0e\n\n", TOLERANCE);
    }

    /* ── All processes generate the same graph ── */
    OutEdges *graph = (OutEdges *)malloc(n * sizeof(OutEdges));
    if (!graph) {
        fprintf(stderr, "[Rank %d] Graph malloc failed\n", rank_id);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    generate_graph(n, graph);

    /* ── Barrier: ensure all processes are ready before timing ── */
    MPI_Barrier(MPI_COMM_WORLD);

    double *rank_vec = (double *)malloc(n * sizeof(double));
    if (!rank_vec) {
        fprintf(stderr, "[Rank %d] rank_vec malloc failed\n", rank_id);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* ── Run PageRank ── */
    if (rank_id == 0) printf("Running MPI PageRank with %d process(es)...\n", num_procs);

    double t_start = get_time_ms();
    int iters = pagerank_mpi(n, graph, rank_vec, rank_id, num_procs);
    double t_end = get_time_ms();

    double elapsed = t_end - t_start;

    /* ── Only rank 0 prints results ── */
    if (rank_id == 0) {
        printf("Converged after %d iterations\n", iters);
        printf("Execution time : %.4f ms\n\n", elapsed);

        /* Top 10 */
        printf("Top 10 nodes by PageRank:\n");
        printf("%-8s %-14s\n", "Node", "Rank");
        printf("-------- --------------\n");

        double *rank_copy = (double *)malloc(n * sizeof(double));
        memcpy(rank_copy, rank_vec, n * sizeof(double));

        for (int k = 0; k < 10; k++) {
            double best = -1.0; int best_node = 0;
            for (int i = 0; i < n; i++)
                if (rank_copy[i] > best) { best = rank_copy[i]; best_node = i; }
            printf("%-8d %.10f\n", best_node, best);
            rank_copy[best_node] = -1.0;
        }
        free(rank_copy);

        /* Rank sum verification */
        double sum = 0.0;
        for (int i = 0; i < n; i++) sum += rank_vec[i];
        printf("\nRank sum : %.8f  (expected ~1.0)\n", sum);

        /* CSV-friendly benchmark line */
        printf("\n[BENCHMARK] processes=%d  time_ms=%.4f  iterations=%d\n",
               num_procs, elapsed, iters);
    }

    /* ── Cleanup ── */
    free_graph(n, graph);
    free(graph);
    free(rank_vec);

    MPI_Finalize();
    return EXIT_SUCCESS;
}
