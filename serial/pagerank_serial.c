/*
 * pagerank_serial.c
 * Serial PageRank Implementation — SE3082 Parallel Computing Assignment 03
 *
 * Algorithm : PageRank with dangling node handling and teleportation
 * Graph     : Randomly generated for benchmarking (configurable size)
 * Author    : A A R A I Perera - IT23746350
 *
 * Compile   : gcc -O2 -o pagerank_serial pagerank_serial.c -lm
 * Run       : ./pagerank_serial
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

/* ─── Configuration ─────────────────────────────────────────── */
#define NUM_NODES   1000000   /* graph size — change for benchmarking  */
#define AVG_DEGREE  10      /* average outgoing edges per node        */
#define MAX_ITER    100     /* maximum PageRank iterations            */
#define DAMPING     0.85    /* standard damping factor                */
#define TOLERANCE   1e-6    /* L1 convergence threshold               */
/* ─────────────────────────────────────────────────────────────── */

/* CSR (Compressed Sparse Row) graph representation.
 * graph[i].dest  = array of destination node indices
 * graph[i].count = number of outgoing edges from node i            */
typedef struct {
    int *dest;
    int  count;
} OutEdges;

/* ── Timing helper ──────────────────────────────────────────── */
double get_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* ── Random graph generator ─────────────────────────────────── */
/*
 * Generates a reproducible random directed graph.
 * Each node gets between 1 and (2 * AVG_DEGREE) outgoing edges.
 * One node is intentionally left with 0 edges (dangling node test).
 */
void generate_graph(int n, OutEdges *graph) {
    srand(42); /* fixed seed → reproducible results */

    for (int i = 0; i < n; i++) {
        /* node n-1 is a dangling node (no outgoing edges) */
        if (i == n - 1) {
            graph[i].dest  = NULL;
            graph[i].count = 0;
            continue;
        }

        int deg = (rand() % (AVG_DEGREE * 2)) + 1;
        graph[i].dest = (int *)malloc(deg * sizeof(int));
        if (!graph[i].dest) {
            fprintf(stderr, "Memory allocation failed at node %d\n", i);
            exit(EXIT_FAILURE);
        }
        graph[i].count = deg;

        for (int j = 0; j < deg; j++) {
            int target;
            do {
                target = rand() % n;
            } while (target == i); /* no self-loops */
            graph[i].dest[j] = target;
        }
    }
}

/* ── Free graph memory ──────────────────────────────────────── */
void free_graph(int n, OutEdges *graph) {
    for (int i = 0; i < n; i++)
        if (graph[i].dest != NULL)
            free(graph[i].dest);
}

/* ── Core PageRank algorithm ─────────────────────────────────── */

int pagerank(int n, OutEdges *graph, double *rank) {
    double *new_rank = (double *)malloc(n * sizeof(double));
    if (!new_rank) {
        fprintf(stderr, "Memory allocation failed for new_rank\n");
        exit(EXIT_FAILURE);
    }

    /* Initialise uniformly */
    double init = 1.0 / n;
    for (int i = 0; i < n; i++)
        rank[i] = init;

    int converged_at = MAX_ITER;

    for (int iter = 0; iter < MAX_ITER; iter++) {

        /* Step 1: sum rank of dangling nodes (no outgoing edges) */
        double dangling_sum = 0.0;
        for (int i = 0; i < n; i++)
            if (graph[i].count == 0)
                dangling_sum += rank[i];

        /* Step 2: base score = teleportation + dangling redistribution */
        double base = (1.0 - DAMPING) / n + DAMPING * dangling_sum / n;
        for (int i = 0; i < n; i++)
            new_rank[i] = base;

        /* Step 3: distribute rank along outgoing edges (push model) */
        for (int i = 0; i < n; i++) {
            if (graph[i].count == 0) continue;
            double contrib = DAMPING * rank[i] / graph[i].count;
            for (int j = 0; j < graph[i].count; j++)
                new_rank[graph[i].dest[j]] += contrib;
        }

        /* Step 4: check convergence (L1 norm) */
        double diff = 0.0;
        for (int i = 0; i < n; i++)
            diff += fabs(new_rank[i] - rank[i]);

        memcpy(rank, new_rank, n * sizeof(double));

        if (diff < TOLERANCE) {
            converged_at = iter + 1;
            break;
        }
    }

    free(new_rank);
    return converged_at;
}

/* ── Main ───────────────────────────────────────────────────── */
int main(void) {
    int n = NUM_NODES;

    printf("=== Serial PageRank ===\n");
    printf("Nodes      : %d\n", n);
    printf("Avg Degree : %d\n", AVG_DEGREE);
    printf("Damping    : %.2f\n", DAMPING);
    printf("Tolerance  : %.0e\n", TOLERANCE);
    printf("Max Iter   : %d\n\n", MAX_ITER);

    /* Allocate graph */
    OutEdges *graph = (OutEdges *)malloc(n * sizeof(OutEdges));
    if (!graph) {
        fprintf(stderr, "Memory allocation failed for graph\n");
        return EXIT_FAILURE;
    }

    /* Generate graph */
    printf("Generating random graph...\n");
    double t0 = get_time_ms();
    generate_graph(n, graph);
    double t1 = get_time_ms();
    printf("Graph generated in %.2f ms\n\n", t1 - t0);

    /* Run PageRank */
    double *rank = (double *)malloc(n * sizeof(double));
    if (!rank) {
        fprintf(stderr, "Memory allocation failed for rank\n");
        return EXIT_FAILURE;
    }

    printf("Running PageRank...\n");
    double t2 = get_time_ms();
    int iters = pagerank(n, graph, rank);
    double t3 = get_time_ms();

    double elapsed = t3 - t2;
    printf("Converged after %d iterations\n", iters);
    printf("Execution time: %.4f ms\n\n", elapsed);

    /* Print top 10 nodes by rank */
    printf("Top 10 nodes by PageRank:\n");
    printf("%-8s %-12s\n", "Node", "Rank");
    printf("-------- ------------\n");

    /* Simple selection for top 10 — fine for reporting */
    for (int k = 0; k < 10; k++) {
        double max_rank = -1.0;
        int    max_node = 0;
        for (int i = 0; i < n; i++) {
            if (rank[i] > max_rank) {
                max_rank = rank[i];
                max_node = i;
            }
        }
        printf("%-8d %.8f\n", max_node, max_rank);
        rank[max_node] = -1.0; /* mark as printed */
    }

    /* Verify rank sum ≈ 1.0
     * (re-run pagerank to restore rank values first) */
    free(rank);
    rank = (double *)malloc(n * sizeof(double));
    pagerank(n, graph, rank);

    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += rank[i];
    printf("\nRank sum: %.8f (expected ~1.0)\n", sum);
    printf("Execution time (for benchmarking): %.4f ms\n", elapsed);

    /* Cleanup */
    free_graph(n, graph);
    free(graph);
    free(rank);

    return EXIT_SUCCESS;
}
