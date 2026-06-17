CC      = gcc
CFLAGS  = -O2 -fopenmp -lm
TARGET  = pagerank_omp
SRC     = pagerank_omp.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC)

# Run with 1, 2, 4, 8, 16 threads (for benchmarking)
benchmark:
	@echo "--- Benchmarking OpenMP PageRank ---"
	@for t in 1 2 4 8 16; do \
		./$(TARGET) $$t; \
	done

clean:
	rm -f $(TARGET)
