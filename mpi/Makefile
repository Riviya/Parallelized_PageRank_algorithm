CC      = mpicc
CFLAGS  = -O2 -lm
TARGET  = pagerank_mpi
SRC     = pagerank_mpi.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC)

# Run benchmark sweep: 1, 2, 4, 8, 16 processes
benchmark:
	@echo "--- Benchmarking MPI PageRank ---"
	@for p in 1 2 4 8 16; do \
		mpirun -np $$p ./$(TARGET); \
	done

clean:
	rm -f $(TARGET)
