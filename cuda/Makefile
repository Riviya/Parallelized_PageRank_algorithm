NVCC    = nvcc
NVFLAGS = -O2
TARGET  = pagerank_cuda
SRC     = pagerank_cuda.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVFLAGS) -o $(TARGET) $(SRC)

clean:
	rm -f $(TARGET)
