CC      = gcc
CFLAGS  = -O2 -lm
TARGET  = pagerank_serial
SRC     = pagerank_serial.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC)

clean:
	rm -f $(TARGET)
