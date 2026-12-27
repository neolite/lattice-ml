# lattice-ml — Zero-dependency Zig 0.17 + Metal (+ CUDA SM 8.9) Makefile
SDK := $(shell xcrun --show-sdk-path)

.PHONY: all clean test

all: lattice

metal_compute.o: src/metal_compute.m src/metal_compute.h
	clang -O3 -fobjc-arc -isysroot $(SDK) -c src/metal_compute.m -o metal_compute.o

lattice.o: src/main.zig $(wildcard src/*.zig src/backend/*.zig src/weights/*.zig) src/kernels/lattice.metal
	zig build-obj -O ReleaseFast src/main.zig -femit-bin=lattice.o

lattice: lattice.o metal_compute.o
	clang -O3 -isysroot $(SDK) lattice.o metal_compute.o \
		-framework Metal -framework MetalPerformanceShaders -framework Foundation -o lattice

test:
	zig test -lc src/backend/backend.zig
	zig test -lc src/tokenizer.zig
	zig test -lc src/safetensors.zig
	zig test -lc src/http_server.zig

clean:
	rm -f lattice lattice.o metal_compute.o
