# lattice-ml — Zero-dependency Zig 0.17 + Metal (+ iOS & CUDA SM 8.9/12.0) Makefile
SDK := $(shell xcrun --show-sdk-path)
IOS_SDK := $(shell xcrun --sdk iphoneos --show-sdk-path 2>/dev/null)
CUDA_CLANG ?= $(shell command -v /opt/homebrew/opt/llvm@22/bin/clang++ || command -v clang++)

.PHONY: all clean test cuda-ptx ios-lib

all: lattice

metal_compute.o: src/metal_compute.m src/metal_compute.h
	clang -O3 -fobjc-arc -isysroot $(SDK) -c src/metal_compute.m -o metal_compute.o

lattice.o: src/main.zig $(wildcard src/*.zig src/backend/*.zig src/weights/*.zig) src/kernels/lattice.metal
	zig build-obj -O ReleaseFast src/main.zig -femit-bin=lattice.o

lattice: lattice.o metal_compute.o
	clang -O3 -isysroot $(SDK) lattice.o metal_compute.o \
		-framework Metal -framework MetalPerformanceShaders -framework Foundation -o lattice

ios-lib: ios/LatticeApp/Lib/liblattice_ios.a
ios/LatticeApp/Lib/liblattice_ios.a: src/c_api.zig src/lattice.h src/metal_compute.m src/metal_compute.h $(wildcard src/*.zig src/backend/*.zig src/weights/*.zig) src/kernels/lattice.metal
	mkdir -p ios/LatticeApp/Lib
	zig build-obj -O ReleaseFast -target aarch64-ios -femit-bin=ios/LatticeApp/Lib/lattice_ios.o src/c_api.zig
	clang -O3 -fobjc-arc -target arm64-apple-ios18.0 -isysroot $(IOS_SDK) -c src/metal_compute.m -o ios/LatticeApp/Lib/metal_compute_ios.o
	libtool -static -o $@ ios/LatticeApp/Lib/lattice_ios.o ios/LatticeApp/Lib/metal_compute_ios.o

cuda-ptx: dist/cuda/router_sm89.ptx
dist/cuda/router_sm89.ptx: src/cuda/compute.cu $(wildcard src/cuda/*.cuh src/cuda/*.h src/cuda/router.cu)
	mkdir -p dist/cuda
	$(CUDA_CLANG) -x cuda --cuda-device-only -nocudainc -nocudalib --cuda-gpu-arch=sm_89 -Xclang -target-feature -Xclang +ptx80 -O3 -S $< -o $@

test:
	zig test -lc src/backend/backend.zig
	zig test -lc src/tokenizer.zig
	zig test -lc src/safetensors.zig
	zig test -lc src/http_server.zig

clean:
	rm -f lattice lattice.o metal_compute.o
