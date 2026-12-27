// Linux x86-64 CUDA Driver API subset. Load at runtime so the cross-build
// requires neither a CUDA SDK nor a link-time driver stub.
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

typedef uint64_t DevPtr;
typedef struct CUctx_st *Context;
typedef struct CUstream_st *Stream;
typedef struct CUevent_st *Event;
typedef struct CUmod_st *Module;
typedef struct CUgraph_st *Graph;
typedef struct CUgraphExec_st *GraphExec;
typedef struct CUfunc_st *Kernel;
#define DRIVER_API(F) \
 F(cuInit, unsigned) \
 F(cuDeviceGet, int *, int) \
 F(cuDeviceGetName, char *, int, int) \
 F(cuDeviceTotalMem_v2, size_t *, int) \
 F(cuCtxCreate_v2, Context *, unsigned, int) \
 F(cuCtxSetCurrent, Context) \
 F(cuCtxDestroy_v2, Context) \
 F(cuMemGetInfo_v2, size_t *, size_t *) \
 F(cuMemAlloc_v2, DevPtr *, size_t) \
 F(cuMemsetD8_v2, DevPtr, unsigned char, size_t) \
 F(cuMemFree_v2, DevPtr) \
 F(cuMemHostAlloc, void **, size_t, unsigned) \
 F(cuMemFreeHost, void *) \
 F(cuMemcpyHtoD_v2, DevPtr, const void *, size_t) \
 F(cuMemcpyHtoDAsync_v2, DevPtr, const void *, size_t, Stream) \
 F(cuMemcpyDtoHAsync_v2, void *, DevPtr, size_t, Stream) \
 F(cuEventCreate, Event *, unsigned) \
 F(cuEventDestroy_v2, Event) \
 F(cuEventRecord, Event, Stream) \
 F(cuEventElapsedTime, float *, Event, Event) \
 F(cuStreamBeginCapture_v2, Stream, int) \
 F(cuStreamEndCapture, Stream, Graph *) \
 F(cuGraphInstantiateWithFlags, GraphExec *, Graph, unsigned long long) \
 F(cuGraphLaunch, GraphExec, Stream) \
 F(cuGraphDestroy, Graph) \
 F(cuGraphExecDestroy, GraphExec) \
 F(cuStreamCreate, Stream *, unsigned) \
 F(cuStreamSynchronize, Stream) \
 F(cuStreamDestroy_v2, Stream) \
 F(cuModuleLoadData, Module *, const void *) \
 F(cuModuleUnload, Module) \
 F(cuModuleGetFunction, Kernel *, Module, const char *) \
 F(cuLaunchKernel, Kernel, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, Stream, void **, void **)

typedef struct {
    void *lib;
#define DECLARE(name, ...) int (*name)(__VA_ARGS__);
    DRIVER_API(DECLARE)
#undef DECLARE
} Driver;

#ifdef INK_CUDA_TEST_DRIVER
static int load_driver(Driver *);
#else
static int load_driver(Driver *d) {
#ifdef _WIN32
    HMODULE lib = LoadLibraryA("nvcuda.dll");
    d->lib = (void *)lib;
    if (!lib) { fprintf(stderr, "CUDA driver: failed to load nvcuda.dll\n"); return 0; }
#define LOAD(name, ...) if (!(*(void **)&d->name = (void *)GetProcAddress(lib, #name))) { \
    fprintf(stderr, "CUDA symbol %s unavailable\n", #name); \
    FreeLibrary(lib); d->lib = NULL; return 0; }
    DRIVER_API(LOAD)
#undef LOAD
    return 1;
#else
    d->lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!d->lib) { fprintf(stderr, "CUDA driver: %s\n", dlerror()); return 0; }
#define LOAD(name, ...) if (!(d->name = dlsym(d->lib, #name))) { \
    fprintf(stderr, "CUDA symbol %s unavailable\n", #name); \
    dlclose(d->lib); d->lib = NULL; return 0; }
    DRIVER_API(LOAD)
#undef LOAD
    return 1;
#endif
}
#endif
