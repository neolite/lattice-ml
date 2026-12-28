// Single submitting thread, one stream and one outstanding command per device.
#include "driver.h"
#include "rows.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MIB (1024ull * 1024)
#ifdef INK_Q4_ROUTES
// The isolated trace binary maps a single 370 MiB block-zero expert bank.
#define PIN_LIMIT (400 * MIB)
#else
#define PIN_LIMIT (64 * MIB)
#endif
#define RESERVE (1024 * MIB)
#define MAX_BATCH 256u
#define SCORE_BYTES (MAX_BATCH * 128u * sizeof(float) + sizeof(LiveRows))

extern const char *ink_router_ptx(void);
typedef struct {
    char name[128];
    uint64_t budget, allocated;
    uint32_t nvfp4, q8, bf16;
} DeviceInfo;
typedef struct Device Device;
typedef struct Buffer {
    Device *owner;
    struct Buffer *next;
    DevPtr gpu;
    void *host;
    size_t size;
    int immutable;
    uint64_t written;
    size_t start, end;
} Buffer;
typedef struct {
    Device *d;
    int error, committed;
    double start;
    DecodeRows rows;
    LiveRows live;
    MoeFinish finish;
    Buffer *finish_out;
    size_t finish_offset;
    unsigned finish_width, finish_batch;
    int capturing;
    Buffer *banks[4][12];
} Command;
struct Device {
    Driver api;
    Context ctx;
    Stream stream;
    Module module;
    GraphExec graphs[4];
    size_t graph_readback[4];
    unsigned long long replays[4];
    int graphs_disabled;
    Kernel moe_plan, tensor_gu, grouped_gu, grouped_down, grouped_reduce;
    int group_moe, fuse_moe;
    unsigned force_group, tensor_moe;
    Kernel gguf_single, gguf_projection, gguf_q4k, gguf_gu, gguf_down;
    Kernel greedy, state_mix, controller_down, controller_blend, controller_norm, post_conv;
    Kernel queries, kv, rope, attention, attn_split, attn_merge;
    DevPtr attn_split_buf;
    double freq[64];
    float base;
    Kernel scores, top8, gemv, gemm_q8_t8, norm, swiglu, gu, down, rms_gemv;
    Kernel vq4d_in, vq4d_gu, vq4d_mid, vq4d_dn, vq4d_out;
    Kernel vq4d9b_gu, vq4d9b_dn, vq4d10b_gu, vq4d10b_dn, vq8du8_gu, vq8du8_dn, vq8d11b_gu, vq8d11b_dn, vq4d12b_gu, vq4d12b_dn;
    size_t readback;
    uint64_t sequence;
    Event begin, end;
    int timed;
    DevPtr scratch;
    size_t limit, used, pinned;
    Buffer *buffers;
    Command cmd;
    int profile_enabled, profile_step;
    unsigned profile_count;
    double profile_start, prep_ms, submit_ms, wait_ms;
};

double ink_cuda_now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec * 1e-6;
}

uint64_t ink_cuda_device_wired_max(void) {
    Driver api = {0};
    if (!load_driver(&api)) return 0;
    int device;
    size_t total = 0;
    if (!api.cuInit(0) && !api.cuDeviceGet(&device, 0))
        api.cuDeviceTotalMem_v2(&total, device);
    if (api.lib) {
#ifdef _WIN32
        FreeLibrary((HMODULE)api.lib);
#else
        dlclose(api.lib);
#endif
    }
    return total;
}

static void release(Device *d, Buffer *b) {
    d->api.cuMemFree_v2(b->gpu);
    if (b->host) {
        d->api.cuMemFreeHost(b->host);
        d->pinned -= b->size;
    }
    d->used -= b->size;
    free(b);
}

static void clear_graphs(Device *d) {
    for (unsigned i=0;i<4;i++) if (d->graphs[i]) {
        d->api.cuGraphExecDestroy(d->graphs[i]);
        d->graphs[i]=NULL;
    }
}

void ink_cuda_destroy(Device *d) {
    if (!d) return;
    if (d->ctx) {
        d->api.cuCtxSetCurrent(d->ctx);
        if (d->stream) d->api.cuStreamSynchronize(d->stream);
        clear_graphs(d);
        while (d->buffers) {
            Buffer *b = d->buffers;
            d->buffers = b->next;
            release(d, b);
        }
        if (d->begin) d->api.cuEventDestroy_v2(d->begin);
        if (d->end) d->api.cuEventDestroy_v2(d->end);
        if (d->scratch) d->api.cuMemFree_v2(d->scratch);
        if (d->attn_split_buf) d->api.cuMemFree_v2(d->attn_split_buf);
        if (d->module) d->api.cuModuleUnload(d->module);
        if (d->stream) d->api.cuStreamDestroy_v2(d->stream);
        d->api.cuCtxDestroy_v2(d->ctx);
    }
    if (d->api.lib) {
#ifdef _WIN32
        FreeLibrary((HMODULE)d->api.lib);
#else
        dlclose(d->api.lib);
#endif
    }
    free(d);
}

static size_t available(size_t room, size_t total) {
    // On 8 GB class GPUs (e.g. RTX 4060), keep a leaner 192-256 MiB headroom so
    // ~7.1 GiB VQ4D-u8 models fit 100% resident in VRAM.
    size_t reserve = (total <= 10ull * 1024 * MIB) ? (192 * MIB) : RESERVE;
    size_t safe = room > reserve ? room - reserve : 0;
    size_t cap = (total <= 10ull * 1024 * MIB) ? (total > 256 * MIB ? total - 256 * MIB : 0) : (total - total / 8);
    return safe < cap ? safe : cap;
}

Device *ink_cuda_create(uint64_t budget, DeviceInfo *info) {
    if (!info) return NULL;
    memset(info, 0, sizeof(*info));
    Device *d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    if (!load_driver(&d->api)) goto fail;
    int device;
    size_t room, total;
#define CHECK(call) do { int rc = d->api.call; if (rc) { \
    fprintf(stderr, "CUDA %s failed (%d)\n", #call, rc); goto fail; } } while (0)
    CHECK(cuInit(0));
    CHECK(cuDeviceGet(&device, 0));
    CHECK(cuDeviceGetName(info->name, sizeof(info->name), device));
    CHECK(cuCtxCreate_v2(&d->ctx, 0, device));
    CHECK(cuStreamCreate(&d->stream, 1));
    CHECK(cuModuleLoadData(&d->module, ink_router_ptx()));
    CHECK(cuModuleGetFunction(&d->greedy, d->module, "greedy"));
#ifdef INK_Q4_FORWARD
    CHECK(cuModuleGetFunction(&d->swiglu, d->module, "swiglu"));
#else
    CHECK(cuModuleGetFunction(&d->state_mix, d->module, "state_mix"));
    CHECK(cuModuleGetFunction(&d->controller_down, d->module, "controller_down"));
    CHECK(cuModuleGetFunction(&d->controller_blend, d->module, "controller_blend"));
    CHECK(cuModuleGetFunction(&d->controller_norm, d->module, "controller_norm"));
    CHECK(cuModuleGetFunction(&d->post_conv, d->module, "post_conv"));
    CHECK(cuModuleGetFunction(&d->gguf_single, d->module, "gguf_single"));
    CHECK(cuModuleGetFunction(&d->gguf_projection, d->module, "gguf_projection"));
    CHECK(cuModuleGetFunction(&d->gguf_q4k, d->module, "gguf_q4k"));
    d->graphs_disabled = getenv("INKLING_CUDA_DISABLE_GRAPHS")!=NULL;
    d->fuse_moe = getenv("INKLING_CUDA_FUSE_MOE") && !strcmp(getenv("INKLING_CUDA_FUSE_MOE"),"1");
    d->group_moe = getenv("INKLING_CUDA_DISABLE_GROUPED_MOE")==NULL;
    d->force_group = getenv("INKLING_CUDA_FORCE_GROUPED_MOE")!=NULL;
    CHECK(cuModuleGetFunction(&d->moe_plan, d->module, "moe_plan"));
    const char *tensor=getenv("INKLING_CUDA_TENSOR_MOE");
    d->tensor_moe=tensor && !strcmp(tensor,"1");
    CHECK(cuModuleGetFunction(&d->tensor_gu, d->module, "tensor_gu"));
    CHECK(cuModuleGetFunction(&d->grouped_gu, d->module, "grouped_gu"));
    CHECK(cuModuleGetFunction(&d->grouped_down, d->module, "grouped_down"));
    CHECK(cuModuleGetFunction(&d->grouped_reduce, d->module, "grouped_reduce"));
    CHECK(cuModuleGetFunction(&d->gguf_gu, d->module, "gguf_gu"));
    CHECK(cuModuleGetFunction(&d->gguf_down, d->module, "gguf_down"));
    CHECK(cuModuleGetFunction(&d->queries, d->module, "ink_queries"));
    CHECK(cuModuleGetFunction(&d->kv, d->module, "ink_kv"));
    CHECK(cuModuleGetFunction(&d->rope, d->module, "draft_rope"));
    CHECK(cuModuleGetFunction(&d->attention, d->module, "ink_attention"));
    CHECK(cuModuleGetFunction(&d->attn_split, d->module, "ink_attention_splitk"));
    CHECK(cuModuleGetFunction(&d->attn_merge, d->module, "ink_attention_merge"));
    CHECK(cuModuleGetFunction(&d->scores, d->module, "router_scores"));
    CHECK(cuModuleGetFunction(&d->top8, d->module, "router_top8"));
    CHECK(cuModuleGetFunction(&d->gemv, d->module, "gemv"));
    CHECK(cuModuleGetFunction(&d->gemm_q8_t8, d->module, "gemm_q8_tile8"));
    CHECK(cuModuleGetFunction(&d->rms_gemv, d->module, "rms_gemv"));
    CHECK(cuModuleGetFunction(&d->norm, d->module, "rmsnorm"));
    CHECK(cuModuleGetFunction(&d->swiglu, d->module, "swiglu"));
    CHECK(cuModuleGetFunction(&d->gu, d->module, "expert_gu"));
    CHECK(cuModuleGetFunction(&d->down, d->module, "expert_down"));
    CHECK(cuModuleGetFunction(&d->vq4d_in, d->module, "vq4d_moe_fwht_in_f32"));
    CHECK(cuModuleGetFunction(&d->vq4d_gu, d->module, "vq4d_moe_gemv_gu_top8_f32"));
    CHECK(cuModuleGetFunction(&d->vq4d_mid, d->module, "vq4d_moe_swiglu_fwht_f32"));
    CHECK(cuModuleGetFunction(&d->vq4d_dn, d->module, "vq4d_moe_gemv_dn_top8_f32"));
    CHECK(cuModuleGetFunction(&d->vq4d_out, d->module, "vq4d_moe_fwht_out_reduce_f32"));
    CHECK(cuModuleGetFunction(&d->vq4d9b_gu, d->module, "vq4d9b_moe_gemv_gu_top8_f32"));
    CHECK(cuModuleGetFunction(&d->vq4d9b_dn, d->module, "vq4d9b_moe_gemv_dn_top8_f32"));
    CHECK(cuModuleGetFunction(&d->vq4d10b_gu, d->module, "vq4d10b_moe_gemv_gu_top8_f32"));
    CHECK(cuModuleGetFunction(&d->vq4d10b_dn, d->module, "vq4d10b_moe_gemv_dn_top8_f32"));
    CHECK(cuModuleGetFunction(&d->vq8du8_gu, d->module, "vq8du8_moe_gemv_gu_top8_f32"));
    CHECK(cuModuleGetFunction(&d->vq8du8_dn, d->module, "vq8du8_moe_gemv_dn_top8_f32"));
    CHECK(cuModuleGetFunction(&d->vq8d11b_gu, d->module, "vq8d11b_moe_gemv_gu_top8_f32"));
    CHECK(cuModuleGetFunction(&d->vq8d11b_dn, d->module, "vq8d11b_moe_gemv_dn_top8_f32"));
    CHECK(cuModuleGetFunction(&d->vq4d12b_gu, d->module, "vq4d12b_moe_gemv_gu_top8_f32"));
    CHECK(cuModuleGetFunction(&d->vq4d12b_dn, d->module, "vq4d12b_moe_gemv_dn_top8_f32"));
#endif
    CHECK(cuMemGetInfo_v2(&room, &total));
    d->profile_enabled = getenv("INKLING_CUDA_PROFILE")!=NULL;
    d->limit = available(room, total);
    if (budget && budget < d->limit) d->limit = budget;
    if (d->limit < SCORE_BYTES) goto fail;
    CHECK(cuMemAlloc_v2(&d->scratch, SCORE_BYTES));
    CHECK(cuMemAlloc_v2(&d->attn_split_buf, 4 * 24 * 8 * 130 * sizeof(float)));
    d->used = SCORE_BYTES + 4 * 24 * 8 * 130 * sizeof(float);
    info->budget = d->limit;
    info->allocated = d->used;
    return d;
fail:
    ink_cuda_destroy(d);
    return NULL;
#undef CHECK
}

uint64_t ink_cuda_wired_allocated(Device *d) { return d->used; }
uint64_t ink_cuda_pinned_bytes(Device *d) { return d->pinned; }
size_t ink_cuda_buf_len(Buffer *b) { return b->size; }
void *ink_cuda_buf_ptr(Buffer *b) {
    if (!b->host) { fputs("CUDA scratch has no CPU mapping\n", stderr); abort(); }
    // Requesting a writable mapping invalidates any previous freeze.
    b->immutable = 0;
    return b->host;
}

static Buffer *allocate(Device *d, size_t size, int mirrored) {
    if (!size || size > d->limit - d->used || (mirrored && size > PIN_LIMIT - d->pinned) ||
        d->api.cuCtxSetCurrent(d->ctx)) return NULL;
    Buffer *b = calloc(1, sizeof(*b));
    if (!b) return NULL;
    if (d->api.cuMemAlloc_v2(&b->gpu, size)) { free(b); return NULL; }
    if (d->api.cuMemsetD8_v2(b->gpu, 0, size)) {
        d->api.cuMemFree_v2(b->gpu);
        free(b);
        return NULL;
    }
    if (mirrored && d->api.cuMemHostAlloc(&b->host, size, 0)) {
        d->api.cuMemFree_v2(b->gpu);
        free(b);
        return NULL;
    }
    if (mirrored && b->host) memset(b->host, 0, size);
    b->size = size;
    b->owner = d;
    b->next = d->buffers;
    d->buffers = b;
    d->used += size;
    if (mirrored) d->pinned += size;
    return b;
}

Buffer *ink_cuda_alloc_buf(Device *d, size_t size, const char *tag) {
    (void)tag;
    return allocate(d, size, 1);
}

// Scratch has no host mapping. Callers must initialize it on device.
Buffer *ink_cuda_alloc_scratch(Device *d, size_t size) {
    return allocate(d, size, 0);
}

size_t ink_cuda_readback_bytes(Device *d) { return d->readback; }

void ink_cuda_free_buf(Device *d, Buffer *b) {
    if (!b || b->owner != d || d->api.cuCtxSetCurrent(d->ctx)) return;
    if (d->cmd.d && d->api.cuStreamSynchronize(d->stream)) return;
    Buffer **link = &d->buffers;
    while (*link && *link != b) link = &(*link)->next;
    if (*link) { clear_graphs(d); *link = b->next; release(d, b); }
}

// Call after filling read-only weights. Do not mutate a retained mapping
// afterwards. Reacquire buf_ptr before changing the contents.
int ink_cuda_freeze(Buffer *b) {
    Device *d = b->owner;
    if (!b->host || d->cmd.d || d->api.cuCtxSetCurrent(d->ctx)) return -1;
    int rc = d->api.cuMemcpyHtoDAsync_v2(b->gpu, b->host, b->size, d->stream);
    if (!rc) rc = d->api.cuStreamSynchronize(d->stream);
    b->immutable = !rc;
    return rc;
}

// Profile warmed single-row decode only. Submission and GPU work overlap.
void ink_cuda_profile_step(Device *d,unsigned batch) {
    d->profile_step=d->profile_enabled && batch==1 && d->profile_count<240;
    if (d->profile_step) d->profile_start=ink_cuda_now_ms();
}

Command *ink_cuda_cmd_begin(Device *d) {
    if (d->cmd.d || d->api.cuCtxSetCurrent(d->ctx)) return NULL;
    d->sequence++;
    d->readback = 0;
    d->timed = 0;
    d->cmd = (Command){ .d = d, .start = ink_cuda_now_ms() };
    return &d->cmd;
}
// Operations enqueue on one ordered stream as they are encoded.
void ink_cuda_cmd_barrier(Command *cmd) { (void)cmd; }
void ink_cuda_cmd_flush(Command *cmd) { (void)cmd; }
void ink_cuda_cmd_commit(Command *cmd) { cmd->committed = 1; }
#include "graphs.h"
double ink_cuda_cmd_wait(Command *cmd, int *error) {
    Device *d = cmd->d;
    int rc = d->api.cuCtxSetCurrent(d->ctx);
    if (cmd->capturing) finish_capture(cmd);
    double submitted=d->profile_step ? ink_cuda_now_ms() : 0;
    if (!rc) rc = d->api.cuStreamSynchronize(d->stream);
    if (d->profile_step && !rc && !cmd->error) {
        if (++d->profile_count>40) {
            d->prep_ms+=cmd->start-d->profile_start;
            d->submit_ms+=submitted-cmd->start;
            d->wait_ms+=ink_cuda_now_ms()-submitted;
            if (d->profile_count==240)
                fprintf(stderr,"CUDA B1 n=200 prepare_us=%.2f submit_us=%.2f wait_us=%.2f\n",
                        d->prep_ms*5,d->submit_ms*5,d->wait_ms*5);
        }
        d->profile_step=0;
    }
    if (error) *error = cmd->error ? cmd->error : rc;
    cmd->d = NULL;
    return ink_cuda_now_ms() - cmd->start;
}
double ink_cuda_cmd_commit_and_wait(Command *cmd, int *error) {
    ink_cuda_cmd_commit(cmd);
    return ink_cuda_cmd_wait(cmd, error);
}

static int fits(Device *d, Buffer *b, size_t off, size_t len) {
    return b && b->owner == d && off <= b->size && len <= b->size - off;
}
static int upload(Device *d, Buffer *b, size_t off, size_t len) {
    if (!b->host || b->immutable || (b->written == d->sequence && off >= b->start && off + len <= b->end)) return 0;
    return d->api.cuMemcpyHtoDAsync_v2(b->gpu + off, (char *)b->host + off, len, d->stream);
}

// Track the latest produced range so a consumer in this command reads
// device data instead of re-uploading a still pending host mirror.
static int publish(Device *d, Buffer *b, size_t off, size_t len) {
    b->immutable = 0;
    b->written = d->sequence;
    b->start = off;
    b->end = off + len;
    if (!b->host) return 0;
    int rc = d->api.cuMemcpyDtoHAsync_v2((char *)b->host + off, b->gpu + off, len, d->stream);
    if (!rc) d->readback += len;
    return rc;
}

int ink_cuda_enable_timing(Device *d) {
    if (!d || d->cmd.d || d->api.cuCtxSetCurrent(d->ctx)) return -1;
    if (!d->begin && d->api.cuEventCreate(&d->begin, 0)) return -1;
    if (!d->end && d->api.cuEventCreate(&d->end, 0)) return -1;
    return 0;
}

// From the first kernel to the last, including any intervening copies. Read after cmd_wait. No events in normal use.
float ink_cuda_elapsed_ms(Device *d) {
    float ms;
    if (!d->timed || d->cmd.d || d->api.cuEventElapsedTime(&ms, d->begin, d->end)) return -1;
    return ms;
}
static int start_timer(Device *d) {
    return d->end && !d->timed ? d->api.cuEventRecord(d->begin, d->stream) : 0;
}
static int stop_timer(Device *d) {
    if (!d->end) return 0;
    d->timed = 1;
    return d->api.cuEventRecord(d->end, d->stream);
}

#define RUN(call) do { cmd->error = (call); if (cmd->error) return; } while (0)
#define REQUIRE(valid) do { if (!(valid)) { cmd->error = -1; return; } } while (0)
void ink_cuda_cmd_moe_route_top8_b(Command *cmd, Buffer *w, Buffer *bias, Buffer *x,
        size_t off, Buffer *ids, Buffer *out, uint32_t k, uint32_t top, float scale, uint32_t batch) {
    Device *d = cmd->d;
    if (cmd->error) return;
    if (cmd->committed || !batch || batch > MAX_BATCH || top != 8 || !k || k > 65536 ||
        off % 4 || !isfinite(scale) || !fits(d, w, 0, 128*k*4) || !fits(d, bias, 0, 128*4) ||
        !fits(d, x, off, batch*k*4) || !fits(d, ids, 0, batch*32) || !fits(d, out, 0, batch*32) ||
        ids == out || ids == w || ids == x || ids == bias || out == w || out == bias || out == x) {
        cmd->error = -1;
        return;
    }
    DevPtr input = x->gpu + off;
    void *first[] = { &w->gpu, &input, &d->scratch, &k };
    void *second[] = { &d->scratch, &bias->gpu, &ids->gpu, &out->gpu, &scale };
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    RUN(upload(d, w, 0, 128*k*4));
    RUN(upload(d, bias, 0, 128*4));
    RUN(upload(d, x, off, batch*k*4));
    RUN(start_timer(d));
    RUN(d->api.cuLaunchKernel(d->scores, batch*32, 1, 1, 128, 1, 1, 0, d->stream, first, NULL));
    RUN(d->api.cuLaunchKernel(d->top8, batch, 1, 1, 32, 1, 1, 0, d->stream, second, NULL));
    RUN(stop_timer(d));
    RUN(publish(d, ids, 0, batch*32));
    RUN(publish(d, out, 0, batch*32));
}

void ink_cuda_cmd_moe_route_top8(Command *cmd, Buffer *w, Buffer *bias, Buffer *x,
        size_t off, Buffer *ids, Buffer *out, uint32_t k, uint32_t top, float scale) {
    ink_cuda_cmd_moe_route_top8_b(cmd, w, bias, x, off, ids, out, k, top, scale, 1);
}

static int launch(Device *d, Kernel fn, unsigned blocks, void **args) {
    return d->api.cuLaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, d->stream, args, NULL);
}

static void gemv(Command *cmd, Buffer *w, Buffer *x, size_t xo, Buffer *y, size_t yo,
                 unsigned m, unsigned k, unsigned batch, unsigned bf16, unsigned add) {
    if (cmd->error) return;
    Device *d = cmd->d;
    REQUIRE(!cmd->committed && batch && batch <= MAX_BATCH && m && m <= 1048576 &&
            k && k <= 65536 && (bf16 || !(k % 32)) && !(xo % 4) && !(yo % 4));
    size_t wb = (size_t)m * (bf16 ? k*2 : (k/32)*34);
    unsigned rows = m * batch;
    size_t xb = batch*k*4, yb = rows*4;
    REQUIRE(y != w && y != x && fits(d,w,0,wb) && fits(d,x,xo,xb) && fits(d,y,yo,yb));
    DevPtr in = x->gpu + xo, out = y->gpu + yo;
    void *args[] = { &w->gpu, &in, &out, &m, &k, &rows, &bf16, &add };
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    RUN(upload(d,w,0,wb));
    RUN(upload(d,x,xo,xb));
    if (add) RUN(upload(d,y,yo,yb));
    RUN(start_timer(d));
    if (!bf16 && batch >= 4) {
        void *targs[] = { &w->gpu, &in, &out, &m, &k, &batch, &add };
        unsigned r_tiles = (m + 7u) / 8u;
        unsigned b_tiles = (batch + 7u) / 8u;
        RUN(launch(d, d->gemm_q8_t8, r_tiles * b_tiles, targs));
    } else {
        RUN(launch(d,d->gemv,(rows+7)/8,args));
    }
    RUN(stop_timer(d));
    RUN(publish(d,y,yo,yb));
}

#define GEMV_ARGS Command *cmd, Buffer *w, Buffer *x, size_t xo, Buffer *y, size_t yo, unsigned m, unsigned k
void ink_cuda_cmd_gemv_q8_0(GEMV_ARGS) { gemv(cmd,w,x,xo,y,yo,m,k,1,0,0); }
void ink_cuda_cmd_gemv_q8_0_b(GEMV_ARGS, unsigned b) { gemv(cmd,w,x,xo,y,yo,m,k,b,0,0); }
void ink_cuda_cmd_gemv_bf16(GEMV_ARGS) { gemv(cmd,w,x,xo,y,yo,m,k,1,1,0); }
void ink_cuda_cmd_gemv_bf16_b(GEMV_ARGS, unsigned b) { gemv(cmd,w,x,xo,y,yo,m,k,b,1,0); }
void ink_cuda_cmd_gemv_bf16_add_b(GEMV_ARGS, unsigned b) { gemv(cmd,w,x,xo,y,yo,m,k,b,1,1); }
#include "gguf.h"
#undef GEMV_ARGS

#define NORM_ARGS Command *cmd, Buffer *x, size_t xo, Buffer *w, Buffer *y, size_t yo, unsigned n
void ink_cuda_cmd_rmsnorm_strided_b(NORM_ARGS, unsigned stride, float eps, unsigned weighted, unsigned b) {
    if (cmd->error) return;
    Device *d = cmd->d;
    REQUIRE(!cmd->committed && b && b <= MAX_BATCH && n && n <= 1048576 && stride >= n &&
            !(xo % 4) && !(yo % 4) && eps > 0 && isfinite(eps));
    size_t xb = ((size_t)(b-1)*stride + n)*4, yb = b*n*4;
    REQUIRE(fits(d,x,xo,xb) && fits(d,y,yo,yb) && (!weighted || (w != y && fits(d,w,0,n*4))) &&
            (x != y || (xo == yo && stride == n)));
    DevPtr in = x->gpu + xo, weight = weighted ? w->gpu : 0, out = y->gpu + yo;
    void *args[] = { &in, &weight, &out, &n, &stride, &eps };
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    RUN(upload(d,x,xo,xb));
    if (weighted) RUN(upload(d,w,0,n*4));
    RUN(start_timer(d));
    RUN(launch(d,d->norm,b,args));
    RUN(stop_timer(d));
    RUN(publish(d,y,yo,yb));
}
void ink_cuda_cmd_rmsnorm_b(NORM_ARGS, float eps, unsigned weighted, unsigned b) {
    ink_cuda_cmd_rmsnorm_strided_b(cmd,x,xo,w,y,yo,n,n,eps,weighted,b);
}
void ink_cuda_cmd_rmsnorm(NORM_ARGS, float eps, unsigned weighted) {
    ink_cuda_cmd_rmsnorm_b(cmd,x,xo,w,y,yo,n,eps,weighted,1);
}
#undef NORM_ARGS

void ink_cuda_cmd_swiglu(Command *cmd, Buffer *g, Buffer *u, Buffer *y, unsigned n, float gc, float uc) {
    if (cmd->error) return;
    Device *d = cmd->d;
    size_t bytes = (size_t)n*4;
    REQUIRE(!cmd->committed && n && (gc <= 0 || uc > 0) && fits(d,g,0,bytes) &&
            fits(d,u,0,bytes) && fits(d,y,0,bytes));
    void *args[] = { &g->gpu, &u->gpu, &y->gpu, &n, &gc, &uc };
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    RUN(upload(d,g,0,bytes));
    RUN(upload(d,u,0,bytes));
    RUN(start_timer(d));
    RUN(launch(d,d->swiglu,(n+255)/256,args));
    RUN(stop_timer(d));
    RUN(publish(d,y,0,bytes));
}

#define EXPERT_ARGS Command *cmd, Buffer *base, size_t bo, Buffer *ids, size_t io
#define SHAPE unsigned width, unsigned ff, unsigned top, float gc, float uc, uint64_t blob
// Null input selects down-only, null output selects gate/up-only.
static void moe(EXPERT_ARGS, Buffer *weights, size_t wo, Buffer *x, size_t xo,
                Buffer *h, Buffer *y, size_t yo, SHAPE) {
    if (cmd->error) return;
    Device *d = cmd->d;
    REQUIRE(!cmd->committed && (x || y) && top && top <= 8 && width && width <= 65536 &&
            ff && ff <= 65536 && !(width % 32) && !(ff % 32) && !(bo % 2) && !(blob % 2) &&
            !(io % 4) && !(wo % 4) && !(xo % 4) && !(yo % 4) && (gc <= 0 || uc > 0));
    size_t payload = 3ull * width * (ff/32) * 34;
    REQUIRE(blob >= payload && fits(d,base,bo,payload) && fits(d,ids,io,top*4) &&
            fits(d,h,0,top*ff*4) && h != base && h != ids && h != weights && h != x &&
            (!x || fits(d,x,xo,width*4)) &&
            (!y || (fits(d,weights,wo,top*4) && fits(d,y,yo,width*4) &&
                    y != h && y != ids && y != weights && y != base)));
    uint64_t count = 1 + (base->size - bo - payload) / blob;
    DevPtr bank = base->gpu + bo, index = ids->gpu + io;
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    // Frozen weights are resident. Otherwise stage only the selected blobs.
    if (ids->host && ids->written != d->sequence) {
        const int32_t *slots = (const int32_t *)((char *)ids->host + io);
        for (unsigned i = 0; i < top; i++) {
            if (slots[i] < 0) continue;
            REQUIRE((uint64_t)slots[i] < count);
            size_t offset = bo + slots[i]*blob;
            size_t gu = (payload/3)*2;
            if (!x) offset += gu;
            RUN(upload(d,base,offset,(x ? gu : 0) + (y ? payload/3 : 0)));
        }
    } else {
        REQUIRE(base->immutable || !base->host);
    }
    RUN(upload(d,ids,io,top*4));
    if (x) RUN(upload(d,x,xo,width*4));
    else RUN(upload(d,h,0,top*ff*4));
    if (y) RUN(upload(d,weights,wo,top*4));
    RUN(start_timer(d));
    if (x) {
        DevPtr in = x->gpu + xo;
        void *args[] = { &bank, &index, &in, &h->gpu, &width, &ff, &top, &gc, &uc, &blob, &count };
        RUN(launch(d,d->gu,(ff*top+7)/8,args));
    }
    if (y) {
        DevPtr out = y->gpu + yo, mix = weights->gpu + wo;
        void *args[] = { &bank, &index, &mix, &h->gpu, &out, &width, &ff, &top, &blob, &count };
        RUN(launch(d,d->down,(width+7)/8,args));
    }
    RUN(stop_timer(d));
    if (x) RUN(publish(d,h,0,top*ff*4));
    if (y) RUN(publish(d,y,yo,width*4));
}
void ink_cuda_cmd_moe_q8_0_off(EXPERT_ARGS, Buffer *weights, size_t wo, Buffer *x, size_t xo,
                               Buffer *h, Buffer *y, size_t yo, SHAPE) {
    if (!x || !y) { cmd->error = -1; return; }
    moe(cmd,base,bo,ids,io,weights,wo,x,xo,h,y,yo,width,ff,top,gc,uc,blob);
}
void ink_cuda_cmd_moe_q8_0_gu_off(EXPERT_ARGS, Buffer *x, size_t xo, Buffer *h, SHAPE) {
    moe(cmd,base,bo,ids,io,NULL,0,x,xo,h,NULL,0,width,ff,top,gc,uc,blob);
}
void ink_cuda_cmd_moe_q8_0_down_off(EXPERT_ARGS, Buffer *weights, size_t wo, Buffer *h, Buffer *y, size_t yo, SHAPE) {
    moe(cmd,base,bo,ids,io,weights,wo,NULL,0,h,y,yo,width,ff,top,gc,uc,blob);
}
#undef EXPERT_ARGS
#undef SHAPE

// RMSNorm with one projection or paired Q8 gate/up projections and SwiGLU.
// No normalized tensor is allocated. Offsets are bytes, dimensions are elements.
void ink_cuda_cmd_rms_gemv(Command *cmd, Buffer *w, Buffer *x, size_t xo, Buffer *gain,
                           Buffer *y, size_t yo, unsigned m, unsigned k, unsigned batch,
                           unsigned bf16, float eps, Buffer *up) {
    if (cmd->error) return;
    Device *d = cmd->d;
    REQUIRE(!cmd->committed && batch && batch <= MAX_BATCH && m && m <= 1048576 &&
            k && k <= 2304 && (bf16 || !(k % 32)) && !(xo % 4) && !(yo % 4) &&
            eps > 0 && isfinite(eps));
    size_t wb = (size_t)m * (bf16 ? k*2 : (k/32)*34);
    size_t xb = batch*k*4, yb = batch*m*4;
    REQUIRE(y != w && y != x && y != gain && fits(d,w,0,wb) && fits(d,x,xo,xb) &&
            fits(d,y,yo,yb) && (!gain || fits(d,gain,0,k*4)));
    DevPtr in = x->gpu + xo, out = y->gpu + yo, weight = gain ? gain->gpu : 0;
    REQUIRE(!up || (!bf16 && up != y && fits(d,up,0,wb)));
    DevPtr up_matrix = up ? up->gpu : 0;
    void *args[] = { &w->gpu, &in, &weight, &out, &m, &k, &bf16, &eps, &up_matrix };
    RUN(d->api.cuCtxSetCurrent(d->ctx));
    RUN(upload(d,w,0,wb));
    RUN(upload(d,x,xo,xb));
    if (up) RUN(upload(d,up,0,wb));
    if (gain) RUN(upload(d,gain,0,k*4));
    RUN(start_timer(d));
    RUN(launch(d,d->rms_gemv,((m+7)/8)*batch,args));
    RUN(stop_timer(d));
    RUN(publish(d,y,yo,yb));
}

// Capture the bank mapping only for this command. Every layer still
// supplies offsets into the first bank using the normal engine ABI.
void ink_cuda_decode_rows(Command *cmd, Buffer *const *banks, const unsigned *pos, unsigned n) {
    REQUIRE(!cmd->committed && banks && pos && n>=1 && n<=4);
    for (unsigned i=0;i<n;i++) {
        REQUIRE(pos[i]<4096);
        cmd->live.pos[i]=pos[i];
        for (unsigned j=0;j<12;j++) {
            Buffer *buf=banks[12*i+j];
            REQUIRE(buf && buf->owner==cmd->d && !buf->host && buf->size==banks[j]->size);
            for (unsigned r=0;r<i;r++) REQUIRE(buf!=cmd->banks[r][j]);
            cmd->banks[i][j]=buf;
            cmd->live.base[j][i]=buf->gpu;
        }
    }
    Device *d=cmd->d;
    DevPtr dst=d->scratch+SCORE_BYTES-sizeof(LiveRows);
    // The previous command has completed. Stage outside stream capture.
    RUN(d->api.cuMemcpyHtoD_v2(dst,&cmd->live,sizeof(cmd->live)));
    cmd->rows.live=(const LiveRows *)(uintptr_t)dst;
    cmd->rows.n=n;
}
static int map_history(Command *cmd, unsigned field, Buffer *ref, size_t offset) {
    if (!cmd->rows.n) return 1;
    for (unsigned j=0;j<12;j++) if (cmd->banks[0][j]==ref) {
        cmd->rows.index[field]=j;
        cmd->rows.offset[field]=offset;
        return 1;
    }
    return 0;
}
// Stage a single finish for the immediately following GGUF MoE call.
// A sequential prefill/verification chunk requires ordered convolution.
int ink_cuda_moe_finish(Command *cmd,Buffer *taps,Buffer *ring,size_t ro,Buffer *res,size_t so,
                        Buffer *out,size_t oo,unsigned width,unsigned pos,unsigned b) {
    Device *d=cmd->d;
    if (!d->fuse_moe || cmd->error || cmd->committed || cmd->finish_out ||
        b!=(cmd->rows.n ? cmd->rows.n : 1) || !width || width>65536 || pos==UINT32_MAX ||
        (ro|so|oo)%4 || !fits(d,taps,0,width*16) || !fits(d,ring,ro,width*64) || ring->host ||
        !fits(d,res,so,b*width*4) || !fits(d,out,oo,b*width*4) || out==ring || out==taps ||
        !map_history(cmd,0,ring,ro)) return 0;
    cmd->error=upload(d,taps,0,width*16);
    if (!cmd->error) cmd->error=upload(d,res,so,b*width*4);
    cmd->finish=(MoeFinish){(const float*)taps->gpu,(float*)(ring->gpu+ro),
                            (const float*)(res->gpu+so),pos,cmd->rows};
    cmd->finish_out=out;
    cmd->finish_offset=oo;
    cmd->finish_width=width;
    cmd->finish_batch=b;
    return 1;
}
#include "attention.h"
#include "loop.h"

void ink_cuda_cmd_majorana_vq4d_moe_top8_b(
    Command *cmd, Buffer *vq_buf, Buffer *signs_buf, Buffer *descs, Buffer *vq_lut,
    Buffer *router_ids, Buffer *router_w, Buffer *group_meta, Buffer *x_in,
    Buffer *x_rot_g, Buffer *x_rot_u, Buffer *z_g, Buffer *z_u,
    Buffer *h_rot, Buffer *z_d, Buffer *moe_out,
    uint32_t D, uint32_t N_FF, uint32_t top_k, uint32_t B, float gate_cap, float up_cap
);

void ink_cuda_cmd_majorana_vq2_moe_top8_b(
    Command *cmd, Buffer *vq_buf, Buffer *signs_buf, Buffer *descs, Buffer *vq_lut,
    Buffer *router_ids, Buffer *router_w, Buffer *group_meta, Buffer *x_in,
    Buffer *x_rot_g, Buffer *x_rot_u, Buffer *z_g, Buffer *z_u,
    Buffer *h_rot, Buffer *z_d, Buffer *moe_out,
    uint32_t D, uint32_t N_FF, uint32_t top_k, uint32_t B, float gate_cap, float up_cap,
    uint32_t vq_mode
) {
    (void)descs; (void)group_meta;
    if (!cmd || cmd->error || cmd->committed || B == 0) return;
    if (vq_mode == 0u) {
        ink_cuda_cmd_majorana_vq4d_moe_top8_b(cmd, vq_buf, signs_buf, descs, vq_lut, router_ids, router_w,
            group_meta, x_in, x_rot_g, x_rot_u, z_g, z_u, h_rot, z_d, moe_out, D, N_FF, top_k, B, gate_cap, up_cap);
        return;
    }
    Device *d = cmd->d;
    const size_t n_exp = 128;
    const size_t s_sz = n_exp * (size_t)N_FF * ((size_t)D >> 7) * sizeof(uint16_t);
    const size_t w_sz = (vq_mode == 3u || vq_mode == 4u)
        ? (n_exp * (size_t)N_FF * ((size_t)D >> 5) * sizeof(uint32_t))
        : (n_exp * (size_t)N_FF * ((size_t)D >> 4) * sizeof(uint32_t));
    const size_t h_sz = (vq_mode == 1u)
        ? (n_exp * (size_t)N_FF * ((size_t)D >> 7) * sizeof(uint32_t))
        : ((vq_mode == 2u || vq_mode == 4u)
            ? (n_exp * (size_t)N_FF * ((size_t)D >> 7) * 2u * sizeof(uint32_t))
            : ((vq_mode == 5u) ? (n_exp * (size_t)N_FF * ((size_t)D >> 7) * 4u * sizeof(uint32_t)) : 0u));

    DevPtr wg = vq_buf->gpu;
    DevPtr wu = vq_buf->gpu + w_sz;
    DevPtr wd = vq_buf->gpu + 2 * w_sz;
    DevPtr hg = vq_buf->gpu + 3 * w_sz;
    DevPtr hu = hg + h_sz;
    DevPtr hd = hg + 2 * h_sz;
    DevPtr sg = vq_buf->gpu + 3 * (w_sz + h_sz);
    DevPtr su = sg + s_sz;
    DevPtr sd = sg + 2 * s_sz;

    // Stage 1: Input FWHT-768
    {
        void *args[] = { &x_in->gpu, &signs_buf->gpu, &router_ids->gpu, &x_rot_g->gpu, &x_rot_u->gpu, &D, &top_k, &B };
        if (d->api.cuLaunchKernel(d->vq4d_in, D / 768u, top_k, B, 256, 1, 1, 0, d->stream, args, NULL)) { cmd->error = -1; return; }
    }
    // Stage 2: Gate + Up
    if (vq_mode == 3u) {
        void *args[] = { &wg, &sg, &wu, &su, &vq_lut->gpu, &router_ids->gpu, &x_rot_g->gpu, &x_rot_u->gpu, &z_g->gpu, &z_u->gpu, &N_FF, &D, &top_k, &B };
        if (d->api.cuLaunchKernel(d->vq8du8_gu, N_FF >> 4u, top_k * 2u, B, 64, 1, 1, 0, d->stream, args, NULL)) { cmd->error = -1; return; }
    } else {
        Kernel k = (vq_mode == 1u) ? d->vq4d9b_gu : ((vq_mode == 2u) ? d->vq4d10b_gu : ((vq_mode == 4u) ? d->vq8d11b_gu : d->vq4d12b_gu));
        unsigned blk_sz = (vq_mode == 4u) ? 64u : 128u;
        void *args[] = { &wg, &hg, &sg, &wu, &hu, &su, &vq_lut->gpu, &router_ids->gpu, &x_rot_g->gpu, &x_rot_u->gpu, &z_g->gpu, &z_u->gpu, &N_FF, &D, &top_k, &B };
        if (d->api.cuLaunchKernel(k, N_FF >> 4u, top_k * 2u, B, blk_sz, 1, 1, 0, d->stream, args, NULL)) { cmd->error = -1; return; }
    }
    // Stage 3: SwiGLU + FWHT-384
    {
        void *args[] = { &z_g->gpu, &z_u->gpu, &signs_buf->gpu, &router_ids->gpu, &h_rot->gpu, &N_FF, &top_k, &B, &gate_cap, &up_cap };
        if (d->api.cuLaunchKernel(d->vq4d_mid, N_FF / 384u, top_k, B, 256, 1, 1, 0, d->stream, args, NULL)) { cmd->error = -1; return; }
    }
    // Stage 4: Down
    if (vq_mode == 3u) {
        void *args[] = { &wd, &sd, &vq_lut->gpu, &router_ids->gpu, &h_rot->gpu, &z_d->gpu, &D, &N_FF, &top_k, &B };
        if (d->api.cuLaunchKernel(d->vq8du8_dn, D >> 4u, top_k, B, 64, 1, 1, 0, d->stream, args, NULL)) { cmd->error = -1; return; }
    } else {
        Kernel k = (vq_mode == 1u) ? d->vq4d9b_dn : ((vq_mode == 2u) ? d->vq4d10b_dn : ((vq_mode == 4u) ? d->vq8d11b_dn : d->vq4d12b_dn));
        unsigned blk_sz = (vq_mode == 4u) ? 64u : 128u;
        void *args[] = { &wd, &hd, &sd, &vq_lut->gpu, &router_ids->gpu, &h_rot->gpu, &z_d->gpu, &D, &N_FF, &top_k, &B };
        if (d->api.cuLaunchKernel(k, D >> 4u, top_k, B, blk_sz, 1, 1, 0, d->stream, args, NULL)) { cmd->error = -1; return; }
    }
    // Stage 5: Output FWHT-768 + Weighted Reduce
    {
        void *args[] = { &z_d->gpu, &signs_buf->gpu, &router_ids->gpu, &router_w->gpu, &moe_out->gpu, &D, &top_k, &B };
        if (d->api.cuLaunchKernel(d->vq4d_out, D / 768u, B, 1, 256, 1, 1, 0, d->stream, args, NULL)) { cmd->error = -1; return; }
    }
}

void ink_cuda_cmd_majorana_vq4d_moe_top8_b(
    Command *cmd, Buffer *vq_buf, Buffer *signs_buf, Buffer *descs, Buffer *vq_lut,
    Buffer *router_ids, Buffer *router_w, Buffer *group_meta, Buffer *x_in,
    Buffer *x_rot_g, Buffer *x_rot_u, Buffer *z_g, Buffer *z_u,
    Buffer *h_rot, Buffer *z_d, Buffer *moe_out,
    uint32_t D, uint32_t N_FF, uint32_t top_k, uint32_t B, float gate_cap, float up_cap
) {
    (void)descs; (void)group_meta;
    if (!cmd || cmd->error || cmd->committed || B == 0) return;
    Device *d = cmd->d;
    const size_t n_exp = 128;
    const size_t w_sz = n_exp * (size_t)N_FF * ((size_t)D >> 4) * sizeof(uint32_t);
    const size_t s_sz = n_exp * (size_t)N_FF * ((size_t)D >> 7) * sizeof(uint16_t);

    DevPtr wg = vq_buf->gpu;
    DevPtr wu = vq_buf->gpu + w_sz;
    DevPtr wd = vq_buf->gpu + 2 * w_sz;
    DevPtr sg = vq_buf->gpu + 3 * w_sz;
    DevPtr su = vq_buf->gpu + 3 * w_sz + s_sz;
    DevPtr sd = vq_buf->gpu + 3 * w_sz + 2 * s_sz;

    // Stage 1: Input FWHT-768
    {
        void *args[] = { &x_in->gpu, &signs_buf->gpu, &router_ids->gpu, &x_rot_g->gpu, &x_rot_u->gpu, &D, &top_k, &B };
        if (d->api.cuLaunchKernel(d->vq4d_in, D / 768u, top_k, B, 256, 1, 1, 0, d->stream, args, NULL)) { cmd->error = -1; return; }
    }
    // Stage 2: Parallel Gate + Up VQ4D-u8 AoSoA16 (2 KB shared LUT)
    {
        void *args[] = { &wg, &sg, &wu, &su, &vq_lut->gpu, &router_ids->gpu, &x_rot_g->gpu, &x_rot_u->gpu, &z_g->gpu, &z_u->gpu, &N_FF, &D, &top_k, &B };
        if (d->api.cuLaunchKernel(d->vq4d_gu, N_FF >> 4u, top_k * 2u, B, 128, 1, 1, 0, d->stream, args, NULL)) { cmd->error = -1; return; }
    }
    // Stage 3: Fused H_384 -> SwiGLU(softcap) -> H_384
    {
        void *args[] = { &z_g->gpu, &z_u->gpu, &signs_buf->gpu, &router_ids->gpu, &h_rot->gpu, &N_FF, &top_k, &B, &gate_cap, &up_cap };
        if (d->api.cuLaunchKernel(d->vq4d_mid, N_FF / 384u, top_k, B, 256, 1, 1, 0, d->stream, args, NULL)) { cmd->error = -1; return; }
    }
    // Stage 4: Down VQ4D-u8 AoSoA16 (2 KB shared LUT)
    {
        void *args[] = { &wd, &sd, &vq_lut->gpu, &router_ids->gpu, &h_rot->gpu, &z_d->gpu, &D, &N_FF, &top_k, &B };
        if (d->api.cuLaunchKernel(d->vq4d_dn, D >> 4u, top_k, B, 128, 1, 1, 0, d->stream, args, NULL)) { cmd->error = -1; return; }
    }
    // Stage 5: Output FWHT-768 + Weighted Reduce -> moe_out
    {
        void *args[] = { &z_d->gpu, &signs_buf->gpu, &router_ids->gpu, &router_w->gpu, &moe_out->gpu, &D, &top_k, &B };
        if (d->api.cuLaunchKernel(d->vq4d_out, D / 768u, B, 1, 256, 1, 1, 0, d->stream, args, NULL)) { cmd->error = -1; return; }
    }
}
