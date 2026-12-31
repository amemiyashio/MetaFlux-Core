/* Minimal in-process mock CUDA Driver shared library for execution/passthrough
   unit and dynamic-plugin lifecycle tests. Executes real vector-add kernels on
   host-backed device buffers and supports injected driver errors/timeouts. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct MockCtx {
  int device;
  int alive;
} MockCtx;

typedef struct MockStream {
  MockCtx* ctx;
  int alive;
} MockStream;

typedef struct MockEvent {
  MockCtx* ctx;
  int recorded;
  int alive;
} MockEvent;

typedef struct MockModule {
  int alive;
} MockModule;

typedef struct MockFunc {
  MockModule* mod;
  char name[64];
} MockFunc;

static int g_initialized = 0;
static int g_live_ctxs = 0;
static int g_live_streams = 0;
static int g_live_events = 0;
static int g_live_modules = 0;
static int g_live_allocs = 0;
static int g_destroy_order_ok = 1;
static int g_launch_calls = 0;
static int g_sync_calls = 0;

int cuInit(unsigned flags) {
  (void)flags;
  g_initialized = 1;
  return 0;
}

int cuDeviceGetCount(int* count) {
  if (!g_initialized || !count) return 1;
  *count = 1;
  return 0;
}

int cuDeviceGet(int* dev, int ordinal) {
  if (!g_initialized || !dev || ordinal != 0) return 101;
  *dev = 0;
  return 0;
}

int cuDeviceGetName(char* name, int len, int dev) {
  if (!name || len <= 0 || dev != 0) return 1;
  const char* label = "MetaFlux Mock CUDA GPU";
  size_t n = strlen(label);
  if (n >= (size_t)len) n = (size_t)len - 1U;
  memcpy(name, label, n);
  name[n] = '\0';
  return 0;
}

int cuDeviceTotalMem_v2(size_t* bytes, int dev) {
  if (!bytes || dev != 0) return 1;
  *bytes = (size_t)1024U * 1024U * 1024U;
  return 0;
}

int cuDeviceGetAttribute(int* pi, int attrib, int dev) {
  if (!pi || dev != 0) return 1;
  if (attrib == 75) { *pi = 8; return 0; }
  if (attrib == 76) { *pi = 9; return 0; }
  *pi = 0;
  return 0;
}

int cuCtxCreate_v2(void** pctx, unsigned flags, int dev) {
  (void)flags;
  if (!pctx || dev != 0) return 101;
  MockCtx* c = (MockCtx*)calloc(1, sizeof(MockCtx));
  if (!c) return 2;
  c->device = dev;
  c->alive = 1;
  ++g_live_ctxs;
  *pctx = c;
  return 0;
}

int cuCtxDestroy_v2(void* ctx) {
  if (!ctx) return 400;
  MockCtx* c = (MockCtx*)ctx;
  if (!c->alive) return 400;
  if (g_live_streams > 0 || g_live_events > 0 || g_live_modules > 0 || g_live_allocs > 0) {
    g_destroy_order_ok = 0;
  }
  c->alive = 0;
  --g_live_ctxs;
  free(c);
  return 0;
}

int cuCtxSetCurrent(void* ctx) {
  if (!ctx) return 201;
  return ((MockCtx*)ctx)->alive ? 0 : 201;
}

int cuStreamCreate(void** phStream, unsigned flags) {
  (void)flags;
  if (!phStream) return 1;
  MockStream* s = (MockStream*)calloc(1, sizeof(MockStream));
  if (!s) return 2;
  s->alive = 1;
  ++g_live_streams;
  *phStream = s;
  return 0;
}

int cuStreamDestroy_v2(void* hStream) {
  if (!hStream) return 400;
  MockStream* s = (MockStream*)hStream;
  if (!s->alive) return 400;
  s->alive = 0;
  --g_live_streams;
  free(s);
  return 0;
}

int cuStreamSynchronize(void* hStream) {
  if (!hStream || !((MockStream*)hStream)->alive) return 400;
  ++g_sync_calls;
  const char* fail = getenv("MOCK_CUDA_FAIL_SYNC");
  if (fail && fail[0] == '1') return 719;
  return 0;
}

int cuStreamQuery(void* hStream) {
  if (!hStream || !((MockStream*)hStream)->alive) return 400;
  const char* busy = getenv("MOCK_CUDA_BUSY_STREAM");
  if (busy && busy[0] == '1') return 600;
  const char* fail = getenv("MOCK_CUDA_FAIL_SYNC");
  if (fail && fail[0] == '1') return 719;
  return 0;
}

int cuEventCreate(void** phEvent, unsigned flags) {
  (void)flags;
  if (!phEvent) return 1;
  MockEvent* e = (MockEvent*)calloc(1, sizeof(MockEvent));
  if (!e) return 2;
  e->alive = 1;
  ++g_live_events;
  *phEvent = e;
  return 0;
}

int cuEventDestroy_v2(void* hEvent) {
  if (!hEvent) return 400;
  MockEvent* e = (MockEvent*)hEvent;
  if (!e->alive) return 400;
  e->alive = 0;
  --g_live_events;
  free(e);
  return 0;
}

int cuEventRecord(void* hEvent, void* hStream) {
  if (!hEvent || !hStream) return 400;
  ((MockEvent*)hEvent)->recorded = 1;
  return 0;
}

int cuEventQuery(void* hEvent) {
  if (!hEvent || !((MockEvent*)hEvent)->alive) return 400;
  const char* busy = getenv("MOCK_CUDA_BUSY_EVENT");
  if (busy && busy[0] == '1') return 600;
  return 0;
}

int cuEventSynchronize(void* hEvent) {
  if (!hEvent || !((MockEvent*)hEvent)->alive) return 400;
  return 0;
}

int cuMemAlloc_v2(unsigned long long* dptr, size_t bytes) {
  if (!dptr || bytes == 0U) return 1;
  void* mem = calloc(1, bytes);
  if (!mem) return 2;
  ++g_live_allocs;
  *dptr = (unsigned long long)(uintptr_t)mem;
  return 0;
}

int cuMemFree_v2(unsigned long long dptr) {
  if (!dptr) return 400;
  --g_live_allocs;
  free((void*)(uintptr_t)dptr);
  return 0;
}

int cuMemcpyHtoDAsync_v2(unsigned long long dst, const void* src, size_t bytes, void* hStream) {
  if (!dst || !src || !hStream) return 1;
  memcpy((void*)(uintptr_t)dst, src, bytes);
  return 0;
}

int cuMemcpyDtoHAsync_v2(void* dst, unsigned long long src, size_t bytes, void* hStream) {
  if (!dst || !src || !hStream) return 1;
  memcpy(dst, (const void*)(uintptr_t)src, bytes);
  return 0;
}

int cuMemcpyDtoDAsync_v2(unsigned long long dst, unsigned long long src, size_t bytes,
                         void* hStream) {
  if (!dst || !src || !hStream) return 1;
  memcpy((void*)(uintptr_t)dst, (const void*)(uintptr_t)src, bytes);
  return 0;
}

int cuModuleLoadData(void** module, const void* image) {
  if (!module || !image) return 200;
  const char* text = (const char*)image;
  if (strstr(text, ".entry") == NULL) return 218;
  MockModule* m = (MockModule*)calloc(1, sizeof(MockModule));
  if (!m) return 2;
  m->alive = 1;
  ++g_live_modules;
  *module = m;
  return 0;
}

int cuModuleUnload(void* module) {
  if (!module) return 400;
  MockModule* m = (MockModule*)module;
  if (!m->alive) return 400;
  m->alive = 0;
  --g_live_modules;
  free(m);
  return 0;
}

int cuModuleGetFunction(void** hfunc, void* hmod, const char* name) {
  if (!hfunc || !hmod || !name || !((MockModule*)hmod)->alive) return 500;
  if (strcmp(name, "vec_add") != 0) return 500;
  static MockFunc fn;
  fn.mod = (MockModule*)hmod;
  strncpy(fn.name, name, sizeof(fn.name) - 1U);
  fn.name[sizeof(fn.name) - 1U] = '\0';
  *hfunc = &fn;
  return 0;
}

int cuLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                   unsigned bz, unsigned sharedMemBytes, void* hStream, void** kernelParams,
                   void** extra) {
  (void)gy; (void)gz; (void)by; (void)bz; (void)sharedMemBytes; (void)extra;
  if (!f || !hStream || !((MockStream*)hStream)->alive) return 400;
  ++g_launch_calls;
  const char* fail = getenv("MOCK_CUDA_FAIL_LAUNCH");
  if (fail && fail[0] == '1') return 700;
  if (!kernelParams) return 1;
  const float* a = (const float*)(uintptr_t)(*(const uint64_t*)kernelParams[0]);
  const float* b = (const float*)(uintptr_t)(*(const uint64_t*)kernelParams[1]);
  float* c = (float*)(uintptr_t)(*(const uint64_t*)kernelParams[2]);
  const uint32_t n = (uint32_t)(*(const uint64_t*)kernelParams[3]);
  const uint32_t threads = gx * bx;
  const uint32_t limit = threads < n ? threads : n;
  for (uint32_t i = 0U; i < limit; ++i) {
    c[i] = a[i] + b[i];
  }
  return 0;
}

int mock_cuda_live_resources(void) {
  return g_live_ctxs + g_live_streams + g_live_events + g_live_modules + g_live_allocs;
}
int mock_cuda_destroy_order_ok(void) { return g_destroy_order_ok; }
int mock_cuda_launch_calls(void) { return g_launch_calls; }
int mock_cuda_sync_calls(void) { return g_sync_calls; }
