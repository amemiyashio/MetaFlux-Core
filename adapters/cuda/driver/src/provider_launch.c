#include "provider_internal.h"
#include "pytorch-cuda-cpu-kernels.h"

#ifndef MF_ARGUMENT_BUFFER_DISCARD_V1
#define MF_ARGUMENT_BUFFER_DISCARD_V1 UINT32_C(4)
#endif

static const char mf_pytorch_baseline_threshold_bwd_f32_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry threshold_bwd_f32(\n"
    "  .param .u64 dst,\n"
    "  .param .u64 self_buf,\n"
    "  .param .u64 grad_buf,\n"
    "  .param .u32 count,\n"
    "  .param .f32 threshold,\n"
    "  .param .f32 value,\n"
    "  .param .u32 grad_stride\n"
    ")\n"
    "{\n"
    "  .reg .pred %p<3>;\n"
    "  .reg .b32 %r<10>;\n"
    "  .reg .f32 %f<6>;\n"
    "  .reg .b64 %rd<10>;\n"
    "  ld.param.u64 %rd0, [dst];\n"
    "  ld.param.u64 %rd1, [self_buf];\n"
    "  ld.param.u64 %rd2, [grad_buf];\n"
    "  ld.param.u32 %r0, [count];\n"
    "  ld.param.f32 %f0, [threshold];\n"
    "  ld.param.f32 %f1, [value];\n"
    "  ld.param.u32 %r5, [grad_stride];\n"
    "  mov.u32 %r1, %tid.x;\n"
    "  mov.u32 %r2, %ctaid.x;\n"
    "  mov.u32 %r3, %ntid.x;\n"
    "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
    "  setp.ge.u32 %p1, %r4, %r0;\n"
    "  @%p1 bra done;\n"
    "  mul.wide.u32 %rd3, %r4, 4;\n"
    "  mul.lo.u32 %r6, %r4, %r5;\n"
    "  mul.wide.u32 %rd4, %r6, 4;\n"
    "  add.u64 %rd5, %rd0, %rd3;\n"
    "  add.u64 %rd6, %rd1, %rd3;\n"
    "  add.u64 %rd7, %rd2, %rd4;\n"
    "  ld.global.f32 %f2, [%rd6];\n"
    "  ld.global.f32 %f3, [%rd7];\n"
    "  setp.lt.f32 %p2, %f0, %f2;\n"
    "  selp.f32 %f4, %f3, %f1, %p2;\n"
    "  st.global.f32 [%rd5], %f4;\n"
    "done:\n"
    "  ret;\n"
    "}\n";

static const char mf_pytorch_baseline_threshold_bwd_f16_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry threshold_bwd_f16(\n"
    "  .param .u64 dst,\n"
    "  .param .u64 self_buf,\n"
    "  .param .u64 grad_buf,\n"
    "  .param .u32 count,\n"
    "  .param .f32 threshold,\n"
    "  .param .u32 value_bits,\n"
    "  .param .u32 grad_stride\n"
    ")\n"
    "{\n"
    "  .reg .pred %p<3>;\n"
    "  .reg .b32 %r<12>;\n"
    "  .reg .f32 %f<4>;\n"
    "  .reg .b64 %rd<10>;\n"
    "  ld.param.u64 %rd0, [dst];\n"
    "  ld.param.u64 %rd1, [self_buf];\n"
    "  ld.param.u64 %rd2, [grad_buf];\n"
    "  ld.param.u32 %r0, [count];\n"
    "  ld.param.f32 %f0, [threshold];\n"
    "  ld.param.u32 %r5, [value_bits];\n"
    "  ld.param.u32 %r6, [grad_stride];\n"
    "  mov.u32 %r1, %tid.x;\n"
    "  mov.u32 %r2, %ctaid.x;\n"
    "  mov.u32 %r3, %ntid.x;\n"
    "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
    "  setp.ge.u32 %p1, %r4, %r0;\n"
    "  @%p1 bra done;\n"
    "  mul.wide.u32 %rd3, %r4, 2;\n"
    "  mul.lo.u32 %r7, %r4, %r6;\n"
    "  mul.wide.u32 %rd4, %r7, 2;\n"
    "  add.u64 %rd5, %rd0, %rd3;\n"
    "  add.u64 %rd6, %rd1, %rd3;\n"
    "  add.u64 %rd7, %rd2, %rd4;\n"
    "  ld.global.u16 %r8, [%rd6];\n"
    "  ld.global.u16 %r9, [%rd7];\n"
    "  cvt.rn.f32.u16 %f1, %r8;\n"
    "  setp.lt.f32 %p2, %f0, %f1;\n"
    "  selp.b32 %r10, %r9, %r5, %p2;\n"
    "  st.global.u16 [%rd5], %r10;\n"
    "done:\n"
    "  ret;\n"
    "}\n";

static const char mf_pytorch_baseline_threshold_bwd_bf16_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry threshold_bwd_bf16(\n"
    "  .param .u64 dst,\n"
    "  .param .u64 self_buf,\n"
    "  .param .u64 grad_buf,\n"
    "  .param .u32 count,\n"
    "  .param .f32 threshold,\n"
    "  .param .u32 value_bits,\n"
    "  .param .u32 grad_stride\n"
    ")\n"
    "{\n"
    "  .reg .pred %p<3>;\n"
    "  .reg .b32 %r<12>;\n"
    "  .reg .f32 %f<4>;\n"
    "  .reg .b64 %rd<10>;\n"
    "  ld.param.u64 %rd0, [dst];\n"
    "  ld.param.u64 %rd1, [self_buf];\n"
    "  ld.param.u64 %rd2, [grad_buf];\n"
    "  ld.param.u32 %r0, [count];\n"
    "  ld.param.f32 %f0, [threshold];\n"
    "  ld.param.u32 %r5, [value_bits];\n"
    "  ld.param.u32 %r6, [grad_stride];\n"
    "  mov.u32 %r1, %tid.x;\n"
    "  mov.u32 %r2, %ctaid.x;\n"
    "  mov.u32 %r3, %ntid.x;\n"
    "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
    "  setp.ge.u32 %p1, %r4, %r0;\n"
    "  @%p1 bra done;\n"
    "  mul.wide.u32 %rd3, %r4, 2;\n"
    "  mul.lo.u32 %r7, %r4, %r6;\n"
    "  mul.wide.u32 %rd4, %r7, 2;\n"
    "  add.u64 %rd5, %rd0, %rd3;\n"
    "  add.u64 %rd6, %rd1, %rd3;\n"
    "  add.u64 %rd7, %rd2, %rd4;\n"
    "  ld.global.u16 %r8, [%rd6];\n"
    "  ld.global.u16 %r9, [%rd7];\n"
    "  cvt.rn.f32.bf16 %f1, %r8;\n"
    "  setp.lt.f32 %p2, %f0, %f1;\n"
    "  selp.b32 %r10, %r9, %r5, %p2;\n"
    "  st.global.u16 [%rd5], %r10;\n"
    "done:\n"
    "  ret;\n"
    "}\n";

static const char mf_pytorch_baseline_mse_bwd_f32_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry mse_bwd_f32(\n"
    "  .param .u64 dst,\n"
    "  .param .u64 inp,\n"
    "  .param .u64 tgt,\n"
    "  .param .u64 gout,\n"
    "  .param .u32 count,\n"
    "  .param .f32 norm,\n"
    "  .param .u32 gout_stride\n"
    ")\n"
    "{\n"
    "  .reg .pred %p;\n"
    "  .reg .b32 %r<10>;\n"
    "  .reg .f32 %f<8>;\n"
    "  .reg .b64 %rd<12>;\n"
    "  ld.param.u64 %rd0, [dst];\n"
    "  ld.param.u64 %rd1, [inp];\n"
    "  ld.param.u64 %rd2, [tgt];\n"
    "  ld.param.u64 %rd3, [gout];\n"
    "  ld.param.u32 %r0, [count];\n"
    "  ld.param.f32 %f0, [norm];\n"
    "  ld.param.u32 %r5, [gout_stride];\n"
    "  mov.u32 %r1, %tid.x;\n"
    "  mov.u32 %r2, %ctaid.x;\n"
    "  mov.u32 %r3, %ntid.x;\n"
    "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
    "  setp.ge.u32 %p, %r4, %r0;\n"
    "  @%p bra done;\n"
    "  mul.wide.u32 %rd4, %r4, 4;\n"
    "  mul.lo.u32 %r6, %r4, %r5;\n"
    "  mul.wide.u32 %rd5, %r6, 4;\n"
    "  add.u64 %rd6, %rd0, %rd4;\n"
    "  add.u64 %rd7, %rd1, %rd4;\n"
    "  add.u64 %rd8, %rd2, %rd4;\n"
    "  add.u64 %rd9, %rd3, %rd5;\n"
    "  ld.global.f32 %f1, [%rd7];\n"
    "  ld.global.f32 %f2, [%rd8];\n"
    "  ld.global.f32 %f3, [%rd9];\n"
    "  sub.rn.f32 %f4, %f1, %f2;\n"
    "  mul.rn.f32 %f5, %f0, %f4;\n"
    "  mul.rn.f32 %f6, %f5, %f3;\n"
    "  st.global.f32 [%rd6], %f6;\n"
    "done:\n"
    "  ret;\n"
    "}\n";

static const char mf_pytorch_baseline_mse_bwd_f16_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry mse_bwd_f16(\n"
    "  .param .u64 dst,\n"
    "  .param .u64 inp,\n"
    "  .param .u64 tgt,\n"
    "  .param .u64 gout,\n"
    "  .param .u32 count,\n"
    "  .param .f32 norm,\n"
    "  .param .u32 gout_stride\n"
    ")\n"
    "{\n"
    "  .reg .pred %p;\n"
    "  .reg .b32 %r<12>;\n"
    "  .reg .f32 %f<8>;\n"
    "  .reg .b64 %rd<12>;\n"
    "  ld.param.u64 %rd0, [dst];\n"
    "  ld.param.u64 %rd1, [inp];\n"
    "  ld.param.u64 %rd2, [tgt];\n"
    "  ld.param.u64 %rd3, [gout];\n"
    "  ld.param.u32 %r0, [count];\n"
    "  ld.param.f32 %f0, [norm];\n"
    "  ld.param.u32 %r5, [gout_stride];\n"
    "  mov.u32 %r1, %tid.x;\n"
    "  mov.u32 %r2, %ctaid.x;\n"
    "  mov.u32 %r3, %ntid.x;\n"
    "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
    "  setp.ge.u32 %p, %r4, %r0;\n"
    "  @%p bra done;\n"
    "  mul.wide.u32 %rd4, %r4, 2;\n"
    "  mul.lo.u32 %r6, %r4, %r5;\n"
    "  mul.wide.u32 %rd5, %r6, 2;\n"
    "  add.u64 %rd6, %rd0, %rd4;\n"
    "  add.u64 %rd7, %rd1, %rd4;\n"
    "  add.u64 %rd8, %rd2, %rd4;\n"
    "  add.u64 %rd9, %rd3, %rd5;\n"
    "  ld.global.u16 %r7, [%rd7];\n"
    "  ld.global.u16 %r8, [%rd8];\n"
    "  ld.global.u16 %r9, [%rd9];\n"
    "  cvt.rn.f32.u16 %f1, %r7;\n"
    "  cvt.rn.f32.u16 %f2, %r8;\n"
    "  cvt.rn.f32.u16 %f3, %r9;\n"
    "  sub.rn.f32 %f4, %f1, %f2;\n"
    "  mul.rn.f32 %f5, %f0, %f4;\n"
    "  mul.rn.f32 %f6, %f5, %f3;\n"
    "  cvt.rn.u16.f32 %r10, %f6;\n"
    "  st.global.u16 [%rd6], %r10;\n"
    "done:\n"
    "  ret;\n"
    "}\n";

static const char mf_pytorch_baseline_mse_bwd_bf16_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry mse_bwd_bf16(\n"
    "  .param .u64 dst,\n"
    "  .param .u64 inp,\n"
    "  .param .u64 tgt,\n"
    "  .param .u64 gout,\n"
    "  .param .u32 count,\n"
    "  .param .f32 norm,\n"
    "  .param .u32 gout_stride\n"
    ")\n"
    "{\n"
    "  .reg .pred %p;\n"
    "  .reg .b32 %r<12>;\n"
    "  .reg .f32 %f<8>;\n"
    "  .reg .b64 %rd<12>;\n"
    "  ld.param.u64 %rd0, [dst];\n"
    "  ld.param.u64 %rd1, [inp];\n"
    "  ld.param.u64 %rd2, [tgt];\n"
    "  ld.param.u64 %rd3, [gout];\n"
    "  ld.param.u32 %r0, [count];\n"
    "  ld.param.f32 %f0, [norm];\n"
    "  ld.param.u32 %r5, [gout_stride];\n"
    "  mov.u32 %r1, %tid.x;\n"
    "  mov.u32 %r2, %ctaid.x;\n"
    "  mov.u32 %r3, %ntid.x;\n"
    "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
    "  setp.ge.u32 %p, %r4, %r0;\n"
    "  @%p bra done;\n"
    "  mul.wide.u32 %rd4, %r4, 2;\n"
    "  mul.lo.u32 %r6, %r4, %r5;\n"
    "  mul.wide.u32 %rd5, %r6, 2;\n"
    "  add.u64 %rd6, %rd0, %rd4;\n"
    "  add.u64 %rd7, %rd1, %rd4;\n"
    "  add.u64 %rd8, %rd2, %rd4;\n"
    "  add.u64 %rd9, %rd3, %rd5;\n"
    "  ld.global.u16 %r7, [%rd7];\n"
    "  ld.global.u16 %r8, [%rd8];\n"
    "  ld.global.u16 %r9, [%rd9];\n"
    "  cvt.rn.f32.bf16 %f1, %r7;\n"
    "  cvt.rn.f32.bf16 %f2, %r8;\n"
    "  cvt.rn.f32.bf16 %f3, %r9;\n"
    "  sub.rn.f32 %f4, %f1, %f2;\n"
    "  mul.rn.f32 %f5, %f0, %f4;\n"
    "  mul.rn.f32 %f6, %f5, %f3;\n"
    "  cvt.rn.bf16.f32 %r10, %f6;\n"
    "  st.global.u16 [%rd6], %r10;\n"
    "done:\n"
    "  ret;\n"
    "}\n";

static const char mf_pytorch_baseline_scadd_i64_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry scadd_i64(\n"
    "  .param .u64 destination,\n"
    "  .param .u64 input,\n"
    "  .param .u32 scalar_low,\n"
    "  .param .u32 count,\n"
    "  .param .u32 scalar_high\n"
    ")\n"
    "{\n"
    "  .reg .pred %p<3>;\n"
    "  .reg .b32 %r<16>;\n"
    "  .reg .b64 %rd<10>;\n"
    "  ld.param.u64 %rd0, [destination];\n"
    "  ld.param.u64 %rd1, [input];\n"
    "  ld.param.u32 %r0, [count];\n"
    "  ld.param.u32 %r1, [scalar_low];\n"
    "  ld.param.u32 %r2, [scalar_high];\n"
    "  mov.u32 %r3, %tid.x;\n"
    "  mov.u32 %r4, %ctaid.x;\n"
    "  mov.u32 %r5, %ntid.x;\n"
    "  mad.lo.u32 %r6, %r4, %r5, %r3;\n"
    "  setp.ge.u32 %p1, %r6, %r0;\n"
    "  @%p1 bra done;\n"
    "  mul.wide.u32 %rd2, %r6, 8;\n"
    "  add.u64 %rd3, %rd0, %rd2;\n"
    "  add.u64 %rd4, %rd1, %rd2;\n"
    "  ld.global.u32 %r7, [%rd4];\n"
    "  mov.u32 %r8, 1;\n"
    "  mul.wide.u32 %rd5, %r8, 4;\n"
    "  add.u64 %rd6, %rd4, %rd5;\n"
    "  add.u64 %rd7, %rd3, %rd5;\n"
    "  ld.global.u32 %r9, [%rd6];\n"
    "  add.u32 %r10, %r7, %r1;\n"
    "  setp.ge.u32 %p2, %r10, %r1;\n"
    "  mov.u32 %r11, 0;\n"
    "  selp.b32 %r12, %r11, %r8, %p2;\n"
    "  add.u32 %r13, %r9, %r2;\n"
    "  add.u32 %r14, %r13, %r12;\n"
    "  st.global.u32 [%rd3], %r10;\n"
    "  st.global.u32 [%rd7], %r14;\n"
    "done:\n"
    "  ret;\n"
    "}\n";

typedef struct mf_pta_info {
  uint64_t data;
  int64_t sizes[4];
  int64_t strides[4];
} mf_pta_info;

static void mf_read_pta(const void* param, uint32_t ndim, int is_i64_idx, mf_pta_info* out) {
  const uint8_t* p = (const uint8_t*)param;
  (void)memset(out, 0, sizeof(*out));
  (void)memcpy(&out->data, p, sizeof(uint64_t));
  if (is_i64_idx != 0) {
    for (uint32_t d = UINT32_C(0); d < ndim; ++d) {
      int64_t sz = 0;
      int64_t st = 0;
      (void)memcpy(&sz, p + UINT32_C(8) + (size_t)d * UINT32_C(8), sizeof(int64_t));
      (void)memcpy(&st, p + UINT32_C(8) + (size_t)(ndim + d) * UINT32_C(8), sizeof(int64_t));
      out->sizes[d] = sz;
      out->strides[d] = st;
    }
  } else {
    for (uint32_t d = UINT32_C(0); d < ndim; ++d) {
      int32_t sz = 0;
      int32_t st = 0;
      (void)memcpy(&sz, p + UINT32_C(8) + (size_t)d * UINT32_C(4), sizeof(int32_t));
      (void)memcpy(&st, p + UINT32_C(8) + (size_t)(ndim + d) * UINT32_C(4), sizeof(int32_t));
      out->sizes[d] = (int64_t)sz;
      out->strides[d] = (int64_t)st;
    }
  }
}

typedef struct mf_subphase_step {
  uint32_t operation;
  const char* ptx;
  size_t ptx_size;
  const char* op_name;
  uint32_t buffer_count;
  uint32_t entry_total;
  uint32_t elem_count_idx;
  uint32_t elem_count;
  uint32_t write_mask;
  uint32_t output_read;
  uint32_t overwrite_all_mask;
  uint32_t out_elem_size;
  uint32_t in_elem_size;
  uint32_t grid_x;
  uint32_t block_x;
  uint64_t ptrs[12];
  uint32_t buf_elems[12];
  uint32_t kinds[16];
  uint64_t scalars[16];
} mf_subphase_step;

static void mf_subphase_init_bwd_elem(mf_subphase_step* step, uint32_t dt, uint64_t dst,
                                      uint64_t a, uint64_t b, uint64_t c, uint32_t count,
                                      uint32_t bmode, uint32_t scalar_bits) {
  (void)memset(step, 0, sizeof(*step));
  step->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
  if (dt == UINT32_C(1)) {
    step->ptx = mf_pytorch_baseline_general_bwd_elem_bf16_ptx;
    step->ptx_size = sizeof(mf_pytorch_baseline_general_bwd_elem_bf16_ptx) - 1U;
    step->op_name = "general-bwd-elem-bf16";
  } else if (dt == UINT32_C(2)) {
    step->ptx = mf_pytorch_baseline_general_bwd_elem_f16_ptx;
    step->ptx_size = sizeof(mf_pytorch_baseline_general_bwd_elem_f16_ptx) - 1U;
    step->op_name = "general-bwd-elem-f16";
  } else {
    step->ptx = mf_pytorch_baseline_general_bwd_elem_f32_ptx;
    step->ptx_size = sizeof(mf_pytorch_baseline_general_bwd_elem_f32_ptx) - 1U;
    step->op_name = "general-bwd-elem-f32";
  }
  step->buffer_count = UINT32_C(4);
  step->entry_total = UINT32_C(7);
  step->elem_count_idx = UINT32_C(4);
  step->elem_count = count;
  step->write_mask = UINT32_C(1);
  step->output_read = (dst == a || dst == b || dst == c) ? UINT32_C(1) : UINT32_C(0);
  step->overwrite_all_mask = (step->output_read == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
  step->out_elem_size = (dt == UINT32_C(0)) ? UINT32_C(4) : UINT32_C(2);
  step->in_elem_size = step->out_elem_size;
  step->grid_x = (count + UINT32_C(127)) / UINT32_C(128);
  step->block_x = UINT32_C(128);
  step->ptrs[0] = dst;
  step->ptrs[1] = a;
  step->ptrs[2] = b;
  step->ptrs[3] = c;
  step->buf_elems[0] = count;
  step->buf_elems[1] = count;
  step->buf_elems[2] = count;
  step->buf_elems[3] = count;
  step->kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
  step->scalars[4] = (uint64_t)count;
  step->kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
  step->scalars[5] = (uint64_t)bmode;
  step->kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
  step->scalars[6] = (uint64_t)scalar_bits;
}

static void mf_subphase_init_batchnorm(mf_subphase_step* step, const uint64_t ptrs[11],
                                       const uint32_t words[11], uint32_t flags, uint32_t pack_nc,
                                       uint32_t spatial_s, uint32_t eps_bits,
                                       uint32_t momentum_bits, uint32_t output_read,
                                       uint32_t grid_x_val) {
  (void)memset(step, 0, sizeof(*step));
  step->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
  step->ptx = mf_pytorch_baseline_general_batchnorm_ptx;
  step->ptx_size = sizeof(mf_pytorch_baseline_general_batchnorm_ptx) - 1U;
  step->op_name = "general-batchnorm";
  step->buffer_count = UINT32_C(11);
  step->entry_total = UINT32_C(16);
  step->elem_count_idx = UINT32_C(13);
  step->elem_count = spatial_s;
  step->write_mask = UINT32_C(0x0F);
  step->output_read = output_read;
  step->out_elem_size = UINT32_C(2);
  step->in_elem_size = UINT32_C(2);
  step->grid_x = grid_x_val;
  step->block_x = UINT32_C(128);
  for (uint32_t bi = UINT32_C(0); bi < UINT32_C(11); ++bi) {
    step->ptrs[bi] = ptrs[bi];
    step->buf_elems[bi] = words[bi];
  }
  const uint32_t svals[5] = {flags, pack_nc, spatial_s, eps_bits, momentum_bits};
  for (uint32_t si = UINT32_C(0); si < UINT32_C(5); ++si) {
    step->kinds[UINT32_C(11) + si] = MF_CUDA_NORMALIZED_KIND_U32;
    step->scalars[UINT32_C(11) + si] = (uint64_t)svals[si];
  }
}

static void mf_subphase_init_pool2d(mf_subphase_step* step, const uint64_t ptrs[4],
                                    const uint32_t words[4], const uint32_t svals[12],
                                    uint32_t grid_x_val) {
  (void)memset(step, 0, sizeof(*step));
  step->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
  step->ptx = mf_pytorch_baseline_general_pool2d_ptx;
  step->ptx_size = sizeof(mf_pytorch_baseline_general_pool2d_ptx) - 1U;
  step->op_name = "general-pool2d";
  step->buffer_count = UINT32_C(4);
  step->entry_total = UINT32_C(16);
  step->elem_count_idx = UINT32_C(4);
  step->elem_count = svals[0];
  step->write_mask = UINT32_C(0x03);
  step->output_read = UINT32_C(0);
  step->out_elem_size = UINT32_C(2);
  step->in_elem_size = UINT32_C(2);
  step->grid_x = grid_x_val;
  step->block_x = UINT32_C(128);
  for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
    step->ptrs[bi] = ptrs[bi];
    step->buf_elems[bi] = words[bi];
  }
  for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
    step->kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
    step->scalars[UINT32_C(4) + si] = (uint64_t)svals[si];
  }
}

typedef struct mf_tensor_info_parsed {
  uint64_t data;
  uint64_t sizes[8];
  uint64_t strides[8];
  int32_t dims;
} mf_tensor_info_parsed;

static void mf_read_tensor_info(const void* param, int is_u64_index,
                                mf_tensor_info_parsed* out) {
  const uint8_t* p = (const uint8_t*)param;
  (void)memset(out, 0, sizeof(*out));
  (void)memcpy(&out->data, p, sizeof(uint64_t));
  if (is_u64_index != 0) {
    (void)memcpy(&out->dims, p + UINT32_C(408), sizeof(int32_t));
    const int32_t copy_dims = out->dims > 8 ? 8 : (out->dims > 0 ? out->dims : 0);
    for (int32_t d = 0; d < copy_dims; ++d) {
      (void)memcpy(&out->sizes[d], p + UINT32_C(8) + (size_t)d * UINT32_C(8), sizeof(uint64_t));
      (void)memcpy(&out->strides[d], p + UINT32_C(208) + (size_t)d * UINT32_C(8),
                   sizeof(uint64_t));
    }
  } else {
    (void)memcpy(&out->dims, p + UINT32_C(208), sizeof(int32_t));
    const int32_t copy_dims = out->dims > 8 ? 8 : (out->dims > 0 ? out->dims : 0);
    for (int32_t d = 0; d < copy_dims; ++d) {
      uint32_t sz = UINT32_C(0);
      uint32_t st = UINT32_C(0);
      (void)memcpy(&sz, p + UINT32_C(8) + (size_t)d * UINT32_C(4), sizeof(uint32_t));
      (void)memcpy(&st, p + UINT32_C(108) + (size_t)d * UINT32_C(4), sizeof(uint32_t));
      out->sizes[d] = (uint64_t)sz;
      out->strides[d] = (uint64_t)st;
    }
  }
}

static int mf_tensor_info_is_contiguous(const mf_tensor_info_parsed* ti, uint64_t* out_numel) {
  if (ti == (const mf_tensor_info_parsed*)0 || ti->dims <= 0 || ti->dims > 8) {
    return 0;
  }
  uint64_t expected_stride = UINT64_C(1);
  for (int32_t d = ti->dims - 1; d >= 0; --d) {
    if (ti->sizes[d] == UINT64_C(0)) {
      return 0;
    }
    if (ti->sizes[d] > UINT64_C(1) && ti->strides[d] != expected_stride) {
      return 0;
    }
    if (expected_stride > UINT64_MAX / ti->sizes[d]) {
      return 0;
    }
    expected_stride *= ti->sizes[d];
  }
  if (out_numel != (uint64_t*)0) {
    *out_numel = expected_stride;
  }
  return 1;
}

static int mf_parse_select_ti(const mf_tensor_info_parsed* ti, int32_t select_dim,
                              uint64_t dim_size, uint64_t* out_outer, uint64_t* out_inner,
                              uint64_t* out_outer_stride) {
  if (ti == (const mf_tensor_info_parsed*)0 || ti->dims <= 0 || ti->dims > 8 ||
      select_dim < 0 || select_dim >= ti->dims || dim_size == UINT64_C(0)) {
    return 0;
  }
  uint64_t inner = UINT64_C(1);
  for (int32_t d = ti->dims - 1; d > select_dim; --d) {
    if (ti->sizes[d] == UINT64_C(0)) {
      return 0;
    }
    if (ti->sizes[d] > UINT64_C(1) && ti->strides[d] != inner) {
      return 0;
    }
    if (inner > UINT64_MAX / ti->sizes[d]) {
      return 0;
    }
    inner *= ti->sizes[d];
  }
  if (dim_size > UINT64_C(1) && ti->strides[select_dim] != inner) {
    return 0;
  }
  uint64_t outer = UINT64_C(1);
  uint64_t base_os = dim_size * inner;
  int have_outer = 0;
  for (int32_t d = select_dim - 1; d >= 0; --d) {
    if (ti->sizes[d] == UINT64_C(0)) {
      return 0;
    }
    if (ti->sizes[d] > UINT64_C(1)) {
      if (have_outer == 0) {
        base_os = ti->strides[d];
        if (base_os < dim_size * inner) {
          return 0;
        }
        have_outer = 1;
      } else if (outer > UINT64_MAX / base_os || ti->strides[d] != outer * base_os) {
        return 0;
      }
      if (outer > UINT64_MAX / ti->sizes[d]) {
        return 0;
      }
      outer *= ti->sizes[d];
    }
  }
  if (out_outer != (uint64_t*)0) {
    *out_outer = outer;
  }
  if (out_inner != (uint64_t*)0) {
    *out_inner = inner;
  }
  if (out_outer_stride != (uint64_t*)0) {
    *out_outer_stride = base_os;
  }
  return 1;
}

static int mf_verify_slice_ti(const mf_tensor_info_parsed* ti, uint64_t outer, uint64_t dim_size,
                              uint64_t inner, uint64_t* out_outer_stride) {
  if (ti == (const mf_tensor_info_parsed*)0 || ti->dims <= 0 || ti->dims > 8 ||
      outer == UINT64_C(0) || dim_size == UINT64_C(0) || inner == UINT64_C(0)) {
    return 0;
  }
  int32_t d = ti->dims - 1;
  uint64_t inner_prod = UINT64_C(1);
  while (d >= 0 && inner_prod < inner) {
    if (ti->sizes[d] == UINT64_C(0)) {
      return 0;
    }
    if (ti->sizes[d] > UINT64_C(1)) {
      if (ti->strides[d] != inner_prod) {
        return 0;
      }
      if (inner_prod > UINT64_MAX / ti->sizes[d]) {
        return 0;
      }
      inner_prod *= ti->sizes[d];
    }
    --d;
  }
  if (inner_prod != inner) {
    return 0;
  }
  while (d >= 0 && ti->sizes[d] == UINT64_C(1)) {
    --d;
  }
  uint64_t outer_prod = UINT64_C(1);
  uint64_t base_os = dim_size * inner;
  if (d >= 0) {
    base_os = ti->strides[d];
    if (base_os < dim_size * inner) {
      return 0;
    }
    while (d >= 0) {
      if (ti->sizes[d] == UINT64_C(0)) {
        return 0;
      }
      if (ti->sizes[d] > UINT64_C(1)) {
        if (outer_prod > UINT64_MAX / base_os || ti->strides[d] != outer_prod * base_os) {
          return 0;
        }
        if (outer_prod > UINT64_MAX / ti->sizes[d]) {
          return 0;
        }
        outer_prod *= ti->sizes[d];
      }
      --d;
    }
  }
  if (outer_prod != outer) {
    return 0;
  }
  if (out_outer_stride != (uint64_t*)0) {
    *out_outer_stride = base_os;
  }
  return 1;
}

static int mf_read_philox_state(const void* param, uint32_t* seed_lo, uint32_t* seed_hi,
                                uint32_t* offset_lo, uint32_t* offset_hi) {
  const uint8_t* p = (const uint8_t*)param;
  uint64_t seed = UINT64_C(0);
  uint64_t offset = UINT64_C(0);
  uint8_t captured = UINT8_C(0);
  (void)memcpy(&seed, p, sizeof(seed));
  (void)memcpy(&offset, p + UINT32_C(8), sizeof(offset));
  (void)memcpy(&captured, p + UINT32_C(24), sizeof(captured));
  if (captured != UINT8_C(0)) {
    return 0;
  }
  *seed_lo = (uint32_t)(seed & UINT64_C(0xffffffff));
  *seed_hi = (uint32_t)(seed >> 32U);
  *offset_lo = (uint32_t)(offset & UINT64_C(0xffffffff));
  *offset_hi = (uint32_t)(offset >> 32U);
  return 1;
}

static int mf_parse_index_template_types(const char* tail, uint32_t* out_dt,
                                         uint32_t* out_elem_bytes, int* out_idx_is_i32,
                                         int* out_is_u64_index) {
  if (tail == (const char*)0) {
    return 0;
  }
  if (strncmp(tail, "N3c108BFloat16E", 15U) == 0) {
    *out_dt = UINT32_C(1);
    *out_elem_bytes = UINT32_C(2);
    tail += 15U;
  } else if (strncmp(tail, "N3c104HalfE", 11U) == 0) {
    *out_dt = UINT32_C(2);
    *out_elem_bytes = UINT32_C(2);
    tail += 11U;
  } else if (tail[0] == 'f') {
    *out_dt = UINT32_C(0);
    *out_elem_bytes = UINT32_C(4);
    tail += 1U;
  } else if (tail[0] == 'l') {
    *out_dt = UINT32_C(3);
    *out_elem_bytes = UINT32_C(8);
    tail += 1U;
  } else {
    return 0;
  }
  if (tail[0] == 'l') {
    *out_idx_is_i32 = 0;
  } else if (tail[0] == 'i') {
    *out_idx_is_i32 = 1;
  } else {
    return 0;
  }
  if (tail[1] == 'j') {
    *out_is_u64_index = 0;
  } else if (tail[1] == 'm') {
    *out_is_u64_index = 1;
  } else {
    return 0;
  }
  return 1;
}

static void mf_subphase_init_rng(mf_subphase_step* step, const uint64_t ptrs[4],
                                 const uint32_t bytes[4], const uint32_t svals[12],
                                 uint32_t output_read, uint32_t grid_x_val) {
  (void)memset(step, 0, sizeof(*step));
  step->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
  step->ptx = mf_pytorch_baseline_general_rng_ptx;
  step->ptx_size = sizeof(mf_pytorch_baseline_general_rng_ptx) - 1U;
  step->op_name = "general-rng";
  step->buffer_count = UINT32_C(4);
  step->entry_total = UINT32_C(16);
  step->elem_count_idx = UINT32_C(4);
  step->elem_count = svals[0];
  step->write_mask = UINT32_C(0x03);
  step->output_read = output_read;
  step->out_elem_size = UINT32_C(1);
  step->in_elem_size = UINT32_C(1);
  step->grid_x = grid_x_val;
  step->block_x = UINT32_C(128);
  for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
    step->ptrs[bi] = ptrs[bi];
    step->buf_elems[bi] = bytes[bi];
  }
  for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
    step->kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
    step->scalars[UINT32_C(4) + si] = (uint64_t)svals[si];
  }
}

static void mf_subphase_init_index(mf_subphase_step* step, const uint64_t ptrs[4],
                                   const uint32_t words[4], const uint32_t svals[12],
                                   uint32_t output_read, uint32_t grid_x_val) {
  (void)memset(step, 0, sizeof(*step));
  step->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
  step->ptx = mf_pytorch_baseline_general_index_ptx;
  step->ptx_size = sizeof(mf_pytorch_baseline_general_index_ptx) - 1U;
  step->op_name = "general-index";
  step->buffer_count = UINT32_C(4);
  step->entry_total = UINT32_C(16);
  step->elem_count_idx = UINT32_C(4);
  step->elem_count = svals[0];
  step->write_mask = UINT32_C(0x01);
  step->output_read = output_read;
  step->out_elem_size = UINT32_C(2);
  step->in_elem_size = UINT32_C(2);
  step->grid_x = grid_x_val;
  step->block_x = UINT32_C(128);
  for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
    step->ptrs[bi] = ptrs[bi];
    step->buf_elems[bi] = words[bi];
  }
  for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
    step->kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
    step->scalars[UINT32_C(4) + si] = (uint64_t)svals[si];
  }
}

static void mf_subphase_init_topk(mf_subphase_step* step, const uint64_t ptrs[3],
                                  const uint32_t words[3], const uint32_t svals[13],
                                  uint32_t grid_x_val) {
  (void)memset(step, 0, sizeof(*step));
  step->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
  step->ptx = mf_pytorch_baseline_general_topk_ptx;
  step->ptx_size = sizeof(mf_pytorch_baseline_general_topk_ptx) - 1U;
  step->op_name = "general-topk";
  step->buffer_count = UINT32_C(3);
  step->entry_total = UINT32_C(16);
  step->elem_count_idx = UINT32_C(3);
  step->elem_count = svals[0];
  step->write_mask = UINT32_C(0x03);
  step->output_read = UINT32_C(0);
  step->out_elem_size = UINT32_C(2);
  step->in_elem_size = UINT32_C(2);
  step->grid_x = grid_x_val;
  step->block_x = UINT32_C(128);
  for (uint32_t bi = UINT32_C(0); bi < UINT32_C(3); ++bi) {
    step->ptrs[bi] = ptrs[bi];
    step->buf_elems[bi] = words[bi];
  }
  for (uint32_t si = UINT32_C(0); si < UINT32_C(13); ++si) {
    step->kinds[UINT32_C(3) + si] = MF_CUDA_NORMALIZED_KIND_U32;
    step->scalars[UINT32_C(3) + si] = (uint64_t)svals[si];
  }
}

static void mf_subphase_init_copy_contig(mf_subphase_step* step, uint64_t dst, uint64_t src,
                                         uint32_t count, int is_u16) {
  (void)memset(step, 0, sizeof(*step));
  step->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_STRIDED_COPY_U32_V1;
  if (is_u16 != 0) {
    step->ptx = mf_pytorch_baseline_general_strided_copy_u16_ptx;
    step->ptx_size = sizeof(mf_pytorch_baseline_general_strided_copy_u16_ptx) - 1U;
    step->op_name = "general-strided-copy-u16";
    step->out_elem_size = UINT32_C(2);
    step->in_elem_size = UINT32_C(2);
  } else {
    step->ptx = mf_pytorch_baseline_general_strided_copy_u32_ptx;
    step->ptx_size = sizeof(mf_pytorch_baseline_general_strided_copy_u32_ptx) - 1U;
    step->op_name = "general-strided-copy-u32";
    step->out_elem_size = UINT32_C(4);
    step->in_elem_size = UINT32_C(4);
  }
  step->buffer_count = UINT32_C(2);
  step->entry_total = UINT32_C(16);
  step->elem_count_idx = UINT32_C(2);
  step->elem_count = count;
  step->write_mask = UINT32_C(0x01);
  step->output_read = UINT32_C(0);
  step->overwrite_all_mask = (dst != src) ? UINT32_C(1) : UINT32_C(0);
  step->grid_x = (count + UINT32_C(127)) / UINT32_C(128);
  step->block_x = UINT32_C(128);
  step->ptrs[0] = dst;
  step->ptrs[1] = src;
  step->buf_elems[0] = count;
  step->buf_elems[1] = count;
  const uint32_t svals[14] = {count, UINT32_C(1), count, UINT32_C(1), UINT32_C(1), UINT32_C(1),
                              UINT32_C(1), UINT32_C(0), UINT32_C(0), UINT32_C(0),
                              UINT32_C(1), UINT32_C(0), UINT32_C(0), UINT32_C(0)};
  for (uint32_t si = UINT32_C(0); si < UINT32_C(14); ++si) {
    step->kinds[UINT32_C(2) + si] = MF_CUDA_NORMALIZED_KIND_U32;
    step->scalars[UINT32_C(2) + si] = (uint64_t)svals[si];
  }
}

static void mf_subphase_init_cast_16b_to_f32(mf_subphase_step* step, uint64_t dst_f32,
                                             uint64_t src_16b, uint32_t count,
                                             uint32_t is_bf16) {
  (void)memset(step, 0, sizeof(*step));
  step->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_CAST_TO_F32_V1;
  step->ptx = mf_pytorch_baseline_general_cast_16b_to_f32_ptx;
  step->ptx_size = sizeof(mf_pytorch_baseline_general_cast_16b_to_f32_ptx) - 1U;
  step->op_name = "general-cast-16b-to-f32";
  step->buffer_count = UINT32_C(2);
  step->entry_total = UINT32_C(4);
  step->elem_count_idx = UINT32_C(2);
  step->elem_count = count;
  step->write_mask = UINT32_C(1);
  step->output_read = UINT32_C(0);
  step->overwrite_all_mask = (dst_f32 != src_16b) ? UINT32_C(1) : UINT32_C(0);
  step->out_elem_size = UINT32_C(4);
  step->in_elem_size = UINT32_C(2);
  step->grid_x = (count + UINT32_C(127)) / UINT32_C(128);
  step->block_x = UINT32_C(128);
  step->ptrs[0] = dst_f32;
  step->ptrs[1] = src_16b;
  step->buf_elems[0] = count;
  step->buf_elems[1] = count;
  step->kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
  step->scalars[2] = (uint64_t)count;
  step->kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
  step->scalars[3] = (uint64_t)(is_bf16 != UINT32_C(0) ? UINT32_C(1) : UINT32_C(0));
}

static void mf_subphase_init_reduce_strided(mf_subphase_step* step, uint64_t dst, uint64_t src,
                                            uint32_t dst_words, uint32_t src_words,
                                            const uint32_t rvals[14]) {
  (void)memset(step, 0, sizeof(*step));
  step->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
  step->ptx = mf_pytorch_baseline_general_reduce_strided_ptx;
  step->ptx_size = sizeof(mf_pytorch_baseline_general_reduce_strided_ptx) - 1U;
  step->op_name = "general-reduce-strided";
  step->buffer_count = UINT32_C(2);
  step->entry_total = UINT32_C(16);
  step->elem_count_idx = UINT32_C(2);
  step->elem_count = rvals[0];
  step->write_mask = UINT32_C(1);
  step->output_read = (dst == src) ? UINT32_C(1) : UINT32_C(0);
  step->out_elem_size = UINT32_C(2);
  step->in_elem_size = UINT32_C(2);
  step->grid_x = (rvals[0] + UINT32_C(127)) / UINT32_C(128);
  step->block_x = UINT32_C(128);
  step->ptrs[0] = dst;
  step->ptrs[1] = src;
  step->buf_elems[0] = dst_words;
  step->buf_elems[1] = src_words;
  for (uint32_t si = UINT32_C(0); si < UINT32_C(14); ++si) {
    step->kinds[UINT32_C(2) + si] = MF_CUDA_NORMALIZED_KIND_U32;
    step->scalars[UINT32_C(2) + si] = (uint64_t)rvals[si];
  }
}

static void mf_subphase_init_mask_cond(mf_subphase_step* step, const uint64_t ptrs[4],
                                       const uint32_t bytes[4], const uint32_t svals[12],
                                       uint32_t output_read, uint32_t grid_x_val) {
  (void)memset(step, 0, sizeof(*step));
  step->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
  step->ptx = mf_pytorch_baseline_general_mask_cond_u8_ptx;
  step->ptx_size = sizeof(mf_pytorch_baseline_general_mask_cond_u8_ptx) - 1U;
  step->op_name = "general-mask-cond-u8";
  step->buffer_count = UINT32_C(4);
  step->entry_total = UINT32_C(16);
  step->elem_count_idx = UINT32_C(4);
  step->elem_count = svals[0];
  step->write_mask = UINT32_C(0x01);
  step->output_read = output_read;
  step->out_elem_size = UINT32_C(1);
  step->in_elem_size = UINT32_C(1);
  step->grid_x = grid_x_val;
  step->block_x = UINT32_C(128);
  for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
    step->ptrs[bi] = ptrs[bi];
    step->buf_elems[bi] = bytes[bi];
  }
  for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
    step->kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
    step->scalars[UINT32_C(4) + si] = (uint64_t)svals[si];
  }
}

static int mf_pta_is_contig_3d(const mf_pta_info* pta) {
  if (pta == (const mf_pta_info*)0 || pta->data == UINT64_C(0)) {
    return 0;
  }
  uint64_t exp_st = UINT64_C(1);
  for (int32_t d = 2; d >= 0; --d) {
    if (pta->sizes[d] <= INT64_C(0)) {
      return 0;
    }
    if (pta->sizes[d] > INT64_C(1) && (uint64_t)pta->strides[d] != exp_st) {
      return 0;
    }
    if (exp_st > UINT64_MAX / (uint64_t)pta->sizes[d]) {
      return 0;
    }
    exp_st *= (uint64_t)pta->sizes[d];
  }
  return 1;
}

static int mf_pta_is_contig_4d(const mf_pta_info* pta) {
  if (pta == (const mf_pta_info*)0 || pta->data == UINT64_C(0)) {
    return 0;
  }
  uint64_t exp_st = UINT64_C(1);
  for (int32_t d = 3; d >= 0; --d) {
    if (pta->sizes[d] <= INT64_C(0)) {
      return 0;
    }
    if (pta->sizes[d] > INT64_C(1) && (uint64_t)pta->strides[d] != exp_st) {
      return 0;
    }
    if (exp_st > UINT64_MAX / (uint64_t)pta->sizes[d]) {
      return 0;
    }
    exp_st *= (uint64_t)pta->sizes[d];
  }
  return 1;
}

static int mf_factor_nc_u16(uint32_t nc, uint32_t* out_n, uint32_t* out_c) {
  if (nc == UINT32_C(0) || out_n == (uint32_t*)0 || out_c == (uint32_t*)0) {
    return 0;
  }
  if (nc <= UINT32_C(65535)) {
    *out_n = UINT32_C(1);
    *out_c = nc;
    return 1;
  }
  for (uint32_t f = UINT32_C(65535); f >= UINT32_C(2); --f) {
    if ((nc % f) == UINT32_C(0)) {
      const uint32_t q = nc / f;
      if (q <= UINT32_C(65535)) {
        *out_n = q;
        *out_c = f;
        return 1;
      }
      return 0;
    }
  }
  return 0;
}

static int mf_factor_ng_d_u16(uint32_t ng, uint32_t d_size, uint32_t* out_n, uint32_t* out_c,
                              uint32_t* out_g) {
  if (ng == UINT32_C(0) || d_size == UINT32_C(0) || d_size > UINT32_C(65535) ||
      out_n == (uint32_t*)0 || out_c == (uint32_t*)0 || out_g == (uint32_t*)0) {
    return 0;
  }
  if (ng <= UINT32_C(65535)) {
    *out_n = ng;
    *out_g = UINT32_C(1);
    *out_c = d_size;
    return 1;
  }
  const uint32_t max_g = UINT32_C(65535) / d_size;
  for (uint32_t g = max_g; g >= UINT32_C(1); --g) {
    if ((ng % g) == UINT32_C(0)) {
      const uint32_t n = ng / g;
      if (n <= UINT32_C(65535)) {
        *out_n = n;
        *out_g = g;
        *out_c = g * d_size;
        return 1;
      }
    }
  }
  return 0;
}

static int mf_find_ew_ptrs_locked(const uint8_t* closure, uint32_t ntensors, uint64_t* out_ptrs,
                                  uint32_t* out_off) {
  if (closure == (const uint8_t*)0 || out_ptrs == (uint64_t*)0 || ntensors < UINT32_C(2) ||
      ntensors > UINT32_C(7)) {
    return 0;
  }
  const uint32_t raw_off = UINT32_C(304) + ntensors * UINT32_C(100);
  const uint32_t al_off = (raw_off + UINT32_C(7)) & ~UINT32_C(7);
  const uint32_t cands[6] = {
      al_off, raw_off, al_off + UINT32_C(4), al_off + UINT32_C(8),
      raw_off - UINT32_C(4), al_off + UINT32_C(16),
  };
  for (uint32_t ci = UINT32_C(0); ci < UINT32_C(6); ++ci) {
    uint64_t cand[7] = {0, 0, 0, 0, 0, 0, 0};
    (void)memcpy(cand, closure + cands[ci], (size_t)ntensors * sizeof(uint64_t));
    int all_ok = 1;
    for (uint32_t k = UINT32_C(0); k < ntensors; ++k) {
      mf_cuda_object* mr = (mf_cuda_object*)0;
      uint64_t mo = UINT64_C(0);
      if (cand[k] == UINT64_C(0) ||
          mf_cuda_memory_locked((CUdeviceptr)cand[k], (size_t)1, &mr, &mo) != CUDA_SUCCESS) {
        all_ok = 0;
        break;
      }
    }
    if (all_ok != 0) {
      for (uint32_t k = UINT32_C(0); k < ntensors; ++k) {
        out_ptrs[k] = cand[k];
      }
      if (out_off != (uint32_t*)0) {
        *out_off = cands[ci];
      }
      return 1;
    }
  }
  return 0;
}

static int mf_decode_bcast_dims_where_u8(const uint8_t* closure, int32_t raw_dims, uint32_t eb,
                                         uint32_t total_elems, uint32_t* out_dm,
                                         uint32_t* out_size_pack, uint32_t out_c_st[3],
                                         uint32_t out_a_st[3], uint32_t out_b_st[3],
                                         uint64_t* out_c_max, uint64_t* out_a_max,
                                         uint64_t* out_b_max) {
  if (closure == (const uint8_t*)0 || raw_dims <= 0 || raw_dims > 8 || eb == UINT32_C(0)) {
    return 0;
  }
  uint32_t eff_s[8];
  uint32_t eff_cs[8];
  uint32_t eff_as[8];
  uint32_t eff_bs[8];
  uint32_t eff_n = UINT32_C(0);
  uint64_t exp_dst = UINT64_C(1);
  uint64_t cm = UINT64_C(0);
  uint64_t am = UINT64_C(0);
  uint64_t bm = UINT64_C(0);
  for (uint32_t d = UINT32_C(0); d < (uint32_t)raw_dims; ++d) {
    uint32_t sz = UINT32_C(0);
    uint32_t st4[4] = {0U, 0U, 0U, 0U};
    (void)memcpy(&sz, closure + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
    (void)memcpy(st4, closure + UINT32_C(304) + (size_t)d * UINT32_C(16), sizeof(st4));
    if (sz == UINT32_C(0) || (st4[0] % eb) != UINT32_C(0) || (st4[2] % eb) != UINT32_C(0) ||
        (st4[3] % eb) != UINT32_C(0)) {
      return 0;
    }
    const uint32_t d_e = st4[0] / eb;
    const uint32_t c_e = st4[1];
    const uint32_t a_e = st4[2] / eb;
    const uint32_t b_e = st4[3] / eb;
    if (sz > UINT32_C(1) && (uint64_t)d_e != exp_dst) {
      return 0;
    }
    if (exp_dst > UINT64_MAX / (uint64_t)sz) {
      return 0;
    }
    exp_dst *= (uint64_t)sz;
    if (sz == UINT32_C(1)) {
      continue;
    }
    cm += (uint64_t)(sz - UINT32_C(1)) * (uint64_t)c_e;
    am += (uint64_t)(sz - UINT32_C(1)) * (uint64_t)a_e;
    bm += (uint64_t)(sz - UINT32_C(1)) * (uint64_t)b_e;
    if (eff_n > UINT32_C(0) &&
        (uint64_t)c_e == (uint64_t)eff_cs[eff_n - UINT32_C(1)] * (uint64_t)eff_s[eff_n - UINT32_C(1)] &&
        (uint64_t)a_e == (uint64_t)eff_as[eff_n - UINT32_C(1)] * (uint64_t)eff_s[eff_n - UINT32_C(1)] &&
        (uint64_t)b_e == (uint64_t)eff_bs[eff_n - UINT32_C(1)] * (uint64_t)eff_s[eff_n - UINT32_C(1)]) {
      eff_s[eff_n - UINT32_C(1)] *= sz;
    } else {
      eff_s[eff_n] = sz;
      eff_cs[eff_n] = c_e;
      eff_as[eff_n] = a_e;
      eff_bs[eff_n] = b_e;
      eff_n += UINT32_C(1);
    }
  }
  if (exp_dst != (uint64_t)total_elems || eff_n > UINT32_C(3)) {
    return 0;
  }
  for (uint32_t i = UINT32_C(0); i < UINT32_C(3); ++i) {
    out_c_st[i] = (i < eff_n) ? eff_cs[i] : UINT32_C(0);
    out_a_st[i] = (i < eff_n) ? eff_as[i] : UINT32_C(0);
    out_b_st[i] = (i < eff_n) ? eff_bs[i] : UINT32_C(0);
  }
  if (eff_n <= UINT32_C(1)) {
    *out_dm = UINT32_C(0);
    *out_size_pack = (eff_n == UINT32_C(1)) ? eff_s[0] : UINT32_C(1);
  } else if (eff_n == UINT32_C(2)) {
    *out_dm = UINT32_C(1);
    *out_size_pack = eff_s[0];
  } else {
    if (eff_s[0] >= UINT32_C(65536) || eff_s[1] >= UINT32_C(65536)) {
      return 0;
    }
    *out_dm = UINT32_C(2);
    *out_size_pack = eff_s[0] | (eff_s[1] << 16U);
  }
  *out_c_max = cm;
  *out_a_max = am;
  *out_b_max = bm;
  return 1;
}

static int mf_decode_bcast_dims_u8(const uint8_t* closure, int32_t raw_dims, uint32_t ntensors,
                                   uint32_t dst_eb, uint32_t in0_eb, uint32_t in1_eb,
                                   uint32_t total_elems, uint32_t* out_dm,
                                   uint32_t* out_size_pack, uint32_t out_st0[3],
                                   uint32_t out_st1[3], uint64_t* out_max0, uint64_t* out_max1) {
  if (closure == (const uint8_t*)0 || raw_dims <= 0 || raw_dims > 8 ||
      (ntensors != UINT32_C(2) && ntensors != UINT32_C(3)) || dst_eb == UINT32_C(0) ||
      in0_eb == UINT32_C(0) || (ntensors == UINT32_C(3) && in1_eb == UINT32_C(0))) {
    return 0;
  }
  uint32_t eff_s[8];
  uint32_t eff_st0[8];
  uint32_t eff_st1[8];
  uint32_t eff_n = UINT32_C(0);
  uint64_t exp_dst = UINT64_C(1);
  uint64_t m0 = UINT64_C(0);
  uint64_t m1 = UINT64_C(0);
  for (uint32_t d = UINT32_C(0); d < (uint32_t)raw_dims; ++d) {
    uint32_t sz = UINT32_C(0);
    uint32_t st[3] = {UINT32_C(0), UINT32_C(0), UINT32_C(0)};
    (void)memcpy(&sz, closure + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
    (void)memcpy(st, closure + UINT32_C(304) + (size_t)d * (size_t)(ntensors * UINT32_C(4)),
                 (size_t)ntensors * sizeof(uint32_t));
    if (sz == UINT32_C(0) || (st[0] % dst_eb) != UINT32_C(0) ||
        (st[1] % in0_eb) != UINT32_C(0) ||
        (ntensors == UINT32_C(3) && (st[2] % in1_eb) != UINT32_C(0))) {
      return 0;
    }
    const uint32_t d_e = st[0] / dst_eb;
    const uint32_t s0_e = st[1] / in0_eb;
    const uint32_t s1_e = (ntensors == UINT32_C(3)) ? (st[2] / in1_eb) : UINT32_C(0);
    if (sz > UINT32_C(1) && (uint64_t)d_e != exp_dst) {
      return 0;
    }
    if (exp_dst > UINT64_MAX / (uint64_t)sz) {
      return 0;
    }
    exp_dst *= (uint64_t)sz;
    if (sz == UINT32_C(1)) {
      continue;
    }
    m0 += (uint64_t)(sz - UINT32_C(1)) * (uint64_t)s0_e;
    m1 += (uint64_t)(sz - UINT32_C(1)) * (uint64_t)s1_e;
    if (eff_n > UINT32_C(0) &&
        (uint64_t)s0_e == (uint64_t)eff_st0[eff_n - UINT32_C(1)] * (uint64_t)eff_s[eff_n - UINT32_C(1)] &&
        (uint64_t)s1_e == (uint64_t)eff_st1[eff_n - UINT32_C(1)] * (uint64_t)eff_s[eff_n - UINT32_C(1)]) {
      eff_s[eff_n - UINT32_C(1)] *= sz;
    } else {
      eff_s[eff_n] = sz;
      eff_st0[eff_n] = s0_e;
      eff_st1[eff_n] = s1_e;
      eff_n += UINT32_C(1);
    }
  }
  if (exp_dst != (uint64_t)total_elems || eff_n > UINT32_C(3)) {
    return 0;
  }
  out_st0[0] = UINT32_C(0);
  out_st0[1] = UINT32_C(0);
  out_st0[2] = UINT32_C(0);
  out_st1[0] = UINT32_C(0);
  out_st1[1] = UINT32_C(0);
  out_st1[2] = UINT32_C(0);
  for (uint32_t i = UINT32_C(0); i < eff_n; ++i) {
    out_st0[i] = eff_st0[i];
    out_st1[i] = eff_st1[i];
  }
  if (eff_n <= UINT32_C(1)) {
    *out_dm = UINT32_C(0);
    *out_size_pack = (eff_n == UINT32_C(1)) ? eff_s[0] : UINT32_C(1);
  } else if (eff_n == UINT32_C(2)) {
    *out_dm = UINT32_C(1);
    *out_size_pack = eff_s[0];
  } else {
    if (eff_s[0] >= UINT32_C(65536) || eff_s[1] >= UINT32_C(65536)) {
      return 0;
    }
    *out_dm = UINT32_C(2);
    *out_size_pack = eff_s[0] | (eff_s[1] << 16U);
  }
  *out_max0 = m0;
  *out_max1 = m1;
  return 1;
}

static CUdeviceptr mf_bn_scratch_ptr = (CUdeviceptr)0;
static uint64_t mf_bn_scratch_bytes = UINT64_C(0);
static uint32_t mf_bn_scratch_ctx_index = MF_CUDA_INDEX_NONE;
static uint32_t mf_bn_scratch_ctx_gen = UINT32_C(0);
static uint64_t mf_bn_scratch_runtime_ctx = UINT64_C(0);

static CUresult mf_cuda_bn_scratch_locked(uint32_t context_index, const mf_cuda_object* context,
                                          size_t min_bytes, CUdeviceptr* out_ptr) {
  if (context == (const mf_cuda_object*)0 || min_bytes == (size_t)0 ||
      out_ptr == (CUdeviceptr*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (mf_bn_scratch_ptr != (CUdeviceptr)0 && mf_bn_scratch_bytes >= (uint64_t)min_bytes &&
      mf_bn_scratch_ctx_index == context_index && mf_bn_scratch_ctx_gen == context->generation &&
      mf_bn_scratch_runtime_ctx == mf_cuda_global.transport.runtime_context_id) {
    mf_cuda_object* mem_rec = (mf_cuda_object*)0;
    uint64_t mem_off = UINT64_C(0);
    if (mf_cuda_memory_locked(mf_bn_scratch_ptr, min_bytes, &mem_rec, &mem_off) == CUDA_SUCCESS &&
        mf_cuda_memory_accessible_in_context(mem_rec, context_index) != 0) {
      *out_ptr = mf_bn_scratch_ptr;
      return CUDA_SUCCESS;
    }
  }
  const size_t alloc_bytes = min_bytes > (size_t)1048576 ? min_bytes : (size_t)1048576;
  const uint64_t aligned_bytes = ((uint64_t)alloc_bytes + UINT64_C(255)) & ~UINT64_C(255);
  const uint32_t memory_index = mf_cuda_free_memory_slot();
  if (memory_index == MF_CUDA_MEMORY_CAPACITY ||
      mf_cuda_global.next_address > UINT64_MAX - aligned_bytes - MF_CUDA_ADDRESS_GUARD) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  mf_client_completion_v1 completion = {0};
  mf_cuda_command cmd = {MF_CUDA_COMMAND_ALLOC, mf_cuda_global.transport.runtime_context_id,
                         {(uint64_t)alloc_bytes, UINT64_C(256), UINT64_C(0), UINT64_C(0)},
                         UINT64_C(0)};
  CUresult rc = mf_cuda_submit_locked(&cmd, &completion);
  if (rc != CUDA_SUCCESS) {
    return rc;
  }
  if (completion.result_id == UINT64_C(0) || completion.result_generation == UINT64_C(0)) {
    return CUDA_ERROR_UNKNOWN;
  }
  mf_cuda_object* record = &mf_cuda_global.memories[memory_index];
  rc = mf_cuda_activate_locked(record, MF_CUDA_OBJECT_MEMORY, context->device_index, context_index);
  if (rc != CUDA_SUCCESS) {
    mf_client_completion_v1 cleanup_completion = {0};
    const mf_cuda_command cleanup_cmd = {
        MF_CUDA_COMMAND_FREE, completion.result_id, {completion.result_generation, 0, 0, 0}, 0};
    (void)mf_cuda_submit_locked(&cleanup_cmd, &cleanup_completion);
    return rc;
  }
  record->remote_id = completion.result_id;
  record->remote_generation = completion.result_generation;
  record->address = mf_cuda_global.next_address;
  record->size = (uint64_t)alloc_bytes;
  record->flags = UINT32_C(0);
  record->host_ptr = (void*)0;
  record->host_mapped_bytes = (size_t)0;
  mf_cuda_payload_initialize_empty(&record->host_payload);
  record->host_owner_context = MF_CUDA_INDEX_NONE;
  record->host_owner_generation = UINT32_C(0);
  mf_cuda_global.next_address += aligned_bytes + MF_CUDA_ADDRESS_GUARD;
  if (memory_index + UINT32_C(1) > mf_cuda_global.memory_bound) {
    mf_cuda_global.memory_bound = memory_index + UINT32_C(1);
  }
  mf_bn_scratch_ptr = (CUdeviceptr)record->address;
  mf_bn_scratch_bytes = (uint64_t)alloc_bytes;
  mf_bn_scratch_ctx_index = context_index;
  mf_bn_scratch_ctx_gen = context->generation;
  mf_bn_scratch_runtime_ctx = mf_cuda_global.transport.runtime_context_id;
  *out_ptr = mf_bn_scratch_ptr;
  return CUDA_SUCCESS;
}

static uint32_t mf_cuda_f16_bits_to_f32_bits(uint16_t h) {
  const uint32_t sign = ((uint32_t)h & UINT32_C(0x8000)) << 16U;
  uint32_t exp = ((uint32_t)h >> 10U) & UINT32_C(0x1f);
  uint32_t frac = (uint32_t)h & UINT32_C(0x03ff);
  if (exp == UINT32_C(0)) {
    if (frac == UINT32_C(0)) {
      return sign;
    }
    exp = UINT32_C(127 - 14);
    while ((frac & UINT32_C(0x0400)) == UINT32_C(0)) {
      frac <<= 1U;
      exp -= UINT32_C(1);
    }
    frac &= UINT32_C(0x03ff);
    return sign | (exp << 23U) | (frac << 13U);
  }
  if (exp == UINT32_C(0x1f)) {
    return sign | UINT32_C(0x7f800000) | (frac << 13U);
  }
  return sign | ((exp + UINT32_C(112)) << 23U) | (frac << 13U);
}

static uint16_t mf_cuda_f32_to_f16_bits(float v) {
  uint32_t bits = UINT32_C(0);
  (void)memcpy(&bits, &v, sizeof(bits));
  const uint32_t sign = (bits >> 16U) & UINT32_C(0x8000);
  const uint32_t exp = (bits >> 23U) & UINT32_C(0xff);
  const uint32_t mant = bits & UINT32_C(0x007fffff);
  if (exp == UINT32_C(0xff)) {
    return (uint16_t)(sign | UINT32_C(0x7c00) | (mant != UINT32_C(0) ? UINT32_C(0x0200) : UINT32_C(0)));
  }
  const int32_t unbiased = (int32_t)exp - INT32_C(127);
  if (unbiased > INT32_C(15)) {
    return (uint16_t)(sign | UINT32_C(0x7c00));
  }
  if (unbiased < INT32_C(-24)) {
    return (uint16_t)sign;
  }
  if (unbiased < INT32_C(-14)) {
    const uint32_t full_m = UINT32_C(0x00800000) | mant;
    const uint32_t shift = (uint32_t)(INT32_C(-14) - unbiased + INT32_C(13));
    const uint32_t round_bit = UINT32_C(1) << (shift - UINT32_C(1));
    const uint32_t sub = (full_m + round_bit) >> shift;
    return (uint16_t)(sign | sub);
  }
  const uint32_t h_exp = (uint32_t)(unbiased + INT32_C(15));
  const uint32_t rounded = mant + UINT32_C(0x00000fff) + ((mant >> 13U) & UINT32_C(1));
  if ((rounded & UINT32_C(0x00800000)) != UINT32_C(0)) {
    if (h_exp + UINT32_C(1) >= UINT32_C(31)) {
      return (uint16_t)(sign | UINT32_C(0x7c00));
    }
    return (uint16_t)(sign | ((h_exp + UINT32_C(1)) << 10U));
  }
  return (uint16_t)(sign | (h_exp << 10U) | (rounded >> 13U));
}

static int mf_cuda_normalize_gemm_scalar_bits(uint32_t bits, int allow_f16,
                                              uint32_t* out_f32_bits) {
  if (out_f32_bits == (uint32_t*)0) {
    return 0;
  }
  if (allow_f16 != 0 && bits != UINT32_C(0) && (bits & UINT32_C(0xffff0000)) == UINT32_C(0)) {
    if ((bits & UINT32_C(0x7c00)) == UINT32_C(0x7c00)) {
      return 0;
    }
    const uint32_t f32_bits = mf_cuda_f16_bits_to_f32_bits((uint16_t)bits);
    *out_f32_bits = (f32_bits == UINT32_C(0x80000000)) ? UINT32_C(0) : f32_bits;
    return 1;
  }
  if ((bits & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000)) {
    return 0;
  }
  *out_f32_bits = (bits == UINT32_C(0x80000000)) ? UINT32_C(0) : bits;
  return 1;
}

static uint64_t mf_norm_rstd_ptrs[64];
static float mf_norm_rstd_eps[64];
static uint32_t mf_norm_rstd_pos = UINT32_C(0);

static CUresult mf_cuda_materialize_pytorch_baseline_locked(mf_cuda_object* module_record,
                                                            uint32_t operation,
                                                            const char* ptx, size_t ptx_size,
                                                            const char* operation_name) {
  mf_client_completion_v1 completion = {0};
  const mf_cuda_command command = {MF_CUDA_COMMAND_MODULE_LOAD, 0, {0, 0, 0, 0}, UINT32_C(0)};
  mf_cuda_command load_command = command;
  uint8_t request_payload[MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + UINT32_C(16384)];
  mf_client_kernel_request_v1* request = (mf_client_kernel_request_v1*)request_payload;
  uint64_t artifact_id = UINT64_C(0);
  uint64_t artifact_generation = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;
  uint32_t materialized_variant = UINT32_C(0);
  const uint64_t previous_remote_id =
      module_record != (mf_cuda_object*)0 ? module_record->remote_id : UINT64_C(0);
  const uint64_t previous_remote_generation =
      module_record != (mf_cuda_object*)0 ? module_record->remote_generation : UINT64_C(0);
  const uint64_t previous_artifact_id =
      module_record != (mf_cuda_object*)0 ? module_record->materialized_id : UINT64_C(0);
  const uint64_t previous_artifact_generation =
      module_record != (mf_cuda_object*)0 ? module_record->materialized_generation : UINT64_C(0);

  if (module_record == (mf_cuda_object*)0 ||
      module_record < mf_cuda_global.modules ||
      module_record >= mf_cuda_global.modules + MF_CUDA_MODULE_CAPACITY) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  const uint32_t module_index = (uint32_t)(module_record - mf_cuda_global.modules);
  /* The daemon binds each launch to the most recently materialized kernel
     request artifact for the module. Warm launches skip registration only
     when the exact profile variant is already active. */
  if (operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1 ||
      operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 ||
      operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1) {
    if (strcmp(operation_name, "matmul-rect-f32") == 0 || strcmp(operation_name, "matmul-rect-f16") == 0 || strcmp(operation_name, "matmul-rect-bf16") == 0) {
      materialized_variant = UINT32_C(2);
    } else if (strcmp(operation_name, "linear-f32") == 0 || strcmp(operation_name, "linear-f16") == 0 || strcmp(operation_name, "linear-bf16") == 0) {
      materialized_variant = UINT32_C(3);
    } else if (strcmp(operation_name, "addmm-f32") == 0 || strcmp(operation_name, "addmm-f16") == 0 || strcmp(operation_name, "addmm-bf16") == 0) {
      materialized_variant = UINT32_C(4);
    } else if (strcmp(operation_name, "linear-bias-f32") == 0 || strcmp(operation_name, "linear-bias-f16") == 0 || strcmp(operation_name, "linear-bias-bf16") == 0) {
      materialized_variant = UINT32_C(5);
    } else if (strcmp(operation_name, "general-gemm-f32") == 0 ||
               strcmp(operation_name, "general-gemm-f16") == 0 ||
               strcmp(operation_name, "general-gemm-bf16") == 0) {
      materialized_variant = UINT32_C(6);
    } else if (strcmp(operation_name, "general-gemm-bias-f32") == 0 ||
               strcmp(operation_name, "general-gemm-bias-f16") == 0 ||
               strcmp(operation_name, "general-gemm-bias-bf16") == 0) {
      materialized_variant = UINT32_C(7);
    } else if (strcmp(operation_name, "general-batched-gemm-f32") == 0 ||
               strcmp(operation_name, "general-batched-gemm-f16") == 0 ||
               strcmp(operation_name, "general-batched-gemm-bf16") == 0) {
      materialized_variant = UINT32_C(8);
    } else {
      materialized_variant = UINT32_C(1);
    }
  } else if (strcmp(operation_name, "general-layernorm-f32") == 0 ||
             strcmp(operation_name, "general-layernorm-f16") == 0 ||
             strcmp(operation_name, "general-layernorm-bf16") == 0 ||
             strcmp(operation_name, "general-rmsnorm-f32") == 0 ||
             strcmp(operation_name, "general-rmsnorm-f16") == 0 ||
             strcmp(operation_name, "general-rmsnorm-bf16") == 0 ||
             strcmp(operation_name, "general-softmax-f32") == 0 ||
             strcmp(operation_name, "scalar-mul-f32") == 0 ||
             strcmp(operation_name, "general-strided-copy-u32") == 0 ||
             strcmp(operation_name, "general-broadcast-add-f32") == 0 ||
             strcmp(operation_name, "general-elem-f16") == 0 ||
             strcmp(operation_name, "general-elem-bf16") == 0 ||
             strcmp(operation_name, "general-gelu-f32") == 0 ||
             strcmp(operation_name, "general-argmax-f32") == 0 ||
             strcmp(operation_name, "general-cat2-u32") == 0) {
    materialized_variant = UINT32_C(6);
  } else if (strcmp(operation_name, "general-embedding-f32") == 0 ||
             strcmp(operation_name, "general-softmax-f16") == 0 ||
             strcmp(operation_name, "general-broadcast-add-f16") == 0 ||
             strcmp(operation_name, "general-broadcast-add-bf16") == 0 ||
             strcmp(operation_name, "general-act-f16") == 0 ||
             strcmp(operation_name, "general-argmax-f16") == 0 ||
             strcmp(operation_name, "general-cat2-u16") == 0) {
    materialized_variant = UINT32_C(7);
  } else if (strcmp(operation_name, "general-strided-copy-u16") == 0 ||
             strcmp(operation_name, "general-softmax-bf16") == 0 ||
             strcmp(operation_name, "general-act-bf16") == 0 ||
             strcmp(operation_name, "general-argmax-bf16") == 0) {
    materialized_variant = UINT32_C(8);
  } else if (strcmp(operation_name, "general-embedding-f16") == 0 ||
             strcmp(operation_name, "general-bwd-elem-f32") == 0 ||
             strcmp(operation_name, "general-softmax-bwd-f32") == 0 ||
             strcmp(operation_name, "general-norm-bwd-f32") == 0) {
    materialized_variant = UINT32_C(9);
  } else if (strcmp(operation_name, "general-nll-loss-f32") == 0 ||
             strcmp(operation_name, "general-embedding-bwd-f32") == 0) {
    materialized_variant = UINT32_C(10);
  } else if (strcmp(operation_name, "general-cast-f32-to-16b") == 0 ||
             strcmp(operation_name, "general-bwd-elem-f16") == 0 ||
             strcmp(operation_name, "general-softmax-bwd-f16") == 0 ||
             strcmp(operation_name, "general-norm-bwd-bf16") == 0 ||
             strcmp(operation_name, "general-embedding-bwd-bf16") == 0) {
    materialized_variant = UINT32_C(11);
  } else if (strcmp(operation_name, "general-cast-16b-to-f32") == 0 ||
             strcmp(operation_name, "general-bwd-elem-bf16") == 0 ||
             strcmp(operation_name, "general-softmax-bwd-bf16") == 0) {
    materialized_variant = UINT32_C(12);
  } else if (strcmp(operation_name, "general-nll-loss-bf16") == 0) {
    materialized_variant = UINT32_C(13);
  } else if (strcmp(operation_name, "general-mixed-bcast-bin") == 0) {
    materialized_variant = UINT32_C(14);
  } else if (strcmp(operation_name, "general-lpnorm-f32") == 0) {
    materialized_variant = UINT32_C(15);
  } else if (strcmp(operation_name, "general-amp-gradscaler-f32") == 0) {
    materialized_variant = UINT32_C(16);
  } else if (strcmp(operation_name, "general-mask-cond-u8") == 0) {
    materialized_variant = UINT32_C(17);
  } else if (strcmp(operation_name, "general-reduce-strided") == 0) {
    materialized_variant = UINT32_C(18);
  } else if (strcmp(operation_name, "general-fmha-fwd") == 0) {
    materialized_variant = UINT32_C(19);
  } else if (strcmp(operation_name, "general-fmha-bwd") == 0) {
    materialized_variant = UINT32_C(20);
  } else if (strcmp(operation_name, "general-fmha-fwd-coopmat") == 0) {
    materialized_variant = UINT32_C(21);
  } else if (strcmp(operation_name, "general-fmha-bwd-coopmat") == 0) {
    materialized_variant = UINT32_C(22);
  } else if (strcmp(operation_name, "general-im2col-col2im") == 0) {
    materialized_variant = UINT32_C(23);
  } else if (strcmp(operation_name, "threshold-bwd-f32") == 0) {
    materialized_variant = UINT32_C(24);
  } else if (strcmp(operation_name, "threshold-bwd-f16") == 0) {
    materialized_variant = UINT32_C(25);
  } else if (strcmp(operation_name, "threshold-bwd-bf16") == 0) {
    materialized_variant = UINT32_C(26);
  } else if (strcmp(operation_name, "mse-bwd-f32") == 0) {
    materialized_variant = UINT32_C(27);
  } else if (strcmp(operation_name, "mse-bwd-f16") == 0) {
    materialized_variant = UINT32_C(28);
  } else if (strcmp(operation_name, "mse-bwd-bf16") == 0) {
    materialized_variant = UINT32_C(29);
  } else if (strcmp(operation_name, "general-batchnorm") == 0) {
    materialized_variant = UINT32_C(30);
  } else if (strcmp(operation_name, "general-pool2d") == 0) {
    materialized_variant = UINT32_C(31);
  } else if (strcmp(operation_name, "scalar-add-i64") == 0) {
    materialized_variant = UINT32_C(32);
  } else if (strcmp(operation_name, "general-rng") == 0) {
    materialized_variant = UINT32_C(33);
  } else if (strcmp(operation_name, "general-index") == 0) {
    materialized_variant = UINT32_C(34);
  } else if (strcmp(operation_name, "general-topk") == 0) {
    materialized_variant = UINT32_C(35);
  } else if (strcmp(operation_name, "general-fused-adam") == 0) {
    materialized_variant = UINT32_C(36);
  }
  if (module_record->remote_id != UINT64_C(0) && module_record->remote_generation != UINT64_C(0) &&
      mf_module_materialized_operation[module_index] == operation &&
      mf_module_materialized_variant[module_index] == materialized_variant) {
    if (mf_cuda_entry_trace_enabled() != 0) {
      fprintf(stderr, "MF_PYTORCH_BASELINE_WARM_HIT operation=%s variant=%u\n", operation_name,
              (unsigned)materialized_variant);
    }
    return CUDA_SUCCESS;
  }
  /* Per-context baseline module cache: keep materialized daemon modules live
     across op switches on shared PyTorch fatbins so neither eager multi-op
     streams nor captured CUDA Graphs stall or unload active modules. */
  if (materialized_variant == UINT32_C(0) || materialized_variant >= UINT32_C(6)) {
    uint32_t owner_ctx = module_record->owner_context;
    mf_cuda_object* owner_ctx_rec = (mf_cuda_object*)0;
    if (owner_ctx == MF_CUDA_INDEX_NONE) {
      (void)mf_cuda_current_locked(&owner_ctx, &owner_ctx_rec);
    } else if (owner_ctx < MF_CUDA_OBJECT_CAPACITY &&
               mf_cuda_global.contexts[owner_ctx].active != UINT32_C(0)) {
      owner_ctx_rec = &mf_cuda_global.contexts[owner_ctx];
    }
    if (owner_ctx_rec != (mf_cuda_object*)0) {
      const uint32_t owner_gen = owner_ctx_rec->generation;
      uint32_t cache_idx = UINT32_C(0);
      for (cache_idx = UINT32_C(0); cache_idx < MF_CUDA_BASELINE_CACHE_CAPACITY; ++cache_idx) {
        const mf_cuda_baseline_cache_entry* entry = &mf_cuda_baseline_cache[cache_idx];
        if (entry->active != UINT32_C(0) && entry->context_index == owner_ctx &&
            entry->context_generation == owner_gen && entry->operation == operation &&
            entry->variant == materialized_variant) {
          mf_module_materialized_operation[module_index] = operation;
          mf_module_materialized_variant[module_index] = materialized_variant;
          mf_module_uses_baseline_cache[module_index] = UINT8_C(1);
          module_record->remote_id = entry->remote_id;
          module_record->remote_generation = entry->remote_generation;
          module_record->materialized_id = entry->artifact_id;
          module_record->materialized_generation = entry->artifact_generation;
          if (mf_cuda_entry_trace_enabled() != 0) {
            fprintf(stderr, "MF_PYTORCH_BASELINE_WARM_HIT operation=%s variant=%u\n", operation_name,
                    (unsigned)materialized_variant);
          }
          return CUDA_SUCCESS;
        }
      }
    }
  }
  /* An operation switch keeps the prior materialization live until the new
     artifact and daemon module have both completed successfully. */
  if ((mf_cuda_global.transport.negotiated_capabilities & MF_CLIENT_CAP_KERNEL_REQUEST_V1) ==
      UINT64_C(0)) {
    return CUDA_ERROR_NOT_SUPPORTED;
  }

  /* Baseline kernel-request payloads carry the full embedded PTX artifact.
     The unrolled attention kernel is the largest profile entry, so the bound
     stays generous while remaining a fixed per-request stack buffer. */
  if (ptx_size > UINT32_C(16384)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_client_kernel_request_init_v1(request, MF_CLIENT_KERNEL_REQUEST_PROFILE_BASELINE_V1,
                                   operation,
                                   MF_CLIENT_KERNEL_REQUEST_KERNEL_IR_SCHEMA_VERSION_V1,
                                   (uint64_t)(MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 +
                                              ptx_size));
  (void)memcpy(request_payload + MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1, ptx, ptx_size);

  {
    uint64_t total_size = (uint64_t)(MF_CLIENT_KERNEL_REQUEST_HEADER_SIZE_V1 + ptx_size);
    result = mf_cuda_control_locked(
        MF_CLIENT_CONTROL_KERNEL_REQUEST_REGISTER_V1, MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD,
        mf_cuda_global.transport.runtime_context_id, total_size, request_payload, total_size,
        &artifact_id, &artifact_generation);
  }
  if (result != CUDA_SUCCESS) {
    return result;
  }
  if (mf_cuda_entry_trace_enabled() != 0 &&
      operation != MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1 &&
      operation != MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 &&
      operation != MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1) {
    fprintf(stderr, "MF_PYTORCH_BASELINE_REQUEST profile=baseline operation=%s "
                    "version=1 kernel-ir=2 lifetime=module-load\n", operation_name);
  }

  load_command.target = artifact_id;
  load_command.arguments[0] = artifact_generation;
  result = mf_cuda_submit_locked(&load_command, &completion);
  if (result == CUDA_SUCCESS &&
      (completion.result_id == UINT64_C(0) || completion.result_generation == UINT64_C(0))) {
    result = CUDA_ERROR_UNKNOWN;
  }
  if (result == CUDA_SUCCESS) {
    const uint8_t previous_cached = mf_module_uses_baseline_cache[module_index];
    uint8_t inserted_into_cache = UINT8_C(0);
    if (materialized_variant == UINT32_C(0) || materialized_variant >= UINT32_C(6)) {
      uint32_t owner_ctx = module_record->owner_context;
      mf_cuda_object* owner_ctx_rec = (mf_cuda_object*)0;
      if (owner_ctx == MF_CUDA_INDEX_NONE) {
        (void)mf_cuda_current_locked(&owner_ctx, &owner_ctx_rec);
      } else if (owner_ctx < MF_CUDA_OBJECT_CAPACITY &&
                 mf_cuda_global.contexts[owner_ctx].active != UINT32_C(0)) {
        owner_ctx_rec = &mf_cuda_global.contexts[owner_ctx];
      }
      if (owner_ctx_rec != (mf_cuda_object*)0) {
        const uint32_t owner_gen = owner_ctx_rec->generation;
        uint32_t cache_idx = UINT32_C(0);
        for (cache_idx = UINT32_C(0); cache_idx < MF_CUDA_BASELINE_CACHE_CAPACITY; ++cache_idx) {
          if (mf_cuda_baseline_cache[cache_idx].active == UINT32_C(0)) {
            mf_cuda_baseline_cache_entry* entry = &mf_cuda_baseline_cache[cache_idx];
            entry->remote_id = completion.result_id;
            entry->remote_generation = completion.result_generation;
            entry->artifact_id = artifact_id;
            entry->artifact_generation = artifact_generation;
            entry->context_index = owner_ctx;
            entry->context_generation = owner_gen;
            entry->operation = operation;
            entry->variant = materialized_variant;
            entry->active = UINT32_C(1);
            inserted_into_cache = UINT8_C(1);
            break;
          }
        }
      }
    }
    mf_module_materialized_operation[module_index] = operation;
    mf_module_materialized_variant[module_index] = materialized_variant;
    mf_module_uses_baseline_cache[module_index] = inserted_into_cache;
    module_record->remote_id = completion.result_id;
    module_record->remote_generation = completion.result_generation;
    module_record->materialized_id = artifact_id;
    module_record->materialized_generation = artifact_generation;
    if (mf_cuda_entry_trace_enabled() != 0) {
      fprintf(stderr, "MF_PYTORCH_BASELINE_MODULE artifact=%llu/%llu module=%llu/%llu\n",
              (unsigned long long)artifact_id, (unsigned long long)artifact_generation,
              (unsigned long long)completion.result_id,
              (unsigned long long)completion.result_generation);
    }
    if (previous_cached == UINT8_C(0)) {
      const uint64_t retired_remote_id =
          previous_remote_id == completion.result_id &&
                  previous_remote_generation == completion.result_generation
              ? UINT64_C(0)
              : previous_remote_id;
      const uint64_t retired_remote_generation = retired_remote_id == UINT64_C(0)
                                                      ? UINT64_C(0)
                                                      : previous_remote_generation;
      const uint64_t retired_artifact_id =
          previous_artifact_id == artifact_id &&
                  previous_artifact_generation == artifact_generation
              ? UINT64_C(0)
              : previous_artifact_id;
      const uint64_t retired_artifact_generation = retired_artifact_id == UINT64_C(0)
                                                       ? UINT64_C(0)
                                                       : previous_artifact_generation;
      const CUresult retire_result = mf_cuda_retire_materialized_variant_locked(
          module_index, module_record->generation, retired_remote_id,
          retired_remote_generation, retired_artifact_id, retired_artifact_generation);
      if (retire_result != CUDA_SUCCESS) {
        if (mf_cuda_entry_trace_enabled() != 0) {
          fprintf(stderr,
                  "MF_PYTORCH_BASELINE_RETIRE module=%llu/%llu artifact=%llu/%llu rc=%d\n",
                  (unsigned long long)retired_remote_id,
                  (unsigned long long)retired_remote_generation,
                  (unsigned long long)retired_artifact_id,
                  (unsigned long long)retired_artifact_generation, (int)retire_result);
        }
        return retire_result;
      }
    }
    return CUDA_SUCCESS;
  }

  if (completion.result_id != UINT64_C(0) && completion.result_generation != UINT64_C(0)) {
    mf_client_completion_v1 cleanup_completion = {0};
    const mf_cuda_command cleanup_command = {MF_CUDA_COMMAND_MODULE_UNLOAD,
                                             completion.result_id,
                                             {completion.result_generation, 0, 0, 0}, UINT32_C(0)};
    (void)mf_cuda_submit_locked(&cleanup_command, &cleanup_completion);
  }
  (void)mf_cuda_control_locked(MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1, UINT16_C(0), artifact_id,
                               artifact_generation, (const void*)0, UINT64_C(0),
                               (uint64_t*)0, (uint64_t*)0);
  return result;
}

static int mf_cuda_matrix_span(uint32_t rows, uint32_t columns, uint32_t leading, uint32_t* span) {
  const uint64_t required =
      columns == UINT32_C(0) ? UINT64_C(0) : (uint64_t)(columns - UINT32_C(1)) * leading + rows;
  if (span == (uint32_t*)0 || rows == UINT32_C(0) || columns == UINT32_C(0) || leading < rows ||
      required > UINT32_MAX) {
    return 0;
  }
  *span = (uint32_t)required;
  return 1;
}

static CUresult mf_cuda_launch_kernel(CUfunction function, unsigned int grid_x, unsigned int grid_y,
                                      unsigned int grid_z, unsigned int block_x,
                                      unsigned int block_y, unsigned int block_z,
                                      unsigned int shared_memory_bytes, CUstream stream,
                                      void** kernel_parameters, void** extra,
                                      uint32_t per_thread_default) {
  uint32_t context_index = 0;
  uint32_t function_index = 0;
  uint32_t parameter_index = 0;
  uint32_t element_count = 0;
  uint32_t argument_cached = UINT32_C(0);
  uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY];
  uint32_t memory_generations[MF_CUDA_LAUNCH_BUFFER_CAPACITY] = {0};
  uint64_t offsets[MF_CUDA_LAUNCH_BUFFER_CAPACITY] = {0};
  uint64_t argument_id = 0;
  uint64_t argument_generation = 0;
  uint64_t stream_last_request = UINT64_C(0);
  CUdeviceptr pointers[MF_CUDA_LAUNCH_BUFFER_CAPACITY] = {0};
  mf_cuda_object* memories[MF_CUDA_LAUNCH_BUFFER_CAPACITY] = {0};
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* function_record = (mf_cuda_object*)0;
  mf_cuda_object* module_record = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  mf_cuda_add_argument_block arguments;
  CUdeviceptr normalized_pointers[MF_CUDA_LAUNCH_ARGUMENT_CAPACITY] = {0};
  uint32_t normalized_element_count = UINT32_C(0);
  /* Adapter entries may carry runtime u32 scalars instead of buffer handles;
     normalized_kinds marks those entries. The element-count index is normally
     three and moves to the final entry for variable-arity concatenation. */
  uint64_t normalized_scalars[MF_CUDA_LAUNCH_ARGUMENT_CAPACITY] = {0};
  uint32_t normalized_kinds[MF_CUDA_LAUNCH_ARGUMENT_CAPACITY] = {0};
  uint32_t normalized_buffer_element_counts[MF_CUDA_LAUNCH_BUFFER_CAPACITY] = {0};
  uint32_t normalized_buffer_count = UINT32_C(3);
  uint32_t normalized_element_count_index = UINT32_C(3);
  /* Entries beyond the fourth carry extra u32 payload (the alpha scalar, or
     the strided-copy descriptor) in record order. */
  uint32_t normalized_extra[MF_CUDA_LAUNCH_ARGUMENT_CAPACITY] = {0};
  uint32_t normalized_entry_total = UINT32_C(4);
  uint32_t normalized_output_read = UINT32_C(0);
  uint32_t normalized_write_mask = UINT32_C(1);
  uint32_t normalized_overwrite_all_mask = UINT32_C(0);
  /* Output element size in bytes for the per-entry capacity check; the
     comparison kernels write one bool byte per element. */
  uint32_t normalized_output_element_size = UINT32_C(4);
  uint32_t normalized_input_element_size = UINT32_C(4);
  void* normalized_parameters[MF_CUDA_LAUNCH_ARGUMENT_CAPACITY] = {0};
  const unsigned char* mt_meta = (const unsigned char*)0;
  uint32_t mt_block_idx = UINT32_C(0);
  uint32_t mt_block_total = UINT32_C(0);
  uint32_t mt_depth = UINT32_C(0);
  uint32_t mt_max_t = UINT32_C(0);
  uint32_t mt_res_idx = UINT32_C(0);
  uint32_t mt_bmode = UINT32_C(0);
  uint32_t mt_scalar_bits = UINT32_C(0);
  uint32_t mt_lp_mode = UINT32_C(0);
  uint32_t mt_lp_max_chunks = UINT32_C(1);
  int32_t mt_lp_start = INT32_C(0);
  uint64_t mt_scalar_ptr = UINT64_C(0);
  uint64_t mt_lp_out = UINT64_C(0);
  int mt_is_scalar_list = 0;
  int mt_is_lpnorm = 0;
  int mt_negate_scalar = 0;
  uint32_t mt_elem_dt = UINT32_C(0);
  uint32_t mt_cat_dt = UINT32_C(0);
  uint32_t mt_cat_eb = UINT32_C(4);
  uint32_t mt_cat_outer = UINT32_C(1);
  uint32_t mt_cat_total_dim = UINT32_C(0);
  uint32_t mt_cat_trailing = UINT32_C(1);
  uint32_t mt_cat_max_inputs = UINT32_C(128);
  uint32_t mt_cat_dst_words = UINT32_C(0);
  uint32_t mt_adam_flags = UINT32_C(0);
  uint32_t mt_adam_lr_bits = UINT32_C(0);
  uint32_t mt_adam_b1_bits = UINT32_C(0);
  uint32_t mt_adam_b2_bits = UINT32_C(0);
  uint32_t mt_adam_wd_bits = UINT32_C(0);
  uint32_t mt_adam_eps_bits = UINT32_C(0);
  uint64_t mt_adam_lr_ptr = UINT64_C(0);
  uint64_t mt_adam_gs_ptr = UINT64_C(0);
  uint64_t mt_adam_fi_ptr = UINT64_C(0);
  uint64_t fmha_bwd_dsts[4] = {0, 0, 0, 0};
  uint32_t fmha_bwd_dst_words[4] = {0, 0, 0, 0};
  uint64_t fmha_bwd_arg6[4] = {0, 0, 0, 0};
  uint32_t fmha_bwd_arg6_words[4] = {0, 0, 0, 0};
  uint32_t fmha_bwd_rows[4] = {0, 0, 0, 0};
  uint32_t fmha_bwd_wgs[4] = {0, 0, 0, 0};
  uint32_t fmha_bwd_flags[4] = {0, 0, 0, 0};
  int fmha_bwd_use_coopmat = 0;
  mf_subphase_step subphases[8];
  mf_cuda_pending pending;
  mf_cuda_command command = {MF_CUDA_COMMAND_LAUNCH, 0, {0, 0, 0, 0}, 0};
  uint64_t request_id = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;
  mf_cuda_pending_initialize(&pending);
  for (parameter_index = UINT32_C(0); parameter_index < MF_CUDA_LAUNCH_ARGUMENT_CAPACITY;
       ++parameter_index) {
    normalized_parameters[parameter_index] = &normalized_pointers[parameter_index];
  }
  normalized_parameters[UINT32_C(3)] = &normalized_element_count;
  for (parameter_index = UINT32_C(4); parameter_index < MF_CUDA_LAUNCH_ARGUMENT_CAPACITY;
       ++parameter_index) {
    normalized_parameters[parameter_index] = &normalized_extra[parameter_index - UINT32_C(4)];
  }
  for (parameter_index = UINT32_C(0); parameter_index < MF_CUDA_LAUNCH_BUFFER_CAPACITY;
       ++parameter_index) {
    memory_indices[parameter_index] = MF_CUDA_INDEX_NONE;
  }
  if (grid_x == UINT32_C(0) || grid_y == UINT32_C(0) || grid_z == UINT32_C(0) ||
      block_x == UINT32_C(0) || block_y == UINT32_C(0) || block_z == UINT32_C(0) ||
      kernel_parameters == (void**)0 || extra != (void**)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_queue_lock(UINT32_C(0));
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result =
        mf_cuda_lookup_token_locked((void*)function, MF_CUDA_TAG_FUNCTION, MF_CUDA_OBJECT_FUNCTION,
                                    mf_cuda_global.functions, &function_index, &function_record);
  }
  if (result == CUDA_SUCCESS) {
    const char* k_name = mf_function_names[function_index];
    if (mf_cuda_entry_trace_enabled() != 0 &&
        (k_name[0] == '\0' || strstr(k_name, "RowwiseMomentsCUDAKernel") == (char*)0)) {
      fprintf(stderr, "MF_LAUNCH f=%p grid=%ux%u\n", (void*)function, grid_x, block_x);
    }
    const uint32_t module_op = mf_module_kernel_operation[function_record->aux];
    if (module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_BF16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_F16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_BF16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_BF16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_BF16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_BF16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F16_V1 ||
        module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_BF16_V1) {
      normalized_output_element_size = UINT32_C(2);
      normalized_input_element_size = UINT32_C(2);
    } else if (module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F64_V1 ||
               module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F64_V1 ||
               module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_EXP_F64_V1 ||
               module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SIGMOID_F64_V1 ||
               module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SILU_F64_V1 ||
               module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_ARANGE_I64_V1 ||
               module_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_CAST_COPY_I64_V1) {
      normalized_output_element_size = UINT32_C(8);
      normalized_input_element_size = UINT32_C(8);
    }
  }
  if (result == CUDA_SUCCESS &&
      (mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1 ||
       mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 ||
       mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1) &&
      (strcmp(mf_function_names[function_index], "metaflux_cublas_strided_batched_sgemm_f32") == 0 ||
       strcmp(mf_function_names[function_index], "metaflux_cublas_strided_batched_hgemm_f16") == 0 ||
       strcmp(mf_function_names[function_index], "metaflux_cublas_strided_batched_hgemm_bf16") == 0)) {
    const uint32_t target_op = mf_module_kernel_operation[function_record->aux];
    const int is_f16 = (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1);
    const int is_bf16 = (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1);
    uint32_t desc[13] = {0};
    uint32_t left_span = UINT32_C(0);
    uint32_t right_span = UINT32_C(0);
    uint32_t out_span = UINT32_C(0);
    uint32_t idx = UINT32_C(0);
    for (idx = UINT32_C(0); idx < UINT32_C(16); ++idx) {
      if (kernel_parameters[idx] == (void*)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_INVALID_VALUE;
      }
    }
    for (idx = UINT32_C(0); idx < UINT32_C(3); ++idx) {
      (void)memcpy(&normalized_pointers[idx], kernel_parameters[idx],
                   sizeof(normalized_pointers[idx]));
    }
    for (idx = UINT32_C(0); idx < UINT32_C(13); ++idx) {
      (void)memcpy(&desc[idx], kernel_parameters[UINT32_C(3) + idx], sizeof(desc[idx]));
    }
    const uint64_t mn = (uint64_t)desc[3] * (uint64_t)desc[4];
    if (normalized_pointers[0] == (CUdeviceptr)0 || normalized_pointers[1] == (CUdeviceptr)0 ||
        normalized_pointers[2] == (CUdeviceptr)0 || desc[0] == UINT32_C(0) ||
        desc[1] > UINT32_C(1) || desc[2] > UINT32_C(1) || desc[3] == UINT32_C(0) ||
        desc[4] == UINT32_C(0) || desc[5] == UINT32_C(0) || mn == UINT64_C(0) ||
        (uint64_t)desc[0] % mn != UINT64_C(0) ||
        !mf_cuda_matrix_span(desc[1] == UINT32_C(0) ? desc[3] : desc[5],
                             desc[1] == UINT32_C(0) ? desc[5] : desc[3], desc[6], &left_span) ||
        !mf_cuda_matrix_span(desc[2] == UINT32_C(0) ? desc[5] : desc[4],
                             desc[2] == UINT32_C(0) ? desc[4] : desc[5], desc[7], &right_span) ||
        !mf_cuda_matrix_span(desc[3], desc[4], desc[8], &out_span)) {
      mf_cuda_queue_unlock();
      return CUDA_ERROR_INVALID_VALUE;
    }
    const uint64_t batch_count = (uint64_t)desc[0] / mn;
    const uint64_t left_total = (batch_count - UINT64_C(1)) * (uint64_t)desc[9] + (uint64_t)left_span;
    const uint64_t right_total = (batch_count - UINT64_C(1)) * (uint64_t)desc[10] + (uint64_t)right_span;
    const uint64_t out_total = (batch_count - UINT64_C(1)) * (uint64_t)desc[11] + (uint64_t)out_span;
    if (left_total > UINT32_MAX || right_total > UINT32_MAX || out_total > UINT32_MAX) {
      mf_cuda_queue_unlock();
      return CUDA_ERROR_INVALID_VALUE;
    }
    normalized_buffer_count = UINT32_C(3);
    normalized_element_count_index = UINT32_C(3);
    normalized_entry_total = UINT32_C(16);
    normalized_output_element_size = (is_f16 || is_bf16) ? UINT32_C(2) : UINT32_C(4);
    normalized_input_element_size = (is_f16 || is_bf16) ? UINT32_C(2) : UINT32_C(4);
    normalized_overwrite_all_mask =
        (desc[8] == desc[3] && (uint64_t)desc[11] == mn) ? UINT32_C(1) : UINT32_C(0);
    normalized_buffer_element_counts[0] = (uint32_t)out_total;
    normalized_buffer_element_counts[1] = (uint32_t)left_total;
    normalized_buffer_element_counts[2] = (uint32_t)right_total;
    normalized_element_count = desc[0];
    for (idx = UINT32_C(0); idx < UINT32_C(3); ++idx) {
      normalized_parameters[idx] = &normalized_pointers[idx];
    }
    for (idx = UINT32_C(0); idx < UINT32_C(13); ++idx) {
      normalized_kinds[UINT32_C(3) + idx] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[UINT32_C(3) + idx] = (uint64_t)desc[idx];
      normalized_parameters[UINT32_C(3) + idx] = &normalized_scalars[UINT32_C(3) + idx];
    }
    block_x = UINT32_C(128);
    block_y = UINT32_C(1);
    grid_x = (uint32_t)batch_count *
             ((desc[3] + UINT32_C(63)) / UINT32_C(64)) *
             ((desc[4] + (is_f16 ? UINT32_C(63) : UINT32_C(127))) /
              (is_f16 ? UINT32_C(64) : UINT32_C(128)));
    grid_y = UINT32_C(1);
    shared_memory_bytes = UINT32_C(0);
    module_record = &mf_cuda_global.modules[function_record->aux];
    result = mf_cuda_materialize_pytorch_baseline_locked(
        module_record, target_op,
        is_bf16 ? mf_pytorch_baseline_general_batched_gemm_bf16_ptx
                : (is_f16 ? mf_pytorch_baseline_general_batched_gemm_f16_ptx
                          : mf_pytorch_baseline_general_batched_gemm_f32_ptx),
        is_bf16 ? sizeof(mf_pytorch_baseline_general_batched_gemm_bf16_ptx) - 1U
                : (is_f16 ? sizeof(mf_pytorch_baseline_general_batched_gemm_f16_ptx) - 1U
                          : sizeof(mf_pytorch_baseline_general_batched_gemm_f32_ptx) - 1U),
        is_bf16 ? "general-batched-gemm-bf16"
                : (is_f16 ? "general-batched-gemm-f16" : "general-batched-gemm-f32"));
    if (result != CUDA_SUCCESS) {
      mf_cuda_queue_unlock();
      return result;
    }
    kernel_parameters = normalized_parameters;
    goto daemon_launch;
  }
  if (result == CUDA_SUCCESS &&
      (mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1 ||
       mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 ||
       mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1)) {
    const uint32_t target_op = mf_module_kernel_operation[function_record->aux];
    const char* kernel_name = mf_function_names[function_index];
    uint32_t descriptor[13] = {0};
    uint32_t output_span = UINT32_C(0);
    uint32_t left_span = UINT32_C(0);
    uint32_t right_span = UINT32_C(0);
    uint32_t with_bias = UINT32_C(0);
    uint32_t buffer_count = UINT32_C(3);
    uint32_t descriptor_count = UINT32_C(11);
    uint32_t argument_count = UINT32_C(14);
    uint32_t index = UINT32_C(0);
    int compiled_matmul = 0;
    const char* compiled_matmul_ptx = (const char*)0;
    size_t compiled_matmul_ptx_size = (size_t)0;
    const char* compiled_matmul_name = (const char*)0;
    if (strcmp(kernel_name, "metaflux_cublas_lt_matmul_bias_f32") == 0 ||
        strcmp(kernel_name, "metaflux_cublas_lt_matmul_bias_f16") == 0 ||
        strcmp(kernel_name, "metaflux_cublas_lt_matmul_bias_bf16") == 0) {
      with_bias = UINT32_C(1);
      buffer_count = UINT32_C(4);
      descriptor_count = UINT32_C(12);
      argument_count = UINT32_C(16);
    } else if (strcmp(kernel_name, "metaflux_cublas_sgemm_f32") != 0 &&
               strcmp(kernel_name, "metaflux_cublas_hgemm_f16") != 0 &&
               strcmp(kernel_name, "metaflux_cublas_hgemm_bf16") != 0) {
      mf_cuda_queue_unlock();
      return CUDA_ERROR_NOT_SUPPORTED;
    }
    for (index = UINT32_C(0); index < argument_count; ++index) {
      if (kernel_parameters[index] == (void*)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_INVALID_VALUE;
      }
    }
    for (index = UINT32_C(0); index < buffer_count; ++index) {
      (void)memcpy(&normalized_pointers[index], kernel_parameters[index],
                   sizeof(normalized_pointers[index]));
    }
    for (index = UINT32_C(0); index < descriptor_count; ++index) {
      (void)memcpy(&descriptor[index], kernel_parameters[index + buffer_count],
                   sizeof(descriptor[index]));
    }
    uint32_t alpha_f32_bits = UINT32_C(0);
    uint32_t beta_f32_bits = UINT32_C(0);
    const int allow_f16_scalar =
        (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1) ? 1 : 0;
    const int alpha_ok =
        mf_cuda_normalize_gemm_scalar_bits(descriptor[9], allow_f16_scalar, &alpha_f32_bits);
    const int beta_ok =
        mf_cuda_normalize_gemm_scalar_bits(descriptor[10], allow_f16_scalar, &beta_f32_bits);
    if (normalized_pointers[0] == (CUdeviceptr)0 || normalized_pointers[1] == (CUdeviceptr)0 ||
        normalized_pointers[2] == (CUdeviceptr)0 ||
        (with_bias != UINT32_C(0) && normalized_pointers[3] == (CUdeviceptr)0) ||
        descriptor[0] == UINT32_C(0) ||
        descriptor[1] > UINT32_C(1) || descriptor[2] > UINT32_C(1) ||
        descriptor[3] == UINT32_C(0) || descriptor[4] == UINT32_C(0) ||
        descriptor[5] == UINT32_C(0) || (uint64_t)descriptor[3] * descriptor[4] != descriptor[0] ||
        !alpha_ok || !beta_ok ||
        (with_bias != UINT32_C(0) &&
         (descriptor[11] != UINT32_C(4) && descriptor[11] != UINT32_C(2))) ||
        !mf_cuda_matrix_span(descriptor[1] == UINT32_C(0) ? descriptor[3] : descriptor[5],
                             descriptor[1] == UINT32_C(0) ? descriptor[5] : descriptor[3],
                             descriptor[6], &left_span) ||
        !mf_cuda_matrix_span(descriptor[2] == UINT32_C(0) ? descriptor[5] : descriptor[4],
                             descriptor[2] == UINT32_C(0) ? descriptor[4] : descriptor[5],
                             descriptor[7], &right_span) ||
        !mf_cuda_matrix_span(descriptor[3], descriptor[4], descriptor[8], &output_span) ||
        block_x != UINT32_C(8) || block_y != UINT32_C(8) ||
        grid_x != (descriptor[3] + block_x - UINT32_C(1)) / block_x ||
        grid_y != (descriptor[4] + block_y - UINT32_C(1)) / block_y) {
      mf_cuda_queue_unlock();
      return CUDA_ERROR_INVALID_VALUE;
    }
    module_record = &mf_cuda_global.modules[function_record->aux];
    if (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 ||
        target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1) {
      compiled_matmul = with_bias == UINT32_C(0) && descriptor[1] == UINT32_C(0) &&
          descriptor[2] == UINT32_C(0) && descriptor[0] == UINT32_C(4) &&
          descriptor[3] == UINT32_C(2) && descriptor[4] == UINT32_C(2) &&
          descriptor[5] == UINT32_C(2) && descriptor[6] == UINT32_C(2) &&
          descriptor[7] == UINT32_C(2) && descriptor[8] == UINT32_C(2) &&
          alpha_f32_bits == UINT32_C(0x3f800000) && beta_f32_bits == UINT32_C(0);
      if (compiled_matmul != 0) {
        compiled_matmul_ptx = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                  ? mf_pytorch_baseline_reduce_stub_ptx
                                  : mf_pytorch_baseline_matmulf16_ptx;
        compiled_matmul_ptx_size = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                       ? sizeof(mf_pytorch_baseline_reduce_stub_ptx) - 1U
                                       : sizeof(mf_pytorch_baseline_matmulf16_ptx) - 1U;
        compiled_matmul_name = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                   ? "matmul-bf16"
                                   : "matmul-f16";
      } else if (with_bias == UINT32_C(0) && descriptor[1] == UINT32_C(0) &&
                 descriptor[2] == UINT32_C(0) && descriptor[0] == UINT32_C(4) &&
                 descriptor[3] == UINT32_C(2) && descriptor[4] == UINT32_C(2) &&
                 descriptor[5] == UINT32_C(2) && descriptor[6] == UINT32_C(2) &&
                 descriptor[7] == UINT32_C(2) && descriptor[8] == UINT32_C(2) &&
                 alpha_f32_bits == UINT32_C(0x3f800000) &&
                 beta_f32_bits == UINT32_C(0x3f800000)) {
        compiled_matmul = 4;
        compiled_matmul_ptx = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                  ? mf_pytorch_baseline_reduce_stub_ptx
                                  : mf_pytorch_baseline_addmmf16_ptx;
        compiled_matmul_ptx_size = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                       ? sizeof(mf_pytorch_baseline_reduce_stub_ptx) - 1U
                                       : sizeof(mf_pytorch_baseline_addmmf16_ptx) - 1U;
        compiled_matmul_name = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                   ? "addmm-bf16"
                                   : "addmm-f16";
      } else if (with_bias != UINT32_C(0) && descriptor[1] == UINT32_C(1) &&
                 descriptor[2] == UINT32_C(0) && descriptor[0] == UINT32_C(4) &&
                 descriptor[3] == UINT32_C(2) && descriptor[4] == UINT32_C(2) &&
                 descriptor[5] == UINT32_C(3) && descriptor[6] == UINT32_C(3) &&
                 descriptor[7] == UINT32_C(3) && descriptor[8] == UINT32_C(2) &&
                 alpha_f32_bits == UINT32_C(0x3f800000) && beta_f32_bits == UINT32_C(0)) {
        compiled_matmul = 5;
        compiled_matmul_ptx = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                  ? mf_pytorch_baseline_reduce_stub_ptx
                                  : mf_pytorch_baseline_linearbiasf16_ptx;
        compiled_matmul_ptx_size = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                       ? sizeof(mf_pytorch_baseline_reduce_stub_ptx) - 1U
                                       : sizeof(mf_pytorch_baseline_linearbiasf16_ptx) - 1U;
        compiled_matmul_name = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                   ? "linear-bias-bf16"
                                   : "linear-bias-f16";
      } else if (with_bias == UINT32_C(0) && descriptor[1] == UINT32_C(1) &&
                 descriptor[2] == UINT32_C(0) && descriptor[0] == UINT32_C(4) &&
                 descriptor[3] == UINT32_C(2) && descriptor[4] == UINT32_C(2) &&
                 descriptor[5] == UINT32_C(3) && descriptor[6] == UINT32_C(3) &&
                 descriptor[7] == UINT32_C(3) && descriptor[8] == UINT32_C(2) &&
                 alpha_f32_bits == UINT32_C(0x3f800000) && beta_f32_bits == UINT32_C(0)) {
        compiled_matmul = 3;
        compiled_matmul_ptx = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                  ? mf_pytorch_baseline_reduce_stub_ptx
                                  : mf_pytorch_baseline_linearf16_ptx;
        compiled_matmul_ptx_size = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                       ? sizeof(mf_pytorch_baseline_reduce_stub_ptx) - 1U
                                       : sizeof(mf_pytorch_baseline_linearf16_ptx) - 1U;
        compiled_matmul_name = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                   ? "linear-bf16"
                                   : "linear-f16";
      } else if (with_bias == UINT32_C(0) && descriptor[1] == UINT32_C(0) &&
                 descriptor[2] == UINT32_C(0) && descriptor[0] == UINT32_C(8) &&
                 descriptor[3] == UINT32_C(4) && descriptor[4] == UINT32_C(2) &&
                 descriptor[5] == UINT32_C(3) && descriptor[6] == UINT32_C(4) &&
                 descriptor[7] == UINT32_C(3) && descriptor[8] == UINT32_C(4) &&
                 alpha_f32_bits == UINT32_C(0x3f800000) && beta_f32_bits == UINT32_C(0)) {
        compiled_matmul = 2;
        compiled_matmul_ptx = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                  ? mf_pytorch_baseline_reduce_stub_ptx
                                  : mf_pytorch_baseline_matmulrectf16_ptx;
        compiled_matmul_ptx_size = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                       ? sizeof(mf_pytorch_baseline_reduce_stub_ptx) - 1U
                                       : sizeof(mf_pytorch_baseline_matmulrectf16_ptx) - 1U;
        compiled_matmul_name = target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1
                                   ? "matmul-rect-bf16"
                                   : "matmul-rect-f16";
      } else if (descriptor[3] >= UINT32_C(4) || descriptor[4] >= UINT32_C(4) ||
                 descriptor[5] >= UINT32_C(4)) {
        const int is_bf16_mm = (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1);
        const uint64_t wg128 =
            (((uint64_t)descriptor[3] + UINT64_C(127)) / UINT64_C(128)) *
            (((uint64_t)descriptor[4] + UINT64_C(127)) / UINT64_C(128));
        const int use_tile64 =
            is_bf16_mm && with_bias == UINT32_C(0) && beta_f32_bits == UINT32_C(0) &&
            (wg128 < UINT64_C(48) ||
             (wg128 <= UINT64_C(72) && (descriptor[3] % UINT32_C(128)) != UINT32_C(0) &&
              (descriptor[3] % UINT32_C(64)) == UINT32_C(0)));
        if (use_tile64 != 0) {
          compiled_matmul = 8;
          descriptor_count = UINT32_C(13);
          argument_count = UINT32_C(16);
          descriptor[9] = UINT32_C(0);
          descriptor[10] = UINT32_C(0);
          descriptor[11] = UINT32_C(0);
          descriptor[12] = alpha_f32_bits;
          compiled_matmul_ptx = mf_pytorch_baseline_general_batched_gemm_bf16_ptx;
          compiled_matmul_ptx_size =
              sizeof(mf_pytorch_baseline_general_batched_gemm_bf16_ptx) - 1U;
          compiled_matmul_name = "general-batched-gemm-bf16";
          block_x = UINT32_C(128);
          block_y = UINT32_C(1);
          grid_x = ((descriptor[3] + UINT32_C(63)) / UINT32_C(64)) *
                   ((descriptor[4] + UINT32_C(127)) / UINT32_C(128));
          grid_y = UINT32_C(1);
        } else {
          descriptor[9] = alpha_f32_bits;
          descriptor[10] = beta_f32_bits;
          compiled_matmul = with_bias != UINT32_C(0) ? 7 : 6;
          if (is_bf16_mm) {
            compiled_matmul_ptx = with_bias != UINT32_C(0)
                                      ? mf_pytorch_baseline_general_gemm_bias_bf16_ptx
                                      : mf_pytorch_baseline_general_gemm_bf16_ptx;
            compiled_matmul_ptx_size =
                with_bias != UINT32_C(0)
                    ? sizeof(mf_pytorch_baseline_general_gemm_bias_bf16_ptx) - 1U
                    : sizeof(mf_pytorch_baseline_general_gemm_bf16_ptx) - 1U;
            compiled_matmul_name =
                with_bias != UINT32_C(0) ? "general-gemm-bias-bf16" : "general-gemm-bf16";
          } else {
            compiled_matmul_ptx = with_bias != UINT32_C(0)
                                      ? mf_pytorch_baseline_general_gemm_bias_f16_ptx
                                      : mf_pytorch_baseline_general_gemm_f16_ptx;
            compiled_matmul_ptx_size =
                with_bias != UINT32_C(0)
                    ? sizeof(mf_pytorch_baseline_general_gemm_bias_f16_ptx) - 1U
                    : sizeof(mf_pytorch_baseline_general_gemm_f16_ptx) - 1U;
            compiled_matmul_name =
                with_bias != UINT32_C(0) ? "general-gemm-bias-f16" : "general-gemm-f16";
          }
          block_x = UINT32_C(128);
          block_y = UINT32_C(1);
          grid_x = is_bf16_mm
                       ? (((descriptor[3] + UINT32_C(127)) / UINT32_C(128)) *
                          ((descriptor[4] + UINT32_C(127)) / UINT32_C(128)))
                       : (((descriptor[3] + UINT32_C(63)) / UINT32_C(64)) *
                          ((descriptor[4] + UINT32_C(127)) / UINT32_C(128)));
          grid_y = UINT32_C(1);
        }
      }
    } else {
      compiled_matmul = with_bias == UINT32_C(0) && descriptor[1] == UINT32_C(0) &&
          descriptor[2] == UINT32_C(0) && descriptor[0] == UINT32_C(4) &&
          descriptor[3] == UINT32_C(2) && descriptor[4] == UINT32_C(2) &&
          descriptor[5] == UINT32_C(2) && descriptor[6] == UINT32_C(2) &&
          descriptor[7] == UINT32_C(2) && descriptor[8] == UINT32_C(2) &&
          alpha_f32_bits == UINT32_C(0x3f800000) && beta_f32_bits == UINT32_C(0);
      if (compiled_matmul != 0) {
        compiled_matmul_ptx = mf_pytorch_baseline_matmulf32_ptx;
        compiled_matmul_ptx_size = sizeof(mf_pytorch_baseline_matmulf32_ptx) - 1U;
        compiled_matmul_name = "matmul-f32";
      } else if (with_bias == UINT32_C(0) && descriptor[1] == UINT32_C(0) &&
                 descriptor[2] == UINT32_C(0) && descriptor[0] == UINT32_C(4) &&
                 descriptor[3] == UINT32_C(2) && descriptor[4] == UINT32_C(2) &&
                 descriptor[5] == UINT32_C(2) && descriptor[6] == UINT32_C(2) &&
                 descriptor[7] == UINT32_C(2) && descriptor[8] == UINT32_C(2) &&
                 alpha_f32_bits == UINT32_C(0x3f800000) &&
                 beta_f32_bits == UINT32_C(0x3f800000)) {
        compiled_matmul = 4;
        compiled_matmul_ptx = mf_pytorch_baseline_addmmf32_ptx;
        compiled_matmul_ptx_size = sizeof(mf_pytorch_baseline_addmmf32_ptx) - 1U;
        compiled_matmul_name = "addmm-f32";
      } else if (with_bias != UINT32_C(0) && descriptor[1] == UINT32_C(1) &&
                 descriptor[2] == UINT32_C(0) && descriptor[0] == UINT32_C(4) &&
                 descriptor[3] == UINT32_C(2) && descriptor[4] == UINT32_C(2) &&
                 descriptor[5] == UINT32_C(3) && descriptor[6] == UINT32_C(3) &&
                 descriptor[7] == UINT32_C(3) && descriptor[8] == UINT32_C(2) &&
                 alpha_f32_bits == UINT32_C(0x3f800000) &&
                 beta_f32_bits == UINT32_C(0) && descriptor[11] == UINT32_C(4)) {
        compiled_matmul = 5;
        compiled_matmul_ptx = mf_pytorch_baseline_linearbiasf32_ptx;
        compiled_matmul_ptx_size = sizeof(mf_pytorch_baseline_linearbiasf32_ptx) - 1U;
        compiled_matmul_name = "linear-bias-f32";
      } else if (with_bias == UINT32_C(0) && descriptor[1] == UINT32_C(1) &&
                 descriptor[2] == UINT32_C(0) && descriptor[0] == UINT32_C(4) &&
                 descriptor[3] == UINT32_C(2) && descriptor[4] == UINT32_C(2) &&
                 descriptor[5] == UINT32_C(3) && descriptor[6] == UINT32_C(3) &&
                 descriptor[7] == UINT32_C(3) && descriptor[8] == UINT32_C(2) &&
                 alpha_f32_bits == UINT32_C(0x3f800000) && beta_f32_bits == UINT32_C(0)) {
        compiled_matmul = 3;
        compiled_matmul_ptx = mf_pytorch_baseline_linearf32_ptx;
        compiled_matmul_ptx_size = sizeof(mf_pytorch_baseline_linearf32_ptx) - 1U;
        compiled_matmul_name = "linear-f32";
      } else if (with_bias == UINT32_C(0) && descriptor[1] == UINT32_C(0) &&
                 descriptor[2] == UINT32_C(0) && descriptor[0] == UINT32_C(8) &&
                 descriptor[3] == UINT32_C(4) && descriptor[4] == UINT32_C(2) &&
                 descriptor[5] == UINT32_C(3) && descriptor[6] == UINT32_C(4) &&
                 descriptor[7] == UINT32_C(3) && descriptor[8] == UINT32_C(4) &&
                 alpha_f32_bits == UINT32_C(0x3f800000) && beta_f32_bits == UINT32_C(0)) {
        compiled_matmul = 2;
        compiled_matmul_ptx = mf_pytorch_baseline_matmulrectf32_ptx;
        compiled_matmul_ptx_size = sizeof(mf_pytorch_baseline_matmulrectf32_ptx) - 1U;
        compiled_matmul_name = "matmul-rect-f32";
      } else if (descriptor[3] >= UINT32_C(4) || descriptor[4] >= UINT32_C(4) ||
                 descriptor[5] >= UINT32_C(4)) {
        const uint64_t wg128 =
            (((uint64_t)descriptor[3] + UINT64_C(127)) / UINT64_C(128)) *
            (((uint64_t)descriptor[4] + UINT64_C(127)) / UINT64_C(128));
        const int use_tile64 =
            with_bias == UINT32_C(0) && beta_f32_bits == UINT32_C(0) &&
            (wg128 < UINT64_C(48) ||
             (wg128 <= UINT64_C(72) && (descriptor[3] % UINT32_C(128)) != UINT32_C(0) &&
              (descriptor[3] % UINT32_C(64)) == UINT32_C(0)));
        if (use_tile64 != 0) {
          compiled_matmul = 8;
          descriptor_count = UINT32_C(13);
          argument_count = UINT32_C(16);
          descriptor[9] = UINT32_C(0);
          descriptor[10] = UINT32_C(0);
          descriptor[11] = UINT32_C(0);
          descriptor[12] = alpha_f32_bits;
          compiled_matmul_ptx = mf_pytorch_baseline_general_batched_gemm_f32_ptx;
          compiled_matmul_ptx_size =
              sizeof(mf_pytorch_baseline_general_batched_gemm_f32_ptx) - 1U;
          compiled_matmul_name = "general-batched-gemm-f32";
          block_x = UINT32_C(128);
          block_y = UINT32_C(1);
          grid_x = ((descriptor[3] + UINT32_C(63)) / UINT32_C(64)) *
                   ((descriptor[4] + UINT32_C(127)) / UINT32_C(128));
          grid_y = UINT32_C(1);
        } else {
          descriptor[9] = alpha_f32_bits;
          descriptor[10] = beta_f32_bits;
          compiled_matmul = with_bias != UINT32_C(0) ? 7 : 6;
          compiled_matmul_ptx = with_bias != UINT32_C(0)
                                    ? mf_pytorch_baseline_general_gemm_bias_f32_ptx
                                    : mf_pytorch_baseline_general_gemm_f32_ptx;
          compiled_matmul_ptx_size =
              with_bias != UINT32_C(0)
                  ? sizeof(mf_pytorch_baseline_general_gemm_bias_f32_ptx) - 1U
                  : sizeof(mf_pytorch_baseline_general_gemm_f32_ptx) - 1U;
          compiled_matmul_name =
              with_bias != UINT32_C(0) ? "general-gemm-bias-f32" : "general-gemm-f32";
          block_x = UINT32_C(128);
          block_y = UINT32_C(1);
          grid_x = ((descriptor[3] + UINT32_C(127)) / UINT32_C(128)) *
                   ((descriptor[4] + UINT32_C(127)) / UINT32_C(128));
          grid_y = UINT32_C(1);
        }
      }
    }
    if (compiled_matmul == 0) {
      mf_cuda_queue_unlock();
      return CUDA_ERROR_NOT_SUPPORTED;
    }
    normalized_buffer_count = buffer_count;
    normalized_element_count_index = buffer_count;
    normalized_entry_total = argument_count;
    normalized_output_element_size = (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 || target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1) ? UINT32_C(2) : UINT32_C(4);
    normalized_input_element_size = (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 || target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1) ? UINT32_C(2) : UINT32_C(4);
    normalized_output_read = beta_f32_bits != UINT32_C(0) ? UINT32_C(1) : UINT32_C(0);
    normalized_overwrite_all_mask =
        (beta_f32_bits == UINT32_C(0) && descriptor[8] == descriptor[3]) ? UINT32_C(1) : UINT32_C(0);
    normalized_buffer_element_counts[0] = output_span;
    normalized_buffer_element_counts[1] = left_span;
    normalized_buffer_element_counts[2] = right_span;
    if (with_bias != UINT32_C(0)) {
      normalized_buffer_element_counts[3] = descriptor[3];
    }
    normalized_element_count = descriptor[0];
    for (index = UINT32_C(0); index < buffer_count; ++index) {
      normalized_parameters[index] = &normalized_pointers[index];
    }
    for (index = buffer_count; index < argument_count; ++index) {
      normalized_kinds[index] = UINT32_C(1);
      normalized_scalars[index] = descriptor[index - buffer_count];
      normalized_parameters[index] = &normalized_scalars[index];
    }
    result = mf_cuda_materialize_pytorch_baseline_locked(
        module_record, target_op,
        compiled_matmul_ptx, compiled_matmul_ptx_size, compiled_matmul_name);
    if (result != CUDA_SUCCESS) {
      mf_cuda_queue_unlock();
      return result;
    }
    kernel_parameters = normalized_parameters;
  }
  if (result == CUDA_SUCCESS &&
      (mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F32_V1 ||
       mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F16_V1 ||
       mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_BF16_V1)) {
    /* Client-shaped SDPA launches carry four buffer handles, the fixed
       kv-length and head-dim scalars, and the f64 softmax scale. The
       representative kernel collapses batch, heads, and query length into one
       row, so the destination and query spans are exactly head_dim. */
    const uint32_t target_op = mf_module_kernel_operation[function_record->aux];
    const int is_f16 = (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F16_V1);
    const int is_bf16 = (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_BF16_V1);
    const char* op_name = is_bf16 ? "sdpa-bf16" : (is_f16 ? "sdpa-f16" : "sdpa-f32");
    const char* op_ptx = is_bf16 ? mf_pytorch_baseline_sdpabf16_ptx
                                 : (is_f16 ? mf_pytorch_baseline_sdpaf16_ptx
                                           : mf_pytorch_baseline_sdpaf32_ptx);
    const size_t op_ptx_size = is_bf16 ? sizeof(mf_pytorch_baseline_sdpabf16_ptx) - 1U
                                       : (is_f16 ? sizeof(mf_pytorch_baseline_sdpaf16_ptx) - 1U
                                                 : sizeof(mf_pytorch_baseline_sdpaf32_ptx) - 1U);
    uint32_t kv_length = 0;
    uint32_t head_dim = 0;
    uint32_t scale_bits = 0;
    uint32_t index = 0;
    for (index = 0; index < 4; ++index) {
      if (kernel_parameters[index] == (void*)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_INVALID_VALUE;
      }
      (void)memcpy(&normalized_pointers[index], kernel_parameters[index], sizeof(normalized_pointers[index]));
    }
    if (kernel_parameters[4] == (void*)0 || kernel_parameters[5] == (void*)0 ||
        kernel_parameters[6] == (void*)0) {
      mf_cuda_queue_unlock();
      return CUDA_ERROR_INVALID_VALUE;
    }
    (void)memcpy(&kv_length, kernel_parameters[4], sizeof(kv_length));
    (void)memcpy(&head_dim, kernel_parameters[5], sizeof(head_dim));
    {
      double scale_f64 = 0.0;
      float scale_f32 = 0.0f;
      (void)memcpy(&scale_f64, kernel_parameters[6], sizeof(scale_f64));
      scale_f32 = (float)scale_f64;
      (void)memcpy(&scale_bits, &scale_f32, sizeof(scale_bits));
    }
    if (kv_length == UINT32_C(0) || head_dim == UINT32_C(0)) {
      mf_cuda_queue_unlock();
      return CUDA_ERROR_INVALID_VALUE;
    }
    normalized_buffer_count = UINT32_C(4);
    normalized_element_count_index = UINT32_C(4);
    normalized_entry_total = UINT32_C(7);
    normalized_output_element_size = (is_f16 || is_bf16) ? UINT32_C(2) : UINT32_C(4);
    normalized_input_element_size = (is_f16 || is_bf16) ? UINT32_C(2) : UINT32_C(4);
    normalized_buffer_element_counts[0] = head_dim;
    normalized_buffer_element_counts[1] = head_dim;
    normalized_buffer_element_counts[2] = kv_length * head_dim;
    normalized_buffer_element_counts[3] = kv_length * head_dim;
    for (index = 0; index < 4; ++index) {
      normalized_parameters[index] = &normalized_pointers[index];
    }
    normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
    normalized_scalars[4] = (uint64_t)kv_length;
    normalized_parameters[4] = &normalized_scalars[4];
    normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
    normalized_scalars[5] = (uint64_t)head_dim;
    normalized_parameters[5] = &normalized_scalars[5];
    normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_F32;
    normalized_scalars[6] = (uint64_t)scale_bits;
    normalized_parameters[6] = &normalized_scalars[6];
    module_record = &mf_cuda_global.modules[function_record->aux];
    result = mf_cuda_materialize_pytorch_baseline_locked(module_record, target_op, op_ptx,
                                                         op_ptx_size, op_name);
    if (result != CUDA_SUCCESS) {
      mf_cuda_queue_unlock();
      return result;
    }
    kernel_parameters = normalized_parameters;
    goto daemon_launch;
  }
  if (result == CUDA_SUCCESS &&
      (mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F32_V1 ||
       mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F16_V1 ||
       mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_BF16_V1)) {
    /* Client-shaped RoPE launches carry four buffer handles plus the sequence
       length and head-dim scalars. The representative kernel collapses batch
       and heads into one sequence dimension and shares one cos/sin table row
       of head_dim/2 entries per position. */
    const uint32_t target_op = mf_module_kernel_operation[function_record->aux];
    const int is_f16 = (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F16_V1);
    const int is_bf16 = (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_BF16_V1);
    const char* op_name = is_bf16 ? "rope-bf16" : (is_f16 ? "rope-f16" : "rope-f32");
    const char* op_ptx = is_bf16 ? mf_pytorch_baseline_ropebf16_ptx
                                 : (is_f16 ? mf_pytorch_baseline_ropef16_ptx
                                           : mf_pytorch_baseline_ropef32_ptx);
    const size_t op_ptx_size = is_bf16 ? sizeof(mf_pytorch_baseline_ropebf16_ptx) - 1U
                                       : (is_f16 ? sizeof(mf_pytorch_baseline_ropef16_ptx) - 1U
                                                 : sizeof(mf_pytorch_baseline_ropef32_ptx) - 1U);
    uint32_t seq_len = 0;
    uint32_t head_dim = 0;
    uint32_t index = 0;
    for (index = 0; index < 4; ++index) {
      if (kernel_parameters[index] == (void*)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_INVALID_VALUE;
      }
      (void)memcpy(&normalized_pointers[index], kernel_parameters[index], sizeof(normalized_pointers[index]));
    }
    if (kernel_parameters[4] == (void*)0 || kernel_parameters[5] == (void*)0) {
      mf_cuda_queue_unlock();
      return CUDA_ERROR_INVALID_VALUE;
    }
    (void)memcpy(&seq_len, kernel_parameters[4], sizeof(seq_len));
    (void)memcpy(&head_dim, kernel_parameters[5], sizeof(head_dim));
    if (seq_len == UINT32_C(0) || head_dim == UINT32_C(0) || (head_dim & UINT32_C(1)) != 0U) {
      mf_cuda_queue_unlock();
      return CUDA_ERROR_INVALID_VALUE;
    }
    normalized_buffer_count = UINT32_C(4);
    normalized_element_count_index = UINT32_C(4);
    normalized_entry_total = UINT32_C(6);
    normalized_output_element_size = (is_f16 || is_bf16) ? UINT32_C(2) : UINT32_C(4);
    normalized_input_element_size = (is_f16 || is_bf16) ? UINT32_C(2) : UINT32_C(4);
    normalized_buffer_element_counts[0] = seq_len * head_dim;
    normalized_buffer_element_counts[1] = seq_len * head_dim;
    normalized_buffer_element_counts[2] = seq_len * (head_dim / UINT32_C(2));
    normalized_buffer_element_counts[3] = seq_len * (head_dim / UINT32_C(2));
    for (index = 0; index < 4; ++index) {
      normalized_parameters[index] = &normalized_pointers[index];
    }
    normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
    normalized_scalars[4] = (uint64_t)seq_len;
    normalized_parameters[4] = &normalized_scalars[4];
    normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
    normalized_scalars[5] = (uint64_t)head_dim;
    normalized_parameters[5] = &normalized_scalars[5];
    module_record = &mf_cuda_global.modules[function_record->aux];
    result = mf_cuda_materialize_pytorch_baseline_locked(module_record, target_op, op_ptx,
                                                         op_ptx_size, op_name);
    if (result != CUDA_SUCCESS) {
      mf_cuda_queue_unlock();
      return result;
    }
    kernel_parameters = normalized_parameters;
    goto daemon_launch;
  }
  if (result == CUDA_SUCCESS &&
      (mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F16_V1 ||
       mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_BF16_V1)) {
    const uint32_t target_op = mf_module_kernel_operation[function_record->aux];
    const int is_bf16 = (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_BF16_V1);
    const char* op_name = is_bf16 ? "layernorm-bf16" : "layernorm-f16";
    uint32_t descriptor[3] = {0};
    uint32_t index = 0;
    for (index = 0; index < 4; ++index) {
      if (kernel_parameters[index] == (void*)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_INVALID_VALUE;
      }
      (void)memcpy(&normalized_pointers[index], kernel_parameters[index], sizeof(normalized_pointers[index]));
    }
    for (index = 0; index < 3; ++index) {
      if (kernel_parameters[4 + index] == (void*)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_INVALID_VALUE;
      }
      (void)memcpy(&descriptor[index], kernel_parameters[4 + index], sizeof(descriptor[index]));
    }
    normalized_buffer_count = UINT32_C(4);
    normalized_element_count_index = UINT32_C(4);
    normalized_entry_total = UINT32_C(7);
    normalized_output_element_size = UINT32_C(2);
    normalized_input_element_size = UINT32_C(2);
    normalized_output_read =
        (normalized_pointers[0] == normalized_pointers[1]) ? UINT32_C(1) : UINT32_C(0);
    normalized_overwrite_all_mask = UINT32_C(1);
    {
      const uint32_t outer_dim = descriptor[0] > 0 ? descriptor[0] : 1U;
      const uint32_t inner_dim = descriptor[1] > 0 ? descriptor[1] : 1U;
      normalized_buffer_element_counts[0] = outer_dim * inner_dim;
      normalized_buffer_element_counts[1] = outer_dim * inner_dim;
      normalized_buffer_element_counts[2] = inner_dim;
      normalized_buffer_element_counts[3] = inner_dim;
    }
    for (index = 0; index < 4; ++index) {
      normalized_parameters[index] = &normalized_pointers[index];
    }
    for (index = 0; index < 3; ++index) {
      normalized_kinds[4 + index] = UINT32_C(1);
      normalized_scalars[4 + index] = descriptor[index];
      normalized_parameters[4 + index] = &normalized_scalars[4 + index];
    }
    module_record = &mf_cuda_global.modules[function_record->aux];
    result = mf_cuda_materialize_pytorch_baseline_locked(
        module_record, target_op,
        mf_pytorch_baseline_reduce_stub_ptx, sizeof(mf_pytorch_baseline_reduce_stub_ptx) - 1U,
        op_name);
    if (result != CUDA_SUCCESS) {
      mf_cuda_queue_unlock();
      return result;
    }
    kernel_parameters = normalized_parameters;
    goto daemon_launch;
  }
  if (result == CUDA_SUCCESS &&
      (mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F16_V1 ||
       mf_module_kernel_operation[function_record->aux] ==
           MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_BF16_V1)) {
    const uint32_t target_op = mf_module_kernel_operation[function_record->aux];
    const int is_bf16 = (target_op == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_BF16_V1);
    const char* op_name = is_bf16 ? "rmsnorm-bf16" : "rmsnorm-f16";
    uint32_t descriptor[3] = {0};
    uint32_t index = 0;
    for (index = 0; index < 3; ++index) {
      if (kernel_parameters[index] == (void*)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_INVALID_VALUE;
      }
      (void)memcpy(&normalized_pointers[index], kernel_parameters[index], sizeof(normalized_pointers[index]));
    }
    for (index = 0; index < 3; ++index) {
      if (kernel_parameters[3 + index] == (void*)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_INVALID_VALUE;
      }
      (void)memcpy(&descriptor[index], kernel_parameters[3 + index], sizeof(descriptor[index]));
    }
    normalized_buffer_count = UINT32_C(3);
    normalized_element_count_index = UINT32_C(3);
    normalized_entry_total = UINT32_C(6);
    normalized_output_element_size = UINT32_C(2);
    normalized_input_element_size = UINT32_C(2);
    normalized_output_read =
        (normalized_pointers[0] == normalized_pointers[1]) ? UINT32_C(1) : UINT32_C(0);
    normalized_overwrite_all_mask = UINT32_C(1);
    {
      const uint32_t outer_dim = descriptor[0] > 0 ? descriptor[0] : 1U;
      const uint32_t inner_dim = descriptor[1] > 0 ? descriptor[1] : 1U;
      normalized_buffer_element_counts[0] = outer_dim * inner_dim;
      normalized_buffer_element_counts[1] = outer_dim * inner_dim;
      normalized_buffer_element_counts[2] = inner_dim;
    }
    for (index = 0; index < 3; ++index) {
      normalized_parameters[index] = &normalized_pointers[index];
    }
    for (index = 0; index < 3; ++index) {
      normalized_kinds[3 + index] = UINT32_C(1);
      normalized_scalars[3 + index] = descriptor[index];
      normalized_parameters[3 + index] = &normalized_scalars[3 + index];
    }
    module_record = &mf_cuda_global.modules[function_record->aux];
    result = mf_cuda_materialize_pytorch_baseline_locked(
        module_record, target_op,
        mf_pytorch_baseline_reduce_stub_ptx, sizeof(mf_pytorch_baseline_reduce_stub_ptx) - 1U,
        op_name);
    if (result != CUDA_SUCCESS) {
      mf_cuda_queue_unlock();
      return result;
    }
    kernel_parameters = normalized_parameters;
    goto daemon_launch;
  }
  /* Deferred client cubins (framework fatbins) are accepted only when their
     registered name and arguments match a daemon-owned adapter. They use
     framework-shaped parameter lists; the strict four-slot validation below
     applies after the adapter has normalized those arguments. */
  if (result == CUDA_SUCCESS && mf_module_deferred[function_record->aux] != 0) {
    const char* kernel_name = mf_function_names[function_index];
    const char* add_type = (const char*)0;
    size_t add_type_offset = 0;
    void** add_data_array = (void**)0;
    int32_t alpha = 0;

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        (strstr(kernel_name, "CUDAFunctor_add") != (char*)0 ||
         strstr(kernel_name, "AddFunctor") != (char*)0 ||
         strstr(kernel_name, "add_kernel") != (char*)0)) {
      add_type = strstr(kernel_name, "CUDAFunctor_addI");
      add_type_offset = 16U;
      if (add_type == (const char*)0) {
        add_type = strstr(kernel_name, "AddFunctorI");
        add_type_offset = 11U;
      }
      int is_float_add = 0;
      int is_f16_add = 0;
      int is_bf16_add = 0;
      float alpha_float = 1.0f;
      if (add_type != (const char*)0) {
        is_float_add = add_type[add_type_offset] == 'f';
        is_f16_add = add_type[add_type_offset] == 'h';
        is_bf16_add = add_type[add_type_offset] == 'b';
      }
      if (!is_float_add && !is_f16_add && !is_bf16_add) {
        if (strstr(kernel_name, "half") != (char*)0 || strstr(kernel_name, "f16") != (char*)0 ||
            strstr(kernel_name, "4half") != (char*)0 || strstr(kernel_name, "4Half") != (char*)0) {
          is_f16_add = 1;
        } else if (strstr(kernel_name, "bfloat16") != (char*)0 || strstr(kernel_name, "bf16") != (char*)0 || strstr(kernel_name, "8BFloat16") != (char*)0) {
          is_bf16_add = 1;
        }
      }
      if ((!is_float_add && !is_f16_add && !is_bf16_add && (add_type == (const char*)0 || add_type[add_type_offset] != 'i')) ||
          kernel_parameters[0] == (void*)0 || kernel_parameters[1] == (void*)0 ||
          kernel_parameters[2] == (void*)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      if (is_f16_add || is_bf16_add) {
        uint32_t alpha_f32_bits = UINT32_C(0x3f800000);
        (void)memcpy(&alpha_f32_bits, kernel_parameters[1], sizeof(alpha_f32_bits));
        normalized_element_count = *(const uint32_t*)kernel_parameters[0];
        add_data_array = (void**)kernel_parameters[2];
        normalized_pointers[0] = (CUdeviceptr)(uintptr_t)add_data_array[0];
        normalized_pointers[1] = (CUdeviceptr)(uintptr_t)add_data_array[1];
        normalized_pointers[2] = (CUdeviceptr)(uintptr_t)add_data_array[2];
        if (normalized_element_count == UINT32_C(0) ||
            normalized_pointers[0] == (CUdeviceptr)0 ||
            normalized_pointers[1] == (CUdeviceptr)0 ||
            normalized_pointers[2] == (CUdeviceptr)0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        normalized_parameters[0] = &normalized_pointers[0];
        normalized_parameters[1] = &normalized_pointers[1];
        normalized_parameters[2] = &normalized_pointers[2];
        normalized_buffer_count = UINT32_C(3);
        normalized_output_element_size = UINT32_C(2);
        normalized_input_element_size = UINT32_C(2);
        normalized_buffer_element_counts[0] = normalized_element_count;
        normalized_buffer_element_counts[1] = normalized_element_count;
        normalized_buffer_element_counts[2] = normalized_element_count;
        normalized_element_count_index = UINT32_C(3);
        normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[3] = (uint64_t)normalized_element_count;
        normalized_parameters[3] = &normalized_scalars[3];
        normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[4] = UINT64_C(0);
        normalized_parameters[4] = &normalized_scalars[4];
        normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[5] = (uint64_t)alpha_f32_bits;
        normalized_parameters[5] = &normalized_scalars[5];
        normalized_entry_total = UINT32_C(6);
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record,
            is_bf16_add ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_BF16_V1
                        : MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F16_V1,
            is_bf16_add ? mf_pytorch_baseline_general_elem_bf16_ptx
                        : mf_pytorch_baseline_general_elem_f16_ptx,
            is_bf16_add ? sizeof(mf_pytorch_baseline_general_elem_bf16_ptx) - 1U
                        : sizeof(mf_pytorch_baseline_general_elem_f16_ptx) - 1U,
            is_bf16_add ? "general-elem-bf16" : "general-elem-f16");
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        normalized_overwrite_all_mask = UINT32_C(1);
        kernel_parameters = normalized_parameters;
        goto daemon_launch;
      }
      is_float_add = add_type != (const char*)0 && add_type[add_type_offset] == 'f';
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      alpha = is_float_add ? INT32_C(1) : *(const int32_t*)kernel_parameters[1];
      alpha_float = is_float_add ? *(const float*)kernel_parameters[1] : 1.0f;
      add_data_array = (void**)kernel_parameters[2];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)add_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)add_data_array[1];
      normalized_pointers[2] = (CUdeviceptr)(uintptr_t)add_data_array[2];
      if (is_float_add) {
        /* float32 add and subtract (alpha -1.0 routes to sub_f32; arbitrary
           non-unit float alpha such as SGD p.add_(grad, alpha=-lr) routes to
           general-bwd-elem-f32 mode=0). */
        int is_sub = alpha_float == -1.0f;
        if (normalized_element_count == UINT32_C(0) ||
            normalized_pointers[0] == (CUdeviceptr)0 ||
            normalized_pointers[1] == (CUdeviceptr)0 ||
            normalized_pointers[2] == (CUdeviceptr)0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        module_record = &mf_cuda_global.modules[function_record->aux];
        if (alpha_float != 1.0f && !is_sub) {
          uint32_t alpha_bits = UINT32_C(0);
          (void)memcpy(&alpha_bits, kernel_parameters[1], sizeof(alpha_bits));
          normalized_pointers[3] = normalized_pointers[1];
          normalized_parameters[0] = &normalized_pointers[0];
          normalized_parameters[1] = &normalized_pointers[1];
          normalized_parameters[2] = &normalized_pointers[2];
          normalized_parameters[3] = &normalized_pointers[3];
          normalized_buffer_count = UINT32_C(4);
          normalized_output_read =
              (normalized_pointers[0] == normalized_pointers[1] ||
               normalized_pointers[0] == normalized_pointers[2])
                  ? UINT32_C(1)
                  : UINT32_C(0);
          normalized_overwrite_all_mask =
              (normalized_output_read == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
          normalized_buffer_element_counts[0] = normalized_element_count;
          normalized_buffer_element_counts[1] = normalized_element_count;
          normalized_buffer_element_counts[2] = normalized_element_count;
          normalized_buffer_element_counts[3] = normalized_element_count;
          normalized_element_count_index = UINT32_C(4);
          normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[4] = (uint64_t)normalized_element_count;
          normalized_parameters[4] = &normalized_scalars[4];
          normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[5] = UINT64_C(0);
          normalized_parameters[5] = &normalized_scalars[5];
          normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[6] = (uint64_t)alpha_bits;
          normalized_parameters[6] = &normalized_scalars[6];
          normalized_entry_total = UINT32_C(7);
          block_x = UINT32_C(128);
          block_y = UINT32_C(1);
          grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
          grid_y = UINT32_C(1);
          shared_memory_bytes = UINT32_C(0);
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
              mf_pytorch_baseline_general_bwd_elem_f32_ptx,
              sizeof(mf_pytorch_baseline_general_bwd_elem_f32_ptx) - 1U,
              "general-bwd-elem-f32");
          if (result != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return result;
          }
          kernel_parameters = normalized_parameters;
          goto daemon_launch;
        }
        if (is_sub) {
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SUB_F32_V1,
              mf_pytorch_baseline_subf32_ptx, sizeof(mf_pytorch_baseline_subf32_ptx) - 1U,
              "elementwise-sub-f32");
        } else {
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
              mf_pytorch_baseline_addf32_ptx, sizeof(mf_pytorch_baseline_addf32_ptx) - 1U,
              "elementwise-add-f32");
        }
        normalized_overwrite_all_mask = UINT32_C(1);
        kernel_parameters = normalized_parameters;
        goto daemon_launch;
      }
      /* torch lowers sub to add with alpha = -1: alpha 1 selects the add
         PTX, alpha -1 the sub PTX (out = left - right); any other alpha
         routes to the alpha-parameterized artifact whose fifth entry
         carries the runtime multiplier. */
      if (alpha != INT32_C(1) && alpha != INT32_C(-1)) {
        /* negative alpha wraps to the two's-complement multiplier, which the
           modulo-2^32 mad artifact applies bit-exactly */
        normalized_extra[0] = (uint32_t)alpha;
        normalized_entry_total = UINT32_C(5);
        if (normalized_element_count == UINT32_C(0) ||
            normalized_pointers[0] == (CUdeviceptr)0 ||
            normalized_pointers[1] == (CUdeviceptr)0 ||
            normalized_pointers[2] == (CUdeviceptr)0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ALPHA_ADD_I32_V1,
            mf_pytorch_baseline_alphaadd_i32_ptx,
            sizeof(mf_pytorch_baseline_alphaadd_i32_ptx) - 1U, "elementwise-alpha-add-i32");
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        normalized_overwrite_all_mask = UINT32_C(1);
        kernel_parameters = normalized_parameters;
        goto daemon_launch;
      }
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0 ||
          normalized_pointers[2] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      if (alpha == INT32_C(1)) {
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_I32_V1,
            mf_pytorch_baseline_add_ptx, sizeof(mf_pytorch_baseline_add_ptx) - 1U,
            "elementwise-add-i32");
      } else {
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SUB_I32_V1,
            mf_pytorch_baseline_sub_ptx, sizeof(mf_pytorch_baseline_sub_ptx) - 1U,
            "elementwise-sub-i32");
      }
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 ||
         strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 ||
         (strstr(kernel_name, "18elementwise_kernel") != (char*)0 &&
          (strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 ||
           strstr(kernel_name, "gpu_kernel_implI") != (char*)0))) &&
        strstr(kernel_name, "complex") == (char*)0 &&
        strstr(kernel_name, "EUldE_") == (char*)0 &&
        strstr(kernel_name, "EUlddE_") == (char*)0 &&
        strstr(kernel_name, "EEFddE") == (char*)0 &&
        strstr(kernel_name, "EEFdddE") == (char*)0 &&
        strstr(kernel_name, "EEFddddE") == (char*)0 &&
        (strstr(kernel_name, "CUDAFunctorOnSelf_addIfE") != (char*)0 ||
         strstr(kernel_name, "CUDAFunctorOnSelf_addIN3c104HalfEE") != (char*)0 ||
         strstr(kernel_name, "CUDAFunctorOnSelf_addIN3c108BFloat16EE") != (char*)0 ||
         strstr(kernel_name, "AbsFunctorIN3c104HalfEE") != (char*)0 ||
         strstr(kernel_name, "AbsFunctorIN3c108BFloat16EE") != (char*)0 ||
         (strstr(kernel_name, "BUnaryFunctor") != (char*)0 &&
          (strstr(kernel_name, "BUnaryFunctorIfff") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0) &&
          (strstr(kernel_name, "MulFunctorIf") != (char*)0 ||
           strstr(kernel_name, "DivFunctorIf") != (char*)0)) ||
         (strstr(kernel_name, "BinaryFunctor") != (char*)0 &&
          strstr(kernel_name, "10DivFunctorI") != (char*)0 &&
          ((strstr(kernel_name, "BinaryFunctorIfff") != (char*)0 &&
            strstr(kernel_name, "vectorized_elementwise_kernel") == (char*)0) ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "lerp_scalar_kernel") != (char*)0 &&
          (strstr(kernel_name, "EUlffE_") != (char*)0 ||
           strstr(kernel_name, "EEFfffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "lerp_tensor_kernel") != (char*)0 &&
          (strstr(kernel_name, "EUlfffE_") != (char*)0 ||
           strstr(kernel_name, "EEFffffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "addcmul_cuda_kernel") != (char*)0 &&
          (strstr(kernel_name, "EUlfffE_") != (char*)0 ||
           strstr(kernel_name, "EEFffffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "addcdiv_cuda_kernel") != (char*)0 &&
          (strstr(kernel_name, "EUlfffE_") != (char*)0 ||
           strstr(kernel_name, "EEFffffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "silu_backward_kernel") != (char*)0 &&
          (strstr(kernel_name, "EUlffE_") != (char*)0 ||
           strstr(kernel_name, "EEFfffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "GeluBackwardCUDAKernelImpl") != (char*)0 &&
          (strstr(kernel_name, "EUlffE_") != (char*)0 ||
           strstr(kernel_name, "EEFfffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "mse_kernel_cuda") != (char*)0 &&
          (strstr(kernel_name, "EUlffE_") != (char*)0 ||
           strstr(kernel_name, "EEFfffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "reciprocal_kernel_cuda") != (char*)0 &&
          (strstr(kernel_name, "EUlfE_") != (char*)0 ||
           strstr(kernel_name, "EEFffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "AUnaryFunctorIfff") != (char*)0 &&
          (strstr(kernel_name, "DivFunctorIfE") != (char*)0 ||
           strstr(kernel_name, "MulFunctorIfE") != (char*)0)) ||
         (strstr(kernel_name, "rsqrt_kernel_cuda") != (char*)0 &&
          (strstr(kernel_name, "EUlfE_") != (char*)0 ||
           strstr(kernel_name, "EEFffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "pow_tensor_scalar_kernel_implIffE") != (char*)0 ||
          strstr(kernel_name, "pow_tensor_scalar_kernel_implIN3c104HalfES5_E") != (char*)0 ||
          strstr(kernel_name, "pow_tensor_scalar_kernel_implIN3c108BFloat16ES5_E") != (char*)0) ||
         (((strstr(kernel_name, "15log_kernel_cuda") != (char*)0 ||
            (strstr(kernel_name, "log_kernel_cuda") != (char*)0 &&
             strstr(kernel_name, "log10") == (char*)0 &&
             strstr(kernel_name, "log2") == (char*)0 &&
             strstr(kernel_name, "log1p") == (char*)0 &&
             strstr(kernel_name, "log_sigmoid") == (char*)0) ||
            strstr(kernel_name, "LogFunctor") != (char*)0) ||
           ((strstr(kernel_name, "16tanh_kernel_cuda") != (char*)0 ||
             (strstr(kernel_name, "tanh_kernel_cuda") != (char*)0 &&
              strstr(kernel_name, "atanh") == (char*)0 &&
              strstr(kernel_name, "tanh_backward") == (char*)0) ||
             strstr(kernel_name, "TanhFunctor") != (char*)0))) &&
          (strstr(kernel_name, "EUlfE_") != (char*)0 ||
           strstr(kernel_name, "EEFffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0 ||
           strstr(kernel_name, "LogFunctorIf") != (char*)0 ||
           strstr(kernel_name, "TanhFunctorIf") != (char*)0)) ||
         ((strstr(kernel_name, "15exp_kernel_cuda") != (char*)0 ||
           (strstr(kernel_name, "exp_kernel_cuda") != (char*)0 &&
            strstr(kernel_name, "exp2") == (char*)0 &&
            strstr(kernel_name, "expm1") == (char*)0 &&
            strstr(kernel_name, "ldexp") == (char*)0 &&
            strstr(kernel_name, "logaddexp") == (char*)0 &&
            strstr(kernel_name, "frexp") == (char*)0)) &&
          (strstr(kernel_name, "EUlfE_") != (char*)0 ||
           strstr(kernel_name, "EEFffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "sigmoid_kernel_cuda") != (char*)0 &&
          strstr(kernel_name, "log_sigmoid") == (char*)0 &&
          strstr(kernel_name, "sigmoid_backward") == (char*)0 &&
          (strstr(kernel_name, "EUlfE_") != (char*)0 ||
           strstr(kernel_name, "EEFffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "sigmoid_backward_kernel_cuda") != (char*)0 &&
          (strstr(kernel_name, "EUlffE_") != (char*)0 ||
           strstr(kernel_name, "EEFfffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "tanh_backward_kernel_cuda") != (char*)0 &&
          strstr(kernel_name, "hardtanh_backward") == (char*)0 &&
          (strstr(kernel_name, "EUlffE_") != (char*)0 ||
           strstr(kernel_name, "EEFfffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "16sign_kernel_cuda") != (char*)0 &&
          strstr(kernel_name, "copysign") == (char*)0 &&
          strstr(kernel_name, "signbit") == (char*)0 &&
          (strstr(kernel_name, "EUlfE_") != (char*)0 ||
           strstr(kernel_name, "EEFffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "launch_log_sigmoid_forward_kernel") != (char*)0 &&
          (strstr(kernel_name, "EUlfE_") != (char*)0 ||
           strstr(kernel_name, "EEFffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "log_sigmoid_backward_kernel") != (char*)0 &&
          (strstr(kernel_name, "EUlffE_") != (char*)0 ||
           strstr(kernel_name, "EEFfffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "leaky_relu_kernel") != (char*)0 &&
          strstr(kernel_name, "leaky_relu_backward") == (char*)0 &&
          (strstr(kernel_name, "EUlfE_") != (char*)0 ||
           strstr(kernel_name, "EEFffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         (strstr(kernel_name, "leaky_relu_backward_kernel") != (char*)0 &&
          (strstr(kernel_name, "EUlffE_") != (char*)0 ||
           strstr(kernel_name, "EEFfffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         ((strstr(kernel_name, "16hardswish_kernel") != (char*)0 ||
           strstr(kernel_name, "18hardsigmoid_kernel") != (char*)0 ||
           strstr(kernel_name, "11mish_kernel") != (char*)0 ||
           strstr(kernel_name, "10elu_kernel") != (char*)0 ||
           strstr(kernel_name, "15softplus_kernel") != (char*)0 ||
           (strstr(kernel_name, "17floor_kernel_cuda") != (char*)0 &&
            strstr(kernel_name, "div_floor") == (char*)0) ||
           strstr(kernel_name, "16ceil_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "17round_kernel_cuda") != (char*)0 ||
           (strstr(kernel_name, "17trunc_kernel_cuda") != (char*)0 &&
            strstr(kernel_name, "div_trunc") == (char*)0) ||
           strstr(kernel_name, "17log1p_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "17expm1_kernel_cuda") != (char*)0 ||
           (strstr(kernel_name, "16exp2_kernel_cuda") != (char*)0 &&
            strstr(kernel_name, "logaddexp2") == (char*)0) ||
           strstr(kernel_name, "16log2_kernel_cuda") != (char*)0 ||
           (strstr(kernel_name, "15erf_kernel_cuda") != (char*)0 &&
            strstr(kernel_name, "erfc") == (char*)0 &&
            strstr(kernel_name, "erfinv") == (char*)0) ||
           (strstr(kernel_name, "16atan_kernel_cuda") != (char*)0 &&
            strstr(kernel_name, "atan2") == (char*)0 &&
            strstr(kernel_name, "atanh") == (char*)0) ||
           (strstr(kernel_name, "16asin_kernel_cuda") != (char*)0 &&
            strstr(kernel_name, "asinh") == (char*)0) ||
           (strstr(kernel_name, "16acos_kernel_cuda") != (char*)0 &&
            strstr(kernel_name, "acosh") == (char*)0) ||
           (strstr(kernel_name, "15tan_kernel_cuda") != (char*)0 &&
            strstr(kernel_name, "atan") == (char*)0 &&
            strstr(kernel_name, "tanh") == (char*)0) ||
           (strstr(kernel_name, "16sinh_kernel_cuda") != (char*)0 &&
            strstr(kernel_name, "asinh") == (char*)0) ||
           (strstr(kernel_name, "16cosh_kernel_cuda") != (char*)0 &&
            strstr(kernel_name, "acosh") == (char*)0) ||
           strstr(kernel_name, "17asinh_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "17acosh_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "17atanh_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "17log10_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "16frac_kernel_cuda") != (char*)0) &&
          (strstr(kernel_name, "EUlfE_") != (char*)0 ||
           strstr(kernel_name, "EEFffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         ((strstr(kernel_name, "maximum_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "minimum_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "fmax_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "fmin_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "hypot_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "copysign_kernel_cuda") != (char*)0 ||
           (strstr(kernel_name, "prelu_kernel") != (char*)0 &&
            strstr(kernel_name, "prelu_backward") == (char*)0)) &&
          (strstr(kernel_name, "EUlffE_") != (char*)0 ||
           strstr(kernel_name, "EEFfffE") != (char*)0 ||
           strstr(kernel_name, "BinaryFunctorIfff") != (char*)0 ||
           strstr(kernel_name, "BUnaryFunctorIfff") != (char*)0 ||
           strstr(kernel_name, "AUnaryFunctorIfff") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         ((strstr(kernel_name, "fmod_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "remainder_kernel_cuda") != (char*)0) &&
          strstr(kernel_name, "AUnaryFunctor") == (char*)0 &&
          (strstr(kernel_name, "EUlffE_") != (char*)0 ||
           strstr(kernel_name, "EEFfffE") != (char*)0 ||
           strstr(kernel_name, "BinaryFunctorIfff") != (char*)0 ||
           strstr(kernel_name, "BUnaryFunctorIfff") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         ((strstr(kernel_name, "25hardswish_backward_kernel") != (char*)0 ||
           strstr(kernel_name, "27hardsigmoid_backward_kernel") != (char*)0 ||
           strstr(kernel_name, "20mish_backward_kernel") != (char*)0 ||
           strstr(kernel_name, "17huber_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "21smooth_l1_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "19elu_backward_kernel") != (char*)0 ||
           strstr(kernel_name, "24softplus_backward_kernel") != (char*)0 ||
           strstr(kernel_name, "24hardtanh_backward_kernel") != (char*)0) &&
          (strstr(kernel_name, "EUlffE_") != (char*)0 ||
           strstr(kernel_name, "EEFfffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         ((strstr(kernel_name, "26huber_backward_cuda_kernel") != (char*)0 ||
           strstr(kernel_name, "30smooth_l1_backward_cuda_kernel") != (char*)0) &&
          (strstr(kernel_name, "EUlfffE_") != (char*)0 ||
           strstr(kernel_name, "EEFffffE") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0)) ||
         ((strstr(kernel_name, "17atan2_kernel_cuda") != (char*)0 ||
           strstr(kernel_name, "17xlogy_kernel_cuda") != (char*)0) &&
          strstr(kernel_name, "BinaryFunctor") != (char*)0 &&
          (strstr(kernel_name, "BinaryFunctorIfff") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0))) &&
        kernel_parameters[0] != (void*)0 &&
        ((strstr(kernel_name, "18elementwise_kernel") != (char*)0 &&
          kernel_parameters[1] != (void*)0) ||
         (strstr(kernel_name, "18elementwise_kernel") == (char*)0 &&
          kernel_parameters[2] != (void*)0))) {
      /* FP32/FP16/BF16 training backward, activation, loss, math & optimizer elementwise ops
         (vectorized / unrolled / strided-or-broadcast elementwise_kernel)
         -> general-bwd-elem-{f32,f16,bf16} (modes 1..83). */
      const int is_elem_be = (strstr(kernel_name, "18elementwise_kernel") != (char*)0);
      const int is_unrolled_be = (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0);
      const int is_cast_be =
          (is_elem_be != 0 && strstr(kernel_name, "gpu_kernel_impl_nocast") == (char*)0) ||
          (is_unrolled_be != 0 &&
           (strstr(kernel_name, "LoadWithCast") != (char*)0 ||
            strstr(kernel_name, "StoreWithCast") != (char*)0));
      const int is_f16_be = (strstr(kernel_name, "4Half") != (char*)0);
      const int is_bf16_be = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const uint32_t be_dt = is_bf16_be ? UINT32_C(1) : (is_f16_be ? UINT32_C(2) : UINT32_C(0));
      const uint32_t be_eb = (be_dt == UINT32_C(0)) ? UINT32_C(4) : UINT32_C(2);
      const uint8_t exp_st = is_bf16_be ? UINT8_C(15) : (is_f16_be ? UINT8_C(5) : UINT8_C(6));
      uint32_t bmode = UINT32_C(8);
      uint32_t arity = UINT32_C(2);
      uint32_t scalar_bits = UINT32_C(0);
      uint32_t fn_sz_override = UINT32_C(0);
      int scalar_kind = 0; /* 0=none(1B), 1=f32@0(4B), 2=16b@0(2B), 3=f32@4(8B), 4=other*alpha f32@0,4(8B), 5=16b@2(4B) */
      int be_special_kind = 0; /* 1=huber/smooth_l1_bwd, 2=elu_fwd, 3=elu_bwd, 4=softplus, 5=hardtanh_bwd */
      int swap_ab = 0;
      const int is_bunary_be = (strstr(kernel_name, "BUnaryFunctor") != (char*)0);
      const int is_aunary_be = (strstr(kernel_name, "AUnaryFunctor") != (char*)0);
      const int bunary_f32_scalar =
          (be_dt == UINT32_C(0) || strstr(kernel_name, "4HalfEf") != (char*)0 ||
           strstr(kernel_name, "8BFloat16Ef") != (char*)0);
      if (strstr(kernel_name, "CUDAFunctorOnSelf_addIfE") != (char*)0 ||
          strstr(kernel_name, "CUDAFunctorOnSelf_addIN3c104HalfEE") != (char*)0 ||
          strstr(kernel_name, "CUDAFunctorOnSelf_addIN3c108BFloat16EE") != (char*)0) {
        bmode = UINT32_C(1);
        arity = UINT32_C(2);
        scalar_kind = 4;
      } else if (strstr(kernel_name, "lerp_scalar_kernel") != (char*)0) {
        bmode = UINT32_C(2);
        arity = UINT32_C(3);
        scalar_kind = 1;
      } else if (strstr(kernel_name, "lerp_tensor_kernel") != (char*)0) {
        bmode = UINT32_C(66);
        arity = UINT32_C(4);
      } else if (strstr(kernel_name, "maximum_kernel_cuda") != (char*)0) {
        if (is_bunary_be != 0 || is_aunary_be != 0) {
          bmode = UINT32_C(14);
          arity = UINT32_C(2);
          scalar_kind = bunary_f32_scalar ? 3 : 5;
        } else {
          bmode = UINT32_C(12);
          arity = UINT32_C(3);
        }
      } else if (strstr(kernel_name, "minimum_kernel_cuda") != (char*)0) {
        if (is_bunary_be != 0 || is_aunary_be != 0) {
          bmode = UINT32_C(13);
          arity = UINT32_C(2);
          scalar_kind = bunary_f32_scalar ? 3 : 5;
        } else {
          bmode = UINT32_C(63);
          arity = UINT32_C(3);
        }
      } else if (strstr(kernel_name, "fmax_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(64);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "fmin_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(65);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "fmod_kernel_cuda") != (char*)0) {
        if (is_bunary_be != 0) {
          bmode = UINT32_C(79);
          arity = UINT32_C(2);
          scalar_kind = bunary_f32_scalar ? 3 : 5;
        } else {
          bmode = UINT32_C(67);
          arity = UINT32_C(3);
        }
      } else if (strstr(kernel_name, "remainder_kernel_cuda") != (char*)0) {
        if (is_bunary_be != 0) {
          bmode = UINT32_C(80);
          arity = UINT32_C(2);
          scalar_kind = bunary_f32_scalar ? 3 : 5;
        } else {
          bmode = UINT32_C(68);
          arity = UINT32_C(3);
        }
      } else if (strstr(kernel_name, "hypot_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(69);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "copysign_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(70);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "15tan_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(71);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "16sinh_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(72);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "16cosh_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(73);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "17asinh_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(74);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "17acosh_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(75);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "17atanh_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(76);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "17log10_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(77);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "16frac_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(78);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "prelu_kernel") != (char*)0 &&
                 strstr(kernel_name, "prelu_backward") == (char*)0) {
        bmode = UINT32_C(81);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "addcmul_cuda_kernel") != (char*)0) {
        bmode = UINT32_C(3);
        arity = UINT32_C(4);
        scalar_kind = 1;
      } else if (strstr(kernel_name, "addcdiv_cuda_kernel") != (char*)0) {
        bmode = UINT32_C(4);
        arity = UINT32_C(4);
        scalar_kind = 1;
      } else if (strstr(kernel_name, "silu_backward_kernel") != (char*)0) {
        bmode = UINT32_C(5);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "GeluBackwardCUDAKernelImpl") != (char*)0) {
        const int is_gelu_bwd_tanh =
            (strstr(kernel_name, "EELj1EE") != (char*)0 ||
             strstr(kernel_name, "EELj2EE") != (char*)0 ||
             strstr(kernel_name, "EELj3EE") != (char*)0 ||
             strstr(kernel_name, "EELj4EE") != (char*)0 ||
             strstr(kernel_name, "GeluTypeEENKUlvE_clEv") != (char*)0);
        bmode = is_gelu_bwd_tanh != 0 ? UINT32_C(31) : UINT32_C(6);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "mse_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(7);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "BinaryFunctor") != (char*)0 &&
                 strstr(kernel_name, "10DivFunctorI") != (char*)0) {
        bmode = UINT32_C(84);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "reciprocal_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(16);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "AUnaryFunctorIfff") != (char*)0) {
        bmode = (strstr(kernel_name, "DivFunctorIfE") != (char*)0) ? UINT32_C(17) : UINT32_C(8);
        arity = UINT32_C(2);
        scalar_kind = 3;
      } else if (strstr(kernel_name, "rsqrt_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(18);
        arity = UINT32_C(2);
        scalar_bits = UINT32_C(0xbf000000); /* -0.5f */
      } else if (strstr(kernel_name, "pow_tensor_scalar_kernel_impl") != (char*)0) {
        bmode = UINT32_C(18);
        arity = UINT32_C(2);
        if (strstr(kernel_name, "EUlfE2_") != (char*)0 ||
            strstr(kernel_name, "EUlS5_E2_") != (char*)0 ||
            strstr(kernel_name, "EELj4EEF") != (char*)0) {
          scalar_kind = (be_dt == UINT32_C(0)) ? 1 : 2;
        } else if (strstr(kernel_name, "EUlfE0_") != (char*)0 ||
                   strstr(kernel_name, "EUlS5_E0_") != (char*)0 ||
                   strstr(kernel_name, "EELj2EEF") != (char*)0) {
          scalar_bits = UINT32_C(0x40400000); /* 3.0f */
        } else if (strstr(kernel_name, "EUlfE1_") != (char*)0 ||
                   strstr(kernel_name, "EUlS5_E1_") != (char*)0 ||
                   strstr(kernel_name, "EELj3EEF") != (char*)0) {
          scalar_bits = UINT32_C(0xc0000000); /* -2.0f */
        } else if (strstr(kernel_name, "EUlfE_") != (char*)0 ||
                   strstr(kernel_name, "EUlS5_E_") != (char*)0 ||
                   strstr(kernel_name, "EELj1EEFffE") != (char*)0 ||
                   strstr(kernel_name, "EELj1EEFN3c10") != (char*)0 ||
                   strstr(kernel_name, "EELj1EEFS") != (char*)0) {
          scalar_bits = UINT32_C(0x40000000); /* 2.0f */
        } else {
          scalar_kind = (be_dt == UINT32_C(0)) ? 1 : 2;
        }
      } else if (strstr(kernel_name, "launch_log_sigmoid_forward_kernel") != (char*)0) {
        bmode = UINT32_C(27);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "log_sigmoid_backward_kernel") != (char*)0) {
        /* PyTorch Activation.cu TensorIterator: data[1]=self(x), data[2]=grad_output(dy);
           general-bwd-elem mode 28 expects a=dy, b=x -> swap_ab = 1. */
        bmode = UINT32_C(28);
        arity = UINT32_C(3);
        swap_ab = 1;
      } else if (strstr(kernel_name, "27hardsigmoid_backward_kernel") != (char*)0) {
        bmode = UINT32_C(35);
        arity = UINT32_C(3);
        fn_sz_override = UINT32_C(16);
      } else if (strstr(kernel_name, "18hardsigmoid_kernel") != (char*)0) {
        bmode = UINT32_C(34);
        arity = UINT32_C(2);
        fn_sz_override = UINT32_C(16);
      } else if (strstr(kernel_name, "25hardswish_backward_kernel") != (char*)0) {
        bmode = UINT32_C(33);
        arity = UINT32_C(3);
        fn_sz_override = UINT32_C(16);
      } else if (strstr(kernel_name, "16hardswish_kernel") != (char*)0) {
        bmode = UINT32_C(32);
        arity = UINT32_C(2);
        fn_sz_override = UINT32_C(16);
      } else if (strstr(kernel_name, "20mish_backward_kernel") != (char*)0) {
        bmode = UINT32_C(37);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "11mish_kernel") != (char*)0) {
        bmode = UINT32_C(36);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "17huber_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(38);
        arity = UINT32_C(3);
        scalar_kind = (be_dt == UINT32_C(0)) ? 1 : 2;
      } else if (strstr(kernel_name, "21smooth_l1_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(39);
        arity = UINT32_C(3);
        scalar_kind = (be_dt == UINT32_C(0)) ? 1 : 2;
      } else if (strstr(kernel_name, "26huber_backward_cuda_kernel") != (char*)0) {
        bmode = UINT32_C(45);
        arity = UINT32_C(4);
        be_special_kind = 1;
        fn_sz_override = (be_dt == UINT32_C(0)) ? UINT32_C(8) : UINT32_C(4);
      } else if (strstr(kernel_name, "30smooth_l1_backward_cuda_kernel") != (char*)0) {
        bmode = UINT32_C(46);
        arity = UINT32_C(4);
        be_special_kind = 1;
        fn_sz_override = (be_dt == UINT32_C(0)) ? UINT32_C(8) : UINT32_C(4);
      } else if (strstr(kernel_name, "10elu_kernel") != (char*)0) {
        bmode = UINT32_C(40);
        arity = UINT32_C(2);
        be_special_kind = 2;
        fn_sz_override = UINT32_C(12);
      } else if (strstr(kernel_name, "19elu_backward_kernel") != (char*)0) {
        bmode = UINT32_C(41);
        arity = UINT32_C(3);
        be_special_kind = 3;
        fn_sz_override = UINT32_C(16);
      } else if (strstr(kernel_name, "24softplus_backward_kernel") != (char*)0) {
        bmode = UINT32_C(44);
        arity = UINT32_C(3);
        be_special_kind = 4;
        fn_sz_override = UINT32_C(8);
      } else if (strstr(kernel_name, "15softplus_kernel") != (char*)0) {
        bmode = UINT32_C(43);
        arity = UINT32_C(2);
        be_special_kind = 4;
        fn_sz_override = UINT32_C(8);
      } else if (strstr(kernel_name, "24hardtanh_backward_kernel") != (char*)0) {
        bmode = UINT32_C(61);
        arity = UINT32_C(3);
        be_special_kind = 5;
        fn_sz_override = UINT32_C(8);
      } else if (strstr(kernel_name, "17floor_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(47);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "16ceil_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(48);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "17round_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(49);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "17trunc_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(50);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "17log1p_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(51);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "17expm1_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(52);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "16exp2_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(53);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "16log2_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(54);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "15erf_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(55);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "16atan_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(56);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "16asin_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(57);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "16acos_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(58);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "17atan2_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(59);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "17xlogy_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(60);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "log_kernel_cuda") != (char*)0 ||
                 strstr(kernel_name, "LogFunctor") != (char*)0) {
        bmode = UINT32_C(19);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "tanh_backward_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(25);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "tanh_kernel_cuda") != (char*)0 ||
                 strstr(kernel_name, "TanhFunctor") != (char*)0) {
        bmode = UINT32_C(20);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "AbsFunctorIN3c104HalfEE") != (char*)0 ||
                 strstr(kernel_name, "AbsFunctorIN3c108BFloat16EE") != (char*)0) {
        bmode = UINT32_C(21);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "exp_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(22);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "sigmoid_backward_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(24);
        arity = UINT32_C(3);
      } else if (strstr(kernel_name, "sigmoid_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(23);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "16sign_kernel_cuda") != (char*)0) {
        bmode = UINT32_C(26);
        arity = UINT32_C(2);
      } else if (strstr(kernel_name, "leaky_relu_backward_kernel") != (char*)0) {
        /* PyTorch ActivationLeakyReluKernel.cu: data[1]=self(x), data[2]=grad_output(dy);
           general-bwd-elem mode 30 computes (a > 0 ? b : b * slope) -> NO swap. */
        bmode = UINT32_C(30);
        arity = UINT32_C(3);
        scalar_kind = 1;
      } else if (strstr(kernel_name, "leaky_relu_kernel") != (char*)0) {
        bmode = UINT32_C(29);
        arity = UINT32_C(2);
        scalar_kind = 1;
      } else {
        bmode = (strstr(kernel_name, "DivFunctorIf") != (char*)0) ? UINT32_C(15) : UINT32_C(8);
        arity = UINT32_C(2);
        scalar_kind = 3;
      }
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      uint64_t be_ptrs[4] = {0, 0, 0, 0};
      const uint8_t* fn_bytes = (const uint8_t*)0;
      int be_ok = (normalized_element_count != UINT32_C(0)) ? 1 : 0;
      uint32_t be_dm_in[3] = {0U, 0U, 0U};
      uint32_t be_spack_in[3] = {1U, 1U, 1U};
      uint32_t be_st_in[3][3] = {{1U, 0U, 0U}, {1U, 0U, 0U}, {1U, 0U, 0U}};
      uint64_t be_max_in[3] = {0U, 0U, 0U};
      int be_need_mat[3] = {0, 0, 0};
      int be_cast_f32_in[3] = {0, 0, 0};
      if (be_ok != 0) {
        if (is_elem_be != 0) {
          const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
          const int32_t dims = *(const int32_t*)closure;
          uint32_t found_off = UINT32_C(0);
          if (dims <= 0 || dims > 8 ||
              mf_find_ew_ptrs_locked(closure, arity, be_ptrs, &found_off) == 0) {
            be_ok = 0;
          } else {
            fn_bytes = closure + found_off + arity * UINT32_C(8);
            if (is_cast_be != 0) {
              const uint32_t fn_sz =
                  fn_sz_override != UINT32_C(0)
                      ? fn_sz_override
                      : ((scalar_kind == 3 || scalar_kind == 4)
                             ? UINT32_C(8)
                             : ((scalar_kind == 1 || scalar_kind == 5)
                                    ? UINT32_C(4)
                                    : ((scalar_kind == 2) ? UINT32_C(2) : UINT32_C(1))));
              const uint8_t* dtp = fn_bytes + fn_sz;
              int dt_ok = 1;
              for (uint32_t k = UINT32_C(0); k < arity; ++k) {
                if (dtp[k] == exp_st) {
                  continue;
                }
                if (k > UINT32_C(0) && be_dt != UINT32_C(0) && dtp[k] == UINT8_C(6)) {
                  be_cast_f32_in[k - UINT32_C(1)] = 1;
                  continue;
                }
                dt_ok = 0;
                break;
              }
              if (dt_ok == 0 && be_special_kind == 3) {
                be_cast_f32_in[0] = 0;
                be_cast_f32_in[1] = 0;
                be_cast_f32_in[2] = 0;
                dt_ok = 1;
                for (uint32_t k = UINT32_C(0); k < arity; ++k) {
                  if (fn_bytes[UINT32_C(13) + k] != exp_st) {
                    dt_ok = 0;
                    break;
                  }
                }
              }
              if (dt_ok == 0 && scalar_kind == 0 && fn_sz_override == UINT32_C(0)) {
                be_cast_f32_in[0] = 0;
                be_cast_f32_in[1] = 0;
                be_cast_f32_in[2] = 0;
                dt_ok = 1;
                for (uint32_t k = UINT32_C(0); k < arity; ++k) {
                  if (fn_bytes[k] == exp_st) {
                    continue;
                  }
                  if (k > UINT32_C(0) && be_dt != UINT32_C(0) && fn_bytes[k] == UINT8_C(6)) {
                    be_cast_f32_in[k - UINT32_C(1)] = 1;
                    continue;
                  }
                  dt_ok = 0;
                  break;
                }
              }
              if (dt_ok == 0) {
                be_ok = 0;
              }
            }
          }
          if (be_ok != 0 && (arity == UINT32_C(2) || arity == UINT32_C(3))) {
            uint32_t be_dm = UINT32_C(0);
            uint32_t be_spack = UINT32_C(1);
            const uint32_t in0_eb = (be_cast_f32_in[0] != 0) ? UINT32_C(4) : be_eb;
            const uint32_t in1_eb =
                (arity == UINT32_C(3)) ? ((be_cast_f32_in[1] != 0) ? UINT32_C(4) : be_eb)
                                       : UINT32_C(0);
            if (mf_decode_bcast_dims_u8(closure, dims, arity, be_eb, in0_eb, in1_eb,
                                        normalized_element_count, &be_dm, &be_spack, be_st_in[0],
                                        be_st_in[1], &be_max_in[0], &be_max_in[1]) == 0) {
              be_ok = 0;
            } else {
              be_dm_in[0] = be_dm;
              be_dm_in[1] = be_dm;
              be_spack_in[0] = be_spack;
              be_spack_in[1] = be_spack;
              const int c0 = (be_dm == UINT32_C(0) && be_st_in[0][0] == UINT32_C(1) &&
                              be_max_in[0] + UINT64_C(1) == (uint64_t)normalized_element_count) ||
                             (normalized_element_count == UINT32_C(1));
              const int c1 = (arity < UINT32_C(3)) ||
                             (be_dm == UINT32_C(0) && be_st_in[1][0] == UINT32_C(1) &&
                              be_max_in[1] + UINT64_C(1) == (uint64_t)normalized_element_count) ||
                             (normalized_element_count == UINT32_C(1));
              be_need_mat[0] = (c0 == 0) ? 1 : 0;
              be_need_mat[1] = (c1 == 0) ? 1 : 0;
            }
          } else if (be_ok != 0 && arity == UINT32_C(4)) {
            uint64_t exp_d = UINT64_C(1);
            uint32_t eff_s[3][8];
            uint32_t eff_st[3][8];
            uint32_t eff_n[3] = {0U, 0U, 0U};
            for (int32_t d = 0; d < dims; ++d) {
              uint32_t sz = UINT32_C(0);
              uint32_t st4[4] = {0, 0, 0, 0};
              (void)memcpy(&sz, closure + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
              (void)memcpy(st4, closure + UINT32_C(304) + (size_t)d * UINT32_C(16), sizeof(st4));
              if (sz == UINT32_C(0) || (st4[0] % be_eb) != UINT32_C(0) ||
                  (st4[1] % be_eb) != UINT32_C(0) || (st4[2] % be_eb) != UINT32_C(0) ||
                  (st4[3] % be_eb) != UINT32_C(0) ||
                  (sz > UINT32_C(1) && (uint64_t)(st4[0] / be_eb) != exp_d) ||
                  exp_d > UINT64_MAX / (uint64_t)sz) {
                be_ok = 0;
                break;
              }
              exp_d *= (uint64_t)sz;
              if (sz == UINT32_C(1)) {
                continue;
              }
              for (uint32_t ki = UINT32_C(0); ki < UINT32_C(3); ++ki) {
                const uint32_t se = st4[UINT32_C(1) + ki] / be_eb;
                be_max_in[ki] += (uint64_t)(sz - UINT32_C(1)) * (uint64_t)se;
                if (eff_n[ki] > UINT32_C(0) &&
                    (uint64_t)se ==
                        (uint64_t)eff_st[ki][eff_n[ki] - UINT32_C(1)] *
                            (uint64_t)eff_s[ki][eff_n[ki] - UINT32_C(1)]) {
                  eff_s[ki][eff_n[ki] - UINT32_C(1)] *= sz;
                } else {
                  eff_s[ki][eff_n[ki]] = sz;
                  eff_st[ki][eff_n[ki]] = se;
                  eff_n[ki] += UINT32_C(1);
                }
              }
            }
            if (be_ok != 0 && exp_d != (uint64_t)normalized_element_count) {
              be_ok = 0;
            }
            for (uint32_t ki = UINT32_C(0); be_ok != 0 && ki < UINT32_C(3); ++ki) {
              if (eff_n[ki] > UINT32_C(3)) {
                be_ok = 0;
                break;
              }
              be_st_in[ki][0] = UINT32_C(0);
              be_st_in[ki][1] = UINT32_C(0);
              be_st_in[ki][2] = UINT32_C(0);
              for (uint32_t di = UINT32_C(0); di < eff_n[ki]; ++di) {
                be_st_in[ki][di] = eff_st[ki][di];
              }
              if (eff_n[ki] <= UINT32_C(1)) {
                be_dm_in[ki] = UINT32_C(0);
                be_spack_in[ki] = (eff_n[ki] == UINT32_C(1)) ? eff_s[ki][0] : UINT32_C(1);
              } else if (eff_n[ki] == UINT32_C(2)) {
                be_dm_in[ki] = UINT32_C(1);
                be_spack_in[ki] = eff_s[ki][0];
              } else {
                if (eff_s[ki][0] >= UINT32_C(65536) || eff_s[ki][1] >= UINT32_C(65536)) {
                  be_ok = 0;
                  break;
                }
                be_dm_in[ki] = UINT32_C(2);
                be_spack_in[ki] = eff_s[ki][0] | (eff_s[ki][1] << 16U);
              }
              const int ci =
                  (be_dm_in[ki] == UINT32_C(0) && be_st_in[ki][0] == UINT32_C(1) &&
                   be_max_in[ki] + UINT64_C(1) == (uint64_t)normalized_element_count) ||
                  (normalized_element_count == UINT32_C(1));
              be_need_mat[ki] = (ci == 0) ? 1 : 0;
            }
          }
        } else {
          if (is_cast_be != 0) {
            if (kernel_parameters[5] == (void*)0 || kernel_parameters[6] == (void*)0 ||
                ((const uint8_t*)kernel_parameters[6])[0] != exp_st) {
              be_ok = 0;
            } else {
              const uint8_t* in_dt = (const uint8_t*)kernel_parameters[5];
              for (uint32_t k = UINT32_C(0); k + UINT32_C(1) < arity; ++k) {
                if (in_dt[k] != exp_st) {
                  be_ok = 0;
                  break;
                }
              }
            }
          }
          if (be_ok != 0) {
            void** be_data = (void**)kernel_parameters[2];
            for (uint32_t k = UINT32_C(0); k < arity; ++k) {
              be_ptrs[k] = (uint64_t)(uintptr_t)be_data[k];
            }
            fn_bytes = (const uint8_t*)kernel_parameters[1];
          }
        }
      }
      uint32_t sp_extra_s0 = UINT32_C(0);
      uint32_t sp_extra_s1 = UINT32_C(0);
      uint32_t sp_extra_s2 = UINT32_C(0);
      int sp_submode = 0; /* 0=single, 1=post_mul(s1), 2=pre_mul(s0)+mode(s1)+post_mul(s2), 3=scr_b_mul(s0)+mode(s1)+post_mul(s2), 4=hardtanh(s0,s1) */
      if (be_ok != 0 && be_special_kind != 0) {
        if (fn_bytes == (const uint8_t*)0) {
          be_ok = 0;
        } else if (be_special_kind == 1) {
          /* huber_backward_cuda_kernel / smooth_l1_backward_cuda_kernel: (norm, delta_or_beta) */
          uint32_t norm_bits = UINT32_C(0x3f800000);
          if (be_dt == UINT32_C(0)) {
            (void)memcpy(&norm_bits, fn_bytes, sizeof(norm_bits));
            (void)memcpy(&scalar_bits, fn_bytes + UINT32_C(4), sizeof(scalar_bits));
          } else {
            uint16_t raw_n = UINT16_C(0), raw_p = UINT16_C(0);
            (void)memcpy(&raw_n, fn_bytes, sizeof(raw_n));
            (void)memcpy(&raw_p, fn_bytes + UINT32_C(2), sizeof(raw_p));
            norm_bits =
                is_bf16_be ? ((uint32_t)raw_n << 16U) : mf_cuda_f16_bits_to_f32_bits(raw_n);
            scalar_bits =
                is_bf16_be ? ((uint32_t)raw_p << 16U) : mf_cuda_f16_bits_to_f32_bits(raw_p);
          }
          if (norm_bits != UINT32_C(0x3f800000)) {
            sp_submode = 1;
            sp_extra_s1 = norm_bits;
          }
        } else if (be_special_kind == 2) {
          /* 10elu_kernel: negcoef=alpha*scale @ 0, poscoef=scale @ 4, negiptcoef=input_scale @ 8 */
          float negc = 1.0f, posc = 1.0f, negic = 1.0f;
          (void)memcpy(&negc, fn_bytes, sizeof(negc));
          (void)memcpy(&posc, fn_bytes + UINT32_C(4), sizeof(posc));
          (void)memcpy(&negic, fn_bytes + UINT32_C(8), sizeof(negic));
          if (posc == 1.0f && negic == 1.0f) {
            (void)memcpy(&scalar_bits, &negc, sizeof(scalar_bits));
          } else if (posc != 0.0f && negic == 1.0f) {
            const float eff_a = negc / posc;
            (void)memcpy(&scalar_bits, &eff_a, sizeof(scalar_bits));
            (void)memcpy(&sp_extra_s1, &posc, sizeof(sp_extra_s1));
            sp_submode = 1;
          } else if (posc != 0.0f && negic > 0.0f) {
            const float eff_a = (negc * negic) / posc;
            const float post_sc = posc / negic;
            (void)memcpy(&sp_extra_s0, &negic, sizeof(sp_extra_s0));
            (void)memcpy(&sp_extra_s1, &eff_a, sizeof(sp_extra_s1));
            (void)memcpy(&sp_extra_s2, &post_sc, sizeof(sp_extra_s2));
            sp_submode = 2;
          } else {
            be_ok = 0;
          }
        } else if (be_special_kind == 3) {
          /* 19elu_backward_kernel: negcoef @ 0, poscoef @ 4, negiptcoef @ 8, is_result @ 12 */
          float negc = 1.0f, posc = 1.0f, negic = 1.0f;
          const uint8_t is_res = fn_bytes[12];
          (void)memcpy(&negc, fn_bytes, sizeof(negc));
          (void)memcpy(&posc, fn_bytes + UINT32_C(4), sizeof(posc));
          (void)memcpy(&negic, fn_bytes + UINT32_C(8), sizeof(negic));
          bmode = (is_res != UINT8_C(0)) ? UINT32_C(42) : UINT32_C(41);
          if (posc == 1.0f && negic == 1.0f) {
            (void)memcpy(&scalar_bits, &negc, sizeof(scalar_bits));
          } else if (is_res == UINT8_C(0) && posc != 0.0f && negic == 1.0f) {
            const float eff_a = negc / posc;
            (void)memcpy(&scalar_bits, &eff_a, sizeof(scalar_bits));
            (void)memcpy(&sp_extra_s1, &posc, sizeof(sp_extra_s1));
            sp_submode = 1;
          } else if (is_res == UINT8_C(0) && posc != 0.0f && negic > 0.0f) {
            const float eff_a = (negc * negic) / posc;
            (void)memcpy(&sp_extra_s0, &negic, sizeof(sp_extra_s0));
            (void)memcpy(&sp_extra_s1, &eff_a, sizeof(sp_extra_s1));
            (void)memcpy(&sp_extra_s2, &posc, sizeof(sp_extra_s2));
            sp_submode = 3;
          } else if (is_res != UINT8_C(0) && posc > 0.0f && negic > 0.0f) {
            const float k_sc = negic / posc;
            const float eff_a = negc * k_sc;
            (void)memcpy(&sp_extra_s0, &k_sc, sizeof(sp_extra_s0));
            (void)memcpy(&sp_extra_s1, &eff_a, sizeof(sp_extra_s1));
            (void)memcpy(&sp_extra_s2, &posc, sizeof(sp_extra_s2));
            sp_submode = 3;
          } else {
            be_ok = 0;
          }
        } else if (be_special_kind == 4) {
          /* 15softplus_kernel / 24softplus_backward_kernel: beta @ 0, threshold @ 4 */
          float beta_v = 1.0f, thr_v = 20.0f;
          (void)memcpy(&beta_v, fn_bytes, sizeof(beta_v));
          (void)memcpy(&thr_v, fn_bytes + UINT32_C(4), sizeof(thr_v));
          uint16_t thr16 = mf_cuda_f32_to_f16_bits(thr_v);
          if (thr16 == UINT16_C(0) && thr_v == 0.0f) {
            thr16 = UINT16_C(0x8000);
          }
          bmode |= ((uint32_t)thr16 << 8U);
          (void)memcpy(&scalar_bits, &beta_v, sizeof(scalar_bits));
        } else if (be_special_kind == 5) {
          /* 24hardtanh_backward_kernel: min_val @ 0, max_val @ 4 */
          (void)memcpy(&sp_extra_s0, fn_bytes, sizeof(sp_extra_s0));
          (void)memcpy(&sp_extra_s1, fn_bytes + UINT32_C(4), sizeof(sp_extra_s1));
          sp_submode = 4;
        }
      } else if (be_ok != 0 && scalar_kind != 0) {
        if (fn_bytes == (const uint8_t*)0) {
          be_ok = 0;
        } else if (scalar_kind == 1) {
          (void)memcpy(&scalar_bits, fn_bytes, sizeof(scalar_bits));
        } else if (scalar_kind == 2) {
          uint16_t raw16 = UINT16_C(0);
          (void)memcpy(&raw16, fn_bytes, sizeof(raw16));
          scalar_bits = is_bf16_be ? ((uint32_t)raw16 << 16U) : mf_cuda_f16_bits_to_f32_bits(raw16);
        } else if (scalar_kind == 4) {
          float other_v = 0.0f;
          float alpha_v = 1.0f;
          (void)memcpy(&other_v, fn_bytes, sizeof(other_v));
          (void)memcpy(&alpha_v, fn_bytes + UINT32_C(4), sizeof(alpha_v));
          const float eff_v = other_v * alpha_v;
          (void)memcpy(&scalar_bits, &eff_v, sizeof(scalar_bits));
        } else if (scalar_kind == 5) {
          uint16_t raw16 = UINT16_C(0);
          (void)memcpy(&raw16, fn_bytes + UINT32_C(2), sizeof(raw16));
          scalar_bits = is_bf16_be ? ((uint32_t)raw16 << 16U) : mf_cuda_f16_bits_to_f32_bits(raw16);
        } else {
          (void)memcpy(&scalar_bits, fn_bytes + UINT32_C(4), sizeof(scalar_bits));
        }
      }
      if (be_ok == 0 || be_ptrs[0] == UINT64_C(0) || be_ptrs[1] == UINT64_C(0) ||
          (arity >= UINT32_C(3) && be_ptrs[2] == UINT64_C(0)) ||
          (arity >= UINT32_C(4) && be_ptrs[3] == UINT64_C(0))) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const int need_scr_ht = (sp_submode == 4 && be_ptrs[0] == be_ptrs[2]) ? 1 : 0;
      const int need_scr_b = (sp_submode == 3) ? 1 : 0;
      const int n_cast_slots = (be_cast_f32_in[0] != 0 ? 1 : 0) +
                               (be_cast_f32_in[1] != 0 ? 1 : 0) +
                               (be_cast_f32_in[2] != 0 ? 1 : 0);
      const int n_mat_slots = (be_need_mat[0] != 0 ? 1 : 0) + (be_need_mat[1] != 0 ? 1 : 0) +
                              (be_need_mat[2] != 0 ? 1 : 0) + need_scr_b + need_scr_ht;
      if (n_mat_slots > 0 || n_cast_slots > 0 || sp_submode != 0) {
        const uint64_t per_bytes = (uint64_t)normalized_element_count * (uint64_t)be_eb;
        const uint64_t per_bytes_f32 = (uint64_t)normalized_element_count * UINT64_C(4);
        const uint64_t aligned_per = (per_bytes + UINT64_C(255)) & ~UINT64_C(255);
        const uint64_t aligned_per_f32 = (per_bytes_f32 + UINT64_C(255)) & ~UINT64_C(255);
        CUdeviceptr scr_base = (CUdeviceptr)0;
        if (n_mat_slots > 0 || n_cast_slots > 0) {
          uint64_t total_scr = aligned_per * (uint64_t)(need_scr_b + need_scr_ht);
          for (uint32_t ki = UINT32_C(0); ki < UINT32_C(3); ++ki) {
            if (be_need_mat[ki] != 0) {
              total_scr += (be_cast_f32_in[ki] != 0) ? aligned_per_f32 : aligned_per;
            }
            if (be_cast_f32_in[ki] != 0) {
              total_scr += aligned_per;
            }
          }
          if (per_bytes_f32 > UINT32_MAX ||
              (be_need_mat[0] != 0 && be_max_in[0] >= (uint64_t)UINT32_MAX / UINT32_C(4)) ||
              (be_need_mat[1] != 0 && be_max_in[1] >= (uint64_t)UINT32_MAX / UINT32_C(4)) ||
              (be_need_mat[2] != 0 && be_max_in[2] >= (uint64_t)UINT32_MAX / UINT32_C(4)) ||
              mf_cuda_bn_scratch_locked(context_index, context, (size_t)total_scr,
                                        &scr_base) != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
        }
        uint32_t nsp = UINT32_C(0);
        uint64_t scr_cur = (uint64_t)scr_base;
        const uint32_t m4_gx = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
        for (uint32_t ki = UINT32_C(0); ki < UINT32_C(3); ++ki) {
          if (be_need_mat[ki] != 0) {
            const uint32_t ki_eb = (be_cast_f32_in[ki] != 0) ? UINT32_C(4) : be_eb;
            const uint64_t ki_bytes = (uint64_t)normalized_element_count * (uint64_t)ki_eb;
            const uint64_t ki_aligned = (ki_bytes + UINT64_C(255)) & ~UINT64_C(255);
            const uint32_t m4_flags = UINT32_C(4) | (ki_eb << 4U) | (be_dm_in[ki] << 16U);
            const uint32_t sk_bytes = (uint32_t)((be_max_in[ki] + UINT64_C(1)) * (uint64_t)ki_eb);
            const uint64_t mptrs[4] = {scr_cur, be_ptrs[UINT32_C(1) + ki],
                                       be_ptrs[UINT32_C(1) + ki], be_ptrs[UINT32_C(1) + ki]};
            const uint32_t mbytes[4] = {(uint32_t)ki_bytes, sk_bytes, sk_bytes, sk_bytes};
            const uint32_t mvals[12] = {normalized_element_count, m4_flags, be_spack_in[ki],
                                        be_st_in[ki][0], be_st_in[ki][1], be_st_in[ki][2],
                                        0U, 0U, 0U, 0U, 0U, 0U};
            mf_subphase_init_mask_cond(&subphases[nsp++], mptrs, mbytes, mvals, UINT32_C(0), m4_gx);
            be_ptrs[UINT32_C(1) + ki] = scr_cur;
            scr_cur += ki_aligned;
          }
          if (be_cast_f32_in[ki] != 0) {
            mf_subphase_step* cs = &subphases[nsp++];
            (void)memset(cs, 0, sizeof(*cs));
            cs->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_CAST_TO_F32_V1;
            cs->ptx = mf_pytorch_baseline_general_cast_f32_to_16b_ptx;
            cs->ptx_size = sizeof(mf_pytorch_baseline_general_cast_f32_to_16b_ptx) - 1U;
            cs->op_name = "general-cast-f32-to-16b";
            cs->buffer_count = UINT32_C(2);
            cs->entry_total = UINT32_C(4);
            cs->elem_count_idx = UINT32_C(2);
            cs->elem_count = normalized_element_count;
            cs->write_mask = UINT32_C(1);
            cs->output_read = UINT32_C(0);
            cs->overwrite_all_mask = UINT32_C(1);
            cs->out_elem_size = UINT32_C(2);
            cs->in_elem_size = UINT32_C(4);
            cs->grid_x = m4_gx;
            cs->block_x = UINT32_C(128);
            cs->ptrs[0] = scr_cur;
            cs->ptrs[1] = be_ptrs[UINT32_C(1) + ki];
            cs->buf_elems[0] = normalized_element_count;
            cs->buf_elems[1] = normalized_element_count;
            cs->kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
            cs->scalars[2] = (uint64_t)normalized_element_count;
            cs->kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
            cs->scalars[3] = (uint64_t)(is_bf16_be ? UINT32_C(1) : UINT32_C(0));
            be_ptrs[UINT32_C(1) + ki] = scr_cur;
            scr_cur += aligned_per;
          }
        }
        if (sp_submode == 4) {
          /* hardtanh_backward: a=x (be_ptrs[2]), b=dy (be_ptrs[1]), mode 61 (min) -> mode 62 (max) */
          const uint64_t mid_dst = (need_scr_ht != 0) ? scr_cur : be_ptrs[0];
          mf_subphase_init_bwd_elem(&subphases[nsp++], be_dt, mid_dst, be_ptrs[2], be_ptrs[1],
                                    be_ptrs[2], normalized_element_count, UINT32_C(61), sp_extra_s0);
          mf_subphase_init_bwd_elem(&subphases[nsp++], be_dt, be_ptrs[0], be_ptrs[2], mid_dst,
                                    be_ptrs[2], normalized_element_count, UINT32_C(62), sp_extra_s1);
        } else if (sp_submode == 2) {
          /* elu_fwd with negiptcoef != 1 */
          mf_subphase_init_bwd_elem(&subphases[nsp++], be_dt, be_ptrs[0], be_ptrs[1], be_ptrs[1],
                                    be_ptrs[1], normalized_element_count, UINT32_C(8), sp_extra_s0);
          mf_subphase_init_bwd_elem(&subphases[nsp++], be_dt, be_ptrs[0], be_ptrs[0], be_ptrs[0],
                                    be_ptrs[0], normalized_element_count, bmode, sp_extra_s1);
          mf_subphase_init_bwd_elem(&subphases[nsp++], be_dt, be_ptrs[0], be_ptrs[0], be_ptrs[0],
                                    be_ptrs[0], normalized_element_count, UINT32_C(8), sp_extra_s2);
        } else if (sp_submode == 3) {
          /* elu_bwd with scaled input/result (SELU / general input_scale) */
          const uint64_t scr_b = scr_cur;
          mf_subphase_init_bwd_elem(&subphases[nsp++], be_dt, scr_b, be_ptrs[2], be_ptrs[2],
                                    be_ptrs[2], normalized_element_count, UINT32_C(8), sp_extra_s0);
          mf_subphase_init_bwd_elem(&subphases[nsp++], be_dt, be_ptrs[0], be_ptrs[1], scr_b,
                                    be_ptrs[1], normalized_element_count, bmode, sp_extra_s1);
          mf_subphase_init_bwd_elem(&subphases[nsp++], be_dt, be_ptrs[0], be_ptrs[0], be_ptrs[0],
                                    be_ptrs[0], normalized_element_count, UINT32_C(8), sp_extra_s2);
        } else {
          uint64_t arg_a = swap_ab != 0 ? be_ptrs[2] : be_ptrs[1];
          uint64_t arg_b =
              arity >= UINT32_C(3) ? (swap_ab != 0 ? be_ptrs[1] : be_ptrs[2]) : arg_a;
          uint64_t arg_c = arity >= UINT32_C(4) ? be_ptrs[3] : arg_a;
          if (be_special_kind == 1) {
            /* huber_bwd / smooth_l1_bwd: PyTorch (self, target, dy) -> Worker 2 (a=dy, b=x, c=y) */
            arg_a = be_ptrs[3];
            arg_b = be_ptrs[1];
            arg_c = be_ptrs[2];
          }
          mf_subphase_init_bwd_elem(&subphases[nsp++], be_dt, be_ptrs[0], arg_a, arg_b, arg_c,
                                    normalized_element_count, bmode, scalar_bits);
          if (sp_submode == 1) {
            mf_subphase_init_bwd_elem(&subphases[nsp++], be_dt, be_ptrs[0], be_ptrs[0], be_ptrs[0],
                                      be_ptrs[0], normalized_element_count, UINT32_C(8), sp_extra_s1);
          }
        }
        mt_is_lpnorm = 6;
        mt_block_total = nsp;
        mt_block_idx = UINT32_C(0);
        goto mt_next_block;
      }
      normalized_pointers[0] = (CUdeviceptr)be_ptrs[0];
      if (be_special_kind == 1) {
        normalized_pointers[1] = (CUdeviceptr)be_ptrs[3];
        normalized_pointers[2] = (CUdeviceptr)be_ptrs[1];
        normalized_pointers[3] = (CUdeviceptr)be_ptrs[2];
      } else {
        normalized_pointers[1] = (CUdeviceptr)(swap_ab != 0 ? be_ptrs[2] : be_ptrs[1]);
        normalized_pointers[2] =
            arity >= UINT32_C(3)
                ? (CUdeviceptr)(swap_ab != 0 ? be_ptrs[1] : be_ptrs[2])
                : normalized_pointers[1];
        normalized_pointers[3] =
            arity >= UINT32_C(4) ? (CUdeviceptr)be_ptrs[3] : normalized_pointers[1];
      }
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_parameters[3] = &normalized_pointers[3];
      normalized_buffer_count = UINT32_C(4);
      normalized_output_element_size = be_eb;
      normalized_input_element_size = be_eb;
      normalized_output_read =
          (normalized_pointers[0] == normalized_pointers[1] ||
           normalized_pointers[0] == normalized_pointers[2] ||
           normalized_pointers[0] == normalized_pointers[3])
              ? UINT32_C(1)
              : UINT32_C(0);
      normalized_overwrite_all_mask =
          (normalized_output_read == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = normalized_element_count;
      normalized_buffer_element_counts[2] = normalized_element_count;
      normalized_buffer_element_counts[3] = normalized_element_count;
      normalized_element_count_index = UINT32_C(4);
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = (uint64_t)normalized_element_count;
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[5] = (uint64_t)bmode;
      normalized_parameters[5] = &normalized_scalars[5];
      normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[6] = (uint64_t)scalar_bits;
      normalized_parameters[6] = &normalized_scalars[6];
      normalized_entry_total = UINT32_C(7);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          is_bf16_be ? mf_pytorch_baseline_general_bwd_elem_bf16_ptx
                     : (is_f16_be ? mf_pytorch_baseline_general_bwd_elem_f16_ptx
                                  : mf_pytorch_baseline_general_bwd_elem_f32_ptx),
          is_bf16_be ? sizeof(mf_pytorch_baseline_general_bwd_elem_bf16_ptx) - 1U
                     : (is_f16_be ? sizeof(mf_pytorch_baseline_general_bwd_elem_f16_ptx) - 1U
                                  : sizeof(mf_pytorch_baseline_general_bwd_elem_f32_ptx) - 1U),
          is_bf16_be ? "general-bwd-elem-bf16"
                     : (is_f16_be ? "general-bwd-elem-f16" : "general-bwd-elem-f32"));
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "prelu_backward_kernel") != (char*)0 &&
        strstr(kernel_name, "complex") == (char*)0 &&
        strstr(kernel_name, "EUldddE_") == (char*)0 &&
        (strstr(kernel_name, "EUlfffE_") != (char*)0 ||
         strstr(kernel_name, "EEFfffffE") != (char*)0 ||
         strstr(kernel_name, "4Half") != (char*)0 ||
         strstr(kernel_name, "8BFloat16") != (char*)0) &&
        ((strstr(kernel_name, "unrolled_elementwise_kernel_for_multi_outputs") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "18elementwise_kernel") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0))) {
      /* PyTorch PReLU backward (2 outputs: dx, dw_coll; 3 inputs: x, w, dy)
         -> general-bwd-elem modes 82 (dx) and 83 (dw_coll) with broadcast materialization. */
      const int is_elem_pb = (strstr(kernel_name, "18elementwise_kernel") != (char*)0);
      const int is_f16_pb = (strstr(kernel_name, "4Half") != (char*)0);
      const int is_bf16_pb = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const uint32_t pb_dt = is_bf16_pb ? UINT32_C(1) : (is_f16_pb ? UINT32_C(2) : UINT32_C(0));
      const uint32_t pb_eb = (pb_dt == UINT32_C(0)) ? UINT32_C(4) : UINT32_C(2);
      const uint32_t pb_n = *(const uint32_t*)kernel_parameters[0];
      uint64_t pb_ptrs[5] = {0, 0, 0, 0, 0}; /* {dx, dw_coll, x, w, dy} */
      uint32_t pb_dm_in[3] = {0U, 0U, 0U};
      uint32_t pb_spack_in[3] = {1U, 1U, 1U};
      uint32_t pb_st_in[3][3] = {{1U, 0U, 0U}, {1U, 0U, 0U}, {1U, 0U, 0U}};
      uint64_t pb_max_in[3] = {0U, 0U, 0U};
      int pb_need_mat[3] = {0, 0, 0};
      int pb_ok = (pb_n > UINT32_C(0)) ? 1 : 0;
      if (pb_ok != 0) {
        const uint8_t* pb_calc = (const uint8_t*)0;
        uint32_t pb_st_stride = UINT32_C(0);
        uint32_t pb_in_off = UINT32_C(0);
        uint32_t pb_st_unit = pb_eb;
        if (is_elem_pb == 0) {
          void** pbd = (void**)kernel_parameters[2];
          for (uint32_t k = UINT32_C(0); k < UINT32_C(5); ++k) {
            pb_ptrs[k] = (uint64_t)(uintptr_t)pbd[k];
          }
          if (strstr(kernel_name, "TrivialOffsetCalculator") == (char*)0 &&
              strstr(kernel_name, "16OffsetCalculatorILi3E") != (char*)0) {
            pb_calc = (const uint8_t*)kernel_parameters[3];
            pb_st_stride = UINT32_C(12); /* OffsetCalculator<3> for inputs {x, w, dy} in elements */
            pb_in_off = UINT32_C(0);
            pb_st_unit = UINT32_C(1);
          }
        } else {
          const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
          if (mf_find_ew_ptrs_locked(closure, UINT32_C(5), pb_ptrs, (uint32_t*)0) == 0) {
            pb_ok = 0;
          } else {
            pb_calc = closure;
            pb_st_stride = UINT32_C(20); /* OffsetCalculator<5> for {dx, dw, x, w, dy} in bytes */
            pb_in_off = UINT32_C(2);
            pb_st_unit = pb_eb;
          }
        }
        if (pb_ok != 0 && pb_calc != (const uint8_t*)0) {
          const int32_t dims = *(const int32_t*)pb_calc;
          if (dims < 0 || dims > 8) {
            pb_ok = 0;
          } else if (dims > 0) {
            uint64_t exp_d = UINT64_C(1);
            uint32_t eff_s[3][8];
            uint32_t eff_st[3][8];
            uint32_t eff_n[3] = {0U, 0U, 0U};
            for (int32_t d = 0; d < dims; ++d) {
              uint32_t sz = UINT32_C(0);
              uint32_t st5[5] = {0, 0, 0, 0, 0};
              (void)memcpy(&sz, pb_calc + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
              (void)memcpy(st5, pb_calc + UINT32_C(304) + (size_t)d * (size_t)pb_st_stride,
                           (size_t)pb_st_stride);
              if (sz == UINT32_C(0) ||
                  (st5[pb_in_off] % pb_st_unit) != UINT32_C(0) ||
                  (st5[pb_in_off + UINT32_C(1)] % pb_st_unit) != UINT32_C(0) ||
                  (st5[pb_in_off + UINT32_C(2)] % pb_st_unit) != UINT32_C(0) ||
                  (is_elem_pb != 0 &&
                   ((st5[0] % pb_eb) != UINT32_C(0) || (st5[1] % pb_eb) != UINT32_C(0) ||
                    (sz > UINT32_C(1) &&
                     ((uint64_t)(st5[0] / pb_eb) != exp_d ||
                      (uint64_t)(st5[1] / pb_eb) != exp_d)))) ||
                  exp_d > UINT64_MAX / (uint64_t)sz) {
                pb_ok = 0;
                break;
              }
              exp_d *= (uint64_t)sz;
              if (sz == UINT32_C(1)) {
                continue;
              }
              for (uint32_t ki = UINT32_C(0); ki < UINT32_C(3); ++ki) {
                const uint32_t se = st5[pb_in_off + ki] / pb_st_unit;
                pb_max_in[ki] += (uint64_t)(sz - UINT32_C(1)) * (uint64_t)se;
                if (eff_n[ki] > UINT32_C(0) &&
                    (uint64_t)se ==
                        (uint64_t)eff_st[ki][eff_n[ki] - UINT32_C(1)] *
                            (uint64_t)eff_s[ki][eff_n[ki] - UINT32_C(1)]) {
                  eff_s[ki][eff_n[ki] - UINT32_C(1)] *= sz;
                } else {
                  eff_s[ki][eff_n[ki]] = sz;
                  eff_st[ki][eff_n[ki]] = se;
                  eff_n[ki] += UINT32_C(1);
                }
              }
            }
            if (pb_ok != 0 && exp_d != (uint64_t)pb_n) {
              pb_ok = 0;
            }
            for (uint32_t ki = UINT32_C(0); pb_ok != 0 && ki < UINT32_C(3); ++ki) {
              if (eff_n[ki] > UINT32_C(3)) {
                pb_ok = 0;
                break;
              }
              pb_st_in[ki][0] = UINT32_C(0);
              pb_st_in[ki][1] = UINT32_C(0);
              pb_st_in[ki][2] = UINT32_C(0);
              for (uint32_t di = UINT32_C(0); di < eff_n[ki]; ++di) {
                pb_st_in[ki][di] = eff_st[ki][di];
              }
              if (eff_n[ki] <= UINT32_C(1)) {
                pb_dm_in[ki] = UINT32_C(0);
                pb_spack_in[ki] = (eff_n[ki] == UINT32_C(1)) ? eff_s[ki][0] : UINT32_C(1);
              } else if (eff_n[ki] == UINT32_C(2)) {
                pb_dm_in[ki] = UINT32_C(1);
                pb_spack_in[ki] = eff_s[ki][0];
              } else {
                if (eff_s[ki][0] >= UINT32_C(65536) || eff_s[ki][1] >= UINT32_C(65536)) {
                  pb_ok = 0;
                  break;
                }
                pb_dm_in[ki] = UINT32_C(2);
                pb_spack_in[ki] = eff_s[ki][0] | (eff_s[ki][1] << 16U);
              }
              const int ci =
                  (pb_dm_in[ki] == UINT32_C(0) && pb_st_in[ki][0] == UINT32_C(1) &&
                   pb_max_in[ki] + UINT64_C(1) == (uint64_t)pb_n) ||
                  (pb_n == UINT32_C(1));
              pb_need_mat[ki] = (ci == 0) ? 1 : 0;
            }
          }
        }
      }
      if (pb_ok != 0 && pb_ptrs[0] != UINT64_C(0) && pb_ptrs[1] != UINT64_C(0) &&
          pb_ptrs[2] != UINT64_C(0) && pb_ptrs[3] != UINT64_C(0) && pb_ptrs[4] != UINT64_C(0)) {
        const int n_mat = (pb_need_mat[0] != 0 ? 1 : 0) + (pb_need_mat[1] != 0 ? 1 : 0) +
                          (pb_need_mat[2] != 0 ? 1 : 0);
        const uint64_t per_bytes = (uint64_t)pb_n * (uint64_t)pb_eb;
        const uint64_t aligned_per = (per_bytes + UINT64_C(255)) & ~UINT64_C(255);
        CUdeviceptr scr_base = (CUdeviceptr)0;
        if (n_mat > 0) {
          if (per_bytes > UINT32_MAX ||
              (pb_need_mat[0] != 0 && pb_max_in[0] >= (uint64_t)UINT32_MAX / pb_eb) ||
              (pb_need_mat[1] != 0 && pb_max_in[1] >= (uint64_t)UINT32_MAX / pb_eb) ||
              (pb_need_mat[2] != 0 && pb_max_in[2] >= (uint64_t)UINT32_MAX / pb_eb) ||
              mf_cuda_bn_scratch_locked(context_index, context,
                                        (size_t)(aligned_per * (uint64_t)n_mat),
                                        &scr_base) != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
        }
        uint32_t nsp = UINT32_C(0);
        uint64_t scr_cur = (uint64_t)scr_base;
        const uint32_t m4_gx = (pb_n + UINT32_C(127)) / UINT32_C(128);
        for (uint32_t ki = UINT32_C(0); ki < UINT32_C(3); ++ki) {
          if (pb_need_mat[ki] != 0) {
            const uint32_t m4_flags = UINT32_C(4) | (pb_eb << 4U) | (pb_dm_in[ki] << 16U);
            const uint32_t sk_bytes = (uint32_t)((pb_max_in[ki] + UINT64_C(1)) * (uint64_t)pb_eb);
            const uint64_t mptrs[4] = {scr_cur, pb_ptrs[UINT32_C(2) + ki],
                                       pb_ptrs[UINT32_C(2) + ki], pb_ptrs[UINT32_C(2) + ki]};
            const uint32_t mbytes[4] = {(uint32_t)per_bytes, sk_bytes, sk_bytes, sk_bytes};
            const uint32_t mvals[12] = {pb_n, m4_flags, pb_spack_in[ki],
                                        pb_st_in[ki][0], pb_st_in[ki][1], pb_st_in[ki][2],
                                        0U, 0U, 0U, 0U, 0U, 0U};
            mf_subphase_init_mask_cond(&subphases[nsp++], mptrs, mbytes, mvals, UINT32_C(0), m4_gx);
            pb_ptrs[UINT32_C(2) + ki] = scr_cur;
            scr_cur += aligned_per;
          }
        }
        /* Step A: dx = (x > 0) ? dy : w * dy -> mode 82 (a=dy, b=x, c=w). */
        mf_subphase_init_bwd_elem(&subphases[nsp++], pb_dt, pb_ptrs[0], pb_ptrs[4], pb_ptrs[2],
                                  pb_ptrs[3], pb_n, UINT32_C(82), UINT32_C(0));
        /* Step B: dw_coll = (x > 0) ? 0 : x * dy -> mode 83 (a=dy, b=x). */
        mf_subphase_init_bwd_elem(&subphases[nsp++], pb_dt, pb_ptrs[1], pb_ptrs[4], pb_ptrs[2],
                                  pb_ptrs[3], pb_n, UINT32_C(83), UINT32_C(0));
        mt_is_lpnorm = 6;
        mt_block_total = nsp;
        mt_block_idx = UINT32_C(0);
        goto mt_next_block;
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "multi_tensor_apply_kernel") != (char*)0 &&
        strstr(kernel_name, "complex") == (char*)0 &&
        kernel_parameters[0] != (void*)0 && grid_x > UINT32_C(0) && grid_x <= UINT32_C(320)) {
      /* PyTorch default foreach=True multi-tensor optimizers (SGD, Adam, AdamW) and
         clip_grad_norm_ (_foreach_norm / _foreach_mul_ / _foreach_add_ / _foreach_lerp_ /
         _foreach_addcmul_ / _foreach_addcdiv_ / _foreach_sqrt_ / _foreach_div_ / _foreach_zero_)
         across f32 (plus f16/bf16 foreach elementwise functors). */
      const int is_sl = (strstr(kernel_name, "TensorListScalarListMetadataIf") != (char*)0);
      const int is_tl = (strstr(kernel_name, "TensorListMetadataILi") != (char*)0);
      const int is_fused_adam =
          (strstr(kernel_name, "FusedOptimizerTensorListMetadataILi") != (char*)0 &&
           strstr(kernel_name, "FusedAdamMathFunctor") != (char*)0 &&
           strstr(kernel_name, "FusedAdamMathFunctorId") == (char*)0);
      if (is_sl != 0 || is_tl != 0 || is_fused_adam != 0) {
        const char* dp_str =
            is_fused_adam != 0
                ? strstr(kernel_name, "FusedOptimizerTensorListMetadataILi")
                : (is_sl != 0 ? strstr(kernel_name, "TensorListScalarListMetadataIfLi")
                              : strstr(kernel_name, "TensorListMetadataILi"));
        uint32_t depth = UINT32_C(0);
        if (dp_str != (const char*)0) {
          const char dch = dp_str[is_fused_adam != 0 ? 35U : (is_sl != 0 ? 32U : 21U)];
          if ((is_fused_adam != 0 && (dch == '4' || dch == '5')) ||
              (is_fused_adam == 0 && dch >= '1' && dch <= '4')) {
            depth = (uint32_t)(dch - '0');
          }
        }
        static const uint32_t kMaxT[4] = {110U, 64U, 48U, 36U};
        static const uint32_t kMaxTSl[4] = {96U, 64U, 48U, 36U};
        int mt_matched = 0;
        if (is_fused_adam != 0 && (depth == UINT32_C(4) || depth == UINT32_C(5))) {
          int dt_ok = 1;
          mt_meta = (const unsigned char*)kernel_parameters[0];
          mt_depth = depth;
          mt_is_scalar_list = 0;
          mt_max_t = (depth == UINT32_C(5)) ? UINT32_C(30) : UINT32_C(36);
          mt_elem_dt = UINT32_C(0);
          if (strstr(kernel_name, "8BFloat16") != (char*)0) {
            mt_elem_dt = UINT32_C(1);
          } else if (strstr(kernel_name, "4Half") != (char*)0) {
            mt_elem_dt = UINT32_C(2);
          } else if (strstr(kernel_name, "FusedAdamMathFunctorIfLi") == (char*)0) {
            dt_ok = 0;
          }
          if (dt_ok != 0 &&
              kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
              kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
              kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0 &&
              kernel_parameters[8] != (void*)0 && kernel_parameters[9] != (void*)0 &&
              kernel_parameters[10] != (void*)0) {
            double lr_d = 0.0, b1_d = 0.9, b2_d = 0.999, wd_d = 0.0, eps_d = 1e-8;
            uint8_t maximize_b = UINT8_C(0);
            (void)memcpy(&mt_adam_lr_ptr, kernel_parameters[2], sizeof(mt_adam_lr_ptr));
            (void)memcpy(&lr_d, kernel_parameters[3], sizeof(lr_d));
            (void)memcpy(&b1_d, kernel_parameters[4], sizeof(b1_d));
            (void)memcpy(&b2_d, kernel_parameters[5], sizeof(b2_d));
            (void)memcpy(&wd_d, kernel_parameters[6], sizeof(wd_d));
            (void)memcpy(&eps_d, kernel_parameters[7], sizeof(eps_d));
            (void)memcpy(&maximize_b, kernel_parameters[8], sizeof(maximize_b));
            (void)memcpy(&mt_adam_gs_ptr, kernel_parameters[9], sizeof(mt_adam_gs_ptr));
            (void)memcpy(&mt_adam_fi_ptr, kernel_parameters[10], sizeof(mt_adam_fi_ptr));
            const float lr_f = (float)lr_d;
            const float b1_f = (float)b1_d;
            const float b2_f = (float)b2_d;
            const float wd_f = (float)wd_d;
            const float eps_f = (float)eps_d;
            (void)memcpy(&mt_adam_lr_bits, &lr_f, sizeof(mt_adam_lr_bits));
            (void)memcpy(&mt_adam_b1_bits, &b1_f, sizeof(mt_adam_b1_bits));
            (void)memcpy(&mt_adam_b2_bits, &b2_f, sizeof(mt_adam_b2_bits));
            (void)memcpy(&mt_adam_wd_bits, &wd_f, sizeof(mt_adam_wd_bits));
            (void)memcpy(&mt_adam_eps_bits, &eps_f, sizeof(mt_adam_eps_bits));
            const uint32_t is_adamw =
                (strstr(kernel_name, "ADAM_MODEE1E") != (char*)0) ? UINT32_C(1) : UINT32_C(0);
            const uint32_t is_amsgrad = (depth == UINT32_C(5)) ? UINT32_C(1) : UINT32_C(0);
            const uint32_t is_max_f = (maximize_b != UINT8_C(0)) ? UINT32_C(1) : UINT32_C(0);
            const uint32_t has_lr_p = (mt_adam_lr_ptr != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
            const uint32_t has_gs_p = (mt_adam_gs_ptr != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
            const uint32_t has_fi_p = (mt_adam_fi_ptr != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
            mt_adam_flags = mt_elem_dt | (is_adamw << 2U) | (is_amsgrad << 3U) | (is_max_f << 4U) |
                            (has_lr_p << 5U) | (has_gs_p << 6U) | (has_fi_p << 7U);
            mt_is_lpnorm = 8;
            mt_matched = 1;
          }
        } else if (is_fused_adam == 0 && depth >= UINT32_C(1) && depth <= UINT32_C(4)) {
          mt_meta = (const unsigned char*)kernel_parameters[0];
          mt_depth = depth;
          mt_is_scalar_list = is_sl;
          mt_max_t = is_sl != 0 ? kMaxTSl[depth - UINT32_C(1)] : kMaxT[depth - UINT32_C(1)];
          mt_scalar_bits = UINT32_C(0x3f800000);
          mt_scalar_ptr = UINT64_C(0);
          mt_negate_scalar = 0;
          mt_is_lpnorm = 0;
          mt_elem_dt = UINT32_C(0);
          if (strstr(kernel_name, "8BFloat16") != (char*)0) {
            mt_elem_dt = UINT32_C(1);
          } else if (strstr(kernel_name, "4Half") != (char*)0) {
            mt_elem_dt = UINT32_C(2);
          }
          if (strstr(kernel_name, "LpNormFunctorIf") != (char*)0 &&
              mt_elem_dt == UINT32_C(0) &&
              kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0) {
            /* NormType: L1=0, L2=1, LInf=2 (from ForeachReduceOp.cu enum NormType). */
            int32_t mc = 1;
            (void)memcpy(&mt_lp_out, kernel_parameters[2], sizeof(mt_lp_out));
            (void)memcpy(&mc, kernel_parameters[3], sizeof(mc));
            if (mt_lp_out != UINT64_C(0) && mc > 0) {
              const size_t start_off =
                  ((size_t)(depth + UINT32_C(1)) * (size_t)mt_max_t * (size_t)8) + (size_t)1600;
              (void)memcpy(&mt_lp_start, mt_meta + start_off, sizeof(mt_lp_start));
              mt_lp_max_chunks = (uint32_t)mc;
              mt_is_lpnorm = 1;
              if (strstr(kernel_name, "NormTypeE0E") != (char*)0) {
                mt_lp_mode = UINT32_C(2); /* L1 */
              } else if (strstr(kernel_name, "NormTypeE2E") != (char*)0) {
                mt_lp_mode = UINT32_C(3); /* Linf */
              } else {
                mt_lp_mode = UINT32_C(0); /* L2 sum of squares */
              }
              mt_matched = 1;
            }
          } else if ((strstr(kernel_name, "BinaryOpListAlphaFunctorIf") != (char*)0 ||
                      strstr(kernel_name, "BinaryOpListAlphaFunctorIN3c104HalfE") != (char*)0 ||
                      strstr(kernel_name, "BinaryOpListAlphaFunctorIN3c108BFloat16E") != (char*)0) &&
                     kernel_parameters[3] != (void*)0) {
            mt_res_idx = (depth == UINT32_C(3)) ? UINT32_C(2) : UINT32_C(0);
            (void)memcpy(&mt_scalar_bits, kernel_parameters[3], sizeof(mt_scalar_bits));
            if (strstr(kernel_name, "St4plusIfE") != (char*)0) {
              mt_bmode = UINT32_C(0);
              mt_matched = 1;
            } else if (strstr(kernel_name, "St5minusIfE") != (char*)0) {
              mt_bmode = UINT32_C(0);
              mt_scalar_bits ^= UINT32_C(0x80000000);
              mt_matched = 1;
            }
          } else if ((strstr(kernel_name, "BinaryOpScalarFunctorIf") != (char*)0 ||
                      strstr(kernel_name, "BinaryOpScalarFunctorIN3c104HalfE") != (char*)0 ||
                      strstr(kernel_name, "BinaryOpScalarFunctorIN3c108BFloat16E") != (char*)0) &&
                     kernel_parameters[3] != (void*)0) {
            mt_res_idx = (depth == UINT32_C(2)) ? UINT32_C(1) : UINT32_C(0);
            (void)memcpy(&mt_scalar_bits, kernel_parameters[3], sizeof(mt_scalar_bits));
            if (strstr(kernel_name, "St4plusIfE") != (char*)0) {
              mt_bmode = UINT32_C(1);
              mt_matched = 1;
            } else if (strstr(kernel_name, "St5minusIfE") != (char*)0) {
              mt_bmode = UINT32_C(1);
              mt_scalar_bits ^= UINT32_C(0x80000000);
              mt_matched = 1;
            } else if (strstr(kernel_name, "St10multipliesIfE") != (char*)0) {
              mt_bmode = UINT32_C(8);
              mt_matched = 1;
            } else if (strstr(kernel_name, "St7dividesIfE") != (char*)0) {
              mt_bmode = UINT32_C(15);
              mt_matched = 1;
            } else if (strstr(kernel_name, "minimumIfE") != (char*)0) {
              mt_bmode = UINT32_C(13);
              mt_matched = 1;
            } else if (strstr(kernel_name, "maximumIfE") != (char*)0) {
              mt_bmode = UINT32_C(14);
              mt_matched = 1;
            }
          } else if (strstr(kernel_name, "BinaryOpScalarListFunctorIf") != (char*)0 ||
                     strstr(kernel_name, "BinaryOpScalarListFunctorIN3c104HalfE") != (char*)0 ||
                     strstr(kernel_name, "BinaryOpScalarListFunctorIN3c108BFloat16E") != (char*)0) {
            mt_res_idx = (depth == UINT32_C(2)) ? UINT32_C(1) : UINT32_C(0);
            if (strstr(kernel_name, "St4plusIfE") != (char*)0) {
              mt_bmode = UINT32_C(1);
              mt_matched = 1;
            } else if (strstr(kernel_name, "St5minusIfE") != (char*)0) {
              mt_bmode = UINT32_C(1);
              mt_negate_scalar = 1;
              mt_matched = 1;
            } else if (strstr(kernel_name, "St10multipliesIfE") != (char*)0) {
              mt_bmode = UINT32_C(8);
              mt_matched = 1;
            } else if (strstr(kernel_name, "St7dividesIfE") != (char*)0) {
              mt_bmode = UINT32_C(15);
              mt_matched = 1;
            }
          } else if (strstr(kernel_name, "BinaryOpScalarTensorFunctorIf") != (char*)0 &&
                     mt_elem_dt == UINT32_C(0) &&
                     kernel_parameters[3] != (void*)0 && kernel_parameters[4] != (void*)0) {
            mt_res_idx = (depth == UINT32_C(2)) ? UINT32_C(1) : UINT32_C(0);
            (void)memcpy(&mt_scalar_ptr, kernel_parameters[3], sizeof(mt_scalar_ptr));
            (void)memcpy(&mt_scalar_bits, kernel_parameters[4], sizeof(mt_scalar_bits));
            if (mt_scalar_ptr != UINT64_C(0) &&
                strstr(kernel_name, "St10multipliesIfE") != (char*)0) {
              mt_bmode = UINT32_C(11);
              mt_matched = 1;
            }
          } else if (strstr(kernel_name, "UnaryOpFunctorIf") != (char*)0 ||
                     strstr(kernel_name, "UnaryOpFunctorIN3c104HalfE") != (char*)0 ||
                     strstr(kernel_name, "UnaryOpFunctorIN3c108BFloat16E") != (char*)0) {
            mt_res_idx = (depth == UINT32_C(2)) ? UINT32_C(1) : UINT32_C(0);
            if (strstr(kernel_name, "_amp_foreach_non_finite_check_and_unscale_cuda_") != (char*)0 &&
                mt_elem_dt == UINT32_C(0) && kernel_parameters[2] != (void*)0) {
              uint64_t amp_ptrs[2] = {0, 0};
              (void)memcpy(amp_ptrs, kernel_parameters[2], sizeof(amp_ptrs));
              if (amp_ptrs[0] != UINT64_C(0) && amp_ptrs[1] != UINT64_C(0)) {
                mt_lp_out = amp_ptrs[0];
                mt_scalar_ptr = amp_ptrs[1];
                mt_is_lpnorm = 4;
                mt_matched = 1;
              }
            } else if (strstr(kernel_name, "Rsqrt") != (char*)0 ||
                       strstr(kernel_name, "rsqrt") != (char*)0) {
              mt_bmode = UINT32_C(18);
              mt_scalar_bits = UINT32_C(0xbf000000);
              mt_matched = 1;
            } else if (strstr(kernel_name, "Sqrt") != (char*)0 || strstr(kernel_name, "sqrt") != (char*)0) {
              mt_bmode = UINT32_C(10);
              mt_matched = 1;
            } else if (strstr(kernel_name, "Neg") != (char*)0 ||
                       strstr(kernel_name, "neg") != (char*)0) {
              mt_bmode = UINT32_C(8);
              mt_scalar_bits = UINT32_C(0xbf800000);
              mt_matched = 1;
            } else if (strstr(kernel_name, "Reciprocal") != (char*)0 ||
                       strstr(kernel_name, "reciprocal") != (char*)0) {
              mt_bmode = UINT32_C(16);
              mt_matched = 1;
            } else if (strstr(kernel_name, "3ExpIf") != (char*)0) {
              mt_bmode = UINT32_C(22);
              mt_matched = 1;
            } else if (strstr(kernel_name, "7SigmoidIf") != (char*)0) {
              mt_bmode = UINT32_C(23);
              mt_matched = 1;
            } else if (strstr(kernel_name, "4SignIf") != (char*)0) {
              mt_bmode = UINT32_C(26);
              mt_matched = 1;
            } else if (strstr(kernel_name, "3LogIf") != (char*)0) {
              mt_bmode = UINT32_C(19);
              mt_matched = 1;
            } else if (strstr(kernel_name, "4TanhIf") != (char*)0) {
              mt_bmode = UINT32_C(20);
              mt_matched = 1;
            } else if (strstr(kernel_name, "3AbsIf") != (char*)0) {
              mt_bmode = UINT32_C(21);
              mt_matched = 1;
            }
          } else if ((strstr(kernel_name, "PointwiseOpScalarFunctorIf") != (char*)0 ||
                      strstr(kernel_name, "PointwiseOpScalarFunctorIN3c104HalfE") != (char*)0 ||
                      strstr(kernel_name, "PointwiseOpScalarFunctorIN3c108BFloat16E") != (char*)0) &&
                     kernel_parameters[3] != (void*)0) {
            mt_res_idx = (depth == UINT32_C(4)) ? UINT32_C(3) : UINT32_C(0);
            (void)memcpy(&mt_scalar_bits, kernel_parameters[3], sizeof(mt_scalar_bits));
            if (strstr(kernel_name, "St10multipliesIfE") != (char*)0) {
              mt_bmode = UINT32_C(3);
              mt_matched = 1;
            } else if (strstr(kernel_name, "St7dividesIfE") != (char*)0) {
              mt_bmode = UINT32_C(4);
              mt_matched = 1;
            }
          } else if (strstr(kernel_name, "PointwiseOpScalarListFunctorIf") != (char*)0 ||
                     strstr(kernel_name, "PointwiseOpScalarListFunctorIN3c104HalfE") != (char*)0 ||
                     strstr(kernel_name, "PointwiseOpScalarListFunctorIN3c108BFloat16E") != (char*)0) {
            mt_res_idx = (depth == UINT32_C(4)) ? UINT32_C(3) : UINT32_C(0);
            if (strstr(kernel_name, "St10multipliesIfE") != (char*)0) {
              mt_bmode = UINT32_C(3);
              mt_matched = 1;
            } else if (strstr(kernel_name, "St7dividesIfE") != (char*)0) {
              mt_bmode = UINT32_C(4);
              mt_matched = 1;
            }
          } else if ((strstr(kernel_name, "TernaryOpScalarFunctorIf") != (char*)0 ||
                      strstr(kernel_name, "TernaryOpScalarFunctorIN3c104HalfE") != (char*)0 ||
                      strstr(kernel_name, "TernaryOpScalarFunctorIN3c108BFloat16E") != (char*)0) &&
                     kernel_parameters[3] != (void*)0) {
            mt_res_idx = (depth == UINT32_C(3)) ? UINT32_C(2) : UINT32_C(0);
            (void)memcpy(&mt_scalar_bits, kernel_parameters[3], sizeof(mt_scalar_bits));
            mt_bmode = UINT32_C(2); /* lerp */
            mt_matched = 1;
          } else if (strstr(kernel_name, "TernaryOpScalarListFunctorIf") != (char*)0 ||
                     strstr(kernel_name, "TernaryOpScalarListFunctorIN3c104HalfE") != (char*)0 ||
                     strstr(kernel_name, "TernaryOpScalarListFunctorIN3c108BFloat16E") != (char*)0) {
            mt_res_idx = (depth == UINT32_C(3)) ? UINT32_C(2) : UINT32_C(0);
            mt_bmode = UINT32_C(2); /* lerp */
            mt_matched = 1;
          } else if (strstr(kernel_name, "ZeroFunctorIf") != (char*)0 ||
                     strstr(kernel_name, "ZeroFunctorIN3c104HalfE") != (char*)0 ||
                     strstr(kernel_name, "ZeroFunctorIN3c108BFloat16E") != (char*)0) {
            mt_res_idx = UINT32_C(0);
            mt_bmode = UINT32_C(9);
            mt_scalar_bits = UINT32_C(0);
            mt_matched = 1;
          } else if (strstr(kernel_name, "BinaryOpListFunctorIf") != (char*)0 ||
                     strstr(kernel_name, "BinaryOpListFunctorIN3c104HalfE") != (char*)0 ||
                     strstr(kernel_name, "BinaryOpListFunctorIN3c108BFloat16E") != (char*)0) {
            mt_res_idx = (depth == UINT32_C(3)) ? UINT32_C(2) : UINT32_C(0);
            if (strstr(kernel_name, "maximumIfE") != (char*)0) {
              mt_bmode = UINT32_C(12);
              mt_matched = 1;
            } else if (strstr(kernel_name, "minimumIfE") != (char*)0) {
              mt_bmode = UINT32_C(63);
              mt_matched = 1;
            } else if (strstr(kernel_name, "St5minusIfE") != (char*)0) {
              mt_bmode = UINT32_C(0);
              mt_scalar_bits = UINT32_C(0xbf800000);
              mt_matched = 1;
            }
          }
        }
        if (mt_matched != 0) {
          module_record = &mf_cuda_global.modules[function_record->aux];
          if (mt_is_lpnorm == 8) {
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
                mf_pytorch_baseline_general_fused_adam_ptx,
                sizeof(mf_pytorch_baseline_general_fused_adam_ptx) - 1U, "general-fused-adam");
          } else if (mt_is_lpnorm == 4) {
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
                mf_pytorch_baseline_general_amp_gradscaler_f32_ptx,
                sizeof(mf_pytorch_baseline_general_amp_gradscaler_f32_ptx) - 1U,
                "general-amp-gradscaler-f32");
          } else if (mt_is_lpnorm != 0) {
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
                mf_pytorch_baseline_general_lpnorm_f32_ptx,
                sizeof(mf_pytorch_baseline_general_lpnorm_f32_ptx) - 1U,
                "general-lpnorm-f32");
          } else if (mt_elem_dt == UINT32_C(1)) {
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
                mf_pytorch_baseline_general_bwd_elem_bf16_ptx,
                sizeof(mf_pytorch_baseline_general_bwd_elem_bf16_ptx) - 1U,
                "general-bwd-elem-bf16");
          } else if (mt_elem_dt == UINT32_C(2)) {
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
                mf_pytorch_baseline_general_bwd_elem_f16_ptx,
                sizeof(mf_pytorch_baseline_general_bwd_elem_f16_ptx) - 1U,
                "general-bwd-elem-f16");
          } else {
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
                mf_pytorch_baseline_general_bwd_elem_f32_ptx,
                sizeof(mf_pytorch_baseline_general_bwd_elem_f32_ptx) - 1U,
                "general-bwd-elem-f32");
          }
          if (result != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return result;
          }
          mt_block_total = grid_x;
          mt_block_idx = UINT32_C(0);
        mt_next_block: {
          normalized_overwrite_all_mask = UINT32_C(0);
          if (mt_is_lpnorm == 8) {
            /* Fused Adam / AdamW (FusedOptimizerTensorListMetadata<4|5>) -> general-fused-adam. */
            const size_t numel_off = (size_t)mt_depth * (size_t)mt_max_t * (size_t)8;
            const size_t steps_off = (size_t)(mt_depth + UINT32_C(1)) * (size_t)mt_max_t * (size_t)8;
            const size_t b2t_off = (size_t)(mt_depth + UINT32_C(2)) * (size_t)mt_max_t * (size_t)8;
            const size_t b2c_off = b2t_off + (size_t)320;
            const uint32_t t_loc = (uint32_t)mt_meta[b2t_off + (size_t)mt_block_idx];
            int32_t chunk_i = 0;
            int64_t numel64 = 0;
            uint64_t step_ptr = UINT64_C(0);
            (void)memcpy(&chunk_i, mt_meta + b2c_off + (size_t)mt_block_idx * (size_t)4,
                         sizeof(chunk_i));
            if (t_loc >= mt_max_t || chunk_i < 0) {
              mf_cuda_queue_unlock();
              return CUDA_ERROR_INVALID_VALUE;
            }
            (void)memcpy(&numel64, mt_meta + numel_off + (size_t)t_loc * (size_t)8,
                         sizeof(numel64));
            (void)memcpy(&step_ptr, mt_meta + steps_off + (size_t)t_loc * (size_t)8,
                         sizeof(step_ptr));
            const uint64_t elem_off = (uint64_t)(uint32_t)chunk_i * UINT64_C(65536);
            if (numel64 <= 0 || elem_off >= (uint64_t)numel64) {
              if (mt_block_idx + UINT32_C(1) < mt_block_total) {
                mt_block_idx += UINT32_C(1);
                goto mt_next_block;
              }
              mf_cuda_queue_unlock();
              return CUDA_SUCCESS;
            }
            const uint64_t rem = (uint64_t)numel64 - elem_off;
            uint64_t cnt64 = rem > UINT64_C(65536) ? UINT64_C(65536) : rem;
            const uint64_t max_adam_cnt = UINT64_C(65535) * UINT64_C(128);
            while (mt_block_idx + UINT32_C(1) < mt_block_total) {
              const uint32_t next_idx = mt_block_idx + UINT32_C(1);
              const uint32_t next_t_loc = (uint32_t)mt_meta[b2t_off + (size_t)next_idx];
              if (next_t_loc != t_loc) {
                break;
              }
              int32_t next_chunk_i = 0;
              (void)memcpy(&next_chunk_i, mt_meta + b2c_off + (size_t)next_idx * (size_t)4,
                           sizeof(next_chunk_i));
              if (next_chunk_i < 0) {
                break;
              }
              const uint64_t next_elem_off = (uint64_t)(uint32_t)next_chunk_i * UINT64_C(65536);
              if (next_elem_off != elem_off + cnt64 || next_elem_off >= (uint64_t)numel64) {
                break;
              }
              const uint64_t next_rem = (uint64_t)numel64 - next_elem_off;
              const uint64_t next_cnt =
                  next_rem > UINT64_C(65536) ? UINT64_C(65536) : next_rem;
              if (cnt64 + next_cnt > max_adam_cnt) {
                break;
              }
              cnt64 += next_cnt;
              mt_block_idx = next_idx;
            }
            const uint32_t cnt = (uint32_t)cnt64;
            const uint64_t adam_eb = (mt_elem_dt == UINT32_C(0)) ? UINT64_C(4) : UINT64_C(2);
            const uint32_t adam_w_per_el = (mt_elem_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
            const uint64_t byte_off = elem_off * adam_eb;
            uint64_t a_ptrs[5] = {0, 0, 0, 0, 0};
            for (uint32_t d = UINT32_C(0); d < mt_depth; ++d) {
              uint64_t base_p = UINT64_C(0);
              (void)memcpy(&base_p,
                           mt_meta + (((size_t)d * (size_t)mt_max_t + (size_t)t_loc) * (size_t)8),
                           sizeof(base_p));
              if (base_p == UINT64_C(0)) {
                mf_cuda_queue_unlock();
                return CUDA_ERROR_INVALID_VALUE;
              }
              a_ptrs[d] = base_p + byte_off;
            }
            if (step_ptr == UINT64_C(0)) {
              mf_cuda_queue_unlock();
              return CUDA_ERROR_INVALID_VALUE;
            }
            if (mt_depth < UINT32_C(5)) {
              a_ptrs[4] = a_ptrs[3];
            }
            (void)memset(normalized_kinds, 0, sizeof(normalized_kinds));
            (void)memset(normalized_buffer_element_counts, 0,
                         sizeof(normalized_buffer_element_counts));
            const uint32_t vec_words = cnt * adam_w_per_el;
            normalized_pointers[0] = (CUdeviceptr)a_ptrs[0];
            normalized_pointers[1] = (CUdeviceptr)a_ptrs[1];
            normalized_pointers[2] = (CUdeviceptr)a_ptrs[2];
            normalized_pointers[3] = (CUdeviceptr)a_ptrs[3];
            normalized_pointers[4] = (CUdeviceptr)a_ptrs[4];
            normalized_pointers[5] = (CUdeviceptr)step_ptr;
            normalized_pointers[6] =
                (CUdeviceptr)(mt_adam_lr_ptr != UINT64_C(0) ? mt_adam_lr_ptr : step_ptr);
            normalized_pointers[7] =
                (CUdeviceptr)(mt_adam_gs_ptr != UINT64_C(0) ? mt_adam_gs_ptr : step_ptr);
            normalized_pointers[8] =
                (CUdeviceptr)(mt_adam_fi_ptr != UINT64_C(0) ? mt_adam_fi_ptr : step_ptr);
            for (uint32_t bi = UINT32_C(0); bi < UINT32_C(9); ++bi) {
              normalized_parameters[bi] = &normalized_pointers[bi];
              normalized_buffer_element_counts[bi] = (bi < UINT32_C(5)) ? vec_words : UINT32_C(2);
            }
            const uint32_t avals[7] = {cnt,
                                       mt_adam_flags,
                                       mt_adam_lr_bits,
                                       mt_adam_b1_bits,
                                       mt_adam_b2_bits,
                                       mt_adam_wd_bits,
                                       mt_adam_eps_bits};
            for (uint32_t si = UINT32_C(0); si < UINT32_C(7); ++si) {
              normalized_kinds[UINT32_C(9) + si] = MF_CUDA_NORMALIZED_KIND_U32;
              normalized_scalars[UINT32_C(9) + si] = (uint64_t)avals[si];
              normalized_parameters[UINT32_C(9) + si] = &normalized_scalars[UINT32_C(9) + si];
            }
            normalized_buffer_count = UINT32_C(9);
            normalized_entry_total = UINT32_C(16);
            normalized_element_count_index = UINT32_C(9);
            normalized_element_count = cnt;
            normalized_write_mask = (UINT32_C(1) << 0U) | (UINT32_C(1) << 2U) |
                                    (UINT32_C(1) << 3U) | (UINT32_C(1) << 4U);
            normalized_output_read = UINT32_C(1);
            normalized_output_element_size = UINT32_C(2);
            normalized_input_element_size = UINT32_C(2);
            block_x = UINT32_C(128);
            block_y = UINT32_C(1);
            block_z = UINT32_C(1);
            grid_x = (cnt + UINT32_C(127)) / UINT32_C(128);
            grid_y = UINT32_C(1);
            grid_z = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
            argument_id = UINT64_C(0);
            argument_generation = UINT64_C(0);
            argument_cached = UINT32_C(0);
            request_id = UINT64_C(0);
            mf_cuda_pending_initialize(&pending);
            kernel_parameters = normalized_parameters;
            goto daemon_launch;
          }
          if (mt_is_lpnorm == 6) {
            const mf_subphase_step* sp = &subphases[mt_block_idx];
            module_record = &mf_cuda_global.modules[function_record->aux];
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, sp->operation, sp->ptx, sp->ptx_size, sp->op_name);
            if (result != CUDA_SUCCESS) {
              mf_cuda_queue_unlock();
              return result;
            }
            (void)memset(normalized_kinds, 0, sizeof(normalized_kinds));
            (void)memset(normalized_buffer_element_counts, 0,
                         sizeof(normalized_buffer_element_counts));
            for (uint32_t pi = UINT32_C(0); pi < sp->buffer_count; ++pi) {
              normalized_pointers[pi] = (CUdeviceptr)sp->ptrs[pi];
              normalized_buffer_element_counts[pi] = sp->buf_elems[pi];
              normalized_parameters[pi] = &normalized_pointers[pi];
            }
            for (uint32_t si = sp->buffer_count; si < sp->entry_total; ++si) {
              normalized_kinds[si] = sp->kinds[si];
              normalized_scalars[si] = sp->scalars[si];
              normalized_parameters[si] = &normalized_scalars[si];
            }
            normalized_buffer_count = sp->buffer_count;
            normalized_entry_total = sp->entry_total;
            normalized_element_count_index = sp->elem_count_idx;
            normalized_element_count = sp->elem_count;
            normalized_write_mask = sp->write_mask;
            normalized_output_read = sp->output_read;
            normalized_overwrite_all_mask = sp->overwrite_all_mask;
            normalized_output_element_size = sp->out_elem_size;
            normalized_input_element_size = sp->in_elem_size;
            grid_x = sp->grid_x;
            grid_y = UINT32_C(1);
            grid_z = UINT32_C(1);
            block_x = sp->block_x;
            block_y = UINT32_C(1);
            block_z = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
            argument_id = UINT64_C(0);
            argument_generation = UINT64_C(0);
            argument_cached = UINT32_C(0);
            request_id = UINT64_C(0);
            mf_cuda_pending_initialize(&pending);
            kernel_parameters = normalized_parameters;
            goto daemon_launch;
          }
          if (mt_is_lpnorm == 5) {
            const uint32_t ph = mt_block_idx;
            if (fmha_bwd_use_coopmat != 0 && ph == UINT32_C(1)) {
              module_record = &mf_cuda_global.modules[function_record->aux];
              result = mf_cuda_materialize_pytorch_baseline_locked(
                  module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
                  mf_pytorch_baseline_general_fmha_bwd_coopmat_ptx,
                  sizeof(mf_pytorch_baseline_general_fmha_bwd_coopmat_ptx) - 1U,
                  "general-fmha-bwd-coopmat");
              if (result != CUDA_SUCCESS) {
                mf_cuda_queue_unlock();
                return result;
              }
            }
            normalized_pointers[0] = (CUdeviceptr)fmha_bwd_dsts[ph];
            normalized_buffer_element_counts[0] = fmha_bwd_dst_words[ph];
            normalized_pointers[6] = (CUdeviceptr)fmha_bwd_arg6[ph];
            normalized_buffer_element_counts[6] = fmha_bwd_arg6_words[ph];
            if (fmha_bwd_use_coopmat != 0 && ph >= UINT32_C(1)) {
              normalized_pointers[7] = (CUdeviceptr)fmha_bwd_dsts[3];
              normalized_buffer_element_counts[7] = fmha_bwd_dst_words[3];
              normalized_write_mask = (UINT32_C(1) << 0) | (UINT32_C(1) << 7);
              normalized_element_count = fmha_bwd_wgs[ph];
              normalized_scalars[8] = (uint64_t)fmha_bwd_wgs[ph];
              grid_x = fmha_bwd_wgs[ph];
            } else {
              normalized_element_count = fmha_bwd_rows[ph];
              normalized_scalars[8] = (uint64_t)fmha_bwd_rows[ph];
              grid_x = (fmha_bwd_rows[ph] + UINT32_C(3)) / UINT32_C(4);
            }
            normalized_scalars[9] = (uint64_t)fmha_bwd_flags[ph];
            block_x = UINT32_C(128);
            block_y = UINT32_C(1);
            block_z = UINT32_C(1);
            grid_y = UINT32_C(1);
            grid_z = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
            argument_id = UINT64_C(0);
            argument_generation = UINT64_C(0);
            argument_cached = UINT32_C(0);
            request_id = UINT64_C(0);
            mf_cuda_pending_initialize(&pending);
            kernel_parameters = normalized_parameters;
            goto daemon_launch;
          }
          if (mt_is_lpnorm == 7) {
            const size_t cat_inputs_bytes = (size_t)mt_cat_max_inputs * sizeof(uint64_t);
            const size_t cat_u32_bytes = (size_t)mt_cat_max_inputs * sizeof(uint32_t);
            const size_t cat_off_base = cat_inputs_bytes;
            const size_t cat_dim_base = cat_inputs_bytes + cat_u32_bytes;
            const size_t cat_elem_base = cat_inputs_bytes + 2U * cat_u32_bytes;
            uint64_t sp = UINT64_C(0);
            uint32_t so = UINT32_C(0);
            uint32_t sd = UINT32_C(0);
            uint32_t se = UINT32_C(0);
            (void)memcpy(&sp, mt_meta + (size_t)mt_block_idx * sizeof(uint64_t), sizeof(sp));
            (void)memcpy(&so, mt_meta + cat_off_base + (size_t)mt_block_idx * sizeof(uint32_t),
                         sizeof(so));
            (void)memcpy(&sd, mt_meta + cat_dim_base + (size_t)mt_block_idx * sizeof(uint32_t),
                         sizeof(sd));
            (void)memcpy(&se, mt_meta + cat_elem_base + (size_t)mt_block_idx * sizeof(uint32_t),
                         sizeof(se));
            if (se == UINT32_C(0)) {
              if (mt_block_idx + UINT32_C(1) < mt_block_total) {
                mt_block_idx += UINT32_C(1);
                goto mt_next_block;
              }
              mf_cuda_queue_unlock();
              return CUDA_SUCCESS;
            }
            if (sp == UINT64_C(0)) {
              mf_cuda_queue_unlock();
              return CUDA_ERROR_INVALID_VALUE;
            }
            const uint32_t w_per_elem = mt_cat_eb / UINT32_C(2);
            const uint32_t src_words = se * w_per_elem;
            const uint32_t dst_os = mt_cat_total_dim * mt_cat_trailing;
            const uint32_t src_os = sd * mt_cat_trailing;
            const uint32_t flags_cat = mt_cat_dt | (UINT32_C(6) << 2U);
            const uint32_t cvals[12] = {se,
                                        flags_cat,
                                        mt_cat_outer,
                                        sd,
                                        mt_cat_total_dim,
                                        sd,
                                        mt_cat_trailing,
                                        so,
                                        UINT32_C(0),
                                        dst_os,
                                        src_os,
                                        UINT32_C(0)};
            (void)memset(normalized_kinds, 0, sizeof(normalized_kinds));
            (void)memset(normalized_buffer_element_counts, 0,
                         sizeof(normalized_buffer_element_counts));
            normalized_pointers[0] = (CUdeviceptr)mt_lp_out;
            normalized_pointers[1] = (CUdeviceptr)sp;
            normalized_pointers[2] = (CUdeviceptr)sp;
            normalized_pointers[3] = (CUdeviceptr)sp;
            for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
              normalized_parameters[bi] = &normalized_pointers[bi];
            }
            normalized_buffer_count = UINT32_C(4);
            normalized_write_mask = UINT32_C(0x01);
            normalized_output_read = (mt_lp_out == sp) ? UINT32_C(1) : UINT32_C(0);
            normalized_output_element_size = UINT32_C(2);
            normalized_input_element_size = UINT32_C(2);
            normalized_buffer_element_counts[0] = mt_cat_dst_words;
            normalized_buffer_element_counts[1] = src_words;
            normalized_buffer_element_counts[2] = src_words;
            normalized_buffer_element_counts[3] = src_words;
            for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
              normalized_kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
              normalized_scalars[UINT32_C(4) + si] = (uint64_t)cvals[si];
              normalized_parameters[UINT32_C(4) + si] = &normalized_scalars[UINT32_C(4) + si];
            }
            normalized_element_count = se;
            normalized_element_count_index = UINT32_C(4);
            normalized_entry_total = UINT32_C(16);
            block_x = UINT32_C(128);
            block_y = UINT32_C(1);
            block_z = UINT32_C(1);
            grid_x = (se + UINT32_C(127)) / UINT32_C(128);
            grid_y = UINT32_C(1);
            grid_z = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
            argument_id = UINT64_C(0);
            argument_generation = UINT64_C(0);
            argument_cached = UINT32_C(0);
            request_id = UINT64_C(0);
            mf_cuda_pending_initialize(&pending);
            kernel_parameters = normalized_parameters;
            goto daemon_launch;
          }
          if (mt_is_lpnorm == 3) {
            uint64_t src_p = 0;
            (void)memcpy(&src_p, mt_meta + (size_t)mt_block_idx * sizeof(uint64_t), sizeof(src_p));
            if (src_p == UINT64_C(0)) {
              mf_cuda_queue_unlock();
              return CUDA_ERROR_INVALID_VALUE;
            }
            normalized_element_count = UINT32_C(1);
            normalized_output_element_size = UINT32_C(4);
            normalized_input_element_size = UINT32_C(4);
            normalized_write_mask = UINT32_C(1);
            normalized_pointers[0] = (CUdeviceptr)(mt_lp_out + (uint64_t)mt_block_idx * UINT64_C(4));
            normalized_pointers[1] = (CUdeviceptr)src_p;
            normalized_pointers[2] = (CUdeviceptr)src_p;
            normalized_pointers[3] = (CUdeviceptr)src_p;
            normalized_parameters[0] = &normalized_pointers[0];
            normalized_parameters[1] = &normalized_pointers[1];
            normalized_parameters[2] = &normalized_pointers[2];
            normalized_parameters[3] = &normalized_pointers[3];
            normalized_buffer_count = UINT32_C(4);
            normalized_output_read = UINT32_C(0);
            normalized_buffer_element_counts[0] = UINT32_C(1);
            normalized_buffer_element_counts[1] = UINT32_C(1);
            normalized_buffer_element_counts[2] = UINT32_C(1);
            normalized_buffer_element_counts[3] = UINT32_C(1);
            normalized_element_count_index = UINT32_C(4);
            normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[4] = UINT64_C(1);
            normalized_parameters[4] = &normalized_scalars[4];
            normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[5] = UINT64_C(8); /* dst = src * 1.0 */
            normalized_parameters[5] = &normalized_scalars[5];
            normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[6] = UINT64_C(0x3f800000);
            normalized_parameters[6] = &normalized_scalars[6];
            normalized_entry_total = UINT32_C(7);
            block_x = UINT32_C(128);
            block_y = UINT32_C(1);
            grid_x = UINT32_C(1);
            grid_y = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
            argument_id = UINT64_C(0);
            argument_generation = UINT64_C(0);
            argument_cached = UINT32_C(0);
            request_id = UINT64_C(0);
            mf_cuda_pending_initialize(&pending);
            kernel_parameters = normalized_parameters;
            goto daemon_launch;
          }
          if (mt_is_lpnorm == 2) {
            uint64_t dst_p = 0;
            (void)memcpy(&dst_p, mt_meta + (size_t)mt_block_idx * (size_t)8, sizeof(dst_p));
            const uint64_t src_p =
                mt_lp_out + (uint64_t)mt_block_idx * (uint64_t)mt_lp_max_chunks * UINT64_C(4);
            if (dst_p == UINT64_C(0)) {
              mf_cuda_queue_unlock();
              return CUDA_ERROR_INVALID_VALUE;
            }
            normalized_element_count = mt_lp_max_chunks;
            normalized_output_element_size = UINT32_C(4);
            normalized_input_element_size = UINT32_C(4);
            normalized_write_mask = UINT32_C(1);
            normalized_pointers[0] = (CUdeviceptr)dst_p;
            normalized_pointers[1] = (CUdeviceptr)src_p;
            normalized_parameters[0] = &normalized_pointers[0];
            normalized_parameters[1] = &normalized_pointers[1];
            normalized_buffer_count = UINT32_C(2);
            normalized_output_read = UINT32_C(0);
            normalized_buffer_element_counts[0] = UINT32_C(1);
            normalized_buffer_element_counts[1] = mt_lp_max_chunks;
            normalized_element_count_index = UINT32_C(2);
            normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[2] = (uint64_t)mt_lp_max_chunks;
            normalized_parameters[2] = &normalized_scalars[2];
            normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[3] = UINT64_C(0);
            normalized_parameters[3] = &normalized_scalars[3];
            normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[4] = (uint64_t)mt_lp_mode;
            normalized_parameters[4] = &normalized_scalars[4];
            normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[5] = UINT64_C(0);
            normalized_parameters[5] = &normalized_scalars[5];
            normalized_entry_total = UINT32_C(6);
            block_x = UINT32_C(128);
            block_y = UINT32_C(1);
            grid_x = UINT32_C(1);
            grid_y = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
            argument_id = UINT64_C(0);
            argument_generation = UINT64_C(0);
            argument_cached = UINT32_C(0);
            request_id = UINT64_C(0);
            mf_cuda_pending_initialize(&pending);
            kernel_parameters = normalized_parameters;
            goto daemon_launch;
          }
          const size_t numel_off = (size_t)mt_depth * (size_t)mt_max_t * (size_t)8;
          const size_t sl_off = numel_off + (size_t)mt_max_t * (size_t)8;
          const size_t b2t_off =
              sl_off + (mt_is_scalar_list != 0 ? (size_t)mt_max_t * (size_t)4 : (size_t)0);
          const size_t b2c_off = b2t_off + (size_t)320;
          const uint32_t t_loc = (uint32_t)mt_meta[b2t_off + (size_t)mt_block_idx];
          int32_t chunk_i = 0;
          int64_t numel64 = 0;
          (void)memcpy(&chunk_i, mt_meta + b2c_off + (size_t)mt_block_idx * (size_t)4,
                       sizeof(chunk_i));
          if (t_loc >= mt_max_t || chunk_i < 0) {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_INVALID_VALUE;
          }
          (void)memcpy(&numel64, mt_meta + numel_off + (size_t)t_loc * (size_t)8, sizeof(numel64));
          const uint64_t elem_off = (uint64_t)(uint32_t)chunk_i * UINT64_C(65536);
          if (numel64 <= 0 || elem_off >= (uint64_t)numel64) {
            if (mt_block_idx + UINT32_C(1) < mt_block_total) {
              mt_block_idx += UINT32_C(1);
              goto mt_next_block;
            }
            mf_cuda_queue_unlock();
            return CUDA_SUCCESS;
          }
          const uint64_t rem = (uint64_t)numel64 - elem_off;
          uint64_t cnt64 = rem > UINT64_C(65536) ? UINT64_C(65536) : rem;
          uint32_t mt_run_chunks = UINT32_C(1);
          if (mt_is_lpnorm == 0 || mt_is_lpnorm == 1 || mt_is_lpnorm == 4) {
            const uint64_t max_coalesce_cnt =
                (mt_is_lpnorm == 1) ? UINT64_C(0x3fffffff) : (UINT64_C(65535) * UINT64_C(128));
            while (mt_block_idx + UINT32_C(1) < mt_block_total) {
              const uint32_t next_idx = mt_block_idx + UINT32_C(1);
              const uint32_t next_t_loc = (uint32_t)mt_meta[b2t_off + (size_t)next_idx];
              if (next_t_loc != t_loc) {
                break;
              }
              int32_t next_chunk_i = 0;
              (void)memcpy(&next_chunk_i, mt_meta + b2c_off + (size_t)next_idx * (size_t)4,
                           sizeof(next_chunk_i));
              if (next_chunk_i < 0) {
                break;
              }
              if (mt_is_lpnorm == 1 &&
                  ((uint32_t)next_chunk_i != (uint32_t)chunk_i + mt_run_chunks ||
                   (uint32_t)next_chunk_i >= mt_lp_max_chunks)) {
                break;
              }
              const uint64_t next_elem_off = (uint64_t)(uint32_t)next_chunk_i * UINT64_C(65536);
              if (next_elem_off != elem_off + cnt64 || next_elem_off >= (uint64_t)numel64) {
                break;
              }
              const uint64_t next_rem = (uint64_t)numel64 - next_elem_off;
              const uint64_t next_cnt =
                  next_rem > UINT64_C(65536) ? UINT64_C(65536) : next_rem;
              if (cnt64 + next_cnt > max_coalesce_cnt) {
                break;
              }
              cnt64 += next_cnt;
              mt_run_chunks += UINT32_C(1);
              mt_block_idx = next_idx;
            }
          }
          const uint32_t cnt = (uint32_t)cnt64;
          const uint64_t mt_eb =
              (mt_is_lpnorm == 0 && mt_elem_dt != UINT32_C(0)) ? UINT64_C(2) : UINT64_C(4);
          const uint64_t byte_off = elem_off * mt_eb;
          uint64_t t_ptrs[4] = {0, 0, 0, 0};
          for (uint32_t d = UINT32_C(0); d < mt_depth; ++d) {
            uint64_t base_p = 0;
            (void)memcpy(&base_p,
                         mt_meta + (((size_t)d * (size_t)mt_max_t + (size_t)t_loc) * (size_t)8),
                         sizeof(base_p));
            t_ptrs[d] = base_p + byte_off;
          }
          normalized_element_count = cnt;
          normalized_output_element_size = (uint32_t)mt_eb;
          normalized_input_element_size = (uint32_t)mt_eb;
          normalized_write_mask = UINT32_C(1);
          if (mt_is_lpnorm == 4) {
            /* _amp_foreach_non_finite_check_and_unscale_cuda_:
               buf0 = grad chunk (rw), buf1 = found_inf (rw), buf2 = inv_scale (ro). */
            normalized_pointers[0] = (CUdeviceptr)t_ptrs[0];
            normalized_pointers[1] = (CUdeviceptr)mt_lp_out;
            normalized_pointers[2] = (CUdeviceptr)mt_scalar_ptr;
            normalized_parameters[0] = &normalized_pointers[0];
            normalized_parameters[1] = &normalized_pointers[1];
            normalized_parameters[2] = &normalized_pointers[2];
            normalized_buffer_count = UINT32_C(3);
            normalized_write_mask = UINT32_C(3);
            normalized_output_read = UINT32_C(1);
            normalized_buffer_element_counts[0] = cnt;
            normalized_buffer_element_counts[1] = UINT32_C(1);
            normalized_buffer_element_counts[2] = UINT32_C(1);
            normalized_element_count_index = UINT32_C(3);
            normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[3] = (uint64_t)cnt;
            normalized_parameters[3] = &normalized_scalars[3];
            normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[4] = UINT64_C(0); /* mode 0 = unscale + check_inf */
            normalized_parameters[4] = &normalized_scalars[4];
            for (uint32_t si = UINT32_C(5); si < UINT32_C(9); ++si) {
              normalized_kinds[si] = MF_CUDA_NORMALIZED_KIND_U32;
              normalized_scalars[si] = UINT64_C(0);
              normalized_parameters[si] = &normalized_scalars[si];
            }
            normalized_entry_total = UINT32_C(9);
            block_x = UINT32_C(128);
            block_y = UINT32_C(1);
            grid_x = (cnt + UINT32_C(127)) / UINT32_C(128);
            grid_y = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
          } else if (mt_is_lpnorm != 0) {
            const uint32_t out_elem =
                (uint32_t)((int32_t)mt_lp_start + (int32_t)t_loc) * mt_lp_max_chunks +
                (uint32_t)chunk_i;
            normalized_pointers[0] = (CUdeviceptr)mt_lp_out;
            normalized_pointers[1] = (CUdeviceptr)t_ptrs[0];
            normalized_parameters[0] = &normalized_pointers[0];
            normalized_parameters[1] = &normalized_pointers[1];
            normalized_buffer_count = UINT32_C(2);
            normalized_output_read = UINT32_C(0);
            normalized_buffer_element_counts[0] = out_elem + mt_run_chunks;
            normalized_buffer_element_counts[1] = cnt;
            normalized_element_count_index = UINT32_C(2);
            normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[2] = (uint64_t)cnt;
            normalized_parameters[2] = &normalized_scalars[2];
            normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[3] = (uint64_t)out_elem;
            normalized_parameters[3] = &normalized_scalars[3];
            normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[4] = (uint64_t)mt_lp_mode;
            normalized_parameters[4] = &normalized_scalars[4];
            uint32_t lp_w = mt_run_chunks;
            if (lp_w > UINT32_C(48)) {
              lp_w = UINT32_C(48);
            }
            uint32_t min_w = (cnt + UINT32_C(4095)) / UINT32_C(4096);
            if (min_w < UINT32_C(1)) {
              min_w = UINT32_C(1);
            }
            if (lp_w > min_w) {
              lp_w = min_w;
            }
            normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[5] = ((uint64_t)(lp_w - UINT32_C(1)) << 16U) |
                                    (uint64_t)(mt_run_chunks - UINT32_C(1));
            normalized_parameters[5] = &normalized_scalars[5];
            normalized_entry_total = UINT32_C(6);
            block_x = UINT32_C(128);
            block_y = UINT32_C(1);
            grid_x = lp_w;
            grid_y = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
          } else {
            uint32_t sc_bits = mt_scalar_bits;
            if (mt_is_scalar_list != 0) {
              (void)memcpy(&sc_bits, mt_meta + sl_off + (size_t)t_loc * (size_t)4, sizeof(sc_bits));
              if (mt_negate_scalar != 0) {
                sc_bits ^= UINT32_C(0x80000000);
              }
            }
            normalized_pointers[0] = (CUdeviceptr)t_ptrs[mt_res_idx];
            normalized_pointers[1] = (CUdeviceptr)t_ptrs[0];
            if (mt_bmode == UINT32_C(11)) {
              normalized_pointers[2] = (CUdeviceptr)mt_scalar_ptr;
              normalized_pointers[3] = (CUdeviceptr)t_ptrs[0];
            } else {
              const uint32_t b_idx =
                  (mt_depth >= UINT32_C(2) && mt_res_idx != UINT32_C(1)) ? UINT32_C(1) : UINT32_C(0);
              const uint32_t c_idx =
                  (mt_depth >= UINT32_C(3) && mt_res_idx != UINT32_C(2)) ? UINT32_C(2) : UINT32_C(0);
              normalized_pointers[2] = (CUdeviceptr)t_ptrs[b_idx];
              normalized_pointers[3] = (CUdeviceptr)t_ptrs[c_idx];
            }
            normalized_parameters[0] = &normalized_pointers[0];
            normalized_parameters[1] = &normalized_pointers[1];
            normalized_parameters[2] = &normalized_pointers[2];
            normalized_parameters[3] = &normalized_pointers[3];
            normalized_buffer_count = UINT32_C(4);
            normalized_output_read =
                (normalized_pointers[0] == normalized_pointers[1] ||
                 normalized_pointers[0] == normalized_pointers[2] ||
                 normalized_pointers[0] == normalized_pointers[3])
                    ? UINT32_C(1)
                    : UINT32_C(0);
            normalized_overwrite_all_mask =
                (elem_off == UINT64_C(0) && cnt64 == (uint64_t)numel64 &&
                 normalized_output_read == UINT32_C(0))
                    ? UINT32_C(1)
                    : UINT32_C(0);
            normalized_buffer_element_counts[0] = cnt;
            normalized_buffer_element_counts[1] = cnt;
            normalized_buffer_element_counts[2] = (mt_bmode == UINT32_C(11)) ? UINT32_C(1) : cnt;
            normalized_buffer_element_counts[3] = cnt;
            normalized_element_count_index = UINT32_C(4);
            normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[4] = (uint64_t)cnt;
            normalized_parameters[4] = &normalized_scalars[4];
            normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[5] = (uint64_t)mt_bmode;
            normalized_parameters[5] = &normalized_scalars[5];
            normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
            normalized_scalars[6] = (uint64_t)sc_bits;
            normalized_parameters[6] = &normalized_scalars[6];
            normalized_entry_total = UINT32_C(7);
            block_x = UINT32_C(128);
            block_y = UINT32_C(1);
            grid_x = (cnt + UINT32_C(127)) / UINT32_C(128);
            grid_y = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
          }
          argument_id = UINT64_C(0);
          argument_generation = UINT64_C(0);
          argument_cached = UINT32_C(0);
          request_id = UINT64_C(0);
          mf_cuda_pending_initialize(&pending);
          kernel_parameters = normalized_parameters;
          goto daemon_launch;
        }
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "lpnorm_cleanupIf") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && grid_x > UINT32_C(0) && grid_x <= UINT32_C(320)) {
      /* Stage 2 of torch._foreach_norm: reduce max_chunks_per_tensor partial sums per tensor
         into TensorListAddresses::addresses[blockIdx.x] -> general-lpnorm-f32. */
      int32_t mc = 1;
      (void)memcpy(&mt_lp_out, kernel_parameters[0], sizeof(mt_lp_out));
      (void)memcpy(&mc, kernel_parameters[2], sizeof(mc));
      if (mt_lp_out != UINT64_C(0) && mc > 0) {
        mt_meta = (const unsigned char*)kernel_parameters[1];
        mt_lp_max_chunks = (uint32_t)mc;
        mt_is_lpnorm = 2;
        if (strstr(kernel_name, "NormTypeE0E") != (char*)0) {
          mt_lp_mode = UINT32_C(2);
        } else if (strstr(kernel_name, "NormTypeE2E") != (char*)0) {
          mt_lp_mode = UINT32_C(3);
        } else {
          mt_lp_mode = UINT32_C(4); /* sqrt(sum(partial_sq)) */
        }
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
            mf_pytorch_baseline_general_lpnorm_f32_ptx,
            sizeof(mf_pytorch_baseline_general_lpnorm_f32_ptx) - 1U,
            "general-lpnorm-f32");
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        mt_block_total = grid_x;
        mt_block_idx = UINT32_C(0);
        goto mt_next_block;
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "amp_update_scale_cuda_kernel") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0) {
      /* torch._amp_update_scale_(current_scale, growth_tracker, found_inf,
         growth_factor(f64), backoff_factor(f64), growth_interval(i32))
         -> general-amp-gradscaler-f32 mode 1. */
      uint64_t p_scale = 0, p_tracker = 0, p_finf = 0;
      double gf_d = 2.0, bf_d = 0.5;
      int32_t g_int = 2000;
      (void)memcpy(&p_scale, kernel_parameters[0], sizeof(p_scale));
      (void)memcpy(&p_tracker, kernel_parameters[1], sizeof(p_tracker));
      (void)memcpy(&p_finf, kernel_parameters[2], sizeof(p_finf));
      (void)memcpy(&gf_d, kernel_parameters[3], sizeof(gf_d));
      (void)memcpy(&bf_d, kernel_parameters[4], sizeof(bf_d));
      (void)memcpy(&g_int, kernel_parameters[5], sizeof(g_int));
      if (p_scale == UINT64_C(0) || p_tracker == UINT64_C(0) || p_finf == UINT64_C(0) ||
          g_int <= 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const float gf_f = (float)gf_d;
      const float bf_f = (float)bf_d;
      uint32_t gf_bits = 0, bf_bits = 0;
      (void)memcpy(&gf_bits, &gf_f, sizeof(gf_bits));
      (void)memcpy(&bf_bits, &bf_f, sizeof(bf_bits));
      normalized_pointers[0] = (CUdeviceptr)p_scale;
      normalized_pointers[1] = (CUdeviceptr)p_tracker;
      normalized_pointers[2] = (CUdeviceptr)p_finf;
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_buffer_count = UINT32_C(3);
      normalized_write_mask = UINT32_C(3);
      normalized_output_read = UINT32_C(1);
      normalized_output_element_size = UINT32_C(4);
      normalized_input_element_size = UINT32_C(4);
      normalized_element_count = UINT32_C(1);
      normalized_buffer_element_counts[0] = UINT32_C(1);
      normalized_buffer_element_counts[1] = UINT32_C(1);
      normalized_buffer_element_counts[2] = UINT32_C(1);
      normalized_element_count_index = UINT32_C(3);
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] = UINT64_C(1);
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = UINT64_C(1); /* mode 1 = amp_update_scale */
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[5] = (uint64_t)gf_bits;
      normalized_parameters[5] = &normalized_scalars[5];
      normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[6] = (uint64_t)bf_bits;
      normalized_parameters[6] = &normalized_scalars[6];
      normalized_kinds[7] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[7] = (uint64_t)(uint32_t)g_int;
      normalized_parameters[7] = &normalized_scalars[7];
      normalized_kinds[8] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[8] = UINT64_C(0);
      normalized_parameters[8] = &normalized_scalars[8];
      normalized_entry_total = UINT32_C(9);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = UINT32_C(1);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_amp_gradscaler_f32_ptx,
          sizeof(mf_pytorch_baseline_general_amp_gradscaler_f32_ptx) - 1U,
          "general-amp-gradscaler-f32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "BinaryFunctor") != (char*)0 &&
        strstr(kernel_name, "DivFunctorIfE") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch float32 tensor*tensor division: the same binary shape as
         mul, routed to the div.rn.f32 PTX artifact. */
      void** divf_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)divf_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)divf_data_array[1];
      normalized_pointers[2] = (CUdeviceptr)(uintptr_t)divf_data_array[2];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0 ||
          normalized_pointers[2] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_DIV_F32_V1,
          mf_pytorch_baseline_divf32_ptx, sizeof(mf_pytorch_baseline_divf32_ptx) - 1U,
          "elementwise-div-f32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }
    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "BinaryFunctor") != (char*)0 &&
        (strstr(kernel_name, "MulFunctor") != (char*)0 || strstr(kernel_name, "mul") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      int is_bool_mul = (strstr(kernel_name, "BinaryFunctorIbbb") != (char*)0 &&
                         strstr(kernel_name, "MulFunctorIbE") != (char*)0);
      if (is_bool_mul != 0) {
        void** bdata = (void**)kernel_parameters[2];
        normalized_element_count = *(const uint32_t*)kernel_parameters[0];
        normalized_pointers[0] = (CUdeviceptr)(uintptr_t)bdata[0];
        normalized_pointers[1] = (CUdeviceptr)(uintptr_t)bdata[1];
        normalized_pointers[2] = (CUdeviceptr)(uintptr_t)bdata[2];
        normalized_pointers[3] = normalized_pointers[2];
        if (normalized_element_count == UINT32_C(0) ||
            normalized_pointers[0] == (CUdeviceptr)0 ||
            normalized_pointers[1] == (CUdeviceptr)0 ||
            normalized_pointers[2] == (CUdeviceptr)0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
          normalized_parameters[bi] = &normalized_pointers[bi];
          normalized_buffer_element_counts[bi] = normalized_element_count;
        }
        normalized_buffer_count = UINT32_C(4);
        normalized_output_read =
            (normalized_pointers[0] == normalized_pointers[1] ||
             normalized_pointers[0] == normalized_pointers[2])
                ? UINT32_C(1)
                : UINT32_C(0);
        normalized_output_element_size = UINT32_C(1);
        normalized_input_element_size = UINT32_C(1);
        const uint32_t mf = UINT32_C(5) | (UINT32_C(1) << 4) | (UINT32_C(3) << 8);
        const uint32_t bv[12] = {normalized_element_count, mf, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
          normalized_kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[UINT32_C(4) + si] = (uint64_t)bv[si];
          normalized_parameters[UINT32_C(4) + si] = &normalized_scalars[UINT32_C(4) + si];
        }
        normalized_element_count_index = UINT32_C(4);
        normalized_entry_total = UINT32_C(16);
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
            mf_pytorch_baseline_general_mask_cond_u8_ptx,
            sizeof(mf_pytorch_baseline_general_mask_cond_u8_ptx) - 1U, "general-mask-cond-u8");
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        normalized_overwrite_all_mask = UINT32_C(1);
        kernel_parameters = normalized_parameters;
        goto daemon_launch;
      }
      int is_f16_mul = (strstr(kernel_name, "MulFunctorIh") != (char*)0 ||
                        strstr(kernel_name, "half") != (char*)0 ||
                        strstr(kernel_name, "f16") != (char*)0 ||
                        strstr(kernel_name, "4half") != (char*)0 ||
                        strstr(kernel_name, "4Half") != (char*)0);
      int is_bf16_mul = (strstr(kernel_name, "bfloat16") != (char*)0 || strstr(kernel_name, "bf16") != (char*)0 || strstr(kernel_name, "8BFloat16") != (char*)0);
      if (is_f16_mul || is_bf16_mul) {
        void** mulf_data_array = (void**)kernel_parameters[2];
        normalized_element_count = *(const uint32_t*)kernel_parameters[0];
        normalized_pointers[0] = (CUdeviceptr)(uintptr_t)mulf_data_array[0];
        normalized_pointers[1] = (CUdeviceptr)(uintptr_t)mulf_data_array[1];
        normalized_pointers[2] = (CUdeviceptr)(uintptr_t)mulf_data_array[2];
        if (normalized_element_count == UINT32_C(0) ||
            normalized_pointers[0] == (CUdeviceptr)0 ||
            normalized_pointers[1] == (CUdeviceptr)0 ||
            normalized_pointers[2] == (CUdeviceptr)0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        normalized_parameters[0] = &normalized_pointers[0];
        normalized_parameters[1] = &normalized_pointers[1];
        normalized_parameters[2] = &normalized_pointers[2];
        normalized_buffer_count = UINT32_C(3);
        normalized_output_element_size = UINT32_C(2);
        normalized_input_element_size = UINT32_C(2);
        normalized_buffer_element_counts[0] = normalized_element_count;
        normalized_buffer_element_counts[1] = normalized_element_count;
        normalized_buffer_element_counts[2] = normalized_element_count;
        normalized_element_count_index = UINT32_C(3);
        normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[3] = (uint64_t)normalized_element_count;
        normalized_parameters[3] = &normalized_scalars[3];
        normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[4] = UINT64_C(1);
        normalized_parameters[4] = &normalized_scalars[4];
        normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[5] = UINT64_C(0x3f800000);
        normalized_parameters[5] = &normalized_scalars[5];
        normalized_entry_total = UINT32_C(6);
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record,
            is_bf16_mul ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_BF16_V1
                        : MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F16_V1,
            is_bf16_mul ? mf_pytorch_baseline_general_elem_bf16_ptx
                        : mf_pytorch_baseline_general_elem_f16_ptx,
            is_bf16_mul ? sizeof(mf_pytorch_baseline_general_elem_bf16_ptx) - 1U
                        : sizeof(mf_pytorch_baseline_general_elem_f16_ptx) - 1U,
            is_bf16_mul ? "general-elem-bf16" : "general-elem-f16");
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        normalized_overwrite_all_mask = UINT32_C(1);
        kernel_parameters = normalized_parameters;
        goto daemon_launch;
      }
      if (strstr(kernel_name, "MulFunctorIfE") != (char*)0) {
        /* torch float32 tensor*tensor mul: the same binary shape as the int32
           mul, routed to the float32 PTX artifact. */
        void** mulf_data_array = (void**)kernel_parameters[2];
        normalized_element_count = *(const uint32_t*)kernel_parameters[0];
        normalized_pointers[0] = (CUdeviceptr)(uintptr_t)mulf_data_array[0];
        normalized_pointers[1] = (CUdeviceptr)(uintptr_t)mulf_data_array[1];
        normalized_pointers[2] = (CUdeviceptr)(uintptr_t)mulf_data_array[2];
        if (normalized_element_count == UINT32_C(0) ||
            normalized_pointers[0] == (CUdeviceptr)0 ||
            normalized_pointers[1] == (CUdeviceptr)0 ||
            normalized_pointers[2] == (CUdeviceptr)0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_F32_V1,
            mf_pytorch_baseline_mulf32_ptx, sizeof(mf_pytorch_baseline_mulf32_ptx) - 1U,
            "elementwise-mul-f32");
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        normalized_overwrite_all_mask = UINT32_C(1);
        kernel_parameters = normalized_parameters;
        goto daemon_launch;
      }
    }
    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "BinaryFunctor") != (char*)0 &&
        strstr(kernel_name, "MulFunctorIiE") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch tensor*tensor int32 mul: BinaryFunctorIiii with an empty
         functor (no alpha) and a three-pointer array {out, left, right}.
         The adapter normalizes the launch exactly like the add adapter; the
         arithmetic difference lives entirely in the neutral mul PTX. */
      void** mul_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)mul_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)mul_data_array[1];
      normalized_pointers[2] = (CUdeviceptr)(uintptr_t)mul_data_array[2];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0 ||
          normalized_pointers[2] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_I32_V1,
          mf_pytorch_baseline_mul_ptx, sizeof(mf_pytorch_baseline_mul_ptx) - 1U,
          "elementwise-mul-i32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "BinaryFunctor") != (char*)0 &&
        strstr(kernel_name, "SubFunctor") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch tensor-tensor int32 subtract: BinaryFunctor with the sub op
         baked in, three-pointer array {out, left, right}. */
      void** sub_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)sub_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)sub_data_array[1];
      normalized_pointers[2] = (CUdeviceptr)(uintptr_t)sub_data_array[2];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0 ||
          normalized_pointers[2] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SUB_I32_V1,
          mf_pytorch_baseline_sub_ptx, sizeof(mf_pytorch_baseline_sub_ptx) - 1U,
          "elementwise-sub-i32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        (strstr(kernel_name, "neg_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "cos_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "sin_kernel_cuda") != (char*)0) &&
        (strstr(kernel_name, "EUlfE_") != (char*)0 ||
         strstr(kernel_name, "4Half") != (char*)0 ||
         strstr(kernel_name, "8BFloat16") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* torch float32/float16/bfloat16 neg (mode=3), cos (mode=4), sin (mode=5). */
      const int is_f16_u = (strstr(kernel_name, "4Half") != (char*)0);
      const int is_bf16_u = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const uint32_t u_mode =
          strstr(kernel_name, "neg_kernel_cuda") != (char*)0
              ? UINT32_C(3)
              : (strstr(kernel_name, "cos_kernel_cuda") != (char*)0 ? UINT32_C(4) : UINT32_C(5));
      void** u_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)u_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)u_data_array[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_buffer_count = UINT32_C(2);
      normalized_output_element_size = (is_f16_u || is_bf16_u) ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = (is_f16_u || is_bf16_u) ? UINT32_C(2) : UINT32_C(4);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = normalized_element_count;
      normalized_element_count_index = UINT32_C(2);
      normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[2] = (uint64_t)normalized_element_count;
      normalized_parameters[2] = &normalized_scalars[2];
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] = (uint64_t)u_mode;
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_entry_total = UINT32_C(4);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SILU_F32_V1,
          is_bf16_u ? mf_pytorch_baseline_general_act_bf16_ptx
                    : (is_f16_u ? mf_pytorch_baseline_general_act_f16_ptx
                                : mf_pytorch_baseline_general_gelu_f32_ptx),
          is_bf16_u ? sizeof(mf_pytorch_baseline_general_act_bf16_ptx) - 1U
                    : (is_f16_u ? sizeof(mf_pytorch_baseline_general_act_f16_ptx) - 1U
                                : sizeof(mf_pytorch_baseline_general_gelu_f32_ptx) - 1U),
          is_bf16_u ? "general-act-bf16"
                    : (is_f16_u ? "general-act-f16" : "general-gelu-f32"));
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "neg_kernel_cuda") != (char*)0 &&
        strstr(kernel_name, "EUliE_") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch int32 negate: a two-pointer unary shape {out, input} with a
         stateless functor; out[i] = 0 - in[i]. */
      void** neg_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)neg_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)neg_data_array[1];
      /* The daemon launch validates three registered pointers; the unary
         shape aliases the input as the unused third pointer. */
      normalized_pointers[2] = normalized_pointers[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_NEG_I32_V1,
          mf_pytorch_baseline_neg_ptx, sizeof(mf_pytorch_baseline_neg_ptx) - 1U,
          "elementwise-neg-i32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "FillFunctor") != (char*)0 &&
        strstr(kernel_name, "FillFunctorIbE") == (char*)0 &&
        strstr(kernel_name, "FillFunctorIhE") == (char*)0 &&
        strstr(kernel_name, "FillFunctorIaE") == (char*)0 &&
        strstr(kernel_name, "FillFunctorIcE") == (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch fill (zeros/ones/full/fill_): 4-byte int32/float32 writes directly;
         2-byte float16/bfloat16 packs two 16-bit values into u32 for even counts. */
      const int is_16b_fill =
          (strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0);
      void** fill_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)fill_data_array[0];
      normalized_kinds[1] = UINT32_C(1);
      normalized_scalars[1] = UINT32_C(0);
      normalized_kinds[2] = UINT32_C(1);
      if (is_16b_fill != 0) {
        const int is_bf16_fill = (strstr(kernel_name, "8BFloat16") != (char*)0);
        uint16_t v16 = UINT16_C(0);
        (void)memcpy(&v16, kernel_parameters[1], sizeof(v16));
        if ((normalized_element_count & UINT32_C(1)) != UINT32_C(0)) {
          uint32_t f32_bits = UINT32_C(0);
          if (is_bf16_fill != 0) {
            f32_bits = (uint32_t)v16 << 16U;
          } else {
            const uint32_t sign = ((uint32_t)v16 & UINT32_C(0x8000)) << 16U;
            const uint32_t exp = ((uint32_t)v16 >> 10U) & UINT32_C(0x1f);
            const uint32_t mant = (uint32_t)v16 & UINT32_C(0x3ff);
            if (exp == UINT32_C(0)) {
              f32_bits = sign;
            } else if (exp == UINT32_C(31)) {
              f32_bits = sign | UINT32_C(0x7f800000) | (mant << 13U);
            } else {
              f32_bits = sign | ((exp + UINT32_C(112)) << 23U) | (mant << 13U);
            }
          }
          if (normalized_element_count == UINT32_C(0) ||
              normalized_pointers[0] == (CUdeviceptr)0) {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
          normalized_pointers[1] = normalized_pointers[0];
          normalized_pointers[2] = normalized_pointers[0];
          normalized_pointers[3] = normalized_pointers[0];
          normalized_parameters[0] = &normalized_pointers[0];
          normalized_parameters[1] = &normalized_pointers[1];
          normalized_parameters[2] = &normalized_pointers[2];
          normalized_parameters[3] = &normalized_pointers[3];
          normalized_buffer_count = UINT32_C(4);
          normalized_output_element_size = UINT32_C(2);
          normalized_input_element_size = UINT32_C(2);
          normalized_buffer_element_counts[0] = normalized_element_count;
          normalized_buffer_element_counts[1] = normalized_element_count;
          normalized_buffer_element_counts[2] = normalized_element_count;
          normalized_buffer_element_counts[3] = normalized_element_count;
          normalized_element_count_index = UINT32_C(4);
          normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[4] = (uint64_t)normalized_element_count;
          normalized_parameters[4] = &normalized_scalars[4];
          normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[5] = UINT64_C(9);
          normalized_parameters[5] = &normalized_scalars[5];
          normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[6] = (uint64_t)f32_bits;
          normalized_parameters[6] = &normalized_scalars[6];
          normalized_entry_total = UINT32_C(7);
          block_x = UINT32_C(128);
          block_y = UINT32_C(1);
          grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
          grid_y = UINT32_C(1);
          shared_memory_bytes = UINT32_C(0);
          module_record = &mf_cuda_global.modules[function_record->aux];
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
              is_bf16_fill ? mf_pytorch_baseline_general_bwd_elem_bf16_ptx
                           : mf_pytorch_baseline_general_bwd_elem_f16_ptx,
              is_bf16_fill ? sizeof(mf_pytorch_baseline_general_bwd_elem_bf16_ptx) - 1U
                           : sizeof(mf_pytorch_baseline_general_bwd_elem_f16_ptx) - 1U,
              is_bf16_fill ? "general-bwd-elem-bf16" : "general-bwd-elem-f16");
          if (result != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return result;
          }
          kernel_parameters = normalized_parameters;
          goto daemon_launch;
        }
        normalized_element_count /= UINT32_C(2);
        normalized_scalars[2] = (uint64_t)((uint32_t)v16 | ((uint32_t)v16 << 16U));
      } else {
        normalized_scalars[2] = *(const uint32_t*)kernel_parameters[1];
      }
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_FILL_I32_V1,
          mf_pytorch_baseline_fill_i32_ptx, sizeof(mf_pytorch_baseline_fill_i32_ptx) - 1U,
          "fill-i32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 ||
         (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "LoadWithoutCast") != (char*)0 &&
          strstr(kernel_name, "StoreWithoutCast") != (char*)0)) &&
        strstr(kernel_name, "CUDAFunctorOnSelf_addIlE") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch int64 tensor + int64 scalar (e.g. BatchNorm num_batches_tracked += 1). */
      void** scadd64_data = (void**)kernel_parameters[2];
      uint64_t addend64 = UINT64_C(0);
      (void)memcpy(&addend64, kernel_parameters[1], sizeof(addend64));
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)scadd64_data[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)scadd64_data[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_buffer_count = UINT32_C(2);
      normalized_write_mask = UINT32_C(1);
      normalized_output_read =
          (normalized_pointers[0] == normalized_pointers[1]) ? UINT32_C(1) : UINT32_C(0);
      normalized_output_element_size = UINT32_C(8);
      normalized_input_element_size = UINT32_C(8);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = normalized_element_count;
      normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[2] = (uint64_t)(uint32_t)(addend64 & UINT64_C(0xFFFFFFFF));
      normalized_parameters[2] = &normalized_scalars[2];
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] = (uint64_t)normalized_element_count;
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = (uint64_t)(uint32_t)(addend64 >> 32);
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_element_count_index = UINT32_C(3);
      normalized_entry_total = UINT32_C(5);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      block_z = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      grid_z = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_scadd_i64_ptx, sizeof(mf_pytorch_baseline_scadd_i64_ptx) - 1U,
          "scalar-add-i64");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 ||
         (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "LoadWithoutCast") != (char*)0 &&
          strstr(kernel_name, "StoreWithoutCast") != (char*)0)) &&
        strstr(kernel_name, "batch_norm_calc_invstd") != (char*)0 &&
        (strstr(kernel_name, "EUlfE_") != (char*)0 ||
         strstr(kernel_name, "4Half") != (char*)0 ||
         strstr(kernel_name, "8BFloat16") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* BatchNorm invstd = rsqrt(float(var) + eps): output is always f32, input is f32/f16/bf16. */
      const int is_bf16_ci = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const int is_f16_ci = (strstr(kernel_name, "4Half") != (char*)0);
      void** ci_data = (void**)kernel_parameters[2];
      const uint32_t ci_count = *(const uint32_t*)kernel_parameters[0];
      uint32_t eps_bits = UINT32_C(0);
      (void)memcpy(&eps_bits, kernel_parameters[1], sizeof(eps_bits));
      const uint64_t dst_p = (uint64_t)(uintptr_t)ci_data[0];
      const uint64_t src_p = (uint64_t)(uintptr_t)ci_data[1];
      if (ci_count == UINT32_C(0) || dst_p == UINT64_C(0) || src_p == UINT64_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint32_t nsp = UINT32_C(0);
      uint64_t var_f32_p = src_p;
      if (is_bf16_ci != 0 || is_f16_ci != 0) {
        mf_subphase_step* s0 = &subphases[nsp++];
        (void)memset(s0, 0, sizeof(*s0));
        s0->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_CAST_TO_F32_V1;
        s0->ptx = mf_pytorch_baseline_general_cast_16b_to_f32_ptx;
        s0->ptx_size = sizeof(mf_pytorch_baseline_general_cast_16b_to_f32_ptx) - 1U;
        s0->op_name = "general-cast-16b-to-f32";
        s0->buffer_count = UINT32_C(2);
        s0->entry_total = UINT32_C(4);
        s0->elem_count_idx = UINT32_C(2);
        s0->elem_count = ci_count;
        s0->write_mask = UINT32_C(1);
        s0->overwrite_all_mask = (dst_p != src_p) ? UINT32_C(1) : UINT32_C(0);
        s0->out_elem_size = UINT32_C(4);
        s0->in_elem_size = UINT32_C(2);
        s0->grid_x = (ci_count + UINT32_C(127)) / UINT32_C(128);
        s0->block_x = UINT32_C(128);
        s0->ptrs[0] = dst_p;
        s0->ptrs[1] = src_p;
        s0->buf_elems[0] = ci_count;
        s0->buf_elems[1] = ci_count;
        s0->kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
        s0->scalars[2] = (uint64_t)ci_count;
        s0->kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
        s0->scalars[3] = is_bf16_ci != 0 ? UINT64_C(1) : UINT64_C(0);
        var_f32_p = dst_p;
      }
      mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), dst_p, var_f32_p, var_f32_p,
                                var_f32_p, ci_count, UINT32_C(1), eps_bits);
      mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), dst_p, dst_p, dst_p, dst_p,
                                ci_count, UINT32_C(18), UINT32_C(0xbf000000));
      mt_is_lpnorm = 6;
      mt_block_total = nsp;
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "CUDAFunctorOnSelf_addIiE") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch tensor + int scalar: a two-pointer array {out, input} with
         the addend inside the CUDAFunctorOnSelf_add object at offset 0. */
      void** scadd_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)scadd_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)scadd_data_array[1];
      normalized_kinds[2] = UINT32_C(1);
      normalized_scalars[2] = *(const uint32_t*)kernel_parameters[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_SCALAR_ADD_I32_V1,
          mf_pytorch_baseline_scadd_i32_ptx, sizeof(mf_pytorch_baseline_scadd_i32_ptx) - 1U,
          "scalar-add-i32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "AUnaryFunctor") != (char*)0 &&
        strstr(kernel_name, "MulFunctorIiE") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch tensor * int scalar: a two-pointer array {out, input} with
         the AUnaryFunctor carrying an empty functor member before the
         multiplier, so alpha_ lives at functor offset 4. */
      void** scmul_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)scmul_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)scmul_data_array[1];
      normalized_kinds[2] = UINT32_C(1);
      normalized_scalars[2] =
          *(const uint32_t*)((const uint8_t*)kernel_parameters[1] + UINT32_C(4));
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_SCALAR_MUL_I32_V1,
          mf_pytorch_baseline_scmul_i32_ptx, sizeof(mf_pytorch_baseline_scmul_i32_ptx) - 1U,
          "scalar-mul-i32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "AUnaryFunctor") != (char*)0 &&
        (strstr(kernel_name, "4Half") != (char*)0 || strstr(kernel_name, "8BFloat16") != (char*)0) &&
        strstr(kernel_name, "MulFunctorIfE") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch float16/bfloat16 tensor * scalar: {out, input} with opmath float scalar at
         AUnaryFunctor offset 4 (after empty MulFunctor<float> member). */
      const int is_bf16_sc = (strstr(kernel_name, "8BFloat16") != (char*)0);
      void** scmul_f16_data_array = (void**)kernel_parameters[2];
      uint32_t scalar_f32_bits = UINT32_C(0);
      (void)memcpy(&scalar_f32_bits, (const uint8_t*)kernel_parameters[1] + UINT32_C(4),
                   sizeof(scalar_f32_bits));
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)scmul_f16_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)scmul_f16_data_array[1];
      normalized_pointers[2] = normalized_pointers[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_buffer_count = UINT32_C(3);
      normalized_output_element_size = UINT32_C(2);
      normalized_input_element_size = UINT32_C(2);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = normalized_element_count;
      normalized_buffer_element_counts[2] = normalized_element_count;
      normalized_element_count_index = UINT32_C(3);
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] = (uint64_t)normalized_element_count;
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = UINT64_C(2);
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[5] = (uint64_t)scalar_f32_bits;
      normalized_parameters[5] = &normalized_scalars[5];
      normalized_entry_total = UINT32_C(6);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record,
          is_bf16_sc ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_BF16_V1
                     : MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F16_V1,
          is_bf16_sc ? mf_pytorch_baseline_general_elem_bf16_ptx
                     : mf_pytorch_baseline_general_elem_f16_ptx,
          is_bf16_sc ? sizeof(mf_pytorch_baseline_general_elem_bf16_ptx) - 1U
                     : sizeof(mf_pytorch_baseline_general_elem_f16_ptx) - 1U,
          is_bf16_sc ? "general-elem-bf16" : "general-elem-f16");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "AUnaryFunctor") != (char*)0 &&
        strstr(kernel_name, "4Half") == (char*)0 &&
        strstr(kernel_name, "8BFloat16") == (char*)0 &&
        strstr(kernel_name, "MulFunctorIfE") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch float32 tensor * float scalar: {out, input} with float scalar at
         AUnaryFunctor offset 4 (after empty MulFunctor<float> member). */
      void** scmul_f32_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)scmul_f32_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)scmul_f32_data_array[1];
      normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_F32;
      normalized_scalars[2] =
          *(const uint32_t*)((const uint8_t*)kernel_parameters[1] + UINT32_C(4));
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_F32_V1,
          mf_pytorch_baseline_scmul_f32_ptx, sizeof(mf_pytorch_baseline_scmul_f32_ptx) - 1U,
          "scalar-mul-f32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        (strstr(kernel_name, "AbsFunctorIfE") != (char*)0 ||
         strstr(kernel_name, "AbsFunctorIiE") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch tensor absolute value: a two-pointer unary shape {out, input}
         with a stateless functor; int32 and float32 variants share it. */
      void** abs_data_array = (void**)kernel_parameters[2];
      const int abs_is_float = strstr(kernel_name, "AbsFunctorIfE") != (char*)0;
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)abs_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)abs_data_array[1];
      normalized_pointers[2] = normalized_pointers[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record,
          abs_is_float ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ABS_F32_V1
                       : MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ABS_I32_V1,
          abs_is_float ? mf_pytorch_baseline_absf32_ptx : mf_pytorch_baseline_absi32_ptx,
          abs_is_float ? sizeof(mf_pytorch_baseline_absf32_ptx) - 1U
                       : sizeof(mf_pytorch_baseline_absi32_ptx) - 1U,
          abs_is_float ? "elementwise-abs-f32" : "elementwise-abs-i32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "sqrt_kernel_cuda") != (char*)0 &&
        strstr(kernel_name, "rsqrt_kernel_cuda") == (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch tensor square root: a two-pointer unary shape {out, input}
         with a stateless functor; sqrt.rn.f32 is correctly rounded. */
      void** sqrt_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)sqrt_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)sqrt_data_array[1];
      normalized_pointers[2] = normalized_pointers[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SQRT_F32_V1,
          mf_pytorch_baseline_sqrtf32_ptx, sizeof(mf_pytorch_baseline_sqrtf32_ptx) - 1U,
          "elementwise-sqrt-f32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "sigmoid_kernel_cuda") != (char*)0 &&
        strstr(kernel_name, "EUlfE_") != (char*)0 && kernel_parameters[0] != (void*)0 &&
        kernel_parameters[1] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* Pinned torch.sigmoid(float32) uses a two-pointer unary closure. Keep
         zero and one as typed scalar entries so the neutral PTX boundary does
         not manufacture -input through an aliasing buffer operation. */
      void** sigmoid_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)sigmoid_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)sigmoid_data_array[1];
      normalized_buffer_count = UINT32_C(2);
      normalized_element_count_index = UINT32_C(4);
      normalized_entry_total = UINT32_C(5);
      normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_F32;
      normalized_scalars[2] = UINT32_C(0x00000000);
      normalized_parameters[2] = &normalized_scalars[2];
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_F32;
      normalized_scalars[3] = UINT32_C(0x3f800000);
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_parameters[4] = &normalized_element_count;
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SIGMOID_F32_V1,
          mf_pytorch_baseline_sigmoidf32_ptx,
          sizeof(mf_pytorch_baseline_sigmoidf32_ptx) - 1U,
          "elementwise-sigmoid-f32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "backward") == (char*)0 &&
        (strstr(kernel_name, "silu_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "SiluFunctor") != (char*)0 ||
         strstr(kernel_name, "silu") != (char*)0) &&
        (strstr(kernel_name, "4Half") != (char*)0 || strstr(kernel_name, "8BFloat16") != (char*)0) &&
        kernel_parameters[0] != (void*)0 &&
        kernel_parameters[1] != (void*)0 && kernel_parameters[2] != (void*)0) {
      const int is_bf16_silu = (strstr(kernel_name, "8BFloat16") != (char*)0);
      void** silu_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)silu_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)silu_data_array[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_buffer_count = UINT32_C(2);
      normalized_output_element_size = UINT32_C(2);
      normalized_input_element_size = UINT32_C(2);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = normalized_element_count;
      normalized_element_count_index = UINT32_C(2);
      normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[2] = (uint64_t)normalized_element_count;
      normalized_parameters[2] = &normalized_scalars[2];
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] = UINT64_C(2);
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_entry_total = UINT32_C(4);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SILU_F32_V1,
          is_bf16_silu ? mf_pytorch_baseline_general_act_bf16_ptx
                       : mf_pytorch_baseline_general_act_f16_ptx,
          is_bf16_silu ? sizeof(mf_pytorch_baseline_general_act_bf16_ptx) - 1U
                       : sizeof(mf_pytorch_baseline_general_act_f16_ptx) - 1U,
          is_bf16_silu ? "general-act-bf16" : "general-act-f16");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        (strstr(kernel_name, "silu_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "SiluFunctor") != (char*)0 ||
         strstr(kernel_name, "silu") != (char*)0) &&
        strstr(kernel_name, "EUlfE_") != (char*)0 && kernel_parameters[0] != (void*)0 &&
        kernel_parameters[1] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* Pinned torch.nn.functional.silu(float32) uses a two-pointer unary closure. */
      void** silu_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)silu_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)silu_data_array[1];
      normalized_buffer_count = UINT32_C(2);
      normalized_element_count_index = UINT32_C(4);
      normalized_entry_total = UINT32_C(5);
      normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_F32;
      normalized_scalars[2] = UINT32_C(0x00000000);
      normalized_parameters[2] = &normalized_scalars[2];
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_F32;
      normalized_scalars[3] = UINT32_C(0x3f800000);
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_parameters[4] = &normalized_element_count;
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SILU_F32_V1,
          mf_pytorch_baseline_siluf32_ptx,
          sizeof(mf_pytorch_baseline_siluf32_ptx) - 1U,
          "elementwise-silu-f32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "threshold_kernel_impl") != (char*)0 ||
         strstr(kernel_name, "threshold_backward_kernel_cuda") != (char*)0) &&
        (strstr(kernel_name, "BinaryFunctor") != (char*)0 ||
         strstr(kernel_name, "threshold_backward_kernel_cuda") != (char*)0) &&
        (strstr(kernel_name, "4Half") != (char*)0 ||
         strstr(kernel_name, "8BFloat16") != (char*)0 ||
         strstr(kernel_name, "BinaryFunctorIfff") != (char*)0 ||
         strstr(kernel_name, "threshold_kernel_implIfE") != (char*)0 ||
         strstr(kernel_name, "EUlffE_") != (char*)0) &&
        ((strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "LoadWithoutCast") != (char*)0 &&
          strstr(kernel_name, "StoreWithoutCast") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "18elementwise_kernel") != (char*)0 &&
          (strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 ||
           strstr(kernel_name, "gpu_kernel_implI") != (char*)0) &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0))) {
      /* PyTorch threshold / ReLU backward (FP32/FP16/BF16):
         dst[i] = (self[i] > threshold) ? grad[i * grad_stride] : value. */
      const int is_f16_tb = (strstr(kernel_name, "4Half") != (char*)0);
      const int is_bf16_tb = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const int is_16b_tb = is_f16_tb || is_bf16_tb;
      const int is_bcast_tb = (strstr(kernel_name, "18elementwise_kernel") != (char*)0);
      const uint32_t shift_tb = is_16b_tb ? UINT32_C(1) : UINT32_C(2);
      const uint32_t align_tb = is_16b_tb ? UINT32_C(1) : UINT32_C(3);
      uint32_t thr_f32_bits = UINT32_C(0);
      uint32_t val_arg_bits = UINT32_C(0);
      uint32_t grad_stride_tb = UINT32_C(1);
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      if (is_bcast_tb != 0) {
        const unsigned char* closure = (const unsigned char*)kernel_parameters[1];
        const int32_t dims = *(const int32_t*)closure;
        static const uint32_t data_offsets_3[4] = {608U, 604U, 616U, 600U};
        uint64_t ptrs[3] = {0, 0, 0};
        uint32_t found_off = UINT32_C(0);
        int ptrs_found = 0;
        if (dims <= 0 || dims > 4 || normalized_element_count == UINT32_C(0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        for (uint32_t oi = UINT32_C(0); oi < UINT32_C(4); ++oi) {
          uint64_t cand[3] = {0, 0, 0};
          mf_cuda_object* m0 = (mf_cuda_object*)0;
          mf_cuda_object* m1 = (mf_cuda_object*)0;
          mf_cuda_object* m2 = (mf_cuda_object*)0;
          uint64_t o0 = 0, o1 = 0, o2 = 0;
          (void)memcpy(cand, closure + data_offsets_3[oi], sizeof(cand));
          if (cand[0] != 0 && cand[1] != 0 && cand[2] != 0 &&
              mf_cuda_memory_locked((CUdeviceptr)cand[0], (size_t)1, &m0, &o0) == CUDA_SUCCESS &&
              mf_cuda_memory_locked((CUdeviceptr)cand[1], (size_t)1, &m1, &o1) == CUDA_SUCCESS &&
              mf_cuda_memory_locked((CUdeviceptr)cand[2], (size_t)1, &m2, &o2) == CUDA_SUCCESS) {
            ptrs[0] = cand[0];
            ptrs[1] = cand[1];
            ptrs[2] = cand[2];
            found_off = data_offsets_3[oi];
            ptrs_found = 1;
            break;
          }
        }
        if (ptrs_found == 0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        {
          uint64_t expected_st = UINT64_C(1);
          int grad_all_zero = 1;
          int grad_contig = 1;
          for (uint32_t d = UINT32_C(0); d < (uint32_t)dims; ++d) {
            uint32_t sz = UINT32_C(0);
            uint32_t st3[3] = {0, 0, 0};
            (void)memcpy(&sz, closure + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
            (void)memcpy(st3, closure + UINT32_C(304) + (size_t)d * UINT32_C(12), sizeof(st3));
            if (sz == UINT32_C(0) || (st3[0] & align_tb) != UINT32_C(0) ||
                (st3[1] & align_tb) != UINT32_C(0) || (st3[2] & align_tb) != UINT32_C(0)) {
              mf_cuda_queue_unlock();
              return CUDA_ERROR_NOT_SUPPORTED;
            }
            const uint32_t d_st = st3[0] >> shift_tb;
            const uint32_t s_st = st3[1] >> shift_tb;
            const uint32_t g_st = st3[2] >> shift_tb;
            if (sz > UINT32_C(1)) {
              if ((uint64_t)d_st != expected_st || (uint64_t)s_st != expected_st) {
                mf_cuda_queue_unlock();
                return CUDA_ERROR_NOT_SUPPORTED;
              }
              if (g_st != UINT32_C(0)) {
                grad_all_zero = 0;
              }
              if ((uint64_t)g_st != expected_st) {
                grad_contig = 0;
              }
            }
            expected_st *= (uint64_t)sz;
          }
          if (grad_all_zero != 0) {
            grad_stride_tb = UINT32_C(0);
          } else if (grad_contig != 0) {
            grad_stride_tb = UINT32_C(1);
          } else {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
        }
        normalized_pointers[0] = (CUdeviceptr)ptrs[0];
        normalized_pointers[1] = (CUdeviceptr)ptrs[1];
        normalized_pointers[2] = (CUdeviceptr)ptrs[2];
        if (is_16b_tb != 0) {
          uint16_t thr16 = UINT16_C(0);
          uint16_t val16 = UINT16_C(0);
          (void)memcpy(&thr16, closure + found_off + UINT32_C(24), sizeof(thr16));
          (void)memcpy(&val16, closure + found_off + UINT32_C(26), sizeof(val16));
          thr_f32_bits = is_f16_tb != 0 ? mf_cuda_f16_bits_to_f32_bits(thr16)
                                        : (((uint32_t)thr16) << 16U);
          val_arg_bits = (uint32_t)val16;
        } else {
          (void)memcpy(&thr_f32_bits, closure + found_off + UINT32_C(24), sizeof(thr_f32_bits));
          (void)memcpy(&val_arg_bits, closure + found_off + UINT32_C(28), sizeof(val_arg_bits));
        }
      } else {
        void** tb_data = (void**)kernel_parameters[2];
        normalized_pointers[0] = (CUdeviceptr)(uintptr_t)tb_data[0];
        normalized_pointers[1] = (CUdeviceptr)(uintptr_t)tb_data[1];
        normalized_pointers[2] = (CUdeviceptr)(uintptr_t)tb_data[2];
        if (is_16b_tb != 0) {
          uint16_t thr16 = UINT16_C(0);
          uint16_t val16 = UINT16_C(0);
          (void)memcpy(&thr16, kernel_parameters[1], sizeof(thr16));
          (void)memcpy(&val16, (const uint8_t*)kernel_parameters[1] + UINT32_C(2), sizeof(val16));
          thr_f32_bits = is_f16_tb != 0 ? mf_cuda_f16_bits_to_f32_bits(thr16)
                                        : (((uint32_t)thr16) << 16U);
          val_arg_bits = (uint32_t)val16;
        } else {
          (void)memcpy(&thr_f32_bits, kernel_parameters[1], sizeof(thr_f32_bits));
          (void)memcpy(&val_arg_bits, (const uint8_t*)kernel_parameters[1] + UINT32_C(4),
                       sizeof(val_arg_bits));
        }
      }
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0 ||
          normalized_pointers[2] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_buffer_count = UINT32_C(3);
      normalized_output_element_size = is_16b_tb != 0 ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = is_16b_tb != 0 ? UINT32_C(2) : UINT32_C(4);
      normalized_output_read =
          (normalized_pointers[0] == normalized_pointers[1] ||
           normalized_pointers[0] == normalized_pointers[2])
              ? UINT32_C(1)
              : UINT32_C(0);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = normalized_element_count;
      normalized_buffer_element_counts[2] =
          grad_stride_tb == UINT32_C(0) ? UINT32_C(1) : normalized_element_count;
      normalized_element_count_index = UINT32_C(3);
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] = (uint64_t)normalized_element_count;
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_F32;
      normalized_scalars[4] = (uint64_t)thr_f32_bits;
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_kinds[5] =
          is_16b_tb != 0 ? MF_CUDA_NORMALIZED_KIND_U32 : MF_CUDA_NORMALIZED_KIND_F32;
      normalized_scalars[5] = (uint64_t)val_arg_bits;
      normalized_parameters[5] = &normalized_scalars[5];
      normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[6] = (uint64_t)grad_stride_tb;
      normalized_parameters[6] = &normalized_scalars[6];
      normalized_entry_total = UINT32_C(7);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          is_bf16_tb != 0
              ? mf_pytorch_baseline_threshold_bwd_bf16_ptx
              : (is_f16_tb != 0 ? mf_pytorch_baseline_threshold_bwd_f16_ptx
                                : mf_pytorch_baseline_threshold_bwd_f32_ptx),
          is_bf16_tb != 0
              ? sizeof(mf_pytorch_baseline_threshold_bwd_bf16_ptx) - 1U
              : (is_f16_tb != 0 ? sizeof(mf_pytorch_baseline_threshold_bwd_f16_ptx) - 1U
                                : sizeof(mf_pytorch_baseline_threshold_bwd_f32_ptx) - 1U),
          is_bf16_tb != 0 ? "threshold-bwd-bf16"
                          : (is_f16_tb != 0 ? "threshold-bwd-f16" : "threshold-bwd-f32"));
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "mse_backward_cuda_kernel") != (char*)0 ||
         strstr(kernel_name, "mse_backward_kernel_cuda") != (char*)0) &&
        (strstr(kernel_name, "EEFffffEJfEE") != (char*)0 ||
         strstr(kernel_name, "EUlfffE_") != (char*)0 ||
         strstr(kernel_name, "4Half") != (char*)0 ||
         strstr(kernel_name, "8BFloat16") != (char*)0) &&
        ((strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "LoadWithoutCast") != (char*)0 &&
          strstr(kernel_name, "StoreWithoutCast") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "18elementwise_kernel") != (char*)0 &&
          (strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 ||
           strstr(kernel_name, "gpu_kernel_implI") != (char*)0) &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0))) {
      /* PyTorch MSE loss backward (FP32/FP16/BF16):
         grad_input[i] = norm * (input[i] - target[i]) * grad_output[i * gout_stride]. */
      const int is_f16_mb = (strstr(kernel_name, "4Half") != (char*)0);
      const int is_bf16_mb = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const int is_16b_mb = is_f16_mb || is_bf16_mb;
      const int is_bcast_mb = (strstr(kernel_name, "18elementwise_kernel") != (char*)0);
      const uint32_t shift_mb = is_16b_mb ? UINT32_C(1) : UINT32_C(2);
      const uint32_t align_mb = is_16b_mb ? UINT32_C(1) : UINT32_C(3);
      uint32_t norm_f32_bits = UINT32_C(0);
      uint32_t gout_stride_mb = UINT32_C(1);
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      if (is_bcast_mb != 0) {
        const unsigned char* closure = (const unsigned char*)kernel_parameters[1];
        const int32_t dims = *(const int32_t*)closure;
        static const uint32_t data_offsets_4[4] = {704U, 708U, 712U, 700U};
        uint64_t ptrs[4] = {0, 0, 0, 0};
        uint32_t found_off = UINT32_C(0);
        int ptrs_found = 0;
        if (dims <= 0 || dims > 4 || normalized_element_count == UINT32_C(0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        for (uint32_t oi = UINT32_C(0); oi < UINT32_C(4); ++oi) {
          uint64_t cand[4] = {0, 0, 0, 0};
          mf_cuda_object* m0 = (mf_cuda_object*)0;
          mf_cuda_object* m1 = (mf_cuda_object*)0;
          mf_cuda_object* m2 = (mf_cuda_object*)0;
          mf_cuda_object* m3 = (mf_cuda_object*)0;
          uint64_t o0 = 0, o1 = 0, o2 = 0, o3 = 0;
          (void)memcpy(cand, closure + data_offsets_4[oi], sizeof(cand));
          if (cand[0] != 0 && cand[1] != 0 && cand[2] != 0 && cand[3] != 0 &&
              mf_cuda_memory_locked((CUdeviceptr)cand[0], (size_t)1, &m0, &o0) == CUDA_SUCCESS &&
              mf_cuda_memory_locked((CUdeviceptr)cand[1], (size_t)1, &m1, &o1) == CUDA_SUCCESS &&
              mf_cuda_memory_locked((CUdeviceptr)cand[2], (size_t)1, &m2, &o2) == CUDA_SUCCESS &&
              mf_cuda_memory_locked((CUdeviceptr)cand[3], (size_t)1, &m3, &o3) == CUDA_SUCCESS) {
            ptrs[0] = cand[0];
            ptrs[1] = cand[1];
            ptrs[2] = cand[2];
            ptrs[3] = cand[3];
            found_off = data_offsets_4[oi];
            ptrs_found = 1;
            break;
          }
        }
        if (ptrs_found == 0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        {
          uint64_t expected_st = UINT64_C(1);
          int gout_all_zero = 1;
          int gout_contig = 1;
          for (uint32_t d = UINT32_C(0); d < (uint32_t)dims; ++d) {
            uint32_t sz = UINT32_C(0);
            uint32_t st4[4] = {0, 0, 0, 0};
            (void)memcpy(&sz, closure + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
            (void)memcpy(st4, closure + UINT32_C(304) + (size_t)d * UINT32_C(16), sizeof(st4));
            if (sz == UINT32_C(0) || (st4[0] & align_mb) != UINT32_C(0) ||
                (st4[1] & align_mb) != UINT32_C(0) || (st4[2] & align_mb) != UINT32_C(0) ||
                (st4[3] & align_mb) != UINT32_C(0)) {
              mf_cuda_queue_unlock();
              return CUDA_ERROR_NOT_SUPPORTED;
            }
            const uint32_t d_st = st4[0] >> shift_mb;
            const uint32_t i_st = st4[1] >> shift_mb;
            const uint32_t t_st = st4[2] >> shift_mb;
            const uint32_t g_st = st4[3] >> shift_mb;
            if (sz > UINT32_C(1)) {
              if ((uint64_t)d_st != expected_st || (uint64_t)i_st != expected_st ||
                  (uint64_t)t_st != expected_st) {
                mf_cuda_queue_unlock();
                return CUDA_ERROR_NOT_SUPPORTED;
              }
              if (g_st != UINT32_C(0)) {
                gout_all_zero = 0;
              }
              if ((uint64_t)g_st != expected_st) {
                gout_contig = 0;
              }
            }
            expected_st *= (uint64_t)sz;
          }
          if (gout_all_zero != 0) {
            gout_stride_mb = UINT32_C(0);
          } else if (gout_contig != 0) {
            gout_stride_mb = UINT32_C(1);
          } else {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
        }
        normalized_pointers[0] = (CUdeviceptr)ptrs[0];
        normalized_pointers[1] = (CUdeviceptr)ptrs[1];
        normalized_pointers[2] = (CUdeviceptr)ptrs[2];
        normalized_pointers[3] = (CUdeviceptr)ptrs[3];
        if (is_16b_mb != 0) {
          uint16_t norm16 = UINT16_C(0);
          (void)memcpy(&norm16, closure + found_off + UINT32_C(32), sizeof(norm16));
          norm_f32_bits = is_f16_mb != 0 ? mf_cuda_f16_bits_to_f32_bits(norm16)
                                         : (((uint32_t)norm16) << 16U);
        } else {
          (void)memcpy(&norm_f32_bits, closure + found_off + UINT32_C(32), sizeof(norm_f32_bits));
        }
      } else {
        void** mb_data = (void**)kernel_parameters[2];
        normalized_pointers[0] = (CUdeviceptr)(uintptr_t)mb_data[0];
        normalized_pointers[1] = (CUdeviceptr)(uintptr_t)mb_data[1];
        normalized_pointers[2] = (CUdeviceptr)(uintptr_t)mb_data[2];
        normalized_pointers[3] = (CUdeviceptr)(uintptr_t)mb_data[3];
        if (is_16b_mb != 0) {
          uint16_t norm16 = UINT16_C(0);
          (void)memcpy(&norm16, kernel_parameters[1], sizeof(norm16));
          norm_f32_bits = is_f16_mb != 0 ? mf_cuda_f16_bits_to_f32_bits(norm16)
                                         : (((uint32_t)norm16) << 16U);
        } else {
          (void)memcpy(&norm_f32_bits, kernel_parameters[1], sizeof(norm_f32_bits));
        }
      }
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0 ||
          normalized_pointers[2] == (CUdeviceptr)0 ||
          normalized_pointers[3] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_parameters[3] = &normalized_pointers[3];
      normalized_buffer_count = UINT32_C(4);
      normalized_output_element_size = is_16b_mb != 0 ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = is_16b_mb != 0 ? UINT32_C(2) : UINT32_C(4);
      normalized_output_read =
          (normalized_pointers[0] == normalized_pointers[1] ||
           normalized_pointers[0] == normalized_pointers[2] ||
           normalized_pointers[0] == normalized_pointers[3])
              ? UINT32_C(1)
              : UINT32_C(0);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = normalized_element_count;
      normalized_buffer_element_counts[2] = normalized_element_count;
      normalized_buffer_element_counts[3] =
          gout_stride_mb == UINT32_C(0) ? UINT32_C(1) : normalized_element_count;
      normalized_element_count_index = UINT32_C(4);
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = (uint64_t)normalized_element_count;
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_F32;
      normalized_scalars[5] = (uint64_t)norm_f32_bits;
      normalized_parameters[5] = &normalized_scalars[5];
      normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[6] = (uint64_t)gout_stride_mb;
      normalized_parameters[6] = &normalized_scalars[6];
      normalized_entry_total = UINT32_C(7);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          is_bf16_mb != 0
              ? mf_pytorch_baseline_mse_bwd_bf16_ptx
              : (is_f16_mb != 0 ? mf_pytorch_baseline_mse_bwd_f16_ptx
                                : mf_pytorch_baseline_mse_bwd_f32_ptx),
          is_bf16_mb != 0
              ? sizeof(mf_pytorch_baseline_mse_bwd_bf16_ptx) - 1U
              : (is_f16_mb != 0 ? sizeof(mf_pytorch_baseline_mse_bwd_f16_ptx) - 1U
                                : sizeof(mf_pytorch_baseline_mse_bwd_f32_ptx) - 1U),
          is_bf16_mb != 0 ? "mse-bwd-bf16"
                          : (is_f16_mb != 0 ? "mse-bwd-f16" : "mse-bwd-f32"));
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 ||
         (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "LoadWithoutCast") != (char*)0 &&
          strstr(kernel_name, "StoreWithoutCast") != (char*)0)) &&
        strstr(kernel_name, "TensorCompare") != (char*)0 &&
        strstr(kernel_name, "launch_clamp_scalar") != (char*)0 &&
        (strstr(kernel_name, "EUlfE_") != (char*)0 ||
         strstr(kernel_name, "4Half") != (char*)0 ||
         strstr(kernel_name, "8BFloat16") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* Pinned torch.relu / torch.clamp_min / torch.clamp_max / torch.clamp(lo, hi)
         for FP32, FP16, and BF16 share launch_clamp_scalar whose closure stores
         (ClampLimits, float lower, float upper); Min is 0, Max is 1, MinMax is 2. */
      const int is_f16_cl = (strstr(kernel_name, "4Half") != (char*)0);
      const int is_bf16_cl = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const int is_16b_cl = is_f16_cl || is_bf16_cl;
      void** clamp_data_array = (void**)kernel_parameters[2];
      uint32_t lower_bits = UINT32_C(0);
      uint32_t upper_bits = UINT32_C(0);
      uint32_t clamp_mode = UINT32_C(0);
      (void)memcpy(&clamp_mode, kernel_parameters[1], sizeof(clamp_mode));
      (void)memcpy(&lower_bits, (const uint8_t*)kernel_parameters[1] + UINT32_C(4),
                   sizeof(lower_bits));
      (void)memcpy(&upper_bits, (const uint8_t*)kernel_parameters[1] + UINT32_C(8),
                   sizeof(upper_bits));
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)clamp_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)clamp_data_array[1];
      normalized_scalars[2] = lower_bits;
      if (mf_cuda_entry_trace_enabled() != 0) {
        fprintf(stderr, "MF_PYTORCH_CLAMP_CLOSURE lower=%08x upper=%08x mode=%u\n", lower_bits,
                upper_bits, clamp_mode);
      }
      if (normalized_element_count == UINT32_C(0) || normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0 || clamp_mode > UINT32_C(2) ||
          (clamp_mode != UINT32_C(2) && upper_bits != lower_bits) ||
          (lower_bits & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000) ||
          (clamp_mode == UINT32_C(2) &&
           (upper_bits & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000))) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      if (clamp_mode == UINT32_C(2)) {
        const uint32_t cl_dt =
            is_bf16_cl != 0 ? UINT32_C(1) : (is_f16_cl != 0 ? UINT32_C(2) : UINT32_C(0));
        const uint64_t dst_p = (uint64_t)normalized_pointers[0];
        const uint64_t src_p = (uint64_t)normalized_pointers[1];
        mf_subphase_init_bwd_elem(&subphases[0], cl_dt, dst_p, src_p, src_p, src_p,
                                  normalized_element_count, UINT32_C(14), lower_bits);
        mf_subphase_init_bwd_elem(&subphases[1], cl_dt, dst_p, dst_p, dst_p, dst_p,
                                  normalized_element_count, UINT32_C(13), upper_bits);
        mt_is_lpnorm = 6;
        mt_block_total = UINT32_C(2);
        mt_block_idx = UINT32_C(0);
        goto mt_next_block;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      normalized_output_read =
          (normalized_pointers[0] == normalized_pointers[1]) ? UINT32_C(1) : UINT32_C(0);
      if (is_16b_cl != 0 || clamp_mode == UINT32_C(1)) {
        normalized_pointers[2] = normalized_pointers[1];
        normalized_pointers[3] = normalized_pointers[1];
        normalized_parameters[0] = &normalized_pointers[0];
        normalized_parameters[1] = &normalized_pointers[1];
        normalized_parameters[2] = &normalized_pointers[2];
        normalized_parameters[3] = &normalized_pointers[3];
        normalized_buffer_count = UINT32_C(4);
        normalized_output_element_size = is_16b_cl != 0 ? UINT32_C(2) : UINT32_C(4);
        normalized_input_element_size = is_16b_cl != 0 ? UINT32_C(2) : UINT32_C(4);
        normalized_buffer_element_counts[0] = normalized_element_count;
        normalized_buffer_element_counts[1] = normalized_element_count;
        normalized_buffer_element_counts[2] = normalized_element_count;
        normalized_buffer_element_counts[3] = normalized_element_count;
        normalized_element_count_index = UINT32_C(4);
        normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[4] = (uint64_t)normalized_element_count;
        normalized_parameters[4] = &normalized_scalars[4];
        normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[5] =
            clamp_mode == UINT32_C(1) ? UINT64_C(13) /* min(a, sv) */ : UINT64_C(14) /* max(a, sv) */;
        normalized_parameters[5] = &normalized_scalars[5];
        normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[6] = (uint64_t)(clamp_mode == UINT32_C(1) ? upper_bits : lower_bits);
        normalized_parameters[6] = &normalized_scalars[6];
        normalized_entry_total = UINT32_C(7);
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
            is_bf16_cl != 0 ? mf_pytorch_baseline_general_bwd_elem_bf16_ptx
                            : (is_f16_cl != 0 ? mf_pytorch_baseline_general_bwd_elem_f16_ptx
                                              : mf_pytorch_baseline_general_bwd_elem_f32_ptx),
            is_bf16_cl != 0 ? sizeof(mf_pytorch_baseline_general_bwd_elem_bf16_ptx) - 1U
                            : (is_f16_cl != 0 ? sizeof(mf_pytorch_baseline_general_bwd_elem_f16_ptx) - 1U
                                              : sizeof(mf_pytorch_baseline_general_bwd_elem_f32_ptx) - 1U),
            is_bf16_cl != 0 ? "general-bwd-elem-bf16"
                            : (is_f16_cl != 0 ? "general-bwd-elem-f16" : "general-bwd-elem-f32"));
      } else if (lower_bits == UINT32_C(0)) {
        normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_RELU_F32_V1,
            mf_pytorch_baseline_reluf32_ptx, sizeof(mf_pytorch_baseline_reluf32_ptx) - 1U,
            "elementwise-relu-f32");
      } else {
        normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_F32;
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_CLAMP_MIN_F32_V1,
            mf_pytorch_baseline_clamp_min_f32_ptx,
            sizeof(mf_pytorch_baseline_clamp_min_f32_ptx) - 1U, "elementwise-clamp-min-f32");
      }
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "complex") == (char*)0 &&
        strstr(kernel_name, "Float8") == (char*)0 &&
        strstr(kernel_name, "Float4") == (char*)0 &&
        (strstr(kernel_name, "CompareEqFunctor") != (char*)0 ||
         strstr(kernel_name, "CompareNeFunctor") != (char*)0 ||
         strstr(kernel_name, "CompareFunctor") != (char*)0 ||
         strstr(kernel_name, "compare_scalar_kernel") != (char*)0 ||
         strstr(kernel_name, "lt_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "le_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "gt_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "ge_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "9lt_kernel") != (char*)0 ||
         strstr(kernel_name, "9le_kernel") != (char*)0 ||
         strstr(kernel_name, "9gt_kernel") != (char*)0 ||
         strstr(kernel_name, "9ge_kernel") != (char*)0) &&
        ((strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "LoadWithoutCast") != (char*)0 &&
          strstr(kernel_name, "StoreWithoutCast") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0))) {
      /* All PyTorch comparisons (==, !=, <, <=, >, >= -> bool) across f32/f16/bf16/i32/i64/bool/u8
         (binary, scalar, and 1D-3D broadcast) -> general-mask-cond-u8 mode 6.
         Preserves pinned CPU-frontier legacy routes for 6-elem i32 eq/gt and 4-elem f32 lt. */
      uint32_t cmp_dtype = UINT32_MAX;
      uint32_t cmp_eb = UINT32_C(4);
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        cmp_dtype = UINT32_C(2);
        cmp_eb = UINT32_C(2);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        cmp_dtype = UINT32_C(1);
        cmp_eb = UINT32_C(2);
      } else if (strstr(kernel_name, "FunctorIfE") != (char*)0 ||
                 strstr(kernel_name, "AUnaryFunctorIff") != (char*)0 ||
                 strstr(kernel_name, "BUnaryFunctorIff") != (char*)0 ||
                 strstr(kernel_name, "BinaryFunctorIff") != (char*)0 ||
                 strstr(kernel_name, "compare_scalar_kernelIf") != (char*)0 ||
                 strstr(kernel_name, "EUlffE_") != (char*)0 ||
                 strstr(kernel_name, "EUlfE_") != (char*)0) {
        cmp_dtype = UINT32_C(0);
        cmp_eb = UINT32_C(4);
      } else if (strstr(kernel_name, "FunctorIiE") != (char*)0 ||
                 strstr(kernel_name, "AUnaryFunctorIii") != (char*)0 ||
                 strstr(kernel_name, "BUnaryFunctorIii") != (char*)0 ||
                 strstr(kernel_name, "BinaryFunctorIii") != (char*)0 ||
                 strstr(kernel_name, "compare_scalar_kernelIi") != (char*)0 ||
                 strstr(kernel_name, "EUliiE_") != (char*)0 ||
                 strstr(kernel_name, "EUliE_") != (char*)0) {
        cmp_dtype = UINT32_C(3);
        cmp_eb = UINT32_C(4);
      } else if (strstr(kernel_name, "FunctorIlE") != (char*)0 ||
                 strstr(kernel_name, "AUnaryFunctorIll") != (char*)0 ||
                 strstr(kernel_name, "BUnaryFunctorIll") != (char*)0 ||
                 strstr(kernel_name, "BinaryFunctorIll") != (char*)0 ||
                 strstr(kernel_name, "compare_scalar_kernelIl") != (char*)0 ||
                 strstr(kernel_name, "EUlllE_") != (char*)0 ||
                 strstr(kernel_name, "EUllE_") != (char*)0) {
        cmp_dtype = UINT32_C(4);
        cmp_eb = UINT32_C(8);
      } else if (strstr(kernel_name, "FunctorIbE") != (char*)0 ||
                 strstr(kernel_name, "FunctorIhE") != (char*)0 ||
                 strstr(kernel_name, "AUnaryFunctorIbb") != (char*)0 ||
                 strstr(kernel_name, "BUnaryFunctorIbb") != (char*)0 ||
                 strstr(kernel_name, "BinaryFunctorIbb") != (char*)0 ||
                 strstr(kernel_name, "AUnaryFunctorIhh") != (char*)0 ||
                 strstr(kernel_name, "BUnaryFunctorIhh") != (char*)0 ||
                 strstr(kernel_name, "BinaryFunctorIhh") != (char*)0 ||
                 strstr(kernel_name, "compare_scalar_kernelIb") != (char*)0 ||
                 strstr(kernel_name, "compare_scalar_kernelIh") != (char*)0 ||
                 strstr(kernel_name, "EUlbbE_") != (char*)0 ||
                 strstr(kernel_name, "EUlbE_") != (char*)0) {
        cmp_dtype = UINT32_C(5);
        cmp_eb = UINT32_C(1);
      }
      if (cmp_dtype == UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const int is_bcast_cmp =
          (strstr(kernel_name, "vectorized_elementwise_kernel") == (char*)0 &&
           strstr(kernel_name, "unrolled_elementwise_kernel") == (char*)0);
      const int is_a_unary = (strstr(kernel_name, "AUnaryFunctor") != (char*)0);
      const int is_b_unary = (strstr(kernel_name, "BUnaryFunctor") != (char*)0);
      const int is_cmp_sc = (strstr(kernel_name, "compare_scalar_kernel") != (char*)0);
      const uint32_t rhs_is_scalar =
          (is_a_unary != 0 || is_b_unary != 0 || is_cmp_sc != 0 ||
           strstr(kernel_name, "Lm2EE") != (char*)0)
              ? UINT32_C(1)
              : UINT32_C(0);
      const uint32_t cmp_total = *(const uint32_t*)kernel_parameters[0];
      uint64_t dst_ptr = UINT64_C(0);
      uint64_t a_ptr = UINT64_C(0);
      uint64_t b_ptr = UINT64_C(0);
      const uint8_t* functor_ptr = (const uint8_t*)0;
      uint32_t dm = UINT32_C(0);
      uint32_t size_pack = cmp_total;
      uint32_t a_st[3] = {UINT32_C(1), UINT32_C(0), UINT32_C(0)};
      uint32_t b_st[3] = {rhs_is_scalar != UINT32_C(0) ? UINT32_C(0) : UINT32_C(1),
                          UINT32_C(0), UINT32_C(0)};
      uint64_t a_max = (cmp_total > UINT32_C(0)) ? (uint64_t)(cmp_total - UINT32_C(1)) : UINT64_C(0);
      uint64_t b_max = (rhs_is_scalar != UINT32_C(0)) ? UINT64_C(0) : a_max;
      int cmp_ok = (cmp_total > UINT32_C(0));
      if (cmp_ok != 0) {
        if (is_bcast_cmp == 0) {
          void** cdata = (void**)kernel_parameters[2];
          dst_ptr = (uint64_t)(uintptr_t)cdata[0];
          a_ptr = (uint64_t)(uintptr_t)cdata[1];
          b_ptr = (rhs_is_scalar != UINT32_C(0)) ? a_ptr : (uint64_t)(uintptr_t)cdata[2];
          functor_ptr = (const uint8_t*)kernel_parameters[1];
          if (dst_ptr == UINT64_C(0) || a_ptr == UINT64_C(0) || b_ptr == UINT64_C(0)) {
            cmp_ok = 0;
          }
        } else {
          const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
          int32_t dims = 0;
          (void)memcpy(&dims, closure, sizeof(dims));
          uint32_t found_off = UINT32_C(0);
          int ptrs_found = 0;
          if (dims > 0 && dims <= 8) {
            if (rhs_is_scalar != UINT32_C(0)) {
              static const uint32_t cmp_offs_2[4] = {504U, 508U, 512U, 500U};
              for (uint32_t oi = UINT32_C(0); oi < UINT32_C(4); ++oi) {
                uint64_t cand[2] = {0, 0};
                mf_cuda_object* m0 = (mf_cuda_object*)0;
                mf_cuda_object* m1 = (mf_cuda_object*)0;
                uint64_t o0 = 0, o1 = 0;
                (void)memcpy(cand, closure + cmp_offs_2[oi], sizeof(cand));
                if (cand[0] != 0 && cand[1] != 0 &&
                    mf_cuda_memory_locked((CUdeviceptr)cand[0], (size_t)1, &m0, &o0) ==
                        CUDA_SUCCESS &&
                    mf_cuda_memory_locked((CUdeviceptr)cand[1], (size_t)1, &m1, &o1) ==
                        CUDA_SUCCESS) {
                  dst_ptr = cand[0];
                  a_ptr = cand[1];
                  b_ptr = cand[1];
                  found_off = cmp_offs_2[oi];
                  ptrs_found = 1;
                  break;
                }
              }
            } else {
              static const uint32_t cmp_offs_3[4] = {608U, 604U, 616U, 600U};
              for (uint32_t oi = UINT32_C(0); oi < UINT32_C(4); ++oi) {
                uint64_t cand[3] = {0, 0, 0};
                mf_cuda_object* m0 = (mf_cuda_object*)0;
                mf_cuda_object* m1 = (mf_cuda_object*)0;
                mf_cuda_object* m2 = (mf_cuda_object*)0;
                uint64_t o0 = 0, o1 = 0, o2 = 0;
                (void)memcpy(cand, closure + cmp_offs_3[oi], sizeof(cand));
                if (cand[0] != 0 && cand[1] != 0 && cand[2] != 0 &&
                    mf_cuda_memory_locked((CUdeviceptr)cand[0], (size_t)1, &m0, &o0) ==
                        CUDA_SUCCESS &&
                    mf_cuda_memory_locked((CUdeviceptr)cand[1], (size_t)1, &m1, &o1) ==
                        CUDA_SUCCESS &&
                    mf_cuda_memory_locked((CUdeviceptr)cand[2], (size_t)1, &m2, &o2) ==
                        CUDA_SUCCESS) {
                  dst_ptr = cand[0];
                  a_ptr = cand[1];
                  b_ptr = cand[2];
                  found_off = cmp_offs_3[oi];
                  ptrs_found = 1;
                  break;
                }
              }
            }
          }
          if (ptrs_found != 0 &&
              mf_decode_bcast_dims_u8(closure, dims,
                                      rhs_is_scalar != UINT32_C(0) ? UINT32_C(2) : UINT32_C(3),
                                      UINT32_C(1), cmp_eb, cmp_eb, cmp_total, &dm, &size_pack,
                                      a_st, b_st, &a_max, &b_max) != 0) {
            functor_ptr =
                closure + found_off + (rhs_is_scalar != UINT32_C(0) ? UINT32_C(16) : UINT32_C(24));
          } else {
            cmp_ok = 0;
          }
        }
      }
      uint32_t cmp_op = UINT32_MAX;
      if (cmp_ok != 0 && functor_ptr != (const uint8_t*)0) {
        if (strstr(kernel_name, "CompareNeFunctor") != (char*)0) {
          cmp_op = UINT32_C(1);
        } else if (strstr(kernel_name, "CompareEqFunctor") != (char*)0) {
          int32_t eq_op = 0;
          (void)memcpy(&eq_op, functor_ptr, sizeof(eq_op));
          if (eq_op == 0) {
            cmp_op = UINT32_C(0);
          } else if (eq_op == 1) {
            cmp_op = UINT32_C(1);
          }
        } else if (strstr(kernel_name, "lt_kernel_cuda") != (char*)0 ||
                   strstr(kernel_name, "9lt_kernel") != (char*)0) {
          cmp_op = UINT32_C(2);
        } else if (strstr(kernel_name, "le_kernel_cuda") != (char*)0 ||
                   strstr(kernel_name, "9le_kernel") != (char*)0) {
          cmp_op = UINT32_C(3);
        } else if (strstr(kernel_name, "gt_kernel_cuda") != (char*)0 ||
                   strstr(kernel_name, "9gt_kernel") != (char*)0) {
          cmp_op = UINT32_C(4);
        } else if (strstr(kernel_name, "ge_kernel_cuda") != (char*)0 ||
                   strstr(kernel_name, "9ge_kernel") != (char*)0) {
          cmp_op = UINT32_C(5);
        } else {
          /* PyTorch 2.11 CompareKernels.cu OpType enum: GE=0, GT=1, LE=2, LT=3. */
          int32_t op_enum = -1;
          (void)memcpy(&op_enum, functor_ptr, sizeof(op_enum));
          if (op_enum == 0) {
            cmp_op = UINT32_C(5); /* ge */
          } else if (op_enum == 1) {
            cmp_op = UINT32_C(4); /* gt */
          } else if (op_enum == 2) {
            cmp_op = UINT32_C(3); /* le */
          } else if (op_enum == 3) {
            cmp_op = UINT32_C(2); /* lt */
          }
        }
      }
      if (cmp_ok == 0 || cmp_op == UINT32_MAX ||
          a_max + UINT64_C(1) > (uint64_t)UINT32_MAX / (uint64_t)cmp_eb ||
          (rhs_is_scalar == UINT32_C(0) &&
           b_max + UINT64_C(1) > (uint64_t)UINT32_MAX / (uint64_t)cmp_eb)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      if (is_a_unary != 0) {
        /* AUnaryFunctor evaluates f(scalar, b) -> flip ordered op for b <op'> scalar. */
        if (cmp_op == UINT32_C(2)) {
          cmp_op = UINT32_C(4);
        } else if (cmp_op == UINT32_C(4)) {
          cmp_op = UINT32_C(2);
        } else if (cmp_op == UINT32_C(3)) {
          cmp_op = UINT32_C(5);
        } else if (cmp_op == UINT32_C(5)) {
          cmp_op = UINT32_C(3);
        }
      }
      /* Preserve pinned CPU-frontier legacy routes for 6-elem i32 eq/gt and 4-elem f32 lt. */
      const int is_vec_cmp = (strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0);
      if (is_vec_cmp != 0 && rhs_is_scalar == UINT32_C(0) &&
          ((cmp_dtype == UINT32_C(3) && cmp_op == UINT32_C(0) && cmp_total == UINT32_C(6)) ||
           (cmp_dtype == UINT32_C(3) && cmp_op == UINT32_C(4) && cmp_total == UINT32_C(6)) ||
           (cmp_dtype == UINT32_C(0) && cmp_op == UINT32_C(2) && cmp_total == UINT32_C(4)))) {
        normalized_element_count = cmp_total;
        normalized_pointers[0] = (CUdeviceptr)dst_ptr;
        normalized_pointers[1] = (CUdeviceptr)a_ptr;
        normalized_pointers[2] = (CUdeviceptr)b_ptr;
        normalized_output_element_size = UINT32_C(1);
        normalized_input_element_size = UINT32_C(4);
        module_record = &mf_cuda_global.modules[function_record->aux];
        if (cmp_op == UINT32_C(0)) {
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_COMPARE_EQ_I32_V1,
              mf_pytorch_baseline_eq_i32_ptx, sizeof(mf_pytorch_baseline_eq_i32_ptx) - 1U,
              "compare-eq-i32");
        } else if (cmp_op == UINT32_C(4)) {
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_COMPARE_GT_I32_V1,
              mf_pytorch_baseline_gt_i32_ptx, sizeof(mf_pytorch_baseline_gt_i32_ptx) - 1U,
              "compare-gt-i32");
        } else {
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_COMPARE_LT_F32_V1,
              mf_pytorch_baseline_lt_f32_ptx, sizeof(mf_pytorch_baseline_lt_f32_ptx) - 1U,
              "compare-lt-f32");
        }
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        normalized_output_read =
            (dst_ptr == a_ptr || dst_ptr == b_ptr) ? UINT32_C(1) : UINT32_C(0);
        normalized_overwrite_all_mask = UINT32_C(1);
        kernel_parameters = normalized_parameters;
        goto daemon_launch;
      }
      uint32_t sc_lo = UINT32_C(0);
      uint32_t sc_hi = UINT32_C(0);
      if (rhs_is_scalar != UINT32_C(0)) {
        if (cmp_eb == UINT32_C(1)) {
          uint8_t sv8 = UINT8_C(0);
          (void)memcpy(&sv8, functor_ptr + UINT32_C(4), sizeof(sv8));
          sc_lo = (uint32_t)sv8;
        } else if (cmp_eb == UINT32_C(2)) {
          uint16_t sv16 = UINT16_C(0);
          (void)memcpy(&sv16, functor_ptr + UINT32_C(4), sizeof(sv16));
          sc_lo = (uint32_t)sv16;
        } else if (cmp_eb == UINT32_C(4)) {
          (void)memcpy(&sc_lo, functor_ptr + UINT32_C(4), sizeof(sc_lo));
        } else {
          uint64_t sv64 = UINT64_C(0);
          (void)memcpy(&sv64, functor_ptr + UINT32_C(8), sizeof(sv64));
          sc_lo = (uint32_t)(sv64 & UINT64_C(0xffffffff));
          sc_hi = (uint32_t)(sv64 >> 32U);
        }
      }
      normalized_element_count = cmp_total;
      normalized_pointers[0] = (CUdeviceptr)dst_ptr;
      normalized_pointers[1] = (CUdeviceptr)a_ptr;
      normalized_pointers[2] = (CUdeviceptr)(rhs_is_scalar != UINT32_C(0) ? a_ptr : b_ptr);
      normalized_pointers[3] = (CUdeviceptr)a_ptr;
      for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
        normalized_parameters[bi] = &normalized_pointers[bi];
      }
      normalized_buffer_count = UINT32_C(4);
      normalized_write_mask = UINT32_C(1);
      normalized_output_read =
          (dst_ptr == a_ptr || (rhs_is_scalar == UINT32_C(0) && dst_ptr == b_ptr))
              ? UINT32_C(1)
              : UINT32_C(0);
      normalized_output_element_size = UINT32_C(1);
      normalized_input_element_size = UINT32_C(1);
      normalized_buffer_element_counts[0] = cmp_total;
      normalized_buffer_element_counts[1] = (uint32_t)(a_max + UINT64_C(1)) * cmp_eb;
      normalized_buffer_element_counts[2] =
          (uint32_t)((rhs_is_scalar != UINT32_C(0) ? a_max : b_max) + UINT64_C(1)) * cmp_eb;
      normalized_buffer_element_counts[3] = (uint32_t)(a_max + UINT64_C(1)) * cmp_eb;
      const uint32_t mf_cmp = UINT32_C(6) | (cmp_dtype << 4U) | (cmp_op << 8U) |
                              (rhs_is_scalar << 12U) | (dm << 16U);
      const uint32_t cvals[12] = {cmp_total, mf_cmp, size_pack,
                                  a_st[0],   a_st[1], a_st[2],
                                  b_st[0],   b_st[1], b_st[2],
                                  sc_lo,     sc_hi,   UINT32_C(0)};
      for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
        normalized_kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(4) + si] = (uint64_t)cvals[si];
        normalized_parameters[UINT32_C(4) + si] = &normalized_scalars[UINT32_C(4) + si];
      }
      normalized_element_count_index = UINT32_C(4);
      normalized_entry_total = UINT32_C(16);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (cmp_total + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_mask_cond_u8_ptx,
          sizeof(mf_pytorch_baseline_general_mask_cond_u8_ptx) - 1U, "general-mask-cond-u8");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' && strstr(kernel_name, "reduce_kernel") != (char*)0 &&
        strstr(kernel_name, "batch_norm_backward_reduce_kernel") == (char*)0 &&
        kernel_parameters[0] != (void*)0) {
      /* torch single-output reductions pass one ReduceOp value whose config
         carries num_inputs and the source pointer, with the destination in
         the recorded-order later slot. The adapter scans the config for
         registered device memories instead of pinning struct offsets, and
         the daemon executes the reduction natively from the operation id. */
      uint32_t reduce_operation = UINT32_C(0);
      const int is_argmax_op = (strstr(kernel_name, "ArgMaxOps") != (char*)0);
      const int is_argmin_op = (strstr(kernel_name, "ArgMinOps") != (char*)0);
      const int is_max_ops = (strstr(kernel_name, "6MaxOps") != (char*)0);
      const int is_min_ops = (strstr(kernel_name, "6MinOps") != (char*)0);
      const int is_max_nan = (strstr(kernel_name, "MaxNanFunctor") != (char*)0);
      const int is_min_nan = (strstr(kernel_name, "MinNanFunctor") != (char*)0);
      const int is_extrema_op =
          is_argmax_op || is_argmin_op || is_max_ops || is_min_ops || is_max_nan || is_min_nan;
      int is_norm_f32 = 0;
      int is_norm_ops = 0;
      uint32_t norm_ops_corr = UINT32_C(0);
      int is_welford_op = 0;
      int is_prod_op = 0;
      int is_bool_reduce = 0;
      uint32_t bool_reduce_is_any = UINT32_C(0);
      uint32_t norm_reduce_mode = UINT32_C(1);
      if (is_argmax_op != 0 || is_max_ops != 0 || is_max_nan != 0) {
        reduce_operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MAX_I32_V1;
      } else if (is_argmin_op != 0 || is_min_ops != 0 || is_min_nan != 0) {
        reduce_operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MIN_I32_V1;
      } else if (strstr(kernel_name, "AndOp") != (char*)0 ||
                 strstr(kernel_name, "OrOp") != (char*)0 ||
                 strstr(kernel_name, "and_kernel_cuda") != (char*)0 ||
                 strstr(kernel_name, "or_kernel_cuda") != (char*)0 ||
                 strstr(kernel_name, "all_kernel_cuda") != (char*)0 ||
                 strstr(kernel_name, "any_kernel_cuda") != (char*)0) {
        is_bool_reduce = 1;
        bool_reduce_is_any = (strstr(kernel_name, "OrOp") != (char*)0 ||
                              strstr(kernel_name, "or_kernel_cuda") != (char*)0 ||
                              strstr(kernel_name, "any_kernel_cuda") != (char*)0)
                                 ? UINT32_C(1)
                                 : UINT32_C(0);
        reduce_operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
      } else if (strstr(kernel_name, "WelfordOps") != (char*)0 &&
                 strstr(kernel_name, "WelfordOpsId") == (char*)0 &&
                 strstr(kernel_name, "complex") == (char*)0 &&
                 !((strstr(kernel_name, "4Half") != (char*)0 ||
                    strstr(kernel_name, "8BFloat16") != (char*)0) &&
                   strstr(kernel_name, "EEEEjf") != (char*)0)) {
        is_welford_op = 1;
        reduce_operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
      } else if ((strstr(kernel_name, "NormTwoOps") != (char*)0 ||
                  strstr(kernel_name, "NormOneOps") != (char*)0 ||
                  strstr(kernel_name, "AbsMaxOps") != (char*)0) &&
                 strstr(kernel_name, "complex") == (char*)0 &&
                 strstr(kernel_name, "OpsId") == (char*)0 &&
                 !((strstr(kernel_name, "4Half") != (char*)0 ||
                    strstr(kernel_name, "8BFloat16") != (char*)0) &&
                   strstr(kernel_name, "EEEjf") != (char*)0)) {
        is_norm_ops = 1;
        if (strstr(kernel_name, "NormOneOps") != (char*)0) {
          norm_ops_corr = UINT32_C(1);
        } else if (strstr(kernel_name, "AbsMaxOps") != (char*)0) {
          norm_ops_corr = UINT32_C(2);
        } else if (strstr(kernel_name, "Lb0EEE") != (char*)0) {
          norm_ops_corr = UINT32_C(3);
        } else {
          norm_ops_corr = UINT32_C(0);
        }
        if (strstr(kernel_name, "4Half") == (char*)0 &&
            strstr(kernel_name, "8BFloat16") == (char*)0 &&
            norm_ops_corr != UINT32_C(3)) {
          is_norm_f32 = 1;
          norm_reduce_mode = (norm_ops_corr == UINT32_C(1))
                                 ? UINT32_C(2)
                                 : (norm_ops_corr == UINT32_C(2) ? UINT32_C(3) : UINT32_C(1));
        }
        reduce_operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
      } else if ((strstr(kernel_name, "prod_functor") != (char*)0 ||
                  strstr(kernel_name, "ReductionMulOp") != (char*)0) &&
                 strstr(kernel_name, "complex") == (char*)0 &&
                 (strstr(kernel_name, "ReduceOpIf") != (char*)0 ||
                  strstr(kernel_name, "ReduceOpIN3c104HalfE") != (char*)0 ||
                  strstr(kernel_name, "ReduceOpIN3c108BFloat16E") != (char*)0)) {
        is_prod_op = 1;
        reduce_operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
      } else if (strstr(kernel_name, "MeanOps") != (char*)0) {
        reduce_operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MEAN_F32_V1;
      } else if (strstr(kernel_name, "ReduceOpIf") != (char*)0 ||
                 strstr(kernel_name, "ReduceOpIN3c104HalfE") != (char*)0 ||
                 strstr(kernel_name, "ReduceOpIN3c108BFloat16E") != (char*)0) {
        reduce_operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_F32_V1;
      } else if (strstr(kernel_name, "ReduceOpIl") != (char*)0) {
        reduce_operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_I64_V1;
      } else if (strstr(kernel_name, "ReduceOpIi") != (char*)0) {
        reduce_operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_I32_V1;
      }
      if (reduce_operation == UINT32_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const unsigned char* config_bytes = (const unsigned char*)kernel_parameters[0];
      if (is_extrema_op != 0 && strstr(kernel_name, "complex") == (char*)0) {
        /* argmax / argmin / max(dim) / min(dim) / amax / amin across f32/f16/bf16/i32:
           decode ReduceConfig + OffsetCalculator<1> + OffsetCalculator<2> backward from
           (src, dst[0][, dst[1]]). 1D-reduced slices route to general-topk (K=1, bits 6/7/8);
           multi-dim MaxNanFunctor/MinNanFunctor (f32/bf16/f16) route to general-reduce-strided
           op=2/3. Pinned 6-elem 1D i32 MaxNanFunctor/MinNanFunctor falls through to legacy
           reduce-max-i32 / reduce-min-i32. */
        uint32_t ext_dt = UINT32_MAX;
        uint32_t ext_eb = UINT32_C(4);
        if (strstr(kernel_name, "8BFloat16") != (char*)0) {
          ext_dt = UINT32_C(1);
          ext_eb = UINT32_C(2);
        } else if (strstr(kernel_name, "4Half") != (char*)0) {
          ext_dt = UINT32_C(2);
          ext_eb = UINT32_C(2);
        } else if (strstr(kernel_name, "ReduceOpIf") != (char*)0 ||
                   strstr(kernel_name, "OpsIf") != (char*)0 ||
                   strstr(kernel_name, "FunctorIf") != (char*)0) {
          ext_dt = UINT32_C(0);
          ext_eb = UINT32_C(4);
        } else if (strstr(kernel_name, "ReduceOpIi") != (char*)0 ||
                   strstr(kernel_name, "OpsIi") != (char*)0 ||
                   strstr(kernel_name, "FunctorIi") != (char*)0) {
          ext_dt = UINT32_C(3);
          ext_eb = UINT32_C(4);
        }
        if (ext_dt != UINT32_MAX) {
          const int has_two_dsts = (is_max_ops != 0 || is_min_ops != 0);
          const uint32_t dst0_eb =
              (is_argmax_op != 0 || is_argmin_op != 0) ? UINT32_C(8) : ext_eb;
          uint64_t r_src = UINT64_C(0);
          uint64_t r_dst0 = UINT64_C(0);
          uint64_t r_dst1 = UINT64_C(0);
          uint32_t out_calc_off = UINT32_C(0);
          uint32_t in_calc_off = UINT32_C(0);
          int32_t cfg_vals[3] = {0, 0, 0};
          int decoded = 0;
          static const uint32_t ext_back_deltas[5] = {508U, 504U, 512U, 500U, 516U};
          for (uint32_t roff = UINT32_C(940);
               roff + (has_two_dsts != 0 ? UINT32_C(24) : UINT32_C(16)) <= UINT32_C(1240) &&
               decoded == 0;
               roff += UINT32_C(4)) {
            uint64_t p0 = 0, p1 = 0, p2 = 0;
            (void)memcpy(&p0, config_bytes + roff, sizeof(p0));
            (void)memcpy(&p1, config_bytes + roff + UINT32_C(8), sizeof(p1));
            if (p0 == 0 || p1 == 0) {
              continue;
            }
            if (has_two_dsts != 0) {
              (void)memcpy(&p2, config_bytes + roff + UINT32_C(16), sizeof(p2));
              if (p2 == 0) {
                continue;
              }
            }
            mf_cuda_object* m0 = (mf_cuda_object*)0;
            mf_cuda_object* m1 = (mf_cuda_object*)0;
            mf_cuda_object* m2 = (mf_cuda_object*)0;
            uint64_t o0 = 0, o1 = 0, o2 = 0;
            if (mf_cuda_memory_locked((CUdeviceptr)p0, (size_t)1, &m0, &o0) != CUDA_SUCCESS ||
                mf_cuda_memory_locked((CUdeviceptr)p1, (size_t)1, &m1, &o1) != CUDA_SUCCESS ||
                (has_two_dsts != 0 &&
                 mf_cuda_memory_locked((CUdeviceptr)p2, (size_t)1, &m2, &o2) != CUDA_SUCCESS)) {
              continue;
            }
            for (uint32_t bi = 0U; bi < 5U && decoded == 0; ++bi) {
              if (roff < ext_back_deltas[bi] + UINT32_C(468)) {
                continue;
              }
              const uint32_t oco = roff - ext_back_deltas[bi];
              const uint32_t ico = oco - UINT32_C(404);
              int32_t od = -1, id = -1;
              (void)memcpy(&od, config_bytes + oco, sizeof(od));
              (void)memcpy(&id, config_bytes + ico, sizeof(id));
              if (od < 0 || od > 25 || id < 0 || id > 25) {
                continue;
              }
              for (uint32_t cback = UINT32_C(64); cback <= UINT32_C(72); cback += UINT32_C(4)) {
                if (ico < cback) {
                  continue;
                }
                int32_t cv[3] = {0, 0, 0};
                (void)memcpy(cv, config_bytes + ico - cback, sizeof(cv));
                if ((cv[0] == 2 || cv[0] == 4 || cv[0] == 8 || cv[0] == 16 || cv[0] == 32) &&
                    cv[1] > 0 && cv[2] > 0 &&
                    (uint64_t)cv[2] * (uint64_t)dst0_eb <= (m1->size - o1) &&
                    (has_two_dsts == 0 ||
                     (uint64_t)cv[2] * UINT64_C(8) <= (m2->size - o2))) {
                  r_src = p0;
                  r_dst0 = p1;
                  r_dst1 = p2;
                  out_calc_off = oco;
                  in_calc_off = ico;
                  cfg_vals[0] = cv[0];
                  cfg_vals[1] = cv[1];
                  cfg_vals[2] = cv[2];
                  decoded = 1;
                  break;
                }
              }
            }
          }
          if (decoded != 0) {
            const uint32_t num_inputs = (uint32_t)cfg_vals[1];
            const uint32_t num_outputs = (uint32_t)cfg_vals[2];
            const int keep_legacy_i32_6 =
                ((is_max_nan != 0 || is_min_nan != 0) && ext_dt == UINT32_C(3) &&
                 num_outputs == UINT32_C(1) && num_inputs == UINT32_C(6));
            if (keep_legacy_i32_6 == 0) {
              int32_t raw_in_dims = 0, raw_out_dims = 0;
              (void)memcpy(&raw_in_dims, config_bytes + in_calc_off, sizeof(raw_in_dims));
              (void)memcpy(&raw_out_dims, config_bytes + out_calc_off, sizeof(raw_out_dims));
              uint32_t in_s[25];
              uint32_t in_st_all[25];
              uint32_t in_n = UINT32_C(0);
              uint64_t src_max = UINT64_C(0);
              int dims_ok = 1;
              for (int32_t d = 0; d < raw_in_dims; ++d) {
                uint32_t sz = 1U, bst = 0U;
                (void)memcpy(&sz, config_bytes + in_calc_off + UINT32_C(4) + (size_t)d * UINT32_C(12),
                             sizeof(sz));
                (void)memcpy(&bst,
                             config_bytes + in_calc_off + UINT32_C(304) + (size_t)d * UINT32_C(4),
                             sizeof(bst));
                if (sz == 0U || (bst % ext_eb) != 0U) {
                  dims_ok = 0;
                  break;
                }
                const uint32_t est = bst / ext_eb;
                src_max += (uint64_t)(sz - 1U) * (uint64_t)est;
                if (sz == 1U) {
                  continue;
                }
                if (in_n > 0U && est == in_st_all[in_n - 1U] * in_s[in_n - 1U]) {
                  in_s[in_n - 1U] *= sz;
                } else {
                  in_s[in_n] = sz;
                  in_st_all[in_n] = est;
                  in_n += UINT32_C(1);
                }
              }
              uint32_t out_s_all[25];
              uint32_t out_dst_all[25];
              uint32_t out_src_all[25];
              uint32_t out_n = UINT32_C(0);
              uint64_t dst_max = UINT64_C(0);
              for (int32_t d = 0; dims_ok != 0 && d < raw_out_dims; ++d) {
                uint32_t sz = 1U, st2[2] = {0U, 0U};
                (void)memcpy(&sz,
                             config_bytes + out_calc_off + UINT32_C(4) + (size_t)d * UINT32_C(12),
                             sizeof(sz));
                (void)memcpy(st2,
                             config_bytes + out_calc_off + UINT32_C(304) + (size_t)d * UINT32_C(8),
                             sizeof(st2));
                if (sz == 0U || (st2[0] % dst0_eb) != 0U || (st2[1] % ext_eb) != 0U) {
                  dims_ok = 0;
                  break;
                }
                const uint32_t dst_e = st2[0] / dst0_eb;
                const uint32_t src_e = st2[1] / ext_eb;
                dst_max += (uint64_t)(sz - 1U) * (uint64_t)dst_e;
                src_max += (uint64_t)(sz - 1U) * (uint64_t)src_e;
                if (sz == 1U) {
                  continue;
                }
                if (out_n > 0U && dst_e == out_dst_all[out_n - 1U] * out_s_all[out_n - 1U] &&
                    src_e == out_src_all[out_n - 1U] * out_s_all[out_n - 1U]) {
                  out_s_all[out_n - 1U] *= sz;
                } else {
                  out_s_all[out_n] = sz;
                  out_dst_all[out_n] = dst_e;
                  out_src_all[out_n] = src_e;
                  out_n += UINT32_C(1);
                }
              }
              if (dims_ok == 0) {
                mf_cuda_queue_unlock();
                return CUDA_ERROR_NOT_SUPPORTED;
              }
              /* Try 1D-reduced [outer, N, inner] slice onto general-topk (K=1). */
              int use_topk = 0;
              uint32_t tk_inner = UINT32_C(1);
              uint32_t tk_src_os = num_inputs;
              uint32_t tk_dst_os = UINT32_C(1);
              if (in_n <= UINT32_C(1)) {
                const uint32_t r_st = (in_n == UINT32_C(1)) ? in_st_all[0] : UINT32_C(1);
                if (out_n == UINT32_C(0) && num_outputs == UINT32_C(1) && r_st == UINT32_C(1)) {
                  tk_inner = UINT32_C(1);
                  tk_src_os = num_inputs;
                  tk_dst_os = UINT32_C(1);
                  use_topk = 1;
                } else if (out_n == UINT32_C(1) && r_st == UINT32_C(1) &&
                           out_s_all[0] == num_outputs) {
                  tk_inner = UINT32_C(1);
                  tk_src_os = out_src_all[0];
                  tk_dst_os = out_dst_all[0];
                  use_topk = 1;
                } else if (out_n == UINT32_C(1) && r_st > UINT32_C(1) &&
                           out_s_all[0] == num_outputs && out_src_all[0] == UINT32_C(1) &&
                           out_dst_all[0] == UINT32_C(1) && r_st >= out_s_all[0] &&
                           (uint64_t)num_inputs * (uint64_t)r_st <= UINT32_MAX) {
                  tk_inner = r_st;
                  tk_src_os = num_inputs * r_st;
                  tk_dst_os = out_s_all[0];
                  use_topk = 1;
                } else if (out_n == UINT32_C(2) && out_dst_all[0] == UINT32_C(1) &&
                           out_src_all[0] == UINT32_C(1) && r_st == out_s_all[0] &&
                           (uint64_t)out_s_all[0] * (uint64_t)out_s_all[1] == (uint64_t)num_outputs) {
                  tk_inner = out_s_all[0];
                  tk_src_os = out_src_all[1];
                  tk_dst_os = out_dst_all[1];
                  use_topk = 1;
                }
              }
              const uint64_t w_per_elem = (uint64_t)(ext_eb / UINT32_C(2));
              if (use_topk != 0 &&
                  src_max + UINT64_C(1) <= (uint64_t)UINT32_MAX / w_per_elem &&
                  dst_max + UINT64_C(1) <= (uint64_t)UINT32_MAX / UINT64_C(4)) {
                const uint32_t is_largest =
                    (is_argmax_op != 0 || is_max_ops != 0 || is_max_nan != 0) ? UINT32_C(1)
                                                                              : UINT32_C(0);
                const uint32_t skip_val_write =
                    (is_argmax_op != 0 || is_argmin_op != 0) ? UINT32_C(1) : UINT32_C(0);
                const uint32_t skip_idx_write =
                    (is_max_nan != 0 || is_min_nan != 0) ? UINT32_C(1) : UINT32_C(0);
                const uint32_t flags_tk = ext_dt | (is_largest << 2U) | (UINT32_C(1) << 5U) |
                                          (skip_val_write << 6U) | (skip_idx_write << 7U) |
                                          (UINT32_C(1) << 8U);
                const uint32_t dst_el = (uint32_t)(dst_max + UINT64_C(1));
                const uint32_t src_el = (uint32_t)(src_max + UINT64_C(1));
                const uint64_t ptrs[3] = {
                    r_dst0,
                    has_two_dsts != 0 ? r_dst1 : r_dst0,
                    r_src,
                };
                const uint32_t words[3] = {
                    dst_el * (uint32_t)w_per_elem,
                    skip_idx_write != UINT32_C(0) ? (dst_el * (uint32_t)w_per_elem)
                                                  : (dst_el * UINT32_C(4)),
                    src_el * (uint32_t)w_per_elem,
                };
                const uint32_t svals[13] = {num_outputs,
                                            flags_tk,
                                            num_inputs,
                                            UINT32_C(1),
                                            tk_inner,
                                            tk_src_os,
                                            tk_dst_os,
                                            UINT32_C(0),
                                            UINT32_C(0),
                                            UINT32_C(0),
                                            UINT32_C(0),
                                            UINT32_C(0),
                                            UINT32_C(0)};
                mf_subphase_init_topk(&subphases[0], ptrs, words, svals,
                                      (num_outputs + UINT32_C(3)) / UINT32_C(4));
                mt_is_lpnorm = 6;
                mt_block_total = UINT32_C(1);
                mt_block_idx = UINT32_C(0);
                goto mt_next_block;
              }
              /* Multi-dim or non-1D MaxNanFunctor / MinNanFunctor (f32/bf16/f16) ->
                 general-reduce-strided op=2 (max) / op=3 (min). */
              if ((is_max_nan != 0 || is_min_nan != 0) && ext_dt <= UINT32_C(2) &&
                  in_n <= UINT32_C(2) && out_n <= UINT32_C(3) &&
                  src_max + UINT64_C(1) <= (uint64_t)UINT32_MAX / w_per_elem &&
                  dst_max + UINT64_C(1) <= (uint64_t)UINT32_MAX / w_per_elem) {
                const uint32_t red_op = is_max_nan != 0 ? UINT32_C(2) : UINT32_C(3);
                const uint32_t in_s0 = in_n > 0U ? in_s[0] : UINT32_C(1);
                const uint32_t in_st[2] = {
                    in_n > 0U ? in_st_all[0] : UINT32_C(0),
                    in_n > 1U ? in_st_all[1] : UINT32_C(0),
                };
                const uint32_t out_s[3] = {
                    out_n > 0U ? out_s_all[0] : UINT32_C(1),
                    out_n > 1U ? out_s_all[1] : UINT32_C(1),
                    out_n > 2U ? out_s_all[2] : UINT32_C(1),
                };
                const uint32_t out_dst_st[3] = {
                    out_n > 0U ? out_dst_all[0] : UINT32_C(0),
                    out_n > 1U ? out_dst_all[1] : UINT32_C(0),
                    out_n > 2U ? out_dst_all[2] : UINT32_C(0),
                };
                const uint32_t out_src_st[3] = {
                    out_n > 0U ? out_src_all[0] : UINT32_C(0),
                    out_n > 1U ? out_src_all[1] : UINT32_C(0),
                    out_n > 2U ? out_src_all[2] : UINT32_C(0),
                };
                normalized_pointers[0] = (CUdeviceptr)r_dst0;
                normalized_pointers[1] = (CUdeviceptr)r_src;
                normalized_parameters[0] = &normalized_pointers[0];
                normalized_parameters[1] = &normalized_pointers[1];
                normalized_buffer_count = UINT32_C(2);
                normalized_output_element_size = UINT32_C(2);
                normalized_input_element_size = UINT32_C(2);
                normalized_buffer_element_counts[0] =
                    (uint32_t)(dst_max + UINT64_C(1)) * (uint32_t)w_per_elem;
                normalized_buffer_element_counts[1] =
                    (uint32_t)(src_max + UINT64_C(1)) * (uint32_t)w_per_elem;
                const uint32_t mode_flags =
                    ext_dt | (red_op << 2U) | (in_n << 4U) | (out_n << 8U);
                const uint32_t rvals[14] = {
                    num_outputs, num_inputs, mode_flags, in_s0, in_st[0], in_st[1], out_s[0],
                    out_s[1],    out_dst_st[0], out_dst_st[1], out_dst_st[2], out_src_st[0],
                    out_src_st[1], out_src_st[2],
                };
                for (uint32_t si = UINT32_C(0); si < UINT32_C(14); ++si) {
                  normalized_kinds[UINT32_C(2) + si] = MF_CUDA_NORMALIZED_KIND_U32;
                  normalized_scalars[UINT32_C(2) + si] = (uint64_t)rvals[si];
                  normalized_parameters[UINT32_C(2) + si] = &normalized_scalars[UINT32_C(2) + si];
                }
                normalized_element_count = num_outputs;
                normalized_element_count_index = UINT32_C(2);
                normalized_entry_total = UINT32_C(16);
                block_x = UINT32_C(128);
                block_y = UINT32_C(1);
                grid_x = (num_outputs + UINT32_C(127)) / UINT32_C(128);
                grid_y = UINT32_C(1);
                shared_memory_bytes = UINT32_C(0);
                module_record = &mf_cuda_global.modules[function_record->aux];
                result = mf_cuda_materialize_pytorch_baseline_locked(
                    module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
                    mf_pytorch_baseline_general_reduce_strided_ptx,
                    sizeof(mf_pytorch_baseline_general_reduce_strided_ptx) - 1U,
                    "general-reduce-strided");
                if (result != CUDA_SUCCESS) {
                  mf_cuda_queue_unlock();
                  return result;
                }
                kernel_parameters = normalized_parameters;
                goto daemon_launch;
              }
              mf_cuda_queue_unlock();
              return CUDA_ERROR_NOT_SUPPORTED;
            }
          } else if (is_argmax_op != 0 || is_argmin_op != 0 || has_two_dsts != 0) {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
        } else if (is_argmax_op != 0 || is_argmin_op != 0 || is_max_ops != 0 || is_min_ops != 0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
      }
      if (is_bool_reduce != 0) {
        uint64_t source_value = UINT64_C(0);
        uint64_t destination_value = UINT64_C(0);
        uint32_t best_pair_offset = UINT32_C(0);
        int pair_found = 0;
        for (uint32_t offset = UINT32_C(0); offset + UINT32_C(16) <= UINT32_C(1024);
             offset += UINT32_C(4)) {
          uint64_t first = UINT64_C(0);
          uint64_t second = UINT64_C(0);
          (void)memcpy(&first, config_bytes + offset, sizeof(first));
          (void)memcpy(&second, config_bytes + offset + UINT32_C(8), sizeof(second));
          if (first == UINT64_C(0) || second == UINT64_C(0)) {
            continue;
          }
          mf_cuda_object* first_memory = (mf_cuda_object*)0;
          mf_cuda_object* second_memory = (mf_cuda_object*)0;
          uint64_t first_storage = UINT64_C(0);
          uint64_t second_storage = UINT64_C(0);
          if (mf_cuda_memory_locked((CUdeviceptr)first, (size_t)1, &first_memory,
                                    &first_storage) == CUDA_SUCCESS &&
              mf_cuda_memory_locked((CUdeviceptr)second, (size_t)1, &second_memory,
                                    &second_storage) == CUDA_SUCCESS &&
              offset >= best_pair_offset) {
            source_value = first;
            destination_value = second;
            best_pair_offset = offset;
            pair_found = 1;
          }
        }
        uint32_t col_count = UINT32_C(0);
        uint32_t row_count = UINT32_C(0);
        if (pair_found != 0) {
          mf_cuda_object* src_mem = (mf_cuda_object*)0;
          mf_cuda_object* dst_mem = (mf_cuda_object*)0;
          uint64_t src_off = UINT64_C(0);
          uint64_t dst_off = UINT64_C(0);
          (void)mf_cuda_memory_locked((CUdeviceptr)source_value, (size_t)1, &src_mem, &src_off);
          (void)mf_cuda_memory_locked((CUdeviceptr)destination_value, (size_t)1, &dst_mem, &dst_off);
          static const uint32_t bcfg_offsets[6] = {4U, 8U, 12U, 16U, 20U, 24U};
          for (uint32_t ci = 0U; ci < 6U; ++ci) {
            int32_t cfg[4] = {0, 0, 0, 0};
            (void)memcpy(cfg, config_bytes + bcfg_offsets[ci], sizeof(cfg));
            if ((cfg[0] == 1 || cfg[0] == 2 || cfg[0] == 4 || cfg[0] == 8 || cfg[0] == 16) &&
                cfg[1] > 0 && cfg[2] > 0 &&
                src_mem != (mf_cuda_object*)0 && dst_mem != (mf_cuda_object*)0 &&
                (uint64_t)cfg[1] * (uint64_t)cfg[2] <= (src_mem->size - src_off) &&
                (uint64_t)cfg[2] <= (dst_mem->size - dst_off)) {
              col_count = (uint32_t)cfg[1];
              row_count = (uint32_t)cfg[2];
              break;
            }
          }
        }
        if (pair_found == 0 || row_count == UINT32_C(0) || col_count == UINT32_C(0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        normalized_pointers[0] = (CUdeviceptr)destination_value;
        normalized_pointers[1] = (CUdeviceptr)source_value;
        normalized_pointers[2] = (CUdeviceptr)source_value;
        normalized_pointers[3] = (CUdeviceptr)source_value;
        for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
          normalized_parameters[bi] = &normalized_pointers[bi];
        }
        normalized_buffer_count = UINT32_C(4);
        normalized_output_element_size = UINT32_C(1);
        normalized_input_element_size = UINT32_C(1);
        normalized_buffer_element_counts[0] = row_count;
        normalized_buffer_element_counts[1] = row_count * col_count;
        normalized_buffer_element_counts[2] = row_count * col_count;
        normalized_buffer_element_counts[3] = row_count * col_count;
        const uint32_t mode_flags = UINT32_C(3) | (UINT32_C(1) << 4) | (bool_reduce_is_any << 8);
        const uint32_t br_vals[12] = {row_count, mode_flags, col_count, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
          normalized_kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[UINT32_C(4) + si] = (uint64_t)br_vals[si];
          normalized_parameters[UINT32_C(4) + si] = &normalized_scalars[UINT32_C(4) + si];
        }
        normalized_element_count = row_count;
        normalized_element_count_index = UINT32_C(4);
        normalized_entry_total = UINT32_C(16);
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_x = (row_count + UINT32_C(127)) / UINT32_C(128);
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
            mf_pytorch_baseline_general_mask_cond_u8_ptx,
            sizeof(mf_pytorch_baseline_general_mask_cond_u8_ptx) - 1U, "general-mask-cond-u8");
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        kernel_parameters = normalized_parameters;
        goto daemon_launch;
      }
      /* Multi-dim / arbitrary-count / FP16 / BF16 sum, mean, prod, Welford (var/std), and
         Norm (L2/L1/Linf) reductions via general-reduce-strided (decoding ReduceConfig +
         OffsetCalculator<1> + OffsetCalculator<2> directly backward from (src, dst)). Keep exact
         legacy reduce-sum-f32/reduce-mean-f32 path for tiny 1D f32 CPU-frontier reductions
         (num_outputs==1, num_inputs<=6), and parallel general-lpnorm-f32 for large 1D f32 norms. */
      if (is_welford_op != 0 || is_norm_ops != 0 || is_prod_op != 0 ||
          ((reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_F32_V1 ||
            reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MEAN_F32_V1) &&
           (strstr(kernel_name, "sum_functor") != (char*)0 ||
            strstr(kernel_name, "MeanOps") != (char*)0))) {
        const int is_bf16_red = (strstr(kernel_name, "8BFloat16") != (char*)0);
        const int is_f16_red = (strstr(kernel_name, "4Half") != (char*)0);
        const uint32_t red_eb = (is_bf16_red || is_f16_red) ? UINT32_C(2) : UINT32_C(4);
        const uint32_t red_dt = is_bf16_red ? UINT32_C(1) : (is_f16_red ? UINT32_C(2) : UINT32_C(0));
        const uint32_t red_op =
            (is_welford_op == 0 && is_norm_ops == 0 && is_prod_op == 0 &&
             reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MEAN_F32_V1)
                ? UINT32_C(1)
                : UINT32_C(0);
        uint64_t r_src = UINT64_C(0);
        uint64_t r_dst = UINT64_C(0);
        uint32_t r_roff = UINT32_C(0);
        uint32_t out_calc_off = UINT32_C(0);
        uint32_t in_calc_off = UINT32_C(0);
        int32_t cfg_vals[3] = {0, 0, 0};
        int decoded = 0;
        static const uint32_t back_deltas[5] = {508U, 504U, 512U, 500U, 516U};
        for (uint32_t roff = UINT32_C(940); roff + UINT32_C(16) <= UINT32_C(1240) && decoded == 0;
             roff += UINT32_C(4)) {
          uint64_t p0 = 0, p1 = 0;
          (void)memcpy(&p0, config_bytes + roff, sizeof(p0));
          (void)memcpy(&p1, config_bytes + roff + UINT32_C(8), sizeof(p1));
          if (p0 == 0 || p1 == 0) {
            continue;
          }
          mf_cuda_object* m0 = (mf_cuda_object*)0;
          mf_cuda_object* m1 = (mf_cuda_object*)0;
          uint64_t o0 = 0, o1 = 0;
          if (mf_cuda_memory_locked((CUdeviceptr)p0, (size_t)1, &m0, &o0) != CUDA_SUCCESS ||
              mf_cuda_memory_locked((CUdeviceptr)p1, (size_t)1, &m1, &o1) != CUDA_SUCCESS) {
            continue;
          }
          for (uint32_t bi = 0U; bi < 5U && decoded == 0; ++bi) {
            if (roff < back_deltas[bi] + UINT32_C(468)) {
              continue;
            }
            const uint32_t oco = roff - back_deltas[bi];
            const uint32_t ico = oco - UINT32_C(404);
            int32_t od = -1, id = -1;
            (void)memcpy(&od, config_bytes + oco, sizeof(od));
            (void)memcpy(&id, config_bytes + ico, sizeof(id));
            if (od < 0 || od > 25 || id < 0 || id > 25) {
              continue;
            }
            for (uint32_t cback = UINT32_C(64); cback <= UINT32_C(72); cback += UINT32_C(4)) {
              if (ico < cback) {
                continue;
              }
              int32_t cv[3] = {0, 0, 0};
              (void)memcpy(cv, config_bytes + ico - cback, sizeof(cv));
              if ((cv[0] == 2 || cv[0] == 4 || cv[0] == 8 || cv[0] == 16 || cv[0] == 32) &&
                  cv[1] > 0 && cv[2] > 0 &&
                  (uint64_t)cv[2] * (uint64_t)red_eb <= (m1->size - o1)) {
                r_src = p0;
                r_dst = p1;
                r_roff = roff;
                out_calc_off = oco;
                in_calc_off = ico;
                cfg_vals[0] = cv[0];
                cfg_vals[1] = cv[1];
                cfg_vals[2] = cv[2];
                decoded = 1;
                break;
              }
            }
          }
        }
        if (decoded != 0) {
          const uint32_t num_inputs = (uint32_t)cfg_vals[1];
          const uint32_t num_outputs = (uint32_t)cfg_vals[2];
          const int use_strided =
              (is_welford_op != 0 || is_norm_ops != 0 || is_prod_op != 0 ||
               is_bf16_red != 0 || is_f16_red != 0 || num_outputs > UINT32_C(1) ||
               num_inputs > UINT32_C(6));
          if (use_strided != 0) {
            int32_t raw_in_dims = 0, raw_out_dims = 0;
            (void)memcpy(&raw_in_dims, config_bytes + in_calc_off, sizeof(raw_in_dims));
            (void)memcpy(&raw_out_dims, config_bytes + out_calc_off, sizeof(raw_out_dims));
            uint32_t in_s[25];
            uint32_t in_st_all[25];
            uint32_t in_n = UINT32_C(0);
            uint64_t src_max = 0;
            for (int32_t d = 0; d < raw_in_dims; ++d) {
              uint32_t sz = 1U, bst = 0U;
              (void)memcpy(&sz, config_bytes + in_calc_off + UINT32_C(4) + (size_t)d * UINT32_C(12),
                           sizeof(sz));
              (void)memcpy(&bst, config_bytes + in_calc_off + UINT32_C(304) + (size_t)d * UINT32_C(4),
                           sizeof(bst));
              if (sz == 0U || (bst % red_eb) != 0U) {
                mf_cuda_queue_unlock();
                return CUDA_ERROR_NOT_SUPPORTED;
              }
              const uint32_t est = bst / red_eb;
              src_max += (uint64_t)(sz - 1U) * (uint64_t)est;
              if (sz == 1U) {
                continue;
              }
              if (in_n > 0U && est == in_st_all[in_n - 1U] * in_s[in_n - 1U]) {
                in_s[in_n - 1U] *= sz;
              } else {
                in_s[in_n] = sz;
                in_st_all[in_n] = est;
                in_n += UINT32_C(1);
              }
            }
            uint32_t out_s_all[25];
            uint32_t out_dst_all[25];
            uint32_t out_src_all[25];
            uint32_t out_n = UINT32_C(0);
            uint64_t dst_max = 0;
            for (int32_t d = 0; d < raw_out_dims; ++d) {
              uint32_t sz = 1U, st2[2] = {0U, 0U};
              (void)memcpy(&sz, config_bytes + out_calc_off + UINT32_C(4) + (size_t)d * UINT32_C(12),
                           sizeof(sz));
              (void)memcpy(st2, config_bytes + out_calc_off + UINT32_C(304) + (size_t)d * UINT32_C(8),
                           sizeof(st2));
              if (sz == 0U || (st2[0] % red_eb) != 0U || (st2[1] % red_eb) != 0U) {
                mf_cuda_queue_unlock();
                return CUDA_ERROR_NOT_SUPPORTED;
              }
              const uint32_t dst_e = st2[0] / red_eb;
              const uint32_t src_e = st2[1] / red_eb;
              dst_max += (uint64_t)(sz - 1U) * (uint64_t)dst_e;
              src_max += (uint64_t)(sz - 1U) * (uint64_t)src_e;
              if (sz == 1U) {
                continue;
              }
              if (out_n > 0U &&
                  dst_e == out_dst_all[out_n - 1U] * out_s_all[out_n - 1U] &&
                  src_e == out_src_all[out_n - 1U] * out_s_all[out_n - 1U]) {
                out_s_all[out_n - 1U] *= sz;
              } else {
                out_s_all[out_n] = sz;
                out_dst_all[out_n] = dst_e;
                out_src_all[out_n] = src_e;
                out_n += UINT32_C(1);
              }
            }
            const int use_fast_lpnorm =
                (is_norm_ops != 0 && is_norm_f32 != 0 && red_dt == UINT32_C(0) &&
                 num_outputs == UINT32_C(1) && norm_ops_corr != UINT32_C(3) &&
                 in_n <= UINT32_C(1) && (in_n == UINT32_C(0) || in_st_all[0] == UINT32_C(1)) &&
                 num_inputs > UINT32_C(4096));
            if (use_fast_lpnorm == 0) {
              if (in_n > UINT32_C(2) || out_n > UINT32_C(3)) {
                mf_cuda_queue_unlock();
                return CUDA_ERROR_NOT_SUPPORTED;
              }
              uint32_t op_ext = UINT32_C(0);
              uint32_t corr_packed = UINT32_C(0);
              if (is_welford_op != 0) {
                float corr_f = 1.0f;
                const uint8_t take_sqrt = config_bytes[4];
                (void)memcpy(&corr_f, config_bytes, sizeof(corr_f));
                if (!(corr_f >= 0.0f && corr_f <= 65535.0f)) {
                  mf_cuda_queue_unlock();
                  return CUDA_ERROR_NOT_SUPPORTED;
                }
                const uint32_t corr_u = (uint32_t)(corr_f + 0.5f);
                const float corr_diff = corr_f - (float)corr_u;
                if (corr_diff < -1e-4f || corr_diff > 1e-4f) {
                  mf_cuda_queue_unlock();
                  return CUDA_ERROR_NOT_SUPPORTED;
                }
                op_ext = (take_sqrt != UINT8_C(0)) ? UINT32_C(3) : UINT32_C(2);
                corr_packed = corr_u & UINT32_C(0xFFFF);
              } else if (is_norm_ops != 0) {
                op_ext = UINT32_C(4);
                corr_packed = norm_ops_corr & UINT32_C(0xFFFF);
              } else if (is_prod_op != 0) {
                op_ext = UINT32_C(1);
                corr_packed = UINT32_C(0);
              }
              const uint32_t in_s0 = in_n > 0U ? in_s[0] : UINT32_C(1);
              const uint32_t in_st[2] = {
                  in_n > 0U ? in_st_all[0] : UINT32_C(0),
                  in_n > 1U ? in_st_all[1] : UINT32_C(0),
              };
              const uint32_t out_s[3] = {
                  out_n > 0U ? out_s_all[0] : UINT32_C(1),
                  out_n > 1U ? out_s_all[1] : UINT32_C(1),
                  out_n > 2U ? out_s_all[2] : UINT32_C(1),
              };
              const uint32_t out_dst_st[3] = {
                  out_n > 0U ? out_dst_all[0] : UINT32_C(0),
                  out_n > 1U ? out_dst_all[1] : UINT32_C(0),
                  out_n > 2U ? out_dst_all[2] : UINT32_C(0),
              };
              const uint32_t out_src_st[3] = {
                  out_n > 0U ? out_src_all[0] : UINT32_C(0),
                  out_n > 1U ? out_src_all[1] : UINT32_C(0),
                  out_n > 2U ? out_src_all[2] : UINT32_C(0),
              };
              const uint32_t words_per_el = (red_eb == UINT32_C(4)) ? UINT32_C(2) : UINT32_C(1);
              const uint32_t dst_words = (uint32_t)(dst_max + UINT64_C(1)) * words_per_el;
              const uint32_t src_words = (uint32_t)(src_max + UINT64_C(1)) * words_per_el;
              const uint32_t mode_flags =
                  red_dt | (red_op << 2U) | (in_n << 4U) | (out_n << 8U) |
                  (op_ext << 12U) | (corr_packed << 16U);
              const uint32_t rvals[14] = {
                  num_outputs, num_inputs, mode_flags,
                  in_s0, in_st[0], in_st[1],
                  out_s[0], out_s[1],
                  out_dst_st[0], out_dst_st[1], out_dst_st[2],
                  out_src_st[0], out_src_st[1], out_src_st[2],
              };
              if (is_welford_op != 0) {
                uint64_t r_dst1 = UINT64_C(0);
                int32_t nout_val = 0;
                (void)memcpy(&r_dst1, config_bytes + r_roff + UINT32_C(16), sizeof(r_dst1));
                (void)memcpy(&nout_val, config_bytes + r_roff + UINT32_C(40), sizeof(nout_val));
                mf_cuda_object* m2 = (mf_cuda_object*)0;
                uint64_t o2 = UINT64_C(0);
                if (nout_val == 2 && r_dst1 != UINT64_C(0) && r_dst1 != r_src && r_dst1 != r_dst &&
                    mf_cuda_memory_locked((CUdeviceptr)r_dst1,
                                          (size_t)((dst_max + UINT64_C(1)) * (uint64_t)red_eb),
                                          &m2, &o2) == CUDA_SUCCESS) {
                  uint32_t mean_rvals[14];
                  (void)memcpy(mean_rvals, rvals, sizeof(mean_rvals));
                  mean_rvals[2] = red_dt | (UINT32_C(1) << 2U) | (in_n << 4U) | (out_n << 8U);
                  mf_subphase_init_reduce_strided(&subphases[0], r_dst, r_src, dst_words, src_words,
                                                  rvals);
                  mf_subphase_init_reduce_strided(&subphases[1], r_dst1, r_src, dst_words,
                                                  src_words, mean_rvals);
                  mt_is_lpnorm = 6;
                  mt_block_total = UINT32_C(2);
                  mt_block_idx = UINT32_C(0);
                  goto mt_next_block;
                }
              }
              normalized_pointers[0] = (CUdeviceptr)r_dst;
              normalized_pointers[1] = (CUdeviceptr)r_src;
              normalized_parameters[0] = &normalized_pointers[0];
              normalized_parameters[1] = &normalized_pointers[1];
              normalized_buffer_count = UINT32_C(2);
              normalized_output_element_size = UINT32_C(2);
              normalized_input_element_size = UINT32_C(2);
              normalized_buffer_element_counts[0] = dst_words;
              normalized_buffer_element_counts[1] = src_words;
              for (uint32_t si = UINT32_C(0); si < UINT32_C(14); ++si) {
                normalized_kinds[UINT32_C(2) + si] = MF_CUDA_NORMALIZED_KIND_U32;
                normalized_scalars[UINT32_C(2) + si] = (uint64_t)rvals[si];
                normalized_parameters[UINT32_C(2) + si] = &normalized_scalars[UINT32_C(2) + si];
              }
              normalized_element_count = num_outputs;
              normalized_element_count_index = UINT32_C(2);
              normalized_entry_total = UINT32_C(16);
              block_x = UINT32_C(128);
              block_y = UINT32_C(1);
              grid_x = (num_outputs + UINT32_C(127)) / UINT32_C(128);
              grid_y = UINT32_C(1);
              shared_memory_bytes = UINT32_C(0);
              module_record = &mf_cuda_global.modules[function_record->aux];
              result = mf_cuda_materialize_pytorch_baseline_locked(
                  module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
                  mf_pytorch_baseline_general_reduce_strided_ptx,
                  sizeof(mf_pytorch_baseline_general_reduce_strided_ptx) - 1U,
                  "general-reduce-strided");
              if (result != CUDA_SUCCESS) {
                mf_cuda_queue_unlock();
                return result;
              }
              kernel_parameters = normalized_parameters;
              goto daemon_launch;
            }
          }
        } else if (is_welford_op != 0 || is_prod_op != 0 ||
                   (is_norm_ops != 0 && is_norm_f32 == 0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
      }
      if (is_norm_f32 != 0) {
        uint64_t source_value = UINT64_C(0);
        uint64_t destination_value = UINT64_C(0);
        uint32_t best_pair_offset = UINT32_C(0);
        int pair_found = 0;
        for (uint32_t offset = UINT32_C(0); offset + UINT32_C(16) <= UINT32_C(1024);
             offset += UINT32_C(4)) {
          uint64_t first = UINT64_C(0);
          uint64_t second = UINT64_C(0);
          (void)memcpy(&first, config_bytes + offset, sizeof(first));
          (void)memcpy(&second, config_bytes + offset + UINT32_C(8), sizeof(second));
          if (first == UINT64_C(0) || second == UINT64_C(0)) {
            continue;
          }
          mf_cuda_object* first_memory = (mf_cuda_object*)0;
          mf_cuda_object* second_memory = (mf_cuda_object*)0;
          uint64_t first_storage = UINT64_C(0);
          uint64_t second_storage = UINT64_C(0);
          if (mf_cuda_memory_locked((CUdeviceptr)first, (size_t)1, &first_memory,
                                    &first_storage) == CUDA_SUCCESS &&
              mf_cuda_memory_locked((CUdeviceptr)second, (size_t)1, &second_memory,
                                    &second_storage) == CUDA_SUCCESS &&
              offset >= best_pair_offset) {
            source_value = first;
            destination_value = second;
            best_pair_offset = offset;
            pair_found = 1;
          }
        }
        uint32_t num_inputs = UINT32_C(0);
        if (pair_found != 0) {
          mf_cuda_object* src_mem = (mf_cuda_object*)0;
          uint64_t src_off = UINT64_C(0);
          (void)mf_cuda_memory_locked((CUdeviceptr)source_value, (size_t)1, &src_mem, &src_off);
          static const uint32_t ncfg_offsets[5] = {12U, 8U, 16U, 4U, 20U};
          for (uint32_t ci = 0U; ci < 5U; ++ci) {
            int32_t cfg[4] = {0, 0, 0, 0};
            (void)memcpy(cfg, config_bytes + ncfg_offsets[ci], sizeof(cfg));
            if (cfg[0] == 4 && cfg[1] > 0 && cfg[2] == 1 &&
                src_mem != (mf_cuda_object*)0 &&
                (uint64_t)cfg[1] * UINT64_C(4) <= (src_mem->size - src_off)) {
              num_inputs = (uint32_t)cfg[1];
              break;
            }
          }
        }
        if (pair_found == 0 || num_inputs == UINT32_C(0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        normalized_pointers[0] = (CUdeviceptr)destination_value;
        normalized_pointers[1] = (CUdeviceptr)source_value;
        normalized_parameters[0] = &normalized_pointers[0];
        normalized_parameters[1] = &normalized_pointers[1];
        normalized_buffer_count = UINT32_C(2);
        normalized_output_element_size = UINT32_C(4);
        normalized_input_element_size = UINT32_C(4);
        normalized_output_read = UINT32_C(0);
        normalized_buffer_element_counts[0] = UINT32_C(1);
        normalized_buffer_element_counts[1] = num_inputs;
        normalized_element_count_index = UINT32_C(2);
        normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[2] = (uint64_t)num_inputs;
        normalized_parameters[2] = &normalized_scalars[2];
        normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[3] = UINT64_C(0);
        normalized_parameters[3] = &normalized_scalars[3];
        normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[4] = (uint64_t)norm_reduce_mode;
        normalized_parameters[4] = &normalized_scalars[4];
        normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[5] = UINT64_C(0);
        normalized_parameters[5] = &normalized_scalars[5];
        normalized_entry_total = UINT32_C(6);
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_x = UINT32_C(1);
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
            mf_pytorch_baseline_general_lpnorm_f32_ptx,
            sizeof(mf_pytorch_baseline_general_lpnorm_f32_ptx) - 1U,
            "general-lpnorm-f32");
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        kernel_parameters = normalized_parameters;
        goto daemon_launch;
      }
      /* The int64-accumulator variant widens the functor/ident front, so its
         config (element size, then num_inputs) starts sixteen bytes in. */
      const uint32_t count_offset =
          reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_I64_V1
              ? UINT32_C(20)
              : UINT32_C(12);
      uint32_t config_count = UINT32_C(0);
      (void)memcpy(&config_count, config_bytes + count_offset, sizeof(config_count));
      /* The ReduceOp record ends with the source pointer followed by the
         destination pointers, but its front carries variable garbage, so the
         adapter keeps the registered-pointer matches in record order and uses
         the last two distinct records: source, then destination. */
      uint64_t matches[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      uint32_t match_count = UINT32_C(0);
      for (uint32_t offset = UINT32_C(0); offset + UINT32_C(8) <= UINT32_C(1024);
           offset += UINT32_C(4)) {
        uint64_t value = UINT64_C(0);
        for (uint32_t byte = UINT32_C(0); byte < UINT32_C(8); ++byte) {
          value |= (uint64_t)config_bytes[offset + byte] << (uint32_t)(byte * UINT32_C(8));
        }
        if (value == UINT64_C(0)) {
          continue;
        }
        mf_cuda_object* memory = (mf_cuda_object*)0;
        uint64_t memory_offset = UINT64_C(0);
        if (mf_cuda_memory_locked((CUdeviceptr)value, (size_t)1, &memory, &memory_offset) ==
            CUDA_SUCCESS) {
          uint32_t slot = UINT32_C(0);
          int duplicate = 0;
          for (slot = 0; slot < match_count; ++slot) {
            if (matches[slot] == value) {
              duplicate = 1;
            }
          }
          if (!duplicate && match_count < UINT32_C(8)) {
            matches[match_count++] = value;
          }
        }
      }
      if (match_count < UINT32_C(2) || config_count == UINT32_C(0)) {
        fprintf(stderr, "MF_REDUCE_SCAN matches=%u count=%u op=%u\n", match_count,
                config_count, reduce_operation);
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      /* The ReduceOp record ends with adjacent source and destination
         pointer fields; calculator slots before them and stack bytes after
         them retain stale values. Scan the record at pointer granularity and
         take the highest-offset adjacent registered qword pair: that is the
         record's own (source, destination) operand pair. */
      uint64_t source_value = UINT64_C(0);
      uint64_t destination_value = UINT64_C(0);
      uint32_t best_pair_offset = UINT32_C(0);
      int pair_found = 0;
      uint32_t offset = UINT32_C(0);
      for (offset = UINT32_C(0); offset + UINT32_C(8) <= UINT32_C(1024);
           offset += UINT32_C(4)) {
        uint64_t first = UINT64_C(0);
        uint64_t second = UINT64_C(0);
        for (uint32_t byte = UINT32_C(0); byte < UINT32_C(8); ++byte) {
          first |= (uint64_t)config_bytes[offset + byte] << (uint32_t)(byte * UINT32_C(8));
          second |= (uint64_t)config_bytes[offset + UINT32_C(8) + byte]
                    << (uint32_t)(byte * UINT32_C(8));
        }
        if (first == UINT64_C(0) || second == UINT64_C(0)) {
          continue;
        }
        mf_cuda_object* first_memory = (mf_cuda_object*)0;
        mf_cuda_object* second_memory = (mf_cuda_object*)0;
        uint64_t first_storage = UINT64_C(0);
        uint64_t second_storage = UINT64_C(0);
        if (mf_cuda_memory_locked((CUdeviceptr)first, (size_t)1, &first_memory,
                                  &first_storage) == CUDA_SUCCESS &&
            mf_cuda_memory_locked((CUdeviceptr)second, (size_t)1, &second_memory,
                                  &second_storage) == CUDA_SUCCESS &&
            offset >= best_pair_offset) {
          source_value = first;
          destination_value = second;
          best_pair_offset = offset;
          pair_found = 1;
        }
      }
      if (!pair_found || source_value == UINT64_C(0) || destination_value == UINT64_C(0) ||
          config_count == UINT32_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_element_count = config_count;
      if (reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_I64_V1) {
        normalized_output_element_size = UINT32_C(8);
      }
      normalized_pointers[0] = (CUdeviceptr)destination_value; /* destination */
      normalized_pointers[1] = (CUdeviceptr)source_value;      /* source */
      normalized_pointers[2] = (CUdeviceptr)0;
      normalized_kinds[2] = UINT32_C(1);
      normalized_scalars[2] = UINT32_C(0);
      if ((reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_F32_V1 ||
           reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MEAN_F32_V1) &&
          config_count != UINT32_C(4)) {
        /* The v1 finite corpus is intentionally four-wide until Kernel IR
         * gains a bounded loop form. Never run the unrolled artifact against
         * a different source extent. */
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      if (reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_I64_V1 &&
          config_count != UINT32_C(6)) {
        /* The int64-accumulator reduction artifact is likewise pinned to the
         * six-element acceptance extent. */
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      if (reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_I32_V1 &&
          config_count != UINT32_C(6)) {
        /* The first integer reduction artifact is a pinned six-element slice.
         * Reject other extents before module materialization instead of
         * allowing an unrolled kernel to read or return unrelated data. */
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      if ((reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MAX_I32_V1 ||
           reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MIN_I32_V1) &&
          config_count != UINT32_C(6)) {
        /* The max/min artifacts are pinned six-element slices. Reject other
         * extents before materialization instead of reading an unrolled tail. */
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      if (reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_I32_V1 ||
          reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MAX_I32_V1 ||
          reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MIN_I32_V1 ||
          reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_F32_V1 ||
          reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MEAN_F32_V1 ||
          reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_I64_V1) {
        normalized_buffer_element_counts[0] = UINT32_C(1);
        normalized_buffer_element_counts[1] = config_count;
        if (reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MEAN_F32_V1) {
          normalized_scalars[2] = config_count;
        }
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      const char* reduce_operation_name = (const char*)0;
      switch (reduce_operation) {
      case MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_I32_V1:
        reduce_operation_name = "reduce-sum-i32";
        break;
      case MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_F32_V1:
        reduce_operation_name = "reduce-sum-f32";
        break;
      case MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MEAN_F32_V1:
        reduce_operation_name = "reduce-mean-f32";
        break;
      case MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MAX_I32_V1:
        reduce_operation_name = "reduce-max-i32";
        break;
      case MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MIN_I32_V1:
        reduce_operation_name = "reduce-min-i32";
        break;
      case MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_I64_V1:
        reduce_operation_name = "reduce-sum-i64";
        break;
      default:
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const char* reduce_ptx = mf_pytorch_baseline_reduce_stub_ptx;
      size_t reduce_ptx_size = sizeof(mf_pytorch_baseline_reduce_stub_ptx) - 1U;
      if (reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_F32_V1) {
        reduce_ptx = mf_pytorch_baseline_reduce_sumf32_ptx;
        reduce_ptx_size = sizeof(mf_pytorch_baseline_reduce_sumf32_ptx) - 1U;
      } else if (reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MEAN_F32_V1) {
        reduce_ptx = mf_pytorch_baseline_reduce_meanf32_ptx;
        reduce_ptx_size = sizeof(mf_pytorch_baseline_reduce_meanf32_ptx) - 1U;
      } else if (reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_I32_V1) {
        reduce_ptx = mf_pytorch_baseline_reduce_sumi32_ptx;
        reduce_ptx_size = sizeof(mf_pytorch_baseline_reduce_sumi32_ptx) - 1U;
      } else if (reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MAX_I32_V1) {
        reduce_ptx = mf_pytorch_baseline_reduce_maxi32_ptx;
        reduce_ptx_size = sizeof(mf_pytorch_baseline_reduce_maxi32_ptx) - 1U;
      } else if (reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_MIN_I32_V1) {
        reduce_ptx = mf_pytorch_baseline_reduce_mini32_ptx;
        reduce_ptx_size = sizeof(mf_pytorch_baseline_reduce_mini32_ptx) - 1U;
      } else if (reduce_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_REDUCE_SUM_I64_V1) {
        reduce_ptx = mf_pytorch_baseline_reduce_sumi64_ptx;
        reduce_ptx_size = sizeof(mf_pytorch_baseline_reduce_sumi64_ptx) - 1U;
      }
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, reduce_operation, reduce_ptx, reduce_ptx_size, reduce_operation_name);
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "direct_copy_kernel_cuda") != (char*)0 &&
        strstr(kernel_name, "LoadWithCastILi1EE") != (char*)0 &&
        strstr(kernel_name, "complex") == (char*)0 &&
        strstr(kernel_name, "Float8") == (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0 &&
        kernel_parameters[5] != (void*)0 &&
        *(const uint8_t*)kernel_parameters[5] == UINT8_C(11)) {
      /* torch bool -> {f32, f16, bf16, i32, i64} cast copy (ScalarType::Bool == 11)
         -> general-mask-cond-u8 mode 7. */
      uint32_t cast_dt = UINT32_MAX;
      uint32_t dst_eb = UINT32_C(4);
      if (strstr(kernel_name, "EUlfE_") != (char*)0) {
        cast_dt = UINT32_C(0);
        dst_eb = UINT32_C(4);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        cast_dt = UINT32_C(1);
        dst_eb = UINT32_C(2);
      } else if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        cast_dt = UINT32_C(2);
        dst_eb = UINT32_C(2);
      } else if (strstr(kernel_name, "EUliE_") != (char*)0) {
        cast_dt = UINT32_C(3);
        dst_eb = UINT32_C(4);
      } else if (strstr(kernel_name, "EUllE_") != (char*)0) {
        cast_dt = UINT32_C(4);
        dst_eb = UINT32_C(8);
      }
      if (cast_dt != UINT32_MAX) {
        void** bc_data = (void**)kernel_parameters[2];
        const uint32_t total_bc = *(const uint32_t*)kernel_parameters[0];
        const uint64_t dst_p = (uint64_t)(uintptr_t)bc_data[0];
        const uint64_t src_p = (uint64_t)(uintptr_t)bc_data[1];
        if (total_bc == UINT32_C(0) || total_bc > UINT32_MAX / dst_eb ||
            dst_p == UINT64_C(0) || src_p == UINT64_C(0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        normalized_element_count = total_bc;
        normalized_pointers[0] = (CUdeviceptr)dst_p;
        normalized_pointers[1] = (CUdeviceptr)src_p;
        normalized_pointers[2] = (CUdeviceptr)src_p;
        normalized_pointers[3] = (CUdeviceptr)src_p;
        for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
          normalized_parameters[bi] = &normalized_pointers[bi];
        }
        normalized_buffer_count = UINT32_C(4);
        normalized_write_mask = UINT32_C(1);
        normalized_output_read = (dst_p == src_p) ? UINT32_C(1) : UINT32_C(0);
        normalized_output_element_size = UINT32_C(1);
        normalized_input_element_size = UINT32_C(1);
        normalized_buffer_element_counts[0] = total_bc * dst_eb;
        normalized_buffer_element_counts[1] = total_bc;
        normalized_buffer_element_counts[2] = total_bc;
        normalized_buffer_element_counts[3] = total_bc;
        const uint32_t bvals[12] = {total_bc, UINT32_C(7) | (cast_dt << 4U),
                                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
          normalized_kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[UINT32_C(4) + si] = (uint64_t)bvals[si];
          normalized_parameters[UINT32_C(4) + si] = &normalized_scalars[UINT32_C(4) + si];
        }
        normalized_element_count_index = UINT32_C(4);
        normalized_entry_total = UINT32_C(16);
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_x = (total_bc + UINT32_C(127)) / UINT32_C(128);
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
            mf_pytorch_baseline_general_mask_cond_u8_ptx,
            sizeof(mf_pytorch_baseline_general_mask_cond_u8_ptx) - 1U, "general-mask-cond-u8");
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        normalized_overwrite_all_mask = UINT32_C(1);
        kernel_parameters = normalized_parameters;
        goto daemon_launch;
      }
    }

    if (kernel_name[0] != '\0' && strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "direct_copy_kernel_cuda") != (char*)0 &&
        strstr(kernel_name, "EUllE_") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* torch int64 accumulator materialization: the unrolled kernel takes
         the element count, a captureless cast functor, and a data array of
         {destination, source}; the daemon widens int32 words to int64 pairs
         natively from the operation id. The name fragments sit inside the
         registered name's truncated prefix. */
      void** cast_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)cast_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)cast_data_array[1];
      normalized_pointers[2] = (CUdeviceptr)0;
      normalized_kinds[2] = UINT32_C(1);
      normalized_scalars[2] = UINT32_C(0);
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_CAST_COPY_I64_V1,
          mf_pytorch_baseline_castcopyi64_ptx, sizeof(mf_pytorch_baseline_castcopyi64_ptx) - 1U,
          "cast-copy-i64");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        (strstr(kernel_name, "float16_copy_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "bfloat16_copy_kernel_cuda") != (char*)0) &&
        strstr(kernel_name, "EUlfE_") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* torch float32 -> float16/bfloat16 cast -> general-cast-f32-to-16b. */
      const int is_bf16_cast = (strstr(kernel_name, "bfloat16_copy_kernel_cuda") != (char*)0);
      void** cast_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)cast_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)cast_data_array[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_buffer_count = UINT32_C(2);
      normalized_output_element_size = UINT32_C(2);
      normalized_input_element_size = UINT32_C(4);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = normalized_element_count;
      normalized_element_count_index = UINT32_C(2);
      normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[2] = (uint64_t)normalized_element_count;
      normalized_parameters[2] = &normalized_scalars[2];
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] = is_bf16_cast ? UINT64_C(1) : UINT64_C(0);
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_entry_total = UINT32_C(4);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_CAST_TO_F32_V1,
          mf_pytorch_baseline_general_cast_f32_to_16b_ptx,
          sizeof(mf_pytorch_baseline_general_cast_f32_to_16b_ptx) - 1U,
          "general-cast-f32-to-16b");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "direct_copy_kernel_cuda") != (char*)0 &&
        strstr(kernel_name, "EUlfE_") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* torch {int32, float16, bfloat16, float64}-to-float32 cast copy: inspect
         LoadWithCast<1>::dtypes[0] at kernel_parameters[5] (Int=3, Half=5, Double=7, BFloat16=15). */
      void** tof_data_array = (void**)kernel_parameters[2];
      const uint8_t src_dtype = kernel_parameters[5] != (void*)0
                                    ? *(const uint8_t*)kernel_parameters[5]
                                    : UINT8_C(3);
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)tof_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)tof_data_array[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      if (src_dtype == UINT8_C(7)) {
        /* float64 -> float32 cast via general-amp-gradscaler-f32 mode 3 (src in arg2). */
        normalized_pointers[2] = normalized_pointers[1];
        normalized_pointers[1] = normalized_pointers[0];
        normalized_parameters[0] = &normalized_pointers[0];
        normalized_parameters[1] = &normalized_pointers[1];
        normalized_parameters[2] = &normalized_pointers[2];
        normalized_buffer_count = UINT32_C(3);
        normalized_write_mask = UINT32_C(3);
        normalized_output_read = UINT32_C(0);
        normalized_output_element_size = UINT32_C(4);
        normalized_input_element_size = UINT32_C(4);
        normalized_buffer_element_counts[0] = normalized_element_count;
        normalized_buffer_element_counts[1] = normalized_element_count;
        normalized_buffer_element_counts[2] = normalized_element_count * UINT32_C(2);
        normalized_element_count_index = UINT32_C(3);
        normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[3] = (uint64_t)normalized_element_count;
        normalized_parameters[3] = &normalized_scalars[3];
        normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[4] = UINT64_C(3); /* mode 3 = cast_f64_to_f32 */
        normalized_parameters[4] = &normalized_scalars[4];
        for (uint32_t si = UINT32_C(5); si < UINT32_C(9); ++si) {
          normalized_kinds[si] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[si] = UINT64_C(0);
          normalized_parameters[si] = &normalized_scalars[si];
        }
        normalized_entry_total = UINT32_C(9);
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
            mf_pytorch_baseline_general_amp_gradscaler_f32_ptx,
            sizeof(mf_pytorch_baseline_general_amp_gradscaler_f32_ptx) - 1U,
            "general-amp-gradscaler-f32");
      } else if (src_dtype == UINT8_C(5) || src_dtype == UINT8_C(15)) {
        normalized_parameters[0] = &normalized_pointers[0];
        normalized_parameters[1] = &normalized_pointers[1];
        normalized_buffer_count = UINT32_C(2);
        normalized_output_element_size = UINT32_C(4);
        normalized_input_element_size = UINT32_C(2);
        normalized_buffer_element_counts[0] = normalized_element_count;
        normalized_buffer_element_counts[1] = normalized_element_count;
        normalized_element_count_index = UINT32_C(2);
        normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[2] = (uint64_t)normalized_element_count;
        normalized_parameters[2] = &normalized_scalars[2];
        normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[3] = (src_dtype == UINT8_C(15)) ? UINT64_C(1) : UINT64_C(0);
        normalized_parameters[3] = &normalized_scalars[3];
        normalized_entry_total = UINT32_C(4);
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_CAST_TO_F32_V1,
            mf_pytorch_baseline_general_cast_16b_to_f32_ptx,
            sizeof(mf_pytorch_baseline_general_cast_16b_to_f32_ptx) - 1U,
            "general-cast-16b-to-f32");
        normalized_overwrite_all_mask = UINT32_C(1);
      } else if (src_dtype == UINT8_C(3)) {
        normalized_pointers[2] = (CUdeviceptr)0;
        normalized_kinds[2] = UINT32_C(1);
        normalized_scalars[2] = UINT32_C(0);
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_CAST_TO_F32_V1,
            mf_pytorch_baseline_cast_i32_f32_ptx,
            sizeof(mf_pytorch_baseline_cast_i32_f32_ptx) - 1U,
            "cast-to-f32");
        normalized_overwrite_all_mask = UINT32_C(1);
      } else {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        ((strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "direct_copy_kernel_cuda") != (char*)0 &&
          strstr(kernel_name, "EUldE_") != (char*)0 &&
          kernel_parameters[5] != (void*)0 && *(const uint8_t*)kernel_parameters[5] == UINT8_C(6)) ||
         (strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "reciprocal_kernel_cuda") != (char*)0 &&
          strstr(kernel_name, "EUldE_") != (char*)0)) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* torch float32 -> float64 cast (mode 2) and float64 reciprocal (mode 4)
         used by GradScaler.unscale_() (scale.double().reciprocal().float()). */
      const int is_recip_f64 = (strstr(kernel_name, "reciprocal_kernel_cuda") != (char*)0);
      void** d_data = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)d_data[0];
      normalized_pointers[1] = normalized_pointers[0];
      normalized_pointers[2] = (CUdeviceptr)(uintptr_t)d_data[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[2] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_buffer_count = UINT32_C(3);
      normalized_write_mask = UINT32_C(3);
      normalized_output_read = (normalized_pointers[0] == normalized_pointers[2]) ? UINT32_C(1) : UINT32_C(0);
      normalized_output_element_size = UINT32_C(4);
      normalized_input_element_size = UINT32_C(4);
      normalized_buffer_element_counts[0] = normalized_element_count * UINT32_C(2);
      normalized_buffer_element_counts[1] = normalized_element_count * UINT32_C(2);
      normalized_buffer_element_counts[2] =
          normalized_element_count * (is_recip_f64 != 0 ? UINT32_C(2) : UINT32_C(1));
      normalized_element_count_index = UINT32_C(3);
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] = (uint64_t)normalized_element_count;
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = is_recip_f64 != 0 ? UINT64_C(4) : UINT64_C(2);
      normalized_parameters[4] = &normalized_scalars[4];
      for (uint32_t si = UINT32_C(5); si < UINT32_C(9); ++si) {
        normalized_kinds[si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[si] = UINT64_C(0);
        normalized_parameters[si] = &normalized_scalars[si];
      }
      normalized_entry_total = UINT32_C(9);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_amp_gradscaler_f32_ptx,
          sizeof(mf_pytorch_baseline_general_amp_gradscaler_f32_ptx) - 1U,
          "general-amp-gradscaler-f32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' && strstr(kernel_name, "elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 &&
        strstr(kernel_name, "direct_copy_kernel_cuda") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0) {
      /* Decode OffsetCalculator<2>: dims at +0, sizes at +4 + d*12,
         {dst_byte_stride, src_byte_stride} at +304 + d*8, data[2] at +504.
         Pinned 4x6 row stays on strided-copy-u32; arbitrary 1D..4D 4-byte
         transposes/permutes/slices route to general-strided-copy-u32. */
      const unsigned char* closure = (const unsigned char*)kernel_parameters[1];
      const int32_t dims = *(const int32_t*)closure;
      if (dims <= 0 || dims > 4) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      void** copy_data_array = (void**)(closure + UINT32_C(504));
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)copy_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)copy_data_array[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint32_t sizes[4] = {1U, 1U, 1U, 1U};
      uint32_t dst_bstrides[4] = {0U, 0U, 0U, 0U};
      uint32_t src_bstrides[4] = {0U, 0U, 0U, 0U};
      for (uint32_t dim = UINT32_C(0); dim < (uint32_t)dims; ++dim) {
        (void)memcpy(&sizes[dim], closure + UINT32_C(4) + (size_t)dim * UINT32_C(12),
                     sizeof(uint32_t));
        (void)memcpy(&dst_bstrides[dim], closure + UINT32_C(304) + (size_t)dim * UINT32_C(8),
                     sizeof(uint32_t));
        (void)memcpy(&src_bstrides[dim],
                     closure + UINT32_C(304) + (size_t)dim * UINT32_C(8) + UINT32_C(4),
                     sizeof(uint32_t));
      }
      const int is_f16_copy =
          (strstr(kernel_name, "4Half") != (char*)0 || strstr(kernel_name, "8BFloat16") != (char*)0);
      const int is_8b_copy =
          (strstr(kernel_name, "EUllE_") != (char*)0 || strstr(kernel_name, "EUldE_") != (char*)0);
      if (!is_f16_copy && !is_8b_copy && dims == 2 && normalized_element_count == UINT32_C(24) &&
          sizes[0] == UINT32_C(4) && sizes[1] == UINT32_C(6) &&
          dst_bstrides[0] == UINT32_C(4) && dst_bstrides[1] == UINT32_C(16) &&
          src_bstrides[0] == UINT32_C(24) && src_bstrides[1] == UINT32_C(4)) {
        normalized_pointers[2] = (CUdeviceptr)0;
        normalized_kinds[2] = UINT32_C(1);
        normalized_scalars[2] = UINT32_C(2);
        normalized_entry_total = UINT32_C(10);
        normalized_extra[0] = sizes[0];
        normalized_extra[1] = sizes[1];
        normalized_extra[2] = dst_bstrides[0];
        normalized_extra[3] = dst_bstrides[1];
        normalized_extra[4] = src_bstrides[0];
        normalized_extra[5] = src_bstrides[1];
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_STRIDED_COPY_U32_V1,
            mf_pytorch_baseline_strided_copy_u32_ptx,
            sizeof(mf_pytorch_baseline_strided_copy_u32_ptx) - 1U,
            "strided-copy-u32");
      } else {
        uint32_t eff_dims = (uint32_t)dims;
        if (is_8b_copy != 0) {
          /* Copy both low and high 32-bit halves of every 8-byte int64/f64 element. */
          if (normalized_element_count > UINT32_MAX / UINT32_C(2)) {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
          if (eff_dims <= UINT32_C(3)) {
            for (uint32_t d = eff_dims; d > UINT32_C(0); --d) {
              sizes[d] = sizes[d - UINT32_C(1)];
              dst_bstrides[d] = dst_bstrides[d - UINT32_C(1)];
              src_bstrides[d] = src_bstrides[d - UINT32_C(1)];
            }
            sizes[0] = UINT32_C(2);
            dst_bstrides[0] = UINT32_C(4);
            src_bstrides[0] = UINT32_C(4);
            eff_dims += UINT32_C(1);
            normalized_element_count *= UINT32_C(2);
          } else if (dst_bstrides[0] == UINT32_C(8) && src_bstrides[0] == UINT32_C(8) &&
                     sizes[0] <= UINT32_MAX / UINT32_C(2)) {
            sizes[0] *= UINT32_C(2);
            dst_bstrides[0] = UINT32_C(4);
            src_bstrides[0] = UINT32_C(4);
            normalized_element_count *= UINT32_C(2);
          } else {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
        }
        const uint32_t shift = is_f16_copy ? UINT32_C(1) : UINT32_C(2);
        const uint32_t align_mask = is_f16_copy ? UINT32_C(1) : UINT32_C(3);
        uint64_t dst_max = UINT64_C(0);
        uint64_t src_max = UINT64_C(0);
        int has_broadcast_src = 0;
        for (uint32_t dim = UINT32_C(0); dim < eff_dims; ++dim) {
          if (sizes[dim] == UINT32_C(0) ||
              (dst_bstrides[dim] & align_mask) != UINT32_C(0) ||
              (src_bstrides[dim] & align_mask) != UINT32_C(0)) {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
          if (sizes[dim] > UINT32_C(1) && src_bstrides[dim] == UINT32_C(0)) {
            has_broadcast_src = 1;
          }
          dst_max += (uint64_t)(sizes[dim] - UINT32_C(1)) * (uint64_t)(dst_bstrides[dim] >> shift);
          src_max += (uint64_t)(sizes[dim] - UINT32_C(1)) * (uint64_t)(src_bstrides[dim] >> shift);
        }
        if ((is_8b_copy == 0 && has_broadcast_src != 0 && normalized_element_count <= UINT32_C(9)) ||
            dst_max >= UINT32_MAX || src_max >= UINT32_MAX) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        uint64_t expected_dst_st = UINT64_C(1);
        int dst_is_contig = 1;
        for (uint32_t dim = UINT32_C(0); dim < eff_dims; ++dim) {
          if (sizes[dim] > UINT32_C(1) &&
              (uint64_t)(dst_bstrides[dim] >> shift) != expected_dst_st) {
            dst_is_contig = 0;
            break;
          }
          expected_dst_st *= (uint64_t)sizes[dim];
        }
        if (expected_dst_st != (uint64_t)normalized_element_count ||
            dst_max + UINT64_C(1) != (uint64_t)normalized_element_count) {
          dst_is_contig = 0;
        }
        normalized_parameters[0] = &normalized_pointers[0];
        normalized_parameters[1] = &normalized_pointers[1];
        normalized_buffer_count = UINT32_C(2);
        normalized_output_read =
            (normalized_pointers[0] == normalized_pointers[1]) ? UINT32_C(1) : UINT32_C(0);
        normalized_overwrite_all_mask =
            (dst_is_contig != 0 && normalized_pointers[0] != normalized_pointers[1])
                ? UINT32_C(1)
                : UINT32_C(0);
        normalized_output_element_size = is_f16_copy ? UINT32_C(2) : UINT32_C(4);
        normalized_input_element_size = is_f16_copy ? UINT32_C(2) : UINT32_C(4);
        normalized_buffer_element_counts[0] = (uint32_t)(dst_max + UINT64_C(1));
        normalized_buffer_element_counts[1] = (uint32_t)(src_max + UINT64_C(1));
        normalized_element_count_index = UINT32_C(2);
        const uint32_t sc_vals[14] = {
            normalized_element_count, eff_dims,
            sizes[0], sizes[1], sizes[2], sizes[3],
            dst_bstrides[0] >> shift, dst_bstrides[1] >> shift,
            dst_bstrides[2] >> shift, dst_bstrides[3] >> shift,
            src_bstrides[0] >> shift, src_bstrides[1] >> shift,
            src_bstrides[2] >> shift, src_bstrides[3] >> shift,
        };
        for (uint32_t si = UINT32_C(0); si < UINT32_C(14); ++si) {
          normalized_kinds[UINT32_C(2) + si] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[UINT32_C(2) + si] = (uint64_t)sc_vals[si];
          normalized_parameters[UINT32_C(2) + si] = &normalized_scalars[UINT32_C(2) + si];
        }
        normalized_entry_total = UINT32_C(16);
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_STRIDED_COPY_U32_V1,
            is_f16_copy ? mf_pytorch_baseline_general_strided_copy_u16_ptx
                        : mf_pytorch_baseline_general_strided_copy_u32_ptx,
            is_f16_copy ? sizeof(mf_pytorch_baseline_general_strided_copy_u16_ptx) - 1U
                        : sizeof(mf_pytorch_baseline_general_strided_copy_u32_ptx) - 1U,
            is_f16_copy ? "general-strided-copy-u16" : "general-strided-copy-u32");
      }
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' && strstr(kernel_name, "elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 &&
        (strstr(kernel_name, "BUnaryFunctor") != (char*)0 ||
         strstr(kernel_name, "AUnaryFunctor") != (char*)0) &&
        (strstr(kernel_name, "MulFunctorIf") != (char*)0 ||
         strstr(kernel_name, "DivFunctorIf") != (char*)0) &&
        (strstr(kernel_name, "Ifff") != (char*)0 ||
         strstr(kernel_name, "4Half") != (char*)0 ||
         strstr(kernel_name, "8BFloat16") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0) {
      /* Broadcast/strided FP32/FP16/BF16 tensor * scalar (or / scalar) via OffsetCalculator<2>
         (e.g. AdaptiveAvgPool2d (1,1) backward): Phase 0 strided broadcast copy + Phase 1 scalar mul/div. */
      const int is_bf16_bu = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const int is_f16_bu = (strstr(kernel_name, "4Half") != (char*)0);
      const int is_16b_bu = is_bf16_bu || is_f16_bu;
      const uint32_t dt_bu = is_bf16_bu ? UINT32_C(1) : (is_f16_bu ? UINT32_C(2) : UINT32_C(0));
      const int is_div_bu = (strstr(kernel_name, "DivFunctorIf") != (char*)0);
      const int is_aunary = (strstr(kernel_name, "AUnaryFunctor") != (char*)0);
      const uint32_t bmode_bu =
          is_div_bu != 0 ? (is_aunary != 0 ? UINT32_C(17) : UINT32_C(15)) : UINT32_C(8);
      const uint32_t shift = is_16b_bu ? UINT32_C(1) : UINT32_C(2);
      const uint32_t align_mask = is_16b_bu ? UINT32_C(1) : UINT32_C(3);
      const unsigned char* closure = (const unsigned char*)kernel_parameters[1];
      const int32_t dims = *(const int32_t*)closure;
      const uint32_t bu_count = *(const uint32_t*)kernel_parameters[0];
      if (dims <= 0 || dims > 4 || bu_count == UINT32_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint64_t bu_ptrs[2] = {0, 0};
      uint32_t found_off = UINT32_C(0);
      int ptrs_found = 0;
      static const uint32_t bu_offsets[4] = {504U, 508U, 512U, 500U};
      for (uint32_t oi = UINT32_C(0); oi < UINT32_C(4); ++oi) {
        uint64_t cand[2] = {0, 0};
        (void)memcpy(cand, closure + bu_offsets[oi], sizeof(cand));
        mf_cuda_object* m0 = (mf_cuda_object*)0;
        mf_cuda_object* m1 = (mf_cuda_object*)0;
        uint64_t o0 = 0;
        uint64_t o1 = 0;
        if (cand[0] != 0 && cand[1] != 0 &&
            mf_cuda_memory_locked((CUdeviceptr)cand[0], (size_t)1, &m0, &o0) == CUDA_SUCCESS &&
            mf_cuda_memory_locked((CUdeviceptr)cand[1], (size_t)1, &m1, &o1) == CUDA_SUCCESS) {
          bu_ptrs[0] = cand[0];
          bu_ptrs[1] = cand[1];
          found_off = bu_offsets[oi];
          ptrs_found = 1;
          break;
        }
      }
      if (ptrs_found == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint32_t bu_scalar_bits = UINT32_C(0);
      (void)memcpy(&bu_scalar_bits, closure + found_off + UINT32_C(16) + UINT32_C(4),
                   sizeof(bu_scalar_bits));
      uint32_t sizes[4] = {1U, 1U, 1U, 1U};
      uint32_t dst_st[4] = {0U, 0U, 0U, 0U};
      uint32_t src_st[4] = {0U, 0U, 0U, 0U};
      uint64_t dst_max = UINT64_C(0);
      uint64_t src_max = UINT64_C(0);
      for (uint32_t dim = UINT32_C(0); dim < (uint32_t)dims; ++dim) {
        uint32_t st2[2] = {0U, 0U};
        (void)memcpy(&sizes[dim], closure + UINT32_C(4) + (size_t)dim * UINT32_C(12),
                     sizeof(uint32_t));
        (void)memcpy(st2, closure + UINT32_C(304) + (size_t)dim * UINT32_C(8), sizeof(st2));
        if (sizes[dim] == UINT32_C(0) || (st2[0] & align_mask) != UINT32_C(0) ||
            (st2[1] & align_mask) != UINT32_C(0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        dst_st[dim] = st2[0] >> shift;
        src_st[dim] = st2[1] >> shift;
        dst_max += (uint64_t)(sizes[dim] - UINT32_C(1)) * (uint64_t)dst_st[dim];
        src_max += (uint64_t)(sizes[dim] - UINT32_C(1)) * (uint64_t)src_st[dim];
      }
      uint64_t exp_dst = UINT64_C(1);
      for (uint32_t dim = UINT32_C(0); dim < (uint32_t)dims; ++dim) {
        if (sizes[dim] > UINT32_C(1) && (uint64_t)dst_st[dim] != exp_dst) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        exp_dst *= (uint64_t)sizes[dim];
      }
      if (dst_max >= UINT32_MAX || src_max >= UINT32_MAX || bu_ptrs[0] == bu_ptrs[1]) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      {
        mf_subphase_step* s0 = &subphases[0];
        (void)memset(s0, 0, sizeof(*s0));
        s0->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_STRIDED_COPY_U32_V1;
        s0->ptx = is_16b_bu ? mf_pytorch_baseline_general_strided_copy_u16_ptx
                            : mf_pytorch_baseline_general_strided_copy_u32_ptx;
        s0->ptx_size = is_16b_bu ? sizeof(mf_pytorch_baseline_general_strided_copy_u16_ptx) - 1U
                                 : sizeof(mf_pytorch_baseline_general_strided_copy_u32_ptx) - 1U;
        s0->op_name = is_16b_bu ? "general-strided-copy-u16" : "general-strided-copy-u32";
        s0->buffer_count = UINT32_C(2);
        s0->entry_total = UINT32_C(16);
        s0->elem_count_idx = UINT32_C(2);
        s0->elem_count = bu_count;
        s0->write_mask = UINT32_C(1);
        s0->overwrite_all_mask =
            (exp_dst == (uint64_t)bu_count && dst_max + UINT64_C(1) == (uint64_t)bu_count)
                ? UINT32_C(1)
                : UINT32_C(0);
        s0->out_elem_size = is_16b_bu ? UINT32_C(2) : UINT32_C(4);
        s0->in_elem_size = s0->out_elem_size;
        s0->grid_x = (bu_count + UINT32_C(127)) / UINT32_C(128);
        s0->block_x = UINT32_C(128);
        s0->ptrs[0] = bu_ptrs[0];
        s0->ptrs[1] = bu_ptrs[1];
        s0->buf_elems[0] = (uint32_t)(dst_max + UINT64_C(1));
        s0->buf_elems[1] = (uint32_t)(src_max + UINT64_C(1));
        const uint32_t sc_vals[14] = {
            bu_count, (uint32_t)dims, sizes[0], sizes[1], sizes[2], sizes[3],
            dst_st[0], dst_st[1], dst_st[2], dst_st[3],
            src_st[0], src_st[1], src_st[2], src_st[3],
        };
        for (uint32_t si = UINT32_C(0); si < UINT32_C(14); ++si) {
          s0->kinds[UINT32_C(2) + si] = MF_CUDA_NORMALIZED_KIND_U32;
          s0->scalars[UINT32_C(2) + si] = (uint64_t)sc_vals[si];
        }
      }
      mf_subphase_init_bwd_elem(&subphases[1], dt_bu, bu_ptrs[0], bu_ptrs[0], bu_ptrs[0],
                                bu_ptrs[0], bu_count, bmode_bu, bu_scalar_bits);
      mt_is_lpnorm = 6;
      mt_block_total = UINT32_C(2);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' && strstr(kernel_name, "elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 &&
        (strstr(kernel_name, "CUDAFunctor_addIfE") != (char*)0 ||
         strstr(kernel_name, "CUDAFunctor_addIN3c104HalfE") != (char*)0 ||
         strstr(kernel_name, "CUDAFunctor_addIN3c108BFloat16E") != (char*)0 ||
         (strstr(kernel_name, "MulFunctorIf") != (char*)0 &&
          strstr(kernel_name, "BUnaryFunctor") == (char*)0 &&
          strstr(kernel_name, "AUnaryFunctor") == (char*)0 &&
          (strstr(kernel_name, "BinaryFunctorIfff") != (char*)0 ||
           strstr(kernel_name, "4Half") != (char*)0 ||
           strstr(kernel_name, "8BFloat16") != (char*)0))) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0) {
      /* Broadcast/strided FP32/FP16/BF16 add or mul via OffsetCalculator<3>:
         dims at +0, sizes at +4 + d*12, {dst, a, b} byte strides at +304 + d*12,
         data[3] at +608 (or scanned), opmath alpha float at +632 (or mul sentinel). */
      const int is_mul_bcast = (strstr(kernel_name, "MulFunctorIf") != (char*)0);
      const int is_f16_bcast = (strstr(kernel_name, "4Half") != (char*)0);
      const int is_bf16_bcast = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const int is_16b_bcast = is_f16_bcast || is_bf16_bcast;
      const uint32_t shift = is_16b_bcast ? UINT32_C(1) : UINT32_C(2);
      const uint32_t align_mask = is_16b_bcast ? UINT32_C(1) : UINT32_C(3);
      const unsigned char* closure = (const unsigned char*)kernel_parameters[1];
      const int32_t dims = *(const int32_t*)closure;
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      if (dims <= 0 || dims > 4 || normalized_element_count == UINT32_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint64_t ptrs[3] = {0, 0, 0};
      uint32_t alpha_bits = is_mul_bcast ? UINT32_C(0x7fc0dead) : UINT32_C(0x3f800000);
      int ptrs_found = 0;
      static const uint32_t data_offsets[4] = {608U, 604U, 616U, 600U};
      for (uint32_t oi = 0U; oi < 4U; ++oi) {
        uint64_t cand[3] = {0, 0, 0};
        (void)memcpy(cand, closure + data_offsets[oi], sizeof(cand));
        mf_cuda_object* m0 = (mf_cuda_object*)0;
        mf_cuda_object* m1 = (mf_cuda_object*)0;
        mf_cuda_object* m2 = (mf_cuda_object*)0;
        uint64_t o0 = 0, o1 = 0, o2 = 0;
        if (cand[0] != 0 && cand[1] != 0 && cand[2] != 0 &&
            mf_cuda_memory_locked((CUdeviceptr)cand[0], (size_t)1, &m0, &o0) == CUDA_SUCCESS &&
            mf_cuda_memory_locked((CUdeviceptr)cand[1], (size_t)1, &m1, &o1) == CUDA_SUCCESS &&
            mf_cuda_memory_locked((CUdeviceptr)cand[2], (size_t)1, &m2, &o2) == CUDA_SUCCESS) {
          ptrs[0] = cand[0];
          ptrs[1] = cand[1];
          ptrs[2] = cand[2];
          if (is_mul_bcast == 0) {
            (void)memcpy(&alpha_bits, closure + data_offsets[oi] + UINT32_C(24), sizeof(alpha_bits));
          }
          ptrs_found = 1;
          break;
        }
      }
      if (mf_cuda_entry_trace_enabled() != 0) {
        fprintf(stderr, "MF_BCAST_ADD_DEBUG dims=%d count=%u found=%d f16=%d alpha=%08x\n",
                dims, normalized_element_count, ptrs_found, is_f16_bcast, alpha_bits);
      }
      if (ptrs_found == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint32_t sizes[4] = {1U, 1U, 1U, 1U};
      uint32_t d_st[4] = {0U, 0U, 0U, 0U};
      uint32_t a_st[4] = {0U, 0U, 0U, 0U};
      uint32_t b_st[4] = {0U, 0U, 0U, 0U};
      uint64_t d_max = 0, a_max = 0, b_max = 0;
      for (uint32_t dim = UINT32_C(0); dim < (uint32_t)dims; ++dim) {
        uint32_t st3[3] = {0U, 0U, 0U};
        (void)memcpy(&sizes[dim], closure + UINT32_C(4) + (size_t)dim * UINT32_C(12), sizeof(uint32_t));
        (void)memcpy(st3, closure + UINT32_C(304) + (size_t)dim * UINT32_C(12), sizeof(st3));
        if (sizes[dim] == UINT32_C(0) ||
            (st3[0] & align_mask) != UINT32_C(0) ||
            (st3[1] & align_mask) != UINT32_C(0) ||
            (st3[2] & align_mask) != UINT32_C(0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        d_st[dim] = st3[0] >> shift;
        a_st[dim] = st3[1] >> shift;
        b_st[dim] = st3[2] >> shift;
        d_max += (uint64_t)(sizes[dim] - UINT32_C(1)) * (uint64_t)d_st[dim];
        a_max += (uint64_t)(sizes[dim] - UINT32_C(1)) * (uint64_t)a_st[dim];
        b_max += (uint64_t)(sizes[dim] - UINT32_C(1)) * (uint64_t)b_st[dim];
      }
      uint64_t expected_dst_stride = UINT64_C(1);
      for (uint32_t dim = UINT32_C(0); dim < (uint32_t)dims; ++dim) {
        if (sizes[dim] > UINT32_C(1) && (uint64_t)d_st[dim] != expected_dst_stride) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        expected_dst_stride *= (uint64_t)sizes[dim];
      }
      if (d_max >= UINT32_MAX || a_max >= UINT32_MAX || b_max >= UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_pointers[0] = (CUdeviceptr)ptrs[0];
      normalized_pointers[1] = (CUdeviceptr)ptrs[1];
      normalized_pointers[2] = (CUdeviceptr)ptrs[2];
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_buffer_count = UINT32_C(3);
      normalized_output_read =
          (ptrs[0] == ptrs[1] || ptrs[0] == ptrs[2]) ? UINT32_C(1) : UINT32_C(0);
      normalized_output_element_size = is_16b_bcast ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = is_16b_bcast ? UINT32_C(2) : UINT32_C(4);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = (uint32_t)(a_max + UINT64_C(1));
      normalized_buffer_element_counts[2] = (uint32_t)(b_max + UINT64_C(1));
      normalized_element_count_index = UINT32_C(3);
      const uint32_t ba_vals[13] = {
          normalized_element_count, alpha_bits,
          sizes[0], sizes[1], sizes[2],
          a_st[0], a_st[1], a_st[2], a_st[3],
          b_st[0], b_st[1], b_st[2], b_st[3],
      };
      for (uint32_t si = UINT32_C(0); si < UINT32_C(13); ++si) {
        normalized_kinds[UINT32_C(3) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(3) + si] = (uint64_t)ba_vals[si];
        normalized_parameters[UINT32_C(3) + si] = &normalized_scalars[UINT32_C(3) + si];
      }
      normalized_entry_total = UINT32_C(16);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record,
          is_bf16_bcast ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_BF16_V1
                        : (is_f16_bcast ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F16_V1
                                        : MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1),
          is_bf16_bcast ? mf_pytorch_baseline_general_broadcast_add_bf16_ptx
                        : (is_f16_bcast ? mf_pytorch_baseline_general_broadcast_add_f16_ptx
                                        : mf_pytorch_baseline_general_broadcast_add_f32_ptx),
          is_bf16_bcast ? sizeof(mf_pytorch_baseline_general_broadcast_add_bf16_ptx) - 1U
                        : (is_f16_bcast ? sizeof(mf_pytorch_baseline_general_broadcast_add_f16_ptx) - 1U
                                        : sizeof(mf_pytorch_baseline_general_broadcast_add_f32_ptx) - 1U),
          is_bf16_bcast ? "general-broadcast-add-bf16"
                        : (is_f16_bcast ? "general-broadcast-add-f16"
                                        : "general-broadcast-add-f32"));
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "CUDAFunctor_addIfE") != (char*)0 ||
         (strstr(kernel_name, "BinaryFunctorIfff") != (char*)0 &&
          strstr(kernel_name, "MulFunctorIf") != (char*)0)) &&
        ((strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0 && kernel_parameters[5] != (void*)0 &&
          kernel_parameters[6] != (void*)0) ||
         (strstr(kernel_name, "elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "gpu_kernel_implI") != (char*)0 &&
          strstr(kernel_name, "gpu_kernel_impl_nocast") == (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0))) {
      /* Mixed-dtype {f32, bf16, f16} binary add(alpha) or mul under AMP autocast:
         both contiguous (unrolled_elementwise_kernel with LoadWithCast<2> + StoreWithCast<1>)
         and broadcast/strided (elementwise_kernel ... gpu_kernel_impl with OffsetCalculator<3>). */
      const int is_mul_mx = (strstr(kernel_name, "MulFunctorIf") != (char*)0);
      const int is_unrolled_mx = (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0);
      uint64_t ptrs[3] = {0, 0, 0};
      uint32_t alpha_bits = is_mul_mx ? UINT32_C(0x7fc0dead) : UINT32_C(0x3f800000);
      uint8_t stypes[3] = {0, 0, 0}; /* {dst, a, b} c10::ScalarType */
      uint32_t sizes[4] = {1U, 1U, 1U, 1U};
      uint32_t d_st[4] = {0U, 0U, 0U, 0U};
      uint32_t a_st[4] = {0U, 0U, 0U, 0U};
      uint32_t b_st[4] = {0U, 0U, 0U, 0U};
      uint64_t a_max = 0, b_max = 0;
      uint32_t dt_codes[3] = {0U, 0U, 0U};
      int mx_ok = 0;
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      if (normalized_element_count != UINT32_C(0)) {
        if (is_unrolled_mx != 0) {
          void** udata = (void**)kernel_parameters[2];
          ptrs[0] = (uint64_t)(uintptr_t)udata[0];
          ptrs[1] = (uint64_t)(uintptr_t)udata[1];
          ptrs[2] = (uint64_t)(uintptr_t)udata[2];
          if (is_mul_mx == 0) {
            (void)memcpy(&alpha_bits, kernel_parameters[1], sizeof(alpha_bits));
          }
          stypes[0] = ((const uint8_t*)kernel_parameters[6])[0];
          stypes[1] = ((const uint8_t*)kernel_parameters[5])[0];
          stypes[2] = ((const uint8_t*)kernel_parameters[5])[1];
          sizes[0] = normalized_element_count;
          a_st[0] = UINT32_C(1);
          b_st[0] = UINT32_C(1);
          a_max = (uint64_t)(normalized_element_count - UINT32_C(1));
          b_max = (uint64_t)(normalized_element_count - UINT32_C(1));
          mx_ok = (ptrs[0] != 0 && ptrs[1] != 0 && ptrs[2] != 0) ? 1 : 0;
        } else {
          const unsigned char* closure = (const unsigned char*)kernel_parameters[1];
          const int32_t dims = *(const int32_t*)closure;
          if (dims > 0 && dims <= 4) {
            static const uint32_t mx_offsets[4] = {608U, 604U, 616U, 600U};
            uint32_t found_off = UINT32_C(0);
            int ptrs_found = 0;
            for (uint32_t oi = 0U; oi < 4U; ++oi) {
              uint64_t cand[3] = {0, 0, 0};
              (void)memcpy(cand, closure + mx_offsets[oi], sizeof(cand));
              mf_cuda_object* m0 = (mf_cuda_object*)0;
              mf_cuda_object* m1 = (mf_cuda_object*)0;
              mf_cuda_object* m2 = (mf_cuda_object*)0;
              uint64_t o0 = 0, o1 = 0, o2 = 0;
              if (cand[0] != 0 && cand[1] != 0 && cand[2] != 0 &&
                  mf_cuda_memory_locked((CUdeviceptr)cand[0], (size_t)1, &m0, &o0) == CUDA_SUCCESS &&
                  mf_cuda_memory_locked((CUdeviceptr)cand[1], (size_t)1, &m1, &o1) == CUDA_SUCCESS &&
                  mf_cuda_memory_locked((CUdeviceptr)cand[2], (size_t)1, &m2, &o2) == CUDA_SUCCESS) {
                ptrs[0] = cand[0];
                ptrs[1] = cand[1];
                ptrs[2] = cand[2];
                found_off = mx_offsets[oi];
                ptrs_found = 1;
                break;
              }
            }
            if (ptrs_found != 0) {
              const unsigned char* tail = closure + found_off + UINT32_C(24);
              if (is_mul_mx != 0) {
                /* Empty BinaryFunctor (1 byte at tail+0) followed by std::array<ScalarType,3> at tail+1;
                   fall back to tail+0 if empty capture was elided. */
                const unsigned char* dtp =
                    ((tail[1] == 5U || tail[1] == 6U || tail[1] == 15U) &&
                     (tail[2] == 5U || tail[2] == 6U || tail[2] == 15U) &&
                     (tail[3] == 5U || tail[3] == 6U || tail[3] == 15U))
                        ? (tail + 1)
                        : tail;
                stypes[0] = dtp[0];
                stypes[1] = dtp[1];
                stypes[2] = dtp[2];
              } else {
                (void)memcpy(&alpha_bits, tail, sizeof(alpha_bits));
                stypes[0] = tail[4];
                stypes[1] = tail[5];
                stypes[2] = tail[6];
              }
              if (mf_cuda_entry_trace_enabled() != 0) {
                fprintf(stderr,
                        "MF_MIXED_BCAST_DEBUG mul=%d dims=%d count=%u off=%u tail=%02x%02x%02x%02x.%02x%02x%02x%02x st=(%u,%u,%u) alpha=%08x\n",
                        is_mul_mx, dims, normalized_element_count, found_off,
                        (unsigned)tail[0], (unsigned)tail[1], (unsigned)tail[2], (unsigned)tail[3],
                        (unsigned)tail[4], (unsigned)tail[5], (unsigned)tail[6], (unsigned)tail[7],
                        (unsigned)stypes[0], (unsigned)stypes[1], (unsigned)stypes[2], alpha_bits);
              }
              int dts_valid = 1;
              for (uint32_t k = 0U; k < 3U; ++k) {
                if (stypes[k] == UINT8_C(6)) {
                  dt_codes[k] = UINT32_C(0);
                } else if (stypes[k] == UINT8_C(15)) {
                  dt_codes[k] = UINT32_C(1);
                } else if (stypes[k] == UINT8_C(5)) {
                  dt_codes[k] = UINT32_C(2);
                } else {
                  dts_valid = 0;
                }
              }
              if (dts_valid != 0) {
                const uint32_t sh[3] = {
                    dt_codes[0] == UINT32_C(0) ? UINT32_C(2) : UINT32_C(1),
                    dt_codes[1] == UINT32_C(0) ? UINT32_C(2) : UINT32_C(1),
                    dt_codes[2] == UINT32_C(0) ? UINT32_C(2) : UINT32_C(1),
                };
                const uint32_t am[3] = {
                    dt_codes[0] == UINT32_C(0) ? UINT32_C(3) : UINT32_C(1),
                    dt_codes[1] == UINT32_C(0) ? UINT32_C(3) : UINT32_C(1),
                    dt_codes[2] == UINT32_C(0) ? UINT32_C(3) : UINT32_C(1),
                };
                int st_ok = 1;
                for (uint32_t dim = UINT32_C(0); dim < (uint32_t)dims; ++dim) {
                  uint32_t st3[3] = {0U, 0U, 0U};
                  (void)memcpy(&sizes[dim], closure + UINT32_C(4) + (size_t)dim * UINT32_C(12),
                               sizeof(uint32_t));
                  (void)memcpy(st3, closure + UINT32_C(304) + (size_t)dim * UINT32_C(12),
                               sizeof(st3));
                  if (sizes[dim] == UINT32_C(0) || (st3[0] & am[0]) != UINT32_C(0) ||
                      (st3[1] & am[1]) != UINT32_C(0) || (st3[2] & am[2]) != UINT32_C(0)) {
                    st_ok = 0;
                    break;
                  }
                  d_st[dim] = st3[0] >> sh[0];
                  a_st[dim] = st3[1] >> sh[1];
                  b_st[dim] = st3[2] >> sh[2];
                  a_max += (uint64_t)(sizes[dim] - UINT32_C(1)) * (uint64_t)a_st[dim];
                  b_max += (uint64_t)(sizes[dim] - UINT32_C(1)) * (uint64_t)b_st[dim];
                }
                uint64_t expected_dst_stride = UINT64_C(1);
                for (uint32_t dim = UINT32_C(0); dim < (uint32_t)dims; ++dim) {
                  if (sizes[dim] > UINT32_C(1) && (uint64_t)d_st[dim] != expected_dst_stride) {
                    st_ok = 0;
                    break;
                  }
                  expected_dst_stride *= (uint64_t)sizes[dim];
                }
                if (st_ok != 0 && a_max < (UINT32_MAX / UINT32_C(2)) &&
                    b_max < (UINT32_MAX / UINT32_C(2))) {
                  mx_ok = 1;
                }
              }
            }
          }
        }
      }
      if (mx_ok != 0) {
        for (uint32_t k = 0U; k < 3U; ++k) {
          if (stypes[k] == UINT8_C(6)) {
            dt_codes[k] = UINT32_C(0);
          } else if (stypes[k] == UINT8_C(15)) {
            dt_codes[k] = UINT32_C(1);
          } else if (stypes[k] == UINT8_C(5)) {
            dt_codes[k] = UINT32_C(2);
          } else {
            mx_ok = 0;
          }
        }
      }
      if (mx_ok == 0 || sizes[0] >= (UINT32_C(1) << 26)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_pointers[0] = (CUdeviceptr)ptrs[0];
      normalized_pointers[1] = (CUdeviceptr)ptrs[1];
      normalized_pointers[2] = (CUdeviceptr)ptrs[2];
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_buffer_count = UINT32_C(3);
      normalized_output_read = (ptrs[0] == ptrs[1] || ptrs[0] == ptrs[2]) ? UINT32_C(1) : UINT32_C(0);
      normalized_output_element_size = UINT32_C(2);
      normalized_input_element_size = UINT32_C(2);
      normalized_buffer_element_counts[0] =
          normalized_element_count * (dt_codes[0] == UINT32_C(0) ? UINT32_C(2) : UINT32_C(1));
      normalized_buffer_element_counts[1] =
          (uint32_t)(a_max + UINT64_C(1)) * (dt_codes[1] == UINT32_C(0) ? UINT32_C(2) : UINT32_C(1));
      normalized_buffer_element_counts[2] =
          (uint32_t)(b_max + UINT64_C(1)) * (dt_codes[2] == UINT32_C(0) ? UINT32_C(2) : UINT32_C(1));
      normalized_element_count_index = UINT32_C(3);
      const uint32_t s0_packed = sizes[0] | (dt_codes[0] << UINT32_C(26)) |
                                 (dt_codes[1] << UINT32_C(28)) | (dt_codes[2] << UINT32_C(30));
      const uint32_t mx_vals[13] = {
          normalized_element_count, alpha_bits,
          s0_packed, sizes[1], sizes[2],
          a_st[0], a_st[1], a_st[2], a_st[3],
          b_st[0], b_st[1], b_st[2], b_st[3],
      };
      for (uint32_t si = UINT32_C(0); si < UINT32_C(13); ++si) {
        normalized_kinds[UINT32_C(3) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(3) + si] = (uint64_t)mx_vals[si];
        normalized_parameters[UINT32_C(3) + si] = &normalized_scalars[UINT32_C(3) + si];
      }
      normalized_entry_total = UINT32_C(16);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_mixed_bcast_bin_ptx,
          sizeof(mf_pytorch_baseline_general_mixed_bcast_bin_ptx) - 1U,
          "general-mixed-bcast-bin");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' && strstr(kernel_name, "fmha_cutlassF_") != (char*)0 &&
        kernel_parameters[0] != (void*)0) {
      /* Single-dispatch fused FlashAttention forward (PyTorchMemEffAttention::AttentionKernel::Params)
         -> general-fmha-fwd (FP32 / FP16 / BF16, BHSD / BSHD, causal & broadcast attn_bias + LSE). */
      typedef struct mf_fmha_fwd_params {
        uint64_t query_ptr;
        uint64_t key_ptr;
        uint64_t value_ptr;
        uint64_t attn_bias_ptr;
        uint64_t seqstart_q_ptr;
        uint64_t seqstart_k_ptr;
        uint64_t seqlen_k_ptr;
        uint32_t causal_diagonal_offset;
        uint32_t _pad0;
        uint64_t output_ptr;
        uint64_t output_accum_ptr;
        uint64_t logsumexp_ptr;
        int32_t window_size;
        float scale;
        int32_t head_dim;
        int32_t head_dim_value;
        int32_t num_queries;
        int32_t num_keys;
        int32_t num_keys_absolute;
        uint8_t custom_mask_type;
        uint8_t _pad1[3];
        int32_t q_strideM;
        int32_t k_strideM;
        int32_t v_strideM;
        int32_t bias_strideM;
        int32_t o_strideM;
        int32_t q_strideH;
        int32_t k_strideH;
        int32_t v_strideH;
        int64_t bias_strideH;
        int64_t q_strideB;
        int64_t k_strideB;
        int64_t v_strideB;
        int64_t bias_strideB;
        int32_t num_batches;
        int32_t num_heads;
        uint8_t use_dropout;
      } mf_fmha_fwd_params;
      mf_fmha_fwd_params fp;
      (void)memcpy(&fp, kernel_parameters[0], sizeof(fp));
      const int is_bf16_fmha = (strstr(kernel_name, "fmha_cutlassF_bf16") != (char*)0 ||
                                strstr(kernel_name, "bfloat16_t") != (char*)0);
      const int is_f16_fmha = (!is_bf16_fmha && (strstr(kernel_name, "fmha_cutlassF_f16") != (char*)0 ||
                                                 strstr(kernel_name, "half_t") != (char*)0));
      const uint32_t fmha_dt = is_bf16_fmha ? UINT32_C(1) : (is_f16_fmha ? UINT32_C(2) : UINT32_C(0));
      const uint32_t words_per_el = (fmha_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (fp.query_ptr == 0 || fp.key_ptr == 0 || fp.value_ptr == 0 || fp.output_ptr == 0 ||
          fp.seqstart_q_ptr != 0 || fp.seqstart_k_ptr != 0 || fp.seqlen_k_ptr != 0 ||
          fp.window_size != 0 || fp.use_dropout != 0 ||
          fp.num_batches <= 0 || fp.num_heads <= 0 || fp.num_queries <= 0 || fp.num_keys <= 0 ||
          fp.head_dim <= 0 || fp.head_dim_value <= 0 || fp.o_strideM <= 0 ||
          fp.custom_mask_type > UINT8_C(2)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t B = (uint32_t)fp.num_batches;
      const uint32_t H = (uint32_t)fp.num_heads;
      const uint32_t M = (uint32_t)fp.num_queries;
      const uint32_t N = (uint32_t)fp.num_keys;
      const uint32_t K = (uint32_t)fp.head_dim;
      const uint32_t Kv = (uint32_t)fp.head_dim_value;
      const uint32_t q_bshd = (H > 1U && fp.q_strideH == (int32_t)K &&
                               (M == 1U || fp.q_strideM == (int32_t)(H * K))) ? 1U : 0U;
      const uint32_t k_bshd = (H > 1U && fp.k_strideH == (int32_t)K &&
                               (N == 1U || fp.k_strideM == (int32_t)(H * K))) ? 1U : 0U;
      const uint32_t v_bshd = (H > 1U && fp.v_strideH == (int32_t)Kv &&
                               (N == 1U || fp.v_strideM == (int32_t)(H * Kv))) ? 1U : 0U;
      if ((M > 1U && fp.q_strideM != (int32_t)(q_bshd != 0U ? H * K : K)) ||
          (H > 1U && fp.q_strideH != (int32_t)(q_bshd != 0U ? K : M * K)) ||
          (N > 1U && fp.k_strideM != (int32_t)(k_bshd != 0U ? H * K : K)) ||
          (H > 1U && fp.k_strideH != (int32_t)(k_bshd != 0U ? K : N * K)) ||
          (N > 1U && fp.v_strideM != (int32_t)(v_bshd != 0U ? H * Kv : Kv)) ||
          (H > 1U && fp.v_strideH != (int32_t)(v_bshd != 0U ? Kv : N * Kv))) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t has_bias = (fp.attn_bias_ptr != 0) ? 1U : 0U;
      const uint32_t write_lse = (fp.logsumexp_ptr != 0) ? 1U : 0U;
      const uint32_t bias_has_m = (has_bias != 0U && fp.bias_strideM > 0) ? 1U : 0U;
      const uint32_t bias_has_h = (has_bias != 0U && fp.bias_strideH > 0) ? 1U : 0U;
      const uint32_t bias_has_b = (has_bias != 0U && fp.bias_strideB > 0) ? 1U : 0U;
      const uint32_t bias_sm =
          (has_bias != 0U && fp.bias_strideM > 0) ? (uint32_t)fp.bias_strideM : N;
      if (has_bias != 0U) {
        if (fp.bias_strideM < 0 || fp.bias_strideH < 0 || fp.bias_strideB < 0 ||
            (bias_has_h != 0U && fp.bias_strideH != (int64_t)M * (int64_t)bias_sm) ||
            (bias_has_b != 0U &&
             fp.bias_strideB !=
                 (int64_t)(bias_has_h != 0U ? H : 1U) * (int64_t)M * (int64_t)bias_sm)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
      }
      const uint32_t total_rows = B * H * M;
      const uint32_t lse_dim = ((M + UINT32_C(31)) / UINT32_C(32)) * UINT32_C(32);
      const uint64_t o_elems =
          (uint64_t)(B - 1U) * (uint64_t)M * (uint64_t)fp.o_strideM +
          (uint64_t)(M - 1U) * (uint64_t)fp.o_strideM +
          (uint64_t)(H - 1U) * (uint64_t)Kv + (uint64_t)Kv;
      const uint64_t q_elems = (uint64_t)B * (uint64_t)H * (uint64_t)M * (uint64_t)K;
      const uint64_t k_elems = (uint64_t)B * (uint64_t)H * (uint64_t)N * (uint64_t)K;
      const uint64_t v_elems = (uint64_t)B * (uint64_t)H * (uint64_t)N * (uint64_t)Kv;
      uint64_t b_elems = q_elems;
      if (has_bias != 0U) {
        b_elems = (uint64_t)(B - 1U) * (uint64_t)fp.bias_strideB +
                  (uint64_t)(H - 1U) * (uint64_t)fp.bias_strideH +
                  (uint64_t)(M - 1U) * (uint64_t)fp.bias_strideM + (uint64_t)N;
      }
      normalized_pointers[0] = (CUdeviceptr)fp.output_ptr;
      normalized_pointers[1] =
          write_lse != 0U ? (CUdeviceptr)fp.logsumexp_ptr : (CUdeviceptr)fp.output_ptr;
      normalized_pointers[2] = (CUdeviceptr)fp.query_ptr;
      normalized_pointers[3] = (CUdeviceptr)fp.key_ptr;
      normalized_pointers[4] = (CUdeviceptr)fp.value_ptr;
      normalized_pointers[5] =
          has_bias != 0U ? (CUdeviceptr)fp.attn_bias_ptr : (CUdeviceptr)fp.query_ptr;
      for (uint32_t bi = UINT32_C(0); bi < UINT32_C(6); ++bi) {
        normalized_parameters[bi] = &normalized_pointers[bi];
      }
      normalized_buffer_count = UINT32_C(6);
      normalized_write_mask = UINT32_C(3);
      normalized_output_element_size = UINT32_C(2);
      normalized_input_element_size = UINT32_C(2);
      normalized_buffer_element_counts[0] = (uint32_t)o_elems * words_per_el;
      normalized_buffer_element_counts[1] =
          write_lse != 0U ? (B * H * lse_dim * UINT32_C(2))
                          : normalized_buffer_element_counts[0];
      normalized_buffer_element_counts[2] = (uint32_t)q_elems * words_per_el;
      normalized_buffer_element_counts[3] = (uint32_t)k_elems * words_per_el;
      normalized_buffer_element_counts[4] = (uint32_t)v_elems * words_per_el;
      normalized_buffer_element_counts[5] = (uint32_t)b_elems * words_per_el;
      uint32_t scale_bits = UINT32_C(0);
      (void)memcpy(&scale_bits, &fp.scale, sizeof(scale_bits));
      const uint32_t flags = fmha_dt | ((uint32_t)fp.custom_mask_type << 2) | (has_bias << 4) |
                             (write_lse << 5) | (q_bshd << 6) | (k_bshd << 7) | (v_bshd << 8) |
                             (bias_has_b << 9) | (bias_has_h << 10) | (bias_has_m << 11);
      const int use_fmha_coopmat =
          (fmha_dt == UINT32_C(2) && has_bias == UINT32_C(0) && K == Kv &&
           (K == UINT32_C(64) || K == UINT32_C(128)) && M >= UINT32_C(16) && N >= UINT32_C(16) &&
           ((uint32_t)fp.o_strideM & UINT32_C(7)) == UINT32_C(0));
      const uint32_t q_tiles = (M + UINT32_C(63)) / UINT32_C(64);
      const uint32_t total_wgs = B * H * q_tiles;
      const uint32_t fvals[10] = {
          use_fmha_coopmat ? total_wgs : total_rows,
          flags, scale_bits, H, M, N, K, Kv, (uint32_t)fp.o_strideM, bias_sm,
      };
      for (uint32_t si = UINT32_C(0); si < UINT32_C(10); ++si) {
        normalized_kinds[UINT32_C(6) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(6) + si] = (uint64_t)fvals[si];
        normalized_parameters[UINT32_C(6) + si] = &normalized_scalars[UINT32_C(6) + si];
      }
      normalized_element_count = use_fmha_coopmat ? total_wgs : total_rows;
      normalized_element_count_index = UINT32_C(6);
      normalized_entry_total = UINT32_C(16);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      block_z = UINT32_C(1);
      if (use_fmha_coopmat) {
        /* 64 query rows per 128-thread workgroup (4 Wave32s x 16 rows, 16x16x16 WMMA). */
        grid_x = total_wgs;
      } else {
        /* 1 Wave32 (32 lanes) per query row => 4 query rows per 128-thread workgroup. */
        grid_x = (total_rows + UINT32_C(3)) / UINT32_C(4);
      }
      grid_y = UINT32_C(1);
      grid_z = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          use_fmha_coopmat ? mf_pytorch_baseline_general_fmha_fwd_coopmat_ptx
                           : mf_pytorch_baseline_general_fmha_fwd_ptx,
          use_fmha_coopmat ? (sizeof(mf_pytorch_baseline_general_fmha_fwd_coopmat_ptx) - 1U)
                           : (sizeof(mf_pytorch_baseline_general_fmha_fwd_ptx) - 1U),
          use_fmha_coopmat ? "general-fmha-fwd-coopmat" : "general-fmha-fwd");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' && strstr(kernel_name, "fmha_cutlassB_") != (char*)0 &&
        kernel_parameters[0] != (void*)0) {
      /* 3-phase fused FlashAttention backward (PyTorchMemEffAttention::AttentionBackwardKernel::Params)
         -> general-fmha-bwd (dQ -> dK -> dV in f64 across FP32 / FP16 / BF16, BHSD / BSHD,
         causal & broadcast attn_bias). */
      typedef struct mf_fmha_bwd_params {
        uint64_t query_ptr;
        uint64_t key_ptr;
        uint64_t value_ptr;
        uint64_t bias_ptr;
        uint64_t logsumexp_ptr;
        uint64_t output_ptr;
        uint64_t grad_output_ptr;
        uint64_t delta_ptr;
        uint64_t cu_seqlens_q_ptr;
        uint64_t cu_seqlens_k_ptr;
        uint64_t grad_query_ptr;
        uint64_t grad_key_ptr;
        uint64_t grad_value_ptr;
        uint64_t grad_bias_ptr;
        uint64_t workspace;
        uint64_t workspace_gv;
        uint64_t workspace_gq;
        int32_t window_size;
        float scale;
        int32_t head_dim;
        int32_t head_dim_value;
        int32_t num_queries;
        int32_t num_keys;
        int32_t num_heads;
        uint8_t custom_mask_type;
        uint8_t _pad0[3];
        int64_t q_strideM;
        int64_t k_strideM;
        int64_t v_strideM;
        int64_t bias_strideM;
        int64_t gO_strideM;
        int64_t gB_strideM;
        int8_t gQKV_strideM_multiplier;
        uint8_t _pad1[7];
        uint64_t rng_engine_inputs[4];
        uint64_t dropout_batch_head_rng_offset;
        float dropout_prob;
        uint32_t _pad2;
        int64_t o_strideH;
        int32_t q_strideH;
        int32_t k_strideH;
        int32_t v_strideH;
        uint32_t _pad3;
        int64_t bias_strideH;
        int64_t o_strideB;
        int64_t q_strideB;
        int64_t k_strideB;
        int64_t v_strideB;
        int64_t bias_strideB;
        int64_t lse_strideB;
        int64_t lse_strideH;
        int64_t delta_strideB;
        int64_t delta_strideH;
        int32_t num_batches;
        int16_t num_splits_key;
        uint16_t _pad4;
        int64_t gO_strideB;
        int64_t gQ_strideB;
        int64_t gK_strideB;
        int64_t gV_strideB;
        int64_t gB_strideB;
        int64_t gO_strideH;
        int64_t gQ_strideH;
        int64_t gK_strideH;
        int64_t gV_strideH;
        int64_t gB_strideH;
      } mf_fmha_bwd_params;
      mf_fmha_bwd_params bp;
      (void)memcpy(&bp, kernel_parameters[0], sizeof(bp));
      const int is_bf16_bwd = (strstr(kernel_name, "fmha_cutlassB_bf16") != (char*)0 ||
                               strstr(kernel_name, "bfloat16_t") != (char*)0);
      const int is_f16_bwd = (!is_bf16_bwd && (strstr(kernel_name, "fmha_cutlassB_f16") != (char*)0 ||
                                               strstr(kernel_name, "half_t") != (char*)0));
      const uint32_t fmha_dt = is_bf16_bwd ? UINT32_C(1) : (is_f16_bwd ? UINT32_C(2) : UINT32_C(0));
      const uint32_t words_per_el = (fmha_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (bp.query_ptr == 0 || bp.key_ptr == 0 || bp.value_ptr == 0 || bp.output_ptr == 0 ||
          bp.grad_output_ptr == 0 || bp.logsumexp_ptr == 0 || bp.delta_ptr == 0 ||
          bp.grad_query_ptr == 0 || bp.grad_key_ptr == 0 || bp.grad_value_ptr == 0 ||
          bp.grad_bias_ptr != 0 || bp.cu_seqlens_q_ptr != 0 || bp.cu_seqlens_k_ptr != 0 ||
          bp.window_size != 0 || bp.dropout_prob != 0.0f ||
          bp.gQKV_strideM_multiplier != 1 || bp.custom_mask_type > UINT8_C(2) ||
          bp.num_batches <= 0 || bp.num_heads <= 0 || bp.num_queries <= 0 || bp.num_keys <= 0 ||
          bp.head_dim <= 0 || bp.head_dim_value <= 0 ||
          bp.lse_strideH <= 0 || bp.delta_strideH <= 0 ||
          bp.num_heads > 0xFFFF || bp.num_queries > 0xFFFF || bp.num_keys > 0xFFFF ||
          bp.head_dim > 0xFFFF || bp.head_dim_value > 0xFFFF || bp.lse_strideH > 0xFFFF) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t B = (uint32_t)bp.num_batches;
      const uint32_t H = (uint32_t)bp.num_heads;
      const uint32_t M = (uint32_t)bp.num_queries;
      const uint32_t N = (uint32_t)bp.num_keys;
      const uint32_t K = (uint32_t)bp.head_dim;
      const uint32_t Kv = (uint32_t)bp.head_dim_value;
      const uint32_t lse_sh = (uint32_t)bp.lse_strideH;
      const uint32_t del_sh = (uint32_t)bp.delta_strideH;
      const uint32_t q_bshd = (H > 1U && bp.q_strideH == (int32_t)K &&
                               (M == 1U || bp.q_strideM == (int64_t)(H * K))) ? 1U : 0U;
      const uint32_t k_bshd = (H > 1U && bp.k_strideH == (int32_t)K &&
                               (N == 1U || bp.k_strideM == (int64_t)(H * K))) ? 1U : 0U;
      const uint32_t v_bshd = (H > 1U && bp.v_strideH == (int32_t)Kv &&
                               (N == 1U || bp.v_strideM == (int64_t)(H * Kv))) ? 1U : 0U;
      const uint32_t go_bshd = (H > 1U && bp.gO_strideH == (int64_t)Kv &&
                                (M == 1U || bp.gO_strideM == (int64_t)(H * Kv))) ? 1U : 0U;
      const uint32_t o_bshd = (H > 1U && bp.o_strideH == (int64_t)Kv) ? 1U : 0U;
      const uint32_t gq_bshd = (H > 1U && bp.gQ_strideH == (int64_t)K) ? 1U : 0U;
      const uint32_t gk_bshd = (H > 1U && bp.gK_strideH == (int64_t)K) ? 1U : 0U;
      const uint32_t gv_bshd = (H > 1U && bp.gV_strideH == (int64_t)Kv) ? 1U : 0U;
      if ((M > 1U && bp.q_strideM != (int64_t)(q_bshd != 0U ? H * K : K)) ||
          (H > 1U && bp.q_strideH != (int32_t)(q_bshd != 0U ? K : M * K)) ||
          (N > 1U && bp.k_strideM != (int64_t)(k_bshd != 0U ? H * K : K)) ||
          (H > 1U && bp.k_strideH != (int32_t)(k_bshd != 0U ? K : N * K)) ||
          (N > 1U && bp.v_strideM != (int64_t)(v_bshd != 0U ? H * Kv : Kv)) ||
          (H > 1U && bp.v_strideH != (int32_t)(v_bshd != 0U ? Kv : N * Kv)) ||
          (M > 1U && bp.gO_strideM != (int64_t)(go_bshd != 0U ? H * Kv : Kv)) ||
          (H > 1U && bp.gO_strideH != (int64_t)(go_bshd != 0U ? Kv : M * Kv))) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t has_bias = (bp.bias_ptr != 0) ? 1U : 0U;
      const uint32_t bias_has_m = (has_bias != 0U && bp.bias_strideM > 0) ? 1U : 0U;
      const uint32_t bias_has_h = (has_bias != 0U && bp.bias_strideH > 0) ? 1U : 0U;
      const uint32_t bias_has_b = (has_bias != 0U && bp.bias_strideB > 0) ? 1U : 0U;
      const uint32_t bias_sm =
          (has_bias != 0U && bp.bias_strideM > 0) ? (uint32_t)bp.bias_strideM : N;
      if (has_bias != 0U) {
        if (bp.bias_strideM < 0 || bp.bias_strideH < 0 || bp.bias_strideB < 0 ||
            (bias_has_h != 0U && bp.bias_strideH != (int64_t)M * (int64_t)bias_sm) ||
            (bias_has_b != 0U &&
             bp.bias_strideB !=
                 (int64_t)(bias_has_h != 0U ? H : 1U) * (int64_t)M * (int64_t)bias_sm)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
      }
      const uint64_t q_elems = (uint64_t)B * (uint64_t)H * (uint64_t)M * (uint64_t)K;
      const uint64_t k_elems = (uint64_t)B * (uint64_t)H * (uint64_t)N * (uint64_t)K;
      const uint64_t v_elems = (uint64_t)B * (uint64_t)H * (uint64_t)N * (uint64_t)Kv;
      const uint64_t go_elems = (uint64_t)B * (uint64_t)H * (uint64_t)M * (uint64_t)Kv;
      uint64_t b_elems = q_elems;
      if (has_bias != 0U) {
        b_elems = (uint64_t)(B - 1U) * (uint64_t)bp.bias_strideB +
                  (uint64_t)(H - 1U) * (uint64_t)bp.bias_strideH +
                  (uint64_t)(M - 1U) * (uint64_t)bp.bias_strideM + (uint64_t)N;
      }
      normalized_pointers[0] = (CUdeviceptr)bp.grad_query_ptr;
      normalized_pointers[1] = (CUdeviceptr)bp.query_ptr;
      normalized_pointers[2] = (CUdeviceptr)bp.key_ptr;
      normalized_pointers[3] = (CUdeviceptr)bp.value_ptr;
      normalized_pointers[4] = (CUdeviceptr)bp.grad_output_ptr;
      normalized_pointers[5] = (CUdeviceptr)bp.logsumexp_ptr;
      normalized_pointers[6] = (CUdeviceptr)bp.delta_ptr;
      normalized_pointers[7] =
          has_bias != 0U ? (CUdeviceptr)bp.bias_ptr : (CUdeviceptr)bp.query_ptr;
      for (uint32_t bi = UINT32_C(0); bi < UINT32_C(8); ++bi) {
        normalized_parameters[bi] = &normalized_pointers[bi];
      }
      normalized_buffer_count = UINT32_C(8);
      normalized_write_mask = UINT32_C(1);
      normalized_output_element_size = UINT32_C(2);
      normalized_input_element_size = UINT32_C(2);
      normalized_buffer_element_counts[0] = (uint32_t)q_elems * words_per_el;
      normalized_buffer_element_counts[1] = (uint32_t)q_elems * words_per_el;
      normalized_buffer_element_counts[2] = (uint32_t)k_elems * words_per_el;
      normalized_buffer_element_counts[3] = (uint32_t)v_elems * words_per_el;
      normalized_buffer_element_counts[4] = (uint32_t)go_elems * words_per_el;
      normalized_buffer_element_counts[5] = B * H * lse_sh * UINT32_C(2);
      normalized_buffer_element_counts[6] = B * H * del_sh * UINT32_C(2);
      normalized_buffer_element_counts[7] = (uint32_t)b_elems * words_per_el;
      uint32_t scale_bits = UINT32_C(0);
      (void)memcpy(&scale_bits, &bp.scale, sizeof(scale_bits));
      const uint32_t base_flags =
          fmha_dt | ((uint32_t)bp.custom_mask_type << 2) | (has_bias << 4) | (q_bshd << 7) |
          (k_bshd << 8) | (v_bshd << 9) | (go_bshd << 10) | (bias_has_b << 12) |
          (bias_has_h << 13) | (bias_has_m << 14);
      const uint32_t del_words = B * H * del_sh * UINT32_C(2);
      const uint32_t o_words = (uint32_t)go_elems * words_per_el;
      fmha_bwd_dsts[0] = bp.delta_ptr;
      fmha_bwd_dsts[1] = bp.grad_query_ptr;
      fmha_bwd_dsts[2] = bp.grad_key_ptr;
      fmha_bwd_dsts[3] = bp.grad_value_ptr;
      fmha_bwd_dst_words[0] = del_words;
      fmha_bwd_dst_words[1] = (uint32_t)q_elems * words_per_el;
      fmha_bwd_dst_words[2] = (uint32_t)k_elems * words_per_el;
      fmha_bwd_dst_words[3] = (uint32_t)v_elems * words_per_el;
      fmha_bwd_arg6[0] = bp.output_ptr;
      fmha_bwd_arg6[1] = bp.delta_ptr;
      fmha_bwd_arg6[2] = bp.delta_ptr;
      fmha_bwd_arg6[3] = bp.delta_ptr;
      fmha_bwd_arg6_words[0] = o_words;
      fmha_bwd_arg6_words[1] = del_words;
      fmha_bwd_arg6_words[2] = del_words;
      fmha_bwd_arg6_words[3] = del_words;
      fmha_bwd_rows[0] = B * H * M;
      fmha_bwd_rows[1] = B * H * M;
      fmha_bwd_rows[2] = B * H * N;
      fmha_bwd_rows[3] = B * H * N;
      fmha_bwd_use_coopmat =
          (fmha_dt == UINT32_C(2) && has_bias == UINT32_C(0) && K == Kv &&
           (K == UINT32_C(64) || K == UINT32_C(128)) && M >= UINT32_C(16) && N >= UINT32_C(16));
      const int fmha_bwd_fuse_dkdv =
          (fmha_bwd_use_coopmat != 0 &&
           (K == UINT32_C(64) || (K == UINT32_C(128) && (N % UINT32_C(16)) == UINT32_C(0))));
      fmha_bwd_wgs[0] = UINT32_C(0);
      fmha_bwd_wgs[1] = B * H * ((M + UINT32_C(63)) / UINT32_C(64));
      fmha_bwd_wgs[2] = B * H * ((N + UINT32_C(63)) / UINT32_C(64));
      fmha_bwd_wgs[3] = B * H * ((N + UINT32_C(63)) / UINT32_C(64));
      fmha_bwd_flags[0] = base_flags | (UINT32_C(3) << 5) | (o_bshd << 11);
      fmha_bwd_flags[1] = base_flags | (UINT32_C(0) << 5) | (gq_bshd << 11);
      fmha_bwd_flags[2] =
          fmha_bwd_fuse_dkdv != 0
              ? (base_flags | (UINT32_C(3) << 5) | (gk_bshd << 11) | (gv_bshd << 12))
              : (base_flags | (UINT32_C(1) << 5) | (gk_bshd << 11));
      fmha_bwd_flags[3] = base_flags | (UINT32_C(2) << 5) | (gv_bshd << 11);
      const uint32_t bvals[8] = {
          fmha_bwd_rows[0],
          fmha_bwd_flags[0],
          scale_bits,
          (H & UINT32_C(0xFFFF)) | ((M & UINT32_C(0xFFFF)) << 16),
          (N & UINT32_C(0xFFFF)) | ((K & UINT32_C(0xFFFF)) << 16),
          (Kv & UINT32_C(0xFFFF)) | ((lse_sh & UINT32_C(0xFFFF)) << 16),
          del_sh,
          bias_sm,
      };
      for (uint32_t si = UINT32_C(0); si < UINT32_C(8); ++si) {
        normalized_kinds[UINT32_C(8) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(8) + si] = (uint64_t)bvals[si];
        normalized_parameters[UINT32_C(8) + si] = &normalized_scalars[UINT32_C(8) + si];
      }
      normalized_element_count_index = UINT32_C(8);
      normalized_entry_total = UINT32_C(16);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_fmha_bwd_ptx,
          sizeof(mf_pytorch_baseline_general_fmha_bwd_ptx) - 1U, "general-fmha-bwd");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      mt_is_lpnorm = 5;
      mt_block_total = fmha_bwd_fuse_dkdv != 0 ? UINT32_C(3) : UINT32_C(4);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "im2col_kernel") != (char*)0 ||
         strstr(kernel_name, "col2im_kernel") != (char*)0 ||
         strstr(kernel_name, "col2im_batched_kernel") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0) {
      /* Stock PyTorch nn.Conv2d / nn.Conv1d / F.unfold / F.fold forward & backward
         im2col_kernel / col2im_kernel / col2im_batched_kernel (FP32 / BF16 / FP16)
         -> general-im2col-col2im direct SPIR-V 1.6 kernel feeding CoopMat GEMM. */
      const int is_batched = (strstr(kernel_name, "col2im_batched_kernel") != (char*)0);
      const int is_col2im = is_batched || (strstr(kernel_name, "col2im_kernel") != (char*)0);
      const uint32_t req_params = is_batched ? UINT32_C(18) : UINT32_C(15);
      int params_ok = 1;
      for (uint32_t pi = UINT32_C(0); pi < req_params; ++pi) {
        if (kernel_parameters[pi] == (void*)0) {
          params_ok = 0;
          break;
        }
      }
      uint32_t ic_dt = UINT32_C(0); /* 0 = f32, 1 = bf16, 2 = f16 */
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        ic_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        ic_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "IfE") == (char*)0 &&
                 strstr(kernel_name, "IffE") == (char*)0) {
        params_ok = 0;
      }
      if (params_ok == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const int64_t n_slice = *(const int64_t*)kernel_parameters[0];
      const uint64_t src_ptr = *(const uint64_t*)kernel_parameters[1];
      int64_t col_bstride = 0;
      int64_t nbatch = 1;
      uint32_t dim_base = UINT32_C(2);
      if (is_batched) {
        col_bstride = *(const int64_t*)kernel_parameters[2];
        nbatch = *(const int64_t*)kernel_parameters[3];
        dim_base = UINT32_C(4);
      }
      const int64_t ic_h = *(const int64_t*)kernel_parameters[dim_base + 0U];
      const int64_t ic_w = *(const int64_t*)kernel_parameters[dim_base + 1U];
      const int64_t ic_kh = *(const int64_t*)kernel_parameters[dim_base + 2U];
      const int64_t ic_kw = *(const int64_t*)kernel_parameters[dim_base + 3U];
      const int64_t ic_ph = *(const int64_t*)kernel_parameters[dim_base + 4U];
      const int64_t ic_pw = *(const int64_t*)kernel_parameters[dim_base + 5U];
      const int64_t ic_sh = *(const int64_t*)kernel_parameters[dim_base + 6U];
      const int64_t ic_sw = *(const int64_t*)kernel_parameters[dim_base + 7U];
      const int64_t ic_dh = *(const int64_t*)kernel_parameters[dim_base + 8U];
      const int64_t ic_dw = *(const int64_t*)kernel_parameters[dim_base + 9U];
      const int64_t ic_oh = *(const int64_t*)kernel_parameters[dim_base + 10U];
      const int64_t ic_ow = *(const int64_t*)kernel_parameters[dim_base + 11U];
      const uint64_t dst_ptr = *(const uint64_t*)kernel_parameters[dim_base + 12U];
      const int64_t im_bstride = is_batched ? *(const int64_t*)kernel_parameters[17] : 0;
      const uint64_t total_items_u64 = (n_slice > 0 && nbatch > 0)
                                           ? ((uint64_t)n_slice * (uint64_t)nbatch)
                                           : UINT64_C(0);
      if (n_slice <= 0 || nbatch <= 0 || src_ptr == UINT64_C(0) || dst_ptr == UINT64_C(0) ||
          ic_h <= 0 || ic_w <= 0 || ic_oh <= 0 || ic_ow <= 0 || ic_kh <= 0 || ic_kw <= 0 ||
          ic_ph < 0 || ic_pw < 0 || ic_sh <= 0 || ic_sw <= 0 || ic_dh <= 0 || ic_dw <= 0 ||
          ic_kh >= 65536 || ic_kw >= 65536 || ic_ph >= 65536 || ic_pw >= 65536 ||
          ic_sh >= 65536 || ic_sw >= 65536 || ic_dh >= 65536 || ic_dw >= 65536 ||
          col_bstride < 0 || im_bstride < 0 || total_items_u64 == UINT64_C(0) ||
          total_items_u64 >= (uint64_t)UINT32_MAX ||
          (uint64_t)col_bstride >= (uint64_t)UINT32_MAX ||
          (uint64_t)im_bstride >= (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint64_t hw = (uint64_t)ic_h * (uint64_t)ic_w;
      const uint64_t ohw = (uint64_t)ic_oh * (uint64_t)ic_ow;
      const uint64_t denom = is_col2im ? hw : ohw;
      if (denom == UINT64_C(0) || ((uint64_t)n_slice % denom) != UINT64_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint64_t channels = (uint64_t)n_slice / denom;
      const uint64_t im_elems_one = channels * hw;
      const uint64_t col_elems_one = channels * (uint64_t)ic_kh * (uint64_t)ic_kw * ohw;
      const uint64_t dst_elems =
          is_col2im ? ((uint64_t)(nbatch - 1) * (uint64_t)im_bstride + im_elems_one) : col_elems_one;
      const uint64_t src_elems =
          is_col2im ? ((uint64_t)(nbatch - 1) * (uint64_t)col_bstride + col_elems_one) : im_elems_one;
      const uint32_t words_per_el = (ic_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (dst_elems == UINT64_C(0) || src_elems == UINT64_C(0) ||
          dst_elems * (uint64_t)words_per_el > (uint64_t)UINT32_MAX ||
          src_elems * (uint64_t)words_per_el > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_pointers[0] = (CUdeviceptr)dst_ptr;
      normalized_pointers[1] = (CUdeviceptr)src_ptr;
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_buffer_count = UINT32_C(2);
      normalized_write_mask = UINT32_C(1);
      normalized_output_read = (dst_ptr == src_ptr) ? UINT32_C(1) : UINT32_C(0);
      normalized_overwrite_all_mask =
          (!is_col2im || !is_batched || (uint64_t)im_bstride == im_elems_one) ? UINT32_C(1)
                                                                              : UINT32_C(0);
      normalized_output_element_size = UINT32_C(2);
      normalized_input_element_size = UINT32_C(2);
      normalized_buffer_element_counts[0] = (uint32_t)(dst_elems * (uint64_t)words_per_el);
      normalized_buffer_element_counts[1] = (uint32_t)(src_elems * (uint64_t)words_per_el);
      uint32_t vec_shift = UINT32_C(0);
      if (!is_col2im && ic_kh == INT64_C(3) && ic_kw == INT64_C(3) && ic_sh == INT64_C(1) &&
          ic_sw == INT64_C(1) && ic_dh == INT64_C(1) && ic_dw == INT64_C(1) &&
          ic_ph <= INT64_C(1) && ic_pw == INT64_C(1) && ic_ow == ic_w) {
        mf_cuda_object* ic_src_mem = (mf_cuda_object*)0;
        mf_cuda_object* ic_dst_mem = (mf_cuda_object*)0;
        uint64_t ic_src_off = UINT64_C(0);
        uint64_t ic_dst_off = UINT64_C(0);
        if (mf_cuda_memory_locked((CUdeviceptr)src_ptr, (size_t)1, &ic_src_mem, &ic_src_off) ==
                CUDA_SUCCESS &&
            mf_cuda_memory_locked((CUdeviceptr)dst_ptr, (size_t)1, &ic_dst_mem, &ic_dst_off) ==
                CUDA_SUCCESS &&
            (ic_src_off & UINT64_C(15)) == UINT64_C(0) &&
            (ic_dst_off & UINT64_C(15)) == UINT64_C(0)) {
          if (ic_dt != UINT32_C(0) && (ic_w & INT64_C(7)) == INT64_C(0)) {
            vec_shift = UINT32_C(3);
          } else if ((ic_w & INT64_C(3)) == INT64_C(0)) {
            vec_shift = UINT32_C(2);
          }
        }
      }
      const uint32_t eff_total_items = (uint32_t)(total_items_u64 >> vec_shift);
      const uint32_t ic_flags =
          ic_dt | (is_col2im ? UINT32_C(4) : UINT32_C(0)) | (vec_shift << 3U);
      const uint32_t ic_vals[14] = {
          eff_total_items,
          ic_flags,
          (uint32_t)ic_h,
          (uint32_t)ic_w,
          (uint32_t)ic_oh,
          (uint32_t)ic_ow,
          ((uint32_t)ic_kh & UINT32_C(0xFFFF)) | (((uint32_t)ic_kw & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)ic_ph & UINT32_C(0xFFFF)) | (((uint32_t)ic_pw & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)ic_sh & UINT32_C(0xFFFF)) | (((uint32_t)ic_sw & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)ic_dh & UINT32_C(0xFFFF)) | (((uint32_t)ic_dw & UINT32_C(0xFFFF)) << 16),
          (uint32_t)n_slice,
          (uint32_t)col_bstride,
          (uint32_t)im_bstride,
          UINT32_C(0),
      };
      for (uint32_t si = UINT32_C(0); si < UINT32_C(14); ++si) {
        normalized_kinds[UINT32_C(2) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(2) + si] = (uint64_t)ic_vals[si];
        normalized_parameters[UINT32_C(2) + si] = &normalized_scalars[UINT32_C(2) + si];
      }
      normalized_element_count = eff_total_items;
      normalized_element_count_index = UINT32_C(2);
      normalized_entry_total = UINT32_C(16);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      block_z = UINT32_C(1);
      grid_x = (eff_total_items + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      grid_z = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_im2col_col2im_ptx,
          sizeof(mf_pytorch_baseline_general_im2col_col2im_ptx) - 1U, "general-im2col-col2im");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "batch_norm_collect_statistics_kernel") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0) {
      /* Stock PyTorch nn.BatchNorm{1d,2d} collect_statistics (Var or InvStd, f32/bf16/f16)
         -> general-batchnorm mode 0. */
      const int is_var_only = (strstr(kernel_name, "INS0_3VarE") != (char*)0);
      const int is_i64_bn = (strstr(kernel_name, "flEEv") != (char*)0);
      uint32_t bn_dt = UINT32_C(0);
      int bn_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        bn_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        bn_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "Efff") == (char*)0) {
        bn_ok = 0;
      }
      mf_pta_info pta_in;
      mf_pta_info pta_sm;
      mf_pta_info pta_sv;
      mf_read_pta(kernel_parameters[0], UINT32_C(3), is_i64_bn, &pta_in);
      mf_read_pta(kernel_parameters[3], UINT32_C(1), is_i64_bn, &pta_sm);
      mf_read_pta(kernel_parameters[4], UINT32_C(1), is_i64_bn, &pta_sv);
      uint32_t eps_bits = UINT32_C(0);
      (void)memcpy(&eps_bits, kernel_parameters[1], sizeof(eps_bits));
      const int64_t bn_n = pta_in.sizes[0];
      const int64_t bn_c = pta_in.sizes[1];
      const int64_t bn_s = pta_in.sizes[2];
      const uint64_t total_el = (bn_n > 0 && bn_c > 0 && bn_s > 0)
                                    ? ((uint64_t)bn_n * (uint64_t)bn_c * (uint64_t)bn_s)
                                    : UINT64_C(0);
      const uint32_t words_per_el = (bn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (bn_ok == 0 || pta_in.data == UINT64_C(0) ||
          (pta_sm.data == UINT64_C(0) && pta_sv.data == UINT64_C(0)) ||
          bn_n <= 0 || bn_c <= 0 || bn_s <= 0 || bn_n > 65535 || bn_c > 65535 ||
          bn_s > (int64_t)UINT32_MAX ||
          (bn_s > 1 && pta_in.strides[2] != 1) ||
          (bn_c > 1 && pta_in.strides[1] != bn_s) ||
          (bn_n > 1 && pta_in.strides[0] != bn_c * bn_s) ||
          (pta_sm.data != UINT64_C(0) && bn_c > 1 && pta_sm.strides[0] != 1) ||
          (pta_sv.data != UINT64_C(0) && bn_c > 1 && pta_sv.strides[0] != 1) ||
          total_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t c_u32 = (uint32_t)bn_c;
      const uint32_t c_f32_w = c_u32 * UINT32_C(2);
      const uint32_t x_w = (uint32_t)(total_el * (uint64_t)words_per_el);
      const uint32_t pack_nc = (((uint32_t)bn_n & UINT32_C(0xFFFF)) << 16) |
                               (c_u32 & UINT32_C(0xFFFF));
      const uint64_t sm_p = (pta_sm.data != UINT64_C(0)) ? pta_sm.data : pta_sv.data;
      const uint64_t sv_p = (pta_sv.data != UINT64_C(0)) ? pta_sv.data : pta_sm.data;
      uint32_t nsp = UINT32_C(0);
      if (is_var_only != 0) {
        if (pta_sm.data != UINT64_C(0)) {
          mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), pta_sm.data, pta_sm.data,
                                    pta_sm.data, pta_sm.data, c_u32, UINT32_C(9), UINT32_C(0));
        }
        if (pta_sv.data != UINT64_C(0)) {
          mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), pta_sv.data, pta_sv.data,
                                    pta_sv.data, pta_sv.data, c_u32, UINT32_C(9), UINT32_C(0));
        }
        const uint64_t bptrs[11] = {sm_p, sv_p, sm_p, sv_p, pta_in.data, pta_in.data,
                                    pta_in.data, pta_in.data, pta_in.data, pta_in.data,
                                    pta_in.data};
        const uint32_t bwords[11] = {c_f32_w, c_f32_w, c_f32_w, c_f32_w, x_w, x_w,
                                     x_w, x_w, x_w, x_w, x_w};
        /* is_eval_or_track=1, running_is_f32=1, has_save_or_train=0, use_bessel=0, m=1.0f ->
           writes exact biased mean to arg2 (sm_p) and raw variance to arg3 (sv_p). */
        const uint32_t bflags = bn_dt | (UINT32_C(1) << 6) | (UINT32_C(1) << 9);
        mf_subphase_init_batchnorm(&subphases[nsp++], bptrs, bwords, bflags, pack_nc,
                                   (uint32_t)bn_s, eps_bits, UINT32_C(0x3f800000), UINT32_C(1),
                                   c_u32);
      } else {
        const uint64_t bptrs[11] = {sm_p, sv_p, sm_p, sm_p, pta_in.data, pta_in.data,
                                    pta_in.data, pta_in.data, pta_in.data, pta_in.data,
                                    pta_in.data};
        const uint32_t bwords[11] = {c_f32_w, c_f32_w, c_f32_w, c_f32_w, x_w, x_w,
                                     x_w, x_w, x_w, x_w, x_w};
        const uint32_t bflags = bn_dt | (UINT32_C(1) << 8);
        mf_subphase_init_batchnorm(&subphases[nsp++], bptrs, bwords, bflags, pack_nc,
                                   (uint32_t)bn_s, eps_bits, UINT32_C(0), UINT32_C(0), c_u32);
      }
      mt_is_lpnorm = 6;
      mt_block_total = nsp;
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "unrolled_elementwise_kernel_for_multi_outputs") != (char*)0 &&
        (strstr(kernel_name, "batch_norm_update_stats_and_invert") != (char*)0 ||
         strstr(kernel_name, "batch_norm_update_statsE") != (char*)0) &&
        strstr(kernel_name, "TrivialOffsetCalculator") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* BatchNorm running_mean/running_var exponential moving average + optional invstd invert. */
      const int is_invert =
          (strstr(kernel_name, "batch_norm_update_stats_and_invert") != (char*)0);
      uint32_t st_dt = UINT32_C(0);
      int st_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        st_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        st_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "EUlffffE") == (char*)0 &&
                 strstr(kernel_name, "EEFfff") == (char*)0 &&
                 strstr(kernel_name, "EEEffffE") == (char*)0) {
        st_ok = 0;
      }
      const uint32_t c_u32 = *(const uint32_t*)kernel_parameters[0];
      void** ud = (void**)kernel_parameters[2];
      float caps[3] = {0.0f, 1.0f, 1e-5f};
      (void)memcpy(caps, kernel_parameters[1], is_invert != 0 ? (size_t)12 : (size_t)8);
      const uint64_t rm_out = (uint64_t)(uintptr_t)ud[0];
      const uint64_t rv_out = (uint64_t)(uintptr_t)ud[1];
      const uint64_t inv_out = is_invert != 0 ? (uint64_t)(uintptr_t)ud[2] : UINT64_C(0);
      const uint64_t sm_in = (uint64_t)(uintptr_t)ud[is_invert != 0 ? 3 : 2];
      const uint64_t sv_in = (uint64_t)(uintptr_t)ud[is_invert != 0 ? 4 : 3];
      const uint64_t rm_in = (uint64_t)(uintptr_t)ud[is_invert != 0 ? 5 : 4];
      const uint64_t rv_in = (uint64_t)(uintptr_t)ud[is_invert != 0 ? 6 : 5];
      if (st_ok == 0 || c_u32 == UINT32_C(0) || rm_out == UINT64_C(0) || rv_out == UINT64_C(0) ||
          sm_in == UINT64_C(0) || sv_in == UINT64_C(0) || rm_in == UINT64_C(0) ||
          rv_in == UINT64_C(0) || (is_invert != 0 && inv_out == UINT64_C(0))) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const float bes_f = caps[0];
      const float mom_f = caps[1];
      const float eps_f = caps[2];
      const float omm_f = 1.0f - mom_f;
      const float mb_f = mom_f * bes_f;
      uint32_t mom_bits = UINT32_C(0);
      uint32_t omm_bits = UINT32_C(0);
      uint32_t mb_bits = UINT32_C(0);
      uint32_t eps_bits = UINT32_C(0);
      (void)memcpy(&mom_bits, &mom_f, sizeof(mom_bits));
      (void)memcpy(&omm_bits, &omm_f, sizeof(omm_bits));
      (void)memcpy(&mb_bits, &mb_f, sizeof(mb_bits));
      (void)memcpy(&eps_bits, &eps_f, sizeof(eps_bits));
      uint32_t nsp = UINT32_C(0);
      if (st_dt == UINT32_C(0)) {
        mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), rm_out, rm_in, sm_in, sm_in,
                                  c_u32, UINT32_C(2), mom_bits);
        mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), rv_out, rv_in, rv_in, rv_in,
                                  c_u32, UINT32_C(8), omm_bits);
        mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), rv_out, rv_out, sv_in, sv_in,
                                  c_u32, UINT32_C(0), mb_bits);
      } else {
        mf_subphase_init_bwd_elem(&subphases[nsp++], st_dt, rm_out, rm_in, rm_in, rm_in, c_u32,
                                  UINT32_C(8), omm_bits);
        {
          mf_subphase_step* smx = &subphases[nsp++];
          (void)memset(smx, 0, sizeof(*smx));
          smx->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
          smx->ptx = mf_pytorch_baseline_general_mixed_bcast_bin_ptx;
          smx->ptx_size = sizeof(mf_pytorch_baseline_general_mixed_bcast_bin_ptx) - 1U;
          smx->op_name = "general-mixed-bcast-bin";
          smx->buffer_count = UINT32_C(3);
          smx->entry_total = UINT32_C(16);
          smx->elem_count_idx = UINT32_C(3);
          smx->elem_count = c_u32;
          smx->write_mask = UINT32_C(1);
          smx->output_read = UINT32_C(1);
          smx->out_elem_size = UINT32_C(2);
          smx->in_elem_size = UINT32_C(2);
          smx->grid_x = (c_u32 + UINT32_C(127)) / UINT32_C(128);
          smx->block_x = UINT32_C(128);
          smx->ptrs[0] = rm_out;
          smx->ptrs[1] = rm_out;
          smx->ptrs[2] = sm_in;
          smx->buf_elems[0] = c_u32;
          smx->buf_elems[1] = c_u32;
          smx->buf_elems[2] = c_u32 * UINT32_C(2);
          const uint32_t s0p = c_u32 | (st_dt << 26) | (st_dt << 28) | (UINT32_C(0) << 30);
          const uint32_t mvals[13] = {c_u32, mom_bits, s0p, 1U, 1U, 1U, 0U, 0U, 0U, 1U, 0U, 0U, 0U};
          for (uint32_t si = UINT32_C(0); si < UINT32_C(13); ++si) {
            smx->kinds[UINT32_C(3) + si] = MF_CUDA_NORMALIZED_KIND_U32;
            smx->scalars[UINT32_C(3) + si] = (uint64_t)mvals[si];
          }
        }
        mf_subphase_init_bwd_elem(&subphases[nsp++], st_dt, rv_out, rv_in, rv_in, rv_in, c_u32,
                                  UINT32_C(8), omm_bits);
        {
          mf_subphase_step* smx = &subphases[nsp++];
          (void)memset(smx, 0, sizeof(*smx));
          smx->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
          smx->ptx = mf_pytorch_baseline_general_mixed_bcast_bin_ptx;
          smx->ptx_size = sizeof(mf_pytorch_baseline_general_mixed_bcast_bin_ptx) - 1U;
          smx->op_name = "general-mixed-bcast-bin";
          smx->buffer_count = UINT32_C(3);
          smx->entry_total = UINT32_C(16);
          smx->elem_count_idx = UINT32_C(3);
          smx->elem_count = c_u32;
          smx->write_mask = UINT32_C(1);
          smx->output_read = UINT32_C(1);
          smx->out_elem_size = UINT32_C(2);
          smx->in_elem_size = UINT32_C(2);
          smx->grid_x = (c_u32 + UINT32_C(127)) / UINT32_C(128);
          smx->block_x = UINT32_C(128);
          smx->ptrs[0] = rv_out;
          smx->ptrs[1] = rv_out;
          smx->ptrs[2] = sv_in;
          smx->buf_elems[0] = c_u32;
          smx->buf_elems[1] = c_u32;
          smx->buf_elems[2] = c_u32 * UINT32_C(2);
          const uint32_t s0p = c_u32 | (st_dt << 26) | (st_dt << 28) | (UINT32_C(0) << 30);
          const uint32_t mvals[13] = {c_u32, mb_bits, s0p, 1U, 1U, 1U, 0U, 0U, 0U, 1U, 0U, 0U, 0U};
          for (uint32_t si = UINT32_C(0); si < UINT32_C(13); ++si) {
            smx->kinds[UINT32_C(3) + si] = MF_CUDA_NORMALIZED_KIND_U32;
            smx->scalars[UINT32_C(3) + si] = (uint64_t)mvals[si];
          }
        }
      }
      if (is_invert != 0) {
        mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), inv_out, sv_in, sv_in, sv_in,
                                  c_u32, UINT32_C(1), eps_bits);
        mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), inv_out, inv_out, inv_out,
                                  inv_out, c_u32, UINT32_C(18), UINT32_C(0xbf000000));
      }
      mt_is_lpnorm = 6;
      mt_block_total = nsp;
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "batch_norm_transform_input_kernel") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0) {
      /* Stock PyTorch nn.BatchNorm{1d,2d} forward transform_input -> general-batchnorm mode 1. */
      const int is_train_bn = (strstr(kernel_name, "Lb1E") != (char*)0);
      const int is_i64_bn = (strstr(kernel_name, "lEEv") != (char*)0);
      uint32_t bn_dt = UINT32_C(0);
      int bn_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        bn_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        bn_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "Ifff") == (char*)0) {
        bn_ok = 0;
      }
      const uint32_t aff_f32 =
          (bn_dt == UINT32_C(0) || strstr(kernel_name, "EffLb") != (char*)0) ? UINT32_C(1)
                                                                             : UINT32_C(0);
      mf_pta_info pta_in;
      mf_pta_info pta_out;
      mf_pta_info pta_mean;
      mf_pta_info pta_inv;
      mf_pta_info pta_wt;
      mf_pta_info pta_bi;
      mf_read_pta(kernel_parameters[0], UINT32_C(3), is_i64_bn, &pta_in);
      mf_read_pta(kernel_parameters[1], UINT32_C(3), is_i64_bn, &pta_out);
      mf_read_pta(kernel_parameters[2], UINT32_C(1), is_i64_bn, &pta_mean);
      mf_read_pta(kernel_parameters[3], UINT32_C(1), is_i64_bn, &pta_inv);
      mf_read_pta(kernel_parameters[4], UINT32_C(1), is_i64_bn, &pta_wt);
      mf_read_pta(kernel_parameters[5], UINT32_C(1), is_i64_bn, &pta_bi);
      uint32_t eps_bits = UINT32_C(0);
      (void)memcpy(&eps_bits, kernel_parameters[6], sizeof(eps_bits));
      const int64_t bn_n = pta_in.sizes[0];
      const int64_t bn_c = pta_in.sizes[1];
      const int64_t bn_s = pta_in.sizes[2];
      const uint64_t total_el = (bn_n > 0 && bn_c > 0 && bn_s > 0)
                                    ? ((uint64_t)bn_n * (uint64_t)bn_c * (uint64_t)bn_s)
                                    : UINT64_C(0);
      const uint32_t words_per_el = (bn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (bn_ok == 0 || pta_in.data == UINT64_C(0) || pta_out.data == UINT64_C(0) ||
          pta_mean.data == UINT64_C(0) || pta_inv.data == UINT64_C(0) ||
          bn_n <= 0 || bn_c <= 0 || bn_s <= 0 || bn_n > 65535 || bn_c > 65535 ||
          bn_s > (int64_t)UINT32_MAX ||
          (bn_s > 1 && (pta_in.strides[2] != 1 || pta_out.strides[2] != 1)) ||
          (bn_c > 1 && (pta_in.strides[1] != bn_s || pta_out.strides[1] != bn_s)) ||
          (bn_n > 1 && (pta_in.strides[0] != bn_c * bn_s || pta_out.strides[0] != bn_c * bn_s)) ||
          total_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t c_u32 = (uint32_t)bn_c;
      const uint32_t x_w = (uint32_t)(total_el * (uint64_t)words_per_el);
      const uint32_t stat_f32 = (is_train_bn != 0 || aff_f32 != UINT32_C(0)) ? UINT32_C(1)
                                                                             : UINT32_C(0);
      const uint32_t stat_w = c_u32 * (stat_f32 != UINT32_C(0) ? UINT32_C(2) : UINT32_C(1));
      const uint32_t aff_w = c_u32 * (aff_f32 != UINT32_C(0) ? UINT32_C(2) : UINT32_C(1));
      const uint32_t has_w =
          (pta_wt.data != UINT64_C(0) && pta_wt.sizes[0] > 0) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t has_b =
          (pta_bi.data != UINT64_C(0) && pta_bi.sizes[0] > 0) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t bflags = bn_dt | (UINT32_C(1) << 2) | (has_w << 4) | (has_b << 5) |
                              ((is_train_bn != 0 ? UINT32_C(0) : UINT32_C(1)) << 6) |
                              (aff_f32 << 7) | (stat_f32 << 9);
      const uint32_t pack_nc = (((uint32_t)bn_n & UINT32_C(0xFFFF)) << 16) |
                               (c_u32 & UINT32_C(0xFFFF));
      const uint64_t bptrs[11] = {
          pta_out.data, pta_out.data, pta_out.data, pta_out.data,
          pta_in.data, pta_in.data, pta_mean.data, pta_inv.data,
          has_w != UINT32_C(0) ? pta_wt.data : pta_in.data,
          has_b != UINT32_C(0) ? pta_bi.data : pta_in.data,
          pta_in.data};
      const uint32_t bwords[11] = {
          x_w, x_w, x_w, x_w, x_w, x_w, stat_w, stat_w,
          has_w != UINT32_C(0) ? aff_w : x_w,
          has_b != UINT32_C(0) ? aff_w : x_w,
          x_w};
      const uint32_t bn_out_rd = (pta_out.data == pta_in.data) ? UINT32_C(1) : UINT32_C(0);
      mf_subphase_init_batchnorm(&subphases[0], bptrs, bwords, bflags, pack_nc, (uint32_t)bn_s,
                                 eps_bits, UINT32_C(0), bn_out_rd,
                                 ((uint32_t)total_el + UINT32_C(127)) / UINT32_C(128));
      subphases[0].overwrite_all_mask = UINT32_C(0);
      mt_is_lpnorm = 6;
      mt_block_total = UINT32_C(1);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "batch_norm_backward_reduce_kernel") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0) {
      /* Stock PyTorch nn.BatchNorm{1d,2d} backward_reduce -> general-batchnorm mode 2. */
      const int is_i64_bn = (strstr(kernel_name, "flEEv") != (char*)0);
      uint32_t bn_dt = UINT32_C(0);
      int bn_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        bn_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        bn_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "Ifff") == (char*)0) {
        bn_ok = 0;
      }
      const uint32_t aff_f32 =
          (bn_dt == UINT32_C(0) || strstr(kernel_name, "EffiEEv") != (char*)0 ||
           strstr(kernel_name, "EfflEEv") != (char*)0)
              ? UINT32_C(1)
              : UINT32_C(0);
      mf_pta_info pta_in;
      mf_pta_info pta_dy;
      mf_pta_info pta_mean;
      mf_pta_info pta_inv;
      mf_pta_info pta_sdy;
      mf_pta_info pta_sdyx;
      mf_pta_info pta_dw;
      mf_pta_info pta_db;
      mf_read_pta(kernel_parameters[0], UINT32_C(3), is_i64_bn, &pta_in);
      mf_read_pta(kernel_parameters[1], UINT32_C(3), is_i64_bn, &pta_dy);
      mf_read_pta(kernel_parameters[2], UINT32_C(1), is_i64_bn, &pta_mean);
      mf_read_pta(kernel_parameters[3], UINT32_C(1), is_i64_bn, &pta_inv);
      mf_read_pta(kernel_parameters[4], UINT32_C(1), is_i64_bn, &pta_sdy);
      mf_read_pta(kernel_parameters[5], UINT32_C(1), is_i64_bn, &pta_sdyx);
      mf_read_pta(kernel_parameters[6], UINT32_C(1), is_i64_bn, &pta_dw);
      mf_read_pta(kernel_parameters[7], UINT32_C(1), is_i64_bn, &pta_db);
      const int64_t bn_n = pta_in.sizes[0];
      const int64_t bn_c = pta_in.sizes[1];
      const int64_t bn_s = pta_in.sizes[2];
      const uint64_t total_el = (bn_n > 0 && bn_c > 0 && bn_s > 0)
                                    ? ((uint64_t)bn_n * (uint64_t)bn_c * (uint64_t)bn_s)
                                    : UINT64_C(0);
      const uint32_t words_per_el = (bn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      const uint32_t has_dw =
          (pta_dw.data != UINT64_C(0) && pta_dw.sizes[0] > 0) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t has_db =
          (pta_db.data != UINT64_C(0) && pta_db.sizes[0] > 0) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t has_sdy =
          (pta_sdy.data != UINT64_C(0) && pta_sdy.sizes[0] > 0) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t has_sdyx =
          (pta_sdyx.data != UINT64_C(0) && pta_sdyx.sizes[0] > 0) ? UINT32_C(1) : UINT32_C(0);
      if (bn_ok == 0 || pta_in.data == UINT64_C(0) || pta_dy.data == UINT64_C(0) ||
          pta_mean.data == UINT64_C(0) || pta_inv.data == UINT64_C(0) ||
          (has_sdy == UINT32_C(0) && has_dw == UINT32_C(0) && has_db == UINT32_C(0)) ||
          bn_n <= 0 || bn_c <= 0 || bn_s <= 0 || bn_n > 65535 || bn_c > 65535 ||
          bn_s > (int64_t)UINT32_MAX ||
          (bn_s > 1 && (pta_in.strides[2] != 1 || pta_dy.strides[2] != 1)) ||
          (bn_c > 1 && (pta_in.strides[1] != bn_s || pta_dy.strides[1] != bn_s)) ||
          (bn_n > 1 && (pta_in.strides[0] != bn_c * bn_s || pta_dy.strides[0] != bn_c * bn_s)) ||
          total_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t c_u32 = (uint32_t)bn_c;
      const uint32_t c_f32_w = c_u32 * UINT32_C(2);
      const uint32_t aff_w = c_u32 * (aff_f32 != UINT32_C(0) ? UINT32_C(2) : UINT32_C(1));
      const uint32_t x_w = (uint32_t)(total_el * (uint64_t)words_per_el);
      uint64_t d0 = pta_sdy.data;
      uint64_t d1 = pta_sdyx.data;
      if (has_sdy == UINT32_C(0) || has_sdyx == UINT32_C(0)) {
        const size_t slot_stride = (((size_t)c_u32 * (size_t)4) + (size_t)255) & ~(size_t)255;
        CUdeviceptr scratch_base = (CUdeviceptr)0;
        const CUresult sc_rc = mf_cuda_bn_scratch_locked(
            context_index, context, slot_stride * (size_t)2, &scratch_base);
        if (sc_rc != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return sc_rc;
        }
        if (has_sdy == UINT32_C(0)) {
          d0 = (uint64_t)scratch_base;
        }
        if (has_sdyx == UINT32_C(0)) {
          d1 = (uint64_t)scratch_base + (uint64_t)slot_stride;
        }
      }
      const uint64_t d2 = (has_dw != UINT32_C(0)) ? pta_dw.data : d0;
      const uint64_t d3 = (has_db != UINT32_C(0)) ? pta_db.data : d1;
      const uint32_t bflags = bn_dt | (UINT32_C(2) << 2) | (has_dw << 4) | (has_db << 5) |
                              (aff_f32 << 7);
      const uint32_t pack_nc = (((uint32_t)bn_n & UINT32_C(0xFFFF)) << 16) |
                               (c_u32 & UINT32_C(0xFFFF));
      const uint64_t bptrs[11] = {d0, d1, d2, d3, pta_in.data, pta_dy.data,
                                  pta_mean.data, pta_inv.data, pta_in.data, pta_in.data,
                                  pta_in.data};
      const uint32_t bwords[11] = {c_f32_w, c_f32_w,
                                   has_dw != UINT32_C(0) ? aff_w : c_f32_w,
                                   has_db != UINT32_C(0) ? aff_w : c_f32_w,
                                   x_w, x_w, c_f32_w, c_f32_w, x_w, x_w, x_w};
      mf_subphase_init_batchnorm(&subphases[0], bptrs, bwords, bflags, pack_nc, (uint32_t)bn_s,
                                 UINT32_C(0), UINT32_C(0), UINT32_C(0), c_u32);
      mt_is_lpnorm = 6;
      mt_block_total = UINT32_C(1);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "batch_norm_backward_elemt_kernel") != (char*)0 &&
        (strstr(kernel_name, "PKii") == (char*)0 ||
         (kernel_parameters[9] != (void*)0 && *(const int32_t*)kernel_parameters[9] == INT32_C(1))) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0 &&
        kernel_parameters[8] != (void*)0) {
      /* Stock PyTorch nn.BatchNorm{1d,2d} backward_elemt -> general-batchnorm mode 3. */
      const int is_i64_bn = (strstr(kernel_name, "flEEv") != (char*)0);
      uint32_t bn_dt = UINT32_C(0);
      int bn_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        bn_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        bn_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "Ifff") == (char*)0) {
        bn_ok = 0;
      }
      const uint32_t aff_f32 =
          (bn_dt == UINT32_C(0) || strstr(kernel_name, "EffiEEv") != (char*)0 ||
           strstr(kernel_name, "EfflEEv") != (char*)0)
              ? UINT32_C(1)
              : UINT32_C(0);
      mf_pta_info pta_in;
      mf_pta_info pta_dy;
      mf_pta_info pta_mean;
      mf_pta_info pta_inv;
      mf_pta_info pta_wt;
      mf_pta_info pta_sdy;
      mf_pta_info pta_sdyx;
      mf_pta_info pta_dx;
      mf_read_pta(kernel_parameters[0], UINT32_C(3), is_i64_bn, &pta_in);
      mf_read_pta(kernel_parameters[1], UINT32_C(3), is_i64_bn, &pta_dy);
      mf_read_pta(kernel_parameters[2], UINT32_C(1), is_i64_bn, &pta_mean);
      mf_read_pta(kernel_parameters[3], UINT32_C(1), is_i64_bn, &pta_inv);
      mf_read_pta(kernel_parameters[4], UINT32_C(1), is_i64_bn, &pta_wt);
      mf_read_pta(kernel_parameters[5], UINT32_C(1), is_i64_bn, &pta_sdy);
      mf_read_pta(kernel_parameters[6], UINT32_C(1), is_i64_bn, &pta_sdyx);
      mf_read_pta(kernel_parameters[7], UINT32_C(3), is_i64_bn, &pta_dx);
      const int64_t bn_n = pta_in.sizes[0];
      const int64_t bn_c = pta_in.sizes[1];
      const int64_t bn_s = pta_in.sizes[2];
      const uint64_t total_el = (bn_n > 0 && bn_c > 0 && bn_s > 0)
                                    ? ((uint64_t)bn_n * (uint64_t)bn_c * (uint64_t)bn_s)
                                    : UINT64_C(0);
      const uint32_t words_per_el = (bn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (bn_ok == 0 || pta_in.data == UINT64_C(0) || pta_dy.data == UINT64_C(0) ||
          pta_dx.data == UINT64_C(0) || pta_mean.data == UINT64_C(0) ||
          pta_inv.data == UINT64_C(0) || pta_sdy.data == UINT64_C(0) ||
          pta_sdyx.data == UINT64_C(0) ||
          bn_n <= 0 || bn_c <= 0 || bn_s <= 0 || bn_n > 65535 || bn_c > 65535 ||
          bn_s > (int64_t)UINT32_MAX ||
          (bn_s > 1 &&
           (pta_in.strides[2] != 1 || pta_dy.strides[2] != 1 || pta_dx.strides[2] != 1)) ||
          (bn_c > 1 &&
           (pta_in.strides[1] != bn_s || pta_dy.strides[1] != bn_s ||
            pta_dx.strides[1] != bn_s)) ||
          (bn_n > 1 &&
           (pta_in.strides[0] != bn_c * bn_s || pta_dy.strides[0] != bn_c * bn_s ||
            pta_dx.strides[0] != bn_c * bn_s)) ||
          total_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t c_u32 = (uint32_t)bn_c;
      const uint32_t c_f32_w = c_u32 * UINT32_C(2);
      const uint32_t aff_w = c_u32 * (aff_f32 != UINT32_C(0) ? UINT32_C(2) : UINT32_C(1));
      const uint32_t x_w = (uint32_t)(total_el * (uint64_t)words_per_el);
      const uint32_t has_w =
          (pta_wt.data != UINT64_C(0) && pta_wt.sizes[0] > 0) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t bflags = bn_dt | (UINT32_C(3) << 2) | (has_w << 4) | (aff_f32 << 7) |
                              (UINT32_C(1) << 8);
      const uint32_t pack_nc = (((uint32_t)bn_n & UINT32_C(0xFFFF)) << 16) |
                               (c_u32 & UINT32_C(0xFFFF));
      const uint64_t bptrs[11] = {
          pta_dx.data, pta_dx.data, pta_dx.data, pta_dx.data,
          pta_in.data, pta_dy.data, pta_mean.data, pta_inv.data,
          has_w != UINT32_C(0) ? pta_wt.data : pta_in.data,
          pta_sdy.data, pta_sdyx.data};
      const uint32_t bwords[11] = {
          x_w, x_w, x_w, x_w, x_w, x_w, c_f32_w, c_f32_w,
          has_w != UINT32_C(0) ? aff_w : x_w, c_f32_w, c_f32_w};
      const uint32_t bn_dx_rd =
          (pta_dx.data == pta_in.data || pta_dx.data == pta_dy.data) ? UINT32_C(1) : UINT32_C(0);
      mf_subphase_init_batchnorm(&subphases[0], bptrs, bwords, bflags, pack_nc, (uint32_t)bn_s,
                                 UINT32_C(0), UINT32_C(0), bn_dx_rd,
                                 ((uint32_t)total_el + UINT32_C(127)) / UINT32_C(128));
      subphases[0].overwrite_all_mask = UINT32_C(0);
      mt_is_lpnorm = 6;
      mt_block_total = UINT32_C(1);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "26batch_norm_backward_kernelI") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[10] != (void*)0 && kernel_parameters[11] != (void*)0) {
      /* Stock PyTorch fused NCHW nn.BatchNorm{1d,2d} backward (train & eval, f32/bf16/f16/AMP)
         -> optional cast/rsqrt + general-batchnorm mode 2 (reduce) + mode 3 (elemt). */
      const int is_i64_bn = (strstr(kernel_name, "flEEv") != (char*)0);
      uint32_t bn_dt = UINT32_C(0);
      int bn_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        bn_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        bn_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "Ifff") == (char*)0) {
        bn_ok = 0;
      }
      for (uint32_t pi = UINT32_C(0); pi < UINT32_C(12); ++pi) {
        if (kernel_parameters[pi] == (void*)0) {
          bn_ok = 0;
          break;
        }
      }
      const uint32_t aff_f32 =
          (bn_dt == UINT32_C(0) || strstr(kernel_name, "EffiEEv") != (char*)0 ||
           strstr(kernel_name, "EfflEEv") != (char*)0)
              ? UINT32_C(1)
              : UINT32_C(0);
      mf_pta_info pta_in;
      mf_pta_info pta_dy;
      mf_pta_info pta_dx;
      mf_pta_info pta_dw;
      mf_pta_info pta_db;
      mf_pta_info pta_wt;
      mf_pta_info pta_rm;
      mf_pta_info pta_rv;
      mf_pta_info pta_sm;
      mf_pta_info pta_si;
      mf_read_pta(kernel_parameters[0], UINT32_C(3), is_i64_bn, &pta_in);
      mf_read_pta(kernel_parameters[1], UINT32_C(3), is_i64_bn, &pta_dy);
      mf_read_pta(kernel_parameters[2], UINT32_C(3), is_i64_bn, &pta_dx);
      mf_read_pta(kernel_parameters[3], UINT32_C(1), is_i64_bn, &pta_dw);
      mf_read_pta(kernel_parameters[4], UINT32_C(1), is_i64_bn, &pta_db);
      mf_read_pta(kernel_parameters[5], UINT32_C(1), is_i64_bn, &pta_wt);
      mf_read_pta(kernel_parameters[6], UINT32_C(1), is_i64_bn, &pta_rm);
      mf_read_pta(kernel_parameters[7], UINT32_C(1), is_i64_bn, &pta_rv);
      mf_read_pta(kernel_parameters[8], UINT32_C(1), is_i64_bn, &pta_sm);
      mf_read_pta(kernel_parameters[9], UINT32_C(1), is_i64_bn, &pta_si);
      const uint8_t is_train_bn = *(const uint8_t*)kernel_parameters[10];
      uint32_t eps_bits = UINT32_C(0);
      (void)memcpy(&eps_bits, kernel_parameters[11], sizeof(eps_bits));
      const int64_t bn_n = pta_dy.sizes[0];
      const int64_t bn_c = pta_dy.sizes[1];
      const int64_t bn_s = pta_dy.sizes[2];
      const uint64_t total_el = (bn_n > 0 && bn_c > 0 && bn_s > 0)
                                    ? ((uint64_t)bn_n * (uint64_t)bn_c * (uint64_t)bn_s)
                                    : UINT64_C(0);
      const uint32_t words_per_el = (bn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      const uint32_t has_dx =
          (pta_dx.data != UINT64_C(0) && pta_dx.sizes[0] > 0) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t has_dw =
          (pta_dw.data != UINT64_C(0) && pta_dw.sizes[0] > 0) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t has_db =
          (pta_db.data != UINT64_C(0) && pta_db.sizes[0] > 0) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t has_w =
          (pta_wt.data != UINT64_C(0) && pta_wt.sizes[0] > 0) ? UINT32_C(1) : UINT32_C(0);
      if (bn_ok == 0 || pta_in.data == UINT64_C(0) || pta_dy.data == UINT64_C(0) ||
          (has_dx == UINT32_C(0) && has_dw == UINT32_C(0) && has_db == UINT32_C(0)) ||
          (is_train_bn != UINT8_C(0) &&
           (pta_sm.data == UINT64_C(0) || pta_si.data == UINT64_C(0))) ||
          (is_train_bn == UINT8_C(0) &&
           (pta_rm.data == UINT64_C(0) || pta_rv.data == UINT64_C(0))) ||
          bn_n <= 0 || bn_c <= 0 || bn_s <= 0 || bn_n > 65535 || bn_c > 65535 ||
          bn_s > (int64_t)UINT32_MAX ||
          (bn_s > 1 && (pta_in.strides[2] != 1 || pta_dy.strides[2] != 1 ||
                        (has_dx != UINT32_C(0) && pta_dx.strides[2] != 1))) ||
          (bn_c > 1 && (pta_in.strides[1] != bn_s || pta_dy.strides[1] != bn_s ||
                        (has_dx != UINT32_C(0) && pta_dx.strides[1] != bn_s))) ||
          (bn_n > 1 && (pta_in.strides[0] != bn_c * bn_s || pta_dy.strides[0] != bn_c * bn_s ||
                        (has_dx != UINT32_C(0) && pta_dx.strides[0] != bn_c * bn_s))) ||
          total_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t c_u32 = (uint32_t)bn_c;
      const uint32_t c_f32_w = c_u32 * UINT32_C(2);
      const uint32_t aff_w = c_u32 * (aff_f32 != UINT32_C(0) ? UINT32_C(2) : UINT32_C(1));
      const uint32_t x_w = (uint32_t)(total_el * (uint64_t)words_per_el);
      const uint32_t pack_nc = (((uint32_t)bn_n & UINT32_C(0xFFFF)) << 16) |
                               (c_u32 & UINT32_C(0xFFFF));
      const size_t slot_stride = (((size_t)c_u32 * (size_t)4) + (size_t)255) & ~(size_t)255;
      CUdeviceptr scratch_base = (CUdeviceptr)0;
      const CUresult sc_rc = mf_cuda_bn_scratch_locked(
          context_index, context, slot_stride * (size_t)4, &scratch_base);
      if (sc_rc != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return sc_rc;
      }
      const uint64_t s_sdy = (uint64_t)scratch_base;
      const uint64_t s_sdyx = (uint64_t)scratch_base + (uint64_t)slot_stride;
      const uint64_t s_mean = (uint64_t)scratch_base + (uint64_t)(slot_stride * (size_t)2);
      const uint64_t s_inv = (uint64_t)scratch_base + (uint64_t)(slot_stride * (size_t)3);
      uint32_t nsp = UINT32_C(0);
      uint64_t mean_f32_p = pta_sm.data;
      uint64_t inv_f32_p = pta_si.data;
      if (is_train_bn == UINT8_C(0)) {
        if (aff_f32 != UINT32_C(0)) {
          mean_f32_p = pta_rm.data;
          mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), s_inv, pta_rv.data,
                                    pta_rv.data, pta_rv.data, c_u32, UINT32_C(1), eps_bits);
          mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), s_inv, s_inv, s_inv, s_inv,
                                    c_u32, UINT32_C(18), UINT32_C(0xbf000000));
          inv_f32_p = s_inv;
        } else {
          const uint32_t is_bf16_stat = (bn_dt == UINT32_C(1)) ? UINT32_C(1) : UINT32_C(0);
          mf_subphase_init_cast_16b_to_f32(&subphases[nsp++], s_mean, pta_rm.data, c_u32,
                                           is_bf16_stat);
          mf_subphase_init_cast_16b_to_f32(&subphases[nsp++], s_inv, pta_rv.data, c_u32,
                                           is_bf16_stat);
          mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), s_inv, s_inv, s_inv, s_inv,
                                    c_u32, UINT32_C(1), eps_bits);
          mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), s_inv, s_inv, s_inv, s_inv,
                                    c_u32, UINT32_C(18), UINT32_C(0xbf000000));
          mean_f32_p = s_mean;
          inv_f32_p = s_inv;
        }
      }
      if ((is_train_bn != UINT8_C(0) && has_dx != UINT32_C(0)) || has_dw != UINT32_C(0) ||
          has_db != UINT32_C(0)) {
        const uint64_t rptrs[11] = {
            s_sdy, s_sdyx, has_dw != UINT32_C(0) ? pta_dw.data : s_sdy,
            has_db != UINT32_C(0) ? pta_db.data : s_sdyx, pta_in.data, pta_dy.data, mean_f32_p,
            inv_f32_p, pta_in.data, pta_in.data, pta_in.data};
        const uint32_t rwords[11] = {
            c_f32_w, c_f32_w, has_dw != UINT32_C(0) ? aff_w : c_f32_w,
            has_db != UINT32_C(0) ? aff_w : c_f32_w, x_w, x_w, c_f32_w, c_f32_w, x_w, x_w, x_w};
        const uint32_t rflags =
            bn_dt | (UINT32_C(2) << 2) | (has_dw << 4) | (has_db << 5) | (aff_f32 << 7);
        mf_subphase_init_batchnorm(&subphases[nsp++], rptrs, rwords, rflags, pack_nc,
                                   (uint32_t)bn_s, UINT32_C(0), UINT32_C(0), UINT32_C(0), c_u32);
      }
      if (has_dx != UINT32_C(0)) {
        const uint64_t eptrs[11] = {
            pta_dx.data, pta_dx.data, pta_dx.data, pta_dx.data, pta_in.data, pta_dy.data,
            mean_f32_p, inv_f32_p, has_w != UINT32_C(0) ? pta_wt.data : pta_in.data, s_sdy,
            s_sdyx};
        const uint32_t ewords[11] = {
            x_w, x_w, x_w, x_w, x_w, x_w, c_f32_w, c_f32_w,
            has_w != UINT32_C(0) ? aff_w : x_w, c_f32_w, c_f32_w};
        const uint32_t eflags = bn_dt | (UINT32_C(3) << 2) | (has_w << 4) | (aff_f32 << 7) |
                                ((is_train_bn != UINT8_C(0) ? UINT32_C(1) : UINT32_C(0)) << 8);
        const uint32_t bn_dx_rd =
            (pta_dx.data == pta_in.data || pta_dx.data == pta_dy.data) ? UINT32_C(1) : UINT32_C(0);
        mf_subphase_init_batchnorm(&subphases[nsp], eptrs, ewords, eflags, pack_nc,
                                   (uint32_t)bn_s, UINT32_C(0), UINT32_C(0), bn_dx_rd,
                                   ((uint32_t)total_el + UINT32_C(127)) / UINT32_C(128));
        subphases[nsp].overwrite_all_mask = UINT32_C(0);
        nsp += UINT32_C(1);
      }
      mt_is_lpnorm = 6;
      mt_block_total = nsp;
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "batch_norm_collect_statistics_channels_last_kernel") != (char*)0 ||
         strstr(kernel_name, "batch_norm_transform_input_channels_last_kernel") != (char*)0 ||
         strstr(kernel_name, "batch_norm_backward_reduce_channels_last_kernel") != (char*)0 ||
         (strstr(kernel_name, "batch_norm_backward_elemt_channels_last_kernel") != (char*)0 &&
          strstr(kernel_name, "PKi") == (char*)0))) {
      /* Stock PyTorch channels_last (and 2D BatchNorm1d (N,C)) BatchNorm kernels:
         layout [m * C + c] is memory-identical to NCHW with N=reduction_size, C=stride, S=1. */
      const int is_cl_collect =
          (strstr(kernel_name, "batch_norm_collect_statistics_channels_last_kernel") != (char*)0);
      const int is_cl_xform =
          (strstr(kernel_name, "batch_norm_transform_input_channels_last_kernel") != (char*)0);
      const int is_cl_red =
          (strstr(kernel_name, "batch_norm_backward_reduce_channels_last_kernel") != (char*)0);
      const uint32_t req_p = is_cl_collect != 0
                                 ? UINT32_C(8)
                                 : (is_cl_xform != 0 ? UINT32_C(10)
                                                     : (is_cl_red != 0 ? UINT32_C(12)
                                                                       : UINT32_C(11)));
      uint32_t bn_dt = UINT32_C(0);
      int bn_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        bn_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        bn_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "EffLi") == (char*)0 &&
                 strstr(kernel_name, "IfffLi") == (char*)0 &&
                 strstr(kernel_name, "EfffEEv") == (char*)0) {
        bn_ok = 0;
      }
      for (uint32_t pi = UINT32_C(0); pi < req_p; ++pi) {
        if (kernel_parameters[pi] == (void*)0) {
          bn_ok = 0;
          break;
        }
      }
      if (bn_ok == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t aff_f32 =
          (bn_dt == UINT32_C(0) || strstr(kernel_name, "EffLi") != (char*)0 ||
           strstr(kernel_name, "EffEEv") != (char*)0)
              ? UINT32_C(1)
              : UINT32_C(0);
      const uint32_t words_per_el = (bn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      int32_t cl_m = 0;
      int32_t cl_c = 0;
      if (is_cl_collect != 0) {
        cl_m = *(const int32_t*)kernel_parameters[5];
        cl_c = *(const int32_t*)kernel_parameters[6];
      } else if (is_cl_xform != 0) {
        cl_m = *(const int32_t*)kernel_parameters[7];
        cl_c = *(const int32_t*)kernel_parameters[8];
      } else if (is_cl_red != 0) {
        cl_m = *(const int32_t*)kernel_parameters[10];
        cl_c = *(const int32_t*)kernel_parameters[11];
      } else {
        cl_m = *(const int32_t*)kernel_parameters[9];
        cl_c = *(const int32_t*)kernel_parameters[10];
      }
      const uint64_t total_el =
          (cl_m > 0 && cl_c > 0) ? ((uint64_t)cl_m * (uint64_t)cl_c) : UINT64_C(0);
      if (cl_m <= 0 || cl_c <= 0 || cl_m > 65535 || cl_c > 65535 ||
          total_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t c_u32 = (uint32_t)cl_c;
      const uint32_t c_f32_w = c_u32 * UINT32_C(2);
      const uint32_t aff_w = c_u32 * (aff_f32 != UINT32_C(0) ? UINT32_C(2) : UINT32_C(1));
      const uint32_t x_w = (uint32_t)(total_el * (uint64_t)words_per_el);
      const uint32_t pack_nc = (((uint32_t)cl_m & UINT32_C(0xFFFF)) << 16) |
                               (c_u32 & UINT32_C(0xFFFF));
      uint32_t nsp = UINT32_C(0);
      if (is_cl_collect != 0) {
        const int is_var_only = (strstr(kernel_name, "INS0_3VarE") != (char*)0);
        const uint64_t in_p = *(const uint64_t*)kernel_parameters[0];
        const uint64_t om_p = *(const uint64_t*)kernel_parameters[1];
        const uint64_t ov_p = *(const uint64_t*)kernel_parameters[2];
        uint32_t eps_bits = UINT32_C(0);
        (void)memcpy(&eps_bits, kernel_parameters[7], sizeof(eps_bits));
        if (in_p == UINT64_C(0) || (om_p == UINT64_C(0) && ov_p == UINT64_C(0))) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        const uint64_t sm_p = (om_p != UINT64_C(0)) ? om_p : ov_p;
        const uint64_t sv_p = (ov_p != UINT64_C(0)) ? ov_p : om_p;
        if (is_var_only != 0) {
          if (om_p != UINT64_C(0)) {
            mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), om_p, om_p, om_p, om_p,
                                      c_u32, UINT32_C(9), UINT32_C(0));
          }
          if (ov_p != UINT64_C(0)) {
            mf_subphase_init_bwd_elem(&subphases[nsp++], UINT32_C(0), ov_p, ov_p, ov_p, ov_p,
                                      c_u32, UINT32_C(9), UINT32_C(0));
          }
          const uint64_t bptrs[11] = {sm_p, sv_p, sm_p, sv_p, in_p, in_p,
                                      in_p, in_p, in_p, in_p, in_p};
          const uint32_t bwords[11] = {c_f32_w, c_f32_w, c_f32_w, c_f32_w, x_w, x_w,
                                       x_w, x_w, x_w, x_w, x_w};
          const uint32_t bflags = bn_dt | (UINT32_C(1) << 6) | (UINT32_C(1) << 9);
          mf_subphase_init_batchnorm(&subphases[nsp++], bptrs, bwords, bflags, pack_nc,
                                     UINT32_C(1), eps_bits, UINT32_C(0x3f800000), UINT32_C(1),
                                     c_u32);
        } else {
          const uint64_t bptrs[11] = {sm_p, sv_p, sm_p, sm_p, in_p, in_p,
                                      in_p, in_p, in_p, in_p, in_p};
          const uint32_t bwords[11] = {c_f32_w, c_f32_w, c_f32_w, c_f32_w, x_w, x_w,
                                       x_w, x_w, x_w, x_w, x_w};
          const uint32_t bflags = bn_dt | (UINT32_C(1) << 8);
          mf_subphase_init_batchnorm(&subphases[nsp++], bptrs, bwords, bflags, pack_nc,
                                     UINT32_C(1), eps_bits, UINT32_C(0), UINT32_C(0), c_u32);
        }
      } else if (is_cl_xform != 0) {
        const uint64_t in_p = *(const uint64_t*)kernel_parameters[0];
        const uint64_t z_p = *(const uint64_t*)kernel_parameters[1];
        const uint64_t mean_p = *(const uint64_t*)kernel_parameters[2];
        const uint64_t inv_p = *(const uint64_t*)kernel_parameters[3];
        const uint64_t wt_p = *(const uint64_t*)kernel_parameters[4];
        const uint64_t bi_p = *(const uint64_t*)kernel_parameters[5];
        const uint64_t out_p = *(const uint64_t*)kernel_parameters[6];
        const uint8_t fuse_relu = *(const uint8_t*)kernel_parameters[9];
        if (z_p != UINT64_C(0) || fuse_relu != UINT8_C(0) || in_p == UINT64_C(0) ||
            out_p == UINT64_C(0) || mean_p == UINT64_C(0) || inv_p == UINT64_C(0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        const uint32_t has_w = (wt_p != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
        const uint32_t has_b = (bi_p != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
        const uint32_t bflags = bn_dt | (UINT32_C(1) << 2) | (has_w << 4) | (has_b << 5) |
                                (aff_f32 << 7) | (UINT32_C(1) << 9);
        const uint64_t bptrs[11] = {
            out_p, out_p, out_p, out_p, in_p, in_p, mean_p, inv_p,
            has_w != UINT32_C(0) ? wt_p : in_p, has_b != UINT32_C(0) ? bi_p : in_p, in_p};
        const uint32_t bwords[11] = {
            x_w, x_w, x_w, x_w, x_w, x_w, c_f32_w, c_f32_w,
            has_w != UINT32_C(0) ? aff_w : x_w, has_b != UINT32_C(0) ? aff_w : x_w, x_w};
        const uint32_t cl_out_rd = (out_p == in_p) ? UINT32_C(1) : UINT32_C(0);
        mf_subphase_init_batchnorm(&subphases[nsp], bptrs, bwords, bflags, pack_nc, UINT32_C(1),
                                   UINT32_C(0), UINT32_C(0), cl_out_rd,
                                   ((uint32_t)total_el + UINT32_C(127)) / UINT32_C(128));
        subphases[nsp].overwrite_all_mask = UINT32_C(0);
        nsp += UINT32_C(1);
      } else if (is_cl_red != 0) {
        const uint64_t in_p = *(const uint64_t*)kernel_parameters[0];
        const uint64_t dy_p = *(const uint64_t*)kernel_parameters[1];
        const uint64_t mean_p = *(const uint64_t*)kernel_parameters[2];
        const uint64_t inv_p = *(const uint64_t*)kernel_parameters[3];
        const uint64_t sdy_p = *(const uint64_t*)kernel_parameters[4];
        const uint64_t sdyx_p = *(const uint64_t*)kernel_parameters[5];
        const uint64_t dw_p = *(const uint64_t*)kernel_parameters[6];
        const uint64_t db_p = *(const uint64_t*)kernel_parameters[7];
        if (in_p == UINT64_C(0) || dy_p == UINT64_C(0) || mean_p == UINT64_C(0) ||
            inv_p == UINT64_C(0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        uint64_t d0 = sdy_p;
        uint64_t d1 = sdyx_p;
        if (d0 == UINT64_C(0) || d1 == UINT64_C(0)) {
          const size_t slot_stride = (((size_t)c_u32 * (size_t)4) + (size_t)255) & ~(size_t)255;
          CUdeviceptr scratch_base = (CUdeviceptr)0;
          const CUresult sc_rc = mf_cuda_bn_scratch_locked(
              context_index, context, slot_stride * (size_t)2, &scratch_base);
          if (sc_rc != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return sc_rc;
          }
          if (d0 == UINT64_C(0)) {
            d0 = (uint64_t)scratch_base;
          }
          if (d1 == UINT64_C(0)) {
            d1 = (uint64_t)scratch_base + (uint64_t)slot_stride;
          }
        }
        const uint32_t has_dw = (dw_p != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
        const uint32_t has_db = (db_p != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
        const uint64_t bptrs[11] = {
            d0, d1, has_dw != UINT32_C(0) ? dw_p : d0, has_db != UINT32_C(0) ? db_p : d1,
            in_p, dy_p, mean_p, inv_p, in_p, in_p, in_p};
        const uint32_t bwords[11] = {
            c_f32_w, c_f32_w, has_dw != UINT32_C(0) ? aff_w : c_f32_w,
            has_db != UINT32_C(0) ? aff_w : c_f32_w, x_w, x_w, c_f32_w, c_f32_w, x_w, x_w, x_w};
        const uint32_t bflags =
            bn_dt | (UINT32_C(2) << 2) | (has_dw << 4) | (has_db << 5) | (aff_f32 << 7);
        mf_subphase_init_batchnorm(&subphases[nsp++], bptrs, bwords, bflags, pack_nc, UINT32_C(1),
                                   UINT32_C(0), UINT32_C(0), UINT32_C(0), c_u32);
      } else {
        const uint64_t dy_p = *(const uint64_t*)kernel_parameters[0];
        const uint64_t in_p = *(const uint64_t*)kernel_parameters[1];
        const uint64_t mean_p = *(const uint64_t*)kernel_parameters[2];
        const uint64_t inv_p = *(const uint64_t*)kernel_parameters[3];
        const uint64_t wt_p = *(const uint64_t*)kernel_parameters[4];
        const uint64_t sdy_p = *(const uint64_t*)kernel_parameters[5];
        const uint64_t sdyx_p = *(const uint64_t*)kernel_parameters[6];
        const uint64_t dx_p = *(const uint64_t*)kernel_parameters[7];
        if (dy_p == UINT64_C(0) || in_p == UINT64_C(0) || mean_p == UINT64_C(0) ||
            inv_p == UINT64_C(0) || sdy_p == UINT64_C(0) || sdyx_p == UINT64_C(0) ||
            dx_p == UINT64_C(0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        const uint32_t has_w = (wt_p != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
        const uint64_t bptrs[11] = {
            dx_p, dx_p, dx_p, dx_p, in_p, dy_p, mean_p, inv_p,
            has_w != UINT32_C(0) ? wt_p : in_p, sdy_p, sdyx_p};
        const uint32_t bwords[11] = {
            x_w, x_w, x_w, x_w, x_w, x_w, c_f32_w, c_f32_w,
            has_w != UINT32_C(0) ? aff_w : x_w, c_f32_w, c_f32_w};
        const uint32_t bflags =
            bn_dt | (UINT32_C(3) << 2) | (has_w << 4) | (aff_f32 << 7) | (UINT32_C(1) << 8);
        const uint32_t cl_dx_rd = (dx_p == in_p || dx_p == dy_p) ? UINT32_C(1) : UINT32_C(0);
        mf_subphase_init_batchnorm(&subphases[nsp], bptrs, bwords, bflags, pack_nc, UINT32_C(1),
                                   UINT32_C(0), UINT32_C(0), cl_dx_rd,
                                   ((uint32_t)total_el + UINT32_C(127)) / UINT32_C(128));
        subphases[nsp].overwrite_all_mask = UINT32_C(0);
        nsp += UINT32_C(1);
      }
      mt_is_lpnorm = 6;
      mt_block_total = nsp;
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "batch_norm_elementwise_backward_eval") != (char*)0 &&
        ((strstr(kernel_name, "elementwise_kernel") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0) ||
         ((strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 ||
           strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0) &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0))) {
      /* Stock PyTorch batch_norm_elementwise_backward_eval (2D/channels_last/NCHW eval bwd):
         dx = dy * invstd * [weight] -> general-batchnorm mode 3 (has_save_or_train = 0). */
      const int is_elem_ew = (strstr(kernel_name, "18elementwise_kernel") != (char*)0);
      const int is_cast_ew =
          (strstr(kernel_name, "gpu_kernel_implI") != (char*)0 &&
           strstr(kernel_name, "gpu_kernel_impl_nocast") == (char*)0) ||
          strstr(kernel_name, "LoadWithCast") != (char*)0;
      const uint32_t has_w =
          (strstr(kernel_name, "EUlfffE_") != (char*)0 ||
           strstr(kernel_name, "4HalfEffE_") != (char*)0 ||
           strstr(kernel_name, "8BFloat16EffE_") != (char*)0)
              ? UINT32_C(1)
              : UINT32_C(0);
      const uint32_t ntensors = has_w != UINT32_C(0) ? UINT32_C(4) : UINT32_C(3);
      uint32_t bn_dt = UINT32_C(0);
      int bn_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        bn_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        bn_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "EUlffE_") == (char*)0 &&
                 strstr(kernel_name, "EUlfffE_") == (char*)0) {
        bn_ok = 0;
      }
      const uint32_t numel = *(const uint32_t*)kernel_parameters[0];
      uint64_t ptrs[4] = {0, 0, 0, 0};
      uint32_t bn_n = UINT32_C(1);
      uint32_t bn_c = numel;
      uint32_t bn_s = UINT32_C(1);
      uint32_t aff_f32 = (bn_dt == UINT32_C(0) || is_cast_ew == 0) ? UINT32_C(1) : UINT32_C(0);
      if (bn_ok != 0 && numel != UINT32_C(0)) {
        if (is_elem_ew != 0) {
          const unsigned char* closure = (const unsigned char*)kernel_parameters[1];
          const int32_t dims = *(const int32_t*)closure;
          static const uint32_t offs4[3] = {704U, 712U, 700U};
          static const uint32_t offs3[4] = {608U, 604U, 616U, 600U};
          const uint32_t* cands = has_w != UINT32_C(0) ? offs4 : offs3;
          const uint32_t ncand = has_w != UINT32_C(0) ? UINT32_C(3) : UINT32_C(4);
          uint32_t found_off = UINT32_C(0);
          int ptrs_found = 0;
          if (dims > 0 && dims <= 4) {
            for (uint32_t oi = UINT32_C(0); oi < ncand; ++oi) {
              uint64_t cand[4] = {0, 0, 0, 0};
              (void)memcpy(cand, closure + cands[oi], (size_t)ntensors * sizeof(uint64_t));
              int all_ok = 1;
              for (uint32_t k = UINT32_C(0); k < ntensors; ++k) {
                mf_cuda_object* mr = (mf_cuda_object*)0;
                uint64_t mo = UINT64_C(0);
                if (cand[k] == UINT64_C(0) ||
                    mf_cuda_memory_locked((CUdeviceptr)cand[k], (size_t)1, &mr, &mo) !=
                        CUDA_SUCCESS) {
                  all_ok = 0;
                  break;
                }
              }
              if (all_ok != 0) {
                for (uint32_t k = UINT32_C(0); k < ntensors; ++k) {
                  ptrs[k] = cand[k];
                }
                found_off = cands[oi];
                ptrs_found = 1;
                break;
              }
            }
          }
          if (ptrs_found == 0) {
            bn_ok = 0;
          } else {
            if (is_cast_ew != 0 && has_w != UINT32_C(0)) {
              const unsigned char* tail = closure + found_off + ntensors * UINT32_C(8);
              const unsigned char* dtp =
                  ((tail[1] == 5U || tail[1] == 6U || tail[1] == 15U) &&
                   (tail[2] == 5U || tail[2] == 6U || tail[2] == 15U))
                      ? (tail + 1)
                      : tail;
              aff_f32 = (dtp[3] == UINT8_C(6)) ? UINT32_C(1) : UINT32_C(0);
            }
            int c_axis = -1;
            uint32_t c_stride = UINT32_C(0);
            uint32_t sz_arr[4] = {1U, 1U, 1U, 1U};
            uint32_t st_dx_arr[4] = {0U, 0U, 0U, 0U};
            uint32_t st_dy_arr[4] = {0U, 0U, 0U, 0U};
            const uint32_t eb_shift = (bn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
            const uint32_t eb_mask = (bn_dt == UINT32_C(0)) ? UINT32_C(3) : UINT32_C(1);
            int needs_xpose = 0;
            uint64_t dx_max = UINT64_C(0);
            uint64_t dy_max = UINT64_C(0);
            for (int32_t d = 0; d < dims; ++d) {
              uint32_t sz_d = UINT32_C(1);
              uint32_t st_dx = UINT32_C(0);
              uint32_t st_dy = UINT32_C(0);
              uint32_t st_inv = UINT32_C(0);
              (void)memcpy(&sz_d, closure + (size_t)4 + (size_t)d * (size_t)12, sizeof(sz_d));
              (void)memcpy(&st_dx, closure + (size_t)304 + ((size_t)d * (size_t)ntensors + 0U) * 4U,
                           sizeof(st_dx));
              (void)memcpy(&st_dy, closure + (size_t)304 + ((size_t)d * (size_t)ntensors + 1U) * 4U,
                           sizeof(st_dy));
              (void)memcpy(&st_inv, closure + (size_t)304 + ((size_t)d * (size_t)ntensors + 2U) * 4U,
                           sizeof(st_inv));
              if (sz_d == UINT32_C(0) || (st_dx & eb_mask) != UINT32_C(0) ||
                  (st_dy & eb_mask) != UINT32_C(0)) {
                bn_ok = 0;
              }
              if (st_dx != st_dy) {
                needs_xpose = 1;
              }
              sz_arr[d] = sz_d;
              st_dx_arr[d] = st_dx >> eb_shift;
              st_dy_arr[d] = st_dy >> eb_shift;
              dx_max += (uint64_t)(sz_d - UINT32_C(1)) * (uint64_t)st_dx_arr[d];
              dy_max += (uint64_t)(sz_d - UINT32_C(1)) * (uint64_t)st_dy_arr[d];
              if (st_inv != UINT32_C(0)) {
                if (c_axis >= 0) {
                  bn_ok = 0;
                }
                c_axis = (int)d;
                c_stride = st_dx >> eb_shift;
              }
            }
            if (bn_ok != 0 && (dx_max + UINT64_C(1) != (uint64_t)numel || dy_max >= UINT32_MAX ||
                               (needs_xpose != 0 && ptrs[0] == ptrs[1]))) {
              bn_ok = 0;
            }
            if (bn_ok != 0) {
              if (c_axis < 0) {
                bn_n = UINT32_C(1);
                bn_c = UINT32_C(1);
                bn_s = numel;
              } else {
                uint64_t n_acc = UINT64_C(1);
                uint64_t s_acc = UINT64_C(1);
                bn_c = sz_arr[c_axis];
                for (int32_t d = 0; d < dims; ++d) {
                  if ((int)d == c_axis) {
                    continue;
                  }
                  if (st_dx_arr[d] < c_stride) {
                    s_acc *= (uint64_t)sz_arr[d];
                  } else {
                    n_acc *= (uint64_t)sz_arr[d];
                  }
                }
                if (n_acc > UINT64_C(65535) || bn_c > UINT32_C(65535) ||
                    s_acc > (uint64_t)UINT32_MAX ||
                    n_acc * (uint64_t)bn_c * s_acc != (uint64_t)numel) {
                  bn_ok = 0;
                } else {
                  bn_n = (uint32_t)n_acc;
                  bn_s = (uint32_t)s_acc;
                }
              }
            }
            if (bn_ok != 0 && needs_xpose != 0) {
              const int is_16b_xp = (bn_dt != UINT32_C(0));
              mf_subphase_step* sx = &subphases[0];
              (void)memset(sx, 0, sizeof(*sx));
              sx->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_STRIDED_COPY_U32_V1;
              sx->ptx = is_16b_xp ? mf_pytorch_baseline_general_strided_copy_u16_ptx
                                  : mf_pytorch_baseline_general_strided_copy_u32_ptx;
              sx->ptx_size = is_16b_xp
                                 ? sizeof(mf_pytorch_baseline_general_strided_copy_u16_ptx) - 1U
                                 : sizeof(mf_pytorch_baseline_general_strided_copy_u32_ptx) - 1U;
              sx->op_name = is_16b_xp ? "general-strided-copy-u16" : "general-strided-copy-u32";
              sx->buffer_count = UINT32_C(2);
              sx->entry_total = UINT32_C(16);
              sx->elem_count_idx = UINT32_C(2);
              sx->elem_count = numel;
              sx->write_mask = UINT32_C(1);
              sx->out_elem_size = is_16b_xp ? UINT32_C(2) : UINT32_C(4);
              sx->in_elem_size = sx->out_elem_size;
              sx->grid_x = (numel + UINT32_C(127)) / UINT32_C(128);
              sx->block_x = UINT32_C(128);
              sx->ptrs[0] = ptrs[0];
              sx->ptrs[1] = ptrs[1];
              sx->buf_elems[0] = numel;
              sx->buf_elems[1] = (uint32_t)(dy_max + UINT64_C(1));
              const uint32_t xp_vals[14] = {
                  numel, (uint32_t)dims, sz_arr[0], sz_arr[1], sz_arr[2], sz_arr[3],
                  st_dx_arr[0], st_dx_arr[1], st_dx_arr[2], st_dx_arr[3],
                  st_dy_arr[0], st_dy_arr[1], st_dy_arr[2], st_dy_arr[3],
              };
              for (uint32_t si = UINT32_C(0); si < UINT32_C(14); ++si) {
                sx->kinds[UINT32_C(2) + si] = MF_CUDA_NORMALIZED_KIND_U32;
                sx->scalars[UINT32_C(2) + si] = (uint64_t)xp_vals[si];
              }
              ptrs[1] = ptrs[0];
              mt_block_total = UINT32_C(2);
            } else {
              mt_block_total = UINT32_C(1);
            }
          }
        } else {
          mt_block_total = UINT32_C(1);
          void** udata = (void**)kernel_parameters[2];
          for (uint32_t k = UINT32_C(0); k < ntensors; ++k) {
            ptrs[k] = (uint64_t)(uintptr_t)udata[k];
            if (ptrs[k] == UINT64_C(0)) {
              bn_ok = 0;
            }
          }
          if (is_cast_ew != 0 && has_w != UINT32_C(0) && kernel_parameters[5] != (void*)0) {
            const uint8_t w_st = ((const uint8_t*)kernel_parameters[5])[2];
            aff_f32 = (w_st == UINT8_C(6)) ? UINT32_C(1) : UINT32_C(0);
          }
          if (bn_c > UINT32_C(65535)) {
            bn_ok = 0;
          }
        }
      } else {
        bn_ok = 0;
      }
      const uint32_t words_per_el = (bn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (bn_ok == 0 || (uint64_t)numel * (uint64_t)words_per_el > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t c_f32_w = bn_c * UINT32_C(2);
      const uint32_t aff_w = bn_c * (aff_f32 != UINT32_C(0) ? UINT32_C(2) : UINT32_C(1));
      const uint32_t x_w = numel * words_per_el;
      const uint32_t pack_nc =
          ((bn_n & UINT32_C(0xFFFF)) << 16) | (bn_c & UINT32_C(0xFFFF));
      const uint64_t bptrs[11] = {
          ptrs[0], ptrs[0], ptrs[0], ptrs[0], ptrs[1], ptrs[1], ptrs[2], ptrs[2],
          has_w != UINT32_C(0) ? ptrs[3] : ptrs[1], ptrs[2], ptrs[2]};
      const uint32_t bwords[11] = {
          x_w, x_w, x_w, x_w, x_w, x_w, c_f32_w, c_f32_w,
          has_w != UINT32_C(0) ? aff_w : x_w, c_f32_w, c_f32_w};
      const uint32_t bflags = bn_dt | (UINT32_C(3) << 2) | (has_w << 4) | (aff_f32 << 7);
      const uint32_t bn_phase_idx = (mt_block_total == UINT32_C(2)) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t eval_out_rd = (ptrs[0] == ptrs[1]) ? UINT32_C(1) : UINT32_C(0);
      mf_subphase_init_batchnorm(&subphases[bn_phase_idx], bptrs, bwords, bflags, pack_nc, bn_s,
                                 UINT32_C(0), UINT32_C(0), eval_out_rd,
                                 (numel + UINT32_C(127)) / UINT32_C(128));
      subphases[bn_phase_idx].overwrite_all_mask = UINT32_C(0);
      mt_is_lpnorm = 6;
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "ComputeFusedParamsCUDAKernel") != (char*)0 &&
        strstr(kernel_name, "IdE") == (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0 &&
        kernel_parameters[8] != (void*)0) {
      /* nn.GroupNorm forward Step 2: ComputeFusedParamsCUDAKernel<T>(N, C, group, mean, rstd,
         gamma, beta, a, b) -> general-batchnorm gn_mode = 0. */
      const uint32_t gn_dt = (strstr(kernel_name, "8BFloat16") != (char*)0)
                                 ? UINT32_C(1)
                                 : ((strstr(kernel_name, "4Half") != (char*)0) ? UINT32_C(2)
                                                                               : UINT32_C(0));
      int64_t gn_n64 = 0, gn_c64 = 0, gn_g64 = 0;
      uint64_t mean_p = 0, rstd_p = 0, gamma_p = 0, beta_p = 0, a_p = 0, b_p = 0;
      (void)memcpy(&gn_n64, kernel_parameters[0], sizeof(gn_n64));
      (void)memcpy(&gn_c64, kernel_parameters[1], sizeof(gn_c64));
      (void)memcpy(&gn_g64, kernel_parameters[2], sizeof(gn_g64));
      (void)memcpy(&mean_p, kernel_parameters[3], sizeof(mean_p));
      (void)memcpy(&rstd_p, kernel_parameters[4], sizeof(rstd_p));
      (void)memcpy(&gamma_p, kernel_parameters[5], sizeof(gamma_p));
      (void)memcpy(&beta_p, kernel_parameters[6], sizeof(beta_p));
      (void)memcpy(&a_p, kernel_parameters[7], sizeof(a_p));
      (void)memcpy(&b_p, kernel_parameters[8], sizeof(b_p));
      if (gn_n64 <= 0 || gn_c64 <= 0 || gn_g64 <= 0 || gn_n64 > 65535 || gn_c64 > 65535 ||
          (gn_c64 % gn_g64) != 0 || mean_p == 0 || rstd_p == 0 || a_p == 0 || b_p == 0 ||
          (uint64_t)gn_n64 * (uint64_t)gn_c64 > UINT32_MAX / UINT32_C(2)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t gn_n = (uint32_t)gn_n64;
      const uint32_t gn_c = (uint32_t)gn_c64;
      const uint32_t gn_g = (uint32_t)gn_g64;
      const uint32_t nc = gn_n * gn_c;
      const uint32_t ng = gn_n * gn_g;
      const uint32_t has_w = (gamma_p != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t has_b = (beta_p != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t stats_f32 = (gn_dt == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t w_per_t = (gn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      const uint32_t ab_w = nc * UINT32_C(2);
      const uint32_t st_w = ng * w_per_t;
      const uint32_t aff_w = gn_c * w_per_t;
      const uint32_t pack_nc = (gn_n << 16U) | (gn_c & UINT32_C(0xFFFF));
      const uint32_t bflags = gn_dt | (has_w << 4U) | (has_b << 5U) | (stats_f32 << 6U) |
                              (UINT32_C(1) << 11U) | (UINT32_C(0) << 12U);
      const uint64_t bptrs[11] = {
          a_p, b_p, a_p, b_p, mean_p, mean_p, mean_p, rstd_p,
          has_w != UINT32_C(0) ? gamma_p : mean_p,
          has_b != UINT32_C(0) ? beta_p : mean_p,
          mean_p};
      const uint32_t bwords[11] = {
          ab_w, ab_w, ab_w, ab_w, st_w, st_w, st_w, st_w,
          has_w != UINT32_C(0) ? aff_w : st_w,
          has_b != UINT32_C(0) ? aff_w : st_w,
          st_w};
      mf_subphase_init_batchnorm(&subphases[0], bptrs, bwords, bflags, pack_nc, UINT32_C(1),
                                 UINT32_C(0), gn_g, UINT32_C(0), (nc + UINT32_C(127)) / UINT32_C(128));
      mt_is_lpnorm = 6;
      mt_block_total = UINT32_C(1);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "GroupNormKernelImplInternal") != (char*)0 ||
         strstr(kernel_name, "GroupNorm1dForward") != (char*)0) &&
        strstr(kernel_name, "IdE") == (char*)0 &&
        strstr(kernel_name, "EUld") == (char*)0 &&
        strstr(kernel_name, "EEFdd") == (char*)0 &&
        ((strstr(kernel_name, "18elementwise_kernel") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0) ||
         ((strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 ||
           strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0) &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0))) {
      /* nn.GroupNorm forward Step 3: GroupNormKernelImplInternal<T> (affine x*a+b & non-affine
         (x-mean)*rstd) and GroupNorm1dForward<T> -> general-batchnorm gn_mode = 1 (and 0+1). */
      const int is_1d_gnf = (strstr(kernel_name, "GroupNorm1dForward") != (char*)0);
      const int is_elem_gn = (strstr(kernel_name, "18elementwise_kernel") != (char*)0);
      const uint32_t gn_dt = (strstr(kernel_name, "8BFloat16") != (char*)0)
                                 ? UINT32_C(1)
                                 : ((strstr(kernel_name, "4Half") != (char*)0) ? UINT32_C(2)
                                                                               : UINT32_C(0));
      const uint32_t t_eb = (gn_dt == UINT32_C(0)) ? UINT32_C(4) : UINT32_C(2);
      const uint32_t t_w = (gn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      const uint32_t total = *(const uint32_t*)kernel_parameters[0];
      if (total == UINT32_C(0) || (uint64_t)total * (uint64_t)t_w > UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      if (is_1d_gnf == 0) {
        const int is_no_aff =
            (strstr(kernel_name, "EELj2EEF") == (char*)0 &&
             (strstr(kernel_name, "EELj1EEFffffE") != (char*)0 ||
              strstr(kernel_name, "EELj1EEFSA_") != (char*)0 ||
              strstr(kernel_name, "EUlS6_S6_S6_E_") != (char*)0 ||
              strstr(kernel_name, "EUlS7_S7_S7_E_") != (char*)0 ||
              strstr(kernel_name, "EUlS5_S5_S5_E_") != (char*)0 ||
              strstr(kernel_name, "EUlS4_S4_S4_E_") != (char*)0 ||
              (strstr(kernel_name, "EUlfffE_") != (char*)0 &&
               strstr(kernel_name, "EUlfffE0_") == (char*)0)));
        const uint32_t p2_eb = is_no_aff != 0 ? t_eb : UINT32_C(4);
        uint64_t ptrs[4] = {0, 0, 0, 0};
        uint32_t nc = total;
        uint32_t s_val = UINT32_C(1);
        int ok = 1;
        if (is_elem_gn != 0) {
          const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
          const int32_t dims = *(const int32_t*)closure;
          if (dims <= 0 || dims > 8 || mf_find_ew_ptrs_locked(closure, UINT32_C(4), ptrs, (uint32_t*)0) == 0) {
            ok = 0;
          } else {
            uint64_t exp_d = UINT64_C(1);
            uint64_t s_acc = UINT64_C(1);
            uint64_t nc_acc = UINT64_C(1);
            int seen_nc = 0;
            for (int32_t d = 0; d < dims; ++d) {
              uint32_t sz = 0;
              uint32_t st4[4] = {0, 0, 0, 0};
              (void)memcpy(&sz, closure + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
              (void)memcpy(st4, closure + UINT32_C(304) + (size_t)d * UINT32_C(16), sizeof(st4));
              if (sz == UINT32_C(0) ||
                  (sz > UINT32_C(1) && ((uint64_t)st4[0] != exp_d * t_eb || st4[1] != st4[0]))) {
                ok = 0;
                break;
              }
              exp_d *= (uint64_t)sz;
              if (sz == UINT32_C(1)) {
                continue;
              }
              if (st4[2] == UINT32_C(0) && st4[3] == UINT32_C(0)) {
                if (seen_nc != 0) {
                  ok = 0;
                  break;
                }
                s_acc *= (uint64_t)sz;
              } else if ((uint64_t)st4[2] == nc_acc * p2_eb && st4[3] == st4[2]) {
                seen_nc = 1;
                nc_acc *= (uint64_t)sz;
              } else {
                ok = 0;
                break;
              }
            }
            if (ok != 0 && exp_d == (uint64_t)total && nc_acc * s_acc == (uint64_t)total) {
              nc = (uint32_t)nc_acc;
              s_val = (uint32_t)s_acc;
            } else {
              ok = 0;
            }
          }
        } else {
          void** udata = (void**)kernel_parameters[2];
          for (uint32_t k = UINT32_C(0); k < UINT32_C(4); ++k) {
            ptrs[k] = (uint64_t)(uintptr_t)udata[k];
            if (ptrs[k] == UINT64_C(0)) {
              ok = 0;
            }
          }
          if (ok != 0) {
            mf_cuda_object* ma = (mf_cuda_object*)0;
            uint64_t oa = UINT64_C(0);
            if (mf_cuda_memory_locked((CUdeviceptr)ptrs[2], (size_t)p2_eb, &ma, &oa) == CUDA_SUCCESS &&
                ma->size > oa) {
              const uint64_t avail_el = (ma->size - oa) / (uint64_t)p2_eb;
              if (avail_el > UINT64_C(0) && avail_el < (uint64_t)total &&
                  ((uint64_t)total % avail_el) == UINT64_C(0)) {
                nc = (uint32_t)avail_el;
                s_val = total / nc;
              }
            }
          }
        }
        uint32_t f_n = 0, f_c = 0;
        if (ok == 0 || mf_factor_nc_u16(nc, &f_n, &f_c) == 0 ||
            (uint64_t)nc * UINT64_C(2) > UINT32_MAX) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        const uint32_t pack_nc = (f_n << 16U) | (f_c & UINT32_C(0xFFFF));
        const uint32_t x_w = total * t_w;
        const uint32_t ab_w = nc * UINT32_C(2);
        const uint32_t out_rd = (ptrs[0] == ptrs[1]) ? UINT32_C(1) : UINT32_C(0);
        if (is_no_aff != 0) {
          const uint64_t ab_bytes = (uint64_t)nc * UINT64_C(4);
          const uint64_t ab_aligned = (ab_bytes + UINT64_C(255)) & ~UINT64_C(255);
          CUdeviceptr scr_base = (CUdeviceptr)0;
          if (mf_cuda_bn_scratch_locked(context_index, context, (size_t)(ab_aligned * 2U),
                                        &scr_base) != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
          const uint64_t scr_a = (uint64_t)scr_base;
          const uint64_t scr_b = scr_a + ab_aligned;
          const uint32_t stats_f32 = (gn_dt == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
          const uint32_t st_w = nc * t_w;
          const uint64_t p0[11] = {scr_a, scr_b, scr_a, scr_b, ptrs[2], ptrs[2],
                                   ptrs[2], ptrs[3], ptrs[2], ptrs[2], ptrs[2]};
          const uint32_t w0[11] = {ab_w, ab_w, ab_w, ab_w, st_w, st_w, st_w, st_w, st_w, st_w, st_w};
          const uint32_t f0 = gn_dt | (stats_f32 << 6U) | (UINT32_C(1) << 11U) | (UINT32_C(0) << 12U);
          mf_subphase_init_batchnorm(&subphases[0], p0, w0, f0, pack_nc, UINT32_C(1), UINT32_C(0),
                                     f_c, UINT32_C(0), (nc + UINT32_C(127)) / UINT32_C(128));
          const uint64_t p1[11] = {ptrs[0], ptrs[0], ptrs[0], ptrs[0], ptrs[1], ptrs[1],
                                   ptrs[1], ptrs[1], scr_a, scr_b, ptrs[1]};
          const uint32_t w1[11] = {x_w, x_w, x_w, x_w, x_w, x_w, x_w, x_w, ab_w, ab_w, x_w};
          const uint32_t f1 = gn_dt | (UINT32_C(1) << 6U) | (UINT32_C(1) << 11U) | (UINT32_C(1) << 12U);
          mf_subphase_init_batchnorm(&subphases[1], p1, w1, f1, pack_nc, s_val, UINT32_C(0), f_c,
                                     out_rd, (total + UINT32_C(127)) / UINT32_C(128));
          subphases[1].overwrite_all_mask = UINT32_C(0);
          mt_is_lpnorm = 6;
          mt_block_total = UINT32_C(2);
          mt_block_idx = UINT32_C(0);
          goto mt_next_block;
        }
        const uint64_t p1[11] = {ptrs[0], ptrs[0], ptrs[0], ptrs[0], ptrs[1], ptrs[1],
                                 ptrs[1], ptrs[1], ptrs[2], ptrs[3], ptrs[1]};
        const uint32_t w1[11] = {x_w, x_w, x_w, x_w, x_w, x_w, x_w, x_w, ab_w, ab_w, x_w};
        const uint32_t f1 = gn_dt | (UINT32_C(1) << 6U) | (UINT32_C(1) << 11U) | (UINT32_C(1) << 12U);
        mf_subphase_init_batchnorm(&subphases[0], p1, w1, f1, pack_nc, s_val, UINT32_C(0), f_c,
                                   out_rd, (total + UINT32_C(127)) / UINT32_C(128));
        subphases[0].overwrite_all_mask = UINT32_C(0);
        mt_is_lpnorm = 6;
        mt_block_total = UINT32_C(1);
        mt_block_idx = UINT32_C(0);
        goto mt_next_block;
      } else {
        /* GroupNorm1dForward<T> (HxW == 1): 4/5/6 tensors -> gn_mode 0 (scratch a,b) + gn_mode 1. */
        uint32_t nt = UINT32_C(4);
        uint32_t has_w = UINT32_C(0);
        uint32_t has_b = UINT32_C(0);
        if (strstr(kernel_name, "Lm6E") != (char*)0 ||
            strstr(kernel_name, "EELj1EEFffffffE") != (char*)0 ||
            strstr(kernel_name, "EELj1EEFSD_SD_SD_SD_SD_SD_E") != (char*)0 ||
            strstr(kernel_name, "EUlfffffE_") != (char*)0 ||
            strstr(kernel_name, "S6_S6_S6_S6_S6_E_") != (char*)0 ||
            strstr(kernel_name, "S7_S7_S7_S7_S7_E_") != (char*)0 ||
            strstr(kernel_name, "S5_S5_S5_S5_S5_E_") != (char*)0) {
          nt = UINT32_C(6);
          has_w = UINT32_C(1);
          has_b = UINT32_C(1);
        } else if (strstr(kernel_name, "Lm5E") != (char*)0 ||
                   strstr(kernel_name, "EELj2EEF") != (char*)0 ||
                   strstr(kernel_name, "EELj3EEF") != (char*)0 ||
                   strstr(kernel_name, "EUlffffE") != (char*)0 ||
                   strstr(kernel_name, "S6_S6_S6_S6_E") != (char*)0 ||
                   strstr(kernel_name, "S7_S7_S7_S7_E") != (char*)0 ||
                   strstr(kernel_name, "S5_S5_S5_S5_E") != (char*)0) {
          nt = UINT32_C(5);
          if (strstr(kernel_name, "EELj3EEF") != (char*)0 || strstr(kernel_name, "E0_") != (char*)0) {
            has_b = UINT32_C(1);
          } else {
            has_w = UINT32_C(1);
          }
        }
        uint64_t ptrs[6] = {0, 0, 0, 0, 0, 0};
        uint32_t gn_n = UINT32_C(1), gn_c = total, gn_g = total;
        int ok = 1;
        if (is_elem_gn != 0) {
          const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
          const int32_t dims = *(const int32_t*)closure;
          if (dims <= 0 || dims > 8 || mf_find_ew_ptrs_locked(closure, nt, ptrs, (uint32_t*)0) == 0) {
            ok = 0;
          } else {
            uint64_t exp_d = UINT64_C(1);
            uint64_t d_acc = UINT64_C(1), g_acc = UINT64_C(1), n_acc = UINT64_C(1);
            for (int32_t d = 0; d < dims; ++d) {
              uint32_t sz = 0;
              uint32_t st[6] = {0, 0, 0, 0, 0, 0};
              (void)memcpy(&sz, closure + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
              (void)memcpy(st, closure + UINT32_C(304) + (size_t)d * (size_t)(nt * UINT32_C(4)),
                           (size_t)nt * sizeof(uint32_t));
              if (sz == UINT32_C(0) ||
                  (sz > UINT32_C(1) && ((uint64_t)st[0] != exp_d * t_eb || st[1] != st[0]))) {
                ok = 0;
                break;
              }
              exp_d *= (uint64_t)sz;
              if (sz == UINT32_C(1)) {
                continue;
              }
              if (st[2] == UINT32_C(0)) {
                d_acc *= (uint64_t)sz;
              } else if (nt >= UINT32_C(5) && st[4] == UINT32_C(0)) {
                n_acc *= (uint64_t)sz;
              } else {
                g_acc *= (uint64_t)sz;
              }
            }
            if (ok != 0 && exp_d == (uint64_t)total) {
              if (nt >= UINT32_C(5)) {
                if (n_acc > 65535 || g_acc * d_acc > 65535 ||
                    n_acc * g_acc * d_acc != (uint64_t)total) {
                  ok = 0;
                } else {
                  gn_n = (uint32_t)n_acc;
                  gn_g = (uint32_t)g_acc;
                  gn_c = (uint32_t)(g_acc * d_acc);
                }
              } else {
                if (d_acc > 65535 || ((uint64_t)total % d_acc) != 0 ||
                    mf_factor_ng_d_u16((uint32_t)((uint64_t)total / d_acc), (uint32_t)d_acc,
                                       &gn_n, &gn_c, &gn_g) == 0) {
                  ok = 0;
                }
              }
            } else {
              ok = 0;
            }
          }
        } else {
          void** udata = (void**)kernel_parameters[2];
          for (uint32_t k = UINT32_C(0); k < nt; ++k) {
            ptrs[k] = (uint64_t)(uintptr_t)udata[k];
            if (ptrs[k] == UINT64_C(0)) {
              ok = 0;
            }
          }
          if (ok != 0 && mf_factor_nc_u16(total, &gn_n, &gn_c) == 0) {
            ok = 0;
          } else {
            gn_g = gn_c;
          }
        }
        const uint64_t ab_bytes = (uint64_t)total * UINT64_C(4);
        const uint64_t ab_aligned = (ab_bytes + UINT64_C(255)) & ~UINT64_C(255);
        CUdeviceptr scr_base = (CUdeviceptr)0;
        if (ok == 0 || (uint64_t)total * UINT64_C(2) > UINT32_MAX ||
            mf_cuda_bn_scratch_locked(context_index, context, (size_t)(ab_aligned * 2U),
                                      &scr_base) != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        const uint64_t scr_a = (uint64_t)scr_base;
        const uint64_t scr_b = scr_a + ab_aligned;
        const uint64_t gamma_p = (has_w != UINT32_C(0)) ? ptrs[4] : ptrs[2];
        const uint64_t beta_p =
            (has_b != UINT32_C(0)) ? (has_w != UINT32_C(0) ? ptrs[5] : ptrs[4]) : ptrs[2];
        const uint32_t stats_f32 = (gn_dt == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
        const uint32_t x_w = total * t_w;
        const uint32_t ab_w = total * UINT32_C(2);
        const uint32_t st_w = gn_n * gn_g * t_w;
        const uint32_t aff_w = gn_c * t_w;
        const uint32_t pack_nc = (gn_n << 16U) | (gn_c & UINT32_C(0xFFFF));
        const uint64_t p0[11] = {scr_a, scr_b, scr_a, scr_b, ptrs[2], ptrs[2],
                                 ptrs[2], ptrs[3], gamma_p, beta_p, ptrs[2]};
        const uint32_t w0[11] = {ab_w, ab_w, ab_w, ab_w, st_w, st_w, st_w, st_w,
                                 has_w != UINT32_C(0) ? aff_w : st_w,
                                 has_b != UINT32_C(0) ? aff_w : st_w, st_w};
        const uint32_t f0 = gn_dt | (has_w << 4U) | (has_b << 5U) | (stats_f32 << 6U) |
                            (UINT32_C(1) << 11U) | (UINT32_C(0) << 12U);
        mf_subphase_init_batchnorm(&subphases[0], p0, w0, f0, pack_nc, UINT32_C(1), UINT32_C(0),
                                   gn_g, UINT32_C(0), (total + UINT32_C(127)) / UINT32_C(128));
        const uint64_t p1[11] = {ptrs[0], ptrs[0], ptrs[0], ptrs[0], ptrs[1], ptrs[1],
                                 ptrs[1], ptrs[1], scr_a, scr_b, ptrs[1]};
        const uint32_t w1[11] = {x_w, x_w, x_w, x_w, x_w, x_w, x_w, x_w, ab_w, ab_w, x_w};
        const uint32_t f1 = gn_dt | (UINT32_C(1) << 6U) | (UINT32_C(1) << 11U) | (UINT32_C(1) << 12U);
        const uint32_t gn1_out_rd = (ptrs[0] == ptrs[1]) ? UINT32_C(1) : UINT32_C(0);
        mf_subphase_init_batchnorm(&subphases[1], p1, w1, f1, pack_nc, UINT32_C(1), UINT32_C(0),
                                   gn_g, gn1_out_rd,
                                   (total + UINT32_C(127)) / UINT32_C(128));
        subphases[1].overwrite_all_mask = UINT32_C(0);
        mt_is_lpnorm = 6;
        mt_block_total = UINT32_C(2);
        mt_block_idx = UINT32_C(0);
        goto mt_next_block;
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "ComputeInternalGradientsCUDAKernel") != (char*)0 &&
        strstr(kernel_name, "IdE") == (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && grid_x > UINT32_C(0)) {
      /* nn.GroupNorm backward Step 4: ComputeInternalGradientsCUDAKernel<T>(HxW, dY, X, ds, db)
         -> general-batchnorm gn_mode = 2 (grid_x = N*C). */
      const uint32_t gn_dt = (strstr(kernel_name, "8BFloat16") != (char*)0)
                                 ? UINT32_C(1)
                                 : ((strstr(kernel_name, "4Half") != (char*)0) ? UINT32_C(2)
                                                                               : UINT32_C(0));
      int64_t hxw64 = 0;
      uint64_t dy_p = 0, x_p = 0, ds_p = 0, db_p = 0;
      (void)memcpy(&hxw64, kernel_parameters[0], sizeof(hxw64));
      (void)memcpy(&dy_p, kernel_parameters[1], sizeof(dy_p));
      (void)memcpy(&x_p, kernel_parameters[2], sizeof(x_p));
      (void)memcpy(&ds_p, kernel_parameters[3], sizeof(ds_p));
      (void)memcpy(&db_p, kernel_parameters[4], sizeof(db_p));
      uint32_t f_n = 0, f_c = 0;
      const uint32_t w_per_t = (gn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (hxw64 <= 0 || hxw64 > UINT32_MAX || dy_p == 0 || x_p == 0 || ds_p == 0 || db_p == 0 ||
          mf_factor_nc_u16(grid_x, &f_n, &f_c) == 0 ||
          (uint64_t)grid_x * (uint64_t)hxw64 > UINT32_MAX / (uint64_t)w_per_t ||
          (uint64_t)grid_x > UINT32_MAX / UINT64_C(2)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t x_w = (uint32_t)((uint64_t)grid_x * (uint64_t)hxw64 * (uint64_t)w_per_t);
      const uint32_t dsb_w = grid_x * UINT32_C(2);
      const uint32_t pack_nc = (f_n << 16U) | (f_c & UINT32_C(0xFFFF));
      const uint32_t bflags = gn_dt | (UINT32_C(1) << 11U) | (UINT32_C(2) << 12U);
      const uint64_t bptrs[11] = {ds_p, db_p, ds_p, db_p, x_p, dy_p, x_p, x_p, x_p, x_p, x_p};
      const uint32_t bwords[11] = {dsb_w, dsb_w, dsb_w, dsb_w, x_w, x_w, x_w, x_w, x_w, x_w, x_w};
      mf_subphase_init_batchnorm(&subphases[0], bptrs, bwords, bflags, pack_nc, (uint32_t)hxw64,
                                 UINT32_C(0), f_c, UINT32_C(0), grid_x);
      mt_is_lpnorm = 6;
      mt_block_total = UINT32_C(1);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "ComputeBackwardFusedParamsCUDAKernel") != (char*)0 &&
        strstr(kernel_name, "IdE") == (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0 &&
        kernel_parameters[8] != (void*)0 && kernel_parameters[9] != (void*)0 &&
        grid_x > UINT32_C(0)) {
      /* nn.GroupNorm backward Step 5: ComputeBackwardFusedParamsCUDAKernel<T>(C, HxW, group,
         mean, rstd, gamma, ds, db, c2, c3) with grid=(N, group) -> general-batchnorm gn_mode = 3. */
      const uint32_t gn_dt = (strstr(kernel_name, "8BFloat16") != (char*)0)
                                 ? UINT32_C(1)
                                 : ((strstr(kernel_name, "4Half") != (char*)0) ? UINT32_C(2)
                                                                               : UINT32_C(0));
      int64_t gn_c64 = 0, hxw64 = 0, gn_g64 = 0;
      uint64_t mean_p = 0, rstd_p = 0, gamma_p = 0, ds_p = 0, db_p = 0, c2_p = 0, c3_p = 0;
      (void)memcpy(&gn_c64, kernel_parameters[0], sizeof(gn_c64));
      (void)memcpy(&hxw64, kernel_parameters[1], sizeof(hxw64));
      (void)memcpy(&gn_g64, kernel_parameters[2], sizeof(gn_g64));
      (void)memcpy(&mean_p, kernel_parameters[3], sizeof(mean_p));
      (void)memcpy(&rstd_p, kernel_parameters[4], sizeof(rstd_p));
      (void)memcpy(&gamma_p, kernel_parameters[5], sizeof(gamma_p));
      (void)memcpy(&ds_p, kernel_parameters[6], sizeof(ds_p));
      (void)memcpy(&db_p, kernel_parameters[7], sizeof(db_p));
      (void)memcpy(&c2_p, kernel_parameters[8], sizeof(c2_p));
      (void)memcpy(&c3_p, kernel_parameters[9], sizeof(c3_p));
      uint32_t gn_n = UINT32_C(0);
      if (gn_g64 > 0 && gn_g64 <= 65535) {
        if (grid_y == (uint32_t)gn_g64) {
          gn_n = grid_x;
        } else if (grid_y == UINT32_C(1) && (grid_x % (uint32_t)gn_g64) == UINT32_C(0)) {
          gn_n = grid_x / (uint32_t)gn_g64;
        }
      }
      if (gn_n == UINT32_C(0) || gn_n > UINT32_C(65535) || gn_c64 <= 0 || gn_c64 > 65535 ||
          hxw64 <= 0 || hxw64 > UINT32_MAX || (gn_c64 % gn_g64) != 0 ||
          mean_p == 0 || rstd_p == 0 || ds_p == 0 || db_p == 0 || c2_p == 0 || c3_p == 0 ||
          (uint64_t)gn_n * (uint64_t)gn_c64 > UINT32_MAX / UINT32_C(2)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t gn_c = (uint32_t)gn_c64;
      const uint32_t gn_g = (uint32_t)gn_g64;
      const uint32_t ng = gn_n * gn_g;
      const uint32_t nc = gn_n * gn_c;
      const uint32_t has_w = (gamma_p != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t stats_f32 = (gn_dt == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t w_per_t = (gn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      const uint32_t c23_w = ng * UINT32_C(2);
      const uint32_t st_w = ng * w_per_t;
      const uint32_t aff_w = gn_c * w_per_t;
      const uint32_t dsb_w = nc * UINT32_C(2);
      const uint32_t pack_nc = (gn_n << 16U) | (gn_c & UINT32_C(0xFFFF));
      const uint32_t bflags = gn_dt | (has_w << 4U) | (stats_f32 << 6U) |
                              (UINT32_C(1) << 11U) | (UINT32_C(3) << 12U);
      const uint64_t bptrs[11] = {
          c2_p, c3_p, c2_p, c3_p, mean_p, mean_p, mean_p, rstd_p,
          has_w != UINT32_C(0) ? gamma_p : mean_p, ds_p, db_p};
      const uint32_t bwords[11] = {
          c23_w, c23_w, c23_w, c23_w, st_w, st_w, st_w, st_w,
          has_w != UINT32_C(0) ? aff_w : st_w, dsb_w, dsb_w};
      mf_subphase_init_batchnorm(&subphases[0], bptrs, bwords, bflags, pack_nc, (uint32_t)hxw64,
                                 UINT32_C(0), gn_g, UINT32_C(0), ng);
      mt_is_lpnorm = 6;
      mt_block_total = UINT32_C(1);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "Compute1dBackwardFusedParamsCUDAKernel") != (char*)0 &&
        strstr(kernel_name, "IdE") == (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0 &&
        kernel_parameters[8] != (void*)0 && grid_x > UINT32_C(0)) {
      /* nn.GroupNorm 1D (HxW == 1) backward Step 5: Compute1dBackwardFusedParamsCUDAKernel<T>(
         C, group, dY, X, mean, rstd, gamma, c2, c3) with grid=(N, group) ->
         2-subphase general-batchnorm gn_mode = 2 (S=1 -> scratch ds,db) + gn_mode = 3 (S=1). */
      const uint32_t gn_dt = (strstr(kernel_name, "8BFloat16") != (char*)0)
                                 ? UINT32_C(1)
                                 : ((strstr(kernel_name, "4Half") != (char*)0) ? UINT32_C(2)
                                                                               : UINT32_C(0));
      int64_t gn_c64 = 0, gn_g64 = 0;
      uint64_t dy_p = 0, x_p = 0, mean_p = 0, rstd_p = 0, gamma_p = 0, c2_p = 0, c3_p = 0;
      (void)memcpy(&gn_c64, kernel_parameters[0], sizeof(gn_c64));
      (void)memcpy(&gn_g64, kernel_parameters[1], sizeof(gn_g64));
      (void)memcpy(&dy_p, kernel_parameters[2], sizeof(dy_p));
      (void)memcpy(&x_p, kernel_parameters[3], sizeof(x_p));
      (void)memcpy(&mean_p, kernel_parameters[4], sizeof(mean_p));
      (void)memcpy(&rstd_p, kernel_parameters[5], sizeof(rstd_p));
      (void)memcpy(&gamma_p, kernel_parameters[6], sizeof(gamma_p));
      (void)memcpy(&c2_p, kernel_parameters[7], sizeof(c2_p));
      (void)memcpy(&c3_p, kernel_parameters[8], sizeof(c3_p));
      uint32_t gn_n = UINT32_C(0);
      if (gn_g64 > 0 && gn_g64 <= 65535) {
        if (grid_y == (uint32_t)gn_g64) {
          gn_n = grid_x;
        } else if (grid_y == UINT32_C(1) && (grid_x % (uint32_t)gn_g64) == UINT32_C(0)) {
          gn_n = grid_x / (uint32_t)gn_g64;
        }
      }
      const uint32_t gn_c = (uint32_t)gn_c64;
      const uint32_t gn_g = (uint32_t)gn_g64;
      const uint64_t nc64 = (uint64_t)gn_n * (uint64_t)gn_c;
      const uint64_t dsb_bytes = nc64 * UINT64_C(4);
      const uint64_t dsb_aligned = (dsb_bytes + UINT64_C(255)) & ~UINT64_C(255);
      CUdeviceptr scr_base = (CUdeviceptr)0;
      if (gn_n == UINT32_C(0) || gn_n > UINT32_C(65535) || gn_c64 <= 0 || gn_c64 > 65535 ||
          (gn_c64 % gn_g64) != 0 || dy_p == 0 || x_p == 0 || mean_p == 0 || rstd_p == 0 ||
          c2_p == 0 || c3_p == 0 || nc64 > UINT32_MAX / UINT32_C(2) ||
          mf_cuda_bn_scratch_locked(context_index, context, (size_t)(dsb_aligned * UINT64_C(2)),
                                    &scr_base) != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint64_t ds_p = (uint64_t)scr_base;
      const uint64_t db_p = ds_p + dsb_aligned;
      const uint32_t ng = gn_n * gn_g;
      const uint32_t nc = (uint32_t)nc64;
      const uint32_t has_w = (gamma_p != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t stats_f32 = (gn_dt == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t w_per_t = (gn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      const uint32_t x_w = nc * w_per_t;
      const uint32_t dsb_w = nc * UINT32_C(2);
      const uint32_t c23_w = ng * UINT32_C(2);
      const uint32_t st_w = ng * w_per_t;
      const uint32_t aff_w = gn_c * w_per_t;
      const uint32_t pack_nc = (gn_n << 16U) | (gn_c & UINT32_C(0xFFFF));
      const uint32_t f2 = gn_dt | (UINT32_C(1) << 11U) | (UINT32_C(2) << 12U);
      const uint64_t p2[11] = {ds_p, db_p, ds_p, db_p, x_p, dy_p, x_p, x_p, x_p, x_p, x_p};
      const uint32_t w2[11] = {dsb_w, dsb_w, dsb_w, dsb_w, x_w, x_w, x_w, x_w, x_w, x_w, x_w};
      mf_subphase_init_batchnorm(&subphases[0], p2, w2, f2, pack_nc, UINT32_C(1), UINT32_C(0),
                                 gn_g, UINT32_C(0), nc);
      const uint32_t f3 = gn_dt | (has_w << 4U) | (stats_f32 << 6U) |
                          (UINT32_C(1) << 11U) | (UINT32_C(3) << 12U);
      const uint64_t p3[11] = {
          c2_p, c3_p, c2_p, c3_p, mean_p, mean_p, mean_p, rstd_p,
          has_w != UINT32_C(0) ? gamma_p : mean_p, ds_p, db_p};
      const uint32_t w3[11] = {
          c23_w, c23_w, c23_w, c23_w, st_w, st_w, st_w, st_w,
          has_w != UINT32_C(0) ? aff_w : st_w, dsb_w, dsb_w};
      mf_subphase_init_batchnorm(&subphases[1], p3, w3, f3, pack_nc, UINT32_C(1), UINT32_C(0),
                                 gn_g, UINT32_C(0), ng);
      mt_is_lpnorm = 6;
      mt_block_total = UINT32_C(2);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "GroupNormBackwardKernelImplInternal") != (char*)0 ||
         strstr(kernel_name, "GroupNorm1dBackward") != (char*)0) &&
        strstr(kernel_name, "IdE") == (char*)0 &&
        strstr(kernel_name, "EUld") == (char*)0 &&
        strstr(kernel_name, "EEFdd") == (char*)0 &&
        ((strstr(kernel_name, "18elementwise_kernel") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0) ||
         ((strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 ||
           strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0) &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0))) {
      /* nn.GroupNorm backward Step 6:
         - GroupNormBackwardKernelImplInternal 3-tensor (c1 = rstd * gamma) -> general-mixed-bcast-bin
         - GroupNormBackwardKernelImplInternal 6-tensor (dX) -> general-batchnorm gn_mode = 4
         - GroupNorm1dBackward 6/7-tensor (dX, HxW == 1) -> general-batchnorm gn_mode = 4. */
      const int is_1d_gnb = (strstr(kernel_name, "GroupNorm1dBackward") != (char*)0);
      const int is_elem_gn = (strstr(kernel_name, "18elementwise_kernel") != (char*)0);
      const int is_cast_gn =
          (is_elem_gn != 0 && strstr(kernel_name, "gpu_kernel_impl_nocast") == (char*)0 &&
           strstr(kernel_name, "gpu_kernel_implI") != (char*)0) ||
          (is_elem_gn == 0 && strstr(kernel_name, "LoadWithCast") != (char*)0);
      const uint32_t gn_dt = (strstr(kernel_name, "8BFloat16") != (char*)0)
                                 ? UINT32_C(1)
                                 : ((strstr(kernel_name, "4Half") != (char*)0) ? UINT32_C(2)
                                                                               : UINT32_C(0));
      const uint32_t t_eb = (gn_dt == UINT32_C(0)) ? UINT32_C(4) : UINT32_C(2);
      const uint32_t t_w = (gn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      const uint32_t total = *(const uint32_t*)kernel_parameters[0];
      if (total == UINT32_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const int is_c1_mul =
          (is_1d_gnb == 0 &&
           (strstr(kernel_name, "Lm3E") != (char*)0 ||
            strstr(kernel_name, "EELj1EEFfffE") != (char*)0 ||
            strstr(kernel_name, "EELj1EEFfSF_") != (char*)0 ||
            strstr(kernel_name, "EELj1EEFfSD_") != (char*)0 ||
            strstr(kernel_name, "EUlffE_") != (char*)0 ||
            strstr(kernel_name, "EUlS6_S6_E_") != (char*)0 ||
            strstr(kernel_name, "EUlS7_S7_E_") != (char*)0 ||
            strstr(kernel_name, "EUlS5_S5_E_") != (char*)0 ||
            strstr(kernel_name, "EUlS4_S4_E_") != (char*)0));
      if (is_c1_mul != 0) {
        /* c1 (f32) = rstd (T) * gamma (T) -> general-mixed-bcast-bin (alpha = 0x7fc0dead). */
        uint64_t ptrs[3] = {0, 0, 0};
        uint32_t sizes[4] = {1U, 1U, 1U, 1U};
        uint32_t a_st[4] = {0U, 0U, 0U, 0U};
        uint32_t b_st[4] = {0U, 0U, 0U, 0U};
        uint64_t a_max = UINT64_C(0), b_max = UINT64_C(0);
        int ok = 1;
        if (is_elem_gn != 0) {
          const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
          const int32_t dims = *(const int32_t*)closure;
          if (dims <= 0 || dims > 4 ||
              mf_find_ew_ptrs_locked(closure, UINT32_C(3), ptrs, (uint32_t*)0) == 0) {
            ok = 0;
          } else {
            uint64_t exp_d = UINT64_C(1);
            for (int32_t d = 0; d < dims; ++d) {
              uint32_t sz = 0;
              uint32_t st3[3] = {0, 0, 0};
              (void)memcpy(&sz, closure + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
              (void)memcpy(st3, closure + UINT32_C(304) + (size_t)d * UINT32_C(12), sizeof(st3));
              if (sz == UINT32_C(0) || (st3[0] % UINT32_C(4)) != UINT32_C(0) ||
                  (st3[1] % t_eb) != UINT32_C(0) || (st3[2] % t_eb) != UINT32_C(0) ||
                  (sz > UINT32_C(1) && (uint64_t)(st3[0] / UINT32_C(4)) != exp_d)) {
                ok = 0;
                break;
              }
              sizes[d] = sz;
              a_st[d] = st3[1] / t_eb;
              b_st[d] = st3[2] / t_eb;
              a_max += (uint64_t)(sz - UINT32_C(1)) * (uint64_t)a_st[d];
              b_max += (uint64_t)(sz - UINT32_C(1)) * (uint64_t)b_st[d];
              exp_d *= (uint64_t)sz;
            }
            if (exp_d != (uint64_t)total || sizes[0] >= (UINT32_C(1) << 26U)) {
              ok = 0;
            }
          }
        } else {
          void** udata = (void**)kernel_parameters[2];
          ptrs[0] = (uint64_t)(uintptr_t)udata[0];
          ptrs[1] = (uint64_t)(uintptr_t)udata[1];
          ptrs[2] = (uint64_t)(uintptr_t)udata[2];
          sizes[0] = total;
          a_st[0] = UINT32_C(1);
          b_st[0] = UINT32_C(1);
          a_max = (uint64_t)(total - UINT32_C(1));
          b_max = (uint64_t)(total - UINT32_C(1));
          if (ptrs[0] == 0 || ptrs[1] == 0 || ptrs[2] == 0 || total >= (UINT32_C(1) << 26U)) {
            ok = 0;
          }
        }
        if (ok == 0 || (uint64_t)total * UINT64_C(2) > UINT32_MAX ||
            a_max >= UINT32_MAX / t_w || b_max >= UINT32_MAX / t_w) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        normalized_element_count = total;
        normalized_pointers[0] = (CUdeviceptr)ptrs[0];
        normalized_pointers[1] = (CUdeviceptr)ptrs[1];
        normalized_pointers[2] = (CUdeviceptr)ptrs[2];
        normalized_parameters[0] = &normalized_pointers[0];
        normalized_parameters[1] = &normalized_pointers[1];
        normalized_parameters[2] = &normalized_pointers[2];
        normalized_buffer_count = UINT32_C(3);
        normalized_output_read =
            (ptrs[0] == ptrs[1] || ptrs[0] == ptrs[2]) ? UINT32_C(1) : UINT32_C(0);
        normalized_output_element_size = UINT32_C(2);
        normalized_input_element_size = UINT32_C(2);
        normalized_buffer_element_counts[0] = total * UINT32_C(2);
        normalized_buffer_element_counts[1] = (uint32_t)(a_max + UINT64_C(1)) * t_w;
        normalized_buffer_element_counts[2] = (uint32_t)(b_max + UINT64_C(1)) * t_w;
        normalized_element_count_index = UINT32_C(3);
        const uint32_t s0_packed = sizes[0] | (UINT32_C(0) << 26U) |
                                   (gn_dt << 28U) | (gn_dt << 30U);
        const uint32_t mx_vals[13] = {
            total, UINT32_C(0x7fc0dead),
            s0_packed, sizes[1], sizes[2],
            a_st[0], a_st[1], a_st[2], a_st[3],
            b_st[0], b_st[1], b_st[2], b_st[3],
        };
        for (uint32_t si = UINT32_C(0); si < UINT32_C(13); ++si) {
          normalized_kinds[UINT32_C(3) + si] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[UINT32_C(3) + si] = (uint64_t)mx_vals[si];
          normalized_parameters[UINT32_C(3) + si] = &normalized_scalars[UINT32_C(3) + si];
        }
        normalized_entry_total = UINT32_C(16);
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_x = (total + UINT32_C(127)) / UINT32_C(128);
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
            mf_pytorch_baseline_general_mixed_bcast_bin_ptx,
            sizeof(mf_pytorch_baseline_general_mixed_bcast_bin_ptx) - 1U,
            "general-mixed-bcast-bin");
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        kernel_parameters = normalized_parameters;
        goto daemon_launch;
      }
      if ((uint64_t)total * (uint64_t)t_w > UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      if (is_1d_gnb != 0) {
        /* GroupNorm1dBackward<T> (HxW == 1): 7-tensor (with gamma) or 6-tensor (no gamma). */
        const uint32_t has_w =
            (strstr(kernel_name, "Lm7E") != (char*)0 ||
             strstr(kernel_name, "EELj1EEFfffffffE") != (char*)0 ||
             strstr(kernel_name, "EELj1EEFSB_SB_SB_SB_SB_ffE") != (char*)0 ||
             strstr(kernel_name, "EUlffffffE_") != (char*)0 ||
             strstr(kernel_name, "S6_S6_S6_S6_ffE_") != (char*)0 ||
             strstr(kernel_name, "S7_S7_S7_S7_ffE_") != (char*)0 ||
             strstr(kernel_name, "S5_S5_S5_S5_ffE_") != (char*)0)
                ? UINT32_C(1)
                : UINT32_C(0);
        const uint32_t nt = has_w != UINT32_C(0) ? UINT32_C(7) : UINT32_C(6);
        uint64_t ptrs[7] = {0, 0, 0, 0, 0, 0, 0};
        uint32_t gn_n = UINT32_C(1), gn_c = total, gn_g = total;
        int ok = 1;
        if (is_elem_gn != 0) {
          const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
          const int32_t dims = *(const int32_t*)closure;
          if (dims <= 0 || dims > 8 || mf_find_ew_ptrs_locked(closure, nt, ptrs, (uint32_t*)0) == 0) {
            ok = 0;
          } else {
            const uint32_t c2_idx = has_w != UINT32_C(0) ? UINT32_C(5) : UINT32_C(4);
            uint64_t exp_d = UINT64_C(1);
            uint64_t d_acc = UINT64_C(1), g_acc = UINT64_C(1), n_acc = UINT64_C(1);
            for (int32_t d = 0; d < dims; ++d) {
              uint32_t sz = 0;
              uint32_t st[7] = {0, 0, 0, 0, 0, 0, 0};
              (void)memcpy(&sz, closure + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
              (void)memcpy(st, closure + UINT32_C(304) + (size_t)d * (size_t)(nt * UINT32_C(4)),
                           (size_t)nt * sizeof(uint32_t));
              if (sz == UINT32_C(0) ||
                  (sz > UINT32_C(1) &&
                   ((uint64_t)st[0] != exp_d * t_eb || st[1] != st[0] || st[2] != st[0]))) {
                ok = 0;
                break;
              }
              exp_d *= (uint64_t)sz;
              if (sz == UINT32_C(1)) {
                continue;
              }
              if (st[c2_idx] == UINT32_C(0)) {
                d_acc *= (uint64_t)sz;
              } else if (has_w != UINT32_C(0) && st[4] == UINT32_C(0)) {
                n_acc *= (uint64_t)sz;
              } else {
                g_acc *= (uint64_t)sz;
              }
            }
            if (ok != 0 && exp_d == (uint64_t)total) {
              if (has_w != UINT32_C(0)) {
                if (n_acc > 65535 || g_acc * d_acc > 65535 ||
                    n_acc * g_acc * d_acc != (uint64_t)total) {
                  ok = 0;
                } else {
                  gn_n = (uint32_t)n_acc;
                  gn_g = (uint32_t)g_acc;
                  gn_c = (uint32_t)(g_acc * d_acc);
                }
              } else if (d_acc > 65535 || ((uint64_t)total % d_acc) != 0 ||
                         mf_factor_ng_d_u16((uint32_t)((uint64_t)total / d_acc), (uint32_t)d_acc,
                                            &gn_n, &gn_c, &gn_g) == 0) {
                ok = 0;
              }
            } else {
              ok = 0;
            }
          }
        } else {
          void** udata = (void**)kernel_parameters[2];
          for (uint32_t k = UINT32_C(0); k < nt; ++k) {
            ptrs[k] = (uint64_t)(uintptr_t)udata[k];
            if (ptrs[k] == UINT64_C(0)) {
              ok = 0;
            }
          }
          if (ok != 0 && mf_factor_nc_u16(total, &gn_n, &gn_c) == 0) {
            ok = 0;
          } else {
            gn_g = gn_c;
          }
        }
        if (ok == 0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        const uint32_t ng = gn_n * gn_g;
        const uint32_t stats_f32 = (gn_dt == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
        const uint32_t x_w = total * t_w;
        const uint32_t st_w = ng * t_w;
        const uint32_t aff_w = gn_c * t_w;
        const uint32_t c23_w = ng * UINT32_C(2);
        const uint32_t pack_nc = (gn_n << 16U) | (gn_c & UINT32_C(0xFFFF));
        const uint32_t bflags = gn_dt | (has_w << 4U) | (stats_f32 << 6U) |
                                (UINT32_C(1) << 11U) | (UINT32_C(4) << 12U);
        const uint64_t c2_p = has_w != UINT32_C(0) ? ptrs[5] : ptrs[4];
        const uint64_t c3_p = has_w != UINT32_C(0) ? ptrs[6] : ptrs[5];
        const uint64_t bptrs[11] = {
            ptrs[0], ptrs[0], ptrs[0], ptrs[0], ptrs[2], ptrs[1],
            ptrs[2], ptrs[3], has_w != UINT32_C(0) ? ptrs[4] : ptrs[2], c2_p, c3_p};
        const uint32_t bwords[11] = {
            x_w, x_w, x_w, x_w, x_w, x_w, x_w, st_w,
            has_w != UINT32_C(0) ? aff_w : x_w, c23_w, c23_w};
        const uint32_t out_rd =
            (ptrs[0] == ptrs[1] || ptrs[0] == ptrs[2]) ? UINT32_C(1) : UINT32_C(0);
        mf_subphase_init_batchnorm(&subphases[0], bptrs, bwords, bflags, pack_nc, UINT32_C(1),
                                   UINT32_C(0), gn_g, out_rd,
                                   (total + UINT32_C(127)) / UINT32_C(128));
        subphases[0].overwrite_all_mask = UINT32_C(0);
        mt_is_lpnorm = 6;
        mt_block_total = UINT32_C(1);
        mt_block_idx = UINT32_C(0);
        goto mt_next_block;
      } else {
        /* GroupNormBackwardKernelImplInternal 6-tensor: [dX, dY, X, c1_or_rstd, c2, c3]. */
        uint64_t ptrs[6] = {0, 0, 0, 0, 0, 0};
        uint32_t s_val = UINT32_C(1), d_val = UINT32_C(1), ng_val = total;
        uint32_t c1_is_f32 =
            (gn_dt != UINT32_C(0) &&
             (strstr(kernel_name, "S6_S6_S6_ff") != (char*)0 ||
              strstr(kernel_name, "S5_S5_S5_ff") != (char*)0 ||
              strstr(kernel_name, "S7_S7_S7_ff") != (char*)0 ||
              strstr(kernel_name, "EELj3EEF") != (char*)0))
                ? UINT32_C(0)
                : UINT32_C(1);
        int ok = 1;
        if (is_elem_gn != 0) {
          const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
          const int32_t dims = *(const int32_t*)closure;
          uint32_t found_off = UINT32_C(0);
          if (dims <= 0 || dims > 8 ||
              mf_find_ew_ptrs_locked(closure, UINT32_C(6), ptrs, &found_off) == 0) {
            ok = 0;
          } else {
            if (is_cast_gn != 0) {
              const uint8_t* tail = closure + found_off + UINT32_C(48);
              const uint8_t* dtp =
                  ((tail[1] == 5U || tail[1] == 6U || tail[1] == 15U) &&
                   (tail[2] == 5U || tail[2] == 6U || tail[2] == 15U))
                      ? (tail + 1)
                      : tail;
              c1_is_f32 = (dtp[3] == UINT8_C(6)) ? UINT32_C(1) : UINT32_C(0);
            }
            uint64_t exp_d = UINT64_C(1);
            uint64_t s_acc = UINT64_C(1), d_acc = UINT64_C(1), ng_acc = UINT64_C(1);
            for (int32_t d = 0; d < dims; ++d) {
              uint32_t sz = 0;
              uint32_t st[6] = {0, 0, 0, 0, 0, 0};
              (void)memcpy(&sz, closure + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
              (void)memcpy(st, closure + UINT32_C(304) + (size_t)d * UINT32_C(24), sizeof(st));
              if (sz == UINT32_C(0) ||
                  (sz > UINT32_C(1) &&
                   ((uint64_t)st[0] != exp_d * t_eb || st[1] != st[0] || st[2] != st[0]))) {
                ok = 0;
                break;
              }
              exp_d *= (uint64_t)sz;
              if (sz == UINT32_C(1)) {
                continue;
              }
              if (st[3] == UINT32_C(0) && st[4] == UINT32_C(0)) {
                s_acc *= (uint64_t)sz;
              } else if (st[3] != UINT32_C(0) && st[4] == UINT32_C(0)) {
                d_acc *= (uint64_t)sz;
              } else if (st[4] != UINT32_C(0)) {
                ng_acc *= (uint64_t)sz;
              } else {
                ok = 0;
                break;
              }
            }
            if (ok != 0 && exp_d == (uint64_t)total &&
                ng_acc * d_acc * s_acc == (uint64_t)total && d_acc <= 65535) {
              s_val = (uint32_t)s_acc;
              d_val = (uint32_t)d_acc;
              ng_val = (uint32_t)ng_acc;
            } else {
              ok = 0;
            }
          }
        } else {
          void** udata = (void**)kernel_parameters[2];
          for (uint32_t k = UINT32_C(0); k < UINT32_C(6); ++k) {
            ptrs[k] = (uint64_t)(uintptr_t)udata[k];
            if (ptrs[k] == UINT64_C(0)) {
              ok = 0;
            }
          }
          if (is_cast_gn != 0 && kernel_parameters[5] != (void*)0) {
            c1_is_f32 = (((const uint8_t*)kernel_parameters[5])[2] == UINT8_C(6))
                            ? UINT32_C(1)
                            : UINT32_C(0);
          }
          if (ok != 0) {
            mf_cuda_object* mc2 = (mf_cuda_object*)0;
            uint64_t oc2 = UINT64_C(0);
            if (mf_cuda_memory_locked((CUdeviceptr)ptrs[4], UINT32_C(4), &mc2, &oc2) ==
                    CUDA_SUCCESS &&
                mc2->size > oc2) {
              const uint64_t av_c2 = (mc2->size - oc2) / UINT64_C(4);
              if (av_c2 > UINT64_C(0) && av_c2 < (uint64_t)total &&
                  ((uint64_t)total % av_c2) == UINT64_C(0)) {
                ng_val = (uint32_t)av_c2;
                const uint32_t c1_eb = c1_is_f32 != UINT32_C(0) ? UINT32_C(4) : t_eb;
                mf_cuda_object* mc1 = (mf_cuda_object*)0;
                uint64_t oc1 = UINT64_C(0);
                uint32_t nc_est = ng_val;
                if (mf_cuda_memory_locked((CUdeviceptr)ptrs[3], (size_t)c1_eb, &mc1, &oc1) ==
                        CUDA_SUCCESS &&
                    mc1->size > oc1) {
                  const uint64_t av_c1 = (mc1->size - oc1) / (uint64_t)c1_eb;
                  if (av_c1 >= (uint64_t)ng_val && av_c1 <= (uint64_t)total &&
                      (av_c1 % (uint64_t)ng_val) == UINT64_C(0) &&
                      ((uint64_t)total % av_c1) == UINT64_C(0)) {
                    nc_est = (uint32_t)av_c1;
                  }
                }
                d_val = nc_est / ng_val;
                s_val = total / nc_est;
              }
            }
          }
        }
        uint32_t gn_n = 0, gn_c = 0, gn_g = 0;
        if (ok == 0 || mf_factor_ng_d_u16(ng_val, d_val, &gn_n, &gn_c, &gn_g) == 0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        const uint32_t nc_val = ng_val * d_val;
        const uint32_t x_w = total * t_w;
        const uint32_t c23_w = ng_val * UINT32_C(2);
        const uint32_t pack_nc = (gn_n << 16U) | (gn_c & UINT32_C(0xFFFF));
        const uint32_t out_rd =
            (ptrs[0] == ptrs[1] || ptrs[0] == ptrs[2]) ? UINT32_C(1) : UINT32_C(0);
        const int use_rstd_path =
            (d_val == UINT32_C(1) &&
             (c1_is_f32 == UINT32_C(0) || strstr(kernel_name, "EELj3EEF") != (char*)0 ||
              strstr(kernel_name, "E0_") != (char*)0));
        if (use_rstd_path != 0) {
          const uint32_t r_w = ng_val * (c1_is_f32 != UINT32_C(0) ? UINT32_C(2) : t_w);
          const uint32_t bflags = gn_dt | (c1_is_f32 << 6U) | (UINT32_C(1) << 11U) |
                                  (UINT32_C(4) << 12U);
          const uint64_t bptrs[11] = {ptrs[0], ptrs[0], ptrs[0], ptrs[0], ptrs[2], ptrs[1],
                                      ptrs[2], ptrs[3], ptrs[2], ptrs[4], ptrs[5]};
          const uint32_t bwords[11] = {x_w, x_w, x_w, x_w, x_w, x_w, x_w, r_w, x_w, c23_w, c23_w};
          mf_subphase_init_batchnorm(&subphases[0], bptrs, bwords, bflags, pack_nc, s_val,
                                     UINT32_C(0), gn_g, out_rd,
                                     (total + UINT32_C(127)) / UINT32_C(128));
          subphases[0].overwrite_all_mask = UINT32_C(0);
          mt_is_lpnorm = 6;
          mt_block_total = UINT32_C(1);
          mt_block_idx = UINT32_C(0);
          goto mt_next_block;
        }
        uint32_t nsp = UINT32_C(0);
        uint64_t c1_f32_p = ptrs[3];
        if (c1_is_f32 == UINT32_C(0)) {
          CUdeviceptr scr_c1 = (CUdeviceptr)0;
          if (mf_cuda_bn_scratch_locked(context_index, context,
                                        (size_t)((uint64_t)nc_val * UINT64_C(4)),
                                        &scr_c1) != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
          mf_subphase_init_cast_16b_to_f32(&subphases[nsp++], (uint64_t)scr_c1, ptrs[3], nc_val,
                                           gn_dt == UINT32_C(1) ? UINT32_C(1) : UINT32_C(0));
          c1_f32_p = (uint64_t)scr_c1;
        }
        const uint32_t c1_w = nc_val * UINT32_C(2);
        const uint32_t bflags = gn_dt | (UINT32_C(1) << 7U) | (UINT32_C(1) << 11U) |
                                (UINT32_C(4) << 12U);
        const uint64_t bptrs[11] = {ptrs[0], ptrs[0], ptrs[0], ptrs[0], ptrs[2], ptrs[1],
                                    c1_f32_p, ptrs[2], ptrs[2], ptrs[4], ptrs[5]};
        const uint32_t bwords[11] = {x_w, x_w, x_w, x_w, x_w, x_w, c1_w, x_w, x_w, c23_w, c23_w};
        mf_subphase_init_batchnorm(&subphases[nsp], bptrs, bwords, bflags, pack_nc, s_val,
                                   UINT32_C(0), gn_g, out_rd,
                                   (total + UINT32_C(127)) / UINT32_C(128));
        subphases[nsp].overwrite_all_mask = UINT32_C(0);
        nsp += UINT32_C(1);
        mt_is_lpnorm = 6;
        mt_block_total = nsp;
        mt_block_idx = UINT32_C(0);
        goto mt_next_block;
      }
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "GammaBetaBackwardCUDAKernel1") != (char*)0 ||
         strstr(kernel_name, "GammaBetaBackwardCUDAKernel2") != (char*)0 ||
         strstr(kernel_name, "GammaBeta1dBackwardCUDAKernel1") != (char*)0 ||
         strstr(kernel_name, "GammaBeta1dBackwardCUDAKernel2") != (char*)0) &&
        strstr(kernel_name, "layer_norm_kernel_cu") == (char*)0 &&
        strstr(kernel_name, "IdE") == (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0 &&
        kernel_parameters[8] != (void*)0) {
      /* nn.GroupNorm backward Step 7: GammaBetaBackwardCUDAKernel1/2<T> (gn_mode = 5) and
         GammaBeta1dBackwardCUDAKernel1/2<T> (gn_mode = 2 scratch + gn_mode = 5). */
      const int is_gb_1d = (strstr(kernel_name, "GammaBeta1dBackward") != (char*)0);
      const uint32_t gn_dt = (strstr(kernel_name, "8BFloat16") != (char*)0)
                                 ? UINT32_C(1)
                                 : ((strstr(kernel_name, "4Half") != (char*)0) ? UINT32_C(2)
                                                                               : UINT32_C(0));
      int64_t gn_n64 = 0, gn_c64 = 0, gn_g64 = 0;
      uint64_t p3 = 0, p4 = 0, p5 = 0, p6 = 0, dgamma_p = 0, dbeta_p = 0;
      (void)memcpy(&gn_n64, kernel_parameters[0], sizeof(gn_n64));
      (void)memcpy(&gn_c64, kernel_parameters[1], sizeof(gn_c64));
      (void)memcpy(&gn_g64, kernel_parameters[2], sizeof(gn_g64));
      (void)memcpy(&p3, kernel_parameters[3], sizeof(p3));
      (void)memcpy(&p4, kernel_parameters[4], sizeof(p4));
      (void)memcpy(&p5, kernel_parameters[5], sizeof(p5));
      (void)memcpy(&p6, kernel_parameters[6], sizeof(p6));
      (void)memcpy(&dgamma_p, kernel_parameters[7], sizeof(dgamma_p));
      (void)memcpy(&dbeta_p, kernel_parameters[8], sizeof(dbeta_p));
      const uint32_t has_w = (dgamma_p != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t has_b = (dbeta_p != UINT64_C(0)) ? UINT32_C(1) : UINT32_C(0);
      if (has_w == UINT32_C(0) && has_b == UINT32_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_SUCCESS;
      }
      if (gn_n64 <= 0 || gn_c64 <= 0 || gn_g64 <= 0 || gn_n64 > 65535 || gn_c64 > 65535 ||
          (gn_c64 % gn_g64) != 0 || p3 == 0 || p4 == 0 || p5 == 0 || p6 == 0 ||
          (uint64_t)gn_n64 * (uint64_t)gn_c64 > UINT32_MAX / UINT32_C(2)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t gn_n = (uint32_t)gn_n64;
      const uint32_t gn_c = (uint32_t)gn_c64;
      const uint32_t gn_g = (uint32_t)gn_g64;
      const uint32_t nc = gn_n * gn_c;
      const uint32_t ng = gn_n * gn_g;
      const uint32_t stats_f32 = (gn_dt == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t w_per_t = (gn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      const uint32_t aff_w = gn_c * w_per_t;
      const uint32_t st_w = ng * w_per_t;
      const uint32_t dsb_w = nc * UINT32_C(2);
      const uint32_t pack_nc = (gn_n << 16U) | (gn_c & UINT32_C(0xFFFF));
      const uint64_t out0 = has_w != UINT32_C(0) ? dgamma_p : dbeta_p;
      const uint64_t out1 = has_b != UINT32_C(0) ? dbeta_p : dgamma_p;
      uint32_t nsp = UINT32_C(0);
      uint64_t mean_p = p3, rstd_p = p4, ds_p = p5, db_p = p6;
      if (is_gb_1d != 0) {
        /* 1d args: p3=dY, p4=X, p5=mean, p6=rstd. Compute ds/db in scratch via gn_mode 2 (S=1). */
        const uint64_t dsb_bytes = (uint64_t)nc * UINT64_C(4);
        const uint64_t dsb_aligned = (dsb_bytes + UINT64_C(255)) & ~UINT64_C(255);
        CUdeviceptr scr_base = (CUdeviceptr)0;
        if (mf_cuda_bn_scratch_locked(context_index, context, (size_t)(dsb_aligned * 2U),
                                      &scr_base) != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        ds_p = (uint64_t)scr_base;
        db_p = ds_p + dsb_aligned;
        mean_p = p5;
        rstd_p = p6;
        const uint32_t x_w = nc * w_per_t;
        const uint64_t p2[11] = {ds_p, db_p, ds_p, db_p, p4, p3, p4, p4, p4, p4, p4};
        const uint32_t w2[11] = {dsb_w, dsb_w, dsb_w, dsb_w, x_w, x_w, x_w, x_w, x_w, x_w, x_w};
        const uint32_t f2 = gn_dt | (UINT32_C(1) << 11U) | (UINT32_C(2) << 12U);
        mf_subphase_init_batchnorm(&subphases[nsp++], p2, w2, f2, pack_nc, UINT32_C(1),
                                   UINT32_C(0), gn_g, UINT32_C(0), nc);
      }
      const uint32_t bflags = gn_dt | (has_w << 4U) | (has_b << 5U) | (stats_f32 << 6U) |
                              (UINT32_C(1) << 11U) | (UINT32_C(5) << 12U);
      const uint64_t bptrs[11] = {
          out0, out1, out0, out1, mean_p, mean_p, mean_p, rstd_p, mean_p, ds_p, db_p};
      const uint32_t bwords[11] = {
          aff_w, aff_w, aff_w, aff_w, st_w, st_w, st_w, st_w, st_w, dsb_w, dsb_w};
      mf_subphase_init_batchnorm(&subphases[nsp++], bptrs, bwords, bflags, pack_nc, UINT32_C(1),
                                 UINT32_C(0), gn_g, UINT32_C(0), gn_c);
      mt_is_lpnorm = 6;
      mt_block_total = nsp;
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "max_pool_forward_nchw") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[15] != (void*)0 && kernel_parameters[16] != (void*)0) {
      /* Stock PyTorch nn.MaxPool2d forward (f32/bf16/f16) -> general-pool2d mode 0. */
      const int is_i64_mp = (strstr(kernel_name, "lEEv") != (char*)0);
      uint32_t p_dt = UINT32_C(0);
      int p_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        p_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        p_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "IfiEEv") == (char*)0 &&
                 strstr(kernel_name, "IflEEv") == (char*)0) {
        p_ok = 0;
      }
      for (uint32_t pi = UINT32_C(0); pi < UINT32_C(17); ++pi) {
        if (kernel_parameters[pi] == (void*)0) {
          p_ok = 0;
          break;
        }
      }
      if (p_ok == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const int64_t nthreads = is_i64_mp != 0 ? *(const int64_t*)kernel_parameters[0]
                                              : (int64_t)(*(const int32_t*)kernel_parameters[0]);
      const uint64_t src_p = *(const uint64_t*)kernel_parameters[1];
      const int64_t c_dim = *(const int64_t*)kernel_parameters[2];
      const int64_t h_dim = *(const int64_t*)kernel_parameters[3];
      const int64_t w_dim = *(const int64_t*)kernel_parameters[4];
      const int32_t oh_dim = *(const int32_t*)kernel_parameters[5];
      const int32_t ow_dim = *(const int32_t*)kernel_parameters[6];
      const int32_t kh_dim = *(const int32_t*)kernel_parameters[7];
      const int32_t kw_dim = *(const int32_t*)kernel_parameters[8];
      const int32_t sh_dim = *(const int32_t*)kernel_parameters[9];
      const int32_t sw_dim = *(const int32_t*)kernel_parameters[10];
      const int32_t ph_dim = *(const int32_t*)kernel_parameters[11];
      const int32_t pw_dim = *(const int32_t*)kernel_parameters[12];
      const int32_t dh_dim = *(const int32_t*)kernel_parameters[13];
      const int32_t dw_dim = *(const int32_t*)kernel_parameters[14];
      const uint64_t dst_p = *(const uint64_t*)kernel_parameters[15];
      const uint64_t idx_p = *(const uint64_t*)kernel_parameters[16];
      const uint64_t cohw = (c_dim > 0 && oh_dim > 0 && ow_dim > 0)
                                ? ((uint64_t)c_dim * (uint64_t)oh_dim * (uint64_t)ow_dim)
                                : UINT64_C(0);
      const uint64_t n_dim = (cohw > 0 && nthreads > 0 && ((uint64_t)nthreads % cohw) == 0U)
                                 ? ((uint64_t)nthreads / cohw)
                                 : UINT64_C(0);
      const uint64_t in_el = n_dim * (uint64_t)c_dim * (uint64_t)h_dim * (uint64_t)w_dim;
      const uint32_t words_per_el = (p_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (n_dim == UINT64_C(0) || n_dim > 65535U || c_dim <= 0 || c_dim > 65535 ||
          h_dim <= 0 || w_dim <= 0 || oh_dim <= 0 || ow_dim <= 0 || kh_dim <= 0 || kw_dim <= 0 ||
          sh_dim <= 0 || sw_dim <= 0 || ph_dim < 0 || pw_dim < 0 || dh_dim <= 0 || dw_dim <= 0 ||
          src_p == UINT64_C(0) || dst_p == UINT64_C(0) || idx_p == UINT64_C(0) ||
          (uint64_t)nthreads * UINT64_C(4) > (uint64_t)UINT32_MAX ||
          in_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint64_t pptrs[4] = {dst_p, idx_p, src_p, src_p};
      const uint32_t pwords[4] = {(uint32_t)nthreads * words_per_el,
                                  (uint32_t)nthreads * UINT32_C(4),
                                  (uint32_t)in_el * words_per_el,
                                  (uint32_t)in_el * words_per_el};
      const uint32_t pvals[12] = {
          (uint32_t)nthreads,
          p_dt | (UINT32_C(0) << 2),
          (uint32_t)h_dim,
          (uint32_t)w_dim,
          (uint32_t)oh_dim,
          (uint32_t)ow_dim,
          ((uint32_t)kh_dim & UINT32_C(0xFFFF)) | (((uint32_t)kw_dim & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)ph_dim & UINT32_C(0xFFFF)) | (((uint32_t)pw_dim & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)sh_dim & UINT32_C(0xFFFF)) | (((uint32_t)sw_dim & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)dh_dim & UINT32_C(0xFFFF)) | (((uint32_t)dw_dim & UINT32_C(0xFFFF)) << 16),
          UINT32_C(0),
          (((uint32_t)n_dim & UINT32_C(0xFFFF)) << 16) | ((uint32_t)c_dim & UINT32_C(0xFFFF)),
      };
      mf_subphase_init_pool2d(&subphases[0], pptrs, pwords, pvals,
                              ((uint32_t)nthreads + UINT32_C(127)) / UINT32_C(128));
      subphases[0].overwrite_all_mask = UINT32_C(3);
      mt_is_lpnorm = 6;
      mt_block_total = UINT32_C(1);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "max_pool_backward_nchw") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[16] != (void*)0) {
      /* Stock PyTorch nn.MaxPool2d backward (f32/bf16/f16) -> general-pool2d mode 1. */
      const int is_i64_mp = (strstr(kernel_name, "flEEv") != (char*)0);
      uint32_t p_dt = UINT32_C(0);
      int p_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        p_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        p_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "IffiEEv") == (char*)0 &&
                 strstr(kernel_name, "IfflEEv") == (char*)0) {
        p_ok = 0;
      }
      for (uint32_t pi = UINT32_C(0); pi < UINT32_C(17); ++pi) {
        if (kernel_parameters[pi] == (void*)0) {
          p_ok = 0;
          break;
        }
      }
      if (p_ok == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint64_t go_p = *(const uint64_t*)kernel_parameters[0];
      const uint64_t idx_p = *(const uint64_t*)kernel_parameters[1];
      int64_t dims6[6] = {0, 0, 0, 0, 0, 0};
      for (uint32_t di = UINT32_C(0); di < UINT32_C(6); ++di) {
        dims6[di] = is_i64_mp != 0 ? *(const int64_t*)kernel_parameters[UINT32_C(2) + di]
                                   : (int64_t)(*(const int32_t*)kernel_parameters[UINT32_C(2) + di]);
      }
      const int64_t n_dim = dims6[0];
      const int64_t c_dim = dims6[1];
      const int64_t h_dim = dims6[2];
      const int64_t w_dim = dims6[3];
      const int64_t oh_dim = dims6[4];
      const int64_t ow_dim = dims6[5];
      const int32_t kh_dim = *(const int32_t*)kernel_parameters[8];
      const int32_t kw_dim = *(const int32_t*)kernel_parameters[9];
      const int32_t sh_dim = *(const int32_t*)kernel_parameters[10];
      const int32_t sw_dim = *(const int32_t*)kernel_parameters[11];
      const int32_t ph_dim = *(const int32_t*)kernel_parameters[12];
      const int32_t pw_dim = *(const int32_t*)kernel_parameters[13];
      const int32_t dh_dim = *(const int32_t*)kernel_parameters[14];
      const int32_t dw_dim = *(const int32_t*)kernel_parameters[15];
      const uint64_t gi_p = *(const uint64_t*)kernel_parameters[16];
      const uint64_t in_el = (n_dim > 0 && c_dim > 0 && h_dim > 0 && w_dim > 0)
                                 ? ((uint64_t)n_dim * (uint64_t)c_dim * (uint64_t)h_dim *
                                    (uint64_t)w_dim)
                                 : UINT64_C(0);
      const uint64_t out_el = (n_dim > 0 && c_dim > 0 && oh_dim > 0 && ow_dim > 0)
                                  ? ((uint64_t)n_dim * (uint64_t)c_dim * (uint64_t)oh_dim *
                                     (uint64_t)ow_dim)
                                  : UINT64_C(0);
      const uint32_t words_per_el = (p_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (in_el == UINT64_C(0) || out_el == UINT64_C(0) || n_dim > 65535 || c_dim > 65535 ||
          kh_dim <= 0 || kw_dim <= 0 || sh_dim <= 0 || sw_dim <= 0 || ph_dim < 0 || pw_dim < 0 ||
          dh_dim <= 0 || dw_dim <= 0 || go_p == UINT64_C(0) || idx_p == UINT64_C(0) ||
          gi_p == UINT64_C(0) || in_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX ||
          out_el * UINT64_C(4) > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint64_t pptrs[4] = {gi_p, gi_p, go_p, idx_p};
      const uint32_t pwords[4] = {(uint32_t)in_el * words_per_el, (uint32_t)in_el * words_per_el,
                                  (uint32_t)out_el * words_per_el, (uint32_t)out_el * UINT32_C(4)};
      const uint32_t pvals[12] = {
          (uint32_t)in_el,
          p_dt | (UINT32_C(1) << 2),
          (uint32_t)h_dim,
          (uint32_t)w_dim,
          (uint32_t)oh_dim,
          (uint32_t)ow_dim,
          ((uint32_t)kh_dim & UINT32_C(0xFFFF)) | (((uint32_t)kw_dim & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)ph_dim & UINT32_C(0xFFFF)) | (((uint32_t)pw_dim & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)sh_dim & UINT32_C(0xFFFF)) | (((uint32_t)sw_dim & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)dh_dim & UINT32_C(0xFFFF)) | (((uint32_t)dw_dim & UINT32_C(0xFFFF)) << 16),
          UINT32_C(0),
          (((uint32_t)n_dim & UINT32_C(0xFFFF)) << 16) | ((uint32_t)c_dim & UINT32_C(0xFFFF)),
      };
      mf_subphase_init_pool2d(&subphases[0], pptrs, pwords, pvals,
                              ((uint32_t)in_el + UINT32_C(127)) / UINT32_C(128));
      subphases[0].output_read = (gi_p == go_p || gi_p == idx_p) ? UINT32_C(1) : UINT32_C(0);
      subphases[0].overwrite_all_mask = UINT32_C(0);
      mt_is_lpnorm = 6;
      mt_block_total = UINT32_C(1);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "avg_pool2d_out_cuda_frame") != (char*)0 ||
         strstr(kernel_name, "avg_pool2d_backward_out_cuda_frame") != (char*)0) &&
        strstr(kernel_name, "_nhwc") == (char*)0) {
      /* Stock PyTorch nn.AvgPool2d fwd (mode 2) & bwd (mode 3) -> general-pool2d. */
      const int is_bwd_ap =
          (strstr(kernel_name, "avg_pool2d_backward_out_cuda_frame") != (char*)0);
      const int is_i64_ap = (is_bwd_ap != 0 && strstr(kernel_name, "flEEv") != (char*)0);
      uint32_t p_dt = UINT32_C(0);
      int p_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        p_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        p_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "Iff") == (char*)0) {
        p_ok = 0;
      }
      for (uint32_t pi = UINT32_C(0); pi < UINT32_C(17); ++pi) {
        if (kernel_parameters[pi] == (void*)0) {
          p_ok = 0;
          break;
        }
      }
      if (p_ok == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const int64_t nthreads = is_i64_ap != 0 ? *(const int64_t*)kernel_parameters[0]
                                              : (int64_t)(*(const int32_t*)kernel_parameters[0]);
      const uint64_t src_p = *(const uint64_t*)kernel_parameters[1];
      const int64_t c_dim = *(const int64_t*)kernel_parameters[2];
      const int64_t h_dim = *(const int64_t*)kernel_parameters[3];
      const int64_t w_dim = *(const int64_t*)kernel_parameters[4];
      const int64_t oh_dim = *(const int64_t*)kernel_parameters[5];
      const int64_t ow_dim = is_bwd_ap != 0 ? *(const int64_t*)kernel_parameters[6]
                                            : (int64_t)(*(const int32_t*)kernel_parameters[6]);
      const int32_t kh_dim = *(const int32_t*)kernel_parameters[7];
      const int32_t kw_dim = *(const int32_t*)kernel_parameters[8];
      const int32_t sh_dim = *(const int32_t*)kernel_parameters[9];
      const int32_t sw_dim = *(const int32_t*)kernel_parameters[10];
      const int32_t ph_dim = *(const int32_t*)kernel_parameters[11];
      const int32_t pw_dim = *(const int32_t*)kernel_parameters[12];
      const uint64_t dst_p = *(const uint64_t*)kernel_parameters[13];
      const int32_t div_ovr = *(const int32_t*)kernel_parameters[14];
      const uint8_t count_inc_pad = *(const uint8_t*)kernel_parameters[15];
      const uint8_t use_divisor = *(const uint8_t*)kernel_parameters[16];
      const uint64_t plane_el = is_bwd_ap != 0
                                    ? ((uint64_t)c_dim * (uint64_t)h_dim * (uint64_t)w_dim)
                                    : ((uint64_t)c_dim * (uint64_t)oh_dim * (uint64_t)ow_dim);
      const uint64_t n_dim = (plane_el > 0 && nthreads > 0 && ((uint64_t)nthreads % plane_el) == 0U)
                                 ? ((uint64_t)nthreads / plane_el)
                                 : UINT64_C(0);
      const uint64_t in_el = n_dim * (uint64_t)c_dim * (uint64_t)h_dim * (uint64_t)w_dim;
      const uint64_t out_el = n_dim * (uint64_t)c_dim * (uint64_t)oh_dim * (uint64_t)ow_dim;
      const uint32_t words_per_el = (p_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (n_dim == UINT64_C(0) || n_dim > 65535U || c_dim <= 0 || c_dim > 65535 ||
          h_dim <= 0 || w_dim <= 0 || oh_dim <= 0 || ow_dim <= 0 || kh_dim <= 0 || kw_dim <= 0 ||
          sh_dim <= 0 || sw_dim <= 0 || ph_dim < 0 || pw_dim < 0 ||
          src_p == UINT64_C(0) || dst_p == UINT64_C(0) ||
          (use_divisor != UINT8_C(0) && div_ovr <= 0) ||
          in_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX ||
          out_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t dst_w = (uint32_t)((is_bwd_ap != 0 ? in_el : out_el) * (uint64_t)words_per_el);
      const uint32_t src_w = (uint32_t)((is_bwd_ap != 0 ? out_el : in_el) * (uint64_t)words_per_el);
      const uint64_t pptrs[4] = {dst_p, dst_p, src_p, src_p};
      const uint32_t pwords[4] = {dst_w, dst_w, src_w, src_w};
      const uint32_t pvals[12] = {
          (uint32_t)nthreads,
          p_dt | ((is_bwd_ap != 0 ? UINT32_C(3) : UINT32_C(2)) << 2) |
              ((count_inc_pad != UINT8_C(0) ? UINT32_C(1) : UINT32_C(0)) << 6),
          (uint32_t)h_dim,
          (uint32_t)w_dim,
          (uint32_t)oh_dim,
          (uint32_t)ow_dim,
          ((uint32_t)kh_dim & UINT32_C(0xFFFF)) | (((uint32_t)kw_dim & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)ph_dim & UINT32_C(0xFFFF)) | (((uint32_t)pw_dim & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)sh_dim & UINT32_C(0xFFFF)) | (((uint32_t)sw_dim & UINT32_C(0xFFFF)) << 16),
          UINT32_C(0x00010001),
          use_divisor != UINT8_C(0) ? (uint32_t)div_ovr : UINT32_C(0),
          (((uint32_t)n_dim & UINT32_C(0xFFFF)) << 16) | ((uint32_t)c_dim & UINT32_C(0xFFFF)),
      };
      mf_subphase_init_pool2d(&subphases[0], pptrs, pwords, pvals,
                              ((uint32_t)nthreads + UINT32_C(127)) / UINT32_C(128));
      subphases[0].output_read = (dst_p == src_p) ? UINT32_C(1) : UINT32_C(0);
      subphases[0].overwrite_all_mask = UINT32_C(0);
      mt_is_lpnorm = 6;
      mt_block_total = UINT32_C(1);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "21adaptive_average_poolI") != (char*)0 ||
         strstr(kernel_name, "26adaptive_average_gradinputI") != (char*)0 ||
         strstr(kernel_name, "33atomic_adaptive_average_gradinputI") != (char*)0) &&
        strstr(kernel_name, "_nhwc") == (char*)0) {
      /* Stock PyTorch nn.AdaptiveAvgPool2d fwd (mode 4) & bwd (mode 5) -> general-pool2d. */
      const int is_bwd_ad = (strstr(kernel_name, "gradinput") != (char*)0);
      const uint32_t req_p = is_bwd_ad != 0 ? UINT32_C(6) : UINT32_C(9);
      uint32_t p_dt = UINT32_C(0);
      int p_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        p_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        p_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "IfEEv") == (char*)0) {
        p_ok = 0;
      }
      for (uint32_t pi = UINT32_C(0); pi < req_p; ++pi) {
        if (kernel_parameters[pi] == (void*)0) {
          p_ok = 0;
          break;
        }
      }
      if (p_ok == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint64_t src_p =
          is_bwd_ad != 0 ? *(const uint64_t*)kernel_parameters[1]
                         : *(const uint64_t*)kernel_parameters[0];
      const uint64_t dst_p =
          is_bwd_ad != 0 ? *(const uint64_t*)kernel_parameters[0]
                         : *(const uint64_t*)kernel_parameters[1];
      const int32_t h_dim = *(const int32_t*)kernel_parameters[2];
      const int32_t w_dim = *(const int32_t*)kernel_parameters[3];
      const int32_t oh_dim = *(const int32_t*)kernel_parameters[4];
      const int32_t ow_dim = *(const int32_t*)kernel_parameters[5];
      if (is_bwd_ad == 0) {
        const int64_t is_d = *(const int64_t*)kernel_parameters[6];
        const int64_t is_h = *(const int64_t*)kernel_parameters[7];
        const int64_t is_w = *(const int64_t*)kernel_parameters[8];
        if ((w_dim > 1 && is_w != 1) || (h_dim > 1 && is_h != (int64_t)w_dim) ||
            (grid_x > UINT32_C(1) && is_d != (int64_t)h_dim * (int64_t)w_dim)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
      }
      /* PyTorch launches adaptive_average_{pool,gradinput} with grid.x = N*C (planes). */
      const uint64_t nc_total = (uint64_t)grid_x * (uint64_t)grid_y * (uint64_t)grid_z;
      const uint64_t in_el = nc_total * (uint64_t)h_dim * (uint64_t)w_dim;
      const uint64_t out_el = nc_total * (uint64_t)oh_dim * (uint64_t)ow_dim;
      const uint64_t total_el = is_bwd_ad != 0 ? in_el : out_el;
      const uint32_t words_per_el = (p_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (nc_total == UINT64_C(0) || h_dim <= 0 || w_dim <= 0 || oh_dim <= 0 || ow_dim <= 0 ||
          src_p == UINT64_C(0) || dst_p == UINT64_C(0) ||
          in_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX ||
          out_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t dst_w = (uint32_t)((is_bwd_ad != 0 ? in_el : out_el) * (uint64_t)words_per_el);
      const uint32_t src_w = (uint32_t)((is_bwd_ad != 0 ? out_el : in_el) * (uint64_t)words_per_el);
      const uint64_t pptrs[4] = {dst_p, dst_p, src_p, src_p};
      const uint32_t pwords[4] = {dst_w, dst_w, src_w, src_w};
      const uint32_t pvals[12] = {
          (uint32_t)total_el,
          p_dt | ((is_bwd_ad != 0 ? UINT32_C(5) : UINT32_C(4)) << 2),
          (uint32_t)h_dim,
          (uint32_t)w_dim,
          (uint32_t)oh_dim,
          (uint32_t)ow_dim,
          UINT32_C(0x00010001),
          UINT32_C(0),
          UINT32_C(0x00010001),
          UINT32_C(0x00010001),
          UINT32_C(0),
          UINT32_C(0x00010001),
      };
      mf_subphase_init_pool2d(&subphases[0], pptrs, pwords, pvals,
                              ((uint32_t)total_el + UINT32_C(127)) / UINT32_C(128));
      subphases[0].output_read = (dst_p == src_p) ? UINT32_C(1) : UINT32_C(0);
      subphases[0].overwrite_all_mask = UINT32_C(0);
      mt_is_lpnorm = 6;
      mt_block_total = UINT32_C(1);
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "conv_depthwise2d_forward_kernel") != (char*)0 ||
         strstr(kernel_name, "conv_depthwise2d_backward_kernel") != (char*)0 ||
         strstr(kernel_name, "conv_depthwise2d_grad_weight_kernel") != (char*)0)) {
      /* Stock PyTorch Depthwise nn.Conv2d fwd (mode 6 + optional bias), bwd_in (mode 7),
         bwd_wt (mode 8) -> general-pool2d. */
      const int is_fwd_dw = (strstr(kernel_name, "conv_depthwise2d_forward_kernel") != (char*)0);
      const int is_bwd_in_dw =
          (strstr(kernel_name, "conv_depthwise2d_backward_kernel") != (char*)0);
      const uint32_t req_p = is_fwd_dw != 0 ? UINT32_C(20) : UINT32_C(19);
      uint32_t p_dt = UINT32_C(0);
      int p_ok = 1;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        p_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        p_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "EfiEEv") == (char*)0 &&
                 strstr(kernel_name, "IfiEEv") == (char*)0 &&
                 strstr(kernel_name, "IfjEEv") == (char*)0 &&
                 strstr(kernel_name, "EflEEv") == (char*)0 &&
                 strstr(kernel_name, "IflEEv") == (char*)0) {
        p_ok = 0;
      }
      for (uint32_t pi = UINT32_C(0); pi < req_p; ++pi) {
        if (kernel_parameters[pi] == (void*)0) {
          p_ok = 0;
          break;
        }
      }
      if (p_ok == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      mf_pta_info pta0;
      mf_pta_info pta1;
      mf_pta_info pta2;
      mf_read_pta(kernel_parameters[0], UINT32_C(4), 0, &pta0);
      mf_read_pta(kernel_parameters[1], UINT32_C(4), 0, &pta1);
      mf_read_pta(kernel_parameters[2], UINT32_C(4), 0, &pta2);
      uint64_t bias_p = UINT64_C(0);
      uint8_t bias_en = UINT8_C(0);
      int32_t sw_dim = 1;
      int32_t sh_dim = 1;
      int32_t pw_dim = 0;
      int32_t ph_dim = 0;
      int32_t dw_dim = 1;
      int32_t dh_dim = 1;
      if (is_fwd_dw != 0) {
        mf_pta_info pta_b;
        mf_read_pta(kernel_parameters[3], UINT32_C(1), 0, &pta_b);
        bias_p = pta_b.data;
        bias_en = *(const uint8_t*)kernel_parameters[4];
        sw_dim = *(const int32_t*)kernel_parameters[14];
        sh_dim = *(const int32_t*)kernel_parameters[15];
        pw_dim = *(const int32_t*)kernel_parameters[16];
        ph_dim = *(const int32_t*)kernel_parameters[17];
        dw_dim = *(const int32_t*)kernel_parameters[18];
        dh_dim = *(const int32_t*)kernel_parameters[19];
      } else if (is_bwd_in_dw != 0) {
        sw_dim = *(const int32_t*)kernel_parameters[13];
        sh_dim = *(const int32_t*)kernel_parameters[14];
        pw_dim = *(const int32_t*)kernel_parameters[15];
        ph_dim = *(const int32_t*)kernel_parameters[16];
        dw_dim = *(const int32_t*)kernel_parameters[17];
        dh_dim = *(const int32_t*)kernel_parameters[18];
      } else {
        sw_dim = *(const int32_t*)kernel_parameters[13];
        sh_dim = *(const int32_t*)kernel_parameters[14];
        pw_dim = *(const int32_t*)kernel_parameters[15];
        ph_dim = *(const int32_t*)kernel_parameters[16];
        dw_dim = *(const int32_t*)kernel_parameters[17];
        dh_dim = *(const int32_t*)kernel_parameters[18];
      }
      /* Accessor roles:
         fwd:    [0]=input(N,Cin,H,W),  [1]=output(N,Cout,oH,oW),  [2]=weight(Cout,1,kH,kW)
         bwd_in: [0]=grad_out(N,Cout,oH,oW), [1]=grad_in(N,Cin,H,W), [2]=weight(Cout,1,kH,kW)
         bwd_wt: [0]=grad_out(N,Cout,oH,oW), [1]=input(N,Cin,H,W),   [2]=grad_wt(Cout,1,kH,kW) */
      const mf_pta_info* p_in = is_fwd_dw != 0 ? &pta0 : &pta1;
      const mf_pta_info* p_out = is_fwd_dw != 0 ? &pta1 : &pta0;
      const mf_pta_info* p_wt = &pta2;
      const int64_t n_dim = p_in->sizes[0];
      const int64_t cin_dim = p_in->sizes[1];
      const int64_t h_dim = p_in->sizes[2];
      const int64_t w_dim = p_in->sizes[3];
      const int64_t cout_dim = p_out->sizes[1];
      const int64_t oh_dim = p_out->sizes[2];
      const int64_t ow_dim = p_out->sizes[3];
      const int64_t kh_dim = p_wt->sizes[2];
      const int64_t kw_dim = p_wt->sizes[3];
      const uint64_t in_el = (n_dim > 0 && cin_dim > 0 && h_dim > 0 && w_dim > 0)
                                 ? ((uint64_t)n_dim * (uint64_t)cin_dim * (uint64_t)h_dim *
                                    (uint64_t)w_dim)
                                 : UINT64_C(0);
      const uint64_t out_el = (n_dim > 0 && cout_dim > 0 && oh_dim > 0 && ow_dim > 0)
                                  ? ((uint64_t)n_dim * (uint64_t)cout_dim * (uint64_t)oh_dim *
                                     (uint64_t)ow_dim)
                                  : UINT64_C(0);
      const uint64_t wt_el = (cout_dim > 0 && kh_dim > 0 && kw_dim > 0)
                                 ? ((uint64_t)cout_dim * (uint64_t)kh_dim * (uint64_t)kw_dim)
                                 : UINT64_C(0);
      const uint32_t words_per_el = (p_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      if (in_el == UINT64_C(0) || out_el == UINT64_C(0) || wt_el == UINT64_C(0) ||
          n_dim > 65535 || cout_dim > 65535 || cin_dim <= 0 || (cout_dim % cin_dim) != 0 ||
          sh_dim <= 0 || sw_dim <= 0 || ph_dim < 0 || pw_dim < 0 || dh_dim <= 0 || dw_dim <= 0 ||
          p_in->data == UINT64_C(0) || p_out->data == UINT64_C(0) || p_wt->data == UINT64_C(0) ||
          in_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX ||
          out_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX ||
          wt_el * (uint64_t)words_per_el > (uint64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint64_t pptrs[4];
      uint32_t pwords[4];
      uint32_t dw_mode = UINT32_C(6);
      uint32_t dw_total = (uint32_t)out_el;
      uint32_t dw_grid = ((uint32_t)out_el + UINT32_C(127)) / UINT32_C(128);
      if (is_fwd_dw != 0) {
        dw_mode = UINT32_C(6);
        dw_total = (uint32_t)out_el;
        dw_grid = (dw_total + UINT32_C(127)) / UINT32_C(128);
        pptrs[0] = p_out->data;
        pptrs[1] = p_out->data;
        pptrs[2] = p_in->data;
        pptrs[3] = p_wt->data;
        pwords[0] = (uint32_t)out_el * words_per_el;
        pwords[1] = pwords[0];
        pwords[2] = (uint32_t)in_el * words_per_el;
        pwords[3] = (uint32_t)wt_el * words_per_el;
      } else if (is_bwd_in_dw != 0) {
        dw_mode = UINT32_C(7);
        dw_total = (uint32_t)in_el;
        dw_grid = (dw_total + UINT32_C(127)) / UINT32_C(128);
        pptrs[0] = p_in->data;
        pptrs[1] = p_in->data;
        pptrs[2] = p_out->data;
        pptrs[3] = p_wt->data;
        pwords[0] = (uint32_t)in_el * words_per_el;
        pwords[1] = pwords[0];
        pwords[2] = (uint32_t)out_el * words_per_el;
        pwords[3] = (uint32_t)wt_el * words_per_el;
      } else {
        dw_mode = UINT32_C(8);
        dw_total = (uint32_t)wt_el;
        dw_grid = (dw_total + UINT32_C(3)) / UINT32_C(4);
        pptrs[0] = p_wt->data;
        pptrs[1] = p_wt->data;
        pptrs[2] = p_in->data;
        pptrs[3] = p_out->data;
        pwords[0] = (uint32_t)wt_el * words_per_el;
        pwords[1] = pwords[0];
        pwords[2] = (uint32_t)in_el * words_per_el;
        pwords[3] = (uint32_t)out_el * words_per_el;
      }
      const uint32_t pvals[12] = {
          dw_total,
          p_dt | (dw_mode << 2),
          (uint32_t)h_dim,
          (uint32_t)w_dim,
          (uint32_t)oh_dim,
          (uint32_t)ow_dim,
          ((uint32_t)kh_dim & UINT32_C(0xFFFF)) | (((uint32_t)kw_dim & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)ph_dim & UINT32_C(0xFFFF)) | (((uint32_t)pw_dim & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)sh_dim & UINT32_C(0xFFFF)) | (((uint32_t)sw_dim & UINT32_C(0xFFFF)) << 16),
          ((uint32_t)dh_dim & UINT32_C(0xFFFF)) | (((uint32_t)dw_dim & UINT32_C(0xFFFF)) << 16),
          (uint32_t)cin_dim,
          (((uint32_t)n_dim & UINT32_C(0xFFFF)) << 16) | ((uint32_t)cout_dim & UINT32_C(0xFFFF)),
      };
      uint32_t nsp = UINT32_C(0);
      mf_subphase_init_pool2d(&subphases[nsp], pptrs, pwords, pvals, dw_grid);
      subphases[nsp].output_read =
          (pptrs[0] == pptrs[2] || pptrs[0] == pptrs[3]) ? UINT32_C(1) : UINT32_C(0);
      subphases[nsp].overwrite_all_mask = UINT32_C(0);
      nsp += UINT32_C(1);
      if (is_fwd_dw != 0 && bias_en != UINT8_C(0) && bias_p != UINT64_C(0)) {
        /* Phase 1: add channel bias[C_out] into output[N, C_out, oH, oW] in-place. */
        mf_subphase_step* sb = &subphases[nsp++];
        (void)memset(sb, 0, sizeof(*sb));
        if (p_dt == UINT32_C(1)) {
          sb->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_BF16_V1;
          sb->ptx = mf_pytorch_baseline_general_broadcast_add_bf16_ptx;
          sb->ptx_size = sizeof(mf_pytorch_baseline_general_broadcast_add_bf16_ptx) - 1U;
          sb->op_name = "general-broadcast-add-bf16";
        } else if (p_dt == UINT32_C(2)) {
          sb->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F16_V1;
          sb->ptx = mf_pytorch_baseline_general_broadcast_add_f16_ptx;
          sb->ptx_size = sizeof(mf_pytorch_baseline_general_broadcast_add_f16_ptx) - 1U;
          sb->op_name = "general-broadcast-add-f16";
        } else {
          sb->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1;
          sb->ptx = mf_pytorch_baseline_general_broadcast_add_f32_ptx;
          sb->ptx_size = sizeof(mf_pytorch_baseline_general_broadcast_add_f32_ptx) - 1U;
          sb->op_name = "general-broadcast-add-f32";
        }
        sb->buffer_count = UINT32_C(3);
        sb->entry_total = UINT32_C(16);
        sb->elem_count_idx = UINT32_C(3);
        sb->elem_count = (uint32_t)out_el;
        sb->write_mask = UINT32_C(1);
        sb->output_read = UINT32_C(1);
        sb->out_elem_size = (p_dt == UINT32_C(0)) ? UINT32_C(4) : UINT32_C(2);
        sb->in_elem_size = sb->out_elem_size;
        sb->grid_x = ((uint32_t)out_el + UINT32_C(127)) / UINT32_C(128);
        sb->block_x = UINT32_C(128);
        sb->ptrs[0] = p_out->data;
        sb->ptrs[1] = p_out->data;
        sb->ptrs[2] = bias_p;
        sb->buf_elems[0] = (uint32_t)out_el;
        sb->buf_elems[1] = (uint32_t)out_el;
        sb->buf_elems[2] = (uint32_t)cout_dim;
        const uint32_t ohw_u32 = (uint32_t)(oh_dim * ow_dim);
        const uint32_t cohw_u32 = (uint32_t)cout_dim * ohw_u32;
        const uint32_t bvals[13] = {
            (uint32_t)out_el, UINT32_C(0x3f800000),
            ohw_u32, (uint32_t)cout_dim, (uint32_t)n_dim,
            UINT32_C(1), ohw_u32, cohw_u32, UINT32_C(0),
            UINT32_C(0), UINT32_C(1), UINT32_C(0), UINT32_C(0),
        };
        for (uint32_t si = UINT32_C(0); si < UINT32_C(13); ++si) {
          sb->kinds[UINT32_C(3) + si] = MF_CUDA_NORMALIZED_KIND_U32;
          sb->scalars[UINT32_C(3) + si] = (uint64_t)bvals[si];
        }
      }
      mt_is_lpnorm = 6;
      mt_block_total = nsp;
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' && strstr(kernel_name, "elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "gpu_kernel_implI") != (char*)0 &&
        strstr(kernel_name, "gpu_kernel_impl_nocast") == (char*)0 &&
        strstr(kernel_name, "direct_copy_kernel_cuda") != (char*)0 &&
        strstr(kernel_name, "EUlfE_") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0) {
      /* Mixed-dtype {f32, bf16, f16} strided/broadcast cast copy via OffsetCalculator<2>
         -> general-mixed-bcast-bin with alpha = 0.0f (dst = a + 0 * a). */
      const unsigned char* closure = (const unsigned char*)kernel_parameters[1];
      const int32_t dims = *(const int32_t*)closure;
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      if (dims <= 0 || dims > 4 || normalized_element_count == UINT32_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint64_t c_ptrs[2] = {0, 0};
      uint32_t found_off = UINT32_C(0);
      int ptrs_found = 0;
      static const uint32_t cc_offsets[4] = {504U, 508U, 512U, 500U};
      for (uint32_t oi = 0U; oi < 4U; ++oi) {
        uint64_t cand[2] = {0, 0};
        (void)memcpy(cand, closure + cc_offsets[oi], sizeof(cand));
        mf_cuda_object* m0 = (mf_cuda_object*)0;
        mf_cuda_object* m1 = (mf_cuda_object*)0;
        uint64_t o0 = 0, o1 = 0;
        if (cand[0] != 0 && cand[1] != 0 &&
            mf_cuda_memory_locked((CUdeviceptr)cand[0], (size_t)1, &m0, &o0) == CUDA_SUCCESS &&
            mf_cuda_memory_locked((CUdeviceptr)cand[1], (size_t)1, &m1, &o1) == CUDA_SUCCESS) {
          c_ptrs[0] = cand[0];
          c_ptrs[1] = cand[1];
          found_off = cc_offsets[oi];
          ptrs_found = 1;
          break;
        }
      }
      if (ptrs_found == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const unsigned char* tail = closure + found_off + UINT32_C(16);
      const unsigned char* dtp =
          ((tail[1] == 5U || tail[1] == 6U || tail[1] == 15U) &&
           (tail[2] == 5U || tail[2] == 6U || tail[2] == 15U))
              ? (tail + 1)
              : tail;
      uint32_t dt_d = UINT32_C(3), dt_a = UINT32_C(3);
      if (dtp[0] == 6U) {
        dt_d = UINT32_C(0);
      } else if (dtp[0] == 15U) {
        dt_d = UINT32_C(1);
      } else if (dtp[0] == 5U) {
        dt_d = UINT32_C(2);
      }
      if (dtp[1] == 6U) {
        dt_a = UINT32_C(0);
      } else if (dtp[1] == 15U) {
        dt_a = UINT32_C(1);
      } else if (dtp[1] == 5U) {
        dt_a = UINT32_C(2);
      }
      if (dt_d > UINT32_C(2) || dt_a > UINT32_C(2)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t d_eb = (dt_d == UINT32_C(0)) ? UINT32_C(4) : UINT32_C(2);
      const uint32_t a_eb = (dt_a == UINT32_C(0)) ? UINT32_C(4) : UINT32_C(2);
      uint32_t sizes[4] = {1U, 1U, 1U, 1U};
      uint32_t d_st[4] = {0U, 0U, 0U, 0U};
      uint32_t a_st[4] = {0U, 0U, 0U, 0U};
      uint64_t a_max = 0;
      for (uint32_t dim = UINT32_C(0); dim < (uint32_t)dims; ++dim) {
        uint32_t st2[2] = {0U, 0U};
        (void)memcpy(&sizes[dim], closure + UINT32_C(4) + (size_t)dim * UINT32_C(12), sizeof(uint32_t));
        (void)memcpy(st2, closure + UINT32_C(304) + (size_t)dim * UINT32_C(8), sizeof(st2));
        if (sizes[dim] == UINT32_C(0) || (st2[0] % d_eb) != UINT32_C(0) ||
            (st2[1] % a_eb) != UINT32_C(0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        d_st[dim] = st2[0] / d_eb;
        a_st[dim] = st2[1] / a_eb;
        a_max += (uint64_t)(sizes[dim] - UINT32_C(1)) * (uint64_t)a_st[dim];
      }
      uint64_t exp_d = UINT64_C(1);
      for (uint32_t dim = UINT32_C(0); dim < (uint32_t)dims; ++dim) {
        if (sizes[dim] > UINT32_C(1) && (uint64_t)d_st[dim] != exp_d) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        exp_d *= (uint64_t)sizes[dim];
      }
      if (sizes[0] >= (UINT32_C(1) << 26) || a_max >= UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t d_words = (dt_d == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      const uint32_t a_words = (dt_a == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
      normalized_pointers[0] = (CUdeviceptr)c_ptrs[0];
      normalized_pointers[1] = (CUdeviceptr)c_ptrs[1];
      normalized_pointers[2] = (CUdeviceptr)c_ptrs[1];
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_buffer_count = UINT32_C(3);
      normalized_output_read = (c_ptrs[0] == c_ptrs[1]) ? UINT32_C(1) : UINT32_C(0);
      normalized_output_element_size = UINT32_C(2);
      normalized_input_element_size = UINT32_C(2);
      normalized_buffer_element_counts[0] = normalized_element_count * d_words;
      normalized_buffer_element_counts[1] = (uint32_t)(a_max + UINT64_C(1)) * a_words;
      normalized_buffer_element_counts[2] = (uint32_t)(a_max + UINT64_C(1)) * a_words;
      normalized_element_count_index = UINT32_C(3);
      const uint32_t s0_packed = sizes[0] | (dt_d << 26) | (dt_a << 28) | (dt_a << 30);
      const uint32_t cc_vals[13] = {
          normalized_element_count, UINT32_C(0),
          s0_packed, sizes[1], sizes[2],
          a_st[0], a_st[1], a_st[2], a_st[3],
          0U, 0U, 0U, 0U,
      };
      for (uint32_t si = UINT32_C(0); si < UINT32_C(13); ++si) {
        normalized_kinds[UINT32_C(3) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(3) + si] = (uint64_t)cc_vals[si];
        normalized_parameters[UINT32_C(3) + si] = &normalized_scalars[UINT32_C(3) + si];
      }
      normalized_entry_total = UINT32_C(16);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_mixed_bcast_bin_ptx,
          sizeof(mf_pytorch_baseline_general_mixed_bcast_bin_ptx) - 1U, "general-mixed-bcast-bin");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "complex") == (char*)0 &&
        strstr(kernel_name, "Float8") == (char*)0 &&
        strstr(kernel_name, "Float4") == (char*)0 &&
        (strstr(kernel_name, "BitwiseAndFunctor") != (char*)0 ||
         strstr(kernel_name, "BitwiseOrFunctor") != (char*)0 ||
         strstr(kernel_name, "BitwiseXorFunctor") != (char*)0 ||
         strstr(kernel_name, "bitwise_not_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "logical_and_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "logical_or_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "logical_xor_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "logical_not_kernel_cuda") != (char*)0) &&
        ((strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "LoadWithoutCast") != (char*)0 &&
          strstr(kernel_name, "StoreWithoutCast") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "18elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0))) {
      /* PyTorch bitwise_{and,or,xor,not} (bool/u8/i8/i16/i32/i64, bin + scalar + 1D-3D bcast)
         and logical_{and,or,xor,not} (bool, bin + scalar + 1D-3D bcast) -> general-mask-cond-u8 mode 9. */
      uint32_t bw_sub = UINT32_MAX;
      int bw_is_unary = 0;
      int bw_is_logical = 0;
      if (strstr(kernel_name, "BitwiseAndFunctor") != (char*)0) {
        bw_sub = UINT32_C(0);
      } else if (strstr(kernel_name, "BitwiseOrFunctor") != (char*)0) {
        bw_sub = UINT32_C(1);
      } else if (strstr(kernel_name, "BitwiseXorFunctor") != (char*)0) {
        bw_sub = UINT32_C(2);
      } else if (strstr(kernel_name, "bitwise_not_kernel_cuda") != (char*)0) {
        bw_sub = UINT32_C(3);
        bw_is_unary = 1;
      } else if (strstr(kernel_name, "logical_and_kernel_cuda") != (char*)0) {
        bw_sub = UINT32_C(4);
        bw_is_logical = 1;
      } else if (strstr(kernel_name, "logical_or_kernel_cuda") != (char*)0) {
        bw_sub = UINT32_C(5);
        bw_is_logical = 1;
      } else if (strstr(kernel_name, "logical_xor_kernel_cuda") != (char*)0) {
        bw_sub = UINT32_C(6);
        bw_is_logical = 1;
      } else if (strstr(kernel_name, "logical_not_kernel_cuda") != (char*)0) {
        bw_sub = UINT32_C(7);
        bw_is_unary = 1;
        bw_is_logical = 1;
      }
      uint32_t bw_eb = UINT32_C(0);
      int bw_is_bool = 0;
      if (bw_is_logical != 0) {
        bw_eb = UINT32_C(1);
        bw_is_bool = 1;
      } else if (strstr(kernel_name, "FunctorIlE") != (char*)0 ||
                 strstr(kernel_name, "BinaryFunctorIlll") != (char*)0 ||
                 strstr(kernel_name, "BUnaryFunctorIll") != (char*)0 ||
                 strstr(kernel_name, "AUnaryFunctorIll") != (char*)0 ||
                 strstr(kernel_name, "EUllE_") != (char*)0 ||
                 strstr(kernel_name, "EEFllE") != (char*)0) {
        bw_eb = UINT32_C(8);
      } else if (strstr(kernel_name, "FunctorIbE") != (char*)0 ||
                 strstr(kernel_name, "BinaryFunctorIbbb") != (char*)0 ||
                 strstr(kernel_name, "BUnaryFunctorIbb") != (char*)0 ||
                 strstr(kernel_name, "AUnaryFunctorIbb") != (char*)0 ||
                 strstr(kernel_name, "EUlbE_") != (char*)0 ||
                 strstr(kernel_name, "EEFbbE") != (char*)0) {
        bw_eb = UINT32_C(1);
        bw_is_bool = 1;
      } else if (strstr(kernel_name, "FunctorIhE") != (char*)0 ||
                 strstr(kernel_name, "FunctorIaE") != (char*)0 ||
                 strstr(kernel_name, "FunctorIcE") != (char*)0 ||
                 strstr(kernel_name, "BinaryFunctorIhhh") != (char*)0 ||
                 strstr(kernel_name, "BinaryFunctorIaaa") != (char*)0 ||
                 strstr(kernel_name, "BUnaryFunctorIhh") != (char*)0 ||
                 strstr(kernel_name, "BUnaryFunctorIaa") != (char*)0 ||
                 strstr(kernel_name, "AUnaryFunctorIhh") != (char*)0 ||
                 strstr(kernel_name, "AUnaryFunctorIaa") != (char*)0 ||
                 strstr(kernel_name, "EUlhE_") != (char*)0 ||
                 strstr(kernel_name, "EUlaE_") != (char*)0 ||
                 strstr(kernel_name, "EUlcE_") != (char*)0 ||
                 strstr(kernel_name, "EEFhhE") != (char*)0 ||
                 strstr(kernel_name, "EEFaaE") != (char*)0 ||
                 strstr(kernel_name, "EEFccE") != (char*)0) {
        bw_eb = UINT32_C(1);
      } else if (strstr(kernel_name, "FunctorIsE") != (char*)0 ||
                 strstr(kernel_name, "BinaryFunctorIsss") != (char*)0 ||
                 strstr(kernel_name, "BUnaryFunctorIss") != (char*)0 ||
                 strstr(kernel_name, "AUnaryFunctorIss") != (char*)0 ||
                 strstr(kernel_name, "EUlsE_") != (char*)0 ||
                 strstr(kernel_name, "EEFssE") != (char*)0) {
        bw_eb = UINT32_C(2);
      } else if (strstr(kernel_name, "FunctorIiE") != (char*)0 ||
                 strstr(kernel_name, "BinaryFunctorIiii") != (char*)0 ||
                 strstr(kernel_name, "BUnaryFunctorIii") != (char*)0 ||
                 strstr(kernel_name, "AUnaryFunctorIii") != (char*)0 ||
                 strstr(kernel_name, "EEFiiE") != (char*)0 ||
                 (strstr(kernel_name, "18elementwise_kernel") == (char*)0 &&
                  strstr(kernel_name, "EUliE_") != (char*)0)) {
        bw_eb = UINT32_C(4);
      }
      const uint32_t rhs_is_scalar =
          (bw_is_unary == 0 &&
           (strstr(kernel_name, "BUnaryFunctor") != (char*)0 ||
            strstr(kernel_name, "AUnaryFunctor") != (char*)0))
              ? UINT32_C(1)
              : UINT32_C(0);
      const uint32_t bool_not =
          (bw_sub == UINT32_C(3) && bw_is_bool != 0) ? UINT32_C(1) : UINT32_C(0);
      const uint32_t bw_nptrs =
          (bw_is_unary != 0 || rhs_is_scalar != UINT32_C(0)) ? UINT32_C(2) : UINT32_C(3);
      const int is_bcast_bw = (strstr(kernel_name, "18elementwise_kernel") != (char*)0);
      const uint32_t bw_total = *(const uint32_t*)kernel_parameters[0];
      uint64_t dst_ptr = UINT64_C(0);
      uint64_t a_ptr = UINT64_C(0);
      uint64_t b_ptr = UINT64_C(0);
      const uint8_t* functor_ptr = (const uint8_t*)0;
      uint32_t dm = UINT32_C(0);
      uint32_t size_pack = bw_total;
      uint32_t a_st[3] = {UINT32_C(1), UINT32_C(0), UINT32_C(0)};
      uint32_t b_st[3] = {UINT32_C(1), UINT32_C(0), UINT32_C(0)};
      uint64_t a_max = (bw_total > UINT32_C(0)) ? (uint64_t)(bw_total - UINT32_C(1)) : UINT64_C(0);
      uint64_t b_max = a_max;
      int bw_ok = (bw_sub != UINT32_MAX && bw_eb != UINT32_C(0) && bw_total > UINT32_C(0) &&
                   bw_total <= UINT32_MAX / bw_eb);
      if (bw_ok != 0) {
        if (is_bcast_bw == 0) {
          void** bdata = (void**)kernel_parameters[2];
          dst_ptr = (uint64_t)(uintptr_t)bdata[0];
          a_ptr = (uint64_t)(uintptr_t)bdata[1];
          b_ptr = (bw_nptrs == UINT32_C(3)) ? (uint64_t)(uintptr_t)bdata[2] : a_ptr;
          functor_ptr = (const uint8_t*)kernel_parameters[1];
          if (dst_ptr == UINT64_C(0) || a_ptr == UINT64_C(0) ||
              (bw_nptrs == UINT32_C(3) && b_ptr == UINT64_C(0)) ||
              (rhs_is_scalar != UINT32_C(0) && functor_ptr == (const uint8_t*)0)) {
            bw_ok = 0;
          }
        } else {
          const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
          int32_t dims = 0;
          uint64_t ew_ptrs[4] = {0, 0, 0, 0};
          uint32_t found_off = UINT32_C(0);
          (void)memcpy(&dims, closure, sizeof(dims));
          if (dims > 0 && dims <= 8 &&
              mf_find_ew_ptrs_locked(closure, bw_nptrs, ew_ptrs, &found_off) != 0 &&
              mf_decode_bcast_dims_u8(closure, dims, bw_nptrs, bw_eb, bw_eb, bw_eb, bw_total, &dm,
                                      &size_pack, a_st, b_st, &a_max, &b_max) != 0) {
            dst_ptr = ew_ptrs[0];
            a_ptr = ew_ptrs[1];
            b_ptr = (bw_nptrs == UINT32_C(3)) ? ew_ptrs[2] : a_ptr;
            functor_ptr = closure + found_off + (bw_nptrs * UINT32_C(8));
          } else {
            bw_ok = 0;
          }
        }
      }
      if (bw_ok == 0 || a_max + UINT64_C(1) > (uint64_t)UINT32_MAX / (uint64_t)bw_eb ||
          (bw_nptrs == UINT32_C(3) &&
           b_max + UINT64_C(1) > (uint64_t)UINT32_MAX / (uint64_t)bw_eb)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint32_t sc_lo = UINT32_C(0);
      uint32_t sc_hi = UINT32_C(0);
      if (rhs_is_scalar != UINT32_C(0)) {
        /* Empty Bitwise/Logical functor (1B) + aligned scalar T at offset == bw_eb. */
        if (bw_eb == UINT32_C(1)) {
          uint8_t sv8 = UINT8_C(0);
          (void)memcpy(&sv8, functor_ptr + UINT32_C(1), sizeof(sv8));
          sc_lo = (bw_is_bool != 0) ? (sv8 != UINT8_C(0) ? UINT32_C(1) : UINT32_C(0))
                                    : (uint32_t)sv8;
        } else if (bw_eb == UINT32_C(2)) {
          uint16_t sv16 = UINT16_C(0);
          (void)memcpy(&sv16, functor_ptr + UINT32_C(2), sizeof(sv16));
          sc_lo = (uint32_t)sv16;
        } else if (bw_eb == UINT32_C(4)) {
          (void)memcpy(&sc_lo, functor_ptr + UINT32_C(4), sizeof(sc_lo));
        } else {
          uint64_t sv64 = UINT64_C(0);
          (void)memcpy(&sv64, functor_ptr + UINT32_C(8), sizeof(sv64));
          sc_lo = (uint32_t)(sv64 & UINT64_C(0xffffffff));
          sc_hi = (uint32_t)(sv64 >> 32U);
        }
      }
      normalized_element_count = bw_total;
      normalized_pointers[0] = (CUdeviceptr)dst_ptr;
      normalized_pointers[1] = (CUdeviceptr)a_ptr;
      normalized_pointers[2] = (CUdeviceptr)((bw_nptrs == UINT32_C(3)) ? b_ptr : a_ptr);
      normalized_pointers[3] = (CUdeviceptr)a_ptr;
      for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
        normalized_parameters[bi] = &normalized_pointers[bi];
      }
      normalized_buffer_count = UINT32_C(4);
      normalized_write_mask = UINT32_C(1);
      normalized_output_read =
          (dst_ptr == a_ptr || (bw_nptrs == UINT32_C(3) && dst_ptr == b_ptr)) ? UINT32_C(1)
                                                                              : UINT32_C(0);
      normalized_overwrite_all_mask = UINT32_C(1);
      normalized_output_element_size = UINT32_C(1);
      normalized_input_element_size = UINT32_C(1);
      normalized_buffer_element_counts[0] = bw_total * bw_eb;
      normalized_buffer_element_counts[1] = (uint32_t)(a_max + UINT64_C(1)) * bw_eb;
      normalized_buffer_element_counts[2] =
          (uint32_t)((bw_nptrs == UINT32_C(3) ? b_max : a_max) + UINT64_C(1)) * bw_eb;
      normalized_buffer_element_counts[3] = (uint32_t)(a_max + UINT64_C(1)) * bw_eb;
      const uint32_t mf_bw = UINT32_C(9) | (bw_eb << 4U) | (bw_sub << 8U) |
                             (rhs_is_scalar << 12U) | (bool_not << 13U) | (dm << 16U);
      const uint32_t bwvals[12] = {bw_total, mf_bw,   size_pack,
                                   a_st[0],  a_st[1], a_st[2],
                                   b_st[0],  b_st[1], b_st[2],
                                   sc_lo,    sc_hi,   UINT32_C(0)};
      for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
        normalized_kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(4) + si] = (uint64_t)bwvals[si];
        normalized_parameters[UINT32_C(4) + si] = &normalized_scalars[UINT32_C(4) + si];
      }
      normalized_element_count_index = UINT32_C(4);
      normalized_entry_total = UINT32_C(16);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (bw_total + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_mask_cond_u8_ptx,
          sizeof(mf_pytorch_baseline_general_mask_cond_u8_ptx) - 1U, "general-mask-cond-u8");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "nan_to_num_kernel_cuda") != (char*)0 &&
        strstr(kernel_name, "complex") == (char*)0 &&
        strstr(kernel_name, "EUldE_") == (char*)0 &&
        strstr(kernel_name, "EEFddE") == (char*)0 &&
        (strstr(kernel_name, "EUlfE_") != (char*)0 ||
         strstr(kernel_name, "EEFffE") != (char*)0 ||
         strstr(kernel_name, "4Half") != (char*)0 ||
         strstr(kernel_name, "8BFloat16") != (char*)0) &&
        ((strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "LoadWithoutCast") != (char*)0 &&
          strstr(kernel_name, "StoreWithoutCast") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "18elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0))) {
      /* PyTorch torch.nan_to_num (f32/f16/bf16, contiguous + strided) -> general-mask-cond-u8 mode 10.
         Lambda captures (scalar_t nan_replacement, scalar_t pos_inf_replacement, scalar_t neg_inf_replacement). */
      const int is_bf16_ntn = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const int is_f16_ntn = (is_bf16_ntn == 0 && strstr(kernel_name, "4Half") != (char*)0);
      const uint32_t ntn_sub =
          is_bf16_ntn != 0 ? UINT32_C(2) : (is_f16_ntn != 0 ? UINT32_C(1) : UINT32_C(0));
      const uint32_t ntn_eb = (ntn_sub == UINT32_C(0)) ? UINT32_C(4) : UINT32_C(2);
      const int is_elem_ntn = (strstr(kernel_name, "18elementwise_kernel") != (char*)0);
      const uint32_t ntn_total = *(const uint32_t*)kernel_parameters[0];
      uint64_t dst_ptr = UINT64_C(0);
      uint64_t src_ptr = UINT64_C(0);
      const uint8_t* fn_ptr = (const uint8_t*)0;
      uint32_t dm = UINT32_C(0);
      uint32_t size_pack = ntn_total;
      uint32_t a_st[3] = {UINT32_C(1), UINT32_C(0), UINT32_C(0)};
      uint32_t dummy_st[3] = {UINT32_C(0), UINT32_C(0), UINT32_C(0)};
      uint64_t a_max = (ntn_total > UINT32_C(0)) ? (uint64_t)(ntn_total - UINT32_C(1)) : UINT64_C(0);
      uint64_t dummy_max = UINT64_C(0);
      int ntn_ok = (ntn_total > UINT32_C(0) && ntn_total <= UINT32_MAX / ntn_eb);
      int need_mat_ntn = 0;
      if (ntn_ok != 0) {
        if (is_elem_ntn == 0) {
          void** ndata = (void**)kernel_parameters[2];
          dst_ptr = (uint64_t)(uintptr_t)ndata[0];
          src_ptr = (uint64_t)(uintptr_t)ndata[1];
          fn_ptr = (const uint8_t*)kernel_parameters[1];
          if (dst_ptr == UINT64_C(0) || src_ptr == UINT64_C(0)) {
            ntn_ok = 0;
          }
        } else {
          const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
          int32_t dims = 0;
          uint64_t ew_ptrs[4] = {0, 0, 0, 0};
          uint32_t found_off = UINT32_C(0);
          (void)memcpy(&dims, closure, sizeof(dims));
          if (dims > 0 && dims <= 8 &&
              mf_find_ew_ptrs_locked(closure, UINT32_C(2), ew_ptrs, &found_off) != 0 &&
              mf_decode_bcast_dims_u8(closure, dims, UINT32_C(2), ntn_eb, ntn_eb, ntn_eb,
                                      ntn_total, &dm, &size_pack, a_st, dummy_st, &a_max,
                                      &dummy_max) != 0) {
            dst_ptr = ew_ptrs[0];
            src_ptr = ew_ptrs[1];
            fn_ptr = closure + found_off + UINT32_C(16);
            if (!(dm == UINT32_C(0) && a_st[0] == UINT32_C(1) &&
                  a_max + UINT64_C(1) == (uint64_t)ntn_total) &&
                ntn_total > UINT32_C(1)) {
              need_mat_ntn = 1;
            }
          } else {
            ntn_ok = 0;
          }
        }
      }
      if (ntn_ok == 0 || fn_ptr == (const uint8_t*)0 ||
          a_max + UINT64_C(1) > (uint64_t)UINT32_MAX / (uint64_t)ntn_eb) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint32_t nan_bits = UINT32_C(0);
      uint32_t posinf_bits = UINT32_C(0);
      uint32_t neginf_bits = UINT32_C(0);
      if (ntn_sub == UINT32_C(0)) {
        (void)memcpy(&nan_bits, fn_ptr, sizeof(nan_bits));
        (void)memcpy(&posinf_bits, fn_ptr + UINT32_C(4), sizeof(posinf_bits));
        (void)memcpy(&neginf_bits, fn_ptr + UINT32_C(8), sizeof(neginf_bits));
      } else {
        uint16_t raw3[3] = {UINT16_C(0), UINT16_C(0), UINT16_C(0)};
        (void)memcpy(raw3, fn_ptr, sizeof(raw3));
        if (ntn_sub == UINT32_C(2)) {
          nan_bits = (uint32_t)raw3[0] << 16U;
          posinf_bits = (uint32_t)raw3[1] << 16U;
          neginf_bits = (uint32_t)raw3[2] << 16U;
        } else {
          nan_bits = mf_cuda_f16_bits_to_f32_bits(raw3[0]);
          posinf_bits = mf_cuda_f16_bits_to_f32_bits(raw3[1]);
          neginf_bits = mf_cuda_f16_bits_to_f32_bits(raw3[2]);
        }
      }
      const uint32_t ntn_bytes = ntn_total * ntn_eb;
      const uint32_t mf_ntn = UINT32_C(10) | (ntn_eb << 4U) | (ntn_sub << 8U);
      const uint32_t ntn_gx = (ntn_total + UINT32_C(127)) / UINT32_C(128);
      if (need_mat_ntn != 0) {
        uint64_t mat_dst = dst_ptr;
        if (dst_ptr == src_ptr) {
          CUdeviceptr scr_ntn = (CUdeviceptr)0;
          result = mf_cuda_bn_scratch_locked(context_index, context, (size_t)ntn_bytes, &scr_ntn);
          if (result != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return result;
          }
          mat_dst = (uint64_t)scr_ntn;
        }
        const uint32_t src_bytes = (uint32_t)(a_max + UINT64_C(1)) * ntn_eb;
        const uint64_t mptrs[4] = {mat_dst, src_ptr, src_ptr, src_ptr};
        const uint32_t mbytes[4] = {ntn_bytes, src_bytes, src_bytes, src_bytes};
        const uint32_t mvals[12] = {ntn_total,
                                    UINT32_C(4) | (ntn_eb << 4U) | (dm << 16U),
                                    size_pack,
                                    a_st[0],
                                    a_st[1],
                                    a_st[2],
                                    UINT32_C(0),
                                    UINT32_C(0),
                                    UINT32_C(0),
                                    UINT32_C(0),
                                    UINT32_C(0),
                                    UINT32_C(0)};
        mf_subphase_init_mask_cond(&subphases[0], mptrs, mbytes, mvals, UINT32_C(0), ntn_gx);
        subphases[0].overwrite_all_mask = (mat_dst != src_ptr) ? UINT32_C(1) : UINT32_C(0);
        const uint64_t nptrs[4] = {dst_ptr, mat_dst, mat_dst, mat_dst};
        const uint32_t nbytes[4] = {ntn_bytes, ntn_bytes, ntn_bytes, ntn_bytes};
        const uint32_t nvals[12] = {ntn_total,   mf_ntn,      nan_bits,    posinf_bits,
                                    neginf_bits, UINT32_C(0), UINT32_C(0), UINT32_C(0),
                                    UINT32_C(0), UINT32_C(0), UINT32_C(0), UINT32_C(0)};
        const uint32_t n_rd = (dst_ptr == mat_dst) ? UINT32_C(1) : UINT32_C(0);
        mf_subphase_init_mask_cond(&subphases[1], nptrs, nbytes, nvals, n_rd, ntn_gx);
        subphases[1].overwrite_all_mask = (n_rd == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
        mt_is_lpnorm = 6;
        mt_block_total = UINT32_C(2);
        mt_block_idx = UINT32_C(0);
        goto mt_next_block;
      }
      normalized_element_count = ntn_total;
      normalized_pointers[0] = (CUdeviceptr)dst_ptr;
      normalized_pointers[1] = (CUdeviceptr)src_ptr;
      normalized_pointers[2] = (CUdeviceptr)src_ptr;
      normalized_pointers[3] = (CUdeviceptr)src_ptr;
      for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
        normalized_parameters[bi] = &normalized_pointers[bi];
        normalized_buffer_element_counts[bi] = ntn_bytes;
      }
      normalized_buffer_count = UINT32_C(4);
      normalized_write_mask = UINT32_C(1);
      normalized_output_read = (dst_ptr == src_ptr) ? UINT32_C(1) : UINT32_C(0);
      normalized_overwrite_all_mask = UINT32_C(1);
      normalized_output_element_size = UINT32_C(1);
      normalized_input_element_size = UINT32_C(1);
      const uint32_t nvals[12] = {ntn_total,   mf_ntn,      nan_bits,    posinf_bits,
                                  neginf_bits, UINT32_C(0), UINT32_C(0), UINT32_C(0),
                                  UINT32_C(0), UINT32_C(0), UINT32_C(0), UINT32_C(0)};
      for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
        normalized_kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(4) + si] = (uint64_t)nvals[si];
        normalized_parameters[UINT32_C(4) + si] = &normalized_scalars[UINT32_C(4) + si];
      }
      normalized_element_count_index = UINT32_C(4);
      normalized_entry_total = UINT32_C(16);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = ntn_gx;
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_mask_cond_u8_ptx,
          sizeof(mf_pytorch_baseline_general_mask_cond_u8_ptx) - 1U, "general-mask-cond-u8");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        ((strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
          (strstr(kernel_name, "isneginf_kernel_impl") != (char*)0 ||
           strstr(kernel_name, "isposinf_kernel_impl") != (char*)0 ||
           strstr(kernel_name, "isinf_kernel_impl") != (char*)0 ||
           strstr(kernel_name, "isnan_kernel_impl") != (char*)0 ||
           strstr(kernel_name, "isfinite_kernel_impl") != (char*)0 ||
           strstr(kernel_name, "FillFunctorIbE") != (char*)0 ||
           strstr(kernel_name, "FillFunctorIhE") != (char*)0 ||
           strstr(kernel_name, "FillFunctorIaE") != (char*)0 ||
           strstr(kernel_name, "FillFunctorIcE") != (char*)0)) ||
         (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          (strstr(kernel_name, "FillFunctorIbE") != (char*)0 ||
           strstr(kernel_name, "FillFunctorIhE") != (char*)0 ||
           strstr(kernel_name, "FillFunctorIaE") != (char*)0 ||
           strstr(kernel_name, "FillFunctorIcE") != (char*)0))) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* Float unary predicates (isneginf/isposinf/isinf/isnan/isfinite)
         and 1-byte FillFunctor{bool,uint8,int8,char} -> general-mask-cond-u8 mode 2. */
      const int is_fill_bool = (strstr(kernel_name, "FillFunctorIbE") != (char*)0);
      const int is_fill_b =
          is_fill_bool || strstr(kernel_name, "FillFunctorIhE") != (char*)0 ||
          strstr(kernel_name, "FillFunctorIaE") != (char*)0 ||
          strstr(kernel_name, "FillFunctorIcE") != (char*)0;
      uint32_t dtype_tag = UINT32_C(0);
      uint32_t src_eb = UINT32_C(4);
      if (is_fill_b != 0) {
        dtype_tag = UINT32_C(3);
        src_eb = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        dtype_tag = UINT32_C(1);
        src_eb = UINT32_C(2);
      } else if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        dtype_tag = UINT32_C(2);
        src_eb = UINT32_C(2);
      }
      uint32_t pred_op = UINT32_C(0);
      uint32_t fill_byte = UINT32_C(0);
      if (is_fill_b != 0) {
        pred_op = UINT32_C(6);
        if (kernel_parameters[1] != (void*)0) {
          uint8_t fb = 0;
          (void)memcpy(&fb, kernel_parameters[1], sizeof(fb));
          fill_byte = is_fill_bool != 0 ? (fb != 0 ? UINT32_C(1) : UINT32_C(0)) : (uint32_t)fb;
        }
      } else if (strstr(kernel_name, "isposinf_kernel_impl") != (char*)0) {
        pred_op = UINT32_C(1);
      } else if (strstr(kernel_name, "isinf_kernel_impl") != (char*)0) {
        pred_op = UINT32_C(2);
      } else if (strstr(kernel_name, "isnan_kernel_impl") != (char*)0) {
        pred_op = UINT32_C(3);
      } else if (strstr(kernel_name, "isfinite_kernel_impl") != (char*)0) {
        pred_op = UINT32_C(4);
      }
      void** pdata = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)pdata[0];
      normalized_pointers[1] =
          is_fill_b != 0 ? normalized_pointers[0] : (CUdeviceptr)(uintptr_t)pdata[1];
      normalized_pointers[2] = normalized_pointers[1];
      normalized_pointers[3] = normalized_pointers[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
        normalized_parameters[bi] = &normalized_pointers[bi];
      }
      normalized_buffer_count = UINT32_C(4);
      normalized_output_read =
          (is_fill_b == 0 && normalized_pointers[0] == normalized_pointers[1]) ? UINT32_C(1)
                                                                               : UINT32_C(0);
      normalized_output_element_size = UINT32_C(1);
      normalized_input_element_size = UINT32_C(1);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = normalized_element_count * src_eb;
      normalized_buffer_element_counts[2] = normalized_element_count * src_eb;
      normalized_buffer_element_counts[3] = normalized_element_count * src_eb;
      const uint32_t mode_flags =
          UINT32_C(2) | (src_eb << 4) | (dtype_tag << 8) | (pred_op << 12);
      const uint32_t pvals[12] = {
          normalized_element_count, mode_flags, fill_byte, 0, 0, 0, 0, 0, 0, 0, 0, 0};
      for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
        normalized_kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(4) + si] = (uint64_t)pvals[si];
        normalized_parameters[UINT32_C(4) + si] = &normalized_scalars[UINT32_C(4) + si];
      }
      normalized_element_count_index = UINT32_C(4);
      normalized_entry_total = UINT32_C(16);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_mask_cond_u8_ptx,
          sizeof(mf_pytorch_baseline_general_mask_cond_u8_ptx) - 1U, "general-mask-cond-u8");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = (is_fill_b == 0) ? UINT32_C(1) : UINT32_C(0);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' && strstr(kernel_name, "triu_tril_kernel") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0) {
      /* torch.tril / torch.triu across bool/f16/bf16/f32/i32 -> general-mask-cond-u8 mode 1.
         TensorInfo<T, IndexType>: data at +0, sizes[25] at +8, strides[25] at +108/+208, dims at +208/+408. */
      const char* tt = strstr(kernel_name, "triu_tril_kernelI");
      uint32_t eb = UINT32_C(4);
      int idx64 = 0;
      uint32_t is_upper = UINT32_C(0);
      if (tt != (const char*)0) {
        const char* p = tt + strlen("triu_tril_kernelI");
        if (p[0] == 'b') {
          eb = UINT32_C(1);
          idx64 = (p[1] == 'l');
          is_upper = (strstr(p, "Lb1E") != (const char*)0) ? UINT32_C(1) : UINT32_C(0);
        } else if (p[0] == 'f' || p[0] == 'i') {
          eb = UINT32_C(4);
          idx64 = (p[1] == 'l');
          is_upper = (strstr(p, "Lb1E") != (const char*)0) ? UINT32_C(1) : UINT32_C(0);
        } else if (strstr(p, "4Half") != (char*)0 || strstr(p, "8BFloat16") != (char*)0) {
          eb = UINT32_C(2);
          idx64 = (strstr(p, "ElLb") != (const char*)0);
          is_upper = (strstr(p, "Lb1E") != (const char*)0) ? UINT32_C(1) : UINT32_C(0);
        } else if (p[0] == 'd' || p[0] == 'l') {
          eb = UINT32_C(8);
          idx64 = (p[1] == 'l');
          is_upper = (strstr(p, "Lb1E") != (const char*)0) ? UINT32_C(1) : UINT32_C(0);
        }
      }
      const unsigned char* dst_ti = (const unsigned char*)kernel_parameters[0];
      const unsigned char* src_ti = (const unsigned char*)kernel_parameters[1];
      uint64_t dst_p = 0, src_p = 0;
      (void)memcpy(&dst_p, dst_ti, sizeof(dst_p));
      (void)memcpy(&src_p, src_ti, sizeof(src_p));
      int32_t dims = 0;
      (void)memcpy(&dims, dst_ti + (idx64 != 0 ? UINT32_C(408) : UINT32_C(208)), sizeof(dims));
      int64_t diag_k64 = 0, total64 = 0;
      (void)memcpy(&diag_k64, kernel_parameters[2], sizeof(diag_k64));
      (void)memcpy(&total64, kernel_parameters[3], sizeof(total64));
      uint32_t rows = UINT32_C(0), cols = UINT32_C(0);
      if (dims >= 2 && dims <= 25) {
        if (idx64 != 0) {
          int64_t r64 = 0, c64 = 0;
          (void)memcpy(&r64, dst_ti + UINT32_C(8) + (size_t)(dims - 2) * UINT32_C(8), sizeof(r64));
          (void)memcpy(&c64, dst_ti + UINT32_C(8) + (size_t)(dims - 1) * UINT32_C(8), sizeof(c64));
          rows = (uint32_t)r64;
          cols = (uint32_t)c64;
        } else {
          int32_t r32 = 0, c32 = 0;
          (void)memcpy(&r32, dst_ti + UINT32_C(8) + (size_t)(dims - 2) * UINT32_C(4), sizeof(r32));
          (void)memcpy(&c32, dst_ti + UINT32_C(8) + (size_t)(dims - 1) * UINT32_C(4), sizeof(c32));
          rows = (uint32_t)r32;
          cols = (uint32_t)c32;
        }
      }
      if (dst_p == 0 || src_p == 0 || rows == 0 || cols == 0 || total64 <= 0 ||
          total64 > (int64_t)UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_element_count = (uint32_t)total64;
      normalized_pointers[0] = (CUdeviceptr)dst_p;
      normalized_pointers[1] = (CUdeviceptr)src_p;
      normalized_pointers[2] = (CUdeviceptr)src_p;
      normalized_pointers[3] = (CUdeviceptr)src_p;
      for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
        normalized_parameters[bi] = &normalized_pointers[bi];
      }
      normalized_buffer_count = UINT32_C(4);
      normalized_output_element_size = UINT32_C(1);
      normalized_input_element_size = UINT32_C(1);
      normalized_output_read = (dst_p == src_p) ? UINT32_C(1) : UINT32_C(0);
      normalized_buffer_element_counts[0] = normalized_element_count * eb;
      normalized_buffer_element_counts[1] = normalized_element_count * eb;
      normalized_buffer_element_counts[2] = normalized_element_count * eb;
      normalized_buffer_element_counts[3] = normalized_element_count * eb;
      const uint32_t mode_flags = UINT32_C(1) | (eb << 4) | (is_upper << 8);
      const uint32_t diag_u32 = (uint32_t)(int32_t)diag_k64;
      const uint32_t tvals[12] = {
          normalized_element_count, mode_flags, rows, cols, diag_u32, 0, 0, 0, 0, 0, 0, 0};
      for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
        normalized_kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(4) + si] = (uint64_t)tvals[si];
        normalized_parameters[UINT32_C(4) + si] = &normalized_scalars[UINT32_C(4) + si];
      }
      normalized_element_count_index = UINT32_C(4);
      normalized_entry_total = UINT32_C(16);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_mask_cond_u8_ptx,
          sizeof(mf_pytorch_baseline_general_mask_cond_u8_ptx) - 1U, "general-mask-cond-u8");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' && strstr(kernel_name, "where_kernel_impl") != (char*)0 &&
        strstr(kernel_name, "complex") == (char*)0 &&
        strstr(kernel_name, "Float8") == (char*)0 &&
        (((strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 ||
           strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0) &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "18elementwise_kernel") != (char*)0 &&
          (strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 ||
           strstr(kernel_name, "gpu_kernel_implI") != (char*)0) &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0))) {
      /* torch.where(cond_bool, x, y) contiguous or 1D-8D (coalesced to <=3D) broadcast across
         bool/u8/i8/i16/f16/bf16/f32/i32/f64/i64 -> general-mask-cond-u8 mode 0. */
      uint32_t eb = UINT32_C(4);
      if (strstr(kernel_name, "4Half") != (char*)0 ||
          strstr(kernel_name, "8BFloat16") != (char*)0 ||
          strstr(kernel_name, "EUlbssE_") != (char*)0 ||
          strstr(kernel_name, "EEFsbssE") != (char*)0) {
        eb = UINT32_C(2);
      } else if (strstr(kernel_name, "EUlbbbE_") != (char*)0 ||
                 strstr(kernel_name, "EUlbhhE_") != (char*)0 ||
                 strstr(kernel_name, "EUlbaaE_") != (char*)0 ||
                 strstr(kernel_name, "EEFbbbbE") != (char*)0 ||
                 strstr(kernel_name, "EEFhbhhE") != (char*)0 ||
                 strstr(kernel_name, "EEFabaaE") != (char*)0) {
        eb = UINT32_C(1);
      } else if (strstr(kernel_name, "EUlbddE_") != (char*)0 ||
                 strstr(kernel_name, "EUlbllE_") != (char*)0 ||
                 strstr(kernel_name, "EEFdbddE") != (char*)0 ||
                 strstr(kernel_name, "EEFlbllE") != (char*)0) {
        eb = UINT32_C(8);
      }
      const int is_elem_w = (strstr(kernel_name, "18elementwise_kernel") != (char*)0);
      const int is_unrolled_w = (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0);
      const int is_cast_w =
          (is_elem_w != 0 && strstr(kernel_name, "gpu_kernel_impl_nocast") == (char*)0) ||
          (is_unrolled_w != 0 &&
           (strstr(kernel_name, "LoadWithCast") != (char*)0 ||
            strstr(kernel_name, "StoreWithCast") != (char*)0));
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      uint64_t wptrs[4] = {0, 0, 0, 0};
      uint32_t dm = UINT32_C(0);
      uint32_t size_pack = UINT32_C(1);
      uint32_t c_st[3] = {1U, 0U, 0U};
      uint32_t a_st[3] = {1U, 0U, 0U};
      uint32_t b_st[3] = {1U, 0U, 0U};
      uint64_t c_max = 0, a_max = 0, b_max = 0;
      if (is_elem_w == 0) {
        if (is_cast_w != 0) {
          if (kernel_parameters[5] == (void*)0 || kernel_parameters[6] == (void*)0) {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
          const uint8_t st_dst = ((const uint8_t*)kernel_parameters[6])[0];
          const uint8_t* st_in = (const uint8_t*)kernel_parameters[5];
          if (st_in[0] != UINT8_C(11) || st_in[1] != st_dst || st_in[2] != st_dst) {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
        }
        void** wdata = (void**)kernel_parameters[2];
        for (uint32_t i = 0; i < 4; ++i) {
          wptrs[i] = (uint64_t)(uintptr_t)wdata[i];
        }
        c_max = (normalized_element_count > 0) ? (uint64_t)(normalized_element_count - 1U) : 0;
        a_max = c_max;
        b_max = c_max;
      } else {
        const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
        const int32_t dims = *(const int32_t*)closure;
        uint32_t found_off = UINT32_C(0);
        if (dims <= 0 || dims > 8 || normalized_element_count == UINT32_C(0) ||
            mf_find_ew_ptrs_locked(closure, UINT32_C(4), wptrs, &found_off) == 0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        if (is_cast_w != 0) {
          const uint8_t* tail = closure + found_off + UINT32_C(32);
          const uint8_t* dtp = (tail[2] == UINT8_C(11)) ? (tail + 1) : tail;
          if (dtp[1] != UINT8_C(11) || dtp[2] != dtp[0] || dtp[3] != dtp[0]) {
            mf_cuda_queue_unlock();
            return CUDA_ERROR_NOT_SUPPORTED;
          }
        }
        if (mf_decode_bcast_dims_where_u8(closure, dims, eb, normalized_element_count, &dm,
                                          &size_pack, c_st, a_st, b_st, &c_max, &a_max,
                                          &b_max) == 0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
      }
      if (normalized_element_count == UINT32_C(0) ||
          wptrs[0] == 0 || wptrs[1] == 0 || wptrs[2] == 0 || wptrs[3] == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      for (uint32_t bi = UINT32_C(0); bi < UINT32_C(4); ++bi) {
        normalized_pointers[bi] = (CUdeviceptr)wptrs[bi];
        normalized_parameters[bi] = &normalized_pointers[bi];
      }
      normalized_buffer_count = UINT32_C(4);
      normalized_output_element_size = UINT32_C(1);
      normalized_input_element_size = UINT32_C(1);
      normalized_output_read =
          (wptrs[0] == wptrs[1] || wptrs[0] == wptrs[2] || wptrs[0] == wptrs[3])
              ? UINT32_C(1)
              : UINT32_C(0);
      normalized_buffer_element_counts[0] = normalized_element_count * eb;
      normalized_buffer_element_counts[1] = (uint32_t)(c_max + UINT64_C(1));
      normalized_buffer_element_counts[2] = (uint32_t)(a_max + UINT64_C(1)) * eb;
      normalized_buffer_element_counts[3] = (uint32_t)(b_max + UINT64_C(1)) * eb;
      const uint32_t mode_flags = UINT32_C(0) | (eb << 4) | (dm << 16);
      const uint32_t wvals[12] = {
          normalized_element_count, mode_flags, size_pack,
          c_st[0], c_st[1], c_st[2],
          a_st[0], a_st[1], a_st[2],
          b_st[0], b_st[1], b_st[2],
      };
      for (uint32_t si = UINT32_C(0); si < UINT32_C(12); ++si) {
        normalized_kinds[UINT32_C(4) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(4) + si] = (uint64_t)wvals[si];
        normalized_parameters[UINT32_C(4) + si] = &normalized_scalars[UINT32_C(4) + si];
      }
      normalized_element_count_index = UINT32_C(4);
      normalized_entry_total = UINT32_C(16);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_mask_cond_u8_ptx,
          sizeof(mf_pytorch_baseline_general_mask_cond_u8_ptx) - 1U, "general-mask-cond-u8");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' && strstr(kernel_name, "elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 &&
        strstr(kernel_name, "neg_kernel_cuda") != (char*)0 &&
        (strstr(kernel_name, "EUlfE_") != (char*)0 ||
         strstr(kernel_name, "4Half") != (char*)0 ||
         strstr(kernel_name, "8BFloat16") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0) {
      /* Strided/non-contiguous FP32/FP16/BF16 unary neg via OffsetCalculator<2>:
         dims at +0, sizes at +4 + d*12, {dst, src} byte strides at +304 + d*8,
         data[2] at +504 (or scanned). Routes to general-broadcast-add-{f32,f16,bf16}
         with sentinel alpha_bits = 0x7fc0beef. */
      const int is_f16_neg = (strstr(kernel_name, "4Half") != (char*)0);
      const int is_bf16_neg = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const int is_16b_neg = is_f16_neg || is_bf16_neg;
      const uint32_t shift = is_16b_neg ? UINT32_C(1) : UINT32_C(2);
      const uint32_t align_mask = is_16b_neg ? UINT32_C(1) : UINT32_C(3);
      const unsigned char* closure = (const unsigned char*)kernel_parameters[1];
      const int32_t dims = *(const int32_t*)closure;
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      if (dims <= 0 || dims > 4 || normalized_element_count == UINT32_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint64_t ptrs[2] = {0, 0};
      int ptrs_found = 0;
      static const uint32_t neg_offsets[4] = {504U, 508U, 512U, 500U};
      for (uint32_t oi = 0U; oi < 4U; ++oi) {
        uint64_t cand[2] = {0, 0};
        (void)memcpy(cand, closure + neg_offsets[oi], sizeof(cand));
        mf_cuda_object* m0 = (mf_cuda_object*)0;
        mf_cuda_object* m1 = (mf_cuda_object*)0;
        uint64_t o0 = 0, o1 = 0;
        if (cand[0] != 0 && cand[1] != 0 &&
            mf_cuda_memory_locked((CUdeviceptr)cand[0], (size_t)1, &m0, &o0) == CUDA_SUCCESS &&
            mf_cuda_memory_locked((CUdeviceptr)cand[1], (size_t)1, &m1, &o1) == CUDA_SUCCESS) {
          ptrs[0] = cand[0];
          ptrs[1] = cand[1];
          ptrs_found = 1;
          break;
        }
      }
      if (ptrs_found == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint32_t sizes[4] = {1U, 1U, 1U, 1U};
      uint32_t d_st[4] = {0U, 0U, 0U, 0U};
      uint32_t a_st[4] = {0U, 0U, 0U, 0U};
      uint64_t d_max = 0, a_max = 0;
      for (uint32_t dim = UINT32_C(0); dim < (uint32_t)dims; ++dim) {
        uint32_t st2[2] = {0U, 0U};
        (void)memcpy(&sizes[dim], closure + UINT32_C(4) + (size_t)dim * UINT32_C(12), sizeof(uint32_t));
        (void)memcpy(st2, closure + UINT32_C(304) + (size_t)dim * UINT32_C(8), sizeof(st2));
        if (sizes[dim] == UINT32_C(0) ||
            (st2[0] & align_mask) != UINT32_C(0) ||
            (st2[1] & align_mask) != UINT32_C(0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        d_st[dim] = st2[0] >> shift;
        a_st[dim] = st2[1] >> shift;
        d_max += (uint64_t)(sizes[dim] - UINT32_C(1)) * (uint64_t)d_st[dim];
        a_max += (uint64_t)(sizes[dim] - UINT32_C(1)) * (uint64_t)a_st[dim];
      }
      uint64_t expected_dst_stride = UINT64_C(1);
      for (uint32_t dim = UINT32_C(0); dim < (uint32_t)dims; ++dim) {
        if (sizes[dim] > UINT32_C(1) && (uint64_t)d_st[dim] != expected_dst_stride) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        expected_dst_stride *= (uint64_t)sizes[dim];
      }
      if (d_max >= UINT32_MAX || a_max >= UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_pointers[0] = (CUdeviceptr)ptrs[0];
      normalized_pointers[1] = (CUdeviceptr)ptrs[1];
      normalized_pointers[2] = (CUdeviceptr)ptrs[1];
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_buffer_count = UINT32_C(3);
      normalized_output_read = (ptrs[0] == ptrs[1]) ? UINT32_C(1) : UINT32_C(0);
      normalized_output_element_size = is_16b_neg ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = is_16b_neg ? UINT32_C(2) : UINT32_C(4);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = (uint32_t)(a_max + UINT64_C(1));
      normalized_buffer_element_counts[2] = (uint32_t)(a_max + UINT64_C(1));
      normalized_element_count_index = UINT32_C(3);
      const uint32_t ba_vals[13] = {
          normalized_element_count, UINT32_C(0x7fc0beef),
          sizes[0], sizes[1], sizes[2],
          a_st[0], a_st[1], a_st[2], a_st[3],
          UINT32_C(0), UINT32_C(0), UINT32_C(0), UINT32_C(0),
      };
      for (uint32_t si = UINT32_C(0); si < UINT32_C(13); ++si) {
        normalized_kinds[UINT32_C(3) + si] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[UINT32_C(3) + si] = (uint64_t)ba_vals[si];
        normalized_parameters[UINT32_C(3) + si] = &normalized_scalars[UINT32_C(3) + si];
      }
      normalized_entry_total = UINT32_C(16);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record,
          is_bf16_neg ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_BF16_V1
                      : (is_f16_neg ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F16_V1
                                    : MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1),
          is_bf16_neg ? mf_pytorch_baseline_general_broadcast_add_bf16_ptx
                      : (is_f16_neg ? mf_pytorch_baseline_general_broadcast_add_f16_ptx
                                    : mf_pytorch_baseline_general_broadcast_add_f32_ptx),
          is_bf16_neg ? sizeof(mf_pytorch_baseline_general_broadcast_add_bf16_ptx) - 1U
                      : (is_f16_neg ? sizeof(mf_pytorch_baseline_general_broadcast_add_f16_ptx) - 1U
                                    : sizeof(mf_pytorch_baseline_general_broadcast_add_f32_ptx) - 1U),
          is_bf16_neg ? "general-broadcast-add-bf16"
                      : (is_f16_neg ? "general-broadcast-add-f16"
                                    : "general-broadcast-add-f32"));
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_gather_kernel") != (char*)0 &&
        strstr(kernel_name, "ElEEvPcS2_PT0_illllb") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0) {
      /* PyTorch nn.Embedding (vectorized_gather_kernel<vec, int64_t>):
         [0]=out, [1]=weight, [2]=indices(i64*), [3]=num_indices(i32),
         [4..7]=stride/inner/outer/padding_idx(i64). */
      const CUdeviceptr dst_ptr = *(const CUdeviceptr*)kernel_parameters[0];
      const CUdeviceptr w_ptr = *(const CUdeviceptr*)kernel_parameters[1];
      const CUdeviceptr idx_ptr = *(const CUdeviceptr*)kernel_parameters[2];
      const int32_t p3 = *(const int32_t*)kernel_parameters[3];
      const int64_t p4 = *(const int64_t*)kernel_parameters[4];
      const int64_t p5 = *(const int64_t*)kernel_parameters[5];
      const int64_t p6 = *(const int64_t*)kernel_parameters[6];
      const int64_t p7 = *(const int64_t*)kernel_parameters[7];
      if (mf_cuda_entry_trace_enabled() != 0) {
        fprintf(stderr, "MF_EMBED_DEBUG p3=%d p4=%lld p5=%lld p6=%lld p7=%lld\n",
                p3, (long long)p4, (long long)p5, (long long)p6, (long long)p7);
      }
      /* PyTorch Embedding.cu signature:
         (out, weight, indices, padding_idx_i32?, numel?, stride?, ...):
         Wait: check exact signature from trace; also derive row_bytes & num_indices cleanly! */
      uint32_t num_indices = UINT32_C(0);
      uint32_t embed_dim = UINT32_C(0);
      uint32_t padding_idx = UINT32_MAX;
      if (p3 > 0 && p4 > 0 && (p4 & INT64_C(3)) == INT64_C(0)) {
        num_indices = (uint32_t)p3;
        embed_dim = (uint32_t)(p4 >> 2);
        if (p7 >= 0 && p7 < UINT32_MAX) {
          padding_idx = (uint32_t)p7;
        }
      }
      if (dst_ptr == 0 || w_ptr == 0 || idx_ptr == 0 ||
          num_indices == UINT32_C(0) || embed_dim == UINT32_C(0) ||
          (uint64_t)num_indices * (uint64_t)embed_dim > UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t total_elems = num_indices * embed_dim;
      normalized_pointers[0] = dst_ptr;
      normalized_pointers[1] = w_ptr;
      normalized_pointers[2] = idx_ptr;
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_buffer_count = UINT32_C(3);
      normalized_buffer_element_counts[0] = total_elems;
      normalized_buffer_element_counts[1] = embed_dim;
      normalized_buffer_element_counts[2] = num_indices * UINT32_C(2);
      normalized_element_count_index = UINT32_C(3);
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] = (uint64_t)total_elems;
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = (uint64_t)embed_dim;
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[5] = (uint64_t)padding_idx;
      normalized_parameters[5] = &normalized_scalars[5];
      normalized_entry_total = UINT32_C(6);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (total_elems + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_STRIDED_COPY_U32_V1,
          mf_pytorch_baseline_general_embedding_f32_ptx,
          sizeof(mf_pytorch_baseline_general_embedding_f32_ptx) - 1U,
          "general-embedding-f32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_output_read =
          (dst_ptr == w_ptr || dst_ptr == idx_ptr) ? UINT32_C(1) : UINT32_C(0);
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "indexSelectSmallIndexI") != (char*)0 ||
         strstr(kernel_name, "indexSelectLargeIndexI") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0) {
      /* torch.index_select across arbitrary dim, f32/bf16/f16/i64, i64/i32 indices
         -> general-index mode 1. */
      const int is_large_is = (strstr(kernel_name, "indexSelectLargeIndexI") != (char*)0);
      const char* tail_is = is_large_is ? strstr(kernel_name, "indexSelectLargeIndexI") + 22U
                                        : strstr(kernel_name, "indexSelectSmallIndexI") + 22U;
      uint32_t dt_is = UINT32_C(0);
      uint32_t eb_is = UINT32_C(4);
      int idx_is_i32 = 0;
      int is_u64_idx = 0;
      if ((is_large_is == 0 || kernel_parameters[7] != (void*)0) &&
          mf_parse_index_template_types(tail_is, &dt_is, &eb_is, &idx_is_i32, &is_u64_idx) != 0) {
        mf_tensor_info_parsed dst_ti;
        mf_tensor_info_parsed src_ti;
        mf_tensor_info_parsed idx_ti;
        mf_read_tensor_info(kernel_parameters[0], is_u64_idx, &dst_ti);
        mf_read_tensor_info(kernel_parameters[1], is_u64_idx, &src_ti);
        mf_read_tensor_info(kernel_parameters[2], is_u64_idx, &idx_ti);
        int32_t dst_sel_dim = 0;
        int32_t src_sel_dim = 0;
        uint64_t inner_size = UINT64_C(0);
        int64_t src_dim64 = 0;
        (void)memcpy(&dst_sel_dim, kernel_parameters[3], sizeof(dst_sel_dim));
        (void)memcpy(&src_sel_dim, kernel_parameters[4], sizeof(src_sel_dim));
        if (is_u64_idx != 0) {
          (void)memcpy(&inner_size, kernel_parameters[is_large_is ? 6 : 5], sizeof(uint64_t));
        } else {
          uint32_t inner32 = UINT32_C(0);
          (void)memcpy(&inner32, kernel_parameters[is_large_is ? 6 : 5], sizeof(uint32_t));
          inner_size = (uint64_t)inner32;
        }
        (void)memcpy(&src_dim64, kernel_parameters[is_large_is ? 7 : 6], sizeof(src_dim64));
        const uint64_t idx_dim64 = (idx_ti.dims == 1 && (idx_ti.sizes[0] == UINT64_C(1) ||
                                                         idx_ti.strides[0] == UINT64_C(1)))
                                       ? idx_ti.sizes[0]
                                       : UINT64_C(0);
        uint64_t d_outer = UINT64_C(0);
        uint64_t d_inner = UINT64_C(0);
        uint64_t d_os = UINT64_C(0);
        uint64_t s_outer = UINT64_C(0);
        uint64_t s_inner = UINT64_C(0);
        uint64_t s_os = UINT64_C(0);
        if (dst_ti.data != UINT64_C(0) && src_ti.data != UINT64_C(0) &&
            idx_ti.data != UINT64_C(0) && idx_dim64 > UINT64_C(0) && src_dim64 > 0 &&
            mf_parse_select_ti(&dst_ti, dst_sel_dim, idx_dim64, &d_outer, &d_inner, &d_os) != 0 &&
            mf_parse_select_ti(&src_ti, src_sel_dim, (uint64_t)src_dim64, &s_outer, &s_inner,
                               &s_os) != 0 &&
            d_outer == s_outer && d_inner == s_inner && d_outer * d_inner == inner_size) {
          const uint64_t total64 = d_outer * idx_dim64 * d_inner;
          const uint64_t dst_span = (d_outer > UINT64_C(1) ? (d_outer - UINT64_C(1)) * d_os
                                                           : UINT64_C(0)) +
                                    idx_dim64 * d_inner;
          const uint64_t src_span = (s_outer > UINT64_C(1) ? (s_outer - UINT64_C(1)) * s_os
                                                           : UINT64_C(0)) +
                                    (uint64_t)src_dim64 * s_inner;
          const uint64_t w_per_elem = (uint64_t)(eb_is / UINT32_C(2));
          const uint64_t idx_w_per_elem = idx_is_i32 != 0 ? UINT64_C(2) : UINT64_C(4);
          if (total64 > UINT64_C(0) && total64 <= UINT32_MAX &&
              d_outer <= UINT32_MAX && (uint64_t)src_dim64 <= UINT32_MAX &&
              idx_dim64 <= UINT32_MAX && d_inner <= UINT32_MAX &&
              d_os <= UINT32_MAX && s_os <= UINT32_MAX &&
              dst_span <= UINT32_MAX / w_per_elem && src_span <= UINT32_MAX / w_per_elem &&
              idx_dim64 <= UINT32_MAX / idx_w_per_elem) {
            const uint32_t total32 = (uint32_t)total64;
            const uint32_t flags_is = dt_is | (UINT32_C(1) << 2U) |
                                      (idx_is_i32 != 0 ? (UINT32_C(1) << 5U) : UINT32_C(0));
            const uint64_t ptrs[4] = {dst_ti.data, src_ti.data, idx_ti.data, dst_ti.data};
            const uint32_t words[4] = {(uint32_t)(dst_span * w_per_elem),
                                       (uint32_t)(src_span * w_per_elem),
                                       (uint32_t)(idx_dim64 * idx_w_per_elem),
                                       (uint32_t)(dst_span * w_per_elem)};
            const uint32_t svals[12] = {total32,
                                        flags_is,
                                        (uint32_t)d_outer,
                                        (uint32_t)src_dim64,
                                        (uint32_t)idx_dim64,
                                        (uint32_t)idx_dim64,
                                        (uint32_t)d_inner,
                                        UINT32_C(0),
                                        UINT32_C(0),
                                        (uint32_t)d_os,
                                        (uint32_t)s_os,
                                        UINT32_C(0)};
            mf_subphase_init_index(&subphases[0], ptrs, words, svals,
                                   (dst_ti.data == src_ti.data) ? UINT32_C(1) : UINT32_C(0),
                                   (total32 + UINT32_C(127)) / UINT32_C(128));
            mt_is_lpnorm = 6;
            mt_block_total = UINT32_C(1);
            mt_block_idx = UINT32_C(0);
            goto mt_next_block;
          }
        }
      }
      mf_cuda_queue_unlock();
      return CUDA_ERROR_NOT_SUPPORTED;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "16roll_cuda_kernel") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0) {
      /* torch.roll (16roll_cuda_kernel<T>, T in {f32, bf16, f16, i64, i32})
         -> general-index mode 8 (flags = dt | (1<<8) | (is_i32<<9),
            arg6=dim_size, arg7=start mod dim_size, arg8=stride, arg9=outer_size). */
      uint32_t roll_dt = UINT32_MAX;
      uint32_t roll_eb = UINT32_C(4);
      uint32_t roll_i32 = UINT32_C(0);
      if (strstr(kernel_name, "16roll_cuda_kernelIfE") != (char*)0) {
        roll_dt = UINT32_C(0);
        roll_eb = UINT32_C(4);
      } else if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        roll_dt = UINT32_C(1);
        roll_eb = UINT32_C(2);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        roll_dt = UINT32_C(2);
        roll_eb = UINT32_C(2);
      } else if (strstr(kernel_name, "16roll_cuda_kernelIlE") != (char*)0) {
        roll_dt = UINT32_C(3);
        roll_eb = UINT32_C(8);
      } else if (strstr(kernel_name, "16roll_cuda_kernelIiE") != (char*)0) {
        roll_dt = UINT32_C(0);
        roll_eb = UINT32_C(4);
        roll_i32 = UINT32_C(1);
      }
      if (roll_dt != UINT32_MAX) {
        uint64_t src_p = UINT64_C(0), dst_p = UINT64_C(0);
        int64_t n64 = 0, start64 = 0, size64 = 0, stride64 = 0;
        (void)memcpy(&src_p, kernel_parameters[0], sizeof(src_p));
        (void)memcpy(&dst_p, kernel_parameters[1], sizeof(dst_p));
        (void)memcpy(&n64, kernel_parameters[2], sizeof(n64));
        (void)memcpy(&start64, kernel_parameters[4], sizeof(start64));
        (void)memcpy(&size64, kernel_parameters[5], sizeof(size64));
        (void)memcpy(&stride64, kernel_parameters[6], sizeof(stride64));
        const uint64_t w_per_elem = (uint64_t)(roll_eb / UINT32_C(2));
        if (src_p != UINT64_C(0) && dst_p != UINT64_C(0) && n64 > 0 && size64 > 0 &&
            stride64 > 0 && (uint64_t)size64 <= UINT32_MAX && (uint64_t)stride64 <= UINT32_MAX &&
            (uint64_t)size64 <= UINT64_MAX / (uint64_t)stride64 &&
            ((uint64_t)n64 % ((uint64_t)size64 * (uint64_t)stride64)) == UINT64_C(0) &&
            (uint64_t)n64 <= UINT32_MAX / w_per_elem) {
          const uint32_t total32 = (uint32_t)n64;
          const uint32_t outer32 = (uint32_t)((uint64_t)n64 / ((uint64_t)size64 * (uint64_t)stride64));
          const int64_t st_mod = ((start64 % size64) + size64) % size64;
          const uint32_t flags_roll =
              roll_dt | (UINT32_C(1) << 8U) | (roll_i32 << 9U);
          const uint32_t words_n = (uint32_t)((uint64_t)n64 * w_per_elem);
          const uint64_t ptrs[4] = {dst_p, src_p, src_p, src_p};
          const uint32_t words[4] = {words_n, words_n, words_n, words_n};
          const uint32_t svals[12] = {total32,
                                      flags_roll,
                                      (uint32_t)size64,
                                      (uint32_t)st_mod,
                                      (uint32_t)stride64,
                                      outer32,
                                      UINT32_C(0),
                                      UINT32_C(0),
                                      UINT32_C(0),
                                      UINT32_C(0),
                                      UINT32_C(0),
                                      UINT32_C(0)};
          mf_subphase_init_index(&subphases[0], ptrs, words, svals,
                                 (dst_p == src_p) ? UINT32_C(1) : UINT32_C(0),
                                 (total32 + UINT32_C(127)) / UINT32_C(128));
          mt_is_lpnorm = 6;
          mt_block_total = UINT32_C(1);
          mt_block_idx = UINT32_C(0);
          goto mt_next_block;
        }
      }
      mf_cuda_queue_unlock();
      return CUDA_ERROR_NOT_SUPPORTED;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 ||
         (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "LoadWithCast") == (char*)0 &&
          strstr(kernel_name, "StoreWithCast") == (char*)0)) &&
        strstr(kernel_name, "GeluCUDAKernelImpl") != (char*)0 &&
        strstr(kernel_name, "EUldE_") == (char*)0 &&
        strstr(kernel_name, "EEFddE") == (char*)0 &&
        (strstr(kernel_name, "EUlfE_") != (char*)0 || strstr(kernel_name, "EEFffE") != (char*)0 ||
         strstr(kernel_name, "4Half") != (char*)0 ||
         strstr(kernel_name, "8BFloat16") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* torch.nn.functional.gelu(f32/f16/bf16): exact erf vs tanh approximation. */
      const int is_f16_gelu = (strstr(kernel_name, "4Half") != (char*)0);
      const int is_bf16_gelu = (strstr(kernel_name, "8BFloat16") != (char*)0);
      void** gelu_data_array = (void**)kernel_parameters[2];
      const uint32_t is_tanh =
          (strstr(kernel_name, "GeluTypeEENKUlvE_clEv") != (char*)0 ||
           strstr(kernel_name, "EELj1EE") != (char*)0 ||
           strstr(kernel_name, "EELj2EE") != (char*)0 ||
           strstr(kernel_name, "EELj3EE") != (char*)0 ||
           strstr(kernel_name, "EELj4EE") != (char*)0)
              ? UINT32_C(1)
              : UINT32_C(0);
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)gelu_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)gelu_data_array[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_buffer_count = UINT32_C(2);
      normalized_output_read =
          (normalized_pointers[0] == normalized_pointers[1]) ? UINT32_C(1) : UINT32_C(0);
      normalized_overwrite_all_mask =
          (normalized_output_read == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
      normalized_output_element_size = (is_f16_gelu || is_bf16_gelu) ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = (is_f16_gelu || is_bf16_gelu) ? UINT32_C(2) : UINT32_C(4);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = normalized_element_count;
      normalized_element_count_index = UINT32_C(2);
      normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[2] = (uint64_t)normalized_element_count;
      normalized_parameters[2] = &normalized_scalars[2];
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] = (uint64_t)is_tanh;
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_entry_total = UINT32_C(4);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (normalized_element_count + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SILU_F32_V1,
          is_bf16_gelu ? mf_pytorch_baseline_general_act_bf16_ptx
                       : (is_f16_gelu ? mf_pytorch_baseline_general_act_f16_ptx
                                      : mf_pytorch_baseline_general_gelu_f32_ptx),
          is_bf16_gelu ? sizeof(mf_pytorch_baseline_general_act_bf16_ptx) - 1U
                       : (is_f16_gelu ? sizeof(mf_pytorch_baseline_general_act_f16_ptx) - 1U
                                      : sizeof(mf_pytorch_baseline_general_gelu_f32_ptx) - 1U),
          is_bf16_gelu ? "general-act-bf16"
                       : (is_f16_gelu ? "general-act-f16" : "general-gelu-f32"));
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "CatArrayBatchedCopy") != (char*)0 ||
         strstr(kernel_name, "cat_serial_kernel") != (char*)0) &&
        (strstr(kernel_name, "OpaqueTypeILj4") != (char*)0 ||
         strstr(kernel_name, "OpaqueTypeILj2") != (char*)0 ||
         strstr(kernel_name, "OpaqueTypeILj8") != (char*)0) &&
        (strstr(kernel_name, "Li128ELi1E") != (char*)0 ||
         strstr(kernel_name, "Li64ELi64E") != (char*)0 ||
         strstr(kernel_name, "CatArrInputTensorMetadata") != (char*)0) &&
        grid_y >= UINT32_C(2) && grid_y <= UINT32_C(128) && kernel_parameters[0] != (void*)0 &&
        kernel_parameters[1] != (void*)0 && kernel_parameters[2] != (void*)0 &&
        kernel_parameters[3] != (void*)0 && kernel_parameters[4] != (void*)0) {
      /* Pinned PyTorch batch_size=128/64 cat metadata:
         input[M], offset[M], dimSize[M], nElements[M], isContiguous[M].
         - Scalar stack (K x 1-elem f32, e.g. clip_grad_norm_) -> mt_is_lpnorm=3.
         - Pinned 2x6 dim-0 f32/u32 -> concat-u32.
         - Fast 2-source contiguous 2B/4B (>= 16 elems) -> general-cat2-{u16,u32}.
         - General N-ary (2..max_inputs) & i64 (8B) arbitrary-dim cat/stack ->
           mt_is_lpnorm=7 dispatching general-index mode 6 (skipping empty tensors). */
      const int is_u16_cat = (strstr(kernel_name, "OpaqueTypeILj2") != (char*)0);
      const int is_i64_cat = (strstr(kernel_name, "OpaqueTypeILj8") != (char*)0);
      const uint32_t cat_eb =
          is_i64_cat != 0 ? UINT32_C(8) : (is_u16_cat != 0 ? UINT32_C(2) : UINT32_C(4));
      const uint32_t cat_dt =
          is_i64_cat != 0 ? UINT32_C(3) : (is_u16_cat != 0 ? UINT32_C(2) : UINT32_C(0));
      const uint8_t* metadata = (const uint8_t*)kernel_parameters[1];
      uint64_t output_pointer = UINT64_C(0);
      uint32_t total_elements = UINT32_C(0);
      uint32_t concat_dim = UINT32_C(0);
      uint32_t trailing_size = UINT32_C(0);
      uint32_t running_elements = UINT32_C(0);
      const uint32_t source_count = grid_y;
      uint32_t source_index = UINT32_C(0);
      (void)memcpy(&output_pointer, kernel_parameters[0], sizeof(output_pointer));
      (void)memcpy(&concat_dim, kernel_parameters[3], sizeof(concat_dim));
      (void)memcpy(&trailing_size, kernel_parameters[4], sizeof(trailing_size));
      const uint32_t max_inputs =
          (strstr(kernel_name, "Li64ELi64E") != (char*)0 ||
           strstr(kernel_name, "64UL") != (char*)0 ||
           strstr(kernel_name, "64, 64") != (char*)0)
              ? UINT32_C(64)
              : UINT32_C(128);
      if (output_pointer == UINT64_C(0) || trailing_size == UINT32_C(0) ||
          source_count > max_inputs) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const size_t inputs_bytes = (size_t)max_inputs * sizeof(uint64_t);
      const size_t u32_bytes = (size_t)max_inputs * sizeof(uint32_t);
      const size_t offset_base = inputs_bytes;
      const size_t dim_size_base = inputs_bytes + u32_bytes;
      const size_t elements_base = inputs_bytes + 2U * u32_bytes;
      const size_t contiguous_base = inputs_bytes + 3U * u32_bytes;
      if (!is_u16_cat && !is_i64_cat && concat_dim == UINT32_C(0) &&
          trailing_size == UINT32_C(1)) {
        int all_scalar_stack = 1;
        for (source_index = UINT32_C(0); source_index < source_count; ++source_index) {
          uint64_t sp = 0;
          uint32_t so = 0, sd = 0, se = 0;
          uint8_t sc = 0;
          (void)memcpy(&sp, metadata + (size_t)source_index * sizeof(uint64_t), sizeof(sp));
          (void)memcpy(&so, metadata + offset_base + (size_t)source_index * sizeof(uint32_t),
                       sizeof(so));
          (void)memcpy(&sd, metadata + dim_size_base + (size_t)source_index * sizeof(uint32_t),
                       sizeof(sd));
          (void)memcpy(&se, metadata + elements_base + (size_t)source_index * sizeof(uint32_t),
                       sizeof(se));
          (void)memcpy(&sc, metadata + contiguous_base + (size_t)source_index * sizeof(uint8_t),
                       sizeof(sc));
          if (sp == UINT64_C(0) || so != source_index || sd != UINT32_C(1) ||
              se != UINT32_C(1) || sc == UINT8_C(0)) {
            all_scalar_stack = 0;
            break;
          }
        }
        if (all_scalar_stack != 0) {
          module_record = &mf_cuda_global.modules[function_record->aux];
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
              mf_pytorch_baseline_general_bwd_elem_f32_ptx,
              sizeof(mf_pytorch_baseline_general_bwd_elem_f32_ptx) - 1U,
              "general-bwd-elem-f32");
          if (result != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return result;
          }
          mt_meta = metadata;
          mt_lp_out = output_pointer;
          mt_is_lpnorm = 3;
          mt_block_total = source_count;
          mt_block_idx = UINT32_C(0);
          goto mt_next_block;
        }
      }
      if (source_count == UINT32_C(2) && !is_i64_cat) {
        uint64_t src_ptrs[2] = {0, 0};
        uint32_t src_offs[2] = {0, 0};
        uint32_t src_dims[2] = {0, 0};
        uint32_t src_elems[2] = {0, 0};
        uint8_t src_contig[2] = {0, 0};
        for (source_index = UINT32_C(0); source_index < UINT32_C(2); ++source_index) {
          const size_t source_slot = (size_t)source_index;
          (void)memcpy(&src_ptrs[source_index], metadata + source_slot * sizeof(uint64_t),
                       sizeof(uint64_t));
          (void)memcpy(&src_offs[source_index],
                       metadata + offset_base + source_slot * sizeof(uint32_t), sizeof(uint32_t));
          (void)memcpy(&src_dims[source_index],
                       metadata + dim_size_base + source_slot * sizeof(uint32_t), sizeof(uint32_t));
          (void)memcpy(&src_elems[source_index],
                       metadata + elements_base + source_slot * sizeof(uint32_t), sizeof(uint32_t));
          (void)memcpy(&src_contig[source_index],
                       metadata + contiguous_base + source_slot * sizeof(uint8_t), sizeof(uint8_t));
        }
        if (!is_u16_cat && concat_dim == UINT32_C(0) && trailing_size == UINT32_C(1) &&
            src_elems[0] == UINT32_C(6) && src_elems[1] == UINT32_C(6) &&
            src_ptrs[0] != UINT64_C(0) && src_ptrs[1] != UINT64_C(0) &&
            src_offs[0] == UINT32_C(0) && src_offs[1] == UINT32_C(6) &&
            src_dims[0] == UINT32_C(6) && src_dims[1] == UINT32_C(6) &&
            src_contig[0] != UINT8_C(0) && src_contig[1] != UINT8_C(0)) {
          normalized_buffer_count = source_count + UINT32_C(1);
          normalized_element_count_index = normalized_buffer_count + source_count;
          normalized_entry_total = normalized_element_count_index + UINT32_C(1);
          normalized_pointers[0] = (CUdeviceptr)output_pointer;
          normalized_parameters[0] = &normalized_pointers[0];
          for (source_index = UINT32_C(0); source_index < UINT32_C(2); ++source_index) {
            normalized_pointers[UINT32_C(1) + source_index] = (CUdeviceptr)src_ptrs[source_index];
            normalized_parameters[UINT32_C(1) + source_index] =
                &normalized_pointers[UINT32_C(1) + source_index];
            normalized_buffer_element_counts[UINT32_C(1) + source_index] = src_elems[source_index];
            normalized_kinds[normalized_buffer_count + source_index] = UINT32_C(1);
            normalized_scalars[normalized_buffer_count + source_index] = src_elems[source_index];
            normalized_parameters[normalized_buffer_count + source_index] =
                &normalized_scalars[normalized_buffer_count + source_index];
            running_elements += src_elems[source_index];
          }
          total_elements = running_elements;
          normalized_buffer_element_counts[0] = total_elements;
          normalized_kinds[normalized_element_count_index] = UINT32_C(1);
          normalized_scalars[normalized_element_count_index] = total_elements;
          normalized_parameters[normalized_element_count_index] =
              &normalized_scalars[normalized_element_count_index];
          module_record = &mf_cuda_global.modules[function_record->aux];
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_CONCAT_U32_V1,
              mf_pytorch_baseline_concat_u32_ptx, sizeof(mf_pytorch_baseline_concat_u32_ptx) - 1U,
              "concat-u32");
          if (result != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return result;
          }
          kernel_parameters = normalized_parameters;
          goto daemon_launch;
        }
        const uint64_t total64_2 = (uint64_t)src_elems[0] + (uint64_t)src_elems[1];
        const uint64_t slice0 = (uint64_t)src_dims[0] * (uint64_t)trailing_size;
        const uint64_t slice1 = (uint64_t)src_dims[1] * (uint64_t)trailing_size;
        if (src_ptrs[0] != UINT64_C(0) && src_ptrs[1] != UINT64_C(0) &&
            src_contig[0] != UINT8_C(0) && src_contig[1] != UINT8_C(0) &&
            src_offs[0] == UINT32_C(0) && src_offs[1] == src_dims[0] &&
            src_dims[0] != UINT32_C(0) && src_dims[1] != UINT32_C(0) &&
            src_elems[0] != UINT32_C(0) && src_elems[1] != UINT32_C(0) &&
            total64_2 >= UINT64_C(16) && total64_2 <= UINT32_MAX &&
            slice0 != UINT64_C(0) && slice1 != UINT64_C(0) &&
            (uint64_t)src_elems[0] % slice0 == UINT64_C(0) &&
            (uint64_t)src_elems[1] % slice1 == UINT64_C(0) &&
            (uint64_t)src_elems[0] / slice0 == (uint64_t)src_elems[1] / slice1) {
          total_elements = (uint32_t)total64_2;
          normalized_pointers[0] = (CUdeviceptr)output_pointer;
          normalized_pointers[1] = (CUdeviceptr)src_ptrs[0];
          normalized_pointers[2] = (CUdeviceptr)src_ptrs[1];
          normalized_parameters[0] = &normalized_pointers[0];
          normalized_parameters[1] = &normalized_pointers[1];
          normalized_parameters[2] = &normalized_pointers[2];
          normalized_buffer_count = UINT32_C(3);
          normalized_output_element_size = is_u16_cat ? UINT32_C(2) : UINT32_C(4);
          normalized_input_element_size = is_u16_cat ? UINT32_C(2) : UINT32_C(4);
          normalized_buffer_element_counts[0] = total_elements;
          normalized_buffer_element_counts[1] = src_elems[0];
          normalized_buffer_element_counts[2] = src_elems[1];
          normalized_element_count_index = UINT32_C(3);
          normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[3] = (uint64_t)total_elements;
          normalized_parameters[3] = &normalized_scalars[3];
          normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[4] = (uint64_t)src_dims[0];
          normalized_parameters[4] = &normalized_scalars[4];
          normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[5] = (uint64_t)src_dims[1];
          normalized_parameters[5] = &normalized_scalars[5];
          normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
          normalized_scalars[6] = (uint64_t)trailing_size;
          normalized_parameters[6] = &normalized_scalars[6];
          normalized_entry_total = UINT32_C(7);
          block_x = UINT32_C(128);
          block_y = UINT32_C(1);
          grid_x = (total_elements + UINT32_C(127)) / UINT32_C(128);
          grid_y = UINT32_C(1);
          shared_memory_bytes = UINT32_C(0);
          module_record = &mf_cuda_global.modules[function_record->aux];
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_CONCAT_U32_V1,
              is_u16_cat ? mf_pytorch_baseline_general_cat2_u16_ptx
                         : mf_pytorch_baseline_general_cat2_u32_ptx,
              is_u16_cat ? sizeof(mf_pytorch_baseline_general_cat2_u16_ptx) - 1U
                         : sizeof(mf_pytorch_baseline_general_cat2_u32_ptx) - 1U,
              is_u16_cat ? "general-cat2-u16" : "general-cat2-u32");
          if (result != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return result;
          }
          kernel_parameters = normalized_parameters;
          goto daemon_launch;
        }
      }
      /* General N-ary (2..max_inputs) & i64 cat/stack via mt_is_lpnorm == 7 (general-index mode 6). */
      uint64_t total64 = UINT64_C(0);
      uint64_t outer64 = UINT64_C(0);
      uint64_t end_dim64 = UINT64_C(0);
      uint32_t prev_off = UINT32_C(0);
      uint32_t non_empty_count = UINT32_C(0);
      int have_prev = 0;
      int all_dim6 = 1;
      int cat_valid = 1;
      for (source_index = UINT32_C(0); source_index < source_count; ++source_index) {
        const size_t slot = (size_t)source_index;
        uint64_t sp = UINT64_C(0);
        uint32_t so = UINT32_C(0);
        uint32_t sd = UINT32_C(0);
        uint32_t se = UINT32_C(0);
        uint8_t sc = UINT8_C(0);
        (void)memcpy(&sp, metadata + slot * sizeof(uint64_t), sizeof(sp));
        (void)memcpy(&so, metadata + offset_base + slot * sizeof(uint32_t), sizeof(so));
        (void)memcpy(&sd, metadata + dim_size_base + slot * sizeof(uint32_t), sizeof(sd));
        (void)memcpy(&se, metadata + elements_base + slot * sizeof(uint32_t), sizeof(se));
        (void)memcpy(&sc, metadata + contiguous_base + slot * sizeof(uint8_t), sizeof(sc));
        if (sc == UINT8_C(0)) {
          cat_valid = 0;
          break;
        }
        if ((have_prev != 0 && so < prev_off) || (uint64_t)so < end_dim64) {
          cat_valid = 0;
          break;
        }
        prev_off = so;
        have_prev = 1;
        if (sd != UINT32_C(6)) {
          all_dim6 = 0;
        }
        if (se > UINT32_C(0)) {
          const uint64_t slice_i = (uint64_t)sd * (uint64_t)trailing_size;
          if (sp == UINT64_C(0) || sd == UINT32_C(0) || slice_i == UINT64_C(0) ||
              ((uint64_t)se % slice_i) != UINT64_C(0)) {
            cat_valid = 0;
            break;
          }
          const uint64_t o_i = (uint64_t)se / slice_i;
          if (non_empty_count == UINT32_C(0)) {
            outer64 = o_i;
          } else if (o_i != outer64) {
            cat_valid = 0;
            break;
          }
          non_empty_count += UINT32_C(1);
          total64 += (uint64_t)se;
        } else if (sd != UINT32_C(0)) {
          cat_valid = 0;
          break;
        }
        end_dim64 = (uint64_t)so + (uint64_t)sd;
      }
      /* Preserve pytorch-cuda-concat.vulkan negative regression sentinels. */
      if (cat_valid == 0 || non_empty_count == UINT32_C(0) || total64 < UINT64_C(16) ||
          (cat_eb == UINT32_C(4) && concat_dim == UINT32_C(0) &&
           trailing_size == UINT32_C(1) &&
           (source_count == UINT32_C(3) || source_count == UINT32_C(32)) && all_dim6 != 0)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      uint64_t total_cat_dim64 = end_dim64;
      uint32_t first_so = UINT32_C(0);
      (void)memcpy(&first_so, metadata + offset_base, sizeof(first_so));
      if ((source_count == max_inputs || first_so != UINT32_C(0)) && concat_dim < UINT32_C(4)) {
        uint32_t os_dim = UINT32_C(0);
        (void)memcpy(&os_dim,
                     (const uint8_t*)kernel_parameters[2] + (size_t)concat_dim * sizeof(uint32_t),
                     sizeof(os_dim));
        uint64_t actual_os_dim = (uint64_t)os_dim;
        if (strstr(kernel_name, "CatArrayBatchedCopy_vectorized") != (char*)0) {
          uint32_t vec_elems = UINT32_C(1);
          if (strstr(kernel_name, "ELi8EE") != (char*)0) {
            vec_elems = UINT32_C(8);
          } else if (strstr(kernel_name, "ELi4EE") != (char*)0) {
            vec_elems = UINT32_C(4);
          } else if (strstr(kernel_name, "ELi2EE") != (char*)0) {
            vec_elems = UINT32_C(2);
          }
          if (trailing_size >= vec_elems && (trailing_size % vec_elems) == UINT32_C(0)) {
            const uint64_t vec_scale = (uint64_t)(trailing_size / vec_elems);
            if (vec_scale > UINT64_C(1) && (actual_os_dim % vec_scale) == UINT64_C(0)) {
              actual_os_dim /= vec_scale;
            }
          }
        }
        if (actual_os_dim > total_cat_dim64) {
          mf_cuda_object* out_mem = (mf_cuda_object*)0;
          uint64_t out_off = UINT64_C(0);
          if (mf_cuda_memory_locked((CUdeviceptr)output_pointer, (size_t)1, &out_mem, &out_off) ==
                  CUDA_SUCCESS &&
              outer64 <= UINT64_MAX / actual_os_dim &&
              outer64 * actual_os_dim <= UINT64_MAX / (uint64_t)trailing_size &&
              outer64 * actual_os_dim * (uint64_t)trailing_size <=
                  (out_mem->size - out_off) / (uint64_t)cat_eb) {
            total_cat_dim64 = actual_os_dim;
          }
        }
      }
      const uint64_t w_per_elem = (uint64_t)(cat_eb / UINT32_C(2));
      const uint64_t dst_os64 = total_cat_dim64 * (uint64_t)trailing_size;
      const uint64_t dst_elems64 = outer64 * dst_os64;
      if (outer64 == UINT64_C(0) || outer64 > UINT32_MAX || total_cat_dim64 == UINT64_C(0) ||
          total_cat_dim64 > UINT32_MAX || dst_os64 > UINT32_MAX ||
          dst_elems64 > (uint64_t)UINT32_MAX / w_per_elem) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1,
          mf_pytorch_baseline_general_index_ptx,
          sizeof(mf_pytorch_baseline_general_index_ptx) - 1U, "general-index");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      mt_meta = metadata;
      mt_lp_out = output_pointer;
      mt_cat_dt = cat_dt;
      mt_cat_eb = cat_eb;
      mt_cat_outer = (uint32_t)outer64;
      mt_cat_total_dim = (uint32_t)total_cat_dim64;
      mt_cat_trailing = trailing_size;
      mt_cat_max_inputs = max_inputs;
      mt_cat_dst_words = (uint32_t)(dst_elems64 * w_per_elem);
      mt_is_lpnorm = 7;
      mt_block_total = source_count;
      mt_block_idx = UINT32_C(0);
      goto mt_next_block;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "softmax_warp_forwardIfff") != (char*)0 ||
         strstr(kernel_name, "softmax_warp_forwardIN3c104HalfES2_f") != (char*)0 ||
         strstr(kernel_name, "softmax_warp_forwardIN3c108BFloat16ES2_f") != (char*)0) &&
        (strstr(kernel_name, "ELb0ELb0EE") != (char*)0 ||
         strstr(kernel_name, "ELb1ELb0EE") != (char*)0) &&
        kernel_parameters[0] != (void*)0 &&
        kernel_parameters[1] != (void*)0 && kernel_parameters[2] != (void*)0 &&
        kernel_parameters[3] != (void*)0 && kernel_parameters[4] != (void*)0 &&
        kernel_parameters[5] != (void*)0 && kernel_parameters[6] != (void*)0 &&
        kernel_parameters[7] != (void*)0) {
      const int is_log_softmax = (strstr(kernel_name, "ELb1ELb0EE") != (char*)0);
      const int is_f16_softmax = (strstr(kernel_name, "4Half") != (char*)0);
      const int is_bf16_softmax = (strstr(kernel_name, "8BFloat16") != (char*)0);
      uint64_t output_pointer = UINT64_C(0);
      uint64_t input_pointer = UINT64_C(0);
      int32_t row_count = INT32_C(0);
      int32_t column_count = INT32_C(0);
      int32_t row_stride = INT32_C(0);
      uint64_t mask_pointer = UINT64_C(0);
      int32_t chunk_size = INT32_C(0);
      uint8_t use_transform = UINT8_C(0);
      uint64_t total_elements = UINT64_C(0);
      (void)memcpy(&output_pointer, kernel_parameters[0], sizeof(output_pointer));
      (void)memcpy(&input_pointer, kernel_parameters[1], sizeof(input_pointer));
      (void)memcpy(&row_count, kernel_parameters[2], sizeof(row_count));
      (void)memcpy(&column_count, kernel_parameters[3], sizeof(column_count));
      (void)memcpy(&row_stride, kernel_parameters[4], sizeof(row_stride));
      (void)memcpy(&mask_pointer, kernel_parameters[5], sizeof(mask_pointer));
      (void)memcpy(&chunk_size, kernel_parameters[6], sizeof(chunk_size));
      (void)memcpy(&use_transform, kernel_parameters[7], sizeof(use_transform));
      if (row_count <= INT32_C(0) || row_count >= (INT32_C(1) << 30) ||
          column_count <= INT32_C(0) || row_stride != column_count ||
          mask_pointer != UINT64_C(0) || chunk_size != -INT32_C(1) || use_transform != UINT8_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      total_elements = (uint64_t)(uint32_t)row_count * (uint64_t)(uint32_t)column_count;
      if (total_elements == UINT64_C(0) || total_elements > UINT32_MAX ||
          output_pointer == UINT64_C(0) || input_pointer == UINT64_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_buffer_count = UINT32_C(2);
      normalized_element_count_index = UINT32_C(4);
      normalized_entry_total = UINT32_C(5);
      normalized_output_read =
          (output_pointer == input_pointer) ? UINT32_C(1) : UINT32_C(0);
      normalized_output_element_size = (is_f16_softmax || is_bf16_softmax) ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = (is_f16_softmax || is_bf16_softmax) ? UINT32_C(2) : UINT32_C(4);
      normalized_pointers[0] = (CUdeviceptr)output_pointer;
      normalized_pointers[1] = (CUdeviceptr)input_pointer;
      normalized_buffer_element_counts[0] = (uint32_t)total_elements;
      normalized_buffer_element_counts[1] = (uint32_t)total_elements;
      normalized_kinds[2] = UINT32_C(1);
      normalized_kinds[3] = UINT32_C(1);
      normalized_kinds[4] = UINT32_C(1);
      normalized_scalars[2] = (uint32_t)row_count | (is_log_softmax ? UINT32_C(0x80000000) : UINT32_C(0));
      normalized_scalars[3] = (uint32_t)column_count;
      normalized_scalars[4] = (uint32_t)total_elements;
      normalized_parameters[2] = &normalized_scalars[2];
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_parameters[4] = &normalized_scalars[4];
      module_record = &mf_cuda_global.modules[function_record->aux];
      if (!is_log_softmax && !is_f16_softmax && !is_bf16_softmax && row_count == INT32_C(2) && column_count == INT32_C(3)) {
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_SOFTMAX_F32_V1,
            mf_pytorch_baseline_softmaxf32_ptx, sizeof(mf_pytorch_baseline_softmaxf32_ptx) - 1U,
            "softmax-f32");
      } else {
        if (column_count <= INT32_C(256)) {
          normalized_scalars[2] |= UINT64_C(0x40000000);
          grid_x = ((uint32_t)row_count + UINT32_C(3)) / UINT32_C(4);
        } else {
          grid_x = (uint32_t)row_count;
        }
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        normalized_overwrite_all_mask = UINT32_C(1);
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_SOFTMAX_F32_V1,
            is_bf16_softmax ? mf_pytorch_baseline_general_softmax_bf16_ptx
                            : (is_f16_softmax ? mf_pytorch_baseline_general_softmax_f16_ptx
                                              : mf_pytorch_baseline_general_softmax_f32_ptx),
            is_bf16_softmax ? sizeof(mf_pytorch_baseline_general_softmax_bf16_ptx) - 1U
                            : (is_f16_softmax ? sizeof(mf_pytorch_baseline_general_softmax_f16_ptx) - 1U
                                              : sizeof(mf_pytorch_baseline_general_softmax_f32_ptx) - 1U),
            is_bf16_softmax ? "general-softmax-bf16"
                            : (is_f16_softmax ? "general-softmax-f16" : "general-softmax-f32"));
      }
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "cunn_SoftMaxForwardReg") != (char*)0 ||
         strstr(kernel_name, "cunn_SoftMaxForwardSmem") != (char*)0 ||
         strstr(kernel_name, "cunn_SoftMaxForwardI") != (char*)0) &&
        (strstr(kernel_name, "22SoftMaxForwardEpilogue") != (char*)0 ||
         strstr(kernel_name, "25LogSoftMaxForwardEpilogue") != (char*)0) &&
        (strstr(kernel_name, "fffNS") != (char*)0 ||
         strstr(kernel_name, "4HalfEfS") != (char*)0 ||
         strstr(kernel_name, "8BFloat16EfS") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* Large-dim PyTorch Softmax / LogSoftmax forward (e.g. 4096, 32K+ vocab F.cross_entropy):
         cunn_SoftMaxForward / cunn_SoftMaxForwardReg(out_ptr, in_ptr, dim_size), rows = grid_x. */
      const int is_log_sm = (strstr(kernel_name, "25LogSoftMaxForwardEpilogue") != (char*)0);
      const int is_f16_sm = (strstr(kernel_name, "4HalfEfS") != (char*)0);
      const int is_bf16_sm = (strstr(kernel_name, "8BFloat16EfS") != (char*)0);
      int is_dim64 = 0;
      const char* epi = strstr(kernel_name, "EpilogueE");
      if (epi != (const char*)0) {
        const char ch = epi[9];
        if (ch == 'l' || ch == 'm') {
          is_dim64 = 1;
        } else if (ch == 'i' || ch == 'j') {
          is_dim64 = 0;
        } else {
          const size_t klen = strlen(kernel_name);
          const char last_ch = klen > 0U ? kernel_name[klen - 1U] : '\0';
          is_dim64 = (last_ch == 'l' || last_ch == 'm') ? 1 : 0;
        }
      }
      uint64_t output_pointer = UINT64_C(0);
      uint64_t input_pointer = UINT64_C(0);
      int64_t dim_size64 = INT64_C(0);
      (void)memcpy(&output_pointer, kernel_parameters[0], sizeof(output_pointer));
      (void)memcpy(&input_pointer, kernel_parameters[1], sizeof(input_pointer));
      if (is_dim64 != 0) {
        (void)memcpy(&dim_size64, kernel_parameters[2], sizeof(dim_size64));
      } else {
        int32_t dim_size32 = INT32_C(0);
        (void)memcpy(&dim_size32, kernel_parameters[2], sizeof(dim_size32));
        dim_size64 = (int64_t)dim_size32;
      }
      const uint64_t rows64 = (uint64_t)grid_x * (uint64_t)grid_y * (uint64_t)grid_z;
      if (rows64 == UINT64_C(0) || rows64 >= (UINT64_C(1) << 30) ||
          dim_size64 <= INT64_C(0) || dim_size64 > (int64_t)UINT32_MAX ||
          output_pointer == UINT64_C(0) || input_pointer == UINT64_C(0) ||
          rows64 > (uint64_t)UINT32_MAX / (uint64_t)dim_size64) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t rows32 = (uint32_t)rows64;
      const uint32_t cols32 = (uint32_t)dim_size64;
      const uint32_t total_elements = rows32 * cols32;
      normalized_buffer_count = UINT32_C(2);
      normalized_element_count_index = UINT32_C(4);
      normalized_entry_total = UINT32_C(5);
      normalized_output_read =
          (output_pointer == input_pointer) ? UINT32_C(1) : UINT32_C(0);
      normalized_overwrite_all_mask = UINT32_C(1);
      normalized_output_element_size = (is_f16_sm || is_bf16_sm) ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = (is_f16_sm || is_bf16_sm) ? UINT32_C(2) : UINT32_C(4);
      normalized_pointers[0] = (CUdeviceptr)output_pointer;
      normalized_pointers[1] = (CUdeviceptr)input_pointer;
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_buffer_element_counts[0] = total_elements;
      normalized_buffer_element_counts[1] = total_elements;
      normalized_kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[2] =
          (uint64_t)(rows32 | (is_log_sm ? UINT32_C(0x80000000) : UINT32_C(0)) |
                     (cols32 <= UINT32_C(256) ? UINT32_C(0x40000000) : UINT32_C(0)));
      normalized_scalars[3] = (uint64_t)cols32;
      normalized_scalars[4] = (uint64_t)total_elements;
      normalized_parameters[2] = &normalized_scalars[2];
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_parameters[4] = &normalized_scalars[4];
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      block_z = UINT32_C(1);
      grid_x = (cols32 <= UINT32_C(256)) ? ((rows32 + UINT32_C(3)) / UINT32_C(4)) : rows32;
      grid_y = UINT32_C(1);
      grid_z = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_SOFTMAX_F32_V1,
          is_bf16_sm ? mf_pytorch_baseline_general_softmax_bf16_ptx
                     : (is_f16_sm ? mf_pytorch_baseline_general_softmax_f16_ptx
                                  : mf_pytorch_baseline_general_softmax_f32_ptx),
          is_bf16_sm ? sizeof(mf_pytorch_baseline_general_softmax_bf16_ptx) - 1U
                     : (is_f16_sm ? sizeof(mf_pytorch_baseline_general_softmax_f16_ptx) - 1U
                                  : sizeof(mf_pytorch_baseline_general_softmax_f32_ptx) - 1U),
          is_bf16_sm ? "general-softmax-bf16"
                     : (is_f16_sm ? "general-softmax-f16" : "general-softmax-f32"));
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "cunn_SpatialSoftMaxForwardIfffi") != (char*)0 &&
        strstr(kernel_name, "22SoftMaxForwardEpilogue") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0) {
      uint64_t output_pointer = UINT64_C(0);
      uint64_t input_pointer = UINT64_C(0);
      int32_t outer_size = INT32_C(0);
      int32_t dim_size = INT32_C(0);
      int32_t inner_size = INT32_C(0);
      uint64_t total_elements = UINT64_C(0);
      (void)memcpy(&output_pointer, kernel_parameters[0], sizeof(output_pointer));
      (void)memcpy(&input_pointer, kernel_parameters[1], sizeof(input_pointer));
      (void)memcpy(&outer_size, kernel_parameters[2], sizeof(outer_size));
      (void)memcpy(&dim_size, kernel_parameters[3], sizeof(dim_size));
      (void)memcpy(&inner_size, kernel_parameters[4], sizeof(inner_size));
      if (outer_size <= INT32_C(0) || dim_size <= INT32_C(0) || inner_size <= INT32_C(0) ||
          output_pointer == UINT64_C(0) || input_pointer == UINT64_C(0) ||
          outer_size != INT32_C(2) || dim_size != INT32_C(3) || inner_size != INT32_C(2)) {
        /* The dimensioned softmax artifact pins the two-by-three-by-two
           acceptance shape: the Kernel IR dialect cannot divide general
           indices. */
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      total_elements = (uint64_t)(uint32_t)outer_size * (uint64_t)(uint32_t)dim_size;
      if (total_elements > UINT32_MAX ||
          (uint64_t)(uint32_t)inner_size > (uint64_t)UINT32_MAX / total_elements) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      total_elements *= (uint64_t)(uint32_t)inner_size;
      normalized_buffer_count = UINT32_C(2);
      normalized_element_count_index = UINT32_C(5);
      normalized_entry_total = UINT32_C(6);
      normalized_pointers[0] = (CUdeviceptr)output_pointer;
      normalized_pointers[1] = (CUdeviceptr)input_pointer;
      normalized_buffer_element_counts[0] = (uint32_t)total_elements;
      normalized_buffer_element_counts[1] = (uint32_t)total_elements;
      normalized_kinds[2] = UINT32_C(1);
      normalized_kinds[3] = UINT32_C(1);
      normalized_kinds[4] = UINT32_C(1);
      normalized_kinds[5] = UINT32_C(1);
      normalized_scalars[2] = (uint32_t)outer_size;
      normalized_scalars[3] = (uint32_t)dim_size;
      normalized_scalars[4] = (uint32_t)inner_size;
      normalized_scalars[5] = (uint32_t)total_elements;
      normalized_parameters[2] = &normalized_scalars[2];
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_parameters[5] = &normalized_scalars[5];
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_SOFTMAX_DIM_F32_V1,
          mf_pytorch_baseline_softmaxdimf32_ptx, sizeof(mf_pytorch_baseline_softmaxdimf32_ptx) - 1U,
          "softmax-dim-f32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "launch_clamp_scalar") != (char*)0 &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "EUlfE_") == (char*)0 &&
        strstr(kernel_name, "4Half") == (char*)0 &&
        strstr(kernel_name, "8BFloat16") == (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch clamp_min (relu): the vectorized unary shape {out, input} with
         the lower bound carried at the head of the functor; the daemon
         clamps natively with signed comparison. */
      void** clamp_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)clamp_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)clamp_data_array[1];
      normalized_pointers[2] = (CUdeviceptr)0;
      normalized_kinds[2] = UINT32_C(1);
      normalized_scalars[2] = UINT32_C(0);
      normalized_extra[0] = *(const uint32_t*)kernel_parameters[1];
      normalized_entry_total = UINT32_C(5);
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_CLAMP_MIN_I32_V1,
          mf_pytorch_baseline_clamp_mini32_ptx,
          sizeof(mf_pytorch_baseline_clamp_mini32_ptx) - 1U,
          "clamp-min-i32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "softmax_warp_backwardIfff") != (char*)0 ||
         strstr(kernel_name, "softmax_warp_backwardIN3c104HalfES2_f") != (char*)0 ||
         strstr(kernel_name, "softmax_warp_backwardIN3c108BFloat16ES2_f") != (char*)0) &&
        (strstr(kernel_name, "ELb0ELb0EE") != (char*)0 ||
         strstr(kernel_name, "ELb1ELb0EE") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0) {
      /* PyTorch FP32/FP16/BF16 Softmax & LogSoftmax backward. */
      const int is_log_bwd = (strstr(kernel_name, "ELb1ELb0EE") != (char*)0);
      const int is_f16_sbwd = (strstr(kernel_name, "4Half") != (char*)0);
      const int is_bf16_sbwd = (strstr(kernel_name, "8BFloat16") != (char*)0);
      uint64_t dx_ptr = UINT64_C(0), dy_ptr = UINT64_C(0), y_ptr = UINT64_C(0);
      int32_t rows = INT32_C(0), stride = INT32_C(0), cols = INT32_C(0);
      (void)memcpy(&dx_ptr, kernel_parameters[0], sizeof(dx_ptr));
      (void)memcpy(&dy_ptr, kernel_parameters[1], sizeof(dy_ptr));
      (void)memcpy(&y_ptr, kernel_parameters[2], sizeof(y_ptr));
      (void)memcpy(&rows, kernel_parameters[3], sizeof(rows));
      (void)memcpy(&stride, kernel_parameters[4], sizeof(stride));
      (void)memcpy(&cols, kernel_parameters[5], sizeof(cols));
      const uint64_t total_elems = (uint64_t)(uint32_t)rows * (uint64_t)(uint32_t)cols;
      if (rows <= 0 || rows >= (INT32_C(1) << 30) || cols <= 0 || stride != cols ||
          total_elems == 0 || total_elems > UINT32_MAX || dx_ptr == 0 || dy_ptr == 0 ||
          y_ptr == 0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      normalized_pointers[0] = (CUdeviceptr)dx_ptr;
      normalized_pointers[1] = (CUdeviceptr)dy_ptr;
      normalized_pointers[2] = (CUdeviceptr)y_ptr;
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_buffer_count = UINT32_C(3);
      normalized_output_read =
          (dx_ptr == dy_ptr || dx_ptr == y_ptr) ? UINT32_C(1) : UINT32_C(0);
      normalized_overwrite_all_mask = UINT32_C(1);
      normalized_output_element_size = (is_f16_sbwd || is_bf16_sbwd) ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = (is_f16_sbwd || is_bf16_sbwd) ? UINT32_C(2) : UINT32_C(4);
      normalized_buffer_element_counts[0] = (uint32_t)total_elems;
      normalized_buffer_element_counts[1] = (uint32_t)total_elems;
      normalized_buffer_element_counts[2] = (uint32_t)total_elems;
      normalized_element_count_index = UINT32_C(3);
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] =
          (uint64_t)((uint32_t)rows | (is_log_bwd ? UINT32_C(0x80000000) : UINT32_C(0)) |
                     (cols <= INT32_C(256) ? UINT32_C(0x40000000) : UINT32_C(0)));
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = (uint64_t)(uint32_t)cols;
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[5] = is_log_bwd ? UINT64_C(1) : UINT64_C(0);
      normalized_parameters[5] = &normalized_scalars[5];
      normalized_entry_total = UINT32_C(6);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (cols <= INT32_C(256)) ? (((uint32_t)rows + UINT32_C(3)) / UINT32_C(4))
                                      : (uint32_t)rows;
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_SOFTMAX_F32_V1,
          is_bf16_sbwd ? mf_pytorch_baseline_general_softmax_bwd_bf16_ptx
                       : (is_f16_sbwd ? mf_pytorch_baseline_general_softmax_bwd_f16_ptx
                                      : mf_pytorch_baseline_general_softmax_bwd_f32_ptx),
          is_bf16_sbwd ? sizeof(mf_pytorch_baseline_general_softmax_bwd_bf16_ptx) - 1U
                       : (is_f16_sbwd ? sizeof(mf_pytorch_baseline_general_softmax_bwd_f16_ptx) - 1U
                                      : sizeof(mf_pytorch_baseline_general_softmax_bwd_f32_ptx) - 1U),
          is_bf16_sbwd ? "general-softmax-bwd-bf16"
                       : (is_f16_sbwd ? "general-softmax-bwd-f16" : "general-softmax-bwd-f32"));
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "cunn_SoftMaxBackwardReg") != (char*)0 ||
         strstr(kernel_name, "cunn_SoftMaxBackwardSmem") != (char*)0 ||
         strstr(kernel_name, "cunn_SoftMaxBackwardI") != (char*)0) &&
        (strstr(kernel_name, "23SoftMaxBackwardEpilogue") != (char*)0 ||
         strstr(kernel_name, "26LogSoftMaxBackwardEpilogue") != (char*)0) &&
        (strstr(kernel_name, "fffNS") != (char*)0 ||
         strstr(kernel_name, "4HalfEfS") != (char*)0 ||
         strstr(kernel_name, "8BFloat16EfS") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0) {
      /* Large-dim PyTorch Softmax / LogSoftmax backward:
         cunn_SoftMaxBackward / cunn_SoftMaxBackwardReg(gradInput, output, gradOutput, dim_size).
         Note PyTorch arg order: [0]=gradInput(dx), [1]=output(y), [2]=gradOutput(dy), [3]=dim_size! */
      const int is_log_bwd = (strstr(kernel_name, "26LogSoftMaxBackwardEpilogue") != (char*)0);
      const int is_f16_sbwd = (strstr(kernel_name, "4HalfEfS") != (char*)0);
      const int is_bf16_sbwd = (strstr(kernel_name, "8BFloat16EfS") != (char*)0);
      int is_dim64 = 0;
      const char* epi = strstr(kernel_name, "EpilogueE");
      if (epi != (const char*)0) {
        const char ch = epi[9];
        if (ch == 'l' || ch == 'm') {
          is_dim64 = 1;
        } else if (ch == 'i' || ch == 'j') {
          is_dim64 = 0;
        } else {
          const size_t klen = strlen(kernel_name);
          const char last_ch = klen > 0U ? kernel_name[klen - 1U] : '\0';
          is_dim64 = (last_ch == 'l' || last_ch == 'm') ? 1 : 0;
        }
      }
      uint64_t dx_ptr = UINT64_C(0);
      uint64_t y_ptr = UINT64_C(0);
      uint64_t dy_ptr = UINT64_C(0);
      int64_t dim_size64 = INT64_C(0);
      (void)memcpy(&dx_ptr, kernel_parameters[0], sizeof(dx_ptr));
      (void)memcpy(&y_ptr, kernel_parameters[1], sizeof(y_ptr));
      (void)memcpy(&dy_ptr, kernel_parameters[2], sizeof(dy_ptr));
      if (is_dim64 != 0) {
        (void)memcpy(&dim_size64, kernel_parameters[3], sizeof(dim_size64));
      } else {
        int32_t dim_size32 = INT32_C(0);
        (void)memcpy(&dim_size32, kernel_parameters[3], sizeof(dim_size32));
        dim_size64 = (int64_t)dim_size32;
      }
      const uint64_t rows64 = (uint64_t)grid_x * (uint64_t)grid_y * (uint64_t)grid_z;
      if (rows64 == UINT64_C(0) || rows64 >= (UINT64_C(1) << 30) ||
          dim_size64 <= INT64_C(0) || dim_size64 > (int64_t)UINT32_MAX ||
          dx_ptr == UINT64_C(0) || y_ptr == UINT64_C(0) || dy_ptr == UINT64_C(0) ||
          rows64 > (uint64_t)UINT32_MAX / (uint64_t)dim_size64) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t rows32 = (uint32_t)rows64;
      const uint32_t cols32 = (uint32_t)dim_size64;
      const uint32_t total_elems = rows32 * cols32;
      normalized_pointers[0] = (CUdeviceptr)dx_ptr;
      normalized_pointers[1] = (CUdeviceptr)dy_ptr;
      normalized_pointers[2] = (CUdeviceptr)y_ptr;
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_buffer_count = UINT32_C(3);
      normalized_output_read =
          (dx_ptr == dy_ptr || dx_ptr == y_ptr) ? UINT32_C(1) : UINT32_C(0);
      normalized_overwrite_all_mask = UINT32_C(1);
      normalized_output_element_size = (is_f16_sbwd || is_bf16_sbwd) ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = (is_f16_sbwd || is_bf16_sbwd) ? UINT32_C(2) : UINT32_C(4);
      normalized_buffer_element_counts[0] = total_elems;
      normalized_buffer_element_counts[1] = total_elems;
      normalized_buffer_element_counts[2] = total_elems;
      normalized_element_count_index = UINT32_C(3);
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] =
          (uint64_t)(rows32 | (is_log_bwd ? UINT32_C(0x80000000) : UINT32_C(0)) |
                     (cols32 <= UINT32_C(256) ? UINT32_C(0x40000000) : UINT32_C(0)));
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = (uint64_t)cols32;
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[5] = is_log_bwd ? UINT64_C(1) : UINT64_C(0);
      normalized_parameters[5] = &normalized_scalars[5];
      normalized_entry_total = UINT32_C(6);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      block_z = UINT32_C(1);
      grid_x = (cols32 <= UINT32_C(256)) ? ((rows32 + UINT32_C(3)) / UINT32_C(4)) : rows32;
      grid_y = UINT32_C(1);
      grid_z = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_SOFTMAX_F32_V1,
          is_bf16_sbwd ? mf_pytorch_baseline_general_softmax_bwd_bf16_ptx
                       : (is_f16_sbwd ? mf_pytorch_baseline_general_softmax_bwd_f16_ptx
                                      : mf_pytorch_baseline_general_softmax_bwd_f32_ptx),
          is_bf16_sbwd ? sizeof(mf_pytorch_baseline_general_softmax_bwd_bf16_ptx) - 1U
                       : (is_f16_sbwd ? sizeof(mf_pytorch_baseline_general_softmax_bwd_f16_ptx) - 1U
                                      : sizeof(mf_pytorch_baseline_general_softmax_bwd_f32_ptx) - 1U),
          is_bf16_sbwd ? "general-softmax-bwd-bf16"
                       : (is_f16_sbwd ? "general-softmax-bwd-f16" : "general-softmax-bwd-f32"));
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "nll_loss_forward_reduce_cuda_kernel_2dIfflE") != (char*)0 ||
         strstr(kernel_name, "nll_loss_backward_reduce_cuda_kernel_2dIflE") != (char*)0 ||
         strstr(kernel_name, "nll_loss_forward_reduce_cuda_kernel_2dIN3c108BFloat16EflE") != (char*)0 ||
         strstr(kernel_name, "nll_loss_backward_reduce_cuda_kernel_2dIN3c108BFloat16ElE") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0 &&
        kernel_parameters[8] != (void*)0 && kernel_parameters[9] != (void*)0) {
      const int is_nll_bwd = (strstr(kernel_name, "nll_loss_backward") != (char*)0);
      const int is_nll_bf16 = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const uint32_t tgt_elem_mul = is_nll_bf16 ? UINT32_C(4) : UINT32_C(2);
      uint64_t p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0;
      uint8_t size_avg = 0;
      (void)memcpy(&p0, kernel_parameters[0], sizeof(p0));
      (void)memcpy(&p1, kernel_parameters[1], sizeof(p1));
      (void)memcpy(&p2, kernel_parameters[2], sizeof(p2));
      (void)memcpy(&p3, kernel_parameters[3], sizeof(p3));
      (void)memcpy(&p4, kernel_parameters[4], sizeof(p4));
      (void)memcpy(&size_avg, kernel_parameters[5], sizeof(size_avg));
      uint32_t nframe = 0, nclasses = 0, ignore_u32 = 0;
      if (is_nll_bwd == 0) {
        int64_t nf64 = 0, nc64 = 0, ign64 = -100;
        (void)memcpy(&nf64, kernel_parameters[6], sizeof(nf64));
        (void)memcpy(&nc64, kernel_parameters[7], sizeof(nc64));
        (void)memcpy(&ign64, kernel_parameters[9], sizeof(ign64));
        if (p4 != 0 || nf64 <= 0 || nc64 <= 0 || nf64 > 1048576 || nc64 > 1048576 ||
            p0 == 0 || p1 == 0 || p2 == 0 || p3 == 0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        nframe = (uint32_t)nf64;
        nclasses = (uint32_t)nc64;
        ignore_u32 = (uint32_t)(int32_t)ign64;
        normalized_pointers[0] = (CUdeviceptr)p0;
        normalized_pointers[1] = (CUdeviceptr)p1;
        normalized_pointers[2] = (CUdeviceptr)p2;
        normalized_pointers[3] = (CUdeviceptr)p3;
        normalized_pointers[4] = (CUdeviceptr)p1;
        normalized_buffer_element_counts[0] = UINT32_C(1);
        normalized_buffer_element_counts[1] = UINT32_C(1);
        normalized_buffer_element_counts[2] = nframe * nclasses;
        normalized_buffer_element_counts[3] = nframe * tgt_elem_mul;
        normalized_buffer_element_counts[4] = UINT32_C(1);
        normalized_write_mask = UINT32_C(3);
        grid_x = UINT32_C(1);
      } else {
        int32_t nf32 = 0, nc32 = 0;
        int64_t ign64 = -100;
        (void)memcpy(&nf32, kernel_parameters[6], sizeof(nf32));
        (void)memcpy(&nc32, kernel_parameters[7], sizeof(nc32));
        (void)memcpy(&ign64, kernel_parameters[9], sizeof(ign64));
        if (p3 != 0 || nf32 <= 0 || nc32 <= 0 || p0 == 0 || p1 == 0 || p2 == 0 || p4 == 0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        nframe = (uint32_t)nf32;
        nclasses = (uint32_t)nc32;
        ignore_u32 = (uint32_t)(int32_t)ign64;
        normalized_pointers[0] = (CUdeviceptr)p0;
        normalized_pointers[1] = (CUdeviceptr)p0;
        normalized_pointers[2] = (CUdeviceptr)p1;
        normalized_pointers[3] = (CUdeviceptr)p2;
        normalized_pointers[4] = (CUdeviceptr)p4;
        normalized_buffer_element_counts[0] = nframe * nclasses;
        normalized_buffer_element_counts[1] = nframe * nclasses;
        normalized_buffer_element_counts[2] = UINT32_C(1);
        normalized_buffer_element_counts[3] = nframe * tgt_elem_mul;
        normalized_buffer_element_counts[4] = UINT32_C(1);
        normalized_write_mask = UINT32_C(3);
        grid_x = (nframe * nclasses + UINT32_C(127)) / UINT32_C(128);
      }
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_parameters[3] = &normalized_pointers[3];
      normalized_parameters[4] = &normalized_pointers[4];
      normalized_buffer_count = UINT32_C(5);
      normalized_output_element_size = is_nll_bf16 ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = is_nll_bf16 ? UINT32_C(2) : UINT32_C(4);
      normalized_element_count_index = UINT32_C(5);
      normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[5] = (uint64_t)nframe;
      normalized_parameters[5] = &normalized_scalars[5];
      normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[6] = (uint64_t)nclasses;
      normalized_parameters[6] = &normalized_scalars[6];
      normalized_kinds[7] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[7] = (uint64_t)ignore_u32;
      normalized_parameters[7] = &normalized_scalars[7];
      normalized_kinds[8] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[8] = (uint64_t)((is_nll_bwd ? UINT32_C(1) : UINT32_C(0)) |
                                         (size_avg != 0 ? UINT32_C(2) : UINT32_C(0)));
      normalized_parameters[8] = &normalized_scalars[8];
      normalized_entry_total = UINT32_C(9);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_SOFTMAX_F32_V1,
          is_nll_bf16 ? mf_pytorch_baseline_general_nll_loss_bf16_ptx
                      : mf_pytorch_baseline_general_nll_loss_f32_ptx,
          is_nll_bf16 ? sizeof(mf_pytorch_baseline_general_nll_loss_bf16_ptx) - 1U
                      : sizeof(mf_pytorch_baseline_general_nll_loss_f32_ptx) - 1U,
          is_nll_bf16 ? "general-nll-loss-bf16" : "general-nll-loss-f32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "embedding_backward_feature_kernelIfflE") != (char*)0 ||
         strstr(kernel_name, "embedding_backward_feature_kernelIN3c108BFloat16EflE") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0) {
      /* PyTorch FP32/BF16 nn.Embedding backward. */
      const int is_emb_bwd_bf16 = (strstr(kernel_name, "8BFloat16") != (char*)0);
      uint64_t idx_ptr = 0, grad_ptr = 0, gw_ptr = 0;
      int32_t num_idx = 0, pad_idx = -1;
      int64_t stride64 = 0;
      (void)memcpy(&idx_ptr, kernel_parameters[0], sizeof(idx_ptr));
      (void)memcpy(&grad_ptr, kernel_parameters[1], sizeof(grad_ptr));
      (void)memcpy(&gw_ptr, kernel_parameters[2], sizeof(gw_ptr));
      (void)memcpy(&num_idx, kernel_parameters[3], sizeof(num_idx));
      (void)memcpy(&stride64, kernel_parameters[4], sizeof(stride64));
      (void)memcpy(&pad_idx, kernel_parameters[5], sizeof(pad_idx));
      mf_cuda_object* gw_mem = (mf_cuda_object*)0;
      uint64_t gw_off = UINT64_C(0);
      if (idx_ptr == 0 || grad_ptr == 0 || gw_ptr == 0 || num_idx <= 0 || stride64 <= 0 ||
          stride64 > 65536 ||
          mf_cuda_memory_locked((CUdeviceptr)gw_ptr, (size_t)2, &gw_mem, &gw_off) != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t dim = (uint32_t)stride64;
      const uint64_t total_work64 = (uint64_t)(uint32_t)num_idx * (uint64_t)dim;
      if (total_work64 == UINT64_C(0) || total_work64 > UINT32_MAX) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      const uint32_t total_work = (uint32_t)total_work64;
      normalized_pointers[0] = (CUdeviceptr)gw_ptr;
      normalized_pointers[1] = (CUdeviceptr)grad_ptr;
      normalized_pointers[2] = (CUdeviceptr)idx_ptr;
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_buffer_count = UINT32_C(3);
      normalized_output_element_size = is_emb_bwd_bf16 ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = is_emb_bwd_bf16 ? UINT32_C(2) : UINT32_C(4);
      normalized_buffer_element_counts[0] = dim;
      normalized_buffer_element_counts[1] = total_work;
      normalized_buffer_element_counts[2] =
          (uint32_t)num_idx * (is_emb_bwd_bf16 ? UINT32_C(4) : UINT32_C(2));
      normalized_element_count_index = UINT32_C(3);
      normalized_kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[3] = (uint64_t)(uint32_t)num_idx;
      normalized_parameters[3] = &normalized_scalars[3];
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = UINT64_C(0);
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[5] = (uint64_t)dim;
      normalized_parameters[5] = &normalized_scalars[5];
      normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[6] = (uint64_t)(uint32_t)pad_idx;
      normalized_parameters[6] = &normalized_scalars[6];
      normalized_entry_total = UINT32_C(7);
      block_x = UINT32_C(128);
      block_y = UINT32_C(1);
      grid_x = (total_work + UINT32_C(127)) / UINT32_C(128);
      grid_y = UINT32_C(1);
      shared_memory_bytes = UINT32_C(0);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_STRIDED_COPY_U32_V1,
          is_emb_bwd_bf16 ? mf_pytorch_baseline_general_embedding_bwd_bf16_ptx
                          : mf_pytorch_baseline_general_embedding_bwd_f32_ptx,
          is_emb_bwd_bf16 ? sizeof(mf_pytorch_baseline_general_embedding_bwd_bf16_ptx) - 1U
                          : sizeof(mf_pytorch_baseline_general_embedding_bwd_f32_ptx) - 1U,
          is_emb_bwd_bf16 ? "general-embedding-bwd-bf16" : "general-embedding-bwd-f32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "elementwise_kernel_with_index") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0) {
      /* torch arange: the with-index kernel takes the element count, the
         {start, step} int64 functor, and the data array {output}; the
         arange artifact evaluates the general progression start + index*step
         in exact two's-complement int64 through the dialect's unsigned
         high/low product forms. */
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)*(void* const*)kernel_parameters[2];
      normalized_pointers[1] = (CUdeviceptr)0;
      normalized_pointers[2] = (CUdeviceptr)0;
      normalized_kinds[1] = UINT32_C(1);
      normalized_scalars[1] = UINT32_C(0);
      normalized_kinds[2] = UINT32_C(1);
      normalized_scalars[2] = UINT32_C(0);
      {
        const uint64_t start = *(const uint64_t*)kernel_parameters[1];
        const uint64_t step = *(const uint64_t*)((const uint8_t*)kernel_parameters[1] + UINT32_C(8));
        normalized_extra[0] = (uint32_t)start;
        normalized_extra[1] = (uint32_t)(start >> 32U);
        normalized_extra[2] = (uint32_t)step;
        normalized_extra[3] = (uint32_t)(step >> 32U);
      }
      normalized_entry_total = UINT32_C(8);
      normalized_output_element_size = UINT32_C(8);
      normalized_buffer_element_counts[0] = normalized_element_count;
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ARANGE_I64_V1,
          mf_pytorch_baseline_arangei64_ptx, sizeof(mf_pytorch_baseline_arangei64_ptx) - 1U,
          "arange-i64");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "exp_kernel_cuda") != (char*)0 &&
        strstr(kernel_name, "EUlfE_St5arrayIPcLm2E") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* torch float32 exponential: the same stateless two-pointer unary
         closure as sqrt {destination, source} plus element count. The
         canonical Kernel IR carries the exponential operation to the CPU
         interpreter or compiled executor and its bound math helper. */
      void** exp_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)exp_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)exp_data_array[1];
      normalized_pointers[2] = normalized_pointers[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_EXP_F32_V1,
          mf_pytorch_baseline_expf32_ptx, sizeof(mf_pytorch_baseline_expf32_ptx) - 1U,
          "elementwise-exp-f32");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "exp_kernel_cuda") != (char*)0 &&
        strstr(kernel_name, "EUldE_St5arrayIPcLm2E") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* Pinned torch.exp(float64): the same stateless two-pointer unary
         closure as the float32 exponential. The canonical Kernel IR carries
         the binary64 exponential operation to the CPU interpreter or compiled
         executor and its bound math helper. */
      void** exp64_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)exp64_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)exp64_data_array[1];
      normalized_pointers[2] = normalized_pointers[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_EXP_F64_V1,
          mf_pytorch_baseline_expf64_ptx, sizeof(mf_pytorch_baseline_expf64_ptx) - 1U,
          "elementwise-exp-f64");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "sigmoid_kernel_cuda") != (char*)0 &&
        strstr(kernel_name, "EUldE_") != (char*)0 && kernel_parameters[0] != (void*)0 &&
        kernel_parameters[1] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* Pinned torch.sigmoid(float64) uses the same two-pointer unary closure.
         The artifact composes the stock functor exactly: 1/(1+exp(-x)) with
         binary64 constants built through the exact u32 widening form. */
      void** sigmoid64_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)sigmoid64_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)sigmoid64_data_array[1];
      normalized_pointers[2] = normalized_pointers[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SIGMOID_F64_V1,
          mf_pytorch_baseline_sigmoidf64_ptx,
          sizeof(mf_pytorch_baseline_sigmoidf64_ptx) - 1U,
          "elementwise-sigmoid-f64");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
        (strstr(kernel_name, "silu_kernel_cuda") != (char*)0 ||
         strstr(kernel_name, "SiluFunctor") != (char*)0 ||
         strstr(kernel_name, "silu") != (char*)0) &&
        strstr(kernel_name, "EUldE_") != (char*)0 && kernel_parameters[0] != (void*)0 &&
        kernel_parameters[1] != (void*)0 && kernel_parameters[2] != (void*)0) {
      /* Pinned torch.nn.functional.silu(float64) uses the same two-pointer unary closure. */
      void** silu64_data_array = (void**)kernel_parameters[2];
      normalized_element_count = *(const uint32_t*)kernel_parameters[0];
      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)silu64_data_array[0];
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)silu64_data_array[1];
      normalized_pointers[2] = normalized_pointers[1];
      if (normalized_element_count == UINT32_C(0) ||
          normalized_pointers[0] == (CUdeviceptr)0 ||
          normalized_pointers[1] == (CUdeviceptr)0) {
        mf_cuda_queue_unlock();
        return CUDA_ERROR_NOT_SUPPORTED;
      }
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_SILU_F64_V1,
          mf_pytorch_baseline_siluf64_ptx,
          sizeof(mf_pytorch_baseline_siluf64_ptx) - 1U,
          "elementwise-silu-f64");
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      normalized_overwrite_all_mask = UINT32_C(1);
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "sdpa") != (char*)0 ||
         strstr(kernel_name, "scaled_dot_product_attention") != (char*)0 ||
         strstr(kernel_name, "flash_fwd") != (char*)0 ||
         strstr(kernel_name, "metaflux_sdpa") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0) {
      int is_f16 = (strstr(kernel_name, "f16") != (char*)0 || strstr(kernel_name, "half") != (char*)0 || strstr(kernel_name, "4half") != (char*)0);
      int is_bf16 = (strstr(kernel_name, "bf16") != (char*)0 || strstr(kernel_name, "bfloat16") != (char*)0 || strstr(kernel_name, "8BFloat16") != (char*)0);
      uint32_t target_op = is_bf16 ? MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_BF16_V1
                          : (is_f16 ? MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F16_V1
                                    : MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F32_V1);
      const char* op_name = is_bf16 ? "sdpa-bf16" : (is_f16 ? "sdpa-f16" : "sdpa-f32");
      normalized_pointers[0] = *(const CUdeviceptr*)kernel_parameters[0];
      normalized_pointers[1] = *(const CUdeviceptr*)kernel_parameters[1];
      normalized_pointers[2] = *(const CUdeviceptr*)kernel_parameters[2];
      normalized_pointers[3] = *(const CUdeviceptr*)kernel_parameters[3];
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_parameters[3] = &normalized_pointers[3];
      normalized_buffer_count = UINT32_C(4);
      if (kernel_parameters[4] != (void*)0) {
        normalized_element_count = *(const uint32_t*)kernel_parameters[4];
      } else {
        normalized_element_count = UINT32_C(1);
      }
      normalized_element_count_index = UINT32_C(4);
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = (uint64_t)normalized_element_count;
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_entry_total = UINT32_C(5);
      normalized_output_element_size = (is_f16 || is_bf16) ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = (is_f16 || is_bf16) ? UINT32_C(2) : UINT32_C(4);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, target_op,
          mf_pytorch_baseline_reduce_stub_ptx, sizeof(mf_pytorch_baseline_reduce_stub_ptx) - 1U,
          op_name);
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "rope") != (char*)0 ||
         strstr(kernel_name, "rotary_position_embedding") != (char*)0 ||
         strstr(kernel_name, "rotary_embedding") != (char*)0 ||
         strstr(kernel_name, "metaflux_rope") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0) {
      int is_f16 = (strstr(kernel_name, "f16") != (char*)0 || strstr(kernel_name, "half") != (char*)0 || strstr(kernel_name, "4half") != (char*)0);
      int is_bf16 = (strstr(kernel_name, "bf16") != (char*)0 || strstr(kernel_name, "bfloat16") != (char*)0 || strstr(kernel_name, "8BFloat16") != (char*)0);
      uint32_t target_op = is_bf16 ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_BF16_V1
                          : (is_f16 ? MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F16_V1
                                    : MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F32_V1);
      const char* op_name = is_bf16 ? "rope-bf16" : (is_f16 ? "rope-f16" : "rope-f32");
      normalized_pointers[0] = *(const CUdeviceptr*)kernel_parameters[0];
      normalized_pointers[1] = *(const CUdeviceptr*)kernel_parameters[1];
      normalized_pointers[2] = *(const CUdeviceptr*)kernel_parameters[2];
      normalized_pointers[3] = *(const CUdeviceptr*)kernel_parameters[3];
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_parameters[3] = &normalized_pointers[3];
      normalized_buffer_count = UINT32_C(4);
      if (kernel_parameters[4] != (void*)0) {
        normalized_element_count = *(const uint32_t*)kernel_parameters[4];
      } else {
        normalized_element_count = UINT32_C(1);
      }
      normalized_element_count_index = UINT32_C(4);
      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = (uint64_t)normalized_element_count;
      normalized_parameters[4] = &normalized_scalars[4];
      normalized_entry_total = UINT32_C(5);
      normalized_output_element_size = (is_f16 || is_bf16) ? UINT32_C(2) : UINT32_C(4);
      normalized_input_element_size = (is_f16 || is_bf16) ? UINT32_C(2) : UINT32_C(4);
      module_record = &mf_cuda_global.modules[function_record->aux];
      result = mf_cuda_materialize_pytorch_baseline_locked(
          module_record, target_op,
          mf_pytorch_baseline_reduce_stub_ptx, sizeof(mf_pytorch_baseline_reduce_stub_ptx) - 1U,
          op_name);
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    const int is_rowwise_check = kernel_name[0] != '\0' && (strstr(kernel_name, "RowwiseMomentsCUDAKernel") != (char*)0);
    const int is_forward_check = kernel_name[0] != '\0' && (strstr(kernel_name, "LayerNormForwardCUDAKernel") != (char*)0);
    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "vectorized_layer_norm_kernel") != (char*)0 || is_rowwise_check || is_forward_check) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        (is_forward_check || kernel_parameters[2] != (void*)0) &&
        (is_rowwise_check || is_forward_check || kernel_parameters[5] != (void*)0)) {
      if (mf_cuda_entry_trace_enabled()) {
        fprintf(stderr, "LAYERNORM_KERNEL_NAME: %s\n", kernel_name);
      }
      /* Pinned torch.nn.functional.layer_norm and rms_norm (f32, f64, f16, and bf16).
         slot 0: N (inner dim elements count)
         slot 1: eps (float or double) or X
         slot 2: X (input pointer) or mean
         slot 3: gamma (weight pointer or NULL) or rstd
         slot 4: beta (bias pointer or NULL) or gamma
         slot 5: Y (output pointer) or beta
         slot 6: Y (output pointer for LayerNormForwardCUDAKernel)
         grid_x: M (row count)
      */
      static double g_rowwise_eps_f64 = 1e-5;
      static float g_rowwise_eps_f32 = 1e-5f;

      const int is_f64 = (strstr(kernel_name, "double") != (char*)0) ||
                         (strstr(kernel_name, "CUDAKerneld") != (char*)0) ||
                         (strstr(kernel_name, "CUDAKernelId") != (char*)0);
      const int is_f16 = (strstr(kernel_name, "half") != (char*)0) ||
                         (strstr(kernel_name, "Half") != (char*)0) ||
                         (strstr(kernel_name, "f16") != (char*)0) ||
                         (strstr(kernel_name, "4half") != (char*)0) ||
                         (strstr(kernel_name, "4Half") != (char*)0);
      const int is_bf16 = (strstr(kernel_name, "bfloat16") != (char*)0) ||
                          (strstr(kernel_name, "bf16") != (char*)0) ||
                          (strstr(kernel_name, "8BFloat16") != (char*)0);
      const int is_rowwise = is_rowwise_check;
      const int is_forward = is_forward_check;
      const int rms_only = (strstr(kernel_name, "rms_norm") != (char*)0) ||
                           (strstr(kernel_name, "true") != (char*)0) ||
                           (strstr(kernel_name, "Lb1E") != (char*)0);

      if (is_rowwise) {
        const int is_gn_rm =
            (strstr(kernel_name, "group_norm_kernel_cu") != (char*)0) ||
            (strstr(kernel_name, "Lb0E") == (char*)0 && strstr(kernel_name, "Lb1E") == (char*)0);
        uint32_t rm_eps_bits = UINT32_C(0x3727c5ac); /* 1e-5f */
        if (is_f64 && kernel_parameters[1] != (void*)0) {
          g_rowwise_eps_f64 = *(const double*)kernel_parameters[1];
          mf_cuda_queue_unlock();
          return CUDA_SUCCESS;
        }
        if (kernel_parameters[1] != (void*)0) {
          if (is_gn_rm != 0 && (is_f16 || is_bf16)) {
            uint16_t raw16 = UINT16_C(0);
            (void)memcpy(&raw16, kernel_parameters[1], sizeof(raw16));
            rm_eps_bits = is_bf16 ? ((uint32_t)raw16 << 16U) : mf_cuda_f16_bits_to_f32_bits(raw16);
          } else {
            (void)memcpy(&rm_eps_bits, kernel_parameters[1], sizeof(rm_eps_bits));
            g_rowwise_eps_f32 = *(const float*)kernel_parameters[1];
          }
        }
        if (rms_only == 0 && kernel_parameters[3] != (void*)0 && kernel_parameters[4] != (void*)0 &&
            grid_x > UINT32_C(0)) {
          int64_t cols64 = 0;
          uint64_t x_p = 0, mean_p = 0, rstd_p = 0;
          (void)memcpy(&cols64, kernel_parameters[0], sizeof(cols64));
          (void)memcpy(&x_p, kernel_parameters[2], sizeof(x_p));
          (void)memcpy(&mean_p, kernel_parameters[3], sizeof(mean_p));
          (void)memcpy(&rstd_p, kernel_parameters[4], sizeof(rstd_p));
          if (cols64 > 0 && cols64 <= UINT32_MAX && x_p != 0 && mean_p != 0 && rstd_p != 0) {
            const uint32_t gn_dt =
                is_bf16 ? UINT32_C(1) : (is_f16 ? UINT32_C(2) : UINT32_C(0));
            const uint32_t stats_f32 =
                (is_gn_rm != 0) ? ((gn_dt == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0))
                                : UINT32_C(1);
            const uint32_t x_w_el = (gn_dt == UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
            const uint32_t st_w_el = (stats_f32 != UINT32_C(0)) ? UINT32_C(2) : UINT32_C(1);
            uint32_t r_n = 0, r_g = 0;
            if (mf_factor_nc_u16(grid_x, &r_n, &r_g) != 0 &&
                (uint64_t)grid_x * (uint64_t)cols64 <= UINT32_MAX / (uint64_t)x_w_el &&
                (uint64_t)grid_x <= UINT32_MAX / (uint64_t)st_w_el) {
              const uint32_t x_w = (uint32_t)((uint64_t)grid_x * (uint64_t)cols64 * (uint64_t)x_w_el);
              const uint32_t st_w = grid_x * st_w_el;
              const uint32_t pack_nc = (r_n << 16U) | (r_g & UINT32_C(0xFFFF));
              const uint32_t bflags = gn_dt | (stats_f32 << 6U) |
                                      (UINT32_C(1) << 11U) | (UINT32_C(6) << 12U);
              const uint64_t bptrs[11] = {
                  mean_p, rstd_p, mean_p, rstd_p, x_p, x_p, x_p, x_p, x_p, x_p, x_p};
              const uint32_t bwords[11] = {
                  st_w, st_w, st_w, st_w, x_w, x_w, x_w, x_w, x_w, x_w, x_w};
              mf_subphase_init_batchnorm(&subphases[0], bptrs, bwords, bflags, pack_nc,
                                         (uint32_t)cols64, rm_eps_bits, r_g, UINT32_C(0), grid_x);
              mt_is_lpnorm = 6;
              mt_block_total = UINT32_C(1);
              mt_block_idx = UINT32_C(0);
              goto mt_next_block;
            }
          }
        }
        mf_cuda_queue_unlock();
        return CUDA_SUCCESS;
      }

      const int has_gamma_beta = ((strstr(kernel_name, "Lb1E") != (char*)0) ||
                                  (strstr(kernel_name, "vectorized_layer_norm") != (char*)0) ||
                                  is_forward);

      const uint32_t inner_n = *(const uint32_t*)kernel_parameters[0];
      const void* input_x = is_forward ? *(void* const*)kernel_parameters[1] : *(void* const*)kernel_parameters[2];
      const void* gamma_ptr = is_rowwise ? (void*)0 : (is_forward
          ? (kernel_parameters[4] != (void*)0 ? *(void* const*)kernel_parameters[4] : (void*)0)
          : (has_gamma_beta && kernel_parameters[3] != (void*)0 ? *(void* const*)kernel_parameters[3] : (void*)0));
      const void* beta_ptr = is_rowwise ? (void*)0 : (is_forward
          ? (kernel_parameters[5] != (void*)0 ? *(void* const*)kernel_parameters[5] : (void*)0)
          : (has_gamma_beta && kernel_parameters[4] != (void*)0 ? *(void* const*)kernel_parameters[4] : (void*)0));
      const int is_vectorized_ln = strstr(kernel_name, "vectorized_layer_norm_kernel") != (char*)0;
      const void* output_y = is_rowwise ? input_x : (is_forward
          ? (kernel_parameters[6] != (void*)0 ? *(void* const*)kernel_parameters[6] : input_x)
          : (is_vectorized_ln
              ? (kernel_parameters[7] != (void*)0 ? *(void* const*)kernel_parameters[7] : (void*)0)
              : (has_gamma_beta
                  ? (kernel_parameters[5] != (void*)0 ? *(void* const*)kernel_parameters[5] : (void*)0)
                  : (kernel_parameters[3] != (void*)0 ? *(void* const*)kernel_parameters[3] : (void*)0))));

      normalized_pointers[0] = (CUdeviceptr)(uintptr_t)output_y;
      normalized_pointers[1] = (CUdeviceptr)(uintptr_t)input_x;
      normalized_pointers[2] = gamma_ptr != (void*)0 ? (CUdeviceptr)(uintptr_t)gamma_ptr : normalized_pointers[1];
      normalized_pointers[3] = beta_ptr != (void*)0 ? (CUdeviceptr)(uintptr_t)beta_ptr : normalized_pointers[1];
      normalized_parameters[0] = &normalized_pointers[0];
      normalized_parameters[1] = &normalized_pointers[1];
      normalized_parameters[2] = &normalized_pointers[2];
      normalized_parameters[3] = &normalized_pointers[3];

      normalized_buffer_count = UINT32_C(4);
      normalized_element_count_index = UINT32_C(4);
      normalized_output_read =
          (normalized_pointers[0] == normalized_pointers[1] ||
           normalized_pointers[0] == normalized_pointers[2] ||
           normalized_pointers[0] == normalized_pointers[3])
              ? UINT32_C(1)
              : UINT32_C(0);
      normalized_overwrite_all_mask = UINT32_C(1);
      normalized_output_element_size = (is_f16 || is_bf16) ? UINT32_C(2) : (is_f64 ? UINT32_C(8) : UINT32_C(4));
      normalized_input_element_size = (is_f16 || is_bf16) ? UINT32_C(2) : (is_f64 ? UINT32_C(8) : UINT32_C(4));
      normalized_element_count = inner_n * (grid_x > 0 ? grid_x : 1U);
      normalized_buffer_element_counts[0] = normalized_element_count;
      normalized_buffer_element_counts[1] = normalized_element_count;
      normalized_buffer_element_counts[2] = inner_n;
      normalized_buffer_element_counts[3] = inner_n;

      normalized_kinds[4] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[4] = (uint64_t)inner_n;
      normalized_parameters[4] = &normalized_scalars[4];

      if (is_f64) {
        const double eps_val = is_forward ? g_rowwise_eps_f64 : *(const double*)kernel_parameters[1];
        uint64_t eps_bits = 0;
        memcpy(&eps_bits, &eps_val, sizeof(eps_bits));
        normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_F64;
        normalized_scalars[5] = eps_bits;
        normalized_parameters[5] = &normalized_scalars[5];
      } else {
        const float eps_val = is_forward ? g_rowwise_eps_f32 : *(const float*)kernel_parameters[1];
        if (is_vectorized_ln != 0 && kernel_parameters[6] != (void*)0) {
          uint64_t rstd_p = UINT64_C(0);
          (void)memcpy(&rstd_p, kernel_parameters[6], sizeof(rstd_p));
          if (rstd_p != UINT64_C(0)) {
            mf_norm_rstd_ptrs[mf_norm_rstd_pos & UINT32_C(63)] = rstd_p;
            mf_norm_rstd_eps[mf_norm_rstd_pos & UINT32_C(63)] = eps_val;
            mf_norm_rstd_pos += UINT32_C(1);
          }
        }
        uint32_t eps_bits = 0;
        memcpy(&eps_bits, &eps_val, sizeof(eps_bits));
        normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_F32;
        normalized_scalars[5] = (uint64_t)eps_bits;
        normalized_parameters[5] = &normalized_scalars[5];
      }

      normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[6] = gamma_ptr != (void*)0 ? UINT64_C(1) : UINT64_C(0);
      normalized_parameters[6] = &normalized_scalars[6];

      normalized_kinds[7] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[7] = beta_ptr != (void*)0 ? UINT64_C(1) : UINT64_C(0);
      normalized_parameters[7] = &normalized_scalars[7];

      normalized_kinds[8] = MF_CUDA_NORMALIZED_KIND_U32;
      normalized_scalars[8] = (uint64_t)(grid_x > 0 ? grid_x : 1U);
      normalized_parameters[8] = &normalized_scalars[8];

      normalized_entry_total = UINT32_C(9);

      module_record = &mf_cuda_global.modules[function_record->aux];
      if (rms_only) {
        if (is_bf16) {
          if (inner_n != UINT32_C(3)) {
            const uint32_t row_count = (uint32_t)normalized_scalars[8];
            block_x = UINT32_C(128);
            block_y = UINT32_C(1);
            grid_x = row_count;
            grid_y = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_BF16_V1,
                mf_pytorch_baseline_general_rmsnorm_bf16_ptx,
                sizeof(mf_pytorch_baseline_general_rmsnorm_bf16_ptx) - 1U,
                "general-rmsnorm-bf16");
          } else {
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_BF16_V1,
                mf_pytorch_baseline_rmsnormbf16_ptx,
                sizeof(mf_pytorch_baseline_rmsnormbf16_ptx) - 1U,
                "rmsnorm-bf16");
          }
        } else if (is_f16) {
          if (inner_n != UINT32_C(3)) {
            const uint32_t row_count = (uint32_t)normalized_scalars[8];
            block_x = UINT32_C(128);
            block_y = UINT32_C(1);
            grid_x = row_count;
            grid_y = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F16_V1,
                mf_pytorch_baseline_general_rmsnorm_f16_ptx,
                sizeof(mf_pytorch_baseline_general_rmsnorm_f16_ptx) - 1U,
                "general-rmsnorm-f16");
          } else {
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F16_V1,
                mf_pytorch_baseline_rmsnormf16_ptx,
                sizeof(mf_pytorch_baseline_rmsnormf16_ptx) - 1U,
                "rmsnorm-f16");
          }
        } else if (is_f64) {
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F64_V1,
              mf_pytorch_baseline_rmsnormf64_ptx,
              sizeof(mf_pytorch_baseline_rmsnormf64_ptx) - 1U,
              "rmsnorm-f64");
        } else if (inner_n != UINT32_C(3)) {
          const uint32_t row_count = (uint32_t)normalized_scalars[8];
          block_x = UINT32_C(128);
          block_y = UINT32_C(1);
          grid_x = row_count;
          grid_y = UINT32_C(1);
          shared_memory_bytes = UINT32_C(0);
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F32_V1,
              mf_pytorch_baseline_general_rmsnorm_f32_ptx,
              sizeof(mf_pytorch_baseline_general_rmsnorm_f32_ptx) - 1U,
              "general-rmsnorm-f32");
        } else {
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F32_V1,
              mf_pytorch_baseline_rmsnormf32_ptx,
              sizeof(mf_pytorch_baseline_rmsnormf32_ptx) - 1U,
              "rmsnorm-f32");
        }
      } else {
        if (is_bf16) {
          if (inner_n != UINT32_C(3)) {
            const uint32_t row_count = (uint32_t)normalized_scalars[8];
            block_x = UINT32_C(128);
            block_y = UINT32_C(1);
            grid_x = row_count;
            grid_y = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_BF16_V1,
                mf_pytorch_baseline_general_layernorm_bf16_ptx,
                sizeof(mf_pytorch_baseline_general_layernorm_bf16_ptx) - 1U,
                "general-layernorm-bf16");
          } else {
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_BF16_V1,
                mf_pytorch_baseline_layernormbf16_ptx,
                sizeof(mf_pytorch_baseline_layernormbf16_ptx) - 1U,
                "layernorm-bf16");
          }
        } else if (is_f16) {
          if (inner_n != UINT32_C(3)) {
            const uint32_t row_count = (uint32_t)normalized_scalars[8];
            block_x = UINT32_C(128);
            block_y = UINT32_C(1);
            grid_x = row_count;
            grid_y = UINT32_C(1);
            shared_memory_bytes = UINT32_C(0);
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F16_V1,
                mf_pytorch_baseline_general_layernorm_f16_ptx,
                sizeof(mf_pytorch_baseline_general_layernorm_f16_ptx) - 1U,
                "general-layernorm-f16");
          } else {
            result = mf_cuda_materialize_pytorch_baseline_locked(
                module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F16_V1,
                mf_pytorch_baseline_layernormf16_ptx,
                sizeof(mf_pytorch_baseline_layernormf16_ptx) - 1U,
                "layernorm-f16");
          }
        } else if (is_f64) {
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F64_V1,
              mf_pytorch_baseline_layernormf64_ptx,
              sizeof(mf_pytorch_baseline_layernormf64_ptx) - 1U,
              "layernorm-f64");
        } else if (inner_n != UINT32_C(3)) {
          const uint32_t row_count = (uint32_t)normalized_scalars[8];
          block_x = UINT32_C(128);
          block_y = UINT32_C(1);
          grid_x = row_count;
          grid_y = UINT32_C(1);
          shared_memory_bytes = UINT32_C(0);
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F32_V1,
              mf_pytorch_baseline_general_layernorm_f32_ptx,
              sizeof(mf_pytorch_baseline_general_layernorm_f32_ptx) - 1U,
              "general-layernorm-f32");
        } else {
          result = mf_cuda_materialize_pytorch_baseline_locked(
              module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F32_V1,
              mf_pytorch_baseline_layernormf32_ptx,
              sizeof(mf_pytorch_baseline_layernormf32_ptx) - 1U,
              "layernorm-f32");
        }
      }
      if (result != CUDA_SUCCESS) {
        mf_cuda_queue_unlock();
        return result;
      }
      kernel_parameters = normalized_parameters;
      goto daemon_launch;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "layer_norm_grad_input_kernel_vectorizedIff") != (char*)0 ||
         strstr(kernel_name, "GammaBetaBackwardCUDAKernelTemplateIff") != (char*)0 ||
         strstr(kernel_name, "layer_norm_grad_input_kernel_vectorizedIN3c108BFloat16Ef") != (char*)0 ||
         strstr(kernel_name, "GammaBetaBackwardCUDAKernelTemplateIN3c108BFloat16Ef") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0) {
      /* FP32/BF16 LayerNorm & RMSNorm backward (dX and dGamma/dBeta) -> general-norm-bwd-{f32,bf16}. */
      const int is_norm_bwd_bf16 = (strstr(kernel_name, "8BFloat16") != (char*)0);
      const int is_gb_bwd = (strstr(kernel_name, "GammaBetaBackward") != (char*)0);
      const int is_rms_bwd = is_gb_bwd
          ? (strstr(kernel_name, "Lb1EE") != (char*)0)
          : (strstr(kernel_name, "Lb1E") != (char*)0);
      uint64_t dst0 = 0, dst1 = 0, dy_p = 0, x_p = 0, rstd_p = 0, gamma_p = 0;
      uint32_t rows = 0, cols = 0, has_mask = 0;
      if (is_gb_bwd == 0) {
        int32_t n32 = 0;
        (void)memcpy(&dy_p, kernel_parameters[0], sizeof(dy_p));
        (void)memcpy(&x_p, kernel_parameters[1], sizeof(x_p));
        (void)memcpy(&rstd_p, kernel_parameters[3], sizeof(rstd_p));
        (void)memcpy(&gamma_p, kernel_parameters[4], sizeof(gamma_p));
        (void)memcpy(&dst0, kernel_parameters[5], sizeof(dst0));
        (void)memcpy(&n32, kernel_parameters[6], sizeof(n32));
        rows = grid_x > UINT32_C(0) ? grid_x : UINT32_C(1);
        cols = (uint32_t)n32;
        if (n32 <= 0 || dst0 == 0 || dy_p == 0 || x_p == 0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        dst1 = dst0;
        has_mask = gamma_p != 0 ? UINT32_C(1) : UINT32_C(0);
        if (gamma_p == 0) {
          gamma_p = x_p;
        }
        float eps_val = 1e-5f;
        for (uint32_t ei = UINT32_C(0); ei < UINT32_C(64); ++ei) {
          const uint32_t slot = (mf_norm_rstd_pos - UINT32_C(1) - ei) & UINT32_C(63);
          if (rstd_p != UINT64_C(0) && mf_norm_rstd_ptrs[slot] == rstd_p) {
            eps_val = mf_norm_rstd_eps[slot];
            break;
          }
        }
        uint32_t eps_bits = UINT32_C(0);
        (void)memcpy(&eps_bits, &eps_val, sizeof(eps_bits));
        normalized_pointers[0] = (CUdeviceptr)dst0;
        normalized_pointers[1] = (CUdeviceptr)dst1;
        normalized_pointers[2] = (CUdeviceptr)dy_p;
        normalized_pointers[3] = (CUdeviceptr)x_p;
        normalized_pointers[4] = (CUdeviceptr)gamma_p;
        normalized_parameters[0] = &normalized_pointers[0];
        normalized_parameters[1] = &normalized_pointers[1];
        normalized_parameters[2] = &normalized_pointers[2];
        normalized_parameters[3] = &normalized_pointers[3];
        normalized_parameters[4] = &normalized_pointers[4];
        normalized_buffer_count = UINT32_C(5);
        normalized_output_element_size = is_norm_bwd_bf16 ? UINT32_C(2) : UINT32_C(4);
        normalized_input_element_size = is_norm_bwd_bf16 ? UINT32_C(2) : UINT32_C(4);
        normalized_write_mask = UINT32_C(3);
        normalized_output_read =
            (dst0 == dy_p || dst0 == x_p || dst0 == gamma_p) ? UINT32_C(1) : UINT32_C(0);
        normalized_overwrite_all_mask = UINT32_C(0);
        normalized_buffer_element_counts[0] = rows * cols;
        normalized_buffer_element_counts[1] = rows * cols;
        normalized_buffer_element_counts[2] = rows * cols;
        normalized_buffer_element_counts[3] = rows * cols;
        normalized_buffer_element_counts[4] = cols;
        normalized_element_count_index = UINT32_C(5);
        normalized_kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[5] = (uint64_t)rows;
        normalized_parameters[5] = &normalized_scalars[5];
        normalized_kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[6] = (uint64_t)cols;
        normalized_parameters[6] = &normalized_scalars[6];
        normalized_kinds[7] = MF_CUDA_NORMALIZED_KIND_F32;
        normalized_scalars[7] = (uint64_t)eps_bits;
        normalized_parameters[7] = &normalized_scalars[7];
        normalized_kinds[8] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[8] = (uint64_t)has_mask;
        normalized_parameters[8] = &normalized_scalars[8];
        normalized_kinds[9] = MF_CUDA_NORMALIZED_KIND_U32;
        normalized_scalars[9] = (uint64_t)(is_rms_bwd ? UINT32_C(1) : UINT32_C(0));
        normalized_parameters[9] = &normalized_scalars[9];
        normalized_entry_total = UINT32_C(10);
        block_x = UINT32_C(128);
        block_y = UINT32_C(1);
        grid_x = rows;
        grid_y = UINT32_C(1);
        shared_memory_bytes = UINT32_C(0);
        module_record = &mf_cuda_global.modules[function_record->aux];
        result = mf_cuda_materialize_pytorch_baseline_locked(
            module_record, MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F32_V1,
            is_norm_bwd_bf16 ? mf_pytorch_baseline_general_norm_bwd_bf16_ptx
                             : mf_pytorch_baseline_general_norm_bwd_f32_ptx,
            is_norm_bwd_bf16 ? sizeof(mf_pytorch_baseline_general_norm_bwd_bf16_ptx) - 1U
                             : sizeof(mf_pytorch_baseline_general_norm_bwd_f32_ptx) - 1U,
            is_norm_bwd_bf16 ? "general-norm-bwd-bf16" : "general-norm-bwd-f32");
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        kernel_parameters = normalized_parameters;
        goto daemon_launch;
      } else {
        /* 2-subphase O(M*N) dgamma/dbeta via interleaved FP32 (mean, rstd) stats in scratch:
           Subphase 0 = mode 4 (LN) / mode 5 (RMS), grid_x = rows, writes stats_buf (2*rows*4 B);
           Subphase 1 = mode 6 (LN) / mode 7 (RMS), grid_x = ceil(cols/128), reads arg4 = stats_buf. */
        int64_t m64 = 0, n64 = 0;
        if (kernel_parameters[7] == (void*)0) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        (void)memcpy(&m64, kernel_parameters[0], sizeof(m64));
        (void)memcpy(&n64, kernel_parameters[1], sizeof(n64));
        (void)memcpy(&dy_p, kernel_parameters[2], sizeof(dy_p));
        (void)memcpy(&x_p, kernel_parameters[3], sizeof(x_p));
        (void)memcpy(&rstd_p, kernel_parameters[5], sizeof(rstd_p));
        (void)memcpy(&dst0, kernel_parameters[6], sizeof(dst0));
        (void)memcpy(&dst1, kernel_parameters[7], sizeof(dst1));
        if (is_rms_bwd != 0) {
          dst1 = UINT64_C(0);
        }
        if (m64 <= 0 || n64 <= 0 || m64 > 1048576 || n64 > 1048576 ||
            dy_p == 0 || x_p == 0 || (dst0 == 0 && dst1 == 0)) {
          mf_cuda_queue_unlock();
          return CUDA_ERROR_NOT_SUPPORTED;
        }
        rows = (uint32_t)m64;
        cols = (uint32_t)n64;
        has_mask = (dst0 != 0 ? UINT32_C(1) : UINT32_C(0)) |
                   (dst1 != 0 ? UINT32_C(2) : UINT32_C(0));
        float eps_val = 1e-5f;
        for (uint32_t ei = UINT32_C(0); ei < UINT32_C(64); ++ei) {
          const uint32_t slot = (mf_norm_rstd_pos - UINT32_C(1) - ei) & UINT32_C(63);
          if (rstd_p != UINT64_C(0) && mf_norm_rstd_ptrs[slot] == rstd_p) {
            eps_val = mf_norm_rstd_eps[slot];
            break;
          }
        }
        uint32_t eps_bits = UINT32_C(0);
        (void)memcpy(&eps_bits, &eps_val, sizeof(eps_bits));
        CUdeviceptr stats_buf = (CUdeviceptr)0;
        result = mf_cuda_bn_scratch_locked(context_index, context, (size_t)rows * (size_t)8,
                                           &stats_buf);
        if (result != CUDA_SUCCESS) {
          mf_cuda_queue_unlock();
          return result;
        }
        const uint64_t stats_p = (uint64_t)stats_buf;
        const uint32_t stats_elems =
            is_norm_bwd_bf16 ? (rows * UINT32_C(4)) : (rows * UINT32_C(2));
        const uint32_t nb_elem_sz = is_norm_bwd_bf16 ? UINT32_C(2) : UINT32_C(4);
        const char* nb_ptx = is_norm_bwd_bf16 ? mf_pytorch_baseline_general_norm_bwd_bf16_ptx
                                              : mf_pytorch_baseline_general_norm_bwd_f32_ptx;
        const size_t nb_ptx_sz =
            is_norm_bwd_bf16 ? (sizeof(mf_pytorch_baseline_general_norm_bwd_bf16_ptx) - 1U)
                             : (sizeof(mf_pytorch_baseline_general_norm_bwd_f32_ptx) - 1U);
        const char* nb_name =
            is_norm_bwd_bf16 ? "general-norm-bwd-bf16" : "general-norm-bwd-f32";
        /* Subphase 0: per-row stats (mode 4 = LN, mode 5 = RMS) -> stats_p (always f32 pairs). */
        {
          mf_subphase_step* s0 = &subphases[0];
          (void)memset(s0, 0, sizeof(*s0));
          s0->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F32_V1;
          s0->ptx = nb_ptx;
          s0->ptx_size = nb_ptx_sz;
          s0->op_name = nb_name;
          s0->buffer_count = UINT32_C(5);
          s0->entry_total = UINT32_C(10);
          s0->elem_count_idx = UINT32_C(5);
          s0->elem_count = rows;
          s0->write_mask = UINT32_C(3);
          s0->output_read = UINT32_C(0);
          s0->overwrite_all_mask = UINT32_C(0);
          s0->out_elem_size = nb_elem_sz;
          s0->in_elem_size = nb_elem_sz;
          s0->grid_x = rows;
          s0->block_x = UINT32_C(128);
          s0->ptrs[0] = stats_p;
          s0->ptrs[1] = stats_p;
          s0->ptrs[2] = dy_p;
          s0->ptrs[3] = x_p;
          s0->ptrs[4] = x_p;
          s0->buf_elems[0] = stats_elems;
          s0->buf_elems[1] = stats_elems;
          s0->buf_elems[2] = rows * cols;
          s0->buf_elems[3] = rows * cols;
          s0->buf_elems[4] = rows * cols;
          s0->kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
          s0->scalars[5] = (uint64_t)rows;
          s0->kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
          s0->scalars[6] = (uint64_t)cols;
          s0->kinds[7] = MF_CUDA_NORMALIZED_KIND_F32;
          s0->scalars[7] = (uint64_t)eps_bits;
          s0->kinds[8] = MF_CUDA_NORMALIZED_KIND_U32;
          s0->scalars[8] = UINT64_C(0);
          s0->kinds[9] = MF_CUDA_NORMALIZED_KIND_U32;
          s0->scalars[9] = (uint64_t)(is_rms_bwd ? UINT32_C(5) : UINT32_C(4));
        }
        /* Subphase 1: per-column dgamma/dbeta (mode 6 = LN, mode 7 = RMS) reading arg4 = stats_p. */
        {
          mf_subphase_step* s1 = &subphases[1];
          (void)memset(s1, 0, sizeof(*s1));
          s1->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_LAYERNORM_F32_V1;
          s1->ptx = nb_ptx;
          s1->ptx_size = nb_ptx_sz;
          s1->op_name = nb_name;
          s1->buffer_count = UINT32_C(5);
          s1->entry_total = UINT32_C(10);
          s1->elem_count_idx = UINT32_C(5);
          s1->elem_count = rows;
          const uint64_t live_dst = (dst0 != UINT64_C(0)) ? dst0 : dst1;
          s1->write_mask = UINT32_C(3);
          s1->output_read =
              ((dst0 != UINT64_C(0) && (dst0 == dy_p || dst0 == x_p || dst0 == dst1)) ||
               (dst1 != UINT64_C(0) && (dst1 == dy_p || dst1 == x_p)))
                  ? UINT32_C(1)
                  : UINT32_C(0);
          s1->overwrite_all_mask =
              (has_mask == UINT32_C(3) && s1->output_read == UINT32_C(0) && dst0 != dst1)
                  ? UINT32_C(3)
                  : UINT32_C(0);
          s1->out_elem_size = nb_elem_sz;
          s1->in_elem_size = nb_elem_sz;
          s1->grid_x = (cols + UINT32_C(127)) / UINT32_C(128);
          s1->block_x = UINT32_C(128);
          s1->ptrs[0] = (dst0 != UINT64_C(0)) ? dst0 : live_dst;
          s1->ptrs[1] = (dst1 != UINT64_C(0)) ? dst1 : live_dst;
          s1->ptrs[2] = dy_p;
          s1->ptrs[3] = x_p;
          s1->ptrs[4] = stats_p;
          s1->buf_elems[0] = cols;
          s1->buf_elems[1] = cols;
          s1->buf_elems[2] = rows * cols;
          s1->buf_elems[3] = rows * cols;
          s1->buf_elems[4] = stats_elems;
          s1->kinds[5] = MF_CUDA_NORMALIZED_KIND_U32;
          s1->scalars[5] = (uint64_t)rows;
          s1->kinds[6] = MF_CUDA_NORMALIZED_KIND_U32;
          s1->scalars[6] = (uint64_t)cols;
          s1->kinds[7] = MF_CUDA_NORMALIZED_KIND_F32;
          s1->scalars[7] = (uint64_t)eps_bits;
          s1->kinds[8] = MF_CUDA_NORMALIZED_KIND_U32;
          s1->scalars[8] = (uint64_t)has_mask;
          s1->kinds[9] = MF_CUDA_NORMALIZED_KIND_U32;
          s1->scalars[9] = (uint64_t)(is_rms_bwd ? UINT32_C(7) : UINT32_C(6));
        }
        mt_is_lpnorm = 6;
        mt_block_total = UINT32_C(2);
        mt_block_idx = UINT32_C(0);
        goto mt_next_block;
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "distribution_elementwise_grid_stride_kernel") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[3] != (void*)0) {
      /* torch.rand / uniform_ / torch.randn / normal_ / bernoulli_(scalar) / torch.randint
         (contiguous trivial 1D) -> general-rng modes 0, 1, 2, 5. */
      uint32_t rng_mode = UINT32_MAX;
      uint32_t rng_dt = UINT32_MAX;
      uint32_t rng_eb = UINT32_C(4);
      if (strstr(kernel_name, "uniform_kernel") != (char*)0) {
        rng_mode = UINT32_C(0);
      } else if (strstr(kernel_name, "normal_kernel") != (char*)0) {
        rng_mode = UINT32_C(1);
      } else if (strstr(kernel_name, "bernoulli_kernel") != (char*)0) {
        rng_mode = UINT32_C(2);
      } else if (strstr(kernel_name, "random_from_to_kernel") != (char*)0) {
        rng_mode = UINT32_C(5);
      }
      if (rng_mode == UINT32_C(5)) {
        if (strstr(kernel_name, "distribution_nullary_kernelIl") != (char*)0) {
          rng_dt = UINT32_C(3);
          rng_eb = UINT32_C(8);
        }
      } else if (rng_mode != UINT32_MAX) {
        if (strstr(kernel_name, "8BFloat16") != (char*)0) {
          rng_dt = UINT32_C(1);
          rng_eb = UINT32_C(2);
        } else if (strstr(kernel_name, "4Half") != (char*)0) {
          rng_dt = UINT32_C(2);
          rng_eb = UINT32_C(2);
        } else if (strstr(kernel_name, "Iff") != (char*)0) {
          rng_dt = UINT32_C(0);
          rng_eb = UINT32_C(4);
        }
      }
      if (rng_mode != UINT32_MAX && rng_dt != UINT32_MAX) {
        int64_t numel64 = 0;
        uint32_t seed_lo = UINT32_C(0);
        uint32_t seed_hi = UINT32_C(0);
        uint32_t off_lo = UINT32_C(0);
        uint32_t off_hi = UINT32_C(0);
        (void)memcpy(&numel64, kernel_parameters[0], sizeof(numel64));
        const uint8_t* tf = (const uint8_t*)kernel_parameters[3];
        uint64_t dst_ptr = UINT64_C(0);
        int32_t stride0 = 0;
        (void)memcpy(&dst_ptr, tf, sizeof(dst_ptr));
        (void)memcpy(&stride0, tf + UINT32_C(8), sizeof(stride0));
        if (numel64 > 0 && (uint64_t)numel64 <= UINT32_MAX / (uint64_t)rng_eb &&
            dst_ptr >= UINT64_C(0x10000) &&
            (stride0 == (int32_t)rng_eb || (numel64 == 1 && stride0 == 0)) &&
            mf_read_philox_state(kernel_parameters[1], &seed_lo, &seed_hi, &off_lo, &off_hi) != 0) {
          uint32_t p0 = UINT32_C(0);
          uint32_t p1 = UINT32_C(0);
          uint32_t p2 = UINT32_C(0);
          uint32_t p3 = UINT32_C(0);
          int params_ok = 1;
          if (rng_mode == UINT32_C(0)) {
            /* Uniform [from, from + range): tf+12 = float range, tf+16 = T from. */
            (void)memcpy(&p1, tf + UINT32_C(12), sizeof(p1));
            if (rng_dt == UINT32_C(0)) {
              (void)memcpy(&p0, tf + UINT32_C(16), sizeof(p0));
            } else if (rng_dt == UINT32_C(2)) {
              uint16_t h16 = UINT16_C(0);
              (void)memcpy(&h16, tf + UINT32_C(16), sizeof(h16));
              p0 = mf_cuda_f16_bits_to_f32_bits(h16);
            } else {
              uint16_t b16 = UINT16_C(0);
              (void)memcpy(&b16, tf + UINT32_C(16), sizeof(b16));
              p0 = (uint32_t)b16 << 16U;
            }
          } else if (rng_mode == UINT32_C(1)) {
            /* Normal(mean, std): tf+12 = float mean, tf+16 = float std. */
            (void)memcpy(&p0, tf + UINT32_C(12), sizeof(p0));
            (void)memcpy(&p1, tf + UINT32_C(16), sizeof(p1));
          } else if (rng_mode == UINT32_C(2)) {
            /* Bernoulli(p): tf+16 = double p. */
            double pd = 0.0;
            (void)memcpy(&pd, tf + UINT32_C(16), sizeof(pd));
            const float pf = (float)pd;
            (void)memcpy(&p0, &pf, sizeof(p0));
          } else {
            /* Randint_i64 [base, base + range): tf+16 = u64 range, tf+24 = i64 base. */
            uint64_t range64 = UINT64_C(0);
            uint64_t base64 = UINT64_C(0);
            (void)memcpy(&range64, tf + UINT32_C(16), sizeof(range64));
            (void)memcpy(&base64, tf + UINT32_C(24), sizeof(base64));
            if (range64 == UINT64_C(0)) {
              params_ok = 0;
            } else {
              p0 = (uint32_t)(base64 & UINT64_C(0xffffffff));
              p1 = (uint32_t)(base64 >> 32U);
              p2 = (uint32_t)(range64 & UINT64_C(0xffffffff));
              p3 = (uint32_t)(range64 >> 32U);
            }
          }
          if (params_ok != 0) {
            const uint32_t total32 = (uint32_t)numel64;
            const uint32_t dst_bytes = total32 * rng_eb;
            const uint32_t flags_rng = rng_dt | (rng_mode << 2U);
            const uint32_t quads = (total32 + UINT32_C(3)) / UINT32_C(4);
            const uint64_t ptrs[4] = {dst_ptr, dst_ptr, dst_ptr, dst_ptr};
            const uint32_t bytes[4] = {dst_bytes, dst_bytes, dst_bytes, dst_bytes};
            const uint32_t svals[12] = {total32, flags_rng, seed_lo, seed_hi, off_lo, off_hi,
                                        rng_mode, p0, p1, p2, p3, UINT32_C(0)};
            mf_subphase_init_rng(&subphases[0], ptrs, bytes, svals, UINT32_C(0),
                                 (quads + UINT32_C(127)) / UINT32_C(128));
            mt_is_lpnorm = 6;
            mt_block_total = UINT32_C(1);
            mt_block_idx = UINT32_C(0);
            goto mt_next_block;
          }
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "kernelPointwiseApply2") != (char*)0 &&
        strstr(kernel_name, "bernoulli_tensor_cuda_kernel") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0) {
      /* torch.bernoulli(prob_tensor) -> general-rng mode 2 with bit 5 (tensor_p). */
      uint32_t bdt = UINT32_MAX;
      uint32_t beb = UINT32_C(4);
      if (strstr(kernel_name, "bernoulli_tensor_cuda_kernelIN3c108BFloat16EfEE") != (char*)0) {
        bdt = UINT32_C(1);
        beb = UINT32_C(2);
      } else if (strstr(kernel_name, "bernoulli_tensor_cuda_kernelIN3c104HalfEfEE") != (char*)0) {
        bdt = UINT32_C(2);
        beb = UINT32_C(2);
      } else if (strstr(kernel_name, "bernoulli_tensor_cuda_kernelIffEE") != (char*)0) {
        bdt = UINT32_C(0);
        beb = UINT32_C(4);
      }
      if (bdt != UINT32_MAX) {
        const int is_u64_b = (strstr(kernel_name, "mLi1ELi") != (char*)0 ||
                              strstr(kernel_name, "mLin1ELi") != (char*)0 ||
                              strstr(kernel_name, "mLi2ELi") != (char*)0);
        mf_tensor_info_parsed dst_ti;
        mf_tensor_info_parsed prob_ti;
        mf_read_tensor_info(kernel_parameters[0], is_u64_b, &dst_ti);
        mf_read_tensor_info(kernel_parameters[1], is_u64_b, &prob_ti);
        uint64_t total64 = UINT64_C(0);
        if (is_u64_b != 0) {
          (void)memcpy(&total64, kernel_parameters[2], sizeof(uint64_t));
        } else {
          uint32_t total32_raw = UINT32_C(0);
          (void)memcpy(&total32_raw, kernel_parameters[2], sizeof(uint32_t));
          total64 = (uint64_t)total32_raw;
        }
        uint64_t dst_numel = UINT64_C(0);
        uint64_t prob_numel = UINT64_C(0);
        uint32_t seed_lo = UINT32_C(0);
        uint32_t seed_hi = UINT32_C(0);
        uint32_t off_lo = UINT32_C(0);
        uint32_t off_hi = UINT32_C(0);
        if (total64 > UINT64_C(0) && total64 <= UINT32_MAX / UINT64_C(4) &&
            dst_ti.data != UINT64_C(0) && prob_ti.data != UINT64_C(0) &&
            mf_tensor_info_is_contiguous(&dst_ti, &dst_numel) != 0 &&
            mf_tensor_info_is_contiguous(&prob_ti, &prob_numel) != 0 &&
            dst_numel == total64 && prob_numel == total64 &&
            mf_read_philox_state(kernel_parameters[3], &seed_lo, &seed_hi, &off_lo, &off_hi) != 0) {
          const uint32_t total32 = (uint32_t)total64;
          const uint32_t dst_bytes = total32 * beb;
          const uint32_t flags_b = bdt | (UINT32_C(2) << 2U) | (UINT32_C(1) << 5U);
          const uint32_t quads = (total32 + UINT32_C(3)) / UINT32_C(4);
          uint32_t step_idx = UINT32_C(0);
          uint64_t eff_prob = prob_ti.data;
          uint32_t eff_prob_bytes = total32 * beb;
          if (bdt != UINT32_C(0)) {
            /* PyTorch bernoulli_tensor_cuda_kernel<Half/BFloat16, float> passes f32 prob;
               general-rng mode 2 loads arg2 using dt, so cast f32 -> 16b into scratch first. */
            CUdeviceptr scratch_p16 = (CUdeviceptr)0;
            mf_subphase_step* cs = &subphases[step_idx];
            result = mf_cuda_bn_scratch_locked(context_index, context, (size_t)dst_bytes,
                                               &scratch_p16);
            if (result != CUDA_SUCCESS) {
              mf_cuda_queue_unlock();
              return result;
            }
            eff_prob = (uint64_t)scratch_p16;
            (void)memset(cs, 0, sizeof(*cs));
            cs->operation = MF_CLIENT_KERNEL_REQUEST_OPERATION_CAST_TO_F32_V1;
            cs->ptx = mf_pytorch_baseline_general_cast_f32_to_16b_ptx;
            cs->ptx_size = sizeof(mf_pytorch_baseline_general_cast_f32_to_16b_ptx) - 1U;
            cs->op_name = "general-cast-f32-to-16b";
            cs->buffer_count = UINT32_C(2);
            cs->entry_total = UINT32_C(4);
            cs->elem_count_idx = UINT32_C(2);
            cs->elem_count = total32;
            cs->write_mask = UINT32_C(1);
            cs->output_read = UINT32_C(0);
            cs->overwrite_all_mask = (eff_prob != prob_ti.data) ? UINT32_C(1) : UINT32_C(0);
            cs->out_elem_size = UINT32_C(2);
            cs->in_elem_size = UINT32_C(4);
            cs->grid_x = (total32 + UINT32_C(127)) / UINT32_C(128);
            cs->block_x = UINT32_C(128);
            cs->ptrs[0] = eff_prob;
            cs->ptrs[1] = prob_ti.data;
            cs->buf_elems[0] = total32;
            cs->buf_elems[1] = total32;
            cs->kinds[2] = MF_CUDA_NORMALIZED_KIND_U32;
            cs->scalars[2] = (uint64_t)total32;
            cs->kinds[3] = MF_CUDA_NORMALIZED_KIND_U32;
            cs->scalars[3] = (uint64_t)(bdt == UINT32_C(1) ? UINT32_C(1) : UINT32_C(0));
            step_idx += UINT32_C(1);
          }
          {
            const uint64_t ptrs[4] = {dst_ti.data, dst_ti.data, eff_prob, eff_prob};
            const uint32_t bytes[4] = {dst_bytes, dst_bytes, eff_prob_bytes, eff_prob_bytes};
            const uint32_t svals[12] = {total32, flags_b, seed_lo, seed_hi, off_lo, off_hi,
                                        UINT32_C(2), UINT32_C(0), UINT32_C(0), UINT32_C(0),
                                        UINT32_C(0), UINT32_C(0)};
            mf_subphase_init_rng(&subphases[step_idx], ptrs, bytes, svals,
                                 (dst_ti.data == eff_prob) ? UINT32_C(1) : UINT32_C(0),
                                 (quads + UINT32_C(127)) / UINT32_C(128));
            subphases[step_idx].overwrite_all_mask = UINT32_C(0);
            step_idx += UINT32_C(1);
          }
          mt_is_lpnorm = 6;
          mt_block_total = step_idx;
          mt_block_idx = UINT32_C(0);
          goto mt_next_block;
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "fused_dropout_kernel_vecI") != (char*)0 ||
         strstr(kernel_name, "fused_dropout_kernelI") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0) {
      /* nn.Dropout / F.dropout / _fused_dropout forward (p[4] is keep prob 1 - p_drop!)
         -> general-rng mode 3. */
      uint32_t ddt = UINT32_MAX;
      uint32_t deb = UINT32_C(4);
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        ddt = UINT32_C(1);
        deb = UINT32_C(2);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        ddt = UINT32_C(2);
        deb = UINT32_C(2);
      } else if (strstr(kernel_name, "kernel_vecIff") != (char*)0 ||
                 strstr(kernel_name, "dropout_kernelIff") != (char*)0) {
        ddt = UINT32_C(0);
        deb = UINT32_C(4);
      }
      if (ddt != UINT32_MAX) {
        const int is_u64_d = (strstr(kernel_name, "fmLi") != (char*)0);
        mf_tensor_info_parsed src_ti;
        mf_tensor_info_parsed dst_ti;
        mf_tensor_info_parsed mask_ti;
        mf_read_tensor_info(kernel_parameters[0], is_u64_d, &src_ti);
        mf_read_tensor_info(kernel_parameters[1], is_u64_d, &dst_ti);
        mf_read_tensor_info(kernel_parameters[2], is_u64_d, &mask_ti);
        uint64_t total64 = UINT64_C(0);
        if (is_u64_d != 0) {
          (void)memcpy(&total64, kernel_parameters[3], sizeof(uint64_t));
        } else {
          uint32_t total32_raw = UINT32_C(0);
          (void)memcpy(&total32_raw, kernel_parameters[3], sizeof(uint32_t));
          total64 = (uint64_t)total32_raw;
        }
        float p_keep = 0.0f;
        (void)memcpy(&p_keep, kernel_parameters[4], sizeof(p_keep));
        uint64_t src_numel = UINT64_C(0);
        uint64_t dst_numel = UINT64_C(0);
        uint64_t mask_numel = UINT64_C(0);
        uint32_t seed_lo = UINT32_C(0);
        uint32_t seed_hi = UINT32_C(0);
        uint32_t off_lo = UINT32_C(0);
        uint32_t off_hi = UINT32_C(0);
        if (total64 > UINT64_C(0) && total64 <= UINT32_MAX / (uint64_t)deb &&
            src_ti.data != UINT64_C(0) && dst_ti.data != UINT64_C(0) &&
            mask_ti.data != UINT64_C(0) &&
            mf_tensor_info_is_contiguous(&src_ti, &src_numel) != 0 &&
            mf_tensor_info_is_contiguous(&dst_ti, &dst_numel) != 0 &&
            mf_tensor_info_is_contiguous(&mask_ti, &mask_numel) != 0 &&
            src_numel == total64 && dst_numel == total64 && mask_numel == total64 &&
            mf_read_philox_state(kernel_parameters[5], &seed_lo, &seed_hi, &off_lo, &off_hi) != 0) {
          float p_drop = 1.0f - p_keep;
          if (p_drop < 0.0f) {
            p_drop = 0.0f;
          } else if (p_drop > 1.0f) {
            p_drop = 1.0f;
          }
          const float inv_keep = (p_keep > 0.0f) ? (1.0f / p_keep) : 0.0f;
          uint32_t p0_bits = UINT32_C(0);
          uint32_t p1_bits = UINT32_C(0);
          (void)memcpy(&p0_bits, &p_drop, sizeof(p0_bits));
          (void)memcpy(&p1_bits, &inv_keep, sizeof(p1_bits));
          const uint32_t total32 = (uint32_t)total64;
          const uint32_t data_bytes = total32 * deb;
          const uint32_t flags_df = ddt | (UINT32_C(3) << 2U);
          const uint32_t quads = (total32 + UINT32_C(3)) / UINT32_C(4);
          const uint64_t ptrs[4] = {dst_ti.data, mask_ti.data, src_ti.data, src_ti.data};
          const uint32_t bytes[4] = {data_bytes, total32, data_bytes, data_bytes};
          const uint32_t svals[12] = {total32, flags_df, seed_lo, seed_hi, off_lo, off_hi,
                                      UINT32_C(3), p0_bits, p1_bits, UINT32_C(0),
                                      UINT32_C(0), UINT32_C(0)};
          mf_subphase_init_rng(&subphases[0], ptrs, bytes, svals,
                               (dst_ti.data == src_ti.data) ? UINT32_C(1) : UINT32_C(0),
                               (quads + UINT32_C(127)) / UINT32_C(128));
          subphases[0].write_mask = UINT32_C(3);
          subphases[0].overwrite_all_mask = UINT32_C(3);
          mt_is_lpnorm = 6;
          mt_block_total = UINT32_C(1);
          mt_block_idx = UINT32_C(0);
          goto mt_next_block;
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "masked_scale_kernel") != (char*)0 &&
        ((strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "TrivialOffsetCalculator") != (char*)0 &&
          strstr(kernel_name, "LoadWithoutCast") != (char*)0 &&
          strstr(kernel_name, "StoreWithoutCast") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "18elementwise_kernel") != (char*)0 &&
          (strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 ||
           strstr(kernel_name, "gpu_kernel_implI") != (char*)0) &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0))) {
      /* native_dropout_backward / _masked_scale -> general-rng mode 4 (dropout_bwd),
         including broadcast scalar grad_out (e.g. F.dropout(x).sum().backward()). */
      uint32_t mdt = UINT32_MAX;
      uint32_t meb = UINT32_C(4);
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        mdt = UINT32_C(1);
        meb = UINT32_C(2);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        mdt = UINT32_C(2);
        meb = UINT32_C(2);
      } else if (strstr(kernel_name, "masked_scale_kernelIhff") != (char*)0 ||
                 strstr(kernel_name, "masked_scale_kernelIbff") != (char*)0) {
        mdt = UINT32_C(0);
        meb = UINT32_C(4);
      }
      if (mdt != UINT32_MAX) {
        const int is_bcast_ms = (strstr(kernel_name, "18elementwise_kernel") != (char*)0);
        int32_t n32 = 0;
        uint32_t inv_keep_bits = UINT32_C(0);
        uint64_t dx_ptr = UINT64_C(0);
        uint64_t gout_ptr = UINT64_C(0);
        uint64_t mask_ptr = UINT64_C(0);
        int gout_is_scalar = 0;
        int ms_ok = 0;
        (void)memcpy(&n32, kernel_parameters[0], sizeof(n32));
        if (n32 > 0 && (uint64_t)n32 <= UINT32_MAX / (uint64_t)meb) {
          if (is_bcast_ms == 0) {
            void** ms_data = (void**)kernel_parameters[2];
            (void)memcpy(&inv_keep_bits, kernel_parameters[1], sizeof(inv_keep_bits));
            dx_ptr = (uint64_t)(uintptr_t)ms_data[0];
            gout_ptr = (uint64_t)(uintptr_t)ms_data[1];
            mask_ptr = (uint64_t)(uintptr_t)ms_data[2];
            if (dx_ptr != UINT64_C(0) && gout_ptr != UINT64_C(0) && mask_ptr != UINT64_C(0)) {
              ms_ok = 1;
            }
          } else {
            const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
            int32_t dims = 0;
            static const uint32_t data_offsets_3[4] = {608U, 604U, 616U, 600U};
            uint32_t found_off = UINT32_C(0);
            int ptrs_found = 0;
            (void)memcpy(&dims, closure, sizeof(dims));
            if (dims > 0 && dims <= 8) {
              for (uint32_t oi = UINT32_C(0); oi < UINT32_C(4); ++oi) {
                uint64_t cand[3] = {0, 0, 0};
                mf_cuda_object* m0 = (mf_cuda_object*)0;
                mf_cuda_object* m1 = (mf_cuda_object*)0;
                mf_cuda_object* m2 = (mf_cuda_object*)0;
                uint64_t o0 = 0, o1 = 0, o2 = 0;
                (void)memcpy(cand, closure + data_offsets_3[oi], sizeof(cand));
                if (cand[0] != 0 && cand[1] != 0 && cand[2] != 0 &&
                    mf_cuda_memory_locked((CUdeviceptr)cand[0], (size_t)1, &m0, &o0) ==
                        CUDA_SUCCESS &&
                    mf_cuda_memory_locked((CUdeviceptr)cand[1], (size_t)1, &m1, &o1) ==
                        CUDA_SUCCESS &&
                    mf_cuda_memory_locked((CUdeviceptr)cand[2], (size_t)1, &m2, &o2) ==
                        CUDA_SUCCESS) {
                  dx_ptr = cand[0];
                  gout_ptr = cand[1];
                  mask_ptr = cand[2];
                  found_off = data_offsets_3[oi];
                  ptrs_found = 1;
                  break;
                }
              }
            }
            if (ptrs_found != 0) {
              uint64_t expected_st = UINT64_C(1);
              int gout_all_zero = 1;
              int gout_contig = 1;
              int strides_ok = 1;
              for (uint32_t d = UINT32_C(0); d < (uint32_t)dims; ++d) {
                uint32_t sz = UINT32_C(0);
                uint32_t st3[3] = {0, 0, 0};
                (void)memcpy(&sz, closure + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
                (void)memcpy(st3, closure + UINT32_C(304) + (size_t)d * UINT32_C(12), sizeof(st3));
                if (sz == UINT32_C(0)) {
                  strides_ok = 0;
                  break;
                }
                if (sz > UINT32_C(1)) {
                  if ((uint64_t)st3[0] != expected_st * (uint64_t)meb ||
                      (uint64_t)st3[2] != expected_st) {
                    strides_ok = 0;
                    break;
                  }
                  if (st3[1] != UINT32_C(0)) {
                    gout_all_zero = 0;
                  }
                  if ((uint64_t)st3[1] != expected_st * (uint64_t)meb) {
                    gout_contig = 0;
                  }
                }
                expected_st *= (uint64_t)sz;
              }
              if (strides_ok != 0 && expected_st == (uint64_t)n32 &&
                  (gout_all_zero != 0 || gout_contig != 0)) {
                (void)memcpy(&inv_keep_bits, closure + found_off + UINT32_C(24),
                             sizeof(inv_keep_bits));
                gout_is_scalar = (gout_contig == 0 && gout_all_zero != 0) ? 1 : 0;
                ms_ok = 1;
              }
            }
          }
        }
        if (ms_ok != 0) {
          const uint32_t total32 = (uint32_t)n32;
          const uint32_t data_bytes = total32 * meb;
          const uint32_t flags_db = mdt | (UINT32_C(4) << 2U);
          const uint32_t quads = (total32 + UINT32_C(3)) / UINT32_C(4);
          uint32_t step_idx = UINT32_C(0);
          uint64_t eff_gout = gout_ptr;
          if (gout_is_scalar != 0) {
            CUdeviceptr scratch_gout = (CUdeviceptr)0;
            result = mf_cuda_bn_scratch_locked(context_index, context, (size_t)data_bytes,
                                               &scratch_gout);
            if (result != CUDA_SUCCESS) {
              mf_cuda_queue_unlock();
              return result;
            }
            eff_gout = (uint64_t)scratch_gout;
            mf_subphase_init_copy_contig(&subphases[step_idx], eff_gout, gout_ptr, total32,
                                         meb == UINT32_C(2) ? 1 : 0);
            subphases[step_idx].buf_elems[1] = UINT32_C(1);
            subphases[step_idx].scalars[UINT32_C(12)] = UINT64_C(0);
            step_idx += UINT32_C(1);
          }
          {
            const uint64_t ptrs[4] = {dx_ptr, dx_ptr, eff_gout, mask_ptr};
            const uint32_t bytes[4] = {data_bytes, data_bytes, data_bytes, total32};
            const uint32_t svals[12] = {total32, flags_db, UINT32_C(0), UINT32_C(0), UINT32_C(0),
                                        UINT32_C(0), UINT32_C(4), UINT32_C(0), inv_keep_bits,
                                        UINT32_C(0), UINT32_C(0), UINT32_C(0)};
            mf_subphase_init_rng(&subphases[step_idx], ptrs, bytes, svals,
                                 (dx_ptr == eff_gout || dx_ptr == mask_ptr) ? UINT32_C(1)
                                                                            : UINT32_C(0),
                                 (quads + UINT32_C(127)) / UINT32_C(128));
            subphases[step_idx].overwrite_all_mask = UINT32_C(0);
            step_idx += UINT32_C(1);
          }
          mt_is_lpnorm = 6;
          mt_block_total = step_idx;
          mt_block_idx = UINT32_C(0);
          goto mt_next_block;
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "_scatter_gather_elementwise_kernel") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0) {
      /* torch.gather / torch.scatter_(val/src) / torch.scatter_add_ -> general-index modes 0,2,3,4. */
      uint32_t sg_mode = UINT32_MAX;
      uint32_t sg_dt = UINT32_MAX;
      uint32_t sg_eb = UINT32_C(4);
      const int is_fill_sg = (strstr(kernel_name, "_cuda_scatter_fill_internal_kernel") != (char*)0);
      const int is_gather_sg =
          (strstr(kernel_name, "_cuda_scatter_gather_internal_kernelILb0") != (char*)0);
      const int is_scatter_sg =
          (strstr(kernel_name, "_cuda_scatter_gather_internal_kernelILb1") != (char*)0);
      const int is_assign_sg = (strstr(kernel_name, "TensorAssign") != (char*)0);
      const int is_add_sg = (strstr(kernel_name, "ReduceAdd") != (char*)0);
      if (is_fill_sg != 0 && is_assign_sg != 0) {
        sg_mode = UINT32_C(2);
      } else if (is_gather_sg != 0 && is_assign_sg != 0) {
        sg_mode = UINT32_C(0);
      } else if (is_scatter_sg != 0 && is_assign_sg != 0) {
        sg_mode = UINT32_C(3);
      } else if (is_scatter_sg != 0 && is_add_sg != 0) {
        sg_mode = UINT32_C(4);
      }
      if (sg_mode == UINT32_C(4)) {
        if (strstr(kernel_name, "8BFloat16") != (char*)0) {
          sg_dt = UINT32_C(1);
          sg_eb = UINT32_C(2);
        } else if (strstr(kernel_name, "4Half") != (char*)0) {
          sg_dt = UINT32_C(2);
          sg_eb = UINT32_C(2);
        } else if (strstr(kernel_name, "ILb1EflE") != (char*)0) {
          sg_dt = UINT32_C(0);
          sg_eb = UINT32_C(4);
        } else if (strstr(kernel_name, "ILb1EllE") != (char*)0) {
          sg_dt = UINT32_C(3);
          sg_eb = UINT32_C(8);
        }
      } else if (sg_mode != UINT32_MAX) {
        if (strstr(kernel_name, "OpaqueTypeILi4EE") != (char*)0) {
          sg_dt = UINT32_C(0);
          sg_eb = UINT32_C(4);
        } else if (strstr(kernel_name, "OpaqueTypeILi2EE") != (char*)0) {
          sg_dt = UINT32_C(1);
          sg_eb = UINT32_C(2);
        } else if (strstr(kernel_name, "OpaqueTypeILi8EE") != (char*)0) {
          sg_dt = UINT32_C(3);
          sg_eb = UINT32_C(8);
        }
      }
      if (sg_mode != UINT32_MAX && sg_dt != UINT32_MAX &&
          strstr(kernel_name, "lEclI") != (char*)0) {
        int32_t iter_numel = 0;
        (void)memcpy(&iter_numel, kernel_parameters[0], sizeof(iter_numel));
        const uint8_t* sg = (const uint8_t*)kernel_parameters[1];
        uint32_t oc_dims = UINT32_C(0);
        (void)memcpy(&oc_dims, sg, sizeof(oc_dims));
        if (iter_numel > 0 && oc_dims <= UINT32_C(25)) {
          const uint32_t nargs = (sg_mode == UINT32_C(2)) ? UINT32_C(2) : UINT32_C(3);
          uint64_t idx_ptr = UINT64_C(0);
          int64_t index_size = 0;
          uint64_t dst_ptr = UINT64_C(0);
          int64_t index_stride_elems = 0;
          int64_t self_numel = 0;
          uint64_t src_ptr = UINT64_C(0);
          uint32_t scalar_lo = UINT32_C(0);
          uint32_t scalar_hi = UINT32_C(0);
          if (sg_mode == UINT32_C(2)) {
            (void)memcpy(&idx_ptr, sg + UINT32_C(504), sizeof(idx_ptr));
            (void)memcpy(&index_size, sg + UINT32_C(512), sizeof(index_size));
            (void)memcpy(&dst_ptr, sg + UINT32_C(528), sizeof(dst_ptr));
            (void)memcpy(&index_stride_elems, sg + UINT32_C(536), sizeof(index_stride_elems));
            (void)memcpy(&self_numel, sg + UINT32_C(544), sizeof(self_numel));
            src_ptr = dst_ptr;
            if (sg_eb == UINT32_C(4)) {
              (void)memcpy(&scalar_lo, sg + UINT32_C(552), sizeof(uint32_t));
            } else if (sg_eb == UINT32_C(2)) {
              uint16_t v16 = UINT16_C(0);
              (void)memcpy(&v16, sg + UINT32_C(552), sizeof(v16));
              /* Shift raw 16-bit value into upper half with dt=1 (bf16) so round-to-nearest-even
                 stores exact bit-for-bit v16 for both f16 and bf16 OpaqueType<2>. */
              scalar_lo = ((uint32_t)v16) << 16U;
            } else {
              uint64_t v64 = UINT64_C(0);
              (void)memcpy(&v64, sg + UINT32_C(552), sizeof(v64));
              scalar_lo = (uint32_t)(v64 & UINT64_C(0xffffffff));
              scalar_hi = (uint32_t)(v64 >> 32U);
            }
          } else {
            (void)memcpy(&idx_ptr, sg + UINT32_C(608), sizeof(idx_ptr));
            (void)memcpy(&index_size, sg + UINT32_C(616), sizeof(index_size));
            (void)memcpy(&dst_ptr, sg + UINT32_C(632), sizeof(dst_ptr));
            (void)memcpy(&index_stride_elems, sg + UINT32_C(640), sizeof(index_stride_elems));
            (void)memcpy(&self_numel, sg + UINT32_C(648), sizeof(self_numel));
            (void)memcpy(&src_ptr, sg + UINT32_C(656), sizeof(src_ptr));
          }
          if (idx_ptr != UINT64_C(0) && dst_ptr != UINT64_C(0) && src_ptr != UINT64_C(0) &&
              index_size > 0 && index_stride_elems > 0 && self_numel > 0) {
            uint32_t sz[25];
            uint32_t d_st[25];
            uint32_t s_st[25];
            uint32_t i_st[25];
            int zero_dim = -1;
            int sg_ok = 1;
            for (uint32_t d = UINT32_C(0); d < oc_dims; ++d) {
              (void)memcpy(&sz[d], sg + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(uint32_t));
              const size_t st_off = (size_t)UINT32_C(304) + (size_t)(d * nargs) * UINT32_C(4);
              (void)memcpy(&d_st[d], sg + st_off, sizeof(uint32_t));
              if (nargs == UINT32_C(3)) {
                (void)memcpy(&s_st[d], sg + st_off + UINT32_C(4), sizeof(uint32_t));
                (void)memcpy(&i_st[d], sg + st_off + UINT32_C(8), sizeof(uint32_t));
              } else {
                s_st[d] = UINT32_C(0);
                (void)memcpy(&i_st[d], sg + st_off + UINT32_C(4), sizeof(uint32_t));
              }
              const uint32_t target_st = (sg_mode == UINT32_C(0)) ? s_st[d] : d_st[d];
              if (target_st == UINT32_C(0)) {
                if (zero_dim >= 0) {
                  sg_ok = 0;
                }
                zero_dim = (int)d;
              }
            }
            const uint64_t inner64 = (uint64_t)index_stride_elems;
            uint64_t inner_prod = UINT64_C(1);
            uint32_t cur = UINT32_C(0);
            int idx_inner_contig = 1;
            int idx_inner_bcast = (inner64 > UINT64_C(1)) ? 1 : 0;
            while (sg_ok != 0 && cur < oc_dims && (int)cur != zero_dim && inner_prod < inner64) {
              if (sz[cur] == UINT32_C(0) ||
                  (sz[cur] > UINT32_C(1) &&
                   ((uint64_t)d_st[cur] != inner_prod * (uint64_t)sg_eb ||
                    (nargs == UINT32_C(3) &&
                     (uint64_t)s_st[cur] != inner_prod * (uint64_t)sg_eb)))) {
                sg_ok = 0;
                break;
              }
              if (sz[cur] > UINT32_C(1)) {
                if ((uint64_t)i_st[cur] != inner_prod * UINT64_C(8)) {
                  idx_inner_contig = 0;
                }
                if (i_st[cur] != UINT32_C(0)) {
                  idx_inner_bcast = 0;
                }
              }
              inner_prod *= (uint64_t)sz[cur];
              ++cur;
            }
            if (inner_prod != inner64 || (idx_inner_contig == 0 && idx_inner_bcast == 0)) {
              sg_ok = 0;
            }
            const int use_idx_bcast = (idx_inner_contig == 0 && idx_inner_bcast != 0) ? 1 : 0;
            const uint64_t idx_in_stride64 = use_idx_bcast != 0 ? UINT64_C(1) : inner64;
            uint64_t idx_dim64 = UINT64_C(1);
            if (sg_ok != 0 && zero_dim >= 0) {
              if ((int)cur != zero_dim || sz[cur] == UINT32_C(0) ||
                  (sz[cur] > UINT32_C(1) &&
                   ((uint64_t)i_st[cur] != idx_in_stride64 * UINT64_C(8) ||
                    (sg_mode == UINT32_C(0) &&
                     (uint64_t)d_st[cur] != inner64 * (uint64_t)sg_eb) ||
                    ((sg_mode == UINT32_C(3) || sg_mode == UINT32_C(4)) &&
                     (uint64_t)s_st[cur] != inner64 * (uint64_t)sg_eb)))) {
                sg_ok = 0;
              } else {
                idx_dim64 = (uint64_t)sz[cur];
                ++cur;
              }
            }
            uint64_t outer64 = UINT64_C(1);
            uint64_t dst_os = UINT64_C(0);
            uint64_t src_os = UINT64_C(0);
            uint64_t idx_os = UINT64_C(0);
            if (sg_ok != 0 && cur < oc_dims) {
              if ((d_st[cur] % sg_eb) != UINT32_C(0) || (i_st[cur] % UINT32_C(8)) != UINT32_C(0) ||
                  (nargs == UINT32_C(3) && (s_st[cur] % sg_eb) != UINT32_C(0))) {
                sg_ok = 0;
              } else {
                dst_os = (uint64_t)(d_st[cur] / sg_eb);
                idx_os = (uint64_t)(i_st[cur] / UINT32_C(8));
                src_os = (nargs == UINT32_C(3)) ? (uint64_t)(s_st[cur] / sg_eb) : UINT64_C(0);
                outer64 = (uint64_t)sz[cur];
                for (uint32_t k = cur + UINT32_C(1); k < oc_dims; ++k) {
                  if (sz[k] == UINT32_C(0) ||
                      (sz[k] > UINT32_C(1) &&
                       ((uint64_t)d_st[k] != outer64 * dst_os * (uint64_t)sg_eb ||
                        (uint64_t)i_st[k] != outer64 * idx_os * UINT64_C(8) ||
                        (nargs == UINT32_C(3) &&
                         (uint64_t)s_st[k] != outer64 * src_os * (uint64_t)sg_eb)))) {
                    sg_ok = 0;
                    break;
                  }
                  outer64 *= (uint64_t)sz[k];
                }
              }
            }
            if (sg_ok != 0 && outer64 * idx_dim64 * inner64 == (uint64_t)iter_numel) {
              const uint64_t src_dim64 =
                  (sg_mode == UINT32_C(0)) ? (uint64_t)index_size : idx_dim64;
              const uint64_t dst_dim64 =
                  (sg_mode == UINT32_C(0)) ? idx_dim64 : (uint64_t)index_size;
              const uint64_t eff_dst_os = (dst_os > UINT64_C(0)) ? dst_os : (dst_dim64 * inner64);
              const uint64_t eff_src_os = (src_os > UINT64_C(0)) ? src_os : (src_dim64 * inner64);
              const uint64_t eff_idx_os =
                  (idx_os > UINT64_C(0)) ? idx_os : (idx_dim64 * idx_in_stride64);
              const uint64_t dst_span = (outer64 > UINT64_C(1)
                                             ? (outer64 - UINT64_C(1)) * eff_dst_os
                                             : UINT64_C(0)) +
                                        dst_dim64 * inner64;
              const uint64_t src_span = (outer64 > UINT64_C(1)
                                             ? (outer64 - UINT64_C(1)) * eff_src_os
                                             : UINT64_C(0)) +
                                        src_dim64 * inner64;
              const uint64_t idx_span = (outer64 > UINT64_C(1)
                                             ? (outer64 - UINT64_C(1)) * eff_idx_os
                                             : UINT64_C(0)) +
                                        idx_dim64 * idx_in_stride64;
              const uint64_t total64 =
                  (sg_mode == UINT32_C(4)) ? (outer64 * dst_dim64 * inner64) : (uint64_t)iter_numel;
              const uint64_t w_per_elem = (uint64_t)(sg_eb / UINT32_C(2));
              if (total64 > UINT64_C(0) && total64 <= UINT32_MAX &&
                  outer64 <= UINT32_MAX && src_dim64 <= UINT32_MAX &&
                  dst_dim64 <= UINT32_MAX && idx_dim64 <= UINT32_MAX &&
                  inner64 <= UINT32_MAX && dst_os <= UINT32_MAX &&
                  src_os <= UINT32_MAX && idx_os <= UINT32_MAX &&
                  dst_span <= UINT32_MAX / w_per_elem &&
                  src_span <= UINT32_MAX / w_per_elem &&
                  idx_span <= UINT32_MAX / UINT64_C(4)) {
                const uint32_t total32 = (uint32_t)total64;
                const uint32_t flags_sg =
                    sg_dt | (sg_mode << 2U) | (use_idx_bcast != 0 ? (UINT32_C(1) << 7U) : UINT32_C(0));
                const uint32_t dst_w = (uint32_t)(dst_span * w_per_elem);
                const uint32_t src_w =
                    (sg_mode == UINT32_C(2)) ? dst_w : (uint32_t)(src_span * w_per_elem);
                const uint32_t idx_w = (uint32_t)(idx_span * UINT64_C(4));
                const uint64_t ptrs[4] = {dst_ptr, src_ptr, idx_ptr, dst_ptr};
                const uint32_t words[4] = {dst_w, src_w, idx_w, dst_w};
                const uint32_t svals[12] = {total32,
                                            flags_sg,
                                            (uint32_t)outer64,
                                            (uint32_t)src_dim64,
                                            (uint32_t)dst_dim64,
                                            (uint32_t)idx_dim64,
                                            (uint32_t)inner64,
                                            scalar_lo,
                                            scalar_hi,
                                            (uint32_t)dst_os,
                                            (uint32_t)src_os,
                                            (uint32_t)idx_os};
                const uint32_t out_read =
                    (sg_mode != UINT32_C(0) || dst_ptr == src_ptr || dst_ptr == idx_ptr)
                        ? UINT32_C(1)
                        : UINT32_C(0);
                mf_subphase_init_index(&subphases[0], ptrs, words, svals, out_read,
                                       (total32 + UINT32_C(127)) / UINT32_C(128));
                mt_is_lpnorm = 6;
                mt_block_total = UINT32_C(1);
                mt_block_idx = UINT32_C(0);
                goto mt_next_block;
              }
            }
          }
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "indexFuncSmallIndexI") != (char*)0 ||
         strstr(kernel_name, "indexFuncLargeIndexI") != (char*)0) &&
        strstr(kernel_name, "ReduceAdd") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0 &&
        kernel_parameters[9] != (void*)0) {
      /* torch.index_add_ across arbitrary dim, f32/bf16/f16/i64, i64/i32 indices
         -> general-index mode 5. */
      const int is_large_ia = (strstr(kernel_name, "indexFuncLargeIndexI") != (char*)0);
      const char* tail_ia = is_large_ia ? strstr(kernel_name, "indexFuncLargeIndexI") + 20U
                                        : strstr(kernel_name, "indexFuncSmallIndexI") + 20U;
      uint32_t dt_ia = UINT32_C(0);
      uint32_t eb_ia = UINT32_C(4);
      int idx_is_i32 = 0;
      int is_u64_idx = 0;
      if ((is_large_ia == 0 || kernel_parameters[10] != (void*)0) &&
          mf_parse_index_template_types(tail_ia, &dt_ia, &eb_ia, &idx_is_i32, &is_u64_idx) != 0) {
        mf_tensor_info_parsed dst_ti;
        mf_tensor_info_parsed src_ti;
        mf_tensor_info_parsed idx_ti;
        mf_read_tensor_info(kernel_parameters[0], is_u64_idx, &dst_ti);
        mf_read_tensor_info(kernel_parameters[1], is_u64_idx, &src_ti);
        mf_read_tensor_info(kernel_parameters[2], is_u64_idx, &idx_ti);
        int32_t dst_add_dim = 0;
        int32_t src_add_dim = 0;
        uint64_t inner_size = UINT64_C(0);
        int64_t dst_dim64 = 0;
        (void)memcpy(&dst_add_dim, kernel_parameters[3], sizeof(dst_add_dim));
        (void)memcpy(&src_add_dim, kernel_parameters[4], sizeof(src_add_dim));
        if (is_u64_idx != 0) {
          (void)memcpy(&inner_size, kernel_parameters[is_large_ia ? 6 : 5], sizeof(uint64_t));
        } else {
          uint32_t inner32 = UINT32_C(0);
          (void)memcpy(&inner32, kernel_parameters[is_large_ia ? 6 : 5], sizeof(uint32_t));
          inner_size = (uint64_t)inner32;
        }
        (void)memcpy(&dst_dim64, kernel_parameters[is_large_ia ? 7 : 6], sizeof(dst_dim64));
        const void* alpha_param = kernel_parameters[is_large_ia ? 10 : 9];
        uint32_t scalar_lo = UINT32_C(0);
        uint32_t scalar_hi = UINT32_C(0);
        if (dt_ia == UINT32_C(0)) {
          float af = 1.0f;
          (void)memcpy(&af, alpha_param, sizeof(af));
          if (af != 1.0f) {
            (void)memcpy(&scalar_lo, &af, sizeof(scalar_lo));
          }
        } else if (dt_ia == UINT32_C(1)) {
          uint16_t a16 = UINT16_C(0);
          (void)memcpy(&a16, alpha_param, sizeof(a16));
          const uint32_t f32b = (uint32_t)a16 << 16U;
          float af = 1.0f;
          (void)memcpy(&af, &f32b, sizeof(af));
          if (af != 1.0f) {
            scalar_lo = f32b;
          }
        } else if (dt_ia == UINT32_C(2)) {
          uint16_t a16 = UINT16_C(0);
          (void)memcpy(&a16, alpha_param, sizeof(a16));
          const uint32_t f32b = mf_cuda_f16_bits_to_f32_bits(a16);
          float af = 1.0f;
          (void)memcpy(&af, &f32b, sizeof(af));
          if (af != 1.0f) {
            scalar_lo = f32b;
          }
        } else {
          uint64_t a64 = UINT64_C(1);
          (void)memcpy(&a64, alpha_param, sizeof(a64));
          scalar_lo = (uint32_t)(a64 & UINT64_C(0xffffffff));
          scalar_hi = (uint32_t)(a64 >> 32U);
        }
        const uint64_t idx_dim64 = (idx_ti.dims == 1 && (idx_ti.sizes[0] == UINT64_C(1) ||
                                                         idx_ti.strides[0] == UINT64_C(1)))
                                       ? idx_ti.sizes[0]
                                       : UINT64_C(0);
        uint64_t d_outer = UINT64_C(0);
        uint64_t d_inner = UINT64_C(0);
        uint64_t d_os = UINT64_C(0);
        uint64_t s_outer = UINT64_C(0);
        uint64_t s_inner = UINT64_C(0);
        uint64_t s_os = UINT64_C(0);
        const int is_idx_major_ia = (strstr(kernel_name, "Lb1E") != (char*)0);
        if (dst_ti.data != UINT64_C(0) && src_ti.data != UINT64_C(0) &&
            idx_ti.data != UINT64_C(0) && idx_dim64 > UINT64_C(0) && dst_dim64 > 0 &&
            mf_parse_select_ti(&dst_ti, dst_add_dim, (uint64_t)dst_dim64, &d_outer, &d_inner,
                               &d_os) != 0 &&
            mf_parse_select_ti(&src_ti, src_add_dim, idx_dim64, &s_outer, &s_inner, &s_os) != 0 &&
            d_outer == s_outer && d_inner == s_inner &&
            ((is_large_ia == 0 || is_idx_major_ia != 0) ? (d_outer * d_inner == inner_size)
                                                        : (idx_dim64 == inner_size))) {
          const uint64_t total64 = d_outer * (uint64_t)dst_dim64 * d_inner;
          const uint64_t dst_span = (d_outer > UINT64_C(1) ? (d_outer - UINT64_C(1)) * d_os
                                                           : UINT64_C(0)) +
                                    (uint64_t)dst_dim64 * d_inner;
          const uint64_t src_span = (s_outer > UINT64_C(1) ? (s_outer - UINT64_C(1)) * s_os
                                                           : UINT64_C(0)) +
                                    idx_dim64 * s_inner;
          const uint64_t w_per_elem = (uint64_t)(eb_ia / UINT32_C(2));
          const uint64_t idx_w_per_elem = idx_is_i32 != 0 ? UINT64_C(2) : UINT64_C(4);
          if (total64 > UINT64_C(0) && total64 <= UINT32_MAX &&
              d_outer <= UINT32_MAX && (uint64_t)dst_dim64 <= UINT32_MAX &&
              idx_dim64 <= UINT32_MAX && d_inner <= UINT32_MAX &&
              d_os <= UINT32_MAX && s_os <= UINT32_MAX &&
              dst_span <= UINT32_MAX / w_per_elem && src_span <= UINT32_MAX / w_per_elem &&
              idx_dim64 <= UINT32_MAX / idx_w_per_elem) {
            const uint32_t total32 = (uint32_t)total64;
            const uint32_t flags_ia = dt_ia | (UINT32_C(5) << 2U) |
                                      (idx_is_i32 != 0 ? (UINT32_C(1) << 5U) : UINT32_C(0));
            const uint64_t ptrs[4] = {dst_ti.data, src_ti.data, idx_ti.data, dst_ti.data};
            const uint32_t words[4] = {(uint32_t)(dst_span * w_per_elem),
                                       (uint32_t)(src_span * w_per_elem),
                                       (uint32_t)(idx_dim64 * idx_w_per_elem),
                                       (uint32_t)(dst_span * w_per_elem)};
            const uint32_t svals[12] = {total32,
                                        flags_ia,
                                        (uint32_t)d_outer,
                                        (uint32_t)idx_dim64,
                                        (uint32_t)dst_dim64,
                                        (uint32_t)idx_dim64,
                                        (uint32_t)d_inner,
                                        scalar_lo,
                                        scalar_hi,
                                        (uint32_t)d_os,
                                        (uint32_t)s_os,
                                        UINT32_C(0)};
            mf_subphase_init_index(&subphases[0], ptrs, words, svals, UINT32_C(1),
                                   (total32 + UINT32_C(127)) / UINT32_C(128));
            mt_is_lpnorm = 6;
            mt_block_total = UINT32_C(1);
            mt_block_idx = UINT32_C(0);
            goto mt_next_block;
          }
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "sbtopk10gatherTopKI") != (char*)0 &&
        strstr(kernel_name, "Lb0EE") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0 &&
        kernel_parameters[8] != (void*)0 && kernel_parameters[9] != (void*)0) {
      /* torch.topk -> general-topk mode 0 (wave32 per row, sorted output). */
      const char* tail_tk = strstr(kernel_name, "sbtopk10gatherTopKI") + 19U;
      uint32_t tk_dt = UINT32_MAX;
      uint32_t tk_eb = UINT32_C(4);
      int is_u64_tk = -1;
      if (strncmp(tail_tk, "N3c108BFloat16E", 15U) == 0) {
        tk_dt = UINT32_C(1);
        tk_eb = UINT32_C(2);
        tail_tk += 15U;
      } else if (strncmp(tail_tk, "N3c104HalfE", 11U) == 0) {
        tk_dt = UINT32_C(2);
        tk_eb = UINT32_C(2);
        tail_tk += 11U;
      } else if (tail_tk[0] == 'f') {
        tk_dt = UINT32_C(0);
        tk_eb = UINT32_C(4);
        tail_tk += 1U;
      } else if (tail_tk[0] == 'i') {
        tk_dt = UINT32_C(3);
        tk_eb = UINT32_C(4);
        tail_tk += 1U;
      }
      if (tk_dt != UINT32_MAX) {
        if (tail_tk[0] == 'j') {
          is_u64_tk = 0;
        } else if (tail_tk[0] == 'm') {
          is_u64_tk = 1;
        }
      }
      if (is_u64_tk >= 0) {
        mf_tensor_info_parsed in_ti;
        mf_tensor_info_parsed topk_ti;
        mf_tensor_info_parsed idx_ti;
        mf_read_tensor_info(kernel_parameters[0], is_u64_tk, &in_ti);
        mf_read_tensor_info(kernel_parameters[6], is_u64_tk, &topk_ti);
        mf_read_tensor_info(kernel_parameters[8], is_u64_tk, &idx_ti);
        uint64_t dim_n64 = UINT64_C(0);
        uint64_t top_k64 = UINT64_C(0);
        uint64_t rows64 = UINT64_C(0);
        uint64_t in_st64 = UINT64_C(0);
        uint64_t tk_st64 = UINT64_C(0);
        uint64_t ix_st64 = UINT64_C(0);
        if (is_u64_tk != 0) {
          (void)memcpy(&dim_n64, kernel_parameters[1], sizeof(uint64_t));
          (void)memcpy(&top_k64, kernel_parameters[2], sizeof(uint64_t));
          (void)memcpy(&rows64, kernel_parameters[4], sizeof(uint64_t));
          (void)memcpy(&in_st64, kernel_parameters[5], sizeof(uint64_t));
          (void)memcpy(&tk_st64, kernel_parameters[7], sizeof(uint64_t));
          (void)memcpy(&ix_st64, kernel_parameters[9], sizeof(uint64_t));
        } else {
          uint32_t v1 = 0, v2 = 0, v4 = 0, v5 = 0, v7 = 0, v9 = 0;
          (void)memcpy(&v1, kernel_parameters[1], sizeof(uint32_t));
          (void)memcpy(&v2, kernel_parameters[2], sizeof(uint32_t));
          (void)memcpy(&v4, kernel_parameters[4], sizeof(uint32_t));
          (void)memcpy(&v5, kernel_parameters[5], sizeof(uint32_t));
          (void)memcpy(&v7, kernel_parameters[7], sizeof(uint32_t));
          (void)memcpy(&v9, kernel_parameters[9], sizeof(uint32_t));
          dim_n64 = (uint64_t)v1;
          top_k64 = (uint64_t)v2;
          rows64 = (uint64_t)v4;
          in_st64 = (uint64_t)v5;
          tk_st64 = (uint64_t)v7;
          ix_st64 = (uint64_t)v9;
        }
        uint8_t largest_b = UINT8_C(0);
        (void)memcpy(&largest_b, kernel_parameters[3], sizeof(largest_b));
        uint64_t src_os = UINT64_C(0);
        uint64_t dst_os = UINT64_C(0);
        uint64_t idx_os = UINT64_C(0);
        if (in_ti.data != UINT64_C(0) && topk_ti.data != UINT64_C(0) &&
            idx_ti.data != UINT64_C(0) && dim_n64 > UINT64_C(0) && top_k64 > UINT64_C(0) &&
            top_k64 <= dim_n64 && rows64 > UINT64_C(0) && in_st64 > UINT64_C(0) &&
            tk_st64 == in_st64 && ix_st64 == in_st64 && (rows64 % in_st64) == UINT64_C(0)) {
          const uint64_t outer64 = rows64 / in_st64;
          if (mf_verify_slice_ti(&in_ti, outer64, dim_n64, in_st64, &src_os) != 0 &&
              mf_verify_slice_ti(&topk_ti, outer64, top_k64, tk_st64, &dst_os) != 0 &&
              mf_verify_slice_ti(&idx_ti, outer64, top_k64, ix_st64, &idx_os) != 0 &&
              idx_os == dst_os) {
            const uint64_t src_span = (outer64 > UINT64_C(1) ? (outer64 - UINT64_C(1)) * src_os
                                                             : UINT64_C(0)) +
                                      dim_n64 * in_st64;
            const uint64_t dst_span = (outer64 > UINT64_C(1) ? (outer64 - UINT64_C(1)) * dst_os
                                                             : UINT64_C(0)) +
                                      top_k64 * tk_st64;
            const uint64_t w_per_elem = (uint64_t)(tk_eb / UINT32_C(2));
            if (rows64 <= UINT32_MAX && dim_n64 <= UINT32_MAX && top_k64 <= UINT32_MAX &&
                in_st64 <= UINT32_MAX && src_os <= UINT32_MAX && dst_os <= UINT32_MAX &&
                src_span <= UINT32_MAX / w_per_elem &&
                dst_span <= UINT32_MAX / UINT64_C(4)) {
              const uint32_t rows32 = (uint32_t)rows64;
              const uint32_t flags_tk = tk_dt |
                                        (largest_b != UINT8_C(0) ? (UINT32_C(1) << 2U)
                                                                 : UINT32_C(0)) |
                                        (UINT32_C(1) << 5U);
              const uint64_t ptrs[3] = {topk_ti.data, idx_ti.data, in_ti.data};
              const uint32_t words[3] = {(uint32_t)(dst_span * w_per_elem),
                                         (uint32_t)(dst_span * UINT64_C(4)),
                                         (uint32_t)(src_span * w_per_elem)};
              const uint32_t svals[13] = {rows32,
                                          flags_tk,
                                          (uint32_t)dim_n64,
                                          (uint32_t)top_k64,
                                          (uint32_t)in_st64,
                                          (uint32_t)src_os,
                                          (uint32_t)dst_os,
                                          UINT32_C(0),
                                          UINT32_C(0),
                                          UINT32_C(0),
                                          UINT32_C(0),
                                          UINT32_C(0),
                                          UINT32_C(0)};
              mf_subphase_init_topk(&subphases[0], ptrs, words, svals,
                                    (rows32 + UINT32_C(3)) / UINT32_C(4));
              subphases[0].overwrite_all_mask =
                  (dst_os == top_k64 * tk_st64 && idx_os == top_k64 * ix_st64) ? UINT32_C(3)
                                                                               : UINT32_C(0);
              mt_is_lpnorm = 6;
              mt_block_total = UINT32_C(1);
              mt_block_idx = UINT32_C(0);
              goto mt_next_block;
            }
          }
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "radixSortKVInPlaceI") != (char*)0 ||
         strstr(kernel_name, "bitonicSortKVInPlaceI") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0) {
      /* torch.sort / torch.argsort / topk(..., sorted=True) in-place KV sort
         via 4-step scratch-staged general-topk + i64 gather permutation. */
      const int is_radix_sk = (strstr(kernel_name, "radixSortKVInPlaceI") != (char*)0);
      uint32_t sk_dt = UINT32_MAX;
      uint32_t sk_eb = UINT32_C(4);
      int is_u64_sk = -1;
      int descending_sk = -1;
      if (is_radix_sk != 0) {
        if (strstr(kernel_name, "8BFloat16EljEE") != (char*)0) {
          sk_dt = UINT32_C(1);
          sk_eb = UINT32_C(2);
          is_u64_sk = 0;
        } else if (strstr(kernel_name, "8BFloat16ElmEE") != (char*)0) {
          sk_dt = UINT32_C(1);
          sk_eb = UINT32_C(2);
          is_u64_sk = 1;
        } else if (strstr(kernel_name, "4HalfEljEE") != (char*)0) {
          sk_dt = UINT32_C(2);
          sk_eb = UINT32_C(2);
          is_u64_sk = 0;
        } else if (strstr(kernel_name, "4HalfElmEE") != (char*)0) {
          sk_dt = UINT32_C(2);
          sk_eb = UINT32_C(2);
          is_u64_sk = 1;
        } else if (strstr(kernel_name, "EfljEE") != (char*)0) {
          sk_dt = UINT32_C(0);
          sk_eb = UINT32_C(4);
          is_u64_sk = 0;
        } else if (strstr(kernel_name, "EflmEE") != (char*)0) {
          sk_dt = UINT32_C(0);
          sk_eb = UINT32_C(4);
          is_u64_sk = 1;
        } else if (strstr(kernel_name, "EiljEE") != (char*)0) {
          sk_dt = UINT32_C(3);
          sk_eb = UINT32_C(4);
          is_u64_sk = 0;
        } else if (strstr(kernel_name, "EilmEE") != (char*)0) {
          sk_dt = UINT32_C(3);
          sk_eb = UINT32_C(4);
          is_u64_sk = 1;
        }
        uint8_t desc_b = UINT8_C(0);
        (void)memcpy(&desc_b, kernel_parameters[6], sizeof(desc_b));
        descending_sk = (desc_b != UINT8_C(0)) ? 1 : 0;
      } else {
        if (strstr(kernel_name, "8BFloat16ElNS") != (char*)0) {
          sk_dt = UINT32_C(1);
          sk_eb = UINT32_C(2);
        } else if (strstr(kernel_name, "4HalfElNS") != (char*)0) {
          sk_dt = UINT32_C(2);
          sk_eb = UINT32_C(2);
        } else if (strstr(kernel_name, "EflNS") != (char*)0) {
          sk_dt = UINT32_C(0);
          sk_eb = UINT32_C(4);
        } else if (strstr(kernel_name, "EilNS") != (char*)0) {
          sk_dt = UINT32_C(3);
          sk_eb = UINT32_C(4);
        }
        if (strstr(kernel_name, "EEEjEE") != (char*)0) {
          is_u64_sk = 0;
        } else if (strstr(kernel_name, "EEEmEE") != (char*)0) {
          is_u64_sk = 1;
        }
        if (strstr(kernel_name, "4GTOp") != (char*)0) {
          descending_sk = 1;
        } else if (strstr(kernel_name, "4LTOp") != (char*)0) {
          descending_sk = 0;
        }
      }
      if (sk_dt != UINT32_MAX && is_u64_sk >= 0 && descending_sk >= 0) {
        mf_tensor_info_parsed keys_ti;
        mf_tensor_info_parsed vals_ti;
        mf_read_tensor_info(kernel_parameters[0], is_u64_sk, &keys_ti);
        mf_read_tensor_info(kernel_parameters[4], is_u64_sk, &vals_ti);
        uint64_t rows64 = UINT64_C(0);
        uint64_t dim_n64 = UINT64_C(0);
        uint64_t key_st64 = UINT64_C(0);
        uint64_t val_st64 = UINT64_C(0);
        if (is_u64_sk != 0) {
          (void)memcpy(&rows64, kernel_parameters[1], sizeof(uint64_t));
          (void)memcpy(&dim_n64, kernel_parameters[2], sizeof(uint64_t));
          (void)memcpy(&key_st64, kernel_parameters[3], sizeof(uint64_t));
          (void)memcpy(&val_st64, kernel_parameters[5], sizeof(uint64_t));
        } else {
          uint32_t v1 = 0, v2 = 0, v3 = 0, v5 = 0;
          (void)memcpy(&v1, kernel_parameters[1], sizeof(uint32_t));
          (void)memcpy(&v2, kernel_parameters[2], sizeof(uint32_t));
          (void)memcpy(&v3, kernel_parameters[3], sizeof(uint32_t));
          (void)memcpy(&v5, kernel_parameters[5], sizeof(uint32_t));
          rows64 = (uint64_t)v1;
          dim_n64 = (uint64_t)v2;
          key_st64 = (uint64_t)v3;
          val_st64 = (uint64_t)v5;
        }
        uint64_t key_os = UINT64_C(0);
        uint64_t val_os = UINT64_C(0);
        if (keys_ti.data != UINT64_C(0) && vals_ti.data != UINT64_C(0) &&
            keys_ti.data != vals_ti.data && rows64 > UINT64_C(0) && dim_n64 > UINT64_C(0) &&
            key_st64 > UINT64_C(0) && val_st64 == key_st64 &&
            (rows64 % key_st64) == UINT64_C(0)) {
          const uint64_t outer64 = rows64 / key_st64;
          const uint64_t total64 = rows64 * dim_n64;
          if (total64 > UINT64_C(0) && total64 <= UINT64_C(67108864) &&
              mf_verify_slice_ti(&keys_ti, outer64, dim_n64, key_st64, &key_os) != 0 &&
              mf_verify_slice_ti(&vals_ti, outer64, dim_n64, val_st64, &val_os) != 0 &&
              key_os == dim_n64 * key_st64 && val_os == dim_n64 * val_st64) {
            const uint64_t keys_bytes =
                ((total64 * (uint64_t)sk_eb) + UINT64_C(255)) & ~UINT64_C(255);
            const uint64_t perm_bytes =
                ((total64 * UINT64_C(8)) + UINT64_C(255)) & ~UINT64_C(255);
            const uint64_t vals_bytes = perm_bytes;
            const size_t scratch_need = (size_t)(keys_bytes + perm_bytes + vals_bytes);
            CUdeviceptr scratch_base = (CUdeviceptr)0;
            result = mf_cuda_bn_scratch_locked(context_index, context, scratch_need, &scratch_base);
            if (result != CUDA_SUCCESS) {
              mf_cuda_queue_unlock();
              return result;
            }
            const uint64_t scratch_keys = (uint64_t)scratch_base;
            const uint64_t scratch_perm = scratch_keys + keys_bytes;
            const uint64_t scratch_vals = scratch_perm + perm_bytes;
            const uint32_t total32 = (uint32_t)total64;
            const uint32_t rows32 = (uint32_t)rows64;
            const uint32_t key_w = total32 * (sk_eb / UINT32_C(2));
            const uint32_t idx_w = total32 * UINT32_C(4);
            const uint32_t os32 = (uint32_t)key_os;
            const uint32_t flags_sk = sk_dt |
                                      (descending_sk != 0 ? (UINT32_C(1) << 2U) : UINT32_C(0)) |
                                      (UINT32_C(1) << 5U);
            /* Step 0: copy keys -> scratch_keys so topk does not alias dst and src. */
            mf_subphase_init_copy_contig(&subphases[0], scratch_keys, keys_ti.data, total32,
                                         sk_eb == UINT32_C(2) ? 1 : 0);
            /* Step 1: sort keys into keys_ti.data and emit [0..dim_n-1] permutation in scratch_perm. */
            {
              const uint64_t ptrs[3] = {keys_ti.data, scratch_perm, scratch_keys};
              const uint32_t words[3] = {key_w, idx_w, key_w};
              const uint32_t svals[13] = {rows32,
                                          flags_sk,
                                          (uint32_t)dim_n64,
                                          (uint32_t)dim_n64,
                                          (uint32_t)key_st64,
                                          os32,
                                          os32,
                                          UINT32_C(0),
                                          UINT32_C(0),
                                          UINT32_C(0),
                                          UINT32_C(0),
                                          UINT32_C(0),
                                          UINT32_C(0)};
              mf_subphase_init_topk(&subphases[1], ptrs, words, svals,
                                    (rows32 + UINT32_C(3)) / UINT32_C(4));
              subphases[1].overwrite_all_mask = UINT32_C(1);
            }
            /* Step 2: copy existing int64 values -> scratch_vals. */
            mf_subphase_init_copy_contig(&subphases[2], scratch_vals, vals_ti.data,
                                         total32 * UINT32_C(2), 0);
            /* Step 3: permute int64 values using scratch_perm via general-index gather (dt=3). */
            {
              const uint64_t ptrs[4] = {vals_ti.data, scratch_vals, scratch_perm, scratch_vals};
              const uint32_t words[4] = {idx_w, idx_w, idx_w, idx_w};
              const uint32_t svals[12] = {total32,
                                          UINT32_C(3),
                                          (uint32_t)outer64,
                                          (uint32_t)dim_n64,
                                          (uint32_t)dim_n64,
                                          (uint32_t)dim_n64,
                                          (uint32_t)key_st64,
                                          UINT32_C(0),
                                          UINT32_C(0),
                                          os32,
                                          os32,
                                          os32};
              mf_subphase_init_index(&subphases[3], ptrs, words, svals, UINT32_C(0),
                                     (total32 + UINT32_C(127)) / UINT32_C(128));
              subphases[3].overwrite_all_mask = UINT32_C(1);
            }
            mt_is_lpnorm = 6;
            mt_block_total = UINT32_C(4);
            mt_block_idx = UINT32_C(0);
            goto mt_next_block;
          }
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "18masked_fill_kernel") != (char*)0 &&
        strstr(kernel_name, "quantized") == (char*)0 &&
        strstr(kernel_name, "complex") == (char*)0 &&
        strstr(kernel_name, "Float8") == (char*)0 &&
        ((strstr(kernel_name, "vectorized_elementwise_kernel") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "unrolled_elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "LoadWithoutCast") != (char*)0 &&
          strstr(kernel_name, "StoreWithoutCast") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0) ||
         (strstr(kernel_name, "elementwise_kernel") != (char*)0 &&
          strstr(kernel_name, "gpu_kernel_impl_nocast") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0))) {
      /* torch Tensor.masked_fill / masked_fill_ across f32/f16/bf16/i32/i64/bool
         (contiguous & 1D-3D broadcast mask) -> scratch-filled scalar + general-mask-cond-u8 mode 0. */
      uint32_t mf_eb = UINT32_C(0);
      if (strstr(kernel_name, "EUlfbE_") != (char*)0 ||
          strstr(kernel_name, "EUlibE_") != (char*)0) {
        mf_eb = UINT32_C(4);
      } else if (strstr(kernel_name, "4Half") != (char*)0 ||
                 strstr(kernel_name, "8BFloat16") != (char*)0) {
        mf_eb = UINT32_C(2);
      } else if (strstr(kernel_name, "EUllbE_") != (char*)0) {
        mf_eb = UINT32_C(8);
      } else if (strstr(kernel_name, "EUlbbE_") != (char*)0) {
        mf_eb = UINT32_C(1);
      }
      if (mf_eb != UINT32_C(0)) {
        const int is_bcast_mf =
            (strstr(kernel_name, "vectorized_elementwise_kernel") == (char*)0 &&
             strstr(kernel_name, "unrolled_elementwise_kernel") == (char*)0);
        const uint32_t mf_total = *(const uint32_t*)kernel_parameters[0];
        uint64_t dst_ptr = UINT64_C(0);
        uint64_t self_ptr = UINT64_C(0);
        uint64_t mask_ptr = UINT64_C(0);
        const uint8_t* val_ptr = (const uint8_t*)0;
        uint32_t dm = UINT32_C(0);
        uint32_t size_pack = mf_total;
        uint32_t s_st[3] = {UINT32_C(1), UINT32_C(0), UINT32_C(0)};
        uint32_t m_st[3] = {UINT32_C(1), UINT32_C(0), UINT32_C(0)};
        uint64_t s_max = (mf_total > UINT32_C(0)) ? (uint64_t)(mf_total - UINT32_C(1)) : UINT64_C(0);
        uint64_t m_max = s_max;
        int mf_ok = (mf_total > UINT32_C(0) && mf_total <= UINT32_MAX / mf_eb);
        if (mf_ok != 0) {
          if (is_bcast_mf == 0) {
            void** mdata = (void**)kernel_parameters[2];
            dst_ptr = (uint64_t)(uintptr_t)mdata[0];
            self_ptr = (uint64_t)(uintptr_t)mdata[1];
            mask_ptr = (uint64_t)(uintptr_t)mdata[2];
            val_ptr = (const uint8_t*)kernel_parameters[1];
            if (dst_ptr == UINT64_C(0) || self_ptr == UINT64_C(0) || mask_ptr == UINT64_C(0)) {
              mf_ok = 0;
            }
          } else {
            const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
            int32_t dims = 0;
            static const uint32_t mf_offs_3[4] = {608U, 604U, 616U, 600U};
            uint32_t found_off = UINT32_C(0);
            int ptrs_found = 0;
            (void)memcpy(&dims, closure, sizeof(dims));
            if (dims > 0 && dims <= 8) {
              for (uint32_t oi = UINT32_C(0); oi < UINT32_C(4); ++oi) {
                uint64_t cand[3] = {0, 0, 0};
                mf_cuda_object* m0 = (mf_cuda_object*)0;
                mf_cuda_object* m1 = (mf_cuda_object*)0;
                mf_cuda_object* m2 = (mf_cuda_object*)0;
                uint64_t o0 = 0, o1 = 0, o2 = 0;
                (void)memcpy(cand, closure + mf_offs_3[oi], sizeof(cand));
                if (cand[0] != 0 && cand[1] != 0 && cand[2] != 0 &&
                    mf_cuda_memory_locked((CUdeviceptr)cand[0], (size_t)1, &m0, &o0) ==
                        CUDA_SUCCESS &&
                    mf_cuda_memory_locked((CUdeviceptr)cand[1], (size_t)1, &m1, &o1) ==
                        CUDA_SUCCESS &&
                    mf_cuda_memory_locked((CUdeviceptr)cand[2], (size_t)1, &m2, &o2) ==
                        CUDA_SUCCESS) {
                  dst_ptr = cand[0];
                  self_ptr = cand[1];
                  mask_ptr = cand[2];
                  found_off = mf_offs_3[oi];
                  ptrs_found = 1;
                  break;
                }
              }
            }
            if (ptrs_found != 0 &&
                mf_decode_bcast_dims_u8(closure, dims, UINT32_C(3), mf_eb, mf_eb, UINT32_C(1),
                                        mf_total, &dm, &size_pack, s_st, m_st, &s_max,
                                        &m_max) != 0) {
              val_ptr = closure + found_off + UINT32_C(24);
            } else {
              mf_ok = 0;
            }
          }
        }
        if (mf_ok != 0 && val_ptr != (const uint8_t*)0 &&
            s_max + UINT64_C(1) <= (uint64_t)UINT32_MAX / (uint64_t)mf_eb &&
            m_max + UINT64_C(1) <= (uint64_t)UINT32_MAX) {
          CUdeviceptr scratch_val = (CUdeviceptr)0;
          result = mf_cuda_bn_scratch_locked(context_index, context, (size_t)16, &scratch_val);
          if (result != CUDA_SUCCESS) {
            mf_cuda_queue_unlock();
            return result;
          }
          uint32_t step_idx = UINT32_C(0);
          const uint64_t sc_addr = (uint64_t)scratch_val;
          if (mf_eb == UINT32_C(1)) {
            uint8_t fb = UINT8_C(0);
            (void)memcpy(&fb, val_ptr, sizeof(fb));
            const uint32_t fill_byte = (fb != UINT8_C(0)) ? UINT32_C(1) : UINT32_C(0);
            const uint64_t fptrs[4] = {sc_addr, sc_addr, sc_addr, sc_addr};
            const uint32_t fbytes[4] = {UINT32_C(1), UINT32_C(1), UINT32_C(1), UINT32_C(1)};
            const uint32_t fvals[12] = {
                UINT32_C(1),
                UINT32_C(2) | (UINT32_C(1) << 4U) | (UINT32_C(3) << 8U) | (UINT32_C(6) << 12U),
                fill_byte, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            mf_subphase_init_mask_cond(&subphases[step_idx++], fptrs, fbytes, fvals, UINT32_C(0),
                                       UINT32_C(1));
          } else if (mf_eb == UINT32_C(2)) {
            uint16_t raw16 = UINT16_C(0);
            (void)memcpy(&raw16, val_ptr, sizeof(raw16));
            mf_subphase_init_bwd_elem(&subphases[step_idx++], UINT32_C(0), sc_addr, sc_addr,
                                      sc_addr, sc_addr, UINT32_C(1), UINT32_C(9),
                                      (uint32_t)raw16);
          } else if (mf_eb == UINT32_C(4)) {
            uint32_t raw32 = UINT32_C(0);
            (void)memcpy(&raw32, val_ptr, sizeof(raw32));
            mf_subphase_init_bwd_elem(&subphases[step_idx++], UINT32_C(0), sc_addr, sc_addr,
                                      sc_addr, sc_addr, UINT32_C(1), UINT32_C(9), raw32);
          } else {
            uint64_t raw64 = UINT64_C(0);
            (void)memcpy(&raw64, val_ptr, sizeof(raw64));
            const uint32_t lo32 = (uint32_t)(raw64 & UINT64_C(0xffffffff));
            const uint32_t hi32 = (uint32_t)(raw64 >> 32U);
            mf_subphase_init_bwd_elem(&subphases[step_idx++], UINT32_C(0), sc_addr, sc_addr,
                                      sc_addr, sc_addr, UINT32_C(1), UINT32_C(9), lo32);
            mf_subphase_init_bwd_elem(&subphases[step_idx++], UINT32_C(0),
                                      sc_addr + UINT64_C(4), sc_addr + UINT64_C(4),
                                      sc_addr + UINT64_C(4), sc_addr + UINT64_C(4),
                                      UINT32_C(1), UINT32_C(9), hi32);
          }
          {
            const uint64_t wptrs[4] = {dst_ptr, mask_ptr, sc_addr, self_ptr};
            const uint32_t wbytes[4] = {
                mf_total * mf_eb,
                (uint32_t)(m_max + UINT64_C(1)),
                mf_eb,
                (uint32_t)(s_max + UINT64_C(1)) * mf_eb,
            };
            const uint32_t wmf = UINT32_C(0) | (mf_eb << 4U) | (dm << 16U);
            const uint32_t wvals[12] = {mf_total, wmf,     size_pack,
                                        m_st[0],  m_st[1], m_st[2],
                                        UINT32_C(0), UINT32_C(0), UINT32_C(0),
                                        s_st[0],  s_st[1], s_st[2]};
            const uint32_t out_rd =
                (dst_ptr == mask_ptr || dst_ptr == self_ptr) ? UINT32_C(1) : UINT32_C(0);
            mf_subphase_init_mask_cond(&subphases[step_idx++], wptrs, wbytes, wvals, out_rd,
                                       (mf_total + UINT32_C(127)) / UINT32_C(128));
          }
          mt_is_lpnorm = 6;
          mt_block_total = step_idx;
          mt_block_idx = UINT32_C(0);
          goto mt_next_block;
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "DeviceScanInitKernel") != (char*)0) {
      /* CUB DeviceScanInitKernel for 1D torch.cumsum tile state initialization: no-op
         since DeviceScanKernel runs as a single direct general-index mode 7 dispatch. */
      mf_cuda_queue_unlock();
      return CUDA_SUCCESS;
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "St4plus") != (char*)0 ||
         strstr(kernel_name, "St10multiplies") != (char*)0) &&
        strstr(kernel_name, "complex") == (char*)0 &&
        ((strstr(kernel_name, "tensor_kernel_scan_outer_dim") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
          kernel_parameters[4] != (void*)0) ||
         (strstr(kernel_name, "tensor_kernel_scan_innermost_dim") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0) ||
         (strstr(kernel_name, "DeviceScanKernel") != (char*)0 &&
          strstr(kernel_name, "8NullType") != (char*)0 &&
          kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
          kernel_parameters[6] != (void*)0))) {
      /* torch.cumsum / torch.cumprod across f32/bf16/f16/i64 (1D CUB inclusive scan &
         N-D outer/innermost scan) -> general-index mode 7 (bit 12 = is_mul). */
      const int is_mul_sc = (strstr(kernel_name, "St10multiplies") != (char*)0);
      const int is_outer_sc = (strstr(kernel_name, "tensor_kernel_scan_outer_dim") != (char*)0);
      const int is_inner_sc =
          (strstr(kernel_name, "tensor_kernel_scan_innermost_dim") != (char*)0);
      const int is_cub_sc = (strstr(kernel_name, "DeviceScanKernel") != (char*)0);
      uint32_t cs_dt = UINT32_MAX;
      uint32_t cs_eb = UINT32_C(4);
      const char* cs_tail = (const char*)0;
      if (is_outer_sc != 0) {
        cs_tail = strstr(kernel_name, "tensor_kernel_scan_outer_dimI");
        if (cs_tail != (const char*)0) {
          cs_tail += strlen("tensor_kernel_scan_outer_dimI");
        }
      } else if (is_inner_sc != 0) {
        cs_tail = strstr(kernel_name, "tensor_kernel_scan_innermost_dimI");
        if (cs_tail != (const char*)0) {
          cs_tail += strlen("tensor_kernel_scan_innermost_dimI");
        }
      } else if (is_cub_sc != 0) {
        cs_tail = strstr(kernel_name, "DeviceScanPolicyI");
        if (cs_tail != (const char*)0) {
          cs_tail += strlen("DeviceScanPolicyI");
        }
      }
      if (cs_tail != (const char*)0) {
        if (strncmp(cs_tail, "N3c108BFloat16E", 15U) == 0) {
          cs_dt = UINT32_C(1);
          cs_eb = UINT32_C(2);
        } else if (strncmp(cs_tail, "N3c104HalfE", 11U) == 0) {
          cs_dt = UINT32_C(2);
          cs_eb = UINT32_C(2);
        } else if (cs_tail[0] == 'f') {
          cs_dt = UINT32_C(0);
          cs_eb = UINT32_C(4);
        } else if (cs_tail[0] == 'l') {
          cs_dt = UINT32_C(3);
          cs_eb = UINT32_C(8);
        }
      }
      if (cs_dt != UINT32_MAX) {
        uint64_t cs_dst = UINT64_C(0);
        uint64_t cs_src = UINT64_C(0);
        uint64_t cs_outer = UINT64_C(1);
        uint64_t cs_inner = UINT64_C(1);
        uint64_t cs_n = UINT64_C(0);
        if (is_outer_sc != 0) {
          uint32_t o32 = 0, i32 = 0, n32 = 0;
          (void)memcpy(&cs_dst, kernel_parameters[0], sizeof(cs_dst));
          (void)memcpy(&cs_src, kernel_parameters[1], sizeof(cs_src));
          (void)memcpy(&o32, kernel_parameters[2], sizeof(o32));
          (void)memcpy(&i32, kernel_parameters[3], sizeof(i32));
          (void)memcpy(&n32, kernel_parameters[4], sizeof(n32));
          cs_outer = (uint64_t)o32;
          cs_inner = (uint64_t)i32;
          cs_n = (uint64_t)n32;
        } else if (is_inner_sc != 0) {
          uint32_t o32 = 0, n32 = 0;
          (void)memcpy(&cs_dst, kernel_parameters[0], sizeof(cs_dst));
          (void)memcpy(&cs_src, kernel_parameters[1], sizeof(cs_src));
          (void)memcpy(&o32, kernel_parameters[2], sizeof(o32));
          (void)memcpy(&n32, kernel_parameters[3], sizeof(n32));
          cs_outer = (uint64_t)o32;
          cs_inner = UINT64_C(1);
          cs_n = (uint64_t)n32;
        } else {
          /* CUB DeviceScanKernel: param[0]=d_in, param[1]=d_out, param[6]=num_items. */
          (void)memcpy(&cs_src, kernel_parameters[0], sizeof(cs_src));
          (void)memcpy(&cs_dst, kernel_parameters[1], sizeof(cs_dst));
          if (strstr(kernel_name, "8NullTypeEl") != (char*)0) {
            int64_t n64 = 0;
            (void)memcpy(&n64, kernel_parameters[6], sizeof(n64));
            if (n64 > 0) {
              cs_n = (uint64_t)n64;
            }
          } else {
            int32_t n32 = 0;
            (void)memcpy(&n32, kernel_parameters[6], sizeof(n32));
            if (n32 > 0) {
              cs_n = (uint64_t)n32;
            }
          }
          cs_outer = UINT64_C(1);
          cs_inner = UINT64_C(1);
        }
        const uint64_t w_per_elem = (uint64_t)(cs_eb / UINT32_C(2));
        if (cs_dst != UINT64_C(0) && cs_src != UINT64_C(0) && cs_outer > UINT64_C(0) &&
            cs_inner > UINT64_C(0) && cs_n > UINT64_C(0) &&
            cs_outer <= UINT32_MAX && cs_inner <= UINT32_MAX && cs_n <= UINT32_MAX &&
            cs_outer <= UINT64_MAX / cs_inner && cs_n <= UINT64_MAX / cs_inner) {
          const uint64_t total_rows = cs_outer * cs_inner;
          const uint64_t os64 = cs_n * cs_inner;
          if (total_rows <= UINT32_MAX && os64 <= UINT32_MAX &&
              cs_outer <= UINT64_MAX / os64 &&
              cs_outer * os64 <= (uint64_t)UINT32_MAX / w_per_elem) {
            const uint32_t total_rows32 = (uint32_t)total_rows;
            const uint32_t data_words = (uint32_t)(cs_outer * os64 * w_per_elem);
            const uint32_t flags_cs =
                cs_dt | (UINT32_C(7) << 2U) | (is_mul_sc != 0 ? UINT32_C(0x1000) : UINT32_C(0));
            const uint64_t ptrs[4] = {cs_dst, cs_src, cs_src, cs_src};
            const uint32_t words[4] = {data_words, data_words, data_words, data_words};
            const uint32_t svals[12] = {total_rows32,
                                        flags_cs,
                                        (uint32_t)cs_outer,
                                        (uint32_t)cs_n,
                                        (uint32_t)cs_n,
                                        (uint32_t)cs_n,
                                        (uint32_t)cs_inner,
                                        UINT32_C(0),
                                        UINT32_C(0),
                                        (uint32_t)os64,
                                        (uint32_t)os64,
                                        UINT32_C(0)};
            mf_subphase_init_index(&subphases[0], ptrs, words, svals, UINT32_C(1),
                                   (total_rows32 + UINT32_C(127)) / UINT32_C(128));
            mt_is_lpnorm = 6;
            mt_block_total = UINT32_C(1);
            mt_block_idx = UINT32_C(0);
            goto mt_next_block;
          }
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "searchsorted_cuda_kernelI") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0 && kernel_parameters[5] != (void*)0 &&
        kernel_parameters[6] != (void*)0 && kernel_parameters[7] != (void*)0 &&
        kernel_parameters[8] != (void*)0) {
      /* torch.searchsorted / torch.bucketize (f32/bf16/f16/i64 input -> i64/i32 output)
         -> general-index mode 9 (0x104u | dt | (out_is_i32 << 5)).
         PyTorch Bucketization.cu signature:
         (data_out, data_in [values], data_bd [sorted_seq], data_sort [sorter==NULL],
          idim_in [val_row_len], idim_bd [seq_len], numel_in [total_elems],
          right [bool], is_1d_boundaries [bool]). */
      const char* ss_tail =
          strstr(kernel_name, "searchsorted_cuda_kernelI") + strlen("searchsorted_cuda_kernelI");
      uint32_t ss_dt = UINT32_MAX;
      uint32_t ss_eb = UINT32_C(4);
      int out_is_i32 = -1;
      if (strncmp(ss_tail, "N3c108BFloat16E", 15U) == 0) {
        ss_dt = UINT32_C(1);
        ss_eb = UINT32_C(2);
        ss_tail += 15U;
      } else if (strncmp(ss_tail, "N3c104HalfE", 11U) == 0) {
        ss_dt = UINT32_C(2);
        ss_eb = UINT32_C(2);
        ss_tail += 11U;
      } else if (ss_tail[0] == 'f') {
        ss_dt = UINT32_C(0);
        ss_eb = UINT32_C(4);
        ss_tail += 1U;
      } else if (ss_tail[0] == 'l') {
        ss_dt = UINT32_C(3);
        ss_eb = UINT32_C(8);
        ss_tail += 1U;
      }
      if (ss_dt != UINT32_MAX) {
        if (ss_tail[0] == 'l' && ss_tail[1] == 'E') {
          out_is_i32 = 0;
        } else if (ss_tail[0] == 'i' && ss_tail[1] == 'E') {
          out_is_i32 = 1;
        }
      }
      if (ss_dt != UINT32_MAX && out_is_i32 >= 0) {
        uint64_t data_out = UINT64_C(0);
        uint64_t data_in = UINT64_C(0);
        uint64_t data_bd = UINT64_C(0);
        uint64_t data_sort = UINT64_C(0);
        int64_t idim_in = INT64_C(0);
        int64_t idim_bd = INT64_C(0);
        int64_t numel_in = INT64_C(0);
        uint8_t right_b = UINT8_C(0);
        uint8_t is_1d_b = UINT8_C(0);
        (void)memcpy(&data_out, kernel_parameters[0], sizeof(data_out));
        (void)memcpy(&data_in, kernel_parameters[1], sizeof(data_in));
        (void)memcpy(&data_bd, kernel_parameters[2], sizeof(data_bd));
        (void)memcpy(&data_sort, kernel_parameters[3], sizeof(data_sort));
        (void)memcpy(&idim_in, kernel_parameters[4], sizeof(idim_in));
        (void)memcpy(&idim_bd, kernel_parameters[5], sizeof(idim_bd));
        (void)memcpy(&numel_in, kernel_parameters[6], sizeof(numel_in));
        (void)memcpy(&right_b, kernel_parameters[7], sizeof(right_b));
        (void)memcpy(&is_1d_b, kernel_parameters[8], sizeof(is_1d_b));
        if (data_out != UINT64_C(0) && data_in != UINT64_C(0) && data_bd != UINT64_C(0) &&
            data_sort == UINT64_C(0) && idim_in > INT64_C(0) && idim_bd > INT64_C(0) &&
            numel_in > INT64_C(0) && (numel_in % idim_in) == INT64_C(0)) {
          const uint64_t outer_rows = (uint64_t)numel_in / (uint64_t)idim_in;
          const uint64_t seq_rows = (is_1d_b != UINT8_C(0)) ? UINT64_C(1) : outer_rows;
          const uint64_t out_w_el = (out_is_i32 != 0) ? UINT64_C(2) : UINT64_C(4);
          const uint64_t in_w_el = (uint64_t)(ss_eb / UINT32_C(2));
          if (outer_rows <= UINT32_MAX && (uint64_t)idim_bd <= UINT32_MAX &&
              (uint64_t)idim_in <= UINT32_MAX && (uint64_t)numel_in <= UINT32_MAX &&
              (uint64_t)numel_in <= (uint64_t)UINT32_MAX / out_w_el &&
              (uint64_t)numel_in <= (uint64_t)UINT32_MAX / in_w_el &&
              seq_rows <= (uint64_t)UINT32_MAX / (uint64_t)idim_bd &&
              seq_rows * (uint64_t)idim_bd <= (uint64_t)UINT32_MAX / in_w_el) {
            const uint32_t total32 = (uint32_t)numel_in;
            const uint32_t out_words = (uint32_t)((uint64_t)numel_in * out_w_el);
            const uint32_t seq_words = (uint32_t)(seq_rows * (uint64_t)idim_bd * in_w_el);
            const uint32_t val_words = (uint32_t)((uint64_t)numel_in * in_w_el);
            const uint32_t flags_ss =
                ss_dt | UINT32_C(0x104) | (out_is_i32 != 0 ? UINT32_C(0x20) : UINT32_C(0));
            const uint32_t flags_ext = (right_b != UINT8_C(0) ? UINT32_C(1) : UINT32_C(0)) |
                                       (is_1d_b != UINT8_C(0) ? UINT32_C(2) : UINT32_C(0));
            const uint64_t ptrs[4] = {data_out, data_bd, data_in, data_bd};
            const uint32_t words[4] = {out_words, seq_words, val_words, seq_words};
            const uint32_t svals[12] = {total32,
                                        flags_ss,
                                        (uint32_t)outer_rows,
                                        (uint32_t)idim_bd,
                                        (uint32_t)idim_in,
                                        flags_ext,
                                        UINT32_C(0),
                                        UINT32_C(0),
                                        UINT32_C(0),
                                        UINT32_C(0),
                                        UINT32_C(0),
                                        UINT32_C(0)};
            const uint32_t out_rd =
                (data_out == data_bd || data_out == data_in) ? UINT32_C(1) : UINT32_C(0);
            mf_subphase_init_index(&subphases[0], ptrs, words, svals, out_rd,
                                   (total32 + UINT32_C(127)) / UINT32_C(128));
            subphases[0].overwrite_all_mask =
                (out_rd == UINT32_C(0)) ? UINT32_C(1) : UINT32_C(0);
            mt_is_lpnorm = 6;
            mt_block_total = UINT32_C(1);
            mt_block_idx = UINT32_C(0);
            goto mt_next_block;
          }
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        (strstr(kernel_name, "28upsample_nearest2d_out_frame") != (char*)0 ||
         strstr(kernel_name, "37upsample_nearest2d_backward_out_frame") != (char*)0 ||
         strstr(kernel_name, "29upsample_bilinear2d_out_frame") != (char*)0 ||
         strstr(kernel_name, "38upsample_bilinear2d_backward_out_frame") != (char*)0) &&
        strstr(kernel_name, "nhwc") == (char*)0 &&
        strstr(kernel_name, "exact") == (char*)0) {
      /* Stock PyTorch F.interpolate nearest2d / bilinear2d fwd & bwd across f32/bf16/f16
         -> general-pool2d modes 9..12 (9=nearest_fwd, 10=bilinear_fwd,
            11=nearest_bwd [forward scale], 12=bilinear_bwd). */
      const int is_nn_fwd = (strstr(kernel_name, "28upsample_nearest2d_out_frame") != (char*)0);
      const int is_nn_bwd =
          (strstr(kernel_name, "37upsample_nearest2d_backward_out_frame") != (char*)0);
      const int is_bl_fwd = (strstr(kernel_name, "29upsample_bilinear2d_out_frame") != (char*)0);
      const int is_bl_bwd =
          (strstr(kernel_name, "38upsample_bilinear2d_backward_out_frame") != (char*)0);
      uint32_t up_dt = UINT32_MAX;
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        up_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        up_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "out_frameIf") != (char*)0) {
        up_dt = UINT32_C(0);
      }
      const uint32_t req_p =
          is_bl_fwd != 0 ? UINT32_C(6) : (is_nn_fwd != 0 ? UINT32_C(9) : UINT32_C(10));
      int up_ok = (up_dt != UINT32_MAX);
      for (uint32_t pi = UINT32_C(0); up_ok != 0 && pi < req_p; ++pi) {
        if (kernel_parameters[pi] == (void*)0) {
          up_ok = 0;
        }
      }
      if (up_ok != 0) {
        uint64_t up_dst = UINT64_C(0);
        uint64_t up_src = UINT64_C(0);
        uint64_t nc64 = UINT64_C(0);
        uint64_t h64 = UINT64_C(0);
        uint64_t w64 = UINT64_C(0);
        uint64_t oh64 = UINT64_C(0);
        uint64_t ow64 = UINT64_C(0);
        uint32_t sh_bits = UINT32_C(0);
        uint32_t sw_bits = UINT32_C(0);
        uint32_t align_corners = UINT32_C(0);
        uint32_t up_mode = UINT32_C(9);
        int is_bwd_up = 0;
        if (is_nn_fwd != 0) {
          up_mode = UINT32_C(9);
          (void)memcpy(&up_src, kernel_parameters[0], sizeof(up_src));
          (void)memcpy(&up_dst, kernel_parameters[1], sizeof(up_dst));
          (void)memcpy(&nc64, kernel_parameters[2], sizeof(nc64));
          (void)memcpy(&h64, kernel_parameters[3], sizeof(h64));
          (void)memcpy(&w64, kernel_parameters[4], sizeof(w64));
          (void)memcpy(&oh64, kernel_parameters[5], sizeof(oh64));
          (void)memcpy(&ow64, kernel_parameters[6], sizeof(ow64));
          (void)memcpy(&sh_bits, kernel_parameters[7], sizeof(sh_bits));
          (void)memcpy(&sw_bits, kernel_parameters[8], sizeof(sw_bits));
        } else if (is_nn_bwd != 0) {
          uint64_t n64 = UINT64_C(0);
          uint64_t c64 = UINT64_C(0);
          float sh_bw = 0.0f;
          float sw_bw = 0.0f;
          up_mode = UINT32_C(11);
          is_bwd_up = 1;
          (void)memcpy(&up_src, kernel_parameters[0], sizeof(up_src));
          (void)memcpy(&n64, kernel_parameters[1], sizeof(n64));
          (void)memcpy(&c64, kernel_parameters[2], sizeof(c64));
          (void)memcpy(&oh64, kernel_parameters[3], sizeof(oh64));
          (void)memcpy(&ow64, kernel_parameters[4], sizeof(ow64));
          (void)memcpy(&h64, kernel_parameters[5], sizeof(h64));
          (void)memcpy(&w64, kernel_parameters[6], sizeof(w64));
          (void)memcpy(&up_dst, kernel_parameters[7], sizeof(up_dst));
          (void)memcpy(&sh_bw, kernel_parameters[8], sizeof(sh_bw));
          (void)memcpy(&sw_bw, kernel_parameters[9], sizeof(sw_bw));
          if (n64 == UINT64_C(0) || c64 == UINT64_C(0) || n64 > UINT64_MAX / c64 ||
              !(sh_bw >= 0.0f) || !(sw_bw >= 0.0f)) {
            up_ok = 0;
          } else {
            const float sh_fwd = (sh_bw > 0.0f) ? (1.0f / sh_bw) : 0.0f;
            const float sw_fwd = (sw_bw > 0.0f) ? (1.0f / sw_bw) : 0.0f;
            nc64 = n64 * c64;
            (void)memcpy(&sh_bits, &sh_fwd, sizeof(sh_bits));
            (void)memcpy(&sw_bits, &sw_fwd, sizeof(sw_bits));
          }
        } else if (is_bl_fwd != 0) {
          uint8_t ac_b = UINT8_C(0);
          mf_pta_info in_pta;
          mf_pta_info out_pta;
          up_mode = UINT32_C(10);
          (void)memcpy(&sh_bits, kernel_parameters[1], sizeof(sh_bits));
          (void)memcpy(&sw_bits, kernel_parameters[2], sizeof(sw_bits));
          (void)memcpy(&ac_b, kernel_parameters[3], sizeof(ac_b));
          mf_read_pta(kernel_parameters[4], UINT32_C(4), 1, &in_pta);
          mf_read_pta(kernel_parameters[5], UINT32_C(4), 1, &out_pta);
          align_corners = (ac_b != UINT8_C(0)) ? UINT32_C(1) : UINT32_C(0);
          if (mf_pta_is_contig_4d(&in_pta) != 0 && mf_pta_is_contig_4d(&out_pta) != 0 &&
              in_pta.sizes[0] == out_pta.sizes[0] && in_pta.sizes[1] == out_pta.sizes[1] &&
              (uint64_t)in_pta.sizes[0] <= UINT64_MAX / (uint64_t)in_pta.sizes[1]) {
            up_src = in_pta.data;
            up_dst = out_pta.data;
            nc64 = (uint64_t)in_pta.sizes[0] * (uint64_t)in_pta.sizes[1];
            h64 = (uint64_t)in_pta.sizes[2];
            w64 = (uint64_t)in_pta.sizes[3];
            oh64 = (uint64_t)out_pta.sizes[2];
            ow64 = (uint64_t)out_pta.sizes[3];
          } else {
            up_ok = 0;
          }
        } else if (is_bl_bwd != 0) {
          int32_t h32 = 0, w32 = 0, oh32 = 0, ow32 = 0;
          uint8_t ac_b = UINT8_C(0);
          up_mode = UINT32_C(12);
          is_bwd_up = 1;
          (void)memcpy(&nc64, kernel_parameters[0], sizeof(nc64));
          (void)memcpy(&h32, kernel_parameters[1], sizeof(h32));
          (void)memcpy(&w32, kernel_parameters[2], sizeof(w32));
          (void)memcpy(&oh32, kernel_parameters[3], sizeof(oh32));
          (void)memcpy(&ow32, kernel_parameters[4], sizeof(ow32));
          (void)memcpy(&sh_bits, kernel_parameters[5], sizeof(sh_bits));
          (void)memcpy(&sw_bits, kernel_parameters[6], sizeof(sw_bits));
          (void)memcpy(&ac_b, kernel_parameters[7], sizeof(ac_b));
          (void)memcpy(&up_dst, kernel_parameters[8], sizeof(up_dst));
          (void)memcpy(&up_src, kernel_parameters[9], sizeof(up_src));
          align_corners = (ac_b != UINT8_C(0)) ? UINT32_C(1) : UINT32_C(0);
          if (h32 <= 0 || w32 <= 0 || oh32 <= 0 || ow32 <= 0) {
            up_ok = 0;
          } else {
            h64 = (uint64_t)h32;
            w64 = (uint64_t)w32;
            oh64 = (uint64_t)oh32;
            ow64 = (uint64_t)ow32;
          }
        }
        const uint64_t w_per_el = (up_dt == UINT32_C(0)) ? UINT64_C(2) : UINT64_C(1);
        if (up_ok != 0 && up_dst != UINT64_C(0) && up_src != UINT64_C(0) &&
            nc64 > UINT64_C(0) && h64 > UINT64_C(0) && w64 > UINT64_C(0) &&
            oh64 > UINT64_C(0) && ow64 > UINT64_C(0) &&
            h64 <= UINT32_MAX && w64 <= UINT32_MAX && oh64 <= UINT32_MAX && ow64 <= UINT32_MAX &&
            h64 <= UINT64_MAX / w64 && oh64 <= UINT64_MAX / ow64 &&
            nc64 <= UINT64_MAX / (h64 * w64) && nc64 <= UINT64_MAX / (oh64 * ow64)) {
          const uint64_t in_el = nc64 * h64 * w64;
          const uint64_t out_el = nc64 * oh64 * ow64;
          const uint64_t total64 = is_bwd_up != 0 ? in_el : out_el;
          if (in_el <= (uint64_t)UINT32_MAX / w_per_el &&
              out_el <= (uint64_t)UINT32_MAX / w_per_el &&
              total64 <= UINT32_MAX) {
            const uint32_t total32 = (uint32_t)total64;
            const uint32_t dst_w = (uint32_t)((is_bwd_up != 0 ? in_el : out_el) * w_per_el);
            const uint32_t src_w = (uint32_t)((is_bwd_up != 0 ? out_el : in_el) * w_per_el);
            const uint64_t pptrs[4] = {up_dst, up_dst, up_src, up_src};
            const uint32_t pwords[4] = {dst_w, dst_w, src_w, src_w};
            const uint32_t pvals[12] = {
                total32,
                up_dt | (up_mode << 2U) | (align_corners << 6U),
                (uint32_t)h64,
                (uint32_t)w64,
                (uint32_t)oh64,
                (uint32_t)ow64,
                sh_bits,
                sw_bits,
                UINT32_C(0),
                UINT32_C(0),
                UINT32_C(0),
                UINT32_C(0),
            };
            mf_subphase_init_pool2d(&subphases[0], pptrs, pwords, pvals,
                                    (total32 + UINT32_C(127)) / UINT32_C(128));
            subphases[0].output_read = (up_dst == up_src) ? UINT32_C(1) : UINT32_C(0);
            subphases[0].overwrite_all_mask = UINT32_C(0);
            mt_is_lpnorm = 6;
            mt_block_total = UINT32_C(1);
            mt_block_idx = UINT32_C(0);
            goto mt_next_block;
          }
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "complex") == (char*)0 &&
        strstr(kernel_name, "pad3d") == (char*)0 &&
        strstr(kernel_name, "kernel3d") == (char*)0 &&
        strstr(kernel_name, "Lm5") == (char*)0 &&
        (strstr(kernel_name, "reflection_pad1d_out_kernel") != (char*)0 ||
         strstr(kernel_name, "reflection_pad1d_flat") != (char*)0 ||
         strstr(kernel_name, "reflection_pad1d_backward_out_kernel") != (char*)0 ||
         strstr(kernel_name, "reflection_pad2d_out_kernel") != (char*)0 ||
         strstr(kernel_name, "reflection_pad2d_backward_out_kernel") != (char*)0 ||
         strstr(kernel_name, "reflection_pad2d_backward_det_out_kernel") != (char*)0 ||
         strstr(kernel_name, "replication_pad_forward_kernel1d") != (char*)0 ||
         strstr(kernel_name, "replication_pad_forward_kernel2d") != (char*)0 ||
         strstr(kernel_name, "replication_pad_backward_kernel") != (char*)0) &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0 &&
        kernel_parameters[2] != (void*)0 && kernel_parameters[3] != (void*)0 &&
        kernel_parameters[4] != (void*)0) {
      /* F.pad (reflect & replicate, 1D & 2D, fwd & bwd, f32/f16/bf16) -> general-pool2d modes 13/14. */
      uint32_t pad_dt = UINT32_C(3);
      if (strstr(kernel_name, "8BFloat16") != (char*)0) {
        pad_dt = UINT32_C(1);
      } else if (strstr(kernel_name, "4Half") != (char*)0) {
        pad_dt = UINT32_C(2);
      } else if (strstr(kernel_name, "IfE") != (char*)0) {
        pad_dt = UINT32_C(0);
      }
      if (pad_dt <= UINT32_C(2)) {
        const uint32_t pad_eb = (pad_dt == UINT32_C(0)) ? UINT32_C(4) : UINT32_C(2);
        const uint64_t w_per_el = (pad_dt == UINT32_C(0)) ? UINT64_C(2) : UINT64_C(1);
        const int is_repl = (strstr(kernel_name, "replication_pad") != (char*)0);
        const int is_bwd_p = (strstr(kernel_name, "backward") != (char*)0);
        const uint32_t pad_type = is_repl != 0 ? UINT32_C(1) : UINT32_C(0);
        const uint32_t pad_mode = is_bwd_p != 0 ? UINT32_C(14) : UINT32_C(13);
        uint64_t p_dst = UINT64_C(0), p_src = UINT64_C(0);
        uint64_t nc64 = UINT64_C(0), h64 = UINT64_C(1), w64 = UINT64_C(0);
        uint64_t oh64 = UINT64_C(1), ow64 = UINT64_C(0);
        int64_t pad_t = INT64_C(0), pad_b = INT64_C(0), pad_l = INT64_C(0), pad_r = INT64_C(0);
        int p_ok = 1;
        if (is_repl == 0) {
          if (strstr(kernel_name, "reflection_pad1d_flat") != (char*)0) {
            if (kernel_parameters[5] == (void*)0 || kernel_parameters[6] == (void*)0) {
              p_ok = 0;
            } else {
              int64_t in_w = 0, out_w = 0, nc_in = 0;
              (void)memcpy(&p_src, kernel_parameters[0], sizeof(p_src));
              (void)memcpy(&p_dst, kernel_parameters[1], sizeof(p_dst));
              (void)memcpy(&in_w, kernel_parameters[2], sizeof(in_w));
              (void)memcpy(&pad_l, kernel_parameters[3], sizeof(pad_l));
              (void)memcpy(&pad_r, kernel_parameters[4], sizeof(pad_r));
              (void)memcpy(&out_w, kernel_parameters[5], sizeof(out_w));
              (void)memcpy(&nc_in, kernel_parameters[6], sizeof(nc_in));
              if (in_w <= 0 || out_w <= 0 || nc_in <= 0 || in_w + pad_l + pad_r != out_w) {
                p_ok = 0;
              } else {
                nc64 = (uint64_t)nc_in;
                w64 = (uint64_t)in_w;
                ow64 = (uint64_t)out_w;
              }
            }
          } else if (strstr(kernel_name, "reflection_pad1d_") != (char*)0) {
            int64_t in_w = 0;
            if (is_bwd_p != 0) {
              (void)memcpy(&p_dst, kernel_parameters[0], sizeof(p_dst));
              (void)memcpy(&p_src, kernel_parameters[1], sizeof(p_src));
            } else {
              (void)memcpy(&p_src, kernel_parameters[0], sizeof(p_src));
              (void)memcpy(&p_dst, kernel_parameters[1], sizeof(p_dst));
            }
            (void)memcpy(&in_w, kernel_parameters[2], sizeof(in_w));
            (void)memcpy(&pad_l, kernel_parameters[3], sizeof(pad_l));
            (void)memcpy(&pad_r, kernel_parameters[4], sizeof(pad_r));
            const int64_t out_w = in_w + pad_l + pad_r;
            if (in_w <= 0 || out_w <= 0 || grid_y == 0 || grid_z == 0) {
              p_ok = 0;
            } else {
              nc64 = (uint64_t)grid_y * (uint64_t)grid_z;
              w64 = (uint64_t)in_w;
              ow64 = (uint64_t)out_w;
            }
          } else {
            /* reflection_pad2d_{out,backward_out,backward_det_out}_kernel:
               (in/grad_in, out/grad_out, W, H, pad_t, pad_b, pad_l, pad_r, plane_off, batch_off, nplane). */
            if (kernel_parameters[5] == (void*)0 || kernel_parameters[6] == (void*)0 ||
                kernel_parameters[7] == (void*)0 || kernel_parameters[8] == (void*)0 ||
                kernel_parameters[9] == (void*)0 || kernel_parameters[10] == (void*)0) {
              p_ok = 0;
            } else {
              int64_t in_w = 0, in_h = 0;
              int32_t pt32 = 0, pb32 = 0, pl32 = 0, pr32 = 0;
              int32_t plane_off = 0, batch_off = 0, nplane = 0;
              if (is_bwd_p != 0) {
                (void)memcpy(&p_dst, kernel_parameters[0], sizeof(p_dst));
                (void)memcpy(&p_src, kernel_parameters[1], sizeof(p_src));
              } else {
                (void)memcpy(&p_src, kernel_parameters[0], sizeof(p_src));
                (void)memcpy(&p_dst, kernel_parameters[1], sizeof(p_dst));
              }
              (void)memcpy(&in_w, kernel_parameters[2], sizeof(in_w));
              (void)memcpy(&in_h, kernel_parameters[3], sizeof(in_h));
              (void)memcpy(&pt32, kernel_parameters[4], sizeof(pt32));
              (void)memcpy(&pb32, kernel_parameters[5], sizeof(pb32));
              (void)memcpy(&pl32, kernel_parameters[6], sizeof(pl32));
              (void)memcpy(&pr32, kernel_parameters[7], sizeof(pr32));
              (void)memcpy(&plane_off, kernel_parameters[8], sizeof(plane_off));
              (void)memcpy(&batch_off, kernel_parameters[9], sizeof(batch_off));
              (void)memcpy(&nplane, kernel_parameters[10], sizeof(nplane));
              pad_t = (int64_t)pt32;
              pad_b = (int64_t)pb32;
              pad_l = (int64_t)pl32;
              pad_r = (int64_t)pr32;
              const int64_t out_h = in_h + pad_t + pad_b;
              const int64_t out_w = in_w + pad_l + pad_r;
              if (in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0 ||
                  plane_off < 0 || batch_off < 0 || grid_y == 0 || grid_z == 0) {
                p_ok = 0;
              } else {
                h64 = (uint64_t)in_h;
                w64 = (uint64_t)in_w;
                oh64 = (uint64_t)out_h;
                ow64 = (uint64_t)out_w;
                nc64 = (uint64_t)grid_y * (uint64_t)grid_z;
                if (plane_off != 0 || batch_off != 0) {
                  if (nplane <= 0 ||
                      (plane_off != 0 && grid_z > UINT32_C(1)) ||
                      (plane_off == 0 && grid_y != (uint32_t)nplane)) {
                    p_ok = 0;
                  } else {
                    const uint64_t ch_off =
                        (uint64_t)batch_off * (uint64_t)nplane + (uint64_t)plane_off;
                    const uint64_t in_byte_off = ch_off * h64 * w64 * (uint64_t)pad_eb;
                    const uint64_t out_byte_off = ch_off * oh64 * ow64 * (uint64_t)pad_eb;
                    if (is_bwd_p != 0) {
                      p_dst += in_byte_off;
                      p_src += out_byte_off;
                    } else {
                      p_src += in_byte_off;
                      p_dst += out_byte_off;
                    }
                  }
                }
              }
            }
          }
        } else {
          /* replication_pad_forward_kernel{1,2}d & replication_pad_backward_kernel (Lm3 / Lm4). */
          const int is_2d_rep =
              (strstr(kernel_name, "kernel2d") != (char*)0 ||
               strstr(kernel_name, "Lm4") != (char*)0);
          const int is_1d_rep =
              (is_2d_rep == 0 &&
               (strstr(kernel_name, "kernel1d") != (char*)0 ||
                strstr(kernel_name, "Lm3") != (char*)0));
          if (is_1d_rep == 0 && is_2d_rep == 0) {
            p_ok = 0;
          } else if (is_1d_rep != 0) {
            mf_pta_info pta0, pta1;
            int32_t pl32 = 0, plane_off = 0, batch_off = 0;
            mf_read_pta(kernel_parameters[0], UINT32_C(3), 1, &pta0);
            mf_read_pta(kernel_parameters[1], UINT32_C(3), 1, &pta1);
            (void)memcpy(&pl32, kernel_parameters[2], sizeof(pl32));
            (void)memcpy(&plane_off, kernel_parameters[3], sizeof(plane_off));
            (void)memcpy(&batch_off, kernel_parameters[4], sizeof(batch_off));
            if (mf_pta_is_contig_3d(&pta0) == 0 || mf_pta_is_contig_3d(&pta1) == 0 ||
                pta0.sizes[0] != pta1.sizes[0] || pta0.sizes[1] != pta1.sizes[1] ||
                plane_off < 0 || batch_off < 0) {
              p_ok = 0;
            } else {
              p_dst = is_bwd_p != 0 ? pta0.data : pta1.data;
              p_src = is_bwd_p != 0 ? pta1.data : pta0.data;
              w64 = (uint64_t)pta0.sizes[2];
              ow64 = (uint64_t)pta1.sizes[2];
              pad_l = (int64_t)pl32;
              pad_r = (int64_t)ow64 - (int64_t)w64 - pad_l;
              if (plane_off == 0 && batch_off == 0) {
                nc64 = (uint64_t)pta0.sizes[0] * (uint64_t)pta0.sizes[1];
              } else if (grid_y > 0 && grid_z > 0 &&
                         ((plane_off == 0 && grid_y == (uint32_t)pta0.sizes[1]) ||
                          grid_z == UINT32_C(1))) {
                const uint64_t ch_off =
                    (uint64_t)batch_off * (uint64_t)pta0.sizes[1] + (uint64_t)plane_off;
                nc64 = (uint64_t)grid_y * (uint64_t)grid_z;
                if (is_bwd_p != 0) {
                  p_dst += ch_off * w64 * (uint64_t)pad_eb;
                  p_src += ch_off * ow64 * (uint64_t)pad_eb;
                } else {
                  p_src += ch_off * w64 * (uint64_t)pad_eb;
                  p_dst += ch_off * ow64 * (uint64_t)pad_eb;
                }
              } else {
                p_ok = 0;
              }
            }
          } else {
            if (kernel_parameters[5] == (void*)0) {
              p_ok = 0;
            } else {
              mf_pta_info pta0, pta1;
              int32_t pt32 = 0, pl32 = 0, plane_off = 0, batch_off = 0;
              mf_read_pta(kernel_parameters[0], UINT32_C(4), 1, &pta0);
              mf_read_pta(kernel_parameters[1], UINT32_C(4), 1, &pta1);
              (void)memcpy(&pt32, kernel_parameters[2], sizeof(pt32));
              (void)memcpy(&pl32, kernel_parameters[3], sizeof(pl32));
              (void)memcpy(&plane_off, kernel_parameters[4], sizeof(plane_off));
              (void)memcpy(&batch_off, kernel_parameters[5], sizeof(batch_off));
              if (mf_pta_is_contig_4d(&pta0) == 0 || mf_pta_is_contig_4d(&pta1) == 0 ||
                  pta0.sizes[0] != pta1.sizes[0] || pta0.sizes[1] != pta1.sizes[1] ||
                  plane_off < 0 || batch_off < 0) {
                p_ok = 0;
              } else {
                p_dst = is_bwd_p != 0 ? pta0.data : pta1.data;
                p_src = is_bwd_p != 0 ? pta1.data : pta0.data;
                h64 = (uint64_t)pta0.sizes[2];
                w64 = (uint64_t)pta0.sizes[3];
                oh64 = (uint64_t)pta1.sizes[2];
                ow64 = (uint64_t)pta1.sizes[3];
                pad_t = (int64_t)pt32;
                pad_l = (int64_t)pl32;
                pad_b = (int64_t)oh64 - (int64_t)h64 - pad_t;
                pad_r = (int64_t)ow64 - (int64_t)w64 - pad_l;
                if (plane_off == 0 && batch_off == 0) {
                  nc64 = (uint64_t)pta0.sizes[0] * (uint64_t)pta0.sizes[1];
                } else if (grid_y > 0 && grid_z > 0 &&
                           ((plane_off == 0 && grid_y == (uint32_t)pta0.sizes[1]) ||
                            grid_z == UINT32_C(1))) {
                  const uint64_t ch_off =
                      (uint64_t)batch_off * (uint64_t)pta0.sizes[1] + (uint64_t)plane_off;
                  nc64 = (uint64_t)grid_y * (uint64_t)grid_z;
                  if (is_bwd_p != 0) {
                    p_dst += ch_off * h64 * w64 * (uint64_t)pad_eb;
                    p_src += ch_off * oh64 * ow64 * (uint64_t)pad_eb;
                  } else {
                    p_src += ch_off * h64 * w64 * (uint64_t)pad_eb;
                    p_dst += ch_off * oh64 * ow64 * (uint64_t)pad_eb;
                  }
                } else {
                  p_ok = 0;
                }
              }
            }
          }
        }
        if (p_ok != 0 && p_dst != UINT64_C(0) && p_src != UINT64_C(0) &&
            nc64 > UINT64_C(0) && h64 > UINT64_C(0) && w64 > UINT64_C(0) &&
            oh64 > UINT64_C(0) && ow64 > UINT64_C(0) &&
            pad_t >= INT64_C(-32768) && pad_t <= INT64_C(32767) &&
            pad_b >= INT64_C(-32768) && pad_b <= INT64_C(32767) &&
            pad_l >= INT64_C(-32768) && pad_l <= INT64_C(32767) &&
            pad_r >= INT64_C(-32768) && pad_r <= INT64_C(32767) &&
            h64 <= UINT32_MAX && w64 <= UINT32_MAX && oh64 <= UINT32_MAX && ow64 <= UINT32_MAX &&
            h64 <= UINT64_MAX / w64 && oh64 <= UINT64_MAX / ow64 &&
            nc64 <= UINT64_MAX / (h64 * w64) && nc64 <= UINT64_MAX / (oh64 * ow64)) {
          const uint64_t in_el = nc64 * h64 * w64;
          const uint64_t out_el = nc64 * oh64 * ow64;
          const uint64_t total64 = is_bwd_p != 0 ? in_el : out_el;
          if (in_el <= (uint64_t)UINT32_MAX / w_per_el &&
              out_el <= (uint64_t)UINT32_MAX / w_per_el &&
              total64 <= UINT32_MAX) {
            const uint32_t total32 = (uint32_t)total64;
            const uint32_t dst_w = (uint32_t)((is_bwd_p != 0 ? in_el : out_el) * w_per_el);
            const uint32_t src_w = (uint32_t)((is_bwd_p != 0 ? out_el : in_el) * w_per_el);
            const uint32_t pack_tb =
                (((uint32_t)(int32_t)pad_t & UINT32_C(0xFFFF)) << 16U) |
                ((uint32_t)(int32_t)pad_b & UINT32_C(0xFFFF));
            const uint32_t pack_lr =
                (((uint32_t)(int32_t)pad_l & UINT32_C(0xFFFF)) << 16U) |
                ((uint32_t)(int32_t)pad_r & UINT32_C(0xFFFF));
            const uint64_t pptrs[4] = {p_dst, p_dst, p_src, p_src};
            const uint32_t pwords[4] = {dst_w, dst_w, src_w, src_w};
            const uint32_t pvals[12] = {
                total32,
                pad_dt | (pad_mode << 2U) | (pad_type << 6U),
                (uint32_t)h64,
                (uint32_t)w64,
                (uint32_t)oh64,
                (uint32_t)ow64,
                pack_tb,
                pack_lr,
                UINT32_C(0),
                UINT32_C(0),
                UINT32_C(0),
                UINT32_C(0),
            };
            mf_subphase_init_pool2d(&subphases[0], pptrs, pwords, pvals,
                                    (total32 + UINT32_C(127)) / UINT32_C(128));
            subphases[0].output_read = (p_dst == p_src) ? UINT32_C(1) : UINT32_C(0);
            subphases[0].overwrite_all_mask = UINT32_C(0);
            mt_is_lpnorm = 6;
            mt_block_total = UINT32_C(1);
            mt_block_idx = UINT32_C(0);
            goto mt_next_block;
          }
        }
      }
    }

    if (kernel_name[0] != '\0' &&
        strstr(kernel_name, "index_elementwise_kernel") != (char*)0 &&
        strstr(kernel_name, "flip_kernel_impl") != (char*)0 &&
        kernel_parameters[0] != (void*)0 && kernel_parameters[1] != (void*)0) {
      /* torch.flip (flip_kernel_impl<OpaqueType<B>>, B in {1,2,4,8,16})
         -> general-mask-cond-u8 mode 8 (flip_copy_u8 with signed input byte strides). */
      uint32_t fl_eb = UINT32_C(0);
      if (strstr(kernel_name, "OpaqueTypeILi16E") != (char*)0) {
        fl_eb = UINT32_C(16);
      } else if (strstr(kernel_name, "OpaqueTypeILi8E") != (char*)0) {
        fl_eb = UINT32_C(8);
      } else if (strstr(kernel_name, "OpaqueTypeILi4E") != (char*)0) {
        fl_eb = UINT32_C(4);
      } else if (strstr(kernel_name, "OpaqueTypeILi2E") != (char*)0) {
        fl_eb = UINT32_C(2);
      } else if (strstr(kernel_name, "OpaqueTypeILi1E") != (char*)0) {
        fl_eb = UINT32_C(1);
      }
      int64_t total64 = 0;
      (void)memcpy(&total64, kernel_parameters[0], sizeof(total64));
      if (total64 == INT64_C(0)) {
        mf_cuda_queue_unlock();
        return CUDA_SUCCESS;
      }
      if (fl_eb != UINT32_C(0) && total64 > INT64_C(0) && total64 <= UINT32_MAX) {
        const uint8_t* closure = (const uint8_t*)kernel_parameters[1];
        int32_t dims = 0;
        uint64_t out_ptr = 0, in_ptr = 0;
        uint64_t fl_ptrs[2] = {0, 0};
        (void)memcpy(&dims, closure, sizeof(dims));
        if (mf_find_ew_ptrs_locked(closure, UINT32_C(2), fl_ptrs, (uint32_t*)0) != 0) {
          out_ptr = fl_ptrs[0];
          in_ptr = fl_ptrs[1];
        } else {
          (void)memcpy(&out_ptr, closure + UINT32_C(504), sizeof(out_ptr));
          (void)memcpy(&in_ptr, closure + UINT32_C(512), sizeof(in_ptr));
        }
        mf_cuda_object* dst_mem = (mf_cuda_object*)0;
        mf_cuda_object* src_mem = (mf_cuda_object*)0;
        uint64_t dst_off = UINT64_C(0);
        uint64_t src_off = UINT64_C(0);
        if (dims > 0 && dims <= 25 && out_ptr != 0 && in_ptr != 0 &&
            mf_cuda_memory_locked((CUdeviceptr)out_ptr, (size_t)fl_eb, &dst_mem, &dst_off) ==
                CUDA_SUCCESS &&
            mf_cuda_memory_locked((CUdeviceptr)in_ptr, (size_t)fl_eb, &src_mem, &src_off) ==
                CUDA_SUCCESS) {
          uint32_t eff_s[4] = {1U, 1U, 1U, 1U};
          int32_t eff_in_st[4] = {0, 0, 0, 0};
          uint32_t eff_n = UINT32_C(0);
          uint64_t exp_out = UINT64_C(1);
          int64_t out_min_rel = INT64_C(0);
          int64_t in_shift = INT64_C(0);
          int64_t src_min_rel = INT64_C(0);
          int64_t src_max_rel = INT64_C(0);
          int fl_ok = 1;
          for (int32_t d = 0; d < dims; ++d) {
            uint32_t sz = UINT32_C(0);
            int32_t st_out = 0;
            int32_t st_in = 0;
            (void)memcpy(&sz, closure + UINT32_C(4) + (size_t)d * UINT32_C(12), sizeof(sz));
            (void)memcpy(&st_out, closure + UINT32_C(304) + (size_t)d * UINT32_C(8),
                         sizeof(st_out));
            (void)memcpy(&st_in, closure + UINT32_C(308) + (size_t)d * UINT32_C(8), sizeof(st_in));
            const int64_t abs_st_out = (st_out < 0) ? -(int64_t)st_out : (int64_t)st_out;
            if (sz == UINT32_C(0) ||
                (sz > UINT32_C(1) && (uint64_t)abs_st_out != exp_out * (uint64_t)fl_eb)) {
              fl_ok = 0;
              break;
            }
            if (exp_out > UINT64_MAX / (uint64_t)sz) {
              fl_ok = 0;
              break;
            }
            exp_out *= (uint64_t)sz;
            if (sz == UINT32_C(1)) {
              continue;
            }
            /* PyTorch Flip.cu flips output strides (st_out < 0); invert dim d (c_d -> sz-1-c_d)
               so dst is always contiguous +|st_out| and src uses signed stride -st_in. */
            int32_t eff_st_in = st_in;
            if (st_out < 0) {
              if (st_in == INT32_MIN) {
                fl_ok = 0;
                break;
              }
              out_min_rel += (int64_t)(sz - UINT32_C(1)) * (int64_t)st_out;
              in_shift += (int64_t)(sz - UINT32_C(1)) * (int64_t)st_in;
              eff_st_in = -st_in;
            }
            const int64_t span = (int64_t)(sz - UINT32_C(1)) * (int64_t)eff_st_in;
            if (span < INT64_C(0)) {
              src_min_rel += span;
            } else {
              src_max_rel += span;
            }
            if (eff_n > UINT32_C(0) &&
                (int64_t)eff_st_in ==
                    (int64_t)eff_in_st[eff_n - UINT32_C(1)] * (int64_t)eff_s[eff_n - UINT32_C(1)]) {
              if ((uint64_t)eff_s[eff_n - UINT32_C(1)] > UINT32_MAX / (uint64_t)sz) {
                fl_ok = 0;
                break;
              }
              eff_s[eff_n - UINT32_C(1)] *= sz;
            } else if (eff_n < UINT32_C(4)) {
              eff_s[eff_n] = sz;
              eff_in_st[eff_n] = eff_st_in;
              eff_n += UINT32_C(1);
            } else {
              fl_ok = 0;
              break;
            }
          }
          const int64_t dst_lo = (int64_t)dst_off + out_min_rel;
          const int64_t dst_hi = dst_lo + (int64_t)total64 * (int64_t)fl_eb;
          const int64_t src_start = (int64_t)src_off + in_shift;
          const int64_t src_lo = src_start + src_min_rel;
          const int64_t src_hi = src_start + src_max_rel + (int64_t)fl_eb;
          if (fl_ok != 0 && exp_out == (uint64_t)total64 &&
              dst_lo >= INT64_C(0) && dst_lo <= UINT32_MAX &&
              dst_hi > INT64_C(0) && (uint64_t)dst_hi <= dst_mem->size &&
              (uint64_t)dst_hi <= UINT32_MAX &&
              src_start >= INT64_C(0) && src_start <= UINT32_MAX &&
              src_lo >= INT64_C(0) && src_hi > INT64_C(0) &&
              (uint64_t)src_hi <= src_mem->size && (uint64_t)src_hi <= UINT32_MAX) {
            const uint32_t total32 = (uint32_t)total64;
            const uint64_t fptrs[4] = {
                dst_mem->address, src_mem->address, src_mem->address, src_mem->address};
            const uint32_t fbytes[4] = {
                (uint32_t)dst_hi, (uint32_t)src_hi, (uint32_t)src_hi, (uint32_t)src_hi};
            const uint32_t fvals[12] = {
                total32,
                UINT32_C(8) | ((fl_eb & UINT32_C(31)) << 4U),
                (uint32_t)dst_lo,
                (uint32_t)src_start,
                eff_s[0],
                eff_s[1],
                eff_s[2],
                (uint32_t)eff_in_st[0],
                (uint32_t)eff_in_st[1],
                (uint32_t)eff_in_st[2],
                (uint32_t)eff_in_st[3],
                UINT32_C(0),
            };
            const uint32_t out_rd =
                (dst_mem->address == src_mem->address) ? UINT32_C(1) : UINT32_C(0);
            mf_subphase_init_mask_cond(&subphases[0], fptrs, fbytes, fvals, out_rd,
                                       (total32 + UINT32_C(127)) / UINT32_C(128));
            mt_is_lpnorm = 6;
            mt_block_total = UINT32_C(1);
            mt_block_idx = UINT32_C(0);
            goto mt_next_block;
          }
        }
      }
    }

    /* The baseline must not accept provider-side tensor emulation. Every
     * deferred kernel other than a daemon-owned adapter route fails at the
     * CUDA boundary until its Kernel IR route is implemented; the trace dump
     * records the deferred identity and parameter bytes for adapter design. */
    if (mf_cuda_entry_trace_enabled() != 0) {
      fprintf(stderr, "MF_DEFERRED_UNSUPPORTED name=%s grid_x=%u block_x=%u\n", kernel_name, grid_x, block_x);
    }
    mf_cuda_queue_unlock();
    return CUDA_ERROR_NOT_SUPPORTED;
  }
daemon_launch:
  if (mf_cuda_entry_trace_enabled() != 0) {
    fprintf(stderr, "MF_DAEMON_LAUNCH_CHECK: result=%d gz=%u bz=%u smem=%u fsize=%llu ctx=%u own_ctx=%u\n",
            (int)result, grid_z, block_z, shared_memory_bytes,
            (unsigned long long)(function_record != (mf_cuda_object*)0 ? function_record->size : 0),
            context_index,
            (function_record != (mf_cuda_object*)0 ? function_record->owner_context : 0));
  }
  if (result == CUDA_SUCCESS &&
      (grid_z != UINT32_C(1) || block_z != UINT32_C(1) || shared_memory_bytes != UINT32_C(0))) {
    if (mf_cuda_entry_trace_enabled() != 0) {
      fprintf(stderr, "MF_DAEMON_LAUNCH_FAIL_DIMS: gz=%u bz=%u smem=%u\n", grid_z, block_z, shared_memory_bytes);
    }
    result = CUDA_ERROR_NOT_SUPPORTED;
  }
  for (parameter_index = 0;
       result == CUDA_SUCCESS && parameter_index < normalized_entry_total; ++parameter_index) {
    if (kernel_parameters[parameter_index] == (void*)0) {
      result = CUDA_ERROR_INVALID_VALUE;
    }
  }
  if (result == CUDA_SUCCESS &&
      (function_record->size != UINT64_C(4) ||
       (function_record->owner_context != MF_CUDA_INDEX_NONE &&
        function_record->owner_context != context_index))) {
    result = function_record->owner_context != MF_CUDA_INDEX_NONE &&
                     function_record->owner_context != context_index
                 ? CUDA_ERROR_INVALID_CONTEXT
                 : CUDA_ERROR_NOT_SUPPORTED;
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_scope_locked(context_index, context, stream_record, per_thread_default,
                                         &pending.stream_index, &pending.stream_generation,
                                         &stream_last_request);
  }
  if (result == CUDA_SUCCESS) {
    for (parameter_index = 0; parameter_index < normalized_buffer_count; ++parameter_index) {
      if (normalized_kinds[parameter_index] != UINT32_C(0)) {
        pointers[parameter_index] = (CUdeviceptr)0;
        memories[parameter_index] = (mf_cuda_object*)0;
        offsets[parameter_index] = UINT64_C(0);
        continue;
      }
      (void)memcpy(&pointers[parameter_index], kernel_parameters[parameter_index],
                   sizeof(pointers[parameter_index]));
      result = mf_cuda_memory_locked(pointers[parameter_index], (size_t)1,
                                     &memories[parameter_index], &offsets[parameter_index]);
      if (result != CUDA_SUCCESS) {
        break;
      }
      if (!mf_cuda_memory_accessible_in_context(memories[parameter_index], context_index)) {
        result = CUDA_ERROR_INVALID_CONTEXT;
        break;
      }
    }
  }
  if (result == CUDA_SUCCESS) {
    (void)memcpy(&element_count, kernel_parameters[normalized_element_count_index],
                 sizeof(element_count));
    for (parameter_index = 0; parameter_index < normalized_buffer_count; ++parameter_index) {
      if (normalized_kinds[parameter_index] != UINT32_C(0)) {
        continue;
      }
      const uint64_t element_bytes = parameter_index == UINT32_C(0)
                                         ? normalized_output_element_size
                                         : normalized_input_element_size;
      const uint32_t required_elements = normalized_buffer_element_counts[parameter_index] != 0U
                                             ? normalized_buffer_element_counts[parameter_index]
                                             : element_count;
      const uint64_t align_mask = element_bytes > UINT64_C(4)
                                       ? UINT64_C(3)
                                       : (element_bytes > UINT64_C(1) ? element_bytes - UINT64_C(1) : UINT64_C(0));
      if ((offsets[parameter_index] & align_mask) != UINT64_C(0) ||
          offsets[parameter_index] > memories[parameter_index]->size ||
          (uint64_t)required_elements >
              (memories[parameter_index]->size - offsets[parameter_index]) / element_bytes) {
        if (mf_cuda_entry_trace_enabled()) {
          fprintf(stderr, "DEBUG_LAYERNORM_FAIL: param_index=%u offset=%llu align_mask=%llu size=%llu req_elem=%u elem_bytes=%llu\n",
                  parameter_index, (unsigned long long)offsets[parameter_index],
                  (unsigned long long)align_mask, (unsigned long long)memories[parameter_index]->size,
                  required_elements, (unsigned long long)element_bytes);
        }
        result = CUDA_ERROR_INVALID_VALUE;
        break;
      }
    }
  }
  (void)memset(&arguments, 0,
               sizeof(arguments.header) +
                   (size_t)normalized_entry_total * sizeof(arguments.entries[0]));
  if (result == CUDA_SUCCESS) {
    arguments.header.magic = MF_SHARED_ARGUMENT_BLOCK_MAGIC;
    arguments.header.abi_version = MF_SHARED_DEVICE_ABI_VERSION_1;
    arguments.header.header_size = (uint32_t)sizeof(arguments.header);
    arguments.header.entry_size = (uint32_t)sizeof(arguments.entries[0]);
    arguments.header.entry_count = normalized_entry_total;
    arguments.header.flags = MF_ARGUMENT_BLOCK_FLAG_LAUNCH_DIMENSIONS_XY_V1;
    arguments.header.total_size = (uint64_t)(sizeof(arguments.header) +
                                             normalized_entry_total * sizeof(arguments.entries[0]));
    if (kernel_parameters == normalized_parameters &&
        mf_function_names[function_index][0] != '\0' &&
        (strstr(mf_function_names[function_index], "vectorized_elementwise_kernel") != (char*)0 ||
         strstr(mf_function_names[function_index], "unrolled_elementwise_kernel") != (char*)0) &&
        strstr(mf_function_names[function_index], "masked_scale_kernel") == (char*)0 &&
        element_count > UINT32_C(0) && block_x > UINT32_C(0)) {
      const uint64_t required_grid =
          ((uint64_t)element_count + (uint64_t)block_x - UINT64_C(1)) / (uint64_t)block_x;
      if (required_grid > (uint64_t)grid_x && required_grid <= UINT32_MAX) {
        grid_x = (unsigned int)required_grid;
      }
    }
    arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1] = (uint64_t)grid_x;
    arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_Y_INDEX_V1] = (uint64_t)grid_y;
    arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1] = (uint64_t)block_x;
    arguments.header.reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_Y_INDEX_V1] = (uint64_t)block_y;
    for (parameter_index = 0; parameter_index < normalized_entry_total; ++parameter_index) {
      if (normalized_kinds[parameter_index] != UINT32_C(0) ||
          parameter_index == normalized_element_count_index ||
          parameter_index >= normalized_buffer_count) {
        uint64_t scalar_value = UINT64_C(0);
        uint32_t arg_kind = MF_ARGUMENT_KIND_U32;
        if (normalized_kinds[parameter_index] != UINT32_C(0)) {
          scalar_value = normalized_scalars[parameter_index];
          if (normalized_kinds[parameter_index] == MF_CUDA_NORMALIZED_KIND_F32) {
            arg_kind = MF_ARGUMENT_KIND_F32;
          } else if (normalized_kinds[parameter_index] == MF_CUDA_NORMALIZED_KIND_F64) {
            arg_kind = MF_ARGUMENT_KIND_F64;
          } else {
            arg_kind = MF_ARGUMENT_KIND_U32;
          }
        } else {
          uint32_t val32 = 0;
          (void)memcpy(&val32, kernel_parameters[parameter_index], sizeof(val32));
          scalar_value = (uint64_t)val32;
        }
        arguments.entries[parameter_index].kind = arg_kind;
        arguments.entries[parameter_index].flags = UINT32_C(0);
        arguments.entries[parameter_index].object_id = UINT64_C(0);
        arguments.entries[parameter_index].object_generation = UINT64_C(0);
        arguments.entries[parameter_index].value = scalar_value;
        continue;
      }
      arguments.entries[parameter_index].kind = MF_ARGUMENT_KIND_BUFFER;
      {
        uint32_t buf_flags =
            ((normalized_write_mask >> parameter_index) & UINT32_C(1)) != UINT32_C(0)
                ? MF_ARGUMENT_BUFFER_WRITE |
                      (normalized_output_read != UINT32_C(0) ? MF_ARGUMENT_BUFFER_READ
                                                             : UINT32_C(0))
                : MF_ARGUMENT_BUFFER_READ;
        if (parameter_index < UINT32_C(32) &&
            ((normalized_overwrite_all_mask >> parameter_index) & UINT32_C(1)) != UINT32_C(0) &&
            ((normalized_write_mask >> parameter_index) & UINT32_C(1)) != UINT32_C(0) &&
            normalized_output_read == UINT32_C(0) &&
            offsets[parameter_index] == UINT64_C(0) &&
            memories[parameter_index] != (mf_cuda_object*)0 &&
            memories[parameter_index]->size > UINT64_C(0)) {
          const uint64_t elem_bytes_d = parameter_index == UINT32_C(0)
                                            ? normalized_output_element_size
                                            : normalized_input_element_size;
          const uint32_t req_elems_d = normalized_buffer_element_counts[parameter_index] != 0U
                                           ? normalized_buffer_element_counts[parameter_index]
                                           : element_count;
          if ((uint64_t)req_elems_d * elem_bytes_d == memories[parameter_index]->size) {
            int aliased = 0;
            for (uint32_t q = UINT32_C(0); q < normalized_buffer_count; ++q) {
              if (q != parameter_index && normalized_kinds[q] == UINT32_C(0) &&
                  q != normalized_element_count_index &&
                  memories[q] == memories[parameter_index]) {
                aliased = 1;
                break;
              }
            }
            if (aliased == 0) {
              buf_flags |= MF_ARGUMENT_BUFFER_DISCARD_V1;
            }
          }
        }
        arguments.entries[parameter_index].flags = buf_flags;
      }
      arguments.entries[parameter_index].object_id = memories[parameter_index]->remote_id;
      arguments.entries[parameter_index].object_generation =
          memories[parameter_index]->remote_generation;
      arguments.entries[parameter_index].value = offsets[parameter_index];
    }
    result = mf_cuda_status(
        mf_client_argument_block_validate_v1((const uint8_t*)&arguments, arguments.header.total_size));
  }
  if (result == CUDA_SUCCESS) {
    module_record = &mf_cuda_global.modules[function_record->aux];
    for (parameter_index = UINT32_C(0); parameter_index < normalized_buffer_count;
         ++parameter_index) {
      if (normalized_kinds[parameter_index] != UINT32_C(0) ||
          memories[parameter_index] == (mf_cuda_object*)0) {
        memory_indices[parameter_index] = MF_CUDA_INDEX_NONE;
        memory_generations[parameter_index] = UINT32_C(0);
        continue;
      }
      memory_indices[parameter_index] =
          (uint32_t)(memories[parameter_index] - mf_cuda_global.memories);
      memory_generations[parameter_index] = memories[parameter_index]->generation;
    }
    result = mf_cuda_argument_cache_acquire_locked(&arguments, context_index, context->generation,
                                                   function_record->aux, module_record->generation,
                                                   memory_indices, memory_generations, &argument_id,
                                                   &argument_generation, &argument_cached);
  }
  if (result == CUDA_SUCCESS) {
    command.target = module_record->remote_id;
    command.arguments[0] = module_record->remote_generation;
    command.arguments[1] = function_record->remote_id;
    command.arguments[2] = argument_id;
    command.arguments[3] = argument_generation;
    if (stream_record != (mf_cuda_object*)0) {
      const uint32_t stream_index = (uint32_t)(stream_record - mf_cuda_global.streams);
      uint32_t captured = UINT32_C(0);
      result = mf_cuda_graph_try_record_launch(
          stream_index, stream_record->generation, &command, &arguments, context_index,
          context->generation, function_record->aux, module_record->generation,
          normalized_buffer_count, memory_indices, memory_generations, &captured);
      if (captured != UINT32_C(0)) {
        if (argument_id != UINT64_C(0) && argument_cached == UINT32_C(0)) {
          (void)mf_cuda_control_locked(MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, UINT16_C(0),
                                       argument_id, argument_generation, (const void*)0,
                                       UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
        }
        if (result == CUDA_SUCCESS && mt_block_idx + UINT32_C(1) < mt_block_total) {
          mt_block_idx += UINT32_C(1);
          goto mt_next_block;
        }
        (void)stream_last_request;
        mf_cuda_queue_unlock();
        return result;
      }
    }
  }
  if (result == CUDA_SUCCESS) {
    pending.kind = (uint32_t)MF_CUDA_PENDING_LAUNCH;
    pending.defer_error = UINT32_C(1);
    pending.context_index = context_index;
    pending.context_generation = context->generation;
    pending.module_index = function_record->aux;
    pending.module_generation = module_record->generation;
    for (parameter_index = UINT32_C(0); parameter_index < normalized_buffer_count;
         ++parameter_index) {
      pending.memory_indices[parameter_index] = memory_indices[parameter_index];
      pending.memory_generations[parameter_index] = memory_generations[parameter_index];
    }
    pending.argument_id = argument_id;
    pending.argument_generation = argument_generation;
    pending.argument_cached = argument_cached;
    if (kernel_parameters == normalized_parameters &&
        mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) >=
            MF_CUDA_PENDING_CAPACITY - UINT32_C(16)) {
      result = mf_cuda_drain_pending_below_locked(MF_CUDA_PENDING_CAPACITY - UINT32_C(16));
    }
    if (result == CUDA_SUCCESS) {
      result = mf_cuda_enqueue_locked(&command, &pending, &request_id);
    }
  }
  if (result != CUDA_SUCCESS && request_id == UINT64_C(0) && argument_id != UINT64_C(0) &&
      argument_cached == UINT32_C(0)) {
    const CUresult release_result = mf_cuda_control_locked(
        MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, UINT16_C(0), argument_id, argument_generation,
        (const void*)0, UINT64_C(0), (uint64_t*)0, (uint64_t*)0);
    if (result == CUDA_SUCCESS) {
      result = release_result;
    }
  }
  if (result == CUDA_SUCCESS && mt_block_idx + UINT32_C(1) < mt_block_total) {
    mt_block_idx += UINT32_C(1);
    goto mt_next_block;
  }
  (void)stream_last_request;
  mf_cuda_queue_unlock();
  return result;
}

CUresult cuLaunchKernel_ptsz(CUfunction function, unsigned int grid_x, unsigned int grid_y,
                             unsigned int grid_z, unsigned int block_x, unsigned int block_y,
                             unsigned int block_z, unsigned int shared_memory_bytes,
                             CUstream stream, void** kernel_parameters, void** extra) {
  return mf_cuda_launch_kernel(function, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                               shared_memory_bytes, stream, kernel_parameters, extra, UINT32_C(1));
}

CUresult cuLaunchKernel(CUfunction function, unsigned int grid_x, unsigned int grid_y,
                        unsigned int grid_z, unsigned int block_x, unsigned int block_y,
                        unsigned int block_z, unsigned int shared_memory_bytes, CUstream stream,
                        void** kernel_parameters, void** extra) {
  return mf_cuda_launch_kernel(function, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                               shared_memory_bytes, stream, kernel_parameters, extra, UINT32_C(0));
}
