// MetaFlux RDNA3 (gfx1103) modular native kernel umbrella.
// Each operator family lives in compute/targets/amd/rdna3/kernels/families/*.clh
// and can be compiled either as the full integrated code object or selectively
// via generate_kernel_blob.py --families <list>.

#include "families/common.clh"
#include "families/gemm_dense_and_ew.clh"
#include "families/norm.clh"
#include "families/gemm_w4a16.clh"
#include "families/attention_flash2.clh"
#include "families/rope_glu.clh"
#include "families/attention_gqa128.clh"
#include "families/attention_paged_and_fused.clh"
#include "families/gemm_affine.clh"
#include "families/sampling_and_misc.clh"
