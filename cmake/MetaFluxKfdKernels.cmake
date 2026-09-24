# Embeds the repository's RDNA3 kernel code object as a C header.
#
# The KFD bridge includes this header (through __has_include) to reach the
# kernels it dispatches. It is generated from the tracked blob header so that the
# code object has one owner and every consumer sees the same bytes.
#
# The blob header is generated C++ with the array split over many lines, so the
# array is located by search rather than by a regular expression, which does not
# span lines here.
include(MetaFluxGeneratedFile)

function(metaflux_embed_kfd_kernels out_header)
  set(blob_source
    "${PROJECT_SOURCE_DIR}/plugins/backend/amd/direct/rdna3/include/metaflux/backend/amdgpu_rdna3_kfd_direct/native_kernels_blob.hpp")
  if(NOT EXISTS "${blob_source}")
    message(FATAL_ERROR "missing the kernel code object: ${blob_source}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${blob_source}")

  file(READ "${blob_source}" blob_text)

  # Size: the generated constant carries the count.
  string(FIND "${blob_text}" "kernels_hsaco_size = " size_idx)
  if(size_idx LESS 0)
    message(FATAL_ERROR "the kernel blob header does not declare its size: ${blob_source}")
  endif()
  string(SUBSTRING "${blob_text}" ${size_idx} -1 size_tail)
  string(FIND "${size_tail}" "= " size_value_start)
  math(EXPR size_value_start "${size_value_start} + 2")
  string(SUBSTRING "${size_tail}" ${size_value_start} -1 size_value_tail)
  string(FIND "${size_value_tail}" ";" size_value_end)
  string(SUBSTRING "${size_value_tail}" 0 ${size_value_end} blob_size)
  string(STRIP "${blob_size}" blob_size)

  # Bytes: take everything between the array's opening brace and its closing };
  string(FIND "${blob_text}" "kernels_hsaco[${blob_size}] = {" array_idx)
  if(array_idx LESS 0)
    message(FATAL_ERROR "the kernel blob header has no array of ${blob_size} bytes: ${blob_source}")
  endif()
  string(SUBSTRING "${blob_text}" ${array_idx} -1 array_tail)
  string(FIND "${array_tail}" "{" brace_idx)
  math(EXPR brace_idx "${brace_idx} + 1")
  string(SUBSTRING "${array_tail}" ${brace_idx} -1 array_bytes_tail)
  string(FIND "${array_bytes_tail}" "};" array_end)
  string(SUBSTRING "${array_bytes_tail}" 0 ${array_end} blob_bytes)

  set(header_content
    "#ifndef METAFLUX_KFD_KERNELS_BLOB_H\n#define METAFLUX_KFD_KERNELS_BLOB_H\n#include <stddef.h>\nstatic const size_t g_kfd_kernels_hsaco_size = ${blob_size};\nstatic const unsigned char g_kfd_kernels_hsaco[${blob_size}] = {${blob_bytes}};\n#endif\n")
  metaflux_write_if_different("${out_header}" "${header_content}")
endfunction()
