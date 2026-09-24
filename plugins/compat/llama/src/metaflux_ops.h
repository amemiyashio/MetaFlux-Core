/* Rotation, gated-linear-unit and attention dispatch for the MetaFlux ggml
 * backend. These complete the operator set an offloaded layer needs, so the
 * client no longer splits a layer across two backends.
 */

#ifndef METAFLUX_LLAMA_OPS_H
#define METAFLUX_LLAMA_OPS_H

#include "ggml.h"

#include <stdbool.h>

/* Whether the node is one of the families this backend executes. */
bool mf_ops_supported(const struct ggml_tensor * node);

/* Executes the node, returning false if it could not be dispatched. */
bool mf_ops_dispatch(struct ggml_tensor * node);

#endif /* METAFLUX_LLAMA_OPS_H */
