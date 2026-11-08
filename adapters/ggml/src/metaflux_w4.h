/* Finite W4 scaling and bounded conversion, shared by packing and its tests. */
#ifndef METAFLUX_W4_H
#define METAFLUX_W4_H
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
static inline bool mf_w4_scale(const float * values, size_t count, float * scale) {
    float maximum = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(values[i])) return false;
        maximum = fmaxf(maximum, fabsf(values[i]));
    }
    *scale = maximum == 0.0f ? 1.0f : fminf(fmaxf(maximum / 7.0f, 6e-8f), 65504.0f);
    return true;
}
static inline long mf_w4_quantize(float value, float scale) {
    /* Clamp before integer conversion: finite value/scale may overflow float. */
    return (long) rintf(fminf(fmaxf(value / scale, -8.0f), 7.0f));
}
#endif
