/**
 * @file slartg.c
 * @brief SLARTG generates a plane rotation with real cosine and real sine.
 */

#include <math.h>
#include <float.h>
#include "semicolon_lapack_single.h"

/**
 * SLARTG generates a plane rotation so that
 * @rst
 * .. code-block:: text
 *
 *     [  C  S  ]  .  [ F ]  =  [ R ]
 *     [ -S  C  ]     [ G ]     [ 0 ]
 * @endrst
 * where C**2 + S**2 = 1.
 *
 * The mathematical formulas used for C and S are
 * @rst
 * .. code-block:: text
 *
 *     R = sign(F) * sqrt(F**2 + G**2)
 *     C = F / R
 *     S = G / R
 * @endrst
 * Hence C >= 0. The algorithm used to compute these quantities
 * incorporates scaling to avoid overflow or underflow in computing the
 * square root of the sum of squares.
 *
 * This version is discontinuous in R at F = 0 but it returns the same
 * C and S as CLARTG for complex inputs (F,0) and (G,0).
 *
 * This is a more accurate version of the BLAS1 routine SROTG,
 * with the following other differences:
 * - F and G are unchanged on return.
 * - If G=0, then C=1 and S=0.
 * - If F=0 and (G != 0), then C=0 and S=sign(1,G) without doing any
 *   floating point operations (saves work in SBDSQR when
 *   there are zeros on the diagonal).
 *
 * @param[in]  f  The first component of vector to be rotated.
 * @param[in]  g  The second component of vector to be rotated.
 * @param[out] c  The cosine of the rotation.
 * @param[out] s  The sine of the rotation.
 * @param[out] r  The nonzero component of the rotated vector.
 *
 * @par Further Details:
 * @rst
 * Anderson E. (2017)
 * Algorithm 978: Safe Scaling in the Level 1 BLAS
 * ACM Trans Math Softw 44:1--28
 * https://doi.org/10.1145/3061665
 * @endrst
 */
void slartg(const f32 f, const f32 g, f32* c, f32* s, f32* r)
{
    f32 safmin = slamch("S");
    f32 safmax = 1.0f / safmin;
    f32 rtmin = sqrtf(safmin);
    f32 rtmax = sqrtf(safmax / 2.0f);

    f32 f1 = fabsf(f);
    f32 g1 = fabsf(g);

    if (g == 0.0f) {
        *c = 1.0f;
        *s = 0.0f;
        *r = f;
    } else if (f == 0.0f) {
        *c = 0.0f;
        *s = copysignf(1.0f, g);
        *r = g1;
    } else if (f1 > rtmin && f1 < rtmax &&
               g1 > rtmin && g1 < rtmax) {
        f32 d = sqrtf(f * f + g * g);
        *c = f1 / d;
        *r = copysignf(d, f);
        *s = g / (*r);
    } else {
        f32 u = (safmin > f1) ? safmin : f1;
        u = (u > g1) ? u : g1;
        u = (safmax < u) ? safmax : u;
        f32 fs = f / u;
        f32 gs = g / u;
        f32 d = sqrtf(fs * fs + gs * gs);
        *c = fabsf(fs) / d;
        *r = copysignf(d, f);
        *s = gs / (*r);
        *r = (*r) * u;
    }
}
