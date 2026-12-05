/**
 * @file dlartg.c
 * @brief DLARTG generates a plane rotation with real cosine and real sine.
 */

#include <math.h>
#include <float.h>
#include "semicolon_lapack_double.h"

/**
 * DLARTG generates a plane rotation so that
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
 * C and S as ZLARTG for complex inputs (F,0) and (G,0).
 *
 * This is a more accurate version of the BLAS1 routine DROTG,
 * with the following other differences:
 * - F and G are unchanged on return.
 * - If G=0, then C=1 and S=0.
 * - If F=0 and (G != 0), then C=0 and S=sign(1,G) without doing any
 *   floating point operations (saves work in DBDSQR when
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
void dlartg(const f64 f, const f64 g, f64* c, f64* s, f64* r)
{
    f64 safmin = dlamch("S");
    f64 safmax = 1.0 / safmin;
    f64 rtmin = sqrt(safmin);
    f64 rtmax = sqrt(safmax / 2.0);

    f64 f1 = fabs(f);
    f64 g1 = fabs(g);

    if (g == 0.0) {
        *c = 1.0;
        *s = 0.0;
        *r = f;
    } else if (f == 0.0) {
        *c = 0.0;
        *s = copysign(1.0, g);
        *r = g1;
    } else if (f1 > rtmin && f1 < rtmax &&
               g1 > rtmin && g1 < rtmax) {
        f64 d = sqrt(f * f + g * g);
        *c = f1 / d;
        *r = copysign(d, f);
        *s = g / (*r);
    } else {
        f64 u = (safmin > f1) ? safmin : f1;
        u = (u > g1) ? u : g1;
        u = (safmax < u) ? safmax : u;
        f64 fs = f / u;
        f64 gs = g / u;
        f64 d = sqrt(fs * fs + gs * gs);
        *c = fabs(fs) / d;
        *r = copysign(d, f);
        *s = gs / (*r);
        *r = (*r) * u;
    }
}
