/**
 * @file classq.c
 * @brief CLASSQ updates a sum of squares represented in scaled form.
 */

#include <math.h>
#include <complex.h>
#include <float.h>
#include "semicolon_lapack_complex_single.h"

/*
 * Blue's scaling constants (la_constants.f90):
 *   tsml = 2^ceiling((minexponent - 1) / 2)
 *   tbig = 2^floor((maxexponent - digits + 1) / 2)
 *   ssml = 2^(-floor((minexponent - digits) / 2))
 *   sbig = 2^(-ceiling((maxexponent + digits - 1) / 2))
 */
#define CEIL_HALF(n)  (((n) >= 0) ? (((n) + 1) / 2) : ((n) / 2))
#define FLOOR_HALF(n) (((n) >= 0) ? ((n) / 2) : (((n) - 1) / 2))

/**
 * CLASSQ returns the values scale_out and sumsq_out such that
 * @rst
 * .. code-block:: text
 *
 *     (scale_out**2)*sumsq_out = x(0)**2 +...+ x(n-1)**2 + (scale**2)*sumsq,
 * @endrst
 * where `x(i) = X[i*incx]`. The value of sumsq is assumed to be
 * non-negative.
 *
 * scale and sumsq must be supplied in `scale` and `sumsq` and scale_out and
 * sumsq_out are overwritten on `scale` and `sumsq` respectively.
 *
 * @param[in]     n     The number of elements to be used from the vector x.
 * @param[in]     X     Array of dimension (`1+(n-1)*abs(incx)`). The vector for
 *                      which a scaled sum of squares is computed:
 *                      `x(i) = X[i*incx]`, `0<=i<=n-1`.
 * @param[in]     incx  The increment between successive values of the vector x.
 *                      - `incx>0`: `X[i*incx] = x(i)` for `0<=i<=n-1`
 *                      - `incx<0`: `X[-(n-1-i)*incx] = x(i)` for `0<=i<=n-1`
 *                      - `incx=0`: x isn't a vector so there is no need to call
 *                        this subroutine. If you call it anyway, it will count
 *                        x(0) in the vector norm n times.
 * @param[in,out] scale On entry, the value scale in the equation above. On
 *                      exit, `scale` is overwritten by scale_out, the scaling
 *                      factor for the sum of squares.
 * @param[in,out] sumsq On entry, the value sumsq in the equation above. On
 *                      exit, `sumsq` is overwritten by sumsq_out, the basic sum
 *                      of squares from which scale_out has been factored out.
 *
 * @par Further Details:
 * @rst
 * Anderson E. (2017)
 * Algorithm 978: Safe Scaling in the Level 1 BLAS
 * ACM Trans Math Softw 44:1--28
 * https://doi.org/10.1145/3061665
 *
 * Blue, James L. (1978)
 * A Portable Fortran Program to Find the Euclidean Norm of a Vector
 * ACM Trans Math Softw 4:15--23
 * https://doi.org/10.1145/355769.355771
 * @endrst
 */
void classq(
    const INT n,
    const c64* restrict X,
    const INT incx,
    f32* scale,
    f32* sumsq)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    const f32 tsml = ldexpf(1.0f, CEIL_HALF(FLT_MIN_EXP - 1));
    const f32 tbig = ldexpf(1.0f, FLOOR_HALF(FLT_MAX_EXP - FLT_MANT_DIG + 1));
    const f32 ssml = ldexpf(1.0f, -FLOOR_HALF(FLT_MIN_EXP - FLT_MANT_DIG));
    const f32 sbig = ldexpf(1.0f, -CEIL_HALF(FLT_MAX_EXP + FLT_MANT_DIG - 1));

    INT i, ix;
    INT notbig;
    f32 abig, amed, asml, ax, ymax, ymin;

    /* Quick return if possible */
    if (isnan(*scale) || isnan(*sumsq)) {
        return;
    }
    if (*sumsq == ZERO) {
        *scale = ONE;
    }
    if (*scale == ZERO) {
        *scale = ONE;
        *sumsq = ZERO;
    }
    if (n <= 0) {
        return;
    }

    /*
     * Compute the sum of squares in 3 accumulators:
     *    abig -- sums of squares scaled down to avoid overflow
     *    asml -- sums of squares scaled up to avoid underflow
     *    amed -- sums of squares that do not require scaling
     * The thresholds and multipliers are:
     *    tbig -- values bigger than this are scaled down by sbig
     *    tsml -- values smaller than this are scaled up by ssml
     */
    notbig = 1;
    asml = ZERO;
    amed = ZERO;
    abig = ZERO;

    if (incx < 0) {
        ix = -(n - 1) * incx;
    } else {
        ix = 0;
    }

    for (i = 0; i < n; i++) {
        ax = fabsf(crealf(X[ix]));
        if (ax > tbig) {
            abig = abig + (ax * sbig) * (ax * sbig);
            notbig = 0;
        } else if (ax < tsml) {
            if (notbig) {
                asml = asml + (ax * ssml) * (ax * ssml);
            }
        } else {
            amed = amed + ax * ax;
        }
        ax = fabsf(cimagf(X[ix]));
        if (ax > tbig) {
            abig = abig + (ax * sbig) * (ax * sbig);
            notbig = 0;
        } else if (ax < tsml) {
            if (notbig) {
                asml = asml + (ax * ssml) * (ax * ssml);
            }
        } else {
            amed = amed + ax * ax;
        }
        ix = ix + incx;
    }

    /*
     * Put the existing sum of squares into one of the accumulators
     */
    if (*sumsq > ZERO) {
        ax = (*scale) * sqrtf(*sumsq);
        if (ax > tbig) {
            if (*scale > ONE) {
                *scale = (*scale) * sbig;
                abig = abig + (*scale) * ((*scale) * (*sumsq));
            } else {
                /* sumsq > tbig^2 => (sbig * (sbig * sumsq)) is representable */
                abig = abig + (*scale) * ((*scale) * (sbig * (sbig * (*sumsq))));
            }
        } else if (ax < tsml) {
            if (notbig) {
                if (*scale < ONE) {
                    *scale = (*scale) * ssml;
                    asml = asml + (*scale) * ((*scale) * (*sumsq));
                } else {
                    /* sumsq < tsml^2 => (ssml * (ssml * sumsq)) is representable */
                    asml = asml + (*scale) * ((*scale) * (ssml * (ssml * (*sumsq))));
                }
            }
        } else {
            amed = amed + (*scale) * ((*scale) * (*sumsq));
        }
    }

    /*
     * Combine abig and amed or amed and asml if more than one
     * accumulator was used.
     */
    if (abig > ZERO) {
        /*
         * Combine abig and amed if abig > 0.
         */
        if (amed > ZERO || isnan(amed)) {
            abig = abig + (amed * sbig) * sbig;
        }
        *scale = ONE / sbig;
        *sumsq = abig;
    } else if (asml > ZERO) {
        /*
         * Combine amed and asml if asml > 0.
         */
        if (amed > ZERO || isnan(amed)) {
            amed = sqrtf(amed);
            asml = sqrtf(asml) / ssml;
            if (asml > amed) {
                ymin = amed;
                ymax = asml;
            } else {
                ymin = asml;
                ymax = amed;
            }
            *scale = ONE;
            *sumsq = ymax * ymax * (ONE + (ymin / ymax) * (ymin / ymax));
        } else {
            *scale = ONE / ssml;
            *sumsq = asml;
        }
    } else {
        /*
         * Otherwise all values are mid-range or zero
         */
        *scale = ONE;
        *sumsq = amed;
    }
}

#undef CEIL_HALF
#undef FLOOR_HALF
