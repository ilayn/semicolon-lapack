/**
 * @file dlarfgp.c
 * @brief DLARFGP generates an elementary reflector (Householder matrix)
 *        with non-negative beta.
 */

#include <math.h>
#include <float.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_double.h"

/**
 * DLARFGP generates a real elementary reflector H of order n, such
 * that
 * @rst
 * .. code-block:: text
 *
 *     H * ( alpha ) = ( beta ),   H**T * H = I.
 *         (   x   )   (   0  )
 * @endrst
 * where alpha and beta are scalars, beta is non-negative, and x is
 * an (n-1)-element real vector. H is represented in the form
 * @rst
 * .. code-block:: text
 *
 *     H = I - tau * ( 1 ) * ( 1 v**T ) ,
 *                   ( v )
 * @endrst
 * where tau is a real scalar and v is a real (n-1)-element
 * vector.
 *
 * If the elements of x are all zero, then `tau=0` and H is taken to be
 * the unit matrix.
 *
 * @param[in]     n      The order of the elementary reflector.
 * @param[in,out] alpha  On entry, the value alpha.
 *                       On exit, it is overwritten with the value beta.
 * @param[in,out] x      Array of dimension (`1+(n-2)*abs(incx)`).
 *                       On entry, the vector x.
 *                       On exit, it is overwritten with the vector v.
 * @param[in]     incx   The increment between elements of `x`. `incx>0`.
 * @param[out]    tau    The value tau.
 */
void dlarfgp(const INT n, f64* alpha, f64* restrict x,
             const INT incx, f64* tau)
{
    const f64 TWO = 2.0;
    const f64 ONE = 1.0;
    const f64 HALF = 0.5;
    f64 xnorm, beta, bignum, eps, savealpha, smlnum;
    INT j, knt;

    if (n <= 0) {
        *tau = 0.0;
        return;
    }

    eps = DBL_EPSILON;
    xnorm = cblas_dnrm2(n - 1, x, incx);

    if (xnorm <= eps * fabs(*alpha)) {
        /*
         * H = [+/-1, 0; I], sign chosen so ALPHA >= 0.
         */
        if (*alpha >= 0.0) {
            /* When TAU == 0, the vector is special-cased to be
             * all zeros in the application routines. We do not need
             * to clear it. */
            *tau = 0.0;
        } else {
            /* However, the application routines rely on explicit
             * zero checks when TAU != 0, and we must clear X. */
            *tau = TWO;
            for (j = 0; j < n - 1; j++) {
                x[j * incx] = 0.0;
            }
            *alpha = -(*alpha);
        }
    } else {
        /*
         * General case
         */
        beta = copysign(dlapy2(*alpha, xnorm), *alpha);
        smlnum = dlamch("S") / dlamch("E");
        knt = 0;

        if (fabs(beta) < smlnum) {
            /*
             * XNORM, BETA may be inaccurate; scale X and recompute them
             */
            bignum = ONE / smlnum;
            while (fabs(beta) < smlnum && knt < 20) {
                knt++;
                cblas_dscal(n - 1, bignum, x, incx);
                beta *= bignum;
                *alpha *= bignum;
            }

            /* New BETA is at most 1, at least SMLNUM */
            xnorm = cblas_dnrm2(n - 1, x, incx);
            beta = copysign(dlapy2(*alpha, xnorm), *alpha);
        } else if (fabs(beta) > HALF * DBL_MAX) {
            /*
             * |ALPHA| <= |BETA|, so ALPHA+BETA can overflow only when
             * |BETA| > HUGE/2; scale X down and recompute them.
             */
            bignum = ONE / smlnum;
            knt = -1;
            cblas_dscal(n - 1, smlnum, x, incx);
            *alpha *= smlnum;
            xnorm = cblas_dnrm2(n - 1, x, incx);
            beta = copysign(dlapy2(*alpha, xnorm), *alpha);
        }

        savealpha = *alpha;
        *alpha += beta;

        if (beta < 0.0) {
            beta = -beta;
            *tau = -(*alpha) / beta;
        } else {
            *alpha = xnorm * (xnorm / *alpha);
            *tau = *alpha / beta;
            *alpha = -(*alpha);
        }

        if (fabs(*tau) <= smlnum) {
            /*
             * In the case where the computed TAU ends up being a
             * denormalized number, it loses relative accuracy. This is
             * a BIG problem. Solution: flush TAU to ZERO (or TWO).
             *
             * (Bug report provided by Pat Quillen from MathWorks
             *  on Jul 29, 2009.)
             */
            if (savealpha >= 0.0) {
                *tau = 0.0;
            } else {
                *tau = TWO;
                for (j = 0; j < n - 1; j++) {
                    x[j * incx] = 0.0;
                }
                beta = -savealpha;
            }
        } else {
            /*
             * This is the general case.
             */
            if (fabs(*alpha) < smlnum) {
                cblas_dscal(n - 1, ONE / smlnum, x, incx);
                cblas_dscal(n - 1, smlnum / *alpha, x, incx);
            } else {
                cblas_dscal(n - 1, ONE / *alpha, x, incx);
            }
        }

        /*
         * Undo the scaling.  If BETA is subnormal, it may lose relative
         * accuracy
         */
        for (j = 0; j < knt; j++) {
            beta *= smlnum;
        }
        if (knt < 0) {
            beta *= bignum;
        }
        *alpha = beta;
    }
}
