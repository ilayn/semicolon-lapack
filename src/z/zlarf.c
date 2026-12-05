/**
 * @file zlarf.c
 * @brief ZLARF applies an elementary reflector to a general rectangular matrix.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZLARF applies a complex elementary reflector H to a complex m-by-n
 * matrix C, from either the left or the right. H is represented in the
 * form
 * @rst
 * .. code-block:: text
 *
 *     H = I - tau * v * v**H
 * @endrst
 * where tau is a complex scalar and v is a complex vector.
 *
 * If `tau=0`, then H is taken to be the unit matrix.
 *
 * To apply H**H, supply conjg(tau) instead of tau.
 *
 * @param[in]     side
 *                       - `'L'`: form H * C
 *                       - `'R'`: form C * H
 * @param[in]     m      The number of rows of the matrix C.
 * @param[in]     n      The number of columns of the matrix C.
 * @param[in]     v      Array of dimension
 *                       (`1+(m-1)*abs(incv)`) if `side='L'`
 *                       or (`1+(n-1)*abs(incv)`) if `side='R'`.
 *                       The vector v in the representation of H. `v` is not used if
 *                       `tau=0`.
 * @param[in]     incv   The increment between elements of v. `incv!=0`.
 * @param[in]     tau    The value tau in the representation of H.
 * @param[in,out] C      Array of dimension (`ldc`, `n`).
 *                       On entry, the m-by-n matrix C.
 *                       On exit, C is overwritten by the matrix H * C if `side='L'`,
 *                       or C * H if `side='R'`.
 * @param[in]     ldc    The leading dimension of the array `C`. `ldc>=max(1,m)`.
 * @param[out]    work   Array of dimension
 *                       (`n`) if `side='L'`
 *                       or (`m`) if `side='R'`.
 */
void zlarf(const char* side, const INT m, const INT n,
           const c128* restrict v, const INT incv,
           const c128 tau,
           c128* restrict C, const INT ldc,
           c128* restrict work)
{
    const c128 ONE = CMPLX(1.0, 0.0);
    const c128 ZERO = CMPLX(0.0, 0.0);
    INT applyleft;
    INT lastv, lastc, i;

    applyleft = (side[0] == 'L' || side[0] == 'l');
    lastv = 0;
    lastc = 0;

    if (tau != ZERO) {
        /* Set up variables for scanning V. LASTV begins pointing to the end of V. */
        if (applyleft) {
            lastv = m;
        } else {
            lastv = n;
        }

        if (incv > 0) {
            i = (lastv - 1) * incv;
        } else {
            i = 0;
        }

        /* Look for the last non-zero row in V. */
        while (lastv > 0 && v[i] == ZERO) {
            lastv--;
            i -= incv;
        }

        if (applyleft) {
            /* Scan for the last non-zero column in C(0:lastv-1, :) */
            lastc = ilazlc(lastv, n, C, ldc);
        } else {
            /* Scan for the last non-zero row in C(:, 0:lastv-1) */
            lastc = ilazlr(m, lastv, C, ldc);
        }

        /* Set index for V. If INCV < 0, then I points to the end of V.
         * For INCV > 0, set I = 0 */
        if (incv > 0) {
            i = 0;
        }
    }

    /* Note that lastc == 0 renders the BLAS operations null; no special
     * case is needed at this level. */
    if (applyleft) {
        /* Form H * C */
        if (lastv > 0) {
            /* w(0:lastc-1,0) := C(0:lastv-1,0:lastc-1)**H * v(0:lastv-1,0) */
            cblas_zgemv(CblasColMajor, CblasConjTrans,
                        lastv, lastc, &ONE, C, ldc,
                        &v[i], incv, &ZERO, work, 1);

            /* C(0:lastv-1,0:lastc-1) := C(...) - v(0:lastv-1,0) * w(0:lastc-1,0)**H */
            const c128 neg_tau = -tau;
            cblas_zgerc(CblasColMajor, lastv, lastc,
                        &neg_tau, &v[i], incv, work, 1, C, ldc);
        }
    } else {
        /* Form C * H */
        if (lastv > 0) {
            /* w(0:lastc-1,0) := C(0:lastc-1,0:lastv-1) * v(0:lastv-1,0) */
            cblas_zgemv(CblasColMajor, CblasNoTrans,
                        lastc, lastv, &ONE, C, ldc,
                        &v[i], incv, &ZERO, work, 1);

            /* C(0:lastc-1,0:lastv-1) := C(...) - w(0:lastc-1,0) * v(0:lastv-1,0)**H */
            const c128 neg_tau = -tau;
            cblas_zgerc(CblasColMajor, lastc, lastv,
                        &neg_tau, work, 1, &v[i], incv, C, ldc);
        }
    }
}
