/**
 * @file zspr.c
 * @brief ZSPR performs the symmetrical rank-1 update of a complex symmetric packed matrix.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>

/**
 * ZSPR performs the symmetric rank 1 operation
 * @rst
 * .. code-block:: text
 *
 *     A := alpha*x*x**T + A,
 * @endrst
 * where alpha is a complex scalar, x is an n element vector and A is an
 * n by n symmetric matrix, supplied in packed form.
 *
 * @param[in]     uplo   On entry, `uplo` specifies whether the upper or lower
 *                       triangular part of the matrix A is supplied in the packed
 *                       array `AP` as follows:
 *                       - `uplo='U'` or `'u'`: The upper triangular part of A is
 *                         supplied in `AP`.
 *                       - `uplo='L'` or `'l'`: The lower triangular part of A is
 *                         supplied in `AP`.
 *                       .
 *                       Unchanged on exit.
 * @param[in]     n      On entry, `n` specifies the order of the matrix A.
 *                       `n` must be at least zero.
 *                       Unchanged on exit.
 * @param[in]     alpha  On entry, `alpha` specifies the scalar alpha.
 *                       Unchanged on exit.
 * @param[in]     X      Array of dimension at least `1 + (n-1)*abs(incx)`.
 *                       Before entry, the incremented array `X` must contain the
 *                       n-element vector x.
 *                       Unchanged on exit.
 * @param[in]     incx   On entry, `incx` specifies the increment for the elements of
 *                       `X`. `incx` must not be zero.
 *                       Unchanged on exit.
 * @param[in,out] AP     Array of dimension at least `(n*(n+1))/2`.
 *                       Before entry, with `uplo='U'` or `'u'`, the array `AP` must
 *                       contain the upper triangular part of the symmetric matrix
 *                       packed sequentially, column by column, so that `AP[0]`
 *                       contains a(0,0), `AP[1]` and `AP[2]` contain a(0,1)
 *                       and a(1,1) respectively, and so on. On exit, the array
 *                       `AP` is overwritten by the upper triangular part of the
 *                       updated matrix.
 *                       Before entry, with `uplo='L'` or `'l'`, the array `AP` must
 *                       contain the lower triangular part of the symmetric matrix
 *                       packed sequentially, column by column, so that `AP[0]`
 *                       contains a(0,0), `AP[1]` and `AP[2]` contain a(1,0)
 *                       and a(2,0) respectively, and so on. On exit, the array
 *                       `AP` is overwritten by the lower triangular part of the
 *                       updated matrix.
 */
void zspr(
    const char* uplo,
    const INT n,
    const c128 alpha,
    const c128* restrict X,
    const INT incx,
    c128* restrict AP)
{
    const c128 ZERO = CMPLX(0.0, 0.0);

    INT i, info, ix, j, jx, k, kk, kx;
    c128 temp;

    info = 0;
    if (!(uplo[0] == 'U' || uplo[0] == 'u') &&
        !(uplo[0] == 'L' || uplo[0] == 'l')) {
        info = 1;
    } else if (n < 0) {
        info = 2;
    } else if (incx == 0) {
        info = 5;
    }
    if (info != 0) {
        xerbla("ZSPR  ", info);
        return;
    }

    if ((n == 0) || (alpha == ZERO))
        return;

    if (incx <= 0) {
        kx = -(n - 1) * incx;
    } else if (incx != 1) {
        kx = 0;
    }

    kk = 0;
    if (uplo[0] == 'U' || uplo[0] == 'u') {

        if (incx == 1) {
            for (j = 0; j < n; j++) {
                if (X[j] != ZERO) {
                    temp = alpha * X[j];
                    k = kk;
                    for (i = 0; i < j; i++) {
                        AP[k] = AP[k] + X[i] * temp;
                        k = k + 1;
                    }
                    AP[kk + j] = AP[kk + j] + X[j] * temp;
                } else {
                    AP[kk + j] = AP[kk + j];
                }
                kk = kk + j + 1;
            }
        } else {
            jx = kx;
            for (j = 0; j < n; j++) {
                if (X[jx] != ZERO) {
                    temp = alpha * X[jx];
                    ix = kx;
                    for (k = kk; k < kk + j; k++) {
                        AP[k] = AP[k] + X[ix] * temp;
                        ix = ix + incx;
                    }
                    AP[kk + j] = AP[kk + j] + X[jx] * temp;
                } else {
                    AP[kk + j] = AP[kk + j];
                }
                jx = jx + incx;
                kk = kk + j + 1;
            }
        }
    } else {

        if (incx == 1) {
            for (j = 0; j < n; j++) {
                if (X[j] != ZERO) {
                    temp = alpha * X[j];
                    AP[kk] = AP[kk] + temp * X[j];
                    k = kk + 1;
                    for (i = j + 1; i < n; i++) {
                        AP[k] = AP[k] + X[i] * temp;
                        k = k + 1;
                    }
                } else {
                    AP[kk] = AP[kk];
                }
                kk = kk + n - j;
            }
        } else {
            jx = kx;
            for (j = 0; j < n; j++) {
                if (X[jx] != ZERO) {
                    temp = alpha * X[jx];
                    AP[kk] = AP[kk] + temp * X[jx];
                    ix = jx;
                    for (k = kk + 1; k < kk + n - j; k++) {
                        ix = ix + incx;
                        AP[k] = AP[k] + X[ix] * temp;
                    }
                } else {
                    AP[kk] = AP[kk];
                }
                jx = jx + incx;
                kk = kk + n - j;
            }
        }
    }
}
