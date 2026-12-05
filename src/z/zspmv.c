/**
 * @file zspmv.c
 * @brief ZSPMV performs the matrix-vector operation y := alpha*A*x + beta*y for complex symmetric packed matrices.
 */

#include <complex.h>
#include "semicolon_lapack_complex_double.h"

/**
 * ZSPMV performs the matrix-vector operation
 * @rst
 * .. code-block:: text
 *
 *     y := alpha*A*x + beta*y,
 * @endrst
 * where alpha and beta are scalars, x and y are n element vectors and
 * A is an n by n symmetric matrix, supplied in packed form.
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
 * @param[in]     AP     Array of dimension at least `(n*(n+1))/2`.
 *                       Before entry, with `uplo='U'` or `'u'`, the array `AP` must
 *                       contain the upper triangular part of the symmetric matrix
 *                       packed sequentially, column by column, so that `AP[0]`
 *                       contains a(0,0), `AP[1]` and `AP[2]` contain a(0,1)
 *                       and a(1,1) respectively, and so on.
 *                       Before entry, with `uplo='L'` or `'l'`, the array `AP` must
 *                       contain the lower triangular part of the symmetric matrix
 *                       packed sequentially, column by column, so that `AP[0]`
 *                       contains a(0,0), `AP[1]` and `AP[2]` contain a(1,0)
 *                       and a(2,0) respectively, and so on.
 *                       Unchanged on exit.
 * @param[in]     X      Array of dimension at least `1 + (n-1)*abs(incx)`.
 *                       Before entry, the incremented array `X` must contain the
 *                       n-element vector x.
 *                       Unchanged on exit.
 * @param[in]     incx   On entry, `incx` specifies the increment for the elements of
 *                       `X`. `incx` must not be zero.
 *                       Unchanged on exit.
 * @param[in]     beta   On entry, `beta` specifies the scalar beta. When `beta` is
 *                       supplied as zero then `Y` need not be set on input.
 *                       Unchanged on exit.
 * @param[in,out] Y      Array of dimension at least `1 + (n-1)*abs(incy)`.
 *                       Before entry, the incremented array `Y` must contain the n
 *                       element vector y. On exit, `Y` is overwritten by the updated
 *                       vector y.
 * @param[in]     incy   On entry, `incy` specifies the increment for the elements of
 *                       `Y`. `incy` must not be zero.
 *                       Unchanged on exit.
 */
void zspmv(
    const char* uplo,
    const INT n,
    const c128 alpha,
    const c128* restrict AP,
    const c128* restrict X,
    const INT incx,
    const c128 beta,
    c128* restrict Y,
    const INT incy)
{
    const c128 ONE = CMPLX(1.0, 0.0);
    const c128 ZERO = CMPLX(0.0, 0.0);

    INT i, info, ix, iy, j, jx, jy, k, kk, kx, ky;
    c128 temp1, temp2;

    info = 0;
    if (!(uplo[0] == 'U' || uplo[0] == 'u') &&
        !(uplo[0] == 'L' || uplo[0] == 'l')) {
        info = 1;
    } else if (n < 0) {
        info = 2;
    } else if (incx == 0) {
        info = 6;
    } else if (incy == 0) {
        info = 9;
    }
    if (info != 0) {
        xerbla("ZSPMV ", info);
        return;
    }

    if ((n == 0) || ((alpha == ZERO) && (beta == ONE)))
        return;

    if (incx > 0) {
        kx = 0;
    } else {
        kx = -(n - 1) * incx;
    }
    if (incy > 0) {
        ky = 0;
    } else {
        ky = -(n - 1) * incy;
    }

    if (beta != ONE) {
        if (incy == 1) {
            if (beta == ZERO) {
                for (i = 0; i < n; i++) {
                    Y[i] = ZERO;
                }
            } else {
                for (i = 0; i < n; i++) {
                    Y[i] = beta * Y[i];
                }
            }
        } else {
            iy = ky;
            if (beta == ZERO) {
                for (i = 0; i < n; i++) {
                    Y[iy] = ZERO;
                    iy = iy + incy;
                }
            } else {
                for (i = 0; i < n; i++) {
                    Y[iy] = beta * Y[iy];
                    iy = iy + incy;
                }
            }
        }
    }
    if (alpha == ZERO)
        return;
    kk = 0;
    if (uplo[0] == 'U' || uplo[0] == 'u') {

        if ((incx == 1) && (incy == 1)) {
            for (j = 0; j < n; j++) {
                temp1 = alpha * X[j];
                temp2 = ZERO;
                k = kk;
                for (i = 0; i < j; i++) {
                    Y[i] = Y[i] + temp1 * AP[k];
                    temp2 = temp2 + AP[k] * X[i];
                    k = k + 1;
                }
                Y[j] = Y[j] + temp1 * AP[kk + j] + alpha * temp2;
                kk = kk + j + 1;
            }
        } else {
            jx = kx;
            jy = ky;
            for (j = 0; j < n; j++) {
                temp1 = alpha * X[jx];
                temp2 = ZERO;
                ix = kx;
                iy = ky;
                for (k = kk; k < kk + j; k++) {
                    Y[iy] = Y[iy] + temp1 * AP[k];
                    temp2 = temp2 + AP[k] * X[ix];
                    ix = ix + incx;
                    iy = iy + incy;
                }
                Y[jy] = Y[jy] + temp1 * AP[kk + j] + alpha * temp2;
                jx = jx + incx;
                jy = jy + incy;
                kk = kk + j + 1;
            }
        }
    } else {

        if ((incx == 1) && (incy == 1)) {
            for (j = 0; j < n; j++) {
                temp1 = alpha * X[j];
                temp2 = ZERO;
                Y[j] = Y[j] + temp1 * AP[kk];
                k = kk + 1;
                for (i = j + 1; i < n; i++) {
                    Y[i] = Y[i] + temp1 * AP[k];
                    temp2 = temp2 + AP[k] * X[i];
                    k = k + 1;
                }
                Y[j] = Y[j] + alpha * temp2;
                kk = kk + (n - j);
            }
        } else {
            jx = kx;
            jy = ky;
            for (j = 0; j < n; j++) {
                temp1 = alpha * X[jx];
                temp2 = ZERO;
                Y[jy] = Y[jy] + temp1 * AP[kk];
                ix = jx;
                iy = jy;
                for (k = kk + 1; k < kk + n - j; k++) {
                    ix = ix + incx;
                    iy = iy + incy;
                    Y[iy] = Y[iy] + temp1 * AP[k];
                    temp2 = temp2 + AP[k] * X[ix];
                }
                Y[jy] = Y[jy] + alpha * temp2;
                jx = jx + incx;
                jy = jy + incy;
                kk = kk + (n - j);
            }
        }
    }
}
