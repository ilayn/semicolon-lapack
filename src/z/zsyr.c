/**
 * @file zsyr.c
 * @brief ZSYR performs the symmetric rank-1 update of a complex symmetric matrix.
 */

#include <complex.h>
#include "semicolon_lapack_complex_double.h"

/**
 * ZSYR performs the symmetric rank 1 operation
 * @rst
 * .. code-block:: text
 *
 *     A := alpha*x*x**T + A,
 * @endrst
 * where alpha is a complex scalar, x is an n element vector and A is an
 * n by n symmetric matrix.
 *
 * @param[in]     uplo   On entry, `uplo` specifies whether the upper or lower
 *                       triangular part of the array A is to be referenced as
 *                       follows:
 *                       - `uplo='U'` or `'u'`: Only the upper triangular part of A
 *                         is to be referenced.
 *                       - `uplo='L'` or `'l'`: Only the lower triangular part of A
 *                         is to be referenced.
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
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       Before entry, with `uplo='U'` or `'u'`, the leading n by n
 *                       upper triangular part of the array A must contain the upper
 *                       triangular part of the symmetric matrix and the strictly
 *                       lower triangular part of A is not referenced. On exit, the
 *                       upper triangular part of the array A is overwritten by the
 *                       upper triangular part of the updated matrix.
 *                       Before entry, with `uplo='L'` or `'l'`, the leading n by n
 *                       lower triangular part of the array A must contain the lower
 *                       triangular part of the symmetric matrix and the strictly
 *                       upper triangular part of A is not referenced. On exit, the
 *                       lower triangular part of the array A is overwritten by the
 *                       lower triangular part of the updated matrix.
 * @param[in]     lda    On entry, `lda` specifies the first dimension of A as declared
 *                       in the calling (sub) program. `lda` must be at least
 *                       `max(1,n)`.
 *                       Unchanged on exit.
 */
void zsyr(
    const char* uplo,
    const INT n,
    const c128 alpha,
    const c128* restrict X,
    const INT incx,
    c128* restrict A,
    const INT lda)
{
    const c128 ZERO = CMPLX(0.0, 0.0);

    INT i, info, ix, j, jx, kx;
    c128 temp;

    info = 0;
    if (!(uplo[0] == 'U' || uplo[0] == 'u') &&
        !(uplo[0] == 'L' || uplo[0] == 'l')) {
        info = 1;
    } else if (n < 0) {
        info = 2;
    } else if (incx == 0) {
        info = 5;
    } else if (lda < (1 > n ? 1 : n)) {
        info = 7;
    }
    if (info != 0) {
        xerbla("ZSYR  ", -info);
        return;
    }

    if ((n == 0) || (alpha == ZERO)) {
        return;
    }

    if (incx <= 0) {
        kx = -(n - 1) * incx;
    } else if (incx != 1) {
        kx = 0;
    }

    if (uplo[0] == 'U' || uplo[0] == 'u') {

        if (incx == 1) {
            for (j = 0; j < n; j++) {
                if (X[j] != ZERO) {
                    temp = alpha * X[j];
                    for (i = 0; i <= j; i++) {
                        A[i + j * lda] = A[i + j * lda] + X[i] * temp;
                    }
                }
            }
        } else {
            jx = kx;
            for (j = 0; j < n; j++) {
                if (X[jx] != ZERO) {
                    temp = alpha * X[jx];
                    ix = kx;
                    for (i = 0; i <= j; i++) {
                        A[i + j * lda] = A[i + j * lda] + X[ix] * temp;
                        ix = ix + incx;
                    }
                }
                jx = jx + incx;
            }
        }
    } else {

        if (incx == 1) {
            for (j = 0; j < n; j++) {
                if (X[j] != ZERO) {
                    temp = alpha * X[j];
                    for (i = j; i < n; i++) {
                        A[i + j * lda] = A[i + j * lda] + X[i] * temp;
                    }
                }
            }
        } else {
            jx = kx;
            for (j = 0; j < n; j++) {
                if (X[jx] != ZERO) {
                    temp = alpha * X[jx];
                    ix = jx;
                    for (i = j; i < n; i++) {
                        A[i + j * lda] = A[i + j * lda] + X[ix] * temp;
                        ix = ix + incx;
                    }
                }
                jx = jx + incx;
            }
        }
    }
}
