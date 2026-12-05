/**
 * @file clarfy.c
 * @brief CLARFY applies an elementary reflector to a Hermitian matrix.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CLARFY applies an elementary reflector, or Householder matrix, H,
 * to an n x n Hermitian matrix C, from both the left and the right.
 *
 * H is represented in the form
 * @rst
 * .. code-block:: text
 *
 *     H = I - tau * v * v'
 * @endrst
 * where tau is a scalar and v is a vector.
 *
 * If tau is zero, then H is taken to be the unit matrix.
 *
 * @param[in]     uplo   Specifies whether the upper or lower triangular part of the
 *                       Hermitian matrix C is stored.
 *                       - `'U'`: Upper triangle
 *                       - `'L'`: Lower triangle
 * @param[in]     n      The number of rows and columns of the matrix C. `n>=0`.
 * @param[in]     V      Array of dimension (`1+(n-1)*abs(incv)`).
 *                       The vector v as described above.
 * @param[in]     incv   The increment between successive elements of v. `incv`
 *                       must not be zero.
 * @param[in]     tau    The value tau as described above.
 * @param[in,out] C      Array of dimension (`ldc`, `n`).
 *                       On entry, the matrix C.
 *                       On exit, C is overwritten by H * C * H'.
 * @param[in]     ldc    The leading dimension of the array `C`. `ldc>=max(1,n)`.
 * @param[out]    work   Array of dimension (`n`).
 */
void clarfy(const char* uplo, const INT n,
            const c64* restrict V,
            const INT incv, const c64 tau,
            c64* restrict C,
            const INT ldc, c64* restrict work)
{
    const c64 ZERO = CMPLXF(0.0f, 0.0f);
    const c64 ONE = CMPLXF(1.0f, 0.0f);
    const c64 HALF = CMPLXF(0.5f, 0.0f);
    c64 alpha;
    c64 neg_tau;
    c64 dotc;
    CBLAS_UPLO cblas_uplo;

    if (tau == ZERO) {
        return;
    }

    cblas_uplo = (uplo[0] == 'U' || uplo[0] == 'u') ? CblasUpper : CblasLower;

    /* Form  w:= C * v */
    cblas_chemv(CblasColMajor, cblas_uplo, n, &ONE, C, ldc, V, incv,
                &ZERO, work, 1);

    cblas_cdotc_sub(n, work, 1, V, incv, &dotc);
    alpha = -HALF * tau * dotc;
    cblas_caxpy(n, &alpha, V, incv, work, 1);

    /* C := C - v * w' - w * v' */
    neg_tau = -tau;
    cblas_cher2(CblasColMajor, cblas_uplo, n, &neg_tau, V, incv, work, 1,
                C, ldc);
}
