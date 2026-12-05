/**
 * @file slarfy.c
 * @brief SLARFY applies an elementary reflector to a symmetric matrix.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SLARFY applies an elementary reflector, or Householder matrix, H,
 * to an n x n symmetric matrix C, from both the left and the right.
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
 *                       symmetric matrix C is stored.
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
void slarfy(const char* uplo, const INT n, const f32* restrict V,
            const INT incv, const f32 tau, f32* restrict C,
            const INT ldc, f32* restrict work)
{
    f32 alpha;
    CBLAS_UPLO cblas_uplo;

    if (tau == 0.0f) {
        return;
    }

    cblas_uplo = (uplo[0] == 'U' || uplo[0] == 'u') ? CblasUpper : CblasLower;

    /* Form  w:= C * v */
    cblas_ssymv(CblasColMajor, cblas_uplo, n, 1.0f, C, ldc, V, incv, 0.0f, work, 1);

    alpha = -0.5f * tau * cblas_sdot(n, work, 1, V, incv);
    cblas_saxpy(n, alpha, V, incv, work, 1);

    /* C := C - v * w' - w * v' */
    cblas_ssyr2(CblasColMajor, cblas_uplo, n, -tau, V, incv, work, 1, C, ldc);
}
