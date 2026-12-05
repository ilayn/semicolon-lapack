/**
 * @file ssptrd.c
 * @brief SSPTRD reduces a real symmetric matrix stored in packed form to
 *        symmetric tridiagonal form by an orthogonal similarity transformation.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SSPTRD reduces a real symmetric matrix A stored in packed form to
 * symmetric tridiagonal form T by an orthogonal similarity
 * transformation: `Q**T * A * Q = T`.
 *
 * @param[in]     uplo
 *                       - `'U'`: Upper triangle of A is stored;
 *                       - `'L'`: Lower triangle of A is stored.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in,out] AP     Array of dimension (`n*(n+1)/2`).
 *                       On entry, the upper or lower triangle of the symmetric
 *                       matrix A, packed columnwise in a linear array. The j-th
 *                       column of A is stored in the array AP as follows:
 *                       if `uplo='U'`, `AP[i + j*(j+1)/2] = A(i,j)` for `0<=i<=j`;
 *                       if `uplo='L'`, `AP[i + j*(2*n-j-1)/2] = A(i,j)` for
 *                       `j<=i<=n-1`.
 *                       On exit, if `uplo='U'`, the diagonal and first
 *                       superdiagonal of A are overwritten by the corresponding
 *                       elements of the tridiagonal matrix T, and the elements
 *                       above the first superdiagonal, with the array `tau`,
 *                       represent the orthogonal matrix Q as a product of
 *                       elementary reflectors; if `uplo='L'`, the diagonal and
 *                       first subdiagonal of A are over-written by the
 *                       corresponding elements of the tridiagonal matrix T, and
 *                       the elements below the first subdiagonal, with the
 *                       array `tau`, represent the orthogonal matrix Q as a
 *                       product of elementary reflectors. See Further Details.
 * @param[out]    D      Array of dimension (`n`).
 *                       The diagonal elements of the tridiagonal matrix T:
 *                       `D[i] = A(i,i)`.
 * @param[out]    E      Array of dimension (`n-1`).
 *                       The off-diagonal elements of the tridiagonal matrix T:
 *                       `E[i] = A(i,i+1)` if `uplo='U'`, `E[i] = A(i+1,i)` if
 *                       `uplo='L'`.
 * @param[out]    tau    Array of dimension (`n-1`).
 *                       The scalar factors of the elementary reflectors (see
 *                       Further Details).
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * If ``uplo='U'``, the matrix Q is represented as a product of elementary
 * reflectors
 *
 * .. code-block:: text
 *
 *     Q = H(n-2) . . . H(1) H(0).
 *
 * Each H(i) has the form
 *
 * .. code-block:: text
 *
 *     H(i) = I - tau * v * v**T
 *
 * where tau is a real scalar, and v is a real vector with
 * v[i+1:n-1] = 0 and v[i] = 1; v[0:i-1] is stored on exit in AP,
 * overwriting A[0:i-1, i+1], and tau is stored in ``tau[i]``.
 *
 * If ``uplo='L'``, the matrix Q is represented as a product of elementary
 * reflectors
 *
 * .. code-block:: text
 *
 *     Q = H(0) H(1) . . . H(n-2).
 *
 * Each H(i) has the form
 *
 * .. code-block:: text
 *
 *     H(i) = I - tau * v * v**T
 *
 * where tau is a real scalar, and v is a real vector with
 * v[0:i] = 0 and v[i+1] = 1; v[i+2:n-1] is stored on exit in AP,
 * overwriting A[i+2:n-1, i], and tau is stored in ``tau[i]``.
 * @endrst
 */
void ssptrd(const char* uplo, const INT n, f32* restrict AP,
            f32* restrict D, f32* restrict E,
            f32* restrict tau, INT* info)
{
    const f32 ONE = 1.0f;
    const f32 ZERO = 0.0f;
    const f32 HALF = 0.5f;

    INT upper;
    INT i, i1, i1i1, ii;
    f32 alpha, taui;

    *info = 0;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    }
    if (*info != 0) {
        xerbla("SSPTRD", -(*info));
        return;
    }

    if (n <= 0) {
        return;
    }

    if (upper) {
        /* Reduce the upper triangle of A.
           i1 is the index in AP of A(0,i+1). */

        i1 = n * (n - 1) / 2;
        for (i = n - 2; i >= 0; i--) {

            /* Generate elementary reflector H(i) = I - tau * v * v**T
               to annihilate A(0:i-1,i+1) */

            slarfg(i + 1, &AP[i1 + i], &AP[i1], 1, &taui);
            E[i] = AP[i1 + i];

            if (taui != ZERO) {

                /* Apply H(i) from both sides to A(0:i,0:i) */

                AP[i1 + i] = ONE;

                /* Compute  y := tau * A * v  storing y in tau(0:i) */

                cblas_sspmv(CblasColMajor, CblasUpper, i + 1, taui, AP,
                            &AP[i1], 1, ZERO, tau, 1);

                /* Compute  w := y - 1/2 * tau * (y**T *v) * v */

                alpha = -HALF * taui * cblas_sdot(i + 1, tau, 1, &AP[i1], 1);
                cblas_saxpy(i + 1, alpha, &AP[i1], 1, tau, 1);

                /* Apply the transformation as a rank-2 update:
                      A := A - v * w**T - w * v**T */

                cblas_sspr2(CblasColMajor, CblasUpper, i + 1, -ONE,
                            &AP[i1], 1, tau, 1, AP);

                AP[i1 + i] = E[i];
            }
            D[i + 1] = AP[i1 + i + 1];
            tau[i] = taui;
            i1 = i1 - (i + 1);
        }
        D[0] = AP[0];
    } else {
        /* Reduce the lower triangle of A. ii is the index in AP of
           A(i,i) and i1i1 is the index of A(i+1,i+1). */

        ii = 0;
        for (i = 0; i < n - 1; i++) {
            i1i1 = ii + n - i;

            /* Generate elementary reflector H(i) = I - tau * v * v**T
               to annihilate A(i+2:n-1,i) */

            slarfg(n - i - 1, &AP[ii + 1], &AP[ii + 2], 1, &taui);
            E[i] = AP[ii + 1];

            if (taui != ZERO) {

                /* Apply H(i) from both sides to A(i+1:n-1,i+1:n-1) */

                AP[ii + 1] = ONE;

                /* Compute  y := tau * A * v  storing y in tau(i:n-2) */

                cblas_sspmv(CblasColMajor, CblasLower, n - i - 1, taui,
                            &AP[i1i1], &AP[ii + 1], 1, ZERO, &tau[i], 1);

                /* Compute  w := y - 1/2 * tau * (y**T *v) * v */

                alpha = -HALF * taui * cblas_sdot(n - i - 1, &tau[i], 1,
                                                   &AP[ii + 1], 1);
                cblas_saxpy(n - i - 1, alpha, &AP[ii + 1], 1, &tau[i], 1);

                /* Apply the transformation as a rank-2 update:
                      A := A - v * w**T - w * v**T */

                cblas_sspr2(CblasColMajor, CblasLower, n - i - 1, -ONE,
                            &AP[ii + 1], 1, &tau[i], 1, &AP[i1i1]);

                AP[ii + 1] = E[i];
            }
            D[i] = AP[ii];
            tau[i] = taui;
            ii = i1i1;
        }
        D[n - 1] = AP[ii];
    }
}
