/**
 * @file zgelq2.c
 * @brief ZGELQ2 computes an LQ factorization of a general M-by-N matrix
 *        using an unblocked algorithm.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZGELQ2 computes an LQ factorization of a complex m-by-n matrix A:
 * @rst
 * .. code-block:: text
 *
 *     A = ( L 0 ) *  Q
 * @endrst
 * where:
 * - Q is a n-by-n orthogonal matrix;
 * - L is a lower-triangular m-by-m matrix;
 * - 0 is a m-by-(n-m) zero matrix, if `m<n`.
 *
 * @param[in]     m     The number of rows of the matrix A. `m>=0`.
 * @param[in]     n     The number of columns of the matrix A. `n>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the m by n matrix A.
 *                      On exit, the elements on and below the diagonal of the array
 *                      contain the m by min(m,n) lower trapezoidal matrix L (L is
 *                      lower triangular if `m<=n`); the elements above the diagonal,
 *                      with the array `tau`, represent the unitary matrix Q as a
 *                      product of elementary reflectors (see Further Details).
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    tau   Array of dimension (`min(m,n)`).
 *                      The scalar factors of the elementary reflectors (see Further
 *                      Details).
 * @param[out]    work  Array of dimension (`m`).
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The matrix Q is represented as a product of elementary reflectors
 *
 * .. code-block:: text
 *
 *     Q = H(k-1)**H . . . H(1)**H H(0)**H, where k = min(m,n).
 *
 *     Each H(i) has the form
 *
 *     H(i) = I - tau * v * v**H
 *
 *     where tau is a complex scalar, and v is a complex vector with
 *     v[0:i-1] = 0 and v[i] = 1; conjg(v[i+1:n-1]) is stored on exit in
 *     A[i, i+1:n-1], and tau in tau[i].
 * @endrst
 */
void zgelq2(const INT m, const INT n,
            c128* restrict A, const INT lda,
            c128* restrict tau,
            c128* restrict work,
            INT* info)
{
    INT i, k;
    c128 aii;

    /* Test the input arguments */
    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -4;
    }
    if (*info != 0) {
        xerbla("ZGELQ2", -(*info));
        return;
    }

    k = m < n ? m : n;

    for (i = 0; i < k; i++) {
        /* Generate elementary reflector H(i) to annihilate A(i, i+1:n-1) */
        zlacgv(n - i, &A[i + i * lda], lda);
        zlarfg(n - i, &A[i + i * lda],
               &A[i + ((i + 1) < n ? (i + 1) : i) * lda], lda, &tau[i]);

        if (i < m - 1) {
            /* Apply H(i) to A(i+1:m-1, i:n-1) from the right */
            aii = A[i + i * lda];
            A[i + i * lda] = CMPLX(1.0, 0.0);
            zlarf1f("R", m - i - 1, n - i,
                    &A[i + i * lda], lda, tau[i],
                    &A[(i + 1) + i * lda], lda, work);
            A[i + i * lda] = aii;
        }
        zlacgv(n - i, &A[i + i * lda], lda);
    }
}
