/**
 * @file sgelq2.c
 * @brief SGELQ2 computes an LQ factorization of a general M-by-N matrix
 *        using an unblocked algorithm.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SGELQ2 computes an LQ factorization of a real m-by-n matrix A:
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
 *                      with the array `tau`, represent the orthogonal matrix Q as a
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
 *     Q = H(k-1) . . . H(1) H(0), where k = min(m,n).
 *
 *     Each H(i) has the form
 *
 *     H(i) = I - tau * v * v**T
 *
 *     where tau is a real scalar, and v is a real vector with
 *     v[0:i-1] = 0 and v[i] = 1; v[i+1:n-1] is stored on exit in A[i, i+1:n-1],
 *     and tau in tau[i].
 * @endrst
 */
void sgelq2(const INT m, const INT n,
            f32* restrict A, const INT lda,
            f32* restrict tau,
            f32* restrict work,
            INT* info)
{
    INT i, k;
    f32 aii;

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
        xerbla("SGELQ2", -(*info));
        return;
    }

    k = m < n ? m : n;

    for (i = 0; i < k; i++) {
        /* Generate elementary reflector H(i) to annihilate A(i, i+1:n-1) */
        slarfg(n - i, &A[i + i * lda],
               &A[i + ((i + 1) < n ? (i + 1) : i) * lda], lda, &tau[i]);

        if (i < m - 1) {
            /* Apply H(i) to A(i+1:m-1, i:n-1) from the right */
            aii = A[i + i * lda];
            A[i + i * lda] = 1.0f;
            slarf1f("R", m - i - 1, n - i,
                    &A[i + i * lda], lda, tau[i],
                    &A[(i + 1) + i * lda], lda, work);
            A[i + i * lda] = aii;
        }
    }
}
