/**
 * @file sgerq2.c
 * @brief SGERQ2 computes an RQ factorization of a general M-by-N matrix
 *        using an unblocked algorithm.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SGERQ2 computes an RQ factorization of a real m by n matrix A:
 * `A = R * Q`.
 *
 * @param[in]     m     The number of rows of the matrix `A`. `m>=0`.
 * @param[in]     n     The number of columns of the matrix `A`. `n>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the m by n matrix A.
 *                      On exit, if `m<=n`, the upper triangle of the subarray
 *                      `A[0:m-1, n-m:n-1]` contains the m by m upper triangular matrix R;
 *                      if `m>=n`, the elements on and above the (m-n)-th subdiagonal
 *                      contain the m by n upper trapezoidal matrix R; the remaining
 *                      elements, with the array `tau`, represent the orthogonal matrix
 *                      Q as a product of elementary reflectors (see Further
 *                      Details).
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
 *     Q = H(0) H(1) . . . H(k-1), where k = min(m,n).
 *
 *     Each H(i) has the form
 *
 *     H(i) = I - tau * v * v**T
 *
 *     where tau is a real scalar, and v is a real vector with
 *     v[n-k+i+1:n-1] = 0 and v[n-k+i] = 1; v[0:n-k+i-1] is stored on exit in
 *     A[m-k+i, 0:n-k+i-1], and tau in tau[i].
 * @endrst
 */
void sgerq2(const INT m, const INT n,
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
        xerbla("SGERQ2", -(*info));
        return;
    }

    k = m < n ? m : n;

    for (i = k - 1; i >= 0; i--) {
        /* Generate elementary reflector H(i) to annihilate A(m-k+i, 0:n-k+i-1) */
        slarfg(n - k + i + 1, &A[(m - k + i) + (n - k + i) * lda],
               &A[(m - k + i) + 0 * lda], lda, &tau[i]);

        if (m - k + i > 0) {
            /* Apply H(i) to A(0:m-k+i-1, 0:n-k+i) from the right */
            aii = A[(m - k + i) + (n - k + i) * lda];
            A[(m - k + i) + (n - k + i) * lda] = 1.0f;
            slarf1l("R", m - k + i, n - k + i + 1,
                    &A[(m - k + i) + 0 * lda], lda, tau[i],
                    A, lda, work);
            A[(m - k + i) + (n - k + i) * lda] = aii;
        }
    }
}
