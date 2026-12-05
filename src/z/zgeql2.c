/**
 * @file zgeql2.c
 * @brief ZGEQL2 computes a QL factorization of a general M-by-N matrix
 *        using an unblocked algorithm.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZGEQL2 computes a QL factorization of a complex m by n matrix A:
 * `A = Q * L`.
 *
 * @param[in]     m     The number of rows of the matrix `A`. `m>=0`.
 * @param[in]     n     The number of columns of the matrix `A`. `n>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the m by n matrix A.
 *                      On exit, if `m>=n`, the lower triangle of the subarray
 *                      `A[m-n:m-1, 0:n-1]` contains the n by n lower triangular matrix L;
 *                      if `m<=n`, the elements on and below the (n-m)-th
 *                      superdiagonal contain the m by n lower trapezoidal matrix L;
 *                      the remaining elements, with the array `tau`, represent the
 *                      unitary matrix Q as a product of elementary reflectors
 *                      (see Further Details).
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    tau   Array of dimension (`min(m,n)`).
 *                      The scalar factors of the elementary reflectors (see Further
 *                      Details).
 * @param[out]    work  Array of dimension (`n`).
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
 *     H(i) = I - tau * v * v**H
 *
 *     where tau is a complex scalar, and v is a complex vector with
 *     v[m-k+i+1:m-1] = 0 and v[m-k+i] = 1; v[0:m-k+i-1] is stored on exit in
 *     A[0:m-k+i-1, n-k+i], and tau in tau[i].
 * @endrst
 */
void zgeql2(const INT m, const INT n,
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
        xerbla("ZGEQL2", -(*info));
        return;
    }

    k = m < n ? m : n;

    for (i = k - 1; i >= 0; i--) {
        /* Generate elementary reflector H(i) to annihilate A(0:m-k+i-1, n-k+i) */
        zlarfg(m - k + i + 1, &A[(m - k + i) + (n - k + i) * lda],
               &A[0 + (n - k + i) * lda], 1, &tau[i]);

        if (n - k + i > 0) {
            /* Apply H(i)**H to A(0:m-k+i, 0:n-k+i-1) from the left */
            aii = A[(m - k + i) + (n - k + i) * lda];
            A[(m - k + i) + (n - k + i) * lda] = CMPLX(1.0, 0.0);
            zlarf1l("L", m - k + i + 1, n - k + i,
                    &A[0 + (n - k + i) * lda], 1, conj(tau[i]),
                    A, lda, work);
            A[(m - k + i) + (n - k + i) * lda] = aii;
        }
    }
}
