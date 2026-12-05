/**
 * @file zgeqr2p.c
 * @brief ZGEQR2P computes a QR factorization of a general M-by-N matrix
 *        with non-negative diagonal elements using an unblocked algorithm.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>

/**
 * ZGEQR2P computes a QR factorization of a complex m-by-n matrix A:
 * @rst
 * .. code-block:: text
 *
 *     A = Q * ( R ),
 *             ( 0 )
 * @endrst
 * where:
 * - Q is a m-by-m unitary matrix;
 * - R is an upper-triangular n-by-n matrix with nonnegative diagonal
 *   entries;
 * - 0 is a (m-n)-by-n zero matrix, if `m>n`.
 *
 * @param[in]     m     The number of rows of the matrix A. `m>=0`.
 * @param[in]     n     The number of columns of the matrix A. `n>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the m by n matrix A.
 *                      On exit, the elements on and above the diagonal of the array
 *                      contain the min(m,n) by n upper trapezoidal matrix R (R is
 *                      upper triangular if `m>=n`). The diagonal entries of R
 *                      are real and nonnegative; the elements below the diagonal,
 *                      with the array `tau`, represent the unitary matrix Q as a
 *                      product of elementary reflectors (see Further Details).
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
 *     Q = H(0) H(1) . . . H(k-1), where k = min(m,n).
 *
 *     Each H(i) has the form
 *
 *     H(i) = I - tau * v * v**H
 *
 *     where tau is a complex scalar, and v is a complex vector with
 *     v[0:i-1] = 0 and v[i] = 1; v[i+1:m-1] is stored on exit in A[i+1:m-1, i],
 *     and tau in tau[i].
 *
 * See Lapack Working Note 203 for details
 * @endrst
 */
void zgeqr2p(const INT m, const INT n,
             c128* restrict A, const INT lda,
             c128* restrict tau,
             c128* restrict work,
             INT* info)
{
    INT i, k;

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
        xerbla("ZGEQR2P", -(*info));
        return;
    }

    k = m < n ? m : n;

    for (i = 0; i < k; i++) {
        /* Generate elementary reflector H(i) to annihilate A(i+1:m-1, i) */
        zlarfgp(m - i, &A[i + i * lda],
                &A[((i + 1) < m ? (i + 1) : i) + i * lda], 1, &tau[i]);

        if (i < n - 1) {
            /* Apply H(i)**H to A(i:m-1, i+1:n-1) from the left */
            c128 conjtau = conj(tau[i]);
            zlarf1f("L", m - i, n - i - 1,
                    &A[i + i * lda], 1, conjtau,
                    &A[i + (i + 1) * lda], lda, work);
        }
    }
}
