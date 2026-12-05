/**
 * @file zgelqt.c
 * @brief ZGELQT computes a blocked LQ factorization of a general M-by-N matrix
 *        using the compact WY representation of Q.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>

/**
 * ZGELQT computes a blocked LQ factorization of a complex M-by-N matrix A
 * using the compact WY representation of Q.
 *
 * @param[in]     m     The number of rows of the matrix A. `m>=0`.
 * @param[in]     n     The number of columns of the matrix A. `n>=0`.
 * @param[in]     mb    The block size to be used in the blocked LQ. `min(m,n)>=mb>=1`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the M-by-N matrix A.
 *                      On exit, the elements on and below the diagonal of the array
 *                      contain the M-by-MIN(M,N) lower trapezoidal matrix L (L is
 *                      lower triangular if `m<=n`); the elements above the diagonal
 *                      are the rows of V.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    T     Array of dimension (`ldt`, `min(m,n)`).
 *                      The upper triangular block reflectors stored in compact form
 *                      as a sequence of upper triangular blocks. See below
 *                      for further details.
 * @param[in]     ldt   The leading dimension of the array `T`. `ldt>=mb`.
 * @param[out]    work  Array of dimension (`mb*m`).
 *                      Note: A smaller workspace of `mb*(m-mb)` may also be sufficient,
 *                      but that is yet to be proven. `mb*m` is a conservative estimate
 *                      and the recommended value to use.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The matrix V stores the elementary reflectors H(i) in row i
 * above the diagonal. For example, if M=3 and N=5, the matrix V is
 *
 * .. code-block:: text
 *
 *     V = (  1  v0 v0 v0 v0 )
 *         (     1  v1 v1 v1 )
 *         (         1 v2 v2 )
 *
 * where the vi's represent the vectors which define H(i), which are returned
 * in the matrix A. The 1's along the diagonal of V are not stored in A.
 * Let K=MIN(M,N). The number of blocks is B = ceiling(K/MB), where each
 * block is of order MB except for the last block, which is of order
 * IB = K - (B-1)*MB. For each of the B blocks, a upper triangular block
 * reflector factor is computed: T1, T2, ..., TB. The MB-by-MB (and IB-by-IB
 * for the last block) T's are stored in the MB-by-K matrix T as
 *
 * .. code-block:: text
 *
 *     T = (T1 T2 ... TB).
 * @endrst
 */
void zgelqt(const INT m, const INT n, const INT mb,
            c128* restrict A, const INT lda,
            c128* restrict T, const INT ldt,
            c128* restrict work,
            INT* info)
{
    INT k, i, ib, iinfo;
    INT minmn;

    /* Test the input arguments */
    *info = 0;
    minmn = m < n ? m : n;

    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (mb < 1 || (mb > minmn && minmn > 0)) {
        *info = -3;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -5;
    } else if (ldt < mb) {
        *info = -7;
    }

    if (*info != 0) {
        xerbla("ZGELQT", -(*info));
        return;
    }

    /* Quick return if possible */
    k = minmn;
    if (k == 0) {
        return;
    }

    /* Blocked loop of length K */
    for (i = 0; i < k; i += mb) {
        ib = (k - i) < mb ? (k - i) : mb;

        /* Compute the LQ factorization of the current block A(i:m-1, i:i+ib-1) */
        zgelqt3(ib, n - i, &A[i + i * lda], lda, &T[0 + i * ldt], ldt, &iinfo);

        if (i + ib < m) {
            /* Update by applying H**T to A(i:m-1, i+ib:n-1) from the right */
            zlarfb("R", "N", "F", "R",
                   m - i - ib, n - i, ib,
                   &A[i + i * lda], lda,
                   &T[0 + i * ldt], ldt,
                   &A[(i + ib) + i * lda], lda,
                   work, m - i - ib);
        }
    }
}
