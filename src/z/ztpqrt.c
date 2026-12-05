/**
 * @file ztpqrt.c
 * @brief ZTPQRT computes a blocked QR factorization of a complex
 *        "triangular-pentagonal" matrix.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZTPQRT computes a blocked QR factorization of a complex
 * "triangular-pentagonal" matrix C, which is composed of a
 * triangular block A and pentagonal block B, using the compact
 * WY representation for Q.
 *
 * @param[in]     m     The number of rows of the matrix B. `m>=0`.
 * @param[in]     n     The number of columns of the matrix B, and the order of the
 *                      triangular matrix A. `n>=0`.
 * @param[in]     l     The number of rows of the upper trapezoidal part of B.
 *                      `min(m,n)>=l>=0`. See Further Details.
 * @param[in]     nb    The block size to be used in the blocked QR. `n>=nb>=1`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the upper triangular n-by-n matrix A.
 *                      On exit, the elements on and above the diagonal of the array
 *                      contain the upper triangular matrix R.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in,out] B     Array of dimension (`ldb`, `n`).
 *                      On entry, the pentagonal m-by-n matrix B. The first m-l rows
 *                      are rectangular, and the last l rows are upper trapezoidal.
 *                      On exit, B contains the pentagonal matrix V. See Further Details.
 * @param[in]     ldb   The leading dimension of the array `B`. `ldb>=max(1,m)`.
 * @param[out]    T     Array of dimension (`ldt`, `n`).
 *                      The upper triangular block reflectors stored in compact form
 *                      as a sequence of upper triangular blocks. See Further Details.
 * @param[in]     ldt   The leading dimension of the array `T`. `ldt>=nb`.
 * @param[out]    work  Array of dimension (`nb*n`).
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The input matrix C is a (n+m)-by-n matrix
 *
 * .. code-block:: text
 *
 *     C = [ A ]
 *         [ B ]
 *
 * where A is an upper triangular n-by-n matrix, and B is m-by-n pentagonal
 * matrix consisting of a (m-l)-by-n rectangular matrix B1 on top of a l-by-n
 * upper trapezoidal matrix B2:
 *
 * .. code-block:: text
 *
 *     B = [ B1 ]  <- (M-L)-by-N rectangular
 *         [ B2 ]  <-     L-by-N upper trapezoidal.
 *
 * The upper trapezoidal matrix B2 consists of the first l rows of a
 * n-by-n upper triangular matrix, where 0 <= l <= min(m,n). If l=0,
 * B is rectangular m-by-n; if m=l=n, B is upper triangular.
 *
 * The matrix W stores the elementary reflectors H(i) in column i
 * below the diagonal (of A) in the (n+m)-by-n input matrix C
 *
 * .. code-block:: text
 *
 *     C = [ A ]  <- upper triangular N-by-N
 *         [ B ]  <- M-by-N pentagonal
 *
 * so that W can be represented as
 *
 * .. code-block:: text
 *
 *     W = [ I ]  <- identity, N-by-N
 *         [ V ]  <- M-by-N, same form as B.
 *
 * Thus, all of information needed for W is contained on exit in B, which
 * we call V above. Note that V has the same form as B; that is,
 *
 * .. code-block:: text
 *
 *     V = [ V1 ] <- (M-L)-by-N rectangular
 *         [ V2 ] <-     L-by-N upper trapezoidal.
 *
 * The columns of V represent the vectors which define the H(i)'s.
 *
 * The number of blocks is B = ceiling(n/nb), where each
 * block is of order nb except for the last block, which is of order
 * ib = n - (B-1)*nb. For each of the B blocks, a upper triangular block
 * reflector factor is computed: T1, T2, ..., TB. The nb-by-nb (and ib-by-ib
 * for the last block) T's are stored in the nb-by-n matrix T as
 *
 * .. code-block:: text
 *
 *     T = [T1 T2 ... TB].
 * @endrst
 */
void ztpqrt(const INT m, const INT n, const INT l, const INT nb,
            c128* restrict A, const INT lda,
            c128* restrict B, const INT ldb,
            c128* restrict T, const INT ldt,
            c128* restrict work, INT* info)
{
    INT i, ib, lb, mb, iinfo;
    INT minmn;

    *info = 0;
    minmn = m < n ? m : n;
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (l < 0 || (l > minmn && minmn >= 0)) {
        *info = -3;
    } else if (nb < 1 || (nb > n && n > 0)) {
        *info = -4;
    } else if (lda < (n > 1 ? n : 1)) {
        *info = -6;
    } else if (ldb < (m > 1 ? m : 1)) {
        *info = -8;
    } else if (ldt < nb) {
        *info = -10;
    }
    if (*info != 0) {
        xerbla("ZTPQRT", -(*info));
        return;
    }

    if (m == 0 || n == 0) return;

    for (i = 0; i < n; i += nb) {
        ib = ((n - i) < nb) ? (n - i) : nb;
        mb = ((m - l + i + ib) < m) ? (m - l + i + ib) : m;
        if (i + 1 >= l) {
            lb = 0;
        } else {
            lb = mb - m + l - i;
        }

        ztpqrt2(mb, ib, lb, &A[i + i * lda], lda, &B[i * ldb], ldb,
                &T[i * ldt], ldt, &iinfo);

        if (i + ib < n) {
            ztprfb("L", "C", "F", "C", mb, n - i - ib, ib, lb,
                   &B[i * ldb], ldb, &T[i * ldt], ldt,
                   &A[i + (i + ib) * lda], lda, &B[(i + ib) * ldb], ldb,
                   work, ib);
        }
    }
}
