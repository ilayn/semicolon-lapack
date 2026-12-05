/**
 * @file ztplqt.c
 * @brief ZTPLQT computes a blocked LQ factorization of a complex
 *        "triangular-pentagonal" matrix.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZTPLQT computes a blocked LQ factorization of a complex
 * "triangular-pentagonal" matrix C, which is composed of a
 * triangular block A and pentagonal block B, using the compact
 * WY representation for Q.
 *
 * @param[in]     m     The number of rows of the matrix B, and the order of the
 *                      triangular matrix A. `m>=0`.
 * @param[in]     n     The number of columns of the matrix B. `n>=0`.
 * @param[in]     l     The number of rows of the lower trapezoidal part of B.
 *                      `min(m,n)>=l>=0`. See Further Details.
 * @param[in]     mb    The block size to be used in the blocked LQ. `m>=mb>=1`.
 * @param[in,out] A     Array of dimension (`lda`, `m`).
 *                      On entry, the lower triangular M-by-M matrix A.
 *                      On exit, the elements on and below the diagonal of the array
 *                      contain the lower triangular matrix L.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in,out] B     Array of dimension (`ldb`, `n`).
 *                      On entry, the pentagonal M-by-N matrix B. The first N-L columns
 *                      are rectangular, and the last L columns are lower trapezoidal.
 *                      On exit, B contains the pentagonal matrix V. See Further Details.
 * @param[in]     ldb   The leading dimension of the array `B`. `ldb>=max(1,m)`.
 * @param[out]    T     Array of dimension (`ldt`, `m`).
 *                      The lower triangular block reflectors stored in compact form
 *                      as a sequence of upper triangular blocks. See Further Details.
 * @param[in]     ldt   The leading dimension of the array `T`. `ldt>=mb`.
 * @param[out]    work  Array of dimension (`mb*m`).
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The input matrix C is a M-by-(M+N) matrix
 *
 * .. code-block:: text
 *
 *     C = [ A ] [ B ]
 *
 * where A is an lower triangular M-by-M matrix, and B is M-by-N pentagonal
 * matrix consisting of a M-by-(N-L) rectangular matrix B1 on left of a M-by-L
 * lower trapezoidal matrix B2:
 *
 * .. code-block:: text
 *
 *     [ B ] = [ B1 ] [ B2 ]
 *              [ B1 ]  <- M-by-(N-L) rectangular
 *              [ B2 ]  <-     M-by-L lower trapezoidal.
 *
 * The lower trapezoidal matrix B2 consists of the first L columns of a
 * M-by-M lower triangular matrix, where 0 <= L <= MIN(M,N). If L=0,
 * B is rectangular M-by-N; if M=L=N, B is lower triangular.
 *
 * The matrix W stores the elementary reflectors H(i) in row i
 * above the diagonal (of A) in the M-by-(M+N) input matrix C
 *
 * .. code-block:: text
 *
 *     [ C ] = [ A ] [ B ]
 *            [ A ]  <- lower triangular M-by-M
 *            [ B ]  <- M-by-N pentagonal
 *
 * so that W can be represented as
 *
 * .. code-block:: text
 *
 *     [ W ] = [ I ] [ V ]
 *            [ I ]  <- identity, M-by-M
 *            [ V ]  <- M-by-N, same form as B.
 *
 * Thus, all of information needed for W is contained on exit in B, which
 * we call V above. Note that V has the same form as B; that is,
 *
 * .. code-block:: text
 *
 *     [ V ] = [ V1 ] [ V2 ]
 *            [ V1 ] <- M-by-(N-L) rectangular
 *            [ V2 ] <-     M-by-L lower trapezoidal.
 *
 * The rows of V represent the vectors which define the H(i)'s.
 *
 * The number of blocks is B = ceiling(M/MB), where each
 * block is of order MB except for the last block, which is of order
 * IB = M - (B-1)*MB. For each of the B blocks, a upper triangular block
 * reflector factor is computed: T1, T2, ..., TB. The MB-by-MB (and IB-by-IB
 * for the last block) T's are stored in the MB-by-M matrix T as
 *
 * .. code-block:: text
 *
 *     T = [T1 T2 ... TB].
 * @endrst
 */
void ztplqt(const INT m, const INT n, const INT l, const INT mb,
            c128* restrict A, const INT lda,
            c128* restrict B, const INT ldb,
            c128* restrict T, const INT ldt,
            c128* restrict work, INT* info)
{
    INT i, ib, lb, nb, iinfo;
    INT minmn;

    *info = 0;
    minmn = m < n ? m : n;
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (l < 0 || (l > minmn && minmn >= 0)) {
        *info = -3;
    } else if (mb < 1 || (mb > m && m > 0)) {
        *info = -4;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -6;
    } else if (ldb < (m > 1 ? m : 1)) {
        *info = -8;
    } else if (ldt < mb) {
        *info = -10;
    }
    if (*info != 0) {
        xerbla("ZTPLQT", -(*info));
        return;
    }

    if (m == 0 || n == 0) return;

    for (i = 0; i < m; i += mb) {
        ib = ((m - i) < mb) ? (m - i) : mb;
        nb = ((n - l + i + ib) < n) ? (n - l + i + ib) : n;
        if (i + 1 >= l) {
            lb = 0;
        } else {
            lb = nb - n + l - i;
        }

        ztplqt2(ib, nb, lb, &A[i + i * lda], lda, &B[i], ldb,
                &T[i * ldt], ldt, &iinfo);

        if (i + ib < m) {
            ztprfb("R", "N", "F", "R", m - i - ib, nb, ib, lb,
                   &B[i], ldb, &T[i * ldt], ldt,
                   &A[(i + ib) + i * lda], lda, &B[i + ib], ldb,
                   work, m - i - ib);
        }
    }
}
