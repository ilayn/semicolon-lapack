/**
 * @file claswlq.c
 * @brief CLASWLQ computes a blocked Short-Wide LQ factorization of a
 *        complex M-by-N matrix A for M <= N.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>

/**
 * CLASWLQ computes a blocked Short-Wide LQ factorization of
 * a complex M-by-N matrix A for `m<=n`:
 * @rst
 * .. code-block:: text
 *
 *     A = ( L 0 ) *  Q,
 * @endrst
 * where:
 *
 * Q is a N-by-N orthogonal matrix, stored on exit in an implicit
 * form in the elements above the diagonal of the array `A` and in
 * the elements of the array `T`;
 *
 * L is a lower-triangular M-by-M matrix stored on exit in
 * the elements on and below the diagonal of the array `A`.
 *
 * 0 is a M-by-(N-M) zero matrix, if `m<n`, and is not stored.
 *
 * @param[in]     m     The number of rows of the matrix A. `m>=0`.
 * @param[in]     n     The number of columns of the matrix A. `n>=m>=0`.
 * @param[in]     mb    The row block size to be used in the blocked LQ.
 *                      `m>=mb>=1`.
 * @param[in]     nb    The column block size to be used in the blocked LQ.
 *                      `nb>0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the M-by-N matrix A.
 *                      On exit, the elements on and below the diagonal
 *                      of the array contain the M-by-M lower triangular matrix L;
 *                      the elements above the diagonal represent Q by the rows
 *                      of blocked V (see Further Details).
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    T     Array of dimension (`ldt`, `m*Number_of_row_blocks`),
 *                      where `Number_of_row_blocks=CEIL((n-m)/(nb-m))`.
 *                      The blocked upper triangular block reflectors stored in compact
 *                      form as a sequence of upper triangular blocks.
 *                      See Further Details below.
 * @param[in]     ldt   The leading dimension of the array `T`. `ldt>=mb`.
 * @param[out]    work  Workspace array of dimension (`max(1,lwork)`).
 *                      On exit, if `info=0`, `work[0]` returns the minimal `lwork`.
 * @param[in]     lwork The dimension of the array `work`.
 *                      `lwork>=1`, if `min(m,n)=0`, and `lwork>=mb*m`, otherwise.
 *                      If `lwork=-1`, then a workspace query is assumed; the routine
 *                      only calculates the minimal size of the `work` array, returns
 *                      this value as the first entry of the `work` array, and no error
 *                      message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * Short-Wide LQ (SWLQ) performs LQ by a sequence of orthogonal transformations,
 * representing Q as a product of other orthogonal matrices
 *
 * .. code-block:: text
 *
 *     Q = Q(0) * Q(1) * . . . * Q(k-1)
 *
 * where each Q(i) zeros out upper diagonal entries of a block of NB rows of A:
 *
 * .. code-block:: text
 *
 *     Q(0) zeros out the upper diagonal entries of rows 0:NB-1 of A
 *     Q(1) zeros out the bottom MB-N rows of rows [0:M-1, NB:2*NB-M-1] of A
 *     Q(2) zeros out the bottom MB-N rows of rows [0:M-1, 2*NB-M:3*NB-2*M-1] of A
 *     . . .
 *
 * Q(0) is computed by GELQT, which represents Q(0) by Householder vectors
 * stored under the diagonal of rows 0:MB-1 of A, and by upper triangular
 * block reflectors, stored in array T[0:ldt-1, 0:m-1].
 * For more information see Further Details in GELQT.
 *
 * Q(i) for i>0 is computed by TPLQT, which represents Q(i) by Householder vectors
 * stored in columns [i*(NB-M)+M : (i+1)*(NB-M)+M-1] of A, and by upper triangular
 * block reflectors, stored in array T[0:ldt-1, i*M:(i+1)*M-1].
 * The last Q(k-1) may use fewer rows.
 * For more information see Further Details in TPLQT.
 *
 * For more details of the overall algorithm, see the description of
 * Sequential TSQR in Section 2.2 of [1].
 * @endrst
 *
 * @par References:
 * @rst
 * [1] "Communication-Optimal Parallel and Sequential QR and LU Factorizations,"
 * J. Demmel, L. Grigori, M. Hoemmen, J. Langou,
 * SIAM J. Sci. Comput, vol. 34, no. 1, 2012
 * @endrst
 */
void claswlq(const INT m, const INT n, const INT mb, const INT nb,
             c64* restrict A, const INT lda,
             c64* restrict T, const INT ldt,
             c64* restrict work, const INT lwork,
             INT* info)
{
    INT lquery;
    INT i, ii, kk, ctr, minmn, lwmin;

    *info = 0;

    lquery = (lwork == -1);

    minmn = m < n ? m : n;
    if (minmn == 0) {
        lwmin = 1;
    } else {
        lwmin = m * mb;
    }

    /* TEST THE INPUT ARGUMENTS */
    if (m < 0) {
        *info = -1;
    } else if (n < 0 || n < m) {
        *info = -2;
    } else if (mb < 1 || (mb > m && m > 0)) {
        *info = -3;
    } else if (nb <= 0) {
        *info = -4;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -6;
    } else if (ldt < mb) {
        *info = -8;
    } else if (lwork < lwmin && !lquery) {
        *info = -10;
    }

    if (*info == 0) {
        work[0] = (c64)sroundup_lwork(lwmin);
    }

    if (*info != 0) {
        xerbla("CLASWLQ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (minmn == 0) {
        return;
    }

    /* The LQ Decomposition */
    if ((m >= n) || (nb <= m) || (nb >= n)) {
        cgelqt(m, n, mb, A, lda, T, ldt, work, info);
        return;
    }

    kk = (n - m) % (nb - m);
    ii = n - kk;

    /* Compute the LQ factorization of the first block A(0:m-1, 0:nb-1) */
    cgelqt(m, nb, mb, &A[0 + 0 * lda], lda, T, ldt, work, info);
    ctr = 1;

    for (i = nb; i <= ii - nb + m; i += (nb - m)) {
        /* Compute the LQ factorization of the current block A(0:m-1, i:i+nb-m-1) */
        ctplqt(m, nb - m, 0, mb, &A[0 + 0 * lda], lda, &A[0 + i * lda],
               lda, &T[0 + ctr * m * ldt], ldt, work, info);
        ctr = ctr + 1;
    }

    /* Compute the LQ factorization of the last block A(0:m-1, ii:n-1) */
    if (ii < n) {
        ctplqt(m, kk, 0, mb, &A[0 + 0 * lda], lda, &A[0 + ii * lda],
               lda, &T[0 + ctr * m * ldt], ldt, work, info);
    }

    work[0] = (c64)sroundup_lwork(lwmin);
}
