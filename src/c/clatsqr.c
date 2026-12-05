/**
 * @file clatsqr.c
 * @brief CLATSQR computes a blocked Tall-Skinny QR factorization of
 *        a complex M-by-N matrix A for M >= N.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>

/**
 * CLATSQR computes a blocked Tall-Skinny QR factorization of
 * a complex `m`-by-`n` matrix A for `m>=n`:
 * @rst
 * .. code-block:: text
 *
 *     A = Q * ( R ),
 *             ( 0 )
 * @endrst
 * where:
 *
 * Q is a `m`-by-`m` orthogonal matrix, stored on exit in an implicit
 * form in the elements below the diagonal of the array `A` and in
 * the elements of the array `T`;
 *
 * R is an upper-triangular `n`-by-`n` matrix, stored on exit in
 * the elements on and above the diagonal of the array `A`.
 *
 * 0 is a `(m-n)`-by-`n` zero matrix, and is not stored.
 *
 * @param[in]     m      The number of rows of the matrix A.  `m>=0`.
 * @param[in]     n      The number of columns of the matrix A. `m>=n>=0`.
 * @param[in]     mb     The row block size to be used in the blocked QR.
 *                       `mb>0`.
 * @param[in]     nb     The column block size to be used in the blocked QR.
 *                       `n>=nb>=1`.
 * @param[in,out] A      Array of dimension `(lda,n)`.
 *                       On entry, the `m`-by-`n` matrix A.
 *                       On exit, the elements on and above the diagonal
 *                       of the array contain the `n`-by-`n` upper triangular matrix R;
 *                       the elements below the diagonal represent Q by the columns
 *                       of blocked V (see Further Details).
 * @param[in]     lda    The leading dimension of the array A.  `lda>=max(1,m)`.
 * @param[out]    T      Array of
 *                       dimension `(ldt,n*Number_of_row_blocks)`
 *                       where `Number_of_row_blocks=CEIL((m-n)/(mb-n))`.
 *                       The blocked upper triangular block reflectors stored in compact form
 *                       as a sequence of upper triangular blocks.
 *                       See Further Details below.
 * @param[in]     ldt    The leading dimension of the array T.  `ldt>=nb`.
 * @param[out]    work   Workspace array of dimension `max(1,lwork)`.
 *                       On exit, if `info=0`, `work[0]` returns the minimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       `lwork>=1`, if `min(m,n)=0`, and `lwork>=nb*n`, otherwise.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the minimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * Tall-Skinny QR (TSQR) performs QR by a sequence of orthogonal transformations,
 * representing Q as a product of other orthogonal matrices
 *
 * .. code-block:: text
 *
 *     Q = Q(0) * Q(1) * . . . * Q(k-1)
 *
 * where each Q(i) zeros out subdiagonal entries of a block of mb rows of A:
 *
 * .. code-block:: text
 *
 *     Q(0) zeros out the subdiagonal entries of rows 0:mb-1 of A
 *     Q(1) zeros out the bottom mb-n rows of rows [0:n-1, mb:2*mb-n-1] of A
 *     Q(2) zeros out the bottom mb-n rows of rows [0:n-1, 2*mb-n:3*mb-2*n-1] of A
 *     . . .
 *
 * Q(0) is computed by GEQRT, which represents Q(0) by Householder vectors
 * stored under the diagonal of rows 0:mb-1 of A, and by upper triangular
 * block reflectors, stored in array T[0:ldt-1, 0:n-1].
 * For more information see Further Details in GEQRT.
 *
 * Q(i) for i>0 is computed by TPQRT, which represents Q(i) by Householder vectors
 * stored in rows [i*(mb-n)+n : (i+1)*(mb-n)+n-1] of A, and by upper triangular
 * block reflectors, stored in array T[0:ldt-1, i*n:(i+1)*n-1].
 * The last Q(k-1) may use fewer rows.
 * For more information see Further Details in TPQRT.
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
void clatsqr(const INT m, const INT n, const INT mb, const INT nb,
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
        lwmin = n * nb;
    }

    if (m < 0) {
        *info = -1;
    } else if (n < 0 || m < n) {
        *info = -2;
    } else if (mb < 1) {
        *info = -3;
    } else if (nb < 1 || (nb > n && n > 0)) {
        *info = -4;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -6;
    } else if (ldt < nb) {
        *info = -8;
    } else if (lwork < lwmin && !lquery) {
        *info = -10;
    }

    if (*info == 0) {
        work[0] = (c64)sroundup_lwork(lwmin);
    }

    if (*info != 0) {
        xerbla("CLATSQR", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (minmn == 0) {
        return;
    }

    /* The QR Decomposition */
    if ((mb <= n) || (mb >= m)) {
        cgeqrt(m, n, nb, A, lda, T, ldt, work, info);
        return;
    }

    kk = (m - n) % (mb - n);
    ii = m - kk;

    /* Compute the QR factorization of the first block A(0:mb-1, 0:n-1) */
    cgeqrt(mb, n, nb, &A[0], lda, T, ldt, work, info);

    ctr = 1;
    for (i = mb; i <= ii - mb + n; i += (mb - n)) {
        /* Compute the QR factorization of the current block A(i:i+mb-n-1, 0:n-1) */
        ctpqrt(mb - n, n, 0, nb, &A[0], lda, &A[i], lda,
               &T[0 + ctr * n * ldt], ldt, work, info);
        ctr = ctr + 1;
    }

    /* Compute the QR factorization of the last block A(ii:m-1, 0:n-1) */
    if (ii < m) {
        ctpqrt(kk, n, 0, nb, &A[0], lda, &A[ii], lda,
               &T[0 + ctr * n * ldt], ldt, work, info);
    }

    work[0] = (c64)sroundup_lwork(lwmin);
}
