/**
 * @file sgemqr.c
 * @brief SGEMQR overwrites matrix C with Q*C, Q^T*C, C*Q, or C*Q^T
 *        where Q is defined by a QR factorization from SGEQR.
 */

#include "semicolon_lapack_single.h"

/**
 * SGEMQR overwrites the general real M-by-N matrix C with
 * @rst
 * .. code-block:: text
 *
 *                          side = 'L'     side = 'R'
 *          trans = 'N':      Q * C          C * Q
 *          trans = 'T':      Q**T * C       C * Q**T
 * @endrst
 * where Q is a real orthogonal matrix defined as the product
 * of blocked elementary reflectors computed by tall skinny
 * QR factorization (SGEQR)
 *
 * @param[in]     side
 *                      - `'L'`: apply Q or `Q**T` from the Left;
 *                      - `'R'`: apply Q or `Q**T` from the Right.
 * @param[in]     trans
 *                      - `'N'`: No transpose, apply Q;
 *                      - `'T'`: Transpose, apply `Q**T`.
 * @param[in]     m     The number of rows of the matrix C. `m>=0`.
 * @param[in]     n     The number of columns of the matrix C. `n>=0`.
 * @param[in]     k     The number of elementary reflectors whose product defines
 *                      the matrix Q.
 *                      If `side='L'`, `m>=k>=0`;
 *                      if `side='R'`, `n>=k>=0`.
 * @param[in]     A     Array of dimension (`lda`, `k`).
 *                      Part of the data structure to represent Q as returned by SGEQR.
 * @param[in]     lda   The leading dimension of the array `A`.
 *                      If `side='L'`, `lda>=max(1,m)`;
 *                      if `side='R'`, `lda>=max(1,n)`.
 * @param[in]     T     Array of dimension (`max(5,tsize)`).
 *                      Part of the data structure to represent Q as returned by SGEQR.
 * @param[in]     tsize The dimension of the array `T`. `tsize>=5`.
 * @param[in,out] C     Array of dimension (`ldc`, `n`).
 *                      On entry, the M-by-N matrix C.
 *                      On exit, C is overwritten by `Q*C` or `Q**T*C` or `C*Q**T` or `C*Q`.
 * @param[in]     ldc   The leading dimension of the array `C`. `ldc>=max(1,m)`.
 * @param[out]    work  Workspace array of dimension (`max(1,lwork)`).
 *                      On exit, if `info=0`, `work[0]` returns the minimal `lwork`.
 * @param[in]     lwork The dimension of the array `work`.
 *                      If `min(m,n,k)=0`, `lwork>=1`.
 *                      If `side='L'`, `lwork>=max(1,n*NB)`.
 *                      If `side='R'`, `lwork>=max(1,m*NB)`.
 *                      NB = `(INT)T[2]` is the block size stored in `T` by SGEQR.
 *                      If `lwork=-1`, then a workspace query is assumed. The routine
 *                      only calculates the size of the `work` array, returns this
 *                      value as `work[0]`, and no error message related to `work`
 *                      is issued by XERBLA.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * These details are particular for this LAPACK implementation. Users should not
 * take them for granted. These details may change in the future, and are not
 * likely true for another LAPACK implementation. These details are relevant if one
 * wants to try to understand the code. They are not part of the interface.
 *
 * In this version,
 *
 * .. code-block:: text
 *
 *     T[1]: row block size (MB)
 *     T[2]: column block size (NB)
 *     T[5:tsize-1]: data structure needed for Q, computed by
 *                   SLATSQR or SGEQRT
 *
 * Depending on the matrix dimensions M and N, and row and column
 * block sizes MB and NB returned by ILAENV, SGEQR will use either
 * SLATSQR (if the matrix is tall-and-skinny) or SGEQRT to compute
 * the QR factorization.
 * This version of SGEMQR will use either SLAMTSQR or SGEMQRT to
 * multiply matrix Q by another matrix.
 * Further Details in SLAMTSQR or SGEMQRT.
 * @endrst
 */
void sgemqr(const char* side, const char* trans,
            const INT m, const INT n, const INT k,
            const f32* restrict A, const INT lda,
            const f32* restrict T, const INT tsize,
            f32* restrict C, const INT ldc,
            f32* restrict work, const INT lwork,
            INT* info)
{
    INT left, right, tran, notran, lquery;
    INT mb, nb, lw, mn, minmnk, lwmin;

    /* Test the input arguments */
    lquery = (lwork == -1);
    notran = (trans[0] == 'N' || trans[0] == 'n');
    tran   = (trans[0] == 'T' || trans[0] == 't');
    left   = (side[0] == 'L' || side[0] == 'l');
    right  = (side[0] == 'R' || side[0] == 'r');

    mb = (INT)T[1];
    nb = (INT)T[2];

    if (left) {
        lw = n * nb;
        mn = m;
    } else {
        lw = m * nb;
        mn = n;
    }

    minmnk = m < n ? m : n;
    minmnk = minmnk < k ? minmnk : k;
    if (minmnk == 0) {
        lwmin = 1;
    } else {
        lwmin = lw > 1 ? lw : 1;
    }

    *info = 0;
    if (!left && !right) {
        *info = -1;
    } else if (!tran && !notran) {
        *info = -2;
    } else if (m < 0) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (k < 0 || k > mn) {
        *info = -5;
    } else if (lda < (mn > 1 ? mn : 1)) {
        *info = -7;
    } else if (tsize < 5) {
        *info = -9;
    } else if (ldc < (m > 1 ? m : 1)) {
        *info = -11;
    } else if (lwork < lwmin && !lquery) {
        *info = -13;
    }

    if (*info == 0) {
        work[0] = sroundup_lwork(lwmin);
    }

    if (*info != 0) {
        xerbla("SGEMQR", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (minmnk == 0) {
        return;
    }

    if ((left && m <= k) || (right && n <= k)
        || (mb <= k) || (mb >= (m > n ? (m > k ? m : k) : (n > k ? n : k)))) {
        sgemqrt(side, trans, m, n, k, nb,
                A, lda, &T[5], nb, C, ldc, work, info);
    } else {
        slamtsqr(side, trans, m, n, k, mb, nb,
                 A, lda, &T[5], nb, C, ldc, work, lwork, info);
    }

    work[0] = sroundup_lwork(lwmin);
}
