/**
 * @file sormbr.c
 * @brief SORMBR applies the orthogonal matrix Q or P**T determined by SGEBRD.
 */

#include "semicolon_lapack_single.h"
#include "lapack_tuning.h"

/**
 * If `vect='Q'`, SORMBR overwrites the general real M-by-N matrix C
 * with
 * @rst
 * .. code-block:: text
 *
 *                     side = 'L'     side = 'R'
 *     trans = 'N':      Q * C          C * Q
 *     trans = 'T':      Q**T * C       C * Q**T
 * @endrst
 *
 * If `vect='P'`, SORMBR overwrites the general real M-by-N matrix C
 * with
 * @rst
 * .. code-block:: text
 *
 *                     side = 'L'     side = 'R'
 *     trans = 'N':      P * C          C * P
 *     trans = 'T':      P**T * C       C * P**T
 * @endrst
 *
 * Here Q and `P**T` are the orthogonal matrices determined by SGEBRD when
 * reducing a real matrix A to bidiagonal form: `A = Q * B * P**T`. Q and
 * `P**T` are defined as products of elementary reflectors H(i) and G(i)
 * respectively.
 *
 * Let `nq=m` if `side='L'` and `nq=n` if `side='R'`. Thus nq is the
 * order of the orthogonal matrix Q or `P**T` that is applied.
 *
 * If `vect='Q'`, A is assumed to have been an NQ-by-K matrix:
 * - if `nq>=k`, Q = H(0) H(1) . . . H(k-1);
 * - if `nq<k`, Q = H(0) H(1) . . . H(nq-2).
 *
 * If `vect='P'`, A is assumed to have been a K-by-NQ matrix:
 * - if `k<nq`, P = G(0) G(1) . . . G(k-1);
 * - if `k>=nq`, P = G(0) G(1) . . . G(nq-2).
 *
 * @param[in]     vect
 *                      - `'Q'`: apply Q or `Q**T`;
 *                      - `'P'`: apply P or `P**T`.
 * @param[in]     side
 *                      - `'L'`: apply Q, `Q**T`, P or `P**T` from the Left;
 *                      - `'R'`: apply Q, `Q**T`, P or `P**T` from the Right.
 * @param[in]     trans
 *                      - `'N'`: No transpose, apply Q or P;
 *                      - `'T'`: Transpose, apply `Q**T` or `P**T`.
 * @param[in]     m     The number of rows of the matrix C. `m>=0`.
 * @param[in]     n     The number of columns of the matrix C. `n>=0`.
 * @param[in]     k     If `vect='Q'`, the number of columns in the original
 *                      matrix reduced by SGEBRD.
 *                      If `vect='P'`, the number of rows in the original
 *                      matrix reduced by SGEBRD.
 *                      `k>=0`.
 * @param[in]     A     Array of dimension (`lda`, `min(nq,k)`) if `vect='Q'`, or
 *                      (`lda`, `nq`) if `vect='P'`.
 *                      The vectors which define the elementary reflectors H(i) and
 *                      G(i), whose products determine the matrices Q and P, as
 *                      returned by SGEBRD.
 * @param[in]     lda   The leading dimension of the array `A`.
 *                      If `vect='Q'`, `lda>=max(1,nq)`;
 *                      if `vect='P'`, `lda>=max(1,min(nq,k))`.
 * @param[in]     tau   Array of dimension (`min(nq,k)`).
 *                      `tau[i]` must contain the scalar factor of the elementary
 *                      reflector H(i) or G(i) which determines Q or P, as returned
 *                      by SGEBRD in the array argument `tauq` or `taup`.
 * @param[in,out] C     Array of dimension (`ldc`, `n`).
 *                      On entry, the M-by-N matrix C.
 *                      On exit, C is overwritten by `Q*C` or `Q**T*C` or `C*Q**T` or `C*Q`
 *                      or `P*C` or `P**T*C` or `C*P` or `C*P**T`.
 * @param[in]     ldc   The leading dimension of the array `C`. `ldc>=max(1,m)`.
 * @param[out]    work  Array of dimension (`max(1,lwork)`).
 *                      On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork The dimension of the array `work`.
 *                      If `side='L'`, `lwork>=max(1,n)`;
 *                      if `side='R'`, `lwork>=max(1,m)`.
 *                      For optimum performance `lwork>=n*NB` if `side='L'`, and
 *                      `lwork>=m*NB` if `side='R'`, where NB is the optimal
 *                      blocksize.
 *                      If `lwork=-1`, then a workspace query is assumed; the routine
 *                      only calculates the optimal size of the `work` array, returns
 *                      this value as the first entry of the `work` array, and no error
 *                      message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 */
void sormbr(const char* vect, const char* side, const char* trans,
            const INT m, const INT n, const INT k,
            const f32* restrict A, const INT lda,
            const f32* restrict tau,
            f32* restrict C, const INT ldc,
            f32* restrict work, const INT lwork, INT* info)
{
    INT applyq, left, lquery, notran;
    char transt;
    INT i1, i2, iinfo, lwkopt, mi = 0, nb, ni = 0, nq, nw;

    /* Test the input arguments */
    *info = 0;
    applyq = (vect[0] == 'Q' || vect[0] == 'q');
    left = (side[0] == 'L' || side[0] == 'l');
    notran = (trans[0] == 'N' || trans[0] == 'n');
    lquery = (lwork == -1);

    /* NQ is the order of Q or P and NW is the minimum dimension of WORK */
    if (left) {
        nq = m;
        nw = (1 > n) ? 1 : n;
    } else {
        nq = n;
        nw = (1 > m) ? 1 : m;
    }

    if (!applyq && !(vect[0] == 'P' || vect[0] == 'p')) {
        *info = -1;
    } else if (!left && !(side[0] == 'R' || side[0] == 'r')) {
        *info = -2;
    } else if (!notran && !(trans[0] == 'T' || trans[0] == 't')) {
        *info = -3;
    } else if (m < 0) {
        *info = -4;
    } else if (n < 0) {
        *info = -5;
    } else if (k < 0) {
        *info = -6;
    } else if ((applyq && lda < ((1 > nq) ? 1 : nq)) ||
               (!applyq && lda < ((1 > ((nq < k) ? nq : k)) ? 1 : ((nq < k) ? nq : k)))) {
        *info = -8;
    } else if (ldc < ((1 > m) ? 1 : m)) {
        *info = -11;
    } else if (lwork < nw && !lquery) {
        *info = -13;
    }

    if (*info == 0) {
        if (applyq) {
            nb = lapack_get_nb("ORMQR");
        } else {
            nb = lapack_get_nb("ORMLQ");
        }
        if (nb < 1) nb = 1;
        lwkopt = nw * nb;
        work[0] = sroundup_lwork(lwkopt);
    }

    if (*info != 0) {
        xerbla("SORMBR", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    work[0] = 1.0f;
    if (m == 0 || n == 0) {
        return;
    }

    if (applyq) {
        /* Apply Q */
        if (nq >= k) {
            /* Q was determined by a call to SGEBRD with nq >= k */
            sormqr(side, trans, m, n, k, A, lda, tau, C, ldc, work, lwork, &iinfo);
        } else if (nq > 1) {
            /* Q was determined by a call to SGEBRD with nq < k */
            if (left) {
                mi = m - 1;
                ni = n;
                i1 = 1;
                i2 = 0;
            } else {
                mi = m;
                ni = n - 1;
                i1 = 0;
                i2 = 1;
            }
            sormqr(side, trans, mi, ni, nq - 1, &A[1], lda, tau,
                   &C[i1 + i2 * ldc], ldc, work, lwork, &iinfo);
        }
    } else {
        /* Apply P */
        if (notran) {
            transt = 'T';
        } else {
            transt = 'N';
        }
        if (nq > k) {
            /* P was determined by a call to SGEBRD with nq > k */
            sormlq(side, &transt, m, n, k, A, lda, tau, C, ldc, work, lwork, &iinfo);
        } else if (nq > 1) {
            /* P was determined by a call to SGEBRD with nq <= k */
            if (left) {
                mi = m - 1;
                ni = n;
                i1 = 1;
                i2 = 0;
            } else {
                mi = m;
                ni = n - 1;
                i1 = 0;
                i2 = 1;
            }
            sormlq(side, &transt, mi, ni, nq - 1, &A[lda], lda, tau,
                   &C[i1 + i2 * ldc], ldc, work, lwork, &iinfo);
        }
    }
    work[0] = sroundup_lwork(lwkopt);
}
