/**
 * @file clamswlq.c
 * @brief CLAMSWLQ overwrites the general complex M-by-N matrix C with
 *        Q*C, Q^H*C, C*Q, or C*Q^H using the Short-Wide LQ factorization.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>

/**
 * CLAMSWLQ overwrites the general complex M-by-N matrix C with
 * @rst
 * .. code-block:: text
 *
 *                     side = 'L'     side = 'R'
 *     trans = 'N':      Q * C          C * Q
 *     trans = 'C':      Q**H * C       C * Q**H
 * @endrst
 * where Q is a complex unitary matrix defined as the product of blocked
 * elementary reflectors computed by short wide LQ
 * factorization (CLASWLQ)
 *
 * @param[in]     side
 *                      - `'L'`: apply Q or `Q**H` from the Left;
 *                      - `'R'`: apply Q or `Q**H` from the Right.
 * @param[in]     trans
 *                      - `'N'`: No transpose, apply Q;
 *                      - `'C'`: Conjugate Transpose, apply `Q**H`.
 * @param[in]     m     The number of rows of the matrix C. `m>=0`.
 * @param[in]     n     The number of columns of the matrix C. `n>=0`.
 * @param[in]     k     The number of elementary reflectors whose product defines
 *                      the matrix Q.
 *                      `m>=k>=0`.
 * @param[in]     mb    The row block size to be used in the blocked LQ.
 *                      `k>=mb>=1`.
 * @param[in]     nb    The column block size to be used in the blocked LQ.
 *                      `nb>m`.
 * @param[in]     A     Array of dimension
 *                      (`lda`, `m`) if `side='L'`,
 *                      (`lda`, `n`) if `side='R'`.
 *                      Row i must contain the vector which defines the blocked
 *                      elementary reflector H(i), for i = 0,1,...,k-1, as returned by
 *                      CLASWLQ in the first k rows of its array argument `A`.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,k)`.
 * @param[in]     T     Array of dimension
 *                      (`ldt`, `k*Number of blocks(CEIL((n-k)/(nb-k)))`).
 *                      The blocked upper triangular block reflectors stored in compact
 *                      form as a sequence of upper triangular blocks. See below
 *                      for further details.
 * @param[in]     ldt   The leading dimension of the array `T`. `ldt>=mb`.
 * @param[in,out] C     Array of dimension (`ldc`, `n`).
 *                      On entry, the M-by-N matrix C.
 *                      On exit, C is overwritten by `Q*C` or `Q**H*C` or `C*Q**H` or `C*Q`.
 * @param[in]     ldc   The leading dimension of the array `C`. `ldc>=max(1,m)`.
 * @param[out]    work  Workspace array of dimension (`max(1,lwork)`).
 *                      On exit, if `info=0`, `work[0]` returns the minimal `lwork`.
 * @param[in]     lwork The dimension of the array `work`.
 *                      If `min(m,n,k)=0`, `lwork>=1`.
 *                      If `side='L'`, `lwork>=max(1,n*mb)`.
 *                      If `side='R'`, `lwork>=max(1,m*mb)`.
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
 * Short-Wide LQ (SWLQ) performs LQ by a sequence of unitary transformations,
 * representing Q as a product of other unitary matrices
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
void clamswlq(const char* side, const char* trans,
              const INT m, const INT n, const INT k,
              const INT mb, const INT nb,
              const c64* restrict A, const INT lda,
              const c64* restrict T, const INT ldt,
              c64* restrict C, const INT ldc,
              c64* restrict work, const INT lwork,
              INT* info)
{
    INT left, right, tran, notran, lquery;
    INT i, ii, kk, ctr, lw, minmnk, lwmin;

    lquery = (lwork == -1);
    notran = (trans[0] == 'N' || trans[0] == 'n');
    tran   = (trans[0] == 'C' || trans[0] == 'c');
    left   = (side[0] == 'L' || side[0] == 'l');
    right  = (side[0] == 'R' || side[0] == 'r');

    if (left) {
        lw = n * mb;
    } else {
        lw = m * mb;
    }

    minmnk = m < n ? m : n;
    minmnk = minmnk < k ? minmnk : k;
    if (minmnk == 0) {
        lwmin = 1;
    } else {
        lwmin = lw > 1 ? lw : 1;
    }

    /* Test the input arguments */
    *info = 0;
    if (!left && !right) {
        *info = -1;
    } else if (!tran && !notran) {
        *info = -2;
    } else if (k < 0) {
        *info = -5;
    } else if (m < k) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (k < mb || mb < 1) {
        *info = -6;
    } else if (lda < (k > 1 ? k : 1)) {
        *info = -9;
    } else if (ldt < (mb > 1 ? mb : 1)) {
        *info = -11;
    } else if (ldc < (m > 1 ? m : 1)) {
        *info = -13;
    } else if (lwork < lwmin && !lquery) {
        *info = -15;
    }

    if (*info == 0) {
        work[0] = (c64)sroundup_lwork(lwmin);
    }
    if (*info != 0) {
        xerbla("CLAMSWLQ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (minmnk == 0) {
        return;
    }

    if ((nb <= k) || (nb >= (m > n ? (m > k ? m : k) : (n > k ? n : k)))) {
        cgemlqt(side, trans, m, n, k, mb, A, lda, T, ldt, C, ldc, work, info);
        return;
    }

    if (left && tran) {
        kk = (m - k) % (nb - k);
        ctr = (m - k) / (nb - k);
        if (kk > 0) {
            ii = m - kk;
            ctpmlqt("L", "C", kk, n, k, 0, mb,
                    &A[0 + ii * lda], lda,
                    &T[0 + ctr * k * ldt], ldt,
                    &C[0 + 0 * ldc], ldc,
                    &C[ii + 0 * ldc], ldc, work, info);
        } else {
            ii = m;
        }

        for (i = ii - (nb - k); i >= nb; i -= (nb - k)) {
            ctr = ctr - 1;
            ctpmlqt("L", "C", nb - k, n, k, 0, mb,
                    &A[0 + i * lda], lda,
                    &T[0 + ctr * k * ldt], ldt,
                    &C[0 + 0 * ldc], ldc,
                    &C[i + 0 * ldc], ldc, work, info);
        }

        cgemlqt("L", "C", nb, n, k, mb, &A[0 + 0 * lda], lda, T, ldt,
                &C[0 + 0 * ldc], ldc, work, info);

    } else if (left && notran) {
        kk = (m - k) % (nb - k);
        ii = m - kk;
        ctr = 1;

        cgemlqt("L", "N", nb, n, k, mb, &A[0 + 0 * lda], lda, T, ldt,
                &C[0 + 0 * ldc], ldc, work, info);

        for (i = nb; i <= ii - nb + k; i += (nb - k)) {
            ctpmlqt("L", "N", nb - k, n, k, 0, mb,
                    &A[0 + i * lda], lda,
                    &T[0 + ctr * k * ldt], ldt,
                    &C[0 + 0 * ldc], ldc,
                    &C[i + 0 * ldc], ldc, work, info);
            ctr = ctr + 1;
        }

        if (ii < m) {
            ctpmlqt("L", "N", kk, n, k, 0, mb,
                    &A[0 + ii * lda], lda,
                    &T[0 + ctr * k * ldt], ldt,
                    &C[0 + 0 * ldc], ldc,
                    &C[ii + 0 * ldc], ldc, work, info);
        }

    } else if (right && notran) {
        kk = (n - k) % (nb - k);
        ctr = (n - k) / (nb - k);
        if (kk > 0) {
            ii = n - kk;
            ctpmlqt("R", "N", m, kk, k, 0, mb,
                    &A[0 + ii * lda], lda,
                    &T[0 + ctr * k * ldt], ldt,
                    &C[0 + 0 * ldc], ldc,
                    &C[0 + ii * ldc], ldc, work, info);
        } else {
            ii = n;
        }

        for (i = ii - (nb - k); i >= nb; i -= (nb - k)) {
            ctr = ctr - 1;
            ctpmlqt("R", "N", m, nb - k, k, 0, mb,
                    &A[0 + i * lda], lda,
                    &T[0 + ctr * k * ldt], ldt,
                    &C[0 + 0 * ldc], ldc,
                    &C[0 + i * ldc], ldc, work, info);
        }

        cgemlqt("R", "N", m, nb, k, mb, &A[0 + 0 * lda], lda, T, ldt,
                &C[0 + 0 * ldc], ldc, work, info);

    } else if (right && tran) {
        kk = (n - k) % (nb - k);
        ctr = 1;
        ii = n - kk;

        cgemlqt("R", "C", m, nb, k, mb, &A[0 + 0 * lda], lda, T, ldt,
                &C[0 + 0 * ldc], ldc, work, info);

        for (i = nb; i <= ii - nb + k; i += (nb - k)) {
            ctpmlqt("R", "C", m, nb - k, k, 0, mb,
                    &A[0 + i * lda], lda,
                    &T[0 + ctr * k * ldt], ldt,
                    &C[0 + 0 * ldc], ldc,
                    &C[0 + i * ldc], ldc, work, info);
            ctr = ctr + 1;
        }

        if (ii < n) {
            ctpmlqt("R", "C", m, kk, k, 0, mb,
                    &A[0 + ii * lda], lda,
                    &T[0 + ctr * k * ldt], ldt,
                    &C[0 + 0 * ldc], ldc,
                    &C[0 + ii * ldc], ldc, work, info);
        }
    }

    work[0] = (c64)sroundup_lwork(lwmin);
}
