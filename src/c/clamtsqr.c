/**
 * @file clamtsqr.c
 * @brief CLAMTSQR overwrites the general complex M-by-N matrix C with
 *        Q*C, Q^H*C, C*Q, or C*Q^H using the blocked reflectors from CLATSQR.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>

/**
 * CLAMTSQR overwrites the general complex `m`-by-`n` matrix C with
 * @rst
 * .. code-block:: text
 *
 *                     SIDE = 'L'     SIDE = 'R'
 *     TRANS = 'N':      Q * C          C * Q
 *     TRANS = 'C':      Q**H * C       C * Q**H
 * @endrst
 * where Q is a complex unitary matrix defined as the product
 * of blocked elementary reflectors computed by tall skinny
 * QR factorization (CLATSQR)
 *
 * @param[in]     side
 *                       - `'L'`: apply Q or `Q**H` from the Left;
 *                       - `'R'`: apply Q or `Q**H` from the Right.
 * @param[in]     trans
 *                       - `'N'`: No transpose, apply Q;
 *                       - `'C'`: Conjugate Transpose, apply `Q**H`.
 * @param[in]     m      The number of rows of the matrix C.  `m>=0`.
 * @param[in]     n      The number of columns of the matrix C. `n>=0`.
 * @param[in]     k      The number of elementary reflectors whose product defines
 *                       the matrix Q. `m>=k>=0`;
 * @param[in]     mb     The block size to be used in the blocked QR.
 *                       `mb>n`. (must be the same as CLATSQR)
 * @param[in]     nb     The column block size to be used in the blocked QR.
 *                       `k>=nb>=1`.
 * @param[in]     A      Array of dimension `(lda,k)`.
 *                       The i-th column must contain the vector which defines the
 *                       blocked elementary reflector H(i), for i = 0,1,...,k-1, as
 *                       returned by CLATSQR in the first k columns of
 *                       its array argument `A`.
 * @param[in]     lda    The leading dimension of the array A.
 *                       If `side='L'`, `lda>=max(1,m)`;
 *                       if `side='R'`, `lda>=max(1,n)`.
 * @param[in]     T      Array of dimension
 *                       `(ldt, k*Number of blocks(CEIL((m-k)/(mb-k))))`.
 *                       The blocked upper triangular block reflectors stored in compact form
 *                       as a sequence of upper triangular blocks.  See below
 *                       for further details.
 * @param[in]     ldt    The leading dimension of the array T.  `ldt>=nb`.
 * @param[in,out] C      Array of dimension `(ldc,n)`.
 *                       On entry, the `m`-by-`n` matrix C.
 *                       On exit, C is overwritten by `Q*C` or `Q**H*C` or `C*Q**H` or `C*Q`.
 * @param[in]     ldc    The leading dimension of the array C. `ldc>=max(1,m)`.
 * @param[out]    work   Workspace array of dimension `max(1,lwork)`.
 *                       On exit, if `info=0`, `work[0]` returns the minimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `min(m,n,k)=0`, `lwork>=1`.
 *                       If `side='L'`, `lwork>=max(1,n*nb)`.
 *                       If `side='R'`, `lwork>=max(1,m*nb)`.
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
 * Tall-Skinny QR (TSQR) performs QR by a sequence of unitary transformations,
 * representing Q as a product of other unitary matrices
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
void clamtsqr(const char* side, const char* trans,
              const INT m, const INT n, const INT k, const INT mb, const INT nb,
              const c64* restrict A, const INT lda,
              const c64* restrict T, const INT ldt,
              c64* restrict C, const INT ldc,
              c64* restrict work, const INT lwork,
              INT* info)
{
    INT left, right, tran, notran, lquery;
    INT i, ii, kk, lw, ctr, q, minmnk, lwmin;

    *info = 0;
    lquery = (lwork == -1);
    notran = (trans[0] == 'N' || trans[0] == 'n');
    tran   = (trans[0] == 'C' || trans[0] == 'c');
    left   = (side[0] == 'L' || side[0] == 'l');
    right  = (side[0] == 'R' || side[0] == 'r');

    if (left) {
        lw = n * nb;
        q = m;
    } else {
        lw = m * nb;
        q = n;
    }

    minmnk = m < n ? m : n;
    minmnk = minmnk < k ? minmnk : k;

    if (minmnk == 0) {
        lwmin = 1;
    } else {
        lwmin = lw > 1 ? lw : 1;
    }

    if (!left && !right) {
        *info = -1;
    } else if (!tran && !notran) {
        *info = -2;
    } else if (m < k) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (k < 0) {
        *info = -5;
    } else if (k < nb || nb < 1) {
        *info = -7;
    } else if (lda < (q > 1 ? q : 1)) {
        *info = -9;
    } else if (ldt < (nb > 1 ? nb : 1)) {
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
        xerbla("CLAMTSQR", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (minmnk == 0) {
        return;
    }

    /* Determine the block size if it is tall skinny or short and wide */
    {
        INT maxmnk = m > n ? m : n;
        maxmnk = maxmnk > k ? maxmnk : k;
        if ((mb <= k) || (mb >= maxmnk)) {
            cgemqrt(side, trans, m, n, k, nb, A, lda, T, ldt, C, ldc, work, info);
            return;
        }
    }

    if (left && notran) {
        /*
         * Multiply Q to the last block of C
         */
        kk = (m - k) % (mb - k);
        ctr = (m - k) / (mb - k);
        if (kk > 0) {
            ii = m - kk;
            ctpmqrt("L", "N", kk, n, k, 0, nb, &A[ii], lda,
                    &T[0 + ctr * k * ldt], ldt, &C[0], ldc,
                    &C[ii], ldc, work, info);
        } else {
            ii = m;
        }

        for (i = ii - (mb - k); i >= mb; i -= (mb - k)) {
            /*
             * Multiply Q to the current block of C (i:i+mb-k-1, 0:n-1)
             */
            ctr = ctr - 1;
            ctpmqrt("L", "N", mb - k, n, k, 0, nb, &A[i], lda,
                    &T[0 + ctr * k * ldt], ldt, &C[0], ldc,
                    &C[i], ldc, work, info);
        }

        /*
         * Multiply Q to the first block of C (0:mb-1, 0:n-1)
         */
        cgemqrt("L", "N", mb, n, k, nb, &A[0], lda, T, ldt, &C[0], ldc, work, info);

    } else if (left && tran) {
        /*
         * Multiply Q to the first block of C
         */
        kk = (m - k) % (mb - k);
        ii = m - kk;
        ctr = 1;
        cgemqrt("L", "C", mb, n, k, nb, &A[0], lda, T, ldt, &C[0], ldc, work, info);

        for (i = mb; i <= ii - mb + k; i += (mb - k)) {
            /*
             * Multiply Q to the current block of C (i:i+mb-k-1, 0:n-1)
             */
            ctpmqrt("L", "C", mb - k, n, k, 0, nb, &A[i], lda,
                    &T[0 + ctr * k * ldt], ldt, &C[0], ldc,
                    &C[i], ldc, work, info);
            ctr = ctr + 1;
        }

        if (ii < m) {
            /*
             * Multiply Q to the last block of C
             */
            ctpmqrt("L", "C", kk, n, k, 0, nb, &A[ii], lda,
                    &T[0 + ctr * k * ldt], ldt, &C[0], ldc,
                    &C[ii], ldc, work, info);
        }

    } else if (right && tran) {
        /*
         * Multiply Q to the last block of C
         */
        kk = (n - k) % (mb - k);
        ctr = (n - k) / (mb - k);
        if (kk > 0) {
            ii = n - kk;
            ctpmqrt("R", "C", m, kk, k, 0, nb, &A[ii], lda,
                    &T[0 + ctr * k * ldt], ldt, &C[0], ldc,
                    &C[0 + ii * ldc], ldc, work, info);
        } else {
            ii = n;
        }

        for (i = ii - (mb - k); i >= mb; i -= (mb - k)) {
            /*
             * Multiply Q to the current block of C (0:m-1, i:i+mb-k-1)
             */
            ctr = ctr - 1;
            ctpmqrt("R", "C", m, mb - k, k, 0, nb, &A[i], lda,
                    &T[0 + ctr * k * ldt], ldt, &C[0], ldc,
                    &C[0 + i * ldc], ldc, work, info);
        }

        /*
         * Multiply Q to the first block of C (0:m-1, 0:mb-1)
         */
        cgemqrt("R", "C", m, mb, k, nb, &A[0], lda, T, ldt, &C[0], ldc, work, info);

    } else if (right && notran) {
        /*
         * Multiply Q to the first block of C
         */
        kk = (n - k) % (mb - k);
        ii = n - kk;
        ctr = 1;
        cgemqrt("R", "N", m, mb, k, nb, &A[0], lda, T, ldt, &C[0], ldc, work, info);

        for (i = mb; i <= ii - mb + k; i += (mb - k)) {
            /*
             * Multiply Q to the current block of C (0:m-1, i:i+mb-k-1)
             */
            ctpmqrt("R", "N", m, mb - k, k, 0, nb, &A[i], lda,
                    &T[0 + ctr * k * ldt], ldt, &C[0], ldc,
                    &C[0 + i * ldc], ldc, work, info);
            ctr = ctr + 1;
        }

        if (ii < n) {
            /*
             * Multiply Q to the last block of C
             */
            ctpmqrt("R", "N", m, kk, k, 0, nb, &A[ii], lda,
                    &T[0 + ctr * k * ldt], ldt, &C[0], ldc,
                    &C[0 + ii * ldc], ldc, work, info);
        }
    }

    work[0] = (c64)sroundup_lwork(lwmin);
}
