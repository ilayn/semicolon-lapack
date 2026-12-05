/**
 * @file sgelsy.c
 * @brief SGELSY computes the minimum-norm solution to a real linear least
 *        squares problem using complete orthogonal factorization.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_single.h"

/**
 * SGELSY computes the minimum-norm solution to a real linear least
 * squares problem:
 * @rst
 * .. code-block:: text
 *
 *     minimize || A * X - B ||
 * @endrst
 * using a complete orthogonal factorization of A. A is an `m`-by-`n`
 * matrix which may be rank-deficient.
 *
 * Several right hand side vectors b and solution vectors x can be
 * handled in a single call; they are stored as the columns of the
 * `m`-by-`nrhs` right hand side matrix B and the `n`-by-`nrhs` solution
 * matrix X.
 *
 * The routine first computes a QR factorization with column pivoting:
 * @rst
 * .. code-block:: text
 *
 *     A * P = Q * [ R11 R12 ]
 *                 [  0  R22 ]
 * @endrst
 * with R11 defined as the largest leading submatrix whose estimated
 * condition number is less than `1/rcond`. The order of R11, `rank`,
 * is the effective rank of A.
 *
 * Then, R22 is considered to be negligible, and R12 is annihilated
 * by orthogonal transformations from the right, arriving at the
 * complete orthogonal factorization:
 * @rst
 * .. code-block:: text
 *
 *     A * P = Q * [ T11 0 ] * Z
 *                 [  0  0 ]
 * @endrst
 * The minimum-norm solution is then
 * @rst
 * .. code-block:: text
 *
 *     X = P * Z**T [ inv(T11)*Q1**T*B ]
 *                  [        0         ]
 * @endrst
 * where Q1 consists of the first `rank` columns of Q.
 *
 * This routine is basically identical to the original xGELSX except
 * three differences:
 * - The call to the subroutine xGEQPF has been substituted by the
 *   call to the subroutine xGEQP3. This subroutine is a Blas-3
 *   version of the QR factorization with column pivoting.
 * - Matrix B (the right hand side) is updated with Blas-3.
 * - The permutation of matrix B (the right hand side) is faster and
 *   more simple.
 *
 * @param[in]     m      The number of rows of the matrix `A`. `m>=0`.
 * @param[in]     n      The number of columns of the matrix `A`. `n>=0`.
 * @param[in]     nrhs   The number of right hand sides, i.e., the number of
 *                       columns of matrices B and X. `nrhs>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the `m`-by-`n` matrix `A`.
 *                       On exit, `A` has been overwritten by details of its
 *                       complete orthogonal factorization.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in,out] B      Array of dimension (`ldb`, `nrhs`).
 *                       On entry, the `m`-by-`nrhs` right hand side matrix B.
 *                       On exit, the `n`-by-`nrhs` solution matrix X.
 *                       If `m=0` or `n=0`, `B` is not referenced.
 * @param[in]     ldb    The leading dimension of the array `B`. `ldb>=max(1,m,n)`.
 * @param[in,out] jpvt   Array of dimension (`n`).
 *                       On entry, if `jpvt[i]!=0`, column i of A is permuted
 *                       to the front of `A*P`, otherwise column i is a free column.
 *                       On exit, if `jpvt[i]=k`, then column i of `A*P`
 *                       was column k of A.
 * @param[in]     rcond  `rcond` is used to determine the effective rank of `A`, which
 *                       is defined as the order of the largest leading triangular
 *                       submatrix R11 in the QR factorization with pivoting of `A`,
 *                       whose estimated condition number `< 1/rcond`.
 * @param[out]    rank   The effective rank of `A`, i.e., the order of the submatrix
 *                       R11. This is the same as the order of the submatrix T11
 *                       in the complete orthogonal factorization of `A`.
 *                       If `nrhs=0`, `rank=0` on output.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       The unblocked strategy requires that:
 *                       `lwork>=max(mn+3*n+1, 2*mn+nrhs)`,
 *                       where `mn = min(m,n)`.
 *                       The block algorithm requires that:
 *                       `lwork>=max(mn+2*n+nb*(n+1), 2*mn+nb*nrhs)`,
 *                       where nb is an upper bound on the blocksize returned
 *                       by ILAENV for the routines SGEQP3, STZRZF, STZRQF, SORMQR,
 *                       and SORMRZ.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 */
void sgelsy(const INT m, const INT n, const INT nrhs,
            f32* restrict A, const INT lda,
            f32* restrict B, const INT ldb,
            INT* restrict jpvt, const f32 rcond,
            INT* rank,
            f32* restrict work, const INT lwork,
            INT* info)
{
    const INT IMAX = 1;
    const INT IMIN = 2;

    INT lquery;
    INT iascl, ibscl, ismin, ismax, mn, nb;
    INT lwkmin, lwkopt;
    INT iinfo;
    f32 anrm, bignum, bnrm, smlnum;
    f32 c1, c2, s1, s2, smax, smaxpr, smin, sminpr;

    mn = m < n ? m : n;
    ismin = mn;
    ismax = 2 * mn;

    /* Test the input arguments */
    *info = 0;
    lquery = (lwork == -1);
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (nrhs < 0) {
        *info = -3;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -5;
    } else if (ldb < (m > n ? (m > 1 ? m : 1) : (n > 1 ? n : 1))) {
        *info = -7;
    }

    /* Figure out optimal block size */
    if (*info == 0) {
        if (mn == 0 || nrhs == 0) {
            lwkmin = 1;
            lwkopt = 1;
        } else {
            INT nb1 = lapack_get_nb("GEQRF");
            INT nb2 = lapack_get_tzrzf_nb(0);
            INT nb3 = lapack_get_nb("ORMQR");
            INT nb4 = lapack_get_nb("ORMRZ");
            nb = nb1;
            if (nb2 > nb) nb = nb2;
            if (nb3 > nb) nb = nb3;
            if (nb4 > nb) nb = nb4;

            INT t1 = 2 * mn;
            INT t2 = n + 1;
            INT t3 = mn + nrhs;
            INT tmax = t1;
            if (t2 > tmax) tmax = t2;
            if (t3 > tmax) tmax = t3;
            lwkmin = mn + tmax;

            INT w1 = mn + 2 * n + nb * (n + 1);
            INT w2 = 2 * mn + nb * nrhs;
            lwkopt = lwkmin;
            if (w1 > lwkopt) lwkopt = w1;
            if (w2 > lwkopt) lwkopt = w2;
        }
        work[0] = sroundup_lwork(lwkopt);

        if (lwork < lwkmin && !lquery) {
            *info = -12;
        }
    }

    if (*info != 0) {
        xerbla("SGELSY", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (mn == 0 || nrhs == 0) {
        *rank = 0;
        return;
    }

    /* Get machine parameters */
    smlnum = slamch("S") / slamch("P");
    bignum = 1.0f / smlnum;

    /* Scale A, B if max entries outside range [SMLNUM, BIGNUM] */
    anrm = slange("M", m, n, A, lda, NULL);
    iascl = 0;
    if (anrm > 0.0f && anrm < smlnum) {
        /* Scale matrix norm up to SMLNUM */
        slascl("G", 0, 0, anrm, smlnum, m, n, A, lda, &iinfo);
        iascl = 1;
    } else if (anrm > bignum) {
        /* Scale matrix norm down to BIGNUM */
        slascl("G", 0, 0, anrm, bignum, m, n, A, lda, &iinfo);
        iascl = 2;
    } else if (anrm == 0.0f) {
        /* Matrix all zero. Return zero solution. */
        INT maxmn = m > n ? m : n;
        slaset("F", maxmn, nrhs, 0.0f, 0.0f, B, ldb);
        *rank = 0;
        work[0] = sroundup_lwork(lwkopt);
        return;
    }

    bnrm = slange("M", m, nrhs, B, ldb, NULL);
    ibscl = 0;
    if (bnrm > 0.0f && bnrm < smlnum) {
        /* Scale matrix norm up to SMLNUM */
        slascl("G", 0, 0, bnrm, smlnum, m, nrhs, B, ldb, &iinfo);
        ibscl = 1;
    } else if (bnrm > bignum) {
        /* Scale matrix norm down to BIGNUM */
        slascl("G", 0, 0, bnrm, bignum, m, nrhs, B, ldb, &iinfo);
        ibscl = 2;
    }

    /* Compute QR factorization with column pivoting of A:
     *   A * P = Q * R */
    sgeqp3(m, n, A, lda, jpvt, work, &work[mn], lwork - mn, &iinfo);

    /* Determine RANK using incremental condition estimation */
    work[ismin] = 1.0f;
    work[ismax] = 1.0f;
    smax = fabsf(A[0]);
    smin = smax;

    if (fabsf(A[0]) == 0.0f) {
        *rank = 0;
        INT maxmn = m > n ? m : n;
        slaset("F", maxmn, nrhs, 0.0f, 0.0f, B, ldb);
        work[0] = sroundup_lwork(lwkopt);
        return;
    } else {
        *rank = 1;
    }

    while (*rank < mn) {
        INT i = *rank;
        slaic1(IMIN, *rank, &work[ismin], smin,
               &A[0 + i * lda], A[i + i * lda],
               &sminpr, &s1, &c1);
        slaic1(IMAX, *rank, &work[ismax], smax,
               &A[0 + i * lda], A[i + i * lda],
               &smaxpr, &s2, &c2);

        if (smaxpr * rcond <= sminpr) {
            for (INT ii = 0; ii < *rank; ii++) {
                work[ismin + ii] = s1 * work[ismin + ii];
                work[ismax + ii] = s2 * work[ismax + ii];
            }
            work[ismin + *rank] = c1;
            work[ismax + *rank] = c2;
            smin = sminpr;
            smax = smaxpr;
            (*rank)++;
        } else {
            break;
        }
    }

    /* workspace: 3*MN.
     *
     * Logically partition R = [ R11 R12 ]
     *                          [  0  R22 ]
     * where R11 = R(0:rank-1, 0:rank-1)
     *
     * [R11,R12] = [ T11, 0 ] * Y */
    if (*rank < n) {
        stzrzf(*rank, n, A, lda, &work[mn], &work[2 * mn],
               lwork - 2 * mn, &iinfo);
    }

    /* B(0:m-1, 0:nrhs-1) := Q^T * B(0:m-1, 0:nrhs-1) */
    sormqr("L", "T", m, nrhs, mn, A, lda,
           work, B, ldb, &work[2 * mn], lwork - 2 * mn, &iinfo);

    /* B(0:rank-1, 0:nrhs-1) := inv(T11) * B(0:rank-1, 0:nrhs-1) */
    cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans,
                CblasNonUnit, *rank, nrhs, 1.0f, A, lda, B, ldb);

    for (INT j = 0; j < nrhs; j++) {
        for (INT i = *rank; i < n; i++) {
            B[i + j * ldb] = 0.0f;
        }
    }

    /* B(0:n-1, 0:nrhs-1) := Y^T * B(0:n-1, 0:nrhs-1) */
    if (*rank < n) {
        sormrz("L", "T", n, nrhs, *rank, n - *rank, A, lda,
               &work[mn], B, ldb, &work[2 * mn], lwork - 2 * mn, &iinfo);
    }

    /* B(0:n-1, 0:nrhs-1) := P * B(0:n-1, 0:nrhs-1) */
    for (INT j = 0; j < nrhs; j++) {
        for (INT i = 0; i < n; i++) {
            work[jpvt[i]] = B[i + j * ldb];
        }
        cblas_scopy(n, work, 1, &B[j * ldb], 1);
    }

    /* Undo scaling.  The solution carries the factor of B divided by
     * the factor of A.  When both were scaled to the same end of the
     * range the constants cancel and BNRM/ANRM is applied in one step:
     * applied in two, the first step could flush or overflow an entry
     * that the second would have brought back into range. */
    if (iascl == ibscl && iascl != 0) {
        slascl("G", 0, 0, anrm, bnrm, n, nrhs, B, ldb, &iinfo);
    } else {
        if (iascl == 1) {
            slascl("G", 0, 0, anrm, smlnum, n, nrhs, B, ldb, &iinfo);
        } else if (iascl == 2) {
            slascl("G", 0, 0, anrm, bignum, n, nrhs, B, ldb, &iinfo);
        }
        if (ibscl == 1) {
            slascl("G", 0, 0, smlnum, bnrm, n, nrhs, B, ldb, &iinfo);
        } else if (ibscl == 2) {
            slascl("G", 0, 0, bignum, bnrm, n, nrhs, B, ldb, &iinfo);
        }
    }
    if (iascl == 1) {
        slascl("U", 0, 0, smlnum, anrm, *rank, *rank, A, lda, &iinfo);
    } else if (iascl == 2) {
        slascl("U", 0, 0, bignum, anrm, *rank, *rank, A, lda, &iinfo);
    }

    work[0] = sroundup_lwork(lwkopt);
}
