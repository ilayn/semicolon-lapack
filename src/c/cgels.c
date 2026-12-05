/**
 * @file cgels.c
 * @brief CGELS solves overdetermined or underdetermined complex linear systems
 *        using QR or LQ factorization.
 */

#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CGELS solves overdetermined or underdetermined complex linear systems
 * involving an `m`-by-`n` matrix `A`, or its conjugate-transpose, using a QR
 * or LQ factorization of `A`.
 *
 * It is assumed that A has full rank, and only a rudimentary protection
 * against rank-deficient matrices is provided. This subroutine only detects
 * exact rank-deficiency, where a diagonal element of the triangular factor
 * of A is exactly zero.
 *
 * It is conceivable for one (or more) of the diagonal elements of the triangular
 * factor of A to be subnormally tiny numbers without this subroutine signalling
 * an error. The solutions computed for such almost-rank-deficient matrices may
 * be less accurate due to a loss of numerical precision.
 *
 * The following options are provided:
 *
 * 1. If `trans='N'` and `m>=n`: find the least squares solution of
 *    an overdetermined system, i.e., solve the least squares problem
 *    `minimize || B - A*X ||`.
 * 2. If `trans='N'` and `m<n`: find the minimum norm solution of
 *    an underdetermined system `A * X = B`.
 * 3. If `trans='C'` and `m>=n`: find the minimum norm solution of
 *    an underdetermined system `A**H * X = B`.
 * 4. If `trans='C'` and `m<n`: find the least squares solution of
 *    an overdetermined system, i.e., solve the least squares problem
 *    `minimize || B - A**H * X ||`.
 *
 * Several right hand side vectors b and solution vectors x can be
 * handled in a single call; they are stored as the columns of the
 * `m`-by-`nrhs` right hand side matrix B and the `n`-by-`nrhs` solution
 * matrix X.
 *
 * @param[in]     trans
 *                       - `'N'`: the linear system involves A;
 *                       - `'C'`: the linear system involves `A**H`.
 * @param[in]     m      The number of rows of the matrix `A`. `m>=0`.
 * @param[in]     n      The number of columns of the matrix `A`. `n>=0`.
 * @param[in]     nrhs   The number of right hand sides, i.e., the number of
 *                       columns of the matrices B and X. `nrhs>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the `m`-by-`n` matrix `A`.
 *                       On exit,
 *                       if `m>=n`, `A` is overwritten by details of its QR
 *                       factorization as returned by CGEQRF;
 *                       if `m<n`, `A` is overwritten by details of its LQ
 *                       factorization as returned by CGELQF.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in,out] B      Array of dimension (`ldb`, `nrhs`).
 *                       On entry, the matrix B of right hand side vectors, stored
 *                       columnwise; B is `m`-by-`nrhs` if `trans='N'`, or `n`-by-`nrhs`
 *                       if `trans='C'`.
 *                       On exit, if `info=0`, `B` is overwritten by the solution
 *                       vectors, stored columnwise:
 *                       if `trans='N'` and `m>=n`, rows 0 to `n-1` of `B` contain the
 *                       least squares solution vectors; the residual sum of squares
 *                       for the solution in each column is given by the sum of
 *                       squares of the modulus of elements `n` to `m-1` in that column;
 *                       if `trans='N'` and `m<n`, rows 0 to `n-1` of `B` contain the
 *                       minimum norm solution vectors;
 *                       if `trans='C'` and `m>=n`, rows 0 to `m-1` of `B` contain the
 *                       minimum norm solution vectors;
 *                       if `trans='C'` and `m<n`, rows 0 to `m-1` of `B` contain the
 *                       least squares solution vectors; the residual sum of squares
 *                       for the solution in each column is given by the sum of
 *                       squares of the modulus of elements `m` to `n-1` in that column.
 * @param[in]     ldb    The leading dimension of the array `B`. `ldb>=max(1,m,n)`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       `lwork>=max(1, mn + max(mn,nrhs))`.
 *                       For optimal performance,
 *                       `lwork>=max(1, mn + max(mn,nrhs)*nb)`,
 *                       where `mn = min(m,n)` and nb is the optimum block size.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info>0`: if `info=i`, the i-th diagonal element of the
 *                         triangular factor of A is exactly zero, so that A does not
 *                         have full rank; the least squares solution could not be
 *                         computed.
 */
void cgels(const char* trans,
           const INT m, const INT n, const INT nrhs,
           c64* restrict A, const INT lda,
           c64* restrict B, const INT ldb,
           c64* restrict work, const INT lwork,
           INT* info)
{
    const c64 CZERO = CMPLXF(0.0f, 0.0f);

    INT lquery, tpsd;
    INT brow, iascl, ibscl, mn, nb, scllen, wsize;
    f32 anrm, bignum, bnrm, smlnum;
    f32 rwork[1];
    INT iinfo;

    /* Test the input arguments */
    *info = 0;
    mn = m < n ? m : n;
    lquery = (lwork == -1);

    if (trans[0] != 'N' && trans[0] != 'n' &&
        trans[0] != 'C' && trans[0] != 'c') {
        *info = -1;
    } else if (m < 0) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (nrhs < 0) {
        *info = -4;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -6;
    } else if (ldb < (m > n ? (m > 1 ? m : 1) : (n > 1 ? n : 1))) {
        *info = -8;
    } else if (lwork < (mn + (mn > nrhs ? mn : nrhs) > 1 ?
               mn + (mn > nrhs ? mn : nrhs) : 1) && !lquery) {
        *info = -10;
    }

    /* Figure out optimal block size */
    if (*info == 0 || *info == -10) {
        tpsd = (trans[0] != 'N' && trans[0] != 'n');

        if (m >= n) {
            nb = lapack_get_nb("GEQRF");
            INT nb2 = lapack_get_nb("UNMQR");
            if (nb2 > nb) nb = nb2;
        } else {
            nb = lapack_get_nb("GELQF");
            INT nb2 = lapack_get_nb("UNMLQ");
            if (nb2 > nb) nb = nb2;
        }

        INT mn_nrhs = mn > nrhs ? mn : nrhs;
        wsize = mn + mn_nrhs * nb;
        if (wsize < 1) wsize = 1;
        work[0] = (c64)wsize;
    }

    if (*info != 0) {
        xerbla("CGELS ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (mn == 0 || nrhs == 0) {
        INT maxmn = m > n ? m : n;
        claset("F", maxmn, nrhs, CZERO, CZERO, B, ldb);
        return;
    }

    /* Get machine parameters */
    smlnum = slamch("S") / slamch("P");
    bignum = 1.0f / smlnum;

    /* Scale A, B if max element outside range [SMLNUM, BIGNUM] */
    anrm = clange("M", m, n, A, lda, rwork);
    iascl = 0;
    if (anrm > 0.0f && anrm < smlnum) {
        /* Scale matrix norm up to SMLNUM */
        clascl("G", 0, 0, anrm, smlnum, m, n, A, lda, &iinfo);
        iascl = 1;
    } else if (anrm > bignum) {
        /* Scale matrix norm down to BIGNUM */
        clascl("G", 0, 0, anrm, bignum, m, n, A, lda, &iinfo);
        iascl = 2;
    } else if (anrm == 0.0f) {
        /* Matrix all zero. Return zero solution. */
        INT maxmn = m > n ? m : n;
        claset("F", maxmn, nrhs, CZERO, CZERO, B, ldb);
        work[0] = (c64)wsize;
        return;
    }

    brow = m;
    if (tpsd)
        brow = n;
    bnrm = clange("M", brow, nrhs, B, ldb, rwork);
    ibscl = 0;
    if (bnrm > 0.0f && bnrm < smlnum) {
        /* Scale matrix norm up to SMLNUM */
        clascl("G", 0, 0, bnrm, smlnum, brow, nrhs, B, ldb, &iinfo);
        ibscl = 1;
    } else if (bnrm > bignum) {
        /* Scale matrix norm down to BIGNUM */
        clascl("G", 0, 0, bnrm, bignum, brow, nrhs, B, ldb, &iinfo);
        ibscl = 2;
    }

    if (m >= n) {
        /* Compute QR factorization of A */
        cgeqrf(m, n, A, lda, work, &work[mn], lwork - mn, &iinfo);

        if (!tpsd) {
            /* Least-Squares Problem min || A * X - B ||
             *
             * B(0:m-1, 0:nrhs-1) := Q^H * B(0:m-1, 0:nrhs-1) */
            cunmqr("L", "C", m, nrhs, n, A, lda,
                   work, B, ldb, &work[mn], lwork - mn, &iinfo);

            /* B(0:n-1, 0:nrhs-1) := inv(R) * B(0:n-1, 0:nrhs-1) */
            ctrtrs("U", "N", "N", n, nrhs, A, lda, B, ldb, info);

            if (*info > 0) {
                return;
            }

            scllen = n;
        } else {
            /* Underdetermined system of equations A^H * X = B
             *
             * B(0:n-1, 0:nrhs-1) := inv(R^H) * B(0:n-1, 0:nrhs-1) */
            ctrtrs("U", "C", "N", n, nrhs, A, lda, B, ldb, info);

            if (*info > 0) {
                return;
            }

            /* B(n:m-1, 0:nrhs-1) = 0 */
            for (INT j = 0; j < nrhs; j++) {
                for (INT i = n; i < m; i++) {
                    B[i + j * ldb] = CZERO;
                }
            }

            /* B(0:m-1, 0:nrhs-1) := Q(0:n-1,:) * B(0:n-1, 0:nrhs-1) */
            cunmqr("L", "N", m, nrhs, n, A, lda,
                   work, B, ldb, &work[mn], lwork - mn, &iinfo);

            scllen = m;
        }
    } else {
        /* Compute LQ factorization of A */
        cgelqf(m, n, A, lda, work, &work[mn], lwork - mn, &iinfo);

        if (!tpsd) {
            /* Underdetermined system of equations A * X = B
             *
             * B(0:m-1, 0:nrhs-1) := inv(L) * B(0:m-1, 0:nrhs-1) */
            ctrtrs("L", "N", "N", m, nrhs, A, lda, B, ldb, info);

            if (*info > 0) {
                return;
            }

            /* B(m:n-1, 0:nrhs-1) = 0 */
            for (INT j = 0; j < nrhs; j++) {
                for (INT i = m; i < n; i++) {
                    B[i + j * ldb] = CZERO;
                }
            }

            /* B(0:n-1, 0:nrhs-1) := Q(0:n-1,:)^H * B(0:m-1, 0:nrhs-1) */
            cunmlq("L", "C", n, nrhs, m, A, lda,
                   work, B, ldb, &work[mn], lwork - mn, &iinfo);

            scllen = n;
        } else {
            /* Overdetermined system min || A^H * X - B ||
             *
             * B(0:n-1, 0:nrhs-1) := Q * B(0:n-1, 0:nrhs-1) */
            cunmlq("L", "N", n, nrhs, m, A, lda,
                   work, B, ldb, &work[mn], lwork - mn, &iinfo);

            /* B(0:m-1, 0:nrhs-1) := inv(L^H) * B(0:m-1, 0:nrhs-1) */
            ctrtrs("L", "C", "N", m, nrhs, A, lda, B, ldb, info);

            if (*info > 0) {
                return;
            }

            scllen = m;
        }
    }

    /* Undo scaling.  The solution carries the factor of B divided by
     * the factor of A.  When both were scaled to the same end of the
     * range the constants cancel and BNRM/ANRM is applied in one step:
     * applied in two, the first step could flush or overflow an entry
     * that the second would have brought back into range. */
    if (iascl == ibscl && iascl != 0) {
        clascl("G", 0, 0, anrm, bnrm, scllen, nrhs, B, ldb, &iinfo);
    } else {
        if (iascl == 1) {
            clascl("G", 0, 0, anrm, smlnum, scllen, nrhs, B, ldb, &iinfo);
        } else if (iascl == 2) {
            clascl("G", 0, 0, anrm, bignum, scllen, nrhs, B, ldb, &iinfo);
        }
        if (ibscl == 1) {
            clascl("G", 0, 0, smlnum, bnrm, scllen, nrhs, B, ldb, &iinfo);
        } else if (ibscl == 2) {
            clascl("G", 0, 0, bignum, bnrm, scllen, nrhs, B, ldb, &iinfo);
        }
    }

    work[0] = (c64)wsize;
}
