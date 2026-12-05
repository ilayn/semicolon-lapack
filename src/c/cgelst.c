/**
 * @file cgelst.c
 * @brief CGELST solves overdetermined or underdetermined systems using QR or LQ factorization with compact WY representation.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CGELST solves overdetermined or underdetermined complex linear systems
 * involving an `m`-by-`n` matrix `A`, or its conjugate-transpose, using a QR
 * or LQ factorization of `A` with compact WY representation of Q.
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
 *                       factorization as returned by CGEQRT;
 *                       if `m<n`, `A` is overwritten by details of its LQ
 *                       factorization as returned by CGELQT.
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
 *                       `lwork>=max(1, (mn + max(mn,nrhs))*nb)`,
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
void cgelst(
    const char* trans,
    const INT m,
    const INT n,
    const INT nrhs,
    c64* restrict A,
    const INT lda,
    c64* restrict B,
    const INT ldb,
    c64* restrict work,
    const INT lwork,
    INT* info)
{
    INT lquery, tpsd;
    INT brow, i, iascl, ibscl, j, lwopt, mn, mnnrhs, nb, nbmin, scllen;
    f32 anrm, bignum, bnrm, smlnum;
    INT max_mn, max_ldb;

    *info = 0;
    mn = (m < n) ? m : n;
    lquery = (lwork == -1);
    if (!(trans[0] == 'N' || trans[0] == 'n' || trans[0] == 'C' || trans[0] == 'c')) {
        *info = -1;
    } else if (m < 0) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (nrhs < 0) {
        *info = -4;
    } else if (lda < (1 > m ? 1 : m)) {
        *info = -6;
    } else {
        max_mn = (m > n) ? m : n;
        max_ldb = (1 > max_mn) ? 1 : max_mn;
        if (ldb < max_ldb) {
            *info = -8;
        } else {
            INT min_work = (mn > nrhs) ? mn : nrhs;
            min_work = 1 > (mn + min_work) ? 1 : (mn + min_work);
            if (lwork < min_work && !lquery) {
                *info = -10;
            }
        }
    }

    if (*info == 0 || *info == -10) {

        tpsd = 1;
        if (trans[0] == 'N' || trans[0] == 'n')
            tpsd = 0;

        nb = lapack_get_nb("GELST");

        mnnrhs = (mn > nrhs) ? mn : nrhs;
        lwopt = (1 > (mn + mnnrhs) * nb) ? 1 : ((mn + mnnrhs) * nb);
        work[0] = (c64)sroundup_lwork(lwopt);

    }

    if (*info != 0) {
        xerbla("CGELST ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    max_mn = (m > n) ? m : n;
    if (mn == 0 || nrhs == 0) {
        const c64 CZERO = CMPLXF(0.0f, 0.0f);
        claset("F", max_mn, nrhs, CZERO, CZERO, B, ldb);
        work[0] = (c64)sroundup_lwork(lwopt);
        return;
    }

    if (nb > mn) nb = mn;

    nb = (nb < lwork / (mn + mnnrhs)) ? nb : (lwork / (mn + mnnrhs));

    nbmin = lapack_get_nbmin("GELST");
    if (nbmin < 2) nbmin = 2;

    if (nb < nbmin) {
        nb = 1;
    }

    smlnum = slamch("S") / slamch("P");
    bignum = 1.0f / smlnum;

    anrm = clange("M", m, n, A, lda, NULL);
    iascl = 0;
    if (anrm > 0.0f && anrm < smlnum) {

        clascl("G", 0, 0, anrm, smlnum, m, n, A, lda, info);
        iascl = 1;
    } else if (anrm > bignum) {

        clascl("G", 0, 0, anrm, bignum, m, n, A, lda, info);
        iascl = 2;
    } else if (anrm == 0.0f) {

        const c64 CZERO = CMPLXF(0.0f, 0.0f);
        claset("F", max_mn, nrhs, CZERO, CZERO, B, ldb);
        work[0] = (c64)sroundup_lwork(lwopt);
        return;
    }

    brow = m;
    if (tpsd)
        brow = n;
    bnrm = clange("M", brow, nrhs, B, ldb, NULL);
    ibscl = 0;
    if (bnrm > 0.0f && bnrm < smlnum) {

        clascl("G", 0, 0, bnrm, smlnum, brow, nrhs, B, ldb, info);
        ibscl = 1;
    } else if (bnrm > bignum) {

        clascl("G", 0, 0, bnrm, bignum, brow, nrhs, B, ldb, info);
        ibscl = 2;
    }

    if (m >= n) {

        cgeqrt(m, n, nb, A, lda, &work[0], nb, &work[mn * nb], info);

        if (!tpsd) {

            cgemqrt("L", "C", m, nrhs, n, nb, A, lda,
                    &work[0], nb, B, ldb, &work[mn * nb], info);

            ctrtrs("U", "N", "N", n, nrhs, A, lda, B, ldb, info);

            if (*info > 0) {
                return;
            }

            scllen = n;

        } else {

            ctrtrs("U", "C", "N", n, nrhs, A, lda, B, ldb, info);

            if (*info > 0) {
                return;
            }

            for (j = 0; j < nrhs; j++) {
                for (i = n; i < m; i++) {
                    B[i + j * ldb] = CMPLXF(0.0f, 0.0f);
                }
            }

            cgemqrt("L", "N", m, nrhs, n, nb, A, lda,
                    &work[0], nb, B, ldb, &work[mn * nb], info);

            scllen = m;

        }

    } else {

        cgelqt(m, n, nb, A, lda, &work[0], nb, &work[mn * nb], info);

        if (!tpsd) {

            ctrtrs("L", "N", "N", m, nrhs, A, lda, B, ldb, info);

            if (*info > 0) {
                return;
            }

            for (j = 0; j < nrhs; j++) {
                for (i = m; i < n; i++) {
                    B[i + j * ldb] = CMPLXF(0.0f, 0.0f);
                }
            }

            cgemlqt("L", "C", n, nrhs, m, nb, A, lda,
                    &work[0], nb, B, ldb, &work[mn * nb], info);

            scllen = n;

        } else {

            cgemlqt("L", "N", n, nrhs, m, nb, A, lda,
                    &work[0], nb, B, ldb, &work[mn * nb], info);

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
        clascl("G", 0, 0, anrm, bnrm, scllen, nrhs, B, ldb, info);
    } else {
        if (iascl == 1) {
            clascl("G", 0, 0, anrm, smlnum, scllen, nrhs, B, ldb, info);
        } else if (iascl == 2) {
            clascl("G", 0, 0, anrm, bignum, scllen, nrhs, B, ldb, info);
        }
        if (ibscl == 1) {
            clascl("G", 0, 0, smlnum, bnrm, scllen, nrhs, B, ldb, info);
        } else if (ibscl == 2) {
            clascl("G", 0, 0, bignum, bnrm, scllen, nrhs, B, ldb, info);
        }
    }

    work[0] = (c64)sroundup_lwork(lwopt);
}
