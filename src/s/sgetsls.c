/**
 * @file sgetsls.c
 * @brief SGETSLS solves overdetermined or underdetermined linear systems using tall skinny QR or short wide LQ factorization.
 */

#include <math.h>
#include <float.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SGETSLS solves overdetermined or underdetermined real linear systems
 * involving an `m`-by-`n` matrix `A`, using a tall skinny QR or short wide LQ
 * factorization of `A`.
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
 * 3. If `trans='T'` and `m>=n`: find the minimum norm solution of
 *    an underdetermined system `A**T * X = B`.
 * 4. If `trans='T'` and `m<n`: find the least squares solution of
 *    an overdetermined system, i.e., solve the least squares problem
 *    `minimize || B - A**T * X ||`.
 *
 * Several right hand side vectors b and solution vectors x can be
 * handled in a single call; they are stored as the columns of the
 * `m`-by-`nrhs` right hand side matrix B and the `n`-by-`nrhs` solution
 * matrix X.
 *
 * @param[in]     trans
 *                       - `'N'`: the linear system involves A;
 *                       - `'T'`: the linear system involves `A**T`.
 * @param[in]     m      The number of rows of the matrix `A`. `m>=0`.
 * @param[in]     n      The number of columns of the matrix `A`. `n>=0`.
 * @param[in]     nrhs   The number of right hand sides, i.e., the number of
 *                       columns of the matrices B and X. `nrhs>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the `m`-by-`n` matrix `A`.
 *                       On exit,
 *                       `A` is overwritten by details of its QR or LQ
 *                       factorization as returned by SGEQR or SGELQ.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in,out] B      Array of dimension (`ldb`, `nrhs`).
 *                       On entry, the matrix B of right hand side vectors, stored
 *                       columnwise; B is `m`-by-`nrhs` if `trans='N'`, or `n`-by-`nrhs`
 *                       if `trans='T'`.
 *                       On exit, if `info=0`, `B` is overwritten by the solution
 *                       vectors, stored columnwise:
 *                       if `trans='N'` and `m>=n`, rows 0 to `n-1` of `B` contain the
 *                       least squares solution vectors.
 *                       if `trans='N'` and `m<n`, rows 0 to `n-1` of `B` contain the
 *                       minimum norm solution vectors;
 *                       if `trans='T'` and `m>=n`, rows 0 to `m-1` of `B` contain the
 *                       minimum norm solution vectors;
 *                       if `trans='T'` and `m<n`, rows 0 to `m-1` of `B` contain the
 *                       least squares solution vectors.
 * @param[in]     ldb    The leading dimension of the array `B`. `ldb>=max(1,m,n)`.
 * @param[out]    work   Workspace array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` contains optimal (or either minimal
 *                       or optimal, if query was assumed) `lwork`.
 *                       See `lwork` for details.
 * @param[in]     lwork  The dimension of the array `work`. `lwork>=1`.
 *                       If `lwork=-1` or `-2`, then a workspace query is assumed.
 *                       If `lwork=-1`, the routine calculates optimal size of `work` for the
 *                       optimal performance and returns this value in `work[0]`.
 *                       If `lwork=-2`, the routine calculates minimal size of `work` and
 *                       returns this value in `work[0]`.
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info>0`: if `info=i`, the i-th diagonal element of the
 *                         triangular factor of A is exactly zero, so that A does not
 *                         have full rank; the least squares solution could not be
 *                         computed.
 */
void sgetsls(
    const char* trans,
    const INT m,
    const INT n,
    const INT nrhs,
    f32* restrict A,
    const INT lda,
    f32* restrict B,
    const INT ldb,
    f32* restrict work,
    const INT lwork,
    INT* info)
{
    const f32 zero = 0.0f;
    const f32 one = 1.0f;

    INT i, iascl, ibscl, j, maxmn, brow;
    INT scllen, tszo = 0, tszm = 0, lwo = 0, lwm = 0, lw1, lw2;
    INT wsizeo, wsizem, info2;
    INT lquery, tran;
    f32 anrm, bignum, bnrm, smlnum;
    f32 tq[5], workq[1];

    *info = 0;
    maxmn = (m > n) ? m : n;
    tran = (trans[0] == 'T' || trans[0] == 't');

    lquery = (lwork == -1 || lwork == -2);

    if (!(trans[0] == 'N' || trans[0] == 'n' || trans[0] == 'T' || trans[0] == 't')) {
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
        INT ldb_min = 1;
        if (m > ldb_min) ldb_min = m;
        if (n > ldb_min) ldb_min = n;
        if (ldb < ldb_min) {
            *info = -8;
        }
    }

    if (*info == 0) {
        INT minmnrhs = m;
        if (n < minmnrhs) minmnrhs = n;
        if (nrhs < minmnrhs) minmnrhs = nrhs;

        if (minmnrhs == 0) {
            wsizem = 1;
            wsizeo = 1;
        } else if (m >= n) {
            sgeqr(m, n, A, lda, tq, -1, workq, -1, &info2);
            tszo = (INT)tq[0];
            lwo = (INT)workq[0];
            sgemqr("L", trans, m, nrhs, n, A, lda, tq, tszo, B, ldb, workq, -1, &info2);
            lwo = (lwo > (INT)workq[0]) ? lwo : (INT)workq[0];
            sgeqr(m, n, A, lda, tq, -2, workq, -2, &info2);
            tszm = (INT)tq[0];
            lwm = (INT)workq[0];
            sgemqr("L", trans, m, nrhs, n, A, lda, tq, tszm, B, ldb, workq, -1, &info2);
            lwm = (lwm > (INT)workq[0]) ? lwm : (INT)workq[0];
            wsizeo = tszo + lwo;
            wsizem = tszm + lwm;
        } else {
            sgelq(m, n, A, lda, tq, -1, workq, -1, &info2);
            tszo = (INT)tq[0];
            lwo = (INT)workq[0];
            sgemlq("L", trans, n, nrhs, m, A, lda, tq, tszo, B, ldb, workq, -1, &info2);
            lwo = (lwo > (INT)workq[0]) ? lwo : (INT)workq[0];
            sgelq(m, n, A, lda, tq, -2, workq, -2, &info2);
            tszm = (INT)tq[0];
            lwm = (INT)workq[0];
            sgemlq("L", trans, n, nrhs, m, A, lda, tq, tszm, B, ldb, workq, -1, &info2);
            lwm = (lwm > (INT)workq[0]) ? lwm : (INT)workq[0];
            wsizeo = tszo + lwo;
            wsizem = tszm + lwm;
        }

        if (lwork < wsizem && !lquery) {
            *info = -10;
        }

        work[0] = sroundup_lwork(wsizeo);
    }

    if (*info != 0) {
        xerbla("SGETSLS", -(*info));
        return;
    }
    if (lquery) {
        if (lwork == -2) work[0] = sroundup_lwork(wsizem);
        return;
    }
    if (lwork < wsizeo) {
        lw1 = tszm;
        lw2 = lwm;
    } else {
        lw1 = tszo;
        lw2 = lwo;
    }

    {
        INT minmnrhs = m;
        if (n < minmnrhs) minmnrhs = n;
        if (nrhs < minmnrhs) minmnrhs = nrhs;
        if (minmnrhs == 0) {
            slaset("F", maxmn, nrhs, zero, zero, B, ldb);
            return;
        }
    }

    smlnum = slamch("S") / slamch("P");
    bignum = one / smlnum;

    anrm = slange("M", m, n, A, lda, work);
    iascl = 0;
    if (anrm > zero && anrm < smlnum) {
        slascl("G", 0, 0, anrm, smlnum, m, n, A, lda, info);
        iascl = 1;
    } else if (anrm > bignum) {
        slascl("G", 0, 0, anrm, bignum, m, n, A, lda, info);
        iascl = 2;
    } else if (anrm == zero) {
        slaset("F", maxmn, nrhs, zero, zero, B, ldb);
        work[0] = sroundup_lwork(tszo + lwo);
        return;
    }

    brow = m;
    if (tran) brow = n;
    bnrm = slange("M", brow, nrhs, B, ldb, work);
    ibscl = 0;
    if (bnrm > zero && bnrm < smlnum) {
        slascl("G", 0, 0, bnrm, smlnum, brow, nrhs, B, ldb, info);
        ibscl = 1;
    } else if (bnrm > bignum) {
        slascl("G", 0, 0, bnrm, bignum, brow, nrhs, B, ldb, info);
        ibscl = 2;
    }

    if (m >= n) {

        sgeqr(m, n, A, lda, &work[lw2], lw1, work, lw2, info);

        if (!tran) {

            sgemqr("L", "T", m, nrhs, n, A, lda, &work[lw2], lw1, B, ldb, work, lw2, info);

            strtrs("U", "N", "N", n, nrhs, A, lda, B, ldb, info);
            if (*info > 0) {
                return;
            }
            scllen = n;
        } else {

            strtrs("U", "T", "N", n, nrhs, A, lda, B, ldb, info);
            if (*info > 0) {
                return;
            }

            for (j = 0; j < nrhs; j++) {
                for (i = n; i < m; i++) {
                    B[i + j * ldb] = zero;
                }
            }

            sgemqr("L", "N", m, nrhs, n, A, lda, &work[lw2], lw1, B, ldb, work, lw2, info);

            scllen = m;
        }

    } else {

        sgelq(m, n, A, lda, &work[lw2], lw1, work, lw2, info);

        if (!tran) {

            strtrs("L", "N", "N", m, nrhs, A, lda, B, ldb, info);
            if (*info > 0) {
                return;
            }

            for (j = 0; j < nrhs; j++) {
                for (i = m; i < n; i++) {
                    B[i + j * ldb] = zero;
                }
            }

            sgemlq("L", "T", n, nrhs, m, A, lda, &work[lw2], lw1, B, ldb, work, lw2, info);

            scllen = n;

        } else {

            sgemlq("L", "N", n, nrhs, m, A, lda, &work[lw2], lw1, B, ldb, work, lw2, info);

            strtrs("L", "T", "N", m, nrhs, A, lda, B, ldb, info);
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
        slascl("G", 0, 0, anrm, bnrm, scllen, nrhs, B, ldb, info);
    } else {
        if (iascl == 1) {
            slascl("G", 0, 0, anrm, smlnum, scllen, nrhs, B, ldb, info);
        } else if (iascl == 2) {
            slascl("G", 0, 0, anrm, bignum, scllen, nrhs, B, ldb, info);
        }
        if (ibscl == 1) {
            slascl("G", 0, 0, smlnum, bnrm, scllen, nrhs, B, ldb, info);
        } else if (ibscl == 2) {
            slascl("G", 0, 0, bignum, bnrm, scllen, nrhs, B, ldb, info);
        }
    }

    work[0] = sroundup_lwork(tszo + lwo);
}
