/**
 * @file cgelss.c
 * @brief CGELSS computes the minimum norm solution to a complex linear least
 *        squares problem using the SVD.
 */

#include "semicolon_lapack_complex_single.h"
#include "semicolon_lapack_double.h"
#include "../include/lapack_tuning.h"
#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * CGELSS computes the minimum norm solution to a complex linear least
 * squares problem:
 * @rst
 * .. code-block:: text
 *
 *     Minimize 2-norm(| b - A*x |).
 * @endrst
 * using the singular value decomposition (SVD) of A. A is an `m`-by-`n`
 * matrix which may be rank-deficient.
 *
 * Several right hand side vectors b and solution vectors x can be
 * handled in a single call; they are stored as the columns of the
 * `m`-by-`nrhs` right hand side matrix B and the `n`-by-`nrhs` solution matrix
 * X.
 *
 * The effective rank of A is determined by treating as zero those
 * singular values which are less than `rcond` times the largest singular
 * value.
 *
 * @param[in]     m      The number of rows of the matrix `A`. `m>=0`.
 * @param[in]     n      The number of columns of the matrix `A`. `n>=0`.
 * @param[in]     nrhs   The number of right hand sides, i.e., the number of columns
 *                       of the matrices B and X. `nrhs>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the `m`-by-`n` matrix `A`.
 *                       On exit, the first `min(m,n)` rows of `A` are overwritten with
 *                       its right singular vectors, stored rowwise.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in,out] B      Array of dimension (`ldb`, `nrhs`).
 *                       On entry, the `m`-by-`nrhs` right hand side matrix B.
 *                       On exit, `B` is overwritten by the `n`-by-`nrhs` solution matrix X.
 *                       If `m>=n` and `rank=n`, the residual sum-of-squares for
 *                       the solution in the i-th column is given by the sum of
 *                       squares of the modulus of elements `n` to `m-1` in that column.
 * @param[in]     ldb    The leading dimension of the array `B`. `ldb>=max(1,m,n)`.
 * @param[out]    S      Array of dimension (`min(m,n)`).
 *                       The singular values of `A` in decreasing order.
 *                       The condition number of `A` in the 2-norm = `S[0]/S[min(m,n)-1]`.
 * @param[in]     rcond  `rcond` is used to determine the effective rank of `A`.
 *                       Singular values `S[i]<=rcond*S[0]` are treated as zero.
 *                       If `rcond<0`, machine precision is used instead.
 * @param[out]    rank   The effective rank of `A`, i.e., the number of singular values
 *                       which are greater than `rcond*S[0]`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`. `lwork>=1`, and also:
 *                       `lwork>=2*min(m,n) + max(m,n,nrhs)`.
 *                       For good performance, `lwork` should generally be larger.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork  Workspace array of dimension (`5*min(m,n)`).
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info>0`: the algorithm for computing the SVD failed to converge;
 *                         if `info=i`, i off-diagonal elements of an intermediate
 *                         bidiagonal form did not converge to zero.
 */
void cgelss(const INT m, const INT n, const INT nrhs,
            c64* restrict A, const INT lda,
            c64* restrict B, const INT ldb,
            f32* restrict S, const f32 rcond, INT* rank,
            c64* restrict work, const INT lwork,
            f32* restrict rwork,
            INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 CONE = CMPLXF(1.0f, 0.0f);

    INT lquery;
    INT bl, chunk, i, iascl, ibscl, ie, il, irwork, itau, itaup, itauq;
    INT iwork, ldwork, maxmn, maxwrk, minmn, minwrk, mm, mnthr = 0;
    INT lwork_zgebrd, lwork_zunmbr, lwork_zungbr;
    INT lwork_zgelqf, lwork_zunmlq;
    f32 anrm, bignum, bnrm, eps, sfmin, smlnum, thr;
    c64 wkopt[1];
    INT iinfo;

    *info = 0;
    minmn = m < n ? m : n;
    maxmn = m > n ? m : n;
    lquery = (lwork == -1);

    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (nrhs < 0) {
        *info = -3;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -5;
    } else if (ldb < (maxmn > 1 ? maxmn : 1)) {
        *info = -7;
    }

    /* Compute workspace */
    if (*info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            mm = m;
            mnthr = lapack_get_mnthr("GELSS", m, n);
            if (m >= n && m >= mnthr) {
                /* Path 1a - overdetermined, with many more rows than columns */
                mm = n;
                {
                    INT t = n + n * lapack_get_nb("GEQRF");
                    if (t > maxwrk) maxwrk = t;
                }
                {
                    INT t = n + nrhs * lapack_get_nb("UNMQR");
                    if (t > maxwrk) maxwrk = t;
                }
            }
            if (m >= n) {
                /* Path 1 - overdetermined or exactly determined */
                cgebrd(mm, n, A, lda, S, NULL, NULL, NULL, wkopt, -1, &iinfo);
                lwork_zgebrd = (INT)crealf(wkopt[0]);
                cunmbr("Q", "L", "C", mm, nrhs, n, A, lda, NULL, B, ldb, wkopt, -1, &iinfo);
                lwork_zunmbr = (INT)crealf(wkopt[0]);
                cungbr("P", n, n, n, A, lda, NULL, wkopt, -1, &iinfo);
                lwork_zungbr = (INT)crealf(wkopt[0]);
                {
                    INT t = 2 * n + lwork_zgebrd;
                    if (t > maxwrk) maxwrk = t;
                }
                {
                    INT t = 2 * n + lwork_zunmbr;
                    if (t > maxwrk) maxwrk = t;
                }
                {
                    INT t = 2 * n + lwork_zungbr;
                    if (t > maxwrk) maxwrk = t;
                }
                if (n * nrhs > maxwrk) maxwrk = n * nrhs;
                minwrk = 2 * n + (nrhs > m ? nrhs : m);
            }
            if (n > m) {
                minwrk = 2 * m + (nrhs > n ? nrhs : n);
                if (n >= mnthr) {
                    /* Path 2a - underdetermined, with many more columns than rows */
                    cgelqf(m, n, A, lda, NULL, wkopt, -1, &iinfo);
                    lwork_zgelqf = (INT)crealf(wkopt[0]);
                    cgebrd(m, m, A, lda, S, NULL, NULL, NULL, wkopt, -1, &iinfo);
                    lwork_zgebrd = (INT)crealf(wkopt[0]);
                    cunmbr("Q", "L", "C", m, nrhs, n, A, lda, NULL, B, ldb, wkopt, -1, &iinfo);
                    lwork_zunmbr = (INT)crealf(wkopt[0]);
                    cungbr("P", m, m, m, A, lda, NULL, wkopt, -1, &iinfo);
                    lwork_zungbr = (INT)crealf(wkopt[0]);
                    cunmlq("L", "C", n, nrhs, m, A, lda, NULL, B, ldb, wkopt, -1, &iinfo);
                    lwork_zunmlq = (INT)crealf(wkopt[0]);
                    maxwrk = m + lwork_zgelqf;
                    {
                        INT t = 3 * m + m * m + lwork_zgebrd;
                        if (t > maxwrk) maxwrk = t;
                    }
                    {
                        INT t = 3 * m + m * m + lwork_zunmbr;
                        if (t > maxwrk) maxwrk = t;
                    }
                    {
                        INT t = 3 * m + m * m + lwork_zungbr;
                        if (t > maxwrk) maxwrk = t;
                    }
                    if (nrhs > 1) {
                        INT t = m * m + m + m * nrhs;
                        if (t > maxwrk) maxwrk = t;
                    } else {
                        INT t = m * m + 2 * m;
                        if (t > maxwrk) maxwrk = t;
                    }
                    {
                        INT t = m + lwork_zunmlq;
                        if (t > maxwrk) maxwrk = t;
                    }
                } else {
                    /* Path 2 - underdetermined */
                    cgebrd(m, n, A, lda, S, NULL, NULL, NULL, wkopt, -1, &iinfo);
                    lwork_zgebrd = (INT)crealf(wkopt[0]);
                    cunmbr("Q", "L", "C", m, nrhs, m, A, lda, NULL, B, ldb, wkopt, -1, &iinfo);
                    lwork_zunmbr = (INT)crealf(wkopt[0]);
                    cungbr("P", m, n, m, A, lda, NULL, wkopt, -1, &iinfo);
                    lwork_zungbr = (INT)crealf(wkopt[0]);
                    maxwrk = 2 * m + lwork_zgebrd;
                    {
                        INT t = 2 * m + lwork_zunmbr;
                        if (t > maxwrk) maxwrk = t;
                    }
                    {
                        INT t = 2 * m + lwork_zungbr;
                        if (t > maxwrk) maxwrk = t;
                    }
                    if (n * nrhs > maxwrk) maxwrk = n * nrhs;
                }
            }
            if (maxwrk < minwrk) maxwrk = minwrk;
        }
        work[0] = CMPLXF(sroundup_lwork(maxwrk), 0.0f);

        if (lwork < minwrk && !lquery) {
            *info = -12;
        }
    }

    if (*info != 0) {
        xerbla("CGELSS", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (m == 0 || n == 0) {
        *rank = 0;
        return;
    }

    /* Get machine parameters */
    eps = slamch("P");
    sfmin = slamch("S");
    smlnum = sfmin / eps;
    bignum = ONE / smlnum;

    /* Scale A if max element outside range [SMLNUM, BIGNUM] */
    anrm = clange("M", m, n, A, lda, rwork);
    iascl = 0;
    if (anrm > ZERO && anrm < smlnum) {
        clascl("G", 0, 0, anrm, smlnum, m, n, A, lda, &iinfo);
        iascl = 1;
    } else if (anrm > bignum) {
        clascl("G", 0, 0, anrm, bignum, m, n, A, lda, &iinfo);
        iascl = 2;
    } else if (anrm == ZERO) {
        claset("F", maxmn, nrhs, CZERO, CZERO, B, ldb);
        slaset("F", minmn, 1, ZERO, ZERO, S, minmn);
        *rank = 0;
        goto cleanup;
    }

    /* Scale B if max element outside range [SMLNUM, BIGNUM] */
    bnrm = clange("M", m, nrhs, B, ldb, rwork);
    ibscl = 0;
    if (bnrm > ZERO && bnrm < smlnum) {
        clascl("G", 0, 0, bnrm, smlnum, m, nrhs, B, ldb, &iinfo);
        ibscl = 1;
    } else if (bnrm > bignum) {
        clascl("G", 0, 0, bnrm, bignum, m, nrhs, B, ldb, &iinfo);
        ibscl = 2;
    }

    /* Overdetermined case */
    if (m >= n) {
        /* Path 1 - overdetermined or exactly determined */
        mm = m;
        if (m >= mnthr) {
            /* Path 1a - overdetermined, with many more rows than columns */
            mm = n;
            itau = 0;
            iwork = itau + n;

            /* Compute A=Q*R */
            cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &iinfo);

            /* Multiply B by transpose(Q) */
            cunmqr("L", "C", m, nrhs, n, A, lda, &work[itau], B, ldb,
                   &work[iwork], lwork - iwork, &iinfo);

            /* Zero out below R */
            if (n > 1) {
                claset("L", n - 1, n - 1, CZERO, CZERO, &A[1], lda);
            }
        }

        ie = 0;
        itauq = 0;
        itaup = itauq + n;
        iwork = itaup + n;

        /* Bidiagonalize R in A */
        cgebrd(mm, n, A, lda, S, &rwork[ie], &work[itauq], &work[itaup],
               &work[iwork], lwork - iwork, &iinfo);

        /* Multiply B by transpose of left bidiagonalizing vectors of R */
        cunmbr("Q", "L", "C", mm, nrhs, n, A, lda, &work[itauq],
               B, ldb, &work[iwork], lwork - iwork, &iinfo);

        /* Generate right bidiagonalizing vectors of R in A */
        cungbr("P", n, n, n, A, lda, &work[itaup], &work[iwork], lwork - iwork, &iinfo);
        irwork = ie + n;

        /* Perform bidiagonal QR iteration
         *   multiply B by transpose of left singular vectors
         *   compute right singular vectors in A */
        cbdsqr("U", n, n, 0, nrhs, S, &rwork[ie], A, lda, NULL, 1, B, ldb,
               &rwork[irwork], info);
        if (*info != 0) {
            goto cleanup;
        }

        /* Multiply B by reciprocals of singular values */
        thr = rcond * S[0];
        if (thr < ZERO) {
            thr = eps * S[0];
        }
        thr = (thr > sfmin) ? thr : sfmin;
        *rank = 0;
        for (i = 0; i < n; i++) {
            if (S[i] > thr) {
                csrscl(nrhs, S[i], &B[i], ldb);
                (*rank)++;
            } else {
                claset("F", 1, nrhs, CZERO, CZERO, &B[i], ldb);
            }
        }

        /* Multiply B by right singular vectors */
        if (lwork >= ldb * nrhs && nrhs > 1) {
            cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                        n, nrhs, n, &CONE, A, lda, B, ldb, &CZERO, work, ldb);
            clacpy("G", n, nrhs, work, ldb, B, ldb);
        } else if (nrhs > 1) {
            chunk = lwork / n;
            for (i = 0; i < nrhs; i += chunk) {
                bl = nrhs - i < chunk ? nrhs - i : chunk;
                cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                            n, bl, n, &CONE, A, lda, &B[i * ldb], ldb, &CZERO, work, n);
                clacpy("G", n, bl, work, n, &B[i * ldb], ldb);
            }
        } else if (nrhs == 1) {
            cblas_cgemv(CblasColMajor, CblasConjTrans, n, n, &CONE, A, lda, B, 1, &CZERO, work, 1);
            cblas_ccopy(n, work, 1, B, 1);
        }

    } else if (n >= mnthr && lwork >= 3 * m + m * m +
               (m > nrhs ? m : nrhs) + (n - 2 * m > 0 ? n - 2 * m : 0)) {
        /* Path 2a - underdetermined, with many more columns than rows
         * and sufficient workspace for an efficient algorithm */
        ldwork = m;
        if (lwork >= 3 * m + m * lda +
            (m > nrhs ? m : nrhs) + (n - 2 * m > 0 ? n - 2 * m : 0))
            ldwork = lda;
        itau = 0;
        iwork = m;

        /* Compute A=L*Q */
        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &iinfo);
        il = iwork;

        /* Copy L to WORK(IL), zeroing out above it */
        clacpy("L", m, m, A, lda, &work[il], ldwork);
        claset("U", m - 1, m - 1, CZERO, CZERO, &work[il + ldwork], ldwork);
        ie = 0;
        itauq = il + ldwork * m;
        itaup = itauq + m;
        iwork = itaup + m;

        /* Bidiagonalize L in WORK(IL) */
        cgebrd(m, m, &work[il], ldwork, S, &rwork[ie], &work[itauq],
               &work[itaup], &work[iwork], lwork - iwork, &iinfo);

        /* Multiply B by transpose of left bidiagonalizing vectors of L */
        cunmbr("Q", "L", "C", m, nrhs, m, &work[il], ldwork, &work[itauq],
               B, ldb, &work[iwork], lwork - iwork, &iinfo);

        /* Generate right bidiagonalizing vectors of R in WORK(IL) */
        cungbr("P", m, m, m, &work[il], ldwork, &work[itaup],
               &work[iwork], lwork - iwork, &iinfo);
        irwork = ie + m;

        /* Perform bidiagonal QR iteration,
         *   computing right singular vectors of L in WORK(IL) and
         *   multiplying B by transpose of left singular vectors */
        cbdsqr("U", m, m, 0, nrhs, S, &rwork[ie], &work[il], ldwork,
               A, lda, B, ldb, &rwork[irwork], info);
        if (*info != 0) {
            goto cleanup;
        }

        /* Multiply B by reciprocals of singular values */
        thr = rcond * S[0];
        if (thr < ZERO) {
            thr = eps * S[0];
        }
        thr = (thr > sfmin) ? thr : sfmin;
        *rank = 0;
        for (i = 0; i < m; i++) {
            if (S[i] > thr) {
                csrscl(nrhs, S[i], &B[i], ldb);
                (*rank)++;
            } else {
                claset("F", 1, nrhs, CZERO, CZERO, &B[i], ldb);
            }
        }
        iwork = il + m * ldwork;

        /* Multiply B by right singular vectors of L in WORK(IL) */
        if (lwork >= ldb * nrhs + iwork && nrhs > 1) {
            cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                        m, nrhs, m, &CONE, &work[il], ldwork, B, ldb, &CZERO, &work[iwork], ldb);
            clacpy("G", m, nrhs, &work[iwork], ldb, B, ldb);
        } else if (nrhs > 1) {
            chunk = (lwork - iwork) / m;
            for (i = 0; i < nrhs; i += chunk) {
                bl = nrhs - i < chunk ? nrhs - i : chunk;
                cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                            m, bl, m, &CONE, &work[il], ldwork, &B[i * ldb], ldb, &CZERO, &work[iwork], m);
                clacpy("G", m, bl, &work[iwork], m, &B[i * ldb], ldb);
            }
        } else if (nrhs == 1) {
            cblas_cgemv(CblasColMajor, CblasConjTrans, m, m, &CONE, &work[il], ldwork, B, 1, &CZERO, &work[iwork], 1);
            cblas_ccopy(m, &work[iwork], 1, B, 1);
        }

        /* Zero out below first M rows of B */
        claset("F", n - m, nrhs, CZERO, CZERO, &B[m], ldb);
        iwork = itau + m;

        /* Multiply transpose(Q) by B */
        cunmlq("L", "C", n, nrhs, m, A, lda, &work[itau], B, ldb,
               &work[iwork], lwork - iwork, &iinfo);

    } else {
        /* Path 2 - remaining underdetermined cases */
        ie = 0;
        itauq = 0;
        itaup = itauq + m;
        iwork = itaup + m;

        /* Bidiagonalize A */
        cgebrd(m, n, A, lda, S, &rwork[ie], &work[itauq], &work[itaup],
               &work[iwork], lwork - iwork, &iinfo);

        /* Multiply B by transpose of left bidiagonalizing vectors */
        cunmbr("Q", "L", "C", m, nrhs, n, A, lda, &work[itauq],
               B, ldb, &work[iwork], lwork - iwork, &iinfo);

        /* Generate right bidiagonalizing vectors in A */
        cungbr("P", m, n, m, A, lda, &work[itaup], &work[iwork], lwork - iwork, &iinfo);
        irwork = ie + m;

        /* Perform bidiagonal QR iteration,
         *   computing right singular vectors of A in A and
         *   multiplying B by transpose of left singular vectors */
        cbdsqr("L", m, n, 0, nrhs, S, &rwork[ie], A, lda, NULL, 1, B, ldb,
               &rwork[irwork], info);
        if (*info != 0) {
            goto cleanup;
        }

        /* Multiply B by reciprocals of singular values */
        thr = rcond * S[0];
        if (thr < ZERO) {
            thr = eps * S[0];
        }
        thr = (thr > sfmin) ? thr : sfmin;
        *rank = 0;
        for (i = 0; i < m; i++) {
            if (S[i] > thr) {
                csrscl(nrhs, S[i], &B[i], ldb);
                (*rank)++;
            } else {
                claset("F", 1, nrhs, CZERO, CZERO, &B[i], ldb);
            }
        }

        /* Multiply B by right singular vectors of A */
        if (lwork >= ldb * nrhs && nrhs > 1) {
            cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                        n, nrhs, m, &CONE, A, lda, B, ldb, &CZERO, work, ldb);
            clacpy("G", n, nrhs, work, ldb, B, ldb);
        } else if (nrhs > 1) {
            chunk = lwork / n;
            for (i = 0; i < nrhs; i += chunk) {
                bl = nrhs - i < chunk ? nrhs - i : chunk;
                cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                            n, bl, m, &CONE, A, lda, &B[i * ldb], ldb, &CZERO, work, n);
                clacpy("F", n, bl, work, n, &B[i * ldb], ldb);
            }
        } else if (nrhs == 1) {
            cblas_cgemv(CblasColMajor, CblasConjTrans, m, n, &CONE, A, lda, B, 1, &CZERO, work, 1);
            cblas_ccopy(n, work, 1, B, 1);
        }
    }

    /* Undo scaling.  The solution carries the factor of B divided by
     * the factor of A.  When both were scaled to the same end of the
     * range the constants cancel and BNRM/ANRM is applied in one step:
     * applied in two, the first step could flush or overflow an entry
     * that the second would have brought back into range. */
    if (iascl == ibscl && iascl != 0) {
        clascl("G", 0, 0, anrm, bnrm, n, nrhs, B, ldb, &iinfo);
    } else {
        if (iascl == 1) {
            clascl("G", 0, 0, anrm, smlnum, n, nrhs, B, ldb, &iinfo);
        } else if (iascl == 2) {
            clascl("G", 0, 0, anrm, bignum, n, nrhs, B, ldb, &iinfo);
        }
        if (ibscl == 1) {
            clascl("G", 0, 0, smlnum, bnrm, n, nrhs, B, ldb, &iinfo);
        } else if (ibscl == 2) {
            clascl("G", 0, 0, bignum, bnrm, n, nrhs, B, ldb, &iinfo);
        }
    }
    if (iascl == 1) {
        slascl("G", 0, 0, smlnum, anrm, minmn, 1, S, minmn, &iinfo);
    } else if (iascl == 2) {
        slascl("G", 0, 0, bignum, anrm, minmn, 1, S, minmn, &iinfo);
    }

cleanup:
    work[0] = CMPLXF(sroundup_lwork(maxwrk), 0.0f);
}
