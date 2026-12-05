/**
 * @file sgelss.c
 * @brief SGELSS computes the minimum norm solution to a real linear least
 *        squares problem using the SVD.
 */

#include "semicolon_lapack_single.h"
#include "../include/lapack_tuning.h"
#include <math.h>
#include "semicolon_cblas.h"

/**
 * SGELSS computes the minimum norm solution to a real linear least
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
 *                       On exit, `B` is overwritten by the `n`-by-`nrhs` solution
 *                       matrix X. If `m>=n` and `rank=n`, the residual
 *                       sum-of-squares for the solution in the i-th column is given
 *                       by the sum of squares of elements `n` to `m-1` in that column.
 * @param[in]     ldb    The leading dimension of the array `B`. `ldb>=max(1,max(m,n))`.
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
 *                       `lwork>=3*min(m,n) + max(2*min(m,n), max(m,n), nrhs)`.
 *                       For good performance, `lwork` should generally be larger.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info>0`: the algorithm for computing the SVD failed to converge;
 *                         if `info=i`, i off-diagonal elements of an intermediate
 *                         bidiagonal form did not converge to zero.
 */
void sgelss(const INT m, const INT n, const INT nrhs,
            f32* restrict A, const INT lda,
            f32* restrict B, const INT ldb,
            f32* restrict S, const f32 rcond, INT* rank,
            f32* restrict work, const INT lwork,
            INT* info)
{
    INT lquery;
    INT bdspac, bl, chunk, i, iascl, ibscl, ie, il, itau, itaup, itauq;
    INT iwork, ldwork, maxmn, maxwrk, minmn, minwrk, mm, mnthr;
    INT lwork_dgeqrf, lwork_dormqr, lwork_dgebrd, lwork_dormbr, lwork_dorgbr;
    INT lwork_dgelqf, lwork_dormlq;
    f32 anrm, bignum, bnrm, eps, sfmin, smlnum, thr;
    f32 wkopt[1];
    INT iinfo;

    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    /* Test the input arguments */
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
                /* Compute space needed for SGEQRF */
                sgeqrf(m, n, A, lda, NULL, wkopt, -1, &iinfo);
                lwork_dgeqrf = (INT)wkopt[0];
                /* Compute space needed for SORMQR */
                sormqr("L", "T", m, nrhs, n, A, lda, NULL, B, ldb, wkopt, -1, &iinfo);
                lwork_dormqr = (INT)wkopt[0];
                mm = n;
                maxwrk = n + lwork_dgeqrf;
                if (n + lwork_dormqr > maxwrk) maxwrk = n + lwork_dormqr;
            }
            if (m >= n) {
                /* Path 1 - overdetermined or exactly determined */
                /* Compute workspace needed for SBDSQR */
                bdspac = 5 * n > 1 ? 5 * n : 1;
                /* Compute space needed for SGEBRD */
                sgebrd(mm, n, A, lda, S, NULL, NULL, NULL, wkopt, -1, &iinfo);
                lwork_dgebrd = (INT)wkopt[0];
                /* Compute space needed for SORMBR */
                sormbr("Q", "L", "T", mm, nrhs, n, A, lda, NULL, B, ldb, wkopt, -1, &iinfo);
                lwork_dormbr = (INT)wkopt[0];
                /* Compute space needed for SORGBR */
                sorgbr("P", n, n, n, A, lda, NULL, wkopt, -1, &iinfo);
                lwork_dorgbr = (INT)wkopt[0];
                /* Compute total workspace needed */
                if (3 * n + lwork_dgebrd > maxwrk) maxwrk = 3 * n + lwork_dgebrd;
                if (3 * n + lwork_dormbr > maxwrk) maxwrk = 3 * n + lwork_dormbr;
                if (3 * n + lwork_dorgbr > maxwrk) maxwrk = 3 * n + lwork_dorgbr;
                if (bdspac > maxwrk) maxwrk = bdspac;
                if (n * nrhs > maxwrk) maxwrk = n * nrhs;
                minwrk = 3 * n + mm;
                if (3 * n + nrhs > minwrk) minwrk = 3 * n + nrhs;
                if (bdspac > minwrk) minwrk = bdspac;
                if (maxwrk < minwrk) maxwrk = minwrk;
            }
            if (n > m) {
                /* Compute workspace needed for SBDSQR */
                bdspac = 5 * m > 1 ? 5 * m : 1;
                minwrk = 3 * m + nrhs;
                if (3 * m + n > minwrk) minwrk = 3 * m + n;
                if (bdspac > minwrk) minwrk = bdspac;
                if (n >= mnthr) {
                    /* Path 2a - underdetermined, with many more columns than rows */
                    /* Compute space needed for SGELQF */
                    sgelqf(m, n, A, lda, NULL, wkopt, -1, &iinfo);
                    lwork_dgelqf = (INT)wkopt[0];
                    /* Compute space needed for SGEBRD */
                    sgebrd(m, m, A, lda, S, NULL, NULL, NULL, wkopt, -1, &iinfo);
                    lwork_dgebrd = (INT)wkopt[0];
                    /* Compute space needed for SORMBR */
                    sormbr("Q", "L", "T", m, nrhs, n, A, lda, NULL, B, ldb, wkopt, -1, &iinfo);
                    lwork_dormbr = (INT)wkopt[0];
                    /* Compute space needed for SORGBR */
                    sorgbr("P", m, m, m, A, lda, NULL, wkopt, -1, &iinfo);
                    lwork_dorgbr = (INT)wkopt[0];
                    /* Compute space needed for SORMLQ */
                    sormlq("L", "T", n, nrhs, m, A, lda, NULL, B, ldb, wkopt, -1, &iinfo);
                    lwork_dormlq = (INT)wkopt[0];
                    /* Compute total workspace needed */
                    maxwrk = m + lwork_dgelqf;
                    if (m * m + 4 * m + lwork_dgebrd > maxwrk) maxwrk = m * m + 4 * m + lwork_dgebrd;
                    if (m * m + 4 * m + lwork_dormbr > maxwrk) maxwrk = m * m + 4 * m + lwork_dormbr;
                    if (m * m + 4 * m + lwork_dorgbr > maxwrk) maxwrk = m * m + 4 * m + lwork_dorgbr;
                    if (m * m + m + bdspac > maxwrk) maxwrk = m * m + m + bdspac;
                    if (nrhs > 1) {
                        if (m * m + m + m * nrhs > maxwrk) maxwrk = m * m + m + m * nrhs;
                    } else {
                        if (m * m + 2 * m > maxwrk) maxwrk = m * m + 2 * m;
                    }
                    if (m + lwork_dormlq > maxwrk) maxwrk = m + lwork_dormlq;
                } else {
                    /* Path 2 - underdetermined */
                    /* Compute space needed for SGEBRD */
                    sgebrd(m, n, A, lda, S, NULL, NULL, NULL, wkopt, -1, &iinfo);
                    lwork_dgebrd = (INT)wkopt[0];
                    /* Compute space needed for SORMBR */
                    sormbr("Q", "L", "T", m, nrhs, m, A, lda, NULL, B, ldb, wkopt, -1, &iinfo);
                    lwork_dormbr = (INT)wkopt[0];
                    /* Compute space needed for SORGBR */
                    sorgbr("P", m, n, m, A, lda, NULL, wkopt, -1, &iinfo);
                    lwork_dorgbr = (INT)wkopt[0];
                    maxwrk = 3 * m + lwork_dgebrd;
                    if (3 * m + lwork_dormbr > maxwrk) maxwrk = 3 * m + lwork_dormbr;
                    if (3 * m + lwork_dorgbr > maxwrk) maxwrk = 3 * m + lwork_dorgbr;
                    if (bdspac > maxwrk) maxwrk = bdspac;
                    if (n * nrhs > maxwrk) maxwrk = n * nrhs;
                }
            }
            if (maxwrk < minwrk) maxwrk = minwrk;
        }
        work[0] = sroundup_lwork(maxwrk);

        if (lwork < minwrk && !lquery) {
            *info = -12;
        }
    }

    if (*info != 0) {
        xerbla("SGELSS", -(*info));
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
    anrm = slange("M", m, n, A, lda, work);
    iascl = 0;
    if (anrm > ZERO && anrm < smlnum) {
        /* Scale matrix norm up to SMLNUM */
        slascl("G", 0, 0, anrm, smlnum, m, n, A, lda, &iinfo);
        iascl = 1;
    } else if (anrm > bignum) {
        /* Scale matrix norm down to BIGNUM */
        slascl("G", 0, 0, anrm, bignum, m, n, A, lda, &iinfo);
        iascl = 2;
    } else if (anrm == ZERO) {
        /* Matrix all zero. Return zero solution. */
        slaset("F", maxmn, nrhs, ZERO, ZERO, B, ldb);
        slaset("F", minmn, 1, ZERO, ZERO, S, minmn);
        *rank = 0;
        goto cleanup;
    }

    /* Scale B if max element outside range [SMLNUM, BIGNUM] */
    bnrm = slange("M", m, nrhs, B, ldb, work);
    ibscl = 0;
    if (bnrm > ZERO && bnrm < smlnum) {
        /* Scale matrix norm up to SMLNUM */
        slascl("G", 0, 0, bnrm, smlnum, m, nrhs, B, ldb, &iinfo);
        ibscl = 1;
    } else if (bnrm > bignum) {
        /* Scale matrix norm down to BIGNUM */
        slascl("G", 0, 0, bnrm, bignum, m, nrhs, B, ldb, &iinfo);
        ibscl = 2;
    }

    /* Overdetermined case */
    if (m >= n) {
        /* Path 1 - overdetermined or exactly determined */
        mm = m;
        mnthr = lapack_get_mnthr("GELSS", m, n);
        if (m >= mnthr) {
            /* Path 1a - overdetermined, with many more rows than columns */
            mm = n;
            itau = 0;
            iwork = itau + n;

            /* Compute A=Q*R */
            sgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &iinfo);

            /* Multiply B by transpose(Q) */
            sormqr("L", "T", m, nrhs, n, A, lda, &work[itau], B, ldb,
                   &work[iwork], lwork - iwork, &iinfo);

            /* Zero out below R */
            if (n > 1) {
                slaset("L", n - 1, n - 1, ZERO, ZERO, &A[1], lda);
            }
        }

        ie = 0;
        itauq = ie + n;
        itaup = itauq + n;
        iwork = itaup + n;

        /* Bidiagonalize R in A */
        sgebrd(mm, n, A, lda, S, &work[ie], &work[itauq], &work[itaup],
               &work[iwork], lwork - iwork, &iinfo);

        /* Multiply B by transpose of left bidiagonalizing vectors of R */
        sormbr("Q", "L", "T", mm, nrhs, n, A, lda, &work[itauq],
               B, ldb, &work[iwork], lwork - iwork, &iinfo);

        /* Generate right bidiagonalizing vectors of R in A */
        sorgbr("P", n, n, n, A, lda, &work[itaup], &work[iwork], lwork - iwork, &iinfo);
        iwork = ie + n;

        /* Perform bidiagonal QR iteration
         *   multiply B by transpose of left singular vectors
         *   compute right singular vectors in A */
        sbdsqr("U", n, n, 0, nrhs, S, &work[ie], A, lda, NULL, 1, B, ldb,
               &work[iwork], info);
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
                srscl(nrhs, S[i], &B[i], ldb);
                (*rank)++;
            } else {
                slaset("F", 1, nrhs, ZERO, ZERO, &B[i], ldb);
            }
        }

        /* Multiply B by right singular vectors */
        if (lwork >= ldb * nrhs && nrhs > 1) {
            cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                        n, nrhs, n, ONE, A, lda, B, ldb, ZERO, work, ldb);
            slacpy("G", n, nrhs, work, ldb, B, ldb);
        } else if (nrhs > 1) {
            chunk = lwork / n;
            for (i = 0; i < nrhs; i += chunk) {
                bl = nrhs - i < chunk ? nrhs - i : chunk;
                cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                            n, bl, n, ONE, A, lda, &B[i * ldb], ldb, ZERO, work, n);
                slacpy("G", n, bl, work, n, &B[i * ldb], ldb);
            }
        } else if (nrhs == 1) {
            cblas_sgemv(CblasColMajor, CblasTrans, n, n, ONE, A, lda, B, 1, ZERO, work, 1);
            cblas_scopy(n, work, 1, B, 1);
        }

    } else if (n >= lapack_get_mnthr("GELSS", m, n) && lwork >= 4 * m + m * m +
               (m > 2 * m - 4 ? m : 2 * m - 4) +
               (nrhs > n - 3 * m ? nrhs : n - 3 * m)) {
        /* Path 2a - underdetermined, with many more columns than rows
         * and sufficient workspace for an efficient algorithm */
        ldwork = m;
        INT temp1 = m > 2 * m - 4 ? m : 2 * m - 4;
        temp1 = temp1 > nrhs ? temp1 : nrhs;
        temp1 = temp1 > n - 3 * m ? temp1 : n - 3 * m;
        if (lwork >= 4 * m + m * lda + temp1) {
            if (lwork >= m * lda + m + m * nrhs) {
                ldwork = lda;
            }
        }
        itau = 0;
        iwork = m;

        /* Compute A=L*Q */
        sgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &iinfo);
        il = iwork;

        /* Copy L to WORK(IL), zeroing out above it */
        slacpy("L", m, m, A, lda, &work[il], ldwork);
        slaset("U", m - 1, m - 1, ZERO, ZERO, &work[il + ldwork], ldwork);
        ie = il + ldwork * m;
        itauq = ie + m;
        itaup = itauq + m;
        iwork = itaup + m;

        /* Bidiagonalize L in WORK(IL) */
        sgebrd(m, m, &work[il], ldwork, S, &work[ie], &work[itauq],
               &work[itaup], &work[iwork], lwork - iwork, &iinfo);

        /* Multiply B by transpose of left bidiagonalizing vectors of L */
        sormbr("Q", "L", "T", m, nrhs, m, &work[il], ldwork, &work[itauq],
               B, ldb, &work[iwork], lwork - iwork, &iinfo);

        /* Generate right bidiagonalizing vectors of R in WORK(IL) */
        sorgbr("P", m, m, m, &work[il], ldwork, &work[itaup],
               &work[iwork], lwork - iwork, &iinfo);
        iwork = ie + m;

        /* Perform bidiagonal QR iteration,
         *   computing right singular vectors of L in WORK(IL) and
         *   multiplying B by transpose of left singular vectors */
        sbdsqr("U", m, m, 0, nrhs, S, &work[ie], &work[il], ldwork,
               A, lda, B, ldb, &work[iwork], info);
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
                srscl(nrhs, S[i], &B[i], ldb);
                (*rank)++;
            } else {
                slaset("F", 1, nrhs, ZERO, ZERO, &B[i], ldb);
            }
        }
        iwork = ie;

        /* Multiply B by right singular vectors of L in WORK(IL) */
        if (lwork >= ldb * nrhs + iwork && nrhs > 1) {
            cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                        m, nrhs, m, ONE, &work[il], ldwork, B, ldb, ZERO, &work[iwork], ldb);
            slacpy("G", m, nrhs, &work[iwork], ldb, B, ldb);
        } else if (nrhs > 1) {
            chunk = (lwork - iwork) / m;
            for (i = 0; i < nrhs; i += chunk) {
                bl = nrhs - i < chunk ? nrhs - i : chunk;
                cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                            m, bl, m, ONE, &work[il], ldwork, &B[i * ldb], ldb, ZERO, &work[iwork], m);
                slacpy("G", m, bl, &work[iwork], m, &B[i * ldb], ldb);
            }
        } else if (nrhs == 1) {
            cblas_sgemv(CblasColMajor, CblasTrans, m, m, ONE, &work[il], ldwork, B, 1, ZERO, &work[iwork], 1);
            cblas_scopy(m, &work[iwork], 1, B, 1);
        }

        /* Zero out below first M rows of B */
        slaset("F", n - m, nrhs, ZERO, ZERO, &B[m], ldb);
        iwork = itau + m;

        /* Multiply transpose(Q) by B */
        sormlq("L", "T", n, nrhs, m, A, lda, &work[itau], B, ldb,
               &work[iwork], lwork - iwork, &iinfo);

    } else {
        /* Path 2 - remaining underdetermined cases */
        ie = 0;
        itauq = ie + m;
        itaup = itauq + m;
        iwork = itaup + m;

        /* Bidiagonalize A */
        sgebrd(m, n, A, lda, S, &work[ie], &work[itauq], &work[itaup],
               &work[iwork], lwork - iwork, &iinfo);

        /* Multiply B by transpose of left bidiagonalizing vectors */
        sormbr("Q", "L", "T", m, nrhs, n, A, lda, &work[itauq],
               B, ldb, &work[iwork], lwork - iwork, &iinfo);

        /* Generate right bidiagonalizing vectors in A */
        sorgbr("P", m, n, m, A, lda, &work[itaup], &work[iwork], lwork - iwork, &iinfo);
        iwork = ie + m;

        /* Perform bidiagonal QR iteration,
         *   computing right singular vectors of A in A and
         *   multiplying B by transpose of left singular vectors */
        sbdsqr("L", m, n, 0, nrhs, S, &work[ie], A, lda, NULL, 1, B, ldb,
               &work[iwork], info);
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
                srscl(nrhs, S[i], &B[i], ldb);
                (*rank)++;
            } else {
                slaset("F", 1, nrhs, ZERO, ZERO, &B[i], ldb);
            }
        }

        /* Multiply B by right singular vectors of A */
        if (lwork >= ldb * nrhs && nrhs > 1) {
            cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                        n, nrhs, m, ONE, A, lda, B, ldb, ZERO, work, ldb);
            slacpy("F", n, nrhs, work, ldb, B, ldb);
        } else if (nrhs > 1) {
            chunk = lwork / n;
            for (i = 0; i < nrhs; i += chunk) {
                bl = nrhs - i < chunk ? nrhs - i : chunk;
                cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                            n, bl, m, ONE, A, lda, &B[i * ldb], ldb, ZERO, work, n);
                slacpy("F", n, bl, work, n, &B[i * ldb], ldb);
            }
        } else if (nrhs == 1) {
            cblas_sgemv(CblasColMajor, CblasTrans, m, n, ONE, A, lda, B, 1, ZERO, work, 1);
            cblas_scopy(n, work, 1, B, 1);
        }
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
        slascl("G", 0, 0, smlnum, anrm, minmn, 1, S, minmn, &iinfo);
    } else if (iascl == 2) {
        slascl("G", 0, 0, bignum, anrm, minmn, 1, S, minmn, &iinfo);
    }

cleanup:
    work[0] = sroundup_lwork(maxwrk);
}
