/**
 * @file sgelsd.c
 * @brief SGELSD computes the minimum norm solution to a real linear least
 *        squares problem using the SVD with divide and conquer.
 */

#include "semicolon_lapack_single.h"
#include "../include/lapack_tuning.h"
#include <math.h>
#include "semicolon_cblas.h"

/* SMLSIZ = ILAENV(9, 'SGELSD', ...) = 25 */
#define SMLSIZ LAPACK_SMLSIZ

/**
 * SGELSD computes the minimum-norm solution to a real linear least
 * squares problem:
 * @rst
 * .. code-block:: text
 *
 *     minimize 2-norm(| b - A*x |)
 * @endrst
 * using the singular value decomposition (SVD) of A. A is an `m`-by-`n`
 * matrix which may be rank-deficient.
 *
 * Several right hand side vectors b and solution vectors x can be
 * handled in a single call; they are stored as the columns of the
 * `m`-by-`nrhs` right hand side matrix B and the `n`-by-`nrhs` solution
 * matrix X.
 *
 * The problem is solved in three steps:
 * 1. Reduce the coefficient matrix A to bidiagonal form with
 *    Householder transformations, reducing the original problem
 *    into a "bidiagonal least squares problem" (BLS)
 * 2. Solve the BLS using a divide and conquer approach.
 * 3. Apply back all the Householder transformations to solve
 *    the original least squares problem.
 *
 * The effective rank of A is determined by treating as zero those
 * singular values which are less than `rcond` times the largest singular
 * value.
 *
 * @param[in]     m      The number of rows of `A`. `m>=0`.
 * @param[in]     n      The number of columns of `A`. `n>=0`.
 * @param[in]     nrhs   The number of right hand sides, i.e., the number of columns
 *                       of the matrices B and X. `nrhs>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the `m`-by-`n` matrix `A`.
 *                       On exit, `A` has been destroyed.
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
 *                       If `rcond<=0` or `rcond>=1`, machine precision is used instead.
 * @param[out]    rank   The effective rank of `A`, i.e., the number of singular values
 *                       which are greater than `rcond*S[0]`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`. `lwork` must be at least 1.
 *                       The exact minimum amount of workspace needed depends on `m`,
 *                       `n` and `nrhs`. As long as `lwork` is at least
 *                       `12*n + 2*n*SMLSIZ + 8*n*NLVL + n*nrhs + (SMLSIZ+1)**2`,
 *                       if `m` is greater than or equal to `n` or
 *                       `12*m + 2*m*SMLSIZ + 8*m*NLVL + m*nrhs + (SMLSIZ+1)**2`,
 *                       if `m` is less than `n`, the code will execute correctly.
 *                       SMLSIZ is returned by ILAENV and is equal to the maximum
 *                       size of the subproblems at the bottom of the computation
 *                       tree (usually about 25), and
 *                       `NLVL = max(0, int(log_2(min(m,n)/(SMLSIZ+1))) + 1)`.
 *                       For good performance, `lwork` should generally be larger.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    iwork  Array of dimension (`max(1,liwork)`).
 *                       `liwork>=max(1, 3*minmn*NLVL + 11*minmn)`,
 *                       where `minmn = min(m,n)`.
 *                       On exit, if `info=0`, `iwork[0]` returns the minimum `liwork`.
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                         `info=-4` if `A` contains a NaN or an infinity;
 *                         XERBLA is not called in that case.
 *                       - `info>0`: the algorithm for computing the SVD failed to converge;
 *                         if `info=i`, i off-diagonal elements of an intermediate
 *                         bidiagonal form did not converge to zero.
 */
void sgelsd(const INT m, const INT n, const INT nrhs,
            f32* restrict A, const INT lda,
            f32* restrict B, const INT ldb,
            f32* restrict S, const f32 rcond, INT* rank,
            f32* restrict work, const INT lwork,
            INT* restrict iwork, INT* info)
{
    INT lquery;
    INT iascl, ibscl, ie, il, itau, itaup, itauq, ldwork, liwork;
    INT maxmn, maxwrk, minmn, minwrk, mm, mnthr, nlvl, nwork, smlsiz, wlalsd;
    f32 anrm, bignum, bnrm, eps, sfmin, smlnum;
    INT iinfo;
    INT nb;

    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 TWO = 2.0f;

    /* Test the input arguments */
    *info = 0;
    minmn = m < n ? m : n;
    maxmn = m > n ? m : n;
    mnthr = lapack_get_mnthr("GELSD", m, n);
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

    smlsiz = SMLSIZ;

    /* Compute workspace.
     * (Note: Comments in the code beginning "Workspace:" describe the
     * minimal amount of workspace needed at that point in the code,
     * as well as the preferred amount for good performance.
     * NB refers to the optimal block size for the immediately
     * following subroutine, as returned by ILAENV.) */
    minwrk = 1;
    liwork = 1;
    if (minmn > 0) {
        minmn = minmn > 1 ? minmn : 1;
    }
    nlvl = (INT)(logf((f32)minmn / (f32)(smlsiz + 1)) / logf(TWO)) + 1;
    if (nlvl < 0) nlvl = 0;

    if (*info == 0) {
        maxwrk = 1;
        liwork = 3 * minmn * nlvl + 11 * minmn;
        mm = m;
        if (m >= n && m >= mnthr) {
            /* Path 1a - overdetermined, with many more rows than columns */
            mm = n;
            nb = lapack_get_nb("GEQRF");
            maxwrk = n + n * nb;
            nb = lapack_get_nb("ORMQR");
            if (n + nrhs * nb > maxwrk) maxwrk = n + nrhs * nb;
        }
        if (m >= n) {
            /* Path 1 - overdetermined or exactly determined */
            nb = lapack_get_nb("GEBRD");
            if (3 * n + (mm + n) * nb > maxwrk) maxwrk = 3 * n + (mm + n) * nb;
            nb = lapack_get_nb("ORMBR");
            if (3 * n + nrhs * nb > maxwrk) maxwrk = 3 * n + nrhs * nb;
            if (3 * n + (n - 1) * nb > maxwrk) maxwrk = 3 * n + (n - 1) * nb;
            wlalsd = 9 * n + 2 * n * smlsiz + 8 * n * nlvl + n * nrhs + (smlsiz + 1) * (smlsiz + 1);
            if (3 * n + wlalsd > maxwrk) maxwrk = 3 * n + wlalsd;
            minwrk = 3 * n + mm;
            if (3 * n + nrhs > minwrk) minwrk = 3 * n + nrhs;
            if (3 * n + wlalsd > minwrk) minwrk = 3 * n + wlalsd;
        }
        if (n > m) {
            wlalsd = 9 * m + 2 * m * smlsiz + 8 * m * nlvl + m * nrhs + (smlsiz + 1) * (smlsiz + 1);
            if (n >= mnthr) {
                /* Path 2a - underdetermined, with many more columns than rows */
                nb = lapack_get_nb("GELQF");
                maxwrk = m + m * nb;
                nb = lapack_get_nb("GEBRD");
                if (m * m + 4 * m + 2 * m * nb > maxwrk) maxwrk = m * m + 4 * m + 2 * m * nb;
                nb = lapack_get_nb("ORMBR");
                if (m * m + 4 * m + nrhs * nb > maxwrk) maxwrk = m * m + 4 * m + nrhs * nb;
                if (m * m + 4 * m + (m - 1) * nb > maxwrk) maxwrk = m * m + 4 * m + (m - 1) * nb;
                if (nrhs > 1) {
                    if (m * m + m + m * nrhs > maxwrk) maxwrk = m * m + m + m * nrhs;
                } else {
                    if (m * m + 2 * m > maxwrk) maxwrk = m * m + 2 * m;
                }
                nb = lapack_get_nb("ORMLQ");
                if (m + nrhs * nb > maxwrk) maxwrk = m + nrhs * nb;
                if (m * m + 4 * m + wlalsd > maxwrk) maxwrk = m * m + 4 * m + wlalsd;
                /* XXX: Ensure the Path 2a case below is triggered.  The workspace
                 * calculation should use queries for all routines eventually. */
                INT temp = m > 2 * m - 4 ? m : 2 * m - 4;
                temp = temp > nrhs ? temp : nrhs;
                temp = temp > n - 3 * m ? temp : n - 3 * m;
                if (4 * m + m * m + temp > maxwrk) maxwrk = 4 * m + m * m + temp;
            } else {
                /* Path 2 - remaining underdetermined cases */
                nb = lapack_get_nb("GEBRD");
                maxwrk = 3 * m + (n + m) * nb;
                nb = lapack_get_nb("ORMBR");
                if (3 * m + nrhs * nb > maxwrk) maxwrk = 3 * m + nrhs * nb;
                if (3 * m + m * nb > maxwrk) maxwrk = 3 * m + m * nb;
                if (3 * m + wlalsd > maxwrk) maxwrk = 3 * m + wlalsd;
            }
            minwrk = 3 * m + nrhs;
            if (3 * m + m > minwrk) minwrk = 3 * m + m;
            if (3 * m + wlalsd > minwrk) minwrk = 3 * m + wlalsd;
        }
        if (minwrk > maxwrk) minwrk = maxwrk;
        work[0] = sroundup_lwork(maxwrk);
        iwork[0] = liwork;

        if (lwork < minwrk && !lquery) {
            *info = -12;
        }
    }

    if (*info != 0) {
        xerbla("SGELSD", -(*info));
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

    /* Scale A if max entry outside range [SMLNUM, BIGNUM] */
    anrm = slange("M", m, n, A, lda, work);
    if (sisnan(anrm) || anrm > slamch("O")) {
        *info = -4;
        return;
    }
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
        slaset("F", minmn, 1, ZERO, ZERO, S, 1);
        *rank = 0;
        goto cleanup;
    }

    /* Scale B if max entry outside range [SMLNUM, BIGNUM] */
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

    /* If M < N make sure certain entries of B are zero */
    if (m < n) {
        slaset("F", n - m, nrhs, ZERO, ZERO, &B[m], ldb);
    }

    /* Overdetermined case */
    if (m >= n) {
        /* Path 1 - overdetermined or exactly determined */
        mm = m;
        if (m >= mnthr) {
            /* Path 1a - overdetermined, with many more rows than columns */
            mm = n;
            itau = 0;
            nwork = itau + n;

            /* Compute A=Q*R.
             * (Workspace: need 2*N, prefer N+N*NB) */
            sgeqrf(m, n, A, lda, &work[itau], &work[nwork], lwork - nwork, &iinfo);

            /* Multiply B by transpose(Q).
             * (Workspace: need N+NRHS, prefer N+NRHS*NB) */
            sormqr("L", "T", m, nrhs, n, A, lda, &work[itau], B, ldb,
                   &work[nwork], lwork - nwork, &iinfo);

            /* Zero out below R */
            if (n > 1) {
                slaset("L", n - 1, n - 1, ZERO, ZERO, &A[1], lda);
            }
        }

        ie = 0;
        itauq = ie + n;
        itaup = itauq + n;
        nwork = itaup + n;

        /* Bidiagonalize R in A.
         * (Workspace: need 3*N+MM, prefer 3*N+(MM+N)*NB) */
        sgebrd(mm, n, A, lda, S, &work[ie], &work[itauq], &work[itaup],
               &work[nwork], lwork - nwork, &iinfo);

        /* Multiply B by transpose of left bidiagonalizing vectors of R.
         * (Workspace: need 3*N+NRHS, prefer 3*N+NRHS*NB) */
        sormbr("Q", "L", "T", mm, nrhs, n, A, lda, &work[itauq],
               B, ldb, &work[nwork], lwork - nwork, &iinfo);

        /* Solve the bidiagonal least squares problem */
        slalsd("U", smlsiz, n, nrhs, S, &work[ie], B, ldb, rcond, rank,
               &work[nwork], iwork, info);
        if (*info != 0) {
            goto cleanup;
        }

        /* Multiply B by right bidiagonalizing vectors of R */
        sormbr("P", "L", "N", n, nrhs, n, A, lda, &work[itaup],
               B, ldb, &work[nwork], lwork - nwork, &iinfo);

    } else if (n >= mnthr && lwork >= 4 * m + m * m +
               (m > 2 * m - 4 ? m : 2 * m - 4) +
               (nrhs > n - 3 * m ? nrhs : n - 3 * m)) {
        /* Path 2a - underdetermined, with many more columns than rows
         * and sufficient workspace for an efficient algorithm */
        ldwork = m;
        INT temp = m > 2 * m - 4 ? m : 2 * m - 4;
        temp = temp > nrhs ? temp : nrhs;
        temp = temp > n - 3 * m ? temp : n - 3 * m;
        wlalsd = 9 * m + 2 * m * smlsiz + 8 * m * nlvl + m * nrhs + (smlsiz + 1) * (smlsiz + 1);
        if (lwork >= 4 * m + m * lda + temp) {
            if (lwork >= m * lda + m + m * nrhs) {
                if (lwork >= 4 * m + m * lda + wlalsd) {
                    ldwork = lda;
                }
            }
        }
        itau = 0;
        nwork = m;

        /* Compute A=L*Q.
         * (Workspace: need 2*M, prefer M+M*NB) */
        sgelqf(m, n, A, lda, &work[itau], &work[nwork], lwork - nwork, &iinfo);
        il = nwork;

        /* Copy L to WORK(IL), zeroing out above its diagonal */
        slacpy("L", m, m, A, lda, &work[il], ldwork);
        slaset("U", m - 1, m - 1, ZERO, ZERO, &work[il + ldwork], ldwork);
        ie = il + ldwork * m;
        itauq = ie + m;
        itaup = itauq + m;
        nwork = itaup + m;

        /* Bidiagonalize L in WORK(IL).
         * (Workspace: need M*M+5*M, prefer M*M+4*M+2*M*NB) */
        sgebrd(m, m, &work[il], ldwork, S, &work[ie], &work[itauq],
               &work[itaup], &work[nwork], lwork - nwork, &iinfo);

        /* Multiply B by transpose of left bidiagonalizing vectors of L.
         * (Workspace: need M*M+4*M+NRHS, prefer M*M+4*M+NRHS*NB) */
        sormbr("Q", "L", "T", m, nrhs, m, &work[il], ldwork, &work[itauq],
               B, ldb, &work[nwork], lwork - nwork, &iinfo);

        /* Solve the bidiagonal least squares problem */
        slalsd("U", smlsiz, m, nrhs, S, &work[ie], B, ldb, rcond, rank,
               &work[nwork], iwork, info);
        if (*info != 0) {
            goto cleanup;
        }

        /* Multiply B by right bidiagonalizing vectors of L */
        sormbr("P", "L", "N", m, nrhs, m, &work[il], ldwork, &work[itaup],
               B, ldb, &work[nwork], lwork - nwork, &iinfo);

        /* Zero out below first M rows of B */
        slaset("F", n - m, nrhs, ZERO, ZERO, &B[m], ldb);
        nwork = itau + m;

        /* Multiply transpose(Q) by B.
         * (Workspace: need M+NRHS, prefer M+NRHS*NB) */
        sormlq("L", "T", n, nrhs, m, A, lda, &work[itau], B, ldb,
               &work[nwork], lwork - nwork, &iinfo);

    } else {
        /* Path 2 - remaining underdetermined cases */
        ie = 0;
        itauq = ie + m;
        itaup = itauq + m;
        nwork = itaup + m;

        /* Bidiagonalize A.
         * (Workspace: need 3*M+N, prefer 3*M+(M+N)*NB) */
        sgebrd(m, n, A, lda, S, &work[ie], &work[itauq], &work[itaup],
               &work[nwork], lwork - nwork, &iinfo);

        /* Multiply B by transpose of left bidiagonalizing vectors.
         * (Workspace: need 3*M+NRHS, prefer 3*M+NRHS*NB) */
        sormbr("Q", "L", "T", m, nrhs, n, A, lda, &work[itauq],
               B, ldb, &work[nwork], lwork - nwork, &iinfo);

        /* Solve the bidiagonal least squares problem */
        slalsd("L", smlsiz, m, nrhs, S, &work[ie], B, ldb, rcond, rank,
               &work[nwork], iwork, info);
        if (*info != 0) {
            goto cleanup;
        }

        /* Multiply B by right bidiagonalizing vectors of A */
        sormbr("P", "L", "N", n, nrhs, m, A, lda, &work[itaup],
               B, ldb, &work[nwork], lwork - nwork, &iinfo);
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
    iwork[0] = liwork;
}
