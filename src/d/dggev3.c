/**
 * @file dggev3.c
 * @brief DGGEV3 computes the eigenvalues and, optionally, the left and/or
 *        right eigenvectors for GE matrices (blocked algorithm).
 */

#include "semicolon_lapack_double.h"
#include "lapack_tuning.h"
#include <math.h>
#include "semicolon_cblas.h"

/**
 * DGGEV3 computes for a pair of `n`-by-`n` real nonsymmetric matrices (A,B)
 * the generalized eigenvalues, and optionally, the left and/or right
 * generalized eigenvectors.
 *
 * A generalized eigenvalue for a pair of matrices (A,B) is a scalar
 * lambda or a ratio `alpha/beta = lambda`, such that `A - lambda*B` is
 * singular. It is usually represented as the pair (alpha,beta), as
 * there is a reasonable interpretation for `beta=0`, and even for both
 * being zero.
 *
 * The right eigenvector v(j) corresponding to the eigenvalue lambda(j)
 * of (A,B) satisfies
 * @rst
 * .. code-block:: text
 *
 *                  A * v(j) = lambda(j) * B * v(j).
 * @endrst
 * The left eigenvector u(j) corresponding to the eigenvalue lambda(j)
 * of (A,B) satisfies
 * @rst
 * .. code-block:: text
 *
 *                  u(j)**H * A  = lambda(j) * u(j)**H * B .
 * @endrst
 * where `u(j)**H` is the conjugate-transpose of u(j).
 *
 * @param[in]     jobvl
 *                       - `'N'`: do not compute the left generalized eigenvectors;
 *                       - `'V'`: compute the left generalized eigenvectors.
 * @param[in]     jobvr
 *                       - `'N'`: do not compute the right generalized eigenvectors;
 *                       - `'V'`: compute the right generalized eigenvectors.
 * @param[in]     n      The order of the matrices A, B, VL, and VR. `n>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the matrix A in the pair (A,B).
 *                       On exit, `A` has been overwritten.
 * @param[in]     lda    The leading dimension of `A`. `lda>=max(1,n)`.
 * @param[in,out] B      Array of dimension (`ldb`, `n`).
 *                       On entry, the matrix B in the pair (A,B).
 *                       On exit, `B` has been overwritten.
 * @param[in]     ldb    The leading dimension of `B`. `ldb>=max(1,n)`.
 * @param[out]    alphar Array of dimension (`n`).
 * @param[out]    alphai Array of dimension (`n`).
 * @param[out]    beta   Array of dimension (`n`).
 *                       On exit, `(alphar[j] + alphai[j]*i)/beta[j]`, j=0,...,`n-1`, will
 *                       be the generalized eigenvalues. If `alphai[j]` is zero, then
 *                       eigenvalue j is real; if positive, then eigenvalues j and
 *                       j+1 are a complex conjugate pair, with
 *                       `alphai[j+1]` negative.
 *                       Note: the quotients `alphar[j]/beta[j]` and `alphai[j]/beta[j]`
 *                       may easily over- or underflow, and `beta[j]` may even be zero.
 *                       Thus, the user should avoid naively computing the ratio
 *                       alpha/beta. However, `alphar` and `alphai` will be always less
 *                       than and usually comparable with norm(A) in magnitude, and
 *                       `beta` always less than and usually comparable with norm(B).
 * @param[out]    VL     Array of dimension (`ldvl`, `n`).
 *                       If `jobvl='V'`, the left eigenvectors u(j) are stored one
 *                       after another in the columns of `VL`, in the same order as
 *                       their eigenvalues. If eigenvalue j is real, then
 *                       `u(j) = VL[:,j]`, column j of `VL`. If eigenvalues j and
 *                       j+1 form a complex conjugate pair, then
 *                       `u(j) = VL[:,j]+i*VL[:,j+1]` and `u(j+1) = VL[:,j]-i*VL[:,j+1]`.
 *                       Each eigenvector is scaled so the largest component has
 *                       abs(real part)+abs(imag. part)=1.
 *                       Not referenced if `jobvl='N'`.
 * @param[in]     ldvl   The leading dimension of the matrix `VL`. `ldvl>=1`, and
 *                       if `jobvl='V'`, `ldvl>=n`.
 * @param[out]    VR     Array of dimension (`ldvr`, `n`).
 *                       If `jobvr='V'`, the right eigenvectors v(j) are stored one
 *                       after another in the columns of `VR`, in the same order as
 *                       their eigenvalues. If eigenvalue j is real, then
 *                       `v(j) = VR[:,j]`, column j of `VR`. If eigenvalues j and
 *                       j+1 form a complex conjugate pair, then
 *                       `v(j) = VR[:,j]+i*VR[:,j+1]` and `v(j+1) = VR[:,j]-i*VR[:,j+1]`.
 *                       Each eigenvector is scaled so the largest component has
 *                       abs(real part)+abs(imag. part)=1.
 *                       Not referenced if `jobvr='N'`.
 * @param[in]     ldvr   The leading dimension of the matrix `VR`. `ldvr>=1`, and
 *                       if `jobvr='V'`, `ldvr>=n`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`. `lwork>=max(1,8*n)`.
 *                       For good performance, `lwork` should generally be larger.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info=1,...,n`:
 *                         The QZ iteration failed. No eigenvectors have been
 *                         calculated, but `alphar[j]`, `alphai[j]`, and `beta[j]`
 *                         should be correct for j=`info`,...,`n-1`.
 *                       - `info>n`:
 *                         - `=n+1`: other than QZ iteration failed in DLAQZ0.
 *                         - `=n+2`: error return from DTGEVC.
 */
void dggev3(const char* jobvl, const char* jobvr, const INT n,
            f64* restrict A, const INT lda,
            f64* restrict B, const INT ldb,
            f64* restrict alphar, f64* restrict alphai,
            f64* restrict beta,
            f64* restrict VL, const INT ldvl,
            f64* restrict VR, const INT ldvr,
            f64* restrict work, const INT lwork, INT* info)
{
    const f64 ZERO = 0.0;
    const f64 ONE = 1.0;

    INT ilascl, ilbscl, ilv, ilvl, ilvr, lquery;
    INT icols, ierr, ihi, ijobvl, ijobvr, ileft, ilo;
    INT in, iright, irows, itau, iwrk, jc, jr, lwkopt, lwkmin;
    f64 anrm, anrmto = 0.0, bignum, bnrm, bnrmto = 0.0, eps, smlnum, temp;
    INT ldumma[1];

    /* Decode the input arguments */
    if (jobvl[0] == 'N' || jobvl[0] == 'n') {
        ijobvl = 1;
        ilvl = 0;
    } else if (jobvl[0] == 'V' || jobvl[0] == 'v') {
        ijobvl = 2;
        ilvl = 1;
    } else {
        ijobvl = -1;
        ilvl = 0;
    }

    if (jobvr[0] == 'N' || jobvr[0] == 'n') {
        ijobvr = 1;
        ilvr = 0;
    } else if (jobvr[0] == 'V' || jobvr[0] == 'v') {
        ijobvr = 2;
        ilvr = 1;
    } else {
        ijobvr = -1;
        ilvr = 0;
    }
    ilv = ilvl || ilvr;

    /* Test the input arguments */
    *info = 0;
    lquery = (lwork == -1);
    lwkmin = 1 > 8 * n ? 1 : 8 * n;
    if (ijobvl <= 0) {
        *info = -1;
    } else if (ijobvr <= 0) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -5;
    } else if (ldb < (1 > n ? 1 : n)) {
        *info = -7;
    } else if (ldvl < 1 || (ilvl && ldvl < n)) {
        *info = -12;
    } else if (ldvr < 1 || (ilvr && ldvr < n)) {
        *info = -14;
    } else if (lwork < lwkmin && !lquery) {
        *info = -16;
    }

    /* Compute workspace */
    if (*info == 0) {
        dgeqrf(n, n, B, ldb, NULL, work, -1, &ierr);
        lwkopt = lwkmin > (3 * n + (INT)work[0]) ? lwkmin : (3 * n + (INT)work[0]);
        dormqr("L", "T", n, n, n, B, ldb, NULL, A, lda, work, -1, &ierr);
        lwkopt = lwkopt > (3 * n + (INT)work[0]) ? lwkopt : (3 * n + (INT)work[0]);
        if (ilvl) {
            dorgqr(n, n, n, VL, ldvl, NULL, work, -1, &ierr);
            lwkopt = lwkopt > (3 * n + (INT)work[0]) ? lwkopt : (3 * n + (INT)work[0]);
        }
        if (ilv) {
            dgghd3(jobvl, jobvr, n, 0, n - 1, A, lda, B, ldb, VL, ldvl,
                   VR, ldvr, work, -1, &ierr);
            lwkopt = lwkopt > (3 * n + (INT)work[0]) ? lwkopt : (3 * n + (INT)work[0]);
            dlaqz0("S", jobvl, jobvr, n, 0, n - 1, A, lda, B, ldb,
                   alphar, alphai, beta, VL, ldvl, VR, ldvr,
                   work, -1, 0, &ierr);
            lwkopt = lwkopt > (2 * n + (INT)work[0]) ? lwkopt : (2 * n + (INT)work[0]);
        } else {
            dgghd3("N", "N", n, 0, n - 1, A, lda, B, ldb, VL, ldvl,
                   VR, ldvr, work, -1, &ierr);
            lwkopt = lwkopt > (3 * n + (INT)work[0]) ? lwkopt : (3 * n + (INT)work[0]);
            dlaqz0("E", jobvl, jobvr, n, 0, n - 1, A, lda, B, ldb,
                   alphar, alphai, beta, VL, ldvl, VR, ldvr,
                   work, -1, 0, &ierr);
            lwkopt = lwkopt > (2 * n + (INT)work[0]) ? lwkopt : (2 * n + (INT)work[0]);
        }
        if (n == 0) {
            work[0] = 1;
        } else {
            work[0] = (f64)lwkopt;
        }
    }

    if (*info != 0) {
        xerbla("DGGEV3 ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (n == 0)
        return;

    /* Get machine constants */
    eps = dlamch("P");
    smlnum = dlamch("S");
    smlnum = sqrt(smlnum) / eps;
    bignum = ONE / smlnum;

    /* Scale A if max element outside range [SMLNUM,BIGNUM] */
    anrm = dlange("M", n, n, A, lda, work);
    ilascl = 0;
    if (anrm > ZERO && anrm < smlnum) {
        anrmto = smlnum;
        ilascl = 1;
    } else if (anrm > bignum) {
        anrmto = bignum;
        ilascl = 1;
    }
    if (ilascl)
        dlascl("G", 0, 0, anrm, anrmto, n, n, A, lda, &ierr);

    /* Scale B if max element outside range [SMLNUM,BIGNUM] */
    bnrm = dlange("M", n, n, B, ldb, work);
    ilbscl = 0;
    if (bnrm > ZERO && bnrm < smlnum) {
        bnrmto = smlnum;
        ilbscl = 1;
    } else if (bnrm > bignum) {
        bnrmto = bignum;
        ilbscl = 1;
    }
    if (ilbscl)
        dlascl("G", 0, 0, bnrm, bnrmto, n, n, B, ldb, &ierr);

    /* Permute the matrices A, B to isolate eigenvalues if possible */
    ileft = 0;
    iright = n;
    iwrk = iright + n;
    dggbal("P", n, A, lda, B, ldb, &ilo, &ihi, &work[ileft],
           &work[iright], &work[iwrk], &ierr);

    /* Reduce B to triangular form (QR decomposition of B) */
    irows = ihi + 1 - ilo;
    if (ilv) {
        icols = n - ilo;
    } else {
        icols = irows;
    }
    itau = iwrk;
    iwrk = itau + irows;
    dgeqrf(irows, icols, &B[ilo + ilo * ldb], ldb, &work[itau],
           &work[iwrk], lwork - iwrk, &ierr);

    /* Apply the orthogonal transformation to matrix A */
    dormqr("L", "T", irows, icols, irows, &B[ilo + ilo * ldb], ldb,
           &work[itau], &A[ilo + ilo * lda], lda, &work[iwrk],
           lwork - iwrk, &ierr);

    /* Initialize VL */
    if (ilvl) {
        dlaset("Full", n, n, ZERO, ONE, VL, ldvl);
        if (irows > 1) {
            dlacpy("L", irows - 1, irows - 1, &B[(ilo + 1) + ilo * ldb], ldb,
                   &VL[(ilo + 1) + ilo * ldvl], ldvl);
        }
        dorgqr(irows, irows, irows, &VL[ilo + ilo * ldvl], ldvl,
               &work[itau], &work[iwrk], lwork - iwrk, &ierr);
    }

    /* Initialize VR */
    if (ilvr)
        dlaset("Full", n, n, ZERO, ONE, VR, ldvr);

    /* Reduce to generalized Hessenberg form */
    if (ilv) {
        /* Eigenvectors requested -- work on whole matrix. */
        dgghd3(jobvl, jobvr, n, ilo, ihi, A, lda, B, ldb, VL,
               ldvl, VR, ldvr, &work[iwrk], lwork - iwrk, &ierr);
    } else {
        dgghd3("N", "N", irows, 0, irows - 1, &A[ilo + ilo * lda], lda,
               &B[ilo + ilo * ldb], ldb, VL, ldvl, VR, ldvr,
               &work[iwrk], lwork - iwrk, &ierr);
    }

    /* Perform QZ algorithm (Compute eigenvalues, and optionally, the
       Schur forms and Schur vectors) */
    iwrk = itau;
    const char* chtemp = ilv ? "S" : "E";
    dlaqz0(chtemp, jobvl, jobvr, n, ilo, ihi, A, lda, B, ldb,
           alphar, alphai, beta, VL, ldvl, VR, ldvr,
           &work[iwrk], lwork - iwrk, 0, &ierr);
    if (ierr != 0) {
        if (ierr > 0 && ierr <= n) {
            *info = ierr;
        } else if (ierr > n && ierr <= 2 * n) {
            *info = ierr - n;
        } else {
            *info = n + 1;
        }
        goto L110;
    }

    /* Compute Eigenvectors */
    if (ilv) {
        const char* side;
        if (ilvl) {
            if (ilvr) {
                side = "B";
            } else {
                side = "L";
            }
        } else {
            side = "R";
        }
        dtgevc(side, "B", ldumma, n, A, lda, B, ldb, VL, ldvl,
               VR, ldvr, n, &in, &work[iwrk], &ierr);
        if (ierr != 0) {
            *info = n + 2;
            goto L110;
        }

        /* Undo balancing on VL and VR and normalization */
        if (ilvl) {
            dggbak("P", "L", n, ilo, ihi, &work[ileft],
                   &work[iright], n, VL, ldvl, &ierr);
            for (jc = 0; jc < n; jc++) {
                if (alphai[jc] < ZERO)
                    continue;
                temp = ZERO;
                if (alphai[jc] == ZERO) {
                    for (jr = 0; jr < n; jr++) {
                        temp = temp > fabs(VL[jr + jc * ldvl]) ?
                               temp : fabs(VL[jr + jc * ldvl]);
                    }
                } else {
                    for (jr = 0; jr < n; jr++) {
                        temp = temp > (fabs(VL[jr + jc * ldvl]) +
                                       fabs(VL[jr + (jc + 1) * ldvl])) ?
                               temp : (fabs(VL[jr + jc * ldvl]) +
                                       fabs(VL[jr + (jc + 1) * ldvl]));
                    }
                }
                if (temp < smlnum)
                    continue;
                temp = ONE / temp;
                if (alphai[jc] == ZERO) {
                    for (jr = 0; jr < n; jr++) {
                        VL[jr + jc * ldvl] = VL[jr + jc * ldvl] * temp;
                    }
                } else {
                    for (jr = 0; jr < n; jr++) {
                        VL[jr + jc * ldvl] = VL[jr + jc * ldvl] * temp;
                        VL[jr + (jc + 1) * ldvl] = VL[jr + (jc + 1) * ldvl] * temp;
                    }
                }
            }
        }
        if (ilvr) {
            dggbak("P", "R", n, ilo, ihi, &work[ileft],
                   &work[iright], n, VR, ldvr, &ierr);
            for (jc = 0; jc < n; jc++) {
                if (alphai[jc] < ZERO)
                    continue;
                temp = ZERO;
                if (alphai[jc] == ZERO) {
                    for (jr = 0; jr < n; jr++) {
                        temp = temp > fabs(VR[jr + jc * ldvr]) ?
                               temp : fabs(VR[jr + jc * ldvr]);
                    }
                } else {
                    for (jr = 0; jr < n; jr++) {
                        temp = temp > (fabs(VR[jr + jc * ldvr]) +
                                       fabs(VR[jr + (jc + 1) * ldvr])) ?
                               temp : (fabs(VR[jr + jc * ldvr]) +
                                       fabs(VR[jr + (jc + 1) * ldvr]));
                    }
                }
                if (temp < smlnum)
                    continue;
                temp = ONE / temp;
                if (alphai[jc] == ZERO) {
                    for (jr = 0; jr < n; jr++) {
                        VR[jr + jc * ldvr] = VR[jr + jc * ldvr] * temp;
                    }
                } else {
                    for (jr = 0; jr < n; jr++) {
                        VR[jr + jc * ldvr] = VR[jr + jc * ldvr] * temp;
                        VR[jr + (jc + 1) * ldvr] = VR[jr + (jc + 1) * ldvr] * temp;
                    }
                }
            }
        }

        /* End of eigenvector calculation */
    }

    /* Undo scaling if necessary */
L110:
    if (ilascl) {
        dlascl("G", 0, 0, anrmto, anrm, n, 1, alphar, n, &ierr);
        dlascl("G", 0, 0, anrmto, anrm, n, 1, alphai, n, &ierr);
    }

    if (ilbscl) {
        dlascl("G", 0, 0, bnrmto, bnrm, n, 1, beta, n, &ierr);
    }

    work[0] = (f64)lwkopt;
    return;
}
