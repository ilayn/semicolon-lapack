/**
 * @file cggev3.c
 * @brief CGGEV3 computes the eigenvalues and, optionally, the left and/or
 *        right eigenvectors for GE matrices (blocked algorithm).
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"

/**
 * CGGEV3 computes for a pair of `n`-by-`n` complex nonsymmetric matrices
 * (A,B), the generalized eigenvalues, and optionally, the left and/or
 * right generalized eigenvectors.
 *
 * A generalized eigenvalue for a pair of matrices (A,B) is a scalar
 * lambda or a ratio `alpha/beta = lambda`, such that `A - lambda*B` is
 * singular. It is usually represented as the pair (alpha,beta), as
 * there is a reasonable interpretation for `beta=0`, and even for both
 * being zero.
 *
 * The right generalized eigenvector v(j) corresponding to the
 * generalized eigenvalue lambda(j) of (A,B) satisfies
 * @rst
 * .. code-block:: text
 *
 *              A * v(j) = lambda(j) * B * v(j).
 * @endrst
 * The left generalized eigenvector u(j) corresponding to the
 * generalized eigenvalues lambda(j) of (A,B) satisfies
 * @rst
 * .. code-block:: text
 *
 *              u(j)**H * A = lambda(j) * u(j)**H * B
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
 * @param[out]    alpha  Array of dimension (`n`).
 * @param[out]    beta   Array of dimension (`n`).
 *                       On exit, `alpha[j]/beta[j]`, j=0,...,`n-1`, will be the
 *                       generalized eigenvalues.
 *                       Note: the quotients `alpha[j]/beta[j]` may easily over- or
 *                       underflow, and `beta[j]` may even be zero. Thus, the user
 *                       should avoid naively computing the ratio alpha/beta.
 *                       However, `alpha` will be always less than and usually
 *                       comparable with norm(A) in magnitude, and `beta` always less
 *                       than and usually comparable with norm(B).
 * @param[out]    VL     Array of dimension (`ldvl`, `n`).
 *                       If `jobvl='V'`, the left generalized eigenvectors u(j) are
 *                       stored one after another in the columns of `VL`, in the same
 *                       order as their eigenvalues.
 *                       Each eigenvector is scaled so the largest component has
 *                       abs(real part) + abs(imag. part) = 1.
 *                       Not referenced if `jobvl='N'`.
 * @param[in]     ldvl   The leading dimension of the matrix `VL`. `ldvl>=1`, and
 *                       if `jobvl='V'`, `ldvl>=n`.
 * @param[out]    VR     Array of dimension (`ldvr`, `n`).
 *                       If `jobvr='V'`, the right generalized eigenvectors v(j) are
 *                       stored one after another in the columns of `VR`, in the same
 *                       order as their eigenvalues.
 *                       Each eigenvector is scaled so the largest component has
 *                       abs(real part) + abs(imag. part) = 1.
 *                       Not referenced if `jobvr='N'`.
 * @param[in]     ldvr   The leading dimension of the matrix `VR`. `ldvr>=1`, and
 *                       if `jobvr='V'`, `ldvr>=n`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`. `lwork>=max(1,2*n)`.
 *                       For good performance, `lwork` must generally be larger.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork  Workspace array of dimension (`8*n`).
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info=1,...,n`:
 *                         The QZ iteration failed. No eigenvectors have been
 *                         calculated, but `alpha[j]` and `beta[j]` should be
 *                         correct for j=`info`,...,`n-1`.
 *                       - `info>n`:
 *                         - `=n+1`: other than QZ iteration failed in CLAQZ0,
 *                         - `=n+2`: error return from CTGEVC.
 */
void cggev3(const char* jobvl, const char* jobvr, const INT n,
            c64* A, const INT lda,
            c64* B, const INT ldb,
            c64* alpha, c64* beta,
            c64* VL, const INT ldvl,
            c64* VR, const INT ldvr,
            c64* work, const INT lwork,
            f32* rwork, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 CONE = CMPLXF(1.0f, 0.0f);

    INT ilascl, ilbscl, ilv, ilvl, ilvr, lquery;
    INT icols, ierr, ihi, ijobvl, ijobvr, ileft, ilo;
    INT in, iright, irows, irwrk, itau, iwrk, jc, jr, lwkopt, lwkmin;
    f32 anrm, anrmto = 0.0f, bignum, bnrm, bnrmto = 0.0f, eps, smlnum, temp;
    c64 x;
    INT ldumma[1];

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

    *info = 0;
    lquery = (lwork == -1);
    lwkmin = 1 > 2 * n ? 1 : 2 * n;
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
        *info = -11;
    } else if (ldvr < 1 || (ilvr && ldvr < n)) {
        *info = -13;
    } else if (lwork < lwkmin && !lquery) {
        *info = -15;
    }

    if (*info == 0) {
        cgeqrf(n, n, B, ldb, NULL, work, -1, &ierr);
        lwkopt = lwkmin > (n + (INT)crealf(work[0])) ?
                 lwkmin : (n + (INT)crealf(work[0]));
        cunmqr("L", "C", n, n, n, B, ldb, NULL, A, lda, work,
               -1, &ierr);
        lwkopt = lwkopt > (n + (INT)crealf(work[0])) ?
                 lwkopt : (n + (INT)crealf(work[0]));
        if (ilvl) {
            cungqr(n, n, n, VL, ldvl, NULL, work, -1, &ierr);
            lwkopt = lwkopt > (n + (INT)crealf(work[0])) ?
                     lwkopt : (n + (INT)crealf(work[0]));
        }
        if (ilv) {
            cgghd3(jobvl, jobvr, n, 0, n - 1, A, lda, B, ldb, VL,
                   ldvl, VR, ldvr, work, -1, &ierr);
            lwkopt = lwkopt > (n + (INT)crealf(work[0])) ?
                     lwkopt : (n + (INT)crealf(work[0]));
            claqz0("S", jobvl, jobvr, n, 0, n - 1, A, lda, B, ldb,
                   alpha, beta, VL, ldvl, VR, ldvr, work, -1,
                   rwork, 0, &ierr);
            lwkopt = lwkopt > (n + (INT)crealf(work[0])) ?
                     lwkopt : (n + (INT)crealf(work[0]));
        } else {
            cgghd3(jobvl, jobvr, n, 0, n - 1, A, lda, B, ldb, VL,
                   ldvl, VR, ldvr, work, -1, &ierr);
            lwkopt = lwkopt > (n + (INT)crealf(work[0])) ?
                     lwkopt : (n + (INT)crealf(work[0]));
            claqz0("E", jobvl, jobvr, n, 0, n - 1, A, lda, B, ldb,
                   alpha, beta, VL, ldvl, VR, ldvr, work, -1,
                   rwork, 0, &ierr);
            lwkopt = lwkopt > (n + (INT)crealf(work[0])) ?
                     lwkopt : (n + (INT)crealf(work[0]));
        }
        if (n == 0) {
            work[0] = CONE;
        } else {
            work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
        }
    }

    if (*info != 0) {
        xerbla("CGGEV3 ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0)
        return;

    eps = slamch("P");
    smlnum = slamch("S");
    smlnum = sqrtf(smlnum) / eps;
    bignum = ONE / smlnum;

    anrm = clange("M", n, n, A, lda, rwork);
    ilascl = 0;
    if (anrm > ZERO && anrm < smlnum) {
        anrmto = smlnum;
        ilascl = 1;
    } else if (anrm > bignum) {
        anrmto = bignum;
        ilascl = 1;
    }
    if (ilascl)
        clascl("G", 0, 0, anrm, anrmto, n, n, A, lda, &ierr);

    bnrm = clange("M", n, n, B, ldb, rwork);
    ilbscl = 0;
    if (bnrm > ZERO && bnrm < smlnum) {
        bnrmto = smlnum;
        ilbscl = 1;
    } else if (bnrm > bignum) {
        bnrmto = bignum;
        ilbscl = 1;
    }
    if (ilbscl)
        clascl("G", 0, 0, bnrm, bnrmto, n, n, B, ldb, &ierr);

    ileft = 0;
    iright = n;
    irwrk = iright + n;
    cggbal("P", n, A, lda, B, ldb, &ilo, &ihi, &rwork[ileft],
           &rwork[iright], &rwork[irwrk], &ierr);

    irows = ihi + 1 - ilo;
    if (ilv) {
        icols = n - ilo;
    } else {
        icols = irows;
    }
    itau = 0;
    iwrk = itau + irows;
    cgeqrf(irows, icols, &B[ilo + ilo * ldb], ldb,
           &work[itau], &work[iwrk], lwork - iwrk, &ierr);

    cunmqr("L", "C", irows, icols, irows,
           &B[ilo + ilo * ldb], ldb, &work[itau],
           &A[ilo + ilo * lda], lda, &work[iwrk],
           lwork - iwrk, &ierr);

    if (ilvl) {
        claset("Full", n, n, CZERO, CONE, VL, ldvl);
        if (irows > 1) {
            clacpy("L", irows - 1, irows - 1,
                   &B[(ilo + 1) + ilo * ldb], ldb,
                   &VL[(ilo + 1) + ilo * ldvl], ldvl);
        }
        cungqr(irows, irows, irows, &VL[ilo + ilo * ldvl],
               ldvl, &work[itau], &work[iwrk], lwork - iwrk, &ierr);
    }

    if (ilvr)
        claset("Full", n, n, CZERO, CONE, VR, ldvr);

    if (ilv) {
        cgghd3(jobvl, jobvr, n, ilo, ihi, A, lda, B, ldb, VL,
               ldvl, VR, ldvr, &work[iwrk], lwork - iwrk, &ierr);
    } else {
        cgghd3("N", "N", irows, 0, irows - 1, &A[ilo + ilo * lda],
               lda, &B[ilo + ilo * ldb], ldb, VL, ldvl, VR,
               ldvr, &work[iwrk], lwork - iwrk, &ierr);
    }

    iwrk = itau;
    const char* chtemp = ilv ? "S" : "E";
    claqz0(chtemp, jobvl, jobvr, n, ilo, ihi, A, lda, B, ldb,
           alpha, beta, VL, ldvl, VR, ldvr, &work[iwrk],
           lwork - iwrk, &rwork[irwrk], 0, &ierr);
    if (ierr != 0) {
        if (ierr > 0 && ierr <= n) {
            *info = ierr;
        } else if (ierr > n && ierr <= 2 * n) {
            *info = ierr - n;
        } else {
            *info = n + 1;
        }
        goto L70;
    }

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

        ctgevc(side, "B", ldumma, n, A, lda, B, ldb, VL, ldvl,
               VR, ldvr, n, &in, &work[iwrk], &rwork[irwrk],
               &ierr);
        if (ierr != 0) {
            *info = n + 2;
            goto L70;
        }

        if (ilvl) {
            cggbak("P", "L", n, ilo, ihi, &rwork[ileft],
                   &rwork[iright], n, VL, ldvl, &ierr);
            for (jc = 0; jc < n; jc++) {
                temp = ZERO;
                for (jr = 0; jr < n; jr++) {
                    x = VL[jr + jc * ldvl];
                    temp = temp > (fabsf(crealf(x)) + fabsf(cimagf(x))) ?
                           temp : (fabsf(crealf(x)) + fabsf(cimagf(x)));
                }
                if (temp < smlnum)
                    continue;
                temp = ONE / temp;
                for (jr = 0; jr < n; jr++) {
                    VL[jr + jc * ldvl] = VL[jr + jc * ldvl] * temp;
                }
            }
        }
        if (ilvr) {
            cggbak("P", "R", n, ilo, ihi, &rwork[ileft],
                   &rwork[iright], n, VR, ldvr, &ierr);
            for (jc = 0; jc < n; jc++) {
                temp = ZERO;
                for (jr = 0; jr < n; jr++) {
                    x = VR[jr + jc * ldvr];
                    temp = temp > (fabsf(crealf(x)) + fabsf(cimagf(x))) ?
                           temp : (fabsf(crealf(x)) + fabsf(cimagf(x)));
                }
                if (temp < smlnum)
                    continue;
                temp = ONE / temp;
                for (jr = 0; jr < n; jr++) {
                    VR[jr + jc * ldvr] = VR[jr + jc * ldvr] * temp;
                }
            }
        }
    }

L70:
    if (ilascl)
        clascl("G", 0, 0, anrmto, anrm, n, 1, alpha, n, &ierr);

    if (ilbscl)
        clascl("G", 0, 0, bnrmto, bnrm, n, 1, beta, n, &ierr);

    work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
    return;
}
