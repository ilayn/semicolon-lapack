/**
 * @file sgeevx.c
 * @brief SGEEVX computes eigenvalues, eigenvectors, and condition numbers.
 */

#include "semicolon_lapack_single.h"
#include "lapack_tuning.h"
#include <math.h>
#include "semicolon_cblas.h"

/**
 * SGEEVX computes for an `n`-by-`n` real nonsymmetric matrix A, the
 * eigenvalues and, optionally, the left and/or right eigenvectors.
 *
 * Optionally also, it computes a balancing transformation to improve
 * the conditioning of the eigenvalues and eigenvectors (`ilo`, `ihi`,
 * `scale`, and `abnrm`), reciprocal condition numbers for the eigenvalues
 * (`rconde`), and reciprocal condition numbers for the right
 * eigenvectors (`rcondv`).
 *
 * The right eigenvector v(j) of A satisfies
 * @rst
 * .. code-block:: text
 *
 *                  A * v(j) = lambda(j) * v(j)
 * @endrst
 * where lambda(j) is its eigenvalue.
 * The left eigenvector u(j) of A satisfies
 * @rst
 * .. code-block:: text
 *
 *               u(j)**H * A = lambda(j) * u(j)**H
 * @endrst
 * where `u(j)**H` denotes the conjugate-transpose of u(j).
 *
 * The computed eigenvectors are normalized to have Euclidean norm
 * equal to 1 and largest component real.
 *
 * Balancing a matrix means permuting the rows and columns to make it
 * more nearly upper triangular, and applying a diagonal similarity
 * transformation `D * A * D**(-1)`, where D is a diagonal matrix, to
 * make its rows and columns closer in norm and the condition numbers
 * of its eigenvalues and eigenvectors smaller. The computed
 * reciprocal condition numbers correspond to the balanced matrix.
 * Permuting rows and columns will not change the condition numbers
 * (in exact arithmetic) but diagonal scaling will. For further
 * explanation of balancing, see section 4.10.2 of the LAPACK
 * Users' Guide.
 *
 * @param[in]     balanc Indicates how the input matrix should be diagonally scaled
 *                       and/or permuted to improve the conditioning of its
 *                       eigenvalues.
 *                       - `'N'`: Do not diagonally scale or permute;
 *                       - `'P'`: Perform permutations to make the matrix more nearly
 *                         upper triangular. Do not diagonally scale;
 *                       - `'S'`: Diagonally scale the matrix, i.e. replace A by
 *                         `D*A*D**(-1)`, where D is a diagonal matrix chosen
 *                         to make the rows and columns of A more equal in
 *                         norm. Do not permute;
 *                       - `'B'`: Both diagonally scale and permute A.
 *                       .
 *                       Computed reciprocal condition numbers will be for the matrix
 *                       after balancing and/or permuting. Permuting does not change
 *                       condition numbers (in exact arithmetic), but balancing does.
 * @param[in]     jobvl
 *                       - `'N'`: left eigenvectors of A are not computed;
 *                       - `'V'`: left eigenvectors of A are computed.
 *                       .
 *                       If `sense='E'` or `'B'`, `jobvl` must be `'V'`.
 * @param[in]     jobvr
 *                       - `'N'`: right eigenvectors of A are not computed;
 *                       - `'V'`: right eigenvectors of A are computed.
 *                       .
 *                       If `sense='E'` or `'B'`, `jobvr` must be `'V'`.
 * @param[in]     sense  Determines which reciprocal condition numbers are computed.
 *                       - `'N'`: None are computed;
 *                       - `'E'`: Computed for eigenvalues only;
 *                       - `'V'`: Computed for right eigenvectors only;
 *                       - `'B'`: Computed for eigenvalues and right eigenvectors.
 *                       .
 *                       If `sense='E'` or `'B'`, both left and right eigenvectors
 *                       must also be computed (`jobvl='V'` and `jobvr='V'`).
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the `n`-by-`n` matrix A.
 *                       On exit, `A` has been overwritten. If `jobvl='V'` or
 *                       `jobvr='V'`, `A` contains the real Schur form of the balanced
 *                       version of the input matrix A.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[out]    wr     Array of dimension (`n`).
 * @param[out]    wi     Array of dimension (`n`).
 *                       `wr` and `wi` contain the real and imaginary parts,
 *                       respectively, of the computed eigenvalues. Complex
 *                       conjugate pairs of eigenvalues will appear consecutively
 *                       with the eigenvalue having the positive imaginary part
 *                       first.
 * @param[out]    VL     Array of dimension (`ldvl`, `n`).
 *                       If `jobvl='V'`, the left eigenvectors u(j) are stored one
 *                       after another in the columns of `VL`, in the same order
 *                       as their eigenvalues.
 *                       If `jobvl='N'`, `VL` is not referenced.
 *                       If eigenvalue j is real, then `u(j) = VL[:,j]`,
 *                       column j of `VL`.
 *                       If eigenvalues j and j+1 form a complex
 *                       conjugate pair, then `u(j) = VL[:,j] + i*VL[:,j+1]` and
 *                       `u(j+1) = VL[:,j] - i*VL[:,j+1]`.
 * @param[in]     ldvl   The leading dimension of the array `VL`. `ldvl>=1`; if
 *                       `jobvl='V'`, `ldvl>=n`.
 * @param[out]    VR     Array of dimension (`ldvr`, `n`).
 *                       If `jobvr='V'`, the right eigenvectors v(j) are stored one
 *                       after another in the columns of `VR`, in the same order
 *                       as their eigenvalues.
 *                       If `jobvr='N'`, `VR` is not referenced.
 *                       If eigenvalue j is real, then `v(j) = VR[:,j]`,
 *                       column j of `VR`.
 *                       If eigenvalues j and j+1 form a complex
 *                       conjugate pair, then `v(j) = VR[:,j] + i*VR[:,j+1]` and
 *                       `v(j+1) = VR[:,j] - i*VR[:,j+1]`.
 * @param[in]     ldvr   The leading dimension of the array `VR`. `ldvr>=1`, and if
 *                       `jobvr='V'`, `ldvr>=n`.
 * @param[out]    ilo
 * @param[out]    ihi    `ilo` and `ihi` are integer values determined when A was
 *                       balanced. The balanced `A(i,j)=0` if `i>j` and
 *                       j = 0,...,`ilo-1` or i = `ihi+1`,...,`n-1`.
 * @param[out]    scale  Array of dimension (`n`).
 *                       Details of the permutations and scaling factors applied
 *                       when balancing A. If P(j) is the index of the row and column
 *                       interchanged with row and column j, and D(j) is the scaling
 *                       factor applied to row and column j, then
 *                       @rst
 *                       .. code-block:: text
 *
 *                           scale[j] = P(j),    for j = 0,...,ilo-1
 *                                    = D(j),    for j = ilo,...,ihi
 *                                    = P(j)     for j = ihi+1,...,n-1.
 *                       @endrst
 *                       The order in which the interchanges are made is `n-1` to `ihi+1`,
 *                       then 0 to `ilo-1`.
 * @param[out]    abnrm  The one-norm of the balanced matrix (the maximum
 *                       of the sum of absolute values of elements of any column).
 * @param[out]    rconde Array of dimension (`n`).
 *                       `rconde[j]` is the reciprocal condition number of eigenvalue
 *                       j.
 * @param[out]    rcondv Array of dimension (`n`).
 *                       `rcondv[j]` is the reciprocal condition number of right
 *                       eigenvector j.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`. If `sense='N'` or `'E'`,
 *                       `lwork>=max(1,2*n)`, and if `jobvl='V'` or `jobvr='V'`,
 *                       `lwork>=3*n`. If `sense='V'` or `'B'`, `lwork>=n*(n+6)`.
 *                       For good performance, `lwork` must generally be larger.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    iwork  Workspace array of dimension (`2*n-2`).
 *                       If `sense='N'` or `'E'`, not referenced.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info>0`: if `info=i`, the QR algorithm failed to compute all the
 *                         eigenvalues, and no eigenvectors or condition numbers
 *                         have been computed; elements `0:ilo-1` and `i:n-1` of `wr`
 *                         and `wi` contain eigenvalues which have converged.
 */
void sgeevx(const char* balanc, const char* jobvl, const char* jobvr,
            const char* sense, const INT n, f32* A, const INT lda,
            f32* wr, f32* wi,
            f32* VL, const INT ldvl, f32* VR, const INT ldvr,
            INT* ilo, INT* ihi, f32* scale, f32* abnrm,
            f32* rconde, f32* rcondv,
            f32* work, const INT lwork, INT* iwork, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT lquery, scalea, wantvl, wantvr, wntsnb, wntsne, wntsnn, wntsnv;
    INT hswork, i, icond, ierr, itau, iwrk, k;
    INT lwork_trevc, maxwrk, minwrk, nout;
    f32 anrm, bignum, cs, cscale = ONE, eps, r, scl, smlnum, sn;
    f32 dum[1];
    INT select[1];
    const char* side;
    char job_hseqr;
    INT nb_gehrd, nb_orghr;

    /* Test the input arguments */
    *info = 0;
    lquery = (lwork == -1);
    wantvl = (jobvl[0] == 'V' || jobvl[0] == 'v');
    wantvr = (jobvr[0] == 'V' || jobvr[0] == 'v');
    wntsnn = (sense[0] == 'N' || sense[0] == 'n');
    wntsne = (sense[0] == 'E' || sense[0] == 'e');
    wntsnv = (sense[0] == 'V' || sense[0] == 'v');
    wntsnb = (sense[0] == 'B' || sense[0] == 'b');

    if (!(balanc[0] == 'N' || balanc[0] == 'n' ||
          balanc[0] == 'S' || balanc[0] == 's' ||
          balanc[0] == 'P' || balanc[0] == 'p' ||
          balanc[0] == 'B' || balanc[0] == 'b')) {
        *info = -1;
    } else if (!wantvl && !(jobvl[0] == 'N' || jobvl[0] == 'n')) {
        *info = -2;
    } else if (!wantvr && !(jobvr[0] == 'N' || jobvr[0] == 'n')) {
        *info = -3;
    } else if (!(wntsnn || wntsne || wntsnb || wntsnv) ||
               ((wntsne || wntsnb) && !(wantvl && wantvr))) {
        *info = -4;
    } else if (n < 0) {
        *info = -5;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -7;
    } else if (ldvl < 1 || (wantvl && ldvl < n)) {
        *info = -11;
    } else if (ldvr < 1 || (wantvr && ldvr < n)) {
        *info = -13;
    }

    /* Compute workspace */
    if (*info == 0) {
        if (n == 0) {
            minwrk = 1;
            maxwrk = 1;
        } else {
            nb_gehrd = lapack_get_nb("GEHRD");
            nb_orghr = lapack_get_nb("ORGHR");

            maxwrk = n + n * nb_gehrd;

            if (wantvl) {
                strevc3("L", "B", select, n, A, lda, VL, ldvl, VR, ldvr,
                        n, &nout, work, -1, &ierr);
                lwork_trevc = (INT)work[0];
                maxwrk = maxwrk > (n + lwork_trevc) ? maxwrk : (n + lwork_trevc);
                shseqr("S", "V", n, 0, n - 1, A, lda, wr, wi, VL, ldvl,
                       work, -1, info);
            } else if (wantvr) {
                strevc3("R", "B", select, n, A, lda, VL, ldvl, VR, ldvr,
                        n, &nout, work, -1, &ierr);
                lwork_trevc = (INT)work[0];
                maxwrk = maxwrk > (n + lwork_trevc) ? maxwrk : (n + lwork_trevc);
                shseqr("S", "V", n, 0, n - 1, A, lda, wr, wi, VR, ldvr,
                       work, -1, info);
            } else {
                if (wntsnn) {
                    shseqr("E", "N", n, 0, n - 1, A, lda, wr, wi, VR, ldvr,
                           work, -1, info);
                } else {
                    shseqr("S", "N", n, 0, n - 1, A, lda, wr, wi, VR, ldvr,
                           work, -1, info);
                }
            }
            hswork = (INT)work[0];

            if (!wantvl && !wantvr) {
                minwrk = 2 * n;
                if (!wntsnn)
                    minwrk = minwrk > (n * n + 6 * n) ? minwrk : (n * n + 6 * n);
                maxwrk = maxwrk > hswork ? maxwrk : hswork;
                if (!wntsnn)
                    maxwrk = maxwrk > (n * n + 6 * n) ? maxwrk : (n * n + 6 * n);
            } else {
                minwrk = 3 * n;
                if (!wntsnn && !wntsne)
                    minwrk = minwrk > (n * n + 6 * n) ? minwrk : (n * n + 6 * n);
                maxwrk = maxwrk > hswork ? maxwrk : hswork;
                maxwrk = maxwrk > (n + (n - 1) * nb_orghr) ?
                         maxwrk : (n + (n - 1) * nb_orghr);
                if (!wntsnn && !wntsne)
                    maxwrk = maxwrk > (n * n + 6 * n) ? maxwrk : (n * n + 6 * n);
                maxwrk = maxwrk > (3 * n) ? maxwrk : (3 * n);
            }
            maxwrk = maxwrk > minwrk ? maxwrk : minwrk;
        }
        work[0] = sroundup_lwork(maxwrk);

        if (lwork < minwrk && !lquery) {
            *info = -21;
        }
    }

    if (*info != 0) {
        xerbla("SGEEVX", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (n == 0)
        return;

    /* Get machine constants */
    eps = slamch("P");
    smlnum = slamch("S");
    smlnum = sqrtf(smlnum) / eps;
    bignum = ONE / smlnum;

    /* Scale A if max element outside range [SMLNUM, BIGNUM] */
    icond = 0;
    anrm = slange("M", n, n, A, lda, dum);
    scalea = 0;
    if (anrm > ZERO && anrm < smlnum) {
        scalea = 1;
        cscale = smlnum;
    } else if (anrm > bignum) {
        scalea = 1;
        cscale = bignum;
    }
    if (scalea)
        slascl("G", 0, 0, anrm, cscale, n, n, A, lda, &ierr);

    /* Balance the matrix and compute ABNRM */
    sgebal(balanc, n, A, lda, ilo, ihi, scale, &ierr);
    *abnrm = slange("1", n, n, A, lda, dum);
    if (scalea) {
        dum[0] = *abnrm;
        slascl("G", 0, 0, cscale, anrm, 1, 1, dum, 1, &ierr);
        *abnrm = dum[0];
    }

    /* Reduce to upper Hessenberg form (Workspace: need 2*N, prefer N+N*NB) */
    itau = 0;
    iwrk = itau + n;
    sgehrd(n, *ilo, *ihi, A, lda, &work[itau], &work[iwrk], lwork - iwrk, &ierr);

    if (wantvl) {
        /* Want left eigenvectors - Copy Householder vectors to VL */
        side = "L";
        slacpy("L", n, n, A, lda, VL, ldvl);

        /* Generate orthogonal matrix in VL (Workspace: need 2*N-1, prefer N+(N-1)*NB) */
        sorghr(n, *ilo, *ihi, VL, ldvl, &work[itau], &work[iwrk], lwork - iwrk, &ierr);

        /* Perform QR iteration, accumulating Schur vectors in VL */
        iwrk = itau;
        shseqr("S", "V", n, *ilo, *ihi, A, lda, wr, wi, VL, ldvl,
               &work[iwrk], lwork - iwrk, info);

        if (wantvr) {
            /* Want left and right eigenvectors - Copy Schur vectors to VR */
            side = "B";
            slacpy("F", n, n, VL, ldvl, VR, ldvr);
        }

    } else if (wantvr) {
        /* Want right eigenvectors - Copy Householder vectors to VR */
        side = "R";
        slacpy("L", n, n, A, lda, VR, ldvr);

        /* Generate orthogonal matrix in VR (Workspace: need 2*N-1, prefer N+(N-1)*NB) */
        sorghr(n, *ilo, *ihi, VR, ldvr, &work[itau], &work[iwrk], lwork - iwrk, &ierr);

        /* Perform QR iteration, accumulating Schur vectors in VR */
        iwrk = itau;
        shseqr("S", "V", n, *ilo, *ihi, A, lda, wr, wi, VR, ldvr,
               &work[iwrk], lwork - iwrk, info);

    } else {
        /* Compute eigenvalues only - If condition numbers desired, compute Schur form */
        if (wntsnn) {
            job_hseqr = 'E';
        } else {
            job_hseqr = 'S';
        }

        iwrk = itau;
        {
            char job_str[2] = {job_hseqr, '\0'};
            shseqr(job_str, "N", n, *ilo, *ihi, A, lda, wr, wi, VR, ldvr,
                   &work[iwrk], lwork - iwrk, info);
        }
    }

    /* If INFO != 0 from SHSEQR, then quit */
    if (*info != 0)
        goto L50;

    if (wantvl || wantvr) {
        /* Compute left and/or right eigenvectors (Workspace: need 3*N, prefer N + 2*N*NB) */
        strevc3(side, "B", select, n, A, lda, VL, ldvl, VR, ldvr,
                n, &nout, &work[iwrk], lwork - iwrk, &ierr);
    }

    /* Compute condition numbers if desired (Workspace: need N*N+6*N unless SENSE = 'E') */
    if (!wntsnn) {
        strsna(sense, "A", select, n, A, lda, VL, ldvl, VR, ldvr,
               rconde, rcondv, n, &nout, &work[iwrk], n, iwork, &icond);
    }

    if (wantvl) {
        /* Undo balancing of left eigenvectors */
        sgebak(balanc, "L", n, *ilo, *ihi, scale, n, VL, ldvl, &ierr);

        /* Normalize left eigenvectors and make largest component real */
        for (i = 0; i < n; i++) {
            if (wi[i] == ZERO) {
                scl = ONE / cblas_snrm2(n, &VL[i * ldvl], 1);
                cblas_sscal(n, scl, &VL[i * ldvl], 1);
            } else if (wi[i] > ZERO) {
                scl = ONE / slapy2(cblas_snrm2(n, &VL[i * ldvl], 1),
                                   cblas_snrm2(n, &VL[(i + 1) * ldvl], 1));
                cblas_sscal(n, scl, &VL[i * ldvl], 1);
                cblas_sscal(n, scl, &VL[(i + 1) * ldvl], 1);
                for (k = 0; k < n; k++) {
                    work[k] = VL[k + i * ldvl] * VL[k + i * ldvl] +
                              VL[k + (i + 1) * ldvl] * VL[k + (i + 1) * ldvl];
                }
                k = cblas_isamax(n, work, 1);
                slartg(VL[k + i * ldvl], VL[k + (i + 1) * ldvl], &cs, &sn, &r);
                cblas_srot(n, &VL[i * ldvl], 1, &VL[(i + 1) * ldvl], 1, cs, sn);
                VL[k + (i + 1) * ldvl] = ZERO;
            }
        }
    }

    if (wantvr) {
        /* Undo balancing of right eigenvectors */
        sgebak(balanc, "R", n, *ilo, *ihi, scale, n, VR, ldvr, &ierr);

        /* Normalize right eigenvectors and make largest component real */
        for (i = 0; i < n; i++) {
            if (wi[i] == ZERO) {
                scl = ONE / cblas_snrm2(n, &VR[i * ldvr], 1);
                cblas_sscal(n, scl, &VR[i * ldvr], 1);
            } else if (wi[i] > ZERO) {
                scl = ONE / slapy2(cblas_snrm2(n, &VR[i * ldvr], 1),
                                   cblas_snrm2(n, &VR[(i + 1) * ldvr], 1));
                cblas_sscal(n, scl, &VR[i * ldvr], 1);
                cblas_sscal(n, scl, &VR[(i + 1) * ldvr], 1);
                for (k = 0; k < n; k++) {
                    work[k] = VR[k + i * ldvr] * VR[k + i * ldvr] +
                              VR[k + (i + 1) * ldvr] * VR[k + (i + 1) * ldvr];
                }
                k = cblas_isamax(n, work, 1);
                slartg(VR[k + i * ldvr], VR[k + (i + 1) * ldvr], &cs, &sn, &r);
                cblas_srot(n, &VR[i * ldvr], 1, &VR[(i + 1) * ldvr], 1, cs, sn);
                VR[k + (i + 1) * ldvr] = ZERO;
            }
        }
    }

    /* Undo scaling if necessary */
L50:
    if (scalea && *info >= 0) {
        slascl("G", 0, 0, cscale, anrm, n - *info, 1, &wr[*info],
               (n - *info) > 1 ? (n - *info) : 1, &ierr);
        slascl("G", 0, 0, cscale, anrm, n - *info, 1, &wi[*info],
               (n - *info) > 1 ? (n - *info) : 1, &ierr);
        if (*info == 0) {
            if ((wntsnv || wntsnb) && icond == 0)
                slascl("G", 0, 0, cscale, anrm, n, 1, rcondv, n, &ierr);
        } else {
            slascl("G", 0, 0, cscale, anrm, *ilo, 1, wr, n, &ierr);
            slascl("G", 0, 0, cscale, anrm, *ilo, 1, wi, n, &ierr);
        }
    }

    work[0] = sroundup_lwork(maxwrk);
}
