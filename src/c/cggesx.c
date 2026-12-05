/**
 * @file cggesx.c
 * @brief CGGESX computes the eigenvalues, the Schur form, and, optionally,
 *        the matrix of Schur vectors for GE matrices with extended options.
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"

/**
 * CGGESX computes for a pair of `n`-by-`n` complex nonsymmetric matrices
 * (A,B), the generalized eigenvalues, the complex Schur form (S,T),
 * and, optionally, the left and/or right matrices of Schur vectors (VSL
 * and VSR). This gives the generalized Schur factorization
 * @rst
 * .. code-block:: text
 *
 *      (A,B) = ( (VSL) S (VSR)**H, (VSL) T (VSR)**H )
 * @endrst
 * where `(VSR)**H` is the conjugate-transpose of VSR.
 *
 * Optionally, it also orders the eigenvalues so that a selected cluster
 * of eigenvalues appears in the leading diagonal blocks of the upper
 * triangular matrix S and the upper triangular matrix T; computes
 * a reciprocal condition number for the average of the selected
 * eigenvalues (`rconde`); and computes a reciprocal condition number for
 * the right and left deflating subspaces corresponding to the selected
 * eigenvalues (`rcondv`). The leading columns of VSL and VSR then form
 * an orthonormal basis for the corresponding left and right eigenspaces
 * (deflating subspaces).
 *
 * A generalized eigenvalue for a pair of matrices (A,B) is a scalar w
 * or a ratio `alpha/beta = w`, such that `A - w*B` is singular. It is
 * usually represented as the pair (alpha,beta), as there is a
 * reasonable interpretation for `beta=0` or for both being zero.
 *
 * A pair of matrices (S,T) is in generalized complex Schur form if T is
 * upper triangular with non-negative diagonal and S is upper
 * triangular.
 *
 * @param[in]     jobvsl
 *                       - `'N'`: do not compute the left Schur vectors;
 *                       - `'V'`: compute the left Schur vectors.
 * @param[in]     jobvsr
 *                       - `'N'`: do not compute the right Schur vectors;
 *                       - `'V'`: compute the right Schur vectors.
 * @param[in]     sort   Specifies whether or not to order the eigenvalues on the
 *                       diagonal of the generalized Schur form.
 *                       - `'N'`: Eigenvalues are not ordered;
 *                       - `'S'`: Eigenvalues are ordered (see `selctg`).
 * @param[in]     selctg `selctg` is a function of two arguments.
 *                       If `sort='N'`, `selctg` is not referenced.
 *                       If `sort='S'`, `selctg` is used to select eigenvalues to sort
 *                       to the top left of the Schur form.
 *                       Note that a selected complex eigenvalue may no longer satisfy
 *                       `selctg(&alpha[j], &beta[j])` true after ordering, since
 *                       ordering may change the value of complex eigenvalues
 *                       (especially if the eigenvalue is ill-conditioned), in this
 *                       case `info` is set to `n+2` (see `info` below).
 * @param[in]     sense  Determines which reciprocal condition numbers are computed.
 *                       - `'N'`: None are computed;
 *                       - `'E'`: Computed for average of selected eigenvalues only;
 *                       - `'V'`: Computed for selected deflating subspaces only;
 *                       - `'B'`: Computed for both.
 *                       .
 *                       If `sense='E'`, `'V'`, or `'B'`, `sort` must equal `'S'`.
 * @param[in]     n      The order of the matrices A, B, VSL, and VSR. `n>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the first of the pair of matrices.
 *                       On exit, `A` has been overwritten by its generalized Schur
 *                       form S.
 * @param[in]     lda    The leading dimension of `A`. `lda>=max(1,n)`.
 * @param[in,out] B      Array of dimension (`ldb`, `n`).
 *                       On entry, the second of the pair of matrices.
 *                       On exit, `B` has been overwritten by its generalized Schur
 *                       form T.
 * @param[in]     ldb    The leading dimension of `B`. `ldb>=max(1,n)`.
 * @param[out]    sdim   If `sort='N'`, `sdim=0`.
 *                       If `sort='S'`, `sdim` = number of eigenvalues (after sorting)
 *                       for which `selctg` is true.
 * @param[out]    alpha  Array of dimension (`n`).
 * @param[out]    beta   Array of dimension (`n`).
 *                       On exit, `alpha[j]/beta[j]`, j=0,...,`n-1`, will be the
 *                       generalized eigenvalues. `alpha[j]` and `beta[j]`, j=0,...,`n-1` are
 *                       the diagonals of the complex Schur form (S,T). `beta[j]` will
 *                       be non-negative real.
 *                       Note: the quotients `alpha[j]/beta[j]` may easily over- or
 *                       underflow, and `beta[j]` may even be zero. Thus, the user
 *                       should avoid naively computing the ratio alpha/beta.
 *                       However, `alpha` will be always less than and usually
 *                       comparable with norm(A) in magnitude, and `beta` always less
 *                       than and usually comparable with norm(B).
 * @param[out]    VSL    Array of dimension (`ldvsl`, `n`).
 *                       If `jobvsl='V'`, `VSL` will contain the left Schur vectors.
 *                       Not referenced if `jobvsl='N'`.
 * @param[in]     ldvsl  The leading dimension of the matrix `VSL`. `ldvsl>=1`, and
 *                       if `jobvsl='V'`, `ldvsl>=n`.
 * @param[out]    VSR    Array of dimension (`ldvsr`, `n`).
 *                       If `jobvsr='V'`, `VSR` will contain the right Schur vectors.
 *                       Not referenced if `jobvsr='N'`.
 * @param[in]     ldvsr  The leading dimension of the matrix `VSR`. `ldvsr>=1`, and
 *                       if `jobvsr='V'`, `ldvsr>=n`.
 * @param[out]    rconde Array of dimension (2).
 *                       If `sense='E'` or `'B'`, `rconde[0]` and `rconde[1]` contain the
 *                       reciprocal condition numbers for the average of the selected
 *                       eigenvalues.
 *                       Not referenced if `sense='N'` or `'V'`.
 * @param[out]    rcondv Array of dimension (2).
 *                       If `sense='V'` or `'B'`, `rcondv[0]` and `rcondv[1]` contain the
 *                       reciprocal condition number for the selected deflating
 *                       subspaces.
 *                       Not referenced if `sense='N'` or `'E'`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `n=0`, `lwork>=1`, else if `sense='E'`, `'V'`, or `'B'`,
 *                       `lwork>=max(1,2*n,2*sdim*(n-sdim))`, else
 *                       `lwork>=max(1,2*n)`. Note that `2*sdim*(n-sdim)<=n*n/2`.
 *                       Note also that an error is only returned if
 *                       `lwork<max(1,2*n)`, but if `sense='E'` or `'V'` or `'B'` this may
 *                       not be large enough.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the bound on the optimal size of the `work`
 *                       array and the minimum size of the `iwork` array, returns these
 *                       values as the first entries of the `work` and `iwork` arrays, and
 *                       no error message related to `lwork` or `liwork` is issued by
 *                       XERBLA.
 * @param[out]    rwork  Workspace array of dimension (`8*n`).
 * @param[out]    iwork  Array of dimension (`max(1,liwork)`).
 *                       On exit, if `info=0`, `iwork[0]` returns the minimum `liwork`.
 * @param[in]     liwork The dimension of the array `iwork`.
 *                       If `sense='N'` or `n=0`, `liwork>=1`, otherwise
 *                       `liwork>=n+2`.
 *                       If `liwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the bound on the optimal size of the
 *                       `work` array and the minimum size of the `iwork` array, returns
 *                       these values as the first entries of the `work` and `iwork`
 *                       arrays, and no error message related to `lwork` or `liwork` is
 *                       issued by XERBLA.
 * @param[out]    bwork  Workspace array of dimension (`n`).
 *                       Not referenced if `sort='N'`.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info=1,...,n`:
 *                         The QZ iteration failed. (A,B) are not in Schur
 *                         form, but `alpha[j]` and `beta[j]` should be correct for
 *                         j=`info`,...,`n-1`.
 *                       - `info>n`:
 *                         - `=n+1`: other than QZ iteration failed in CHGEQZ
 *                         - `=n+2`: after reordering, roundoff changed values of
 *                           some complex eigenvalues so that leading
 *                           eigenvalues in the Generalized Schur form no
 *                           longer satisfy `selctg` true. This could also
 *                           be caused due to scaling.
 *                         - `=n+3`: reordering failed in CTGSEN.
 *
 * @par Further Details:
 * @rst
 * An approximate (asymptotic) bound on the average absolute error of
 * the selected eigenvalues is
 *
 * .. code-block:: text
 *
 *      EPS * norm((A, B)) / rconde[0].
 *
 * An approximate (asymptotic) bound on the maximum angular error in
 * the computed deflating subspaces is
 *
 * .. code-block:: text
 *
 *      EPS * norm((A, B)) / rcondv[1].
 *
 * See LAPACK User's Guide, section 4.11 for more information.
 * @endrst
 */
void cggesx(const char* jobvsl, const char* jobvsr, const char* sort,
            cselect2_t selctg, const char* sense, const INT n,
            c64* A, const INT lda,
            c64* B, const INT ldb,
            INT* sdim,
            c64* alpha, c64* beta,
            c64* VSL, const INT ldvsl,
            c64* VSR, const INT ldvsr,
            f32* rconde, f32* rcondv,
            c64* work, const INT lwork,
            f32* rwork,
            INT* iwork, const INT liwork,
            INT* bwork, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 CONE = CMPLXF(1.0f, 0.0f);

    INT cursl, ilascl, ilbscl, ilvsl, ilvsr, lastsl, lquery;
    INT wantsb, wantse, wantsn, wantst, wantsv;
    INT i, icols, ierr, ihi, ijob, ijobvl, ijobvr;
    INT ileft, ilo, iright, irows, irwrk, itau, iwrk;
    INT liwmin, lwrk, maxwrk, minwrk;
    f32 anrm, anrmto = 0.0f, bignum, bnrm, bnrmto = 0.0f, eps;
    f32 pl, pr, smlnum;
    f32 dif[2];
    INT nb_geqrf, nb_unmqr, nb_ungqr;

    if (jobvsl[0] == 'N' || jobvsl[0] == 'n') {
        ijobvl = 1;
        ilvsl = 0;
    } else if (jobvsl[0] == 'V' || jobvsl[0] == 'v') {
        ijobvl = 2;
        ilvsl = 1;
    } else {
        ijobvl = -1;
        ilvsl = 0;
    }

    if (jobvsr[0] == 'N' || jobvsr[0] == 'n') {
        ijobvr = 1;
        ilvsr = 0;
    } else if (jobvsr[0] == 'V' || jobvsr[0] == 'v') {
        ijobvr = 2;
        ilvsr = 1;
    } else {
        ijobvr = -1;
        ilvsr = 0;
    }

    wantst = (sort[0] == 'S' || sort[0] == 's');
    wantsn = (sense[0] == 'N' || sense[0] == 'n');
    wantse = (sense[0] == 'E' || sense[0] == 'e');
    wantsv = (sense[0] == 'V' || sense[0] == 'v');
    wantsb = (sense[0] == 'B' || sense[0] == 'b');
    lquery = (lwork == -1 || liwork == -1);

    if (wantsn) {
        ijob = 0;
    } else if (wantse) {
        ijob = 1;
    } else if (wantsv) {
        ijob = 2;
    } else if (wantsb) {
        ijob = 4;
    } else {
        ijob = 0;
    }

    *info = 0;
    if (ijobvl <= 0) {
        *info = -1;
    } else if (ijobvr <= 0) {
        *info = -2;
    } else if (!wantst && !(sort[0] == 'N' || sort[0] == 'n')) {
        *info = -3;
    } else if (!(wantsn || wantse || wantsv || wantsb) ||
               (!wantst && !wantsn)) {
        *info = -5;
    } else if (n < 0) {
        *info = -6;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -8;
    } else if (ldb < (1 > n ? 1 : n)) {
        *info = -10;
    } else if (ldvsl < 1 || (ilvsl && ldvsl < n)) {
        *info = -15;
    } else if (ldvsr < 1 || (ilvsr && ldvsr < n)) {
        *info = -17;
    }

    if (*info == 0) {
        if (n > 0) {
            minwrk = 2 * n;
            nb_geqrf = lapack_get_nb("GEQRF");
            nb_unmqr = lapack_get_nb("UNMQR");
            nb_ungqr = lapack_get_nb("UNGQR");
            maxwrk = n * (1 + nb_geqrf);
            maxwrk = maxwrk > (n * (1 + nb_unmqr)) ?
                     maxwrk : (n * (1 + nb_unmqr));
            if (ilvsl) {
                maxwrk = maxwrk > (n * (1 + nb_ungqr)) ?
                         maxwrk : (n * (1 + nb_ungqr));
            }
            lwrk = maxwrk;
            if (ijob >= 1)
                lwrk = lwrk > (n * n / 2) ? lwrk : (n * n / 2);
        } else {
            minwrk = 1;
            maxwrk = 1;
            lwrk = 1;
        }
        work[0] = CMPLXF(sroundup_lwork(lwrk), 0.0f);
        if (wantsn || n == 0) {
            liwmin = 1;
        } else {
            liwmin = n + 2;
        }
        iwork[0] = liwmin;

        if (lwork < minwrk && !lquery) {
            *info = -21;
        } else if (liwork < liwmin && !lquery) {
            *info = -24;
        }
    }

    if (*info != 0) {
        xerbla("CGGESX", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0) {
        *sdim = 0;
        if (wantse || wantsb) {
            rconde[0] = ONE;
            rconde[1] = ONE;
        }
        if (wantsv || wantsb) {
            rcondv[0] = ZERO;
            rcondv[1] = ZERO;
        }
        return;
    }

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
    icols = n - ilo;
    itau = 0;
    iwrk = itau + irows;
    cgeqrf(irows, icols, &B[ilo + ilo * ldb], ldb,
           &work[itau], &work[iwrk], lwork - iwrk, &ierr);

    cunmqr("L", "C", irows, icols, irows,
           &B[ilo + ilo * ldb], ldb,
           &work[itau], &A[ilo + ilo * lda], lda,
           &work[iwrk], lwork - iwrk, &ierr);

    if (ilvsl) {
        claset("Full", n, n, CZERO, CONE, VSL, ldvsl);
        if (irows > 1) {
            clacpy("L", irows - 1, irows - 1,
                   &B[(ilo + 1) + ilo * ldb], ldb,
                   &VSL[(ilo + 1) + ilo * ldvsl], ldvsl);
        }
        cungqr(irows, irows, irows,
               &VSL[ilo + ilo * ldvsl], ldvsl,
               &work[itau], &work[iwrk], lwork - iwrk, &ierr);
    }

    if (ilvsr)
        claset("Full", n, n, CZERO, CONE, VSR, ldvsr);

    cgghrd(jobvsl, jobvsr, n, ilo, ihi, A, lda, B, ldb, VSL,
           ldvsl, VSR, ldvsr, &ierr);

    *sdim = 0;

    iwrk = itau;
    chgeqz("S", jobvsl, jobvsr, n, ilo, ihi, A, lda, B, ldb,
           alpha, beta, VSL, ldvsl, VSR, ldvsr,
           &work[iwrk], lwork - iwrk, &rwork[irwrk], &ierr);
    if (ierr != 0) {
        if (ierr > 0 && ierr <= n) {
            *info = ierr;
        } else if (ierr > n && ierr <= 2 * n) {
            *info = ierr - n;
        } else {
            *info = n + 1;
        }
        goto L40;
    }

    if (wantst) {

        if (ilascl)
            clascl("G", 0, 0, anrmto, anrm, n, 1, alpha, n, &ierr);
        if (ilbscl)
            clascl("G", 0, 0, bnrmto, bnrm, n, 1, beta, n, &ierr);

        for (i = 0; i < n; i++) {
            bwork[i] = selctg(&alpha[i], &beta[i]);
        }

        ctgsen(ijob, ilvsl, ilvsr, bwork, n, A, lda, B, ldb,
               alpha, beta, VSL, ldvsl, VSR, ldvsr,
               sdim, &pl, &pr, dif, &work[iwrk], lwork - iwrk,
               iwork, liwork, &ierr);

        if (ijob >= 1) {
            maxwrk = maxwrk > (2 * (*sdim) * (n - (*sdim))) ?
                     maxwrk : (2 * (*sdim) * (n - (*sdim)));
        }
        if (ierr == -21) {

            *info = -21;
        } else {
            if (ijob == 1 || ijob == 4) {
                rconde[0] = pl;
                rconde[1] = pr;
            }
            if (ijob == 2 || ijob == 4) {
                rcondv[0] = dif[0];
                rcondv[1] = dif[1];
            }
            if (ierr == 1)
                *info = n + 3;
        }

    }

    if (ilvsl)
        cggbak("P", "L", n, ilo, ihi, &rwork[ileft],
               &rwork[iright], n, VSL, ldvsl, &ierr);

    if (ilvsr)
        cggbak("P", "R", n, ilo, ihi, &rwork[ileft],
               &rwork[iright], n, VSR, ldvsr, &ierr);

    if (ilascl) {
        clascl("U", 0, 0, anrmto, anrm, n, n, A, lda, &ierr);
        clascl("G", 0, 0, anrmto, anrm, n, 1, alpha, n, &ierr);
    }

    if (ilbscl) {
        clascl("U", 0, 0, bnrmto, bnrm, n, n, B, ldb, &ierr);
        clascl("G", 0, 0, bnrmto, bnrm, n, 1, beta, n, &ierr);
    }

    if (wantst) {

        lastsl = 1;
        *sdim = 0;
        for (i = 0; i < n; i++) {
            cursl = selctg(&alpha[i], &beta[i]);
            if (cursl)
                (*sdim)++;
            if (cursl && !lastsl)
                *info = n + 2;
            lastsl = cursl;
        }

    }

L40:
    work[0] = CMPLXF(sroundup_lwork(maxwrk), 0.0f);
    iwork[0] = liwmin;

    return;
}
