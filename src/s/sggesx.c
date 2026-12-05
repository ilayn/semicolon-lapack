/**
 * @file sggesx.c
 * @brief SGGESX computes the eigenvalues, the Schur form, and, optionally,
 *        the matrix of Schur vectors for GE matrices with extended options.
 */

#include "semicolon_lapack_single.h"
#include "lapack_tuning.h"
#include <math.h>
#include "semicolon_cblas.h"

/**
 * SGGESX computes for a pair of `n`-by-`n` real nonsymmetric matrices
 * (A,B), the generalized eigenvalues, the real Schur form (S,T), and,
 * optionally, the left and/or right matrices of Schur vectors (VSL and
 * VSR). This gives the generalized Schur factorization
 * @rst
 * .. code-block:: text
 *
 *      (A,B) = ( (VSL) S (VSR)**T, (VSL) T (VSR)**T )
 * @endrst
 * Optionally, it also orders the eigenvalues so that a selected cluster
 * of eigenvalues appears in the leading diagonal blocks of the upper
 * quasi-triangular matrix S and the upper triangular matrix T; computes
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
 * A pair of matrices (S,T) is in generalized real Schur form if T is
 * upper triangular with non-negative diagonal and S is block upper
 * triangular with 1-by-1 and 2-by-2 blocks. 1-by-1 blocks correspond
 * to real generalized eigenvalues, while 2-by-2 blocks of S will be
 * "standardized" by making the corresponding elements of T have the
 * form:
 * @rst
 * .. code-block:: text
 *
 *         [  a  0  ]
 *         [  0  b  ]
 * @endrst
 * and the pair of corresponding 2-by-2 blocks in S and T will have a
 * complex conjugate pair of generalized eigenvalues.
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
 * @param[in]     selctg `selctg` is a function of three arguments.
 *                       If `sort='N'`, `selctg` is not referenced.
 *                       If `sort='S'`, `selctg` is used to select eigenvalues to sort
 *                       to the top left of the Schur form.
 *                       An eigenvalue `(alphar[j]+alphai[j])/beta[j]` is selected if
 *                       `selctg(&alphar[j], &alphai[j], &beta[j])` is true; i.e. if either
 *                       one of a complex conjugate pair of eigenvalues is selected,
 *                       then both complex eigenvalues are selected.
 *                       Note that a selected complex eigenvalue may no longer satisfy
 *                       `selctg(&alphar[j], &alphai[j], &beta[j])` true after ordering,
 *                       since ordering may change the value of complex eigenvalues
 *                       (especially if the eigenvalue is ill-conditioned), in this
 *                       case `info` is set to `n+2`.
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
 *                       for which `selctg` is true. (Complex conjugate pairs for which
 *                       `selctg` is true for either eigenvalue count as 2.)
 * @param[out]    alphar Array of dimension (`n`).
 * @param[out]    alphai Array of dimension (`n`).
 * @param[out]    beta   Array of dimension (`n`).
 *                       On exit, `(alphar[j] + alphai[j]*i)/beta[j]`, j=0,...,`n-1`, will
 *                       be the generalized eigenvalues. `alphar[j] + alphai[j]*i`
 *                       and `beta[j]`, j=0,...,`n-1` are the diagonals of the complex Schur
 *                       form (S,T) that would result if the 2-by-2 diagonal blocks of
 *                       the real Schur form of (A,B) were further reduced to
 *                       triangular form using 2-by-2 complex unitary transformations.
 *                       If `alphai[j]` is zero, then eigenvalue j is real; if
 *                       positive, then eigenvalues j and j+1 are a
 *                       complex conjugate pair, with `alphai[j+1]` negative.
 *                       Note: the quotients `alphar[j]/beta[j]` and `alphai[j]/beta[j]`
 *                       may easily over- or underflow, and `beta[j]` may even be zero.
 *                       Thus, the user should avoid naively computing the ratio.
 *                       However, `alphar` and `alphai` will be always less than and
 *                       usually comparable with norm(A) in magnitude, and `beta` always
 *                       less than and usually comparable with norm(B).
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
 *                       reciprocal condition numbers for the selected deflating
 *                       subspaces.
 *                       Not referenced if `sense='N'` or `'E'`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `n=0`, `lwork>=1`, else if `sense='E'`, `'V'`, or `'B'`,
 *                       `lwork>=max(8*n,6*n+16,2*sdim*(n-sdim))`, else
 *                       `lwork>=max(8*n,6*n+16)`.
 *                       Note that `2*sdim*(n-sdim)<=n*n/2`.
 *                       Note also that an error is only returned if
 *                       `lwork<max(8*n,6*n+16)`, but if `sense='E'` or `'V'` or `'B'`
 *                       this may not be large enough.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the bound on the optimal size of the `work`
 *                       array and the minimum size of the `iwork` array, returns these
 *                       values as the first entries of the `work` and `iwork` arrays, and
 *                       no error message related to `lwork` or `liwork` is issued by
 *                       XERBLA.
 * @param[out]    iwork  Array of dimension (`max(1,liwork)`).
 *                       On exit, if `info=0`, `iwork[0]` returns the minimum `liwork`.
 * @param[in]     liwork The dimension of the array `iwork`.
 *                       If `sense='N'` or `n=0`, `liwork>=1`, otherwise
 *                       `liwork>=n+6`.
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
 *                         form, but `alphar[j]`, `alphai[j]`, and `beta[j]` should
 *                         be correct for j=`info`,...,`n-1`.
 *                       - `info>n`:
 *                         - `=n+1`: other than QZ iteration failed in SHGEQZ
 *                         - `=n+2`: after reordering, roundoff changed values of
 *                           some complex eigenvalues so that leading
 *                           eigenvalues in the Generalized Schur form no
 *                           longer satisfy `selctg` true. This could also
 *                           be caused due to scaling.
 *                         - `=n+3`: reordering failed in STGSEN.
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
void sggesx(const char* jobvsl, const char* jobvsr, const char* sort,
            sselect3_t selctg, const char* sense, const INT n,
            f32* restrict A, const INT lda,
            f32* restrict B, const INT ldb,
            INT* sdim,
            f32* restrict alphar, f32* restrict alphai,
            f32* restrict beta,
            f32* restrict VSL, const INT ldvsl,
            f32* restrict VSR, const INT ldvsr,
            f32* restrict rconde, f32* restrict rcondv,
            f32* restrict work, const INT lwork,
            INT* restrict iwork, const INT liwork,
            INT* restrict bwork, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT cursl, ilascl, ilbscl, ilvsl, ilvsr, lastsl, lquery, lst2sl;
    INT wantsb, wantse, wantsn, wantst, wantsv;
    INT i, icols, ierr, ihi, ijob, ijobvl, ijobvr;
    INT ileft, ilo, ip, iright, irows, itau, iwrk;
    INT liwmin, lwrk, maxwrk, minwrk;
    f32 anrm, anrmto = 0.0f, bignum, bnrm, bnrmto = 0.0f, eps;
    f32 pl, pr, safmax, safmin, smlnum;
    f32 dif[2];
    INT nb_geqrf, nb_ormqr, nb_orgqr;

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
        *info = -16;
    } else if (ldvsr < 1 || (ilvsr && ldvsr < n)) {
        *info = -18;
    }

    if (*info == 0) {
        if (n > 0) {
            minwrk = 8 * n > 6 * n + 16 ? 8 * n : 6 * n + 16;
            nb_geqrf = lapack_get_nb("GEQRF");
            nb_ormqr = lapack_get_nb("ORMQR");
            nb_orgqr = lapack_get_nb("ORGQR");
            maxwrk = minwrk - n + n * nb_geqrf;
            maxwrk = maxwrk > (minwrk - n + n * nb_ormqr) ?
                     maxwrk : (minwrk - n + n * nb_ormqr);
            if (ilvsl) {
                maxwrk = maxwrk > (minwrk - n + n * nb_orgqr) ?
                         maxwrk : (minwrk - n + n * nb_orgqr);
            }
            lwrk = maxwrk;
            if (ijob >= 1) {
                lwrk = lwrk > (n * n / 2) ? lwrk : (n * n / 2);
            }
        } else {
            minwrk = 1;
            maxwrk = 1;
            lwrk = 1;
        }
        work[0] = sroundup_lwork(lwrk);
        if (wantsn || n == 0) {
            liwmin = 1;
        } else {
            liwmin = n + 6;
        }
        iwork[0] = liwmin;

        if (lwork < minwrk && !lquery) {
            *info = -22;
        } else if (liwork < liwmin && !lquery) {
            *info = -24;
        }
    }

    if (*info != 0) {
        xerbla("SGGESX", -(*info));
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
    safmin = slamch("S");
    safmax = ONE / safmin;
    smlnum = sqrtf(safmin) / eps;
    bignum = ONE / smlnum;

    anrm = slange("M", n, n, A, lda, work);
    ilascl = 0;
    if (anrm > ZERO && anrm < smlnum) {
        anrmto = smlnum;
        ilascl = 1;
    } else if (anrm > bignum) {
        anrmto = bignum;
        ilascl = 1;
    }
    if (ilascl)
        slascl("G", 0, 0, anrm, anrmto, n, n, A, lda, &ierr);

    bnrm = slange("M", n, n, B, ldb, work);
    ilbscl = 0;
    if (bnrm > ZERO && bnrm < smlnum) {
        bnrmto = smlnum;
        ilbscl = 1;
    } else if (bnrm > bignum) {
        bnrmto = bignum;
        ilbscl = 1;
    }
    if (ilbscl)
        slascl("G", 0, 0, bnrm, bnrmto, n, n, B, ldb, &ierr);

    ileft = 0;
    iright = n;
    iwrk = iright + n;
    sggbal("P", n, A, lda, B, ldb, &ilo, &ihi, &work[ileft],
           &work[iright], &work[iwrk], &ierr);

    irows = ihi + 1 - ilo;
    icols = n - ilo;
    itau = iwrk;
    iwrk = itau + irows;
    sgeqrf(irows, icols, &B[ilo + ilo * ldb], ldb, &work[itau],
           &work[iwrk], lwork - iwrk, &ierr);

    sormqr("L", "T", irows, icols, irows, &B[ilo + ilo * ldb], ldb,
           &work[itau], &A[ilo + ilo * lda], lda, &work[iwrk],
           lwork - iwrk, &ierr);

    if (ilvsl) {
        slaset("Full", n, n, ZERO, ONE, VSL, ldvsl);
        if (irows > 1) {
            slacpy("L", irows - 1, irows - 1, &B[(ilo + 1) + ilo * ldb], ldb,
                   &VSL[(ilo + 1) + ilo * ldvsl], ldvsl);
        }
        sorgqr(irows, irows, irows, &VSL[ilo + ilo * ldvsl], ldvsl,
               &work[itau], &work[iwrk], lwork - iwrk, &ierr);
    }

    if (ilvsr)
        slaset("Full", n, n, ZERO, ONE, VSR, ldvsr);

    sgghrd(jobvsl, jobvsr, n, ilo, ihi, A, lda, B, ldb, VSL, ldvsl, VSR, ldvsr, &ierr);

    *sdim = 0;

    iwrk = itau;
    shgeqz("S", jobvsl, jobvsr, n, ilo, ihi, A, lda, B, ldb,
           alphar, alphai, beta, VSL, ldvsl, VSR, ldvsr,
           &work[iwrk], lwork - iwrk, &ierr);
    if (ierr != 0) {
        if (ierr > 0 && ierr <= n) {
            *info = ierr;
        } else if (ierr > n && ierr <= 2 * n) {
            *info = ierr - n;
        } else {
            *info = n + 1;
        }
        goto L60;
    }

    if (wantst) {

        if (ilascl) {
            slascl("G", 0, 0, anrmto, anrm, n, 1, alphar, n, &ierr);
            slascl("G", 0, 0, anrmto, anrm, n, 1, alphai, n, &ierr);
        }
        if (ilbscl)
            slascl("G", 0, 0, bnrmto, bnrm, n, 1, beta, n, &ierr);

        for (i = 0; i < n; i++) {
            bwork[i] = selctg(&alphar[i], &alphai[i], &beta[i]);
        }

        stgsen(ijob, ilvsl, ilvsr, bwork, n, A, lda, B, ldb,
               alphar, alphai, beta, VSL, ldvsl, VSR, ldvsr,
               sdim, &pl, &pr, dif, &work[iwrk], lwork - iwrk,
               iwork, liwork, &ierr);

        if (ijob >= 1) {
            maxwrk = maxwrk > (2 * (*sdim) * (n - (*sdim))) ?
                     maxwrk : (2 * (*sdim) * (n - (*sdim)));
        }
        if (ierr == -22) {
            *info = -22;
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
        sggbak("P", "L", n, ilo, ihi, &work[ileft],
               &work[iright], n, VSL, ldvsl, &ierr);

    if (ilvsr)
        sggbak("P", "R", n, ilo, ihi, &work[ileft],
               &work[iright], n, VSR, ldvsr, &ierr);

    if (ilascl) {
        for (i = 0; i < n; i++) {
            if (alphai[i] != ZERO) {
                if ((alphar[i] / safmax) > (anrmto / anrm) ||
                    (safmin / alphar[i]) > (anrm / anrmto)) {
                    work[0] = fabsf(A[i + i * lda] / alphar[i]);
                    beta[i] = beta[i] * work[0];
                    alphar[i] = alphar[i] * work[0];
                    alphai[i] = alphai[i] * work[0];
                } else if ((alphai[i] / safmax) > (anrmto / anrm) ||
                           (safmin / alphai[i]) > (anrm / anrmto)) {
                    work[0] = fabsf(A[i + (i + 1) * lda] / alphai[i]);
                    beta[i] = beta[i] * work[0];
                    alphar[i] = alphar[i] * work[0];
                    alphai[i] = alphai[i] * work[0];
                }
            }
        }
    }

    if (ilbscl) {
        for (i = 0; i < n; i++) {
            if (alphai[i] != ZERO) {
                if ((beta[i] / safmax) > (bnrmto / bnrm) ||
                    (safmin / beta[i]) > (bnrm / bnrmto)) {
                    work[0] = fabsf(B[i + i * ldb] / beta[i]);
                    beta[i] = beta[i] * work[0];
                    alphar[i] = alphar[i] * work[0];
                    alphai[i] = alphai[i] * work[0];
                }
            }
        }
    }

    if (ilascl) {
        slascl("H", 0, 0, anrmto, anrm, n, n, A, lda, &ierr);
        slascl("G", 0, 0, anrmto, anrm, n, 1, alphar, n, &ierr);
        slascl("G", 0, 0, anrmto, anrm, n, 1, alphai, n, &ierr);
    }

    if (ilbscl) {
        slascl("U", 0, 0, bnrmto, bnrm, n, n, B, ldb, &ierr);
        slascl("G", 0, 0, bnrmto, bnrm, n, 1, beta, n, &ierr);
    }

    if (wantst) {

        lastsl = 1;
        lst2sl = 1;
        *sdim = 0;
        ip = 0;
        for (i = 0; i < n; i++) {
            cursl = selctg(&alphar[i], &alphai[i], &beta[i]);
            if (alphai[i] == ZERO) {
                if (cursl)
                    (*sdim)++;
                ip = 0;
                if (cursl && !lastsl)
                    *info = n + 2;
            } else {
                if (ip == 1) {
                    cursl = cursl || lastsl;
                    lastsl = cursl;
                    if (cursl)
                        *sdim = *sdim + 2;
                    ip = -1;
                    if (cursl && !lst2sl)
                        *info = n + 2;
                } else {
                    ip = 1;
                }
            }
            lst2sl = lastsl;
            lastsl = cursl;
        }
    }

L60:
    work[0] = sroundup_lwork(maxwrk);
    iwork[0] = liwmin;

    return;
}
