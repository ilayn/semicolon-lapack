/**
 * @file ssyevx_2stage.c
 * @brief SSYEVX_2STAGE computes selected eigenvalues and optionally eigenvectors
 *        of a real symmetric matrix using 2-stage reduction.
 */

#include "semicolon_lapack_single.h"
#include "semicolon_cblas.h"
#include <math.h>

/**
 * SSYEVX_2STAGE computes selected eigenvalues and, optionally, eigenvectors
 * of a real symmetric matrix A using the 2stage technique for
 * the reduction to tridiagonal. Eigenvalues and eigenvectors can be
 * selected by specifying either a range of values or a range of indices
 * for the desired eigenvalues.
 *
 * @param[in]     jobz
 *                        - `'N'`: Compute eigenvalues only;
 *                        - `'V'`: Compute eigenvalues and eigenvectors.
 *                          Not available in this release.
 * @param[in]     range
 *                        - `'A'`: all eigenvalues will be found.
 *                        - `'V'`: all eigenvalues in the half-open interval (`vl`,`vu`]
 *                          will be found.
 *                        - `'I'`: the `il`-th through `iu`-th eigenvalues will be found.
 * @param[in]     uplo
 *                        - `'U'`: Upper triangle of A is stored;
 *                        - `'L'`: Lower triangle of A is stored.
 * @param[in]     n       The order of the matrix A. `n>=0`.
 * @param[in,out] A       Array of dimension (`lda`, `n`).
 *                        On entry, the symmetric matrix A. If `uplo='U'`, the
 *                        leading `n`-by-`n` upper triangular part of `A` contains the
 *                        upper triangular part of the matrix A. If `uplo='L'`,
 *                        the leading `n`-by-`n` lower triangular part of `A` contains
 *                        the lower triangular part of the matrix A.
 *                        On exit, the lower triangle (if `uplo='L'`) or the upper
 *                        triangle (if `uplo='U'`) of `A`, including the diagonal, is
 *                        destroyed.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in]     vl      If `range='V'`, the lower bound of the interval to
 *                        be searched for eigenvalues. `vl<vu`.
 *                        Not referenced if `range='A'` or `'I'`.
 * @param[in]     vu      If `range='V'`, the upper bound of the interval to
 *                        be searched for eigenvalues. `vl<vu`.
 *                        Not referenced if `range='A'` or `'I'`.
 * @param[in]     il      If `range='I'`, the index of the
 *                        smallest eigenvalue to be returned.
 *                        `0<=il<=iu<=n-1`, if `n>0`; `il=0` and `iu=-1` if `n=0`.
 *                        Not referenced if `range='A'` or `'V'`.
 * @param[in]     iu      If `range='I'`, the index of the
 *                        largest eigenvalue to be returned.
 *                        `0<=il<=iu<=n-1`, if `n>0`; `il=0` and `iu=-1` if `n=0`.
 *                        Not referenced if `range='A'` or `'V'`.
 * @param[in]     abstol  The absolute error tolerance for the eigenvalues.
 *                        An approximate eigenvalue is accepted as converged
 *                        when it is determined to lie in an interval [a,b]
 *                        of width less than or equal to `abstol + EPS*max(|a|,|b|)`,
 *                        where EPS is the machine precision. If `abstol` is less than
 *                        or equal to zero, then `EPS*|T|` will be used in its place,
 *                        where `|T|` is the 1-norm of the tridiagonal matrix obtained
 *                        by reducing A to tridiagonal form.
 *                        Eigenvalues will be computed most accurately when `abstol` is
 *                        set to twice the underflow threshold `2*SLAMCH('S')`, not zero.
 *                        If this routine returns with `info>0`, indicating that some
 *                        eigenvectors did not converge, try setting `abstol` to
 *                        `2*SLAMCH('S')`.
 *                        See "Computing Small Singular Values of Bidiagonal Matrices
 *                        with Guaranteed High Relative Accuracy," by Demmel and
 *                        Kahan, LAPACK Working Note #3.
 * @param[out]    m       The total number of eigenvalues found. `0<=m<=n`.
 *                        If `range='A'`, `m=n`, and if `range='I'`, `m=iu-il+1`.
 * @param[out]    W       Array of dimension (`n`).
 *                        On normal exit, the first `m` elements contain the selected
 *                        eigenvalues in ascending order.
 * @param[out]    Z       Array of dimension (`ldz`, `max(1,m)`).
 *                        If `jobz='V'`, then if `info=0`, the first `m` columns of `Z`
 *                        contain the orthonormal eigenvectors of the matrix A
 *                        corresponding to the selected eigenvalues, with column `i`
 *                        of `Z` holding the eigenvector associated with `W[i]`.
 *                        If an eigenvector fails to converge, then that column of `Z`
 *                        contains the latest approximation to the eigenvector, and the
 *                        index of the eigenvector is returned in `ifail`.
 *                        If `jobz='N'`, then `Z` is not referenced.
 *                        Note: the user must ensure that at least `max(1,m)` columns are
 *                        supplied in the array `Z`; if `range='V'`, the exact value of `m`
 *                        is not known in advance and an upper bound must be used.
 * @param[in]     ldz     The leading dimension of the array `Z`. `ldz>=1`, and if
 *                        `jobz='V'`, `ldz>=max(1,n)`.
 * @param[out]    work    Array of dimension (`max(1,lwork)`).
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The length of the array `work`. `lwork>=1`, when `n<=1`;
 *                        otherwise
 *                        If `jobz='N'` and `n>1`, `lwork` must be queried.
 *                        @rst
 *                        .. code-block:: text
 *
 *                            LWORK = MAX(1, 8*N, dimension) where
 *                            dimension = max(stage1,stage2) + (KD+1)*N + 3*N
 *                                      = N*KD + N*max(KD+1,FACTOPTNB)
 *                                        + max(2*KD*KD, KD*NTHREADS)
 *                                        + (KD+1)*N + 3*N
 *                        @endrst
 *                        where KD is the blocking size of the reduction,
 *                        FACTOPTNB is the blocking used by the QR or LQ
 *                        algorithm, usually FACTOPTNB=128 is a good choice,
 *                        NTHREADS is the number of threads used when
 *                        openMP compilation is enabled, otherwise =1.
 *                        If `jobz='V'` and `n>1`, `lwork` must be queried. Not yet
 *                        available.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` array, returns
 *                        this value as the first entry of the `work` array, and no error
 *                        message related to `lwork` is issued by XERBLA.
 * @param[out]    iwork   Array of dimension (`5*n`).
 * @param[out]    ifail   Array of dimension (`n`).
 *                        If `jobz='V'`, then if `info=0`, the first `m` elements of
 *                        `ifail` are -1. If `info>0`, then `ifail` contains the
 *                        indices of the eigenvectors that failed to converge.
 *                        If `jobz='N'`, then `ifail` is not referenced.
 * @param[out]    info
 *                        - `info=0`: successful exit
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                        - `info>0`: if `info=i`, and i is:
 *                          - `<=n`: then i eigenvectors failed to converge in
 *                            SSTEIN; their indices are stored in `ifail`.
 *                          - `>n`: SSTEBZ returned `info=i-n`;
 *                            see SSTEBZ for details.
 *
 * @par Further Details:
 * @rst
 * All details about the 2stage techniques are available in:
 *
 * Azzam Haidar, Hatem Ltaief, and Jack Dongarra.
 * Parallel reduction to condensed forms for symmetric eigenvalue problems
 * using aggregated fine-grained and memory-aware kernels. In Proceedings
 * of 2011 International Conference for High Performance Computing,
 * Networking, Storage and Analysis (SC '11), New York, NY, USA,
 * Article 8 , 11 pages.
 * https://doi.org/10.1145/2063384.2063394
 *
 * A. Haidar, J. Kurzak, P. Luszczek, 2013.
 * An improved parallel singular value algorithm and its implementation
 * for multicore hardware, In Proceedings of 2013 International Conference
 * for High Performance Computing, Networking, Storage and Analysis (SC '13).
 * Denver, Colorado, USA, 2013.
 * Article 90, 12 pages.
 * https://doi.org/10.1145/2503210.2503292
 *
 * A. Haidar, R. Solca, S. Tomov, T. Schulthess and J. Dongarra.
 * A novel hybrid CPU-GPU generalized eigensolver for electronic structure
 * calculations based on fine-grained memory aware tasks.
 * International Journal of High Performance Computing Applications.
 * Volume 28 Issue 2, Pages 196-209, May 2014.
 * https://doi.org/10.1177/1094342013502097
 * @endrst
 */
void ssyevx_2stage(
    const char* jobz,
    const char* range,
    const char* uplo,
    const INT n,
    f32* restrict A,
    const INT lda,
    const f32 vl,
    const f32 vu,
    const INT il,
    const INT iu,
    const f32 abstol,
    INT* m,
    f32* restrict W,
    f32* restrict Z,
    const INT ldz,
    f32* restrict work,
    const INT lwork,
    INT* restrict iwork,
    INT* restrict ifail,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT alleig, indeig, lower, lquery, test, valeig, wantz;
    INT i, iinfo, indd, inde, indee, indibl;
    INT indisp, indiwo, indtau, indwkn, indwrk, iscale;
    INT itmp1, j, jj, llwork, llwrkn;
    INT nsplit, lwmin, lhtrd = 0, lwtrd, kd, ib, indhous;
    f32 abstll, anrm, bignum, eps, rmax, rmin, safmin;
    f32 sigma = 0.0f, smlnum, tmp1, vll, vuu;

    lower = (uplo[0] == 'L' || uplo[0] == 'l');
    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    alleig = (range[0] == 'A' || range[0] == 'a');
    valeig = (range[0] == 'V' || range[0] == 'v');
    indeig = (range[0] == 'I' || range[0] == 'i');
    lquery = (lwork == -1);

    *info = 0;
    if (!(jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -1;
    } else if (!alleig && !valeig && !indeig) {
        *info = -2;
    } else if (!lower && !(uplo[0] == 'U' || uplo[0] == 'u')) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -6;
    } else {
        if (valeig) {
            if (n > 0 && vu <= vl) {
                *info = -8;
            }
        } else if (indeig) {
            if (il < 0 || il > (0 > n - 1 ? 0 : n - 1)) {
                *info = -9;
            } else if (iu < ((n - 1) < il ? (n - 1) : il) || iu > n - 1) {
                *info = -10;
            }
        }
    }
    if (*info == 0) {
        if (ldz < 1 || (wantz && ldz < n)) {
            *info = -15;
        }
    }

    if (*info == 0) {
        if (n <= 1) {
            lwmin = 1;
            work[0] = sroundup_lwork(lwmin);
        } else {
            kd = ilaenv2stage(1, "SSYTRD_2STAGE", jobz, n, -1, -1, -1);
            ib = ilaenv2stage(2, "SSYTRD_2STAGE", jobz, n, kd, -1, -1);
            lhtrd = ilaenv2stage(3, "SSYTRD_2STAGE", jobz, n, kd, ib, -1);
            lwtrd = ilaenv2stage(4, "SSYTRD_2STAGE", jobz, n, kd, ib, -1);
            lwmin = (8 * n > 3 * n + lhtrd + lwtrd) ? 8 * n : 3 * n + lhtrd + lwtrd;
            work[0] = (f32)lwmin;
        }

        if (lwork < lwmin && !lquery) {
            *info = -17;
        }
    }

    if (*info != 0) {
        xerbla("SSYEVX_2STAGE", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    *m = 0;
    if (n == 0) {
        return;
    }

    if (n == 1) {
        if (alleig || indeig) {
            *m = 1;
            W[0] = A[0];
        } else {
            if (vl < A[0] && vu >= A[0]) {
                *m = 1;
                W[0] = A[0];
            }
        }
        if (wantz) {
            Z[0] = ONE;
            ifail[0] = -1;
        }
        return;
    }

    safmin = slamch("Safe minimum");
    eps = slamch("Precision");
    smlnum = safmin / eps;
    bignum = ONE / smlnum;
    rmin = sqrtf(smlnum);
    rmax = sqrtf(bignum);
    rmax = (rmax < ONE / sqrtf(sqrtf(safmin))) ? rmax : ONE / sqrtf(sqrtf(safmin));

    iscale = 0;
    abstll = abstol;
    if (valeig) {
        vll = vl;
        vuu = vu;
    } else {
        vll = ZERO;
        vuu = ZERO;
    }
    anrm = slansy("M", uplo, n, A, lda, work);
    if (anrm > ZERO && anrm < rmin) {
        iscale = 1;
        sigma = rmin / anrm;
    } else if (anrm > rmax) {
        /* An infinite norm gives SIGMA = 0; leave such a matrix
         * unscaled so that VL and VU remain a valid interval. */
        sigma = rmax / anrm;
        if (sigma > ZERO)
            iscale = 1;
    }
    if (iscale == 1) {
        if (lower) {
            for (j = 0; j < n; j++) {
                cblas_sscal(n - j, sigma, &A[j + j * lda], 1);
            }
        } else {
            for (j = 0; j < n; j++) {
                cblas_sscal(j + 1, sigma, &A[j * lda], 1);
            }
        }
        if (abstol > 0) {
            abstll = abstol * sigma;
        }
        if (valeig) {
            vll = vl * sigma;
            vuu = vu * sigma;
        }
    }

    indtau = 0;
    inde = indtau + n;
    indd = inde + n;
    indhous = indd + n;
    indwrk = indhous + lhtrd;
    llwork = lwork - indwrk;

    ssytrd_2stage(jobz, uplo, n, A, lda, &work[indd],
                  &work[inde], &work[indtau], &work[indhous],
                  lhtrd, &work[indwrk], llwork, &iinfo);

    test = 0;
    if (indeig) {
        if (il == 0 && iu == n - 1) {
            test = 1;
        }
    }
    if ((alleig || test) && abstol <= ZERO) {
        cblas_scopy(n, &work[indd], 1, W, 1);
        indee = indwrk + 2 * n;
        if (!wantz) {
            cblas_scopy(n - 1, &work[inde], 1, &work[indee], 1);
            ssterf(n, W, &work[indee], info);
        } else {
            slacpy("A", n, n, A, lda, Z, ldz);
            sorgtr(uplo, n, Z, ldz, &work[indtau],
                   &work[indwrk], llwork, &iinfo);
            cblas_scopy(n - 1, &work[inde], 1, &work[indee], 1);
            ssteqr(jobz, n, W, &work[indee], Z, ldz,
                   &work[indwrk], info);
            if (*info == 0) {
                for (i = 0; i < n; i++) {
                    ifail[i] = -1;
                }
            }
        }
        if (*info == 0) {
            *m = n;
            goto L40;
        }
        *info = 0;
    }

    indibl = 0;
    indisp = indibl + n;
    indiwo = indisp + n;
    sstebz(range, wantz ? "B" : "E", n, vll, vuu, il, iu, abstll,
           &work[indd], &work[inde], m, &nsplit, W,
           &iwork[indibl], &iwork[indisp], &work[indwrk],
           &iwork[indiwo], &iinfo);
    if (iinfo != 0) {
        *info = n + iinfo;
        if (iinfo != 1)
            goto L40;
    }

    if (wantz) {
        sstein(n, &work[indd], &work[inde], *m, W,
               &iwork[indibl], &iwork[indisp], Z, ldz,
               &work[indwrk], &iwork[indiwo], ifail, &iinfo);
        if (iinfo != 0 && *info == 0)
            *info = iinfo;

        indwkn = inde;
        llwrkn = lwork - indwkn;
        sormtr("L", uplo, "N", n, *m, A, lda, &work[indtau],
               Z, ldz, &work[indwkn], llwrkn, &iinfo);
    }

L40:
    if (iscale == 1)
        cblas_sscal(*m, ONE / sigma, W, 1);

    if (wantz) {
        for (j = 0; j < *m - 1; j++) {
            i = -1;
            tmp1 = W[j];
            for (jj = j + 1; jj < *m; jj++) {
                if (W[jj] < tmp1) {
                    i = jj;
                    tmp1 = W[jj];
                }
            }

            if (i >= 0) {
                itmp1 = iwork[indibl + i];
                W[i] = W[j];
                iwork[indibl + i] = iwork[indibl + j];
                W[j] = tmp1;
                iwork[indibl + j] = itmp1;
                cblas_sswap(n, &Z[i * ldz], 1, &Z[j * ldz], 1);
                if (*info != 0) {
                    itmp1 = ifail[i];
                    ifail[i] = ifail[j];
                    ifail[j] = itmp1;
                }
            }
        }
    }

    work[0] = sroundup_lwork(lwmin);
}
