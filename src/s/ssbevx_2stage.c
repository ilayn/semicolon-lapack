/**
 * @file ssbevx_2stage.c
 * @brief SSBEVX_2STAGE computes selected eigenvalues and, optionally,
 *        eigenvectors of a real symmetric band matrix A using the 2stage
 *        technique for the reduction to tridiagonal.
 */

#include "semicolon_lapack_single.h"
#include "semicolon_cblas.h"
#include <math.h>

/**
 * SSBEVX_2STAGE computes selected eigenvalues and, optionally, eigenvectors
 * of a real symmetric band matrix A using the 2stage technique for
 * the reduction to tridiagonal. Eigenvalues and eigenvectors can
 * be selected by specifying either a range of values or a range of
 * indices for the desired eigenvalues.
 *
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
 *                         Not available in this release.
 * @param[in]     range
 *                       - `'A'`: all eigenvalues will be found;
 *                       - `'V'`: all eigenvalues in the half-open interval (`vl`,`vu`]
 *                         will be found;
 *                       - `'I'`: the `il`-th through `iu`-th eigenvalues will be found.
 * @param[in]     uplo
 *                       - `'U'`: Upper triangle of A is stored;
 *                       - `'L'`: Lower triangle of A is stored.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     kd     The number of superdiagonals of the matrix A if `uplo='U'`,
 *                       or the number of subdiagonals if `uplo='L'`. `kd>=0`.
 * @param[in,out] AB     Array of dimension (`ldab`, `n`).
 *                       On entry, the upper or lower triangle of the symmetric band
 *                       matrix A, stored in the first `kd+1` rows of the array. The
 *                       j-th column of A is stored in the j-th column of the array `AB`
 *                       as follows:
 *                       if `uplo='U'`, `AB[kd+i-j + j*ldab] = A(i,j)` for
 *                       `max(0,j-kd)<=i<=j`;
 *                       if `uplo='L'`, `AB[i-j + j*ldab] = A(i,j)` for
 *                       `j<=i<=min(n-1,j+kd)`.
 *                       On exit, `AB` is overwritten by values generated during the
 *                       reduction to tridiagonal form. If `uplo='U'`, the first
 *                       superdiagonal and the diagonal of the tridiagonal matrix T
 *                       are returned in rows `kd-1` and `kd` of `AB`, and if `uplo='L'`,
 *                       the diagonal and first subdiagonal of T are returned in the
 *                       first two rows of `AB`.
 * @param[in]     ldab   The leading dimension of the array `AB`. `ldab>=kd+1`.
 * @param[out]    Q      Array of dimension (`ldq`, `n`).
 *                       If `jobz='V'`, the `n`-by-`n` orthogonal matrix used in the
 *                       reduction to tridiagonal form.
 *                       If `jobz='N'`, the array `Q` is not referenced.
 * @param[in]     ldq    The leading dimension of the array `Q`. If `jobz='V'`, then
 *                       `ldq>=max(1,n)`.
 * @param[in]     vl     If `range='V'`, the lower bound of the interval to
 *                       be searched for eigenvalues. `vl<vu`.
 *                       Not referenced if `range='A'` or `'I'`.
 * @param[in]     vu     If `range='V'`, the upper bound of the interval to
 *                       be searched for eigenvalues. `vl<vu`.
 *                       Not referenced if `range='A'` or `'I'`.
 * @param[in]     il     If `range='I'`, the index of the
 *                       smallest eigenvalue to be returned.
 *                       `0<=il<=iu<=n-1`, if `n>0`; `il=0` and `iu=-1` if `n=0`.
 *                       Not referenced if `range='A'` or `'V'`.
 * @param[in]     iu     If `range='I'`, the index of the
 *                       largest eigenvalue to be returned.
 *                       `0<=il<=iu<=n-1`, if `n>0`; `il=0` and `iu=-1` if `n=0`.
 *                       Not referenced if `range='A'` or `'V'`.
 * @param[in]     abstol The absolute error tolerance for the eigenvalues.
 *                       An approximate eigenvalue is accepted as converged
 *                       when it is determined to lie in an interval [a,b]
 *                       of width less than or equal to `abstol + EPS*max(|a|,|b|)`,
 *                       where EPS is the machine precision. If `abstol` is less than
 *                       or equal to zero, then `EPS*|T|` will be used in its place,
 *                       where `|T|` is the 1-norm of the tridiagonal matrix obtained
 *                       by reducing `AB` to tridiagonal form.
 *                       Eigenvalues will be computed most accurately when `abstol` is
 *                       set to twice the underflow threshold `2*SLAMCH('S')`, not zero.
 *                       If this routine returns with `info>0`, indicating that some
 *                       eigenvectors did not converge, try setting `abstol` to
 *                       `2*SLAMCH('S')`.
 *                       See "Computing Small Singular Values of Bidiagonal Matrices
 *                       with Guaranteed High Relative Accuracy," by Demmel and
 *                       Kahan, LAPACK Working Note #3.
 * @param[out]    m      The total number of eigenvalues found. `0<=m<=n`.
 *                       If `range='A'`, `m=n`, and if `range='I'`, `m=iu-il+1`.
 * @param[out]    W      Array of dimension (`n`).
 *                       The first `m` elements contain the selected eigenvalues in
 *                       ascending order.
 * @param[out]    Z      Array of dimension (`ldz`, `max(1,m)`).
 *                       If `jobz='V'`, then if `info=0`, the first `m` columns of `Z`
 *                       contain the orthonormal eigenvectors of the matrix A
 *                       corresponding to the selected eigenvalues, with column `i`
 *                       of `Z` holding the eigenvector associated with `W[i]`.
 *                       If an eigenvector fails to converge, then that column of `Z`
 *                       contains the latest approximation to the eigenvector, and the
 *                       index of the eigenvector is returned in `ifail`.
 *                       If `jobz='N'`, then `Z` is not referenced.
 *                       Note: the user must ensure that at least `max(1,m)` columns are
 *                       supplied in the array `Z`; if `range='V'`, the exact value of `m`
 *                       is not known in advance and an upper bound must be used.
 * @param[in]     ldz    The leading dimension of the array `Z`. `ldz>=1`, and if
 *                       `jobz='V'`, `ldz>=max(1,n)`.
 * @param[out]    work   Array of dimension (`lwork`).
 * @param[in]     lwork  The length of the array `work`. `lwork>=1`, when `n<=1`;
 *                       otherwise
 *                       If `jobz='N'` and `n>1`, `lwork` must be queried.
 *                       `lwork = max(1, dimension)` where
 *                       `dimension = 6*n + max(4*n, (2*kd+1)*n + kd*NTHREADS)`
 *                       where `kd` is the size of the band.
 *                       NTHREADS is the number of threads used when
 *                       openMP compilation is enabled, otherwise =1.
 *                       If `jobz='V'` and `n>1`, `lwork` must be queried. Not yet available.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    iwork  Array of dimension (`5*n`).
 * @param[out]    ifail  Array of dimension (`n`).
 *                       If `jobz='V'`, then if `info=0`, the first `m` elements of
 *                       `ifail` are -1. If `info>0`, then `ifail` contains the
 *                       indices of the eigenvectors that failed to converge.
 *                       If `jobz='N'`, then `ifail` is not referenced.
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info>0`: if `info=i`, and i is:
 *                         - `<=n`: then i eigenvectors failed to converge in
 *                           SSTEIN; their indices are stored in `ifail`.
 *                         - `>n`: SSTEBZ returned `info=i-n`;
 *                           see SSTEBZ for details.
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
void ssbevx_2stage(
    const char* jobz,
    const char* range,
    const char* uplo,
    const INT n,
    const INT kd,
    f32* restrict AB,
    const INT ldab,
    f32* restrict Q,
    const INT ldq,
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

    INT alleig, indeig, lower, test, valeig, wantz, lquery;
    char order;
    INT i, iinfo, indd, inde, indee, indibl;
    INT indisp, indiwo, indwrk, iscale, itmp1, j, jj;
    INT llwork, lwmin, lhtrd = 0, lwtrd, ib, indhous, nsplit;
    f32 abstll, anrm, bignum, eps, rmax, rmin, safmin;
    f32 sigma = 0.0f, smlnum, tmp1, vll, vuu;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    alleig = (range[0] == 'A' || range[0] == 'a');
    valeig = (range[0] == 'V' || range[0] == 'v');
    indeig = (range[0] == 'I' || range[0] == 'i');
    lower = (uplo[0] == 'L' || uplo[0] == 'l');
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
    } else if (kd < 0) {
        *info = -5;
    } else if (ldab < kd + 1) {
        *info = -7;
    } else if (wantz && ldq < ((1 > n) ? 1 : n)) {
        *info = -9;
    } else {
        if (valeig) {
            if (n > 0 && vu <= vl) {
                *info = -11;
            }
        } else if (indeig) {
            if (il < 0 || il > ((0 > n - 1) ? 0 : n - 1)) {
                *info = -12;
            } else if (iu < ((n - 1 < il) ? n - 1 : il) || iu > n - 1) {
                *info = -13;
            }
        }
    }
    if (*info == 0) {
        if (ldz < 1 || (wantz && ldz < n)) {
            *info = -18;
        }
    }

    if (*info == 0) {
        if (n <= 1) {
            lwmin = 1;
            work[0] = sroundup_lwork(lwmin);
        } else {
            ib = ilaenv2stage(2, "SSYTRD_SB2ST", jobz, n, kd, -1, -1);
            lhtrd = ilaenv2stage(3, "SSYTRD_SB2ST", jobz, n, kd, ib, -1);
            lwtrd = ilaenv2stage(4, "SSYTRD_SB2ST", jobz, n, kd, ib, -1);
            /* WORK holds D, E and the Householder vectors (2*N+LHTRD),
             * then the workspace of SSYTRD_SB2ST (LWTRD) or of SSTEBZ
             * (4*N), which also covers the copy of E for SSTERF. */
            lwmin = 2 * n + lhtrd + ((4 * n > lwtrd) ? 4 * n : lwtrd);
            work[0] = sroundup_lwork(lwmin);
        }

        if (lwork < lwmin && !lquery) {
            *info = -20;
        }
    }

    if (*info != 0) {
        xerbla("SSBEVX_2STAGE ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    *m = 0;
    if (n == 0) {
        return;
    }

    if (n == 1) {
        *m = 1;
        if (lower) {
            tmp1 = AB[0];
        } else {
            tmp1 = AB[kd];
        }
        if (valeig) {
            if (!(vl < tmp1 && vu >= tmp1)) {
                *m = 0;
            }
        }
        if (wantz)
            Q[0] = ONE;
        if (*m == 1) {
            W[0] = tmp1;
            if (wantz) {
                Z[0] = ONE;
                ifail[0] = -1;
            }
        }
        return;
    }

    safmin = slamch("Safe minimum");
    eps = slamch("Precision");
    smlnum = safmin / eps;
    bignum = ONE / smlnum;
    rmin = sqrtf(smlnum);
    rmax = (sqrtf(bignum) < ONE / sqrtf(sqrtf(safmin))) ? sqrtf(bignum) : ONE / sqrtf(sqrtf(safmin));

    iscale = 0;
    abstll = abstol;
    if (valeig) {
        vll = vl;
        vuu = vu;
    } else {
        vll = ZERO;
        vuu = ZERO;
    }
    anrm = slansb("M", uplo, n, kd, AB, ldab, work);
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
            slascl("B", kd, kd, ONE, sigma, n, n, AB, ldab, info);
        } else {
            slascl("Q", kd, kd, ONE, sigma, n, n, AB, ldab, info);
        }
        if (abstol > 0) {
            abstll = abstol * sigma;
        }
        if (valeig) {
            vll = vl * sigma;
            vuu = vu * sigma;
        }
    }

    indd = 0;
    inde = indd + n;
    indhous = inde + n;
    indwrk = indhous + lhtrd;
    llwork = lwork - indwrk;

    ssytrd_sb2st("N", jobz, uplo, n, kd, AB, ldab,
                 &work[indd], &work[inde], &work[indhous], lhtrd,
                 &work[indwrk], llwork, &iinfo);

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
            slacpy("A", n, n, Q, ldq, Z, ldz);
            cblas_scopy(n - 1, &work[inde], 1, &work[indee], 1);
            ssteqr(jobz, n, W, &work[indee], Z, ldz, &work[indwrk], info);
            if (*info == 0) {
                for (i = 0; i < n; i++) {
                    ifail[i] = -1;
                }
            }
        }
        if (*info == 0) {
            *m = n;
            goto L30;
        }
        *info = 0;
    }

    if (wantz) {
        order = 'B';
    } else {
        order = 'E';
    }
    indibl = 0;
    indisp = indibl + n;
    indiwo = indisp + n;
    {
        char range_str[2] = {range[0], '\0'};
        char order_str[2] = {order, '\0'};
        sstebz(range_str, order_str, n, vll, vuu, il, iu, abstll,
               &work[indd], &work[inde], m, &nsplit, W,
               &iwork[indibl], &iwork[indisp], &work[indwrk],
               &iwork[indiwo], &iinfo);
    }
    if (iinfo != 0) {
        *info = n + iinfo;
        if (iinfo != 1)
            goto L30;
    }

    if (wantz) {
        sstein(n, &work[indd], &work[inde], *m, W,
               &iwork[indibl], &iwork[indisp], Z, ldz,
               &work[indwrk], &iwork[indiwo], ifail, &iinfo);
        if (iinfo != 0 && *info == 0)
            *info = iinfo;

        for (j = 0; j < *m; j++) {
            cblas_scopy(n, &Z[j * ldz], 1, work, 1);
            cblas_sgemv(CblasColMajor, CblasNoTrans, n, n, ONE, Q, ldq,
                        work, 1, ZERO, &Z[j * ldz], 1);
        }
    }

L30:
    if (iscale == 1)
        cblas_sscal(*m, ONE / sigma, W, 1);

    if (wantz) {
        for (j = 0; j < *m - 1; j++) {
            i = 0;
            tmp1 = W[j];
            for (jj = j + 1; jj < *m; jj++) {
                if (W[jj] < tmp1) {
                    i = jj;
                    tmp1 = W[jj];
                }
            }

            if (i != 0) {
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
