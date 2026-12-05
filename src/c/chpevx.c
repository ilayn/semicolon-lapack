/**
 * @file chpevx.c
 * @brief CHPEVX computes selected eigenvalues and, optionally, eigenvectors
 *        of a complex Hermitian matrix in packed storage.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CHPEVX computes selected eigenvalues and, optionally, eigenvectors
 * of a complex Hermitian matrix A in packed storage.
 * Eigenvalues/vectors can be selected by specifying either a range of
 * values or a range of indices for the desired eigenvalues.
 *
 * @param[in]     jobz
 *                        - `'N'`: Compute eigenvalues only;
 *                        - `'V'`: Compute eigenvalues and eigenvectors.
 * @param[in]     range
 *                        - `'A'`: all eigenvalues will be found;
 *                        - `'V'`: all eigenvalues in the half-open interval (`vl`,`vu`]
 *                          will be found;
 *                        - `'I'`: the `il`-th through `iu`-th eigenvalues will be found.
 * @param[in]     uplo
 *                        - `'U'`: Upper triangle of A is stored;
 *                        - `'L'`: Lower triangle of A is stored.
 * @param[in]     n       The order of the matrix A. `n>=0`.
 * @param[in,out] AP      Array of dimension (`n*(n+1)/2`).
 *                        On entry, the upper or lower triangle of the Hermitian matrix
 *                        A, packed columnwise in a linear array. The j-th column of A
 *                        is stored in the array `AP` as follows:
 *                        if `uplo='U'`, `AP[i + j*(j+1)/2] = A(i,j)` for `0<=i<=j`;
 *                        if `uplo='L'`, `AP[i + j*(2*n-j-1)/2] = A(i,j)` for
 *                        `j<=i<=n-1`.
 *                        On exit, `AP` is overwritten by values generated during the
 *                        reduction to tridiagonal form. If `uplo='U'`, the diagonal
 *                        and first superdiagonal of the tridiagonal matrix T overwrite
 *                        the corresponding elements of A, and if `uplo='L'`, the
 *                        diagonal and first subdiagonal of T overwrite the
 *                        corresponding elements of A.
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
 *                        by reducing `AP` to tridiagonal form.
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
 *                        If `info=0`, the selected eigenvalues in ascending order.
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
 * @param[out]    work    Array of dimension (`2*n`).
 * @param[out]    rwork   Array of dimension (`7*n`).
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
 *                            CSTEIN; their indices are stored in `ifail`.
 *                          - `>n`: SSTEBZ returned `info=i-n`;
 *                            see SSTEBZ for details.
 */
void chpevx(const char* jobz, const char* range, const char* uplo,
            const INT n, c64* restrict AP,
            const f32 vl, const f32 vu, const INT il, const INT iu,
            const f32 abstol, INT* m, f32* restrict W,
            c64* restrict Z, const INT ldz,
            c64* restrict work,
            f32* restrict rwork,
            INT* restrict iwork,
            INT* restrict ifail,
            INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const c64 CONE = CMPLXF(1.0f, 0.0f);

    INT alleig, indeig, test, valeig, wantz;
    INT i, iinfo, indd, inde, indee, indisp, indiwk, indrwk;
    INT indtau, indwrk, iscale, itmp1, j, jj, nsplit;
    f32 abstll, anrm, bignum, eps, rmax, rmin, safmin, sigma, smlnum;
    f32 tmp1, vll, vuu;

    *info = 0;
    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    alleig = (range[0] == 'A' || range[0] == 'a');
    valeig = (range[0] == 'V' || range[0] == 'v');
    indeig = (range[0] == 'I' || range[0] == 'i');

    if (!(wantz || (jobz[0] == 'N' || jobz[0] == 'n'))) {
        *info = -1;
    } else if (!(alleig || valeig || indeig)) {
        *info = -2;
    } else if (!((uplo[0] == 'L' || uplo[0] == 'l') ||
                 (uplo[0] == 'U' || uplo[0] == 'u'))) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else {
        if (valeig) {
            if (n > 0 && vu <= vl) {
                *info = -7;
            }
        } else if (indeig) {
            if (il < 0 || il > (0 > n - 1 ? 0 : n - 1)) {
                *info = -8;
            } else if (iu < ((n - 1) < il ? (n - 1) : il) || iu > n - 1) {
                *info = -9;
            }
        }
    }
    if (*info == 0) {
        if (ldz < 1 || (wantz && ldz < n)) {
            *info = -14;
        }
    }

    if (*info != 0) {
        xerbla("CHPEVX", -(*info));
        return;
    }

    *m = 0;
    if (n == 0) {
        return;
    }

    if (n == 1) {
        if (alleig || indeig) {
            *m = 1;
            W[0] = crealf(AP[0]);
        } else {
            if (vl < crealf(AP[0]) && vu >= crealf(AP[0])) {
                *m = 1;
                W[0] = crealf(AP[0]);
            }
        }
        if (wantz) {
            Z[0] = CONE;
            ifail[0] = -1;
        }
        return;
    }

    /* Get machine constants. */

    safmin = slamch("Safe minimum");
    eps = slamch("Precision");
    smlnum = safmin / eps;
    bignum = ONE / smlnum;
    rmin = sqrtf(smlnum);
    rmax = sqrtf(bignum) < ONE / sqrtf(sqrtf(safmin)) ?
           sqrtf(bignum) : ONE / sqrtf(sqrtf(safmin));

    /* Scale matrix to allowable range, if necessary. */

    iscale = 0;
    abstll = abstol;
    if (valeig) {
        vll = vl;
        vuu = vu;
    } else {
        vll = ZERO;
        vuu = ZERO;
    }
    anrm = clanhp("M", uplo, n, AP, rwork);
    if (anrm > ZERO && anrm < rmin) {
        iscale = 1;
        sigma = rmin / anrm;
    } else if (anrm > rmax) {
        /* An infinite norm gives SIGMA = 0; leave such a matrix
         * unscaled so that VL and VU remain a valid interval. */
        sigma = rmax / anrm;
        if (sigma > ZERO) {
            iscale = 1;
        }
    }
    if (iscale == 1) {
        cblas_csscal((n * (n + 1)) / 2, sigma, AP, 1);
        if (abstol > 0) {
            abstll = abstol * sigma;
        }
        if (valeig) {
            vll = vl * sigma;
            vuu = vu * sigma;
        }
    }

    /* Call CHPTRD to reduce Hermitian packed matrix to tridiagonal form. */

    indd = 0;
    inde = indd + n;
    indrwk = inde + n;
    indtau = 0;
    indwrk = indtau + n;
    chptrd(uplo, n, AP, &rwork[indd], &rwork[inde], &work[indtau], &iinfo);

    /*
     * If all eigenvalues are desired and ABSTOL is less than or equal
     * to zero, then call SSTERF or CUPGTR and CSTEQR. If this fails
     * for some eigenvalue, then try SSTEBZ.
     */

    test = 0;
    if (indeig) {
        if (il == 0 && iu == n - 1) {
            test = 1;
        }
    }
    if ((alleig || test) && (abstol <= ZERO)) {
        cblas_scopy(n, &rwork[indd], 1, W, 1);
        indee = indrwk + 2 * n;
        if (!wantz) {
            cblas_scopy(n - 1, &rwork[inde], 1, &rwork[indee], 1);
            ssterf(n, W, &rwork[indee], info);
        } else {
            cupgtr(uplo, n, AP, &work[indtau], Z, ldz, &work[indwrk], &iinfo);
            cblas_scopy(n - 1, &rwork[inde], 1, &rwork[indee], 1);
            csteqr(jobz, n, W, &rwork[indee], Z, ldz, &rwork[indrwk], info);
            if (*info == 0) {
                for (i = 0; i < n; i++) {
                    ifail[i] = -1;
                }
            }
        }
        if (*info == 0) {
            *m = n;
            goto L20;
        }
        *info = 0;
    }

    /* Otherwise, call SSTEBZ and, if eigenvectors are desired, CSTEIN. */

    const char* order;
    if (wantz) {
        order = "B";
    } else {
        order = "E";
    }
    indisp = n;
    indiwk = indisp + n;
    sstebz(range, order, n, vll, vuu, il, iu, abstll,
           &rwork[indd], &rwork[inde], m, &nsplit, W,
           &iwork[0], &iwork[indisp], &rwork[indrwk],
           &iwork[indiwk], &iinfo);
    if (iinfo != 0) {
        *info = n + iinfo;
        if (iinfo != 1)
            goto L20;
    }

    if (wantz) {
        cstein(n, &rwork[indd], &rwork[inde], *m, W,
               &iwork[0], &iwork[indisp], Z, ldz,
               &rwork[indrwk], &iwork[indiwk], ifail, &iinfo);
        if (iinfo != 0 && *info == 0)
            *info = iinfo;

        /* Apply unitary matrix used in reduction to tridiagonal
         * form to eigenvectors returned by CSTEIN. */

        indwrk = indtau + n;
        cupmtr("L", uplo, "N", n, *m, AP, &work[indtau], Z, ldz,
               &work[indwrk], &iinfo);
    }

    /* If matrix was scaled, then rescale eigenvalues appropriately. */

L20:
    if (iscale == 1) {
        cblas_sscal(*m, ONE / sigma, W, 1);
    }

    /* If eigenvalues are not in order, then sort them, along with
     * eigenvectors. */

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
                itmp1 = iwork[i];
                W[i] = W[j];
                iwork[i] = iwork[j];
                W[j] = tmp1;
                iwork[j] = itmp1;
                cblas_cswap(n, &Z[i * ldz], 1, &Z[j * ldz], 1);
                if (*info != 0) {
                    itmp1 = ifail[i];
                    ifail[i] = ifail[j];
                    ifail[j] = itmp1;
                }
            }
        }
    }
}
