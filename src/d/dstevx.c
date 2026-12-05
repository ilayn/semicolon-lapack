/**
 * @file dstevx.c
 * @brief DSTEVX computes selected eigenvalues and, optionally, eigenvectors
 *        of a real symmetric tridiagonal matrix A.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_double.h"

/**
 * DSTEVX computes selected eigenvalues and, optionally, eigenvectors
 * of a real symmetric tridiagonal matrix A. Eigenvalues and
 * eigenvectors can be selected by specifying either a range of values
 * or a range of indices for the desired eigenvalues.
 *
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
 * @param[in]     range
 *                       - `'A'`: all eigenvalues will be found.
 *                       - `'V'`: all eigenvalues in the half-open interval (`vl`,`vu`]
 *                         will be found.
 *                       - `'I'`: the `il`-th through `iu`-th eigenvalues will be found.
 * @param[in]     n      The order of the matrix. `n>=0`.
 * @param[in,out] D      Array of dimension (`n`).
 *                       On entry, the `n` diagonal elements of the tridiagonal matrix
 *                       A.
 *                       On exit, `D` may be multiplied by a constant factor chosen
 *                       to avoid over/underflow in computing the eigenvalues.
 * @param[in,out] E      Array of dimension (`max(1,n-1)`).
 *                       On entry, the (`n-1`) subdiagonal elements of the tridiagonal
 *                       matrix A in elements 0 to `n-2` of `E`.
 *                       On exit, `E` may be multiplied by a constant factor chosen
 *                       to avoid over/underflow in computing the eigenvalues.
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
 *                       where EPS is the machine precision. If `abstol` is less
 *                       than or equal to zero, then `EPS*|T|` will be used in
 *                       its place, where `|T|` is the 1-norm of the tridiagonal
 *                       matrix.
 *                       Eigenvalues will be computed most accurately when `abstol` is
 *                       set to twice the underflow threshold `2*DLAMCH('S')`, not zero.
 *                       If this routine returns with `info>0`, indicating that some
 *                       eigenvectors did not converge, try setting `abstol` to
 *                       `2*DLAMCH('S')`.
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
 *                       If an eigenvector fails to converge (`info>0`), then that
 *                       column of `Z` contains the latest approximation to the
 *                       eigenvector, and the index of the eigenvector is returned
 *                       in `ifail`. If `jobz='N'`, then `Z` is not referenced.
 *                       Note: the user must ensure that at least `max(1,m)` columns are
 *                       supplied in the array `Z`; if `range='V'`, the exact value of `m`
 *                       is not known in advance and an upper bound must be used.
 * @param[in]     ldz    The leading dimension of the array `Z`. `ldz>=1`, and if
 *                       `jobz='V'`, `ldz>=max(1,n)`.
 * @param[out]    work   Array of dimension (`5*n`).
 * @param[out]    iwork  Array of dimension (`5*n`).
 * @param[out]    ifail  Array of dimension (`n`).
 *                       If `jobz='V'`, then if `info=0`, the first `m` elements of
 *                       `ifail` are -1. If `info>0`, then `ifail` contains the
 *                       indices of the eigenvectors that failed to converge.
 *                       If `jobz='N'`, then `ifail` is not referenced.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: if `info=i`, and i is:
 *                         - `<=n`: then i eigenvectors failed to converge in
 *                           DSTEIN; their indices are stored in `ifail`.
 *                         - `>n`: DSTEBZ returned `info=i-n`;
 *                           see DSTEBZ for details.
 */
void dstevx(const char* jobz, const char* range, const INT n,
            f64* restrict D, f64* restrict E,
            const f64 vl, const f64 vu,
            const INT il, const INT iu, const f64 abstol,
            INT* m, f64* restrict W,
            f64* restrict Z, const INT ldz,
            f64* restrict work, INT* restrict iwork,
            INT* restrict ifail, INT* info)
{
    const f64 ZERO = 0.0;
    const f64 ONE = 1.0;

    /* Test the input parameters. */
    INT wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    INT alleig = (range[0] == 'A' || range[0] == 'a');
    INT valeig = (range[0] == 'V' || range[0] == 'v');
    INT indeig = (range[0] == 'I' || range[0] == 'i');

    *info = 0;
    if (!wantz && !(jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -1;
    } else if (!alleig && !valeig && !indeig) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else {
        if (valeig) {
            if (n > 0 && vu <= vl)
                *info = -7;
        } else if (indeig) {
            if (il < 0 || il > (0 > n - 1 ? 0 : n - 1)) {
                *info = -8;
            } else if (iu < ((n - 1) < il ? (n - 1) : il) || iu > n - 1) {
                *info = -9;
            }
        }
    }
    if (*info == 0) {
        if (ldz < 1 || (wantz && ldz < n))
            *info = -14;
    }

    if (*info != 0) {
        xerbla("DSTEVX", -(*info));
        return;
    }

    /* Quick return if possible */
    *m = 0;
    if (n == 0)
        return;

    if (n == 1) {
        if (alleig || indeig) {
            *m = 1;
            W[0] = D[0];
        } else {
            if (vl < D[0] && vu >= D[0]) {
                *m = 1;
                W[0] = D[0];
            }
        }
        if (wantz) {
            Z[0] = ONE;
            ifail[0] = -1;
        }
        return;
    }

    /* Get machine constants. */
    f64 safmin = dlamch("S");
    f64 eps = dlamch("P");
    f64 smlnum = safmin / eps;
    f64 bignum = ONE / smlnum;
    f64 rmin = sqrt(smlnum);
    f64 rmax_val = sqrt(bignum);
    f64 rmax2 = ONE / sqrt(sqrt(safmin));
    f64 rmax = rmax_val < rmax2 ? rmax_val : rmax2;

    /* Scale matrix to allowable range, if necessary. */
    INT iscale = 0;
    f64 abstll = abstol;
    f64 vll = ZERO, vuu = ZERO;
    if (valeig) {
        vll = vl;
        vuu = vu;
    }
    f64 tnrm = dlanst("M", n, D, E);
    f64 sigma = ZERO;
    if (tnrm > ZERO && tnrm < rmin) {
        iscale = 1;
        sigma = rmin / tnrm;
    } else if (tnrm > rmax) {
        /* An infinite norm gives SIGMA = 0; leave such a matrix
         * unscaled so that VL and VU remain a valid interval. */
        sigma = rmax / tnrm;
        if (sigma > ZERO)
            iscale = 1;
    }
    if (iscale == 1) {
        cblas_dscal(n, sigma, D, 1);
        cblas_dscal(n - 1, sigma, E, 1);

        /* Scale a positive ABSTOL with the matrix.  Keep the product
         * positive, as DSTEBZ takes ABSTOL <= 0 as a request for its
         * default tolerance EPS*|T|, and cap ABSTOL at |T| so that the
         * product cannot overflow. */
        if (abstol > ZERO) {
            abstll = ((abstol < tnrm) ? abstol : tnrm) * sigma;
            abstll = (abstll > safmin) ? abstll : safmin;
        }
        if (valeig) {
            vll = vl * sigma;
            vuu = vu * sigma;
        }
    }

    /* If all eigenvalues are desired and ABSTOL is less than or equal to
     * zero, then call DSTERF or DSTEQR. If this fails for some eigenvalue,
     * then try DSTEBZ. */
    INT test = 0;
    if (indeig) {
        if (il == 0 && iu == n - 1)
            test = 1;
    }
    if ((alleig || test) && abstol <= ZERO) {
        cblas_dcopy(n, D, 1, W, 1);
        cblas_dcopy(n - 1, E, 1, work, 1);
        INT indwrk = n;
        if (!wantz) {
            dsterf(n, W, work, info);
        } else {
            dsteqr("I", n, W, work, Z, ldz, &work[indwrk], info);
            if (*info == 0) {
                for (INT i = 0; i < n; i++)
                    ifail[i] = -1;
            }
        }
        if (*info == 0) {
            *m = n;
            goto rescale;
        }
        *info = 0;
    }

    /* Otherwise, call DSTEBZ and, if eigenvectors are desired, DSTEIN. */
    const char* order_str;
    if (wantz) {
        order_str = "B";
    } else {
        order_str = "E";
    }

    INT iinfo;
    INT nsplit;
    dstebz(range, order_str, n, vll, vuu, il, iu, abstll, D, E,
           m, &nsplit, W, iwork, &iwork[n], &work[0], &iwork[2 * n], &iinfo);
    if (iinfo != 0) {
        *info = n + iinfo;
        if (iinfo != 1)
            goto rescale;
    }

    if (wantz) {
        dstein(n, D, E, *m, W, iwork, &iwork[n],
               Z, ldz, &work[0], &iwork[2 * n], ifail, &iinfo);
        if (iinfo != 0 && *info == 0)
            *info = iinfo;
    }

    /* If matrix was scaled, then rescale eigenvalues appropriately. */
rescale:
    if (iscale == 1)
        cblas_dscal(*m, ONE / sigma, W, 1);

    /* If eigenvalues are not in order, then sort them, along with
     * eigenvectors. */
    if (wantz) {
        for (INT j = 0; j < *m - 1; j++) {
            INT imin = 0;
            f64 tmp1 = W[j];
            for (INT jj = j + 1; jj < *m; jj++) {
                if (W[jj] < tmp1) {
                    imin = jj;
                    tmp1 = W[jj];
                }
            }

            if (imin != 0) {
                INT itmp1 = iwork[imin];
                W[imin] = W[j];
                iwork[imin] = iwork[j];
                W[j] = tmp1;
                iwork[j] = itmp1;
                cblas_dswap(n, &Z[0 + imin * ldz], 1, &Z[0 + j * ldz], 1);
                if (*info != 0) {
                    itmp1 = ifail[imin];
                    ifail[imin] = ifail[j];
                    ifail[j] = itmp1;
                }
            }
        }
    }
}
