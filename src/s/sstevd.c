/**
 * @file sstevd.c
 * @brief SSTEVD computes all eigenvalues and, optionally, eigenvectors of a
 *        real symmetric tridiagonal matrix using divide and conquer.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SSTEVD computes all eigenvalues and, optionally, eigenvectors of a
 * real symmetric tridiagonal matrix. If eigenvectors are desired, it
 * uses a divide and conquer algorithm.
 *
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
 * @param[in]     n      The order of the matrix. `n>=0`.
 * @param[in,out] D      Array of dimension (`n`).
 *                       On entry, the `n` diagonal elements of the tridiagonal matrix
 *                       A.
 *                       On exit, if `info=0`, the eigenvalues in ascending order.
 * @param[in,out] E      Array of dimension (`n-1`).
 *                       On entry, the (`n-1`) subdiagonal elements of the tridiagonal
 *                       matrix A, stored in elements 0 to `n-2` of `E`.
 *                       On exit, the contents of `E` are destroyed.
 * @param[out]    Z      Array of dimension (`ldz`, `n`).
 *                       If `jobz='V'`, then if `info=0`, `Z` contains the orthonormal
 *                       eigenvectors of the matrix A, with column `i` of `Z`
 *                       holding the eigenvector associated with `D[i]`.
 *                       If `jobz='N'`, then `Z` is not referenced.
 * @param[in]     ldz    The leading dimension of the array `Z`. `ldz>=1`, and if
 *                       `jobz='V'`, `ldz>=max(1,n)`.
 * @param[out]    work   Array of dimension (`lwork`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `jobz='N'` or `n<=1` then `lwork` must be at least 1.
 *                       If `jobz='V'` and `n>1` then `lwork` must be at least
 *                       `(1 + 4*n + n**2)`.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal sizes of the `work` and `iwork`
 *                       arrays, returns these values as the first entries of the `work`
 *                       and `iwork` arrays, and no error message related to `lwork` or
 *                       `liwork` is issued by XERBLA.
 * @param[out]    iwork  Array of dimension (`max(1,liwork)`).
 *                       On exit, if `info=0`, `iwork[0]` returns the optimal `liwork`.
 * @param[in]     liwork The dimension of the array `iwork`.
 *                       If `jobz='N'` or `n<=1` then `liwork` must be at least 1.
 *                       If `jobz='V'` and `n>1` then `liwork` must be at least `3+5*n`.
 *                       If `liwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the optimal sizes of the `work` and
 *                       `iwork` arrays, returns these values as the first entries of
 *                       the `work` and `iwork` arrays, and no error message related to
 *                       `lwork` or `liwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: if `info=i`, the algorithm failed to converge; i
 *                         off-diagonal elements of `E` did not converge to zero.
 */
void sstevd(const char* jobz, const INT n, f32* D, f32* E,
            f32* Z, const INT ldz, f32* work, const INT lwork,
            INT* iwork, const INT liwork, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT wantz, lquery;
    INT iscale, liwmin, lwmin;
    f32 bignum, eps, rmax, rmin, safmin, sigma, smlnum, tnrm;

    /* Test the input parameters. */
    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    lquery = (lwork == -1 || liwork == -1);

    *info = 0;
    liwmin = 1;
    lwmin = 1;
    if (n > 1 && wantz) {
        lwmin = 1 + 4 * n + n * n;
        liwmin = 3 + 5 * n;
    }

    if (!(wantz || jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (ldz < 1 || (wantz && ldz < n)) {
        *info = -6;
    }

    if (*info == 0) {
        work[0] = sroundup_lwork(lwmin);
        iwork[0] = liwmin;

        if (lwork < lwmin && !lquery) {
            *info = -8;
        } else if (liwork < liwmin && !lquery) {
            *info = -10;
        }
    }

    if (*info != 0) {
        xerbla("SSTEVD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (n == 0) {
        return;
    }

    if (n == 1) {
        if (wantz) {
            Z[0] = ONE;
        }
        return;
    }

    /* Get machine constants. */
    safmin = slamch("S");
    eps = slamch("P");
    smlnum = safmin / eps;
    bignum = ONE / smlnum;
    rmin = sqrtf(smlnum);
    rmax = sqrtf(bignum);

    /* Scale matrix to allowable range, if necessary. */
    iscale = 0;
    tnrm = slanst("M", n, D, E);
    if (tnrm > ZERO && tnrm < rmin) {
        iscale = 1;
        sigma = rmin / tnrm;
    } else if (tnrm > rmax) {
        iscale = 1;
        sigma = rmax / tnrm;
    }
    if (iscale == 1) {
        cblas_sscal(n, sigma, D, 1);
        cblas_sscal(n - 1, sigma, E, 1);
    }

    /* For eigenvalues only, call SSTERF.  For eigenvalues and
       eigenvectors, call SSTEDC. */
    if (!wantz) {
        ssterf(n, D, E, info);
    } else {
        sstedc("I", n, D, E, Z, ldz, work, lwork, iwork, liwork, info);
    }

    /* If matrix was scaled, then rescale eigenvalues appropriately. */
    if (iscale == 1) {
        cblas_sscal(n, ONE / sigma, D, 1);
    }

    work[0] = sroundup_lwork(lwmin);
    iwork[0] = liwmin;
}
