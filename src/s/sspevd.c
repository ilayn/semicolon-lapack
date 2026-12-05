/**
 * @file sspevd.c
 * @brief SSPEVD computes all the eigenvalues and, optionally, eigenvectors
 *        of a real symmetric matrix A in packed storage using divide and conquer.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SSPEVD computes all the eigenvalues and, optionally, eigenvectors
 * of a real symmetric matrix A in packed storage. If eigenvectors are
 * desired, it uses a divide and conquer algorithm.
 *
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
 * @param[in]     uplo
 *                       - `'U'`: Upper triangle of A is stored;
 *                       - `'L'`: Lower triangle of A is stored.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in,out] AP     Array of dimension (`n*(n+1)/2`).
 *                       On entry, the upper or lower triangle of the symmetric matrix
 *                       A, packed columnwise in a linear array. The j-th column of A
 *                       is stored in the array `AP` as follows:
 *                       if `uplo='U'`, `AP[i + j*(j+1)/2] = A(i,j)` for `0<=i<=j`;
 *                       if `uplo='L'`, `AP[i + j*(2*n-j-1)/2] = A(i,j)` for
 *                       `j<=i<=n-1`.
 *                       On exit, `AP` is overwritten by values generated during the
 *                       reduction to tridiagonal form. If `uplo='U'`, the diagonal
 *                       and first superdiagonal of the tridiagonal matrix T overwrite
 *                       the corresponding elements of A, and if `uplo='L'`, the
 *                       diagonal and first subdiagonal of T overwrite the
 *                       corresponding elements of A.
 * @param[out]    W      Array of dimension (`n`).
 *                       If `info=0`, the eigenvalues in ascending order.
 * @param[out]    Z      Array of dimension (`ldz`, `n`).
 *                       If `jobz='V'`, then if `info=0`, `Z` contains the orthonormal
 *                       eigenvectors of the matrix A, with column `i` of `Z`
 *                       holding the eigenvector associated with `W[i]`.
 *                       If `jobz='N'`, then `Z` is not referenced.
 * @param[in]     ldz    The leading dimension of the array `Z`. `ldz>=1`, and if
 *                       `jobz='V'`, `ldz>=max(1,n)`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the required `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `n<=1`, `lwork` must be at least 1.
 *                       If `jobz='N'` and `n>1`, `lwork` must be at least `2*n`.
 *                       If `jobz='V'` and `n>1`, `lwork` must be at least
 *                       `1 + 6*n + n**2`.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the required sizes of the `work` and `iwork`
 *                       arrays, returns these values as the first entries of the `work`
 *                       and `iwork` arrays, and no error message related to `lwork` or
 *                       `liwork` is issued by XERBLA.
 * @param[out]    iwork  Array of dimension (`max(1,liwork)`).
 *                       On exit, if `info=0`, `iwork[0]` returns the required `liwork`.
 * @param[in]     liwork The dimension of the array `iwork`.
 *                       If `jobz='N'` or `n<=1`, `liwork` must be at least 1.
 *                       If `jobz='V'` and `n>1`, `liwork` must be at least `3 + 5*n`.
 *                       If `liwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the required sizes of the `work` and
 *                       `iwork` arrays, returns these values as the first entries of
 *                       the `work` and `iwork` arrays, and no error message related to
 *                       `lwork` or `liwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info>0`: if `info=i`, the algorithm failed to converge; i
 *                         off-diagonal elements of an intermediate tridiagonal
 *                         form did not converge to zero.
 */
void sspevd(const char* jobz, const char* uplo, const INT n,
            f32* restrict AP, f32* restrict W,
            f32* restrict Z, const INT ldz,
            f32* restrict work, const INT lwork,
            INT* restrict iwork, const INT liwork, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT lquery, wantz;
    INT iinfo, inde, indtau, indwrk, iscale, liwmin, llwork, lwmin;
    f32 anrm, bignum, eps, rmax, rmin, safmin, sigma, smlnum;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    lquery = (lwork == -1 || liwork == -1);

    *info = 0;
    if (!wantz && !(jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -1;
    } else if (!(uplo[0] == 'U' || uplo[0] == 'u') &&
               !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (ldz < 1 || (wantz && ldz < n)) {
        *info = -7;
    }

    if (*info == 0) {
        if (n <= 1) {
            liwmin = 1;
            lwmin = 1;
        } else {
            if (wantz) {
                liwmin = 3 + 5 * n;
                lwmin = 1 + 6 * n + n * n;
            } else {
                liwmin = 1;
                lwmin = 2 * n;
            }
        }
        iwork[0] = liwmin;
        work[0] = sroundup_lwork(lwmin);

        if (lwork < lwmin && !lquery) {
            *info = -9;
        } else if (liwork < liwmin && !lquery) {
            *info = -11;
        }
    }

    if (*info != 0) {
        xerbla("SSPEVD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0) {
        return;
    }

    if (n == 1) {
        W[0] = AP[0];
        if (wantz) {
            Z[0 + 0 * ldz] = ONE;
        }
        return;
    }

    /* Get machine constants. */

    safmin = slamch("Safe minimum");
    eps = slamch("Precision");
    smlnum = safmin / eps;
    bignum = ONE / smlnum;
    rmin = sqrtf(smlnum);
    rmax = sqrtf(bignum);

    /* Scale matrix to allowable range, if necessary. */

    anrm = slansp("M", uplo, n, AP, work);
    iscale = 0;
    if (anrm > ZERO && anrm < rmin) {
        iscale = 1;
        sigma = rmin / anrm;
    } else if (anrm > rmax) {
        iscale = 1;
        sigma = rmax / anrm;
    }
    if (iscale == 1) {
        cblas_sscal((n * (n + 1)) / 2, sigma, AP, 1);
    }

    /* Call SSPTRD to reduce symmetric packed matrix to tridiagonal form. */

    inde = 0;
    indtau = inde + n;
    ssptrd(uplo, n, AP, W, &work[inde], &work[indtau], &iinfo);

    /* For eigenvalues only, call SSTERF.  For eigenvectors, first call
       SSTEDC to generate the eigenvector matrix, WORK(INDWRK), of the
       tridiagonal matrix, then call SOPMTR to multiply it by the
       Householder transformations represented in AP. */

    if (!wantz) {
        ssterf(n, W, &work[inde], info);
    } else {
        indwrk = indtau + n;
        llwork = lwork - indwrk;
        sstedc("I", n, W, &work[inde], Z, ldz, &work[indwrk], llwork,
               iwork, liwork, info);
        sopmtr("L", uplo, "N", n, n, AP, &work[indtau], Z, ldz,
               &work[indwrk], &iinfo);
    }

    /* If matrix was scaled, then rescale eigenvalues appropriately. */

    if (iscale == 1) {
        cblas_sscal(n, ONE / sigma, W, 1);
    }

    work[0] = sroundup_lwork(lwmin);
    iwork[0] = liwmin;
}
