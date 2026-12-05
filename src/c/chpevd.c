/**
 * @file chpevd.c
 * @brief CHPEVD computes the eigenvalues and, optionally, eigenvectors for a
 *        complex Hermitian matrix in packed storage.
 */
#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include "semicolon_cblas.h"
#include <math.h>

/**
 * CHPEVD computes all the eigenvalues and, optionally, eigenvectors of
 * a complex Hermitian matrix A in packed storage. If eigenvectors are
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
 *                       On entry, the upper or lower triangle of the Hermitian matrix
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
 *                       If `jobz='N'` and `n>1`, `lwork` must be at least `n`.
 *                       If `jobz='V'` and `n>1`, `lwork` must be at least `2*n`.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the required sizes of the `work`, `rwork` and
 *                       `iwork` arrays, returns these values as the first entries of
 *                       the `work`, `rwork` and `iwork` arrays, and no error message
 *                       related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    rwork  Array of dimension (`max(1,lrwork)`).
 *                       On exit, if `info=0`, `rwork[0]` returns the required `lrwork`.
 * @param[in]     lrwork The dimension of the array `rwork`.
 *                       If `n<=1`, `lrwork` must be at least 1.
 *                       If `jobz='N'` and `n>1`, `lrwork` must be at least `n`.
 *                       If `jobz='V'` and `n>1`, `lrwork` must be at least
 *                       `1 + 5*n + 2*n**2`.
 *                       If `lrwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the required sizes of the `work`, `rwork`
 *                       and `iwork` arrays, returns these values as the first entries
 *                       of the `work`, `rwork` and `iwork` arrays, and no error message
 *                       related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    iwork  Array of dimension (`max(1,liwork)`).
 *                       On exit, if `info=0`, `iwork[0]` returns the required `liwork`.
 * @param[in]     liwork The dimension of the array `iwork`.
 *                       If `jobz='N'` or `n<=1`, `liwork` must be at least 1.
 *                       If `jobz='V'` and `n>1`, `liwork` must be at least `3 + 5*n`.
 *                       If `liwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the required sizes of the `work`, `rwork`
 *                       and `iwork` arrays, returns these values as the first entries
 *                       of the `work`, `rwork` and `iwork` arrays, and no error message
 *                       related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info>0`: if `info=i`, the algorithm failed to converge; i
 *                         off-diagonal elements of an intermediate tridiagonal
 *                         form did not converge to zero.
 */
void chpevd(
    const char* jobz,
    const char* uplo,
    const INT n,
    c64* restrict AP,
    f32* restrict W,
    c64* restrict Z,
    const INT ldz,
    c64* restrict work,
    const INT lwork,
    f32* restrict rwork,
    const INT lrwork,
    INT* restrict iwork,
    const INT liwork,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const c64 CONE = CMPLXF(1.0f, 0.0f);

    INT wantz, lquery;
    INT iinfo, imax, inde, indrwk, indtau, indwrk;
    INT iscale, liwmin, llrwk, llwrk, lrwmin, lwmin;
    f32 anrm, bignum, eps, rmax, rmin, safmin, sigma, smlnum;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    lquery = (lwork == -1 || lrwork == -1 || liwork == -1);

    *info = 0;
    if (!(wantz || jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -1;
    } else if (!(uplo[0] == 'L' || uplo[0] == 'l' ||
                 uplo[0] == 'U' || uplo[0] == 'u')) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (ldz < 1 || (wantz && ldz < n)) {
        *info = -7;
    }

    if (*info == 0) {
        if (n <= 1) {
            lwmin = 1;
            liwmin = 1;
            lrwmin = 1;
        } else {
            if (wantz) {
                lwmin = 2 * n;
                lrwmin = 1 + 5 * n + 2 * n * n;
                liwmin = 3 + 5 * n;
            } else {
                lwmin = n;
                lrwmin = n;
                liwmin = 1;
            }
        }
        work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
        rwork[0] = (f32)lrwmin;
        iwork[0] = liwmin;

        if (lwork < lwmin && !lquery) {
            *info = -9;
        } else if (lrwork < lrwmin && !lquery) {
            *info = -11;
        } else if (liwork < liwmin && !lquery) {
            *info = -13;
        }
    }

    if (*info != 0) {
        xerbla("CHPEVD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */

    if (n == 0)
        return;

    if (n == 1) {
        W[0] = crealf(AP[0]);
        if (wantz)
            Z[0] = CONE;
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

    anrm = clanhp("M", uplo, n, AP, rwork);
    iscale = 0;
    if (anrm > ZERO && anrm < rmin) {
        iscale = 1;
        sigma = rmin / anrm;
    } else if (anrm > rmax) {
        iscale = 1;
        sigma = rmax / anrm;
    }
    if (iscale == 1) {
        cblas_csscal((n * (n + 1)) / 2, sigma, AP, 1);
    }

    /* Call CHPTRD to reduce Hermitian packed matrix to tridiagonal form. */

    inde = 0;
    indtau = 0;
    indrwk = inde + n;
    indwrk = indtau + n;
    llwrk = lwork - indwrk;
    llrwk = lrwork - indrwk;
    chptrd(uplo, n, AP, W, &rwork[inde], &work[indtau], &iinfo);

    /* For eigenvalues only, call SSTERF.  For eigenvectors, first call
       CUPGTR to generate the orthogonal matrix, then call CSTEDC. */

    if (!wantz) {
        ssterf(n, W, &rwork[inde], info);
    } else {
        cstedc("I", n, W, &rwork[inde], Z, ldz,
               &work[indwrk], llwrk, &rwork[indrwk], llrwk, iwork, liwork,
               info);
        cupmtr("L", uplo, "N", n, n, AP, &work[indtau], Z, ldz,
               &work[indwrk], &iinfo);
    }

    /* If matrix was scaled, then rescale eigenvalues appropriately. */

    if (iscale == 1) {
        if (*info == 0) {
            imax = n;
        } else {
            imax = *info - 1;
        }
        cblas_sscal(imax, ONE / sigma, W, 1);
    }

    work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
    rwork[0] = (f32)lrwmin;
    iwork[0] = liwmin;
}
