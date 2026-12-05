/**
 * @file zheev.c
 * @brief ZHEEV computes all eigenvalues and, optionally, eigenvectors of a
 *        complex Hermitian matrix.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"
#include "../include/lapack_tuning.h"

/**
 * ZHEEV computes all eigenvalues and, optionally, eigenvectors of a
 * complex Hermitian matrix A.
 *
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
 * @param[in]     uplo
 *                       - `'U'`: Upper triangle of A is stored;
 *                       - `'L'`: Lower triangle of A is stored.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the Hermitian matrix A. If `uplo='U'`, the
 *                       leading `n`-by-`n` upper triangular part of `A` contains the
 *                       upper triangular part of the matrix A. If `uplo='L'`,
 *                       the leading `n`-by-`n` lower triangular part of `A` contains
 *                       the lower triangular part of the matrix A.
 *                       On exit, if `jobz='V'`, then if `info=0`, `A` contains the
 *                       orthonormal eigenvectors of the matrix A.
 *                       If `jobz='N'`, then on exit the lower triangle (if `uplo='L'`)
 *                       or the upper triangle (if `uplo='U'`) of `A`, including the
 *                       diagonal, is destroyed.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[out]    W      Array of dimension (`n`).
 *                       If `info=0`, the eigenvalues in ascending order.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The length of the array `work`. `lwork>=max(1,2*n-1)`.
 *                       For optimal efficiency, `lwork>=(nb+1)*n`,
 *                       where `nb` is the blocksize for ZHETRD returned by ILAENV.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork  Array of dimension (`max(1,3*n-2)`).
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: if `info=i`, the algorithm failed to converge; i
 *                         off-diagonal elements of an intermediate tridiagonal
 *                         form did not converge to zero.
 */
void zheev(const char* jobz, const char* uplo, const INT n,
           c128* restrict A, const INT lda,
           f64* restrict W,
           c128* restrict work, const INT lwork,
           f64* restrict rwork,
           INT* info)
{
    const f64 ZERO = 0.0;
    const f64 ONE = 1.0;
    const c128 CONE = CMPLX(1.0, 0.0);

    INT lower, wantz, lquery;
    INT iinfo, imax, inde, indtau, indwrk, iscale, llwork, lwkopt, nb;
    f64 anrm, bignum, eps, rmax, rmin, safmin, sigma, smlnum;

    /* Test the input parameters */
    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    lower = (uplo[0] == 'L' || uplo[0] == 'l');
    lquery = (lwork == -1);

    *info = 0;
    if (!(wantz || jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -1;
    } else if (!(lower || uplo[0] == 'U' || uplo[0] == 'u')) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (lda < (n > 1 ? n : 1)) {
        *info = -5;
    }

    if (*info == 0) {
        nb = lapack_get_nb("HETRD");
        lwkopt = ((nb + 1) * n > 1) ? (nb + 1) * n : 1;
        work[0] = CMPLX((f64)lwkopt, 0.0);

        if (lwork < (2 * n - 1 > 1 ? 2 * n - 1 : 1) && !lquery) {
            *info = -8;
        }
    }

    if (*info != 0) {
        xerbla("ZHEEV ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (n == 0) {
        return;
    }

    if (n == 1) {
        W[0] = creal(A[0]);
        work[0] = CMPLX(1.0, 0.0);
        if (wantz) {
            A[0] = CONE;
        }
        return;
    }

    /* Get machine constants */
    safmin = dlamch("S");
    eps = dlamch("P");
    smlnum = safmin / eps;
    bignum = ONE / smlnum;
    rmin = sqrt(smlnum);
    rmax = sqrt(bignum);

    /* Scale matrix to allowable range, if necessary */
    anrm = zlanhe("M", uplo, n, A, lda, rwork);
    iscale = 0;
    if (anrm > ZERO && anrm < rmin) {
        iscale = 1;
        sigma = rmin / anrm;
    } else if (anrm > rmax) {
        iscale = 1;
        sigma = rmax / anrm;
    }
    if (iscale == 1) {
        zlascl(uplo, 0, 0, ONE, sigma, n, n, A, lda, info);
    }

    /* Call ZHETRD to reduce Hermitian matrix to tridiagonal form */
    inde = 0;
    indtau = 0;
    indwrk = indtau + n;
    llwork = lwork - indwrk;

    zhetrd(uplo, n, A, lda, W, &rwork[inde], &work[indtau],
           &work[indwrk], llwork, &iinfo);

    /* For eigenvalues only, call DSTERF. For eigenvectors, first call
     * ZUNGTR to generate the unitary matrix, then call ZSTEQR. */
    if (!wantz) {
        dsterf(n, W, &rwork[inde], info);
    } else {
        zungtr(uplo, n, A, lda, &work[indtau],
               &work[indwrk], llwork, &iinfo);
        indwrk = inde + n;
        zsteqr(jobz, n, W, &rwork[inde], A, lda,
               &rwork[indwrk], info);
    }

    /* If matrix was scaled, then rescale eigenvalues appropriately */
    if (iscale == 1) {
        if (*info == 0) {
            imax = n;
        } else {
            imax = *info - 1;
        }
        cblas_dscal(imax, ONE / sigma, W, 1);
    }

    /* Set WORK(1) to optimal complex workspace size */
    work[0] = CMPLX((f64)lwkopt, 0.0);
}
