/**
 * @file cheevd.c
 * @brief CHEEVD computes all eigenvalues and, optionally, eigenvectors of a
 *        complex Hermitian matrix using divide and conquer algorithm.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"
#include "../include/lapack_tuning.h"

/**
 * CHEEVD computes all eigenvalues and, optionally, eigenvectors of a
 * complex Hermitian matrix A. If eigenvectors are desired, it uses a
 * divide and conquer algorithm.
 *
 * @param[in]     jobz
 *                        - `'N'`: Compute eigenvalues only;
 *                        - `'V'`: Compute eigenvalues and eigenvectors.
 * @param[in]     uplo
 *                        - `'U'`: Upper triangle of A is stored;
 *                        - `'L'`: Lower triangle of A is stored.
 * @param[in]     n       The order of the matrix A. `n>=0`.
 * @param[in,out] A       Array of dimension (`lda`, `n`).
 *                        On entry, the Hermitian matrix A. If `uplo='U'`, the
 *                        leading `n`-by-`n` upper triangular part of `A` contains the
 *                        upper triangular part of the matrix A. If `uplo='L'`,
 *                        the leading `n`-by-`n` lower triangular part of `A` contains
 *                        the lower triangular part of the matrix A.
 *                        On exit, if `jobz='V'`, then if `info=0`, `A` contains the
 *                        orthonormal eigenvectors of the matrix A.
 *                        If `jobz='N'`, then on exit the lower triangle (if `uplo='L'`)
 *                        or the upper triangle (if `uplo='U'`) of `A`, including the
 *                        diagonal, is destroyed.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[out]    W       Array of dimension (`n`).
 *                        If `info=0`, the eigenvalues in ascending order.
 * @param[out]    work    Array of dimension (`max(1,lwork)`).
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The length of the array `work`.
 *                        If `n<=1`, `lwork` must be at least 1.
 *                        If `jobz='N'` and `n>1`, `lwork` must be at least `n + 1`.
 *                        If `jobz='V'` and `n>1`, `lwork` must be at least `2*n + n**2`.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal sizes of the `work`, `rwork` and
 *                        `iwork` arrays, returns these values as the first entries of
 *                        the `work`, `rwork` and `iwork` arrays, and no error message
 *                        related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    rwork   Array of dimension (`max(1,lrwork)`).
 *                        On exit, if `info=0`, `rwork[0]` returns the optimal `lrwork`.
 * @param[in]     lrwork  The dimension of the array `rwork`.
 *                        If `n<=1`, `lrwork` must be at least 1.
 *                        If `jobz='N'` and `n>1`, `lrwork` must be at least `n`.
 *                        If `jobz='V'` and `n>1`, `lrwork` must be at least
 *                        `1 + 5*n + 2*n**2`.
 *                        If `lrwork=-1`, then a workspace query is assumed; the
 *                        routine only calculates the optimal sizes of the `work`, `rwork`
 *                        and `iwork` arrays, returns these values as the first entries
 *                        of the `work`, `rwork` and `iwork` arrays, and no error message
 *                        related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    iwork   Array of dimension (`max(1,liwork)`).
 *                        On exit, if `info=0`, `iwork[0]` returns the optimal `liwork`.
 * @param[in]     liwork  The dimension of the array `iwork`.
 *                        If `n<=1`, `liwork` must be at least 1.
 *                        If `jobz='N'` and `n>1`, `liwork` must be at least 1.
 *                        If `jobz='V'` and `n>1`, `liwork` must be at least `3 + 5*n`.
 *                        If `liwork=-1`, then a workspace query is assumed; the
 *                        routine only calculates the optimal sizes of the `work`, `rwork`
 *                        and `iwork` arrays, returns these values as the first entries
 *                        of the `work`, `rwork` and `iwork` arrays, and no error message
 *                        related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    info
 *                        - `info=0`: successful exit
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                        - `info>0`: if `info=i` and `jobz='N'`, then the algorithm failed
 *                          to converge; i off-diagonal elements of an intermediate
 *                          tridiagonal form did not converge to zero;
 *                          if `info=i` and `jobz='V'`, then the algorithm failed
 *                          to compute an eigenvalue while working on the submatrix
 *                          lying in the `info/(n+1)`-th through the
 *                          `mod(info,n+1)`-th rows and columns.
 */
void cheevd(const char* jobz, const char* uplo, const INT n,
            c64* restrict A, const INT lda,
            f32* restrict W,
            c64* restrict work, const INT lwork,
            f32* restrict rwork, const INT lrwork,
            INT* restrict iwork, const INT liwork,
            INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const c64 CONE = CMPLXF(1.0f, 0.0f);

    INT lower, wantz, lquery;
    INT iinfo, imax, inde, indrwk, indtau, indwk2, indwrk, iscale;
    INT liopt, liwmin, llrwk, llwork, llwrk2, lopt, lropt, lrwmin, lwmin;
    f32 anrm, bignum, eps, rmax, rmin, safmin, sigma, smlnum;
    INT nb;

    /* Test the input parameters */
    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    lower = (uplo[0] == 'L' || uplo[0] == 'l');
    lquery = (lwork == -1 || lrwork == -1 || liwork == -1);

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
        if (n <= 1) {
            lwmin = 1;
            lrwmin = 1;
            liwmin = 1;
            lopt = lwmin;
            lropt = lrwmin;
            liopt = liwmin;
        } else {
            if (wantz) {
                lwmin = 2 * n + n * n;
                lrwmin = 1 + 5 * n + 2 * n * n;
                liwmin = 3 + 5 * n;
            } else {
                lwmin = n + 1;
                lrwmin = n;
                liwmin = 1;
            }
            nb = lapack_get_nb("HETRD");
            lopt = lwmin > (n + n * nb) ? lwmin : (n + n * nb);
            lropt = lrwmin;
            liopt = liwmin;
        }
        work[0] = CMPLXF(sroundup_lwork(lopt), 0.0f);
        rwork[0] = sroundup_lwork(lropt);
        iwork[0] = liopt;

        if (lwork < lwmin && !lquery) {
            *info = -8;
        } else if (lrwork < lrwmin && !lquery) {
            *info = -10;
        } else if (liwork < liwmin && !lquery) {
            *info = -12;
        }
    }

    if (*info != 0) {
        xerbla("CHEEVD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (n == 0) {
        return;
    }

    if (n == 1) {
        W[0] = crealf(A[0]);
        if (wantz) {
            A[0] = CONE;
        }
        return;
    }

    /* Get machine constants */
    safmin = slamch("S");
    eps = slamch("P");
    smlnum = safmin / eps;
    bignum = ONE / smlnum;
    rmin = sqrtf(smlnum);
    rmax = sqrtf(bignum);

    /* Scale matrix to allowable range, if necessary */
    anrm = clanhe("M", uplo, n, A, lda, rwork);
    iscale = 0;
    if (anrm > ZERO && anrm < rmin) {
        iscale = 1;
        sigma = rmin / anrm;
    } else if (anrm > rmax) {
        iscale = 1;
        sigma = rmax / anrm;
    }
    if (iscale == 1) {
        clascl(uplo, 0, 0, ONE, sigma, n, n, A, lda, info);
    }

    /* Call CHETRD to reduce Hermitian matrix to tridiagonal form */
    inde = 0;
    indtau = 0;
    indwrk = indtau + n;
    indrwk = inde + n;
    indwk2 = indwrk + n * n;
    llwork = lwork - indwrk;
    llwrk2 = lwork - indwk2;
    llrwk = lrwork - indrwk;
    chetrd(uplo, n, A, lda, W, &rwork[inde], &work[indtau],
           &work[indwrk], llwork, &iinfo);

    /* For eigenvalues only, call SSTERF.  For eigenvectors, first call
     * CSTEDC to generate the eigenvector matrix, WORK(INDWRK), of the
     * tridiagonal matrix, then call CUNMTR to multiply it to the
     * Householder transformations represented as Householder vectors in
     * A. */
    if (!wantz) {
        ssterf(n, W, &rwork[inde], info);
    } else {
        cstedc("I", n, W, &rwork[inde], &work[indwrk], n,
               &work[indwk2], llwrk2, &rwork[indrwk], llrwk,
               iwork, liwork, info);
        cunmtr("L", uplo, "N", n, n, A, lda, &work[indtau],
               &work[indwrk], n, &work[indwk2], llwrk2, &iinfo);
        clacpy("A", n, n, &work[indwrk], n, A, lda);
    }

    /* If matrix was scaled, then rescale eigenvalues appropriately */
    if (iscale == 1) {
        if (*info == 0) {
            imax = n;
        } else {
            imax = *info - 1;
        }
        cblas_sscal(imax, ONE / sigma, W, 1);
    }

    work[0] = CMPLXF(sroundup_lwork(lopt), 0.0f);
    rwork[0] = sroundup_lwork(lropt);
    iwork[0] = liopt;
}
