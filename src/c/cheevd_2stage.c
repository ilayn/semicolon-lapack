/**
 * @file cheevd_2stage.c
 * @brief CHEEVD_2STAGE computes eigenvalues and optionally eigenvectors using
 *        divide-and-conquer with 2-stage reduction.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include "semicolon_cblas.h"
#include <math.h>

/**
 * CHEEVD_2STAGE computes all eigenvalues and, optionally, eigenvectors of a
 * complex Hermitian matrix A using the 2stage technique for
 * the reduction to tridiagonal. If eigenvectors are desired, it uses a
 * divide and conquer algorithm.
 *
 * @param[in]     jobz
 *                        - `'N'`: Compute eigenvalues only;
 *                        - `'V'`: Compute eigenvalues and eigenvectors.
 *                          Not available in this release.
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
 * @param[in]     lwork   The dimension of the array `work`.
 *                        If `n<=1`, `lwork` must be at least 1.
 *                        If `jobz='N'` and `n>1`, `lwork` must be queried.
 *                        @rst
 *                        .. code-block:: text
 *
 *                            LWORK = MAX(1, dimension) where
 *                            dimension = max(stage1,stage2) + (KD+1)*N + N+1
 *                                      = N*KD + N*max(KD+1,FACTOPTNB)
 *                                        + max(2*KD*KD, KD*NTHREADS)
 *                                        + (KD+1)*N + N+1
 *                        @endrst
 *                        where KD is the blocking size of the reduction,
 *                        FACTOPTNB is the blocking used by the QR or LQ
 *                        algorithm, usually FACTOPTNB=128 is a good choice,
 *                        NTHREADS is the number of threads used when
 *                        openMP compilation is enabled, otherwise =1.
 *                        If `jobz='V'` and `n>1`, `lwork` must be at least `2*n + n**2`.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal sizes of the `work`, `rwork` and
 *                        `iwork` arrays, returns these values as the first entries of
 *                        the `work`, `rwork` and `iwork` arrays, and no error message
 *                        related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    rwork   Array of dimension (`lrwork`).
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
void cheevd_2stage(const char* jobz, const char* uplo, const INT n,
                   c64* A, const INT lda,
                   f32* W,
                   c64* work, const INT lwork,
                   f32* rwork, const INT lrwork,
                   INT* iwork, const INT liwork, INT* info)
{
    const f32 zero = 0.0f;
    const f32 one = 1.0f;
    const c64 cone = CMPLXF(1.0f, 0.0f);

    INT lower, lquery, wantz;
    INT iinfo, imax, inde, indrwk, indtau, indwk2, indwrk, iscale;
    INT liwmin, llrwk, llwork, llwrk2, lrwmin, lwmin;
    INT lhtrd = 0, lwtrd, kd, ib, indhous;
    f32 anrm, bignum, eps, rmax, rmin, safmin, sigma, smlnum;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    lower = (uplo[0] == 'L' || uplo[0] == 'l');
    lquery = (lwork == -1 || lrwork == -1 || liwork == -1);

    *info = 0;
    if (!(jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -1;
    } else if (!lower && !(uplo[0] == 'U' || uplo[0] == 'u')) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (lda < ((1 > n) ? 1 : n)) {
        *info = -5;
    }

    if (*info == 0) {
        if (n <= 1) {
            lwmin = 1;
            lrwmin = 1;
            liwmin = 1;
        } else {
            kd = ilaenv2stage(1, "CHETRD_2STAGE", jobz, n, -1, -1, -1);
            ib = ilaenv2stage(2, "CHETRD_2STAGE", jobz, n, kd, -1, -1);
            lhtrd = ilaenv2stage(3, "CHETRD_2STAGE", jobz, n, kd, ib, -1);
            lwtrd = ilaenv2stage(4, "CHETRD_2STAGE", jobz, n, kd, ib, -1);
            if (wantz) {
                lwmin = 2 * n + n * n;
                lrwmin = 1 + 5 * n + 2 * n * n;
                liwmin = 3 + 5 * n;
            } else {
                lwmin = n + 1 + lhtrd + lwtrd;
                lrwmin = n;
                liwmin = 1;
            }
        }
        work[0] = CMPLXF((f32)lwmin, 0.0f);
        rwork[0] = (f32)lrwmin;
        iwork[0] = liwmin;

        if (lwork < lwmin && !lquery) {
            *info = -8;
        } else if (lrwork < lrwmin && !lquery) {
            *info = -10;
        } else if (liwork < liwmin && !lquery) {
            *info = -12;
        }
    }

    if (*info != 0) {
        xerbla("CHEEVD_2STAGE", -(*info));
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
            A[0] = cone;
        }
        return;
    }

    /* Get machine constants. */

    safmin = slamch("Safe minimum");
    eps = slamch("Precision");
    smlnum = safmin / eps;
    bignum = one / smlnum;
    rmin = sqrtf(smlnum);
    rmax = sqrtf(bignum);

    /* Scale matrix to allowable range, if necessary. */

    anrm = clanhe("M", uplo, n, A, lda, rwork);
    iscale = 0;
    if (anrm > zero && anrm < rmin) {
        iscale = 1;
        sigma = rmin / anrm;
    } else if (anrm > rmax) {
        iscale = 1;
        sigma = rmax / anrm;
    }
    if (iscale == 1) {
        clascl(uplo, 0, 0, one, sigma, n, n, A, lda, info);
    }

    /* Call CHETRD_2STAGE to reduce Hermitian matrix to tridiagonal form. */

    inde = 0;
    indrwk = inde + n;
    llrwk = lrwork - indrwk;
    indtau = 0;
    indhous = indtau + n;
    indwrk = indhous + lhtrd;
    llwork = lwork - indwrk;
    indwk2 = indwrk + n * n;
    llwrk2 = lwork - indwk2;

    chetrd_2stage(jobz, uplo, n, A, lda, W, &rwork[inde],
                  &work[indtau], &work[indhous], lhtrd,
                  &work[indwrk], llwork, &iinfo);

    /*
     * For eigenvalues only, call SSTERF.  For eigenvectors, first call
     * CSTEDC to generate the eigenvector matrix, WORK(INDWRK), of the
     * tridiagonal matrix, then call CUNMTR to multiply it to the
     * Householder transformations represented as Householder vectors in
     * A.
     */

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

    /* If matrix was scaled, then rescale eigenvalues appropriately. */

    if (iscale == 1) {
        if (*info == 0) {
            imax = n;
        } else {
            imax = *info - 1;
        }
        cblas_sscal(imax, one / sigma, W, 1);
    }

    work[0] = CMPLXF((f32)lwmin, 0.0f);
    rwork[0] = (f32)lrwmin;
    iwork[0] = liwmin;
}
