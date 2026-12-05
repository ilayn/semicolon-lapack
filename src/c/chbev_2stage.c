/**
 * @file chbev_2stage.c
 * @brief CHBEV_2STAGE computes all the eigenvalues and, optionally, eigenvectors
 *        of a complex Hermitian band matrix A using the 2stage technique for the
 *        reduction to tridiagonal.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include "semicolon_cblas.h"
#include <math.h>

/**
 * CHBEV_2STAGE computes all the eigenvalues and, optionally, eigenvectors of
 * a complex Hermitian band matrix A using the 2stage technique for
 * the reduction to tridiagonal.
 *
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
 *                         Not available in this release.
 * @param[in]     uplo
 *                       - `'U'`: Upper triangle of A is stored;
 *                       - `'L'`: Lower triangle of A is stored.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     kd     The number of superdiagonals of the matrix A if `uplo='U'`,
 *                       or the number of subdiagonals if `uplo='L'`. `kd>=0`.
 * @param[in,out] AB     Array of dimension (`ldab`, `n`).
 *                       On entry, the upper or lower triangle of the Hermitian band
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
 * @param[out]    W      Array of dimension (`n`).
 *                       If `info=0`, the eigenvalues in ascending order.
 * @param[out]    Z      Array of dimension (`ldz`, `n`).
 *                       If `jobz='V'`, then if `info=0`, `Z` contains the orthonormal
 *                       eigenvectors of the matrix A, with column `i` of `Z`
 *                       holding the eigenvector associated with `W[i]`.
 *                       If `jobz='N'`, then `Z` is not referenced.
 * @param[in]     ldz    The leading dimension of the array `Z`. `ldz>=1`, and if
 *                       `jobz='V'`, `ldz>=max(1,n)`.
 * @param[out]    work   Array of dimension (`lwork`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The length of the array `work`. `lwork>=1`, when `n<=1`;
 *                       otherwise
 *                       If `jobz='N'` and `n>1`, `lwork` must be queried.
 *                       `lwork = max(1, dimension)` where
 *                       `dimension = (2*kd+1)*n + kd*NTHREADS`
 *                       where `kd` is the size of the band.
 *                       NTHREADS is the number of threads used when
 *                       openMP compilation is enabled, otherwise =1.
 *                       If `jobz='V'` and `n>1`, `lwork` must be queried. Not yet available.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork  Array of dimension (`max(1,3*n-2)`).
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info>0`: if `info=i`, the algorithm failed to converge; i
 *                         off-diagonal elements of an intermediate tridiagonal
 *                         form did not converge to zero.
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
void chbev_2stage(
    const char* jobz,
    const char* uplo,
    const INT n,
    const INT kd,
    c64* restrict AB,
    const INT ldab,
    f32* restrict W,
    c64* restrict Z,
    const INT ldz,
    c64* restrict work,
    const INT lwork,
    f32* restrict rwork,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT lower, wantz, lquery;
    INT iinfo, imax, inde, indwrk, indrwk, iscale;
    INT llwork, lwmin, lhtrd = 0, lwtrd, ib, indhous;
    f32 anrm, bignum, eps, rmax, rmin, safmin, sigma, smlnum;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    lower = (uplo[0] == 'L' || uplo[0] == 'l');
    lquery = (lwork == -1);

    *info = 0;
    if (!(jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -1;
    } else if (!lower && !(uplo[0] == 'U' || uplo[0] == 'u')) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (kd < 0) {
        *info = -4;
    } else if (ldab < kd + 1) {
        *info = -6;
    } else if (ldz < 1 || (wantz && ldz < n)) {
        *info = -9;
    }

    if (*info == 0) {
        if (n <= 1) {
            lwmin = 1;
            work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
        } else {
            ib = ilaenv2stage(2, "CHETRD_HB2ST", jobz, n, kd, -1, -1);
            lhtrd = ilaenv2stage(3, "CHETRD_HB2ST", jobz, n, kd, ib, -1);
            lwtrd = ilaenv2stage(4, "CHETRD_HB2ST", jobz, n, kd, ib, -1);
            lwmin = lhtrd + lwtrd;
            work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
        }

        if (lwork < lwmin && !lquery) {
            *info = -11;
        }
    }

    if (*info != 0) {
        xerbla("CHBEV_2STAGE ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0) {
        return;
    }

    if (n == 1) {
        if (lower) {
            W[0] = crealf(AB[0]);
        } else {
            W[0] = crealf(AB[kd]);
        }
        if (wantz) {
            Z[0] = CMPLXF(ONE, 0.0f);
        }
        return;
    }

    safmin = slamch("Safe minimum");
    eps = slamch("Precision");
    smlnum = safmin / eps;
    bignum = ONE / smlnum;
    rmin = sqrtf(smlnum);
    rmax = sqrtf(bignum);

    anrm = clanhb("M", uplo, n, kd, AB, ldab, rwork);
    iscale = 0;
    if (anrm > ZERO && anrm < rmin) {
        iscale = 1;
        sigma = rmin / anrm;
    } else if (anrm > rmax) {
        iscale = 1;
        sigma = rmax / anrm;
    }
    if (iscale == 1) {
        if (lower) {
            clascl("B", kd, kd, ONE, sigma, n, n, AB, ldab, info);
        } else {
            clascl("Q", kd, kd, ONE, sigma, n, n, AB, ldab, info);
        }
    }

    inde = 0;
    indhous = 0;
    indwrk = indhous + lhtrd;
    llwork = lwork - indwrk;

    chetrd_hb2st("N", jobz, uplo, n, kd, AB, ldab, W,
                 &rwork[inde], &work[indhous], lhtrd,
                 &work[indwrk], llwork, &iinfo);

    if (!wantz) {
        ssterf(n, W, &rwork[inde], info);
    } else {
        indrwk = inde + n;
        csteqr(jobz, n, W, &rwork[inde], Z, ldz,
               &rwork[indrwk], info);
    }

    if (iscale == 1) {
        if (*info == 0) {
            imax = n;
        } else {
            imax = *info - 1;
        }
        cblas_sscal(imax, ONE / sigma, W, 1);
    }

    work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
}
