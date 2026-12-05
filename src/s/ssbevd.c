/**
 * @file ssbevd.c
 * @brief SSBEVD computes all the eigenvalues and, optionally, eigenvectors
 *        of a real symmetric band matrix A, using a divide and conquer
 *        algorithm for the eigenvectors.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SSBEVD computes all the eigenvalues and, optionally, eigenvectors of
 * a real symmetric band matrix A. If eigenvectors are desired, it uses
 * a divide and conquer algorithm.
 *
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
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
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `n<=1`, `lwork` must be at least 1.
 *                       If `jobz='N'` and `n>1`, `lwork` must be at least `2*n`.
 *                       If `jobz='V'` and `n>1`, `lwork` must be at least
 *                       `1 + 5*n + 2*n**2`.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal sizes of the `work` and `iwork`
 *                       arrays, returns these values as the first entries of the `work`
 *                       and `iwork` arrays, and no error message related to `lwork` or
 *                       `liwork` is issued by XERBLA.
 * @param[out]    iwork  Array of dimension (`max(1,liwork)`).
 *                       On exit, if `info=0`, `iwork[0]` returns the optimal `liwork`.
 * @param[in]     liwork The dimension of the array `iwork`.
 *                       If `jobz='N'` or `n<=1`, `liwork` must be at least 1.
 *                       If `jobz='V'` and `n>1`, `liwork` must be at least `3 + 5*n`.
 *                       If `liwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the optimal sizes of the `work` and
 *                       `iwork` arrays, returns these values as the first entries of
 *                       the `work` and `iwork` arrays, and no error message related to
 *                       `lwork` or `liwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: if `info=i`, the algorithm failed to converge; i
 *                         off-diagonal elements of an intermediate tridiagonal
 *                         form did not converge to zero.
 */
void ssbevd(
    const char* jobz,
    const char* uplo,
    const INT n,
    const INT kd,
    f32* restrict AB,
    const INT ldab,
    f32* restrict W,
    f32* restrict Z,
    const INT ldz,
    f32* restrict work,
    const INT lwork,
    INT* restrict iwork,
    const INT liwork,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT lower, lquery, wantz;
    INT iinfo, inde, indwk2, indwrk, iscale, liwmin, llwrk2, lwmin;
    f32 anrm, bignum, eps, rmax, rmin, safmin, sigma, smlnum;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    lower = (uplo[0] == 'L' || uplo[0] == 'l');
    lquery = (lwork == -1 || liwork == -1);

    *info = 0;
    if (n <= 1) {
        liwmin = 1;
        lwmin = 1;
    } else {
        if (wantz) {
            liwmin = 3 + 5 * n;
            lwmin = 1 + 5 * n + 2 * n * n;
        } else {
            liwmin = 1;
            lwmin = 2 * n;
        }
    }

    if (!wantz && !(jobz[0] == 'N' || jobz[0] == 'n')) {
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
        work[0] = sroundup_lwork(lwmin);
        iwork[0] = liwmin;

        if (lwork < lwmin && !lquery) {
            *info = -11;
        } else if (liwork < liwmin && !lquery) {
            *info = -13;
        }
    }

    if (*info != 0) {
        xerbla("SSBEVD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0)
        return;

    if (n == 1) {
        W[0] = AB[0 + 0 * ldab];
        if (wantz)
            Z[0 + 0 * ldz] = ONE;
        return;
    }

    // Get machine constants
    safmin = slamch("S");
    eps = slamch("P");
    smlnum = safmin / eps;
    bignum = ONE / smlnum;
    rmin = sqrtf(smlnum);
    rmax = sqrtf(bignum);

    // Scale matrix to allowable range, if necessary
    anrm = slansb("M", uplo, n, kd, AB, ldab, work);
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
            slascl("B", kd, kd, ONE, sigma, n, n, AB, ldab, info);
        } else {
            slascl("Q", kd, kd, ONE, sigma, n, n, AB, ldab, info);
        }
    }

    // Call SSBTRD to reduce symmetric band matrix to tridiagonal form
    inde = 0;
    indwrk = inde + n;
    indwk2 = indwrk + n * n;
    llwrk2 = lwork - indwk2;
    ssbtrd(jobz, uplo, n, kd, AB, ldab, W, &work[inde], Z, ldz, &work[indwrk], &iinfo);

    // For eigenvalues only, call SSTERF. For eigenvectors, call SSTEDC.
    if (!wantz) {
        ssterf(n, W, &work[inde], info);
    } else {
        sstedc("I", n, W, &work[inde], &work[indwrk], n, &work[indwk2], llwrk2, iwork, liwork, info);
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, ONE, Z, ldz,
                    &work[indwrk], n, ZERO, &work[indwk2], n);
        slacpy("A", n, n, &work[indwk2], n, Z, ldz);
    }

    // If matrix was scaled, then rescale eigenvalues appropriately
    if (iscale == 1)
        cblas_sscal(n, ONE / sigma, W, 1);

    work[0] = sroundup_lwork(lwmin);
    iwork[0] = liwmin;
}
