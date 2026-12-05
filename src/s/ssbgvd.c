/**
 * @file ssbgvd.c
 * @brief SSBGVD computes all the eigenvalues, and optionally, the eigenvectors
 *        of a real generalized symmetric-definite banded eigenproblem, using
 *        a divide and conquer algorithm for the eigenvectors.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SSBGVD computes all the eigenvalues, and optionally, the eigenvectors
 * of a real generalized symmetric-definite banded eigenproblem, of the
 * form A*x=(lambda)*B*x. Here A and B are assumed to be symmetric and
 * banded, and B is also positive definite. If eigenvectors are
 * desired, it uses a divide and conquer algorithm.
 *
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
 * @param[in]     uplo
 *                       - `'U'`: Upper triangles of A and B are stored;
 *                       - `'L'`: Lower triangles of A and B are stored.
 * @param[in]     n      The order of the matrices A and B. `n>=0`.
 * @param[in]     ka     The number of superdiagonals of the matrix A if `uplo='U'`,
 *                       or the number of subdiagonals if `uplo='L'`. `ka>=0`.
 * @param[in]     kb     The number of superdiagonals of the matrix B if `uplo='U'`,
 *                       or the number of subdiagonals if `uplo='L'`. `ka>=kb>=0`.
 * @param[in,out] AB     Array of dimension (`ldab`, `n`).
 *                       On entry, the upper or lower triangle of the symmetric band
 *                       matrix A, stored in the first `ka+1` rows of the array. The
 *                       j-th column of A is stored in the j-th column of the array `AB`
 *                       as follows:
 *                       if `uplo='U'`, `AB[ka+i-j + j*ldab] = A(i,j)` for
 *                       `max(0,j-ka)<=i<=j`;
 *                       if `uplo='L'`, `AB[i-j + j*ldab] = A(i,j)` for
 *                       `j<=i<=min(n-1,j+ka)`.
 *                       On exit, the contents of `AB` are destroyed.
 * @param[in]     ldab   The leading dimension of the array `AB`. `ldab>=ka+1`.
 * @param[in,out] BB     Array of dimension (`ldbb`, `n`).
 *                       On entry, the upper or lower triangle of the symmetric band
 *                       matrix B, stored in the first `kb+1` rows of the array. The
 *                       j-th column of B is stored in the j-th column of the array `BB`
 *                       as follows:
 *                       if `uplo='U'`, `BB[kb+i-j + j*ldbb] = B(i,j)` for
 *                       `max(0,j-kb)<=i<=j`;
 *                       if `uplo='L'`, `BB[i-j + j*ldbb] = B(i,j)` for
 *                       `j<=i<=min(n-1,j+kb)`.
 *                       On exit, the factor S from the split Cholesky factorization
 *                       `B = S**T*S`, as returned by SPBSTF.
 * @param[in]     ldbb   The leading dimension of the array `BB`. `ldbb>=kb+1`.
 * @param[out]    W      Array of dimension (`n`).
 *                       If `info=0`, the eigenvalues in ascending order.
 * @param[out]    Z      Array of dimension (`ldz`, `n`).
 *                       If `jobz='V'`, then if `info=0`, `Z` contains the matrix Z of
 *                       eigenvectors, with column `i` of `Z` holding the
 *                       eigenvector associated with `W[i]`. The eigenvectors are
 *                       normalized so `Z**T*B*Z = I`.
 *                       If `jobz='N'`, then `Z` is not referenced.
 * @param[in]     ldz    The leading dimension of the array `Z`. `ldz>=1`, and if
 *                       `jobz='V'`, `ldz>=max(1,n)`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `jobz='N'` and `n<=1`, `lwork>=1`.
 *                       If `jobz='V'` and `n<=1`, `lwork>=1+2*n`.
 *                       If `jobz='N'` and `n>1`, `lwork>=2*n`.
 *                       If `jobz='V'` and `n>1`, `lwork>=1 + 5*n + 2*n**2`.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal sizes of the `work` and `iwork`
 *                       arrays, returns these values as the first entries of the `work`
 *                       and `iwork` arrays, and no error message related to `lwork` or
 *                       `liwork` is issued by XERBLA.
 * @param[out]    iwork  Array of dimension (`max(1,liwork)`).
 *                       On exit, if `liwork>0`, `iwork[0]` returns the optimal `liwork`.
 * @param[in]     liwork The dimension of the array `iwork`.
 *                       If `jobz='N'` or `n<=1`, `liwork>=1`.
 *                       If `jobz='V'` and `n>1`, `liwork>=3 + 5*n`.
 *                       If `liwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the optimal sizes of the `work` and
 *                       `iwork` arrays, returns these values as the first entries of
 *                       the `work` and `iwork` arrays, and no error message related to
 *                       `lwork` or `liwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: if `info=i`, and i is:
 *                         - `<=n`: the algorithm failed to converge:
 *                           i off-diagonal elements of an intermediate
 *                           tridiagonal form did not converge to zero;
 *                         - `>n`: if `info=n+i`, for `1<=i<=n`, then SPBSTF
 *                           returned `info=i`: B is not positive definite.
 *                           The factorization of B could not be completed and
 *                           no eigenvalues or eigenvectors were computed.
 */
void ssbgvd(
    const char* jobz,
    const char* uplo,
    const INT n,
    const INT ka,
    const INT kb,
    f32* restrict AB,
    const INT ldab,
    f32* restrict BB,
    const INT ldbb,
    f32* restrict W,
    f32* restrict Z,
    const INT ldz,
    f32* restrict work,
    const INT lwork,
    INT* restrict iwork,
    const INT liwork,
    INT* info)
{
    const f32 ONE = 1.0f;
    const f32 ZERO = 0.0f;

    INT lquery, upper, wantz;
    INT iinfo, inde, indwk2, indwrk, liwmin, llwrk2, lwmin;
    char vect;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    lquery = (lwork == -1 || liwork == -1);

    *info = 0;
    if (n <= 1) {
        liwmin = 1;
        if (wantz) {
            lwmin = 1 + 2 * n;
        } else {
            lwmin = 1;
        }
    } else if (wantz) {
        liwmin = 3 + 5 * n;
        lwmin = 1 + 5 * n + 2 * n * n;
    } else {
        liwmin = 1;
        lwmin = 2 * n;
    }

    if (!wantz && !(jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -1;
    } else if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (ka < 0) {
        *info = -4;
    } else if (kb < 0 || kb > ka) {
        *info = -5;
    } else if (ldab < ka + 1) {
        *info = -7;
    } else if (ldbb < kb + 1) {
        *info = -9;
    } else if (ldz < 1 || (wantz && ldz < n)) {
        *info = -12;
    }

    if (*info == 0) {
        work[0] = sroundup_lwork(lwmin);
        iwork[0] = liwmin;

        if (lwork < lwmin && !lquery) {
            *info = -14;
        } else if (liwork < liwmin && !lquery) {
            *info = -16;
        }
    }

    if (*info != 0) {
        xerbla("SSBGVD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0)
        return;

    // Form a split Cholesky factorization of B
    spbstf(uplo, n, kb, BB, ldbb, info);
    if (*info != 0) {
        *info = n + *info;
        return;
    }

    // Transform problem to standard eigenvalue problem
    inde = 0;
    indwrk = inde + n;
    indwk2 = indwrk + n * n;
    llwrk2 = lwork - indwk2;
    ssbgst(jobz, uplo, n, ka, kb, AB, ldab, BB, ldbb, Z, ldz, work, &iinfo);

    // Reduce to tridiagonal form
    if (wantz) {
        vect = 'U';
    } else {
        vect = 'N';
    }
    ssbtrd(&vect, uplo, n, ka, AB, ldab, W, &work[inde], Z, ldz, &work[indwrk], &iinfo);

    // For eigenvalues only, call ssterf. For eigenvectors, call sstedc.
    if (!wantz) {
        ssterf(n, W, &work[inde], info);
    } else {
        sstedc("I", n, W, &work[inde], &work[indwrk], n, &work[indwk2], llwrk2, iwork, liwork, info);
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n,
                    ONE, Z, ldz, &work[indwrk], n, ZERO, &work[indwk2], n);
        slacpy("A", n, n, &work[indwk2], n, Z, ldz);
    }

    work[0] = sroundup_lwork(lwmin);
    iwork[0] = liwmin;
}
