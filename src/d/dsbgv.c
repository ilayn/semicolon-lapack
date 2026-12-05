/**
 * @file dsbgv.c
 * @brief DSBGV computes all the eigenvalues, and optionally, the eigenvectors
 *        of a real generalized symmetric-definite banded eigenproblem.
 */

#include "semicolon_lapack_double.h"

/**
 * DSBGV computes all the eigenvalues, and optionally, the eigenvectors
 * of a real generalized symmetric-definite banded eigenproblem, of
 * the form A*x=(lambda)*B*x. Here A and B are assumed to be symmetric
 * and banded, and B is also positive definite.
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
 *                       `B = S**T*S`, as returned by DPBSTF.
 * @param[in]     ldbb   The leading dimension of the array `BB`. `ldbb>=kb+1`.
 * @param[out]    W      Array of dimension (`n`).
 *                       If `info=0`, the eigenvalues in ascending order.
 * @param[out]    Z      Array of dimension (`ldz`, `n`).
 *                       If `jobz='V'`, then if `info=0`, `Z` contains the matrix Z of
 *                       eigenvectors, with column `i` of `Z` holding the
 *                       eigenvector associated with `W[i]`. The eigenvectors are
 *                       normalized so that `Z**T*B*Z = I`.
 *                       If `jobz='N'`, then `Z` is not referenced.
 * @param[in]     ldz    The leading dimension of the array `Z`. `ldz>=1`, and if
 *                       `jobz='V'`, `ldz>=n`.
 * @param[out]    work   Array of dimension (`3*n`).
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: if `info=i`, and i is:
 *                         - `<=n`: the algorithm failed to converge:
 *                           i off-diagonal elements of an intermediate
 *                           tridiagonal form did not converge to zero;
 *                         - `>n`: if `info=n+i`, for `1<=i<=n`, then DPBSTF
 *                           returned `info=i`: B is not positive definite.
 *                           The factorization of B could not be completed and
 *                           no eigenvalues or eigenvectors were computed.
 */
void dsbgv(
    const char* jobz,
    const char* uplo,
    const INT n,
    const INT ka,
    const INT kb,
    f64* restrict AB,
    const INT ldab,
    f64* restrict BB,
    const INT ldbb,
    f64* restrict W,
    f64* restrict Z,
    const INT ldz,
    f64* restrict work,
    INT* info)
{
    INT upper, wantz;
    INT iinfo, inde, indwrk;
    char vect;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    upper = (uplo[0] == 'U' || uplo[0] == 'u');

    *info = 0;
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
    if (*info != 0) {
        xerbla("DSBGV", -(*info));
        return;
    }

    if (n == 0)
        return;

    // Form a split Cholesky factorization of B
    dpbstf(uplo, n, kb, BB, ldbb, info);
    if (*info != 0) {
        *info = n + *info;
        return;
    }

    // Transform problem to standard eigenvalue problem
    inde = 0;
    indwrk = inde + n;
    dsbgst(jobz, uplo, n, ka, kb, AB, ldab, BB, ldbb, Z, ldz, &work[indwrk], &iinfo);

    // Reduce to tridiagonal form
    if (wantz) {
        vect = 'U';
    } else {
        vect = 'N';
    }
    dsbtrd(&vect, uplo, n, ka, AB, ldab, W, &work[inde], Z, ldz, &work[indwrk], &iinfo);

    // For eigenvalues only, call dsterf. For eigenvectors, call dsteqr.
    if (!wantz) {
        dsterf(n, W, &work[inde], info);
    } else {
        dsteqr(jobz, n, W, &work[inde], Z, ldz, &work[indwrk], info);
    }
}
