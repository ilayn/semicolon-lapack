/**
 * @file chbgvd.c
 * @brief CHBGVD computes all the eigenvalues, and optionally, the eigenvectors
 *        of a complex generalized Hermitian-definite banded eigenproblem,
 *        using a divide and conquer algorithm for the eigenvectors.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * CHBGVD computes all the eigenvalues, and optionally, the eigenvectors
 * of a complex generalized Hermitian-definite banded eigenproblem, of
 * the form A*x=(lambda)*B*x. Here A and B are assumed to be Hermitian
 * and banded, and B is also positive definite. If eigenvectors are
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
 *                       On entry, the upper or lower triangle of the Hermitian band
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
 *                       On entry, the upper or lower triangle of the Hermitian band
 *                       matrix B, stored in the first `kb+1` rows of the array. The
 *                       j-th column of B is stored in the j-th column of the array `BB`
 *                       as follows:
 *                       if `uplo='U'`, `BB[kb+i-j + j*ldbb] = B(i,j)` for
 *                       `max(0,j-kb)<=i<=j`;
 *                       if `uplo='L'`, `BB[i-j + j*ldbb] = B(i,j)` for
 *                       `j<=i<=min(n-1,j+kb)`.
 *                       On exit, the factor S from the split Cholesky factorization
 *                       `B = S**H*S`, as returned by CPBSTF.
 * @param[in]     ldbb   The leading dimension of the array `BB`. `ldbb>=kb+1`.
 * @param[out]    W      Array of dimension (`n`).
 *                       If `info=0`, the eigenvalues in ascending order.
 * @param[out]    Z      Array of dimension (`ldz`, `n`).
 *                       If `jobz='V'`, then if `info=0`, `Z` contains the matrix Z of
 *                       eigenvectors, with column `i` of `Z` holding the
 *                       eigenvector associated with `W[i]`. The eigenvectors are
 *                       normalized so that `Z**H*B*Z = I`.
 *                       If `jobz='N'`, then `Z` is not referenced.
 * @param[in]     ldz    The leading dimension of the array `Z`. `ldz>=1`, and if
 *                       `jobz='V'`, `ldz>=n`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `n<=1`, `lwork>=1+n`.
 *                       If `jobz='N'` and `n>1`, `lwork>=n`.
 *                       If `jobz='V'` and `n>1`, `lwork>=2*n**2`.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal sizes of the `work`, `rwork` and
 *                       `iwork` arrays, returns these values as the first entries of
 *                       the `work`, `rwork` and `iwork` arrays, and no error message
 *                       related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    rwork  Array of dimension (`max(1,lrwork)`).
 *                       On exit, if `info=0`, `rwork[0]` returns the optimal `lrwork`.
 * @param[in]     lrwork The dimension of array `rwork`.
 *                       If `n<=1`, `lrwork>=1+n`.
 *                       If `jobz='N'` and `n>1`, `lrwork>=n`.
 *                       If `jobz='V'` and `n>1`, `lrwork>=1 + 5*n + 2*n**2`.
 *                       If `lrwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the optimal sizes of the `work`, `rwork`
 *                       and `iwork` arrays, returns these values as the first entries
 *                       of the `work`, `rwork` and `iwork` arrays, and no error message
 *                       related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    iwork  Array of dimension (`max(1,liwork)`).
 *                       On exit, if `info=0`, `iwork[0]` returns the optimal `liwork`.
 * @param[in]     liwork The dimension of array `iwork`.
 *                       If `jobz='N'` or `n<=1`, `liwork>=1`.
 *                       If `jobz='V'` and `n>1`, `liwork>=3 + 5*n`.
 *                       If `liwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the optimal sizes of the `work`, `rwork`
 *                       and `iwork` arrays, returns these values as the first entries
 *                       of the `work`, `rwork` and `iwork` arrays, and no error message
 *                       related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: if `info=i`, and i is:
 *                         - `<=n`: the algorithm failed to converge:
 *                           i off-diagonal elements of an intermediate
 *                           tridiagonal form did not converge to zero;
 *                         - `>n`: if `info=n+i`, for `1<=i<=n`, then CPBSTF
 *                           returned `info=i`: B is not positive definite.
 *                           The factorization of B could not be completed and
 *                           no eigenvalues or eigenvectors were computed.
 */
void chbgvd(
    const char* jobz,
    const char* uplo,
    const INT n,
    const INT ka,
    const INT kb,
    c64* restrict AB,
    const INT ldab,
    c64* restrict BB,
    const INT ldbb,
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
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    const c64 CZERO = CMPLXF(0.0f, 0.0f);

    INT iinfo;
    INT inde, indwk2, indwrk, liwmin, llrwk, llwk2, lrwmin, lwmin;
    char vect;

    INT wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    INT upper = (uplo[0] == 'U' || uplo[0] == 'u');
    INT lquery = (lwork == -1 || lrwork == -1 || liwork == -1);

    *info = 0;
    if (n <= 1) {
        lwmin = 1 + n;
        lrwmin = 1 + n;
        liwmin = 1;
    } else if (wantz) {
        lwmin = 2 * n * n;
        lrwmin = 1 + 5 * n + 2 * n * n;
        liwmin = 3 + 5 * n;
    } else {
        lwmin = n;
        lrwmin = n;
        liwmin = 1;
    }
    if (!(wantz || jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -1;
    } else if (!(upper || uplo[0] == 'L' || uplo[0] == 'l')) {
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
        work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
        rwork[0] = (f32)lrwmin;
        iwork[0] = liwmin;

        if (lwork < lwmin && !lquery) {
            *info = -14;
        } else if (lrwork < lrwmin && !lquery) {
            *info = -16;
        } else if (liwork < liwmin && !lquery) {
            *info = -18;
        }
    }

    if (*info != 0) {
        xerbla("CHBGVD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0) {
        return;
    }

    cpbstf(uplo, n, kb, BB, ldbb, info);
    if (*info != 0) {
        *info = n + *info;
        return;
    }

    inde = 0;
    indwrk = inde + n;
    indwk2 = n * n;
    llwk2 = lwork - indwk2;
    llrwk = lrwork - indwrk;
    chbgst(jobz, uplo, n, ka, kb, AB, ldab, BB, ldbb, Z, ldz,
           work, rwork, &iinfo);

    if (wantz) {
        vect = 'U';
    } else {
        vect = 'N';
    }
    chbtrd(&vect, uplo, n, ka, AB, ldab, W, &rwork[inde], Z,
           ldz, work, &iinfo);

    if (!wantz) {
        ssterf(n, W, &rwork[inde], info);
    } else {
        cstedc("I", n, W, &rwork[inde], work, n,
               &work[indwk2], llwk2, &rwork[indwrk], llrwk, iwork, liwork,
               info);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    n, n, n, &CONE, Z, ldz, work, n, &CZERO,
                    &work[indwk2], n);
        clacpy("A", n, n, &work[indwk2], n, Z, ldz);
    }

    work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
    rwork[0] = (f32)lrwmin;
    iwork[0] = liwmin;
}
