/**
 * @file ssygv.c
 * @brief SSYGV computes all the eigenvalues, and optionally, the eigenvectors
 *        of a real generalized symmetric-definite eigenproblem.
 */

#include "semicolon_lapack_single.h"
#include "lapack_tuning.h"
#include "semicolon_cblas.h"

/**
 * SSYGV computes all the eigenvalues, and optionally, the eigenvectors
 * of a real generalized symmetric-definite eigenproblem, of the form
 * A*x=(lambda)*B*x, A*B*x=(lambda)*x, or B*A*x=(lambda)*x.
 * Here A and B are assumed to be symmetric and B is also
 * positive definite.
 *
 * @param[in]     itype  Specifies the problem type to be solved:
 *                       - `1`: A*x = (lambda)*B*x
 *                       - `2`: A*B*x = (lambda)*x
 *                       - `3`: B*A*x = (lambda)*x
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
 * @param[in]     uplo
 *                       - `'U'`: Upper triangles of A and B are stored;
 *                       - `'L'`: Lower triangles of A and B are stored.
 * @param[in]     n      The order of the matrices A and B. `n>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the symmetric matrix A. If `uplo='U'`, the
 *                       leading `n`-by-`n` upper triangular part of `A` contains the
 *                       upper triangular part of the matrix A. If `uplo='L'`,
 *                       the leading `n`-by-`n` lower triangular part of `A` contains
 *                       the lower triangular part of the matrix A.
 *                       On exit, if `jobz='V'`, then if `info=0`, `A` contains the
 *                       matrix Z of eigenvectors. The eigenvectors are normalized
 *                       as follows:
 *                       if `itype=1` or `2`, `Z**T*B*Z = I`;
 *                       if `itype=3`, `Z**T*inv(B)*Z = I`.
 *                       If `jobz='N'`, then on exit the upper triangle (if `uplo='U'`)
 *                       or the lower triangle (if `uplo='L'`) of `A`, including the
 *                       diagonal, is destroyed.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in,out] B      Array of dimension (`ldb`, `n`).
 *                       On entry, the symmetric positive definite matrix B.
 *                       If `uplo='U'`, the leading `n`-by-`n` upper triangular part of `B`
 *                       contains the upper triangular part of the matrix B.
 *                       If `uplo='L'`, the leading `n`-by-`n` lower triangular part of `B`
 *                       contains the lower triangular part of the matrix B.
 *                       On exit, if `info<=n`, the part of `B` containing the matrix is
 *                       overwritten by the triangular factor U or L from the Cholesky
 *                       factorization `B = U**T*U` or `B = L*L**T`.
 * @param[in]     ldb    The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[out]    W      Array of dimension (`n`).
 *                       If `info=0`, the eigenvalues in ascending order.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The length of the array `work`. `lwork>=max(1,3*n-1)`.
 *                       For optimal efficiency, `lwork>=(nb+2)*n`,
 *                       where `nb` is the blocksize for SSYTRD returned by ILAENV.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: SPOTRF or SSYEV returned an error code:
 *                         - `<=n`: if `info=i`, SSYEV failed to converge;
 *                           i off-diagonal elements of an intermediate
 *                           tridiagonal form did not converge to zero;
 *                         - `>n`: if `info=n+i`, for `1<=i<=n`, then the leading
 *                           principal minor of order i of B is not positive.
 *                           The factorization of B could not be completed and
 *                           no eigenvalues or eigenvectors were computed.
 */
void ssygv(
    const INT itype,
    const char* jobz,
    const char* uplo,
    const INT n,
    f32* restrict A,
    const INT lda,
    f32* restrict B,
    const INT ldb,
    f32* restrict W,
    f32* restrict work,
    const INT lwork,
    INT* info)
{
    const f32 ONE = 1.0f;
    INT wantz, upper, lquery;
    INT lwkmin, lwkopt, nb, neig;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    lquery = (lwork == -1);

    *info = 0;
    if (itype < 1 || itype > 3) {
        *info = -1;
    } else if (!wantz && !(jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -2;
    } else if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (lda < (n > 1 ? n : 1)) {
        *info = -6;
    } else if (ldb < (n > 1 ? n : 1)) {
        *info = -8;
    }

    if (*info == 0) {
        lwkmin = (3 * n - 1 > 1) ? 3 * n - 1 : 1;
        nb = lapack_get_nb("SYTRD");
        lwkopt = ((nb + 2) * n > lwkmin) ? (nb + 2) * n : lwkmin;
        work[0] = sroundup_lwork(lwkopt);

        if (lwork < lwkmin && !lquery) {
            *info = -11;
        }
    }

    if (*info != 0) {
        xerbla("SSYGV ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0) {
        return;
    }

    /* Form a Cholesky factorization of B */
    spotrf(uplo, n, B, ldb, info);
    if (*info != 0) {
        *info = n + *info;
        return;
    }

    /* Transform problem to standard eigenvalue problem and solve */
    ssygst(itype, uplo, n, A, lda, B, ldb, info);
    ssyev(jobz, uplo, n, A, lda, W, work, lwork, info);

    if (wantz) {
        /* Backtransform eigenvectors to the original problem */
        neig = n;
        if (*info > 0) {
            neig = *info - 1;
        }
        if (itype == 1 || itype == 2) {
            /* x = inv(L)**T*y or inv(U)*y */
            if (upper) {
                cblas_strsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans,
                            CblasNonUnit, n, neig, ONE, B, ldb, A, lda);
            } else {
                cblas_strsm(CblasColMajor, CblasLeft, CblasLower, CblasTrans,
                            CblasNonUnit, n, neig, ONE, B, ldb, A, lda);
            }
        } else if (itype == 3) {
            /* x = L*y or U**T*y */
            if (upper) {
                cblas_strmm(CblasColMajor, CblasLeft, CblasUpper, CblasTrans,
                            CblasNonUnit, n, neig, ONE, B, ldb, A, lda);
            } else {
                cblas_strmm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans,
                            CblasNonUnit, n, neig, ONE, B, ldb, A, lda);
            }
        }
    }

    work[0] = sroundup_lwork(lwkopt);
}
