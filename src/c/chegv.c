/**
 * @file chegv.c
 * @brief CHEGV computes all the eigenvalues, and optionally, the eigenvectors
 *        of a complex generalized Hermitian-definite eigenproblem.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include "semicolon_cblas.h"
#include "lapack_tuning.h"

/**
 * CHEGV computes all the eigenvalues, and optionally, the eigenvectors
 * of a complex generalized Hermitian-definite eigenproblem, of the form
 * A*x=(lambda)*B*x, A*B*x=(lambda)*x, or B*A*x=(lambda)*x.
 * Here A and B are assumed to be Hermitian and B is also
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
 *                       On entry, the Hermitian matrix A. If `uplo='U'`, the
 *                       leading `n`-by-`n` upper triangular part of `A` contains the
 *                       upper triangular part of the matrix A. If `uplo='L'`,
 *                       the leading `n`-by-`n` lower triangular part of `A` contains
 *                       the lower triangular part of the matrix A.
 *                       On exit, if `jobz='V'`, then if `info=0`, `A` contains the
 *                       matrix Z of eigenvectors. The eigenvectors are normalized
 *                       as follows:
 *                       if `itype=1` or `2`, `Z**H*B*Z = I`;
 *                       if `itype=3`, `Z**H*inv(B)*Z = I`.
 *                       If `jobz='N'`, then on exit the upper triangle (if `uplo='U'`)
 *                       or the lower triangle (if `uplo='L'`) of `A`, including the
 *                       diagonal, is destroyed.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in,out] B      Array of dimension (`ldb`, `n`).
 *                       On entry, the Hermitian positive definite matrix B.
 *                       If `uplo='U'`, the leading `n`-by-`n` upper triangular part of `B`
 *                       contains the upper triangular part of the matrix B.
 *                       If `uplo='L'`, the leading `n`-by-`n` lower triangular part of `B`
 *                       contains the lower triangular part of the matrix B.
 *                       On exit, if `info<=n`, the part of `B` containing the matrix is
 *                       overwritten by the triangular factor U or L from the Cholesky
 *                       factorization `B = U**H*U` or `B = L*L**H`.
 * @param[in]     ldb    The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[out]    W      Array of dimension (`n`).
 *                       If `info=0`, the eigenvalues in ascending order.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The length of the array `work`. `lwork>=max(1,2*n-1)`.
 *                       For optimal efficiency, `lwork>=(nb+1)*n`,
 *                       where `nb` is the blocksize for CHETRD returned by ILAENV.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork  Array of dimension (`max(1,3*n-2)`).
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: CPOTRF or CHEEV returned an error code:
 *                         - `<=n`: if `info=i`, CHEEV failed to converge;
 *                           i off-diagonal elements of an intermediate
 *                           tridiagonal form did not converge to zero;
 *                         - `>n`: if `info=n+i`, for `1<=i<=n`, then the leading
 *                           principal minor of order i of B is not positive.
 *                           The factorization of B could not be completed and
 *                           no eigenvalues or eigenvectors were computed.
 */
void chegv(
    const INT itype,
    const char* jobz,
    const char* uplo,
    const INT n,
    c64* restrict A,
    const INT lda,
    c64* restrict B,
    const INT ldb,
    f32* restrict W,
    c64* restrict work,
    const INT lwork,
    f32* restrict rwork,
    INT* info)
{
    const c64 ONE = CMPLXF(1.0f, 0.0f);

    INT wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    INT upper = (uplo[0] == 'U' || uplo[0] == 'u');
    INT lquery = (lwork == -1);

    *info = 0;
    if (itype < 1 || itype > 3) {
        *info = -1;
    } else if (!wantz && !(jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -2;
    } else if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -6;
    } else if (ldb < (1 > n ? 1 : n)) {
        *info = -8;
    }

    INT lwkopt = 1;
    if (*info == 0) {
        INT nb = lapack_get_nb("HETRD");
        lwkopt = (nb + 1) * n;
        if (lwkopt < 1) {
            lwkopt = 1;
        }
        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);

        if (lwork < (1 > 2 * n - 1 ? 1 : 2 * n - 1) && !lquery) {
            *info = -11;
        }
    }

    if (*info != 0) {
        xerbla("CHEGV ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0) {
        return;
    }

    cpotrf(uplo, n, B, ldb, info);
    if (*info != 0) {
        *info = n + *info;
        return;
    }

    chegst(itype, uplo, n, A, lda, B, ldb, info);
    cheev(jobz, uplo, n, A, lda, W, work, lwork, rwork, info);

    if (wantz) {

        INT neig = n;
        if (*info > 0) {
            neig = *info - 1;
        }
        if (itype == 1 || itype == 2) {

            char trans;
            if (upper) {
                trans = 'N';
            } else {
                trans = 'C';
            }

            cblas_ctrsm(CblasColMajor, CblasLeft,
                        upper ? CblasUpper : CblasLower,
                        trans == 'N' ? CblasNoTrans : CblasConjTrans,
                        CblasNonUnit, n, neig,
                        &ONE, B, ldb, A, lda);

        } else if (itype == 3) {

            char trans;
            if (upper) {
                trans = 'C';
            } else {
                trans = 'N';
            }

            cblas_ctrmm(CblasColMajor, CblasLeft,
                        upper ? CblasUpper : CblasLower,
                        trans == 'C' ? CblasConjTrans : CblasNoTrans,
                        CblasNonUnit, n, neig,
                        &ONE, B, ldb, A, lda);
        }
    }

    work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
}
