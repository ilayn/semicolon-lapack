/**
 * @file chegvd.c
 * @brief CHEGVD computes all the eigenvalues, and optionally, the eigenvectors
 *        of a complex generalized Hermitian-definite eigenproblem, using a
 *        divide and conquer algorithm for the eigenvectors.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * CHEGVD computes all the eigenvalues, and optionally, the eigenvectors
 * of a complex generalized Hermitian-definite eigenproblem, of the form
 * A*x=(lambda)*B*x, A*B*x=(lambda)*x, or B*A*x=(lambda)*x. Here A and
 * B are assumed to be Hermitian and B is also positive definite.
 * If eigenvectors are desired, it uses a divide and conquer algorithm.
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
 *                       On entry, the Hermitian matrix B. If `uplo='U'`, the
 *                       leading `n`-by-`n` upper triangular part of `B` contains the
 *                       upper triangular part of the matrix B. If `uplo='L'`,
 *                       the leading `n`-by-`n` lower triangular part of `B` contains
 *                       the lower triangular part of the matrix B.
 *                       On exit, if `info<=n`, the part of `B` containing the matrix is
 *                       overwritten by the triangular factor U or L from the Cholesky
 *                       factorization `B = U**H*U` or `B = L*L**H`.
 * @param[in]     ldb    The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[out]    W      Array of dimension (`n`).
 *                       If `info=0`, the eigenvalues in ascending order.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The length of the array `work`.
 *                       If `n<=1`, `lwork>=1`.
 *                       If `jobz='N'` and `n>1`, `lwork>=n + 1`.
 *                       If `jobz='V'` and `n>1`, `lwork>=2*n + n**2`.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal sizes of the `work`, `rwork` and
 *                       `iwork` arrays, returns these values as the first entries of
 *                       the `work`, `rwork` and `iwork` arrays, and no error message
 *                       related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    rwork  Array of dimension (`max(1,lrwork)`).
 *                       On exit, if `info=0`, `rwork[0]` returns the optimal `lrwork`.
 * @param[in]     lrwork The dimension of the array `rwork`.
 *                       If `n<=1`, `lrwork>=1`.
 *                       If `jobz='N'` and `n>1`, `lrwork>=n`.
 *                       If `jobz='V'` and `n>1`, `lrwork>=1 + 5*n + 2*n**2`.
 *                       If `lrwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the optimal sizes of the `work`, `rwork`
 *                       and `iwork` arrays, returns these values as the first entries
 *                       of the `work`, `rwork` and `iwork` arrays, and no error message
 *                       related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    iwork  Array of dimension (`max(1,liwork)`).
 *                       On exit, if `info=0`, `iwork[0]` returns the optimal `liwork`.
 * @param[in]     liwork The dimension of the array `iwork`.
 *                       If `n<=1`, `liwork>=1`.
 *                       If `jobz='N'` and `n>1`, `liwork>=1`.
 *                       If `jobz='V'` and `n>1`, `liwork>=3 + 5*n`.
 *                       If `liwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the optimal sizes of the `work`, `rwork`
 *                       and `iwork` arrays, returns these values as the first entries
 *                       of the `work`, `rwork` and `iwork` arrays, and no error message
 *                       related to `lwork` or `lrwork` or `liwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: CPOTRF or CHEEVD returned an error code:
 *                         - `<=n`: if `info=i` and `jobz='N'`, then the algorithm
 *                           failed to converge; i off-diagonal elements of an
 *                           intermediate tridiagonal form did not converge to
 *                           zero;
 *                           if `info=i` and `jobz='V'`, then the algorithm
 *                           failed to compute an eigenvalue while working on
 *                           the submatrix lying in the `info/(n+1)`-th through
 *                           the `mod(info,n+1)`-th rows and columns;
 *                         - `>n`: if `info=n+i`, for `1<=i<=n`, then the leading
 *                           principal minor of order i of B is not positive.
 *                           The factorization of B could not be completed and
 *                           no eigenvalues or eigenvectors were computed.
 */
void chegvd(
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
    const INT lrwork,
    INT* restrict iwork,
    const INT liwork,
    INT* info)
{
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    INT wantz, upper, lquery;
    INT liwmin, lrwmin, lwmin, lopt, lropt, liopt;
    char trans;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    lquery = (lwork == -1 || lrwork == -1 || liwork == -1);

    *info = 0;
    if (n <= 1) {
        lwmin = 1;
        lrwmin = 1;
        liwmin = 1;
    } else if (wantz) {
        lwmin = 2 * n + n * n;
        lrwmin = 1 + 5 * n + 2 * n * n;
        liwmin = 3 + 5 * n;
    } else {
        lwmin = n + 1;
        lrwmin = n;
        liwmin = 1;
    }
    lopt = lwmin;
    lropt = lrwmin;
    liopt = liwmin;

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
        work[0] = CMPLXF(sroundup_lwork(lopt), 0.0f);
        rwork[0] = sroundup_lwork(lropt);
        iwork[0] = liopt;

        if (lwork < lwmin && !lquery) {
            *info = -11;
        } else if (lrwork < lrwmin && !lquery) {
            *info = -13;
        } else if (liwork < liwmin && !lquery) {
            *info = -15;
        }
    }

    if (*info != 0) {
        xerbla("CHEGVD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0) {
        return;
    }

    /* Form a Cholesky factorization of B */
    cpotrf(uplo, n, B, ldb, info);
    if (*info != 0) {
        *info = n + *info;
        return;
    }

    /* Transform problem to standard eigenvalue problem and solve */
    chegst(itype, uplo, n, A, lda, B, ldb, info);
    cheevd(jobz, uplo, n, A, lda, W, work, lwork, rwork, lrwork,
           iwork, liwork, info);

    lopt = (lopt > (INT)crealf(work[0])) ? lopt : (INT)crealf(work[0]);
    lropt = (lropt > (INT)rwork[0]) ? lropt : (INT)rwork[0];
    liopt = (liopt > iwork[0]) ? liopt : iwork[0];

    if (wantz && *info == 0) {
        /* Backtransform eigenvectors to the original problem */
        if (itype == 1 || itype == 2) {
            /* For A*x=(lambda)*B*x and A*B*x=(lambda)*x;
               backtransform eigenvectors: x = inv(L)**H *y or inv(U)*y */
            if (upper) {
                trans = 'N';
            } else {
                trans = 'C';
            }

            cblas_ctrsm(CblasColMajor, CblasLeft,
                        upper ? CblasUpper : CblasLower,
                        trans == 'N' ? CblasNoTrans : CblasConjTrans,
                        CblasNonUnit, n, n, &CONE, B, ldb, A, lda);
        } else if (itype == 3) {
            /* For B*A*x=(lambda)*x;
               backtransform eigenvectors: x = L*y or U**H *y */
            if (upper) {
                trans = 'C';
            } else {
                trans = 'N';
            }

            cblas_ctrmm(CblasColMajor, CblasLeft,
                        upper ? CblasUpper : CblasLower,
                        trans == 'C' ? CblasConjTrans : CblasNoTrans,
                        CblasNonUnit, n, n, &CONE, B, ldb, A, lda);
        }
    }

    work[0] = CMPLXF(sroundup_lwork(lopt), 0.0f);
    rwork[0] = sroundup_lwork(lropt);
    iwork[0] = liopt;
}
