/**
 * @file chegv_2stage.c
 * @brief CHEGV_2STAGE computes all the eigenvalues, and optionally, the
 *        eigenvectors of a complex generalized Hermitian-definite eigenproblem,
 *        using the 2stage technique for the reduction to tridiagonal.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * CHEGV_2STAGE computes all the eigenvalues, and optionally, the eigenvectors
 * of a complex generalized Hermitian-definite eigenproblem, of the form
 * A*x=(lambda)*B*x, A*B*x=(lambda)*x, or B*A*x=(lambda)*x.
 * Here A and B are assumed to be Hermitian and B is also
 * positive definite.
 * This routine uses the 2stage technique for the reduction to tridiagonal
 * which showed higher performance on recent architecture and for large
 * sizes `n>2000`.
 *
 * @param[in]     itype  Specifies the problem type to be solved:
 *                       - `1`: A*x = (lambda)*B*x
 *                       - `2`: A*B*x = (lambda)*x
 *                       - `3`: B*A*x = (lambda)*x
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
 *                         Not available in this release.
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
 * @param[in]     lwork  The length of the array `work`. `lwork>=1`, when `n<=1`;
 *                       otherwise
 *                       If `jobz='N'` and `n>1`, `lwork` must be queried.
 *                       @rst
 *                       .. code-block:: text
 *
 *                           lwork = MAX(1, dimension) where
 *                           dimension = max(stage1,stage2) + (kd+1)*n + n
 *                                     = n*kd + n*max(kd+1,FACTOPTNB)
 *                                       + max(2*kd*kd, kd*NTHREADS)
 *                                       + (kd+1)*n + n
 *                       @endrst
 *                       where `kd` is the blocking size of the reduction,
 *                       FACTOPTNB is the blocking used by the QR or LQ
 *                       algorithm, usually FACTOPTNB=128 is a good choice
 *                       NTHREADS is the number of threads used when
 *                       openMP compilation is enabled, otherwise =1.
 *                       If `jobz='V'` and `n>1`, `lwork` must be queried. Not yet available.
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
void chegv_2stage(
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

    INT lquery, upper, wantz;
    INT neig, lwmin, lhtrd, lwtrd, kd, ib;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    lquery = (lwork == -1);

    *info = 0;
    if (itype < 1 || itype > 3) {
        *info = -1;
    } else if (!(jobz[0] == 'N' || jobz[0] == 'n')) {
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

    if (*info == 0) {
        kd = ilaenv2stage(1, "CHETRD_2STAGE", jobz, n, -1, -1, -1);
        ib = ilaenv2stage(2, "CHETRD_2STAGE", jobz, n, kd, -1, -1);
        lhtrd = ilaenv2stage(3, "CHETRD_2STAGE", jobz, n, kd, ib, -1);
        lwtrd = ilaenv2stage(4, "CHETRD_2STAGE", jobz, n, kd, ib, -1);
        lwmin = n + lhtrd + lwtrd;
        work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);

        if (lwork < lwmin && !lquery) {
            *info = -11;
        }
    }

    if (*info != 0) {
        xerbla("CHEGV_2STAGE ", -(*info));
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
    cheev_2stage(jobz, uplo, n, A, lda, W, work, lwork, rwork, info);

    if (wantz) {
        neig = n;
        if (*info > 0) {
            neig = *info - 1;
        }
        if (itype == 1 || itype == 2) {
            if (upper) {
                cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans,
                            CblasNonUnit, n, neig, &ONE, B, ldb, A, lda);
            } else {
                cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans,
                            CblasNonUnit, n, neig, &ONE, B, ldb, A, lda);
            }
        } else if (itype == 3) {
            if (upper) {
                cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans,
                            CblasNonUnit, n, neig, &ONE, B, ldb, A, lda);
            } else {
                cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans,
                            CblasNonUnit, n, neig, &ONE, B, ldb, A, lda);
            }
        }
    }

    work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
}
