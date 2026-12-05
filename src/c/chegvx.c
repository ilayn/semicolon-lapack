/**
 * @file chegvx.c
 * @brief CHEGVX computes selected eigenvalues, and optionally, eigenvectors
 *        of a complex generalized Hermitian-definite eigenproblem.
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * CHEGVX computes selected eigenvalues, and optionally, eigenvectors
 * of a complex generalized Hermitian-definite eigenproblem, of the form
 * A*x=(lambda)*B*x, A*B*x=(lambda)*x, or B*A*x=(lambda)*x. Here A and
 * B are assumed to be Hermitian and B is also positive definite.
 * Eigenvalues and eigenvectors can be selected by specifying either a
 * range of values or a range of indices for the desired eigenvalues.
 *
 * @param[in]     itype  Specifies the problem type to be solved:
 *                       - `1`: A*x = (lambda)*B*x
 *                       - `2`: A*B*x = (lambda)*x
 *                       - `3`: B*A*x = (lambda)*x
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
 * @param[in]     range
 *                       - `'A'`: all eigenvalues will be found.
 *                       - `'V'`: all eigenvalues in the half-open interval (`vl`,`vu`]
 *                         will be found.
 *                       - `'I'`: the `il`-th through `iu`-th eigenvalues will be found.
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
 *                       On exit, the lower triangle (if `uplo='L'`) or the upper
 *                       triangle (if `uplo='U'`) of `A`, including the diagonal, is
 *                       destroyed.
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
 * @param[in]     vl     If `range='V'`, the lower bound of the interval to
 *                       be searched for eigenvalues. `vl<vu`.
 *                       Not referenced if `range='A'` or `'I'`.
 * @param[in]     vu     If `range='V'`, the upper bound of the interval to
 *                       be searched for eigenvalues. `vl<vu`.
 *                       Not referenced if `range='A'` or `'I'`.
 * @param[in]     il     If `range='I'`, the index of the
 *                       smallest eigenvalue to be returned.
 *                       `0<=il<=iu<=n-1`, if `n>0`; `il=0` and `iu=-1` if `n=0`.
 *                       Not referenced if `range='A'` or `'V'`.
 * @param[in]     iu     If `range='I'`, the index of the
 *                       largest eigenvalue to be returned.
 *                       `0<=il<=iu<=n-1`, if `n>0`; `il=0` and `iu=-1` if `n=0`.
 *                       Not referenced if `range='A'` or `'V'`.
 * @param[in]     abstol The absolute error tolerance for the eigenvalues.
 *                       An approximate eigenvalue is accepted as converged
 *                       when it is determined to lie in an interval [a,b]
 *                       of width less than or equal to `abstol + EPS*max(|a|,|b|)`,
 *                       where EPS is the machine precision. If `abstol` is less than
 *                       or equal to zero, then `EPS*|T|` will be used in its place,
 *                       where `|T|` is the 1-norm of the tridiagonal matrix obtained
 *                       by reducing C to tridiagonal form, where C is the Hermitian
 *                       matrix of the standard Hermitian problem to which the
 *                       generalized problem is transformed.
 *                       Eigenvalues will be computed most accurately when `abstol` is
 *                       set to twice the underflow threshold `2*SLAMCH('S')`, not zero.
 *                       If this routine returns with `info>0`, indicating that some
 *                       eigenvectors did not converge, try setting `abstol` to
 *                       `2*SLAMCH('S')`.
 * @param[out]    m      The total number of eigenvalues found. `0<=m<=n`.
 *                       If `range='A'`, `m=n`, and if `range='I'`, `m=iu-il+1`.
 * @param[out]    W      Array of dimension (`n`).
 *                       The first `m` elements contain the selected
 *                       eigenvalues in ascending order.
 * @param[out]    Z      Array of dimension (`ldz`, `max(1,m)`).
 *                       If `jobz='N'`, then `Z` is not referenced.
 *                       If `jobz='V'`, then if `info=0`, the first `m` columns of `Z`
 *                       contain the orthonormal eigenvectors of the matrix A
 *                       corresponding to the selected eigenvalues, with column `i`
 *                       of `Z` holding the eigenvector associated with `W[i]`.
 *                       The eigenvectors are normalized as follows:
 *                       if `itype=1` or `2`, `Z**H*B*Z = I`;
 *                       if `itype=3`, `Z**H*inv(B)*Z = I`.
 *                       If an eigenvector fails to converge, then that column of `Z`
 *                       contains the latest approximation to the eigenvector, and the
 *                       index of the eigenvector is returned in `ifail`.
 *                       Note: the user must ensure that at least `max(1,m)` columns are
 *                       supplied in the array `Z`; if `range='V'`, the exact value of `m`
 *                       is not known in advance and an upper bound must be used.
 * @param[in]     ldz    The leading dimension of the array `Z`. `ldz>=1`, and if
 *                       `jobz='V'`, `ldz>=max(1,n)`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The length of the array `work`. `lwork>=max(1,2*n)`.
 *                       For optimal efficiency, `lwork>=(nb+1)*n`,
 *                       where `nb` is the blocksize for CHETRD returned by ILAENV.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork  Array of dimension (`7*n`).
 * @param[out]    iwork  Array of dimension (`5*n`).
 * @param[out]    ifail  Array of dimension (`n`).
 *                       If `jobz='V'`, then if `info=0`, the first `m` elements of
 *                       `ifail` are -1. If `info>0`, then `ifail` contains the
 *                       indices of the eigenvectors that failed to converge.
 *                       If `jobz='N'`, then `ifail` is not referenced.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: CPOTRF or CHEEVX returned an error code:
 *                         - `<=n`: if `info=i`, CHEEVX failed to converge;
 *                           i eigenvectors failed to converge. Their indices
 *                           are stored in array `ifail`.
 *                         - `>n`: if `info=n+i`, for `1<=i<=n`, then the leading
 *                           principal minor of order i of B is not positive.
 *                           The factorization of B could not be completed and
 *                           no eigenvalues or eigenvectors were computed.
 */
void chegvx(
    const INT itype,
    const char* jobz,
    const char* range,
    const char* uplo,
    const INT n,
    c64* restrict A,
    const INT lda,
    c64* restrict B,
    const INT ldb,
    const f32 vl,
    const f32 vu,
    const INT il,
    const INT iu,
    const f32 abstol,
    INT* m,
    f32* restrict W,
    c64* restrict Z,
    const INT ldz,
    c64* restrict work,
    const INT lwork,
    f32* restrict rwork,
    INT* restrict iwork,
    INT* restrict ifail,
    INT* info)
{
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    INT wantz, upper, alleig, valeig, indeig, lquery;
    INT lwkopt, nb;
    char trans;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    alleig = (range[0] == 'A' || range[0] == 'a');
    valeig = (range[0] == 'V' || range[0] == 'v');
    indeig = (range[0] == 'I' || range[0] == 'i');
    lquery = (lwork == -1);

    *info = 0;
    if (itype < 1 || itype > 3) {
        *info = -1;
    } else if (!wantz && !(jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -2;
    } else if (!(alleig || valeig || indeig)) {
        *info = -3;
    } else if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -4;
    } else if (n < 0) {
        *info = -5;
    } else if (lda < (n > 1 ? n : 1)) {
        *info = -7;
    } else if (ldb < (n > 1 ? n : 1)) {
        *info = -9;
    } else {
        if (valeig) {
            if (n > 0 && vu <= vl) {
                *info = -11;
            }
        } else if (indeig) {
            if (il < 0 || il > (0 > n - 1 ? 0 : n - 1)) {
                *info = -12;
            } else if (iu < ((n - 1) < il ? (n - 1) : il) || iu > n - 1) {
                *info = -13;
            }
        }
    }
    if (*info == 0) {
        if (ldz < 1 || (wantz && ldz < n)) {
            *info = -18;
        }
    }

    if (*info == 0) {
        nb = lapack_get_nb("HETRD");
        lwkopt = (nb + 1) * n;
        if (lwkopt < 1) {
            lwkopt = 1;
        }
        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);

        if (lwork < (2 * n > 1 ? 2 * n : 1) && !lquery) {
            *info = -20;
        }
    }

    if (*info != 0) {
        xerbla("CHEGVX", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    *m = 0;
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
    cheevx(jobz, range, uplo, n, A, lda, vl, vu, il, iu, abstol,
           m, W, Z, ldz, work, lwork, rwork, iwork, ifail, info);

    if (wantz) {
        /* Backtransform eigenvectors to the original problem */
        if (*info > 0) {
            *m = *info - 1;
        }
        if (itype == 1 || itype == 2) {
            /* x = inv(L)**H*y or inv(U)*y */
            if (upper) {
                trans = 'N';
            } else {
                trans = 'C';
            }

            cblas_ctrsm(CblasColMajor, CblasLeft,
                        upper ? CblasUpper : CblasLower,
                        trans == 'N' ? CblasNoTrans : CblasConjTrans,
                        CblasNonUnit, n, *m, &CONE, B, ldb, Z, ldz);

        } else if (itype == 3) {
            /* x = L*y or U**H*y */
            if (upper) {
                trans = 'C';
            } else {
                trans = 'N';
            }

            cblas_ctrmm(CblasColMajor, CblasLeft,
                        upper ? CblasUpper : CblasLower,
                        trans == 'C' ? CblasConjTrans : CblasNoTrans,
                        CblasNonUnit, n, *m, &CONE, B, ldb, Z, ldz);
        }
    }

    /* Set WORK(1) to optimal complex workspace size */
    work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
}
