/**
 * @file zhpgvx.c
 * @brief ZHPGVX computes selected eigenvalues and, optionally, eigenvectors
 *        of a complex generalized Hermitian-definite eigenproblem in packed
 *        storage.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * ZHPGVX computes selected eigenvalues and, optionally, eigenvectors
 * of a complex generalized Hermitian-definite eigenproblem, of the form
 * A*x=(lambda)*B*x, A*B*x=(lambda)*x, or B*A*x=(lambda)*x. Here A and
 * B are assumed to be Hermitian, stored in packed format, and B is also
 * positive definite. Eigenvalues and eigenvectors can be selected by
 * specifying either a range of values or a range of indices for the
 * desired eigenvalues.
 *
 * @param[in]     itype  Specifies the problem type to be solved:
 *                       - `1`: A*x = (lambda)*B*x
 *                       - `2`: A*B*x = (lambda)*x
 *                       - `3`: B*A*x = (lambda)*x
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
 * @param[in]     range
 *                       - `'A'`: all eigenvalues will be found;
 *                       - `'V'`: all eigenvalues in the half-open interval (`vl`,`vu`]
 *                         will be found;
 *                       - `'I'`: the `il`-th through `iu`-th eigenvalues will be found.
 * @param[in]     uplo
 *                       - `'U'`: Upper triangles of A and B are stored;
 *                       - `'L'`: Lower triangles of A and B are stored.
 * @param[in]     n      The order of the matrices A and B. `n>=0`.
 * @param[in,out] AP     Array of dimension (`n*(n+1)/2`).
 *                       On entry, the upper or lower triangle of the Hermitian matrix
 *                       A, packed columnwise in a linear array. The j-th column of A
 *                       is stored in the array `AP` as follows:
 *                       if `uplo='U'`, `AP[i + j*(j+1)/2] = A(i,j)` for `0<=i<=j`;
 *                       if `uplo='L'`, `AP[i + j*(2*n-j-1)/2] = A(i,j)` for
 *                       `j<=i<=n-1`.
 *                       On exit, the contents of `AP` are destroyed.
 * @param[in,out] BP     Array of dimension (`n*(n+1)/2`).
 *                       On entry, the upper or lower triangle of the Hermitian matrix
 *                       B, packed columnwise in a linear array. The j-th column of B
 *                       is stored in the array `BP` as follows:
 *                       if `uplo='U'`, `BP[i + j*(j+1)/2] = B(i,j)` for `0<=i<=j`;
 *                       if `uplo='L'`, `BP[i + j*(2*n-j-1)/2] = B(i,j)` for
 *                       `j<=i<=n-1`.
 *                       On exit, the triangular factor U or L from the Cholesky
 *                       factorization `B = U**H*U` or `B = L*L**H`, in the same storage
 *                       format as B.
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
 *                       by reducing `AP` to tridiagonal form.
 *                       Eigenvalues will be computed most accurately when `abstol` is
 *                       set to twice the underflow threshold `2*DLAMCH('S')`, not zero.
 *                       If this routine returns with `info>0`, indicating that some
 *                       eigenvectors did not converge, try setting `abstol` to
 *                       `2*DLAMCH('S')`.
 * @param[out]    m      The total number of eigenvalues found. `0<=m<=n`.
 *                       If `range='A'`, `m=n`, and if `range='I'`, `m=iu-il+1`.
 * @param[out]    W      Array of dimension (`n`).
 *                       On normal exit, the first `m` elements contain the selected
 *                       eigenvalues in ascending order.
 * @param[out]    Z      Array of dimension (`ldz`, `n`).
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
 * @param[out]    work   Array of dimension (`2*n`).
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
 *                       - `info>0`: ZPPTRF or ZHPEVX returned an error code:
 *                         - `<=n`: if `info=i`, ZHPEVX failed to converge;
 *                           i eigenvectors failed to converge. Their indices
 *                           are stored in array `ifail`.
 *                         - `>n`: if `info=n+i`, for `1<=i<=n`, then the leading
 *                           principal minor of order i of B is not positive.
 *                           The factorization of B could not be completed and
 *                           no eigenvalues or eigenvectors were computed.
 */
void zhpgvx(
    const INT itype,
    const char* jobz,
    const char* range,
    const char* uplo,
    const INT n,
    c128* restrict AP,
    c128* restrict BP,
    const f64 vl,
    const f64 vu,
    const INT il,
    const INT iu,
    const f64 abstol,
    INT* m,
    f64* restrict W,
    c128* restrict Z,
    const INT ldz,
    c128* restrict work,
    f64* restrict rwork,
    INT* restrict iwork,
    INT* restrict ifail,
    INT* info)
{
    INT wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    INT upper = (uplo[0] == 'U' || uplo[0] == 'u');
    INT alleig = (range[0] == 'A' || range[0] == 'a');
    INT valeig = (range[0] == 'V' || range[0] == 'v');
    INT indeig = (range[0] == 'I' || range[0] == 'i');

    *info = 0;
    if (itype < 1 || itype > 3) {
        *info = -1;
    } else if (!(wantz || (jobz[0] == 'N' || jobz[0] == 'n'))) {
        *info = -2;
    } else if (!(alleig || valeig || indeig)) {
        *info = -3;
    } else if (!(upper || (uplo[0] == 'L' || uplo[0] == 'l'))) {
        *info = -4;
    } else if (n < 0) {
        *info = -5;
    } else {
        if (valeig) {
            if (n > 0 && vu <= vl) {
                *info = -9;
            }
        } else if (indeig) {
            if (il < 0) {
                *info = -10;
            } else if (iu < ((n - 1) < il ? (n - 1) : il) || iu > n - 1) {
                *info = -11;
            }
        }
    }
    if (*info == 0) {
        if (ldz < 1 || (wantz && ldz < n)) {
            *info = -16;
        }
    }

    if (*info != 0) {
        xerbla("ZHPGVX", -(*info));
        return;
    }

    *m = 0;
    if (n == 0) {
        return;
    }

    zpptrf(uplo, n, BP, info);
    if (*info != 0) {
        *info = n + *info;
        return;
    }

    zhpgst(itype, uplo, n, AP, BP, info);
    zhpevx(jobz, range, uplo, n, AP, vl, vu, il, iu, abstol,
           m, W, Z, ldz, work, rwork, iwork, ifail, info);

    if (wantz) {
        if (*info > 0) {
            *m = *info - 1;
        }
        if (itype == 1 || itype == 2) {
            char trans;
            if (upper) {
                trans = 'N';
            } else {
                trans = 'C';
            }

            CBLAS_TRANSPOSE cblas_trans = (trans == 'N') ?
                CblasNoTrans : CblasConjTrans;

            for (INT j = 0; j < *m; j++) {
                cblas_ztpsv(CblasColMajor,
                            upper ? CblasUpper : CblasLower,
                            cblas_trans, CblasNonUnit,
                            n, BP, &Z[j * ldz], 1);
            }
        } else if (itype == 3) {
            char trans;
            if (upper) {
                trans = 'C';
            } else {
                trans = 'N';
            }

            CBLAS_TRANSPOSE cblas_trans = (trans == 'N') ?
                CblasNoTrans : CblasConjTrans;

            for (INT j = 0; j < *m; j++) {
                cblas_ztpmv(CblasColMajor,
                            upper ? CblasUpper : CblasLower,
                            cblas_trans, CblasNonUnit,
                            n, BP, &Z[j * ldz], 1);
            }
        }
    }
}
