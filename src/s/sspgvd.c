/**
 * @file sspgvd.c
 * @brief SSPGVD computes all the eigenvalues, and optionally, the eigenvectors
 *        of a real generalized symmetric-definite eigenproblem in packed
 *        storage, using a divide and conquer algorithm for the eigenvectors.
 */

#include "semicolon_lapack_single.h"
#include "semicolon_cblas.h"

/**
 * SSPGVD computes all the eigenvalues, and optionally, the eigenvectors
 * of a real generalized symmetric-definite eigenproblem, of the form
 * A*x=(lambda)*B*x, A*B*x=(lambda)*x, or B*A*x=(lambda)*x. Here A and
 * B are assumed to be symmetric, stored in packed format, and B is also
 * positive definite.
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
 * @param[in,out] AP     Array of dimension (`n*(n+1)/2`).
 *                       On entry, the upper or lower triangle of the symmetric matrix
 *                       A, packed columnwise in a linear array. The j-th column of A
 *                       is stored in the array `AP` as follows:
 *                       if `uplo='U'`, `AP[i + j*(j+1)/2] = A(i,j)` for `0<=i<=j`;
 *                       if `uplo='L'`, `AP[i + j*(2*n-j-1)/2] = A(i,j)` for
 *                       `j<=i<=n-1`.
 *                       On exit, the contents of `AP` are destroyed.
 * @param[in,out] BP     Array of dimension (`n*(n+1)/2`).
 *                       On entry, the upper or lower triangle of the symmetric matrix
 *                       B, packed columnwise in a linear array. The j-th column of B
 *                       is stored in the array `BP` as follows:
 *                       if `uplo='U'`, `BP[i + j*(j+1)/2] = B(i,j)` for `0<=i<=j`;
 *                       if `uplo='L'`, `BP[i + j*(2*n-j-1)/2] = B(i,j)` for
 *                       `j<=i<=n-1`.
 *                       On exit, the triangular factor U or L from the Cholesky
 *                       factorization `B = U**T*U` or `B = L*L**T`, in the same storage
 *                       format as B.
 * @param[out]    W      Array of dimension (`n`).
 *                       If `info=0`, the eigenvalues in ascending order.
 * @param[out]    Z      Array of dimension (`ldz`, `n`).
 *                       If `jobz='V'`, then if `info=0`, `Z` contains the matrix Z of
 *                       eigenvectors. The eigenvectors are normalized as follows:
 *                       if `itype=1` or `2`, `Z**T*B*Z = I`;
 *                       if `itype=3`, `Z**T*inv(B)*Z = I`.
 *                       If `jobz='N'`, then `Z` is not referenced.
 * @param[in]     ldz    The leading dimension of the array `Z`. `ldz>=1`, and if
 *                       `jobz='V'`, `ldz>=max(1,n)`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the required `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `n<=1`, `lwork>=1`.
 *                       If `jobz='N'` and `n>1`, `lwork>=2*n`.
 *                       If `jobz='V'` and `n>1`, `lwork>=1 + 6*n + 2*n**2`.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the required sizes of the `work` and `iwork`
 *                       arrays, returns these values as the first entries of the `work`
 *                       and `iwork` arrays, and no error message related to `lwork` or
 *                       `liwork` is issued by XERBLA.
 * @param[out]    iwork  Array of dimension (`max(1,liwork)`).
 *                       On exit, if `info=0`, `iwork[0]` returns the required `liwork`.
 * @param[in]     liwork The dimension of the array `iwork`.
 *                       If `jobz='N'` or `n<=1`, `liwork>=1`.
 *                       If `jobz='V'` and `n>1`, `liwork>=3 + 5*n`.
 *                       If `liwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the required sizes of the `work` and
 *                       `iwork` arrays, returns these values as the first entries of
 *                       the `work` and `iwork` arrays, and no error message related to
 *                       `lwork` or `liwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: SPPTRF or SSPEVD returned an error code:
 *                         - `<=n`: if `info=i`, SSPEVD failed to converge;
 *                           i off-diagonal elements of an intermediate
 *                           tridiagonal form did not converge to zero;
 *                         - `>n`: if `info=n+i`, for `1<=i<=n`, then the leading
 *                           principal minor of order i of B is not positive.
 *                           The factorization of B could not be completed and
 *                           no eigenvalues or eigenvectors were computed.
 */
void sspgvd(
    const INT itype,
    const char* jobz,
    const char* uplo,
    const INT n,
    f32* restrict AP,
    f32* restrict BP,
    f32* restrict W,
    f32* restrict Z,
    const INT ldz,
    f32* restrict work,
    const INT lwork,
    INT* restrict iwork,
    const INT liwork,
    INT* info)
{
    INT wantz, upper, lquery;
    INT j, liwmin, lwmin, neig;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    lquery = (lwork == -1 || liwork == -1);

    *info = 0;
    if (itype < 1 || itype > 3) {
        *info = -1;
    } else if (!wantz && !(jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -2;
    } else if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (ldz < 1 || (wantz && ldz < n)) {
        *info = -9;
    }

    if (*info == 0) {
        if (n <= 1) {
            liwmin = 1;
            lwmin = 1;
        } else {
            if (wantz) {
                liwmin = 3 + 5 * n;
                lwmin = 1 + 6 * n + 2 * n * n;
            } else {
                liwmin = 1;
                lwmin = 2 * n;
            }
        }
        work[0] = sroundup_lwork(lwmin);
        iwork[0] = liwmin;
        if (lwork < lwmin && !lquery) {
            *info = -11;
        } else if (liwork < liwmin && !lquery) {
            *info = -13;
        }
    }

    if (*info != 0) {
        xerbla("SSPGVD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0) {
        return;
    }

    spptrf(uplo, n, BP, info);
    if (*info != 0) {
        *info = n + *info;
        return;
    }

    sspgst(itype, uplo, n, AP, BP, info);
    sspevd(jobz, uplo, n, AP, W, Z, ldz, work, lwork, iwork, liwork, info);
    lwmin = (lwmin > (INT)work[0]) ? lwmin : (INT)work[0];
    liwmin = (liwmin > iwork[0]) ? liwmin : iwork[0];

    if (wantz) {
        neig = n;
        if (*info > 0) {
            neig = *info - 1;
        }
        if (itype == 1 || itype == 2) {
            if (upper) {
                for (j = 0; j < neig; j++) {
                    cblas_stpsv(CblasColMajor, CblasUpper, CblasNoTrans,
                                CblasNonUnit, n, BP, &Z[j * ldz], 1);
                }
            } else {
                for (j = 0; j < neig; j++) {
                    cblas_stpsv(CblasColMajor, CblasLower, CblasTrans,
                                CblasNonUnit, n, BP, &Z[j * ldz], 1);
                }
            }
        } else if (itype == 3) {
            if (upper) {
                for (j = 0; j < neig; j++) {
                    cblas_stpmv(CblasColMajor, CblasUpper, CblasTrans,
                                CblasNonUnit, n, BP, &Z[j * ldz], 1);
                }
            } else {
                for (j = 0; j < neig; j++) {
                    cblas_stpmv(CblasColMajor, CblasLower, CblasNoTrans,
                                CblasNonUnit, n, BP, &Z[j * ldz], 1);
                }
            }
        }
    }

    work[0] = sroundup_lwork(lwmin);
    iwork[0] = liwmin;
}
