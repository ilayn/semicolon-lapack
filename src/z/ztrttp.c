/**
 * @file ztrttp.c
 * @brief ZTRTTP copies a triangular matrix from the standard full format
 *        (TR) to the standard packed format (TP).
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>

/**
 * ZTRTTP copies a triangular matrix A from full format (TR) to standard
 * packed format (TP).
 *
 * @param[in]     uplo
 *                       - `'U'`: A is upper triangular;
 *                       - `'L'`: A is lower triangular.
 * @param[in]     n      The order of the matrices AP and A. `n>=0`.
 * @param[in]     A      Array of dimension `(lda,n)`.
 *                       On entry, the triangular matrix A. If `uplo='U'`, the leading
 *                       n-by-n upper triangular part of A contains the upper
 *                       triangular part of the matrix A, and the strictly lower
 *                       triangular part of A is not referenced. If `uplo='L'`, the
 *                       leading n-by-n lower triangular part of A contains the lower
 *                       triangular part of the matrix A, and the strictly upper
 *                       triangular part of A is not referenced.
 * @param[in]     lda    The leading dimension of the array A. `lda>=max(1,n)`.
 * @param[out]    AP     Array of dimension `n*(n+1)/2`.
 *                       On exit, the upper or lower triangular matrix A, packed
 *                       columnwise in a linear array. The j-th column of A is stored
 *                       in the array AP as follows:
 *                       if `uplo='U'`, `AP[i + j*(j+1)/2] = A(i,j)` for `0<=i<=j`;
 *                       if `uplo='L'`, `AP[i + j*(2*n-j-1)/2] = A(i,j)` for
 *                       `j<=i<=n-1`.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal
 *                         value
 */
void ztrttp(
    const char* uplo,
    const INT n,
    const c128* restrict A,
    const INT lda,
    c128* restrict AP,
    INT* info)
{
    INT lower;
    INT i, j, k;

    *info = 0;
    lower = (uplo[0] == 'L' || uplo[0] == 'l');
    if (!lower && !(uplo[0] == 'U' || uplo[0] == 'u')) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -4;
    }
    if (*info != 0) {
        xerbla("ZTRTTP", -(*info));
        return;
    }

    if (lower) {
        k = 0;
        for (j = 0; j < n; j++) {
            for (i = j; i < n; i++) {
                AP[k] = A[i + j * lda];
                k++;
            }
        }
    } else {
        k = 0;
        for (j = 0; j < n; j++) {
            for (i = 0; i <= j; i++) {
                AP[k] = A[i + j * lda];
                k++;
            }
        }
    }
}
