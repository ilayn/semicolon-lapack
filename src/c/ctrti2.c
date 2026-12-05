/**
 * @file ctrti2.c
 * @brief CTRTI2 computes the inverse of a triangular matrix (unblocked algorithm).
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CTRTI2 computes the inverse of a complex upper or lower triangular
 * matrix.
 *
 * This is the Level 2 BLAS version of the algorithm.
 *
 * @param[in]     uplo   Specifies whether the matrix A is upper or lower triangular.
 *                       - `'U'`: Upper triangular
 *                       - `'L'`: Lower triangular
 * @param[in]     diag   Specifies whether or not the matrix A is unit triangular.
 *                       - `'N'`: Non-unit triangular
 *                       - `'U'`: Unit triangular
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in,out] A      Array of dimension `(lda,n)`.
 *                       On entry, the triangular matrix A. If `uplo='U'`, the
 *                       leading n by n upper triangular part of the array A contains
 *                       the upper triangular matrix, and the strictly lower
 *                       triangular part of A is not referenced. If `uplo='L'`, the
 *                       leading n by n lower triangular part of the array A contains
 *                       the lower triangular matrix, and the strictly upper
 *                       triangular part of A is not referenced. If `diag='U'`, the
 *                       diagonal elements of A are also not referenced and are
 *                       assumed to be 1.
 *                       On exit, the (triangular) inverse of the original matrix, in
 *                       the same storage format.
 * @param[in]     lda    The leading dimension of the array A. `lda>=max(1,n)`.
 * @param[out]    info
 *                         - `info=0`: successful exit
 *                         - `info<0`: if `info=-k`, the k-th argument had an illegal
 *                           value
 */
void ctrti2(
    const char* uplo,
    const char* diag,
    const INT n,
    c64* restrict A,
    const INT lda,
    INT* info)
{
    const c64 ONE = CMPLXF(1.0f, 0.0f);

    INT upper, nounit;
    INT j;
    c64 ajj;

    // Test the input parameters
    *info = 0;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    nounit = (diag[0] == 'N' || diag[0] == 'n');

    if (!upper && uplo[0] != 'L' && uplo[0] != 'l') {
        *info = -1;
    } else if (!nounit && diag[0] != 'U' && diag[0] != 'u') {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (lda < (n > 1 ? n : 1)) {
        *info = -5;
    }

    if (*info != 0) {
        xerbla("CTRTI2", -(*info));
        return;
    }

    if (upper) {
        // Compute inverse of upper triangular matrix
        for (j = 0; j < n; j++) {
            if (nounit) {
                A[j + j * lda] = ONE / A[j + j * lda];
                ajj = -A[j + j * lda];
            } else {
                ajj = -ONE;
            }

            // Compute elements 0:j-1 of j-th column
            cblas_ctrmv(CblasColMajor, CblasUpper, CblasNoTrans,
                        nounit ? CblasNonUnit : CblasUnit,
                        j, A, lda, &A[j * lda], 1);
            cblas_cscal(j, &ajj, &A[j * lda], 1);
        }
    } else {
        // Compute inverse of lower triangular matrix
        for (j = n - 1; j >= 0; j--) {
            if (nounit) {
                A[j + j * lda] = ONE / A[j + j * lda];
                ajj = -A[j + j * lda];
            } else {
                ajj = -ONE;
            }

            if (j < n - 1) {
                // Compute elements j+1:n-1 of j-th column
                cblas_ctrmv(CblasColMajor, CblasLower, CblasNoTrans,
                            nounit ? CblasNonUnit : CblasUnit,
                            n - j - 1, &A[(j + 1) + (j + 1) * lda], lda,
                            &A[(j + 1) + j * lda], 1);
                cblas_cscal(n - j - 1, &ajj, &A[(j + 1) + j * lda], 1);
            }
        }
    }
}
