/**
 * @file dlaset.c
 * @brief DLASET initializes the off-diagonal elements and the diagonal
 *        elements of a matrix to given values.
 */

#include "semicolon_lapack_double.h"

/**
 * DLASET initializes an m-by-n matrix A to `beta` on the diagonal and
 * `alpha` on the offdiagonals.
 *
 * @param[in]  uplo   Specifies the part of the matrix A to be set.
 *                    - `'U'`: Upper triangular part is set; the strictly lower
 *                      triangular part of A is not changed.
 *                    - `'L'`: Lower triangular part is set; the strictly upper
 *                      triangular part of A is not changed.
 *                    - Otherwise: All of the matrix A is set.
 * @param[in]  m      The number of rows of the matrix A. `m>=0`.
 * @param[in]  n      The number of columns of the matrix A. `n>=0`.
 * @param[in]  alpha  The constant to which the offdiagonal elements are to be set.
 * @param[in]  beta   The constant to which the diagonal elements are to be set.
 * @param[out] A      Array of dimension `(lda,n)`.
 *                    On exit, the leading m-by-n submatrix of A is set as follows:
 *                    @rst
 *                    .. code-block:: text
 *
 *                        if uplo = 'U', A(i,j) = alpha, 0<=i<=j-1, 0<=j<=n-1,
 *                        if uplo = 'L', A(i,j) = alpha, j+1<=i<=m-1, 0<=j<=n-1,
 *                        otherwise,     A(i,j) = alpha, 0<=i<=m-1, 0<=j<=n-1, i != j,
 *
 *                        and, for all uplo, A(i,i) = beta, 0<=i<=min(m,n)-1.
 *                    @endrst
 * @param[in]  lda    The leading dimension of the array A. `lda>=max(1,m)`.
 */
void dlaset(const char* uplo, const INT m, const INT n,
            const f64 alpha, const f64 beta,
            f64* restrict A, const INT lda)
{
    INT i, j;
    INT minmn = m < n ? m : n;

    if (uplo[0] == 'U' || uplo[0] == 'u') {
        /* Set the strictly upper triangular or trapezoidal part to ALPHA */
        for (j = 1; j < n; j++) {
            INT imax = j < m ? j : m;
            for (i = 0; i < imax; i++) {
                A[i + j * lda] = alpha;
            }
        }
    } else if (uplo[0] == 'L' || uplo[0] == 'l') {
        /* Set the strictly lower triangular or trapezoidal part to ALPHA */
        for (j = 0; j < minmn; j++) {
            for (i = j + 1; i < m; i++) {
                A[i + j * lda] = alpha;
            }
        }
    } else {
        /* Set the leading m-by-n submatrix to ALPHA */
        for (j = 0; j < n; j++) {
            for (i = 0; i < m; i++) {
                A[i + j * lda] = alpha;
            }
        }
    }

    /* Set the first min(m, n) diagonal elements to BETA */
    for (i = 0; i < minmn; i++) {
        A[i + i * lda] = beta;
    }
}
