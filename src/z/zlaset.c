/**
 * @file zlaset.c
 * @brief ZLASET initializes the off-diagonal elements and the diagonal
 *        elements of a matrix to given values.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>

/**
 * ZLASET initializes a 2-D array A to `beta` on the diagonal and
 * `alpha` on the offdiagonals.
 *
 * @param[in]  uplo   Specifies the part of the matrix A to be set.
 *                    - `'U'`: Upper triangular part is set. The lower triangle
 *                      is unchanged.
 *                    - `'L'`: Lower triangular part is set. The upper triangle
 *                      is unchanged.
 *                    - Otherwise: All of the matrix A is set.
 * @param[in]  m      On entry, `m` specifies the number of rows of A.
 * @param[in]  n      On entry, `n` specifies the number of columns of A.
 * @param[in]  alpha  All the offdiagonal array elements are set to `alpha`.
 * @param[in]  beta   All the diagonal array elements are set to `beta`.
 * @param[out] A      Array of dimension `(lda,n)`.
 *                    On entry, the m by n matrix A.
 *                    On exit,
 *                    @rst
 *                    .. code-block:: text
 *
 *                        A(i,j) = alpha, 0 <= i <= m-1, 0 <= j <= n-1, i != j;
 *                        A(i,i) = beta , 0 <= i <= min(m,n)-1
 *                    @endrst
 * @param[in]  lda    The leading dimension of the array A. `lda>=max(1,m)`.
 */
void zlaset(const char* uplo, const INT m, const INT n,
            const c128 alpha, const c128 beta,
            c128* restrict A, const INT lda)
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
