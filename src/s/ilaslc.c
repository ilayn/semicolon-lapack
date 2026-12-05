/**
 * @file ilaslc.c
 * @brief ILASLC scans a matrix for its last non-zero column.
 */

#include "semicolon_lapack_single.h"

/**
 * ILASLC scans A for its last non-zero column.
 *
 * @param[in]     m      The number of rows of the matrix A.
 * @param[in]     n      The number of columns of the matrix A.
 * @param[in]     A      Array of dimension (`lda`, `n`).
 *                       The m by n matrix A.
 * @param[in]     lda    The leading dimension of the array A. `lda>=max(1,m)`.
 *
 * @return One plus the index of the last non-zero column of A, that is,
 *         the number of leading columns up to and including it; 0 if `n=0`
 *         or A is all zero.
 */
INT ilaslc(
    const INT m,
    const INT n,
    const f32* restrict A,
    const INT lda)
{
    const f32 zero = 0.0f;
    INT i, j;

    if (n == 0) {
        return 0;
    } else if (A[0 + (n - 1) * lda] != zero || A[(m - 1) + (n - 1) * lda] != zero) {
        return n;
    } else {
        for (j = n - 1; j >= 0; j--) {
            for (i = 0; i < m; i++) {
                if (A[i + j * lda] != zero) {
                    return j + 1;
                }
            }
        }
        return 0;
    }
}
