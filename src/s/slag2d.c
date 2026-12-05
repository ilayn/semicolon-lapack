/**
 * @file slag2d.c
 * @brief SLAG2D converts a single precision matrix to a double precision matrix.
 */

#include "semicolon_lapack_single.h"

/**
 * SLAG2D converts a SINGLE PRECISION matrix, SA, to a DOUBLE
 * PRECISION matrix, A.
 *
 * Note that while it is possible to overflow while converting
 * from double to single, it is not possible to overflow when
 * converting from single to double.
 *
 * This is an auxiliary routine so there is no argument checking.
 *
 * @param[in]     m     The number of lines of the matrix A. `m>=0`.
 * @param[in]     n     The number of columns of the matrix A. `n>=0`.
 * @param[in]     SA    Array of dimension `(ldsa,n)`.
 *                      On entry, the m-by-n coefficient matrix SA.
 * @param[in]     ldsa  The leading dimension of the array SA. `ldsa>=max(1,m)`.
 * @param[out]    A     Array of dimension `(lda,n)`.
 *                      On exit, the m-by-n coefficient matrix A.
 * @param[in]     lda   The leading dimension of the array A. `lda>=max(1,m)`.
 * @param[out]    info
 *                      - `info=0`: successful exit
 */
void slag2d(
    const INT m,
    const INT n,
    const f32* restrict SA,
    const INT ldsa,
    double* restrict A,
    const INT lda,
    INT* info)
{
    *info = 0;

    for (INT j = 0; j < n; j++) {
        for (INT i = 0; i < m; i++) {
            A[i + j * lda] = (double)SA[i + j * ldsa];
        }
    }
}
