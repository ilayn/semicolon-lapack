/**
 * @file clascl2.c
 * @brief CLASCL2 performs diagonal scaling on a matrix.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>

/**
 * CLASCL2 performs a diagonal scaling on a matrix:
 * @rst
 * .. code-block:: text
 *
 *     x <-- D * x
 * @endrst
 * where the real diagonal matrix D is stored as a vector.
 *
 * Eventually to be replaced by BLAS_cge_diag_scale in the new BLAS
 * standard.
 *
 * @param[in]     m      The number of rows of D and X. `m>=0`.
 * @param[in]     n      The number of columns of X. `n>=0`.
 * @param[in]     D      Array of dimension (`m`).
 *                       Diagonal matrix D, stored as a vector of length m.
 * @param[in,out] X      Array of dimension (`ldx`, `n`).
 *                       On entry, the matrix X to be scaled by D.
 *                       On exit, the scaled matrix.
 * @param[in]     ldx    The leading dimension of the matrix X. `ldx>=m`.
 */
void clascl2(
    const INT m,
    const INT n,
    const f32* restrict D,
    c64* restrict X,
    const INT ldx)
{
    INT i, j;

    for (j = 0; j < n; j++) {
        for (i = 0; i < m; i++) {
            X[i + j * ldx] = X[i + j * ldx] * D[i];
        }
    }
}
