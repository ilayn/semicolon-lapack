/**
 * @file zlapmr.c
 * @brief ZLAPMR rearranges rows of a matrix as specified by a permutation vector.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>

/**
 * ZLAPMR rearranges the rows of the `m` by `n` matrix X as specified
 * by the permutation `K[0]`, `K[1]`, ..., `K[m-1]` of the integers 0, ..., m-1.
 * If `forwrd` is nonzero, forward permutation:
 * @rst
 * .. code-block:: text
 *
 *     X(K[i],*) is moved to X(i,*) for i = 0,1,...,m-1.
 * @endrst
 * If `forwrd=0`, backward permutation:
 * @rst
 * .. code-block:: text
 *
 *     X(i,*) is moved to X(K[i],*) for i = 0,1,...,m-1.
 * @endrst
 *
 * @param[in]     forwrd
 *                        - nonzero: forward permutation;
 *                        - `0`: backward permutation.
 * @param[in]     m       The number of rows of the matrix X. `m>=0`.
 * @param[in]     n       The number of columns of the matrix X. `n>=0`.
 * @param[in,out] X       Array of dimension (`ldx`,`n`).
 *                        On entry, the `m` by `n` matrix X.
 *                        On exit, `X` contains the permuted matrix X.
 * @param[in]     ldx     The leading dimension of the array `X`, `ldx>=max(1,m)`.
 * @param[in,out] K       Array of dimension (`m`).
 *                        On entry, `K` contains the permutation vector. `K` is used as
 *                        internal workspace, but reset to its original value on
 *                        output.
 */
void zlapmr(
    const INT forwrd,
    const INT m,
    const INT n,
    c128* restrict X,
    const INT ldx,
    INT* restrict K)
{
    INT i, in, j, jj;
    c128 temp;

    if (m <= 1)
        return;

    for (i = 0; i < m; i++) {
        K[i] = -(K[i] + 1);
    }

    if (forwrd) {

        for (i = 0; i < m; i++) {

            if (K[i] >= 0)
                continue;

            j = i;
            K[j] = -(K[j] + 1);
            in = K[j];

            while (K[in] < 0) {

                for (jj = 0; jj < n; jj++) {
                    temp = X[j + jj * ldx];
                    X[j + jj * ldx] = X[in + jj * ldx];
                    X[in + jj * ldx] = temp;
                }

                K[in] = -(K[in] + 1);
                j = in;
                in = K[in];
            }

        }

    } else {

        for (i = 0; i < m; i++) {

            if (K[i] >= 0)
                continue;

            K[i] = -(K[i] + 1);
            j = K[i];

            while (j != i) {

                for (jj = 0; jj < n; jj++) {
                    temp = X[i + jj * ldx];
                    X[i + jj * ldx] = X[j + jj * ldx];
                    X[j + jj * ldx] = temp;
                }

                K[j] = -(K[j] + 1);
                j = K[j];
            }

        }

    }
}
