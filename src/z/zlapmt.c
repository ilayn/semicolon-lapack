/**
 * @file zlapmt.c
 * @brief ZLAPMT performs a forward or backward permutation of the columns of a matrix.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * ZLAPMT rearranges the columns of the `m` by `n` matrix X as specified
 * by the permutation `K[0]`, `K[1]`, ..., `K[n-1]` of the integers 0, ..., n-1.
 * If `forwrd` is nonzero, forward permutation:
 * @rst
 * .. code-block:: text
 *
 *     X(*,K[j]) is moved to X(*,j) for j = 0,1,...,n-1.
 * @endrst
 * If `forwrd=0`, backward permutation:
 * @rst
 * .. code-block:: text
 *
 *     X(*,j) is moved to X(*,K[j]) for j = 0,1,...,n-1.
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
 * @param[in,out] K       Array of dimension (`n`).
 *                        On entry, `K` contains the permutation vector. `K` is used as
 *                        internal workspace, but reset to its original value on
 *                        output.
 */
void zlapmt(const INT forwrd, const INT m, const INT n,
            c128* restrict X, const INT ldx,
            INT* restrict K)
{
    INT i, j, in;

    if (n <= 1) return;

    for (i = 0; i < n; i++) {
        K[i] = -K[i] - 1;
    }

    if (forwrd) {
        /* Forward permutation */
        for (i = 0; i < n; i++) {
            if (K[i] >= 0) {
                continue;
            }

            j = i;
            K[j] = -K[j] - 1;
            in = K[j];

            while (K[in] < 0) {
                cblas_zswap(m, &X[j * ldx], 1, &X[in * ldx], 1);

                K[in] = -K[in] - 1;
                j = in;
                in = K[in];
            }
        }
    } else {
        /* Backward permutation */
        for (i = 0; i < n; i++) {
            if (K[i] >= 0) {
                continue;
            }

            K[i] = -K[i] - 1;
            j = K[i];

            while (j != i) {
                cblas_zswap(m, &X[i * ldx], 1, &X[j * ldx], 1);

                K[j] = -K[j] - 1;
                j = K[j];
            }
        }
    }
}
