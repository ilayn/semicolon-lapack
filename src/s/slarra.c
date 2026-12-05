/**
 * @file slarra.c
 * @brief SLARRA computes the splitting points with the specified threshold.
 */

#include <math.h>
#include "semicolon_lapack_single.h"

/**
 * SLARRA computes the splitting points with threshold `spltol`.
 * SLARRA sets any "small" off-diagonal elements to zero.
 *
 * @param[in]     n       The order of the matrix. `n>0`.
 * @param[in]     D       Array of dimension `n`.
 *                        On entry, the `n` diagonal elements of the tridiagonal
 *                        matrix T.
 * @param[in,out] E       Array of dimension `n`.
 *                        On entry, the first (`n-1`) entries contain the subdiagonal
 *                        elements of the tridiagonal matrix T; `E[n-1]` need not be set.
 *                        On exit, the entries `E[isplit[i]]`, `0<=i<nsplit-1`,
 *                        are set to zero, the other entries of `E` are untouched.
 * @param[in,out] E2      Array of dimension `n`.
 *                        On entry, the first (`n-1`) entries contain the SQUARES of the
 *                        subdiagonal elements of the tridiagonal matrix T;
 *                        `E2[n-1]` need not be set.
 *                        On exit, the entries `E2[isplit[i]]`,
 *                        `0<=i<nsplit-1`, have been set to zero.
 * @param[in]     spltol  The threshold for splitting. Two criteria can be used:
 *                        - `spltol<0`: criterion based on absolute off-diagonal value
 *                        - `spltol>0`: criterion that preserves relative accuracy
 * @param[in]     tnrm    The norm of the matrix.
 * @param[out]    nsplit  The number of blocks T splits into. `1<=nsplit<=n`.
 * @param[out]    isplit  Array of dimension `n`.
 *                        The splitting points, at which T breaks up into blocks.
 *                        The first block consists of rows/columns 0 to `isplit[0]`,
 *                        the second of rows/columns `isplit[0]+1` through `isplit[1]`,
 *                        etc., and the `nsplit`-th consists of rows/columns
 *                        `isplit[nsplit-2]+1` through `isplit[nsplit-1]=n-1`.
 * @param[out]    info
 *                        - `info=0`: successful exit
 */
void slarra(const INT n, const f32* restrict D,
            f32* restrict E, f32* restrict E2,
            const f32 spltol, const f32 tnrm,
            INT* nsplit, INT* restrict isplit, INT* info)
{
    INT i;
    f32 eabs, tmp1;

    *info = 0;
    *nsplit = 1;

    /* Quick return if possible */
    if (n <= 0) {
        return;
    }

    /* Compute splitting points */
    if (spltol < 0.0f) {
        /* Criterion based on absolute off-diagonal value */
        tmp1 = fabsf(spltol) * tnrm;
        for (i = 0; i < n - 1; i++) {
            eabs = fabsf(E[i]);
            if (eabs <= tmp1) {
                E[i] = 0.0f;
                E2[i] = 0.0f;
                isplit[*nsplit - 1] = i;
                *nsplit = *nsplit + 1;
            }
        }
    } else {
        /* Criterion that guarantees relative accuracy */
        for (i = 0; i < n - 1; i++) {
            eabs = fabsf(E[i]);
            if (eabs <= spltol * sqrtf(fabsf(D[i])) * sqrtf(fabsf(D[i + 1]))) {
                E[i] = 0.0f;
                E2[i] = 0.0f;
                isplit[*nsplit - 1] = i;
                *nsplit = *nsplit + 1;
            }
        }
    }
    isplit[*nsplit - 1] = n - 1;
}
