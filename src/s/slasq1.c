/**
 * @file slasq1.c
 * @brief SLASQ1 computes the singular values of a real square bidiagonal matrix.
 *        Used by SBDSQR.
 */

#include "semicolon_lapack_single.h"
#include "semicolon_cblas.h"
#include <math.h>

/**
 * SLASQ1 computes the singular values of a real `n`-by-`n` bidiagonal
 * matrix with diagonal `D` and off-diagonal `E`. The singular values
 * are computed to high relative accuracy, in the absence of
 * denormalization, underflow and overflow. The algorithm was first
 * presented in
 *
 * "Accurate singular values and differential qd algorithms" by K. V.
 * Fernando and B. N. Parlett, Numer. Math., Vol-67, No. 2, pp. 191-230,
 * 1994,
 *
 * and the present implementation is described in "An implementation of
 * the dqds Algorithm (Positive Case)", LAPACK Working Note.
 *
 * @param[in]     n     The number of rows and columns in the matrix. `n>=0`.
 * @param[in,out] D     Array of dimension (`n`).
 *                      On entry, `D` contains the diagonal elements of the
 *                      bidiagonal matrix whose SVD is desired. On normal exit,
 *                      `D` contains the singular values in decreasing order.
 * @param[in,out] E     Array of dimension (`n`).
 *                      On entry, elements `E[0:n-2]` contain the off-diagonal elements
 *                      of the bidiagonal matrix whose SVD is desired.
 *                      On exit, `E` is overwritten.
 * @param[out]    work  Workspace array of dimension (`4*n`).
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                      - `info>0`: the algorithm failed
 *                        - `info=1`: a split was marked by a positive value in `E`, or
 *                          the input contains a NaN
 *                        - `info=2`: current block of Z not diagonalized after `100*n`
 *                          iterations (in inner while loop)  On exit `D` and `E`
 *                          represent a matrix with the same singular values
 *                          which the calling subroutine could use to finish the
 *                          computation, or even feed back into SLASQ1
 *                        - `info=3`: termination criterion of outer while loop not met
 *                          (program created more than `n` unreduced blocks)
 */
void slasq1(const INT n, f32* restrict D, f32* restrict E,
            f32* restrict work, INT* info)
{
    INT i, iinfo;
    f32 eps, scale, safmin, sigmn, sigmx;

    *info = 0;
    if (n < 0) {
        *info = -1;
        xerbla("SLASQ1", 1);
        return;
    } else if (n == 0) {
        return;
    } else if (n == 1) {
        D[0] = fabsf(D[0]);
        return;
    } else if (n == 2) {
        slas2(D[0], E[0], D[1], &sigmn, &sigmx);
        D[0] = sigmx;
        D[1] = sigmn;
        return;
    }

    /* Estimate the largest singular value */
    sigmx = 0.0f;
    for (i = 0; i < n - 1; i++) {
        D[i] = fabsf(D[i]);
        sigmx = (sigmx > fabsf(E[i])) ? sigmx : fabsf(E[i]);
    }
    D[n - 1] = fabsf(D[n - 1]);

    /* Early return if SIGMX is zero (matrix is already diagonal) */
    if (sigmx == 0.0f) {
        slasrt("D", n, D, &iinfo);
        return;
    }

    for (i = 0; i < n; i++) {
        sigmx = (sigmx > D[i]) ? sigmx : D[i];
    }

    /*
     * A NaN in D or E can make SIGMX a NaN, which SLASCL would reject
     * by stopping in XERBLA; report it through INFO instead.
     */
    if (sisnan(sigmx)) {
        *info = 1;
        return;
    }

    /*
     * Copy D and E into WORK (in the Z format) and scale (squaring the
     * input data makes scaling by a power of the radix pointless).
     */
    eps = slamch("P");
    safmin = slamch("S");
    scale = sqrtf(eps / safmin);

    cblas_scopy(n, D, 1, &work[0], 2);
    cblas_scopy(n - 1, E, 1, &work[1], 2);

    slascl("G", 0, 0, sigmx, scale, 2 * n - 1, 1, work, 2 * n - 1, &iinfo);

    /* Compute the q's and e's */
    for (i = 0; i < 2 * n - 1; i++) {
        work[i] = work[i] * work[i];
    }
    work[2 * n - 1] = 0.0f;

    slasq2(n, work, info);

    if (*info == 0) {
        for (i = 0; i < n; i++) {
            D[i] = sqrtf(work[i]);
        }
        slascl("G", 0, 0, scale, sigmx, n, 1, D, n, &iinfo);
    } else if (*info == 2) {
        /*
         * Maximum number of iterations exceeded. Move data from WORK
         * into D and E so the calling subroutine can try to finish
         */
        for (i = 0; i < n; i++) {
            D[i] = sqrtf(work[2 * i]);
            E[i] = sqrtf(work[2 * i + 1]);
        }
        slascl("G", 0, 0, scale, sigmx, n, 1, D, n, &iinfo);
        slascl("G", 0, 0, scale, sigmx, n, 1, E, n, &iinfo);
    }
}
