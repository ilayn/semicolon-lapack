/**
 * @file dlat2s.c
 * @brief DLAT2S converts a double-precision triangular matrix to a
 *        single-precision triangular matrix.
 */

#include <math.h>
#include <float.h>
#include "semicolon_lapack_double.h"

/**
 * DLAT2S converts a DOUBLE PRECISION triangular matrix, A, to a SINGLE
 * PRECISION triangular matrix, SA.
 *
 * RMAX is the overflow for the SINGLE PRECISION arithmetic.
 * DLAT2S checks that all the entries of A are between -RMAX and
 * RMAX. If not the conversion is aborted and a flag is raised.
 *
 * This is an auxiliary routine so there is no argument checking.
 *
 * @param[in]     uplo
 *                      - `'U'`: A is upper triangular;
 *                      - `'L'`: A is lower triangular.
 * @param[in]     n     The number of rows and columns of the matrix A. `n>=0`.
 * @param[in]     A     Array of dimension `(lda,n)`.
 *                      On entry, the n-by-n triangular coefficient matrix A.
 * @param[in]     lda   The leading dimension of the array A. `lda>=max(1,n)`.
 * @param[out]    SA    Array of dimension `(ldsa,n)`.
 *                      Only the `uplo` part of SA is referenced. On exit, if `info=0`,
 *                      the n-by-n coefficient matrix SA; if `info>0`, the content of
 *                      the `uplo` part of SA is unspecified.
 * @param[in]     ldsa  The leading dimension of the array SA. `ldsa>=max(1,n)`.
 * @param[out]    info
 *                      - `info=0`: successful exit.
 *                      - `info=1`: an entry of the matrix A is greater than the SINGLE
 *                        PRECISION overflow threshold, in this case, the content
 *                        of the `uplo` part of SA in exit is unspecified.
 */
void dlat2s(
    const char* uplo,
    const INT n,
    const f64* restrict A,
    const INT lda,
    float* restrict SA,
    const INT ldsa,
    INT* info)
{
    const f64 rmax = (f64)FLT_MAX;
    INT upper = (uplo[0] == 'U' || uplo[0] == 'u');

    *info = 0;

    if (upper) {
        for (INT j = 0; j < n; j++) {
            for (INT i = 0; i <= j; i++) {
                f64 val = A[i + j * lda];
                if (val < -rmax || val > rmax) {
                    *info = 1;
                    return;
                }
                SA[i + j * ldsa] = (float)val;
            }
        }
    } else {
        for (INT j = 0; j < n; j++) {
            for (INT i = j; i < n; i++) {
                f64 val = A[i + j * lda];
                if (val < -rmax || val > rmax) {
                    *info = 1;
                    return;
                }
                SA[i + j * ldsa] = (float)val;
            }
        }
    }
}
