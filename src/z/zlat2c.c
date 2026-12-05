/**
 * @file zlat2c.c
 * @brief ZLAT2C converts a double complex triangular matrix to a complex
 *        triangular matrix.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>
#include <float.h>

/**
 * ZLAT2C converts a COMPLEX*16 triangular matrix, A, to a COMPLEX
 * triangular matrix, SA.
 *
 * RMAX is the overflow for the SINGLE PRECISION arithmetic.
 * ZLAT2C checks that all the entries of A are between -RMAX and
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
void zlat2c(
    const char* uplo,
    const INT n,
    const c128* restrict A,
    const INT lda,
    c64* restrict SA,
    const INT ldsa,
    INT* info)
{
    INT i, j;
    const f64 rmax = (f64)FLT_MAX;
    INT upper;

    *info = 0;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');

    if (upper) {
        for (j = 0; j < n; j++) {
            for (i = 0; i <= j; i++) {
                f64 re = creal(A[i + j * lda]);
                f64 im = cimag(A[i + j * lda]);
                if ((re < -rmax) || (re > rmax) ||
                    (im < -rmax) || (im > rmax)) {
                    *info = 1;
                    return;
                }
                SA[i + j * ldsa] = CMPLXF((float)re, (float)im);
            }
        }
    } else {
        for (j = 0; j < n; j++) {
            for (i = j; i < n; i++) {
                f64 re = creal(A[i + j * lda]);
                f64 im = cimag(A[i + j * lda]);
                if ((re < -rmax) || (re > rmax) ||
                    (im < -rmax) || (im > rmax)) {
                    *info = 1;
                    return;
                }
                SA[i + j * ldsa] = CMPLXF((float)re, (float)im);
            }
        }
    }
}
