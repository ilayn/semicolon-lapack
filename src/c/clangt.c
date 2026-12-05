/**
 * @file clangt.c
 * @brief CLANGT returns the value of the 1-norm, Frobenius norm, infinity-norm,
 *        or the largest absolute value of any element of a general tridiagonal
 *        matrix.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_lapack_complex_single.h"

/**
 * CLANGT returns the value of the one norm, or the Frobenius norm, or the
 * infinity norm, or the element of largest absolute value of a complex
 * tridiagonal matrix A.
 *
 * @param[in]     norm Specifies the value to be returned in CLANGT:
 *                     - `'M'` or `'m'`: `max(abs(A(i,j)))`
 *                     - `'1'`, `'O'` or `'o'`: `norm1(A)`
 *                     - `'I'` or `'i'`: `normI(A)`
 *                     - `'F'`, `'f'`, `'E'` or `'e'`: `normF(A)`
 *                     .
 *                     where norm1 denotes the one norm of a matrix (maximum
 *                     column sum), normI denotes the infinity norm of a matrix
 *                     (maximum row sum) and normF denotes the Frobenius norm of
 *                     a matrix (square root of sum of squares). Note that
 *                     `max(abs(A(i,j)))` is not a consistent matrix norm.
 * @param[in]     n    The order of the matrix A. `n>=0`. When `n=0`, CLANGT is
 *                     set to zero.
 * @param[in]     DL   Array of dimension (`n-1`). The (n-1) sub-diagonal
 *                     elements of A.
 * @param[in]     D    Array of dimension (`n`). The diagonal elements of A.
 * @param[in]     DU   Array of dimension (`n-1`). The (n-1) super-diagonal
 *                     elements of A.
 *
 * @return The value specified by `norm`.
 */
f32 clangt(
    const char* norm,
    const INT n,
    const c64* restrict DL,
    const c64* restrict D,
    const c64* restrict DU)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    f32 anorm, scale, sum, temp;
    INT i;

    if (n <= 0) {
        anorm = ZERO;
    } else if (norm[0] == 'M' || norm[0] == 'm') {
        /* Find max(abs(A(i,j))) */
        anorm = cabsf(D[n - 1]);
        for (i = 0; i < n - 1; i++) {
            temp = cabsf(DL[i]);
            if (anorm < temp || isnan(temp)) {
                anorm = temp;
            }
            temp = cabsf(D[i]);
            if (anorm < temp || isnan(temp)) {
                anorm = temp;
            }
            temp = cabsf(DU[i]);
            if (anorm < temp || isnan(temp)) {
                anorm = temp;
            }
        }
    } else if (norm[0] == 'O' || norm[0] == 'o' || norm[0] == '1') {
        /* Find norm1(A) */
        if (n == 1) {
            anorm = cabsf(D[0]);
        } else {
            anorm = cabsf(D[0]) + cabsf(DL[0]);
            temp = cabsf(D[n - 1]) + cabsf(DU[n - 2]);
            if (anorm < temp || isnan(temp)) {
                anorm = temp;
            }
            for (i = 1; i < n - 1; i++) {
                temp = cabsf(D[i]) + cabsf(DL[i]) + cabsf(DU[i - 1]);
                if (anorm < temp || isnan(temp)) {
                    anorm = temp;
                }
            }
        }
    } else if (norm[0] == 'I' || norm[0] == 'i') {
        /* Find normI(A) */
        if (n == 1) {
            anorm = cabsf(D[0]);
        } else {
            anorm = cabsf(D[0]) + cabsf(DU[0]);
            temp = cabsf(D[n - 1]) + cabsf(DL[n - 2]);
            if (anorm < temp || isnan(temp)) {
                anorm = temp;
            }
            for (i = 1; i < n - 1; i++) {
                temp = cabsf(D[i]) + cabsf(DU[i]) + cabsf(DL[i - 1]);
                if (anorm < temp || isnan(temp)) {
                    anorm = temp;
                }
            }
        }
    } else if (norm[0] == 'F' || norm[0] == 'f' || norm[0] == 'E' || norm[0] == 'e') {
        /* Find normF(A) */
        scale = ZERO;
        sum = ONE;
        classq(n, D, 1, &scale, &sum);
        if (n > 1) {
            classq(n - 1, DL, 1, &scale, &sum);
            classq(n - 1, DU, 1, &scale, &sum);
        }
        anorm = scale * sqrtf(sum);
    } else {
        anorm = ZERO;
    }

    return anorm;
}
