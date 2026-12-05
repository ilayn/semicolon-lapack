/**
 * @file clanhs.c
 * @brief CLANHS returns the value of the 1-norm, Frobenius norm, infinity-norm,
 *        or the largest absolute value of any element of an upper Hessenberg
 *        matrix.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_lapack_complex_single.h"

/**
 * CLANHS returns the value of the one norm, or the Frobenius norm, or the
 * infinity norm, or the element of largest absolute value of a Hessenberg
 * matrix A.
 *
 * @param[in]     norm Specifies the value to be returned in CLANHS:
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
 * @param[in]     n    The order of the matrix A. `n>=0`. When `n=0`, CLANHS is
 *                     set to zero.
 * @param[in]     A    Array of dimension (`lda`, `n`). The n by n upper
 *                     Hessenberg matrix A; the part of A below the first
 *                     sub-diagonal is not referenced.
 * @param[in]     lda  The leading dimension of the array A. `lda>=max(n,1)`.
 * @param[out]    work Array of dimension (`max(1,lwork)`), where `lwork>=n`
 *                     when `norm='I'`; otherwise, `work` is not referenced.
 *
 * @return The value specified by `norm`.
 */
f32 clanhs(
    const char* norm,
    const INT n,
    const c64* restrict A,
    const INT lda,
    f32* restrict work)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT i, j;
    f32 scale, sum, value, temp;
    INT jmax;

    if (n == 0) {
        return ZERO;
    }

    if (norm[0] == 'M' || norm[0] == 'm') {
        /* Find max(abs(A(i,j))) */
        value = ZERO;
        for (j = 0; j < n; j++) {
            jmax = (j + 1 < n - 1) ? (j + 1) : (n - 1);
            for (i = 0; i <= jmax; i++) {
                temp = cabsf(A[i + j * lda]);
                if (value < temp || isnan(temp)) {
                    value = temp;
                }
            }
        }
    } else if (norm[0] == 'O' || norm[0] == 'o' || norm[0] == '1') {
        /* Find norm1(A) */
        value = ZERO;
        for (j = 0; j < n; j++) {
            sum = ZERO;
            jmax = (j + 1 < n - 1) ? (j + 1) : (n - 1);
            for (i = 0; i <= jmax; i++) {
                sum += cabsf(A[i + j * lda]);
            }
            if (value < sum || isnan(sum)) {
                value = sum;
            }
        }
    } else if (norm[0] == 'I' || norm[0] == 'i') {
        /* Find normI(A) */
        for (i = 0; i < n; i++) {
            work[i] = ZERO;
        }
        for (j = 0; j < n; j++) {
            jmax = (j + 1 < n - 1) ? (j + 1) : (n - 1);
            for (i = 0; i <= jmax; i++) {
                work[i] += cabsf(A[i + j * lda]);
            }
        }
        value = ZERO;
        for (i = 0; i < n; i++) {
            temp = work[i];
            if (value < temp || isnan(temp)) {
                value = temp;
            }
        }
    } else if (norm[0] == 'F' || norm[0] == 'f' ||
               norm[0] == 'E' || norm[0] == 'e') {
        /* Find normF(A) */
        scale = ZERO;
        sum = ONE;
        for (j = 0; j < n; j++) {
            jmax = (j + 1 < n - 1) ? (j + 1) : (n - 1);
            classq(jmax + 1, &A[j * lda], 1, &scale, &sum);
        }
        value = scale * sqrtf(sum);
    } else {
        value = ZERO;
    }

    return value;
}
