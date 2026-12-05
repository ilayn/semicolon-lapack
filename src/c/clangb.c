/**
 * @file clangb.c
 * @brief CLANGB returns the value of the 1-norm, Frobenius norm, infinity-norm,
 *        or the largest absolute value of any element of a general band matrix.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_lapack_complex_single.h"

/**
 * CLANGB returns the value of the one norm, or the Frobenius norm, or the
 * infinity norm, or the element of largest absolute value of an n by n band
 * matrix A, with kl sub-diagonals and ku super-diagonals.
 *
 * @param[in]     norm Specifies the value to be returned in CLANGB:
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
 * @param[in]     n    The order of the matrix A. `n>=0`. When `n=0`, CLANGB is
 *                     set to zero.
 * @param[in]     kl   The number of sub-diagonals of the matrix A. `kl>=0`.
 * @param[in]     ku   The number of super-diagonals of the matrix A. `ku>=0`.
 * @param[in]     AB   Array of dimension (`ldab`, `n`). The band matrix A,
 *                     stored in rows 0 to `kl+ku`. The j-th column of A is
 *                     stored in the j-th column of the array AB as follows:
 *                     `AB[ku+i-j + j*ldab] = A(i,j)` for
 *                     `max(0,j-ku)<=i<=min(n-1,j+kl)`.
 * @param[in]     ldab The leading dimension of the array AB. `ldab>=kl+ku+1`.
 * @param[out]    work Array of dimension (`max(1,lwork)`), where `lwork>=n`
 *                     when `norm='I'`; otherwise, `work` is not referenced.
 *
 * @return The value specified by `norm`.
 */
f32 clangb(
    const char* norm,
    const INT n,
    const INT kl,
    const INT ku,
    const c64* restrict AB,
    const INT ldab,
    f32* restrict work)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT i, j, k, l;
    f32 scale, sum, value, temp;

    if (n == 0) {
        return ZERO;
    }

    if (norm[0] == 'M' || norm[0] == 'm') {
        /* Find max(abs(A(i,j))) */
        value = ZERO;
        for (j = 0; j < n; j++) {
            INT i_start = (ku - j > 0) ? ku - j : 0;
            INT i_end = (n - 1 + ku - j < kl + ku) ? n - 1 + ku - j : kl + ku;
            for (i = i_start; i <= i_end; i++) {
                temp = cabsf(AB[i + j * ldab]);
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
            INT i_start = (ku - j > 0) ? ku - j : 0;
            INT i_end = (n - 1 + ku - j < kl + ku) ? n - 1 + ku - j : kl + ku;
            for (i = i_start; i <= i_end; i++) {
                sum += cabsf(AB[i + j * ldab]);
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
            k = ku - j;
            INT row_start = (j - ku > 0) ? j - ku : 0;
            INT row_end = (j + kl < n - 1) ? j + kl : n - 1;
            for (i = row_start; i <= row_end; i++) {
                work[i] += cabsf(AB[k + i + j * ldab]);
            }
        }
        value = ZERO;
        for (i = 0; i < n; i++) {
            temp = work[i];
            if (value < temp || isnan(temp)) {
                value = temp;
            }
        }
    } else if (norm[0] == 'F' || norm[0] == 'f' || norm[0] == 'E' || norm[0] == 'e') {
        /* Find normF(A) */
        scale = ZERO;
        sum = ONE;
        for (j = 0; j < n; j++) {
            l = (j - ku > 0) ? j - ku : 0;
            k = ku - j + l;
            INT count = ((j + kl < n - 1) ? j + kl : n - 1) - l + 1;
            classq(count, &AB[k + j * ldab], 1, &scale, &sum);
        }
        value = scale * sqrtf(sum);
    } else {
        value = ZERO;
    }

    return value;
}
