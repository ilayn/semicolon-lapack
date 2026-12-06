/**
 * @file clanhb.c
 * @brief CLANHB returns the value of the 1-norm, or the Frobenius norm, or the
 *        infinity norm, or the element of largest absolute value of a Hermitian
 *        band matrix.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_lapack_complex_single.h"

/**
 * CLANHB returns the value of the one norm, or the Frobenius norm, or the
 * infinity norm, or the element of largest absolute value of an n by n
 * Hermitian band matrix A, with k super-diagonals.
 *
 * @param[in]     norm Specifies the value to be returned in CLANHB:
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
 * @param[in]     uplo Specifies whether the upper or lower triangular part of
 *                     the band matrix A is supplied.
 *                     - `'U'`: Upper triangular
 *                     - `'L'`: Lower triangular
 * @param[in]     n    The order of the matrix A. `n>=0`. When `n=0`, CLANHB is
 *                     set to zero.
 * @param[in]     k    The number of super-diagonals or sub-diagonals of the
 *                     band matrix A. `k>=0`.
 * @param[in]     AB   Array of dimension (`ldab`, `n`). The upper or lower
 *                     triangle of the Hermitian band matrix A, stored in the
 *                     first `k+1` rows of AB. The j-th column of A is stored in
 *                     the j-th column of the array AB as follows: if
 *                     `uplo='U'`, `AB[k+i-j + j*ldab] = A(i,j)` for
 *                     `max(0,j-k)<=i<=j`; if `uplo='L'`,
 *                     `AB[i-j + j*ldab] = A(i,j)` for `j<=i<=min(n-1,j+k)`.
 *                     Note that the imaginary parts of the diagonal elements
 *                     need not be set and are assumed to be zero.
 * @param[in]     ldab The leading dimension of the array AB. `ldab>=k+1`.
 * @param[out]    work Array of dimension (`max(1,lwork)`), where `lwork>=n`
 *                     when `norm='I'` or `'1'` or `'O'`; otherwise, `work` is
 *                     not referenced.
 *
 * @return The value specified by `norm`.
 */
f32 clanhb(
    const char* norm,
    const char* uplo,
    const INT n,
    const INT k,
    const c64* restrict AB,
    const INT ldab,
    f32* restrict work)
{
    const f32 ONE = 1.0f;
    const f32 ZERO = 0.0f;

    INT i, j, l;
    f32 absa, scale, sum, value;

    if (n == 0) {
        value = ZERO;
    } else if (norm[0] == 'M' || norm[0] == 'm') {

        /* Find max(abs(A(i,j))). */

        value = ZERO;
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            for (j = 0; j < n; j++) {
                INT istart = (k + 1 - j - 1 > 0) ? k + 1 - j - 1 : 0;
                for (i = istart; i < k; i++) {
                    sum = cabsf(AB[i + j * ldab]);
                    if (value < sum || sisnan(sum)) value = sum;
                }
                sum = fabsf(crealf(AB[k + j * ldab]));
                if (value < sum || sisnan(sum)) value = sum;
            }
        } else {
            for (j = 0; j < n; j++) {
                sum = fabsf(crealf(AB[j * ldab]));
                if (value < sum || sisnan(sum)) value = sum;
                INT iend = (n - j < k + 1) ? n - j : k + 1;
                for (i = 1; i < iend; i++) {
                    sum = cabsf(AB[i + j * ldab]);
                    if (value < sum || sisnan(sum)) value = sum;
                }
            }
        }
    } else if (norm[0] == 'I' || norm[0] == 'i' ||
               norm[0] == 'O' || norm[0] == 'o' || norm[0] == '1') {

        /* Find normI(A) ( = norm1(A), since A is hermitian). */

        value = ZERO;
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            for (j = 0; j < n; j++) {
                sum = ZERO;
                l = k - j;
                INT istart = (j - k > 0) ? j - k : 0;
                for (i = istart; i < j; i++) {
                    absa = cabsf(AB[l + i + j * ldab]);
                    sum = sum + absa;
                    work[i] = work[i] + absa;
                }
                work[j] = sum + fabsf(crealf(AB[k + j * ldab]));
            }
            for (i = 0; i < n; i++) {
                sum = work[i];
                if (value < sum || sisnan(sum)) value = sum;
            }
        } else {
            for (i = 0; i < n; i++) {
                work[i] = ZERO;
            }
            for (j = 0; j < n; j++) {
                sum = work[j] + fabsf(crealf(AB[j * ldab]));
                l = -j;
                INT iend = (n < j + k + 1) ? n : j + k + 1;
                for (i = j + 1; i < iend; i++) {
                    absa = cabsf(AB[l + i + j * ldab]);
                    sum = sum + absa;
                    work[i] = work[i] + absa;
                }
                if (value < sum || sisnan(sum)) value = sum;
            }
        }
    } else if (norm[0] == 'F' || norm[0] == 'f' ||
               norm[0] == 'E' || norm[0] == 'e') {

        /* Find normF(A). */

        scale = ZERO;
        sum = ONE;
        if (k > 0) {
            if (uplo[0] == 'U' || uplo[0] == 'u') {
                for (j = 1; j < n; j++) {
                    INT len = (j < k) ? j : k;
                    INT start = (k + 1 - j - 1 > 0) ? k + 1 - j - 1 : 0;
                    classq(len, &AB[start + j * ldab], 1, &scale, &sum);
                }
                l = k;
            } else {
                for (j = 0; j < n - 1; j++) {
                    INT len = (n - j - 1 < k) ? n - j - 1 : k;
                    classq(len, &AB[1 + j * ldab], 1, &scale, &sum);
                }
                l = 0;
            }
            sum = 2 * sum;
        } else {
            l = 0;
        }
        for (j = 0; j < n; j++) {
            if (crealf(AB[l + j * ldab]) != ZERO) {
                absa = fabsf(crealf(AB[l + j * ldab]));
                if (scale < absa) {
                    sum = ONE + sum * ((scale / absa) * (scale / absa));
                    scale = absa;
                } else {
                    sum = sum + (absa / scale) * (absa / scale);
                }
            }
        }
        value = scale * sqrtf(sum);
    } else {
        value = ZERO;
    }

    return value;
}
