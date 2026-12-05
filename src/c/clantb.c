/**
 * @file clantb.c
 * @brief CLANTB returns the value of the 1-norm, or the Frobenius norm, or the
 *        infinity norm, or the element of largest absolute value of a
 *        triangular band matrix.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_lapack_complex_single.h"

/**
 * CLANTB returns the value of the one norm, or the Frobenius norm, or the
 * infinity norm, or the element of largest absolute value of an n by n
 * triangular band matrix A, with ( k + 1 ) diagonals.
 *
 * @param[in]     norm Specifies the value to be returned in CLANTB:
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
 * @param[in]     uplo Specifies whether the matrix A is upper or lower
 *                     triangular.
 *                     - `'U'`: Upper triangular
 *                     - `'L'`: Lower triangular
 * @param[in]     diag Specifies whether or not the matrix A is unit triangular.
 *                     - `'N'`: Non-unit triangular
 *                     - `'U'`: Unit triangular
 * @param[in]     n    The order of the matrix A. `n>=0`. When `n=0`, CLANTB is
 *                     set to zero.
 * @param[in]     k    The number of super-diagonals of the matrix A if
 *                     `uplo='U'`, or the number of sub-diagonals of the matrix
 *                     A if `uplo='L'`. `k>=0`.
 * @param[in]     AB   Array of dimension (`ldab`, `n`). The upper or lower
 *                     triangular band matrix A, stored in the first `k+1` rows
 *                     of AB. The j-th column of A is stored in the j-th column
 *                     of the array AB as follows: if `uplo='U'`,
 *                     `AB[k+i-j + j*ldab] = A(i,j)` for `max(0,j-k)<=i<=j`; if
 *                     `uplo='L'`, `AB[i-j + j*ldab] = A(i,j)` for
 *                     `j<=i<=min(n-1,j+k)`. Note that when `diag='U'`, the
 *                     elements of the array AB corresponding to the diagonal
 *                     elements of the matrix A are not referenced, but are
 *                     assumed to be one.
 * @param[in]     ldab The leading dimension of the array AB. `ldab>=k+1`.
 * @param[out]    work Array of dimension (`max(1,lwork)`), where `lwork>=n`
 *                     when `norm='I'`; otherwise, `work` is not referenced.
 *
 * @return The value specified by `norm`.
 */
f32 clantb(
    const char* norm,
    const char* uplo,
    const char* diag,
    const INT n,
    const INT k,
    const c64* restrict AB,
    const INT ldab,
    f32* restrict work)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT i, j, l;
    f32 scale, sum, value;
    INT udiag;

    if (n == 0) {
        return ZERO;
    }

    udiag = (diag[0] == 'U' || diag[0] == 'u');

    if (norm[0] == 'M' || norm[0] == 'm') {
        /* Find max(abs(A(i,j))) */
        if (udiag) {
            value = ONE;
            if (uplo[0] == 'U' || uplo[0] == 'u') {
                for (j = 0; j < n; j++) {
                    INT i_start = (k - j > 0) ? k - j : 0;
                    for (i = i_start; i < k; i++) {
                        sum = cabsf(AB[i + j * ldab]);
                        if (value < sum || isnan(sum)) {
                            value = sum;
                        }
                    }
                }
            } else {
                for (j = 0; j < n; j++) {
                    INT i_end = (n - j < k + 1) ? n - j : k + 1;
                    for (i = 1; i < i_end; i++) {
                        sum = cabsf(AB[i + j * ldab]);
                        if (value < sum || isnan(sum)) {
                            value = sum;
                        }
                    }
                }
            }
        } else {
            value = ZERO;
            if (uplo[0] == 'U' || uplo[0] == 'u') {
                for (j = 0; j < n; j++) {
                    INT i_start = (k - j > 0) ? k - j : 0;
                    for (i = i_start; i <= k; i++) {
                        sum = cabsf(AB[i + j * ldab]);
                        if (value < sum || isnan(sum)) {
                            value = sum;
                        }
                    }
                }
            } else {
                for (j = 0; j < n; j++) {
                    INT i_end = (n - j < k + 1) ? n - j : k + 1;
                    for (i = 0; i < i_end; i++) {
                        sum = cabsf(AB[i + j * ldab]);
                        if (value < sum || isnan(sum)) {
                            value = sum;
                        }
                    }
                }
            }
        }
    } else if (norm[0] == 'O' || norm[0] == 'o' || norm[0] == '1') {
        /* Find norm1(A) */
        value = ZERO;
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            for (j = 0; j < n; j++) {
                if (udiag) {
                    sum = ONE;
                    INT i_start = (k - j > 0) ? k - j : 0;
                    for (i = i_start; i < k; i++) {
                        sum += cabsf(AB[i + j * ldab]);
                    }
                } else {
                    sum = ZERO;
                    INT i_start = (k - j > 0) ? k - j : 0;
                    for (i = i_start; i <= k; i++) {
                        sum += cabsf(AB[i + j * ldab]);
                    }
                }
                if (value < sum || isnan(sum)) {
                    value = sum;
                }
            }
        } else {
            for (j = 0; j < n; j++) {
                if (udiag) {
                    sum = ONE;
                    INT i_end = (n - j < k + 1) ? n - j : k + 1;
                    for (i = 1; i < i_end; i++) {
                        sum += cabsf(AB[i + j * ldab]);
                    }
                } else {
                    sum = ZERO;
                    INT i_end = (n - j < k + 1) ? n - j : k + 1;
                    for (i = 0; i < i_end; i++) {
                        sum += cabsf(AB[i + j * ldab]);
                    }
                }
                if (value < sum || isnan(sum)) {
                    value = sum;
                }
            }
        }
    } else if (norm[0] == 'I' || norm[0] == 'i') {
        /* Find normI(A) */
        value = ZERO;
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            if (udiag) {
                for (i = 0; i < n; i++) {
                    work[i] = ONE;
                }
                for (j = 0; j < n; j++) {
                    l = k - j;
                    INT row_start = (j - k > 0) ? j - k : 0;
                    for (i = row_start; i < j; i++) {
                        work[i] += cabsf(AB[l + i + j * ldab]);
                    }
                }
            } else {
                for (i = 0; i < n; i++) {
                    work[i] = ZERO;
                }
                for (j = 0; j < n; j++) {
                    l = k - j;
                    INT row_start = (j - k > 0) ? j - k : 0;
                    for (i = row_start; i <= j; i++) {
                        work[i] += cabsf(AB[l + i + j * ldab]);
                    }
                }
            }
        } else {
            if (udiag) {
                for (i = 0; i < n; i++) {
                    work[i] = ONE;
                }
                for (j = 0; j < n; j++) {
                    l = -j;
                    INT row_end = (j + k < n - 1) ? j + k : n - 1;
                    for (i = j + 1; i <= row_end; i++) {
                        work[i] += cabsf(AB[l + i + j * ldab]);
                    }
                }
            } else {
                for (i = 0; i < n; i++) {
                    work[i] = ZERO;
                }
                for (j = 0; j < n; j++) {
                    l = -j;
                    INT row_end = (j + k < n - 1) ? j + k : n - 1;
                    for (i = j; i <= row_end; i++) {
                        work[i] += cabsf(AB[l + i + j * ldab]);
                    }
                }
            }
        }
        for (i = 0; i < n; i++) {
            sum = work[i];
            if (value < sum || isnan(sum)) {
                value = sum;
            }
        }
    } else if (norm[0] == 'F' || norm[0] == 'f' || norm[0] == 'E' || norm[0] == 'e') {
        /* Find normF(A) */
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            if (udiag) {
                scale = ONE;
                sum = (f32)n;
                if (k > 0) {
                    for (j = 1; j < n; j++) {
                        INT count = (j < k) ? j : k;
                        INT start = (k - j > 0) ? k - j : 0;
                        classq(count, &AB[start + j * ldab], 1, &scale, &sum);
                    }
                }
            } else {
                scale = ZERO;
                sum = ONE;
                for (j = 0; j < n; j++) {
                    INT count = (j + 1 < k + 1) ? j + 1 : k + 1;
                    INT start = (k - j > 0) ? k - j : 0;
                    classq(count, &AB[start + j * ldab], 1, &scale, &sum);
                }
            }
        } else {
            if (udiag) {
                scale = ONE;
                sum = (f32)n;
                if (k > 0) {
                    for (j = 0; j < n - 1; j++) {
                        INT count = (n - 1 - j < k) ? n - 1 - j : k;
                        classq(count, &AB[1 + j * ldab], 1, &scale, &sum);
                    }
                }
            } else {
                scale = ZERO;
                sum = ONE;
                for (j = 0; j < n; j++) {
                    INT count = (n - j < k + 1) ? n - j : k + 1;
                    classq(count, &AB[j * ldab], 1, &scale, &sum);
                }
            }
        }
        value = scale * sqrtf(sum);
    } else {
        value = ZERO;
    }

    return value;
}
