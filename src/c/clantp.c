/**
 * @file clantp.c
 * @brief CLANTP returns the value of the 1-norm, or the Frobenius norm, or the
 *        infinity norm, or the element of largest absolute value of a
 *        triangular matrix supplied in packed form.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_lapack_complex_single.h"

/**
 * CLANTP returns the value of the one norm, or the Frobenius norm, or the
 * infinity norm, or the element of largest absolute value of a triangular
 * matrix A, supplied in packed form.
 *
 * @param[in]     norm Specifies the value to be returned in CLANTP:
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
 * @param[in]     n    The order of the matrix A. `n>=0`. When `n=0`, CLANTP is
 *                     set to zero.
 * @param[in]     AP   Array of dimension (`n*(n+1)/2`). The upper or lower
 *                     triangular matrix A, packed columnwise in a linear array.
 *                     The j-th column of A is stored in the array AP as
 *                     follows: if `uplo='U'`, `AP[i + j*(j+1)/2] = A(i,j)` for
 *                     `0<=i<=j`; if `uplo='L'`,
 *                     `AP[i + j*(2*n-j-1)/2] = A(i,j)` for `j<=i<=n-1`. Note
 *                     that when `diag='U'`, the elements of the array AP
 *                     corresponding to the diagonal elements of the matrix A
 *                     are not referenced, but are assumed to be one.
 * @param[out]    work Array of dimension (`max(1,lwork)`), where `lwork>=n`
 *                     when `norm='I'`; otherwise, `work` is not referenced.
 *
 * @return The value specified by `norm`.
 */
f32 clantp(
    const char* norm,
    const char* uplo,
    const char* diag,
    const INT n,
    const c64* restrict AP,
    f32* restrict work)
{
    const f32 ONE = 1.0f;
    const f32 ZERO = 0.0f;

    INT udiag;
    INT i, j, k;
    f32 scale, sum, value;

    if (n == 0) {
        value = ZERO;
    } else if (norm[0] == 'M' || norm[0] == 'm') {
        // Find max(abs(A(i,j)))
        k = 0;
        if (diag[0] == 'U' || diag[0] == 'u') {
            value = ONE;
            if (uplo[0] == 'U' || uplo[0] == 'u') {
                for (j = 0; j < n; j++) {
                    for (i = k; i < k + j; i++) {
                        sum = cabsf(AP[i]);
                        if (value < sum || sisnan(sum)) value = sum;
                    }
                    k = k + j + 1;
                }
            } else {
                for (j = 0; j < n; j++) {
                    for (i = k + 1; i < k + n - j; i++) {
                        sum = cabsf(AP[i]);
                        if (value < sum || sisnan(sum)) value = sum;
                    }
                    k = k + n - j;
                }
            }
        } else {
            value = ZERO;
            if (uplo[0] == 'U' || uplo[0] == 'u') {
                for (j = 0; j < n; j++) {
                    for (i = k; i < k + j + 1; i++) {
                        sum = cabsf(AP[i]);
                        if (value < sum || sisnan(sum)) value = sum;
                    }
                    k = k + j + 1;
                }
            } else {
                for (j = 0; j < n; j++) {
                    for (i = k; i < k + n - j; i++) {
                        sum = cabsf(AP[i]);
                        if (value < sum || sisnan(sum)) value = sum;
                    }
                    k = k + n - j;
                }
            }
        }
    } else if (norm[0] == 'O' || norm[0] == 'o' || norm[0] == '1') {
        // Find norm1(A) (maximum column sum)
        value = ZERO;
        k = 0;
        udiag = (diag[0] == 'U' || diag[0] == 'u');
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            for (j = 0; j < n; j++) {
                if (udiag) {
                    sum = ONE;
                    for (i = k; i < k + j; i++) {
                        sum = sum + cabsf(AP[i]);
                    }
                } else {
                    sum = ZERO;
                    for (i = k; i < k + j + 1; i++) {
                        sum = sum + cabsf(AP[i]);
                    }
                }
                k = k + j + 1;
                if (value < sum || sisnan(sum)) value = sum;
            }
        } else {
            for (j = 0; j < n; j++) {
                if (udiag) {
                    sum = ONE;
                    for (i = k + 1; i < k + n - j; i++) {
                        sum = sum + cabsf(AP[i]);
                    }
                } else {
                    sum = ZERO;
                    for (i = k; i < k + n - j; i++) {
                        sum = sum + cabsf(AP[i]);
                    }
                }
                k = k + n - j;
                if (value < sum || sisnan(sum)) value = sum;
            }
        }
    } else if (norm[0] == 'I' || norm[0] == 'i') {
        // Find normI(A) (maximum row sum)
        k = 0;
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            if (diag[0] == 'U' || diag[0] == 'u') {
                for (i = 0; i < n; i++) {
                    work[i] = ONE;
                }
                for (j = 0; j < n; j++) {
                    for (i = 0; i < j; i++) {
                        work[i] = work[i] + cabsf(AP[k]);
                        k = k + 1;
                    }
                    k = k + 1;
                }
            } else {
                for (i = 0; i < n; i++) {
                    work[i] = ZERO;
                }
                for (j = 0; j < n; j++) {
                    for (i = 0; i < j + 1; i++) {
                        work[i] = work[i] + cabsf(AP[k]);
                        k = k + 1;
                    }
                }
            }
        } else {
            if (diag[0] == 'U' || diag[0] == 'u') {
                for (i = 0; i < n; i++) {
                    work[i] = ONE;
                }
                for (j = 0; j < n; j++) {
                    k = k + 1;
                    for (i = j + 1; i < n; i++) {
                        work[i] = work[i] + cabsf(AP[k]);
                        k = k + 1;
                    }
                }
            } else {
                for (i = 0; i < n; i++) {
                    work[i] = ZERO;
                }
                for (j = 0; j < n; j++) {
                    for (i = j; i < n; i++) {
                        work[i] = work[i] + cabsf(AP[k]);
                        k = k + 1;
                    }
                }
            }
        }
        value = ZERO;
        for (i = 0; i < n; i++) {
            sum = work[i];
            if (value < sum || sisnan(sum)) value = sum;
        }
    } else if (norm[0] == 'F' || norm[0] == 'f' || norm[0] == 'E' || norm[0] == 'e') {
        // Find normF(A) (Frobenius norm)
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            if (diag[0] == 'U' || diag[0] == 'u') {
                scale = ONE;
                sum = n;
                k = 1;
                for (j = 1; j < n; j++) {
                    classq(j, &AP[k], 1, &scale, &sum);
                    k = k + j + 1;
                }
            } else {
                scale = ZERO;
                sum = ONE;
                k = 0;
                for (j = 0; j < n; j++) {
                    classq(j + 1, &AP[k], 1, &scale, &sum);
                    k = k + j + 1;
                }
            }
        } else {
            if (diag[0] == 'U' || diag[0] == 'u') {
                scale = ONE;
                sum = n;
                k = 1;
                for (j = 0; j < n - 1; j++) {
                    classq(n - j - 1, &AP[k], 1, &scale, &sum);
                    k = k + n - j;
                }
            } else {
                scale = ZERO;
                sum = ONE;
                k = 0;
                for (j = 0; j < n; j++) {
                    classq(n - j, &AP[k], 1, &scale, &sum);
                    k = k + n - j;
                }
            }
        }
        value = scale * sqrtf(sum);
    } else {
        value = ZERO;
    }

    return value;
}
