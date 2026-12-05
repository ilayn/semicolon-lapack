/**
 * @file clantr.c
 * @brief CLANTR returns the value of the 1-norm, or the Frobenius norm, or the
 *        infinity norm, or the element of largest absolute value of a
 *        trapezoidal or triangular matrix.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_lapack_complex_single.h"

/**
 * CLANTR returns the value of the one norm, or the Frobenius norm, or the
 * infinity norm, or the element of largest absolute value of a trapezoidal or
 * triangular matrix A.
 *
 * @param[in]     norm Specifies the value to be returned in CLANTR:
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
 *                     trapezoidal.
 *                     - `'U'`: Upper trapezoidal
 *                     - `'L'`: Lower trapezoidal
 *                     .
 *                     Note that A is triangular instead of trapezoidal if
 *                     `m=n`.
 * @param[in]     diag Specifies whether or not the matrix A has unit diagonal.
 *                     - `'N'`: Non-unit diagonal
 *                     - `'U'`: Unit diagonal
 * @param[in]     m    The number of rows of the matrix A. `m>=0`, and if
 *                     `uplo='U'`, `m<=n`. When `m=0`, CLANTR is set to zero.
 * @param[in]     n    The number of columns of the matrix A. `n>=0`, and if
 *                     `uplo='L'`, `n<=m`. When `n=0`, CLANTR is set to zero.
 * @param[in]     A    Array of dimension (`lda`, `n`). The trapezoidal matrix A
 *                     (A is triangular if `m=n`). If `uplo='U'`, the leading m
 *                     by n upper trapezoidal part of the array A contains the
 *                     upper trapezoidal matrix, and the strictly lower
 *                     triangular part of A is not referenced. If `uplo='L'`,
 *                     the leading m by n lower trapezoidal part of the array A
 *                     contains the lower trapezoidal matrix, and the strictly
 *                     upper triangular part of A is not referenced. Note that
 *                     when `diag='U'`, the diagonal elements of A are not
 *                     referenced and are assumed to be one.
 * @param[in]     lda  The leading dimension of the array A. `lda>=max(m,1)`.
 * @param[out]    work Array of dimension (`max(1,lwork)`), where `lwork>=m`
 *                     when `norm='I'`; otherwise, `work` is not referenced.
 *
 * @return The value specified by `norm`.
 */
f32 clantr(
    const char* norm,
    const char* uplo,
    const char* diag,
    const INT m,
    const INT n,
    const c64* restrict A,
    const INT lda,
    f32* restrict work)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT i, j;
    f32 scale, sum, value, temp;
    INT udiag;
    INT minmn;

    minmn = (m < n) ? m : n;
    if (minmn == 0) {
        return ZERO;
    }

    udiag = (diag[0] == 'U' || diag[0] == 'u');

    if (norm[0] == 'M' || norm[0] == 'm') {
        /* Find max(abs(A(i,j))) */
        if (udiag) {
            value = ONE;
            if (uplo[0] == 'U' || uplo[0] == 'u') {
                for (j = 0; j < n; j++) {
                    INT imax = (j < m) ? j : m;
                    for (i = 0; i < imax; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || isnan(temp)) {
                            value = temp;
                        }
                    }
                }
            } else {
                for (j = 0; j < minmn; j++) {
                    for (i = j + 1; i < m; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || isnan(temp)) {
                            value = temp;
                        }
                    }
                }
            }
        } else {
            value = ZERO;
            if (uplo[0] == 'U' || uplo[0] == 'u') {
                for (j = 0; j < n; j++) {
                    INT imax = (j + 1 < m) ? j + 1 : m;
                    for (i = 0; i < imax; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || isnan(temp)) {
                            value = temp;
                        }
                    }
                }
            } else {
                for (j = 0; j < minmn; j++) {
                    for (i = j; i < m; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || isnan(temp)) {
                            value = temp;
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
                if (udiag && j < m) {
                    sum = ONE;
                    for (i = 0; i < j; i++) {
                        sum += cabsf(A[i + j * lda]);
                    }
                } else {
                    sum = ZERO;
                    INT imax = (j + 1 < m) ? j + 1 : m;
                    for (i = 0; i < imax; i++) {
                        sum += cabsf(A[i + j * lda]);
                    }
                }
                if (value < sum || isnan(sum)) {
                    value = sum;
                }
            }
        } else {
            for (j = 0; j < minmn; j++) {
                if (udiag) {
                    sum = ONE;
                    for (i = j + 1; i < m; i++) {
                        sum += cabsf(A[i + j * lda]);
                    }
                } else {
                    sum = ZERO;
                    for (i = j; i < m; i++) {
                        sum += cabsf(A[i + j * lda]);
                    }
                }
                if (value < sum || isnan(sum)) {
                    value = sum;
                }
            }
        }
    } else if (norm[0] == 'I' || norm[0] == 'i') {
        /* Find normI(A) */
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            if (udiag) {
                for (i = 0; i < m; i++) {
                    work[i] = ONE;
                }
                for (j = 0; j < n; j++) {
                    INT imax = (j < m) ? j : m;
                    for (i = 0; i < imax; i++) {
                        work[i] += cabsf(A[i + j * lda]);
                    }
                }
            } else {
                for (i = 0; i < m; i++) {
                    work[i] = ZERO;
                }
                for (j = 0; j < n; j++) {
                    INT imax = (j + 1 < m) ? j + 1 : m;
                    for (i = 0; i < imax; i++) {
                        work[i] += cabsf(A[i + j * lda]);
                    }
                }
            }
        } else {
            if (udiag) {
                INT minmn_local = (m < n) ? m : n;
                for (i = 0; i < minmn_local; i++) {
                    work[i] = ONE;
                }
                for (i = n; i < m; i++) {
                    work[i] = ZERO;
                }
                for (j = 0; j < minmn; j++) {
                    for (i = j + 1; i < m; i++) {
                        work[i] += cabsf(A[i + j * lda]);
                    }
                }
            } else {
                for (i = 0; i < m; i++) {
                    work[i] = ZERO;
                }
                for (j = 0; j < minmn; j++) {
                    for (i = j; i < m; i++) {
                        work[i] += cabsf(A[i + j * lda]);
                    }
                }
            }
        }
        value = ZERO;
        for (i = 0; i < m; i++) {
            temp = work[i];
            if (value < temp || isnan(temp)) {
                value = temp;
            }
        }
    } else if (norm[0] == 'F' || norm[0] == 'f' || norm[0] == 'E' || norm[0] == 'e') {
        /* Find normF(A) */
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            if (udiag) {
                scale = ONE;
                sum = (f32)minmn;
                for (j = 1; j < n; j++) {
                    INT col_len = (j < m) ? j : m;
                    if (col_len > 0) {
                        classq(col_len, &A[j * lda], 1, &scale, &sum);
                    }
                }
            } else {
                scale = ZERO;
                sum = ONE;
                for (j = 0; j < n; j++) {
                    INT col_len = (j + 1 < m) ? j + 1 : m;
                    if (col_len > 0) {
                        classq(col_len, &A[j * lda], 1, &scale, &sum);
                    }
                }
            }
        } else {
            if (udiag) {
                scale = ONE;
                sum = (f32)minmn;
                for (j = 0; j < minmn; j++) {
                    INT col_len = m - j - 1;
                    if (col_len > 0) {
                        INT start_idx = (j + 1 < m) ? j + 1 : m;
                        classq(col_len, &A[start_idx + j * lda], 1, &scale, &sum);
                    }
                }
            } else {
                scale = ZERO;
                sum = ONE;
                for (j = 0; j < minmn; j++) {
                    INT col_len = m - j;
                    if (col_len > 0) {
                        classq(col_len, &A[j + j * lda], 1, &scale, &sum);
                    }
                }
            }
        }
        value = scale * sqrtf(sum);
    } else {
        value = ZERO;
    }

    return value;
}
