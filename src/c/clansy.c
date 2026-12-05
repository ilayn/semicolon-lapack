/**
 * @file clansy.c
 * @brief CLANSY returns the value of the 1-norm, or the Frobenius norm, or the
 *        infinity norm, or the element of largest absolute value of a complex
 *        symmetric matrix.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_lapack_complex_single.h"

/**
 * CLANSY returns the value of the one norm, or the Frobenius norm, or the
 * infinity norm, or the element of largest absolute value of a complex
 * symmetric matrix A.
 *
 * @param[in]     norm Specifies the value to be returned in CLANSY:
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
 *                     the symmetric matrix A is to be referenced.
 *                     - `'U'`: Upper triangular part of A is referenced
 *                     - `'L'`: Lower triangular part of A is referenced
 * @param[in]     n    The order of the matrix A. `n>=0`. When `n=0`, CLANSY is
 *                     set to zero.
 * @param[in]     A    Array of dimension (`lda`, `n`). The symmetric matrix A.
 *                     If `uplo='U'`, the leading n by n upper triangular part
 *                     of A contains the upper triangular part of the matrix A,
 *                     and the strictly lower triangular part of A is not
 *                     referenced. If `uplo='L'`, the leading n by n lower
 *                     triangular part of A contains the lower triangular part
 *                     of the matrix A, and the strictly upper triangular part
 *                     of A is not referenced.
 * @param[in]     lda  The leading dimension of the array A. `lda>=max(n,1)`.
 * @param[out]    work Array of dimension (`max(1,lwork)`), where `lwork>=n`
 *                     when `norm='I'` or `'1'` or `'O'`; otherwise, `work` is
 *                     not referenced.
 *
 * @return The value specified by `norm`.
 */
f32 clansy(
    const char* norm,
    const char* uplo,
    const INT n,
    const c64* restrict A,
    const INT lda,
    f32* restrict work)
{
    INT i, j;
    f32 absa, scale, sum, value, temp;

    if (n == 0) {
        return 0.0f;
    }

    if (norm[0] == 'M' || norm[0] == 'm') {
        /* Find max(abs(A(i,j))) */
        value = 0.0f;
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            for (j = 0; j < n; j++) {
                for (i = 0; i <= j; i++) {
                    temp = cabsf(A[i + j * lda]);
                    if (value < temp || isnan(temp)) {
                        value = temp;
                    }
                }
            }
        } else {
            for (j = 0; j < n; j++) {
                for (i = j; i < n; i++) {
                    temp = cabsf(A[i + j * lda]);
                    if (value < temp || isnan(temp)) {
                        value = temp;
                    }
                }
            }
        }
    } else if (norm[0] == 'I' || norm[0] == 'i' || norm[0] == 'O' || norm[0] == 'o' || norm[0] == '1') {
        /* Find normI(A) ( = norm1(A), since A is symmetric) */
        value = 0.0f;
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            for (j = 0; j < n; j++) {
                sum = 0.0f;
                for (i = 0; i < j; i++) {
                    absa = cabsf(A[i + j * lda]);
                    sum += absa;
                    work[i] += absa;
                }
                work[j] = sum + cabsf(A[j + j * lda]);
            }
            for (i = 0; i < n; i++) {
                temp = work[i];
                if (value < temp || isnan(temp)) {
                    value = temp;
                }
            }
        } else {
            for (i = 0; i < n; i++) {
                work[i] = 0.0f;
            }
            for (j = 0; j < n; j++) {
                sum = work[j] + cabsf(A[j + j * lda]);
                for (i = j + 1; i < n; i++) {
                    absa = cabsf(A[i + j * lda]);
                    sum += absa;
                    work[i] += absa;
                }
                if (value < sum || isnan(sum)) {
                    value = sum;
                }
            }
        }
    } else if (norm[0] == 'F' || norm[0] == 'f' || norm[0] == 'E' || norm[0] == 'e') {
        /* Find normF(A) */
        scale = 0.0f;
        sum = 1.0f;
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            for (j = 1; j < n; j++) {
                classq(j, &A[0 + j * lda], 1, &scale, &sum);
            }
        } else {
            for (j = 0; j < n - 1; j++) {
                classq(n - j - 1, &A[(j + 1) + j * lda], 1, &scale, &sum);
            }
        }
        sum = 2.0f * sum;
        classq(n, A, lda + 1, &scale, &sum);
        value = scale * sqrtf(sum);
    } else {
        value = 0.0f;
    }

    return value;
}
