/**
 * @file zlanhe.c
 * @brief ZLANHE returns the value of the 1-norm, or the Frobenius norm, or the
 *        infinity norm, or the element of largest absolute value of a complex
 *        Hermitian matrix.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_lapack_complex_double.h"

/**
 * ZLANHE returns the value of the one norm, or the Frobenius norm, or the
 * infinity norm, or the element of largest absolute value of a complex
 * Hermitian matrix A.
 *
 * @param[in]     norm Specifies the value to be returned in ZLANHE:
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
 *                     the Hermitian matrix A is to be referenced.
 *                     - `'U'`: Upper triangular part of A is referenced
 *                     - `'L'`: Lower triangular part of A is referenced
 * @param[in]     n    The order of the matrix A. `n>=0`. When `n=0`, ZLANHE is
 *                     set to zero.
 * @param[in]     A    Array of dimension (`lda`, `n`). The Hermitian matrix A.
 *                     If `uplo='U'`, the leading n by n upper triangular part
 *                     of A contains the upper triangular part of the matrix A,
 *                     and the strictly lower triangular part of A is not
 *                     referenced. If `uplo='L'`, the leading n by n lower
 *                     triangular part of A contains the lower triangular part
 *                     of the matrix A, and the strictly upper triangular part
 *                     of A is not referenced. Note that the imaginary parts of
 *                     the diagonal elements need not be set and are assumed to
 *                     be zero.
 * @param[in]     lda  The leading dimension of the array A. `lda>=max(n,1)`.
 * @param[out]    work Array of dimension (`max(1,lwork)`), where `lwork>=n`
 *                     when `norm='I'` or `'1'` or `'O'`; otherwise, `work` is
 *                     not referenced.
 *
 * @return The value specified by `norm`.
 */
f64 zlanhe(
    const char* norm,
    const char* uplo,
    const INT n,
    const c128* restrict A,
    const INT lda,
    f64* restrict work)
{
    INT i, j;
    f64 absa, scale, sum, value;

    if (n == 0) {
        return 0.0;
    }

    if (norm[0] == 'M' || norm[0] == 'm') {
        /* Find max(abs(A(i,j))). */
        value = 0.0;
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            for (j = 0; j < n; j++) {
                for (i = 0; i < j; i++) {
                    sum = cabs(A[i + j * lda]);
                    if (value < sum || isnan(sum)) value = sum;
                }
                sum = fabs(creal(A[j + j * lda]));
                if (value < sum || isnan(sum)) value = sum;
            }
        } else {
            for (j = 0; j < n; j++) {
                sum = fabs(creal(A[j + j * lda]));
                if (value < sum || isnan(sum)) value = sum;
                for (i = j + 1; i < n; i++) {
                    sum = cabs(A[i + j * lda]);
                    if (value < sum || isnan(sum)) value = sum;
                }
            }
        }
    } else if (norm[0] == 'I' || norm[0] == 'i' || norm[0] == 'O' || norm[0] == 'o' || norm[0] == '1') {
        /* Find normI(A) ( = norm1(A), since A is hermitian). */
        value = 0.0;
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            for (j = 0; j < n; j++) {
                sum = 0.0;
                for (i = 0; i < j; i++) {
                    absa = cabs(A[i + j * lda]);
                    sum += absa;
                    work[i] += absa;
                }
                work[j] = sum + fabs(creal(A[j + j * lda]));
            }
            for (i = 0; i < n; i++) {
                sum = work[i];
                if (value < sum || isnan(sum)) value = sum;
            }
        } else {
            for (i = 0; i < n; i++) {
                work[i] = 0.0;
            }
            for (j = 0; j < n; j++) {
                sum = work[j] + fabs(creal(A[j + j * lda]));
                for (i = j + 1; i < n; i++) {
                    absa = cabs(A[i + j * lda]);
                    sum += absa;
                    work[i] += absa;
                }
                if (value < sum || isnan(sum)) value = sum;
            }
        }
    } else if (norm[0] == 'F' || norm[0] == 'f' || norm[0] == 'E' || norm[0] == 'e') {
        /* Find normF(A). */
        scale = 0.0;
        sum = 1.0;
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            for (j = 1; j < n; j++) {
                zlassq(j, &A[0 + j * lda], 1, &scale, &sum);
            }
        } else {
            for (j = 0; j < n - 1; j++) {
                zlassq(n - j - 1, &A[(j + 1) + j * lda], 1, &scale, &sum);
            }
        }
        sum = 2.0 * sum;
        for (i = 0; i < n; i++) {
            if (creal(A[i + i * lda]) != 0.0) {
                absa = fabs(creal(A[i + i * lda]));
                if (scale < absa) {
                    sum = 1.0 + sum * ((scale / absa) * (scale / absa));
                    scale = absa;
                } else {
                    sum = sum + (absa / scale) * (absa / scale);
                }
            }
        }
        value = scale * sqrt(sum);
    } else {
        value = 0.0;
    }

    return value;
}
