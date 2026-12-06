/**
 * @file clanhf.c
 * @brief CLANHF returns the value of the 1-norm, or the Frobenius norm, or the
 *        infinity norm, or the element of largest absolute value of a Hermitian
 *        matrix in RFP format.
 */

#include "semicolon_lapack_complex_single.h"
#include <math.h>
#include <complex.h>

/**
 * CLANHF returns the value of the one norm, or the Frobenius norm, or the
 * infinity norm, or the element of largest absolute value of a complex
 * Hermitian matrix A in RFP format.
 *
 * @param[in]     norm   Specifies the value to be returned in CLANHF:
 *                       - `'M'` or `'m'`: `max(abs(A(i,j)))`
 *                       - `'1'`, `'O'` or `'o'`: `norm1(A)`
 *                       - `'I'` or `'i'`: `normI(A)`
 *                       - `'F'`, `'f'`, `'E'` or `'e'`: `normF(A)`
 *                       .
 *                       where norm1 denotes the one norm of a matrix (maximum
 *                       column sum), normI denotes the infinity norm of a
 *                       matrix (maximum row sum) and normF denotes the
 *                       Frobenius norm of a matrix (square root of sum of
 *                       squares). Note that `max(abs(A(i,j)))` is not a matrix
 *                       norm.
 * @param[in]     transr Specifies whether the RFP format of A is normal or
 *                       conjugate-transposed format.
 *                       - `'N'`: RFP format is Normal
 *                       - `'C'`: RFP format is Conjugate-transposed
 * @param[in]     uplo   On entry, `uplo` specifies whether the RFP matrix A
 *                       came from an upper or lower triangular matrix as
 *                       follows:
 *                       - `'U'` or `'u'`: RFP A came from an upper triangular
 *                         matrix
 *                       - `'L'` or `'l'`: RFP A came from a lower triangular
 *                         matrix
 * @param[in]     n      The order of the matrix A. `n>=0`. When `n=0`, CLANHF
 *                       is set to zero.
 * @param[in]     A      Array of dimension (`n*(n+1)/2`). On entry, the matrix
 *                       A in RFP Format. RFP Format is described by `transr`,
 *                       `uplo` and `n` as follows: If `transr='N'` then RFP A
 *                       is `(0:n,0:k-1)` when n is even; `k=n/2`. RFP A is
 *                       `(0:n-1,0:k)` when n is odd; `k=n/2`. If `transr='C'`
 *                       then RFP is the Conjugate-transpose of RFP A as defined
 *                       when `transr='N'`. The contents of RFP A are defined by
 *                       `uplo` as follows: If `uplo='U'` the RFP A contains the
 *                       `n*(n+1)/2` elements of upper packed A either in normal
 *                       or conjugate-transpose Format. If `uplo='L'` the RFP A
 *                       contains the `n*(n+1)/2` elements of lower packed A
 *                       either in normal or conjugate-transpose Format. The LDA
 *                       of RFP A is `(n+1)/2` when `transr='C'`. When `transr`
 *                       is `'N'` the LDA is `n+1` when n is even and is n when
 *                       n is odd. See the Further Details below for more
 *                       details. Unchanged on exit.
 * @param[out]    work   Array of dimension (`lwork`), where `lwork>=n` when
 *                       `norm='I'` or `'1'` or `'O'`; otherwise, `work` is not
 *                       referenced.
 *
 * @return The value specified by `norm`.
 *
 * @par Further Details:
 * @rst
 * We first consider Standard Packed Format when ``n`` is even.
 * We give an example where ``n=6``.
 *
 * .. code-block:: text
 *
 *      AP is Upper             AP is Lower
 *
 *   00 01 02 03 04 05       00
 *      11 12 13 14 15       10 11
 *         22 23 24 25       20 21 22
 *            33 34 35       30 31 32 33
 *               44 45       40 41 42 43 44
 *                  55       50 51 52 53 54 55
 *
 * Let ``transr='N'``. RFP holds AP as follows:
 * For ``uplo='U'`` the upper trapezoid A(0:5,0:2) consists of the last
 * three columns of AP upper. The lower triangle A(4:6,0:2) consists of
 * conjugate-transpose of the first three columns of AP upper.
 * For ``uplo='L'`` the lower trapezoid A(1:6,0:2) consists of the first
 * three columns of AP lower. The upper triangle A(0:2,0:2) consists of
 * conjugate-transpose of the last three columns of AP lower.
 * To denote conjugate we place -- above the element. This covers the
 * case n even and ``transr='N'``.
 *
 * .. code-block:: text
 *
 *          RFP A                   RFP A
 *
 *                                 -- -- --
 *         03 04 05                33 43 53
 *                                    -- --
 *         13 14 15                00 44 54
 *                                       --
 *         23 24 25                10 11 55
 *
 *         33 34 35                20 21 22
 *         --
 *         00 44 45                30 31 32
 *         -- --
 *         01 11 55                40 41 42
 *         -- -- --
 *         02 12 22                50 51 52
 *
 * Now let ``transr='C'``. RFP A in both ``uplo`` cases is just the conjugate-
 * transpose of RFP A above. One therefore gets:
 *
 * .. code-block:: text
 *
 *            RFP A                   RFP A
 *
 *      -- -- -- --                -- -- -- -- -- --
 *      03 13 23 33 00 01 02    33 00 10 20 30 40 50
 *      -- -- -- -- --                -- -- -- -- --
 *      04 14 24 34 44 11 12    43 44 11 21 31 41 51
 *      -- -- -- -- -- --                -- -- -- --
 *      05 15 25 35 45 55 22    53 54 55 22 32 42 52
 *
 * We next consider Standard Packed Format when ``n`` is odd.
 * We give an example where ``n=5``.
 *
 * .. code-block:: text
 *
 *     AP is Upper                 AP is Lower
 *
 *   00 01 02 03 04              00
 *      11 12 13 14              10 11
 *         22 23 24              20 21 22
 *            33 34              30 31 32 33
 *               44              40 41 42 43 44
 *
 * Let ``transr='N'``. RFP holds AP as follows:
 * For ``uplo='U'`` the upper trapezoid A(0:4,0:2) consists of the last
 * three columns of AP upper. The lower triangle A(3:4,0:1) consists of
 * conjugate-transpose of the first two columns of AP upper.
 * For ``uplo='L'`` the lower trapezoid A(0:4,0:2) consists of the first
 * three columns of AP lower. The upper triangle A(0:1,1:2) consists of
 * conjugate-transpose of the last two columns of AP lower.
 * To denote conjugate we place -- above the element. This covers the
 * case n odd and ``transr='N'``.
 *
 * .. code-block:: text
 *
 *          RFP A                   RFP A
 *
 *                                    -- --
 *         02 03 04                00 33 43
 *                                       --
 *         12 13 14                10 11 44
 *
 *         22 23 24                20 21 22
 *         --
 *         00 33 34                30 31 32
 *         -- --
 *         01 11 44                40 41 42
 *
 * Now let ``transr='C'``. RFP A in both ``uplo`` cases is just the conjugate-
 * transpose of RFP A above. One therefore gets:
 *
 * .. code-block:: text
 *
 *            RFP A                   RFP A
 *
 *      -- -- --                   -- -- -- -- -- --
 *      02 12 22 00 01             00 10 20 30 40 50
 *      -- -- -- --                   -- -- -- -- --
 *      03 13 23 33 11             33 11 21 31 41 51
 *      -- -- -- -- --                   -- -- -- --
 *      04 14 24 34 44             43 44 22 32 42 52
 * @endrst
 */
f32 clanhf(
    const char* norm,
    const char* transr,
    const char* uplo,
    const INT n,
    const c64* restrict A,
    f32* restrict work)
{
    const f32 ONE = 1.0f;
    const f32 ZERO = 0.0f;

    INT i, j, ifm, ilu, noe, n1, k, l, lda;
    f32 scale, s, value, aa, temp;

    if (n == 0) {
        return ZERO;
    } else if (n == 1) {
        return fabsf(crealf(A[0]));
    }

    noe = 1;
    if (n % 2 == 0) {
        noe = 0;
    }

    ifm = 1;
    if (transr[0] == 'C' || transr[0] == 'c') {
        ifm = 0;
    }

    ilu = 1;
    if (uplo[0] == 'U' || uplo[0] == 'u') {
        ilu = 0;
    }

    if (ifm == 1) {
        if (noe == 1) {
            lda = n;
        } else {
            lda = n + 1;
        }
    } else {
        lda = (n + 1) / 2;
    }

    if (norm[0] == 'M' || norm[0] == 'm') {

        k = (n + 1) / 2;
        value = ZERO;
        if (noe == 1) {
            if (ifm == 1) {
                if (ilu == 1) {
                    j = 0;
                    temp = fabsf(crealf(A[j + j * lda]));
                    if (value < temp || sisnan(temp))
                        value = temp;
                    for (i = 1; i <= n - 1; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                    for (j = 1; j <= k - 1; j++) {
                        for (i = 0; i <= j - 2; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                        i = j - 1;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        i = j;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        for (i = j + 1; i <= n - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                    }
                } else {
                    for (j = 0; j <= k - 2; j++) {
                        for (i = 0; i <= k + j - 2; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                        i = k + j - 1;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        i = i + 1;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        for (i = k + j + 1; i <= n - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                    }
                    for (i = 0; i <= n - 2; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                    temp = fabsf(crealf(A[i + j * lda]));
                    if (value < temp || sisnan(temp))
                        value = temp;
                }
            } else {
                if (ilu == 1) {
                    for (j = 0; j <= k - 2; j++) {
                        for (i = 0; i <= j - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                        i = j;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        i = j + 1;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        for (i = j + 2; i <= k - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                    }
                    j = k - 1;
                    for (i = 0; i <= k - 2; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                    i = k - 1;
                    temp = fabsf(crealf(A[i + j * lda]));
                    if (value < temp || sisnan(temp))
                        value = temp;
                    for (j = k; j <= n - 1; j++) {
                        for (i = 0; i <= k - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                    }
                } else {
                    for (j = 0; j <= k - 2; j++) {
                        for (i = 0; i <= k - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                    }
                    j = k - 1;
                    temp = fabsf(crealf(A[0 + j * lda]));
                    if (value < temp || sisnan(temp))
                        value = temp;
                    for (i = 1; i <= k - 1; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                    for (j = k; j <= n - 1; j++) {
                        for (i = 0; i <= j - k - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                        i = j - k;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        i = j - k + 1;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        for (i = j - k + 2; i <= k - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                    }
                }
            }
        } else {
            if (ifm == 1) {
                if (ilu == 1) {
                    j = 0;
                    temp = fabsf(crealf(A[j + j * lda]));
                    if (value < temp || sisnan(temp))
                        value = temp;
                    temp = fabsf(crealf(A[j + 1 + j * lda]));
                    if (value < temp || sisnan(temp))
                        value = temp;
                    for (i = 2; i <= n; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                    for (j = 1; j <= k - 1; j++) {
                        for (i = 0; i <= j - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                        i = j;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        i = j + 1;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        for (i = j + 2; i <= n; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                    }
                } else {
                    for (j = 0; j <= k - 2; j++) {
                        for (i = 0; i <= k + j - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                        i = k + j;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        i = i + 1;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        for (i = k + j + 2; i <= n; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                    }
                    for (i = 0; i <= n - 2; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                    temp = fabsf(crealf(A[i + j * lda]));
                    if (value < temp || sisnan(temp))
                        value = temp;
                    i = n;
                    temp = fabsf(crealf(A[i + j * lda]));
                    if (value < temp || sisnan(temp))
                        value = temp;
                }
            } else {
                if (ilu == 1) {
                    j = 0;
                    temp = fabsf(crealf(A[j + j * lda]));
                    if (value < temp || sisnan(temp))
                        value = temp;
                    for (i = 1; i <= k - 1; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                    for (j = 1; j <= k - 1; j++) {
                        for (i = 0; i <= j - 2; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                        i = j - 1;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        i = j;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        for (i = j + 1; i <= k - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                    }
                    j = k;
                    for (i = 0; i <= k - 2; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                    i = k - 1;
                    temp = fabsf(crealf(A[i + j * lda]));
                    if (value < temp || sisnan(temp))
                        value = temp;
                    for (j = k + 1; j <= n; j++) {
                        for (i = 0; i <= k - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                    }
                } else {
                    for (j = 0; j <= k - 1; j++) {
                        for (i = 0; i <= k - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                    }
                    j = k;
                    temp = fabsf(crealf(A[0 + j * lda]));
                    if (value < temp || sisnan(temp))
                        value = temp;
                    for (i = 1; i <= k - 1; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                    for (j = k + 1; j <= n - 1; j++) {
                        for (i = 0; i <= j - k - 2; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                        i = j - k - 1;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        i = j - k;
                        temp = fabsf(crealf(A[i + j * lda]));
                        if (value < temp || sisnan(temp))
                            value = temp;
                        for (i = j - k + 1; i <= k - 1; i++) {
                            temp = cabsf(A[i + j * lda]);
                            if (value < temp || sisnan(temp))
                                value = temp;
                        }
                    }
                    j = n;
                    for (i = 0; i <= k - 2; i++) {
                        temp = cabsf(A[i + j * lda]);
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                    i = k - 1;
                    temp = fabsf(crealf(A[i + j * lda]));
                    if (value < temp || sisnan(temp))
                        value = temp;
                }
            }
        }

    } else if ((norm[0] == 'I' || norm[0] == 'i') ||
               (norm[0] == 'O' || norm[0] == 'o') ||
               (norm[0] == '1')) {

        if (ifm == 1) {
            k = n / 2;
            if (noe == 1) {
                if (ilu == 0) {
                    for (i = 0; i <= k - 1; i++) {
                        work[i] = ZERO;
                    }
                    for (j = 0; j <= k; j++) {
                        s = ZERO;
                        for (i = 0; i <= k + j - 1; i++) {
                            aa = cabsf(A[i + j * lda]);
                            s = s + aa;
                            work[i] = work[i] + aa;
                        }
                        aa = fabsf(crealf(A[i + j * lda]));
                        work[j + k] = s + aa;
                        if (i == k + k)
                            goto L10;
                        i = i + 1;
                        aa = fabsf(crealf(A[i + j * lda]));
                        work[j] = work[j] + aa;
                        s = ZERO;
                        for (l = j + 1; l <= k - 1; l++) {
                            i = i + 1;
                            aa = cabsf(A[i + j * lda]);
                            s = s + aa;
                            work[l] = work[l] + aa;
                        }
                        work[j] = work[j] + s;
                    }
L10:
                    value = work[0];
                    for (i = 1; i <= n - 1; i++) {
                        temp = work[i];
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                } else {
                    k = k + 1;
                    for (i = k; i <= n - 1; i++) {
                        work[i] = ZERO;
                    }
                    for (j = k - 1; j >= 0; j--) {
                        s = ZERO;
                        for (i = 0; i <= j - 2; i++) {
                            aa = cabsf(A[i + j * lda]);
                            s = s + aa;
                            work[i + k] = work[i + k] + aa;
                        }
                        if (j > 0) {
                            aa = fabsf(crealf(A[i + j * lda]));
                            s = s + aa;
                            work[i + k] = work[i + k] + s;
                            i = i + 1;
                        }
                        aa = fabsf(crealf(A[i + j * lda]));
                        work[j] = aa;
                        s = ZERO;
                        for (l = j + 1; l <= n - 1; l++) {
                            i = i + 1;
                            aa = cabsf(A[i + j * lda]);
                            s = s + aa;
                            work[l] = work[l] + aa;
                        }
                        work[j] = work[j] + s;
                    }
                    value = work[0];
                    for (i = 1; i <= n - 1; i++) {
                        temp = work[i];
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                }
            } else {
                if (ilu == 0) {
                    for (i = 0; i <= k - 1; i++) {
                        work[i] = ZERO;
                    }
                    for (j = 0; j <= k - 1; j++) {
                        s = ZERO;
                        for (i = 0; i <= k + j - 1; i++) {
                            aa = cabsf(A[i + j * lda]);
                            s = s + aa;
                            work[i] = work[i] + aa;
                        }
                        aa = fabsf(crealf(A[i + j * lda]));
                        work[j + k] = s + aa;
                        i = i + 1;
                        aa = fabsf(crealf(A[i + j * lda]));
                        work[j] = work[j] + aa;
                        s = ZERO;
                        for (l = j + 1; l <= k - 1; l++) {
                            i = i + 1;
                            aa = cabsf(A[i + j * lda]);
                            s = s + aa;
                            work[l] = work[l] + aa;
                        }
                        work[j] = work[j] + s;
                    }
                    value = work[0];
                    for (i = 1; i <= n - 1; i++) {
                        temp = work[i];
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                } else {
                    for (i = k; i <= n - 1; i++) {
                        work[i] = ZERO;
                    }
                    for (j = k - 1; j >= 0; j--) {
                        s = ZERO;
                        for (i = 0; i <= j - 1; i++) {
                            aa = cabsf(A[i + j * lda]);
                            s = s + aa;
                            work[i + k] = work[i + k] + aa;
                        }
                        aa = fabsf(crealf(A[i + j * lda]));
                        s = s + aa;
                        work[i + k] = work[i + k] + s;
                        i = i + 1;
                        aa = fabsf(crealf(A[i + j * lda]));
                        work[j] = aa;
                        s = ZERO;
                        for (l = j + 1; l <= n - 1; l++) {
                            i = i + 1;
                            aa = cabsf(A[i + j * lda]);
                            s = s + aa;
                            work[l] = work[l] + aa;
                        }
                        work[j] = work[j] + s;
                    }
                    value = work[0];
                    for (i = 1; i <= n - 1; i++) {
                        temp = work[i];
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                }
            }
        } else {
            k = n / 2;
            if (noe == 1) {
                if (ilu == 0) {
                    n1 = k;
                    k = k + 1;
                    for (i = n1; i <= n - 1; i++) {
                        work[i] = ZERO;
                    }
                    for (j = 0; j <= n1 - 1; j++) {
                        s = ZERO;
                        for (i = 0; i <= k - 1; i++) {
                            aa = cabsf(A[i + j * lda]);
                            work[i + n1] = work[i + n1] + aa;
                            s = s + aa;
                        }
                        work[j] = s;
                    }
                    s = fabsf(crealf(A[0 + j * lda]));
                    for (i = 1; i <= k - 1; i++) {
                        aa = cabsf(A[i + j * lda]);
                        work[i + n1] = work[i + n1] + aa;
                        s = s + aa;
                    }
                    work[j] = work[j] + s;
                    for (j = k; j <= n - 1; j++) {
                        s = ZERO;
                        for (i = 0; i <= j - k - 1; i++) {
                            aa = cabsf(A[i + j * lda]);
                            work[i] = work[i] + aa;
                            s = s + aa;
                        }
                        aa = fabsf(crealf(A[i + j * lda]));
                        s = s + aa;
                        work[j - k] = work[j - k] + s;
                        i = i + 1;
                        s = fabsf(crealf(A[i + j * lda]));
                        for (l = j + 1; l <= n - 1; l++) {
                            i = i + 1;
                            aa = cabsf(A[i + j * lda]);
                            work[l] = work[l] + aa;
                            s = s + aa;
                        }
                        work[j] = work[j] + s;
                    }
                    value = work[0];
                    for (i = 1; i <= n - 1; i++) {
                        temp = work[i];
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                } else {
                    k = k + 1;
                    for (i = k; i <= n - 1; i++) {
                        work[i] = ZERO;
                    }
                    for (j = 0; j <= k - 2; j++) {
                        s = ZERO;
                        for (i = 0; i <= j - 1; i++) {
                            aa = cabsf(A[i + j * lda]);
                            work[i] = work[i] + aa;
                            s = s + aa;
                        }
                        aa = fabsf(crealf(A[i + j * lda]));
                        s = s + aa;
                        work[j] = s;
                        i = i + 1;
                        aa = fabsf(crealf(A[i + j * lda]));
                        s = aa;
                        for (l = k + j + 1; l <= n - 1; l++) {
                            i = i + 1;
                            aa = cabsf(A[i + j * lda]);
                            s = s + aa;
                            work[l] = work[l] + aa;
                        }
                        work[k + j] = work[k + j] + s;
                    }
                    s = ZERO;
                    for (i = 0; i <= k - 2; i++) {
                        aa = cabsf(A[i + j * lda]);
                        work[i] = work[i] + aa;
                        s = s + aa;
                    }
                    aa = fabsf(crealf(A[i + j * lda]));
                    s = s + aa;
                    work[i] = s;
                    for (j = k; j <= n - 1; j++) {
                        s = ZERO;
                        for (i = 0; i <= k - 1; i++) {
                            aa = cabsf(A[i + j * lda]);
                            work[i] = work[i] + aa;
                            s = s + aa;
                        }
                        work[j] = work[j] + s;
                    }
                    value = work[0];
                    for (i = 1; i <= n - 1; i++) {
                        temp = work[i];
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                }
            } else {
                if (ilu == 0) {
                    for (i = k; i <= n - 1; i++) {
                        work[i] = ZERO;
                    }
                    for (j = 0; j <= k - 1; j++) {
                        s = ZERO;
                        for (i = 0; i <= k - 1; i++) {
                            aa = cabsf(A[i + j * lda]);
                            work[i + k] = work[i + k] + aa;
                            s = s + aa;
                        }
                        work[j] = s;
                    }
                    aa = fabsf(crealf(A[0 + j * lda]));
                    s = aa;
                    for (i = 1; i <= k - 1; i++) {
                        aa = cabsf(A[i + j * lda]);
                        work[i + k] = work[i + k] + aa;
                        s = s + aa;
                    }
                    work[j] = work[j] + s;
                    for (j = k + 1; j <= n - 1; j++) {
                        s = ZERO;
                        for (i = 0; i <= j - 2 - k; i++) {
                            aa = cabsf(A[i + j * lda]);
                            work[i] = work[i] + aa;
                            s = s + aa;
                        }
                        aa = fabsf(crealf(A[i + j * lda]));
                        s = s + aa;
                        work[j - k - 1] = work[j - k - 1] + s;
                        i = i + 1;
                        aa = fabsf(crealf(A[i + j * lda]));
                        s = aa;
                        for (l = j + 1; l <= n - 1; l++) {
                            i = i + 1;
                            aa = cabsf(A[i + j * lda]);
                            work[l] = work[l] + aa;
                            s = s + aa;
                        }
                        work[j] = work[j] + s;
                    }
                    s = ZERO;
                    for (i = 0; i <= k - 2; i++) {
                        aa = cabsf(A[i + j * lda]);
                        work[i] = work[i] + aa;
                        s = s + aa;
                    }
                    aa = fabsf(crealf(A[i + j * lda]));
                    s = s + aa;
                    work[i] = work[i] + s;
                    value = work[0];
                    for (i = 1; i <= n - 1; i++) {
                        temp = work[i];
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                } else {
                    for (i = k; i <= n - 1; i++) {
                        work[i] = ZERO;
                    }
                    s = fabsf(crealf(A[0]));
                    for (i = 1; i <= k - 1; i++) {
                        aa = cabsf(A[i]);
                        work[i + k] = work[i + k] + aa;
                        s = s + aa;
                    }
                    work[k] = work[k] + s;
                    for (j = 1; j <= k - 1; j++) {
                        s = ZERO;
                        for (i = 0; i <= j - 2; i++) {
                            aa = cabsf(A[i + j * lda]);
                            work[i] = work[i] + aa;
                            s = s + aa;
                        }
                        aa = fabsf(crealf(A[i + j * lda]));
                        s = s + aa;
                        work[j - 1] = s;
                        i = i + 1;
                        aa = fabsf(crealf(A[i + j * lda]));
                        s = aa;
                        for (l = k + j + 1; l <= n - 1; l++) {
                            i = i + 1;
                            aa = cabsf(A[i + j * lda]);
                            s = s + aa;
                            work[l] = work[l] + aa;
                        }
                        work[k + j] = work[k + j] + s;
                    }
                    s = ZERO;
                    for (i = 0; i <= k - 2; i++) {
                        aa = cabsf(A[i + j * lda]);
                        work[i] = work[i] + aa;
                        s = s + aa;
                    }
                    aa = fabsf(crealf(A[i + j * lda]));
                    s = s + aa;
                    work[i] = s;
                    for (j = k + 1; j <= n; j++) {
                        s = ZERO;
                        for (i = 0; i <= k - 1; i++) {
                            aa = cabsf(A[i + j * lda]);
                            work[i] = work[i] + aa;
                            s = s + aa;
                        }
                        work[j - 1] = work[j - 1] + s;
                    }
                    value = work[0];
                    for (i = 1; i <= n - 1; i++) {
                        temp = work[i];
                        if (value < temp || sisnan(temp))
                            value = temp;
                    }
                }
            }
        }

    } else if ((norm[0] == 'F' || norm[0] == 'f') ||
               (norm[0] == 'E' || norm[0] == 'e')) {

        k = (n + 1) / 2;
        scale = ZERO;
        s = ONE;
        if (noe == 1) {
            if (ifm == 1) {
                if (ilu == 0) {
                    for (j = 0; j <= k - 3; j++) {
                        classq(k - j - 2, &A[k + j + 1 + j * lda], 1,
                               &scale, &s);
                    }
                    for (j = 0; j <= k - 1; j++) {
                        classq(k + j - 1, &A[0 + j * lda], 1, &scale, &s);
                    }
                    s = s + s;
                    l = k - 1;
                    for (i = 0; i <= k - 2; i++) {
                        aa = crealf(A[l]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        aa = crealf(A[l + 1]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        l = l + lda + 1;
                    }
                    aa = crealf(A[l]);
                    if (aa != ZERO) {
                        if (scale < aa) {
                            s = ONE + s * ((scale / aa) * (scale / aa));
                            scale = aa;
                        } else {
                            s = s + (aa / scale) * (aa / scale);
                        }
                    }
                } else {
                    for (j = 0; j <= k - 1; j++) {
                        classq(n - j - 1, &A[j + 1 + j * lda], 1,
                               &scale, &s);
                    }
                    for (j = 1; j <= k - 2; j++) {
                        classq(j, &A[0 + (1 + j) * lda], 1, &scale, &s);
                    }
                    s = s + s;
                    aa = crealf(A[0]);
                    if (aa != ZERO) {
                        if (scale < aa) {
                            s = ONE + s * ((scale / aa) * (scale / aa));
                            scale = aa;
                        } else {
                            s = s + (aa / scale) * (aa / scale);
                        }
                    }
                    l = lda;
                    for (i = 1; i <= k - 1; i++) {
                        aa = crealf(A[l]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        aa = crealf(A[l + 1]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        l = l + lda + 1;
                    }
                }
            } else {
                if (ilu == 0) {
                    for (j = 1; j <= k - 2; j++) {
                        classq(j, &A[0 + (k + j) * lda], 1, &scale, &s);
                    }
                    for (j = 0; j <= k - 2; j++) {
                        classq(k, &A[0 + j * lda], 1, &scale, &s);
                    }
                    for (j = 0; j <= k - 2; j++) {
                        classq(k - j - 1, &A[j + 1 + (j + k - 1) * lda], 1,
                               &scale, &s);
                    }
                    s = s + s;
                    l = 0 + k * lda - lda;
                    aa = crealf(A[l]);
                    if (aa != ZERO) {
                        if (scale < aa) {
                            s = ONE + s * ((scale / aa) * (scale / aa));
                            scale = aa;
                        } else {
                            s = s + (aa / scale) * (aa / scale);
                        }
                    }
                    l = l + lda;
                    for (j = k; j <= n - 1; j++) {
                        aa = crealf(A[l]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        aa = crealf(A[l + 1]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        l = l + lda + 1;
                    }
                } else {
                    for (j = 1; j <= k - 1; j++) {
                        classq(j, &A[0 + j * lda], 1, &scale, &s);
                    }
                    for (j = k; j <= n - 1; j++) {
                        classq(k, &A[0 + j * lda], 1, &scale, &s);
                    }
                    for (j = 0; j <= k - 3; j++) {
                        classq(k - j - 2, &A[j + 2 + j * lda], 1,
                               &scale, &s);
                    }
                    s = s + s;
                    l = 0;
                    for (i = 0; i <= k - 2; i++) {
                        aa = crealf(A[l]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        aa = crealf(A[l + 1]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        l = l + lda + 1;
                    }
                    aa = crealf(A[l]);
                    if (aa != ZERO) {
                        if (scale < aa) {
                            s = ONE + s * ((scale / aa) * (scale / aa));
                            scale = aa;
                        } else {
                            s = s + (aa / scale) * (aa / scale);
                        }
                    }
                }
            }
        } else {
            if (ifm == 1) {
                if (ilu == 0) {
                    for (j = 0; j <= k - 2; j++) {
                        classq(k - j - 1, &A[k + j + 2 + j * lda], 1,
                               &scale, &s);
                    }
                    for (j = 0; j <= k - 1; j++) {
                        classq(k + j, &A[0 + j * lda], 1, &scale, &s);
                    }
                    s = s + s;
                    l = k;
                    for (i = 0; i <= k - 1; i++) {
                        aa = crealf(A[l]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        aa = crealf(A[l + 1]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        l = l + lda + 1;
                    }
                } else {
                    for (j = 0; j <= k - 1; j++) {
                        classq(n - j - 1, &A[j + 2 + j * lda], 1,
                               &scale, &s);
                    }
                    for (j = 1; j <= k - 1; j++) {
                        classq(j, &A[0 + j * lda], 1, &scale, &s);
                    }
                    s = s + s;
                    l = 0;
                    for (i = 0; i <= k - 1; i++) {
                        aa = crealf(A[l]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        aa = crealf(A[l + 1]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        l = l + lda + 1;
                    }
                }
            } else {
                if (ilu == 0) {
                    for (j = 1; j <= k - 1; j++) {
                        classq(j, &A[0 + (k + 1 + j) * lda], 1,
                               &scale, &s);
                    }
                    for (j = 0; j <= k - 1; j++) {
                        classq(k, &A[0 + j * lda], 1, &scale, &s);
                    }
                    for (j = 0; j <= k - 2; j++) {
                        classq(k - j - 1, &A[j + 1 + (j + k) * lda], 1,
                               &scale, &s);
                    }
                    s = s + s;
                    l = 0 + k * lda;
                    aa = crealf(A[l]);
                    if (aa != ZERO) {
                        if (scale < aa) {
                            s = ONE + s * ((scale / aa) * (scale / aa));
                            scale = aa;
                        } else {
                            s = s + (aa / scale) * (aa / scale);
                        }
                    }
                    l = l + lda;
                    for (j = k + 1; j <= n - 1; j++) {
                        aa = crealf(A[l]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        aa = crealf(A[l + 1]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        l = l + lda + 1;
                    }
                    aa = crealf(A[l]);
                    if (aa != ZERO) {
                        if (scale < aa) {
                            s = ONE + s * ((scale / aa) * (scale / aa));
                            scale = aa;
                        } else {
                            s = s + (aa / scale) * (aa / scale);
                        }
                    }
                } else {
                    for (j = 1; j <= k - 1; j++) {
                        classq(j, &A[0 + (j + 1) * lda], 1, &scale, &s);
                    }
                    for (j = k + 1; j <= n; j++) {
                        classq(k, &A[0 + j * lda], 1, &scale, &s);
                    }
                    for (j = 0; j <= k - 2; j++) {
                        classq(k - j - 1, &A[j + 1 + j * lda], 1,
                               &scale, &s);
                    }
                    s = s + s;
                    l = 0;
                    aa = crealf(A[l]);
                    if (aa != ZERO) {
                        if (scale < aa) {
                            s = ONE + s * ((scale / aa) * (scale / aa));
                            scale = aa;
                        } else {
                            s = s + (aa / scale) * (aa / scale);
                        }
                    }
                    l = lda;
                    for (i = 0; i <= k - 2; i++) {
                        aa = crealf(A[l]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        aa = crealf(A[l + 1]);
                        if (aa != ZERO) {
                            if (scale < aa) {
                                s = ONE + s * ((scale / aa) * (scale / aa));
                                scale = aa;
                            } else {
                                s = s + (aa / scale) * (aa / scale);
                            }
                        }
                        l = l + lda + 1;
                    }
                    aa = crealf(A[l]);
                    if (aa != ZERO) {
                        if (scale < aa) {
                            s = ONE + s * ((scale / aa) * (scale / aa));
                            scale = aa;
                        } else {
                            s = s + (aa / scale) * (aa / scale);
                        }
                    }
                }
            }
        }
        value = scale * sqrtf(s);
    } else {
        value = ZERO;
    }

    return value;
}
