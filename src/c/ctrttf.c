/**
 * @file ctrttf.c
 * @brief CTRTTF copies a triangular matrix from the standard full format
 *        (TR) to the rectangular full packed format (TF).
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>

/**
 * CTRTTF copies a triangular matrix A from standard full format (TR)
 * to rectangular full packed format (TF).
 *
 * @param[in]     transr
 *                       - `'N'`: ARF in Normal mode is wanted;
 *                       - `'C'`: ARF in Conjugate Transpose mode is wanted;
 * @param[in]     uplo
 *                       - `'U'`: A is upper triangular;
 *                       - `'L'`: A is lower triangular.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     A      Array of dimension `(lda,n)`.
 *                       On entry, the triangular matrix A. If `uplo='U'`, the
 *                       leading n-by-n upper triangular part of the array A contains
 *                       the upper triangular matrix, and the strictly lower
 *                       triangular part of A is not referenced. If `uplo='L'`, the
 *                       leading n-by-n lower triangular part of the array A contains
 *                       the lower triangular matrix, and the strictly upper
 *                       triangular part of A is not referenced.
 * @param[in]     lda    The leading dimension of the matrix A. `lda>=max(1,n)`.
 * @param[out]    ARF    Array of dimension `n*(n+1)/2`.
 *                       On exit, the upper or lower triangular matrix A stored in
 *                       RFP format. For a further discussion see Further Details.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal
 *                         value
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
void ctrttf(
    const char* transr,
    const char* uplo,
    const INT n,
    const c64* restrict A,
    const INT lda,
    c64* restrict ARF,
    INT* info)
{
    INT lower, nisodd, normaltransr;
    INT i, j, k, l, n1, n2, nt, nx2, np1x2;
    INT ij;

    *info = 0;
    normaltransr = (transr[0] == 'N' || transr[0] == 'n');
    lower = (uplo[0] == 'L' || uplo[0] == 'l');
    if (!normaltransr && !(transr[0] == 'C' || transr[0] == 'c')) {
        *info = -1;
    } else if (!lower && !(uplo[0] == 'U' || uplo[0] == 'u')) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -5;
    }
    if (*info != 0) {
        xerbla("CTRTTF", -(*info));
        return;
    }

    if (n <= 1) {
        if (n == 1) {
            if (normaltransr) {
                ARF[0] = A[0];
            } else {
                ARF[0] = conjf(A[0]);
            }
        }
        return;
    }

    nt = n * (n + 1) / 2;

    if (lower) {
        n2 = n / 2;
        n1 = n - n2;
    } else {
        n1 = n / 2;
        n2 = n - n1;
    }

    if (n % 2 == 0) {
        k = n / 2;
        nisodd = 0;
        if (!lower) {
            np1x2 = n + n + 2;
        }
    } else {
        nisodd = 1;
        if (!lower) {
            nx2 = n + n;
        }
    }

    if (nisodd) {

        if (normaltransr) {

            if (lower) {

                ij = 0;
                for (j = 0; j <= n2; j++) {
                    for (i = n1; i <= n2 + j; i++) {
                        ARF[ij] = conjf(A[(n2 + j) + i * lda]);
                        ij++;
                    }
                    for (i = j; i <= n - 1; i++) {
                        ARF[ij] = A[i + j * lda];
                        ij++;
                    }
                }

            } else {

                ij = nt - n;
                for (j = n - 1; j >= n1; j--) {
                    for (i = 0; i <= j; i++) {
                        ARF[ij] = A[i + j * lda];
                        ij++;
                    }
                    for (l = j - n1; l <= n1 - 1; l++) {
                        ARF[ij] = conjf(A[(j - n1) + l * lda]);
                        ij++;
                    }
                    ij -= nx2;
                }

            }

        } else {

            if (lower) {

                ij = 0;
                for (j = 0; j <= n2 - 1; j++) {
                    for (i = 0; i <= j; i++) {
                        ARF[ij] = conjf(A[j + i * lda]);
                        ij++;
                    }
                    for (i = n1 + j; i <= n - 1; i++) {
                        ARF[ij] = A[i + (n1 + j) * lda];
                        ij++;
                    }
                }
                for (j = n2; j <= n - 1; j++) {
                    for (i = 0; i <= n1 - 1; i++) {
                        ARF[ij] = conjf(A[j + i * lda]);
                        ij++;
                    }
                }

            } else {

                ij = 0;
                for (j = 0; j <= n1; j++) {
                    for (i = n1; i <= n - 1; i++) {
                        ARF[ij] = conjf(A[j + i * lda]);
                        ij++;
                    }
                }
                for (j = 0; j <= n1 - 1; j++) {
                    for (i = 0; i <= j; i++) {
                        ARF[ij] = A[i + j * lda];
                        ij++;
                    }
                    for (l = n2 + j; l <= n - 1; l++) {
                        ARF[ij] = conjf(A[(n2 + j) + l * lda]);
                        ij++;
                    }
                }

            }

        }

    } else {

        if (normaltransr) {

            if (lower) {

                ij = 0;
                for (j = 0; j <= k - 1; j++) {
                    for (i = k; i <= k + j; i++) {
                        ARF[ij] = conjf(A[(k + j) + i * lda]);
                        ij++;
                    }
                    for (i = j; i <= n - 1; i++) {
                        ARF[ij] = A[i + j * lda];
                        ij++;
                    }
                }

            } else {

                ij = nt - n - 1;
                for (j = n - 1; j >= k; j--) {
                    for (i = 0; i <= j; i++) {
                        ARF[ij] = A[i + j * lda];
                        ij++;
                    }
                    for (l = j - k; l <= k - 1; l++) {
                        ARF[ij] = conjf(A[(j - k) + l * lda]);
                        ij++;
                    }
                    ij -= np1x2;
                }

            }

        } else {

            if (lower) {

                ij = 0;
                j = k;
                for (i = k; i <= n - 1; i++) {
                    ARF[ij] = A[i + j * lda];
                    ij++;
                }
                for (j = 0; j <= k - 2; j++) {
                    for (i = 0; i <= j; i++) {
                        ARF[ij] = conjf(A[j + i * lda]);
                        ij++;
                    }
                    for (i = k + 1 + j; i <= n - 1; i++) {
                        ARF[ij] = A[i + (k + 1 + j) * lda];
                        ij++;
                    }
                }
                for (j = k - 1; j <= n - 1; j++) {
                    for (i = 0; i <= k - 1; i++) {
                        ARF[ij] = conjf(A[j + i * lda]);
                        ij++;
                    }
                }

            } else {

                ij = 0;
                for (j = 0; j <= k; j++) {
                    for (i = k; i <= n - 1; i++) {
                        ARF[ij] = conjf(A[j + i * lda]);
                        ij++;
                    }
                }
                for (j = 0; j <= k - 2; j++) {
                    for (i = 0; i <= j; i++) {
                        ARF[ij] = A[i + j * lda];
                        ij++;
                    }
                    for (l = k + 1 + j; l <= n - 1; l++) {
                        ARF[ij] = conjf(A[(k + 1 + j) + l * lda]);
                        ij++;
                    }
                }
                for (i = 0; i <= j; i++) {
                    ARF[ij] = A[i + j * lda];
                    ij++;
                }

            }

        }

    }
}
