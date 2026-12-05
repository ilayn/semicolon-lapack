/**
 * @file ctfttr.c
 * @brief CTFTTR copies a triangular matrix from the rectangular full packed
 *        format (TF) to the standard full format (TR).
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>

/**
 * CTFTTR copies a triangular matrix A from rectangular full packed
 * format (TF) to standard full format (TR).
 *
 * @param[in]     transr
 *                       - `'N'`: ARF is in Normal format;
 *                       - `'C'`: ARF is in Conjugate-transpose format;
 * @param[in]     uplo
 *                       - `'U'`: A is upper triangular;
 *                       - `'L'`: A is lower triangular.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     ARF    Array of dimension `n*(n+1)/2`.
 *                       On entry, the upper or lower triangular matrix A stored in
 *                       RFP format. For a further discussion see Further Details.
 * @param[out]    A      Array of dimension `(lda,n)`.
 *                       On exit, the triangular matrix A. If `uplo='U'`, the
 *                       leading n-by-n upper triangular part of the array A contains
 *                       the upper triangular matrix, and the strictly lower
 *                       triangular part of A is not referenced. If `uplo='L'`, the
 *                       leading n-by-n lower triangular part of the array A contains
 *                       the lower triangular matrix, and the strictly upper
 *                       triangular part of A is not referenced.
 * @param[in]     lda    The leading dimension of the array A. `lda>=max(1,n)`.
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
void ctfttr(
    const char* transr,
    const char* uplo,
    const INT n,
    const c64* restrict ARF,
    c64* restrict A,
    const INT lda,
    INT* info)
{
    INT lower, nisodd, normaltransr;
    INT n1, n2, k, nt, nx2, np1x2;
    INT i, j, l, ij;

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
        *info = -6;
    }
    if (*info != 0) {
        xerbla("CTFTTR", -(*info));
        return;
    }

    if (n <= 1) {
        if (n == 1) {
            if (normaltransr) {
                A[0] = ARF[0];
            } else {
                A[0] = conjf(ARF[0]);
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
                        A[(n2 + j) + i * lda] = conjf(ARF[ij]);
                        ij++;
                    }
                    for (i = j; i <= n - 1; i++) {
                        A[i + j * lda] = ARF[ij];
                        ij++;
                    }
                }

            } else {

                ij = nt - n;
                for (j = n - 1; j >= n1; j--) {
                    for (i = 0; i <= j; i++) {
                        A[i + j * lda] = ARF[ij];
                        ij++;
                    }
                    for (l = j - n1; l <= n1 - 1; l++) {
                        A[(j - n1) + l * lda] = conjf(ARF[ij]);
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
                        A[j + i * lda] = conjf(ARF[ij]);
                        ij++;
                    }
                    for (i = n1 + j; i <= n - 1; i++) {
                        A[i + (n1 + j) * lda] = ARF[ij];
                        ij++;
                    }
                }
                for (j = n2; j <= n - 1; j++) {
                    for (i = 0; i <= n1 - 1; i++) {
                        A[j + i * lda] = conjf(ARF[ij]);
                        ij++;
                    }
                }

            } else {

                ij = 0;
                for (j = 0; j <= n1; j++) {
                    for (i = n1; i <= n - 1; i++) {
                        A[j + i * lda] = conjf(ARF[ij]);
                        ij++;
                    }
                }
                for (j = 0; j <= n1 - 1; j++) {
                    for (i = 0; i <= j; i++) {
                        A[i + j * lda] = ARF[ij];
                        ij++;
                    }
                    for (l = n2 + j; l <= n - 1; l++) {
                        A[(n2 + j) + l * lda] = conjf(ARF[ij]);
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
                        A[(k + j) + i * lda] = conjf(ARF[ij]);
                        ij++;
                    }
                    for (i = j; i <= n - 1; i++) {
                        A[i + j * lda] = ARF[ij];
                        ij++;
                    }
                }

            } else {

                ij = nt - n - 1;
                for (j = n - 1; j >= k; j--) {
                    for (i = 0; i <= j; i++) {
                        A[i + j * lda] = ARF[ij];
                        ij++;
                    }
                    for (l = j - k; l <= k - 1; l++) {
                        A[(j - k) + l * lda] = conjf(ARF[ij]);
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
                    A[i + j * lda] = ARF[ij];
                    ij++;
                }
                for (j = 0; j <= k - 2; j++) {
                    for (i = 0; i <= j; i++) {
                        A[j + i * lda] = conjf(ARF[ij]);
                        ij++;
                    }
                    for (i = k + 1 + j; i <= n - 1; i++) {
                        A[i + (k + 1 + j) * lda] = ARF[ij];
                        ij++;
                    }
                }
                for (j = k - 1; j <= n - 1; j++) {
                    for (i = 0; i <= k - 1; i++) {
                        A[j + i * lda] = conjf(ARF[ij]);
                        ij++;
                    }
                }

            } else {

                ij = 0;
                for (j = 0; j <= k; j++) {
                    for (i = k; i <= n - 1; i++) {
                        A[j + i * lda] = conjf(ARF[ij]);
                        ij++;
                    }
                }
                for (j = 0; j <= k - 2; j++) {
                    for (i = 0; i <= j; i++) {
                        A[i + j * lda] = ARF[ij];
                        ij++;
                    }
                    for (l = k + 1 + j; l <= n - 1; l++) {
                        A[(k + 1 + j) + l * lda] = conjf(ARF[ij]);
                        ij++;
                    }
                }
                for (i = 0; i <= j; i++) {
                    A[i + j * lda] = ARF[ij];
                    ij++;
                }

            }

        }

    }
}
