/**
 * @file ctpttf.c
 * @brief CTPTTF copies a triangular matrix from the standard packed format
 *        (TP) to the rectangular full packed format (TF).
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>

/**
 * CTPTTF copies a triangular matrix A from standard packed format (TP)
 * to rectangular full packed format (TF).
 *
 * @param[in]     transr
 *                       - `'N'`: ARF in Normal format is wanted;
 *                       - `'C'`: ARF in Conjugate-transpose format is wanted.
 * @param[in]     uplo
 *                       - `'U'`: A is upper triangular;
 *                       - `'L'`: A is lower triangular.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     AP     Array of dimension `n*(n+1)/2`.
 *                       On entry, the upper or lower triangular matrix A, packed
 *                       columnwise in a linear array. The j-th column of A is stored
 *                       in the array AP as follows:
 *                       if `uplo='U'`, `AP[i + j*(j+1)/2] = A(i,j)` for `0<=i<=j`;
 *                       if `uplo='L'`, `AP[i + j*(2*n-j-1)/2] = A(i,j)` for
 *                       `j<=i<=n-1`.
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
void ctpttf(
    const char* transr,
    const char* uplo,
    const INT n,
    const c64* restrict AP,
    c64* restrict ARF,
    INT* info)
{
    INT lower, nisodd, normaltransr;
    INT n1, n2, k;
    INT i, j, ij;
    INT ijp, jp, lda, js;

    *info = 0;
    normaltransr = (transr[0] == 'N' || transr[0] == 'n');
    lower = (uplo[0] == 'L' || uplo[0] == 'l');
    if (!normaltransr && !(transr[0] == 'C' || transr[0] == 'c')) {
        *info = -1;
    } else if (!lower && !(uplo[0] == 'U' || uplo[0] == 'u')) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    }
    if (*info != 0) {
        xerbla("CTPTTF", -(*info));
        return;
    }

    if (n == 0) {
        return;
    }

    if (n == 1) {
        if (normaltransr) {
            ARF[0] = AP[0];
        } else {
            ARF[0] = conjf(AP[0]);
        }
        return;
    }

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
        lda = n + 1;
    } else {
        nisodd = 1;
        lda = n;
    }

    if (!normaltransr) {
        lda = (n + 1) / 2;
    }

    if (nisodd) {

        if (normaltransr) {

            if (lower) {

                ijp = 0;
                jp = 0;
                for (j = 0; j <= n2; j++) {
                    for (i = j; i <= n - 1; i++) {
                        ij = i + jp;
                        ARF[ij] = AP[ijp];
                        ijp++;
                    }
                    jp += lda;
                }
                for (i = 0; i <= n2 - 1; i++) {
                    for (j = 1 + i; j <= n2; j++) {
                        ij = i + j * lda;
                        ARF[ij] = conjf(AP[ijp]);
                        ijp++;
                    }
                }

            } else {

                ijp = 0;
                for (j = 0; j <= n1 - 1; j++) {
                    ij = n2 + j;
                    for (i = 0; i <= j; i++) {
                        ARF[ij] = conjf(AP[ijp]);
                        ijp++;
                        ij += lda;
                    }
                }
                js = 0;
                for (j = n1; j <= n - 1; j++) {
                    for (ij = js; ij <= js + j; ij++) {
                        ARF[ij] = AP[ijp];
                        ijp++;
                    }
                    js += lda;
                }

            }

        } else {

            if (lower) {

                ijp = 0;
                for (i = 0; i <= n2; i++) {
                    for (ij = i * (lda + 1); ij <= n * lda - 1; ij += lda) {
                        ARF[ij] = conjf(AP[ijp]);
                        ijp++;
                    }
                }
                js = 1;
                for (j = 0; j <= n2 - 1; j++) {
                    for (ij = js; ij <= js + n2 - j - 1; ij++) {
                        ARF[ij] = AP[ijp];
                        ijp++;
                    }
                    js += lda + 1;
                }

            } else {

                ijp = 0;
                js = n2 * lda;
                for (j = 0; j <= n1 - 1; j++) {
                    for (ij = js; ij <= js + j; ij++) {
                        ARF[ij] = AP[ijp];
                        ijp++;
                    }
                    js += lda;
                }
                for (i = 0; i <= n1; i++) {
                    for (ij = i; ij <= i + (n1 + i) * lda; ij += lda) {
                        ARF[ij] = conjf(AP[ijp]);
                        ijp++;
                    }
                }

            }

        }

    } else {

        if (normaltransr) {

            if (lower) {

                ijp = 0;
                jp = 0;
                for (j = 0; j <= k - 1; j++) {
                    for (i = j; i <= n - 1; i++) {
                        ij = 1 + i + jp;
                        ARF[ij] = AP[ijp];
                        ijp++;
                    }
                    jp += lda;
                }
                for (i = 0; i <= k - 1; i++) {
                    for (j = i; j <= k - 1; j++) {
                        ij = i + j * lda;
                        ARF[ij] = conjf(AP[ijp]);
                        ijp++;
                    }
                }

            } else {

                ijp = 0;
                for (j = 0; j <= k - 1; j++) {
                    ij = k + 1 + j;
                    for (i = 0; i <= j; i++) {
                        ARF[ij] = conjf(AP[ijp]);
                        ijp++;
                        ij += lda;
                    }
                }
                js = 0;
                for (j = k; j <= n - 1; j++) {
                    for (ij = js; ij <= js + j; ij++) {
                        ARF[ij] = AP[ijp];
                        ijp++;
                    }
                    js += lda;
                }

            }

        } else {

            if (lower) {

                ijp = 0;
                for (i = 0; i <= k - 1; i++) {
                    for (ij = i + (i + 1) * lda; ij <= (n + 1) * lda - 1; ij += lda) {
                        ARF[ij] = conjf(AP[ijp]);
                        ijp++;
                    }
                }
                js = 0;
                for (j = 0; j <= k - 1; j++) {
                    for (ij = js; ij <= js + k - j - 1; ij++) {
                        ARF[ij] = AP[ijp];
                        ijp++;
                    }
                    js += lda + 1;
                }

            } else {

                ijp = 0;
                js = (k + 1) * lda;
                for (j = 0; j <= k - 1; j++) {
                    for (ij = js; ij <= js + j; ij++) {
                        ARF[ij] = AP[ijp];
                        ijp++;
                    }
                    js += lda;
                }
                for (i = 0; i <= k - 1; i++) {
                    for (ij = i; ij <= i + (k + i) * lda; ij += lda) {
                        ARF[ij] = conjf(AP[ijp]);
                        ijp++;
                    }
                }

            }

        }

    }
}
