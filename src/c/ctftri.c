/**
 * @file ctftri.c
 * @brief CTFTRI computes the inverse of a triangular matrix stored in RFP format.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * CTFTRI computes the inverse of a triangular matrix A stored in RFP
 * format.
 *
 * This is a Level 3 BLAS version of the algorithm.
 *
 * @param[in]     transr
 *                       - `'N'`: The Normal TRANSR of RFP A is stored;
 *                       - `'C'`: The Conjugate-transpose TRANSR of RFP A is stored.
 * @param[in]     uplo
 *                       - `'U'`: A is upper triangular;
 *                       - `'L'`: A is lower triangular.
 * @param[in]     diag
 *                       - `'N'`: A is non-unit triangular;
 *                       - `'U'`: A is unit triangular.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in,out] A      Array of dimension `n*(n+1)/2`.
 *                       On entry, the triangular matrix A in RFP format. RFP format
 *                       is described by `transr`, `uplo`, and `n` as follows: if
 *                       `transr='N'` then RFP A is `(0:n,0:k-1)` when n is even;
 *                       `k=n/2`. RFP A is `(0:n-1,0:k)` when n is odd; `k=n/2`. If
 *                       `transr='C'` then RFP is the Conjugate-transpose of RFP A as
 *                       defined when `transr='N'`. The contents of RFP A are defined
 *                       by `uplo` as follows: if `uplo='U'` the RFP A contains the nt
 *                       elements of upper packed A; if `uplo='L'` the RFP A contains
 *                       the nt elements of lower packed A. The LDA of RFP A is
 *                       `(n+1)/2` when `transr='C'`. When `transr` is `'N'` the LDA is
 *                       `n+1` when n is even and n is odd. See below for further
 *                       details.
 *                       On exit, the (triangular) inverse of the original matrix, in
 *                       the same storage format.
 * @param[out]    info
 *                         - `info=0`: successful exit
 *                         - `info<0`: if `info=-i`, the i-th argument had an illegal
 *                           value
 *                         - `info>0`: if `info=i`, `A(i,i)` is exactly zero. The
 *                           triangular matrix is singular and its inverse can not be
 *                           computed.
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
 *                                -- -- --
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
 *                                   -- --
 *         02 03 04                00 33 43
 *                                      --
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
void ctftri(
    const char* transr,
    const char* uplo,
    const char* diag,
    const INT n,
    c64* restrict A,
    INT* info)
{
    const c64 cone = CMPLXF(1.0f, 0.0f);
    const c64 neg_cone = CMPLXF(-1.0f, 0.0f);

    INT lower, nisodd, normaltransr;
    INT n1, n2, k;

    *info = 0;
    normaltransr = (transr[0] == 'N' || transr[0] == 'n');
    lower = (uplo[0] == 'L' || uplo[0] == 'l');

    if (!normaltransr && !(transr[0] == 'C' || transr[0] == 'c')) {
        *info = -1;
    } else if (!lower && !(uplo[0] == 'U' || uplo[0] == 'u')) {
        *info = -2;
    } else if (!(diag[0] == 'N' || diag[0] == 'n') &&
               !(diag[0] == 'U' || diag[0] == 'u')) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    }
    if (*info != 0) {
        xerbla("CTFTRI", -(*info));
        return;
    }

    if (n == 0) {
        return;
    }

    if (n % 2 == 0) {
        k = n / 2;
        nisodd = 0;
    } else {
        nisodd = 1;
    }

    if (lower) {
        n2 = n / 2;
        n1 = n - n2;
    } else {
        n1 = n / 2;
        n2 = n - n1;
    }

    if (nisodd) {

        if (normaltransr) {

            if (lower) {

                ctrtri("L", diag, n1, A, n, info);
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            CblasNoTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            n2, n1, &neg_cone, A, n, &A[n1], n);
                ctrtri("U", diag, n2, &A[n], n, info);
                if (*info > 0) {
                    *info = *info + n1;
                }
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper,
                            CblasConjTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            n2, n1, &cone, &A[n], n, &A[n1], n);

            } else {

                ctrtri("L", diag, n1, &A[n2], n, info);
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower,
                            CblasConjTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            n1, n2, &neg_cone, &A[n2], n, A, n);
                ctrtri("U", diag, n2, &A[n1], n, info);
                if (*info > 0) {
                    *info = *info + n1;
                }
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasNoTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            n1, n2, &cone, &A[n1], n, A, n);

            }

        } else {

            if (lower) {

                ctrtri("U", diag, n1, A, n1, info);
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper,
                            CblasNoTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            n1, n2, &neg_cone, A, n1, &A[n1 * n1], n1);
                ctrtri("L", diag, n2, &A[1], n1, info);
                if (*info > 0) {
                    *info = *info + n1;
                }
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            CblasConjTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            n1, n2, &cone, &A[1], n1, &A[n1 * n1], n1);

            } else {

                ctrtri("U", diag, n1, &A[n2 * n2], n2, info);
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasConjTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            n2, n1, &neg_cone, &A[n2 * n2], n2, A, n2);
                ctrtri("L", diag, n2, &A[n1 * n2], n2, info);
                if (*info > 0) {
                    *info = *info + n1;
                }
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower,
                            CblasNoTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            n2, n1, &cone, &A[n1 * n2], n2, A, n2);

            }

        }

    } else {

        if (normaltransr) {

            if (lower) {

                ctrtri("L", diag, k, &A[1], n + 1, info);
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            CblasNoTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            k, k, &neg_cone, &A[1], n + 1, &A[k + 1], n + 1);
                ctrtri("U", diag, k, A, n + 1, info);
                if (*info > 0) {
                    *info = *info + k;
                }
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper,
                            CblasConjTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            k, k, &cone, A, n + 1, &A[k + 1], n + 1);

            } else {

                ctrtri("L", diag, k, &A[k + 1], n + 1, info);
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower,
                            CblasConjTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            k, k, &neg_cone, &A[k + 1], n + 1, A, n + 1);
                ctrtri("U", diag, k, &A[k], n + 1, info);
                if (*info > 0) {
                    *info = *info + k;
                }
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasNoTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            k, k, &cone, &A[k], n + 1, A, n + 1);

            }

        } else {

            if (lower) {

                ctrtri("U", diag, k, &A[k], k, info);
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper,
                            CblasNoTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            k, k, &neg_cone, &A[k], k, &A[k * (k + 1)], k);
                ctrtri("L", diag, k, A, k, info);
                if (*info > 0) {
                    *info = *info + k;
                }
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            CblasConjTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            k, k, &cone, A, k, &A[k * (k + 1)], k);

            } else {

                ctrtri("U", diag, k, &A[k * (k + 1)], k, info);
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasConjTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            k, k, &neg_cone, &A[k * (k + 1)], k, A, k);
                ctrtri("L", diag, k, &A[k * k], k, info);
                if (*info > 0) {
                    *info = *info + k;
                }
                if (*info > 0) {
                    return;
                }
                cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower,
                            CblasNoTrans,
                            (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit,
                            k, k, &cone, &A[k * k], k, A, k);

            }

        }

    }
}
