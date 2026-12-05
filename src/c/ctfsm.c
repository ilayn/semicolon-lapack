/**
 * @file ctfsm.c
 * @brief CTFSM solves a matrix equation (one operand is a triangular matrix in RFP format).
 */

#include "semicolon_cblas.h"
#include <complex.h>
#include "semicolon_lapack_complex_single.h"

/**
 * Level 3 BLAS like routine for A in RFP Format.
 *
 * CTFSM solves the matrix equation
 * @rst
 * .. code-block:: text
 *
 *     op( A )*X = alpha*B  or  X*op( A ) = alpha*B
 * @endrst
 * where alpha is a scalar, X and B are m by n matrices, A is a unit, or
 * non-unit, upper or lower triangular matrix and op( A ) is one of
 * @rst
 * .. code-block:: text
 *
 *     op( A ) = A   or   op( A ) = A**H.
 * @endrst
 * A is in Rectangular Full Packed (RFP) Format.
 *
 * The matrix X is overwritten on B.
 *
 * @param[in]     transr
 *                       - `'N'`: The Normal Form of RFP A is stored;
 *                       - `'C'`: The Conjugate-transpose Form of RFP A is stored.
 * @param[in]     side   On entry, `side` specifies whether op( A ) appears on the left
 *                       or right of X as follows:
 *                       - `side='L'` or `'l'`: `op( A )*X = alpha*B`.
 *                       - `side='R'` or `'r'`: `X*op( A ) = alpha*B`.
 *                       .
 *                       Unchanged on exit.
 * @param[in]     uplo   On entry, `uplo` specifies whether the RFP matrix A came from
 *                       an upper or lower triangular matrix as follows:
 *                       - `uplo='U'` or `'u'`: RFP A came from an upper triangular matrix
 *                       - `uplo='L'` or `'l'`: RFP A came from a lower triangular matrix
 *                       .
 *                       Unchanged on exit.
 * @param[in]     trans  On entry, `trans` specifies the form of op( A ) to be used
 *                       in the matrix multiplication as follows:
 *                       - `trans='N'` or `'n'`: `op( A ) = A`.
 *                       - `trans='C'` or `'c'`: `op( A ) = conjg( A' )`.
 *                       .
 *                       Unchanged on exit.
 * @param[in]     diag   On entry, `diag` specifies whether or not RFP A is unit
 *                       triangular as follows:
 *                       - `diag='U'` or `'u'`: A is assumed to be unit triangular.
 *                       - `diag='N'` or `'n'`: A is not assumed to be unit
 *                         triangular.
 *                       .
 *                       Unchanged on exit.
 * @param[in]     m      On entry, `m` specifies the number of rows of B. `m` must be at
 *                       least zero.
 *                       Unchanged on exit.
 * @param[in]     n      On entry, `n` specifies the number of columns of B. `n` must be
 *                       at least zero.
 *                       Unchanged on exit.
 * @param[in]     alpha  On entry, `alpha` specifies the scalar alpha. When alpha is
 *                       zero then A is not referenced and B need not be set before
 *                       entry.
 *                       Unchanged on exit.
 * @param[in]     A      Array of dimension (nt), nt = `n*(n+1)/2` if `side='R'` and
 *                       nt = `m*(m+1)/2` otherwise.
 *                       On entry, the matrix A in RFP Format.
 *                       RFP Format is described by `transr`, `uplo` and `n` as follows:
 *                       If `transr='N'` then RFP A is `(0:n,0:k-1)` when n is even;
 *                       `k=n/2`. RFP A is `(0:n-1,0:k)` when n is odd; `k=n/2`. If
 *                       `transr='C'` then RFP is the Conjugate-transpose of RFP A as
 *                       defined when `transr='N'`. The contents of RFP A are defined
 *                       by `uplo` as follows: If `uplo='U'` the RFP A contains the nt
 *                       elements of upper packed A either in normal or
 *                       conjugate-transpose Format. If `uplo='L'` the RFP A contains
 *                       the nt elements of lower packed A either in normal or
 *                       conjugate-transpose Format. The LDA of RFP A is `(n+1)/2` when
 *                       `transr='C'`. When `transr` is `'N'` the LDA is `n+1` when n is
 *                       even and is `n` when n is odd.
 *                       See below for further details. Unchanged on exit.
 * @param[in,out] B      Array of dimension (`ldb`, `n`).
 *                       Before entry, the leading m by n part of the array B must
 *                       contain the right-hand side matrix B, and on exit is
 *                       overwritten by the solution matrix X.
 * @param[in]     ldb    On entry, `ldb` specifies the first dimension of B as declared
 *                       in the calling (sub) program. `ldb` must be at least
 *                       `max(1,m)`.
 *                       Unchanged on exit.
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
 *         RFP A                   RFP A
 *
 *                                -- -- --
 *        03 04 05                33 43 53
 *                                   -- --
 *        13 14 15                00 44 54
 *                                      --
 *        23 24 25                10 11 55
 *
 *        33 34 35                20 21 22
 *        --
 *        00 44 45                30 31 32
 *        -- --
 *        01 11 55                40 41 42
 *        -- -- --
 *        02 12 22                50 51 52
 *
 * Now let ``transr='C'``. RFP A in both ``uplo`` cases is just the conjugate-
 * transpose of RFP A above. One therefore gets:
 *
 * .. code-block:: text
 *
 *           RFP A                   RFP A
 *
 *     -- -- -- --                -- -- -- -- -- --
 *     03 13 23 33 00 01 02    33 00 10 20 30 40 50
 *     -- -- -- -- --                -- -- -- -- --
 *     04 14 24 34 44 11 12    43 44 11 21 31 41 51
 *     -- -- -- -- -- --                -- -- -- --
 *     05 15 25 35 45 55 22    53 54 55 22 32 42 52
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
 *         RFP A                   RFP A
 *
 *                                   -- --
 *        02 03 04                00 33 43
 *                                      --
 *        12 13 14                10 11 44
 *
 *        22 23 24                20 21 22
 *        --
 *        00 33 34                30 31 32
 *        -- --
 *        01 11 44                40 41 42
 *
 * Now let ``transr='C'``. RFP A in both ``uplo`` cases is just the conjugate-
 * transpose of RFP A above. One therefore gets:
 *
 * .. code-block:: text
 *
 *           RFP A                   RFP A
 *
 *     -- -- --                   -- -- -- -- -- --
 *     02 12 22 00 01             00 10 20 30 40 50
 *     -- -- -- --                   -- -- -- -- --
 *     03 13 23 33 11             33 11 21 31 41 51
 *     -- -- -- -- --                   -- -- -- --
 *     04 14 24 34 44             43 44 22 32 42 52
 * @endrst
 */
void ctfsm(
    const char* transr,
    const char* side,
    const char* uplo,
    const char* trans,
    const char* diag,
    const INT m,
    const INT n,
    const c64 alpha,
    const c64* restrict A,
    c64* restrict B,
    const INT ldb)
{
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 NEG_CONE = CMPLXF(-1.0f, 0.0f);

    INT lower, lside, misodd, nisodd, normaltransr, notrans;
    INT m1, m2, n1, n2, k, info;

    CBLAS_DIAG cblas_siag;

    info = 0;
    normaltransr = (transr[0] == 'N' || transr[0] == 'n');
    lside = (side[0] == 'L' || side[0] == 'l');
    lower = (uplo[0] == 'L' || uplo[0] == 'l');
    notrans = (trans[0] == 'N' || trans[0] == 'n');

    if (!normaltransr && !(transr[0] == 'C' || transr[0] == 'c')) {
        info = -1;
    } else if (!lside && !(side[0] == 'R' || side[0] == 'r')) {
        info = -2;
    } else if (!lower && !(uplo[0] == 'U' || uplo[0] == 'u')) {
        info = -3;
    } else if (!notrans && !(trans[0] == 'C' || trans[0] == 'c')) {
        info = -4;
    } else if (!(diag[0] == 'N' || diag[0] == 'n') &&
               !(diag[0] == 'U' || diag[0] == 'u')) {
        info = -5;
    } else if (m < 0) {
        info = -6;
    } else if (n < 0) {
        info = -7;
    } else if (ldb < (m > 1 ? m : 1)) {
        info = -11;
    }
    if (info != 0) {
        xerbla("CTFSM ", -info);
        return;
    }

    if ((m == 0) || (n == 0)) {
        return;
    }

    if (alpha == CZERO) {
        for (INT j = 0; j < n; j++) {
            for (INT i = 0; i < m; i++) {
                B[i + j * ldb] = CZERO;
            }
        }
        return;
    }

    cblas_siag = (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit;

    if (lside) {

        if (m % 2 == 0) {
            misodd = 0;
            k = m / 2;
        } else {
            misodd = 1;
            if (lower) {
                m2 = m / 2;
                m1 = m - m2;
            } else {
                m1 = m / 2;
                m2 = m - m1;
            }
        }

        if (misodd) {

            if (normaltransr) {

                if (lower) {

                    if (notrans) {

                        if (m == 1) {
                            cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, cblas_siag,
                                        m1, n, &alpha, A, m, B, ldb);
                        } else {
                            cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, cblas_siag,
                                        m1, n, &alpha, &A[0], m, B, ldb);
                            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                        m2, n, m1, &NEG_CONE, &A[m1], m, B, ldb, &alpha, &B[m1], ldb);
                            cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, cblas_siag,
                                        m2, n, &CONE, &A[m], m, &B[m1], ldb);
                        }

                    } else {

                        if (m == 1) {
                            cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, cblas_siag,
                                        m1, n, &alpha, &A[0], m, B, ldb);
                        } else {
                            cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, cblas_siag,
                                        m2, n, &alpha, &A[m], m, &B[m1], ldb);
                            cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                        m1, n, m2, &NEG_CONE, &A[m1], m, &B[m1], ldb, &alpha, B, ldb);
                            cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, cblas_siag,
                                        m1, n, &CONE, &A[0], m, B, ldb);
                        }

                    }

                } else {

                    if (!notrans) {

                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, cblas_siag,
                                    m1, n, &alpha, &A[m2], m, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                    m2, n, m1, &NEG_CONE, &A[0], m, B, ldb, &alpha, &B[m1], ldb);
                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, cblas_siag,
                                    m2, n, &CONE, &A[m1], m, &B[m1], ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, cblas_siag,
                                    m2, n, &alpha, &A[m1], m, &B[m1], ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m1, n, m2, &NEG_CONE, &A[0], m, &B[m1], ldb, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, cblas_siag,
                                    m1, n, &CONE, &A[m2], m, B, ldb);

                    }

                }

            } else {

                if (lower) {

                    if (notrans) {

                        if (m == 1) {
                            cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, cblas_siag,
                                        m1, n, &alpha, &A[0], m1, B, ldb);
                        } else {
                            cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, cblas_siag,
                                        m1, n, &alpha, &A[0], m1, B, ldb);
                            cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                        m2, n, m1, &NEG_CONE, &A[m1 * m1], m1, B, ldb, &alpha, &B[m1], ldb);
                            cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, cblas_siag,
                                        m2, n, &CONE, &A[1], m1, &B[m1], ldb);
                        }

                    } else {

                        if (m == 1) {
                            cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, cblas_siag,
                                        m1, n, &alpha, &A[0], m1, B, ldb);
                        } else {
                            cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, cblas_siag,
                                        m2, n, &alpha, &A[1], m1, &B[m1], ldb);
                            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                        m1, n, m2, &NEG_CONE, &A[m1 * m1], m1, &B[m1], ldb, &alpha, B, ldb);
                            cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, cblas_siag,
                                        m1, n, &CONE, &A[0], m1, B, ldb);
                        }

                    }

                } else {

                    if (!notrans) {

                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, cblas_siag,
                                    m1, n, &alpha, &A[m2 * m2], m2, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m2, n, m1, &NEG_CONE, &A[0], m2, B, ldb, &alpha, &B[m1], ldb);
                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, cblas_siag,
                                    m2, n, &CONE, &A[m1 * m2], m2, &B[m1], ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, cblas_siag,
                                    m2, n, &alpha, &A[m1 * m2], m2, &B[m1], ldb);
                        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                    m1, n, m2, &NEG_CONE, &A[0], m2, &B[m1], ldb, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, cblas_siag,
                                    m1, n, &CONE, &A[m2 * m2], m2, B, ldb);

                    }

                }

            }

        } else {

            if (normaltransr) {

                if (lower) {

                    if (notrans) {

                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, cblas_siag,
                                    k, n, &alpha, &A[1], m + 1, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    k, n, k, &NEG_CONE, &A[k + 1], m + 1, B, ldb, &alpha, &B[k], ldb);
                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, cblas_siag,
                                    k, n, &CONE, &A[0], m + 1, &B[k], ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, cblas_siag,
                                    k, n, &alpha, &A[0], m + 1, &B[k], ldb);
                        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                    k, n, k, &NEG_CONE, &A[k + 1], m + 1, &B[k], ldb, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, cblas_siag,
                                    k, n, &CONE, &A[1], m + 1, B, ldb);

                    }

                } else {

                    if (!notrans) {

                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, cblas_siag,
                                    k, n, &alpha, &A[k + 1], m + 1, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                    k, n, k, &NEG_CONE, &A[0], m + 1, B, ldb, &alpha, &B[k], ldb);
                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, cblas_siag,
                                    k, n, &CONE, &A[k], m + 1, &B[k], ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, cblas_siag,
                                    k, n, &alpha, &A[k], m + 1, &B[k], ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    k, n, k, &NEG_CONE, &A[0], m + 1, &B[k], ldb, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, cblas_siag,
                                    k, n, &CONE, &A[k + 1], m + 1, B, ldb);

                    }

                }

            } else {

                if (lower) {

                    if (notrans) {

                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, cblas_siag,
                                    k, n, &alpha, &A[k], k, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                    k, n, k, &NEG_CONE, &A[k * (k + 1)], k, B, ldb, &alpha, &B[k], ldb);
                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, cblas_siag,
                                    k, n, &CONE, &A[0], k, &B[k], ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, cblas_siag,
                                    k, n, &alpha, &A[0], k, &B[k], ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    k, n, k, &NEG_CONE, &A[k * (k + 1)], k, &B[k], ldb, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, cblas_siag,
                                    k, n, &CONE, &A[k], k, B, ldb);

                    }

                } else {

                    if (!notrans) {

                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, cblas_siag,
                                    k, n, &alpha, &A[k * (k + 1)], k, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    k, n, k, &NEG_CONE, &A[0], k, B, ldb, &alpha, &B[k], ldb);
                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, cblas_siag,
                                    k, n, &CONE, &A[k * k], k, &B[k], ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, cblas_siag,
                                    k, n, &alpha, &A[k * k], k, &B[k], ldb);
                        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                    k, n, k, &NEG_CONE, &A[0], k, &B[k], ldb, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, cblas_siag,
                                    k, n, &CONE, &A[k * (k + 1)], k, B, ldb);

                    }

                }

            }

        }

    } else {

        if (n % 2 == 0) {
            nisodd = 0;
            k = n / 2;
        } else {
            nisodd = 1;
            if (lower) {
                n2 = n / 2;
                n1 = n - n2;
            } else {
                n1 = n / 2;
                n2 = n - n1;
            }
        }

        if (nisodd) {

            if (normaltransr) {

                if (lower) {

                    if (notrans) {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasConjTrans, cblas_siag,
                                    m, n2, &alpha, &A[n], n, &B[n1 * ldb], ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n1, n2, &NEG_CONE, &B[n1 * ldb], ldb, &A[n1], n, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans, cblas_siag,
                                    m, n1, &CONE, &A[0], n, B, ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasConjTrans, cblas_siag,
                                    m, n1, &alpha, &A[0], n, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                    m, n2, n1, &NEG_CONE, B, ldb, &A[n1], n, &alpha, &B[n1 * ldb], ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, cblas_siag,
                                    m, n2, &CONE, &A[n], n, &B[n1 * ldb], ldb);

                    }

                } else {

                    if (notrans) {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasConjTrans, cblas_siag,
                                    m, n1, &alpha, &A[n2], n, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n2, n1, &NEG_CONE, B, ldb, &A[0], n, &alpha, &B[n1 * ldb], ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, cblas_siag,
                                    m, n2, &CONE, &A[n1], n, &B[n1 * ldb], ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasConjTrans, cblas_siag,
                                    m, n2, &alpha, &A[n1], n, &B[n1 * ldb], ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                    m, n1, n2, &NEG_CONE, &B[n1 * ldb], ldb, &A[0], n, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans, cblas_siag,
                                    m, n1, &CONE, &A[n2], n, B, ldb);

                    }

                }

            } else {

                if (lower) {

                    if (notrans) {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans, cblas_siag,
                                    m, n2, &alpha, &A[1], n1, &B[n1 * ldb], ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                    m, n1, n2, &NEG_CONE, &B[n1 * ldb], ldb, &A[n1 * n1], n1, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasConjTrans, cblas_siag,
                                    m, n1, &CONE, &A[0], n1, B, ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, cblas_siag,
                                    m, n1, &alpha, &A[0], n1, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n2, n1, &NEG_CONE, B, ldb, &A[n1 * n1], n1, &alpha, &B[n1 * ldb], ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasConjTrans, cblas_siag,
                                    m, n2, &CONE, &A[1], n1, &B[n1 * ldb], ldb);

                    }

                } else {

                    if (notrans) {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, cblas_siag,
                                    m, n1, &alpha, &A[n2 * n2], n2, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                    m, n2, n1, &NEG_CONE, B, ldb, &A[0], n2, &alpha, &B[n1 * ldb], ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasConjTrans, cblas_siag,
                                    m, n2, &CONE, &A[n1 * n2], n2, &B[n1 * ldb], ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans, cblas_siag,
                                    m, n2, &alpha, &A[n1 * n2], n2, &B[n1 * ldb], ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n1, n2, &NEG_CONE, &B[n1 * ldb], ldb, &A[0], n2, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasConjTrans, cblas_siag,
                                    m, n1, &CONE, &A[n2 * n2], n2, B, ldb);

                    }

                }

            }

        } else {

            if (normaltransr) {

                if (lower) {

                    if (notrans) {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasConjTrans, cblas_siag,
                                    m, k, &alpha, &A[0], n + 1, &B[k * ldb], ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, k, k, &NEG_CONE, &B[k * ldb], ldb, &A[k + 1], n + 1, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans, cblas_siag,
                                    m, k, &CONE, &A[1], n + 1, B, ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasConjTrans, cblas_siag,
                                    m, k, &alpha, &A[1], n + 1, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                    m, k, k, &NEG_CONE, B, ldb, &A[k + 1], n + 1, &alpha, &B[k * ldb], ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, cblas_siag,
                                    m, k, &CONE, &A[0], n + 1, &B[k * ldb], ldb);

                    }

                } else {

                    if (notrans) {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasConjTrans, cblas_siag,
                                    m, k, &alpha, &A[k + 1], n + 1, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, k, k, &NEG_CONE, B, ldb, &A[0], n + 1, &alpha, &B[k * ldb], ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, cblas_siag,
                                    m, k, &CONE, &A[k], n + 1, &B[k * ldb], ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasConjTrans, cblas_siag,
                                    m, k, &alpha, &A[k], n + 1, &B[k * ldb], ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                    m, k, k, &NEG_CONE, &B[k * ldb], ldb, &A[0], n + 1, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans, cblas_siag,
                                    m, k, &CONE, &A[k + 1], n + 1, B, ldb);

                    }

                }

            } else {

                if (lower) {

                    if (notrans) {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans, cblas_siag,
                                    m, k, &alpha, &A[0], k, &B[k * ldb], ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                    m, k, k, &NEG_CONE, &B[k * ldb], ldb, &A[(k + 1) * k], k, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasConjTrans, cblas_siag,
                                    m, k, &CONE, &A[k], k, B, ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, cblas_siag,
                                    m, k, &alpha, &A[k], k, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, k, k, &NEG_CONE, B, ldb, &A[(k + 1) * k], k, &alpha, &B[k * ldb], ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasConjTrans, cblas_siag,
                                    m, k, &CONE, &A[0], k, &B[k * ldb], ldb);

                    }

                } else {

                    if (notrans) {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, cblas_siag,
                                    m, k, &alpha, &A[(k + 1) * k], k, B, ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                    m, k, k, &NEG_CONE, B, ldb, &A[0], k, &alpha, &B[k * ldb], ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasConjTrans, cblas_siag,
                                    m, k, &CONE, &A[k * k], k, &B[k * ldb], ldb);

                    } else {

                        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans, cblas_siag,
                                    m, k, &alpha, &A[k * k], k, &B[k * ldb], ldb);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, k, k, &NEG_CONE, &B[k * ldb], ldb, &A[0], k, &alpha, B, ldb);
                        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasConjTrans, cblas_siag,
                                    m, k, &CONE, &A[(k + 1) * k], k, B, ldb);

                    }

                }

            }

        }

    }
}
