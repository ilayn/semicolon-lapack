/**
 * @file ctprfb.c
 * @brief CTPRFB applies a complex "triangular-pentagonal" block reflector to a
 *        complex matrix, which is composed of two blocks.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CTPRFB applies a complex "triangular-pentagonal" block reflector H or its
 * conjugate transpose H**H to a complex matrix C, which is composed of two
 * blocks A and B, either from the left or right.
 *
 * @param[in]     side
 *                        - `'L'`: apply H or H**H from the Left
 *                        - `'R'`: apply H or H**H from the Right
 * @param[in]     trans
 *                        - `'N'`: apply H (No transpose)
 *                        - `'C'`: apply H**H (Conjugate transpose)
 * @param[in]     direct  Indicates how H is formed from a product of elementary
 *                        reflectors
 *                        - `'F'`: H = H(0) H(1) . . . H(k-1) (Forward)
 *                        - `'B'`: H = H(k-1) . . . H(1) H(0) (Backward)
 * @param[in]     storev  Indicates how the vectors which define the elementary
 *                        reflectors are stored:
 *                        - `'C'`: Columns
 *                        - `'R'`: Rows
 * @param[in]     m       The number of rows of the matrix B. `m>=0`.
 * @param[in]     n       The number of columns of the matrix B. `n>=0`.
 * @param[in]     k       The order of the matrix T, i.e. the number of elementary
 *                        reflectors whose product defines the block reflector.
 *                        `k>=0`.
 * @param[in]     l       The order of the trapezoidal part of V.
 *                        `k>=l>=0`. See Further Details.
 * @param[in]     V       Array of dimension
 *                        (`ldv`, `k`) if `storev='C'`,
 *                        (`ldv`, `m`) if `storev='R'` and `side='L'`,
 *                        (`ldv`, `n`) if `storev='R'` and `side='R'`.
 *                        The pentagonal matrix V, which contains the elementary
 *                        reflectors H(0), H(1), ..., H(k-1). See Further Details.
 * @param[in]     ldv     The leading dimension of the array `V`.
 *                        If `storev='C'` and `side='L'`, `ldv>=max(1,m)`;
 *                        if `storev='C'` and `side='R'`, `ldv>=max(1,n)`;
 *                        if `storev='R'`, `ldv>=k`.
 * @param[in]     T       Array of dimension (`ldt`, `k`).
 *                        The triangular k-by-k matrix T in the representation of the
 *                        block reflector.
 * @param[in]     ldt     The leading dimension of the array `T`. `ldt>=k`.
 * @param[in,out] A       Array of dimension
 *                        (`lda`, `n`) if `side='L'` or (`lda`, `k`) if `side='R'`.
 *                        On entry, the k-by-n or m-by-k matrix A.
 *                        On exit, A is overwritten by the corresponding block of
 *                        H*C or H**H*C or C*H or C*H**H. See Further Details.
 * @param[in]     lda     The leading dimension of the array `A`.
 *                        If `side='L'`, `lda>=max(1,k)`;
 *                        If `side='R'`, `lda>=max(1,m)`.
 * @param[in,out] B       Array of dimension (`ldb`, `n`).
 *                        On entry, the m-by-n matrix B.
 *                        On exit, B is overwritten by the corresponding block of
 *                        H*C or H**H*C or C*H or C*H**H. See Further Details.
 * @param[in]     ldb     The leading dimension of the array `B`.
 *                        `ldb>=max(1,m)`.
 * @param[out]    work    Array of dimension
 *                        (`ldwork`, `n`) if `side='L'`,
 *                        (`ldwork`, `k`) if `side='R'`.
 * @param[in]     ldwork  The leading dimension of the array `work`.
 *                        If `side='L'`, `ldwork>=k`;
 *                        if `side='R'`, `ldwork>=m`.
 *
 * @par Further Details:
 * @rst
 * The matrix C is a composite matrix formed from blocks A and B.
 * The block B is of size m-by-n; if ``side='R'``, A is of size m-by-k,
 * and if ``side='L'``, A is of size k-by-n.
 *
 * .. code-block:: text
 *
 *     If SIDE = 'R' and DIRECT = 'F', C = [A B].
 *
 *     If SIDE = 'L' and DIRECT = 'F', C = [A]
 *                                         [B].
 *
 *     If SIDE = 'R' and DIRECT = 'B', C = [B A].
 *
 *     If SIDE = 'L' and DIRECT = 'B', C = [B]
 *                                         [A].
 *
 * The pentagonal matrix V is composed of a rectangular block V1 and a
 * trapezoidal block V2. The size of the trapezoidal block is determined by
 * the parameter l, where 0<=l<=k. If l=k, the V2 block of V is triangular;
 * if l=0, there is no trapezoidal block, thus V = V1 is rectangular.
 *
 * .. code-block:: text
 *
 *     If DIRECT = 'F' and STOREV = 'C':  V = [V1]
 *                                            [V2]
 *        - V2 is upper trapezoidal (first L rows of K-by-K upper triangular)
 *
 *     If DIRECT = 'F' and STOREV = 'R':  V = [V1 V2]
 *
 *        - V2 is lower trapezoidal (first L columns of K-by-K lower triangular)
 *
 *     If DIRECT = 'B' and STOREV = 'C':  V = [V2]
 *                                            [V1]
 *        - V2 is lower trapezoidal (last L rows of K-by-K lower triangular)
 *
 *     If DIRECT = 'B' and STOREV = 'R':  V = [V2 V1]
 *
 *        - V2 is upper trapezoidal (last L columns of K-by-K upper triangular)
 *
 *     If STOREV = 'C' and SIDE = 'L', V is M-by-K with V2 L-by-K.
 *
 *     If STOREV = 'C' and SIDE = 'R', V is N-by-K with V2 L-by-K.
 *
 *     If STOREV = 'R' and SIDE = 'L', V is K-by-M with V2 K-by-L.
 *
 *     If STOREV = 'R' and SIDE = 'R', V is K-by-N with V2 K-by-L.
 * @endrst
 */
void ctprfb(const char* side, const char* trans, const char* direct,
            const char* storev, const INT m, const INT n, const INT k,
            const INT l, const c64* restrict V, const INT ldv,
            const c64* restrict T, const INT ldt,
            c64* restrict A, const INT lda,
            c64* restrict B, const INT ldb,
            c64* restrict work, const INT ldwork)
{
    const c64 ONE = CMPLXF(1.0f, 0.0f);
    const c64 ZERO = CMPLXF(0.0f, 0.0f);
    const c64 NEG_ONE = CMPLXF(-1.0f, 0.0f);
    INT i, j, mp, np, kp;
    INT left, right, forward, backward, column, row;

    if (m <= 0 || n <= 0 || k <= 0 || l < 0) return;

    if (storev[0] == 'C' || storev[0] == 'c') {
        column = 1;
        row = 0;
    } else if (storev[0] == 'R' || storev[0] == 'r') {
        column = 0;
        row = 1;
    } else {
        column = 0;
        row = 0;
    }

    if (side[0] == 'L' || side[0] == 'l') {
        left = 1;
        right = 0;
    } else if (side[0] == 'R' || side[0] == 'r') {
        left = 0;
        right = 1;
    } else {
        left = 0;
        right = 0;
    }

    if (direct[0] == 'F' || direct[0] == 'f') {
        forward = 1;
        backward = 0;
    } else if (direct[0] == 'B' || direct[0] == 'b') {
        forward = 0;
        backward = 1;
    } else {
        forward = 0;
        backward = 0;
    }

    if (column && forward && left) {
        /*
         * Let  W =  [ I ]    (K-by-K)
         *           [ V ]    (M-by-K)
         *
         * Form  H C  or  H**H C  where  C = [ A ]  (K-by-N)
         *                                   [ B ]  (M-by-N)
         *
         * H = I - W T W**H          or  H**H = I - W T**H W**H
         *
         * A = A -   T (A + V**H B)  or  A = A -   T**H (A + V**H B)
         * B = B - V T (A + V**H B)  or  B = B - V T**H (A + V**H B)
         */
        mp = (m - l) < (m - 1) ? (m - l) : (m - 1);
        kp = l < (k - 1) ? l : (k - 1);

        for (j = 0; j < n; j++) {
            for (i = 0; i < l; i++) {
                work[i + j * ldwork] = B[(m - l + i) + j * ldb];
            }
        }
        cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans,
                    CblasNonUnit, l, n, &ONE, &V[mp], ldv, work, ldwork);
        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    l, n, m - l, &ONE, V, ldv, B, ldb, &ONE, work, ldwork);
        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    k - l, n, m, &ONE, &V[kp * ldv], ldv,
                    B, ldb, &ZERO, &work[kp], ldwork);

        for (j = 0; j < n; j++) {
            for (i = 0; i < k; i++) {
                work[i + j * ldwork] = work[i + j * ldwork] + A[i + j * lda];
            }
        }

        cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper,
                    (trans[0] == 'N' || trans[0] == 'n') ? CblasNoTrans : CblasConjTrans,
                    CblasNonUnit, k, n, &ONE, T, ldt, work, ldwork);

        for (j = 0; j < n; j++) {
            for (i = 0; i < k; i++) {
                A[i + j * lda] = A[i + j * lda] - work[i + j * ldwork];
            }
        }

        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m - l, n, k, &NEG_ONE, V, ldv, work, ldwork, &ONE, B, ldb);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    l, n, k - l, &NEG_ONE, &V[mp + kp * ldv], ldv,
                    &work[kp], ldwork, &ONE, &B[mp], ldb);
        cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans,
                    CblasNonUnit, l, n, &ONE, &V[mp], ldv, work, ldwork);
        for (j = 0; j < n; j++) {
            for (i = 0; i < l; i++) {
                B[(m - l + i) + j * ldb] = B[(m - l + i) + j * ldb] - work[i + j * ldwork];
            }
        }

    } else if (column && forward && right) {
        /*
         * Let  W =  [ I ]    (K-by-K)
         *           [ V ]    (N-by-K)
         *
         * Form  C H or  C H**H  where  C = [ A B ] (A is M-by-K, B is M-by-N)
         *
         * H = I - W T W**H          or  H**H = I - W T**H W**H
         *
         * A = A - (A + B V) T      or  A = A - (A + B V) T**H
         * B = B - (A + B V) T V**H  or  B = B - (A + B V) T**H V**H
         */
        np = (n - l) < (n - 1) ? (n - l) : (n - 1);
        kp = l < (k - 1) ? l : (k - 1);

        for (j = 0; j < l; j++) {
            for (i = 0; i < m; i++) {
                work[i + j * ldwork] = B[i + (n - l + j) * ldb];
            }
        }
        cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans,
                    CblasNonUnit, m, l, &ONE, &V[np], ldv, work, ldwork);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m, l, n - l, &ONE, B, ldb, V, ldv, &ONE, work, ldwork);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m, k - l, n, &ONE, B, ldb, &V[kp * ldv], ldv,
                    &ZERO, &work[kp * ldwork], ldwork);

        for (j = 0; j < k; j++) {
            for (i = 0; i < m; i++) {
                work[i + j * ldwork] = work[i + j * ldwork] + A[i + j * lda];
            }
        }

        cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                    (trans[0] == 'N' || trans[0] == 'n') ? CblasNoTrans : CblasConjTrans,
                    CblasNonUnit, m, k, &ONE, T, ldt, work, ldwork);

        for (j = 0; j < k; j++) {
            for (i = 0; i < m; i++) {
                A[i + j * lda] = A[i + j * lda] - work[i + j * ldwork];
            }
        }

        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    m, n - l, k, &NEG_ONE, work, ldwork, V, ldv, &ONE, B, ldb);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    m, l, k - l, &NEG_ONE, &work[kp * ldwork], ldwork,
                    &V[np + kp * ldv], ldv, &ONE, &B[np * ldb], ldb);
        cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper, CblasConjTrans,
                    CblasNonUnit, m, l, &ONE, &V[np], ldv, work, ldwork);
        for (j = 0; j < l; j++) {
            for (i = 0; i < m; i++) {
                B[i + (n - l + j) * ldb] = B[i + (n - l + j) * ldb] - work[i + j * ldwork];
            }
        }

    } else if (column && backward && left) {
        /*
         * Let  W =  [ V ]    (M-by-K)
         *           [ I ]    (K-by-K)
         *
         * Form  H C  or  H**H C  where  C = [ B ]  (M-by-N)
         *                                   [ A ]  (K-by-N)
         *
         * H = I - W T W**H          or  H**H = I - W T**H W**H
         *
         * A = A -   T (A + V**H B)  or  A = A -   T**H (A + V**H B)
         * B = B - V T (A + V**H B)  or  B = B - V T**H (A + V**H B)
         */
        mp = l < (m - 1) ? l : (m - 1);
        kp = (k - l) < (k - 1) ? (k - l) : (k - 1);

        for (j = 0; j < n; j++) {
            for (i = 0; i < l; i++) {
                work[(k - l + i) + j * ldwork] = B[i + j * ldb];
            }
        }

        cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans,
                    CblasNonUnit, l, n, &ONE, &V[kp * ldv], ldv,
                    &work[kp], ldwork);
        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    l, n, m - l, &ONE, &V[mp + kp * ldv], ldv,
                    &B[mp], ldb, &ONE, &work[kp], ldwork);
        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    k - l, n, m, &ONE, V, ldv, B, ldb, &ZERO, work, ldwork);

        for (j = 0; j < n; j++) {
            for (i = 0; i < k; i++) {
                work[i + j * ldwork] = work[i + j * ldwork] + A[i + j * lda];
            }
        }

        cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower,
                    (trans[0] == 'N' || trans[0] == 'n') ? CblasNoTrans : CblasConjTrans,
                    CblasNonUnit, k, n, &ONE, T, ldt, work, ldwork);

        for (j = 0; j < n; j++) {
            for (i = 0; i < k; i++) {
                A[i + j * lda] = A[i + j * lda] - work[i + j * ldwork];
            }
        }

        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m - l, n, k, &NEG_ONE, &V[mp], ldv, work, ldwork,
                    &ONE, &B[mp], ldb);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    l, n, k - l, &NEG_ONE, V, ldv, work, ldwork, &ONE, B, ldb);
        cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans,
                    CblasNonUnit, l, n, &ONE, &V[kp * ldv], ldv,
                    &work[kp], ldwork);
        for (j = 0; j < n; j++) {
            for (i = 0; i < l; i++) {
                B[i + j * ldb] = B[i + j * ldb] - work[(k - l + i) + j * ldwork];
            }
        }

    } else if (column && backward && right) {
        /*
         * Let  W =  [ V ]    (N-by-K)
         *           [ I ]    (K-by-K)
         *
         * Form  C H  or  C H**H  where  C = [ B A ] (B is M-by-N, A is M-by-K)
         *
         * H = I - W T W**H          or  H**H = I - W T**H W**H
         *
         * A = A - (A + B V) T      or  A = A - (A + B V) T**H
         * B = B - (A + B V) T V**H  or  B = B - (A + B V) T**H V**H
         */
        np = l < (n - 1) ? l : (n - 1);
        kp = (k - l) < (k - 1) ? (k - l) : (k - 1);

        for (j = 0; j < l; j++) {
            for (i = 0; i < m; i++) {
                work[i + (k - l + j) * ldwork] = B[i + j * ldb];
            }
        }
        cblas_ctrmm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans,
                    CblasNonUnit, m, l, &ONE, &V[kp * ldv], ldv,
                    &work[kp * ldwork], ldwork);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m, l, n - l, &ONE, &B[np * ldb], ldb,
                    &V[np + kp * ldv], ldv, &ONE, &work[kp * ldwork], ldwork);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m, k - l, n, &ONE, B, ldb, V, ldv, &ZERO, work, ldwork);

        for (j = 0; j < k; j++) {
            for (i = 0; i < m; i++) {
                work[i + j * ldwork] = work[i + j * ldwork] + A[i + j * lda];
            }
        }

        cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                    (trans[0] == 'N' || trans[0] == 'n') ? CblasNoTrans : CblasConjTrans,
                    CblasNonUnit, m, k, &ONE, T, ldt, work, ldwork);

        for (j = 0; j < k; j++) {
            for (i = 0; i < m; i++) {
                A[i + j * lda] = A[i + j * lda] - work[i + j * ldwork];
            }
        }

        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    m, n - l, k, &NEG_ONE, work, ldwork, &V[np], ldv,
                    &ONE, &B[np * ldb], ldb);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    m, l, k - l, &NEG_ONE, work, ldwork, V, ldv, &ONE, B, ldb);
        cblas_ctrmm(CblasColMajor, CblasRight, CblasLower, CblasConjTrans,
                    CblasNonUnit, m, l, &ONE, &V[kp * ldv], ldv,
                    &work[kp * ldwork], ldwork);
        for (j = 0; j < l; j++) {
            for (i = 0; i < m; i++) {
                B[i + j * ldb] = B[i + j * ldb] - work[i + (k - l + j) * ldwork];
            }
        }

    } else if (row && forward && left) {
        /*
         * Let  W =  [ I V ] ( I is K-by-K, V is K-by-M )
         *
         * Form  H C  or  H**H C  where  C = [ A ]  (K-by-N)
         *                                   [ B ]  (M-by-N)
         *
         * H = I - W**H T W          or  H**H = I - W**H T**H W
         *
         * A = A -     T (A + V B)  or  A = A -     T**H (A + V B)
         * B = B - V**H T (A + V B)  or  B = B - V**H T**H (A + V B)
         */
        mp = (m - l) < (m - 1) ? (m - l) : (m - 1);
        kp = l < (k - 1) ? l : (k - 1);

        for (j = 0; j < n; j++) {
            for (i = 0; i < l; i++) {
                work[i + j * ldwork] = B[(m - l + i) + j * ldb];
            }
        }
        cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans,
                    CblasNonUnit, l, n, &ONE, &V[mp * ldv], ldv, work, ldwork);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    l, n, m - l, &ONE, V, ldv, B, ldb, &ONE, work, ldwork);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    k - l, n, m, &ONE, &V[kp], ldv, B, ldb,
                    &ZERO, &work[kp], ldwork);

        for (j = 0; j < n; j++) {
            for (i = 0; i < k; i++) {
                work[i + j * ldwork] = work[i + j * ldwork] + A[i + j * lda];
            }
        }

        cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper,
                    (trans[0] == 'N' || trans[0] == 'n') ? CblasNoTrans : CblasConjTrans,
                    CblasNonUnit, k, n, &ONE, T, ldt, work, ldwork);

        for (j = 0; j < n; j++) {
            for (i = 0; i < k; i++) {
                A[i + j * lda] = A[i + j * lda] - work[i + j * ldwork];
            }
        }

        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    m - l, n, k, &NEG_ONE, V, ldv, work, ldwork, &ONE, B, ldb);
        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    l, n, k - l, &NEG_ONE, &V[kp + mp * ldv], ldv,
                    &work[kp], ldwork, &ONE, &B[mp], ldb);
        cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans,
                    CblasNonUnit, l, n, &ONE, &V[mp * ldv], ldv, work, ldwork);
        for (j = 0; j < n; j++) {
            for (i = 0; i < l; i++) {
                B[(m - l + i) + j * ldb] = B[(m - l + i) + j * ldb] - work[i + j * ldwork];
            }
        }

    } else if (row && forward && right) {
        /*
         * Let  W =  [ I V ] ( I is K-by-K, V is K-by-N )
         *
         * Form  C H  or  C H**H  where  C = [ A B ] (A is M-by-K, B is M-by-N)
         *
         * H = I - W**H T W            or  H**H = I - W**H T**H W
         *
         * A = A - (A + B V**H) T      or  A = A - (A + B V**H) T**H
         * B = B - (A + B V**H) T V    or  B = B - (A + B V**H) T**H V
         */
        np = (n - l) < (n - 1) ? (n - l) : (n - 1);
        kp = l < (k - 1) ? l : (k - 1);

        for (j = 0; j < l; j++) {
            for (i = 0; i < m; i++) {
                work[i + j * ldwork] = B[i + (n - l + j) * ldb];
            }
        }
        cblas_ctrmm(CblasColMajor, CblasRight, CblasLower, CblasConjTrans,
                    CblasNonUnit, m, l, &ONE, &V[np * ldv], ldv, work, ldwork);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    m, l, n - l, &ONE, B, ldb, V, ldv, &ONE, work, ldwork);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    m, k - l, n, &ONE, B, ldb, &V[kp], ldv,
                    &ZERO, &work[kp * ldwork], ldwork);

        for (j = 0; j < k; j++) {
            for (i = 0; i < m; i++) {
                work[i + j * ldwork] = work[i + j * ldwork] + A[i + j * lda];
            }
        }

        cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                    (trans[0] == 'N' || trans[0] == 'n') ? CblasNoTrans : CblasConjTrans,
                    CblasNonUnit, m, k, &ONE, T, ldt, work, ldwork);

        for (j = 0; j < k; j++) {
            for (i = 0; i < m; i++) {
                A[i + j * lda] = A[i + j * lda] - work[i + j * ldwork];
            }
        }

        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m, n - l, k, &NEG_ONE, work, ldwork, V, ldv, &ONE, B, ldb);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m, l, k - l, &NEG_ONE, &work[kp * ldwork], ldwork,
                    &V[kp + np * ldv], ldv, &ONE, &B[np * ldb], ldb);
        cblas_ctrmm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans,
                    CblasNonUnit, m, l, &ONE, &V[np * ldv], ldv, work, ldwork);
        for (j = 0; j < l; j++) {
            for (i = 0; i < m; i++) {
                B[i + (n - l + j) * ldb] = B[i + (n - l + j) * ldb] - work[i + j * ldwork];
            }
        }

    } else if (row && backward && left) {
        /*
         * Let  W =  [ V I ] ( I is K-by-K, V is K-by-M )
         *
         * Form  H C  or  H**H C  where  C = [ B ]  (M-by-N)
         *                                   [ A ]  (K-by-N)
         *
         * H = I - W**H T W          or  H**H = I - W**H T**H W
         *
         * A = A -     T (A + V B)  or  A = A -     T**H (A + V B)
         * B = B - V**H T (A + V B)  or  B = B - V**H T**H (A + V B)
         */
        mp = l < (m - 1) ? l : (m - 1);
        kp = (k - l) < (k - 1) ? (k - l) : (k - 1);

        for (j = 0; j < n; j++) {
            for (i = 0; i < l; i++) {
                work[(k - l + i) + j * ldwork] = B[i + j * ldb];
            }
        }
        cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans,
                    CblasNonUnit, l, n, &ONE, &V[kp], ldv,
                    &work[kp], ldwork);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    l, n, m - l, &ONE, &V[kp + mp * ldv], ldv,
                    &B[mp], ldb, &ONE, &work[kp], ldwork);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    k - l, n, m, &ONE, V, ldv, B, ldb, &ZERO, work, ldwork);

        for (j = 0; j < n; j++) {
            for (i = 0; i < k; i++) {
                work[i + j * ldwork] = work[i + j * ldwork] + A[i + j * lda];
            }
        }

        cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower,
                    (trans[0] == 'N' || trans[0] == 'n') ? CblasNoTrans : CblasConjTrans,
                    CblasNonUnit, k, n, &ONE, T, ldt, work, ldwork);

        for (j = 0; j < n; j++) {
            for (i = 0; i < k; i++) {
                A[i + j * lda] = A[i + j * lda] - work[i + j * ldwork];
            }
        }

        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    m - l, n, k, &NEG_ONE, &V[mp * ldv], ldv, work, ldwork,
                    &ONE, &B[mp], ldb);
        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    l, n, k - l, &NEG_ONE, V, ldv, work, ldwork, &ONE, B, ldb);
        cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans,
                    CblasNonUnit, l, n, &ONE, &V[kp], ldv,
                    &work[kp], ldwork);
        for (j = 0; j < n; j++) {
            for (i = 0; i < l; i++) {
                B[i + j * ldb] = B[i + j * ldb] - work[(k - l + i) + j * ldwork];
            }
        }

    } else if (row && backward && right) {
        /*
         * Let  W =  [ V I ] ( I is K-by-K, V is K-by-N )
         *
         * Form  C H  or  C H**H  where  C = [ B A ] (A is M-by-K, B is M-by-N)
         *
         * H = I - W**H T W            or  H**H = I - W**H T**H W
         *
         * A = A - (A + B V**H) T      or  A = A - (A + B V**H) T**H
         * B = B - (A + B V**H) T V    or  B = B - (A + B V**H) T**H V
         */
        np = l < (n - 1) ? l : (n - 1);
        kp = (k - l) < (k - 1) ? (k - l) : (k - 1);

        for (j = 0; j < l; j++) {
            for (i = 0; i < m; i++) {
                work[i + (k - l + j) * ldwork] = B[i + j * ldb];
            }
        }
        cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper, CblasConjTrans,
                    CblasNonUnit, m, l, &ONE, &V[kp], ldv,
                    &work[kp * ldwork], ldwork);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    m, l, n - l, &ONE, &B[np * ldb], ldb,
                    &V[kp + np * ldv], ldv, &ONE, &work[kp * ldwork], ldwork);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    m, k - l, n, &ONE, B, ldb, V, ldv, &ZERO, work, ldwork);

        for (j = 0; j < k; j++) {
            for (i = 0; i < m; i++) {
                work[i + j * ldwork] = work[i + j * ldwork] + A[i + j * lda];
            }
        }

        cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                    (trans[0] == 'N' || trans[0] == 'n') ? CblasNoTrans : CblasConjTrans,
                    CblasNonUnit, m, k, &ONE, T, ldt, work, ldwork);

        for (j = 0; j < k; j++) {
            for (i = 0; i < m; i++) {
                A[i + j * lda] = A[i + j * lda] - work[i + j * ldwork];
            }
        }

        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m, n - l, k, &NEG_ONE, work, ldwork, &V[np * ldv], ldv,
                    &ONE, &B[np * ldb], ldb);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m, l, k - l, &NEG_ONE, work, ldwork, V, ldv, &ONE, B, ldb);
        cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans,
                    CblasNonUnit, m, l, &ONE, &V[kp], ldv,
                    &work[kp * ldwork], ldwork);
        for (j = 0; j < l; j++) {
            for (i = 0; i < m; i++) {
                B[i + j * ldb] = B[i + j * ldb] - work[i + (k - l + j) * ldwork];
            }
        }
    }
}
