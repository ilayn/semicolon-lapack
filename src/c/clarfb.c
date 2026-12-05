/**
 * @file clarfb.c
 * @brief CLARFB applies a complex block reflector or its conjugate transpose
 *        to a complex rectangular matrix.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CLARFB applies a complex block reflector H or its transpose H**H to a
 * complex m-by-n matrix C, from either the left or the right.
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
 *                        - `'C'`: Columnwise
 *                        - `'R'`: Rowwise
 * @param[in]     m       The number of rows of the matrix C.
 * @param[in]     n       The number of columns of the matrix C.
 * @param[in]     k       The order of the matrix T (= the number of elementary
 *                        reflectors whose product defines the block reflector).
 *                        If `side='L'`, `m>=k>=0`;
 *                        if `side='R'`, `n>=k>=0`.
 * @param[in]     V       Array of dimension
 *                        (`ldv`, `k`) if `storev='C'`,
 *                        (`ldv`, `m`) if `storev='R'` and `side='L'`,
 *                        (`ldv`, `n`) if `storev='R'` and `side='R'`.
 *                        See Further Details.
 * @param[in]     ldv     The leading dimension of the array `V`.
 *                        If `storev='C'` and `side='L'`, `ldv>=max(1,m)`;
 *                        if `storev='C'` and `side='R'`, `ldv>=max(1,n)`;
 *                        if `storev='R'`, `ldv>=k`.
 * @param[in]     T       Array of dimension (`ldt`, `k`).
 *                        The triangular k-by-k matrix T in the representation of the
 *                        block reflector.
 * @param[in]     ldt     The leading dimension of the array `T`. `ldt>=k`.
 * @param[in,out] C       Array of dimension (`ldc`, `n`).
 *                        On entry, the m-by-n matrix C.
 *                        On exit, C is overwritten by H*C or H**H*C or C*H or C*H**H.
 * @param[in]     ldc     The leading dimension of the array `C`. `ldc>=max(1,m)`.
 * @param[out]    work    Array of dimension (`ldwork`, `k`).
 * @param[in]     ldwork  The leading dimension of the array `work`.
 *                        If `side='L'`, `ldwork>=max(1,n)`;
 *                        if `side='R'`, `ldwork>=max(1,m)`.
 *
 * @par Further Details:
 * @rst
 * The shape of the matrix V and the storage of the vectors which define
 * the H(i) is best illustrated by the following example with n = 5 and
 * k = 3. The triangular part of V (including its diagonal) is not
 * referenced.
 *
 * .. code-block:: text
 *
 *     DIRECT = 'F' and STOREV = 'C':         DIRECT = 'F' and STOREV = 'R':
 *
 *                  V = (  1       )                 V = (  1 v0 v0 v0 v0 )
 *                      ( v0  1    )                     (     1 v1 v1 v1 )
 *                      ( v0 v1  1 )                     (        1 v2 v2 )
 *                      ( v0 v1 v2 )
 *                      ( v0 v1 v2 )
 *
 *     DIRECT = 'B' and STOREV = 'C':         DIRECT = 'B' and STOREV = 'R':
 *
 *                  V = ( v0 v1 v2 )                 V = ( v0 v0  1       )
 *                      ( v0 v1 v2 )                     ( v1 v1 v1  1    )
 *                      (  1 v1 v2 )                     ( v2 v2 v2 v2  1 )
 *                      (     1 v2 )
 *                      (        1 )
 * @endrst
 */
void clarfb(const char* side, const char* trans, const char* direct,
            const char* storev, const INT m, const INT n, const INT k,
            const c64* restrict V, const INT ldv,
            const c64* restrict T, const INT ldt,
            c64* restrict C, const INT ldc,
            c64* restrict work, const INT ldwork)
{
    const c64 ONE = CMPLXF(1.0f, 0.0f);
    const c64 NEG_ONE = CMPLXF(-1.0f, 0.0f);
    INT i, j;
    CBLAS_TRANSPOSE transt;

    /* Quick return if possible */
    if (m <= 0 || n <= 0) return;

    if (trans[0] == 'N' || trans[0] == 'n') {
        transt = CblasConjTrans;
    } else {
        transt = CblasNoTrans;
    }

    if (storev[0] == 'C' || storev[0] == 'c') {
        if (direct[0] == 'F' || direct[0] == 'f') {
            if (side[0] == 'L' || side[0] == 'l') {

                /* W := C**H * V = C1**H * V1 + C2**H * V2 */

                /* W := C1**H */
                for (j = 0; j < k; j++) {
                    cblas_ccopy(n, &C[j], ldc, &work[j * ldwork], 1);
                    clacgv(n, &work[j * ldwork], 1);
                }

                /* W := W * V1 */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            CblasNoTrans, CblasUnit,
                            n, k, &ONE, V, ldv, work, ldwork);

                if (m > k) {
                    /* W := W + C2**H * V2 */
                    cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                n, k, m - k, &ONE,
                                &C[k], ldc, &V[k], ldv,
                                &ONE, work, ldwork);
                }

                /* W := W * T**H or W * T */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            transt, CblasNonUnit,
                            n, k, &ONE, T, ldt, work, ldwork);

                /* C := C - V * W**H */
                if (m > k) {
                    /* C2 := C2 - V2 * W**H */
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                m - k, n, k, &NEG_ONE,
                                &V[k], ldv, work, ldwork,
                                &ONE, &C[k], ldc);
                }

                /* W := W * V1**H */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            CblasConjTrans, CblasUnit,
                            n, k, &ONE, V, ldv, work, ldwork);

                /* C1 := C1 - conj(W**H) */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < n; i++) {
                        C[j + i * ldc] -= conjf(work[i + j * ldwork]);
                    }
                }

            } else {

                /* W := C * V = C1 * V1 + C2 * V2 */

                /* W := C1 */
                for (j = 0; j < k; j++) {
                    cblas_ccopy(m, &C[j * ldc], 1, &work[j * ldwork], 1);
                }

                /* W := W * V1 */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            CblasNoTrans, CblasUnit,
                            m, k, &ONE, V, ldv, work, ldwork);

                if (n > k) {
                    /* W := W + C2 * V2 */
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                m, k, n - k, &ONE,
                                &C[k * ldc], ldc, &V[k], ldv,
                                &ONE, work, ldwork);
                }

                /* W := W * T or W * T**H */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            (trans[0] == 'N' || trans[0] == 'n' ? CblasNoTrans : CblasConjTrans),
                            CblasNonUnit,
                            m, k, &ONE, T, ldt, work, ldwork);

                /* C := C - W * V**H */
                if (n > k) {
                    /* C2 := C2 - W * V2**H */
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                m, n - k, k, &NEG_ONE,
                                work, ldwork, &V[k], ldv,
                                &ONE, &C[k * ldc], ldc);
                }

                /* W := W * V1**H */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            CblasConjTrans, CblasUnit,
                            m, k, &ONE, V, ldv, work, ldwork);

                /* C1 := C1 - W */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < m; i++) {
                        C[i + j * ldc] -= work[i + j * ldwork];
                    }
                }
            }

        } else {

            if (side[0] == 'L' || side[0] == 'l') {

                /* W := C**H * V = C1**H * V1 + C2**H * V2 */

                /* W := C2**H */
                for (j = 0; j < k; j++) {
                    cblas_ccopy(n, &C[(m - k + j)], ldc,
                                &work[j * ldwork], 1);
                    clacgv(n, &work[j * ldwork], 1);
                }

                /* W := W * V2 */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasNoTrans, CblasUnit,
                            n, k, &ONE, &V[m - k], ldv, work, ldwork);

                if (m > k) {
                    /* W := W + C1**H * V1 */
                    cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                n, k, m - k, &ONE,
                                C, ldc, V, ldv, &ONE, work, ldwork);
                }

                /* W := W * T**H or W * T */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            transt, CblasNonUnit,
                            n, k, &ONE, T, ldt, work, ldwork);

                /* C := C - V * W**H */
                if (m > k) {
                    /* C1 := C1 - V1 * W**H */
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                m - k, n, k, &NEG_ONE,
                                V, ldv, work, ldwork, &ONE, C, ldc);
                }

                /* W := W * V2**H */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasConjTrans, CblasUnit,
                            n, k, &ONE, &V[m - k], ldv, work, ldwork);

                /* C2 := C2 - conj(W**H) */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < n; i++) {
                        C[(m - k + j) + i * ldc] -= conjf(work[i + j * ldwork]);
                    }
                }

            } else {

                /* W := C * V = C1 * V1 + C2 * V2 */

                /* W := C2 */
                for (j = 0; j < k; j++) {
                    cblas_ccopy(m, &C[(n - k + j) * ldc], 1,
                                &work[j * ldwork], 1);
                }

                /* W := W * V2 */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasNoTrans, CblasUnit,
                            m, k, &ONE, &V[n - k], ldv, work, ldwork);

                if (n > k) {
                    /* W := W + C1 * V1 */
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                m, k, n - k, &ONE,
                                C, ldc, V, ldv, &ONE, work, ldwork);
                }

                /* W := W * T or W * T**H */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            (trans[0] == 'N' || trans[0] == 'n' ? CblasNoTrans : CblasConjTrans),
                            CblasNonUnit,
                            m, k, &ONE, T, ldt, work, ldwork);

                /* C := C - W * V**H */
                if (n > k) {
                    /* C1 := C1 - W * V1**H */
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                m, n - k, k, &NEG_ONE,
                                work, ldwork, V, ldv, &ONE, C, ldc);
                }

                /* W := W * V2**H */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasConjTrans, CblasUnit,
                            m, k, &ONE, &V[n - k], ldv, work, ldwork);

                /* C2 := C2 - W */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < m; i++) {
                        C[i + (n - k + j) * ldc] -= work[i + j * ldwork];
                    }
                }
            }
        }

    } else {
        /* STOREV = 'R' */
        if (direct[0] == 'F' || direct[0] == 'f') {
            if (side[0] == 'L' || side[0] == 'l') {

                /* W := C**H * V**H = C1**H * V1**H + C2**H * V2**H */

                /* W := C1**H */
                for (j = 0; j < k; j++) {
                    cblas_ccopy(n, &C[j], ldc, &work[j * ldwork], 1);
                    clacgv(n, &work[j * ldwork], 1);
                }

                /* W := W * V1**H */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasConjTrans, CblasUnit,
                            n, k, &ONE, V, ldv, work, ldwork);

                if (m > k) {
                    /* W := W + C2**H * V2**H */
                    cblas_cgemm(CblasColMajor, CblasConjTrans, CblasConjTrans,
                                n, k, m - k, &ONE,
                                &C[k], ldc, &V[k * ldv], ldv,
                                &ONE, work, ldwork);
                }

                /* W := W * T**H or W * T */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            transt, CblasNonUnit,
                            n, k, &ONE, T, ldt, work, ldwork);

                /* C := C - V**H * W**H */
                if (m > k) {
                    /* C2 := C2 - V2**H * W**H */
                    cblas_cgemm(CblasColMajor, CblasConjTrans, CblasConjTrans,
                                m - k, n, k, &NEG_ONE,
                                &V[k * ldv], ldv, work, ldwork,
                                &ONE, &C[k], ldc);
                }

                /* W := W * V1 */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasNoTrans, CblasUnit,
                            n, k, &ONE, V, ldv, work, ldwork);

                /* C1 := C1 - conj(W**H) */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < n; i++) {
                        C[j + i * ldc] -= conjf(work[i + j * ldwork]);
                    }
                }

            } else {

                /* W := C * V**H = C1 * V1**H + C2 * V2**H */

                /* W := C1 */
                for (j = 0; j < k; j++) {
                    cblas_ccopy(m, &C[j * ldc], 1, &work[j * ldwork], 1);
                }

                /* W := W * V1**H */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasConjTrans, CblasUnit,
                            m, k, &ONE, V, ldv, work, ldwork);

                if (n > k) {
                    /* W := W + C2 * V2**H */
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                m, k, n - k, &ONE,
                                &C[k * ldc], ldc, &V[k * ldv], ldv,
                                &ONE, work, ldwork);
                }

                /* W := W * T or W * T**H */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            (trans[0] == 'N' || trans[0] == 'n' ? CblasNoTrans : CblasConjTrans),
                            CblasNonUnit,
                            m, k, &ONE, T, ldt, work, ldwork);

                /* C := C - W * V */
                if (n > k) {
                    /* C2 := C2 - W * V2 */
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                m, n - k, k, &NEG_ONE,
                                work, ldwork, &V[k * ldv], ldv,
                                &ONE, &C[k * ldc], ldc);
                }

                /* W := W * V1 */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasNoTrans, CblasUnit,
                            m, k, &ONE, V, ldv, work, ldwork);

                /* C1 := C1 - W */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < m; i++) {
                        C[i + j * ldc] -= work[i + j * ldwork];
                    }
                }
            }

        } else {

            if (side[0] == 'L' || side[0] == 'l') {

                /* W := C**H * V**H = C1**H * V1**H + C2**H * V2**H */

                /* W := C2**H */
                for (j = 0; j < k; j++) {
                    cblas_ccopy(n, &C[(m - k + j)], ldc,
                                &work[j * ldwork], 1);
                    clacgv(n, &work[j * ldwork], 1);
                }

                /* W := W * V2**H */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            CblasConjTrans, CblasUnit,
                            n, k, &ONE, &V[(m - k) * ldv], ldv,
                            work, ldwork);

                if (m > k) {
                    /* W := W + C1**H * V1**H */
                    cblas_cgemm(CblasColMajor, CblasConjTrans, CblasConjTrans,
                                n, k, m - k, &ONE,
                                C, ldc, V, ldv, &ONE, work, ldwork);
                }

                /* W := W * T**H or W * T */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            transt, CblasNonUnit,
                            n, k, &ONE, T, ldt, work, ldwork);

                /* C := C - V**H * W**H */
                if (m > k) {
                    /* C1 := C1 - V1**H * W**H */
                    cblas_cgemm(CblasColMajor, CblasConjTrans, CblasConjTrans,
                                m - k, n, k, &NEG_ONE,
                                V, ldv, work, ldwork, &ONE, C, ldc);
                }

                /* W := W * V2 */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            CblasNoTrans, CblasUnit,
                            n, k, &ONE, &V[(m - k) * ldv], ldv,
                            work, ldwork);

                /* C2 := C2 - conj(W**H) */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < n; i++) {
                        C[(m - k + j) + i * ldc] -= conjf(work[i + j * ldwork]);
                    }
                }

            } else {

                /* W := C * V**H = C1 * V1**H + C2 * V2**H */

                /* W := C2 */
                for (j = 0; j < k; j++) {
                    cblas_ccopy(m, &C[(n - k + j) * ldc], 1,
                                &work[j * ldwork], 1);
                }

                /* W := W * V2**H */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            CblasConjTrans, CblasUnit,
                            m, k, &ONE, &V[(n - k) * ldv], ldv,
                            work, ldwork);

                if (n > k) {
                    /* W := W + C1 * V1**H */
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                m, k, n - k, &ONE,
                                C, ldc, V, ldv, &ONE, work, ldwork);
                }

                /* W := W * T or W * T**H */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            (trans[0] == 'N' || trans[0] == 'n' ? CblasNoTrans : CblasConjTrans),
                            CblasNonUnit,
                            m, k, &ONE, T, ldt, work, ldwork);

                /* C := C - W * V */
                if (n > k) {
                    /* C1 := C1 - W * V1 */
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                m, n - k, k, &NEG_ONE,
                                work, ldwork, V, ldv, &ONE, C, ldc);
                }

                /* W := W * V2 */
                cblas_ctrmm(CblasColMajor, CblasRight, CblasLower,
                            CblasNoTrans, CblasUnit,
                            m, k, &ONE, &V[(n - k) * ldv], ldv,
                            work, ldwork);

                /* C2 := C2 - W */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < m; i++) {
                        C[i + (n - k + j) * ldc] -= work[i + j * ldwork];
                    }
                }
            }
        }
    }
}
