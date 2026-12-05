/**
 * @file slarfb.c
 * @brief SLARFB applies a block reflector or its transpose to a general
 *        rectangular matrix.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SLARFB applies a real block reflector H or its transpose H**T to a
 * real m by n matrix C, from either the left or the right.
 *
 * @param[in]     side
 *                        - `'L'`: apply H or H**T from the Left
 *                        - `'R'`: apply H or H**T from the Right
 * @param[in]     trans
 *                        - `'N'`: apply H (No transpose)
 *                        - `'T'`: apply H**T (Transpose)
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
 *                        The matrix V. See Further Details.
 * @param[in]     ldv     The leading dimension of the array `V`.
 *                        If `storev='C'` and `side='L'`, `ldv>=max(1,m)`;
 *                        if `storev='C'` and `side='R'`, `ldv>=max(1,n)`;
 *                        if `storev='R'`, `ldv>=k`.
 * @param[in]     T       Array of dimension (`ldt`, `k`).
 *                        The triangular k by k matrix T in the representation of the
 *                        block reflector.
 * @param[in]     ldt     The leading dimension of the array `T`. `ldt>=k`.
 * @param[in,out] C       Array of dimension (`ldc`, `n`).
 *                        On entry, the m by n matrix C.
 *                        On exit, C is overwritten by H*C or H**T*C or C*H or C*H**T.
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
void slarfb(const char* side, const char* trans, const char* direct,
            const char* storev, const INT m, const INT n, const INT k,
            const f32* restrict V, const INT ldv,
            const f32* restrict T, const INT ldt,
            f32* restrict C, const INT ldc,
            f32* restrict work, const INT ldwork)
{
    const f32 ONE = 1.0f;
    const f32 NEG_ONE = -1.0f;
    INT i, j;
    CBLAS_TRANSPOSE transt;

    /* Quick return if possible */
    if (m <= 0 || n <= 0) return;

    if (trans[0] == 'N' || trans[0] == 'n') {
        transt = CblasTrans;
    } else {
        transt = CblasNoTrans;
    }

    if (storev[0] == 'C' || storev[0] == 'c') {
        if (direct[0] == 'F' || direct[0] == 'f') {
            /* Let  V =  ( V1 )    (first K rows)
             *           ( V2 )
             * where  V1  is unit lower triangular. */
            if (side[0] == 'L' || side[0] == 'l') {
                /* Form  H * C  or  H**T * C  where  C = ( C1 )
                 *                                       ( C2 )
                 *
                 * W := C**T * V  =  (C1**T * V1 + C2**T * V2)  (stored in WORK) */

                /* W := C1**T */
                for (j = 0; j < k; j++) {
                    cblas_scopy(n, &C[j], ldc, &work[j * ldwork], 1);
                }

                /* W := W * V1 */
                cblas_strmm(CblasColMajor, CblasRight, CblasLower,
                            CblasNoTrans, CblasUnit,
                            n, k, ONE, V, ldv, work, ldwork);

                if (m > k) {
                    /* W := W + C2**T * V2 */
                    cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                                n, k, m - k, ONE,
                                &C[k], ldc, &V[k], ldv,
                                ONE, work, ldwork);
                }

                /* W := W * T**T  or  W * T */
                cblas_strmm(CblasColMajor, CblasRight, CblasUpper,
                            transt, CblasNonUnit,
                            n, k, ONE, T, ldt, work, ldwork);

                /* C := C - V * W**T */
                if (m > k) {
                    /* C2 := C2 - V2 * W**T */
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                                m - k, n, k, NEG_ONE,
                                &V[k], ldv, work, ldwork,
                                ONE, &C[k], ldc);
                }

                /* W := W * V1**T */
                cblas_strmm(CblasColMajor, CblasRight, CblasLower,
                            CblasTrans, CblasUnit,
                            n, k, ONE, V, ldv, work, ldwork);

                /* C1 := C1 - W**T */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < n; i++) {
                        C[j + i * ldc] -= work[i + j * ldwork];
                    }
                }

            } else {
                /* Form  C * H  or  C * H**T  where  C = ( C1  C2 )
                 *
                 * W := C * V  =  (C1*V1 + C2*V2)  (stored in WORK) */

                /* W := C1 */
                for (j = 0; j < k; j++) {
                    cblas_scopy(m, &C[j * ldc], 1, &work[j * ldwork], 1);
                }

                /* W := W * V1 */
                cblas_strmm(CblasColMajor, CblasRight, CblasLower,
                            CblasNoTrans, CblasUnit,
                            m, k, ONE, V, ldv, work, ldwork);

                if (n > k) {
                    /* W := W + C2 * V2 */
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                m, k, n - k, ONE,
                                &C[k * ldc], ldc, &V[k], ldv,
                                ONE, work, ldwork);
                }

                /* W := W * T  or  W * T**T */
                cblas_strmm(CblasColMajor, CblasRight, CblasUpper,
                            (trans[0] == 'N' || trans[0] == 'n' ? CblasNoTrans : CblasTrans),
                            CblasNonUnit,
                            m, k, ONE, T, ldt, work, ldwork);

                /* C := C - W * V**T */
                if (n > k) {
                    /* C2 := C2 - W * V2**T */
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                                m, n - k, k, NEG_ONE,
                                work, ldwork, &V[k], ldv,
                                ONE, &C[k * ldc], ldc);
                }

                /* W := W * V1**T */
                cblas_strmm(CblasColMajor, CblasRight, CblasLower,
                            CblasTrans, CblasUnit,
                            m, k, ONE, V, ldv, work, ldwork);

                /* C1 := C1 - W */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < m; i++) {
                        C[i + j * ldc] -= work[i + j * ldwork];
                    }
                }
            }

        } else {
            /* Let  V =  ( V1 )
             *           ( V2 )    (last K rows)
             * where  V2  is unit upper triangular. */
            if (side[0] == 'L' || side[0] == 'l') {
                /* Form  H * C  or  H**T * C  where  C = ( C1 )
                 *                                       ( C2 )
                 *
                 * W := C**T * V  =  (C1**T * V1 + C2**T * V2)  (stored in WORK) */

                /* W := C2**T */
                for (j = 0; j < k; j++) {
                    cblas_scopy(n, &C[(m - k + j)], ldc,
                                &work[j * ldwork], 1);
                }

                /* W := W * V2 */
                cblas_strmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasNoTrans, CblasUnit,
                            n, k, ONE, &V[m - k], ldv, work, ldwork);

                if (m > k) {
                    /* W := W + C1**T * V1 */
                    cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                                n, k, m - k, ONE,
                                C, ldc, V, ldv, ONE, work, ldwork);
                }

                /* W := W * T**T  or  W * T */
                cblas_strmm(CblasColMajor, CblasRight, CblasLower,
                            transt, CblasNonUnit,
                            n, k, ONE, T, ldt, work, ldwork);

                /* C := C - V * W**T */
                if (m > k) {
                    /* C1 := C1 - V1 * W**T */
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                                m - k, n, k, NEG_ONE,
                                V, ldv, work, ldwork, ONE, C, ldc);
                }

                /* W := W * V2**T */
                cblas_strmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasTrans, CblasUnit,
                            n, k, ONE, &V[m - k], ldv, work, ldwork);

                /* C2 := C2 - W**T */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < n; i++) {
                        C[(m - k + j) + i * ldc] -= work[i + j * ldwork];
                    }
                }

            } else {
                /* Form  C * H  or  C * H**T  where  C = ( C1  C2 )
                 *
                 * W := C * V  =  (C1*V1 + C2*V2)  (stored in WORK) */

                /* W := C2 */
                for (j = 0; j < k; j++) {
                    cblas_scopy(m, &C[(n - k + j) * ldc], 1,
                                &work[j * ldwork], 1);
                }

                /* W := W * V2 */
                cblas_strmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasNoTrans, CblasUnit,
                            m, k, ONE, &V[n - k], ldv, work, ldwork);

                if (n > k) {
                    /* W := W + C1 * V1 */
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                m, k, n - k, ONE,
                                C, ldc, V, ldv, ONE, work, ldwork);
                }

                /* W := W * T  or  W * T**T */
                cblas_strmm(CblasColMajor, CblasRight, CblasLower,
                            (trans[0] == 'N' || trans[0] == 'n' ? CblasNoTrans : CblasTrans),
                            CblasNonUnit,
                            m, k, ONE, T, ldt, work, ldwork);

                /* C := C - W * V**T */
                if (n > k) {
                    /* C1 := C1 - W * V1**T */
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                                m, n - k, k, NEG_ONE,
                                work, ldwork, V, ldv, ONE, C, ldc);
                }

                /* W := W * V2**T */
                cblas_strmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasTrans, CblasUnit,
                            m, k, ONE, &V[n - k], ldv, work, ldwork);

                /* C2 := C2 - W */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < m; i++) {
                        C[i + (n - k + j) * ldc] -= work[i + j * ldwork];
                    }
                }
            }
        }

    } else {
        if (direct[0] == 'F' || direct[0] == 'f') {
            /* Let  V =  ( V1  V2 )    (V1: first K columns)
             * where  V1  is unit upper triangular. */
            if (side[0] == 'L' || side[0] == 'l') {
                /* Form  H * C  or  H**T * C  where  C = ( C1 )
                 *                                       ( C2 )
                 *
                 * W := C**T * V**T  =  (C1**T * V1**T + C2**T * V2**T) (stored in WORK) */

                /* W := C1**T */
                for (j = 0; j < k; j++) {
                    cblas_scopy(n, &C[j], ldc, &work[j * ldwork], 1);
                }

                /* W := W * V1**T */
                cblas_strmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasTrans, CblasUnit,
                            n, k, ONE, V, ldv, work, ldwork);

                if (m > k) {
                    /* W := W + C2**T * V2**T */
                    cblas_sgemm(CblasColMajor, CblasTrans, CblasTrans,
                                n, k, m - k, ONE,
                                &C[k], ldc, &V[k * ldv], ldv,
                                ONE, work, ldwork);
                }

                /* W := W * T**T  or  W * T */
                cblas_strmm(CblasColMajor, CblasRight, CblasUpper,
                            transt, CblasNonUnit,
                            n, k, ONE, T, ldt, work, ldwork);

                /* C := C - V**T * W**T */
                if (m > k) {
                    /* C2 := C2 - V2**T * W**T */
                    cblas_sgemm(CblasColMajor, CblasTrans, CblasTrans,
                                m - k, n, k, NEG_ONE,
                                &V[k * ldv], ldv, work, ldwork,
                                ONE, &C[k], ldc);
                }

                /* W := W * V1 */
                cblas_strmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasNoTrans, CblasUnit,
                            n, k, ONE, V, ldv, work, ldwork);

                /* C1 := C1 - W**T */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < n; i++) {
                        C[j + i * ldc] -= work[i + j * ldwork];
                    }
                }

            } else {
                /* Form  C * H  or  C * H**T  where  C = ( C1  C2 )
                 *
                 * W := C * V**T  =  (C1*V1**T + C2*V2**T)  (stored in WORK) */

                /* W := C1 */
                for (j = 0; j < k; j++) {
                    cblas_scopy(m, &C[j * ldc], 1, &work[j * ldwork], 1);
                }

                /* W := W * V1**T */
                cblas_strmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasTrans, CblasUnit,
                            m, k, ONE, V, ldv, work, ldwork);

                if (n > k) {
                    /* W := W + C2 * V2**T */
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                                m, k, n - k, ONE,
                                &C[k * ldc], ldc, &V[k * ldv], ldv,
                                ONE, work, ldwork);
                }

                /* W := W * T  or  W * T**T */
                cblas_strmm(CblasColMajor, CblasRight, CblasUpper,
                            (trans[0] == 'N' || trans[0] == 'n' ? CblasNoTrans : CblasTrans),
                            CblasNonUnit,
                            m, k, ONE, T, ldt, work, ldwork);

                /* C := C - W * V */
                if (n > k) {
                    /* C2 := C2 - W * V2 */
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                m, n - k, k, NEG_ONE,
                                work, ldwork, &V[k * ldv], ldv,
                                ONE, &C[k * ldc], ldc);
                }

                /* W := W * V1 */
                cblas_strmm(CblasColMajor, CblasRight, CblasUpper,
                            CblasNoTrans, CblasUnit,
                            m, k, ONE, V, ldv, work, ldwork);

                /* C1 := C1 - W */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < m; i++) {
                        C[i + j * ldc] -= work[i + j * ldwork];
                    }
                }
            }

        } else {
            /* Let  V =  ( V1  V2 )    (V2: last K columns)
             * where  V2  is unit lower triangular. */
            if (side[0] == 'L' || side[0] == 'l') {
                /* Form  H * C  or  H**T * C  where  C = ( C1 )
                 *                                       ( C2 )
                 *
                 * W := C**T * V**T  =  (C1**T * V1**T + C2**T * V2**T) (stored in WORK) */

                /* W := C2**T */
                for (j = 0; j < k; j++) {
                    cblas_scopy(n, &C[(m - k + j)], ldc,
                                &work[j * ldwork], 1);
                }

                /* W := W * V2**T */
                cblas_strmm(CblasColMajor, CblasRight, CblasLower,
                            CblasTrans, CblasUnit,
                            n, k, ONE, &V[(m - k) * ldv], ldv,
                            work, ldwork);

                if (m > k) {
                    /* W := W + C1**T * V1**T */
                    cblas_sgemm(CblasColMajor, CblasTrans, CblasTrans,
                                n, k, m - k, ONE,
                                C, ldc, V, ldv, ONE, work, ldwork);
                }

                /* W := W * T**T  or  W * T */
                cblas_strmm(CblasColMajor, CblasRight, CblasLower,
                            transt, CblasNonUnit,
                            n, k, ONE, T, ldt, work, ldwork);

                /* C := C - V**T * W**T */
                if (m > k) {
                    /* C1 := C1 - V1**T * W**T */
                    cblas_sgemm(CblasColMajor, CblasTrans, CblasTrans,
                                m - k, n, k, NEG_ONE,
                                V, ldv, work, ldwork, ONE, C, ldc);
                }

                /* W := W * V2 */
                cblas_strmm(CblasColMajor, CblasRight, CblasLower,
                            CblasNoTrans, CblasUnit,
                            n, k, ONE, &V[(m - k) * ldv], ldv,
                            work, ldwork);

                /* C2 := C2 - W**T */
                for (j = 0; j < k; j++) {
                    for (i = 0; i < n; i++) {
                        C[(m - k + j) + i * ldc] -= work[i + j * ldwork];
                    }
                }

            } else {
                /* Form  C * H  or  C * H'  where  C = ( C1  C2 )
                 *
                 * W := C * V**T  =  (C1*V1**T + C2*V2**T)  (stored in WORK) */

                /* W := C2 */
                for (j = 0; j < k; j++) {
                    cblas_scopy(m, &C[(n - k + j) * ldc], 1,
                                &work[j * ldwork], 1);
                }

                /* W := W * V2**T */
                cblas_strmm(CblasColMajor, CblasRight, CblasLower,
                            CblasTrans, CblasUnit,
                            m, k, ONE, &V[(n - k) * ldv], ldv,
                            work, ldwork);

                if (n > k) {
                    /* W := W + C1 * V1**T */
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                                m, k, n - k, ONE,
                                C, ldc, V, ldv, ONE, work, ldwork);
                }

                /* W := W * T  or  W * T**T */
                cblas_strmm(CblasColMajor, CblasRight, CblasLower,
                            (trans[0] == 'N' || trans[0] == 'n' ? CblasNoTrans : CblasTrans),
                            CblasNonUnit,
                            m, k, ONE, T, ldt, work, ldwork);

                /* C := C - W * V */
                if (n > k) {
                    /* C1 := C1 - W * V1 */
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                m, n - k, k, NEG_ONE,
                                work, ldwork, V, ldv, ONE, C, ldc);
                }

                /* W := W * V2 */
                cblas_strmm(CblasColMajor, CblasRight, CblasLower,
                            CblasNoTrans, CblasUnit,
                            m, k, ONE, &V[(n - k) * ldv], ldv,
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
