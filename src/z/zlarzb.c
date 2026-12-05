/**
 * @file zlarzb.c
 * @brief ZLARZB applies a block reflector or its conjugate-transpose to a
 *        general distributed matrix.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZLARZB applies a complex block reflector H or its transpose `H**H`
 * to a complex distributed M-by-N matrix C from the left or the right.
 *
 * Currently, only `storev='R'` and `direct='B'` are supported.
 *
 * @param[in]     side
 *                        - `'L'`: apply H or `H**H` from the Left
 *                        - `'R'`: apply H or `H**H` from the Right
 * @param[in]     trans
 *                        - `'N'`: apply H (No transpose)
 *                        - `'C'`: apply `H**H` (Conjugate transpose)
 * @param[in]     direct  Indicates how H is formed from a product of elementary
 *                        reflectors
 *                        - `'F'`: H = H(0) H(1) . . . H(k-1) (Forward, not supported yet)
 *                        - `'B'`: H = H(k-1) . . . H(1) H(0) (Backward)
 * @param[in]     storev  Indicates how the vectors which define the elementary
 *                        reflectors are stored:
 *                        - `'C'`: Columnwise (not supported yet)
 *                        - `'R'`: Rowwise
 * @param[in]     m       The number of rows of the matrix C.
 * @param[in]     n       The number of columns of the matrix C.
 * @param[in]     k       The order of the matrix T (= the number of elementary
 *                        reflectors whose product defines the block reflector).
 * @param[in]     l       The number of columns of the matrix V containing the
 *                        meaningful part of the Householder reflectors.
 *                        If `side='L'`, `m>=l>=0`, if `side='R'`, `n>=l>=0`.
 * @param[in]     V       Array of dimension (`ldv`, NV).
 *                        If `storev='C'`, `NV=k`; if `storev='R'`, `NV=l`.
 * @param[in]     ldv     The leading dimension of the array `V`.
 *                        If `storev='C'`, `ldv>=l`; if `storev='R'`, `ldv>=k`.
 * @param[in]     T       Array of dimension (`ldt`, `k`).
 *                        The triangular K-by-K matrix T in the representation of the
 *                        block reflector.
 * @param[in]     ldt     The leading dimension of the array `T`. `ldt>=k`.
 * @param[in,out] C       Array of dimension (`ldc`, `n`).
 *                        On entry, the M-by-N matrix C.
 *                        On exit, C is overwritten by `H*C` or `H**H*C` or `C*H` or `C*H**H`.
 * @param[in]     ldc     The leading dimension of the array `C`. `ldc>=max(1,m)`.
 * @param[out]    work    Array of dimension (`ldwork`, `k`).
 * @param[in]     ldwork  The leading dimension of the array `work`.
 *                        If `side='L'`, `ldwork>=max(1,n)`;
 *                        if `side='R'`, `ldwork>=max(1,m)`.
 */
void zlarzb(const char* side, const char* trans, const char* direct,
            const char* storev, const INT m, const INT n,
            const INT k, const INT l,
            c128* restrict V, const INT ldv,
            c128* restrict T, const INT ldt,
            c128* restrict C, const INT ldc,
            c128* restrict work, const INT ldwork)
{
    const c128 ONE = CMPLX(1.0, 0.0);
    const c128 NEG_ONE = CMPLX(-1.0, 0.0);
    INT i, j, info;
    CBLAS_TRANSPOSE transt;

    /* Quick return if possible */
    if (m <= 0 || n <= 0) return;

    /* Check for currently supported options */
    info = 0;
    if (direct[0] != 'B' && direct[0] != 'b') {
        info = -3;
    } else if (storev[0] != 'R' && storev[0] != 'r') {
        info = -4;
    }
    if (info != 0) {
        xerbla("ZLARZB", -info);
        return;
    }

    if (trans[0] == 'N' || trans[0] == 'n') {
        transt = CblasConjTrans;
    } else {
        transt = CblasNoTrans;
    }

    if (side[0] == 'L' || side[0] == 'l') {
        /*
         * Form  H * C  or  H**H * C
         *
         * W(1:n, 1:k) = C(1:k, 1:n)**H
         */
        for (j = 0; j < k; j++) {
            cblas_zcopy(n, &C[j + 0 * ldc], ldc, &work[0 + j * ldwork], 1);
        }

        /*
         * W(1:n, 1:k) = W(1:n, 1:k) +
         *               C(m-l+1:m, 1:n)**T * V(1:k, 1:l)**H
         */
        if (l > 0) {
            cblas_zgemm(CblasColMajor, CblasTrans, CblasConjTrans,
                        n, k, l, &ONE,
                        &C[(m - l) + 0 * ldc], ldc, V, ldv,
                        &ONE, work, ldwork);
        }

        /*
         * W(1:n, 1:k) = W(1:n, 1:k) * T**H  or  W(1:n, 1:k) * T
         */
        cblas_ztrmm(CblasColMajor, CblasRight, CblasLower,
                    transt, CblasNonUnit,
                    n, k, &ONE, T, ldt, work, ldwork);

        /*
         * C(1:k, 1:n) = C(1:k, 1:n) - W(1:n, 1:k)**H
         */
        for (j = 0; j < n; j++) {
            for (i = 0; i < k; i++) {
                C[i + j * ldc] -= work[j + i * ldwork];
            }
        }

        /*
         * C(m-l+1:m, 1:n) = C(m-l+1:m, 1:n) -
         *                    V(1:k, 1:l)**T * W(1:n, 1:k)**T
         */
        if (l > 0) {
            cblas_zgemm(CblasColMajor, CblasTrans, CblasTrans,
                        l, n, k, &NEG_ONE, V, ldv,
                        work, ldwork, &ONE, &C[(m - l) + 0 * ldc], ldc);
        }

    } else if (side[0] == 'R' || side[0] == 'r') {
        /*
         * Form  C * H  or  C * H**H
         *
         * W(1:m, 1:k) = C(1:m, 1:k)
         */
        for (j = 0; j < k; j++) {
            cblas_zcopy(m, &C[0 + j * ldc], 1, &work[0 + j * ldwork], 1);
        }

        /*
         * W(1:m, 1:k) = W(1:m, 1:k) +
         *               C(1:m, n-l+1:n) * V(1:k, 1:l)**H
         */
        if (l > 0) {
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                        m, k, l, &ONE,
                        &C[0 + (n - l) * ldc], ldc, V, ldv,
                        &ONE, work, ldwork);
        }

        /*
         * W(1:m, 1:k) = W(1:m, 1:k) * conjg(T)  or
         *               W(1:m, 1:k) * T**H
         */
        for (j = 0; j < k; j++) {
            zlacgv(k - j, &T[j + j * ldt], 1);
        }
        cblas_ztrmm(CblasColMajor, CblasRight, CblasLower,
                    (trans[0] == 'N' || trans[0] == 'n' ? CblasNoTrans : CblasConjTrans),
                    CblasNonUnit,
                    m, k, &ONE, T, ldt, work, ldwork);
        for (j = 0; j < k; j++) {
            zlacgv(k - j, &T[j + j * ldt], 1);
        }

        /*
         * C(1:m, 1:k) = C(1:m, 1:k) - W(1:m, 1:k)
         */
        for (j = 0; j < k; j++) {
            for (i = 0; i < m; i++) {
                C[i + j * ldc] -= work[i + j * ldwork];
            }
        }

        /*
         * C(1:m, n-l+1:n) = C(1:m, n-l+1:n) -
         *                    W(1:m, 1:k) * conjg(V(1:k, 1:l))
         */
        for (j = 0; j < l; j++) {
            zlacgv(k, &V[0 + j * ldv], 1);
        }
        if (l > 0) {
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                        m, l, k, &NEG_ONE,
                        work, ldwork, V, ldv,
                        &ONE, &C[0 + (n - l) * ldc], ldc);
        }
        for (j = 0; j < l; j++) {
            zlacgv(k, &V[0 + j * ldv], 1);
        }
    }
}
