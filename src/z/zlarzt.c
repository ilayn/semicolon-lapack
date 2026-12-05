/**
 * @file zlarzt.c
 * @brief ZLARZT forms the triangular factor T of a block reflector H = I - V**H*T*V.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZLARZT forms the triangular factor T of a complex block reflector
 * H of order > n, which is defined as a product of k elementary
 * reflectors.
 *
 * If `direct='F'`, H = H(0) H(1) . . . H(k-1) and T is upper triangular;
 *
 * If `direct='B'`, H = H(k-1) . . . H(1) H(0) and T is lower triangular.
 *
 * If `storev='C'`, the vector which defines the elementary reflector
 * H(i) is stored in column `i` of the array `V`, and
 * @rst
 * .. code-block:: text
 *
 *     H  =  I - V * T * V**H
 * @endrst
 * If `storev='R'`, the vector which defines the elementary reflector
 * H(i) is stored in row `i` of the array `V`, and
 * @rst
 * .. code-block:: text
 *
 *     H  =  I - V**H * T * V
 * @endrst
 * Currently, only `storev='R'` and `direct='B'` are supported.
 *
 * @param[in]     direct  Specifies the order in which the elementary reflectors are
 *                        multiplied to form the block reflector:
 *                        - `'F'`: H = H(0) H(1) . . . H(k-1) (Forward, not supported yet)
 *                        - `'B'`: H = H(k-1) . . . H(1) H(0) (Backward)
 * @param[in]     storev  Specifies how the vectors which define the elementary
 *                        reflectors are stored (see also Further Details):
 *                        - `'C'`: columnwise (not supported yet)
 *                        - `'R'`: rowwise
 * @param[in]     n       The order of the block reflector H. `n>=0`.
 * @param[in]     k       The order of the triangular factor T (= the number of
 *                        elementary reflectors). `k>=1`.
 * @param[in,out] V       Array of dimension
 *                        (`ldv`, `k`) if `storev='C'`,
 *                        (`ldv`, `n`) if `storev='R'`.
 *                        The matrix V. See further details.
 * @param[in]     ldv     The leading dimension of the array `V`.
 *                        If `storev='C'`, `ldv>=max(1,n)`; if `storev='R'`, `ldv>=k`.
 * @param[in]     tau     Array of dimension (`k`).
 *                        `tau[i]` must contain the scalar factor of the elementary
 *                        reflector H(i).
 * @param[out]    T       Array of dimension (`ldt`, `k`).
 *                        The k by k triangular factor T of the block reflector.
 *                        If `direct='F'`, T is upper triangular; if `direct='B'`, T is
 *                        lower triangular. The rest of the array is not used.
 * @param[in]     ldt     The leading dimension of the array `T`. `ldt>=k`.
 *
 * @par Further Details:
 * @rst
 * The shape of the matrix V and the storage of the vectors which define
 * the H(i) is best illustrated by the following example with n = 5 and
 * k = 3. The elements equal to 1 are not stored; the corresponding
 * array elements are modified but restored on exit. The rest of the
 * array is not used.
 *
 * .. code-block:: text
 *
 *     direct = 'F' and storev = 'C':         direct = 'F' and storev = 'R':
 *
 *                                                 ______V_____
 *            ( v0 v1 v2 )                        /            \
 *            ( v0 v1 v2 )                      ( v0 v0 v0 v0 v0 . . . . 1 )
 *        V = ( v0 v1 v2 )                      ( v1 v1 v1 v1 v1 . . . 1   )
 *            ( v0 v1 v2 )                      ( v2 v2 v2 v2 v2 . . 1     )
 *            ( v0 v1 v2 )
 *               .  .  .
 *               .  .  .
 *               1  .  .
 *                  1  .
 *                     1
 *
 *     direct = 'B' and storev = 'C':         direct = 'B' and storev = 'R':
 *
 *                                                           ______V_____
 *               1                                          /            \
 *               .  1                           ( 1 . . . . v0 v0 v0 v0 v0 )
 *               .  .  1                        ( . 1 . . . v1 v1 v1 v1 v1 )
 *               .  .  .                        ( . . 1 . . v2 v2 v2 v2 v2 )
 *               .  .  .
 *            ( v0 v1 v2 )
 *            ( v0 v1 v2 )
 *        V = ( v0 v1 v2 )
 *            ( v0 v1 v2 )
 *            ( v0 v1 v2 )
 * @endrst
 */
void zlarzt(const char* direct, const char* storev,
            const INT n, const INT k,
            c128* restrict V, const INT ldv,
            const c128* restrict tau,
            c128* restrict T, const INT ldt)
{
    const c128 ZERO = CMPLX(0.0, 0.0);
    INT i, j, info;

    /* Check for currently supported options */
    info = 0;
    if (direct[0] != 'B' && direct[0] != 'b') {
        info = -1;
    } else if (storev[0] != 'R' && storev[0] != 'r') {
        info = -2;
    }
    if (info != 0) {
        xerbla("ZLARZT", -info);
        return;
    }

    for (i = k - 1; i >= 0; i--) {
        if (tau[i] == ZERO) {

            /* H(i) = I */
            for (j = i; j < k; j++) {
                T[j + i * ldt] = ZERO;
            }
        } else {

            /* General case */
            if (i < k - 1) {

                /* T(i+1:k-1, i) = -tau(i) * V(i+1:k-1, 0:n-1) * V(i, 0:n-1)**H */
                c128 neg_tau = -tau[i];
                zlacgv(n, &V[i + 0 * ldv], ldv);
                cblas_zgemv(CblasColMajor, CblasNoTrans,
                            k - 1 - i, n, &neg_tau,
                            &V[(i + 1) + 0 * ldv], ldv,
                            &V[i + 0 * ldv], ldv,
                            &ZERO, &T[(i + 1) + i * ldt], 1);
                zlacgv(n, &V[i + 0 * ldv], ldv);

                /* T(i+1:k-1, i) = T(i+1:k-1, i+1:k-1) * T(i+1:k-1, i) */
                cblas_ztrmv(CblasColMajor, CblasLower, CblasNoTrans,
                            CblasNonUnit, k - 1 - i,
                            &T[(i + 1) + (i + 1) * ldt], ldt,
                            &T[(i + 1) + i * ldt], 1);
            }
            T[i + i * ldt] = tau[i];
        }
    }
}
