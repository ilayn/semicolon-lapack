/**
 * @file ztpmqrt.c
 * @brief ZTPMQRT applies a complex orthogonal matrix Q obtained from a
 *        "triangular-pentagonal" complex block reflector H to a general
 *        complex matrix C, which consists of two blocks A and B.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZTPMQRT applies a complex orthogonal matrix Q obtained from a
 * "triangular-pentagonal" complex block reflector H to a general
 * complex matrix C, which consists of two blocks A and B.
 *
 * @param[in]     side
 *                        - `'L'`: apply Q or Q**H from the Left;
 *                        - `'R'`: apply Q or Q**H from the Right.
 * @param[in]     trans
 *                        - `'N'`: No transpose, apply Q;
 *                        - `'C'`: Conjugate transpose, apply Q**H.
 * @param[in]     m       The number of rows of the matrix B. `m>=0`.
 * @param[in]     n       The number of columns of the matrix B. `n>=0`.
 * @param[in]     k       The number of elementary reflectors whose product defines
 *                        the matrix Q.
 * @param[in]     l       The order of the trapezoidal part of V.
 *                        `k>=l>=0`. See Further Details.
 * @param[in]     nb      The block size used for the storage of T. `k>=nb>=1`.
 *                        This must be the same value of `nb` used to generate T
 *                        in ZTPQRT.
 * @param[in]     V       Array of dimension (`ldv`, `k`).
 *                        Column i must contain the vector which defines the
 *                        elementary reflector H(i), for i = 0,1,...,k-1, as returned by
 *                        ZTPQRT in B. See Further Details.
 * @param[in]     ldv     The leading dimension of the array `V`.
 *                        If `side='L'`, `ldv>=max(1,m)`;
 *                        if `side='R'`, `ldv>=max(1,n)`.
 * @param[in]     T       Array of dimension (`ldt`, `k`).
 *                        The upper triangular factors of the block reflectors
 *                        as returned by ZTPQRT, stored as a nb-by-k matrix.
 * @param[in]     ldt     The leading dimension of the array `T`. `ldt>=nb`.
 * @param[in,out] A       Array of dimension
 *                        (`lda`, `n`) if `side='L'` or
 *                        (`lda`, `k`) if `side='R'`.
 *                        On entry, the k-by-n or m-by-k matrix A.
 *                        On exit, A is overwritten by the corresponding block of
 *                        Q*C or Q**H*C or C*Q or C*Q**H. See Further Details.
 * @param[in]     lda     The leading dimension of the array `A`.
 *                        If `side='L'`, `lda>=max(1,k)`;
 *                        If `side='R'`, `lda>=max(1,m)`.
 * @param[in,out] B       Array of dimension (`ldb`, `n`).
 *                        On entry, the m-by-n matrix B.
 *                        On exit, B is overwritten by the corresponding block of
 *                        Q*C or Q**H*C or C*Q or C*Q**H. See Further Details.
 * @param[in]     ldb     The leading dimension of the array `B`.
 *                        `ldb>=max(1,m)`.
 * @param[out]    work    Array of dimension `n*nb` if `side='L'`, or `m*nb` if
 *                        `side='R'`.
 * @param[out]    info
 *                        - `info=0`: successful exit
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The columns of the pentagonal matrix V contain the elementary reflectors
 * H(0), H(1), ..., H(k-1); V is composed of a rectangular block V1 and a
 * trapezoidal block V2:
 *
 * .. code-block:: text
 *
 *     V = [V1]
 *         [V2].
 *
 * The size of the trapezoidal block V2 is determined by the parameter l,
 * where 0 <= l <= k; V2 is upper trapezoidal, consisting of the first l
 * rows of a k-by-k upper triangular matrix. If l=k, V2 is upper triangular;
 * if l=0, there is no trapezoidal block, hence V = V1 is rectangular.
 *
 * .. code-block:: text
 *
 *     If SIDE = 'L':  C = [A]  where A is K-by-N,  B is M-by-N and V is M-by-K.
 *                         [B]
 *
 *     If SIDE = 'R':  C = [A B]  where A is M-by-K, B is M-by-N and V is N-by-K.
 *
 * The complex orthogonal matrix Q is formed from V and T.
 *
 * If ``trans='N'`` and ``side='L'``, C is on exit replaced with Q * C.
 *
 * If ``trans='C'`` and ``side='L'``, C is on exit replaced with Q**H * C.
 *
 * If ``trans='N'`` and ``side='R'``, C is on exit replaced with C * Q.
 *
 * If ``trans='C'`` and ``side='R'``, C is on exit replaced with C * Q**H.
 * @endrst
 */
void ztpmqrt(const char* side, const char* trans, const INT m, const INT n,
             const INT k, const INT l, const INT nb,
             const c128* restrict V, const INT ldv,
             const c128* restrict T, const INT ldt,
             c128* restrict A, const INT lda,
             c128* restrict B, const INT ldb,
             c128* restrict work, INT* info)
{
    INT left, right, tran, notran;
    INT i, ib, mb, lb, kf, ldaq, ldvq;

    *info = 0;
    left = (side[0] == 'L' || side[0] == 'l');
    right = (side[0] == 'R' || side[0] == 'r');
    tran = (trans[0] == 'C' || trans[0] == 'c');
    notran = (trans[0] == 'N' || trans[0] == 'n');

    if (left) {
        ldvq = (m > 1) ? m : 1;
        ldaq = (k > 1) ? k : 1;
    } else if (right) {
        ldvq = (n > 1) ? n : 1;
        ldaq = (m > 1) ? m : 1;
    } else {
        ldvq = 1;
        ldaq = 1;
    }

    if (!left && !right) {
        *info = -1;
    } else if (!tran && !notran) {
        *info = -2;
    } else if (m < 0) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (k < 0) {
        *info = -5;
    } else if (l < 0 || l > k) {
        *info = -6;
    } else if (nb < 1 || (nb > k && k > 0)) {
        *info = -7;
    } else if (ldv < ldvq) {
        *info = -9;
    } else if (ldt < nb) {
        *info = -11;
    } else if (lda < ldaq) {
        *info = -13;
    } else if (ldb < ((m > 1) ? m : 1)) {
        *info = -15;
    }

    if (*info != 0) {
        xerbla("ZTPMQRT", -(*info));
        return;
    }

    if (m == 0 || n == 0 || k == 0) return;

    if (left && tran) {
        for (i = 0; i < k; i += nb) {
            ib = ((k - i) < nb) ? (k - i) : nb;
            mb = ((m - l + i + ib) < m) ? (m - l + i + ib) : m;
            if (i + 1 >= l) {
                lb = 0;
            } else {
                lb = mb - m + l - i;
            }
            ztprfb("L", "C", "F", "C", mb, n, ib, lb,
                   &V[i * ldv], ldv, &T[i * ldt], ldt,
                   &A[i], lda, B, ldb, work, ib);
        }

    } else if (right && notran) {
        for (i = 0; i < k; i += nb) {
            ib = ((k - i) < nb) ? (k - i) : nb;
            mb = ((n - l + i + ib) < n) ? (n - l + i + ib) : n;
            if (i + 1 >= l) {
                lb = 0;
            } else {
                lb = mb - n + l - i;
            }
            ztprfb("R", "N", "F", "C", m, mb, ib, lb,
                   &V[i * ldv], ldv, &T[i * ldt], ldt,
                   &A[i * lda], lda, B, ldb, work, m);
        }

    } else if (left && notran) {
        kf = ((k - 1) / nb) * nb;
        for (i = kf; i >= 0; i -= nb) {
            ib = ((k - i) < nb) ? (k - i) : nb;
            mb = ((m - l + i + ib) < m) ? (m - l + i + ib) : m;
            if (i + 1 >= l) {
                lb = 0;
            } else {
                lb = mb - m + l - i;
            }
            ztprfb("L", "N", "F", "C", mb, n, ib, lb,
                   &V[i * ldv], ldv, &T[i * ldt], ldt,
                   &A[i], lda, B, ldb, work, ib);
        }

    } else if (right && tran) {
        kf = ((k - 1) / nb) * nb;
        for (i = kf; i >= 0; i -= nb) {
            ib = ((k - i) < nb) ? (k - i) : nb;
            mb = ((n - l + i + ib) < n) ? (n - l + i + ib) : n;
            if (i + 1 >= l) {
                lb = 0;
            } else {
                lb = mb - n + l - i;
            }
            ztprfb("R", "C", "F", "C", m, mb, ib, lb,
                   &V[i * ldv], ldv, &T[i * ldt], ldt,
                   &A[i * lda], lda, B, ldb, work, m);
        }
    }
}
