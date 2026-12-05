/**
 * @file dorml2.c
 * @brief DORML2 multiplies a general matrix by the orthogonal matrix from
 *        an LQ factorization determined by DGELQF (unblocked algorithm).
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_double.h"

/**
 * DORML2 overwrites the general real m by n matrix C with
 * @rst
 * .. code-block:: text
 *
 *     Q * C  if side = 'L' and trans = 'N', or
 *     Q**T* C  if side = 'L' and trans = 'T', or
 *     C * Q  if side = 'R' and trans = 'N', or
 *     C * Q**T if side = 'R' and trans = 'T',
 * @endrst
 * where Q is a real orthogonal matrix defined as the product of k
 * elementary reflectors
 * @rst
 * .. code-block:: text
 *
 *     Q = H(k-1) . . . H(1) H(0)
 * @endrst
 * as returned by DGELQF. Q is of order m if `side='L'` and of order n
 * if `side='R'`.
 *
 * @param[in]     side
 *                      - `'L'`: apply Q or `Q**T` from the Left
 *                      - `'R'`: apply Q or `Q**T` from the Right
 * @param[in]     trans
 *                      - `'N'`: apply Q  (No transpose)
 *                      - `'T'`: apply `Q**T` (Transpose)
 * @param[in]     m     The number of rows of the matrix C. `m>=0`.
 * @param[in]     n     The number of columns of the matrix C. `n>=0`.
 * @param[in]     k     The number of elementary reflectors whose product defines
 *                      the matrix Q.
 *                      If `side='L'`, `m>=k>=0`;
 *                      if `side='R'`, `n>=k>=0`.
 * @param[in]     A     Array of dimension
 *                      (`lda`, `m`) if `side='L'`,
 *                      (`lda`, `n`) if `side='R'`.
 *                      Row i must contain the vector which defines the
 *                      elementary reflector H(i), for i = 0,1,...,k-1, as returned by
 *                      DGELQF in the first k rows of its array argument `A`.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,k)`.
 * @param[in]     tau   Array of dimension (`k`).
 *                      `tau[i]` must contain the scalar factor of the elementary
 *                      reflector H(i), as returned by DGELQF.
 * @param[in,out] C     Array of dimension (`ldc`, `n`).
 *                      On entry, the m by n matrix C.
 *                      On exit, C is overwritten by `Q*C` or `Q**T*C` or `C*Q**T` or `C*Q`.
 * @param[in]     ldc   The leading dimension of the array `C`. `ldc>=max(1,m)`.
 * @param[out]    work  Array of dimension
 *                      (`n`) if `side='L'`,
 *                      (`m`) if `side='R'`.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 */
void dorml2(const char* side, const char* trans,
            const INT m, const INT n, const INT k,
            const f64* restrict A, const INT lda,
            const f64* restrict tau,
            f64* restrict C, const INT ldc,
            f64* restrict work,
            INT* info)
{
    INT i, mi = 0, ni = 0, ic, jc, nq;
    INT left, notran;
    INT i1, i2, i3;

    /* Test the input arguments */
    left = (side[0] == 'L' || side[0] == 'l');
    notran = (trans[0] == 'N' || trans[0] == 'n');

    /* NQ is the order of Q */
    nq = left ? m : n;

    *info = 0;
    if (!left && !(side[0] == 'R' || side[0] == 'r')) {
        *info = -1;
    } else if (!notran && !(trans[0] == 'T' || trans[0] == 't')) {
        *info = -2;
    } else if (m < 0) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (k < 0 || k > nq) {
        *info = -5;
    } else if (lda < (k > 1 ? k : 1)) {
        *info = -7;
    } else if (ldc < (m > 1 ? m : 1)) {
        *info = -10;
    }
    if (*info != 0) {
        xerbla("DORML2", -(*info));
        return;
    }

    /* Quick return if possible */
    if (m == 0 || n == 0 || k == 0) {
        return;
    }

    if ((left && notran) || (!left && !notran)) {
        i1 = 0;
        i2 = k - 1;
        i3 = 1;
    } else {
        i1 = k - 1;
        i2 = 0;
        i3 = -1;
    }

    if (left) {
        ni = n;
        jc = 0;
    } else {
        mi = m;
        ic = 0;
    }

    for (i = i1; i3 > 0 ? i <= i2 : i >= i2; i += i3) {
        if (left) {
            /* H(i) is applied to C(i:m-1, 0:n-1) */
            mi = m - i;
            ic = i;
        } else {
            /* H(i) is applied to C(0:m-1, i:n-1) */
            ni = n - i;
            jc = i;
        }

        /* Apply H(i) */
        dlarf1f(side, mi, ni, &A[i + i * lda], lda, tau[i],
                &C[ic + jc * ldc], ldc, work);
    }
}
