/**
 * @file sormr3.c
 * @brief SORMR3 multiplies a general matrix by the orthogonal matrix from
 *        a RZ factorization determined by STZRZF (unblocked algorithm).
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SORMR3 overwrites the general real m by n matrix C with
 * @rst
 * .. code-block:: text
 *
 *     Q * C     if side = 'L' and trans = 'N', or
 *
 *     Q**T * C  if side = 'L' and trans = 'T', or
 *
 *     C * Q     if side = 'R' and trans = 'N', or
 *
 *     C * Q**T  if side = 'R' and trans = 'T',
 * @endrst
 * where Q is a real orthogonal matrix defined as the product of k
 * elementary reflectors
 * @rst
 * .. code-block:: text
 *
 *     Q = H(0) H(1) . . . H(k-1)
 * @endrst
 * as returned by STZRZF. Q is of order m if `side='L'` and of order n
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
 * @param[in]     l     The number of columns of the matrix A containing
 *                      the meaningful part of the Householder reflectors.
 *                      If `side='L'`, `m>=l>=0`, if `side='R'`, `n>=l>=0`.
 * @param[in]     A     Array of dimension
 *                      (`lda`, `m`) if `side='L'`,
 *                      (`lda`, `n`) if `side='R'`.
 *                      Row `i` must contain the vector which defines the
 *                      elementary reflector H(i), for i = 0, 1, ..., k-1, as returned by
 *                      STZRZF in the last k rows of its array argument `A`.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,k)`.
 * @param[in]     tau   Array of dimension (`k`).
 *                      `tau[i]` must contain the scalar factor of the elementary
 *                      reflector H(i), as returned by STZRZF.
 * @param[in,out] C     Array of dimension (`ldc`, `n`).
 *                      On entry, the m-by-n matrix C.
 *                      On exit, C is overwritten by `Q*C` or `Q**T*C` or `C*Q**T` or `C*Q`.
 * @param[in]     ldc   The leading dimension of the array `C`. `ldc>=max(1,m)`.
 * @param[out]    work  Array of dimension
 *                      (`n`) if `side='L'`,
 *                      (`m`) if `side='R'`.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 */
void sormr3(const char* side, const char* trans,
            const INT m, const INT n, const INT k, const INT l,
            const f32* restrict A, const INT lda,
            const f32* restrict tau,
            f32* restrict C, const INT ldc,
            f32* restrict work,
            INT* info)
{
    INT mi = 0, ni = 0, nq;
    INT left, notran;

    left = (side[0] == 'L' || side[0] == 'l');
    notran = (trans[0] == 'N' || trans[0] == 'n');

    /* NQ is the order of Q */
    nq = left ? m : n;

    /* Test the input arguments */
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
    } else if (l < 0 || (left && l > m) || (!left && l > n)) {
        *info = -6;
    } else if (lda < (k > 1 ? k : 1)) {
        *info = -8;
    } else if (ldc < (m > 1 ? m : 1)) {
        *info = -11;
    }
    if (*info != 0) {
        xerbla("SORMR3", -(*info));
        return;
    }

    /* Quick return if possible */
    if (m == 0 || n == 0 || k == 0) {
        return;
    }

    INT i_start, i_end, i_step;
    if ((left && !notran) || (!left && notran)) {
        i_start = 0;
        i_end = k;
        i_step = 1;
    } else {
        i_start = k - 1;
        i_end = -1;
        i_step = -1;
    }

    if (left) {
        ni = n;
    } else {
        mi = m;
    }

    for (INT i = i_start; i != i_end; i += i_step) {
        if (left) {
            /* H(i) or H(i)**T is applied to C(i:m-1,0:n-1) */
            mi = m - i;
            /* Apply H(i) or H(i)**T */
            slarz("L", mi, ni, l,
                  &A[i + (m - l) * lda], lda,
                  tau[i],
                  &C[i + 0 * ldc], ldc,
                  work);
        } else {
            /* H(i) or H(i)**T is applied to C(0:m-1,i:n-1) */
            ni = n - i;
            /* Apply H(i) or H(i)**T */
            slarz("R", mi, ni, l,
                  &A[i + (n - l) * lda], lda,
                  tau[i],
                  &C[0 + i * ldc], ldc,
                  work);
        }
    }
}
