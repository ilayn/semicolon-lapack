/**
 * @file cunmhr.c
 * @brief CUNMHR overwrites matrix C with Q*C or C*Q or their conjugate
 *        transposes, where Q is from the Hessenberg reduction produced by
 *        CGEHRD.
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>

/**
 * CUNMHR overwrites the general complex `m`-by-`n` matrix C with
 * @rst
 * .. code-block:: text
 *
 *                     SIDE = 'L'     SIDE = 'R'
 *     TRANS = 'N':      Q * C          C * Q
 *     TRANS = 'C':      Q**H * C       C * Q**H
 * @endrst
 * where Q is a complex unitary matrix of order nq, with `nq=m` if
 * `side='L'` and `nq=n` if `side='R'`. Q is defined as the product of
 * `ihi-ilo` elementary reflectors, as returned by CGEHRD:
 * @rst
 * .. code-block:: text
 *
 *     Q = H(ilo) H(ilo+1) . . . H(ihi-1).
 * @endrst
 *
 * @param[in]     side
 *                       - `'L'`: apply Q or `Q**H` from the Left;
 *                       - `'R'`: apply Q or `Q**H` from the Right.
 * @param[in]     trans
 *                       - `'N'`: apply Q  (No transpose)
 *                       - `'C'`: apply `Q**H` (Conjugate transpose)
 * @param[in]     m      The number of rows of the matrix C. `m>=0`.
 * @param[in]     n      The number of columns of the matrix C. `n>=0`.
 * @param[in]     ilo
 * @param[in]     ihi    `ilo` and `ihi` must have the same values as in the previous call
 *                       of CGEHRD. Q is equal to the unit matrix except in the
 *                       submatrix `Q[ilo+1:ihi, ilo+1:ihi]`.
 *                       If `side='L'`, then `0<=ilo<=ihi<=m-1`, if `m>0`, and
 *                       `ilo=0` and `ihi=-1`, if `m=0`;
 *                       if `side='R'`, then `0<=ilo<=ihi<=n-1`, if `n>0`, and
 *                       `ilo=0` and `ihi=-1`, if `n=0`.
 * @param[in]     A      Array of dimension
 *                       (`lda`, `m`) if `side='L'`;
 *                       (`lda`, `n`) if `side='R'`.
 *                       The vectors which define the elementary reflectors, as
 *                       returned by CGEHRD.
 * @param[in]     lda    The leading dimension of the array `A`.
 *                       `lda>=max(1,m)` if `side='L'`; `lda>=max(1,n)` if `side='R'`.
 * @param[in]     tau    Array of dimension
 *                       (`m-1`) if `side='L'`;
 *                       (`n-1`) if `side='R'`.
 *                       `tau[i]` must contain the scalar factor of the elementary
 *                       reflector H(i), as returned by CGEHRD.
 * @param[in,out] C      Array of dimension (`ldc`, `n`).
 *                       On entry, the `m`-by-`n` matrix C.
 *                       On exit, `C` is overwritten by `Q*C` or `Q**H*C` or `C*Q**H` or `C*Q`.
 * @param[in]     ldc    The leading dimension of the array `C`. `ldc>=max(1,m)`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `side='L'`, `lwork>=max(1,n)`;
 *                       if `side='R'`, `lwork>=max(1,m)`.
 *                       For optimum performance `lwork>=n*nb` if `side='L'`, and
 *                       `lwork>=m*nb` if `side='R'`, where `nb` is the optimal
 *                       blocksize.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 */
void cunmhr(const char* side, const char* trans,
            const INT m, const INT n,
            const INT ilo, const INT ihi,
            const c64* A, const INT lda,
            const c64* tau,
            c64* C, const INT ldc,
            c64* work, const INT lwork, INT* info)
{
    INT left, lquery;
    INT i1, i2, mi = 0, nb, nh, ni = 0, nq, nw, lwkopt;

    *info = 0;
    nh = ihi - ilo;
    left = (side[0] == 'L' || side[0] == 'l');
    lquery = (lwork == -1);

    /* nq is the order of Q and nw is the minimum dimension of work */
    if (left) {
        nq = m;
        nw = n > 1 ? n : 1;
    } else {
        nq = n;
        nw = m > 1 ? m : 1;
    }

    /* Test the input arguments */
    if (!left && !(side[0] == 'R' || side[0] == 'r')) {
        *info = -1;
    } else if (!(trans[0] == 'N' || trans[0] == 'n') &&
               !(trans[0] == 'C' || trans[0] == 'c')) {
        *info = -2;
    } else if (m < 0) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (ilo < 0 || ilo > (1 > nq ? 1 : nq) - 1) {
        *info = -5;
    } else if (ihi < (ilo < nq - 1 ? ilo : nq - 1) || ihi > nq - 1) {
        *info = -6;
    } else if (lda < (1 > nq ? 1 : nq)) {
        *info = -8;
    } else if (ldc < (1 > m ? 1 : m)) {
        *info = -11;
    } else if (lwork < nw && !lquery) {
        *info = -13;
    }

    if (*info == 0) {
        nb = lapack_get_nb("UNMQR");
        lwkopt = nw * nb;
        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
    }

    if (*info != 0) {
        xerbla("CUNMHR", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (m == 0 || n == 0 || nh == 0) {
        work[0] = CMPLXF(1.0f, 0.0f);
        return;
    }

    if (left) {
        mi = nh;
        ni = n;
        i1 = ilo + 1;
        i2 = 0;
    } else {
        mi = m;
        ni = nh;
        i1 = 0;
        i2 = ilo + 1;
    }

    INT iinfo;
    cunmqr(side, trans, mi, ni, nh, &A[(ilo + 1) + ilo * lda], lda,
           &tau[ilo], &C[i1 + i2 * ldc], ldc, work, lwork, &iinfo);

    work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
}
