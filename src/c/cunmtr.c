/**
 * @file cunmtr.c
 * @brief CUNMTR overwrites a general matrix with the product of the unitary
 *        matrix Q from CHETRD.
 */

#include "semicolon_lapack_complex_single.h"
#include "../include/lapack_tuning.h"
#include <complex.h>

/**
 * CUNMTR overwrites the general complex M-by-N matrix C with
 * @rst
 * .. code-block:: text
 *
 *                     SIDE = 'L'     SIDE = 'R'
 *     TRANS = 'N':      Q * C          C * Q
 *     TRANS = 'C':      Q**H * C       C * Q**H
 * @endrst
 * where Q is a complex unitary matrix of order nq, with `nq=m` if
 * `side='L'` and `nq=n` if `side='R'`. Q is defined as the product of
 * nq-1 elementary reflectors, as returned by CHETRD:
 * @rst
 * .. code-block:: text
 *
 *     if uplo = 'U', Q = H(nq-2) . . . H(1) H(0);
 *
 *     if uplo = 'L', Q = H(0) H(1) . . . H(nq-2).
 * @endrst
 *
 * @param[in]     side
 *                       - `'L'`: apply Q or Q**H from the Left;
 *                       - `'R'`: apply Q or Q**H from the Right.
 * @param[in]     uplo
 *                       - `'U'`: Upper triangle of `A` contains elementary
 *                         reflectors from CHETRD;
 *                       - `'L'`: Lower triangle of `A` contains elementary
 *                         reflectors from CHETRD.
 * @param[in]     trans
 *                       - `'N'`: No transpose, apply Q;
 *                       - `'C'`: Conjugate transpose, apply Q**H.
 * @param[in]     m      The number of rows of the matrix C. `m>=0`.
 * @param[in]     n      The number of columns of the matrix C. `n>=0`.
 * @param[in]     A      Array of dimension
 *                       (`lda`, `m`) if `side='L'`,
 *                       (`lda`, `n`) if `side='R'`.
 *                       The vectors which define the elementary reflectors, as
 *                       returned by CHETRD.
 * @param[in]     lda    The leading dimension of the array `A`.
 *                       `lda>=max(1,m)` if `side='L'`; `lda>=max(1,n)` if
 *                       `side='R'`.
 * @param[in]     tau    Array of dimension
 *                       (`m-1`) if `side='L'`,
 *                       (`n-1`) if `side='R'`.
 *                       `tau[i]` must contain the scalar factor of the elementary
 *                       reflector H(i), as returned by CHETRD.
 * @param[in,out] C      Array of dimension (`ldc`, `n`).
 *                       On entry, the M-by-N matrix C.
 *                       On exit, `C` is overwritten by Q*C or Q**H*C or C*Q**H
 *                       or C*Q.
 * @param[in]     ldc    The leading dimension of the array `C`. `ldc>=max(1,m)`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `side='L'`, `lwork>=max(1,n)`;
 *                       if `side='R'`, `lwork>=max(1,m)`.
 *                       For optimum performance `lwork>=n*nb` if `side='L'`, and
 *                       `lwork>=m*nb` if `side='R'`, where `nb` is the optimal
 *                       blocksize.
 *                       If `lwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the optimal size of the `work`
 *                       array, returns this value as the first entry of the
 *                       `work` array, and no error message related to `lwork`
 *                       is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 */
void cunmtr(const char* side, const char* uplo, const char* trans,
            const INT m, const INT n,
            const c64* restrict A, const INT lda,
            const c64* restrict tau,
            c64* restrict C, const INT ldc,
            c64* restrict work, const INT lwork,
            INT* info)
{
    INT left, upper, lquery;
    INT i1, i2, iinfo, lwkopt, mi = 0, ni = 0, nb, nq, nw;

    /* Test the input arguments */
    *info = 0;
    left = (side[0] == 'L' || side[0] == 'l');
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    lquery = (lwork == -1);

    /* NQ is the order of Q and NW is the minimum dimension of WORK */
    if (left) {
        nq = m;
        nw = n > 1 ? n : 1;
    } else {
        nq = n;
        nw = m > 1 ? m : 1;
    }

    if (!left && !(side[0] == 'R' || side[0] == 'r')) {
        *info = -1;
    } else if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -2;
    } else if (!(trans[0] == 'N' || trans[0] == 'n') &&
               !(trans[0] == 'C' || trans[0] == 'c')) {
        *info = -3;
    } else if (m < 0) {
        *info = -4;
    } else if (n < 0) {
        *info = -5;
    } else if (lda < (nq > 1 ? nq : 1)) {
        *info = -7;
    } else if (ldc < (m > 1 ? m : 1)) {
        *info = -10;
    } else if (lwork < nw && !lquery) {
        *info = -12;
    }

    if (*info == 0) {
        if (upper) {
            nb = lapack_get_nb("UNMQL");
        } else {
            nb = lapack_get_nb("UNMQR");
        }
        lwkopt = nw * nb;
        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
    }

    if (*info != 0) {
        xerbla("CUNMTR", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (m == 0 || n == 0 || nq == 1) {
        work[0] = CMPLXF(1.0f, 0.0f);
        return;
    }

    if (left) {
        mi = m - 1;
        ni = n;
    } else {
        mi = m;
        ni = n - 1;
    }

    if (upper) {
        /* Q was determined by a call to CHETRD with UPLO = 'U' */
        cunmql(side, trans, mi, ni, nq - 1,
               &A[0 + 1 * lda], lda, tau,
               C, ldc, work, lwork, &iinfo);
    } else {
        /* Q was determined by a call to CHETRD with UPLO = 'L' */
        if (left) {
            i1 = 1;
            i2 = 0;
        } else {
            i1 = 0;
            i2 = 1;
        }
        cunmqr(side, trans, mi, ni, nq - 1,
               &A[1 + 0 * lda], lda, tau,
               &C[i1 + i2 * ldc], ldc, work, lwork, &iinfo);
    }

    work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
}
