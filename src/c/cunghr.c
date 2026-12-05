/**
 * @file cunghr.c
 * @brief CUNGHR generates the unitary matrix Q from CGEHRD.
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>

/**
 * CUNGHR generates a complex unitary matrix Q which is defined as the
 * product of `ihi-ilo` elementary reflectors of order `n`, as returned by
 * CGEHRD:
 * @rst
 * .. code-block:: text
 *
 *     Q = H(ilo) H(ilo+1) . . . H(ihi-1).
 * @endrst
 *
 * @param[in]     n      The order of the matrix Q. `n>=0`.
 * @param[in]     ilo
 * @param[in]     ihi    `ilo` and `ihi` must have the same values as in the previous call
 *                       of CGEHRD. Q is equal to the unit matrix except in the
 *                       submatrix `Q[ilo+1:ihi, ilo+1:ihi]`.
 *                       `0<=ilo<=ihi<=n-1`, if `n>0`; `ilo=0` and `ihi=-1`, if `n=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the vectors which define the elementary reflectors,
 *                       as returned by CGEHRD.
 *                       On exit, the `n`-by-`n` unitary matrix Q.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in]     tau    Array of dimension (`n-1`).
 *                       `tau[i]` must contain the scalar factor of the elementary
 *                       reflector H(i), as returned by CGEHRD.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`. `lwork>=max(1,ihi-ilo)`.
 *                       For optimum performance `lwork>=(ihi-ilo)*nb`, where `nb` is
 *                       the optimal blocksize.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 */
void cunghr(const INT n, const INT ilo, const INT ihi,
            c64* A, const INT lda, const c64* tau,
            c64* work, const INT lwork, INT* info)
{
    const c64 ZERO = CMPLXF(0.0f, 0.0f);
    const c64 ONE = CMPLXF(1.0f, 0.0f);

    INT lquery;
    INT i, iinfo, j, lwkopt, nb, nh;
    INT max_n_1 = (n > 1) ? n : 1;
    INT nh_max_1;

    /* Test the input parameters */
    *info = 0;
    nh = ihi - ilo;
    nh_max_1 = (nh > 1) ? nh : 1;
    lquery = (lwork == -1);

    if (n < 0) {
        *info = -1;
    } else if (ilo < 0 || ilo > (n > 0 ? n - 1 : 0)) {
        *info = -2;
    } else if (n > 0 && (ihi < ilo || ihi > n - 1)) {
        *info = -3;
    } else if (n == 0 && ihi != -1) {
        *info = -3;
    } else if (lda < max_n_1) {
        *info = -5;
    } else if (lwork < nh_max_1 && !lquery) {
        *info = -8;
    }

    if (*info == 0) {
        nb = lapack_get_nb("UNGQR");
        lwkopt = nh_max_1 * nb;
        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
    }

    if (*info != 0) {
        xerbla("CUNGHR", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (n == 0) {
        work[0] = CMPLXF(1.0f, 0.0f);
        return;
    }

    /* Shift the vectors which define the elementary reflectors one
       column to the right, and set the first ilo+1 and the last n-ihi-1
       rows and columns to those of the unit matrix */
    for (j = ihi; j >= ilo + 1; j--) {
        for (i = 0; i < j; i++) {
            A[i + j * lda] = ZERO;
        }
        for (i = j + 1; i <= ihi; i++) {
            A[i + j * lda] = A[i + (j - 1) * lda];
        }
        for (i = ihi + 1; i < n; i++) {
            A[i + j * lda] = ZERO;
        }
    }
    for (j = 0; j <= ilo; j++) {
        for (i = 0; i < n; i++) {
            A[i + j * lda] = ZERO;
        }
        A[j + j * lda] = ONE;
    }
    for (j = ihi + 1; j < n; j++) {
        for (i = 0; i < n; i++) {
            A[i + j * lda] = ZERO;
        }
        A[j + j * lda] = ONE;
    }

    if (nh > 0) {
        /* Generate Q(ilo+1:ihi, ilo+1:ihi) */
        cungqr(nh, nh, nh, &A[(ilo + 1) + (ilo + 1) * lda], lda,
               &tau[ilo], work, lwork, &iinfo);
    }
    work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
}
