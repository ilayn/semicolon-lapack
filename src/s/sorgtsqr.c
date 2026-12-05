/**
 * @file sorgtsqr.c
 * @brief SORGTSQR generates an M-by-N real matrix Q_out with orthonormal columns from SLATSQR output.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SORGTSQR generates an `m`-by-`n` real matrix Q_out with orthonormal columns,
 * which are the first `n` columns of a product of real orthogonal
 * matrices of order `m` which are returned by SLATSQR
 * @rst
 * .. code-block:: text
 *
 *     Q_out = first_N_columns_of( Q(0)_in * Q(1)_in * ... * Q(k-1)_in ).
 * @endrst
 * See the documentation for SLATSQR.
 *
 * @param[in]     m      The number of rows of the matrix A.  `m>=0`.
 * @param[in]     n      The number of columns of the matrix A. `m>=n>=0`.
 * @param[in]     mb     The row block size used by SLATSQR to return
 *                       arrays `A` and `T`. `mb>n`.
 *                       (Note that if `mb>m`, then `m` is used instead of `mb`
 *                       as the row block size).
 * @param[in]     nb     The column block size used by SLATSQR to return
 *                       arrays `A` and `T`. `nb>=1`.
 *                       (Note that if `nb>n`, then `n` is used instead of `nb`
 *                       as the column block size).
 * @param[in,out] A      Array of dimension `(lda,n)`.
 *                       On entry:
 *                       The elements on and above the diagonal are not accessed.
 *                       The elements below the diagonal represent the unit
 *                       lower-trapezoidal blocked matrix V computed by SLATSQR
 *                       that defines the input matrices Q_in(k) (ones on the
 *                       diagonal are not stored) (same format as the output `A`
 *                       below the diagonal in SLATSQR).
 *                       On exit:
 *                       The array `A` contains an `m`-by-`n` orthonormal matrix Q_out,
 *                       i.e. the columns of A are orthogonal unit vectors.
 * @param[in]     lda    The leading dimension of the array A.  `lda>=max(1,m)`.
 * @param[in]     T      Array of
 *                       dimension `(ldt,n*NIRB)`
 *                       @rst
 *                       .. code-block:: text
 *
 *                           where NIRB = Number_of_input_row_blocks
 *                                      = max( 1, CEIL((m-n)/(mb-n)) )
 *                           Let NICB = Number_of_input_col_blocks
 *                                    = CEIL(n/nb)
 *                       @endrst
 *                       The upper-triangular block reflectors used to define the
 *                       input matrices Q_in(k), k=(0:NIRB*NICB-1). The block
 *                       reflectors are stored in compact form in NIRB block
 *                       reflector sequences. Each of NIRB block reflector sequences
 *                       is stored in a larger `nb`-by-`n` column block of T and consists
 *                       of NICB smaller `nb`-by-`nb` upper-triangular column blocks.
 *                       (same format as the output `T` in SLATSQR).
 * @param[in]     ldt    The leading dimension of the array T.
 *                       `ldt>=max(1,min(nb,n))`.
 * @param[out]    work   Workspace array of dimension `max(2,lwork)`.
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.  `lwork>=max(2,(m+min(nb,n))*n)`.
 *                       If `lwork=-1`, then a workspace query is assumed.
 *                       The routine only calculates the optimal size of the `work`
 *                       array, returns this value as the first entry of the `work`
 *                       array, and no error message related to `lwork` is issued
 *                       by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 */
void sorgtsqr(
    const INT m,
    const INT n,
    const INT mb,
    const INT nb,
    f32* restrict A,
    const INT lda,
    const f32* restrict T,
    const INT ldt,
    f32* restrict work,
    const INT lwork,
    INT* info)
{
    INT lquery;
    INT iinfo, ldc, lworkopt, lc, lw, nblocal, j;
    INT minval;

    lquery = (lwork == -1);
    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0 || m < n) {
        *info = -2;
    } else if (mb <= n) {
        *info = -3;
    } else if (nb < 1) {
        *info = -4;
    } else if (lda < (1 > m ? 1 : m)) {
        *info = -6;
    } else {
        minval = (nb < n) ? nb : n;
        if (ldt < (1 > minval ? 1 : minval)) {
            *info = -8;
        } else {

            if (lwork < 2 && !lquery) {
                *info = -10;
            } else {

                nblocal = (nb < n) ? nb : n;

                ldc = m;
                lc = ldc * n;
                lw = n * nblocal;

                lworkopt = lc + lw;

                if (lwork < (1 > lworkopt ? 1 : lworkopt) && !lquery) {
                    *info = -10;
                }
            }

        }
    }

    if (*info != 0) {
        xerbla("SORGTSQR", -(*info));
        return;
    } else if (lquery) {
        work[0] = sroundup_lwork(lworkopt);
        return;
    }

    minval = (m < n) ? m : n;
    if (minval == 0) {
        work[0] = sroundup_lwork(lworkopt);
        return;
    }

    slaset("F", m, n, 0.0f, 1.0f, work, ldc);

    slamtsqr("L", "N", m, n, n, mb, nblocal, A, lda, T, ldt,
             work, ldc, &work[lc], lw, &iinfo);

    for (j = 0; j < n; j++) {
        cblas_scopy(m, &work[j * ldc], 1, &A[0 + j * lda], 1);
    }

    work[0] = sroundup_lwork(lworkopt);
}
