/**
 * @file cgetsqrhrt.c
 * @brief CGETSQRHRT computes a NB2-sized column blocked QR-factorization of a complex M-by-N matrix A using TSQR and Householder reconstruction.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CGETSQRHRT computes a `nb2`-sized column blocked QR-factorization
 * of a complex `m`-by-`n` matrix A with `m>=n`,
 * @rst
 * .. code-block:: text
 *
 *     A = Q * R.
 * @endrst
 * The routine uses internally a `nb1`-sized column blocked and `mb1`-sized
 * row blocked TSQR-factorization and performs the reconstruction
 * of the Householder vectors from the TSQR output. The routine also
 * converts the R_tsqr factor from the TSQR-factorization output into
 * the R factor that corresponds to the Householder QR-factorization,
 * @rst
 * .. code-block:: text
 *
 *     A = Q_tsqr * R_tsqr = Q * R.
 * @endrst
 * The output Q and R factors are stored in the same format as in CGEQRT
 * (Q is in blocked compact WY-representation). See the documentation
 * of CGEQRT for more details on the format.
 *
 * @param[in]     m      The number of rows of the matrix A.  `m>=0`.
 * @param[in]     n      The number of columns of the matrix A. `m>=n>=0`.
 * @param[in]     mb1    The row block size to be used in the blocked TSQR.
 *                       `mb1>n`.
 * @param[in]     nb1    The column block size to be used in the blocked TSQR.
 *                       `n>=nb1>=1`.
 * @param[in]     nb2    The block size to be used in the blocked QR that is
 *                       output. `nb2>=1`.
 * @param[in,out] A      Array of dimension `(lda,n)`.
 *                       On entry: an `m`-by-`n` matrix A.
 *                       On exit:
 *                       - the elements on and above the diagonal
 *                         of the array contain the `n`-by-`n` upper-triangular
 *                         matrix R corresponding to the Householder QR;
 *                       - the elements below the diagonal represent Q by
 *                         the columns of blocked V (compact WY-representation).
 * @param[in]     lda    The leading dimension of the array A.  `lda>=max(1,m)`.
 * @param[out]    T      Array of dimension `(ldt,n)`.
 *                       The upper triangular block reflectors stored in compact form
 *                       as a sequence of upper triangular blocks.
 * @param[in]     ldt    The leading dimension of the array T.  `ldt>=max(1,min(nb2,n))`.
 * @param[out]    work   Workspace array of dimension `max(1,lwork)`.
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `min(m,n)=0`, `lwork>=1`, else
 *                       @rst
 *                       .. code-block:: text
 *
 *                           lwork >= max( 1, LWT + LW1, max( LWT+n*n+LW2, LWT+n*n+n ) ),
 *                           where
 *                              NUM_ALL_ROW_BLOCKS = CEIL((m-n)/(mb1-n)),
 *                              NB1LOCAL = min(nb1,n).
 *                              LWT = NUM_ALL_ROW_BLOCKS * n * NB1LOCAL,
 *                              LW1 = NB1LOCAL * n,
 *                              LW2 = NB1LOCAL * max( NB1LOCAL, ( n - NB1LOCAL ) ).
 *                       @endrst
 *                       If `lwork=-1`, then a workspace query is assumed.
 *                       The routine only calculates the optimal size of the `work`
 *                       array, returns this value as the first entry of the `work`
 *                       array, and no error message related to `lwork` is issued
 *                       by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 */
void cgetsqrhrt(
    const INT m,
    const INT n,
    const INT mb1,
    const INT nb1,
    const INT nb2,
    c64* restrict A,
    const INT lda,
    c64* restrict T,
    const INT ldt,
    c64* restrict work,
    const INT lwork,
    INT* info)
{
    const c64 CONE = CMPLXF(1.0f, 0.0f);

    INT lquery;
    INT i, iinfo, j, lw1, lw2, lwt, ldwt, lworkopt;
    INT nb1local, nb2local, num_all_row_blocks;
    INT minval;

    *info = 0;
    lquery = (lwork == -1);
    if (m < 0) {
        *info = -1;
    } else if (n < 0 || m < n) {
        *info = -2;
    } else if (mb1 <= n) {
        *info = -3;
    } else if (nb1 < 1) {
        *info = -4;
    } else if (nb2 < 1) {
        *info = -5;
    } else if (lda < (1 > m ? 1 : m)) {
        *info = -7;
    } else {
        minval = (nb2 < n) ? nb2 : n;
        if (ldt < (1 > minval ? 1 : minval)) {
            *info = -9;
        } else {

            if (lwork < n * n + 1 && !lquery) {
                *info = -11;
            } else {

                nb1local = (nb1 < n) ? nb1 : n;

                if (m - n > 0) {
                    num_all_row_blocks = (INT)ceilf((f32)(m - n) / (f32)(mb1 - n));
                } else {
                    num_all_row_blocks = 1;
                }
                if (num_all_row_blocks < 1) num_all_row_blocks = 1;

                lwt = num_all_row_blocks * n * nb1local;

                ldwt = nb1local;

                lw1 = nb1local * n;

                lw2 = nb1local * ((nb1local > (n - nb1local)) ? nb1local : (n - nb1local));

                lworkopt = (lwt + lw1 > lwt + n * n + lw2) ? lwt + lw1 : lwt + n * n + lw2;
                lworkopt = (lworkopt > lwt + n * n + n) ? lworkopt : lwt + n * n + n;
                lworkopt = (1 > lworkopt) ? 1 : lworkopt;

                if (lwork < lworkopt && !lquery) {
                    *info = -11;
                }

            }
        }
    }

    if (*info != 0) {
        xerbla("CGETSQRHRT", -(*info));
        return;
    } else if (lquery) {
        work[0] = (c64)sroundup_lwork(lworkopt);
        return;
    }

    minval = (m < n) ? m : n;
    if (minval == 0) {
        work[0] = (c64)sroundup_lwork(lworkopt);
        return;
    }

    nb2local = (nb2 < n) ? nb2 : n;

    clatsqr(m, n, mb1, nb1local, A, lda, work, ldwt, &work[lwt], lw1, &iinfo);

    for (j = 0; j < n; j++) {
        cblas_ccopy(j + 1, &A[0 + j * lda], 1, &work[lwt + n * j], 1);
    }

    cungtsqr_row(m, n, mb1, nb1local, A, lda, work, ldwt, &work[lwt + n * n], lw2, &iinfo);

    cunhr_col(m, n, nb2local, A, lda, T, ldt, &work[lwt + n * n], &iinfo);

    for (i = 0; i < n; i++) {
        if (work[lwt + n * n + i] == -CONE) {
            for (j = i; j < n; j++) {
                A[i + j * lda] = -CONE * work[lwt + n * j + i];
            }
        } else {
            cblas_ccopy(n - i, &work[lwt + n * i + i], n, &A[i + i * lda], lda);
        }
    }

    work[0] = (c64)sroundup_lwork(lworkopt);
}
