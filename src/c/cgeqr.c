/**
 * @file cgeqr.c
 * @brief CGEQR computes a QR factorization of a complex M-by-N matrix A.
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>

/**
 * CGEQR computes a QR factorization of a complex M-by-N matrix A:
 * @rst
 * .. code-block:: text
 *
 *     A = Q * ( R ),
 *             ( 0 )
 * @endrst
 * where:
 * - Q is a M-by-M unitary matrix;
 * - R is an upper-triangular N-by-N matrix;
 * - 0 is a (M-N)-by-N zero matrix, if `m>n`.
 *
 * @param[in]     m     The number of rows of the matrix A. `m>=0`.
 * @param[in]     n     The number of columns of the matrix A. `n>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the M-by-N matrix A.
 *                      On exit, the elements on and above the diagonal of the array
 *                      contain the min(M,N)-by-N upper trapezoidal matrix R
 *                      (R is upper triangular if `m>=n`);
 *                      the elements below the diagonal are used to store part of the
 *                      data structure to represent Q.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    T     Array of dimension (`max(5,tsize)`).
 *                      On exit, if `info=0`, `T[0]` returns optimal (or either minimal
 *                      or optimal, if query is assumed) `tsize`. See `tsize` for details.
 *                      Remaining `T` contains part of the data structure used to
 *                      represent Q. If one wants to apply or construct Q, then one needs
 *                      to keep `T` (in addition to `A`) and pass it to further
 *                      subroutines.
 * @param[in]     tsize If `tsize>=5`, the dimension of the array `T`.
 *                      If `tsize=-1` or `-2`, then a workspace query is assumed. The
 *                      routine only calculates the sizes of the `T` and `work` arrays,
 *                      returns these values as the first entries of the `T` and `work`
 *                      arrays, and no error message related to `T` or `work` is issued
 *                      by XERBLA.
 *                      If `tsize=-1`, the routine calculates optimal size of `T` for
 *                      the optimum performance and returns this value in `T[0]`.
 *                      If `tsize=-2`, the routine calculates minimal size of `T` and
 *                      returns this value in `T[0]`.
 * @param[out]    work  Workspace array of dimension (`max(1,lwork)`).
 *                      On exit, if `info=0`, `work[0]` contains optimal (or either
 *                      minimal or optimal, if query was assumed) `lwork`.
 *                      See `lwork` for details.
 * @param[in]     lwork The dimension of the array `work`. `lwork>=max(1,n)`.
 *                      If `lwork=-1` or `-2`, then a workspace query is assumed. The
 *                      routine only calculates the sizes of the `T` and `work` arrays,
 *                      returns these values as the first entries of the `T` and `work`
 *                      arrays, and no error message related to `T` or `work` is issued
 *                      by XERBLA.
 *                      If `lwork=-1`, the routine calculates optimal size of `work` for
 *                      the optimal performance and returns this value in `work[0]`.
 *                      If `lwork=-2`, the routine calculates minimal size of `work` and
 *                      returns this value in `work[0]`.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The goal of the interface is to give maximum freedom to the developers for
 * creating any QR factorization algorithm they wish. The triangular
 * (trapezoidal) R has to be stored in the upper part of A. The lower part of A
 * and the array ``T`` can be used to store any relevant information for applying
 * or constructing the Q factor. The ``work`` array can safely be discarded after
 * exit.
 *
 * Caution: One should not expect the sizes of ``T`` and ``work`` to be the same
 * from one LAPACK implementation to the other, or even from one execution to the
 * other. A workspace query (for ``T`` and ``work``) is needed at each execution.
 * However, for a given execution, the size of ``T`` and ``work`` are fixed and
 * will not change from one query to the next.
 * @endrst
 *
 * @par Further Details particular to this LAPACK implementation:
 * @rst
 * These details are particular for this LAPACK implementation. Users should not
 * take them for granted. These details may change in the future, and are not
 * likely true for another LAPACK implementation. These details are relevant if one
 * wants to try to understand the code. They are not part of the interface.
 *
 * In this version,
 *
 * .. code-block:: text
 *
 *     T[1]: row block size (MB)
 *     T[2]: column block size (NB)
 *     T[5:tsize-1]: data structure needed for Q, computed by
 *                   CLATSQR or CGEQRT
 *
 * Depending on the matrix dimensions M and N, and row and column
 * block sizes MB and NB returned by ILAENV, CGEQR will use either
 * CLATSQR (if the matrix is tall-and-skinny) or CGEQRT to compute
 * the QR factorization.
 * @endrst
 */
void cgeqr(const INT m, const INT n,
           c64* restrict A, const INT lda,
           c64* restrict T, const INT tsize,
           c64* restrict work, const INT lwork,
           INT* info)
{
    INT lquery, lminws, mint, minw;
    INT mb, nb, mintsz, nblcks, lwmin, lwreq;
    INT minmn;

    *info = 0;

    lquery = (tsize == -1 || tsize == -2 || lwork == -1 || lwork == -2);

    mint = 0;
    minw = 0;
    if (tsize == -2 || lwork == -2) {
        if (tsize != -1) mint = 1;
        if (lwork != -1) minw = 1;
    }

    /* Determine the block size */
    minmn = m < n ? m : n;
    if (minmn > 0) {
        mb = lapack_get_geqr_mb(m, n);
        nb = lapack_get_geqr_nb(m, n);
    } else {
        mb = m;
        nb = 1;
    }
    if (mb > m || mb <= n) mb = m;
    if (nb > minmn || nb < 1) nb = 1;
    mintsz = n + 5;

    if (mb > n && m > n) {
        if ((m - n) % (mb - n) == 0) {
            nblcks = (m - n) / (mb - n);
        } else {
            nblcks = (m - n) / (mb - n) + 1;
        }
    } else {
        nblcks = 1;
    }

    /* Determine if the workspace size satisfies minimal size */
    lwmin = n > 1 ? n : 1;
    lwreq = n * nb > 1 ? n * nb : 1;
    lminws = 0;

    {
        INT tsize_req = nb * n * nblcks + 5;
        tsize_req = tsize_req > 1 ? tsize_req : 1;
        if ((tsize < tsize_req || lwork < lwreq)
            && (lwork >= n) && (tsize >= mintsz)
            && (!lquery)) {
            if (tsize < tsize_req) {
                lminws = 1;
                nb = 1;
                mb = m;
            }
            if (lwork < lwreq) {
                lminws = 1;
                nb = 1;
            }
        }
    }

    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -4;
    } else if (tsize < (nb * n * nblcks + 5 > 1 ? nb * n * nblcks + 5 : 1)
               && (!lquery) && (!lminws)) {
        *info = -6;
    } else if ((lwork < lwreq) && (!lquery) && (!lminws)) {
        *info = -8;
    }

    if (*info == 0) {
        if (mint) {
            T[0] = (c64)mintsz;
        } else {
            T[0] = (c64)(nb * n * nblcks + 5);
        }
        T[1] = (c64)mb;
        T[2] = (c64)nb;
        if (minw) {
            work[0] = (c64)sroundup_lwork(lwmin);
        } else {
            work[0] = (c64)sroundup_lwork(lwreq);
        }
    }
    if (*info != 0) {
        xerbla("CGEQR", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (minmn == 0) {
        return;
    }

    /* The QR Decomposition */
    if ((m <= n) || (mb <= n) || (mb >= m)) {
        cgeqrt(m, n, nb, A, lda, &T[5], nb, work, info);
    } else {
        clatsqr(m, n, mb, nb, A, lda, &T[5], nb, work, lwork, info);
    }

    work[0] = (c64)sroundup_lwork(lwreq);
}
