/**
 * @file cunglq.c
 * @brief CUNGLQ generates all or part of the unitary matrix Q from
 *        an LQ factorization determined by CGELQF (blocked algorithm).
 */

#include <complex.h>
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CUNGLQ generates an M-by-N complex matrix Q with orthonormal rows,
 * which is defined as the first M rows of a product of K elementary
 * reflectors of order N
 * @rst
 * .. code-block:: text
 *
 *     Q  =  H(k-1)**H . . . H(1)**H H(0)**H
 * @endrst
 * as returned by CGELQF.
 *
 * @param[in]     m     The number of rows of the matrix Q. `m>=0`.
 * @param[in]     n     The number of columns of the matrix Q. `n>=m`.
 * @param[in]     k     The number of elementary reflectors whose product defines the
 *                      matrix Q. `m>=k>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, row i must contain the vector which defines
 *                      the elementary reflector H(i), for i = 0,1,...,k-1, as returned
 *                      by CGELQF in the first k rows of its array argument `A`.
 *                      On exit, the M-by-N matrix Q.
 * @param[in]     lda   The first dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in]     tau   Array of dimension (`k`).
 *                      `tau[i]` must contain the scalar factor of the elementary
 *                      reflector H(i), as returned by CGELQF.
 * @param[out]    work  Array of dimension (`max(1,lwork)`).
 *                      On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork The dimension of the array `work`. `lwork>=max(1,m)`.
 *                      For optimum performance `lwork>=m*NB`, where NB is
 *                      the optimal blocksize.
 *                      If `lwork=-1`, then a workspace query is assumed; the routine
 *                      only calculates the optimal size of the `work` array, returns
 *                      this value as the first entry of the `work` array, and no error
 *                      message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument has an illegal value
 */
void cunglq(const INT m, const INT n, const INT k,
            c64* restrict A, const INT lda,
            const c64* restrict tau,
            c64* restrict work, const INT lwork,
            INT* info)
{
    INT nb, nbmin, nx, iws, ldwork, lwkopt;
    INT i, ib, iinfo, j, l;
    INT ki, kk;
    INT lquery;
    const c64 ZERO = CMPLXF(0.0f, 0.0f);

    /* Test the input arguments */
    *info = 0;
    nb = lapack_get_nb("UNGLQ");
    lwkopt = (m > 1 ? m : 1) * nb;
    work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
    lquery = (lwork == -1);

    if (m < 0) {
        *info = -1;
    } else if (n < m) {
        *info = -2;
    } else if (k < 0 || k > m) {
        *info = -3;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -5;
    } else if (lwork < (m > 1 ? m : 1) && !lquery) {
        *info = -8;
    }
    if (*info != 0) {
        xerbla("CUNGLQ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (m <= 0) {
        work[0] = CMPLXF(1.0f, 0.0f);
        return;
    }

    nbmin = 2;
    nx = 0;
    iws = m;
    if (nb > 1 && nb < k) {
        /* Determine when to cross over from blocked to unblocked code. */
        nx = lapack_get_nx("UNGLQ");
        if (nx < 0) nx = 0;
        if (nx < k) {
            ldwork = m;
            iws = ldwork * nb;
            if (lwork < iws) {
                nb = lwork / ldwork;
                nbmin = lapack_get_nbmin("UNGLQ");
                if (nbmin < 2) nbmin = 2;
            }
        }
    }

    if (nb >= nbmin && nb < k && nx < k) {
        /* Use blocked code after the last block.
         * The first kk rows are handled by the block method. */
        ki = ((k - nx - 1) / nb) * nb;
        kk = k < ki + nb ? k : ki + nb;

        /* Set A(kk:m-1, 0:kk-1) to zero */
        for (j = 0; j < kk; j++) {
            for (i = kk; i < m; i++) {
                A[i + j * lda] = ZERO;
            }
        }
    } else {
        kk = 0;
    }

    /* Use unblocked code for the last or only block */
    if (kk < m) {
        cungl2(m - kk, n - kk, k - kk,
               &A[kk + kk * lda], lda,
               &tau[kk], work, &iinfo);
    }

    if (kk > 0) {
        /* Use blocked code */
        ldwork = m;
        for (i = ki; i >= 0; i -= nb) {
            ib = nb < k - i ? nb : k - i;
            if (i + ib < m) {
                /* Form the triangular factor of the block reflector
                 * H = H(i) H(i+1) . . . H(i+ib-1) */
                clarft("F", "R", n - i, ib,
                       &A[i + i * lda], lda,
                       &tau[i], work, ldwork);

                /* Apply H**H to A(i+ib:m-1, i:n-1) from the right */
                clarfb("R", "C", "F", "R",
                       m - i - ib, n - i, ib,
                       &A[i + i * lda], lda,
                       work, ldwork,
                       &A[(i + ib) + i * lda], lda,
                       &work[ib], ldwork);
            }

            /* Apply H**H to columns i:n-1 of current block */
            cungl2(ib, n - i, ib, &A[i + i * lda], lda,
                   &tau[i], work, &iinfo);

            /* Set columns 0:i-1 of current block to zero */
            for (j = 0; j < i; j++) {
                for (l = i; l < i + ib; l++) {
                    A[l + j * lda] = ZERO;
                }
            }
        }
    }

    work[0] = CMPLXF(sroundup_lwork(iws), 0.0f);
}
