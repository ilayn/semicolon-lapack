/**
 * @file cungrq.c
 * @brief CUNGRQ generates all or part of the unitary matrix Q from
 *        an RQ factorization determined by CGERQF (blocked algorithm).
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CUNGRQ generates an M-by-N complex matrix Q with orthonormal rows,
 * which is defined as the last M rows of a product of K elementary
 * reflectors of order N
 * @rst
 * .. code-block:: text
 *
 *     Q  =  H(0)**H H(1)**H . . . H(k-1)**H
 * @endrst
 * as returned by CGERQF.
 *
 * @param[in]     m     The number of rows of the matrix Q. `m>=0`.
 * @param[in]     n     The number of columns of the matrix Q. `n>=m`.
 * @param[in]     k     The number of elementary reflectors whose product defines the
 *                      matrix Q. `m>=k>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, row `m-k+i` must contain the vector which
 *                      defines the elementary reflector H(i), for i = 0, 1, ..., k-1, as
 *                      returned by CGERQF in the last k rows of its array argument
 *                      `A`.
 *                      On exit, the M-by-N matrix Q.
 * @param[in]     lda   The first dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in]     tau   Array of dimension (`k`).
 *                      `tau[i]` must contain the scalar factor of the elementary
 *                      reflector H(i), as returned by CGERQF.
 * @param[out]    work  Array of dimension (`max(1,lwork)`).
 *                      On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork The dimension of the array `work`. `lwork>=max(1,m)`.
 *                      For optimum performance `lwork>=m*NB`, where NB is the
 *                      optimal blocksize.
 *                      If `lwork=-1`, then a workspace query is assumed; the routine
 *                      only calculates the optimal size of the `work` array, returns
 *                      this value as the first entry of the `work` array, and no error
 *                      message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument has an illegal value
 */
void cungrq(const INT m, const INT n, const INT k,
            c64* restrict A, const INT lda,
            const c64* restrict tau,
            c64* restrict work, const INT lwork,
            INT* info)
{
    INT nb, nbmin, nx, iws, ldwork, lwkopt;
    INT i, ib, ii, iinfo, j, l;
    INT kk;
    INT lquery;
    const c64 ZERO = CMPLXF(0.0f, 0.0f);

    /* Test the input arguments */
    *info = 0;
    lquery = (lwork == -1);

    if (m < 0) {
        *info = -1;
    } else if (n < m) {
        *info = -2;
    } else if (k < 0 || k > m) {
        *info = -3;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -5;
    }

    if (*info == 0) {
        if (m <= 0) {
            lwkopt = 1;
        } else {
            nb = lapack_get_nb("UNGRQ");
            lwkopt = m * nb;
        }
        work[0] = (c64)sroundup_lwork(lwkopt);

        if (lwork < (m > 1 ? m : 1) && !lquery) {
            *info = -8;
        }
    }

    if (*info != 0) {
        xerbla("CUNGRQ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (m <= 0) {
        return;
    }

    nbmin = 2;
    nx = 0;
    iws = m;
    if (nb > 1 && nb < k) {
        /* Determine when to cross over from blocked to unblocked code. */
        nx = lapack_get_nx("UNGRQ");
        if (nx < 0) nx = 0;
        if (nx < k) {
            ldwork = m;
            iws = ldwork * nb;
            if (lwork < iws) {
                nb = lwork / ldwork;
                nbmin = lapack_get_nbmin("UNGRQ");
                if (nbmin < 2) nbmin = 2;
            }
        }
    }

    if (nb >= nbmin && nb < k && nx < k) {
        /* Use blocked code after the first block.
         * The last kk rows are handled by the block method. */
        kk = k < ((k - nx + nb - 1) / nb) * nb ? k : ((k - nx + nb - 1) / nb) * nb;

        /* Set A(0:m-kk-1, n-kk:n-1) to zero */
        for (j = n - kk; j < n; j++) {
            for (i = 0; i < m - kk; i++) {
                A[i + j * lda] = ZERO;
            }
        }
    } else {
        kk = 0;
    }

    /* Use unblocked code for the first or only block */
    cungr2(m - kk, n - kk, k - kk, A, lda, tau, work, &iinfo);

    if (kk > 0) {
        /* Use blocked code */
        ldwork = m;
        for (i = k - kk; i < k; i += nb) {
            ib = nb < k - i ? nb : k - i;
            ii = m - k + i;
            if (ii > 0) {
                /* Form the triangular factor of the block reflector
                 * H = H(i+ib-1) . . . H(i+1) H(i) */
                clarft("B", "R", n - k + i + ib, ib,
                       &A[ii + 0 * lda], lda,
                       &tau[i], work, ldwork);

                /* Apply H**H to A(0:m-k+i-1,0:n-k+i+ib-1) from the right */
                clarfb("R", "C", "B", "R",
                       ii, n - k + i + ib, ib,
                       &A[ii + 0 * lda], lda,
                       work, ldwork,
                       A, lda,
                       &work[ib], ldwork);
            }

            /* Apply H**H to columns 0:n-k+i+ib-1 of current block */
            cungr2(ib, n - k + i + ib, ib,
                   &A[ii + 0 * lda], lda,
                   &tau[i], work, &iinfo);

            /* Set columns n-k+i+ib:n-1 of current block to zero */
            for (l = n - k + i + ib; l < n; l++) {
                for (j = ii; j < ii + ib; j++) {
                    A[j + l * lda] = ZERO;
                }
            }
        }
    }

    work[0] = (c64)sroundup_lwork(iws);
}
