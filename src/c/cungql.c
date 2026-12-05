/**
 * @file cungql.c
 * @brief CUNGQL generates all or part of the unitary matrix Q from
 *        a QL factorization determined by CGEQLF (blocked algorithm).
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CUNGQL generates an M-by-N complex matrix Q with orthonormal columns,
 * which is defined as the last N columns of a product of K elementary
 * reflectors of order M
 * @rst
 * .. code-block:: text
 *
 *     Q  =  H(k-1) . . . H(1) H(0)
 * @endrst
 * as returned by CGEQLF.
 *
 * @param[in]     m     The number of rows of the matrix Q. `m>=0`.
 * @param[in]     n     The number of columns of the matrix Q. `m>=n>=0`.
 * @param[in]     k     The number of elementary reflectors whose product defines the
 *                      matrix Q. `n>=k>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, column `n-k+i` must contain the vector which
 *                      defines the elementary reflector H(i), for i = 0, 1, ..., k-1, as
 *                      returned by CGEQLF in the last k columns of its array
 *                      argument `A`.
 *                      On exit, the M-by-N matrix Q.
 * @param[in]     lda   The first dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in]     tau   Array of dimension (`k`).
 *                      `tau[i]` must contain the scalar factor of the elementary
 *                      reflector H(i), as returned by CGEQLF.
 * @param[out]    work  Array of dimension (`max(1,lwork)`).
 *                      On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork The dimension of the array `work`. `lwork>=max(1,n)`.
 *                      For optimum performance `lwork>=n*NB`, where NB is the
 *                      optimal blocksize.
 *                      If `lwork=-1`, then a workspace query is assumed; the routine
 *                      only calculates the optimal size of the `work` array, returns
 *                      this value as the first entry of the `work` array, and no error
 *                      message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument has an illegal value
 */
void cungql(const INT m, const INT n, const INT k,
            c64* restrict A, const INT lda,
            const c64* restrict tau,
            c64* restrict work, const INT lwork,
            INT* info)
{
    INT nb, nbmin, nx, iws, ldwork, lwkopt;
    INT i, ib, iinfo, j, l;
    INT kk;
    INT lquery;
    const c64 ZERO = CMPLXF(0.0f, 0.0f);

    /* Test the input arguments */
    *info = 0;
    lquery = (lwork == -1);

    if (m < 0) {
        *info = -1;
    } else if (n < 0 || n > m) {
        *info = -2;
    } else if (k < 0 || k > n) {
        *info = -3;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -5;
    }

    if (*info == 0) {
        if (n == 0) {
            lwkopt = 1;
        } else {
            nb = lapack_get_nb("UNGQL");
            lwkopt = n * nb;
        }
        work[0] = (c64)sroundup_lwork(lwkopt);

        if (lwork < (n > 1 ? n : 1) && !lquery) {
            *info = -8;
        }
    }

    if (*info != 0) {
        xerbla("CUNGQL", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (n <= 0) {
        return;
    }

    nbmin = 2;
    nx = 0;
    iws = n;
    if (nb > 1 && nb < k) {
        /* Determine when to cross over from blocked to unblocked code. */
        nx = lapack_get_nx("UNGQL");
        if (nx < 0) nx = 0;
        if (nx < k) {
            ldwork = n;
            iws = ldwork * nb;
            if (lwork < iws) {
                nb = lwork / ldwork;
                nbmin = lapack_get_nbmin("UNGQL");
                if (nbmin < 2) nbmin = 2;
            }
        }
    }

    if (nb >= nbmin && nb < k && nx < k) {
        /* Use blocked code after the first block.
         * The last kk columns are handled by the block method. */
        kk = k < ((k - nx + nb - 1) / nb) * nb ? k : ((k - nx + nb - 1) / nb) * nb;

        /* Set A(m-kk:m-1, 0:n-kk-1) to zero */
        for (j = 0; j < n - kk; j++) {
            for (i = m - kk; i < m; i++) {
                A[i + j * lda] = ZERO;
            }
        }
    } else {
        kk = 0;
    }

    /* Use unblocked code for the first or only block */
    cung2l(m - kk, n - kk, k - kk, A, lda, tau, work, &iinfo);

    if (kk > 0) {
        /* Use blocked code */
        ldwork = n;
        for (i = k - kk; i < k; i += nb) {
            ib = nb < k - i ? nb : k - i;
            if (n - k + i > 0) {
                /* Form the triangular factor of the block reflector
                 * H = H(i+ib-1) . . . H(i+1) H(i) */
                clarft("B", "C", m - k + i + ib, ib,
                       &A[0 + (n - k + i) * lda], lda,
                       &tau[i], work, ldwork);

                /* Apply H to A(0:m-k+i+ib-1, 0:n-k+i-1) from the left */
                clarfb("L", "N", "B", "C",
                       m - k + i + ib, n - k + i, ib,
                       &A[0 + (n - k + i) * lda], lda,
                       work, ldwork,
                       A, lda,
                       &work[ib], ldwork);
            }

            /* Apply H to rows 0:m-k+i+ib-1 of current block */
            cung2l(m - k + i + ib, ib, ib,
                   &A[0 + (n - k + i) * lda], lda,
                   &tau[i], work, &iinfo);

            /* Set rows m-k+i+ib:m-1 of current block to zero */
            for (j = n - k + i; j < n - k + i + ib; j++) {
                for (l = m - k + i + ib; l < m; l++) {
                    A[l + j * lda] = ZERO;
                }
            }
        }
    }

    work[0] = (c64)iws;
}
