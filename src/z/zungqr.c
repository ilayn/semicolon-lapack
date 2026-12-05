/**
 * @file zungqr.c
 * @brief ZUNGQR generates all or part of the unitary matrix Q from
 *        a QR factorization determined by ZGEQRF (blocked algorithm).
 */

#include "semicolon_lapack_complex_double.h"
#include "../include/lapack_tuning.h"
#include <complex.h>

/**
 * ZUNGQR generates an M-by-N complex matrix Q with orthonormal columns,
 * which is defined as the first N columns of a product of K elementary
 * reflectors of order M
 * @rst
 * .. code-block:: text
 *
 *     Q  =  H(0) H(1) . . . H(k-1)
 * @endrst
 * as returned by ZGEQRF.
 *
 * @param[in]     m     The number of rows of the matrix Q. `m>=0`.
 * @param[in]     n     The number of columns of the matrix Q. `m>=n>=0`.
 * @param[in]     k     The number of elementary reflectors whose product defines the
 *                      matrix Q. `n>=k>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, column i must contain the vector which
 *                      defines the elementary reflector H(i), for i = 0,1,...,k-1, as
 *                      returned by ZGEQRF in the first k columns of its array
 *                      argument `A`.
 *                      On exit, the M-by-N matrix Q.
 * @param[in]     lda   The first dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in]     tau   Array of dimension (`k`).
 *                      `tau[i]` must contain the scalar factor of the elementary
 *                      reflector H(i), as returned by ZGEQRF.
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
void zungqr(const INT m, const INT n, const INT k,
            c128* restrict A, const INT lda,
            const c128* restrict tau,
            c128* restrict work, const INT lwork,
            INT* info)
{
    INT nb, nbmin, nx, iws, ldwork, lwkopt;
    INT i, ib, iinfo, j, l;
    INT ki, kk;
    INT lquery;
    const c128 ZERO = CMPLX(0.0, 0.0);

    *info = 0;
    nb = lapack_get_nb("UNGQR");
    lwkopt = (n > 1 ? n : 1) * nb;
    work[0] = CMPLX((f64)lwkopt, 0.0);
    lquery = (lwork == -1);

    if (m < 0) {
        *info = -1;
    } else if (n < 0 || n > m) {
        *info = -2;
    } else if (k < 0 || k > n) {
        *info = -3;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -5;
    } else if (lwork < (n > 1 ? n : 1) && !lquery) {
        *info = -8;
    }
    if (*info != 0) {
        xerbla("ZUNGQR", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (n <= 0) {
        work[0] = CMPLX(1.0, 0.0);
        return;
    }

    nbmin = 2;
    nx = 0;
    iws = n;
    if (nb > 1 && nb < k) {
        /* Determine when to cross over from blocked to unblocked code. */
        nx = lapack_get_nx("UNGQR");
        if (nx < 0) nx = 0;
        if (nx < k) {
            ldwork = n;
            iws = ldwork * nb;
            if (lwork < iws) {
                nb = lwork / ldwork;
                nbmin = lapack_get_nbmin("UNGQR");
                if (nbmin < 2) nbmin = 2;
            }
        }
    }

    if (nb >= nbmin && nb < k && nx < k) {
        /* Use blocked code after the last block.
         * The first kk columns are handled by the block method. */
        ki = ((k - nx - 1) / nb) * nb;
        kk = k < ki + nb ? k : ki + nb;

        /* Set A(0:kk-1, kk:n-1) to zero */
        for (j = kk; j < n; j++) {
            for (i = 0; i < kk; i++) {
                A[i + j * lda] = ZERO;
            }
        }
    } else {
        kk = 0;
    }

    /* Use unblocked code for the last or only block */
    if (kk < n) {
        zung2r(m - kk, n - kk, k - kk,
               &A[kk + kk * lda], lda,
               &tau[kk], work, &iinfo);
    }

    if (kk > 0) {
        /* Use blocked code */
        ldwork = n;
        for (i = ki; i >= 0; i -= nb) {
            ib = nb < k - i ? nb : k - i;
            if (i + ib < n) {
                /* Form the triangular factor of the block reflector
                 * H = H(i) H(i+1) . . . H(i+ib-1) */
                zlarft("F", "C", m - i, ib,
                       &A[i + i * lda], lda,
                       &tau[i], work, ldwork);

                /* Apply H to A(i:m-1, i+ib:n-1) from the left */
                zlarfb("L", "N", "F", "C",
                       m - i, n - i - ib, ib,
                       &A[i + i * lda], lda,
                       work, ldwork,
                       &A[i + (i + ib) * lda], lda,
                       &work[ib], ldwork);
            }

            /* Apply H to rows i:m-1 of current block */
            zung2r(m - i, ib, ib, &A[i + i * lda], lda,
                   &tau[i], work, &iinfo);

            /* Set rows 0:i-1 of current block to zero */
            for (j = i; j < i + ib; j++) {
                for (l = 0; l < i; l++) {
                    A[l + j * lda] = ZERO;
                }
            }
        }
    }

    work[0] = CMPLX((f64)iws, 0.0);
}
