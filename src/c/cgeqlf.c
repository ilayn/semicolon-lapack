/**
 * @file cgeqlf.c
 * @brief CGEQLF computes a QL factorization of a general M-by-N matrix
 *        using a blocked algorithm.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CGEQLF computes a QL factorization of a complex M-by-N matrix A:
 * `A = Q * L`.
 *
 * @param[in]     m     The number of rows of the matrix `A`. `m>=0`.
 * @param[in]     n     The number of columns of the matrix `A`. `n>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the M-by-N matrix A.
 *                      On exit,
 *                      if `m>=n`, the lower triangle of the subarray
 *                      `A[m-n:m-1, 0:n-1]` contains the N-by-N lower triangular matrix L;
 *                      if `m<=n`, the elements on and below the (n-m)-th
 *                      superdiagonal contain the M-by-N lower trapezoidal matrix L;
 *                      the remaining elements, with the array `tau`, represent the
 *                      unitary matrix Q as a product of elementary reflectors
 *                      (see Further Details).
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    tau   Array of dimension (`min(m,n)`).
 *                      The scalar factors of the elementary reflectors (see Further
 *                      Details).
 * @param[out]    work  Array of dimension (`max(1,lwork)`).
 *                      On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork The dimension of the array `work`.
 *                      `lwork>=1`, if `min(m,n)=0`, and `lwork>=n`, otherwise.
 *                      For optimum performance `lwork>=n*NB`, where NB is
 *                      the optimal blocksize.
 *                      If `lwork=-1`, then a workspace query is assumed; the routine
 *                      only calculates the optimal size of the `work` array, returns
 *                      this value as the first entry of the `work` array, and no error
 *                      message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The matrix Q is represented as a product of elementary reflectors
 *
 * .. code-block:: text
 *
 *     Q = H(k-1) . . . H(1) H(0), where k = min(m,n).
 *
 *     Each H(i) has the form
 *
 *     H(i) = I - tau * v * v**H
 *
 *     where tau is a complex scalar, and v is a complex vector with
 *     v[m-k+i+1:m-1] = 0 and v[m-k+i] = 1; v[0:m-k+i-1] is stored on exit in
 *     A[0:m-k+i-1, n-k+i], and tau in tau[i].
 * @endrst
 */
void cgeqlf(const INT m, const INT n,
            c64* restrict A, const INT lda,
            c64* restrict tau,
            c64* restrict work, const INT lwork,
            INT* info)
{
    INT k, nb, nbmin, nx, iws, ldwork;
    INT i, ib, iinfo;
    INT ki, kk, mu, nu;
    INT lquery;

    /* Test the input arguments */
    *info = 0;
    k = m < n ? m : n;
    lquery = (lwork == -1);

    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -4;
    }

    if (*info == 0) {
        if (k == 0) {
            work[0] = 1.0f;
        } else {
            nb = lapack_get_nb("GEQLF");
            work[0] = (c64)sroundup_lwork(n * nb);
        }
        if (!lquery && lwork < (k > 0 ? (n > 1 ? n : 1) : 1)) {
            *info = -7;
        }
    }

    if (*info != 0) {
        xerbla("CGEQLF", -(*info));
        return;
    }

    if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (k == 0) {
        return;
    }

    nb = lapack_get_nb("GEQLF");
    nbmin = 2;
    nx = 1;
    iws = n;
    ldwork = n;

    if (nb > 1 && nb < k) {
        /* Determine when to cross over from blocked to unblocked code. */
        nx = lapack_get_nx("GEQLF");
        if (nx < 0) nx = 0;
        if (nx < k) {
            iws = n * nb;
            if (lwork < iws) {
                nb = lwork / n;
                nbmin = lapack_get_nbmin("GEQLF");
                if (nbmin < 2) nbmin = 2;
            }
        }
    }

    if (nb >= nbmin && nb < k && nx < k) {
        /* Use blocked code initially.
         * The last kk columns are handled by the block method. */
        ki = ((k - nx - 1) / nb) * nb;
        kk = k < ki + nb ? k : ki + nb;

        for (i = k - kk + ki; i >= k - kk; i -= nb) {
            ib = (k - i) < nb ? (k - i) : nb;

            /* Compute the QL factorization of the current block
             * A(0:m-k+i+ib-1, n-k+i:n-k+i+ib-1) */
            cgeql2(m - k + i + ib, ib,
                   &A[0 + (n - k + i) * lda], lda,
                   &tau[i], work, &iinfo);

            if (n - k + i > 0) {
                /* Form the triangular factor of the block reflector
                 * H = H(i+ib-1) . . . H(i+1) H(i) */
                clarft("B", "C", m - k + i + ib, ib,
                       &A[0 + (n - k + i) * lda], lda,
                       &tau[i], work, ldwork);

                /* Apply H**H to A(0:m-k+i+ib-1, 0:n-k+i-1) from the left */
                clarfb("L", "C", "B", "C",
                       m - k + i + ib, n - k + i, ib,
                       &A[0 + (n - k + i) * lda], lda,
                       work, ldwork,
                       A, lda,
                       &work[ib], ldwork);
            }
        }

        mu = m - kk;
        nu = n - kk;
    } else {
        mu = m;
        nu = n;
    }

    /* Use unblocked code to factor the last or only block. */
    if (mu > 0 && nu > 0) {
        cgeql2(mu, nu, A, lda, tau, work, &iinfo);
    }

    work[0] = (c64)sroundup_lwork(iws);
}
