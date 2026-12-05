/**
 * @file zgeqp3.c
 * @brief ZGEQP3 computes a QR factorization with column pivoting of a
 *        matrix A: A*P = Q*R using Level 3 BLAS.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZGEQP3 computes a QR factorization with column pivoting of a
 * matrix A:  `A*P = Q*R`  using Level 3 BLAS.
 *
 * @param[in]     m     The number of rows of the matrix A. `m>=0`.
 * @param[in]     n     The number of columns of the matrix A. `n>=0`.
 * @param[in,out] A     Array of dimension `(lda,n)`.
 *                      On entry, the `m`-by-`n` matrix A.
 *                      On exit, the upper triangle of the array contains the
 *                      `min(m,n)`-by-`n` upper trapezoidal matrix R; the elements below
 *                      the diagonal, together with the array `tau`, represent the
 *                      unitary matrix Q as a product of `min(m,n)` elementary
 *                      reflectors.
 * @param[in]     lda   The leading dimension of the array A. `lda>=max(1,m)`.
 * @param[in,out] jpvt  Array of dimension `n`.
 *                      On entry, if `jpvt[j]!=0`, column j of A is permuted
 *                      to the front of `A*P` (a leading column); if `jpvt[j]=0`,
 *                      column j of A is a free column.
 *                      On exit, if `jpvt[j]=k`, then column j of `A*P` was
 *                      column k of A.
 * @param[out]    tau   Array of dimension `min(m,n)`.
 *                      The scalar factors of the elementary reflectors.
 * @param[out]    work  Array of dimension `max(1,lwork)`.
 *                      On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork The dimension of the array `work`. `lwork>=n+1`.
 *                      For optimal performance `lwork>=(n+1)*nb`, where `nb`
 *                      is the optimal blocksize.
 *                      If `lwork=-1`, then a workspace query is assumed; the routine
 *                      only calculates the optimal size of the `work` array, returns
 *                      this value as the first entry of the `work` array, and no error
 *                      message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork Array of dimension `2*n`.
 * @param[out]    info
 *                      - `info=0`: successful exit.
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *
 * @par Further Details:
 * @rst
 * The matrix Q is represented as a product of elementary reflectors
 *
 * .. code-block:: text
 *
 *     Q = H(0) H(1) . . . H(k-1), where k = min(m,n).
 *
 * Each H(i) has the form
 *
 * .. code-block:: text
 *
 *     H(i) = I - tau * v * v**H
 *
 * where tau is a complex scalar, and v is a real/complex vector
 * with v[0:i-1] = 0 and v[i] = 1; v[i+1:m-1] is stored on exit in
 * A[i+1:m-1, i], and tau in ``tau[i]``.
 * @endrst
 */
void zgeqp3(const INT m, const INT n,
            c128* restrict A, const INT lda,
            INT* restrict jpvt,
            c128* restrict tau,
            c128* restrict work, const INT lwork,
            f64* restrict rwork,
            INT* info)
{
    INT iws, lwkopt, minmn, minws, na, nb, nbmin, nfxd, nx;
    INT sm, sn, sminmn, topbmn;
    INT j, jb, fjb;
    INT lquery;
    INT iinfo;

    /* Test input arguments */
    *info = 0;
    lquery = (lwork == -1);

    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -4;
    }

    if (*info == 0) {
        minmn = m < n ? m : n;
        if (minmn == 0) {
            iws = 1;
            lwkopt = 1;
        } else {
            iws = n + 1;
            /* ILAENV(1, 'ZGEQRF', ' ', M, N, -1, -1) -> NB for GEQRF */
            nb = lapack_get_nb("GEQRF");
            lwkopt = (n + 1) * nb;
        }
        work[0] = (c128)lwkopt;

        if ((lwork < iws) && !lquery) {
            *info = -8;
        }
    }

    if (*info != 0) {
        xerbla("ZGEQP3", -(*info));
        return;
    }

    if (lquery) {
        return;
    }

    /*
     * Move initial columns up front.
     */
    nfxd = 0;
    for (j = 0; j < n; j++) {
        if (jpvt[j] != 0) {
            if (j != nfxd) {
                cblas_zswap(m, &A[j * lda], 1, &A[nfxd * lda], 1);
                jpvt[j] = jpvt[nfxd];
                jpvt[nfxd] = j;
            } else {
                jpvt[j] = j;
            }
            nfxd++;
        } else {
            jpvt[j] = j;
        }
    }

    /* Quick return if possible */
    if (minmn == 0) {
        return;
    }

    /*
     * Factorize fixed columns
     * =======================
     *
     * Compute the QR factorization of fixed columns and update
     * remaining columns.
     */
    if (nfxd > 0) {
        na = m < nfxd ? m : nfxd;

        zgeqrf(m, na, A, lda, tau, work, lwork, &iinfo);
        iws = iws > (INT)creal(work[0]) ? iws : (INT)creal(work[0]);

        if (na < n) {
            zunmqr("L", "C", m, n - na, na, A, lda, tau,
                   &A[na * lda], lda, work, lwork, &iinfo);
        }
    }

    /*
     * Factorize free columns
     * ======================
     */
    if (nfxd < minmn) {

        sm = m - nfxd;
        sn = n - nfxd;
        sminmn = minmn - nfxd;

        /* Determine the block size. */
        /* ILAENV(1, 'ZGEQRF', ' ', SM, SN, -1, -1) -> NB for GEQRF */
        nb = lapack_get_nb("GEQRF");
        nbmin = 2;
        nx = 0;

        if ((nb > 1) && (nb < sminmn)) {

            /* Determine when to cross over from blocked to unblocked code. */
            /* ILAENV(3, 'ZGEQRF', ' ', SM, SN, -1, -1) -> NX for GEQRF */
            nx = lapack_get_nx("GEQRF");
            nx = 0 > nx ? 0 : nx;

            if (nx < sminmn) {

                /* Determine if workspace is large enough for blocked code. */
                minws = (sn + 1) * nb;
                if (lwork < minws) {

                    /*
                     * Not enough workspace to use optimal NB: Reduce NB and
                     * determine the minimum value of NB.
                     */
                    nb = lwork / (sn + 1);
                    /* ILAENV(2, 'ZGEQRF', ' ', SM, SN, -1, -1) -> NBMIN for GEQRF */
                    nbmin = lapack_get_nbmin("GEQRF");
                    nbmin = 2 > nbmin ? 2 : nbmin;
                }
            }
        }

        /*
         * Initialize partial column norms. The first N elements of work
         * store the exact column norms.
         */
        for (j = nfxd; j < n; j++) {
            rwork[j] = cblas_dznrm2(sm, &A[nfxd + j * lda], 1);
            rwork[n + j] = rwork[j];
        }

        if ((nb >= nbmin) && (nb < sminmn) && (nx < sminmn)) {

            /*
             * Use blocked code initially.
             */
            j = nfxd;

            /* Compute factorization: while loop. */
            topbmn = minmn - nx;

            while (j < topbmn) {
                jb = nb < (topbmn - j) ? nb : (topbmn - j);

                /*
                 * Factorize JB columns among columns j:n-1.
                 */
                zlaqps(m, n - j, j, jb, &fjb,
                       &A[j * lda], lda,
                       &jpvt[j], &tau[j],
                       &rwork[j], &rwork[n + j],
                       &work[0], &work[jb],
                       n - j);

                j = j + fjb;
            }
        } else {
            j = nfxd;
        }

        /*
         * Use unblocked code to factor the last or only block.
         */
        if (j < minmn) {
            zlaqp2(m, n - j, j,
                   &A[j * lda], lda,
                   &jpvt[j], &tau[j],
                   &rwork[j], &rwork[n + j],
                   &work[0]);
        }
    }

    work[0] = (c128)lwkopt;
}
