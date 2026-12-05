/**
 * @file cgeqrf.c
 * @brief CGEQRF computes a QR factorization of a general M-by-N matrix
 *        using a blocked algorithm.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CGEQRF computes a QR factorization of a complex M-by-N matrix A:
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
 *                      contain the min(M,N)-by-N upper trapezoidal matrix R (R is
 *                      upper triangular if `m>=n`); the elements below the diagonal,
 *                      with the array `tau`, represent the unitary matrix Q as a
 *                      product of min(m,n) elementary reflectors (see Further
 *                      Details).
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    tau   Array of dimension (`min(m,n)`).
 *                      The scalar factors of the elementary reflectors (see Further
 *                      Details).
 * @param[out]    work  Array of dimension (`max(1,lwork)`).
 *                      On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 *                      For an empty matrix (`min(m,n)=0`), the workspace query
 *                      returns `work[0]=1`.
 * @param[in]     lwork The dimension of the array `work`.
 *                      Minimum workspace size required:
 *                      if `min(m,n)=0`, then `lwork>=1`, else `lwork>=n`.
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
 *     Q = H(0) H(1) . . . H(k-1), where k = min(m,n).
 *
 *     Each H(i) has the form
 *
 *     H(i) = I - tau * v * v**H
 *
 *     where tau is a complex scalar, and v is a complex vector with
 *     v[0:i-1] = 0 and v[i] = 1; v[i+1:m-1] is stored on exit in A[i+1:m-1, i],
 *     and tau in tau[i].
 * @endrst
 */
void cgeqrf(const INT m, const INT n,
            c64* restrict A, const INT lda,
            c64* restrict tau,
            c64* restrict work, const INT lwork,
            INT* info)
{
    INT k, nb, nbmin, nx, iws, ldwork, lwkopt;
    INT i, ib, iinfo;
    INT lquery;

    /* Test the input arguments */
    k = m < n ? m : n;
    *info = 0;
    nb = lapack_get_nb("GEQRF");
    lquery = (lwork == -1);
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < (1 > m ? 1 : m)) {
        *info = -4;
    } else if (!lquery) {
        if (lwork <= 0 || (m > 0 && lwork < (1 > n ? 1 : n))) {
            *info = -7;
        }
    }
    if (*info != 0) {
        xerbla("CGEQRF", -(*info));
        return;
    } else if (lquery) {
        if (k == 0) {
            lwkopt = 1;
        } else {
            lwkopt = n * nb;
        }
        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
        return;
    }

    /* Quick return if possible */
    if (k == 0) {
        work[0] = 1.0f;
        return;
    }

    nbmin = 2;
    nx = 0;
    iws = n;
    ldwork = n;

    if (nb > 1 && nb < k) {
        /* Determine when to cross over from blocked to unblocked code. */
        nx = lapack_get_nx("GEQRF");
        if (nx < 0) nx = 0;
        if (nx < k) {
            /* Determine if workspace is large enough for blocked code */
            iws = n * nb;
            if (lwork < iws) {
                /* Not enough workspace to use optimal NB:  reduce NB and
                 * determine the minimum value of NB. */
                nb = lwork / n;
                nbmin = lapack_get_nbmin("GEQRF");
                if (nbmin < 2) nbmin = 2;
            }
        }
    }

    if (nb >= nbmin && nb < k && nx < k) {
        /* Use blocked code initially */
        for (i = 0; i < k - nx; i += nb) {
            ib = (k - i) < nb ? (k - i) : nb;

            /* Compute the QR factorization of the current block
             * A(i:m-1, i:i+ib-1) */
            cgeqr2(m - i, ib, &A[i + i * lda], lda, &tau[i], work, &iinfo);

            if (i + ib < n) {
                /* Form the triangular factor of the block reflector
                 * H = H(i) H(i+1) . . . H(i+ib-1) */
                clarft("F", "C", m - i, ib,
                       &A[i + i * lda], lda, &tau[i], work, ldwork);

                /* Apply H**H to A(i:m-1, i+ib:n-1) from the left */
                clarfb("L", "C", "F", "C",
                       m - i, n - i - ib, ib,
                       &A[i + i * lda], lda,
                       work, ldwork,
                       &A[i + (i + ib) * lda], lda,
                       &work[ib], ldwork);
            }
        }
    } else {
        i = 0;
    }

    /* Use unblocked code to factor the last or only block. */
    if (i < k) {
        cgeqr2(m - i, n - i, &A[i + i * lda], lda, &tau[i], work, &iinfo);
    }

    work[0] = CMPLXF(sroundup_lwork(iws), 0.0f);
}
