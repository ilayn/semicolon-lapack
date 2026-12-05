/**
 * @file ssytrd.c
 * @brief SSYTRD reduces a real symmetric matrix to real symmetric
 *        tridiagonal form by an orthogonal similarity transformation.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"
#include "../include/lapack_tuning.h"

/**
 * SSYTRD reduces a real symmetric matrix A to real symmetric
 * tridiagonal form T by an orthogonal similarity transformation:
 * `Q**T * A * Q = T`.
 *
 * @param[in]     uplo
 *                       - `'U'`: Upper triangle of A is stored;
 *                       - `'L'`: Lower triangle of A is stored.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the symmetric matrix A. If `uplo='U'`, the
 *                       leading N-by-N upper triangular part of `A` contains the
 *                       upper triangular part of the matrix A, and the strictly
 *                       lower triangular part of `A` is not referenced. If
 *                       `uplo='L'`, the leading N-by-N lower triangular part of
 *                       `A` contains the lower triangular part of the matrix A,
 *                       and the strictly upper triangular part of `A` is not
 *                       referenced.
 *                       On exit, if `uplo='U'`, the diagonal and first
 *                       superdiagonal of `A` are overwritten by the corresponding
 *                       elements of the tridiagonal matrix T, and the elements
 *                       above the first superdiagonal, with the array `tau`,
 *                       represent the orthogonal matrix Q as a product of
 *                       elementary reflectors; if `uplo='L'`, the diagonal and
 *                       first subdiagonal of `A` are over-written by the
 *                       corresponding elements of the tridiagonal matrix T, and
 *                       the elements below the first subdiagonal, with the array
 *                       `tau`, represent the orthogonal matrix Q as a product of
 *                       elementary reflectors. See Further Details.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[out]    D      Array of dimension (`n`).
 *                       The diagonal elements of the tridiagonal matrix T:
 *                       `D[i] = A(i,i)`.
 * @param[out]    E      Array of dimension (`n-1`).
 *                       The off-diagonal elements of the tridiagonal matrix T:
 *                       `E[i] = A(i,i+1)` if `uplo='U'`, `E[i] = A(i+1,i)` if
 *                       `uplo='L'`.
 * @param[out]    tau    Array of dimension (`n-1`).
 *                       The scalar factors of the elementary reflectors (see
 *                       Further Details).
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`. `lwork>=1`.
 *                       For optimum performance `lwork>=n*nb`, where `nb` is the
 *                       optimal blocksize.
 *                       If `lwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the optimal size of the `work`
 *                       array, returns this value as the first entry of the
 *                       `work` array, and no error message related to `lwork`
 *                       is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * If ``uplo='U'``, the matrix Q is represented as a product of elementary
 * reflectors
 *
 * .. code-block:: text
 *
 *     Q = H(n-2) . . . H(1) H(0).
 *
 * Each H(i) has the form
 *
 * .. code-block:: text
 *
 *     H(i) = I - tau * v * v**T
 *
 * where tau is a real scalar, and v is a real vector with
 * v[i+1:n-1] = 0 and v[i] = 1; v[0:i-1] is stored on exit in
 * A[0:i-1, i+1], and tau in ``tau[i]``.
 *
 * If ``uplo='L'``, the matrix Q is represented as a product of elementary
 * reflectors
 *
 * .. code-block:: text
 *
 *     Q = H(0) H(1) . . . H(n-2).
 *
 * Each H(i) has the form
 *
 * .. code-block:: text
 *
 *     H(i) = I - tau * v * v**T
 *
 * where tau is a real scalar, and v is a real vector with
 * v[0:i] = 0 and v[i+1] = 1; v[i+2:n-1] is stored on exit in A[i+2:n-1, i],
 * and tau in ``tau[i]``.
 *
 * The contents of A on exit are illustrated by the following examples
 * with n = 5:
 *
 * .. code-block:: text
 *
 *     if uplo = 'U':                       if uplo = 'L':
 *
 *       (  d   e   v1  v2  v3 )              (  d                  )
 *       (      d   e   v2  v3 )              (  e   d              )
 *       (          d   e   v3 )              (  v0  e   d          )
 *       (              d   e  )              (  v0  v1  e   d      )
 *       (                  d  )              (  v0  v1  v2  e   d  )
 *
 * where d and e denote diagonal and off-diagonal elements of T, and vi
 * denotes an element of the vector defining H(i).
 * @endrst
 */
void ssytrd(const char* uplo, const INT n, f32* A, const INT lda,
            f32* D, f32* E, f32* tau, f32* work,
            const INT lwork, INT* info)
{
    const f32 ONE = 1.0f;

    INT upper, lquery;
    INT i, iinfo, iws, j, kk, ldwork = 1, lwkopt, nb, nbmin, nx;

    /* Test the input parameters */
    *info = 0;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    lquery = (lwork == -1);
    if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -4;
    } else if (lwork < 1 && !lquery) {
        *info = -9;
    }

    if (*info == 0) {
        /* Determine the block size. */
        nb = lapack_get_nb("SYTRD");
        lwkopt = (1 > n * nb) ? 1 : n * nb;
        work[0] = sroundup_lwork(lwkopt);
    }

    if (*info != 0) {
        xerbla("SSYTRD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (n == 0) {
        work[0] = 1.0f;
        return;
    }

    nx = n;
    if (nb > 1 && nb < n) {
        /* Determine when to cross over from blocked to unblocked code
           (last block is always handled by unblocked code). */
        nx = lapack_get_nx("SYTRD");
        nx = (nb > nx) ? nb : nx;
        if (nx < n) {
            /* Determine if workspace is large enough for blocked code. */
            ldwork = n;
            iws = ldwork * nb;
            if (lwork < iws) {
                /* Not enough workspace to use optimal NB: determine the
                   minimum value of NB, and reduce NB or force use of
                   unblocked code by setting NX = N. */
                nb = lwork / ldwork;
                if (nb < 1) nb = 1;
                nbmin = lapack_get_nbmin("SYTRD");
                if (nb < nbmin) {
                    nx = n;
                }
            }
        } else {
            nx = n;
        }
    } else {
        nb = 1;
    }

    if (upper) {
        /* Reduce the upper triangle of A.
           Columns 0:kk-1 are handled by the unblocked method. */

        kk = n - ((n - nx + nb - 1) / nb) * nb;

        for (i = n - nb; i >= kk; i -= nb) {
            /* Reduce columns i:i+nb-1 to tridiagonal form and form the
               matrix W which is needed to update the unreduced part of
               the matrix */

            slatrd(uplo, i + nb, nb, A, lda, E, tau, work, ldwork);

            /* Update the unreduced submatrix A(0:i-1, 0:i-1), using an
               update of the form:  A := A - V*W**T - W*V**T */
            cblas_ssyr2k(CblasColMajor, CblasUpper, CblasNoTrans,
                         i, nb, -ONE, &A[i * lda], lda,
                         work, ldwork, ONE, A, lda);

            /* Copy superdiagonal elements back into A, and diagonal
               elements into D */
            for (j = i; j < i + nb; j++) {
                A[(j - 1) + j * lda] = E[j - 1];
                D[j] = A[j + j * lda];
            }
        }

        /* Use unblocked code to reduce the last or only block */
        ssytd2(uplo, kk, A, lda, D, E, tau, &iinfo);
    } else {
        /* Reduce the lower triangle of A */

        for (i = 0; i < n - nx; i += nb) {
            /* Reduce columns i:i+nb-1 to tridiagonal form and form the
               matrix W which is needed to update the unreduced part of
               the matrix */

            slatrd(uplo, n - i, nb, &A[i + i * lda], lda, &E[i],
                   &tau[i], work, ldwork);

            /* Update the unreduced submatrix A(i+nb:n-1, i+nb:n-1), using
               an update of the form:  A := A - V*W**T - W*V**T */
            cblas_ssyr2k(CblasColMajor, CblasLower, CblasNoTrans,
                         n - i - nb, nb, -ONE,
                         &A[(i + nb) + i * lda], lda,
                         &work[nb], ldwork, ONE,
                         &A[(i + nb) + (i + nb) * lda], lda);

            /* Copy subdiagonal elements back into A, and diagonal
               elements into D */
            for (j = i; j < i + nb; j++) {
                A[(j + 1) + j * lda] = E[j];
                D[j] = A[j + j * lda];
            }
        }

        /* Use unblocked code to reduce the last or only block */
        ssytd2(uplo, n - i, &A[i + i * lda], lda, &D[i], &E[i],
               &tau[i], &iinfo);
    }

    work[0] = sroundup_lwork(lwkopt);
}
