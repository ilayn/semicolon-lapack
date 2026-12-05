/**
 * @file cgebrd.c
 * @brief CGEBRD reduces a general complex matrix to bidiagonal form using a blocked algorithm.
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * CGEBRD reduces a general complex M-by-N matrix A to upper or lower
 * bidiagonal form B by a unitary transformation: `Q**H * A * P = B`.
 *
 * If `m>=n`, B is upper bidiagonal; if `m<n`, B is lower bidiagonal.
 *
 * @param[in]     m     The number of rows in the matrix A. `m>=0`.
 * @param[in]     n     The number of columns in the matrix A. `n>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the M-by-N general matrix to be reduced.
 *                      On exit,
 *                      if `m>=n`, the diagonal and the first superdiagonal are
 *                      overwritten with the upper bidiagonal matrix B; the
 *                      elements below the diagonal, with the array `tauq`, represent
 *                      the unitary matrix Q as a product of elementary
 *                      reflectors, and the elements above the first superdiagonal,
 *                      with the array `taup`, represent the unitary matrix P as
 *                      a product of elementary reflectors;
 *                      if `m<n`, the diagonal and the first subdiagonal are
 *                      overwritten with the lower bidiagonal matrix B; the
 *                      elements below the first subdiagonal, with the array `tauq`,
 *                      represent the unitary matrix Q as a product of
 *                      elementary reflectors, and the elements above the diagonal,
 *                      with the array `taup`, represent the unitary matrix P as
 *                      a product of elementary reflectors.
 *                      See Further Details.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    D     Array of dimension (`min(m,n)`).
 *                      The diagonal elements of the bidiagonal matrix B:
 *                      `D[i] = A(i,i)`.
 * @param[out]    E     Array of dimension (`min(m,n)-1`).
 *                      The off-diagonal elements of the bidiagonal matrix B:
 *                      if `m>=n`, `E[i] = A(i,i+1)` for i = 0,1,...,n-2;
 *                      if `m<n`, `E[i] = A(i+1,i)` for i = 0,1,...,m-2.
 * @param[out]    tauq  Array of dimension (`min(m,n)`).
 *                      The scalar factors of the elementary reflectors which
 *                      represent the unitary matrix Q. See Further Details.
 * @param[out]    taup  Array of dimension (`min(m,n)`).
 *                      The scalar factors of the elementary reflectors which
 *                      represent the unitary matrix P. See Further Details.
 * @param[out]    work  Array of dimension (`max(1,lwork)`).
 *                      On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork The length of the array `work`.
 *                      `lwork>=1`, if `min(m,n)=0`, and `lwork>=max(m,n)`, otherwise.
 *                      For optimum performance `lwork>=(m+n)*NB`, where NB
 *                      is the optimal blocksize.
 *                      If `lwork=-1`, then a workspace query is assumed; the routine
 *                      only calculates the optimal size of the `work` array, returns
 *                      this value as the first entry of the `work` array, and no error
 *                      message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                      - `info=0`: successful exit.
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *
 * @par Further Details:
 * @rst
 * The matrices Q and P are represented as products of elementary
 * reflectors:
 *
 * If m >= n,
 *
 * .. code-block:: text
 *
 *     Q = H(0) H(1) . . . H(n-1)  and  P = G(0) G(1) . . . G(n-2)
 *
 *     Each H(i) and G(i) has the form:
 *
 *     H(i) = I - tauq * v * v**H  and G(i) = I - taup * u * u**H
 *
 *     where tauq and taup are complex scalars, and v and u are complex
 *     vectors; v[0:i-1] = 0, v[i] = 1, and v[i+1:m-1] is stored on exit in A[i+1:m-1, i];
 *     u[0:i] = 0, u[i+1] = 1, and u[i+2:n-1] is stored on exit in A[i, i+2:n-1];
 *     tauq is stored in tauq[i] and taup in taup[i].
 *
 * If m < n,
 *
 * .. code-block:: text
 *
 *     Q = H(0) H(1) . . . H(m-2)  and  P = G(0) G(1) . . . G(m-1)
 *
 *     Each H(i) and G(i) has the form:
 *
 *     H(i) = I - tauq * v * v**H  and G(i) = I - taup * u * u**H
 *
 *     where tauq and taup are complex scalars, and v and u are complex
 *     vectors; v[0:i] = 0, v[i+1] = 1, and v[i+2:m-1] is stored on exit in A[i+2:m-1, i];
 *     u[0:i-1] = 0, u[i] = 1, and u[i+1:n-1] is stored on exit in A[i, i+1:n-1];
 *     tauq is stored in tauq[i] and taup in taup[i].
 *
 * The contents of A on exit are illustrated by the following examples:
 *
 * .. code-block:: text
 *
 *     m = 6 and n = 5 (m > n):          m = 5 and n = 6 (m < n):
 *
 *       (  d   e   u0  u0  u0 )           (  d   u0  u0  u0  u0  u0 )
 *       (  v0  d   e   u1  u1 )           (  e   d   u1  u1  u1  u1 )
 *       (  v0  v1  d   e   u2 )           (  v0  e   d   u2  u2  u2 )
 *       (  v0  v1  v2  d   e  )           (  v0  v1  e   d   u3  u3 )
 *       (  v0  v1  v2  v3  d  )           (  v0  v1  v2  e   d   u4 )
 *       (  v0  v1  v2  v3  v4 )
 *
 * where d and e denote diagonal and off-diagonal elements of B, vi
 * denotes an element of the vector defining H(i), and ui an element of
 * the vector defining G(i).
 * @endrst
 */
void cgebrd(const INT m, const INT n, c64* restrict A, const INT lda,
            f32* restrict D, f32* restrict E,
            c64* restrict tauq, c64* restrict taup,
            c64* restrict work, const INT lwork, INT* info)
{
    const c64 NEG_ONE = CMPLXF(-1.0f, 0.0f);
    const c64 ONE = CMPLXF(1.0f, 0.0f);

    INT i, j, iinfo;
    INT lquery, minmn, nb, nbmin, nx;
    INT ldwrkx, ldwrky, lwkmin, lwkopt, ws;

    /* Test the input parameters */
    *info = 0;
    minmn = (m < n) ? m : n;
    if (minmn == 0) {
        lwkmin = 1;
        lwkopt = 1;
    } else {
        lwkmin = (m > n) ? m : n;
        nb = lapack_get_nb("GEBRD");
        if (nb < 1) nb = 1;
        lwkopt = (m + n) * nb;
    }
    work[0] = sroundup_lwork(lwkopt);

    lquery = (lwork == -1);
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < ((1 > m) ? 1 : m)) {
        *info = -4;
    } else if (lwork < lwkmin && !lquery) {
        *info = -10;
    }
    if (*info < 0) {
        xerbla("CGEBRD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (minmn == 0) {
        work[0] = 1.0f;
        return;
    }

    ws = (m > n) ? m : n;
    ldwrkx = m;
    ldwrky = n;

    nb = lapack_get_nb("GEBRD");
    if (nb < 1) nb = 1;

    if (nb > 1 && nb < minmn) {
        /* Set the crossover point NX */
        nx = lapack_get_nx("GEBRD");
        if (nx < nb) nx = nb;

        /* Determine when to switch from blocked to unblocked code */
        if (nx < minmn) {
            ws = lwkopt;
            if (lwork < ws) {
                /* Not enough work space for the optimal NB, consider using
                 * a smaller block size */
                nbmin = lapack_get_nbmin("GEBRD");
                if (lwork >= (m + n) * nbmin) {
                    nb = lwork / (m + n);
                } else {
                    nb = 1;
                    nx = minmn;
                }
            }
        }
    } else {
        nx = minmn;
    }

    for (i = 0; i < minmn - nx; i += nb) {
        /*
         * Reduce rows and columns i:i+nb-1 to bidiagonal form and return
         * the matrices X and Y which are needed to update the unreduced
         * part of the matrix
         */
        clabrd(m - i, n - i, nb, &A[i + i * lda], lda, &D[i], &E[i],
               &tauq[i], &taup[i], work, ldwrkx,
               &work[ldwrkx * nb], ldwrky);

        /*
         * Update the trailing submatrix A[i+nb:m-1, i+nb:n-1], using an update
         * of the form  A := A - V*Y**H - X*U**H
         */
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    m - i - nb, n - i - nb, nb,
                    &NEG_ONE, &A[i + nb + i * lda], lda,
                    &work[ldwrkx * nb + nb], ldwrky,
                    &ONE, &A[i + nb + (i + nb) * lda], lda);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m - i - nb, n - i - nb, nb,
                    &NEG_ONE, &work[nb], ldwrkx,
                    &A[i + (i + nb) * lda], lda,
                    &ONE, &A[i + nb + (i + nb) * lda], lda);

        /* Copy diagonal and off-diagonal elements of B back into A */
        if (m >= n) {
            for (j = i; j < i + nb; j++) {
                A[j + j * lda] = D[j];
                A[j + (j + 1) * lda] = E[j];
            }
        } else {
            for (j = i; j < i + nb; j++) {
                A[j + j * lda] = D[j];
                A[j + 1 + j * lda] = E[j];
            }
        }
    }

    /* Use unblocked code to reduce the remainder of the matrix */
    cgebd2(m - i, n - i, &A[i + i * lda], lda, &D[i], &E[i],
           &tauq[i], &taup[i], work, &iinfo);
    work[0] = sroundup_lwork(ws);
}
