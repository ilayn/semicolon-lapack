/**
 * @file cgebd2.c
 * @brief CGEBD2 reduces a general matrix to bidiagonal form using an unblocked algorithm.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>

/**
 * CGEBD2 reduces a complex general m by n matrix A to upper or lower
 * real bidiagonal form B by a unitary transformation: `Q**H * A * P = B`.
 *
 * If `m>=n`, B is upper bidiagonal; if `m<n`, B is lower bidiagonal.
 *
 * @param[in]     m     The number of rows in the matrix A. `m>=0`.
 * @param[in]     n     The number of columns in the matrix A. `n>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the m by n general matrix to be reduced.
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
 * @param[out]    work  Array of dimension (`max(m,n)`).
 * @param[out]    info
 *                      - `info=0`: successful exit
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
 *     where tauq and taup are complex scalars, v and u are complex vectors;
 *     v[0:i] = 0, v[i+1] = 1, and v[i+2:m-1] is stored on exit in A[i+2:m-1, i];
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
void cgebd2(const INT m, const INT n, c64* restrict A, const INT lda,
            f32* restrict D, f32* restrict E,
            c64* restrict tauq, c64* restrict taup,
            c64* restrict work, INT* info)
{
    const c64 ZERO = CMPLXF(0.0f, 0.0f);
    INT i;
    c64 alpha;

    /* Test the input parameters */
    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < ((1 > m) ? 1 : m)) {
        *info = -4;
    }
    if (*info < 0) {
        xerbla("CGEBD2", -(*info));
        return;
    }

    if (m >= n) {
        /* Reduce to upper bidiagonal form */
        for (i = 0; i < n; i++) {

            /* Generate elementary reflector H(i) to annihilate A[i+1:m-1, i] */
            alpha = A[i + i * lda];
            clarfg(m - i, &alpha, &A[((i + 1) < m ? (i + 1) : (m - 1)) + i * lda], 1,
                   &tauq[i]);
            D[i] = crealf(alpha);

            /* Apply H(i)**H to A[i:m-1, i+1:n-1] from the left */
            if (i < n - 1)
                clarf1f("Left", m - i, n - i - 1, &A[i + i * lda], 1,
                        conjf(tauq[i]), &A[i + (i + 1) * lda], lda, work);
            A[i + i * lda] = CMPLXF(D[i], 0.0f);

            if (i < n - 1) {

                /* Generate elementary reflector G(i) to annihilate A[i, i+2:n-1] */
                clacgv(n - i - 1, &A[i + (i + 1) * lda], lda);
                alpha = A[i + (i + 1) * lda];
                clarfg(n - i - 1, &alpha, &A[i + ((i + 2) < n ? (i + 2) : (n - 1)) * lda], lda,
                       &taup[i]);
                E[i] = crealf(alpha);

                /* Apply G(i) to A[i+1:m-1, i+1:n-1] from the right */
                clarf1f("Right", m - i - 1, n - i - 1, &A[i + (i + 1) * lda], lda,
                        taup[i], &A[i + 1 + (i + 1) * lda], lda, work);
                clacgv(n - i - 1, &A[i + (i + 1) * lda], lda);
                A[i + (i + 1) * lda] = CMPLXF(E[i], 0.0f);
            } else {
                taup[i] = ZERO;
            }
        }
    } else {
        /* Reduce to lower bidiagonal form */
        for (i = 0; i < m; i++) {

            /* Generate elementary reflector G(i) to annihilate A[i, i+1:n-1] */
            clacgv(n - i, &A[i + i * lda], lda);
            alpha = A[i + i * lda];
            clarfg(n - i, &alpha, &A[i + ((i + 1) < n ? (i + 1) : (n - 1)) * lda], lda,
                   &taup[i]);
            D[i] = crealf(alpha);

            /* Apply G(i) to A[i+1:m-1, i:n-1] from the right */
            if (i < m - 1)
                clarf1f("Right", m - i - 1, n - i, &A[i + i * lda], lda, taup[i],
                        &A[i + 1 + i * lda], lda, work);
            clacgv(n - i, &A[i + i * lda], lda);
            A[i + i * lda] = CMPLXF(D[i], 0.0f);

            if (i < m - 1) {

                /* Generate elementary reflector H(i) to annihilate A[i+2:m-1, i] */
                alpha = A[i + 1 + i * lda];
                clarfg(m - i - 1, &alpha, &A[((i + 2) < m ? (i + 2) : (m - 1)) + i * lda], 1,
                       &tauq[i]);
                E[i] = crealf(alpha);

                /* Apply H(i)**H to A[i+1:m-1, i+1:n-1] from the left */
                clarf1f("Left", m - i - 1, n - i - 1, &A[i + 1 + i * lda], 1,
                        conjf(tauq[i]), &A[i + 1 + (i + 1) * lda], lda,
                        work);
                A[i + 1 + i * lda] = CMPLXF(E[i], 0.0f);
            } else {
                tauq[i] = ZERO;
            }
        }
    }
}
