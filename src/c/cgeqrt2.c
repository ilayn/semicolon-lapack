/**
 * @file cgeqrt2.c
 * @brief CGEQRT2 computes a QR factorization of a general complex matrix using
 *        the compact WY representation of Q.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CGEQRT2 computes a QR factorization of a complex M-by-N matrix A,
 * using the compact WY representation of Q.
 *
 * @param[in]     m     The number of rows of the matrix A. `m>=n`.
 * @param[in]     n     The number of columns of the matrix A. `n>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the complex M-by-N matrix A. On exit, the elements on
 *                      and above the diagonal contain the N-by-N upper triangular
 *                      matrix R; the elements below the diagonal are the columns of V.
 *                      See below for further details.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    T     Array of dimension (`ldt`, `n`).
 *                      The N-by-N upper triangular factor of the block reflector.
 *                      The elements on and above the diagonal contain the block
 *                      reflector T; the elements below the diagonal are not used.
 *                      See below for further details.
 * @param[in]     ldt   The leading dimension of the array `T`. `ldt>=max(1,n)`.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The matrix V stores the elementary reflectors H(i) in column i
 * below the diagonal. For example, if M=5 and N=3, the matrix V is
 *
 * .. code-block:: text
 *
 *     V = (  1       )
 *         ( v0  1    )
 *         ( v0 v1  1 )
 *         ( v0 v1 v2 )
 *         ( v0 v1 v2 )
 *
 * where the vi's represent the vectors which define H(i), which are returned
 * in the matrix A. The 1's along the diagonal of V are not stored in A. The
 * block reflector H is then given by
 *
 * .. code-block:: text
 *
 *     H = I - V * T * V**H
 *
 * where V**H is the conjugate transpose of V.
 * @endrst
 */
void cgeqrt2(const INT m, const INT n,
             c64* restrict A, const INT lda,
             c64* restrict T, const INT ldt,
             INT* info)
{
    const c64 ONE = CMPLXF(1.0f, 0.0f);
    const c64 ZERO = CMPLXF(0.0f, 0.0f);

    INT i, k;
    c64 aii, alpha;

    /* Test the input arguments */
    *info = 0;
    if (n < 0) {
        *info = -2;
    } else if (m < n) {
        *info = -1;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -4;
    } else if (ldt < (n > 1 ? n : 1)) {
        *info = -6;
    }
    if (*info != 0) {
        xerbla("CGEQRT2", -(*info));
        return;
    }

    k = m < n ? m : n;

    for (i = 0; i < k; i++) {
        /* Generate elem. refl. H(i) to annihilate A(i+1:m-1, i), tau(i) -> T(i, 0) */
        clarfg(m - i, &A[i + i * lda],
               &A[((i + 1) < m ? (i + 1) : i) + i * lda], 1,
               &T[i + 0 * ldt]);

        if (i < n - 1) {
            /* Apply H(i) to A(i:m-1, i+1:n-1) from the left */
            aii = A[i + i * lda];
            A[i + i * lda] = ONE;

            /* W(0:n-i-2) := A(i:m-1, i+1:n-1)^H * A(i:m-1, i) [W = T(:, n-1)] */
            cblas_cgemv(CblasColMajor, CblasConjTrans,
                        m - i, n - i - 1, &ONE,
                        &A[i + (i + 1) * lda], lda,
                        &A[i + i * lda], 1,
                        &ZERO, &T[0 + (n - 1) * ldt], 1);

            /* A(i:m-1, i+1:n-1) = A(i:m-1, i+1:n-1) + alpha*A(i:m-1, i)*W(0:n-i-2)^H */
            alpha = -conjf(T[i + 0 * ldt]);
            cblas_cgerc(CblasColMajor,
                        m - i, n - i - 1, &alpha,
                        &A[i + i * lda], 1,
                        &T[0 + (n - 1) * ldt], 1,
                        &A[i + (i + 1) * lda], lda);

            A[i + i * lda] = aii;
        }
    }

    for (i = 1; i < n; i++) {
        aii = A[i + i * lda];
        A[i + i * lda] = ONE;

        /* T(0:i-1, i) := alpha * A(i:m-1, 0:i-1)**H * A(i:m-1, i) */
        alpha = -T[i + 0 * ldt];
        cblas_cgemv(CblasColMajor, CblasConjTrans,
                    m - i, i, &alpha,
                    &A[i + 0 * lda], lda,
                    &A[i + i * lda], 1,
                    &ZERO, &T[0 + i * ldt], 1);

        A[i + i * lda] = aii;

        /* T(0:i-1, i) := T(0:i-1, 0:i-1) * T(0:i-1, i) */
        cblas_ctrmv(CblasColMajor, CblasUpper, CblasNoTrans, CblasNonUnit,
                    i, T, ldt, &T[0 + i * ldt], 1);

        /* T(i, i) = tau(i) */
        T[i + i * ldt] = T[i + 0 * ldt];
        T[i + 0 * ldt] = ZERO;
    }
}
