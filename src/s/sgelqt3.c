/**
 * @file sgelqt3.c
 * @brief SGELQT3 recursively computes a LQ factorization of a general
 *        real matrix using the compact WY representation of Q.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SGELQT3 recursively computes a LQ factorization of a real M-by-N
 * matrix A, using the compact WY representation of Q.
 *
 * Based on the algorithm of Elmroth and Gustavson,
 * IBM J. Res. Develop. Vol 44 No. 4 July 2000.
 *
 * @param[in]     m     The number of rows of the matrix A. `m<=n`.
 * @param[in]     n     The number of columns of the matrix A. `n>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the real M-by-N matrix A. On exit, the elements on
 *                      and below the diagonal contain the M-by-M lower triangular
 *                      matrix L; the elements above the diagonal are the rows of V.
 *                      See below for further details.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    T     Array of dimension (`ldt`, `m`).
 *                      The M-by-M upper triangular factor of the block reflector.
 *                      The elements on and above the diagonal contain the block
 *                      reflector T; the elements below the diagonal are not used.
 *                      See below for further details.
 * @param[in]     ldt   The leading dimension of the array `T`. `ldt>=max(1,m)`.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The matrix V stores the elementary reflectors H(i) in row i
 * above the diagonal. For example, if M=3 and N=5, the matrix V is
 *
 * .. code-block:: text
 *
 *     V = (  1  v0 v0 v0 v0 )
 *         (     1  v1 v1 v1 )
 *         (         1 v2 v2 )
 *
 * where the vi's represent the vectors which define H(i), which are returned
 * in the matrix A. The 1's along the diagonal of V are not stored in A. The
 * block reflector H is then given by
 *
 * .. code-block:: text
 *
 *     H = I - V * T * V**T
 *
 * where V**T is the transpose of V.
 *
 * For details of the algorithm, see Elmroth and Gustavson (cited above).
 * @endrst
 */
void sgelqt3(const INT m, const INT n,
             f32* restrict A, const INT lda,
             f32* restrict T, const INT ldt,
             INT* info)
{
    INT i, j, m1, m2, i1, j1, iinfo;

    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < m) {
        *info = -2;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -4;
    } else if (ldt < (m > 1 ? m : 1)) {
        *info = -6;
    }
    if (*info != 0) {
        xerbla("SGELQT3", -(*info));
        return;
    }

    if (m == 1) {

        /* Compute Householder transform when M=1 */
        slarfg(n, &A[0], &A[0 + (1 < n ? 1 : 0) * lda], lda, &T[0]);

    } else {

        /* Otherwise, split A into blocks... */
        m1 = m / 2;
        m2 = m - m1;
        i1 = (m1 < m - 1) ? m1 : m - 1;
        j1 = (m < n - 1) ? m : n - 1;

        /* Compute A(0:m1-1, 0:n-1) <- (Y1,R1,T1), where Q1 = I - Y1 T1 Y1^H */
        sgelqt3(m1, n, A, lda, T, ldt, &iinfo);

        /* Compute A(i1:m-1, 0:n-1) = A(i1:m-1, 0:n-1) Q1^H [workspace: T(i1:m-1, 0:m1-1)] */

        for (i = 0; i < m2; i++) {
            for (j = 0; j < m1; j++) {
                T[(i + m1) + j * ldt] = A[(i + m1) + j * lda];
            }
        }

        cblas_strmm(CblasColMajor, CblasRight, CblasUpper, CblasTrans, CblasUnit,
                    m2, m1, 1.0f, A, lda, &T[i1], ldt);

        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                    m2, m1, n - m1, 1.0f,
                    &A[i1 + i1 * lda], lda, &A[0 + i1 * lda], lda,
                    1.0f, &T[i1], ldt);

        cblas_strmm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                    m2, m1, 1.0f, T, ldt, &T[i1], ldt);

        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m2, n - m1, m1, -1.0f,
                    &T[i1], ldt, &A[0 + i1 * lda], lda,
                    1.0f, &A[i1 + i1 * lda], lda);

        cblas_strmm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasUnit,
                    m2, m1, 1.0f, A, lda, &T[i1], ldt);

        for (i = 0; i < m2; i++) {
            for (j = 0; j < m1; j++) {
                A[(i + m1) + j * lda] = A[(i + m1) + j * lda] - T[(i + m1) + j * ldt];
                T[(i + m1) + j * ldt] = 0.0f;
            }
        }

        /* Compute A(i1:m-1, i1:n-1) <- (Y2,R2,T2) where Q2 = I - Y2 T2 Y2^H */
        sgelqt3(m2, n - m1, &A[i1 + i1 * lda], lda,
                &T[i1 + i1 * ldt], ldt, &iinfo);

        /* Compute T3 = T(0:m1-1, i1:m-1) = -T1 Y1^H Y2 T2 */

        for (i = 0; i < m2; i++) {
            for (j = 0; j < m1; j++) {
                T[j + (i + m1) * ldt] = A[j + (i + m1) * lda];
            }
        }

        cblas_strmm(CblasColMajor, CblasRight, CblasUpper, CblasTrans, CblasUnit,
                    m1, m2, 1.0f, &A[i1 + i1 * lda], lda, &T[0 + i1 * ldt], ldt);

        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                    m1, m2, n - m, 1.0f,
                    &A[0 + j1 * lda], lda, &A[i1 + j1 * lda], lda,
                    1.0f, &T[0 + i1 * ldt], ldt);

        cblas_strmm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                    m1, m2, -1.0f, T, ldt, &T[0 + i1 * ldt], ldt);

        cblas_strmm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                    m1, m2, 1.0f, &T[i1 + i1 * ldt], ldt, &T[0 + i1 * ldt], ldt);

        /*
         * Y = (Y1,Y2); L = [ L1                 0  ];  T = [T1 T3]
         *                  [ A(i1:m-1, 0:m1-1)  L2 ]       [ 0 T2]
         */
    }
}
