/**
 * @file cgeqrt3.c
 * @brief CGEQRT3 recursively computes a QR factorization of a general
 *        complex matrix using the compact WY representation of Q.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CGEQRT3 recursively computes a QR factorization of a complex M-by-N
 * matrix A, using the compact WY representation of Q.
 *
 * Based on the algorithm of Elmroth and Gustavson,
 * IBM J. Res. Develop. Vol 44 No. 4 July 2000.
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
 *
 * For details of the algorithm, see Elmroth and Gustavson (cited above).
 * @endrst
 */
void cgeqrt3(const INT m, const INT n,
             c64* restrict A, const INT lda,
             c64* restrict T, const INT ldt,
             INT* info)
{
    const c64 ONE = CMPLXF(1.0f, 0.0f);
    const c64 NEG_ONE = CMPLXF(-1.0f, 0.0f);
    INT i, j, n1, n2, i1, j1, iinfo;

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
        xerbla("CGEQRT3", -(*info));
        return;
    }

    if (n == 1) {

        /* Compute Householder transform when N=1 */
        clarfg(m, &A[0], &A[(1 < m ? 1 : 0)], 1, &T[0]);

    } else {

        /* Otherwise, split A into blocks... */
        n1 = n / 2;
        n2 = n - n1;
        j1 = (n1 < n - 1) ? n1 : n - 1;
        i1 = (n < m - 1) ? n : m - 1;

        /* Compute A(0:m-1, 0:n1-1) <- (Y1,R1,T1), where Q1 = I - Y1 T1 Y1^H */
        cgeqrt3(m, n1, A, lda, T, ldt, &iinfo);

        /* Compute A(0:m-1, n1:n-1) = Q1^H A(0:m-1, n1:n-1) [workspace: T(0:n1-1, n1:n-1)] */

        for (j = 0; j < n2; j++) {
            for (i = 0; i < n1; i++) {
                T[i + (j + n1) * ldt] = A[i + (j + n1) * lda];
            }
        }

        cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, CblasUnit,
                    n1, n2, &ONE, A, lda, &T[j1 * ldt], ldt);

        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    n1, n2, m - n1, &ONE,
                    &A[j1], lda, &A[j1 + j1 * lda], lda,
                    &ONE, &T[j1 * ldt], ldt);

        cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit,
                    n1, n2, &ONE, T, ldt, &T[j1 * ldt], ldt);

        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m - n1, n2, n1, &NEG_ONE,
                    &A[j1], lda, &T[j1 * ldt], ldt,
                    &ONE, &A[j1 + j1 * lda], lda);

        cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                    n1, n2, &ONE, A, lda, &T[j1 * ldt], ldt);

        for (j = 0; j < n2; j++) {
            for (i = 0; i < n1; i++) {
                A[i + (j + n1) * lda] -= T[i + (j + n1) * ldt];
            }
        }

        /* Compute A(n1:m-1, n1:n-1) <- (Y2,R2,T2) where Q2 = I - Y2 T2 Y2^H */
        cgeqrt3(m - n1, n2, &A[j1 + j1 * lda], lda,
                &T[j1 + j1 * ldt], ldt, &iinfo);

        /* Compute T3 = T(0:n1-1, n1:n-1) = -T1 Y1^H Y2 T2 */

        for (i = 0; i < n1; i++) {
            for (j = 0; j < n2; j++) {
                T[i + (j + n1) * ldt] = conjf(A[(j + n1) + i * lda]);
            }
        }

        cblas_ctrmm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans, CblasUnit,
                    n1, n2, &ONE, &A[j1 + j1 * lda], lda, &T[j1 * ldt], ldt);

        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    n1, n2, m - n, &ONE,
                    &A[i1], lda, &A[i1 + j1 * lda], lda,
                    &ONE, &T[j1 * ldt], ldt);

        cblas_ctrmm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                    n1, n2, &NEG_ONE, T, ldt, &T[j1 * ldt], ldt);

        cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                    n1, n2, &ONE, &T[j1 + j1 * ldt], ldt, &T[j1 * ldt], ldt);

        /*
         * Y = (Y1,Y2); R = [ R1  A(0:n1-1, n1:n-1) ];  T = [T1 T3]
         *                  [  0        R2          ]       [ 0 T2]
         */
    }
}
