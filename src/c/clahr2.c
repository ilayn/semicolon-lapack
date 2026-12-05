/**
 * @file clahr2.c
 * @brief CLAHR2 reduces the first NB columns of a general rectangular matrix
 *        so that elements below the specified subdiagonal are zero.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CLAHR2 reduces the first `nb` columns of a complex general n-BY-(n-k)
 * matrix A so that elements below the (k+1)-th subdiagonal are zero. The
 * reduction is performed by a unitary similarity transformation
 * `Q**H * A * Q`. The routine returns the matrices V and T which determine
 * Q as a block reflector `I - V*T*V**H`, and also the matrix `Y = A * V * T`.
 *
 * This is an auxiliary routine called by CGEHRD.
 *
 * @param[in]     n      The order of the matrix A.
 * @param[in]     k      The offset for the reduction. Elements below the (k+1)-th
 *                       subdiagonal in the first `nb` columns are reduced to zero.
 *                       `k<n-1`.
 * @param[in]     nb     The number of columns to be reduced.
 * @param[in,out] A      Array of dimension (`lda`, `n-k`).
 *                       On entry, the n-by-(n-k) general matrix A.
 *                       On exit, the elements on and above the (k+1)-th subdiagonal in
 *                       the first `nb` columns are overwritten with the corresponding
 *                       elements of the reduced matrix; the elements below the (k+1)-th
 *                       subdiagonal, with the array `tau`, represent the matrix Q as a
 *                       product of elementary reflectors. The other columns of `A` are
 *                       unchanged. See Further Details.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[out]    tau    Array of dimension (`nb`).
 *                       The scalar factors of the elementary reflectors. See Further
 *                       Details.
 * @param[out]    T      Array of dimension (`ldt`, `nb`).
 *                       The upper triangular matrix T.
 * @param[in]     ldt    The leading dimension of the array `T`. `ldt>=nb`.
 * @param[out]    Y      Array of dimension (`ldy`, `nb`).
 *                       The n-by-nb matrix Y.
 * @param[in]     ldy    The leading dimension of the array `Y`. `ldy>=n`.
 *
 * @par Further Details:
 * @rst
 * The matrix Q is represented as a product of nb elementary reflectors
 *
 * .. code-block:: text
 *
 *     Q = H(0) H(1) . . . H(nb-1).
 *
 *     Each H(i) has the form
 *
 *     H(i) = I - tau * v * v**H
 *
 *     where tau is a complex scalar, and v is a complex vector with
 *     v[0:i+k] = 0, v[i+k+1] = 1; v[i+k+2:n-1] is stored on exit in
 *     A[i+k+2:n-1, i], and tau in tau[i].
 *
 * The elements of the vectors v together form the (n-k)-by-nb matrix
 * V which is needed, with T and Y, to apply the transformation to the
 * unreduced part of the matrix, using an update of the form:
 * ``A := (I - V*T*V**H) * (A - Y*V**H)``.
 *
 * The contents of A on exit are illustrated by the following example
 * with n = 7, k = 2 and nb = 2:
 *
 * .. code-block:: text
 *
 *     ( a   a   a   a   a )
 *     ( a   a   a   a   a )
 *     ( a   a   a   a   a )
 *     ( h   h   a   a   a )
 *     ( v0  h   a   a   a )
 *     ( v0  v1  a   a   a )
 *     ( v0  v1  a   a   a )
 *
 * where a denotes an element of the original matrix A, h denotes a
 * modified element of the upper Hessenberg matrix H, and vi denotes an
 * element of the vector defining H(i).
 * @endrst
 *
 * @par References:
 * @rst
 * Gregorio Quintana-Orti and Robert van de Geijn, "Improving the
 * performance of reduction to Hessenberg form," ACM Transactions on
 * Mathematical Software, 32(2):180-194, June 2006.
 * @endrst
 */
void clahr2(const INT n, const INT k, const INT nb,
            c64* A, const INT lda, c64* tau,
            c64* T, const INT ldt, c64* Y, const INT ldy)
{
    const c64 ZERO = CMPLXF(0.0f, 0.0f);
    const c64 ONE = CMPLXF(1.0f, 0.0f);
    const c64 NEG_ONE = CMPLXF(-1.0f, 0.0f);

    INT i;
    c64 ei = CMPLXF(0.0f, 0.0f);

    /* Quick return if possible */
    if (n <= 1)
        return;

    for (i = 0; i < nb; i++) {
        if (i > 0) {
            /* Update A(k+1:n-1, i)
               Update i-th column of A - Y * V**H */
            clacgv(i, &A[k + i], lda);
            cblas_cgemv(CblasColMajor, CblasNoTrans, n - k - 1, i, &NEG_ONE,
                        &Y[k + 1], ldy, &A[k + i], lda, &ONE,
                        &A[(k + 1) + i * lda], 1);
            clacgv(i, &A[k + i], lda);

            /* Apply I - V * T**H * V**H to this column (call it b) from the
               left, using the last column of T as workspace

               Let  V = ( V1 )   and   b = ( b1 )   (first i rows)
                        ( V2 )             ( b2 )

               where V1 is unit lower triangular

               w := V1**H * b1 */
            cblas_ccopy(i, &A[(k + 1) + i * lda], 1, &T[(nb - 1) * ldt], 1);
            cblas_ctrmv(CblasColMajor, CblasLower, CblasConjTrans, CblasUnit,
                        i, &A[k + 1], lda, &T[(nb - 1) * ldt], 1);

            /* w := w + V2**H * b2 */
            cblas_cgemv(CblasColMajor, CblasConjTrans, n - k - i - 1, i,
                        &ONE, &A[k + i + 1], lda, &A[(k + i + 1) + i * lda], 1,
                        &ONE, &T[(nb - 1) * ldt], 1);

            /* w := T**H * w */
            cblas_ctrmv(CblasColMajor, CblasUpper, CblasConjTrans, CblasNonUnit,
                        i, T, ldt, &T[(nb - 1) * ldt], 1);

            /* b2 := b2 - V2*w */
            cblas_cgemv(CblasColMajor, CblasNoTrans, n - k - i - 1, i, &NEG_ONE,
                        &A[k + i + 1], lda, &T[(nb - 1) * ldt], 1,
                        &ONE, &A[(k + i + 1) + i * lda], 1);

            /* b1 := b1 - V1*w */
            cblas_ctrmv(CblasColMajor, CblasLower, CblasNoTrans, CblasUnit,
                        i, &A[k + 1], lda, &T[(nb - 1) * ldt], 1);
            cblas_caxpy(i, &NEG_ONE, &T[(nb - 1) * ldt], 1, &A[(k + 1) + i * lda], 1);

            A[(k + i) + (i - 1) * lda] = ei;
        }

        /* Generate the elementary reflector H(i) to annihilate A(k+i+2:n-1, i) */
        INT len = n - k - i - 1;
        INT start = (k + i + 2 < n) ? (k + i + 2) : (n - 1);
        clarfg(len, &A[(k + i + 1) + i * lda], &A[start + i * lda], 1, &tau[i]);
        ei = A[(k + i + 1) + i * lda];
        A[(k + i + 1) + i * lda] = ONE;

        /* Compute Y(k+1:n-1, i) */
        cblas_cgemv(CblasColMajor, CblasNoTrans, n - k - 1, len,
                    &ONE, &A[(k + 1) + (i + 1) * lda], lda,
                    &A[(k + i + 1) + i * lda], 1,
                    &ZERO, &Y[(k + 1) + i * ldy], 1);
        cblas_cgemv(CblasColMajor, CblasConjTrans, len, i,
                    &ONE, &A[k + i + 1], lda, &A[(k + i + 1) + i * lda], 1,
                    &ZERO, &T[i * ldt], 1);
        cblas_cgemv(CblasColMajor, CblasNoTrans, n - k - 1, i, &NEG_ONE,
                    &Y[k + 1], ldy, &T[i * ldt], 1, &ONE, &Y[(k + 1) + i * ldy], 1);
        cblas_cscal(n - k - 1, &tau[i], &Y[(k + 1) + i * ldy], 1);

        /* Compute T(0:i, i) */
        {
            c64 neg_tau = -tau[i];
            cblas_cscal(i, &neg_tau, &T[i * ldt], 1);
        }
        cblas_ctrmv(CblasColMajor, CblasUpper, CblasNoTrans, CblasNonUnit,
                    i, T, ldt, &T[i * ldt], 1);
        T[i + i * ldt] = tau[i];
    }
    A[(k + nb) + (nb - 1) * lda] = ei;

    /* Compute Y(0:k, 0:nb-1) */
    clacpy("All", k + 1, nb, &A[lda], lda, Y, ldy);
    cblas_ctrmm(CblasColMajor, CblasRight, CblasLower, CblasNoTrans, CblasUnit,
                k + 1, nb, &ONE, &A[k + 1], lda, Y, ldy);
    if (n > k + 1 + nb) {
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, k + 1, nb,
                    n - k - 1 - nb,
                    &ONE, &A[(nb + 1) * lda], lda, &A[k + nb + 1], lda,
                    &ONE, Y, ldy);
    }
    cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                k + 1, nb, &ONE, T, ldt, Y, ldy);
}
