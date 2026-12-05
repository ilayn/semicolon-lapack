/**
 * @file clatrd.c
 * @brief CLATRD reduces NB rows and columns of a complex Hermitian matrix to
 *        real tridiagonal form.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * CLATRD reduces `nb` rows and columns of a complex Hermitian matrix A to
 * Hermitian tridiagonal form by a unitary similarity
 * transformation `Q**H * A * Q`, and returns the matrices V and W which are
 * needed to apply the transformation to the unreduced part of A.
 *
 * If `uplo='U'`, CLATRD reduces the last `nb` rows and columns of a
 * matrix, of which the upper triangle is supplied;
 * if `uplo='L'`, CLATRD reduces the first `nb` rows and columns of a
 * matrix, of which the lower triangle is supplied.
 *
 * This is an auxiliary routine called by CHETRD.
 *
 * @param[in]     uplo  Specifies whether the upper or lower triangular part
 *                      of the Hermitian matrix A is stored:
 *                      - `'U'`: Upper triangular
 *                      - `'L'`: Lower triangular
 * @param[in]     n     The order of the matrix A.
 * @param[in]     nb    The number of rows and columns to be reduced.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the Hermitian matrix A. If `uplo='U'`, the
 *                      leading n-by-n upper triangular part of `A` contains the
 *                      upper triangular part of the matrix A, and the strictly
 *                      lower triangular part of `A` is not referenced. If
 *                      `uplo='L'`, the leading n-by-n lower triangular part of
 *                      `A` contains the lower triangular part of the matrix A,
 *                      and the strictly upper triangular part of `A` is not
 *                      referenced.
 *                      On exit:
 *                      - if `uplo='U'`, the last `nb` columns have been reduced
 *                        to tridiagonal form, with the diagonal elements
 *                        overwriting the diagonal elements of `A`; the elements
 *                        above the diagonal with the array `tau`, represent the
 *                        unitary matrix Q as a product of elementary
 *                        reflectors;
 *                      - if `uplo='L'`, the first `nb` columns have been reduced
 *                        to tridiagonal form, with the diagonal elements
 *                        overwriting the diagonal elements of `A`; the elements
 *                        below the diagonal with the array `tau`, represent the
 *                        unitary matrix Q as a product of elementary
 *                        reflectors.
 *                      .
 *                      See Further Details.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[out]    E     Array of dimension (`n-1`).
 *                      If `uplo='U'`, `E[n-nb-1:n-2]` contains the superdiagonal
 *                      elements of the last `nb` columns of the reduced matrix;
 *                      if `uplo='L'`, `E[0:nb-1]` contains the subdiagonal
 *                      elements of the first `nb` columns of the reduced matrix.
 * @param[out]    tau   Array of dimension (`n-1`).
 *                      The scalar factors of the elementary reflectors, stored
 *                      in `tau[n-nb-1:n-2]` if `uplo='U'`, and in `tau[0:nb-1]`
 *                      if `uplo='L'`. See Further Details.
 * @param[out]    W     Array of dimension (`ldw`, `nb`).
 *                      The n-by-nb matrix W required to update the unreduced
 *                      part of A.
 * @param[in]     ldw   The leading dimension of the array `W`. `ldw>=max(1,n)`.
 *
 * @par Further Details:
 * @rst
 * If ``uplo='U'``, the matrix Q is represented as a product of elementary
 * reflectors
 *
 * .. code-block:: text
 *
 *     Q = H(n-1) H(n-2) . . . H(n-nb).
 *
 * Each H(i) has the form
 *
 * .. code-block:: text
 *
 *     H(i) = I - tau * v * v**H
 *
 * where tau is a complex scalar, and v is a complex vector with
 * v[i:n-1] = 0 and v[i-1] = 1; v[0:i-1] is stored on exit in A[0:i-1, i],
 * and tau in ``tau[i-1]``.
 *
 * If ``uplo='L'``, the matrix Q is represented as a product of elementary
 * reflectors
 *
 * .. code-block:: text
 *
 *     Q = H(0) H(1) . . . H(nb-1).
 *
 * Each H(i) has the form
 *
 * .. code-block:: text
 *
 *     H(i) = I - tau * v * v**H
 *
 * where tau is a complex scalar, and v is a complex vector with
 * v[0:i] = 0 and v[i+1] = 1; v[i+1:n-1] is stored on exit in A[i+1:n-1, i],
 * and tau in ``tau[i]``.
 *
 * The elements of the vectors v together form the n-by-nb matrix V
 * which is needed, with W, to apply the transformation to the unreduced
 * part of the matrix, using a Hermitian rank-2k update of the form:
 * A := A - V*W**H - W*V**H.
 *
 * The contents of A on exit are illustrated by the following examples
 * with n = 5 and nb = 2:
 *
 * .. code-block:: text
 *
 *     if uplo = 'U':                       if uplo = 'L':
 *
 *       (  a   a   a   v3  v4 )              (  d                  )
 *       (      a   a   v3  v4 )              (  1   d              )
 *       (          a   1   v4 )              (  v0  1   a          )
 *       (              d   1  )              (  v0  v1  a   a      )
 *       (                  d  )              (  v0  v1  a   a   a  )
 *
 * where d denotes a diagonal element of the reduced matrix, a denotes
 * an element of the original matrix that is unchanged, and vi denotes
 * an element of the vector defining H(i).
 * @endrst
 */
void clatrd(const char* uplo, const INT n, const INT nb,
            c64* restrict A, const INT lda,
            f32* restrict E, c64* restrict tau,
            c64* restrict W, const INT ldw)
{
    const c64 ZERO = CMPLXF(0.0f, 0.0f);
    const c64 ONE  = CMPLXF(1.0f, 0.0f);
    const c64 HALF = CMPLXF(0.5f, 0.0f);
    const c64 NEG_ONE = CMPLXF(-1.0f, 0.0f);

    INT i, iw;
    c64 alpha;

    /* Quick return if possible */
    if (n <= 0) {
        return;
    }

    if (uplo[0] == 'U' || uplo[0] == 'u') {
        /* Reduce last NB columns of upper triangle. */
        for (i = n - 1; i >= n - nb; i--) {
            iw = i - n + nb;

            if (i < n - 1) {
                /* Update A(0:i, i). */
                A[i + i * lda] = CMPLXF(crealf(A[i + i * lda]), 0.0f);
                clacgv(n - i - 1, &W[i + (iw + 1) * ldw], ldw);
                cblas_cgemv(CblasColMajor, CblasNoTrans,
                            i + 1, n - i - 1, &NEG_ONE,
                            &A[(i + 1) * lda], lda,
                            &W[i + (iw + 1) * ldw], ldw,
                            &ONE, &A[i * lda], 1);
                clacgv(n - i - 1, &W[i + (iw + 1) * ldw], ldw);
                clacgv(n - i - 1, &A[i + (i + 1) * lda], lda);
                cblas_cgemv(CblasColMajor, CblasNoTrans,
                            i + 1, n - i - 1, &NEG_ONE,
                            &W[(iw + 1) * ldw], ldw,
                            &A[i + (i + 1) * lda], lda,
                            &ONE, &A[i * lda], 1);
                clacgv(n - i - 1, &A[i + (i + 1) * lda], lda);
                A[i + i * lda] = CMPLXF(crealf(A[i + i * lda]), 0.0f);
            }

            if (i > 0) {
                /* Generate elementary reflector H(i) to annihilate A(0:i-2, i). */
                alpha = A[(i - 1) + i * lda];
                clarfg(i,
                       &alpha,
                       &A[i * lda],
                       1,
                       &tau[i - 1]);

                E[i - 1] = crealf(alpha);
                A[(i - 1) + i * lda] = ONE;

                /* Compute W(0:i-1, iw). */
                cblas_chemv(CblasColMajor, CblasUpper,
                            i, &ONE,
                            A, lda,
                            &A[i * lda], 1,
                            &ZERO, &W[iw * ldw], 1);

                if (i < n - 1) {
                    cblas_cgemv(CblasColMajor, CblasConjTrans,
                                i, n - i - 1, &ONE,
                                &W[(iw + 1) * ldw], ldw,
                                &A[i * lda], 1,
                                &ZERO, &W[(i + 1) + iw * ldw], 1);
                    cblas_cgemv(CblasColMajor, CblasNoTrans,
                                i, n - i - 1, &NEG_ONE,
                                &A[(i + 1) * lda], lda,
                                &W[(i + 1) + iw * ldw], 1,
                                &ONE, &W[iw * ldw], 1);
                    cblas_cgemv(CblasColMajor, CblasConjTrans,
                                i, n - i - 1, &ONE,
                                &A[(i + 1) * lda], lda,
                                &A[i * lda], 1,
                                &ZERO, &W[(i + 1) + iw * ldw], 1);
                    cblas_cgemv(CblasColMajor, CblasNoTrans,
                                i, n - i - 1, &NEG_ONE,
                                &W[(iw + 1) * ldw], ldw,
                                &W[(i + 1) + iw * ldw], 1,
                                &ONE, &W[iw * ldw], 1);
                }

                cblas_cscal(i, &tau[i - 1], &W[iw * ldw], 1);
                c64 dotc;
                cblas_cdotc_sub(i,
                                &W[iw * ldw], 1,
                                &A[i * lda], 1,
                                &dotc);
                alpha = -HALF * tau[i - 1] * dotc;
                cblas_caxpy(i, &alpha,
                            &A[i * lda], 1,
                            &W[iw * ldw], 1);
            }
        }

    } else {
        /* Reduce first NB columns of lower triangle. */
        for (i = 0; i < nb; i++) {
            /* Update A(i:n-1, i). */
            A[i + i * lda] = CMPLXF(crealf(A[i + i * lda]), 0.0f);
            clacgv(i, &W[i], ldw);
            cblas_cgemv(CblasColMajor, CblasNoTrans,
                        n - i, i, &NEG_ONE,
                        &A[i], lda,
                        &W[i], ldw,
                        &ONE, &A[i + i * lda], 1);
            clacgv(i, &W[i], ldw);
            clacgv(i, &A[i], lda);
            cblas_cgemv(CblasColMajor, CblasNoTrans,
                        n - i, i, &NEG_ONE,
                        &W[i], ldw,
                        &A[i], lda,
                        &ONE, &A[i + i * lda], 1);
            clacgv(i, &A[i], lda);
            A[i + i * lda] = CMPLXF(crealf(A[i + i * lda]), 0.0f);

            if (i < n - 1) {
                /* Generate elementary reflector H(i) to annihilate A(i+2:n-1, i). */
                alpha = A[(i + 1) + i * lda];
                INT min_row = (i + 2 < n - 1) ? (i + 2) : (n - 1);
                clarfg(n - i - 1,
                       &alpha,
                       &A[min_row + i * lda],
                       1,
                       &tau[i]);

                E[i] = crealf(alpha);
                A[(i + 1) + i * lda] = ONE;

                /* Compute W(i+1:n-1, i). */
                cblas_chemv(CblasColMajor, CblasLower,
                            n - i - 1, &ONE,
                            &A[(i + 1) + (i + 1) * lda], lda,
                            &A[(i + 1) + i * lda], 1,
                            &ZERO, &W[(i + 1) + i * ldw], 1);
                cblas_cgemv(CblasColMajor, CblasConjTrans,
                            n - i - 1, i, &ONE,
                            &W[i + 1], ldw,
                            &A[(i + 1) + i * lda], 1,
                            &ZERO, &W[i * ldw], 1);
                cblas_cgemv(CblasColMajor, CblasNoTrans,
                            n - i - 1, i, &NEG_ONE,
                            &A[i + 1], lda,
                            &W[i * ldw], 1,
                            &ONE, &W[(i + 1) + i * ldw], 1);
                cblas_cgemv(CblasColMajor, CblasConjTrans,
                            n - i - 1, i, &ONE,
                            &A[i + 1], lda,
                            &A[(i + 1) + i * lda], 1,
                            &ZERO, &W[i * ldw], 1);
                cblas_cgemv(CblasColMajor, CblasNoTrans,
                            n - i - 1, i, &NEG_ONE,
                            &W[i + 1], ldw,
                            &W[i * ldw], 1,
                            &ONE, &W[(i + 1) + i * ldw], 1);

                cblas_cscal(n - i - 1, &tau[i], &W[(i + 1) + i * ldw], 1);
                c64 dotc;
                cblas_cdotc_sub(n - i - 1,
                                &W[(i + 1) + i * ldw], 1,
                                &A[(i + 1) + i * lda], 1,
                                &dotc);
                alpha = -HALF * tau[i] * dotc;
                cblas_caxpy(n - i - 1, &alpha,
                            &A[(i + 1) + i * lda], 1,
                            &W[(i + 1) + i * ldw], 1);
            }
        }
    }
}
