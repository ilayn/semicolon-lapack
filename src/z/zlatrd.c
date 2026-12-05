/**
 * @file zlatrd.c
 * @brief ZLATRD reduces NB rows and columns of a complex Hermitian matrix to
 *        real tridiagonal form.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * ZLATRD reduces `nb` rows and columns of a complex Hermitian matrix A to
 * Hermitian tridiagonal form by a unitary similarity
 * transformation `Q**H * A * Q`, and returns the matrices V and W which are
 * needed to apply the transformation to the unreduced part of A.
 *
 * If `uplo='U'`, ZLATRD reduces the last `nb` rows and columns of a
 * matrix, of which the upper triangle is supplied;
 * if `uplo='L'`, ZLATRD reduces the first `nb` rows and columns of a
 * matrix, of which the lower triangle is supplied.
 *
 * This is an auxiliary routine called by ZHETRD.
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
void zlatrd(const char* uplo, const INT n, const INT nb,
            c128* restrict A, const INT lda,
            f64* restrict E, c128* restrict tau,
            c128* restrict W, const INT ldw)
{
    const c128 ZERO = CMPLX(0.0, 0.0);
    const c128 ONE  = CMPLX(1.0, 0.0);
    const c128 HALF = CMPLX(0.5, 0.0);
    const c128 NEG_ONE = CMPLX(-1.0, 0.0);

    INT i, iw;
    c128 alpha;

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
                A[i + i * lda] = CMPLX(creal(A[i + i * lda]), 0.0);
                zlacgv(n - i - 1, &W[i + (iw + 1) * ldw], ldw);
                cblas_zgemv(CblasColMajor, CblasNoTrans,
                            i + 1, n - i - 1, &NEG_ONE,
                            &A[(i + 1) * lda], lda,
                            &W[i + (iw + 1) * ldw], ldw,
                            &ONE, &A[i * lda], 1);
                zlacgv(n - i - 1, &W[i + (iw + 1) * ldw], ldw);
                zlacgv(n - i - 1, &A[i + (i + 1) * lda], lda);
                cblas_zgemv(CblasColMajor, CblasNoTrans,
                            i + 1, n - i - 1, &NEG_ONE,
                            &W[(iw + 1) * ldw], ldw,
                            &A[i + (i + 1) * lda], lda,
                            &ONE, &A[i * lda], 1);
                zlacgv(n - i - 1, &A[i + (i + 1) * lda], lda);
                A[i + i * lda] = CMPLX(creal(A[i + i * lda]), 0.0);
            }

            if (i > 0) {
                /* Generate elementary reflector H(i) to annihilate A(0:i-2, i). */
                alpha = A[(i - 1) + i * lda];
                zlarfg(i,
                       &alpha,
                       &A[i * lda],
                       1,
                       &tau[i - 1]);

                E[i - 1] = creal(alpha);
                A[(i - 1) + i * lda] = ONE;

                /* Compute W(0:i-1, iw). */
                cblas_zhemv(CblasColMajor, CblasUpper,
                            i, &ONE,
                            A, lda,
                            &A[i * lda], 1,
                            &ZERO, &W[iw * ldw], 1);

                if (i < n - 1) {
                    cblas_zgemv(CblasColMajor, CblasConjTrans,
                                i, n - i - 1, &ONE,
                                &W[(iw + 1) * ldw], ldw,
                                &A[i * lda], 1,
                                &ZERO, &W[(i + 1) + iw * ldw], 1);
                    cblas_zgemv(CblasColMajor, CblasNoTrans,
                                i, n - i - 1, &NEG_ONE,
                                &A[(i + 1) * lda], lda,
                                &W[(i + 1) + iw * ldw], 1,
                                &ONE, &W[iw * ldw], 1);
                    cblas_zgemv(CblasColMajor, CblasConjTrans,
                                i, n - i - 1, &ONE,
                                &A[(i + 1) * lda], lda,
                                &A[i * lda], 1,
                                &ZERO, &W[(i + 1) + iw * ldw], 1);
                    cblas_zgemv(CblasColMajor, CblasNoTrans,
                                i, n - i - 1, &NEG_ONE,
                                &W[(iw + 1) * ldw], ldw,
                                &W[(i + 1) + iw * ldw], 1,
                                &ONE, &W[iw * ldw], 1);
                }

                cblas_zscal(i, &tau[i - 1], &W[iw * ldw], 1);
                c128 dotc;
                cblas_zdotc_sub(i,
                                &W[iw * ldw], 1,
                                &A[i * lda], 1,
                                &dotc);
                alpha = -HALF * tau[i - 1] * dotc;
                cblas_zaxpy(i, &alpha,
                            &A[i * lda], 1,
                            &W[iw * ldw], 1);
            }
        }

    } else {
        /* Reduce first NB columns of lower triangle. */
        for (i = 0; i < nb; i++) {
            /* Update A(i:n-1, i). */
            A[i + i * lda] = CMPLX(creal(A[i + i * lda]), 0.0);
            zlacgv(i, &W[i], ldw);
            cblas_zgemv(CblasColMajor, CblasNoTrans,
                        n - i, i, &NEG_ONE,
                        &A[i], lda,
                        &W[i], ldw,
                        &ONE, &A[i + i * lda], 1);
            zlacgv(i, &W[i], ldw);
            zlacgv(i, &A[i], lda);
            cblas_zgemv(CblasColMajor, CblasNoTrans,
                        n - i, i, &NEG_ONE,
                        &W[i], ldw,
                        &A[i], lda,
                        &ONE, &A[i + i * lda], 1);
            zlacgv(i, &A[i], lda);
            A[i + i * lda] = CMPLX(creal(A[i + i * lda]), 0.0);

            if (i < n - 1) {
                /* Generate elementary reflector H(i) to annihilate A(i+2:n-1, i). */
                alpha = A[(i + 1) + i * lda];
                INT min_row = (i + 2 < n - 1) ? (i + 2) : (n - 1);
                zlarfg(n - i - 1,
                       &alpha,
                       &A[min_row + i * lda],
                       1,
                       &tau[i]);

                E[i] = creal(alpha);
                A[(i + 1) + i * lda] = ONE;

                /* Compute W(i+1:n-1, i). */
                cblas_zhemv(CblasColMajor, CblasLower,
                            n - i - 1, &ONE,
                            &A[(i + 1) + (i + 1) * lda], lda,
                            &A[(i + 1) + i * lda], 1,
                            &ZERO, &W[(i + 1) + i * ldw], 1);
                cblas_zgemv(CblasColMajor, CblasConjTrans,
                            n - i - 1, i, &ONE,
                            &W[i + 1], ldw,
                            &A[(i + 1) + i * lda], 1,
                            &ZERO, &W[i * ldw], 1);
                cblas_zgemv(CblasColMajor, CblasNoTrans,
                            n - i - 1, i, &NEG_ONE,
                            &A[i + 1], lda,
                            &W[i * ldw], 1,
                            &ONE, &W[(i + 1) + i * ldw], 1);
                cblas_zgemv(CblasColMajor, CblasConjTrans,
                            n - i - 1, i, &ONE,
                            &A[i + 1], lda,
                            &A[(i + 1) + i * lda], 1,
                            &ZERO, &W[i * ldw], 1);
                cblas_zgemv(CblasColMajor, CblasNoTrans,
                            n - i - 1, i, &NEG_ONE,
                            &W[i + 1], ldw,
                            &W[i * ldw], 1,
                            &ONE, &W[(i + 1) + i * ldw], 1);

                cblas_zscal(n - i - 1, &tau[i], &W[(i + 1) + i * ldw], 1);
                c128 dotc;
                cblas_zdotc_sub(n - i - 1,
                                &W[(i + 1) + i * ldw], 1,
                                &A[(i + 1) + i * lda], 1,
                                &dotc);
                alpha = -HALF * tau[i] * dotc;
                cblas_zaxpy(n - i - 1, &alpha,
                            &A[(i + 1) + i * lda], 1,
                            &W[(i + 1) + i * ldw], 1);
            }
        }
    }
}
