/**
 * @file clauum_blocked.c
 * @brief CLAUUM_BLOCKED computes the product U * U**H or L**H * L (blocked algorithm).
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"

/**
 * CLAUUM_BLOCKED computes the product U * U**H or L**H * L, where the triangular
 * factor U or L is stored in the upper or lower triangular part of
 * the array A.
 *
 * If `uplo='U'` or `'u'` then the upper triangle of the result is stored,
 * overwriting the factor U in A, and the strictly lower triangular part
 * of A is not referenced.
 * If `uplo='L'` or `'l'` then the lower triangle of the result is stored,
 * overwriting the factor L in A, and the strictly upper triangular part
 * of A is not referenced.
 *
 * This is the blocked form of the algorithm, calling Level 3 BLAS.
 *
 * @param[in]     uplo   Specifies whether the triangular factor stored in the array A
 *                       is upper or lower triangular:
 *                       - `'U'`: Upper triangular
 *                       - `'L'`: Lower triangular
 * @param[in]     n      The order of the triangular factor U or L. `n>=0`.
 * @param[in,out] A      Array of dimension `(lda,n)`.
 *                       On entry, the triangular factor U or L.
 *                       On exit, if `uplo='U'`, the upper triangle of A is
 *                       overwritten with the upper triangle of the product U * U**H,
 *                       and the strictly lower triangular part of A is not referenced.
 *                       If `uplo='L'`, the lower triangle of A is overwritten with
 *                       the lower triangle of the product L**H * L, and the strictly
 *                       upper triangular part of A is not referenced. Regardless,
 *                       the imaginary parts of the diagonal elements are set to
 *                       zero before exit.
 * @param[in]     lda    The leading dimension of the array A. `lda>=max(1,n)`.
 * @param[out]    info
 *                         - `info=0`: successful exit
 *                         - `info<0`: if `info=-k`, the k-th argument had an illegal
 *                           value
 */
void clauum_blocked(
    const char* uplo,
    const INT n,
    c64* restrict A,
    const INT lda,
    INT* info)
{
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    const f32 ONE = 1.0f;

    // Test the input parameters
    *info = 0;
    INT upper = (uplo[0] == 'U' || uplo[0] == 'u');
    if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < (n > 1 ? n : 1)) {
        *info = -4;
    }
    if (*info != 0) {
        xerbla("CLAUUM_BLOCKED", -(*info));
        return;
    }

    // Quick return if possible
    if (n == 0) return;

    // Determine the block size for this environment.
    // NB = 64 from ilaenv for LAUUM.
    INT nb = lapack_get_nb("LAUUM");

    if (nb <= 1 || nb >= n) {
        // Use unblocked code
        clauu2(uplo, n, A, lda, info);
    } else {
        // Use blocked code
        if (upper) {
            // Compute the product U * U**H
            for (INT i = 0; i < n; i += nb) {
                INT ib = nb < (n - i) ? nb : (n - i);

                cblas_ctrmm(CblasColMajor, CblasRight, CblasUpper, CblasConjTrans,
                            CblasNonUnit, i, ib, &CONE,
                            &A[i + i * lda], lda, &A[i * lda], lda);

                clauu2("U", ib, &A[i + i * lda], lda, info);

                if (i + ib < n) {
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                i, ib, n - i - ib, &CONE,
                                &A[(i + ib) * lda], lda,
                                &A[i + (i + ib) * lda], lda,
                                &CONE, &A[i * lda], lda);

                    cblas_cherk(CblasColMajor, CblasUpper, CblasNoTrans,
                                ib, n - i - ib, ONE,
                                &A[i + (i + ib) * lda], lda,
                                ONE, &A[i + i * lda], lda);
                }
            }
        } else {
            // Compute the product L**H * L
            for (INT i = 0; i < n; i += nb) {
                INT ib = nb < (n - i) ? nb : (n - i);

                cblas_ctrmm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans,
                            CblasNonUnit, ib, i, &CONE,
                            &A[i + i * lda], lda, &A[i], lda);

                clauu2("L", ib, &A[i + i * lda], lda, info);

                if (i + ib < n) {
                    cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                ib, i, n - i - ib, &CONE,
                                &A[(i + ib) + i * lda], lda,
                                &A[(i + ib)], lda,
                                &CONE, &A[i], lda);

                    cblas_cherk(CblasColMajor, CblasLower, CblasConjTrans,
                                ib, n - i - ib, ONE,
                                &A[(i + ib) + i * lda], lda,
                                ONE, &A[i + i * lda], lda);
                }
            }
        }
    }
}
