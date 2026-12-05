/**
 * @file slauum_recursive.c
 * @brief SLAUUM_RECURSIVE computes the product U * U**T or L**T * L (recursive algorithm).
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"
#include "lapack_tuning.h"

/**
 * SLAUUM_RECURSIVE computes the product U * U**T or L**T * L, where the
 * triangular factor U or L is stored in the upper or lower triangular part
 * of the array A.
 *
 * If `uplo='U'` or `'u'` then the upper triangle of the result is stored,
 * overwriting the factor U in A, and the strictly lower triangular part
 * of A is not referenced.
 * If `uplo='L'` or `'l'` then the lower triangle of the result is stored,
 * overwriting the factor L in A, and the strictly upper triangular part
 * of A is not referenced.
 *
 * This is the recursive version of the algorithm.
 *
 * @param[in]     uplo   Specifies whether the triangular factor stored in the array A
 *                       is upper or lower triangular:
 *                       - `'U'`: Upper triangular
 *                       - `'L'`: Lower triangular
 * @param[in]     n      The order of the triangular factor U or L. `n>=0`.
 * @param[in,out] A      Array of dimension `(lda,n)`.
 *                       On entry, the triangular factor U or L.
 *                       On exit, if `uplo='U'`, the upper triangle of A is
 *                       overwritten with the upper triangle of the product U * U**T,
 *                       and the strictly lower triangular part of A is not referenced.
 *                       If `uplo='L'`, the lower triangle of A is overwritten with
 *                       the lower triangle of the product L**T * L, and the strictly
 *                       upper triangular part of A is not referenced.
 * @param[in]     lda    The leading dimension of the array A. `lda>=max(1,n)`.
 * @param[out]    info
 *                         - `info=0`: successful exit
 *                         - `info<0`: if `info=-k`, the k-th argument had an illegal
 *                           value
 */
void slauum_recursive(
    const char* uplo,
    const INT n,
    f32* restrict A,
    const INT lda,
    INT* info)
{
    const f32 ONE = 1.0f;

    // Test the input parameters.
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
        xerbla("SLAUUM_RECURSIVE", -(*info));
        return;
    }

    // Early termination criteria
    if (n == 0) return;

    // Base Case
    if (n == 1) {
        A[0] = A[0] * A[0];
        return;
    }

    // Determine crossover point for when to bail to level2
    // NX = 64 from ilaenv (ISPEC=3) for LAUUM.
    INT nx = lapack_get_nx("LAUUM");
    if (n < nx) {
        slauu2(uplo, n, A, lda, info);
        return;
    }

    // Beginning of executable statements for the recursive case
    INT k = n / 2;
    if (upper) {
        /*
         * We are computing A = ut(U*U**T).
         * Break apart U as follows
         *       |-----------------|
         * U =   | U_{11} U_{12}   |
         *       | 0      U_{22}   |
         *       |-----------------|
         * Where
         *    U_{11}\in\R^{k\times k} U_{12}\in\R^{  k\times n-k}
         *                            U_{22}\in\R^{n-k\times n-k}
         * and U_{11},U_{22} are upper triangular and U_{12} is rectangular
         * This gives us our operations as
         *                   |--------------------| |------------------------|
         * ut(U * U**T)   =  |  U_{11}   U_{12}   | |  U_{11}**T  0          |
         *                   |  0        U_{22}   | |  U_{12}**T  U_{22}**T  |
         *                   |--------------------| |------------------------|
         * Thus we get
         * U_{11} = U_{11}U_{11}**T + U_{12}U_{12}**T
         * U_{12} = U_{12}U_{22}**T
         * U_{22} = U_{22}U_{22}**T
         * We break these operations apart as follows
         * U_{11} = U_{11}U_{11}**T            (This subroutine)
         * U_{11} = U_{12}U_{12}**T + U_{11}   (SYRK)
         * U_{12} = U_{12}U_{22}**T            (TRMM)
         * U_{22} = U_{22}U_{22}**T            (This subroutine)
         */
        // Compute U_{11}
        slauum_recursive(uplo, k, A, lda, info);
        cblas_ssyrk(CblasColMajor, CblasUpper, CblasNoTrans, k, n - k,
                    ONE, &A[k * lda], lda, ONE, A, lda);
        // Compute U_{12}
        cblas_strmm(CblasColMajor, CblasRight, CblasUpper, CblasTrans,
                    CblasNonUnit, k, n - k, ONE, &A[k + k * lda], lda,
                    &A[k * lda], lda);
        // Compute U_{22}
        slauum_recursive(uplo, n - k, &A[k + k * lda], lda, info);
    } else {
        /*
         * We are computing A = lt(L**T*L).
         * Break apart L as follows
         *       |-----------------|
         * L =   | L_{11} 0        |
         *       | L_{21} L_{22}   |
         *       |-----------------|
         * Where
         *    L_{11}\in\R^{  k\times k}
         *    L_{21}\in\R^{n-k\times k} l_{22}\in\R^{n-k\times n-k}
         * and L_{11},L_{22} are lower triangular and L_{21} is rectangular
         * This gives us our operations as
         *                   |--------------------------| |-----------------|
         * lt(L**T * L)   =  |  L_{11}**T   L_{21}**T   | | L_{11} 0        |
         *                   |  0           L_{22}**T   | | L_{21} L_{22}   |
         *                   |--------------------------| |-----------------|
         * Thus we get
         * L_{11} = L_{11}**T L_{11} + L_{21}**T L_{21}
         * L_{21} = L_{22}**T L_{21}
         * L_{22} = L_{22}**T L_{22}
         * We break these operations apart as follows
         * L_{11} = L_{11}**T L_{11}           (This subroutine)
         * L_{11} = L_{21}**T L_{21} + L_{11}  (SYRK)
         * L_{21} = L_{22}**T L_{21}           (TRMM)
         * L_{22} = L_{22}**T L_{22}           (This subroutine)
         */
        // Compute L_{11}
        slauum_recursive(uplo, k, A, lda, info);
        cblas_ssyrk(CblasColMajor, CblasLower, CblasTrans, k, n - k,
                    ONE, &A[k], lda, ONE, A, lda);
        // Compute L_{21}
        cblas_strmm(CblasColMajor, CblasLeft, CblasLower, CblasTrans,
                    CblasNonUnit, n - k, k, ONE, &A[k + k * lda], lda,
                    &A[k], lda);
        // Compute L_{22}
        slauum_recursive(uplo, n - k, &A[k + k * lda], lda, info);
    }
}
