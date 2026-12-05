/**
 * @file zlauum.c
 * @brief ZLAUUM computes the product U * U**H or L**H * L.
 */

#include "semicolon_lapack_complex_double.h"

/**
 * ZLAUUM computes the product U * U**H or L**H * L, where the triangular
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
 * This is the driver that dispatches to either the blocked version
 * (ZLAUUM_BLOCKED) or the recursive version (ZLAUUM_RECURSIVE); it calls
 * ZLAUUM_RECURSIVE.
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
 *                       upper triangular part of A is not referenced.
 * @param[in]     lda    The leading dimension of the array A. `lda>=max(1,n)`.
 * @param[out]    info
 *                         - `info=0`: successful exit
 *                         - `info<0`: if `info=-k`, the k-th argument had an illegal
 *                           value
 */
void zlauum(
    const char* uplo,
    const INT n,
    c128* restrict A,
    const INT lda,
    INT* info)
{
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
        xerbla("ZLAUUM", -(*info));
        return;
    }

    if (n == 0) return;

    zlauum_recursive(uplo, n, A, lda, info);
}
