/**
 * @file ssygs2.c
 * @brief SSYGS2 reduces a symmetric-definite generalized eigenproblem
 *        to standard form (unblocked algorithm).
 */

#include "semicolon_lapack_single.h"
#include "semicolon_cblas.h"

/**
 * SSYGS2 reduces a real symmetric-definite generalized eigenproblem
 * to standard form.
 *
 * If `itype=1`, the problem is A*x = lambda*B*x,
 * and A is overwritten by inv(U**T)*A*inv(U) or inv(L)*A*inv(L**T)
 *
 * If `itype=2` or `3`, the problem is A*B*x = lambda*x or
 * B*A*x = lambda*x, and A is overwritten by U*A*U**T or L**T*A*L.
 *
 * B must have been previously factorized as U**T*U or L*L**T by SPOTRF.
 *
 * @param[in]     itype
 *                      - `1`: compute inv(U**T)*A*inv(U) or inv(L)*A*inv(L**T);
 *                      - `2` or `3`: compute U*A*U**T or L**T*A*L.
 * @param[in]     uplo  Specifies whether the upper or lower triangular part of the
 *                      symmetric matrix A is stored, and how B has been factorized.
 *                      - `'U'`: Upper triangular
 *                      - `'L'`: Lower triangular
 * @param[in]     n     The order of the matrices A and B. `n>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the symmetric matrix A. If `uplo='U'`, the leading
 *                      `n`-by-`n` upper triangular part of `A` contains the upper
 *                      triangular part of the matrix A, and the strictly lower
 *                      triangular part of `A` is not referenced. If `uplo='L'`, the
 *                      leading `n`-by-`n` lower triangular part of `A` contains the lower
 *                      triangular part of the matrix A, and the strictly upper
 *                      triangular part of `A` is not referenced.
 *                      On exit, if `info=0`, the transformed matrix, stored in the
 *                      same format as A.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in]     B     Array of dimension (`ldb`, `n`).
 *                      The triangular factor from the Cholesky factorization of B,
 *                      as returned by SPOTRF.
 * @param[in]     ldb   The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[out]    info
 *                      - `info=0`: successful exit.
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 */
void ssygs2(
    const INT itype,
    const char* uplo,
    const INT n,
    f32* restrict A,
    const INT lda,
    const f32* restrict B,
    const INT ldb,
    INT* info)
{
    const f32 ONE = 1.0f;
    const f32 HALF = 0.5f;
    INT upper;
    INT k;
    f32 akk, bkk, ct;

    *info = 0;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    if (itype < 1 || itype > 3) {
        *info = -1;
    } else if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (lda < (n > 1 ? n : 1)) {
        *info = -5;
    } else if (ldb < (n > 1 ? n : 1)) {
        *info = -7;
    }
    if (*info != 0) {
        xerbla("SSYGS2", -(*info));
        return;
    }

    if (itype == 1) {
        if (upper) {
            /* Compute inv(U**T)*A*inv(U) */
            for (k = 0; k < n; k++) {
                akk = A[k + k * lda];
                bkk = B[k + k * ldb];
                akk = akk / (bkk * bkk);
                A[k + k * lda] = akk;

                if (k < n - 1) {
                    cblas_sscal(n - k - 1, ONE / bkk, &A[k + (k + 1) * lda], lda);
                    ct = -HALF * akk;
                    cblas_saxpy(n - k - 1, ct, &B[k + (k + 1) * ldb], ldb,
                                &A[k + (k + 1) * lda], lda);
                    cblas_ssyr2(CblasColMajor, CblasUpper, n - k - 1, -ONE,
                                &A[k + (k + 1) * lda], lda,
                                &B[k + (k + 1) * ldb], ldb,
                                &A[(k + 1) + (k + 1) * lda], lda);
                    cblas_saxpy(n - k - 1, ct, &B[k + (k + 1) * ldb], ldb,
                                &A[k + (k + 1) * lda], lda);
                    cblas_strsv(CblasColMajor, CblasUpper, CblasTrans, CblasNonUnit,
                                n - k - 1, &B[(k + 1) + (k + 1) * ldb], ldb,
                                &A[k + (k + 1) * lda], lda);
                }
            }
        } else {
            /* Compute inv(L)*A*inv(L**T) */
            for (k = 0; k < n; k++) {
                akk = A[k + k * lda];
                bkk = B[k + k * ldb];
                akk = akk / (bkk * bkk);
                A[k + k * lda] = akk;

                if (k < n - 1) {
                    cblas_sscal(n - k - 1, ONE / bkk, &A[(k + 1) + k * lda], 1);
                    ct = -HALF * akk;
                    cblas_saxpy(n - k - 1, ct, &B[(k + 1) + k * ldb], 1,
                                &A[(k + 1) + k * lda], 1);
                    cblas_ssyr2(CblasColMajor, CblasLower, n - k - 1, -ONE,
                                &A[(k + 1) + k * lda], 1,
                                &B[(k + 1) + k * ldb], 1,
                                &A[(k + 1) + (k + 1) * lda], lda);
                    cblas_saxpy(n - k - 1, ct, &B[(k + 1) + k * ldb], 1,
                                &A[(k + 1) + k * lda], 1);
                    cblas_strsv(CblasColMajor, CblasLower, CblasNoTrans, CblasNonUnit,
                                n - k - 1, &B[(k + 1) + (k + 1) * ldb], ldb,
                                &A[(k + 1) + k * lda], 1);
                }
            }
        }
    } else {
        if (upper) {
            /* Compute U*A*U**T */
            for (k = 0; k < n; k++) {
                akk = A[k + k * lda];
                bkk = B[k + k * ldb];

                cblas_strmv(CblasColMajor, CblasUpper, CblasNoTrans, CblasNonUnit,
                            k, B, ldb, &A[0 + k * lda], 1);
                ct = HALF * akk;
                cblas_saxpy(k, ct, &B[0 + k * ldb], 1, &A[0 + k * lda], 1);
                cblas_ssyr2(CblasColMajor, CblasUpper, k, ONE,
                            &A[0 + k * lda], 1, &B[0 + k * ldb], 1, A, lda);
                cblas_saxpy(k, ct, &B[0 + k * ldb], 1, &A[0 + k * lda], 1);
                cblas_sscal(k, bkk, &A[0 + k * lda], 1);
                A[k + k * lda] = akk * (bkk * bkk);
            }
        } else {
            /* Compute L**T*A*L */
            for (k = 0; k < n; k++) {
                akk = A[k + k * lda];
                bkk = B[k + k * ldb];

                cblas_strmv(CblasColMajor, CblasLower, CblasTrans, CblasNonUnit,
                            k, B, ldb, &A[k + 0 * lda], lda);
                ct = HALF * akk;
                cblas_saxpy(k, ct, &B[k + 0 * ldb], ldb, &A[k + 0 * lda], lda);
                cblas_ssyr2(CblasColMajor, CblasLower, k, ONE,
                            &A[k + 0 * lda], lda, &B[k + 0 * ldb], ldb, A, lda);
                cblas_saxpy(k, ct, &B[k + 0 * ldb], ldb, &A[k + 0 * lda], lda);
                cblas_sscal(k, bkk, &A[k + 0 * lda], lda);
                A[k + k * lda] = akk * (bkk * bkk);
            }
        }
    }
}
