/**
 * @file ctrrfs.c
 * @brief CTRRFS provides error bounds for triangular solve.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CTRRFS provides error bounds and backward error estimates for the
 * solution to a system of linear equations with a triangular
 * coefficient matrix.
 *
 * The solution matrix X must be computed by CTRTRS or some other
 * means before entering this routine. CTRRFS does not do iterative
 * refinement because doing so cannot improve the backward error.
 *
 * @param[in]     uplo
 *                       - `'U'`: A is upper triangular;
 *                       - `'L'`: A is lower triangular.
 * @param[in]     trans  Specifies the form of the system of equations:
 *                       - `'N'`: A * X = B (No transpose)
 *                       - `'T'`: A**T * X = B (Transpose)
 *                       - `'C'`: A**H * X = B (Conjugate transpose)
 * @param[in]     diag
 *                       - `'N'`: A is non-unit triangular;
 *                       - `'U'`: A is unit triangular.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     nrhs   The number of right hand sides, i.e., the number of columns
 *                       of the matrices B and X. `nrhs>=0`.
 * @param[in]     A      Array of dimension `(lda,n)`.
 *                       The triangular matrix A. If `uplo='U'`, the leading n-by-n
 *                       upper triangular part of the array A contains the upper
 *                       triangular matrix, and the strictly lower triangular part of
 *                       A is not referenced. If `uplo='L'`, the leading n-by-n lower
 *                       triangular part of the array A contains the lower triangular
 *                       matrix, and the strictly upper triangular part of A is not
 *                       referenced. If `diag='U'`, the diagonal elements of A are
 *                       also not referenced and are assumed to be 1.
 * @param[in]     lda    The leading dimension of the array A. `lda>=max(1,n)`.
 * @param[in]     B      Array of dimension `(ldb,nrhs)`.
 *                       The right hand side matrix B.
 * @param[in]     ldb    The leading dimension of the array B. `ldb>=max(1,n)`.
 * @param[in]     X      Array of dimension `(ldx,nrhs)`.
 *                       The solution matrix X.
 * @param[in]     ldx    The leading dimension of the array X. `ldx>=max(1,n)`.
 * @param[out]    ferr   Array of dimension `nrhs`.
 *                       The estimated forward error bound for each solution vector
 *                       `X(j)` (the j-th column of the solution matrix X). If
 *                       `xtrue` is the true solution corresponding to `X(j)`,
 *                       `ferr[j]` is an estimated upper bound for the magnitude of
 *                       the largest element in `(X(j)-xtrue)` divided by the
 *                       magnitude of the largest element in `X(j)`. The estimate is
 *                       as reliable as the estimate for `rcond`, and is almost
 *                       always a slight overestimate of the true error.
 * @param[out]    berr   Array of dimension `nrhs`.
 *                       The componentwise relative backward error of each solution
 *                       vector `X(j)` (i.e., the smallest relative change in any
 *                       element of A or B that makes `X(j)` an exact solution).
 * @param[out]    work   Workspace array of dimension `2*n`.
 * @param[out]    rwork  Workspace array of dimension `n`.
 * @param[out]    info
 *                         - `info=0`: successful exit
 *                         - `info<0`: if `info=-i`, the i-th argument had an illegal
 *                           value
 */
void ctrrfs(
    const char* uplo,
    const char* trans,
    const char* diag,
    const INT n,
    const INT nrhs,
    const c64* restrict A,
    const INT lda,
    const c64* restrict B,
    const INT ldb,
    const c64* restrict X,
    const INT ldx,
    f32* restrict ferr,
    f32* restrict berr,
    c64* restrict work,
    f32* restrict rwork,
    INT* info)
{
    const f32 ZERO = 0.0f;

    *info = 0;
    INT upper = (uplo[0] == 'U' || uplo[0] == 'u');
    INT notran = (trans[0] == 'N' || trans[0] == 'n');
    INT nounit = (diag[0] == 'N' || diag[0] == 'n');

    if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -1;
    } else if (!notran && !(trans[0] == 'T' || trans[0] == 't')
               && !(trans[0] == 'C' || trans[0] == 'c')) {
        *info = -2;
    } else if (!nounit && !(diag[0] == 'U' || diag[0] == 'u')) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (nrhs < 0) {
        *info = -5;
    } else if (lda < (n > 1 ? n : 1)) {
        *info = -7;
    } else if (ldb < (n > 1 ? n : 1)) {
        *info = -9;
    } else if (ldx < (n > 1 ? n : 1)) {
        *info = -11;
    }
    if (*info != 0) {
        xerbla("CTRRFS", -(*info));
        return;
    }

    /* Quick return if possible */
    if (n == 0 || nrhs == 0) {
        for (INT j = 0; j < nrhs; j++) {
            ferr[j] = ZERO;
            berr[j] = ZERO;
        }
        return;
    }

    /* NZ = maximum number of nonzero elements in each row of A, plus 1 */
    INT nz = n + 1;
    f32 eps = slamch("E");
    f32 safmin = slamch("S");
    f32 safe1 = nz * safmin;
    f32 safe2 = safe1 / eps;

    CBLAS_UPLO cblas_uplo = upper ? CblasUpper : CblasLower;
    CBLAS_TRANSPOSE cblas_trans;
    if (trans[0] == 'N' || trans[0] == 'n') {
        cblas_trans = CblasNoTrans;
    } else if (trans[0] == 'T' || trans[0] == 't') {
        cblas_trans = CblasTrans;
    } else {
        cblas_trans = CblasConjTrans;
    }
    CBLAS_TRANSPOSE cblas_transn = notran ? CblasNoTrans : CblasConjTrans;
    CBLAS_TRANSPOSE cblas_transt = notran ? CblasConjTrans : CblasNoTrans;
    CBLAS_DIAG cblas_siag = nounit ? CblasNonUnit : CblasUnit;

    /* Do for each right hand side */
    for (INT j = 0; j < nrhs; j++) {

        /*
         * Compute residual R = B - op(A) * X,
         * where op(A) = A, A**T, or A**H, depending on TRANS.
         */
        cblas_ccopy(n, &X[j * ldx], 1, work, 1);
        cblas_ctrmv(CblasColMajor, cblas_uplo, cblas_trans, cblas_siag,
                    n, A, lda, work, 1);
        c64 neg_one = CMPLXF(-1.0f, 0.0f);
        cblas_caxpy(n, &neg_one, &B[j * ldb], 1, work, 1);

        /*
         * Compute componentwise relative backward error from formula
         *
         * max(i) ( abs(R(i)) / ( abs(op(A))*abs(X) + abs(B) )(i) )
         *
         * where abs(Z) is the componentwise absolute value of the matrix
         * or vector Z.  If the i-th component of the denominator is less
         * than SAFE2, then SAFE1 is added to the i-th components of the
         * numerator and denominator before dividing.
         */

        for (INT i = 0; i < n; i++) {
            rwork[i] = cabs1f(B[i + j * ldb]);
        }

        if (notran) {

            /* Compute abs(A)*abs(X) + abs(B). */
            if (upper) {
                if (nounit) {
                    for (INT k = 0; k < n; k++) {
                        f32 xk = cabs1f(X[k + j * ldx]);
                        for (INT i = 0; i <= k; i++) {
                            rwork[i] += cabs1f(A[i + k * lda]) * xk;
                        }
                    }
                } else {
                    for (INT k = 0; k < n; k++) {
                        f32 xk = cabs1f(X[k + j * ldx]);
                        for (INT i = 0; i < k; i++) {
                            rwork[i] += cabs1f(A[i + k * lda]) * xk;
                        }
                        rwork[k] += xk;
                    }
                }
            } else {
                if (nounit) {
                    for (INT k = 0; k < n; k++) {
                        f32 xk = cabs1f(X[k + j * ldx]);
                        for (INT i = k; i < n; i++) {
                            rwork[i] += cabs1f(A[i + k * lda]) * xk;
                        }
                    }
                } else {
                    for (INT k = 0; k < n; k++) {
                        f32 xk = cabs1f(X[k + j * ldx]);
                        for (INT i = k + 1; i < n; i++) {
                            rwork[i] += cabs1f(A[i + k * lda]) * xk;
                        }
                        rwork[k] += xk;
                    }
                }
            }
        } else {

            /* Compute abs(A**H)*abs(X) + abs(B). */
            if (upper) {
                if (nounit) {
                    for (INT k = 0; k < n; k++) {
                        f32 s = ZERO;
                        for (INT i = 0; i <= k; i++) {
                            s += cabs1f(A[i + k * lda]) * cabs1f(X[i + j * ldx]);
                        }
                        rwork[k] += s;
                    }
                } else {
                    for (INT k = 0; k < n; k++) {
                        f32 s = cabs1f(X[k + j * ldx]);
                        for (INT i = 0; i < k; i++) {
                            s += cabs1f(A[i + k * lda]) * cabs1f(X[i + j * ldx]);
                        }
                        rwork[k] += s;
                    }
                }
            } else {
                if (nounit) {
                    for (INT k = 0; k < n; k++) {
                        f32 s = ZERO;
                        for (INT i = k; i < n; i++) {
                            s += cabs1f(A[i + k * lda]) * cabs1f(X[i + j * ldx]);
                        }
                        rwork[k] += s;
                    }
                } else {
                    for (INT k = 0; k < n; k++) {
                        f32 s = cabs1f(X[k + j * ldx]);
                        for (INT i = k + 1; i < n; i++) {
                            s += cabs1f(A[i + k * lda]) * cabs1f(X[i + j * ldx]);
                        }
                        rwork[k] += s;
                    }
                }
            }
        }

        f32 s = ZERO;
        for (INT i = 0; i < n; i++) {
            if (rwork[i] > safe2) {
                f32 tmp = cabs1f(work[i]) / rwork[i];
                s = (s > tmp) ? s : tmp;
            } else {
                f32 tmp = (cabs1f(work[i]) + safe1) / (rwork[i] + safe1);
                s = (s > tmp) ? s : tmp;
            }
        }
        berr[j] = s;

        /*
         * Bound error from formula
         *
         * norm(X - XTRUE) / norm(X) .le. FERR =
         * norm( abs(inv(op(A)))*
         *    ( abs(R) + NZ*EPS*( abs(op(A))*abs(X)+abs(B) ))) / norm(X)
         *
         * where
         *   norm(Z) is the magnitude of the largest component of Z
         *   inv(op(A)) is the inverse of op(A)
         *   abs(Z) is the componentwise absolute value of the matrix or
         *      vector Z
         *   NZ is the maximum number of nonzeros in any row of A, plus 1
         *   EPS is machine epsilon
         *
         * The i-th component of abs(R)+NZ*EPS*(abs(op(A))*abs(X)+abs(B))
         * is incremented by SAFE1 if the i-th component of
         * abs(op(A))*abs(X) + abs(B) is less than SAFE2.
         *
         * Use CLACN2 to estimate the infinity-norm of the matrix
         *    inv(op(A)) * diag(W),
         * where W = abs(R) + NZ*EPS*( abs(op(A))*abs(X)+abs(B) )))
         */
        for (INT i = 0; i < n; i++) {
            if (rwork[i] > safe2) {
                rwork[i] = cabs1f(work[i]) + nz * eps * rwork[i];
            } else {
                rwork[i] = cabs1f(work[i]) + nz * eps * rwork[i] + safe1;
            }
        }

        INT kase = 0;
        INT isave[3] = {0, 0, 0};
        for (;;) {
            clacn2(n, &work[n], work, &ferr[j], &kase, isave);
            if (kase == 0) break;

            if (kase == 1) {
                /* Multiply by diag(W)*inv(op(A)**H). */
                cblas_ctrsv(CblasColMajor, cblas_uplo, cblas_transt,
                            cblas_siag, n, A, lda, work, 1);
                for (INT i = 0; i < n; i++) {
                    work[i] = CMPLXF(rwork[i], 0.0f) * work[i];
                }
            } else {
                /* Multiply by inv(op(A))*diag(W). */
                for (INT i = 0; i < n; i++) {
                    work[i] = CMPLXF(rwork[i], 0.0f) * work[i];
                }
                cblas_ctrsv(CblasColMajor, cblas_uplo, cblas_transn,
                            cblas_siag, n, A, lda, work, 1);
            }
        }

        /* Normalize error. */
        f32 lstres = ZERO;
        for (INT i = 0; i < n; i++) {
            f32 tmp = cabs1f(X[i + j * ldx]);
            lstres = (lstres > tmp) ? lstres : tmp;
        }
        if (lstres != ZERO) {
            ferr[j] = ferr[j] / lstres;
        }
    }
}
