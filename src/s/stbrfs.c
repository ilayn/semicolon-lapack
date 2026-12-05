/**
 * @file stbrfs.c
 * @brief STBRFS provides error bounds and backward error estimates for triangular banded systems.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * STBRFS provides error bounds and backward error estimates for the
 * solution to a system of linear equations with a triangular band
 * coefficient matrix.
 *
 * The solution matrix X must be computed by STBTRS or some other
 * means before entering this routine. STBRFS does not do iterative
 * refinement because doing so cannot improve the backward error.
 *
 * @param[in]     uplo
 *                       - `'U'`: A is upper triangular;
 *                       - `'L'`: A is lower triangular.
 * @param[in]     trans  Specifies the form of the system of equations:
 *                       - `'N'`: A * X = B (No transpose)
 *                       - `'T'`: A**T * X = B (Transpose)
 *                       - `'C'`: A**H * X = B (Conjugate transpose = Transpose)
 * @param[in]     diag
 *                       - `'N'`: A is non-unit triangular;
 *                       - `'U'`: A is unit triangular.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     kd     The number of superdiagonals or subdiagonals of the
 *                       triangular band matrix A. `kd>=0`.
 * @param[in]     nrhs   The number of right hand sides, i.e., the number of
 *                       columns of the matrices B and X. `nrhs>=0`.
 * @param[in]     AB     Array of dimension (`ldab`, `n`).
 *                       The upper or lower triangular band matrix A, stored in
 *                       the first `kd+1` rows of the array. The j-th column of A
 *                       is stored in the j-th column of the array AB as follows:
 *                       if `uplo='U'`, `AB[kd+i-j + j*ldab] = A(i,j)` for
 *                       `max(0,j-kd)<=i<=j`;
 *                       if `uplo='L'`, `AB[i-j + j*ldab] = A(i,j)` for
 *                       `j<=i<=min(n-1,j+kd)`.
 *                       If `diag='U'`, the diagonal elements of A are not
 *                       referenced and are assumed to be 1.
 * @param[in]     ldab   The leading dimension of the array AB. `ldab>=kd+1`.
 * @param[in]     B      Array of dimension (`ldb`, `nrhs`).
 *                       The right hand side matrix B.
 * @param[in]     ldb    The leading dimension of the array B. `ldb>=max(1,n)`.
 * @param[in]     X      Array of dimension (`ldx`, `nrhs`).
 *                       The solution matrix X.
 * @param[in]     ldx    The leading dimension of the array X. `ldx>=max(1,n)`.
 * @param[out]    ferr   Array of dimension (`nrhs`).
 *                       The estimated forward error bound for each solution
 *                       vector X(j) (column j of the solution matrix X).
 *                       If XTRUE is the true solution corresponding to X(j),
 *                       `ferr[j]` is an estimated upper bound for the magnitude
 *                       of the largest element in (X(j) - XTRUE) divided by the
 *                       magnitude of the largest element in X(j). The estimate
 *                       is as reliable as the estimate for RCOND, and is almost
 *                       always a slight overestimate of the true error.
 * @param[out]    berr   Array of dimension (`nrhs`).
 *                       The componentwise relative backward error of each
 *                       solution vector X(j) (i.e., the smallest relative change
 *                       in any element of A or B that makes X(j) an exact
 *                       solution).
 * @param[out]    work   Workspace array of dimension (`3*n`).
 * @param[out]    iwork  Workspace array of dimension (`n`).
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal
 *                         value
 */
void stbrfs(
    const char* uplo,
    const char* trans,
    const char* diag,
    const INT n,
    const INT kd,
    const INT nrhs,
    const f32* restrict AB,
    const INT ldab,
    const f32* restrict B,
    const INT ldb,
    const f32* restrict X,
    const INT ldx,
    f32* restrict ferr,
    f32* restrict berr,
    f32* restrict work,
    INT* restrict iwork,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT notran, nounit, upper;
    INT i, j, k, kase, nz;
    f32 eps, lstres, s, safe1, safe2, safmin, xk;
    INT isave[3];

    *info = 0;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    notran = (trans[0] == 'N' || trans[0] == 'n');
    nounit = (diag[0] == 'N' || diag[0] == 'n');

    if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -1;
    } else if (!notran && !(trans[0] == 'T' || trans[0] == 't') &&
               !(trans[0] == 'C' || trans[0] == 'c')) {
        *info = -2;
    } else if (!nounit && !(diag[0] == 'U' || diag[0] == 'u')) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (kd < 0) {
        *info = -5;
    } else if (nrhs < 0) {
        *info = -6;
    } else if (ldab < kd + 1) {
        *info = -8;
    } else if (ldb < (1 > n ? 1 : n)) {
        *info = -10;
    } else if (ldx < (1 > n ? 1 : n)) {
        *info = -12;
    }
    if (*info != 0) {
        xerbla("STBRFS", -(*info));
        return;
    }

    if (n == 0 || nrhs == 0) {
        for (j = 0; j < nrhs; j++) {
            ferr[j] = ZERO;
            berr[j] = ZERO;
        }
        return;
    }

    // NZ = maximum number of nonzero elements in each row of A, plus 1
    nz = kd + 2;
    eps = slamch("E");
    safmin = slamch("S");
    safe1 = nz * safmin;
    safe2 = safe1 / eps;

    CBLAS_UPLO cblas_uplo = upper ? CblasUpper : CblasLower;
    CBLAS_TRANSPOSE cblas_trans = notran ? CblasNoTrans : CblasTrans;
    CBLAS_TRANSPOSE cblas_transt = notran ? CblasTrans : CblasNoTrans;
    CBLAS_DIAG cblas_diag = nounit ? CblasNonUnit : CblasUnit;

    for (j = 0; j < nrhs; j++) {
        // Compute residual R = B - op(A) * X,
        // where op(A) = A or A**T, depending on TRANS.
        cblas_scopy(n, &X[j * ldx], 1, &work[n], 1);
        cblas_stbmv(CblasColMajor, cblas_uplo, cblas_trans, cblas_diag,
                    n, kd, AB, ldab, &work[n], 1);
        cblas_saxpy(n, -ONE, &B[j * ldb], 1, &work[n], 1);

        // Compute componentwise relative backward error from formula
        //
        // max(i) ( abs(R(i)) / ( abs(op(A))*abs(X) + abs(B) )(i) )
        //
        // where abs(Z) is the componentwise absolute value of the matrix
        // or vector Z.  If the i-th component of the denominator is less
        // than SAFE2, then SAFE1 is added to the i-th components of the
        // numerator and denominator before dividing.
        for (i = 0; i < n; i++) {
            work[i] = fabsf(B[i + j * ldb]);
        }

        if (notran) {
            // Compute abs(A)*abs(X) + abs(B)
            if (upper) {
                if (nounit) {
                    for (k = 0; k < n; k++) {
                        xk = fabsf(X[k + j * ldx]);
                        INT istart = (0 > k - kd) ? 0 : k - kd;
                        for (i = istart; i <= k; i++) {
                            work[i] = work[i] + fabsf(AB[kd + i - k + k * ldab]) * xk;
                        }
                    }
                } else {
                    for (k = 0; k < n; k++) {
                        xk = fabsf(X[k + j * ldx]);
                        INT istart = (0 > k - kd) ? 0 : k - kd;
                        for (i = istart; i < k; i++) {
                            work[i] = work[i] + fabsf(AB[kd + i - k + k * ldab]) * xk;
                        }
                        work[k] = work[k] + xk;
                    }
                }
            } else {
                if (nounit) {
                    for (k = 0; k < n; k++) {
                        xk = fabsf(X[k + j * ldx]);
                        INT iend = (n - 1 < k + kd) ? n - 1 : k + kd;
                        for (i = k; i <= iend; i++) {
                            work[i] = work[i] + fabsf(AB[i - k + k * ldab]) * xk;
                        }
                    }
                } else {
                    for (k = 0; k < n; k++) {
                        xk = fabsf(X[k + j * ldx]);
                        INT iend = (n - 1 < k + kd) ? n - 1 : k + kd;
                        for (i = k + 1; i <= iend; i++) {
                            work[i] = work[i] + fabsf(AB[i - k + k * ldab]) * xk;
                        }
                        work[k] = work[k] + xk;
                    }
                }
            }
        } else {
            // Compute abs(A**T)*abs(X) + abs(B)
            if (upper) {
                if (nounit) {
                    for (k = 0; k < n; k++) {
                        s = ZERO;
                        INT istart = (0 > k - kd) ? 0 : k - kd;
                        for (i = istart; i <= k; i++) {
                            s = s + fabsf(AB[kd + i - k + k * ldab]) * fabsf(X[i + j * ldx]);
                        }
                        work[k] = work[k] + s;
                    }
                } else {
                    for (k = 0; k < n; k++) {
                        s = fabsf(X[k + j * ldx]);
                        INT istart = (0 > k - kd) ? 0 : k - kd;
                        for (i = istart; i < k; i++) {
                            s = s + fabsf(AB[kd + i - k + k * ldab]) * fabsf(X[i + j * ldx]);
                        }
                        work[k] = work[k] + s;
                    }
                }
            } else {
                if (nounit) {
                    for (k = 0; k < n; k++) {
                        s = ZERO;
                        INT iend = (n - 1 < k + kd) ? n - 1 : k + kd;
                        for (i = k; i <= iend; i++) {
                            s = s + fabsf(AB[i - k + k * ldab]) * fabsf(X[i + j * ldx]);
                        }
                        work[k] = work[k] + s;
                    }
                } else {
                    for (k = 0; k < n; k++) {
                        s = fabsf(X[k + j * ldx]);
                        INT iend = (n - 1 < k + kd) ? n - 1 : k + kd;
                        for (i = k + 1; i <= iend; i++) {
                            s = s + fabsf(AB[i - k + k * ldab]) * fabsf(X[i + j * ldx]);
                        }
                        work[k] = work[k] + s;
                    }
                }
            }
        }
        s = ZERO;
        for (i = 0; i < n; i++) {
            if (work[i] > safe2) {
                f32 tmp = fabsf(work[n + i]) / work[i];
                s = (s > tmp) ? s : tmp;
            } else {
                f32 tmp = (fabsf(work[n + i]) + safe1) / (work[i] + safe1);
                s = (s > tmp) ? s : tmp;
            }
        }
        berr[j] = s;

        // Bound error from formula
        //
        // norm(X - XTRUE) / norm(X) .le. FERR =
        // norm( abs(inv(op(A)))*
        //    ( abs(R) + NZ*EPS*( abs(op(A))*abs(X)+abs(B) ))) / norm(X)
        //
        // where
        //   norm(Z) is the magnitude of the largest component of Z
        //   inv(op(A)) is the inverse of op(A)
        //   abs(Z) is the componentwise absolute value of the matrix or
        //      vector Z
        //   NZ is the maximum number of nonzeros in any row of A, plus 1
        //   EPS is machine epsilon
        //
        // The i-th component of abs(R)+NZ*EPS*(abs(op(A))*abs(X)+abs(B))
        // is incremented by SAFE1 if the i-th component of
        // abs(op(A))*abs(X) + abs(B) is less than SAFE2.
        //
        // Use SLACN2 to estimate the infinity-norm of the matrix
        //    inv(op(A)) * diag(W),
        // where W = abs(R) + NZ*EPS*( abs(op(A))*abs(X)+abs(B) )))
        for (i = 0; i < n; i++) {
            if (work[i] > safe2) {
                work[i] = fabsf(work[n + i]) + nz * eps * work[i];
            } else {
                work[i] = fabsf(work[n + i]) + nz * eps * work[i] + safe1;
            }
        }

        kase = 0;
        do {
            slacn2(n, &work[2 * n], &work[n], iwork, &ferr[j], &kase, isave);
            if (kase != 0) {
                if (kase == 1) {
                    // Multiply by diag(W)*inv(op(A)**T)
                    cblas_stbsv(CblasColMajor, cblas_uplo, cblas_transt, cblas_diag,
                                n, kd, AB, ldab, &work[n], 1);
                    for (i = 0; i < n; i++) {
                        work[n + i] = work[i] * work[n + i];
                    }
                } else {
                    // Multiply by inv(op(A))*diag(W)
                    for (i = 0; i < n; i++) {
                        work[n + i] = work[i] * work[n + i];
                    }
                    cblas_stbsv(CblasColMajor, cblas_uplo, cblas_trans, cblas_diag,
                                n, kd, AB, ldab, &work[n], 1);
                }
            }
        } while (kase != 0);

        // Normalize error
        lstres = ZERO;
        for (i = 0; i < n; i++) {
            f32 tmp = fabsf(X[i + j * ldx]);
            lstres = (lstres > tmp) ? lstres : tmp;
        }
        if (lstres != ZERO)
            ferr[j] = ferr[j] / lstres;
    }
}
