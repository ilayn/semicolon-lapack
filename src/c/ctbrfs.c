/**
 * @file ctbrfs.c
 * @brief CTBRFS provides error bounds and backward error estimates for triangular banded systems.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CTBRFS provides error bounds and backward error estimates for the
 * solution to a system of linear equations with a triangular band
 * coefficient matrix.
 *
 * The solution matrix X must be computed by CTBTRS or some other
 * means before entering this routine. CTBRFS does not do iterative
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
 * @param[out]    work   Workspace array of dimension (`2*n`).
 * @param[out]    rwork  Workspace array of dimension (`n`).
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal
 *                         value
 */
void ctbrfs(
    const char* uplo,
    const char* trans,
    const char* diag,
    const INT n,
    const INT kd,
    const INT nrhs,
    const c64* restrict AB,
    const INT ldab,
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
    const c64 ONE = CMPLXF(1.0f, 0.0f);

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
        xerbla("CTBRFS", -(*info));
        return;
    }

    if (n == 0 || nrhs == 0) {
        for (j = 0; j < nrhs; j++) {
            ferr[j] = ZERO;
            berr[j] = ZERO;
        }
        return;
    }

    const char* transn;
    const char* transt;
    if (notran) {
        transn = "N";
        transt = "C";
    } else {
        transn = "C";
        transt = "N";
    }

    nz = kd + 2;
    eps = slamch("E");
    safmin = slamch("S");
    safe1 = nz * safmin;
    safe2 = safe1 / eps;

    CBLAS_UPLO cblas_uplo = upper ? CblasUpper : CblasLower;
    CBLAS_DIAG cblas_siag = nounit ? CblasNonUnit : CblasUnit;
    CBLAS_TRANSPOSE cblas_trans;
    if (notran) cblas_trans = CblasNoTrans;
    else if (trans[0] == 'T' || trans[0] == 't') cblas_trans = CblasTrans;
    else cblas_trans = CblasConjTrans;
    CBLAS_TRANSPOSE cblas_transn = (transn[0] == 'N') ? CblasNoTrans : CblasConjTrans;
    CBLAS_TRANSPOSE cblas_transt = (transt[0] == 'N') ? CblasNoTrans : CblasConjTrans;

    for (j = 0; j < nrhs; j++) {

        cblas_ccopy(n, &X[j * ldx], 1, work, 1);
        cblas_ctbmv(CblasColMajor, cblas_uplo, cblas_trans, cblas_siag,
                    n, kd, AB, ldab, work, 1);
        c64 neg_one = -ONE;
        cblas_caxpy(n, &neg_one, &B[j * ldb], 1, work, 1);

        for (i = 0; i < n; i++) {
            rwork[i] = cabs1f(B[i + j * ldb]);
        }

        if (notran) {

            if (upper) {
                if (nounit) {
                    for (k = 0; k < n; k++) {
                        xk = cabs1f(X[k + j * ldx]);
                        INT istart = (0 > k - kd) ? 0 : k - kd;
                        for (i = istart; i <= k; i++) {
                            rwork[i] = rwork[i] +
                                       cabs1f(AB[kd + i - k + k * ldab]) * xk;
                        }
                    }
                } else {
                    for (k = 0; k < n; k++) {
                        xk = cabs1f(X[k + j * ldx]);
                        INT istart = (0 > k - kd) ? 0 : k - kd;
                        for (i = istart; i < k; i++) {
                            rwork[i] = rwork[i] +
                                       cabs1f(AB[kd + i - k + k * ldab]) * xk;
                        }
                        rwork[k] = rwork[k] + xk;
                    }
                }
            } else {
                if (nounit) {
                    for (k = 0; k < n; k++) {
                        xk = cabs1f(X[k + j * ldx]);
                        INT iend = (n - 1 < k + kd) ? n - 1 : k + kd;
                        for (i = k; i <= iend; i++) {
                            rwork[i] = rwork[i] +
                                       cabs1f(AB[i - k + k * ldab]) * xk;
                        }
                    }
                } else {
                    for (k = 0; k < n; k++) {
                        xk = cabs1f(X[k + j * ldx]);
                        INT iend = (n - 1 < k + kd) ? n - 1 : k + kd;
                        for (i = k + 1; i <= iend; i++) {
                            rwork[i] = rwork[i] +
                                       cabs1f(AB[i - k + k * ldab]) * xk;
                        }
                        rwork[k] = rwork[k] + xk;
                    }
                }
            }
        } else {

            if (upper) {
                if (nounit) {
                    for (k = 0; k < n; k++) {
                        s = ZERO;
                        INT istart = (0 > k - kd) ? 0 : k - kd;
                        for (i = istart; i <= k; i++) {
                            s = s + cabs1f(AB[kd + i - k + k * ldab]) *
                                    cabs1f(X[i + j * ldx]);
                        }
                        rwork[k] = rwork[k] + s;
                    }
                } else {
                    for (k = 0; k < n; k++) {
                        s = cabs1f(X[k + j * ldx]);
                        INT istart = (0 > k - kd) ? 0 : k - kd;
                        for (i = istart; i < k; i++) {
                            s = s + cabs1f(AB[kd + i - k + k * ldab]) *
                                    cabs1f(X[i + j * ldx]);
                        }
                        rwork[k] = rwork[k] + s;
                    }
                }
            } else {
                if (nounit) {
                    for (k = 0; k < n; k++) {
                        s = ZERO;
                        INT iend = (n - 1 < k + kd) ? n - 1 : k + kd;
                        for (i = k; i <= iend; i++) {
                            s = s + cabs1f(AB[i - k + k * ldab]) *
                                    cabs1f(X[i + j * ldx]);
                        }
                        rwork[k] = rwork[k] + s;
                    }
                } else {
                    for (k = 0; k < n; k++) {
                        s = cabs1f(X[k + j * ldx]);
                        INT iend = (n - 1 < k + kd) ? n - 1 : k + kd;
                        for (i = k + 1; i <= iend; i++) {
                            s = s + cabs1f(AB[i - k + k * ldab]) *
                                    cabs1f(X[i + j * ldx]);
                        }
                        rwork[k] = rwork[k] + s;
                    }
                }
            }
        }
        s = ZERO;
        for (i = 0; i < n; i++) {
            if (rwork[i] > safe2) {
                f32 tmp = cabs1f(work[i]) / rwork[i];
                s = (s > tmp) ? s : tmp;
            } else {
                f32 tmp = (cabs1f(work[i]) + safe1) / (rwork[i] + safe1);
                s = (s > tmp) ? s : tmp;
            }
        }
        berr[j] = s;

        for (i = 0; i < n; i++) {
            if (rwork[i] > safe2) {
                rwork[i] = cabs1f(work[i]) + nz * eps * rwork[i];
            } else {
                rwork[i] = cabs1f(work[i]) + nz * eps * rwork[i] + safe1;
            }
        }

        kase = 0;
        do {
            clacn2(n, &work[n], work, &ferr[j], &kase, isave);
            if (kase != 0) {
                if (kase == 1) {
                    cblas_ctbsv(CblasColMajor, cblas_uplo, cblas_transt, cblas_siag,
                                n, kd, AB, ldab, work, 1);
                    for (i = 0; i < n; i++) {
                        work[i] = CMPLXF(rwork[i], 0.0f) * work[i];
                    }
                } else {
                    for (i = 0; i < n; i++) {
                        work[i] = CMPLXF(rwork[i], 0.0f) * work[i];
                    }
                    cblas_ctbsv(CblasColMajor, cblas_uplo, cblas_transn, cblas_siag,
                                n, kd, AB, ldab, work, 1);
                }
            }
        } while (kase != 0);

        lstres = ZERO;
        for (i = 0; i < n; i++) {
            f32 tmp = cabs1f(X[i + j * ldx]);
            lstres = (lstres > tmp) ? lstres : tmp;
        }
        if (lstres != ZERO)
            ferr[j] = ferr[j] / lstres;
    }
}
