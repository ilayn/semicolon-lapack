/**
 * @file ztpt05.c
 * @brief ZTPT05 tests the error bounds from iterative refinement for a
 *        triangular system when A is in packed format.
 *
 * Port of LAPACK TESTING/LIN/ztpt05.f to C.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "verify.h"

/**
 * ZTPT05 tests the error bounds from iterative refinement for the
 * computed solution to a system of equations A*X = B, where A is a
 * triangular matrix in packed storage format.
 *
 * RESLTS[0] = test of the error bound
 *           = norm(X - XACT) / (norm(X) * FERR)
 *
 * RESLTS[1] = residual from the iterative refinement routine
 *           = the maximum of BERR / ((n+1)*EPS + (*)), where
 *             (*) = (n+1)*UNFL / (min_i (abs(A)*abs(X) + abs(b))_i)
 *
 * @param[in]     uplo    = 'U': Upper triangular; = 'L': Lower triangular.
 * @param[in]     trans   = 'N': A * X = B; = 'T': A' * X = B; = 'C': A' * X = B.
 * @param[in]     diag    = 'N': Non-unit triangular; = 'U': Unit triangular.
 * @param[in]     n       The order of the matrix A. n >= 0.
 * @param[in]     nrhs    The number of right hand sides. nrhs >= 0.
 * @param[in]     AP      Array (n*(n+1)/2). The triangular matrix A in packed storage.
 * @param[in]     B       Array (ldb, nrhs). The right hand side vectors.
 * @param[in]     ldb     The leading dimension of B. ldb >= max(1, n).
 * @param[in]     X       Array (ldx, nrhs). The computed solution vectors.
 * @param[in]     ldx     The leading dimension of X. ldx >= max(1, n).
 * @param[in]     XACT    Array (ldxact, nrhs). The exact solution vectors.
 * @param[in]     ldxact  The leading dimension of XACT. ldxact >= max(1, n).
 * @param[in]     ferr    Array (nrhs). The estimated forward error bounds.
 * @param[in]     berr    Array (nrhs). The componentwise relative backward errors.
 * @param[out]    reslts  Array (2). The test results.
 */
void ztpt05(const char* uplo, const char* trans, const char* diag,
            const INT n, const INT nrhs,
            const c128* AP, const c128* B, const INT ldb,
            const c128* X, const INT ldx,
            const c128* XACT, const INT ldxact,
            const f64* ferr, const f64* berr,
            f64* reslts)
{
    const f64 ZERO = 0.0;
    const f64 ONE = 1.0;
    INT notran, unit, upper;
    INT i, ifu, imax, j, jc, k;
    f64 axbi, diff, eps, errbnd, ovfl, tmp, unfl, xnorm;

    /* Quick exit if N = 0 or NRHS = 0 */
    if (n <= 0 || nrhs <= 0) {
        reslts[0] = ZERO;
        reslts[1] = ZERO;
        return;
    }

    eps = dlamch("E");
    unfl = dlamch("S");
    ovfl = ONE / unfl;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    notran = (trans[0] == 'N' || trans[0] == 'n');
    unit = (diag[0] == 'U' || diag[0] == 'u');

    /* Test 1: Compute the maximum of
     * norm(X - XACT) / (norm(X) * FERR)
     * over all the vectors X and XACT using the infinity-norm. */
    errbnd = ZERO;
    for (j = 0; j < nrhs; j++) {
        imax = (INT)cblas_izamax(n, &X[j * ldx], 1);
        xnorm = fmax(cabs1(X[imax + j * ldx]), unfl);
        diff = ZERO;
        for (i = 0; i < n; i++) {
            f64 d = cabs1(X[i + j * ldx] - XACT[i + j * ldxact]);
            diff = (diff > d) ? diff : d;
        }

        if (xnorm > ONE) {
            /* Continue to ratio computation */
        } else if (diff <= ovfl * xnorm) {
            /* Continue to ratio computation */
        } else {
            errbnd = ONE / eps;
            continue;
        }

        if (diff / xnorm <= ferr[j]) {
            f64 r = (diff / xnorm) / ferr[j];
            errbnd = (errbnd > r) ? errbnd : r;
        } else {
            errbnd = ONE / eps;
        }
    }
    reslts[0] = errbnd;

    /* Test 2: Compute the maximum of BERR / ((n+1)*EPS + (*)), where
     * (*) = (n+1)*UNFL / (min_i (abs(A)*abs(X) + abs(b))_i) */
    ifu = unit ? 1 : 0;
    reslts[1] = ZERO;

    for (k = 0; k < nrhs; k++) {
        axbi = ZERO;
        for (i = 0; i < n; i++) {
            tmp = cabs1(B[i + k * ldb]);
            if (upper) {
                jc = (i * (i + 1)) / 2;
                if (!notran) {
                    for (j = 0; j < i + 1 - ifu; j++) {
                        tmp += cabs1(AP[jc + j]) * cabs1(X[j + k * ldx]);
                    }
                    if (unit) {
                        tmp += cabs1(X[i + k * ldx]);
                    }
                } else {
                    jc += i;
                    if (unit) {
                        tmp += cabs1(X[i + k * ldx]);
                        jc += i + 1;
                    }
                    for (j = i + ifu; j < n; j++) {
                        tmp += cabs1(AP[jc]) * cabs1(X[j + k * ldx]);
                        jc += j + 1;
                    }
                }
            } else {
                if (notran) {
                    jc = i;
                    for (j = 0; j < i + 1 - ifu; j++) {
                        tmp += cabs1(AP[jc]) * cabs1(X[j + k * ldx]);
                        jc += n - j - 1;
                    }
                    if (unit) {
                        tmp += cabs1(X[i + k * ldx]);
                    }
                } else {
                    jc = i * (n - i) + (i * (i + 1)) / 2;
                    if (unit) {
                        tmp += cabs1(X[i + k * ldx]);
                    }
                    for (j = i + ifu; j < n; j++) {
                        tmp += cabs1(AP[jc + j - i]) * cabs1(X[j + k * ldx]);
                    }
                }
            }
            if (i == 0) {
                axbi = tmp;
            } else {
                axbi = (axbi < tmp) ? axbi : tmp;
            }
        }
        tmp = berr[k] / ((n + 1) * eps + (n + 1) * unfl /
              fmax(axbi, (n + 1) * unfl));
        if (k == 0) {
            reslts[1] = tmp;
        } else {
            reslts[1] = (reslts[1] > tmp) ? reslts[1] : tmp;
        }
    }
}
