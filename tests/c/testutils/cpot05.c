/**
 * @file cpot05.c
 * @brief CPOT05 tests the error bounds from iterative refinement for
 *        Hermitian positive definite systems.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "verify.h"

/**
 * CPOT05 tests the error bounds from iterative refinement for the
 * computed solution to a system of equations A*X = B, where A is a
 * Hermitian n by n matrix.
 *
 * RESLTS[0] = test of the error bound
 *           = norm(X - XACT) / ( norm(X) * FERR )
 *
 * A large value is returned if this ratio is not less than one.
 *
 * RESLTS[1] = residual from the iterative refinement routine
 *           = the maximum of BERR / ( (n+1)*EPS + (*) ), where
 *             (*) = (n+1)*UNFL / (min_i (abs(A)*abs(X) +abs(b))_i )
 *
 * @param[in]     uplo    Specifies whether the upper or lower triangular part
 *                        of the Hermitian matrix A is stored:
 *                        = 'U': Upper triangular
 *                        = 'L': Lower triangular
 * @param[in]     n       The number of rows of the matrices X, B, and XACT. n >= 0.
 * @param[in]     nrhs    The number of columns of X, B, and XACT. nrhs >= 0.
 * @param[in]     A       Complex*16 array, dimension (lda, n).
 *                        The Hermitian matrix A.
 * @param[in]     lda     The leading dimension of the array A. lda >= max(1,n).
 * @param[in]     B       Complex*16 array, dimension (ldb, nrhs).
 *                        The right hand side vectors.
 * @param[in]     ldb     The leading dimension of the array B. ldb >= max(1,n).
 * @param[in]     X       Complex*16 array, dimension (ldx, nrhs).
 *                        The computed solution vectors.
 * @param[in]     ldx     The leading dimension of the array X. ldx >= max(1,n).
 * @param[in]     XACT    Complex*16 array, dimension (ldxact, nrhs).
 *                        The exact solution vectors.
 * @param[in]     ldxact  The leading dimension of the array XACT.
 *                        ldxact >= max(1,n).
 * @param[in]     ferr    Double precision array, dimension (nrhs).
 *                        The estimated forward error bounds for each solution.
 * @param[in]     berr    Double precision array, dimension (nrhs).
 *                        The componentwise relative backward error of each solution.
 * @param[out]    reslts  Double precision array, dimension (2).
 *                        RESLTS[0] = max over NRHS of norm(X-XACT)/(norm(X)*FERR)
 *                        RESLTS[1] = max over NRHS of BERR/((n+1)*EPS+(*))
 */
void cpot05(
    const char* uplo,
    const INT n,
    const INT nrhs,
    const c64* const restrict A,
    const INT lda,
    const c64* const restrict B,
    const INT ldb,
    const c64* const restrict X,
    const INT ldx,
    const c64* const restrict XACT,
    const INT ldxact,
    const f32* const restrict ferr,
    const f32* const restrict berr,
    f32* const restrict reslts)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    // Quick exit if n = 0 or nrhs = 0
    if (n <= 0 || nrhs <= 0) {
        reslts[0] = ZERO;
        reslts[1] = ZERO;
        return;
    }

    f32 eps = slamch("E");
    f32 unfl = slamch("S");
    f32 ovfl = ONE / unfl;
    INT upper = (uplo[0] == 'U' || uplo[0] == 'u');

    // Test 1: Compute the maximum of
    //   norm(X - XACT) / ( norm(X) * FERR )
    // over all the vectors X and XACT using the infinity-norm.
    f32 errbnd = ZERO;
    for (INT j = 0; j < nrhs; j++) {
        // Find infinity norm of X(:,j)
        INT imax = cblas_icamax(n, &X[j * ldx], 1);
        f32 xnorm = cabs1f(X[imax + j * ldx]);
        if (xnorm < unfl) xnorm = unfl;

        f32 diff = ZERO;
        for (INT i = 0; i < n; i++) {
            f32 d = cabs1f(X[i + j * ldx] - XACT[i + j * ldxact]);
            diff = (diff > d) ? diff : d;
        }

        if (xnorm > ONE) {
            // Normal case
        } else if (diff <= ovfl * xnorm) {
            // Normal case
        } else {
            errbnd = ONE / eps;
            continue;
        }

        if (diff / xnorm <= ferr[j]) {
            f32 tmp = (diff / xnorm) / ferr[j];
            errbnd = (errbnd > tmp) ? errbnd : tmp;
        } else {
            errbnd = ONE / eps;
        }
    }
    reslts[0] = errbnd;

    // Test 2: Compute the maximum of BERR / ( (n+1)*EPS + (*) ), where
    // (*) = (n+1)*UNFL / (min_i (abs(A)*abs(X) + abs(b))_i )
    for (INT k = 0; k < nrhs; k++) {
        f32 axbi = ZERO;
        for (INT i = 0; i < n; i++) {
            f32 tmp = cabs1f(B[i + k * ldb]);
            if (upper) {
                // Upper: A(j,i) for j<i stored as A(j,i); diagonal uses real part
                for (INT j = 0; j < i; j++) {
                    tmp += cabs1f(A[j + i * lda]) * cabs1f(X[j + k * ldx]);
                }
                tmp += fabsf(crealf(A[i + i * lda])) * cabs1f(X[i + k * ldx]);
                for (INT j = i + 1; j < n; j++) {
                    tmp += cabs1f(A[i + j * lda]) * cabs1f(X[j + k * ldx]);
                }
            } else {
                // Lower: A(i,j) for j<i stored as A(i,j); diagonal uses real part
                for (INT j = 0; j < i; j++) {
                    tmp += cabs1f(A[i + j * lda]) * cabs1f(X[j + k * ldx]);
                }
                tmp += fabsf(crealf(A[i + i * lda])) * cabs1f(X[i + k * ldx]);
                for (INT j = i + 1; j < n; j++) {
                    tmp += cabs1f(A[j + i * lda]) * cabs1f(X[j + k * ldx]);
                }
            }
            if (i == 0) {
                axbi = tmp;
            } else {
                axbi = (axbi < tmp) ? axbi : tmp;
            }
        }
        f32 np1 = (f32)(n + 1);
        f32 denom = np1 * eps + np1 * unfl / (axbi > np1 * unfl ? axbi : np1 * unfl);
        f32 tmp2 = berr[k] / denom;
        if (k == 0) {
            reslts[1] = tmp2;
        } else {
            reslts[1] = (reslts[1] > tmp2) ? reslts[1] : tmp2;
        }
    }
}
