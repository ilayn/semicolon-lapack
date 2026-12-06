/**
 * @file ctbt05.c
 * @brief CTBT05 tests the error bounds from iterative refinement for a
 *        triangular band system.
 *
 * Port of LAPACK TESTING/LIN/ctbt05.f to C.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "verify.h"

/**
 * CTBT05 tests the error bounds from iterative refinement for the
 * computed solution to a system of equations A*X = B, where A is a
 * triangular band matrix.
 *
 * RESLTS[0] = test of the error bound
 *           = norm(X - XACT) / (norm(X) * FERR)
 *
 * A large value is returned if this ratio is not less than one.
 *
 * RESLTS[1] = residual from the iterative refinement routine
 *           = the maximum of BERR / (NZ*EPS + (*)), where
 *             (*) = NZ*UNFL / (min_i (abs(A)*abs(X) + abs(b))_i)
 *             and NZ = max. number of nonzeros in any row of A, plus 1
 *
 * @param[in]     uplo    Specifies whether the matrix A is upper or lower triangular.
 *                        = 'U': Upper triangular
 *                        = 'L': Lower triangular
 * @param[in]     trans   Specifies the form of the system of equations.
 *                        = 'N': A * X = B  (No transpose)
 *                        = 'T': A'* X = B  (Transpose)
 *                        = 'C': A'* X = B  (Conjugate transpose = Transpose)
 * @param[in]     diag    Specifies whether or not the matrix A is unit triangular.
 *                        = 'N': Non-unit triangular
 *                        = 'U': Unit triangular
 * @param[in]     n       The order of the matrix A. n >= 0.
 * @param[in]     kd      The number of super-diagonals (UPLO='U') or sub-diagonals
 *                        (UPLO='L') of A. kd >= 0.
 * @param[in]     nrhs    The number of right hand sides. nrhs >= 0.
 * @param[in]     AB      Array (ldab, n). The triangular band matrix A.
 * @param[in]     ldab    The leading dimension of AB. ldab >= kd+1.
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
void ctbt05(const char* uplo, const char* trans, const char* diag,
            const INT n, const INT kd, const INT nrhs,
            const c64* AB, const INT ldab,
            const c64* B, const INT ldb,
            const c64* X, const INT ldx,
            const c64* XACT, const INT ldxact,
            const f32* ferr, const f32* berr,
            f32* reslts)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    INT notran, unit, upper;
    INT i, ifu, imax, j, k, nz;
    f32 axbi, diff, eps, errbnd, ovfl, tmp, unfl, xnorm;

    /* Quick exit if N = 0 or NRHS = 0. */
    if (n <= 0 || nrhs <= 0) {
        reslts[0] = ZERO;
        reslts[1] = ZERO;
        return;
    }

    eps = slamch("E");
    unfl = slamch("S");
    ovfl = ONE / unfl;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    notran = (trans[0] == 'N' || trans[0] == 'n');
    unit = (diag[0] == 'U' || diag[0] == 'u');
    nz = (kd < n - 1 ? kd : n - 1) + 1;

    /* Test 1: Compute the maximum of
     * norm(X - XACT) / (norm(X) * FERR)
     * over all the vectors X and XACT using the infinity-norm. */
    errbnd = ZERO;
    for (j = 0; j < nrhs; j++) {
        imax = cblas_icamax(n, &X[j * ldx], 1);
        xnorm = fmaxf(cabs1f(X[imax + j * ldx]), unfl);
        diff = ZERO;
        for (i = 0; i < n; i++) {
            f32 d = cabs1f(X[i + j * ldx] - XACT[i + j * ldxact]);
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
            f32 r = (diff / xnorm) / ferr[j];
            errbnd = (errbnd > r) ? errbnd : r;
        } else {
            errbnd = ONE / eps;
        }
    }
    reslts[0] = errbnd;

    /* Test 2: Compute the maximum of BERR / (NZ*EPS + (*)), where
     * (*) = NZ*UNFL / (min_i (abs(A)*abs(X) + abs(b))_i) */
    ifu = unit ? 1 : 0;
    reslts[1] = ZERO;

    for (k = 0; k < nrhs; k++) {
        axbi = ZERO;
        for (i = 0; i < n; i++) {
            tmp = cabs1f(B[i + k * ldb]);
            if (upper) {
                if (!notran) {
                    /* UPPER, TRANS/CONJTRANS: DO 40 J = MAX(I-KD,1), I-IFU
                     * Fortran: AB(KD+1-I+J, I) = A(J, I) (0-based: AB[kd+j-i + i*ldab]) */
                    INT jstart = (i - kd > 0) ? i - kd : 0;
                    for (j = jstart; j < i + 1 - ifu; j++) {
                        tmp += cabs1f(AB[kd + j - i + i * ldab]) * cabs1f(X[j + k * ldx]);
                    }
                    if (unit) {
                        tmp += cabs1f(X[i + k * ldx]);
                    }
                } else {
                    /* UPPER, NOTRAN: DO 50 J = I+IFU, MIN(I+KD,N)
                     * Fortran: AB(KD+1+I-J, J) = A(I, J) (0-based: AB[kd+i-j + j*ldab]) */
                    if (unit) {
                        tmp += cabs1f(X[i + k * ldx]);
                    }
                    INT jend = (i + kd < n - 1) ? i + kd : n - 1;
                    for (j = i + ifu; j <= jend; j++) {
                        tmp += cabs1f(AB[kd + i - j + j * ldab]) * cabs1f(X[j + k * ldx]);
                    }
                }
            } else {
                if (notran) {
                    /* LOWER, NOTRAN: DO 60 J = MAX(I-KD,1), I-IFU
                     * Fortran: AB(1+I-J, J) = A(I, J) (0-based: AB[i-j + j*ldab]) */
                    INT jstart = (i - kd > 0) ? i - kd : 0;
                    for (j = jstart; j < i + 1 - ifu; j++) {
                        tmp += cabs1f(AB[i - j + j * ldab]) * cabs1f(X[j + k * ldx]);
                    }
                    if (unit) {
                        tmp += cabs1f(X[i + k * ldx]);
                    }
                } else {
                    /* LOWER, TRANS/CONJTRANS: DO 70 J = I+IFU, MIN(I+KD,N)
                     * Fortran: AB(1+J-I, I) = A(J, I) (0-based: AB[j-i + i*ldab]) */
                    if (unit) {
                        tmp += cabs1f(X[i + k * ldx]);
                    }
                    INT jend = (i + kd < n - 1) ? i + kd : n - 1;
                    for (j = i + ifu; j <= jend; j++) {
                        tmp += cabs1f(AB[j - i + i * ldab]) * cabs1f(X[j + k * ldx]);
                    }
                }
            }
            if (i == 0) {
                axbi = tmp;
            } else {
                axbi = (axbi < tmp) ? axbi : tmp;
            }
        }
        tmp = berr[k] / (nz * eps + nz * unfl / fmaxf(axbi, nz * unfl));
        if (k == 0) {
            reslts[1] = tmp;
        } else {
            reslts[1] = (reslts[1] > tmp) ? reslts[1] : tmp;
        }
    }
}
