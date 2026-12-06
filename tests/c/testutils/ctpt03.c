/**
 * @file ctpt03.c
 * @brief CTPT03 computes the residual for the solution to a scaled triangular
 *        system of equations when A is in packed format.
 *
 * Port of LAPACK TESTING/LIN/ctpt03.f to C.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "verify.h"

/**
 * CTPT03 computes the residual for the solution to a scaled triangular
 * system of equations A*x = s*b, A**T *x = s*b, or A**H *x = s*b
 * when the triangular matrix A is stored in packed format. The test
 * ratio is the maximum over the number of right hand sides of
 *    norm(s*b - op(A)*x) / (norm(op(A)) * norm(x) * EPS),
 * where op(A) denotes A, A**T, or A**H.
 *
 * @param[in]     uplo    = 'U': Upper triangular; = 'L': Lower triangular.
 * @param[in]     trans   = 'N': A*x = s*b; = 'T': A**T*x = s*b; = 'C': A**H*x = s*b.
 * @param[in]     diag    = 'N': Non-unit triangular; = 'U': Unit triangular.
 * @param[in]     n       The order of the matrix A. n >= 0.
 * @param[in]     nrhs    The number of right hand sides. nrhs >= 0.
 * @param[in]     AP      Array (n*(n+1)/2). The triangular matrix A in packed storage.
 * @param[in]     scale   The scaling factor s used in solving the triangular system.
 * @param[in]     cnorm   Array (n). The 1-norms of the columns of A, not counting diagonal.
 * @param[in]     tscal   The scaling factor used in computing the 1-norms in cnorm.
 * @param[in]     X       Array (ldx, nrhs). The computed solution vectors.
 * @param[in]     ldx     The leading dimension of X. ldx >= max(1, n).
 * @param[in]     B       Array (ldb, nrhs). The right hand side vectors.
 * @param[in]     ldb     The leading dimension of B. ldb >= max(1, n).
 * @param[out]    work    Array (n). Complex workspace.
 * @param[out]    resid   The maximum over NRHS of norm(op(A)*x - s*b) / (norm(op(A)) * norm(x) * EPS).
 */
void ctpt03(const char* uplo, const char* trans, const char* diag,
            const INT n, const INT nrhs,
            const c64* AP, const f32 scale, const f32* cnorm,
            const f32 tscal, const c64* X, const INT ldx,
            const c64* B, const INT ldb,
            c64* work, f32* resid)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    INT ix, j, jj;
    f32 eps, err, smlnum, tnorm, xnorm, xscal;

    /* Quick exit if N = 0 or NRHS = 0 */
    if (n <= 0 || nrhs <= 0) {
        *resid = ZERO;
        return;
    }

    eps = slamch("E");
    smlnum = slamch("S");

    /* Compute the norm of the triangular matrix A using the column
     * norms already computed by CLATPS */
    tnorm = ZERO;
    if (diag[0] == 'N' || diag[0] == 'n') {
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            jj = 0;
            for (j = 0; j < n; j++) {
                f32 t = tscal * cabsf(AP[jj]) + cnorm[j];
                tnorm = (tnorm > t) ? tnorm : t;
                jj += j + 2;
            }
        } else {
            jj = 0;
            for (j = 0; j < n; j++) {
                f32 t = tscal * cabsf(AP[jj]) + cnorm[j];
                tnorm = (tnorm > t) ? tnorm : t;
                jj += n - j;
            }
        }
    } else {
        for (j = 0; j < n; j++) {
            f32 t = tscal + cnorm[j];
            tnorm = (tnorm > t) ? tnorm : t;
        }
    }

    /* Compute the maximum over the number of right hand sides of
     * norm(op(A)*x - s*b) / (norm(op(A)) * norm(x) * EPS) */
    *resid = ZERO;

    CBLAS_UPLO cblas_uplo = (uplo[0] == 'U' || uplo[0] == 'u') ? CblasUpper : CblasLower;
    CBLAS_TRANSPOSE cblas_trans;
    if (trans[0] == 'N' || trans[0] == 'n') {
        cblas_trans = CblasNoTrans;
    } else if (trans[0] == 'T' || trans[0] == 't') {
        cblas_trans = CblasTrans;
    } else {
        cblas_trans = CblasConjTrans;
    }
    CBLAS_DIAG cblas_siag = (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit;

    for (j = 0; j < nrhs; j++) {
        cblas_ccopy(n, &X[j * ldx], 1, work, 1);
        ix = (INT)cblas_icamax(n, work, 1);
        xnorm = (ONE > cabsf(X[ix + j * ldx])) ? ONE : cabsf(X[ix + j * ldx]);
        xscal = (ONE / xnorm) / (f32)n;
        cblas_csscal(n, xscal, work, 1);
        cblas_ctpmv(CblasColMajor, cblas_uplo, cblas_trans, cblas_siag,
                   n, AP, work, 1);
        c64 neg_scale_xscal = CMPLXF(-scale * xscal, 0.0f);
        cblas_caxpy(n, &neg_scale_xscal, &B[j * ldb], 1, work, 1);
        ix = (INT)cblas_icamax(n, work, 1);
        err = tscal * cabsf(work[ix]);
        ix = (INT)cblas_icamax(n, &X[j * ldx], 1);
        xnorm = cabsf(X[ix + j * ldx]);
        if (err * smlnum <= xnorm) {
            if (xnorm > ZERO) {
                err = err / xnorm;
            }
        } else {
            if (err > ZERO) {
                err = ONE / eps;
            }
        }
        if (err * smlnum <= tnorm) {
            if (tnorm > ZERO) {
                err = err / tnorm;
            }
        } else {
            if (err > ZERO) {
                err = ONE / eps;
            }
        }
        *resid = (*resid > err) ? *resid : err;
    }
}
