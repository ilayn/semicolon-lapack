/**
 * @file ztrt03.c
 * @brief ZTRT03 computes the residual for a scaled triangular system.
 *
 * Port of LAPACK TESTING/LIN/ztrt03.f to C.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "verify.h"

/* External declarations */
/**
 * ZTRT03 computes the residual for the solution to a scaled triangular
 * system of equations A*x = s*b, A**T*x = s*b, or A**H*x = s*b.
 *
 * The test ratio is the maximum over the number of right hand sides of
 *    norm(s*b - op(A)*x) / ( norm(op(A)) * norm(x) * EPS ),
 * where op(A) denotes A, A**T, or A**H.
 *
 * @param[in]     uplo    'U' for upper triangular, 'L' for lower triangular.
 * @param[in]     trans   'N' for A*x = s*b, 'T' for A**T*x = s*b, 'C' for A**H*x = s*b.
 * @param[in]     diag    'N' for non-unit triangular, 'U' for unit triangular.
 * @param[in]     n       The order of the matrix A. n >= 0.
 * @param[in]     nrhs    The number of right hand sides. nrhs >= 0.
 * @param[in]     A       Array (lda, n). The triangular matrix A.
 * @param[in]     lda     The leading dimension of A. lda >= max(1,n).
 * @param[in]     scale   The scaling factor s used in the triangular solve.
 * @param[in]     cnorm   Array (n). The 1-norms of the columns of A (not
 *                        counting the diagonal).
 * @param[in]     tscal   The scaling factor used in computing cnorm.
 *                        cnorm contains the column norms of tscal*A.
 * @param[in]     X       Array (ldx, nrhs). The computed solution vectors.
 * @param[in]     ldx     The leading dimension of X. ldx >= max(1,n).
 * @param[in]     B       Array (ldb, nrhs). The right hand side vectors.
 * @param[in]     ldb     The leading dimension of B. ldb >= max(1,n).
 * @param[out]    work    Array (n). Complex workspace.
 * @param[out]    resid   The maximum residual over all right hand sides.
 */
void ztrt03(const char* uplo, const char* trans, const char* diag,
            const INT n, const INT nrhs, const c128* A, const INT lda,
            const f64 scale, const f64* cnorm, const f64 tscal,
            const c128* X, const INT ldx, const c128* B, const INT ldb,
            c128* work, f64* resid)
{
    const f64 ZERO = 0.0;
    const f64 ONE = 1.0;

    INT j, ix;
    f64 eps, smlnum, tnorm, xnorm, xscal, err;

    /* Quick exit if n = 0 or nrhs = 0 */
    if (n <= 0 || nrhs <= 0) {
        *resid = ZERO;
        return;
    }

    eps = dlamch("E");
    smlnum = dlamch("S");

    /* Compute the norm of the triangular matrix A using the column
       norms already computed by ZLATRS. */
    tnorm = ZERO;
    if (diag[0] == 'N' || diag[0] == 'n') {
        for (j = 0; j < n; j++) {
            f64 val = tscal * cabs(A[j * lda + j]) + cnorm[j];
            tnorm = (tnorm > val) ? tnorm : val;
        }
    } else {
        for (j = 0; j < n; j++) {
            f64 val = tscal + cnorm[j];
            tnorm = (tnorm > val) ? tnorm : val;
        }
    }

    /* Compute the maximum over the number of right hand sides of
       norm(op(A)*x - s*b) / ( norm(op(A)) * norm(x) * EPS ). */
    *resid = ZERO;

    for (j = 0; j < nrhs; j++) {
        /* Copy X(:,j) to work */
        cblas_zcopy(n, &X[j * ldx], 1, work, 1);

        /* Find max element of X(:,j) */
        ix = cblas_izamax(n, work, 1);
        xnorm = cabs(X[j * ldx + ix]);
        if (xnorm < ONE) xnorm = ONE;

        xscal = (ONE / xnorm) / (f64)n;
        cblas_zdscal(n, xscal, work, 1);

        /* Compute work = op(A) * work */
        CBLAS_UPLO cblas_uplo = (uplo[0] == 'U' || uplo[0] == 'u') ? CblasUpper : CblasLower;
        CBLAS_TRANSPOSE cblas_trans;
        if (trans[0] == 'N' || trans[0] == 'n')
            cblas_trans = CblasNoTrans;
        else if (trans[0] == 'T' || trans[0] == 't')
            cblas_trans = CblasTrans;
        else
            cblas_trans = CblasConjTrans;
        CBLAS_DIAG cblas_diag = (diag[0] == 'U' || diag[0] == 'u') ? CblasUnit : CblasNonUnit;

        cblas_ztrmv(CblasColMajor, cblas_uplo, cblas_trans, cblas_diag,
                    n, A, lda, work, 1);

        /* Compute work = work - scale * xscal * B(:,j) */
        c128 neg_scale_xscal = CMPLX(-scale * xscal, 0.0);
        cblas_zaxpy(n, &neg_scale_xscal, &B[j * ldb], 1, work, 1);

        /* Find max element of residual */
        ix = cblas_izamax(n, work, 1);
        err = tscal * cabs(work[ix]);

        /* Find max element of X(:,j) for this column */
        ix = cblas_izamax(n, &X[j * ldx], 1);
        xnorm = cabs(X[j * ldx + ix]);

        if (err * smlnum <= xnorm) {
            if (xnorm > ZERO)
                err = err / xnorm;
        } else {
            if (err > ZERO)
                err = ONE / eps;
        }

        if (err * smlnum <= tnorm) {
            if (tnorm > ZERO)
                err = err / tnorm;
        } else {
            if (err > ZERO)
                err = ONE / eps;
        }

        *resid = (*resid > err) ? *resid : err;
    }
}
