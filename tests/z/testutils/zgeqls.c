/**
 * @file zgeqls.c
 * @brief ZGEQLS solves the least squares problem min || A*X - B || using the
 *        QL factorization A = Q*L computed by ZGEQLF.
 */

#include "semicolon_cblas.h"
#include "verify.h"
#include "semicolon_lapack_complex_double.h"

/**
 * Solve the least squares problem
 *     min || A*X - B ||
 * using the QL factorization
 *     A = Q*L
 * computed by ZGEQLF. Large right hand sides are scaled before
 * applying Q, and the solution is returned at the original scale.
 *
 * @param[in]     m      The number of rows of the matrix A. m >= 0.
 * @param[in]     n      The number of columns of the matrix A. m >= n >= 0.
 * @param[in]     nrhs   The number of columns of B. nrhs >= 0.
 * @param[in]     A      Details of the QL factorization of the original matrix A
 *                       as returned by ZGEQLF. Complex*16 array, dimension
 *                       (lda, n).
 * @param[in]     lda    The leading dimension of the array A. lda >= m.
 * @param[in]     tau    Details of the unitary matrix Q. Complex*16
 *                       array, dimension (n).
 * @param[in,out] B      On entry, the m-by-nrhs right hand side matrix B.
 *                       On exit, the n-by-nrhs solution matrix X, stored in
 *                       rows m-n:m-1 (0-indexed). Complex*16 array,
 *                       dimension (ldb, nrhs).
 * @param[in]     ldb    The leading dimension of the array B. ldb >= m.
 * @param[out]    work   Workspace array, dimension (lwork).
 * @param[in]     lwork  The length of the array work. lwork must be at least
 *                       nrhs, and should be at least nrhs*NB.
 * @param[out]    info   = 0: successful exit
 *                       < 0: if info = -i, the i-th argument had an illegal value
 */
void zgeqls(
    const INT m,
    const INT n,
    const INT nrhs,
    c128* A,
    const INT lda,
    const c128* tau,
    c128* B,
    const INT ldb,
    c128* work,
    const INT lwork,
    INT* info)
{
    const c128 CONE = CMPLX(1.0, 0.0);
    f64 bignum, bnrm, br, bi;
    INT i, j;

    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0 || n > m) {
        *info = -2;
    } else if (nrhs < 0) {
        *info = -3;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -5;
    } else if (ldb < (m > 1 ? m : 1)) {
        *info = -8;
    } else if (lwork < 1 || (lwork < nrhs && m > 0 && n > 0)) {
        *info = -10;
    }
    if (*info != 0) {
        xerbla("ZGEQLS", -(*info));
        return;
    }

    if (n == 0 || nrhs == 0 || m == 0)
        return;

    /*
     * Scale large right hand sides before applying Q: tau*w can
     * overflow even when Q' * B and the solution are representable.
     * Use component magnitudes since ABS of a finite complex entry
     * can exceed the overflow threshold.
     */
    bnrm = 0.0;
    for (j = 0; j < nrhs; j++) {
        for (i = 0; i < m; i++) {
            br = fabs(creal(B[i + j * ldb]));
            bi = fabs(cimag(B[i + j * ldb]));
            bnrm = (bnrm > br) ? bnrm : br;
            bnrm = (bnrm > bi) ? bnrm : bi;
        }
    }
    bignum = dlamch("P") / dlamch("S");
    if (bnrm > bignum)
        zlascl("G", 0, 0, bnrm, bignum, m, nrhs, B, ldb, info);

    zunmql("L", "C", m, nrhs, n, A, lda, tau, B, ldb, work, lwork, info);

    cblas_ztrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit,
                n, nrhs, &CONE, &A[(m - n) + 0 * lda], lda, &B[m - n], ldb);

    if (bnrm > bignum)
        zlascl("G", 0, 0, bignum, bnrm, m, nrhs, B, ldb, info);
}
