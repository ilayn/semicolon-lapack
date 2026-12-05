/**
 * @file ctpcon.c
 * @brief CTPCON estimates the reciprocal condition number of a packed triangular matrix.
 */

#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CTPCON estimates the reciprocal of the condition number of a packed
 * triangular matrix A, in either the 1-norm or the infinity-norm.
 *
 * The norm of A is computed and an estimate is obtained for
 * norm(inv(A)), then the reciprocal of the condition number is
 * computed as
 * @rst
 * .. code-block:: text
 *
 *     rcond = 1 / ( norm(A) * norm(inv(A)) )
 * @endrst
 *
 * @param[in]     norm   Specifies whether the 1-norm condition number or the
 *                       infinity-norm condition number is required:
 *                       - `'1'` or `'O'`: 1-norm;
 *                       - `'I'`: Infinity-norm.
 * @param[in]     uplo
 *                       - `'U'`: A is upper triangular;
 *                       - `'L'`: A is lower triangular.
 * @param[in]     diag
 *                       - `'N'`: A is non-unit triangular;
 *                       - `'U'`: A is unit triangular.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     AP     Array of dimension (`n*(n+1)/2`).
 *                       The upper or lower triangular matrix A, packed
 *                       columnwise in a linear array. The j-th column of A is
 *                       stored in the array AP as follows:
 *                       if `uplo='U'`, `AP[i + j*(j+1)/2] = A(i,j)` for `0<=i<=j`;
 *                       if `uplo='L'`, `AP[i + j*(2*n-j-1)/2] = A(i,j)` for
 *                       `j<=i<=n-1`.
 *                       If `diag='U'`, the diagonal elements of A are not
 *                       referenced and are assumed to be 1.
 * @param[out]    rcond  The reciprocal of the condition number of the matrix A,
 *                       computed as `rcond = 1/(norm(A) * norm(inv(A)))`.
 * @param[out]    work   Workspace array of dimension (`2*n`).
 * @param[out]    rwork  Workspace array of dimension (`n`).
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal
 *                         value
 */
void ctpcon(
    const char* norm,
    const char* uplo,
    const char* diag,
    const INT n,
    const c64* restrict AP,
    f32* rcond,
    c64* restrict work,
    f32* restrict rwork,
    INT* info)
{
    const f32 ONE = 1.0f;
    const f32 ZERO = 0.0f;

    INT nounit, onenrm, upper;
    char normin;
    INT ix, kase, kase1;
    f32 ainvnm, anorm, scale, smlnum, xnorm;
    INT isave[3];
    INT info_local;

    *info = 0;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    onenrm = (norm[0] == '1' || norm[0] == 'O' || norm[0] == 'o');
    nounit = (diag[0] == 'N' || diag[0] == 'n');

    if (!onenrm && !(norm[0] == 'I' || norm[0] == 'i')) {
        *info = -1;
    } else if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -2;
    } else if (!nounit && !(diag[0] == 'U' || diag[0] == 'u')) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    }
    if (*info != 0) {
        xerbla("CTPCON", -(*info));
        return;
    }

    if (n == 0) {
        *rcond = ONE;
        return;
    }

    *rcond = ZERO;
    smlnum = slamch("S") * (f32)(1 > n ? 1 : n);

    // Compute the norm of the triangular matrix A
    anorm = clantp(norm, uplo, diag, n, AP, rwork);

    // Continue only if ANORM > 0
    if (anorm > ZERO) {
        // Estimate the norm of the inverse of A
        ainvnm = ZERO;
        normin = 'N';
        if (onenrm) {
            kase1 = 1;
        } else {
            kase1 = 2;
        }
        kase = 0;
        do {
            clacn2(n, &work[n], work, &ainvnm, &kase, isave);
            if (kase != 0) {
                if (kase == kase1) {
                    // Multiply by inv(A)
                    clatps(uplo, "N", diag, &normin, n, AP, work, &scale, rwork, &info_local);
                } else {
                    // Multiply by inv(A**H)
                    clatps(uplo, "C", diag, &normin, n, AP, work, &scale, rwork, &info_local);
                }
                normin = 'Y';

                // Multiply by 1/SCALE if doing so will not cause overflow
                if (scale != ONE) {
                    ix = cblas_icamax(n, work, 1);
                    xnorm = fabsf(crealf(work[ix])) + fabsf(cimagf(work[ix]));
                    if (scale < xnorm * smlnum || scale == ZERO)
                        return;
                    csrscl(n, scale, work, 1);
                }
            }
        } while (kase != 0);

        // Compute the estimate of the reciprocal condition number
        if (ainvnm != ZERO)
            *rcond = (ONE / anorm) / ainvnm;
    }
}
