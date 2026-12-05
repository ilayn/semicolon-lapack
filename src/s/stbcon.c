/**
 * @file stbcon.c
 * @brief STBCON estimates the reciprocal of the condition number of a triangular band matrix.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * STBCON estimates the reciprocal of the condition number of a
 * triangular band matrix A, in either the 1-norm or the infinity-norm.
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
 * @param[in]     kd     The number of superdiagonals or subdiagonals of the
 *                       triangular band matrix A. `kd>=0`.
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
 * @param[out]    rcond  The reciprocal of the condition number of the matrix A,
 *                       computed as `rcond = 1/(norm(A) * norm(inv(A)))`.
 * @param[out]    work   Workspace array of dimension (`3*n`).
 * @param[out]    iwork  Workspace array of dimension (`n`).
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal
 *                         value
 */
void stbcon(
    const char* norm,
    const char* uplo,
    const char* diag,
    const INT n,
    const INT kd,
    const f32* restrict AB,
    const INT ldab,
    f32* rcond,
    f32* restrict work,
    INT* restrict iwork,
    INT* info)
{
    const f32 ONE = 1.0f;
    const f32 ZERO = 0.0f;

    INT nounit, onenrm, upper;
    INT ix, kase, kase1;
    f32 ainvnm, anorm, scale, smlnum, xnorm;
    INT isave[3];
    char normin;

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
    } else if (kd < 0) {
        *info = -5;
    } else if (ldab < kd + 1) {
        *info = -7;
    }
    if (*info != 0) {
        xerbla("STBCON", -(*info));
        return;
    }

    if (n == 0) {
        *rcond = ONE;
        return;
    }

    *rcond = ZERO;
    smlnum = slamch("S") * ((1 > n) ? 1 : n);

    // Compute the norm of the triangular matrix A
    anorm = slantb(norm, uplo, diag, n, kd, AB, ldab, work);

    // Continue only if anorm > 0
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
            slacn2(n, &work[n], work, iwork, &ainvnm, &kase, isave);
            if (kase != 0) {
                if (kase == kase1) {
                    // Multiply by inv(A)
                    slatbs(uplo, "N", diag, &normin, n, kd, AB, ldab, work, &scale, &work[2 * n], info);
                } else {
                    // Multiply by inv(A**T)
                    slatbs(uplo, "T", diag, &normin, n, kd, AB, ldab, work, &scale, &work[2 * n], info);
                }
                normin = 'Y';

                // Multiply by 1/scale if doing so will not cause overflow
                if (scale != ONE) {
                    ix = cblas_isamax(n, work, 1);
                    xnorm = fabsf(work[ix]);
                    if (scale < xnorm * smlnum || scale == ZERO)
                        return;
                    srscl(n, scale, work, 1);
                }
            }
        } while (kase != 0);

        // Compute the estimate of the reciprocal condition number
        if (ainvnm != ZERO)
            *rcond = (ONE / anorm) / ainvnm;
    }
}
