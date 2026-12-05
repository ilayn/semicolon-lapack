/**
 * @file claqhb.c
 * @brief CLAQHB scales a Hermitian band matrix using scaling factors computed by CPBEQU.
 */

#include <complex.h>
#include "semicolon_lapack_complex_single.h"

#define THRESH 0.1f

/**
 * CLAQHB equilibrates a Hermitian band matrix A
 * using the scaling factors in the vector S.
 *
 * @param[in]     uplo   Specifies whether the upper or lower triangular part
 *                       of the Hermitian matrix A is stored.
 *                       - `'U'`: Upper triangular
 *                       - `'L'`: Lower triangular
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     kd     The number of super-diagonals of the matrix A if
 *                       `uplo='U'`, or the number of sub-diagonals if
 *                       `uplo='L'`. `kd>=0`.
 * @param[in,out] AB     Array of dimension (`ldab`, `n`).
 *                       On entry, the upper or lower triangle of the Hermitian
 *                       band matrix A, stored in the first `kd+1` rows of the
 *                       array. The j-th column of A is stored in the j-th
 *                       column of the array `AB` as follows:
 *                       if `uplo='U'`, `AB[kd+i-j + j*ldab] = A(i,j)` for
 *                       `max(0,j-kd)<=i<=j`;
 *                       if `uplo='L'`, `AB[i-j + j*ldab] = A(i,j)` for
 *                       `j<=i<=min(n-1,j+kd)`.
 *                       On exit, if `equed='Y'`, `AB` contains the equilibrated
 *                       matrix diag(S) * A * diag(S), in the same storage
 *                       format as A.
 * @param[in]     ldab   The leading dimension of the array `AB`. `ldab>=kd+1`.
 * @param[in]     S      Array of dimension (`n`).
 *                       The scale factors for A.
 * @param[in]     scond  Ratio of the smallest `S[i]` to the largest `S[i]`.
 * @param[in]     amax   Absolute value of largest matrix entry.
 * @param[out]    equed  Specifies whether or not equilibration was done.
 *                       - `'N'`: No equilibration.
 *                       - `'Y'`: Equilibration was done, i.e., A has been
 *                         replaced by diag(S) * A * diag(S).
 *
 * @par Internal Parameters:
 * @rst
 * ``THRESH`` is a threshold value used to decide if scaling should be done
 * based on the ratio of the scaling factors. If ``scond < THRESH``,
 * scaling is done.
 *
 * ``LARGE`` and ``SMALL`` are threshold values used to decide if scaling
 * should be done based on the absolute size of the largest matrix element.
 * If ``amax > LARGE`` or ``amax < SMALL``, scaling is done.
 * @endrst
 */
void claqhb(
    const char* uplo,
    const INT n,
    const INT kd,
    c64* restrict AB,
    const INT ldab,
    const f32* restrict S,
    const f32 scond,
    const f32 amax,
    char* equed)
{
    const f32 ONE = 1.0f;

    INT i, j;
    f32 cj, large, small;

    if (n <= 0) {
        *equed = 'N';
        return;
    }

    small = slamch("S") / slamch("P");
    large = ONE / small;

    if (scond >= THRESH && amax >= small && amax <= large) {
        *equed = 'N';
    } else {
        if (uplo[0] == 'U' || uplo[0] == 'u') {
            for (j = 0; j < n; j++) {
                cj = S[j];
                for (i = (0 > j - kd ? 0 : j - kd); i < j; i++) {
                    AB[kd + i - j + j * ldab] = cj * S[i] * AB[kd + i - j + j * ldab];
                }
                AB[kd + j * ldab] = cj * cj * crealf(AB[kd + j * ldab]);
            }
        } else {
            for (j = 0; j < n; j++) {
                cj = S[j];
                AB[j * ldab] = cj * cj * crealf(AB[j * ldab]);
                for (i = j + 1; i < (n < j + kd + 1 ? n : j + kd + 1); i++) {
                    AB[i - j + j * ldab] = cj * S[i] * AB[i - j + j * ldab];
                }
            }
        }
        *equed = 'Y';
    }
}
