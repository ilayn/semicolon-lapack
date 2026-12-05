/**
 * @file zgebak.c
 * @brief ZGEBAK forms the right or left eigenvectors of a complex general
 *        matrix by backward transformation on the computed eigenvectors of the
 *        balanced matrix output by ZGEBAL.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * ZGEBAK forms the right or left eigenvectors of a complex general matrix
 * by backward transformation on the computed eigenvectors of the
 * balanced matrix output by ZGEBAL.
 *
 * @param[in]     job    Specifies the type of backward transformation required:
 *                       - `'N'`: do nothing, return immediately;
 *                       - `'P'`: do backward transformation for permutation only;
 *                       - `'S'`: do backward transformation for scaling only;
 *                       - `'B'`: do backward transformations for both permutation and
 *                         scaling.
 *                       .
 *                       `job` must be the same as the argument `job` supplied to ZGEBAL.
 * @param[in]     side
 *                       - `'R'`: `V` contains right eigenvectors;
 *                       - `'L'`: `V` contains left eigenvectors.
 * @param[in]     n      The number of rows of the matrix V. `n>=0`.
 * @param[in]     ilo
 * @param[in]     ihi    The integers `ilo` and `ihi` determined by ZGEBAL.
 *                       `0<=ilo<=ihi<=n-1`, if `n>0`; `ilo=0` and `ihi=-1`, if `n=0`.
 * @param[in]     scale  Array of dimension (`n`).
 *                       Details of the permutation and scaling factors, as returned
 *                       by ZGEBAL.
 * @param[in]     m      The number of columns of the matrix V. `m>=0`.
 * @param[in,out] V      Array of dimension (`ldv`, `m`).
 *                       On entry, the matrix of right or left eigenvectors to be
 *                       transformed, as returned by ZHSEIN or ZTREVC.
 *                       On exit, `V` is overwritten by the transformed eigenvectors.
 * @param[in]     ldv    The leading dimension of the array `V`. `ldv>=max(1,n)`.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 */
void zgebak(const char* job, const char* side, const INT n, const INT ilo,
            const INT ihi, const f64* scale, const INT m, c128* V,
            const INT ldv, INT* info)
{
    const f64 ONE = 1.0;

    INT leftv, rightv;
    INT i, ii, k;
    f64 s;

    /* Decode and test the input parameters */
    rightv = (side[0] == 'R' || side[0] == 'r');
    leftv = (side[0] == 'L' || side[0] == 'l');

    *info = 0;
    if (!(job[0] == 'N' || job[0] == 'n') &&
        !(job[0] == 'P' || job[0] == 'p') &&
        !(job[0] == 'S' || job[0] == 's') &&
        !(job[0] == 'B' || job[0] == 'b')) {
        *info = -1;
    } else if (!rightv && !leftv) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (ilo < 0 || ilo > (n > 0 ? n - 1 : 0)) {
        *info = -4;
    } else if (ihi < (ilo < n - 1 ? ilo : n - 1) || ihi > n - 1) {
        *info = -5;
    } else if (m < 0) {
        *info = -7;
    } else if (ldv < (1 > n ? 1 : n)) {
        *info = -9;
    }
    if (*info != 0) {
        xerbla("ZGEBAK", -(*info));
        return;
    }

    /* Quick return if possible */
    if (n == 0) return;
    if (m == 0) return;
    if (job[0] == 'N' || job[0] == 'n') return;

    if (ilo == ihi) goto L30;

    /* Backward balance */
    if (job[0] == 'S' || job[0] == 's' || job[0] == 'B' || job[0] == 'b') {
        if (rightv) {
            for (i = ilo; i <= ihi; i++) {
                s = scale[i];
                cblas_zdscal(m, s, &V[i + 0 * ldv], ldv);
            }
        }

        if (leftv) {
            for (i = ilo; i <= ihi; i++) {
                s = ONE / scale[i];
                cblas_zdscal(m, s, &V[i + 0 * ldv], ldv);
            }
        }
    }

    /* Backward permutation */
    /*
     * For I = ILO-1 step -1 until 0,
     *         IHI+1 step 1 until N-1 do --
     */
L30:
    if (job[0] == 'P' || job[0] == 'p' || job[0] == 'B' || job[0] == 'b') {
        if (rightv) {
            for (ii = 0; ii < n; ii++) {
                i = ii;
                if (i >= ilo && i <= ihi) continue;
                if (i < ilo) i = ilo - 1 - ii;
                k = (INT)scale[i];
                if (k == i) continue;
                cblas_zswap(m, &V[i + 0 * ldv], ldv, &V[k + 0 * ldv], ldv);
            }
        }

        if (leftv) {
            for (ii = 0; ii < n; ii++) {
                i = ii;
                if (i >= ilo && i <= ihi) continue;
                if (i < ilo) i = ilo - 1 - ii;
                k = (INT)scale[i];
                if (k == i) continue;
                cblas_zswap(m, &V[i + 0 * ldv], ldv, &V[k + 0 * ldv], ldv);
            }
        }
    }
}
