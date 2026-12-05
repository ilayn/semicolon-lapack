/**
 * @file zggbak.c
 * @brief ZGGBAK forms the right or left eigenvectors of a complex generalized eigenvalue problem.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZGGBAK forms the right or left eigenvectors of a complex generalized
 * eigenvalue problem A*x = lambda*B*x, by backward transformation on
 * the computed eigenvectors of the balanced pair of matrices output by
 * ZGGBAL.
 *
 * @param[in]     job     Specifies the type of backward transformation required:
 *                        - `'N'`: do nothing, return immediately;
 *                        - `'P'`: do backward transformation for permutation only;
 *                        - `'S'`: do backward transformation for scaling only;
 *                        - `'B'`: do backward transformations for both permutation and
 *                          scaling.
 *                        .
 *                        `job` must be the same as the argument `job` supplied to ZGGBAL.
 * @param[in]     side
 *                        - `'R'`: `V` contains right eigenvectors;
 *                        - `'L'`: `V` contains left eigenvectors.
 * @param[in]     n       The number of rows of the matrix V. `n>=0`.
 * @param[in]     ilo
 * @param[in]     ihi     The integers `ilo` and `ihi` determined by ZGGBAL.
 *                        `0<=ilo<=ihi<=n-1`, if `n>0`; `ilo=0` and `ihi=-1`, if `n=0`.
 * @param[in]     lscale  Array of dimension (`n`).
 *                        Details of the permutations and/or scaling factors applied
 *                        to the left side of A and B, as returned by ZGGBAL.
 * @param[in]     rscale  Array of dimension (`n`).
 *                        Details of the permutations and/or scaling factors applied
 *                        to the right side of A and B, as returned by ZGGBAL.
 * @param[in]     m       The number of columns of the matrix V. `m>=0`.
 * @param[in,out] V       Array of dimension (`ldv`, `m`).
 *                        On entry, the matrix of right or left eigenvectors to be
 *                        transformed, as returned by ZTGEVC.
 *                        On exit, `V` is overwritten by the transformed eigenvectors.
 * @param[in]     ldv     The leading dimension of the matrix V. `ldv>=max(1,n)`.
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *
 * @par Further Details:
 * @rst
 * See R.C. Ward, Balancing the generalized eigenvalue problem,
 * SIAM J. Sci. Stat. Comp. 2 (1981), 141-152.
 * https://doi.org/10.1137/0902012
 * @endrst
 */
void zggbak(
    const char* job,
    const char* side,
    const INT n,
    const INT ilo,
    const INT ihi,
    const f64* restrict lscale,
    const f64* restrict rscale,
    const INT m,
    c128* restrict V,
    const INT ldv,
    INT* info)
{
    INT leftv, rightv;
    INT i, k;

    /* Test the input parameters */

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
    } else if (ilo < 0) {
        *info = -4;
    } else if (n == 0 && ihi == -1 && ilo != 0) {
        *info = -4;
    } else if (n > 0 && (ihi < ilo || ihi > n - 1)) {
        *info = -5;
    } else if (n == 0 && ilo == 0 && ihi != -1) {
        *info = -5;
    } else if (m < 0) {
        *info = -8;
    } else if (ldv < (1 > n ? 1 : n)) {
        *info = -10;
    }
    if (*info != 0) {
        xerbla("ZGGBAK", -(*info));
        return;
    }

    /* Quick return if possible */

    if (n == 0) return;
    if (m == 0) return;
    if (job[0] == 'N' || job[0] == 'n') return;

    if (ilo != ihi) {

        /* Backward balance */

        if (job[0] == 'S' || job[0] == 's' || job[0] == 'B' || job[0] == 'b') {

            /* Backward transformation on right eigenvectors */

            if (rightv) {
                for (i = ilo; i <= ihi; i++) {
                    cblas_zdscal(m, rscale[i], &V[i], ldv);
                }
            }

            /* Backward transformation on left eigenvectors */

            if (leftv) {
                for (i = ilo; i <= ihi; i++) {
                    cblas_zdscal(m, lscale[i], &V[i], ldv);
                }
            }
        }
    }

    /* Backward permutation */

    if (job[0] == 'P' || job[0] == 'p' || job[0] == 'B' || job[0] == 'b') {

        /* Backward permutation on right eigenvectors */

        if (rightv) {
            for (i = ilo - 1; i >= 0; i--) {
                k = (INT)rscale[i];
                if (k == i) continue;
                cblas_zswap(m, &V[i], ldv, &V[k], ldv);
            }
            for (i = ihi + 1; i < n; i++) {
                k = (INT)rscale[i];
                if (k == i) continue;
                cblas_zswap(m, &V[i], ldv, &V[k], ldv);
            }
        }

        /* Backward permutation on left eigenvectors */

        if (leftv) {
            for (i = ilo - 1; i >= 0; i--) {
                k = (INT)lscale[i];
                if (k == i) continue;
                cblas_zswap(m, &V[i], ldv, &V[k], ldv);
            }
            for (i = ihi + 1; i < n; i++) {
                k = (INT)lscale[i];
                if (k == i) continue;
                cblas_zswap(m, &V[i], ldv, &V[k], ldv);
            }
        }
    }
}
