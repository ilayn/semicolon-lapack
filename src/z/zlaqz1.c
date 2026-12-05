/**
 * @file zlaqz1.c
 * @brief ZLAQZ1 chases a 1x1 shift bulge in a matrix pencil down a single position.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>

/**
 * ZLAQZ1 chases a 1x1 shift bulge in a matrix pencil down a single position.
 *
 * @param[in]     ilq      Determines whether or not to update the matrix Q.
 * @param[in]     ilz      Determines whether or not to update the matrix Z.
 * @param[in]     k        Index indicating the position of the bulge.
 *                         On entry, the bulge is located in
 *                         (A(k+1,k),B(k+1,k)).
 *                         On exit, the bulge is located in
 *                         (A(k+2,k+1),B(k+2,k+1)).
 * @param[in]     istartm
 * @param[in]     istopm   Updates to (A,B) are restricted to
 *                         (`istartm:k+2`,`k:istopm`). It is assumed
 *                         without checking that `istartm<=k+1` and
 *                         `k+2<=istopm`.
 * @param[in]     ihi
 * @param[in,out] A        Array of dimension (`lda`, N).
 * @param[in]     lda      The leading dimension of `A` as declared in
 *                         the calling procedure.
 * @param[in,out] B        Array of dimension (`ldb`, N).
 * @param[in]     ldb      The leading dimension of `B` as declared in
 *                         the calling procedure.
 * @param[in]     nq       The order of the matrix Q.
 * @param[in]     qstart   Start index of the matrix Q. Rotations are applied
 *                         to columns `k+1-qstart:k+2-qstart` of `Q`.
 * @param[in,out] Q        Array of dimension (`ldq`, `nq`).
 * @param[in]     ldq      The leading dimension of `Q` as declared in
 *                         the calling procedure.
 * @param[in]     nz       The order of the matrix Z.
 * @param[in]     zstart   Start index of the matrix Z. Rotations are applied
 *                         to columns `k-zstart:k+1-zstart` of `Z`.
 * @param[in,out] Z        Array of dimension (`ldz`, `nz`).
 * @param[in]     ldz      The leading dimension of `Z` as declared in
 *                         the calling procedure.
 */
void zlaqz1(const INT ilq, const INT ilz, const INT k, const INT istartm,
            const INT istopm, const INT ihi, c128* A, const INT lda,
            c128* B, const INT ldb, const INT nq, const INT qstart,
            c128* Q, const INT ldq, const INT nz, const INT zstart,
            c128* Z, const INT ldz)
{
    const c128 CZERO = CMPLX(0.0, 0.0);

    f64 c;
    c128 s, temp;

    if (k + 1 == ihi) {

        /* Shift is located on the edge of the matrix, remove it */

        zlartg(B[ihi + ihi * ldb], B[ihi + (ihi - 1) * ldb], &c, &s,
               &temp);
        B[ihi + ihi * ldb] = temp;
        B[ihi + (ihi - 1) * ldb] = CZERO;
        zrot(ihi - istartm, &B[istartm + ihi * ldb], 1,
             &B[istartm + (ihi - 1) * ldb], 1, c, s);
        zrot(ihi - istartm + 1, &A[istartm + ihi * lda], 1,
             &A[istartm + (ihi - 1) * lda], 1, c, s);
        if (ilz) {
            zrot(nz, &Z[(ihi - zstart) * ldz], 1,
                 &Z[(ihi - zstart - 1) * ldz], 1, c, s);
        }

    } else {

        /* Normal operation, move bulge down */

        /* Apply transformation from the right */

        zlartg(B[(k + 1) + (k + 1) * ldb], B[(k + 1) + k * ldb], &c, &s,
               &temp);
        B[(k + 1) + (k + 1) * ldb] = temp;
        B[(k + 1) + k * ldb] = CZERO;
        zrot(k - istartm + 3, &A[istartm + (k + 1) * lda], 1,
             &A[istartm + k * lda], 1, c, s);
        zrot(k - istartm + 1, &B[istartm + (k + 1) * ldb], 1,
             &B[istartm + k * ldb], 1, c, s);
        if (ilz) {
            zrot(nz, &Z[(k - zstart + 1) * ldz], 1,
                 &Z[(k - zstart) * ldz], 1, c, s);
        }

        /* Apply transformation from the left */

        zlartg(A[(k + 1) + k * lda], A[(k + 2) + k * lda], &c, &s, &temp);
        A[(k + 1) + k * lda] = temp;
        A[(k + 2) + k * lda] = CZERO;
        zrot(istopm - k, &A[(k + 1) + (k + 1) * lda], lda,
             &A[(k + 2) + (k + 1) * lda], lda, c, s);
        zrot(istopm - k, &B[(k + 1) + (k + 1) * ldb], ldb,
             &B[(k + 2) + (k + 1) * ldb], ldb, c, s);
        if (ilq) {
            zrot(nq, &Q[(k - qstart + 1) * ldq], 1,
                 &Q[(k - qstart + 2) * ldq], 1, c, conj(s));
        }

    }
}
