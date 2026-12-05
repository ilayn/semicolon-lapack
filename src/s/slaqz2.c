/**
 * @file slaqz2.c
 * @brief SLAQZ2 chases a 2x2 shift bulge in a matrix pencil down a single position.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SLAQZ2 chases a 2x2 shift bulge in a matrix pencil down a single position.
 *
 * @param[in]     ilq      Determines whether or not to update the matrix Q.
 * @param[in]     ilz      Determines whether or not to update the matrix Z.
 * @param[in]     k        Index indicating the position of the bulge.
 *                         On entry, the bulge is located in
 *                         (A(k+1:k+2,k:k+1),B(k+1:k+2,k:k+1)).
 *                         On exit, the bulge is located in
 *                         (A(k+2:k+3,k+1:k+2),B(k+2:k+3,k+1:k+2)).
 * @param[in]     istartm
 * @param[in]     istopm   Updates to (A,B) are restricted to
 *                         (`istartm:k+3`,`k:istopm`). It is assumed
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
 *                         to columns `k+1-qstart:k+3-qstart` of `Q`.
 * @param[in,out] Q        Array of dimension (`ldq`, `nq`).
 * @param[in]     ldq      The leading dimension of `Q` as declared in
 *                         the calling procedure.
 * @param[in]     nz       The order of the matrix Z.
 * @param[in]     zstart   Start index of the matrix Z. Rotations are applied
 *                         to columns `k-zstart:k+2-zstart` of `Z`.
 * @param[in,out] Z        Array of dimension (`ldz`, `nz`).
 * @param[in]     ldz      The leading dimension of `Z` as declared in
 *                         the calling procedure.
 */
void slaqz2(
    const INT ilq,
    const INT ilz,
    const INT k,
    const INT istartm,
    const INT istopm,
    const INT ihi,
    f32* restrict A,
    const INT lda,
    f32* restrict B,
    const INT ldb,
    const INT nq,
    const INT qstart,
    f32* restrict Q,
    const INT ldq,
    const INT nz,
    const INT zstart,
    f32* restrict Z,
    const INT ldz)
{
    const f32 ZERO = 0.0f;

    f32 h[2 * 3];
    f32 c1, s1, c2, s2, temp;

    if (k + 2 == ihi) {
        /* Shift is located on the edge of the matrix, remove it */
        h[0 + 0 * 2] = B[(ihi - 1) + (ihi - 2) * ldb];
        h[1 + 0 * 2] = B[ihi + (ihi - 2) * ldb];
        h[0 + 1 * 2] = B[(ihi - 1) + (ihi - 1) * ldb];
        h[1 + 1 * 2] = B[ihi + (ihi - 1) * ldb];
        h[0 + 2 * 2] = B[(ihi - 1) + ihi * ldb];
        h[1 + 2 * 2] = B[ihi + ihi * ldb];

        /* Make H upper triangular */
        slartg(h[0 + 0 * 2], h[1 + 0 * 2], &c1, &s1, &temp);
        h[1 + 0 * 2] = ZERO;
        h[0 + 0 * 2] = temp;
        cblas_srot(2, &h[0 + 1 * 2], 2, &h[1 + 1 * 2], 2, c1, s1);

        slartg(h[1 + 2 * 2], h[1 + 1 * 2], &c1, &s1, &temp);
        cblas_srot(1, &h[0 + 2 * 2], 1, &h[0 + 1 * 2], 1, c1, s1);
        slartg(h[0 + 1 * 2], h[0 + 0 * 2], &c2, &s2, &temp);

        cblas_srot(ihi - istartm + 1, &B[istartm + ihi * ldb], 1,
                   &B[istartm + (ihi - 1) * ldb], 1, c1, s1);
        cblas_srot(ihi - istartm + 1, &B[istartm + (ihi - 1) * ldb], 1,
                   &B[istartm + (ihi - 2) * ldb], 1, c2, s2);
        B[(ihi - 1) + (ihi - 2) * ldb] = ZERO;
        B[ihi + (ihi - 2) * ldb] = ZERO;
        cblas_srot(ihi - istartm + 1, &A[istartm + ihi * lda], 1,
                   &A[istartm + (ihi - 1) * lda], 1, c1, s1);
        cblas_srot(ihi - istartm + 1, &A[istartm + (ihi - 1) * lda], 1,
                   &A[istartm + (ihi - 2) * lda], 1, c2, s2);
        if (ilz) {
            cblas_srot(nz, &Z[0 + (ihi - zstart) * ldz], 1,
                       &Z[0 + (ihi - 1 - zstart) * ldz], 1, c1, s1);
            cblas_srot(nz, &Z[0 + (ihi - 1 - zstart) * ldz], 1,
                       &Z[0 + (ihi - 2 - zstart) * ldz], 1, c2, s2);
        }

        slartg(A[(ihi - 1) + (ihi - 2) * lda], A[ihi + (ihi - 2) * lda],
               &c1, &s1, &temp);
        A[(ihi - 1) + (ihi - 2) * lda] = temp;
        A[ihi + (ihi - 2) * lda] = ZERO;
        cblas_srot(istopm - ihi + 2, &A[(ihi - 1) + (ihi - 1) * lda], lda,
                   &A[ihi + (ihi - 1) * lda], lda, c1, s1);
        cblas_srot(istopm - ihi + 2, &B[(ihi - 1) + (ihi - 1) * ldb], ldb,
                   &B[ihi + (ihi - 1) * ldb], ldb, c1, s1);
        if (ilq) {
            cblas_srot(nq, &Q[0 + (ihi - 1 - qstart) * ldq], 1,
                       &Q[0 + (ihi - qstart) * ldq], 1, c1, s1);
        }

        slartg(B[ihi + ihi * ldb], B[ihi + (ihi - 1) * ldb],
               &c1, &s1, &temp);
        B[ihi + ihi * ldb] = temp;
        B[ihi + (ihi - 1) * ldb] = ZERO;
        cblas_srot(ihi - istartm, &B[istartm + ihi * ldb], 1,
                   &B[istartm + (ihi - 1) * ldb], 1, c1, s1);
        cblas_srot(ihi - istartm + 1, &A[istartm + ihi * lda], 1,
                   &A[istartm + (ihi - 1) * lda], 1, c1, s1);
        if (ilz) {
            cblas_srot(nz, &Z[0 + (ihi - zstart) * ldz], 1,
                       &Z[0 + (ihi - 1 - zstart) * ldz], 1, c1, s1);
        }

    } else {
        /* Normal operation, move bulge down */
        h[0 + 0 * 2] = B[(k + 1) + k * ldb];
        h[1 + 0 * 2] = B[(k + 2) + k * ldb];
        h[0 + 1 * 2] = B[(k + 1) + (k + 1) * ldb];
        h[1 + 1 * 2] = B[(k + 2) + (k + 1) * ldb];
        h[0 + 2 * 2] = B[(k + 1) + (k + 2) * ldb];
        h[1 + 2 * 2] = B[(k + 2) + (k + 2) * ldb];

        /* Make H upper triangular */
        slartg(h[0 + 0 * 2], h[1 + 0 * 2], &c1, &s1, &temp);
        h[1 + 0 * 2] = ZERO;
        h[0 + 0 * 2] = temp;
        cblas_srot(2, &h[0 + 1 * 2], 2, &h[1 + 1 * 2], 2, c1, s1);

        /* Calculate Z1 and Z2 */
        slartg(h[1 + 2 * 2], h[1 + 1 * 2], &c1, &s1, &temp);
        cblas_srot(1, &h[0 + 2 * 2], 1, &h[0 + 1 * 2], 1, c1, s1);
        slartg(h[0 + 1 * 2], h[0 + 0 * 2], &c2, &s2, &temp);

        /* Apply transformations from the right */
        cblas_srot(k + 3 - istartm + 1, &A[istartm + (k + 2) * lda], 1,
                   &A[istartm + (k + 1) * lda], 1, c1, s1);
        cblas_srot(k + 3 - istartm + 1, &A[istartm + (k + 1) * lda], 1,
                   &A[istartm + k * lda], 1, c2, s2);
        cblas_srot(k + 2 - istartm + 1, &B[istartm + (k + 2) * ldb], 1,
                   &B[istartm + (k + 1) * ldb], 1, c1, s1);
        cblas_srot(k + 2 - istartm + 1, &B[istartm + (k + 1) * ldb], 1,
                   &B[istartm + k * ldb], 1, c2, s2);
        if (ilz) {
            cblas_srot(nz, &Z[0 + (k + 2 - zstart) * ldz], 1,
                       &Z[0 + (k + 1 - zstart) * ldz], 1, c1, s1);
            cblas_srot(nz, &Z[0 + (k + 1 - zstart) * ldz], 1,
                       &Z[0 + (k - zstart) * ldz], 1, c2, s2);
        }
        B[(k + 1) + k * ldb] = ZERO;
        B[(k + 2) + k * ldb] = ZERO;

        /* Calculate Q1 and Q2 */
        slartg(A[(k + 2) + k * lda], A[(k + 3) + k * lda], &c1, &s1, &temp);
        A[(k + 2) + k * lda] = temp;
        A[(k + 3) + k * lda] = ZERO;
        slartg(A[(k + 1) + k * lda], A[(k + 2) + k * lda], &c2, &s2, &temp);
        A[(k + 1) + k * lda] = temp;
        A[(k + 2) + k * lda] = ZERO;

        /* Apply transformations from the left */
        cblas_srot(istopm - k, &A[(k + 2) + (k + 1) * lda], lda,
                   &A[(k + 3) + (k + 1) * lda], lda, c1, s1);
        cblas_srot(istopm - k, &A[(k + 1) + (k + 1) * lda], lda,
                   &A[(k + 2) + (k + 1) * lda], lda, c2, s2);

        cblas_srot(istopm - k, &B[(k + 2) + (k + 1) * ldb], ldb,
                   &B[(k + 3) + (k + 1) * ldb], ldb, c1, s1);
        cblas_srot(istopm - k, &B[(k + 1) + (k + 1) * ldb], ldb,
                   &B[(k + 2) + (k + 1) * ldb], ldb, c2, s2);
        if (ilq) {
            cblas_srot(nq, &Q[0 + (k + 2 - qstart) * ldq], 1,
                       &Q[0 + (k + 3 - qstart) * ldq], 1, c1, s1);
            cblas_srot(nq, &Q[0 + (k + 1 - qstart) * ldq], 1,
                       &Q[0 + (k + 2 - qstart) * ldq], 1, c2, s2);
        }
    }
}
