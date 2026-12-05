/**
 * @file claein.c
 * @brief CLAEIN computes a specified right or left eigenvector of an upper
 *        Hessenberg matrix by inverse iteration.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CLAEIN uses inverse iteration to find a right or left eigenvector
 * corresponding to the eigenvalue `w` of a complex upper Hessenberg
 * matrix H.
 *
 * @param[in]     rightv
 *                       - `rightv!=0`: compute right eigenvector;
 *                       - `rightv=0`: compute left eigenvector.
 * @param[in]     noinit
 *                       - `noinit!=0`: no initial vector supplied in `V`
 *                       - `noinit=0`: initial vector supplied in `V`.
 * @param[in]     n      The order of the matrix H.  `n>=0`.
 * @param[in]     H      Array of dimension `(ldh,n)`.
 *                       The upper Hessenberg matrix H.
 * @param[in]     ldh    The leading dimension of the array `H`.  `ldh>=max(1,n)`.
 * @param[in]     w      The eigenvalue of H whose corresponding right or left
 *                       eigenvector is to be computed.
 * @param[in,out] V      Array of dimension `(n)`.
 *                       On entry, if `noinit=0`, `V` must contain a starting
 *                       vector for inverse iteration; otherwise `V` need not be set.
 *                       On exit, `V` contains the computed eigenvector, normalized so
 *                       that the component of largest magnitude has magnitude 1; here
 *                       the magnitude of a complex number (x,y) is taken to be
 *                       `|x| + |y|`.
 * @param[out]    B      Array of dimension `(ldb,n)`.
 * @param[in]     ldb    The leading dimension of the array `B`.  `ldb>=max(1,n)`.
 * @param[out]    rwork  Array of dimension `(n)`.
 * @param[in]     eps3   A small machine-dependent value which is used to perturb
 *                       close eigenvalues, and to replace zero pivots.
 * @param[in]     smlnum A machine-dependent value close to the underflow threshold.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info=1`: inverse iteration did not converge; `V` is set to the
 *                         last iterate.
 */
void claein(
    const INT rightv,
    const INT noinit,
    const INT n,
    const c64* restrict H,
    const INT ldh,
    const c64 w,
    c64* restrict V,
    c64* restrict B,
    const INT ldb,
    f32* restrict rwork,
    const f32 eps3,
    const f32 smlnum,
    INT* info)
{
    const f32 RZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 TENTH = 0.1f;
    const c64 CZERO = CMPLXF(0.0f, 0.0f);

    INT i, ierr, its, j;
    f32 nrmsml, rootn, rtemp, scale, v0norm, v1norm;
    c64 ei, ej, temp, x;

    *info = 0;

    /*     Each starting vector gets one solve, from v0 to v1.  The residual
     *     of v1 is SCALE times the norm of v0, over the norm of v1, so the
     *     acceptance test below requires the growth V1NORM/(SCALE*V0NORM)
     *     to be at least 1/(10*N*EPS3).  It is written with the ratio
     *     V0NORM/(N*EPS3), which is of order one, because the reciprocal
     *     of N*EPS3 overflows when EPS3 is small.  A starting vector that
     *     has underflowed to zero (V0NORM = 0) is not accepted. */
    rootn = sqrtf((f32)n);
    nrmsml = (ONE > eps3 * rootn ? ONE : eps3 * rootn) * smlnum;

    /*     Form B = H - W*I (except that the subdiagonal elements are not
     *     stored). */
    for (j = 0; j < n; j++) {
        for (i = 0; i < j; i++) {
            B[i + j * ldb] = H[i + j * ldh];
        }
        B[j + j * ldb] = H[j + j * ldh] - w;
    }

    if (noinit) {
        /*        Initialize V. */
        for (i = 0; i < n; i++) {
            V[i] = CMPLXF(eps3, 0.0f);
        }
    } else {
        /*        Scale supplied initial vector. */
        v0norm = cblas_scnrm2(n, V, 1);
        f32 denom = v0norm > nrmsml ? v0norm : nrmsml;
        cblas_csscal(n, (eps3 * rootn) / denom, V, 1);
    }

    if (rightv) {
        /*        LU decomposition with partial pivoting of B, replacing zero
         *        pivots by EPS3. */
        for (i = 0; i < n - 1; i++) {
            ei = H[i + 1 + i * ldh];
            if (cabs1f(B[i + i * ldb]) < cabs1f(ei)) {
                /*              Interchange rows and eliminate. */
                x = cladiv(B[i + i * ldb], ei);
                B[i + i * ldb] = ei;
                for (j = i + 1; j < n; j++) {
                    temp = B[i + 1 + j * ldb];
                    B[i + 1 + j * ldb] = B[i + j * ldb] - x * temp;
                    B[i + j * ldb] = temp;
                }
            } else {
                /*              Eliminate without interchange. */
                if (B[i + i * ldb] == CZERO) {
                    B[i + i * ldb] = CMPLXF(eps3, 0.0f);
                }
                x = cladiv(ei, B[i + i * ldb]);
                if (x != CZERO) {
                    for (j = i + 1; j < n; j++) {
                        B[i + 1 + j * ldb] = B[i + 1 + j * ldb] - x * B[i + j * ldb];
                    }
                }
            }
        }
        if (B[n - 1 + (n - 1) * ldb] == CZERO) {
            B[n - 1 + (n - 1) * ldb] = CMPLXF(eps3, 0.0f);
        }
    } else {
        /*        UL decomposition with partial pivoting of B, replacing zero
         *        pivots by EPS3. */
        for (j = n - 1; j >= 1; j--) {
            ej = H[j + (j - 1) * ldh];
            if (cabs1f(B[j + j * ldb]) < cabs1f(ej)) {
                /*              Interchange columns and eliminate. */
                x = cladiv(B[j + j * ldb], ej);
                B[j + j * ldb] = ej;
                for (i = 0; i < j; i++) {
                    temp = B[i + (j - 1) * ldb];
                    B[i + (j - 1) * ldb] = B[i + j * ldb] - x * temp;
                    B[i + j * ldb] = temp;
                }
            } else {
                /*              Eliminate without interchange. */
                if (B[j + j * ldb] == CZERO) {
                    B[j + j * ldb] = CMPLXF(eps3, 0.0f);
                }
                x = cladiv(ej, B[j + j * ldb]);
                if (x != CZERO) {
                    for (i = 0; i < j; i++) {
                        B[i + (j - 1) * ldb] = B[i + (j - 1) * ldb] - x * B[i + j * ldb];
                    }
                }
            }
        }
        if (B[0] == CZERO) {
            B[0] = CMPLXF(eps3, 0.0f);
        }
    }

    char normin = 'N';
    char trans = rightv ? 'N' : 'C';
    for (its = 0; its < n; its++) {
        v0norm = cblas_scasum(n, V, 1);

        /*        Solve U*x = scale*v for a right eigenvector
         *          or U**H *x = scale*v for a left eigenvector,
         *        overwriting x on v. */
        clatrs("U", &trans, "N", &normin, n, B, ldb, V, &scale, rwork, &ierr);
        normin = 'Y';

        /*        Test for sufficient growth in the norm of v. */
        v1norm = cblas_scasum(n, V, 1);
        if (v0norm > RZERO &&
            v1norm >= (TENTH * scale) *
            (v0norm / ((f32)n * eps3))) {
            goto L120;
        }

        /*        Choose new orthogonal starting vector and try again. */
        rtemp = eps3 / (rootn + ONE);
        V[0] = CMPLXF(eps3, 0.0f);
        for (i = 1; i < n; i++) {
            V[i] = CMPLXF(rtemp, 0.0f);
        }
        V[n - its - 1] = V[n - its - 1] - CMPLXF(eps3 * rootn, 0.0f);
    }

    /*     Failure to find eigenvector in N iterations. */
    *info = 1;

L120:
    /*     Normalize eigenvector. */
    i = cblas_icamax(n, V, 1);
    cblas_csscal(n, ONE / cabs1f(V[i]), V, 1);
}
