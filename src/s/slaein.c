/**
 * @file slaein.c
 * @brief SLAEIN computes a specified right or left eigenvector of an upper
 *        Hessenberg matrix by inverse iteration.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SLAEIN uses inverse iteration to find a right or left eigenvector
 * corresponding to the eigenvalue (`wr`,`wi`) of a real upper Hessenberg
 * matrix H.
 *
 * @param[in]     rightv
 *                       - `rightv!=0`: compute right eigenvector;
 *                       - `rightv=0`: compute left eigenvector.
 * @param[in]     noinit
 *                       - `noinit!=0`: no initial vector supplied in (`vr`,`vi`).
 *                       - `noinit=0`: initial vector supplied in (`vr`,`vi`).
 * @param[in]     n      The order of the matrix H.  `n>=0`.
 * @param[in]     H      Array of dimension `(ldh,n)`.
 *                       The upper Hessenberg matrix H.
 * @param[in]     ldh    The leading dimension of the array `H`.  `ldh>=max(1,n)`.
 * @param[in]     wr
 * @param[in]     wi     The real and imaginary parts of the eigenvalue of H whose
 *                       corresponding right or left eigenvector is to be computed.
 * @param[in,out] vr     Array of dimension `(n)`.
 * @param[in,out] vi     Array of dimension `(n)`.
 *                       On entry, if `noinit=0` and `wi=0.0`, `vr` must contain
 *                       a real starting vector for inverse iteration using the real
 *                       eigenvalue `wr`; if `noinit=0` and `wi!=0.0`, `vr` and `vi`
 *                       must contain the real and imaginary parts of a complex
 *                       starting vector for inverse iteration using the complex
 *                       eigenvalue (`wr`,`wi`); otherwise `vr` and `vi` need not be set.
 *                       On exit, if `wi=0.0` (real eigenvalue), `vr` contains the
 *                       computed real eigenvector; if `wi!=0.0` (complex eigenvalue),
 *                       `vr` and `vi` contain the real and imaginary parts of the
 *                       computed complex eigenvector. The eigenvector is normalized
 *                       so that the component of largest magnitude has magnitude 1;
 *                       here the magnitude of a complex number (x,y) is taken to be
 *                       `|x| + |y|`.
 *                       `vi` is not referenced if `wi=0.0`.
 * @param[out]    B      Array of dimension `(ldb,n)`.
 * @param[in]     ldb    The leading dimension of the array `B`.  `ldb>=n+1`.
 * @param[out]    work   Array of dimension `(n)`.
 * @param[in]     eps3   A small machine-dependent value which is used to perturb
 *                       close eigenvalues, and to replace zero pivots.
 * @param[in]     smlnum A machine-dependent value close to the underflow threshold.
 * @param[in]     bignum A machine-dependent value close to the overflow threshold.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info=1`: inverse iteration did not converge; `vr` is set to the
 *                         last iterate, and so is `vi` if `wi!=0.0`.
 */
void slaein(
    const INT rightv,
    const INT noinit,
    const INT n,
    const f32* restrict H,
    const INT ldh,
    const f32 wr,
    const f32 wi,
    f32* restrict vr,
    f32* restrict vi,
    f32* restrict B,
    const INT ldb,
    f32* restrict work,
    const f32 eps3,
    const f32 smlnum,
    const f32 bignum,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 TENTH = 0.1f;

    INT i, i1, i2, i3, ierr, its, j;
    f32 absbii, absbjj, ei, ej, growto, norm, nrmsml;
    f32 rec, rootn, scale, temp, v0norm, v1norm, vcrit, vmax, w, w1, x, xi, xr, y;
    const char* trans;
    char normin;

    *info = 0;

    /* Each starting vector gets one solve, from v0 to v1.  The residual
     * of v1 is SCALE times the norm of v0, over the norm of v1, so the
     * acceptance test below requires the growth V1NORM/(SCALE*V0NORM)
     * to be at least 1/(10*N*EPS3).  For a real eigenvalue it is
     * written with the ratio V0NORM/(N*EPS3), which is of order one,
     * because the reciprocal of N*EPS3 overflows when EPS3 is small.
     * A starting vector that has underflowed to zero (V0NORM = 0) is
     * not accepted. */
    rootn = sqrtf((f32)n);
    nrmsml = ONE > eps3 * rootn ? ONE : eps3 * rootn;
    nrmsml *= smlnum;

    /* Form B = H - (wr,wi)*I (except that the subdiagonal elements and
     * the imaginary parts of the diagonal elements are not stored). */
    for (j = 0; j < n; j++) {
        for (i = 0; i < j; i++) {
            B[i + j * ldb] = H[i + j * ldh];
        }
        B[j + j * ldb] = H[j + j * ldh] - wr;
    }

    if (wi == ZERO) {
        /* Real eigenvalue */

        if (noinit) {
            /* Set initial vector */
            for (i = 0; i < n; i++) {
                vr[i] = eps3;
            }
        } else {
            /* Scale supplied initial vector */
            v0norm = cblas_snrm2(n, vr, 1);
            f32 denom = v0norm > nrmsml ? v0norm : nrmsml;
            cblas_sscal(n, (eps3 * rootn) / denom, vr, 1);
        }

        if (rightv) {
            /* LU decomposition with partial pivoting of B, replacing zero
             * pivots by eps3. */
            for (i = 0; i < n - 1; i++) {
                ei = H[i + 1 + i * ldh];
                if (fabsf(B[i + i * ldb]) < fabsf(ei)) {
                    /* Interchange rows and eliminate */
                    x = B[i + i * ldb] / ei;
                    B[i + i * ldb] = ei;
                    for (j = i + 1; j < n; j++) {
                        temp = B[i + 1 + j * ldb];
                        B[i + 1 + j * ldb] = B[i + j * ldb] - x * temp;
                        B[i + j * ldb] = temp;
                    }
                } else {
                    /* Eliminate without interchange */
                    if (B[i + i * ldb] == ZERO) {
                        B[i + i * ldb] = eps3;
                    }
                    x = ei / B[i + i * ldb];
                    if (x != ZERO) {
                        for (j = i + 1; j < n; j++) {
                            B[i + 1 + j * ldb] -= x * B[i + j * ldb];
                        }
                    }
                }
            }
            if (B[n - 1 + (n - 1) * ldb] == ZERO) {
                B[n - 1 + (n - 1) * ldb] = eps3;
            }

            trans = "N";
        } else {
            /* UL decomposition with partial pivoting of B, replacing zero
             * pivots by eps3. */
            for (j = n - 1; j >= 1; j--) {
                ej = H[j + (j - 1) * ldh];
                if (fabsf(B[j + j * ldb]) < fabsf(ej)) {
                    /* Interchange columns and eliminate */
                    x = B[j + j * ldb] / ej;
                    B[j + j * ldb] = ej;
                    for (i = 0; i < j; i++) {
                        temp = B[i + (j - 1) * ldb];
                        B[i + (j - 1) * ldb] = B[i + j * ldb] - x * temp;
                        B[i + j * ldb] = temp;
                    }
                } else {
                    /* Eliminate without interchange */
                    if (B[j + j * ldb] == ZERO) {
                        B[j + j * ldb] = eps3;
                    }
                    x = ej / B[j + j * ldb];
                    if (x != ZERO) {
                        for (i = 0; i < j; i++) {
                            B[i + (j - 1) * ldb] -= x * B[i + j * ldb];
                        }
                    }
                }
            }
            if (B[0] == ZERO) {
                B[0] = eps3;
            }

            trans = "T";
        }

        normin = 'N';
        for (its = 0; its < n; its++) {
            v0norm = cblas_sasum(n, vr, 1);

            /* Solve U*x = scale*v for a right eigenvector
             *   or U**T*x = scale*v for a left eigenvector,
             * overwriting x on v. */
            slatrs("U", trans, "N", &normin, n, B, ldb, vr, &scale, work, &ierr);
            normin = 'Y';

            /* Test for sufficient growth in the norm of v */
            v1norm = cblas_sasum(n, vr, 1);
            if (v0norm > ZERO &&
                v1norm >= (TENTH * scale) *
                (v0norm / ((f32)n * eps3))) {
                goto L120;
            }

            /* Choose new orthogonal starting vector and try again */
            temp = eps3 / (rootn + ONE);
            vr[0] = eps3;
            for (i = 1; i < n; i++) {
                vr[i] = temp;
            }
            vr[n - its - 1] -= eps3 * rootn;
        }

        /* Failure to find eigenvector in n iterations */
        *info = 1;

    L120:
        /* Normalize eigenvector */
        i = cblas_isamax(n, vr, 1);
        cblas_sscal(n, ONE / fabsf(vr[i]), vr, 1);

    } else {
        /* Complex eigenvalue */

        /* The growth test of this path still uses the threshold
         * GROWTO = 1/(10*N*EPS3), formed as a reciprocal, which
         * overflows for a very small EPS3.  The pivot test below treats
         * pivots up to SMLNUM as zero.  SMLNUM is an absolute floor, so
         * this path cannot give a meaningful vector once the norm of H
         * is about SMLNUM or less, whatever the growth test does. */
        growto = TENTH / ((f32)n * eps3);

        if (noinit) {
            /* Set initial vector */
            for (i = 0; i < n; i++) {
                vr[i] = eps3;
                vi[i] = ZERO;
            }
        } else {
            /* Scale supplied initial vector */
            norm = slapy2(cblas_snrm2(n, vr, 1), cblas_snrm2(n, vi, 1));
            f32 denom = norm > nrmsml ? norm : nrmsml;
            rec = (eps3 * rootn) / denom;
            cblas_sscal(n, rec, vr, 1);
            cblas_sscal(n, rec, vi, 1);
        }

        if (rightv) {
            /* LU decomposition with partial pivoting of B, replacing zero
             * pivots by eps3.
             * The imaginary part of the (i,j)-th element of U is stored in B(j+1,i). */
            B[1 + 0 * ldb] = -wi;
            for (i = 1; i < n; i++) {
                B[i + 1 + 0 * ldb] = ZERO;
            }

            for (i = 0; i < n - 1; i++) {
                absbii = slapy2(B[i + i * ldb], B[i + 1 + i * ldb]);
                ei = H[i + 1 + i * ldh];
                if (absbii < fabsf(ei)) {
                    /* Interchange rows and eliminate */
                    xr = B[i + i * ldb] / ei;
                    xi = B[i + 1 + i * ldb] / ei;
                    B[i + i * ldb] = ei;
                    B[i + 1 + i * ldb] = ZERO;
                    for (j = i + 1; j < n; j++) {
                        temp = B[i + 1 + j * ldb];
                        B[i + 1 + j * ldb] = B[i + j * ldb] - xr * temp;
                        B[j + 1 + (i + 1) * ldb] = B[j + 1 + i * ldb] - xi * temp;
                        B[i + j * ldb] = temp;
                        B[j + 1 + i * ldb] = ZERO;
                    }
                    B[i + 2 + i * ldb] = -wi;
                    B[i + 1 + (i + 1) * ldb] -= xi * wi;
                    B[i + 2 + (i + 1) * ldb] += xr * wi;
                } else {
                    /* Eliminate without interchanging rows */
                    if (absbii == ZERO) {
                        B[i + i * ldb] = eps3;
                        B[i + 1 + i * ldb] = ZERO;
                        absbii = eps3;
                    }
                    ei = (ei / absbii) / absbii;
                    xr = B[i + i * ldb] * ei;
                    xi = -B[i + 1 + i * ldb] * ei;
                    for (j = i + 1; j < n; j++) {
                        B[i + 1 + j * ldb] = B[i + 1 + j * ldb] - xr * B[i + j * ldb] +
                                             xi * B[j + 1 + i * ldb];
                        B[j + 1 + (i + 1) * ldb] = -xr * B[j + 1 + i * ldb] - xi * B[i + j * ldb];
                    }
                    B[i + 2 + (i + 1) * ldb] -= wi;
                }

                /* Compute 1-norm of offdiagonal elements of i-th row */
                work[i] = cblas_sasum(n - i - 1, &B[i + (i + 1) * ldb], ldb) +
                          cblas_sasum(n - i - 1, &B[i + 2 + i * ldb], 1);
            }
            if (B[n - 1 + (n - 1) * ldb] == ZERO && B[n + (n - 1) * ldb] == ZERO) {
                B[n - 1 + (n - 1) * ldb] = eps3;
            }
            work[n - 1] = ZERO;

            i1 = n - 1;
            i2 = 0;
            i3 = -1;

        } else {
            /* UL decomposition with partial pivoting of conjg(B),
             * replacing zero pivots by eps3.
             * The imaginary part of the (i,j)-th element of U is stored in B(j+1,i). */
            B[n + (n - 1) * ldb] = wi;
            for (j = 0; j < n - 1; j++) {
                B[n + j * ldb] = ZERO;
            }

            for (j = n - 1; j >= 1; j--) {
                ej = H[j + (j - 1) * ldh];
                absbjj = slapy2(B[j + j * ldb], B[j + 1 + j * ldb]);
                if (absbjj < fabsf(ej)) {
                    /* Interchange columns and eliminate */
                    xr = B[j + j * ldb] / ej;
                    xi = B[j + 1 + j * ldb] / ej;
                    B[j + j * ldb] = ej;
                    B[j + 1 + j * ldb] = ZERO;
                    for (i = 0; i < j; i++) {
                        temp = B[i + (j - 1) * ldb];
                        B[i + (j - 1) * ldb] = B[i + j * ldb] - xr * temp;
                        B[j + i * ldb] = B[j + 1 + i * ldb] - xi * temp;
                        B[i + j * ldb] = temp;
                        B[j + 1 + i * ldb] = ZERO;
                    }
                    B[j + 1 + (j - 1) * ldb] = wi;
                    B[j - 1 + (j - 1) * ldb] += xi * wi;
                    B[j + (j - 1) * ldb] -= xr * wi;
                } else {
                    /* Eliminate without interchange */
                    if (absbjj == ZERO) {
                        B[j + j * ldb] = eps3;
                        B[j + 1 + j * ldb] = ZERO;
                        absbjj = eps3;
                    }
                    ej = (ej / absbjj) / absbjj;
                    xr = B[j + j * ldb] * ej;
                    xi = -B[j + 1 + j * ldb] * ej;
                    for (i = 0; i < j; i++) {
                        B[i + (j - 1) * ldb] = B[i + (j - 1) * ldb] - xr * B[i + j * ldb] +
                                               xi * B[j + 1 + i * ldb];
                        B[j + i * ldb] = -xr * B[j + 1 + i * ldb] - xi * B[i + j * ldb];
                    }
                    B[j + (j - 1) * ldb] += wi;
                }

                /* Compute 1-norm of offdiagonal elements of j-th column */
                work[j] = cblas_sasum(j, &B[j * ldb], 1) +
                          cblas_sasum(j, &B[j + 1], ldb);
            }
            if (B[0] == ZERO && B[1] == ZERO) {
                B[0] = eps3;
            }
            work[0] = ZERO;

            i1 = 0;
            i2 = n - 1;
            i3 = 1;
        }

        for (its = 0; its < n; its++) {
            v0norm = cblas_sasum(n, vr, 1) + cblas_sasum(n, vi, 1);
            scale = ONE;
            vmax = ONE;
            vcrit = bignum;

            /* Solve U*(xr,xi) = scale*(vr,vi) for a right eigenvector,
             *    or U**T*(xr,xi) = scale*(vr,vi) for a left eigenvector,
             * overwriting (xr,xi) on (vr,vi). */
            for (i = i1; (i3 > 0) ? (i <= i2) : (i >= i2); i += i3) {
                if (work[i] > vcrit) {
                    rec = ONE / vmax;
                    cblas_sscal(n, rec, vr, 1);
                    cblas_sscal(n, rec, vi, 1);
                    scale *= rec;
                    vmax = ONE;
                    vcrit = bignum;
                }

                xr = vr[i];
                xi = vi[i];
                if (rightv) {
                    for (j = i + 1; j < n; j++) {
                        xr = xr - B[i + j * ldb] * vr[j] + B[j + 1 + i * ldb] * vi[j];
                        xi = xi - B[i + j * ldb] * vi[j] - B[j + 1 + i * ldb] * vr[j];
                    }
                } else {
                    for (j = 0; j < i; j++) {
                        xr = xr - B[j + i * ldb] * vr[j] + B[i + 1 + j * ldb] * vi[j];
                        xi = xi - B[j + i * ldb] * vi[j] - B[i + 1 + j * ldb] * vr[j];
                    }
                }

                w = fabsf(B[i + i * ldb]) + fabsf(B[i + 1 + i * ldb]);
                if (w > smlnum) {
                    if (w < ONE) {
                        w1 = fabsf(xr) + fabsf(xi);
                        if (w1 > w * bignum) {
                            rec = ONE / w1;
                            cblas_sscal(n, rec, vr, 1);
                            cblas_sscal(n, rec, vi, 1);
                            xr = vr[i];
                            xi = vi[i];
                            scale *= rec;
                            vmax *= rec;
                        }
                    }

                    /* Divide by diagonal element of B */
                    sladiv(xr, xi, B[i + i * ldb], B[i + 1 + i * ldb], &vr[i], &vi[i]);
                    f32 absvr = fabsf(vr[i]) + fabsf(vi[i]);
                    if (absvr > vmax) {
                        vmax = absvr;
                    }
                    vcrit = bignum / vmax;
                } else {
                    for (j = 0; j < n; j++) {
                        vr[j] = ZERO;
                        vi[j] = ZERO;
                    }
                    vr[i] = ONE;
                    vi[i] = ONE;
                    scale = ZERO;
                    vmax = ONE;
                    vcrit = bignum;
                }
            }

            /* Test for sufficient growth in the norm of (vr,vi) */
            v1norm = cblas_sasum(n, vr, 1) + cblas_sasum(n, vi, 1);
            if (v1norm >= growto * scale * v0norm) {
                goto L280;
            }

            /* Choose a new orthogonal starting vector and try again */
            y = eps3 / (rootn + ONE);
            vr[0] = eps3;
            vi[0] = ZERO;
            for (i = 1; i < n; i++) {
                vr[i] = y;
                vi[i] = ZERO;
            }
            vr[n - its - 1] -= eps3 * rootn;
        }

        /* Failure to find eigenvector in n iterations */
        *info = 1;

    L280:
        /* Normalize eigenvector */
        v1norm = ZERO;
        for (i = 0; i < n; i++) {
            f32 mag = fabsf(vr[i]) + fabsf(vi[i]);
            v1norm = (v1norm > mag) ? v1norm : mag;
        }
        cblas_sscal(n, ONE / v1norm, vr, 1);
        cblas_sscal(n, ONE / v1norm, vi, 1);
    }
}
