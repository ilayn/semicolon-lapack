/**
 * @file dlaln2.c
 * @brief DLALN2 solves a 1-by-1 or 2-by-2 linear system of equations of the
 *        specified form.
 */

#include "semicolon_lapack_double.h"
#include <math.h>
#include <float.h>

/**
 * DLALN2 solves a system of the form  `(ca A - w D ) X = s B`
 * or `(ca A**T - w D) X = s B`   with possible scaling ("s") and
 * perturbation of A.  (`A**T` means A-transpose.)
 *
 * A is an NA x NA real matrix, ca is a real scalar, D is an NA x NA
 * real diagonal matrix, w is a real or complex value, and X and B are
 * NA x 1 matrices -- real if w is real, complex if w is complex.  NA
 * may be 1 or 2.
 *
 * If w is complex, X and B are represented as NA x 2 matrices,
 * the first column of each being the real part and the second
 * being the imaginary part.
 *
 * "s" is a scaling factor (`<= 1`), computed by DLALN2, which is
 * so chosen that X can be computed without overflow.  X is further
 * scaled if necessary to assure that `norm(ca A - w D)*norm(X)` is less
 * than overflow.
 *
 * If both singular values of `(ca A - w D)` are less than SMIN,
 * `SMIN*identity` will be used instead of `(ca A - w D)`.  If only one
 * singular value is less than SMIN, one element of `(ca A - w D)` will be
 * perturbed enough to make the smallest singular value roughly SMIN.
 * If both singular values are at least SMIN, `(ca A - w D)` will not be
 * perturbed.  In any case, the perturbation will be at most some small
 * multiple of `max( SMIN, ulp*norm(ca A - w D) )`.  The singular values
 * are computed by infinity-norm approximations, and thus will only be
 * correct to a factor of 2 or so.
 *
 * Note: all input quantities are assumed to be smaller than overflow
 * by a reasonable factor.  (See BIGNUM.)
 *
 * @param[in]     ltrans
 *                       - `ltrans!=0`: A-transpose will be used.
 *                       - `ltrans=0`: A will be used (not transposed.)
 * @param[in]     na     The size of the matrix A.  It may (only) be 1 or 2.
 * @param[in]     nw     1 if "w" is real, 2 if "w" is complex.  It may only be 1
 *                       or 2.
 * @param[in]     smin   The desired lower bound on the singular values of A.  This
 *                       should be a safe distance away from underflow or overflow,
 *                       say, between (underflow/machine precision) and  (machine
 *                       precision * overflow ).  (See BIGNUM and ULP.)
 * @param[in]     ca     The coefficient c, which A is multiplied by.
 * @param[in]     A      Array of dimension `(lda,na)`.
 *                       The `na` x `na` matrix A.
 * @param[in]     lda    The leading dimension of `A`.  It must be at least `na`.
 * @param[in]     d1     The 1,1 element in the diagonal matrix D.
 * @param[in]     d2     The 2,2 element in the diagonal matrix D.  Not used if `na=1`.
 * @param[in]     B      Array of dimension `(ldb,nw)`.
 *                       The `na` x `nw` matrix B (right-hand side).  If `nw=2` ("w" is
 *                       complex), the first column contains the real part of B and the
 *                       second column contains the imaginary part.
 * @param[in]     ldb    The leading dimension of `B`.  It must be at least `na`.
 * @param[in]     wr     The real part of the scalar "w".
 * @param[in]     wi     The imaginary part of the scalar "w".  Not used if `nw=1`.
 * @param[out]    X      Array of dimension `(ldx,nw)`.
 *                       The `na` x `nw` matrix X (unknowns), as computed by DLALN2.
 *                       If `nw=2` ("w" is complex), on exit, the first column will
 *                       contain the real part of X and the second column will contain
 *                       the imaginary part.
 * @param[in]     ldx    The leading dimension of `X`.  It must be at least `na`.
 * @param[out]    scale  The scale factor that B must be multiplied by to insure
 *                       that overflow does not occur when computing X.  Thus,
 *                       `(ca A - w D) X`  will be `scale*B`, not B (ignoring
 *                       perturbations of A.)  It will be at most 1.
 * @param[out]    xnorm  The infinity-norm of X, when X is regarded as an `na` x `nw`
 *                       real matrix.
 * @param[out]    info   An error flag.  It will be set to zero if no error occurs,
 *                       a negative number if an argument is in error, or a positive
 *                       number if  `ca A - w D`  had to be perturbed.
 *                       The possible values are:
 *                       - `info=0`: No error occurred, and `(ca A - w D)` did not have
 *                         to be perturbed.
 *                       - `info=1`: `(ca A - w D)` had to be perturbed to make its
 *                         smallest (or only) singular value greater than SMIN.
 *                       .
 *                       NOTE: In the interests of speed, this routine does not
 *                       check the inputs for errors.
 */
void dlaln2(const INT ltrans, const INT na, const INT nw, const f64 smin,
            const f64 ca, const f64* A, const INT lda,
            const f64 d1, const f64 d2,
            const f64* B, const INT ldb,
            const f64 wr, const f64 wi,
            f64* X, const INT ldx,
            f64* scale, f64* xnorm, INT* info)
{
    INT icmax, j;
    f64 bbnd, bi1, bi2, bignum, bnorm, br1, br2, ci21;
    f64 ci22, cmax, cnorm, cr21, cr22, csi, csr, li21;
    f64 lr21, smini, smlnum, temp, u22abs, ui11, ui11r;
    f64 ui12, ui12s, ui22, ur11, ur11r, ur12, ur12s;
    f64 ur22, xi1, xi2, xr1, xr2;

    f64 cr[4], ci[4];

    static const INT zswap[4] = {0, 0, 1, 1};
    static const INT rswap[4] = {0, 1, 0, 1};
    static const INT ipivot[4][4] = {
        {0, 1, 2, 3},
        {1, 0, 3, 2},
        {2, 3, 0, 1},
        {3, 2, 1, 0}
    };

    /* Compute BIGNUM */
    smlnum = 2.0 * DBL_MIN;
    bignum = 1.0 / smlnum;
    smini = (smin > smlnum) ? smin : smlnum;

    /* Don't check for input errors */
    *info = 0;

    /* Standard Initializations */
    *scale = 1.0;

    if (na == 1) {
        /* 1 x 1 (i.e., scalar) system   C X = B */

        if (nw == 1) {
            /* Real 1x1 system.
             * C = ca A - w D */
            csr = ca * A[0] - wr * d1;
            cnorm = fabs(csr);

            /* If | C | < SMINI, use C = SMINI */
            if (cnorm < smini) {
                csr = smini;
                cnorm = smini;
                *info = 1;
            }

            /* Check scaling for  X = B / C */
            bnorm = fabs(B[0]);
            if (cnorm < 1.0 && bnorm > 1.0) {
                if (bnorm > bignum * cnorm) {
                    *scale = 1.0 / bnorm;
                }
            }

            /* Compute X */
            X[0] = (B[0] * (*scale)) / csr;
            *xnorm = fabs(X[0]);

        } else {
            /* Complex 1x1 system (w is complex)
             * C = ca A - w D */
            csr = ca * A[0] - wr * d1;
            csi = -wi * d1;
            cnorm = fabs(csr) + fabs(csi);

            /* If | C | < SMINI, use C = SMINI */
            if (cnorm < smini) {
                csr = smini;
                csi = 0.0;
                cnorm = smini;
                *info = 1;
            }

            /* Check scaling for  X = B / C */
            bnorm = fabs(B[0]) + fabs(B[ldb]);
            if (cnorm < 1.0 && bnorm > 1.0) {
                if (bnorm > bignum * cnorm) {
                    *scale = 1.0 / bnorm;
                }
            }

            /* Compute X */
            dladiv((*scale) * B[0], (*scale) * B[ldb], csr, csi, &X[0], &X[ldx]);
            *xnorm = fabs(X[0]) + fabs(X[ldx]);
        }

    } else {
        /* 2x2 System
         *
         * Compute the real part of  C = ca A - w D  (or  ca A**T - w D ) */
        cr[0] = ca * A[0] - wr * d1;
        cr[3] = ca * A[1 + lda] - wr * d2;
        if (ltrans) {
            cr[2] = ca * A[1];
            cr[1] = ca * A[lda];
        } else {
            cr[1] = ca * A[1];
            cr[2] = ca * A[lda];
        }

        if (nw == 1) {
            /* Real 2x2 system  (w is real)
             *
             * Find the largest element in C */
            cmax = 0.0;
            icmax = -1;

            for (j = 0; j < 4; j++) {
                if (fabs(cr[j]) > cmax) {
                    cmax = fabs(cr[j]);
                    icmax = j;
                }
            }

            /* If norm(C) < SMINI, use SMINI*identity. */
            if (cmax < smini) {
                bnorm = fabs(B[0]);
                temp = fabs(B[1]);
                bnorm = (bnorm > temp) ? bnorm : temp;

                if (smini < 1.0 && bnorm > 1.0) {
                    if (bnorm > bignum * smini) {
                        *scale = 1.0 / bnorm;
                    }
                }
                temp = (*scale) / smini;
                X[0] = temp * B[0];
                X[1] = temp * B[1];
                *xnorm = temp * bnorm;
                *info = 1;
                return;
            }

            /* Gaussian elimination with complete pivoting. */
            ur11 = cr[icmax];
            cr21 = cr[ipivot[icmax][1]];
            ur12 = cr[ipivot[icmax][2]];
            cr22 = cr[ipivot[icmax][3]];
            ur11r = 1.0 / ur11;
            lr21 = ur11r * cr21;
            ur22 = cr22 - ur12 * lr21;

            /* If smaller pivot < SMINI, use SMINI */
            if (fabs(ur22) < smini) {
                ur22 = smini;
                *info = 1;
            }

            if (rswap[icmax]) {
                br1 = B[1];
                br2 = B[0];
            } else {
                br1 = B[0];
                br2 = B[1];
            }
            br2 = br2 - lr21 * br1;

            bbnd = fabs(br1 * (ur22 * ur11r));
            temp = fabs(br2);
            bbnd = (bbnd > temp) ? bbnd : temp;

            if (bbnd > 1.0 && fabs(ur22) < 1.0) {
                if (bbnd >= bignum * fabs(ur22)) {
                    *scale = 1.0 / bbnd;
                }
            }

            xr2 = (br2 * (*scale)) / ur22;
            xr1 = ((*scale) * br1) * ur11r - xr2 * (ur11r * ur12);

            if (zswap[icmax]) {
                X[0] = xr2;
                X[1] = xr1;
            } else {
                X[0] = xr1;
                X[1] = xr2;
            }
            *xnorm = fabs(xr1);
            temp = fabs(xr2);
            *xnorm = (*xnorm > temp) ? *xnorm : temp;

            /* Further scaling if  norm(A) norm(X) > overflow */
            if (*xnorm > 1.0 && cmax > 1.0) {
                if (*xnorm > bignum / cmax) {
                    temp = cmax / bignum;
                    X[0] = temp * X[0];
                    X[1] = temp * X[1];
                    *xnorm = temp * (*xnorm);
                    *scale = temp * (*scale);
                }
            }

        } else {
            /* Complex 2x2 system  (w is complex)
             *
             * Find the largest element in C */
            ci[0] = -wi * d1;
            ci[1] = 0.0;
            ci[2] = 0.0;
            ci[3] = -wi * d2;

            cmax = 0.0;
            icmax = -1;

            for (j = 0; j < 4; j++) {
                if (fabs(cr[j]) + fabs(ci[j]) > cmax) {
                    cmax = fabs(cr[j]) + fabs(ci[j]);
                    icmax = j;
                }
            }

            /* If norm(C) < SMINI, use SMINI*identity. */
            if (cmax < smini) {
                bnorm = fabs(B[0]) + fabs(B[ldb]);
                temp = fabs(B[1]) + fabs(B[1 + ldb]);
                bnorm = (bnorm > temp) ? bnorm : temp;

                if (smini < 1.0 && bnorm > 1.0) {
                    if (bnorm > bignum * smini) {
                        *scale = 1.0 / bnorm;
                    }
                }
                temp = (*scale) / smini;
                X[0] = temp * B[0];
                X[1] = temp * B[1];
                X[ldx] = temp * B[ldb];
                X[1 + ldx] = temp * B[1 + ldb];
                *xnorm = temp * bnorm;
                *info = 1;
                return;
            }

            /* Gaussian elimination with complete pivoting. */
            ur11 = cr[icmax];
            ui11 = ci[icmax];
            cr21 = cr[ipivot[icmax][1]];
            ci21 = ci[ipivot[icmax][1]];
            ur12 = cr[ipivot[icmax][2]];
            ui12 = ci[ipivot[icmax][2]];
            cr22 = cr[ipivot[icmax][3]];
            ci22 = ci[ipivot[icmax][3]];

            if (icmax == 0 || icmax == 3) {
                /* Code when off-diagonals of pivoted C are real */
                if (fabs(ur11) > fabs(ui11)) {
                    temp = ui11 / ur11;
                    ur11r = 1.0 / (ur11 * (1.0 + temp * temp));
                    ui11r = -temp * ur11r;
                } else {
                    temp = ur11 / ui11;
                    ui11r = -1.0 / (ui11 * (1.0 + temp * temp));
                    ur11r = -temp * ui11r;
                }
                lr21 = cr21 * ur11r;
                li21 = cr21 * ui11r;
                ur12s = ur12 * ur11r;
                ui12s = ur12 * ui11r;
                ur22 = cr22 - ur12 * lr21;
                ui22 = ci22 - ur12 * li21;
            } else {
                /* Code when diagonals of pivoted C are real */
                ur11r = 1.0 / ur11;
                ui11r = 0.0;
                lr21 = cr21 * ur11r;
                li21 = ci21 * ur11r;
                ur12s = ur12 * ur11r;
                ui12s = ui12 * ur11r;
                ur22 = cr22 - ur12 * lr21 + ui12 * li21;
                ui22 = -ur12 * li21 - ui12 * lr21;
            }
            u22abs = fabs(ur22) + fabs(ui22);

            /* If smaller pivot < SMINI, use SMINI */
            if (u22abs < smini) {
                ur22 = smini;
                ui22 = 0.0;
                *info = 1;
            }

            if (rswap[icmax]) {
                br2 = B[0];
                br1 = B[1];
                bi2 = B[ldb];
                bi1 = B[1 + ldb];
            } else {
                br1 = B[0];
                br2 = B[1];
                bi1 = B[ldb];
                bi2 = B[1 + ldb];
            }
            br2 = br2 - lr21 * br1 + li21 * bi1;
            bi2 = bi2 - li21 * br1 - lr21 * bi1;

            bbnd = (fabs(br1) + fabs(bi1)) * (u22abs * (fabs(ur11r) + fabs(ui11r)));
            temp = fabs(br2) + fabs(bi2);
            bbnd = (bbnd > temp) ? bbnd : temp;

            if (bbnd > 1.0 && u22abs < 1.0) {
                if (bbnd >= bignum * u22abs) {
                    *scale = 1.0 / bbnd;
                    br1 = (*scale) * br1;
                    bi1 = (*scale) * bi1;
                    br2 = (*scale) * br2;
                    bi2 = (*scale) * bi2;
                }
            }

            dladiv(br2, bi2, ur22, ui22, &xr2, &xi2);
            xr1 = ur11r * br1 - ui11r * bi1 - ur12s * xr2 + ui12s * xi2;
            xi1 = ui11r * br1 + ur11r * bi1 - ui12s * xr2 - ur12s * xi2;

            if (zswap[icmax]) {
                X[0] = xr2;
                X[1] = xr1;
                X[ldx] = xi2;
                X[1 + ldx] = xi1;
            } else {
                X[0] = xr1;
                X[1] = xr2;
                X[ldx] = xi1;
                X[1 + ldx] = xi2;
            }
            *xnorm = fabs(xr1) + fabs(xi1);
            temp = fabs(xr2) + fabs(xi2);
            *xnorm = (*xnorm > temp) ? *xnorm : temp;

            /* Further scaling if  norm(A) norm(X) > overflow */
            if (*xnorm > 1.0 && cmax > 1.0) {
                if (*xnorm > bignum / cmax) {
                    temp = cmax / bignum;
                    X[0] = temp * X[0];
                    X[1] = temp * X[1];
                    X[ldx] = temp * X[ldx];
                    X[1 + ldx] = temp * X[1 + ldx];
                    *xnorm = temp * (*xnorm);
                    *scale = temp * (*scale);
                }
            }
        }
    }
}
