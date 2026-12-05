/**
 * @file slar1v.c
 * @brief SLAR1V computes the (scaled) r-th column of the inverse of the
 *        submatrix in rows b1 through bn of the tridiagonal matrix
 *        L D L^T - lambda I.
 */

#include <math.h>
#include "semicolon_lapack_single.h"

/**
 * SLAR1V computes the (scaled) r-th column of the inverse of
 * the submatrix in rows `b1` through `bn` of the tridiagonal matrix
 * L D L**T - sigma I. When sigma is close to an eigenvalue, the
 * computed vector is an accurate eigenvector. Usually, r corresponds
 * to the index where the eigenvector is largest in magnitude.
 * The following steps accomplish this computation:
 * (a) Stationary qd transform,  L D L**T - sigma I = L(+) D(+) L(+)**T,
 * (b) Progressive qd transform, L D L**T - sigma I = U(-) D(-) U(-)**T,
 * (c) Computation of the diagonal elements of the inverse of
 *     L D L**T - sigma I by combining the above transforms, and choosing
 *     r as the index where the diagonal of the inverse is (one of the)
 *     largest in magnitude.
 * (d) Computation of the (scaled) r-th column of the inverse using the
 *     twisted factorization obtained by combining the top part of the
 *     stationary and the bottom part of the progressive transform.
 *
 * @param[in]     n       The order of the matrix L D L**T.
 * @param[in]     b1      First index of the submatrix of L D L**T.
 * @param[in]     bn      Last index of the submatrix of L D L**T.
 * @param[in]     lambda  The shift. In order to compute an accurate eigenvector,
 *                        `lambda` should be a good approximation to an eigenvalue
 *                        of L D L**T.
 * @param[in]     D       Array of dimension `n`.
 *                        The `n` diagonal elements of the diagonal matrix D.
 * @param[in]     L       Array of dimension `n-1`.
 *                        The (`n-1`) subdiagonal elements of the unit bidiagonal matrix
 *                        L, in elements 0 to `n-2`.
 * @param[in]     LD      Array of dimension `n-1`.
 *                        The `n-1` elements `L(i)*D(i)`.
 * @param[in]     LLD     Array of dimension `n-1`.
 *                        The `n-1` elements `L(i)*L(i)*D(i)`.
 * @param[in]     pivmin  The minimum pivot in the Sturm sequence.
 * @param[in]     gaptol  Tolerance that indicates when eigenvector entries are negligible
 *                        w.r.t. their contribution to the residual.
 * @param[in,out] Z       Array of dimension `n`.
 *                        On input, all entries of `Z` must be set to 0.
 *                        On output, `Z` contains the (scaled) r-th column of the
 *                        inverse. The scaling is such that `Z[r]` equals 1.
 * @param[in]     wantnc  Specifies whether `negcnt` has to be computed.
 * @param[out]    negcnt  If `wantnc` is nonzero then `negcnt` = the number of pivots < `pivmin`
 *                        in the matrix factorization L D L**T, and `negcnt=-1` otherwise.
 * @param[out]    ztz     The square of the 2-norm of `Z`.
 * @param[out]    mingma  The reciprocal of the largest (in magnitude) diagonal
 *                        element of the inverse of L D L**T - sigma I.
 * @param[in,out] r       The twist index for the twisted factorization used to
 *                        compute `Z`.
 *                        On input, `-1<=r<=n-1`. If `r` is input as -1, `r` is set to
 *                        the index where (L D L**T - sigma I)^{-1} is largest
 *                        in magnitude. If `0<=r<=n-1`, `r` is unchanged.
 *                        On output, `r` contains the twist index used to compute `Z`.
 *                        Ideally, `r` designates the position of the maximum entry in the
 *                        eigenvector.
 * @param[out]    isuppz  Array of dimension 2.
 *                        The support of the vector in `Z`, i.e., the vector `Z` is
 *                        nonzero only in elements `isuppz[0]` through `isuppz[1]`.
 * @param[out]    nrminv  `nrminv = 1/sqrt(ztz)`
 * @param[out]    resid   The residual of the FP vector.
 *                        `resid = abs(mingma)/sqrt(ztz)`
 * @param[out]    rqcorr  The Rayleigh Quotient correction to `lambda`.
 *                        `rqcorr = mingma*tmp`
 * @param[out]    work    Array of dimension `4*n`.
 */
void slar1v(const INT n, const INT b1, const INT bn, const f32 lambda,
            const f32* restrict D, const f32* restrict L,
            const f32* restrict LD, const f32* restrict LLD,
            const f32 pivmin, const f32 gaptol,
            f32* restrict Z, const INT wantnc, INT* negcnt,
            f32* ztz, f32* mingma, INT* r,
            INT* restrict isuppz, f32* nrminv, f32* resid,
            f32* rqcorr, f32* restrict work)
{
    INT i, r1, r2, neg1, neg2;
    INT sawnan1, sawnan2;
    f32 dplus, dminus, s, tmp, eps;

    /* Storage for LPLUS */
    const INT indlpl = 0;
    /* Storage for UMINUS */
    const INT indumn = n;
    const INT inds   = 2 * n;
    const INT indp   = 3 * n;

    eps = slamch("Precision");

    if (*r < 0) {
        r1 = b1;
        r2 = bn;
    } else {
        r1 = *r;
        r2 = *r;
    }

    if (b1 == 0) {
        work[inds + b1] = 0.0f;
    } else {
        work[inds + b1] = LLD[b1 - 1];
    }

    /*
     * Compute the stationary transform (using the differential form)
     * until the index r2.
     */
    neg1 = 0;
    s = work[inds + b1] - lambda;

    for (i = b1; i < r1; i++) {
        dplus = D[i] + s;
        work[indlpl + i] = LD[i] / dplus;
        if (dplus < 0.0f) {
            neg1 = neg1 + 1;
        }
        work[inds + i + 1] = s * work[indlpl + i] * L[i];
        s = work[inds + i + 1] - lambda;
    }
    sawnan1 = sisnan(s);

    if (!sawnan1) {
        for (i = r1; i < r2; i++) {
            dplus = D[i] + s;
            work[indlpl + i] = LD[i] / dplus;
            work[inds + i + 1] = s * work[indlpl + i] * L[i];
            s = work[inds + i + 1] - lambda;
        }
        sawnan1 = sisnan(s);
    }

    if (sawnan1) {
        /* Runs a slower version of the above loop if a NaN is detected */
        neg1 = 0;
        s = work[inds + b1] - lambda;

        for (i = b1; i < r1; i++) {
            dplus = D[i] + s;
            if (fabsf(dplus) < pivmin) {
                dplus = -pivmin;
            }
            work[indlpl + i] = LD[i] / dplus;
            if (dplus < 0.0f) {
                neg1 = neg1 + 1;
            }
            work[inds + i + 1] = s * work[indlpl + i] * L[i];
            if (work[indlpl + i] == 0.0f) {
                work[inds + i + 1] = LLD[i];
            }
            s = work[inds + i + 1] - lambda;
        }

        for (i = r1; i < r2; i++) {
            dplus = D[i] + s;
            if (fabsf(dplus) < pivmin) {
                dplus = -pivmin;
            }
            work[indlpl + i] = LD[i] / dplus;
            work[inds + i + 1] = s * work[indlpl + i] * L[i];
            if (work[indlpl + i] == 0.0f) {
                work[inds + i + 1] = LLD[i];
            }
            s = work[inds + i + 1] - lambda;
        }
    }

    /*
     * Compute the progressive transform (using the differential form)
     * until the index r1.
     */
    neg2 = 0;
    work[indp + bn] = D[bn] - lambda;

    for (i = bn - 1; i >= r1; i--) {
        dminus = LLD[i] + work[indp + i + 1];
        tmp = D[i] / dminus;
        if (dminus < 0.0f) {
            neg2 = neg2 + 1;
        }
        work[indumn + i] = L[i] * tmp;
        work[indp + i] = work[indp + i + 1] * tmp - lambda;
    }
    tmp = work[indp + r1];
    sawnan2 = sisnan(tmp);

    if (sawnan2) {
        /* Runs a slower version of the above loop if a NaN is detected */
        neg2 = 0;
        work[indp + bn] = D[bn] - lambda;

        for (i = bn - 1; i >= r1; i--) {
            dminus = LLD[i] + work[indp + i + 1];
            if (fabsf(dminus) < pivmin) {
                dminus = -pivmin;
            }
            tmp = D[i] / dminus;
            if (dminus < 0.0f) {
                neg2 = neg2 + 1;
            }
            work[indumn + i] = L[i] * tmp;
            work[indp + i] = work[indp + i + 1] * tmp - lambda;
            if (tmp == 0.0f) {
                work[indp + i] = D[i] - lambda;
            }
        }
    }


    /*
     * Find the index (from r1 to r2) of the largest (in magnitude)
     * diagonal element of the inverse.
     */
    *mingma = work[inds + r1] + work[indp + r1];
    if (*mingma < 0.0f) {
        neg1 = neg1 + 1;
    }
    if (wantnc) {
        *negcnt = neg1 + neg2;
    } else {
        *negcnt = -1;
    }
    if (fabsf(*mingma) == 0.0f) {
        *mingma = eps * work[inds + r1];
    }
    *r = r1;

    for (i = r1; i < r2; i++) {
        tmp = work[inds + i + 1] + work[indp + i + 1];
        if (tmp == 0.0f) {
            tmp = eps * work[inds + i + 1];
        }
        if (fabsf(tmp) <= fabsf(*mingma)) {
            *mingma = tmp;
            *r = i + 1;
        }
    }

    /*
     * Compute the FP vector: solve N^T v = e_r
     */
    isuppz[0] = b1;
    isuppz[1] = bn;
    Z[*r] = 1.0f;
    *ztz = 1.0f;

    /*
     * Compute the FP vector upwards from r
     */
    if (!sawnan1 && !sawnan2) {
        for (i = *r - 1; i >= b1; i--) {
            Z[i] = -(work[indlpl + i] * Z[i + 1]);
            if ((fabsf(Z[i]) + fabsf(Z[i + 1])) * fabsf(LD[i]) < gaptol) {
                Z[i] = 0.0f;
                isuppz[0] = i + 1;
                break;
            }
            *ztz = *ztz + Z[i] * Z[i];
        }
    } else {
        /* Run slower loop if NaN occurred. */
        for (i = *r - 1; i >= b1; i--) {
            if (Z[i + 1] == 0.0f) {
                Z[i] = -(LD[i + 1] / LD[i]) * Z[i + 2];
            } else {
                Z[i] = -(work[indlpl + i] * Z[i + 1]);
            }
            if ((fabsf(Z[i]) + fabsf(Z[i + 1])) * fabsf(LD[i]) < gaptol) {
                Z[i] = 0.0f;
                isuppz[0] = i + 1;
                break;
            }
            *ztz = *ztz + Z[i] * Z[i];
        }
    }

    /*
     * Compute the FP vector downwards from r in blocks of size BLKSIZ
     */
    if (!sawnan1 && !sawnan2) {
        for (i = *r; i < bn; i++) {
            Z[i + 1] = -(work[indumn + i] * Z[i]);
            if ((fabsf(Z[i]) + fabsf(Z[i + 1])) * fabsf(LD[i]) < gaptol) {
                Z[i + 1] = 0.0f;
                isuppz[1] = i;
                break;
            }
            *ztz = *ztz + Z[i + 1] * Z[i + 1];
        }
    } else {
        /* Run slower loop if NaN occurred. */
        for (i = *r; i < bn; i++) {
            if (Z[i] == 0.0f) {
                Z[i + 1] = -(LD[i - 1] / LD[i]) * Z[i - 1];
            } else {
                Z[i + 1] = -(work[indumn + i] * Z[i]);
            }
            if ((fabsf(Z[i]) + fabsf(Z[i + 1])) * fabsf(LD[i]) < gaptol) {
                Z[i + 1] = 0.0f;
                isuppz[1] = i;
                break;
            }
            *ztz = *ztz + Z[i + 1] * Z[i + 1];
        }
    }

    /*
     * Compute quantities for convergence test
     */
    tmp = 1.0f / *ztz;
    *nrminv = sqrtf(tmp);
    *resid = fabsf(*mingma) * (*nrminv);
    *rqcorr = (*mingma) * tmp;

}
