/**
 * @file slasq5.c
 * @brief SLASQ5 computes one dqds transform in ping-pong form. Used by SBDSQR
 *        and SSTEGR.
 */

#include <math.h>
#include "semicolon_lapack_single.h"

/**
 * SLASQ5 computes one dqds transform in ping-pong form, one
 * version for IEEE machines another for non IEEE machines.
 *
 * @param[in]     i0     First index.
 * @param[in]     n0     Last index.
 * @param[in,out] Z      Array of dimension (`4*(n0+1)`).
 *                       `Z` holds the qd array. EMIN is stored in `Z[4*n0+3]` to avoid
 *                       an extra argument.
 * @param[in]     pp
 *                       - `pp=0`: for ping.
 *                       - `pp=1`: for pong.
 * @param[in,out] tau    This is the shift.
 * @param[in]     sigma  This is the accumulated shift up to this step.
 * @param[out]    dmin   Minimum value of d.
 * @param[out]    dmin1  Minimum value of d, excluding `d[n0]`.
 * @param[out]    dmin2  Minimum value of d, excluding `d[n0]` and `d[n0-1]`.
 * @param[out]    dn     `d[n0]`, the last value of d.
 * @param[out]    dnm1   `d[n0-1]`.
 * @param[out]    dnm2   `d[n0-2]`.
 * @param[in]     ieee   Flag for IEEE or non IEEE arithmetic.
 * @param[in]     eps    This is the value of epsilon used.
 */
void slasq5(const INT i0, const INT n0, f32* restrict Z,
            const INT pp, f32* tau, f32 sigma,
            f32* dmin, f32* dmin1, f32* dmin2,
            f32* dn, f32* dnm1, f32* dnm2,
            const INT ieee, const f32 eps)
{
    INT j4, j4p2;
    f32 d, emin, temp, dthresh;

    if ((n0 - i0 - 1) <= 0) {
        return;
    }

    dthresh = eps * (sigma + *tau);
    if (*tau < dthresh * 0.5f) {
        *tau = 0.0f;
    }

    if (*tau != 0.0f) {
        j4 = 4 * i0 + pp;
        emin = Z[j4 + 4];
        d = Z[j4] - *tau;
        *dmin = d;
        *dmin1 = -Z[j4];

        if (ieee) {
            /* Code for IEEE arithmetic. */
            if (pp == 0) {
                for (j4 = 4 * i0 + 3; j4 <= 4 * n0 - 9; j4 += 4) {
                    Z[j4 - 2] = d + Z[j4 - 1];
                    temp = Z[j4 + 1] / Z[j4 - 2];
                    d = d * temp - *tau;
                    *dmin = (*dmin < d) ? *dmin : d;
                    Z[j4] = Z[j4 - 1] * temp;
                    emin = (Z[j4] < emin) ? Z[j4] : emin;
                }
            } else {
                for (j4 = 4 * i0 + 3; j4 <= 4 * n0 - 9; j4 += 4) {
                    Z[j4 - 3] = d + Z[j4];
                    temp = Z[j4 + 2] / Z[j4 - 3];
                    d = d * temp - *tau;
                    *dmin = (*dmin < d) ? *dmin : d;
                    Z[j4 - 1] = Z[j4] * temp;
                    emin = (Z[j4 - 1] < emin) ? Z[j4 - 1] : emin;
                }
            }

            /* Unroll last two steps. */
            *dnm2 = d;
            *dmin2 = *dmin;
            j4 = 4 * n0 - pp - 5;
            j4p2 = j4 + 2 * pp - 1;
            Z[j4 - 2] = *dnm2 + Z[j4p2];
            Z[j4] = Z[j4p2 + 2] * (Z[j4p2] / Z[j4 - 2]);
            *dnm1 = Z[j4p2 + 2] * (*dnm2 / Z[j4 - 2]) - *tau;
            *dmin = (*dmin < *dnm1) ? *dmin : *dnm1;

            *dmin1 = *dmin;
            j4 = j4 + 4;
            j4p2 = j4 + 2 * pp - 1;
            Z[j4 - 2] = *dnm1 + Z[j4p2];
            Z[j4] = Z[j4p2 + 2] * (Z[j4p2] / Z[j4 - 2]);
            *dn = Z[j4p2 + 2] * (*dnm1 / Z[j4 - 2]) - *tau;
            *dmin = (*dmin < *dn) ? *dmin : *dn;

        } else {
            /* Code for non IEEE arithmetic. */
            if (pp == 0) {
                for (j4 = 4 * i0 + 3; j4 <= 4 * n0 - 9; j4 += 4) {
                    Z[j4 - 2] = d + Z[j4 - 1];
                    if (d < 0.0f) {
                        return;
                    } else {
                        Z[j4] = Z[j4 + 1] * (Z[j4 - 1] / Z[j4 - 2]);
                        d = Z[j4 + 1] * (d / Z[j4 - 2]) - *tau;
                    }
                    *dmin = (*dmin < d) ? *dmin : d;
                    emin = (emin < Z[j4]) ? emin : Z[j4];
                }
            } else {
                for (j4 = 4 * i0 + 3; j4 <= 4 * n0 - 9; j4 += 4) {
                    Z[j4 - 3] = d + Z[j4];
                    if (d < 0.0f) {
                        return;
                    } else {
                        Z[j4 - 1] = Z[j4 + 2] * (Z[j4] / Z[j4 - 3]);
                        d = Z[j4 + 2] * (d / Z[j4 - 3]) - *tau;
                    }
                    *dmin = (*dmin < d) ? *dmin : d;
                    emin = (emin < Z[j4 - 1]) ? emin : Z[j4 - 1];
                }
            }

            /* Unroll last two steps. */
            *dnm2 = d;
            *dmin2 = *dmin;
            j4 = 4 * n0 - pp - 5;
            j4p2 = j4 + 2 * pp - 1;
            Z[j4 - 2] = *dnm2 + Z[j4p2];
            if (*dnm2 < 0.0f) {
                return;
            } else {
                Z[j4] = Z[j4p2 + 2] * (Z[j4p2] / Z[j4 - 2]);
                *dnm1 = Z[j4p2 + 2] * (*dnm2 / Z[j4 - 2]) - *tau;
            }
            *dmin = (*dmin < *dnm1) ? *dmin : *dnm1;

            *dmin1 = *dmin;
            j4 = j4 + 4;
            j4p2 = j4 + 2 * pp - 1;
            Z[j4 - 2] = *dnm1 + Z[j4p2];
            if (*dnm1 < 0.0f) {
                return;
            } else {
                Z[j4] = Z[j4p2 + 2] * (Z[j4p2] / Z[j4 - 2]);
                *dn = Z[j4p2 + 2] * (*dnm1 / Z[j4 - 2]) - *tau;
            }
            *dmin = (*dmin < *dn) ? *dmin : *dn;
        }
    } else {
        /* This is the version that sets d's to zero if they are small enough */
        j4 = 4 * i0 + pp;
        emin = Z[j4 + 4];
        d = Z[j4] - *tau;
        *dmin = d;
        *dmin1 = -Z[j4];

        if (ieee) {
            /* Code for IEEE arithmetic. */
            if (pp == 0) {
                for (j4 = 4 * i0 + 3; j4 <= 4 * n0 - 9; j4 += 4) {
                    Z[j4 - 2] = d + Z[j4 - 1];
                    temp = Z[j4 + 1] / Z[j4 - 2];
                    d = d * temp - *tau;
                    if (d < dthresh) { d = 0.0f; }
                    *dmin = (*dmin < d) ? *dmin : d;
                    Z[j4] = Z[j4 - 1] * temp;
                    emin = (Z[j4] < emin) ? Z[j4] : emin;
                }
            } else {
                for (j4 = 4 * i0 + 3; j4 <= 4 * n0 - 9; j4 += 4) {
                    Z[j4 - 3] = d + Z[j4];
                    temp = Z[j4 + 2] / Z[j4 - 3];
                    d = d * temp - *tau;
                    if (d < dthresh) { d = 0.0f; }
                    *dmin = (*dmin < d) ? *dmin : d;
                    Z[j4 - 1] = Z[j4] * temp;
                    emin = (Z[j4 - 1] < emin) ? Z[j4 - 1] : emin;
                }
            }

            /* Unroll last two steps. */
            *dnm2 = d;
            *dmin2 = *dmin;
            j4 = 4 * n0 - pp - 5;
            j4p2 = j4 + 2 * pp - 1;
            Z[j4 - 2] = *dnm2 + Z[j4p2];
            Z[j4] = Z[j4p2 + 2] * (Z[j4p2] / Z[j4 - 2]);
            *dnm1 = Z[j4p2 + 2] * (*dnm2 / Z[j4 - 2]) - *tau;
            *dmin = (*dmin < *dnm1) ? *dmin : *dnm1;

            *dmin1 = *dmin;
            j4 = j4 + 4;
            j4p2 = j4 + 2 * pp - 1;
            Z[j4 - 2] = *dnm1 + Z[j4p2];
            Z[j4] = Z[j4p2 + 2] * (Z[j4p2] / Z[j4 - 2]);
            *dn = Z[j4p2 + 2] * (*dnm1 / Z[j4 - 2]) - *tau;
            *dmin = (*dmin < *dn) ? *dmin : *dn;

        } else {
            /* Code for non IEEE arithmetic. */
            if (pp == 0) {
                for (j4 = 4 * i0 + 3; j4 <= 4 * n0 - 9; j4 += 4) {
                    Z[j4 - 2] = d + Z[j4 - 1];
                    if (d < 0.0f) {
                        return;
                    } else {
                        Z[j4] = Z[j4 + 1] * (Z[j4 - 1] / Z[j4 - 2]);
                        d = Z[j4 + 1] * (d / Z[j4 - 2]) - *tau;
                    }
                    if (d < dthresh) { d = 0.0f; }
                    *dmin = (*dmin < d) ? *dmin : d;
                    emin = (emin < Z[j4]) ? emin : Z[j4];
                }
            } else {
                for (j4 = 4 * i0 + 3; j4 <= 4 * n0 - 9; j4 += 4) {
                    Z[j4 - 3] = d + Z[j4];
                    if (d < 0.0f) {
                        return;
                    } else {
                        Z[j4 - 1] = Z[j4 + 2] * (Z[j4] / Z[j4 - 3]);
                        d = Z[j4 + 2] * (d / Z[j4 - 3]) - *tau;
                    }
                    if (d < dthresh) { d = 0.0f; }
                    *dmin = (*dmin < d) ? *dmin : d;
                    emin = (emin < Z[j4 - 1]) ? emin : Z[j4 - 1];
                }
            }

            /* Unroll last two steps. */
            *dnm2 = d;
            *dmin2 = *dmin;
            j4 = 4 * n0 - pp - 5;
            j4p2 = j4 + 2 * pp - 1;
            Z[j4 - 2] = *dnm2 + Z[j4p2];
            if (*dnm2 < 0.0f) {
                return;
            } else {
                Z[j4] = Z[j4p2 + 2] * (Z[j4p2] / Z[j4 - 2]);
                *dnm1 = Z[j4p2 + 2] * (*dnm2 / Z[j4 - 2]) - *tau;
            }
            *dmin = (*dmin < *dnm1) ? *dmin : *dnm1;

            *dmin1 = *dmin;
            j4 = j4 + 4;
            j4p2 = j4 + 2 * pp - 1;
            Z[j4 - 2] = *dnm1 + Z[j4p2];
            if (*dnm1 < 0.0f) {
                return;
            } else {
                Z[j4] = Z[j4p2 + 2] * (Z[j4p2] / Z[j4 - 2]);
                *dn = Z[j4p2 + 2] * (*dnm1 / Z[j4 - 2]) - *tau;
            }
            *dmin = (*dmin < *dn) ? *dmin : *dn;
        }
    }

    Z[j4 + 2] = *dn;
    Z[4 * n0 - pp + 3] = emin;
}
