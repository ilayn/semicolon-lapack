/**
 * @file slasy2.c
 * @brief SLASY2 solves the Sylvester matrix equation where the matrices are
 *        of order 1 or 2.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

static const INT locu12[4] = {2, 3, 0, 1};
static const INT locl21[4] = {1, 0, 3, 2};
static const INT locu22[4] = {3, 2, 1, 0};
static const INT xswpiv[4] = {0, 0, 1, 1};
static const INT bswpiv[4] = {0, 1, 0, 1};

/**
 * SLASY2 solves for the `n1` by `n2` matrix X, `1 <= n1,n2 <= 2`, in
 * @rst
 * .. code-block:: text
 *
 *     op(TL)*X + ISGN*X*op(TR) = SCALE*B,
 * @endrst
 * where TL is `n1` by `n1`, TR is `n2` by `n2`, B is `n1` by `n2`, and `isgn` = 1 or
 * -1.  `op(T) = T` or `T**T`, where `T**T` denotes the transpose of T.
 *
 * @param[in]     ltranl On entry, `ltranl` specifies the op(TL):
 *                       - `ltranl=0`: `op(TL) = TL`,
 *                       - `ltranl!=0`: `op(TL) = TL**T`.
 * @param[in]     ltranr On entry, `ltranr` specifies the op(TR):
 *                       - `ltranr=0`: `op(TR) = TR`,
 *                       - `ltranr!=0`: `op(TR) = TR**T`.
 * @param[in]     isgn   On entry, `isgn` specifies the sign of the equation
 *                       as described before. `isgn` may only be 1 or -1.
 * @param[in]     n1     On entry, `n1` specifies the order of matrix TL.
 *                       `n1` may only be 0, 1 or 2.
 * @param[in]     n2     On entry, `n2` specifies the order of matrix TR.
 *                       `n2` may only be 0, 1 or 2.
 * @param[in]     TL     Array of dimension `(ldtl,2)`.
 *                       On entry, `TL` contains an `n1` by `n1` matrix.
 * @param[in]     ldtl   The leading dimension of the matrix `TL`. `ldtl>=max(1,n1)`.
 * @param[in]     TR     Array of dimension `(ldtr,2)`.
 *                       On entry, `TR` contains an `n2` by `n2` matrix.
 * @param[in]     ldtr   The leading dimension of the matrix `TR`. `ldtr>=max(1,n2)`.
 * @param[in]     B      Array of dimension `(ldb,2)`.
 *                       On entry, the `n1` by `n2` matrix `B` contains the right-hand
 *                       side of the equation.
 * @param[in]     ldb    The leading dimension of the matrix `B`. `ldb>=max(1,n1)`.
 * @param[out]    scale  On exit, `scale` contains the scale factor. `scale` is chosen
 *                       less than or equal to 1 to prevent the solution overflowing.
 * @param[out]    X      Array of dimension `(ldx,2)`.
 *                       On exit, `X` contains the `n1` by `n2` solution.
 * @param[in]     ldx    The leading dimension of the matrix `X`. `ldx>=max(1,n1)`.
 * @param[out]    xnorm  On exit, `xnorm` is the infinity-norm of the solution.
 * @param[out]    info   On exit, `info` is set to
 *                       - `0`: successful exit.
 *                       - `1`: TL and TR have too close eigenvalues, so TL or
 *                         TR is perturbed to get a nonsingular equation.
 *                       .
 *                       NOTE: In the interests of speed, this routine does not
 *                       check the inputs for errors.
 */
void slasy2(const INT ltranl, const INT ltranr, const INT isgn,
            const INT n1, const INT n2,
            const f32* TL, const INT ldtl,
            const f32* TR, const INT ldtr,
            const f32* B, const INT ldb,
            f32* scale, f32* X, const INT ldx,
            f32* xnorm, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 TWO = 2.0f;
    const f32 HALF = 0.5f;
    const f32 EIGHT = 8.0f;

    INT i, ip, ipiv, ipsv, j, jp, jpsv, k;
    f32 bet, eps, gam, l21, sgn, smin, smlnum, tau1;
    f32 temp, u11, u12, u22, xmax;
    f32 btmp[4], t16[16], tmp[4], x2[2];
    INT jpiv[4];

    *info = 0;

    /* Quick return if possible */
    if (n1 == 0 || n2 == 0)
        return;

    /* Set constants to control overflow */
    eps = slamch("P");
    smlnum = slamch("S") / eps;
    sgn = (f32)isgn;

    k = n1 + n1 + n2 - 2;

    if (k == 1) {
        /* 1 by 1: TL11*X + SGN*X*TR11 = B11 */
        tau1 = TL[0] + sgn * TR[0];
        bet = fabsf(tau1);
        if (bet <= smlnum) {
            tau1 = smlnum;
            bet = smlnum;
            *info = 1;
        }

        *scale = ONE;
        gam = fabsf(B[0]);
        if (smlnum * gam > bet)
            *scale = ONE / gam;

        X[0] = (B[0] * (*scale)) / tau1;
        *xnorm = fabsf(X[0]);
        return;
    }

    if (k == 2) {
        /* 1 by 2:
           TL11*[X11 X12] + ISGN*[X11 X12]*op[TR11 TR12] = [B11 B12]
                                            [TR21 TR22]              */
        smin = fabsf(TL[0]);
        temp = fabsf(TR[0]);
        smin = (smin > temp) ? smin : temp;
        temp = fabsf(TR[ldtr]);
        smin = (smin > temp) ? smin : temp;
        temp = fabsf(TR[1]);
        smin = (smin > temp) ? smin : temp;
        temp = fabsf(TR[1 + ldtr]);
        smin = (smin > temp) ? smin : temp;
        smin = eps * smin;
        smin = (smin > smlnum) ? smin : smlnum;

        tmp[0] = TL[0] + sgn * TR[0];
        tmp[3] = TL[0] + sgn * TR[1 + ldtr];
        if (ltranr) {
            tmp[1] = sgn * TR[1];
            tmp[2] = sgn * TR[ldtr];
        } else {
            tmp[1] = sgn * TR[ldtr];
            tmp[2] = sgn * TR[1];
        }
        btmp[0] = B[0];
        btmp[1] = B[ldb];
    } else if (k == 3) {
        /* 2 by 1:
           op[TL11 TL12]*[X11] + ISGN*[X11]*TR11 = [B11]
             [TL21 TL22] [X21]        [X21]        [B21] */
        smin = fabsf(TR[0]);
        temp = fabsf(TL[0]);
        smin = (smin > temp) ? smin : temp;
        temp = fabsf(TL[ldtl]);
        smin = (smin > temp) ? smin : temp;
        temp = fabsf(TL[1]);
        smin = (smin > temp) ? smin : temp;
        temp = fabsf(TL[1 + ldtl]);
        smin = (smin > temp) ? smin : temp;
        smin = eps * smin;
        smin = (smin > smlnum) ? smin : smlnum;

        tmp[0] = TL[0] + sgn * TR[0];
        tmp[3] = TL[1 + ldtl] + sgn * TR[0];
        if (ltranl) {
            tmp[1] = TL[ldtl];
            tmp[2] = TL[1];
        } else {
            tmp[1] = TL[1];
            tmp[2] = TL[ldtl];
        }
        btmp[0] = B[0];
        btmp[1] = B[1];
    }

    if (k == 2 || k == 3) {
        /* Solve 2 by 2 system using complete pivoting.
           Set pivots less than SMIN to SMIN. */
        ipiv = cblas_isamax(4, tmp, 1);
        u11 = tmp[ipiv];
        if (fabsf(u11) <= smin) {
            *info = 1;
            u11 = smin;
        }
        u12 = tmp[locu12[ipiv]];
        l21 = tmp[locl21[ipiv]] / u11;
        u22 = tmp[locu22[ipiv]] - u12 * l21;
        if (fabsf(u22) <= smin) {
            *info = 1;
            u22 = smin;
        }
        if (bswpiv[ipiv]) {
            temp = btmp[1];
            btmp[1] = btmp[0] - l21 * temp;
            btmp[0] = temp;
        } else {
            btmp[1] = btmp[1] - l21 * btmp[0];
        }
        *scale = ONE;
        if ((TWO * smlnum) * fabsf(btmp[1]) > fabsf(u22) ||
            (TWO * smlnum) * fabsf(btmp[0]) > fabsf(u11)) {
            *scale = HALF / (fabsf(btmp[0]) > fabsf(btmp[1]) ? fabsf(btmp[0]) : fabsf(btmp[1]));
            btmp[0] = btmp[0] * (*scale);
            btmp[1] = btmp[1] * (*scale);
        }
        x2[1] = btmp[1] / u22;
        x2[0] = btmp[0] / u11 - (u12 / u11) * x2[1];
        if (xswpiv[ipiv]) {
            temp = x2[1];
            x2[1] = x2[0];
            x2[0] = temp;
        }
        X[0] = x2[0];
        if (n1 == 1) {
            X[ldx] = x2[1];
            *xnorm = fabsf(X[0]) + fabsf(X[ldx]);
        } else {
            X[1] = x2[1];
            *xnorm = fabsf(X[0]) > fabsf(X[1]) ? fabsf(X[0]) : fabsf(X[1]);
        }
        return;
    }

    /* 2 by 2:
       op[TL11 TL12]*[X11 X12] +ISGN* [X11 X12]*op[TR11 TR12] = [B11 B12]
         [TL21 TL22] [X21 X22]        [X21 X22]   [TR21 TR22]   [B21 B22]

       Solve equivalent 4 by 4 system using complete pivoting.
       Set pivots less than SMIN to SMIN. */

    smin = fabsf(TR[0]);
    temp = fabsf(TR[ldtr]);
    smin = (smin > temp) ? smin : temp;
    temp = fabsf(TR[1]);
    smin = (smin > temp) ? smin : temp;
    temp = fabsf(TR[1 + ldtr]);
    smin = (smin > temp) ? smin : temp;
    temp = fabsf(TL[0]);
    smin = (smin > temp) ? smin : temp;
    temp = fabsf(TL[ldtl]);
    smin = (smin > temp) ? smin : temp;
    temp = fabsf(TL[1]);
    smin = (smin > temp) ? smin : temp;
    temp = fabsf(TL[1 + ldtl]);
    smin = (smin > temp) ? smin : temp;
    smin = eps * smin;
    smin = (smin > smlnum) ? smin : smlnum;

    for (i = 0; i < 16; i++)
        t16[i] = ZERO;

    t16[0 + 4*0] = TL[0] + sgn * TR[0];
    t16[1 + 4*1] = TL[1 + ldtl] + sgn * TR[0];
    t16[2 + 4*2] = TL[0] + sgn * TR[1 + ldtr];
    t16[3 + 4*3] = TL[1 + ldtl] + sgn * TR[1 + ldtr];

    if (ltranl) {
        t16[0 + 4*1] = TL[1];
        t16[1 + 4*0] = TL[ldtl];
        t16[2 + 4*3] = TL[1];
        t16[3 + 4*2] = TL[ldtl];
    } else {
        t16[0 + 4*1] = TL[ldtl];
        t16[1 + 4*0] = TL[1];
        t16[2 + 4*3] = TL[ldtl];
        t16[3 + 4*2] = TL[1];
    }
    if (ltranr) {
        t16[0 + 4*2] = sgn * TR[ldtr];
        t16[1 + 4*3] = sgn * TR[ldtr];
        t16[2 + 4*0] = sgn * TR[1];
        t16[3 + 4*1] = sgn * TR[1];
    } else {
        t16[0 + 4*2] = sgn * TR[1];
        t16[1 + 4*3] = sgn * TR[1];
        t16[2 + 4*0] = sgn * TR[ldtr];
        t16[3 + 4*1] = sgn * TR[ldtr];
    }

    btmp[0] = B[0];
    btmp[1] = B[1];
    btmp[2] = B[ldb];
    btmp[3] = B[1 + ldb];

    /* Perform elimination */
    ipsv = 0;
    jpsv = 0;
    for (i = 0; i < 3; i++) {
        xmax = ZERO;
        for (ip = i; ip < 4; ip++) {
            for (jp = i; jp < 4; jp++) {
                if (fabsf(t16[ip + 4*jp]) >= xmax) {
                    xmax = fabsf(t16[ip + 4*jp]);
                    ipsv = ip;
                    jpsv = jp;
                }
            }
        }
        if (ipsv != i) {
            cblas_sswap(4, &t16[ipsv], 4, &t16[i], 4);
            temp = btmp[i];
            btmp[i] = btmp[ipsv];
            btmp[ipsv] = temp;
        }
        if (jpsv != i) {
            cblas_sswap(4, &t16[4*jpsv], 1, &t16[4*i], 1);
        }
        jpiv[i] = jpsv;
        if (fabsf(t16[i + 4*i]) < smin) {
            *info = 1;
            t16[i + 4*i] = smin;
        }
        for (j = i + 1; j < 4; j++) {
            t16[j + 4*i] = t16[j + 4*i] / t16[i + 4*i];
            btmp[j] = btmp[j] - t16[j + 4*i] * btmp[i];
            for (k = i + 1; k < 4; k++) {
                t16[j + 4*k] = t16[j + 4*k] - t16[j + 4*i] * t16[i + 4*k];
            }
        }
    }
    if (fabsf(t16[3 + 4*3]) < smin) {
        *info = 1;
        t16[3 + 4*3] = smin;
    }

    *scale = ONE;
    if ((EIGHT * smlnum) * fabsf(btmp[0]) > fabsf(t16[0 + 4*0]) ||
        (EIGHT * smlnum) * fabsf(btmp[1]) > fabsf(t16[1 + 4*1]) ||
        (EIGHT * smlnum) * fabsf(btmp[2]) > fabsf(t16[2 + 4*2]) ||
        (EIGHT * smlnum) * fabsf(btmp[3]) > fabsf(t16[3 + 4*3])) {
        xmax = fabsf(btmp[0]);
        xmax = (xmax > fabsf(btmp[1])) ? xmax : fabsf(btmp[1]);
        xmax = (xmax > fabsf(btmp[2])) ? xmax : fabsf(btmp[2]);
        xmax = (xmax > fabsf(btmp[3])) ? xmax : fabsf(btmp[3]);
        *scale = (ONE / EIGHT) / xmax;
        btmp[0] = btmp[0] * (*scale);
        btmp[1] = btmp[1] * (*scale);
        btmp[2] = btmp[2] * (*scale);
        btmp[3] = btmp[3] * (*scale);
    }

    for (i = 0; i < 4; i++) {
        k = 3 - i;
        temp = ONE / t16[k + 4*k];
        tmp[k] = btmp[k] * temp;
        for (j = k + 1; j < 4; j++) {
            tmp[k] = tmp[k] - (temp * t16[k + 4*j]) * tmp[j];
        }
    }

    for (i = 0; i < 3; i++) {
        if (jpiv[2 - i] != 2 - i) {
            temp = tmp[2 - i];
            tmp[2 - i] = tmp[jpiv[2 - i]];
            tmp[jpiv[2 - i]] = temp;
        }
    }

    X[0] = tmp[0];
    X[1] = tmp[1];
    X[ldx] = tmp[2];
    X[1 + ldx] = tmp[3];
    *xnorm = fabsf(tmp[0]) + fabsf(tmp[2]);
    temp = fabsf(tmp[1]) + fabsf(tmp[3]);
    *xnorm = (*xnorm > temp) ? *xnorm : temp;
}
