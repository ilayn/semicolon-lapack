/**
 * @file slag2.c
 * @brief SLAG2 computes the eigenvalues of a 2-by-2 generalized eigenvalue problem.
 */

#include <math.h>
#include "semicolon_lapack_single.h"

/**
 * SLAG2 computes the eigenvalues of a 2 x 2 generalized eigenvalue
 * problem  A - w B, with scaling as necessary to avoid over-/underflow.
 *
 * The scaling factor "s" results in a modified eigenvalue equation
 * @rst
 * .. code-block:: text
 *
 *     s A - w B
 * @endrst
 * where  s  is a non-negative scaling factor chosen so that  w,  w B,
 * and  s A  do not overflow and, if possible, do not underflow, either.
 *
 * @param[in]     A       Array of dimension (`lda`, 2).
 *                        On entry, the 2 x 2 matrix A. It is assumed that its 1-norm
 *                        is less than 1/`safmin`. Entries less than
 *                        `sqrt(safmin)*norm(A)` are subject to being treated as zero.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=2`.
 * @param[in]     B       Array of dimension (`ldb`, 2).
 *                        On entry, the 2 x 2 upper triangular matrix B. It is
 *                        assumed that the one-norm of B is less than 1/`safmin`. The
 *                        diagonals should be at least `sqrt(safmin)` times the largest
 *                        element of B (in absolute value); if a diagonal is smaller
 *                        than that, then +/- `sqrt(safmin)` will be used instead of
 *                        that diagonal.
 * @param[in]     ldb     The leading dimension of the array `B`. `ldb>=2`.
 * @param[in]     safmin  The smallest positive number s.t. 1/`safmin` does not
 *                        overflow. (This should always be `SLAMCH('S')` -- it is an
 *                        argument in order to avoid having to call SLAMCH frequently.)
 * @param[out]    scale1  A scaling factor used to avoid over-/underflow in the
 *                        eigenvalue equation which defines the first eigenvalue. If
 *                        the eigenvalues are complex, then the eigenvalues are
 *                        ( `wr1` +/- `wi` i ) / `scale1` (which may lie outside the
 *                        exponent range of the machine), `scale1=scale2`, and `scale1`
 *                        will always be positive. If the eigenvalues are real, then
 *                        the first (real) eigenvalue is `wr1 / scale1`, but this may
 *                        overflow or underflow, and in fact, `scale1` may be zero or
 *                        less than the underflow threshold if the exact eigenvalue
 *                        is sufficiently large.
 * @param[out]    scale2  A scaling factor used to avoid over-/underflow in the
 *                        eigenvalue equation which defines the second eigenvalue. If
 *                        the eigenvalues are complex, then `scale2=scale1`. If the
 *                        eigenvalues are real, then the second (real) eigenvalue is
 *                        `wr2 / scale2`, but this may overflow or underflow, and in
 *                        fact, `scale2` may be zero or less than the underflow
 *                        threshold if the exact eigenvalue is sufficiently large.
 * @param[out]    wr1     If the eigenvalue is real, then `wr1` is `scale1` times the
 *                        eigenvalue closest to the (2,2) element of A B**(-1). If the
 *                        eigenvalue is complex, then `wr1=wr2` is `scale1` times the real
 *                        part of the eigenvalues.
 * @param[out]    wr2     If the eigenvalue is real, then `wr2` is `scale2` times the
 *                        other eigenvalue. If the eigenvalue is complex, then
 *                        `wr1=wr2` is `scale1` times the real part of the eigenvalues.
 * @param[out]    wi      If the eigenvalue is real, then `wi` is zero. If the
 *                        eigenvalue is complex, then `wi` is `scale1` times the imaginary
 *                        part of the eigenvalues. `wi` will always be non-negative.
 */
void slag2(
    const f32* restrict A,
    const INT lda,
    const f32* restrict B,
    const INT ldb,
    const f32 safmin,
    f32* scale1,
    f32* scale2,
    f32* wr1,
    f32* wr2,
    f32* wi)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 TWO = 2.0f;
    const f32 HALF = ONE / TWO;
    const f32 FUZZY1 = ONE + 1.0e-5f;

    f32 a11, a12, a21, a22, abi22, anorm, as11, as12;
    f32 as22, ascale, b11, b12, b22, binv11, binv22;
    f32 bmin, bnorm, bscale, bsize, c1, c2, c3, c4, c5;
    f32 diff, discr, pp, qq, r, rtmax, rtmin, s1, s2;
    f32 safmax, shift, ss, sum, wabs, wbig, wdet;
    f32 wscale, wsize, wsmall;

    rtmin = sqrtf(safmin);
    rtmax = ONE / rtmin;
    safmax = ONE / safmin;

    anorm = fabsf(A[0 + 0 * lda]) + fabsf(A[1 + 0 * lda]);
    {
        f32 tmp = fabsf(A[0 + 1 * lda]) + fabsf(A[1 + 1 * lda]);
        anorm = (anorm > tmp) ? anorm : tmp;
    }
    anorm = (anorm > safmin) ? anorm : safmin;
    ascale = ONE / anorm;
    a11 = ascale * A[0 + 0 * lda];
    a21 = ascale * A[1 + 0 * lda];
    a12 = ascale * A[0 + 1 * lda];
    a22 = ascale * A[1 + 1 * lda];

    b11 = B[0 + 0 * ldb];
    b12 = B[0 + 1 * ldb];
    b22 = B[1 + 1 * ldb];
    {
        f32 tmp1 = fabsf(b11);
        f32 tmp2 = fabsf(b12);
        f32 tmp3 = fabsf(b22);
        f32 tmp = tmp1;
        tmp = (tmp > tmp2) ? tmp : tmp2;
        tmp = (tmp > tmp3) ? tmp : tmp3;
        tmp = (tmp > rtmin) ? tmp : rtmin;
        bmin = rtmin * tmp;
    }
    if (fabsf(b11) < bmin)
        b11 = copysignf(bmin, b11);
    if (fabsf(b22) < bmin)
        b22 = copysignf(bmin, b22);

    {
        f32 tmp = fabsf(b12) + fabsf(b22);
        bnorm = fabsf(b11);
        bnorm = (bnorm > tmp) ? bnorm : tmp;
        bnorm = (bnorm > safmin) ? bnorm : safmin;
    }
    bsize = fabsf(b11);
    bsize = (bsize > fabsf(b22)) ? bsize : fabsf(b22);
    bscale = ONE / bsize;
    b11 = b11 * bscale;
    b12 = b12 * bscale;
    b22 = b22 * bscale;

    binv11 = ONE / b11;
    binv22 = ONE / b22;
    s1 = a11 * binv11;
    s2 = a22 * binv22;
    if (fabsf(s1) <= fabsf(s2)) {
        as12 = a12 - s1 * b12;
        as22 = a22 - s1 * b22;
        ss = a21 * (binv11 * binv22);
        abi22 = as22 * binv22 - ss * b12;
        pp = HALF * abi22;
        shift = s1;
    } else {
        as12 = a12 - s2 * b12;
        as11 = a11 - s2 * b11;
        ss = a21 * (binv11 * binv22);
        abi22 = -ss * b12;
        pp = HALF * (as11 * binv11 + abi22);
        shift = s2;
    }
    qq = ss * as12;
    if (fabsf(pp * rtmin) >= ONE) {
        discr = (rtmin * pp) * (rtmin * pp) + qq * safmin;
        r = sqrtf(fabsf(discr)) * rtmax;
    } else {
        if (pp * pp + fabsf(qq) <= safmin) {
            discr = (rtmax * pp) * (rtmax * pp) + qq * safmax;
            r = sqrtf(fabsf(discr)) * rtmin;
        } else {
            discr = pp * pp + qq;
            r = sqrtf(fabsf(discr));
        }
    }

    if (discr >= ZERO || r == ZERO) {
        sum = pp + copysignf(r, pp);
        diff = pp - copysignf(r, pp);
        wbig = shift + sum;

        wsmall = shift + diff;
        if (HALF * fabsf(wbig) > fabsf(wsmall) && HALF * fabsf(wbig) > safmin) {
            wdet = (a11 * a22 - a12 * a21) * (binv11 * binv22);
            wsmall = wdet / wbig;
        } else if (safmin > fabsf(wsmall)) {
            wdet = (a11 * a22 - a12 * a21) * (binv11 * binv22);
            if (HALF * fabsf(wbig) > safmin)
                wsmall = wdet / wbig;
        }

        if (pp > abi22) {
            *wr1 = (wbig < wsmall) ? wbig : wsmall;
            *wr2 = (wbig > wsmall) ? wbig : wsmall;
        } else {
            *wr1 = (wbig > wsmall) ? wbig : wsmall;
            *wr2 = (wbig < wsmall) ? wbig : wsmall;
        }
        *wi = ZERO;
    } else {
        *wr1 = shift + pp;
        *wr2 = *wr1;
        *wi = r;
    }

    c1 = bsize * (safmin * (ONE > ascale ? ONE : ascale));
    c2 = safmin * (ONE > bnorm ? ONE : bnorm);
    c3 = bsize * safmin;
    if (ascale <= ONE && bsize <= ONE) {
        f32 tmp = ascale / safmin;
        c4 = (ONE < tmp * bsize) ? ONE : tmp * bsize;
    } else {
        c4 = ONE;
    }
    if (ascale <= ONE || bsize <= ONE) {
        c5 = (ONE < ascale * bsize) ? ONE : ascale * bsize;
    } else {
        c5 = ONE;
    }

    wabs = fabsf(*wr1) + fabsf(*wi);
    {
        f32 tmp1 = wabs * c2 + c3;
        f32 tmp2 = (wabs > c5) ? wabs : c5;
        f32 tmp3 = (c4 < HALF * tmp2) ? c4 : HALF * tmp2;
        wsize = safmin;
        wsize = (wsize > c1) ? wsize : c1;
        wsize = (wsize > FUZZY1 * tmp1) ? wsize : FUZZY1 * tmp1;
        wsize = (wsize > tmp3) ? wsize : tmp3;
    }
    if (wsize != ONE) {
        wscale = ONE / wsize;
        if (wsize > ONE) {
            f32 tmp1 = (ascale > bsize) ? ascale : bsize;
            f32 tmp2 = (ascale < bsize) ? ascale : bsize;
            *scale1 = (tmp1 * wscale) * tmp2;
        } else {
            f32 tmp1 = (ascale < bsize) ? ascale : bsize;
            f32 tmp2 = (ascale > bsize) ? ascale : bsize;
            *scale1 = (tmp1 * wscale) * tmp2;
        }
        *wr1 = *wr1 * wscale;
        if (*wi != ZERO) {
            *wi = *wi * wscale;
            *wr2 = *wr1;
            *scale2 = *scale1;
        }
    } else {
        *scale1 = ascale * bsize;
        *scale2 = *scale1;
    }

    if (*wi == ZERO) {
        wabs = fabsf(*wr2);
        {
            f32 tmp1 = wabs * c2 + c3;
            f32 tmp2 = (wabs > c5) ? wabs : c5;
            f32 tmp3 = (c4 < HALF * tmp2) ? c4 : HALF * tmp2;
            wsize = safmin;
            wsize = (wsize > c1) ? wsize : c1;
            wsize = (wsize > FUZZY1 * tmp1) ? wsize : FUZZY1 * tmp1;
            wsize = (wsize > tmp3) ? wsize : tmp3;
        }
        if (wsize != ONE) {
            wscale = ONE / wsize;
            if (wsize > ONE) {
                f32 tmp1 = (ascale > bsize) ? ascale : bsize;
                f32 tmp2 = (ascale < bsize) ? ascale : bsize;
                *scale2 = (tmp1 * wscale) * tmp2;
            } else {
                f32 tmp1 = (ascale < bsize) ? ascale : bsize;
                f32 tmp2 = (ascale > bsize) ? ascale : bsize;
                *scale2 = (tmp1 * wscale) * tmp2;
            }
            *wr2 = *wr2 * wscale;
        } else {
            *scale2 = ascale * bsize;
        }
    }
}
