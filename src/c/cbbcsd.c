/**
 * @file cbbcsd.c
 * @brief CBBCSD computes the CS decomposition of a unitary matrix in bidiagonal-block form.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CBBCSD computes the CS decomposition of a unitary matrix in
 * bidiagonal-block form,
 * @rst
 * .. code-block:: text
 *
 *         [ B11 | B12 0  0 ]
 *         [  0  |  0 -I  0 ]
 *     X = [----------------]
 *         [ B21 | B22 0  0 ]
 *         [  0  |  0  0  I ]
 *
 *                                   [  C | -S  0  0 ]
 *                       [ U1 |    ] [  0 |  0 -I  0 ] [ V1 |    ]**H
 *                     = [---------] [---------------] [---------]   .
 *                       [    | U2 ] [  S |  C  0  0 ] [    | V2 ]
 *                                   [  0 |  0  0  I ]
 * @endrst
 * X is `m`-by-`m`, its top-left block is `p`-by-`q`, and `q` must be no larger
 * than `p`, `m-p`, or `m-q`. (If `q` is not the smallest index, then X must be
 * transposed and/or permuted. This can be done in constant time using
 * the TRANS and SIGNS options. See CUNCSD for details.)
 *
 * The bidiagonal matrices B11, B12, B21, and B22 are represented
 * implicitly by angles `theta[0:q-1]` and `phi[0:q-2]`.
 *
 * The unitary matrices U1, U2, V1T, and V2T are input/output.
 * The input matrices are pre- or post-multiplied by the appropriate
 * singular vector matrices.
 *
 * @param[in]     jobu1
 *                        - `'Y'`: U1 is updated;
 *                        - otherwise: U1 is not updated.
 * @param[in]     jobu2
 *                        - `'Y'`: U2 is updated;
 *                        - otherwise: U2 is not updated.
 * @param[in]     jobv1t
 *                        - `'Y'`: V1T is updated;
 *                        - otherwise: V1T is not updated.
 * @param[in]     jobv2t
 *                        - `'Y'`: V2T is updated;
 *                        - otherwise: V2T is not updated.
 * @param[in]     trans
 *                        - `'T'`: X, U1, U2, V1T, and V2T are stored in row-major
 *                          order;
 *                        - otherwise: X, U1, U2, V1T, and V2T are stored in
 *                          column-major order.
 * @param[in]     m       The number of rows and columns in X, the unitary matrix in
 *                        bidiagonal-block form.
 * @param[in]     p       The number of rows in the top-left block of X. `0<=p<=m`.
 * @param[in]     q       The number of columns in the top-left block of X.
 *                        `0<=q<=min(p,m-p,m-q)`.
 * @param[in,out] theta   Array of dimension (`q`).
 *                        On entry, the angles `theta[0]`, ..., `theta[q-1]` that, along
 *                        with `phi[0]`, ..., `phi[q-2]`, define the matrix in
 *                        bidiagonal-block form. On exit, the angles whose cosines and
 *                        sines define the diagonal blocks in the CS decomposition.
 * @param[in,out] phi     Array of dimension (`q-1`).
 *                        The angles `phi[0]`, ..., `phi[q-2]` that, along with
 *                        `theta[0]`, ..., `theta[q-1]`, define the matrix in
 *                        bidiagonal-block form.
 * @param[in,out] U1      Array of dimension (`ldu1`,`p`).
 *                        On entry, a `p`-by-`p` matrix. On exit, `U1` is postmultiplied
 *                        by the left singular vector matrix common to `[ B11 ; 0 ]` and
 *                        `[ B12 0 0 ; 0 -I 0 0 ]`.
 * @param[in]     ldu1    The leading dimension of the array `U1`, `ldu1>=max(1,p)`.
 * @param[in,out] U2      Array of dimension (`ldu2`,`m-p`).
 *                        On entry, an (`m-p`)-by-(`m-p`) matrix. On exit, `U2` is
 *                        postmultiplied by the left singular vector matrix common to
 *                        `[ B21 ; 0 ]` and `[ B22 0 0 ; 0 0 I ]`.
 * @param[in]     ldu2    The leading dimension of the array `U2`, `ldu2>=max(1,m-p)`.
 * @param[in,out] V1T     Array of dimension (`ldv1t`,`q`).
 *                        On entry, a `q`-by-`q` matrix. On exit, `V1T` is premultiplied
 *                        by the conjugate transpose of the right singular vector
 *                        matrix common to `[ B11 ; 0 ]` and `[ B21 ; 0 ]`.
 * @param[in]     ldv1t   The leading dimension of the array `V1T`, `ldv1t>=max(1,q)`.
 * @param[in,out] V2T     Array of dimension (`ldv2t`,`m-q`).
 *                        On entry, an (`m-q`)-by-(`m-q`) matrix. On exit, `V2T` is
 *                        premultiplied by the conjugate transpose of the right
 *                        singular vector matrix common to `[ B12 0 0 ; 0 -I 0 ]` and
 *                        `[ B22 0 0 ; 0 0 I ]`.
 * @param[in]     ldv2t   The leading dimension of the array `V2T`, `ldv2t>=max(1,m-q)`.
 * @param[out]    B11D    Array of dimension (`q`).
 *                        When CBBCSD converges, `B11D` contains the cosines of
 *                        `theta[0]`, ..., `theta[q-1]`. If CBBCSD fails to converge,
 *                        then `B11D` contains the diagonal of the partially reduced
 *                        top-left block.
 * @param[out]    B11E    Array of dimension (`q-1`).
 *                        When CBBCSD converges, `B11E` contains zeros. If CBBCSD fails
 *                        to converge, then `B11E` contains the superdiagonal of the
 *                        partially reduced top-left block.
 * @param[out]    B12D    Array of dimension (`q`).
 *                        When CBBCSD converges, `B12D` contains the negative sines of
 *                        `theta[0]`, ..., `theta[q-1]`. If CBBCSD fails to converge,
 *                        then `B12D` contains the diagonal of the partially reduced
 *                        top-right block.
 * @param[out]    B12E    Array of dimension (`q-1`).
 *                        When CBBCSD converges, `B12E` contains zeros. If CBBCSD fails
 *                        to converge, then `B12E` contains the subdiagonal of the
 *                        partially reduced top-right block.
 * @param[out]    B21D    Array of dimension (`q`).
 *                        When CBBCSD converges, `B21D` contains the negative sines of
 *                        `theta[0]`, ..., `theta[q-1]`. If CBBCSD fails to converge,
 *                        then `B21D` contains the diagonal of the partially reduced
 *                        bottom-left block.
 * @param[out]    B21E    Array of dimension (`q-1`).
 *                        When CBBCSD converges, `B21E` contains zeros. If CBBCSD fails
 *                        to converge, then `B21E` contains the subdiagonal of the
 *                        partially reduced bottom-left block.
 * @param[out]    B22D    Array of dimension (`q`).
 *                        When CBBCSD converges, `B22D` contains the negative sines of
 *                        `theta[0]`, ..., `theta[q-1]`. If CBBCSD fails to converge,
 *                        then `B22D` contains the diagonal of the partially reduced
 *                        bottom-right block.
 * @param[out]    B22E    Array of dimension (`q-1`).
 *                        When CBBCSD converges, `B22E` contains zeros. If CBBCSD fails
 *                        to converge, then `B22E` contains the subdiagonal of the
 *                        partially reduced bottom-right block.
 * @param[out]    rwork   Array of dimension (`max(1,lrwork)`).
 *                        On exit, if `info=0`, `rwork[0]` returns the optimal `lrwork`.
 * @param[in]     lrwork  The dimension of the array `rwork`. `lrwork>=max(1,8*q)`.
 *                        If `lrwork=-1`, then a workspace query is assumed; the
 *                        routine only calculates the optimal size of the `rwork` array,
 *                        returns this value as the first entry of the `rwork` array, and
 *                        no error message related to `lrwork` is issued by XERBLA.
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                        - `info>0`: if CBBCSD did not converge, `info` specifies the
 *                          number of nonzero entries in `phi`, and `B11D`, `B11E`, etc.,
 *                          contain the partially reduced matrix.
 *
 * @par Internal Parameters:
 * @rst
 * .. code-block:: text
 *
 *     TOLMUL  default = max(10,min(100,EPS**(-1/8)))
 *             TOLMUL controls the convergence criterion of the QR loop.
 *             Angles theta[i], phi[i] are rounded to 0 or PI/2 when they
 *             are within TOLMUL*EPS of either bound.
 * @endrst
 *
 * @par References:
 * @rst
 * [1] Brian D. Sutton. Computing the complete CS decomposition. Numer.
 * Algorithms, 50(1):33-65, 2009.
 * @endrst
 */
void cbbcsd(
    const char* jobu1,
    const char* jobu2,
    const char* jobv1t,
    const char* jobv2t,
    const char* trans,
    const INT m,
    const INT p,
    const INT q,
    f32* restrict theta,
    f32* restrict phi,
    c64* restrict U1,
    const INT ldu1,
    c64* restrict U2,
    const INT ldu2,
    c64* restrict V1T,
    const INT ldv1t,
    c64* restrict V2T,
    const INT ldv2t,
    f32* restrict B11D,
    f32* restrict B11E,
    f32* restrict B12D,
    f32* restrict B12E,
    f32* restrict B21D,
    f32* restrict B21E,
    f32* restrict B22D,
    f32* restrict B22E,
    f32* restrict rwork,
    const INT lrwork,
    INT* info)
{
    const INT maxitr = 6;
    const f32 hundred = 100.0f;
    const f32 meighth = -0.125f;
    const f32 one = 1.0f;
    const f32 ten = 10.0f;
    const f32 zero = 0.0f;
    const f32 piover2 = 1.57079632679489661923132169163975144210f;
    const c64 negonecomplex = CMPLXF(-1.0f, 0.0f);

    INT colmajor, lquery, restart11, restart12, restart21, restart22;
    INT wantu1, wantu2, wantv1t, wantv2t;
    INT i, imin, imax, iter, iu1cs, iu1sn, iu2cs, iu2sn;
    INT iv1tcs, iv1tsn, iv2tcs, iv2tsn, j, lrworkmin, lrworkopt, maxit, mini;
    f32 b11bulge, b12bulge, b21bulge, b22bulge, dummy;
    f32 eps, mu, nu, r, sigma11, sigma21;
    f32 temp, thetamax, thetamin, thr, thresh, tol, tolmul, unfl;
    f32 x1, x2, y1, y2;

    *info = 0;
    lquery = (lrwork == -1);
    wantu1 = (jobu1[0] == 'Y' || jobu1[0] == 'y');
    wantu2 = (jobu2[0] == 'Y' || jobu2[0] == 'y');
    wantv1t = (jobv1t[0] == 'Y' || jobv1t[0] == 'y');
    wantv2t = (jobv2t[0] == 'Y' || jobv2t[0] == 'y');
    colmajor = !(trans[0] == 'T' || trans[0] == 't');

    if (m < 0) {
        *info = -6;
    } else if (p < 0 || p > m) {
        *info = -7;
    } else if (q < 0 || q > m) {
        *info = -8;
    } else if (q > p || q > m - p || q > m - q) {
        *info = -8;
    } else if (wantu1 && ldu1 < p) {
        *info = -12;
    } else if (wantu2 && ldu2 < m - p) {
        *info = -14;
    } else if (wantv1t && ldv1t < q) {
        *info = -16;
    } else if (wantv2t && ldv2t < m - q) {
        *info = -18;
    }

    if (*info == 0 && q == 0) {
        lrworkmin = 1;
        rwork[0] = (f32)lrworkmin;
        return;
    }

    if (*info == 0) {
        iu1cs = 0;
        iu1sn = iu1cs + q;
        iu2cs = iu1sn + q;
        iu2sn = iu2cs + q;
        iv1tcs = iu2sn + q;
        iv1tsn = iv1tcs + q;
        iv2tcs = iv1tsn + q;
        iv2tsn = iv2tcs + q;
        lrworkopt = iv2tsn + q;
        lrworkmin = lrworkopt;
        rwork[0] = (f32)lrworkopt;
        if (lrwork < lrworkmin && !lquery) {
            *info = -28;
        }
    }

    if (*info != 0) {
        xerbla("CBBCSD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    eps = slamch("E");
    unfl = slamch("S");
    tolmul = (ten > (hundred < powf(eps, meighth) ? hundred : powf(eps, meighth))) ?
              ten : (hundred < powf(eps, meighth) ? hundred : powf(eps, meighth));
    tol = tolmul * eps;
    thresh = (tol > maxitr * q * q * unfl) ? tol : (maxitr * q * q * unfl);

    for (i = 0; i < q; i++) {
        if (theta[i] < thresh) {
            theta[i] = zero;
        } else if (theta[i] > piover2 - thresh) {
            theta[i] = piover2;
        }
    }
    for (i = 0; i < q - 1; i++) {
        if (phi[i] < thresh) {
            phi[i] = zero;
        } else if (phi[i] > piover2 - thresh) {
            phi[i] = piover2;
        }
    }

    imax = q - 1;
    while (imax > 0) {
        if (phi[imax - 1] != zero) {
            break;
        }
        imax = imax - 1;
    }
    imin = imax - 1;
    if (imin > 0) {
        while (phi[imin - 1] != zero) {
            imin = imin - 1;
            if (imin <= 0) break;
        }
    }

    maxit = maxitr * q * q;
    iter = 0;

    while (imax > 0) {

        B11D[imin] = cosf(theta[imin]);
        B21D[imin] = -sinf(theta[imin]);
        for (i = imin; i < imax; i++) {
            B11E[i] = -sinf(theta[i]) * sinf(phi[i]);
            B11D[i + 1] = cosf(theta[i + 1]) * cosf(phi[i]);
            B12D[i] = sinf(theta[i]) * cosf(phi[i]);
            B12E[i] = cosf(theta[i + 1]) * sinf(phi[i]);
            B21E[i] = -cosf(theta[i]) * sinf(phi[i]);
            B21D[i + 1] = -sinf(theta[i + 1]) * cosf(phi[i]);
            B22D[i] = cosf(theta[i]) * cosf(phi[i]);
            B22E[i] = -sinf(theta[i + 1]) * sinf(phi[i]);
        }
        B12D[imax] = sinf(theta[imax]);
        B22D[imax] = cosf(theta[imax]);

        if (iter > maxit) {
            *info = 0;
            for (i = 0; i < q - 1; i++) {
                if (phi[i] != zero)
                    (*info)++;
            }
            return;
        }

        iter = iter + imax - imin;

        thetamax = theta[imin];
        thetamin = theta[imin];
        for (i = imin + 1; i <= imax; i++) {
            if (theta[i] > thetamax)
                thetamax = theta[i];
            if (theta[i] < thetamin)
                thetamin = theta[i];
        }

        if (thetamax > piover2 - thresh) {
            mu = zero;
            nu = one;
        } else if (thetamin < thresh) {
            mu = one;
            nu = zero;
        } else {
            slas2(B11D[imax - 1], B11E[imax - 1], B11D[imax], &sigma11, &dummy);
            slas2(B21D[imax - 1], B21E[imax - 1], B21D[imax], &sigma21, &dummy);

            if (sigma11 <= sigma21) {
                mu = sigma11;
                nu = sqrtf(one - mu * mu);
                if (mu < thresh) {
                    mu = zero;
                    nu = one;
                }
            } else {
                nu = sigma21;
                mu = sqrtf(1.0f - nu * nu);
                if (nu < thresh) {
                    mu = one;
                    nu = zero;
                }
            }
        }

        if (mu <= nu) {
            slartgs(B11D[imin], B11E[imin], mu,
                    &rwork[iv1tcs + imin], &rwork[iv1tsn + imin]);
        } else {
            slartgs(B21D[imin], B21E[imin], nu,
                    &rwork[iv1tcs + imin], &rwork[iv1tsn + imin]);
        }

        temp = rwork[iv1tcs + imin] * B11D[imin] +
               rwork[iv1tsn + imin] * B11E[imin];
        B11E[imin] = rwork[iv1tcs + imin] * B11E[imin] -
                     rwork[iv1tsn + imin] * B11D[imin];
        B11D[imin] = temp;
        b11bulge = rwork[iv1tsn + imin] * B11D[imin + 1];
        B11D[imin + 1] = rwork[iv1tcs + imin] * B11D[imin + 1];
        temp = rwork[iv1tcs + imin] * B21D[imin] +
               rwork[iv1tsn + imin] * B21E[imin];
        B21E[imin] = rwork[iv1tcs + imin] * B21E[imin] -
                     rwork[iv1tsn + imin] * B21D[imin];
        B21D[imin] = temp;
        b21bulge = rwork[iv1tsn + imin] * B21D[imin + 1];
        B21D[imin + 1] = rwork[iv1tcs + imin] * B21D[imin + 1];

        theta[imin] = atan2f(sqrtf(B21D[imin] * B21D[imin] + b21bulge * b21bulge),
                            sqrtf(B11D[imin] * B11D[imin] + b11bulge * b11bulge));

        thr = (fabsf(B11D[imin]) > fabsf(B11D[imin + 1])) ? fabsf(B11D[imin]) : fabsf(B11D[imin + 1]);
        thr = thresh * ((thr > unfl) ? thr : unfl);
        if (B11D[imin] * B11D[imin] + b11bulge * b11bulge > thr * thr) {
            slartgp(b11bulge, B11D[imin], &rwork[iu1sn + imin],
                    &rwork[iu1cs + imin], &r);
        } else if (mu <= nu) {
            slartgs(B11E[imin], B11D[imin + 1], mu,
                    &rwork[iu1cs + imin], &rwork[iu1sn + imin]);
        } else {
            slartgs(B12D[imin], B12E[imin], nu,
                    &rwork[iu1cs + imin], &rwork[iu1sn + imin]);
        }
        thr = (fabsf(B21D[imin]) > fabsf(B21D[imin + 1])) ? fabsf(B21D[imin]) : fabsf(B21D[imin + 1]);
        thr = thresh * ((thr > unfl) ? thr : unfl);
        if (B21D[imin] * B21D[imin] + b21bulge * b21bulge > thr * thr) {
            slartgp(b21bulge, B21D[imin], &rwork[iu2sn + imin],
                    &rwork[iu2cs + imin], &r);
        } else if (nu < mu) {
            slartgs(B21E[imin], B21D[imin + 1], nu,
                    &rwork[iu2cs + imin], &rwork[iu2sn + imin]);
        } else {
            slartgs(B22D[imin], B22E[imin], mu,
                    &rwork[iu2cs + imin], &rwork[iu2sn + imin]);
        }
        rwork[iu2cs + imin] = -rwork[iu2cs + imin];
        rwork[iu2sn + imin] = -rwork[iu2sn + imin];

        temp = rwork[iu1cs + imin] * B11E[imin] +
               rwork[iu1sn + imin] * B11D[imin + 1];
        B11D[imin + 1] = rwork[iu1cs + imin] * B11D[imin + 1] -
                         rwork[iu1sn + imin] * B11E[imin];
        B11E[imin] = temp;
        if (imax > imin + 1) {
            b11bulge = rwork[iu1sn + imin] * B11E[imin + 1];
            B11E[imin + 1] = rwork[iu1cs + imin] * B11E[imin + 1];
        }
        temp = rwork[iu1cs + imin] * B12D[imin] +
               rwork[iu1sn + imin] * B12E[imin];
        B12E[imin] = rwork[iu1cs + imin] * B12E[imin] -
                     rwork[iu1sn + imin] * B12D[imin];
        B12D[imin] = temp;
        b12bulge = rwork[iu1sn + imin] * B12D[imin + 1];
        B12D[imin + 1] = rwork[iu1cs + imin] * B12D[imin + 1];
        temp = rwork[iu2cs + imin] * B21E[imin] +
               rwork[iu2sn + imin] * B21D[imin + 1];
        B21D[imin + 1] = rwork[iu2cs + imin] * B21D[imin + 1] -
                         rwork[iu2sn + imin] * B21E[imin];
        B21E[imin] = temp;
        if (imax > imin + 1) {
            b21bulge = rwork[iu2sn + imin] * B21E[imin + 1];
            B21E[imin + 1] = rwork[iu2cs + imin] * B21E[imin + 1];
        }
        temp = rwork[iu2cs + imin] * B22D[imin] +
               rwork[iu2sn + imin] * B22E[imin];
        B22E[imin] = rwork[iu2cs + imin] * B22E[imin] -
                     rwork[iu2sn + imin] * B22D[imin];
        B22D[imin] = temp;
        b22bulge = rwork[iu2sn + imin] * B22D[imin + 1];
        B22D[imin + 1] = rwork[iu2cs + imin] * B22D[imin + 1];

        for (i = imin + 1; i < imax; i++) {

            x1 = sinf(theta[i - 1]) * B11E[i - 1] + cosf(theta[i - 1]) * B21E[i - 1];
            x2 = sinf(theta[i - 1]) * b11bulge + cosf(theta[i - 1]) * b21bulge;
            y1 = sinf(theta[i - 1]) * B12D[i - 1] + cosf(theta[i - 1]) * B22D[i - 1];
            y2 = sinf(theta[i - 1]) * b12bulge + cosf(theta[i - 1]) * b22bulge;

            phi[i - 1] = atan2f(sqrtf(x1 * x1 + x2 * x2), sqrtf(y1 * y1 + y2 * y2));

            thr = (fabsf(B11D[i - 1]) > fabsf(B11D[i])) ? fabsf(B11D[i - 1]) : fabsf(B11D[i]);
            thr = thresh * ((thr > unfl) ? thr : unfl);
            restart11 = (B11E[i - 1] * B11E[i - 1] + b11bulge * b11bulge <= thr * thr);
            thr = (fabsf(B21D[i - 1]) > fabsf(B21D[i])) ? fabsf(B21D[i - 1]) : fabsf(B21D[i]);
            thr = thresh * ((thr > unfl) ? thr : unfl);
            restart21 = (B21E[i - 1] * B21E[i - 1] + b21bulge * b21bulge <= thr * thr);
            thr = (fabsf(B12E[i - 1]) > fabsf(B12D[i])) ? fabsf(B12E[i - 1]) : fabsf(B12D[i]);
            thr = thresh * ((thr > unfl) ? thr : unfl);
            restart12 = (B12D[i - 1] * B12D[i - 1] + b12bulge * b12bulge <= thr * thr);
            thr = (fabsf(B22E[i - 1]) > fabsf(B22D[i])) ? fabsf(B22E[i - 1]) : fabsf(B22D[i]);
            thr = thresh * ((thr > unfl) ? thr : unfl);
            restart22 = (B22D[i - 1] * B22D[i - 1] + b22bulge * b22bulge <= thr * thr);

            if (!restart11 && !restart21) {
                slartgp(x2, x1, &rwork[iv1tsn + i], &rwork[iv1tcs + i], &r);
            } else if (!restart11 && restart21) {
                slartgp(b11bulge, B11E[i - 1], &rwork[iv1tsn + i], &rwork[iv1tcs + i], &r);
            } else if (restart11 && !restart21) {
                slartgp(b21bulge, B21E[i - 1], &rwork[iv1tsn + i], &rwork[iv1tcs + i], &r);
            } else if (mu <= nu) {
                slartgs(B11D[i], B11E[i], mu, &rwork[iv1tcs + i], &rwork[iv1tsn + i]);
            } else {
                slartgs(B21D[i], B21E[i], nu, &rwork[iv1tcs + i], &rwork[iv1tsn + i]);
            }
            rwork[iv1tcs + i] = -rwork[iv1tcs + i];
            rwork[iv1tsn + i] = -rwork[iv1tsn + i];
            if (!restart12 && !restart22) {
                slartgp(y2, y1, &rwork[iv2tsn + i - 1], &rwork[iv2tcs + i - 1], &r);
            } else if (!restart12 && restart22) {
                slartgp(b12bulge, B12D[i - 1], &rwork[iv2tsn + i - 1], &rwork[iv2tcs + i - 1], &r);
            } else if (restart12 && !restart22) {
                slartgp(b22bulge, B22D[i - 1], &rwork[iv2tsn + i - 1], &rwork[iv2tcs + i - 1], &r);
            } else if (nu < mu) {
                slartgs(B12E[i - 1], B12D[i], nu, &rwork[iv2tcs + i - 1], &rwork[iv2tsn + i - 1]);
            } else {
                slartgs(B22E[i - 1], B22D[i], mu, &rwork[iv2tcs + i - 1], &rwork[iv2tsn + i - 1]);
            }

            temp = rwork[iv1tcs + i] * B11D[i] + rwork[iv1tsn + i] * B11E[i];
            B11E[i] = rwork[iv1tcs + i] * B11E[i] - rwork[iv1tsn + i] * B11D[i];
            B11D[i] = temp;
            b11bulge = rwork[iv1tsn + i] * B11D[i + 1];
            B11D[i + 1] = rwork[iv1tcs + i] * B11D[i + 1];
            temp = rwork[iv1tcs + i] * B21D[i] + rwork[iv1tsn + i] * B21E[i];
            B21E[i] = rwork[iv1tcs + i] * B21E[i] - rwork[iv1tsn + i] * B21D[i];
            B21D[i] = temp;
            b21bulge = rwork[iv1tsn + i] * B21D[i + 1];
            B21D[i + 1] = rwork[iv1tcs + i] * B21D[i + 1];
            temp = rwork[iv2tcs + i - 1] * B12E[i - 1] + rwork[iv2tsn + i - 1] * B12D[i];
            B12D[i] = rwork[iv2tcs + i - 1] * B12D[i] - rwork[iv2tsn + i - 1] * B12E[i - 1];
            B12E[i - 1] = temp;
            b12bulge = rwork[iv2tsn + i - 1] * B12E[i];
            B12E[i] = rwork[iv2tcs + i - 1] * B12E[i];
            temp = rwork[iv2tcs + i - 1] * B22E[i - 1] + rwork[iv2tsn + i - 1] * B22D[i];
            B22D[i] = rwork[iv2tcs + i - 1] * B22D[i] - rwork[iv2tsn + i - 1] * B22E[i - 1];
            B22E[i - 1] = temp;
            b22bulge = rwork[iv2tsn + i - 1] * B22E[i];
            B22E[i] = rwork[iv2tcs + i - 1] * B22E[i];

            x1 = cosf(phi[i - 1]) * B11D[i] + sinf(phi[i - 1]) * B12E[i - 1];
            x2 = cosf(phi[i - 1]) * b11bulge + sinf(phi[i - 1]) * b12bulge;
            y1 = cosf(phi[i - 1]) * B21D[i] + sinf(phi[i - 1]) * B22E[i - 1];
            y2 = cosf(phi[i - 1]) * b21bulge + sinf(phi[i - 1]) * b22bulge;

            theta[i] = atan2f(sqrtf(y1 * y1 + y2 * y2), sqrtf(x1 * x1 + x2 * x2));

            thr = (fabsf(B11E[i]) > fabsf(B11D[i + 1])) ? fabsf(B11E[i]) : fabsf(B11D[i + 1]);
            thr = thresh * ((thr > unfl) ? thr : unfl);
            restart11 = (B11D[i] * B11D[i] + b11bulge * b11bulge <= thr * thr);
            thr = (fabsf(B12D[i]) > fabsf(B12E[i])) ? fabsf(B12D[i]) : fabsf(B12E[i]);
            thr = thresh * ((thr > unfl) ? thr : unfl);
            restart12 = (B12E[i - 1] * B12E[i - 1] + b12bulge * b12bulge <= thr * thr);
            thr = (fabsf(B21E[i]) > fabsf(B21D[i + 1])) ? fabsf(B21E[i]) : fabsf(B21D[i + 1]);
            thr = thresh * ((thr > unfl) ? thr : unfl);
            restart21 = (B21D[i] * B21D[i] + b21bulge * b21bulge <= thr * thr);
            thr = (fabsf(B22D[i]) > fabsf(B22E[i])) ? fabsf(B22D[i]) : fabsf(B22E[i]);
            thr = thresh * ((thr > unfl) ? thr : unfl);
            restart22 = (B22E[i - 1] * B22E[i - 1] + b22bulge * b22bulge <= thr * thr);

            if (!restart11 && !restart12) {
                slartgp(x2, x1, &rwork[iu1sn + i], &rwork[iu1cs + i], &r);
            } else if (!restart11 && restart12) {
                slartgp(b11bulge, B11D[i], &rwork[iu1sn + i], &rwork[iu1cs + i], &r);
            } else if (restart11 && !restart12) {
                slartgp(b12bulge, B12E[i - 1], &rwork[iu1sn + i], &rwork[iu1cs + i], &r);
            } else if (mu <= nu) {
                slartgs(B11E[i], B11D[i + 1], mu, &rwork[iu1cs + i], &rwork[iu1sn + i]);
            } else {
                slartgs(B12D[i], B12E[i], nu, &rwork[iu1cs + i], &rwork[iu1sn + i]);
            }
            if (!restart21 && !restart22) {
                slartgp(y2, y1, &rwork[iu2sn + i], &rwork[iu2cs + i], &r);
            } else if (!restart21 && restart22) {
                slartgp(b21bulge, B21D[i], &rwork[iu2sn + i], &rwork[iu2cs + i], &r);
            } else if (restart21 && !restart22) {
                slartgp(b22bulge, B22E[i - 1], &rwork[iu2sn + i], &rwork[iu2cs + i], &r);
            } else if (nu < mu) {
                slartgs(B21E[i], B21D[i + 1], nu, &rwork[iu2cs + i], &rwork[iu2sn + i]);
            } else {
                slartgs(B22D[i], B22E[i], mu, &rwork[iu2cs + i], &rwork[iu2sn + i]);
            }
            rwork[iu2cs + i] = -rwork[iu2cs + i];
            rwork[iu2sn + i] = -rwork[iu2sn + i];

            temp = rwork[iu1cs + i] * B11E[i] + rwork[iu1sn + i] * B11D[i + 1];
            B11D[i + 1] = rwork[iu1cs + i] * B11D[i + 1] - rwork[iu1sn + i] * B11E[i];
            B11E[i] = temp;
            if (i < imax - 1) {
                b11bulge = rwork[iu1sn + i] * B11E[i + 1];
                B11E[i + 1] = rwork[iu1cs + i] * B11E[i + 1];
            }
            temp = rwork[iu2cs + i] * B21E[i] + rwork[iu2sn + i] * B21D[i + 1];
            B21D[i + 1] = rwork[iu2cs + i] * B21D[i + 1] - rwork[iu2sn + i] * B21E[i];
            B21E[i] = temp;
            if (i < imax - 1) {
                b21bulge = rwork[iu2sn + i] * B21E[i + 1];
                B21E[i + 1] = rwork[iu2cs + i] * B21E[i + 1];
            }
            temp = rwork[iu1cs + i] * B12D[i] + rwork[iu1sn + i] * B12E[i];
            B12E[i] = rwork[iu1cs + i] * B12E[i] - rwork[iu1sn + i] * B12D[i];
            B12D[i] = temp;
            b12bulge = rwork[iu1sn + i] * B12D[i + 1];
            B12D[i + 1] = rwork[iu1cs + i] * B12D[i + 1];
            temp = rwork[iu2cs + i] * B22D[i] + rwork[iu2sn + i] * B22E[i];
            B22E[i] = rwork[iu2cs + i] * B22E[i] - rwork[iu2sn + i] * B22D[i];
            B22D[i] = temp;
            b22bulge = rwork[iu2sn + i] * B22D[i + 1];
            B22D[i + 1] = rwork[iu2cs + i] * B22D[i + 1];

        }

        x1 = sinf(theta[imax - 1]) * B11E[imax - 1] +
             cosf(theta[imax - 1]) * B21E[imax - 1];
        y1 = sinf(theta[imax - 1]) * B12D[imax - 1] +
             cosf(theta[imax - 1]) * B22D[imax - 1];
        y2 = sinf(theta[imax - 1]) * b12bulge + cosf(theta[imax - 1]) * b22bulge;

        phi[imax - 1] = atan2f(fabsf(x1), sqrtf(y1 * y1 + y2 * y2));

        thr = thresh * ((fabsf(B12E[imax - 1]) > unfl) ? fabsf(B12E[imax - 1]) : unfl);
        restart12 = (B12D[imax - 1] * B12D[imax - 1] + b12bulge * b12bulge <= thr * thr);
        thr = thresh * ((fabsf(B22E[imax - 1]) > unfl) ? fabsf(B22E[imax - 1]) : unfl);
        restart22 = (B22D[imax - 1] * B22D[imax - 1] + b22bulge * b22bulge <= thr * thr);

        if (!restart12 && !restart22) {
            slartgp(y2, y1, &rwork[iv2tsn + imax - 1], &rwork[iv2tcs + imax - 1], &r);
        } else if (!restart12 && restart22) {
            slartgp(b12bulge, B12D[imax - 1], &rwork[iv2tsn + imax - 1],
                    &rwork[iv2tcs + imax - 1], &r);
        } else if (restart12 && !restart22) {
            slartgp(b22bulge, B22D[imax - 1], &rwork[iv2tsn + imax - 1],
                    &rwork[iv2tcs + imax - 1], &r);
        } else if (nu < mu) {
            slartgs(B12E[imax - 1], B12D[imax], nu,
                    &rwork[iv2tcs + imax - 1], &rwork[iv2tsn + imax - 1]);
        } else {
            slartgs(B22E[imax - 1], B22D[imax], mu,
                    &rwork[iv2tcs + imax - 1], &rwork[iv2tsn + imax - 1]);
        }

        temp = rwork[iv2tcs + imax - 1] * B12E[imax - 1] +
               rwork[iv2tsn + imax - 1] * B12D[imax];
        B12D[imax] = rwork[iv2tcs + imax - 1] * B12D[imax] -
                     rwork[iv2tsn + imax - 1] * B12E[imax - 1];
        B12E[imax - 1] = temp;
        temp = rwork[iv2tcs + imax - 1] * B22E[imax - 1] +
               rwork[iv2tsn + imax - 1] * B22D[imax];
        B22D[imax] = rwork[iv2tcs + imax - 1] * B22D[imax] -
                     rwork[iv2tsn + imax - 1] * B22E[imax - 1];
        B22E[imax - 1] = temp;

        if (wantu1) {
            if (colmajor) {
                clasr("R", "V", "F", p, imax - imin + 1,
                      &rwork[iu1cs + imin], &rwork[iu1sn + imin],
                      &U1[0 + imin * ldu1], ldu1);
            } else {
                clasr("L", "V", "F", imax - imin + 1, p,
                      &rwork[iu1cs + imin], &rwork[iu1sn + imin],
                      &U1[imin + 0 * ldu1], ldu1);
            }
        }
        if (wantu2) {
            if (colmajor) {
                clasr("R", "V", "F", m - p, imax - imin + 1,
                      &rwork[iu2cs + imin], &rwork[iu2sn + imin],
                      &U2[0 + imin * ldu2], ldu2);
            } else {
                clasr("L", "V", "F", imax - imin + 1, m - p,
                      &rwork[iu2cs + imin], &rwork[iu2sn + imin],
                      &U2[imin + 0 * ldu2], ldu2);
            }
        }
        if (wantv1t) {
            if (colmajor) {
                clasr("L", "V", "F", imax - imin + 1, q,
                      &rwork[iv1tcs + imin], &rwork[iv1tsn + imin],
                      &V1T[imin + 0 * ldv1t], ldv1t);
            } else {
                clasr("R", "V", "F", q, imax - imin + 1,
                      &rwork[iv1tcs + imin], &rwork[iv1tsn + imin],
                      &V1T[0 + imin * ldv1t], ldv1t);
            }
        }
        if (wantv2t) {
            if (colmajor) {
                clasr("L", "V", "F", imax - imin + 1, m - q,
                      &rwork[iv2tcs + imin], &rwork[iv2tsn + imin],
                      &V2T[imin + 0 * ldv2t], ldv2t);
            } else {
                clasr("R", "V", "F", m - q, imax - imin + 1,
                      &rwork[iv2tcs + imin], &rwork[iv2tsn + imin],
                      &V2T[0 + imin * ldv2t], ldv2t);
            }
        }

        if (B11E[imax - 1] + B21E[imax - 1] > 0) {
            B11D[imax] = -B11D[imax];
            B21D[imax] = -B21D[imax];
            if (wantv1t) {
                if (colmajor) {
                    cblas_cscal(q, &negonecomplex, &V1T[imax + 0 * ldv1t], ldv1t);
                } else {
                    cblas_cscal(q, &negonecomplex, &V1T[0 + imax * ldv1t], 1);
                }
            }
        }

        x1 = cosf(phi[imax - 1]) * B11D[imax] +
             sinf(phi[imax - 1]) * B12E[imax - 1];
        y1 = cosf(phi[imax - 1]) * B21D[imax] +
             sinf(phi[imax - 1]) * B22E[imax - 1];

        theta[imax] = atan2f(fabsf(y1), fabsf(x1));

        if (B11D[imax] + B12E[imax - 1] < 0) {
            B12D[imax] = -B12D[imax];
            if (wantu1) {
                if (colmajor) {
                    cblas_cscal(p, &negonecomplex, &U1[0 + imax * ldu1], 1);
                } else {
                    cblas_cscal(p, &negonecomplex, &U1[imax + 0 * ldu1], ldu1);
                }
            }
        }
        if (B21D[imax] + B22E[imax - 1] > 0) {
            B22D[imax] = -B22D[imax];
            if (wantu2) {
                if (colmajor) {
                    cblas_cscal(m - p, &negonecomplex, &U2[0 + imax * ldu2], 1);
                } else {
                    cblas_cscal(m - p, &negonecomplex, &U2[imax + 0 * ldu2], ldu2);
                }
            }
        }

        if (B12D[imax] + B22D[imax] < 0) {
            if (wantv2t) {
                if (colmajor) {
                    cblas_cscal(m - q, &negonecomplex, &V2T[imax + 0 * ldv2t], ldv2t);
                } else {
                    cblas_cscal(m - q, &negonecomplex, &V2T[0 + imax * ldv2t], 1);
                }
            }
        }

        for (i = imin; i <= imax; i++) {
            if (theta[i] < thresh) {
                theta[i] = zero;
            } else if (theta[i] > piover2 - thresh) {
                theta[i] = piover2;
            }
        }
        for (i = imin; i < imax; i++) {
            if (phi[i] < thresh) {
                phi[i] = zero;
            } else if (phi[i] > piover2 - thresh) {
                phi[i] = piover2;
            }
        }

        if (imax > 0) {
            while (phi[imax - 1] == zero) {
                imax = imax - 1;
                if (imax <= 0) break;
            }
        }
        if (imin > imax - 1)
            imin = imax - 1;
        if (imin > 0) {
            while (phi[imin - 1] != zero) {
                imin = imin - 1;
                if (imin <= 0) break;
            }
        }

    }

    for (i = 0; i < q; i++) {

        mini = i;
        thetamin = theta[i];
        for (j = i + 1; j < q; j++) {
            if (theta[j] < thetamin) {
                mini = j;
                thetamin = theta[j];
            }
        }

        if (mini != i) {
            theta[mini] = theta[i];
            theta[i] = thetamin;
            if (colmajor) {
                if (wantu1)
                    cblas_cswap(p, &U1[0 + i * ldu1], 1, &U1[0 + mini * ldu1], 1);
                if (wantu2)
                    cblas_cswap(m - p, &U2[0 + i * ldu2], 1, &U2[0 + mini * ldu2], 1);
                if (wantv1t)
                    cblas_cswap(q, &V1T[i + 0 * ldv1t], ldv1t, &V1T[mini + 0 * ldv1t], ldv1t);
                if (wantv2t)
                    cblas_cswap(m - q, &V2T[i + 0 * ldv2t], ldv2t, &V2T[mini + 0 * ldv2t], ldv2t);
            } else {
                if (wantu1)
                    cblas_cswap(p, &U1[i + 0 * ldu1], ldu1, &U1[mini + 0 * ldu1], ldu1);
                if (wantu2)
                    cblas_cswap(m - p, &U2[i + 0 * ldu2], ldu2, &U2[mini + 0 * ldu2], ldu2);
                if (wantv1t)
                    cblas_cswap(q, &V1T[0 + i * ldv1t], 1, &V1T[0 + mini * ldv1t], 1);
                if (wantv2t)
                    cblas_cswap(m - q, &V2T[0 + i * ldv2t], 1, &V2T[0 + mini * ldv2t], 1);
            }
        }

    }
}
