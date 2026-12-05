/**
 * @file slacon.c
 * @brief SLACON estimates the 1-norm of a square matrix, using reverse communication.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SLACON estimates the 1-norm of a square, real matrix A.
 * Reverse communication is used for evaluating matrix-vector products.
 *
 * @param[in]     n     The order of the matrix. `n>=1`.
 * @param[out]    V     Array of dimension (`n`).
 *                      On the final return, V = A*W, where
 *                      `est = norm(V)/norm(W)` (W is not returned).
 * @param[in,out] X     Array of dimension (`n`).
 *                      On an intermediate return, X should be overwritten by
 *                      @rst
 *                      .. code-block:: text
 *
 *                          A * X,     if kase=1,
 *                          A**T * X,  if kase=2,
 *                      @endrst
 *                      and SLACON must be re-called with all the other
 *                      parameters unchanged.
 * @param[out]    ISGN  Array of dimension (`n`).
 * @param[in,out] est   On entry with `kase=1` or `2` and `jump=3`, `est`
 *                      should be unchanged from the previous call to SLACON.
 *                      On exit, `est` is an estimate (a lower bound) for norm(A).
 * @param[in,out] kase  On the initial call to SLACON, `kase` should be 0.
 *                      On an intermediate return, `kase` will be 1 or 2,
 *                      indicating whether X should be overwritten by A * X or
 *                      A**T * X.
 *                      On the final return from SLACON, `kase` will again be 0.
 *
 * @par References:
 * @rst
 * N.J. Higham, "FORTRAN codes for estimating the one-norm of
 * a real or complex matrix, with applications to condition estimation",
 * ACM Trans. Math. Soft., vol. 14, no. 4, pp. 381-396, December 1988.
 * @endrst
 */
void slacon(
    const INT n,
    f32* restrict V,
    f32* restrict X,
    INT* restrict ISGN,
    f32* est,
    INT* kase)
{
    static const INT ITMAX = 5;
    const f32 zero = 0.0f;
    const f32 one = 1.0f;
    const f32 two = 2.0f;

    static INT i, iter, j, jlast, jump;
    static f32 altsgn, estold, temp;

    if (*kase == 0) {
        for (i = 0; i < n; i++) {
            X[i] = one / (f32)n;
        }
        *kase = 1;
        jump = 1;
        return;
    }

    switch (jump) {
    case 1:
        goto L20;
    case 2:
        goto L40;
    case 3:
        goto L70;
    case 4:
        goto L110;
    case 5:
        goto L140;
    }

L20:
    if (n == 1) {
        V[0] = X[0];
        *est = fabsf(V[0]);
        goto L150;
    }
    *est = cblas_sasum(n, X, 1);

    for (i = 0; i < n; i++) {
        X[i] = copysignf(one, X[i]);
        ISGN[i] = (INT)(X[i] + 0.5f);
        if (X[i] < zero) ISGN[i] = (INT)(X[i] - 0.5f);
    }
    *kase = 2;
    jump = 2;
    return;

L40:
    j = cblas_isamax(n, X, 1);
    iter = 2;

L50:
    for (i = 0; i < n; i++) {
        X[i] = zero;
    }
    X[j] = one;
    *kase = 1;
    jump = 3;
    return;

L70:
    cblas_scopy(n, X, 1, V, 1);
    estold = *est;
    *est = cblas_sasum(n, V, 1);
    for (i = 0; i < n; i++) {
        INT new_sgn = (INT)copysignf(one, X[i]);
        if (new_sgn != ISGN[i]) {
            goto L90;
        }
    }
    goto L120;

L90:
    if (*est <= estold) {
        goto L120;
    }

    for (i = 0; i < n; i++) {
        X[i] = copysignf(one, X[i]);
        ISGN[i] = (INT)(X[i] + 0.5f);
        if (X[i] < zero) ISGN[i] = (INT)(X[i] - 0.5f);
    }
    *kase = 2;
    jump = 4;
    return;

L110:
    jlast = j;
    j = cblas_isamax(n, X, 1);
    if ((X[jlast] != fabsf(X[j])) && (iter < ITMAX)) {
        iter = iter + 1;
        goto L50;
    }

L120:
    altsgn = one;
    for (i = 0; i < n; i++) {
        X[i] = altsgn * (one + (f32)i / (f32)(n - 1));
        altsgn = -altsgn;
    }
    *kase = 1;
    jump = 5;
    return;

L140:
    temp = two * (cblas_sasum(n, X, 1) / (f32)(3 * n));
    if (temp > *est) {
        cblas_scopy(n, X, 1, V, 1);
        *est = temp;
    }

L150:
    *kase = 0;
}
