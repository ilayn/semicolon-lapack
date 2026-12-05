/**
 * @file slagts.c
 * @brief SLAGTS solves (T - lambda*I)*x = y or (T - lambda*I)**T*x = y.
 */

#include <math.h>
#include <float.h>
#include "semicolon_lapack_single.h"

/**
 * SLAGTS may be used to solve one of the systems of equations
 * @rst
 * .. code-block:: text
 *
 *     (T - lambda*I)*x = y   or   (T - lambda*I)**T*x = y,
 * @endrst
 * where T is an n by n tridiagonal matrix, for x, following the
 * factorization of (T - lambda*I) as
 * @rst
 * .. code-block:: text
 *
 *     (T - lambda*I) = P*L*U ,
 * @endrst
 * by routine SLAGTF. The choice of equation to be solved is
 * controlled by the argument `job`, and in each case there is an option
 * to perturb zero or very small diagonal elements of U, this option
 * being intended for use in applications such as inverse iteration.
 *
 * @param[in]     job   Specifies the job to be performed by SLAGTS as follows:
 *                      - `1`: The equations `(T - lambda*I)x = y` are to be
 *                        solved, but diagonal elements of U are not to be
 *                        perturbed.
 *                      - `-1`: The equations `(T - lambda*I)x = y` are to be
 *                        solved and, if overflow would otherwise occur, the
 *                        diagonal elements of U are to be perturbed. See
 *                        argument `tol` below.
 *                      - `2`: The equations `(T - lambda*I)**Tx = y` are to be
 *                        solved, but diagonal elements of U are not to be
 *                        perturbed.
 *                      - `-2`: The equations `(T - lambda*I)**Tx = y` are to be
 *                        solved and, if overflow would otherwise occur, the
 *                        diagonal elements of U are to be perturbed. See
 *                        argument `tol` below.
 * @param[in]     n     The order of the matrix T. `n>=0`.
 * @param[in]     A     Array of dimension (`n`).
 *                      On entry, `A` must contain the diagonal elements of U as
 *                      returned from SLAGTF.
 * @param[in]     B     Array of dimension (`n-1`).
 *                      On entry, `B` must contain the first super-diagonal
 *                      elements of U as returned from SLAGTF.
 * @param[in]     C     Array of dimension (`n-1`).
 *                      On entry, `C` must contain the sub-diagonal elements of
 *                      L as returned from SLAGTF.
 * @param[in]     D     Array of dimension (`n-2`).
 *                      On entry, `D` must contain the second super-diagonal
 *                      elements of U as returned from SLAGTF.
 * @param[in]     in    Array of dimension (`n`).
 *                      On entry, `in` must contain details of the matrix P as
 *                      returned from SLAGTF.
 * @param[in,out] Y     Array of dimension (`n`).
 *                      On entry, the right hand side vector y.
 *                      On exit, `Y` is overwritten by the solution vector x.
 * @param[in,out] tol   On entry, with `job<0`, `tol` should be the minimum
 *                      perturbation to be made to very small diagonal elements
 *                      of U. `tol` should normally be chosen as about
 *                      eps*norm(U), where eps is the relative machine
 *                      precision, but if `tol` is supplied as non-positive,
 *                      then it is reset to eps*max( abs( u(i,j) ) ).
 *                      If `job>0` then `tol` is not referenced.
 *                      On exit, `tol` is changed as described above, only if
 *                      `tol` is non-positive on entry. Otherwise `tol` is
 *                      unchanged.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                      - `info>0`: overflow would occur when computing the
 *                        info(th) element of the solution vector x. This can
 *                        only occur when `job` is supplied as positive and
 *                        either means that a diagonal element of U is very
 *                        small, or that the elements of the right-hand side
 *                        vector y are very large.
 */
void slagts(
    const INT job,
    const INT n,
    const f32* restrict A,
    const f32* restrict B,
    const f32* restrict C,
    const f32* restrict D,
    const INT* restrict in,
    f32* restrict Y,
    f32* tol,
    INT* info)
{
    INT k;
    INT absjob;
    f32 absak, ak, bignum, eps, pert, sfmin, temp;

    *info = 0;
    absjob = job < 0 ? -job : job;
    if ((absjob > 2) || (job == 0)) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    }
    if (*info != 0) {
        xerbla("SLAGTS", -(*info));
        return;
    }

    if (n == 0) {
        return;
    }

    eps = slamch("E");
    sfmin = FLT_MIN;
    bignum = 1.0f / sfmin;

    if (job < 0) {
        if (*tol <= 0.0f) {
            *tol = fabsf(A[0]);
            if (n > 1) {
                *tol = (*tol > fabsf(A[1])) ? *tol : fabsf(A[1]);
                *tol = (*tol > fabsf(B[0])) ? *tol : fabsf(B[0]);
            }
            for (k = 2; k < n; k++) {
                *tol = (*tol > fabsf(A[k])) ? *tol : fabsf(A[k]);
                *tol = (*tol > fabsf(B[k - 1])) ? *tol : fabsf(B[k - 1]);
                *tol = (*tol > fabsf(D[k - 2])) ? *tol : fabsf(D[k - 2]);
            }
            *tol = (*tol) * eps;
            if (*tol == 0.0f) {
                *tol = eps;
            }
        }
    }

    if (absjob == 1) {
        for (k = 1; k < n; k++) {
            if (in[k - 1] == 0) {
                Y[k] = Y[k] - C[k - 1] * Y[k - 1];
            } else {
                temp = Y[k - 1];
                Y[k - 1] = Y[k];
                Y[k] = temp - C[k - 1] * Y[k];
            }
        }

        if (job == 1) {
            for (k = n - 1; k >= 0; k--) {
                if (k <= n - 3) {
                    temp = Y[k] - B[k] * Y[k + 1] - D[k] * Y[k + 2];
                } else if (k == n - 2) {
                    temp = Y[k] - B[k] * Y[k + 1];
                } else {
                    temp = Y[k];
                }
                ak = A[k];
                absak = fabsf(ak);
                if (absak < 1.0f) {
                    if (absak < sfmin) {
                        if (absak == 0.0f || fabsf(temp) * sfmin > absak) {
                            *info = k + 1;
                            return;
                        } else {
                            temp = temp * bignum;
                            ak = ak * bignum;
                        }
                    } else if (fabsf(temp) > absak * bignum) {
                        *info = k + 1;
                        return;
                    }
                }
                Y[k] = temp / ak;
            }
        } else {
            for (k = n - 1; k >= 0; k--) {
                if (k <= n - 3) {
                    temp = Y[k] - B[k] * Y[k + 1] - D[k] * Y[k + 2];
                } else if (k == n - 2) {
                    temp = Y[k] - B[k] * Y[k + 1];
                } else {
                    temp = Y[k];
                }
                ak = A[k];
                pert = copysignf(*tol, ak);
                for (;;) {
                    absak = fabsf(ak);
                    if (absak < 1.0f) {
                        if (absak < sfmin) {
                            if (absak == 0.0f || fabsf(temp) * sfmin > absak) {
                                ak = ak + pert;
                                pert = 2.0f * pert;
                                continue;
                            } else {
                                temp = temp * bignum;
                                ak = ak * bignum;
                            }
                        } else if (fabsf(temp) > absak * bignum) {
                            ak = ak + pert;
                            pert = 2.0f * pert;
                            continue;
                        }
                    }
                    break;
                }
                Y[k] = temp / ak;
            }
        }
    } else {
        /* Come to here if  JOB = 2 or -2 */
        if (job == 2) {
            for (k = 0; k < n; k++) {
                if (k >= 2) {
                    temp = Y[k] - B[k - 1] * Y[k - 1] - D[k - 2] * Y[k - 2];
                } else if (k == 1) {
                    temp = Y[k] - B[k - 1] * Y[k - 1];
                } else {
                    temp = Y[k];
                }
                ak = A[k];
                absak = fabsf(ak);
                if (absak < 1.0f) {
                    if (absak < sfmin) {
                        if (absak == 0.0f || fabsf(temp) * sfmin > absak) {
                            *info = k + 1;
                            return;
                        } else {
                            temp = temp * bignum;
                            ak = ak * bignum;
                        }
                    } else if (fabsf(temp) > absak * bignum) {
                        *info = k + 1;
                        return;
                    }
                }
                Y[k] = temp / ak;
            }
        } else {
            for (k = 0; k < n; k++) {
                if (k >= 2) {
                    temp = Y[k] - B[k - 1] * Y[k - 1] - D[k - 2] * Y[k - 2];
                } else if (k == 1) {
                    temp = Y[k] - B[k - 1] * Y[k - 1];
                } else {
                    temp = Y[k];
                }
                ak = A[k];
                pert = copysignf(*tol, ak);
                for (;;) {
                    absak = fabsf(ak);
                    if (absak < 1.0f) {
                        if (absak < sfmin) {
                            if (absak == 0.0f || fabsf(temp) * sfmin > absak) {
                                ak = ak + pert;
                                pert = 2.0f * pert;
                                continue;
                            } else {
                                temp = temp * bignum;
                                ak = ak * bignum;
                            }
                        } else if (fabsf(temp) > absak * bignum) {
                            ak = ak + pert;
                            pert = 2.0f * pert;
                            continue;
                        }
                    }
                    break;
                }
                Y[k] = temp / ak;
            }
        }

        for (k = n - 1; k >= 1; k--) {
            if (in[k - 1] == 0) {
                Y[k - 1] = Y[k - 1] - C[k - 1] * Y[k];
            } else {
                temp = Y[k - 1];
                Y[k - 1] = Y[k];
                Y[k] = temp - C[k - 1] * Y[k];
            }
        }
    }
}
