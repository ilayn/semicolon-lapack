/**
 * @file dlasd5.c
 * @brief DLASD5 computes the square root of the i-th eigenvalue of a positive
 *        symmetric rank-one modification of a 2-by-2 diagonal matrix. Used by
 *        DBDSDC.
 */

#include "semicolon_lapack_double.h"
#include <math.h>

static const f64 ZERO = 0.0;
static const f64 ONE = 1.0;
static const f64 TWO = 2.0;
static const f64 THREE = 3.0;
static const f64 FOUR = 4.0;

/**
 * This subroutine computes the square root of the `i`-th eigenvalue
 * of a positive symmetric rank-one modification of a 2-by-2 diagonal
 * matrix
 * @rst
 * .. code-block:: text
 *
 *     diag( D ) * diag( D ) +  RHO * Z * transpose(Z) .
 * @endrst
 * The diagonal entries in the array `D` are assumed to satisfy
 * @rst
 * .. code-block:: text
 *
 *     0 <= D[i] < D[j]  for  i < j .
 * @endrst
 * We also assume `rho > 0` and that the Euclidean norm of the vector
 * `Z` is one.
 *
 * @param[in]     i       The index of the eigenvalue to be computed.  `i=0` or `i=1`.
 * @param[in]     D       Array of dimension (2).
 *                        The original eigenvalues.  We assume `0 <= D[0] < D[1]`.
 * @param[in]     Z       Array of dimension (2).
 *                        The components of the updating vector.
 * @param[out]    delta   Array of dimension (2).
 *                        `delta[j]` contains (`D[j] - sigma_i`).
 *                        The vector `delta` contains the information necessary
 *                        to construct the eigenvectors.
 * @param[in]     rho     The scalar in the symmetric updating formula.
 * @param[out]    dsigma  The computed sigma_i, the `i`-th updated eigenvalue.
 * @param[out]    work    Array of dimension (2).
 *                        `work[j]` contains (`D[j] + sigma_i`).
 */
void dlasd5(const INT i, const f64* restrict D, const f64* restrict Z,
            f64* restrict delta, const f64 rho, f64* dsigma,
            f64* restrict work)
{
    f64 b, c, del, delsq, tau, w;

    del = D[1] - D[0];
    delsq = del * (D[1] + D[0]);

    if (i == 0) {
        w = ONE + FOUR * rho * (Z[1] * Z[1] / (D[0] + THREE * D[1]) -
                                Z[0] * Z[0] / (THREE * D[0] + D[1])) / del;

        if (w > ZERO) {
            b = delsq + rho * (Z[0] * Z[0] + Z[1] * Z[1]);
            c = rho * Z[0] * Z[0] * delsq;

            /* b > 0, always
             * The following tau is dsigma * dsigma - D[0] * D[0] */
            tau = TWO * c / (b + sqrt(fabs(b * b - FOUR * c)));

            /* The following tau is dsigma - D[0] */
            tau = tau / (D[0] + sqrt(D[0] * D[0] + tau));
            *dsigma = D[0] + tau;
            delta[0] = -tau;
            delta[1] = del - tau;
            work[0] = TWO * D[0] + tau;
            work[1] = (D[0] + tau) + D[1];
        } else {
            b = -delsq + rho * (Z[0] * Z[0] + Z[1] * Z[1]);
            c = rho * Z[1] * Z[1] * delsq;

            /* The following tau is dsigma * dsigma - D[1] * D[1] */
            if (b > ZERO) {
                tau = -TWO * c / (b + sqrt(b * b + FOUR * c));
            } else {
                tau = (b - sqrt(b * b + FOUR * c)) / TWO;
            }

            /* The following tau is dsigma - D[1] */
            tau = tau / (D[1] + sqrt(fabs(D[1] * D[1] + tau)));
            *dsigma = D[1] + tau;
            delta[0] = -(del + tau);
            delta[1] = -tau;
            work[0] = D[0] + tau + D[1];
            work[1] = TWO * D[1] + tau;
        }
    } else {
        /* Now i == 1 */
        b = -delsq + rho * (Z[0] * Z[0] + Z[1] * Z[1]);
        c = rho * Z[1] * Z[1] * delsq;

        /* The following tau is dsigma * dsigma - D[1] * D[1] */
        if (b > ZERO) {
            tau = (b + sqrt(b * b + FOUR * c)) / TWO;
        } else {
            tau = TWO * c / (-b + sqrt(b * b + FOUR * c));
        }

        /* The following tau is dsigma - D[1] */
        tau = tau / (D[1] + sqrt(D[1] * D[1] + tau));
        *dsigma = D[1] + tau;
        delta[0] = -(del + tau);
        delta[1] = -tau;
        work[0] = D[0] + tau + D[1];
        work[1] = TWO * D[1] + tau;
    }
}
