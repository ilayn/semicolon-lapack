/**
 * @file slamch.c
 * @brief SLAMCH determines single precision machine parameters.
 */

#include <float.h>
#include <math.h>
#include "semicolon_lapack_single.h"

/**
 * SLAMCH determines single precision machine parameters.
 *
 * @param[in] cmach Specifies the value to be returned by SLAMCH:
 *                  - `'E'` or `'e'`: SLAMCH := eps
 *                  - `'S'` or `'s'`: SLAMCH := sfmin
 *                  - `'B'` or `'b'`: SLAMCH := base
 *                  - `'P'` or `'p'`: SLAMCH := eps*base
 *                  - `'N'` or `'n'`: SLAMCH := t
 *                  - `'R'` or `'r'`: SLAMCH := rnd
 *                  - `'M'` or `'m'`: SLAMCH := emin
 *                  - `'U'` or `'u'`: SLAMCH := rmin
 *                  - `'L'` or `'l'`: SLAMCH := emax
 *                  - `'O'` or `'o'`: SLAMCH := rmax
 *                  .
 *                  where
 *                  - eps = relative machine precision
 *                  - sfmin = safe minimum, such that `1/sfmin` does not overflow
 *                  - base = base of the machine
 *                  - prec = `eps*base`
 *                  - t = number of (base) digits in the mantissa
 *                  - rnd = 1.0 when rounding occurs in addition, 0.0 otherwise
 *                  - emin = minimum exponent before (gradual) underflow
 *                  - rmin = underflow threshold - `base**(emin-1)`
 *                  - emax = largest exponent before overflow
 *                  - rmax = overflow threshold - `(base**emax)*(1-eps)`
 *
 * @return The requested machine parameter.
 */
f32 slamch(const char* cmach)
{
    const f32 ONE = 1.0f;
    const f32 ZERO = 0.0f;

    f32 eps, sfmin, small, hugeval, rmach;

    // Assume rounding, not chopping. Always.
    eps = FLT_EPSILON * 0.5f;

    if (cmach[0] == 'E' || cmach[0] == 'e') {
        rmach = eps;
    } else if (cmach[0] == 'S' || cmach[0] == 's') {
        sfmin = FLT_MIN;
        hugeval = FLT_MAX;
        if (hugeval * sfmin <= ONE) {
            small = ONE / hugeval;
            // Use SMALL plus a bit, to avoid the possibility of rounding
            // causing overflow when computing 1/sfmin.
            sfmin = small * (ONE + eps);
        }
        rmach = sfmin;
    } else if (cmach[0] == 'B' || cmach[0] == 'b') {
        rmach = (f32)FLT_RADIX;
    } else if (cmach[0] == 'P' || cmach[0] == 'p') {
        rmach = eps * (f32)FLT_RADIX;
    } else if (cmach[0] == 'N' || cmach[0] == 'n') {
        rmach = (f32)FLT_MANT_DIG;
    } else if (cmach[0] == 'R' || cmach[0] == 'r') {
        rmach = ONE;
    } else if (cmach[0] == 'M' || cmach[0] == 'm') {
        rmach = (f32)FLT_MIN_EXP;
    } else if (cmach[0] == 'U' || cmach[0] == 'u') {
        rmach = FLT_MIN;
    } else if (cmach[0] == 'L' || cmach[0] == 'l') {
        rmach = (f32)FLT_MAX_EXP;
    } else if (cmach[0] == 'O' || cmach[0] == 'o') {
        rmach = FLT_MAX;
    } else {
        rmach = ZERO;
    }

    return rmach;
}
