/**
 * @file clctes.c
 * @brief CLCTES returns .TRUE. if the eigenvalue Z/D has negative real part.
 */

#include <complex.h>
#include <math.h>
#include "verify.h"

INT clctes(const c64* z, const c64* d)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    if (crealf(*d) == ZERO && cimagf(*d) == ZERO) {
        return (crealf(*z) < ZERO);
    } else {
        if (crealf(*z) == ZERO || crealf(*d) == ZERO) {
            return (copysignf(ONE, cimagf(*z)) !=
                    copysignf(ONE, cimagf(*d)));
        } else if (cimagf(*z) == ZERO || cimagf(*d) == ZERO) {
            return (copysignf(ONE, crealf(*z)) !=
                    copysignf(ONE, crealf(*d)));
        } else {
            f32 zmax = (fabsf(crealf(*z)) > fabsf(cimagf(*z))) ? fabsf(crealf(*z)) : fabsf(cimagf(*z));
            return ((crealf(*z) / zmax) * crealf(*d) +
                    (cimagf(*z) / zmax) * cimagf(*d) < ZERO);
        }
    }
}

/**
 * CLCTSM returns .TRUE. if the eigenvalue Z/D is to be selected
 * (specifically, in this subroutine, if the real part of Z is
 * negative, D is nonzero (the eigenvalue is finite) and Z or D is far
 * outside the range [sqrt(safe minimum), 1/sqrt(safe minimum)] that a
 * well scaled problem lies in), and otherwise it returns .FALSE..
 *
 * Unlike CLCTES, whose choice depends only on signs, this choice
 * depends on the magnitudes of Z and D. It is used by the test
 * routines CDRGES and CDRGES3 to test that CGGES and CGGES3 pass
 * the selection function the eigenvalues in the units of the input
 * matrices when they have scaled the matrices.
 *
 * @param[in] z  The numerator part of a complex eigenvalue Z/D.
 * @param[in] d  The denominator part of a complex eigenvalue Z/D.
 */
INT clctsm(const c64* z, const c64* d)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    f32 big, dabs1, small, zabs1;

    small = sqrtf(slamch("S"));
    big = ONE / small;
    zabs1 = fabsf(crealf(*z)) + fabsf(cimagf(*z));
    dabs1 = fabsf(crealf(*d)) + fabsf(cimagf(*d));

    return (crealf(*z) < ZERO) && (dabs1 > ZERO) &&
           (zabs1 > big || dabs1 > big ||
            (zabs1 > ZERO && zabs1 < small) ||
            (dabs1 > ZERO && dabs1 < small));
}
