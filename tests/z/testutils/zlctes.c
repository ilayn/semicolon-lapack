/**
 * @file zlctes.c
 * @brief ZLCTES returns .TRUE. if the eigenvalue Z/D has negative real part.
 */

#include <complex.h>
#include <math.h>
#include "verify.h"

INT zlctes(const c128* z, const c128* d)
{
    const f64 ZERO = 0.0;
    const f64 ONE = 1.0;

    if (creal(*d) == ZERO && cimag(*d) == ZERO) {
        return (creal(*z) < ZERO);
    } else {
        if (creal(*z) == ZERO || creal(*d) == ZERO) {
            return (copysign(ONE, cimag(*z)) !=
                    copysign(ONE, cimag(*d)));
        } else if (cimag(*z) == ZERO || cimag(*d) == ZERO) {
            return (copysign(ONE, creal(*z)) !=
                    copysign(ONE, creal(*d)));
        } else {
            f64 zmax = (fabs(creal(*z)) > fabs(cimag(*z))) ? fabs(creal(*z)) : fabs(cimag(*z));
            return ((creal(*z) / zmax) * creal(*d) +
                    (cimag(*z) / zmax) * cimag(*d) < ZERO);
        }
    }
}

/**
 * ZLCTSM returns .TRUE. if the eigenvalue Z/D is to be selected
 * (specifically, in this subroutine, if the real part of Z is
 * negative, D is nonzero (the eigenvalue is finite) and Z or D is far
 * outside the range [sqrt(safe minimum), 1/sqrt(safe minimum)] that a
 * well scaled problem lies in), and otherwise it returns .FALSE..
 *
 * Unlike ZLCTES, whose choice depends only on signs, this choice
 * depends on the magnitudes of Z and D. It is used by the test
 * routines ZDRGES and ZDRGES3 to test that ZGGES and ZGGES3 pass
 * the selection function the eigenvalues in the units of the input
 * matrices when they have scaled the matrices.
 *
 * @param[in] z  The numerator part of a complex eigenvalue Z/D.
 * @param[in] d  The denominator part of a complex eigenvalue Z/D.
 */
INT zlctsm(const c128* z, const c128* d)
{
    const f64 ZERO = 0.0;
    const f64 ONE = 1.0;

    f64 big, dabs1, small, zabs1;

    small = sqrt(dlamch("S"));
    big = ONE / small;
    zabs1 = fabs(creal(*z)) + fabs(cimag(*z));
    dabs1 = fabs(creal(*d)) + fabs(cimag(*d));

    return (creal(*z) < ZERO) && (dabs1 > ZERO) &&
           (zabs1 > big || dabs1 > big ||
            (zabs1 > ZERO && zabs1 < small) ||
            (dabs1 > ZERO && dabs1 < small));
}
