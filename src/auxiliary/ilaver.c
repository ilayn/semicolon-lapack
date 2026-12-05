/**
 * @file ilaver.c
 * @brief ILAVER returns the LAPACK version.
 */

 #include "semicolon_lapack_auxiliary.h"


/**
 * This subroutine returns the LAPACK version.
 *
 * @param[out]    major  Return the LAPACK major version.
 * @param[out]    minor  Return the LAPACK minor version from the major version.
 * @param[out]    patch  Return the LAPACK patch version from the minor version.
 */
void ilaver(INT* major, INT* minor, INT* patch)
{
    *major = 3;
    *minor = 12;
    *patch = 1;

    return;
}
