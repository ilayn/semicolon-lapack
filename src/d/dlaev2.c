/**
 * @file dlaev2.c
 * @brief DLAEV2 computes the eigendecomposition of a 2-by-2 symmetric matrix.
 */

#include <math.h>
#include "semicolon_lapack_double.h"

/**
 * DLAEV2 computes the eigendecomposition of a 2-by-2 symmetric matrix
 * @rst
 * .. code-block:: text
 *
 *     [  A   B  ]
 *     [  B   C  ].
 * @endrst
 * On return, `rt1` is the eigenvalue of larger absolute value, `rt2` is the
 * eigenvalue of smaller absolute value, and (`cs1`,`sn1`) is the unit right
 * eigenvector for `rt1`, giving the decomposition
 * @rst
 * .. code-block:: text
 *
 *     [ CS1  SN1 ] [  A   B  ] [ CS1 -SN1 ]  =  [ RT1  0  ]
 *     [-SN1  CS1 ] [  B   C  ] [ SN1  CS1 ]     [  0  RT2 ].
 * @endrst
 *
 * @param[in]  a    The (1,1) element of the 2-by-2 matrix.
 * @param[in]  b    The (1,2) element and the conjugate of the (2,1) element
 *                  of the 2-by-2 matrix.
 * @param[in]  c    The (2,2) element of the 2-by-2 matrix.
 * @param[out] rt1  The eigenvalue of larger absolute value.
 * @param[out] rt2  The eigenvalue of smaller absolute value.
 * @param[out] cs1  The vector (`cs1`, `sn1`) is a unit right eigenvector for `rt1`.
 * @param[out] sn1  The vector (`cs1`, `sn1`) is a unit right eigenvector for `rt1`.
 *
 * @par Further Details:
 * @rst
 * ``rt1`` is accurate to a few ulps barring over/underflow.
 *
 * ``rt2`` may be inaccurate if there is massive cancellation in the
 * determinant A*C-B*B; higher precision or correctly rounded or
 * correctly truncated arithmetic would be needed to compute ``rt2``
 * accurately in all cases.
 *
 * ``cs1`` and ``sn1`` are accurate to a few ulps barring over/underflow.
 *
 * Overflow is possible only if ``rt1`` is within a factor of 5 of overflow.
 * Underflow is harmless if the input data is 0 or exceeds
 *
 * .. code-block:: text
 *
 *     underflow_threshold / macheps.
 * @endrst
 */
void dlaev2(const f64 a, const f64 b, const f64 c,
            f64* rt1, f64* rt2, f64* cs1, f64* sn1)
{
    INT sgn1, sgn2;
    f64 sm, df, adf, tb, ab, rt;
    f64 acmx, acmn;
    f64 cs, acs, ct, tn;

    /* Compute the eigenvalues */
    sm = a + c;
    df = a - c;
    adf = fabs(df);
    tb = b + b;
    ab = fabs(tb);

    if (fabs(a) > fabs(c)) {
        acmx = a;
        acmn = c;
    } else {
        acmx = c;
        acmn = a;
    }

    if (adf > ab) {
        rt = adf * sqrt(1.0 + (ab / adf) * (ab / adf));
    } else if (adf < ab) {
        rt = ab * sqrt(1.0 + (adf / ab) * (adf / ab));
    } else if (adf == ab) {
        /* Includes case AB=ADF=0 */
        rt = ab * sqrt(2.0);
    } else {
        /* ADF or AB is a NaN; propagate it instead of returning
         * finite eigenvalues for a matrix that contains a NaN. */
        rt = adf + ab;
    }

    if (sm < 0.0) {
        *rt1 = 0.5 * (sm - rt);
        sgn1 = -1;

        /* Order of execution important.
         * To get fully accurate smaller eigenvalue,
         * next line needs to be executed in higher precision. */
        *rt2 = (acmx / (*rt1)) * acmn - (b / (*rt1)) * b;
    } else if (sm > 0.0) {
        *rt1 = 0.5 * (sm + rt);
        sgn1 = 1;

        /* Order of execution important.
         * To get fully accurate smaller eigenvalue,
         * next line needs to be executed in higher precision. */
        *rt2 = (acmx / (*rt1)) * acmn - (b / (*rt1)) * b;
    } else {
        /* Includes case RT1 = RT2 = 0 */
        *rt1 = 0.5 * rt;
        *rt2 = -0.5 * rt;
        sgn1 = 1;
    }

    /* Compute the eigenvector */
    if (df >= 0.0) {
        cs = df + rt;
        sgn2 = 1;
    } else {
        cs = df - rt;
        sgn2 = -1;
    }
    acs = fabs(cs);

    if (acs > ab) {
        ct = -tb / cs;
        *sn1 = 1.0 / sqrt(1.0 + ct * ct);
        *cs1 = ct * (*sn1);
    } else {
        if (ab == 0.0) {
            *cs1 = 1.0;
            *sn1 = 0.0;
        } else {
            tn = -cs / tb;
            *cs1 = 1.0 / sqrt(1.0 + tn * tn);
            *sn1 = tn * (*cs1);
        }
    }

    if (sgn1 == sgn2) {
        tn = *cs1;
        *cs1 = -(*sn1);
        *sn1 = tn;
    }
}
