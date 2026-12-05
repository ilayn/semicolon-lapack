/**
 * @file claev2.c
 * @brief CLAEV2 computes the eigenvalues and eigenvectors of a 2-by-2
 *        Hermitian matrix.
 */

#include <complex.h>
#include <math.h>
#include "semicolon_lapack_complex_single.h"

/**
 * CLAEV2 computes the eigendecomposition of a 2-by-2 Hermitian matrix
 * @rst
 * .. code-block:: text
 *
 *     [  A         B  ]
 *     [  CONJG(B)  C  ].
 * @endrst
 * On return, `rt1` is the eigenvalue of larger absolute value, `rt2` is the
 * eigenvalue of smaller absolute value, and (`cs1`,`sn1`) is the unit right
 * eigenvector for `rt1`, giving the decomposition
 * @rst
 * .. code-block:: text
 *
 *     [ CS1  CONJG(SN1) ] [    A     B ] [ CS1 -CONJG(SN1) ] = [ RT1  0  ]
 *     [-SN1     CS1     ] [ CONJG(B) C ] [ SN1     CS1     ]   [  0  RT2 ].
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
void claev2(const c64 a, const c64 b,
            const c64 c, f32* rt1, f32* rt2,
            f32* cs1, c64* sn1)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    f32 t;
    c64 w;

    if (cabsf(b) == ZERO) {
        w = CMPLXF(ONE, 0.0f);
    } else {
        w = conjf(b) / cabsf(b);
    }
    slaev2(crealf(a), cabsf(b), crealf(c), rt1, rt2, cs1, &t);
    *sn1 = w * t;
}
