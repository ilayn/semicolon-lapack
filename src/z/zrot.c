/**
 * @file zrot.c
 * @brief ZROT applies a plane rotation with real cosine and complex sine
 *        to a pair of complex vectors.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>

/**
 * ZROT applies a plane rotation, where the cos (`c`) is real and the
 * sin (`s`) is complex, and the vectors `CX` and `CY` are complex.
 *
 * @param[in]     n     The number of elements in the vectors `CX` and `CY`.
 * @param[in,out] CX    Array of dimension (`n`).
 *                      On input, the vector X.
 *                      On output, `CX` is overwritten with C*X + S*Y.
 * @param[in]     incx  The increment between successive values of `CX`. `incx!=0`.
 * @param[in,out] CY    Array of dimension (`n`).
 *                      On input, the vector Y.
 *                      On output, `CY` is overwritten with -CONJG(S)*X + C*Y.
 * @param[in]     incy  The increment between successive values of `CY`. `incy!=0`.
 * @param[in]     c
 * @param[in]     s     `c` and `s` define a rotation
 *                      @rst
 *                      .. code-block:: text
 *
 *                          [  C          S  ]
 *                          [ -conjg(S)   C  ]
 *
 *                      where C*C + S*CONJG(S) = 1.0.
 *                      @endrst
 */
void zrot(const INT n, c128* restrict CX, const INT incx,
          c128* restrict CY, const INT incy,
          const f64 c, const c128 s)
{
    INT i, ix, iy;
    c128 stemp;

    if (n <= 0) return;

    if (incx == 1 && incy == 1) {
        /* Code for both increments equal to 1 */
        for (i = 0; i < n; i++) {
            stemp = c * CX[i] + s * CY[i];
            CY[i] = c * CY[i] - conj(s) * CX[i];
            CX[i] = stemp;
        }
    } else {
        /* Code for unequal increments or equal increments not equal to 1 */
        ix = 0;
        iy = 0;
        if (incx < 0) ix = (-n + 1) * incx;
        if (incy < 0) iy = (-n + 1) * incy;
        for (i = 0; i < n; i++) {
            stemp = c * CX[ix] + s * CY[iy];
            CY[iy] = c * CY[iy] - conj(s) * CX[ix];
            CX[ix] = stemp;
            ix += incx;
            iy += incy;
        }
    }
}
