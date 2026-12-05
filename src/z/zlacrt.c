/**
 * @file zlacrt.c
 * @brief ZLACRT performs a linear transformation of a pair of complex vectors.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>

/**
 * ZLACRT performs the operation
 * @rst
 * .. code-block:: text
 *
 *     (  c  s )( x )  ==> ( x )
 *     ( -s  c )( y )      ( y )
 * @endrst
 * where c and s are complex and the vectors x and y are complex.
 *
 * @param[in]     n     The number of elements in the vectors `cx` and `cy`.
 * @param[in,out] cx    Array of dimension (`n`).
 *                      On input, the vector x.
 *                      On output, `cx` is overwritten with c*x + s*y.
 * @param[in]     incx  The increment between successive values of `cx`. `incx!=0`.
 * @param[in,out] cy    Array of dimension (`n`).
 *                      On input, the vector y.
 *                      On output, `cy` is overwritten with -s*x + c*y.
 * @param[in]     incy  The increment between successive values of `cy`. `incy!=0`.
 * @param[in]     c
 * @param[in]     s     `c` and `s` define the matrix
 *                      @rst
 *                      .. code-block:: text
 *
 *                          [  C   S  ].
 *                          [ -S   C  ]
 *                      @endrst
 */
void zlacrt(
    const INT n,
    c128* restrict cx,
    const INT incx,
    c128* restrict cy,
    const INT incy,
    const c128 c,
    const c128 s)
{
    INT i, ix, iy;
    c128 ctemp;

    if (n <= 0) {
        return;
    }

    if (incx == 1 && incy == 1) {
        // Code for both increments equal to 1
        for (i = 0; i < n; i++) {
            ctemp = c * cx[i] + s * cy[i];
            cy[i] = c * cy[i] - s * cx[i];
            cx[i] = ctemp;
        }
        return;
    }

    // Code for unequal increments or equal increments not equal to 1
    ix = 0;
    iy = 0;
    if (incx < 0) {
        ix = (-n + 1) * incx;
    }
    if (incy < 0) {
        iy = (-n + 1) * incy;
    }
    for (i = 0; i < n; i++) {
        ctemp = c * cx[ix] + s * cy[iy];
        cy[iy] = c * cy[iy] - s * cx[ix];
        cx[ix] = ctemp;
        ix += incx;
        iy += incy;
    }
}
