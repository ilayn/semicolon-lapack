/**
 * @file cla_gbamv.c
 * @brief CLA_GBAMV performs a matrix-vector operation to calculate error bounds.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CLA_GBAMV performs one of the matrix-vector operations
 * @rst
 * .. code-block:: text
 *
 *          y := alpha*abs(A)*abs(x) + beta*abs(y),
 *     or   y := alpha*abs(A)**T*abs(x) + beta*abs(y),
 * @endrst
 * where alpha and beta are scalars, x and y are vectors and A is an
 * m by n matrix.
 *
 * This function is primarily used in calculating error bounds.
 * To protect against underflow during evaluation, components in
 * the resulting vector are perturbed away from zero by (`n+1`)
 * times the underflow threshold. To prevent unnecessarily large
 * errors for block-structure embedded in general matrices,
 * "symbolically" zero components are not perturbed. A zero
 * entry is considered "symbolic" if all multiplications involved
 * in computing that entry have at least one zero multiplicand.
 *
 * @param[in]     trans  On entry, `trans` specifies the operation to be
 *                       performed as follows:
 *                       - `CblasNoTrans`: y := alpha*abs(A)*abs(x) + beta*abs(y)
 *                       - `CblasTrans`: y := alpha*abs(A**T)*abs(x) + beta*abs(y)
 *                       - `CblasConjTrans`: y := alpha*abs(A**T)*abs(x) + beta*abs(y)
 *                       .
 *                       Unchanged on exit.
 * @param[in]     m      On entry, `m` specifies the number of rows of the
 *                       matrix A. `m` must be at least zero.
 *                       Unchanged on exit.
 * @param[in]     n      On entry, `n` specifies the number of columns of the
 *                       matrix A. `n` must be at least zero.
 *                       Unchanged on exit.
 * @param[in]     kl     The number of subdiagonals within the band of A.
 *                       `0<=kl<=m-1`.
 * @param[in]     ku     The number of superdiagonals within the band of A.
 *                       `0<=ku<=n-1`.
 * @param[in]     alpha  On entry, `alpha` specifies the scalar alpha.
 *                       Unchanged on exit.
 * @param[in]     AB     Array of dimension (`ldab`, `n`).
 *                       The band matrix A, stored in rows 0 to `kl+ku`, so that
 *                       `AB[ku+i-j + j*ldab] = A(i,j)` for `max(0,j-ku)<=i<=min(m-1,j+kl)`.
 *                       Unchanged on exit.
 * @param[in]     ldab   On entry, `ldab` specifies the first dimension of AB as
 *                       declared in the calling (sub) program. `ldab` must be
 *                       at least `kl+ku+1`.
 *                       Unchanged on exit.
 * @param[in]     X      Array of dimension (`1 + (n-1)*abs(incx)`) when
 *                       `trans=CblasNoTrans` and at least
 *                       (`1 + (m-1)*abs(incx)`) otherwise.
 *                       Before entry, the incremented array X must contain the
 *                       vector x.
 *                       Unchanged on exit.
 * @param[in]     incx   On entry, `incx` specifies the increment for the
 *                       elements of X. `incx` must not be zero.
 *                       Unchanged on exit.
 * @param[in]     beta   On entry, `beta` specifies the scalar beta. When `beta`
 *                       is supplied as zero then Y need not be set on input.
 *                       Unchanged on exit.
 * @param[in,out] Y      Array of dimension (`1 + (m-1)*abs(incy)`) when
 *                       `trans=CblasNoTrans` and at least
 *                       (`1 + (n-1)*abs(incy)`) otherwise.
 *                       Before entry with `beta` non-zero, the incremented array
 *                       Y must contain the vector y. On exit, Y is overwritten
 *                       by the updated vector y.
 *                       If either `m` or `n` is zero, then Y is not referenced and
 *                       the function performs a quick return.
 * @param[in]     incy   On entry, `incy` specifies the increment for the
 *                       elements of Y. `incy` must not be zero.
 *                       Unchanged on exit.
 *                       Level 2 Blas routine.
 */
void cla_gbamv(const INT trans, const INT m, const INT n,
               const INT kl, const INT ku,
               const f32 alpha, const c64* restrict AB,
               const INT ldab, const c64* restrict X,
               const INT incx, const f32 beta,
               f32* restrict Y, const INT incy)
{
    const c64 CZERO = CMPLXF(0.0f, 0.0f);

    INT symb_zero;
    f32 temp, safe1;
    INT i, info, iy, j, jx, kx, ky, lenx, leny, kd, ke;

    info = 0;
    if (!(trans == CblasNoTrans || trans == CblasTrans || trans == CblasConjTrans)) {
        info = 1;
    } else if (m < 0) {
        info = 2;
    } else if (n < 0) {
        info = 3;
    } else if (kl < 0 || kl > m - 1) {
        info = 4;
    } else if (ku < 0 || ku > n - 1) {
        info = 5;
    } else if (ldab < kl + ku + 1) {
        info = 6;
    } else if (incx == 0) {
        info = 8;
    } else if (incy == 0) {
        info = 11;
    }
    if (info != 0) {
        xerbla("CLA_GBAMV ", info);
        return;
    }

    if ((m == 0) || (n == 0) ||
        ((alpha == 0.0f) && (beta == 1.0f))) {
        return;
    }

    if (trans == CblasNoTrans) {
        lenx = n;
        leny = m;
    } else {
        lenx = m;
        leny = n;
    }
    if (incx > 0) {
        kx = 0;
    } else {
        kx = -(lenx - 1) * incx;
    }
    if (incy > 0) {
        ky = 0;
    } else {
        ky = -(leny - 1) * incy;
    }

    safe1 = slamch("Safe minimum");
    safe1 = (n + 1) * safe1;

    kd = ku;
    ke = kl;
    iy = ky;
    if (incx == 1) {
        if (trans == CblasNoTrans) {
            for (i = 0; i < leny; i++) {
                if (beta == 0.0f) {
                    symb_zero = 1;
                    Y[iy] = 0.0f;
                } else if (Y[iy] == 0.0f) {
                    symb_zero = 1;
                } else {
                    symb_zero = 0;
                    Y[iy] = beta * fabsf(Y[iy]);
                }
                if (alpha != 0.0f) {
                    INT jmin = (i - kl > 0) ? i - kl : 0;
                    INT jmax = (i + ku < lenx - 1) ? i + ku : lenx - 1;
                    for (j = jmin; j <= jmax; j++) {
                        temp = cabs1f(AB[kd + i - j + j * ldab]);
                        symb_zero = symb_zero &&
                            (X[j] == CZERO || temp == 0.0f);

                        Y[iy] = Y[iy] + alpha * cabs1f(X[j]) * temp;
                    }
                }

                if (!symb_zero) {
                    Y[iy] = Y[iy] + copysignf(safe1, Y[iy]);
                }

                iy = iy + incy;
            }
        } else {
            for (i = 0; i < leny; i++) {
                if (beta == 0.0f) {
                    symb_zero = 1;
                    Y[iy] = 0.0f;
                } else if (Y[iy] == 0.0f) {
                    symb_zero = 1;
                } else {
                    symb_zero = 0;
                    Y[iy] = beta * fabsf(Y[iy]);
                }
                if (alpha != 0.0f) {
                    INT jmin = (i - kl > 0) ? i - kl : 0;
                    INT jmax = (i + ku < lenx - 1) ? i + ku : lenx - 1;
                    for (j = jmin; j <= jmax; j++) {
                        temp = cabs1f(AB[ke - i + j + i * ldab]);
                        symb_zero = symb_zero &&
                            (X[j] == CZERO || temp == 0.0f);

                        Y[iy] = Y[iy] + alpha * cabs1f(X[j]) * temp;
                    }
                }

                if (!symb_zero) {
                    Y[iy] = Y[iy] + copysignf(safe1, Y[iy]);
                }

                iy = iy + incy;
            }
        }
    } else {
        if (trans == CblasNoTrans) {
            for (i = 0; i < leny; i++) {
                if (beta == 0.0f) {
                    symb_zero = 1;
                    Y[iy] = 0.0f;
                } else if (Y[iy] == 0.0f) {
                    symb_zero = 1;
                } else {
                    symb_zero = 0;
                    Y[iy] = beta * fabsf(Y[iy]);
                }
                if (alpha != 0.0f) {
                    jx = kx;
                    INT jmin = (i - kl > 0) ? i - kl : 0;
                    INT jmax = (i + ku < lenx - 1) ? i + ku : lenx - 1;
                    for (j = jmin; j <= jmax; j++) {
                        temp = cabs1f(AB[kd + i - j + j * ldab]);
                        symb_zero = symb_zero &&
                            (X[jx] == CZERO || temp == 0.0f);

                        Y[iy] = Y[iy] + alpha * cabs1f(X[jx]) * temp;
                        jx = jx + incx;
                    }
                }

                if (!symb_zero) {
                    Y[iy] = Y[iy] + copysignf(safe1, Y[iy]);
                }

                iy = iy + incy;
            }
        } else {
            for (i = 0; i < leny; i++) {
                if (beta == 0.0f) {
                    symb_zero = 1;
                    Y[iy] = 0.0f;
                } else if (Y[iy] == 0.0f) {
                    symb_zero = 1;
                } else {
                    symb_zero = 0;
                    Y[iy] = beta * fabsf(Y[iy]);
                }
                if (alpha != 0.0f) {
                    jx = kx;
                    INT jmin = (i - kl > 0) ? i - kl : 0;
                    INT jmax = (i + ku < lenx - 1) ? i + ku : lenx - 1;
                    for (j = jmin; j <= jmax; j++) {
                        temp = cabs1f(AB[ke - i + j + i * ldab]);
                        symb_zero = symb_zero &&
                            (X[jx] == CZERO || temp == 0.0f);

                        Y[iy] = Y[iy] + alpha * cabs1f(X[jx]) * temp;
                        jx = jx + incx;
                    }
                }

                if (!symb_zero) {
                    Y[iy] = Y[iy] + copysignf(safe1, Y[iy]);
                }

                iy = iy + incy;
            }
        }
    }
}
