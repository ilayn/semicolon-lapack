/**
 * @file slagtf.c
 * @brief SLAGTF factorizes (T - lambda*I) = P*L*U for a tridiagonal matrix T.
 */

#include <math.h>
#include <float.h>
#include "semicolon_lapack_single.h"

/**
 * SLAGTF factorizes the matrix (T - lambda*I), where T is an n by n
 * tridiagonal matrix and lambda is a scalar, as
 * @rst
 * .. code-block:: text
 *
 *     T - lambda*I = PLU,
 * @endrst
 * where P is a permutation matrix, L is a unit lower tridiagonal matrix
 * with at most one non-zero sub-diagonal elements per column and U is
 * an upper triangular matrix with at most two non-zero super-diagonal
 * elements per column.
 *
 * The factorization is obtained by Gaussian elimination with partial
 * pivoting and implicit row scaling.
 *
 * The parameter `lambda` is included in the routine so that SLAGTF may
 * be used, in conjunction with SLAGTS, to obtain eigenvectors of T by
 * inverse iteration.
 *
 * @param[in]     n       The order of the matrix T. `n>=0`.
 * @param[in,out] A       Array of dimension (`n`).
 *                        On entry, `A` must contain the diagonal elements of T.
 *                        On exit, `A` is overwritten by the n diagonal elements
 *                        of the upper triangular matrix U of the factorization
 *                        of T.
 * @param[in]     lambda  On entry, the scalar lambda.
 * @param[in,out] B       Array of dimension (`n-1`).
 *                        On entry, `B` must contain the (n-1) super-diagonal
 *                        elements of T.
 *                        On exit, `B` is overwritten by the (n-1) super-diagonal
 *                        elements of the matrix U of the factorization of T.
 * @param[in,out] C       Array of dimension (`n-1`).
 *                        On entry, `C` must contain the (n-1) sub-diagonal
 *                        elements of T.
 *                        On exit, `C` is overwritten by the (n-1) sub-diagonal
 *                        elements of the matrix L of the factorization of T.
 * @param[in]     tol     On entry, a relative tolerance used to indicate whether
 *                        or not the matrix (T - lambda*I) is nearly singular.
 *                        `tol` should normally be chosen as approximately the
 *                        largest relative error in the elements of T. For
 *                        example, if the elements of T are correct to about 4
 *                        significant figures, then `tol` should be set to about
 *                        `5*10**(-4)`. If `tol` is supplied as less than eps,
 *                        where eps is the relative machine precision, then the
 *                        value eps is used in place of `tol`.
 * @param[out]    D       Array of dimension (`n-2`).
 *                        On exit, `D` is overwritten by the (n-2) second
 *                        super-diagonal elements of the matrix U of the
 *                        factorization of T.
 * @param[out]    in      Array of dimension (`n`).
 *                        On exit, `in` contains details of the permutation
 *                        matrix P. If an interchange occurred at step `k` of
 *                        the elimination (`0<=k<n-1`), then `in[k]=1`, otherwise
 *                        `in[k]=0`. The element `in[n-1]` returns the smallest
 *                        index j such that
 *                        @rst
 *                        .. code-block:: text
 *
 *                            abs( u(j,j) ) <= norm( (T - lambda*I)(j) )*tol,
 *                        @endrst
 *                        where norm( A(j) ) denotes the sum of the absolute
 *                        values of row j of the matrix A. If no such j
 *                        exists then `in[n-1]` is returned as -1. If `in[n-1]`
 *                        is returned as non-negative, then a diagonal element
 *                        of U is small, indicating that (T - lambda*I) is
 *                        singular or nearly singular.
 * @param[out]    info
 *                        - `info=0`: successful exit
 *                        - `info<0`: if `info=-k`, the kth argument had an illegal value
 */
void slagtf(
    const INT n,
    f32* restrict A,
    const f32 lambda,
    f32* restrict B,
    f32* restrict C,
    const f32 tol,
    f32* restrict D,
    INT* restrict in,
    INT* info)
{
    INT k;
    f32 eps, mult, piv1, piv2, scale1, scale2, temp, tl;

    *info = 0;
    if (n < 0) {
        *info = -1;
        xerbla("SLAGTF", -(*info));
        return;
    }

    if (n == 0) {
        return;
    }

    A[0] = A[0] - lambda;
    in[n - 1] = -1;
    if (n == 1) {
        if (A[0] == 0.0f) {
            in[0] = 0;
        }
        return;
    }

    eps = slamch("E");

    tl = (tol > eps) ? tol : eps;
    scale1 = fabsf(A[0]) + fabsf(B[0]);
    for (k = 0; k < n - 1; k++) {
        A[k + 1] = A[k + 1] - lambda;
        scale2 = fabsf(C[k]) + fabsf(A[k + 1]);
        if (k < n - 2) {
            scale2 = scale2 + fabsf(B[k + 1]);
        }
        if (A[k] == 0.0f) {
            piv1 = 0.0f;
        } else {
            piv1 = fabsf(A[k]) / scale1;
        }
        if (C[k] == 0.0f) {
            in[k] = 0;
            piv2 = 0.0f;
            scale1 = scale2;
            if (k < n - 2) {
                D[k] = 0.0f;
            }
        } else {
            piv2 = fabsf(C[k]) / scale2;
            if (piv2 <= piv1) {
                in[k] = 0;
                scale1 = scale2;
                C[k] = C[k] / A[k];
                A[k + 1] = A[k + 1] - C[k] * B[k];
                if (k < n - 2) {
                    D[k] = 0.0f;
                }
            } else {
                in[k] = 1;
                mult = A[k] / C[k];
                A[k] = C[k];
                temp = A[k + 1];
                A[k + 1] = B[k] - mult * temp;
                if (k < n - 2) {
                    D[k] = B[k + 1];
                    B[k + 1] = -mult * D[k];
                }
                B[k] = temp;
                C[k] = mult;
            }
        }
        if ((((piv1 > piv2) ? piv1 : piv2) <= tl) && (in[n - 1] < 0)) {
            in[n - 1] = k;
        }
    }
    if ((fabsf(A[n - 1]) <= scale1 * tl) && (in[n - 1] < 0)) {
        in[n - 1] = n - 1;
    }
}
