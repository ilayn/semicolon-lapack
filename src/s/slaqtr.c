/**
 * @file slaqtr.c
 * @brief SLAQTR solves a real quasi-triangular system of equations, or a
 *        complex quasi-triangular system of special form, in real arithmetic.
 */

#include "semicolon_lapack_single.h"
#include <math.h>
#include "semicolon_cblas.h"

/**
 * SLAQTR solves the real quasi-triangular system
 * @rst
 * .. code-block:: text
 *
 *     op(T)*p = scale*c,               if lreal != 0
 * @endrst
 * or the complex quasi-triangular systems
 * @rst
 * .. code-block:: text
 *
 *     op(T + iB)*(p+iq) = scale*(c+id),  if lreal = 0
 * @endrst
 * in real arithmetic, where T is upper quasi-triangular.
 * If `lreal=0`, then the first diagonal block of T must be
 * 1 by 1, B is the specially structured matrix
 * @rst
 * .. code-block:: text
 *
 *     B = [ b[0] b[1] ... b[n-1] ]
 *         [       w              ]
 *         [           w          ]
 *         [              .       ]
 *         [                 w    ]
 * @endrst
 * `op(A) = A` or `A**T`, `A**T` denotes the transpose of
 * matrix A.
 * @rst
 * .. code-block:: text
 *
 *     On input, X = [ c ].  On output, X = [ p ].
 *                   [ d ]                  [ q ]
 * @endrst
 * This subroutine is designed for the condition number estimation
 * in routine STRSNA.
 *
 * @param[in]     ltran  On entry, `ltran` specifies the option of conjugate transpose:
 *                       - `ltran=0`: `op(T+i*B) = T+i*B`,
 *                       - `ltran!=0`: `op(T+i*B) = (T+i*B)**T`.
 * @param[in]     lreal  On entry, `lreal` specifies the input matrix structure:
 *                       - `lreal=0`: the input is complex
 *                       - `lreal!=0`: the input is real
 * @param[in]     n      On entry, `n` specifies the order of T+i*B. `n>=0`.
 * @param[in]     T      Array of dimension `(ldt,n)`.
 *                       On entry, `T` contains a matrix in Schur canonical form.
 *                       If `lreal=0`, then the first diagonal block of T must
 *                       be 1 by 1.
 * @param[in]     ldt    The leading dimension of the matrix `T`. `ldt>=max(1,n)`.
 * @param[in]     B      Array of dimension `(n)`.
 *                       On entry, `B` contains the elements to form the matrix
 *                       B as described above.
 *                       If `lreal` is nonzero, `B` is not referenced.
 * @param[in]     w      On entry, `w` is the diagonal element of the matrix B.
 *                       If `lreal` is nonzero, `w` is not referenced.
 * @param[out]    scale  On exit, `scale` is the scale factor.
 * @param[in,out] X      Array of dimension `(2*n)`.
 *                       On entry, `X` contains the right hand side of the system.
 *                       On exit, `X` is overwritten by the solution.
 * @param[out]    work   Array of dimension `(n)`.
 * @param[out]    info   On exit, `info` is set to
 *                       - `0`: successful exit.
 *                       - `1`: some diagonal 1 by 1 block has been perturbed by
 *                         a small number SMIN to keep nonsingularity.
 *                       - `2`: some diagonal 2 by 2 block has been perturbed by
 *                         a small number in SLALN2 to keep nonsingularity.
 *                       .
 *                       NOTE: In the interests of speed, this routine does not
 *                       check the inputs for errors.
 */
void slaqtr(const INT ltran, const INT lreal, const INT n,
            const f32* T, const INT ldt,
            const f32* B, const f32 w,
            f32* scale, f32* X, f32* work, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT notran;
    INT i, ierr, j, j1, j2, jnext, k, n1, n2;
    f32 bignum, eps, rec, scaloc, si, smin, sminw;
    f32 smlnum, sr, tjj, tmp, xj, xmax, xnorm, z;
    f32 d[4];
    f32 v[4];

    /* Do not test the input parameters for errors */
    notran = !ltran;
    *info = 0;

    /* Quick return if possible */
    if (n == 0)
        return;

    /* Set constants to control overflow */
    eps = slamch("P");
    smlnum = slamch("S") / eps;
    bignum = ONE / smlnum;

    xnorm = slange("M", n, n, T, ldt, d);
    if (!lreal) {
        xnorm = (xnorm > fabsf(w)) ? xnorm : fabsf(w);
        tmp = slange("M", n, 1, B, n, d);
        xnorm = (xnorm > tmp) ? xnorm : tmp;
    }
    smin = (smlnum > eps * xnorm) ? smlnum : eps * xnorm;

    /* Compute 1-norm of each column of strictly upper triangular
     * part of T to control overflow in triangular solver. */
    work[0] = ZERO;
    for (j = 1; j < n; j++) {
        work[j] = cblas_sasum(j, &T[j * ldt], 1);
    }

    if (!lreal) {
        for (i = 1; i < n; i++) {
            work[i] = work[i] + fabsf(B[i]);
        }
    }

    n2 = 2 * n;
    n1 = n;
    if (!lreal)
        n1 = n2;
    k = cblas_isamax(n1, X, 1);
    xmax = fabsf(X[k]);
    *scale = ONE;

    if (xmax > bignum) {
        *scale = bignum / xmax;
        cblas_sscal(n1, *scale, X, 1);
        xmax = bignum;
    }

    if (lreal) {

        if (notran) {

            /* Solve T*p = scale*c */
            jnext = n - 1;
            for (j = n - 1; j >= 0; j--) {
                if (j > jnext)
                    continue;
                j1 = j;
                j2 = j;
                jnext = j - 1;
                if (j > 0) {
                    if (T[j + (j - 1) * ldt] != ZERO) {
                        j1 = j - 1;
                        jnext = j - 2;
                    }
                }

                if (j1 == j2) {

                    /* Meet 1 by 1 diagonal block
                     * Scale to avoid overflow when computing x(j) = b(j)/T(j,j) */
                    xj = fabsf(X[j1]);
                    tjj = fabsf(T[j1 + j1 * ldt]);
                    tmp = T[j1 + j1 * ldt];
                    if (tjj < smin) {
                        tmp = smin;
                        tjj = smin;
                        *info = 1;
                    }

                    if (xj == ZERO)
                        continue;

                    if (tjj < ONE) {
                        if (xj > bignum * tjj) {
                            rec = ONE / xj;
                            cblas_sscal(n, rec, X, 1);
                            *scale *= rec;
                            xmax *= rec;
                        }
                    }
                    X[j1] = X[j1] / tmp;
                    xj = fabsf(X[j1]);

                    /* Scale x if necessary to avoid overflow when adding a
                     * multiple of column j1 of T. */
                    if (xj > ONE) {
                        rec = ONE / xj;
                        if (work[j1] > (bignum - xmax) * rec) {
                            cblas_sscal(n, rec, X, 1);
                            *scale *= rec;
                        }
                    }
                    if (j1 > 0) {
                        cblas_saxpy(j1, -X[j1], &T[j1 * ldt], 1, X, 1);
                        k = cblas_isamax(j1, X, 1);
                        xmax = fabsf(X[k]);
                    }

                } else {

                    /* Meet 2 by 2 diagonal block
                     * Call 2 by 2 linear system solve, to take
                     * care of possible overflow by scaling factor. */
                    d[0] = X[j1];
                    d[1] = X[j2];
                    slaln2(0, 2, 1, smin, ONE, &T[j1 + j1 * ldt],
                           ldt, ONE, ONE, d, 2, ZERO, ZERO, v, 2,
                           &scaloc, &xnorm, &ierr);
                    if (ierr != 0)
                        *info = 2;

                    if (scaloc != ONE) {
                        cblas_sscal(n, scaloc, X, 1);
                        *scale *= scaloc;
                    }
                    X[j1] = v[0];
                    X[j2] = v[1];

                    /* Scale V(1,1) (= X(J1)) and/or V(2,1) (=X(J2))
                     * to avoid overflow in updating right-hand side. */
                    xj = (fabsf(v[0]) > fabsf(v[1])) ? fabsf(v[0]) : fabsf(v[1]);
                    if (xj > ONE) {
                        rec = ONE / xj;
                        if (((work[j1] > work[j2]) ? work[j1] : work[j2]) > (bignum - xmax) * rec) {
                            cblas_sscal(n, rec, X, 1);
                            *scale *= rec;
                        }
                    }

                    /* Update right-hand side */
                    if (j1 > 0) {
                        cblas_saxpy(j1, -X[j1], &T[j1 * ldt], 1, X, 1);
                        cblas_saxpy(j1, -X[j2], &T[j2 * ldt], 1, X, 1);
                        k = cblas_isamax(j1, X, 1);
                        xmax = fabsf(X[k]);
                    }

                }
            }

        } else {

            /* Solve T**T*p = scale*c */
            jnext = 0;
            for (j = 0; j < n; j++) {
                if (j < jnext)
                    continue;
                j1 = j;
                j2 = j;
                jnext = j + 1;
                if (j < n - 1) {
                    if (T[(j + 1) + j * ldt] != ZERO) {
                        j2 = j + 1;
                        jnext = j + 2;
                    }
                }

                if (j1 == j2) {

                    /* 1 by 1 diagonal block
                     * Scale if necessary to avoid overflow in forming the
                     * right-hand side element by inner product. */
                    xj = fabsf(X[j1]);
                    if (xmax > ONE) {
                        rec = ONE / xmax;
                        if (work[j1] > (bignum - xj) * rec) {
                            cblas_sscal(n, rec, X, 1);
                            *scale *= rec;
                            xmax *= rec;
                        }
                    }

                    X[j1] = X[j1] - cblas_sdot(j1, &T[j1 * ldt], 1, X, 1);

                    xj = fabsf(X[j1]);
                    tjj = fabsf(T[j1 + j1 * ldt]);
                    tmp = T[j1 + j1 * ldt];
                    if (tjj < smin) {
                        tmp = smin;
                        tjj = smin;
                        *info = 1;
                    }

                    if (tjj < ONE) {
                        if (xj > bignum * tjj) {
                            rec = ONE / xj;
                            cblas_sscal(n, rec, X, 1);
                            *scale *= rec;
                            xmax *= rec;
                        }
                    }
                    X[j1] = X[j1] / tmp;
                    xmax = (xmax > fabsf(X[j1])) ? xmax : fabsf(X[j1]);

                } else {

                    /* 2 by 2 diagonal block
                     * Scale if necessary to avoid overflow in forming the
                     * right-hand side elements by inner product. */
                    xj = (fabsf(X[j1]) > fabsf(X[j2])) ? fabsf(X[j1]) : fabsf(X[j2]);
                    if (xmax > ONE) {
                        rec = ONE / xmax;
                        if (((work[j2] > work[j1]) ? work[j2] : work[j1]) > (bignum - xj) * rec) {
                            cblas_sscal(n, rec, X, 1);
                            *scale *= rec;
                            xmax *= rec;
                        }
                    }

                    d[0] = X[j1] - cblas_sdot(j1, &T[j1 * ldt], 1, X, 1);
                    d[1] = X[j2] - cblas_sdot(j1, &T[j2 * ldt], 1, X, 1);

                    slaln2(1, 2, 1, smin, ONE, &T[j1 + j1 * ldt],
                           ldt, ONE, ONE, d, 2, ZERO, ZERO, v, 2,
                           &scaloc, &xnorm, &ierr);
                    if (ierr != 0)
                        *info = 2;

                    if (scaloc != ONE) {
                        cblas_sscal(n, scaloc, X, 1);
                        *scale *= scaloc;
                    }
                    X[j1] = v[0];
                    X[j2] = v[1];
                    tmp = (fabsf(X[j1]) > fabsf(X[j2])) ? fabsf(X[j1]) : fabsf(X[j2]);
                    xmax = (tmp > xmax) ? tmp : xmax;

                }
            }
        }

    } else {

        sminw = (eps * fabsf(w) > smin) ? eps * fabsf(w) : smin;
        if (notran) {

            /* Solve (T + iB)*(p+iq) = c+id */
            jnext = n - 1;
            for (j = n - 1; j >= 0; j--) {
                if (j > jnext)
                    continue;
                j1 = j;
                j2 = j;
                jnext = j - 1;
                if (j > 0) {
                    if (T[j + (j - 1) * ldt] != ZERO) {
                        j1 = j - 1;
                        jnext = j - 2;
                    }
                }

                if (j1 == j2) {

                    /* 1 by 1 diagonal block
                     * Scale if necessary to avoid overflow in division */
                    z = w;
                    if (j1 == 0)
                        z = B[0];
                    xj = fabsf(X[j1]) + fabsf(X[n + j1]);
                    tjj = fabsf(T[j1 + j1 * ldt]) + fabsf(z);
                    tmp = T[j1 + j1 * ldt];
                    if (tjj < sminw) {
                        tmp = sminw;
                        tjj = sminw;
                        *info = 1;
                    }

                    if (xj == ZERO)
                        continue;

                    if (tjj < ONE) {
                        if (xj > bignum * tjj) {
                            rec = ONE / xj;
                            cblas_sscal(n2, rec, X, 1);
                            *scale *= rec;
                            xmax *= rec;
                        }
                    }
                    sladiv(X[j1], X[n + j1], tmp, z, &sr, &si);
                    X[j1] = sr;
                    X[n + j1] = si;
                    xj = fabsf(X[j1]) + fabsf(X[n + j1]);

                    /* Scale x if necessary to avoid overflow when adding a
                     * multiple of column j1 of T. */
                    if (xj > ONE) {
                        rec = ONE / xj;
                        if (work[j1] > (bignum - xmax) * rec) {
                            cblas_sscal(n2, rec, X, 1);
                            *scale *= rec;
                        }
                    }

                    if (j1 > 0) {
                        cblas_saxpy(j1, -X[j1], &T[j1 * ldt], 1, X, 1);
                        cblas_saxpy(j1, -X[n + j1], &T[j1 * ldt], 1, &X[n], 1);

                        X[0] = X[0] + B[j1] * X[n + j1];
                        X[n] = X[n] - B[j1] * X[j1];

                        xmax = ZERO;
                        for (k = 0; k < j1; k++) {
                            xmax = (xmax > fabsf(X[k]) + fabsf(X[k + n]))
                                ? xmax : fabsf(X[k]) + fabsf(X[k + n]);
                        }
                    }

                } else {

                    /* Meet 2 by 2 diagonal block */
                    d[0] = X[j1];
                    d[1] = X[j2];
                    d[2] = X[n + j1];
                    d[3] = X[n + j2];
                    slaln2(0, 2, 2, sminw, ONE, &T[j1 + j1 * ldt],
                           ldt, ONE, ONE, d, 2, ZERO, -w, v, 2,
                           &scaloc, &xnorm, &ierr);
                    if (ierr != 0)
                        *info = 2;

                    if (scaloc != ONE) {
                        cblas_sscal(2 * n, scaloc, X, 1);
                        *scale = scaloc * (*scale);
                    }
                    X[j1] = v[0];
                    X[j2] = v[1];
                    X[n + j1] = v[2];
                    X[n + j2] = v[3];

                    /* Scale X(J1), .... to avoid overflow in
                     * updating right hand side. */
                    xj = (fabsf(v[0]) + fabsf(v[2]) > fabsf(v[1]) + fabsf(v[3]))
                        ? fabsf(v[0]) + fabsf(v[2]) : fabsf(v[1]) + fabsf(v[3]);
                    if (xj > ONE) {
                        rec = ONE / xj;
                        if (((work[j1] > work[j2]) ? work[j1] : work[j2]) > (bignum - xmax) * rec) {
                            cblas_sscal(n2, rec, X, 1);
                            *scale *= rec;
                        }
                    }

                    /* Update the right-hand side. */
                    if (j1 > 0) {
                        cblas_saxpy(j1, -X[j1], &T[j1 * ldt], 1, X, 1);
                        cblas_saxpy(j1, -X[j2], &T[j2 * ldt], 1, X, 1);

                        cblas_saxpy(j1, -X[n + j1], &T[j1 * ldt], 1, &X[n], 1);
                        cblas_saxpy(j1, -X[n + j2], &T[j2 * ldt], 1, &X[n], 1);

                        X[0] = X[0] + B[j1] * X[n + j1] + B[j2] * X[n + j2];
                        X[n] = X[n] - B[j1] * X[j1] - B[j2] * X[j2];

                        xmax = ZERO;
                        for (k = 0; k < j1; k++) {
                            xmax = (fabsf(X[k]) + fabsf(X[k + n]) > xmax)
                                ? fabsf(X[k]) + fabsf(X[k + n]) : xmax;
                        }
                    }

                }
            }

        } else {

            /* Solve (T + iB)**T*(p+iq) = c+id */
            jnext = 0;
            for (j = 0; j < n; j++) {
                if (j < jnext)
                    continue;
                j1 = j;
                j2 = j;
                jnext = j + 1;
                if (j < n - 1) {
                    if (T[(j + 1) + j * ldt] != ZERO) {
                        j2 = j + 1;
                        jnext = j + 2;
                    }
                }

                if (j1 == j2) {

                    /* 1 by 1 diagonal block
                     * Scale if necessary to avoid overflow in forming the
                     * right-hand side element by inner product. */
                    xj = fabsf(X[j1]) + fabsf(X[j1 + n]);
                    if (xmax > ONE) {
                        rec = ONE / xmax;
                        if (work[j1] > (bignum - xj) * rec) {
                            cblas_sscal(n2, rec, X, 1);
                            *scale *= rec;
                            xmax *= rec;
                        }
                    }

                    X[j1] = X[j1] - cblas_sdot(j1, &T[j1 * ldt], 1, X, 1);
                    X[n + j1] = X[n + j1] - cblas_sdot(j1, &T[j1 * ldt], 1, &X[n], 1);
                    if (j1 > 0) {
                        X[j1] = X[j1] - B[j1] * X[n];
                        X[n + j1] = X[n + j1] + B[j1] * X[0];
                    }
                    xj = fabsf(X[j1]) + fabsf(X[j1 + n]);

                    z = w;
                    if (j1 == 0)
                        z = B[0];

                    /* Scale if necessary to avoid overflow in
                     * complex division */
                    tjj = fabsf(T[j1 + j1 * ldt]) + fabsf(z);
                    tmp = T[j1 + j1 * ldt];
                    if (tjj < sminw) {
                        tmp = sminw;
                        tjj = sminw;
                        *info = 1;
                    }

                    if (tjj < ONE) {
                        if (xj > bignum * tjj) {
                            rec = ONE / xj;
                            cblas_sscal(n2, rec, X, 1);
                            *scale *= rec;
                            xmax *= rec;
                        }
                    }
                    sladiv(X[j1], X[n + j1], tmp, -z, &sr, &si);
                    X[j1] = sr;
                    X[j1 + n] = si;
                    xmax = (fabsf(X[j1]) + fabsf(X[j1 + n]) > xmax)
                        ? fabsf(X[j1]) + fabsf(X[j1 + n]) : xmax;

                } else {

                    /* 2 by 2 diagonal block
                     * Scale if necessary to avoid overflow in forming the
                     * right-hand side element by inner product. */
                    xj = (fabsf(X[j1]) + fabsf(X[n + j1]) > fabsf(X[j2]) + fabsf(X[n + j2]))
                        ? fabsf(X[j1]) + fabsf(X[n + j1]) : fabsf(X[j2]) + fabsf(X[n + j2]);
                    if (xmax > ONE) {
                        rec = ONE / xmax;
                        if (((work[j1] > work[j2]) ? work[j1] : work[j2]) > (bignum - xj) / xmax) {
                            cblas_sscal(n2, rec, X, 1);
                            *scale *= rec;
                            xmax *= rec;
                        }
                    }

                    d[0] = X[j1] - cblas_sdot(j1, &T[j1 * ldt], 1, X, 1);
                    d[1] = X[j2] - cblas_sdot(j1, &T[j2 * ldt], 1, X, 1);
                    d[2] = X[n + j1] - cblas_sdot(j1, &T[j1 * ldt], 1, &X[n], 1);
                    d[3] = X[n + j2] - cblas_sdot(j1, &T[j2 * ldt], 1, &X[n], 1);
                    d[0] = d[0] - B[j1] * X[n];
                    d[1] = d[1] - B[j2] * X[n];
                    d[2] = d[2] + B[j1] * X[0];
                    d[3] = d[3] + B[j2] * X[0];

                    slaln2(1, 2, 2, sminw, ONE, &T[j1 + j1 * ldt],
                           ldt, ONE, ONE, d, 2, ZERO, w, v, 2,
                           &scaloc, &xnorm, &ierr);
                    if (ierr != 0)
                        *info = 2;

                    if (scaloc != ONE) {
                        cblas_sscal(n2, scaloc, X, 1);
                        *scale = scaloc * (*scale);
                    }
                    X[j1] = v[0];
                    X[j2] = v[1];
                    X[n + j1] = v[2];
                    X[n + j2] = v[3];
                    tmp = (fabsf(X[j1]) + fabsf(X[n + j1]) > fabsf(X[j2]) + fabsf(X[n + j2]))
                          ? fabsf(X[j1]) + fabsf(X[n + j1]) : fabsf(X[j2]) + fabsf(X[n + j2]);
                    xmax = (tmp > xmax) ? tmp : xmax;

                }
            }

        }

    }
}
