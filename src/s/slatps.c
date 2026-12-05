/**
 * @file slatps.c
 * @brief SLATPS solves a triangular system with the matrix held in packed storage, with scaling to prevent overflow.
 */

#include <math.h>
#include <float.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SLATPS solves one of the triangular systems
 * @rst
 * .. code-block:: text
 *
 *     A *x = s*b  or  A**T*x = s*b
 * @endrst
 * with scaling to prevent overflow, where A is an upper or lower
 * triangular matrix stored in packed form. Here A**T denotes the
 * transpose of A, x and b are n-element vectors, and s is a scaling
 * factor, usually less than or equal to 1, chosen so that the
 * components of x will be less than the overflow threshold. If the
 * unscaled problem will not cause overflow, the Level 2 BLAS routine
 * STPSV is called. If the matrix A is singular (A(j,j) = 0 for some j),
 * then s is set to 0 and a non-trivial solution to A*x = 0 is returned.
 *
 * @param[in]     uplo   Specifies whether the matrix A is upper or lower
 *                       triangular.
 *                       - `'U'`: Upper triangular
 *                       - `'L'`: Lower triangular
 * @param[in]     trans  Specifies the operation applied to A.
 *                       - `'N'`: Solve A * x = s*b (No transpose)
 *                       - `'T'`: Solve A**T* x = s*b (Transpose)
 *                       - `'C'`: Solve A**T* x = s*b (Conjugate transpose = Transpose)
 * @param[in]     diag   Specifies whether or not the matrix A is unit
 *                       triangular.
 *                       - `'N'`: Non-unit triangular
 *                       - `'U'`: Unit triangular
 * @param[in]     normin Specifies whether `cnorm` has been set or not.
 *                       - `'Y'`: `cnorm` contains the column norms on entry
 *                       - `'N'`: `cnorm` is not set on entry. On exit, the norms
 *                         will be computed and stored in `cnorm`.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     AP     Array of dimension (`n*(n+1)/2`).
 *                       The upper or lower triangular matrix A, packed
 *                       columnwise in a linear array. The j-th column of A is
 *                       stored in the array AP as follows:
 *                       if `uplo='U'`, `AP[i + j*(j+1)/2] = A(i,j)` for `0<=i<=j`;
 *                       if `uplo='L'`, `AP[i + j*(2*n-j-1)/2] = A(i,j)` for
 *                       `j<=i<=n-1`.
 * @param[in,out] X      Array of dimension (`n`).
 *                       On entry, the right hand side b of the triangular system.
 *                       On exit, X is overwritten by the solution vector x.
 * @param[out]    scale  The scaling factor s for the triangular system
 *                       A * x = s*b or A**T* x = s*b.
 *                       If `scale=0`, the matrix A is singular or badly scaled,
 *                       and the vector x is an exact or approximate solution to
 *                       A*x = 0.
 * @param[in,out] cnorm  Array of dimension (`n`).
 *                       If `normin='Y'`, `cnorm` is an input argument and
 *                       `cnorm[j]` contains the norm of the off-diagonal part of
 *                       column j of A. If `trans='N'`, `cnorm[j]` must be greater
 *                       than or equal to the infinity-norm, and if `trans='T'` or
 *                       `'C'`, `cnorm[j]` must be greater than or equal to the
 *                       1-norm.
 *                       If `normin='N'`, `cnorm` is an output argument and
 *                       `cnorm[j]` returns the 1-norm of the offdiagonal part of
 *                       column j of A.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-k`, the k-th argument had an illegal
 *                         value
 *
 * @par Further Details:
 * @rst
 * A rough bound on x is computed; if that is less than overflow, STPSV
 * is called, otherwise, specific code is used which checks for possible
 * overflow or divide-by-zero at every operation.
 *
 * A columnwise scheme is used for solving A*x = b. The basic algorithm
 * if A is lower triangular is
 *
 * .. code-block:: text
 *
 *     x[0:n-1] := b[0:n-1]
 *     for j = 0, ..., n-1
 *          x[j] := x[j] / A(j,j)
 *          x[j+1:n-1] := x[j+1:n-1] - x[j] * A[j+1:n-1,j]
 *     end
 *
 * Define bounds on the components of x after j iterations of the loop:
 *
 * .. code-block:: text
 *
 *     M(j) = bound on x[0:j-1]
 *     G(j) = bound on x[j:n-1]
 *
 * Initially, let M(0) = 0 and G(0) = max{x[i], i=0,...,n-1}.
 *
 * Then for iteration j+1 we have
 *
 * .. code-block:: text
 *
 *     M(j+1) <= G(j) / | A(j,j) |
 *     G(j+1) <= G(j) + M(j+1) * | A[j+1:n-1,j] |
 *            <= G(j) ( 1 + cnorm[j] / | A(j,j) | )
 *
 * where ``cnorm[j]`` is greater than or equal to the infinity-norm of
 * column j of A, not counting the diagonal. Hence
 *
 * .. code-block:: text
 *
 *     G(j) <= G(0) product ( 1 + cnorm[i] / | A(i,i) | )
 *                  0<=i<j
 *
 * and
 *
 * .. code-block:: text
 *
 *     |x[j]| <= ( G(0) / |A(j,j)| ) product ( 1 + cnorm[i] / |A(i,i)| )
 *                                   0<=i<j
 *
 * Since ``|x[j]| <= M(j+1)``, we use the Level 2 BLAS routine STPSV if the
 * reciprocal of the largest M(j), j=1,..,n, is larger than
 * max(underflow, 1/overflow).
 *
 * The bound on x[j] is also used to determine when a step in the
 * columnwise method can be performed without fear of overflow. If
 * the computed bound is greater than a large constant, x is scaled to
 * prevent overflow, but if the bound overflows, x is set to 0, x[j] to
 * 1, and ``scale`` to 0, and a non-trivial solution to A*x = 0 is found.
 *
 * Similarly, a row-wise scheme is used to solve A**T*x = b. The basic
 * algorithm for A upper triangular is
 *
 * .. code-block:: text
 *
 *     for j = 0, ..., n-1
 *          x[j] := ( b[j] - A[0:j-1,j]**T * x[0:j-1] ) / A(j,j)
 *     end
 *
 * We simultaneously compute two bounds
 *
 * .. code-block:: text
 *
 *     G(j) = bound on ( b[i] - A[0:i-1,i]**T * x[0:i-1] ), 0<=i<j
 *     M(j) = bound on x[i], 0<=i<j
 *
 * The initial values are G(0) = 0, M(0) = max{b[i], i=0,..,n-1}, and we
 * add the constraint G(j) >= G(j-1) and M(j) >= M(j-1) for j >= 1.
 * Then the bound on x[j] is
 *
 * .. code-block:: text
 *
 *     M(j+1) <= M(j) * ( 1 + cnorm[j] ) / | A(j,j) |
 *
 *            <= M(0) * product ( ( 1 + cnorm[i] ) / |A(i,i)| )
 *                      0<=i<=j
 *
 * and we can safely call STPSV if 1/M(n) and 1/G(n) are both greater
 * than max(underflow, 1/overflow).
 * @endrst
 */
void slatps(
    const char* uplo,
    const char* trans,
    const char* diag,
    const char* normin,
    const INT n,
    const f32* restrict AP,
    f32* restrict X,
    f32* scale,
    f32* restrict cnorm,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 HALF = 0.5f;
    const f32 ONE = 1.0f;

    INT upper, notran, nounit;
    INT i, imax, ip, j, jfirst, jinc, jlast, jlen;
    f32 bignum, grow, rec, smlnum, sumj, tjj, tjjs = 0.0f, tmax, tscal, uscal, xbnd, xj, xmax;

    *info = 0;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    notran = (trans[0] == 'N' || trans[0] == 'n');
    nounit = (diag[0] == 'N' || diag[0] == 'n');

    // Test the input parameters.
    if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -1;
    } else if (!notran && !(trans[0] == 'T' || trans[0] == 't') && !(trans[0] == 'C' || trans[0] == 'c')) {
        *info = -2;
    } else if (!nounit && !(diag[0] == 'U' || diag[0] == 'u')) {
        *info = -3;
    } else if (!(normin[0] == 'Y' || normin[0] == 'y') && !(normin[0] == 'N' || normin[0] == 'n')) {
        *info = -4;
    } else if (n < 0) {
        *info = -5;
    }
    if (*info != 0) {
        xerbla("SLATPS", -(*info));
        return;
    }

    // Quick return if possible
    if (n == 0) {
        return;
    }

    // Determine machine dependent parameters to control overflow.
    smlnum = slamch("S") / slamch("P");
    bignum = ONE / smlnum;
    *scale = ONE;

    // Compute the 1-norm of each column, not including the diagonal.
    if (normin[0] == 'N' || normin[0] == 'n') {
        if (upper) {
            // A is upper triangular.
            ip = 0;
            for (j = 0; j < n; j++) {
                cnorm[j] = cblas_sasum(j, &AP[ip], 1);
                ip = ip + (j + 1);
            }
        } else {
            // A is lower triangular.
            ip = 0;
            for (j = 0; j < n - 1; j++) {
                cnorm[j] = cblas_sasum(n - j - 1, &AP[ip + 1], 1);
                ip = ip + n - j;
            }
            cnorm[n - 1] = ZERO;
        }
    }

    // Scale the column norms by TSCAL if the maximum element in CNORM is
    // greater than BIGNUM.
    imax = cblas_isamax(n, cnorm, 1);
    tmax = cnorm[imax];
    if (tmax <= bignum) {
        tscal = ONE;
    } else {
        tscal = ONE / (smlnum * tmax);
        cblas_sscal(n, tscal, cnorm, 1);
    }

    // Compute a bound on the computed solution vector to see if the
    // Level 2 BLAS routine DTPSV can be used.
    j = cblas_isamax(n, X, 1);
    xmax = fabsf(X[j]);
    xbnd = xmax;

    if (notran) {
        // Compute the growth in A * x = b.
        if (upper) {
            jfirst = n - 1;
            jlast = 0;
            jinc = -1;
        } else {
            jfirst = 0;
            jlast = n - 1;
            jinc = 1;
        }

        if (tscal != ONE) {
            grow = ZERO;
            goto L50;
        }

        if (nounit) {
            // A is non-unit triangular.
            grow = ONE / (xbnd > smlnum ? xbnd : smlnum);
            xbnd = grow;
            ip = (jfirst + 1) * (jfirst + 2) / 2 - 1;
            jlen = n;
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) {
                    goto L50;
                }
                // M(j) = G(j-1) / abs(A(j,j))
                tjj = fabsf(AP[ip]);
                xbnd = (xbnd < ((ONE < tjj ? ONE : tjj) * grow))
                     ? xbnd : ((ONE < tjj ? ONE : tjj) * grow);
                if (tjj + cnorm[j] >= smlnum) {
                    grow = grow * (tjj / (tjj + cnorm[j]));
                } else {
                    grow = ZERO;
                }
                ip = ip + jinc * jlen;
                jlen = jlen - 1;
            }
            grow = xbnd;
        } else {
            // A is unit triangular.
            grow = ONE / (xbnd > smlnum ? xbnd : smlnum);
            grow = (grow < ONE ? grow : ONE);
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) {
                    goto L50;
                }
                grow = grow * (ONE / (ONE + cnorm[j]));
            }
        }
L50:;
    } else {
        // Compute the growth in A**T * x = b.
        if (upper) {
            jfirst = 0;
            jlast = n - 1;
            jinc = 1;
        } else {
            jfirst = n - 1;
            jlast = 0;
            jinc = -1;
        }

        if (tscal != ONE) {
            grow = ZERO;
            goto L80;
        }

        if (nounit) {
            // A is non-unit triangular.
            grow = ONE / (xbnd > smlnum ? xbnd : smlnum);
            xbnd = grow;
            ip = (jfirst + 1) * (jfirst + 2) / 2 - 1;
            jlen = 1;
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) {
                    goto L80;
                }
                xj = ONE + cnorm[j];
                grow = (grow < xbnd / xj ? grow : xbnd / xj);
                tjj = fabsf(AP[ip]);
                if (xj > tjj) {
                    xbnd = xbnd * (tjj / xj);
                }
                jlen = jlen + 1;
                ip = ip + jinc * jlen;
            }
            grow = (grow < xbnd ? grow : xbnd);
        } else {
            // A is unit triangular.
            grow = ONE / (xbnd > smlnum ? xbnd : smlnum);
            grow = (grow < ONE ? grow : ONE);
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) {
                    goto L80;
                }
                xj = ONE + cnorm[j];
                grow = grow / xj;
            }
        }
L80:;
    }

    if ((grow * tscal) > smlnum) {
        // Use the Level 2 BLAS solve if the reciprocal of the bound on
        // elements of X is not too small.
        CBLAS_UPLO cblas_uplo = upper ? CblasUpper : CblasLower;
        CBLAS_TRANSPOSE cblas_trans = notran ? CblasNoTrans : CblasTrans;
        CBLAS_DIAG cblas_diag = nounit ? CblasNonUnit : CblasUnit;
        cblas_stpsv(CblasColMajor, cblas_uplo, cblas_trans, cblas_diag, n, AP, X, 1);
    } else {
        // Use a Level 1 BLAS solve, scaling intermediate results.
        if (xmax > bignum) {
            *scale = bignum / xmax;
            cblas_sscal(n, *scale, X, 1);
            xmax = bignum;
        }

        if (notran) {
            // Solve A * x = b
            ip = (jfirst + 1) * (jfirst + 2) / 2 - 1;
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                xj = fabsf(X[j]);
                if (nounit) {
                    tjjs = AP[ip] * tscal;
                } else {
                    tjjs = tscal;
                    if (tscal == ONE) {
                        goto L100;
                    }
                }
                tjj = fabsf(tjjs);
                if (tjj > smlnum) {
                    if (tjj < ONE) {
                        if (xj > tjj * bignum) {
                            rec = ONE / xj;
                            cblas_sscal(n, rec, X, 1);
                            *scale = (*scale) * rec;
                            xmax = xmax * rec;
                        }
                    }
                    X[j] = X[j] / tjjs;
                    xj = fabsf(X[j]);
                } else if (tjj > ZERO) {
                    if (xj > tjj * bignum) {
                        rec = (tjj * bignum) / xj;
                        if (cnorm[j] > ONE) {
                            rec = rec / cnorm[j];
                        }
                        cblas_sscal(n, rec, X, 1);
                        *scale = (*scale) * rec;
                        xmax = xmax * rec;
                    }
                    X[j] = X[j] / tjjs;
                    xj = fabsf(X[j]);
                } else {
                    // A(j,j) = 0:  Set x(0:n-1) = 0, x(j) = 1, and
                    // scale = 0, and compute a solution to A*x = 0.
                    for (i = 0; i < n; i++) {
                        X[i] = ZERO;
                    }
                    X[j] = ONE;
                    xj = ONE;
                    *scale = ZERO;
                    xmax = ZERO;
                }
L100:
                // Scale x if necessary to avoid overflow when adding a
                // multiple of column j of A.
                if (xj > ONE) {
                    rec = ONE / xj;
                    if (cnorm[j] > (bignum - xmax) * rec) {
                        rec = rec * HALF;
                        cblas_sscal(n, rec, X, 1);
                        *scale = (*scale) * rec;
                    }
                } else if (xj * cnorm[j] > (bignum - xmax)) {
                    cblas_sscal(n, HALF, X, 1);
                    *scale = (*scale) * HALF;
                }

                if (upper) {
                    if (j > 0) {
                        // Compute the update
                        //    x(0:j-1) := x(0:j-1) - x(j) * A(0:j-1,j)
                        cblas_saxpy(j, -X[j] * tscal, &AP[ip - j], 1, X, 1);
                        i = cblas_isamax(j, X, 1);
                        xmax = fabsf(X[i]);
                    }
                    ip = ip - (j + 1);
                } else {
                    if (j < n - 1) {
                        // Compute the update
                        //    x(j+1:n-1) := x(j+1:n-1) - x(j) * A(j+1:n-1,j)
                        cblas_saxpy(n - j - 1, -X[j] * tscal, &AP[ip + 1], 1, &X[j + 1], 1);
                        i = j + 1 + cblas_isamax(n - j - 1, &X[j + 1], 1);
                        xmax = fabsf(X[i]);
                    }
                    ip = ip + n - j;
                }
            }
        } else {
            // Solve A**T * x = b
            ip = (jfirst + 1) * (jfirst + 2) / 2 - 1;
            jlen = 1;
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                xj = fabsf(X[j]);
                uscal = tscal;
                rec = ONE / (xmax > ONE ? xmax : ONE);
                if (cnorm[j] > (bignum - xj) * rec) {
                    rec = rec * HALF;
                    if (nounit) {
                        tjjs = AP[ip] * tscal;
                    } else {
                        tjjs = tscal;
                    }
                    tjj = fabsf(tjjs);
                    if (tjj > ONE) {
                        rec = (rec * tjj < ONE ? rec * tjj : ONE);
                        uscal = uscal / tjjs;
                    }
                    if (rec < ONE) {
                        cblas_sscal(n, rec, X, 1);
                        *scale = (*scale) * rec;
                        xmax = xmax * rec;
                    }
                }

                sumj = ZERO;
                if (uscal == ONE) {
                    if (upper) {
                        sumj = cblas_sdot(j, &AP[ip - j], 1, X, 1);
                    } else if (j < n - 1) {
                        sumj = cblas_sdot(n - j - 1, &AP[ip + 1], 1, &X[j + 1], 1);
                    }
                } else {
                    if (upper) {
                        for (i = 0; i < j; i++) {
                            sumj = sumj + (AP[ip - j + i] * uscal) * X[i];
                        }
                    } else if (j < n - 1) {
                        for (i = 1; i <= n - j - 1; i++) {
                            sumj = sumj + (AP[ip + i] * uscal) * X[j + i];
                        }
                    }
                }

                if (uscal == tscal) {
                    X[j] = X[j] - sumj;
                    xj = fabsf(X[j]);
                    if (nounit) {
                        tjjs = AP[ip] * tscal;
                    } else {
                        tjjs = tscal;
                        if (tscal == ONE) {
                            goto L150;
                        }
                    }
                    tjj = fabsf(tjjs);
                    if (tjj > smlnum) {
                        if (tjj < ONE) {
                            if (xj > tjj * bignum) {
                                rec = ONE / xj;
                                cblas_sscal(n, rec, X, 1);
                                *scale = (*scale) * rec;
                                xmax = xmax * rec;
                            }
                        }
                        X[j] = X[j] / tjjs;
                    } else if (tjj > ZERO) {
                        if (xj > tjj * bignum) {
                            rec = (tjj * bignum) / xj;
                            cblas_sscal(n, rec, X, 1);
                            *scale = (*scale) * rec;
                            xmax = xmax * rec;
                        }
                        X[j] = X[j] / tjjs;
                    } else {
                        // A(j,j) = 0:  Set x(0:n-1) = 0, x(j) = 1, and
                        // scale = 0, and compute a solution to A**T*x = 0.
                        for (i = 0; i < n; i++) {
                            X[i] = ZERO;
                        }
                        X[j] = ONE;
                        *scale = ZERO;
                        xmax = ZERO;
                    }
L150:;
                } else {
                    X[j] = X[j] / tjjs - sumj;
                }
                xmax = (xmax > fabsf(X[j]) ? xmax : fabsf(X[j]));
                jlen = jlen + 1;
                ip = ip + jinc * jlen;
            }
        }
        *scale = (*scale) / tscal;
    }

    // Scale the column norms by 1/TSCAL for return.
    if (tscal != ONE) {
        cblas_sscal(n, ONE / tscal, cnorm, 1);
    }
}
