/**
 * @file slatrs.c
 * @brief SLATRS solves a triangular system of equations with the scale factor set to prevent overflow.
 */

#include <math.h>
#include <float.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SLATRS solves one of the triangular systems
 * @rst
 * .. code-block:: text
 *
 *     A *x = s*b  or  A**T *x = s*b
 * @endrst
 * with scaling to prevent overflow. Here A is an upper or lower
 * triangular matrix, A**T denotes the transpose of A, x and b are
 * n-element vectors, and s is a scaling factor, usually less than
 * or equal to 1, chosen so that the components of x will be less than
 * the overflow threshold. If the unscaled problem will not cause
 * overflow, the Level 2 BLAS routine STRSV is called. If the matrix A
 * is singular (A(j,j) = 0 for some j), then s is set to 0 and a
 * non-trivial solution to A*x = 0 is returned.
 *
 * @param[in]     uplo   Specifies whether the matrix A is upper or lower triangular.
 *                       - `'U'`: Upper triangular
 *                       - `'L'`: Lower triangular
 * @param[in]     trans  Specifies the operation applied to A.
 *                       - `'N'`: Solve A * x = s*b (No transpose)
 *                       - `'T'`: Solve A**T* x = s*b (Transpose)
 *                       - `'C'`: Solve A**T* x = s*b (Conjugate transpose = Transpose)
 * @param[in]     diag   Specifies whether or not the matrix A is unit triangular.
 *                       - `'N'`: Non-unit triangular
 *                       - `'U'`: Unit triangular
 * @param[in]     normin Specifies whether `cnorm` has been set or not.
 *                       - `'Y'`: `cnorm` contains the column norms on entry
 *                       - `'N'`: `cnorm` is not set on entry. On exit, the norms will
 *                         be computed and stored in `cnorm`.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     A      Array of dimension `(lda,n)`.
 *                       The triangular matrix A. If `uplo='U'`, the leading n by n
 *                       upper triangular part of the array A contains the upper
 *                       triangular matrix, and the strictly lower triangular part of
 *                       A is not referenced. If `uplo='L'`, the leading n by n lower
 *                       triangular part of the array A contains the lower triangular
 *                       matrix, and the strictly upper triangular part of A is not
 *                       referenced. If `diag='U'`, the diagonal elements of A are
 *                       also not referenced and are assumed to be 1.
 * @param[in]     lda    The leading dimension of the array A. `lda>=max(1,n)`.
 * @param[in,out] X      Array of dimension `n`.
 *                       On entry, the right hand side b of the triangular system.
 *                       On exit, X is overwritten by the solution vector x.
 * @param[out]    scale  The scaling factor s for the triangular system
 *                       A * x = s*b or A**T* x = s*b.
 *                       If `scale=0`, the matrix A is singular or badly scaled, and
 *                       the vector x is an exact or approximate solution to A*x = 0.
 * @param[in,out] cnorm  Array of dimension `n`.
 *                       If `normin='Y'`, `cnorm` is an input argument and `cnorm[j]`
 *                       contains the norm of the off-diagonal part of the j-th column
 *                       of A. If `trans='N'`, `cnorm[j]` must be greater than or equal
 *                       to the infinity-norm, and if `trans='T'` or `'C'`, `cnorm[j]`
 *                       must be greater than or equal to the 1-norm.
 *                       If `normin='N'`, `cnorm` is an output argument and `cnorm[j]`
 *                       returns the 1-norm of the offdiagonal part of the j-th column
 *                       of A.
 * @param[out]    info
 *                         - `info=0`: successful exit
 *                         - `info<0`: if `info=-k`, the k-th argument had an illegal
 *                           value
 *
 * @par Further Details:
 * @rst
 * A rough bound on x is computed; if that is less than overflow, STRSV
 * is called, otherwise, specific code is used which checks for possible
 * overflow or divide-by-zero at every operation.
 *
 * A columnwise scheme is used for solving A*x = b. The basic algorithm
 * if A is lower triangular is
 *
 * .. code-block:: text
 *
 *      x[0:n-1] := b[0:n-1]
 *      for j = 0, ..., n-1
 *           x[j] := x[j] / A(j,j)
 *           x[j+1:n-1] := x[j+1:n-1] - x[j] * A[j+1:n-1,j]
 *      end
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
 * Since ``|x[j]| <= M(j+1)``, we use the Level 2 BLAS routine STRSV if the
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
 *      for j = 0, ..., n-1
 *           x[j] := ( b[j] - A[0:j-1,j]**T * x[0:j-1] ) / A(j,j)
 *      end
 *
 * We simultaneously compute two bounds
 *
 * .. code-block:: text
 *
 *      G(j) = bound on ( b[i] - A[0:i-1,i]**T * x[0:i-1] ), 0<=i<j
 *      M(j) = bound on x[i], 0<=i<j
 *
 * The initial values are G(0) = 0, M(0) = max{b[i], i=0,..,n-1}, and we
 * add the constraint G(j) >= G(j-1) and M(j) >= M(j-1) for j >= 1.
 * Then the bound on x[j] is
 *
 * .. code-block:: text
 *
 *      M(j+1) <= M(j) * ( 1 + cnorm[j] ) / | A(j,j) |
 *
 *             <= M(0) * product ( ( 1 + cnorm[i] ) / |A(i,i)| )
 *                       0<=i<=j
 *
 * and we can safely call STRSV if 1/M(n) and 1/G(n) are both greater
 * than max(underflow, 1/overflow).
 * @endrst
 */
void slatrs(
    const char* uplo,
    const char* trans,
    const char* diag,
    const char* normin,
    const INT n,
    const f32* restrict A,
    const INT lda,
    f32* restrict X,
    f32* scale,
    f32* restrict cnorm,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 HALF = 0.5f;
    const f32 ONE = 1.0f;

    INT upper, notran, nounit, normin_n;
    INT i, imax, j, jfirst, jinc, jlast;
    f32 bignum, grow, rec, smlnum, sumj, tjj, tjjs = 0.0f, tmax, tscal, uscal, xbnd, xj, xmax;
    f32 work[1];

    *info = 0;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    notran = (trans[0] == 'N' || trans[0] == 'n');
    nounit = (diag[0] == 'N' || diag[0] == 'n');
    normin_n = (normin[0] == 'N' || normin[0] == 'n');

    // Test the input parameters
    if (!upper && uplo[0] != 'L' && uplo[0] != 'l') {
        *info = -1;
    } else if (!notran && trans[0] != 'T' && trans[0] != 't' && trans[0] != 'C' && trans[0] != 'c') {
        *info = -2;
    } else if (!nounit && diag[0] != 'U' && diag[0] != 'u') {
        *info = -3;
    } else if (!normin_n && normin[0] != 'Y' && normin[0] != 'y') {
        *info = -4;
    } else if (n < 0) {
        *info = -5;
    } else if (lda < (n > 1 ? n : 1)) {
        *info = -7;
    }

    if (*info != 0) {
        xerbla("SLATRS", -(*info));
        return;
    }

    // Quick return if possible
    *scale = ONE;
    if (n == 0) {
        return;
    }

    // Determine machine dependent parameters to control overflow
    smlnum = FLT_MIN / FLT_EPSILON;
    bignum = ONE / smlnum;

    if (normin_n) {
        // Compute the 1-norm of each column, not including the diagonal
        if (upper) {
            for (j = 0; j < n; j++) {
                cnorm[j] = cblas_sasum(j, &A[j * lda], 1);
            }
        } else {
            for (j = 0; j < n - 1; j++) {
                cnorm[j] = cblas_sasum(n - j - 1, &A[j + 1 + j * lda], 1);
            }
            if (n > 0) cnorm[n - 1] = ZERO;
        }
    }

    // Scale the column norms by TSCAL if the maximum element in CNORM is
    // greater than BIGNUM
    imax = cblas_isamax(n, cnorm, 1);
    tmax = cnorm[imax];
    if (tmax <= bignum) {
        tscal = ONE;
    } else {
        // Avoid NaN generation if entries in CNORM exceed the overflow threshold
        if (tmax <= FLT_MAX) {
            // Case 1: All entries in CNORM are valid floating-point numbers
            tscal = ONE / (smlnum * tmax);
            cblas_sscal(n, tscal, cnorm, 1);
        } else {
            // Case 2: At least one column norm of A cannot be represented
            // as floating-point number. Find the offdiagonal entry A( I, J )
            // with the largest absolute value. If this entry is not +/- Infinity,
            // use this value as TSCAL.
            tmax = ZERO;
            if (upper) {
                // A is upper triangular.
                for (j = 1; j < n; j++) {
                    f32 tmp = slange("M", j, 1, &A[j * lda], 1, work);
                    tmax = (tmp > tmax) ? tmp : tmax;
                }
            } else {
                // A is lower triangular.
                for (j = 0; j < n - 1; j++) {
                    f32 tmp = slange("M", n - j - 1, 1, &A[(j + 1) + j * lda], 1, work);
                    tmax = (tmp > tmax) ? tmp : tmax;
                }
            }

            if (tmax <= FLT_MAX) {
                tscal = ONE / (smlnum * tmax);
                for (j = 0; j < n; j++) {
                    if (cnorm[j] <= FLT_MAX) {
                        cnorm[j] = cnorm[j] * tscal;
                    } else {
                        // Recompute the 1-norm without introducing Infinity
                        // in the summation
                        cnorm[j] = ZERO;
                        if (upper) {
                            for (i = 0; i < j; i++) {
                                cnorm[j] = cnorm[j] + tscal * fabsf(A[i + j * lda]);
                            }
                        } else {
                            for (i = j + 1; i < n; i++) {
                                cnorm[j] = cnorm[j] + tscal * fabsf(A[i + j * lda]);
                            }
                        }
                    }
                }
            } else {
                // At least one entry of A is not a valid floating-point entry.
                // Rely on TRSV to propagate Inf and NaN.
                if (upper) {
                    cblas_strsv(CblasColMajor, CblasUpper,
                                notran ? CblasNoTrans : CblasTrans,
                                nounit ? CblasNonUnit : CblasUnit,
                                n, A, lda, X, 1);
                } else {
                    cblas_strsv(CblasColMajor, CblasLower,
                                notran ? CblasNoTrans : CblasTrans,
                                nounit ? CblasNonUnit : CblasUnit,
                                n, A, lda, X, 1);
                }
                return;
            }
        }
    }

    // Compute a bound on the computed solution vector to see if the
    // Level 2 BLAS routine DTRSV can be used
    j = cblas_isamax(n, X, 1);
    xmax = fabsf(X[j]);
    xbnd = xmax;

    if (notran) {
        // Compute the growth in A * x = b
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
        } else if (nounit) {
            // A is non-unit triangular
            // Compute GROW = 1/G(j) and XBND = 1/M(j)
            grow = ONE / (xbnd > smlnum ? xbnd : smlnum);
            xbnd = grow;
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) goto L50;
                tjj = fabsf(A[j + j * lda]);
                xbnd = (xbnd < (ONE < tjj ? ONE : tjj) * grow) ? xbnd : (ONE < tjj ? ONE : tjj) * grow;
                if (tjj + cnorm[j] >= smlnum) {
                    grow = grow * (tjj / (tjj + cnorm[j]));
                } else {
                    grow = ZERO;
                }
            }
            grow = xbnd;
        } else {
            // A is unit triangular
            grow = (ONE < ONE / (xbnd > smlnum ? xbnd : smlnum)) ? ONE : ONE / (xbnd > smlnum ? xbnd : smlnum);
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) goto L50;
                grow = grow * (ONE / (ONE + cnorm[j]));
            }
        }
L50:;
    } else {
        // Compute the growth in A**T * x = b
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
        } else if (nounit) {
            grow = ONE / (xbnd > smlnum ? xbnd : smlnum);
            xbnd = grow;
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) goto L80;
                xj = ONE + cnorm[j];
                grow = (grow < xbnd / xj) ? grow : xbnd / xj;
                tjj = fabsf(A[j + j * lda]);
                if (xj > tjj) {
                    xbnd = xbnd * (tjj / xj);
                }
            }
            grow = (grow < xbnd) ? grow : xbnd;
        } else {
            grow = (ONE < ONE / (xbnd > smlnum ? xbnd : smlnum)) ? ONE : ONE / (xbnd > smlnum ? xbnd : smlnum);
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) goto L80;
                xj = ONE + cnorm[j];
                grow = grow / xj;
            }
        }
L80:;
    }

    if ((grow * tscal) > smlnum) {
        // Use the Level 2 BLAS solve if the reciprocal of the bound on
        // elements of X is not too small
        if (upper) {
            cblas_strsv(CblasColMajor, CblasUpper,
                        notran ? CblasNoTrans : CblasTrans,
                        nounit ? CblasNonUnit : CblasUnit,
                        n, A, lda, X, 1);
        } else {
            cblas_strsv(CblasColMajor, CblasLower,
                        notran ? CblasNoTrans : CblasTrans,
                        nounit ? CblasNonUnit : CblasUnit,
                        n, A, lda, X, 1);
        }
    } else {
        // Use a Level 1 BLAS solve, scaling intermediate results

        if (xmax > bignum) {
            *scale = bignum / xmax;
            cblas_sscal(n, *scale, X, 1);
            xmax = bignum;
        }

        if (notran) {
            // Solve A * x = b
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                xj = fabsf(X[j]);
                if (nounit) {
                    tjjs = A[j + j * lda] * tscal;
                } else {
                    tjjs = tscal;
                }
                if (nounit || tscal != ONE) {
                    tjj = fabsf(tjjs);
                    if (tjj > smlnum) {
                        if (tjj < ONE) {
                            if (xj > tjj * bignum) {
                                rec = ONE / xj;
                                cblas_sscal(n, rec, X, 1);
                                *scale = *scale * rec;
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
                            *scale = *scale * rec;
                            xmax = xmax * rec;
                        }
                        X[j] = X[j] / tjjs;
                        xj = fabsf(X[j]);
                    } else {
                        // A(j,j) = 0: Set x(1:n) = 0, x(j) = 1, and scale = 0
                        for (i = 0; i < n; i++) {
                            X[i] = ZERO;
                        }
                        X[j] = ONE;
                        xj = ONE;
                        *scale = ZERO;
                        xmax = ZERO;
                    }
                }
                // Scale x if necessary to avoid overflow when adding a
                // multiple of column j of A
                if (xj > ONE) {
                    rec = ONE / xj;
                    if (cnorm[j] > (bignum - xmax) * rec) {
                        rec = rec * HALF;
                        cblas_sscal(n, rec, X, 1);
                        *scale = *scale * rec;
                    }
                } else if (xj * cnorm[j] > (bignum - xmax)) {
                    cblas_sscal(n, HALF, X, 1);
                    *scale = *scale * HALF;
                }

                if (upper) {
                    if (j > 0) {
                        cblas_saxpy(j, -X[j] * tscal, &A[j * lda], 1, X, 1);
                        i = cblas_isamax(j, X, 1);
                        xmax = fabsf(X[i]);
                    }
                } else {
                    if (j < n - 1) {
                        cblas_saxpy(n - j - 1, -X[j] * tscal, &A[j + 1 + j * lda], 1, &X[j + 1], 1);
                        i = j + 1 + cblas_isamax(n - j - 1, &X[j + 1], 1);
                        xmax = fabsf(X[i]);
                    }
                }
            }
        } else {
            // Solve A**T * x = b
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                xj = fabsf(X[j]);
                uscal = tscal;
                rec = ONE / (xmax > ONE ? xmax : ONE);
                if (cnorm[j] > (bignum - xj) * rec) {
                    rec = rec * HALF;
                    if (nounit) {
                        tjjs = A[j + j * lda] * tscal;
                    } else {
                        tjjs = tscal;
                    }
                    tjj = fabsf(tjjs);
                    if (tjj > ONE) {
                        rec = (ONE < rec * tjj) ? ONE : rec * tjj;
                        uscal = uscal / tjjs;
                    }
                    if (rec < ONE) {
                        cblas_sscal(n, rec, X, 1);
                        *scale = *scale * rec;
                        xmax = xmax * rec;
                    }
                }

                sumj = ZERO;
                if (uscal == ONE) {
                    if (upper) {
                        sumj = cblas_sdot(j, &A[j * lda], 1, X, 1);
                    } else if (j < n - 1) {
                        sumj = cblas_sdot(n - j - 1, &A[j + 1 + j * lda], 1, &X[j + 1], 1);
                    }
                } else {
                    if (upper) {
                        for (i = 0; i < j; i++) {
                            sumj = sumj + (A[i + j * lda] * uscal) * X[i];
                        }
                    } else if (j < n - 1) {
                        for (i = j + 1; i < n; i++) {
                            sumj = sumj + (A[i + j * lda] * uscal) * X[i];
                        }
                    }
                }

                if (uscal == tscal) {
                    X[j] = X[j] - sumj;
                    xj = fabsf(X[j]);
                    if (nounit) {
                        tjjs = A[j + j * lda] * tscal;
                    } else {
                        tjjs = tscal;
                    }
                    if (nounit || tscal != ONE) {
                        tjj = fabsf(tjjs);
                        if (tjj > smlnum) {
                            if (tjj < ONE) {
                                if (xj > tjj * bignum) {
                                    rec = ONE / xj;
                                    cblas_sscal(n, rec, X, 1);
                                    *scale = *scale * rec;
                                    xmax = xmax * rec;
                                }
                            }
                            X[j] = X[j] / tjjs;
                        } else if (tjj > ZERO) {
                            if (xj > tjj * bignum) {
                                rec = (tjj * bignum) / xj;
                                cblas_sscal(n, rec, X, 1);
                                *scale = *scale * rec;
                                xmax = xmax * rec;
                            }
                            X[j] = X[j] / tjjs;
                        } else {
                            for (i = 0; i < n; i++) {
                                X[i] = ZERO;
                            }
                            X[j] = ONE;
                            *scale = ZERO;
                            xmax = ZERO;
                        }
                    }
                } else {
                    X[j] = X[j] / tjjs - sumj;
                }
                xmax = (xmax > fabsf(X[j])) ? xmax : fabsf(X[j]);
            }
        }
        *scale = *scale / tscal;
    }

    // Scale the column norms by 1/TSCAL for return
    if (tscal != ONE) {
        cblas_sscal(n, ONE / tscal, cnorm, 1);
    }
}
