/**
 * @file clatrs.c
 * @brief CLATRS solves a triangular system of equations with the scale factor set to prevent overflow.
 */

#include <math.h>
#include <float.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CLATRS solves one of the triangular systems
 * @rst
 * .. code-block:: text
 *
 *     A * x = s*b,  A**T * x = s*b,  or  A**H * x = s*b,
 * @endrst
 * with scaling to prevent overflow. Here A is an upper or lower
 * triangular matrix, A**T denotes the transpose of A, A**H denotes the
 * conjugate transpose of A, x and b are n-element vectors, and s is a
 * scaling factor, usually less than or equal to 1, chosen so that the
 * components of x will be less than the overflow threshold. If the
 * unscaled problem will not cause overflow, the Level 2 BLAS routine
 * CTRSV is called. If the matrix A is singular (A(j,j) = 0 for some j),
 * then s is set to 0 and a non-trivial solution to A*x = 0 is returned.
 *
 * @param[in]     uplo   Specifies whether the matrix A is upper or lower triangular.
 *                       - `'U'`: Upper triangular
 *                       - `'L'`: Lower triangular
 * @param[in]     trans  Specifies the operation applied to A.
 *                       - `'N'`: Solve A * x = s*b (No transpose)
 *                       - `'T'`: Solve A**T * x = s*b (Transpose)
 *                       - `'C'`: Solve A**H * x = s*b (Conjugate transpose)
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
 *                       A * x = s*b, A**T * x = s*b, or A**H * x = s*b.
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
 * A rough bound on x is computed; if that is less than overflow, CTRSV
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
 * Since ``|x[j]| <= M(j+1)``, we use the Level 2 BLAS routine CTRSV if the
 * reciprocal of the largest M(j), j=1,..,n, is larger than
 * max(underflow, 1/overflow).
 *
 * The bound on x[j] is also used to determine when a step in the
 * columnwise method can be performed without fear of overflow. If
 * the computed bound is greater than a large constant, x is scaled to
 * prevent overflow, but if the bound overflows, x is set to 0, x[j] to
 * 1, and ``scale`` to 0, and a non-trivial solution to A*x = 0 is found.
 *
 * Similarly, a row-wise scheme is used to solve A**T*x = b or
 * A**H*x = b. The basic algorithm for A upper triangular is
 *
 * .. code-block:: text
 *
 *      for j = 0, ..., n-1
 *           x[j] := ( b[j] - A[0:j-1,j]' * x[0:j-1] ) / A(j,j)
 *      end
 *
 * We simultaneously compute two bounds
 *
 * .. code-block:: text
 *
 *      G(j) = bound on ( b[i] - A[0:i-1,i]' * x[0:i-1] ), 0<=i<j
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
 * and we can safely call CTRSV if 1/M(n) and 1/G(n) are both greater
 * than max(underflow, 1/overflow).
 * @endrst
 */
void clatrs(
    const char* uplo,
    const char* trans,
    const char* diag,
    const char* normin,
    const INT n,
    const c64* restrict A,
    const INT lda,
    c64* restrict X,
    f32* scale,
    f32* restrict cnorm,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 HALF = 0.5f;
    const f32 ONE = 1.0f;
    const f32 TWO = 2.0f;

    INT upper, notran, nounit, normin_n;
    INT i, imax, j, jfirst, jinc, jlast;
    f32 bignum, grow, rec, smlnum, tjj, tmax, tscal, xbnd, xj, xmax;
    c64 csumj, tjjs = 0.0f, uscal;

    *info = 0;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    notran = (trans[0] == 'N' || trans[0] == 'n');
    nounit = (diag[0] == 'N' || diag[0] == 'n');
    normin_n = (normin[0] == 'N' || normin[0] == 'n');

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
        xerbla("CLATRS", -(*info));
        return;
    }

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
                cnorm[j] = cblas_scasum(j, &A[j * lda], 1);
            }
        } else {
            for (j = 0; j < n - 1; j++) {
                cnorm[j] = cblas_scasum(n - j - 1, &A[j + 1 + j * lda], 1);
            }
            if (n > 0) cnorm[n - 1] = ZERO;
        }
    }

    // Scale the column norms by TSCAL if the maximum element in CNORM is
    // greater than BIGNUM/2
    imax = cblas_isamax(n, cnorm, 1);
    tmax = cnorm[imax];
    if (tmax <= bignum * HALF) {
        tscal = ONE;
    } else {
        if (tmax <= FLT_MAX) {
            // Case 1: All entries in CNORM are valid floating-point numbers
            tscal = HALF / (smlnum * tmax);
            cblas_sscal(n, tscal, cnorm, 1);
        } else {
            // Case 2: At least one column norm of A cannot be represented
            // as a floating-point number. Find the maximum offdiagonal
            // absolute value max( |Re(A(i,j))|, |Im(A(i,j))| ).
            tmax = ZERO;
            if (upper) {
                for (j = 1; j < n; j++) {
                    for (i = 0; i < j; i++) {
                        f32 re = fabsf(crealf(A[i + j * lda]));
                        f32 im = fabsf(cimagf(A[i + j * lda]));
                        tmax = (tmax > re) ? tmax : re;
                        tmax = (tmax > im) ? tmax : im;
                    }
                }
            } else {
                for (j = 0; j < n - 1; j++) {
                    for (i = j + 1; i < n; i++) {
                        f32 re = fabsf(crealf(A[i + j * lda]));
                        f32 im = fabsf(cimagf(A[i + j * lda]));
                        tmax = (tmax > re) ? tmax : re;
                        tmax = (tmax > im) ? tmax : im;
                    }
                }
            }

            if (tmax <= FLT_MAX) {
                tscal = ONE / (smlnum * tmax);
                for (j = 0; j < n; j++) {
                    if (cnorm[j] <= FLT_MAX) {
                        cnorm[j] = cnorm[j] * tscal;
                    } else {
                        // Recompute the 1-norm without introducing Infinity
                        f32 tscal2 = TWO * tscal;
                        cnorm[j] = ZERO;
                        if (upper) {
                            for (i = 0; i < j; i++) {
                                cnorm[j] = cnorm[j] + tscal2 * cabs2f(A[i + j * lda]);
                            }
                        } else {
                            for (i = j + 1; i < n; i++) {
                                cnorm[j] = cnorm[j] + tscal2 * cabs2f(A[i + j * lda]);
                            }
                        }
                        tscal = tscal2 * HALF;
                    }
                }
            } else {
                // At least one entry of A is not a valid floating-point
                // entry. Rely on TRSV to propagate Inf and NaN.
                CBLAS_TRANSPOSE cblas_trans;
                if (notran) cblas_trans = CblasNoTrans;
                else if (trans[0] == 'T' || trans[0] == 't') cblas_trans = CblasTrans;
                else cblas_trans = CblasConjTrans;

                cblas_ctrsv(CblasColMajor,
                            upper ? CblasUpper : CblasLower,
                            cblas_trans,
                            nounit ? CblasNonUnit : CblasUnit,
                            n, A, lda, X, 1);
                return;
            }
        }
    }

    // Compute a bound on the computed solution vector to see if the
    // Level 2 BLAS routine CTRSV can be used
    xmax = ZERO;
    for (j = 0; j < n; j++) {
        f32 temp = cabs2f(X[j]);
        xmax = (xmax > temp) ? xmax : temp;
    }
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
            grow = HALF / (xbnd > smlnum ? xbnd : smlnum);
            xbnd = grow;
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) goto L60;
                tjjs = A[j + j * lda];
                tjj = cabs1f(tjjs);
                if (tjj >= smlnum) {
                    // M(j) = G(j-1) / abs(A(j,j))
                    xbnd = (xbnd < ((ONE < tjj ? ONE : tjj) * grow))
                         ? xbnd : ((ONE < tjj ? ONE : tjj) * grow);
                } else {
                    // M(j) could overflow, set XBND to 0.
                    xbnd = ZERO;
                }
                if (tjj + cnorm[j] >= smlnum) {
                    grow = grow * (tjj / (tjj + cnorm[j]));
                } else {
                    grow = ZERO;
                }
            }
            grow = xbnd;
        } else {
            // A is unit triangular
            grow = (ONE < HALF / (xbnd > smlnum ? xbnd : smlnum))
                 ? ONE : HALF / (xbnd > smlnum ? xbnd : smlnum);
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) goto L60;
                grow = grow * (ONE / (ONE + cnorm[j]));
            }
        }
L60:;
    } else {
        // Compute the growth in A**T * x = b or A**H * x = b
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
            grow = HALF / (xbnd > smlnum ? xbnd : smlnum);
            xbnd = grow;
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) goto L90;
                xj = ONE + cnorm[j];
                grow = (grow < xbnd / xj) ? grow : xbnd / xj;
                tjjs = A[j + j * lda];
                tjj = cabs1f(tjjs);
                if (tjj >= smlnum) {
                    // M(j) = M(j-1)*( 1 + CNORM(j) ) / abs(A(j,j))
                    if (xj > tjj) {
                        xbnd = xbnd * (tjj / xj);
                    }
                } else {
                    // M(j) could overflow, set XBND to 0.
                    xbnd = ZERO;
                }
            }
            grow = (grow < xbnd) ? grow : xbnd;
        } else {
            grow = (ONE < HALF / (xbnd > smlnum ? xbnd : smlnum))
                 ? ONE : HALF / (xbnd > smlnum ? xbnd : smlnum);
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                if (grow <= smlnum) goto L90;
                xj = ONE + cnorm[j];
                grow = grow / xj;
            }
        }
L90:;
    }

    if ((grow * tscal) > smlnum) {
        // Use the Level 2 BLAS solve if the reciprocal of the bound on
        // elements of X is not too small
        CBLAS_TRANSPOSE cblas_trans;
        if (notran) cblas_trans = CblasNoTrans;
        else if (trans[0] == 'T' || trans[0] == 't') cblas_trans = CblasTrans;
        else cblas_trans = CblasConjTrans;

        cblas_ctrsv(CblasColMajor,
                    upper ? CblasUpper : CblasLower,
                    cblas_trans,
                    nounit ? CblasNonUnit : CblasUnit,
                    n, A, lda, X, 1);
    } else {
        // Use a Level 1 BLAS solve, scaling intermediate results

        if (xmax > bignum * HALF) {
            // Scale X so that its components are less than or equal to
            // BIGNUM in absolute value
            *scale = (bignum * HALF) / xmax;
            cblas_csscal(n, *scale, X, 1);
            xmax = bignum;
        } else {
            xmax = xmax * TWO;
        }

        if (notran) {
            // Solve A * x = b
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                xj = cabs1f(X[j]);
                if (nounit) {
                    tjjs = A[j + j * lda] * tscal;
                } else {
                    tjjs = tscal;
                }
                if (nounit || tscal != ONE) {
                    tjj = cabs1f(tjjs);
                    if (tjj > smlnum) {
                        if (tjj < ONE) {
                            if (xj > tjj * bignum) {
                                rec = ONE / xj;
                                cblas_csscal(n, rec, X, 1);
                                *scale = *scale * rec;
                                xmax = xmax * rec;
                            }
                        }
                        X[j] = cladiv(X[j], tjjs);
                        xj = cabs1f(X[j]);
                    } else if (tjj > ZERO) {
                        if (xj > tjj * bignum) {
                            rec = (tjj * bignum) / xj;
                            if (cnorm[j] > ONE) {
                                rec = rec / cnorm[j];
                            }
                            cblas_csscal(n, rec, X, 1);
                            *scale = *scale * rec;
                            xmax = xmax * rec;
                        }
                        X[j] = cladiv(X[j], tjjs);
                        xj = cabs1f(X[j]);
                    } else {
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
                        cblas_csscal(n, rec, X, 1);
                        *scale = *scale * rec;
                    }
                } else if (xj * cnorm[j] > (bignum - xmax)) {
                    cblas_csscal(n, HALF, X, 1);
                    *scale = *scale * HALF;
                }

                if (upper) {
                    if (j > 0) {
                        c64 alpha = -X[j] * tscal;
                        cblas_caxpy(j, &alpha, &A[j * lda], 1, X, 1);
                        i = cblas_icamax(j, X, 1);
                        xmax = cabs1f(X[i]);
                    }
                } else {
                    if (j < n - 1) {
                        c64 alpha = -X[j] * tscal;
                        cblas_caxpy(n - j - 1, &alpha, &A[j + 1 + j * lda], 1, &X[j + 1], 1);
                        i = j + 1 + cblas_icamax(n - j - 1, &X[j + 1], 1);
                        xmax = cabs1f(X[i]);
                    }
                }
            }

        } else if (trans[0] == 'T' || trans[0] == 't') {
            // Solve A**T * x = b
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                xj = cabs1f(X[j]);
                uscal = tscal;
                rec = ONE / (xmax > ONE ? xmax : ONE);
                if (cnorm[j] > (bignum - xj) * rec) {
                    rec = rec * HALF;
                    if (nounit) {
                        tjjs = A[j + j * lda] * tscal;
                    } else {
                        tjjs = tscal;
                    }
                    tjj = cabs1f(tjjs);
                    if (tjj > ONE) {
                        rec = (ONE < rec * tjj) ? ONE : rec * tjj;
                        uscal = cladiv(uscal, tjjs);
                    }
                    if (rec < ONE) {
                        cblas_csscal(n, rec, X, 1);
                        *scale = *scale * rec;
                        xmax = xmax * rec;
                    }
                }

                csumj = ZERO;
                if (crealf(uscal) == ONE && cimagf(uscal) == 0.0f) {
                    // If the scaling needed for A in the dot product is 1,
                    // call CDOTU to perform the dot product
                    if (upper) {
                        cblas_cdotu_sub(j, &A[j * lda], 1, X, 1, &csumj);
                    } else if (j < n - 1) {
                        cblas_cdotu_sub(n - j - 1, &A[j + 1 + j * lda], 1, &X[j + 1], 1, &csumj);
                    }
                } else {
                    // Otherwise, use in-line code for the dot product
                    if (upper) {
                        for (i = 0; i < j; i++) {
                            csumj = csumj + (A[i + j * lda] * uscal) * X[i];
                        }
                    } else if (j < n - 1) {
                        for (i = j + 1; i < n; i++) {
                            csumj = csumj + (A[i + j * lda] * uscal) * X[i];
                        }
                    }
                }

                if (crealf(uscal) == tscal && cimagf(uscal) == 0.0f) {
                    // Compute x(j) := ( x(j) - CSUMJ ) / A(j,j)
                    X[j] = X[j] - csumj;
                    xj = cabs1f(X[j]);
                    if (nounit) {
                        tjjs = A[j + j * lda] * tscal;
                    } else {
                        tjjs = tscal;
                    }
                    if (nounit || tscal != ONE) {
                        tjj = cabs1f(tjjs);
                        if (tjj > smlnum) {
                            if (tjj < ONE) {
                                if (xj > tjj * bignum) {
                                    rec = ONE / xj;
                                    cblas_csscal(n, rec, X, 1);
                                    *scale = *scale * rec;
                                    xmax = xmax * rec;
                                }
                            }
                            X[j] = cladiv(X[j], tjjs);
                        } else if (tjj > ZERO) {
                            if (xj > tjj * bignum) {
                                rec = (tjj * bignum) / xj;
                                cblas_csscal(n, rec, X, 1);
                                *scale = *scale * rec;
                                xmax = xmax * rec;
                            }
                            X[j] = cladiv(X[j], tjjs);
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
                    // Compute x(j) := x(j) / A(j,j) - CSUMJ
                    X[j] = cladiv(X[j], tjjs) - csumj;
                }
                xmax = (xmax > cabs1f(X[j])) ? xmax : cabs1f(X[j]);
            }

        } else {
            // Solve A**H * x = b
            for (j = jfirst; jinc > 0 ? j <= jlast : j >= jlast; j += jinc) {
                xj = cabs1f(X[j]);
                uscal = tscal;
                rec = ONE / (xmax > ONE ? xmax : ONE);
                if (cnorm[j] > (bignum - xj) * rec) {
                    rec = rec * HALF;
                    if (nounit) {
                        tjjs = conjf(A[j + j * lda]) * tscal;
                    } else {
                        tjjs = tscal;
                    }
                    tjj = cabs1f(tjjs);
                    if (tjj > ONE) {
                        rec = (ONE < rec * tjj) ? ONE : rec * tjj;
                        uscal = cladiv(uscal, tjjs);
                    }
                    if (rec < ONE) {
                        cblas_csscal(n, rec, X, 1);
                        *scale = *scale * rec;
                        xmax = xmax * rec;
                    }
                }

                csumj = ZERO;
                if (crealf(uscal) == ONE && cimagf(uscal) == 0.0f) {
                    // If the scaling needed for A in the dot product is 1,
                    // call CDOTC to perform the dot product.
                    if (upper) {
                        cblas_cdotc_sub(j, &A[j * lda], 1, X, 1, &csumj);
                    } else if (j < n - 1) {
                        cblas_cdotc_sub(n - j - 1, &A[j + 1 + j * lda], 1, &X[j + 1], 1, &csumj);
                    }
                } else {
                    // Otherwise, use in-line code for the dot product
                    if (upper) {
                        for (i = 0; i < j; i++) {
                            csumj = csumj + (conjf(A[i + j * lda]) * uscal) * X[i];
                        }
                    } else if (j < n - 1) {
                        for (i = j + 1; i < n; i++) {
                            csumj = csumj + (conjf(A[i + j * lda]) * uscal) * X[i];
                        }
                    }
                }

                if (crealf(uscal) == tscal && cimagf(uscal) == 0.0f) {
                    // Compute x(j) := ( x(j) - CSUMJ ) / conj(A(j,j))
                    X[j] = X[j] - csumj;
                    xj = cabs1f(X[j]);
                    if (nounit) {
                        tjjs = conjf(A[j + j * lda]) * tscal;
                    } else {
                        tjjs = tscal;
                    }
                    if (nounit || tscal != ONE) {
                        tjj = cabs1f(tjjs);
                        if (tjj > smlnum) {
                            if (tjj < ONE) {
                                if (xj > tjj * bignum) {
                                    rec = ONE / xj;
                                    cblas_csscal(n, rec, X, 1);
                                    *scale = *scale * rec;
                                    xmax = xmax * rec;
                                }
                            }
                            X[j] = cladiv(X[j], tjjs);
                        } else if (tjj > ZERO) {
                            if (xj > tjj * bignum) {
                                rec = (tjj * bignum) / xj;
                                cblas_csscal(n, rec, X, 1);
                                *scale = *scale * rec;
                                xmax = xmax * rec;
                            }
                            X[j] = cladiv(X[j], tjjs);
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
                    // Compute x(j) := x(j) / conj(A(j,j)) - CSUMJ
                    X[j] = cladiv(X[j], tjjs) - csumj;
                }
                xmax = (xmax > cabs1f(X[j])) ? xmax : cabs1f(X[j]);
            }
        }
        *scale = *scale / tscal;
    }

    // Scale the column norms by 1/TSCAL for return
    if (tscal != ONE) {
        cblas_sscal(n, ONE / tscal, cnorm, 1);
    }
}
