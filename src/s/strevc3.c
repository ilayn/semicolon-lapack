/**
 * @file strevc3.c
 * @brief STREVC3 computes eigenvectors of a real upper quasi-triangular matrix.
 */

#include "semicolon_lapack_single.h"
#include "lapack_tuning.h"
#include <math.h>
#include <float.h>
#include "semicolon_cblas.h"

#define NBMIN 8
#define NBMAX 128

/**
 * STREVC3 computes some or all of the right and/or left eigenvectors of
 * a real upper quasi-triangular matrix T.
 * Matrices of this type are produced by the Schur factorization of
 * a real general matrix:  `A = Q*T*Q**T`, as computed by SHSEQR.
 *
 * The right eigenvector x and the left eigenvector y of T corresponding
 * to an eigenvalue w are defined by:
 * @rst
 * .. code-block:: text
 *
 *     T*x = w*x,     (y**T)*T = w*(y**T)
 * @endrst
 * where `y**T` denotes the transpose of the vector y.
 * The eigenvalues are not input to this routine, but are read directly
 * from the diagonal blocks of T.
 *
 * This routine returns the matrices X and/or Y of right and left
 * eigenvectors of T, or the products `Q*X` and/or `Q*Y`, where Q is an
 * input matrix.  If Q is the orthogonal factor that reduces a matrix
 * A to Schur form T, then `Q*X` and `Q*Y` are the matrices of right and
 * left eigenvectors of A.
 *
 * This uses a Level 3 BLAS version of the back transformation.
 *
 * @param[in]     side
 *                       - `'R'`: compute right eigenvectors only;
 *                       - `'L'`: compute left eigenvectors only;
 *                       - `'B'`: compute both right and left eigenvectors.
 * @param[in]     howmny
 *                       - `'A'`: compute all right and/or left eigenvectors;
 *                       - `'B'`: compute all right and/or left eigenvectors,
 *                         backtransformed by the matrices in `VR` and/or `VL`;
 *                       - `'S'`: compute selected right and/or left eigenvectors,
 *                         as indicated by the array `select`.
 * @param[in,out] select Array of dimension `(n)`.
 *                       If `howmny='S'`, `select` specifies the eigenvectors to be
 *                       computed.
 *                       If w(j) is a real eigenvalue, the corresponding real
 *                       eigenvector is computed if `select[j]` is nonzero.
 *                       If w(j) and w(j+1) are the real and imaginary parts of a
 *                       complex eigenvalue, the corresponding complex eigenvector is
 *                       computed if either `select[j]` or `select[j+1]` is nonzero, and
 *                       on exit `select[j]` is set to 1 and `select[j+1]` is set to
 *                       0.
 *                       Not referenced if `howmny='A'` or `'B'`.
 * @param[in]     n      The order of the matrix T. `n>=0`.
 * @param[in]     T      Array of dimension `(ldt,n)`.
 *                       The upper quasi-triangular matrix T in Schur canonical form.
 * @param[in]     ldt    The leading dimension of the array `T`. `ldt>=max(1,n)`.
 * @param[in,out] VL     Array of dimension `(ldvl,mm)`.
 *                       On entry, if `side='L'` or `'B'` and `howmny='B'`, `VL` must
 *                       contain an `n`-by-`n` matrix Q (usually the orthogonal matrix Q
 *                       of Schur vectors returned by SHSEQR).
 *                       On exit, if `side='L'` or `'B'`, `VL` contains:
 *                       - if `howmny='A'`, the matrix Y of left eigenvectors of T;
 *                       - if `howmny='B'`, the matrix `Q*Y`;
 *                       - if `howmny='S'`, the left eigenvectors of T specified by
 *                         `select`, stored consecutively in the columns
 *                         of `VL`, in the same order as their
 *                         eigenvalues.
 *                       .
 *                       A complex eigenvector corresponding to a complex eigenvalue
 *                       is stored in two consecutive columns, the first holding the
 *                       real part, and the second the imaginary part.
 *                       Not referenced if `side='R'`.
 * @param[in]     ldvl   The leading dimension of the array `VL`.  `ldvl>=1`, and if
 *                       `side='L'` or `'B'`, `ldvl>=n`.
 * @param[in,out] VR     Array of dimension `(ldvr,mm)`.
 *                       On entry, if `side='R'` or `'B'` and `howmny='B'`, `VR` must
 *                       contain an `n`-by-`n` matrix Q (usually the orthogonal matrix Q
 *                       of Schur vectors returned by SHSEQR).
 *                       On exit, if `side='R'` or `'B'`, `VR` contains:
 *                       - if `howmny='A'`, the matrix X of right eigenvectors of T;
 *                       - if `howmny='B'`, the matrix `Q*X`;
 *                       - if `howmny='S'`, the right eigenvectors of T specified by
 *                         `select`, stored consecutively in the columns
 *                         of `VR`, in the same order as their
 *                         eigenvalues.
 *                       .
 *                       A complex eigenvector corresponding to a complex eigenvalue
 *                       is stored in two consecutive columns, the first holding the
 *                       real part and the second the imaginary part.
 *                       Not referenced if `side='L'`.
 * @param[in]     ldvr   The leading dimension of the array `VR`.  `ldvr>=1`, and if
 *                       `side='R'` or `'B'`, `ldvr>=n`.
 * @param[in]     mm     The number of columns in the arrays `VL` and/or `VR`. `mm>=m`.
 * @param[out]    m      The number of columns in the arrays `VL` and/or `VR` actually
 *                       used to store the eigenvectors.
 *                       If `howmny='A'` or `'B'`, `m` is set to `n`.
 *                       Each selected real eigenvector occupies one column and each
 *                       selected complex eigenvector occupies two columns.
 * @param[out]    work   Array of dimension `(max(1,lwork))`.
 * @param[in]     lwork  The dimension of array `work`. `lwork>=max(1,3*n)`.
 *                       For optimum performance, `lwork>=n+2*n*nb`, where `nb` is
 *                       the optimal blocksize.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The algorithm used in this program is basically backward (forward)
 * substitution, with scaling to make the code robust against
 * possible overflow.
 *
 * Each eigenvector is normalized so that the element of largest
 * magnitude has magnitude 1; here the magnitude of a complex number
 * (x,y) is taken to be ``|x| + |y|``.
 * @endrst
 */
SEMICOLON_API void strevc3(const char* side, const char* howmny, INT* select,
                           const INT n, f32* T, const INT ldt,
                           f32* VL, const INT ldvl,
                           f32* VR, const INT ldvr,
                           const INT mm, INT* m,
                           f32* work, const INT lwork, INT* info)
{
    const f32 zero = 0.0f;
    const f32 one = 1.0f;

    INT bothv, rightv, leftv;
    INT allv, over, somev;
    INT lquery;
    INT i, j, k, ki, ki2, is, ip, ii;
    INT j1, j2, jnxt, ierr;
    INT iv, nb, maxwrk;
    f32 beta, bignum, emax, rec, remax, scale;
    f32 smin, smlnum, ulp, unfl, vcrit, vmax, wi, wr, xnorm;
    f32 x[4];
    INT iscomplex[NBMAX];
    INT pair;

    /* Decode and test the input parameters */
    bothv = (side[0] == 'B' || side[0] == 'b');
    rightv = (side[0] == 'R' || side[0] == 'r') || bothv;
    leftv = (side[0] == 'L' || side[0] == 'l') || bothv;

    allv = (howmny[0] == 'A' || howmny[0] == 'a');
    over = (howmny[0] == 'B' || howmny[0] == 'b');
    somev = (howmny[0] == 'S' || howmny[0] == 's');

    *info = 0;

    nb = lapack_get_nb("TREVC");
    maxwrk = n + 2 * n * nb;
    if (maxwrk < 1) maxwrk = 1;
    work[0] = (f32)maxwrk;
    lquery = (lwork == -1);

    if (!rightv && !leftv) {
        *info = -1;
    } else if (!allv && !over && !somev) {
        *info = -2;
    } else if (n < 0) {
        *info = -4;
    } else if (ldt < (n > 1 ? n : 1)) {
        *info = -6;
    } else if (ldvl < 1 || (leftv && ldvl < n)) {
        *info = -8;
    } else if (ldvr < 1 || (rightv && ldvr < n)) {
        *info = -10;
    } else if (lwork < (3 * n > 1 ? 3 * n : 1) && !lquery) {
        *info = -14;
    } else {
        /* Set M to the number of columns required to store the selected
         * eigenvectors, standardize the array SELECT if necessary, and
         * test MM. */
        if (somev) {
            *m = 0;
            pair = 0;
            for (j = 0; j < n; j++) {
                if (pair) {
                    pair = 0;
                    select[j] = 0;
                } else {
                    if (j < n - 1) {
                        if (T[(j + 1) + j * ldt] == zero) {
                            if (select[j])
                                (*m)++;
                        } else {
                            pair = 1;
                            if (select[j] || select[j + 1]) {
                                select[j] = 1;
                                *m += 2;
                            }
                        }
                    } else {
                        if (select[n - 1])
                            (*m)++;
                    }
                }
            }
        } else {
            *m = n;
        }

        if (mm < *m) {
            *info = -11;
        }
    }

    if (*info != 0) {
        xerbla("STREVC3", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (n == 0)
        return;

    /* Use blocked version of back-transformation if sufficient workspace.
     * Zero-out the workspace to avoid potential NaN propagation. */
    if (over && lwork >= n + 2 * n * NBMIN) {
        nb = (lwork - n) / (2 * n);
        if (nb > NBMAX) nb = NBMAX;
        slaset("F", n, 1 + 2 * nb, zero, zero, work, n);
    } else {
        nb = 1;
    }

    /* Set the constants to control overflow */
    unfl = slamch("S");
    ulp = slamch("P");
    smlnum = unfl * ((f32)n / ulp);
    bignum = (one - ulp) / smlnum;

    /* Compute 1-norm of each column of strictly upper triangular
     * part of T to control overflow in triangular solver. */
    work[0] = zero;
    for (j = 1; j < n; j++) {
        work[j] = zero;
        for (i = 0; i < j; i++) {
            work[j] += fabsf(T[i + j * ldt]);
        }
    }

    /* ============================================================
     * Compute right eigenvectors.
     */
    if (rightv) {
        /* IV is index of column in current block.
         * For complex right vector, uses IV-1 for real part and IV for complex part.
         * Non-blocked version always uses IV=1;
         * blocked     version starts with IV=NB-1, goes down to 0 or 1.
         * (Note the "0-th" column is used for 1-norms computed above.) */
        iv = 1;
        if (nb > 2) {
            iv = nb - 1;
        }

        ip = 0;
        is = *m - 1;

        for (ki = n - 1; ki >= 0; ki--) {
            if (ip == -1) {
                /* previous iteration (ki+1) was second of conjugate pair,
                 * so this ki is first of conjugate pair; skip to end of loop */
                ip = 1;
                continue;
            } else if (ki == 0) {
                /* Last column, so this ki must be real eigenvalue */
                ip = 0;
            } else if (T[ki + (ki - 1) * ldt] == zero) {
                /* Zero on sub-diagonal, so this ki is real eigenvalue */
                ip = 0;
            } else {
                /* Non-zero on sub-diagonal, so this ki is second of conjugate pair */
                ip = -1;
            }

            if (somev) {
                if (ip == 0) {
                    if (!select[ki])
                        continue;
                } else {
                    if (!select[ki - 1])
                        continue;
                }
            }

            /* Compute the ki-th eigenvalue (wr, wi) */
            wr = T[ki + ki * ldt];
            wi = zero;
            if (ip != 0) {
                wi = sqrtf(fabsf(T[ki + (ki - 1) * ldt])) *
                     sqrtf(fabsf(T[(ki - 1) + ki * ldt]));
            }
            smin = ulp * (fabsf(wr) + fabsf(wi));
            smin = (smin > smlnum) ? smin : smlnum;

            if (ip == 0) {
                /* --------------------------------------------------------
                 * Real right eigenvector
                 */
                work[ki + (iv + 1) * n] = one;

                /* Form right-hand side */
                for (k = 0; k < ki; k++) {
                    work[k + (iv + 1) * n] = -T[k + ki * ldt];
                }

                /* Solve upper quasi-triangular system:
                 * [T(0:ki-1, 0:ki-1) - wr] * X = scale * work */
                jnxt = ki - 1;
                for (j = ki - 1; j >= 0; j--) {
                    if (j > jnxt)
                        continue;
                    j1 = j;
                    j2 = j;
                    jnxt = j - 1;
                    if (j > 0) {
                        if (T[j + (j - 1) * ldt] != zero) {
                            j1 = j - 1;
                            jnxt = j - 2;
                        }
                    }

                    if (j1 == j2) {
                        /* 1-by-1 diagonal block */
                        slaln2(0, 1, 1, smin, one, &T[j + j * ldt], ldt,
                               one, one, &work[j + (iv + 1) * n], n, wr, zero,
                               x, 2, &scale, &xnorm, &ierr);

                        /* Scale X(0,0) to avoid overflow when updating
                         * the right-hand side */
                        if (xnorm > one) {
                            if (work[j] > bignum / xnorm) {
                                x[0] = x[0] / xnorm;
                                scale = scale / xnorm;
                            }
                        }

                        /* Scale if necessary */
                        if (scale != one) {
                            cblas_sscal(ki + 1, scale, &work[(iv + 1) * n], 1);
                        }
                        work[j + (iv + 1) * n] = x[0];

                        /* Update right-hand side */
                        cblas_saxpy(j, -x[0], &T[j * ldt], 1, &work[(iv + 1) * n], 1);

                    } else {
                        /* 2-by-2 diagonal block */
                        slaln2(0, 2, 1, smin, one, &T[(j - 1) + (j - 1) * ldt], ldt,
                               one, one, &work[(j - 1) + (iv + 1) * n], n, wr, zero,
                               x, 2, &scale, &xnorm, &ierr);

                        /* Scale X(0,0) and X(1,0) to avoid overflow when
                         * updating the right-hand side. */
                        if (xnorm > one) {
                            beta = work[j - 1] > work[j] ? work[j - 1] : work[j];
                            if (beta > bignum / xnorm) {
                                x[0] = x[0] / xnorm;
                                x[1] = x[1] / xnorm;
                                scale = scale / xnorm;
                            }
                        }

                        /* Scale if necessary */
                        if (scale != one) {
                            cblas_sscal(ki + 1, scale, &work[(iv + 1) * n], 1);
                        }
                        work[(j - 1) + (iv + 1) * n] = x[0];
                        work[j + (iv + 1) * n] = x[1];

                        /* Update right-hand side */
                        cblas_saxpy(j - 1, -x[0], &T[(j - 1) * ldt], 1, &work[(iv + 1) * n], 1);
                        cblas_saxpy(j - 1, -x[1], &T[j * ldt], 1, &work[(iv + 1) * n], 1);
                    }
                }

                /* Copy the vector x or Q*x to VR and normalize */
                if (!over) {
                    /* No back-transform: copy x to VR and normalize */
                    cblas_scopy(ki + 1, &work[(iv + 1) * n], 1, &VR[is * ldvr], 1);

                    ii = cblas_isamax(ki + 1, &VR[is * ldvr], 1);
                    remax = one / fabsf(VR[ii + is * ldvr]);
                    cblas_sscal(ki + 1, remax, &VR[is * ldvr], 1);

                    for (k = ki + 1; k < n; k++) {
                        VR[k + is * ldvr] = zero;
                    }

                } else if (nb == 1) {
                    /* Version 1: back-transform each vector with GEMV, Q*x */
                    if (ki > 0) {
                        cblas_sgemv(CblasColMajor, CblasNoTrans, n, ki,
                                    one, VR, ldvr, &work[(iv + 1) * n], 1,
                                    work[ki + (iv + 1) * n], &VR[ki * ldvr], 1);
                    }

                    ii = cblas_isamax(n, &VR[ki * ldvr], 1);
                    remax = one / fabsf(VR[ii + ki * ldvr]);
                    cblas_sscal(n, remax, &VR[ki * ldvr], 1);

                } else {
                    /* Version 2: back-transform block of vectors with GEMM
                     * Zero out below vector */
                    for (k = ki + 1; k < n; k++) {
                        work[k + (iv + 1) * n] = zero;
                    }
                    iscomplex[iv] = ip;
                    /* back-transform and normalization is done below */
                }

            } else {
                /* --------------------------------------------------------
                 * Complex right eigenvector.
                 *
                 * Initial solve
                 * [(T(ki-1,ki-1) T(ki-1,ki)) - (wr + i*wi)] * X = 0
                 * [(T(ki,ki-1)   T(ki,ki)  )              ]
                 */
                if (fabsf(T[(ki - 1) + ki * ldt]) >= fabsf(T[ki + (ki - 1) * ldt])) {
                    work[(ki - 1) + iv * n] = one;
                    work[ki + (iv + 1) * n] = wi / T[(ki - 1) + ki * ldt];
                } else {
                    work[(ki - 1) + iv * n] = -wi / T[ki + (ki - 1) * ldt];
                    work[ki + (iv + 1) * n] = one;
                }
                work[ki + iv * n] = zero;
                work[(ki - 1) + (iv + 1) * n] = zero;

                /* Form right-hand side */
                for (k = 0; k < ki - 1; k++) {
                    work[k + iv * n] = -work[(ki - 1) + iv * n] * T[k + (ki - 1) * ldt];
                    work[k + (iv + 1) * n] = -work[ki + (iv + 1) * n] * T[k + ki * ldt];
                }

                /* Solve upper quasi-triangular system:
                 * [T(0:ki-2, 0:ki-2) - (wr+i*wi)] * X = scale * (work + i*work2) */
                jnxt = ki - 2;
                for (j = ki - 2; j >= 0; j--) {
                    if (j > jnxt)
                        continue;
                    j1 = j;
                    j2 = j;
                    jnxt = j - 1;
                    if (j > 0) {
                        if (T[j + (j - 1) * ldt] != zero) {
                            j1 = j - 1;
                            jnxt = j - 2;
                        }
                    }

                    if (j1 == j2) {
                        /* 1-by-1 diagonal block */
                        slaln2(0, 1, 2, smin, one, &T[j + j * ldt], ldt,
                               one, one, &work[j + iv * n], n, wr, wi,
                               x, 2, &scale, &xnorm, &ierr);

                        /* Scale X(0,0) and X(0,1) to avoid overflow when
                         * updating the right-hand side. */
                        if (xnorm > one) {
                            if (work[j] > bignum / xnorm) {
                                x[0] = x[0] / xnorm;
                                x[2] = x[2] / xnorm;
                                scale = scale / xnorm;
                            }
                        }

                        /* Scale if necessary */
                        if (scale != one) {
                            cblas_sscal(ki + 1, scale, &work[iv * n], 1);
                            cblas_sscal(ki + 1, scale, &work[(iv + 1) * n], 1);
                        }
                        work[j + iv * n] = x[0];
                        work[j + (iv + 1) * n] = x[2];

                        /* Update the right-hand side */
                        cblas_saxpy(j, -x[0], &T[j * ldt], 1, &work[iv * n], 1);
                        cblas_saxpy(j, -x[2], &T[j * ldt], 1, &work[(iv + 1) * n], 1);

                    } else {
                        /* 2-by-2 diagonal block */
                        slaln2(0, 2, 2, smin, one, &T[(j - 1) + (j - 1) * ldt], ldt,
                               one, one, &work[(j - 1) + iv * n], n, wr, wi,
                               x, 2, &scale, &xnorm, &ierr);

                        /* Scale X to avoid overflow when updating
                         * the right-hand side. */
                        if (xnorm > one) {
                            beta = work[j - 1] > work[j] ? work[j - 1] : work[j];
                            if (beta > bignum / xnorm) {
                                rec = one / xnorm;
                                x[0] *= rec;
                                x[2] *= rec;
                                x[1] *= rec;
                                x[3] *= rec;
                                scale *= rec;
                            }
                        }

                        /* Scale if necessary */
                        if (scale != one) {
                            cblas_sscal(ki + 1, scale, &work[iv * n], 1);
                            cblas_sscal(ki + 1, scale, &work[(iv + 1) * n], 1);
                        }
                        work[(j - 1) + iv * n] = x[0];
                        work[j + iv * n] = x[1];
                        work[(j - 1) + (iv + 1) * n] = x[2];
                        work[j + (iv + 1) * n] = x[3];

                        /* Update the right-hand side */
                        cblas_saxpy(j - 1, -x[0], &T[(j - 1) * ldt], 1, &work[iv * n], 1);
                        cblas_saxpy(j - 1, -x[1], &T[j * ldt], 1, &work[iv * n], 1);
                        cblas_saxpy(j - 1, -x[2], &T[(j - 1) * ldt], 1, &work[(iv + 1) * n], 1);
                        cblas_saxpy(j - 1, -x[3], &T[j * ldt], 1, &work[(iv + 1) * n], 1);
                    }
                }

                /* Copy the vector x or Q*x to VR and normalize */
                if (!over) {
                    /* No back-transform: copy x to VR and normalize */
                    cblas_scopy(ki + 1, &work[iv * n], 1, &VR[(is - 1) * ldvr], 1);
                    cblas_scopy(ki + 1, &work[(iv + 1) * n], 1, &VR[is * ldvr], 1);

                    emax = zero;
                    for (k = 0; k <= ki; k++) {
                        f32 val = fabsf(VR[k + (is - 1) * ldvr]) + fabsf(VR[k + is * ldvr]);
                        emax = (emax > val) ? emax : val;
                    }
                    remax = one / emax;
                    cblas_sscal(ki + 1, remax, &VR[(is - 1) * ldvr], 1);
                    cblas_sscal(ki + 1, remax, &VR[is * ldvr], 1);

                    for (k = ki + 1; k < n; k++) {
                        VR[k + (is - 1) * ldvr] = zero;
                        VR[k + is * ldvr] = zero;
                    }

                } else if (nb == 1) {
                    /* Version 1: back-transform each vector with GEMV, Q*x */
                    if (ki > 1) {
                        cblas_sgemv(CblasColMajor, CblasNoTrans, n, ki - 1,
                                    one, VR, ldvr, &work[iv * n], 1,
                                    work[(ki - 1) + iv * n], &VR[(ki - 1) * ldvr], 1);
                        cblas_sgemv(CblasColMajor, CblasNoTrans, n, ki - 1,
                                    one, VR, ldvr, &work[(iv + 1) * n], 1,
                                    work[ki + (iv + 1) * n], &VR[ki * ldvr], 1);
                    } else {
                        cblas_sscal(n, work[(ki - 1) + iv * n], &VR[(ki - 1) * ldvr], 1);
                        cblas_sscal(n, work[ki + (iv + 1) * n], &VR[ki * ldvr], 1);
                    }

                    emax = zero;
                    for (k = 0; k < n; k++) {
                        f32 val = fabsf(VR[k + (ki - 1) * ldvr]) + fabsf(VR[k + ki * ldvr]);
                        emax = (emax > val) ? emax : val;
                    }
                    remax = one / emax;
                    cblas_sscal(n, remax, &VR[(ki - 1) * ldvr], 1);
                    cblas_sscal(n, remax, &VR[ki * ldvr], 1);

                } else {
                    /* Version 2: back-transform block of vectors with GEMM
                     * Zero out below vector */
                    for (k = ki + 1; k < n; k++) {
                        work[k + iv * n] = zero;
                        work[k + (iv + 1) * n] = zero;
                    }
                    iscomplex[iv - 1] = -ip;
                    iscomplex[iv] = ip;
                    iv = iv - 1;
                    /* back-transform and normalization is done below */
                }
            }

            if (nb > 1) {
                /* --------------------------------------------------------
                 * Blocked version of back-transform
                 * For complex case, ki2 includes both vectors (ki-1 and ki)
                 */
                if (ip == 0) {
                    ki2 = ki;
                } else {
                    ki2 = ki - 1;
                }

                /* Columns IV+1:NB of work are valid vectors.
                 * When the number of vectors stored reaches NB-1 or NB,
                 * or if this was last vector, do the GEMM */
                if ((iv <= 1) || (ki2 == 0)) {
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                n, nb - iv, ki2 + nb - iv,
                                one, VR, ldvr,
                                &work[(iv + 1) * n], n,
                                zero, &work[(nb + 1 + iv) * n], n);

                    /* Normalize vectors */
                    remax = one;
                    for (k = iv; k < nb; k++) {
                        if (iscomplex[k] == 0) {
                            /* Real eigenvector */
                            ii = cblas_isamax(n, &work[(nb + 1 + k) * n], 1);
                            remax = one / fabsf(work[ii + (nb + 1 + k) * n]);
                        } else if (iscomplex[k] == 1) {
                            /* First eigenvector of conjugate pair */
                            emax = zero;
                            for (ii = 0; ii < n; ii++) {
                                f32 val = fabsf(work[ii + (nb + 1 + k) * n]) +
                                             fabsf(work[ii + (nb + 2 + k) * n]);
                                emax = (emax > val) ? emax : val;
                            }
                            remax = one / emax;
                            /* else if iscomplex[k] == -1:
                             * second eigenvector of conjugate pair
                             * reuse same remax as previous k */
                        }
                        cblas_sscal(n, remax, &work[(nb + 1 + k) * n], 1);
                    }
                    slacpy("F", n, nb - iv, &work[(nb + 1 + iv) * n], n,
                           &VR[ki2 * ldvr], ldvr);
                    iv = nb - 1;
                } else {
                    iv = iv - 1;
                }
            }

            is = is - 1;
            if (ip != 0)
                is = is - 1;
        }
    }

    /* ============================================================
     * Compute left eigenvectors.
     */
    if (leftv) {
        /* IV is index of column in current block.
         * For complex left vector, uses IV for real part and IV+1 for complex part.
         * Non-blocked version always uses IV=0;
         * blocked version starts with IV=0, goes up to nb-2 or nb-1.
         * (Note the "0-th" column is used for 1-norms computed above.) */
        iv = 0;
        ip = 0;
        is = 0;

        for (ki = 0; ki < n; ki++) {
            if (ip == 1) {
                /* previous iteration (ki-1) was first of conjugate pair,
                 * so this ki is second of conjugate pair; skip to end of loop */
                ip = -1;
                continue;
            } else if (ki == n - 1) {
                /* Last column, so this ki must be real eigenvalue */
                ip = 0;
            } else if (T[(ki + 1) + ki * ldt] == zero) {
                /* Zero on sub-diagonal, so this ki is real eigenvalue */
                ip = 0;
            } else {
                /* Non-zero on sub-diagonal, so this ki is first of conjugate pair */
                ip = 1;
            }

            if (somev) {
                if (!select[ki])
                    continue;
            }

            /* Compute the ki-th eigenvalue (wr, wi) */
            wr = T[ki + ki * ldt];
            wi = zero;
            if (ip != 0) {
                wi = sqrtf(fabsf(T[ki + (ki + 1) * ldt])) *
                     sqrtf(fabsf(T[(ki + 1) + ki * ldt]));
            }
            smin = ulp * (fabsf(wr) + fabsf(wi));
            smin = (smin > smlnum) ? smin : smlnum;

            if (ip == 0) {
                /* --------------------------------------------------------
                 * Real left eigenvector
                 */
                work[ki + (iv + 1) * n] = one;

                /* Form right-hand side */
                for (k = ki + 1; k < n; k++) {
                    work[k + (iv + 1) * n] = -T[ki + k * ldt];
                }

                /* Solve transposed quasi-triangular system:
                 * [T(ki+1:n-1, ki+1:n-1) - wr]^T * X = scale * work */
                vmax = one;
                vcrit = bignum;

                jnxt = ki + 1;
                for (j = ki + 1; j < n; j++) {
                    if (j < jnxt)
                        continue;
                    j1 = j;
                    j2 = j;
                    jnxt = j + 1;
                    if (j < n - 1) {
                        if (T[(j + 1) + j * ldt] != zero) {
                            j2 = j + 1;
                            jnxt = j + 2;
                        }
                    }

                    if (j1 == j2) {
                        /* 1-by-1 diagonal block */

                        /* Scale if necessary to avoid overflow when forming
                         * the right-hand side. */
                        if (work[j] > vcrit) {
                            rec = one / vmax;
                            cblas_sscal(n - ki, rec, &work[ki + (iv + 1) * n], 1);
                            vmax = one;
                            vcrit = bignum;
                        }

                        work[j + (iv + 1) * n] = work[j + (iv + 1) * n] -
                            cblas_sdot(j - ki - 1, &T[(ki + 1) + j * ldt], 1,
                                       &work[(ki + 1) + (iv + 1) * n], 1);

                        /* Solve [T(j,j) - wr]^T * X = work */
                        slaln2(0, 1, 1, smin, one, &T[j + j * ldt], ldt,
                               one, one, &work[j + (iv + 1) * n], n, wr, zero,
                               x, 2, &scale, &xnorm, &ierr);

                        /* Scale if necessary */
                        if (scale != one) {
                            cblas_sscal(n - ki, scale, &work[ki + (iv + 1) * n], 1);
                        }
                        work[j + (iv + 1) * n] = x[0];
                        vmax = (fabsf(work[j + (iv + 1) * n]) > vmax) ? fabsf(work[j + (iv + 1) * n]) : vmax;
                        vcrit = bignum / vmax;

                    } else {
                        /* 2-by-2 diagonal block */

                        /* Scale if necessary to avoid overflow when forming
                         * the right-hand side. */
                        beta = work[j] > work[j + 1] ? work[j] : work[j + 1];
                        if (beta > vcrit) {
                            rec = one / vmax;
                            cblas_sscal(n - ki, rec, &work[ki + (iv + 1) * n], 1);
                            vmax = one;
                            vcrit = bignum;
                        }

                        work[j + (iv + 1) * n] = work[j + (iv + 1) * n] -
                            cblas_sdot(j - ki - 1, &T[(ki + 1) + j * ldt], 1,
                                       &work[(ki + 1) + (iv + 1) * n], 1);

                        work[(j + 1) + (iv + 1) * n] = work[(j + 1) + (iv + 1) * n] -
                            cblas_sdot(j - ki - 1, &T[(ki + 1) + (j + 1) * ldt], 1,
                                       &work[(ki + 1) + (iv + 1) * n], 1);

                        /* Solve
                         * [T(j,j)-wr    T(j,j+1)  ]^T * X = scale * (work1)
                         * [T(j+1,j)   T(j+1,j+1)-wr]              (work2) */
                        slaln2(1, 2, 1, smin, one, &T[j + j * ldt], ldt,
                               one, one, &work[j + (iv + 1) * n], n, wr, zero,
                               x, 2, &scale, &xnorm, &ierr);

                        /* Scale if necessary */
                        if (scale != one) {
                            cblas_sscal(n - ki, scale, &work[ki + (iv + 1) * n], 1);
                        }
                        work[j + (iv + 1) * n] = x[0];
                        work[(j + 1) + (iv + 1) * n] = x[1];

                        f32 tmp = fabsf(work[j + (iv + 1) * n]);
                        tmp = (tmp > fabsf(work[(j + 1) + (iv + 1) * n])) ? tmp : fabsf(work[(j + 1) + (iv + 1) * n]);
                        if (tmp > vmax) vmax = tmp;
                        vcrit = bignum / vmax;
                    }
                }

                /* Copy the vector x or Q*x to VL and normalize */
                if (!over) {
                    /* No back-transform: copy x to VL and normalize */
                    cblas_scopy(n - ki, &work[ki + (iv + 1) * n], 1, &VL[ki + is * ldvl], 1);

                    ii = cblas_isamax(n - ki, &VL[ki + is * ldvl], 1) + ki;
                    remax = one / fabsf(VL[ii + is * ldvl]);
                    cblas_sscal(n - ki, remax, &VL[ki + is * ldvl], 1);

                    for (k = 0; k < ki; k++) {
                        VL[k + is * ldvl] = zero;
                    }

                } else if (nb == 1) {
                    /* Version 1: back-transform each vector with GEMV, Q*x */
                    if (ki < n - 1) {
                        cblas_sgemv(CblasColMajor, CblasNoTrans, n, n - ki - 1,
                                    one, &VL[(ki + 1) * ldvl], ldvl,
                                    &work[(ki + 1) + (iv + 1) * n], 1,
                                    work[ki + (iv + 1) * n], &VL[ki * ldvl], 1);
                    }

                    ii = cblas_isamax(n, &VL[ki * ldvl], 1);
                    remax = one / fabsf(VL[ii + ki * ldvl]);
                    cblas_sscal(n, remax, &VL[ki * ldvl], 1);

                } else {
                    /* Version 2: back-transform block of vectors with GEMM
                     * Zero out above vector */
                    for (k = 0; k < ki; k++) {
                        work[k + (iv + 1) * n] = zero;
                    }
                    iscomplex[iv] = ip;
                    /* back-transform and normalization is done below */
                }

            } else {
                /* --------------------------------------------------------
                 * Complex left eigenvector.
                 *
                 * Initial solve:
                 * [(T(ki,ki)    T(ki,ki+1)  )^T - (wr - i*wi)] * X = 0
                 * [(T(ki+1,ki) T(ki+1,ki+1))]
                 */
                if (fabsf(T[ki + (ki + 1) * ldt]) >= fabsf(T[(ki + 1) + ki * ldt])) {
                    work[ki + (iv + 1) * n] = wi / T[ki + (ki + 1) * ldt];
                    work[(ki + 1) + (iv + 2) * n] = one;
                } else {
                    work[ki + (iv + 1) * n] = one;
                    work[(ki + 1) + (iv + 2) * n] = -wi / T[(ki + 1) + ki * ldt];
                }
                work[(ki + 1) + (iv + 1) * n] = zero;
                work[ki + (iv + 2) * n] = zero;

                /* Form right-hand side */
                for (k = ki + 2; k < n; k++) {
                    work[k + (iv + 1) * n] = -work[ki + (iv + 1) * n] * T[ki + k * ldt];
                    work[k + (iv + 2) * n] = -work[(ki + 1) + (iv + 2) * n] * T[(ki + 1) + k * ldt];
                }

                /* Solve transposed quasi-triangular system:
                 * [T(ki+2:n-1, ki+2:n-1)^T - (wr - i*wi)] * X = work1 + i*work2 */
                vmax = one;
                vcrit = bignum;

                jnxt = ki + 2;
                for (j = ki + 2; j < n; j++) {
                    if (j < jnxt)
                        continue;
                    j1 = j;
                    j2 = j;
                    jnxt = j + 1;
                    if (j < n - 1) {
                        if (T[(j + 1) + j * ldt] != zero) {
                            j2 = j + 1;
                            jnxt = j + 2;
                        }
                    }

                    if (j1 == j2) {
                        /* 1-by-1 diagonal block */

                        /* Scale if necessary to avoid overflow when
                         * forming the right-hand side elements. */
                        if (work[j] > vcrit) {
                            rec = one / vmax;
                            cblas_sscal(n - ki, rec, &work[ki + (iv + 1) * n], 1);
                            cblas_sscal(n - ki, rec, &work[ki + (iv + 2) * n], 1);
                            vmax = one;
                            vcrit = bignum;
                        }

                        work[j + (iv + 1) * n] = work[j + (iv + 1) * n] -
                            cblas_sdot(j - ki - 2, &T[(ki + 2) + j * ldt], 1,
                                       &work[(ki + 2) + (iv + 1) * n], 1);
                        work[j + (iv + 2) * n] = work[j + (iv + 2) * n] -
                            cblas_sdot(j - ki - 2, &T[(ki + 2) + j * ldt], 1,
                                       &work[(ki + 2) + (iv + 2) * n], 1);

                        /* Solve [T(j,j) - (wr - i*wi)] * (X11 + i*X12) = wk + i*wk2 */
                        slaln2(0, 1, 2, smin, one, &T[j + j * ldt], ldt,
                               one, one, &work[j + (iv + 1) * n], n, wr, -wi,
                               x, 2, &scale, &xnorm, &ierr);

                        /* Scale if necessary */
                        if (scale != one) {
                            cblas_sscal(n - ki, scale, &work[ki + (iv + 1) * n], 1);
                            cblas_sscal(n - ki, scale, &work[ki + (iv + 2) * n], 1);
                        }
                        work[j + (iv + 1) * n] = x[0];
                        work[j + (iv + 2) * n] = x[2];
                        f32 tmp = (fabsf(work[j + (iv + 1) * n]) > fabsf(work[j + (iv + 2) * n]))
                                  ? fabsf(work[j + (iv + 1) * n]) : fabsf(work[j + (iv + 2) * n]);
                        vmax = (tmp > vmax) ? tmp : vmax;
                        vcrit = bignum / vmax;

                    } else {
                        /* 2-by-2 diagonal block */

                        /* Scale if necessary to avoid overflow when forming
                         * the right-hand side elements. */
                        beta = work[j] > work[j + 1] ? work[j] : work[j + 1];
                        if (beta > vcrit) {
                            rec = one / vmax;
                            cblas_sscal(n - ki, rec, &work[ki + (iv + 1) * n], 1);
                            cblas_sscal(n - ki, rec, &work[ki + (iv + 2) * n], 1);
                            vmax = one;
                            vcrit = bignum;
                        }

                        work[j + (iv + 1) * n] = work[j + (iv + 1) * n] -
                            cblas_sdot(j - ki - 2, &T[(ki + 2) + j * ldt], 1,
                                       &work[(ki + 2) + (iv + 1) * n], 1);
                        work[j + (iv + 2) * n] = work[j + (iv + 2) * n] -
                            cblas_sdot(j - ki - 2, &T[(ki + 2) + j * ldt], 1,
                                       &work[(ki + 2) + (iv + 2) * n], 1);
                        work[(j + 1) + (iv + 1) * n] = work[(j + 1) + (iv + 1) * n] -
                            cblas_sdot(j - ki - 2, &T[(ki + 2) + (j + 1) * ldt], 1,
                                       &work[(ki + 2) + (iv + 1) * n], 1);
                        work[(j + 1) + (iv + 2) * n] = work[(j + 1) + (iv + 2) * n] -
                            cblas_sdot(j - ki - 2, &T[(ki + 2) + (j + 1) * ldt], 1,
                                       &work[(ki + 2) + (iv + 2) * n], 1);

                        /* Solve 2-by-2 complex linear equation
                         * [(T(j,j)   T(j,j+1)  )^T - (wr - i*wi)*I] * X = scale*B
                         * [(T(j+1,j) T(j+1,j+1))]                     */
                        slaln2(1, 2, 2, smin, one, &T[j + j * ldt], ldt,
                               one, one, &work[j + (iv + 1) * n], n, wr, -wi,
                               x, 2, &scale, &xnorm, &ierr);

                        /* Scale if necessary */
                        if (scale != one) {
                            cblas_sscal(n - ki, scale, &work[ki + (iv + 1) * n], 1);
                            cblas_sscal(n - ki, scale, &work[ki + (iv + 2) * n], 1);
                        }
                        work[j + (iv + 1) * n] = x[0];
                        work[j + (iv + 2) * n] = x[2];
                        work[(j + 1) + (iv + 1) * n] = x[1];
                        work[(j + 1) + (iv + 2) * n] = x[3];
                        f32 tmp = (fabsf(x[0]) > fabsf(x[2])) ? fabsf(x[0]) : fabsf(x[2]);
                        tmp = (tmp > fabsf(x[1])) ? tmp : fabsf(x[1]);
                        tmp = (tmp > fabsf(x[3])) ? tmp : fabsf(x[3]);
                        vmax = (tmp > vmax) ? tmp : vmax;
                        vcrit = bignum / vmax;
                    }
                }

                /* Copy the vector x or Q*x to VL and normalize */
                if (!over) {
                    /* No back-transform: copy x to VL and normalize */
                    cblas_scopy(n - ki, &work[ki + (iv + 1) * n], 1, &VL[ki + is * ldvl], 1);
                    cblas_scopy(n - ki, &work[ki + (iv + 2) * n], 1, &VL[ki + (is + 1) * ldvl], 1);

                    emax = zero;
                    for (k = ki; k < n; k++) {
                        f32 val = fabsf(VL[k + is * ldvl]) + fabsf(VL[k + (is + 1) * ldvl]);
                        emax = (emax > val) ? emax : val;
                    }
                    remax = one / emax;
                    cblas_sscal(n - ki, remax, &VL[ki + is * ldvl], 1);
                    cblas_sscal(n - ki, remax, &VL[ki + (is + 1) * ldvl], 1);

                    for (k = 0; k < ki; k++) {
                        VL[k + is * ldvl] = zero;
                        VL[k + (is + 1) * ldvl] = zero;
                    }

                } else if (nb == 1) {
                    /* Version 1: back-transform each vector with GEMV, Q*x */
                    if (ki < n - 2) {
                        cblas_sgemv(CblasColMajor, CblasNoTrans, n, n - ki - 2,
                                    one, &VL[(ki + 2) * ldvl], ldvl,
                                    &work[(ki + 2) + (iv + 1) * n], 1,
                                    work[ki + (iv + 1) * n], &VL[ki * ldvl], 1);
                        cblas_sgemv(CblasColMajor, CblasNoTrans, n, n - ki - 2,
                                    one, &VL[(ki + 2) * ldvl], ldvl,
                                    &work[(ki + 2) + (iv + 2) * n], 1,
                                    work[(ki + 1) + (iv + 2) * n], &VL[(ki + 1) * ldvl], 1);
                    } else {
                        cblas_sscal(n, work[ki + (iv + 1) * n], &VL[ki * ldvl], 1);
                        cblas_sscal(n, work[(ki + 1) + (iv + 2) * n], &VL[(ki + 1) * ldvl], 1);
                    }

                    emax = zero;
                    for (k = 0; k < n; k++) {
                        f32 val = fabsf(VL[k + ki * ldvl]) + fabsf(VL[k + (ki + 1) * ldvl]);
                        emax = (emax > val) ? emax : val;
                    }
                    remax = one / emax;
                    cblas_sscal(n, remax, &VL[ki * ldvl], 1);
                    cblas_sscal(n, remax, &VL[(ki + 1) * ldvl], 1);

                } else {
                    /* Version 2: back-transform block of vectors with GEMM
                     * Zero out above vector */
                    for (k = 0; k < ki; k++) {
                        work[k + (iv + 1) * n] = zero;
                        work[k + (iv + 2) * n] = zero;
                    }
                    iscomplex[iv] = ip;
                    iscomplex[iv + 1] = -ip;
                    iv = iv + 1;
                    /* back-transform and normalization is done below */
                }
            }

            if (nb > 1) {
                /* --------------------------------------------------------
                 * Blocked version of back-transform
                 * For complex case, ki2 includes both vectors (ki and ki+1)
                 */
                if (ip == 0) {
                    ki2 = ki;
                } else {
                    ki2 = ki + 1;
                }

                /* Columns 1:IV+1 of work are valid vectors.
                 * When the number of vectors stored reaches nb-1 or nb,
                 * or if this was last vector, do the GEMM */
                if ((iv >= nb - 2) || (ki2 == n - 1)) {
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                n, iv + 1, n - ki2 + iv,
                                one, &VL[(ki2 - iv) * ldvl], ldvl,
                                &work[(ki2 - iv) + 1 * n], n,
                                zero, &work[(nb + 1) * n], n);

                    /* Normalize vectors */
                    remax = one;
                    for (k = 0; k <= iv; k++) {
                        if (iscomplex[k] == 0) {
                            /* Real eigenvector */
                            ii = cblas_isamax(n, &work[(nb + 1 + k) * n], 1);
                            remax = one / fabsf(work[ii + (nb + 1 + k) * n]);
                        } else if (iscomplex[k] == 1) {
                            /* First eigenvector of conjugate pair */
                            emax = zero;
                            for (ii = 0; ii < n; ii++) {
                                f32 val = fabsf(work[ii + (nb + 1 + k) * n]) +
                                             fabsf(work[ii + (nb + 2 + k) * n]);
                                emax = (emax > val) ? emax : val;
                            }
                            remax = one / emax;
                            /* else if iscomplex[k] == -1:
                             * second eigenvector of conjugate pair
                             * reuse same remax as previous k */
                        }
                        cblas_sscal(n, remax, &work[(nb + 1 + k) * n], 1);
                    }
                    slacpy("F", n, iv + 1, &work[(nb + 1) * n], n,
                           &VL[(ki2 - iv) * ldvl], ldvl);
                    iv = 0;
                } else {
                    iv = iv + 1;
                }
            }

            is = is + 1;
            if (ip != 0)
                is = is + 1;
        }
    }
}
