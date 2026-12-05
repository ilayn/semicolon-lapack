/**
 * @file ctrevc3.c
 * @brief CTREVC3 computes eigenvectors of a complex upper triangular matrix.
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>
#include "semicolon_cblas.h"
#include <math.h>

#define NBMIN 8
#define NBMAX 128

/**
 * CTREVC3 computes some or all of the right and/or left eigenvectors of
 * a complex upper triangular matrix T.
 * Matrices of this type are produced by the Schur factorization of
 * a complex general matrix:  `A = Q*T*Q**H`, as computed by CHSEQR.
 *
 * The right eigenvector x and the left eigenvector y of T corresponding
 * to an eigenvalue w are defined by:
 * @rst
 * .. code-block:: text
 *
 *     T*x = w*x,     (y**H)*T = w*(y**H)
 * @endrst
 * where `y**H` denotes the conjugate transpose of the vector y.
 * The eigenvalues are not input to this routine, but are read directly
 * from the diagonal of T.
 *
 * This routine returns the matrices X and/or Y of right and left
 * eigenvectors of T, or the products `Q*X` and/or `Q*Y`, where Q is an
 * input matrix.  If Q is the unitary factor that reduces a matrix A to
 * Schur form T, then `Q*X` and `Q*Y` are the matrices of right and left
 * eigenvectors of A.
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
 *                         backtransformed using the matrices supplied in
 *                         `VR` and/or `VL`;
 *                       - `'S'`: compute selected right and/or left eigenvectors,
 *                         as indicated by the array `select`.
 * @param[in]     select Array of dimension `(n)`.
 *                       If `howmny='S'`, `select` specifies the eigenvectors to be
 *                       computed.
 *                       The eigenvector corresponding to the j-th eigenvalue is
 *                       computed if `select[j-1]` is nonzero.
 *                       Not referenced if `howmny='A'` or `'B'`.
 * @param[in]     n      The order of the matrix T. `n>=0`.
 * @param[in,out] T      Array of dimension `(ldt,n)`.
 *                       The upper triangular matrix T.  `T` is modified, but restored
 *                       on exit.
 * @param[in]     ldt    The leading dimension of the array `T`. `ldt>=max(1,n)`.
 * @param[in,out] VL     Array of dimension `(ldvl,mm)`.
 *                       On entry, if `side='L'` or `'B'` and `howmny='B'`, `VL` must
 *                       contain an `n`-by-`n` matrix Q (usually the unitary matrix Q of
 *                       Schur vectors returned by CHSEQR).
 *                       On exit, if `side='L'` or `'B'`, `VL` contains:
 *                       - if `howmny='A'`, the matrix Y of left eigenvectors of T;
 *                       - if `howmny='B'`, the matrix `Q*Y`;
 *                       - if `howmny='S'`, the left eigenvectors of T specified by
 *                         `select`, stored consecutively in the columns
 *                         of `VL`, in the same order as their
 *                         eigenvalues.
 *                       .
 *                       Not referenced if `side='R'`.
 * @param[in]     ldvl   The leading dimension of the array `VL`.  `ldvl>=1`, and if
 *                       `side='L'` or `'B'`, `ldvl>=n`.
 * @param[in,out] VR     Array of dimension `(ldvr,mm)`.
 *                       On entry, if `side='R'` or `'B'` and `howmny='B'`, `VR` must
 *                       contain an `n`-by-`n` matrix Q (usually the unitary matrix Q of
 *                       Schur vectors returned by CHSEQR).
 *                       On exit, if `side='R'` or `'B'`, `VR` contains:
 *                       - if `howmny='A'`, the matrix X of right eigenvectors of T;
 *                       - if `howmny='B'`, the matrix `Q*X`;
 *                       - if `howmny='S'`, the right eigenvectors of T specified by
 *                         `select`, stored consecutively in the columns
 *                         of `VR`, in the same order as their
 *                         eigenvalues.
 *                       .
 *                       Not referenced if `side='L'`.
 * @param[in]     ldvr   The leading dimension of the array `VR`.  `ldvr>=1`, and if
 *                       `side='R'` or `'B'`, `ldvr>=n`.
 * @param[in]     mm     The number of columns in the arrays `VL` and/or `VR`. `mm>=m`.
 * @param[out]    m      The number of columns in the arrays `VL` and/or `VR` actually
 *                       used to store the eigenvectors.  If `howmny='A'` or `'B'`, `m`
 *                       is set to `n`.  Each selected eigenvector occupies one
 *                       column.
 * @param[out]    work   Array of dimension `(max(1,lwork))`.
 * @param[in]     lwork  The dimension of array `work`. `lwork>=max(1,2*n)`.
 *                       For optimum performance, `lwork>=n+2*n*nb`, where `nb` is
 *                       the optimal blocksize.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork  Array of dimension `(lrwork)`.
 * @param[in]     lrwork The dimension of array `rwork`. `lrwork>=max(1,n)`.
 *                       If `lrwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `rwork` array, returns
 *                       this value as the first entry of the `rwork` array, and no error
 *                       message related to `lrwork` is issued by XERBLA.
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
void ctrevc3(const char* side, const char* howmny, INT* select,
             const INT n, c64* T, const INT ldt,
             c64* VL, const INT ldvl,
             c64* VR, const INT ldvr,
             const INT mm, INT* m,
             c64* work, const INT lwork,
             f32* rwork, const INT lrwork, INT* info)
{
    const f32 zero = 0.0f;
    const f32 one = 1.0f;
    const c64 czero = 0.0f;
    const c64 cone = 1.0f;

    INT allv, bothv, leftv, lquery, over, rightv, somev;
    INT i, ii, is, j, k, ki, iv, nb, maxwrk;
    f32 remax, scale, smin, smlnum, ulp, unfl;

    /* Decode and test the input parameters */
    bothv = (side[0] == 'B' || side[0] == 'b');
    rightv = (side[0] == 'R' || side[0] == 'r') || bothv;
    leftv = (side[0] == 'L' || side[0] == 'l') || bothv;

    allv = (howmny[0] == 'A' || howmny[0] == 'a');
    over = (howmny[0] == 'B' || howmny[0] == 'b');
    somev = (howmny[0] == 'S' || howmny[0] == 's');

    /* Set M to the number of columns required to store the selected
     * eigenvectors. */
    if (somev) {
        *m = 0;
        for (j = 0; j < n; j++) {
            if (select[j])
                (*m)++;
        }
    } else {
        *m = n;
    }

    *info = 0;
    nb = lapack_get_nb("TREVC");
    maxwrk = n + 2 * n * nb;
    if (maxwrk < 1) maxwrk = 1;
    work[0] = sroundup_lwork(maxwrk);
    rwork[0] = (f32)(1 > n ? 1 : n);
    lquery = (lwork == -1 || lrwork == -1);

    if (!rightv && !leftv) {
        *info = -1;
    } else if (!allv && !over && !somev) {
        *info = -2;
    } else if (n < 0) {
        *info = -4;
    } else if (ldt < (1 > n ? 1 : n)) {
        *info = -6;
    } else if (ldvl < 1 || (leftv && ldvl < n)) {
        *info = -8;
    } else if (ldvr < 1 || (rightv && ldvr < n)) {
        *info = -10;
    } else if (mm < *m) {
        *info = -11;
    } else if (lwork < (1 > 2 * n ? 1 : 2 * n) && !lquery) {
        *info = -14;
    } else if (lrwork < (1 > n ? 1 : n) && !lquery) {
        *info = -16;
    }
    if (*info != 0) {
        xerbla("CTREVC3", -(*info));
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
        claset("F", n, 1 + 2 * nb, czero, czero, work, n);
    } else {
        nb = 1;
    }

    /* Set the constants to control overflow */
    unfl = slamch("Safe minimum");
    ulp = slamch("Precision");
    smlnum = unfl * ((f32)n / ulp);

    /* Store the diagonal elements of T in working array WORK. */
    for (i = 0; i < n; i++) {
        work[i] = T[i + i * ldt];
    }

    /* Compute 1-norm of each column of strictly upper triangular
     * part of T to control overflow in triangular solver. */
    rwork[0] = zero;
    for (j = 1; j < n; j++) {
        rwork[j] = cblas_scasum(j, &T[j * ldt], 1);
    }

    if (rightv) {
        /* ============================================================
         * Compute right eigenvectors.
         *
         * IV is index of column in current block.
         * Non-blocked version always uses IV=NB-1=0;
         * blocked     version starts with IV=NB-1, goes down to 0.
         * (Note the "0-th" column is used to store the original diagonal.) */
        iv = nb - 1;
        is = *m - 1;
        for (ki = n - 1; ki >= 0; ki--) {
            if (somev) {
                if (!select[ki])
                    goto R80;
            }
            smin = ulp * cabs1f(T[ki + ki * ldt]);
            smin = (smin > smlnum) ? smin : smlnum;

            work[ki + (iv + 1) * n] = cone;

            /* Form right-hand side. */
            for (k = 0; k < ki; k++) {
                work[k + (iv + 1) * n] = -T[k + ki * ldt];
            }

            /* Solve upper triangular system:
             * [T(0:ki-1,0:ki-1) - T(ki,ki)] * X = SCALE*WORK. */
            for (k = 0; k < ki; k++) {
                T[k + k * ldt] -= T[ki + ki * ldt];
                if (cabs1f(T[k + k * ldt]) < smin)
                    T[k + k * ldt] = smin;
            }

            if (ki > 0) {
                clatrs("Upper", "No transpose", "Non-unit", "Y",
                       ki, T, ldt, &work[(iv + 1) * n], &scale,
                       rwork, info);
                work[ki + (iv + 1) * n] = scale;
            }

            /* Copy the vector x or Q*x to VR and normalize. */
            if (!over) {
                cblas_ccopy(ki + 1, &work[(iv + 1) * n], 1, &VR[is * ldvr], 1);

                ii = cblas_icamax(ki + 1, &VR[is * ldvr], 1);
                remax = one / cabs1f(VR[ii + is * ldvr]);
                cblas_csscal(ki + 1, remax, &VR[is * ldvr], 1);

                for (k = ki + 1; k < n; k++) {
                    VR[k + is * ldvr] = czero;
                }

            } else if (nb == 1) {
                if (ki > 0) {
                    c64 scale_c = (c64)scale;
                    cblas_cgemv(CblasColMajor, CblasNoTrans, n, ki,
                                &cone, VR, ldvr,
                                &work[(iv + 1) * n], 1, &scale_c,
                                &VR[ki * ldvr], 1);
                }

                ii = cblas_icamax(n, &VR[ki * ldvr], 1);
                remax = one / cabs1f(VR[ii + ki * ldvr]);
                cblas_csscal(n, remax, &VR[ki * ldvr], 1);

            } else {
                /* Version 2: back-transform block of vectors with GEMM
                 * zero out below vector */
                for (k = ki + 1; k < n; k++) {
                    work[k + (iv + 1) * n] = czero;
                }

                /* Columns IV+1:NB of work are valid vectors.
                 * When the number of vectors stored reaches NB,
                 * or if this was last vector, do the GEMM */
                if (iv == 0 || ki == 0) {
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                n, nb - iv, ki + nb - iv, &cone,
                                VR, ldvr,
                                &work[(iv + 1) * n], n,
                                &czero,
                                &work[(nb + 1 + iv) * n], n);
                    for (k = iv; k < nb; k++) {
                        ii = cblas_icamax(n, &work[(nb + 1 + k) * n], 1);
                        remax = one / cabs1f(work[ii + (nb + 1 + k) * n]);
                        cblas_csscal(n, remax, &work[(nb + 1 + k) * n], 1);
                    }
                    clacpy("F", n, nb - iv,
                            &work[(nb + 1 + iv) * n], n,
                            &VR[ki * ldvr], ldvr);
                    iv = nb - 1;
                } else {
                    iv--;
                }
            }

            /* Restore the original diagonal elements of T. */
            for (k = 0; k < ki; k++) {
                T[k + k * ldt] = work[k];
            }

            is--;
R80:        ;
        }
    }

    if (leftv) {
        /* ============================================================
         * Compute left eigenvectors.
         *
         * IV is index of column in current block.
         * Non-blocked version always uses IV=0;
         * blocked     version starts with IV=0, goes up to NB-1.
         * (Note the "0-th" column is used to store the original diagonal.) */
        iv = 0;
        is = 0;
        for (ki = 0; ki < n; ki++) {

            if (somev) {
                if (!select[ki])
                    goto L130;
            }
            smin = ulp * cabs1f(T[ki + ki * ldt]);
            smin = (smin > smlnum) ? smin : smlnum;

            work[ki + (iv + 1) * n] = cone;

            /* Form right-hand side. */
            for (k = ki + 1; k < n; k++) {
                work[k + (iv + 1) * n] = -conjf(T[ki + k * ldt]);
            }

            /* Solve conjugate-transposed triangular system:
             * [T(ki+1:n-1,ki+1:n-1) - T(ki,ki)]**H * X = SCALE*WORK. */
            for (k = ki + 1; k < n; k++) {
                T[k + k * ldt] -= T[ki + ki * ldt];
                if (cabs1f(T[k + k * ldt]) < smin)
                    T[k + k * ldt] = smin;
            }

            if (ki < n - 1) {
                clatrs("Upper", "Conjugate transpose", "Non-unit",
                       "Y", n - ki - 1, &T[(ki + 1) + (ki + 1) * ldt], ldt,
                       &work[(ki + 1) + (iv + 1) * n], &scale, rwork, info);
                work[ki + (iv + 1) * n] = scale;
            }

            /* Copy the vector x or Q*x to VL and normalize. */
            if (!over) {
                cblas_ccopy(n - ki, &work[ki + (iv + 1) * n], 1,
                            &VL[ki + is * ldvl], 1);

                ii = cblas_icamax(n - ki, &VL[ki + is * ldvl], 1) + ki;
                remax = one / cabs1f(VL[ii + is * ldvl]);
                cblas_csscal(n - ki, remax, &VL[ki + is * ldvl], 1);

                for (k = 0; k < ki; k++) {
                    VL[k + is * ldvl] = czero;
                }

            } else if (nb == 1) {
                if (ki < n - 1) {
                    c64 scale_c = (c64)scale;
                    cblas_cgemv(CblasColMajor, CblasNoTrans, n, n - ki - 1,
                                &cone, &VL[(ki + 1) * ldvl], ldvl,
                                &work[(ki + 1) + (iv + 1) * n], 1, &scale_c,
                                &VL[ki * ldvl], 1);
                }

                ii = cblas_icamax(n, &VL[ki * ldvl], 1);
                remax = one / cabs1f(VL[ii + ki * ldvl]);
                cblas_csscal(n, remax, &VL[ki * ldvl], 1);

            } else {
                /* Version 2: back-transform block of vectors with GEMM
                 * zero out above vector */
                for (k = 0; k < ki; k++) {
                    work[k + (iv + 1) * n] = czero;
                }

                /* Columns 1:IV+1 of work are valid vectors.
                 * When the number of vectors stored reaches NB,
                 * or if this was last vector, do the GEMM */
                if (iv == nb - 1 || ki == n - 1) {
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                n, iv + 1, n - ki + iv, &cone,
                                &VL[(ki - iv) * ldvl], ldvl,
                                &work[(ki - iv) + 1 * n], n,
                                &czero,
                                &work[(nb + 1) * n], n);
                    for (k = 0; k <= iv; k++) {
                        ii = cblas_icamax(n, &work[(nb + 1 + k) * n], 1);
                        remax = one / cabs1f(work[ii + (nb + 1 + k) * n]);
                        cblas_csscal(n, remax, &work[(nb + 1 + k) * n], 1);
                    }
                    clacpy("F", n, iv + 1,
                            &work[(nb + 1) * n], n,
                            &VL[(ki - iv) * ldvl], ldvl);
                    iv = 0;
                } else {
                    iv++;
                }
            }

            /* Restore the original diagonal elements of T. */
            for (k = ki + 1; k < n; k++) {
                T[k + k * ldt] = work[k];
            }

            is++;
L130:       ;
        }
    }
}
