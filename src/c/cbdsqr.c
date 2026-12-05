/**
 * @file cbdsqr.c
 * @brief CBDSQR computes the SVD of a real bidiagonal matrix using the
 *        implicit zero-shift QR algorithm.
 */

#include "semicolon_lapack_complex_single.h"
#include "semicolon_cblas.h"
#include <complex.h>
#include <math.h>

/**
 * CBDSQR computes the singular values and, optionally, the right and/or
 * left singular vectors from the singular value decomposition (SVD) of
 * a real `n`-by-`n` (upper or lower) bidiagonal matrix B using the implicit
 * zero-shift QR algorithm. The SVD of B has the form
 * @rst
 * .. code-block:: text
 *
 *     B = Q * S * P**H
 * @endrst
 * where S is the diagonal matrix of singular values, Q is an orthogonal
 * matrix of left singular vectors, and P is an orthogonal matrix of
 * right singular vectors. If left singular vectors are requested, this
 * subroutine actually returns U*Q instead of Q, and, if right singular
 * vectors are requested, this subroutine returns P**H*VT instead of
 * P**H, for given complex input matrices U and VT. When U and VT are
 * the unitary matrices that reduce a general matrix A to bidiagonal
 * form: A = U*B*VT, as computed by CGEBRD, then
 * @rst
 * .. code-block:: text
 *
 *     A = (U*Q) * S * (P**H*VT)
 * @endrst
 * is the SVD of A. Optionally, the subroutine may also compute Q**H*C
 * for a given complex input matrix C.
 *
 * See "Computing Small Singular Values of Bidiagonal Matrices With
 * Guaranteed High Relative Accuracy," by J. Demmel and W. Kahan,
 * LAPACK Working Note #3 (or SIAM J. Sci. Statist. Comput. vol. 11,
 * no. 5, pp. 873-912, Sept 1990) and
 * "Accurate singular values and differential qd algorithms," by
 * B. Parlett and V. Fernando, Technical Report CPAM-554, Mathematics
 * Department, University of California at Berkeley, July 1992
 * for a detailed description of the algorithm.
 *
 * @param[in]     uplo
 *                      - `'U'`: B is upper bidiagonal;
 *                      - `'L'`: B is lower bidiagonal.
 * @param[in]     n     The order of the matrix B. `n>=0`.
 * @param[in]     ncvt  The number of columns of the matrix VT. `ncvt>=0`.
 * @param[in]     nru   The number of rows of the matrix U. `nru>=0`.
 * @param[in]     ncc   The number of columns of the matrix C. `ncc>=0`.
 * @param[in,out] D     Array of dimension `n`.
 *                      On entry, the n diagonal elements of the bidiagonal matrix B.
 *                      On exit, if `info=0`, the singular values of B in decreasing
 *                      order.
 * @param[in,out] E     Array of dimension `n-1`.
 *                      On entry, the n-1 offdiagonal elements of the bidiagonal
 *                      matrix B.
 *                      On exit, if `info=0`, `E` is destroyed; if `info>0`, `D` and `E`
 *                      will contain the diagonal and superdiagonal elements of a
 *                      bidiagonal matrix orthogonally equivalent to the one given
 *                      as input.
 * @param[in,out] VT    Array of dimension `(ldvt,ncvt)`.
 *                      On entry, an `n`-by-`ncvt` matrix VT.
 *                      On exit, `VT` is overwritten by P**H * VT.
 *                      Not referenced if `ncvt=0`.
 * @param[in]     ldvt  The leading dimension of the array `VT`.
 *                      `ldvt>=max(1,n)` if `ncvt>0`; `ldvt>=1` if `ncvt=0`.
 * @param[in,out] U     Array of dimension `(ldu,n)`.
 *                      On entry, an `nru`-by-`n` matrix U.
 *                      On exit, `U` is overwritten by U * Q.
 *                      Not referenced if `nru=0`.
 * @param[in]     ldu   The leading dimension of the array `U`. `ldu>=max(1,nru)`.
 * @param[in,out] C     Array of dimension `(ldc,ncc)`.
 *                      On entry, an `n`-by-`ncc` matrix C.
 *                      On exit, `C` is overwritten by Q**H * C.
 *                      Not referenced if `ncc=0`.
 * @param[in]     ldc   The leading dimension of the array `C`.
 *                      `ldc>=max(1,n)` if `ncc>0`; `ldc>=1` if `ncc=0`.
 * @param[out]    rwork Array of dimension (LRWORK).
 *                      LRWORK = `4*n`, if `ncvt=nru=ncc=0`, and
 *                      LRWORK = `4*(n-1)`, otherwise.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: If `info=-i`, the i-th argument had an illegal value
 *                      - `info>0`: the algorithm did not converge; `D` and `E` contain the
 *                        elements of a bidiagonal matrix which is orthogonally
 *                        similar to the input matrix B; if `info=i`, i
 *                        elements of `E` have not converged to zero.
 *
 * @par Internal Parameters:
 * @rst
 * .. code-block:: text
 *
 *     TOLMUL  default = max(10,min(100,EPS**(-1/8)))
 *             TOLMUL controls the convergence criterion of the QR loop.
 *             If it is positive, TOLMUL*EPS is the desired relative
 *                precision in the computed singular values.
 *             If it is negative, abs(TOLMUL*EPS*sigma_max) is the
 *                desired absolute accuracy in the computed singular
 *                values (corresponds to relative accuracy
 *                abs(TOLMUL*EPS) in the largest singular value.
 *             abs(TOLMUL) should be between 1 and 1/EPS, and preferably
 *                between 10 (for fast convergence) and .1/EPS
 *                (for there to be some accuracy in the results).
 *             Default is to lose at either one eighth or 2 of the
 *                available decimal digits in each computed singular value
 *                (whichever is smaller).
 *
 *     MAXITR  default = 6
 *             MAXITR controls the maximum number of passes of the
 *             algorithm through its inner loop. The algorithms stops
 *             (and so fails to converge) if the number of passes
 *             through the inner loop exceeds MAXITR*N**2.
 * @endrst
 */
void cbdsqr(const char* uplo, const INT n, const INT ncvt, const INT nru,
            const INT ncc, f32* restrict D, f32* restrict E,
            c64* restrict VT, const INT ldvt,
            c64* restrict U, const INT ldu,
            c64* restrict C, const INT ldc,
            f32* restrict rwork, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 NEGONE = -1.0f;
    const f32 HNDRTH = 0.01f;
    const f32 TEN = 10.0f;
    const f32 HNDRD = 100.0f;
    const f32 MEIGTH = -0.125f;
    const INT MAXITR = 6;

    INT lower, rotate;
    INT i, idir, isub, iter, iterdivn, j, ll, lll, m;
    INT maxitdivn, nm1, nm12, nm13, oldll, oldm;
    f32 abse, abss, cosl, cosr, cs, eps, f, g, h, mu;
    f32 oldcs, oldsn, r, shift, sigmn, sigmx, sinl, sinr;
    f32 sll, smax, smin, sminoa, sn, thresh, tol, tolmul, unfl;

    /* Test the input parameters */
    *info = 0;
    lower = (uplo[0] == 'L' || uplo[0] == 'l');

    if (!(uplo[0] == 'U' || uplo[0] == 'u') && !lower) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (ncvt < 0) {
        *info = -3;
    } else if (nru < 0) {
        *info = -4;
    } else if (ncc < 0) {
        *info = -5;
    } else if ((ncvt == 0 && ldvt < 1) ||
               (ncvt > 0 && ldvt < ((1 > n) ? 1 : n))) {
        *info = -9;
    } else if (ldu < ((1 > nru) ? 1 : nru)) {
        *info = -11;
    } else if ((ncc == 0 && ldc < 1) ||
               (ncc > 0 && ldc < ((1 > n) ? 1 : n))) {
        *info = -13;
    }

    if (*info != 0) {
        xerbla("CBDSQR", -(*info));
        return;
    }
    if (n == 0) return;
    if (n == 1) goto L160;

    /* ROTATE is true if any singular vectors desired, false otherwise */
    rotate = (ncvt > 0) || (nru > 0) || (ncc > 0);

    /* If no singular vectors desired, use qd algorithm */
    if (!rotate) {
        slasq1(n, D, E, rwork, info);

        /* If the dqds algorithm failed, try to finish with
           the standard QR algorithm */
        if (*info == 0) return;
        *info = 0;
    }

    nm1 = n - 1;
    nm12 = nm1 + nm1;
    nm13 = nm12 + nm1;
    idir = 0;

    /* Get machine constants */
    eps = slamch("Epsilon");
    unfl = slamch("Safe minimum");

    /* If matrix lower bidiagonal, rotate to be upper bidiagonal
     * by applying Givens rotations on the left */
    if (lower) {
        for (i = 0; i < n - 1; i++) {
            slartg(D[i], E[i], &cs, &sn, &r);
            D[i] = r;
            E[i] = sn * D[i + 1];
            D[i + 1] = cs * D[i + 1];
            rwork[i] = cs;
            rwork[nm1 + i] = sn;
        }

        /* Update singular vectors if desired */
        if (nru > 0) {
            clasr("R", "V", "F", nru, n, rwork, &rwork[nm1], U, ldu);
        }
        if (ncc > 0) {
            clasr("L", "V", "F", n, ncc, rwork, &rwork[nm1], C, ldc);
        }
    }

    /* Compute singular values to relative accuracy TOL
     * (By setting TOL to be negative, algorithm will compute
     * singular values to absolute accuracy ABS(TOL)*norm(input matrix)) */
    tolmul = (TEN > (HNDRD < powf(eps, MEIGTH) ? HNDRD : powf(eps, MEIGTH)))
             ? TEN
             : (HNDRD < powf(eps, MEIGTH) ? HNDRD : powf(eps, MEIGTH));
    tol = tolmul * eps;

    /* Compute approximate maximum, minimum singular values */
    smax = ZERO;
    for (i = 0; i < n; i++) {
        smax = (smax > fabsf(D[i])) ? smax : fabsf(D[i]);
    }
    for (i = 0; i < n - 1; i++) {
        smax = (smax > fabsf(E[i])) ? smax : fabsf(E[i]);
    }

    smin = ZERO;
    if (tol >= ZERO) {
        /* Relative accuracy desired */
        sminoa = fabsf(D[0]);
        if (sminoa == ZERO) goto L50;
        mu = sminoa;
        for (i = 1; i < n; i++) {
            mu = fabsf(D[i]) * (mu / (mu + fabsf(E[i - 1])));
            sminoa = (sminoa < mu) ? sminoa : mu;
            if (sminoa == ZERO) goto L50;
        }
    L50:
        sminoa = sminoa / sqrtf((f32)n);
        thresh = (tol * sminoa > MAXITR * (n * (n * unfl)))
                 ? tol * sminoa
                 : MAXITR * (n * (n * unfl));
    } else {
        /* Absolute accuracy desired */
        thresh = (fabsf(tol) * smax > MAXITR * (n * (n * unfl)))
                 ? fabsf(tol) * smax
                 : MAXITR * (n * (n * unfl));
    }

    /* Prepare for main iteration loop for the singular values
     * (MAXIT is the maximum number of passes through the inner
     * loop permitted before nonconvergence signalled.) */
    maxitdivn = MAXITR * n;
    iterdivn = 0;
    iter = -1;
    oldll = -1;
    oldm = -1;

    /* M points to last element of unconverged part of matrix */
    m = n;

    /* Begin main iteration loop */
L60:
    /* Check for convergence or exceeding iteration count */
    if (m <= 1) goto L160;

    if (iter >= n) {
        iter = iter - n;
        iterdivn = iterdivn + 1;
        if (iterdivn >= maxitdivn) goto L200;
    }

    /* Find diagonal block of matrix to work on */
    if (tol < ZERO && fabsf(D[m - 1]) <= thresh) {
        D[m - 1] = ZERO;
    }
    smax = fabsf(D[m - 1]);

    for (lll = 1; lll <= m - 1; lll++) {
        ll = m - lll - 1;
        abss = fabsf(D[ll]);
        abse = fabsf(E[ll]);
        if (tol < ZERO && abss <= thresh) {
            D[ll] = ZERO;
        }
        /* An exact zero always marks a split, also when THRESH is NaN
         * because the input contains an Inf; otherwise the convergence
         * tests below zero E( M-1 ) and return here without the split
         * ever being found. */
        if (abse <= thresh || abse == ZERO) goto L80;
        smax = (smax > abss) ? smax : abss;
        smax = (smax > abse) ? smax : abse;
    }
    ll = -1;
    goto L90;

L80:
    E[ll] = ZERO;

    /* Matrix splits since E(LL) = 0 */
    if (ll == m - 2) {
        /* Convergence of bottom singular value, return to top of loop */
        m = m - 1;
        goto L60;
    }

L90:
    ll = ll + 1;

    /* E(LL) through E(M-1) are nonzero, E(LL-1) is zero */
    if (ll == m - 2) {
        /* 2 by 2 block, handle separately */
        slasv2(D[m - 2], E[m - 2], D[m - 1], &sigmn, &sigmx, &sinr,
               &cosr, &sinl, &cosl);
        D[m - 2] = sigmx;
        E[m - 2] = ZERO;
        D[m - 1] = sigmn;

        /* Compute singular vectors, if desired */
        if (ncvt > 0) {
            cblas_csrot(ncvt, &VT[m - 2], ldvt, &VT[m - 1], ldvt,
                       cosr, sinr);
        }
        if (nru > 0) {
            cblas_csrot(nru, &U[(m - 2) * ldu], 1, &U[(m - 1) * ldu], 1, cosl, sinl);
        }
        if (ncc > 0) {
            cblas_csrot(ncc, &C[m - 2], ldc, &C[m - 1], ldc, cosl, sinl);
        }
        m = m - 2;
        goto L60;
    }

    /* If working on new submatrix, choose shift direction
     * (from larger end diagonal element towards smaller) */
    if (ll > oldm || m < oldll) {
        if (fabsf(D[ll]) >= fabsf(D[m - 1])) {
            /* Chase bulge from top (big end) to bottom (small end) */
            idir = 1;
        } else {
            /* Chase bulge from bottom (big end) to top (small end) */
            idir = 2;
        }
    }

    /* Apply convergence tests */
    if (idir == 1) {
        /* Run convergence test in forward direction
         * First apply standard test to bottom of matrix */
        if (fabsf(E[m - 2]) <= fabsf(tol) * fabsf(D[m - 1]) ||
            (tol < ZERO && fabsf(E[m - 2]) <= thresh)) {
            E[m - 2] = ZERO;
            goto L60;
        }

        if (tol >= ZERO) {
            /* If relative accuracy desired,
             * apply convergence criterion forward */
            mu = fabsf(D[ll]);
            smin = mu;
            for (lll = ll; lll <= m - 2; lll++) {
                if (fabsf(E[lll]) <= tol * mu) {
                    E[lll] = ZERO;
                    goto L60;
                }
                mu = fabsf(D[lll + 1]) * (mu / (mu + fabsf(E[lll])));
                smin = (smin < mu) ? smin : mu;
            }
        }
    } else {
        /* Run convergence test in backward direction
         * First apply standard test to top of matrix */
        if (fabsf(E[ll]) <= fabsf(tol) * fabsf(D[ll]) ||
            (tol < ZERO && fabsf(E[ll]) <= thresh)) {
            E[ll] = ZERO;
            goto L60;
        }

        if (tol >= ZERO) {
            /* If relative accuracy desired,
             * apply convergence criterion backward */
            mu = fabsf(D[m - 1]);
            smin = mu;
            for (lll = m - 2; lll >= ll; lll--) {
                if (fabsf(E[lll]) <= tol * mu) {
                    E[lll] = ZERO;
                    goto L60;
                }
                mu = fabsf(D[lll]) * (mu / (mu + fabsf(E[lll])));
                smin = (smin < mu) ? smin : mu;
            }
        }
    }
    oldll = ll;
    oldm = m;

    /* Compute shift.  First, test if shifting would ruin relative
     * accuracy, and if so set the shift to zero. */
    if (tol >= ZERO && n * tol * (smin / smax) <= (eps > HNDRTH * tol ? eps : HNDRTH * tol)) {
        /* Use a zero shift to avoid loss of relative accuracy */
        shift = ZERO;
    } else {
        /* Compute the shift from 2-by-2 block at end of matrix */
        if (idir == 1) {
            sll = fabsf(D[ll]);
            slas2(D[m - 2], E[m - 2], D[m - 1], &shift, &r);
        } else {
            sll = fabsf(D[m - 1]);
            slas2(D[ll], E[ll], D[ll + 1], &shift, &r);
        }

        /* Test if shift negligible, and if so set to zero */
        if (sll > ZERO) {
            if ((shift / sll) * (shift / sll) < eps) {
                shift = ZERO;
            }
        }
    }

    /* Increment iteration count */
    iter = iter + m - ll;

    /* If SHIFT = 0, do simplified QR iteration */
    if (shift == ZERO) {
        if (idir == 1) {
            /* Chase bulge from top to bottom
             * Save cosines and sines for later singular vector updates */
            cs = ONE;
            oldcs = ONE;
            for (i = ll; i <= m - 2; i++) {
                slartg(D[i] * cs, E[i], &cs, &sn, &r);
                if (i > ll) {
                    E[i - 1] = oldsn * r;
                }
                slartg(oldcs * r, D[i + 1] * sn, &oldcs, &oldsn, &D[i]);
                rwork[i - ll] = cs;
                rwork[i - ll + nm1] = sn;
                rwork[i - ll + nm12] = oldcs;
                rwork[i - ll + nm13] = oldsn;
            }
            h = D[m - 1] * cs;
            D[m - 1] = h * oldcs;
            E[m - 2] = h * oldsn;

            /* Update singular vectors */
            if (ncvt > 0) {
                clasr("L", "V", "F", m - ll, ncvt, rwork,
                      &rwork[nm1], &VT[ll], ldvt);
            }
            if (nru > 0) {
                clasr("R", "V", "F", nru, m - ll,
                      &rwork[nm12], &rwork[nm13], &U[ll * ldu], ldu);
            }
            if (ncc > 0) {
                clasr("L", "V", "F", m - ll, ncc,
                      &rwork[nm12], &rwork[nm13], &C[ll], ldc);
            }

            /* Test convergence */
            if (fabsf(E[m - 2]) <= thresh) {
                E[m - 2] = ZERO;
            }
        } else {
            /* Chase bulge from bottom to top
             * Save cosines and sines for later singular vector updates */
            cs = ONE;
            oldcs = ONE;
            for (i = m - 1; i >= ll + 1; i--) {
                slartg(D[i] * cs, E[i - 1], &cs, &sn, &r);
                if (i < m - 1) {
                    E[i] = oldsn * r;
                }
                slartg(oldcs * r, D[i - 1] * sn, &oldcs, &oldsn, &D[i]);
                rwork[i - ll - 1] = cs;
                rwork[i - ll - 1 + nm1] = -sn;
                rwork[i - ll - 1 + nm12] = oldcs;
                rwork[i - ll - 1 + nm13] = -oldsn;
            }
            h = D[ll] * cs;
            D[ll] = h * oldcs;
            E[ll] = h * oldsn;

            /* Update singular vectors */
            if (ncvt > 0) {
                clasr("L", "V", "B", m - ll, ncvt,
                      &rwork[nm12], &rwork[nm13], &VT[ll], ldvt);
            }
            if (nru > 0) {
                clasr("R", "V", "B", nru, m - ll, rwork,
                      &rwork[nm1], &U[ll * ldu], ldu);
            }
            if (ncc > 0) {
                clasr("L", "V", "B", m - ll, ncc, rwork,
                      &rwork[nm1], &C[ll], ldc);
            }

            /* Test convergence */
            if (fabsf(E[ll]) <= thresh) {
                E[ll] = ZERO;
            }
        }
    } else {
        /* Use nonzero shift */
        if (idir == 1) {
            /* Chase bulge from top to bottom
             * Save cosines and sines for later singular vector updates */
            f = (fabsf(D[ll]) - shift) *
                (copysignf(ONE, D[ll]) + shift / D[ll]);
            g = E[ll];
            for (i = ll; i <= m - 2; i++) {
                slartg(f, g, &cosr, &sinr, &r);
                if (i > ll) {
                    E[i - 1] = r;
                }
                f = cosr * D[i] + sinr * E[i];
                E[i] = cosr * E[i] - sinr * D[i];
                g = sinr * D[i + 1];
                D[i + 1] = cosr * D[i + 1];
                slartg(f, g, &cosl, &sinl, &r);
                D[i] = r;
                f = cosl * E[i] + sinl * D[i + 1];
                D[i + 1] = cosl * D[i + 1] - sinl * E[i];
                if (i < m - 2) {
                    g = sinl * E[i + 1];
                    E[i + 1] = cosl * E[i + 1];
                }
                rwork[i - ll] = cosr;
                rwork[i - ll + nm1] = sinr;
                rwork[i - ll + nm12] = cosl;
                rwork[i - ll + nm13] = sinl;
            }
            E[m - 2] = f;

            /* Update singular vectors */
            if (ncvt > 0) {
                clasr("L", "V", "F", m - ll, ncvt, rwork,
                      &rwork[nm1], &VT[ll], ldvt);
            }
            if (nru > 0) {
                clasr("R", "V", "F", nru, m - ll,
                      &rwork[nm12], &rwork[nm13], &U[ll * ldu], ldu);
            }
            if (ncc > 0) {
                clasr("L", "V", "F", m - ll, ncc,
                      &rwork[nm12], &rwork[nm13], &C[ll], ldc);
            }

            /* Test convergence */
            if (fabsf(E[m - 2]) <= thresh) {
                E[m - 2] = ZERO;
            }
        } else {
            /* Chase bulge from bottom to top
             * Save cosines and sines for later singular vector updates */
            f = (fabsf(D[m - 1]) - shift) *
                (copysignf(ONE, D[m - 1]) + shift / D[m - 1]);
            g = E[m - 2];
            for (i = m - 1; i >= ll + 1; i--) {
                slartg(f, g, &cosr, &sinr, &r);
                if (i < m - 1) {
                    E[i] = r;
                }
                f = cosr * D[i] + sinr * E[i - 1];
                E[i - 1] = cosr * E[i - 1] - sinr * D[i];
                g = sinr * D[i - 1];
                D[i - 1] = cosr * D[i - 1];
                slartg(f, g, &cosl, &sinl, &r);
                D[i] = r;
                f = cosl * E[i - 1] + sinl * D[i - 1];
                D[i - 1] = cosl * D[i - 1] - sinl * E[i - 1];
                if (i > ll + 1) {
                    g = sinl * E[i - 2];
                    E[i - 2] = cosl * E[i - 2];
                }
                rwork[i - ll - 1] = cosr;
                rwork[i - ll - 1 + nm1] = -sinr;
                rwork[i - ll - 1 + nm12] = cosl;
                rwork[i - ll - 1 + nm13] = -sinl;
            }
            E[ll] = f;

            /* Test convergence */
            if (fabsf(E[ll]) <= thresh) {
                E[ll] = ZERO;
            }

            /* Update singular vectors if desired */
            if (ncvt > 0) {
                clasr("L", "V", "B", m - ll, ncvt,
                      &rwork[nm12], &rwork[nm13], &VT[ll], ldvt);
            }
            if (nru > 0) {
                clasr("R", "V", "B", nru, m - ll, rwork,
                      &rwork[nm1], &U[ll * ldu], ldu);
            }
            if (ncc > 0) {
                clasr("L", "V", "B", m - ll, ncc, rwork,
                      &rwork[nm1], &C[ll], ldc);
            }
        }
    }

    /* QR iteration finished, go back and check convergence */
    goto L60;

    /* All singular values converged, so make them positive */
L160:
    for (i = 0; i < n; i++) {
        if (D[i] == ZERO) {
            /* Avoid -ZERO */
            D[i] = ZERO;
        }
        if (D[i] < ZERO) {
            D[i] = -D[i];

            /* Change sign of singular vectors, if desired */
            if (ncvt > 0) {
                cblas_csscal(ncvt, NEGONE, &VT[i], ldvt);
            }
        }
    }

    /* Sort the singular values into decreasing order (insertion sort on
     * singular values, but only one transposition per singular vector) */
    for (i = 0; i < n - 1; i++) {
        /* Scan for smallest D(I) */
        isub = 0;
        smin = D[0];
        for (j = 1; j < n - i; j++) {
            if (D[j] <= smin) {
                isub = j;
                smin = D[j];
            }
        }
        if (isub != n - 1 - i) {
            /* Swap singular values and vectors */
            D[isub] = D[n - 1 - i];
            D[n - 1 - i] = smin;
            if (ncvt > 0) {
                cblas_cswap(ncvt, &VT[isub], ldvt, &VT[n - 1 - i], ldvt);
            }
            if (nru > 0) {
                cblas_cswap(nru, &U[isub * ldu], 1, &U[(n - 1 - i) * ldu], 1);
            }
            if (ncc > 0) {
                cblas_cswap(ncc, &C[isub], ldc, &C[n - 1 - i], ldc);
            }
        }
    }
    return;

    /* Maximum number of iterations exceeded, failure to converge */
L200:
    *info = 0;
    for (i = 0; i < n - 1; i++) {
        if (E[i] != ZERO) {
            (*info)++;
        }
    }
    return;
}
