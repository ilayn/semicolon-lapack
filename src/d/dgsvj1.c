/**
 * @file dgsvj1.c
 * @brief DGSVJ1 is a pre-processor for DGESVJ that applies Jacobi rotations
 *        targeting specific pivot pairs in off-diagonal blocks.
 */

#include "semicolon_lapack_double.h"
#include <math.h>
#include "semicolon_cblas.h"

static const f64 ZERO = 0.0;
static const f64 HALF = 0.5;
static const f64 ONE = 1.0;

/**
 * DGSVJ1 is called from DGESVJ as a pre-processor and that is its main
 * purpose. It applies Jacobi rotations in the same way as DGESVJ does, but
 * it targets only particular pivots and it does not check convergence
 * (stopping criterion). Few tuning parameters (marked by [TP]) are
 * available for the implementer.
 *
 * @param[in]     jobv    Specifies whether the output from this procedure is used
 *                        to compute the matrix V:
 *                        - `'V'`: the product of the Jacobi rotations is accumulated
 *                          by postmultiplying the N-by-N array `V`.
 *                          (See the description of `V`.)
 *                        - `'A'`: the product of the Jacobi rotations is accumulated
 *                          by postmultiplying the MV-by-N array `V`.
 *                          (See the descriptions of `mv` and `V`.)
 *                        - `'N'`: the Jacobi rotations are not accumulated.
 * @param[in]     m       The number of rows of the input matrix A. `m>=0`.
 * @param[in]     n       The number of columns of the input matrix A.
 *                        `m>=n>=0`.
 * @param[in]     n1      `n1` specifies the 2 x 2 block partition, the first `n1` columns are
 *                        rotated 'against' the remaining `n-n1` columns of A.
 * @param[in,out] A       Array of dimension (`lda`, `n`).
 *                        On entry, M-by-N matrix A, such that `A*diag(D)` represents
 *                        the input matrix.
 *                        On exit,
 *                        `A_onexit * D_onexit` represents the input matrix `A*diag(D)`
 *                        post-multiplied by a sequence of Jacobi rotations, where the
 *                        rotation threshold and the total number of sweeps are given in
 *                        `tol` and `nsweep`, respectively.
 *                        (See the descriptions of `n1`, `D`, `tol` and `nsweep`.)
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in,out] D       Array of dimension (`n`).
 *                        The array `D` accumulates the scaling factors from the fast scaled
 *                        Jacobi rotations.
 *                        On entry, `A*diag(D)` represents the input matrix.
 *                        On exit, `A_onexit*diag(D_onexit)` represents the input matrix
 *                        post-multiplied by a sequence of Jacobi rotations, where the
 *                        rotation threshold and the total number of sweeps are given in
 *                        `tol` and `nsweep`, respectively.
 *                        (See the descriptions of `n1`, `A`, `tol` and `nsweep`.)
 * @param[in,out] SVA     Array of dimension (`n`).
 *                        On entry, `SVA` contains the Euclidean norms of the columns of
 *                        the matrix `A*diag(D)`.
 *                        On exit, `SVA` contains the Euclidean norms of the columns of
 *                        the matrix `A_onexit*diag(D_onexit)`.
 * @param[in]     mv      If `jobv='A'`, then `mv` rows of `V` are post-multiplied by a
 *                        sequence of Jacobi rotations.
 *                        If `jobv='N'`, then `mv` is not referenced.
 * @param[in,out] V       Array of dimension (`ldv`, `n`).
 *                        If `jobv='V'`, then `n` rows of `V` are post-multiplied by a
 *                        sequence of Jacobi rotations.
 *                        If `jobv='A'`, then `mv` rows of `V` are post-multiplied by a
 *                        sequence of Jacobi rotations.
 *                        If `jobv='N'`, then `V` is not referenced.
 * @param[in]     ldv     The leading dimension of the array `V`, `ldv>=1`.
 *                        If `jobv='V'`, `ldv>=n`.
 *                        If `jobv='A'`, `ldv>=mv`.
 * @param[in]     eps     `eps=DLAMCH('Epsilon')`
 * @param[in]     sfmin   `sfmin=DLAMCH('Safe Minimum')`
 * @param[in]     tol     `tol` is the threshold for Jacobi rotations. For a pair
 *                        `A(:,p)`, `A(:,q)` of pivot columns, the Jacobi rotation is
 *                        applied only if `ABS(COS(angle(A(:,p),A(:,q))))>tol`.
 * @param[in]     nsweep  `nsweep` is the number of sweeps of Jacobi rotations to be
 *                        performed.
 * @param[out]    work    Array of dimension (`lwork`).
 * @param[in]     lwork   `lwork` is the dimension of `work`. `lwork>=m`.
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, then the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * DGSVJ1 applies few sweeps of Jacobi rotations in the column space of
 * the input M-by-N matrix A. The pivot pairs are taken from the (1,2)
 * off-diagonal block in the corresponding N-by-N Gram matrix A^T * A. The
 * block-entries (tiles) of the (1,2) off-diagonal block are marked by the
 * [x]'s in the following scheme:
 *
 * .. code-block:: text
 *
 *     | *  *  * [x] [x] [x]|
 *     | *  *  * [x] [x] [x]|    Row-cycling in the nblr-by-nblc [x] blocks.
 *     | *  *  * [x] [x] [x]|    Row-cyclic pivoting inside each [x] block.
 *     |[x] [x] [x] *  *  * |
 *     |[x] [x] [x] *  *  * |
 *     |[x] [x] [x] *  *  * |
 *
 * In terms of the columns of A, the first ``n1`` columns are rotated 'against'
 * the remaining ``n-n1`` columns, trying to increase the angle between the
 * corresponding subspaces. The off-diagonal block is n1-by-(n-n1) and it is
 * tiled using quadratic tiles of side KBL. Here, KBL is a tuning parameter.
 * The number of sweeps is given in ``nsweep`` and the orthogonality threshold
 * is given in ``tol``.
 * @endrst
 */
void dgsvj1(const char* jobv, const INT m, const INT n, const INT n1,
            f64* restrict A, const INT lda,
            f64* restrict D, f64* restrict SVA,
            const INT mv, f64* restrict V, const INT ldv,
            const f64 eps, const f64 sfmin, const f64 tol,
            const INT nsweep, f64* restrict work, const INT lwork,
            INT* info)
{
    INT applv, rsvec, mvl;
    INT i, ibr, igl, p, q, kbl, nblr, nblc;
    INT blskip, rowskip, swband;
    INT notrot, pskipped, iswrot, ijblsk, emptsw;
    INT ierr, jbc, jgl;
    f64 aapp, aapp0, aapq, aaqq, apoaq, aqoap;
    f64 big, bigtheta, cs, sn, t, temp1, theta, thsign;
    f64 mxaapq, mxsinj, rootbig, rooteps, rootsfmin, roottol, small;
    f64 fastr[5];

    /* Test the input parameters */
    applv = (jobv[0] == 'A' || jobv[0] == 'a');
    rsvec = (jobv[0] == 'V' || jobv[0] == 'v');

    if (!rsvec && !applv && !(jobv[0] == 'N' || jobv[0] == 'n')) {
        *info = -1;
    } else if (m < 0) {
        *info = -2;
    } else if (n < 0 || n > m) {
        *info = -3;
    } else if (n1 < 0) {
        *info = -4;
    } else if (lda < m) {
        *info = -6;
    } else if ((rsvec || applv) && mv < 0) {
        *info = -9;
    } else if ((rsvec && ldv < n) || (applv && ldv < mv)) {
        *info = -11;
    } else if (tol <= eps) {
        *info = -14;
    } else if (nsweep < 0) {
        *info = -15;
    } else if (lwork < m) {
        *info = -17;
    } else {
        *info = 0;
    }

    if (*info != 0) {
        xerbla("DGSVJ1", -(*info));
        return;
    }

    if (rsvec) {
        mvl = n;
    } else if (applv) {
        mvl = mv;
    } else {
        mvl = 0;
    }
    rsvec = rsvec || applv;

    rooteps = sqrt(eps);
    rootsfmin = sqrt(sfmin);
    small = sfmin / eps;
    big = ONE / sfmin;
    rootbig = ONE / rootsfmin;
    bigtheta = ONE / rooteps;
    roottol = sqrt(tol);

    emptsw = n1 * (n - n1);
    fastr[0] = ZERO;

    /* Row-cyclic pivot strategy with de Rijk's pivoting */
    kbl = (8 < n) ? 8 : n;
    nblr = n1 / kbl;
    if (nblr * kbl != n1) nblr = nblr + 1;

    nblc = (n - n1) / kbl;
    if (nblc * kbl != (n - n1)) nblc = nblc + 1;

    blskip = kbl * kbl + 1;
    rowskip = (5 < kbl) ? 5 : kbl;
    swband = 0;

    /* .. go go go ... */
    for (i = 0; i < nsweep; i++) {
        mxaapq = ZERO;
        mxsinj = ZERO;
        iswrot = 0;
        notrot = 0;
        pskipped = 0;

        for (ibr = 0; ibr < nblr; ibr++) {
            igl = ibr * kbl;

            /* ... go to the off diagonal blocks */
            for (jbc = 0; jbc < nblc; jbc++) {
                jgl = n1 + jbc * kbl;
                ijblsk = 0;

                for (p = igl; p < ((igl + kbl < n1) ? igl + kbl : n1); p++) {
                    aapp = SVA[p];

                    if (aapp > ZERO) {
                        pskipped = 0;

                        for (q = jgl; q < ((jgl + kbl < n) ? jgl + kbl : n); q++) {
                            aaqq = SVA[q];

                            if (aaqq > ZERO) {
                                aapp0 = aapp;
                                INT rotok;

                                if (aaqq >= ONE) {
                                    if (aapp >= aaqq) {
                                        rotok = (small * aapp) <= aaqq;
                                    } else {
                                        rotok = (small * aaqq) <= aapp;
                                    }
                                    if (aapp < (big / aaqq)) {
                                        aapq = (cblas_ddot(m, &A[p * lda], 1, &A[q * lda], 1) *
                                                D[p] * D[q] / aaqq) / aapp;
                                    } else {
                                        cblas_dcopy(m, &A[p * lda], 1, work, 1);
                                        dlascl("G", 0, 0, aapp, D[p], m, 1, work, lda, &ierr);
                                        aapq = cblas_ddot(m, work, 1, &A[q * lda], 1) * D[q] / aaqq;
                                    }
                                } else {
                                    if (aapp >= aaqq) {
                                        rotok = aapp <= (aaqq / small);
                                    } else {
                                        rotok = aaqq <= (aapp / small);
                                    }
                                    if (aapp > (small / aaqq)) {
                                        aapq = (cblas_ddot(m, &A[p * lda], 1, &A[q * lda], 1) *
                                                D[p] * D[q] / aaqq) / aapp;
                                    } else {
                                        cblas_dcopy(m, &A[q * lda], 1, work, 1);
                                        dlascl("G", 0, 0, aaqq, D[q], m, 1, work, lda, &ierr);
                                        aapq = cblas_ddot(m, work, 1, &A[p * lda], 1) * D[p] / aapp;
                                    }
                                }

                                mxaapq = (mxaapq > fabs(aapq)) ? mxaapq : fabs(aapq);

                                /* TO rotate or NOT to rotate, THAT is the question ... */
                                if (fabs(aapq) > tol) {
                                    notrot = 0;
                                    pskipped = 0;
                                    iswrot++;

                                    if (rotok) {
                                        aqoap = aaqq / aapp;
                                        apoaq = aapp / aaqq;
                                        theta = -HALF * fabs(aqoap - apoaq) / aapq;
                                        if (aaqq > aapp0) theta = -theta;

                                        if (fabs(theta) > bigtheta) {
                                            t = HALF / theta;
                                            fastr[2] = t * D[p] / D[q];
                                            fastr[3] = -t * D[q] / D[p];
                                            cblas_drotm(m, &A[p * lda], 1, &A[q * lda], 1, fastr);
                                            if (rsvec) {
                                                cblas_drotm(mvl, &V[p * ldv], 1, &V[q * ldv], 1, fastr);
                                            }
                                            SVA[q] = aaqq * sqrt((ZERO > ONE + t * apoaq * aapq)
                                                ? ZERO : ONE + t * apoaq * aapq);
                                            aapp = aapp * sqrt((ZERO > ONE - t * aqoap * aapq)
                                                ? ZERO : ONE - t * aqoap * aapq);
                                            mxsinj = (mxsinj > fabs(t)) ? mxsinj : fabs(t);
                                        } else {
                                            /* choose correct signum for THETA and rotate */
                                            thsign = -copysign(ONE, aapq);
                                            if (aaqq > aapp0) thsign = -thsign;
                                            t = ONE / (theta + thsign * sqrt(ONE + theta * theta));
                                            cs = sqrt(ONE / (ONE + t * t));
                                            sn = t * cs;
                                            mxsinj = (mxsinj > fabs(sn)) ? mxsinj : fabs(sn);
                                            SVA[q] = aaqq * sqrt((ZERO > ONE + t * apoaq * aapq)
                                                ? ZERO : ONE + t * apoaq * aapq);
                                            aapp = aapp * sqrt((ZERO > ONE - t * aqoap * aapq)
                                                ? ZERO : ONE - t * aqoap * aapq);

                                            apoaq = D[p] / D[q];
                                            aqoap = D[q] / D[p];

                                            if (D[p] >= ONE) {
                                                if (D[q] >= ONE) {
                                                    fastr[2] = t * apoaq;
                                                    fastr[3] = -t * aqoap;
                                                    D[p] = D[p] * cs;
                                                    D[q] = D[q] * cs;
                                                    cblas_drotm(m, &A[p * lda], 1, &A[q * lda], 1, fastr);
                                                    if (rsvec) {
                                                        cblas_drotm(mvl, &V[p * ldv], 1, &V[q * ldv], 1, fastr);
                                                    }
                                                } else {
                                                    cblas_daxpy(m, -t * aqoap, &A[q * lda], 1, &A[p * lda], 1);
                                                    cblas_daxpy(m, cs * sn * apoaq, &A[p * lda], 1, &A[q * lda], 1);
                                                    if (rsvec) {
                                                        cblas_daxpy(mvl, -t * aqoap, &V[q * ldv], 1, &V[p * ldv], 1);
                                                        cblas_daxpy(mvl, cs * sn * apoaq, &V[p * ldv], 1, &V[q * ldv], 1);
                                                    }
                                                    D[p] = D[p] * cs;
                                                    D[q] = D[q] / cs;
                                                }
                                            } else {
                                                if (D[q] >= ONE) {
                                                    cblas_daxpy(m, t * apoaq, &A[p * lda], 1, &A[q * lda], 1);
                                                    cblas_daxpy(m, -cs * sn * aqoap, &A[q * lda], 1, &A[p * lda], 1);
                                                    if (rsvec) {
                                                        cblas_daxpy(mvl, t * apoaq, &V[p * ldv], 1, &V[q * ldv], 1);
                                                        cblas_daxpy(mvl, -cs * sn * aqoap, &V[q * ldv], 1, &V[p * ldv], 1);
                                                    }
                                                    D[p] = D[p] / cs;
                                                    D[q] = D[q] * cs;
                                                } else {
                                                    if (D[p] >= D[q]) {
                                                        cblas_daxpy(m, -t * aqoap, &A[q * lda], 1, &A[p * lda], 1);
                                                        cblas_daxpy(m, cs * sn * apoaq, &A[p * lda], 1, &A[q * lda], 1);
                                                        D[p] = D[p] * cs;
                                                        D[q] = D[q] / cs;
                                                        if (rsvec) {
                                                            cblas_daxpy(mvl, -t * aqoap, &V[q * ldv], 1, &V[p * ldv], 1);
                                                            cblas_daxpy(mvl, cs * sn * apoaq, &V[p * ldv], 1, &V[q * ldv], 1);
                                                        }
                                                    } else {
                                                        cblas_daxpy(m, t * apoaq, &A[p * lda], 1, &A[q * lda], 1);
                                                        cblas_daxpy(m, -cs * sn * aqoap, &A[q * lda], 1, &A[p * lda], 1);
                                                        D[p] = D[p] / cs;
                                                        D[q] = D[q] * cs;
                                                        if (rsvec) {
                                                            cblas_daxpy(mvl, t * apoaq, &V[p * ldv], 1, &V[q * ldv], 1);
                                                            cblas_daxpy(mvl, -cs * sn * aqoap, &V[q * ldv], 1, &V[p * ldv], 1);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        if (aapp > aaqq) {
                                            cblas_dcopy(m, &A[p * lda], 1, work, 1);
                                            dlascl("G", 0, 0, aapp, ONE, m, 1, work, lda, &ierr);
                                            dlascl("G", 0, 0, aaqq, ONE, m, 1, &A[q * lda], lda, &ierr);
                                            temp1 = -aapq * D[p] / D[q];
                                            cblas_daxpy(m, temp1, work, 1, &A[q * lda], 1);
                                            dlascl("G", 0, 0, ONE, aaqq, m, 1, &A[q * lda], lda, &ierr);
                                            SVA[q] = aaqq * sqrt((ZERO > ONE - aapq * aapq)
                                                ? ZERO : ONE - aapq * aapq);
                                            mxsinj = (mxsinj > sfmin) ? mxsinj : sfmin;
                                        } else {
                                            cblas_dcopy(m, &A[q * lda], 1, work, 1);
                                            dlascl("G", 0, 0, aaqq, ONE, m, 1, work, lda, &ierr);
                                            dlascl("G", 0, 0, aapp, ONE, m, 1, &A[p * lda], lda, &ierr);
                                            temp1 = -aapq * D[q] / D[p];
                                            cblas_daxpy(m, temp1, work, 1, &A[p * lda], 1);
                                            dlascl("G", 0, 0, ONE, aapp, m, 1, &A[p * lda], lda, &ierr);
                                            SVA[p] = aapp * sqrt((ZERO > ONE - aapq * aapq)
                                                ? ZERO : ONE - aapq * aapq);
                                            mxsinj = (mxsinj > sfmin) ? mxsinj : sfmin;
                                        }
                                    }

                                    /* In the case of cancellation in updating SVA(q)
                                     * .. recompute SVA(q) */
                                    if ((SVA[q] / aaqq) * (SVA[q] / aaqq) <= rooteps) {
                                        if (aaqq < rootbig && aaqq > rootsfmin) {
                                            SVA[q] = cblas_dnrm2(m, &A[q * lda], 1) * D[q];
                                        } else {
                                            t = ZERO;
                                            aaqq = ONE;
                                            dlassq(m, &A[q * lda], 1, &t, &aaqq);
                                            SVA[q] = t * sqrt(aaqq) * D[q];
                                        }
                                    }
                                    if ((aapp / aapp0) * (aapp / aapp0) <= rooteps) {
                                        if (aapp < rootbig && aapp > rootsfmin) {
                                            aapp = cblas_dnrm2(m, &A[p * lda], 1) * D[p];
                                        } else {
                                            t = ZERO;
                                            aapp = ONE;
                                            dlassq(m, &A[p * lda], 1, &t, &aapp);
                                            aapp = t * sqrt(aapp) * D[p];
                                        }
                                        SVA[p] = aapp;
                                    }
                                } else {
                                    notrot++;
                                    pskipped++;
                                    ijblsk++;
                                }
                            } else {
                                notrot++;
                                pskipped++;
                                ijblsk++;
                            }

                            if (i < swband && ijblsk >= blskip) {
                                SVA[p] = aapp;
                                notrot = 0;
                                goto L2011;
                            }
                            if (i < swband && pskipped > rowskip) {
                                aapp = -aapp;
                                notrot = 0;
                                goto L2203;
                            }
                        } /* end of the q-loop */
L2203:
                        SVA[p] = aapp;
                    } else {
                        if (aapp == ZERO) {
                            notrot += ((jgl + kbl < n) ? jgl + kbl : n) - jgl;
                        }
                        if (aapp < ZERO) notrot = 0;
                    }
                } /* end of the p-loop */
            } /* end of the jbc-loop */

L2011:
            /* bailed out of the jbc-loop */
            for (p = igl; p < ((igl + kbl < n) ? igl + kbl : n); p++) {
                SVA[p] = fabs(SVA[p]);
            }
        } /* end of the ibr-loop */

        /* .. update SVA(n-1) */
        if (SVA[n - 1] < rootbig && SVA[n - 1] > rootsfmin) {
            SVA[n - 1] = cblas_dnrm2(m, &A[(n - 1) * lda], 1) * D[n - 1];
        } else {
            t = ZERO;
            aapp = ONE;
            dlassq(m, &A[(n - 1) * lda], 1, &t, &aapp);
            SVA[n - 1] = t * sqrt(aapp) * D[n - 1];
        }

        /* Additional steering devices */
        if (i + 1 < swband && (mxaapq <= roottol || iswrot <= n)) {
            swband = i + 1;
        }

        if (i > swband && mxaapq < (f64)n * tol && (f64)n * mxaapq * mxsinj < tol) {
            goto L1994;
        }

        if (notrot >= emptsw) goto L1994;
    } /* end i=0:NSWEEP-1 loop */

    /* Reaching this point means that the procedure has completed the given
     * number of sweeps. */
    *info = nsweep - 1;
    goto L1995;

L1994:
    /* Reaching this point means that during the i-th sweep all pivots were
     * below the given threshold, causing early exit. */
    *info = 0;

L1995:
    /* Sort the vector D */
    for (p = 0; p < n - 1; p++) {
        q = cblas_idamax(n - p, &SVA[p], 1) + p;
        if (p != q) {
            temp1 = SVA[p];
            SVA[p] = SVA[q];
            SVA[q] = temp1;
            temp1 = D[p];
            D[p] = D[q];
            D[q] = temp1;
            cblas_dswap(m, &A[p * lda], 1, &A[q * lda], 1);
            if (rsvec) {
                cblas_dswap(mvl, &V[p * ldv], 1, &V[q * ldv], 1);
            }
        }
    }
}
