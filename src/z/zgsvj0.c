/**
 * @file zgsvj0.c
 * @brief ZGSVJ0 is a pre-processor for ZGESVJ that applies Jacobi rotations.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"

static const f64 ZERO = 0.0;
static const f64 HALF = 0.5;
static const f64 ONE = 1.0;

/**
 * ZGSVJ0 is called from ZGESVJ as a pre-processor and that is its main
 * purpose. It applies Jacobi rotations in the same way as ZGESVJ does, but
 * it does not check convergence (stopping criterion). Few tuning
 * parameters (marked by [TP]) are available for the implementer.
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
 * @param[in,out] A       Array of dimension (`lda`, `n`).
 *                        On entry, M-by-N matrix A, such that `A*diag(D)` represents
 *                        the input matrix.
 *                        On exit,
 *                        `A_onexit * diag(D_onexit)` represents the input matrix `A*diag(D)`
 *                        post-multiplied by a sequence of Jacobi rotations, where the
 *                        rotation threshold and the total number of sweeps are given in
 *                        `tol` and `nsweep`, respectively.
 *                        (See the descriptions of `D`, `tol` and `nsweep`.)
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in,out] D       Array of dimension (`n`).
 *                        The array `D` accumulates the scaling factors from the complex scaled
 *                        Jacobi rotations.
 *                        On entry, `A*diag(D)` represents the input matrix.
 *                        On exit, `A_onexit*diag(D_onexit)` represents the input matrix
 *                        post-multiplied by a sequence of Jacobi rotations, where the
 *                        rotation threshold and the total number of sweeps are given in
 *                        `tol` and `nsweep`, respectively.
 *                        (See the descriptions of `A`, `tol` and `nsweep`.)
 * @param[in,out] SVA     Array of dimension (`n`).
 *                        On entry, `SVA` contains the Euclidean norms of the columns of
 *                        the matrix `A*diag(D)`.
 *                        On exit, `SVA` contains the Euclidean norms of the columns of
 *                        the matrix `A_onexit*diag(D_onexit)`.
 * @param[in]     mv      If `jobv='A'`, then `mv` rows of `V` are post-multiplied by a
 *                        sequence of Jacobi rotations.
 *                        If `jobv='N'`, then `mv` is not referenced.
 * @param[in,out] V       Array of dimension (`ldv`, `n`).
 *                        If `jobv='V'` then `n` rows of `V` are post-multiplied by a
 *                        sequence of Jacobi rotations.
 *                        If `jobv='A'` then `mv` rows of `V` are post-multiplied by a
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
 * ZGSVJ0 is used just to enable ZGESVJ to call a simplified version of
 * itself to work on a submatrix of the original matrix.
 * @endrst
 */
void zgsvj0(const char* jobv, const INT m, const INT n,
            c128* restrict A, const INT lda,
            c128* restrict D, f64* restrict SVA,
            const INT mv, c128* restrict V, const INT ldv,
            const f64 eps, const f64 sfmin, const f64 tol,
            const INT nsweep, c128* restrict work, const INT lwork,
            INT* info)
{
    INT applv, rsvec, mvl;
    INT i, ibr, igl, ir1, p, q, kbl, nbl;
    INT blskip, rowskip, lkahead, swband;
    INT notrot, pskipped, iswrot, ijblsk, emptsw;
    INT ierr;
    c128 aapq, ompq;
    f64 aapp, aapp0, aapq1, aaqq, apoaq, aqoap;
    f64 big, bigtheta, cs, sn, t, temp1, theta, thsign;
    f64 mxaapq, mxsinj, rootbig, rooteps, rootsfmin, roottol, small;

    /* Test the input parameters */
    applv = (jobv[0] == 'A' || jobv[0] == 'a');
    rsvec = (jobv[0] == 'V' || jobv[0] == 'v');

    if (!rsvec && !applv && !(jobv[0] == 'N' || jobv[0] == 'n')) {
        *info = -1;
    } else if (m < 0) {
        *info = -2;
    } else if (n < 0 || n > m) {
        *info = -3;
    } else if (lda < m) {
        *info = -5;
    } else if ((rsvec || applv) && mv < 0) {
        *info = -8;
    } else if ((rsvec && ldv < n) || (applv && ldv < mv)) {
        *info = -10;
    } else if (tol <= eps) {
        *info = -13;
    } else if (nsweep < 0) {
        *info = -14;
    } else if (lwork < m) {
        *info = -16;
    } else {
        *info = 0;
    }

    if (*info != 0) {
        xerbla("ZGSVJ0", -(*info));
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

    /* Row-cyclic Jacobi SVD algorithm with column pivoting */
    emptsw = (n / 2) * (n - 1 + n % 2);

    /* Row-cyclic pivot strategy with de Rijk's pivoting */
    kbl = (8 < n) ? 8 : n;
    nbl = n / kbl;
    if (nbl * kbl != n) nbl = nbl + 1;
    blskip = kbl * kbl;
    rowskip = (5 < kbl) ? 5 : kbl;
    lkahead = 1;
    swband = 0;

    /* .. go go go ... */
    for (i = 0; i < nsweep; i++) {
        mxaapq = ZERO;
        mxsinj = ZERO;
        iswrot = 0;
        notrot = 0;
        pskipped = 0;

        /* Each sweep is unrolled using KBL-by-KBL tiles over the pivot pairs
         * 1 <= p < q <= N. This is the first step toward a blocked implementation
         * of the rotations. New implementation, based on block transformations,
         * is under development. */
        for (ibr = 0; ibr < nbl; ibr++) {

            igl = ibr * kbl;

            for (ir1 = 0; ir1 <= (lkahead < nbl - ibr - 1 ? lkahead : nbl - ibr - 1); ir1++) {
                igl = igl + ir1 * kbl;

                for (p = igl; p < ((igl + kbl < n - 1) ? (igl + kbl) : (n - 1)); p++) {
                    /* de Rijk's pivoting */
                    q = cblas_idamax(n - p, &SVA[p], 1) + p;
                    if (p != q) {
                        cblas_zswap(m, &A[p * lda], 1, &A[q * lda], 1);
                        if (rsvec) {
                            cblas_zswap(mvl, &V[p * ldv], 1, &V[q * ldv], 1);
                        }
                        temp1 = SVA[p];
                        SVA[p] = SVA[q];
                        SVA[q] = temp1;
                        c128 dtmp = D[p];
                        D[p] = D[q];
                        D[q] = dtmp;
                    }

                    if (ir1 == 0) {
                        if (SVA[p] < rootbig && SVA[p] > rootsfmin) {
                            SVA[p] = cblas_dznrm2(m, &A[p * lda], 1);
                        } else {
                            temp1 = ZERO;
                            aapp = ONE;
                            zlassq(m, &A[p * lda], 1, &temp1, &aapp);
                            SVA[p] = temp1 * sqrt(aapp);
                        }
                        aapp = SVA[p];
                    } else {
                        aapp = SVA[p];
                    }

                    if (aapp > ZERO) {
                        pskipped = 0;

                        for (q = p + 1; q < ((igl + kbl < n) ? igl + kbl : n); q++) {
                            aaqq = SVA[q];

                            if (aaqq > ZERO) {
                                aapp0 = aapp;
                                INT rotok;

                                if (aaqq >= ONE) {
                                    rotok = (small * aapp) <= aaqq;
                                    if (aapp < (big / aaqq)) {
                                        cblas_zdotc_sub(m, &A[p * lda], 1, &A[q * lda], 1, &aapq);
                                        aapq = (aapq / aaqq) / aapp;
                                    } else {
                                        cblas_zcopy(m, &A[p * lda], 1, work, 1);
                                        zlascl("G", 0, 0, aapp, ONE, m, 1, work, lda, &ierr);
                                        cblas_zdotc_sub(m, work, 1, &A[q * lda], 1, &aapq);
                                        aapq = aapq / aaqq;
                                    }
                                } else {
                                    rotok = aapp <= (aaqq / small);
                                    if (aapp > (small / aaqq)) {
                                        cblas_zdotc_sub(m, &A[p * lda], 1, &A[q * lda], 1, &aapq);
                                        aapq = (aapq / aapp) / aaqq;
                                    } else {
                                        cblas_zcopy(m, &A[q * lda], 1, work, 1);
                                        zlascl("G", 0, 0, aaqq, ONE, m, 1, work, lda, &ierr);
                                        cblas_zdotc_sub(m, &A[p * lda], 1, work, 1, &aapq);
                                        aapq = aapq / aapp;
                                    }
                                }

                                aapq1 = -cabs(aapq);
                                mxaapq = (mxaapq > -aapq1) ? mxaapq : -aapq1;

                                /* TO rotate or NOT to rotate, THAT is the question ... */
                                if (fabs(aapq1) > tol) {
                                    ompq = aapq / cabs(aapq);

                                    if (ir1 == 0) {
                                        notrot = 0;
                                        pskipped = 0;
                                        iswrot = iswrot + 1;
                                    }

                                    if (rotok) {
                                        aqoap = aaqq / aapp;
                                        apoaq = aapp / aaqq;
                                        theta = -HALF * fabs(aqoap - apoaq) / aapq1;

                                        if (fabs(theta) > bigtheta) {
                                            t = HALF / theta;
                                            cs = ONE;

                                            zrot(m, &A[p * lda], 1, &A[q * lda], 1,
                                                 cs, conj(ompq) * t);
                                            if (rsvec) {
                                                zrot(mvl, &V[p * ldv], 1, &V[q * ldv], 1,
                                                     cs, conj(ompq) * t);
                                            }

                                            SVA[q] = aaqq * sqrt((ZERO > ONE + t * apoaq * aapq1)
                                                ? ZERO : ONE + t * apoaq * aapq1);
                                            aapp = aapp * sqrt((ZERO > ONE - t * aqoap * aapq1)
                                                ? ZERO : ONE - t * aqoap * aapq1);
                                            mxsinj = (mxsinj > fabs(t)) ? mxsinj : fabs(t);
                                        } else {
                                            /* choose correct signum for THETA and rotate */
                                            thsign = -copysign(ONE, aapq1);
                                            t = ONE / (theta + thsign * sqrt(ONE + theta * theta));
                                            cs = sqrt(ONE / (ONE + t * t));
                                            sn = t * cs;

                                            mxsinj = (mxsinj > fabs(sn)) ? mxsinj : fabs(sn);
                                            SVA[q] = aaqq * sqrt((ZERO > ONE + t * apoaq * aapq1)
                                                ? ZERO : ONE + t * apoaq * aapq1);
                                            aapp = aapp * sqrt((ZERO > ONE - t * aqoap * aapq1)
                                                ? ZERO : ONE - t * aqoap * aapq1);

                                            zrot(m, &A[p * lda], 1, &A[q * lda], 1,
                                                 cs, conj(ompq) * sn);
                                            if (rsvec) {
                                                zrot(mvl, &V[p * ldv], 1, &V[q * ldv], 1,
                                                     cs, conj(ompq) * sn);
                                            }
                                        }
                                        D[p] = -D[q] * ompq;

                                    } else {
                                        /* .. have to use modified Gram-Schmidt like transformation */
                                        cblas_zcopy(m, &A[p * lda], 1, work, 1);
                                        zlascl("G", 0, 0, aapp, ONE, m, 1, work, lda, &ierr);
                                        zlascl("G", 0, 0, aaqq, ONE, m, 1, &A[q * lda], lda, &ierr);
                                        c128 neg_aapq = -aapq;
                                        cblas_zaxpy(m, &neg_aapq, work, 1, &A[q * lda], 1);
                                        zlascl("G", 0, 0, ONE, aaqq, m, 1, &A[q * lda], lda, &ierr);
                                        SVA[q] = aaqq * sqrt((ZERO > ONE - aapq1 * aapq1)
                                            ? ZERO : ONE - aapq1 * aapq1);
                                        mxsinj = (mxsinj > sfmin) ? mxsinj : sfmin;
                                    }

                                    /* In the case of cancellation in updating SVA(q), SVA(p)
                                     * recompute SVA(q), SVA(p). */
                                    if ((SVA[q] / aaqq) * (SVA[q] / aaqq) <= rooteps) {
                                        if (aaqq < rootbig && aaqq > rootsfmin) {
                                            SVA[q] = cblas_dznrm2(m, &A[q * lda], 1);
                                        } else {
                                            t = ZERO;
                                            aaqq = ONE;
                                            zlassq(m, &A[q * lda], 1, &t, &aaqq);
                                            SVA[q] = t * sqrt(aaqq);
                                        }
                                    }
                                    if ((aapp / aapp0) <= rooteps) {
                                        if (aapp < rootbig && aapp > rootsfmin) {
                                            aapp = cblas_dznrm2(m, &A[p * lda], 1);
                                        } else {
                                            t = ZERO;
                                            aapp = ONE;
                                            zlassq(m, &A[p * lda], 1, &t, &aapp);
                                            aapp = t * sqrt(aapp);
                                        }
                                        SVA[p] = aapp;
                                    }
                                } else {
                                    /* A(:,p) and A(:,q) already numerically orthogonal */
                                    if (ir1 == 0) notrot++;
                                    pskipped++;
                                }
                            } else {
                                /* A(:,q) is zero column */
                                if (ir1 == 0) notrot++;
                                pskipped++;
                            }

                            if (i < swband && pskipped > rowskip) {
                                if (ir1 == 0) aapp = -aapp;
                                notrot = 0;
                                goto L2103;
                            }
                        } /* END q-LOOP */
L2103:
                        SVA[p] = aapp;
                    } else {
                        SVA[p] = aapp;
                        if (ir1 == 0 && aapp == ZERO) {
                            notrot += ((igl + kbl < n) ? (igl + kbl) : n) - 1 - p;
                        }
                    }
                } /* end of the p-loop */
            } /* end of ir1-loop */

            /* ... go to the off diagonal blocks */
            igl = ibr * kbl;
            for (INT jbc = ibr + 1; jbc < nbl; jbc++) {
                INT jgl = jbc * kbl;
                ijblsk = 0;

                for (p = igl; p < ((igl + kbl < n) ? igl + kbl : n); p++) {
                    aapp = SVA[p];

                    if (aapp > ZERO) {
                        pskipped = 0;

                        for (q = jgl; q < ((jgl + kbl < n) ? jgl + kbl : n); q++) {
                            aaqq = SVA[q];

                            if (aaqq > ZERO) {
                                aapp0 = aapp;
                                INT rotok;

                                /* Safe Gram matrix computation */
                                if (aaqq >= ONE) {
                                    if (aapp >= aaqq) {
                                        rotok = (small * aapp) <= aaqq;
                                    } else {
                                        rotok = (small * aaqq) <= aapp;
                                    }
                                    if (aapp < (big / aaqq)) {
                                        cblas_zdotc_sub(m, &A[p * lda], 1, &A[q * lda], 1, &aapq);
                                        aapq = (aapq / aaqq) / aapp;
                                    } else {
                                        cblas_zcopy(m, &A[p * lda], 1, work, 1);
                                        zlascl("G", 0, 0, aapp, ONE, m, 1, work, lda, &ierr);
                                        cblas_zdotc_sub(m, work, 1, &A[q * lda], 1, &aapq);
                                        aapq = aapq / aaqq;
                                    }
                                } else {
                                    if (aapp >= aaqq) {
                                        rotok = aapp <= (aaqq / small);
                                    } else {
                                        rotok = aaqq <= (aapp / small);
                                    }
                                    if (aapp > (small / aaqq)) {
                                        cblas_zdotc_sub(m, &A[p * lda], 1, &A[q * lda], 1, &aapq);
                                        f64 mx = (aaqq > aapp) ? aaqq : aapp;
                                        f64 mn = (aaqq < aapp) ? aaqq : aapp;
                                        aapq = (aapq / mx) / mn;
                                    } else {
                                        cblas_zcopy(m, &A[q * lda], 1, work, 1);
                                        zlascl("G", 0, 0, aaqq, ONE, m, 1, work, lda, &ierr);
                                        cblas_zdotc_sub(m, &A[p * lda], 1, work, 1, &aapq);
                                        aapq = aapq / aapp;
                                    }
                                }

                                aapq1 = -cabs(aapq);
                                mxaapq = (mxaapq > -aapq1) ? mxaapq : -aapq1;

                                if (fabs(aapq1) > tol) {
                                    ompq = aapq / cabs(aapq);
                                    notrot = 0;
                                    pskipped = 0;
                                    iswrot++;

                                    if (rotok) {
                                        aqoap = aaqq / aapp;
                                        apoaq = aapp / aaqq;
                                        theta = -HALF * fabs(aqoap - apoaq) / aapq1;
                                        if (aaqq > aapp0) theta = -theta;

                                        if (fabs(theta) > bigtheta) {
                                            t = HALF / theta;
                                            cs = ONE;
                                            zrot(m, &A[p * lda], 1, &A[q * lda], 1,
                                                 cs, conj(ompq) * t);
                                            if (rsvec) {
                                                zrot(mvl, &V[p * ldv], 1, &V[q * ldv], 1,
                                                     cs, conj(ompq) * t);
                                            }
                                            SVA[q] = aaqq * sqrt((ZERO > ONE + t * apoaq * aapq1)
                                                ? ZERO : ONE + t * apoaq * aapq1);
                                            aapp = aapp * sqrt((ZERO > ONE - t * aqoap * aapq1)
                                                ? ZERO : ONE - t * aqoap * aapq1);
                                            mxsinj = (mxsinj > fabs(t)) ? mxsinj : fabs(t);
                                        } else {
                                            thsign = -copysign(ONE, aapq1);
                                            if (aaqq > aapp0) thsign = -thsign;
                                            t = ONE / (theta + thsign * sqrt(ONE + theta * theta));
                                            cs = sqrt(ONE / (ONE + t * t));
                                            sn = t * cs;
                                            mxsinj = (mxsinj > fabs(sn)) ? mxsinj : fabs(sn);
                                            SVA[q] = aaqq * sqrt((ZERO > ONE + t * apoaq * aapq1)
                                                ? ZERO : ONE + t * apoaq * aapq1);
                                            aapp = aapp * sqrt((ZERO > ONE - t * aqoap * aapq1)
                                                ? ZERO : ONE - t * aqoap * aapq1);

                                            zrot(m, &A[p * lda], 1, &A[q * lda], 1,
                                                 cs, conj(ompq) * sn);
                                            if (rsvec) {
                                                zrot(mvl, &V[p * ldv], 1, &V[q * ldv], 1,
                                                     cs, conj(ompq) * sn);
                                            }
                                        }
                                        D[p] = -D[q] * ompq;

                                    } else {
                                        /* .. have to use modified Gram-Schmidt like transformation */
                                        if (aapp > aaqq) {
                                            cblas_zcopy(m, &A[p * lda], 1, work, 1);
                                            zlascl("G", 0, 0, aapp, ONE, m, 1, work, lda, &ierr);
                                            zlascl("G", 0, 0, aaqq, ONE, m, 1, &A[q * lda], lda, &ierr);
                                            c128 neg_aapq = -aapq;
                                            cblas_zaxpy(m, &neg_aapq, work, 1, &A[q * lda], 1);
                                            zlascl("G", 0, 0, ONE, aaqq, m, 1, &A[q * lda], lda, &ierr);
                                            SVA[q] = aaqq * sqrt((ZERO > ONE - aapq1 * aapq1)
                                                ? ZERO : ONE - aapq1 * aapq1);
                                            mxsinj = (mxsinj > sfmin) ? mxsinj : sfmin;
                                        } else {
                                            cblas_zcopy(m, &A[q * lda], 1, work, 1);
                                            zlascl("G", 0, 0, aaqq, ONE, m, 1, work, lda, &ierr);
                                            zlascl("G", 0, 0, aapp, ONE, m, 1, &A[p * lda], lda, &ierr);
                                            c128 neg_conjg_aapq = -conj(aapq);
                                            cblas_zaxpy(m, &neg_conjg_aapq, work, 1, &A[p * lda], 1);
                                            zlascl("G", 0, 0, ONE, aapp, m, 1, &A[p * lda], lda, &ierr);
                                            SVA[p] = aapp * sqrt((ZERO > ONE - aapq1 * aapq1)
                                                ? ZERO : ONE - aapq1 * aapq1);
                                            mxsinj = (mxsinj > sfmin) ? mxsinj : sfmin;
                                        }
                                    }

                                    /* In the case of cancellation in updating SVA(q), SVA(p)
                                     * .. recompute SVA(q), SVA(p) */
                                    if ((SVA[q] / aaqq) * (SVA[q] / aaqq) <= rooteps) {
                                        if (aaqq < rootbig && aaqq > rootsfmin) {
                                            SVA[q] = cblas_dznrm2(m, &A[q * lda], 1);
                                        } else {
                                            t = ZERO;
                                            aaqq = ONE;
                                            zlassq(m, &A[q * lda], 1, &t, &aaqq);
                                            SVA[q] = t * sqrt(aaqq);
                                        }
                                    }
                                    if ((aapp / aapp0) * (aapp / aapp0) <= rooteps) {
                                        if (aapp < rootbig && aapp > rootsfmin) {
                                            aapp = cblas_dznrm2(m, &A[p * lda], 1);
                                        } else {
                                            t = ZERO;
                                            aapp = ONE;
                                            zlassq(m, &A[p * lda], 1, &t, &aapp);
                                            aapp = t * sqrt(aapp);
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
            SVA[n - 1] = cblas_dznrm2(m, &A[(n - 1) * lda], 1);
        } else {
            t = ZERO;
            aapp = ONE;
            zlassq(m, &A[(n - 1) * lda], 1, &t, &aapp);
            SVA[n - 1] = t * sqrt(aapp);
        }

        /* Additional steering devices */
        if (i + 1 < swband && (mxaapq <= roottol || iswrot <= n)) {
            swband = i + 1;
        }

        if (i > swband && mxaapq < sqrt((f64)n) * tol && (f64)n * mxaapq * mxsinj < tol) {
            goto L1994;
        }

        if (notrot >= emptsw) goto L1994;
    } /* end i=0:NSWEEP-1 loop */

    /* Reaching this point means that the procedure has not converged. */
    *info = nsweep - 1;
    goto L1995;

L1994:
    /* Reaching this point means numerical convergence after the i-th
     * sweep. */
    *info = 0;

L1995:
    /* Sort the vector SVA() of column norms. */
    for (p = 0; p < n - 1; p++) {
        q = cblas_idamax(n - p, &SVA[p], 1) + p;
        if (p != q) {
            temp1 = SVA[p];
            SVA[p] = SVA[q];
            SVA[q] = temp1;
            c128 dtmp = D[p];
            D[p] = D[q];
            D[q] = dtmp;
            cblas_zswap(m, &A[p * lda], 1, &A[q * lda], 1);
            if (rsvec) {
                cblas_zswap(mvl, &V[p * ldv], 1, &V[q * ldv], 1);
            }
        }
    }
}
