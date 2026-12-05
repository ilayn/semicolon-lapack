/**
 * @file slaqr5.c
 * @brief SLAQR5 performs a single small-bulge multi-shift QR sweep.
 */

#include "semicolon_lapack_single.h"
#include "semicolon_cblas.h"
#include <math.h>

/**
 * SLAQR5, called by SLAQR0, performs a
 * single small-bulge multi-shift QR sweep.
 *
 * @param[in]     wantt   `wantt` is nonzero if the quasi-triangular Schur factor
 *                        is being computed.  `wantt` is set to zero otherwise.
 * @param[in]     wantz   `wantz` is nonzero if the orthogonal Schur factor is being
 *                        computed.  `wantz` is set to zero otherwise.
 * @param[in]     kacc22  With value 0, 1, or 2.
 *                        Specifies the computation mode of far-from-diagonal
 *                        orthogonal updates.
 *                        - `kacc22=0`: SLAQR5 does not accumulate reflections and does not
 *                          use matrix-matrix multiply to update far-from-diagonal
 *                          matrix entries.
 *                        - `kacc22=1`: SLAQR5 accumulates reflections and uses matrix-matrix
 *                          multiply to update the far-from-diagonal matrix entries.
 *                        - `kacc22=2`: Same as `kacc22=1`. This option used to enable exploiting
 *                          the 2-by-2 structure during matrix multiplications, but
 *                          this is no longer supported.
 * @param[in]     n       `n` is the order of the Hessenberg matrix H upon which this
 *                        subroutine operates.
 * @param[in]     ktop
 * @param[in]     kbot    These are the first and last rows and columns of an
 *                        isolated diagonal block upon which the QR sweep is to be
 *                        applied. It is assumed without a check that
 *                        either `ktop=0`  or   `H(ktop,ktop-1) = 0`
 *                        and
 *                        either `kbot=n-1`  or   `H(kbot+1,kbot) = 0`.
 * @param[in]     nshfts  `nshfts` gives the number of simultaneous shifts.  `nshfts`
 *                        must be positive and even.
 * @param[in,out] sr      Array of dimension `(nshfts)`.
 * @param[in,out] si      Array of dimension `(nshfts)`.
 *                        `sr` contains the real parts and `si` contains the imaginary
 *                        parts of the `nshfts` shifts of origin that define the
 *                        multi-shift QR sweep.  On output `sr` and `si` may be
 *                        reordered.
 * @param[in,out] H       Array of dimension `(ldh,n)`.
 *                        On input `H` contains a Hessenberg matrix.  On output a
 *                        multi-shift QR sweep with shifts `sr[j]+i*si[j]` is applied
 *                        to the isolated diagonal block in rows and columns `ktop`
 *                        through `kbot`.
 * @param[in]     ldh     `ldh` is the leading dimension of `H` just as declared in the
 *                        calling procedure.  `ldh>=max(1,n)`.
 * @param[in]     iloz
 * @param[in]     ihiz    Specify the rows of Z to which transformations must be
 *                        applied if `wantz` is nonzero. `0<=iloz<=ihiz<=n-1`
 * @param[in,out] Z       Array of dimension `(ldz,ihiz+1)`.
 *                        If `wantz` is nonzero, then the QR Sweep orthogonal
 *                        similarity transformation is accumulated into
 *                        `Z(iloz:ihiz,iloz:ihiz)` from the right.
 *                        If `wantz=0`, then `Z` is unreferenced.
 * @param[in]     ldz     `ldz` is the leading dimension of `Z` just as declared in
 *                        the calling procedure. `ldz>=n`.
 * @param[out]    V       Array of dimension `(ldv,nshfts/2)`.
 * @param[in]     ldv     `ldv` is the leading dimension of `V` as declared in the
 *                        calling procedure.  `ldv>=3`.
 * @param[out]    U       Array of dimension `(ldu,2*nshfts)`.
 * @param[in]     ldu     `ldu` is the leading dimension of `U` just as declared in the
 *                        calling subroutine.  `ldu>=2*nshfts`.
 * @param[in]     nv      `nv` is the number of rows in `WV` available for workspace.
 *                        `nv>=1`.
 * @param[out]    WV      Array of dimension `(ldwv,2*nshfts)`.
 * @param[in]     ldwv    `ldwv` is the leading dimension of `WV` as declared in the
 *                        calling subroutine.  `ldwv>=nv`.
 * @param[in]     nh      `nh` is the number of columns in array `WH` available for
 *                        workspace. `nh>=1`.
 * @param[out]    WH      Array of dimension `(ldwh,nh)`.
 * @param[in]     ldwh    Leading dimension of `WH` just as declared in the
 *                        calling procedure.  `ldwh>=2*nshfts`.
 *
 * @par References:
 * @rst
 * K. Braman, R. Byers and R. Mathias, The Multi-Shift QR
 * Algorithm Part I: Maintaining Well Focused Shifts, and Level 3
 * Performance, SIAM Journal of Matrix Analysis, volume 23, pages
 * 929--947, 2002.
 *
 * Lars Karlsson, Daniel Kressner, and Bruno Lang, Optimally packed
 * chains of bulges in multishift QR algorithms.
 * ACM Trans. Math. Softw. 40, 2, Article 12 (February 2014).
 * @endrst
 */
SEMICOLON_API void slaqr5(const INT wantt, const INT wantz, const INT kacc22,
                          const INT n, const INT ktop, const INT kbot,
                          const INT nshfts, f32* sr, f32* si,
                          f32* H, const INT ldh,
                          const INT iloz, const INT ihiz,
                          f32* Z, const INT ldz,
                          f32* V, const INT ldv,
                          f32* U, const INT ldu,
                          const INT nv, f32* WV, const INT ldwv,
                          const INT nh, f32* WH, const INT ldwh)
{
    const f32 zero = 0.0f;
    const f32 one = 1.0f;

    f32 alpha, beta, h11, h12, h21, h22, refsum;
    f32 safmin, scl, smlnum, swap, t1, t2, t3, tst1, tst2, ulp;
    INT i, i2, i4, incol, j, jbot, jcol, jlen, jrow, jtop;
    INT k, k1, kdu, kms, krcol, m, m22, mbot, mtop, nbmps, ndcol, ns, nu;
    INT accum, bmp22;

    f32 vt[3];

    /* If there are no shifts, then there is nothing to do */
    if (nshfts < 2)
        return;

    /* If the active block is empty or 1-by-1, then there is nothing to do */
    if (ktop >= kbot)
        return;

    /* Shuffle shifts into pairs of real shifts and pairs of complex
     * conjugate shifts assuming complex conjugate shifts are already
     * adjacent to one another */
    for (i = 0; i < nshfts - 2; i += 2) {
        if (si[i] != -si[i + 1]) {
            swap = sr[i];
            sr[i] = sr[i + 1];
            sr[i + 1] = sr[i + 2];
            sr[i + 2] = swap;

            swap = si[i];
            si[i] = si[i + 1];
            si[i + 1] = si[i + 2];
            si[i + 2] = swap;
        }
    }

    /* NSHFTS is supposed to be even, but if it is odd,
     * then simply reduce it by one.  The shuffle above
     * ensures that the dropped shift is real and that
     * the remaining shifts are paired. */
    ns = nshfts - (nshfts % 2);

    /* Machine constants for deflation */
    safmin = slamch("Safe minimum");
    ulp = slamch("Precision");
    smlnum = safmin * ((f32)n / ulp);

    /* Use accumulated reflections to update far-from-diagonal entries? */
    accum = (kacc22 == 1) || (kacc22 == 2);

    /* Clear trash */
    if (ktop + 2 <= kbot)
        H[(ktop + 2) + ktop * ldh] = zero;

    /* NBMPS = number of 2-shift bulges in the chain */
    nbmps = ns / 2;

    /* KDU = width of slab */
    kdu = 4 * nbmps;

    /* Create and chase chains of NBMPS bulges */
    for (incol = ktop - 2 * nbmps + 1; incol <= kbot - 2; incol += 2 * nbmps) {

        /* JTOP = Index from which updates from the right start */
        if (accum) {
            jtop = ktop > incol ? ktop : incol;
        } else if (wantt) {
            jtop = 0;
        } else {
            jtop = ktop;
        }

        ndcol = incol + kdu;
        if (accum)
            slaset("ALL", kdu, kdu, zero, one, U, ldu);

        /* Near-the-diagonal bulge chase.  The following loop
         * performs the near-the-diagonal part of a small bulge
         * multi-shift QR sweep.  Each 4*NBMPS column diagonal
         * chunk extends from column INCOL to column NDCOL
         * (including both column INCOL and column NDCOL). The
         * following loop chases a 2*NBMPS+1 column long chain of
         * NBMPS bulges 2*NBMPS columns to the right.  (INCOL
         * may be less than KTOP and and NDCOL may be greater than
         * KBOT indicating phantom columns from which to chase
         * bulges before they are actually introduced or to which
         * to chase bulges beyond column KBOT.) */
        for (krcol = incol; krcol <= (incol + 2 * nbmps - 1 < kbot - 2 ?
                                      incol + 2 * nbmps - 1 : kbot - 2); krcol++) {

            /* Bulges number MTOP to MBOT are active double implicit
             * shift bulges.  There may or may not also be small
             * 2-by-2 bulge, if there is room.  The inactive bulges
             * (if any) must wait until the active bulges have moved
             * down the diagonal to make room.  The phantom matrix
             * paradigm described above helps keep track. */
            mtop = 0 > (ktop - krcol) / 2 ? 0 : (ktop - krcol) / 2;
            mbot = nbmps - 1 < (kbot - krcol - 1) / 2 - 1 ? nbmps - 1 : (kbot - krcol - 1) / 2 - 1;
            m22 = mbot + 1;
            bmp22 = (mbot < nbmps - 1) && (krcol + 2 * m22 == kbot - 2);

            /* Special case: 2-by-2 reflection at bottom treated separately */
            if (bmp22) {
                k = krcol + 2 * m22;
                if (k == ktop - 1) {
                    slaqr1(2, &H[(k + 1) + (k + 1) * ldh], ldh,
                           sr[2 * m22], si[2 * m22],
                           sr[2 * m22 + 1], si[2 * m22 + 1],
                           &V[m22 * ldv]);
                    beta = V[m22 * ldv];
                    slarfg(2, &beta, &V[1 + m22 * ldv], 1,
                           &V[m22 * ldv]);
                } else {
                    beta = H[(k + 1) + k * ldh];
                    V[1 + m22 * ldv] = H[(k + 2) + k * ldh];
                    slarfg(2, &beta, &V[1 + m22 * ldv], 1,
                           &V[m22 * ldv]);
                    H[(k + 1) + k * ldh] = beta;
                    H[(k + 2) + k * ldh] = zero;
                }

                /* Perform update from right within computational window */
                t1 = V[m22 * ldv];
                t2 = t1 * V[1 + m22 * ldv];
                for (j = jtop; j <= (kbot < k + 3 ? kbot : k + 3); j++) {
                    refsum = H[j + (k + 1) * ldh] +
                             V[1 + m22 * ldv] * H[j + (k + 2) * ldh];
                    H[j + (k + 1) * ldh] = H[j + (k + 1) * ldh] - refsum * t1;
                    H[j + (k + 2) * ldh] = H[j + (k + 2) * ldh] - refsum * t2;
                }

                /* Perform update from left within computational window */
                if (accum) {
                    jbot = ndcol < kbot ? ndcol : kbot;
                } else if (wantt) {
                    jbot = n - 1;
                } else {
                    jbot = kbot;
                }
                t1 = V[m22 * ldv];
                t2 = t1 * V[1 + m22 * ldv];
                for (j = k + 1; j <= jbot; j++) {
                    refsum = H[(k + 1) + j * ldh] +
                             V[1 + m22 * ldv] * H[(k + 2) + j * ldh];
                    H[(k + 1) + j * ldh] = H[(k + 1) + j * ldh] - refsum * t1;
                    H[(k + 2) + j * ldh] = H[(k + 2) + j * ldh] - refsum * t2;
                }

                /* The following convergence test requires that
                 * the tradition small-compared-to-nearby-diagonals
                 * criterion and the Ahues & Tisseur (LAWN 122, 1997)
                 * criteria both be satisfied.  The latter improves
                 * accuracy in some examples. Falling back on an
                 * alternate convergence criterion when TST1 or TST2
                 * is zero (as done here) is traditional but probably
                 * unnecessary. */
                if (k >= ktop) {
                    if (H[(k + 1) + k * ldh] != zero) {
                        tst1 = fabsf(H[k + k * ldh]) + fabsf(H[(k + 1) + (k + 1) * ldh]);
                        if (tst1 == zero) {
                            if (k >= ktop + 1)
                                tst1 = tst1 + fabsf(H[k + (k - 1) * ldh]);
                            if (k >= ktop + 2)
                                tst1 = tst1 + fabsf(H[k + (k - 2) * ldh]);
                            if (k >= ktop + 3)
                                tst1 = tst1 + fabsf(H[k + (k - 3) * ldh]);
                            if (k <= kbot - 2)
                                tst1 = tst1 + fabsf(H[(k + 2) + (k + 1) * ldh]);
                            if (k <= kbot - 3)
                                tst1 = tst1 + fabsf(H[(k + 3) + (k + 1) * ldh]);
                            if (k <= kbot - 4)
                                tst1 = tst1 + fabsf(H[(k + 4) + (k + 1) * ldh]);
                        }
                        if (fabsf(H[(k + 1) + k * ldh]) <=
                            (smlnum > ulp * tst1 ? smlnum : ulp * tst1)) {
                            h12 = fabsf(H[(k + 1) + k * ldh]) > fabsf(H[k + (k + 1) * ldh]) ?
                                  fabsf(H[(k + 1) + k * ldh]) : fabsf(H[k + (k + 1) * ldh]);
                            h21 = fabsf(H[(k + 1) + k * ldh]) < fabsf(H[k + (k + 1) * ldh]) ?
                                  fabsf(H[(k + 1) + k * ldh]) : fabsf(H[k + (k + 1) * ldh]);
                            h11 = fabsf(H[(k + 1) + (k + 1) * ldh]) >
                                  fabsf(H[k + k * ldh] - H[(k + 1) + (k + 1) * ldh]) ?
                                  fabsf(H[(k + 1) + (k + 1) * ldh]) :
                                  fabsf(H[k + k * ldh] - H[(k + 1) + (k + 1) * ldh]);
                            h22 = fabsf(H[(k + 1) + (k + 1) * ldh]) <
                                  fabsf(H[k + k * ldh] - H[(k + 1) + (k + 1) * ldh]) ?
                                  fabsf(H[(k + 1) + (k + 1) * ldh]) :
                                  fabsf(H[k + k * ldh] - H[(k + 1) + (k + 1) * ldh]);
                            scl = h11 + h12;
                            tst2 = h22 * (h11 / scl);
                            if (tst2 == zero || h21 * (h12 / scl) <=
                                (smlnum > ulp * tst2 ? smlnum : ulp * tst2)) {
                                H[(k + 1) + k * ldh] = zero;
                            }
                        }
                    }
                }

                /* Accumulate orthogonal transformations */
                if (accum) {
                    kms = k - incol;
                    t1 = V[m22 * ldv];
                    t2 = t1 * V[1 + m22 * ldv];
                    for (j = (0 > ktop - incol - 1 ? 0 : ktop - incol - 1); j < kdu; j++) {
                        refsum = U[j + kms * ldu] +
                                 V[1 + m22 * ldv] * U[j + (kms + 1) * ldu];
                        U[j + kms * ldu] = U[j + kms * ldu] - refsum * t1;
                        U[j + (kms + 1) * ldu] = U[j + (kms + 1) * ldu] - refsum * t2;
                    }
                } else if (wantz) {
                    t1 = V[m22 * ldv];
                    t2 = t1 * V[1 + m22 * ldv];
                    for (j = iloz; j <= ihiz; j++) {
                        refsum = Z[j + (k + 1) * ldz] +
                                 V[1 + m22 * ldv] * Z[j + (k + 2) * ldz];
                        Z[j + (k + 1) * ldz] = Z[j + (k + 1) * ldz] - refsum * t1;
                        Z[j + (k + 2) * ldz] = Z[j + (k + 2) * ldz] - refsum * t2;
                    }
                }
            }

            /* Normal case: Chain of 3-by-3 reflections */
            for (m = mbot; m >= mtop; m--) {
                k = krcol + 2 * m;
                if (k == ktop - 1) {
                    slaqr1(3, &H[ktop + ktop * ldh], ldh,
                           sr[2 * m], si[2 * m],
                           sr[2 * m + 1], si[2 * m + 1],
                           &V[m * ldv]);
                    alpha = V[m * ldv];
                    slarfg(3, &alpha, &V[1 + m * ldv], 1,
                           &V[m * ldv]);
                } else {
                    /* Perform delayed transformation of row below
                     * Mth bulge. Exploit fact that first two elements
                     * of row are actually zero. */
                    t1 = V[m * ldv];
                    t2 = t1 * V[1 + m * ldv];
                    t3 = t1 * V[2 + m * ldv];
                    refsum = V[2 + m * ldv] * H[(k + 3) + (k + 2) * ldh];
                    H[(k + 3) + k * ldh] = -refsum * t1;
                    H[(k + 3) + (k + 1) * ldh] = -refsum * t2;
                    H[(k + 3) + (k + 2) * ldh] = H[(k + 3) + (k + 2) * ldh] - refsum * t3;

                    /* Calculate reflection to move Mth bulge one step */
                    beta = H[(k + 1) + k * ldh];
                    V[1 + m * ldv] = H[(k + 2) + k * ldh];
                    V[2 + m * ldv] = H[(k + 3) + k * ldh];
                    slarfg(3, &beta, &V[1 + m * ldv], 1,
                           &V[m * ldv]);

                    /* A Bulge may collapse because of vigilant
                     * deflation or destructive underflow.  In the
                     * underflow case, try the two-small-subdiagonals
                     * trick to try to reinflate the bulge. */
                    if (H[(k + 3) + k * ldh] != zero ||
                        H[(k + 3) + (k + 1) * ldh] != zero ||
                        H[(k + 3) + (k + 2) * ldh] == zero) {
                        /* Typical case: not collapsed (yet) */
                        H[(k + 1) + k * ldh] = beta;
                        H[(k + 2) + k * ldh] = zero;
                        H[(k + 3) + k * ldh] = zero;
                    } else {
                        /* Atypical case: collapsed.  Attempt to
                         * reintroduce ignoring H(k+1,k) and H(k+2,k).
                         * If the fill resulting from the new
                         * reflector is too large, then abandon it.
                         * Otherwise, use the new one. */
                        slaqr1(3, &H[(k + 1) + (k + 1) * ldh], ldh,
                               sr[2 * m], si[2 * m],
                               sr[2 * m + 1], si[2 * m + 1], vt);
                        alpha = vt[0];
                        slarfg(3, &alpha, &vt[1], 1, &vt[0]);
                        t1 = vt[0];
                        t2 = t1 * vt[1];
                        t3 = t1 * vt[2];
                        refsum = H[(k + 1) + k * ldh] + vt[1] * H[(k + 2) + k * ldh];

                        if (fabsf(H[(k + 2) + k * ldh] - refsum * t2) +
                            fabsf(refsum * t3) > ulp * (fabsf(H[k + k * ldh]) +
                            fabsf(H[(k + 1) + (k + 1) * ldh]) +
                            fabsf(H[(k + 2) + (k + 2) * ldh]))) {
                            /* Starting a new bulge here would
                             * create non-negligible fill.  Use
                             * the old one with trepidation. */
                            H[(k + 1) + k * ldh] = beta;
                            H[(k + 2) + k * ldh] = zero;
                            H[(k + 3) + k * ldh] = zero;
                        } else {
                            /* Starting a new bulge here would
                             * create only negligible fill.
                             * Replace the old reflector with
                             * the new one. */
                            H[(k + 1) + k * ldh] = H[(k + 1) + k * ldh] - refsum * t1;
                            H[(k + 2) + k * ldh] = zero;
                            H[(k + 3) + k * ldh] = zero;
                            V[m * ldv] = vt[0];
                            V[1 + m * ldv] = vt[1];
                            V[2 + m * ldv] = vt[2];
                        }
                    }
                }

                /* Apply reflection from the right and
                 * the first column of update from the left.
                 * These updates are required for the vigilant
                 * deflation check. We still delay most of the
                 * updates from the left for efficiency. */
                t1 = V[m * ldv];
                t2 = t1 * V[1 + m * ldv];
                t3 = t1 * V[2 + m * ldv];
                for (j = jtop; j <= (kbot < k + 3 ? kbot : k + 3); j++) {
                    refsum = H[j + (k + 1) * ldh] +
                             V[1 + m * ldv] * H[j + (k + 2) * ldh] +
                             V[2 + m * ldv] * H[j + (k + 3) * ldh];
                    H[j + (k + 1) * ldh] = H[j + (k + 1) * ldh] - refsum * t1;
                    H[j + (k + 2) * ldh] = H[j + (k + 2) * ldh] - refsum * t2;
                    H[j + (k + 3) * ldh] = H[j + (k + 3) * ldh] - refsum * t3;
                }

                /* Perform update from left for subsequent column */
                refsum = H[(k + 1) + (k + 1) * ldh] +
                         V[1 + m * ldv] * H[(k + 2) + (k + 1) * ldh] +
                         V[2 + m * ldv] * H[(k + 3) + (k + 1) * ldh];
                H[(k + 1) + (k + 1) * ldh] = H[(k + 1) + (k + 1) * ldh] - refsum * t1;
                H[(k + 2) + (k + 1) * ldh] = H[(k + 2) + (k + 1) * ldh] - refsum * t2;
                H[(k + 3) + (k + 1) * ldh] = H[(k + 3) + (k + 1) * ldh] - refsum * t3;

                /* The following convergence test requires that
                 * the tradition small-compared-to-nearby-diagonals
                 * criterion and the Ahues & Tisseur (LAWN 122, 1997)
                 * criteria both be satisfied.  The latter improves
                 * accuracy in some examples. Falling back on an
                 * alternate convergence criterion when TST1 or TST2
                 * is zero (as done here) is traditional but probably
                 * unnecessary. */
                if (k < ktop)
                    continue;

                if (H[(k + 1) + k * ldh] != zero) {
                    tst1 = fabsf(H[k + k * ldh]) + fabsf(H[(k + 1) + (k + 1) * ldh]);
                    if (tst1 == zero) {
                        if (k >= ktop + 1)
                            tst1 = tst1 + fabsf(H[k + (k - 1) * ldh]);
                        if (k >= ktop + 2)
                            tst1 = tst1 + fabsf(H[k + (k - 2) * ldh]);
                        if (k >= ktop + 3)
                            tst1 = tst1 + fabsf(H[k + (k - 3) * ldh]);
                        if (k <= kbot - 2)
                            tst1 = tst1 + fabsf(H[(k + 2) + (k + 1) * ldh]);
                        if (k <= kbot - 3)
                            tst1 = tst1 + fabsf(H[(k + 3) + (k + 1) * ldh]);
                        if (k <= kbot - 4)
                            tst1 = tst1 + fabsf(H[(k + 4) + (k + 1) * ldh]);
                    }
                    if (fabsf(H[(k + 1) + k * ldh]) <=
                        (smlnum > ulp * tst1 ? smlnum : ulp * tst1)) {
                        h12 = fabsf(H[(k + 1) + k * ldh]) > fabsf(H[k + (k + 1) * ldh]) ?
                              fabsf(H[(k + 1) + k * ldh]) : fabsf(H[k + (k + 1) * ldh]);
                        h21 = fabsf(H[(k + 1) + k * ldh]) < fabsf(H[k + (k + 1) * ldh]) ?
                              fabsf(H[(k + 1) + k * ldh]) : fabsf(H[k + (k + 1) * ldh]);
                        h11 = fabsf(H[(k + 1) + (k + 1) * ldh]) >
                              fabsf(H[k + k * ldh] - H[(k + 1) + (k + 1) * ldh]) ?
                              fabsf(H[(k + 1) + (k + 1) * ldh]) :
                              fabsf(H[k + k * ldh] - H[(k + 1) + (k + 1) * ldh]);
                        h22 = fabsf(H[(k + 1) + (k + 1) * ldh]) <
                              fabsf(H[k + k * ldh] - H[(k + 1) + (k + 1) * ldh]) ?
                              fabsf(H[(k + 1) + (k + 1) * ldh]) :
                              fabsf(H[k + k * ldh] - H[(k + 1) + (k + 1) * ldh]);
                        scl = h11 + h12;
                        tst2 = h22 * (h11 / scl);
                        if (tst2 == zero || h21 * (h12 / scl) <=
                            (smlnum > ulp * tst2 ? smlnum : ulp * tst2)) {
                            H[(k + 1) + k * ldh] = zero;
                        }
                    }
                }
            }

            /* Multiply H by reflections from the left */
            if (accum) {
                jbot = ndcol < kbot ? ndcol : kbot;
            } else if (wantt) {
                jbot = n - 1;
            } else {
                jbot = kbot;
            }

            for (m = mbot; m >= mtop; m--) {
                k = krcol + 2 * m;
                t1 = V[m * ldv];
                t2 = t1 * V[1 + m * ldv];
                t3 = t1 * V[2 + m * ldv];
                for (j = (ktop > krcol + 2 * m + 2 ? ktop : krcol + 2 * m + 2); j <= jbot; j++) {
                    refsum = H[(k + 1) + j * ldh] +
                             V[1 + m * ldv] * H[(k + 2) + j * ldh] +
                             V[2 + m * ldv] * H[(k + 3) + j * ldh];
                    H[(k + 1) + j * ldh] = H[(k + 1) + j * ldh] - refsum * t1;
                    H[(k + 2) + j * ldh] = H[(k + 2) + j * ldh] - refsum * t2;
                    H[(k + 3) + j * ldh] = H[(k + 3) + j * ldh] - refsum * t3;
                }
            }

            /* Accumulate orthogonal transformations */
            if (accum) {
                /* Accumulate U. (If needed, update Z later
                 * with an efficient matrix-matrix
                 * multiply.) */
                for (m = mbot; m >= mtop; m--) {
                    k = krcol + 2 * m;
                    kms = k - incol;
                    i2 = 0 > ktop - incol - 1 ? 0 : ktop - incol - 1;
                    i2 = i2 > kms - (krcol - incol) ? i2 : kms - (krcol - incol);
                    i4 = kdu - 1 < krcol + 2 * mbot - incol + 4 ?
                         kdu - 1 : krcol + 2 * mbot - incol + 4;
                    t1 = V[m * ldv];
                    t2 = t1 * V[1 + m * ldv];
                    t3 = t1 * V[2 + m * ldv];
                    for (j = i2; j <= i4; j++) {
                        refsum = U[j + kms * ldu] +
                                 V[1 + m * ldv] * U[j + (kms + 1) * ldu] +
                                 V[2 + m * ldv] * U[j + (kms + 2) * ldu];
                        U[j + kms * ldu] = U[j + kms * ldu] - refsum * t1;
                        U[j + (kms + 1) * ldu] = U[j + (kms + 1) * ldu] - refsum * t2;
                        U[j + (kms + 2) * ldu] = U[j + (kms + 2) * ldu] - refsum * t3;
                    }
                }
            } else if (wantz) {
                /* U is not accumulated, so update Z
                 * now by multiplying by reflections
                 * from the right. */
                for (m = mbot; m >= mtop; m--) {
                    k = krcol + 2 * m;
                    t1 = V[m * ldv];
                    t2 = t1 * V[1 + m * ldv];
                    t3 = t1 * V[2 + m * ldv];
                    for (j = iloz; j <= ihiz; j++) {
                        refsum = Z[j + (k + 1) * ldz] +
                                 V[1 + m * ldv] * Z[j + (k + 2) * ldz] +
                                 V[2 + m * ldv] * Z[j + (k + 3) * ldz];
                        Z[j + (k + 1) * ldz] = Z[j + (k + 1) * ldz] - refsum * t1;
                        Z[j + (k + 2) * ldz] = Z[j + (k + 2) * ldz] - refsum * t2;
                        Z[j + (k + 3) * ldz] = Z[j + (k + 3) * ldz] - refsum * t3;
                    }
                }
            }
        }

        /* Use U (if accumulated) to update far-from-diagonal
         * entries in H.  If required, use U to update Z as
         * well. */
        if (accum) {
            if (wantt) {
                jtop = 0;
                jbot = n - 1;
            } else {
                jtop = ktop;
                jbot = kbot;
            }
            k1 = 0 > ktop - incol - 1 ? 0 : ktop - incol - 1;
            nu = (kdu - (0 > ndcol - kbot ? 0 : ndcol - kbot)) - k1;

            /* Horizontal Multiply */
            for (jcol = (ndcol < kbot ? ndcol : kbot) + 1; jcol <= jbot; jcol += nh) {
                jlen = nh < jbot - jcol + 1 ? nh : jbot - jcol + 1;
                cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                           nu, jlen, nu, one, &U[k1 + k1 * ldu], ldu,
                           &H[(incol + k1 + 1) + jcol * ldh], ldh, zero, WH, ldwh);
                slacpy("ALL", nu, jlen, WH, ldwh, &H[(incol + k1 + 1) + jcol * ldh], ldh);
            }

            /* Vertical multiply */
            for (jrow = jtop; jrow <= (ktop > incol ? ktop : incol) - 1; jrow += nv) {
                jlen = nv < (ktop > incol ? ktop : incol) - jrow ?
                       nv : (ktop > incol ? ktop : incol) - jrow;
                cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                           jlen, nu, nu, one, &H[jrow + (incol + k1 + 1) * ldh], ldh,
                           &U[k1 + k1 * ldu], ldu, zero, WV, ldwv);
                slacpy("ALL", jlen, nu, WV, ldwv, &H[jrow + (incol + k1 + 1) * ldh], ldh);
            }

            /* Z multiply (also vertical) */
            if (wantz) {
                for (jrow = iloz; jrow <= ihiz; jrow += nv) {
                    jlen = nv < ihiz - jrow + 1 ? nv : ihiz - jrow + 1;
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                               jlen, nu, nu, one, &Z[jrow + (incol + k1 + 1) * ldz], ldz,
                               &U[k1 + k1 * ldu], ldu, zero, WV, ldwv);
                    slacpy("ALL", jlen, nu, WV, ldwv, &Z[jrow + (incol + k1 + 1) * ldz], ldz);
                }
            }
        }
    }
}
