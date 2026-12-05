/**
 * @file slaqr4.c
 * @brief SLAQR4 computes eigenvalues of a Hessenberg matrix using small-bulge
 *        multi-shift QR with aggressive early deflation.
 */

#include "semicolon_lapack_single.h"
#include "lapack_tuning.h"
#include <math.h>

/**
 * SLAQR4 implements one level of recursion for SLAQR0.
 * It is a complete implementation of the small bulge multi-shift
 * QR algorithm.  It may be called by SLAQR0 and, for large enough
 * deflation window size, it may be called by SLAQR3.  This
 * subroutine is identical to SLAQR0 except that it calls SLAQR2
 * instead of SLAQR3.
 *
 * SLAQR4 computes the eigenvalues of a Hessenberg matrix H
 * and, optionally, the matrices T and Z from the Schur decomposition
 * `H = Z T Z**T`, where T is an upper quasi-triangular matrix (the
 * Schur form), and Z is the orthogonal matrix of Schur vectors.
 *
 * Optionally Z may be postmultiplied into an input orthogonal
 * matrix Q so that this routine can give the Schur factorization
 * of a matrix A which has been reduced to the Hessenberg form H
 * by the orthogonal matrix Q:  `A = Q*H*Q**T = (QZ)*T*(QZ)**T`.
 *
 * @param[in]     wantt
 *                       - `wantt!=0`: the full Schur form T is required;
 *                       - `wantt=0`: only eigenvalues are required.
 * @param[in]     wantz
 *                       - `wantz!=0`: the matrix of Schur vectors Z is required;
 *                       - `wantz=0`: Schur vectors are not required.
 * @param[in]     n      The order of the matrix H.  `n>=0`.
 * @param[in]     ilo
 * @param[in]     ihi    It is assumed that H is already upper triangular in rows
 *                       and columns `0:ilo-1` and `ihi+1:n-1` and, if `ilo>0`,
 *                       `H(ilo,ilo-1)` is zero. `ilo` and `ihi` are normally set by a
 *                       previous call to SGEBAL, and then passed to SGEHRD when the
 *                       matrix output by SGEBAL is reduced to Hessenberg form.
 *                       Otherwise, `ilo` and `ihi` should be set to 0 and `n-1`,
 *                       respectively.  If `n>0`, then `0<=ilo<=ihi<=n-1`.
 *                       If `n=0`, then `ilo=0` and `ihi=-1`.
 * @param[in,out] H      Array of dimension `(ldh,n)`.
 *                       On entry, the upper Hessenberg matrix H.
 *                       On exit, if `info=0` and `wantt` is nonzero, then `H` contains
 *                       the upper quasi-triangular matrix T from the Schur
 *                       decomposition (the Schur form); 2-by-2 diagonal blocks
 *                       (corresponding to complex conjugate pairs of eigenvalues)
 *                       are returned in standard form, with `H(i,i) = H(i+1,i+1)`
 *                       and `H(i+1,i)*H(i,i+1) < 0`. If `info=0` and `wantt=0`,
 *                       then the contents of `H` are unspecified on exit.
 *                       (The output value of `H` when `info>0` is given under the
 *                       description of `info` below.)
 *                       This subroutine may explicitly set `H(i,j) = 0` for `i>j` and
 *                       `j = 0, 1, ... ilo-1` or `j = ihi+1, ihi+2, ... n-1`.
 * @param[in]     ldh    The leading dimension of the array `H`. `ldh>=max(1,n)`.
 * @param[out]    wr     Array of dimension `(ihi+1)`.
 * @param[out]    wi     Array of dimension `(ihi+1)`.
 *                       The real and imaginary parts, respectively, of the computed
 *                       eigenvalues of `H(ilo:ihi,ilo:ihi)` are stored in `wr[ilo:ihi]`
 *                       and `wi[ilo:ihi]`. If two eigenvalues are computed as a
 *                       complex conjugate pair, they are stored in consecutive
 *                       elements of `wr` and `wi`, say the i-th and (i+1)th, with
 *                       `wi[i]>0` and `wi[i+1]<0`. If `wantt` is nonzero, then
 *                       the eigenvalues are stored in the same order as on the
 *                       diagonal of the Schur form returned in `H`, with
 *                       `wr[i] = H(i,i)` and, if `H(i:i+1,i:i+1)` is a 2-by-2 diagonal
 *                       block, `wi[i] = sqrt(-H(i+1,i)*H(i,i+1))` and
 *                       `wi[i+1] = -wi[i]`.
 * @param[in]     iloz
 * @param[in]     ihiz   Specify the rows of Z to which transformations must be
 *                       applied if `wantz` is nonzero.
 *                       `0<=iloz<=ilo`; `ihi<=ihiz<=n-1`.
 * @param[in,out] Z      Array of dimension `(ldz,ihi+1)`.
 *                       If `wantz=0`, then `Z` is not referenced.
 *                       If `wantz` is nonzero, then `Z(iloz:ihiz,ilo:ihi)` is
 *                       replaced by `Z(iloz:ihiz,ilo:ihi)*U` where U is the
 *                       orthogonal Schur factor of `H(ilo:ihi,ilo:ihi)`.
 *                       (The output value of `Z` when `info>0` is given under
 *                       the description of `info` below.)
 * @param[in]     ldz    The leading dimension of the array `Z`.  If `wantz` is nonzero
 *                       then `ldz>=max(1,ihiz+1)`.  Otherwise, `ldz>=1`.
 * @param[out]    work   Array of dimension `(lwork)`.
 *                       On exit, if `lwork=-1`, `work[0]` returns an estimate of
 *                       the optimal value for `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.  `lwork>=max(1,n)`
 *                       is sufficient, but `lwork` typically as large as `6*n` may
 *                       be required for optimal performance.  A workspace query
 *                       to determine the optimal workspace size is recommended.
 *                       If `lwork=-1`, then SLAQR4 does a workspace query.
 *                       In this case, SLAQR4 checks the input parameters and
 *                       estimates the optimal workspace size for the given
 *                       values of `n`, `ilo` and `ihi`.  The estimate is returned
 *                       in `work[0]`.  No error message related to `lwork` is
 *                       issued by XERBLA.  Neither `H` nor `Z` are accessed.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info>0`: if `info=i`, SLAQR4 failed to compute all of
 *                         the eigenvalues.  Elements `0:ilo-1` and `i:n-1` of `wr`
 *                         and `wi` contain those eigenvalues which have been
 *                         successfully computed.  (Failures are rare.)
 *                         If `info>0` and `wantt=0`, then on exit,
 *                         the remaining unconverged eigenvalues are the eigenvalues
 *                         of the upper Hessenberg matrix rows and
 *                         columns `ilo` through `info-1` of the final, output
 *                         value of `H`.
 *                         If `info>0` and `wantt` is nonzero, then on exit
 *                         `(*)  (initial value of H)*U  = U*(final value of H)`
 *                         where U is an orthogonal matrix.  The final
 *                         value of `H` is upper Hessenberg and quasi-triangular
 *                         in rows and columns `info` through `ihi`.
 *                         If `info>0` and `wantz` is nonzero, then on exit
 *                         `(final value of Z(iloz:ihiz,ilo:ihi)) = (initial value of Z(iloz:ihiz,ilo:ihi))*U`
 *                         where U is the orthogonal matrix in (*) (regardless
 *                         of the value of `wantt`.)
 *                         If `info>0` and `wantz=0`, then `Z` is not
 *                         accessed.
 *
 * @par References:
 * @rst
 * K. Braman, R. Byers and R. Mathias, The Multi-Shift QR
 * Algorithm Part I: Maintaining Well Focused Shifts, and Level 3
 * Performance, SIAM Journal of Matrix Analysis, volume 23, pages
 * 929--947, 2002.
 *
 * K. Braman, R. Byers and R. Mathias, The Multi-Shift QR
 * Algorithm Part II: Aggressive Early Deflation, SIAM Journal
 * of Matrix Analysis, volume 23, pages 948--973, 2002.
 * @endrst
 */
SEMICOLON_API void slaqr4(const INT wantt, const INT wantz, const INT n,
                          const INT ilo, const INT ihi,
                          f32* H, const INT ldh,
                          f32* wr, f32* wi,
                          const INT iloz, const INT ihiz,
                          f32* Z, const INT ldz,
                          f32* work, const INT lwork, INT* info)
{
    /* Matrices of order NTINY or smaller must be processed by
     * SLAHQR because of insufficient subdiagonal scratch space.
     * (This is a hard limit.) */
    const INT ntiny = 15;
    /* Exceptional deflation windows:  try to cure rare
     * slow convergence by varying the size of the
     * deflation window after KEXNW iterations. */
    const INT kexnw = 5;
    /* Exceptional shifts: try to cure rare slow convergence
     * with ad-hoc exceptional shifts every KEXSH iterations. */
    const INT kexsh = 6;
    const f32 wilk1 = 0.75f;
    const f32 wilk2 = -0.4375f;
    const f32 zero = 0.0f;
    const f32 one = 1.0f;

    f32 aa, bb, cc, cs, dd, sn, ss, swap;
    INT i, inf, it, itmax, k, kacc22, kbot, kdu, ks;
    INT kt, ktop, ku, kv, kwh, kwtop, kwv, ld, ls;
    INT lwkopt, ndec = -1, ndfl, nh, nho, nibble, nmin, ns;
    INT nsmax, nsr, nve, nw, nwmax, nwr, nwupbd;
    INT sorted;

    f32 zdum[1];

    *info = 0;

    /* Quick return for N = 0: nothing to do */
    if (n == 0) {
        work[0] = one;
        return;
    }

    if (n <= ntiny) {
        /* Tiny matrices must use SLAHQR */
        lwkopt = 1;
        if (lwork != -1) {
            slahqr(wantt, wantz, n, ilo, ihi, H, ldh, wr, wi,
                   iloz, ihiz, Z, ldz, info);
        }
    } else {
        /* Use small bulge multi-shift QR with aggressive early
         * deflation on larger-than-tiny matrices. */

        *info = 0;

        nh = ihi - ilo + 1;

        /* Set up job flags for ILAENV. */
        const char jbcmpz[3] = {wantt ? 'S' : 'E', wantz ? 'V' : 'N', '\0'};

        /* NWR = recommended deflation window size.  At this
         * point,  N .GT. NTINY = 15, so there is enough
         * subdiagonal workspace for NWR.GE.2 as required.
         * (In fact, there is enough subdiagonal space for
         * NWR.GE.4.) */
        nwr = lapack_get_iparmq(13, "SLAQR4", jbcmpz, n, ilo + 1, ihi + 1, lwork);
        if (nwr < 2) nwr = 2;
        if (nwr > (n - 1) / 3) nwr = (n - 1) / 3;
        if (nwr > ihi - ilo + 1) nwr = ihi - ilo + 1;

        /* NSR = recommended number of simultaneous shifts.
         * At this point N .GT. NTINY = 15, so there is at
         * enough subdiagonal workspace for NSR to be even
         * and greater than or equal to two as required. */
        nsr = lapack_get_iparmq(15, "SLAQR4", jbcmpz, n, ilo + 1, ihi + 1, lwork);
        if (nsr > (n - 3) / 6) nsr = (n - 3) / 6;
        if (nsr > ihi - ilo) nsr = ihi - ilo;
        nsr = nsr - (nsr % 2);
        if (nsr < 2) nsr = 2;

        /* Estimate optimal workspace */
        /* Workspace query call to SLAQR2 */
        slaqr2(wantt, wantz, n, ilo, ihi, nwr + 1, H, ldh, iloz,
               ihiz, Z, ldz, &ls, &ld, wr, wi, H, ldh, n, H, ldh,
               n, H, ldh, work, -1);

        /* Optimal workspace = MAX(SLAQR5, SLAQR2) */
        lwkopt = 3 * nsr / 2;
        lwkopt = (lwkopt > (INT)work[0]) ? lwkopt : (INT)work[0];

        /* Quick return in case of workspace query */
        if (lwork == -1) {
            work[0] = sroundup_lwork(lwkopt);
            return;
        }

        /* SLAHQR/SLAQR0 crossover point */
        nmin = lapack_get_iparmq(12, "SLAQR4", jbcmpz, n, ilo + 1, ihi + 1, lwork);
        if (nmin < ntiny) nmin = ntiny;

        /* Nibble crossover point */
        nibble = lapack_get_iparmq(14, "SLAQR4", jbcmpz, n, ilo + 1, ihi + 1, lwork);
        if (nibble < 0) nibble = 0;

        /* Accumulate reflections during ttswp?  Use block
         * 2-by-2 structure during matrix-matrix multiply? */
        kacc22 = lapack_get_iparmq(16, "SLAQR4", jbcmpz, n, ilo + 1, ihi + 1, lwork);
        if (kacc22 < 0) kacc22 = 0;
        if (kacc22 > 2) kacc22 = 2;

        /* NWMAX = the largest possible deflation window for
         * which there is sufficient workspace. */
        nwmax = (n - 1) / 3;
        if (nwmax > lwork / 2) nwmax = lwork / 2;
        nw = nwmax;

        /* NSMAX = the Largest number of simultaneous shifts
         * for which there is sufficient workspace. */
        nsmax = (n - 3) / 6;
        if (nsmax > 2 * lwork / 3) nsmax = 2 * lwork / 3;
        nsmax = nsmax - (nsmax % 2);

        /* NDFL: an iteration count restarted at deflation */
        ndfl = 1;

        /* ITMAX = iteration limit */
        itmax = 30 > 2 * kexsh ? 30 : 2 * kexsh;
        itmax *= (10 > ihi - ilo + 1 ? 10 : ihi - ilo + 1);

        /* Last row and column in the active block */
        kbot = ihi;

        /* Main Loop */
        for (it = 1; it <= itmax; it++) {
            /* Done when KBOT falls below ILO */
            if (kbot < ilo)
                goto L90;

            /* Locate active block */
            for (k = kbot; k >= ilo + 1; k--) {
                if (H[k + (k - 1) * ldh] == zero)
                    break;
            }
            if (k < ilo + 1) k = ilo;
            ktop = k;

            /* Select deflation window size:
             * Typical Case:
             *   If possible and advisable, nibble the entire
             *   active block.  If not, use size MIN(NWR,NWMAX)
             *   or MIN(NWR+1,NWMAX) depending upon which has
             *   the smaller corresponding subdiagonal entry
             *   (a heuristic).
             *
             * Exceptional Case:
             *   If there have been no deflations in KEXNW or
             *   more iterations, then vary the deflation window
             *   size.   At first, because, larger windows are,
             *   in general, more powerful than smaller ones,
             *   rapidly increase the window to the maximum possible.
             *   Then, gradually reduce the window size. */

            nh = kbot - ktop + 1;
            nwupbd = nh < nwmax ? nh : nwmax;
            if (ndfl < kexnw) {
                nw = nwupbd < nwr ? nwupbd : nwr;
            } else {
                nw = nwupbd < 2 * nw ? nwupbd : 2 * nw;
            }
            if (nw < nwmax) {
                if (nw >= nh - 1) {
                    nw = nh;
                } else {
                    kwtop = kbot - nw + 1;
                    if (fabsf(H[kwtop + (kwtop - 1) * ldh]) >
                        fabsf(H[(kwtop - 1) + (kwtop - 2) * ldh]))
                        nw = nw + 1;
                }
            }
            if (ndfl < kexnw) {
                ndec = -1;
            } else if (ndec >= 0 || nw >= nwupbd) {
                ndec = ndec + 1;
                if (nw - ndec < 2)
                    ndec = 0;
                nw = nw - ndec;
            }

            /* Aggressive early deflation:
             * split workspace under the subdiagonal into
             *   - an nw-by-nw work array V in the lower
             *     left-hand-corner,
             *   - an NW-by-at-least-NW-but-more-is-better
             *     (NW-by-NHO) horizontal work array along
             *     the bottom edge,
             *   - an at-least-NW-but-more-is-better (NHV-by-NW)
             *     vertical work array along the left-hand-edge. */

            kv = n - nw;
            kt = nw;
            nho = (n - nw - 1) - kt;
            kwv = nw + 1;
            nve = (n - nw) - kwv;

            /* Aggressive early deflation */
            slaqr2(wantt, wantz, n, ktop, kbot, nw, H, ldh, iloz,
                   ihiz, Z, ldz, &ls, &ld, wr, wi, &H[kv], ldh,
                   nho, &H[kv + kt * ldh], ldh, nve, &H[kwv], ldh,
                   work, lwork);

            /* Adjust KBOT accounting for new deflations */
            kbot = kbot - ld;

            /* KS points to the shifts */
            ks = kbot - ls + 1;

            /* Skip an expensive QR sweep if there is a (partly
             * heuristic) reason to expect that many eigenvalues
             * will deflate without it. Here, the QR sweep is
             * skipped if many eigenvalues have just been deflated
             * or if the remaining active block is small. */

            if ((ld == 0) || ((100 * ld <= nw * nibble) &&
                              (kbot - ktop + 1 > (nmin < nwmax ? nmin : nwmax)))) {

                /* NS = nominal number of simultaneous shifts.
                 * This may be lowered (slightly) if SLAQR2
                 * did not provide that many shifts. */
                ns = nsmax < nsr ? nsmax : nsr;
                ns = ns < kbot - ktop ? ns : kbot - ktop;
                if (ns < 2) ns = 2;
                ns = ns - (ns % 2);

                /* If there have been no deflations in a multiple of KEXSH
                 * iterations, then try exceptional shifts. Otherwise use
                 * shifts provided by SLAQR2 above or from the eigenvalues
                 * of a trailing principal submatrix. */

                if ((ndfl % kexsh) == 0) {
                    ks = kbot - ns + 1;
                    for (i = kbot; i >= (ks + 1 > ktop + 2 ? ks + 1 : ktop + 2); i -= 2) {
                        ss = fabsf(H[i + (i - 1) * ldh]) + fabsf(H[(i - 1) + (i - 2) * ldh]);
                        aa = wilk1 * ss + H[i + i * ldh];
                        bb = ss;
                        cc = wilk2 * ss;
                        dd = aa;
                        slanv2(&aa, &bb, &cc, &dd, &wr[i - 1], &wi[i - 1],
                               &wr[i], &wi[i], &cs, &sn);
                    }
                    if (ks == ktop) {
                        wr[ks + 1] = H[(ks + 1) + (ks + 1) * ldh];
                        wi[ks + 1] = zero;
                        wr[ks] = wr[ks + 1];
                        wi[ks] = wi[ks + 1];
                    }
                } else {
                    /* Got NS/2 or fewer shifts? Use SLAHQR on a trailing
                     * principal submatrix to get more. (Since NS <= NSMAX
                     * <= (N-3)/6, there is enough space below the subdiagonal
                     * to fit an NS-by-NS scratch array.) */

                    if (kbot - ks + 1 <= ns / 2) {
                        ks = kbot - ns + 1;
                        kt = n - ns;
                        slacpy("A", ns, ns, &H[ks + ks * ldh], ldh,
                               &H[kt], ldh);
                        slahqr(0, 0, ns, 0, ns - 1, &H[kt], ldh, &wr[ks],
                               &wi[ks], 0, 0, zdum, 1, &inf);
                        ks = ks + inf;

                        /* In case of a rare QR failure use eigenvalues
                         * of the trailing 2-by-2 principal submatrix. */
                        if (ks >= kbot) {
                            aa = H[(kbot - 1) + (kbot - 1) * ldh];
                            cc = H[kbot + (kbot - 1) * ldh];
                            bb = H[(kbot - 1) + kbot * ldh];
                            dd = H[kbot + kbot * ldh];
                            slanv2(&aa, &bb, &cc, &dd, &wr[kbot - 1],
                                   &wi[kbot - 1], &wr[kbot], &wi[kbot],
                                   &cs, &sn);
                            ks = kbot - 1;
                        }
                    }

                    if (kbot - ks + 1 > ns) {
                        /* Sort the shifts (Helps a little)
                         * Bubble sort keeps complex conjugate pairs together. */
                        sorted = 0;
                        for (k = kbot; k >= ks + 1; k--) {
                            if (sorted)
                                break;
                            sorted = 1;
                            for (i = ks; i <= k - 1; i++) {
                                if (fabsf(wr[i]) + fabsf(wi[i]) <
                                    fabsf(wr[i + 1]) + fabsf(wi[i + 1])) {
                                    sorted = 0;

                                    swap = wr[i];
                                    wr[i] = wr[i + 1];
                                    wr[i + 1] = swap;

                                    swap = wi[i];
                                    wi[i] = wi[i + 1];
                                    wi[i + 1] = swap;
                                }
                            }
                        }
                    }

                    /* Shuffle shifts into pairs of real shifts and pairs
                     * of complex conjugate shifts assuming complex conjugate
                     * shifts are already adjacent to one another. (Yes, they are.) */

                    for (i = kbot; i >= ks + 2; i -= 2) {
                        if (wi[i] != -wi[i - 1]) {
                            swap = wr[i];
                            wr[i] = wr[i - 1];
                            wr[i - 1] = wr[i - 2];
                            wr[i - 2] = swap;

                            swap = wi[i];
                            wi[i] = wi[i - 1];
                            wi[i - 1] = wi[i - 2];
                            wi[i - 2] = swap;
                        }
                    }
                }

                /* If there are only two shifts and both are real,
                 * then use only one. */
                if (kbot - ks + 1 == 2) {
                    if (wi[kbot] == zero) {
                        if (fabsf(wr[kbot] - H[kbot + kbot * ldh]) <
                            fabsf(wr[kbot - 1] - H[kbot + kbot * ldh])) {
                            wr[kbot - 1] = wr[kbot];
                        } else {
                            wr[kbot] = wr[kbot - 1];
                        }
                    }
                }

                /* Use up to NS of the smallest magnitude shifts.
                 * If there aren't NS shifts available, then use them all,
                 * possibly dropping one to make the number of shifts even. */
                ns = ns < kbot - ks + 1 ? ns : kbot - ks + 1;
                ns = ns - (ns % 2);
                ks = kbot - ns + 1;

                /* Small-bulge multi-shift QR sweep:
                 * split workspace under the subdiagonal into
                 * - a KDU-by-KDU work array U in the lower left-hand-corner,
                 * - a KDU-by-at-least-KDU-but-more-is-better (KDU-by-NHo)
                 *   horizontal work array WH along the bottom edge,
                 * - and an at-least-KDU-but-more-is-better-by-KDU
                 *   (NVE-by-KDU) vertical work WV along the left-hand-edge. */

                kdu = 2 * ns;
                ku = n - kdu;
                kwh = kdu;
                nho = (n - kdu + 1 - 4) - kdu;
                kwv = kdu + 3;
                nve = n - kdu - kwv;

                /* Small-bulge multi-shift QR sweep */
                slaqr5(wantt, wantz, kacc22, n, ktop, kbot, ns,
                       &wr[ks], &wi[ks], H, ldh, iloz, ihiz, Z, ldz,
                       work, 3, &H[ku], ldh, nve, &H[kwv], ldh,
                       nho, &H[ku + kwh * ldh], ldh);
            }

            /* Note progress (or the lack of it) */
            if (ld > 0) {
                ndfl = 1;
            } else {
                ndfl = ndfl + 1;
            }
        }

        /* Iteration limit exceeded. Set INFO to show where
         * the problem occurred and exit. */
        *info = kbot + 1;

L90:;
    }

    /* Return the optimal value of LWORK */
    work[0] = sroundup_lwork(lwkopt);
}
