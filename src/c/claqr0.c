/**
 * @file claqr0.c
 * @brief CLAQR0 computes eigenvalues of a Hessenberg matrix using small-bulge
 *        multi-shift QR with aggressive early deflation.
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>
#include <math.h>

/**
 * CLAQR0 computes the eigenvalues of a Hessenberg matrix H
 * and, optionally, the matrices T and Z from the Schur decomposition
 * `H = Z T Z**H`, where T is an upper triangular matrix (the
 * Schur form), and Z is the unitary matrix of Schur vectors.
 *
 * Optionally Z may be postmultiplied into an input unitary
 * matrix Q so that this routine can give the Schur factorization
 * of a matrix A which has been reduced to the Hessenberg form H
 * by the unitary matrix Q:  `A = Q*H*Q**H = (QZ)*T*(QZ)**H`.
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
 *                       previous call to CGEBAL, and then passed to CGEHRD when the
 *                       matrix output by CGEBAL is reduced to Hessenberg form.
 *                       Otherwise, `ilo` and `ihi` should be set to 0 and `n-1`,
 *                       respectively.  If `n>0`, then `0<=ilo<=ihi<=n-1`.
 *                       If `n=0`, then `ilo=0` and `ihi=-1`.
 * @param[in,out] H      Array of dimension `(ldh,n)`.
 *                       On entry, the upper Hessenberg matrix H.
 *                       On exit, if `info=0` and `wantt` is nonzero, then `H`
 *                       contains the upper triangular matrix T from the Schur
 *                       decomposition (the Schur form). If `info=0` and `wantt=0`,
 *                       then the contents of `H` are unspecified on exit.
 *                       (The output value of `H` when `info>0` is given under the
 *                       description of `info` below.)
 *                       This subroutine may explicitly set `H(i,j) = 0` for `i>j` and
 *                       `j = 0, 1, ... ilo-1` or `j = ihi+1, ihi+2, ... n-1`.
 * @param[in]     ldh    The leading dimension of the array `H`. `ldh>=max(1,n)`.
 * @param[out]    W      Array of dimension `(n)`.
 *                       The computed eigenvalues of `H(ilo:ihi,ilo:ihi)` are stored
 *                       in `W[ilo:ihi]`. If `wantt` is nonzero, then the eigenvalues are
 *                       stored in the same order as on the diagonal of the Schur
 *                       form returned in `H`, with `W[i] = H(i,i)`.
 * @param[in]     iloz
 * @param[in]     ihiz   Specify the rows of Z to which transformations must be
 *                       applied if `wantz` is nonzero.
 *                       `0<=iloz<=ilo`; `ihi<=ihiz<=n-1`.
 * @param[in,out] Z      Array of dimension `(ldz,ihi+1)`.
 *                       If `wantz=0`, then `Z` is not referenced.
 *                       If `wantz` is nonzero, then `Z(iloz:ihiz,ilo:ihi)` is
 *                       replaced by `Z(iloz:ihiz,ilo:ihi)*U` where U is the
 *                       unitary Schur factor of `H(ilo:ihi,ilo:ihi)`.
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
 *                       If `lwork=-1`, then CLAQR0 does a workspace query.
 *                       In this case, CLAQR0 checks the input parameters and
 *                       estimates the optimal workspace size for the given
 *                       values of `n`, `ilo` and `ihi`.  The estimate is returned
 *                       in `work[0]`.  No error message related to `lwork` is
 *                       issued by XERBLA.  Neither `H` nor `Z` are accessed.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info>0`: if `info=i`, CLAQR0 failed to compute all of
 *                         the eigenvalues.  Elements `0:ilo-1` and `i:n-1` of `W`
 *                         contain those eigenvalues which have been
 *                         successfully computed.  (Failures are rare.)
 *                         If `info>0` and `wantt=0`, then on exit,
 *                         the remaining unconverged eigenvalues are the eigenvalues
 *                         of the upper Hessenberg matrix rows and
 *                         columns `ilo` through `info-1` of the final, output
 *                         value of `H`.
 *                         If `info>0` and `wantt` is nonzero, then on exit
 *                         `(*)  (initial value of H)*U  = U*(final value of H)`
 *                         where U is a unitary matrix.  The final
 *                         value of `H` is upper Hessenberg and triangular in
 *                         rows and columns `info` through `ihi`.
 *                         If `info>0` and `wantz` is nonzero, then on exit
 *                         `(final value of Z(iloz:ihiz,ilo:ihi)) = (initial value of Z(iloz:ihiz,ilo:ihi))*U`
 *                         where U is the unitary matrix in (*) (regardless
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
void claqr0(const INT wantt, const INT wantz, const INT n,
            const INT ilo, const INT ihi,
            c64* H, const INT ldh,
            c64* W,
            const INT iloz, const INT ihiz,
            c64* Z, const INT ldz,
            c64* work, const INT lwork, INT* info)
{
    const INT ntiny = 15;
    const INT kexnw = 5;
    const INT kexsh = 6;
    const f32 wilk1 = 0.75f;
    const c64 czero = 0.0f;
    const c64 cone = 1.0f;
    const f32 two = 2.0f;

    c64 aa, bb, cc, dd, det, rtdisc, swap, tr2;
    f32 s;
    INT i, inf, it, itmax, k, kacc22, kbot, kdu, ks;
    INT kt, ktop, ku, kv, kwh, kwtop, kwv, ld, ls;
    INT lwkopt, ndec = -1, ndfl, nh, nho, nibble, nmin, ns;
    INT nsmax, nsr, nve, nw, nwmax, nwr, nwupbd;
    INT sorted;

    c64 zdum[1];

    *info = 0;

    if (n == 0) {
        work[0] = cone;
        return;
    }

    if (n <= ntiny) {
        lwkopt = 1;
        if (lwork != -1) {
            clahqr(wantt, wantz, n, ilo, ihi, H, ldh, W,
                   iloz, ihiz, Z, ldz, info);
        }
    } else {
        *info = 0;

        nh = ihi - ilo + 1;

        /* Set up job flags for ILAENV. */
        const char jbcmpz[3] = {wantt ? 'S' : 'E', wantz ? 'V' : 'N', '\0'};

        nwr = lapack_get_iparmq(13, "CLAQR0", jbcmpz, n, ilo + 1, ihi + 1, lwork);
        if (nwr < 2) nwr = 2;
        if (nwr > (n - 1) / 3) nwr = (n - 1) / 3;
        if (nwr > ihi - ilo + 1) nwr = ihi - ilo + 1;

        nsr = lapack_get_iparmq(15, "CLAQR0", jbcmpz, n, ilo + 1, ihi + 1, lwork);
        if (nsr > (n - 3) / 6) nsr = (n - 3) / 6;
        if (nsr > ihi - ilo) nsr = ihi - ilo;
        nsr = nsr - (nsr % 2);
        if (nsr < 2) nsr = 2;

        /* Workspace query call to CLAQR3 */
        claqr3(wantt, wantz, n, ilo, ihi, nwr + 1, H, ldh, iloz,
               ihiz, Z, ldz, &ls, &ld, W, H, ldh, n, H, ldh,
               n, H, ldh, work, -1);

        lwkopt = 3 * nsr / 2;
        lwkopt = (lwkopt > (INT)crealf(work[0])) ? lwkopt : (INT)crealf(work[0]);

        if (lwork == -1) {
            work[0] = (f32)lwkopt;
            return;
        }

        nmin = lapack_get_iparmq(12, "CLAQR0", jbcmpz, n, ilo + 1, ihi + 1, lwork);
        if (nmin < ntiny) nmin = ntiny;

        nibble = lapack_get_iparmq(14, "CLAQR0", jbcmpz, n, ilo + 1, ihi + 1, lwork);
        if (nibble < 0) nibble = 0;

        kacc22 = lapack_get_iparmq(16, "CLAQR0", jbcmpz, n, ilo + 1, ihi + 1, lwork);
        if (kacc22 < 0) kacc22 = 0;
        if (kacc22 > 2) kacc22 = 2;

        nwmax = (n - 1) / 3;
        if (nwmax > lwork / 2) nwmax = lwork / 2;
        nw = nwmax;

        nsmax = (n - 3) / 6;
        if (nsmax > 2 * lwork / 3) nsmax = 2 * lwork / 3;
        nsmax = nsmax - (nsmax % 2);

        ndfl = 1;

        itmax = 30 > 2 * kexsh ? 30 : 2 * kexsh;
        itmax *= (10 > ihi - ilo + 1 ? 10 : ihi - ilo + 1);

        kbot = ihi;

        for (it = 1; it <= itmax; it++) {
            if (kbot < ilo)
                goto L90;

            for (k = kbot; k >= ilo + 1; k--) {
                if (H[k + (k - 1) * ldh] == czero)
                    break;
            }
            if (k < ilo + 1) k = ilo;
            ktop = k;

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
                    if (cabs1f(H[kwtop + (kwtop - 1) * ldh]) >
                        cabs1f(H[(kwtop - 1) + (kwtop - 2) * ldh]))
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

            kv = n - nw;
            kt = nw;
            nho = (n - nw - 1) - kt;
            kwv = nw + 1;
            nve = (n - nw) - kwv;

            /* Aggressive early deflation */
            claqr3(wantt, wantz, n, ktop, kbot, nw, H, ldh, iloz,
                   ihiz, Z, ldz, &ls, &ld, W, &H[kv], ldh,
                   nho, &H[kv + kt * ldh], ldh, nve, &H[kwv], ldh,
                   work, lwork);

            kbot = kbot - ld;

            ks = kbot - ls + 1;

            if ((ld == 0) || ((100 * ld <= nw * nibble) &&
                              (kbot - ktop + 1 > (nmin < nwmax ? nmin : nwmax)))) {

                ns = nsmax < nsr ? nsmax : nsr;
                ns = ns < kbot - ktop ? ns : kbot - ktop;
                if (ns < 2) ns = 2;
                ns = ns - (ns % 2);

                if ((ndfl % kexsh) == 0) {
                    ks = kbot - ns + 1;
                    for (i = kbot; i >= ks + 1; i -= 2) {
                        W[i] = H[i + i * ldh] + wilk1 * cabs1f(H[i + (i - 1) * ldh]);
                        W[i - 1] = W[i];
                    }
                } else {
                    if (kbot - ks + 1 <= ns / 2) {
                        ks = kbot - ns + 1;
                        kt = n - ns;
                        clacpy("A", ns, ns, &H[ks + ks * ldh], ldh,
                               &H[kt], ldh);
                        if (ns > nmin) {
                            claqr4(0, 0, ns, 0, ns - 1, &H[kt], ldh, &W[ks],
                                   0, 0, zdum, 1, work, lwork, &inf);
                        } else {
                            clahqr(0, 0, ns, 0, ns - 1, &H[kt], ldh, &W[ks],
                                   0, 0, zdum, 1, &inf);
                        }
                        ks = ks + inf;

                        if (ks >= kbot) {
                            s = cabs1f(H[(kbot - 1) + (kbot - 1) * ldh]) +
                                cabs1f(H[kbot + (kbot - 1) * ldh]) +
                                cabs1f(H[(kbot - 1) + kbot * ldh]) +
                                cabs1f(H[kbot + kbot * ldh]);
                            aa = H[(kbot - 1) + (kbot - 1) * ldh] / s;
                            cc = H[kbot + (kbot - 1) * ldh] / s;
                            bb = H[(kbot - 1) + kbot * ldh] / s;
                            dd = H[kbot + kbot * ldh] / s;
                            tr2 = (aa + dd) / two;
                            det = (aa - tr2) * (dd - tr2) - bb * cc;
                            rtdisc = csqrtf(-det);
                            W[kbot - 1] = (tr2 + rtdisc) * s;
                            W[kbot] = (tr2 - rtdisc) * s;

                            ks = kbot - 1;
                        }
                    }

                    if (kbot - ks + 1 > ns) {
                        sorted = 0;
                        for (k = kbot; k >= ks + 1; k--) {
                            if (sorted)
                                break;
                            sorted = 1;
                            for (i = ks; i <= k - 1; i++) {
                                if (cabs1f(W[i]) < cabs1f(W[i + 1])) {
                                    sorted = 0;
                                    swap = W[i];
                                    W[i] = W[i + 1];
                                    W[i + 1] = swap;
                                }
                            }
                        }
                    }
                }

                if (kbot - ks + 1 == 2) {
                    if (cabs1f(W[kbot] - H[kbot + kbot * ldh]) <
                        cabs1f(W[kbot - 1] - H[kbot + kbot * ldh])) {
                        W[kbot - 1] = W[kbot];
                    } else {
                        W[kbot] = W[kbot - 1];
                    }
                }

                ns = ns < kbot - ks + 1 ? ns : kbot - ks + 1;
                ns = ns - (ns % 2);
                ks = kbot - ns + 1;

                kdu = 2 * ns;
                ku = n - kdu;
                kwh = kdu;
                nho = (n - kdu + 1 - 4) - kdu;
                kwv = kdu + 3;
                nve = n - kdu - kwv;

                claqr5(wantt, wantz, kacc22, n, ktop, kbot, ns,
                       &W[ks], H, ldh, iloz, ihiz, Z, ldz,
                       work, 3, &H[ku], ldh, nve, &H[kwv], ldh,
                       nho, &H[ku + kwh * ldh], ldh);
            }

            if (ld > 0) {
                ndfl = 1;
            } else {
                ndfl = ndfl + 1;
            }
        }

        *info = kbot + 1;

L90:;
    }

    work[0] = (f32)lwkopt;
}
