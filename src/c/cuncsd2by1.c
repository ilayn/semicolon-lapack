/**
 * @file cuncsd2by1.c
 * @brief CUNCSD2BY1 computes the CS decomposition of an M-by-Q matrix with orthonormal columns partitioned into a 2-by-1 block structure.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CUNCSD2BY1 computes the CS decomposition of an `m`-by-`q` matrix X with
 * orthonormal columns that has been partitioned into a 2-by-1 block
 * structure:
 * @rst
 * .. code-block:: text
 *
 *                                    [  I1 0  0 ]
 *                                    [  0  C  0 ]
 *              [ X11 ]   [ U1 |    ] [  0  0  0 ]
 *          X = [-----] = [---------] [----------] V1**T .
 *              [ X21 ]   [    | U2 ] [  0  0  0 ]
 *                                    [  0  S  0 ]
 *                                    [  0  0  I2]
 * @endrst
 * X11 is `p`-by-`q`. The unitary matrices U1, U2, and V1 are `p`-by-`p`,
 * (`m-p`)-by-(`m-p`), and `q`-by-`q`, respectively. C and S are `r`-by-`r`
 * nonnegative diagonal matrices satisfying C^2 + S^2 = I, in which
 * `r=min(p,m-p,q,m-q)`. I1 is a K1-by-K1 identity matrix and I2 is a
 * K2-by-K2 identity matrix, where `K1=max(q+p-m,0)`, `K2=max(q-p,0)`.
 *
 * @param[in]     jobu1
 *                        - `'Y'`: U1 is computed;
 *                        - otherwise: U1 is not computed.
 * @param[in]     jobu2
 *                        - `'Y'`: U2 is computed;
 *                        - otherwise: U2 is not computed.
 * @param[in]     jobv1t
 *                        - `'Y'`: V1T is computed;
 *                        - otherwise: V1T is not computed.
 * @param[in]     m       The number of rows in X.
 * @param[in]     p       The number of rows in X11. `0<=p<=m`.
 * @param[in]     q       The number of columns in X11 and X21. `0<=q<=m`.
 * @param[in,out] X11     Array of dimension (`ldx11`,`q`).
 *                        On entry, part of the unitary matrix whose CSD is desired.
 * @param[in]     ldx11   The leading dimension of `X11`. `ldx11>=max(1,p)`.
 * @param[in,out] X21     Array of dimension (`ldx21`,`q`).
 *                        On entry, part of the unitary matrix whose CSD is desired.
 * @param[in]     ldx21   The leading dimension of `X21`. `ldx21>=max(1,m-p)`.
 * @param[out]    theta   Array of dimension (`r`), in which `r=min(p,m-p,q,m-q)`.
 *                        `C = diag( cos(theta[0]), ..., cos(theta[r-1]) )` and
 *                        `S = diag( sin(theta[0]), ..., sin(theta[r-1]) )`.
 * @param[out]    U1      Array of dimension (`ldu1`,`p`).
 *                        If `jobu1='Y'`, `U1` contains the `p`-by-`p` unitary matrix U1.
 * @param[in]     ldu1    The leading dimension of `U1`. If `jobu1='Y'`,
 *                        `ldu1>=max(1,p)`.
 * @param[out]    U2      Array of dimension (`ldu2`,`m-p`).
 *                        If `jobu2='Y'`, `U2` contains the (`m-p`)-by-(`m-p`) unitary
 *                        matrix U2.
 * @param[in]     ldu2    The leading dimension of `U2`. If `jobu2='Y'`,
 *                        `ldu2>=max(1,m-p)`.
 * @param[out]    V1T     Array of dimension (`ldv1t`,`q`).
 *                        If `jobv1t='Y'`, `V1T` contains the `q`-by-`q` unitary
 *                        matrix `V1**T`.
 * @param[in]     ldv1t   The leading dimension of `V1T`. If `jobv1t='Y'`,
 *                        `ldv1t>=max(1,q)`.
 * @param[out]    work    Array of dimension (`max(1,lwork)`).
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The dimension of the array `work`.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` and `rwork`
 *                        arrays, returns this value as the first entry of the `work`
 *                        and `rwork` array, respectively, and no error message related
 *                        to `lwork` or `lrwork` is issued by XERBLA.
 * @param[out]    rwork   Array of dimension (`max(1,lrwork)`).
 *                        On exit, if `info=0`, `rwork[0]` returns the optimal `lrwork`.
 *                        If `info>0` on exit, `rwork[1:r-1]` contains the values
 *                        `PHI[0]`, ..., `PHI[r-2]` that, together with `theta[0]`, ...,
 *                        `theta[r-1]`, define the matrix in intermediate bidiagonal-block
 *                        form remaining after nonconvergence. `info` specifies the number
 *                        of nonzero PHI's.
 * @param[in]     lrwork  The dimension of the array `rwork`.
 *                        If `lrwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` and `rwork`
 *                        arrays, returns this value as the first entry of the `work`
 *                        and `rwork` array, respectively, and no error message related
 *                        to `lwork` or `lrwork` is issued by XERBLA.
 * @param[out]    iwork   Array of dimension (`m-min(p,m-p,q,m-q)`).
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                        - `info>0`: CBBCSD did not converge. See the description of
 *                          `rwork` above for details.
 *
 * @par References:
 * @rst
 * [1] Brian D. Sutton. Computing the complete CS decomposition. Numer.
 * Algorithms, 50(1):33-65, 2009.
 * @endrst
 */
void cuncsd2by1(
    const char* jobu1,
    const char* jobu2,
    const char* jobv1t,
    const INT m,
    const INT p,
    const INT q,
    c64* restrict X11,
    const INT ldx11,
    c64* restrict X21,
    const INT ldx21,
    f32* restrict theta,
    c64* restrict U1,
    const INT ldu1,
    c64* restrict U2,
    const INT ldu2,
    c64* restrict V1T,
    const INT ldv1t,
    c64* restrict work,
    const INT lwork,
    f32* restrict rwork,
    const INT lrwork,
    INT* restrict iwork,
    INT* info)
{
    const c64 one = CMPLXF(1.0f, 0.0f);
    const c64 zero_c = CMPLXF(0.0f, 0.0f);

    INT childinfo, i, ib11d, ib11e, ib12d, ib12e;
    INT ib21d, ib21e, ib22d, ib22e, ibbcsd, iorbdb;
    INT iorglq, iorgqr, iphi, itaup1, itaup2, itauq1;
    INT j, lbbcsd, lorbdb, lorglq, lorglqmin;
    INT lorglqopt, lorgqr, lorgqrmin, lorgqropt;
    INT lworkmin, lworkopt, lrworkmin, lrworkopt, r;
    INT lquery, wantu1, wantu2, wantv1t;
    c64 cdum[1];

    *info = 0;
    wantu1 = (jobu1[0] == 'Y' || jobu1[0] == 'y');
    wantu2 = (jobu2[0] == 'Y' || jobu2[0] == 'y');
    wantv1t = (jobv1t[0] == 'Y' || jobv1t[0] == 'y');
    lquery = (lwork == -1 || lrwork == -1);

    if (m < 0) {
        *info = -4;
    } else if (p < 0 || p > m) {
        *info = -5;
    } else if (q < 0 || q > m) {
        *info = -6;
    } else if (ldx11 < (1 > p ? 1 : p)) {
        *info = -8;
    } else if (ldx21 < (1 > (m - p) ? 1 : (m - p))) {
        *info = -10;
    } else if (wantu1 && ldu1 < (1 > p ? 1 : p)) {
        *info = -13;
    } else if (wantu2 && ldu2 < (1 > (m - p) ? 1 : (m - p))) {
        *info = -15;
    } else if (wantv1t && ldv1t < (1 > q ? 1 : q)) {
        *info = -17;
    }

    r = p;
    if (m - p < r) r = m - p;
    if (q < r) r = q;
    if (m - q < r) r = m - q;

    if (*info == 0) {
        iphi = 1;
        ib11d = iphi + (1 > (r - 1) ? 1 : (r - 1));
        ib11e = ib11d + (1 > r ? 1 : r);
        ib12d = ib11e + (1 > (r - 1) ? 1 : (r - 1));
        ib12e = ib12d + (1 > r ? 1 : r);
        ib21d = ib12e + (1 > (r - 1) ? 1 : (r - 1));
        ib21e = ib21d + (1 > r ? 1 : r);
        ib22d = ib21e + (1 > (r - 1) ? 1 : (r - 1));
        ib22e = ib22d + (1 > r ? 1 : r);
        ibbcsd = ib22e + (1 > (r - 1) ? 1 : (r - 1));
        itaup1 = 1;
        itaup2 = itaup1 + (1 > p ? 1 : p);
        itauq1 = itaup2 + (1 > (m - p) ? 1 : (m - p));
        iorbdb = itauq1 + (1 > q ? 1 : q);
        iorgqr = itauq1 + (1 > q ? 1 : q);
        iorglq = itauq1 + (1 > q ? 1 : q);
        lorgqrmin = 1;
        lorgqropt = 1;
        lorglqmin = 1;
        lorglqopt = 1;

        if (r == q) {
            cunbdb1(m, p, q, X11, ldx11, X21, ldx21, theta,
                    NULL, NULL, NULL, NULL, work, -1, &childinfo);
            lorbdb = (INT)crealf(work[0]);
            if (wantu1 && p > 0) {
                cungqr(p, p, q, U1, ldu1, cdum, work, -1, &childinfo);
                lorgqrmin = lorgqrmin > p ? lorgqrmin : p;
                lorgqropt = lorgqropt > (INT)crealf(work[0]) ? lorgqropt : (INT)crealf(work[0]);
            }
            if (wantu2 && m - p > 0) {
                cungqr(m - p, m - p, q, U2, ldu2, cdum, work, -1, &childinfo);
                lorgqrmin = lorgqrmin > (m - p) ? lorgqrmin : (m - p);
                lorgqropt = lorgqropt > (INT)crealf(work[0]) ? lorgqropt : (INT)crealf(work[0]);
            }
            if (wantv1t && q > 0) {
                cunglq(q - 1, q - 1, q - 1, V1T, ldv1t, cdum, work, -1, &childinfo);
                lorglqmin = lorglqmin > (q - 1) ? lorglqmin : (q - 1);
                lorglqopt = lorglqopt > (INT)crealf(work[0]) ? lorglqopt : (INT)crealf(work[0]);
            }
            cbbcsd(jobu1, jobu2, jobv1t, "N", "N", m, p, q, theta,
                   NULL, U1, ldu1, U2, ldu2, V1T, ldv1t,
                   cdum, 1, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                   rwork, -1, &childinfo);
            lbbcsd = (INT)rwork[0];
        } else if (r == p) {
            cunbdb2(m, p, q, X11, ldx11, X21, ldx21, theta,
                    NULL, NULL, NULL, NULL, work, -1, &childinfo);
            lorbdb = (INT)crealf(work[0]);
            if (wantu1 && p > 0) {
                cungqr(p - 1, p - 1, p - 1, &U1[1 + 1 * ldu1], ldu1, cdum, work, -1, &childinfo);
                lorgqrmin = lorgqrmin > (p - 1) ? lorgqrmin : (p - 1);
                lorgqropt = lorgqropt > (INT)crealf(work[0]) ? lorgqropt : (INT)crealf(work[0]);
            }
            if (wantu2 && m - p > 0) {
                cungqr(m - p, m - p, q, U2, ldu2, cdum, work, -1, &childinfo);
                lorgqrmin = lorgqrmin > (m - p) ? lorgqrmin : (m - p);
                lorgqropt = lorgqropt > (INT)crealf(work[0]) ? lorgqropt : (INT)crealf(work[0]);
            }
            if (wantv1t && q > 0) {
                cunglq(q, q, r, V1T, ldv1t, cdum, work, -1, &childinfo);
                lorglqmin = lorglqmin > q ? lorglqmin : q;
                lorglqopt = lorglqopt > (INT)crealf(work[0]) ? lorglqopt : (INT)crealf(work[0]);
            }
            cbbcsd(jobv1t, "N", jobu1, jobu2, "T", m, q, p, theta,
                   NULL, V1T, ldv1t, cdum, 1, U1, ldu1, U2, ldu2,
                   NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                   rwork, -1, &childinfo);
            lbbcsd = (INT)rwork[0];
        } else if (r == m - p) {
            cunbdb3(m, p, q, X11, ldx11, X21, ldx21, theta,
                    NULL, NULL, NULL, NULL, work, -1, &childinfo);
            lorbdb = (INT)crealf(work[0]);
            if (wantu1 && p > 0) {
                cungqr(p, p, q, U1, ldu1, cdum, work, -1, &childinfo);
                lorgqrmin = lorgqrmin > p ? lorgqrmin : p;
                lorgqropt = lorgqropt > (INT)crealf(work[0]) ? lorgqropt : (INT)crealf(work[0]);
            }
            if (wantu2 && m - p > 0) {
                cungqr(m - p - 1, m - p - 1, m - p - 1, &U2[1 + 1 * ldu2], ldu2,
                       cdum, work, -1, &childinfo);
                lorgqrmin = lorgqrmin > (m - p - 1) ? lorgqrmin : (m - p - 1);
                lorgqropt = lorgqropt > (INT)crealf(work[0]) ? lorgqropt : (INT)crealf(work[0]);
            }
            if (wantv1t && q > 0) {
                cunglq(q, q, r, V1T, ldv1t, cdum, work, -1, &childinfo);
                lorglqmin = lorglqmin > q ? lorglqmin : q;
                lorglqopt = lorglqopt > (INT)crealf(work[0]) ? lorglqopt : (INT)crealf(work[0]);
            }
            cbbcsd("N", jobv1t, jobu2, jobu1, "T", m, m - q, m - p,
                   theta, NULL, cdum, 1, V1T, ldv1t, U2, ldu2, U1, ldu1,
                   NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                   rwork, -1, &childinfo);
            lbbcsd = (INT)rwork[0];
        } else {
            cunbdb4(m, p, q, X11, ldx11, X21, ldx21, theta,
                    NULL, NULL, NULL, NULL, NULL, work, -1, &childinfo);
            lorbdb = m + (INT)crealf(work[0]);
            if (wantu1 && p > 0) {
                cungqr(p, p, m - q, U1, ldu1, cdum, work, -1, &childinfo);
                lorgqrmin = lorgqrmin > p ? lorgqrmin : p;
                lorgqropt = lorgqropt > (INT)crealf(work[0]) ? lorgqropt : (INT)crealf(work[0]);
            }
            if (wantu2 && m - p > 0) {
                cungqr(m - p, m - p, m - q, U2, ldu2, cdum, work, -1, &childinfo);
                lorgqrmin = lorgqrmin > (m - p) ? lorgqrmin : (m - p);
                lorgqropt = lorgqropt > (INT)crealf(work[0]) ? lorgqropt : (INT)crealf(work[0]);
            }
            if (wantv1t && q > 0) {
                cunglq(q, q, q, V1T, ldv1t, cdum, work, -1, &childinfo);
                lorglqmin = lorglqmin > q ? lorglqmin : q;
                lorglqopt = lorglqopt > (INT)crealf(work[0]) ? lorglqopt : (INT)crealf(work[0]);
            }
            cbbcsd(jobu2, jobu1, "N", jobv1t, "N", m, m - p, m - q,
                   theta, NULL, U2, ldu2, U1, ldu1, cdum, 1, V1T, ldv1t,
                   NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                   rwork, -1, &childinfo);
            lbbcsd = (INT)rwork[0];
        }

        lrworkmin = ibbcsd + lbbcsd;
        lrworkopt = lrworkmin;
        rwork[0] = (f32)lrworkopt;

        lworkmin = iorbdb + lorbdb;
        if (iorgqr + lorgqrmin > lworkmin) lworkmin = iorgqr + lorgqrmin;
        if (iorglq + lorglqmin > lworkmin) lworkmin = iorglq + lorglqmin;

        lworkopt = iorbdb + lorbdb;
        if (iorgqr + lorgqropt > lworkopt) lworkopt = iorgqr + lorgqropt;
        if (iorglq + lorglqopt > lworkopt) lworkopt = iorglq + lorglqopt;

        work[0] = CMPLXF(sroundup_lwork(lworkopt), 0.0f);
        if (lwork < lworkmin && !lquery) {
            *info = -19;
        }
        if (lrwork < lrworkmin && !lquery) {
            *info = -21;
        }
    }

    if (*info != 0) {
        xerbla("CUNCSD2BY1", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    lorgqr = lwork - iorgqr;
    lorglq = lwork - iorglq;

    if (r == 0) {

        /* R = 0: C and S are empty. Handle the trivial CSD directly. */

        if (q == 0) {
            if (wantu1 && p > 0)
                claset("A", p, p, zero_c, one, U1, ldu1);
            if (wantu2 && m - p > 0)
                claset("A", m - p, m - p, zero_c, one, U2, ldu2);
            return;
        }

        if (p == 0 && m == q) {
            if (wantu2)
                clacpy("A", m - p, q, X21, ldx21, U2, ldu2);
            if (wantv1t)
                claset("A", q, q, zero_c, one, V1T, ldv1t);
            return;
        }

        if (p == m && m == q) {
            if (wantu1)
                clacpy("A", p, q, X11, ldx11, U1, ldu1);
            if (wantv1t)
                claset("A", q, q, zero_c, one, V1T, ldv1t);
            return;
        }

    }

    if (r == q) {

        cunbdb1(m, p, q, X11, ldx11, X21, ldx21, theta,
                &rwork[iphi], &work[itaup1], &work[itaup2],
                &work[itauq1], &work[iorbdb], lorbdb, &childinfo);

        if (wantu1 && p > 0) {
            clacpy("L", p, q, X11, ldx11, U1, ldu1);
            cungqr(p, p, q, U1, ldu1, &work[itaup1],
                   &work[iorgqr], lorgqr, &childinfo);
        }
        if (wantu2 && m - p > 0) {
            clacpy("L", m - p, q, X21, ldx21, U2, ldu2);
            cungqr(m - p, m - p, q, U2, ldu2, &work[itaup2],
                   &work[iorgqr], lorgqr, &childinfo);
        }
        if (wantv1t && q > 0) {
            V1T[0] = one;
            for (j = 1; j < q; j++) {
                V1T[j * ldv1t] = zero_c;
                V1T[j] = zero_c;
            }
            clacpy("U", q - 1, q - 1, &X21[1 * ldx21], ldx21, &V1T[1 + 1 * ldv1t], ldv1t);
            cunglq(q - 1, q - 1, q - 1, &V1T[1 + 1 * ldv1t], ldv1t,
                   &work[itauq1], &work[iorglq], lorglq, &childinfo);
        }

        cbbcsd(jobu1, jobu2, jobv1t, "N", "N", m, p, q, theta,
               &rwork[iphi], U1, ldu1, U2, ldu2, V1T, ldv1t,
               cdum, 1, &rwork[ib11d], &rwork[ib11e],
               &rwork[ib12d], &rwork[ib12e], &rwork[ib21d],
               &rwork[ib21e], &rwork[ib22d], &rwork[ib22e],
               &rwork[ibbcsd], lrwork - ibbcsd, &childinfo);

        if (q > 0 && wantu2) {
            for (i = 0; i < q; i++) {
                iwork[i] = m - p - q + i;
            }
            for (i = q; i < m - p; i++) {
                iwork[i] = i - q;
            }
            clapmt(0, m - p, m - p, U2, ldu2, iwork);
        }

    } else if (r == p) {

        cunbdb2(m, p, q, X11, ldx11, X21, ldx21, theta,
                &rwork[iphi], &work[itaup1], &work[itaup2],
                &work[itauq1], &work[iorbdb], lorbdb, &childinfo);

        if (wantu1 && p > 0) {
            U1[0] = one;
            for (j = 1; j < p; j++) {
                U1[j * ldu1] = zero_c;
                U1[j] = zero_c;
            }
            clacpy("L", p - 1, p - 1, &X11[1], ldx11, &U1[1 + 1 * ldu1], ldu1);
            cungqr(p - 1, p - 1, p - 1, &U1[1 + 1 * ldu1], ldu1, &work[itaup1],
                   &work[iorgqr], lorgqr, &childinfo);
        }
        if (wantu2 && m - p > 0) {
            clacpy("L", m - p, q, X21, ldx21, U2, ldu2);
            cungqr(m - p, m - p, q, U2, ldu2, &work[itaup2],
                   &work[iorgqr], lorgqr, &childinfo);
        }
        if (wantv1t && q > 0) {
            clacpy("U", p, q, X11, ldx11, V1T, ldv1t);
            cunglq(q, q, r, V1T, ldv1t, &work[itauq1],
                   &work[iorglq], lorglq, &childinfo);
        }

        cbbcsd(jobv1t, "N", jobu1, jobu2, "T", m, q, p, theta,
               &rwork[iphi], V1T, ldv1t, cdum, 1, U1, ldu1, U2, ldu2,
               &rwork[ib11d], &rwork[ib11e], &rwork[ib12d],
               &rwork[ib12e], &rwork[ib21d], &rwork[ib21e],
               &rwork[ib22d], &rwork[ib22e], &rwork[ibbcsd], lbbcsd,
               &childinfo);

        if (q > 0 && wantu2) {
            for (i = 0; i < q; i++) {
                iwork[i] = m - p - q + i;
            }
            for (i = q; i < m - p; i++) {
                iwork[i] = i - q;
            }
            clapmt(0, m - p, m - p, U2, ldu2, iwork);
        }

    } else if (r == m - p) {

        cunbdb3(m, p, q, X11, ldx11, X21, ldx21, theta,
                &rwork[iphi], &work[itaup1], &work[itaup2],
                &work[itauq1], &work[iorbdb], lorbdb, &childinfo);

        if (wantu1 && p > 0) {
            clacpy("L", p, q, X11, ldx11, U1, ldu1);
            cungqr(p, p, q, U1, ldu1, &work[itaup1],
                   &work[iorgqr], lorgqr, &childinfo);
        }
        if (wantu2 && m - p > 0) {
            U2[0] = one;
            for (j = 1; j < m - p; j++) {
                U2[j * ldu2] = zero_c;
                U2[j] = zero_c;
            }
            clacpy("L", m - p - 1, m - p - 1, &X21[1], ldx21, &U2[1 + 1 * ldu2], ldu2);
            cungqr(m - p - 1, m - p - 1, m - p - 1, &U2[1 + 1 * ldu2], ldu2,
                   &work[itaup2], &work[iorgqr], lorgqr, &childinfo);
        }
        if (wantv1t && q > 0) {
            clacpy("U", m - p, q, X21, ldx21, V1T, ldv1t);
            cunglq(q, q, r, V1T, ldv1t, &work[itauq1],
                   &work[iorglq], lorglq, &childinfo);
        }

        cbbcsd("N", jobv1t, jobu2, jobu1, "T", m, m - q, m - p, theta,
               &rwork[iphi], cdum, 1, V1T, ldv1t, U2, ldu2, U1, ldu1,
               &rwork[ib11d], &rwork[ib11e], &rwork[ib12d],
               &rwork[ib12e], &rwork[ib21d], &rwork[ib21e],
               &rwork[ib22d], &rwork[ib22e], &rwork[ibbcsd], lbbcsd,
               &childinfo);

        if (q > r) {
            for (i = 0; i < r; i++) {
                iwork[i] = q - r + i;
            }
            for (i = r; i < q; i++) {
                iwork[i] = i - r;
            }
            if (wantu1) {
                clapmt(0, p, q, U1, ldu1, iwork);
            }
            if (wantv1t) {
                clapmr(0, q, q, V1T, ldv1t, iwork);
            }
        }

    } else {

        cunbdb4(m, p, q, X11, ldx11, X21, ldx21, theta,
                &rwork[iphi], &work[itaup1], &work[itaup2],
                &work[itauq1], &work[iorbdb], &work[iorbdb + m],
                lorbdb - m, &childinfo);

        if (wantu2 && m - p > 0) {
            cblas_ccopy(m - p, &work[iorbdb + p], 1, U2, 1);
        }
        if (wantu1 && p > 0) {
            cblas_ccopy(p, &work[iorbdb], 1, U1, 1);
            for (j = 1; j < p; j++) {
                U1[j * ldu1] = zero_c;
            }
            clacpy("L", p - 1, m - q - 1, &X11[1], ldx11, &U1[1 + 1 * ldu1], ldu1);
            cungqr(p, p, m - q, U1, ldu1, &work[itaup1],
                   &work[iorgqr], lorgqr, &childinfo);
        }
        if (wantu2 && m - p > 0) {
            for (j = 1; j < m - p; j++) {
                U2[j * ldu2] = zero_c;
            }
            clacpy("L", m - p - 1, m - q - 1, &X21[1], ldx21, &U2[1 + 1 * ldu2], ldu2);
            cungqr(m - p, m - p, m - q, U2, ldu2, &work[itaup2],
                   &work[iorgqr], lorgqr, &childinfo);
        }
        if (wantv1t && q > 0) {
            clacpy("U", m - q, q, X21, ldx21, V1T, ldv1t);
            clacpy("U", p - (m - q), q - (m - q), &X11[(m - q) + (m - q) * ldx11], ldx11,
                   &V1T[(m - q) + (m - q) * ldv1t], ldv1t);
            clacpy("U", -p + q, q - p, &X21[(m - q) + p * ldx21], ldx21,
                   &V1T[p + p * ldv1t], ldv1t);
            cunglq(q, q, q, V1T, ldv1t, &work[itauq1],
                   &work[iorglq], lorglq, &childinfo);
        }

        cbbcsd(jobu2, jobu1, "N", jobv1t, "N", m, m - p, m - q, theta,
               &rwork[iphi], U2, ldu2, U1, ldu1, cdum, 1, V1T, ldv1t,
               &rwork[ib11d], &rwork[ib11e], &rwork[ib12d],
               &rwork[ib12e], &rwork[ib21d], &rwork[ib21e],
               &rwork[ib22d], &rwork[ib22e], &rwork[ibbcsd], lbbcsd,
               &childinfo);

        if (p > r) {
            for (i = 0; i < r; i++) {
                iwork[i] = p - r + i;
            }
            for (i = r; i < p; i++) {
                iwork[i] = i - r;
            }
            if (wantu1) {
                clapmt(0, p, p, U1, ldu1, iwork);
            }
            if (wantv1t) {
                clapmr(0, p, q, V1T, ldv1t, iwork);
            }
        }
    }
}
