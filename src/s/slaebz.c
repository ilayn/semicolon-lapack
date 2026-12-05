/**
 * @file slaebz.c
 * @brief SLAEBZ computes the number of eigenvalues of a real symmetric
 *        tridiagonal matrix which are less than or equal to a given value,
 *        and performs other tasks required by the routine SSTEBZ.
 */

#include <math.h>
#include "semicolon_lapack_single.h"

/**
 * SLAEBZ contains the iteration loops which compute and use the
 * function N(w), which is the count of eigenvalues of a symmetric
 * tridiagonal matrix T less than or equal to its argument w. It
 * performs a choice of two types of loops:
 *
 * - `ijob=1`, followed by `ijob=2`: It takes as input a list of
 *   intervals and returns a list of sufficiently small intervals whose
 *   union contains the same eigenvalues as the union of the original
 *   intervals. The input intervals are (AB(j,0),AB(j,1)],
 *   `j=0,...,minp-1`. The output interval (AB(j,0),AB(j,1)] will
 *   contain eigenvalues NAB(j,0)+1,...,NAB(j,1), where
 *   `0 <= j <= mout-1`.
 * - `ijob=3`: It performs a binary search in each input interval
 *   (AB(j,0),AB(j,1)] for a point w(j) such that N(w(j))=`nval[j]`,
 *   and uses `C[j]` as the starting point of the search. If such a w(j)
 *   is found, then on output AB(j,0)=AB(j,1)=w. If no such w(j) is
 *   found, then on output (AB(j,0),AB(j,1)] will be a small interval
 *   containing the point where N(w) jumps through `nval[j]`, unless that
 *   point lies outside the initial interval.
 *
 * Note that the intervals are in all cases half-open intervals,
 * i.e., of the form (a,b], which includes b but not a.
 *
 * To avoid overflow, the matrix should be scaled so that its largest
 * element is no greater than `overflow**(1/2) * underflow**(1/4)`
 * in absolute value. To assure the most accurate computation
 * of small eigenvalues, the matrix should be scaled to be
 * not much smaller than that, either.
 *
 * See W. Kahan "Accurate Eigenvalues of a Symmetric Tridiagonal
 * Matrix", Report CS41, Computer Science Dept., Stanford
 * University, July 21, 1966
 *
 * Note: the arguments are, in general, *not* checked for unreasonable
 * values.
 *
 * @param[in]     ijob    Specifies what is to be done:
 *                        - `ijob=1`: Compute `NAB` for the initial intervals.
 *                        - `ijob=2`: Perform bisection iteration to find
 *                          eigenvalues of T.
 *                        - `ijob=3`: Perform bisection iteration to invert
 *                          N(w), i.e., to find a point which has a specified
 *                          number of eigenvalues of T to its left.
 *                        .
 *                        Other values will cause SLAEBZ to return with
 *                        `info=-1`.
 * @param[in]     nitmax  The maximum number of "levels" of bisection to be
 *                        performed, i.e., an interval of width W will not be
 *                        made smaller than 2^(-`nitmax`) * W. If not all
 *                        intervals have converged after `nitmax` iterations,
 *                        then `info` is set to the number of non-converged
 *                        intervals.
 * @param[in]     n       The dimension n of the tridiagonal matrix T. It must
 *                        be at least 1.
 * @param[in]     mmax    The maximum number of intervals. If more than `mmax`
 *                        intervals are generated, then SLAEBZ will quit with
 *                        `info=mmax+1`.
 * @param[in]     minp    The initial number of intervals. It may not be greater
 *                        than `mmax`.
 * @param[in]     nbmin   The smallest number of intervals that should be
 *                        processed using a vector loop. If zero, then only the
 *                        scalar loop will be used.
 * @param[in]     abstol  The minimum (absolute) width of an interval. When an
 *                        interval is narrower than `abstol`, or than `reltol`
 *                        times the larger (in magnitude) endpoint, then it is
 *                        considered to be sufficiently small, i.e., converged.
 *                        This must be at least zero.
 * @param[in]     reltol  The minimum relative width of an interval. When an
 *                        interval is narrower than `abstol`, or than `reltol`
 *                        times the larger (in magnitude) endpoint, then it is
 *                        considered to be sufficiently small, i.e., converged.
 *                        Note: this should always be at least
 *                        radix*machine epsilon.
 * @param[in]     pivmin  The minimum absolute value of a "pivot" in the Sturm
 *                        sequence loop.
 *                        This must be at least `max |e(j)**2|*safe_min` and at
 *                        least safe_min, where safe_min is at least
 *                        the smallest number that can divide one without
 *                        overflow.
 * @param[in]     D       Array of dimension (`n`).
 *                        The diagonal elements of the tridiagonal matrix T.
 * @param[in]     E       Array of dimension (`n`).
 *                        The offdiagonal elements of the tridiagonal matrix T
 *                        in positions 0 through `n-2`. `E[n-1]` is arbitrary.
 * @param[in]     E2      Array of dimension (`n`).
 *                        The squares of the offdiagonal elements of the
 *                        tridiagonal matrix T. `E2[n-1]` is ignored.
 * @param[in,out] nval    Array of dimension (`minp`).
 *                        If `ijob=1` or 2, not referenced.
 *                        If `ijob=3`, the desired values of N(w). The elements
 *                        of `nval` will be reordered to correspond with the
 *                        intervals in `AB`. Thus, `nval[j]` on output will not,
 *                        in general be the same as `nval[j]` on input, but it
 *                        will correspond with the interval (AB(j,0),AB(j,1)]
 *                        on output.
 * @param[in,out] AB      Array of dimension (`mmax`, 2).
 *                        The endpoints of the intervals. AB(j,0) is a(j), the
 *                        left endpoint of the j-th interval, and AB(j,1) is
 *                        b(j), the right endpoint of the j-th interval. The
 *                        input intervals will, in general, be modified, split,
 *                        and reordered by the calculation.
 * @param[in,out] C       Array of dimension (`mmax`).
 *                        If `ijob=1`, ignored.
 *                        If `ijob=2`, workspace.
 *                        If `ijob=3`, then on input `C[j]` should be initialized
 *                        to the first search point in the binary search.
 * @param[out]    mout    If `ijob=1`, the number of eigenvalues in the intervals.
 *                        If `ijob=2` or 3, the number of intervals output.
 *                        If `ijob=3`, `mout` will equal `minp`.
 * @param[in,out] NAB     Array of dimension (`mmax`, 2).
 *                        - `ijob=1`: on output NAB(i,j) will be set to
 *                          N(AB(i,j)).
 *                        - `ijob=2`: on input, NAB(i,j) should be set. It must
 *                          satisfy the condition
 *                          N(AB(i,0)) <= NAB(i,0) <= NAB(i,1) <= N(AB(i,1)),
 *                          which means that in interval i only eigenvalues
 *                          NAB(i,0)+1,...,NAB(i,1) will be considered.
 *                          Usually, NAB(i,j)=N(AB(i,j)), from a previous call
 *                          to SLAEBZ with `ijob=1`.
 *                          On output, NAB(i,j) will contain
 *                          max(na(k),min(nb(k),N(AB(i,j)))), where k is the
 *                          index of the input interval that the output interval
 *                          (AB(j,0),AB(j,1)] came from, and na(k) and nb(k) are
 *                          the input values of NAB(k,0) and NAB(k,1).
 *                        - `ijob=3`: on output, NAB(i,j) contains N(AB(i,j)),
 *                          unless N(w) > `nval[i]` for all search points w, in
 *                          which case NAB(i,0) will not be modified, i.e., the
 *                          output value will be the same as the input value
 *                          (modulo reorderings -- see `nval` and `AB`), or
 *                          unless N(w) < `nval[i]` for all search points w, in
 *                          which case NAB(i,1) will not be modified. Normally,
 *                          `NAB` should be set to some distinctive value(s)
 *                          before SLAEBZ is called.
 * @param[out]    work    Workspace array of dimension (`mmax`).
 * @param[out]    iwork   Workspace array of dimension (`mmax`).
 * @param[out]    info
 *                        - `info=0`: All intervals converged.
 *                        - `info=1`--`mmax`: The last `info` intervals did not
 *                          converge.
 *                        - `info=mmax+1`: More than `mmax` intervals were
 *                          generated.
 *
 * @par Further Details:
 * @rst
 * This routine is intended to be called only by other LAPACK
 * routines, thus the interface is less user-friendly. It is intended
 * for two purposes:
 *
 * (a) finding eigenvalues. In this case, SLAEBZ should have one or
 *     more initial intervals set up in ``AB``, and SLAEBZ should be
 *     called with ``ijob=1``. This sets up ``NAB``, and also counts the
 *     eigenvalues. Intervals with no eigenvalues would usually be thrown
 *     out at this point. Also, if not all the eigenvalues in an interval
 *     i are desired, NAB(i,0) can be increased or NAB(i,1) decreased.
 *     For example, set NAB(i,0)=NAB(i,1)-1 to get the largest
 *     eigenvalue. SLAEBZ is then called with ``ijob=2`` and ``mmax``
 *     no smaller than the value of ``mout`` returned by the call with
 *     ``ijob=1``. After this (``ijob=2``) call, eigenvalues NAB(i,0)+1
 *     through NAB(i,1) are approximately AB(i,0) (or AB(i,1)) to the
 *     tolerance specified by ``abstol`` and ``reltol``.
 *
 * (b) finding an interval (a',b'] containing eigenvalues w(f),...,w(l).
 *     In this case, start with a Gershgorin interval (a,b). Set up
 *     ``AB`` to contain 2 search intervals, both initially (a,b). One
 *     ``nval`` element should contain f-1 and the other should contain
 *     l, while ``C`` should contain a and b, resp. NAB(i,0) should
 *     be -1 and NAB(i,1) should be ``n+1``, to flag an error if the
 *     desired interval does not lie in (a,b). SLAEBZ is then called with
 *     ``ijob=3``. On exit, if w(f-1) < w(f), then one of the
 *     intervals -- j -- will have AB(j,0)=AB(j,1) and
 *     NAB(j,0)=NAB(j,1)=f-1, while if, to the specified tolerance,
 *     w(f-k)=...=w(f+r), k > 0
 *     and r >= 0, then the interval will have N(AB(j,0))=NAB(j,0)=f-k
 *     and N(AB(j,1))=NAB(j,1)=f+r. The cases w(l) < w(l+1) and
 *     w(l-r)=...=w(l+k) are handled similarly.
 * @endrst
 */
void slaebz(const INT ijob, const INT nitmax, const INT n,
            const INT mmax, const INT minp, const INT nbmin,
            const f32 abstol, const f32 reltol, const f32 pivmin,
            const f32* restrict D,
            const f32* restrict E,
            const f32* restrict E2,
            INT* restrict nval,
            f32* restrict AB,
            f32* restrict C,
            INT* mout,
            INT* restrict NAB,
            f32* restrict work,
            INT* restrict iwork,
            INT* info)
{
    (void)E;
    const f32 HALF = 0.5f;

    INT itmp1, itmp2, j, ji, jit, kf, kfnew, kl, klnew;
    f32 tmp1, tmp2;

    /* Check for Errors */
    *info = 0;
    if (ijob < 1 || ijob > 3) {
        *info = -1;
        return;
    }

    /* Initialize NAB */
    if (ijob == 1) {
        /*
         * Compute the number of eigenvalues in the initial intervals.
         */
        *mout = 0;
        for (ji = 0; ji < minp; ji++) {
            for (INT jp = 0; jp < 2; jp++) {
                tmp1 = D[0] - AB[ji + jp * mmax];
                if (fabsf(tmp1) < pivmin)
                    tmp1 = -pivmin;
                NAB[ji + jp * mmax] = 0;
                if (tmp1 <= 0.0f)
                    NAB[ji + jp * mmax] = 1;

                for (j = 1; j < n; j++) {
                    tmp1 = D[j] - E2[j - 1] / tmp1 - AB[ji + jp * mmax];
                    if (fabsf(tmp1) < pivmin)
                        tmp1 = -pivmin;
                    if (tmp1 <= 0.0f)
                        NAB[ji + jp * mmax] = NAB[ji + jp * mmax] + 1;
                }
            }
            *mout = *mout + NAB[ji + 1 * mmax] - NAB[ji + 0 * mmax];
        }
        return;
    }

    /*
     * Initialize for loop
     *
     * KF and KL have the following meaning:
     *   Intervals 0,...,kf-1 have converged.
     *   Intervals kf,...,kl still need to be refined.
     */
    kf = 0;
    kl = minp - 1;

    /* If ijob=2, initialize C.
     * If ijob=3, use the user-supplied starting point. */
    if (ijob == 2) {
        for (ji = 0; ji < minp; ji++) {
            C[ji] = HALF * (AB[ji + 0 * mmax] + AB[ji + 1 * mmax]);
        }
    }

    /* Iteration loop */
    for (jit = 0; jit < nitmax; jit++) {

        /* Loop over intervals */
        if (kl - kf + 1 >= nbmin && nbmin > 0) {

            /*
             * Begin of Parallel Version of the loop
             */
            for (ji = kf; ji <= kl; ji++) {

                /* Compute N(c), the number of eigenvalues less than c */
                work[ji] = D[0] - C[ji];
                iwork[ji] = 0;
                if (work[ji] <= pivmin) {
                    iwork[ji] = 1;
                    work[ji] = work[ji] < -pivmin ? work[ji] : -pivmin;
                }

                for (j = 1; j < n; j++) {
                    work[ji] = D[j] - E2[j - 1] / work[ji] - C[ji];
                    if (work[ji] <= pivmin) {
                        iwork[ji] = iwork[ji] + 1;
                        work[ji] = work[ji] < -pivmin ? work[ji] : -pivmin;
                    }
                }
            }

            if (ijob <= 2) {

                /*
                 * IJOB=2: Choose all intervals containing eigenvalues.
                 */
                klnew = kl;
                for (ji = kf; ji <= kl; ji++) {

                    /* Insure that N(w) is monotone */
                    if (iwork[ji] < NAB[ji + 0 * mmax])
                        iwork[ji] = NAB[ji + 0 * mmax];
                    if (iwork[ji] > NAB[ji + 1 * mmax])
                        iwork[ji] = NAB[ji + 1 * mmax];

                    /*
                     * Update the Queue -- add intervals if both halves
                     * contain eigenvalues.
                     */
                    if (iwork[ji] == NAB[ji + 1 * mmax]) {
                        /*
                         * No eigenvalue in the upper interval:
                         * just use the lower interval.
                         */
                        AB[ji + 1 * mmax] = C[ji];

                    } else if (iwork[ji] == NAB[ji + 0 * mmax]) {
                        /*
                         * No eigenvalue in the lower interval:
                         * just use the upper interval.
                         */
                        AB[ji + 0 * mmax] = C[ji];
                    } else {
                        klnew = klnew + 1;
                        if (klnew <= mmax - 1) {
                            /*
                             * Eigenvalue in both intervals -- add upper to
                             * queue.
                             */
                            AB[klnew + 1 * mmax] = AB[ji + 1 * mmax];
                            NAB[klnew + 1 * mmax] = NAB[ji + 1 * mmax];
                            AB[klnew + 0 * mmax] = C[ji];
                            NAB[klnew + 0 * mmax] = iwork[ji];
                            AB[ji + 1 * mmax] = C[ji];
                            NAB[ji + 1 * mmax] = iwork[ji];
                        } else {
                            *info = mmax + 1;
                        }
                    }
                }
                if (*info != 0)
                    return;
                kl = klnew;
            } else {

                /*
                 * IJOB=3: Binary search. Keep only the interval containing
                 *         w s.t. N(w) = NVAL
                 */
                for (ji = kf; ji <= kl; ji++) {
                    if (iwork[ji] <= nval[ji]) {
                        AB[ji + 0 * mmax] = C[ji];
                        NAB[ji + 0 * mmax] = iwork[ji];
                    }
                    if (iwork[ji] >= nval[ji]) {
                        AB[ji + 1 * mmax] = C[ji];
                        NAB[ji + 1 * mmax] = iwork[ji];
                    }
                }
            }

        } else {

            /*
             * End of Parallel Version of the loop
             *
             * Begin of Serial Version of the loop
             */
            klnew = kl;
            for (ji = kf; ji <= kl; ji++) {

                /* Compute N(w), the number of eigenvalues less than w */
                tmp1 = C[ji];
                tmp2 = D[0] - tmp1;
                itmp1 = 0;
                if (tmp2 <= pivmin) {
                    itmp1 = 1;
                    tmp2 = tmp2 < -pivmin ? tmp2 : -pivmin;
                }

                for (j = 1; j < n; j++) {
                    tmp2 = D[j] - E2[j - 1] / tmp2 - tmp1;
                    if (tmp2 <= pivmin) {
                        itmp1 = itmp1 + 1;
                        tmp2 = tmp2 < -pivmin ? tmp2 : -pivmin;
                    }
                }

                if (ijob <= 2) {

                    /*
                     * IJOB=2: Choose all intervals containing eigenvalues.
                     *
                     * Insure that N(w) is monotone
                     */
                    {
                        INT lo = NAB[ji + 0 * mmax] > itmp1 ? NAB[ji + 0 * mmax] : itmp1;
                        itmp1 = NAB[ji + 1 * mmax] < lo ? NAB[ji + 1 * mmax] : lo;
                    }

                    /*
                     * Update the Queue -- add intervals if both halves
                     * contain eigenvalues.
                     */
                    if (itmp1 == NAB[ji + 1 * mmax]) {
                        /*
                         * No eigenvalue in the upper interval:
                         * just use the lower interval.
                         */
                        AB[ji + 1 * mmax] = tmp1;

                    } else if (itmp1 == NAB[ji + 0 * mmax]) {
                        /*
                         * No eigenvalue in the lower interval:
                         * just use the upper interval.
                         */
                        AB[ji + 0 * mmax] = tmp1;

                    } else if (klnew < mmax - 1) {
                        /*
                         * Eigenvalue in both intervals -- add upper to queue.
                         */
                        klnew = klnew + 1;
                        AB[klnew + 1 * mmax] = AB[ji + 1 * mmax];
                        NAB[klnew + 1 * mmax] = NAB[ji + 1 * mmax];
                        AB[klnew + 0 * mmax] = tmp1;
                        NAB[klnew + 0 * mmax] = itmp1;
                        AB[ji + 1 * mmax] = tmp1;
                        NAB[ji + 1 * mmax] = itmp1;
                    } else {
                        *info = mmax + 1;
                        return;
                    }
                } else {

                    /*
                     * IJOB=3: Binary search. Keep only the interval
                     *         containing w s.t. N(w) = NVAL
                     */
                    if (itmp1 <= nval[ji]) {
                        AB[ji + 0 * mmax] = tmp1;
                        NAB[ji + 0 * mmax] = itmp1;
                    }
                    if (itmp1 >= nval[ji]) {
                        AB[ji + 1 * mmax] = tmp1;
                        NAB[ji + 1 * mmax] = itmp1;
                    }
                }
            }
            kl = klnew;

        }

        /*
         * Check for convergence
         */
        kfnew = kf;
        for (ji = kf; ji <= kl; ji++) {
            tmp1 = fabsf(AB[ji + 1 * mmax] - AB[ji + 0 * mmax]);
            tmp2 = fabsf(AB[ji + 1 * mmax]);
            {
                f32 atmp = fabsf(AB[ji + 0 * mmax]);
                tmp2 = (tmp2 > atmp) ? tmp2 : atmp;
            }
            {
                f32 thresh = abstol > pivmin ? abstol : pivmin;
                f32 rthresh = reltol * tmp2;
                thresh = (thresh > rthresh) ? thresh : rthresh;

                if (tmp1 < thresh || NAB[ji + 0 * mmax] >= NAB[ji + 1 * mmax]) {
                    /*
                     * Converged -- Swap with position kfnew,
                     *              then increment kfnew
                     */
                    if (ji > kfnew) {
                        tmp1 = AB[ji + 0 * mmax];
                        tmp2 = AB[ji + 1 * mmax];
                        itmp1 = NAB[ji + 0 * mmax];
                        itmp2 = NAB[ji + 1 * mmax];
                        AB[ji + 0 * mmax] = AB[kfnew + 0 * mmax];
                        AB[ji + 1 * mmax] = AB[kfnew + 1 * mmax];
                        NAB[ji + 0 * mmax] = NAB[kfnew + 0 * mmax];
                        NAB[ji + 1 * mmax] = NAB[kfnew + 1 * mmax];
                        AB[kfnew + 0 * mmax] = tmp1;
                        AB[kfnew + 1 * mmax] = tmp2;
                        NAB[kfnew + 0 * mmax] = itmp1;
                        NAB[kfnew + 1 * mmax] = itmp2;
                        if (ijob == 3) {
                            itmp1 = nval[ji];
                            nval[ji] = nval[kfnew];
                            nval[kfnew] = itmp1;
                        }
                    }
                    kfnew = kfnew + 1;
                }
            }
        }
        kf = kfnew;

        /* Choose Midpoints */
        for (ji = kf; ji <= kl; ji++) {
            C[ji] = HALF * (AB[ji + 0 * mmax] + AB[ji + 1 * mmax]);
        }

        /* If no more intervals to refine, quit. */
        if (kf > kl)
            break;
    }

    /* Converged */
    *info = (kl + 1 - kf) > 0 ? (kl + 1 - kf) : 0;
    *mout = kl + 1;
}
