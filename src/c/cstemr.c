/**
 * @file cstemr.c
 * @brief CSTEMR computes selected eigenvalues and, optionally, eigenvectors
 *        of a real symmetric tridiagonal matrix T using the Relatively Robust
 *        Representations.
 */

#include <math.h>
#include <stdlib.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CSTEMR computes selected eigenvalues and, optionally, eigenvectors
 * of a real symmetric tridiagonal matrix T. Any such unreduced matrix has
 * a well defined set of pairwise different real eigenvalues, the corresponding
 * real eigenvectors are pairwise orthogonal.
 *
 * The spectrum may be computed either completely or partially by specifying
 * either an interval (`vl`,`vu`] or a range of indices `il:iu` for the desired
 * eigenvalues.
 *
 * Depending on the number of desired eigenvalues, these are computed either
 * by bisection or the dqds algorithm. Numerically orthogonal eigenvectors are
 * computed by the use of various suitable L D L^T factorizations near clusters
 * of close eigenvalues (referred to as RRRs, Relatively Robust
 * Representations). An informal sketch of the algorithm follows.
 *
 * For each unreduced block (submatrix) of T,
 * @rst
 * .. code-block:: text
 *
 *     (a) Compute T - sigma I  = L D L^T, so that L and D
 *         define all the wanted eigenvalues to high relative accuracy.
 *         This means that small relative changes in the entries of D and L
 *         cause only small relative changes in the eigenvalues and
 *         eigenvectors. The standard (unfactored) representation of the
 *         tridiagonal matrix T does not have this property in general.
 *     (b) Compute the eigenvalues to suitable accuracy.
 *         If the eigenvectors are desired, the algorithm attains full
 *         accuracy of the computed eigenvalues only right before
 *         the corresponding vectors have to be computed, see steps c) and d).
 *     (c) For each cluster of close eigenvalues, select a new
 *         shift close to the cluster, find a new factorization, and refine
 *         the shifted eigenvalues to suitable accuracy.
 *     (d) For each eigenvalue with a large enough relative separation compute
 *         the corresponding eigenvector by forming a rank revealing twisted
 *         factorization. Go back to (c) for any clusters that remain.
 * @endrst
 *
 * For more details, see:
 * - Inderjit S. Dhillon and Beresford N. Parlett: "Multiple representations
 *   to compute orthogonal eigenvectors of symmetric tridiagonal matrices,"
 *   Linear Algebra and its Applications, 387(1), pp. 1-28, August 2004.
 * - Inderjit Dhillon and Beresford Parlett: "Orthogonal Eigenvectors and
 *   Relative Gaps," SIAM Journal on Matrix Analysis and Applications, Vol. 25,
 *   2004. Also LAPACK Working Note 154.
 * - Inderjit Dhillon: "A new O(n^2) algorithm for the symmetric
 *   tridiagonal eigenvalue/eigenvector problem",
 *   Computer Science Division Technical Report No. UCB/CSD-97-971,
 *   UC Berkeley, May 1997.
 *
 * @param[in]     jobz
 *                        - `'N'`: Compute eigenvalues only;
 *                        - `'V'`: Compute eigenvalues and eigenvectors.
 * @param[in]     range
 *                        - `'A'`: all eigenvalues will be found.
 *                        - `'V'`: all eigenvalues in the half-open interval (`vl`,`vu`]
 *                          will be found.
 *                        - `'I'`: the `il`-th through `iu`-th eigenvalues will be found.
 * @param[in]     n       The order of the matrix. `n>=0`.
 * @param[in,out] D       Array of dimension (`n`).
 *                        On entry, the `n` diagonal elements of the tridiagonal matrix
 *                        T. On exit, `D` is overwritten.
 * @param[in,out] E       Array of dimension (`n`).
 *                        On entry, the (`n-1`) subdiagonal elements of the tridiagonal
 *                        matrix T in elements 0 to `n-2` of `E`. `E[n-1]` need not be set on
 *                        input, but is used internally as workspace.
 *                        On exit, `E` is overwritten.
 * @param[in]     vl      If `range='V'`, the lower bound of the interval to
 *                        be searched for eigenvalues. `vl<vu`.
 *                        Not referenced if `range='A'` or `'I'`.
 * @param[in]     vu      If `range='V'`, the upper bound of the interval to
 *                        be searched for eigenvalues. `vl<vu`.
 *                        Not referenced if `range='A'` or `'I'`.
 * @param[in]     il      If `range='I'`, the index of the
 *                        smallest eigenvalue to be returned.
 *                        `0<=il<=iu<=n-1`, if `n>0`.
 *                        Not referenced if `range='A'` or `'V'`.
 * @param[in]     iu      If `range='I'`, the index of the
 *                        largest eigenvalue to be returned.
 *                        `0<=il<=iu<=n-1`, if `n>0`.
 *                        Not referenced if `range='A'` or `'V'`.
 * @param[out]    m       The total number of eigenvalues found. `0<=m<=n`.
 *                        If `range='A'`, `m=n`, and if `range='I'`, `m=iu-il+1`.
 * @param[out]    W       Array of dimension (`n`).
 *                        The first `m` elements contain the selected eigenvalues in
 *                        ascending order.
 * @param[out]    Z       Array of dimension (`ldz`, `max(1,m)`).
 *                        If `jobz='V'`, and if `info=0`, then the first `m` columns of `Z`
 *                        contain the orthonormal eigenvectors of the matrix T
 *                        corresponding to the selected eigenvalues, with column `i`
 *                        of `Z` holding the eigenvector associated with `W[i]`.
 *                        If `jobz='N'`, then `Z` is not referenced.
 *                        Note: the user must ensure that at least `max(1,m)` columns are
 *                        supplied in the array `Z`; if `range='V'`, the exact value of `m`
 *                        is not known in advance and can be computed with a workspace
 *                        query by setting `nzc=-1`, see below.
 * @param[in]     ldz     The leading dimension of the array `Z`. `ldz>=1`, and if
 *                        `jobz='V'`, then `ldz>=max(1,n)`.
 * @param[in]     nzc     The number of eigenvectors to be held in the array `Z`.
 *                        If `range='A'`, then `nzc>=max(1,n)`.
 *                        If `range='V'`, then `nzc` >= the number of eigenvalues in (`vl`,`vu`].
 *                        If `range='I'`, then `nzc>=iu-il+1`.
 *                        If `nzc=-1`, then a workspace query is assumed; the
 *                        routine calculates the number of columns of the array `Z` that
 *                        are needed to hold the eigenvectors.
 *                        This value is returned as the first entry of the `Z` array, and
 *                        no error message related to `nzc` is issued by XERBLA.
 * @param[out]    isuppz  Array of dimension (`2*max(1,m)`).
 *                        The support of the eigenvectors in `Z`, i.e., the indices
 *                        indicating the nonzero elements in `Z`. Computed eigenvector `i`
 *                        is nonzero only in elements `isuppz[2*i]` through
 *                        `isuppz[2*i+1]`. This is relevant in the case when the matrix
 *                        is split. `isuppz` is only accessed when `jobz` is `'V'` and `n>0`.
 * @param[in,out] tryrac  If `tryrac` is nonzero, indicates that the code should check whether
 *                        the tridiagonal matrix defines its eigenvalues to high relative
 *                        accuracy. If so, the code uses relative-accuracy preserving
 *                        algorithms that might be (a bit) slower depending on the matrix.
 *                        If the matrix does not define its eigenvalues to high relative
 *                        accuracy, the code can use possibly faster algorithms.
 *                        If `tryrac` is zero, the code is not required to guarantee
 *                        relatively accurate eigenvalues and can use the fastest possible
 *                        techniques.
 *                        On exit, a nonzero `tryrac` will be set to zero if the matrix
 *                        does not define its eigenvalues to high relative accuracy.
 * @param[out]    work    Array of dimension (`lwork`).
 *                        On exit, if `info=0`, `work[0]` returns the optimal
 *                        (and minimal) `lwork`.
 * @param[in]     lwork   The dimension of the array `work`. `lwork>=max(1,18*n)`
 *                        if `jobz='V'`, and `lwork>=max(1,12*n)` if `jobz='N'`.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` array, returns
 *                        this value as the first entry of the `work` array, and no error
 *                        message related to `lwork` is issued by XERBLA.
 * @param[out]    iwork   Array of dimension (`liwork`).
 *                        On exit, if `info=0`, `iwork[0]` returns the optimal `liwork`.
 * @param[in]     liwork  The dimension of the array `iwork`. `liwork>=max(1,10*n)`
 *                        if the eigenvectors are desired, and `liwork>=max(1,8*n)`
 *                        if only the eigenvalues are to be computed.
 *                        If `liwork=-1`, then a workspace query is assumed; the
 *                        routine only calculates the optimal size of the `iwork` array,
 *                        returns this value as the first entry of the `iwork` array, and
 *                        no error message related to `liwork` is issued by XERBLA.
 * @param[out]    info
 *                        - `info=0`: successful exit
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                        - `info>0`: if `info=1X`, internal error in SLARRE,
 *                          if `info=2X`, internal error in CLARRV,
 *                          if `info=3X`, internal error in SLARRJ.
 *                          Here, the digit `X = abs(iinfo) < 10`, where `iinfo` is
 *                          the nonzero error code returned by SLARRE, CLARRV
 *                          or SLARRJ, respectively.
 *
 * @par Further Details:
 * @rst
 * 1. CSTEMR works only on machines which follow IEEE-754
 *    floating-point standard in their handling of infinities and NaNs.
 *    This permits the use of efficient inner loops avoiding a check for
 *    zero divisors.
 *
 * 2. LAPACK routines can be used to reduce a complex Hermitian matrix to
 *    real symmetric tridiagonal form.
 *
 *    (Any complex Hermitian tridiagonal matrix has real values on its diagonal
 *    and potentially complex numbers on its off-diagonals. By applying a
 *    similarity transform with an appropriate diagonal matrix
 *    ``diag(1,e^{i \phi_1}, ... , e^{i \phi_{n-1}})``, the complex Hermitian
 *    matrix can be transformed into a real symmetric matrix and complex
 *    arithmetic can be entirely avoided.)
 *
 *    While the eigenvectors of the real symmetric tridiagonal matrix are real,
 *    the eigenvectors of original complex Hermitian matrix have complex entries
 *    in general.
 *    Since LAPACK drivers overwrite the matrix data with the eigenvectors,
 *    CSTEMR accepts complex workspace to facilitate interoperability
 *    with CUNMTR or CUPMTR.
 * @endrst
 */
void cstemr(const char* jobz, const char* range, const INT n,
            f32* D, f32* E, const f32 vl, const f32 vu,
            const INT il, const INT iu, INT* m, f32* W,
            c64* Z, const INT ldz, const INT nzc, INT* isuppz,
            INT* tryrac, f32* work, const INT lwork,
            INT* iwork, const INT liwork, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 FOUR = 4.0f;
    const f32 MINRGP = 3.0e-3f;

    INT wantz, alleig, valeig, indeig, lquery, zquery, laeswap;
    INT i, ibegin, iend, ifirst, iil, iindbl, iindw;
    INT iindwk, iinfo, iinspl, iiu, ilast, in, indd;
    INT inde2, inderr, indgp, indgrs, indwrk, itmp, itmp2;
    INT j, jblk, jj, liwmin, lwmin, nsplit, nzcmin, offset, wbegin, wend;
    f32 bignum, cs, eps, pivmin, r1 = 0.0f, r2 = 0.0f, rmax, rmin;
    f32 rtol1, rtol2, safmin, scale, smlnum, sn;
    f32 thresh, tmp, tnrm, wl, wu;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    alleig = (range[0] == 'A' || range[0] == 'a');
    valeig = (range[0] == 'V' || range[0] == 'v');
    indeig = (range[0] == 'I' || range[0] == 'i');

    lquery = (lwork == -1 || liwork == -1);
    zquery = (nzc == -1);
    laeswap = 0;

    /* SSTEMR needs WORK of size 6*N, IWORK of size 3*N.
       In addition, SLARRE needs WORK of size 6*N, IWORK of size 5*N.
       Furthermore, CLARRV needs WORK of size 12*N, IWORK of size 7*N. */
    if (wantz) {
        lwmin = 18 * n;
        liwmin = 10 * n;
    } else {
        lwmin = 12 * n;
        liwmin = 8 * n;
    }

    wl = ZERO;
    wu = ZERO;
    iil = 0;
    iiu = 0;
    nsplit = 0;

    if (valeig) {
        wl = vl;
        wu = vu;
    } else if (indeig) {
        iil = il;
        iiu = iu;
    }

    *info = 0;
    if (!(wantz || jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -1;
    } else if (!(alleig || valeig || indeig)) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (valeig && n > 0 && wu <= wl) {
        *info = -7;
    } else if (indeig && (iil < 0 || iil >= n)) {
        *info = -8;
    } else if (indeig && (iiu < iil || iiu >= n)) {
        *info = -9;
    } else if (ldz < 1 || (wantz && ldz < n)) {
        *info = -13;
    } else if (lwork < lwmin && !lquery) {
        *info = -17;
    } else if (liwork < liwmin && !lquery) {
        *info = -19;
    }

    /* Get machine constants. */
    safmin = slamch("S");
    eps = slamch("P");
    smlnum = safmin / eps;
    bignum = ONE / smlnum;
    rmin = sqrtf(smlnum);
    rmax = (sqrtf(bignum) < ONE / sqrtf(sqrtf(safmin))) ? sqrtf(bignum) : ONE / sqrtf(sqrtf(safmin));

    if (*info == 0) {
        work[0] = sroundup_lwork(lwmin);
        iwork[0] = liwmin;

        if (wantz && alleig) {
            nzcmin = n;
        } else if (wantz && valeig) {
            slarrc("T", n, vl, vu, D, E, safmin, &nzcmin, &itmp, &itmp2, info);
        } else if (wantz && indeig) {
            nzcmin = iiu - iil + 1;
        } else {
            nzcmin = 0;
        }
        if (zquery && *info == 0) {
            Z[0] = (c64)nzcmin;
        } else if (nzc < nzcmin && !zquery) {
            *info = -14;
        }
    }

    if (*info != 0) {
        xerbla("CSTEMR", -(*info));
        return;
    } else if (lquery || zquery) {
        return;
    }

    /* Handle N = 0, 1, and 2 cases immediately */
    *m = 0;
    if (n == 0) return;

    if (n == 1) {
        if (alleig || indeig) {
            *m = 1;
            W[0] = D[0];
        } else {
            if (wl < D[0] && wu >= D[0]) {
                *m = 1;
                W[0] = D[0];
            }
        }
        if (wantz && !zquery) {
            Z[0] = ONE;
            isuppz[0] = 0;
            isuppz[1] = 0;
        }
        return;
    }

    if (n == 2) {
        if (!wantz) {
            slae2(D[0], E[0], D[1], &r1, &r2);
        } else if (wantz && !zquery) {
            slaev2(D[0], E[0], D[1], &r1, &r2, &cs, &sn);
        }
        /* SLAE2 and SLAEV2 outputs satisfy |R1| >= |R2|. However,
           the following code requires R1 >= R2. Hence, we correct
           the order of R1, R2, CS, SN if R1 < R2 before further processing. */
        if (r1 < r2) {
            E[1] = r1;
            r1 = r2;
            r2 = E[1];
            laeswap = 1;
        }
        if (alleig ||
            (valeig && r2 > wl && r2 <= wu) ||
            (indeig && iil == 0)) {
            (*m)++;
            W[*m - 1] = r2;
            if (wantz && !zquery) {
                if (laeswap) {
                    Z[0 + (*m - 1) * ldz] = cs;
                    Z[1 + (*m - 1) * ldz] = sn;
                } else {
                    Z[0 + (*m - 1) * ldz] = -sn;
                    Z[1 + (*m - 1) * ldz] = cs;
                }
                /* Note: At most one of SN and CS can be zero. */
                if (sn != ZERO) {
                    if (cs != ZERO) {
                        isuppz[2 * (*m) - 2] = 0;
                        isuppz[2 * (*m) - 1] = 1;
                    } else {
                        isuppz[2 * (*m) - 2] = 0;
                        isuppz[2 * (*m) - 1] = 0;
                    }
                } else {
                    isuppz[2 * (*m) - 2] = 1;
                    isuppz[2 * (*m) - 1] = 1;
                }
            }
        }
        if (alleig ||
            (valeig && r1 > wl && r1 <= wu) ||
            (indeig && iiu == 1)) {
            (*m)++;
            W[*m - 1] = r1;
            if (wantz && !zquery) {
                if (laeswap) {
                    Z[0 + (*m - 1) * ldz] = -sn;
                    Z[1 + (*m - 1) * ldz] = cs;
                } else {
                    Z[0 + (*m - 1) * ldz] = cs;
                    Z[1 + (*m - 1) * ldz] = sn;
                }
                if (sn != ZERO) {
                    if (cs != ZERO) {
                        isuppz[2 * (*m) - 2] = 0;
                        isuppz[2 * (*m) - 1] = 1;
                    } else {
                        isuppz[2 * (*m) - 2] = 0;
                        isuppz[2 * (*m) - 1] = 0;
                    }
                } else {
                    isuppz[2 * (*m) - 2] = 1;
                    isuppz[2 * (*m) - 1] = 1;
                }
            }
        }

    } else {

        /* Continue with general N */

        indgrs = 0;
        inderr = 2 * n;
        indgp = 3 * n;
        indd = 4 * n;
        inde2 = 5 * n;
        indwrk = 6 * n;

        iinspl = 0;
        iindbl = n;
        iindw = 2 * n;
        iindwk = 3 * n;

        /* Scale matrix to allowable range, if necessary. */
        scale = ONE;
        tnrm = slanst("M", n, D, E);
        if (tnrm > ZERO && tnrm < rmin) {
            scale = rmin / tnrm;
        } else if (tnrm > rmax) {
            scale = rmax / tnrm;
            /* An infinite matrix would be scaled to zero; leave it
               unscaled so that SLARRE reports it. */
            if (scale == ZERO) scale = ONE;
        }
        if (scale != ONE) {
            cblas_sscal(n, scale, D, 1);
            cblas_sscal(n - 1, scale, E, 1);
            tnrm *= scale;
            if (valeig) {
                /* If eigenvalues in interval have to be found,
                   scale (WL, WU] accordingly */
                wl *= scale;
                wu *= scale;
            }
        }

        /* Compute the desired eigenvalues of the tridiagonal after splitting
           into smaller subblocks if the corresponding off-diagonal elements
           are small
           THRESH is the splitting parameter for SLARRE
           A negative THRESH forces the old splitting criterion based on the
           size of the off-diagonal. A positive THRESH switches to splitting
           which preserves relative accuracy. */

        if (*tryrac) {
            /* Test whether the matrix warrants the more expensive relative approach. */
            slarrr(n, D, E, &iinfo);
        } else {
            /* The user does not care about relative accurately eigenvalues */
            iinfo = -1;
        }
        /* Set the splitting criterion */
        if (iinfo == 0) {
            thresh = eps;
        } else {
            thresh = -eps;
            /* relative accuracy is desired but T does not guarantee it */
            *tryrac = 0;
        }

        if (*tryrac) {
            /* Copy original diagonal, needed to guarantee relative accuracy */
            cblas_scopy(n, D, 1, &work[indd], 1);
        }
        /* Store the squares of the offdiagonal values of T */
        for (j = 0; j < n - 1; j++) {
            work[inde2 + j] = E[j] * E[j];
        }

        /* Set the tolerance parameters for bisection */
        if (!wantz) {
            /* SLARRE computes the eigenvalues to full precision. */
            rtol1 = FOUR * eps;
            rtol2 = FOUR * eps;
        } else {
            /* SLARRE computes the eigenvalues to less than full precision.
               CLARRV will refine the eigenvalue approximations, and we can
               need less accurate initial bisection in SLARRE. */
            rtol1 = (sqrtf(eps) * 5.0e-2f > FOUR * eps) ? sqrtf(eps) * 5.0e-2f : FOUR * eps;
            rtol2 = (sqrtf(eps) * 5.0e-3f > FOUR * eps) ? sqrtf(eps) * 5.0e-3f : FOUR * eps;
        }
        slarre(range, n, &wl, &wu, iil, iiu, D, E,
               &work[inde2], rtol1, rtol2, thresh, &nsplit,
               &iwork[iinspl], m, W, &work[inderr],
               &work[indgp], &iwork[iindbl],
               &iwork[iindw], &work[indgrs], &pivmin,
               &work[indwrk], &iwork[iindwk], &iinfo);
        if (iinfo != 0) {
            *info = 10 + abs(iinfo);
            return;
        }
        /* Note that if RANGE != 'V', SLARRE computes bounds on the desired
           part of the spectrum. All desired eigenvalues are contained in
           (WL,WU] */

        if (wantz) {

            /* Compute the desired eigenvectors corresponding to the computed
               eigenvalues */
            clarrv(n, wl, wu, D, E,
                   pivmin, &iwork[iinspl], *m,
                   0, *m - 1, MINRGP, rtol1, rtol2,
                   W, &work[inderr], &work[indgp], &iwork[iindbl],
                   &iwork[iindw], &work[indgrs], Z, ldz,
                   isuppz, &work[indwrk], &iwork[iindwk], &iinfo);
            if (iinfo != 0) {
                *info = 20 + abs(iinfo);
                return;
            }
        } else {
            /* SLARRE computes eigenvalues of the (shifted) root representation
               CLARRV returns the eigenvalues of the unshifted matrix.
               However, if the eigenvectors are not desired by the user, we need
               to apply the corresponding shifts from SLARRE to obtain the
               eigenvalues of the original matrix. */
            for (j = 0; j < *m; j++) {
                itmp = iwork[iindbl + j];
                W[j] += E[iwork[iinspl + itmp]];
            }
        }

        if (*tryrac) {
            /* Refine computed eigenvalues so that they are relatively accurate
               with respect to the original matrix T. */
            ibegin = 0;
            wbegin = 0;
            for (jblk = 0; jblk <= iwork[iindbl + *m - 1]; jblk++) {
                iend = iwork[iinspl + jblk];
                in = iend - ibegin + 1;
                wend = wbegin - 1;
                /* check if any eigenvalues have to be refined in this block */
                while (wend < *m - 1) {
                    if (iwork[iindbl + wend + 1] == jblk) {
                        wend++;
                    } else {
                        break;
                    }
                }
                if (wend < wbegin) {
                    ibegin = iend + 1;
                    continue;
                }

                offset = iwork[iindw + wbegin];
                ifirst = iwork[iindw + wbegin];
                ilast = iwork[iindw + wend];
                rtol2 = FOUR * eps;
                slarrj(in,
                       &work[indd + ibegin], &work[inde2 + ibegin],
                       ifirst, ilast, rtol2, offset, &W[wbegin],
                       &work[inderr + wbegin],
                       &work[indwrk], &iwork[iindwk], pivmin,
                       tnrm, &iinfo);
                if (iinfo != 0) {
                    *info = 30 + abs(iinfo);
                    return;
                }
                ibegin = iend + 1;
                wbegin = wend + 1;
            }
        }

        /* If matrix was scaled, then rescale eigenvalues appropriately. */
        if (scale != ONE) {
            cblas_sscal(*m, ONE / scale, W, 1);
        }
    }

    /* If eigenvalues are not in increasing order, then sort them,
       possibly along with eigenvectors. */
    if (nsplit > 1 || n == 2) {
        if (!wantz) {
            slasrt("I", *m, W, &iinfo);
            if (iinfo != 0) {
                *info = 3;
                return;
            }
        } else {
            for (j = 0; j < *m - 1; j++) {
                i = -1;
                tmp = W[j];
                for (jj = j + 1; jj < *m; jj++) {
                    if (W[jj] < tmp) {
                        i = jj;
                        tmp = W[jj];
                    }
                }
                if (i != -1) {
                    W[i] = W[j];
                    W[j] = tmp;
                    if (wantz) {
                        cblas_cswap(n, &Z[i * ldz], 1, &Z[j * ldz], 1);
                        itmp = isuppz[2 * i];
                        isuppz[2 * i] = isuppz[2 * j];
                        isuppz[2 * j] = itmp;
                        itmp = isuppz[2 * i + 1];
                        isuppz[2 * i + 1] = isuppz[2 * j + 1];
                        isuppz[2 * j + 1] = itmp;
                    }
                }
            }
        }
    }

    work[0] = sroundup_lwork(lwmin);
    iwork[0] = liwmin;
}
