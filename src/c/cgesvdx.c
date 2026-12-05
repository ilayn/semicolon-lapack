/**
 * @file cgesvdx.c
 * @brief CGESVDX computes the singular value decomposition (SVD) of a complex
 *        M-by-N matrix, optionally computing a subset of singular values/vectors.
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"

static const f32 ZERO = 0.0f;
static const f32 ONE = 1.0f;
static const c64 CZERO = CMPLXF(0.0f, 0.0f);

/**
 * CGESVDX computes the singular value decomposition (SVD) of a complex
 * `m`-by-`n` matrix `A`, optionally computing the left and/or right singular
 * vectors. The SVD is written
 * @rst
 * .. code-block:: text
 *
 *     A = U * SIGMA * transpose(V)
 * @endrst
 * where SIGMA is an `m`-by-`n` matrix which is zero except for its
 * `min(m,n)` diagonal elements, U is an `m`-by-`m` unitary matrix, and
 * V is an `n`-by-`n` unitary matrix. The diagonal elements of SIGMA
 * are the singular values of `A`; they are real and non-negative, and
 * are returned in descending order. The first `min(m,n)` columns of
 * U and V are the left and right singular vectors of `A`.
 *
 * CGESVDX uses an eigenvalue problem for obtaining the SVD, which
 * allows for the computation of a subset of singular values and
 * vectors. See SBDSVDX for details.
 *
 * Note that the routine returns `V**T`, not V.
 *
 * @param[in]     jobu    Specifies options for computing all or part of the matrix U:
 *                        - `'V'`: the first `min(m,n)` columns of U (the left singular
 *                          vectors) or as specified by `range` are returned in
 *                          the array `U`;
 *                        - `'N'`: no columns of U (no left singular vectors) are
 *                          computed.
 * @param[in]     jobvt   Specifies options for computing all or part of the matrix
 *                        `V**T`:
 *                        - `'V'`: the first `min(m,n)` rows of `V**T` (the right singular
 *                          vectors) or as specified by `range` are returned in
 *                          the array `VT`;
 *                        - `'N'`: no rows of `V**T` (no right singular vectors) are
 *                          computed.
 * @param[in]     range
 *                        - `'A'`: all singular values will be found.
 *                        - `'V'`: all singular values in the half-open interval
 *                          [`vl`,`vu`) will be found.
 *                        - `'I'`: the il-th through iu-th singular values will be found.
 * @param[in]     m       The number of rows of the input matrix `A`. `m>=0`.
 * @param[in]     n       The number of columns of the input matrix `A`. `n>=0`.
 * @param[in,out] A       Array of dimension `(lda,n)`.
 *                        On entry, the `m`-by-`n` matrix `A`.
 *                        On exit, the contents of `A` are destroyed.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in]     vl      If `range='V'`, the lower bound of the interval to
 *                        be searched for singular values. `vu>vl`.
 *                        Not referenced if `range='A'` or `'I'`.
 * @param[in]     vu      If `range='V'`, the upper bound of the interval to
 *                        be searched for singular values. `vu>vl`.
 *                        Not referenced if `range='A'` or `'I'`.
 * @param[in]     il      If `range='I'`, the index of the
 *                        smallest singular value to be returned.
 *                        `0<=il<=iu<=min(m,n)-1`, if `min(m,n)>0`.
 *                        Not referenced if `range='A'` or `'V'`.
 * @param[in]     iu      If `range='I'`, the index of the
 *                        largest singular value to be returned.
 *                        `0<=il<=iu<=min(m,n)-1`, if `min(m,n)>0`.
 *                        Not referenced if `range='A'` or `'V'`.
 * @param[out]    ns      The total number of singular values found,
 *                        `0<=ns<=min(m,n)`.
 *                        If `range='A'`, `ns=min(m,n)`; if `range='I'`, `ns=iu-il+1`.
 * @param[out]    S       Array of dimension `2*min(m,n)`.
 *                        The singular values of `A`, sorted so that `S[i]>=S[i+1]`.
 *                        With `range='V'` and `vl=0`, up to `2*min(m,n)` entries are
 *                        written, because each zero singular value is counted twice.
 * @param[out]    U       Array of dimension `(ldu,UCOL)`.
 *                        If `jobu='V'`, `U` contains columns of U (the left singular
 *                        vectors, stored columnwise) as specified by `range`; if
 *                        `jobu='N'`, `U` is not referenced.
 *                        Note: The user must ensure that `UCOL>=ns`; if `range='V'`,
 *                        the exact value of `ns` is not known in advance and an upper
 *                        bound must be used.
 * @param[in]     ldu     The leading dimension of the array `U`. `ldu>=1`; if
 *                        `jobu='V'`, `ldu>=m`.
 * @param[out]    VT      Array of dimension `(ldvt,n)`.
 *                        If `jobvt='V'`, `VT` contains the rows of `V**T` (the right singular
 *                        vectors, stored rowwise) as specified by `range`; if `jobvt='N'`,
 *                        `VT` is not referenced.
 *                        Note: The user must ensure that `ldvt>=ns`; if `range='V'`,
 *                        the exact value of `ns` is not known in advance and an upper
 *                        bound must be used.
 * @param[in]     ldvt    The leading dimension of the array `VT`. `ldvt>=1`; if
 *                        `jobvt='V'`, `ldvt>=ns` (see above).
 * @param[out]    work    Array of dimension `max(1,lwork)`.
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`;
 * @param[in]     lwork   The dimension of the array `work`.
 *                        @rst
 *                        ``lwork >= max(1, min(m,n)*(min(m,n)+4))`` for the paths (see
 *                        comments inside the code):
 *
 *                        - PATH 1  (m much larger than n)
 *                        - PATH 1t (n much larger than m)
 *
 *                        ``lwork >= max(1, min(m,n)*2+max(m,n))`` for the other paths.
 *                        @endrst
 *                        For good performance, `lwork` should generally be larger.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` array, returns
 *                        this value as the first entry of the `work` array, and no error
 *                        message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork   Array of dimension `max(1,lrwork)`.
 *                        `lrwork>=min(m,n)*(min(m,n)*2+15*min(m,n))`.
 * @param[out]    iwork   Array of dimension `12*min(m,n)`.
 *                        If `info=0`, the first `ns` elements of `iwork` are -1. If `info>0`,
 *                        then `iwork` contains the indices of the eigenvectors that failed
 *                        to converge in SBDSVDX/SSTEVX.
 * @param[out]    info
 *                        - `info=0`: successful exit
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                        - `info>0`: if `info=i`, then i eigenvectors failed to converge
 *                          in SBDSVDX/SSTEVX.
 *                          If `info=2*min(m,n)+1`, an internal error occurred in
 *                          SBDSVDX.
 */
void cgesvdx(const char* jobu, const char* jobvt, const char* range,
             const INT m, const INT n, c64* restrict A, const INT lda,
             const f32 vl, const f32 vu, const INT il, const INT iu,
             INT* ns, f32* restrict S, c64* restrict U,
             const INT ldu, c64* restrict VT, const INT ldvt,
             c64* restrict work, const INT lwork,
             f32* restrict rwork, INT* restrict iwork, INT* info)
{
    INT alls, inds, lquery, vals, wantu, wantvt;
    INT i, id, ie, ierr, ilqf, iltgk, iutgk, iqrf, iscl, itau, itaup, itauq;
    INT itemp, itempr, itgkz, j, k, maxwrk, minmn, minwrk, mnthr = 0;
    f32 anrm, bignum, eps, smlnum;
    char jobz, rngtgk;
    f32 dum[1];

    /* Test the input parameters */
    *ns = 0;
    *info = 0;
    lquery = (lwork == -1);
    minmn = (m < n) ? m : n;

    wantu = (jobu[0] == 'V' || jobu[0] == 'v');
    wantvt = (jobvt[0] == 'V' || jobvt[0] == 'v');
    if (wantu || wantvt) {
        jobz = 'V';
    } else {
        jobz = 'N';
    }
    alls = (range[0] == 'A' || range[0] == 'a');
    vals = (range[0] == 'V' || range[0] == 'v');
    inds = (range[0] == 'I' || range[0] == 'i');

    *info = 0;
    if (!(jobu[0] == 'V' || jobu[0] == 'v') &&
        !(jobu[0] == 'N' || jobu[0] == 'n')) {
        *info = -1;
    } else if (!(jobvt[0] == 'V' || jobvt[0] == 'v') &&
               !(jobvt[0] == 'N' || jobvt[0] == 'n')) {
        *info = -2;
    } else if (!alls && !vals && !inds) {
        *info = -3;
    } else if (m < 0) {
        *info = -4;
    } else if (n < 0) {
        *info = -5;
    } else if (m > lda) {
        *info = -7;
    } else if (minmn > 0) {
        if (vals) {
            if (vl < ZERO) {
                *info = -8;
            } else if (vu <= vl) {
                *info = -9;
            }
        } else if (inds) {
            if (il < 0 || il > (0 > minmn - 1 ? 0 : minmn - 1)) {
                *info = -10;
            } else if (iu < ((minmn - 1) < il ? (minmn - 1) : il) || iu > minmn - 1) {
                *info = -11;
            }
        }
        if (*info == 0) {
            if (wantu && ldu < m) {
                *info = -15;
            } else if (wantvt) {
                if (inds) {
                    if (ldvt < iu - il + 1) {
                        *info = -17;
                    }
                } else if (ldvt < minmn) {
                    *info = -17;
                }
            }
        }
    }

    /* Compute workspace */
    if (*info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (minmn > 0) {
            INT t;
            if (m >= n) {
                mnthr = lapack_get_mnthr("GESVD", m, n);
                if (m >= mnthr) {
                    /* Path 1 (M much larger than N) */
                    minwrk = n * (n + 5);
                    maxwrk = n + n * lapack_get_nb("GEQRF");
                    t = n * n + 2 * n + 2 * n * lapack_get_nb("GEBRD");
                    maxwrk = (maxwrk > t) ? maxwrk : t;
                    if (wantu || wantvt) {
                        t = n * n + 2 * n + n * lapack_get_nb("UNMQR");
                        maxwrk = (maxwrk > t) ? maxwrk : t;
                    }
                } else {
                    /* Path 2 (M at least N, but not much larger) */
                    minwrk = 3 * n + m;
                    maxwrk = 2 * n + (m + n) * lapack_get_nb("GEBRD");
                    if (wantu || wantvt) {
                        t = 2 * n + n * lapack_get_nb("UNMQR");
                        maxwrk = (maxwrk > t) ? maxwrk : t;
                    }
                }
            } else {
                mnthr = lapack_get_mnthr("GESVD", m, n);
                if (n >= mnthr) {
                    /* Path 1t (N much larger than M) */
                    minwrk = m * (m + 5);
                    maxwrk = m + m * lapack_get_nb("GELQF");
                    t = m * m + 2 * m + 2 * m * lapack_get_nb("GEBRD");
                    maxwrk = (maxwrk > t) ? maxwrk : t;
                    if (wantu || wantvt) {
                        t = m * m + 2 * m + m * lapack_get_nb("UNMQR");
                        maxwrk = (maxwrk > t) ? maxwrk : t;
                    }
                } else {
                    /* Path 2t (N greater than M, but not much larger) */
                    minwrk = 3 * m + n;
                    maxwrk = 2 * m + (m + n) * lapack_get_nb("GEBRD");
                    if (wantu || wantvt) {
                        t = 2 * m + m * lapack_get_nb("UNMQR");
                        maxwrk = (maxwrk > t) ? maxwrk : t;
                    }
                }
            }
        }
        maxwrk = (maxwrk > minwrk) ? maxwrk : minwrk;
        work[0] = CMPLXF(sroundup_lwork(maxwrk), 0.0f);

        if (lwork < minwrk && !lquery) {
            *info = -19;
        }
    }

    if (*info != 0) {
        xerbla("CGESVDX", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (m == 0 || n == 0) {
        return;
    }

    /* Set singular values indices accord to RANGE='A'. */
    if (alls) {
        rngtgk = 'I';
        iltgk = 0;
        iutgk = minmn - 1;
    } else if (inds) {
        rngtgk = 'I';
        iltgk = il;
        iutgk = iu;
    } else {
        rngtgk = 'V';
        iltgk = 0;
        iutgk = 0;
    }

    /* Get machine constants */
    eps = slamch("P");
    smlnum = sqrtf(slamch("S")) / eps;
    bignum = ONE / smlnum;

    /* Scale A if max element outside range [SMLNUM, BIGNUM] */
    anrm = clange("M", m, n, A, lda, dum);
    iscl = 0;
    if (anrm > ZERO && anrm < smlnum) {
        iscl = 1;
        clascl("G", 0, 0, anrm, smlnum, m, n, A, lda, &ierr);
    } else if (anrm > bignum) {
        iscl = 1;
        clascl("G", 0, 0, anrm, bignum, m, n, A, lda, &ierr);
    }

    if (m >= n) {
        /* A has at least as many rows as columns. If A has sufficiently
         * more rows than columns, first reduce A using the QR
         * decomposition. */
        if (m >= mnthr) {
            /* Path 1 (M much larger than N):
             * A = Q * R = Q * ( QB * B * PB**T )
             *           = Q * ( QB * ( UB * S * VB**T ) * PB**T )
             * U = Q * QB * UB; V**T = VB**T * PB**T
             *
             * Compute A=Q*R */
            itau = 0;
            itemp = itau + n;
            cgeqrf(m, n, A, lda, &work[itau], &work[itemp], lwork - itemp, &ierr);

            /* Copy R into WORK and bidiagonalize it */
            iqrf = itemp;
            itauq = iqrf + n * n;
            itaup = itauq + n;
            itemp = itaup + n;
            id = 0;
            ie = id + n;
            itgkz = ie + n;
            clacpy("U", n, n, A, lda, &work[iqrf], n);
            claset("L", n - 1, n - 1, CZERO, CZERO, &work[iqrf + 1], n);
            cgebrd(n, n, &work[iqrf], n, &rwork[id], &rwork[ie],
                   &work[itauq], &work[itaup], &work[itemp],
                   lwork - itemp, &ierr);
            itempr = itgkz + n * (2 * n + 1);

            /* Solve eigenvalue problem TGK*Z=Z*S */
            char jobz_str[2] = {jobz, '\0'};
            char rngtgk_str[2] = {rngtgk, '\0'};
            sbdsvdx("U", jobz_str, rngtgk_str, n, &rwork[id], &rwork[ie],
                    vl, vu, iltgk, iutgk, ns, S, &rwork[itgkz], 2 * n,
                    &rwork[itempr], iwork, info);

            /* If needed, compute left singular vectors */
            if (wantu) {
                k = itgkz;
                for (i = 0; i < *ns; i++) {
                    for (j = 0; j < n; j++) {
                        U[j + i * ldu] = CMPLXF(rwork[k], 0.0f);
                        k++;
                    }
                    k += n;
                }
                claset("A", m - n, *ns, CZERO, CZERO, &U[n], ldu);

                /* Call CUNMBR to compute QB*UB */
                cunmbr("Q", "L", "N", n, *ns, n, &work[iqrf], n,
                       &work[itauq], U, ldu, &work[itemp],
                       lwork - itemp, &ierr);

                /* Call CUNMQR to compute Q*(QB*UB) */
                cunmqr("L", "N", m, *ns, n, A, lda, &work[itau],
                       U, ldu, &work[itemp], lwork - itemp, &ierr);
            }

            /* If needed, compute right singular vectors */
            if (wantvt) {
                k = itgkz + n;
                for (i = 0; i < *ns; i++) {
                    for (j = 0; j < n; j++) {
                        VT[i + j * ldvt] = CMPLXF(rwork[k], 0.0f);
                        k++;
                    }
                    k += n;
                }

                /* Call CUNMBR to compute VB**T * PB**T */
                cunmbr("P", "R", "C", *ns, n, n, &work[iqrf], n,
                       &work[itaup], VT, ldvt, &work[itemp],
                       lwork - itemp, &ierr);
            }
        } else {
            /* Path 2 (M at least N, but not much larger)
             * Reduce A to bidiagonal form without QR decomposition */
            itauq = 0;
            itaup = itauq + n;
            itemp = itaup + n;
            id = 0;
            ie = id + n;
            itgkz = ie + n;
            cgebrd(m, n, A, lda, &rwork[id], &rwork[ie],
                   &work[itauq], &work[itaup], &work[itemp],
                   lwork - itemp, &ierr);
            itempr = itgkz + n * (2 * n + 1);

            /* Solve eigenvalue problem TGK*Z=Z*S */
            char jobz_str[2] = {jobz, '\0'};
            char rngtgk_str[2] = {rngtgk, '\0'};
            sbdsvdx("U", jobz_str, rngtgk_str, n, &rwork[id], &rwork[ie],
                    vl, vu, iltgk, iutgk, ns, S, &rwork[itgkz], 2 * n,
                    &rwork[itempr], iwork, info);

            /* If needed, compute left singular vectors */
            if (wantu) {
                k = itgkz;
                for (i = 0; i < *ns; i++) {
                    for (j = 0; j < n; j++) {
                        U[j + i * ldu] = CMPLXF(rwork[k], 0.0f);
                        k++;
                    }
                    k += n;
                }
                claset("A", m - n, *ns, CZERO, CZERO, &U[n], ldu);

                /* Call CUNMBR to compute QB*UB */
                cunmbr("Q", "L", "N", m, *ns, n, A, lda, &work[itauq],
                       U, ldu, &work[itemp], lwork - itemp, &ierr);
            }

            /* If needed, compute right singular vectors */
            if (wantvt) {
                k = itgkz + n;
                for (i = 0; i < *ns; i++) {
                    for (j = 0; j < n; j++) {
                        VT[i + j * ldvt] = CMPLXF(rwork[k], 0.0f);
                        k++;
                    }
                    k += n;
                }

                /* Call CUNMBR to compute VB**T * PB**T */
                cunmbr("P", "R", "C", *ns, n, n, A, lda, &work[itaup],
                       VT, ldvt, &work[itemp], lwork - itemp, &ierr);
            }
        }
    } else {
        /* A has more columns than rows. If A has sufficiently more
         * columns than rows, first reduce A using the LQ decomposition. */
        if (n >= mnthr) {
            /* Path 1t (N much larger than M):
             * A = L * Q = ( QB * B * PB**T ) * Q
             *           = ( QB * ( UB * S * VB**T ) * PB**T ) * Q
             * U = QB * UB ; V**T = VB**T * PB**T * Q
             *
             * Compute A=L*Q */
            itau = 0;
            itemp = itau + m;
            cgelqf(m, n, A, lda, &work[itau], &work[itemp], lwork - itemp, &ierr);

            /* Copy L into WORK and bidiagonalize it */
            ilqf = itemp;
            itauq = ilqf + m * m;
            itaup = itauq + m;
            itemp = itaup + m;
            id = 0;
            ie = id + m;
            itgkz = ie + m;
            clacpy("L", m, m, A, lda, &work[ilqf], m);
            claset("U", m - 1, m - 1, CZERO, CZERO, &work[ilqf + m], m);
            cgebrd(m, m, &work[ilqf], m, &rwork[id], &rwork[ie],
                   &work[itauq], &work[itaup], &work[itemp],
                   lwork - itemp, &ierr);
            itempr = itgkz + m * (2 * m + 1);

            /* Solve eigenvalue problem TGK*Z=Z*S */
            char jobz_str[2] = {jobz, '\0'};
            char rngtgk_str[2] = {rngtgk, '\0'};
            sbdsvdx("U", jobz_str, rngtgk_str, m, &rwork[id], &rwork[ie],
                    vl, vu, iltgk, iutgk, ns, S, &rwork[itgkz], 2 * m,
                    &rwork[itempr], iwork, info);

            /* If needed, compute left singular vectors */
            if (wantu) {
                k = itgkz;
                for (i = 0; i < *ns; i++) {
                    for (j = 0; j < m; j++) {
                        U[j + i * ldu] = CMPLXF(rwork[k], 0.0f);
                        k++;
                    }
                    k += m;
                }

                /* Call CUNMBR to compute QB*UB */
                cunmbr("Q", "L", "N", m, *ns, m, &work[ilqf], m,
                       &work[itauq], U, ldu, &work[itemp],
                       lwork - itemp, &ierr);
            }

            /* If needed, compute right singular vectors */
            if (wantvt) {
                k = itgkz + m;
                for (i = 0; i < *ns; i++) {
                    for (j = 0; j < m; j++) {
                        VT[i + j * ldvt] = CMPLXF(rwork[k], 0.0f);
                        k++;
                    }
                    k += m;
                }
                claset("A", *ns, n - m, CZERO, CZERO, &VT[m * ldvt], ldvt);

                /* Call CUNMBR to compute (VB**T)*(PB**T) */
                cunmbr("P", "R", "C", *ns, m, m, &work[ilqf], m,
                       &work[itaup], VT, ldvt, &work[itemp],
                       lwork - itemp, &ierr);

                /* Call CUNMLQ to compute ((VB**T)*(PB**T))*Q */
                cunmlq("R", "N", *ns, n, m, A, lda, &work[itau],
                       VT, ldvt, &work[itemp], lwork - itemp, &ierr);
            }
        } else {
            /* Path 2t (N greater than M, but not much larger)
             * Reduce to bidiagonal form without LQ decomposition */
            itauq = 0;
            itaup = itauq + m;
            itemp = itaup + m;
            id = 0;
            ie = id + m;
            itgkz = ie + m;
            cgebrd(m, n, A, lda, &rwork[id], &rwork[ie],
                   &work[itauq], &work[itaup], &work[itemp],
                   lwork - itemp, &ierr);
            itempr = itgkz + m * (2 * m + 1);

            /* Solve eigenvalue problem TGK*Z=Z*S */
            char jobz_str[2] = {jobz, '\0'};
            char rngtgk_str[2] = {rngtgk, '\0'};
            sbdsvdx("L", jobz_str, rngtgk_str, m, &rwork[id], &rwork[ie],
                    vl, vu, iltgk, iutgk, ns, S, &rwork[itgkz], 2 * m,
                    &rwork[itempr], iwork, info);

            /* If needed, compute left singular vectors */
            if (wantu) {
                k = itgkz;
                for (i = 0; i < *ns; i++) {
                    for (j = 0; j < m; j++) {
                        U[j + i * ldu] = CMPLXF(rwork[k], 0.0f);
                        k++;
                    }
                    k += m;
                }

                /* Call CUNMBR to compute QB*UB */
                cunmbr("Q", "L", "N", m, *ns, n, A, lda, &work[itauq],
                       U, ldu, &work[itemp], lwork - itemp, &ierr);
            }

            /* If needed, compute right singular vectors */
            if (wantvt) {
                k = itgkz + m;
                for (i = 0; i < *ns; i++) {
                    for (j = 0; j < m; j++) {
                        VT[i + j * ldvt] = CMPLXF(rwork[k], 0.0f);
                        k++;
                    }
                    k += m;
                }
                claset("A", *ns, n - m, CZERO, CZERO, &VT[m * ldvt], ldvt);

                /* Call CUNMBR to compute VB**T * PB**T */
                cunmbr("P", "R", "C", *ns, n, m, A, lda, &work[itaup],
                       VT, ldvt, &work[itemp], lwork - itemp, &ierr);
            }
        }
    }

    /* Undo scaling if necessary */
    if (iscl == 1 && *ns > 0) {
        if (anrm > bignum) {
            slascl("G", 0, 0, bignum, anrm, *ns, 1, S, minmn, &ierr);
        } else if (anrm < smlnum) {
            slascl("G", 0, 0, smlnum, anrm, *ns, 1, S, minmn, &ierr);
        }
    }

    /* Return optimal workspace */
    work[0] = CMPLXF(sroundup_lwork(maxwrk), 0.0f);
}
