/**
 * @file sbdsvdx.c
 * @brief SBDSVDX computes the singular value decomposition (SVD) of a real
 *        N-by-N bidiagonal matrix using eigenvalues of an associated tridiagonal.
 */

#include "semicolon_lapack_single.h"
#include <math.h>
#include "semicolon_cblas.h"

static const f32 ZERO = 0.0f;
static const f32 ONE = 1.0f;
static const f32 TEN = 10.0f;
static const f32 HNDRD = 100.0f;
static const f32 MEIGTH = -0.125f;
static const f32 FUDGE = 2.0f;

/**
 * SBDSVDX computes the singular value decomposition (SVD) of a real
 * `n`-by-`n` (upper or lower) bidiagonal matrix B, `B = U * S * VT`,
 * where S is a diagonal matrix with non-negative diagonal elements
 * (the singular values of B), and U and VT are orthogonal matrices
 * of left and right singular vectors, respectively.
 *
 * Given an upper bidiagonal B with diagonal D = [ d_1 d_2 ... d_N ]
 * and superdiagonal E = [ e_1 e_2 ... e_N-1 ], SBDSVDX computes the
 * singular value decomposition of B through the eigenvalues and
 * eigenvectors of the N*2-by-N*2 tridiagonal matrix
 * @rst
 * .. code-block:: text
 *
 *           |  0  d_1                |
 *           | d_1  0  e_1            |
 *     TGK = |     e_1  0  d_2        |
 *           |         d_2  .   .     |
 *           |              .   .   . |
 * @endrst
 * If (s,u,v) is a singular triplet of B with ||u|| = ||v|| = 1, then
 * (+/-s,q), ||q|| = 1, are eigenpairs of TGK, with q = P * ( u' +/-v' ) /
 * sqrt(2) = ( v_1 u_1 v_2 u_2 ... v_n u_n ) / sqrt(2), and
 * P = [ e_{n+1} e_{1} e_{n+2} e_{2} ... ].
 *
 * Given a TGK matrix, one can either a) compute -s,-v and change signs
 * so that the singular values (and corresponding vectors) are already in
 * descending order (as in SGESVD/SGESDD) or b) compute s,v and reorder
 * the values (and corresponding vectors). SBDSVDX implements a) by
 * calling SSTEVX (bisection plus inverse iteration, to be replaced
 * with a version of the Multiple Relative Robust Representation
 * algorithm. (See P. Willems and B. Lang, A framework for the MR^3
 * algorithm: theory and implementation, SIAM J. Sci. Comput.,
 * 35:740-766, 2013.)
 *
 * @param[in]     uplo
 *                        - `'U'`: B is upper bidiagonal;
 *                        - `'L'`: B is lower bidiagonal.
 * @param[in]     jobz
 *                        - `'N'`: Compute singular values only;
 *                        - `'V'`: Compute singular values and singular vectors.
 * @param[in]     range
 *                        - `'A'`: all singular values will be found.
 *                        - `'V'`: all singular values in the half-open interval
 *                          [`vl`,`vu`) will be found.
 *                        - `'I'`: the il-th through iu-th singular values will be found.
 * @param[in]     n       The order of the bidiagonal matrix. `n>=0`.
 * @param[in,out] D       Array of dimension `n`.
 *                        The n diagonal elements of the bidiagonal matrix B.
 *                        On exit, very small entries are set to 0.
 * @param[in,out] E       Array of dimension `max(1,n-1)`.
 *                        The (n-1) superdiagonal elements of the bidiagonal matrix
 *                        B in elements `E[0:n-2]`.
 *                        On exit, very small entries are set to 0.
 * @param[in]     vl      If `range='V'`, the lower bound of the interval to
 *                        be searched for singular values. `vu>vl`.
 *                        Not referenced if `range='A'` or `'I'`.
 * @param[in]     vu      If `range='V'`, the upper bound of the interval to
 *                        be searched for singular values. `vu>vl`.
 *                        Not referenced if `range='A'` or `'I'`.
 * @param[in]     il      If `range='I'`, the index of the
 *                        smallest singular value to be returned.
 *                        `0<=il<=iu<=n-1`, if `n>0`.
 *                        Not referenced if `range='A'` or `'V'`.
 * @param[in]     iu      If `range='I'`, the index of the
 *                        largest singular value to be returned.
 *                        `0<=il<=iu<=n-1`, if `n>0`.
 *                        Not referenced if `range='A'` or `'V'`.
 * @param[out]    ns      The total number of singular values found. `0<=ns<=n`.
 *                        If `range='A'`, `ns=n`, and if `range='I'`, `ns=iu-il+1`.
 * @param[out]    S       Array of dimension `2*n`.
 *                        The first `ns` elements contain the selected singular values in
 *                        descending order.
 *                        With `range='V'` and `vl=0`, up to `2*n` entries are written,
 *                        because each zero singular value is counted twice.
 * @param[out]    Z       Array of dimension `(2*n,K)`.
 *                        If `jobz='V'`, then if `info=0` the first `ns` columns of `Z`
 *                        contain the singular vectors of the matrix B corresponding to
 *                        the selected singular values, with U in rows 0 to `n-1` and V
 *                        in rows `n` to `2*n-1`, i.e.
 *                        @rst
 *                        .. code-block:: text
 *
 *                            Z = [ U ]
 *                                [ V ]
 *                        @endrst
 *                        If `jobz='N'`, then `Z` is not referenced.
 *                        Note: The user must ensure that at least K = `ns+1` columns are
 *                        supplied in the array `Z`; if `range='V'`, the exact value of
 *                        `ns` is not known in advance and an upper bound must be used.
 * @param[in]     ldz     The leading dimension of the array `Z`. `ldz>=1`, and if
 *                        `jobz='V'`, `ldz>=max(2,n*2)`.
 * @param[out]    work    Array of dimension `14*n`.
 * @param[out]    iwork   Array of dimension `12*n`.
 *                        If `jobz='V'`, then if `info=0`, the first `ns` elements of
 *                        `iwork` are -1. If `info>0`, then `iwork` contains the indices
 *                        of the eigenvectors that failed to converge in SSTEVX.
 * @param[out]    info
 *                        - `info=0`: successful exit
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                        - `info>0`: if `info=i`, then i eigenvectors failed to converge
 *                          in SSTEVX. The indices of the eigenvectors
 *                          (as returned by SSTEVX) are stored in the
 *                          array `iwork`.
 *                          If `info=n*2+1`, an internal error occurred.
 */
void sbdsvdx(const char* uplo, const char* jobz, const char* range, const INT n,
             f32* restrict D, f32* restrict E,
             const f32 vl, const f32 vu, const INT il, const INT iu,
             INT* ns, f32* restrict S, f32* restrict Z,
             const INT ldz, f32* restrict work, INT* restrict iwork,
             INT* info)
{
    INT allsv, indsv, lower, split, sveq0, valsv, wantz;
    INT i, icolz, idbeg, idend, idptr, idtgk, ieptr, ietgk;
    INT iifail, iiwork, iltgk, irowu, irowv, irowz, isbeg;
    INT isplt, itemp, iutgk, j, k, ns_local, nsl, ntgk;
    INT nru, nrv;
    f32 abstol, emin, eps, mu, nrmu, nrmv, ortol, smax, smin;
    f32 sqrt2, thresh, tol, ulp, vltgk, vutgk, zjtji;
    char rngvx = 'I';

    /* Test the input parameters */
    *info = 0;

    lower = (uplo[0] == 'L' || uplo[0] == 'l');
    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    allsv = (range[0] == 'A' || range[0] == 'a');
    valsv = (range[0] == 'V' || range[0] == 'v');
    indsv = (range[0] == 'I' || range[0] == 'i');

    if (!(uplo[0] == 'U' || uplo[0] == 'u') && !lower) {
        *info = -1;
    } else if (!wantz && !(jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -2;
    } else if (!allsv && !valsv && !indsv) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (n > 0) {
        if (valsv) {
            if (vl < ZERO) {
                *info = -7;
            } else if (vu <= vl) {
                *info = -8;
            }
        } else if (indsv) {
            if (il < 0 || il > (0 > n - 1 ? 0 : n - 1)) {
                *info = -9;
            } else if (iu < ((n - 1) < il ? (n - 1) : il) || iu > n - 1) {
                *info = -10;
            }
        }
    }
    if (*info == 0) {
        if (ldz < 1 || (wantz && ldz < n * 2)) {
            *info = -14;
        }
    }

    if (*info != 0) {
        xerbla("SBDSVDX", -(*info));
        return;
    }

    /* Quick return if possible (N.LE.1) */
    *ns = 0;
    if (n == 0) {
        return;
    }

    if (n == 1) {
        if (allsv || indsv) {
            *ns = 1;
            S[0] = fabsf(D[0]);
        } else {
            if (vl <= fabsf(D[0]) && vu > fabsf(D[0])) {
                *ns = 1;
                S[0] = fabsf(D[0]);
            }
        }
        if (wantz) {
            Z[0] = copysignf(ONE, D[0]);
            Z[1] = ONE;
        }
        return;
    }

    abstol = 2.0f * slamch("S");
    ulp = slamch("P");
    eps = slamch("E");
    sqrt2 = sqrtf(2.0f);
    ortol = sqrtf(ulp);

    /* Criterion for splitting is taken from SBDSQR when singular
     * values are computed to relative accuracy TOL. (See J. Demmel and
     * W. Kahan, Accurate singular values of bidiagonal matrices, SIAM
     * J. Sci. and Stat. Comput., 11:873–912, 1990.) */
    tol = powf(eps, MEIGTH);
    tol = (HNDRD < tol) ? HNDRD : tol;
    tol = ((TEN > tol) ? TEN : tol) * eps;

    /* Compute approximate maximum, minimum singular values */
    i = cblas_isamax(n, D, 1);
    smax = fabsf(D[i]);
    if (n > 1) {
        i = cblas_isamax(n - 1, E, 1);
        smax = (smax > fabsf(E[i])) ? smax : fabsf(E[i]);
    }

    /* Compute threshold for neglecting D's and E's */
    smin = fabsf(D[0]);
    if (smin != ZERO) {
        mu = smin;
        for (i = 1; i < n; i++) {
            mu = fabsf(D[i]) * (mu / (mu + fabsf(E[i - 1])));
            smin = (smin < mu) ? smin : mu;
            if (smin == ZERO) break;
        }
    }
    smin = smin / sqrtf((f32)n);
    thresh = tol * smin;

    /* Check for zeros in D and E (splits), i.e., submatrices */
    for (i = 0; i < n - 1; i++) {
        if (fabsf(D[i]) <= thresh) D[i] = ZERO;
        if (fabsf(E[i]) <= thresh) E[i] = ZERO;
    }
    if (fabsf(D[n - 1]) <= thresh) D[n - 1] = ZERO;

    /* Pointers for arrays used by SSTEVX. */
    idtgk = 0;
    ietgk = idtgk + 2 * n;
    itemp = ietgk + 2 * n;
    iifail = 0;
    iiwork = iifail + 2 * n;

    /* Set RNGVX, which corresponds to RANGE for SSTEVX in TGK mode.
     * VL,VU or IL,IU are redefined to conform to implementation a)
     * described in the leading comments. */
    iltgk = 0;
    vltgk = ZERO;
    vutgk = ZERO;

    if (allsv) {
        /* All singular values will be found. We aim at -s (see
         * leading comments) with RNGVX = 'I'. IL and IU are set
         * later (as ILTGK and IUTGK) according to the dimension
         * of the active submatrix. */
        rngvx = 'I';
        if (wantz) {
            slaset("F", 2 * n, n + 1, ZERO, ZERO, Z, ldz);
        }
    } else if (valsv) {
        /* Find singular values in a half-open interval. We aim
         * at -s (see leading comments) and we swap VL and VU
         * (as VUTGK and VLTGK), changing their signs. */
        rngvx = 'V';
        vltgk = -vu;
        vutgk = -vl;
        for (i = 0; i < 2 * n; i++) {
            work[idtgk + i] = ZERO;
        }
        cblas_scopy(n, D, 1, &work[ietgk], 2);
        if (n > 1) {
            cblas_scopy(n - 1, E, 1, &work[ietgk + 1], 2);
        }
        sstevx("N", "V", 2 * n, &work[idtgk], &work[ietgk], vltgk, vutgk,
               iltgk, iltgk, abstol, &ns_local, S, Z, ldz, &work[itemp],
               &iwork[iiwork], &iwork[iifail], info);
        if (ns_local == 0) {
            *ns = 0;
            return;
        } else {
            /* NS counts each zero singular value twice (+0 and -0 of
             * the TGK matrix), but at most N columns of Z are used. */
            if (wantz) {
                slaset("F", 2 * n, (ns_local < n) ? ns_local : n, ZERO, ZERO,
                       Z, ldz);
            }
        }
    } else if (indsv) {
        /* Find the IL-th through the IU-th singular values. We aim
         * at -s (see leading comments) and indices are mapped into
         * values, therefore mimicking SSTEBZ, where
         *
         * GL = GL - FUDGE*TNORM*ULP*N - FUDGE*TWO*PIVMIN
         * GU = GU + FUDGE*TNORM*ULP*N + FUDGE*PIVMIN */
        iltgk = il;
        iutgk = iu;
        rngvx = 'V';

        for (i = 0; i < 2 * n; i++) {
            work[idtgk + i] = ZERO;
        }
        cblas_scopy(n, D, 1, &work[ietgk], 2);
        if (n > 1) {
            cblas_scopy(n - 1, E, 1, &work[ietgk + 1], 2);
        }

        sstevx("N", "I", 2 * n, &work[idtgk], &work[ietgk], vltgk, vltgk,
               iltgk, iltgk, abstol, &ns_local, S, Z, ldz, &work[itemp],
               &iwork[iiwork], &iwork[iifail], info);
        vltgk = S[0] - FUDGE * smax * ulp * n;

        for (i = 0; i < 2 * n; i++) {
            work[idtgk + i] = ZERO;
        }
        cblas_scopy(n, D, 1, &work[ietgk], 2);
        if (n > 1) {
            cblas_scopy(n - 1, E, 1, &work[ietgk + 1], 2);
        }

        sstevx("N", "I", 2 * n, &work[idtgk], &work[ietgk], vutgk, vutgk,
               iutgk, iutgk, abstol, &ns_local, S, Z, ldz, &work[itemp],
               &iwork[iiwork], &iwork[iifail], info);
        vutgk = S[0] + FUDGE * smax * ulp * n;
        vutgk = (vutgk < ZERO) ? vutgk : ZERO;

        /* If VLTGK=VUTGK, SSTEVX returns an error message,
         * so if needed we change VUTGK slightly. */
        if (vltgk == vutgk) {
            vltgk = vltgk - tol;
        }

        if (wantz) {
            slaset("F", 2 * n, iu - il + 1, ZERO, ZERO, Z, ldz);
        }
    }

    /* Initialize variables and pointers for S, Z, and WORK.
     *
     * NRU, NRV: number of rows in U and V for the active submatrix
     * IDBEG, ISBEG: offsets for the entries of D and S
     * IROWZ, ICOLZ: offsets for the rows and columns of Z
     * IROWU, IROWV: offsets for the rows of U and V */
    ns_local = 0;
    nru = 0;
    nrv = 0;
    idbeg = 0;
    isbeg = 0;
    irowz = 0;
    icolz = 0;
    irowu = 1;
    irowv = 0;
    split = 0;
    sveq0 = 0;


    for (i = 0; i < n; i++) {
        S[i] = ZERO;
    }

    /* Form the tridiagonal TGK matrix */
    work[ietgk + 2 * n - 1] = ZERO;
    for (i = 0; i < 2 * n; i++) {
        work[idtgk + i] = ZERO;
    }
    cblas_scopy(n, D, 1, &work[ietgk], 2);
    if (n > 1) {
        cblas_scopy(n - 1, E, 1, &work[ietgk + 1], 2);
    }

    /* Check for splits in two levels, outer level
     * in E and inner level in D. */
    for (ieptr = 1; ieptr < 2 * n; ieptr += 2) {
        if (work[ietgk + ieptr] == ZERO) {
            /* Split in E (this piece of B is square) or bottom
             * of the (input bidiagonal) matrix. */
            isplt = idbeg;
            idend = ieptr - 1;

            for (idptr = idbeg; idptr <= idend; idptr += 2) {
                if (work[ietgk + idptr] == ZERO) {
                    /* Split in D (rectangular submatrix). Set the number
                     * of rows in U and V (NRU and NRV) accordingly. */
                    if (idptr == idbeg) {
                        /* D=0 at the top */
                        sveq0 = 1;
                        if (idbeg == idend) {
                            nru = 1;
                            nrv = 1;
                        }
                    } else if (idptr == idend) {
                        /* D=0 at the bottom */
                        sveq0 = 1;
                        nru = (idend - isplt) / 2 + 1;
                        nrv = nru;
                        if (isplt != idbeg) {
                            nru = nru + 1;
                        }
                    } else {
                        if (isplt == idbeg) {
                            /* Split: top rectangular submatrix */
                            nru = (idptr - idbeg) / 2;
                            nrv = nru + 1;
                        } else {
                            /* Split: middle square submatrix */
                            nru = (idptr - isplt) / 2 + 1;
                            nrv = nru;
                        }
                    }
                } else if (idptr == idend) {
                    /* Last entry of D in the active submatrix */
                    if (isplt == idbeg) {
                        /* No split (trivial case) */
                        nru = (idend - idbeg) / 2 + 1;
                        nrv = nru;
                    } else {
                        /* Split: bottom rectangular submatrix */
                        nrv = (idend - isplt) / 2 + 1;
                        nru = nrv + 1;
                    }
                }

                ntgk = nru + nrv;


                if (ntgk > 0) {
                    /* Compute eigenvalues/vectors of the active
                     * submatrix according to RANGE:
                     * if RANGE='A' (ALLSV) then RNGVX = 'I'
                     * if RANGE='V' (VALSV) then RNGVX = 'V'
                     * if RANGE='I' (INDSV) then RNGVX = 'V' */
                    iltgk = 0;
                    iutgk = ntgk / 2 - 1;
                    if (allsv || vutgk == ZERO) {
                        if (sveq0 || smin < eps || (ntgk % 2) > 0) {
                            /* Special case: eigenvalue equal to zero or very
                             * small, additional eigenvector is needed. */
                            iutgk = iutgk + 1;
                        }
                    }


                    char rngvx_str[2];
                    rngvx_str[0] = rngvx;
                    rngvx_str[1] = '\0';

                    sstevx(wantz ? "V" : "N", rngvx_str, ntgk,
                           &work[idtgk + isplt], &work[ietgk + isplt],
                           vltgk, vutgk, iltgk, iutgk, abstol, &nsl,
                           &S[isbeg], &Z[irowz + icolz * ldz], ldz,
                           &work[itemp], &iwork[iiwork], &iwork[iifail], info);


                    if (*info != 0) {
                        *ns = ns_local;
                        return;
                    }

                    {
                        f32 maxval = -slamch("O");
                        i = 0;
                        while (i < nsl && sisnan(S[isbeg + i])) i++;
                        if (i < nsl) {
                            maxval = S[isbeg + i];
                            for (i = i + 1; i < nsl; i++) {
                                if (S[isbeg + i] > maxval) {
                                    maxval = S[isbeg + i];
                                }
                            }
                        } else if (nsl > 0) {
                            maxval = S[isbeg];
                        }
                        emin = fabsf(maxval);
                    }

                    if (nsl > 0 && wantz) {
                        /* Normalize u=Z([1,3,...],:) and v=Z([0,2,...],:),
                         * changing the sign of v as discussed in the leading
                         * comments. The norms of u and v may be (slightly)
                         * different from 1/sqrt(2) if the corresponding
                         * eigenvalues are very small or too close. We check
                         * those norms and, if needed, reorthogonalize the
                         * vectors. */
                        if (nsl > 1 && vutgk == ZERO && (ntgk % 2) == 0 &&
                            emin == ZERO && !split) {
                            /* D=0 at the top or bottom of the active submatrix:
                             * one eigenvalue is equal to zero; concatenate the
                             * eigenvectors corresponding to the two smallest
                             * eigenvalues. */
                            for (i = 0; i < ntgk; i++) {
                                Z[irowz + i + (icolz + nsl - 2) * ldz] +=
                                    Z[irowz + i + (icolz + nsl - 1) * ldz];
                                Z[irowz + i + (icolz + nsl - 1) * ldz] = ZERO;
                            }
                        }

                        for (i = 0; i < nsl && i < nru; i++) {
                            nrmu = cblas_snrm2(nru, &Z[irowu + (icolz + i) * ldz], 2);
                            if (nrmu == ZERO) {
                                *info = 2 * n + 1;
                                *ns = ns_local;
                                return;
                            }
                            cblas_sscal(nru, ONE / nrmu, &Z[irowu + (icolz + i) * ldz], 2);
                            if (nrmu != ONE && fabsf(nrmu - ortol) * sqrt2 > ONE) {
                                for (j = 0; j < i; j++) {
                                    zjtji = -cblas_sdot(nru, &Z[irowu + (icolz + j) * ldz], 2,
                                                        &Z[irowu + (icolz + i) * ldz], 2);
                                    cblas_saxpy(nru, zjtji, &Z[irowu + (icolz + j) * ldz], 2,
                                                &Z[irowu + (icolz + i) * ldz], 2);
                                }
                                nrmu = cblas_snrm2(nru, &Z[irowu + (icolz + i) * ldz], 2);
                                cblas_sscal(nru, ONE / nrmu, &Z[irowu + (icolz + i) * ldz], 2);
                            }
                        }

                        for (i = 0; i < nsl && i < nrv; i++) {
                            nrmv = cblas_snrm2(nrv, &Z[irowv + (icolz + i) * ldz], 2);
                            if (nrmv == ZERO) {
                                *info = 2 * n + 1;
                                *ns = ns_local;
                                return;
                            }
                            cblas_sscal(nrv, -ONE / nrmv, &Z[irowv + (icolz + i) * ldz], 2);
                            if (nrmv != ONE && fabsf(nrmv - ortol) * sqrt2 > ONE) {
                                for (j = 0; j < i; j++) {
                                    zjtji = -cblas_sdot(nrv, &Z[irowv + (icolz + j) * ldz], 2,
                                                        &Z[irowv + (icolz + i) * ldz], 2);
                                    cblas_saxpy(nru, zjtji, &Z[irowv + (icolz + j) * ldz], 2,
                                                &Z[irowv + (icolz + i) * ldz], 2);
                                }
                                nrmv = cblas_snrm2(nrv, &Z[irowv + (icolz + i) * ldz], 2);
                                cblas_sscal(nrv, ONE / nrmv, &Z[irowv + (icolz + i) * ldz], 2);
                            }
                        }

                        if (vutgk == ZERO && idptr < idend && (ntgk % 2) > 0) {
                            /* D=0 in the middle of the active submatrix (one
                             * eigenvalue is equal to zero): save the corresponding
                             * eigenvector for later use (when bottom of the
                             * active submatrix is reached). */
                            split = 1;
                            for (i = 0; i < ntgk; i++) {
                                Z[irowz + i + n * ldz] =
                                    Z[irowz + i + (ns_local + nsl - 1) * ldz];
                                Z[irowz + i + (ns_local + nsl - 1) * ldz] = ZERO;
                            }
                        }
                    } /* WANTZ */

                    nsl = nsl < nru ? nsl : nru;
                    sveq0 = 0;

                    /* Absolute values of the eigenvalues of TGK. */
                    for (i = 0; i < nsl; i++) {
                        S[isbeg + i] = fabsf(S[isbeg + i]);
                    }

                    /* Update pointers for TGK, S and Z. */
                    isbeg = isbeg + nsl;
                    irowz = irowz + ntgk;
                    icolz = icolz + nsl;
                    irowu = irowz;
                    irowv = irowz + 1;
                    isplt = idptr + 1;
                    ns_local = ns_local + nsl;
                    nru = 0;
                    nrv = 0;
                } /* NTGK.GT.0 */

                if (irowz < 2 * n - 1 && wantz) {
                    for (i = 0; i < irowz; i++) {
                        Z[i + icolz * ldz] = ZERO;
                    }
                }
            } /* IDPTR loop */

            if (split && wantz) {
                /* Bring back eigenvector corresponding
                 * to eigenvalue equal to zero. */
                for (i = idbeg; i <= idend - ntgk + 1; i++) {
                    Z[i + (isbeg - 1) * ldz] += Z[i + n * ldz];
                    Z[i + n * ldz] = ZERO;
                }
            }
            irowv = irowv - 1;
            irowu = irowu + 1;
            idbeg = ieptr + 1;
            sveq0 = 0;
            split = 0;
        } /* Check for split in E */
    } /* IEPTR loop */

    *ns = ns_local;

    /* Sort the singular values into decreasing order (insertion sort on
     * singular values, but only one transposition per singular vector) */
    for (i = 0; i < ns_local - 1; i++) {
        k = 0;
        smin = S[0];
        for (j = 1; j < ns_local - i; j++) {
            if (S[j] <= smin) {
                k = j;
                smin = S[j];
            }
        }
        if (k != ns_local - 1 - i) {
            S[k] = S[ns_local - 1 - i];
            S[ns_local - 1 - i] = smin;
            if (wantz) {
                cblas_sswap(2 * n, &Z[k * ldz], 1, &Z[(ns_local - 1 - i) * ldz], 1);
            }
        }
    }

    /* If RANGE=I, check for singular values/vectors to be discarded. */
    if (indsv) {
        k = iu - il + 1;
        if (k < ns_local) {
            for (i = k; i < ns_local; i++) {
                S[i] = ZERO;
            }
            if (wantz) {
                for (i = k; i < ns_local; i++) {
                    for (j = 0; j < 2 * n; j++) {
                        Z[j + i * ldz] = ZERO;
                    }
                }
            }
            *ns = k;
        }
    }

    /* Reorder Z: U = Z( 0:n-1,0:ns-1 ), V = Z( n:2*n-1,0:ns-1 ).
     * If B is a lower diagonal, swap U and V. */
    if (wantz) {
        for (i = 0; i < *ns; i++) {
            cblas_scopy(2 * n, &Z[i * ldz], 1, work, 1);
            if (lower) {
                for (j = 0; j < n; j++) {
                    Z[n + j + i * ldz] = work[2 * j + 1];
                    Z[j + i * ldz] = work[2 * j];
                }
            } else {
                for (j = 0; j < n; j++) {
                    Z[j + i * ldz] = work[2 * j + 1];
                    Z[n + j + i * ldz] = work[2 * j];
                }
            }
        }
    }
}
