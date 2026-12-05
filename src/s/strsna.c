/**
 * @file strsna.c
 * @brief STRSNA estimates condition numbers for eigenvalues and eigenvectors.
 */

#include "semicolon_lapack_single.h"
#include <math.h>
#include "semicolon_cblas.h"

/**
 * STRSNA estimates reciprocal condition numbers for specified
 * eigenvalues and/or right eigenvectors of a real upper
 * quasi-triangular matrix T (or of any matrix `Q*T*Q**T` with Q
 * orthogonal).
 *
 * T must be in Schur canonical form (as returned by SHSEQR), that is,
 * block upper triangular with 1-by-1 and 2-by-2 diagonal blocks; each
 * 2-by-2 diagonal block has its diagonal elements equal and its
 * off-diagonal elements of opposite sign.
 *
 * @param[in]     job    Specifies whether condition numbers are required for
 *                       eigenvalues (S) or eigenvectors (SEP):
 *                       - `'E'`: for eigenvalues only (S);
 *                       - `'V'`: for eigenvectors only (SEP);
 *                       - `'B'`: for both eigenvalues and eigenvectors (S and SEP).
 * @param[in]     howmny
 *                       - `'A'`: compute condition numbers for all eigenpairs;
 *                       - `'S'`: compute condition numbers for selected eigenpairs
 *                         specified by the array `select`.
 * @param[in]     select Array of dimension `(n)`.
 *                       If `howmny='S'`, `select` specifies the eigenpairs for which
 *                       condition numbers are required. To select condition numbers
 *                       for the eigenpair corresponding to a real eigenvalue w(j),
 *                       `select[j]` must be set to nonzero. To select condition numbers
 *                       corresponding to a complex conjugate pair of eigenvalues w(j)
 *                       and w(j+1), either `select[j]` or `select[j+1]` or both, must be
 *                       set to nonzero.
 *                       If `howmny='A'`, `select` is not referenced.
 * @param[in]     n      The order of the matrix T. `n>=0`.
 * @param[in]     T      Array of dimension `(ldt,n)`.
 *                       The upper quasi-triangular matrix T, in Schur canonical form.
 * @param[in]     ldt    The leading dimension of the array `T`. `ldt>=max(1,n)`.
 * @param[in]     VL     Array of dimension `(ldvl,m)`.
 *                       If `job='E'` or `'B'`, `VL` must contain left eigenvectors of T
 *                       (or of any `Q*T*Q**T` with Q orthogonal), corresponding to the
 *                       eigenpairs specified by `howmny` and `select`. The eigenvectors
 *                       must be stored in consecutive columns of `VL`, as returned by
 *                       SHSEIN or STREVC.
 *                       If `job='V'`, `VL` is not referenced.
 * @param[in]     ldvl   The leading dimension of the array `VL`.
 *                       `ldvl>=1`; and if `job='E'` or `'B'`, `ldvl>=n`.
 * @param[in]     VR     Array of dimension `(ldvr,m)`.
 *                       If `job='E'` or `'B'`, `VR` must contain right eigenvectors of T
 *                       (or of any `Q*T*Q**T` with Q orthogonal), corresponding to the
 *                       eigenpairs specified by `howmny` and `select`. The eigenvectors
 *                       must be stored in consecutive columns of `VR`, as returned by
 *                       SHSEIN or STREVC.
 *                       If `job='V'`, `VR` is not referenced.
 * @param[in]     ldvr   The leading dimension of the array `VR`.
 *                       `ldvr>=1`; and if `job='E'` or `'B'`, `ldvr>=n`.
 * @param[out]    S      Array of dimension `(mm)`.
 *                       If `job='E'` or `'B'`, the reciprocal condition numbers of the
 *                       selected eigenvalues, stored in consecutive elements of the
 *                       array. For a complex conjugate pair of eigenvalues two
 *                       consecutive elements of `S` are set to the same value. Thus
 *                       `S[j-1]`, `sep[j-1]`, and the j-th columns of `VL` and `VR` all
 *                       correspond to the same eigenpair (but not in general the
 *                       j-th eigenpair, unless all eigenpairs are selected).
 *                       If `job='V'`, `S` is not referenced.
 * @param[out]    sep    Array of dimension `(mm)`.
 *                       If `job='V'` or `'B'`, the estimated reciprocal condition
 *                       numbers of the selected eigenvectors, stored in consecutive
 *                       elements of the array. For a complex eigenvector two
 *                       consecutive elements of `sep` are set to the same value. If
 *                       the eigenvalues cannot be reordered to compute `sep[j]`, `sep[j]`
 *                       is set to 0; this can only occur when the true value would be
 *                       very small anyway.
 *                       If `job='E'`, `sep` is not referenced.
 * @param[in]     mm     The number of elements in the arrays `S` (if `job='E'` or `'B'`)
 *                       and/or `sep` (if `job='V'` or `'B'`). `mm>=m`.
 * @param[out]    m      The number of elements of the arrays `S` and/or `sep` actually
 *                       used to store the estimated condition numbers.
 *                       If `howmny='A'`, `m` is set to `n`.
 * @param[out]    work   Array of dimension `(ldwork,n+6)`.
 *                       If `job='E'`, `work` is not referenced.
 * @param[in]     ldwork The leading dimension of the array `work`.
 *                       `ldwork>=1`; and if `job='V'` or `'B'`, `ldwork>=n`.
 * @param[out]    iwork  Array of dimension `(2*(n-1))`.
 *                       If `job='E'`, `iwork` is not referenced.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The reciprocal of the condition number of an eigenvalue lambda is
 * defined as
 *
 * .. code-block:: text
 *
 *     S(lambda) = |v**T*u| / (norm(u)*norm(v))
 *
 * where u and v are the right and left eigenvectors of T corresponding
 * to lambda; v**T denotes the transpose of v, and norm(u)
 * denotes the Euclidean norm. These reciprocal condition numbers always
 * lie between zero (very badly conditioned) and one (very well
 * conditioned). If n = 1, S(lambda) is defined to be 1.
 *
 * An approximate error bound for a computed eigenvalue W(i) is given by
 *
 * .. code-block:: text
 *
 *     EPS * norm(T) / S[i]
 *
 * where EPS is the machine precision.
 *
 * The reciprocal of the condition number of the right eigenvector u
 * corresponding to lambda is defined as follows. Suppose
 *
 * .. code-block:: text
 *
 *     T = ( lambda  c  )
 *         (   0    T22 )
 *
 * Then the reciprocal condition number is
 *
 * .. code-block:: text
 *
 *     SEP( lambda, T22 ) = sigma-min( T22 - lambda*I )
 *
 * where sigma-min denotes the smallest singular value. We approximate
 * the smallest singular value by the reciprocal of an estimate of the
 * one-norm of the inverse of T22 - lambda*I. If n = 1, ``sep[0]`` is
 * defined to be abs(T(0,0)).
 *
 * An approximate error bound for a computed right eigenvector VR(i)
 * is given by
 *
 * .. code-block:: text
 *
 *     EPS * norm(T) / sep[i]
 * @endrst
 */
void strsna(const char* job, const char* howmny, const INT* select,
            const INT n, const f32* T, const INT ldt,
            const f32* VL, const INT ldvl,
            const f32* VR, const INT ldvr,
            f32* S, f32* sep, const INT mm, INT* m,
            f32* work, const INT ldwork,
            INT* iwork, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 TWO = 2.0f;

    INT wantbh, wants, wantsp, somcon;
    INT i, ierr, ifst, ilst, j, k, kase, ks, n2, nn;
    INT pair;
    f32 bignum, cond, cs, delta, dumm = 0.0f, eps, est, lnrm;
    f32 mu, prod, prod1, prod2, rnrm, scale, smlnum, sn;
    INT isave[3];
    f32 dummy[1];

    /* Decode and test the input parameters */
    wantbh = (job[0] == 'B' || job[0] == 'b');
    wants = (job[0] == 'E' || job[0] == 'e') || wantbh;
    wantsp = (job[0] == 'V' || job[0] == 'v') || wantbh;

    somcon = (howmny[0] == 'S' || howmny[0] == 's');

    *info = 0;
    if (!wants && !wantsp) {
        *info = -1;
    } else if (!(howmny[0] == 'A' || howmny[0] == 'a') && !somcon) {
        *info = -2;
    } else if (n < 0) {
        *info = -4;
    } else if (ldt < (1 > n ? 1 : n)) {
        *info = -6;
    } else if (ldvl < 1 || (wants && ldvl < n)) {
        *info = -8;
    } else if (ldvr < 1 || (wants && ldvr < n)) {
        *info = -10;
    } else {
        /* Set M to the number of eigenpairs for which condition numbers
         * are required, and test MM. */
        if (somcon) {
            *m = 0;
            pair = 0;
            for (k = 0; k < n; k++) {
                if (pair) {
                    pair = 0;
                } else {
                    if (k < n - 1) {
                        if (T[(k + 1) + k * ldt] == ZERO) {
                            if (select[k])
                                (*m)++;
                        } else {
                            pair = 1;
                            if (select[k] || select[k + 1])
                                *m += 2;
                        }
                    } else {
                        if (select[n - 1])
                            (*m)++;
                    }
                }
            }
        } else {
            *m = n;
        }

        if (mm < *m) {
            *info = -13;
        } else if (ldwork < 1 || (wantsp && ldwork < n)) {
            *info = -16;
        }
    }
    if (*info != 0) {
        xerbla("STRSNA", -(*info));
        return;
    }

    /* Quick return if possible */
    if (n == 0)
        return;

    if (n == 1) {
        if (somcon) {
            if (!select[0])
                return;
        }
        if (wants)
            S[0] = ONE;
        if (wantsp)
            sep[0] = fabsf(T[0]);
        return;
    }

    /* Get machine constants */
    eps = slamch("P");
    smlnum = slamch("S") / eps;
    bignum = ONE / smlnum;

    ks = -1;
    pair = 0;
    for (k = 0; k < n; k++) {

        /* Determine whether T(k,k) begins a 1-by-1 or 2-by-2 block. */
        if (pair) {
            pair = 0;
            continue;
        } else {
            if (k < n - 1)
                pair = (T[(k + 1) + k * ldt] != ZERO);
        }

        /* Determine whether condition numbers are required for the k-th
         * eigenpair. */
        if (somcon) {
            if (pair) {
                if (!select[k] && !select[k + 1])
                    continue;
            } else {
                if (!select[k])
                    continue;
            }
        }

        ks++;

        if (wants) {

            /* Compute the reciprocal condition number of the k-th
             * eigenvalue. */

            if (!pair) {

                /* Real eigenvalue. */
                prod = cblas_sdot(n, &VR[ks * ldvr], 1, &VL[ks * ldvl], 1);
                rnrm = cblas_snrm2(n, &VR[ks * ldvr], 1);
                lnrm = cblas_snrm2(n, &VL[ks * ldvl], 1);
                S[ks] = fabsf(prod) / (rnrm * lnrm);

            } else {

                /* Complex eigenvalue. */
                prod1 = cblas_sdot(n, &VR[ks * ldvr], 1, &VL[ks * ldvl], 1);
                prod1 = prod1 + cblas_sdot(n, &VR[(ks + 1) * ldvr], 1,
                                           &VL[(ks + 1) * ldvl], 1);
                prod2 = cblas_sdot(n, &VL[ks * ldvl], 1, &VR[(ks + 1) * ldvr], 1);
                prod2 = prod2 - cblas_sdot(n, &VL[(ks + 1) * ldvl], 1,
                                           &VR[ks * ldvr], 1);
                rnrm = slapy2(cblas_snrm2(n, &VR[ks * ldvr], 1),
                              cblas_snrm2(n, &VR[(ks + 1) * ldvr], 1));
                lnrm = slapy2(cblas_snrm2(n, &VL[ks * ldvl], 1),
                              cblas_snrm2(n, &VL[(ks + 1) * ldvl], 1));
                cond = slapy2(prod1, prod2) / (rnrm * lnrm);
                S[ks] = cond;
                S[ks + 1] = cond;
            }
        }

        if (wantsp) {

            /* Estimate the reciprocal condition number of the k-th
             * eigenvector.
             *
             * Copy the matrix T to the array WORK and swap the diagonal
             * block beginning at T(k,k) to the (1,1) position. */
            slacpy("F", n, n, T, ldt, work, ldwork);
            ifst = k;
            ilst = 0;
            strexc("N", n, work, ldwork, dummy, 1, &ifst, &ilst,
                   &work[n * ldwork], &ierr);

            if (ierr == 1 || ierr == 2) {

                /* Could not swap because blocks not well separated */
                scale = ONE;
                est = bignum;

            } else {

                /* Reordering successful */

                if (work[1] == ZERO) {

                    /* Form C = T22 - lambda*I in WORK(2:N,2:N). */
                    for (i = 1; i < n; i++) {
                        work[i + i * ldwork] = work[i + i * ldwork] - work[0];
                    }
                    n2 = 1;
                    nn = n - 1;

                } else {

                    /* Triangularize the 2 by 2 block by unitary
                     * transformation U = [  cs   i*ss ]
                     *                    [ i*ss   cs  ].
                     * such that the (1,1) position of WORK is complex
                     * eigenvalue lambda with positive imaginary part. */
                    mu = sqrtf(fabsf(work[1 * ldwork])) * sqrtf(fabsf(work[1]));
                    delta = slapy2(mu, work[1]);
                    cs = mu / delta;
                    sn = -work[1] / delta;

                    /* Form
                     * C**T = WORK(2:N,2:N) + i*[rwork(1) ..... rwork(n-1) ]
                     *                          [   mu                     ]
                     *                          [         ..               ]
                     *                          [             ..           ]
                     *                          [                  mu      ]
                     * where C**T is transpose of matrix C,
                     * and RWORK is stored starting in the N+1-st column of
                     * WORK. */
                    for (j = 2; j < n; j++) {
                        work[1 + j * ldwork] = cs * work[1 + j * ldwork];
                        work[j + j * ldwork] = work[j + j * ldwork] - work[0];
                    }
                    work[1 + 1 * ldwork] = ZERO;

                    work[n * ldwork] = TWO * mu;
                    for (i = 1; i < n - 1; i++) {
                        work[i + n * ldwork] = sn * work[(i + 1) * ldwork];
                    }
                    n2 = 2;
                    nn = 2 * (n - 1);
                }

                /* Estimate norm(inv(C**T)) */
                est = ZERO;
                kase = 0;
                for (;;) {
                    slacn2(nn, &work[(n + 1) * ldwork], &work[(n + 3) * ldwork],
                           iwork, &est, &kase, isave);
                    if (kase == 0)
                        break;
                    if (kase == 1) {
                        if (n2 == 1) {
                            /* Real eigenvalue: solve C**T*x = scale*c. */
                            slaqtr(1, 1, n - 1, &work[1 + ldwork],
                                   ldwork, dummy, dumm, &scale,
                                   &work[(n + 3) * ldwork], &work[(n + 5) * ldwork], &ierr);
                        } else {
                            /* Complex eigenvalue: solve
                             * C**T*(p+iq) = scale*(c+id) in real arithmetic. */
                            slaqtr(1, 0, n - 1, &work[1 + ldwork],
                                   ldwork, &work[n * ldwork], mu, &scale,
                                   &work[(n + 3) * ldwork], &work[(n + 5) * ldwork], &ierr);
                        }
                    } else {
                        if (n2 == 1) {
                            /* Real eigenvalue: solve C*x = scale*c. */
                            slaqtr(0, 1, n - 1, &work[1 + ldwork],
                                   ldwork, dummy, dumm, &scale,
                                   &work[(n + 3) * ldwork], &work[(n + 5) * ldwork], &ierr);
                        } else {
                            /* Complex eigenvalue: solve
                             * C*(p+iq) = scale*(c+id) in real arithmetic. */
                            slaqtr(0, 0, n - 1, &work[1 + ldwork],
                                   ldwork, &work[n * ldwork], mu, &scale,
                                   &work[(n + 3) * ldwork], &work[(n + 5) * ldwork], &ierr);
                        }
                    }
                }
            }

            sep[ks] = scale / ((est > smlnum) ? est : smlnum);
            if (pair)
                sep[ks + 1] = sep[ks];
        }

        if (pair)
            ks++;
    }
}
