/**
 * @file chgeqz.c
 * @brief CHGEQZ computes the eigenvalues of a complex matrix pair (H,T) using the single-shift QZ method.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CHGEQZ computes the eigenvalues of a complex matrix pair (H,T),
 * where H is an upper Hessenberg matrix and T is upper triangular,
 * using the single-shift QZ method.
 * Matrix pairs of this type are produced by the reduction to
 * generalized upper Hessenberg form of a complex matrix pair (A,B):
 * @rst
 * .. code-block:: text
 *
 *     A = Q1*H*Z1**H,  B = Q1*T*Z1**H,
 * @endrst
 * as computed by CGGHRD.
 *
 * If `job='S'`, then the Hessenberg-triangular pair (H,T) is
 * also reduced to generalized Schur form,
 * @rst
 * .. code-block:: text
 *
 *     H = Q*S*Z**H,  T = Q*P*Z**H,
 * @endrst
 * where Q and Z are unitary matrices and S and P are upper triangular.
 *
 * Optionally, the unitary matrix Q from the generalized Schur
 * factorization may be postmultiplied into an input matrix Q1, and the
 * unitary matrix Z may be postmultiplied into an input matrix Z1.
 * If Q1 and Z1 are the unitary matrices from CGGHRD that reduced
 * the matrix pair (A,B) to generalized Hessenberg form, then the output
 * matrices Q1*Q and Z1*Z are the unitary factors from the generalized
 * Schur factorization of (A,B):
 * @rst
 * .. code-block:: text
 *
 *     A = (Q1*Q)*S*(Z1*Z)**H,  B = (Q1*Q)*P*(Z1*Z)**H.
 * @endrst
 * To avoid overflow, eigenvalues of the matrix pair (H,T)
 * (equivalently, of (A,B)) are computed as a pair of complex values
 * (alpha,beta). If beta is nonzero, lambda = alpha / beta is an
 * eigenvalue of the generalized nonsymmetric eigenvalue problem (GNEP)
 * @rst
 * .. code-block:: text
 *
 *     A*x = lambda*B*x
 * @endrst
 * and if alpha is nonzero, mu = beta / alpha is an eigenvalue of the
 * alternate form of the GNEP
 * @rst
 * .. code-block:: text
 *
 *     mu*A*y = B*y.
 * @endrst
 * The values of alpha and beta for the i-th eigenvalue can be read
 * directly from the generalized Schur form: alpha = S(i,i),
 * beta = P(i,i).
 *
 * @param[in]     job
 *                        - `'E'`: Compute eigenvalues only;
 *                        - `'S'`: Compute eigenvalues and the Schur form.
 * @param[in]     compq
 *                        - `'N'`: Left Schur vectors (Q) are not computed;
 *                        - `'I'`: `Q` is initialized to the unit matrix and the matrix Q
 *                          of left Schur vectors of (H,T) is returned;
 *                        - `'V'`: `Q` must contain a unitary matrix Q1 on entry and
 *                          the product Q1*Q is returned.
 * @param[in]     compz
 *                        - `'N'`: Right Schur vectors (Z) are not computed;
 *                        - `'I'`: `Z` is initialized to the unit matrix and the matrix Z
 *                          of right Schur vectors of (H,T) is returned;
 *                        - `'V'`: `Z` must contain a unitary matrix Z1 on entry and
 *                          the product Z1*Z is returned.
 * @param[in]     n       The order of the matrices H, T, Q, and Z. `n>=0`.
 * @param[in]     ilo
 * @param[in]     ihi     `ilo` and `ihi` mark the rows and columns of H which are in
 *                        Hessenberg form. It is assumed that A is already upper
 *                        triangular in rows and columns `0:ilo-1` and `ihi+1:n-1`.
 *                        If `n>0`, `0<=ilo<=ihi<=n-1`; if `n=0`, `ilo=0` and `ihi=-1`.
 * @param[in,out] H       Array of dimension (`ldh`, `n`).
 *                        On entry, the `n`-by-`n` upper Hessenberg matrix H.
 *                        On exit, if `job='S'`, `H` contains the upper triangular
 *                        matrix S from the generalized Schur factorization.
 *                        If `job='E'`, the diagonal of `H` matches that of S, but
 *                        the rest of `H` is unspecified.
 * @param[in]     ldh     The leading dimension of the array `H`. `ldh>=max(1,n)`.
 * @param[in,out] T       Array of dimension (`ldt`, `n`).
 *                        On entry, the `n`-by-`n` upper triangular matrix T.
 *                        On exit, if `job='S'`, `T` contains the upper triangular
 *                        matrix P from the generalized Schur factorization.
 *                        If `job='E'`, the diagonal of `T` matches that of P, but
 *                        the rest of `T` is unspecified.
 * @param[in]     ldt     The leading dimension of the array `T`. `ldt>=max(1,n)`.
 * @param[out]    alpha   Array of dimension (`n`).
 *                        The complex scalars alpha that define the eigenvalues of
 *                        GNEP. `alpha[i]` = S(i,i) in the generalized Schur
 *                        factorization.
 * @param[out]    beta    Array of dimension (`n`).
 *                        The real non-negative scalars beta that define the
 *                        eigenvalues of GNEP. `beta[i]` = P(i,i) in the generalized
 *                        Schur factorization.
 *                        Together, the quantities alpha = `alpha[j]` and beta = `beta[j]`
 *                        represent eigenvalue j of the matrix pair (A,B), in
 *                        one of the forms lambda = alpha/beta or mu = beta/alpha.
 *                        Since either lambda or mu may overflow, they should not,
 *                        in general, be computed.
 * @param[in,out] Q       Array of dimension (`ldq`, `n`).
 *                        On entry, if `compq='V'`, the unitary matrix Q1 used in the
 *                        reduction of (A,B) to generalized Hessenberg form.
 *                        On exit, if `compq='I'`, the unitary matrix of left Schur
 *                        vectors of (H,T), and if `compq='V'`, the unitary matrix of
 *                        left Schur vectors of (A,B).
 *                        Not referenced if `compq='N'`.
 * @param[in]     ldq     The leading dimension of the array `Q`. `ldq>=1`.
 *                        If `compq='V'` or `'I'`, then `ldq>=n`.
 * @param[in,out] Z       Array of dimension (`ldz`, `n`).
 *                        On entry, if `compz='V'`, the unitary matrix Z1 used in the
 *                        reduction of (A,B) to generalized Hessenberg form.
 *                        On exit, if `compz='I'`, the unitary matrix of right Schur
 *                        vectors of (H,T), and if `compz='V'`, the unitary matrix of
 *                        right Schur vectors of (A,B).
 *                        Not referenced if `compz='N'`.
 * @param[in]     ldz     The leading dimension of the array `Z`. `ldz>=1`.
 *                        If `compz='V'` or `'I'`, then `ldz>=n`.
 * @param[out]    work    Array of dimension (`max(1,lwork)`).
 *                        On exit, if `info>=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The dimension of the array `work`. `lwork>=max(1,n)`.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` array, returns
 *                        this value as the first entry of the `work` array, and no error
 *                        message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork   Array of dimension (`n`).
 * @param[out]    info
 *                        - `info=0`: successful exit
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                        - `info=1,...,n`: the QZ iteration did not converge. (H,T) is not
 *                          in Schur form, but `alpha[i]` and `beta[i]`,
 *                          `i=info,...,n-1` should be correct.
 *                        - `info=2*n+1`: the shift calculation failed. (H,T) is not
 *                          in Schur form.
 *
 * @par Further Details:
 * @rst
 * We assume that complex ABS works as long as its value is less than
 * overflow.
 * @endrst
 *
 * @par References:
 * @rst
 * C.B. Moler & G.W. Stewart, "An Algorithm for Generalized Matrix
 * Eigenvalue Problems", SIAM J. Numer. Anal., 10(1973),
 * pp. 241--256.
 * https://doi.org/10.1137/0710024
 * @endrst
 */
void chgeqz(
    const char* job,
    const char* compq,
    const char* compz,
    const INT n,
    const INT ilo,
    const INT ihi,
    c64* restrict H,
    const INT ldh,
    c64* restrict T,
    const INT ldt,
    c64* restrict alpha,
    c64* restrict beta,
    c64* restrict Q,
    const INT ldq,
    c64* restrict Z,
    const INT ldz,
    c64* restrict work,
    const INT lwork,
    f32* restrict rwork,
    INT* info)
{
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 HALF = 0.5f;

    INT ilazr2, ilazro, ilq = 0, ilschr = 0, ilz = 0, lquery;
    INT icompq, icompz, ifirst, ifrstm, iiter, ilast;
    INT ilastm, in, ischur, istart, j, jc, jch, jiter;
    INT jr, maxit;
    f32 absb, anorm, ascale, atol, bnorm, bscale, btol;
    f32 c, safmin, temp, temp2, tempr, ulp;
    c64 ad11, ad12, ad21, ad22, abi22, abi12;
    c64 ctemp, ctemp2, ctemp3, eshift, s, shift;
    c64 signbc, u12, x, y;

    /* Decode JOB, COMPQ, COMPZ */

    if (job[0] == 'E' || job[0] == 'e') {
        ilschr = 0;
        ischur = 1;
    } else if (job[0] == 'S' || job[0] == 's') {
        ilschr = 1;
        ischur = 2;
    } else {
        ilschr = 1;
        ischur = 0;
    }

    if (compq[0] == 'N' || compq[0] == 'n') {
        ilq = 0;
        icompq = 1;
    } else if (compq[0] == 'V' || compq[0] == 'v') {
        ilq = 1;
        icompq = 2;
    } else if (compq[0] == 'I' || compq[0] == 'i') {
        ilq = 1;
        icompq = 3;
    } else {
        ilq = 1;
        icompq = 0;
    }

    if (compz[0] == 'N' || compz[0] == 'n') {
        ilz = 0;
        icompz = 1;
    } else if (compz[0] == 'V' || compz[0] == 'v') {
        ilz = 1;
        icompz = 2;
    } else if (compz[0] == 'I' || compz[0] == 'i') {
        ilz = 1;
        icompz = 3;
    } else {
        ilz = 1;
        icompz = 0;
    }

    /* Check Argument Values */
    *info = 0;
    work[0] = CMPLXF((f32)(1 > n ? 1 : n), 0.0f);
    lquery = (lwork == -1);
    if (ischur == 0) {
        *info = -1;
    } else if (icompq == 0) {
        *info = -2;
    } else if (icompz == 0) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (ilo < 0) {
        *info = -5;
    } else if (ihi > n - 1 || ihi < ilo - 1) {
        *info = -6;
    } else if (ldh < n) {
        *info = -8;
    } else if (ldt < n) {
        *info = -10;
    } else if (ldq < 1 || (ilq && ldq < n)) {
        *info = -14;
    } else if (ldz < 1 || (ilz && ldz < n)) {
        *info = -16;
    } else if (lwork < (1 > n ? 1 : n) && !lquery) {
        *info = -18;
    }
    if (*info != 0) {
        xerbla("CHGEQZ", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (n <= 0) {
        work[0] = CONE;
        return;
    }

    /* Initialize Q and Z */

    if (icompq == 3)
        claset("F", n, n, CZERO, CONE, Q, ldq);
    if (icompz == 3)
        claset("F", n, n, CZERO, CONE, Z, ldz);

    /* Machine Constants */

    in = ihi + 1 - ilo;
    safmin = slamch("S");
    ulp = slamch("E") * slamch("B");
    anorm = clanhs("F", in, &H[ilo + ilo * ldh], ldh, rwork);
    bnorm = clanhs("F", in, &T[ilo + ilo * ldt], ldt, rwork);
    atol = (safmin > ulp * anorm) ? safmin : ulp * anorm;
    btol = (safmin > ulp * bnorm) ? safmin : ulp * bnorm;
    ascale = ONE / ((safmin > anorm) ? safmin : anorm);
    bscale = ONE / ((safmin > bnorm) ? safmin : bnorm);

    /* Set Eigenvalues IHI+1:N */
    for (j = ihi + 1; j < n; j++) {
        absb = cabsf(T[j + j * ldt]);
        if (absb > safmin) {
            signbc = conjf(T[j + j * ldt] / absb);
            T[j + j * ldt] = CMPLXF(absb, 0.0f);
            if (ilschr) {
                cblas_cscal(j, &signbc, &T[0 + j * ldt], 1);
                cblas_cscal(j + 1, &signbc, &H[0 + j * ldh], 1);
            } else {
                cblas_cscal(1, &signbc, &H[j + j * ldh], 1);
            }
            if (ilz)
                cblas_cscal(n, &signbc, &Z[0 + j * ldz], 1);
        } else {
            T[j + j * ldt] = CZERO;
        }
        alpha[j] = H[j + j * ldh];
        beta[j] = T[j + j * ldt];
    }

    /* If IHI < ILO, skip QZ steps */

    if (ihi < ilo)
        goto L190;

    /* MAIN QZ ITERATION LOOP */

    ilast = ihi;
    if (ilschr) {
        ifrstm = 0;
        ilastm = n - 1;
    } else {
        ifrstm = ilo;
        ilastm = ihi;
    }
    iiter = 0;
    eshift = CZERO;
    maxit = 30 * (ihi - ilo + 1);

    for (jiter = 1; jiter <= maxit; jiter++) {

        /* Check for too many iterations. */

        if (jiter > maxit)
            goto L180;

        /* Split the matrix if possible.
         *
         * Two tests:
         *    1: H(j,j-1)=0  or  j=ILO
         *    2: T(j,j)=0
         *
         * Special case: j=ILAST
         */

        if (ilast == ilo) {
            goto L60;
        } else {
            temp = ulp * (cabs1f(H[ilast + ilast * ldh]) + cabs1f(H[(ilast - 1) + (ilast - 1) * ldh]));
            temp = (safmin > temp) ? safmin : temp;
            if (cabs1f(H[ilast + (ilast - 1) * ldh]) <= temp) {
                H[ilast + (ilast - 1) * ldh] = CZERO;
                goto L60;
            }
        }

        if (cabsf(T[ilast + ilast * ldt]) <= btol) {
            T[ilast + ilast * ldt] = CZERO;
            goto L50;
        }

        /* General case: j<ILAST */

        for (j = ilast - 1; j >= ilo; j--) {

            /* Test 1: for H(j,j-1)=0 or j=ILO */

            if (j == ilo) {
                ilazro = 1;
            } else {
                temp = ulp * (cabs1f(H[j + j * ldh]) + cabs1f(H[(j - 1) + (j - 1) * ldh]));
                temp = (safmin > temp) ? safmin : temp;
                if (cabs1f(H[j + (j - 1) * ldh]) <= temp) {
                    H[j + (j - 1) * ldh] = CZERO;
                    ilazro = 1;
                } else {
                    ilazro = 0;
                }
            }

            /* Test 2: for T(j,j)=0 */

            if (cabsf(T[j + j * ldt]) < btol) {
                T[j + j * ldt] = CZERO;

                /* Test 1a: Check for 2 consecutive small subdiagonals in A */

                ilazr2 = 0;
                if (!ilazro) {
                    if (cabs1f(H[j + (j - 1) * ldh]) * (ascale * cabs1f(H[(j + 1) + j * ldh]))
                        <= cabs1f(H[j + j * ldh]) * (ascale * atol))
                        ilazr2 = 1;
                }

                if (ilazro || ilazr2) {
                    for (jch = j; jch < ilast; jch++) {
                        ctemp = H[jch + jch * ldh];
                        clartg(ctemp, H[(jch + 1) + jch * ldh], &c, &s,
                               &H[jch + jch * ldh]);
                        H[(jch + 1) + jch * ldh] = CZERO;
                        crot(ilastm - jch, &H[jch + (jch + 1) * ldh], ldh,
                             &H[(jch + 1) + (jch + 1) * ldh], ldh, c, s);
                        crot(ilastm - jch, &T[jch + (jch + 1) * ldt], ldt,
                             &T[(jch + 1) + (jch + 1) * ldt], ldt, c, s);
                        if (ilq)
                            crot(n, &Q[0 + jch * ldq], 1, &Q[0 + (jch + 1) * ldq], 1,
                                 c, conjf(s));
                        if (ilazr2)
                            H[jch + (jch - 1) * ldh] = H[jch + (jch - 1) * ldh] * c;
                        ilazr2 = 0;
                        if (cabs1f(T[(jch + 1) + (jch + 1) * ldt]) >= btol) {
                            if (jch + 1 >= ilast) {
                                goto L60;
                            } else {
                                ifirst = jch + 1;
                                goto L70;
                            }
                        }
                        T[(jch + 1) + (jch + 1) * ldt] = CZERO;
                    }
                    goto L50;
                } else {

                    /* Only test 2 passed -- chase the zero to T(ILAST,ILAST)
                     * Then process as in the case T(ILAST,ILAST)=0
                     */

                    for (jch = j; jch < ilast; jch++) {
                        ctemp = T[jch + (jch + 1) * ldt];
                        clartg(ctemp, T[(jch + 1) + (jch + 1) * ldt], &c, &s,
                               &T[jch + (jch + 1) * ldt]);
                        T[(jch + 1) + (jch + 1) * ldt] = CZERO;
                        if (jch < ilastm - 1)
                            crot(ilastm - jch - 1, &T[jch + (jch + 2) * ldt], ldt,
                                 &T[(jch + 1) + (jch + 2) * ldt], ldt, c, s);
                        crot(ilastm - jch + 2, &H[jch + (jch - 1) * ldh], ldh,
                             &H[(jch + 1) + (jch - 1) * ldh], ldh, c, s);
                        if (ilq)
                            crot(n, &Q[0 + jch * ldq], 1, &Q[0 + (jch + 1) * ldq], 1,
                                 c, conjf(s));
                        ctemp = H[(jch + 1) + jch * ldh];
                        clartg(ctemp, H[(jch + 1) + (jch - 1) * ldh], &c, &s,
                               &H[(jch + 1) + jch * ldh]);
                        H[(jch + 1) + (jch - 1) * ldh] = CZERO;
                        crot(jch + 1 - ifrstm, &H[ifrstm + jch * ldh], 1,
                             &H[ifrstm + (jch - 1) * ldh], 1, c, s);
                        crot(jch - ifrstm, &T[ifrstm + jch * ldt], 1,
                             &T[ifrstm + (jch - 1) * ldt], 1, c, s);
                        if (ilz)
                            crot(n, &Z[0 + jch * ldz], 1, &Z[0 + (jch - 1) * ldz], 1,
                                 c, s);
                    }
                    goto L50;
                }
            } else if (ilazro) {

                /* Only test 1 passed -- work on J:ILAST */

                ifirst = j;
                goto L70;
            }

            /* Neither test passed -- try next J */

        }

        /* (Drop-through is "impossible") */

        *info = 2 * n + 1;
        goto L210;

        /* T(ILAST,ILAST)=0 -- clear H(ILAST,ILAST-1) to split off a
         * 1x1 block.
         */

L50:
        ctemp = H[ilast + ilast * ldh];
        clartg(ctemp, H[ilast + (ilast - 1) * ldh], &c, &s,
               &H[ilast + ilast * ldh]);
        H[ilast + (ilast - 1) * ldh] = CZERO;
        crot(ilast - ifrstm, &H[ifrstm + ilast * ldh], 1,
             &H[ifrstm + (ilast - 1) * ldh], 1, c, s);
        crot(ilast - ifrstm, &T[ifrstm + ilast * ldt], 1,
             &T[ifrstm + (ilast - 1) * ldt], 1, c, s);
        if (ilz)
            crot(n, &Z[0 + ilast * ldz], 1, &Z[0 + (ilast - 1) * ldz], 1, c, s);

        /* H(ILAST,ILAST-1)=0 -- Standardize B, set ALPHA and BETA */

L60:
        absb = cabsf(T[ilast + ilast * ldt]);
        if (absb > safmin) {
            signbc = conjf(T[ilast + ilast * ldt] / absb);
            T[ilast + ilast * ldt] = CMPLXF(absb, 0.0f);
            if (ilschr) {
                cblas_cscal(ilast - ifrstm, &signbc, &T[ifrstm + ilast * ldt], 1);
                cblas_cscal(ilast + 1 - ifrstm, &signbc, &H[ifrstm + ilast * ldh], 1);
            } else {
                cblas_cscal(1, &signbc, &H[ilast + ilast * ldh], 1);
            }
            if (ilz)
                cblas_cscal(n, &signbc, &Z[0 + ilast * ldz], 1);
        } else {
            T[ilast + ilast * ldt] = CZERO;
        }
        alpha[ilast] = H[ilast + ilast * ldh];
        beta[ilast] = T[ilast + ilast * ldt];

        /* Go to next block -- exit if finished. */

        ilast = ilast - 1;
        if (ilast < ilo)
            goto L190;

        /* Reset counters */

        iiter = 0;
        eshift = CZERO;
        if (!ilschr) {
            ilastm = ilast;
            if (ifrstm > ilast)
                ifrstm = ilo;
        }
        continue;

        /* QZ step
         *
         * This iteration only involves rows/columns IFIRST:ILAST.  We
         * assume IFIRST < ILAST, and that the diagonal of B is non-zero.
         */

L70:
        iiter = iiter + 1;
        if (!ilschr) {
            ifrstm = ifirst;
        }

        /* Compute the Shift.
         *
         * At this point, IFIRST < ILAST, and the diagonal elements of
         * T(IFIRST:ILAST,IFIRST,ILAST) are larger than BTOL (in
         * magnitude)
         */

        if ((iiter / 10) * 10 != iiter) {

            /* The Wilkinson shift (AEP p.512), i.e., the eigenvalue of
             * the bottom-right 2x2 block of A inv(B) which is nearest to
             * the bottom-right element.
             *
             * We factor B as U*D, where U has unit diagonals, and
             * compute (A*inv(D))*inv(U).
             */

            u12 = (bscale * T[(ilast - 1) + ilast * ldt]) /
                  (bscale * T[ilast + ilast * ldt]);
            ad11 = (ascale * H[(ilast - 1) + (ilast - 1) * ldh]) /
                   (bscale * T[(ilast - 1) + (ilast - 1) * ldt]);
            ad21 = (ascale * H[ilast + (ilast - 1) * ldh]) /
                   (bscale * T[(ilast - 1) + (ilast - 1) * ldt]);
            ad12 = (ascale * H[(ilast - 1) + ilast * ldh]) /
                   (bscale * T[ilast + ilast * ldt]);
            ad22 = (ascale * H[ilast + ilast * ldh]) /
                   (bscale * T[ilast + ilast * ldt]);
            abi22 = ad22 - u12 * ad21;
            abi12 = ad12 - u12 * ad11;

            shift = abi22;
            ctemp = csqrtf(abi12) * csqrtf(ad21);
            temp = cabs1f(ctemp);
            if (ctemp != ZERO) {
                x = HALF * (ad11 - shift);
                temp2 = cabs1f(x);
                temp = (temp > cabs1f(x)) ? temp : cabs1f(x);
                y = temp * csqrtf((x / temp) * (x / temp) + (ctemp / temp) * (ctemp / temp));
                if (temp2 > ZERO) {
                    if (crealf(x / temp2) * crealf(y) +
                        cimagf(x / temp2) * cimagf(y) < ZERO)
                        y = -y;
                }
                shift = shift - ctemp * cladiv(ctemp, (x + y));
            }
        } else {

            /* Exceptional shift.  Chosen for no particularly good reason. */

            if ((iiter / 20) * 20 == iiter &&
                bscale * cabs1f(T[ilast + ilast * ldt]) > safmin) {
                eshift = eshift + (ascale * H[ilast + ilast * ldh]) /
                                  (bscale * T[ilast + ilast * ldt]);
            } else {
                eshift = eshift + (ascale * H[ilast + (ilast - 1) * ldh]) /
                                  (bscale * T[(ilast - 1) + (ilast - 1) * ldt]);
            }
            shift = eshift;
        }

        /* Now check for two consecutive small subdiagonals. */

        for (j = ilast - 1; j >= ifirst + 1; j--) {
            istart = j;
            ctemp = ascale * H[j + j * ldh] - shift * (bscale * T[j + j * ldt]);
            temp = cabs1f(ctemp);
            temp2 = ascale * cabs1f(H[(j + 1) + j * ldh]);
            tempr = (temp > temp2) ? temp : temp2;
            if (tempr < ONE && tempr != ZERO) {
                temp = temp / tempr;
                temp2 = temp2 / tempr;
            }
            if (cabs1f(H[j + (j - 1) * ldh]) * temp2 <= temp * atol)
                goto L90;
        }

        istart = ifirst;
        ctemp = ascale * H[ifirst + ifirst * ldh] -
                shift * (bscale * T[ifirst + ifirst * ldt]);
L90:

        /* Do an implicit-shift QZ sweep.
         *
         * Initial Q
         */

        ctemp2 = ascale * H[(istart + 1) + istart * ldh];
        clartg(ctemp, ctemp2, &c, &s, &ctemp3);

        /* Sweep */

        for (j = istart; j < ilast; j++) {
            if (j > istart) {
                ctemp = H[j + (j - 1) * ldh];
                clartg(ctemp, H[(j + 1) + (j - 1) * ldh], &c, &s, &H[j + (j - 1) * ldh]);
                H[(j + 1) + (j - 1) * ldh] = CZERO;
            }

            for (jc = j; jc <= ilastm; jc++) {
                ctemp = c * H[j + jc * ldh] + s * H[(j + 1) + jc * ldh];
                H[(j + 1) + jc * ldh] = -conjf(s) * H[j + jc * ldh] + c * H[(j + 1) + jc * ldh];
                H[j + jc * ldh] = ctemp;
                ctemp2 = c * T[j + jc * ldt] + s * T[(j + 1) + jc * ldt];
                T[(j + 1) + jc * ldt] = -conjf(s) * T[j + jc * ldt] + c * T[(j + 1) + jc * ldt];
                T[j + jc * ldt] = ctemp2;
            }
            if (ilq) {
                for (jr = 0; jr < n; jr++) {
                    ctemp = c * Q[jr + j * ldq] + conjf(s) * Q[jr + (j + 1) * ldq];
                    Q[jr + (j + 1) * ldq] = -s * Q[jr + j * ldq] + c * Q[jr + (j + 1) * ldq];
                    Q[jr + j * ldq] = ctemp;
                }
            }

            ctemp = T[(j + 1) + (j + 1) * ldt];
            clartg(ctemp, T[(j + 1) + j * ldt], &c, &s, &T[(j + 1) + (j + 1) * ldt]);
            T[(j + 1) + j * ldt] = CZERO;

            {
                INT jrmax = (j + 2 < ilast) ? j + 2 : ilast;
                for (jr = ifrstm; jr <= jrmax; jr++) {
                    ctemp = c * H[jr + (j + 1) * ldh] + s * H[jr + j * ldh];
                    H[jr + j * ldh] = -conjf(s) * H[jr + (j + 1) * ldh] + c * H[jr + j * ldh];
                    H[jr + (j + 1) * ldh] = ctemp;
                }
            }
            for (jr = ifrstm; jr <= j; jr++) {
                ctemp = c * T[jr + (j + 1) * ldt] + s * T[jr + j * ldt];
                T[jr + j * ldt] = -conjf(s) * T[jr + (j + 1) * ldt] + c * T[jr + j * ldt];
                T[jr + (j + 1) * ldt] = ctemp;
            }
            if (ilz) {
                for (jr = 0; jr < n; jr++) {
                    ctemp = c * Z[jr + (j + 1) * ldz] + s * Z[jr + j * ldz];
                    Z[jr + j * ldz] = -conjf(s) * Z[jr + (j + 1) * ldz] + c * Z[jr + j * ldz];
                    Z[jr + (j + 1) * ldz] = ctemp;
                }
            }
        }

        continue;

    }

    /* Drop-through = non-convergence */

L180:
    *info = ilast + 1;
    goto L210;

    /* Successful completion of all QZ steps */

L190:

    /* Set Eigenvalues 1:ILO-1 */

    for (j = 0; j < ilo; j++) {
        absb = cabsf(T[j + j * ldt]);
        if (absb > safmin) {
            signbc = conjf(T[j + j * ldt] / absb);
            T[j + j * ldt] = CMPLXF(absb, 0.0f);
            if (ilschr) {
                cblas_cscal(j, &signbc, &T[0 + j * ldt], 1);
                cblas_cscal(j + 1, &signbc, &H[0 + j * ldh], 1);
            } else {
                cblas_cscal(1, &signbc, &H[j + j * ldh], 1);
            }
            if (ilz)
                cblas_cscal(n, &signbc, &Z[0 + j * ldz], 1);
        } else {
            T[j + j * ldt] = CZERO;
        }
        alpha[j] = H[j + j * ldh];
        beta[j] = T[j + j * ldt];
    }

    /* Normal Termination */

    *info = 0;

    /* Exit (other than argument error) -- return optimal workspace size */

L210:
    work[0] = CMPLXF((f32)n, 0.0f);
    return;
}
