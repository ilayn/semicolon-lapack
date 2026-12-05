/**
 * @file claqz0.c
 * @brief CLAQZ0 computes the eigenvalues of a complex matrix pair (H,T) using multishift QZ.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"

/**
 * CLAQZ0 computes the eigenvalues of a complex matrix pair (H,T),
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
 * If `wants='S'`, then the Hessenberg-triangular pair (H,T) is
 * also reduced to generalized Schur form,
 * @rst
 * .. code-block:: text
 *
 *     H = Q*S*Z**H,  T = Q*P*Z**H,
 * @endrst
 * where Q and Z are unitary matrices, P and S are upper triangular
 * matrices.
 *
 * Optionally, the unitary matrix Q from the generalized Schur
 * factorization may be postmultiplied into an input matrix Q1, and the
 * unitary matrix Z may be postmultiplied into an input matrix Z1.
 * If Q1 and Z1 are the unitary matrices from CGGHRD that reduced
 * the matrix pair (A,B) to generalized upper Hessenberg form, then the
 * output matrices Q1*Q and Z1*Z are the unitary factors from the
 * generalized Schur factorization of (A,B):
 * @rst
 * .. code-block:: text
 *
 *     A = (Q1*Q)*S*(Z1*Z)**H,  B = (Q1*Q)*P*(Z1*Z)**H.
 * @endrst
 * To avoid overflow, eigenvalues of the matrix pair (H,T) (equivalently,
 * of (A,B)) are computed as a pair of values (alpha,beta), where alpha is
 * complex and beta real.
 * If beta is nonzero, lambda = alpha / beta is an eigenvalue of the
 * generalized nonsymmetric eigenvalue problem (GNEP)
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
 * Eigenvalues can be read directly from the generalized Schur
 * form:
 * @rst
 * .. code-block:: text
 *
 *     alpha = S(i,i), beta = P(i,i).
 * @endrst
 *
 * @param[in]     wants
 *                         - `'E'`: Compute eigenvalues only;
 *                         - `'S'`: Compute eigenvalues and the Schur form.
 * @param[in]     wantq
 *                         - `'N'`: Left Schur vectors (Q) are not computed;
 *                         - `'I'`: `Q` is initialized to the unit matrix and the matrix Q
 *                           of left Schur vectors of (A,B) is returned;
 *                         - `'V'`: `Q` must contain a unitary matrix Q1 on entry and
 *                           the product Q1*Q is returned.
 * @param[in]     wantz
 *                         - `'N'`: Right Schur vectors (Z) are not computed;
 *                         - `'I'`: `Z` is initialized to the unit matrix and the matrix Z
 *                           of right Schur vectors of (A,B) is returned;
 *                         - `'V'`: `Z` must contain a unitary matrix Z1 on entry and
 *                           the product Z1*Z is returned.
 * @param[in]     n        The order of the matrices A, B, Q, and Z. `n>=0`.
 * @param[in]     ilo
 * @param[in]     ihi      `ilo` and `ihi` mark the rows and columns of A which are in
 *                         Hessenberg form. It is assumed that A is already upper
 *                         triangular in rows and columns `0:ilo-1` and `ihi+1:n-1`.
 *                         If `n>0`, `0<=ilo<=ihi<=n-1`; if `n=0`, `ilo=0` and `ihi=-1`.
 * @param[in,out] A        Array of dimension (`lda`, `n`).
 *                         On entry, the `n`-by-`n` upper Hessenberg matrix A.
 *                         On exit, if `wants='S'`, `A` contains the upper triangular
 *                         matrix S from the generalized Schur factorization.
 *                         If `wants='E'`, the diagonal blocks of `A` match those of S, but
 *                         the rest of `A` is unspecified.
 * @param[in]     lda      The leading dimension of the array `A`. `lda>=n`.
 * @param[in,out] B        Array of dimension (`ldb`, `n`).
 *                         On entry, the `n`-by-`n` upper triangular matrix B.
 *                         On exit, if `wants='S'`, `B` contains the upper triangular
 *                         matrix P from the generalized Schur factorization;
 *                         If `wants='E'`, the diagonal blocks of `B` match those of P, but
 *                         the rest of `B` is unspecified.
 * @param[in]     ldb      The leading dimension of the array `B`. `ldb>=n`.
 * @param[out]    alpha    Array of dimension (`n`).
 *                         Each scalar alpha defining an eigenvalue
 *                         of GNEP.
 * @param[out]    beta     Array of dimension (`n`).
 *                         The scalars beta that define the eigenvalues of GNEP.
 *                         Together, the quantities alpha = `alpha[j]` and
 *                         beta = `beta[j]` represent eigenvalue j of the matrix
 *                         pair (A,B), in one of the forms lambda = alpha/beta or
 *                         mu = beta/alpha. Since either lambda or mu may overflow,
 *                         they should not, in general, be computed.
 * @param[in,out] Q        Array of dimension (`ldq`, `n`).
 *                         On entry, if `wantq='V'`, the unitary matrix Q1 used in
 *                         the reduction of (A,B) to generalized Hessenberg form.
 *                         On exit, if `wantq='I'`, the unitary matrix of left Schur
 *                         vectors of (A,B), and if `wantq='V'`, the unitary matrix
 *                         of left Schur vectors of (A,B).
 *                         Not referenced if `wantq='N'`.
 * @param[in]     ldq      The leading dimension of the array `Q`. `ldq>=1`.
 *                         If `wantq='V'` or `'I'`, then `ldq>=n`.
 * @param[in,out] Z        Array of dimension (`ldz`, `n`).
 *                         On entry, if `wantz='V'`, the unitary matrix Z1 used in
 *                         the reduction of (A,B) to generalized Hessenberg form.
 *                         On exit, if `wantz='I'`, the unitary matrix of
 *                         right Schur vectors of (H,T), and if `wantz='V'`, the
 *                         unitary matrix of right Schur vectors of (A,B).
 *                         Not referenced if `wantz='N'`.
 * @param[in]     ldz      The leading dimension of the array `Z`. `ldz>=1`.
 *                         If `wantz='V'` or `'I'`, then `ldz>=n`.
 * @param[out]    work     Array of dimension (`max(1,lwork)`).
 *                         On exit, if `info>=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork    The dimension of the array `work`. `lwork>=max(1,n)`.
 *                         If `lwork=-1`, then a workspace query is assumed; the routine
 *                         only calculates the optimal size of the `work` array, returns
 *                         this value as the first entry of the `work` array, and no error
 *                         message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork    Array of dimension (`n`).
 * @param[in]     rec      `rec` indicates the current recursion level. Should be set
 *                         to 0 on first call.
 * @param[out]    info
 *                         - `info=0`: successful exit
 *                         - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                         - `info=1,...,n`: the QZ iteration did not converge. (A,B) is not
 *                           in Schur form, but `alpha[i]` and
 *                           `beta[i]`, `i=info,...,n-1` should be correct.
 *
 * @par References:
 * @rst
 * [1] C.B. Moler & G.W. Stewart, "An Algorithm for Generalized Matrix
 * Eigenvalue Problems", SIAM J. Numer. Anal., 10(1973),
 * pp. 241--256.
 * https://doi.org/10.1137/0710024
 *
 * [2] B. Kagstrom, D. Kressner, "Multishift Variants of the QZ
 * Algorithm with Aggressive Early Deflation", SIAM J. Numer.
 * Anal., 29(2006), pp. 199--227.
 * https://doi.org/10.1137/05064521X
 *
 * [3] T. Steel, D. Camps, K. Meerbergen, R. Vandebril "A multishift,
 * multipole rational QZ method with aggressive early deflation"
 * https://doi.org/10.1137/19M1249631
 * @endrst
 */
void claqz0(
    const char* wants,
    const char* wantq,
    const char* wantz,
    const INT n,
    const INT ilo,
    const INT ihi,
    c64* restrict A,
    const INT lda,
    c64* restrict B,
    const INT ldb,
    c64* restrict alpha,
    c64* restrict beta,
    c64* restrict Q,
    const INT ldq,
    c64* restrict Z,
    const INT ldz,
    c64* restrict work,
    const INT lwork,
    f32* restrict rwork,
    const INT rec,
    INT* info)
{
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 CONE = CMPLXF(1.0f, 0.0f);

    f32 smlnum, ulp, safmin, c1, tempr;
    f32 bnorm, btol;
    c64 eshift, s1, temp;
    INT istart, istop, iiter, maxit, istart2, k, nshifts;
    INT nblock, nw, nmin, nibble, n_undeflated, n_deflated;
    INT ns, sweep_info, shiftpos, lworkreq, k2, istartm;
    INT istopm, iwants, iwantq, iwantz, norm_info, aed_info;
    INT nwr, nbr, nsr, itemp1, itemp2, rcost;
    INT ilschur = 0, ilq = 0, ilz = 0;
    char jbcmpz[4];

    /* Decode wantS, wantQ, wantZ */
    if (wants[0] == 'E' || wants[0] == 'e') {
        ilschur = 0;
        iwants = 1;
    } else if (wants[0] == 'S' || wants[0] == 's') {
        ilschur = 1;
        iwants = 2;
    } else {
        iwants = 0;
    }

    if (wantq[0] == 'N' || wantq[0] == 'n') {
        ilq = 0;
        iwantq = 1;
    } else if (wantq[0] == 'V' || wantq[0] == 'v') {
        ilq = 1;
        iwantq = 2;
    } else if (wantq[0] == 'I' || wantq[0] == 'i') {
        ilq = 1;
        iwantq = 3;
    } else {
        iwantq = 0;
    }

    if (wantz[0] == 'N' || wantz[0] == 'n') {
        ilz = 0;
        iwantz = 1;
    } else if (wantz[0] == 'V' || wantz[0] == 'v') {
        ilz = 1;
        iwantz = 2;
    } else if (wantz[0] == 'I' || wantz[0] == 'i') {
        ilz = 1;
        iwantz = 3;
    } else {
        iwantz = 0;
    }

    /* Check Argument Values */
    *info = 0;
    if (iwants == 0) {
        *info = -1;
    } else if (iwantq == 0) {
        *info = -2;
    } else if (iwantz == 0) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (ilo < 0) {
        *info = -5;
    } else if (ihi > n - 1 || ihi < ilo - 1) {
        *info = -6;
    } else if (lda < n) {
        *info = -8;
    } else if (ldb < n) {
        *info = -10;
    } else if (ldq < 1 || (ilq && ldq < n)) {
        *info = -15;
    } else if (ldz < 1 || (ilz && ldz < n)) {
        *info = -17;
    }
    if (*info != 0) {
        xerbla("CLAQZ0", -(*info));
        return;
    }

    /* Quick return if possible */
    if (n <= 0) {
        work[0] = CMPLXF(1.0f, 0.0f);
        return;
    }

    /* Get the parameters */
    jbcmpz[0] = wants[0];
    jbcmpz[1] = wantq[0];
    jbcmpz[2] = wantz[0];
    jbcmpz[3] = '\0';

    nmin = lapack_get_iparmq(12, "CLAQZ0", jbcmpz, n, ilo + 1, ihi + 1, lwork);
    nwr = lapack_get_iparmq(13, "CLAQZ0", jbcmpz, n, ilo + 1, ihi + 1, lwork);
    nwr = (2 > nwr) ? 2 : nwr;
    {
        INT tmp = ihi - ilo + 1;
        INT tmp2 = (n - 1) / 3;
        tmp = (tmp < tmp2) ? tmp : tmp2;
        nwr = (nwr < tmp) ? nwr : tmp;
    }

    nibble = lapack_get_iparmq(14, "CLAQZ0", jbcmpz, n, ilo + 1, ihi + 1, lwork);

    nsr = lapack_get_iparmq(15, "CLAQZ0", jbcmpz, n, ilo + 1, ihi + 1, lwork);
    {
        INT tmp = (n + 6) / 9;
        INT tmp2 = ihi - ilo;
        nsr = (nsr < tmp) ? nsr : tmp;
        nsr = (nsr < tmp2) ? nsr : tmp2;
    }
    nsr = (2 > nsr - (nsr % 2)) ? 2 : nsr - (nsr % 2);

    rcost = lapack_get_iparmq(17, "CLAQZ0", jbcmpz, n, ilo + 1, ihi + 1, lwork);
    itemp1 = (INT)(nsr / sqrtf(1.0f + 2.0f * nsr / ((f32)rcost / 100.0f * n)));
    itemp1 = ((itemp1 - 1) / 4) * 4 + 4;
    nbr = nsr + itemp1;

    if (n < nmin || rec >= 2) {
        chgeqz(wants, wantq, wantz, n, ilo, ihi, A, lda, B, ldb,
               alpha, beta, Q, ldq, Z, ldz, work, lwork, rwork, info);
        return;
    }

    /* Find out required workspace */

    /* Workspace query to CLAQZ2 */
    nw = (nwr > nmin) ? nwr : nmin;
    claqz2(ilschur, ilq, ilz, n, ilo, ihi, nw, A, lda, B, ldb,
           Q, ldq, Z, ldz, &n_undeflated, &n_deflated, alpha, beta,
           NULL, nw, NULL, nw, work, -1, rwork, rec, &aed_info);
    itemp1 = (INT)crealf(work[0]);

    /* Workspace query to CLAQZ3 */
    claqz3(ilschur, ilq, ilz, n, ilo, ihi, nsr, nbr, alpha, beta,
           A, lda, B, ldb, Q, ldq, Z, ldz, NULL, nbr, NULL, nbr,
           work, -1, &sweep_info);
    itemp2 = (INT)crealf(work[0]);

    lworkreq = (itemp1 + 2 * nw * nw > itemp2 + 2 * nbr * nbr) ?
               itemp1 + 2 * nw * nw : itemp2 + 2 * nbr * nbr;
    if (lwork == -1) {
        work[0] = CMPLXF((f32)lworkreq, 0.0f);
        return;
    } else if (lwork < lworkreq) {
        *info = -18;
    }
    if (*info != 0) {
        xerbla("CLAQZ0", -(*info));
        return;
    }

    /* Initialize Q and Z */
    if (iwantq == 3) claset("F", n, n, CZERO, CONE, Q, ldq);
    if (iwantz == 3) claset("F", n, n, CZERO, CONE, Z, ldz);

    /* Get machine constants */
    safmin = slamch("S");
    ulp = slamch("P");
    smlnum = safmin * ((f32)n / ulp);

    bnorm = clanhs("F", ihi - ilo + 1, &B[ilo + ilo * ldb], ldb, rwork);
    btol = (safmin > ulp * bnorm) ? safmin : ulp * bnorm;

    istart = ilo;
    istop = ihi;
    maxit = 30 * (ihi - ilo + 1);
    eshift = CZERO;
    INT ld = 0;

    for (iiter = 0; iiter < maxit; iiter++) {
        if (iiter >= maxit - 1) {
            *info = istop + 1;
            goto label80;
        }
        if (istart + 1 >= istop) {
            break;
        }

        /* Check deflations at the end */
        tempr = ulp * (cabsf(A[istop + istop * lda]) + cabsf(A[(istop - 1) + (istop - 1) * lda]));
        tempr = (smlnum > tempr) ? smlnum : tempr;
        if (cabsf(A[istop + (istop - 1) * lda]) <= tempr) {
            A[istop + (istop - 1) * lda] = CZERO;
            istop = istop - 1;
            ld = 0;
            eshift = CZERO;
        }

        /* Check deflations at the start */
        tempr = ulp * (cabsf(A[istart + istart * lda]) + cabsf(A[(istart + 1) + (istart + 1) * lda]));
        tempr = (smlnum > tempr) ? smlnum : tempr;
        if (cabsf(A[(istart + 1) + istart * lda]) <= tempr) {
            A[(istart + 1) + istart * lda] = CZERO;
            istart = istart + 1;
            ld = 0;
            eshift = CZERO;
        }

        if (istart + 1 >= istop) {
            break;
        }

        /* Check interior deflations */
        istart2 = istart;
        for (k = istop; k >= istart + 1; k--) {
            tempr = ulp * (cabsf(A[k + k * lda]) + cabsf(A[(k - 1) + (k - 1) * lda]));
            tempr = (smlnum > tempr) ? smlnum : tempr;
            if (cabsf(A[k + (k - 1) * lda]) <= tempr) {
                A[k + (k - 1) * lda] = CZERO;
                istart2 = k;
                break;
            }
        }

        /* Get range to apply rotations to */
        if (ilschur) {
            istartm = 0;
            istopm = n - 1;
        } else {
            istartm = istart2;
            istopm = istop;
        }

        /* Check infinite eigenvalues, this is done without blocking so might
           slow down the method when many infinite eigenvalues are present */
        k = istop;
        while (k >= istart2) {

            if (cabsf(B[k + k * ldb]) < btol) {
                B[k + k * ldb] = CZERO;
                /* A diagonal element of B is negligible, move it
                   to the top and deflate it */
                for (k2 = k; k2 >= istart2 + 1; k2--) {
                    clartg(B[(k2 - 1) + k2 * ldb], B[(k2 - 1) + (k2 - 1) * ldb],
                           &c1, &s1, &temp);
                    B[(k2 - 1) + k2 * ldb] = temp;
                    B[(k2 - 1) + (k2 - 1) * ldb] = CZERO;

                    crot(k2 - 1 - istartm, &B[istartm + k2 * ldb], 1,
                         &B[istartm + (k2 - 1) * ldb], 1, c1, s1);
                    {
                        INT cnt = ((k2 + 1 < istop) ? k2 + 1 : istop) - istartm + 1;
                        crot(cnt, &A[istartm + k2 * lda], 1,
                             &A[istartm + (k2 - 1) * lda], 1, c1, s1);
                    }
                    if (ilz) {
                        crot(n, &Z[0 + k2 * ldz], 1, &Z[0 + (k2 - 1) * ldz], 1,
                             c1, s1);
                    }

                    if (k2 < istop) {
                        clartg(A[k2 + (k2 - 1) * lda], A[(k2 + 1) + (k2 - 1) * lda],
                               &c1, &s1, &temp);
                        A[k2 + (k2 - 1) * lda] = temp;
                        A[(k2 + 1) + (k2 - 1) * lda] = CZERO;

                        crot(istopm - k2 + 1, &A[k2 + k2 * lda], lda,
                             &A[(k2 + 1) + k2 * lda], lda, c1, s1);
                        crot(istopm - k2 + 1, &B[k2 + k2 * ldb], ldb,
                             &B[(k2 + 1) + k2 * ldb], ldb, c1, s1);
                        if (ilq) {
                            crot(n, &Q[0 + k2 * ldq], 1, &Q[0 + (k2 + 1) * ldq], 1,
                                 c1, conjf(s1));
                        }
                    }
                }

                if (istart2 < istop) {
                    clartg(A[istart2 + istart2 * lda], A[(istart2 + 1) + istart2 * lda],
                           &c1, &s1, &temp);
                    A[istart2 + istart2 * lda] = temp;
                    A[(istart2 + 1) + istart2 * lda] = CZERO;

                    crot(istopm - (istart2 + 1) + 1, &A[istart2 + (istart2 + 1) * lda], lda,
                         &A[(istart2 + 1) + (istart2 + 1) * lda], lda, c1, s1);
                    crot(istopm - (istart2 + 1) + 1, &B[istart2 + (istart2 + 1) * ldb], ldb,
                         &B[(istart2 + 1) + (istart2 + 1) * ldb], ldb, c1, s1);
                    if (ilq) {
                        crot(n, &Q[0 + istart2 * ldq], 1, &Q[0 + (istart2 + 1) * ldq], 1,
                             c1, conjf(s1));
                    }
                }

                istart2 = istart2 + 1;
            }
            k = k - 1;
        }

        /* istart2 now points to the top of the bottom right
           unreduced Hessenberg block */
        if (istart2 >= istop) {
            istop = istart2 - 1;
            ld = 0;
            eshift = CZERO;
            continue;
        }

        nw = nwr;
        nshifts = nsr;
        nblock = nbr;

        if (istop - istart2 + 1 < nmin) {
            /* Setting nw to the size of the subblock will make AED deflate
               all the eigenvalues. This is slightly more efficient than just
               using qz_small because the off diagonal part gets updated via BLAS. */
            if (istop - istart + 1 < nmin) {
                nw = istop - istart + 1;
                istart2 = istart;
            } else {
                nw = istop - istart2 + 1;
            }
        }

        /* Time for AED */
        claqz2(ilschur, ilq, ilz, n, istart2, istop, nw, A, lda, B, ldb,
               Q, ldq, Z, ldz, &n_undeflated, &n_deflated, alpha, beta,
               work, nw, &work[nw * nw], nw, &work[2 * nw * nw],
               lwork - 2 * nw * nw, rwork, rec, &aed_info);

        if (n_deflated > 0) {
            istop = istop - n_deflated;
            ld = 0;
            eshift = CZERO;
        }

        if (100 * n_deflated > nibble * (n_deflated + n_undeflated) ||
            istop - istart2 + 1 < nmin) {
            /* AED has uncovered many eigenvalues. Skip a QZ sweep and run
               AED again. */
            continue;
        }

        ld = ld + 1;

        ns = nshifts;
        if (ns > istop - istart2) ns = istop - istart2;
        if (ns > n_undeflated) ns = n_undeflated;
        shiftpos = istop - n_undeflated + 1;

        if ((ld % 6) == 0) {
            /* Exceptional shift.  Chosen for no particularly good reason. */
            if (((f32)maxit * safmin) * cabsf(A[istop + (istop - 1) * lda]) <
                cabsf(A[(istop - 1) + (istop - 1) * lda])) {
                eshift = A[istop + (istop - 1) * lda] /
                         B[(istop - 1) + (istop - 1) * ldb];
            } else {
                eshift = eshift + CONE / (safmin * (f32)maxit);
            }
            alpha[shiftpos] = CONE;
            beta[shiftpos] = eshift;
            ns = 1;
        }

        /* Time for a QZ sweep */
        claqz3(ilschur, ilq, ilz, n, istart2, istop, ns, nblock,
               &alpha[shiftpos], &beta[shiftpos], A, lda, B, ldb,
               Q, ldq, Z, ldz, work, nblock, &work[nblock * nblock],
               nblock, &work[2 * nblock * nblock],
               lwork - 2 * nblock * nblock, &sweep_info);
    }

    /* Call CHGEQZ to normalize the eigenvalue blocks and set the eigenvalues
       If all the eigenvalues have been found, CHGEQZ will not do any iterations
       and only normalize the blocks. In case of a rare convergence failure,
       the single shift might perform better. */
label80:
    chgeqz(wants, wantq, wantz, n, ilo, ihi, A, lda, B, ldb,
           alpha, beta, Q, ldq, Z, ldz, work, lwork, rwork, &norm_info);

    *info = norm_info;
}
