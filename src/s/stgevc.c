/**
 * @file stgevc.c
 * @brief STGEVC computes eigenvectors of a pair of real matrices (S,P) in generalized Schur form.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * STGEVC computes some or all of the right and/or left eigenvectors of
 * a pair of real matrices (S,P), where S is a quasi-triangular matrix
 * and P is upper triangular. Matrix pairs of this type are produced by
 * the generalized Schur factorization of a matrix pair (A,B):
 * @rst
 * .. code-block:: text
 *
 *     A = Q*S*Z**T,  B = Q*P*Z**T
 * @endrst
 * as computed by SGGHRD + SHGEQZ.
 *
 * The right eigenvector x and the left eigenvector y of (S,P)
 * corresponding to an eigenvalue w are defined by:
 * @rst
 * .. code-block:: text
 *
 *     S*x = w*P*x,  (y**H)*S = w*(y**H)*P,
 * @endrst
 * where y**H denotes the conjugate transpose of y.
 * The eigenvalues are not input to this routine, but are computed
 * directly from the diagonal blocks of S and P.
 *
 * This routine returns the matrices X and/or Y of right and left
 * eigenvectors of (S,P), or the products Z*X and/or Q*Y,
 * where Z and Q are input matrices.
 * If Q and Z are the orthogonal factors from the generalized Schur
 * factorization of a matrix pair (A,B), then Z*X and Q*Y
 * are the matrices of right and left eigenvectors of (A,B).
 *
 * @param[in]     side
 *                        - `'R'`: compute right eigenvectors only;
 *                        - `'L'`: compute left eigenvectors only;
 *                        - `'B'`: compute both right and left eigenvectors.
 * @param[in]     howmny
 *                        - `'A'`: compute all right and/or left eigenvectors;
 *                        - `'B'`: compute all right and/or left eigenvectors,
 *                          backtransformed by the matrices in `VR` and/or `VL`;
 *                        - `'S'`: compute selected right and/or left eigenvectors,
 *                          specified by the array `select`.
 * @param[in]     select  Array of dimension (`n`).
 *                        If `howmny='S'`, `select` specifies the eigenvectors to be
 *                        computed. If w(j) is a real eigenvalue, the corresponding
 *                        real eigenvector is computed if `select[j]` is nonzero.
 *                        If w(j) and w(j+1) are the real and imaginary parts of a
 *                        complex eigenvalue, the corresponding complex eigenvector
 *                        is computed if either `select[j]` or `select[j+1]` is nonzero.
 *                        Not referenced if `howmny='A'` or `'B'`.
 * @param[in]     n       The order of the matrices S and P. `n>=0`.
 * @param[in]     S       Array of dimension (`lds`, `n`).
 *                        The upper quasi-triangular matrix S from a generalized Schur
 *                        factorization, as computed by SHGEQZ.
 * @param[in]     lds     The leading dimension of array `S`. `lds>=max(1,n)`.
 * @param[in]     P       Array of dimension (`ldp`, `n`).
 *                        The upper triangular matrix P from a generalized Schur
 *                        factorization, as computed by SHGEQZ.
 *                        2-by-2 diagonal blocks of P corresponding to 2-by-2 blocks
 *                        of S must be in positive diagonal form.
 * @param[in]     ldp     The leading dimension of array `P`. `ldp>=max(1,n)`.
 * @param[in,out] VL      Array of dimension (`ldvl`, `mm`).
 *                        On entry, if `side='L'` or `'B'` and `howmny='B'`, `VL` must
 *                        contain an `n`-by-`n` matrix Q (usually the orthogonal matrix Q
 *                        of left Schur vectors returned by SHGEQZ).
 *                        On exit, if `side='L'` or `'B'`, `VL` contains:
 *                        - if `howmny='A'`, the matrix Y of left eigenvectors of (S,P);
 *                        - if `howmny='B'`, the matrix Q*Y;
 *                        - if `howmny='S'`, the left eigenvectors of (S,P) specified by
 *                          `select`, stored consecutively in the columns of
 *                          `VL`, in the same order as their eigenvalues.
 *                        .
 *                        A complex eigenvector corresponding to a complex eigenvalue
 *                        is stored in two consecutive columns, the first holding the
 *                        real part, and the second the imaginary part.
 *                        Not referenced if `side='R'`.
 * @param[in]     ldvl    The leading dimension of array `VL`. `ldvl>=1`, and if
 *                        `side='L'` or `'B'`, `ldvl>=n`.
 * @param[in,out] VR      Array of dimension (`ldvr`, `mm`).
 *                        On entry, if `side='R'` or `'B'` and `howmny='B'`, `VR` must
 *                        contain an `n`-by-`n` matrix Z (usually the orthogonal matrix Z
 *                        of right Schur vectors returned by SHGEQZ).
 *                        On exit, if `side='R'` or `'B'`, `VR` contains:
 *                        - if `howmny='A'`, the matrix X of right eigenvectors of (S,P);
 *                        - if `howmny='B'`, the matrix Z*X;
 *                        - if `howmny='S'`, the right eigenvectors of (S,P)
 *                          specified by `select`, stored consecutively in the
 *                          columns of `VR`, in the same order as their
 *                          eigenvalues.
 *                        .
 *                        A complex eigenvector corresponding to a complex eigenvalue
 *                        is stored in two consecutive columns, the first holding the
 *                        real part and the second the imaginary part.
 *                        Not referenced if `side='L'`.
 * @param[in]     ldvr    The leading dimension of the array `VR`. `ldvr>=1`, and if
 *                        `side='R'` or `'B'`, `ldvr>=n`.
 * @param[in]     mm      The number of columns in the arrays `VL` and/or `VR`. `mm>=m`.
 * @param[out]    m       The number of columns in the arrays `VL` and/or `VR` actually
 *                        used to store the eigenvectors. If `howmny='A'` or `'B'`, `m`
 *                        is set to `n`. Each selected real eigenvector occupies one
 *                        column and each selected complex eigenvector occupies two
 *                        columns.
 * @param[out]    work    Array of dimension (`6*n`).
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                        - `info>0`: the 2-by-2 block (`info`:`info+1`) does not have a complex
 *                          eigenvalue.
 *
 * @par Further Details:
 * @rst
 * Allocation of workspace:
 *
 * .. code-block:: text
 *
 *     work[j]             = 1-norm of column j of A, above the diagonal
 *     work[n+j]           = 1-norm of column j of B, above the diagonal
 *     work[2*n:3*n-1]     = real part of eigenvector
 *     work[3*n:4*n-1]     = imaginary part of eigenvector
 *     work[4*n:5*n-1]     = real part of back-transformed eigenvector
 *     work[5*n:6*n-1]     = imaginary part of back-transformed eigenvector
 *
 * Rowwise vs. columnwise solution methods:
 *
 * Finding a generalized eigenvector consists basically of solving the
 * singular triangular system
 *
 * .. code-block:: text
 *
 *     (A - w B) x = 0     (for right) or:   (A - w B)**H y = 0  (for left)
 *
 * Consider finding the i-th right eigenvector (assume all eigenvalues
 * are real). The equation to be solved is:
 *
 * .. code-block:: text
 *
 *          n                   i
 *     0 = sum  C(j,k) v(k)  = sum  C(j,k) v(k)     for j = i,. . .,1
 *         k=j                 k=j
 *
 * where C = (A - w B) (The components v(i+1:n) are 0.)
 *
 * The "rowwise" method is:
 *
 * .. code-block:: text
 *
 *     (1)  v(i) := 1
 *     for j = i-1,. . .,1:
 *                             i
 *         (2) compute  s = - sum C(j,k) v(k)   and
 *                           k=j+1
 *
 *         (3) v(j) := s / C(j,j)
 *
 * Step 2 is sometimes called the "dot product" step, since it is an
 * inner product between the j-th row and the portion of the eigenvector
 * that has been computed so far.
 *
 * The "columnwise" method consists basically in doing the sums
 * for all the rows in parallel. As each v(j) is computed, the
 * contribution of v(j) times the j-th column of C is added to the
 * partial sums. Since FORTRAN arrays are stored columnwise, this has
 * the advantage that at each step, the elements of C that are accessed
 * are adjacent to one another, whereas with the rowwise method, the
 * elements accessed at a step are spaced ``lds`` (and ``ldp``) words apart.
 *
 * When finding left eigenvectors, the matrix in question is the
 * transpose of the one in storage, so the rowwise method then
 * actually accesses columns of A and B at each step, and so is the
 * preferred method.
 * @endrst
 */
void stgevc(
    const char* side,
    const char* howmny,
    const INT* restrict select,
    const INT n,
    const f32* restrict S,
    const INT lds,
    const f32* restrict P,
    const INT ldp,
    f32* restrict VL,
    const INT ldvl,
    f32* restrict VR,
    const INT ldvr,
    const INT mm,
    INT* m,
    f32* restrict work,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 SAFETY = 100.0f;

    INT compl, compr, ilall, ilback, ilcplx;
    INT ihwmny, iside;
    INT ilabad, ilbbad;
    INT i, ibeg, iend, ieig, iinfo, ilcomp, im, j, ja, je, jr, jw, na, nw;
    INT il2by2;
    f32 acoef, acoefa, anorm, ascale, bcoefa, bcoefi, bcoefr;
    f32 big, bignum, bnorm, bscale;
    f32 cim2a, cim2b, cimaga, cimagb, cre2a, cre2b, creala, crealb;
    f32 dmin, safmin, salfar, sbeta, scale, small;
    f32 temp, temp2, temp2i, temp2r, ulp, xmax, xscale;
    f32 bdiag[2], sum[2][2], sums[2][2], sump[2][2];

    *info = 0;

    /* Decode and test input parameters */
    if (howmny[0] == 'A' || howmny[0] == 'a') {
        ihwmny = 1;
        ilall = 1;
        ilback = 0;
    } else if (howmny[0] == 'S' || howmny[0] == 's') {
        ihwmny = 2;
        ilall = 0;
        ilback = 0;
    } else if (howmny[0] == 'B' || howmny[0] == 'b') {
        ihwmny = 3;
        ilall = 1;
        ilback = 1;
    } else {
        ihwmny = -1;
        ilall = 1;
        ilback = 0;
    }

    if (side[0] == 'R' || side[0] == 'r') {
        iside = 1;
        compl = 0;
        compr = 1;
    } else if (side[0] == 'L' || side[0] == 'l') {
        iside = 2;
        compl = 1;
        compr = 0;
    } else if (side[0] == 'B' || side[0] == 'b') {
        iside = 3;
        compl = 1;
        compr = 1;
    } else {
        iside = -1;
        compl = 0;
        compr = 0;
    }

    if (iside < 0) {
        *info = -1;
    } else if (ihwmny < 0) {
        *info = -2;
    } else if (n < 0) {
        *info = -4;
    } else if (lds < (1 > n ? 1 : n)) {
        *info = -6;
    } else if (ldp < (1 > n ? 1 : n)) {
        *info = -8;
    }
    if (*info != 0) {
        xerbla("STGEVC", -(*info));
        return;
    }

    /* Count the number of eigenvectors to be computed */
    if (!ilall) {
        im = 0;
        ilcplx = 0;
        for (j = 0; j < n; j++) {
            if (ilcplx) {
                ilcplx = 0;
                continue;
            }
            if (j < n - 1) {
                if (S[(j + 1) + j * lds] != ZERO)
                    ilcplx = 1;
            }
            if (ilcplx) {
                if (select[j] || select[j + 1])
                    im += 2;
            } else {
                if (select[j])
                    im += 1;
            }
        }
    } else {
        im = n;
    }

    /* Check 2-by-2 diagonal blocks of A, B */
    ilabad = 0;
    ilbbad = 0;
    for (j = 0; j < n - 1; j++) {
        if (S[(j + 1) + j * lds] != ZERO) {
            if (P[j + j * ldp] == ZERO || P[(j + 1) + (j + 1) * ldp] == ZERO ||
                P[j + (j + 1) * ldp] != ZERO)
                ilbbad = 1;
            if (j < n - 2) {
                if (S[(j + 2) + (j + 1) * lds] != ZERO)
                    ilabad = 1;
            }
        }
    }

    if (ilabad) {
        *info = -5;
    } else if (ilbbad) {
        *info = -7;
    } else if ((compl && ldvl < n) || ldvl < 1) {
        *info = -10;
    } else if ((compr && ldvr < n) || ldvr < 1) {
        *info = -12;
    } else if (mm < im) {
        *info = -13;
    }
    if (*info != 0) {
        xerbla("STGEVC", -(*info));
        return;
    }

    /* Quick return if possible */
    *m = im;
    if (n == 0)
        return;

    /* Machine constants */
    safmin = slamch("Safe minimum");
    ulp = slamch("Epsilon") * slamch("Base");
    small = safmin * n / ulp;
    big = ONE / small;
    bignum = ONE / (safmin * n);

    /* Compute the 1-norm of each column of the strictly upper triangular
       part (i.e., excluding all elements belonging to the diagonal
       blocks) of A and B to check for possible overflow in the
       triangular solver. */
    anorm = fabsf(S[0 + 0 * lds]);
    if (n > 1)
        anorm = anorm + fabsf(S[1 + 0 * lds]);
    bnorm = fabsf(P[0 + 0 * ldp]);
    work[0] = ZERO;
    work[n] = ZERO;

    for (j = 1; j < n; j++) {
        temp = ZERO;
        temp2 = ZERO;
        if (S[j + (j - 1) * lds] == ZERO) {
            iend = j - 1;
        } else {
            iend = j - 2;
        }
        for (i = 0; i <= iend; i++) {
            temp = temp + fabsf(S[i + j * lds]);
            temp2 = temp2 + fabsf(P[i + j * ldp]);
        }
        work[j] = temp;
        work[n + j] = temp2;
        for (i = iend + 1; i <= (j + 1 < n ? j + 1 : n - 1); i++) {
            temp = temp + fabsf(S[i + j * lds]);
            temp2 = temp2 + fabsf(P[i + j * ldp]);
        }
        anorm = (anorm > temp ? anorm : temp);
        bnorm = (bnorm > temp2 ? bnorm : temp2);
    }

    ascale = ONE / (anorm > safmin ? anorm : safmin);
    bscale = ONE / (bnorm > safmin ? bnorm : safmin);

    /* Left eigenvectors */
    if (compl) {
        ieig = -1;

        ilcplx = 0;
        for (je = 0; je < n; je++) {
            if (ilcplx) {
                ilcplx = 0;
                continue;
            }
            nw = 1;
            if (je < n - 1) {
                if (S[(je + 1) + je * lds] != ZERO) {
                    ilcplx = 1;
                    nw = 2;
                }
            }
            if (ilall) {
                ilcomp = 1;
            } else if (ilcplx) {
                ilcomp = select[je] || select[je + 1];
            } else {
                ilcomp = select[je];
            }
            if (!ilcomp)
                continue;

            if (!ilcplx) {
                if (fabsf(S[je + je * lds]) <= safmin &&
                    fabsf(P[je + je * ldp]) <= safmin) {
                    ieig++;
                    for (jr = 0; jr < n; jr++)
                        VL[jr + ieig * ldvl] = ZERO;
                    VL[ieig + ieig * ldvl] = ONE;
                    continue;
                }
            }

            for (jr = 0; jr < nw * n; jr++)
                work[2 * n + jr] = ZERO;

            if (!ilcplx) {
                temp = (fabsf(S[je + je * lds]) * ascale > fabsf(P[je + je * ldp]) * bscale)
                    ? fabsf(S[je + je * lds]) * ascale : fabsf(P[je + je * ldp]) * bscale;
                temp = ONE / ((temp > safmin) ? temp : safmin);
                salfar = (temp * S[je + je * lds]) * ascale;
                sbeta = (temp * P[je + je * ldp]) * bscale;
                acoef = sbeta * ascale;
                bcoefr = salfar * bscale;
                bcoefi = ZERO;

                scale = ONE;
                INT lsa = fabsf(sbeta) >= safmin && fabsf(acoef) < small;
                INT lsb = fabsf(salfar) >= safmin && fabsf(bcoefr) < small;
                if (lsa)
                    scale = (small / fabsf(sbeta)) * ((anorm < big) ? anorm : big);
                if (lsb) {
                    temp = (small / fabsf(salfar)) * ((bnorm < big) ? bnorm : big);
                    scale = (scale > temp) ? scale : temp;
                }
                if (lsa || lsb) {
                    temp = (ONE > fabsf(acoef)) ? ONE : fabsf(acoef);
                    temp = (temp > fabsf(bcoefr)) ? temp : fabsf(bcoefr);
                    temp = ONE / (safmin * temp);
                    scale = (scale < temp) ? scale : temp;
                    if (lsa) {
                        acoef = ascale * (scale * sbeta);
                    } else {
                        acoef = scale * acoef;
                    }
                    if (lsb) {
                        bcoefr = bscale * (scale * salfar);
                    } else {
                        bcoefr = scale * bcoefr;
                    }
                }
                acoefa = fabsf(acoef);
                bcoefa = fabsf(bcoefr);

                work[2 * n + je] = ONE;
                xmax = ONE;
            } else {
                slag2(&S[je + je * lds], lds, &P[je + je * ldp], ldp,
                      safmin * SAFETY, &acoef, &temp, &bcoefr, &temp2, &bcoefi);
                bcoefi = -bcoefi;
                if (bcoefi == ZERO) {
                    *info = je + 1;
                    return;
                }

                acoefa = fabsf(acoef);
                bcoefa = fabsf(bcoefr) + fabsf(bcoefi);
                scale = ONE;
                if (acoefa * ulp < safmin && acoefa >= safmin)
                    scale = (safmin / ulp) / acoefa;
                if (bcoefa * ulp < safmin && bcoefa >= safmin)
                    scale = (scale > (safmin / ulp) / bcoefa) ? scale : (safmin / ulp) / bcoefa;
                if (safmin * acoefa > ascale)
                    scale = ascale / (safmin * acoefa);
                if (safmin * bcoefa > bscale)
                    scale = (scale < bscale / (safmin * bcoefa))
                        ? scale : bscale / (safmin * bcoefa);
                if (scale != ONE) {
                    acoef = scale * acoef;
                    acoefa = fabsf(acoef);
                    bcoefr = scale * bcoefr;
                    bcoefi = scale * bcoefi;
                    bcoefa = fabsf(bcoefr) + fabsf(bcoefi);
                }

                temp = acoef * S[(je + 1) + je * lds];
                temp2r = acoef * S[je + je * lds] - bcoefr * P[je + je * ldp];
                temp2i = -bcoefi * P[je + je * ldp];
                if (fabsf(temp) > fabsf(temp2r) + fabsf(temp2i)) {
                    work[2 * n + je] = ONE;
                    work[3 * n + je] = ZERO;
                    work[2 * n + je + 1] = -temp2r / temp;
                    work[3 * n + je + 1] = -temp2i / temp;
                } else {
                    work[2 * n + je + 1] = ONE;
                    work[3 * n + je + 1] = ZERO;
                    temp = acoef * S[je + (je + 1) * lds];
                    work[2 * n + je] = (bcoefr * P[(je + 1) + (je + 1) * ldp] -
                                        acoef * S[(je + 1) + (je + 1) * lds]) / temp;
                    work[3 * n + je] = bcoefi * P[(je + 1) + (je + 1) * ldp] / temp;
                }
                xmax = (fabsf(work[2 * n + je]) + fabsf(work[3 * n + je]) > fabsf(work[2 * n + je + 1]) + fabsf(work[3 * n + je + 1]))
                    ? fabsf(work[2 * n + je]) + fabsf(work[3 * n + je]) : fabsf(work[2 * n + je + 1]) + fabsf(work[3 * n + je + 1]);
            }

            dmin = (ulp * acoefa * anorm > ulp * bcoefa * bnorm)
                ? ulp * acoefa * anorm : ulp * bcoefa * bnorm;
            dmin = (dmin > safmin) ? dmin : safmin;

            il2by2 = 0;

            for (j = je + nw; j < n; j++) {
                if (il2by2) {
                    il2by2 = 0;
                    continue;
                }

                na = 1;
                bdiag[0] = P[j + j * ldp];
                if (j < n - 1) {
                    if (S[(j + 1) + j * lds] != ZERO) {
                        il2by2 = 1;
                        bdiag[1] = P[(j + 1) + (j + 1) * ldp];
                        na = 2;
                    }
                }

                xscale = ONE / ((ONE > xmax) ? ONE : xmax);
                temp = (work[j] > work[n + j]) ? work[j] : work[n + j];
                temp = (temp > acoefa * work[j] + bcoefa * work[n + j])
                    ? temp : acoefa * work[j] + bcoefa * work[n + j];
                if (il2by2) {
                    temp = (temp > work[j + 1]) ? temp : work[j + 1];
                    temp = (temp > work[n + j + 1]) ? temp : work[n + j + 1];
                    temp = (temp > acoefa * work[j + 1] + bcoefa * work[n + j + 1])
                           ? temp : acoefa * work[j + 1] + bcoefa * work[n + j + 1];
                }
                if (temp > bignum * xscale) {
                    for (jw = 0; jw < nw; jw++) {
                        for (jr = je; jr < j; jr++)
                            work[(jw + 2) * n + jr] = xscale * work[(jw + 2) * n + jr];
                    }
                    xmax = xmax * xscale;
                }

                for (jw = 0; jw < nw; jw++) {
                    for (ja = 0; ja < na; ja++) {
                        sums[jw][ja] = ZERO;
                        sump[jw][ja] = ZERO;

                        for (jr = je; jr < j; jr++) {
                            sums[jw][ja] = sums[jw][ja] +
                                           S[jr + (j + ja) * lds] * work[(jw + 2) * n + jr];
                            sump[jw][ja] = sump[jw][ja] +
                                           P[jr + (j + ja) * ldp] * work[(jw + 2) * n + jr];
                        }
                    }
                }

                for (ja = 0; ja < na; ja++) {
                    if (ilcplx) {
                        sum[0][ja] = -acoef * sums[0][ja] +
                                     bcoefr * sump[0][ja] -
                                     bcoefi * sump[1][ja];
                        sum[1][ja] = -acoef * sums[1][ja] +
                                     bcoefr * sump[1][ja] +
                                     bcoefi * sump[0][ja];
                    } else {
                        sum[0][ja] = -acoef * sums[0][ja] +
                                     bcoefr * sump[0][ja];
                    }
                }

                slaln2(1, na, nw, dmin, acoef, &S[j + j * lds], lds,
                       bdiag[0], bdiag[1], &sum[0][0], 2, bcoefr,
                       bcoefi, &work[2 * n + j], n, &scale, &temp, &iinfo);
                if (scale < ONE) {
                    for (jw = 0; jw < nw; jw++) {
                        for (jr = je; jr < j; jr++)
                            work[(jw + 2) * n + jr] = scale * work[(jw + 2) * n + jr];
                    }
                    xmax = scale * xmax;
                }
                xmax = (xmax > temp) ? xmax : temp;
            }

            ieig++;
            if (ilback) {
                for (jw = 0; jw < nw; jw++) {
                    cblas_sgemv(CblasColMajor, CblasNoTrans, n, n - je, ONE,
                                &VL[0 + je * ldvl], ldvl,
                                &work[(jw + 2) * n + je], 1, ZERO,
                                &work[(jw + 4) * n + 0], 1);
                }
                slacpy(" ", n, nw, &work[4 * n + 0], n, &VL[0 + (je) * ldvl], ldvl);
                ibeg = 0;
            } else {
                slacpy(" ", n, nw, &work[2 * n + 0], n, &VL[0 + ieig * ldvl], ldvl);
                ibeg = je;
            }

            xmax = ZERO;
            if (ilcplx) {
                for (j = ibeg; j < n; j++)
                    xmax = (xmax > fabsf(VL[j + ieig * ldvl]) + fabsf(VL[j + (ieig + 1) * ldvl]))
                        ? xmax : fabsf(VL[j + ieig * ldvl]) + fabsf(VL[j + (ieig + 1) * ldvl]);
            } else {
                for (j = ibeg; j < n; j++)
                    xmax = (xmax > fabsf(VL[j + ieig * ldvl]))
                        ? xmax : fabsf(VL[j + ieig * ldvl]);
            }

            if (xmax > safmin) {
                xscale = ONE / xmax;
                for (jw = 0; jw < nw; jw++) {
                    for (jr = ibeg; jr < n; jr++)
                        VL[jr + (ieig + jw) * ldvl] = xscale * VL[jr + (ieig + jw) * ldvl];
                }
            }
            ieig = ieig + nw - 1;
        }
    }

    /* Right eigenvectors */
    if (compr) {
        ieig = im;

        ilcplx = 0;
        for (je = n - 1; je >= 0; je--) {
            if (ilcplx) {
                ilcplx = 0;
                continue;
            }
            nw = 1;
            if (je > 0) {
                if (S[je + (je - 1) * lds] != ZERO) {
                    ilcplx = 1;
                    nw = 2;
                }
            }
            if (ilall) {
                ilcomp = 1;
            } else if (ilcplx) {
                ilcomp = select[je] || select[je - 1];
            } else {
                ilcomp = select[je];
            }
            if (!ilcomp)
                continue;

            if (!ilcplx) {
                if (fabsf(S[je + je * lds]) <= safmin &&
                    fabsf(P[je + je * ldp]) <= safmin) {
                    ieig--;
                    for (jr = 0; jr < n; jr++)
                        VR[jr + ieig * ldvr] = ZERO;
                    VR[ieig + ieig * ldvr] = ONE;
                    continue;
                }
            }

            for (jw = 0; jw < nw; jw++) {
                for (jr = 0; jr < n; jr++)
                    work[(jw + 2) * n + jr] = ZERO;
            }

            if (!ilcplx) {
                temp = (fabsf(S[je + je * lds]) * ascale > fabsf(P[je + je * ldp]) * bscale)
                    ? fabsf(S[je + je * lds]) * ascale : fabsf(P[je + je * ldp]) * bscale;
                temp = ONE / ((temp > safmin) ? temp : safmin);
                salfar = (temp * S[je + je * lds]) * ascale;
                sbeta = (temp * P[je + je * ldp]) * bscale;
                acoef = sbeta * ascale;
                bcoefr = salfar * bscale;
                bcoefi = ZERO;

                scale = ONE;
                INT lsa = fabsf(sbeta) >= safmin && fabsf(acoef) < small;
                INT lsb = fabsf(salfar) >= safmin && fabsf(bcoefr) < small;
                if (lsa)
                    scale = (small / fabsf(sbeta)) * ((anorm < big) ? anorm : big);
                if (lsb) {
                    temp = (small / fabsf(salfar)) * ((bnorm < big) ? bnorm : big);
                    scale = (scale > temp) ? scale : temp;
                }
                if (lsa || lsb) {
                    temp = (ONE > fabsf(acoef)) ? ONE : fabsf(acoef);
                    temp = (temp > fabsf(bcoefr)) ? temp : fabsf(bcoefr);
                    temp = ONE / (safmin * temp);
                    scale = (scale < temp) ? scale : temp;
                    if (lsa) {
                        acoef = ascale * (scale * sbeta);
                    } else {
                        acoef = scale * acoef;
                    }
                    if (lsb) {
                        bcoefr = bscale * (scale * salfar);
                    } else {
                        bcoefr = scale * bcoefr;
                    }
                }
                acoefa = fabsf(acoef);
                bcoefa = fabsf(bcoefr);

                work[2 * n + je] = ONE;
                xmax = ONE;

                for (jr = 0; jr < je; jr++)
                    work[2 * n + jr] = bcoefr * P[jr + je * ldp] - acoef * S[jr + je * lds];
            } else {
                slag2(&S[(je - 1) + (je - 1) * lds], lds, &P[(je - 1) + (je - 1) * ldp], ldp,
                      safmin * SAFETY, &acoef, &temp, &bcoefr, &temp2, &bcoefi);
                if (bcoefi == ZERO) {
                    *info = je;
                    return;
                }

                acoefa = fabsf(acoef);
                bcoefa = fabsf(bcoefr) + fabsf(bcoefi);
                scale = ONE;
                if (acoefa * ulp < safmin && acoefa >= safmin)
                    scale = (safmin / ulp) / acoefa;
                if (bcoefa * ulp < safmin && bcoefa >= safmin)
                    scale = (scale > (safmin / ulp) / bcoefa) ? scale : (safmin / ulp) / bcoefa;
                if (safmin * acoefa > ascale)
                    scale = ascale / (safmin * acoefa);
                if (safmin * bcoefa > bscale)
                    scale = (scale < bscale / (safmin * bcoefa))
                        ? scale : bscale / (safmin * bcoefa);
                if (scale != ONE) {
                    acoef = scale * acoef;
                    acoefa = fabsf(acoef);
                    bcoefr = scale * bcoefr;
                    bcoefi = scale * bcoefi;
                    bcoefa = fabsf(bcoefr) + fabsf(bcoefi);
                }

                temp = acoef * S[je + (je - 1) * lds];
                temp2r = acoef * S[je + je * lds] - bcoefr * P[je + je * ldp];
                temp2i = -bcoefi * P[je + je * ldp];
                if (fabsf(temp) >= fabsf(temp2r) + fabsf(temp2i)) {
                    work[2 * n + je] = ONE;
                    work[3 * n + je] = ZERO;
                    work[2 * n + je - 1] = -temp2r / temp;
                    work[3 * n + je - 1] = -temp2i / temp;
                } else {
                    work[2 * n + je - 1] = ONE;
                    work[3 * n + je - 1] = ZERO;
                    temp = acoef * S[(je - 1) + je * lds];
                    work[2 * n + je] = (bcoefr * P[(je - 1) + (je - 1) * ldp] -
                                        acoef * S[(je - 1) + (je - 1) * lds]) / temp;
                    work[3 * n + je] = bcoefi * P[(je - 1) + (je - 1) * ldp] / temp;
                }

                xmax = (fabsf(work[2 * n + je]) + fabsf(work[3 * n + je]) > fabsf(work[2 * n + je - 1]) + fabsf(work[3 * n + je - 1]))
                    ? fabsf(work[2 * n + je]) + fabsf(work[3 * n + je]) : fabsf(work[2 * n + je - 1]) + fabsf(work[3 * n + je - 1]);

                creala = acoef * work[2 * n + je - 1];
                cimaga = acoef * work[3 * n + je - 1];
                crealb = bcoefr * work[2 * n + je - 1] - bcoefi * work[3 * n + je - 1];
                cimagb = bcoefi * work[2 * n + je - 1] + bcoefr * work[3 * n + je - 1];
                cre2a = acoef * work[2 * n + je];
                cim2a = acoef * work[3 * n + je];
                cre2b = bcoefr * work[2 * n + je] - bcoefi * work[3 * n + je];
                cim2b = bcoefi * work[2 * n + je] + bcoefr * work[3 * n + je];
                for (jr = 0; jr < je - 1; jr++) {
                    work[2 * n + jr] = -creala * S[jr + (je - 1) * lds] +
                                       crealb * P[jr + (je - 1) * ldp] -
                                       cre2a * S[jr + je * lds] + cre2b * P[jr + je * ldp];
                    work[3 * n + jr] = -cimaga * S[jr + (je - 1) * lds] +
                                       cimagb * P[jr + (je - 1) * ldp] -
                                       cim2a * S[jr + je * lds] + cim2b * P[jr + je * ldp];
                }
            }

            dmin = (ulp * acoefa * anorm > ulp * bcoefa * bnorm)
                ? ulp * acoefa * anorm : ulp * bcoefa * bnorm;
            dmin = (dmin > safmin) ? dmin : safmin;

            il2by2 = 0;
            for (j = je - nw; j >= 0; j--) {
                if (!il2by2 && j > 0) {
                    if (S[j + (j - 1) * lds] != ZERO) {
                        il2by2 = 1;
                        continue;
                    }
                }
                bdiag[0] = P[j + j * ldp];
                if (il2by2) {
                    na = 2;
                    bdiag[1] = P[(j + 1) + (j + 1) * ldp];
                } else {
                    na = 1;
                }

                slaln2(0, na, nw, dmin, acoef, &S[j + j * lds], lds,
                       bdiag[0], bdiag[1], &work[2 * n + j], n, bcoefr,
                       bcoefi, &sum[0][0], 2, &scale, &temp, &iinfo);
                if (scale < ONE) {
                    for (jw = 0; jw < nw; jw++) {
                        for (jr = 0; jr <= je; jr++)
                            work[(jw + 2) * n + jr] = scale * work[(jw + 2) * n + jr];
                    }
                }
                xmax = (scale * xmax > temp) ? scale * xmax : temp;

                for (jw = 0; jw < nw; jw++) {
                    for (ja = 0; ja < na; ja++)
                        work[(jw + 2) * n + j + ja] = sum[jw][ja];
                }

                if (j > 0) {
                    xscale = ONE / ((ONE > xmax) ? ONE : xmax);
                    temp = acoefa * work[j] + bcoefa * work[n + j];
                    if (il2by2)
                        temp = (temp > acoefa * work[j + 1] + bcoefa * work[n + j + 1])
                            ? temp : acoefa * work[j + 1] + bcoefa * work[n + j + 1];
                    temp = (temp > acoefa) ? temp : acoefa;
                    temp = (temp > bcoefa) ? temp : bcoefa;
                    if (temp > bignum * xscale) {
                        for (jw = 0; jw < nw; jw++) {
                            for (jr = 0; jr <= je; jr++)
                                work[(jw + 2) * n + jr] = xscale * work[(jw + 2) * n + jr];
                        }
                        xmax = xmax * xscale;
                    }

                    for (ja = 0; ja < na; ja++) {
                        if (ilcplx) {
                            creala = acoef * work[2 * n + j + ja];
                            cimaga = acoef * work[3 * n + j + ja];
                            crealb = bcoefr * work[2 * n + j + ja] - bcoefi * work[3 * n + j + ja];
                            cimagb = bcoefi * work[2 * n + j + ja] + bcoefr * work[3 * n + j + ja];
                            for (jr = 0; jr < j; jr++) {
                                work[2 * n + jr] = work[2 * n + jr] -
                                                   creala * S[jr + (j + ja) * lds] +
                                                   crealb * P[jr + (j + ja) * ldp];
                                work[3 * n + jr] = work[3 * n + jr] -
                                                   cimaga * S[jr + (j + ja) * lds] +
                                                   cimagb * P[jr + (j + ja) * ldp];
                            }
                        } else {
                            creala = acoef * work[2 * n + j + ja];
                            crealb = bcoefr * work[2 * n + j + ja];
                            for (jr = 0; jr < j; jr++) {
                                work[2 * n + jr] = work[2 * n + jr] -
                                                   creala * S[jr + (j + ja) * lds] +
                                                   crealb * P[jr + (j + ja) * ldp];
                            }
                        }
                    }
                }

                il2by2 = 0;
            }

            ieig = ieig - nw;
            if (ilback) {
                for (jw = 0; jw < nw; jw++) {
                    for (jr = 0; jr < n; jr++)
                        work[(jw + 4) * n + jr] = work[(jw + 2) * n + 0] * VR[jr + 0 * ldvr];

                    for (INT jc = 1; jc <= je; jc++) {
                        for (jr = 0; jr < n; jr++)
                            work[(jw + 4) * n + jr] = work[(jw + 4) * n + jr] +
                                                      work[(jw + 2) * n + jc] * VR[jr + jc * ldvr];
                    }
                }

                for (jw = 0; jw < nw; jw++) {
                    for (jr = 0; jr < n; jr++)
                        VR[jr + (ieig + jw) * ldvr] = work[(jw + 4) * n + jr];
                }

                iend = n;
            } else {
                for (jw = 0; jw < nw; jw++) {
                    for (jr = 0; jr < n; jr++)
                        VR[jr + (ieig + jw) * ldvr] = work[(jw + 2) * n + jr];
                }

                iend = je + 1;
            }

            xmax = ZERO;
            if (ilcplx) {
                for (j = 0; j < iend; j++)
                    xmax = (xmax > fabsf(VR[j + ieig * ldvr]) + fabsf(VR[j + (ieig + 1) * ldvr]))
                        ? xmax : fabsf(VR[j + ieig * ldvr]) + fabsf(VR[j + (ieig + 1) * ldvr]);
            } else {
                for (j = 0; j < iend; j++)
                    xmax = (xmax > fabsf(VR[j + ieig * ldvr])) ? xmax : fabsf(VR[j + ieig * ldvr]);
            }

            if (xmax > safmin) {
                xscale = ONE / xmax;
                for (jw = 0; jw < nw; jw++) {
                    for (jr = 0; jr < iend; jr++)
                        VR[jr + (ieig + jw) * ldvr] = xscale * VR[jr + (ieig + jw) * ldvr];
                }
            }
        }
    }
}
