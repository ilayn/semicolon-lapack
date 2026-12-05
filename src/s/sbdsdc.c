/**
 * @file sbdsdc.c
 * @brief SBDSDC computes the singular value decomposition (SVD) of a real
 *        N-by-N (upper or lower) bidiagonal matrix using divide and conquer.
 */

#include "semicolon_lapack_single.h"
#include <stdlib.h>
#include <math.h>
#include "semicolon_cblas.h"

static const f32 ZERO = 0.0f;
static const f32 ONE = 1.0f;
static const f32 TWO = 2.0f;

/* SMLSIZ = 25 from ilaenv.f ISPEC=9. */
static const INT SMLSIZ = LAPACK_SMLSIZ;

/**
 * SBDSDC computes the singular value decomposition (SVD) of a real
 * `n`-by-`n` (upper or lower) bidiagonal matrix B: `B = U * S * VT`,
 * using a divide and conquer method, where S is a diagonal matrix
 * with non-negative diagonal elements (the singular values of B), and
 * U and VT are orthogonal matrices of left and right singular vectors,
 * respectively. SBDSDC can be used to compute all singular values,
 * and optionally, singular vectors or singular vectors in compact form.
 *
 * The code currently calls SLASDQ if singular values only are desired.
 * However, it can be slightly modified to compute singular values
 * using the divide and conquer method.
 *
 * @param[in]     uplo
 *                        - `'U'`: B is upper bidiagonal.
 *                        - `'L'`: B is lower bidiagonal.
 * @param[in]     compq   Specifies whether singular vectors are to be computed
 *                        as follows:
 *                        - `'N'`: Compute singular values only;
 *                        - `'P'`: Compute singular values and compute singular
 *                          vectors in compact form;
 *                        - `'I'`: Compute singular values and singular vectors.
 * @param[in]     n       The order of the matrix B. `n>=0`.
 * @param[in,out] D       Array of dimension `n`.
 *                        On entry, the n diagonal elements of the bidiagonal
 *                        matrix B.
 *                        On exit, if `info=0`, the singular values of B.
 * @param[in,out] E       Array of dimension `n-1`.
 *                        On entry, the elements of `E` contain the offdiagonal
 *                        elements of the bidiagonal matrix whose SVD is desired.
 *                        On exit, `E` has been destroyed.
 * @param[out]    U       Array of dimension `(ldu,n)`.
 *                        If `compq='I'`, then:
 *                        On exit, if `info=0`, `U` contains the left singular
 *                        vectors of the bidiagonal matrix.
 *                        For other values of `compq`, `U` is not referenced.
 * @param[in]     ldu     The leading dimension of the array `U`. `ldu>=1`.
 *                        If singular vectors are desired, then `ldu>=max(1,n)`.
 * @param[out]    VT      Array of dimension `(ldvt,n)`.
 *                        If `compq='I'`, then:
 *                        On exit, if `info=0`, `VT**T` contains the right
 *                        singular vectors of the bidiagonal matrix.
 *                        For other values of `compq`, `VT` is not referenced.
 * @param[in]     ldvt    The leading dimension of the array `VT`. `ldvt>=1`.
 *                        If singular vectors are desired, then `ldvt>=max(1,n)`.
 * @param[out]    Q       Array of dimension (LDQ).
 *                        If `compq='P'`, then:
 *                        On exit, if `info=0`, `Q` and `IQ` contain the left
 *                        and right singular vectors in a compact form,
 *                        requiring O(N log N) space instead of 2*N**2.
 *                        In particular, `Q` contains all the real data in
 *                        LDQ >= `n*(13 + 2*SMLSIZ + 8*INT(LOG_2(n/(SMLSIZ+1))))`
 *                        words of memory if `uplo='U'`, and in
 *                        LDQ >= `n*(15 + 2*SMLSIZ + 8*INT(LOG_2(n/(SMLSIZ+1))))`
 *                        words of memory if `uplo='L'`, where SMLSIZ is the
 *                        constant `LAPACK_SMLSIZ` (25) of lapack_tuning.h and
 *                        is equal to the maximum size of the subproblems at the
 *                        bottom of the computation tree.
 *                        For other values of `compq`, `Q` is not referenced.
 * @param[out]    IQ      Array of dimension (LDIQ).
 *                        If `compq='P'`, then:
 *                        On exit, if `info=0`, `Q` and `IQ` contain the left
 *                        and right singular vectors in a compact form,
 *                        requiring O(N log N) space instead of 2*N**2.
 *                        In particular, `IQ` contains all integer data in
 *                        LDIQ >= `max(n, n*(6 + 3*INT(LOG_2(n/(SMLSIZ+1)))))`
 *                        words of memory, where SMLSIZ is the constant
 *                        `LAPACK_SMLSIZ` (25) of lapack_tuning.h and is equal
 *                        to the maximum size of the subproblems at the bottom
 *                        of the computation tree.
 *                        For other values of `compq`, `IQ` is not referenced.
 * @param[out]    work    Array of dimension `max(1,lwork)`.
 *                        If `compq='N'` then `lwork>=4*n`.
 *                        If `compq='P'` then `lwork>=6*n`.
 *                        If `compq='I'` then `lwork>=3*n**2+4*n`.
 * @param[out]    IWORK   Array of dimension `8*n`.
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                          `info=-4` or `-5` if `D` or `E` contains a NaN or an
 *                          infinity; XERBLA is not called in that case.
 *                        - `info>0`: The algorithm failed to compute a singular value.
 *                          The update process of divide and conquer failed.
 */
void sbdsdc(const char* uplo, const char* compq, const INT n,
            f32* restrict D, f32* restrict E,
            f32* restrict U, const INT ldu,
            f32* restrict VT, const INT ldvt,
            f32* restrict Q, INT* restrict IQ,
            f32* restrict work, INT* restrict IWORK, INT* info)
{
    INT difl = 0, difr = 0, givcol = 0, givnum = 0, givptr, i, ic = 0, icompq, ierr;
    INT ii, is = 0, iu, iuplo, ivt, j, k, kk, mlvl, nm1, nsize, perm;
    INT poles = 0, qstart, smlszp, sqre, start, wstart, z = 0;
    f32 cs, eps, orgnrm, p, r, sn;

    /* Test the input parameters */
    *info = 0;

    iuplo = 0;
    if (uplo[0] == 'U' || uplo[0] == 'u') {
        iuplo = 1;
    }
    if (uplo[0] == 'L' || uplo[0] == 'l') {
        iuplo = 2;
    }

    if (compq[0] == 'N' || compq[0] == 'n') {
        icompq = 0;
    } else if (compq[0] == 'P' || compq[0] == 'p') {
        icompq = 1;
    } else if (compq[0] == 'I' || compq[0] == 'i') {
        icompq = 2;
    } else {
        icompq = -1;
    }

    if (iuplo == 0) {
        *info = -1;
    } else if (icompq < 0) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if ((ldu < 1) || (icompq == 2 && ldu < n)) {
        *info = -7;
    } else if ((ldvt < 1) || (icompq == 2 && ldvt < n)) {
        *info = -9;
    }
    if (*info != 0) {
        xerbla("SBDSDC", -(*info));
        return;
    }

    /* Quick return if possible */
    if (n == 0) {
        return;
    }

    /* Return INFO = -4 or -5, without calling XERBLA, if D or E
     * contains a NaN or an infinity. */
    orgnrm = slange("M", n, 1, D, n, work);
    if (sisnan(orgnrm) || orgnrm > slamch("O")) {
        *info = -4;
        return;
    }
    orgnrm = slange("M", n - 1, 1, E, (1 > n - 1) ? 1 : n - 1, work);
    if (sisnan(orgnrm) || orgnrm > slamch("O")) {
        *info = -5;
        return;
    }

    /* smlsiz = 25 from ilaenv(9, 'SBDSDC', ...) */
    if (n == 1) {
        if (icompq == 1) {
            Q[0] = copysignf(ONE, D[0]);
            Q[SMLSIZ * n] = ONE;
        } else if (icompq == 2) {
            U[0] = copysignf(ONE, D[0]);
            VT[0] = ONE;
        }
        D[0] = fabsf(D[0]);
        return;
    }
    nm1 = n - 1;

    /* If matrix lower bidiagonal, rotate to be upper bidiagonal
     * by applying Givens rotations on the left */
    wstart = 0;
    qstart = 2;

    if (icompq == 1) {
        cblas_scopy(n, D, 1, Q, 1);
        cblas_scopy(n - 1, E, 1, &Q[n], 1);
    }

    if (iuplo == 2) {
        qstart = 4;
        if (icompq == 2) {
            wstart = 2 * n - 2;
        }
        for (i = 0; i < n - 1; i++) {
            slartg(D[i], E[i], &cs, &sn, &r);
            D[i] = r;
            E[i] = sn * D[i + 1];
            D[i + 1] = cs * D[i + 1];
            if (icompq == 1) {
                Q[i + 2 * n] = cs;
                Q[i + 3 * n] = sn;
            } else if (icompq == 2) {
                work[i] = cs;
                work[nm1 + i] = -sn;
            }
        }
    }

    /* If ICOMPQ = 0, use SLASDQ to compute the singular values */
    if (icompq == 0) {
        /* Ignore WSTART, instead using WORK(1), since the two vectors
         * for CS and -SN above are added only if ICOMPQ == 2,
         * and adding them exceeds documented WORK size of 4*n. */
        slasdq("U", 0, n, 0, 0, 0, D, E, NULL, 1, NULL, 1, NULL, 1, work, info);
        goto L40;
    }

    /* If N is smaller than the minimum divide size SMLSIZ, then solve
     * the problem with another solver. */
    if (n <= SMLSIZ) {
        if (icompq == 2) {
            slaset("A", n, n, ZERO, ONE, U, ldu);
            slaset("A", n, n, ZERO, ONE, VT, ldvt);
            slasdq("U", 0, n, n, n, 0, D, E, VT, ldvt, U, ldu, NULL, 1,
                   &work[wstart], info);
        } else if (icompq == 1) {
            iu = 0;
            ivt = iu + n;
            slaset("A", n, n, ZERO, ONE, &Q[iu + qstart * n], n);
            slaset("A", n, n, ZERO, ONE, &Q[ivt + qstart * n], n);
            slasdq("U", 0, n, n, n, 0, D, E,
                   &Q[ivt + qstart * n], n,
                   &Q[iu + qstart * n], n,
                   NULL, 1,
                   &work[wstart], info);
        }
        goto L40;
    }

    if (icompq == 2) {
        slaset("A", n, n, ZERO, ONE, U, ldu);
        slaset("A", n, n, ZERO, ONE, VT, ldvt);
    }

    /* Scale */
    orgnrm = slanst("M", n, D, E);
    if (orgnrm == ZERO) {
        return;
    }
    slascl("G", 0, 0, orgnrm, ONE, n, 1, D, n, &ierr);
    slascl("G", 0, 0, orgnrm, ONE, nm1, 1, E, nm1, &ierr);

    eps = 0.9f * slamch("Epsilon");

    mlvl = (INT)(logf((f32)n / (f32)(SMLSIZ + 1)) / logf(TWO)) + 1;
    smlszp = SMLSIZ + 1;

    if (icompq == 1) {
        iu = 0;
        ivt = iu + SMLSIZ;
        difl = ivt + smlszp;
        difr = difl + mlvl;
        z = difr + mlvl * 2;
        ic = z + mlvl;
        is = ic + 1;
        poles = is + 1;
        givnum = poles + 2 * mlvl;

        k = 1;
        givptr = 2;
        perm = 3;
        givcol = perm + mlvl;
    }

    for (i = 0; i < n; i++) {
        if (fabsf(D[i]) < eps) {
            D[i] = copysignf(eps, D[i]);
        }
    }

    start = 0;
    sqre = 0;

    for (i = 0; i < nm1; i++) {
        if (fabsf(E[i]) < eps || i == nm1 - 1) {
            /* Subproblem found. First determine its size and then
             * apply divide and conquer on it. */
            if (i < nm1 - 1) {
                /* A subproblem with E[i] small for i < nm1-1 */
                nsize = i - start + 1;
            } else if (fabsf(E[i]) >= eps) {
                /* A subproblem with E[nm1-1] not too small but i = nm1-1 */
                nsize = n - start;
            } else {
                /* A subproblem with E[nm1-1] small. This implies an
                 * 1-by-1 subproblem at D[n-1]. Solve this 1-by-1 problem first. */
                nsize = i - start + 1;
                if (icompq == 2) {
                    U[(n - 1) + (n - 1) * ldu] = copysignf(ONE, D[n - 1]);
                    VT[(n - 1) + (n - 1) * ldvt] = ONE;
                } else if (icompq == 1) {
                    Q[(n - 1) + qstart * n] = copysignf(ONE, D[n - 1]);
                    Q[(n - 1) + (SMLSIZ + qstart) * n] = ONE;
                }
                D[n - 1] = fabsf(D[n - 1]);
            }

            if (icompq == 2) {
                slasd0(nsize, sqre, &D[start], &E[start],
                       &U[start + start * ldu], ldu,
                       &VT[start + start * ldvt], ldvt,
                       SMLSIZ, IWORK, &work[wstart], info);
            } else {
                slasda(icompq, SMLSIZ, nsize, sqre, &D[start], &E[start],
                       &Q[start + (iu + qstart) * n], n,
                       &Q[start + (ivt + qstart) * n],
                       &IQ[start + k * n],
                       &Q[start + (difl + qstart) * n],
                       &Q[start + (difr + qstart) * n],
                       &Q[start + (z + qstart) * n],
                       &Q[start + (poles + qstart) * n],
                       &IQ[start + givptr * n],
                       &IQ[start + givcol * n], n,
                       &IQ[start + perm * n],
                       &Q[start + (givnum + qstart) * n],
                       &Q[start + (ic + qstart) * n],
                       &Q[start + (is + qstart) * n],
                       &work[wstart], IWORK, info);
            }
            if (*info != 0) {
                return;
            }
            start = i + 1;
        }
    }

    /* Unscale */
    slascl("G", 0, 0, ONE, orgnrm, n, 1, D, n, &ierr);

L40:
    /* Use Selection Sort to minimize swaps of singular vectors */
    for (ii = 1; ii < n; ii++) {
        i = ii - 1;
        kk = i;
        p = D[i];
        for (j = ii; j < n; j++) {
            if (D[j] > p) {
                kk = j;
                p = D[j];
            }
        }
        if (kk != i) {
            D[kk] = D[i];
            D[i] = p;
            if (icompq == 1) {
                IQ[i] = kk;
            } else if (icompq == 2) {
                cblas_sswap(n, &U[i * ldu], 1, &U[kk * ldu], 1);
                cblas_sswap(n, &VT[i], ldvt, &VT[kk], ldvt);
            }
        } else if (icompq == 1) {
            IQ[i] = i;
        }
    }

    /* If ICOMPQ = 1, use IQ(n-1,0) as the indicator for UPLO */
    if (icompq == 1) {
        if (iuplo == 1) {
            IQ[n - 1] = 1;
        } else {
            IQ[n - 1] = 0;
        }
    }

    /* If B is lower bidiagonal, update U by those Givens rotations
     * which rotated B to be upper bidiagonal */
    if (iuplo == 2 && icompq == 2) {
        slasr("L", "V", "B", n, n, work, &work[n - 1], U, ldu);
    }
}
