/**
 * @file claqz3.c
 * @brief CLAQZ3 executes a single multishift QZ sweep.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CLAQZ3 executes a single multishift QZ sweep.
 *
 * @param[in]     ilschur         Determines whether or not to update the full Schur form.
 * @param[in]     ilq             Determines whether or not to update the matrix Q.
 * @param[in]     ilz             Determines whether or not to update the matrix Z.
 * @param[in]     n               The order of the matrices A, B, Q, and Z. `n>=0`.
 * @param[in]     ilo
 * @param[in]     ihi
 * @param[in]     nshifts         The desired number of shifts to use.
 * @param[in]     nblock_desired  The desired size of the computational windows.
 * @param[in,out] alpha           Array. `alpha` contains
 *                                the alpha parts of the shifts to use.
 * @param[in,out] beta            Array. `beta` contains
 *                                the scale of the shifts to use.
 * @param[in,out] A               Array of dimension (`lda`, `n`).
 * @param[in]     lda             The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in,out] B               Array of dimension (`ldb`, `n`).
 * @param[in]     ldb             The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[in,out] Q               Array of dimension (`ldq`, `n`).
 * @param[in]     ldq
 * @param[in,out] Z               Array of dimension (`ldz`, `n`).
 * @param[in]     ldz
 * @param[in,out] QC              Array of dimension (`ldqc`, `nblock_desired`).
 * @param[in]     ldqc
 * @param[in,out] ZC              Array of dimension (`ldzc`, `nblock_desired`).
 * @param[in]     ldzc
 * @param[out]    work            Array of dimension (`max(1,lwork)`).
 *                                On exit, if `info>=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork           The dimension of the array `work`. `lwork>=n*nblock_desired`.
 *                                If `lwork=-1`, then a workspace query is assumed; the routine
 *                                only calculates the optimal size of the `work` array, returns
 *                                this value as the first entry of the `work` array, and no error
 *                                message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                                - `info=0`: successful exit
 *                                - `info<0`: if `info=-i`, the i-th argument had an illegal value
 */
void claqz3(
    const INT ilschur,
    const INT ilq,
    const INT ilz,
    const INT n,
    const INT ilo,
    const INT ihi,
    const INT nshifts,
    const INT nblock_desired,
    c64* restrict alpha,
    c64* restrict beta,
    c64* restrict A,
    const INT lda,
    c64* restrict B,
    const INT ldb,
    c64* restrict Q,
    const INT ldq,
    c64* restrict Z,
    const INT ldz,
    c64* restrict QC,
    const INT ldqc,
    c64* restrict ZC,
    const INT ldzc,
    c64* restrict work,
    const INT lwork,
    INT* info)
{
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    const f32 ONE = 1.0f;

    INT i, j, ns, istartm, istopm, sheight, swidth, k, np;
    INT istartb, istopb, ishift, nblock, npos;
    f32 safmin, safmax, c, scale;
    c64 s, temp, temp2, temp3;

    *info = 0;
    if (nblock_desired < nshifts + 1) {
        *info = -8;
    }
    if (lwork == -1) {
        /* workspace query, quick return */
        work[0] = CMPLXF((f32)(n * nblock_desired), 0.0f);
        return;
    } else if (lwork < n * nblock_desired) {
        *info = -25;
    }

    if (*info != 0) {
        xerbla("CLAQZ3", -(*info));
        return;
    }

    /* Get machine constants */
    safmin = slamch("S");
    safmax = ONE / safmin;

    if (ilo >= ihi) {
        return;
    }

    if (ilschur) {
        istartm = 0;
        istopm = n - 1;
    } else {
        istartm = ilo;
        istopm = ihi;
    }

    ns = nshifts;
    npos = (nblock_desired - ns > 1) ? nblock_desired - ns : 1;

    /* The following block introduces the shifts and chases
       them down one by one just enough to make space for
       the other shifts. The near-the-diagonal block is
       of size (ns+1) x ns. */

    claset("F", ns + 1, ns + 1, CZERO, CONE, QC, ldqc);
    claset("F", ns, ns, CZERO, CONE, ZC, ldzc);

    for (i = 0; i < ns; i++) {
        /* Introduce the shift */
        scale = sqrtf(cabsf(alpha[i])) * sqrtf(cabsf(beta[i]));
        if (scale >= safmin && scale <= safmax) {
            alpha[i] = alpha[i] / scale;
            beta[i] = beta[i] / scale;
        }

        temp2 = beta[i] * A[ilo + ilo * lda] - alpha[i] * B[ilo + ilo * ldb];
        temp3 = beta[i] * A[(ilo + 1) + ilo * lda];

        if (cabsf(temp2) > safmax || cabsf(temp3) > safmax) {
            temp2 = CONE;
            temp3 = CZERO;
        }

        clartg(temp2, temp3, &c, &s, &temp);
        crot(ns, &A[ilo + ilo * lda], lda, &A[(ilo + 1) + ilo * lda], lda, c, s);
        crot(ns, &B[ilo + ilo * ldb], ldb, &B[(ilo + 1) + ilo * ldb], ldb, c, s);
        crot(ns + 1, &QC[0], 1, &QC[ldqc], 1, c, conjf(s));

        /* Chase the shift down */
        for (j = 0; j < ns - 1 - i; j++) {
            claqz1(1, 1, j, 0, ns - 1, ihi - ilo,
                    &A[ilo + ilo * lda], lda, &B[ilo + ilo * ldb], ldb,
                    ns + 1, 0, QC, ldqc, ns, 0, ZC, ldzc);
        }
    }

    /* Update the rest of the pencil */

    /* Update A(ilo:ilo+ns,ilo+ns:istopm) and B(ilo:ilo+ns,ilo+ns:istopm)
       from the left with Qc(1:ns+1,1:ns+1)' */
    sheight = ns + 1;
    swidth = istopm - (ilo + ns) + 1;
    if (swidth > 0) {
        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, sheight, swidth, sheight,
                    &CONE, QC, ldqc, &A[ilo + (ilo + ns) * lda], lda, &CZERO, work, sheight);
        clacpy("A", sheight, swidth, work, sheight, &A[ilo + (ilo + ns) * lda], lda);
        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, sheight, swidth, sheight,
                    &CONE, QC, ldqc, &B[ilo + (ilo + ns) * ldb], ldb, &CZERO, work, sheight);
        clacpy("A", sheight, swidth, work, sheight, &B[ilo + (ilo + ns) * ldb], ldb);
    }
    if (ilq) {
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, sheight, sheight,
                    &CONE, &Q[0 + ilo * ldq], ldq, QC, ldqc, &CZERO, work, n);
        clacpy("A", n, sheight, work, n, &Q[0 + ilo * ldq], ldq);
    }

    /* Update A(istartm:ilo-1,ilo:ilo+ns-1) and B(istartm:ilo-1,ilo:ilo+ns-1)
       from the right with Zc(1:ns,1:ns) */
    sheight = ilo - istartm;
    swidth = ns;
    if (sheight > 0) {
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, sheight, swidth, swidth,
                    &CONE, &A[istartm + ilo * lda], lda, ZC, ldzc, &CZERO, work, sheight);
        clacpy("A", sheight, swidth, work, sheight, &A[istartm + ilo * lda], lda);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, sheight, swidth, swidth,
                    &CONE, &B[istartm + ilo * ldb], ldb, ZC, ldzc, &CZERO, work, sheight);
        clacpy("A", sheight, swidth, work, sheight, &B[istartm + ilo * ldb], ldb);
    }
    if (ilz) {
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, swidth, swidth,
                    &CONE, &Z[0 + ilo * ldz], ldz, ZC, ldzc, &CZERO, work, n);
        clacpy("A", n, swidth, work, n, &Z[0 + ilo * ldz], ldz);
    }

    /* The following block chases the shifts down to the bottom
       right block. If possible, a shift is moved down npos
       positions at a time */

    k = ilo;
    while (k < ihi - ns) {
        np = ((ihi - ns - k) < npos) ? (ihi - ns - k) : npos;
        /* Size of the near-the-diagonal block */
        nblock = ns + np;
        /* istartb points to the first row we will be updating */
        istartb = k + 1;
        /* istopb points to the last column we will be updating */
        istopb = k + nblock - 1;

        claset("F", ns + np, ns + np, CZERO, CONE, QC, ldqc);
        claset("F", ns + np, ns + np, CZERO, CONE, ZC, ldzc);

        /* Near the diagonal shift chase */
        for (i = ns - 1; i >= 0; i--) {
            for (j = 0; j <= np - 1; j++) {
                claqz1(1, 1, k + i + j, istartb, istopb, ihi,
                        A, lda, B, ldb, nblock, k + 1, QC, ldqc,
                        nblock, k, ZC, ldzc);
            }
        }

        /* Update rest of the pencil */

        /* Update A(k+1:k+ns+np, k+ns+np:istopm) and
           B(k+1:k+ns+np, k+ns+np:istopm)
           from the left with Qc(1:ns+np,1:ns+np)' */
        sheight = ns + np;
        swidth = istopm - (k + ns + np) + 1;
        if (swidth > 0) {
            cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, sheight, swidth, sheight,
                        &CONE, QC, ldqc, &A[(k + 1) + (k + ns + np) * lda], lda, &CZERO, work, sheight);
            clacpy("A", sheight, swidth, work, sheight, &A[(k + 1) + (k + ns + np) * lda], lda);
            cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, sheight, swidth, sheight,
                        &CONE, QC, ldqc, &B[(k + 1) + (k + ns + np) * ldb], ldb, &CZERO, work, sheight);
            clacpy("A", sheight, swidth, work, sheight, &B[(k + 1) + (k + ns + np) * ldb], ldb);
        }
        if (ilq) {
            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, nblock, nblock,
                        &CONE, &Q[0 + (k + 1) * ldq], ldq, QC, ldqc, &CZERO, work, n);
            clacpy("A", n, nblock, work, n, &Q[0 + (k + 1) * ldq], ldq);
        }

        /* Update A(istartm:k,k:k+ns+npos-1) and B(istartm:k,k:k+ns+npos-1)
           from the right with Zc(1:ns+np,1:ns+np) */
        sheight = k - istartm + 1;
        swidth = nblock;
        if (sheight > 0) {
            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, sheight, swidth, swidth,
                        &CONE, &A[istartm + k * lda], lda, ZC, ldzc, &CZERO, work, sheight);
            clacpy("A", sheight, swidth, work, sheight, &A[istartm + k * lda], lda);
            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, sheight, swidth, swidth,
                        &CONE, &B[istartm + k * ldb], ldb, ZC, ldzc, &CZERO, work, sheight);
            clacpy("A", sheight, swidth, work, sheight, &B[istartm + k * ldb], ldb);
        }
        if (ilz) {
            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, nblock, nblock,
                        &CONE, &Z[0 + k * ldz], ldz, ZC, ldzc, &CZERO, work, n);
            clacpy("A", n, nblock, work, n, &Z[0 + k * ldz], ldz);
        }

        k = k + np;
    }

    /* The following block removes the shifts from the bottom right corner
       one by one. Updates are initially applied to A(ihi-ns+1:ihi,ihi-ns:ihi). */

    claset("F", ns, ns, CZERO, CONE, QC, ldqc);
    claset("F", ns + 1, ns + 1, CZERO, CONE, ZC, ldzc);

    /* istartb points to the first row we will be updating */
    istartb = ihi - ns + 1;
    /* istopb points to the last column we will be updating */
    istopb = ihi;

    for (i = 0; i < ns; i++) {
        /* Chase the shift down to the bottom right corner */
        for (ishift = ihi - i - 1; ishift <= ihi - 1; ishift++) {
            claqz1(1, 1, ishift, istartb, istopb, ihi,
                    A, lda, B, ldb, ns, ihi - ns + 1, QC, ldqc,
                    ns + 1, ihi - ns, ZC, ldzc);
        }
    }

    /* Update rest of the pencil */

    /* Update A(ihi-ns+1:ihi, ihi+1:istopm) from the left with Qc(1:ns,1:ns)' */
    sheight = ns;
    swidth = istopm - ihi;
    if (swidth > 0) {
        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, sheight, swidth, sheight,
                    &CONE, QC, ldqc, &A[(ihi - ns + 1) + (ihi + 1) * lda], lda, &CZERO, work, sheight);
        clacpy("A", sheight, swidth, work, sheight, &A[(ihi - ns + 1) + (ihi + 1) * lda], lda);
        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans, sheight, swidth, sheight,
                    &CONE, QC, ldqc, &B[(ihi - ns + 1) + (ihi + 1) * ldb], ldb, &CZERO, work, sheight);
        clacpy("A", sheight, swidth, work, sheight, &B[(ihi - ns + 1) + (ihi + 1) * ldb], ldb);
    }
    if (ilq) {
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, ns, ns,
                    &CONE, &Q[0 + (ihi - ns + 1) * ldq], ldq, QC, ldqc, &CZERO, work, n);
        clacpy("A", n, ns, work, n, &Q[0 + (ihi - ns + 1) * ldq], ldq);
    }

    /* Update A(istartm:ihi-ns,ihi-ns:ihi) from the right with Zc(1:ns+1,1:ns+1) */
    sheight = ihi - ns - istartm + 1;
    swidth = ns + 1;
    if (sheight > 0) {
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, sheight, swidth, swidth,
                    &CONE, &A[istartm + (ihi - ns) * lda], lda, ZC, ldzc, &CZERO, work, sheight);
        clacpy("A", sheight, swidth, work, sheight, &A[istartm + (ihi - ns) * lda], lda);
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, sheight, swidth, swidth,
                    &CONE, &B[istartm + (ihi - ns) * ldb], ldb, ZC, ldzc, &CZERO, work, sheight);
        clacpy("A", sheight, swidth, work, sheight, &B[istartm + (ihi - ns) * ldb], ldb);
    }
    if (ilz) {
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, ns + 1, ns + 1,
                    &CONE, &Z[0 + (ihi - ns) * ldz], ldz, ZC, ldzc, &CZERO, work, n);
        clacpy("A", n, ns + 1, work, n, &Z[0 + (ihi - ns) * ldz], ldz);
    }
}
