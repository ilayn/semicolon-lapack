/**
 * @file zlaqz2.c
 * @brief ZLAQZ2 performs aggressive early deflation (AED).
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"

/**
 * ZLAQZ2 performs AED.
 *
 * @param[in]     ilschur  Determines whether or not to update the full Schur form.
 * @param[in]     ilq      Determines whether or not to update the matrix Q.
 * @param[in]     ilz      Determines whether or not to update the matrix Z.
 * @param[in]     n        The order of the matrices A, B, Q, and Z. `n>=0`.
 * @param[in]     ilo
 * @param[in]     ihi      `ilo` and `ihi` mark the rows and columns of (A,B) which
 *                         are to be normalized.
 * @param[in]     nw       The desired size of the deflation window.
 * @param[in,out] A        Array of dimension (`lda`, `n`).
 * @param[in]     lda      The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in,out] B        Array of dimension (`ldb`, `n`).
 * @param[in]     ldb      The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[in,out] Q        Array of dimension (`ldq`, `n`).
 * @param[in]     ldq
 * @param[in,out] Z        Array of dimension (`ldz`, `n`).
 * @param[in]     ldz
 * @param[out]    ns       The number of unconverged eigenvalues available to
 *                         use as shifts.
 * @param[out]    nd       The number of converged eigenvalues found.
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
 * @param[in,out] QC       Array of dimension (`ldqc`, `nw`).
 * @param[in]     ldqc
 * @param[in,out] ZC       Array of dimension (`ldzc`, `nw`).
 * @param[in]     ldzc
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
 */
void zlaqz2(const INT ilschur, const INT ilq, const INT ilz,
            const INT n, const INT ilo, const INT ihi, const INT nw,
            c128* restrict A, const INT lda,
            c128* restrict B, const INT ldb,
            c128* restrict Q, const INT ldq,
            c128* restrict Z, const INT ldz,
            INT* ns, INT* nd,
            c128* restrict alpha,
            c128* restrict beta,
            c128* restrict QC, const INT ldqc,
            c128* restrict ZC, const INT ldzc,
            c128* restrict work, const INT lwork,
            f64* restrict rwork, const INT rec, INT* info)
{
    const c128 CZERO = CMPLX(0.0, 0.0);
    const c128 CONE = CMPLX(1.0, 0.0);
    const f64 ZERO = 0.0;

    INT jw, kwtop, kwbot, istopm, istartm, k, k2, ztgexc_info,
        ifst, ilst, lworkreq, qz_small_info;
    f64 smlnum, ulp, safmin, c1, tempr;
    c128 s, s1, temp;

    *info = 0;

    /* Set up deflation window */
    jw = (nw < ihi - ilo + 1) ? nw : ihi - ilo + 1;
    kwtop = ihi - jw + 1;
    if (kwtop == ilo) {
        s = CZERO;
    } else {
        s = A[kwtop + (kwtop - 1) * lda];
    }

    /* Determine required workspace */
    ilst = jw - 1;
    zlaqz0("S", "V", "V", jw, 0, jw - 1, &A[kwtop + kwtop * lda], lda,
           &B[kwtop + kwtop * ldb], ldb, alpha, beta, QC, ldqc, ZC,
           ldzc, work, -1, rwork, rec + 1, &qz_small_info);
    lworkreq = (INT)creal(work[0]) + 2 * jw * jw;
    {
        INT t1 = n * nw;
        INT t2 = 2 * nw * nw + n;
        if (t1 > lworkreq) lworkreq = t1;
        if (t2 > lworkreq) lworkreq = t2;
    }
    if (lwork == -1) {
        /* workspace query, quick return */
        work[0] = CMPLX((f64)lworkreq, 0.0);
        return;
    } else if (lwork < lworkreq) {
        *info = -25;
    }

    if (*info != 0) {
        xerbla("ZLAQZ2", -(*info));
        return;
    }

    /* Get machine constants */
    safmin = dlamch("S");
    ulp = dlamch("P");
    smlnum = safmin * ((f64)n / ulp);

    if (ihi == kwtop) {
        /* 1 by 1 deflation window, just try a regular deflation */
        alpha[kwtop] = A[kwtop + kwtop * lda];
        beta[kwtop] = B[kwtop + kwtop * ldb];
        *ns = 1;
        *nd = 0;
        if (cabs(s) <= ((smlnum > ulp * cabs(A[kwtop + kwtop * lda])) ? smlnum : ulp * cabs(A[kwtop + kwtop * lda]))) {
            *ns = 0;
            *nd = 1;
            if (kwtop > ilo) {
                A[kwtop + (kwtop - 1) * lda] = CZERO;
            }
        }
    }

    /* Store window in case of convergence failure */
    zlacpy("A", jw, jw, &A[kwtop + kwtop * lda], lda, work, jw);
    zlacpy("A", jw, jw, &B[kwtop + kwtop * ldb], ldb,
           &work[jw * jw], jw);

    /* Transform window to real schur form */
    zlaset("F", jw, jw, CZERO, CONE, QC, ldqc);
    zlaset("F", jw, jw, CZERO, CONE, ZC, ldzc);
    zlaqz0("S", "V", "V", jw, 0, jw - 1, &A[kwtop + kwtop * lda], lda,
           &B[kwtop + kwtop * ldb], ldb, alpha, beta, QC, ldqc, ZC,
           ldzc, &work[2 * jw * jw], lwork - 2 * jw * jw, rwork,
           rec + 1, &qz_small_info);

    if (qz_small_info != 0) {
        /* Convergence failure, restore the window and exit */
        *nd = 0;
        *ns = jw - qz_small_info;
        zlacpy("A", jw, jw, work, jw, &A[kwtop + kwtop * lda], lda);
        zlacpy("A", jw, jw, &work[jw * jw], jw,
               &B[kwtop + kwtop * ldb], ldb);
        return;
    }

    /* Deflation detection loop */
    if (kwtop == ilo || s == CZERO) {
        kwbot = kwtop - 1;
    } else {
        kwbot = ihi;
        k = 0;
        k2 = 0;
        while (k < jw) {
            /* Try to deflate eigenvalue */
            tempr = cabs(A[kwbot + kwbot * lda]);
            if (tempr == ZERO) {
                tempr = cabs(s);
            }
            if (cabs(s * QC[0 + (kwbot - kwtop) * ldqc]) <=
                ((ulp * tempr > smlnum) ? ulp * tempr : smlnum)) {
                /* Deflatable */
                kwbot = kwbot - 1;
            } else {
                /* Not deflatable, move out of the way */
                ifst = kwbot - kwtop;
                ilst = k2;
                ztgexc(1, 1, jw, &A[kwtop + kwtop * lda],
                       lda, &B[kwtop + kwtop * ldb], ldb, QC, ldqc,
                       ZC, ldzc, ifst, &ilst, &ztgexc_info);
                k2 = k2 + 1;
            }

            k = k + 1;
        }
    }

    /* Store eigenvalues */
    *nd = ihi - kwbot;
    *ns = jw - *nd;
    k = kwtop;
    while (k <= ihi) {
        alpha[k] = A[k + k * lda];
        beta[k] = B[k + k * ldb];
        k = k + 1;
    }

    if (kwtop != ilo && s != CZERO) {
        /* Reflect spike back, this will create optimally packed bulges */
        {
            c128 a_val = A[kwtop + (kwtop - 1) * lda];
            for (INT i = kwtop; i <= kwbot; i++) {
                A[i + (kwtop - 1) * lda] = a_val *
                                            conj(QC[0 + (i - kwtop) * ldqc]);
            }
        }
        for (k = kwbot - 1; k >= kwtop; k--) {
            zlartg(A[k + (kwtop - 1) * lda], A[k + 1 + (kwtop - 1) * lda],
                   &c1, &s1, &temp);
            A[k + (kwtop - 1) * lda] = temp;
            A[k + 1 + (kwtop - 1) * lda] = CZERO;
            k2 = (kwtop > k - 1) ? kwtop : k - 1;
            zrot(ihi - k2 + 1, &A[k + k2 * lda], lda,
                 &A[k + 1 + k2 * lda], lda, c1, s1);
            zrot(ihi - k + 2, &B[k + (k - 1) * ldb], ldb,
                 &B[k + 1 + (k - 1) * ldb], ldb, c1, s1);
            zrot(jw, &QC[0 + (k - kwtop) * ldqc], 1,
                 &QC[0 + (k + 1 - kwtop) * ldqc], 1, c1, conj(s1));
        }

        /* Chase bulges down */
        k = kwbot - 1;
        while (k >= kwtop) {

            /* Move bulge down and remove it */
            for (k2 = k; k2 <= kwbot - 1; k2++) {
                zlaqz1(1, 1, k2, kwtop, kwtop + jw - 1,
                        kwbot, A, lda, B, ldb, jw, kwtop, QC, ldqc,
                        jw, kwtop, ZC, ldzc);
            }

            k = k - 1;
        }

    }

    /* Apply Qc and Zc to rest of the matrix */
    if (ilschur) {
        istartm = 0;
        istopm = n - 1;
    } else {
        istartm = ilo;
        istopm = ihi;
    }

    if (istopm - ihi > 0) {
        cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    jw, istopm - ihi, jw, &CONE, QC, ldqc,
                    &A[kwtop + (ihi + 1) * lda], lda, &CZERO, work, jw);
        zlacpy("A", jw, istopm - ihi, work, jw,
               &A[kwtop + (ihi + 1) * lda], lda);
        cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    jw, istopm - ihi, jw, &CONE, QC, ldqc,
                    &B[kwtop + (ihi + 1) * ldb], ldb, &CZERO, work, jw);
        zlacpy("A", jw, istopm - ihi, work, jw,
               &B[kwtop + (ihi + 1) * ldb], ldb);
    }
    if (ilq) {
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    n, jw, jw, &CONE, &Q[0 + kwtop * ldq], ldq, QC,
                    ldqc, &CZERO, work, n);
        zlacpy("A", n, jw, work, n, &Q[0 + kwtop * ldq], ldq);
    }

    if (kwtop - istartm > 0) {
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    kwtop - istartm, jw, jw, &CONE,
                    &A[istartm + kwtop * lda], lda, ZC, ldzc, &CZERO, work,
                    kwtop - istartm);
        zlacpy("A", kwtop - istartm, jw, work, kwtop - istartm,
               &A[istartm + kwtop * lda], lda);
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    kwtop - istartm, jw, jw, &CONE,
                    &B[istartm + kwtop * ldb], ldb, ZC, ldzc, &CZERO, work,
                    kwtop - istartm);
        zlacpy("A", kwtop - istartm, jw, work, kwtop - istartm,
               &B[istartm + kwtop * ldb], ldb);
    }
    if (ilz) {
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    n, jw, jw, &CONE, &Z[0 + kwtop * ldz], ldz, ZC,
                    ldzc, &CZERO, work, n);
        zlacpy("A", n, jw, work, n, &Z[0 + kwtop * ldz], ldz);
    }
}
