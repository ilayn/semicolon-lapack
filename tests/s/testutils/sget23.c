/**
 * @file sget23.c
 * @brief SGET23 checks the nonsymmetric eigenvalue problem driver SGEEVX.
 *
 * Port of LAPACK's TESTING/EIG/sget23.f to C.
 */

#include <math.h>
#include <stdlib.h>
#include "semicolon_cblas.h"
#include "verify.h"
/**
 * SGET23 checks the nonsymmetric eigenvalue problem driver SGEEVX.
 *
 * If COMP = 0, the first 8 of the following tests will be
 * performed on the input matrix A, and also test 9 if LWORK is
 * sufficiently large.
 * If COMP = 1 all 11 tests will be performed.
 *
 *    (1)     | A * VR - VR * W | / ( n |A| ulp )
 *    (2)     | A**H * VL - VL * W**H | / ( n |A| ulp )
 *    (3)     | |VR(i)| - 1 | / ulp and largest component real
 *    (4)     | |VL(i)| - 1 | / ulp and largest component real
 *    (5)     0 if W(full) = W(partial), 1/ulp otherwise
 *    (6)     0 if VR(full) = VR(partial), 1/ulp otherwise
 *    (7)     0 if VL(full) = VL(partial), 1/ulp otherwise
 *    (8)     0 if SCALE, ILO, IHI, ABNRM (full) =
 *                 SCALE, ILO, IHI, ABNRM (partial), 1/ulp otherwise
 *    (9)     0 if RCONDV(full) = RCONDV(partial), 1/ulp otherwise
 *   (10)     |RCONDV - RCDVIN| / cond(RCONDV)
 *   (11)     |RCONDE - RCDEIN| / cond(RCONDE)
 */
void sget23(const INT comp, const char* balanc, const INT jtype,
            const f32 thresh, const INT n,
            f32* A, const INT lda, f32* H,
            f32* wr, f32* wi, f32* wr1, f32* wi1,
            f32* VL, const INT ldvl, f32* VR, const INT ldvr,
            f32* LRE, const INT ldlre,
            f32* rcondv, f32* rcndv1, const f32* rcdvin,
            f32* rconde, f32* rcnde1, const f32* rcdein,
            f32* scale, f32* scale1, f32* result,
            f32* work, const INT lwork, INT* iwork, INT* info)
{
    (void)jtype;
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 TWO = 2.0f;
    const f32 EPSIN = 5.9605e-8f;

    INT nobal, balok;
    INT i, j, jj, kmin;
    INT ihi, ihi1, iinfo, ilo, ilo1, isens, isensm;
    f32 abnrm, abnrm1, eps, smlnum, tnrm, tol, tolin;
    f32 ulp, ulpinv, v, vimin, vmax, vmx, vrmin, vrmx, vtst, wdif, wnrm;
    const char* sens[2] = {"N", "V"};
    f32 dum[1], res[2];
    char sense_str[2];

    /* Check for errors */
    nobal = (balanc[0] == 'N' || balanc[0] == 'n');
    balok = nobal ||
            (balanc[0] == 'P' || balanc[0] == 'p') ||
            (balanc[0] == 'S' || balanc[0] == 's') ||
            (balanc[0] == 'B' || balanc[0] == 'b');
    *info = 0;
    if (!balok) {
        *info = -2;
    } else if (thresh < ZERO) {
        *info = -4;
    } else if (n < 0) {
        *info = -5;
    } else if (lda < 1 || lda < n) {
        *info = -7;
    } else if (ldvl < 1 || ldvl < n) {
        *info = -13;
    } else if (ldvr < 1 || ldvr < n) {
        *info = -15;
    } else if (ldlre < 1 || ldlre < n) {
        *info = -17;
    } else if (lwork < 3 * n || (comp && lwork < 6 * n + n * n)) {
        *info = -28;
    }

    if (*info != 0)
        return;

    /* Quick return if nothing to do */
    for (i = 0; i < 11; i++)
        result[i] = -ONE;

    if (n == 0)
        return;

    INT* perm = malloc(n * sizeof(INT));

    /* More Important constants */
    ulp = slamch("P");
    smlnum = slamch("S");
    ulpinv = ONE / ulp;

    /* Compute eigenvalues and eigenvectors, and test them */
    if (lwork >= 6 * n + n * n) {
        sense_str[0] = 'B';
        sense_str[1] = '\0';
        isensm = 2;
    } else {
        sense_str[0] = 'E';
        sense_str[1] = '\0';
        isensm = 1;
    }
    slacpy("F", n, n, A, lda, H, lda);
    sgeevx(balanc, "V", "V", sense_str, n, H, lda, wr, wi, VL, ldvl,
           VR, ldvr, &ilo, &ihi, scale, &abnrm, rconde, rcondv,
           work, lwork, iwork, &iinfo);
    if (iinfo != 0) {
        result[0] = ulpinv;
        *info = (iinfo < 0) ? -iinfo : iinfo;
        free(perm);
        return;
    }

    /* Do Test (1) */
    sget22("N", "N", "N", n, A, lda, VR, ldvr, wr, wi, work, res);
    result[0] = res[0];

    /* Do Test (2) */
    sget22("T", "N", "T", n, A, lda, VL, ldvl, wr, wi, work, res);
    result[1] = res[0];

    /* Do Test (3) */
    for (j = 0; j < n; j++) {
        tnrm = ONE;
        if (wi[j] == ZERO) {
            tnrm = cblas_snrm2(n, &VR[j * ldvr], 1);
        } else if (wi[j] > ZERO) {
            tnrm = slapy2(cblas_snrm2(n, &VR[j * ldvr], 1),
                          cblas_snrm2(n, &VR[(j + 1) * ldvr], 1));
        }
        v = (ulpinv < fabsf(tnrm - ONE) / ulp) ? ulpinv : fabsf(tnrm - ONE) / ulp;
        result[2] = (result[2] > v) ? result[2] : v;
        if (wi[j] > ZERO) {
            vmx = ZERO;
            vrmx = ZERO;
            for (jj = 0; jj < n; jj++) {
                vtst = slapy2(VR[jj + j * ldvr], VR[jj + (j + 1) * ldvr]);
                if (vtst > vmx)
                    vmx = vtst;
                if (VR[jj + (j + 1) * ldvr] == ZERO &&
                    fabsf(VR[jj + j * ldvr]) > vrmx)
                    vrmx = fabsf(VR[jj + j * ldvr]);
            }
            if (vrmx / vmx < ONE - TWO * ulp)
                result[2] = ulpinv;
        }
    }

    /* Do Test (4) */
    for (j = 0; j < n; j++) {
        tnrm = ONE;
        if (wi[j] == ZERO) {
            tnrm = cblas_snrm2(n, &VL[j * ldvl], 1);
        } else if (wi[j] > ZERO) {
            tnrm = slapy2(cblas_snrm2(n, &VL[j * ldvl], 1),
                          cblas_snrm2(n, &VL[(j + 1) * ldvl], 1));
        }
        v = (ulpinv < fabsf(tnrm - ONE) / ulp) ? ulpinv : fabsf(tnrm - ONE) / ulp;
        result[3] = (result[3] > v) ? result[3] : v;
        if (wi[j] > ZERO) {
            vmx = ZERO;
            vrmx = ZERO;
            for (jj = 0; jj < n; jj++) {
                vtst = slapy2(VL[jj + j * ldvl], VL[jj + (j + 1) * ldvl]);
                if (vtst > vmx)
                    vmx = vtst;
                if (VL[jj + (j + 1) * ldvl] == ZERO &&
                    fabsf(VL[jj + j * ldvl]) > vrmx)
                    vrmx = fabsf(VL[jj + j * ldvl]);
            }
            if (vrmx / vmx < ONE - TWO * ulp)
                result[3] = ulpinv;
        }
    }

    /* Test for all options of computing condition numbers */
    for (isens = 0; isens < isensm; isens++) {

        /* Compute eigenvalues only, and test them */
        slacpy("F", n, n, A, lda, H, lda);
        sgeevx(balanc, "N", "N", sens[isens], n, H, lda, wr1, wi1, dum,
               1, dum, 1, &ilo1, &ihi1, scale1, &abnrm1, rcnde1,
               rcndv1, work, lwork, iwork, &iinfo);
        if (iinfo != 0) {
            result[0] = ulpinv;
            *info = (iinfo < 0) ? -iinfo : iinfo;
            goto label_190;
        }

        /* Do Test (5) */
        /*
         * The runs with and without eigenvectors can return the eigenvalues
         * in a different order, so W1 is paired with W by closest match
         * instead of by index.
         */
        spair_eigs(n, wr, wi, wr1, wi1, perm);
        wnrm = ZERO;
        wdif = ZERO;
        for (j = 0; j < n; j++) {
            INT k = perm[j];
            wnrm = (wnrm > fabsf(wr[j]) + fabsf(wi[j])) ? wnrm : fabsf(wr[j]) + fabsf(wi[j]);
            wnrm = (wnrm > fabsf(wr1[k]) + fabsf(wi1[k])) ? wnrm : fabsf(wr1[k]) + fabsf(wi1[k]);
            wdif = (wdif > fabsf(wr[j] - wr1[k]) + fabsf(wi[j] - wi1[k]))
                   ? wdif : fabsf(wr[j] - wr1[k]) + fabsf(wi[j] - wi1[k]);
        }
        v = ulp * (f32)n * ((wnrm > wdif) ? wnrm : wdif);
        v = wdif / ((smlnum > v) ? smlnum : v);
        result[4] = (result[4] > v) ? result[4] : v;

        /* Do Test (8) */
        if (!nobal) {
            for (j = 0; j < n; j++) {
                if (scale[j] != scale1[j])
                    result[7] = ulpinv;
            }
            if (ilo != ilo1)
                result[7] = ulpinv;
            if (ihi != ihi1)
                result[7] = ulpinv;
            if (abnrm != abnrm1)
                result[7] = ulpinv;
        }

        /* Do Test (9) */
        if (isens == 1 && n > 1) {
            for (j = 0; j < n; j++) {
                if (rcondv[j] != rcndv1[j])
                    result[8] = ulpinv;
            }
        }

        /* Compute eigenvalues and right eigenvectors, and test them */
        slacpy("F", n, n, A, lda, H, lda);
        sgeevx(balanc, "N", "V", sens[isens], n, H, lda, wr1, wi1, dum,
               1, LRE, ldlre, &ilo1, &ihi1, scale1, &abnrm1, rcnde1,
               rcndv1, work, lwork, iwork, &iinfo);
        if (iinfo != 0) {
            result[0] = ulpinv;
            *info = (iinfo < 0) ? -iinfo : iinfo;
            goto label_190;
        }

        /* Do Test (5) again */
        spair_eigs(n, wr, wi, wr1, wi1, perm);
        wnrm = ZERO;
        wdif = ZERO;
        for (j = 0; j < n; j++) {
            INT k = perm[j];
            wnrm = (wnrm > fabsf(wr[j]) + fabsf(wi[j])) ? wnrm : fabsf(wr[j]) + fabsf(wi[j]);
            wnrm = (wnrm > fabsf(wr1[k]) + fabsf(wi1[k])) ? wnrm : fabsf(wr1[k]) + fabsf(wi1[k]);
            wdif = (wdif > fabsf(wr[j] - wr1[k]) + fabsf(wi[j] - wi1[k]))
                   ? wdif : fabsf(wr[j] - wr1[k]) + fabsf(wi[j] - wi1[k]);
        }
        v = ulp * (f32)n * ((wnrm > wdif) ? wnrm : wdif);
        v = wdif / ((smlnum > v) ? smlnum : v);
        result[4] = (result[4] > v) ? result[4] : v;

        /* Do Test (6) */
        for (j = 0; j < n; j++) {
            for (jj = 0; jj < n; jj++) {
                if (VR[j + jj * ldvr] != LRE[j + jj * ldlre])
                    result[5] = ulpinv;
            }
        }

        /* Do Test (8) again */
        if (!nobal) {
            for (j = 0; j < n; j++) {
                if (scale[j] != scale1[j])
                    result[7] = ulpinv;
            }
            if (ilo != ilo1)
                result[7] = ulpinv;
            if (ihi != ihi1)
                result[7] = ulpinv;
            if (abnrm != abnrm1)
                result[7] = ulpinv;
        }

        /* Do Test (9) again */
        if (isens == 1 && n > 1) {
            for (j = 0; j < n; j++) {
                if (rcondv[j] != rcndv1[j])
                    result[8] = ulpinv;
            }
        }

        /* Compute eigenvalues and left eigenvectors, and test them */
        slacpy("F", n, n, A, lda, H, lda);
        sgeevx(balanc, "V", "N", sens[isens], n, H, lda, wr1, wi1, LRE,
               ldlre, dum, 1, &ilo1, &ihi1, scale1, &abnrm1, rcnde1,
               rcndv1, work, lwork, iwork, &iinfo);
        if (iinfo != 0) {
            result[0] = ulpinv;
            *info = (iinfo < 0) ? -iinfo : iinfo;
            goto label_190;
        }

        /* Do Test (5) again */
        spair_eigs(n, wr, wi, wr1, wi1, perm);
        wnrm = ZERO;
        wdif = ZERO;
        for (j = 0; j < n; j++) {
            INT k = perm[j];
            wnrm = (wnrm > fabsf(wr[j]) + fabsf(wi[j])) ? wnrm : fabsf(wr[j]) + fabsf(wi[j]);
            wnrm = (wnrm > fabsf(wr1[k]) + fabsf(wi1[k])) ? wnrm : fabsf(wr1[k]) + fabsf(wi1[k]);
            wdif = (wdif > fabsf(wr[j] - wr1[k]) + fabsf(wi[j] - wi1[k]))
                   ? wdif : fabsf(wr[j] - wr1[k]) + fabsf(wi[j] - wi1[k]);
        }
        v = ulp * (f32)n * ((wnrm > wdif) ? wnrm : wdif);
        v = wdif / ((smlnum > v) ? smlnum : v);
        result[4] = (result[4] > v) ? result[4] : v;

        /* Do Test (7) */
        for (j = 0; j < n; j++) {
            for (jj = 0; jj < n; jj++) {
                if (VL[j + jj * ldvl] != LRE[j + jj * ldlre])
                    result[6] = ulpinv;
            }
        }

        /* Do Test (8) again */
        if (!nobal) {
            for (j = 0; j < n; j++) {
                if (scale[j] != scale1[j])
                    result[7] = ulpinv;
            }
            if (ilo != ilo1)
                result[7] = ulpinv;
            if (ihi != ihi1)
                result[7] = ulpinv;
            if (abnrm != abnrm1)
                result[7] = ulpinv;
        }

        /* Do Test (9) again */
        if (isens == 1 && n > 1) {
            for (j = 0; j < n; j++) {
                if (rcondv[j] != rcndv1[j])
                    result[8] = ulpinv;
            }
        }

label_190:
        ;
    }

    /* If COMP, compare condition numbers to precomputed ones */
    if (comp) {
        slacpy("F", n, n, A, lda, H, lda);
        sgeevx("N", "V", "V", "B", n, H, lda, wr, wi, VL, ldvl,
               VR, ldvr, &ilo, &ihi, scale, &abnrm, rconde, rcondv,
               work, lwork, iwork, &iinfo);
        if (iinfo != 0) {
            result[0] = ulpinv;
            *info = (iinfo < 0) ? -iinfo : iinfo;
            goto label_250;
        }

        /* Sort eigenvalues and condition numbers lexicographically
         * to compare with inputs */
        for (i = 0; i < n - 1; i++) {
            kmin = i;
            vrmin = wr[i];
            vimin = wi[i];
            for (j = i + 1; j < n; j++) {
                if (wr[j] < vrmin) {
                    kmin = j;
                    vrmin = wr[j];
                    vimin = wi[j];
                }
            }
            wr[kmin] = wr[i];
            wi[kmin] = wi[i];
            wr[i] = vrmin;
            wi[i] = vimin;
            vrmin = rconde[kmin];
            rconde[kmin] = rconde[i];
            rconde[i] = vrmin;
            vrmin = rcondv[kmin];
            rcondv[kmin] = rcondv[i];
            rcondv[i] = vrmin;
        }

        /* Compare condition numbers for eigenvectors
         * taking their condition numbers into account */
        result[9] = ZERO;
        eps = fmaxf(EPSIN, ulp);
        v = fmaxf((f32)n * eps * abnrm, smlnum);
        if (abnrm == ZERO)
            v = ONE;
        for (i = 0; i < n; i++) {
            if (v > rcondv[i] * rconde[i]) {
                tol = rcondv[i];
            } else {
                tol = v / rconde[i];
            }
            if (v > rcdvin[i] * rcdein[i]) {
                tolin = rcdvin[i];
            } else {
                tolin = v / rcdein[i];
            }
            tol = fmaxf(tol, smlnum / eps);
            tolin = fmaxf(tolin, smlnum / eps);
            if (eps * (rcdvin[i] - tolin) > rcondv[i] + tol) {
                vmax = ONE / eps;
            } else if (rcdvin[i] - tolin > rcondv[i] + tol) {
                vmax = (rcdvin[i] - tolin) / (rcondv[i] + tol);
            } else if (rcdvin[i] + tolin < eps * (rcondv[i] - tol)) {
                vmax = ONE / eps;
            } else if (rcdvin[i] + tolin < rcondv[i] - tol) {
                vmax = (rcondv[i] - tol) / (rcdvin[i] + tolin);
            } else {
                vmax = ONE;
            }
            result[9] = (result[9] > vmax) ? result[9] : vmax;
        }

        /* Compare condition numbers for eigenvalues
         * taking their condition numbers into account */
        result[10] = ZERO;
        for (i = 0; i < n; i++) {
            if (v > rcondv[i]) {
                tol = ONE;
            } else {
                tol = v / rcondv[i];
            }
            if (v > rcdvin[i]) {
                tolin = ONE;
            } else {
                tolin = v / rcdvin[i];
            }
            tol = fmaxf(tol, smlnum / eps);
            tolin = fmaxf(tolin, smlnum / eps);
            if (eps * (rcdein[i] - tolin) > rconde[i] + tol) {
                vmax = ONE / eps;
            } else if (rcdein[i] - tolin > rconde[i] + tol) {
                vmax = (rcdein[i] - tolin) / (rconde[i] + tol);
            } else if (rcdein[i] + tolin < eps * (rconde[i] - tol)) {
                vmax = ONE / eps;
            } else if (rcdein[i] + tolin < rconde[i] - tol) {
                vmax = (rconde[i] - tol) / (rcdein[i] + tolin);
            } else {
                vmax = ONE;
            }
            result[10] = (result[10] > vmax) ? result[10] : vmax;
        }
label_250:
        ;
    }
    free(perm);
}
