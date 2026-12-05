/**
 * @file slasd3.c
 * @brief SLASD3 finds all square roots of the roots of the secular equation,
 *        as defined by the values in D and Z, and then updates the singular
 *        vectors by matrix multiplication. Used by SBDSDC.
 */

#include "semicolon_lapack_single.h"
#include <math.h>
#include "semicolon_cblas.h"

/**
 * SLASD3 finds all the square roots of the roots of the secular
 * equation, as defined by the values in `D` and `Z`.  It makes the
 * appropriate calls to SLASD4 and then updates the singular
 * vectors by matrix multiplication.
 *
 * SLASD3 is called from SLASD1.
 *
 * @param[in]     nl      The row dimension of the upper block.  `nl>=1`.
 * @param[in]     nr      The row dimension of the lower block.  `nr>=1`.
 * @param[in]     sqre    The bidiagonal matrix has `n = nl + nr + 1` rows and
 *                        `m = n + sqre >= n` columns.
 *                        - `sqre=0`: the lower block is an `nr`-by-`nr` square matrix.
 *                        - `sqre=1`: the lower block is an `nr`-by-(`nr+1`) rectangular matrix.
 * @param[in]     k       The size of the secular equation, `1<=k<=n`.
 * @param[out]    D       Array of dimension (`k`).
 *                        On exit the square roots of the roots of the secular equation,
 *                        in ascending order.
 * @param[out]    Q       Array of dimension (`ldq`, `k`).
 * @param[in]     ldq     The leading dimension of the array `Q`.  `ldq>=k`.
 * @param[in]     DSIGMA  Array of dimension (`k`).
 *                        The first `k` elements of this array contain the old roots
 *                        of the deflated updating problem.  These are the poles
 *                        of the secular equation.
 * @param[out]    U       Array of dimension (`ldu`, `n`).
 *                        The last `n - k` columns of this matrix contain the deflated
 *                        left singular vectors.
 * @param[in]     ldu     The leading dimension of the array `U`.  `ldu>=n`.
 * @param[in]     U2      Array of dimension (`ldu2`, `n`).
 *                        The first `k` columns of this matrix contain the non-deflated
 *                        left singular vectors for the split problem.
 * @param[in]     ldu2    The leading dimension of the array `U2`.  `ldu2>=n`.
 * @param[out]    VT      Array of dimension (`ldvt`, `m`).
 *                        The last `m - k` columns of `VT**T` contain the deflated
 *                        right singular vectors.
 * @param[in]     ldvt    The leading dimension of the array `VT`.  `ldvt>=m`.
 * @param[in,out] VT2     Array of dimension (`ldvt2`, `m`).
 *                        The first `k` columns of `VT2**T` contain the non-deflated
 *                        right singular vectors for the split problem.
 * @param[in]     ldvt2   The leading dimension of the array `VT2`.  `ldvt2>=m`.
 * @param[in]     IDXC    Array of dimension (`n`).
 *                        The permutation used to arrange the columns of `U` (and rows of
 *                        `VT`) into three groups:  the first group contains non-zero
 *                        entries only at and above (or before) `nl`; the second
 *                        contains non-zero entries only at and below (or after) `nl+1`;
 *                        and the third is dense. The first column of `U` and the row of
 *                        `VT` are treated separately, however.
 *                        The rows of the singular vectors found by SLASD4
 *                        must be likewise permuted before the matrix multiplies can
 *                        take place.
 * @param[in]     CTOT    Array of dimension (4).
 *                        A count of the total number of the various types of columns
 *                        in `U` (or rows in `VT`), as described in `IDXC`. The fourth column
 *                        type is any column which has been deflated.
 * @param[in,out] Z       Array of dimension (`k`).
 *                        The first `k` elements of this array contain the components
 *                        of the deflation-adjusted updating row vector.
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                        - `info>0`: if `info=1`, a singular value did not converge
 */
void slasd3(const INT nl, const INT nr, const INT sqre, const INT k,
            f32* restrict D, f32* restrict Q, const INT ldq,
            const f32* restrict DSIGMA,
            f32* restrict U, const INT ldu,
            const f32* restrict U2, const INT ldu2,
            f32* restrict VT, const INT ldvt,
            f32* restrict VT2, const INT ldvt2,
            const INT* restrict IDXC, const INT* restrict CTOT,
            f32* restrict Z, INT* info)
{
    INT ctemp, i, j, jc, ktemp, m, n;
    f32 rho, temp;

    *info = 0;

    if (nl < 1) {
        *info = -1;
    } else if (nr < 1) {
        *info = -2;
    } else if (sqre != 1 && sqre != 0) {
        *info = -3;
    }

    n = nl + nr + 1;
    m = n + sqre;

    if (k < 1 || k > n) {
        *info = -4;
    } else if (ldq < k) {
        *info = -7;
    } else if (ldu < n) {
        *info = -10;
    } else if (ldu2 < n) {
        *info = -12;
    } else if (ldvt < m) {
        *info = -14;
    } else if (ldvt2 < m) {
        *info = -16;
    }
    if (*info != 0) {
        xerbla("SLASD3", -(*info));
        return;
    }

    if (k == 1) {
        D[0] = fabsf(Z[0]);
        cblas_scopy(m, VT2, ldvt2, VT, ldvt);
        if (Z[0] > 0.0f) {
            cblas_scopy(n, U2, 1, U, 1);
        } else {
            for (i = 0; i < n; i++) {
                U[i] = -U2[i];
            }
        }
        return;
    }

    cblas_scopy(k, Z, 1, Q, 1);

    rho = cblas_snrm2(k, Z, 1);
    slascl("G", 0, 0, rho, 1.0f, k, 1, Z, k, info);
    rho = rho * rho;

    for (j = 0; j < k; j++) {
        slasd4(k, j, DSIGMA, Z, &U[j * ldu], rho, &D[j], &VT[j * ldvt], info);
        if (*info != 0) {
            return;
        }
    }

    for (i = 0; i < k; i++) {
        Z[i] = U[i + (k - 1) * ldu] * VT[i + (k - 1) * ldvt];
        for (j = 0; j < i; j++) {
            Z[i] = Z[i] * (U[i + j * ldu] * VT[i + j * ldvt] /
                   (DSIGMA[i] - DSIGMA[j]) /
                   (DSIGMA[i] + DSIGMA[j]));
        }
        for (j = i; j < k - 1; j++) {
            Z[i] = Z[i] * (U[i + j * ldu] * VT[i + j * ldvt] /
                   (DSIGMA[i] - DSIGMA[j + 1]) /
                   (DSIGMA[i] + DSIGMA[j + 1]));
        }
        Z[i] = copysignf(sqrtf(fabsf(Z[i])), Q[i]);
    }

    for (i = 0; i < k; i++) {
        VT[0 + i * ldvt] = Z[0] / U[0 + i * ldu] / VT[0 + i * ldvt];
        U[0 + i * ldu] = -1.0f;
        for (j = 1; j < k; j++) {
            VT[j + i * ldvt] = Z[j] / U[j + i * ldu] / VT[j + i * ldvt];
            U[j + i * ldu] = DSIGMA[j] * VT[j + i * ldvt];
        }
        temp = cblas_snrm2(k, &U[i * ldu], 1);
        Q[0 + i * ldq] = U[0 + i * ldu] / temp;
        for (j = 1; j < k; j++) {
            jc = IDXC[j];
            Q[j + i * ldq] = U[jc + i * ldu] / temp;
        }
    }

    if (k == 2) {
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    n, k, k, 1.0f, U2, ldu2, Q, ldq, 0.0f, U, ldu);
        goto L100;
    }
    if (CTOT[0] > 0) {
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    nl, k, CTOT[0], 1.0f, &U2[1 * ldu2], ldu2,
                    &Q[1], ldq, 0.0f, U, ldu);
        if (CTOT[2] > 0) {
            ktemp = 1 + CTOT[0] + CTOT[1];
            cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                        nl, k, CTOT[2], 1.0f, &U2[ktemp * ldu2], ldu2,
                        &Q[ktemp], ldq, 1.0f, U, ldu);
        }
    } else if (CTOT[2] > 0) {
        ktemp = 1 + CTOT[0] + CTOT[1];
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    nl, k, CTOT[2], 1.0f, &U2[ktemp * ldu2], ldu2,
                    &Q[ktemp], ldq, 0.0f, U, ldu);
    } else {
        slacpy("F", nl, k, U2, ldu2, U, ldu);
    }
    cblas_scopy(k, Q, ldq, &U[nl], ldu);
    ktemp = 1 + CTOT[0];
    ctemp = CTOT[1] + CTOT[2];
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                nr, k, ctemp, 1.0f, &U2[nl + 1 + ktemp * ldu2], ldu2,
                &Q[ktemp], ldq, 0.0f, &U[nl + 1], ldu);

L100:
    for (i = 0; i < k; i++) {
        temp = cblas_snrm2(k, &VT[i * ldvt], 1);
        Q[i + 0 * ldq] = VT[0 + i * ldvt] / temp;
        for (j = 1; j < k; j++) {
            jc = IDXC[j];
            Q[i + j * ldq] = VT[jc + i * ldvt] / temp;
        }
    }

    if (k == 2) {
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    k, m, k, 1.0f, Q, ldq, VT2, ldvt2, 0.0f, VT, ldvt);
        return;
    }
    ktemp = 1 + CTOT[0];
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                k, nl + 1, ktemp, 1.0f, Q, ldq, VT2, ldvt2, 0.0f, VT, ldvt);
    ktemp = 1 + CTOT[0] + CTOT[1];
    if (ktemp <= ldvt2) {
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    k, nl + 1, CTOT[2], 1.0f, &Q[ktemp * ldq], ldq,
                    &VT2[ktemp], ldvt2, 1.0f, VT, ldvt);
    }

    ktemp = CTOT[0];
    INT nrp1 = nr + sqre;
    if (ktemp > 0) {
        for (i = 0; i < k; i++) {
            Q[i + ktemp * ldq] = Q[i + 0 * ldq];
        }
        for (i = nl + 1; i < m; i++) {
            VT2[ktemp + i * ldvt2] = VT2[0 + i * ldvt2];
        }
    }
    ctemp = 1 + CTOT[1] + CTOT[2];
    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                k, nrp1, ctemp, 1.0f, &Q[ktemp * ldq], ldq,
                &VT2[ktemp + (nl + 1) * ldvt2], ldvt2, 0.0f, &VT[(nl + 1) * ldvt], ldvt);
}
