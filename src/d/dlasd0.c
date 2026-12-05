/**
 * @file dlasd0.c
 * @brief DLASD0 computes the singular values of a real upper bidiagonal
 *        n-by-m matrix B with diagonal d and off-diagonal e. Used by DBDSDC.
 */

#include "semicolon_lapack_double.h"
#include <stddef.h>

/**
 * Using a divide and conquer approach, DLASD0 computes the singular
 * value decomposition (SVD) of a real upper bidiagonal `n`-by-`m`
 * matrix B with diagonal `D` and offdiagonal `E`, where `m = n + sqre`.
 * The algorithm computes orthogonal matrices U and VT such that
 * B = U * S * VT. The singular values S are overwritten on `D`.
 *
 * A related subroutine, DLASDA, computes only the singular values,
 * and optionally, the singular vectors in compact form.
 *
 * @param[in]     n       On entry, the row dimension of the upper bidiagonal matrix.
 *                        This is also the dimension of the main diagonal array `D`.
 * @param[in]     sqre    Specifies the column dimension of the bidiagonal matrix.
 *                        - `sqre=0`: The bidiagonal matrix has column dimension `m = n`;
 *                        - `sqre=1`: The bidiagonal matrix has column dimension `m = n+1`;
 * @param[in,out] D       Array of dimension (`n`).
 *                        On entry `D` contains the main diagonal of the bidiagonal
 *                        matrix.
 *                        On exit `D`, if `info=0`, contains its singular values.
 * @param[in,out] E       Array of dimension (`m-1`).
 *                        Contains the subdiagonal entries of the bidiagonal matrix.
 *                        On exit, `E` has been destroyed.
 * @param[in,out] U       Array of dimension (`ldu`, `n`).
 *                        On exit, `U` contains the left singular vectors,
 *                        if `U` passed in as (`n`, `n`) Identity.
 * @param[in]     ldu     On entry, leading dimension of `U`.
 * @param[in,out] VT      Array of dimension (`ldvt`, `m`).
 *                        On exit, `VT**T` contains the right singular vectors,
 *                        if `VT` passed in as (`m`, `m`) Identity.
 * @param[in]     ldvt    On entry, leading dimension of `VT`.
 * @param[in]     smlsiz  On entry, maximum size of the subproblems at the
 *                        bottom of the computation tree.
 * @param[out]    IWORK   Workspace array of dimension (`8*n`).
 * @param[out]    work    Workspace array of dimension (`3*m**2+2*m`).
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                        - `info>0`: if `info=1`, a singular value did not converge
 */
void dlasd0(const INT n, const INT sqre, f64* restrict D,
            f64* restrict E, f64* restrict U, const INT ldu,
            f64* restrict VT, const INT ldvt, const INT smlsiz,
            INT* restrict IWORK, f64* restrict work, INT* info)
{
    INT i, ic, idxq, idxqc, inode, itemp, iwk;
    INT j, lf, ll, lvl, m, ncc, nd, ndb1, ndiml, ndimr;
    INT nl, nlf, nlp1, nlvl, nr, nrf, nrp1, sqrei;
    f64 alpha, beta;

    *info = 0;

    if (n < 0) {
        *info = -1;
    } else if (sqre < 0 || sqre > 1) {
        *info = -2;
    }

    m = n + sqre;

    if (ldu < n) {
        *info = -6;
    } else if (ldvt < m) {
        *info = -8;
    } else if (smlsiz < 3) {
        *info = -9;
    }
    if (*info != 0) {
        xerbla("DLASD0", -(*info));
        return;
    }

    if (n <= smlsiz) {
        dlasdq("U", sqre, n, m, n, 0, D, E, VT, ldvt, U, ldu, NULL, 1, work, info);
        return;
    }

    inode = 0;
    ndiml = inode + n;
    ndimr = ndiml + n;
    idxq = ndimr + n;
    iwk = idxq + n;

    dlasdt(n, &nlvl, &nd, &IWORK[inode], &IWORK[ndiml], &IWORK[ndimr], smlsiz);

    ndb1 = (nd - 1) / 2;
    ncc = 0;

    for (i = ndb1; i < nd; i++) {
        ic = IWORK[inode + i];
        nl = IWORK[ndiml + i];
        nlp1 = nl + 1;
        nr = IWORK[ndimr + i];
        nlf = ic - nl;
        nrf = ic + 1;
        sqrei = 1;

        dlasdq("U", sqrei, nl, nlp1, nl, ncc,
               &D[nlf], &E[nlf],
               &VT[nlf + nlf * ldvt], ldvt,
               &U[nlf + nlf * ldu], ldu,
               NULL, 1,
               work, info);
        if (*info != 0) {
            return;
        }

        itemp = idxq + nlf;
        for (j = 0; j < nl; j++) {
            IWORK[itemp + j] = j;
        }

        if (i == nd - 1) {
            sqrei = sqre;
        } else {
            sqrei = 1;
        }
        nrp1 = nr + sqrei;

        dlasdq("U", sqrei, nr, nrp1, nr, ncc,
               &D[nrf], &E[nrf],
               &VT[nrf + nrf * ldvt], ldvt,
               &U[nrf + nrf * ldu], ldu,
               NULL, 1,
               work, info);
        if (*info != 0) {
            return;
        }

        itemp = idxq + nrf;
        for (j = 0; j < nr; j++) {
            IWORK[itemp + j] = j;
        }
    }

    for (lvl = nlvl - 1; lvl >= 0; lvl--) {
        if (lvl == 0) {
            lf = 0;
            ll = 0;
        } else {
            lf = (1 << lvl) - 1;
            ll = 2 * lf;
        }

        for (i = lf; i <= ll; i++) {
            ic = IWORK[inode + i];
            nl = IWORK[ndiml + i];
            nr = IWORK[ndimr + i];
            nlf = ic - nl;
            if (sqre == 0 && i == ll) {
                sqrei = sqre;
            } else {
                sqrei = 1;
            }
            idxqc = idxq + nlf;
            alpha = D[ic];
            beta = E[ic];

            dlasd1(nl, nr, sqrei, &D[nlf], &alpha, &beta,
                   &U[nlf + nlf * ldu], ldu,
                   &VT[nlf + nlf * ldvt], ldvt,
                   &IWORK[idxqc], &IWORK[iwk], work, info);

            if (*info != 0) {
                return;
            }
        }
    }
}
