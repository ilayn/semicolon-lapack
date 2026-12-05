/**
 * @file slalsa.c
 * @brief SLALSA computes the SVD of the coefficient matrix in compact form.
 *        Used by sgelsd.
 */

#include "semicolon_lapack_single.h"
#include "semicolon_cblas.h"

/**
 * SLALSA is an intermediate step in solving the least squares problem
 * by computing the SVD of the coefficient matrix in compact form (The
 * singular vectors are computed as products of simple orthogonal
 * matrices.).
 *
 * If `icompq=0`, SLALSA applies the inverse of the left singular vector
 * matrix of an upper bidiagonal matrix to the right hand side; and if
 * `icompq=1`, SLALSA applies the right singular vector matrix to the
 * right hand side. The singular vector matrices were generated in
 * compact form by SLALSA.
 *
 * @param[in]     icompq  Specifies whether the left or the right singular vector
 *                        matrix is involved.
 *                        - `icompq=0`: Left singular vector matrix
 *                        - `icompq=1`: Right singular vector matrix
 * @param[in]     smlsiz  The maximum size of the subproblems at the bottom of the
 *                        computation tree.
 * @param[in]     n       The row and column dimensions of the upper bidiagonal matrix.
 * @param[in]     nrhs    The number of columns of `B` and `BX`. `nrhs` must be at least 1.
 * @param[in,out] B       Array of dimension (`ldb`, `nrhs`).
 *                        On input, `B` contains the right hand sides of the least
 *                        squares problem in rows 0 through `n-1`.
 *                        On output, `B` contains the solution X in rows 0 through `n-1`.
 * @param[in]     ldb     The leading dimension of `B` in the calling subprogram.
 *                        `ldb` must be at least `max(1,n)`.
 * @param[out]    BX      Array of dimension (`ldbx`, `nrhs`).
 *                        On exit, the result of applying the left or right singular
 *                        vector matrix to `B`.
 * @param[in]     ldbx    The leading dimension of `BX`.
 * @param[in]     U       Array of dimension (`ldu`, `smlsiz`).
 *                        On entry, `U` contains the left singular vector matrices of all
 *                        subproblems at the bottom level.
 * @param[in]     ldu     The leading dimension of arrays `U`, `VT`, `difl`, `difr`,
 *                        `poles`, `givnum`, and `Z`. `ldu>=n`.
 * @param[in]     VT      Array of dimension (`ldu`, `smlsiz+1`).
 *                        On entry, `VT**T` contains the right singular vector matrices of
 *                        all subproblems at the bottom level.
 * @param[in]     K       Array of dimension (`n`).
 * @param[in]     difl    Array of dimension (`ldu`, `nlvl`),
 *                        where `nlvl = int(log_2(n/(smlsiz+1))) + 1`.
 * @param[in]     difr    Array of dimension (`ldu`, `2*nlvl`).
 *                        On entry, `difl[:, i]` and `difr[:, 2*i]` record
 *                        distances between singular values on the i-th level and
 *                        singular values on the (i-1)-th level, and `difr[:, 2*i+1]`
 *                        record the normalizing factors of the right singular vectors
 *                        matrices of subproblems on i-th level.
 * @param[in]     Z       Array of dimension (`ldu`, `nlvl`).
 *                        On entry, `Z[0, i]` contains the components of the
 *                        deflation-adjusted updating row vector for subproblems on the
 *                        i-th level.
 * @param[in]     poles   Array of dimension (`ldu`, `2*nlvl`).
 *                        On entry, `poles[:, 2*i:2*i+1]` contains the new and old
 *                        singular values involved in the secular equations on the i-th
 *                        level.
 * @param[in]     givptr  Array of dimension (`n`).
 *                        On entry, `givptr[i]` records the number of Givens
 *                        rotations performed on the i-th problem on the computation
 *                        tree.
 * @param[in]     givcol  Array of dimension (`ldgcol`, `2*nlvl`).
 *                        On entry, for each i, `givcol[:, 2*i:2*i+1]` records the
 *                        locations of Givens rotations performed on the i-th level on
 *                        the computation tree.
 * @param[in]     ldgcol  The leading dimension of arrays `givcol` and `perm`. `ldgcol>=n`.
 * @param[in]     perm    Array of dimension (`ldgcol`, `nlvl`).
 *                        On entry, `perm[:, i]` records permutations done on the i-th
 *                        level of the computation tree.
 * @param[in]     givnum  Array of dimension (`ldu`, `2*nlvl`).
 *                        On entry, `givnum[:, 2*i:2*i+1]` records the C- and S-
 *                        values of Givens rotations performed on the i-th level on the
 *                        computation tree.
 * @param[in]     C       Array of dimension (`n`).
 *                        On entry, if the i-th subproblem is not square,
 *                        `C[i]` contains the C-value of a Givens rotation related to
 *                        the right null space of the i-th subproblem.
 * @param[in]     S       Array of dimension (`n`).
 *                        On entry, if the i-th subproblem is not square,
 *                        `S[i]` contains the S-value of a Givens rotation related to
 *                        the right null space of the i-th subproblem.
 * @param[out]    work    Workspace array of dimension (`n`).
 * @param[out]    iwork   Workspace array of dimension (`3*n`).
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 */
void slalsa(const INT icompq, const INT smlsiz, const INT n, const INT nrhs,
            f32* restrict B, const INT ldb,
            f32* restrict BX, const INT ldbx,
            const f32* restrict U, const INT ldu,
            const f32* restrict VT, const INT* restrict K,
            const f32* restrict difl, const f32* restrict difr,
            const f32* restrict Z, const f32* restrict poles,
            const INT* restrict givptr, const INT* restrict givcol,
            const INT ldgcol, const INT* restrict perm,
            const f32* restrict givnum,
            const f32* restrict C, const f32* restrict S,
            f32* restrict work, INT* restrict iwork, INT* info)
{
    INT i, ic, inode, j, lf, ll, lvl, lvl2;
    INT nd, ndb1, ndiml, ndimr, nl, nlf, nlp1, nlvl;
    INT nr, nrf, nrp1, sqre;

    *info = 0;

    if (icompq < 0 || icompq > 1) {
        *info = -1;
    } else if (smlsiz < 3) {
        *info = -2;
    } else if (n < smlsiz) {
        *info = -3;
    } else if (nrhs < 1) {
        *info = -4;
    } else if (ldb < n) {
        *info = -6;
    } else if (ldbx < n) {
        *info = -8;
    } else if (ldu < n) {
        *info = -10;
    } else if (ldgcol < n) {
        *info = -19;
    }
    if (*info != 0) {
        xerbla("SLALSA", -(*info));
        return;
    }

    inode = 0;
    ndiml = n;
    ndimr = ndiml + n;

    slasdt(n, &nlvl, &nd, &iwork[inode], &iwork[ndiml], &iwork[ndimr], smlsiz);

    if (icompq == 1) {
        goto L50;
    }

    ndb1 = (nd - 1) / 2;
    for (i = ndb1; i < nd; i++) {
        ic = iwork[inode + i];
        nl = iwork[ndiml + i];
        nr = iwork[ndimr + i];
        nlf = ic - nl;
        nrf = ic + 1;

        cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                    nl, nrhs, nl, 1.0f, &U[nlf], ldu, &B[nlf], ldb,
                    0.0f, &BX[nlf], ldbx);
        cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                    nr, nrhs, nr, 1.0f, &U[nrf], ldu, &B[nrf], ldb,
                    0.0f, &BX[nrf], ldbx);
    }

    for (i = 0; i < nd; i++) {
        ic = iwork[inode + i];
        cblas_scopy(nrhs, &B[ic], ldb, &BX[ic], ldbx);
    }

    j = (1 << nlvl) - 1;
    sqre = 0;

    for (lvl = nlvl - 1; lvl >= 0; lvl--) {
        lvl2 = 2 * lvl;

        if (lvl == 0) {
            lf = 0;
            ll = 0;
        } else {
            lf = (1 << lvl) - 1;
            ll = 2 * lf;
        }
        for (i = lf; i <= ll; i++) {
            ic = iwork[inode + i];
            nl = iwork[ndiml + i];
            nr = iwork[ndimr + i];
            nlf = ic - nl;
            j = j - 1;
            slals0(icompq, nl, nr, sqre, nrhs,
                   &BX[nlf], ldbx, &B[nlf], ldb,
                   &perm[nlf + lvl * ldgcol],
                   givptr[j],
                   &givcol[nlf + lvl2 * ldgcol], ldgcol,
                   &givnum[nlf + lvl2 * ldu], ldu,
                   &poles[nlf + lvl2 * ldu],
                   &difl[nlf + lvl * ldu],
                   &difr[nlf + lvl2 * ldu],
                   &Z[nlf + lvl * ldu],
                   K[j], C[j], S[j], work, info);
        }
    }
    goto L90;

L50:
    j = -1;
    for (lvl = 0; lvl < nlvl; lvl++) {
        lvl2 = 2 * lvl;

        if (lvl == 0) {
            lf = 0;
            ll = 0;
        } else {
            lf = (1 << lvl) - 1;
            ll = 2 * lf;
        }
        for (i = ll; i >= lf; i--) {
            ic = iwork[inode + i];
            nl = iwork[ndiml + i];
            nr = iwork[ndimr + i];
            nlf = ic - nl;
            if (i == ll) {
                sqre = 0;
            } else {
                sqre = 1;
            }
            j = j + 1;
            slals0(icompq, nl, nr, sqre, nrhs,
                   &B[nlf], ldb, &BX[nlf], ldbx,
                   &perm[nlf + lvl * ldgcol],
                   givptr[j],
                   &givcol[nlf + lvl2 * ldgcol], ldgcol,
                   &givnum[nlf + lvl2 * ldu], ldu,
                   &poles[nlf + lvl2 * ldu],
                   &difl[nlf + lvl * ldu],
                   &difr[nlf + lvl2 * ldu],
                   &Z[nlf + lvl * ldu],
                   K[j], C[j], S[j], work, info);
        }
    }

    ndb1 = (nd - 1) / 2;
    for (i = ndb1; i < nd; i++) {
        ic = iwork[inode + i];
        nl = iwork[ndiml + i];
        nr = iwork[ndimr + i];
        nlp1 = nl + 1;
        if (i == nd - 1) {
            nrp1 = nr;
        } else {
            nrp1 = nr + 1;
        }
        nlf = ic - nl;
        nrf = ic + 1;

        cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                    nlp1, nrhs, nlp1, 1.0f, &VT[nlf], ldu, &B[nlf], ldb,
                    0.0f, &BX[nlf], ldbx);
        cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                    nrp1, nrhs, nrp1, 1.0f, &VT[nrf], ldu, &B[nrf], ldb,
                    0.0f, &BX[nrf], ldbx);
    }

L90:
    return;
}
