/**
 * @file dlasd6.c
 * @brief DLASD6 computes the SVD of an updated upper bidiagonal matrix
 *        obtained by merging two smaller ones by appending a row. Used by
 *        DBDSDC.
 */

#include "semicolon_lapack_double.h"
#include <math.h>
#include "semicolon_cblas.h"

/**
 * DLASD6 computes the SVD of an updated upper bidiagonal matrix B
 * obtained by merging two smaller ones by appending a row. This
 * routine is used only for the problem which requires all singular
 * values and optionally singular vector matrices in factored form.
 * B is an `n`-by-`m` matrix with `n = nl + nr + 1` and `m = n + sqre`.
 * A related subroutine, DLASD1, handles the case in which all singular
 * values and singular vectors of the bidiagonal matrix are desired.
 *
 * DLASD6 computes the SVD as follows:
 * @rst
 * .. code-block:: text
 *
 *                   ( D1(in)    0    0       0 )
 *       B = U(in) * (   Z1**T   a   Z2**T    b ) * VT(in)
 *                   (   0       0   D2(in)   0 )
 *
 *         = U(out) * ( D(out) 0) * VT(out)
 * @endrst
 * where Z**T = (Z1**T a Z2**T b) = u**T VT**T, and u is a vector of dimension
 * `m` with `alpha` and `beta` in `u[nl]` and `u[nl+1]` and zeros elsewhere;
 * and the entry b is empty if `sqre=0`.
 *
 * The singular values of B can be computed using D1, D2, the first
 * components of all the right singular vectors of the lower block, and
 * the last components of all the right singular vectors of the upper
 * block. These components are stored and updated in `VF` and `VL`,
 * respectively, in DLASD6. Hence U and VT are not explicitly
 * referenced.
 *
 * The singular values are stored in `D`. The algorithm consists of two
 * stages:
 *
 * The first stage consists of deflating the size of the problem
 * when there are multiple singular values or if there is a zero
 * in the Z vector. For each such occurrence the dimension of the
 * secular equation problem is reduced by one. This stage is
 * performed by the routine DLASD7.
 *
 * The second stage consists of calculating the updated
 * singular values. This is done by finding the roots of the
 * secular equation via the routine DLASD4 (as called by DLASD8).
 * This routine also updates `VF` and `VL` and computes the distances
 * between the updated singular values and the old singular
 * values.
 *
 * DLASD6 is called from DLASDA.
 *
 * @param[in]     icompq  Specifies whether singular vectors are to be computed in
 *                        factored form:
 *                        - `icompq=0`: Compute singular values only.
 *                        - `icompq=1`: Compute singular vectors in factored form as well.
 * @param[in]     nl      The row dimension of the upper block.  `nl>=1`.
 * @param[in]     nr      The row dimension of the lower block.  `nr>=1`.
 * @param[in]     sqre    The bidiagonal matrix has row dimension `n = nl + nr + 1`,
 *                        and column dimension `m = n + sqre`.
 *                        - `sqre=0`: the lower block is an `nr`-by-`nr` square matrix.
 *                        - `sqre=1`: the lower block is an `nr`-by-(`nr+1`) rectangular matrix.
 * @param[in,out] D       Array of dimension (`nl+nr+1`).
 *                        On entry `D[0:nl-1]` contains the singular values of the
 *                        upper block, and `D[nl+1:n-1]` contains the singular values
 *                        of the lower block. On exit `D[0:n-1]` contains the singular
 *                        values of the modified matrix.
 * @param[in,out] VF      Array of dimension (`m`).
 *                        On entry, `VF[0:nl]` contains the first components of all
 *                        right singular vectors of the upper block; and `VF[nl+1:m-1]`
 *                        contains the first components of all right singular vectors
 *                        of the lower block. On exit, `VF` contains the first components
 *                        of all right singular vectors of the bidiagonal matrix.
 * @param[in,out] VL      Array of dimension (`m`).
 *                        On entry, `VL[0:nl]` contains the  last components of all
 *                        right singular vectors of the upper block; and `VL[nl+1:m-1]`
 *                        contains the last components of all right singular vectors of
 *                        the lower block. On exit, `VL` contains the last components of
 *                        all right singular vectors of the bidiagonal matrix.
 * @param[in,out] alpha   Contains the diagonal element associated with the added row.
 * @param[in,out] beta    Contains the off-diagonal element associated with the added
 *                        row.
 * @param[in,out] IDXQ    Array of dimension (`n`).
 *                        This contains the permutation which will reintegrate the
 *                        subproblem just solved back into sorted order, i.e.
 *                        `D[IDXQ[i]]`, `i = 0, ..., n-1`, will be in ascending order.
 * @param[out]    PERM    Array of dimension (`n`).
 *                        The permutations (from deflation and sorting) to be applied
 *                        to each block. Not referenced if `icompq=0`.
 * @param[out]    givptr  The number of Givens rotations which took place in this
 *                        subproblem. Not referenced if `icompq=0`.
 * @param[out]    GIVCOL  Array of dimension (`ldgcol`, 2).
 *                        Each pair of numbers indicates a pair of columns to take place
 *                        in a Givens rotation. Not referenced if `icompq=0`.
 * @param[in]     ldgcol  leading dimension of `GIVCOL`, must be at least `n`.
 * @param[out]    GIVNUM  Array of dimension (`ldgnum`, 2).
 *                        Each number indicates the C or S value to be used in the
 *                        corresponding Givens rotation. Not referenced if `icompq=0`.
 * @param[in]     ldgnum  The leading dimension of `GIVNUM` and `POLES`, must be at least `n`.
 * @param[out]    POLES   Array of dimension (`ldgnum`, 2).
 *                        On exit, `POLES[:, 0]` is an array containing the new singular
 *                        values obtained from solving the secular equation, and
 *                        `POLES[:, 1]` is an array containing the poles in the secular
 *                        equation. Not referenced if `icompq=0`.
 * @param[out]    DIFL    Array of dimension (`n`).
 *                        On exit, `DIFL[i]` is the distance between `i`-th updated
 *                        (undeflated) singular value and the `i`-th (undeflated) old
 *                        singular value.
 * @param[out]    DIFR    Array of dimension (`ldgnum`, 2) if `icompq=1` and
 *                        dimension (`k`) if `icompq=0`.
 *                        On exit, `DIFR[i, 0] = D[i] - DSIGMA[i+1]`, `DIFR[k-1, 0]` is not
 *                        defined and will not be referenced.
 *                        If `icompq=1`, `DIFR[0:k-1, 1]` is an array containing the
 *                        normalizing factors for the right singular vector matrix.
 *                        See DLASD8 for details on `DIFL` and `DIFR`.
 * @param[out]    Z       Array of dimension (`m`).
 *                        The first elements of this array contain the components
 *                        of the deflation-adjusted updating row vector.
 * @param[out]    k       Contains the dimension of the non-deflated matrix,
 *                        This is the order of the related secular equation. `1<=k<=n`.
 * @param[out]    c       `c` contains garbage if `sqre=0` and the C-value of a Givens
 *                        rotation related to the right null space if `sqre=1`.
 * @param[out]    s       `s` contains garbage if `sqre=0` and the S-value of a Givens
 *                        rotation related to the right null space if `sqre=1`.
 * @param[out]    work    Workspace array of dimension (`4*m`).
 * @param[out]    IWORK   Workspace array of dimension (`3*n`).
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                        - `info>0`: if `info=1`, a singular value did not converge
 */
void dlasd6(const INT icompq, const INT nl, const INT nr, const INT sqre,
            f64* restrict D, f64* restrict VF,
            f64* restrict VL, f64* alpha, f64* beta,
            INT* restrict IDXQ, INT* restrict PERM,
            INT* givptr, INT* restrict GIVCOL, const INT ldgcol,
            f64* restrict GIVNUM, const INT ldgnum,
            f64* restrict POLES, f64* restrict DIFL,
            f64* restrict DIFR, f64* restrict Z,
            INT* k, f64* c, f64* s,
            f64* restrict work, INT* restrict IWORK, INT* info)
{
    INT i, idx, idxc, idxp, isigma, ivfw, ivlw, iw, m, n, n1, n2;
    f64 orgnrm;

    *info = 0;
    n = nl + nr + 1;
    m = n + sqre;

    if (icompq < 0 || icompq > 1) {
        *info = -1;
    } else if (nl < 1) {
        *info = -2;
    } else if (nr < 1) {
        *info = -3;
    } else if (sqre < 0 || sqre > 1) {
        *info = -4;
    } else if (ldgcol < n) {
        *info = -14;
    } else if (ldgnum < n) {
        *info = -16;
    }
    if (*info != 0) {
        xerbla("DLASD6", -(*info));
        return;
    }

    isigma = 0;
    iw = isigma + n;
    ivfw = iw + m;
    ivlw = ivfw + m;

    idx = 0;
    idxc = idx + n;
    idxp = idxc + n;

    orgnrm = fabs(*alpha) > fabs(*beta) ? fabs(*alpha) : fabs(*beta);
    D[nl] = 0.0;
    for (i = 0; i < n; i++) {
        if (fabs(D[i]) > orgnrm) {
            orgnrm = fabs(D[i]);
        }
    }
    dlascl("G", 0, 0, orgnrm, 1.0, n, 1, D, n, info);
    *alpha = *alpha / orgnrm;
    *beta = *beta / orgnrm;

    dlasd7(icompq, nl, nr, sqre, k, D, Z, &work[iw], VF,
           &work[ivfw], VL, &work[ivlw], *alpha, *beta,
           &work[isigma], &IWORK[idx], &IWORK[idxp], IDXQ,
           PERM, givptr, GIVCOL, ldgcol, GIVNUM, ldgnum, c, s, info);

    dlasd8(icompq, *k, D, Z, VF, VL, DIFL, DIFR, ldgnum,
           &work[isigma], &work[iw], info);

    if (*info != 0) {
        return;
    }

    if (icompq == 1) {
        cblas_dcopy(*k, D, 1, &POLES[0 + 0 * ldgnum], 1);
        cblas_dcopy(*k, &work[isigma], 1, &POLES[0 + 1 * ldgnum], 1);
    }

    dlascl("G", 0, 0, 1.0, orgnrm, n, 1, D, n, info);

    n1 = *k;
    n2 = n - *k;
    dlamrg(n1, n2, D, 1, -1, IDXQ);
}
