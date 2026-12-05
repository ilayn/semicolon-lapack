/**
 * @file slaed7.c
 * @brief SLAED7 computes the updated eigensystem of a diagonal matrix after
 *        modification by a rank-one symmetric matrix. Used when the original
 *        matrix is dense.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"


/**
 * SLAED7 computes the updated eigensystem of a diagonal
 * matrix after modification by a rank-one symmetric matrix. This
 * routine is used only for the eigenproblem which requires all
 * eigenvalues and optionally eigenvectors of a dense symmetric matrix
 * that has been reduced to tridiagonal form.  SLAED1 handles
 * the case in which all eigenvalues and eigenvectors of a symmetric
 * tridiagonal matrix are desired.
 * @rst
 * .. code-block:: text
 *
 *     T = Q(in) ( D(in) + RHO * Z*Z**T ) Q**T(in) = Q(out) * D(out) * Q**T(out)
 * @endrst
 * where Z = Q**Tu, u is a vector of length `n` with ones in the
 * elements `u[cutpnt-1]` and `u[cutpnt]` and zeros elsewhere.
 *
 * The eigenvectors of the original matrix are stored in Q, and the
 * eigenvalues are in D. The algorithm consists of three stages:
 *
 * The first stage consists of deflating the size of the problem
 * when there are multiple eigenvalues or if there is a zero in
 * the Z vector. For each such occurrence the dimension of the
 * secular equation problem is reduced by one. This stage is
 * performed by the routine SLAED8.
 *
 * The second stage consists of calculating the updated
 * eigenvalues. This is done by finding the roots of the secular
 * equation via the routine SLAED4 (as called by SLAED9).
 * This routine also calculates the eigenvectors of the current
 * problem.
 *
 * The final stage consists of computing the updated eigenvectors
 * directly using the updated eigenvalues. The eigenvectors for
 * the current problem are multiplied with the eigenvectors from
 * the overall problem.
 *
 * @param[in]     icompq
 *                        - `icompq=0`: Compute eigenvalues only.
 *                        - `icompq=1`: Compute eigenvectors of original dense
 *                          symmetric matrix also. On entry, `Q` contains the
 *                          orthogonal matrix used to reduce the original matrix
 *                          to tridiagonal form.
 * @param[in]     n       The dimension of the symmetric tridiagonal matrix.
 *                        `n>=0`.
 * @param[in]     qsiz    The dimension of the orthogonal matrix used to reduce
 *                        the full matrix to tridiagonal form. `qsiz>=n` if
 *                        `icompq=1`.
 * @param[in]     tlvls   The total number of merging levels in the overall
 *                        divide and conquer tree.
 * @param[in]     curlvl  The current level in the overall merge routine,
 *                        `0<=curlvl<=tlvls`.
 * @param[in]     curpbm  The current problem in the current level in the overall
 *                        merge routine (counting from upper left to lower right).
 * @param[in,out] D       Array of dimension (`n`).
 *                        On entry, the eigenvalues of the rank-1-perturbed matrix.
 *                        On exit, the eigenvalues of the repaired matrix.
 * @param[in,out] Q       Array of dimension (`ldq`, `n`).
 *                        On entry, the eigenvectors of the rank-1-perturbed matrix.
 *                        On exit, the eigenvectors of the repaired tridiagonal matrix.
 * @param[in]     ldq     The leading dimension of the array `Q`. `ldq>=max(1,n)`.
 * @param[in,out] indxq   Array of dimension (`n`).
 *                        The permutation which will reintegrate the subproblem just
 *                        solved back into sorted order, i.e., `D[indxq[0:n-1]]`
 *                        will be in ascending order.
 * @param[in]     rho     The subdiagonal element used to create the rank-1
 *                        modification.
 * @param[in]     cutpnt  The location of the last eigenvalue in the leading
 *                        sub-matrix is `cutpnt-1`. `min(1,n)<=cutpnt<=n`.
 * @param[in,out] qstore  Array of dimension (`n**2+1`).
 *                        Stores eigenvectors of submatrices encountered during
 *                        divide and conquer, packed together. `qptr` points to
 *                        beginning of the submatrices.
 * @param[in,out] qptr    Array of dimension (`n+2`).
 *                        List of indices pointing to beginning of submatrices
 *                        stored in `qstore`. The submatrices are numbered
 *                        starting at the bottom left of the divide and conquer
 *                        tree, from left to right and bottom to top.
 * @param[in,out] prmptr  Array of dimension (`n` lg `n`).
 *                        Contains a list of pointers which indicate where in
 *                        `perm` a level's permutation is stored.
 *                        `prmptr[i+1] - prmptr[i]` indicates the size of the
 *                        permutation and also the size of the full,
 *                        non-deflated problem.
 * @param[in,out] perm    Array of dimension (`n` lg `n`).
 *                        Contains the permutations (from deflation and sorting)
 *                        to be applied to each eigenblock.
 * @param[in,out] givptr  Array of dimension (`n` lg `n`).
 *                        Contains a list of pointers which indicate where in
 *                        `givcol` a level's Givens rotations are stored.
 *                        `givptr[i+1] - givptr[i]` indicates the number of
 *                        Givens rotations.
 * @param[in,out] givcol  Array of dimension (2, `n` lg `n`).
 *                        Each pair of numbers indicates a pair of columns to
 *                        take place in a Givens rotation.
 * @param[in,out] givnum  Array of dimension (2, `n` lg `n`).
 *                        Each pair of numbers indicates the C and S values to
 *                        be used in the corresponding Givens rotation.
 * @param[out]    work    Array of dimension (`3*n+2*qsiz*n`).
 * @param[out]    iwork   Array of dimension (`4*n`).
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                        - `info>0`: if `info=1`, an eigenvalue did not converge
 */
void slaed7(const INT icompq, const INT n, const INT qsiz,
            const INT tlvls, const INT curlvl, const INT curpbm,
            f32* D, f32* Q, const INT ldq, INT* indxq,
            const f32 rho, const INT cutpnt, f32* qstore,
            INT* qptr, INT* prmptr, INT* perm, INT* givptr,
            INT* givcol, f32* givnum, f32* work, INT* iwork,
            INT* info)
{
    INT coltyp, curr, i, idlmda, indx, indxc, indxp,
        iq2, is, iw, iz, k, ldq2, n1, n2, ptr;
    f32 rho_local;

    /* Test the input parameters. */
    *info = 0;

    if (icompq < 0 || icompq > 1) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (icompq == 1 && qsiz < n) {
        *info = -3;
    } else if (ldq < (1 > n ? 1 : n)) {
        *info = -9;
    } else if ((1 < n ? 1 : n) > cutpnt || n < cutpnt) {
        *info = -12;
    }
    if (*info != 0) {
        xerbla("SLAED7", -(*info));
        return;
    }

    /* Quick return if possible */
    if (n == 0)
        return;

    /*
     * The following values are for bookkeeping purposes only. They are
     * integer pointers which indicate the portion of the workspace
     * used by a particular array in SLAED8 and SLAED9.
     */
    if (icompq == 1) {
        ldq2 = qsiz;
    } else {
        ldq2 = n;
    }

    iz = 0;
    idlmda = iz + n;
    iw = idlmda + n;
    iq2 = iw + n;
    is = iq2 + n * ldq2;

    indx = 0;
    indxc = indx + n;
    coltyp = indxc + n;
    indxp = coltyp + n;

    /*
     * Form the z-vector which consists of the last row of Q_1 and the
     * first row of Q_2.
     */

    ptr = 1 << tlvls;
    for (i = 0; i < curlvl - 1; i++) {
        ptr = ptr + (1 << (tlvls - 1 - i));
    }
    curr = ptr + curpbm;

    slaeda(n, tlvls, curlvl, curpbm, prmptr, perm, givptr,
           givcol, givnum, qstore, qptr, &work[iz],
           &work[iz + n], info);

    /*
     * When solving the final problem, we no longer need the stored data,
     * so we will overwrite the data from this level onto the previously
     * used storage space.
     */
    if (curlvl == tlvls) {
        qptr[curr] = 0;
        prmptr[curr] = 0;
        givptr[curr] = 0;
    }

    /*
     * Sort and Deflate eigenvalues.
     */
    rho_local = rho;
    slaed8(icompq, &k, n, qsiz, D, Q, ldq, indxq, &rho_local,
           cutpnt, &work[iz], &work[idlmda], &work[iq2], ldq2,
           &work[iw], &perm[prmptr[curr]], &givptr[curr + 1],
           &givcol[2 * givptr[curr]],
           &givnum[2 * givptr[curr]], &iwork[indxp],
           &iwork[indx], info);
    prmptr[curr + 1] = prmptr[curr] + n;
    givptr[curr + 1] = givptr[curr + 1] + givptr[curr];

    /*
     * Solve Secular Equation.
     */
    if (k != 0) {
        slaed9(k, 0, k, n, D, &work[is], k, rho_local,
               &work[idlmda], &work[iw],
               &qstore[qptr[curr]], k, info);
        if (*info != 0)
            return;

        if (icompq == 1) {
            cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                        qsiz, k, k, 1.0f, &work[iq2], ldq2,
                        &qstore[qptr[curr]], k, 0.0f, Q, ldq);
        }
        qptr[curr + 1] = qptr[curr] + k * k;

        /* Prepare the INDXQ sorting permutation. */
        n1 = k;
        n2 = n - k;
        slamrg(n1, n2, D, 1, -1, indxq);
    } else {
        qptr[curr + 1] = qptr[curr];
        for (i = 0; i < n; i++) {
            indxq[i] = i;
        }
    }

    return;
}
