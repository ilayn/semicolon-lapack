/**
 * @file claed0.c
 * @brief CLAED0 used by CSTEDC. Computes all eigenvalues and corresponding
 *        eigenvectors of an unreduced symmetric tridiagonal matrix using the
 *        divide and conquer method.
 */

#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * Using the divide and conquer method, CLAED0 computes all eigenvalues
 * of a symmetric tridiagonal matrix which is one diagonal block of
 * those from reducing a dense or band Hermitian matrix and
 * corresponding eigenvectors of the dense or band matrix.
 *
 * @param[in]     qsiz   The dimension of the unitary matrix used to reduce
 *                       the full matrix to tridiagonal form. `qsiz>=n`.
 * @param[in]     n      The dimension of the symmetric tridiagonal matrix.
 *                       `n>=0`.
 * @param[in,out] D      Array of dimension (`n`).
 *                       On entry, the diagonal elements of the tridiagonal
 *                       matrix. On exit, the eigenvalues in ascending order.
 * @param[in,out] E      Array of dimension (`n-1`).
 *                       On entry, the off-diagonal elements of the
 *                       tridiagonal matrix. On exit, `E` has been destroyed.
 * @param[in,out] Q      Array of dimension (`ldq`, `n`).
 *                       On entry, `Q` must contain a `qsiz` x `n` matrix whose
 *                       columns are unitarily orthonormal. It is a part of
 *                       the unitary matrix that reduces the full dense
 *                       Hermitian matrix to a (reducible) symmetric
 *                       tridiagonal matrix.
 * @param[in]     ldq    The leading dimension of the array `Q`.
 *                       `ldq>=max(1,qsiz)`.
 * @param[out]    qstore Array of dimension (`ldqs`, `n`).
 *                       Workspace: holds the products of the leaf eigenvector
 *                       matrices and the `qsiz*n` workspace of CLAED7.
 * @param[in]     ldqs   The leading dimension of the array `qstore`.
 *                       `ldqs>=max(1,qsiz)`.
 * @param[out]    rwork  Array of dimension
 *                       (`1 + 3*n + 2*n*lg(n) + 3*n**2`)
 *                       (`lg(n)` = smallest integer k such that `2^k >= n`).
 * @param[out]    iwork  Workspace array.
 *                       The dimension of `iwork` must be at least
 *                       `6 + 6*n + 5*n*lg(n)`
 *                       (`lg(n)` = smallest integer k such that `2^k >= n`).
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info>0`: The algorithm failed to compute an eigenvalue
 *                         while working on the submatrix lying in rows and
 *                         columns `info/(n+1)` through `mod(info,n+1)`.
 */
void claed0(const INT qsiz, const INT n,
            f32* D, f32* E, c64* Q, const INT ldq,
            c64* qstore, const INT ldqs,
            f32* rwork, INT* iwork, INT* info)
{
    const f32 TWO = 2.0f;

    /* SMLSIZ = ILAENV(9, 'CLAED0', ...) = 25 */
    const INT SMLSIZ = LAPACK_SMLSIZ;

    INT curlvl, curprb, curr, i, igivcl, igivnm,
        igivpt, indxq, iperm, iprmpt, iq, iqptr, iwrem,
        j, k, lgn, ll, matsiz, msd2, smm1, spm1,
        spm2, submat, subpbs, tlvls;
    f32 temp;

    /* Test the input parameters. */
    *info = 0;

    if (qsiz < (n > 0 ? n : 0)) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (ldq < (1 > n ? 1 : n)) {
        *info = -6;
    } else if (ldqs < (1 > n ? 1 : n)) {
        *info = -8;
    }
    if (*info != 0) {
        xerbla("CLAED0", -(*info));
        return;
    }

    /* Quick return if possible */
    if (n == 0) {
        return;
    }

    /*
     * Determine the size and placement of the submatrices, and save in
     * the leading elements of IWORK.
     */
    iwork[0] = n;
    subpbs = 1;
    tlvls = 0;
    while (iwork[subpbs - 1] > SMLSIZ) {
        for (j = subpbs - 1; j >= 0; j--) {
            iwork[2 * j + 1] = (iwork[j] + 1) / 2;
            iwork[2 * j] = iwork[j] / 2;
        }
        tlvls = tlvls + 1;
        subpbs = 2 * subpbs;
    }
    for (j = 1; j < subpbs; j++) {
        iwork[j] = iwork[j] + iwork[j - 1];
    }

    /*
     * Divide the matrix into SUBPBS submatrices of size at most SMLSIZ+1
     * using rank-1 modifications (cuts).
     */
    spm1 = subpbs - 1;
    for (i = 0; i < spm1; i++) {
        submat = iwork[i];
        smm1 = submat - 1;
        D[smm1] = D[smm1] - fabsf(E[smm1]);
        D[submat] = D[submat] - fabsf(E[smm1]);
    }

    indxq = 4 * n + 3;

    /*
     * Set up workspaces for eigenvalues only/accumulate new vectors
     * routine
     */
    temp = logf((f32)n) / logf(TWO);
    lgn = (INT)temp;
    if ((1 << lgn) < n) {
        lgn = lgn + 1;
    }
    if ((1 << lgn) < n) {
        lgn = lgn + 1;
    }
    iprmpt = indxq + n + 1;
    iperm = iprmpt + n * lgn;
    iqptr = iperm + n * lgn;
    igivpt = iqptr + n + 2;
    igivcl = igivpt + n * lgn;

    igivnm = 0;
    iq = igivnm + 2 * n * lgn;
    iwrem = iq + n * n;

    /* Initialize pointers */
    for (i = 0; i <= subpbs; i++) {
        iwork[iprmpt + i] = 0;
        iwork[igivpt + i] = 0;
    }
    iwork[iqptr] = 0;

    /*
     * Solve each submatrix eigenproblem at the bottom of the divide and
     * conquer tree.
     */
    curr = 0;
    for (i = 0; i <= spm1; i++) {
        if (i == 0) {
            submat = 0;
            matsiz = iwork[0];
        } else {
            submat = iwork[i - 1];
            matsiz = iwork[i] - iwork[i - 1];
        }
        ll = iq + iwork[iqptr + curr];
        ssteqr("I", matsiz, &D[submat], &E[submat],
               &rwork[ll], matsiz, rwork, info);
        clacrm(qsiz, matsiz, &Q[submat * ldq], ldq, &rwork[ll],
               matsiz, &qstore[submat * ldqs], ldqs,
               &rwork[iwrem]);
        clacpy("A", qsiz, matsiz, &qstore[submat * ldqs], ldqs,
               &Q[submat * ldq], ldq);
        iwork[iqptr + curr + 1] = iwork[iqptr + curr] + matsiz * matsiz;
        curr = curr + 1;
        if (*info > 0) {
            *info = (submat + 1) * (n + 1) + submat + matsiz;
            return;
        }
        k = 0;
        for (j = submat; j < iwork[i]; j++) {
            iwork[indxq + j] = k;
            k = k + 1;
        }
    }

    /*
     * Successively merge eigensystems of adjacent submatrices
     * into eigensystem for the corresponding larger matrix.
     *
     * while ( SUBPBS > 1 )
     */
    curlvl = 1;
    while (subpbs > 1) {
        spm2 = subpbs - 2;
        for (i = 0; i <= spm2; i += 2) {
            if (i == 0) {
                submat = 0;
                matsiz = iwork[1];
                msd2 = iwork[0];
                curprb = 0;
            } else {
                submat = iwork[i - 1];
                matsiz = iwork[i + 1] - iwork[i - 1];
                msd2 = matsiz / 2;
                curprb = curprb + 1;
            }

            /*
             * Merge lower order eigensystems (of size MSD2 and MATSIZ - MSD2)
             * into an eigensystem of size MATSIZ.  CLAED7 handles the case
             * when the eigenvectors of a full or band Hermitian matrix (which
             * was reduced to tridiagonal form) are desired.
             *
             * The eigenvectors stay in Q, which has leading dimension LDQ, and
             * the contiguous QSTORE is the QSIZ*MATSIZ workspace of CLAED7:
             * Q(N+1:LDQ,:) belongs to the caller and must not be touched.
             */
            claed7(matsiz, msd2, qsiz, tlvls, curlvl, curprb,
                   &D[submat], &Q[submat * ldq], ldq,
                   E[submat + msd2 - 1], &iwork[indxq + submat],
                   &rwork[iq], &iwork[iqptr], &iwork[iprmpt],
                   &iwork[iperm], &iwork[igivpt],
                   &iwork[igivcl], &rwork[igivnm],
                   qstore, &rwork[iwrem],
                   &iwork[subpbs], info);
            if (*info > 0) {
                *info = (submat + 1) * (n + 1) + submat + matsiz;
                return;
            }
            iwork[i / 2] = iwork[i + 1];
        }
        subpbs = subpbs / 2;
        curlvl = curlvl + 1;
    }
    /* end while */

    /*
     * Re-merge the eigenvalues/vectors which were deflated at the final
     * merge step.
     */
    for (i = 0; i < n; i++) {
        j = iwork[indxq + i];
        rwork[i] = D[j];
        cblas_ccopy(qsiz, &Q[j * ldq], 1, &qstore[i * ldqs], 1);
    }
    cblas_scopy(n, rwork, 1, D, 1);
    clacpy("A", qsiz, n, qstore, ldqs, Q, ldq);

    return;
}
