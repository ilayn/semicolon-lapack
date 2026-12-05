/**
 * @file slaed0.c
 * @brief SLAED0 computes all eigenvalues and corresponding eigenvectors of an
 *        unreduced symmetric tridiagonal matrix using the divide and conquer method.
 */

#include <math.h>
#include <stdint.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SLAED0 computes all eigenvalues and corresponding eigenvectors of a
 * symmetric tridiagonal matrix using the divide and conquer method.
 *
 * @param[in]     icompq
 *                       - `icompq=0`: Compute eigenvalues only.
 *                       - `icompq=1`: Compute eigenvectors of original dense
 *                         symmetric matrix also. On entry, `Q` contains the
 *                         orthogonal matrix used to reduce the original matrix
 *                         to tridiagonal form.
 *                       - `icompq=2`: Compute eigenvalues and eigenvectors of
 *                         tridiagonal matrix.
 * @param[in]     qsiz   The dimension of the orthogonal matrix used to reduce
 *                       the full matrix to tridiagonal form. `qsiz>=n` if
 *                       `icompq=1`.
 * @param[in]     n      The dimension of the symmetric tridiagonal matrix.
 *                       `n>=0`.
 * @param[in,out] D      Array of dimension (`n`).
 *                       On entry, the main diagonal of the tridiagonal matrix.
 *                       On exit, its eigenvalues.
 * @param[in,out] E      Array of dimension (`n-1`).
 *                       The off-diagonal elements of the tridiagonal matrix.
 *                       On exit, `E` has been destroyed.
 * @param[in,out] Q      Array of dimension (`ldq`, `n`).
 *                       On entry, `Q` must contain an `n`-by-`n` orthogonal matrix.
 *                       - `icompq=0`: `Q` is not referenced.
 *                       - `icompq=1`: On entry, `Q` is a subset of the columns
 *                         of the orthogonal matrix used to reduce the full
 *                         matrix to tridiagonal form corresponding to the
 *                         subset of the full matrix which is being decomposed
 *                         at this time.
 *                       - `icompq=2`: On entry, `Q` will be the identity matrix.
 *                         On exit, `Q` contains the eigenvectors of the
 *                         tridiagonal matrix.
 * @param[in]     ldq    The leading dimension of the array `Q`. `ldq>=max(1,n)`.
 * @param[out]    qstore Array of dimension (`ldqs`, `n`).
 *                       Referenced only when `icompq=1`. Used to store parts of
 *                       the eigenvector matrix when the updating matrix
 *                       multiplies take place.
 * @param[in]     ldqs   The leading dimension of the array `qstore`.
 *                       `ldqs>=max(1,n)`.
 * @param[out]    work   Workspace array.
 *                       If `icompq=0` or 1, the dimension of `work` must be at
 *                       least `1 + 3*n + 2*n*lg(n) + 3*n**2`
 *                       (`lg(n)` = smallest integer k such that `2^k >= n`).
 *                       If `icompq=2`, the dimension of `work` must be at least
 *                       `4*n + n**2`.
 * @param[out]    iwork  Workspace array.
 *                       If `icompq=0` or 1, the dimension of `iwork` must be at
 *                       least `6 + 6*n + 5*n*lg(n)`
 *                       (`lg(n)` = smallest integer k such that `2^k >= n`).
 *                       If `icompq=2`, the dimension of `iwork` must be at least
 *                       `3 + 5*n`.
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info>0`: The algorithm failed to compute an eigenvalue
 *                         while working on the submatrix lying in rows and
 *                         columns `info/(n+1)` through `mod(info,n+1)`.
 */
void slaed0(const INT icompq, const INT qsiz, const INT n,
            f32* D, f32* E, f32* Q, const INT ldq,
            f32* qstore, const INT ldqs,
            f32* work, INT* iwork, INT* info)
{
    /* SMLSIZ = ILAENV(9, 'SLAED0', ...) = 25 */
    const INT SMLSIZ = LAPACK_SMLSIZ;

    INT curlvl, curprb, curr, i, igivcl = 0, igivnm = 0,
        igivpt = 0, indxq, iperm = 0, iprmpt = 0, iq = 0, iqptr = 0, iwrem = 0,
        j, k, lgn, matsiz, msd2, smm1, spm1,
        spm2, submat, subpbs, tlvls;
    f32 temp;

    /* Test the input parameters. */
    *info = 0;

    if (icompq < 0 || icompq > 2) {
        *info = -1;
    } else if (icompq == 1 && qsiz < (n > 0 ? n : 0)) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (ldq < (1 > n ? 1 : n)) {
        *info = -7;
    } else if (ldqs < (1 > n ? 1 : n)) {
        *info = -9;
    }
    if (*info != 0) {
        xerbla("SLAED0", -(*info));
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
    if (icompq != 2) {
        /*
         * Set up workspaces for eigenvalues only/accumulate new vectors
         * routine
         */
        temp = logf((f32)n) / logf(2.0f);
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
    }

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
        if (icompq == 2) {
            ssteqr("I", matsiz, &D[submat], &E[submat],
                   &Q[submat + submat * ldq], ldq, work, info);
            if (*info != 0) {
                goto L130;
            }
        } else {
            ssteqr("I", matsiz, &D[submat], &E[submat],
                   &work[iq + iwork[iqptr + curr]], matsiz, work, info);
            if (*info != 0) {
                goto L130;
            }
            if (icompq == 1) {
                cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                            qsiz, matsiz, matsiz, 1.0f,
                            &Q[submat * ldq], ldq,
                            &work[iq + iwork[iqptr + curr]], matsiz,
                            0.0f, &qstore[submat * ldqs], ldqs);
            }
            iwork[iqptr + curr + 1] = iwork[iqptr + curr] + matsiz * matsiz;
            curr = curr + 1;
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
             * into an eigensystem of size MATSIZ.
             * SLAED1 is used only for the full eigensystem of a tridiagonal
             * matrix.
             * SLAED7 handles the cases in which eigenvalues only or eigenvalues
             * and eigenvectors of a full symmetric matrix (which was reduced to
             * tridiagonal form) are desired.
             */
            if (icompq == 2) {
                slaed1(matsiz, &D[submat], &Q[submat + submat * ldq],
                       ldq, &iwork[indxq + submat],
                       E[submat + msd2 - 1], msd2, work,
                       &iwork[subpbs], info);
            } else {
                slaed7(icompq, matsiz, qsiz, tlvls, curlvl,
                       curprb,
                       &D[submat], &qstore[submat * ldqs], ldqs,
                       &iwork[indxq + submat], E[submat + msd2 - 1],
                       msd2, &work[iq], &iwork[iqptr],
                       &iwork[iprmpt], &iwork[iperm],
                       &iwork[igivpt], &iwork[igivcl],
                       &work[igivnm], &work[iwrem],
                       &iwork[subpbs], info);
            }
            if (*info != 0) {
                goto L130;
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
    if (icompq == 1) {
        for (i = 0; i < n; i++) {
            j = iwork[indxq + i];
            work[i] = D[j];
            cblas_scopy(qsiz, &qstore[j * ldqs], 1, &Q[i * ldq], 1);
        }
        cblas_scopy(n, work, 1, D, 1);
    } else if (icompq == 2) {
        for (i = 0; i < n; i++) {
            j = iwork[indxq + i];
            work[i] = D[j];
            cblas_scopy(n, &Q[j * ldq], 1, &work[n + (int64_t)n * i], 1);
        }
        cblas_scopy(n, work, 1, D, 1);
        slacpy("A", n, n, &work[n], n, Q, ldq);
    } else {
        for (i = 0; i < n; i++) {
            j = iwork[indxq + i];
            work[i] = D[j];
        }
        cblas_scopy(n, work, 1, D, 1);
    }
    return;

L130:
    *info = (submat + 1) * (n + 1) + submat + matsiz;
    return;
}
