/**
 * @file slalsd.c
 * @brief SLALSD uses the singular value decomposition of A to solve
 *        the least squares problem.
 */

#include "semicolon_lapack_single.h"
#include <math.h>
#include "semicolon_cblas.h"

static const f32 ONE = 1.0f;
static const f32 ZERO = 0.0f;
static const f32 TWO = 2.0f;

/**
 * SLALSD uses the singular value decomposition of A to solve the least
 * squares problem of finding X to minimize the Euclidean norm of each
 * column of `A*X-B`, where A is `n`-by-`n` upper bidiagonal, and X and B
 * are `n`-by-`nrhs`. The solution X overwrites B.
 *
 * The singular values of A smaller than `rcond` times the largest
 * singular value are treated as zero in solving the least squares
 * problem; in this case a minimum norm solution is returned.
 * The actual singular values are returned in `D` in ascending order.
 *
 * @param[in]     uplo
 *                        - `'U'`: `D` and `E` define an upper bidiagonal matrix.
 *                        - `'L'`: `D` and `E` define a lower bidiagonal matrix.
 * @param[in]     smlsiz  The maximum size of the subproblems at the bottom of the
 *                        computation tree.
 * @param[in]     n       The dimension of the bidiagonal matrix. `n>=0`.
 * @param[in]     nrhs    The number of columns of `B`. `nrhs` must be at least 1.
 * @param[in,out] D       Array of dimension (`n`).
 *                        On entry `D` contains the main diagonal of the bidiagonal
 *                        matrix. On exit, if `info=0`, `D` contains its singular values.
 * @param[in,out] E       Array of dimension (`n-1`).
 *                        Contains the super-diagonal entries of the bidiagonal matrix.
 *                        On exit, `E` has been destroyed.
 * @param[in,out] B       Array of dimension (`ldb`, `nrhs`).
 *                        On input, `B` contains the right hand sides of the least
 *                        squares problem. On output, `B` contains the solution X.
 * @param[in]     ldb     The leading dimension of `B` in the calling subprogram.
 *                        `ldb` must be at least `max(1,n)`.
 * @param[in]     rcond   The singular values of A less than or equal to `rcond` times
 *                        the largest singular value are treated as zero in solving
 *                        the least squares problem. If `rcond<=0` or `rcond>=1`,
 *                        machine precision is used instead.
 *                        For example, if `diag(S)*X=B` were the least squares problem,
 *                        where `diag(S)` is a diagonal matrix of singular values, the
 *                        solution would be `X(i) = B(i) / S(i)` if `S(i)` is greater than
 *                        `rcond*max(S)`, and `X(i) = 0` if `S(i)` is less than or equal to
 *                        `rcond*max(S)`.
 * @param[out]    rank    The number of singular values of A greater than `rcond` times
 *                        the largest singular value.
 * @param[out]    work    Workspace array of dimension at least
 *                        `9*n + 2*n*smlsiz + 8*n*nlvl + n*nrhs + (smlsiz+1)**2`,
 *                        where `nlvl = max(0, int(log_2(n/(smlsiz+1))) + 1)`.
 * @param[out]    iwork   Workspace array of dimension at least
 *                        `3*n*nlvl + 11*n`.
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                          `info=-5` or `-6` if `D` or `E` contains a NaN or an
 *                          infinity; XERBLA is not called in that case.
 *                        - `info>0`: The algorithm failed to compute a singular value while
 *                          working on the submatrix lying in rows and columns
 *                          `info/(n+1)` through `mod(info,n+1)`.
 */
void slalsd(const char* uplo, const INT smlsiz, const INT n, const INT nrhs,
            f32* restrict D, f32* restrict E,
            f32* restrict B, const INT ldb, const f32 rcond,
            INT* rank, f32* restrict work, INT* restrict iwork,
            INT* info)
{
    INT bx, bxst, c_idx, difl_idx, difr_idx, givcol, givnum;
    INT givptr, i, icmpq1, icmpq2, iwk, j, k_idx, nlvl;
    INT nm1, nsize, nsub, nwork, perm, poles, s_idx, sizei;
    INT smlszp, sqre, st, st1, u_idx, vt_idx, z_idx;
    f32 cs, eps, orgnrm, r, rcnd, sn, tol;

    *info = 0;

    if (n < 0) {
        *info = -3;
    } else if (nrhs < 1) {
        *info = -4;
    } else if (ldb < 1 || ldb < n) {
        *info = -8;
    }
    if (*info != 0) {
        xerbla("SLALSD", -(*info));
        return;
    }

    eps = slamch("Epsilon");

    /* Set up the tolerance. */
    if (rcond <= ZERO || rcond >= ONE) {
        rcnd = eps;
    } else {
        rcnd = rcond;
    }

    *rank = 0;

    /* Quick return if possible. */
    if (n == 0)
        return;

    /* Return INFO = -5 or -6, without calling XERBLA, if D or E
     * contains a NaN or an infinity. */
    orgnrm = slange("M", n, 1, D, n, work);
    if (sisnan(orgnrm) || orgnrm > slamch("O")) {
        *info = -5;
        return;
    }
    orgnrm = slange("M", n - 1, 1, E, (1 > n - 1) ? 1 : n - 1, work);
    if (sisnan(orgnrm) || orgnrm > slamch("O")) {
        *info = -6;
        return;
    }

    if (n == 1) {
        if (D[0] == ZERO) {
            slaset("A", 1, nrhs, ZERO, ZERO, B, ldb);
        } else {
            *rank = 1;
            slascl("G", 0, 0, D[0], ONE, 1, nrhs, B, ldb, info);
            D[0] = fabsf(D[0]);
        }
        return;
    }

    /* Rotate the matrix if it is lower bidiagonal. */
    if (uplo[0] == 'L' || uplo[0] == 'l') {
        for (i = 0; i < n - 1; i++) {
            slartg(D[i], E[i], &cs, &sn, &r);
            D[i] = r;
            E[i] = sn * D[i + 1];
            D[i + 1] = cs * D[i + 1];
            if (nrhs == 1) {
                cblas_srot(1, &B[i], 1, &B[i + 1], 1, cs, sn);
            } else {
                work[i * 2] = cs;
                work[i * 2 + 1] = sn;
            }
        }
        if (nrhs > 1) {
            for (i = 0; i < nrhs; i++) {
                for (j = 0; j < n - 1; j++) {
                    cs = work[j * 2];
                    sn = work[j * 2 + 1];
                    cblas_srot(1, &B[j + i * ldb], 1, &B[j + 1 + i * ldb], 1, cs, sn);
                }
            }
        }
    }

    /* Scale. */
    nm1 = n - 1;
    orgnrm = slanst("M", n, D, E);
    if (orgnrm == ZERO) {
        slaset("A", n, nrhs, ZERO, ZERO, B, ldb);
        return;
    }

    slascl("G", 0, 0, orgnrm, ONE, n, 1, D, n, info);
    slascl("G", 0, 0, orgnrm, ONE, nm1, 1, E, nm1, info);

    /* If N is smaller than the minimum divide size SMLSIZ, then solve
     * the problem with another solver.
     */
    if (n <= smlsiz) {
        nwork = n * n;
        slaset("A", n, n, ZERO, ONE, work, n);
        slasdq("U", 0, n, n, 0, nrhs, D, E, work, n, NULL, n, B, ldb, &work[nwork], info);
        if (*info != 0) {
            return;
        }
        tol = rcnd * fabsf(D[cblas_isamax(n, D, 1)]);
        for (i = 0; i < n; i++) {
            if (D[i] <= tol) {
                slaset("A", 1, nrhs, ZERO, ZERO, &B[i], ldb);
            } else {
                slascl("G", 0, 0, D[i], ONE, 1, nrhs, &B[i], ldb, info);
                *rank = *rank + 1;
            }
        }
        cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                    n, nrhs, n, ONE, work, n, B, ldb, ZERO, &work[nwork], n);
        slacpy("A", n, nrhs, &work[nwork], n, B, ldb);

        /* Unscale. */
        slascl("G", 0, 0, ONE, orgnrm, n, 1, D, n, info);
        slasrt("D", n, D, info);
        slascl("G", 0, 0, orgnrm, ONE, n, nrhs, B, ldb, info);

        return;
    }

    /* Book-keeping and setting up some constants. */
    nlvl = (INT)(logf((f32)n / (f32)(smlsiz + 1)) / logf(TWO)) + 1;

    smlszp = smlsiz + 1;

    u_idx = 0;
    vt_idx = smlsiz * n;
    difl_idx = vt_idx + smlszp * n;
    difr_idx = difl_idx + nlvl * n;
    z_idx = difr_idx + nlvl * n * 2;
    c_idx = z_idx + nlvl * n;
    s_idx = c_idx + n;
    poles = s_idx + n;
    givnum = poles + 2 * nlvl * n;
    bx = givnum + 2 * nlvl * n;
    nwork = bx + n * nrhs;

    sizei = n;
    k_idx = sizei + n;
    givptr = k_idx + n;
    perm = givptr + n;
    givcol = perm + nlvl * n;
    iwk = givcol + nlvl * n * 2;

    st = 0;
    sqre = 0;
    icmpq1 = 1;
    icmpq2 = 0;
    nsub = 0;

    for (i = 0; i < n; i++) {
        if (fabsf(D[i]) < eps) {
            D[i] = copysignf(eps, D[i]);
        }
    }

    for (i = 0; i < nm1; i++) {
        if (fabsf(E[i]) < eps || i == nm1 - 1) {
            iwork[nsub] = st;

            /* Subproblem found. First determine its size and then
             * apply divide and conquer on it.
             */
            if (i < nm1 - 1) {
                /* A subproblem with E[i] small for i < nm1-1. */
                nsize = i - st + 1;
                iwork[sizei + nsub] = nsize;
            } else if (fabsf(E[i]) >= eps) {
                /* A subproblem with E[nm1-1] not too small but i = nm1-1. */
                nsize = n - st;
                iwork[sizei + nsub] = nsize;
            } else {
                /* A subproblem with E[nm1-1] small. This implies an
                 * 1-by-1 subproblem at D[n-1], which is not solved explicitly.
                 */
                nsize = i - st + 1;
                iwork[sizei + nsub] = nsize;
                nsub = nsub + 1;
                iwork[nsub] = n - 1;
                iwork[sizei + nsub] = 1;
                cblas_scopy(nrhs, &B[n - 1], ldb, &work[bx + n - 1], n);
            }
            nsub = nsub + 1;
            st1 = st;
            if (nsize == 1) {
                /* This is a 1-by-1 subproblem and is not solved explicitly. */
                cblas_scopy(nrhs, &B[st], ldb, &work[bx + st1], n);
            } else if (nsize <= smlsiz) {
                /* This is a small subproblem and is solved by SLASDQ. */
                slaset("A", nsize, nsize, ZERO, ONE, &work[vt_idx + st1], n);
                slasdq("U", 0, nsize, nsize, 0, nrhs, &D[st], &E[st],
                       &work[vt_idx + st1], n, NULL, n,
                       &B[st], ldb, &work[nwork], info);
                if (*info != 0) {
                    return;
                }
                slacpy("A", nsize, nrhs, &B[st], ldb, &work[bx + st1], n);
            } else {
                /* A large problem. Solve it using divide and conquer. */
                slasda(icmpq1, smlsiz, nsize, sqre, &D[st], &E[st],
                       &work[u_idx + st1], n, &work[vt_idx + st1],
                       &iwork[k_idx + st1], &work[difl_idx + st1],
                       &work[difr_idx + st1], &work[z_idx + st1],
                       &work[poles + st1], &iwork[givptr + st1],
                       &iwork[givcol + st1], n, &iwork[perm + st1],
                       &work[givnum + st1], &work[c_idx + st1],
                       &work[s_idx + st1], &work[nwork], &iwork[iwk], info);
                if (*info != 0) {
                    return;
                }
                bxst = bx + st1;
                slalsa(icmpq2, smlsiz, nsize, nrhs, &B[st], ldb,
                       &work[bxst], n, &work[u_idx + st1], n,
                       &work[vt_idx + st1], &iwork[k_idx + st1],
                       &work[difl_idx + st1], &work[difr_idx + st1],
                       &work[z_idx + st1], &work[poles + st1],
                       &iwork[givptr + st1], &iwork[givcol + st1], n,
                       &iwork[perm + st1], &work[givnum + st1],
                       &work[c_idx + st1], &work[s_idx + st1], &work[nwork],
                       &iwork[iwk], info);
                if (*info != 0) {
                    return;
                }
            }
            st = i + 1;
        }
    }

    /* Apply the singular values and treat the tiny ones as zero. */
    tol = rcnd * fabsf(D[cblas_isamax(n, D, 1)]);

    for (i = 0; i < n; i++) {
        /* Some of the elements in D can be negative because 1-by-1
         * subproblems were not solved explicitly.
         */
        if (fabsf(D[i]) <= tol) {
            slaset("A", 1, nrhs, ZERO, ZERO, &work[bx + i], n);
        } else {
            *rank = *rank + 1;
            slascl("G", 0, 0, D[i], ONE, 1, nrhs, &work[bx + i], n, info);
        }
        D[i] = fabsf(D[i]);
    }

    /* Now apply back the right singular vectors. */
    icmpq2 = 1;
    for (i = 0; i < nsub; i++) {
        st = iwork[i];
        st1 = st;
        nsize = iwork[sizei + i];
        bxst = bx + st1;
        if (nsize == 1) {
            cblas_scopy(nrhs, &work[bxst], n, &B[st], ldb);
        } else if (nsize <= smlsiz) {
            cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                        nsize, nrhs, nsize, ONE, &work[vt_idx + st1], n,
                        &work[bxst], n, ZERO, &B[st], ldb);
        } else {
            slalsa(icmpq2, smlsiz, nsize, nrhs, &work[bxst], n,
                   &B[st], ldb, &work[u_idx + st1], n,
                   &work[vt_idx + st1], &iwork[k_idx + st1],
                   &work[difl_idx + st1], &work[difr_idx + st1],
                   &work[z_idx + st1], &work[poles + st1],
                   &iwork[givptr + st1], &iwork[givcol + st1], n,
                   &iwork[perm + st1], &work[givnum + st1],
                   &work[c_idx + st1], &work[s_idx + st1], &work[nwork],
                   &iwork[iwk], info);
            if (*info != 0) {
                return;
            }
        }
    }

    /* Unscale and sort the singular values. */
    slascl("G", 0, 0, ONE, orgnrm, n, 1, D, n, info);
    slasrt("D", n, D, info);
    slascl("G", 0, 0, orgnrm, ONE, n, nrhs, B, ldb, info);
}
