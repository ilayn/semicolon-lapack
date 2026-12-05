/**
 * @file strsen.c
 * @brief STRSEN reorders the real Schur factorization and computes condition numbers.
 */

#include "semicolon_lapack_single.h"
#include <math.h>
#include <stddef.h>

/**
 * STRSEN reorders the real Schur factorization of a real matrix
 * `A = Q*T*Q**T`, so that a selected cluster of eigenvalues appears in
 * the leading diagonal blocks of the upper quasi-triangular matrix T,
 * and the leading columns of Q form an orthonormal basis of the
 * corresponding right invariant subspace.
 *
 * Optionally the routine computes the reciprocal condition numbers of
 * the cluster of eigenvalues and/or the invariant subspace.
 *
 * T must be in Schur canonical form (as returned by SHSEQR), that is,
 * block upper triangular with 1-by-1 and 2-by-2 diagonal blocks; each
 * 2-by-2 diagonal block has its diagonal elements equal and its
 * off-diagonal elements of opposite sign.
 *
 * @param[in]     job    Specifies whether condition numbers are required for the
 *                       cluster of eigenvalues (S) or the invariant subspace (SEP):
 *                       - `'N'`: none;
 *                       - `'E'`: for eigenvalues only (S);
 *                       - `'V'`: for invariant subspace only (SEP);
 *                       - `'B'`: for both eigenvalues and invariant subspace (S and
 *                         SEP).
 * @param[in]     compq
 *                       - `'V'`: update the matrix Q of Schur vectors;
 *                       - `'N'`: do not update Q.
 * @param[in]     select Array of dimension `(n)`.
 *                       `select` specifies the eigenvalues in the selected cluster. To
 *                       select a real eigenvalue w(j), `select[j]` must be set to
 *                       nonzero. To select a complex conjugate pair of eigenvalues
 *                       w(j) and w(j+1), corresponding to a 2-by-2 diagonal block,
 *                       either `select[j]` or `select[j+1]` or both must be set to
 *                       nonzero; a complex conjugate pair of eigenvalues must be
 *                       either both included in the cluster or both excluded.
 * @param[in]     n      The order of the matrix T. `n>=0`.
 * @param[in,out] T      Array of dimension `(ldt,n)`.
 *                       On entry, the upper quasi-triangular matrix T, in Schur
 *                       canonical form.
 *                       On exit, `T` is overwritten by the reordered matrix T, again in
 *                       Schur canonical form, with the selected eigenvalues in the
 *                       leading diagonal blocks.
 * @param[in]     ldt    The leading dimension of the array `T`. `ldt>=max(1,n)`.
 * @param[in,out] Q      Array of dimension `(ldq,n)`.
 *                       On entry, if `compq='V'`, the matrix Q of Schur vectors.
 *                       On exit, if `compq='V'`, `Q` has been postmultiplied by the
 *                       orthogonal transformation matrix which reorders T; the
 *                       leading `m` columns of Q form an orthonormal basis for the
 *                       specified invariant subspace.
 *                       If `compq='N'`, `Q` is not referenced.
 * @param[in]     ldq    The leading dimension of the array `Q`.
 *                       `ldq>=1`; and if `compq='V'`, `ldq>=n`.
 * @param[out]    wr     Array of dimension `(n)`.
 * @param[out]    wi     Array of dimension `(n)`.
 *                       The real and imaginary parts, respectively, of the reordered
 *                       eigenvalues of T. The eigenvalues are stored in the same
 *                       order as on the diagonal of T, with `wr[i] = T(i,i)` and, if
 *                       `T(i:i+1,i:i+1)` is a 2-by-2 diagonal block, `wi[i]>0` and
 *                       `wi[i+1] = -wi[i]`. Note that if a complex eigenvalue is
 *                       sufficiently ill-conditioned, then its value may differ
 *                       significantly from its value before reordering.
 * @param[out]    m      The dimension of the specified invariant subspace.
 *                       `0<=m<=n`.
 * @param[out]    s      If `job='E'` or `'B'`, `s` is a lower bound on the reciprocal
 *                       condition number for the selected cluster of eigenvalues.
 *                       `s` cannot underestimate the true reciprocal condition number
 *                       by more than a factor of `sqrt(n)`. If `m=0` or `m=n`, `s=1`.
 *                       If `job='N'` or `'V'`, `s` is not referenced.
 * @param[out]    sep    If `job='V'` or `'B'`, `sep` is the estimated reciprocal
 *                       condition number of the specified invariant subspace. If
 *                       `m=0` or `m=n`, `sep = norm(T)`.
 *                       If `job='N'` or `'E'`, `sep` is not referenced.
 * @param[out]    work   Array of dimension `(max(1,lwork))`.
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `job='N'`, `lwork>=max(1,n)`;
 *                       if `job='E'`, `lwork>=max(1,m*(n-m))`;
 *                       if `job='V'` or `'B'`, `lwork>=max(1,2*m*(n-m))`.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    iwork  Array of dimension `(max(1,liwork))`.
 *                       On exit, if `info=0`, `iwork[0]` returns the optimal `liwork`.
 * @param[in]     liwork The dimension of the array `iwork`.
 *                       If `job='N'` or `'E'`, `liwork>=1`;
 *                       if `job='V'` or `'B'`, `liwork>=max(1,m*(n-m))`.
 *                       If `liwork=-1`, then a workspace query is assumed; the
 *                       routine only calculates the optimal size of the `iwork` array,
 *                       returns this value as the first entry of the `iwork` array, and
 *                       no error message related to `liwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info=1`: reordering of T failed because some eigenvalues are too
 *                         close to separate (the problem is very ill-conditioned);
 *                         `T` may have been partially reordered, and `wr` and `wi`
 *                         contain the eigenvalues in the same order as in T; `s` and
 *                         `sep` (if requested) are set to zero.
 *
 * @par Further Details:
 * @rst
 * STRSEN first collects the selected eigenvalues by computing an
 * orthogonal transformation Z to move them to the top left corner of T.
 * In other words, the selected eigenvalues are the eigenvalues of T11
 * in:
 *
 * .. code-block:: text
 *
 *     Z**T * T * Z = ( T11 T12 ) n1
 *                    (  0  T22 ) n2
 *                       n1  n2
 *
 * where n = n1+n2 and Z**T means the transpose of Z. The first n1 columns
 * of Z span the specified invariant subspace of T.
 *
 * If T has been obtained from the real Schur factorization of a matrix
 * A = Q*T*Q**T, then the reordered real Schur factorization of A is given
 * by A = (Q*Z)*(Z**T*T*Z)*(Q*Z)**T, and the first n1 columns of Q*Z span
 * the corresponding invariant subspace of A.
 *
 * The reciprocal condition number of the average of the eigenvalues of
 * T11 may be returned in ``s``. ``s`` lies between 0 (very badly conditioned)
 * and 1 (very well conditioned). It is computed as follows. First we
 * compute R so that
 *
 * .. code-block:: text
 *
 *     P = ( I  R ) n1
 *         ( 0  0 ) n2
 *           n1 n2
 *
 * is the projector on the invariant subspace associated with T11.
 * R is the solution of the Sylvester equation:
 *
 * .. code-block:: text
 *
 *     T11*R - R*T22 = T12.
 *
 * Let F-norm(M) denote the Frobenius-norm of M and 2-norm(M) denote
 * the two-norm of M. Then ``s`` is computed as the lower bound
 *
 * .. code-block:: text
 *
 *     (1 + F-norm(R)**2)**(-1/2)
 *
 * on the reciprocal of 2-norm(P), the true reciprocal condition number.
 * ``s`` cannot underestimate 1 / 2-norm(P) by more than a factor of
 * sqrt(n).
 *
 * An approximate error bound for the computed average of the
 * eigenvalues of T11 is
 *
 * .. code-block:: text
 *
 *     EPS * norm(T) / s
 *
 * where EPS is the machine precision.
 *
 * The reciprocal condition number of the right invariant subspace
 * spanned by the first n1 columns of Z (or of Q*Z) is returned in ``sep``.
 * ``sep`` is defined as the separation of T11 and T22:
 *
 * .. code-block:: text
 *
 *     sep( T11, T22 ) = sigma-min( C )
 *
 * where sigma-min(C) is the smallest singular value of the
 * n1*n2-by-n1*n2 matrix
 *
 * .. code-block:: text
 *
 *     C  = kprod( I(n2), T11 ) - kprod( transpose(T22), I(n1) )
 *
 * I(m) is an m by m identity matrix, and kprod denotes the Kronecker
 * product. We estimate sigma-min(C) by the reciprocal of an estimate of
 * the 1-norm of inverse(C). The true reciprocal 1-norm of inverse(C)
 * cannot differ from sigma-min(C) by more than a factor of sqrt(n1*n2).
 *
 * When ``sep`` is small, small changes in T can cause large changes in
 * the invariant subspace. An approximate bound on the maximum angular
 * error in the computed right invariant subspace is
 *
 * .. code-block:: text
 *
 *     EPS * norm(T) / sep
 * @endrst
 */
void strsen(const char* job, const char* compq, const INT* select,
            const INT n, f32* T, const INT ldt,
            f32* Q, const INT ldq,
            f32* wr, f32* wi, INT* m,
            f32* s, f32* sep,
            f32* work, const INT lwork,
            INT* iwork, const INT liwork, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT wantbh, wants, wantsp, wantq, lquery;
    INT ierr, k, kase, kk, ks, lwmin = 0, liwmin = 0, n1, n2, nn;
    INT pair, swap;
    f32 est, rnorm, scale;
    INT isave[3];

    /* Decode and test the input parameters */
    wantbh = (job[0] == 'B' || job[0] == 'b');
    wants = (job[0] == 'E' || job[0] == 'e') || wantbh;
    wantsp = (job[0] == 'V' || job[0] == 'v') || wantbh;
    wantq = (compq[0] == 'V' || compq[0] == 'v');

    *info = 0;
    lquery = (lwork == -1) || (liwork == -1);

    if (!(job[0] == 'N' || job[0] == 'n') && !wants && !wantsp) {
        *info = -1;
    } else if (!(compq[0] == 'N' || compq[0] == 'n') && !wantq) {
        *info = -2;
    } else if (n < 0) {
        *info = -4;
    } else if (ldt < (1 > n ? 1 : n)) {
        *info = -6;
    } else if (ldq < 1 || (wantq && ldq < n)) {
        *info = -8;
    }

    if (*info == 0) {
        /*
         * Set M to the dimension of the specified invariant subspace,
         * and test LWORK and LIWORK.
         */
        *m = 0;
        pair = 0;
        for (k = 0; k < n; k++) {
            if (pair) {
                pair = 0;
            } else {
                if (k < n - 1) {
                    if (T[(k + 1) + k * ldt] == ZERO) {
                        if (select[k])
                            (*m)++;
                    } else {
                        pair = 1;
                        if (select[k] || select[k + 1])
                            *m += 2;
                    }
                } else {
                    if (select[n - 1])
                        (*m)++;
                }
            }
        }

        n1 = *m;
        n2 = n - *m;
        nn = n1 * n2;

        if (wantsp) {
            lwmin = (1 > 2 * nn) ? 1 : 2 * nn;
            liwmin = (1 > nn) ? 1 : nn;
        } else if (job[0] == 'N' || job[0] == 'n') {
            lwmin = (1 > n) ? 1 : n;
            liwmin = 1;
        } else if (job[0] == 'E' || job[0] == 'e') {
            lwmin = (1 > nn) ? 1 : nn;
            liwmin = 1;
        }

        if (lwork < lwmin && !lquery) {
            *info = -15;
        } else if (liwork < liwmin && !lquery) {
            *info = -17;
        }
    }

    if (*info == 0) {
        work[0] = sroundup_lwork(lwmin);
        iwork[0] = liwmin;
    }

    if (*info != 0) {
        xerbla("STRSEN", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible. */
    if (*m == n || *m == 0) {
        if (wants)
            *s = ONE;
        if (wantsp)
            *sep = slange("1", n, n, T, ldt, work);
        goto L40;
    }

    /* Collect the selected blocks at the top-left corner of T. */
    ks = -1;
    pair = 0;
    for (k = 0; k < n; k++) {
        if (pair) {
            pair = 0;
        } else {
            swap = select[k];
            if (k < n - 1) {
                if (T[(k + 1) + k * ldt] != ZERO) {
                    pair = 1;
                    swap = swap || select[k + 1];
                }
            }
            if (swap) {
                ks++;

                ierr = 0;
                kk = k;
                if (k != ks) {
                    strexc(compq, n, T, ldt, Q, ldq, &kk, &ks, work, &ierr);
                }
                if (ierr == 1 || ierr == 2) {
                    /* Blocks too close to swap: exit. */
                    *info = 1;
                    if (wants)
                        *s = ZERO;
                    if (wantsp)
                        *sep = ZERO;
                    goto L40;
                }
                if (pair)
                    ks++;
            }
        }
    }

    if (wants) {
        /*
         * Solve Sylvester equation for R:
         *   T11*R - R*T22 = scale*T12
         */
        slacpy("F", n1, n2, &T[n1 * ldt], ldt, work, n1);
        strsyl("N", "N", -1, n1, n2, T, ldt, &T[n1 + n1 * ldt],
               ldt, work, n1, &scale, &ierr);

        /*
         * Estimate the reciprocal of the condition number of the cluster
         * of eigenvalues.
         */
        rnorm = slange("F", n1, n2, work, n1, NULL);
        if (rnorm == ZERO) {
            *s = ONE;
        } else {
            *s = scale / (sqrtf(scale * scale / rnorm + rnorm) * sqrtf(rnorm));
        }
    }

    if (wantsp) {
        /* Estimate sep(T11, T22). */
        est = ZERO;
        kase = 0;
        for (;;) {
            slacn2(nn, &work[nn], work, iwork, &est, &kase, isave);
            if (kase == 0)
                break;
            if (kase == 1) {
                /* Solve  T11*R - R*T22 = scale*X. */
                strsyl("N", "N", -1, n1, n2, T, ldt,
                       &T[n1 + n1 * ldt], ldt, work, n1, &scale, &ierr);
            } else {
                /* Solve T11**T*R - R*T22**T = scale*X. */
                strsyl("T", "T", -1, n1, n2, T, ldt,
                       &T[n1 + n1 * ldt], ldt, work, n1, &scale, &ierr);
            }
        }

        *sep = scale / est;
    }

L40:
    /* Store the output eigenvalues in WR and WI. */
    for (k = 0; k < n; k++) {
        wr[k] = T[k + k * ldt];
        wi[k] = ZERO;
    }
    for (k = 0; k < n - 1; k++) {
        if (T[(k + 1) + k * ldt] != ZERO) {
            wi[k] = sqrtf(fabsf(T[k + (k + 1) * ldt])) *
                    sqrtf(fabsf(T[(k + 1) + k * ldt]));
            wi[k + 1] = -wi[k];
        }
    }

    work[0] = sroundup_lwork(lwmin);
    iwork[0] = liwmin;
}
