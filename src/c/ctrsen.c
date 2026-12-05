/**
 * @file ctrsen.c
 * @brief CTRSEN reorders the Schur factorization and computes condition numbers.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include <math.h>

/**
 * CTRSEN reorders the Schur factorization of a complex matrix
 * `A = Q*T*Q**H`, so that a selected cluster of eigenvalues appears in
 * the leading positions on the diagonal of the upper triangular matrix
 * T, and the leading columns of Q form an orthonormal basis of the
 * corresponding right invariant subspace.
 *
 * Optionally the routine computes the reciprocal condition numbers of
 * the cluster of eigenvalues and/or the invariant subspace.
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
 *                       select the j-th eigenvalue, `select[j-1]` must be set to nonzero.
 * @param[in]     n      The order of the matrix T. `n>=0`.
 * @param[in,out] T      Array of dimension `(ldt,n)`.
 *                       On entry, the upper triangular matrix T.
 *                       On exit, `T` is overwritten by the reordered matrix T, with the
 *                       selected eigenvalues as the leading diagonal elements.
 * @param[in]     ldt    The leading dimension of the array `T`. `ldt>=max(1,n)`.
 * @param[in,out] Q      Array of dimension `(ldq,n)`.
 *                       On entry, if `compq='V'`, the matrix Q of Schur vectors.
 *                       On exit, if `compq='V'`, `Q` has been postmultiplied by the
 *                       unitary transformation matrix which reorders T; the leading `m`
 *                       columns of Q form an orthonormal basis for the specified
 *                       invariant subspace.
 *                       If `compq='N'`, `Q` is not referenced.
 * @param[in]     ldq    The leading dimension of the array `Q`.
 *                       `ldq>=1`; and if `compq='V'`, `ldq>=n`.
 * @param[out]    W      Array of dimension `(n)`.
 *                       The reordered eigenvalues of T, in the same order as they
 *                       appear on the diagonal of T.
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
 *                       If `job='N'`, `lwork>=1`;
 *                       if `job='E'`, `lwork>=max(1,m*(n-m))`;
 *                       if `job='V'` or `'B'`, `lwork>=max(1,2*m*(n-m))`.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * CTRSEN first collects the selected eigenvalues by computing a unitary
 * transformation Z to move them to the top left corner of T. In other
 * words, the selected eigenvalues are the eigenvalues of T11 in:
 *
 * .. code-block:: text
 *
 *     Z**H * T * Z = ( T11 T12 ) n1
 *                    (  0  T22 ) n2
 *                       n1  n2
 *
 * where n = n1+n2. The first
 * n1 columns of Z span the specified invariant subspace of T.
 *
 * If T has been obtained from the Schur factorization of a matrix
 * A = Q*T*Q**H, then the reordered Schur factorization of A is given by
 * A = (Q*Z)*(Z**H*T*Z)*(Q*Z)**H, and the first n1 columns of Q*Z span the
 * corresponding invariant subspace of A.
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
void ctrsen(const char* job, const char* compq, const INT* select,
            const INT n, c64* T, const INT ldt,
            c64* Q, const INT ldq,
            c64* W, INT* m, f32* s, f32* sep,
            c64* work, const INT lwork, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT wantbh, wants, wantsp, wantq, lquery;
    INT ierr, k, kase, ks, lwmin = 0, n1, n2, nn;
    f32 est, rnorm, scale;
    INT isave[3];
    f32 rwork[1];

    /* Decode and test the input parameters. */
    wantbh = (job[0] == 'B' || job[0] == 'b');
    wants = (job[0] == 'E' || job[0] == 'e') || wantbh;
    wantsp = (job[0] == 'V' || job[0] == 'v') || wantbh;
    wantq = (compq[0] == 'V' || compq[0] == 'v');

    /* Set M to the number of selected eigenvalues. */
    *m = 0;
    for (k = 0; k < n; k++) {
        if (select[k])
            (*m)++;
    }

    n1 = *m;
    n2 = n - *m;
    nn = n1 * n2;

    *info = 0;
    lquery = (lwork == -1);

    if (wantsp) {
        lwmin = (1 > 2 * nn) ? 1 : 2 * nn;
    } else if (job[0] == 'N' || job[0] == 'n') {
        lwmin = 1;
    } else if (job[0] == 'E' || job[0] == 'e') {
        lwmin = (1 > nn) ? 1 : nn;
    }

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
    } else if (lwork < lwmin && !lquery) {
        *info = -14;
    }

    if (*info == 0) {
        work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
    }

    if (*info != 0) {
        xerbla("CTRSEN", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (*m == n || *m == 0) {
        if (wants)
            *s = ONE;
        if (wantsp)
            *sep = clange("1", n, n, T, ldt, rwork);
        goto L40;
    }

    /* Collect the selected eigenvalues at the top left corner of T. */
    ks = 0;
    for (k = 0; k < n; k++) {
        if (select[k]) {

            /* Swap the K-th eigenvalue to position KS. */
            if (k != ks) {
                INT ifst = k;
                INT ilst = ks;
                ctrexc(compq, n, T, ldt, Q, ldq, ifst, ilst, &ierr);
            }
            ks++;
        }
    }

    if (wants) {
        /*
         * Solve the Sylvester equation for R:
         *
         *   T11*R - R*T22 = scale*T12
         */
        clacpy("F", n1, n2, &T[n1 * ldt], ldt, work, n1);
        ctrsyl("N", "N", -1, n1, n2, T, ldt, &T[n1 + n1 * ldt],
               ldt, work, n1, &scale, &ierr);

        /*
         * Estimate the reciprocal of the condition number of the cluster
         * of eigenvalues.
         */
        rnorm = clange("F", n1, n2, work, n1, rwork);
        if (rnorm == ZERO) {
            *s = ONE;
        } else {
            *s = scale / (sqrtf(scale * scale / rnorm + rnorm) *
                 sqrtf(rnorm));
        }
    }

    if (wantsp) {
        /* Estimate sep(T11, T22). */
        est = ZERO;
        kase = 0;
        for (;;) {
            clacn2(nn, &work[nn], work, &est, &kase, isave);
            if (kase == 0)
                break;
            if (kase == 1) {
                /* Solve T11*R - R*T22 = scale*X. */
                ctrsyl("N", "N", -1, n1, n2, T, ldt,
                       &T[n1 + n1 * ldt], ldt, work, n1, &scale,
                       &ierr);
            } else {
                /* Solve T11**H*R - R*T22**H = scale*X. */
                ctrsyl("C", "C", -1, n1, n2, T, ldt,
                       &T[n1 + n1 * ldt], ldt, work, n1, &scale,
                       &ierr);
            }
        }

        *sep = scale / est;
    }

L40:
    /* Copy reordered eigenvalues to W. */
    for (k = 0; k < n; k++) {
        W[k] = T[k + k * ldt];
    }

    work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
}
