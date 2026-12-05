/**
 * @file stgsen.c
 * @brief STGSEN reorders the generalized real Schur decomposition.
 */

#include <math.h>
#include "semicolon_lapack_single.h"

/**
 * STGSEN reorders the generalized real Schur decomposition of a real
 * matrix pair (A, B) (in terms of an orthonormal equivalence trans-
 * formation Q**T * (A, B) * Z), so that a selected cluster of eigenvalues
 * appears in the leading diagonal blocks of the upper quasi-triangular
 * matrix A and the upper triangular B. The leading columns of Q and
 * Z form orthonormal bases of the corresponding left and right eigen-
 * spaces (deflating subspaces). (A, B) must be in generalized real
 * Schur canonical form (as returned by SGGES), i.e. A is block upper
 * triangular with 1-by-1 and 2-by-2 diagonal blocks. B is upper
 * triangular.
 *
 * STGSEN also computes the generalized eigenvalues
 * @rst
 * .. code-block:: text
 *
 *     w(j) = (alphar[j] + i*alphai[j])/beta[j]
 * @endrst
 * of the reordered matrix pair (A, B).
 *
 * Optionally, STGSEN computes the estimates of reciprocal condition
 * numbers for eigenvalues and eigenspaces. These are Difu[(A11,B11),
 * (A22,B22)] and Difl[(A11,B11), (A22,B22)], i.e. the separation(s)
 * between the matrix pairs (A11, B11) and (A22,B22) that correspond to
 * the selected cluster and the eigenvalues outside the cluster, resp.,
 * and norms of "projections" onto left and right eigenspaces w.r.t.
 * the selected cluster in the (1,1)-block.
 *
 * @param[in]     ijob    Specifies whether condition numbers are required for the
 *                        cluster of eigenvalues (`pl` and `pr`) or the deflating subspaces
 *                        (Difu and Difl):
 *                        - `0`: Only reorder w.r.t. `select`. No extras.
 *                        - `1`: Reciprocal of norms of "projections" onto left and right
 *                          eigenspaces w.r.t. the selected cluster (`pl` and `pr`).
 *                        - `2`: Upper bounds on Difu and Difl. F-norm-based estimate
 *                          (`dif[0:1]`).
 *                        - `3`: Estimate of Difu and Difl. 1-norm-based estimate
 *                          (`dif[0:1]`).
 *                          About 5 times as expensive as `ijob=2`.
 *                        - `4`: Compute `pl`, `pr` and `dif` (i.e. 0, 1 and 2 above): Economic
 *                          version to get it all.
 *                        - `5`: Compute `pl`, `pr` and `dif` (i.e. 0, 1 and 3 above)
 * @param[in]     wantq
 *                        - nonzero: update the left transformation matrix Q;
 *                        - `0`: do not update Q.
 * @param[in]     wantz
 *                        - nonzero: update the right transformation matrix Z;
 *                        - `0`: do not update Z.
 * @param[in]     select  Array of dimension (`n`).
 *                        `select` specifies the eigenvalues in the selected cluster.
 *                        To select a real eigenvalue w(j), `select[j]` must be set to
 *                        nonzero. To select a complex conjugate pair of eigenvalues
 *                        w(j) and w(j+1), corresponding to a 2-by-2 diagonal block,
 *                        either `select[j]` or `select[j+1]` or both must be set to
 *                        nonzero; a complex conjugate pair of eigenvalues must be
 *                        either both included in the cluster or both excluded.
 * @param[in]     n       The order of the matrices A and B. `n>=0`.
 * @param[in,out] A       Array of dimension (`lda`, `n`).
 *                        On entry, the upper quasi-triangular matrix A, with (A, B) in
 *                        generalized real Schur canonical form.
 *                        On exit, `A` is overwritten by the reordered matrix A.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in,out] B       Array of dimension (`ldb`, `n`).
 *                        On entry, the upper triangular matrix B, with (A, B) in
 *                        generalized real Schur canonical form.
 *                        On exit, `B` is overwritten by the reordered matrix B.
 * @param[in]     ldb     The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[out]    alphar  Array of dimension (`n`).
 * @param[out]    alphai  Array of dimension (`n`).
 * @param[out]    beta    Array of dimension (`n`).
 *                        On exit, `(alphar[j] + alphai[j]*i)/beta[j]`, j = 0,...,`n-1`, will
 *                        be the generalized eigenvalues. `alphar[j] + alphai[j]*i`
 *                        and `beta[j]`, j = 0,...,`n-1`, are the diagonals of the complex
 *                        Schur form (S,T) that would result if the 2-by-2 diagonal blocks
 *                        of the real generalized Schur form of (A,B) were further reduced
 *                        to triangular form using complex unitary transformations.
 *                        If `alphai[j]` is zero, then eigenvalue j is real; if
 *                        positive, then eigenvalues j and j+1 are a
 *                        complex conjugate pair, with `alphai[j+1]` negative.
 * @param[in,out] Q       Array of dimension (`ldq`, `n`).
 *                        On entry, if `wantq` is nonzero, `Q` is an `n`-by-`n` matrix.
 *                        On exit, `Q` has been postmultiplied by the left orthogonal
 *                        transformation matrix which reorder (A, B); The leading `m`
 *                        columns of Q form orthonormal bases for the specified pair of
 *                        left eigenspaces (deflating subspaces).
 *                        If `wantq=0`, `Q` is not referenced.
 * @param[in]     ldq     The leading dimension of the array `Q`. `ldq>=1`;
 *                        and if `wantq` is nonzero, `ldq>=n`.
 * @param[in,out] Z       Array of dimension (`ldz`, `n`).
 *                        On entry, if `wantz` is nonzero, `Z` is an `n`-by-`n` matrix.
 *                        On exit, `Z` has been postmultiplied by the left orthogonal
 *                        transformation matrix which reorder (A, B); The leading `m`
 *                        columns of Z form orthonormal bases for the specified pair of
 *                        left eigenspaces (deflating subspaces).
 *                        If `wantz=0`, `Z` is not referenced.
 * @param[in]     ldz     The leading dimension of the array `Z`. `ldz>=1`;
 *                        If `wantz` is nonzero, `ldz>=n`.
 * @param[out]    m       The dimension of the specified pair of left and right eigen-
 *                        spaces (deflating subspaces). `0<=m<=n`.
 * @param[out]    pl
 * @param[out]    pr      If `ijob` = 1, 4 or 5, `pl`, `pr` are lower bounds on the
 *                        reciprocal of the norm of "projections" onto left and right
 *                        eigenspaces with respect to the selected cluster.
 *                        `0 < pl, pr <= 1`.
 *                        If `m=0` or `m=n`, `pl=pr=1`.
 *                        If `ijob` = 0, 2 or 3, `pl` and `pr` are not referenced.
 * @param[out]    dif     Array of dimension (2).
 *                        If `ijob>=2`, `dif[0:1]` store the estimates of Difu and Difl.
 *                        If `ijob` = 2 or 4, `dif[0:1]` are F-norm-based upper bounds on
 *                        Difu and Difl. If `ijob` = 3 or 5, `dif[0:1]` are 1-norm-based
 *                        estimates of Difu and Difl.
 *                        If `m=0` or `n`, `dif[0:1]` = F-norm([A, B]).
 *                        If `ijob` = 0 or 1, `dif` is not referenced.
 * @param[out]    work    Array of dimension (`max(1,lwork)`).
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The dimension of the array `work`. `lwork>=4*n+16`.
 *                        If `ijob` = 1, 2 or 4, `lwork>=max(4*n+16,2*m*(n-m)+1)`.
 *                        If `ijob` = 3 or 5, `lwork>=max(4*n+16,4*m*(n-m))`.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` array, returns
 *                        this value as the first entry of the `work` array, and no error
 *                        message related to `lwork` is issued by XERBLA.
 * @param[out]    iwork   Array of dimension (`max(1,liwork)`).
 *                        On exit, if `info=0`, `iwork[0]` returns the optimal `liwork`.
 * @param[in]     liwork  The dimension of the array `iwork`. `liwork>=1`.
 *                        If `ijob` = 1, 2 or 4, `liwork>=n+6`.
 *                        If `ijob` = 3 or 5, `liwork>=max(2*m*(n-m),n+6)`.
 *                        If `liwork=-1`, then a workspace query is assumed; the
 *                        routine only calculates the optimal size of the `iwork` array,
 *                        returns this value as the first entry of the `iwork` array, and
 *                        no error message related to `liwork` is issued by XERBLA.
 * @param[out]    info
 *                        - `info=0`: Successful exit.
 *                        - `info<0`: If `info=-i`, the i-th argument had an illegal value.
 *                        - `info=1`: Reordering of (A, B) failed because the transformed
 *                          matrix pair (A, B) would be too far from generalized
 *                          Schur form; the problem is very ill-conditioned.
 *                          (A, B) may have been partially reordered.
 *                          If requested, 0 is returned in `dif`, `pl` and `pr`.
 *
 * @par Further Details:
 * @rst
 * STGSEN first collects the selected eigenvalues by computing
 * orthogonal U and W that move them to the top left corner of (A, B).
 * In other words, the selected eigenvalues are the eigenvalues of
 * (A11, B11) in:
 *
 * .. code-block:: text
 *
 *     U**T*(A, B)*W = (A11 A12) (B11 B12) n1
 *                     ( 0  A22),( 0  B22) n2
 *                       n1  n2    n1  n2
 *
 * where N = n1+n2 and U**T means the transpose of U. The first n1 columns
 * of U and W span the specified pair of left and right eigenspaces
 * (deflating subspaces) of (A, B).
 *
 * If (A, B) has been obtained from the generalized real Schur
 * decomposition of a matrix pair (C, D) = Q*(A, B)*Z**T, then the
 * reordered generalized real Schur form of (C, D) is given by
 *
 * .. code-block:: text
 *
 *     (C, D) = (Q*U)*(U**T*(A, B)*W)*(Z*W)**T,
 *
 * and the first n1 columns of Q*U and Z*W span the corresponding
 * deflating subspaces of (C, D) (Q and Z store Q*U and Z*W, resp.).
 *
 * Note that if the selected eigenvalue is sufficiently ill-conditioned,
 * then its value may differ significantly from its value before
 * reordering.
 *
 * The reciprocal condition numbers of the left and right eigenspaces
 * spanned by the first n1 columns of U and W (or Q*U and Z*W) may
 * be returned in ``dif[0:1]``, corresponding to Difu and Difl, resp.
 *
 * The Difu and Difl are defined as:
 *
 * .. code-block:: text
 *
 *     Difu[(A11, B11), (A22, B22)] = sigma-min( Zu )
 *
 * and
 *
 * .. code-block:: text
 *
 *     Difl[(A11, B11), (A22, B22)] = Difu[(A22, B22), (A11, B11)],
 *
 * where sigma-min(Zu) is the smallest singular value of the
 * (2*n1*n2)-by-(2*n1*n2) matrix
 *
 * .. code-block:: text
 *
 *     Zu = [ kron(In2, A11)  -kron(A22**T, In1) ]
 *          [ kron(In2, B11)  -kron(B22**T, In1) ].
 *
 * Here, Inx is the identity matrix of size nx and A22**T is the
 * transpose of A22. kron(X, Y) is the Kronecker product between
 * the matrices X and Y.
 *
 * When ``dif[1]`` is small, small changes in (A, B) can cause large changes
 * in the deflating subspace. An approximate (asymptotic) bound on the
 * maximum angular error in the computed deflating subspaces is
 *
 * .. code-block:: text
 *
 *     EPS * norm((A, B)) / dif[1],
 *
 * where EPS is the machine precision.
 *
 * The reciprocal norm of the projectors on the left and right
 * eigenspaces associated with (A11, B11) may be returned in ``pl`` and ``pr``.
 * They are computed as follows. First we compute L and R so that
 * P*(A, B)*Q is block diagonal, where
 *
 * .. code-block:: text
 *
 *     P = ( I -L ) n1           Q = ( I R ) n1
 *         ( 0  I ) n2    and        ( 0 I ) n2
 *           n1 n2                    n1 n2
 *
 * and (L, R) is the solution to the generalized Sylvester equation
 *
 * .. code-block:: text
 *
 *     A11*R - L*A22 = -A12
 *     B11*R - L*B22 = -B12
 *
 * Then PL = (F-norm(L)**2+1)**(-1/2) and PR = (F-norm(R)**2+1)**(-1/2).
 * An approximate (asymptotic) bound on the average absolute error of
 * the selected eigenvalues is
 *
 * .. code-block:: text
 *
 *     EPS * norm((A, B)) / PL.
 *
 * There are also global error bounds which valid for perturbations up
 * to a certain restriction: A lower bound (x) on the smallest
 * F-norm(E,F) for which an eigenvalue of (A11, B11) may move and
 * coalesce with an eigenvalue of (A22, B22) under perturbation (E,F),
 * (i.e. (A + E, B + F), is
 *
 * .. code-block:: text
 *
 *     x = min(Difu,Difl)/((1/(PL*PL)+1/(PR*PR))**(1/2)+2*max(1/PL,1/PR)).
 *
 * An approximate bound on x can be computed from ``dif[0:1]``, ``pl`` and ``pr``.
 *
 * If y = ( F-norm(E,F) / x) <= 1, the angles between the perturbed
 * (L', R') and unperturbed (L, R) left and right deflating subspaces
 * associated with the selected cluster in the (1,1)-blocks can be
 * bounded as
 *
 * .. code-block:: text
 *
 *     max-angle(L, L') <= arctan( y * PL / (1 - y * (1 - PL * PL)**(1/2))
 *     max-angle(R, R') <= arctan( y * PR / (1 - y * (1 - PR * PR)**(1/2))
 *
 * See LAPACK User's Guide section 4.11 or the following references
 * for more information.
 *
 * Note that if the default method for computing the Frobenius-norm-
 * based estimate DIF is not wanted (see SLATDF), then the parameter
 * ``IDIFJB`` (see below) should be changed from 3 to 4 (routine SLATDF
 * (``ijob=2`` will be used)). See STGSYL for more details.
 * @endrst
 *
 * @par References:
 * @rst
 * [1] B. Kagstrom; A Direct Method for Reordering Eigenvalues in the
 * Generalized Real Schur Form of a Regular Matrix Pair (A, B), in
 * M.S. Moonen et al (eds), Linear Algebra for Large Scale and
 * Real-Time Applications, Kluwer Academic Publ. 1993, pp 195-218.
 * https://doi.org/10.1007/978-94-015-8196-7_11
 *
 * [2] B. Kagstrom and P. Poromaa; Computing Eigenspaces with Specified
 * Eigenvalues of a Regular Matrix Pair (A, B) and Condition
 * Estimation: Theory, Algorithms and Software,
 * Report UMINF - 94.04, Department of Computing Science, Umea
 * University, S-901 87 Umea, Sweden, 1994. Also as LAPACK Working
 * Note 87. To appear in Numerical Algorithms, 1996.
 * https://doi.org/10.1007/BF02142813
 *
 * [3] B. Kagstrom and P. Poromaa, LAPACK-Style Algorithms and Software
 * for Solving the Generalized Sylvester Equation and Estimating the
 * Separation between Regular Matrix Pairs, Report UMINF - 93.23,
 * Department of Computing Science, Umea University, S-901 87 Umea,
 * Sweden, December 1993, Revised April 1994, Also as LAPACK Working
 * Note 75. To appear in ACM Trans. on Math. Software, Vol 22, No 1,
 * 1996.
 * https://doi.org/10.1145/225545.225552
 * @endrst
 */
void stgsen(
    const INT ijob,
    const INT wantq,
    const INT wantz,
    const INT* restrict select,
    const INT n,
    f32* restrict A,
    const INT lda,
    f32* restrict B,
    const INT ldb,
    f32* restrict alphar,
    f32* restrict alphai,
    f32* restrict beta,
    f32* restrict Q,
    const INT ldq,
    f32* restrict Z,
    const INT ldz,
    INT* m,
    f32* pl,
    f32* pr,
    f32* restrict dif,
    f32* restrict work,
    const INT lwork,
    INT* restrict iwork,
    const INT liwork,
    INT* info)
{
    const INT IDIFJB = 3;
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT lquery, pair, swap, wantd, wantd1, wantd2, wantp;
    INT i, ierr, ijb, k, kase, kk, ks, liwmin, lwmin, mn2, n1, n2;
    f32 dscale, dsum, eps, rdscal, smlnum;
    INT isave[3];

    *info = 0;
    lquery = (lwork == -1 || liwork == -1);

    if (ijob < 0 || ijob > 5) {
        *info = -1;
    } else if (n < 0) {
        *info = -5;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -7;
    } else if (ldb < (1 > n ? 1 : n)) {
        *info = -9;
    } else if (ldq < 1 || (wantq && ldq < n)) {
        *info = -14;
    } else if (ldz < 1 || (wantz && ldz < n)) {
        *info = -16;
    }

    if (*info != 0) {
        xerbla("STGSEN", -(*info));
        return;
    }

    eps = slamch("P");
    smlnum = slamch("S") / eps;
    ierr = 0;

    wantp = (ijob == 1 || ijob >= 4);
    wantd1 = (ijob == 2 || ijob == 4);
    wantd2 = (ijob == 3 || ijob == 5);
    wantd = (wantd1 || wantd2);

    /* Set M to the dimension of the specified pair of deflating
       subspaces. */
    *m = 0;
    pair = 0;
    if (!lquery || ijob != 0) {
        for (k = 0; k < n; k++) {
            if (pair) {
                pair = 0;
            } else {
                if (k < n - 1) {
                    if (A[(k + 1) + k * lda] == ZERO) {
                        if (select[k]) {
                            *m = *m + 1;
                        }
                    } else {
                        pair = 1;
                        if (select[k] || select[k + 1]) {
                            *m = *m + 2;
                        }
                    }
                } else {
                    if (select[n - 1]) {
                        *m = *m + 1;
                    }
                }
            }
        }
    }

    if (ijob == 1 || ijob == 2 || ijob == 4) {
        lwmin = 1 > 4 * n + 16 ? 1 : 4 * n + 16;
        lwmin = lwmin > 2 * (*m) * (n - *m) + 1 ? lwmin : 2 * (*m) * (n - *m) + 1;
        liwmin = 1 > n + 6 ? 1 : n + 6;
    } else if (ijob == 3 || ijob == 5) {
        lwmin = 1 > 4 * n + 16 ? 1 : 4 * n + 16;
        lwmin = lwmin > 4 * (*m) * (n - *m) ? lwmin : 4 * (*m) * (n - *m);
        liwmin = 1 > 2 * (*m) * (n - *m) ? 1 : 2 * (*m) * (n - *m);
        liwmin = liwmin > n + 6 ? liwmin : n + 6;
    } else {
        lwmin = 1 > 4 * n + 16 ? 1 : 4 * n + 16;
        liwmin = 1;
    }

    work[0] = sroundup_lwork(lwmin);
    iwork[0] = liwmin;

    if (lwork < lwmin && !lquery) {
        *info = -22;
    } else if (liwork < liwmin && !lquery) {
        *info = -24;
    }

    if (*info != 0) {
        xerbla("STGSEN", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible. */
    if (*m == n || *m == 0) {
        if (wantp) {
            *pl = ONE;
            *pr = ONE;
        }
        if (wantd) {
            dscale = ZERO;
            dsum = ONE;
            for (i = 0; i < n; i++) {
                slassq(n, &A[0 + i * lda], 1, &dscale, &dsum);
                slassq(n, &B[0 + i * ldb], 1, &dscale, &dsum);
            }
            dif[0] = dscale * sqrtf(dsum);
            dif[1] = dif[0];
        }
        goto L60;
    }

    /* Collect the selected blocks at the top-left corner of (A, B). */
    ks = 0;
    pair = 0;
    for (k = 0; k < n; k++) {
        if (pair) {
            pair = 0;
        } else {

            swap = select[k];
            if (k < n - 1) {
                if (A[(k + 1) + k * lda] != ZERO) {
                    pair = 1;
                    swap = (swap || select[k + 1]);
                }
            }

            if (swap) {
                /* Swap the K-th block to position KS.
                   Perform the reordering of diagonal blocks in (A, B)
                   by orthogonal transformation matrices and update
                   Q and Z accordingly (if requested): */
                kk = k;
                if (k != ks) {
                    stgexc(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                           &kk, &ks, work, lwork, &ierr);
                }

                if (ierr > 0) {
                    /* Swap is rejected: exit. */
                    *info = 1;
                    if (wantp) {
                        *pl = ZERO;
                        *pr = ZERO;
                    }
                    if (wantd) {
                        dif[0] = ZERO;
                        dif[1] = ZERO;
                    }
                    goto L60;
                }

                if (pair) {
                    ks = ks + 1;
                }
                ks = ks + 1;
            }
        }
    }
    if (wantp) {

        /* Solve generalized Sylvester equation for R and L
           and compute PL and PR. */
        n1 = *m;
        n2 = n - *m;
        i = n1;
        ijb = 0;
        slacpy("F", n1, n2, &A[0 + i * lda], lda, work, n1);
        slacpy("F", n1, n2, &B[0 + i * ldb], ldb, &work[n1 * n2], n1);
        stgsyl("N", ijb, n1, n2, A, lda, &A[i + i * lda], lda, work, n1,
               B, ldb, &B[i + i * ldb], ldb, &work[n1 * n2], n1,
               &dscale, &dif[0], &work[2 * n1 * n2], lwork - 2 * n1 * n2,
               iwork, &ierr);

        /* Estimate the reciprocal of norms of "projections" onto left
           and right eigenspaces. */
        rdscal = ZERO;
        dsum = ONE;
        slassq(n1 * n2, work, 1, &rdscal, &dsum);
        *pl = rdscal * sqrtf(dsum);
        if (*pl == ZERO) {
            *pl = ONE;
        } else {
            *pl = dscale / (sqrtf(dscale * dscale / (*pl) + (*pl)) * sqrtf(*pl));
        }
        rdscal = ZERO;
        dsum = ONE;
        slassq(n1 * n2, &work[n1 * n2], 1, &rdscal, &dsum);
        *pr = rdscal * sqrtf(dsum);
        if (*pr == ZERO) {
            *pr = ONE;
        } else {
            *pr = dscale / (sqrtf(dscale * dscale / (*pr) + (*pr)) * sqrtf(*pr));
        }
    }

    if (wantd) {

        /* Compute estimates of Difu and Difl. */
        if (wantd1) {
            n1 = *m;
            n2 = n - *m;
            i = n1;
            ijb = IDIFJB;

            /* Frobenius norm-based Difu-estimate. */
            stgsyl("N", ijb, n1, n2, A, lda, &A[i + i * lda], lda, work, n1,
                   B, ldb, &B[i + i * ldb], ldb, &work[n1 * n2], n1,
                   &dscale, &dif[0], &work[2 * n1 * n2], lwork - 2 * n1 * n2,
                   iwork, &ierr);

            /* Frobenius norm-based Difl-estimate. */
            stgsyl("N", ijb, n2, n1, &A[i + i * lda], lda, A, lda, work, n2,
                   &B[i + i * ldb], ldb, B, ldb, &work[n1 * n2], n2,
                   &dscale, &dif[1], &work[2 * n1 * n2], lwork - 2 * n1 * n2,
                   iwork, &ierr);
        } else {

            /* Compute 1-norm-based estimates of Difu and Difl using
               reversed communication with SLACN2. */
            kase = 0;
            n1 = *m;
            n2 = n - *m;
            i = n1;
            ijb = 0;
            mn2 = 2 * n1 * n2;

            /* 1-norm-based estimate of Difu. */
L40:
            slacn2(mn2, &work[mn2], work, iwork, &dif[0], &kase, isave);
            if (kase != 0) {
                if (kase == 1) {
                    /* Solve generalized Sylvester equation. */
                    stgsyl("N", ijb, n1, n2, A, lda, &A[i + i * lda], lda,
                           work, n1, B, ldb, &B[i + i * ldb], ldb,
                           &work[n1 * n2], n1, &dscale, &dif[0],
                           &work[2 * n1 * n2], lwork - 2 * n1 * n2,
                           iwork, &ierr);
                } else {
                    /* Solve the transposed variant. */
                    stgsyl("T", ijb, n1, n2, A, lda, &A[i + i * lda], lda,
                           work, n1, B, ldb, &B[i + i * ldb], ldb,
                           &work[n1 * n2], n1, &dscale, &dif[0],
                           &work[2 * n1 * n2], lwork - 2 * n1 * n2,
                           iwork, &ierr);
                }
                goto L40;
            }
            dif[0] = dscale / dif[0];

            /* 1-norm-based estimate of Difl. */
L50:
            slacn2(mn2, &work[mn2], work, iwork, &dif[1], &kase, isave);
            if (kase != 0) {
                if (kase == 1) {
                    /* Solve generalized Sylvester equation. */
                    stgsyl("N", ijb, n2, n1, &A[i + i * lda], lda, A, lda,
                           work, n2, &B[i + i * ldb], ldb, B, ldb,
                           &work[n1 * n2], n2, &dscale, &dif[1],
                           &work[2 * n1 * n2], lwork - 2 * n1 * n2,
                           iwork, &ierr);
                } else {
                    /* Solve the transposed variant. */
                    stgsyl("T", ijb, n2, n1, &A[i + i * lda], lda, A, lda,
                           work, n2, &B[i + i * ldb], ldb, B, ldb,
                           &work[n1 * n2], n2, &dscale, &dif[1],
                           &work[2 * n1 * n2], lwork - 2 * n1 * n2,
                           iwork, &ierr);
                }
                goto L50;
            }
            dif[1] = dscale / dif[1];

        }
    }

L60:

    /* Compute generalized eigenvalues of reordered pair (A, B) and
       normalize the generalized Schur form. */
    pair = 0;
    for (k = 0; k < n; k++) {
        if (pair) {
            pair = 0;
        } else {

            if (k < n - 1) {
                if (A[(k + 1) + k * lda] != ZERO) {
                    pair = 1;
                }
            }

            if (pair) {

                /* Compute the eigenvalue(s) at position K. */
                work[0] = A[k + k * lda];
                work[1] = A[(k + 1) + k * lda];
                work[2] = A[k + (k + 1) * lda];
                work[3] = A[(k + 1) + (k + 1) * lda];
                work[4] = B[k + k * ldb];
                work[5] = B[(k + 1) + k * ldb];
                work[6] = B[k + (k + 1) * ldb];
                work[7] = B[(k + 1) + (k + 1) * ldb];
                slag2(work, 2, &work[4], 2, smlnum * eps, &beta[k],
                      &beta[k + 1], &alphar[k], &alphar[k + 1], &alphai[k]);
                alphai[k + 1] = -alphai[k];

            } else {

                if (copysignf(ONE, B[k + k * ldb]) < ZERO) {

                    /* If B(K,K) is negative, make it positive */
                    for (i = 0; i < n; i++) {
                        A[k + i * lda] = -A[k + i * lda];
                        B[k + i * ldb] = -B[k + i * ldb];
                        if (wantq) {
                            Q[i + k * ldq] = -Q[i + k * ldq];
                        }
                    }
                }

                alphar[k] = A[k + k * lda];
                alphai[k] = ZERO;
                beta[k] = B[k + k * ldb];

            }
        }
    }

    work[0] = sroundup_lwork(lwmin);
    iwork[0] = liwmin;
}
