/**
 * @file ctgsen.c
 * @brief CTGSEN reorders the generalized Schur decomposition of a complex matrix pair.
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"

/**
 * CTGSEN reorders the generalized Schur decomposition of a complex
 * matrix pair (A, B) (in terms of a unitary equivalence trans-
 * formation Q**H * (A, B) * Z), so that a selected cluster of eigenvalues
 * appears in the leading diagonal blocks of the pair (A,B). The leading
 * columns of Q and Z form unitary bases of the corresponding left and
 * right eigenspaces (deflating subspaces). (A, B) must be in
 * generalized Schur canonical form, that is, A and B are both upper
 * triangular.
 *
 * CTGSEN also computes the generalized eigenvalues
 * @rst
 * .. code-block:: text
 *
 *     w(j)= alpha[j] / beta[j]
 * @endrst
 * of the reordered matrix pair (A, B).
 *
 * Optionally, the routine computes estimates of reciprocal condition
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
 *                        `select` specifies the eigenvalues in the selected cluster. To
 *                        select an eigenvalue w(j), `select[j]` must be set to
 *                        nonzero.
 * @param[in]     n       The order of the matrices A and B. `n>=0`.
 * @param[in,out] A       Array of dimension (`lda`, `n`).
 *                        On entry, the upper triangular matrix A, in generalized
 *                        Schur canonical form.
 *                        On exit, `A` is overwritten by the reordered matrix A.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in,out] B       Array of dimension (`ldb`, `n`).
 *                        On entry, the upper triangular matrix B, in generalized
 *                        Schur canonical form.
 *                        On exit, `B` is overwritten by the reordered matrix B.
 * @param[in]     ldb     The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[out]    alpha   Array of dimension (`n`).
 * @param[out]    beta    Array of dimension (`n`).
 *                        The diagonal elements of A and B, respectively,
 *                        when the pair (A,B) has been reduced to generalized Schur
 *                        form. `alpha[i]/beta[i]`, i = 0,...,`n-1`, are the generalized
 *                        eigenvalues.
 * @param[in,out] Q       Array of dimension (`ldq`, `n`).
 *                        On entry, if `wantq` is nonzero, `Q` is an `n`-by-`n` matrix.
 *                        On exit, `Q` has been postmultiplied by the left unitary
 *                        transformation matrix which reorder (A, B); The leading `m`
 *                        columns of Q form orthonormal bases for the specified pair of
 *                        left eigenspaces (deflating subspaces).
 *                        If `wantq=0`, `Q` is not referenced.
 * @param[in]     ldq     The leading dimension of the array `Q`. `ldq>=1`.
 *                        If `wantq` is nonzero, `ldq>=n`.
 * @param[in,out] Z       Array of dimension (`ldz`, `n`).
 *                        On entry, if `wantz` is nonzero, `Z` is an `n`-by-`n` matrix.
 *                        On exit, `Z` has been postmultiplied by the left unitary
 *                        transformation matrix which reorder (A, B); The leading `m`
 *                        columns of Z form orthonormal bases for the specified pair of
 *                        left eigenspaces (deflating subspaces).
 *                        If `wantz=0`, `Z` is not referenced.
 * @param[in]     ldz     The leading dimension of the array `Z`. `ldz>=1`.
 *                        If `wantz` is nonzero, `ldz>=n`.
 * @param[out]    m       The dimension of the specified pair of left and right
 *                        eigenspaces, (deflating subspaces) `0<=m<=n`.
 * @param[out]    pl
 * @param[out]    pr      If `ijob` = 1, 4 or 5, `pl`, `pr` are lower bounds on the
 *                        reciprocal of the norm of "projections" onto left and right
 *                        eigenspace with respect to the selected cluster.
 *                        `0 < pl, pr <= 1`.
 *                        If `m=0` or `m=n`, `pl=pr=1`.
 *                        If `ijob` = 0, 2 or 3 `pl`, `pr` are not referenced.
 * @param[out]    dif     Array of dimension (2).
 *                        If `ijob>=2`, `dif[0:1]` store the estimates of Difu and Difl.
 *                        If `ijob` = 2 or 4, `dif[0:1]` are F-norm-based upper bounds on
 *                        Difu and Difl. If `ijob` = 3 or 5, `dif[0:1]` are 1-norm-based
 *                        estimates of Difu and Difl, computed using reversed
 *                        communication with CLACN2.
 *                        If `m=0` or `n`, `dif[0:1]` = F-norm([A, B]).
 *                        If `ijob` = 0 or 1, `dif` is not referenced.
 * @param[out]    work    Array of dimension (`max(1,lwork)`).
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The dimension of the array `work`. `lwork>=1`
 *                        If `ijob` = 1, 2 or 4, `lwork>=2*m*(n-m)+1`
 *                        If `ijob` = 3 or 5, `lwork>=4*m*(n-m)`
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` array, returns
 *                        this value as the first entry of the `work` array, and no error
 *                        message related to `lwork` is issued by XERBLA.
 * @param[out]    iwork   Array of dimension (`max(1,liwork)`).
 *                        On exit, if `info=0`, `iwork[0]` returns the optimal `liwork`.
 * @param[in]     liwork  The dimension of the array `iwork`. `liwork>=1`.
 *                        If `ijob` = 1, 2 or 4, `liwork>=n+2`;
 *                        If `ijob` = 3 or 5, `liwork>=max(n+2,2*m*(n-m))`;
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
 * CTGSEN first collects the selected eigenvalues by computing unitary
 * U and W that move them to the top left corner of (A, B). In other
 * words, the selected eigenvalues are the eigenvalues of (A11, B11) in
 *
 * .. code-block:: text
 *
 *     U**H*(A, B)*W = (A11 A12) (B11 B12) n1
 *                     ( 0  A22),( 0  B22) n2
 *                       n1  n2    n1  n2
 *
 * where N = n1+n2 and U**H means the conjugate transpose of U. The first
 * n1 columns of U and W span the specified pair of left and right
 * eigenspaces (deflating subspaces) of (A, B).
 *
 * If (A, B) has been obtained from the generalized Schur
 * decomposition of a matrix pair (C, D) = Q*(A, B)*Z**H, then the
 * reordered generalized Schur form of (C, D) is given by
 *
 * .. code-block:: text
 *
 *     (C, D) = (Q*U)*(U**H *(A, B)*W)*(Z*W)**H,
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
 *     Zu = [ kron(In2, A11)  -kron(A22**H, In1) ]
 *          [ kron(In2, B11)  -kron(B22**H, In1) ].
 *
 * Here, Inx is the identity matrix of size nx and A22**H is the
 * conjugate transpose of A22. kron(X, Y) is the Kronecker product between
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
 * based estimate DIF is not wanted (see CLATDF), then the parameter
 * ``IDIFJB`` (see below) should be changed from 3 to 4 (routine CLATDF
 * (``ijob=2`` will be used)). See CTGSYL for more details.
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
 * Estimation: Theory, Algorithms and Software, Report
 * UMINF - 94.04, Department of Computing Science, Umea University,
 * S-901 87 Umea, Sweden, 1994. Also as LAPACK Working Note 87.
 * To appear in Numerical Algorithms, 1996.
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
void ctgsen(
    const INT ijob,
    const INT wantq,
    const INT wantz,
    const INT* restrict select,
    const INT n,
    c64* A,
    const INT lda,
    c64* B,
    const INT ldb,
    c64* alpha,
    c64* beta,
    c64* Q,
    const INT ldq,
    c64* Z,
    const INT ldz,
    INT* m,
    f32* pl,
    f32* pr,
    f32* dif,
    c64* work,
    const INT lwork,
    INT* iwork,
    const INT liwork,
    INT* info)
{
    const INT IDIFJB = 3;
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT lquery, swap, wantd, wantd1, wantd2, wantp;
    INT i, ierr, ijb, k, kase, ks, liwmin, lwmin, mn2, n1, n2;
    f32 dscale, dsum, rdscal, safmin;
    c64 temp1, temp2;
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
        *info = -13;
    } else if (ldz < 1 || (wantz && ldz < n)) {
        *info = -15;
    }

    if (*info != 0) {
        xerbla("CTGSEN", -(*info));
        return;
    }

    ierr = 0;

    wantp = (ijob == 1 || ijob >= 4);
    wantd1 = (ijob == 2 || ijob == 4);
    wantd2 = (ijob == 3 || ijob == 5);
    wantd = (wantd1 || wantd2);

    /* Set M to the dimension of the specified pair of deflating
       subspaces. */
    *m = 0;
    if (!lquery || ijob != 0) {
        for (k = 0; k < n; k++) {
            alpha[k] = A[k + k * lda];
            beta[k] = B[k + k * ldb];
            if (k < n - 1) {
                if (select[k])
                    *m = *m + 1;
            } else {
                if (select[n - 1])
                    *m = *m + 1;
            }
        }
    }

    if (ijob == 1 || ijob == 2 || ijob == 4) {
        lwmin = 1 > 2 * (*m) * (n - *m) + 1 ? 1 : 2 * (*m) * (n - *m) + 1;
        liwmin = 1 > n + 2 ? 1 : n + 2;
    } else if (ijob == 3 || ijob == 5) {
        lwmin = 1 > 4 * (*m) * (n - *m) ? 1 : 4 * (*m) * (n - *m);
        INT tmp = 1 > 2 * (*m) * (n - *m) ? 1 : 2 * (*m) * (n - *m);
        liwmin = tmp > n + 2 ? tmp : n + 2;
    } else {
        lwmin = 1;
        liwmin = 1;
    }

    work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
    iwork[0] = liwmin;

    if (lwork < lwmin && !lquery) {
        *info = -21;
    } else if (liwork < liwmin && !lquery) {
        *info = -23;
    }

    if (*info != 0) {
        xerbla("CTGSEN", -(*info));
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
                classq(n, &A[0 + i * lda], 1, &dscale, &dsum);
                classq(n, &B[0 + i * ldb], 1, &dscale, &dsum);
            }
            dif[0] = dscale * sqrtf(dsum);
            dif[1] = dif[0];
        }
        goto L70;
    }

    /* Get machine constant */
    safmin = slamch("S");

    /* Collect the selected blocks at the top-left corner of (A, B). */
    ks = 0;
    for (k = 0; k < n; k++) {
        swap = select[k];
        if (swap) {
            ks = ks + 1;

            /* Swap the K-th block to position KS. Compute unitary Q
               and Z that will swap adjacent diagonal blocks in (A, B). */
            if (k != ks - 1) {
                INT ifst_val = k;
                INT ilst_val = ks - 1;
                ctgexc(wantq, wantz, n, A, lda, B, ldb, Q, ldq,
                       Z, ldz, ifst_val, &ilst_val, &ierr);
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
                goto L70;
            }
        }
    }
    if (wantp) {

        /* Solve generalized Sylvester equation for R and L:
                   A11 * R - L * A22 = A12
                   B11 * R - L * B22 = B12 */
        n1 = *m;
        n2 = n - *m;
        i = n1;
        clacpy("F", n1, n2, &A[0 + i * lda], lda, work, n1);
        clacpy("F", n1, n2, &B[0 + i * ldb], ldb, &work[n1 * n2], n1);
        ijb = 0;
        ctgsyl("N", ijb, n1, n2, A, lda, &A[i + i * lda], lda, work, n1,
               B, ldb, &B[i + i * ldb], ldb, &work[n1 * n2], n1,
               &dscale, &dif[0], &work[n1 * n2 * 2],
               lwork - 2 * n1 * n2, iwork, &ierr);

        /* Estimate the reciprocal of norms of "projections" onto
           left and right eigenspaces */
        rdscal = ZERO;
        dsum = ONE;
        classq(n1 * n2, work, 1, &rdscal, &dsum);
        *pl = rdscal * sqrtf(dsum);
        if (*pl == ZERO) {
            *pl = ONE;
        } else {
            *pl = dscale / (sqrtf(dscale * dscale / (*pl) + (*pl)) * sqrtf(*pl));
        }
        rdscal = ZERO;
        dsum = ONE;
        classq(n1 * n2, &work[n1 * n2], 1, &rdscal, &dsum);
        *pr = rdscal * sqrtf(dsum);
        if (*pr == ZERO) {
            *pr = ONE;
        } else {
            *pr = dscale / (sqrtf(dscale * dscale / (*pr) + (*pr)) * sqrtf(*pr));
        }
    }
    if (wantd) {

        /* Compute estimates Difu and Difl. */
        if (wantd1) {
            n1 = *m;
            n2 = n - *m;
            i = n1;
            ijb = IDIFJB;

            /* Frobenius norm-based Difu estimate. */
            ctgsyl("N", ijb, n1, n2, A, lda, &A[i + i * lda], lda,
                   work, n1, B, ldb, &B[i + i * ldb], ldb, &work[n1 * n2],
                   n1, &dscale, &dif[0], &work[n1 * n2 * 2],
                   lwork - 2 * n1 * n2, iwork, &ierr);

            /* Frobenius norm-based Difl estimate. */
            ctgsyl("N", ijb, n2, n1, &A[i + i * lda], lda, A, lda,
                   work, n2, &B[i + i * ldb], ldb, B, ldb, &work[n1 * n2],
                   n2, &dscale, &dif[1], &work[n1 * n2 * 2],
                   lwork - 2 * n1 * n2, iwork, &ierr);
        } else {

            /* Compute 1-norm-based estimates of Difu and Difl using
               reversed communication with CLACN2. In each step a
               generalized Sylvester equation or a transposed variant
               is solved. */
            kase = 0;
            n1 = *m;
            n2 = n - *m;
            i = n1;
            ijb = 0;
            mn2 = 2 * n1 * n2;

            /* 1-norm-based estimate of Difu. */
L40:
            clacn2(mn2, &work[mn2], work, &dif[0], &kase, isave);
            if (kase != 0) {
                if (kase == 1) {
                    /* Solve generalized Sylvester equation */
                    ctgsyl("N", ijb, n1, n2, A, lda, &A[i + i * lda], lda,
                           work, n1, B, ldb, &B[i + i * ldb], ldb,
                           &work[n1 * n2], n1, &dscale, &dif[0],
                           &work[2 * n1 * n2], lwork - 2 * n1 * n2,
                           iwork, &ierr);
                } else {
                    /* Solve the transposed variant. */
                    ctgsyl("C", ijb, n1, n2, A, lda, &A[i + i * lda], lda,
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
            clacn2(mn2, &work[mn2], work, &dif[1], &kase, isave);
            if (kase != 0) {
                if (kase == 1) {
                    /* Solve generalized Sylvester equation */
                    ctgsyl("N", ijb, n2, n1, &A[i + i * lda], lda, A, lda,
                           work, n2, &B[i + i * ldb], ldb, B, ldb,
                           &work[n1 * n2], n2, &dscale, &dif[1],
                           &work[2 * n1 * n2], lwork - 2 * n1 * n2,
                           iwork, &ierr);
                } else {
                    /* Solve the transposed variant. */
                    ctgsyl("C", ijb, n2, n1, &A[i + i * lda], lda, A, lda,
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

    /* If B(K,K) is complex, make it real and positive (normalization
       of the generalized Schur form) and Store the generalized
       eigenvalues of reordered pair (A, B) */
    for (k = 0; k < n; k++) {
        dscale = cabsf(B[k + k * ldb]);
        if (dscale > safmin) {
            temp1 = conjf(B[k + k * ldb] / dscale);
            temp2 = B[k + k * ldb] / dscale;
            B[k + k * ldb] = CMPLXF(dscale, 0.0f);
            cblas_cscal(n - k - 1, &temp1, &B[k + (k + 1) * ldb], ldb);
            cblas_cscal(n - k, &temp1, &A[k + k * lda], lda);
            if (wantq)
                cblas_cscal(n, &temp2, &Q[0 + k * ldq], 1);
        } else {
            B[k + k * ldb] = CMPLXF(ZERO, ZERO);
        }

        alpha[k] = A[k + k * lda];
        beta[k] = B[k + k * ldb];
    }

L70:

    work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
    iwork[0] = liwmin;
}
