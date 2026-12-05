/**
 * @file sgesvj.c
 * @brief SGESVJ computes the SVD of a real M-by-N matrix using Jacobi rotations.
 */

#include "semicolon_lapack_single.h"
#include <math.h>
#include "semicolon_cblas.h"

static const f32 ZERO = 0.0f;
static const f32 HALF = 0.5f;
static const f32 ONE = 1.0f;
static const INT NSWEEP = 30;

/**
 * SGESVJ computes the singular value decomposition (SVD) of a real
 * M-by-N matrix A, where `m>=n`. The SVD of A is written as
 * @rst
 * .. code-block:: text
 *
 *                                       [++]   [xx]   [x0]   [xx]
 *                 A = U * SIGMA * V^t,  [++] = [xx] * [ox] * [xx]
 *                                       [++]   [xx]
 * @endrst
 * where SIGMA is an N-by-N diagonal matrix, U is an M-by-N orthonormal
 * matrix, and V is an N-by-N orthogonal matrix. The diagonal elements
 * of SIGMA are the singular values of A. The columns of U and V are the
 * left and the right singular vectors of A, respectively.
 * SGESVJ can sometimes compute tiny singular values and their singular vectors much
 * more accurately than other SVD routines, see below under Further Details.
 *
 * @param[in]     joba  Specifies the structure of A.
 *                      - `'L'`: The input matrix A is lower triangular;
 *                      - `'U'`: The input matrix A is upper triangular;
 *                      - `'G'`: The input matrix A is general M-by-N matrix, `m>=n`.
 * @param[in]     jobu  Specifies whether to compute the left singular vectors
 *                      (columns of U):
 *                      - `'U'`: The left singular vectors corresponding to the nonzero
 *                        singular values are computed and returned in the leading
 *                        columns of A. See more details in the description of `A`.
 *                        The default numerical orthogonality threshold is set to
 *                        approximately `TOL=CTOL*EPS`, `CTOL=sqrt(m)`, `EPS=SLAMCH('E')`.
 *                      - `'C'`: Analogous to `jobu='U'`, except that user can control the
 *                        level of numerical orthogonality of the computed left
 *                        singular vectors. TOL can be set to `TOL=CTOL*EPS`, where
 *                        CTOL is given on input in the array `work`.
 *                        No CTOL smaller than or equal to ONE is allowed. CTOL greater
 *                        than 1 / EPS is meaningless. The option `'C'`
 *                        can be used if `m*EPS` is satisfactory orthogonality
 *                        of the computed left singular vectors, so `CTOL=m` could
 *                        save few sweeps of Jacobi rotations.
 *                        See the descriptions of `A` and `work[0]`.
 *                      - `'N'`: The matrix U is not computed. However, see the
 *                        description of `A`.
 * @param[in]     jobv  Specifies whether to compute the right singular vectors, that
 *                      is, the matrix V:
 *                      - `'V'`: the matrix V is computed and returned in the array `V`
 *                      - `'A'`: the Jacobi rotations are applied to the MV-by-N
 *                        array `V`. In other words, the right singular vector
 *                        matrix V is not computed explicitly, instead it is
 *                        applied to an MV-by-N matrix initially stored in the
 *                        first `mv` rows of `V`.
 *                      - `'N'`: the matrix V is not computed and the array `V` is not
 *                        referenced
 * @param[in]     m     The number of rows of the input matrix A. `1/SLAMCH('E')>m>=0`.
 * @param[in]     n     The number of columns of the input matrix A.
 *                      `m>=n>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the M-by-N matrix A.
 *                      On exit:
 *                      - If `jobu='U'` or `jobu='C'`:
 *                        - If `info=0`:
 *                          RANKA orthonormal columns of U are returned in the
 *                          leading RANKA columns of the array `A`. Here `RANKA<=n`
 *                          is the number of computed singular values of A that are
 *                          above the underflow threshold `SLAMCH('S')`. The singular
 *                          vectors corresponding to underflowed or zero singular
 *                          values are not computed. The value of RANKA is returned
 *                          in the array `work` as `RANKA=NINT(work[1])`. Also see the
 *                          descriptions of `SVA` and `work`. The computed columns of U
 *                          are mutually numerically orthogonal up to approximately
 *                          `TOL=sqrt(m)*EPS` (default); or `TOL=CTOL*EPS` (`jobu='C'`),
 *                          see the description of `jobu`.
 *                        - If `info>0`:
 *                          the procedure SGESVJ did not converge in the given number
 *                          of iterations (sweeps). In that case, the computed
 *                          columns of U may not be orthogonal up to TOL. The output
 *                          U (stored in `A`), SIGMA (given by the computed singular
 *                          values in `SVA[0:n-1]`) and V is still a decomposition of the
 *                          input matrix A in the sense that the residual
 *                          `||A-SCALE*U*SIGMA*V^T||_2 / ||A||_2` is small.
 *                      - If `jobu='N'`:
 *                        - If `info=0`:
 *                          Note that the left singular vectors are 'for free' in the
 *                          one-sided Jacobi SVD algorithm. However, if only the
 *                          singular values are needed, the level of numerical
 *                          orthogonality of U is not an issue and iterations are
 *                          stopped when the columns of the iterated matrix are
 *                          numerically orthogonal up to approximately `m*EPS`. Thus,
 *                          on exit, `A` contains the columns of U scaled with the
 *                          corresponding singular values.
 *                        - If `info>0`:
 *                          the procedure SGESVJ did not converge in the given number
 *                          of iterations (sweeps).
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    SVA   Array of dimension (`n`).
 *                      On exit:
 *                      - If `info=0`:
 *                        depending on the value `SCALE=work[0]`, we have:
 *                        - If `SCALE=ONE`:
 *                          `SVA[0:n-1]` contains the computed singular values of A.
 *                          During the computation `SVA` contains the Euclidean column
 *                          norms of the iterated matrices in the array `A`.
 *                        - If `SCALE!=ONE`:
 *                          The singular values of A are `SCALE*SVA[0:n-1]`, and this
 *                          factored representation is due to the fact that some of the
 *                          singular values of A might underflow or overflow.
 *                      - If `info>0`:
 *                        the procedure SGESVJ did not converge in the given number of
 *                        iterations (sweeps) and `SCALE*SVA[0:n-1]` may not be accurate.
 * @param[in]     mv    If `jobv='A'`, then the product of Jacobi rotations in SGESVJ
 *                      is applied to the first `mv` rows of `V`. See the description of `jobv`.
 * @param[in,out] V     Array of dimension (`ldv`, `n`).
 *                      - If `jobv='V'`, then `V` contains on exit the N-by-N matrix of
 *                        the right singular vectors;
 *                      - If `jobv='A'`, then `V` contains the product of the computed right
 *                        singular vector matrix and the initial matrix in
 *                        the array `V`.
 *                      - If `jobv='N'`, then `V` is not referenced.
 * @param[in]     ldv   The leading dimension of the array `V`, `ldv>=1`.
 *                      If `jobv='V'`, then `ldv>=max(1,n)`.
 *                      If `jobv='A'`, then `ldv>=max(1,mv)`.
 * @param[in,out] work  Array of dimension (`max(1,lwork)`).
 *                      - On entry:
 *                        If `jobu='C'`:
 *                        `work[0]=CTOL`, where CTOL defines the threshold for convergence.
 *                        The process stops if all columns of A are mutually
 *                        orthogonal up to `CTOL*EPS`, `EPS=SLAMCH('E')`.
 *                        It is required that `CTOL>=ONE`, i.e. it is not
 *                        allowed to force the routine to obtain orthogonality
 *                        below EPS.
 *                      - On exit:
 *                        - `work[0]=SCALE` is the scaling factor such that `SCALE*SVA[0:n-1]`
 *                          are the computed singular values of A.
 *                          (See description of `SVA`.)
 *                        - `work[1]=NINT(work[1])` is the number of the computed nonzero
 *                          singular values.
 *                        - `work[2]=NINT(work[2])` is the number of the computed singular
 *                          values that are larger than the underflow threshold.
 *                        - `work[3]=NINT(work[3])` is the number of sweeps of Jacobi
 *                          rotations needed for numerical convergence.
 *                        - `work[4]=max_{i!=j} |COS(A(:,i),A(:,j))|` in the last sweep.
 *                          This is useful information in cases when SGESVJ did
 *                          not converge, as it can be used to estimate whether
 *                          the output is still useful and for post festum analysis.
 *                        - `work[5]` = the largest absolute value over all sines of the
 *                          Jacobi rotation angles in the last sweep. It can be
 *                          useful for a post festum analysis.
 * @param[in]     lwork The length of the array `work`.
 *                      `lwork>=1`, if `min(m,n)=0`, and `lwork>=max(6,m+n)`, otherwise.
 *                      If on entry `lwork=-1`, then a workspace query is assumed and
 *                      no computation is done; `work[0]` is set to the minimal (and optimal)
 *                      length of `work`.
 * @param[out]    info
 *                      - `info=0`: successful exit.
 *                      - `info<0`: if `info=-i`, then the i-th argument had an illegal value
 *                      - `info>0`: SGESVJ did not converge in the maximal allowed number (30)
 *                        of sweeps. The output may still be useful. See the
 *                        description of `work`.
 *
 * @par Further Details:
 * @rst
 * The orthogonal N-by-N matrix V is obtained as a product of Jacobi plane
 * rotations. The rotations are implemented as fast scaled rotations of
 * Anda and Park [1]. In the case of underflow of the Jacobi angle, a
 * modified Jacobi transformation of Drmac [4] is used. Pivot strategy uses
 * column interchanges of de Rijk [2]. The relative accuracy of the computed
 * singular values and the accuracy of the computed singular vectors (in
 * angle metric) is as guaranteed by the theory of Demmel and Veselic [3].
 * The condition number that determines the accuracy in the full rank case
 * is essentially min_{D=diag} kappa(A*D), where kappa(.) is the
 * spectral condition number. The best performance of this Jacobi SVD
 * procedure is achieved if used in an accelerated version of Drmac and
 * Veselic [5,6], and it is the kernel routine in the SIGMA library [7].
 * Some tuning parameters (marked with [TP]) are available for the
 * implementer.
 *
 * The computational range for the nonzero singular values is the machine
 * number interval ( UNDERFLOW , OVERFLOW ). In extreme cases, even
 * denormalized singular values can be computed with the corresponding
 * gradual loss of accurate digits.
 * @endrst
 *
 * @par References:
 * @rst
 * [1] A. A. Anda and H. Park: Fast plane rotations with dynamic scaling.
 * SIAM J. matrix Anal. Appl., Vol. 15 (1994), pp. 162-174.
 *
 * [2] P. P. M. De Rijk: A one-sided Jacobi algorithm for computing the
 * singular value decomposition on a vector computer.
 * SIAM J. Sci. Stat. Comp., Vol. 10 (1998), pp. 359-371.
 *
 * [3] J. Demmel and K. Veselic: Jacobi method is more accurate than QR.
 *
 * [4] Z. Drmac: Implementation of Jacobi rotations for accurate singular
 * value computation in floating point arithmetic.
 * SIAM J. Sci. Comp., Vol. 18 (1997), pp. 1200-1222.
 *
 * [5] Z. Drmac and K. Veselic: New fast and accurate Jacobi SVD algorithm I.
 * SIAM J. Matrix Anal. Appl. Vol. 35, No. 2 (2008), pp. 1322-1342.
 * LAPACK Working note 169.
 *
 * [6] Z. Drmac and K. Veselic: New fast and accurate Jacobi SVD algorithm II.
 * SIAM J. Matrix Anal. Appl. Vol. 35, No. 2 (2008), pp. 1343-1362.
 * LAPACK Working note 170.
 *
 * [7] Z. Drmac: SIGMA - mathematical software library for accurate SVD, PSV,
 * QSVD, (H,K)-SVD computations.
 * Department of Mathematics, University of Zagreb, 2008.
 * @endrst
 */
void sgesvj(const char* joba, const char* jobu, const char* jobv,
            const INT m, const INT n, f32* restrict A, const INT lda,
            f32* restrict SVA, const INT mv,
            f32* restrict V, const INT ldv,
            f32* restrict work, const INT lwork, INT* info)
{
    INT lsvec, uctol, rsvec, applv, upper, lower, lquery;
    INT minmn, lwmin, mvl = 0;
    INT i, ibr, igl, ir1, p, q, kbl, nbl;
    INT rowskip, lkahead, swband, blskip;
    INT notrot, pskipped, emptsw, iswrot;
    INT ijblsk, jbc, jgl;
    INT n2, n4, n34;
    INT ierr;
    INT rotok, noscale, goscale;
    f32 aapp, aapp0, aapq, aaqq, apoaq, aqoap;
    f32 big, bigtheta, cs, sn, t, temp1, theta, thsign, tbig;
    f32 ctol, epsln, mxaapq, mxsinj, rootbig, rooteps;
    f32 rootsfmin, sfmin, skl, small, tol, roottol;
    f32 fastr[5];

    lsvec = (jobu[0] == 'U' || jobu[0] == 'u');
    uctol = (jobu[0] == 'C' || jobu[0] == 'c');
    rsvec = (jobv[0] == 'V' || jobv[0] == 'v');
    applv = (jobv[0] == 'A' || jobv[0] == 'a');
    upper = (joba[0] == 'U' || joba[0] == 'u');
    lower = (joba[0] == 'L' || joba[0] == 'l');

    minmn = (m < n) ? m : n;
    if (minmn == 0) {
        lwmin = 1;
    } else {
        lwmin = (6 > m + n) ? 6 : m + n;
    }

    lquery = (lwork == -1);
    if (!(upper || lower || joba[0] == 'G' || joba[0] == 'g')) {
        *info = -1;
    } else if (!(lsvec || uctol || jobu[0] == 'N' || jobu[0] == 'n')) {
        *info = -2;
    } else if (!(rsvec || applv || jobv[0] == 'N' || jobv[0] == 'n')) {
        *info = -3;
    } else if (m < 0) {
        *info = -4;
    } else if (n < 0 || n > m) {
        *info = -5;
    } else if (lda < m) {
        *info = -7;
    } else if (mv < 0) {
        *info = -9;
    } else if ((rsvec && ldv < n) || (applv && ldv < mv)) {
        *info = -11;
    } else if (lwork < lwmin && !lquery) {
        *info = -13;
    } else {
        *info = 0;
    }

    if (*info != 0) {
        xerbla("SGESVJ", -(*info));
        return;
    } else if (lquery) {
        work[0] = sroundup_lwork(lwmin);
        return;
    }

    if (minmn == 0) return;

    if (uctol) {
        if (work[0] <= ONE) {
            *info = -12;
            return;
        } else {
            ctol = work[0];
        }
    } else {
        if (lsvec || rsvec || applv) {
            ctol = sqrtf((f32)m);
        } else {
            ctol = (f32)m;
        }
    }

    epsln = slamch("E");
    rooteps = sqrtf(epsln);
    sfmin = slamch("S");
    rootsfmin = sqrtf(sfmin);
    small = sfmin / epsln;
    big = slamch("O");
    rootbig = ONE / rootsfmin;
    bigtheta = ONE / rooteps;

    tol = ctol * epsln;
    roottol = sqrtf(tol);

    if ((f32)m * epsln >= ONE) {
        *info = -4;
        xerbla("SGESVJ", -(*info));
        return;
    }

    if (rsvec) {
        mvl = n;
        slaset("A", mvl, n, ZERO, ONE, V, ldv);
    } else if (applv) {
        mvl = mv;
    }
    rsvec = rsvec || applv;

    skl = ONE / sqrtf((f32)m * (f32)n);
    noscale = 1;
    goscale = 1;

    if (lower) {
        for (p = 0; p < n; p++) {
            aapp = ZERO;
            aaqq = ONE;
            slassq(m - p, &A[p + p * lda], 1, &aapp, &aaqq);
            if (aapp > big) {
                *info = -6;
                xerbla("SGESVJ", -(*info));
                return;
            }
            aaqq = sqrtf(aaqq);
            tbig = big;
            if (aaqq > ONE) tbig = big / aaqq;
            if (aapp < tbig && noscale) {
                SVA[p] = aapp * aaqq;
            } else {
                noscale = 0;
                SVA[p] = aapp * (aaqq * skl);
                if (goscale) {
                    goscale = 0;
                    for (q = 0; q < p; q++) {
                        SVA[q] = SVA[q] * skl;
                    }
                }
            }
        }
    } else if (upper) {
        for (p = 0; p < n; p++) {
            aapp = ZERO;
            aaqq = ONE;
            slassq(p + 1, &A[p * lda], 1, &aapp, &aaqq);
            if (aapp > big) {
                *info = -6;
                xerbla("SGESVJ", -(*info));
                return;
            }
            aaqq = sqrtf(aaqq);
            tbig = big;
            if (aaqq > ONE) tbig = big / aaqq;
            if (aapp < tbig && noscale) {
                SVA[p] = aapp * aaqq;
            } else {
                noscale = 0;
                SVA[p] = aapp * (aaqq * skl);
                if (goscale) {
                    goscale = 0;
                    for (q = 0; q < p; q++) {
                        SVA[q] = SVA[q] * skl;
                    }
                }
            }
        }
    } else {
        for (p = 0; p < n; p++) {
            aapp = ZERO;
            aaqq = ONE;
            slassq(m, &A[p * lda], 1, &aapp, &aaqq);
            if (aapp > big) {
                *info = -6;
                xerbla("SGESVJ", -(*info));
                return;
            }
            aaqq = sqrtf(aaqq);
            tbig = big;
            if (aaqq > ONE) tbig = big / aaqq;
            if (aapp < tbig && noscale) {
                SVA[p] = aapp * aaqq;
            } else {
                noscale = 0;
                SVA[p] = aapp * (aaqq * skl);
                if (goscale) {
                    goscale = 0;
                    for (q = 0; q < p; q++) {
                        SVA[q] = SVA[q] * skl;
                    }
                }
            }
        }
    }

    if (noscale) skl = ONE;

    aapp = ZERO;
    aaqq = big;
    for (p = 0; p < n; p++) {
        if (SVA[p] != ZERO) aaqq = (aaqq < SVA[p]) ? aaqq : SVA[p];
        aapp = (aapp > SVA[p]) ? aapp : SVA[p];
    }

    if (aapp == ZERO) {
        if (lsvec) slaset("G", m, n, ZERO, ONE, A, lda);
        work[0] = ONE;
        work[1] = ZERO;
        work[2] = ZERO;
        work[3] = ZERO;
        work[4] = ZERO;
        work[5] = ZERO;
        return;
    }

    if (n == 1) {
        if (lsvec) slascl("G", 0, 0, SVA[0], skl, m, 1, A, lda, &ierr);
        work[0] = ONE / skl;
        work[1] = (SVA[0] >= sfmin) ? ONE : ZERO;
        work[2] = ZERO;
        work[3] = ZERO;
        work[4] = ZERO;
        work[5] = ZERO;
        return;
    }

    sn = sqrtf(sfmin / epsln);
    temp1 = sqrtf(big / (f32)n);
    if ((aapp <= sn) || (aaqq >= temp1) ||
        ((sn <= aaqq) && (aapp <= temp1))) {
        temp1 = (big < temp1 / aapp) ? big : temp1 / aapp;
    } else if ((aaqq <= sn) && (aapp <= temp1)) {
        temp1 = (sn / aaqq < big / (aapp * sqrtf((f32)n))) ? sn / aaqq : big / (aapp * sqrtf((f32)n));
    } else if ((aaqq >= sn) && (aapp >= temp1)) {
        temp1 = (sn / aaqq > temp1 / aapp) ? sn / aaqq : temp1 / aapp;
    } else if ((aaqq <= sn) && (aapp >= temp1)) {
        temp1 = (sn / aaqq < big / (sqrtf((f32)n) * aapp)) ? sn / aaqq : big / (sqrtf((f32)n) * aapp);
    } else {
        temp1 = ONE;
    }

    if (temp1 != ONE) {
        slascl("G", 0, 0, ONE, temp1, n, 1, SVA, n, &ierr);
    }
    skl = temp1 * skl;
    if (skl != ONE) {
        slascl(joba, 0, 0, ONE, skl, m, n, A, lda, &ierr);
        skl = ONE / skl;
    }

    emptsw = (n / 2) * (n - 1 + n % 2);
    fastr[0] = ZERO;

    for (q = 0; q < n; q++) {
        work[q] = ONE;
    }

    swband = 3;
    kbl = (8 < n) ? 8 : n;
    nbl = n / kbl;
    if (nbl * kbl != n) nbl = nbl + 1;
    blskip = kbl * kbl;
    rowskip = (5 < kbl) ? 5 : kbl;
    lkahead = 1;

    if ((lower || upper) && (n > ((64 > 4 * kbl) ? 64 : 4 * kbl))) {
        n4 = n / 4;
        n2 = n / 2;
        n34 = 3 * n4;
        if (applv) {
            q = 0;
        } else {
            q = 1;
        }

        if (lower) {

            sgsvj0(jobv, m - n34, n - n34, &A[n34 + n34 * lda], lda,
                   &work[n34], &SVA[n34], mvl,
                   &V[n34 * q + n34 * ldv], ldv, epsln, sfmin, tol,
                   2, &work[n], lwork - n, &ierr);

            sgsvj0(jobv, m - n2, n34 - n2, &A[n2 + n2 * lda], lda,
                   &work[n2], &SVA[n2], mvl,
                   &V[n2 * q + n2 * ldv], ldv, epsln, sfmin, tol, 2,
                   &work[n], lwork - n, &ierr);

            sgsvj1(jobv, m - n2, n - n2, n4, &A[n2 + n2 * lda], lda,
                   &work[n2], &SVA[n2], mvl,
                   &V[n2 * q + n2 * ldv], ldv, epsln, sfmin, tol, 1,
                   &work[n], lwork - n, &ierr);

            sgsvj0(jobv, m - n4, n2 - n4, &A[n4 + n4 * lda], lda,
                   &work[n4], &SVA[n4], mvl,
                   &V[n4 * q + n4 * ldv], ldv, epsln, sfmin, tol, 1,
                   &work[n], lwork - n, &ierr);

            sgsvj0(jobv, m, n4, A, lda, work, SVA, mvl, V, ldv,
                   epsln, sfmin, tol, 1, &work[n], lwork - n,
                   &ierr);

            sgsvj1(jobv, m, n2, n4, A, lda, work, SVA, mvl, V,
                   ldv, epsln, sfmin, tol, 1, &work[n],
                   lwork - n, &ierr);

        } else if (upper) {

            sgsvj0(jobv, n4, n4, A, lda, work, SVA, mvl, V,
                   ldv,
                   epsln, sfmin, tol, 2, &work[n], lwork - n,
                   &ierr);

            sgsvj0(jobv, n2, n4, &A[n4 * lda], lda,
                   &work[n4],
                   &SVA[n4], mvl, &V[n4 * q + n4 * ldv], ldv,
                   epsln, sfmin, tol, 1, &work[n], lwork - n,
                   &ierr);

            sgsvj1(jobv, n2, n2, n4, A, lda, work, SVA, mvl, V,
                   ldv, epsln, sfmin, tol, 1, &work[n],
                   lwork - n, &ierr);

            sgsvj0(jobv, n2 + n4, n4, &A[n2 * lda], lda,
                   &work[n2], &SVA[n2], mvl,
                   &V[n2 * q + n2 * ldv], ldv, epsln, sfmin, tol, 1,
                   &work[n], lwork - n, &ierr);

        }
    }

    for (i = 0; i < NSWEEP; i++) {

        mxaapq = ZERO;
        mxsinj = ZERO;
        iswrot = 0;

        notrot = 0;

        for (ibr = 0; ibr < nbl; ibr++) {

            for (ir1 = 0; ir1 <= ((lkahead < nbl - ibr - 1) ? lkahead : nbl - ibr - 1); ir1++) {

                igl = (ibr + ir1) * kbl;

                for (p = igl; p < (((igl + kbl - 1) < (n - 2)) ? (igl + kbl - 1) : (n - 2)) + 1; p++) {

                    q = cblas_isamax(n - p, &SVA[p], 1) + p;
                    if (p != q) {
                        cblas_sswap(m, &A[p * lda], 1, &A[q * lda], 1);
                        if (rsvec) cblas_sswap(mvl, &V[p * ldv], 1, &V[q * ldv], 1);
                        temp1 = SVA[p];
                        SVA[p] = SVA[q];
                        SVA[q] = temp1;
                        temp1 = work[p];
                        work[p] = work[q];
                        work[q] = temp1;
                    }

                    if (ir1 == 0) {
                        if (SVA[p] < rootbig && SVA[p] > rootsfmin) {
                            SVA[p] = cblas_snrm2(m, &A[p * lda], 1) * work[p];
                        } else {
                            temp1 = ZERO;
                            aapp = ONE;
                            slassq(m, &A[p * lda], 1, &temp1, &aapp);
                            SVA[p] = temp1 * sqrtf(aapp) * work[p];
                        }
                        aapp = SVA[p];
                    } else {
                        aapp = SVA[p];
                    }

                    if (aapp > ZERO) {

                        pskipped = 0;

                        for (q = p + 1; q < (((igl + kbl - 1) < (n - 1)) ? (igl + kbl - 1) : (n - 1)) + 1; q++) {

                            aaqq = SVA[q];

                            if (aaqq > ZERO) {

                                aapp0 = aapp;
                                if (aaqq >= ONE) {
                                    rotok = (small * aapp) <= aaqq;
                                    if (aapp < (big / aaqq)) {
                                        aapq = (cblas_sdot(m, &A[p * lda], 1, &A[q * lda], 1)
                                                * work[p] * work[q] / aaqq) / aapp;
                                    } else {
                                        cblas_scopy(m, &A[p * lda], 1, &work[n], 1);
                                        slascl("G", 0, 0, aapp, work[p], m, 1, &work[n], lda, &ierr);
                                        aapq = cblas_sdot(m, &work[n], 1, &A[q * lda], 1) * work[q] / aaqq;
                                    }
                                } else {
                                    rotok = aapp <= (aaqq / small);
                                    if (aapp > (small / aaqq)) {
                                        aapq = (cblas_sdot(m, &A[p * lda], 1, &A[q * lda], 1)
                                                * work[p] * work[q] / aaqq) / aapp;
                                    } else {
                                        cblas_scopy(m, &A[q * lda], 1, &work[n], 1);
                                        slascl("G", 0, 0, aaqq, work[q], m, 1, &work[n], lda, &ierr);
                                        aapq = cblas_sdot(m, &work[n], 1, &A[p * lda], 1) * work[p] / aapp;
                                    }
                                }

                                mxaapq = (mxaapq > fabsf(aapq)) ? mxaapq : fabsf(aapq);

                                if (fabsf(aapq) > tol) {

                                    if (ir1 == 0) {
                                        notrot = 0;
                                        pskipped = 0;
                                        iswrot = iswrot + 1;
                                    }

                                    if (rotok) {

                                        aqoap = aaqq / aapp;
                                        apoaq = aapp / aaqq;
                                        theta = -HALF * fabsf(aqoap - apoaq) / aapq;

                                        if (fabsf(theta) > bigtheta) {

                                            t = HALF / theta;
                                            fastr[2] = t * work[p] / work[q];
                                            fastr[3] = -t * work[q] / work[p];
                                            cblas_srotm(m, &A[p * lda], 1, &A[q * lda], 1, fastr);
                                            if (rsvec) cblas_srotm(mvl, &V[p * ldv], 1, &V[q * ldv], 1, fastr);
                                            SVA[q] = aaqq * sqrtf((ZERO > ONE + t * apoaq * aapq)
                                                ? ZERO : ONE + t * apoaq * aapq);
                                            aapp = aapp * sqrtf((ZERO > ONE - t * aqoap * aapq)
                                                ? ZERO : ONE - t * aqoap * aapq);
                                            mxsinj = (mxsinj > fabsf(t)) ? mxsinj : fabsf(t);

                                        } else {

                                            thsign = -copysignf(ONE, aapq);
                                            t = ONE / (theta + thsign * sqrtf(ONE + theta * theta));
                                            cs = sqrtf(ONE / (ONE + t * t));
                                            sn = t * cs;

                                            mxsinj = (mxsinj > fabsf(sn)) ? mxsinj : fabsf(sn);
                                            SVA[q] = aaqq * sqrtf((ZERO > ONE + t * apoaq * aapq)
                                                ? ZERO : ONE + t * apoaq * aapq);
                                            aapp = aapp * sqrtf((ZERO > ONE - t * aqoap * aapq)
                                                ? ZERO : ONE - t * aqoap * aapq);

                                            apoaq = work[p] / work[q];
                                            aqoap = work[q] / work[p];
                                            if (work[p] >= ONE) {
                                                if (work[q] >= ONE) {
                                                    fastr[2] = t * apoaq;
                                                    fastr[3] = -t * aqoap;
                                                    work[p] = work[p] * cs;
                                                    work[q] = work[q] * cs;
                                                    cblas_srotm(m, &A[p * lda], 1, &A[q * lda], 1, fastr);
                                                    if (rsvec) cblas_srotm(mvl, &V[p * ldv], 1, &V[q * ldv], 1, fastr);
                                                } else {
                                                    cblas_saxpy(m, -t * aqoap, &A[q * lda], 1, &A[p * lda], 1);
                                                    cblas_saxpy(m, cs * sn * apoaq, &A[p * lda], 1, &A[q * lda], 1);
                                                    work[p] = work[p] * cs;
                                                    work[q] = work[q] / cs;
                                                    if (rsvec) {
                                                        cblas_saxpy(mvl, -t * aqoap, &V[q * ldv], 1, &V[p * ldv], 1);
                                                        cblas_saxpy(mvl, cs * sn * apoaq, &V[p * ldv], 1, &V[q * ldv], 1);
                                                    }
                                                }
                                            } else {
                                                if (work[q] >= ONE) {
                                                    cblas_saxpy(m, t * apoaq, &A[p * lda], 1, &A[q * lda], 1);
                                                    cblas_saxpy(m, -cs * sn * aqoap, &A[q * lda], 1, &A[p * lda], 1);
                                                    work[p] = work[p] / cs;
                                                    work[q] = work[q] * cs;
                                                    if (rsvec) {
                                                        cblas_saxpy(mvl, t * apoaq, &V[p * ldv], 1, &V[q * ldv], 1);
                                                        cblas_saxpy(mvl, -cs * sn * aqoap, &V[q * ldv], 1, &V[p * ldv], 1);
                                                    }
                                                } else {
                                                    if (work[p] >= work[q]) {
                                                        cblas_saxpy(m, -t * aqoap, &A[q * lda], 1, &A[p * lda], 1);
                                                        cblas_saxpy(m, cs * sn * apoaq, &A[p * lda], 1, &A[q * lda], 1);
                                                        work[p] = work[p] * cs;
                                                        work[q] = work[q] / cs;
                                                        if (rsvec) {
                                                            cblas_saxpy(mvl, -t * aqoap, &V[q * ldv], 1, &V[p * ldv], 1);
                                                            cblas_saxpy(mvl, cs * sn * apoaq, &V[p * ldv], 1, &V[q * ldv], 1);
                                                        }
                                                    } else {
                                                        cblas_saxpy(m, t * apoaq, &A[p * lda], 1, &A[q * lda], 1);
                                                        cblas_saxpy(m, -cs * sn * aqoap, &A[q * lda], 1, &A[p * lda], 1);
                                                        work[p] = work[p] / cs;
                                                        work[q] = work[q] * cs;
                                                        if (rsvec) {
                                                            cblas_saxpy(mvl, t * apoaq, &V[p * ldv], 1, &V[q * ldv], 1);
                                                            cblas_saxpy(mvl, -cs * sn * aqoap, &V[q * ldv], 1, &V[p * ldv], 1);
                                                        }
                                                    }
                                                }
                                            }
                                        }

                                    } else {
                                        cblas_scopy(m, &A[p * lda], 1, &work[n], 1);
                                        slascl("G", 0, 0, aapp, ONE, m, 1, &work[n], lda, &ierr);
                                        slascl("G", 0, 0, aaqq, ONE, m, 1, &A[q * lda], lda, &ierr);
                                        temp1 = -aapq * work[p] / work[q];
                                        cblas_saxpy(m, temp1, &work[n], 1, &A[q * lda], 1);
                                        slascl("G", 0, 0, ONE, aaqq, m, 1, &A[q * lda], lda, &ierr);
                                        SVA[q] = aaqq * sqrtf((ZERO > ONE - aapq * aapq)
                                            ? ZERO : ONE - aapq * aapq);
                                        mxsinj = (mxsinj > sfmin) ? mxsinj : sfmin;
                                    }

                                    if ((SVA[q] / aaqq) * (SVA[q] / aaqq) <= rooteps) {
                                        if (aaqq < rootbig && aaqq > rootsfmin) {
                                            SVA[q] = cblas_snrm2(m, &A[q * lda], 1) * work[q];
                                        } else {
                                            t = ZERO;
                                            aaqq = ONE;
                                            slassq(m, &A[q * lda], 1, &t, &aaqq);
                                            SVA[q] = t * sqrtf(aaqq) * work[q];
                                        }
                                    }
                                    if ((aapp / aapp0) <= rooteps) {
                                        if (aapp < rootbig && aapp > rootsfmin) {
                                            aapp = cblas_snrm2(m, &A[p * lda], 1) * work[p];
                                        } else {
                                            t = ZERO;
                                            aapp = ONE;
                                            slassq(m, &A[p * lda], 1, &t, &aapp);
                                            aapp = t * sqrtf(aapp) * work[p];
                                        }
                                        SVA[p] = aapp;
                                    }

                                } else {
                                    if (ir1 == 0) notrot++;
                                    pskipped++;
                                }
                            } else {
                                if (ir1 == 0) notrot++;
                                pskipped++;
                            }

                            if (i < swband && pskipped > rowskip) {
                                if (ir1 == 0) aapp = -aapp;
                                notrot = 0;
                                break;
                            }

                        } /* END q-LOOP */

                        SVA[p] = aapp;

                    } else {
                        SVA[p] = aapp;
                        if (ir1 == 0 && aapp == ZERO)
                            notrot += (((igl + kbl - 1) < (n - 1)) ? (igl + kbl - 1) : (n - 1)) - p;
                    }

                } /* end of the p-loop */

            } /* end of ir1-loop */

            igl = ibr * kbl;

            for (jbc = ibr + 1; jbc < nbl; jbc++) {

                jgl = jbc * kbl;

                ijblsk = 0;
                for (p = igl; p < (((igl + kbl - 1) < (n - 1)) ? (igl + kbl - 1) : (n - 1)) + 1; p++) {

                    aapp = SVA[p];
                    if (aapp > ZERO) {

                        pskipped = 0;

                        for (q = jgl; q < (((jgl + kbl - 1) < (n - 1)) ? (jgl + kbl - 1) : (n - 1)) + 1; q++) {

                            aaqq = SVA[q];
                            if (aaqq > ZERO) {
                                aapp0 = aapp;

                                if (aaqq >= ONE) {
                                    if (aapp >= aaqq) {
                                        rotok = (small * aapp) <= aaqq;
                                    } else {
                                        rotok = (small * aaqq) <= aapp;
                                    }
                                    if (aapp < (big / aaqq)) {
                                        aapq = (cblas_sdot(m, &A[p * lda], 1, &A[q * lda], 1)
                                                * work[p] * work[q] / aaqq) / aapp;
                                    } else {
                                        cblas_scopy(m, &A[p * lda], 1, &work[n], 1);
                                        slascl("G", 0, 0, aapp, work[p], m, 1, &work[n], lda, &ierr);
                                        aapq = cblas_sdot(m, &work[n], 1, &A[q * lda], 1) * work[q] / aaqq;
                                    }
                                } else {
                                    if (aapp >= aaqq) {
                                        rotok = aapp <= (aaqq / small);
                                    } else {
                                        rotok = aaqq <= (aapp / small);
                                    }
                                    if (aapp > (small / aaqq)) {
                                        aapq = (cblas_sdot(m, &A[p * lda], 1, &A[q * lda], 1)
                                                * work[p] * work[q] / aaqq) / aapp;
                                    } else {
                                        cblas_scopy(m, &A[q * lda], 1, &work[n], 1);
                                        slascl("G", 0, 0, aaqq, work[q], m, 1, &work[n], lda, &ierr);
                                        aapq = cblas_sdot(m, &work[n], 1, &A[p * lda], 1) * work[p] / aapp;
                                    }
                                }

                                mxaapq = (mxaapq > fabsf(aapq)) ? mxaapq : fabsf(aapq);

                                if (fabsf(aapq) > tol) {
                                    notrot = 0;
                                    pskipped = 0;
                                    iswrot = iswrot + 1;

                                    if (rotok) {

                                        aqoap = aaqq / aapp;
                                        apoaq = aapp / aaqq;
                                        theta = -HALF * fabsf(aqoap - apoaq) / aapq;
                                        if (aaqq > aapp0) theta = -theta;

                                        if (fabsf(theta) > bigtheta) {

                                            t = HALF / theta;
                                            fastr[2] = t * work[p] / work[q];
                                            fastr[3] = -t * work[q] / work[p];
                                            cblas_srotm(m, &A[p * lda], 1, &A[q * lda], 1, fastr);
                                            if (rsvec) cblas_srotm(mvl, &V[p * ldv], 1, &V[q * ldv], 1, fastr);
                                            SVA[q] = aaqq * sqrtf((ZERO > ONE + t * apoaq * aapq)
                                                ? ZERO : ONE + t * apoaq * aapq);
                                            aapp = aapp * sqrtf((ZERO > ONE - t * aqoap * aapq)
                                                ? ZERO : ONE - t * aqoap * aapq);
                                            mxsinj = (mxsinj > fabsf(t)) ? mxsinj : fabsf(t);

                                        } else {

                                            thsign = -copysignf(ONE, aapq);
                                            if (aaqq > aapp0) thsign = -thsign;
                                            t = ONE / (theta + thsign * sqrtf(ONE + theta * theta));
                                            cs = sqrtf(ONE / (ONE + t * t));
                                            sn = t * cs;

                                            mxsinj = (mxsinj > fabsf(sn)) ? mxsinj : fabsf(sn);
                                            SVA[q] = aaqq * sqrtf((ZERO > ONE + t * apoaq * aapq)
                                                ? ZERO : ONE + t * apoaq * aapq);
                                            aapp = aapp * sqrtf((ZERO > ONE - t * aqoap * aapq)
                                                ? ZERO : ONE - t * aqoap * aapq);

                                            apoaq = work[p] / work[q];
                                            aqoap = work[q] / work[p];
                                            if (work[p] >= ONE) {
                                                if (work[q] >= ONE) {
                                                    fastr[2] = t * apoaq;
                                                    fastr[3] = -t * aqoap;
                                                    work[p] = work[p] * cs;
                                                    work[q] = work[q] * cs;
                                                    cblas_srotm(m, &A[p * lda], 1, &A[q * lda], 1, fastr);
                                                    if (rsvec) cblas_srotm(mvl, &V[p * ldv], 1, &V[q * ldv], 1, fastr);
                                                } else {
                                                    cblas_saxpy(m, -t * aqoap, &A[q * lda], 1, &A[p * lda], 1);
                                                    cblas_saxpy(m, cs * sn * apoaq, &A[p * lda], 1, &A[q * lda], 1);
                                                    if (rsvec) {
                                                        cblas_saxpy(mvl, -t * aqoap, &V[q * ldv], 1, &V[p * ldv], 1);
                                                        cblas_saxpy(mvl, cs * sn * apoaq, &V[p * ldv], 1, &V[q * ldv], 1);
                                                    }
                                                    work[p] = work[p] * cs;
                                                    work[q] = work[q] / cs;
                                                }
                                            } else {
                                                if (work[q] >= ONE) {
                                                    cblas_saxpy(m, t * apoaq, &A[p * lda], 1, &A[q * lda], 1);
                                                    cblas_saxpy(m, -cs * sn * aqoap, &A[q * lda], 1, &A[p * lda], 1);
                                                    if (rsvec) {
                                                        cblas_saxpy(mvl, t * apoaq, &V[p * ldv], 1, &V[q * ldv], 1);
                                                        cblas_saxpy(mvl, -cs * sn * aqoap, &V[q * ldv], 1, &V[p * ldv], 1);
                                                    }
                                                    work[p] = work[p] / cs;
                                                    work[q] = work[q] * cs;
                                                } else {
                                                    if (work[p] >= work[q]) {
                                                        cblas_saxpy(m, -t * aqoap, &A[q * lda], 1, &A[p * lda], 1);
                                                        cblas_saxpy(m, cs * sn * apoaq, &A[p * lda], 1, &A[q * lda], 1);
                                                        work[p] = work[p] * cs;
                                                        work[q] = work[q] / cs;
                                                        if (rsvec) {
                                                            cblas_saxpy(mvl, -t * aqoap, &V[q * ldv], 1, &V[p * ldv], 1);
                                                            cblas_saxpy(mvl, cs * sn * apoaq, &V[p * ldv], 1, &V[q * ldv], 1);
                                                        }
                                                    } else {
                                                        cblas_saxpy(m, t * apoaq, &A[p * lda], 1, &A[q * lda], 1);
                                                        cblas_saxpy(m, -cs * sn * aqoap, &A[q * lda], 1, &A[p * lda], 1);
                                                        work[p] = work[p] / cs;
                                                        work[q] = work[q] * cs;
                                                        if (rsvec) {
                                                            cblas_saxpy(mvl, t * apoaq, &V[p * ldv], 1, &V[q * ldv], 1);
                                                            cblas_saxpy(mvl, -cs * sn * aqoap, &V[q * ldv], 1, &V[p * ldv], 1);
                                                        }
                                                    }
                                                }
                                            }
                                        }

                                    } else {
                                        if (aapp > aaqq) {
                                            cblas_scopy(m, &A[p * lda], 1, &work[n], 1);
                                            slascl("G", 0, 0, aapp, ONE, m, 1, &work[n], lda, &ierr);
                                            slascl("G", 0, 0, aaqq, ONE, m, 1, &A[q * lda], lda, &ierr);
                                            temp1 = -aapq * work[p] / work[q];
                                            cblas_saxpy(m, temp1, &work[n], 1, &A[q * lda], 1);
                                            slascl("G", 0, 0, ONE, aaqq, m, 1, &A[q * lda], lda, &ierr);
                                            SVA[q] = aaqq * sqrtf((ZERO > ONE - aapq * aapq)
                                                ? ZERO : ONE - aapq * aapq);
                                            mxsinj = (mxsinj > sfmin) ? mxsinj : sfmin;
                                        } else {
                                            cblas_scopy(m, &A[q * lda], 1, &work[n], 1);
                                            slascl("G", 0, 0, aaqq, ONE, m, 1, &work[n], lda, &ierr);
                                            slascl("G", 0, 0, aapp, ONE, m, 1, &A[p * lda], lda, &ierr);
                                            temp1 = -aapq * work[q] / work[p];
                                            cblas_saxpy(m, temp1, &work[n], 1, &A[p * lda], 1);
                                            slascl("G", 0, 0, ONE, aapp, m, 1, &A[p * lda], lda, &ierr);
                                            SVA[p] = aapp * sqrtf((ZERO > ONE - aapq * aapq)
                                                ? ZERO : ONE - aapq * aapq);
                                            mxsinj = (mxsinj > sfmin) ? mxsinj : sfmin;
                                        }
                                    }

                                    if ((SVA[q] / aaqq) * (SVA[q] / aaqq) <= rooteps) {
                                        if (aaqq < rootbig && aaqq > rootsfmin) {
                                            SVA[q] = cblas_snrm2(m, &A[q * lda], 1) * work[q];
                                        } else {
                                            t = ZERO;
                                            aaqq = ONE;
                                            slassq(m, &A[q * lda], 1, &t, &aaqq);
                                            SVA[q] = t * sqrtf(aaqq) * work[q];
                                        }
                                    }
                                    if ((aapp / aapp0) * (aapp / aapp0) <= rooteps) {
                                        if (aapp < rootbig && aapp > rootsfmin) {
                                            aapp = cblas_snrm2(m, &A[p * lda], 1) * work[p];
                                        } else {
                                            t = ZERO;
                                            aapp = ONE;
                                            slassq(m, &A[p * lda], 1, &t, &aapp);
                                            aapp = t * sqrtf(aapp) * work[p];
                                        }
                                        SVA[p] = aapp;
                                    }

                                } else {
                                    notrot = notrot + 1;
                                    pskipped = pskipped + 1;
                                    ijblsk = ijblsk + 1;
                                }
                            } else {
                                notrot = notrot + 1;
                                pskipped = pskipped + 1;
                                ijblsk = ijblsk + 1;
                            }

                            if (i < swband && ijblsk >= blskip) {
                                SVA[p] = aapp;
                                notrot = 0;
                                goto offdiag_cleanup;
                            }
                            if (i < swband && pskipped > rowskip) {
                                aapp = -aapp;
                                notrot = 0;
                                break;
                            }

                        } /* end of the q-loop */

                        SVA[p] = aapp;

                    } else {

                        if (aapp == ZERO) notrot = notrot +
                            (((jgl + kbl - 1) < (n - 1)) ? (jgl + kbl - 1) : (n - 1)) - jgl + 1;
                        if (aapp < ZERO) notrot = 0;

                    }

                } /* end of the p-loop */

            } /* end of the jbc-loop */

            offdiag_cleanup:
            {
                INT pp;
                for (pp = igl; pp < ((igl + kbl < n) ? igl + kbl : n); pp++) {
                    SVA[pp] = fabsf(SVA[pp]);
                }
            }

        } /* end of the ibr-loop */

        if (SVA[n - 1] < rootbig && SVA[n - 1] > rootsfmin) {
            SVA[n - 1] = cblas_snrm2(m, &A[(n - 1) * lda], 1) * work[n - 1];
        } else {
            t = ZERO;
            aapp = ONE;
            slassq(m, &A[(n - 1) * lda], 1, &t, &aapp);
            SVA[n - 1] = t * sqrtf(aapp) * work[n - 1];
        }

        if ((i + 1 < swband) && ((mxaapq <= roottol) || (iswrot <= n)))
            swband = i + 1;

        if ((i > swband) && (mxaapq < sqrtf((f32)n) * tol)
            && ((f32)n * mxaapq * mxsinj < tol)) {
            break;
        }

        if (notrot >= emptsw) break;

    } /* end i=0:NSWEEP-1 loop */

    if (i >= NSWEEP) {
        *info = NSWEEP - 1;
    } else {
        *info = 0;
    }

    n2 = 0;
    n4 = 0;
    for (p = 0; p < n - 1; p++) {
        q = cblas_isamax(n - p, &SVA[p], 1) + p;
        if (p != q) {
            temp1 = SVA[p];
            SVA[p] = SVA[q];
            SVA[q] = temp1;
            temp1 = work[p];
            work[p] = work[q];
            work[q] = temp1;
            cblas_sswap(m, &A[p * lda], 1, &A[q * lda], 1);
            if (rsvec) cblas_sswap(mvl, &V[p * ldv], 1, &V[q * ldv], 1);
        }
        if (SVA[p] != ZERO) {
            n4 = n4 + 1;
            if (SVA[p] * skl > sfmin) n2 = n2 + 1;
        }
    }
    if (SVA[n - 1] != ZERO) {
        n4 = n4 + 1;
        if (SVA[n - 1] * skl > sfmin) n2 = n2 + 1;
    }

    if (lsvec || uctol) {
        for (p = 0; p < n2; p++) {
            temp1 = ONE;
            if (SVA[p] > ZERO) temp1 = ONE / SVA[p];
            cblas_sscal(m, work[p] * temp1, &A[p * lda], 1);
        }
    }

    if (rsvec) {
        if (applv) {
            for (p = 0; p < n; p++) {
                cblas_sscal(mvl, work[p], &V[p * ldv], 1);
            }
        } else {
            for (p = 0; p < n; p++) {
                temp1 = ONE / cblas_snrm2(mvl, &V[p * ldv], 1);
                cblas_sscal(mvl, temp1, &V[p * ldv], 1);
            }
        }
    }

    noscale = 0;
    if (skl > ONE) {
        if (SVA[0] < (big / skl)) noscale = 1;
    } else if (skl < ONE) {
        if (SVA[((n2 > 1) ? n2 : 1) - 1] > (sfmin / skl)) noscale = 1;
    }
    if (noscale) {
        for (p = 0; p < n; p++) {
            SVA[p] = skl * SVA[p];
        }
        skl = ONE;
    }

    work[0] = skl;
    work[1] = (f32)n4;
    work[2] = (f32)n2;
    work[3] = (f32)(i + 1);
    work[4] = mxaapq;
    work[5] = mxsinj;

    return;
}
