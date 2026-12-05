/**
 * @file zgedmdq.c
 * @brief ZGEDMDQ computes the Dynamic Mode Decomposition (DMD) for a pair of
 *        data snapshot matrices, using a QR factorization based compression.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>

static const f64 ZERO = 0.0;
static const f64 ONE = 1.0;
static const c128 CZERO = CMPLX(0.0, 0.0);

/** @cond */
static inline INT imax2(INT a, INT b) { return (a > b) ? a : b; }
static inline INT imin2(INT a, INT b) { return (a < b) ? a : b; }
/** @endcond */

/**
 * ZGEDMDQ computes the Dynamic Mode Decomposition (DMD) for
 * a pair of data snapshot matrices, using a QR factorization
 * based compression of the data. For the input matrices
 * X and Y such that `Y = A*X` with an unaccessible matrix
 * A, ZGEDMDQ computes a certain number of Ritz pairs of A using
 * the standard Rayleigh-Ritz extraction from a subspace of
 * range(X) that is determined using the leading left singular
 * vectors of X. Optionally, ZGEDMDQ returns the residuals
 * of the computed Ritz pairs, the information needed for
 * a refinement of the Ritz vectors, or the eigenvectors of
 * the Exact DMD.
 *
 * For further details see the references listed
 * below. For more details of the implementation see [3].
 *
 * @param[in]     jobs   Determines whether the initial data snapshots are scaled
 *                       by a diagonal matrix. The data snapshots are the columns
 *                       of F. The leading `n-1` columns of F are denoted X and the
 *                       trailing `n-1` columns are denoted Y.
 *                       - `'S'`: The data snapshots matrices X and Y are multiplied
 *                         with a diagonal matrix D so that X*D has unit
 *                         nonzero columns (in the Euclidean 2-norm)
 *                       - `'C'`: The snapshots are scaled as with the `'S'` option.
 *                         If it is found that an i-th column of X is zero
 *                         vector and the corresponding i-th column of Y is
 *                         non-zero, then the i-th column of Y is set to
 *                         zero and a warning flag is raised.
 *                       - `'Y'`: The data snapshots matrices X and Y are multiplied
 *                         by a diagonal matrix D so that Y*D has unit
 *                         nonzero columns (in the Euclidean 2-norm)
 *                       - `'N'`: No data scaling.
 * @param[in]     jobz   Determines whether the eigenvectors (Koopman modes) will
 *                       be computed.
 *                       - `'V'`: The eigenvectors (Koopman modes) will be computed
 *                         and returned in the matrix `Z`.
 *                         See the description of `Z`.
 *                       - `'F'`: The eigenvectors (Koopman modes) will be returned
 *                         in factored form as the product Z*V, where Z
 *                         is orthonormal and V contains the eigenvectors
 *                         of the corresponding Rayleigh quotient.
 *                         See the descriptions of `F`, `V`, `Z`.
 *                       - `'Q'`: The eigenvectors (Koopman modes) will be returned
 *                         in factored form as the product Q*Z, where Z
 *                         contains the eigenvectors of the compression of the
 *                         underlying discretized operator onto the span of
 *                         the data snapshots. See the descriptions of `F`, `V`, `Z`.
 *                         Q is from the initial QR factorization.
 *                       - `'N'`: The eigenvectors are not computed.
 * @param[in]     jobr   Determines whether to compute the residuals.
 *                       - `'R'`: The residuals for the computed eigenpairs will
 *                         be computed and stored in the array `res`.
 *                         See the description of `res`.
 *                         For this option to be legal, `jobz` must be `'V'`.
 *                       - `'N'`: The residuals are not computed.
 * @param[in]     jobq   Specifies whether to explicitly compute and return the
 *                       unitary matrix from the QR factorization.
 *                       - `'Q'`: The matrix Q of the QR factorization of the data
 *                         snapshot matrix is computed and stored in the
 *                         array `F`. See the description of `F`.
 *                       - `'N'`: The matrix Q is not explicitly computed.
 * @param[in]     jobt   Specifies whether to return the upper triangular factor
 *                       from the QR factorization.
 *                       - `'R'`: The matrix R of the QR factorization of the data
 *                         snapshot matrix F is returned in the array `Y`.
 *                         See the description of `Y`.
 *                       - `'N'`: The matrix R is not returned.
 * @param[in]     jobf   Specifies whether to store information needed for post-
 *                       processing (e.g. computing refined Ritz vectors)
 *                       - `'R'`: The matrix needed for the refinement of the Ritz
 *                         vectors is computed and stored in the array `B`.
 *                         See the description of `B`.
 *                       - `'E'`: The unscaled eigenvectors of the Exact DMD are
 *                         computed and returned in the array `B`. See the
 *                         description of `B`.
 *                       - `'N'`: No eigenvector refinement data is computed.
 *                       .
 *                       To be useful on exit, this option needs `jobq='Q'`.
 * @param[in]     whtsvd `whtsvd` in { 1, 2, 3, 4 }.
 *                       Allows for a selection of the SVD algorithm from the
 *                       LAPACK library.
 *                       - 1: ZGESVD (the QR SVD algorithm)
 *                       - 2: ZGESDD (the Divide and Conquer algorithm; if enough
 *                         workspace available, this is the fastest option)
 *                       - 3: ZGESVDQ (the preconditioned QR SVD; this and 4
 *                         are the most accurate options)
 *                       - 4: ZGEJSV (the preconditioned Jacobi SVD; this and 3
 *                         are the most accurate options)
 *                       .
 *                       For the four methods above, a significant difference in
 *                       the accuracy of small singular values is possible if
 *                       the snapshots vary in norm so that X is severely
 *                       ill-conditioned. If small (smaller than EPS*||X||)
 *                       singular values are of interest and `jobs='N'`, then
 *                       the options (3, 4) give the most accurate results, where
 *                       the option 4 is slightly better and with stronger
 *                       theoretical background.
 *                       If `jobs='S'`, i.e. the columns of X will be normalized,
 *                       then all methods give nearly equally accurate results.
 * @param[in]     m      `m>=0`.
 *                       The state space dimension (the number of rows of F).
 * @param[in]     n      `0<=n<=m+1`.
 *                       The number of data snapshots from a single trajectory,
 *                       taken at equidistant discrete times. This is the
 *                       number of columns of F.
 * @param[in,out] F      Array of dimension (`ldf`, `n`).
 *                       On entry,
 *                       the columns of `F` are the sequence of data snapshots
 *                       from a single trajectory, taken at equidistant discrete
 *                       times. It is assumed that the column norms of F are
 *                       in the range of the normalized floating point numbers.
 *                       On exit,
 *                       if `jobq='Q'`, the array `F` contains the unitary
 *                       matrix/factor of the QR factorization of the initial
 *                       data snapshots matrix F. See the description of `jobq`.
 *                       If `jobq='N'`, the entries in `F` strictly below the main
 *                       diagonal contain, column-wise, the information on the
 *                       Householder vectors, as returned by ZGEQRF. The
 *                       remaining information to restore the unitary matrix
 *                       of the initial QR factorization is stored in
 *                       `zwork[0:min(m,n)-1]`. See the description of `zwork`.
 * @param[in]     ldf    `ldf>=m`.
 *                       The leading dimension of the array `F`.
 * @param[in,out] X      Array of dimension (`ldx`, `n-1`).
 *                       `X` is used as workspace to hold representations of the
 *                       leading `n-1` snapshots in the orthonormal basis computed
 *                       in the QR factorization of F.
 *                       On exit, the leading `k` columns of `X` contain the leading
 *                       `k` left singular vectors of the above described content
 *                       of X. To lift them to the space of the left singular
 *                       vectors `U[:,0:k-1]` of the input data, pre-multiply with the
 *                       Q factor from the initial QR factorization.
 *                       See the descriptions of `F`, `k`, `V` and `Z`.
 * @param[in]     ldx    `ldx>=min(m,n)`.
 *                       The leading dimension of the array `X`.
 * @param[in,out] Y      Array of dimension (`ldy`, `n`).
 *                       `Y` is used as workspace to hold representations of the
 *                       trailing `n-1` snapshots in the orthonormal basis computed
 *                       in the QR factorization of F.
 *                       On exit,
 *                       if `jobt='R'`, `Y` contains the `min(m,n)`-by-`n` upper
 *                       triangular factor from the QR factorization of the data
 *                       snapshot matrix F.
 * @param[in]     ldy    `ldy>=min(m,n)`.
 *                       The leading dimension of the array `Y`.
 * @param[in]     nrnk   Determines the mode how to compute the numerical rank,
 *                       i.e. how to truncate small singular values of the input
 *                       matrix X. On input, if
 *                       - `nrnk=-1`: i-th singular value sigma(i) is truncated
 *                         if sigma(i) <= `tol`*sigma(1)
 *                         This option is recommended.
 *                       - `nrnk=-2`: i-th singular value sigma(i) is truncated
 *                         if sigma(i) <= `tol`*sigma(i-1)
 *                         This option is included for R&D purposes.
 *                         It requires highly accurate SVD, which
 *                         may not be feasible.
 *                       .
 *                       The numerical rank can be enforced by using positive
 *                       value of `nrnk` as follows:
 *                       - `0<nrnk<=n-1`: at most `nrnk` largest singular values
 *                         will be used. If the number of the computed nonzero
 *                         singular values is less than `nrnk`, then only those
 *                         nonzero values will be used and the actually used
 *                         dimension is less than `nrnk`. The actual number of
 *                         the nonzero singular values is returned in the variable
 *                         `k`. See the description of `k`.
 * @param[in]     tol    `0<=tol<1`.
 *                       The tolerance for truncating small singular values.
 *                       See the description of `nrnk`.
 * @param[out]    k      `0<=k<=n`.
 *                       The dimension of the SVD/POD basis for the leading `n-1`
 *                       data snapshots (columns of F) and the number of the
 *                       computed Ritz pairs. The value of `k` is determined
 *                       according to the rule set by the parameters `nrnk` and
 *                       `tol`. See the descriptions of `nrnk` and `tol`.
 * @param[out]    eigs   Array of dimension (`n-1`).
 *                       The leading `k` (`k<=n-1`) entries of `eigs` contain
 *                       the computed eigenvalues (Ritz values).
 *                       See the descriptions of `k`, and `Z`.
 * @param[out]    Z      Array of dimension (`ldz`, `n-1`).
 *                       If `jobz='V'` then `Z` contains the Ritz vectors. `Z[:,i]`
 *                       is an eigenvector of Ritz value i; `||Z[:,i]||_2=1`.
 *                       If `jobz='F'`, then the `Z[:,i]`'s are given implicitly as
 *                       Z*V, where `Z` contains orthonormal matrix (the product of
 *                       Q from the initial QR factorization and the SVD/POD_basis
 *                       returned by ZGEDMD in `X`) and the second factor (the
 *                       eigenvectors of the Rayleigh quotient) is in the array `V`,
 *                       as returned by ZGEDMD. That is, `X[:,0:k-1]*V[:,i]`
 *                       is an eigenvector corresponding to `eigs[i]`. The columns
 *                       of `V[0:k-1,0:k-1]` are the computed eigenvectors of the
 *                       `k`-by-`k` Rayleigh quotient.
 *                       See the descriptions of `eigs`, `X` and `V`.
 * @param[in]     ldz    `ldz>=m`.
 *                       The leading dimension of the array `Z`.
 * @param[out]    res    Array of dimension (`n-1`).
 *                       `res[0:k-1]` contains the residuals for the `k` computed
 *                       Ritz pairs,
 *                       `res[i] = || A * Z[:,i] - eigs[i]*Z[:,i])||_2`.
 *                       See the description of `eigs` and `Z`.
 * @param[out]    B      Array of dimension (`ldb`, `n-1`).
 *                       If `jobf='R'`, `B[0:min(m,n)-1,0:k-1]` contains `A*U[:,0:k-1]`, and
 *                       can be used for computing the refined vectors; see further
 *                       details in the provided references.
 *                       If `jobf='E'`, `B[0:min(m,n)-1,0:k-1]` contains
 *                       `A*U[:,0:k-1]*V[0:k-1,0:k-1]`, which are the vectors from the
 *                       Exact DMD, up to scaling by the inverse eigenvalues.
 *                       In both cases, the content of `B` can be lifted to the
 *                       original dimension of the input data by pre-multiplying
 *                       with the Q factor from the initial QR factorization.
 *                       Here A denotes a compression of the underlying operator.
 *                       See the descriptions of `F` and `X`.
 *                       If `jobf='N'`, then `B` is not referenced.
 * @param[in]     ldb    `ldb>=min(m,n)`.
 *                       The leading dimension of the array `B`.
 * @param[out]    V      Array of dimension (`ldv`, `n-1`).
 *                       On exit, `V[0:k-1,0:k-1]` contains the `k` eigenvectors of
 *                       the Rayleigh quotient. The Ritz vectors
 *                       (returned in `Z`) are the product of Q from the initial QR
 *                       factorization (see the description of `F`) X (see the
 *                       description of `X`) and V.
 * @param[in]     ldv    `ldv>=n-1`.
 *                       The leading dimension of the array `V`.
 * @param[out]    S      Array of dimension (`lds`, `n-1`).
 *                       The array `S[0:k-1,0:k-1]` is used for the matrix Rayleigh
 *                       quotient. This content is overwritten during
 *                       the eigenvalue decomposition by ZGEEV.
 *                       See the description of `k`.
 * @param[in]     lds    `lds>=n-1`.
 *                       The leading dimension of the array `S`.
 * @param[out]    zwork  Array of dimension (`lzwork`).
 *                       On exit,
 *                       `zwork[0:min(m,n)-1]` contains the scalar factors of the
 *                       elementary reflectors as returned by ZGEQRF of the
 *                       `m`-by-`n` input matrix F.
 *                       If the call to ZGEDMDQ is only workspace query, then
 *                       `zwork[0]` contains the minimal complex workspace length and
 *                       `zwork[1]` is the optimal complex workspace length.
 *                       Hence, the length of `zwork` is at least 2.
 *                       See the description of `lzwork`.
 * @param[in]     lzwork The minimal length of the workspace vector `zwork`.
 *                       `lzwork` is calculated as follows:
 *                       @rst
 *                       .. code-block:: text
 *
 *                           Let MLWQR  = n (minimal workspace for ZGEQRF[m,n])
 *                               MLWDMD = minimal workspace for ZGEDMD (see the
 *                                        description of lzwork in ZGEDMD)
 *                               MLWMQR = n (minimal workspace for
 *                                          ZUNMQR['L','N',m,n,n])
 *                               MLWGQR = n (minimal workspace for ZUNGQR[m,n,n])
 *                               MINMN  = min(m,n)
 *                           Then
 *                           lzwork = max(2, min(m,n)+MLWQR, MINMN+MLWDMD)
 *                           is further updated as follows:
 *                              if   jobz == 'V' or jobz == 'F' THEN
 *                                   lzwork = max(lzwork, MINMN+MLWMQR)
 *                              if   jobq == 'Q' THEN
 *                                   lzwork = max(lzwork, MINMN+MLWGQR)
 *                       @endrst
 * @param[out]    work   Array of dimension (`lwork`).
 *                       On exit,
 *                       `work[0:n-2]` contains the singular values of
 *                       the input submatrix `F[0:m-1,0:n-2]`.
 *                       If the call to ZGEDMDQ is only workspace query, then
 *                       `work[0]` contains the minimal workspace length and
 *                       `work[1]` is the optimal workspace length. Hence, the
 *                       length of `work` is at least 2.
 *                       See the description of `lwork`.
 * @param[in]     lwork  The minimal length of the workspace vector `work`.
 *                       `lwork` is the same as in ZGEDMD, because in ZGEDMDQ
 *                       only ZGEDMD requires real workspace for snapshots
 *                       of dimensions `min(m,n)`-by-(`n-1`).
 *                       If on entry `lwork=-1`, then a workspace query is
 *                       assumed and the procedure only computes the minimal
 *                       and the optimal workspace length for `work`.
 * @param[out]    iwork  Array of dimension (`liwork`).
 *                       Workspace that is required only if `whtsvd` equals
 *                       2, 3 or 4. (See the description of `whtsvd`).
 *                       If on entry `lzwork=-1`, `lwork=-1` or `liwork=-1`, then the
 *                       minimal length of `iwork` is computed and returned in
 *                       `iwork[0]`. See the description of `liwork`.
 * @param[in]     liwork The minimal length of the workspace vector `iwork`.
 *                       If `whtsvd=1`, then only `iwork[0]` is used; `liwork>=1`.
 *                       Let M1=`min(m,n)`, N1=`n-1`. Then
 *                       - If `whtsvd=2`, then `liwork>=max(1,8*min(M1,N1))`
 *                       - If `whtsvd=3`, then `liwork>=max(1,M1+N1-1)`
 *                       - If `whtsvd=4`, then `liwork>=max(3,M1+3*N1)`
 *                       .
 *                       If on entry `liwork=-1`, then a workspace query is
 *                       assumed and the procedure only computes the minimal
 *                       and the optimal workspace lengths for both `work` and
 *                       `iwork`. See the descriptions of `work` and `iwork`.
 * @param[out]    info
 *                       - `info<0`: if `info=-i`, the i-th argument had an
 *                         illegal value
 *                       - `info=0`: Successful return.
 *                       - `info=1`: Void input. Quick exit (`m=0`, `n=0` or `n=1`).
 *                       - `info=2`: The SVD computation of X did not converge.
 *                         Suggestion: Check the input data and/or
 *                         repeat with different `whtsvd`.
 *                       - `info=3`: The computation of the eigenvalues did not
 *                         converge.
 *                       - `info=4`: If data scaling was requested on input and
 *                         the procedure found inconsistency in the data
 *                         such that for some column index i,
 *                         `X[:,i]=0` but `Y[:,i]!=0`, then `Y[:,i]` is set
 *                         to zero if `jobs='C'`. The computation proceeds
 *                         with original or modified data and warning
 *                         flag is set with `info=4`.
 *
 * @par References:
 * @rst
 * [1] P. Schmid: Dynamic mode decomposition of numerical
 * and experimental data,
 * Journal of Fluid Mechanics 656, 5-28, 2010.
 *
 * [2] Z. Drmac, I. Mezic, R. Mohr: Data driven modal
 * decompositions: analysis and enhancements,
 * SIAM J. on Sci. Comp. 40 (4), A2253-A2285, 2018.
 *
 * [3] Z. Drmac: A LAPACK implementation of the Dynamic
 * Mode Decomposition I. Technical report. AIMDyn Inc.
 * and LAPACK Working Note 298.
 *
 * [4] J. Tu, C. W. Rowley, D. M. Luchtenburg, S. L.
 * Brunton, N. Kutz: On Dynamic Mode Decomposition:
 * Theory and Applications, Journal of Computational
 * Dynamics 1(2), 391-421, 2014.
 * @endrst
 */
void zgedmdq(const char* jobs, const char* jobz, const char* jobr,
             const char* jobq, const char* jobt, const char* jobf,
             const INT whtsvd, const INT m, const INT n, c128* restrict F,
             const INT ldf, c128* restrict X, const INT ldx, c128* restrict Y,
             const INT ldy, const INT nrnk, const f64 tol, INT* k,
             c128* restrict eigs, c128* restrict Z, const INT ldz,
             f64* restrict res, c128* restrict B, const INT ldb,
             c128* restrict V, const INT ldv, c128* restrict S, const INT lds,
             c128* restrict zwork, const INT lzwork, f64* restrict work,
             const INT lwork, INT* restrict iwork, const INT liwork, INT* info)
{
    INT iminwr, info1, minmn, mlrwrk, mlwdmd, mlwgqr, mlwmqr, mlwork, mlwqr,
        olwdmd, olwgqr, olwmqr, olwork, olwqr;
    INT lquery, sccolx, sccoly, wantq, wnttrf, wntres, wntvec, wntvcf,
        wntvcq, wntref, wntex;
    const char* jobvl;

    info1 = 0;
    iminwr = 0;
    olwork = 0;

    /* Test the input arguments */
    wntres = (jobr[0] == 'R' || jobr[0] == 'r');
    sccolx = (jobs[0] == 'S' || jobs[0] == 's' || jobs[0] == 'C' || jobs[0] == 'c');
    sccoly = (jobs[0] == 'Y' || jobs[0] == 'y');
    wntvec = (jobz[0] == 'V' || jobz[0] == 'v');
    wntvcf = (jobz[0] == 'F' || jobz[0] == 'f');
    wntvcq = (jobz[0] == 'Q' || jobz[0] == 'q');
    wntref = (jobf[0] == 'R' || jobf[0] == 'r');
    wntex  = (jobf[0] == 'E' || jobf[0] == 'e');
    wantq  = (jobq[0] == 'Q' || jobq[0] == 'q');
    wnttrf = (jobt[0] == 'R' || jobt[0] == 'r');
    minmn  = imin2(m, n);
    *info = 0;
    lquery = ((lzwork == -1) || (lwork == -1) || (liwork == -1));

    if (!(sccolx || sccoly || (jobs[0] == 'N' || jobs[0] == 'n'))) {
        *info = -1;
    } else if (!(wntvec || wntvcf || wntvcq || (jobz[0] == 'N' || jobz[0] == 'n'))) {
        *info = -2;
    } else if (!(wntres || (jobr[0] == 'N' || jobr[0] == 'n'))
               || (wntres && (jobz[0] == 'N' || jobz[0] == 'n'))) {
        *info = -3;
    } else if (!(wantq || (jobq[0] == 'N' || jobq[0] == 'n'))) {
        *info = -4;
    } else if (!(wnttrf || (jobt[0] == 'N' || jobt[0] == 'n'))) {
        *info = -5;
    } else if (!(wntref || wntex || (jobf[0] == 'N' || jobf[0] == 'n'))) {
        *info = -6;
    } else if (!((whtsvd == 1) || (whtsvd == 2) || (whtsvd == 3) || (whtsvd == 4))) {
        *info = -7;
    } else if (m < 0) {
        *info = -8;
    } else if ((n < 0) || (n > m + 1)) {
        *info = -9;
    } else if (ldf < m) {
        *info = -11;
    } else if (ldx < minmn) {
        *info = -13;
    } else if (ldy < minmn) {
        *info = -15;
    } else if (!((nrnk == -2) || (nrnk == -1) || ((nrnk >= 1) && (nrnk <= n)))) {
        *info = -16;
    } else if ((tol < ZERO) || (tol >= ONE)) {
        *info = -17;
    } else if (ldz < m) {
        *info = -21;
    } else if ((wntref || wntex) && (ldb < minmn)) {
        *info = -24;
    } else if (ldv < n - 1) {
        *info = -26;
    } else if (lds < n - 1) {
        *info = -28;
    }

    if (wntvec || wntvcf || wntvcq) {
        jobvl = "V";
    } else {
        jobvl = "N";
    }
    if (*info == 0) {
        /* Compute the minimal and the optimal workspace requirements. */
        if ((n == 0) || (n == 1)) {
            /* All output except K is void. */
            if (lquery) {
                iwork[0] = 1;
                zwork[0] = 2;
                zwork[1] = 2;
                work[0] = 2;
                work[1] = 2;
            } else {
                *k = 0;
            }
            *info = 1;
            return;
        }

        mlrwrk = 2;
        mlwork = 2;
        olwork = 2;
        iminwr = 1;
        mlwqr = imax2(1, n);  /* Minimal workspace length for ZGEQRF. */
        mlwork = imax2(mlwork, minmn + mlwqr);

        if (lquery) {
            zgeqrf(m, n, F, ldf, NULL, zwork, -1, &info1);
            olwqr = (INT)creal(zwork[0]);
            olwork = imax2(olwork, minmn + olwqr);
        }
        zgedmd(jobs, jobvl, jobr, jobf, whtsvd, minmn, n - 1, X, ldx, Y, ldy,
               nrnk, tol, k, eigs, Z, ldz, res, B, ldb, V, ldv, S, lds,
               zwork, -1, work, -1, iwork, -1, &info1);
        mlwdmd = (INT)creal(zwork[0]);
        mlwork = imax2(mlwork, minmn + mlwdmd);
        mlrwrk = imax2(mlrwrk, (INT)work[0]);
        iminwr = imax2(iminwr, iwork[0]);
        if (lquery) {
            olwdmd = (INT)creal(zwork[1]);
            olwork = imax2(olwork, minmn + olwdmd);
        }
        if (wntvec || wntvcf) {
            mlwmqr = imax2(1, n);
            mlwork = imax2(mlwork, minmn + mlwmqr);
            if (lquery) {
                zunmqr("L", "N", m, n, minmn, F, ldf, NULL, Z, ldz, zwork, -1, &info1);
                olwmqr = (INT)creal(zwork[0]);
                olwork = imax2(olwork, minmn + olwmqr);
            }
        }
        if (wantq) {
            mlwgqr = imax2(1, n);
            mlwork = imax2(mlwork, minmn + mlwgqr);
            if (lquery) {
                zungqr(m, minmn, minmn, F, ldf, NULL, zwork, -1, &info1);
                olwgqr = (INT)creal(zwork[0]);
                olwork = imax2(olwork, minmn + olwgqr);
            }
        }
        if (liwork < iminwr && (!lquery)) *info = -34;
        if (lwork < mlrwrk && (!lquery)) *info = -32;
        if (lzwork < mlwork && (!lquery)) *info = -30;
    }
    if (*info != 0) {
        xerbla("ZGEDMDQ", -(*info));
        return;
    } else if (lquery) {
        /* Return minimal and optimal workspace sizes */
        iwork[0] = iminwr;
        zwork[0] = (c128)mlwork;
        zwork[1] = (c128)olwork;
        work[0] = (f64)mlrwrk;
        work[1] = (f64)mlrwrk;
        return;
    }

    /* Initial QR factorization that is used to represent the snapshots as
     * elements of lower dimensional subspace. */
    zgeqrf(m, n, F, ldf, zwork, &zwork[minmn], lzwork - minmn, &info1);

    /* Define X and Y as the snapshots representations in the orthogonal basis
     * computed in the QR factorization. */
    zlaset("L", minmn, n - 1, CZERO, CZERO, X, ldx);
    zlacpy("U", minmn, n - 1, F, ldf, X, ldx);
    zlacpy("A", minmn, n - 1, &F[ldf], ldf, Y, ldy);
    if (m >= 3) {
        zlaset("L", minmn - 2, n - 2, CZERO, CZERO, &Y[2], ldy);
    }

    /* Compute the DMD of the projected snapshot pairs (X,Y) */
    zgedmd(jobs, jobvl, jobr, jobf, whtsvd, minmn, n - 1, X, ldx, Y, ldy, nrnk,
           tol, k, eigs, Z, ldz, res, B, ldb, V, ldv, S, lds, &zwork[minmn],
           lzwork - minmn, work, lwork, iwork, liwork, &info1);
    if (info1 == 2 || info1 == 3) {
        /* Return with error code. See ZGEDMD for details. */
        *info = info1;
        return;
    } else {
        *info = info1;
    }

    /* The Ritz vectors (Koopman modes) can be explicitly formed or returned in
     * factored form. */
    if (wntvec) {
        /* Compute the eigenvectors explicitly. */
        if (m > minmn)
            zlaset("A", m - minmn, *k, CZERO, CZERO, &Z[minmn], ldz);
        zunmqr("L", "N", m, *k, minmn, F, ldf, zwork, Z, ldz,
               &zwork[minmn], lzwork - minmn, &info1);
    } else if (wntvcf) {
        /* Return the Ritz vectors (eigenvectors) in factored form Z*V. */
        zlacpy("A", n, *k, X, ldx, Z, ldz);
        if (m > n)
            zlaset("A", m - n, *k, CZERO, CZERO, &Z[n], ldz);
        zunmqr("L", "N", m, *k, minmn, F, ldf, zwork, Z, ldz,
               &zwork[minmn], lzwork - minmn, &info1);
    }

    /* The upper triangular factor R in the initial QR factorization is
     * optionally returned in the array Y. */
    if (wnttrf) {
        zlaset("A", minmn, n, CZERO, CZERO, Y, ldy);
        zlacpy("U", minmn, n, F, ldf, Y, ldy);
    }

    /* The orthonormal/unitary factor Q in the initial QR factorization is
     * optionally returned in the array F. */
    if (wantq) {
        zungqr(m, minmn, minmn, F, ldf, zwork, &zwork[minmn], lzwork - minmn, &info1);
    }
}
