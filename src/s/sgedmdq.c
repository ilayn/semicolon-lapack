/**
 * @file sgedmdq.c
 * @brief SGEDMDQ computes the Dynamic Mode Decomposition (DMD) for a pair of
 *        data snapshot matrices, using a QR factorization based compression.
 */

#include "semicolon_lapack_single.h"

static const f32 ZERO = 0.0f;
static const f32 ONE = 1.0f;

/** @cond */
static inline INT imax2(INT a, INT b) { return (a > b) ? a : b; }
static inline INT imin2(INT a, INT b) { return (a < b) ? a : b; }
/** @endcond */

/**
 * SGEDMDQ computes the Dynamic Mode Decomposition (DMD) for
 * a pair of data snapshot matrices, using a QR factorization
 * based compression of the data. For the input matrices
 * X and Y such that `Y = A*X` with an unaccessible matrix
 * A, SGEDMDQ computes a certain number of Ritz pairs of A using
 * the standard Rayleigh-Ritz extraction from a subspace of
 * range(X) that is determined using the leading left singular
 * vectors of X. Optionally, SGEDMDQ returns the residuals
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
 *                       orthogonal matrix from the QR factorization.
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
 *                       - 1: SGESVD (the QR SVD algorithm)
 *                       - 2: SGESDD (the Divide and Conquer algorithm; if enough
 *                         workspace available, this is the fastest option)
 *                       - 3: SGESVDQ (the preconditioned QR SVD; this and 4
 *                         are the most accurate options)
 *                       - 4: SGEJSV (the preconditioned Jacobi SVD; this and 3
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
 *                       if `jobq='Q'`, the array `F` contains the orthogonal
 *                       matrix/factor of the QR factorization of the initial
 *                       data snapshots matrix F. See the description of `jobq`.
 *                       If `jobq='N'`, the entries in `F` strictly below the main
 *                       diagonal contain, column-wise, the information on the
 *                       Householder vectors, as returned by SGEQRF. The
 *                       remaining information to restore the orthogonal matrix
 *                       of the initial QR factorization is stored in
 *                       `work[0:min(m,n)-1]`. See the description of `work`.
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
 * @param[in,out] Y      Array of dimension (`ldy`, `n-1`).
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
 * @param[out]    reig   Array of dimension (`n-1`).
 *                       The leading `k` (`k<=n`) entries of `reig` contain
 *                       the real parts of the computed eigenvalues
 *                       `reig[0:k-1] + sqrt(-1)*imeig[0:k-1]`.
 *                       See the descriptions of `k`, `imeig`, `Z`.
 * @param[out]    imeig  Array of dimension (`n-1`).
 *                       The leading `k` (`k<n`) entries of `imeig` contain
 *                       the imaginary parts of the computed eigenvalues
 *                       `reig[0:k-1] + sqrt(-1)*imeig[0:k-1]`.
 *                       The eigenvalues are determined as follows:
 *                       If `imeig[i]=0`, then the corresponding eigenvalue is
 *                       real, `LAMBDA(i) = reig[i]`.
 *                       If `imeig[i]>0`, then the corresponding complex
 *                       conjugate pair of eigenvalues reads
 *                       @rst
 *                       .. code-block:: text
 *
 *                           LAMBDA(i)   = reig[i] + sqrt(-1)*imeig[i]
 *                           LAMBDA(i+1) = reig[i] - sqrt(-1)*imeig[i]
 *                       @endrst
 *                       That is, complex conjugate pairs have consecutive
 *                       indices (i,i+1), with the positive imaginary part
 *                       listed first.
 *                       See the descriptions of `k`, `reig`, `Z`.
 * @param[out]    Z      Array of dimension (`ldz`, `n-1`).
 *                       If `jobz='V'` then
 *                       `Z` contains real Ritz vectors as follows:
 *                       If `imeig[i]=0`, then `Z[:,i]` is an eigenvector of
 *                       Ritz value i.
 *                       If `imeig[i]>0` (and `imeig[i+1]<0`) then
 *                       `[Z[:,i] Z[:,i+1]]` span an invariant subspace and
 *                       the Ritz values extracted from this subspace are
 *                       `reig[i] + sqrt(-1)*imeig[i]` and
 *                       `reig[i] - sqrt(-1)*imeig[i]`.
 *                       The corresponding eigenvectors are
 *                       `Z[:,i] + sqrt(-1)*Z[:,i+1]` and
 *                       `Z[:,i] - sqrt(-1)*Z[:,i+1]`, respectively.
 *                       If `jobz='F'`, then the above descriptions hold for
 *                       the columns of Z*V, where the columns of V are the
 *                       eigenvectors of the `k`-by-`k` Rayleigh quotient, and Z is
 *                       orthonormal. The columns of V are similarly structured:
 *                       If `imeig[i]=0` then `Z*V[:,i]` is an eigenvector, and if
 *                       `imeig[i]>0` then `Z*V[:,i]+sqrt(-1)*Z*V[:,i+1]` and
 *                       `Z*V[:,i]-sqrt(-1)*Z*V[:,i+1]`
 *                       are the eigenvectors of LAMBDA(i), LAMBDA(i+1).
 *                       See the descriptions of `reig`, `imeig`, `X` and `V`.
 * @param[in]     ldz    `ldz>=m`.
 *                       The leading dimension of the array `Z`.
 * @param[out]    res    Array of dimension (`n-1`).
 *                       `res[0:k-1]` contains the residuals for the `k` computed
 *                       Ritz pairs.
 *                       If LAMBDA(i) is real, then
 *                       @rst
 *                       .. code-block:: text
 *
 *                           res[i] = || A * Z[:,i] - LAMBDA(i)*Z[:,i])||_2.
 *                       @endrst
 *                       If [LAMBDA(i), LAMBDA(i+1)] is a complex conjugate pair
 *                       then
 *                       @rst
 *                       .. code-block:: text
 *
 *                           res[i]=res[i+1] = || A * Z[:,i:i+1] - Z[:,i:i+1] *B||_F
 *                           where B = [ real(LAMBDA(i)) imag(LAMBDA(i)) ]
 *                                     [-imag(LAMBDA(i)) real(LAMBDA(i)) ].
 *                       @endrst
 *                       It holds that
 *                       @rst
 *                       .. code-block:: text
 *
 *                           res[i]   = || A*ZC[:,i]   - LAMBDA(i)  *ZC[:,i]   ||_2
 *                           res[i+1] = || A*ZC[:,i+1] - LAMBDA(i+1)*ZC[:,i+1] ||_2
 *                           where ZC[:,i]   =  Z[:,i] + sqrt(-1)*Z[:,i+1]
 *                                 ZC[:,i+1] =  Z[:,i] - sqrt(-1)*Z[:,i+1]
 *                       @endrst
 *                       See the description of `Z`.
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
 *                       the Rayleigh quotient. The eigenvectors of a complex
 *                       conjugate pair of eigenvalues are returned in real form
 *                       as explained in the description of `Z`. The Ritz vectors
 *                       (returned in `Z`) are the product of X and V; see
 *                       the descriptions of `X` and `Z`.
 * @param[in]     ldv    `ldv>=n-1`.
 *                       The leading dimension of the array `V`.
 * @param[out]    S      Array of dimension (`lds`, `n-1`).
 *                       The array `S[0:k-1,0:k-1]` is used for the matrix Rayleigh
 *                       quotient. This content is overwritten during
 *                       the eigenvalue decomposition by SGEEV.
 *                       See the description of `k`.
 * @param[in]     lds    `lds>=n-1`.
 *                       The leading dimension of the array `S`.
 * @param[out]    work   Array of dimension (`lwork`).
 *                       On exit,
 *                       `work[0:min(m,n)-1]` contains the scalar factors of the
 *                       elementary reflectors as returned by SGEQRF of the
 *                       `m`-by-`n` input matrix F.
 *                       `work[min(m,n):min(m,n)+n-2]` contains the singular values of
 *                       the input submatrix `F[0:m-1,0:n-2]`.
 *                       If the call to SGEDMDQ is only workspace query, then
 *                       `work[0]` contains the minimal workspace length and
 *                       `work[1]` is the optimal workspace length. Hence, the
 *                       length of `work` is at least 2.
 *                       See the description of `lwork`.
 * @param[in]     lwork  The minimal length of the workspace vector `work`.
 *                       `lwork` is calculated as follows:
 *                       @rst
 *                       .. code-block:: text
 *
 *                           Let MLWQR  = n (minimal workspace for SGEQRF[m,n])
 *                               MLWDMD = minimal workspace for SGEDMD (see the
 *                                        description of lwork in SGEDMD) for
 *                                        snapshots of dimensions min(m,n)-by-(n-1)
 *                               MLWMQR = n (minimal workspace for
 *                                          SORMQR['L','N',m,n,n])
 *                               MLWGQR = n (minimal workspace for SORGQR[m,n,n])
 *                           Then
 *                           lwork = max(min(m,n)+MLWQR, min(m,n)+MLWDMD)
 *                           is updated as follows:
 *                              if   jobz == 'V' or jobz == 'F' THEN
 *                                   lwork = max( lwork, min(m,n)+n-1+MLWMQR )
 *                              if   jobq == 'Q' THEN
 *                                   lwork = max( lwork, min(m,n)+n-1+MLWGQR)
 *                       @endrst
 *                       If on entry `lwork=-1`, then a workspace query is
 *                       assumed and the procedure only computes the minimal
 *                       and the optimal workspace lengths for both `work` and
 *                       `iwork`. See the descriptions of `work` and `iwork`.
 * @param[out]    iwork  Array of dimension (`liwork`).
 *                       Workspace that is required only if `whtsvd` equals
 *                       2, 3 or 4. (See the description of `whtsvd`).
 *                       If on entry `lwork=-1` or `liwork=-1`, then the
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
void sgedmdq(const char* jobs, const char* jobz, const char* jobr,
             const char* jobq, const char* jobt, const char* jobf,
             const INT whtsvd, const INT m, const INT n, f32* restrict F,
             const INT ldf, f32* restrict X, const INT ldx, f32* restrict Y,
             const INT ldy, const INT nrnk, const f32 tol, INT* k,
             f32* restrict reig, f32* restrict imeig, f32* restrict Z,
             const INT ldz, f32* restrict res, f32* restrict B, const INT ldb,
             f32* restrict V, const INT ldv, f32* restrict S, const INT lds,
             f32* restrict work, const INT lwork, INT* restrict iwork,
             const INT liwork, INT* info)
{
    INT iminwr, info1, mlwdmd, mlwgqr, mlwmqr, mlwork, mlwqr, minmn,
        olwdmd, olwgqr, olwmqr, olwork, olwqr;
    INT lquery, sccolx, sccoly, wantq, wnttrf, wntres, wntvec, wntvcf,
        wntvcq, wntref, wntex;
    const char* jobvl;
    f32 rdummy[2];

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
    lquery = ((lwork == -1) || (liwork == -1));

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
        *info = -22;
    } else if ((wntref || wntex) && (ldb < minmn)) {
        *info = -25;
    } else if (ldv < n - 1) {
        *info = -27;
    } else if (lds < n - 1) {
        *info = -29;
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
                work[0] = 2;
                work[1] = 2;
            } else {
                *k = 0;
            }
            *info = 1;
            return;
        }
        mlwqr = imax2(1, n);  /* Minimal workspace length for SGEQRF. */
        mlwork = minmn + mlwqr;
        if (lquery) {
            sgeqrf(m, n, F, ldf, work, rdummy, -1, &info1);
            olwqr = (INT)rdummy[0];
            olwork = imin2(m, n) + olwqr;
        }
        sgedmd(jobs, jobvl, jobr, jobf, whtsvd, minmn, n - 1, X, ldx, Y, ldy,
               nrnk, tol, k, reig, imeig, Z, ldz, res, B, ldb, V, ldv, S, lds,
               work, -1, iwork, liwork, &info1);
        mlwdmd = (INT)work[0];
        mlwork = imax2(mlwork, minmn + mlwdmd);
        iminwr = iwork[0];
        if (lquery) {
            olwdmd = (INT)work[1];
            olwork = imax2(olwork, minmn + olwdmd);
        }
        if (wntvec || wntvcf) {
            mlwmqr = imax2(1, n);
            mlwork = imax2(mlwork, minmn + n - 1 + mlwmqr);
            if (lquery) {
                sormqr("L", "N", m, n, minmn, F, ldf, NULL, Z, ldz, work, -1, &info1);
                olwmqr = (INT)work[0];
                olwork = imax2(olwork, minmn + n - 1 + olwmqr);
            }
        }
        if (wantq) {
            mlwgqr = n;
            mlwork = imax2(mlwork, minmn + n - 1 + mlwgqr);
            if (lquery) {
                sorgqr(m, minmn, minmn, F, ldf, NULL, work, -1, &info1);
                olwgqr = (INT)work[0];
                olwork = imax2(olwork, minmn + n - 1 + olwgqr);
            }
        }
        iminwr = imax2(1, iminwr);
        mlwork = imax2(2, mlwork);
        if (lwork < mlwork && (!lquery)) *info = -31;
        if (liwork < iminwr && (!lquery)) *info = -33;
    }
    if (*info != 0) {
        xerbla("SGEDMDQ", -(*info));
        return;
    } else if (lquery) {
        /* Return minimal and optimal workspace sizes */
        iwork[0] = iminwr;
        work[0] = (f32)mlwork;
        work[1] = (f32)olwork;
        return;
    }

    /* Initial QR factorization that is used to represent the snapshots as
     * elements of lower dimensional subspace. */
    sgeqrf(m, n, F, ldf, work, &work[minmn], lwork - minmn, &info1);

    /* Define X and Y as the snapshots representations in the orthogonal basis
     * computed in the QR factorization. */
    slaset("L", minmn, n - 1, ZERO, ZERO, X, ldx);
    slacpy("U", minmn, n - 1, F, ldf, X, ldx);
    slacpy("A", minmn, n - 1, &F[ldf], ldf, Y, ldy);
    if (m >= 3) {
        slaset("L", minmn - 2, n - 2, ZERO, ZERO, &Y[2], ldy);
    }

    /* Compute the DMD of the projected snapshot pairs (X,Y) */
    sgedmd(jobs, jobvl, jobr, jobf, whtsvd, minmn, n - 1, X, ldx, Y, ldy, nrnk,
           tol, k, reig, imeig, Z, ldz, res, B, ldb, V, ldv, S, lds,
           &work[minmn], lwork - minmn, iwork, liwork, &info1);
    if (info1 == 2 || info1 == 3) {
        /* Return with error code. See SGEDMD for details. */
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
            slaset("A", m - minmn, *k, ZERO, ZERO, &Z[minmn], ldz);
        sormqr("L", "N", m, *k, minmn, F, ldf, work, Z, ldz,
               &work[minmn + n - 1], lwork - (minmn + n - 1), &info1);
    } else if (wntvcf) {
        /* Return the Ritz vectors (eigenvectors) in factored form Z*V. */
        slacpy("A", n, *k, X, ldx, Z, ldz);
        if (m > n)
            slaset("A", m - n, *k, ZERO, ZERO, &Z[n], ldz);
        sormqr("L", "N", m, *k, minmn, F, ldf, work, Z, ldz,
               &work[minmn + n - 1], lwork - (minmn + n - 1), &info1);
    }

    /* The upper triangular factor R in the initial QR factorization is
     * optionally returned in the array Y. */
    if (wnttrf) {
        slaset("A", minmn, n, ZERO, ZERO, Y, ldy);
        slacpy("U", minmn, n, F, ldf, Y, ldy);
    }

    /* The orthonormal/orthogonal factor Q in the initial QR factorization is
     * optionally returned in the array F. */
    if (wantq) {
        sorgqr(m, minmn, minmn, F, ldf, work, &work[minmn + n - 1],
               lwork - (minmn + n - 1), &info1);
    }
}
