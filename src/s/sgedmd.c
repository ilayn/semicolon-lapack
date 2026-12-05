/**
 * @file sgedmd.c
 * @brief SGEDMD computes the Dynamic Mode Decomposition (DMD) for a pair of
 *        data snapshot matrices.
 */

#include "semicolon_lapack_single.h"
#include <math.h>
#include "semicolon_cblas.h"

static const f32 ZERO = 0.0f;
static const f32 ONE = 1.0f;

/** @cond */
static inline INT imax2(INT a, INT b) { return (a > b) ? a : b; }
static inline INT imin2(INT a, INT b) { return (a < b) ? a : b; }
static inline INT imax3(INT a, INT b, INT c) { return imax2(imax2(a, b), c); }
/** @endcond */

/**
 * SGEDMD computes the Dynamic Mode Decomposition (DMD) for
 * a pair of data snapshot matrices. For the input matrices
 * X and Y such that `Y = A*X` with an unaccessible matrix
 * A, SGEDMD computes a certain number of Ritz pairs of A using
 * the standard Rayleigh-Ritz extraction from a subspace of
 * range(X) that is determined using the leading left singular
 * vectors of X. Optionally, SGEDMD returns the residuals
 * of the computed Ritz pairs, the information needed for
 * a refinement of the Ritz vectors, or the eigenvectors of
 * the Exact DMD.
 *
 * For further details see the references listed
 * below. For more details of the implementation see [3].
 *
 * @param[in]     jobs   Determines whether the initial data snapshots are scaled
 *                       by a diagonal matrix.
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
 *                         in factored form as the product `X[:,0:k-1]*W`, where X
 *                         contains a POD basis (leading left singular vectors
 *                         of the data matrix X) and W contains the eigenvectors
 *                         of the corresponding Rayleigh quotient.
 *                         See the descriptions of `k`, `X`, `W`, `Z`.
 *                       - `'N'`: The eigenvectors are not computed.
 * @param[in]     jobr   Determines whether to compute the residuals.
 *                       - `'R'`: The residuals for the computed eigenpairs will be
 *                         computed and stored in the array `res`.
 *                         See the description of `res`.
 *                         For this option to be legal, `jobz` must be `'V'`.
 *                       - `'N'`: The residuals are not computed.
 * @param[in]     jobf   Specifies whether to store information needed for post-
 *                       processing (e.g. computing refined Ritz vectors)
 *                       - `'R'`: The matrix needed for the refinement of the Ritz
 *                         vectors is computed and stored in the array `B`.
 *                         See the description of `B`.
 *                       - `'E'`: The unscaled eigenvectors of the Exact DMD are
 *                         computed and returned in the array `B`. See the
 *                         description of `B`.
 *                       - `'N'`: No eigenvector refinement data is computed.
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
 *                       The state space dimension (the row dimension of X, Y).
 * @param[in]     n      `0<=n<=m`.
 *                       The number of data snapshot pairs
 *                       (the number of columns of X and Y).
 * @param[in,out] X      Array of dimension (`ldx`, `n`).
 *                       On entry, `X` contains the data snapshot matrix X. It is
 *                       assumed that the column norms of X are in the range of
 *                       the normalized floating point numbers.
 *                       On exit, the leading `k` columns of `X` contain a POD basis,
 *                       i.e. the leading `k` left singular vectors of the input
 *                       data matrix X, `U[:,0:k-1]`. All `n` columns of `X` contain all
 *                       left singular vectors of the input matrix X.
 *                       See the descriptions of `k`, `Z` and `W`.
 * @param[in]     ldx    `ldx>=m`.
 *                       The leading dimension of the array `X`.
 * @param[in,out] Y      Array of dimension (`ldy`, `n`).
 *                       On entry, `Y` contains the data snapshot matrix Y.
 *                       On exit,
 *                       if `jobr='R'`, the leading `k` columns of `Y` contain
 *                       the residual vectors for the computed Ritz pairs.
 *                       See the description of `res`.
 *                       If `jobr='N'`, `Y` contains the original input data,
 *                       scaled according to the value of `jobs`.
 * @param[in]     ldy    `ldy>=m`.
 *                       The leading dimension of the array `Y`.
 * @param[in]     nrnk   Determines the mode how to compute the numerical rank,
 *                       i.e. how to truncate small singular values of the input
 *                       matrix X. On input, if
 *                       - `nrnk=-1`: i-th singular value sigma(i) is truncated
 *                         if sigma(i) <= `tol`*sigma(1).
 *                         This option is recommended.
 *                       - `nrnk=-2`: i-th singular value sigma(i) is truncated
 *                         if sigma(i) <= `tol`*sigma(i-1)
 *                         This option is included for R&D purposes.
 *                         It requires highly accurate SVD, which
 *                         may not be feasible.
 *                       .
 *                       The numerical rank can be enforced by using positive
 *                       value of `nrnk` as follows:
 *                       - `0<nrnk<=n`: at most `nrnk` largest singular values
 *                         will be used. If the number of the computed nonzero
 *                         singular values is less than `nrnk`, then only those
 *                         nonzero values will be used and the actually used
 *                         dimension is less than `nrnk`. The actual number of
 *                         the nonzero singular values is returned in the variable
 *                         `k`. See the descriptions of `tol` and `k`.
 * @param[in]     tol    `0<=tol<1`.
 *                       The tolerance for truncating small singular values.
 *                       See the description of `nrnk`.
 * @param[out]    k      `0<=k<=n`.
 *                       The dimension of the POD basis for the data snapshot
 *                       matrix X and the number of the computed Ritz pairs.
 *                       The value of `k` is determined according to the rule set
 *                       by the parameters `nrnk` and `tol`.
 *                       See the descriptions of `nrnk` and `tol`.
 * @param[out]    reig   Array of dimension (`n`).
 *                       The leading `k` (`k<=n`) entries of `reig` contain
 *                       the real parts of the computed eigenvalues
 *                       `reig[0:k-1] + sqrt(-1)*imeig[0:k-1]`.
 *                       See the descriptions of `k`, `imeig`, and `Z`.
 * @param[out]    imeig  Array of dimension (`n`).
 *                       The leading `k` (`k<=n`) entries of `imeig` contain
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
 *                       See the descriptions of `k`, `reig`, and `Z`.
 * @param[out]    Z      Array of dimension (`ldz`, `n`).
 *                       If `jobz='V'` then
 *                       `Z` contains real Ritz vectors as follows:
 *                       If `imeig[i]=0`, then `Z[:,i]` is an eigenvector of
 *                       Ritz value i; `||Z[:,i]||_2=1`.
 *                       If `imeig[i]>0` (and `imeig[i+1]<0`) then
 *                       `[Z[:,i] Z[:,i+1]]` span an invariant subspace and
 *                       the Ritz values extracted from this subspace are
 *                       `reig[i] + sqrt(-1)*imeig[i]` and
 *                       `reig[i] - sqrt(-1)*imeig[i]`.
 *                       The corresponding eigenvectors are
 *                       `Z[:,i] + sqrt(-1)*Z[:,i+1]` and
 *                       `Z[:,i] - sqrt(-1)*Z[:,i+1]`, respectively.
 *                       `||Z[:,i:i+1]||_F = 1`.
 *                       If `jobz='F'`, then the above descriptions hold for
 *                       the columns of `X[:,0:k-1]*W[0:k-1,0:k-1]`, where the columns
 *                       of `W[0:k-1,0:k-1]` are the computed eigenvectors of the
 *                       `k`-by-`k` Rayleigh quotient. The columns of `W[0:k-1,0:k-1]`
 *                       are similarly structured: If `imeig[i]=0` then
 *                       `X[:,0:k-1]*W[:,i]` is an eigenvector, and if `imeig[i]>0`
 *                       then `X[:,0:k-1]*W[:,i]+sqrt(-1)*X[:,0:k-1]*W[:,i+1]` and
 *                       `X[:,0:k-1]*W[:,i]-sqrt(-1)*X[:,0:k-1]*W[:,i+1]`
 *                       are the eigenvectors of LAMBDA(i), LAMBDA(i+1).
 *                       See the descriptions of `reig`, `imeig`, `X` and `W`.
 * @param[in]     ldz    `ldz>=m`.
 *                       The leading dimension of the array `Z`.
 * @param[out]    res    Array of dimension (`n`).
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
 *                       See the description of `reig`, `imeig` and `Z`.
 * @param[out]    B      Array of dimension (`ldb`, `n`).
 *                       If `jobf='R'`, `B[0:m-1,0:k-1]` contains `A*U[:,0:k-1]`, and can
 *                       be used for computing the refined vectors; see further
 *                       details in the provided references.
 *                       If `jobf='E'`, `B[0:m-1,0:k-1]` contains
 *                       `A*U[:,0:k-1]*W[0:k-1,0:k-1]`, which are the vectors from the
 *                       Exact DMD, up to scaling by the inverse eigenvalues.
 *                       If `jobf='N'`, then `B` is not referenced.
 *                       See the descriptions of `X`, `W`, `k`.
 * @param[in]     ldb    `ldb>=m`.
 *                       The leading dimension of the array `B`.
 * @param[out]    W      Array of dimension (`ldw`, `n`).
 *                       On exit, `W[0:k-1,0:k-1]` contains the `k` computed
 *                       eigenvectors of the matrix Rayleigh quotient (real and
 *                       imaginary parts for each complex conjugate pair of the
 *                       eigenvalues). The Ritz vectors (returned in `Z`) are the
 *                       product of X (containing a POD basis for the input
 *                       matrix X) and W. See the descriptions of `k`, `S`, `X` and `Z`.
 *                       `W` is also used as a workspace to temporarily store the
 *                       right singular vectors of X.
 * @param[in]     ldw    `ldw>=n`.
 *                       The leading dimension of the array `W`.
 * @param[out]    S      Array of dimension (`lds`, `n`).
 *                       The array `S[0:k-1,0:k-1]` is used for the matrix Rayleigh
 *                       quotient. This content is overwritten during
 *                       the eigenvalue decomposition by SGEEV.
 *                       See the description of `k`.
 * @param[in]     lds    `lds>=n`.
 *                       The leading dimension of the array `S`.
 * @param[out]    work   Array of dimension (`lwork`).
 *                       On exit, `work[0:n-1]` contains the singular values of
 *                       X (for `jobs='N'`) or column scaled X (`jobs='S'`, `'C'`).
 *                       If `whtsvd=4`, then `work[n]` and `work[n+1]` contain
 *                       scaling factor `work[n+1]/work[n]` used to scale X
 *                       and Y to avoid overflow in the SVD of X.
 *                       This may be of interest if the scaling option is off
 *                       and as many as possible smallest eigenvalues are
 *                       desired to the highest feasible accuracy.
 *                       If the call to SGEDMD is only workspace query, then
 *                       `work[0]` contains the minimal workspace length and
 *                       `work[1]` is the optimal workspace length. Hence, the
 *                       length of `work` is at least 2.
 *                       See the description of `lwork`.
 * @param[in]     lwork  The minimal length of the workspace vector `work`.
 *                       `lwork` is calculated as follows:
 *                       @rst
 *                       .. code-block:: text
 *
 *                           If whtsvd == 1 ::
 *                              If jobz == 'V', then
 *                              lwork >= max(2, n + LWORK_SVD, n+max(1,4*n)).
 *                              If jobz == 'N'  then
 *                              lwork >= max(2, n + LWORK_SVD, n+max(1,3*n)).
 *                              Here LWORK_SVD = max(1,3*n+m,5*n) is the minimal
 *                              workspace length of SGESVD.
 *                           If whtsvd == 2 ::
 *                              If jobz == 'V', then
 *                              lwork >= max(2, n + LWORK_SVD, n+max(1,4*n))
 *                              If jobz == 'N', then
 *                              lwork >= max(2, n + LWORK_SVD, n+max(1,3*n))
 *                              Here LWORK_SVD = max(m, 5*n*n+4*n)+3*n*n is the
 *                              minimal workspace length of SGESDD.
 *                           If whtsvd == 3 ::
 *                              If jobz == 'V', then
 *                              lwork >= max(2, n+LWORK_SVD,n+max(1,4*n))
 *                              If jobz == 'N', then
 *                              lwork >= max(2, n+LWORK_SVD,n+max(1,3*n))
 *                              Here LWORK_SVD = n+m+max(3*n+1,
 *                                              max(1,3*n+m,5*n),max(1,n))
 *                              is the minimal workspace length of SGESVDQ.
 *                           If whtsvd == 4 ::
 *                              If jobz == 'V', then
 *                              lwork >= max(2, n+LWORK_SVD,n+max(1,4*n))
 *                              If jobz == 'N', then
 *                              lwork >= max(2, n+LWORK_SVD,n+max(1,3*n))
 *                              Here LWORK_SVD = max(7,2*m+n,4*n+n*n,2*n+n*n+6) is the
 *                              minimal workspace length of SGEJSV.
 *                       @endrst
 *                       The above expressions are not simplified in order to
 *                       make the usage of `work` more transparent, and for
 *                       easier checking. In any case, `lwork>=2`.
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
 *                       - If `whtsvd=1`, then only `iwork[0]` is used; `liwork>=1`
 *                       - If `whtsvd=2`, then `liwork>=max(1,8*min(m,n))`
 *                       - If `whtsvd=3`, then `liwork>=max(1,m+n-1)`
 *                       - If `whtsvd=4`, then `liwork>=max(3,m+3*n)`
 *                       .
 *                       If on entry `liwork=-1`, then a workspace query is
 *                       assumed and the procedure only computes the minimal
 *                       and the optimal workspace lengths for both `work` and
 *                       `iwork`. See the descriptions of `work` and `iwork`.
 * @param[out]    info
 *                       - `info<0`: if `info=-i`, the i-th argument had an
 *                         illegal value
 *                       - `info=0`: Successful return.
 *                       - `info=1`: Void input. Quick exit (`m=0` or `n=0`).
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
void sgedmd(const char* jobs, const char* jobz, const char* jobr,
            const char* jobf, const INT whtsvd, const INT m, const INT n,
            f32* restrict X, const INT ldx, f32* restrict Y, const INT ldy,
            const INT nrnk, const f32 tol, INT* k, f32* restrict reig,
            f32* restrict imeig, f32* restrict Z, const INT ldz,
            f32* restrict res, f32* restrict B, const INT ldb,
            f32* restrict W, const INT ldw, f32* restrict S, const INT lds,
            f32* restrict work, const INT lwork, INT* restrict iwork,
            const INT liwork, INT* info)
{
    f32 ofl, rootsc, scale, small, ssum, xscl1, xscl2, tbig;
    INT i, j, iminwr, info1, info2, lwrkev, lwrsdd, lwrsvd, lwrsvq,
        mlwork, mwrkev, mwrsdd, mwrsvd, mwrsvj, mwrsvq, numrnk, olwork;
    INT badxy, lquery, sccolx, sccoly, wntex, wntref, wntres, wntvec;
    char t_or_n;
    const char* jobzl;
    const char* jsvopt;
    f32 ab[4], rdummy[2], rdummy2[2];

    xscl1 = ZERO;
    xscl2 = ZERO;
    info1 = 0;
    info2 = 0;
    jsvopt = "J";

    /* Test the input arguments */
    wntres = (jobr[0] == 'R' || jobr[0] == 'r');
    sccolx = (jobs[0] == 'S' || jobs[0] == 's' || jobs[0] == 'C' || jobs[0] == 'c');
    sccoly = (jobs[0] == 'Y' || jobs[0] == 'y');
    wntvec = (jobz[0] == 'V' || jobz[0] == 'v');
    wntref = (jobf[0] == 'R' || jobf[0] == 'r');
    wntex  = (jobf[0] == 'E' || jobf[0] == 'e');
    *info  = 0;
    lquery = ((lwork == -1) || (liwork == -1));

    if (!(sccolx || sccoly || (jobs[0] == 'N' || jobs[0] == 'n'))) {
        *info = -1;
    } else if (!(wntvec || (jobz[0] == 'N' || jobz[0] == 'n')
                       || (jobz[0] == 'F' || jobz[0] == 'f'))) {
        *info = -2;
    } else if (!(wntres || (jobr[0] == 'N' || jobr[0] == 'n'))
               || (wntres && (!wntvec))) {
        *info = -3;
    } else if (!(wntref || wntex || (jobf[0] == 'N' || jobf[0] == 'n'))) {
        *info = -4;
    } else if (!((whtsvd == 1) || (whtsvd == 2) || (whtsvd == 3) || (whtsvd == 4))) {
        *info = -5;
    } else if (m < 0) {
        *info = -6;
    } else if ((n < 0) || (n > m)) {
        *info = -7;
    } else if (ldx < m) {
        *info = -9;
    } else if (ldy < m) {
        *info = -11;
    } else if (!((nrnk == -2) || (nrnk == -1) || ((nrnk >= 1) && (nrnk <= n)))) {
        *info = -12;
    } else if ((tol < ZERO) || (tol >= ONE)) {
        *info = -13;
    } else if (ldz < m) {
        *info = -18;
    } else if ((wntref || wntex) && (ldb < m)) {
        *info = -21;
    } else if (ldw < n) {
        *info = -23;
    } else if (lds < n) {
        *info = -25;
    }

    if (*info == 0) {
        /* Compute the minimal and the optimal workspace requirements. */
        if (n == 0) {
            /* Quick return. All output except K is void. */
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
        mlwork = imax2(2, n);
        olwork = imax2(2, n);
        iminwr = 1;
        switch (whtsvd) {
        case 1:
            /* MWRSVD = MAX(1,3*MIN(M,N)+MAX(M,N),5*MIN(M,N)) */
            mwrsvd = imax3(1, 3 * imin2(m, n) + imax2(m, n), 5 * imin2(m, n));
            mlwork = imax2(mlwork, n + mwrsvd);
            if (lquery) {
                sgesvd("O", "S", m, n, X, ldx, work, B, ldb, W, ldw,
                       rdummy, -1, &info1);
                lwrsvd = imax2(mwrsvd, (INT)rdummy[0]);
                olwork = imax2(olwork, n + lwrsvd);
            }
            break;
        case 2:
            /* MWRSDD = 3*MIN(M,N)^2 +
             *          MAX(MAX(M,N),5*MIN(M,N)^2+4*MIN(M,N)) */
            mwrsdd = 3 * imin2(m, n) * imin2(m, n) +
                     imax2(imax2(m, n), 5 * imin2(m, n) * imin2(m, n) + 4 * imin2(m, n));
            mlwork = imax2(mlwork, n + mwrsdd);
            iminwr = 8 * imin2(m, n);
            if (lquery) {
                sgesdd("O", m, n, X, ldx, work, B, ldb, W, ldw,
                       rdummy, -1, iwork, &info1);
                lwrsdd = imax2(mwrsdd, (INT)rdummy[0]);
                olwork = imax2(olwork, n + lwrsdd);
            }
            break;
        case 3:
            sgesvdq("H", "P", "N", "R", "R", m, n, X, ldx, work, Z, ldz,
                    W, ldw, &numrnk, iwork, liwork, rdummy, -1, rdummy2, -1,
                    &info1);
            iminwr = iwork[0];
            mwrsvq = (INT)rdummy[1];
            mlwork = imax2(mlwork, n + mwrsvq + (INT)rdummy2[0]);
            if (lquery) {
                lwrsvq = imax2(mwrsvq, (INT)rdummy[0]);
                olwork = imax2(olwork, n + lwrsvq + (INT)rdummy2[0]);
            }
            break;
        case 4:
            jsvopt = "J";
            /* MWRSVJ = MAX( 7, 2*M+N, 4*N+N*N, 2*N+N*N+6 ) */
            mwrsvj = imax2(imax2(7, 2 * m + n), imax2(4 * n + n * n, 2 * n + n * n + 6));
            mlwork = imax2(mlwork, n + mwrsvj);
            iminwr = imax2(3, m + 3 * n);
            if (lquery) {
                olwork = imax2(olwork, n + mwrsvj);
            }
            break;
        }
        if (wntvec || wntex || (jobz[0] == 'F' || jobz[0] == 'f')) {
            jobzl = "V";
        } else {
            jobzl = "N";
        }
        /* Workspace calculation to the SGEEV call */
        if (jobzl[0] == 'V' || jobzl[0] == 'v') {
            mwrkev = imax2(1, 4 * n);
        } else {
            mwrkev = imax2(1, 3 * n);
        }
        mlwork = imax2(mlwork, n + mwrkev);
        if (lquery) {
            sgeev("N", jobzl, n, S, lds, reig, imeig, W, ldw, W, ldw,
                  rdummy, -1, &info1);
            lwrkev = imax2(mwrkev, (INT)rdummy[0]);
            olwork = imax2(olwork, n + lwrkev);
        }

        if (liwork < iminwr && (!lquery)) *info = -29;
        if (lwork < mlwork && (!lquery)) *info = -27;
    }

    if (*info != 0) {
        xerbla("SGEDMD", -(*info));
        return;
    } else if (lquery) {
        /* Return minimal and optimal workspace sizes */
        iwork[0] = iminwr;
        work[0] = (f32)mlwork;
        work[1] = (f32)olwork;
        return;
    }

    ofl = slamch("O");
    small = slamch("S");
    badxy = 0;

    /* <1> Optional scaling of the snapshots (columns of X, Y) */
    if (sccolx) {
        /* The columns of X will be normalized. */
        *k = 0;
        for (i = 0; i < n; i++) {
            ssum = ONE;
            scale = ZERO;
            slassq(m, &X[i * ldx], 1, &scale, &ssum);
            if (sisnan(scale) || sisnan(ssum)) {
                *k = 0;
                *info = -8;
                xerbla("SGEDMD", -(*info));
                return;
            }
            if ((scale != ZERO) && (ssum != ZERO)) {
                rootsc = sqrtf(ssum);
                tbig = ofl;
                if (rootsc > ONE) tbig = ofl / rootsc;
                if (scale >= tbig) {
                    /* Norm of X(:,i) overflows. */
                    slascl("G", 0, 0, scale, ONE / rootsc, m, 1, &X[i * ldx], m, &info2);
                    work[i] = -scale * (rootsc / (f32)m);
                } else {
                    /* X(:,i) will be scaled to unit 2-norm */
                    work[i] = scale * rootsc;
                    slascl("G", 0, 0, work[i], ONE, m, 1, &X[i * ldx], m, &info2);
                }
            } else {
                work[i] = ZERO;
                *k = *k + 1;
            }
        }
        if (*k == n) {
            /* All columns of X are zero. Return error code -8. */
            *k = 0;
            *info = -8;
            xerbla("SGEDMD", -(*info));
            return;
        }
        for (i = 0; i < n; i++) {
            /* Now, apply the same scaling to the columns of Y. */
            if (work[i] > ZERO) {
                cblas_sscal(m, ONE / work[i], &Y[i * ldy], 1);
            } else if (work[i] < ZERO) {
                slascl("G", 0, 0, -work[i], ONE / (f32)m, m, 1, &Y[i * ldy], m, &info2);
            } else if (Y[cblas_isamax(m, &Y[i * ldy], 1) + i * ldy] != ZERO) {
                /* X(:,i) is zero vector. For consistency, Y(:,i) should also
                 * be zero. */
                badxy = 1;
                if (jobs[0] == 'C' || jobs[0] == 'c')
                    cblas_sscal(m, ZERO, &Y[i * ldy], 1);
            }
        }
    }

    if (sccoly) {
        /* The columns of Y will be normalized. */
        for (i = 0; i < n; i++) {
            ssum = ONE;
            scale = ZERO;
            slassq(m, &Y[i * ldy], 1, &scale, &ssum);
            if (sisnan(scale) || sisnan(ssum)) {
                *k = 0;
                *info = -10;
                xerbla("SGEDMD", -(*info));
                return;
            }
            if (scale != ZERO && (ssum != ZERO)) {
                rootsc = sqrtf(ssum);
                tbig = ofl;
                if (rootsc > ONE) tbig = ofl / rootsc;
                if (scale >= tbig) {
                    /* Norm of Y(:,i) overflows. */
                    slascl("G", 0, 0, scale, ONE / rootsc, m, 1, &Y[i * ldy], m, &info2);
                    work[i] = -scale * (rootsc / (f32)m);
                } else {
                    /* Y(:,i) will be scaled to unit 2-norm */
                    work[i] = scale * rootsc;
                    slascl("G", 0, 0, work[i], ONE, m, 1, &Y[i * ldy], m, &info2);
                }
            } else {
                work[i] = ZERO;
            }
        }
        for (i = 0; i < n; i++) {
            /* Now, apply the same scaling to the columns of X. */
            if (work[i] > ZERO) {
                cblas_sscal(m, ONE / work[i], &X[i * ldx], 1);
            } else if (work[i] < ZERO) {
                slascl("G", 0, 0, -work[i], ONE / (f32)m, m, 1, &X[i * ldx], m, &info2);
            } else if (X[cblas_isamax(m, &X[i * ldx], 1) + i * ldx] != ZERO) {
                /* Y(:,i) is zero vector. */
                badxy = 1;
            }
        }
    }

    /* <2> SVD of the data snapshot matrix X. */
    numrnk = n;
    switch (whtsvd) {
    case 1:
        sgesvd("O", "S", m, n, X, ldx, work, B, ldb, W, ldw,
               &work[n], lwork - n, &info1);
        t_or_n = 'T';
        break;
    case 2:
        sgesdd("O", m, n, X, ldx, work, B, ldb, W, ldw,
               &work[n], lwork - n, iwork, &info1);
        t_or_n = 'T';
        break;
    case 3:
        sgesvdq("H", "P", "N", "R", "R", m, n, X, ldx, work, Z, ldz, W, ldw,
                &numrnk, iwork, liwork, &work[n + imax2(2, m)],
                lwork - n - imax2(2, m), &work[n], imax2(2, m), &info1);
        slacpy("A", m, numrnk, Z, ldz, X, ldx);
        t_or_n = 'T';
        break;
    case 4:
        sgejsv("F", "U", jsvopt, "N", "N", "P", m, n, X, ldx, work, Z, ldz,
               W, ldw, &work[n], lwork - n, iwork, &info1);
        slacpy("A", m, n, Z, ldz, X, ldx);
        t_or_n = 'N';
        xscl1 = work[n];
        xscl2 = work[n + 1];
        if (xscl1 != xscl2) {
            /* Exceptional situation: SGEJSV returned the SVD in scaled form. */
            slascl("G", 0, 0, xscl1, xscl2, m, n, Y, ldy, &info2);
        }
        break;
    default:
        t_or_n = 'T';
        break;
    }

    if (info1 > 0) {
        /* The SVD selected subroutine did not converge. */
        *info = 2;
        return;
    }

    if (work[0] == ZERO) {
        /* The largest computed singular value of (scaled) X is zero. */
        *k = 0;
        *info = -8;
        xerbla("SGEDMD", -(*info));
        return;
    }

    /* <3> Determine the numerical rank of the data snapshots matrix X. */
    switch (nrnk) {
    case -1:
        *k = 1;
        for (i = 1; i < numrnk; i++) {
            if ((work[i] <= work[0] * tol) || (work[i] <= small)) break;
            *k = *k + 1;
        }
        break;
    case -2:
        *k = 1;
        for (i = 0; i < numrnk - 1; i++) {
            if ((work[i + 1] <= work[i] * tol) || (work[i] <= small)) break;
            *k = *k + 1;
        }
        break;
    default:
        *k = 1;
        for (i = 1; i < nrnk; i++) {
            if (work[i] <= small) break;
            *k = *k + 1;
        }
        break;
    }

    /* <4> Compute the Rayleigh quotient S = U^T * A * U. */
    if (t_or_n == 'N') {
        for (i = 0; i < *k; i++) {
            cblas_sscal(n, ONE / work[i], &W[i * ldw], 1);
        }
    } else {
        for (i = 0; i < *k; i++) {
            work[n + i] = ONE / work[i];
        }
        for (j = 0; j < n; j++) {
            for (i = 0; i < *k; i++) {
                W[i + j * ldw] = (work[n + i]) * W[i + j * ldw];
            }
        }
    }

    if (wntref) {
        /* Need A*U(:,1:K)=Y*V_k*inv(diag(WORK(1:K))). */
        cblas_sgemm(CblasColMajor, CblasNoTrans,
                    (t_or_n == 'T') ? CblasTrans : CblasNoTrans,
                    m, *k, n, ONE, Y, ldy, W, ldw, ZERO, Z, ldz);
        slacpy("A", m, *k, Z, ldz, B, ldb);
        cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                    *k, *k, m, ONE, X, ldx, Z, ldz, ZERO, S, lds);
    } else {
        cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                    *k, n, m, ONE, X, ldx, Y, ldy, ZERO, Z, ldz);
        cblas_sgemm(CblasColMajor, CblasNoTrans,
                    (t_or_n == 'T') ? CblasTrans : CblasNoTrans,
                    *k, *k, n, ONE, Z, ldz, W, ldw, ZERO, S, lds);
        if (wntres || wntex) {
            if (t_or_n == 'N') {
                slacpy("A", n, *k, W, ldw, Z, ldz);
            } else {
                slacpy("A", *k, n, W, ldw, Z, ldz);
            }
        }
    }

    /* <5> Compute the Ritz values and (if requested) the right eigenvectors of
     * the Rayleigh quotient. */
    sgeev("N", jobzl, *k, S, lds, reig, imeig, W, ldw, W, ldw,
          &work[n], lwork - n, &info1);

    if (info1 > 0) {
        /* SGEEV failed to compute the eigenvalues and eigenvectors. */
        *info = 3;
        return;
    }

    /* <6> Compute the eigenvectors (if requested) and the residuals (if
     * requested). */
    if (wntvec || wntex) {
        if (wntres) {
            if (wntref) {
                cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                            m, *k, *k, ONE, Z, ldz, W, ldw, ZERO, Y, ldy);
            } else {
                cblas_sgemm(CblasColMajor,
                            (t_or_n == 'T') ? CblasTrans : CblasNoTrans,
                            CblasNoTrans, n, *k, *k, ONE, Z, ldz, W, ldw, ZERO, S, lds);
                cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                            m, *k, n, ONE, Y, ldy, S, lds, ZERO, Z, ldz);
                slacpy("A", m, *k, Z, ldz, Y, ldy);
                if (wntex) slacpy("A", m, *k, Z, ldz, B, ldb);
            }
        } else if (wntex) {
            cblas_sgemm(CblasColMajor,
                        (t_or_n == 'T') ? CblasTrans : CblasNoTrans,
                        CblasNoTrans, n, *k, *k, ONE, Z, ldz, W, ldw, ZERO, S, lds);
            cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                        m, *k, n, ONE, Y, ldy, S, lds, ZERO, B, ldb);
        }

        /* Compute the real form of the Ritz vectors */
        if (wntvec)
            cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                        m, *k, *k, ONE, X, ldx, W, ldw, ZERO, Z, ldz);

        if (wntres) {
            i = 0;
            while (i < *k) {
                if (imeig[i] == ZERO) {
                    /* have a real eigenvalue with real eigenvector */
                    cblas_saxpy(m, -reig[i], &Z[i * ldz], 1, &Y[i * ldy], 1);
                    res[i] = cblas_snrm2(m, &Y[i * ldy], 1);
                    i = i + 1;
                } else {
                    /* Have a complex conjugate pair. */
                    ab[0] = reig[i];
                    ab[1] = -imeig[i];
                    ab[2] = imeig[i];
                    ab[3] = reig[i];
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                m, 2, 2, -ONE, &Z[i * ldz], ldz, ab, 2, ONE,
                                &Y[i * ldy], ldy);
                    res[i] = slange("F", m, 2, &Y[i * ldy], ldy, &work[n]);
                    res[i + 1] = res[i];
                    i = i + 2;
                }
            }
        }
    }

    if (whtsvd == 4) {
        work[n] = xscl1;
        work[n + 1] = xscl2;
    }

    /* Successful exit. */
    if (!badxy) {
        *info = 0;
    } else {
        /* A warning on possible data inconsistency. */
        *info = 4;
    }
}
