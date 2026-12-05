/**
 * @file cgeqp3rk.c
 * @brief CGEQP3RK computes a truncated Householder QR factorization with column pivoting of a complex m-by-n matrix using Level 3 BLAS.
 */

#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CGEQP3RK performs two tasks simultaneously:
 *
 * Task 1: The routine computes a truncated (rank K) or full rank
 * Householder QR factorization with column pivoting of a complex
 * `m`-by-`n` matrix A using Level 3 BLAS. K is the number of columns
 * that were factorized, i.e. factorization rank of the
 * factor R, `K<=min(m,n)`.
 * @rst
 * .. code-block:: text
 *
 *      A * P(K) = Q(K) * R(K)  =
 *
 *            = Q(K) * ( R11(K) R12(K) ) = Q(K) * (   R(K)_approx    )
 *                     ( 0      R22(K) )          ( 0  R(K)_residual ),
 *
 *     where:
 *
 *      P(K)            is an N-by-N permutation matrix;
 *      Q(K)            is an M-by-M unitary matrix;
 *      R(K)_approx   = ( R11(K), R12(K) ) is a rank K approximation of the
 *                        full rank factor R with K-by-K upper-triangular
 *                        R11(K) and K-by-N rectangular R12(K). The diagonal
 *                        entries of R11(K) appear in non-increasing order
 *                        of absolute value, and absolute values of all of
 *                        them exceed the maximum column 2-norm of R22(K)
 *                        up to roundoff error.
 *      R(K)_residual = R22(K) is the residual of a rank K approximation
 *                        of the full rank factor R. It is an
 *                        (M-K)-by-(N-K) rectangular matrix;
 *      0               is an (M-K)-by-K zero matrix.
 * @endrst
 * Task 2: At the same time, the routine overwrites a complex `m`-by-`nrhs`
 * matrix B with  `Q(K)**H * B`  using Level 3 BLAS.
 *
 * The matrices A and B are stored on input in the array `A` as
 * the left and right blocks `A[0:m-1, 0:n-1]` and `A[0:m-1, n:n+nrhs-1]`
 * respectively.
 * @rst
 * .. code-block:: text
 *
 *                                  N     NRHS
 *             array_A   =   M  [ mat_A, mat_B ]
 * @endrst
 * The truncation criteria (i.e. when to stop the factorization)
 * can be any of the following:
 *
 * 1. The input parameter `kmax`, the maximum number of columns
 *    `kmax` to factorize, i.e. the factorization rank is limited
 *    to `kmax`. If `kmax>=min(m,n)`, the criterion is not used.
 * 2. The input parameter `abstol`, the absolute tolerance for
 *    the maximum column 2-norm of the residual matrix R22(K). This
 *    means that the factorization stops if this norm is less or
 *    equal to `abstol`. If `abstol<0.0`, the criterion is not used.
 * 3. The input parameter `reltol`, the tolerance for the maximum
 *    column 2-norm matrix of the residual matrix R22(K) divided
 *    by the maximum column 2-norm of the original matrix A, which
 *    is equal to `abs(R(0,0))`. This means that the factorization stops
 *    when the ratio of the maximum column 2-norm of R22(K) to
 *    the maximum column 2-norm of A is less than or equal to `reltol`.
 *    If `reltol<0.0`, the criterion is not used.
 * 4. In case both stopping criteria `abstol` or `reltol` are not used,
 *    and when the residual matrix R22(K) is a zero matrix in some
 *    factorization step K. ( This stopping criterion is implicit. )
 *
 * The algorithm stops when any of these conditions is first
 * satisfied, otherwise the whole matrix A is factorized.
 *
 * To factorize the whole matrix A, use the values
 * `kmax>=min(m,n)`, `abstol<0.0` and `reltol<0.0`.
 *
 * The routine returns:
 * - Q(K), R(K)_approx = ( R11(K), R12(K) ),
 *   R(K)_residual = R22(K), P(K), i.e. the resulting matrices
 *   of the factorization; P(K) is represented by `jpiv`,
 *   ( if `K=min(m,n)`, R(K)_approx is the full factor R,
 *   and there is no residual matrix R(K)_residual);
 * - `K`, the number of columns that were factorized,
 *   i.e. factorization rank;
 * - `maxc2nrmk`, the maximum column 2-norm of the residual
 *   matrix R(K)_residual = R22(K),
 *   ( if `K=min(m,n)`, `maxc2nrmk=0.0` );
 * - `relmaxc2nrmk` equals `maxc2nrmk` divided by MAXC2NRM, the maximum
 *   column 2-norm of the original matrix A, which is equal
 *   to `abs(R(0,0))`, ( if `K=min(m,n)`, `relmaxc2nrmk=0.0` );
 * - `Q(K)**H * B`, the matrix B with the unitary
 *   transformation `Q(K)**H` applied on the left.
 *
 * The `n`-by-`n` permutation matrix P(K) is stored in a compact form in
 * the integer array `jpiv`. For `0<=j<=n-1`, column j
 * of the matrix A was interchanged with column `jpiv[j]`.
 *
 * The `m`-by-`m` unitary matrix Q is represented as a product
 * of elementary Householder reflectors
 * @rst
 * .. code-block:: text
 *
 *     Q(K) = H(0) *  H(1) * . . . * H(K-1),
 * @endrst
 * where K is the number of columns that were factorized.
 *
 * Each H(j) has the form
 * @rst
 * .. code-block:: text
 *
 *     H(j) = I - tau * v * v**H,
 * @endrst
 * where `0<=j<=K-1` and
 * - I is an `m`-by-`m` identity matrix,
 * - tau is a complex scalar,
 * - v is a complex vector with `v[0:j-1]=0` and `v[j]=1`.
 *
 * `v[j+1:m-1]` is stored on exit in `A[j+1:m-1, j]` and tau in `tau[j]`.
 *
 * See the Further Details section for more information.
 *
 * @param[in]     m            The number of rows of the matrix A. `m>=0`.
 * @param[in]     n            The number of columns of the matrix A. `n>=0`.
 * @param[in]     nrhs         The number of right hand sides, i.e. the number of
 *                             columns of the matrix B. `nrhs>=0`.
 * @param[in]     kmax         The first factorization stopping criterion. `kmax>=0`.
 *                             The maximum number of columns of the matrix A to factorize,
 *                             i.e. the maximum factorization rank.
 *                             - If `kmax>=min(m,n)`, then this stopping criterion
 *                               is not used, the routine factorizes columns
 *                               depending on `abstol` and `reltol`.
 *                             - If `kmax=0`, then this stopping criterion is
 *                               satisfied on input and the routine exits immediately.
 *                               This means that the factorization is not performed,
 *                               the matrices A and B are not modified, and
 *                               the matrix A is itself the residual.
 * @param[in]     abstol       The second factorization stopping criterion, cannot be NaN.
 *                             The absolute tolerance (stopping threshold) for
 *                             maximum column 2-norm of the residual matrix R22(K).
 *                             The algorithm converges (stops the factorization) when
 *                             the maximum column 2-norm of the residual matrix R22(K)
 *                             is less than or equal to `abstol`. Let `SAFMIN=SLAMCH('S')`.
 *                             - If `abstol` is NaN, then no computation is performed
 *                               and an error message ( `info=-5` ) is issued
 *                               by XERBLA.
 *                             - If `abstol<0.0`, then this stopping criterion is not
 *                               used, the routine factorizes columns depending
 *                               on `kmax` and `reltol`.
 *                               This includes the case `abstol=-Inf`.
 *                             - If `0.0<=abstol<2*SAFMIN`, then `abstol=2*SAFMIN`
 *                               is used. This includes the case `abstol=-0.0`.
 *                             - If `2*SAFMIN<=abstol` then the input value
 *                               of `abstol` is used.
 *                             .
 *                             Let MAXC2NRM be the maximum column 2-norm of the
 *                             whole original matrix A.
 *                             If `abstol` chosen above is `>=MAXC2NRM`, then this
 *                             stopping criterion is satisfied on input and routine exits
 *                             immediately after MAXC2NRM is computed. The routine
 *                             returns MAXC2NRM in `maxc2nrmk`,
 *                             and 1.0 in `relmaxc2nrmk`.
 *                             This includes the case `abstol=+Inf`. This means that the
 *                             factorization is not performed, the matrices A and B are not
 *                             modified, and the matrix A is itself the residual.
 * @param[in]     reltol       The third factorization stopping criterion, cannot be NaN.
 *                             The tolerance (stopping threshold) for the ratio
 *                             `abs(R(K,K))/abs(R(0,0))` of the maximum column 2-norm of
 *                             the residual matrix R22(K) to the maximum column 2-norm of
 *                             the original matrix A. The algorithm converges (stops the
 *                             factorization), when `abs(R(K,K))/abs(R(0,0))` is less
 *                             than or equal to `reltol`. Let `EPS=SLAMCH('E')`.
 *                             - If `reltol` is NaN, then no computation is performed
 *                               and an error message ( `info=-6` ) is issued
 *                               by XERBLA.
 *                             - If `reltol<0.0`, then this stopping criterion is not
 *                               used, the routine factorizes columns depending
 *                               on `kmax` and `abstol`.
 *                               This includes the case `reltol=-Inf`.
 *                             - If `0.0<=reltol<EPS`, then `reltol=EPS` is used.
 *                               This includes the case `reltol=-0.0`.
 *                             - If `EPS<=reltol` then the input value of `reltol`
 *                               is used.
 *                             .
 *                             Let MAXC2NRM be the maximum column 2-norm of the
 *                             whole original matrix A.
 *                             If `reltol` chosen above is `>=1.0`, then this stopping
 *                             criterion is satisfied on input and routine exits
 *                             immediately after MAXC2NRM is computed.
 *                             The routine returns MAXC2NRM in `maxc2nrmk`,
 *                             and 1.0 in `relmaxc2nrmk`.
 *                             This includes the case `reltol=+Inf`. This means that the
 *                             factorization is not performed, the matrices A and B are not
 *                             modified, and the matrix A is itself the residual.
 *                             NOTE: We recommend that `reltol` satisfy
 *                             `min(10*max(m,n)*EPS, sqrt(EPS))<=reltol`.
 * @param[in,out] A            Array of dimension `(lda,n+nrhs)`.
 *                             @rst
 *                             On entry:
 *
 *                             a) The subarray ``A[0:m-1, 0:n-1]`` contains the m-by-n matrix A.
 *                             b) The subarray ``A[0:m-1, n:n+nrhs-1]`` contains the m-by-nrhs
 *                                matrix B.
 *
 *                             .. code-block:: text
 *
 *                                                     N     NRHS
 *                                 array_A   =   M  [ mat_A, mat_B ]
 *
 *                             On exit:
 *
 *                             a) The subarray ``A[0:m-1, 0:n-1]`` contains parts of the factors
 *                                of the matrix A:
 *
 *                                1) If ``K = 0``, ``A[0:m-1, 0:n-1]`` contains the original matrix A.
 *                                2) If ``K > 0``, ``A[0:m-1, 0:n-1]`` contains parts of the
 *                                   factors:
 *
 *                                   1. The elements below the diagonal of the subarray
 *                                      ``A[0:m-1, 0:K-1]`` together with ``tau[0:K-1]`` represent the
 *                                      unitary matrix Q(K) as a product of K Householder
 *                                      elementary reflectors.
 *
 *                                   2. The elements on and above the diagonal of
 *                                      the subarray ``A[0:K-1, 0:n-1]`` contain K-by-n
 *                                      upper-trapezoidal matrix
 *                                      R(K)_approx = ( R11(K), R12(K) ).
 *                                      NOTE: If K=min(m,n), i.e. full rank factorization,
 *                                      then R_approx(K) is the full factor R which
 *                                      is upper-trapezoidal. If, in addition, m>=n,
 *                                      then R is upper-triangular.
 *
 *                                   3. The subarray ``A[K:m-1, K:n-1]`` contains (m-K)-by-(n-K)
 *                                      rectangular matrix R(K)_residual = R22(K).
 *
 *                             b) If ``nrhs > 0``, the subarray ``A[0:m-1, n:n+nrhs-1]`` contains
 *                                the m-by-nrhs product ``Q(K)**H * B``.
 *                             @endrst
 * @param[in]     lda          The leading dimension of the array A. `lda>=max(1,m)`.
 *                             This is the leading dimension for both matrices, A and B.
 * @param[out]    K            Factorization rank of the matrix A, i.e. the rank of
 *                             the factor R, which is the same as the number of non-zero
 *                             rows of the factor R. `0<=K<=min(m,kmax,n)`.
 *                             K also represents the number of non-zero Householder
 *                             vectors.
 *                             NOTE: If `K=0`,
 *                             - the arrays A and B are not modified;
 *                             - the array `tau[0:min(m,n)-1]` is set to ZERO,
 *                               if the matrix A does not contain NaN,
 *                               otherwise the elements `tau[0:min(m,n)-1]`
 *                               are undefined;
 *                             - the elements of the array `jpiv` are set
 *                               as follows: for `j=0:n-1`, `jpiv[j]=j`.
 * @param[out]    maxc2nrmk    The maximum column 2-norm of the residual matrix R22(K),
 *                             when the factorization stopped at rank K. `maxc2nrmk>=0`.
 *                             - If `K=0`, i.e. the factorization was not performed,
 *                               the matrix A was not modified and is itself a residual
 *                               matrix, then `maxc2nrmk` equals the maximum column 2-norm
 *                               of the original matrix A.
 *                             - If `0<K<min(m,n)`, then `maxc2nrmk` is returned.
 *                             - If `K=min(m,n)`, i.e. the whole matrix A was
 *                               factorized and there is no residual matrix,
 *                               then `maxc2nrmk=0.0`.
 *                             .
 *                             NOTE: `maxc2nrmk` in the factorization step K would equal
 *                             R(K,K) in the next factorization step K+1.
 * @param[out]    relmaxc2nrmk The ratio `maxc2nrmk/MAXC2NRM` of the maximum column
 *                             2-norm of the residual matrix R22(K) (when the factorization
 *                             stopped at rank K) to the maximum column 2-norm of the
 *                             whole original matrix A. `relmaxc2nrmk>=0`.
 *                             - If `K=0`, i.e. the factorization was not performed,
 *                               the matrix A was not modified and is itself a residual
 *                               matrix, then `relmaxc2nrmk=1.0`.
 *                             - If `0<K<min(m,n)`, then
 *                               `relmaxc2nrmk=maxc2nrmk/MAXC2NRM` is returned.
 *                             - If `K=min(m,n)`, i.e. the whole matrix A was
 *                               factorized and there is no residual matrix,
 *                               then `relmaxc2nrmk=0.0`.
 *                             .
 *                             NOTE: `relmaxc2nrmk` in the factorization step K would equal
 *                             `abs(R(K,K))/abs(R(0,0))` in the next factorization
 *                             step K+1.
 * @param[out]    jpiv         Array of dimension `n`.
 *                             Column pivot indices. For `0<=j<=n-1`, column j
 *                             of the matrix A was interchanged with column `jpiv[j]`.
 *                             The elements of the array `jpiv[0:n-1]` are always set
 *                             by the routine, for example, even when no columns
 *                             were factorized, i.e. when `K=0`, the elements are
 *                             set as `jpiv[j]=j` for `j=0:n-1`.
 * @param[out]    tau          Array of dimension `min(m,n)`.
 *                             The scalar factors of the elementary reflectors.
 *                             If `0<K<=min(m,n)`, only the elements `tau[0:K-1]` of
 *                             the array `tau` are modified by the factorization.
 *                             After the factorization computed, if no NaN was found
 *                             during the factorization, the remaining elements
 *                             `tau[K:min(m,n)-1]` are set to zero, otherwise the
 *                             elements `tau[K:min(m,n)-1]` are not set and therefore
 *                             undefined.
 *                             ( If `K=0`, all elements of `tau` are set to zero, if
 *                             the matrix A does not contain NaN. )
 * @param[out]    work         Array of dimension `max(1,lwork)`.
 *                             On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork        The dimension of the array `work`.
 *                             `lwork>=1`, if `min(m,n)=0`, and
 *                             `lwork>=n+nrhs-1`, otherwise.
 *                             For optimal performance `lwork>=2*n+nb*(n+nrhs+1)`,
 *                             where `nb` is the optimal block size for CGEQP3RK returned
 *                             by ILAENV. Minimal block size MINNB=2.
 *                             NOTE: The decision, whether to use unblocked BLAS 2
 *                             or blocked BLAS 3 code is based not only on the dimension
 *                             `lwork` of the available workspace `work`, but also on the
 *                             matrix A dimension `n` via crossover point NX returned
 *                             by ILAENV. (For `n` less than NX, unblocked code should be
 *                             used.)
 *                             If `lwork=-1`, then a workspace query is assumed;
 *                             the routine only calculates the optimal size of the `work`
 *                             array, returns this value as the first entry of the `work`
 *                             array, and no error message related to `lwork` is issued
 *                             by XERBLA.
 * @param[out]    rwork        Array of dimension `2*n`.
 * @param[out]    iwork        Array of dimension `n-1`.
 *                             Is a work array. ( `iwork` is used to store indices
 *                             of "bad" columns for norm downdating in the residual
 *                             matrix in the blocked step auxiliary subroutine CLAQP3RK ).
 * @param[out]    info
 *                             - `info=0`: successful exit.
 *                             - `info<0`: if `info=-i`, the i-th argument had an
 *                               illegal value.
 *                             - If `info=j_1`, where `1<=j_1<=n`, then NaN was
 *                               detected and the routine stops the computation.
 *                               The j_1-th column of the matrix A or the j_1-th
 *                               element of array `tau` contains the first occurrence
 *                               of NaN in the factorization step K+1 ( when K columns
 *                               have been factorized ).
 *                               On exit: `K` is set to the number of
 *                               factorized columns without exception;
 *                               `maxc2nrmk` is set to NaN;
 *                               `relmaxc2nrmk` is set to NaN;
 *                               `tau[K:min(m,n)-1]` is not set and contains undefined
 *                               elements. If `j_1=K+1`, `tau[K]` may contain NaN.
 *                             - If `info=j_2`, where `n+1<=j_2<=2*n`, then no NaN
 *                               was detected, but +Inf (or -Inf) was detected and
 *                               the routine continues the computation until completion.
 *                               The (j_2-n)-th column of the matrix A contains the first
 *                               occurrence of +Inf (or -Inf) in the factorization
 *                               step K+1 ( when K columns have been factorized ).
 *
 * @par Further Details:
 * @rst
 * CGEQP3RK is based on the same BLAS3 Householder QR factorization
 * algorithm with column pivoting as in CGEQP3 routine which uses
 * CLARFG routine to generate Householder reflectors
 * for QR factorization.
 *
 * We can also write:
 *
 * .. code-block:: text
 *
 *     A = A_approx(K) + A_residual(K)
 *
 * The low rank approximation matrix A(K)_approx from
 * the truncated QR factorization of rank K of the matrix A is:
 *
 * .. code-block:: text
 *
 *     A(K)_approx = Q(K) * ( R(K)_approx ) * P(K)**T
 *                          (     0     0 )
 *
 *                 = Q(K) * ( R11(K) R12(K) ) * P(K)**T
 *                          (      0      0 )
 *
 * The residual A_residual(K) of the matrix A is:
 *
 * .. code-block:: text
 *
 *     A_residual(K) = Q(K) * ( 0              0 ) * P(K)**T =
 *                            ( 0  R(K)_residual )
 *
 *                   = Q(K) * ( 0        0 ) * P(K)**T
 *                            ( 0   R22(K) )
 *
 * The truncated (rank K) factorization guarantees that
 * the maximum column 2-norm of A_residual(K) is less than
 * or equal to ``maxc2nrmk`` up to roundoff error.
 *
 * NOTE: An approximation of the null vectors
 * of A can be easily computed from R11(K)
 * and R12(K):
 *
 * .. code-block:: text
 *
 *     Null( A(K) )_approx = P * ( inv(R11(K)) * R12(K) )
 *                               (         -I           )
 * @endrst
 *
 * @par References:
 * @rst
 * [1] A Level 3 BLAS QR factorization algorithm with column pivoting developed in 1996.
 * G. Quintana-Orti, Depto. de Informatica, Universidad Jaime I, Spain.
 * X. Sun, Computer Science Dept., Duke University, USA.
 * C. H. Bischof, Math. and Comp. Sci. Div., Argonne National Lab, USA.
 * A BLAS-3 version of the QR factorization with column pivoting.
 * LAPACK Working Note 114
 * https://www.netlib.org/lapack/lawnspdf/lawn114.pdf
 * and in
 * SIAM J. Sci. Comput., 19(5):1486-1494, Sept. 1998.
 * https://doi.org/10.1137/S1064827595296732
 *
 * [2] A partial column norm updating strategy developed in 2006.
 * Z. Drmac and Z. Bujanovic, Dept. of Math., University of Zagreb, Croatia.
 * On the failure of rank revealing QR factorization software -- a case study.
 * LAPACK Working Note 176.
 * https://www.netlib.org/lapack/lawnspdf/lawn176.pdf
 * and in
 * ACM Trans. Math. Softw. 35, 2, Article 12 (July 2008), 28 pages.
 * https://doi.org/10.1145/1377612.1377616
 * @endrst
 */
void cgeqp3rk(
    const INT m,
    const INT n,
    const INT nrhs,
    const INT kmax,
    f32 abstol,
    f32 reltol,
    c64* restrict A,
    const INT lda,
    INT* K,
    f32* maxc2nrmk,
    f32* relmaxc2nrmk,
    INT* restrict jpiv,
    c64* restrict tau,
    c64* restrict work,
    const INT lwork,
    f32* restrict rwork,
    INT* restrict iwork,
    INT* info)
{
    INT lquery, done;
    INT iinfo, ioffset, iws, j, jb, jbf, jmaxb, jmax, jmaxc2nrm;
    INT kp1, lwkopt, minmn, n_sub, nb, nbmin, nx, kf;
    f32 eps, hugeval, maxc2nrm, safmin;

    *info = 0;
    lquery = (lwork == -1);
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (nrhs < 0) {
        *info = -3;
    } else if (kmax < 0) {
        *info = -4;
    } else if (sisnan(abstol)) {
        *info = -5;
    } else if (sisnan(reltol)) {
        *info = -6;
    } else if (lda < (1 > m ? 1 : m)) {
        *info = -8;
    }

    if (*info == 0) {
        minmn = (m < n) ? m : n;
        if (minmn == 0) {
            iws = 1;
            lwkopt = 1;
        } else {
            iws = n + nrhs - 1;
            nb = lapack_get_nb("GEQP3RK");
            lwkopt = 2 * n + nb * (n + nrhs + 1);
        }
        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);

        if (lwork < iws && !lquery) {
            *info = -15;
        }
    }

    if (*info != 0) {
        xerbla("CGEQP3RK", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (minmn == 0) {
        *K = 0;
        *maxc2nrmk = 0.0f;
        *relmaxc2nrmk = 0.0f;
        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
        return;
    }

    for (j = 0; j < n; j++) {
        jpiv[j] = j;
    }

    for (j = 0; j < n; j++) {
        rwork[j] = cblas_scnrm2(m, &A[0 + j * lda], 1);
        rwork[n + j] = rwork[j];
    }

    kp1 = cblas_isamax(n, &rwork[0], 1);
    maxc2nrm = rwork[kp1];

    if (sisnan(maxc2nrm)) {

        *K = 0;
        *info = kp1 + 1;

        *maxc2nrmk = maxc2nrm;
        *relmaxc2nrmk = maxc2nrm;

        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
        return;
    }

    if (maxc2nrm == 0.0f) {

        *K = 0;
        *maxc2nrmk = 0.0f;
        *relmaxc2nrmk = 0.0f;

        for (j = 0; j < minmn; j++) {
            tau[j] = CMPLXF(0.0f, 0.0f);
        }

        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
        return;

    }

    hugeval = slamch("O");

    if (maxc2nrm > hugeval) {

        *info = n + kp1 + 1;

    }

    if (kmax == 0) {
        *K = 0;
        *maxc2nrmk = maxc2nrm;
        *relmaxc2nrmk = 1.0f;
        for (j = 0; j < minmn; j++) {
            tau[j] = CMPLXF(0.0f, 0.0f);
        }
        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
        return;
    }

    eps = slamch("E");

    if (abstol >= 0.0f) {
        safmin = slamch("S");
        abstol = (abstol > 2.0f * safmin) ? abstol : (2.0f * safmin);
    }

    if (reltol >= 0.0f) {
        reltol = (reltol > eps) ? reltol : eps;
    }

    jmax = (kmax < minmn) ? kmax : minmn;

    if (maxc2nrm <= abstol || 1.0f <= reltol) {

        *K = 0;
        *maxc2nrmk = maxc2nrm;
        *relmaxc2nrmk = 1.0f;

        for (j = 0; j < minmn; j++) {
            tau[j] = CMPLXF(0.0f, 0.0f);
        }

        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
        return;
    }

    nbmin = 2;
    nx = 0;

    if (nb > 1 && nb < minmn) {

        nx = lapack_get_nx("GEQP3RK");
        if (nx < 0) nx = 0;

        if (nx < minmn) {

            if (lwork < lwkopt) {

                nb = (lwork - 2 * n) / (n + nrhs + 1);
                nbmin = lapack_get_nbmin("GEQP3RK");
                if (nbmin < 2) nbmin = 2;

            }
        }
    }

    done = 0;

    j = 0;

    jmaxb = (kmax < minmn - nx) ? kmax : (minmn - nx);

    if (nb >= nbmin && nb < jmax && jmaxb > 0) {

        while (j < jmaxb) {

            jb = (nb < jmaxb - j) ? nb : (jmaxb - j);
            n_sub = n - j;
            ioffset = j;

            claqp3rk(m, n_sub, nrhs, ioffset, &jb, abstol,
                     reltol, kp1, maxc2nrm, &A[0 + j * lda], lda,
                     &done, &jbf, maxc2nrmk, relmaxc2nrmk,
                     &jpiv[j], &tau[j],
                     &rwork[j], &rwork[n + j],
                     &work[0], &work[jb],
                     n + nrhs - j, iwork, &iinfo);

            if (iinfo > n_sub && *info == 0) {
                *info = 2 * ioffset + iinfo;
            }

            if (done) {

                *K = ioffset + jbf;

                if (iinfo <= n_sub && iinfo > 0) {
                    *info = ioffset + iinfo;
                }

                work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);

                return;

            }

            j = j + jbf;

        }

    }

    if (j < jmax) {

        n_sub = n - j;
        ioffset = j;

        claqp2rk(m, n_sub, nrhs, ioffset, jmax - j,
                 abstol, reltol, kp1, maxc2nrm, &A[0 + j * lda], lda,
                 &kf, maxc2nrmk, relmaxc2nrmk, &jpiv[j],
                 &tau[j], &rwork[j], &rwork[n + j],
                 &work[0], &iinfo);

        *K = j + kf;

        if (iinfo > n_sub && *info == 0) {
            *info = 2 * ioffset + iinfo;
        } else if (iinfo <= n_sub && iinfo > 0) {
            *info = ioffset + iinfo;
        }

    } else {

        *K = jmax;

        if (*K < minmn) {
            jmaxc2nrm = *K + cblas_isamax(n - *K, &rwork[*K], 1);
            *maxc2nrmk = rwork[jmaxc2nrm];
            if (*K == 0) {
                *relmaxc2nrmk = 1.0f;
            } else {
                *relmaxc2nrmk = *maxc2nrmk / maxc2nrm;
            }

            for (j = *K; j < minmn; j++) {
                tau[j] = CMPLXF(0.0f, 0.0f);
            }

        }

    }

    work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
}
