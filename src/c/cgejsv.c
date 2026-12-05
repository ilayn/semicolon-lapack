/**
 * @file cgejsv.c
 * @brief CGEJSV computes the SVD of a complex M-by-N matrix using preconditioned
 *        Jacobi rotations with sophisticated preprocessing for high accuracy.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"

static const f32 ZERO = 0.0f;
static const f32 ONE = 1.0f;
static const c64 CZERO = CMPLXF(0.0f, 0.0f);
static const c64 CONE = CMPLXF(1.0f, 0.0f);

/** @cond */
static inline INT max3i(INT a, INT b, INT c) {
    INT m = (a > b) ? a : b;
    return (m > c) ? m : c;
}

static inline INT max5i(INT a, INT b, INT c, INT d, INT e) {
    INT m = (a > b) ? a : b;
    m = (m > c) ? m : c;
    m = (m > d) ? m : d;
    return (m > e) ? m : e;
}
/** @endcond */

/**
 * CGEJSV computes the singular value decomposition (SVD) of a complex `m`-by-`n`
 * matrix [A], where `m>=n`. The SVD of [A] is written as
 * @rst
 * .. code-block:: text
 *
 *     [A] = [U] * [SIGMA] * [V]^*,
 * @endrst
 * where [SIGMA] is an N-by-N (M-by-N) matrix which is zero except for its N
 * diagonal elements, [U] is an M-by-N (or M-by-M) unitary matrix, and
 * [V] is an N-by-N unitary matrix. The diagonal elements of [SIGMA] are
 * the singular values of [A]. The columns of [U] and [V] are the left and
 * the right singular vectors of [A], respectively. The matrices [U] and [V]
 * are computed and stored in the arrays `U` and `V`, respectively. The diagonal
 * of [SIGMA] is computed and stored in the array `SVA`.
 *
 * @param[in]     joba    Specifies the level of accuracy:
 *                        - `'C'`: This option works well (high relative accuracy) if
 *                          `A = B * D`, with well-conditioned B and arbitrary diagonal
 *                          matrix D. The accuracy cannot be spoiled by COLUMN scaling.
 *                          The accuracy of the computed output depends on the condition
 *                          of B, and the procedure aims at the best theoretical accuracy.
 *                          The relative error `max_{i=1:N}|d sigma_i| / sigma_i` is
 *                          bounded by `f(M,N)*epsilon*cond(B)`, independent of D.
 *                          The input matrix is preprocessed with the QRF with column
 *                          pivoting. This initial preprocessing and preconditioning by
 *                          a rank revealing QR factorization is common for all values of
 *                          `joba`. Additional actions are specified as follows:
 *                        - `'E'`: Computation as with `'C'` with an additional estimate of
 *                          the condition number of B. It provides a realistic error bound.
 *                        - `'F'`: If `A = D1 * C * D2` with ill-conditioned diagonal
 *                          scalings D1, D2, and well-conditioned matrix C, this option
 *                          gives higher accuracy than the `'C'` option. If the structure
 *                          of the input matrix is not known, and relative accuracy is
 *                          desirable, then this option is advisable. The input matrix A
 *                          is preprocessed with QR factorization with FULL (row and
 *                          column) pivoting.
 *                        - `'G'`: Computation as with `'F'` with an additional estimate of
 *                          the condition number of B, where `A=B*D`. If A has heavily
 *                          weighted rows, then using this condition number gives too
 *                          pessimistic error bound.
 *                        - `'A'`: Small singular values are not well determined by the data
 *                          and are considered as noisy; the matrix is treated as
 *                          numerically rank deficient. The error in the computed
 *                          singular values is bounded by `f(m,n)*epsilon*||A||`.
 *                          The computed SVD `A = U * S * V^*` restores A up to
 *                          `f(m,n)*epsilon*||A||`.
 *                          This gives the procedure the licence to discard (set to zero)
 *                          all singular values below `N*epsilon*||A||`.
 *                        - `'R'`: Similar as in `'A'`. Rank revealing property of the
 *                          initial QR factorization is used do reveal (using triangular
 *                          factor) a gap `sigma_{r+1} < epsilon * sigma_r` in which case
 *                          the numerical RANK is declared to be r. The SVD is computed
 *                          with absolute error bounds, but more accurately than with `'A'`.
 * @param[in]     jobu    Specifies whether to compute the columns of U:
 *                        - `'U'`: N columns of U are returned in the array `U`.
 *                        - `'F'`: full set of M left sing. vectors is returned in the
 *                          array `U`.
 *                        - `'W'`: `U` may be used as workspace of length `m*n`. See the
 *                          description of `U`.
 *                        - `'N'`: U is not computed.
 * @param[in]     jobv    Specifies whether to compute the matrix V:
 *                        - `'V'`: N columns of V are returned in the array `V`; Jacobi
 *                          rotations are not explicitly accumulated.
 *                        - `'J'`: N columns of V are returned in the array `V`, but they
 *                          are computed as the product of Jacobi rotations, if `jobt='N'`.
 *                        - `'W'`: `V` may be used as workspace of length `n*n`. See the
 *                          description of `V`.
 *                        - `'N'`: V is not computed.
 * @param[in]     jobr    Specifies the RANGE for the singular values. Issues the licence to
 *                        set to zero small positive singular values if they are outside
 *                        specified range. If `A!=0` is scaled so that the largest singular
 *                        value of c*A is around SQRT(BIG), `BIG=SLAMCH('O')`, then `jobr`
 *                        issues the licence to kill columns of A whose norm in c*A is less
 *                        than SQRT(SFMIN) (for `jobr='R'`), or less than `SMALL=SFMIN/EPSLN`,
 *                        where `SFMIN=SLAMCH('S')`, `EPSLN=SLAMCH('E')`.
 *                        - `'N'`: Do not kill small columns of c*A. This option assumes
 *                          that BLAS and QR factorizations and triangular solvers are
 *                          implemented to work in that range. If the condition of A
 *                          is greater than BIG, use CGESVJ.
 *                        - `'R'`: RESTRICTED range for sigma(c*A) is [SQRT(SFMIN), SQRT(BIG)]
 *                          (roughly, as described above). This option is recommended.
 *                        .
 *                        For computing the singular values in the FULL range [SFMIN,BIG]
 *                        use CGESVJ.
 * @param[in]     jobt    If the matrix is square then the procedure may determine to use
 *                        transposed A if A^* seems to be better with respect to convergence.
 *                        If the matrix is not square, `jobt` is ignored.
 *                        The decision is based on two values of entropy over the adjoint
 *                        orbit of `A^* * A`. See the descriptions of `rwork[5]` and `rwork[6]`.
 *                        - `'T'`: transpose if entropy test indicates possibly faster
 *                          convergence of Jacobi process if A^* is taken as input. If A is
 *                          replaced with A^*, then the row pivoting is included
 *                          automatically.
 *                        - `'N'`: do not speculate.
 *                        .
 *                        The option `'T'` can be used to compute only the singular values, or
 *                        the full SVD (U, SIGMA and V). For only one set of singular vectors
 *                        (U or V), the caller should provide both `U` and `V`, as one of the
 *                        matrices is used as workspace if the matrix A is transposed.
 *                        The implementer can easily remove this constraint and make the
 *                        code more complicated. See the descriptions of `U` and `V`.
 *                        In general, this option is considered experimental, and `'N'` should
 *                        be preferred. This is subject to changes in the future.
 * @param[in]     jobp    Issues the licence to introduce structured perturbations to drown
 *                        denormalized numbers. This licence should be active if the
 *                        denormals are poorly implemented, causing slow computation,
 *                        especially in cases of fast convergence (!). For details see [1,2].
 *                        For the sake of simplicity, this perturbations are included only
 *                        when the full SVD or only the singular values are requested. The
 *                        implementer/user can easily add the perturbation for the cases of
 *                        computing one set of singular vectors.
 *                        - `'P'`: introduce perturbation
 *                        - `'N'`: do not perturb
 * @param[in]     m       The number of rows of the input matrix `A`. `m>=0`.
 * @param[in]     n       The number of columns of the input matrix `A`. `m>=n>=0`.
 * @param[in,out] A       Array of dimension `(lda,n)`.
 *                        On entry, the `m`-by-`n` matrix `A`.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    SVA     Array of dimension `n`.
 *                        On exit,
 *                        - For `rwork[0]/rwork[1]` = ONE: The singular values of A. During
 *                          the computation `SVA` contains Euclidean column norms of the
 *                          iterated matrices in the array `A`.
 *                        - For `rwork[0]!=rwork[1]`: The singular values of A are
 *                          `(rwork[0]/rwork[1]) * SVA[0:n-1]`. This factored form is used if
 *                          sigma_max(A) overflows or if small singular values have been
 *                          saved from underflow by scaling the input matrix A.
 *                        - If `jobr='R'` then some of the singular values may be returned
 *                          as exact zeros obtained by "set to zero" because they are
 *                          below the numerical rank threshold or are denormalized numbers.
 * @param[out]    U       Array of dimension `(ldu,n)`.
 *                        - If `jobu='U'`, then `U` contains on exit the `m`-by-`n` matrix of
 *                          the left singular vectors.
 *                        - If `jobu='F'`, then `U` contains on exit the `m`-by-`m` matrix of
 *                          the left singular vectors, including an ONB
 *                          of the orthogonal complement of the Range(A).
 *                        - If `jobu='W'` and (`jobv='V'` and `jobt='T'` and `m=n`),
 *                          then `U` is used as workspace if the procedure
 *                          replaces A with A^*. In that case, [V] is computed
 *                          in `U` as left singular vectors of A^* and then
 *                          copied back to the `V` array. This `'W'` option is just
 *                          a reminder to the caller that in this case `U` is
 *                          reserved as workspace of length `n*n`.
 *                        - If `jobu='N'`, `U` is not referenced, unless `jobt='T'`.
 * @param[in]     ldu     The leading dimension of the array `U`, `ldu>=1`.
 *                        If `jobu='U'` or `'F'` or `'W'`, then `ldu>=m`.
 * @param[out]    V       Array of dimension `(ldv,n)`.
 *                        - If `jobv='V'`, `'J'` then `V` contains on exit the `n`-by-`n`
 *                          matrix of the right singular vectors;
 *                        - If `jobv='W'`, and (`jobu='U'` and `jobt='T'` and `m=n`),
 *                          then `V` is used as workspace if the procedure
 *                          replaces A with A^*. In that case, [U] is computed
 *                          in `V` as right singular vectors of A^* and then
 *                          copied back to the `U` array. This `'W'` option is just
 *                          a reminder to the caller that in this case `V` is
 *                          reserved as workspace of length `n*n`.
 *                        - If `jobv='N'`, `V` is not referenced, unless `jobt='T'`.
 * @param[in]     ldv     The leading dimension of the array `V`, `ldv>=1`.
 *                        If `jobv='V'` or `'J'` or `'W'`, then `ldv>=n`.
 * @param[out]    cwork   Array of dimension `max(2,lwork)`.
 *                        If the call to CGEJSV is a workspace query (indicated by `lwork=-1`
 *                        or `lrwork=-1`), then on exit `cwork[0]` contains the required
 *                        length of `cwork` for the job parameters used in the call.
 * @param[in]     lwork   Length of `cwork` to confirm proper allocation of workspace.
 *                        `lwork` depends on the job:
 *                        @rst
 *                        .. code-block:: text
 *
 *                            1. If only SIGMA is needed ( jobu = 'N', jobv = 'N' ) and
 *                              1.1 .. no scaled condition estimate required (joba != 'E' and joba != 'G'):
 *                                 lwork >= 2*n+1. This is the minimal requirement.
 *                                 ->> For optimal performance (blocked code) the optimal value
 *                                 is lwork >= n + (n+1)*NB. Here NB is the optimal
 *                                 block size for CGEQP3 and CGEQRF.
 *                                 In general, optimal lwork is computed as
 *                                 lwork >= max(n+LWORK(CGEQP3),n+LWORK(CGEQRF), LWORK(CGESVJ)).
 *                              1.2. .. an estimate of the scaled condition number of A is
 *                                 required (joba='E', or 'G'). In this case, lwork the minimal
 *                                 requirement is lwork >= n*n + 2*n.
 *                                 ->> For optimal performance (blocked code) the optimal value
 *                                 is lwork >= max(n+(n+1)*NB, n*n+2*n)=n**2+2*n.
 *                                 In general, the optimal length lwork is computed as
 *                                 lwork >= max(n+LWORK(CGEQP3),n+LWORK(CGEQRF), LWORK(CGESVJ),
 *                                              n*n+LWORK(CPOCON)).
 *                            2. If SIGMA and the right singular vectors are needed (jobv = 'V'),
 *                               (jobu = 'N')
 *                              2.1   .. no scaled condition estimate requested (JOBE = 'N'):
 *                              -> the minimal requirement is lwork >= 3*n.
 *                              -> For optimal performance,
 *                                 lwork >= max(n+(n+1)*NB, 2*n+n*NB)=2*n+n*NB,
 *                                 where NB is the optimal block size for CGEQP3, CGEQRF, CGELQF,
 *                                 CUNMLQ. In general, the optimal length lwork is computed as
 *                                 lwork >= max(n+LWORK(CGEQP3), n+LWORK(CGESVJ),
 *                                         n+LWORK(CGELQF), 2*n+LWORK(CGEQRF), n+LWORK(CUNMLQ)).
 *                              2.2 .. an estimate of the scaled condition number of A is
 *                                 required (joba='E', or 'G').
 *                              -> the minimal requirement is lwork >= 3*n.
 *                              -> For optimal performance,
 *                                 lwork >= max(n+(n+1)*NB, 2*n,2*n+n*NB)=2*n+n*NB,
 *                                 where NB is the optimal block size for CGEQP3, CGEQRF, CGELQF,
 *                                 CUNMLQ. In general, the optimal length lwork is computed as
 *                                 lwork >= max(n+LWORK(CGEQP3), LWORK(CPOCON), n+LWORK(CGESVJ),
 *                                         n+LWORK(CGELQF), 2*n+LWORK(CGEQRF), n+LWORK(CUNMLQ)).
 *                            3. If SIGMA and the left singular vectors are needed
 *                              3.1  .. no scaled condition estimate requested (JOBE = 'N'):
 *                              -> the minimal requirement is lwork >= 3*n.
 *                              -> For optimal performance:
 *                                 if jobu = 'U' :: lwork >= max(3*n, n+(n+1)*NB, 2*n+n*NB)=2*n+n*NB,
 *                                 where NB is the optimal block size for CGEQP3, CGEQRF, CUNMQR.
 *                                 In general, the optimal length lwork is computed as
 *                                 lwork >= max(n+LWORK(CGEQP3), 2*n+LWORK(CGEQRF), n+LWORK(CUNMQR)).
 *                              3.2  .. an estimate of the scaled condition number of A is
 *                                 required (joba='E', or 'G').
 *                              -> the minimal requirement is lwork >= 3*n.
 *                              -> For optimal performance:
 *                                 if jobu = 'U' :: lwork >= max(3*n, n+(n+1)*NB, 2*n+n*NB)=2*n+n*NB,
 *                                 where NB is the optimal block size for CGEQP3, CGEQRF, CUNMQR.
 *                                 In general, the optimal length lwork is computed as
 *                                 lwork >= max(n+LWORK(CGEQP3),n+LWORK(CPOCON),
 *                                          2*n+LWORK(CGEQRF), n+LWORK(CUNMQR)).
 *                            4. If the full SVD is needed: (jobu = 'U' or jobu = 'F') and
 *                              4.1. if jobv = 'V'
 *                                 the minimal requirement is lwork >= 5*n+2*n*n.
 *                              4.2. if jobv = 'J' the minimal requirement is
 *                                 lwork >= 4*n+n*n.
 *                              In both cases, the allocated cwork can accommodate blocked runs
 *                              of CGEQP3, CGEQRF, CGELQF, CUNMQR, CUNMLQ.
 *
 *                        If the call to CGEJSV is a workspace query (indicated by ``lwork=-1`` or
 *                        ``lrwork=-1``), then on exit ``cwork[0]`` contains the optimal and
 *                        ``cwork[1]`` contains the minimal length of ``cwork`` for the job
 *                        parameters used in the call.
 *                        @endrst
 * @param[out]    rwork   Array of dimension `max(7,lrwork)`.
 *                        On exit,
 *                        @rst
 *                        .. code-block:: text
 *
 *                            rwork[0] = Determines the scaling factor SCALE = rwork[1] / rwork[0]
 *                                       such that SCALE*SVA[0:n-1] are the computed singular values
 *                                       of A. (See the description of SVA.)
 *                            rwork[1] = See the description of rwork[0].
 *                            rwork[2] = SCONDA is an estimate for the condition number of
 *                                       column equilibrated A. (If joba = 'E' or 'G')
 *                                       SCONDA is an estimate of SQRT(||(R^* * R)^(-1)||_1).
 *                                       It is computed using CPOCON. It holds
 *                                       N^(-1/4) * SCONDA <= ||R^(-1)||_2 <= N^(1/4) * SCONDA
 *                                       where R is the triangular factor from the QRF of A.
 *                                       However, if R is truncated and the numerical rank is
 *                                       determined to be strictly smaller than N, SCONDA is
 *                                       returned as -1, thus indicating that the smallest
 *                                       singular values might be lost.
 *
 *                        If full SVD is needed, the following two condition numbers are
 *                        useful for the analysis of the algorithm. They are provided for
 *                        a developer/implementer who is familiar with the details of
 *                        the method.
 *
 *                        .. code-block:: text
 *
 *                            rwork[3] = an estimate of the scaled condition number of the
 *                                       triangular factor in the first QR factorization.
 *                            rwork[4] = an estimate of the scaled condition number of the
 *                                       triangular factor in the second QR factorization.
 *
 *                        The following two parameters are computed if ``jobt='T'``.
 *                        They are provided for a developer/implementer who is familiar
 *                        with the details of the method.
 *
 *                        .. code-block:: text
 *
 *                            rwork[5] = the entropy of A^* * A :: this is the Shannon entropy
 *                                       of diag(A^* * A) / Trace(A^* * A) taken as point in the
 *                                       probability simplex.
 *                            rwork[6] = the entropy of A * A^*. (See the description of rwork[5].)
 *
 *                        If the call to CGEJSV is a workspace query (indicated by ``lwork=-1`` or
 *                        ``lrwork=-1``), then on exit ``rwork[0]`` contains the required length of
 *                        ``rwork`` for the job parameters used in the call.
 *                        @endrst
 * @param[in]     lrwork  Length of `rwork` to confirm proper allocation of workspace.
 *                        `lrwork` depends on the job:
 *                        @rst
 *                        .. code-block:: text
 *
 *                            1. If only the singular values are requested i.e. if
 *                               jobu = 'N' and jobv = 'N'
 *                               then:
 *                               1.1. If jobt = 'T' or joba = 'F' or joba = 'G',
 *                                    then: lrwork = max( 7, 2 * m ).
 *                               1.2. Otherwise, lrwork  = max( 7,  n ).
 *                            2. If singular values with the right singular vectors are requested
 *                               i.e. if
 *                               (jobv = 'V' or jobv = 'J') and
 *                               not (jobu = 'U' or jobu = 'F')
 *                               then:
 *                               2.1. If jobt = 'T' or joba = 'F' or joba = 'G',
 *                               then lrwork = max( 7, 2 * m ).
 *                               2.2. Otherwise, lrwork  = max( 7,  n ).
 *                            3. If singular values with the left singular vectors are requested, i.e. if
 *                               (jobu = 'U' or jobu = 'F') and
 *                               not (jobv = 'V' or jobv = 'J')
 *                               then:
 *                               3.1. If jobt = 'T' or joba = 'F' or joba = 'G',
 *                               then lrwork = max( 7, 2 * m ).
 *                               3.2. Otherwise, lrwork  = max( 7,  n ).
 *                            4. If singular values with both the left and the right singular vectors
 *                               are requested, i.e. if
 *                               (jobu = 'U' or jobu = 'F') and
 *                               (jobv = 'V' or jobv = 'J')
 *                               then:
 *                               4.1. If jobt = 'T' or joba = 'F' or joba = 'G',
 *                               then lrwork = max( 7, 2 * m ).
 *                               4.2. Otherwise, lrwork  = max( 7, n ).
 *
 *                        If, on entry, ``lrwork=-1`` or ``lwork=-1``, a workspace query is
 *                        assumed and the length of ``rwork`` is returned in ``rwork[0]``.
 *                        @endrst
 * @param[out]    iwork   Array of dimension at least 4, that further depends
 *                        on the job:
 *                        @rst
 *                        .. code-block:: text
 *
 *                            1. If only the singular values are requested then:
 *                               If ( jobt = 'T' or joba = 'F' or joba = 'G' )
 *                               then the length of iwork is n+m; otherwise the length of iwork is n.
 *                            2. If the singular values and the right singular vectors are requested then:
 *                               If ( jobt = 'T' or joba = 'F' or joba = 'G' )
 *                               then the length of iwork is n+m; otherwise the length of iwork is n.
 *                            3. If the singular values and the left singular vectors are requested then:
 *                               If ( jobt = 'T' or joba = 'F' or joba = 'G' )
 *                               then the length of iwork is n+m; otherwise the length of iwork is n.
 *                            4. If the singular values with both the left and the right singular vectors
 *                               are requested, then:
 *                               4.1. If jobv = 'J' the length of iwork is determined as follows:
 *                                    If ( jobt = 'T' or joba = 'F' or joba = 'G' )
 *                                    then the length of iwork is n+m; otherwise the length of iwork is n.
 *                               4.2. If jobv = 'V' the length of iwork is determined as follows:
 *                                    If ( jobt = 'T' or joba = 'F' or joba = 'G' )
 *                                    then the length of iwork is 2*n+m; otherwise the length of iwork is 2*n.
 *
 *                        On exit,
 *
 *                        .. code-block:: text
 *
 *                            iwork[0] = the numerical rank determined after the initial
 *                                       QR factorization with pivoting. See the descriptions
 *                                       of joba and jobr.
 *                            iwork[1] = the number of the computed nonzero singular values
 *                            iwork[2] = if nonzero, a warning message:
 *                                       If iwork[2] = 1 then some of the column norms of A
 *                                       were denormalized floats. The requested high accuracy
 *                                       is not warranted by the data.
 *                            iwork[3] = 1 or -1. If iwork[3] = 1, then the procedure used A^* to
 *                                       do the job as specified by the JOB parameters.
 *
 *                        If the call to CGEJSV is a workspace query (indicated by ``lwork=-1`` or
 *                        ``lrwork=-1``), then on exit ``iwork[0]`` contains the required length of
 *                        ``iwork`` for the job parameters used in the call.
 *                        @endrst
 * @param[out]    info
 *                        - `info<0`: if `info=-i`, then the i-th argument had an illegal value.
 *                        - `info=0`: successful exit;
 *                        - `info>0`: CGEJSV did not converge in the maximal allowed number
 *                          of sweeps. The computed values may be inaccurate.
 *
 * @par Further Details:
 * @rst
 * CGEJSV implements a preconditioned Jacobi SVD algorithm. It uses CGEQP3,
 * CGEQRF, and CGELQF as preprocessors and preconditioners. Optionally, an
 * additional row pivoting can be used as a preprocessor, which in some
 * cases results in much higher accuracy. An example is matrix A with the
 * structure A = D1 * C * D2, where D1, D2 are arbitrarily ill-conditioned
 * diagonal matrices and C is well-conditioned matrix. In that case, complete
 * pivoting in the first QR factorizations provides accuracy dependent on the
 * condition number of C, and independent of D1, D2. Such higher accuracy is
 * not completely understood theoretically, but it works well in practice.
 * Further, if A can be written as A = B*D, with well-conditioned B and some
 * diagonal D, then the high accuracy is guaranteed, both theoretically and
 * in software, independent of D. For more details see [1], [2].
 *
 * The computational range for the singular values can be the full range
 * ( UNDERFLOW,OVERFLOW ), provided that the machine arithmetic and the BLAS
 * & LAPACK routines called by CGEJSV are implemented to work in that range.
 * If that is not the case, then the restriction for safe computation with
 * the singular values in the range of normalized IEEE numbers is that the
 * spectral condition number kappa(A)=sigma_max(A)/sigma_min(A) does not
 * overflow. This code (CGEJSV) is best used in this restricted range,
 * meaning that singular values of magnitude below ``||A||_2 / SLAMCH('O')`` are
 * returned as zeros. See ``jobr`` for details on this.
 *
 * Further, this implementation is somewhat slower than the one described
 * in [1,2] due to replacement of some non-LAPACK components, and because
 * the choice of some tuning parameters in the iterative part (CGESVJ) is
 * left to the implementer on a particular machine.
 *
 * The rank revealing QR factorization (in this code: CGEQP3) should be
 * implemented as in [3]. We have a new version of CGEQP3 under development
 * that is more robust than the current one in LAPACK, with a cleaner cut in
 * rank deficient cases. It will be available in the SIGMA library [4].
 * If M is much larger than N, it is obvious that the initial QRF with
 * column pivoting can be preprocessed by the QRF without pivoting. That
 * well known trick is not used in CGEJSV because in some cases heavy row
 * weighting can be treated with complete pivoting. The overhead in cases
 * M much larger than N is then only due to pivoting, but the benefits in
 * terms of accuracy have prevailed. The implementer/user can incorporate
 * this extra QRF step easily. The implementer can also improve data movement
 * (matrix transpose, matrix copy, matrix transposed copy) - this
 * implementation of CGEJSV uses only the simplest, naive data movement.
 * @endrst
 *
 * @par References:
 * @rst
 * [1] Z. Drmac and K. Veselic: New fast and accurate Jacobi SVD algorithm I.
 * SIAM J. Matrix Anal. Appl. Vol. 35, No. 2 (2008), pp. 1322-1342.
 * LAPACK Working note 169.
 *
 * [2] Z. Drmac and K. Veselic: New fast and accurate Jacobi SVD algorithm II.
 * SIAM J. Matrix Anal. Appl. Vol. 35, No. 2 (2008), pp. 1343-1362.
 * LAPACK Working note 170.
 *
 * [3] Z. Drmac and Z. Bujanovic: On the failure of rank-revealing QR
 * factorization software - a case study.
 * ACM Trans. Math. Softw. Vol. 35, No 2 (2008), pp. 1-28.
 * LAPACK Working note 176.
 *
 * [4] Z. Drmac: SIGMA - mathematical software library for accurate SVD, PSV,
 * QSVD, (H,K)-SVD computations.
 * Department of Mathematics, University of Zagreb, 2008, 2016.
 * @endrst
 */
void cgejsv(const char* joba, const char* jobu, const char* jobv,
            const char* jobr, const char* jobt, const char* jobp,
            const INT m, const INT n,
            c64* restrict A, const INT lda,
            f32* restrict SVA,
            c64* restrict U, const INT ldu,
            c64* restrict V, const INT ldv,
            c64* restrict cwork, const INT lwork,
            f32* restrict rwork, const INT lrwork,
            INT* restrict iwork, INT* info)
{
    c64 ctemp;
    f32 aapp, aaqq, aatmax, aatmin, big, big1, cond_ok;
    f32 condr1, condr2, entra, entrat, epsln, maxprj, scalem;
    f32 sconda, sfmin, small, temp1, uscal1, uscal2, xsc, tbig;
    INT ierr, n1, nr, numrank, p, q, warning;
    INT almort, defr, errest, goscal, jracc, kill, lquery, lsvec;
    INT l2aber, l2kill, l2pert, l2rank, l2tran;
    INT noscal, rowpiv, rsvec, transp;
    INT iwoff = 0;

    INT optwrk, minwrk, minrwrk, miniwrk;
    INT lwcon, lwlqf, lwqp3, lwqrf, lwunmlq, lwunmqr, lwunmqrm;
    INT lwsvdj, lwsvdjv, lrwqp3, lrwcon, lrwsvdj;
    INT lwrk_zgelqf = 0, lwrk_zgeqp3 = 0, lwrk_zgeqp3n, lwrk_zgeqrf = 0;
    INT lwrk_zgesvj, lwrk_zgesvjv, lwrk_zgesvju, lwrk_zunmlq;
    INT lwrk_zunmqr, lwrk_zunmqrm;
    c64 cdummy[1];
    f32 rdummy[1];

    /* Test the input arguments */
    lsvec  = (jobu[0] == 'U' || jobu[0] == 'u' || jobu[0] == 'F' || jobu[0] == 'f');
    jracc  = (jobv[0] == 'J' || jobv[0] == 'j');
    rsvec  = (jobv[0] == 'V' || jobv[0] == 'v') || jracc;
    rowpiv = (joba[0] == 'F' || joba[0] == 'f' || joba[0] == 'G' || joba[0] == 'g');
    l2rank = (joba[0] == 'R' || joba[0] == 'r');
    l2aber = (joba[0] == 'A' || joba[0] == 'a');
    errest = (joba[0] == 'E' || joba[0] == 'e' || joba[0] == 'G' || joba[0] == 'g');
    l2tran = (jobt[0] == 'T' || jobt[0] == 't') && (m == n);
    l2kill = (jobr[0] == 'R' || jobr[0] == 'r');
    defr   = (jobr[0] == 'N' || jobr[0] == 'n');
    l2pert = (jobp[0] == 'P' || jobp[0] == 'p');

    lquery = (lwork == -1) || (lrwork == -1);

    *info = 0;

    if (!(rowpiv || l2rank || l2aber || errest ||
          joba[0] == 'C' || joba[0] == 'c')) {
        *info = -1;
    }
    else if (!(lsvec || jobu[0] == 'N' || jobu[0] == 'n' ||
               ((jobu[0] == 'W' || jobu[0] == 'w') && rsvec && l2tran))) {
        *info = -2;
    }
    else if (!(rsvec || jobv[0] == 'N' || jobv[0] == 'n' ||
               ((jobv[0] == 'W' || jobv[0] == 'w') && lsvec && l2tran))) {
        *info = -3;
    }
    else if (!(l2kill || defr)) {
        *info = -4;
    }
    else if (!(jobt[0] == 'T' || jobt[0] == 't' ||
               jobt[0] == 'N' || jobt[0] == 'n')) {
        *info = -5;
    }
    else if (!(l2pert || jobp[0] == 'N' || jobp[0] == 'n')) {
        *info = -6;
    }
    else if (m < 0) {
        *info = -7;
    }
    else if (n < 0 || n > m) {
        *info = -8;
    }
    else if (lda < m) {
        *info = -10;
    }
    else if (lsvec && ldu < m) {
        *info = -13;
    }
    else if (rsvec && ldv < n) {
        *info = -15;
    }

    /* .. compute the minimal and the optimal workspace lengths
     * [[The expressions for computing the minimal and the optimal
     * values of LCWORK, LRWORK are written with a lot of redundancy and
     * can be simplified. However, this verbose form is useful for
     * maintenance and modifications of the code.]] */
    if (*info == 0) {
        lwqp3    = n + 1;
        lwqrf    = (1 > n) ? 1 : n;
        lwlqf    = (1 > n) ? 1 : n;
        lwunmlq  = (1 > n) ? 1 : n;
        lwunmqr  = (1 > n) ? 1 : n;
        lwunmqrm = (1 > m) ? 1 : m;
        lwcon    = 2 * n;
        lwsvdj   = (2 * n > 1) ? 2 * n : 1;
        lwsvdjv  = (2 * n > 1) ? 2 * n : 1;
        lrwqp3   = 2 * n;
        lrwcon   = n;
        lrwsvdj  = n;

        if (lquery) {
            cgeqp3(m, n, A, lda, iwork, NULL, cdummy, -1, rdummy, &ierr);
            lwrk_zgeqp3 = (INT)crealf(cdummy[0]);
            cgeqrf(n, n, A, lda, NULL, cdummy, -1, &ierr);
            lwrk_zgeqrf = (INT)crealf(cdummy[0]);
            cgelqf(n, n, A, lda, NULL, cdummy, -1, &ierr);
            lwrk_zgelqf = (INT)crealf(cdummy[0]);
        }

        optwrk  = 2;
        miniwrk = n;

        if (!lsvec && !rsvec) {
            if (errest) {
                minwrk = n + lwqp3;
                if (n * n + lwcon > minwrk) minwrk = n * n + lwcon;
                if (n + lwqrf > minwrk)     minwrk = n + lwqrf;
                if (lwsvdj > minwrk)        minwrk = lwsvdj;
            } else {
                minwrk = n + lwqp3;
                if (n + lwqrf > minwrk)     minwrk = n + lwqrf;
                if (lwsvdj > minwrk)        minwrk = lwsvdj;
            }
            if (lquery) {
                cgesvj("L", "N", "N", n, n, A, lda, SVA, n,
                       V, ldv, cdummy, -1, rdummy, -1, &ierr);
                lwrk_zgesvj = (INT)crealf(cdummy[0]);
                if (errest) {
                    optwrk = n + lwrk_zgeqp3;
                    if (n * n + lwcon > optwrk) optwrk = n * n + lwcon;
                    if (n + lwrk_zgeqrf > optwrk) optwrk = n + lwrk_zgeqrf;
                    if (lwrk_zgesvj > optwrk)  optwrk = lwrk_zgesvj;
                } else {
                    optwrk = n + lwrk_zgeqp3;
                    if (n + lwrk_zgeqrf > optwrk) optwrk = n + lwrk_zgeqrf;
                    if (lwrk_zgesvj > optwrk)  optwrk = lwrk_zgesvj;
                }
            }
            if (l2tran || rowpiv) {
                if (errest) {
                    minrwrk = max5i(7, 2 * m, lrwqp3, lrwcon, lrwsvdj);
                } else {
                    minrwrk = max3i(7, 2 * m, (lrwqp3 > lrwsvdj) ? lrwqp3 : lrwsvdj);
                }
            } else {
                if (errest) {
                    minrwrk = max3i(7, lrwqp3, (lrwcon > lrwsvdj) ? lrwcon : lrwsvdj);
                } else {
                    minrwrk = max3i(7, lrwqp3, lrwsvdj);
                }
            }
            if (rowpiv || l2tran) miniwrk = miniwrk + m;

        } else if (rsvec && !lsvec) {
            if (errest) {
                minwrk = n + lwqp3;
                if (lwcon > minwrk)         minwrk = lwcon;
                if (lwsvdj > minwrk)        minwrk = lwsvdj;
                if (n + lwlqf > minwrk)     minwrk = n + lwlqf;
                if (2 * n + lwqrf > minwrk) minwrk = 2 * n + lwqrf;
                if (n + lwsvdj > minwrk)    minwrk = n + lwsvdj;
                if (n + lwunmlq > minwrk)   minwrk = n + lwunmlq;
            } else {
                minwrk = n + lwqp3;
                if (lwsvdj > minwrk)        minwrk = lwsvdj;
                if (n + lwlqf > minwrk)     minwrk = n + lwlqf;
                if (2 * n + lwqrf > minwrk) minwrk = 2 * n + lwqrf;
                if (n + lwsvdj > minwrk)    minwrk = n + lwsvdj;
                if (n + lwunmlq > minwrk)   minwrk = n + lwunmlq;
            }
            if (lquery) {
                cgesvj("L", "U", "N", n, n, U, ldu, SVA, n, A,
                       lda, cdummy, -1, rdummy, -1, &ierr);
                lwrk_zgesvj = (INT)crealf(cdummy[0]);
                cunmlq("L", "C", n, n, n, A, lda, NULL,
                       V, ldv, cdummy, -1, &ierr);
                lwrk_zunmlq = (INT)crealf(cdummy[0]);
                if (errest) {
                    optwrk = n + lwrk_zgeqp3;
                    if (lwcon > optwrk)              optwrk = lwcon;
                    if (lwrk_zgesvj > optwrk)        optwrk = lwrk_zgesvj;
                    if (n + lwrk_zgelqf > optwrk)    optwrk = n + lwrk_zgelqf;
                    if (2 * n + lwrk_zgeqrf > optwrk) optwrk = 2 * n + lwrk_zgeqrf;
                    if (n + lwrk_zgesvj > optwrk)    optwrk = n + lwrk_zgesvj;
                    if (n + lwrk_zunmlq > optwrk)    optwrk = n + lwrk_zunmlq;
                } else {
                    optwrk = n + lwrk_zgeqp3;
                    if (lwrk_zgesvj > optwrk)        optwrk = lwrk_zgesvj;
                    if (n + lwrk_zgelqf > optwrk)    optwrk = n + lwrk_zgelqf;
                    if (2 * n + lwrk_zgeqrf > optwrk) optwrk = 2 * n + lwrk_zgeqrf;
                    if (n + lwrk_zgesvj > optwrk)    optwrk = n + lwrk_zgesvj;
                    if (n + lwrk_zunmlq > optwrk)    optwrk = n + lwrk_zunmlq;
                }
            }
            if (l2tran || rowpiv) {
                if (errest) {
                    minrwrk = max5i(7, 2 * m, lrwqp3, lrwsvdj, lrwcon);
                } else {
                    minrwrk = max3i(7, 2 * m, (lrwqp3 > lrwsvdj) ? lrwqp3 : lrwsvdj);
                }
            } else {
                if (errest) {
                    minrwrk = max3i(7, lrwqp3, (lrwsvdj > lrwcon) ? lrwsvdj : lrwcon);
                } else {
                    minrwrk = max3i(7, lrwqp3, lrwsvdj);
                }
            }
            if (rowpiv || l2tran) miniwrk = miniwrk + m;

        } else if (lsvec && !rsvec) {
            if (errest) {
                minwrk = n + max5i(lwqp3, lwcon, n + lwqrf, lwsvdj, lwunmqrm);
            } else {
                INT mx = lwqp3;
                if (n + lwqrf > mx) mx = n + lwqrf;
                if (lwsvdj > mx) mx = lwsvdj;
                if (lwunmqrm > mx) mx = lwunmqrm;
                minwrk = n + mx;
            }
            if (lquery) {
                cgesvj("L", "U", "N", n, n, U, ldu, SVA, n, A,
                       lda, cdummy, -1, rdummy, -1, &ierr);
                lwrk_zgesvj = (INT)crealf(cdummy[0]);
                cunmqr("L", "N", m, n, n, A, lda, NULL, U,
                       ldu, cdummy, -1, &ierr);
                lwrk_zunmqrm = (INT)crealf(cdummy[0]);
                if (errest) {
                    optwrk = n + max5i(lwrk_zgeqp3, lwcon, n + lwrk_zgeqrf,
                                       lwrk_zgesvj, lwrk_zunmqrm);
                } else {
                    INT mx = lwrk_zgeqp3;
                    if (n + lwrk_zgeqrf > mx) mx = n + lwrk_zgeqrf;
                    if (lwrk_zgesvj > mx)  mx = lwrk_zgesvj;
                    if (lwrk_zunmqrm > mx) mx = lwrk_zunmqrm;
                    optwrk = n + mx;
                }
            }
            if (l2tran || rowpiv) {
                if (errest) {
                    minrwrk = max5i(7, 2 * m, lrwqp3, lrwsvdj, lrwcon);
                } else {
                    minrwrk = max3i(7, 2 * m, (lrwqp3 > lrwsvdj) ? lrwqp3 : lrwsvdj);
                }
            } else {
                if (errest) {
                    minrwrk = max3i(7, lrwqp3, (lrwsvdj > lrwcon) ? lrwsvdj : lrwcon);
                } else {
                    minrwrk = max3i(7, lrwqp3, lrwsvdj);
                }
            }
            if (rowpiv || l2tran) miniwrk = miniwrk + m;

        } else {
            /* .. minimal and optimal sizes of the complex workspace if the
             * full SVD is requested */
            if (!jracc) {
                if (errest) {
                    INT t1 = n + lwqp3;
                    INT t2 = n + lwcon;
                    INT t3 = 2 * n + n * n + lwcon;
                    INT t4 = 2 * n + lwqrf;
                    INT t5 = 2 * n + lwqp3;
                    INT t6 = 2 * n + n * n + n + lwlqf;
                    INT t7 = 2 * n + n * n + n + n * n + lwcon;
                    INT t8 = 2 * n + n * n + n + lwsvdj;
                    INT t9 = 2 * n + n * n + n + lwsvdjv;
                    INT t10 = 2 * n + n * n + n + lwunmqr;
                    INT t11 = 2 * n + n * n + n + lwunmlq;
                    INT t12 = n + n * n + lwsvdj;
                    INT t13 = n + lwunmqrm;
                    minwrk = t1;
                    if (t2 > minwrk)  minwrk = t2;
                    if (t3 > minwrk)  minwrk = t3;
                    if (t4 > minwrk)  minwrk = t4;
                    if (t5 > minwrk)  minwrk = t5;
                    if (t6 > minwrk)  minwrk = t6;
                    if (t7 > minwrk)  minwrk = t7;
                    if (t8 > minwrk)  minwrk = t8;
                    if (t9 > minwrk)  minwrk = t9;
                    if (t10 > minwrk) minwrk = t10;
                    if (t11 > minwrk) minwrk = t11;
                    if (t12 > minwrk) minwrk = t12;
                    if (t13 > minwrk) minwrk = t13;
                } else {
                    INT t1 = n + lwqp3;
                    INT t2 = 2 * n + n * n + lwcon;
                    INT t3 = 2 * n + lwqrf;
                    INT t4 = 2 * n + lwqp3;
                    INT t5 = 2 * n + n * n + n + lwlqf;
                    INT t6 = 2 * n + n * n + n + n * n + lwcon;
                    INT t7 = 2 * n + n * n + n + lwsvdj;
                    INT t8 = 2 * n + n * n + n + lwsvdjv;
                    INT t9 = 2 * n + n * n + n + lwunmqr;
                    INT t10 = 2 * n + n * n + n + lwunmlq;
                    INT t11 = n + n * n + lwsvdj;
                    INT t12 = n + lwunmqrm;
                    minwrk = t1;
                    if (t2 > minwrk)  minwrk = t2;
                    if (t3 > minwrk)  minwrk = t3;
                    if (t4 > minwrk)  minwrk = t4;
                    if (t5 > minwrk)  minwrk = t5;
                    if (t6 > minwrk)  minwrk = t6;
                    if (t7 > minwrk)  minwrk = t7;
                    if (t8 > minwrk)  minwrk = t8;
                    if (t9 > minwrk)  minwrk = t9;
                    if (t10 > minwrk) minwrk = t10;
                    if (t11 > minwrk) minwrk = t11;
                    if (t12 > minwrk) minwrk = t12;
                }
                miniwrk = miniwrk + n;
                if (rowpiv || l2tran) miniwrk = miniwrk + m;
            } else {
                if (errest) {
                    INT t1 = n + lwqp3;
                    INT t2 = n + lwcon;
                    INT t3 = 2 * n + lwqrf;
                    INT t4 = 2 * n + n * n + lwsvdjv;
                    INT t5 = 2 * n + n * n + n + lwunmqr;
                    INT t6 = n + lwunmqrm;
                    minwrk = t1;
                    if (t2 > minwrk) minwrk = t2;
                    if (t3 > minwrk) minwrk = t3;
                    if (t4 > minwrk) minwrk = t4;
                    if (t5 > minwrk) minwrk = t5;
                    if (t6 > minwrk) minwrk = t6;
                } else {
                    INT t1 = n + lwqp3;
                    INT t2 = 2 * n + lwqrf;
                    INT t3 = 2 * n + n * n + lwsvdjv;
                    INT t4 = 2 * n + n * n + n + lwunmqr;
                    INT t5 = n + lwunmqrm;
                    minwrk = t1;
                    if (t2 > minwrk) minwrk = t2;
                    if (t3 > minwrk) minwrk = t3;
                    if (t4 > minwrk) minwrk = t4;
                    if (t5 > minwrk) minwrk = t5;
                }
                if (rowpiv || l2tran) miniwrk = miniwrk + m;
            }
            if (lquery) {
                cunmqr("L", "N", m, n, n, A, lda, NULL, U,
                       ldu, cdummy, -1, &ierr);
                lwrk_zunmqrm = (INT)crealf(cdummy[0]);
                cunmqr("L", "N", n, n, n, A, lda, NULL, U,
                       ldu, cdummy, -1, &ierr);
                lwrk_zunmqr = (INT)crealf(cdummy[0]);
                if (!jracc) {
                    cgeqp3(n, n, A, lda, iwork, NULL, cdummy,
                           -1, rdummy, &ierr);
                    lwrk_zgeqp3n = (INT)crealf(cdummy[0]);
                    cgesvj("L", "U", "N", n, n, U, ldu, SVA,
                           n, V, ldv, cdummy, -1, rdummy, -1, &ierr);
                    lwrk_zgesvj = (INT)crealf(cdummy[0]);
                    cgesvj("U", "U", "N", n, n, U, ldu, SVA,
                           n, V, ldv, cdummy, -1, rdummy, -1, &ierr);
                    lwrk_zgesvju = (INT)crealf(cdummy[0]);
                    cgesvj("L", "U", "V", n, n, U, ldu, SVA,
                           n, V, ldv, cdummy, -1, rdummy, -1, &ierr);
                    lwrk_zgesvjv = (INT)crealf(cdummy[0]);
                    cunmlq("L", "C", n, n, n, A, lda, NULL,
                           V, ldv, cdummy, -1, &ierr);
                    lwrk_zunmlq = (INT)crealf(cdummy[0]);
                    if (errest) {
                        INT t1 = n + lwrk_zgeqp3;
                        INT t2 = n + lwcon;
                        INT t3 = 2 * n + n * n + lwcon;
                        INT t4 = 2 * n + lwrk_zgeqrf;
                        INT t5 = 2 * n + lwrk_zgeqp3n;
                        INT t6 = 2 * n + n * n + n + lwrk_zgelqf;
                        INT t7 = 2 * n + n * n + n + n * n + lwcon;
                        INT t8 = 2 * n + n * n + n + lwrk_zgesvj;
                        INT t9 = 2 * n + n * n + n + lwrk_zgesvjv;
                        INT t10 = 2 * n + n * n + n + lwrk_zunmqr;
                        INT t11 = 2 * n + n * n + n + lwrk_zunmlq;
                        INT t12 = n + n * n + lwrk_zgesvju;
                        INT t13 = n + lwrk_zunmqrm;
                        optwrk = t1;
                        if (t2 > optwrk)  optwrk = t2;
                        if (t3 > optwrk)  optwrk = t3;
                        if (t4 > optwrk)  optwrk = t4;
                        if (t5 > optwrk)  optwrk = t5;
                        if (t6 > optwrk)  optwrk = t6;
                        if (t7 > optwrk)  optwrk = t7;
                        if (t8 > optwrk)  optwrk = t8;
                        if (t9 > optwrk)  optwrk = t9;
                        if (t10 > optwrk) optwrk = t10;
                        if (t11 > optwrk) optwrk = t11;
                        if (t12 > optwrk) optwrk = t12;
                        if (t13 > optwrk) optwrk = t13;
                    } else {
                        INT t1 = n + lwrk_zgeqp3;
                        INT t2 = 2 * n + n * n + lwcon;
                        INT t3 = 2 * n + lwrk_zgeqrf;
                        INT t4 = 2 * n + lwrk_zgeqp3n;
                        INT t5 = 2 * n + n * n + n + lwrk_zgelqf;
                        INT t6 = 2 * n + n * n + n + n * n + lwcon;
                        INT t7 = 2 * n + n * n + n + lwrk_zgesvj;
                        INT t8 = 2 * n + n * n + n + lwrk_zgesvjv;
                        INT t9 = 2 * n + n * n + n + lwrk_zunmqr;
                        INT t10 = 2 * n + n * n + n + lwrk_zunmlq;
                        INT t11 = n + n * n + lwrk_zgesvju;
                        INT t12 = n + lwrk_zunmqrm;
                        optwrk = t1;
                        if (t2 > optwrk)  optwrk = t2;
                        if (t3 > optwrk)  optwrk = t3;
                        if (t4 > optwrk)  optwrk = t4;
                        if (t5 > optwrk)  optwrk = t5;
                        if (t6 > optwrk)  optwrk = t6;
                        if (t7 > optwrk)  optwrk = t7;
                        if (t8 > optwrk)  optwrk = t8;
                        if (t9 > optwrk)  optwrk = t9;
                        if (t10 > optwrk) optwrk = t10;
                        if (t11 > optwrk) optwrk = t11;
                        if (t12 > optwrk) optwrk = t12;
                    }
                } else {
                    cgesvj("L", "U", "V", n, n, U, ldu, SVA,
                           n, V, ldv, cdummy, -1, rdummy, -1, &ierr);
                    lwrk_zgesvjv = (INT)crealf(cdummy[0]);
                    cunmqr("L", "N", n, n, n, NULL, n, NULL,
                           V, ldv, cdummy, -1, &ierr);
                    lwrk_zunmqr = (INT)crealf(cdummy[0]);
                    cunmqr("L", "N", m, n, n, A, lda, NULL, U,
                           ldu, cdummy, -1, &ierr);
                    lwrk_zunmqrm = (INT)crealf(cdummy[0]);
                    if (errest) {
                        INT t1 = n + lwrk_zgeqp3;
                        INT t2 = n + lwcon;
                        INT t3 = 2 * n + lwrk_zgeqrf;
                        INT t4 = 2 * n + n * n;
                        INT t5 = 2 * n + n * n + lwrk_zgesvjv;
                        INT t6 = 2 * n + n * n + n + lwrk_zunmqr;
                        INT t7 = n + lwrk_zunmqrm;
                        optwrk = t1;
                        if (t2 > optwrk) optwrk = t2;
                        if (t3 > optwrk) optwrk = t3;
                        if (t4 > optwrk) optwrk = t4;
                        if (t5 > optwrk) optwrk = t5;
                        if (t6 > optwrk) optwrk = t6;
                        if (t7 > optwrk) optwrk = t7;
                    } else {
                        INT t1 = n + lwrk_zgeqp3;
                        INT t2 = 2 * n + lwrk_zgeqrf;
                        INT t3 = 2 * n + n * n;
                        INT t4 = 2 * n + n * n + lwrk_zgesvjv;
                        INT t5 = 2 * n + n * n + n + lwrk_zunmqr;
                        INT t6 = n + lwrk_zunmqrm;
                        optwrk = t1;
                        if (t2 > optwrk) optwrk = t2;
                        if (t3 > optwrk) optwrk = t3;
                        if (t4 > optwrk) optwrk = t4;
                        if (t5 > optwrk) optwrk = t5;
                        if (t6 > optwrk) optwrk = t6;
                    }
                }
            }
            if (l2tran || rowpiv) {
                minrwrk = max5i(7, 2 * m, lrwqp3, lrwsvdj, lrwcon);
            } else {
                minrwrk = max3i(7, lrwqp3, (lrwsvdj > lrwcon) ? lrwsvdj : lrwcon);
            }
        }

        minwrk  = (2 > minwrk)  ? 2 : minwrk;
        optwrk  = (minwrk > optwrk) ? minwrk : optwrk;
        if (lwork < minwrk && !lquery)  *info = -17;
        if (lrwork < minrwrk && !lquery) *info = -19;
    }

    if (*info != 0) {
        xerbla("CGEJSV", -(*info));
        return;
    } else if (lquery) {
        cwork[0] = (c64)optwrk;
        cwork[1] = (c64)minwrk;
        rwork[0] = (f32)minrwrk;
        iwork[0] = (4 > miniwrk) ? 4 : miniwrk;
        return;
    }

    /* Quick return for void matrix */
    if (m == 0 || n == 0) {
        iwork[0] = 0; iwork[1] = 0; iwork[2] = 0; iwork[3] = 0;
        rwork[0] = ZERO; rwork[1] = ZERO; rwork[2] = ZERO; rwork[3] = ZERO;
        rwork[4] = ZERO; rwork[5] = ZERO; rwork[6] = ZERO;
        return;
    }

    n1 = n;
    if (lsvec) {
        if (jobu[0] == 'F' || jobu[0] == 'f') n1 = m;
    }

    epsln = slamch("E");
    sfmin = slamch("S");
    small = sfmin / epsln;
    big   = slamch("O");

    /* Initialize SVA(1:N) = diag( ||A e_i||_2 )_1^N */
    scalem = ONE / sqrtf((f32)m * (f32)n);
    noscal = 1;
    goscal = 1;

    for (p = 0; p < n; p++) {
        aapp = ZERO;
        aaqq = ONE;
        classq(m, &A[p * lda], 1, &aapp, &aaqq);
        if (aapp > big) {
            *info = -9;
            xerbla("CGEJSV", -(*info));
            return;
        }
        aaqq = sqrtf(aaqq);
        tbig = big;
        if (aaqq > ONE) tbig = big / aaqq;
        if ((aapp < tbig) && noscal) {
            SVA[p] = aapp * aaqq;
        } else {
            noscal = 0;
            SVA[p] = aapp * (aaqq * scalem);
            if (goscal) {
                goscal = 0;
                cblas_sscal(p, scalem, SVA, 1);
            }
        }
    }

    if (noscal) scalem = ONE;

    aapp = ZERO;
    aaqq = big;
    for (p = 0; p < n; p++) {
        aapp = (aapp > SVA[p]) ? aapp : SVA[p];
        if (SVA[p] != ZERO) aaqq = (aaqq < SVA[p]) ? aaqq : SVA[p];
    }

    /* Quick return for zero M x N matrix */
    if (aapp == ZERO) {
        if (lsvec) claset("G", m, n1, CZERO, CONE, U, ldu);
        if (rsvec) claset("G", n, n, CZERO, CONE, V, ldv);
        rwork[0] = ONE;
        rwork[1] = ONE;
        if (errest) rwork[2] = ONE;
        if (lsvec && rsvec) {
            rwork[3] = ONE;
            rwork[4] = ONE;
        }
        if (l2tran) {
            rwork[5] = ZERO;
            rwork[6] = ZERO;
        }
        iwork[0] = 0;
        iwork[1] = 0;
        iwork[2] = 0;
        iwork[3] = -1;
        return;
    }

    warning = 0;
    if (aaqq <= sfmin) {
        l2rank = 1;
        l2kill = 1;
        warning = 1;
    }

    /* Quick return for one-column matrix */
    if (n == 1) {
        if (lsvec) {
            clascl("G", 0, 0, SVA[0], scalem, m, 1, A, lda, &ierr);
            clacpy("A", m, 1, A, lda, U, ldu);
            if (n1 != n) {
                cgeqrf(m, n, U, ldu, cwork, &cwork[n], lwork - n, &ierr);
                cungqr(m, n1, 1, U, ldu, cwork, &cwork[n], lwork - n, &ierr);
                cblas_ccopy(m, A, 1, U, 1);
            }
        }
        if (rsvec) {
            V[0] = CONE;
        }
        tbig = big;
        if (scalem == ZERO) scalem = ONE;
        if (scalem < ONE) tbig = big * scalem;
        if (SVA[0] < tbig) {
            SVA[0] = SVA[0] / scalem;
            scalem = ONE;
        }
        rwork[0] = ONE / scalem;
        rwork[1] = ONE;
        if (SVA[0] != ZERO) {
            iwork[0] = 1;
            if ((SVA[0] / scalem) >= sfmin) {
                iwork[1] = 1;
            } else {
                iwork[1] = 0;
            }
        } else {
            iwork[0] = 0;
            iwork[1] = 0;
        }
        iwork[2] = 0;
        iwork[3] = -1;
        if (errest) rwork[2] = ONE;
        if (lsvec && rsvec) {
            rwork[3] = ONE;
            rwork[4] = ONE;
        }
        if (l2tran) {
            rwork[5] = ZERO;
            rwork[6] = ZERO;
        }
        return;
    }

    transp = 0;

    aatmax = -ONE;
    aatmin = big;
    if (rowpiv || l2tran) {
        if (l2tran) {
            for (p = 0; p < m; p++) {
                xsc   = ZERO;
                temp1 = ONE;
                classq(n, &A[p], lda, &xsc, &temp1);
                rwork[m + p] = xsc * scalem;
                rwork[p]     = xsc * (scalem * sqrtf(temp1));
                aatmax = (aatmax > rwork[p]) ? aatmax : rwork[p];
                if (rwork[p] != ZERO)
                    aatmin = (aatmin < rwork[p]) ? aatmin : rwork[p];
            }
        } else {
            for (p = 0; p < m; p++) {
                rwork[m + p] = scalem * cabsf(A[p + cblas_icamax(n, &A[p], lda) * lda]);
                aatmax = (aatmax > rwork[m + p]) ? aatmax : rwork[m + p];
                aatmin = (aatmin < rwork[m + p]) ? aatmin : rwork[m + p];
            }
        }
    }

    entra  = ZERO;
    entrat = ZERO;
    if (l2tran) {
        xsc   = ZERO;
        temp1 = ONE;
        slassq(n, SVA, 1, &xsc, &temp1);
        temp1 = ONE / temp1;

        entra = ZERO;
        for (p = 0; p < n; p++) {
            big1 = ((SVA[p] / xsc) * (SVA[p] / xsc)) * temp1;
            if (big1 != ZERO) entra = entra + big1 * logf(big1);
        }
        entra = -entra / logf((f32)n);

        entrat = ZERO;
        for (p = 0; p < m; p++) {
            big1 = ((rwork[p] / xsc) * (rwork[p] / xsc)) * temp1;
            if (big1 != ZERO) entrat = entrat + big1 * logf(big1);
        }
        entrat = -entrat / logf((f32)m);

        transp = (entrat < entra);

        if (transp) {
            for (p = 0; p < n - 1; p++) {
                A[p + p * lda] = conjf(A[p + p * lda]);
                for (q = p + 1; q < n; q++) {
                    ctemp = conjf(A[q + p * lda]);
                    A[q + p * lda] = conjf(A[p + q * lda]);
                    A[p + q * lda] = ctemp;
                }
            }
            A[(n - 1) + (n - 1) * lda] = conjf(A[(n - 1) + (n - 1) * lda]);

            for (p = 0; p < n; p++) {
                rwork[m + p] = SVA[p];
                SVA[p] = rwork[p];
            }
            temp1  = aapp;
            aapp   = aatmax;
            aatmax = temp1;
            temp1  = aaqq;
            aaqq   = aatmin;
            aatmin = temp1;
            kill   = lsvec;
            lsvec  = rsvec;
            rsvec  = kill;
            if (lsvec) n1 = n;

            rowpiv = 1;
        }
    }

    /* Scale the matrix so that its maximal singular value remains less
     * than SQRT(BIG) -- the matrix is scaled so that its maximal column
     * has Euclidean norm equal to SQRT(BIG/N). The only reason to keep
     * SQRT(BIG) instead of BIG is the fact that CGEJSV uses LAPACK and
     * BLAS routines that, in some implementations, are not capable of
     * working in the full interval [SFMIN,BIG] and that they may provoke
     * overflows in the intermediate results. If the singular values spread
     * from SFMIN to BIG, then CGESVJ will compute them. So, in that case,
     * one should use CGESVJ instead of CGEJSV.
     * >> change in the April 2016 update: allow bigger range, i.e. the
     * largest column is allowed up to BIG/N and CGESVJ will do the rest. */
    big1  = sqrtf(big);
    temp1 = sqrtf(big / (f32)n);

    slascl("G", 0, 0, aapp, temp1, n, 1, SVA, n, &ierr);
    if (aaqq > (aapp * sfmin)) {
        aaqq = (aaqq / aapp) * temp1;
    } else {
        aaqq = (aaqq * temp1) / aapp;
    }
    temp1 = temp1 * scalem;
    clascl("G", 0, 0, aapp, temp1, m, n, A, lda, &ierr);

    uscal1 = temp1;
    uscal2 = aapp;

    if (l2kill) {
        xsc = sqrtf(sfmin);
    } else {
        xsc = small;
        if ((aaqq < sqrtf(sfmin)) && lsvec && rsvec) {
            jracc = 1;
        }
    }
    if (aaqq < xsc) {
        for (p = 0; p < n; p++) {
            if (SVA[p] < xsc) {
                claset("A", m, 1, CZERO, CZERO, &A[p * lda], lda);
                SVA[p] = ZERO;
            }
        }
    }

    /* Preconditioning using QR factorization with pivoting */
    if (rowpiv) {
        if ((lsvec && rsvec) && !jracc) {
            iwoff = 2 * n;
        } else {
            iwoff = n;
        }
        for (p = 0; p < m - 1; p++) {
            q = cblas_isamax(m - p, &rwork[m + p], 1) + p;
            iwork[iwoff + p] = q;
            if (p != q) {
                temp1 = rwork[m + p];
                rwork[m + p] = rwork[m + q];
                rwork[m + q] = temp1;
            }
        }
        claswp(n, A, lda, 0, m - 2, &iwork[iwoff], 1);
    }

    /* End of the preparation phase (scaling, optional sorting and
     * transposing, optional flushing of small columns).
     *
     * Preconditioning
     *
     * If the full SVD is needed, the right singular vectors are computed
     * from a matrix equation, and for that we need theoretical analysis
     * of the Businger-Golub pivoting. So we use CGEQP3 as the first RR QRF.
     * In all other cases the first RR QRF can be chosen by other criteria
     * (eg speed by replacing global with restricted window pivoting, such
     * as in xGEQPX from TOMS # 782). Good results will be obtained using
     * xGEQPX with properly (!) chosen numerical parameters.
     * Any improvement of CGEQP3 improves overall performance of CGEJSV.
     *
     * A * P1 = Q1 * [ R1^* 0]^*: */
    for (p = 0; p < n; p++) iwork[p] = 0;
    cgeqp3(m, n, A, lda, iwork, cwork, &cwork[n], lwork - n, rwork, &ierr);

    /* The upper triangular matrix R1 from the first QRF is inspected for
     * rank deficiency and possibilities for deflation, or possible
     * ill-conditioning. Depending on the user specified flag L2RANK,
     * the procedure explores possibilities to reduce the numerical
     * rank by inspecting the computed upper triangular factor. If
     * L2RANK or L2ABER are up, then CGEJSV will compute the SVD of
     * A + dA, where ||dA|| <= f(M,N)*EPSLN. */
    nr = 1;

    if (l2aber) {
        temp1 = sqrtf((f32)n) * epsln;
        for (p = 1; p < n; p++) {
            if (cabsf(A[p + p * lda]) >= temp1 * cabsf(A[0])) {
                nr++;
            } else {
                break;
            }
        }
    } else if (l2rank) {
        temp1 = sqrtf(sfmin);
        for (p = 1; p < n; p++) {
            if (cabsf(A[p + p * lda]) < epsln * cabsf(A[(p - 1) + (p - 1) * lda]) ||
                cabsf(A[p + p * lda]) < small ||
                (l2kill && cabsf(A[p + p * lda]) < temp1)) {
                break;
            }
            nr++;
        }
    } else {
        temp1 = sqrtf(sfmin);
        for (p = 1; p < n; p++) {
            if (cabsf(A[p + p * lda]) < small ||
                (l2kill && cabsf(A[p + p * lda]) < temp1)) {
                break;
            }
            nr++;
        }
    }

    almort = 0;
    if (nr == n) {
        maxprj = ONE;
        for (p = 1; p < n; p++) {
            temp1 = cabsf(A[p + p * lda]) / SVA[iwork[p]];
            maxprj = (maxprj < temp1) ? maxprj : temp1;
        }
        if (maxprj * maxprj >= ONE - (f32)n * epsln) almort = 1;
    }

    sconda = -ONE;
    condr1 = -ONE;
    condr2 = -ONE;

    if (errest) {
        if (n == nr) {
            if (rsvec) {
                clacpy("U", n, n, A, lda, V, ldv);
                for (p = 0; p < n; p++) {
                    temp1 = SVA[iwork[p]];
                    cblas_csscal(p + 1, ONE / temp1, &V[p * ldv], 1);
                }
                if (lsvec) {
                    cpocon("U", n, V, ldv, ONE, &temp1, &cwork[n], rwork, &ierr);
                } else {
                    cpocon("U", n, V, ldv, ONE, &temp1, cwork, rwork, &ierr);
                }
            } else if (lsvec) {
                clacpy("U", n, n, A, lda, U, ldu);
                for (p = 0; p < n; p++) {
                    temp1 = SVA[iwork[p]];
                    cblas_csscal(p + 1, ONE / temp1, &U[p * ldu], 1);
                }
                cpocon("U", n, U, ldu, ONE, &temp1, &cwork[n], rwork, &ierr);
            } else {
                clacpy("U", n, n, A, lda, cwork, n);
                for (p = 0; p < n; p++) {
                    temp1 = SVA[iwork[p]];
                    cblas_csscal(p + 1, ONE / temp1, &cwork[p * n], 1);
                }
                cpocon("U", n, cwork, n, ONE, &temp1, &cwork[n * n], rwork, &ierr);
            }
            if (temp1 != ZERO) {
                sconda = ONE / sqrtf(temp1);
            } else {
                sconda = -ONE;
            }
        } else {
            sconda = -ONE;
        }
    }

    l2pert = l2pert && (cabsf(A[0] / A[(nr - 1) + (nr - 1) * lda]) > sqrtf(big1));

    /* Phase 3: */


    if (!rsvec && !lsvec) {
        /* Singular Values only */

        /* .. transpose A(1:NR,1:N) */
        for (p = 0; p < (n - 1 < nr ? n - 1 : nr); p++) {
            cblas_ccopy(n - p - 1, &A[p + (p + 1) * lda], lda, &A[(p + 1) + p * lda], 1);
            clacgv(n - p, &A[p + p * lda], 1);
        }
        if (nr == n) A[(n - 1) + (n - 1) * lda] = conjf(A[(n - 1) + (n - 1) * lda]);

        if (!almort) {

            if (l2pert) {
                xsc = epsln / (f32)n;
                for (q = 0; q < nr; q++) {
                    ctemp = CMPLXF(xsc * cabsf(A[q + q * lda]), 0.0f);
                    for (p = 0; p < n; p++) {
                        if ((p > q && cabsf(A[p + q * lda]) <= temp1) ||
                            (p < q))
                            A[p + q * lda] = ctemp;
                    }
                }
            } else {
                claset("U", nr - 1, nr - 1, CZERO, CZERO, &A[1 * lda], lda);
            }

            /* .. second preconditioning using the QR factorization */
            cgeqrf(n, nr, A, lda, cwork, &cwork[n], lwork - n, &ierr);

            /* .. and transpose upper to lower triangular */
            for (p = 0; p < nr - 1; p++) {
                cblas_ccopy(nr - p - 1, &A[p + (p + 1) * lda], lda, &A[(p + 1) + p * lda], 1);
                clacgv(nr - p, &A[p + p * lda], 1);
            }

        }

        /* Row-cyclic Jacobi SVD algorithm with column pivoting */
        /* .. again some perturbation (a "background noise") is added */
        /*    to drown denormals */
        if (l2pert) {
            xsc = epsln / (f32)n;
            for (q = 0; q < nr; q++) {
                ctemp = CMPLXF(xsc * cabsf(A[q + q * lda]), 0.0f);
                for (p = 0; p < nr; p++) {
                    if ((p > q && cabsf(A[p + q * lda]) <= temp1) ||
                        (p < q))
                        A[p + q * lda] = ctemp;
                }
            }
        } else {
            claset("U", nr - 1, nr - 1, CZERO, CZERO, &A[1 * lda], lda);
        }

        cgesvj("L", "N", "N", nr, nr, A, lda, SVA,
               n, V, ldv, cwork, lwork, rwork, lrwork, info);

        scalem = rwork[0];
        numrank = (INT)(rwork[1] + 0.5f);

    } else if ((rsvec && !lsvec && !jracc) ||
               (jracc && !lsvec && nr != n)) {
        /* -> Singular Values and Right Singular Vectors <- */

        if (almort) {

            /* .. in this case NR equals N */
            for (p = 0; p < nr; p++) {
                cblas_ccopy(n - p, &A[p + p * lda], lda, &V[p + p * ldv], 1);
                clacgv(n - p, &V[p + p * ldv], 1);
            }
            claset("U", nr - 1, nr - 1, CZERO, CZERO, &V[1 * ldv], ldv);

            cgesvj("L", "U", "N", n, nr, V, ldv, SVA, nr, A, lda,
                   cwork, lwork, rwork, lrwork, info);
            scalem = rwork[0];
            numrank = (INT)(rwork[1] + 0.5f);

        } else {

            /* .. two more QR factorizations ( one QRF is not enough, two require */
            /*    accumulated product of Jacobi rotations, three are perfect ) */
            claset("L", nr - 1, nr - 1, CZERO, CZERO, &A[1], lda);
            cgelqf(nr, n, A, lda, cwork, &cwork[n], lwork - n, &ierr);
            clacpy("L", nr, nr, A, lda, V, ldv);
            claset("U", nr - 1, nr - 1, CZERO, CZERO, &V[1 * ldv], ldv);
            cgeqrf(nr, nr, V, ldv, &cwork[n], &cwork[2 * n], lwork - 2 * n, &ierr);
            for (p = 0; p < nr; p++) {
                cblas_ccopy(nr - p, &V[p + p * ldv], ldv, &V[p + p * ldv], 1);
                clacgv(nr - p, &V[p + p * ldv], 1);
            }
            claset("U", nr - 1, nr - 1, CZERO, CZERO, &V[1 * ldv], ldv);

            cgesvj("L", "U", "N", nr, nr, V, ldv, SVA, nr, U, ldu,
                   &cwork[n], lwork - n, rwork, lrwork, info);
            scalem = rwork[0];
            numrank = (INT)(rwork[1] + 0.5f);
            if (nr < n) {
                claset("A", n - nr, nr, CZERO, CZERO, &V[nr], ldv);
                claset("A", nr, n - nr, CZERO, CZERO, &V[nr * ldv], ldv);
                claset("A", n - nr, n - nr, CZERO, CONE, &V[nr + nr * ldv], ldv);
            }

            cunmlq("L", "C", n, n, nr, A, lda, cwork,
                   V, ldv, &cwork[n], lwork - n, &ierr);

        }

        /* .. permute the rows of V */
        clapmr(0, n, n, V, ldv, iwork);

        if (transp) {
            clacpy("A", n, n, V, ldv, U, ldu);
        }

    } else if (jracc && !lsvec && nr == n) {

        claset("L", n - 1, n - 1, CZERO, CZERO, &A[1], lda);

        cgesvj("U", "N", "V", n, n, A, lda, SVA, n, V, ldv,
               cwork, lwork, rwork, lrwork, info);
        scalem = rwork[0];
        numrank = (INT)(rwork[1] + 0.5f);
        clapmr(0, n, n, V, ldv, iwork);

    } else if (lsvec && !rsvec) {
        /* .. Singular Values and Left Singular Vectors .. */

        /* .. second preconditioning step to avoid need to accumulate */
        /*    Jacobi rotations in the Jacobi iterations. */
        for (p = 0; p < nr; p++) {
            cblas_ccopy(n - p, &A[p + p * lda], lda, &U[p + p * ldu], 1);
            clacgv(n - p, &U[p + p * ldu], 1);
        }
        claset("U", nr - 1, nr - 1, CZERO, CZERO, &U[1 * ldu], ldu);

        cgeqrf(n, nr, U, ldu, &cwork[n], &cwork[2 * n], lwork - 2 * n, &ierr);

        for (p = 0; p < nr - 1; p++) {
            cblas_ccopy(nr - p - 1, &U[p + (p + 1) * ldu], ldu, &U[(p + 1) + p * ldu], 1);
            clacgv(n - p, &U[p + p * ldu], 1);
        }
        claset("U", nr - 1, nr - 1, CZERO, CZERO, &U[1 * ldu], ldu);

        cgesvj("L", "U", "N", nr, nr, U, ldu, SVA, nr, A,
               lda, &cwork[n], lwork - n, rwork, lrwork, info);
        scalem = rwork[0];
        numrank = (INT)(rwork[1] + 0.5f);

        if (nr < m) {
            claset("A", m - nr, nr, CZERO, CZERO, &U[nr], ldu);
            if (nr < n1) {
                claset("A", nr, n1 - nr, CZERO, CZERO, &U[nr * ldu], ldu);
                claset("A", m - nr, n1 - nr, CZERO, CONE, &U[nr + nr * ldu], ldu);
            }
        }

        cunmqr("L", "N", m, n1, n, A, lda, cwork, U,
               ldu, &cwork[n], lwork - n, &ierr);

        if (rowpiv)
            claswp(n1, U, ldu, 0, m - 2, &iwork[iwoff], -1);

        for (p = 0; p < n1; p++) {
            xsc = ONE / cblas_scnrm2(m, &U[p * ldu], 1);
            cblas_csscal(m, xsc, &U[p * ldu], 1);
        }

        if (transp) {
            clacpy("A", n, n, U, ldu, V, ldv);
        }

    } else {
        /* .. Full SVD .. */

        if (!jracc) {

        if (!almort) {

            /* Second Preconditioning Step (QRF [with pivoting]) */
            for (p = 0; p < nr; p++) {
                cblas_ccopy(n - p, &A[p + p * lda], lda, &V[p + p * ldv], 1);
                clacgv(n - p, &V[p + p * ldv], 1);
            }

            if (l2pert) {
                xsc = sqrtf(small);
                for (q = 0; q < nr; q++) {
                    ctemp = CMPLXF(xsc * cabsf(V[q + q * ldv]), 0.0f);
                    for (p = 0; p < n; p++) {
                        if ((p > q && cabsf(V[p + q * ldv]) <= temp1) ||
                            (p < q))
                            V[p + q * ldv] = ctemp;
                        if (p < q) V[p + q * ldv] = -V[p + q * ldv];
                    }
                }
            } else {
                claset("U", nr - 1, nr - 1, CZERO, CZERO, &V[1 * ldv], ldv);
            }

            /* Estimate the row scaled condition number of R1 */
            clacpy("L", nr, nr, V, ldv, &cwork[2 * n], nr);
            for (p = 0; p < nr; p++) {
                temp1 = cblas_scnrm2(nr - p, &cwork[2 * n + p * nr + p], 1);
                cblas_csscal(nr - p, ONE / temp1, &cwork[2 * n + p * nr + p], 1);
            }
            cpocon("L", nr, &cwork[2 * n], nr, ONE, &temp1,
                   &cwork[2 * n + nr * nr], rwork, &ierr);
            condr1 = ONE / sqrtf(temp1);

            cond_ok = sqrtf(sqrtf((f32)nr));

            if (condr1 < cond_ok) {
                /* .. the second QRF without pivoting. */
                cgeqrf(n, nr, V, ldv, &cwork[n], &cwork[2 * n], lwork - 2 * n, &ierr);

                if (l2pert) {
                    xsc = sqrtf(small) / epsln;
                    for (p = 1; p < nr; p++) {
                        for (q = 0; q < p; q++) {
                            ctemp = CMPLXF(xsc * ((cabsf(V[p + p * ldv]) < cabsf(V[q + q * ldv]))
                                ? cabsf(V[p + p * ldv]) : cabsf(V[q + q * ldv])), 0.0f);
                            if (cabsf(V[q + p * ldv]) <= temp1)
                                V[q + p * ldv] = ctemp;
                        }
                    }
                }

                if (nr != n)
                    clacpy("A", n, nr, V, ldv, &cwork[2 * n], n);

                /* .. this transposed copy should be better than naive */
                for (p = 0; p < nr - 1; p++) {
                    cblas_ccopy(nr - p - 1, &V[p + (p + 1) * ldv], ldv, &V[(p + 1) + p * ldv], 1);
                    clacgv(nr - p, &V[p + p * ldv], 1);
                }
                V[(nr - 1) + (nr - 1) * ldv] = conjf(V[(nr - 1) + (nr - 1) * ldv]);

                condr2 = condr1;

            } else {

                /* .. ill-conditioned case: second QRF with pivoting */
                for (p = 0; p < nr; p++) {
                    iwork[n + p] = 0;
                }
                cgeqp3(n, nr, V, ldv, &iwork[n], &cwork[n],
                       &cwork[2 * n], lwork - 2 * n, rwork, &ierr);

                if (l2pert) {
                    xsc = sqrtf(small);
                    for (p = 1; p < nr; p++) {
                        for (q = 0; q < p; q++) {
                            ctemp = CMPLXF(xsc * ((cabsf(V[p + p * ldv]) < cabsf(V[q + q * ldv]))
                                ? cabsf(V[p + p * ldv]) : cabsf(V[q + q * ldv])), 0.0f);
                            if (cabsf(V[q + p * ldv]) <= temp1)
                                V[q + p * ldv] = ctemp;
                        }
                    }
                }

                clacpy("A", n, nr, V, ldv, &cwork[2 * n], n);

                if (l2pert) {
                    xsc = sqrtf(small);
                    for (p = 1; p < nr; p++) {
                        for (q = 0; q < p; q++) {
                            ctemp = CMPLXF(xsc * ((cabsf(V[p + p * ldv]) < cabsf(V[q + q * ldv]))
                                ? cabsf(V[p + p * ldv]) : cabsf(V[q + q * ldv])), 0.0f);
                            V[p + q * ldv] = -ctemp;
                        }
                    }
                } else {
                    claset("L", nr - 1, nr - 1, CZERO, CZERO, &V[1], ldv);
                }

                /* Now, compute R2 = L3 * Q3, the LQ factorization. */
                cgelqf(nr, nr, V, ldv, &cwork[2 * n + n * nr],
                       &cwork[2 * n + n * nr + nr], lwork - 2 * n - n * nr - nr, &ierr);

                /* .. and estimate the condition number */
                clacpy("L", nr, nr, V, ldv, &cwork[2 * n + n * nr + nr], nr);
                for (p = 0; p < nr; p++) {
                    temp1 = cblas_scnrm2(p + 1, &cwork[2 * n + n * nr + nr + p], nr);
                    cblas_csscal(p + 1, ONE / temp1, &cwork[2 * n + n * nr + nr + p], nr);
                }
                cpocon("L", nr, &cwork[2 * n + n * nr + nr], nr, ONE, &temp1,
                       &cwork[2 * n + n * nr + nr + nr * nr], rwork, &ierr);
                condr2 = ONE / sqrtf(temp1);

                if (condr2 >= cond_ok) {
                    /* .. save the Householder vectors used for Q3 */
                    clacpy("U", nr, nr, V, ldv, &cwork[2 * n], n);
                }

            }

            if (l2pert) {
                xsc = sqrtf(small);
                for (q = 1; q < nr; q++) {
                    ctemp = xsc * V[q + q * ldv];
                    for (p = 0; p < q; p++) {
                        V[p + q * ldv] = -ctemp;
                    }
                }
            } else {
                claset("U", nr - 1, nr - 1, CZERO, CZERO, &V[1 * ldv], ldv);
            }

            /* Second preconditioning finished; continue with Jacobi SVD */
            if (condr1 < cond_ok) {

                cgesvj("L", "U", "N", nr, nr, V, ldv, SVA, nr, U, ldu,
                       &cwork[2 * n + n * nr + nr], lwork - 2 * n - n * nr - nr,
                       rwork, lrwork, info);
                scalem = rwork[0];
                numrank = (INT)(rwork[1] + 0.5f);
                for (p = 0; p < nr; p++) {
                    cblas_ccopy(nr, &V[p * ldv], 1, &U[p * ldu], 1);
                    cblas_csscal(nr, SVA[p], &V[p * ldv], 1);
                }

                if (nr == n) {
                    cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                                nr, nr, &CONE, A, lda, V, ldv);
                } else {
                    cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasConjTrans, CblasNonUnit,
                                nr, nr, &CONE, &cwork[2 * n], n, V, ldv);
                    if (nr < n) {
                        claset("A", n - nr, nr, CZERO, CZERO, &V[nr], ldv);
                        claset("A", nr, n - nr, CZERO, CZERO, &V[nr * ldv], ldv);
                        claset("A", n - nr, n - nr, CZERO, CONE, &V[nr + nr * ldv], ldv);
                    }
                    cunmqr("L", "N", n, n, nr, &cwork[2 * n], n, &cwork[n],
                           V, ldv, &cwork[2 * n + n * nr + nr],
                           lwork - 2 * n - n * nr - nr, &ierr);
                }

            } else if (condr2 < cond_ok) {

                cgesvj("L", "U", "N", nr, nr, V, ldv, SVA, nr, U,
                       ldu, &cwork[2 * n + n * nr + nr], lwork - 2 * n - n * nr - nr,
                       rwork, lrwork, info);
                scalem = rwork[0];
                numrank = (INT)(rwork[1] + 0.5f);
                for (p = 0; p < nr; p++) {
                    cblas_ccopy(nr, &V[p * ldv], 1, &U[p * ldu], 1);
                    cblas_csscal(nr, SVA[p], &U[p * ldu], 1);
                }
                cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                            nr, nr, &CONE, &cwork[2 * n], n, U, ldu);
                /* .. apply the permutation from the second QR factorization */
                for (q = 0; q < nr; q++) {
                    for (p = 0; p < nr; p++) {
                        cwork[2 * n + n * nr + nr + iwork[n + p]] = U[p + q * ldu];
                    }
                    for (p = 0; p < nr; p++) {
                        U[p + q * ldu] = cwork[2 * n + n * nr + nr + p];
                    }
                }
                if (nr < n) {
                    claset("A", n - nr, nr, CZERO, CZERO, &V[nr], ldv);
                    claset("A", nr, n - nr, CZERO, CZERO, &V[nr * ldv], ldv);
                    claset("A", n - nr, n - nr, CZERO, CONE, &V[nr + nr * ldv], ldv);
                }
                cunmqr("L", "N", n, n, nr, &cwork[2 * n], n, &cwork[n],
                       V, ldv, &cwork[2 * n + n * nr + nr],
                       lwork - 2 * n - n * nr - nr, &ierr);

            } else {
                /* Last line of defense. */
                cgesvj("L", "U", "V", nr, nr, V, ldv, SVA, nr, U,
                       ldu, &cwork[2 * n + n * nr + nr], lwork - 2 * n - n * nr - nr,
                       rwork, lrwork, info);
                scalem = rwork[0];
                numrank = (INT)(rwork[1] + 0.5f);
                if (nr < n) {
                    claset("A", n - nr, nr, CZERO, CZERO, &V[nr], ldv);
                    claset("A", nr, n - nr, CZERO, CZERO, &V[nr * ldv], ldv);
                    claset("A", n - nr, n - nr, CZERO, CONE, &V[nr + nr * ldv], ldv);
                }
                cunmqr("L", "N", n, n, nr, &cwork[2 * n], n, &cwork[n],
                       V, ldv, &cwork[2 * n + n * nr + nr],
                       lwork - 2 * n - n * nr - nr, &ierr);

                cunmlq("L", "C", nr, nr, nr, &cwork[2 * n], n,
                       &cwork[2 * n + n * nr], U, ldu,
                       &cwork[2 * n + n * nr + nr],
                       lwork - 2 * n - n * nr - nr, &ierr);
                for (q = 0; q < nr; q++) {
                    for (p = 0; p < nr; p++) {
                        cwork[2 * n + n * nr + nr + iwork[n + p]] = U[p + q * ldu];
                    }
                    for (p = 0; p < nr; p++) {
                        U[p + q * ldu] = cwork[2 * n + n * nr + nr + p];
                    }
                }

            }

            /* Permute the rows of V using the (column) permutation from the */
            /* first QRF. Also, scale the columns to make them unit in */
            /* Euclidean norm. This applies to all cases. */
            temp1 = sqrtf((f32)n) * epsln;
            for (q = 0; q < n; q++) {
                for (p = 0; p < n; p++) {
                    cwork[2 * n + n * nr + nr + iwork[p]] = V[p + q * ldv];
                }
                for (p = 0; p < n; p++) {
                    V[p + q * ldv] = cwork[2 * n + n * nr + nr + p];
                }
                xsc = ONE / cblas_scnrm2(n, &V[q * ldv], 1);
                if (xsc < (ONE - temp1) || xsc > (ONE + temp1))
                    cblas_csscal(n, xsc, &V[q * ldv], 1);
            }

            /* At this moment, V contains the right singular vectors of A.
             * Next, assemble the left singular vector matrix U (M x N). */
            if (nr < m) {
                claset("A", m - nr, nr, CZERO, CZERO, &U[nr], ldu);
                if (nr < n1) {
                    claset("A", nr, n1 - nr, CZERO, CZERO, &U[nr * ldu], ldu);
                    claset("A", m - nr, n1 - nr, CZERO, CONE, &U[nr + nr * ldu], ldu);
                }
            }

            cunmqr("L", "N", m, n1, n, A, lda, cwork, U,
                   ldu, &cwork[n], lwork - n, &ierr);

            /* The columns of U are normalized. */
            temp1 = sqrtf((f32)m) * epsln;
            for (p = 0; p < nr; p++) {
                xsc = ONE / cblas_scnrm2(m, &U[p * ldu], 1);
                if (xsc < (ONE - temp1) || xsc > (ONE + temp1))
                    cblas_csscal(m, xsc, &U[p * ldu], 1);
            }

            if (rowpiv)
                claswp(n1, U, ldu, 0, m - 2, &iwork[iwoff], -1);

        } else {
            /* .. the initial matrix A has almost orthogonal columns and
             * the second QRF is not needed */

            clacpy("U", n, n, A, lda, &cwork[n], n);
            if (l2pert) {
                xsc = sqrtf(small);
                for (p = 1; p < n; p++) {
                    ctemp = xsc * cwork[n + p * n + p];
                    for (q = 0; q < p; q++) {
                        cwork[n + q * n + p] = -ctemp;
                    }
                }
            } else {
                claset("L", n - 1, n - 1, CZERO, CZERO, &cwork[n + 1], n);
            }

            cgesvj("U", "U", "N", n, n, &cwork[n], n, SVA,
                   n, U, ldu, &cwork[n + n * n], lwork - n - n * n,
                   rwork, lrwork, info);

            scalem = rwork[0];
            numrank = (INT)(rwork[1] + 0.5f);
            for (p = 0; p < n; p++) {
                cblas_ccopy(n, &cwork[n + p * n], 1, &U[p * ldu], 1);
                cblas_csscal(n, SVA[p], &cwork[n + p * n], 1);
            }

            cblas_ctrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                        n, n, &CONE, A, lda, &cwork[n], n);
            for (p = 0; p < n; p++) {
                cblas_ccopy(n, &cwork[n + p], n, &V[iwork[p]], ldv);
            }
            temp1 = sqrtf((f32)n) * epsln;
            for (p = 0; p < n; p++) {
                xsc = ONE / cblas_scnrm2(n, &V[p * ldv], 1);
                if (xsc < (ONE - temp1) || xsc > (ONE + temp1))
                    cblas_csscal(n, xsc, &V[p * ldv], 1);
            }

            /* Assemble the left singular vector matrix U (M x N). */
            if (n < m) {
                claset("A", m - n, n, CZERO, CZERO, &U[n], ldu);
                if (n < n1) {
                    claset("A", n, n1 - n, CZERO, CZERO, &U[n * ldu], ldu);
                    claset("A", m - n, n1 - n, CZERO, CONE, &U[n + n * ldu], ldu);
                }
            }
            cunmqr("L", "N", m, n1, n, A, lda, cwork, U,
                   ldu, &cwork[n], lwork - n, &ierr);
            temp1 = sqrtf((f32)m) * epsln;
            for (p = 0; p < n1; p++) {
                xsc = ONE / cblas_scnrm2(m, &U[p * ldu], 1);
                if (xsc < (ONE - temp1) || xsc > (ONE + temp1))
                    cblas_csscal(m, xsc, &U[p * ldu], 1);
            }

            if (rowpiv)
                claswp(n1, U, ldu, 0, m - 2, &iwork[iwoff], -1);

        }

        } else {
            /* This branch deploys a preconditioned Jacobi SVD with explicitly
             * accumulated rotations. It is included as optional, mainly for
             * experimental purposes. It does perform well, and can also be used.
             * In this implementation, this branch will be automatically activated
             * if the  condition number sigma_max(A) / sigma_min(A) is predicted
             * to be greater than the overflow threshold. This is because the
             * a posteriori computation of the singular vectors assumes robust
             * implementation of BLAS and some LAPACK procedures, capable of working
             * in presence of extreme values, e.g. when the singular values spread from
             * the underflow to the overflow threshold. */

            for (p = 0; p < nr; p++) {
                cblas_ccopy(n - p, &A[p + p * lda], lda, &V[p + p * ldv], 1);
                clacgv(n - p, &V[p + p * ldv], 1);
            }

            if (l2pert) {
                xsc = sqrtf(small / epsln);
                for (q = 0; q < nr; q++) {
                    ctemp = CMPLXF(xsc * cabsf(V[q + q * ldv]), 0.0f);
                    for (p = 0; p < n; p++) {
                        if ((p > q && cabsf(V[p + q * ldv]) <= temp1) ||
                            (p < q))
                            V[p + q * ldv] = ctemp;
                        if (p < q) V[p + q * ldv] = -V[p + q * ldv];
                    }
                }
            } else {
                claset("U", nr - 1, nr - 1, CZERO, CZERO, &V[1 * ldv], ldv);
            }

            cgeqrf(n, nr, V, ldv, &cwork[n], &cwork[2 * n], lwork - 2 * n, &ierr);
            clacpy("L", n, nr, V, ldv, &cwork[2 * n], n);

            for (p = 0; p < nr; p++) {
                cblas_ccopy(nr - p, &V[p + p * ldv], ldv, &U[p + p * ldu], 1);
                clacgv(nr - p, &U[p + p * ldu], 1);
            }

            if (l2pert) {
                xsc = sqrtf(small / epsln);
                for (q = 1; q < nr; q++) {
                    for (p = 0; p < q; p++) {
                        ctemp = CMPLXF(xsc * ((cabsf(U[p + p * ldu]) < cabsf(U[q + q * ldu]))
                            ? cabsf(U[p + p * ldu]) : cabsf(U[q + q * ldu])), 0.0f);
                        U[p + q * ldu] = -ctemp;
                    }
                }
            } else {
                claset("U", nr - 1, nr - 1, CZERO, CZERO, &U[1 * ldu], ldu);
            }

            cgesvj("G", "U", "V", nr, nr, U, ldu, SVA,
                   n, V, ldv, &cwork[2 * n + n * nr], lwork - 2 * n - n * nr,
                   rwork, lrwork, info);
            scalem = rwork[0];
            numrank = (INT)(rwork[1] + 0.5f);

            if (nr < n) {
                claset("A", n - nr, nr, CZERO, CZERO, &V[nr], ldv);
                claset("A", nr, n - nr, CZERO, CZERO, &V[nr * ldv], ldv);
                claset("A", n - nr, n - nr, CZERO, CONE, &V[nr + nr * ldv], ldv);
            }

            cunmqr("L", "N", n, n, nr, &cwork[2 * n], n, &cwork[n],
                   V, ldv, &cwork[2 * n + n * nr + nr],
                   lwork - 2 * n - n * nr - nr, &ierr);

            temp1 = sqrtf((f32)n) * epsln;
            for (q = 0; q < n; q++) {
                for (p = 0; p < n; p++) {
                    cwork[2 * n + n * nr + nr + iwork[p]] = V[p + q * ldv];
                }
                for (p = 0; p < n; p++) {
                    V[p + q * ldv] = cwork[2 * n + n * nr + nr + p];
                }
                xsc = ONE / cblas_scnrm2(n, &V[q * ldv], 1);
                if (xsc < (ONE - temp1) || xsc > (ONE + temp1))
                    cblas_csscal(n, xsc, &V[q * ldv], 1);
            }

            if (nr < m) {
                claset("A", m - nr, nr, CZERO, CZERO, &U[nr], ldu);
                if (nr < n1) {
                    claset("A", nr, n1 - nr, CZERO, CZERO, &U[nr * ldu], ldu);
                    claset("A", m - nr, n1 - nr, CZERO, CONE, &U[nr + nr * ldu], ldu);
                }
            }

            cunmqr("L", "N", m, n1, n, A, lda, cwork, U,
                   ldu, &cwork[n], lwork - n, &ierr);

            if (rowpiv)
                claswp(n1, U, ldu, 0, m - 2, &iwork[iwoff], -1);

        }

        /* .. swap U and V because the procedure worked on A^* */
        if (transp) {
            for (p = 0; p < n; p++) {
                cblas_cswap(n, &U[p * ldu], 1, &V[p * ldv], 1);
            }
        }

    }
    /* end of the full SVD */

    /* Undo scaling, if necessary (and possible) */

    if (uscal2 <= (big / SVA[0]) * uscal1) {
        slascl("G", 0, 0, uscal1, uscal2, nr, 1, SVA, n, &ierr);
        uscal1 = ONE;
        uscal2 = ONE;
    }

    if (nr < n) {
        for (p = nr; p < n; p++) {
            SVA[p] = ZERO;
        }
    }

    rwork[0] = uscal2 * scalem;
    rwork[1] = uscal1;
    if (errest) rwork[2] = sconda;
    if (lsvec && rsvec) {
        rwork[3] = condr1;
        rwork[4] = condr2;
    }
    if (l2tran) {
        rwork[5] = entra;
        rwork[6] = entrat;
    }

    iwork[0] = nr;
    iwork[1] = numrank;
    iwork[2] = warning;
    if (transp) {
        iwork[3] = 1;
    } else {
        iwork[3] = -1;
    }

    return;
}
