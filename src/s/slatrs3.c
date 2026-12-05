/**
 * @file slatrs3.c
 * @brief SLATRS3 solves a triangular system of equations with the scale factors set to prevent overflow.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_single.h"

/**
 * SLATRS3 solves one of the triangular systems
 * @rst
 * .. code-block:: text
 *
 *     A * X = B * diag(scale)  or  A**T * X = B * diag(scale)
 * @endrst
 * with scaling to prevent overflow. Here A is an upper or lower
 * triangular matrix, A**T denotes the transpose of A. X and B are
 * n by nrhs matrices and `scale` is an nrhs element vector of scaling
 * factors. A scaling factor `scale[j]` is usually less than or equal
 * to 1, chosen such that X(:,j) is less than the overflow threshold.
 * If the matrix A is singular (A(j,j) = 0 for some j), then
 * a non-trivial solution to A*X = 0 is returned. If the system is
 * so badly scaled that the solution cannot be represented as
 * `(1/scale[k])*X(:,k)`, then x(:,k) = 0 and `scale[k]` is returned.
 *
 * This is a BLAS-3 version of LATRS for solving several right
 * hand sides simultaneously.
 *
 * @param[in]     uplo   Specifies whether the matrix A is upper or lower triangular.
 *                       - `'U'`: Upper triangular
 *                       - `'L'`: Lower triangular
 * @param[in]     trans  Specifies the operation applied to A.
 *                       - `'N'`: Solve A * x = s*b (No transpose)
 *                       - `'T'`: Solve A**T* x = s*b (Transpose)
 *                       - `'C'`: Solve A**T* x = s*b (Conjugate transpose = Transpose)
 * @param[in]     diag   Specifies whether or not the matrix A is unit triangular.
 *                       - `'N'`: Non-unit triangular
 *                       - `'U'`: Unit triangular
 * @param[in]     normin Specifies whether `cnorm` has been set or not.
 *                       - `'Y'`: `cnorm` contains the column norms on entry
 *                       - `'N'`: `cnorm` is not set on entry. On exit, the norms will
 *                         be computed and stored in `cnorm`.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     nrhs   The number of columns of X. `nrhs>=0`.
 * @param[in]     A      Array of dimension `(lda,n)`.
 *                       The triangular matrix A. If `uplo='U'`, the leading n by n
 *                       upper triangular part of the array A contains the upper
 *                       triangular matrix, and the strictly lower triangular part of
 *                       A is not referenced. If `uplo='L'`, the leading n by n lower
 *                       triangular part of the array A contains the lower triangular
 *                       matrix, and the strictly upper triangular part of A is not
 *                       referenced. If `diag='U'`, the diagonal elements of A are
 *                       also not referenced and are assumed to be 1.
 * @param[in]     lda    The leading dimension of the array A. `lda>=max(1,n)`.
 * @param[in,out] X      Array of dimension `(ldx,nrhs)`.
 *                       On entry, the right hand side B of the triangular system.
 *                       On exit, X is overwritten by the solution matrix X.
 * @param[in]     ldx    The leading dimension of the array X. `ldx>=max(1,n)`.
 * @param[out]    scale  Array of dimension `nrhs`.
 *                       The scaling factor s(k) is for the triangular system
 *                       A * x(:,k) = s(k)*b(:,k) or A**T* x(:,k) = s(k)*b(:,k).
 *                       If `scale=0`, the matrix A is singular or badly scaled.
 *                       If A(j,j) = 0 is encountered, a non-trivial vector x(:,k)
 *                       that is an exact or approximate solution to A*x(:,k) = 0
 *                       is returned. If the system so badly scaled that solution
 *                       cannot be presented as x(:,k) * 1/s(k), then x(:,k) = 0
 *                       is returned.
 * @param[in,out] cnorm  Array of dimension `n`.
 *                       If `normin='Y'`, `cnorm` is an input argument and `cnorm[j]`
 *                       contains the norm of the off-diagonal part of the j-th column
 *                       of A. If `trans='N'`, `cnorm[j]` must be greater than or equal
 *                       to the infinity-norm, and if `trans='T'` or `'C'`, `cnorm[j]`
 *                       must be greater than or equal to the 1-norm.
 *                       If `normin='N'`, `cnorm` is an output argument and `cnorm[j]`
 *                       returns the 1-norm of the offdiagonal part of the j-th column
 *                       of A.
 * @param[out]    work   Array of dimension `max(1,lwork)`.
 *                       On exit, if `info=0`, `work[0]` returns the optimal size of
 *                       `work`.
 * @param[in]     lwork  The dimension of the array `work`.
 *                       If `min(n,nrhs)=0`, `lwork>=1`, else
 *                       `lwork>=NBA*max(NBA,min(nrhs,32))+NBA*NBA`, where
 *                       NBA = (n + NB - 1)/NB and NB is the optimal block size.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal dimensions of the `work` array,
 *                       returns this value as the first entry of the `work` array,
 *                       and no error message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                         - `info=0`: successful exit
 *                         - `info<0`: if `info=-k`, the k-th argument had an illegal
 *                           value
 *
 * @par Further Details:
 * @rst
 * The algorithm follows the structure of a block triangular solve.
 * The diagonal block is solved with a call to the robust triangular
 * solver LATRS for every right-hand side RHS = 0, ..., nrhs-1
 *
 * .. code-block:: text
 *
 *     op(A( J, J )) * x( J, RHS ) = SCALOC * b( J, RHS ),
 *
 * where op( A ) = A or op( A ) = A**T.
 * The linear block updates operate on block columns of X,
 *
 * .. code-block:: text
 *
 *     B( I, K ) - op(A( I, J )) * X( J, K )
 *
 * and use GEMM. To avoid overflow in the linear block update, the worst case
 * growth is estimated. For every RHS, a scale factor s <= 1.0 is computed
 * such that
 *
 * .. code-block:: text
 *
 *       || s * B( I, RHS )||_oo
 *     + || op(A( I, J )) ||_oo * || s *  X( J, RHS ) ||_oo <= Overflow threshold
 *
 * Once all columns of a block column have been rescaled (BLAS-1), the linear
 * update is executed with GEMM without overflow.
 *
 * To limit rescaling, local scale factors track the scaling of column segments.
 * There is one local scale factor s( I, RHS ) per block row I = 0, ..., NBA-1
 * per right-hand side column RHS = 0, ..., nrhs-1. The global scale factor
 * ``scale[RHS]`` is chosen as the smallest local scale factor s( I, RHS )
 * I = 0, ..., NBA-1.
 * A triangular solve op(A( J, J )) * x( J, RHS ) = SCALOC * b( J, RHS )
 * updates the local scale factor s( J, RHS ) := s( J, RHS ) * SCALOC. The
 * linear update of potentially inconsistently scaled vector segments
 *
 * .. code-block:: text
 *
 *     s( I, RHS ) * b( I, RHS ) - op(A( I, J )) * ( s( J, RHS )* x( J, RHS ) )
 *
 * computes a consistent scaling SCAMIN = MIN( s(I, RHS ), s(J, RHS) ) and,
 * if necessary, rescales the blocks prior to calling GEMM.
 * @endrst
 *
 * @par References:
 * @rst
 * C. C. Kjelgaard Mikkelsen, A. B. Schwarz and L. Karlsson (2019).
 * Parallel robust solution of triangular linear systems. Concurrency
 * and Computation: Practice and Experience, 31(19), e5064.
 * @endrst
 */
void slatrs3(
    const char* uplo,
    const char* trans,
    const char* diag,
    const char* normin,
    const INT n,
    const INT nrhs,
    const f32* restrict A,
    const INT lda,
    f32* restrict X,
    const INT ldx,
    f32* restrict scale,
    f32* restrict cnorm,
    f32* restrict work,
    const INT lwork,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
#define NRHSMIN 2
#define NBRHS 32
#define NBMIN 8
#define NBMAX 64

    f32 W[NBMAX];
    f32 XNRM[NBRHS];

    INT upper, notran, nounit, lquery;
    INT awrk, i, ifirst, iinc, ilast, ii, i1, i2, j;
    INT jfirst, jinc, jlast, j1, j2, k, kk, k1, k2;
    INT lanrm, lds, lscale, nb, nba, nbx, rhs, lwmin;
    f32 anrm, bignum, bnrm, rscal, scal, scaloc;
    f32 scamin, smlnum, tmax;

    *info = 0;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    notran = (trans[0] == 'N' || trans[0] == 'n');
    nounit = (diag[0] == 'N' || diag[0] == 'n');
    lquery = (lwork == -1);

    /* Partition A and X into blocks */
    nb = lapack_get_nb("LATRS");
    if (nb < NBMIN) nb = NBMIN;
    if (nb > NBMAX) nb = NBMAX;

    nba = (n + nb - 1) / nb;
    if (nba < 1) nba = 1;
    nbx = (nrhs + NBRHS - 1) / NBRHS;
    if (nbx < 1) nbx = 1;

    /* Compute the workspace */
    /* The workspace comprises two parts.
     * The first part stores the local scale factors. Each simultaneously
     * computed right-hand side requires one local scale factor per block
     * row. WORK( I+KK*LDS ) is the scale factor of the vector
     * segment associated with the I-th block row and the KK-th vector
     * in the block column.
     * The second part stores upper bounds of the triangular A. There are
     * a total of NBA x NBA blocks, of which only the upper triangular
     * part or the lower triangular part is referenced. The upper bound of
     * the block A( I, J ) is stored as WORK( AWRK + I + J * NBA ).
     */
    INT minrhs = (nrhs < NBRHS) ? nrhs : NBRHS;
    lscale = nba * ((nba > minrhs) ? nba : minrhs);
    lds = nba;
    lanrm = nba * nba;
    awrk = lscale;

    if (n == 0 || nrhs == 0) {
        lwmin = 1;
    } else {
        lwmin = lscale + lanrm;
    }
    work[0] = sroundup_lwork(lwmin);

    /* Test the input parameters */
    if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -1;
    } else if (!notran && !(trans[0] == 'T' || trans[0] == 't') &&
               !(trans[0] == 'C' || trans[0] == 'c')) {
        *info = -2;
    } else if (!nounit && !(diag[0] == 'U' || diag[0] == 'u')) {
        *info = -3;
    } else if (!(normin[0] == 'Y' || normin[0] == 'y') &&
               !(normin[0] == 'N' || normin[0] == 'n')) {
        *info = -4;
    } else if (n < 0) {
        *info = -5;
    } else if (nrhs < 0) {
        *info = -6;
    } else if (lda < (n > 1 ? n : 1)) {
        *info = -8;
    } else if (ldx < (n > 1 ? n : 1)) {
        *info = -10;
    } else if (!lquery && lwork < lwmin) {
        *info = -14;
    }

    if (*info != 0) {
        xerbla("SLATRS3", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Initialize scaling factors */
    for (kk = 0; kk < nrhs; kk++) {
        scale[kk] = ONE;
    }

    /* Quick return if possible */
    if (n == 0 || nrhs == 0) {
        return;
    }

    /* Determine machine dependent constant to control overflow. */
    bignum = slamch("O");
    smlnum = slamch("S");

    /* Use unblocked code for small problems */
    if (nrhs < NRHSMIN) {
        slatrs(uplo, trans, diag, normin, n, A, lda, &X[0], &scale[0], cnorm, info);
        for (k = 1; k < nrhs; k++) {
            slatrs(uplo, trans, diag, "Y", n, A, lda, &X[k * ldx], &scale[k], cnorm, info);
        }
        return;
    }

    /* Compute norms of blocks of A excluding diagonal blocks and find
     * the block with the largest norm TMAX. */
    tmax = ZERO;
    for (j = 0; j < nba; j++) {
        j1 = j * nb;
        j2 = ((j + 1) * nb < n) ? (j + 1) * nb : n;

        if (upper) {
            ifirst = 0;
            ilast = j - 1;
        } else {
            ifirst = j + 1;
            ilast = nba - 1;
        }

        for (i = ifirst; i <= ilast; i++) {
            i1 = i * nb;
            i2 = ((i + 1) * nb < n) ? (i + 1) * nb : n;

            /* Compute upper bound of A( i1:i2-1, j1:j2-1 ) */
            if (notran) {
                anrm = slange("I", i2 - i1, j2 - j1, &A[i1 + j1 * lda], lda, W);
                work[awrk + i + j * nba] = anrm;
            } else {
                anrm = slange("1", i2 - i1, j2 - j1, &A[i1 + j1 * lda], lda, W);
                work[awrk + j + i * nba] = anrm;
            }
            tmax = (tmax > anrm) ? tmax : anrm;
        }
    }

    if (!(tmax <= slamch("O"))) {
        /* Some matrix entries have huge absolute value. At least one upper
         * bound norm( A(i1:i2-1, j1:j2-1), 'I') is not a valid floating-point
         * number, either due to overflow in LANGE or due to Inf in A.
         * Fall back to LATRS. Set normin = 'N' for every right-hand side to
         * force computation of TSCAL in LATRS to avoid the likely overflow
         * in the computation of the column norms CNORM. */
        for (k = 0; k < nrhs; k++) {
            slatrs(uplo, trans, diag, "N", n, A, lda, &X[k * ldx], &scale[k], cnorm, info);
        }
        return;
    }

    /* Every right-hand side requires workspace to store NBA local scale
     * factors. To save workspace, X is computed successively in block columns
     * of width NBRHS, requiring a total of NBA x NBRHS space. If sufficient
     * workspace is available, larger values of NBRHS or NBRHS = NRHS are viable.
     */
    for (k = 0; k < nbx; k++) {
        /* Loop over block columns (index = K) of X and, for column-wise scalings,
         * over individual columns (index = KK).
         * K1: column index of the first column in X( J, K )
         * K2: column index of the first column in X( J, K+1 )
         * so the K2 - K1 is the column count of the block X( J, K ) */
        k1 = k * NBRHS;
        k2 = ((k + 1) * NBRHS < nrhs) ? (k + 1) * NBRHS : nrhs;

        /* Initialize local scaling factors of current block column X( J, K ) */
        for (kk = 0; kk < k2 - k1; kk++) {
            for (i = 0; i < nba; i++) {
                work[i + (kk + 1) * lds] = ONE;
            }
        }

        if (notran) {
            /* Solve A * X(:, K1:K2-1) = B * diag(scale(K1:K2-1)) */
            if (upper) {
                jfirst = nba - 1;
                jlast = 0;
                jinc = -1;
            } else {
                jfirst = 0;
                jlast = nba - 1;
                jinc = 1;
            }
        } else {
            /* Solve A**T * X(:, K1:K2-1) = B * diag(scale(K1:K2-1)) */
            if (upper) {
                jfirst = 0;
                jlast = nba - 1;
                jinc = 1;
            } else {
                jfirst = nba - 1;
                jlast = 0;
                jinc = -1;
            }
        }

        for (j = jfirst; (jinc > 0) ? (j <= jlast) : (j >= jlast); j += jinc) {
            /* J1: row index of the first row in A( J, J )
             * J2: row index of the first row in A( J+1, J+1 )
             * so that J2 - J1 is the row count of the block A( J, J ) */
            j1 = j * nb;
            j2 = ((j + 1) * nb < n) ? (j + 1) * nb : n;

            /* Solve op(A( J, J )) * X( J, RHS ) = SCALOC * B( J, RHS )
             * for all right-hand sides in the current block column,
             * one RHS at a time. */
            for (kk = 0; kk < k2 - k1; kk++) {
                rhs = k1 + kk;
                if (kk == 0) {
                    slatrs(uplo, trans, diag, "N", j2 - j1,
                           &A[j1 + j1 * lda], lda, &X[j1 + rhs * ldx],
                           &scaloc, cnorm, info);
                } else {
                    slatrs(uplo, trans, diag, "Y", j2 - j1,
                           &A[j1 + j1 * lda], lda, &X[j1 + rhs * ldx],
                           &scaloc, cnorm, info);
                }

                /* Find largest absolute value entry in the vector segment
                 * X( J1:J2-1, RHS ) as an upper bound for the worst case
                 * growth in the linear updates.
                 */
                XNRM[kk] = slange("I", j2 - j1, 1, &X[j1 + rhs * ldx], ldx, W);

                if (scaloc == ZERO) {
                    /* LATRS found that A is singular through A(j,j) = 0.
                     * Reset the computation x(0:n-1) = 0, x(j) = 1, SCALE = 0
                     * and compute A*x = 0 (or A**T*x = 0). Note that
                     * X(J1:J2-1, KK) is set by LATRS. */
                    scale[rhs] = ZERO;
                    for (ii = 0; ii < j1; ii++) {
                        X[ii + kk * ldx] = ZERO;
                    }
                    for (ii = j2; ii < n; ii++) {
                        X[ii + kk * ldx] = ZERO;
                    }
                    /* Discard the local scale factors */
                    for (ii = 0; ii < nba; ii++) {
                        work[ii + (kk + 1) * lds] = ONE;
                    }
                    scaloc = ONE;
                } else if (scaloc * work[j + (kk + 1) * lds] == ZERO) {
                    /* LATRS computed a valid scale factor, but combined with
                     * the current scaling the solution does not have a
                     * scale factor > 0. */
                    scal = work[j + (kk + 1) * lds] / smlnum;
                    scaloc = scaloc * scal;
                    work[j + (kk + 1) * lds] = smlnum;
                    /* If LATRS overestimated the growth, x may be
                     * rescaled to preserve a valid combined scale
                     * factor WORK( J, KK ) > 0. */
                    rscal = ONE / scaloc;
                    if (XNRM[kk] * rscal <= bignum) {
                        XNRM[kk] = XNRM[kk] * rscal;
                        cblas_sscal(j2 - j1, rscal, &X[j1 + rhs * ldx], 1);
                        scaloc = ONE;
                    } else {
                        /* The system op(A) * x = b is badly scaled and its
                         * solution cannot be represented as (1/scale) * x.
                         * Set x to zero. This approach deviates from LATRS
                         * where a completely meaningless non-zero vector
                         * is returned that is not a solution to op(A) * x = b. */
                        scale[rhs] = ZERO;
                        for (ii = 0; ii < n; ii++) {
                            X[ii + kk * ldx] = ZERO;
                        }
                        /* Discard the local scale factors */
                        for (ii = 0; ii < nba; ii++) {
                            work[ii + (kk + 1) * lds] = ONE;
                        }
                        scaloc = ONE;
                    }
                }
                scaloc = scaloc * work[j + (kk + 1) * lds];
                work[j + (kk + 1) * lds] = scaloc;
            }

            /* Linear block updates */
            if (notran) {
                if (upper) {
                    ifirst = j - 1;
                    ilast = 0;
                    iinc = -1;
                } else {
                    ifirst = j + 1;
                    ilast = nba - 1;
                    iinc = 1;
                }
            } else {
                if (upper) {
                    ifirst = j + 1;
                    ilast = nba - 1;
                    iinc = 1;
                } else {
                    ifirst = j - 1;
                    ilast = 0;
                    iinc = -1;
                }
            }

            for (i = ifirst; (iinc > 0) ? (i <= ilast) : (i >= ilast); i += iinc) {
                /* I1: row index of the first column in X( I, K )
                 * I2: row index of the first column in X( I+1, K )
                 * so the I2 - I1 is the row count of the block X( I, K ) */
                i1 = i * nb;
                i2 = ((i + 1) * nb < n) ? (i + 1) * nb : n;

                /* Prepare the linear update to be executed with GEMM.
                 * For each column, compute a consistent scaling, a
                 * scaling factor to survive the linear update, and
                 * rescale the column segments, if necessary. Then
                 * the linear update is safely executed.
                 */
                for (kk = 0; kk < k2 - k1; kk++) {
                    rhs = k1 + kk;
                    /* Compute consistent scaling */
                    scamin = work[i + (kk + 1) * lds];
                    scamin = (scamin < work[j + (kk + 1) * lds]) ? scamin : work[j + (kk + 1) * lds];

                    /* Compute scaling factor to survive the linear update
                     * simulating consistent scaling.
                     */
                    bnrm = slange("I", i2 - i1, 1, &X[i1 + rhs * ldx], ldx, W);
                    bnrm = bnrm * (scamin / work[i + (kk + 1) * lds]);
                    XNRM[kk] = XNRM[kk] * (scamin / work[j + (kk + 1) * lds]);
                    anrm = work[awrk + i + j * nba];
                    scaloc = slarmm(anrm, XNRM[kk], bnrm);

                    /* Simultaneously apply the robust update factor and the
                     * consistency scaling factor to B( I, KK ) and B( J, KK ). */
                    scal = (scamin / work[i + (kk + 1) * lds]) * scaloc;
                    if (scal != ONE) {
                        cblas_sscal(i2 - i1, scal, &X[i1 + rhs * ldx], 1);
                        work[i + (kk + 1) * lds] = scamin * scaloc;
                    }

                    scal = (scamin / work[j + (kk + 1) * lds]) * scaloc;
                    if (scal != ONE) {
                        cblas_sscal(j2 - j1, scal, &X[j1 + rhs * ldx], 1);
                        work[j + (kk + 1) * lds] = scamin * scaloc;
                    }
                }

                if (notran) {
                    /* B( I, K ) := B( I, K ) - A( I, J ) * X( J, K ) */
                    cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                i2 - i1, k2 - k1, j2 - j1, -ONE,
                                &A[i1 + j1 * lda], lda, &X[j1 + k1 * ldx], ldx,
                                ONE, &X[i1 + k1 * ldx], ldx);
                } else {
                    /* B( I, K ) := B( I, K ) - A( J, I )**T * X( J, K ) */
                    cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                                i2 - i1, k2 - k1, j2 - j1, -ONE,
                                &A[j1 + i1 * lda], lda, &X[j1 + k1 * ldx], ldx,
                                ONE, &X[i1 + k1 * ldx], ldx);
                }
            }
        }

        /* Reduce local scaling factors */
        for (kk = 0; kk < k2 - k1; kk++) {
            rhs = k1 + kk;
            for (i = 0; i < nba; i++) {
                scale[rhs] = (scale[rhs] < work[i + (kk + 1) * lds]) ? scale[rhs] : work[i + (kk + 1) * lds];
            }
        }

        /* Realize consistent scaling */
        for (kk = 0; kk < k2 - k1; kk++) {
            rhs = k1 + kk;
            if (scale[rhs] != ONE && scale[rhs] != ZERO) {
                for (i = 0; i < nba; i++) {
                    i1 = i * nb;
                    i2 = ((i + 1) * nb < n) ? (i + 1) * nb : n;
                    scal = scale[rhs] / work[i + (kk + 1) * lds];
                    if (scal != ONE) {
                        cblas_sscal(i2 - i1, scal, &X[i1 + rhs * ldx], 1);
                    }
                }
            }
        }
    }

    work[0] = sroundup_lwork(lwmin);
}
