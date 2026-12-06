/**
 * @file claqp2rk.c
 * @brief CLAQP2RK computes truncated QR factorization with column pivoting of a complex matrix block using Level 2 BLAS.
 */

#include <complex.h>
#include <math.h>
#include <float.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CLAQP2RK computes a truncated (rank K) or full rank Householder QR
 * factorization with column pivoting of the complex matrix
 * block `A[ioffset:m-1, 0:n-1]` as
 * @rst
 * .. code-block:: text
 *
 *     A * P(K) = Q(K) * R(K).
 * @endrst
 * The routine uses Level 2 BLAS. The block `A[0:ioffset-1, 0:n-1]`
 * is accordingly pivoted, but not factorized.
 *
 * The routine also overwrites the right-hand-sides matrix block B
 * stored in `A[ioffset:m-1, n:n+nrhs-1]` with `Q(K)**H * B`.
 *
 * @param[in]     m            The number of rows of the matrix A. `m>=0`.
 * @param[in]     n            The number of columns of the matrix A. `n>=0`.
 * @param[in]     nrhs         The number of right hand sides, i.e., the number of
 *                             columns of the matrix B. `nrhs>=0`.
 * @param[in]     ioffset      The number of rows of the matrix A that must be pivoted
 *                             but not factorized. `ioffset>=0`.
 *                             `ioffset` also represents the number of columns of the whole
 *                             original matrix A_orig that have been factorized
 *                             in the previous steps.
 * @param[in]     kmax         The first factorization stopping criterion. `kmax>=0`.
 *                             The maximum number of columns of the matrix A to factorize,
 *                             i.e. the maximum factorization rank.
 *                             - If `kmax>=min(m-ioffset,n)`, then this stopping
 *                               criterion is not used, factorize columns
 *                               depending on `abstol` and `reltol`.
 *                             - If `kmax=0`, then this stopping criterion is
 *                               satisfied on input and the routine exits immediately.
 *                               This means that the factorization is not performed,
 *                               the matrices A and B and the array `jpiv`
 *                               are not modified.
 * @param[in]     abstol       Cannot be NaN.
 *                             The second factorization stopping criterion.
 *                             The absolute tolerance (stopping threshold) for
 *                             maximum column 2-norm of the residual matrix.
 *                             The algorithm converges (stops the factorization) when
 *                             the maximum column 2-norm of the residual matrix
 *                             is less than or equal to `abstol`.
 *                             - If `abstol<0.0`, then this stopping criterion is not
 *                               used, the routine factorizes columns depending
 *                               on `kmax` and `reltol`.
 *                               This includes the case `abstol=-Inf`.
 *                             - If `0.0<=abstol` then the input value
 *                               of `abstol` is used.
 * @param[in]     reltol       Cannot be NaN.
 *                             The third factorization stopping criterion.
 *                             The tolerance (stopping threshold) for the ratio of the
 *                             maximum column 2-norm of the residual matrix to the maximum
 *                             column 2-norm of the original matrix A_orig. The algorithm
 *                             converges (stops the factorization), when this ratio is
 *                             less than or equal to `reltol`.
 *                             - If `reltol<0.0`, then this stopping criterion is not
 *                               used, the routine factorizes columns depending
 *                               on `kmax` and `abstol`.
 *                               This includes the case `reltol=-Inf`.
 *                             - If `0.0<=reltol` then the input value of `reltol`
 *                               is used.
 * @param[in]     kp1          The index of the column with the maximum 2-norm in
 *                             the whole original matrix A_orig determined in the
 *                             main routine CGEQP3RK. `0<=kp1<=N_orig_mat-1`.
 * @param[in]     maxc2nrm     The maximum column 2-norm of the whole original
 *                             matrix A_orig computed in the main routine CGEQP3RK.
 *                             `maxc2nrm>=0`.
 * @param[in,out] A            Array of dimension `(lda,n+nrhs)`.
 *                             On entry:
 *                             the `m`-by-`n` matrix A and `m`-by-`nrhs` matrix B, as in
 *                             @rst
 *                             .. code-block:: text
 *
 *                                                     N     NRHS
 *                                 array_A   =   M  [ mat_A, mat_B ]
 *                             @endrst
 *                             On exit:
 *                             1. The elements in block `A[ioffset:m-1, 0:K-1]` below
 *                                the diagonal together with the array `tau` represent
 *                                the unitary matrix Q(K) as a product of elementary
 *                                reflectors.
 *                             2. The upper triangular block of the matrix A stored
 *                                in `A[ioffset:m-1, 0:K-1]` is the triangular factor obtained.
 *                             3. The block of the matrix A stored in `A[0:ioffset-1, 0:n-1]`
 *                                has been accordingly pivoted, but not factorized.
 *                             4. The rest of the array A, block `A[ioffset:m-1, K:n+nrhs-1]`.
 *                                The left part `A[ioffset:m-1, K:n-1]` of this block
 *                                contains the residual of the matrix A, and,
 *                                if `nrhs>0`, the right part of the block
 *                                `A[ioffset:m-1, n:n+nrhs-1]` contains the block of
 *                                the right-hand-side matrix B. Both these blocks have been
 *                                updated by multiplication from the left by `Q(K)**H`.
 * @param[in]     lda          The leading dimension of the array A. `lda>=max(1,m)`.
 * @param[out]    K            Factorization rank of the matrix A, i.e. the rank of
 *                             the factor R, which is the same as the number of non-zero
 *                             rows of the factor R. `0<=K<=min(m-ioffset,kmax,n)`.
 *                             K also represents the number of non-zero Householder
 *                             vectors.
 * @param[out]    maxc2nrmk    The maximum column 2-norm of the residual matrix,
 *                             when the factorization stopped at rank K. `maxc2nrmk>=0`.
 * @param[out]    relmaxc2nrmk The ratio `maxc2nrmk/maxc2nrm` of the maximum column
 *                             2-norm of the residual matrix (when the factorization
 *                             stopped at rank K) to the maximum column 2-norm of the
 *                             whole original matrix A. `relmaxc2nrmk>=0`.
 * @param[in,out] jpiv         Array of dimension `n`.
 *                             Column pivot indices, for `0<=j<=n-1`, column j
 *                             of the matrix A was interchanged with column `jpiv[j]`.
 * @param[out]    tau          Array of dimension `min(m-ioffset,n)`.
 *                             The scalar factors of the elementary reflectors.
 * @param[in,out] vn1          Array of dimension `n`.
 *                             The vector with the partial column norms.
 * @param[in,out] vn2          Array of dimension `n`.
 *                             The vector with the exact column norms.
 * @param[out]    work         Array of dimension `n+nrhs-1`.
 *                             Used in CLARF1F subroutine to apply an elementary
 *                             reflector from the left.
 * @param[out]    info
 *                             - `info=0`: successful exit.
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
void claqp2rk(
    const INT m,
    const INT n,
    const INT nrhs,
    const INT ioffset,
    INT kmax,
    const f32 abstol,
    const f32 reltol,
    const INT kp1,
    const f32 maxc2nrm,
    c64* restrict A,
    const INT lda,
    INT* K,
    f32* maxc2nrmk,
    f32* relmaxc2nrmk,
    INT* restrict jpiv,
    c64* restrict tau,
    f32* restrict vn1,
    f32* restrict vn2,
    c64* restrict work,
    INT* info)
{
    INT i, itemp, j, jmaxc2nrm, kk, kp, minmnfact, minmnupdt;
    f32 hugeval, taunan, temp, temp2, tol3z;

    *info = 0;

    minmnfact = (m - ioffset < n) ? (m - ioffset) : n;
    minmnupdt = (m - ioffset < n + nrhs) ? (m - ioffset) : (n + nrhs);
    kmax = (kmax < minmnfact) ? kmax : minmnfact;
    tol3z = sqrtf(slamch("E"));
    hugeval = slamch("O");

    for (kk = 0; kk < kmax; kk++) {

        i = ioffset + kk;

        if (i == 0) {

            kp = kp1;

        } else {

            kp = kk + cblas_isamax(n - kk, &vn1[kk], 1);

            *maxc2nrmk = vn1[kp];

            if (sisnan(*maxc2nrmk)) {

                *K = kk;
                *info = *K + kp + 1;

                *relmaxc2nrmk = *maxc2nrmk;

                return;
            }

            if (*maxc2nrmk == 0.0f) {

                *K = kk;
                *relmaxc2nrmk = 0.0f;

                for (j = kk; j < minmnfact; j++) {
                    tau[j] = CMPLXF(0.0f, 0.0f);
                }

                return;

            }

            if (*info == 0 && *maxc2nrmk > hugeval) {
                *info = n + kk + kp + 1;
            }

            *relmaxc2nrmk = *maxc2nrmk / maxc2nrm;

            if (*maxc2nrmk <= abstol || *relmaxc2nrmk <= reltol) {

                *K = kk;

                for (j = kk; j < minmnfact; j++) {
                    tau[j] = CMPLXF(0.0f, 0.0f);
                }

                return;

            }

        }

        if (kp != kk) {
            cblas_cswap(m, &A[0 + kp * lda], 1, &A[0 + kk * lda], 1);
            vn1[kp] = vn1[kk];
            vn2[kp] = vn2[kk];
            itemp = jpiv[kp];
            jpiv[kp] = jpiv[kk];
            jpiv[kk] = itemp;
        }

        if (i < m - 1) {
            clarfg(m - i, &A[i + kk * lda], &A[(i + 1) + kk * lda], 1, &tau[kk]);
        } else {
            tau[kk] = CMPLXF(0.0f, 0.0f);
        }

        if (sisnan(crealf(tau[kk]))) {
            taunan = crealf(tau[kk]);
        } else if (sisnan(cimagf(tau[kk]))) {
            taunan = cimagf(tau[kk]);
        } else {
            taunan = 0.0f;
        }

        if (sisnan(taunan)) {
            *K = kk;
            *info = kk + 1;

            *maxc2nrmk = taunan;
            *relmaxc2nrmk = taunan;

            return;
        }

        if (kk < minmnupdt - 1) {
            clarf1f("L", m - i, n + nrhs - kk - 1, &A[i + kk * lda], 1,
                    conjf(tau[kk]), &A[i + (kk + 1) * lda], lda, &work[0]);
        }

        if (kk < minmnfact - 1) {

            for (j = kk + 1; j < n; j++) {
                if (vn1[j] != 0.0f) {

                    temp = 1.0f - ((cabsf(A[i + j * lda]) / vn1[j]) * (cabsf(A[i + j * lda]) / vn1[j]));
                    temp = (temp > 0.0f) ? temp : 0.0f;
                    temp2 = temp * ((vn1[j] / vn2[j]) * (vn1[j] / vn2[j]));
                    if (temp2 <= tol3z) {

                        vn1[j] = cblas_scnrm2(m - i - 1, &A[(i + 1) + j * lda], 1);
                        vn2[j] = vn1[j];

                    } else {

                        vn1[j] = vn1[j] * sqrtf(temp);

                    }
                }
            }

        }

    }

    *K = kmax;

    if (*K < minmnfact) {

        jmaxc2nrm = *K + cblas_isamax(n - *K, &vn1[*K], 1);
        *maxc2nrmk = vn1[jmaxc2nrm];

        if (*K == 0) {
            *relmaxc2nrmk = 1.0f;
        } else {
            *relmaxc2nrmk = *maxc2nrmk / maxc2nrm;
        }

    } else {
        *maxc2nrmk = 0.0f;
        *relmaxc2nrmk = 0.0f;
    }

    for (j = *K; j < minmnfact; j++) {
        tau[j] = CMPLXF(0.0f, 0.0f);
    }
}
