/**
 * @file claqp3rk.c
 * @brief CLAQP3RK computes a step of truncated QR factorization with column pivoting of a complex matrix block using Level 3 BLAS.
 */

#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CLAQP3RK computes a step of truncated QR factorization with column
 * pivoting of a complex `m`-by-`n` matrix A block `A[ioffset:m-1, 0:n-1]`
 * by using Level 3 BLAS as
 * @rst
 * .. code-block:: text
 *
 *     A * P(KB) = Q(KB) * R(KB).
 * @endrst
 * The routine tries to factorize `nb` columns from A starting from
 * the row `ioffset` and updates the residual matrix with BLAS 3
 * xGEMM. The number of actually factorized columns is returned
 * is smaller than `nb`.
 *
 * Block `A[0:ioffset-1, 0:n-1]` is accordingly pivoted, but not factorized.
 *
 * The routine also overwrites the right-hand-sides B matrix stored
 * in `A[ioffset:m-1, n:n+nrhs-1]` with `Q(KB)**H * B`.
 *
 * Cases when the number of factorized columns `KB<nb`:
 *
 * (1) In some cases, due to catastrophic cancellations, it cannot
 * factorize all `nb` columns and need to update the residual matrix.
 * Hence, the actual number of factorized columns in the block returned
 * in `KB` is smaller than `nb`. The logical `done` is returned as FALSE.
 * The factorization of the whole original matrix A_orig must proceed
 * with the next block.
 *
 * (2) Whenever the stopping criterion `abstol` or `reltol` is satisfied,
 * the factorization of the whole original matrix A_orig is stopped,
 * the logical `done` is returned as TRUE. The number of factorized
 * columns which is smaller than `nb` is returned in `KB`.
 *
 * (3) In case both stopping criteria `abstol` or `reltol` are not used,
 * and when the residual matrix is a zero matrix in some factorization
 * step KB, the factorization of the whole original matrix A_orig is
 * stopped, the logical `done` is returned as TRUE. The number of
 * factorized columns which is smaller than `nb` is returned in `KB`.
 *
 * (4) Whenever NaN is detected in the matrix A or in the array `tau`,
 * the factorization of the whole original matrix A_orig is stopped,
 * the logical `done` is returned as TRUE. The number of factorized
 * columns which is smaller than `nb` is returned in `KB`. The `info`
 * parameter is set to the column index of the first NaN occurrence.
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
 * @param[in,out] nb           Factorization block size, i.e. the number of columns
 *                             to factorize in the matrix A. `0<=nb`.
 *                             If `nb=0`, then the routine exits immediately.
 *                             This means that the factorization is not performed,
 *                             the matrices A and B and the arrays `tau`, `jpiv`
 *                             are not modified.
 * @param[in]     abstol       Cannot be NaN.
 *                             The absolute tolerance (stopping threshold) for
 *                             maximum column 2-norm of the residual matrix.
 *                             The algorithm converges (stops the factorization) when
 *                             the maximum column 2-norm of the residual matrix
 *                             is less than or equal to `abstol`.
 *                             - If `abstol<0.0`, then this stopping criterion is not
 *                               used, the routine factorizes columns depending
 *                               on `nb` and `reltol`.
 *                               This includes the case `abstol=-Inf`.
 *                             - If `0.0<=abstol` then the input value
 *                               of `abstol` is used.
 * @param[in]     reltol       Cannot be NaN.
 *                             The tolerance (stopping threshold) for the ratio of the
 *                             maximum column 2-norm of the residual matrix to the maximum
 *                             column 2-norm of the original matrix A_orig. The algorithm
 *                             converges (stops the factorization), when this ratio is
 *                             less than or equal to `reltol`.
 *                             - If `reltol<0.0`, then this stopping criterion is not
 *                               used, the routine factorizes columns depending
 *                               on `nb` and `abstol`.
 *                               This includes the case `reltol=-Inf`.
 *                             - If `0.0<=reltol` then the input value of `reltol`
 *                               is used.
 * @param[in]     kp1          The index of the column with the maximum 2-norm in
 *                             the whole original matrix A_orig determined in the
 *                             main routine CGEQP3RK. `0<=kp1<=N_orig-1`.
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
 *                             1. The elements in block `A[ioffset:m-1, 0:KB-1]` below
 *                                the diagonal together with the array `tau` represent
 *                                the unitary matrix Q(KB) as a product of elementary
 *                                reflectors.
 *                             2. The upper triangular block of the matrix A stored
 *                                in `A[ioffset:m-1, 0:KB-1]` is the triangular factor obtained.
 *                             3. The block of the matrix A stored in `A[0:ioffset-1, 0:n-1]`
 *                                has been accordingly pivoted, but not factorized.
 *                             4. The rest of the array A, block `A[ioffset:m-1, KB:n+nrhs-1]`.
 *                                The left part `A[ioffset:m-1, KB:n-1]` of this block
 *                                contains the residual of the matrix A, and,
 *                                if `nrhs>0`, the right part of the block
 *                                `A[ioffset:m-1, n:n+nrhs-1]` contains the block of
 *                                the right-hand-side matrix B. Both these blocks have been
 *                                updated by multiplication from the left by `Q(KB)**H`.
 * @param[in]     lda          The leading dimension of the array A. `lda>=max(1,m)`.
 * @param[out]    done
 *                             - TRUE (`1`):
 *                               - if the factorization completed before processing
 *                                 all `min(m-ioffset,nb,n)` columns due to `abstol`
 *                                 or `reltol` criterion,
 *                               - if the factorization completed before processing
 *                                 all `min(m-ioffset,nb,n)` columns due to the
 *                                 residual matrix being a ZERO matrix.
 *                               - when NaN was detected in the matrix A
 *                                 or in the array `tau`.
 *                             - FALSE (`0`): otherwise.
 * @param[out]    KB           Factorization rank of the matrix A, i.e. the rank of
 *                             the factor R, which is the same as the number of non-zero
 *                             rows of the factor R. `0<=KB<=min(m-ioffset,nb,n)`.
 *                             KB also represents the number of non-zero Householder
 *                             vectors.
 * @param[out]    maxc2nrmk    The maximum column 2-norm of the residual matrix,
 *                             when the factorization stopped at rank KB. `maxc2nrmk>=0`.
 * @param[out]    relmaxc2nrmk The ratio `maxc2nrmk/maxc2nrm` of the maximum column
 *                             2-norm of the residual matrix (when the factorization
 *                             stopped at rank KB) to the maximum column 2-norm of the
 *                             original matrix A_orig. `relmaxc2nrmk>=0`.
 * @param[in,out] jpiv         Array of dimension `n`.
 *                             Column pivot indices, for `0<=j<=n-1`, column j
 *                             of the matrix A was interchanged with column `jpiv[j]`.
 * @param[out]    tau          Array of dimension `min(m-ioffset,n)`.
 *                             The scalar factors of the elementary reflectors.
 * @param[in,out] vn1          Array of dimension `n`.
 *                             The vector with the partial column norms.
 * @param[in,out] vn2          Array of dimension `n`.
 *                             The vector with the exact column norms.
 * @param[out]    auxv         Array of dimension `nb`.
 *                             Auxiliary vector.
 * @param[out]    F            Array of dimension `(ldf,nb)`.
 *                             Matrix `F**H = L*(Y**H)*A`.
 * @param[in]     ldf          The leading dimension of the array F. `ldf>=max(1,n+nrhs)`.
 * @param[out]    iwork        Array of dimension `n-1`.
 *                             Is a work array. ( `iwork` is used to store indices
 *                             of "bad" columns for norm downdating in the residual
 *                             matrix ).
 * @param[out]    info
 *                             - `info=0`: successful exit.
 *                             - If `info=j_1`, where `1<=j_1<=n`, then NaN was
 *                               detected and the routine stops the computation.
 *                               The j_1-th column of the matrix A or the j_1-th
 *                               element of array `tau` contains the first occurrence
 *                               of NaN in the factorization step KB+1 ( when KB columns
 *                               have been factorized ).
 *                               On exit: `KB` is set to the number of
 *                               factorized columns without exception;
 *                               `maxc2nrmk` is set to NaN;
 *                               `relmaxc2nrmk` is set to NaN;
 *                               `tau[KB:min(m,n)-1]` is not set and contains undefined
 *                               elements. If `j_1=KB+1`, `tau[KB]` may contain NaN.
 *                             - If `info=j_2`, where `n+1<=j_2<=2*n`, then no NaN
 *                               was detected, but +Inf (or -Inf) was detected and
 *                               the routine continues the computation until completion.
 *                               The (j_2-n)-th column of the matrix A contains the first
 *                               occurrence of +Inf (or -Inf) in the factorization
 *                               step KB+1 ( when KB columns have been factorized ).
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
void claqp3rk(
    const INT m,
    const INT n,
    const INT nrhs,
    const INT ioffset,
    INT* nb,
    const f32 abstol,
    const f32 reltol,
    const INT kp1,
    const f32 maxc2nrm,
    c64* restrict A,
    const INT lda,
    INT* done,
    INT* KB,
    f32* maxc2nrmk,
    f32* relmaxc2nrmk,
    INT* restrict jpiv,
    c64* restrict tau,
    f32* restrict vn1,
    f32* restrict vn2,
    c64* restrict auxv,
    c64* restrict F,
    const INT ldf,
    INT* restrict iwork,
    INT* info)
{
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    const c64 NEG_CONE = CMPLXF(-1.0f, 0.0f);

    INT itemp, j, k, minmnfact, minmnupdt, lsticc, kp, i, iF;
    f32 hugeval, taunan, temp, temp2, tol3z;
    c64 aik;
    c64 neg_tau;
    INT nb_val;

    *info = 0;

    minmnfact = (m - ioffset < n) ? (m - ioffset) : n;
    minmnupdt = (m - ioffset < n + nrhs) ? (m - ioffset) : (n + nrhs);
    nb_val = (*nb < minmnfact) ? *nb : minmnfact;
    *nb = nb_val;
    tol3z = sqrtf(slamch("E"));
    hugeval = slamch("O");

    k = 0;
    lsticc = -1;
    *done = 0;

    while (k < nb_val && lsticc == -1) {
        i = ioffset + k;

        if (i == 0) {

            kp = kp1;

        } else {

            kp = k + cblas_isamax(n - k, &vn1[k], 1);

            *maxc2nrmk = vn1[kp];

            if (sisnan(*maxc2nrmk)) {

                *done = 1;

                *KB = k;
                iF = i;
                *info = *KB + kp + 1;

                *relmaxc2nrmk = *maxc2nrmk;

                if (nrhs > 0 && *KB < (m - ioffset)) {
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                m - iF, nrhs, *KB, &NEG_CONE, &A[iF + 0 * lda], lda,
                                &F[n + 0 * ldf], ldf, &CONE, &A[iF + n * lda], lda);
                }

                return;
            }

            if (*maxc2nrmk == 0.0f) {

                *done = 1;

                *KB = k;
                iF = i;
                *relmaxc2nrmk = 0.0f;

                if (nrhs > 0 && *KB < (m - ioffset)) {
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                m - iF, nrhs, *KB, &NEG_CONE, &A[iF + 0 * lda], lda,
                                &F[n + 0 * ldf], ldf, &CONE, &A[iF + n * lda], lda);
                }

                for (j = k; j < minmnfact; j++) {
                    tau[j] = CZERO;
                }

                return;

            }

            if (*info == 0 && *maxc2nrmk > hugeval) {
                *info = n + k + kp + 1;
            }

            *relmaxc2nrmk = *maxc2nrmk / maxc2nrm;

            if (*maxc2nrmk <= abstol || *relmaxc2nrmk <= reltol) {

                *done = 1;

                *KB = k;
                iF = i;

                if (*KB < minmnupdt) {
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                m - iF, n + nrhs - *KB, *KB, &NEG_CONE, &A[iF + 0 * lda], lda,
                                &F[*KB + 0 * ldf], ldf, &CONE, &A[iF + (*KB) * lda], lda);
                }

                for (j = k; j < minmnfact; j++) {
                    tau[j] = CZERO;
                }

                return;

            }

        }

        if (kp != k) {
            cblas_cswap(m, &A[0 + kp * lda], 1, &A[0 + k * lda], 1);
            cblas_cswap(k, &F[kp + 0 * ldf], ldf, &F[k + 0 * ldf], ldf);
            vn1[kp] = vn1[k];
            vn2[kp] = vn2[k];
            itemp = jpiv[kp];
            jpiv[kp] = jpiv[k];
            jpiv[k] = itemp;
        }

        if (k > 0) {
            for (j = 0; j < k; j++) {
                F[k + j * ldf] = conjf(F[k + j * ldf]);
            }
            cblas_cgemv(CblasColMajor, CblasNoTrans, m - i, k, &NEG_CONE,
                        &A[i + 0 * lda], lda, &F[k + 0 * ldf], ldf,
                        &CONE, &A[i + k * lda], 1);
            for (j = 0; j < k; j++) {
                F[k + j * ldf] = conjf(F[k + j * ldf]);
            }
        }

        if (i < m - 1) {
            clarfg(m - i, &A[i + k * lda], &A[i + 1 + k * lda], 1, &tau[k]);
        } else {
            tau[k] = CZERO;
        }

        if (sisnan(crealf(tau[k]))) {
            taunan = crealf(tau[k]);
        } else if (sisnan(cimagf(tau[k]))) {
            taunan = cimagf(tau[k]);
        } else {
            taunan = 0.0f;
        }

        if (sisnan(taunan)) {

            *done = 1;

            *KB = k;
            iF = i;
            *info = k + 1;

            *maxc2nrmk = taunan;
            *relmaxc2nrmk = taunan;

            if (nrhs > 0 && *KB < (m - ioffset)) {
                cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                            m - iF, nrhs, *KB, &NEG_CONE, &A[iF + 0 * lda], lda,
                            &F[n + 0 * ldf], ldf, &CONE, &A[iF + n * lda], lda);
            }

            return;
        }

        aik = A[i + k * lda];
        A[i + k * lda] = CONE;

        if (k < n + nrhs - 1) {
            cblas_cgemv(CblasColMajor, CblasConjTrans, m - i, n + nrhs - k - 1,
                        &tau[k], &A[i + (k + 1) * lda], lda,
                        &A[i + k * lda], 1, &CZERO, &F[k + 1 + k * ldf], 1);
        }

        for (j = 0; j <= k; j++) {
            F[j + k * ldf] = CZERO;
        }

        if (k > 0) {
            neg_tau = -tau[k];
            cblas_cgemv(CblasColMajor, CblasConjTrans, m - i, k, &neg_tau,
                        &A[i + 0 * lda], lda, &A[i + k * lda], 1,
                        &CZERO, &auxv[0], 1);

            cblas_cgemv(CblasColMajor, CblasNoTrans, n + nrhs, k, &CONE,
                        &F[0 + 0 * ldf], ldf, &auxv[0], 1, &CONE, &F[0 + k * ldf], 1);
        }

        if (k < n + nrhs - 1) {
            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                        1, n + nrhs - k - 1, k + 1, &NEG_CONE,
                        &A[i + 0 * lda], lda,
                        &F[k + 1 + 0 * ldf], ldf,
                        &CONE, &A[i + (k + 1) * lda], lda);
        }

        A[i + k * lda] = aik;

        if (k < minmnfact - 1) {

            for (j = k + 1; j < n; j++) {
                if (vn1[j] != 0.0f) {

                    temp = cabsf(A[i + j * lda]) / vn1[j];
                    temp = (1.0f + temp) * (1.0f - temp);
                    temp = (0.0f > temp) ? 0.0f : temp;
                    temp2 = temp * ((vn1[j] / vn2[j]) * (vn1[j] / vn2[j]));
                    if (temp2 <= tol3z) {

                        iwork[j - 1] = lsticc;

                        lsticc = j;

                    } else {
                        vn1[j] = vn1[j] * sqrtf(temp);
                    }
                }
            }

        }

        k++;
    }

    *KB = k;
    iF = ioffset + *KB;

    if (*KB < minmnupdt) {
        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                    m - iF, n + nrhs - *KB, *KB, &NEG_CONE, &A[iF + 0 * lda], lda,
                    &F[*KB + 0 * ldf], ldf, &CONE, &A[iF + (*KB) * lda], lda);
    }

    while (lsticc >= 0) {

        itemp = iwork[lsticc - 1];

        vn1[lsticc] = cblas_scnrm2(m - iF, &A[iF + lsticc * lda], 1);
        vn2[lsticc] = vn1[lsticc];

        lsticc = itemp;

    }
}
