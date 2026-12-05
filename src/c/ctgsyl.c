/**
 * @file ctgsyl.c
 * @brief CTGSYL solves the generalized Sylvester equation.
 */

#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"

/**
 * CTGSYL solves the generalized Sylvester equation:
 * @rst
 * .. code-block:: text
 *
 *     A * R - L * B = scale * C            (1)
 *     D * R - L * E = scale * F
 * @endrst
 * where R and L are unknown m-by-n matrices, (A, D), (B, E) and
 * (C, F) are given matrix pairs of size m-by-m, n-by-n and m-by-n,
 * respectively, with complex entries. A, B, D and E are upper
 * triangular (i.e., (A,D) and (B,E) in generalized Schur form).
 *
 * The solution (R, L) overwrites (C, F). `0<=scale<=1`
 * is an output scaling factor chosen to avoid overflow.
 *
 * In matrix notation (1) is equivalent to solve Zx = scale*b, where Z
 * is defined as
 * @rst
 * .. code-block:: text
 *
 *     Z = [ kron(In, A)  -kron(B**H, Im) ]        (2)
 *         [ kron(In, D)  -kron(E**H, Im) ],
 * @endrst
 * Here Ix is the identity matrix of size x and X**H is the conjugate
 * transpose of X. Kron(X, Y) is the Kronecker product between the
 * matrices X and Y.
 *
 * If `trans='C'`, y in the conjugate transposed system `Z**H *y = scale*b`
 * is solved for, which is equivalent to solve for R and L in
 * @rst
 * .. code-block:: text
 *
 *     A**H * R + D**H * L = scale * C           (3)
 *     R * B**H + L * E**H = scale * -F
 * @endrst
 * This case (`trans='C'`) is used to compute an one-norm-based estimate
 * of Dif[(A,D), (B,E)], the separation between the matrix pairs (A,D)
 * and (B,E), using CLACON.
 *
 * If `ijob>=1`, CTGSYL computes a Frobenius norm-based estimate of
 * Dif[(A,D),(B,E)]. That is, the reciprocal of a lower bound on the
 * reciprocal of the smallest singular value of Z.
 *
 * This is a level-3 BLAS algorithm.
 *
 * @param[in]     trans
 *                        - `'N'`: solve the generalized Sylvester equation (1).
 *                        - `'C'`: solve the "conjugate transposed" system (3).
 * @param[in]     ijob    Specifies what kind of functionality to be performed.
 *                        - `0`: solve (1) only.
 *                        - `1`: The functionality of 0 and 3.
 *                        - `2`: The functionality of 0 and 4.
 *                        - `3`: Only an estimate of Dif[(A,D), (B,E)] is computed.
 *                          (look ahead strategy is used).
 *                        - `4`: Only an estimate of Dif[(A,D), (B,E)] is computed.
 *                          (CGECON on sub-systems is used).
 *                        .
 *                        Not referenced if `trans='C'`.
 * @param[in]     m       The order of the matrices A and D, and the row dimension of
 *                        the matrices C, F, R and L.
 * @param[in]     n       The order of the matrices B and E, and the column dimension
 *                        of the matrices C, F, R and L.
 * @param[in]     A       Array of dimension (`lda`, `m`).
 *                        The upper triangular matrix A.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in]     B       Array of dimension (`ldb`, `n`).
 *                        The upper triangular matrix B.
 * @param[in]     ldb     The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[in,out] C       Array of dimension (`ldc`, `n`).
 *                        On entry, `C` contains the right-hand-side of the first matrix
 *                        equation in (1) or (3).
 *                        On exit, if `ijob=0`, `1` or `2`, `C` has been overwritten by
 *                        the solution R. If `ijob=3` or `4` and `trans='N'`, `C` holds R,
 *                        the solution achieved during the computation of the
 *                        Dif-estimate.
 * @param[in]     ldc     The leading dimension of the array `C`. `ldc>=max(1,m)`.
 * @param[in]     D       Array of dimension (`ldd`, `m`).
 *                        The upper triangular matrix D.
 * @param[in]     ldd     The leading dimension of the array `D`. `ldd>=max(1,m)`.
 * @param[in]     E       Array of dimension (`lde`, `n`).
 *                        The upper triangular matrix E.
 * @param[in]     lde     The leading dimension of the array `E`. `lde>=max(1,n)`.
 * @param[in,out] F       Array of dimension (`ldf`, `n`).
 *                        On entry, `F` contains the right-hand-side of the second matrix
 *                        equation in (1) or (3).
 *                        On exit, if `ijob=0`, `1` or `2`, `F` has been overwritten by
 *                        the solution L. If `ijob=3` or `4` and `trans='N'`, `F` holds L,
 *                        the solution achieved during the computation of the
 *                        Dif-estimate.
 * @param[in]     ldf     The leading dimension of the array `F`. `ldf>=max(1,m)`.
 * @param[out]    scale   On exit `scale` is the scaling factor in (1) or (3).
 *                        If `0<scale<1`, `C` and `F` hold the solutions R and L, resp.,
 *                        to a slightly perturbed system but the input matrices A, B,
 *                        D and E have not been changed. If `scale=0`, R and L will
 *                        hold the solutions to the homogeneous system with C = F = 0.
 * @param[out]    dif     On exit `dif` is the reciprocal of a lower bound of the
 *                        reciprocal of the Dif-function, i.e. `dif` is an upper bound of
 *                        Dif[(A,D), (B,E)] = sigma-min(Z), where Z as in (2).
 *                        If `ijob=0` or `trans='C'`, `dif` is not referenced.
 * @param[out]    work    Array of dimension (`max(1,lwork)`).
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The dimension of the array `work`. `lwork>=1`.
 *                        If `ijob=1` or `2` and `trans='N'`, `lwork>=max(1,2*m*n)`.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` array, returns
 *                        this value as the first entry of the `work` array, and no error
 *                        message related to `lwork` is issued by XERBLA.
 * @param[out]    iwork   Array of dimension (`m+n+2`).
 * @param[out]    info
 *                        - `info=0`: successful exit
 *                        - `info<0`: If `info=-i`, the i-th argument had an illegal value.
 *                        - `info>0`: (A, D) and (B, E) have common or very close
 *                          eigenvalues.
 *
 * @par References:
 * @rst
 * [1] B. Kagstrom and P. Poromaa, LAPACK-Style Algorithms and Software
 * for Solving the Generalized Sylvester Equation and Estimating the
 * Separation between Regular Matrix Pairs, Report UMINF - 93.23,
 * Department of Computing Science, Umea University, S-901 87 Umea,
 * Sweden, December 1993, Revised April 1994, Also as LAPACK Working
 * Note 75. To appear in ACM Trans. on Math. Software, Vol 22,
 * No 1, 1996.
 * https://doi.org/10.1145/225545.225552
 *
 * [2] B. Kagstrom, A Perturbation Analysis of the Generalized Sylvester
 * Equation (AR - LB, DR - LE ) = (C, F), SIAM J. Matrix Anal.
 * Appl., 15(4):1045-1060, 1994.
 * https://doi.org/10.1137/S0895479893246212
 *
 * [3] B. Kagstrom and L. Westin, Generalized Schur Methods with
 * Condition Estimators for Solving the Generalized Sylvester
 * Equation, IEEE Transactions on Automatic Control, Vol. 34, No. 7,
 * July 1989, pp 745-751.
 * https://doi.org/10.1109/9.29404
 * @endrst
 */
void ctgsyl(
    const char* trans,
    const INT ijob,
    const INT m,
    const INT n,
    const c64* A,
    const INT lda,
    const c64* B,
    const INT ldb,
    c64* C,
    const INT ldc,
    const c64* D,
    const INT ldd,
    const c64* E,
    const INT lde,
    c64* F,
    const INT ldf,
    f32* scale,
    f32* dif,
    c64* work,
    const INT lwork,
    INT* iwork,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const c64 CZERO = CMPLXF(0.0f, 0.0f);

    INT lquery, notran;
    INT i, ie, ifunc, iround, is, isolve, j, je, js, k;
    INT linfo, lwmin, mb, nb, p, pq, q;
    f32 dscale, dsum, scale2 = 0.0f, scaloc;

    *info = 0;
    notran = (trans[0] == 'N' || trans[0] == 'n');
    lquery = (lwork == -1);

    if (!notran && !(trans[0] == 'C' || trans[0] == 'c')) {
        *info = -1;
    } else if (notran) {
        if ((ijob < 0) || (ijob > 4)) {
            *info = -2;
        }
    }
    if (*info == 0) {
        if (m <= 0) {
            *info = -3;
        } else if (n <= 0) {
            *info = -4;
        } else if (lda < (1 > m ? 1 : m)) {
            *info = -6;
        } else if (ldb < (1 > n ? 1 : n)) {
            *info = -8;
        } else if (ldc < (1 > m ? 1 : m)) {
            *info = -10;
        } else if (ldd < (1 > m ? 1 : m)) {
            *info = -12;
        } else if (lde < (1 > n ? 1 : n)) {
            *info = -14;
        } else if (ldf < (1 > m ? 1 : m)) {
            *info = -16;
        }
    }

    if (*info == 0) {
        if (notran) {
            if (ijob == 1 || ijob == 2) {
                lwmin = (1 > 2 * m * n) ? 1 : 2 * m * n;
            } else {
                lwmin = 1;
            }
        } else {
            lwmin = 1;
        }
        work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);

        if (lwork < lwmin && !lquery) {
            *info = -20;
        }
    }

    if (*info != 0) {
        xerbla("CTGSYL", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (m == 0 || n == 0) {
        *scale = 1;
        if (notran) {
            if (ijob != 0) {
                *dif = 0;
            }
        }
        return;
    }

    mb = lapack_get_nbmin("TGSYL");
    nb = lapack_get_nbcol("TGSYL");

    isolve = 1;
    ifunc = 0;
    if (notran) {
        if (ijob >= 3) {
            ifunc = ijob - 2;
            claset("F", m, n, CZERO, CZERO, C, ldc);
            claset("F", m, n, CZERO, CZERO, F, ldf);
        } else if (ijob >= 1 && notran) {
            isolve = 2;
        }
    }

    if ((mb <= 1 && nb <= 1) || (mb >= m && nb >= n)) {

        for (iround = 1; iround <= isolve; iround++) {

            *scale = ONE;
            dscale = ZERO;
            dsum = ONE;
            pq = m * n;
            ctgsy2(trans, ifunc, m, n, A, lda, B, ldb, C, ldc, D,
                   ldd, E, lde, F, ldf, scale, &dsum, &dscale,
                   info);
            if (dscale != ZERO) {
                if (ijob == 1 || ijob == 3) {
                    *dif = sqrtf((f32)(2 * m * n)) / (dscale * sqrtf(dsum));
                } else {
                    *dif = sqrtf((f32)pq) / (dscale * sqrtf(dsum));
                }
            }

            if (isolve == 2 && iround == 1) {
                if (notran) {
                    ifunc = ijob;
                }
                scale2 = *scale;
                clacpy("F", m, n, C, ldc, work, m);
                clacpy("F", m, n, F, ldf, &work[m * n], m);
                claset("F", m, n, CZERO, CZERO, C, ldc);
                claset("F", m, n, CZERO, CZERO, F, ldf);
            } else if (isolve == 2 && iround == 2) {
                clacpy("F", m, n, work, m, C, ldc);
                clacpy("F", m, n, &work[m * n], m, F, ldf);
                *scale = scale2;
            }
        }

        return;
    }

    p = 0;
    i = 0;
    while (i < m) {
        iwork[p] = i;
        p = p + 1;
        i = i + mb;
        if (i >= m - 1) {
            break;
        }
    }

    iwork[p] = m;
    if (iwork[p - 1] == iwork[p]) {
        p = p - 1;
    }

    q = p + 1;
    j = 0;
    while (j < n) {
        iwork[q] = j;
        q = q + 1;
        j = j + nb;
        if (j >= n - 1) {
            break;
        }
    }

    iwork[q] = n;
    if (iwork[q - 1] == iwork[q]) {
        q = q - 1;
    }

    if (notran) {

        for (iround = 1; iround <= isolve; iround++) {

            pq = 0;
            *scale = ONE;
            dscale = ZERO;
            dsum = ONE;
            for (j = p + 1; j < q; j++) {
                js = iwork[j];
                je = iwork[j + 1] - 1;
                nb = je - js + 1;
                for (i = p - 1; i >= 0; i--) {
                    is = iwork[i];
                    ie = iwork[i + 1] - 1;
                    mb = ie - is + 1;
                    ctgsy2(trans, ifunc, mb, nb,
                           &A[is + is * lda], lda,
                           &B[js + js * ldb], ldb,
                           &C[is + js * ldc], ldc,
                           &D[is + is * ldd], ldd,
                           &E[js + js * lde], lde,
                           &F[is + js * ldf], ldf,
                           &scaloc, &dsum, &dscale,
                           &linfo);
                    if (linfo > 0) {
                        *info = linfo;
                    }
                    pq = pq + mb * nb;
                    if (scaloc != ONE) {
                        c64 scaloc_cmplx = CMPLXF(scaloc, ZERO);
                        for (k = 0; k < js; k++) {
                            cblas_cscal(m, &scaloc_cmplx,
                                        &C[k * ldc], 1);
                            cblas_cscal(m, &scaloc_cmplx,
                                        &F[k * ldf], 1);
                        }
                        for (k = js; k <= je; k++) {
                            cblas_cscal(is, &scaloc_cmplx,
                                        &C[k * ldc], 1);
                            cblas_cscal(is, &scaloc_cmplx,
                                        &F[k * ldf], 1);
                        }
                        for (k = js; k <= je; k++) {
                            cblas_cscal(m - ie - 1, &scaloc_cmplx,
                                        &C[(ie + 1) + k * ldc], 1);
                            cblas_cscal(m - ie - 1, &scaloc_cmplx,
                                        &F[(ie + 1) + k * ldf], 1);
                        }
                        for (k = je + 1; k < n; k++) {
                            cblas_cscal(m, &scaloc_cmplx,
                                        &C[k * ldc], 1);
                            cblas_cscal(m, &scaloc_cmplx,
                                        &F[k * ldf], 1);
                        }
                        *scale = (*scale) * scaloc;
                    }

                    if (i > 0) {
                        const c64 NEG_ONE = CMPLXF(-ONE, ZERO);
                        const c64 CONE = CMPLXF(ONE, ZERO);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    is, nb, mb, &NEG_ONE,
                                    &A[is * lda], lda,
                                    &C[is + js * ldc], ldc,
                                    &CONE, &C[js * ldc], ldc);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    is, nb, mb, &NEG_ONE,
                                    &D[is * ldd], ldd,
                                    &C[is + js * ldc], ldc,
                                    &CONE, &F[js * ldf], ldf);
                    }
                    if (j < q - 1) {
                        const c64 CONE = CMPLXF(ONE, ZERO);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    mb, n - je - 1, nb, &CONE,
                                    &F[is + js * ldf], ldf,
                                    &B[js + (je + 1) * ldb], ldb,
                                    &CONE, &C[is + (je + 1) * ldc], ldc);
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    mb, n - je - 1, nb, &CONE,
                                    &F[is + js * ldf], ldf,
                                    &E[js + (je + 1) * lde], lde,
                                    &CONE, &F[is + (je + 1) * ldf], ldf);
                    }
                }
            }
            if (dscale != ZERO) {
                if (ijob == 1 || ijob == 3) {
                    *dif = sqrtf((f32)(2 * m * n)) / (dscale * sqrtf(dsum));
                } else {
                    *dif = sqrtf((f32)pq) / (dscale * sqrtf(dsum));
                }
            }
            if (isolve == 2 && iround == 1) {
                if (notran) {
                    ifunc = ijob;
                }
                scale2 = *scale;
                clacpy("F", m, n, C, ldc, work, m);
                clacpy("F", m, n, F, ldf, &work[m * n], m);
                claset("F", m, n, CZERO, CZERO, C, ldc);
                claset("F", m, n, CZERO, CZERO, F, ldf);
            } else if (isolve == 2 && iround == 2) {
                clacpy("F", m, n, work, m, C, ldc);
                clacpy("F", m, n, &work[m * n], m, F, ldf);
                *scale = scale2;
            }
        }

    } else {

        *scale = ONE;
        for (i = 0; i < p; i++) {
            is = iwork[i];
            ie = iwork[i + 1] - 1;
            mb = ie - is + 1;
            for (j = q - 1; j >= p + 1; j--) {
                js = iwork[j];
                je = iwork[j + 1] - 1;
                nb = je - js + 1;
                ctgsy2(trans, ifunc, mb, nb,
                       &A[is + is * lda], lda,
                       &B[js + js * ldb], ldb,
                       &C[is + js * ldc], ldc,
                       &D[is + is * ldd], ldd,
                       &E[js + js * lde], lde,
                       &F[is + js * ldf], ldf,
                       &scaloc, &dsum, &dscale,
                       &linfo);
                if (linfo > 0) {
                    *info = linfo;
                }
                if (scaloc != ONE) {
                    c64 scaloc_cmplx = CMPLXF(scaloc, ZERO);
                    for (k = 0; k < js; k++) {
                        cblas_cscal(m, &scaloc_cmplx,
                                    &C[k * ldc], 1);
                        cblas_cscal(m, &scaloc_cmplx,
                                    &F[k * ldf], 1);
                    }
                    for (k = js; k <= je; k++) {
                        cblas_cscal(is, &scaloc_cmplx,
                                    &C[k * ldc], 1);
                        cblas_cscal(is, &scaloc_cmplx,
                                    &F[k * ldf], 1);
                    }
                    for (k = js; k <= je; k++) {
                        cblas_cscal(m - ie - 1, &scaloc_cmplx,
                                    &C[(ie + 1) + k * ldc], 1);
                        cblas_cscal(m - ie - 1, &scaloc_cmplx,
                                    &F[(ie + 1) + k * ldf], 1);
                    }
                    for (k = je + 1; k < n; k++) {
                        cblas_cscal(m, &scaloc_cmplx,
                                    &C[k * ldc], 1);
                        cblas_cscal(m, &scaloc_cmplx,
                                    &F[k * ldf], 1);
                    }
                    *scale = (*scale) * scaloc;
                }

                if (j > p + 1) {
                    const c64 CONE = CMPLXF(ONE, ZERO);
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                mb, js, nb, &CONE,
                                &C[is + js * ldc], ldc,
                                &B[js * ldb], ldb,
                                &CONE, &F[is], ldf);
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                                mb, js, nb, &CONE,
                                &F[is + js * ldf], ldf,
                                &E[js * lde], lde,
                                &CONE, &F[is], ldf);
                }
                if (i < p - 1) {
                    const c64 NEG_ONE = CMPLXF(-ONE, ZERO);
                    const c64 CONE = CMPLXF(ONE, ZERO);
                    cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                m - ie - 1, nb, mb, &NEG_ONE,
                                &A[is + (ie + 1) * lda], lda,
                                &C[is + js * ldc], ldc,
                                &CONE, &C[(ie + 1) + js * ldc], ldc);
                    cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                m - ie - 1, nb, mb, &NEG_ONE,
                                &D[is + (ie + 1) * ldd], ldd,
                                &F[is + js * ldf], ldf,
                                &CONE, &C[(ie + 1) + js * ldc], ldc);
                }
            }
        }

    }

    work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
}
