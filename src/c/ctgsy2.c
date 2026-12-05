/**
 * @file ctgsy2.c
 * @brief CTGSY2 solves the generalized Sylvester equation (unblocked algorithm).
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

#define LDZ 2

/**
 * CTGSY2 solves the generalized Sylvester equation
 * @rst
 * .. code-block:: text
 *
 *     A * R - L * B = scale * C               (1)
 *     D * R - L * E = scale * F
 * @endrst
 * using Level 1 and 2 BLAS, where R and L are unknown M-by-N matrices,
 * (A, D), (B, E) and (C, F) are given matrix pairs of size M-by-M,
 * N-by-N and M-by-N, respectively. A, B, D and E are upper triangular
 * (i.e., (A,D) and (B,E) in generalized Schur form).
 *
 * The solution (R, L) overwrites (C, F). `0<=scale<=1` is an output
 * scaling factor chosen to avoid overflow.
 *
 * In matrix notation solving equation (1) corresponds to solve
 * Zx = scale * b, where Z is defined as
 * @rst
 * .. code-block:: text
 *
 *     Z = [ kron(In, A)  -kron(B**H, Im) ]             (2)
 *         [ kron(In, D)  -kron(E**H, Im) ],
 * @endrst
 * Ik is the identity matrix of size k and X**H is the conjugate transpose of X.
 * kron(X, Y) is the Kronecker product between the matrices X and Y.
 *
 * If `trans='C'`, y in the conjugate transposed system `Z**H*y = scale*b`
 * is solved for, which is equivalent to solve for R and L in
 * @rst
 * .. code-block:: text
 *
 *     A**H * R  + D**H * L   = scale * C           (3)
 *     R  * B**H + L  * E**H  = scale * -F
 * @endrst
 * This case is used to compute an estimate of Dif[(A, D), (B, E)] =
 * sigma_min(Z) using reverse communication with CLACON.
 *
 * CTGSY2 also (`ijob>=1`) contributes to the computation in CTGSYL
 * of an upper bound on the separation between two matrix pairs. Then
 * the input (A, D), (B, E) are sub-pencils of two matrix pairs in
 * CTGSYL.
 *
 * @param[in]     trans
 *                        - `'N'`: solve the generalized Sylvester equation (1).
 *                        - `'C'`: solve the conjugate transposed system (3).
 * @param[in]     ijob    Specifies what kind of functionality to be performed.
 *                        - `0`: solve (1) only.
 *                        - `1`: A contribution from this subsystem to a Frobenius
 *                          norm-based estimate of the separation between two matrix
 *                          pairs is computed. (look ahead strategy is used).
 *                        - `2`: A contribution from this subsystem to a Frobenius
 *                          norm-based estimate of the separation between two matrix
 *                          pairs is computed. (SGECON on sub-systems is used.)
 *                        .
 *                        Not referenced if `trans='C'`.
 * @param[in]     m       On entry, `m` specifies the order of A and D, and the row
 *                        dimension of C, F, R and L.
 * @param[in]     n       On entry, `n` specifies the order of B and E, and the column
 *                        dimension of C, F, R and L.
 * @param[in]     A       Array of dimension (`lda`, `m`).
 *                        On entry, `A` contains an upper triangular matrix.
 * @param[in]     lda     The leading dimension of the matrix A. `lda>=max(1,m)`.
 * @param[in]     B       Array of dimension (`ldb`, `n`).
 *                        On entry, `B` contains an upper triangular matrix.
 * @param[in]     ldb     The leading dimension of the matrix B. `ldb>=max(1,n)`.
 * @param[in,out] C       Array of dimension (`ldc`, `n`).
 *                        On entry, `C` contains the right-hand-side of the first matrix
 *                        equation in (1).
 *                        On exit, if `ijob=0`, `C` has been overwritten by the solution
 *                        R.
 * @param[in]     ldc     The leading dimension of the matrix C. `ldc>=max(1,m)`.
 * @param[in]     D       Array of dimension (`ldd`, `m`).
 *                        On entry, `D` contains an upper triangular matrix.
 * @param[in]     ldd     The leading dimension of the matrix D. `ldd>=max(1,m)`.
 * @param[in]     E       Array of dimension (`lde`, `n`).
 *                        On entry, `E` contains an upper triangular matrix.
 * @param[in]     lde     The leading dimension of the matrix E. `lde>=max(1,n)`.
 * @param[in,out] F       Array of dimension (`ldf`, `n`).
 *                        On entry, `F` contains the right-hand-side of the second matrix
 *                        equation in (1).
 *                        On exit, if `ijob=0`, `F` has been overwritten by the solution
 *                        L.
 * @param[in]     ldf     The leading dimension of the matrix F. `ldf>=max(1,m)`.
 * @param[out]    scale   On exit, `0<=scale<=1`. If `0<scale<1`, the solutions
 *                        R and L (C and F on entry) will hold the solutions to a
 *                        slightly perturbed system but the input matrices A, B, D and
 *                        E have not been changed. If `scale=0`, R and L will hold the
 *                        solutions to the homogeneous system with C = F = 0.
 *                        Normally, `scale=1`.
 * @param[in,out] rdsum   On entry, the sum of squares of computed contributions to
 *                        the Dif-estimate under computation by CTGSYL, where the
 *                        scaling factor `rdscal` (see below) has been factored out.
 *                        On exit, the corresponding sum of squares updated with the
 *                        contributions from the current sub-system.
 *                        If `trans='C'` `rdsum` is not touched.
 *                        NOTE: `rdsum` only makes sense when CTGSY2 is called by
 *                        CTGSYL.
 * @param[in,out] rdscal  On entry, scaling factor used to prevent overflow in `rdsum`.
 *                        On exit, `rdscal` is updated w.r.t. the current contributions
 *                        in `rdsum`.
 *                        If `trans='C'`, `rdscal` is not touched.
 *                        NOTE: `rdscal` only makes sense when CTGSY2 is called by
 *                        CTGSYL.
 * @param[out]    info    On exit, if `info` is set to
 *                        - `info=0`: Successful exit
 *                        - `info<0`: If `info=-i`, input argument number i is illegal.
 *                        - `info>0`: The matrix pairs (A, D) and (B, E) have common or very
 *                          close eigenvalues.
 */
void ctgsy2(
    const char* trans,
    const INT ijob,
    const INT m,
    const INT n,
    const c64* restrict A,
    const INT lda,
    const c64* restrict B,
    const INT ldb,
    c64* restrict C,
    const INT ldc,
    const c64* restrict D,
    const INT ldd,
    const c64* restrict E,
    const INT lde,
    c64* restrict F,
    const INT ldf,
    f32* scale,
    f32* rdsum,
    f32* rdscal,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT notran;
    INT i, ierr, j, k;
    f32 scaloc;
    c64 alpha;

    INT ipiv[LDZ], jpiv[LDZ];
    c64 rhs[LDZ], z[LDZ * LDZ];

    *info = 0;
    ierr = 0;
    notran = (trans[0] == 'N' || trans[0] == 'n');

    if (!notran && !(trans[0] == 'C' || trans[0] == 'c')) {
        *info = -1;
    } else if (notran) {
        if ((ijob < 0) || (ijob > 2)) {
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
    if (*info != 0) {
        xerbla("CTGSY2", -(*info));
        return;
    }

    if (notran) {

        /* Solve (I, J) - system
           A(I, I) * R(I, J) - L(I, J) * B(J, J) = C(I, J)
           D(I, I) * R(I, J) - L(I, J) * E(J, J) = F(I, J)
           for I = M, M - 1, ..., 1; J = 1, 2, ..., N */

        *scale = ONE;
        scaloc = ONE;
        for (j = 0; j < n; j++) {
            for (i = m - 1; i >= 0; i--) {

                /* Build 2 by 2 system */
                z[0 + 0 * LDZ] = A[i + i * lda];
                z[1 + 0 * LDZ] = D[i + i * ldd];
                z[0 + 1 * LDZ] = -B[j + j * ldb];
                z[1 + 1 * LDZ] = -E[j + j * lde];

                /* Set up right hand side(s) */
                rhs[0] = C[i + j * ldc];
                rhs[1] = F[i + j * ldf];

                /* Solve Z * x = RHS */
                cgetc2(LDZ, z, LDZ, ipiv, jpiv, &ierr);
                if (ierr > 0) {
                    *info = ierr;
                }
                if (ijob == 0) {
                    cgesc2(LDZ, z, LDZ, rhs, ipiv, jpiv, &scaloc);
                    if (scaloc != ONE) {
                        c64 scaloc_cmplx = CMPLXF(scaloc, ZERO);
                        for (k = 0; k < n; k++) {
                            cblas_cscal(m, &scaloc_cmplx, &C[0 + k * ldc], 1);
                            cblas_cscal(m, &scaloc_cmplx, &F[0 + k * ldf], 1);
                        }
                        *scale = (*scale) * scaloc;
                    }
                } else {
                    clatdf(ijob, LDZ, z, LDZ, rhs, rdsum, rdscal,
                           ipiv, jpiv);
                }

                /* Unpack solution vector(s) */
                C[i + j * ldc] = rhs[0];
                F[i + j * ldf] = rhs[1];

                /* Substitute R(I, J) and L(I, J) into remaining equation. */
                if (i > 0) {
                    alpha = -rhs[0];
                    cblas_caxpy(i, &alpha, &A[0 + i * lda], 1, &C[0 + j * ldc], 1);
                    cblas_caxpy(i, &alpha, &D[0 + i * ldd], 1, &F[0 + j * ldf], 1);
                }
                if (j < n - 1) {
                    cblas_caxpy(n - j - 1, &rhs[1], &B[j + (j + 1) * ldb], ldb,
                                &C[i + (j + 1) * ldc], ldc);
                    cblas_caxpy(n - j - 1, &rhs[1], &E[j + (j + 1) * lde], lde,
                                &F[i + (j + 1) * ldf], ldf);
                }

            }
        }
    } else {

        /* Solve transposed (I, J) - system:
           A(I, I)**H * R(I, J) + D(I, I)**H * L(J, J) = C(I, J)
           R(I, I) * B(J, J) + L(I, J) * E(J, J)   = -F(I, J)
           for I = 1, 2, ..., M, J = N, N - 1, ..., 1 */

        *scale = ONE;
        scaloc = ONE;
        for (i = 0; i < m; i++) {
            for (j = n - 1; j >= 0; j--) {

                /* Build 2 by 2 system Z**H */
                z[0 + 0 * LDZ] = conjf(A[i + i * lda]);
                z[1 + 0 * LDZ] = -conjf(B[j + j * ldb]);
                z[0 + 1 * LDZ] = conjf(D[i + i * ldd]);
                z[1 + 1 * LDZ] = -conjf(E[j + j * lde]);

                /* Set up right hand side(s) */
                rhs[0] = C[i + j * ldc];
                rhs[1] = F[i + j * ldf];

                /* Solve Z**H * x = RHS */
                cgetc2(LDZ, z, LDZ, ipiv, jpiv, &ierr);
                if (ierr > 0) {
                    *info = ierr;
                }
                cgesc2(LDZ, z, LDZ, rhs, ipiv, jpiv, &scaloc);
                if (scaloc != ONE) {
                    c64 scaloc_cmplx = CMPLXF(scaloc, ZERO);
                    for (k = 0; k < n; k++) {
                        cblas_cscal(m, &scaloc_cmplx, &C[0 + k * ldc], 1);
                        cblas_cscal(m, &scaloc_cmplx, &F[0 + k * ldf], 1);
                    }
                    *scale = (*scale) * scaloc;
                }

                /* Unpack solution vector(s) */
                C[i + j * ldc] = rhs[0];
                F[i + j * ldf] = rhs[1];

                /* Substitute R(I, J) and L(I, J) into remaining equation. */
                for (k = 0; k < j; k++) {
                    F[i + k * ldf] = F[i + k * ldf]
                        + rhs[0] * conjf(B[k + j * ldb])
                        + rhs[1] * conjf(E[k + j * lde]);
                }
                for (k = i + 1; k < m; k++) {
                    C[k + j * ldc] = C[k + j * ldc]
                        - conjf(A[i + k * lda]) * rhs[0]
                        - conjf(D[i + k * ldd]) * rhs[1];
                }

            }
        }
    }
}

#undef LDZ
