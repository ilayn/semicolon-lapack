/**
 * @file zlarfb_gett.c
 * @brief ZLARFB_GETT applies a complex Householder block reflector H from the left to a complex (K+M)-by-N triangular-pentagonal matrix.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZLARFB_GETT applies a complex Householder block reflector H from the
 * left to a complex `(k+m)`-by-`n`  "triangular-pentagonal" matrix
 * composed of two block matrices: an upper trapezoidal `k`-by-`n` matrix A
 * stored in the array `A`, and a rectangular `m`-by-`(n-k)` matrix B, stored
 * in the array `B`. The block reflector H is stored in a compact
 * WY-representation, where the elementary reflectors are in the
 * arrays `A`, `B` and `T`. See Further Details section.
 *
 * @param[in]     ident
 *                        - If `ident` = not `'I'`, or not `'i'`, then V1 is unit
 *                          lower-triangular and stored in the left `k`-by-`k` block of
 *                          the input matrix A,
 *                        - If `ident='I'` or `'i'`, then V1 is an identity matrix and
 *                          not stored.
 *                        .
 *                        See Further Details section.
 * @param[in]     m       The number of rows of the matrix B.
 *                        `m>=0`.
 * @param[in]     n       The number of columns of the matrices A and B.
 *                        `n>=0`.
 * @param[in]     k       The number of rows of the matrix A.
 *                        `k` is also order of the matrix T, i.e. the number of
 *                        elementary reflectors whose product defines the block
 *                        reflector. `0<=k<=n`.
 * @param[in]     T       Array of dimension `(ldt,k)`.
 *                        The upper-triangular `k`-by-`k` matrix T in the representation
 *                        of the block reflector.
 * @param[in]     ldt     The leading dimension of the array T. `ldt>=k`.
 * @param[in,out] A       Array of dimension `(lda,n)`.
 *                        On entry:
 *                        - In the `k`-by-`n` upper-trapezoidal part A: input matrix A.
 *                        - In the columns below the diagonal: columns of V1
 *                          (ones are not stored on the diagonal).
 *                        .
 *                        On exit:
 *                        A is overwritten by rectangular `k`-by-`n` product `H*A`.
 *                        See Further Details section.
 * @param[in]     lda     The leading dimension of the array A. `lda>=max(1,k)`.
 * @param[in,out] B       Array of dimension `(ldb,n)`.
 *                        On entry:
 *                        - In the `m`-by-`(n-k)` right block: input matrix B.
 *                        - In the `m`-by-`n` left block: columns of V2.
 *                        .
 *                        On exit:
 *                        B is overwritten by rectangular `m`-by-`n` product `H*B`.
 *                        See Further Details section.
 * @param[in]     ldb     The leading dimension of the array B. `ldb>=max(1,m)`.
 * @param[out]    work    Array of
 *                        dimension `(ldwork,max(k,n-k))`.
 * @param[in]     ldwork  The leading dimension of the array `work`. `ldwork>=max(1,k)`.
 *
 * @par Further Details:
 * @rst
 * (1) Description of the Algebraic Operation.
 *
 * The matrix A is a k-by-n matrix composed of two column block
 * matrices, A1, which is k-by-k, and A2, which is k-by-(n-k):
 * A = ( A1, A2 ).
 * The matrix B is an m-by-n matrix composed of two column block
 * matrices, B1, which is m-by-k, and B2, which is m-by-(n-k):
 * B = ( B1, B2 ).
 *
 * Perform the operation:
 *
 * .. code-block:: text
 *
 *        ( A_out ) := H * ( A_in ) = ( I - V * T * V**H ) * ( A_in ) =
 *        ( B_out )        ( B_in )                          ( B_in )
 *                   = ( I - ( V1 ) * T * ( V1**H, V2**H ) ) * ( A_in )
 *                           ( V2 )                            ( B_in )
 *
 * On input:
 *
 * .. code-block:: text
 *
 *     a) ( A_in )  consists of two block columns:
 *        ( B_in )
 *
 *        ( A_in ) = (( A1_in ) ( A2_in )) = (( A1_in ) ( A2_in ))
 *        ( B_in )   (( B1_in ) ( B2_in ))   ((     0 ) ( B2_in )),
 *
 *        where the column blocks are:
 *
 *        (  A1_in )  is a K-by-K upper-triangular matrix stored in the
 *                    upper triangular part of the array A[0:k-1, 0:k-1].
 *        (  B1_in )  is an M-by-K rectangular ZERO matrix and not stored.
 *
 *        ( A2_in )  is a K-by-(N-K) rectangular matrix stored
 *                   in the array A[0:k-1, k:n-1].
 *        ( B2_in )  is an M-by-(N-K) rectangular matrix stored
 *                   in the array B[0:m-1, k:n-1].
 *
 *     b) V = ( V1 )
 *            ( V2 )
 *
 *        where:
 *        1) if IDENT == 'I',V1 is a K-by-K identity matrix, not stored;
 *        2) if IDENT != 'I',V1 is a K-by-K unit lower-triangular matrix,
 *           stored in the lower-triangular part of the array
 *           A[0:k-1, 0:k-1] (ones are not stored),
 *        and V2 is an M-by-K rectangular stored the array B[0:m-1, 0:k-1],
 *                  (because on input B1_in is a rectangular zero
 *                   matrix that is not stored and the space is
 *                   used to store V2).
 *
 *     c) T is a K-by-K upper-triangular matrix stored
 *        in the array T[0:k-1, 0:k-1].
 *
 * On output:
 *
 * .. code-block:: text
 *
 *     a) ( A_out ) consists of two  block columns:
 *        ( B_out )
 *
 *        ( A_out ) = (( A1_out ) ( A2_out ))
 *        ( B_out )   (( B1_out ) ( B2_out )),
 *
 *        where the column blocks are:
 *
 *        ( A1_out )  is a K-by-K square matrix, or a K-by-K
 *                    upper-triangular matrix, if V1 is an
 *                    identity matrix. A1_out is stored in
 *                    the array A[0:k-1, 0:k-1].
 *        ( B1_out )  is an M-by-K rectangular matrix stored
 *                    in the array B[0:m-1, 0:k-1].
 *
 *        ( A2_out )  is a K-by-(N-K) rectangular matrix stored
 *                    in the array A[0:k-1, k:n-1].
 *        ( B2_out )  is an M-by-(N-K) rectangular matrix stored
 *                    in the array B[0:m-1, k:n-1].
 *
 * The operation above can be represented as the same operation
 * on each block column:
 *
 * .. code-block:: text
 *
 *        ( A1_out ) := H * ( A1_in ) = ( I - V * T * V**H ) * ( A1_in )
 *        ( B1_out )        (     0 )                          (     0 )
 *
 *        ( A2_out ) := H * ( A2_in ) = ( I - V * T * V**H ) * ( A2_in )
 *        ( B2_out )        ( B2_in )                          ( B2_in )
 *
 * If ``ident != 'I'``:
 *
 * .. code-block:: text
 *
 *        The computation for column block 1:
 *
 *        A1_out: = A1_in - V1*T*(V1**H)*A1_in
 *
 *        B1_out: = - V2*T*(V1**H)*A1_in
 *
 *        The computation for column block 2, which exists if N > K:
 *
 *        A2_out: = A2_in - V1*T*( (V1**H)*A2_in + (V2**H)*B2_in )
 *
 *        B2_out: = B2_in - V2*T*( (V1**H)*A2_in + (V2**H)*B2_in )
 *
 * If ``ident == 'I'``:
 *
 * .. code-block:: text
 *
 *        The operation for column block 1:
 *
 *        A1_out: = A1_in - V1*T*A1_in
 *
 *        B1_out: = - V2*T*A1_in
 *
 *        The computation for column block 2, which exists if N > K:
 *
 *        A2_out: = A2_in - T*( A2_in + (V2**H)*B2_in )
 *
 *        B2_out: = B2_in - V2*T*( A2_in + (V2**H)*B2_in )
 *
 * (2) Description of the Algorithmic Computation.
 *
 * In the first step, we compute column block 2, i.e. A2 and B2.
 * Here, we need to use the k-by-(n-k) rectangular workspace
 * matrix W2 that is of the same size as the matrix A2.
 * W2 is stored in the array ``work[0:k-1, 0:n-k-1]``.
 *
 * In the second step, we compute column block 1, i.e. A1 and B1.
 * Here, we need to use the k-by-k square workspace matrix W1
 * that is of the same size as the matrix A1.
 * W1 is stored in the array ``work[0:k-1, 0:k-1]``.
 *
 * NOTE: Hence, in this routine, we need the workspace array ``work``
 * only of size ``work[0:k-1, 0:max(k,n-k)-1]`` so it can hold both W2 from
 * the first step and W1 from the second step.
 *
 * Case (A), when V1 is unit lower-triangular, i.e. ``ident != 'I'``,
 * more computations than in the Case (B).
 *
 * .. code-block:: text
 *
 *     if( IDENT != 'I' ) then
 *      if ( N > K ) then
 *        (First Step - column block 2)
 *        col2_(1) W2: = A2
 *        col2_(2) W2: = (V1**H) * W2 = (unit_lower_tr_of_(A1)**H) * W2
 *        col2_(3) W2: = W2 + (V2**H) * B2 = W2 + (B1**H) * B2
 *        col2_(4) W2: = T * W2
 *        col2_(5) B2: = B2 - V2 * W2 = B2 - B1 * W2
 *        col2_(6) W2: = V1 * W2 = unit_lower_tr_of_(A1) * W2
 *        col2_(7) A2: = A2 - W2
 *      else
 *        (Second Step - column block 1)
 *        col1_(1) W1: = A1
 *        col1_(2) W1: = (V1**H) * W1 = (unit_lower_tr_of_(A1)**H) * W1
 *        col1_(3) W1: = T * W1
 *        col1_(4) B1: = - V2 * W1 = - B1 * W1
 *        col1_(5) square W1: = V1 * W1 = unit_lower_tr_of_(A1) * W1
 *        col1_(6) square A1: = A1 - W1
 *      end if
 *     end if
 *
 * Case (B), when V1 is an identity matrix, i.e. ``ident == 'I'``,
 * less computations than in the Case (A)
 *
 * .. code-block:: text
 *
 *     if( IDENT == 'I' ) then
 *      if ( N > K ) then
 *        (First Step - column block 2)
 *        col2_(1) W2: = A2
 *        col2_(3) W2: = W2 + (V2**H) * B2 = W2 + (B1**H) * B2
 *        col2_(4) W2: = T * W2
 *        col2_(5) B2: = B2 - V2 * W2 = B2 - B1 * W2
 *        col2_(7) A2: = A2 - W2
 *      else
 *        (Second Step - column block 1)
 *        col1_(1) W1: = A1
 *        col1_(3) W1: = T * W1
 *        col1_(4) B1: = - V2 * W1 = - B1 * W1
 *        col1_(6) upper-triangular_of_(A1): = A1 - W1
 *      end if
 *     end if
 *
 * Combine these cases (A) and (B) together, this is the resulting
 * algorithm:
 *
 * .. code-block:: text
 *
 *     if ( N > K ) then
 *
 *       (First Step - column block 2)
 *
 *       col2_(1)  W2: = A2
 *       if( IDENT != 'I' ) then
 *         col2_(2)  W2: = (V1**H) * W2
 *                       = (unit_lower_tr_of_(A1)**H) * W2
 *       end if
 *       col2_(3)  W2: = W2 + (V2**H) * B2 = W2 + (B1**H) * B2
 *       col2_(4)  W2: = T * W2
 *       col2_(5)  B2: = B2 - V2 * W2 = B2 - B1 * W2
 *       if( IDENT != 'I' ) then
 *         col2_(6)    W2: = V1 * W2 = unit_lower_tr_of_(A1) * W2
 *       end if
 *       col2_(7) A2: = A2 - W2
 *
 *     else
 *
 *     (Second Step - column block 1)
 *
 *       col1_(1) W1: = A1
 *       if( IDENT != 'I' ) then
 *         col1_(2) W1: = (V1**H) * W1
 *                     = (unit_lower_tr_of_(A1)**H) * W1
 *       end if
 *       col1_(3) W1: = T * W1
 *       col1_(4) B1: = - V2 * W1 = - B1 * W1
 *       if( IDENT != 'I' ) then
 *         col1_(5) square W1: = V1 * W1 = unit_lower_tr_of_(A1) * W1
 *         col1_(6_a) below_diag_of_(A1): =  - below_diag_of_(W1)
 *       end if
 *       col1_(6_b) up_tr_of_(A1): = up_tr_of_(A1) - up_tr_of_(W1)
 *
 *     end if
 * @endrst
 */
void zlarfb_gett(
    const char* ident,
    const INT m,
    const INT n,
    const INT k,
    const c128* restrict T,
    const INT ldt,
    c128* restrict A,
    const INT lda,
    c128* restrict B,
    const INT ldb,
    c128* restrict work,
    const INT ldwork)
{
    const c128 CONE = 1.0;
    const c128 CNEG_ONE = -1.0;

    INT lnotident;
    INT i, j;

    if (m < 0 || n <= 0 || k == 0 || k > n)
        return;

    lnotident = !(ident[0] == 'I' || ident[0] == 'i');

    if (n > k) {

        for (j = 0; j < n - k; j++) {
            cblas_zcopy(k, &A[0 + (k + j) * lda], 1, &work[0 + j * ldwork], 1);
        }

        if (lnotident) {

            cblas_ztrmm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, CblasUnit,
                        k, n - k, &CONE, A, lda, work, ldwork);
        }

        if (m > 0) {
            cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                        k, n - k, m, &CONE, B, ldb, &B[0 + k * ldb], ldb, &CONE, work, ldwork);
        }

        cblas_ztrmm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                    k, n - k, &CONE, T, ldt, work, ldwork);

        if (m > 0) {
            cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                        m, n - k, k, &CNEG_ONE, B, ldb, work, ldwork, &CONE, &B[0 + k * ldb], ldb);
        }

        if (lnotident) {

            cblas_ztrmm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                        k, n - k, &CONE, A, lda, work, ldwork);
        }

        for (j = 0; j < n - k; j++) {
            for (i = 0; i < k; i++) {
                A[i + (k + j) * lda] = A[i + (k + j) * lda] - work[i + j * ldwork];
            }
        }

    }

    for (j = 0; j < k; j++) {
        cblas_zcopy(j + 1, &A[0 + j * lda], 1, &work[0 + j * ldwork], 1);
    }

    for (j = 0; j < k - 1; j++) {
        for (i = j + 1; i < k; i++) {
            work[i + j * ldwork] = 0.0;
        }
    }

    if (lnotident) {

        cblas_ztrmm(CblasColMajor, CblasLeft, CblasLower, CblasConjTrans, CblasUnit,
                    k, k, &CONE, A, lda, work, ldwork);
    }

    cblas_ztrmm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                k, k, &CONE, T, ldt, work, ldwork);

    if (m > 0) {
        cblas_ztrmm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                    m, k, &CNEG_ONE, work, ldwork, B, ldb);
    }

    if (lnotident) {

        cblas_ztrmm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                    k, k, &CONE, A, lda, work, ldwork);

        for (j = 0; j < k - 1; j++) {
            for (i = j + 1; i < k; i++) {
                A[i + j * lda] = -work[i + j * ldwork];
            }
        }

    }

    for (j = 0; j < k; j++) {
        for (i = 0; i <= j; i++) {
            A[i + j * lda] = A[i + j * lda] - work[i + j * ldwork];
        }
    }
}
