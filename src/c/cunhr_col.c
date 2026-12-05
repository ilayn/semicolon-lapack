/**
 * @file cunhr_col.c
 * @brief CUNHR_COL takes an M-by-N complex matrix Q_in with orthonormal
 *        columns as input, and performs Householder Reconstruction (HR).
 */
#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include "semicolon_cblas.h"

/**
 * CUNHR_COL takes an `m`-by-`n` complex matrix Q_in with orthonormal columns
 * as input, stored in `A`, and performs Householder Reconstruction (HR),
 * i.e. reconstructs Householder vectors V(i) implicitly representing
 * another `m`-by-`n` matrix Q_out, with the property that `Q_in = Q_out*S`,
 * where S is an `n`-by-`n` diagonal matrix with diagonal entries
 * equal to +1 or -1. The Householder vectors (columns V(i) of V) are
 * stored in `A` on output, and the diagonal entries of S are stored in `D`.
 * Block reflectors are also returned in `T`
 * (same output format as CGEQRT).
 *
 * @param[in]     m      The number of rows of the matrix A. `m>=0`.
 * @param[in]     n      The number of columns of the matrix A. `m>=n>=0`.
 * @param[in]     nb     The column block size to be used in the reconstruction
 *                       of Householder column vector blocks in the array `A` and
 *                       corresponding block reflectors in the array `T`. `nb>=1`.
 *                       (Note that if `nb>n`, then `n` is used instead of `nb`
 *                       as the column block size.)
 * @param[in,out] A      Array of dimension `(lda,n)`.
 *                       On entry:
 *                       The array `A` contains an `m`-by-`n` orthonormal matrix Q_in,
 *                       i.e. the columns of A are orthogonal unit vectors.
 *                       On exit:
 *                       The elements below the diagonal of A represent the unit
 *                       lower-trapezoidal matrix V of Householder column vectors
 *                       V(i). The unit diagonal entries of V are not stored
 *                       (same format as the output below the diagonal in A from
 *                       CGEQRT). The matrix T and the matrix V stored on output
 *                       in A implicitly define Q_out.
 *                       The elements above the diagonal contain the factor U
 *                       of the "modified" LU-decomposition:
 *                       @rst
 *                       .. code-block:: text
 *
 *                           Q_in - ( S ) = V * U
 *                                  ( 0 )
 *                       @endrst
 *                       where 0 is an `(m-n)`-by-`n` zero matrix.
 * @param[in]     lda    The leading dimension of the array A.  `lda>=max(1,m)`.
 * @param[out]    T      Array of
 *                       dimension `(ldt,n)`.
 *                       Let `NOCB = Number_of_output_col_blocks = CEIL(n/nb)`.
 *                       On exit, `T[0:nb-1, 0:n-1]` contains NOCB upper-triangular
 *                       block reflectors used to define Q_out stored in compact
 *                       form as a sequence of upper-triangular `nb`-by-`nb` column
 *                       blocks (same format as the output `T` in CGEQRT).
 *                       The matrix T and the matrix V stored on output in A
 *                       implicitly define Q_out. NOTE: The lower triangles
 *                       below the upper-triangular blocks will be filled with
 *                       zeros. See Further Details.
 * @param[in]     ldt    The leading dimension of the array T.
 *                       `ldt>=max(1,min(nb,n))`.
 * @param[out]    D      Array of dimension `min(m,n)`.
 *                       The elements can be only plus or minus one.
 *                       `D[i]` is constructed as `D[i] = -SIGN(Q_in_i(i,i))`, where
 *                       `0<=i<=min(m,n)-1`, and Q_in_i is Q_in after performing
 *                       i steps of "modified" Gaussian elimination.
 *                       See Further Details.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The computed m-by-m unitary factor Q_out is defined implicitly as
 * a product of unitary matrices Q_out(i). Each Q_out(i) is stored in
 * the compact WY-representation format in the corresponding blocks of
 * matrices V (stored in A) and T.
 *
 * The m-by-n unit lower-trapezoidal matrix V stored in the m-by-n
 * matrix A contains the column vectors V(i) in nb-size column
 * blocks VB(j). For example, VB(0) contains the columns
 * V(0), V(1), ... V(nb-1). NOTE: The unit entries on
 * the diagonal of V are not stored in A.
 *
 * The number of column blocks is
 *
 * .. code-block:: text
 *
 *     NOCB = Number_of_output_col_blocks = CEIL(n/nb)
 *
 * where each block is of order nb except for the last block, which
 * is of order LAST_NB = n - (NOCB-1)*nb.
 *
 * For example, if m=6,  n=5 and nb=2, the matrix V is
 *
 * .. code-block:: text
 *
 *     V = (    VB(0),   VB(1), VB(2) ) =
 *
 *       = (   1                      )
 *         ( v10    1                 )
 *         ( v20  v21    1            )
 *         ( v30  v31  v32   1        )
 *         ( v40  v41  v42  v43    1  )
 *         ( v50  v51  v52  v53   v54 )
 *
 * For each of the column blocks VB(i), an upper-triangular block
 * reflector TB(i) is computed. These blocks are stored as
 * a sequence of upper-triangular column blocks in the nb-by-n
 * matrix T. The size of each TB(i) block is nb-by-nb, except
 * for the last block, whose size is LAST_NB-by-LAST_NB.
 *
 * For example, if m=6,  n=5 and nb=2, the matrix T is
 *
 * .. code-block:: text
 *
 *     T  = (    TB(0),    TB(1), TB(2) ) =
 *
 *        = ( t00  t01  t02  t03   t04  )
 *          (      t11       t13        )
 *
 * The m-by-m factor Q_out is given as a product of NOCB
 * unitary m-by-m matrices Q_out(i).
 *
 * .. code-block:: text
 *
 *     Q_out = Q_out(0) * Q_out(1) * ... * Q_out(NOCB-1),
 *
 * where each matrix Q_out(i) is given by the WY-representation
 * using corresponding blocks from the matrices V and T:
 *
 * .. code-block:: text
 *
 *     Q_out(i) = I - VB(i) * TB(i) * (VB(i))**T,
 *
 * where I is the identity matrix. Here is the formula with matrix
 * dimensions:
 *
 * .. code-block:: text
 *
 *      Q(i){M-by-M} = I{M-by-M} -
 *        VB(i){M-by-INB} * TB(i){INB-by-INB} * (VB(i))**T {INB-by-M},
 *
 * where INB = nb, except for the last block NOCB-1
 * for which INB=LAST_NB.
 *
 * NOTE:
 *
 * If Q_in is the result of doing a QR factorization
 * B = Q_in * R_in, then:
 *
 * .. code-block:: text
 *
 *     B = (Q_out*S) * R_in = Q_out * (S * R_in) = Q_out * R_out.
 *
 * So if one wants to interpret Q_out as the result
 * of the QR factorization of B, then the corresponding R_out
 * should be equal to R_out = S * R_in, i.e. some rows of R_in
 * should be multiplied by -1.
 *
 * For the details of the algorithm, see [1].
 * @endrst
 *
 * @par References:
 * @rst
 * [1] "Reconstructing Householder vectors from tall-skinny QR",
 * G. Ballard, J. Demmel, L. Grigori, M. Jacquelin, H.D. Nguyen,
 * E. Solomonik, J. Parallel Distrib. Comput.,
 * vol. 85, pp. 3-31, 2015.
 * @endrst
 */
void cunhr_col(const INT m, const INT n, const INT nb,
               c64* restrict A, const INT lda,
               c64* restrict T, const INT ldt,
               c64* restrict D,
               INT* info)
{
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 NEG_CONE = CMPLXF(-1.0f, 0.0f);

    INT i, iinfo, j, jb, jnb, nplusone;

    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0 || n > m) {
        *info = -2;
    } else if (nb < 1) {
        *info = -3;
    } else if (lda < (1 > m ? 1 : m)) {
        *info = -5;
    } else if (ldt < (1 > (nb < n ? nb : n) ? 1 : (nb < n ? nb : n))) {
        *info = -7;
    }

    if (*info != 0) {
        xerbla("CUNHR_COL", -(*info));
        return;
    }

    if ((m < n ? m : n) == 0) {
        return;
    }

    /*
     * (1) Compute the unit lower-trapezoidal V (ones on the diagonal
     * are not stored) by performing the "modified" LU-decomposition.
     *
     * Q_in - ( S ) = V * U = ( V1 ) * U,
     *         ( 0 )           ( V2 )
     *
     * where 0 is an (M-N)-by-N zero matrix.
     *
     * (1-1) Factor V1 and U.
     */
    claunhr_col_getrfnp(n, n, A, lda, D, &iinfo);

    /* (1-2) Solve for V2. */
    if (m > n) {
        cblas_ctrsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans,
                    CblasNonUnit, m - n, n, &CONE, A, lda,
                    &A[n], lda);
    }

    /*
     * (2) Reconstruct the block reflector T stored in T(0:nb-1, 0:n-1)
     * as a sequence of upper-triangular blocks with nb-size column
     * blocking.
     *
     * Loop over the column blocks of size nb of the array A(0:m-1,0:n-1)
     * and the array T(0:nb-1,0:n-1), jb is the column index of a column
     * block, jnb is the column block size at each step jb.
     */
    nplusone = n + 1;

    for (jb = 0; jb < n; jb += nb) {

        /* (2-0) Determine the column block size jnb. */
        jnb = (nplusone - (jb + 1)) < nb ? (nplusone - (jb + 1)) : nb;

        /*
         * (2-1) Copy the upper-triangular part of the current jnb-by-jnb
         * diagonal block U(jb) (of the N-by-N matrix U) stored
         * in A(jb:jb+jnb-1, jb:jb+jnb-1) into the upper-triangular part
         * of the current jnb-by-jnb block T(0:jnb-1, jb:jb+jnb-1)
         * column-by-column, total jnb*(jnb+1)/2 elements.
         */
        for (j = jb; j < jb + jnb; j++) {
            cblas_ccopy(j - jb + 1, &A[jb + j * lda], 1, &T[0 + j * ldt], 1);
        }

        /*
         * (2-2) Perform on the upper-triangular part of the current
         * jnb-by-jnb diagonal block U(jb) (of the N-by-N matrix U) stored
         * in T(0:jnb-1, jb:jb+jnb-1) the following operation in place:
         * (-1)*U(jb)*S(jb), i.e the result will be stored in the upper-
         * triangular part of T(0:jnb-1, jb:jb+jnb-1). This multiplication
         * of the jnb-by-jnb diagonal block U(jb) by the jnb-by-jnb
         * diagonal block S(jb) of the N-by-N sign matrix S from the
         * right means changing the sign of each j-th column of the block
         * U(jb) according to the sign of the diagonal element of the block
         * S(jb), i.e. S(j,j) that is stored in the array element D(j).
         */
        for (j = jb; j < jb + jnb; j++) {
            if (D[j] == CONE) {
                cblas_cscal(j - jb + 1, &NEG_CONE, &T[0 + j * ldt], 1);
            }
        }

        /*
         * (2-3) Perform the triangular solve for the current block
         * matrix X(jb):
         *
         *        X(jb) * (A(jb)**T) = B(jb), where:
         *
         *        A(jb)**T  is a jnb-by-jnb unit upper-triangular
         *                  coefficient block, and A(jb)=V1(jb), which
         *                  is a jnb-by-jnb unit lower-triangular block
         *                  stored in A(jb:jb+jnb-1, jb:jb+jnb-1).
         *                  The N-by-N matrix V1 is the upper part
         *                  of the M-by-N lower-trapezoidal matrix V
         *                  stored in A(0:m-1, 0:n-1);
         *
         *        B(jb)     is a jnb-by-jnb  upper-triangular right-hand
         *                  side block, B(jb) = (-1)*U(jb)*S(jb), and
         *                  B(jb) is stored in T(0:jnb-1, jb:jb+jnb-1);
         *
         *        X(jb)     is a jnb-by-jnb upper-triangular solution
         *                  block, X(jb) is the upper-triangular block
         *                  reflector T(jb), and X(jb) is stored
         *                  in T(0:jnb-1, jb:jb+jnb-1).
         *
         *      In other words, we perform the triangular solve for the
         *      upper-triangular block T(jb):
         *
         *        T(jb) * (V1(jb)**T) = (-1)*U(jb)*S(jb).
         *
         *      Even though the blocks X(jb) and B(jb) are upper-
         *      triangular, the routine CTRSM will access all jnb**2
         *      elements of the square T(0:jnb-1, jb:jb+jnb-1). Therefore,
         *      we need to set to zero the elements of the block
         *      T(0:jnb-1, jb:jb+jnb-1) below the diagonal before the call
         *      to CTRSM.
         *
         * (2-3a) Set the elements to zero.
         */

        for (j = jb; j < jb + jnb - 1; j++) {
            for (i = j - jb + 1; i < (nb < n ? nb : n); i++) {
                T[i + j * ldt] = CZERO;
            }
        }

        /* (2-3b) Perform the triangular solve. */
        cblas_ctrsm(CblasColMajor, CblasRight, CblasLower,
                    CblasConjTrans, CblasUnit,
                    jnb, jnb, &CONE,
                    &A[jb + jb * lda], lda, &T[0 + jb * ldt], ldt);
    }
}
