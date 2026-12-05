/**
 * @file sorhr_col.c
 * @brief SORHR_COL takes an M-by-N matrix Q_in with orthonormal columns and performs Householder Reconstruction.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SORHR_COL takes an `m`-by-`n` real matrix Q_in with orthonormal columns
 * as input, stored in `A`, and performs Householder Reconstruction (HR),
 * i.e. reconstructs Householder vectors V(i) implicitly representing
 * another `m`-by-`n` matrix Q_out, with the property that `Q_in = Q_out*S`,
 * where S is an `n`-by-`n` diagonal matrix with diagonal entries
 * equal to +1 or -1. The Householder vectors (columns V(i) of V) are
 * stored in `A` on output, and the diagonal entries of S are stored in `D`.
 * Block reflectors are also returned in `T`
 * (same output format as SGEQRT).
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
 *                       SGEQRT). The matrix T and the matrix V stored on output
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
 *                       blocks (same format as the output `T` in SGEQRT).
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
 * The computed m-by-m orthogonal factor Q_out is defined implicitly as
 * a product of orthogonal matrices Q_out(i). Each Q_out(i) is stored in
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
 * orthogonal m-by-m matrices Q_out(i).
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
void sorhr_col(
    const INT m,
    const INT n,
    const INT nb,
    f32* restrict A,
    const INT lda,
    f32* restrict T,
    const INT ldt,
    f32* restrict D,
    INT* info)
{
    INT i, iinfo, j, jb, jbtemp1, jbtemp2, jnb;
    INT minval;

    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0 || n > m) {
        *info = -2;
    } else if (nb < 1) {
        *info = -3;
    } else if (lda < (1 > m ? 1 : m)) {
        *info = -5;
    } else {
        minval = (nb < n) ? nb : n;
        if (ldt < (1 > minval ? 1 : minval)) {
            *info = -7;
        }
    }

    if (*info != 0) {
        xerbla("SORHR_COL", -(*info));
        return;
    }

    minval = (m < n) ? m : n;
    if (minval == 0) {
        return;
    }

    slaorhr_col_getrfnp(n, n, A, lda, D, &iinfo);

    if (m > n) {
        cblas_strsm(CblasColMajor, CblasRight, CblasUpper, CblasNoTrans, CblasNonUnit,
                    m - n, n, 1.0f, A, lda, &A[n + 0 * lda], lda);
    }

    for (jb = 0; jb < n; jb += nb) {

        jnb = ((n - jb) < nb) ? (n - jb) : nb;

        jbtemp1 = jb;
        for (j = jb; j < jb + jnb; j++) {
            cblas_scopy(j - jbtemp1 + 1, &A[jb + j * lda], 1, &T[0 + j * ldt], 1);
        }

        for (j = jb; j < jb + jnb; j++) {
            if (D[j] == 1.0f) {
                cblas_sscal(j - jbtemp1 + 1, -1.0f, &T[0 + j * ldt], 1);
            }
        }

        jbtemp2 = jb - 1;
        for (j = jb; j < jb + jnb - 1; j++) {
            for (i = j - jbtemp2; i < ((nb < n) ? nb : n); i++) {
                T[i + j * ldt] = 0.0f;
            }
        }

        cblas_strsm(CblasColMajor, CblasRight, CblasLower, CblasTrans, CblasUnit,
                    jnb, jnb, 1.0f, &A[jb + jb * lda], lda, &T[0 + jb * ldt], ldt);

    }
}
