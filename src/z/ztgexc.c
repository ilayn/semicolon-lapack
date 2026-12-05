/**
 * @file ztgexc.c
 * @brief ZTGEXC reorders the generalized Schur decomposition of a complex matrix pair.
 */

#include "semicolon_lapack_complex_double.h"

/**
 * ZTGEXC reorders the generalized Schur decomposition of a complex
 * matrix pair (A,B), using a unitary equivalence transformation
 * (A, B) := Q * (A, B) * Z**H, so that the diagonal block of (A, B) with
 * row index `ifst` is moved to row `ilst`.
 *
 * (A, B) must be in generalized Schur canonical form, that is, A and
 * B are both upper triangular.
 *
 * Optionally, the matrices Q and Z of generalized Schur vectors are
 * updated.
 * @rst
 * .. code-block:: text
 *
 *     Q(in) * A(in) * Z(in)**H = Q(out) * A(out) * Z(out)**H
 *     Q(in) * B(in) * Z(in)**H = Q(out) * B(out) * Z(out)**H
 * @endrst
 *
 * @param[in]     wantq
 *                        - nonzero: update the left transformation matrix Q;
 *                        - `0`: do not update Q.
 * @param[in]     wantz
 *                        - nonzero: update the right transformation matrix Z;
 *                        - `0`: do not update Z.
 * @param[in]     n       The order of the matrices A and B. `n>=0`.
 * @param[in,out] A       Array of dimension (`lda`, `n`).
 *                        On entry, the upper triangular matrix A in the pair (A, B).
 *                        On exit, the updated matrix A.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in,out] B       Array of dimension (`ldb`, `n`).
 *                        On entry, the upper triangular matrix B in the pair (A, B).
 *                        On exit, the updated matrix B.
 * @param[in]     ldb     The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[in,out] Q       Array of dimension (`ldq`, `n`).
 *                        On entry, if `wantq` is nonzero, the unitary matrix Q.
 *                        On exit, the updated matrix Q.
 *                        If `wantq=0`, `Q` is not referenced.
 * @param[in]     ldq     The leading dimension of the array `Q`. `ldq>=1`;
 *                        If `wantq` is nonzero, `ldq>=n`.
 * @param[in,out] Z       Array of dimension (`ldz`, `n`).
 *                        On entry, if `wantz` is nonzero, the unitary matrix Z.
 *                        On exit, the updated matrix Z.
 *                        If `wantz=0`, `Z` is not referenced.
 * @param[in]     ldz     The leading dimension of the array `Z`. `ldz>=1`;
 *                        If `wantz` is nonzero, `ldz>=n`.
 * @param[in]     ifst
 * @param[in,out] ilst    Specify the reordering of the diagonal blocks of (A, B).
 *                        The block with row index `ifst` is moved to row `ilst`, by a
 *                        sequence of swapping between adjacent blocks.
 * @param[out]    info
 *                        - `info=0`: Successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                        - `info=1`: The transformed matrix pair (A, B) would be too far
 *                          from generalized Schur form; the problem is ill-
 *                          conditioned. (A, B) may have been partially reordered,
 *                          and `ilst` points to the first row of the current
 *                          position of the block being moved.
 *
 * @par References:
 * @rst
 * [1] B. Kagstrom; A Direct Method for Reordering Eigenvalues in the
 * Generalized Real Schur Form of a Regular Matrix Pair (A, B), in
 * M.S. Moonen et al (eds), Linear Algebra for Large Scale and
 * Real-Time Applications, Kluwer Academic Publ. 1993, pp 195-218.
 * https://doi.org/10.1007/978-94-015-8196-7_11
 *
 * [2] B. Kagstrom and P. Poromaa; Computing Eigenspaces with Specified
 * Eigenvalues of a Regular Matrix Pair (A, B) and Condition
 * Estimation: Theory, Algorithms and Software, Report
 * UMINF - 94.04, Department of Computing Science, Umea University,
 * S-901 87 Umea, Sweden, 1994. Also as LAPACK Working Note 87.
 * To appear in Numerical Algorithms, 1996.
 * https://doi.org/10.1007/BF02142813
 *
 * [3] B. Kagstrom and P. Poromaa, LAPACK-Style Algorithms and Software
 * for Solving the Generalized Sylvester Equation and Estimating the
 * Separation between Regular Matrix Pairs, Report UMINF - 93.23,
 * Department of Computing Science, Umea University, S-901 87 Umea,
 * Sweden, December 1993, Revised April 1994, Also as LAPACK working
 * Note 75. To appear in ACM Trans. on Math. Software, Vol 22, No 1,
 * 1996.
 * https://doi.org/10.1145/225545.225552
 * @endrst
 */
void ztgexc(
    const INT wantq,
    const INT wantz,
    const INT n,
    c128* restrict A,
    const INT lda,
    c128* restrict B,
    const INT ldb,
    c128* restrict Q,
    const INT ldq,
    c128* restrict Z,
    const INT ldz,
    const INT ifst,
    INT* ilst,
    INT* info)
{
    INT here;

    *info = 0;
    if (n < 0) {
        *info = -3;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -5;
    } else if (ldb < (1 > n ? 1 : n)) {
        *info = -7;
    } else if (ldq < 1 || (wantq && ldq < (1 > n ? 1 : n))) {
        *info = -9;
    } else if (ldz < 1 || (wantz && ldz < (1 > n ? 1 : n))) {
        *info = -11;
    } else if (ifst < 0 || ifst >= n) {
        *info = -12;
    } else if (*ilst < 0 || *ilst >= n) {
        *info = -13;
    }
    if (*info != 0) {
        xerbla("ZTGEXC", -(*info));
        return;
    }

    /* Quick return if possible */
    if (n <= 1) {
        return;
    }
    if (ifst == *ilst) {
        return;
    }

    if (ifst < *ilst) {

        here = ifst;

        while (1) {

            /* Swap with next one below */
            ztgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                   here, info);
            if (*info != 0) {
                *ilst = here;
                return;
            }
            here = here + 1;
            if (here >= *ilst) {
                break;
            }
        }
        here = here - 1;
    } else {
        here = ifst - 1;

        while (1) {

            /* Swap with next one above */
            ztgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                   here, info);
            if (*info != 0) {
                *ilst = here;
                return;
            }
            here = here - 1;
            if (here < *ilst) {
                break;
            }
        }
        here = here + 1;
    }
    *ilst = here;
}
