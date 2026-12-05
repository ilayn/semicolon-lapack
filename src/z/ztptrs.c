/**
 * @file ztptrs.c
 * @brief ZTPTRS solves a triangular system with a packed triangular matrix.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZTPTRS solves a triangular system of the form
 * @rst
 * .. code-block:: text
 *
 *     A * X = B,  A**T * X = B,  or  A**H * X = B,
 * @endrst
 * where A is a triangular matrix of order `n` stored in packed format, and
 * B is an `n`-by-`nrhs` matrix.
 *
 * This subroutine verifies that A is nonsingular, but callers should
 * note that only exact singularity is detected. It is conceivable for
 * one or more diagonal elements of A to be subnormally tiny numbers
 * without this subroutine signalling an error.
 *
 * If a possible loss of numerical precision due to near-singular
 * matrices is a concern, the caller should verify that A is nonsingular
 * within some tolerance before calling this subroutine.
 *
 * @param[in]     uplo
 *                       - `'U'`: A is upper triangular;
 *                       - `'L'`: A is lower triangular.
 * @param[in]     trans  Specifies the form of the system of equations:
 *                       - `'N'`: A * X = B (No transpose)
 *                       - `'T'`: A**T * X = B (Transpose)
 *                       - `'C'`: A**H * X = B (Conjugate transpose)
 * @param[in]     diag
 *                       - `'N'`: A is non-unit triangular;
 *                       - `'U'`: A is unit triangular.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     nrhs   The number of right hand sides, i.e., the number of
 *                       columns of the matrix B. `nrhs>=0`.
 * @param[in]     AP     Array of dimension (`n*(n+1)/2`).
 *                       The upper or lower triangular matrix A, packed
 *                       columnwise in a linear array. The j-th column of A is
 *                       stored in the array AP as follows:
 *                       if `uplo='U'`, `AP[i + j*(j+1)/2] = A(i,j)` for `0<=i<=j`;
 *                       if `uplo='L'`, `AP[i + j*(2*n-j-1)/2] = A(i,j)` for
 *                       `j<=i<=n-1`.
 * @param[in,out] B      Array of dimension (`ldb`, `nrhs`).
 *                       On entry, the right hand side matrix B.
 *                       On exit, if `info=0`, the solution matrix X.
 * @param[in]     ldb    The leading dimension of the array B. `ldb>=max(1,n)`.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal
 *                         value
 *                       - `info>0`: if `info=i`, the i-th diagonal element of A is
 *                         exactly zero, indicating that the matrix is singular and
 *                         the solutions X have not been computed.
 */
void ztptrs(
    const char* uplo,
    const char* trans,
    const char* diag,
    const INT n,
    const INT nrhs,
    const c128* restrict AP,
    c128* restrict B,
    const INT ldb,
    INT* info)
{
    const c128 ZERO = CMPLX(0.0, 0.0);

    INT nounit, upper;
    INT j, jc;

    *info = 0;
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    nounit = (diag[0] == 'N' || diag[0] == 'n');

    if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -1;
    } else if (!(trans[0] == 'N' || trans[0] == 'n') &&
               !(trans[0] == 'T' || trans[0] == 't') &&
               !(trans[0] == 'C' || trans[0] == 'c')) {
        *info = -2;
    } else if (!nounit && !(diag[0] == 'U' || diag[0] == 'u')) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (nrhs < 0) {
        *info = -5;
    } else if (ldb < (1 > n ? 1 : n)) {
        *info = -8;
    }
    if (*info != 0) {
        xerbla("ZTPTRS", -(*info));
        return;
    }

    if (n == 0)
        return;

    // Check for singularity
    if (nounit) {
        if (upper) {
            jc = 0;
            for (*info = 1; *info <= n; (*info)++) {
                if (AP[jc + *info - 1] == ZERO)
                    return;
                jc = jc + *info;
            }
        } else {
            jc = 0;
            for (*info = 1; *info <= n; (*info)++) {
                if (AP[jc] == ZERO)
                    return;
                jc = jc + n - *info + 1;
            }
        }
    }
    *info = 0;

    // Solve  A * x = b,  A**T * x = b,  or  A**H * x = b
    CBLAS_UPLO cblas_uplo = upper ? CblasUpper : CblasLower;
    CBLAS_TRANSPOSE cblas_trans;
    if (trans[0] == 'N' || trans[0] == 'n') {
        cblas_trans = CblasNoTrans;
    } else if (trans[0] == 'T' || trans[0] == 't') {
        cblas_trans = CblasTrans;
    } else {
        cblas_trans = CblasConjTrans;
    }
    CBLAS_DIAG cblas_diag = nounit ? CblasNonUnit : CblasUnit;

    for (j = 0; j < nrhs; j++) {
        cblas_ztpsv(CblasColMajor, cblas_uplo, cblas_trans, cblas_diag,
                    n, AP, &B[j * ldb], 1);
    }
}
