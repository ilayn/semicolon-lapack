/**
 * @file ctbtrs.c
 * @brief CTBTRS solves a triangular banded system of equations.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CTBTRS solves a triangular system of the form
 * @rst
 * .. code-block:: text
 *
 *     A * X = B,  A**T * X = B,  or  A**H * X = B,
 * @endrst
 * where A is a triangular band matrix of order `n`, and B is an
 * `n`-by-`nrhs` matrix.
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
 * @param[in]     kd     The number of superdiagonals or subdiagonals of the
 *                       triangular band matrix A. `kd>=0`.
 * @param[in]     nrhs   The number of right hand sides, i.e., the number of
 *                       columns of the matrix B. `nrhs>=0`.
 * @param[in]     AB     Array of dimension (`ldab`, `n`).
 *                       The upper or lower triangular band matrix A, stored in
 *                       the first `kd+1` rows of AB. The j-th column of A is
 *                       stored in the j-th column of the array AB as follows:
 *                       if `uplo='U'`, `AB[kd+i-j + j*ldab] = A(i,j)` for
 *                       `max(0,j-kd)<=i<=j`;
 *                       if `uplo='L'`, `AB[i-j + j*ldab] = A(i,j)` for
 *                       `j<=i<=min(n-1,j+kd)`.
 *                       If `diag='U'`, the diagonal elements of A are not
 *                       referenced and are assumed to be 1.
 * @param[in]     ldab   The leading dimension of the array AB. `ldab>=kd+1`.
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
void ctbtrs(
    const char* uplo,
    const char* trans,
    const char* diag,
    const INT n,
    const INT kd,
    const INT nrhs,
    const c64* restrict AB,
    const INT ldab,
    c64* restrict B,
    const INT ldb,
    INT* info)
{
    const c64 ZERO = CMPLXF(0.0f, 0.0f);

    INT nounit, upper;
    INT j;

    *info = 0;
    nounit = (diag[0] == 'N' || diag[0] == 'n');
    upper = (uplo[0] == 'U' || uplo[0] == 'u');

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
    } else if (kd < 0) {
        *info = -5;
    } else if (nrhs < 0) {
        *info = -6;
    } else if (ldab < kd + 1) {
        *info = -8;
    } else if (ldb < (1 > n ? 1 : n)) {
        *info = -10;
    }
    if (*info != 0) {
        xerbla("CTBTRS", -(*info));
        return;
    }

    if (n == 0)
        return;

    // Check for singularity
    if (nounit) {
        if (upper) {
            for (*info = 1; *info <= n; (*info)++) {
                if (AB[kd + (*info - 1) * ldab] == ZERO)
                    return;
            }
        } else {
            for (*info = 1; *info <= n; (*info)++) {
                if (AB[0 + (*info - 1) * ldab] == ZERO)
                    return;
            }
        }
    }
    *info = 0;

    // Solve A * X = B,  A**T * X = B,  or  A**H * X = B.
    CBLAS_UPLO cblas_uplo = upper ? CblasUpper : CblasLower;
    CBLAS_TRANSPOSE cblas_trans;
    if (trans[0] == 'N' || trans[0] == 'n') {
        cblas_trans = CblasNoTrans;
    } else if (trans[0] == 'T' || trans[0] == 't') {
        cblas_trans = CblasTrans;
    } else {
        cblas_trans = CblasConjTrans;
    }
    CBLAS_DIAG cblas_siag = nounit ? CblasNonUnit : CblasUnit;

    for (j = 0; j < nrhs; j++) {
        cblas_ctbsv(CblasColMajor, cblas_uplo, cblas_trans, cblas_siag,
                    n, kd, AB, ldab, &B[j * ldb], 1);
    }
}
