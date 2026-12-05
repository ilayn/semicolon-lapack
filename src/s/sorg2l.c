/**
 * @file sorg2l.c
 * @brief SORG2L generates all or part of the orthogonal matrix Q from
 *        a QL factorization determined by SGEQLF (unblocked algorithm).
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SORG2L generates an m by n real matrix Q with orthonormal columns,
 * which is defined as the last n columns of a product of k elementary
 * reflectors of order m
 * @rst
 * .. code-block:: text
 *
 *     Q  =  H(k-1) . . . H(1) H(0)
 * @endrst
 * as returned by SGEQLF.
 *
 * @param[in]     m     The number of rows of the matrix Q. `m>=0`.
 * @param[in]     n     The number of columns of the matrix Q. `m>=n>=0`.
 * @param[in]     k     The number of elementary reflectors whose product defines the
 *                      matrix Q. `n>=k>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, column `n-k+i` must contain the vector which
 *                      defines the elementary reflector H(i), for i = 0, 1, ..., k-1, as
 *                      returned by SGEQLF in the last k columns of its array
 *                      argument `A`.
 *                      On exit, the m by n matrix Q.
 * @param[in]     lda   The first dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in]     tau   Array of dimension (`k`).
 *                      `tau[i]` must contain the scalar factor of the elementary
 *                      reflector H(i), as returned by SGEQLF.
 * @param[out]    work  Array of dimension (`n`).
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument has an illegal value
 */
void sorg2l(const INT m, const INT n, const INT k,
            f32* restrict A, const INT lda,
            const f32* restrict tau,
            f32* restrict work,
            INT* info)
{
    INT i, ii, j, l;
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    /* Test the input arguments */
    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < 0 || n > m) {
        *info = -2;
    } else if (k < 0 || k > n) {
        *info = -3;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -5;
    }
    if (*info != 0) {
        xerbla("SORG2L", -(*info));
        return;
    }

    /* Quick return if possible */
    if (n <= 0) {
        return;
    }

    /* Initialise columns 0:n-k-1 to columns of the unit matrix */
    for (j = 0; j < n - k; j++) {
        for (l = 0; l < m; l++) {
            A[l + j * lda] = ZERO;
        }
        A[(m - n + j) + j * lda] = ONE;
    }

    for (i = 0; i < k; i++) {
        ii = n - k + i;

        /* Apply H(i) to A(0:m-k+i, 0:n-k+i) from the left */
        slarf1l("L", m - n + ii + 1, ii, &A[0 + ii * lda], 1, tau[i],
                A, lda, work);
        cblas_sscal(m - n + ii, -tau[i], &A[0 + ii * lda], 1);
        A[(m - n + ii) + ii * lda] = ONE - tau[i];

        /* Set A(m-k+i+1:m-1, n-k+i) to zero */
        for (l = m - n + ii + 1; l < m; l++) {
            A[l + ii * lda] = ZERO;
        }
    }
}
