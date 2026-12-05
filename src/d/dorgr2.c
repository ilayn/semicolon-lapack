/**
 * @file dorgr2.c
 * @brief DORGR2 generates all or part of the orthogonal matrix Q from
 *        an RQ factorization determined by DGERQF (unblocked algorithm).
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_double.h"

/**
 * DORGR2 generates an m by n real matrix Q with orthonormal rows,
 * which is defined as the last m rows of a product of k elementary
 * reflectors of order n
 * @rst
 * .. code-block:: text
 *
 *     Q  =  H(0) H(1) . . . H(k-1)
 * @endrst
 * as returned by DGERQF.
 *
 * @param[in]     m     The number of rows of the matrix Q. `m>=0`.
 * @param[in]     n     The number of columns of the matrix Q. `n>=m`.
 * @param[in]     k     The number of elementary reflectors whose product defines the
 *                      matrix Q. `m>=k>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, row `m-k+i` must contain the vector which
 *                      defines the elementary reflector H(i), for i = 0, 1, ..., k-1, as
 *                      returned by DGERQF in the last k rows of its array argument
 *                      `A`.
 *                      On exit, the m by n matrix Q.
 * @param[in]     lda   The first dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in]     tau   Array of dimension (`k`).
 *                      `tau[i]` must contain the scalar factor of the elementary
 *                      reflector H(i), as returned by DGERQF.
 * @param[out]    work  Array of dimension (`m`).
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument has an illegal value
 */
void dorgr2(const INT m, const INT n, const INT k,
            f64* restrict A, const INT lda,
            const f64* restrict tau,
            f64* restrict work,
            INT* info)
{
    INT i, ii, j, l;
    const f64 ZERO = 0.0;
    const f64 ONE = 1.0;

    /* Test the input arguments */
    *info = 0;
    if (m < 0) {
        *info = -1;
    } else if (n < m) {
        *info = -2;
    } else if (k < 0 || k > m) {
        *info = -3;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -5;
    }
    if (*info != 0) {
        xerbla("DORGR2", -(*info));
        return;
    }

    /* Quick return if possible */
    if (m <= 0) {
        return;
    }

    if (k < m) {
        /* Initialise rows 0:m-k-1 to rows of the unit matrix */
        for (j = 0; j < n; j++) {
            for (l = 0; l < m - k; l++) {
                A[l + j * lda] = ZERO;
            }
            if (j > n - m - 1 && j < n - k) {
                A[(m - n + j) + j * lda] = ONE;
            }
        }
    }

    for (i = 0; i < k; i++) {
        ii = m - k + i;

        /* Apply H(i) to A(0:m-k+i,0:n-k+i) from the right */
        dlarf1l("R", ii, n - m + ii + 1, &A[ii + 0 * lda], lda,
                tau[i], A, lda, work);
        cblas_dscal(n - m + ii, -tau[i], &A[ii + 0 * lda], lda);
        A[ii + (n - m + ii) * lda] = ONE - tau[i];

        /* Set A(m-k+i,n-k+i+1:n-1) to zero */
        for (l = n - m + ii + 1; l < n; l++) {
            A[ii + l * lda] = ZERO;
        }
    }
}
