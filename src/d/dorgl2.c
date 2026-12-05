/**
 * @file dorgl2.c
 * @brief DORGL2 generates all or part of the orthogonal matrix Q from
 *        an LQ factorization determined by DGELQF (unblocked algorithm).
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_double.h"

/**
 * DORGL2 generates an m by n real matrix Q with orthonormal rows,
 * which is defined as the first m rows of a product of k elementary
 * reflectors of order n
 * @rst
 * .. code-block:: text
 *
 *     Q  =  H(k-1) . . . H(1) H(0)
 * @endrst
 * as returned by DGELQF.
 *
 * @param[in]     m     The number of rows of the matrix Q. `m>=0`.
 * @param[in]     n     The number of columns of the matrix Q. `n>=m`.
 * @param[in]     k     The number of elementary reflectors whose product defines the
 *                      matrix Q. `m>=k>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, row i must contain the vector which defines
 *                      the elementary reflector H(i), for i = 0,1,...,k-1, as returned
 *                      by DGELQF in the first k rows of its array argument `A`.
 *                      On exit, the m-by-n matrix Q.
 * @param[in]     lda   The first dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in]     tau   Array of dimension (`k`).
 *                      `tau[i]` must contain the scalar factor of the elementary
 *                      reflector H(i), as returned by DGELQF.
 * @param[out]    work  Array of dimension (`m`).
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument has an illegal value
 */
void dorgl2(const INT m, const INT n, const INT k,
            f64* restrict A, const INT lda,
            const f64* restrict tau,
            f64* restrict work,
            INT* info)
{
    INT i, j, l;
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
        xerbla("DORGL2", -(*info));
        return;
    }

    /* Quick return if possible */
    if (m <= 0) {
        return;
    }

    if (k < m) {
        /* Initialise rows k:m-1 to rows of the unit matrix */
        for (j = 0; j < n; j++) {
            for (l = k; l < m; l++) {
                A[l + j * lda] = ZERO;
            }
            if (j >= k && j < m) {
                A[j + j * lda] = ONE;
            }
        }
    }

    for (i = k - 1; i >= 0; i--) {
        /* Apply H(i) to A(i:m-1, i:n-1) from the right */
        if (i < n - 1) {
            if (i < m - 1) {
                dlarf1f("R", m - i - 1, n - i, &A[i + i * lda], lda,
                        tau[i], &A[(i + 1) + i * lda], lda, work);
            }
            cblas_dscal(n - i - 1, -tau[i], &A[i + (i + 1) * lda], lda);
        }
        A[i + i * lda] = ONE - tau[i];

        /* Set A(i, 0:i-1) to zero */
        for (l = 0; l < i; l++) {
            A[i + l * lda] = ZERO;
        }
    }
}
