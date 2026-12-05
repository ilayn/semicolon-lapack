/**
 * @file zung2r.c
 * @brief ZUNG2R generates all or part of the unitary matrix Q from
 *        a QR factorization determined by ZGEQRF (unblocked algorithm).
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_double.h"

/**
 * ZUNG2R generates an m by n complex matrix Q with orthonormal columns,
 * which is defined as the first n columns of a product of k elementary
 * reflectors of order m
 * @rst
 * .. code-block:: text
 *
 *     Q  =  H(0) H(1) . . . H(k-1)
 * @endrst
 * as returned by ZGEQRF.
 *
 * @param[in]     m     The number of rows of the matrix Q. `m>=0`.
 * @param[in]     n     The number of columns of the matrix Q. `m>=n>=0`.
 * @param[in]     k     The number of elementary reflectors whose product defines the
 *                      matrix Q. `n>=k>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, column i must contain the vector which
 *                      defines the elementary reflector H(i), for i = 0,1,...,k-1, as
 *                      returned by ZGEQRF in the first k columns of its array
 *                      argument `A`.
 *                      On exit, the m by n matrix Q.
 * @param[in]     lda   The first dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in]     tau   Array of dimension (`k`).
 *                      `tau[i]` must contain the scalar factor of the elementary
 *                      reflector H(i), as returned by ZGEQRF.
 * @param[out]    work  Array of dimension (`n`).
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument has an illegal value
 */
void zung2r(const INT m, const INT n, const INT k,
            c128* restrict A, const INT lda,
            const c128* restrict tau,
            c128* restrict work,
            INT* info)
{
    INT i, j, l;
    const c128 ZERO = CMPLX(0.0, 0.0);
    const c128 ONE = CMPLX(1.0, 0.0);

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
        xerbla("ZUNG2R", -(*info));
        return;
    }

    /* Quick return if possible */
    if (n <= 0) {
        return;
    }

    /* Initialise columns k:n-1 to columns of the unit matrix */
    for (j = k; j < n; j++) {
        for (l = 0; l < m; l++) {
            A[l + j * lda] = ZERO;
        }
        A[j + j * lda] = ONE;
    }

    for (i = k - 1; i >= 0; i--) {
        /* Apply H(i) to A(i:m-1, i:n-1) from the left */
        if (i < n - 1) {
            zlarf1f("L", m - i, n - i - 1, &A[i + i * lda], 1, tau[i],
                    &A[i + (i + 1) * lda], lda, work);
        }
        if (i < m - 1) {
            c128 neg_tau = -tau[i];
            cblas_zscal(m - i - 1, &neg_tau, &A[(i + 1) + i * lda], 1);
        }
        A[i + i * lda] = ONE - tau[i];

        /* Set A(0:i-1, i) to zero */
        for (l = 0; l < i; l++) {
            A[l + i * lda] = ZERO;
        }
    }
}
