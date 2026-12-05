/**
 * @file cungbr.c
 * @brief CUNGBR generates one of the unitary matrices Q or P**H
 *        determined by CGEBRD.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>

/**
 * CUNGBR generates one of the complex unitary matrices Q or `P**H`
 * determined by CGEBRD when reducing a complex matrix A to bidiagonal
 * form: `A = Q * B * P**H`. Q and `P**H` are defined as products of
 * elementary reflectors H(i) or G(i) respectively.
 *
 * If `vect='Q'`, A is assumed to have been an M-by-K matrix, and Q
 * is of order M:
 * - if `m>=k`, Q = H(0) H(1) . . . H(k-1) and CUNGBR returns the first n
 *   columns of Q, where `m>=n>=k`;
 * - if `m<k`, Q = H(0) H(1) . . . H(m-2) and CUNGBR returns Q as an
 *   M-by-M matrix.
 *
 * If `vect='P'`, A is assumed to have been a K-by-N matrix, and `P**H`
 * is of order N:
 * - if `k<n`, `P**H` = G(k-1) . . . G(1) G(0) and CUNGBR returns the first m
 *   rows of `P**H`, where `n>=m>=k`;
 * - if `k>=n`, `P**H` = G(n-2) . . . G(1) G(0) and CUNGBR returns `P**H` as
 *   an N-by-N matrix.
 *
 * @param[in]     vect  Specifies whether the matrix Q or the matrix `P**H` is
 *                      required, as defined in the transformation applied by CGEBRD:
 *                      - `'Q'`: generate Q;
 *                      - `'P'`: generate `P**H`.
 * @param[in]     m     The number of rows of the matrix Q or `P**H` to be returned.
 *                      `m>=0`.
 * @param[in]     n     The number of columns of the matrix Q or `P**H` to be returned.
 *                      `n>=0`.
 *                      If `vect='Q'`, `m>=n>=min(m,k)`;
 *                      if `vect='P'`, `n>=m>=min(n,k)`.
 * @param[in]     k     If `vect='Q'`, the number of columns in the original M-by-K
 *                      matrix reduced by CGEBRD.
 *                      If `vect='P'`, the number of rows in the original K-by-N
 *                      matrix reduced by CGEBRD.
 *                      `k>=0`.
 * @param[in,out] A     Array of dimension (`lda`, `n`).
 *                      On entry, the vectors which define the elementary reflectors,
 *                      as returned by CGEBRD.
 *                      On exit, the M-by-N matrix Q or `P**H`.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=m`.
 * @param[in]     tau   Array of dimension (`min(m,k)`) if `vect='Q'`, or
 *                      (`min(n,k)`) if `vect='P'`.
 *                      `tau[i]` must contain the scalar factor of the elementary
 *                      reflector H(i) or G(i), which determines Q or `P**H`, as
 *                      returned by CGEBRD in its array argument `tauq` or `taup`.
 * @param[out]    work  Array of dimension (`max(1,lwork)`).
 *                      On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork The dimension of the array `work`. `lwork>=max(1,min(m,n))`.
 *                      For optimum performance `lwork>=min(m,n)*NB`, where NB
 *                      is the optimal blocksize.
 *                      If `lwork=-1`, then a workspace query is assumed; the routine
 *                      only calculates the optimal size of the `work` array, returns
 *                      this value as the first entry of the `work` array, and no error
 *                      message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 */
void cungbr(const char* vect, const INT m, const INT n, const INT k,
            c64* restrict A, const INT lda,
            const c64* restrict tau,
            c64* restrict work, const INT lwork,
            INT* info)
{
    const c64 ZERO = CMPLXF(0.0f, 0.0f);
    const c64 ONE = CMPLXF(1.0f, 0.0f);

    INT i, iinfo, j, lwkopt, mn;
    INT lquery, wantq;

    *info = 0;
    wantq = (vect[0] == 'Q' || vect[0] == 'q');
    mn = m < n ? m : n;
    lquery = (lwork == -1);

    if (!wantq && !(vect[0] == 'P' || vect[0] == 'p')) {
        *info = -1;
    } else if (m < 0) {
        *info = -2;
    } else if (n < 0 ||
               (wantq && (n > m || n < (m < k ? m : k))) ||
               (!wantq && (m > n || m < (n < k ? n : k)))) {
        *info = -3;
    } else if (k < 0) {
        *info = -4;
    } else if (lda < (1 > m ? 1 : m)) {
        *info = -6;
    } else if (lwork < (1 > mn ? 1 : mn) && !lquery) {
        *info = -9;
    }

    if (*info == 0) {
        work[0] = CMPLXF(1.0f, 0.0f);
        if (wantq) {
            if (m >= k) {
                cungqr(m, n, k, A, lda, tau, work, -1, &iinfo);
            } else {
                if (m > 1) {
                    cungqr(m - 1, m - 1, m - 1, A, lda, tau, work, -1,
                           &iinfo);
                }
            }
        } else {
            if (k < n) {
                cunglq(m, n, k, A, lda, tau, work, -1, &iinfo);
            } else {
                if (n > 1) {
                    cunglq(n - 1, n - 1, n - 1, A, lda, tau, work, -1,
                           &iinfo);
                }
            }
        }
        lwkopt = (INT)crealf(work[0]);
        lwkopt = lwkopt > mn ? lwkopt : mn;
    }

    if (*info != 0) {
        xerbla("CUNGBR", -(*info));
        return;
    } else if (lquery) {
        work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
        return;
    }

    /* Quick return if possible */
    if (m == 0 || n == 0) {
        work[0] = CMPLXF(1.0f, 0.0f);
        return;
    }

    if (wantq) {

        /* Form Q, determined by a call to CGEBRD to reduce an m-by-k
           matrix */

        if (m >= k) {

            /* If m >= k, assume m >= n >= k */

            cungqr(m, n, k, A, lda, tau, work, lwork, &iinfo);

        } else {

            /* If m < k, assume m = n

               Shift the vectors which define the elementary reflectors one
               column to the right, and set the first row and column of Q
               to those of the unit matrix */

            for (j = m - 1; j >= 1; j--) {
                A[0 + j * lda] = ZERO;
                for (i = j + 1; i < m; i++) {
                    A[i + j * lda] = A[i + (j - 1) * lda];
                }
            }
            A[0 + 0 * lda] = ONE;
            for (i = 1; i < m; i++) {
                A[i + 0 * lda] = ZERO;
            }
            if (m > 1) {

                /* Form Q(2:m,2:m) */

                cungqr(m - 1, m - 1, m - 1, &A[1 + 1 * lda], lda, tau,
                       work, lwork, &iinfo);
            }
        }
    } else {

        /* Form P**H, determined by a call to CGEBRD to reduce a k-by-n
           matrix */

        if (k < n) {

            /* If k < n, assume k <= m <= n */

            cunglq(m, n, k, A, lda, tau, work, lwork, &iinfo);

        } else {

            /* If k >= n, assume m = n

               Shift the vectors which define the elementary reflectors one
               row downward, and set the first row and column of P**H to
               those of the unit matrix */

            A[0 + 0 * lda] = ONE;
            for (i = 1; i < n; i++) {
                A[i + 0 * lda] = ZERO;
            }
            for (j = 1; j < n; j++) {
                for (i = j - 1; i >= 1; i--) {
                    A[i + j * lda] = A[(i - 1) + j * lda];
                }
                A[0 + j * lda] = ZERO;
            }
            if (n > 1) {

                /* Form P**H(2:n,2:n) */

                cunglq(n - 1, n - 1, n - 1, &A[1 + 1 * lda], lda, tau,
                       work, lwork, &iinfo);
            }
        }
    }
    work[0] = CMPLXF(sroundup_lwork(lwkopt), 0.0f);
}
