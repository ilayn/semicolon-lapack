/**
 * @file ctplqt2.c
 * @brief CTPLQT2 computes a LQ factorization of a complex "triangular-pentagonal"
 *        matrix, which is composed of a triangular block and a pentagonal block,
 *        using the compact WY representation for Q.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CTPLQT2 computes a LQ factorization of a complex "triangular-pentagonal"
 * matrix C, which is composed of a triangular block A and pentagonal block B,
 * using the compact WY representation for Q.
 *
 * @param[in]     m     The total number of rows of the matrix B, and the order of
 *                      the triangular matrix A. `m>=0`.
 * @param[in]     n     The number of columns of the matrix B. `n>=0`.
 * @param[in]     l     The number of rows of the lower trapezoidal part of B.
 *                      `min(m,n)>=l>=0`. See Further Details.
 * @param[in,out] A     Array of dimension (`lda`, `m`).
 *                      On entry, the lower triangular M-by-M matrix A.
 *                      On exit, the elements on and below the diagonal of the array
 *                      contain the lower triangular matrix L.
 * @param[in]     lda   The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in,out] B     Array of dimension (`ldb`, `n`).
 *                      On entry, the pentagonal M-by-N matrix B. The first N-L columns
 *                      are rectangular, and the last L columns are lower trapezoidal.
 *                      On exit, B contains the pentagonal matrix V. See Further Details.
 * @param[in]     ldb   The leading dimension of the array `B`. `ldb>=max(1,m)`.
 * @param[out]    T     Array of dimension (`ldt`, `m`).
 *                      The M-by-M upper triangular factor T of the block reflector.
 *                      See Further Details.
 * @param[in]     ldt   The leading dimension of the array `T`. `ldt>=max(1,m)`.
 * @param[out]    info
 *                      - `info=0`: successful exit
 *                      - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The input matrix C is a M-by-(M+N) matrix
 *
 * .. code-block:: text
 *
 *     C = [ A ][ B ]
 *
 * where A is an lower triangular M-by-M matrix, and B is M-by-N pentagonal
 * matrix consisting of a M-by-(N-L) rectangular matrix B1 left of a M-by-L
 * lower trapezoidal matrix B2:
 *
 * .. code-block:: text
 *
 *     B = [ B1 ][ B2 ]
 *         [ B1 ]  <-     M-by-(N-L) rectangular
 *         [ B2 ]  <-     M-by-L lower trapezoidal.
 *
 * The lower trapezoidal matrix B2 consists of the first L columns of a
 * M-by-M lower triangular matrix, where 0 <= L <= MIN(M,N). If L=0,
 * B is rectangular M-by-N; if M=L=N, B is lower triangular.
 *
 * The matrix W stores the elementary reflectors H(i) in row i
 * above the diagonal (of A) in the M-by-(M+N) input matrix C
 *
 * .. code-block:: text
 *
 *     C = [ A ][ B ]
 *         [ A ]  <- lower triangular M-by-M
 *         [ B ]  <- M-by-N pentagonal
 *
 * so that W can be represented as
 *
 * .. code-block:: text
 *
 *     W = [ I ][ V ]
 *         [ I ]  <- identity, M-by-M
 *         [ V ]  <- M-by-N, same form as B.
 *
 * Thus, all of information needed for W is contained on exit in B, which
 * we call V above. Note that V has the same form as B; that is,
 *
 * .. code-block:: text
 *
 *     V = [ V1 ][ V2 ]
 *         [ V1 ] <-     M-by-(N-L) rectangular
 *         [ V2 ] <-     M-by-L lower trapezoidal.
 *
 * The rows of V represent the vectors which define the H(i)'s.
 * The (M+N)-by-(M+N) block reflector H is then given by
 *
 * .. code-block:: text
 *
 *     H = I - W**T * T * W
 *
 * where W^H is the conjugate transpose of W and T is the upper triangular
 * factor of the block reflector.
 * @endrst
 */
void ctplqt2(const INT m, const INT n, const INT l,
             c64* restrict A, const INT lda,
             c64* restrict B, const INT ldb,
             c64* restrict T, const INT ldt, INT* info)
{
    const c64 ONE = CMPLXF(1.0f, 0.0f);
    const c64 ZERO = CMPLXF(0.0f, 0.0f);
    INT i, j, p, mp, np;
    INT minmn;
    c64 alpha;

    *info = 0;
    minmn = m < n ? m : n;
    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (l < 0 || l > minmn) {
        *info = -3;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -5;
    } else if (ldb < (m > 1 ? m : 1)) {
        *info = -7;
    } else if (ldt < (m > 1 ? m : 1)) {
        *info = -9;
    }
    if (*info != 0) {
        xerbla("CTPLQT2", -(*info));
        return;
    }

    if (n == 0 || m == 0) return;

    for (i = 0; i < m; i++) {

        p = n - l + (l < (i + 1) ? l : (i + 1));

        clarfg(p + 1, &A[i + i * lda], &B[i], ldb, &T[i * ldt]);
        T[i * ldt] = conjf(T[i * ldt]);
        if (i < m - 1) {
            for (j = 0; j < p; j++) {
                B[i + j * ldb] = conjf(B[i + j * ldb]);
            }

            for (j = 0; j < m - i - 1; j++) {
                T[(m - 1) + j * ldt] = A[(i + 1 + j) + i * lda];
            }
            cblas_cgemv(CblasColMajor, CblasNoTrans, m - i - 1, p, &ONE,
                        &B[i + 1], ldb, &B[i], ldb, &ONE,
                        &T[m - 1], ldt);

            alpha = -T[i * ldt];
            for (j = 0; j < m - i - 1; j++) {
                A[(i + 1 + j) + i * lda] = A[(i + 1 + j) + i * lda] +
                                           alpha * T[(m - 1) + j * ldt];
            }
            cblas_cgerc(CblasColMajor, m - i - 1, p, &alpha, &T[m - 1], ldt,
                        &B[i], ldb, &B[i + 1], ldb);
            for (j = 0; j < p; j++) {
                B[i + j * ldb] = conjf(B[i + j * ldb]);
            }
        }
    }

    for (i = 1; i < m; i++) {
        alpha = -T[i * ldt];

        for (j = 0; j < i; j++) {
            T[i + j * ldt] = ZERO;
        }
        p = (i < l) ? i : l;
        np = (n - l) < (n - 1) ? (n - l) : (n - 1);
        mp = p < (m - 1) ? p : (m - 1);
        for (j = 0; j < n - l + p; j++) {
            B[i + j * ldb] = conjf(B[i + j * ldb]);
        }

        for (j = 0; j < p; j++) {
            T[i + j * ldt] = alpha * B[i + (n - l + j) * ldb];
        }
        cblas_ctrmv(CblasColMajor, CblasLower, CblasNoTrans, CblasNonUnit,
                    p, &B[np * ldb], ldb, &T[i], ldt);

        if (i - p > 0) {
            cblas_cgemv(CblasColMajor, CblasNoTrans, i - p, l, &alpha,
                        &B[mp + np * ldb], ldb, &B[i + np * ldb], ldb, &ZERO,
                        &T[i + mp * ldt], ldt);
        }

        if (n - l > 0) {
            cblas_cgemv(CblasColMajor, CblasNoTrans, i, n - l, &alpha,
                        B, ldb, &B[i], ldb, &ONE, &T[i], ldt);
        }

        for (j = 0; j < i; j++) {
            T[i + j * ldt] = conjf(T[i + j * ldt]);
        }
        cblas_ctrmv(CblasColMajor, CblasLower, CblasConjTrans, CblasNonUnit,
                    i, T, ldt, &T[i], ldt);
        for (j = 0; j < i; j++) {
            T[i + j * ldt] = conjf(T[i + j * ldt]);
        }
        for (j = 0; j < n - l + p; j++) {
            B[i + j * ldb] = conjf(B[i + j * ldb]);
        }

        T[i + i * ldt] = T[i * ldt];
        T[i * ldt] = ZERO;
    }

    for (i = 0; i < m; i++) {
        for (j = i + 1; j < m; j++) {
            T[i + j * ldt] = T[j + i * ldt];
            T[j + i * ldt] = ZERO;
        }
    }
}
