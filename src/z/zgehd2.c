/**
 * @file zgehd2.c
 * @brief ZGEHD2 reduces a general square matrix to upper Hessenberg form
 *        using an unblocked algorithm.
 */

#include "semicolon_lapack_complex_double.h"
#include <complex.h>

/**
 * ZGEHD2 reduces a complex general matrix A to upper Hessenberg form H
 * by a unitary similarity transformation: `Q**H * A * Q = H`.
 *
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     ilo
 * @param[in]     ihi    It is assumed that A is already upper triangular in rows
 *                       and columns `0:ilo-1` and `ihi+1:n-1`. `ilo` and `ihi` are normally
 *                       set by a previous call to ZGEBAL; otherwise they should be
 *                       set to 0 and `n-1` respectively. See Further Details.
 *                       `0<=ilo<=ihi<=max(0,n-1)`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the n by n general matrix to be reduced.
 *                       On exit, the upper triangle and the first subdiagonal of `A`
 *                       are overwritten with the upper Hessenberg matrix H, and the
 *                       elements below the first subdiagonal, with the array `tau`,
 *                       represent the unitary matrix Q as a product of elementary
 *                       reflectors. See Further Details.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[out]    tau    Array of dimension (`n-1`).
 *                       The scalar factors of the elementary reflectors (see Further
 *                       Details).
 * @param[out]    work   Workspace array of dimension (`n`).
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *
 * @par Further Details:
 * @rst
 * The matrix Q is represented as a product of (ihi-ilo) elementary
 * reflectors
 *
 * .. code-block:: text
 *
 *     Q = H(ilo) H(ilo+1) . . . H(ihi-1).
 *
 *     Each H(i) has the form
 *
 *     H(i) = I - tau * v * v**H
 *
 *     where tau is a complex scalar, and v is a complex vector with
 *     v[0:i] = 0, v[i+1] = 1 and v[ihi+1:n-1] = 0; v[i+2:ihi] is stored on
 *     exit in A[i+2:ihi, i], and tau in tau[i].
 *
 * The contents of A are illustrated by the following example, with
 * n = 7, ilo = 1 and ihi = 5:
 *
 * .. code-block:: text
 *
 *     on entry,                        on exit,
 *
 *     ( a   a   a   a   a   a   a )    (  a   a   h   h   h   h   a )
 *     (     a   a   a   a   a   a )    (      a   h   h   h   h   a )
 *     (     a   a   a   a   a   a )    (      h   h   h   h   h   h )
 *     (     a   a   a   a   a   a )    (      v1  h   h   h   h   h )
 *     (     a   a   a   a   a   a )    (      v1  v2  h   h   h   h )
 *     (     a   a   a   a   a   a )    (      v1  v2  v3  h   h   h )
 *     (                         a )    (                          a )
 *
 * where a denotes an element of the original matrix A, h denotes a
 * modified element of the upper Hessenberg matrix H, and vi denotes an
 * element of the vector defining H(i).
 * @endrst
 */
void zgehd2(const INT n, const INT ilo, const INT ihi,
            c128* A, const INT lda, c128* tau,
            c128* work, INT* info)
{
    INT i;
    INT max_n_1 = (n > 1) ? n : 1;

    /* Test the input parameters */
    *info = 0;
    if (n < 0) {
        *info = -1;
    } else if (ilo < 0 || ilo > (n > 0 ? n - 1 : 0)) {
        *info = -2;
    } else if (ihi < (ilo < n - 1 ? ilo : n - 1) || ihi > n - 1) {
        *info = -3;
    } else if (lda < max_n_1) {
        *info = -5;
    }
    if (*info != 0) {
        xerbla("ZGEHD2", -(*info));
        return;
    }

    for (i = ilo; i <= ihi - 1; i++) {
        /* Compute elementary reflector H(i) to annihilate A(i+2:ihi,i) */
        INT len = ihi - i;
        INT start = (i + 2 < n) ? (i + 2) : (n - 1);

        zlarfg(len, &A[(i + 1) + i * lda], &A[start + i * lda], 1, &tau[i]);

        /* Apply H(i) to A(0:ihi, i+1:ihi) from the right */
        zlarf1f("Right", ihi + 1, len, &A[(i + 1) + i * lda], 1, tau[i],
                &A[(i + 1) * lda], lda, work);

        /* Apply H(i)**H to A(i+1:ihi, i+1:n-1) from the left */
        c128 conjtau = conj(tau[i]);
        zlarf1f("Left", len, n - i - 1, &A[(i + 1) + i * lda], 1, conjtau,
                &A[(i + 1) + (i + 1) * lda], lda, work);
    }
}
