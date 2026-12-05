/**
 * @file cgehrd.c
 * @brief CGEHRD reduces a general matrix to upper Hessenberg form.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"

/**
 * CGEHRD reduces a complex general matrix A to upper Hessenberg form H by
 * a unitary similarity transformation: `Q**H * A * Q = H`.
 *
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     ilo
 * @param[in]     ihi    It is assumed that A is already upper triangular in rows
 *                       and columns `0:ilo-1` and `ihi+1:n-1`. `ilo` and `ihi` are normally
 *                       set by a previous call to CGEBAL; otherwise they should be
 *                       set to 0 and `n-1` respectively. See Further Details.
 *                       `0<=ilo<=ihi<=n-1`, if `n>0`; `ilo=0` and `ihi=-1`, if `n=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the `n`-by-`n` general matrix to be reduced.
 *                       On exit, the upper triangle and the first subdiagonal of `A`
 *                       are overwritten with the upper Hessenberg matrix H, and the
 *                       elements below the first subdiagonal, with the array `tau`,
 *                       represent the unitary matrix Q as a product of elementary
 *                       reflectors. See Further Details.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[out]    tau    Array of dimension (`n-1`).
 *                       The scalar factors of the elementary reflectors (see Further
 *                       Details). Elements `0:ilo-1` and `ihi:n-2` of `tau` are set to
 *                       zero.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The length of the array `work`. `lwork>=max(1,n)`.
 *                       For good performance, `lwork` should generally be larger.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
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
void cgehrd(const INT n, const INT ilo, const INT ihi,
            c64* A, const INT lda, c64* tau,
            c64* work, const INT lwork, INT* info)
{
    const INT NBMAX = 64;
    const INT LDT = NBMAX + 1;
    const INT TSIZE = LDT * NBMAX;
    const c64 ZERO = CMPLXF(0.0f, 0.0f);
    const c64 ONE = CMPLXF(1.0f, 0.0f);
    const c64 NEG_ONE = CMPLXF(-1.0f, 0.0f);

    INT lquery;
    INT i, ib, iinfo, iwt, j, ldwork, lwkopt, nb, nbmin, nh, nx = 0;
    c64 ei;
    INT max_n_1 = (n > 1) ? n : 1;

    /* Test the input parameters */
    *info = 0;
    lquery = (lwork == -1);

    if (n < 0) {
        *info = -1;
    } else if (ilo < 0 || ilo > (n > 0 ? n - 1 : 0)) {
        *info = -2;
    } else if (n > 0 && (ihi < ilo || ihi > n - 1)) {
        *info = -3;
    } else if (n == 0 && ihi != -1) {
        *info = -3;
    } else if (lda < max_n_1) {
        *info = -5;
    } else if (lwork < (n > 1 ? n : 1) && !lquery) {
        *info = -8;
    }

    nh = ihi - ilo + 1;
    if (*info == 0) {
        /* Compute the workspace requirements */
        if (nh <= 1) {
            lwkopt = 1;
        } else {
            nb = lapack_get_nb("GEHRD");
            if (nb > NBMAX) nb = NBMAX;
            lwkopt = n * nb + TSIZE;
        }
        work[0] = (c64)sroundup_lwork(lwkopt);
    }

    if (*info != 0) {
        xerbla("CGEHRD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Set elements 0:ilo-1 and ihi:n-2 of tau to zero */
    for (i = 0; i < ilo; i++) {
        tau[i] = ZERO;
    }
    for (i = (ihi > 0 ? ihi : 0); i < n - 1; i++) {
        tau[i] = ZERO;
    }

    /* Quick return if possible */
    if (nh <= 1) {
        work[0] = 1.0f;
        return;
    }

    /* Determine the block size */
    nb = lapack_get_nb("GEHRD");
    if (nb > NBMAX) nb = NBMAX;
    nbmin = 2;

    if (nb > 1 && nb < nh) {
        /* Determine when to cross over from blocked to unblocked code
           (last block is always handled by unblocked code) */
        nx = lapack_get_nx("GEHRD");
        if (nx < nb) nx = nb;

        if (nx < nh) {
            /* Determine if workspace is large enough for blocked code */
            if (lwork < lwkopt) {
                /* Not enough workspace to use optimal NB: determine the
                   minimum value of NB, and reduce NB or force use of
                   unblocked code */
                nbmin = lapack_get_nbmin("GEHRD");
                if (nbmin < 2) nbmin = 2;
                if (lwork >= (n * nbmin + TSIZE)) {
                    nb = (lwork - TSIZE) / n;
                } else {
                    nb = 1;
                }
            }
        }
    }
    ldwork = n;

    if (nb < nbmin || nb >= nh) {
        /* Use unblocked code below */
        i = ilo;
    } else {
        /* Use blocked code */
        iwt = n * nb;

        for (i = ilo; i <= ihi - 1 - nx; i += nb) {
            ib = (nb < ihi - i) ? nb : (ihi - i);

            /* Reduce columns i:i+ib-1 to Hessenberg form, returning the
               matrices V and T of the block reflector H = I - V*T*V**H
               which performs the reduction, and also the matrix Y = A*V*T */
            clahr2(ihi + 1, i, ib, &A[i * lda], lda, &tau[i],
                   &work[iwt], LDT, work, ldwork);

            /* Apply the block reflector H to A(0:ihi, i+ib:ihi) from the
               right, computing  A := A - Y * V**H. V(i+ib, ib-1) must be set
               to 1 */
            ei = A[(i + ib) + (i + ib - 1) * lda];
            A[(i + ib) + (i + ib - 1) * lda] = ONE;
            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasConjTrans,
                        ihi + 1, ihi - i - ib + 1, ib,
                        &NEG_ONE, work, ldwork, &A[(i + ib) + i * lda], lda,
                        &ONE, &A[(i + ib) * lda], lda);
            A[(i + ib) + (i + ib - 1) * lda] = ei;

            /* Apply the block reflector H to A(0:i, i+1:i+ib-1) from the right */
            cblas_ctrmm(CblasColMajor, CblasRight, CblasLower, CblasConjTrans, CblasUnit,
                        i + 1, ib - 1, &ONE, &A[(i + 1) + i * lda], lda, work, ldwork);
            for (j = 0; j < ib - 1; j++) {
                cblas_caxpy(i + 1, &NEG_ONE, &work[ldwork * j], 1, &A[(i + j + 1) * lda], 1);
            }

            /* Apply the block reflector H to A(i+1:ihi, i+ib:n-1) from the left */
            clarfb("Left", "Conjugate transpose", "Forward", "Columnwise",
                   ihi - i, n - i - ib, ib, &A[(i + 1) + i * lda], lda,
                   &work[iwt], LDT, &A[(i + 1) + (i + ib) * lda], lda,
                   work, ldwork);
        }
    }

    /* Use unblocked code to reduce the rest of the matrix */
    cgehd2(n, i, ihi, A, lda, tau, work, &iinfo);

    work[0] = (c64)sroundup_lwork(lwkopt);
}
