/**
 * @file slasdq.c
 * @brief SLASDQ computes the SVD of a real bidiagonal matrix with diagonal d
 *        and off-diagonal e. Used by SBDSDC.
 */

#include "semicolon_lapack_single.h"
#include "semicolon_cblas.h"

static const f32 ZERO = 0.0f;

/**
 * SLASDQ computes the singular value decomposition (SVD) of a real
 * (upper or lower) bidiagonal matrix with diagonal `D` and offdiagonal
 * `E`, accumulating the transformations if desired. Letting B denote
 * the input bidiagonal matrix, the algorithm computes orthogonal
 * matrices Q and P such that B = Q * S * P**T (P**T denotes the transpose
 * of P). The singular values S are overwritten on `D`.
 *
 * The input matrix U  is changed to U  * Q  if desired.
 * The input matrix VT is changed to P**T * VT if desired.
 * The input matrix C  is changed to Q**T * C  if desired.
 *
 * See "Computing  Small Singular Values of Bidiagonal Matrices With
 * Guaranteed High Relative Accuracy," by J. Demmel and W. Kahan,
 * LAPACK Working Note #3, for a detailed description of the algorithm.
 *
 * @param[in]     uplo    On entry, `uplo` specifies whether the input bidiagonal matrix
 *                        is upper or lower bidiagonal, and whether it is square or
 *                        not.
 *                        - `'U'` or `'u'`: B is upper bidiagonal.
 *                        - `'L'` or `'l'`: B is lower bidiagonal.
 * @param[in]     sqre    The bidiagonal matrix has `n = nl + nr + 1` rows and
 *                        `m = n + sqre >= n` columns.
 *                        - `sqre=0`: then the input matrix is `n`-by-`n`.
 *                        - `sqre=1`: then the input matrix is `n`-by-(`n+1`) if `uplo='U'` and
 *                          (`n+1`)-by-`n` if `uplo='L'`.
 * @param[in]     n       On entry, `n` specifies the number of rows and columns
 *                        in the matrix. `n` must be at least 0.
 * @param[in]     ncvt    On entry, `ncvt` specifies the number of columns of
 *                        the matrix `VT`. `ncvt` must be at least 0.
 * @param[in]     nru     On entry, `nru` specifies the number of rows of
 *                        the matrix `U`. `nru` must be at least 0.
 * @param[in]     ncc     On entry, `ncc` specifies the number of columns of
 *                        the matrix `C`. `ncc` must be at least 0.
 * @param[in,out] D       Array of dimension (`n`).
 *                        On entry, `D` contains the diagonal entries of the
 *                        bidiagonal matrix whose SVD is desired. On normal exit,
 *                        `D` contains the singular values in ascending order.
 * @param[in,out] E       Array of dimension (`n-1`) if `sqre=0` and `n` if `sqre=1`.
 *                        On entry, the entries of `E` contain the offdiagonal entries
 *                        of the bidiagonal matrix whose SVD is desired. On normal
 *                        exit, `E` will contain 0. If the algorithm does not converge,
 *                        `D` and `E` will contain the diagonal and superdiagonal entries
 *                        of a bidiagonal matrix orthogonally equivalent to the one
 *                        given as input.
 * @param[in,out] VT      Array of dimension (`ldvt`, `ncvt`).
 *                        On entry, contains a matrix which on exit has been
 *                        premultiplied by P**T, dimension `n`-by-`ncvt` if `sqre=0`
 *                        and (`n+1`)-by-`ncvt` if `sqre=1` (not referenced if `ncvt=0`).
 * @param[in]     ldvt    On entry, `ldvt` specifies the leading dimension of `VT` as
 *                        declared in the calling (sub) program. `ldvt` must be at
 *                        least 1. If `ncvt` is nonzero `ldvt` must also be at least `n`.
 * @param[in,out] U       Array of dimension (`ldu`, `n`).
 *                        On entry, contains a  matrix which on exit has been
 *                        postmultiplied by Q, dimension `nru`-by-`n` if `sqre=0`
 *                        and `nru`-by-(`n+1`) if `sqre=1` (not referenced if `nru=0`).
 * @param[in]     ldu     On entry, `ldu` specifies the leading dimension of `U` as
 *                        declared in the calling (sub) program. `ldu` must be at
 *                        least `max(1,nru)`.
 * @param[in,out] C       Array of dimension (`ldc`, `ncc`).
 *                        On entry, contains an `n`-by-`ncc` matrix which on exit
 *                        has been premultiplied by Q**T  dimension `n`-by-`ncc` if `sqre=0`
 *                        and (`n+1`)-by-`ncc` if `sqre=1` (not referenced if `ncc=0`).
 * @param[in]     ldc     On entry, `ldc` specifies the leading dimension of `C` as
 *                        declared in the calling (sub) program. `ldc` must be at
 *                        least 1. If `ncc` is nonzero, `ldc` must also be at least `n`.
 * @param[out]    work    Workspace array of dimension (`4*n`).
 *                        Only referenced if one of `ncvt`, `nru`, or `ncc` is
 *                        nonzero, and if `n` is at least 2.
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: argument number `-info` is illegal.
 *                        - `info>0`: the algorithm did not converge, and `info`
 *                          specifies how many superdiagonals did not converge.
 */
void slasdq(const char* uplo, const INT sqre, const INT n, const INT ncvt,
            const INT nru, const INT ncc, f32* restrict D,
            f32* restrict E, f32* restrict VT, const INT ldvt,
            f32* restrict U, const INT ldu,
            f32* restrict C, const INT ldc,
            f32* restrict work, INT* info)
{
    INT rotate;
    INT i, isub, iuplo, j, np1, sqre1;
    f32 cs, r, smin, sn;

    /* Test the input parameters */
    *info = 0;
    iuplo = 0;
    if (uplo[0] == 'U' || uplo[0] == 'u') {
        iuplo = 1;
    }
    if (uplo[0] == 'L' || uplo[0] == 'l') {
        iuplo = 2;
    }
    if (iuplo == 0) {
        *info = -1;
    } else if (sqre < 0 || sqre > 1) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (ncvt < 0) {
        *info = -4;
    } else if (nru < 0) {
        *info = -5;
    } else if (ncc < 0) {
        *info = -6;
    } else if ((ncvt == 0 && ldvt < 1) || (ncvt > 0 && ldvt < (1 > n ? 1 : n))) {
        *info = -10;
    } else if (ldu < (1 > nru ? 1 : nru)) {
        *info = -12;
    } else if ((ncc == 0 && ldc < 1) || (ncc > 0 && ldc < (1 > n ? 1 : n))) {
        *info = -14;
    }
    if (*info != 0) {
        xerbla("SLASDQ", -(*info));
        return;
    }
    if (n == 0) {
        return;
    }

    /* ROTATE is true if any singular vectors desired, false otherwise */
    rotate = (ncvt > 0) || (nru > 0) || (ncc > 0);
    np1 = n + 1;
    sqre1 = sqre;

    /* If matrix non-square upper bidiagonal, rotate to be lower
     * bidiagonal. The rotations are on the right. */
    if (iuplo == 1 && sqre1 == 1) {
        for (i = 0; i < n - 1; i++) {
            slartg(D[i], E[i], &cs, &sn, &r);
            D[i] = r;
            E[i] = sn * D[i + 1];
            D[i + 1] = cs * D[i + 1];
            if (rotate) {
                work[i] = cs;
                work[n + i] = sn;
            }
        }
        slartg(D[n - 1], E[n - 1], &cs, &sn, &r);
        D[n - 1] = r;
        E[n - 1] = ZERO;
        if (rotate) {
            work[n - 1] = cs;
            work[n + n - 1] = sn;
        }
        iuplo = 2;
        sqre1 = 0;

        /* Update singular vectors if desired */
        if (ncvt > 0) {
            slasr("L", "V", "F", np1, ncvt, &work[0], &work[np1 - 1], VT, ldvt);
        }
    }

    /* If matrix lower bidiagonal, rotate to be upper bidiagonal
     * by applying Givens rotations on the left. */
    if (iuplo == 2) {
        for (i = 0; i < n - 1; i++) {
            slartg(D[i], E[i], &cs, &sn, &r);
            D[i] = r;
            E[i] = sn * D[i + 1];
            D[i + 1] = cs * D[i + 1];
            if (rotate) {
                work[i] = cs;
                work[n + i] = sn;
            }
        }

        /* If matrix (N+1)-by-N lower bidiagonal, one additional rotation needed */
        if (sqre1 == 1) {
            slartg(D[n - 1], E[n - 1], &cs, &sn, &r);
            D[n - 1] = r;
            if (rotate) {
                work[n - 1] = cs;
                work[n + n - 1] = sn;
            }
        }

        /* Update singular vectors if desired */
        if (nru > 0) {
            if (sqre1 == 0) {
                slasr("R", "V", "F", nru, n, &work[0], &work[np1 - 1], U, ldu);
            } else {
                slasr("R", "V", "F", nru, np1, &work[0], &work[np1 - 1], U, ldu);
            }
        }
        if (ncc > 0) {
            if (sqre1 == 0) {
                slasr("L", "V", "F", n, ncc, &work[0], &work[np1 - 1], C, ldc);
            } else {
                slasr("L", "V", "F", np1, ncc, &work[0], &work[np1 - 1], C, ldc);
            }
        }
    }

    /* Call SBDSQR to compute the SVD of the reduced real
     * N-by-N upper bidiagonal matrix. */
    sbdsqr("U", n, ncvt, nru, ncc, D, E, VT, ldvt, U, ldu, C, ldc, work, info);

    /* Sort the singular values into ascending order (insertion sort on
     * singular values, but only one transposition per singular vector) */
    for (i = 0; i < n; i++) {
        /* Scan for smallest D[i] */
        isub = i;
        smin = D[i];
        for (j = i + 1; j < n; j++) {
            if (D[j] < smin) {
                isub = j;
                smin = D[j];
            }
        }
        if (isub != i) {
            /* Swap singular values and vectors */
            D[isub] = D[i];
            D[i] = smin;
            if (ncvt > 0) {
                cblas_sswap(ncvt, &VT[isub + 0 * ldvt], ldvt, &VT[i + 0 * ldvt], ldvt);
            }
            if (nru > 0) {
                cblas_sswap(nru, &U[0 + isub * ldu], 1, &U[0 + i * ldu], 1);
            }
            if (ncc > 0) {
                cblas_sswap(ncc, &C[isub + 0 * ldc], ldc, &C[i + 0 * ldc], ldc);
            }
        }
    }
}
