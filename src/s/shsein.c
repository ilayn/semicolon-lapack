/**
 * @file shsein.c
 * @brief SHSEIN uses inverse iteration to find specified right and/or left
 *        eigenvectors of a real upper Hessenberg matrix H.
 */

#include <math.h>
#include "semicolon_lapack_single.h"

/**
 * SHSEIN uses inverse iteration to find specified right and/or left
 * eigenvectors of a real upper Hessenberg matrix H.
 *
 * The right eigenvector x and the left eigenvector y of the matrix H
 * corresponding to an eigenvalue w are defined by:
 * @rst
 * .. code-block:: text
 *
 *     H * x = w * x,     y**h * H = w * y**h
 * @endrst
 * where `y**h` denotes the conjugate transpose of the vector y.
 *
 * @param[in]     side
 *                       - `'R'`: compute right eigenvectors only;
 *                       - `'L'`: compute left eigenvectors only;
 *                       - `'B'`: compute both right and left eigenvectors.
 * @param[in]     eigsrc Specifies the source of eigenvalues supplied in (`wr`,`wi`):
 *                       - `'Q'`: the eigenvalues were found using SHSEQR; thus, if
 *                         H has zero subdiagonal elements, and so is
 *                         block-triangular, then the j-th eigenvalue can be
 *                         assumed to be an eigenvalue of the block containing
 *                         the j-th row/column.  This property allows SHSEIN to
 *                         perform inverse iteration on just one diagonal block.
 *                       - `'N'`: no assumptions are made on the correspondence
 *                         between eigenvalues and diagonal blocks.  In this
 *                         case, SHSEIN must always perform inverse iteration
 *                         using the whole matrix H.
 * @param[in]     initv
 *                       - `'N'`: no initial vectors are supplied;
 *                       - `'U'`: user-supplied initial vectors are stored in the arrays
 *                         `VL` and/or `VR`.
 * @param[in,out] select Array of dimension `(n)`.
 *                       Specifies the eigenvectors to be computed. To select the
 *                       real eigenvector corresponding to a real eigenvalue `wr[j]`,
 *                       `select[j]` must be set to nonzero. To select the complex
 *                       eigenvector corresponding to a complex eigenvalue
 *                       (`wr[j]`,`wi[j]`), with complex conjugate (`wr[j+1]`,`wi[j+1]`),
 *                       either `select[j]` or `select[j+1]` or both must be set to
 *                       nonzero; then on exit `select[j]` is 1 and `select[j+1]` is
 *                       0.
 * @param[in]     n      The order of the matrix H.  `n>=0`.
 * @param[in]     H      Array of dimension `(ldh,n)`.
 *                       The upper Hessenberg matrix H.
 *                       If a NaN is detected in `H`, the routine will return with `info=-6`.
 * @param[in]     ldh    The leading dimension of the array `H`.  `ldh>=max(1,n)`.
 * @param[in,out] wr     Array of dimension `(n)`.
 * @param[in]     wi     Array of dimension `(n)`.
 *                       On entry, the real and imaginary parts of the eigenvalues of
 *                       H; a complex conjugate pair of eigenvalues must be stored in
 *                       consecutive elements of `wr` and `wi`.
 *                       On exit, `wr` may have been altered since close eigenvalues
 *                       are perturbed slightly in searching for independent
 *                       eigenvectors.
 * @param[in,out] VL     Array of dimension `(ldvl,mm)`.
 *                       On entry, if `initv='U'` and `side='L'` or `'B'`, `VL` must
 *                       contain starting vectors for the inverse iteration for the
 *                       left eigenvectors; the starting vector for each eigenvector
 *                       must be in the same column(s) in which the eigenvector will
 *                       be stored.
 *                       On exit, if `side='L'` or `'B'`, the left eigenvectors
 *                       specified by `select` will be stored consecutively in the
 *                       columns of `VL`, in the same order as their eigenvalues. A
 *                       complex eigenvector corresponding to a complex eigenvalue is
 *                       stored in two consecutive columns, the first holding the real
 *                       part and the second the imaginary part.
 *                       If `side='R'`, `VL` is not referenced.
 * @param[in]     ldvl   The leading dimension of the array `VL`.
 *                       `ldvl>=max(1,n)` if `side='L'` or `'B'`; `ldvl>=1` otherwise.
 * @param[in,out] VR     Array of dimension `(ldvr,mm)`.
 *                       On entry, if `initv='U'` and `side='R'` or `'B'`, `VR` must
 *                       contain starting vectors for the inverse iteration for the
 *                       right eigenvectors; the starting vector for each eigenvector
 *                       must be in the same column(s) in which the eigenvector will
 *                       be stored.
 *                       On exit, if `side='R'` or `'B'`, the right eigenvectors
 *                       specified by `select` will be stored consecutively in the
 *                       columns of `VR`, in the same order as their eigenvalues. A
 *                       complex eigenvector corresponding to a complex eigenvalue is
 *                       stored in two consecutive columns, the first holding the real
 *                       part and the second the imaginary part.
 *                       If `side='L'`, `VR` is not referenced.
 * @param[in]     ldvr   The leading dimension of the array `VR`.
 *                       `ldvr>=max(1,n)` if `side='R'` or `'B'`; `ldvr>=1` otherwise.
 * @param[in]     mm     The number of columns in the arrays `VL` and/or `VR`. `mm>=m`.
 * @param[out]    m      The number of columns in the arrays `VL` and/or `VR` required to
 *                       store the eigenvectors; each selected real eigenvector
 *                       occupies one column and each selected complex eigenvector
 *                       occupies two columns.
 * @param[out]    work   Array of dimension `((n+2)*n)`.
 * @param[out]    ifaill Array of dimension `(mm)`.
 *                       If `side='L'` or `'B'`, `ifaill[i] = j >= 0` if the left
 *                       eigenvector in column `i` of `VL` (corresponding to the
 *                       eigenvalue w(j)) failed to converge; `ifaill[i] = -1` if the
 *                       eigenvector converged satisfactorily. If columns `i` and `i+1`
 *                       of `VL` hold a complex eigenvector, then `ifaill[i]` and
 *                       `ifaill[i+1]` are set to the same value.
 *                       If `side='R'`, `ifaill` is not referenced.
 * @param[out]    ifailr Array of dimension `(mm)`.
 *                       If `side='R'` or `'B'`, `ifailr[i] = j >= 0` if the right
 *                       eigenvector in column `i` of `VR` (corresponding to the
 *                       eigenvalue w(j)) failed to converge; `ifailr[i] = -1` if the
 *                       eigenvector converged satisfactorily. If columns `i` and `i+1`
 *                       of `VR` hold a complex eigenvector, then `ifailr[i]` and
 *                       `ifailr[i+1]` are set to the same value.
 *                       If `side='L'`, `ifailr` is not referenced.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info>0`: if `info=i`, i is the number of eigenvectors which
 *                         failed to converge; see `ifaill` and `ifailr` for further
 *                         details.
 *
 * @par Further Details:
 * @rst
 * Each eigenvector is normalized so that the element of largest
 * magnitude has magnitude 1; here the magnitude of a complex number
 * (x,y) is taken to be ``|x|+|y|``.
 * @endrst
 */
void shsein(
    const char* side,
    const char* eigsrc,
    const char* initv,
    INT* restrict select,
    const INT n,
    const f32* restrict H,
    const INT ldh,
    f32* restrict wr,
    const f32* restrict wi,
    f32* restrict VL,
    const INT ldvl,
    f32* restrict VR,
    const INT ldvr,
    const INT mm,
    INT* m,
    f32* restrict work,
    INT* restrict ifaill,
    INT* restrict ifailr,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT bothv, fromqr, leftv, noinit_flag, pair, rightv;
    INT i, iinfo, k, kl, kln, kr, ksi, ksr, ldwork;
    f32 bignum, eps3 = 0.0f, hnorm, smlnum, ulp, unfl, wki, wkr;

    /* Decode and test the input parameters */
    bothv = (side[0] == 'B' || side[0] == 'b');
    rightv = (side[0] == 'R' || side[0] == 'r') || bothv;
    leftv = (side[0] == 'L' || side[0] == 'l') || bothv;

    fromqr = (eigsrc[0] == 'Q' || eigsrc[0] == 'q');

    noinit_flag = (initv[0] == 'N' || initv[0] == 'n');

    /* Set m to the number of columns required to store the selected
     * eigenvectors, and standardize the array select. */
    *m = 0;
    pair = 0;
    for (k = 0; k < n; k++) {
        if (pair) {
            pair = 0;
            select[k] = 0;
        } else {
            if (wi[k] == ZERO) {
                if (select[k]) {
                    (*m)++;
                }
            } else {
                pair = 1;
                if (select[k] || (k + 1 < n && select[k + 1])) {
                    select[k] = 1;
                    *m += 2;
                }
            }
        }
    }

    *info = 0;
    if (!rightv && !leftv) {
        *info = -1;
    } else if (!fromqr && !(eigsrc[0] == 'N' || eigsrc[0] == 'n')) {
        *info = -2;
    } else if (!noinit_flag && !(initv[0] == 'U' || initv[0] == 'u')) {
        *info = -3;
    } else if (n < 0) {
        *info = -5;
    } else if (ldh < (n > 1 ? n : 1)) {
        *info = -7;
    } else if (ldvl < 1 || (leftv && ldvl < n)) {
        *info = -11;
    } else if (ldvr < 1 || (rightv && ldvr < n)) {
        *info = -13;
    } else if (mm < *m) {
        *info = -14;
    }

    if (*info != 0) {
        xerbla("SHSEIN", -(*info));
        return;
    }

    /* Quick return if possible */
    if (n == 0) {
        return;
    }

    /* Set machine-dependent constants */
    unfl = slamch("S");
    ulp = slamch("P");
    smlnum = unfl * ((f32)n / ulp);
    bignum = (ONE - ulp) / smlnum;

    ldwork = n + 1;

    kl = 0;
    kln = -1;
    if (fromqr) {
        kr = -1;
    } else {
        kr = n - 1;
    }
    ksr = 0;

    for (k = 0; k < n; k++) {
        if (select[k]) {
            /* Compute eigenvector(s) corresponding to w(k) */

            if (fromqr) {
                /* If affiliation of eigenvalues is known, check whether
                 * the matrix splits.
                 *
                 * Determine kl and kr such that 0 <= kl <= k <= kr <= n-1
                 * and H(kl,kl-1) and H(kr+1,kr) are zero (or kl = 0 or kr = n-1).
                 *
                 * Then inverse iteration can be performed with the
                 * submatrix H(kl:n-1,kl:n-1) for a left eigenvector, and with
                 * the submatrix H(0:kr,0:kr) for a right eigenvector. */
                for (i = k; i > kl; i--) {
                    if (H[i + (i - 1) * ldh] == ZERO) {
                        break;
                    }
                }
                kl = i;
                if (k > kr) {
                    for (i = k; i < n - 1; i++) {
                        if (H[i + 1 + i * ldh] == ZERO) {
                            break;
                        }
                    }
                    kr = i;
                }
            }

            if (kl != kln) {
                kln = kl;

                /* Compute infinity-norm of submatrix H(kl:kr,kl:kr) if it
                 * has not been computed before. */
                hnorm = slanhs("I", kr - kl + 1, &H[kl + kl * ldh], ldh, work);
                if (sisnan(hnorm)) {
                    *info = -6;
                    return;
                } else if (hnorm > ZERO) {
                    eps3 = hnorm * ulp;
                } else {
                    eps3 = smlnum;
                }
            }

            /* Perturb eigenvalue if it is close to any previous
             * selected eigenvalues affiliated to the submatrix
             * H(kl:kr,kl:kr). Close roots are modified by eps3. */
            wkr = wr[k];
            wki = wi[k];
        L60:
            for (i = k - 1; i >= kl; i--) {
                if (select[i] && fabsf(wr[i] - wkr) + fabsf(wi[i] - wki) < eps3) {
                    wkr = wkr + eps3;
                    goto L60;
                }
            }
            wr[k] = wkr;

            pair = (wki != ZERO);
            if (pair) {
                ksi = ksr + 1;
            } else {
                ksi = ksr;
            }

            if (leftv) {
                /* Compute left eigenvector */
                slaein(0, noinit_flag, n - kl, &H[kl + kl * ldh], ldh,
                       wkr, wki, &VL[kl + ksr * ldvl], &VL[kl + ksi * ldvl],
                       work, ldwork, &work[n * n + n], eps3, smlnum, bignum,
                       &iinfo);
                if (iinfo > 0) {
                    if (pair) {
                        *info += 2;
                    } else {
                        (*info)++;
                    }
                    ifaill[ksr] = k;
                    ifaill[ksi] = k;
                } else {
                    ifaill[ksr] = -1;
                    ifaill[ksi] = -1;
                }
                for (i = 0; i < kl; i++) {
                    VL[i + ksr * ldvl] = ZERO;
                }
                if (pair) {
                    for (i = 0; i < kl; i++) {
                        VL[i + ksi * ldvl] = ZERO;
                    }
                }
            }

            if (rightv) {
                /* Compute right eigenvector */
                slaein(1, noinit_flag, kr + 1, H, ldh, wkr, wki,
                       &VR[ksr * ldvr], &VR[ksi * ldvr],
                       work, ldwork, &work[n * n + n], eps3, smlnum, bignum,
                       &iinfo);
                if (iinfo > 0) {
                    if (pair) {
                        *info += 2;
                    } else {
                        (*info)++;
                    }
                    ifailr[ksr] = k;
                    ifailr[ksi] = k;
                } else {
                    ifailr[ksr] = -1;
                    ifailr[ksi] = -1;
                }
                for (i = kr + 1; i < n; i++) {
                    VR[i + ksr * ldvr] = ZERO;
                }
                if (pair) {
                    for (i = kr + 1; i < n; i++) {
                        VR[i + ksi * ldvr] = ZERO;
                    }
                }
            }

            if (pair) {
                ksr += 2;
            } else {
                ksr++;
            }
        }
    }
}
