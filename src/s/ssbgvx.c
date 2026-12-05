/**
 * @file ssbgvx.c
 * @brief SSBGVX computes selected eigenvalues, and optionally, eigenvectors
 *        of a real generalized symmetric-definite banded eigenproblem.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SSBGVX computes selected eigenvalues, and optionally, eigenvectors
 * of a real generalized symmetric-definite banded eigenproblem, of
 * the form A*x=(lambda)*B*x. Here A and B are assumed to be symmetric
 * and banded, and B is also positive definite. Eigenvalues and
 * eigenvectors can be selected by specifying either all eigenvalues,
 * a range of values or a range of indices for the desired eigenvalues.
 *
 * @param[in]     jobz
 *                       - `'N'`: Compute eigenvalues only;
 *                       - `'V'`: Compute eigenvalues and eigenvectors.
 * @param[in]     range
 *                       - `'A'`: all eigenvalues will be found.
 *                       - `'V'`: all eigenvalues in the half-open interval (`vl`,`vu`]
 *                         will be found.
 *                       - `'I'`: the `il`-th through `iu`-th eigenvalues will be found.
 * @param[in]     uplo
 *                       - `'U'`: Upper triangles of A and B are stored;
 *                       - `'L'`: Lower triangles of A and B are stored.
 * @param[in]     n      The order of the matrices A and B. `n>=0`.
 * @param[in]     ka     The number of superdiagonals of the matrix A if `uplo='U'`,
 *                       or the number of subdiagonals if `uplo='L'`. `ka>=0`.
 * @param[in]     kb     The number of superdiagonals of the matrix B if `uplo='U'`,
 *                       or the number of subdiagonals if `uplo='L'`. `ka>=kb>=0`.
 * @param[in,out] AB     Array of dimension (`ldab`, `n`).
 *                       On entry, the upper or lower triangle of the symmetric band
 *                       matrix A, stored in the first `ka+1` rows of the array. The
 *                       j-th column of A is stored in the j-th column of the array `AB`
 *                       as follows:
 *                       if `uplo='U'`, `AB[ka+i-j + j*ldab] = A(i,j)` for
 *                       `max(0,j-ka)<=i<=j`;
 *                       if `uplo='L'`, `AB[i-j + j*ldab] = A(i,j)` for
 *                       `j<=i<=min(n-1,j+ka)`.
 *                       On exit, the contents of `AB` are destroyed.
 * @param[in]     ldab   The leading dimension of the array `AB`. `ldab>=ka+1`.
 * @param[in,out] BB     Array of dimension (`ldbb`, `n`).
 *                       On entry, the upper or lower triangle of the symmetric band
 *                       matrix B, stored in the first `kb+1` rows of the array. The
 *                       j-th column of B is stored in the j-th column of the array `BB`
 *                       as follows:
 *                       if `uplo='U'`, `BB[kb+i-j + j*ldbb] = B(i,j)` for
 *                       `max(0,j-kb)<=i<=j`;
 *                       if `uplo='L'`, `BB[i-j + j*ldbb] = B(i,j)` for
 *                       `j<=i<=min(n-1,j+kb)`.
 *                       On exit, the factor S from the split Cholesky factorization
 *                       `B = S**T*S`, as returned by SPBSTF.
 * @param[in]     ldbb   The leading dimension of the array `BB`. `ldbb>=kb+1`.
 * @param[out]    Q      Array of dimension (`ldq`, `n`).
 *                       If `jobz='V'`, the `n`-by-`n` matrix used in the reduction of
 *                       A*x = (lambda)*B*x to standard form, i.e. C*x = (lambda)*x,
 *                       and consequently C to tridiagonal form.
 *                       If `jobz='N'`, the array `Q` is not referenced.
 * @param[in]     ldq    The leading dimension of the array `Q`. If `jobz='N'`,
 *                       `ldq>=1`. If `jobz='V'`, `ldq>=max(1,n)`.
 * @param[in]     vl     If `range='V'`, the lower bound of the interval to
 *                       be searched for eigenvalues. `vl<vu`.
 *                       Not referenced if `range='A'` or `'I'`.
 * @param[in]     vu     If `range='V'`, the upper bound of the interval to
 *                       be searched for eigenvalues. `vl<vu`.
 *                       Not referenced if `range='A'` or `'I'`.
 * @param[in]     il     If `range='I'`, the index of the
 *                       smallest eigenvalue to be returned.
 *                       `0<=il<=iu<=n-1`, if `n>0`; `il=0` and `iu=-1` if `n=0`.
 *                       Not referenced if `range='A'` or `'V'`.
 * @param[in]     iu     If `range='I'`, the index of the
 *                       largest eigenvalue to be returned.
 *                       `0<=il<=iu<=n-1`, if `n>0`; `il=0` and `iu=-1` if `n=0`.
 *                       Not referenced if `range='A'` or `'V'`.
 * @param[in]     abstol The absolute error tolerance for the eigenvalues.
 *                       An approximate eigenvalue is accepted as converged
 *                       when it is determined to lie in an interval [a,b]
 *                       of width less than or equal to `abstol + EPS*max(|a|,|b|)`,
 *                       where EPS is the machine precision. If `abstol` is less than
 *                       or equal to zero, then `EPS*|T|` will be used in its place,
 *                       where `|T|` is the 1-norm of the tridiagonal matrix obtained
 *                       by reducing A to tridiagonal form.
 *                       Eigenvalues will be computed most accurately when `abstol` is
 *                       set to twice the underflow threshold `2*SLAMCH('S')`, not zero.
 *                       If this routine returns with `info>0`, indicating that some
 *                       eigenvectors did not converge, try setting `abstol` to
 *                       `2*SLAMCH('S')`.
 * @param[out]    m      The total number of eigenvalues found. `0<=m<=n`.
 *                       If `range='A'`, `m=n`, and if `range='I'`, `m=iu-il+1`.
 * @param[out]    W      Array of dimension (`n`).
 *                       If `info=0`, the eigenvalues in ascending order.
 * @param[out]    Z      Array of dimension (`ldz`, `n`).
 *                       If `jobz='V'`, then if `info=0`, `Z` contains the matrix Z of
 *                       eigenvectors, with column `i` of `Z` holding the
 *                       eigenvector associated with `W[i]`. The eigenvectors are
 *                       normalized so `Z**T*B*Z = I`.
 *                       If `jobz='N'`, then `Z` is not referenced.
 * @param[in]     ldz    The leading dimension of the array `Z`. `ldz>=1`, and if
 *                       `jobz='V'`, `ldz>=max(1,n)`.
 * @param[out]    work   Array of dimension (`7*n`).
 * @param[out]    iwork  Array of dimension (`5*n`).
 * @param[out]    ifail  Array of dimension (`m`).
 *                       If `jobz='V'`, then if `info=0`, the first `m` elements of
 *                       `ifail` are -1. If `info>0`, then `ifail` contains the
 *                       indices of the eigenvalues that failed to converge.
 *                       If `jobz='N'`, then `ifail` is not referenced.
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 *                       - `info<=n`: if `info=i`, then i eigenvectors failed to converge
 *                         in SSTEIN; their indices are stored in `ifail`.
 *                       - `n+1<=info<=2*n`: if `info=n+i`, for `1<=i<=n`, then SPBSTF
 *                         returned an error code; the leading principal minor
 *                         of order i of B is not positive. No eigenvalues or
 *                         eigenvectors were computed.
 *                       - `info>2*n`: if `info=2*n+i`, then SSTEBZ returned
 *                         `info=i`; see SSTEBZ for details.
 */
void ssbgvx(
    const char* jobz,
    const char* range,
    const char* uplo,
    const INT n,
    const INT ka,
    const INT kb,
    f32* restrict AB,
    const INT ldab,
    f32* restrict BB,
    const INT ldbb,
    f32* restrict Q,
    const INT ldq,
    const f32 vl,
    const f32 vu,
    const INT il,
    const INT iu,
    const f32 abstol,
    INT* m,
    f32* restrict W,
    f32* restrict Z,
    const INT ldz,
    f32* restrict work,
    INT* restrict iwork,
    INT* restrict ifail,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT alleig, indeig, test, upper, valeig, wantz;
    INT i, iinfo, indd, inde, indee, indisp, indiwo, indwrk, itmp1, j, jj, nsplit;
    f32 tmp1;
    char order, vect;

    wantz = (jobz[0] == 'V' || jobz[0] == 'v');
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    alleig = (range[0] == 'A' || range[0] == 'a');
    valeig = (range[0] == 'V' || range[0] == 'v');
    indeig = (range[0] == 'I' || range[0] == 'i');

    *info = 0;
    if (!wantz && !(jobz[0] == 'N' || jobz[0] == 'n')) {
        *info = -1;
    } else if (!alleig && !valeig && !indeig) {
        *info = -2;
    } else if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (ka < 0) {
        *info = -5;
    } else if (kb < 0 || kb > ka) {
        *info = -6;
    } else if (ldab < ka + 1) {
        *info = -8;
    } else if (ldbb < kb + 1) {
        *info = -10;
    } else if (ldq < 1 || (wantz && ldq < n)) {
        *info = -12;
    } else {
        if (valeig) {
            if (n > 0 && vu <= vl)
                *info = -14;
        } else if (indeig) {
            if (il < 0 || il > ((0 > n - 1) ? 0 : n - 1)) {
                *info = -15;
            } else if (iu < ((n - 1 < il) ? n - 1 : il) || iu > n - 1) {
                *info = -16;
            }
        }
    }
    if (*info == 0) {
        if (ldz < 1 || (wantz && ldz < n)) {
            *info = -21;
        }
    }

    if (*info != 0) {
        xerbla("SSBGVX", -(*info));
        return;
    }

    *m = 0;
    if (n == 0)
        return;

    // Form a split Cholesky factorization of B
    spbstf(uplo, n, kb, BB, ldbb, info);
    if (*info != 0) {
        *info = n + *info;
        return;
    }

    // Transform problem to standard eigenvalue problem
    ssbgst(jobz, uplo, n, ka, kb, AB, ldab, BB, ldbb, Q, ldq, work, &iinfo);

    // Reduce symmetric band matrix to tridiagonal form
    indd = 0;
    inde = indd + n;
    indwrk = inde + n;
    if (wantz) {
        vect = 'U';
    } else {
        vect = 'N';
    }
    ssbtrd(&vect, uplo, n, ka, AB, ldab, &work[indd], &work[inde], Q, ldq, &work[indwrk], &iinfo);

    // If all eigenvalues are desired and abstol <= 0, then call ssterf or ssteqr.
    // If this fails for some eigenvalue, then try sstebz.
    test = 0;
    if (indeig) {
        if (il == 0 && iu == n - 1) {
            test = 1;
        }
    }
    if ((alleig || test) && (abstol <= ZERO)) {
        cblas_scopy(n, &work[indd], 1, W, 1);
        indee = indwrk + 2 * n;
        cblas_scopy(n - 1, &work[inde], 1, &work[indee], 1);
        if (!wantz) {
            ssterf(n, W, &work[indee], info);
        } else {
            slacpy("A", n, n, Q, ldq, Z, ldz);
            ssteqr(jobz, n, W, &work[indee], Z, ldz, &work[indwrk], info);
            if (*info == 0) {
                for (i = 0; i < n; i++) {
                    ifail[i] = -1;
                }
            }
        }
        if (*info == 0) {
            *m = n;
            goto L30;
        }
        *info = 0;
    }

    // Otherwise, call sstebz and, if eigenvectors are desired, call sstein.
    if (wantz) {
        order = 'B';
    } else {
        order = 'E';
    }
    indisp = n;
    indiwo = indisp + n;
    sstebz(range, &order, n, vl, vu, il, iu, abstol,
           &work[indd], &work[inde], m, &nsplit, W,
           &iwork[0], &iwork[indisp], &work[indwrk], &iwork[indiwo], &iinfo);
    if (iinfo != 0) {
        *info = 2 * n + iinfo;
        if (iinfo != 1)
            goto L30;
    }

    if (wantz) {
        sstein(n, &work[indd], &work[inde], *m, W,
               &iwork[0], &iwork[indisp], Z, ldz,
               &work[indwrk], &iwork[indiwo], ifail, &iinfo);
        if (iinfo != 0 && *info == 0)
            *info = iinfo;

        // Apply transformation matrix used in reduction to tridiagonal form
        for (j = 0; j < *m; j++) {
            cblas_scopy(n, &Z[j * ldz], 1, work, 1);
            cblas_sgemv(CblasColMajor, CblasNoTrans, n, n, ONE, Q, ldq,
                        work, 1, ZERO, &Z[j * ldz], 1);
        }
    }

L30:
    // If eigenvalues are not in order, then sort them, along with eigenvectors.
    if (wantz) {
        for (j = 0; j < *m - 1; j++) {
            i = -1;
            tmp1 = W[j];
            for (jj = j + 1; jj < *m; jj++) {
                if (W[jj] < tmp1) {
                    i = jj;
                    tmp1 = W[jj];
                }
            }

            if (i >= 0) {
                itmp1 = iwork[i];
                W[i] = W[j];
                iwork[i] = iwork[j];
                W[j] = tmp1;
                iwork[j] = itmp1;
                cblas_sswap(n, &Z[i * ldz], 1, &Z[j * ldz], 1);
                if (*info != 0) {
                    itmp1 = ifail[i];
                    ifail[i] = ifail[j];
                    ifail[j] = itmp1;
                }
            }
        }
    }
}
