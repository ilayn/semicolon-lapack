/**
 * @file zhbgst.c
 * @brief ZHBGST reduces a Hermitian-definite banded generalized eigenproblem to standard form.
 */

#include "semicolon_cblas.h"
#include <complex.h>
#include "semicolon_lapack_complex_double.h"

/**
 * ZHBGST reduces a complex Hermitian-definite banded generalized
 * eigenproblem A*x = lambda*B*x to standard form C*y = lambda*y,
 * such that C has the same bandwidth as A.
 *
 * B must have been previously factorized as S**H*S by ZPBSTF, using a
 * split Cholesky factorization. A is overwritten by C = X**H*A*X, where
 * X = S**(-1)*Q and Q is a unitary matrix chosen to preserve the
 * bandwidth of A.
 *
 * @param[in]     vect
 *                       - `'N'`: do not form the transformation matrix X;
 *                       - `'V'`: form X.
 * @param[in]     uplo
 *                       - `'U'`: Upper triangle of A is stored;
 *                       - `'L'`: Lower triangle of A is stored.
 * @param[in]     n      The order of the matrices A and B. `n>=0`.
 * @param[in]     ka     The number of superdiagonals of the matrix A if `uplo='U'`,
 *                       or the number of subdiagonals if `uplo='L'`. `ka>=0`.
 * @param[in]     kb     The number of superdiagonals of the matrix B if `uplo='U'`,
 *                       or the number of subdiagonals if `uplo='L'`. `ka>=kb>=0`.
 * @param[in,out] AB     Array of dimension (`ldab`, `n`).
 *                       On entry, the upper or lower triangle of the Hermitian band
 *                       matrix A, stored in the first `ka+1` rows of the array. The
 *                       j-th column of A is stored in the j-th column of the array `AB`
 *                       as follows:
 *                       if `uplo='U'`, `AB[ka+i-j + j*ldab] = A(i,j)` for
 *                       `max(0,j-ka)<=i<=j`;
 *                       if `uplo='L'`, `AB[i-j + j*ldab] = A(i,j)` for
 *                       `j<=i<=min(n-1,j+ka)`.
 *                       On exit, the transformed matrix X**H*A*X, stored in the same
 *                       format as A.
 * @param[in]     ldab   The leading dimension of the array `AB`. `ldab>=ka+1`.
 * @param[in]     BB     Array of dimension (`ldbb`, `n`).
 *                       The banded factor S from the split Cholesky factorization of
 *                       B, as returned by ZPBSTF, stored in the first `kb+1` rows of
 *                       the array.
 * @param[in]     ldbb   The leading dimension of the array `BB`. `ldbb>=kb+1`.
 * @param[out]    X      Array of dimension (`ldx`, `n`).
 *                       If `vect='V'`, the `n`-by-`n` matrix X.
 *                       If `vect='N'`, the array `X` is not referenced.
 * @param[in]     ldx    The leading dimension of the array `X`.
 *                       `ldx>=max(1,n)` if `vect='V'`; `ldx>=1` otherwise.
 * @param[out]    work   Array of dimension (`n`).
 * @param[out]    rwork  Array of dimension (`n`).
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 */
void zhbgst(
    const char* vect,
    const char* uplo,
    const INT n,
    const INT ka,
    const INT kb,
    c128* restrict AB,
    const INT ldab,
    const c128* restrict BB,
    const INT ldbb,
    c128* restrict X,
    const INT ldx,
    c128* restrict work,
    f64* restrict rwork,
    INT* info)
{
    const c128 CZERO = CMPLX(0.0, 0.0);
    const c128 CONE = CMPLX(1.0, 0.0);
    const c128 NEG_CONE = CMPLX(-1.0, 0.0);
    const f64 ONE = 1.0;

    INT update, upper, wantx;
    INT i, i0, i1, i2, inca, j, j1, j1t, j2, j2t, k, ka1, kbt, l, m, nr, nrt, nx;
    f64 bii;
    c128 ra, ra1 = CZERO, t;

    *info = 0;
    wantx = (vect[0] == 'V' || vect[0] == 'v');
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    ka1 = ka + 1;

    if (!wantx && !(vect[0] == 'N' || vect[0] == 'n')) {
        *info = -1;
    } else if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (ka < 0) {
        *info = -4;
    } else if (kb < 0 || kb > ka) {
        *info = -5;
    } else if (ldab < ka + 1) {
        *info = -7;
    } else if (ldbb < kb + 1) {
        *info = -9;
    } else if (ldx < 1 || (wantx && ldx < (1 > n ? 1 : n))) {
        *info = -11;
    }
    if (*info != 0) {
        xerbla("ZHBGST", -(*info));
        return;
    }

    if (n == 0)
        return;

    inca = ldab * ka1;

    if (wantx)
        zlaset("Full", n, n, CZERO, CONE, X, ldx);

    m = (n + kb) / 2;

    /*
     * **************************** Phase 1 *****************************
     *
     * The logical structure of this phase is:
     *
     * UPDATE = .TRUE.
     * DO I = N, M + 1, -1
     *    use S(i) to update A and create a new bulge
     *    apply rotations to push all bulges KA positions downward
     * END DO
     * UPDATE = .FALSE.
     * DO I = M + KA + 1, N - 1
     *    apply rotations to push all bulges KA positions downward
     * END DO
     *
     * To avoid duplicating code, the two loops are merged.
     */
    update = 1;
    i = n;

    while (1) {
    if (update) {
        i = i - 1;
        kbt = (kb < i) ? kb : i;
        i0 = i - 1;
        i1 = (n - 1 < i + ka) ? (n - 1) : (i + ka);
        i2 = i - kbt + ka1;
        if (i < m) {
            update = 0;
            i = i + 1;
            i0 = m - 1;
            if (ka == 0)
                break;
            continue;
        }
    } else {
        i = i + ka;
        if (i > n - 2)
            break;
    }

    if (upper) {
        /*
         * Transform A, working with the upper triangle
         */
        if (update) {
            /*
             * Form inv(S(i))**H * A * inv(S(i))
             */
            bii = creal(BB[kb + i * ldbb]);
            AB[ka + i * ldab] = CMPLX(creal(AB[ka + i * ldab]) / bii / bii, 0.0);
            for (j = i + 1; j <= i1; j++) {
                AB[i - j + ka + j * ldab] = AB[i - j + ka + j * ldab] / bii;
            }
            INT jmax = (0 > i - ka) ? 0 : (i - ka);
            for (j = jmax; j <= i - 1; j++) {
                AB[j - i + ka + i * ldab] = AB[j - i + ka + i * ldab] / bii;
            }
            for (k = i - kbt; k <= i - 1; k++) {
                for (j = i - kbt; j <= k; j++) {
                    AB[j - k + ka + k * ldab] = AB[j - k + ka + k * ldab]
                        - BB[j - i + kb + i * ldbb] * conj(AB[k - i + ka + i * ldab])
                        - conj(BB[k - i + kb + i * ldbb]) * AB[j - i + ka + i * ldab]
                        + creal(AB[ka + i * ldab]) * BB[j - i + kb + i * ldbb]
                          * conj(BB[k - i + kb + i * ldbb]);
                }
                jmax = (0 > i - ka) ? 0 : (i - ka);
                for (j = jmax; j <= i - kbt - 1; j++) {
                    AB[j - k + ka + k * ldab] = AB[j - k + ka + k * ldab]
                        - conj(BB[k - i + kb + i * ldbb]) * AB[j - i + ka + i * ldab];
                }
            }
            for (j = i; j <= i1; j++) {
                INT kmax = (j - ka > i - kbt) ? (j - ka) : (i - kbt);
                for (k = kmax; k <= i - 1; k++) {
                    AB[k - j + ka + j * ldab] = AB[k - j + ka + j * ldab]
                        - BB[k - i + kb + i * ldbb] * AB[i - j + ka + j * ldab];
                }
            }

            if (wantx) {
                cblas_zdscal(n - m, ONE / bii, &X[m + i * ldx], 1);
                if (kbt > 0)
                    cblas_zgerc(CblasColMajor, n - m, kbt, &NEG_CONE, &X[m + i * ldx], 1,
                                &BB[kb - kbt + i * ldbb], 1, &X[m + (i - kbt) * ldx], ldx);
            }

            ra1 = AB[i - i1 + ka + i1 * ldab];
        }

        for (k = 1; k <= kb - 1; k++) {
            if (update) {
                if (i - k + ka < n - 1 && i - k > 0) {
                    zlartg(AB[k + (i - k + ka) * ldab], ra1,
                           &rwork[i - k + ka - m], &work[i - k + ka - m], &ra);

                    t = -BB[kb - k + i * ldbb] * ra1;
                    work[i - k] = rwork[i - k + ka - m] * t
                        - conj(work[i - k + ka - m]) * AB[0 + (i - k + ka) * ldab];
                    AB[0 + (i - k + ka) * ldab] = work[i - k + ka - m] * t
                        + rwork[i - k + ka - m] * AB[0 + (i - k + ka) * ldab];
                    ra1 = ra;
                }
            }
            j2 = i - k - 1 + ((1 > k - i0 + 1) ? 1 : (k - i0 + 1)) * ka1;
            nr = (n - j2 - 1 + ka) / ka1;
            j1 = j2 + (nr - 1) * ka1;
            if (update) {
                j2t = (j2 > i + 2 * ka - k + 1) ? j2 : (i + 2 * ka - k + 1);
            } else {
                j2t = j2;
            }
            nrt = (n - j2t - 1 + ka) / ka1;
            for (j = j2t; j <= j1; j += ka1) {
                work[j - m] = work[j - m] * AB[0 + (j + 1) * ldab];
                AB[0 + (j + 1) * ldab] = rwork[j - m] * AB[0 + (j + 1) * ldab];
            }

            if (nrt > 0)
                zlargv(nrt, &AB[0 + j2t * ldab], inca, &work[j2t - m], ka1,
                       &rwork[j2t - m], ka1);
            if (nr > 0) {
                for (l = 1; l <= ka - 1; l++) {
                    zlartv(nr, &AB[ka1 - l - 1 + j2 * ldab], inca,
                           &AB[ka - l - 1 + (j2 + 1) * ldab], inca,
                           &rwork[j2 - m], &work[j2 - m], ka1);
                }

                zlar2v(nr, &AB[ka + j2 * ldab], &AB[ka + (j2 + 1) * ldab],
                       &AB[ka - 1 + (j2 + 1) * ldab], inca,
                       &rwork[j2 - m], &work[j2 - m], ka1);

                zlacgv(nr, &work[j2 - m], ka1);
            }

            for (l = ka - 1; l >= kb - k + 1; l--) {
                nrt = (n - j2 - 1 + l) / ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[l - 1 + (j2 + ka1 - l) * ldab], inca,
                           &AB[l + (j2 + ka1 - l) * ldab], inca,
                           &rwork[j2 - m], &work[j2 - m], ka1);
            }

            if (wantx) {
                for (j = j2; j <= j1; j += ka1) {
                    zrot(n - m, &X[m + j * ldx], 1, &X[m + (j + 1) * ldx], 1,
                         rwork[j - m], conj(work[j - m]));
                }
            }
        }

        if (update) {
            if (i2 < n && kbt > 0) {
                work[i - kbt] = -BB[kb - kbt + i * ldbb] * ra1;
            }
        }

        for (k = kb; k >= 1; k--) {
            if (update) {
                j2 = i - k - 1 + ((2 > k - i0) ? 2 : (k - i0)) * ka1;
            } else {
                j2 = i - k - 1 + ((1 > k - i0) ? 1 : (k - i0)) * ka1;
            }

            for (l = kb - k; l >= 1; l--) {
                nrt = (n - j2 - 1 + ka + l) / ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[l - 1 + (j2 - l + 1) * ldab], inca,
                           &AB[l + (j2 - l + 1) * ldab], inca,
                           &rwork[j2 - ka], &work[j2 - ka], ka1);
            }
            nr = (n - j2 - 1 + ka) / ka1;
            j1 = j2 + (nr - 1) * ka1;
            for (j = j1; j >= j2; j -= ka1) {
                work[j] = work[j - ka];
                rwork[j] = rwork[j - ka];
            }
            for (j = j2; j <= j1; j += ka1) {
                work[j] = work[j] * AB[0 + (j + 1) * ldab];
                AB[0 + (j + 1) * ldab] = rwork[j] * AB[0 + (j + 1) * ldab];
            }
            if (update) {
                if (i - k < n - ka - 1 && k <= kbt)
                    work[i - k + ka] = work[i - k];
            }
        }

        for (k = kb; k >= 1; k--) {
            j2 = i - k - 1 + ((1 > k - i0) ? 1 : (k - i0)) * ka1;
            nr = (n - j2 - 1 + ka) / ka1;
            j1 = j2 + (nr - 1) * ka1;
            if (nr > 0) {
                zlargv(nr, &AB[0 + j2 * ldab], inca, &work[j2], ka1, &rwork[j2], ka1);

                for (l = 1; l <= ka - 1; l++) {
                    zlartv(nr, &AB[ka1 - l - 1 + j2 * ldab], inca,
                           &AB[ka - l - 1 + (j2 + 1) * ldab], inca,
                           &rwork[j2], &work[j2], ka1);
                }

                zlar2v(nr, &AB[ka + j2 * ldab], &AB[ka + (j2 + 1) * ldab],
                       &AB[ka - 1 + (j2 + 1) * ldab], inca,
                       &rwork[j2], &work[j2], ka1);

                zlacgv(nr, &work[j2], ka1);
            }

            for (l = ka - 1; l >= kb - k + 1; l--) {
                nrt = (n - j2 - 1 + l) / ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[l - 1 + (j2 + ka1 - l) * ldab], inca,
                           &AB[l + (j2 + ka1 - l) * ldab], inca,
                           &rwork[j2], &work[j2], ka1);
            }

            if (wantx) {
                for (j = j2; j <= j1; j += ka1) {
                    zrot(n - m, &X[m + j * ldx], 1, &X[m + (j + 1) * ldx], 1,
                         rwork[j], conj(work[j]));
                }
            }
        }

        for (k = 1; k <= kb - 1; k++) {
            j2 = i - k - 1 + ((1 > k - i0 + 1) ? 1 : (k - i0 + 1)) * ka1;

            for (l = kb - k; l >= 1; l--) {
                nrt = (n - j2 - 1 + l) / ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[l - 1 + (j2 + ka1 - l) * ldab], inca,
                           &AB[l + (j2 + ka1 - l) * ldab], inca,
                           &rwork[j2 - m], &work[j2 - m], ka1);
            }
        }

        if (kb > 1) {
            for (j = n - 2; j >= i - kb + 2 * ka + 1; j--) {
                rwork[j - m] = rwork[j - ka - m];
                work[j - m] = work[j - ka - m];
            }
        }

    } else {
        /*
         * Transform A, working with the lower triangle
         */
        if (update) {
            /*
             * Form inv(S(i))**H * A * inv(S(i))
             */
            bii = creal(BB[0 + i * ldbb]);
            AB[0 + i * ldab] = CMPLX(creal(AB[0 + i * ldab]) / bii / bii, 0.0);
            for (j = i + 1; j <= i1; j++) {
                AB[j - i + i * ldab] = AB[j - i + i * ldab] / bii;
            }
            INT jmax = (0 > i - ka) ? 0 : (i - ka);
            for (j = jmax; j <= i - 1; j++) {
                AB[i - j + j * ldab] = AB[i - j + j * ldab] / bii;
            }
            for (k = i - kbt; k <= i - 1; k++) {
                for (j = i - kbt; j <= k; j++) {
                    AB[k - j + j * ldab] = AB[k - j + j * ldab]
                        - BB[i - j + j * ldbb] * conj(AB[i - k + k * ldab])
                        - conj(BB[i - k + k * ldbb]) * AB[i - j + j * ldab]
                        + creal(AB[0 + i * ldab]) * BB[i - j + j * ldbb]
                          * conj(BB[i - k + k * ldbb]);
                }
                jmax = (0 > i - ka) ? 0 : (i - ka);
                for (j = jmax; j <= i - kbt - 1; j++) {
                    AB[k - j + j * ldab] = AB[k - j + j * ldab]
                        - conj(BB[i - k + k * ldbb]) * AB[i - j + j * ldab];
                }
            }
            for (j = i; j <= i1; j++) {
                INT kmax = (j - ka > i - kbt) ? (j - ka) : (i - kbt);
                for (k = kmax; k <= i - 1; k++) {
                    AB[j - k + k * ldab] = AB[j - k + k * ldab]
                        - BB[i - k + k * ldbb] * AB[j - i + i * ldab];
                }
            }

            if (wantx) {
                cblas_zdscal(n - m, ONE / bii, &X[m + i * ldx], 1);
                if (kbt > 0)
                    cblas_zgeru(CblasColMajor, n - m, kbt, &NEG_CONE, &X[m + i * ldx], 1,
                                &BB[kbt + (i - kbt) * ldbb], ldbb - 1, &X[m + (i - kbt) * ldx], ldx);
            }

            ra1 = AB[i1 - i + i * ldab];
        }

        for (k = 1; k <= kb - 1; k++) {
            if (update) {
                if (i - k + ka < n - 1 && i - k > 0) {
                    zlartg(AB[ka1 - k - 1 + i * ldab], ra1,
                           &rwork[i - k + ka - m], &work[i - k + ka - m], &ra);

                    t = -BB[k + (i - k) * ldbb] * ra1;
                    work[i - k] = rwork[i - k + ka - m] * t
                        - conj(work[i - k + ka - m]) * AB[ka + (i - k) * ldab];
                    AB[ka + (i - k) * ldab] = work[i - k + ka - m] * t
                        + rwork[i - k + ka - m] * AB[ka + (i - k) * ldab];
                    ra1 = ra;
                }
            }
            j2 = i - k - 1 + ((1 > k - i0 + 1) ? 1 : (k - i0 + 1)) * ka1;
            nr = (n - j2 - 1 + ka) / ka1;
            j1 = j2 + (nr - 1) * ka1;
            if (update) {
                j2t = (j2 > i + 2 * ka - k + 1) ? j2 : (i + 2 * ka - k + 1);
            } else {
                j2t = j2;
            }
            nrt = (n - j2t - 1 + ka) / ka1;
            for (j = j2t; j <= j1; j += ka1) {
                work[j - m] = work[j - m] * AB[ka + (j - ka + 1) * ldab];
                AB[ka + (j - ka + 1) * ldab] = rwork[j - m] * AB[ka + (j - ka + 1) * ldab];
            }

            if (nrt > 0)
                zlargv(nrt, &AB[ka + (j2t - ka) * ldab], inca, &work[j2t - m], ka1,
                       &rwork[j2t - m], ka1);
            if (nr > 0) {
                for (l = 1; l <= ka - 1; l++) {
                    zlartv(nr, &AB[l + (j2 - l) * ldab], inca,
                           &AB[l + 1 + (j2 - l) * ldab], inca,
                           &rwork[j2 - m], &work[j2 - m], ka1);
                }

                zlar2v(nr, &AB[0 + j2 * ldab], &AB[0 + (j2 + 1) * ldab],
                       &AB[1 + j2 * ldab], inca,
                       &rwork[j2 - m], &work[j2 - m], ka1);

                zlacgv(nr, &work[j2 - m], ka1);
            }

            for (l = ka - 1; l >= kb - k + 1; l--) {
                nrt = (n - j2 - 1 + l) / ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[ka1 - l + j2 * ldab], inca,
                           &AB[ka - l + (j2 + 1) * ldab], inca,
                           &rwork[j2 - m], &work[j2 - m], ka1);
            }

            if (wantx) {
                for (j = j2; j <= j1; j += ka1) {
                    zrot(n - m, &X[m + j * ldx], 1, &X[m + (j + 1) * ldx], 1,
                         rwork[j - m], work[j - m]);
                }
            }
        }

        if (update) {
            if (i2 < n && kbt > 0) {
                work[i - kbt] = -BB[kbt + (i - kbt) * ldbb] * ra1;
            }
        }

        for (k = kb; k >= 1; k--) {
            if (update) {
                j2 = i - k - 1 + ((2 > k - i0) ? 2 : (k - i0)) * ka1;
            } else {
                j2 = i - k - 1 + ((1 > k - i0) ? 1 : (k - i0)) * ka1;
            }

            for (l = kb - k; l >= 1; l--) {
                nrt = (n - j2 - 1 + ka + l) / ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[ka1 - l + (j2 - ka) * ldab], inca,
                           &AB[ka - l + (j2 - ka + 1) * ldab], inca,
                           &rwork[j2 - ka], &work[j2 - ka], ka1);
            }
            nr = (n - j2 - 1 + ka) / ka1;
            j1 = j2 + (nr - 1) * ka1;
            for (j = j1; j >= j2; j -= ka1) {
                work[j] = work[j - ka];
                rwork[j] = rwork[j - ka];
            }
            for (j = j2; j <= j1; j += ka1) {
                work[j] = work[j] * AB[ka + (j - ka + 1) * ldab];
                AB[ka + (j - ka + 1) * ldab] = rwork[j] * AB[ka + (j - ka + 1) * ldab];
            }
            if (update) {
                if (i - k < n - ka - 1 && k <= kbt)
                    work[i - k + ka] = work[i - k];
            }
        }

        for (k = kb; k >= 1; k--) {
            j2 = i - k - 1 + ((1 > k - i0) ? 1 : (k - i0)) * ka1;
            nr = (n - j2 - 1 + ka) / ka1;
            j1 = j2 + (nr - 1) * ka1;
            if (nr > 0) {
                zlargv(nr, &AB[ka + (j2 - ka) * ldab], inca, &work[j2], ka1, &rwork[j2], ka1);

                for (l = 1; l <= ka - 1; l++) {
                    zlartv(nr, &AB[l + (j2 - l) * ldab], inca,
                           &AB[l + 1 + (j2 - l) * ldab], inca,
                           &rwork[j2], &work[j2], ka1);
                }

                zlar2v(nr, &AB[0 + j2 * ldab], &AB[0 + (j2 + 1) * ldab],
                       &AB[1 + j2 * ldab], inca,
                       &rwork[j2], &work[j2], ka1);

                zlacgv(nr, &work[j2], ka1);
            }

            for (l = ka - 1; l >= kb - k + 1; l--) {
                nrt = (n - j2 - 1 + l) / ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[ka1 - l + j2 * ldab], inca,
                           &AB[ka - l + (j2 + 1) * ldab], inca,
                           &rwork[j2], &work[j2], ka1);
            }

            if (wantx) {
                for (j = j2; j <= j1; j += ka1) {
                    zrot(n - m, &X[m + j * ldx], 1, &X[m + (j + 1) * ldx], 1,
                         rwork[j], work[j]);
                }
            }
        }

        for (k = 1; k <= kb - 1; k++) {
            j2 = i - k - 1 + ((1 > k - i0 + 1) ? 1 : (k - i0 + 1)) * ka1;

            for (l = kb - k; l >= 1; l--) {
                nrt = (n - j2 - 1 + l) / ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[ka1 - l + j2 * ldab], inca,
                           &AB[ka - l + (j2 + 1) * ldab], inca,
                           &rwork[j2 - m], &work[j2 - m], ka1);
            }
        }

        if (kb > 1) {
            for (j = n - 2; j >= i - kb + 2 * ka + 1; j--) {
                rwork[j - m] = rwork[j - ka - m];
                work[j - m] = work[j - ka - m];
            }
        }
    }

    }

    /*
     * **************************** Phase 2 *****************************
     *
     * The logical structure of this phase is:
     *
     * UPDATE = .TRUE.
     * DO I = 1, M
     *    use S(i) to update A and create a new bulge
     *    apply rotations to push all bulges KA positions upward
     * END DO
     * UPDATE = .FALSE.
     * DO I = M - KA - 1, 2, -1
     *    apply rotations to push all bulges KA positions upward
     * END DO
     *
     * To avoid duplicating code, the two loops are merged.
     */
    update = 1;
    i = -1;

    while (1) {
    if (update) {
        i = i + 1;
        kbt = (kb < m - i - 1) ? kb : (m - i - 1);
        i0 = i + 1;
        i1 = (0 > i - ka) ? 0 : (i - ka);
        i2 = i + kbt - ka1;
        if (i > m - 1) {
            update = 0;
            i = i - 1;
            i0 = m;
            if (ka == 0)
                return;
            continue;
        }
    } else {
        i = i - ka;
        if (i < 1)
            return;
    }

    if (i < m - kbt - 1) {
        nx = m;
    } else {
        nx = n;
    }

    if (upper) {
        /*
         * Transform A, working with the upper triangle
         */
        if (update) {
            /*
             * Form inv(S(i))**H * A * inv(S(i))
             */
            bii = creal(BB[kb + i * ldbb]);
            AB[ka + i * ldab] = CMPLX(creal(AB[ka + i * ldab]) / bii / bii, 0.0);
            for (j = i1; j <= i - 1; j++) {
                AB[j - i + ka + i * ldab] = AB[j - i + ka + i * ldab] / bii;
            }
            INT jmin = (n - 1 < i + ka) ? (n - 1) : (i + ka);
            for (j = i + 1; j <= jmin; j++) {
                AB[i - j + ka + j * ldab] = AB[i - j + ka + j * ldab] / bii;
            }
            for (k = i + 1; k <= i + kbt; k++) {
                for (j = k; j <= i + kbt; j++) {
                    AB[k - j + ka + j * ldab] = AB[k - j + ka + j * ldab]
                        - BB[i - j + kb + j * ldbb] * conj(AB[i - k + ka + k * ldab])
                        - conj(BB[i - k + kb + k * ldbb]) * AB[i - j + ka + j * ldab]
                        + creal(AB[ka + i * ldab]) * BB[i - j + kb + j * ldbb]
                          * conj(BB[i - k + kb + k * ldbb]);
                }
                jmin = (n - 1 < i + ka) ? (n - 1) : (i + ka);
                for (j = i + kbt + 1; j <= jmin; j++) {
                    AB[k - j + ka + j * ldab] = AB[k - j + ka + j * ldab]
                        - conj(BB[i - k + kb + k * ldbb]) * AB[i - j + ka + j * ldab];
                }
            }
            for (j = i1; j <= i; j++) {
                INT kmin = (j + ka < i + kbt) ? (j + ka) : (i + kbt);
                for (k = i + 1; k <= kmin; k++) {
                    AB[j - k + ka + k * ldab] = AB[j - k + ka + k * ldab]
                        - BB[i - k + kb + k * ldbb] * AB[j - i + ka + i * ldab];
                }
            }

            if (wantx) {
                cblas_zdscal(nx, ONE / bii, &X[0 + i * ldx], 1);
                if (kbt > 0)
                    cblas_zgeru(CblasColMajor, nx, kbt, &NEG_CONE, &X[0 + i * ldx], 1,
                                &BB[kb - 1 + (i + 1) * ldbb], ldbb - 1, &X[0 + (i + 1) * ldx], ldx);
            }

            ra1 = AB[i1 - i + ka + i * ldab];
        }

        for (k = 1; k <= kb - 1; k++) {
            if (update) {
                if (i + k - ka1 >= 0 && i + k < m - 1) {
                    zlartg(AB[k + i * ldab], ra1,
                           &rwork[i + k - ka], &work[i + k - ka], &ra);

                    t = -BB[kb - k + (i + k) * ldbb] * ra1;
                    work[m - kb + i + k] = rwork[i + k - ka] * t
                        - conj(work[i + k - ka]) * AB[0 + (i + k) * ldab];
                    AB[0 + (i + k) * ldab] = work[i + k - ka] * t
                        + rwork[i + k - ka] * AB[0 + (i + k) * ldab];
                    ra1 = ra;
                }
            }
            j2 = i + k + 1 - ((1 > k + i0 - m + 2) ? 1 : (k + i0 - m + 2)) * ka1;
            nr = (j2 + ka) / ka1;
            j1 = j2 - (nr - 1) * ka1;
            if (update) {
                j2t = (j2 < i - 2 * ka + k - 1) ? j2 : (i - 2 * ka + k - 1);
            } else {
                j2t = j2;
            }
            nrt = (j2t + ka) / ka1;
            for (j = j1; j <= j2t; j += ka1) {
                work[j] = work[j] * AB[0 + (j + ka - 1) * ldab];
                AB[0 + (j + ka - 1) * ldab] = rwork[j] * AB[0 + (j + ka - 1) * ldab];
            }

            if (nrt > 0)
                zlargv(nrt, &AB[0 + (j1 + ka) * ldab], inca, &work[j1], ka1,
                       &rwork[j1], ka1);
            if (nr > 0) {
                for (l = 1; l <= ka - 1; l++) {
                    zlartv(nr, &AB[ka1 - l - 1 + (j1 + l) * ldab], inca,
                           &AB[ka - l - 1 + (j1 + l) * ldab], inca,
                           &rwork[j1], &work[j1], ka1);
                }

                zlar2v(nr, &AB[ka + j1 * ldab], &AB[ka + (j1 - 1) * ldab],
                       &AB[ka - 1 + j1 * ldab], inca,
                       &rwork[j1], &work[j1], ka1);

                zlacgv(nr, &work[j1], ka1);
            }

            for (l = ka - 1; l >= kb - k + 1; l--) {
                nrt = (j2 + l) / ka1;
                j1t = j2 - (nrt - 1) * ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[l - 1 + j1t * ldab], inca,
                           &AB[l + (j1t - 1) * ldab], inca,
                           &rwork[j1t], &work[j1t], ka1);
            }

            if (wantx) {
                for (j = j1; j <= j2; j += ka1) {
                    zrot(nx, &X[0 + j * ldx], 1, &X[0 + (j - 1) * ldx], 1,
                         rwork[j], work[j]);
                }
            }
        }

        if (update) {
            if (i2 >= 0 && kbt > 0) {
                work[m - kb + i + kbt] = -BB[kb - kbt + (i + kbt) * ldbb] * ra1;
            }
        }

        for (k = kb; k >= 1; k--) {
            if (update) {
                j2 = i + k + 1 - ((2 > k + i0 - m + 1) ? 2 : (k + i0 - m + 1)) * ka1;
            } else {
                j2 = i + k + 1 - ((1 > k + i0 - m + 1) ? 1 : (k + i0 - m + 1)) * ka1;
            }

            for (l = kb - k; l >= 1; l--) {
                nrt = (j2 + ka + l) / ka1;
                j1t = j2 - (nrt - 1) * ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[l - 1 + (j1t + ka) * ldab], inca,
                           &AB[l + (j1t + ka - 1) * ldab], inca,
                           &rwork[m - kb + j1t + ka], &work[m - kb + j1t + ka], ka1);
            }
            nr = (j2 + ka) / ka1;
            j1 = j2 - (nr - 1) * ka1;
            for (j = j1; j <= j2; j += ka1) {
                work[m - kb + j] = work[m - kb + j + ka];
                rwork[m - kb + j] = rwork[m - kb + j + ka];
            }
            for (j = j1; j <= j2; j += ka1) {
                work[m - kb + j] = work[m - kb + j] * AB[0 + (j + ka - 1) * ldab];
                AB[0 + (j + ka - 1) * ldab] = rwork[m - kb + j] * AB[0 + (j + ka - 1) * ldab];
            }
            if (update) {
                if (i + k > ka && k <= kbt)
                    work[m - kb + i + k - ka] = work[m - kb + i + k];
            }
        }

        for (k = kb; k >= 1; k--) {
            j2 = i + k + 1 - ((1 > k + i0 - m + 1) ? 1 : (k + i0 - m + 1)) * ka1;
            nr = (j2 + ka) / ka1;
            j1 = j2 - (nr - 1) * ka1;
            if (nr > 0) {
                zlargv(nr, &AB[0 + (j1 + ka) * ldab], inca, &work[m - kb + j1], ka1,
                       &rwork[m - kb + j1], ka1);

                for (l = 1; l <= ka - 1; l++) {
                    zlartv(nr, &AB[ka1 - l - 1 + (j1 + l) * ldab], inca,
                           &AB[ka - l - 1 + (j1 + l) * ldab], inca,
                           &rwork[m - kb + j1], &work[m - kb + j1], ka1);
                }

                zlar2v(nr, &AB[ka + j1 * ldab], &AB[ka + (j1 - 1) * ldab],
                       &AB[ka - 1 + j1 * ldab], inca,
                       &rwork[m - kb + j1], &work[m - kb + j1], ka1);

                zlacgv(nr, &work[m - kb + j1], ka1);
            }

            for (l = ka - 1; l >= kb - k + 1; l--) {
                nrt = (j2 + l) / ka1;
                j1t = j2 - (nrt - 1) * ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[l - 1 + j1t * ldab], inca,
                           &AB[l + (j1t - 1) * ldab], inca,
                           &rwork[m - kb + j1t], &work[m - kb + j1t], ka1);
            }

            if (wantx) {
                for (j = j1; j <= j2; j += ka1) {
                    zrot(nx, &X[0 + j * ldx], 1, &X[0 + (j - 1) * ldx], 1,
                         rwork[m - kb + j], work[m - kb + j]);
                }
            }
        }

        for (k = 1; k <= kb - 1; k++) {
            j2 = i + k + 1 - ((1 > k + i0 - m + 2) ? 1 : (k + i0 - m + 2)) * ka1;

            for (l = kb - k; l >= 1; l--) {
                nrt = (j2 + l) / ka1;
                j1t = j2 - (nrt - 1) * ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[l - 1 + j1t * ldab], inca,
                           &AB[l + (j1t - 1) * ldab], inca,
                           &rwork[j1t], &work[j1t], ka1);
            }
        }

        if (kb > 1) {
            INT jmin = (i + kb < m - 1) ? (i + kb) : (m - 1);
            for (j = 1; j <= jmin - 2 * ka - 1; j++) {
                rwork[j] = rwork[j + ka];
                work[j] = work[j + ka];
            }
        }

    } else {
        /*
         * Transform A, working with the lower triangle
         */
        if (update) {
            /*
             * Form inv(S(i))**H * A * inv(S(i))
             */
            bii = creal(BB[0 + i * ldbb]);
            AB[0 + i * ldab] = CMPLX(creal(AB[0 + i * ldab]) / bii / bii, 0.0);
            for (j = i1; j <= i - 1; j++) {
                AB[i - j + j * ldab] = AB[i - j + j * ldab] / bii;
            }
            INT jmin = (n - 1 < i + ka) ? (n - 1) : (i + ka);
            for (j = i + 1; j <= jmin; j++) {
                AB[j - i + i * ldab] = AB[j - i + i * ldab] / bii;
            }
            for (k = i + 1; k <= i + kbt; k++) {
                for (j = k; j <= i + kbt; j++) {
                    AB[j - k + k * ldab] = AB[j - k + k * ldab]
                        - BB[j - i + i * ldbb] * conj(AB[k - i + i * ldab])
                        - conj(BB[k - i + i * ldbb]) * AB[j - i + i * ldab]
                        + creal(AB[0 + i * ldab]) * BB[j - i + i * ldbb]
                          * conj(BB[k - i + i * ldbb]);
                }
                jmin = (n - 1 < i + ka) ? (n - 1) : (i + ka);
                for (j = i + kbt + 1; j <= jmin; j++) {
                    AB[j - k + k * ldab] = AB[j - k + k * ldab]
                        - conj(BB[k - i + i * ldbb]) * AB[j - i + i * ldab];
                }
            }
            for (j = i1; j <= i; j++) {
                INT kmin = (j + ka < i + kbt) ? (j + ka) : (i + kbt);
                for (k = i + 1; k <= kmin; k++) {
                    AB[k - j + j * ldab] = AB[k - j + j * ldab]
                        - BB[k - i + i * ldbb] * AB[i - j + j * ldab];
                }
            }

            if (wantx) {
                cblas_zdscal(nx, ONE / bii, &X[0 + i * ldx], 1);
                if (kbt > 0)
                    cblas_zgerc(CblasColMajor, nx, kbt, &NEG_CONE, &X[0 + i * ldx], 1,
                                &BB[1 + i * ldbb], 1, &X[0 + (i + 1) * ldx], ldx);
            }

            ra1 = AB[i - i1 + i1 * ldab];
        }

        for (k = 1; k <= kb - 1; k++) {
            if (update) {
                if (i + k - ka1 >= 0 && i + k < m - 1) {
                    zlartg(AB[ka1 - k - 1 + (i + k - ka) * ldab], ra1,
                           &rwork[i + k - ka], &work[i + k - ka], &ra);

                    t = -BB[k + i * ldbb] * ra1;
                    work[m - kb + i + k] = rwork[i + k - ka] * t
                        - conj(work[i + k - ka]) * AB[ka + (i + k - ka) * ldab];
                    AB[ka + (i + k - ka) * ldab] = work[i + k - ka] * t
                        + rwork[i + k - ka] * AB[ka + (i + k - ka) * ldab];
                    ra1 = ra;
                }
            }
            j2 = i + k + 1 - ((1 > k + i0 - m + 2) ? 1 : (k + i0 - m + 2)) * ka1;
            nr = (j2 + ka) / ka1;
            j1 = j2 - (nr - 1) * ka1;
            if (update) {
                j2t = (j2 < i - 2 * ka + k - 1) ? j2 : (i - 2 * ka + k - 1);
            } else {
                j2t = j2;
            }
            nrt = (j2t + ka) / ka1;
            for (j = j1; j <= j2t; j += ka1) {
                work[j] = work[j] * AB[ka + (j - 1) * ldab];
                AB[ka + (j - 1) * ldab] = rwork[j] * AB[ka + (j - 1) * ldab];
            }

            if (nrt > 0)
                zlargv(nrt, &AB[ka + j1 * ldab], inca, &work[j1], ka1,
                       &rwork[j1], ka1);
            if (nr > 0) {
                for (l = 1; l <= ka - 1; l++) {
                    zlartv(nr, &AB[l + j1 * ldab], inca,
                           &AB[l + 1 + (j1 - 1) * ldab], inca,
                           &rwork[j1], &work[j1], ka1);
                }

                zlar2v(nr, &AB[0 + j1 * ldab], &AB[0 + (j1 - 1) * ldab],
                       &AB[1 + (j1 - 1) * ldab], inca,
                       &rwork[j1], &work[j1], ka1);

                zlacgv(nr, &work[j1], ka1);
            }

            for (l = ka - 1; l >= kb - k + 1; l--) {
                nrt = (j2 + l) / ka1;
                j1t = j2 - (nrt - 1) * ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[ka1 - l + (j1t - ka1 + l) * ldab], inca,
                           &AB[ka - l + (j1t - ka1 + l) * ldab], inca,
                           &rwork[j1t], &work[j1t], ka1);
            }

            if (wantx) {
                for (j = j1; j <= j2; j += ka1) {
                    zrot(nx, &X[0 + j * ldx], 1, &X[0 + (j - 1) * ldx], 1,
                         rwork[j], conj(work[j]));
                }
            }
        }

        if (update) {
            if (i2 >= 0 && kbt > 0) {
                work[m - kb + i + kbt] = -BB[kbt + i * ldbb] * ra1;
            }
        }

        for (k = kb; k >= 1; k--) {
            if (update) {
                j2 = i + k + 1 - ((2 > k + i0 - m + 1) ? 2 : (k + i0 - m + 1)) * ka1;
            } else {
                j2 = i + k + 1 - ((1 > k + i0 - m + 1) ? 1 : (k + i0 - m + 1)) * ka1;
            }

            for (l = kb - k; l >= 1; l--) {
                nrt = (j2 + ka + l) / ka1;
                j1t = j2 - (nrt - 1) * ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[ka1 - l + (j1t + l - 1) * ldab], inca,
                           &AB[ka - l + (j1t + l - 1) * ldab], inca,
                           &rwork[m - kb + j1t + ka], &work[m - kb + j1t + ka], ka1);
            }
            nr = (j2 + ka) / ka1;
            j1 = j2 - (nr - 1) * ka1;
            for (j = j1; j <= j2; j += ka1) {
                work[m - kb + j] = work[m - kb + j + ka];
                rwork[m - kb + j] = rwork[m - kb + j + ka];
            }
            for (j = j1; j <= j2; j += ka1) {
                work[m - kb + j] = work[m - kb + j] * AB[ka + (j - 1) * ldab];
                AB[ka + (j - 1) * ldab] = rwork[m - kb + j] * AB[ka + (j - 1) * ldab];
            }
            if (update) {
                if (i + k > ka && k <= kbt)
                    work[m - kb + i + k - ka] = work[m - kb + i + k];
            }
        }

        for (k = kb; k >= 1; k--) {
            j2 = i + k + 1 - ((1 > k + i0 - m + 1) ? 1 : (k + i0 - m + 1)) * ka1;
            nr = (j2 + ka) / ka1;
            j1 = j2 - (nr - 1) * ka1;
            if (nr > 0) {
                zlargv(nr, &AB[ka + j1 * ldab], inca, &work[m - kb + j1], ka1,
                       &rwork[m - kb + j1], ka1);

                for (l = 1; l <= ka - 1; l++) {
                    zlartv(nr, &AB[l + j1 * ldab], inca,
                           &AB[l + 1 + (j1 - 1) * ldab], inca,
                           &rwork[m - kb + j1], &work[m - kb + j1], ka1);
                }

                zlar2v(nr, &AB[0 + j1 * ldab], &AB[0 + (j1 - 1) * ldab],
                       &AB[1 + (j1 - 1) * ldab], inca,
                       &rwork[m - kb + j1], &work[m - kb + j1], ka1);

                zlacgv(nr, &work[m - kb + j1], ka1);
            }

            for (l = ka - 1; l >= kb - k + 1; l--) {
                nrt = (j2 + l) / ka1;
                j1t = j2 - (nrt - 1) * ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[ka1 - l + (j1t - ka1 + l) * ldab], inca,
                           &AB[ka - l + (j1t - ka1 + l) * ldab], inca,
                           &rwork[m - kb + j1t], &work[m - kb + j1t], ka1);
            }

            if (wantx) {
                for (j = j1; j <= j2; j += ka1) {
                    zrot(nx, &X[0 + j * ldx], 1, &X[0 + (j - 1) * ldx], 1,
                         rwork[m - kb + j], conj(work[m - kb + j]));
                }
            }
        }

        for (k = 1; k <= kb - 1; k++) {
            j2 = i + k + 1 - ((1 > k + i0 - m + 2) ? 1 : (k + i0 - m + 2)) * ka1;

            for (l = kb - k; l >= 1; l--) {
                nrt = (j2 + l) / ka1;
                j1t = j2 - (nrt - 1) * ka1;
                if (nrt > 0)
                    zlartv(nrt, &AB[ka1 - l + (j1t - ka1 + l) * ldab], inca,
                           &AB[ka - l + (j1t - ka1 + l) * ldab], inca,
                           &rwork[j1t], &work[j1t], ka1);
            }
        }

        if (kb > 1) {
            INT jmin = (i + kb < m - 1) ? (i + kb) : (m - 1);
            for (j = 1; j <= jmin - 2 * ka - 1; j++) {
                rwork[j] = rwork[j + ka];
                work[j] = work[j + ka];
            }
        }
    }

    }
}
