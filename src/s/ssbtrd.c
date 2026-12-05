/**
 * @file ssbtrd.c
 * @brief SSBTRD reduces a symmetric band matrix to symmetric tridiagonal form.
 */

#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SSBTRD reduces a real symmetric band matrix A to symmetric
 * tridiagonal form T by an orthogonal similarity transformation:
 * `Q**T * A * Q = T`.
 *
 * @param[in]     vect
 *                       - `'N'`: do not form Q;
 *                       - `'V'`: form Q;
 *                       - `'U'`: update a matrix X, by forming X*Q.
 * @param[in]     uplo
 *                       - `'U'`: Upper triangle of A is stored;
 *                       - `'L'`: Lower triangle of A is stored.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in]     kd     The number of superdiagonals of the matrix A if `uplo='U'`,
 *                       or the number of subdiagonals if `uplo='L'`. `kd>=0`.
 * @param[in,out] AB     Array of dimension (`ldab`, `n`).
 *                       On entry, the upper or lower triangle of the symmetric band
 *                       matrix A, stored in the first `kd+1` rows of the array. The
 *                       j-th column of A is stored in the j-th column of the array `AB`
 *                       as follows:
 *                       if `uplo='U'`, `AB[kd+i-j + j*ldab] = A(i,j)` for
 *                       `max(0,j-kd)<=i<=j`;
 *                       if `uplo='L'`, `AB[i-j + j*ldab] = A(i,j)` for
 *                       `j<=i<=min(n-1,j+kd)`.
 *                       On exit, the diagonal elements of `AB` are overwritten by the
 *                       diagonal elements of the tridiagonal matrix T; if `kd>0`, the
 *                       elements on the first superdiagonal (if `uplo='U'`) or the
 *                       first subdiagonal (if `uplo='L'`) are overwritten by the
 *                       off-diagonal elements of T; the rest of `AB` is overwritten by
 *                       values generated during the reduction.
 * @param[in]     ldab   The leading dimension of the array `AB`. `ldab>=kd+1`.
 * @param[out]    D      Array of dimension (`n`).
 *                       The diagonal elements of the tridiagonal matrix T.
 * @param[out]    E      Array of dimension (`n-1`).
 *                       The off-diagonal elements of the tridiagonal matrix T:
 *                       `E[i] = T(i,i+1)` if `uplo='U'`; `E[i] = T(i+1,i)` if
 *                       `uplo='L'`.
 * @param[in,out] Q      Array of dimension (`ldq`, `n`).
 *                       On entry, if `vect='U'`, then `Q` must contain an N-by-N
 *                       matrix X; if `vect='N'` or `'V'`, then `Q` need not be set.
 *                       On exit:
 *                       - if `vect='V'`, `Q` contains the N-by-N orthogonal matrix Q;
 *                       - if `vect='U'`, `Q` contains the product X*Q;
 *                       - if `vect='N'`, the array `Q` is not referenced.
 * @param[in]     ldq    The leading dimension of the array `Q`.
 *                       `ldq>=1`, and `ldq>=n` if `vect='V'` or `'U'`.
 * @param[out]    work   Array of dimension (`n`).
 * @param[out]    info
 *                       - `info=0`: successful exit
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value
 */
void ssbtrd(
    const char* vect,
    const char* uplo,
    const INT n,
    const INT kd,
    f32* restrict AB,
    const INT ldab,
    f32* restrict D,
    f32* restrict E,
    f32* restrict Q,
    const INT ldq,
    f32* restrict work,
    INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT initq, upper, wantq;
    INT i, i2, ibl, inca, incx, iqaend, iqb, iqend, j, j1, j1end, j1inc, j2;
    INT jend, jin, jinc, k, kd1, kdm1, kdn, l, last, lend, nq, nr, nrt;
    f32 temp;

    initq = (vect[0] == 'V' || vect[0] == 'v');
    wantq = initq || (vect[0] == 'U' || vect[0] == 'u');
    upper = (uplo[0] == 'U' || uplo[0] == 'u');
    kd1 = kd + 1;
    kdm1 = kd - 1;
    incx = ldab - 1;
    iqend = 0;

    *info = 0;
    if (!wantq && !(vect[0] == 'N' || vect[0] == 'n')) {
        *info = -1;
    } else if (!upper && !(uplo[0] == 'L' || uplo[0] == 'l')) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (kd < 0) {
        *info = -4;
    } else if (ldab < kd1) {
        *info = -6;
    } else if (ldq < (1 > n ? 1 : n) && wantq) {
        *info = -10;
    }
    if (*info != 0) {
        xerbla("SSBTRD", -(*info));
        return;
    }

    if (n == 0)
        return;

    if (initq)
        slaset("F", n, n, ZERO, ONE, Q, ldq);

    inca = kd1 * ldab;
    kdn = (n - 1 < kd) ? (n - 1) : kd;

    if (upper) {
        if (kd > 1) {
            // Reduce to tridiagonal form, working with upper triangle
            nr = 0;
            j1 = kdn + 1;
            j2 = 0;

            for (i = 0; i < n - 2; i++) {
                // Reduce i-th row of matrix to tridiagonal form
                for (k = kdn + 1; k >= 2; k--) {
                    j1 = j1 + kdn;
                    j2 = j2 + kdn;

                    if (nr > 0) {
                        // Generate plane rotations to annihilate nonzero elements
                        // which have been created outside the band
                        slargv(nr, &AB[0 + (j1 - 1) * ldab], inca, &work[j1], kd1, &D[j1], kd1);

                        // Apply rotations from the right
                        if (nr >= 2 * kd - 1) {
                            for (l = 1; l <= kd - 1; l++) {
                                slartv(nr, &AB[l + (j1 - 1) * ldab], inca,
                                       &AB[l - 1 + j1 * ldab], inca, &D[j1],
                                       &work[j1], kd1);
                            }
                        } else {
                            jend = j1 + (nr - 1) * kd1;
                            for (jinc = j1; jinc <= jend; jinc += kd1) {
                                cblas_srot(kdm1, &AB[1 + (jinc - 1) * ldab], 1,
                                           &AB[0 + jinc * ldab], 1, D[jinc],
                                           work[jinc]);
                            }
                        }
                    }

                    if (k > 2) {
                        if (k <= n - i) {
                            // Generate plane rotation to annihilate a(i,i+k-1)
                            // within the band
                            slartg(AB[kd - k + 2 + (i + k - 2) * ldab],
                                   AB[kd - k + 1 + (i + k - 1) * ldab], &D[i + k - 1],
                                   &work[i + k - 1], &temp);
                            AB[kd - k + 2 + (i + k - 2) * ldab] = temp;

                            // Apply rotation from the right
                            cblas_srot(k - 3, &AB[kd - k + 3 + (i + k - 2) * ldab], 1,
                                       &AB[kd - k + 2 + (i + k - 1) * ldab], 1, D[i + k - 1],
                                       work[i + k - 1]);
                        }
                        nr = nr + 1;
                        j1 = j1 - kdn - 1;
                    }

                    // Apply plane rotations from both sides to diagonal blocks
                    if (nr > 0)
                        slar2v(nr, &AB[kd + (j1 - 1) * ldab], &AB[kd + j1 * ldab],
                               &AB[kd - 1 + j1 * ldab], inca, &D[j1],
                               &work[j1], kd1);

                    // Apply plane rotations from the left
                    if (nr > 0) {
                        if (2 * kd - 1 < nr) {
                            for (l = 1; l <= kd - 1; l++) {
                                if (j2 + l > n - 1) {
                                    nrt = nr - 1;
                                } else {
                                    nrt = nr;
                                }
                                if (nrt > 0)
                                    slartv(nrt, &AB[kd - l - 1 + (j1 + l) * ldab], inca,
                                           &AB[kd - l + (j1 + l) * ldab], inca,
                                           &D[j1], &work[j1], kd1);
                            }
                        } else {
                            j1end = j1 + kd1 * (nr - 2);
                            if (j1end >= j1) {
                                for (jin = j1; jin <= j1end; jin += kd1) {
                                    cblas_srot(kd - 1, &AB[kd - 2 + (jin + 1) * ldab], incx,
                                               &AB[kd - 1 + (jin + 1) * ldab], incx,
                                               D[jin], work[jin]);
                                }
                            }
                            lend = (kdm1 < n - j2 - 1) ? kdm1 : (n - j2 - 1);
                            last = j1end + kd1;
                            if (lend > 0)
                                cblas_srot(lend, &AB[kd - 2 + (last + 1) * ldab], incx,
                                           &AB[kd - 1 + (last + 1) * ldab], incx,
                                           D[last], work[last]);
                        }
                    }

                    if (wantq) {
                        // Accumulate product of plane rotations in Q
                        if (initq) {
                            // Take advantage of the fact that Q was initially identity
                            iqend = (iqend > j2) ? iqend : j2;
                            i2 = (0 > k - 3) ? 0 : (k - 3);
                            iqaend = (i + 1) * kd;
                            if (k == 2)
                                iqaend = iqaend + kd;
                            iqaend = (iqaend < iqend) ? iqaend : iqend;
                            for (j = j1; j <= j2; j += kd1) {
                                ibl = i - i2 / kdm1;
                                i2 = i2 + 1;
                                iqb = (0 > j - ibl - 1) ? 0 : (j - ibl - 1);
                                nq = 1 + iqaend - iqb;
                                iqaend = (iqaend + kd < iqend) ? (iqaend + kd) : iqend;
                                cblas_srot(nq, &Q[iqb + (j - 1) * ldq], 1,
                                           &Q[iqb + j * ldq], 1,
                                           D[j], work[j]);
                            }
                        } else {
                            for (j = j1; j <= j2; j += kd1) {
                                cblas_srot(n, &Q[0 + (j - 1) * ldq], 1,
                                           &Q[0 + j * ldq], 1,
                                           D[j], work[j]);
                            }
                        }
                    }

                    if (j2 + kdn > n - 1) {
                        // Adjust J2 to keep within the bounds of the matrix
                        nr = nr - 1;
                        j2 = j2 - kdn - 1;
                    }

                    for (j = j1; j <= j2; j += kd1) {
                        // Create nonzero element a(j-1,j+kd) outside the band
                        // and store it in WORK
                        work[j + kd] = work[j] * AB[0 + (j + kd) * ldab];
                        AB[0 + (j + kd) * ldab] = D[j] * AB[0 + (j + kd) * ldab];
                    }
                }
            }
        }

        if (kd > 0) {
            // Copy off-diagonal elements to E
            for (i = 0; i < n - 1; i++) {
                E[i] = AB[kd - 1 + (i + 1) * ldab];
            }
        } else {
            // Set E to zero if original matrix was diagonal
            for (i = 0; i < n - 1; i++) {
                E[i] = ZERO;
            }
        }

        // Copy diagonal elements to D
        for (i = 0; i < n; i++) {
            D[i] = AB[kd + i * ldab];
        }

    } else {
        if (kd > 1) {
            // Reduce to tridiagonal form, working with lower triangle
            nr = 0;
            j1 = kdn + 1;
            j2 = 0;

            for (i = 0; i < n - 2; i++) {
                // Reduce i-th column of matrix to tridiagonal form
                for (k = kdn + 1; k >= 2; k--) {
                    j1 = j1 + kdn;
                    j2 = j2 + kdn;

                    if (nr > 0) {
                        // Generate plane rotations to annihilate nonzero elements
                        // which have been created outside the band
                        slargv(nr, &AB[kd + (j1 - kd1) * ldab], inca, &work[j1], kd1, &D[j1], kd1);

                        // Apply plane rotations from one side
                        if (nr > 2 * kd - 1) {
                            for (l = 1; l <= kd - 1; l++) {
                                slartv(nr, &AB[kd - l + (j1 - kd1 + l) * ldab], inca,
                                       &AB[kd - l + 1 + (j1 - kd1 + l) * ldab], inca,
                                       &D[j1], &work[j1], kd1);
                            }
                        } else {
                            jend = j1 + kd1 * (nr - 1);
                            for (jinc = j1; jinc <= jend; jinc += kd1) {
                                cblas_srot(kdm1, &AB[kd - 1 + (jinc - kd) * ldab], incx,
                                           &AB[kd + (jinc - kd) * ldab], incx,
                                           D[jinc], work[jinc]);
                            }
                        }
                    }

                    if (k > 2) {
                        if (k <= n - i) {
                            // Generate plane rotation to annihilate a(i+k-1,i)
                            // within the band
                            slartg(AB[k - 2 + i * ldab], AB[k - 1 + i * ldab],
                                   &D[i + k - 1], &work[i + k - 1], &temp);
                            AB[k - 2 + i * ldab] = temp;

                            // Apply rotation from the left
                            cblas_srot(k - 3, &AB[k - 3 + (i + 1) * ldab], ldab - 1,
                                       &AB[k - 2 + (i + 1) * ldab], ldab - 1, D[i + k - 1],
                                       work[i + k - 1]);
                        }
                        nr = nr + 1;
                        j1 = j1 - kdn - 1;
                    }

                    // Apply plane rotations from both sides to diagonal blocks
                    if (nr > 0)
                        slar2v(nr, &AB[0 + (j1 - 1) * ldab], &AB[0 + j1 * ldab],
                               &AB[1 + (j1 - 1) * ldab], inca, &D[j1],
                               &work[j1], kd1);

                    // Apply plane rotations from the right
                    if (nr > 0) {
                        if (nr > 2 * kd - 1) {
                            for (l = 1; l <= kd - 1; l++) {
                                if (j2 + l > n - 1) {
                                    nrt = nr - 1;
                                } else {
                                    nrt = nr;
                                }
                                if (nrt > 0)
                                    slartv(nrt, &AB[l + 1 + (j1 - 1) * ldab], inca,
                                           &AB[l + j1 * ldab], inca, &D[j1],
                                           &work[j1], kd1);
                            }
                        } else {
                            j1end = j1 + kd1 * (nr - 2);
                            if (j1end >= j1) {
                                for (j1inc = j1; j1inc <= j1end; j1inc += kd1) {
                                    cblas_srot(kdm1, &AB[2 + (j1inc - 1) * ldab], 1,
                                               &AB[1 + j1inc * ldab], 1, D[j1inc],
                                               work[j1inc]);
                                }
                            }
                            lend = (kdm1 < n - j2 - 1) ? kdm1 : (n - j2 - 1);
                            last = j1end + kd1;
                            if (lend > 0)
                                cblas_srot(lend, &AB[2 + (last - 1) * ldab], 1,
                                           &AB[1 + last * ldab], 1, D[last],
                                           work[last]);
                        }
                    }

                    if (wantq) {
                        // Accumulate product of plane rotations in Q
                        if (initq) {
                            // Take advantage of the fact that Q was initially identity
                            iqend = (iqend > j2) ? iqend : j2;
                            i2 = (0 > k - 3) ? 0 : (k - 3);
                            iqaend = (i + 1) * kd;
                            if (k == 2)
                                iqaend = iqaend + kd;
                            iqaend = (iqaend < iqend) ? iqaend : iqend;
                            for (j = j1; j <= j2; j += kd1) {
                                ibl = i - i2 / kdm1;
                                i2 = i2 + 1;
                                iqb = (0 > j - ibl - 1) ? 0 : (j - ibl - 1);
                                nq = 1 + iqaend - iqb;
                                iqaend = (iqaend + kd < iqend) ? (iqaend + kd) : iqend;
                                cblas_srot(nq, &Q[iqb + (j - 1) * ldq], 1,
                                           &Q[iqb + j * ldq], 1,
                                           D[j], work[j]);
                            }
                        } else {
                            for (j = j1; j <= j2; j += kd1) {
                                cblas_srot(n, &Q[0 + (j - 1) * ldq], 1,
                                           &Q[0 + j * ldq], 1,
                                           D[j], work[j]);
                            }
                        }
                    }

                    if (j2 + kdn > n - 1) {
                        // Adjust J2 to keep within the bounds of the matrix
                        nr = nr - 1;
                        j2 = j2 - kdn - 1;
                    }

                    for (j = j1; j <= j2; j += kd1) {
                        // Create nonzero element a(j+kd,j-1) outside the band
                        // and store it in WORK
                        work[j + kd] = work[j] * AB[kd + j * ldab];
                        AB[kd + j * ldab] = D[j] * AB[kd + j * ldab];
                    }
                }
            }
        }

        if (kd > 0) {
            // Copy off-diagonal elements to E
            for (i = 0; i < n - 1; i++) {
                E[i] = AB[1 + i * ldab];
            }
        } else {
            // Set E to zero if original matrix was diagonal
            for (i = 0; i < n - 1; i++) {
                E[i] = ZERO;
            }
        }

        // Copy diagonal elements to D
        for (i = 0; i < n; i++) {
            D[i] = AB[0 + i * ldab];
        }
    }
}
