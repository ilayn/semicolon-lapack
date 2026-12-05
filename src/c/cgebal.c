/**
 * @file cgebal.c
 * @brief CGEBAL balances a general complex matrix A.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include "semicolon_cblas.h"
#include <math.h>

/**
 * CGEBAL balances a general complex matrix A. This involves, first,
 * permuting A by a similarity transformation to isolate eigenvalues
 * in the first 0 to `ilo-1` and last `ihi+1` to `n-1` elements on the
 * diagonal; and second, applying a diagonal similarity transformation
 * to rows and columns `ilo` to `ihi` to make the rows and columns as
 * close in norm as possible. Both steps are optional.
 *
 * Balancing may reduce the 1-norm of the matrix, and improve the
 * accuracy of the computed eigenvalues and/or eigenvectors.
 *
 * @param[in]     job    Specifies the operations to be performed on A:
 *                       - `'N'`: none: simply set `ilo=0`, `ihi=n-1`, `scale[i]=1.0`
 *                         for i = 0,...,n-1;
 *                       - `'P'`: permute only;
 *                       - `'S'`: scale only;
 *                       - `'B'`: both permute and scale.
 * @param[in]     n      The order of the matrix A. `n>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the input matrix A.
 *                       On exit, `A` is overwritten by the balanced matrix.
 *                       If `job='N'`, `A` is not referenced.
 *                       See Further Details.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[out]    ilo
 * @param[out]    ihi    `ilo` and `ihi` are set to integers such that on exit
 *                       `A(i,j)=0` if `i>j` and j = 0,...,`ilo-1` or i = `ihi+1`,...,`n-1`.
 *                       If `job='N'` or `'S'`, `ilo=0` and `ihi=n-1`.
 * @param[out]    scale  Array of dimension (`n`).
 *                       Details of the permutations and scaling factors applied to
 *                       `A`. If P(j) is the index of the row and column interchanged
 *                       with row and column j and D(j) is the scaling factor
 *                       applied to row and column j, then
 *                       @rst
 *                       .. code-block:: text
 *
 *                           scale[j] = P(j)    for j = 0,...,ilo-1
 *                                    = D(j)    for j = ilo,...,ihi
 *                                    = P(j)    for j = ihi+1,...,n-1.
 *                       @endrst
 *                       The order in which the interchanges are made is `n-1` to `ihi+1`,
 *                       then 0 to `ilo-1`.
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *
 * @par Further Details:
 * @rst
 * The permutations consist of row and column interchanges which put
 * the matrix in the form
 *
 * .. code-block:: text
 *
 *                ( T1   X   Y  )
 *        P A P = (  0   B   Z  )
 *                (  0   0   T2 )
 *
 * where T1 and T2 are upper triangular matrices whose eigenvalues lie
 * along the diagonal. The column indices ``ilo`` and ``ihi`` mark the starting
 * and ending columns of the submatrix B. Balancing consists of applying
 * a diagonal similarity transformation inv(D) * B * D to make the
 * 1-norms of each row of B and its corresponding column nearly equal.
 * The output matrix is
 *
 * .. code-block:: text
 *
 *        ( T1     X*D          Y    )
 *        (  0  inv(D)*B*D  inv(D)*Z ).
 *        (  0      0           T2   )
 *
 * Information about the permutations P and the diagonal matrix D is
 * returned in the vector ``scale``.
 *
 * This subroutine is based on the EISPACK routine BALANC.
 * @endrst
 */
void cgebal(const char* job, const INT n, c64* A, const INT lda,
            INT* ilo, INT* ihi, f32* scale, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 SCLFAC = 2.0f;
    const f32 FACTOR = 0.95f;

    INT noconv, canswap;
    INT i, ica, ira, j, k, l;
    f32 c, ca, f, g, r, ra, s, sfmax1, sfmax2, sfmin1, sfmin2;

    /* Test the input parameters */
    *info = 0;
    if (!(job[0] == 'N' || job[0] == 'n') &&
        !(job[0] == 'P' || job[0] == 'p') &&
        !(job[0] == 'S' || job[0] == 's') &&
        !(job[0] == 'B' || job[0] == 'b')) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -4;
    }
    if (*info != 0) {
        xerbla("CGEBAL", -(*info));
        return;
    }

    /* Quick returns */
    if (n == 0) {
        *ilo = 0;
        *ihi = -1;
        return;
    }

    if (job[0] == 'N' || job[0] == 'n') {
        for (i = 0; i < n; i++) {
            scale[i] = ONE;
        }
        *ilo = 0;
        *ihi = n - 1;
        return;
    }

    /* Permutation to isolate eigenvalues if possible */
    k = 0;
    l = n - 1;

    if (!(job[0] == 'S' || job[0] == 's')) {
        /* Row and column exchange */

        /* Search for rows isolating an eigenvalue and push them down */
        noconv = 1;
        while (noconv) {
            noconv = 0;
            for (i = l; i >= 0; i--) {
                canswap = 1;
                for (j = 0; j <= l; j++) {
                    if (i != j && (crealf(A[i + j * lda]) != ZERO ||
                                   cimagf(A[i + j * lda]) != ZERO)) {
                        canswap = 0;
                        break;
                    }
                }

                if (canswap) {
                    scale[l] = (f32)i;
                    if (i != l) {
                        cblas_cswap(l + 1, &A[0 + i * lda], 1, &A[0 + l * lda], 1);
                        cblas_cswap(n - k, &A[i + k * lda], lda, &A[l + k * lda], lda);
                    }
                    noconv = 1;

                    if (l == 0) {
                        scale[0] = ONE;
                        *ilo = 0;
                        *ihi = 0;
                        return;
                    }

                    l--;
                }
            }
        }

        /* Search for columns isolating an eigenvalue and push them left */
        noconv = 1;
        while (noconv) {
            noconv = 0;
            for (j = k; j <= l; j++) {
                canswap = 1;
                for (i = k; i <= l; i++) {
                    if (i != j && (crealf(A[i + j * lda]) != ZERO ||
                                   cimagf(A[i + j * lda]) != ZERO)) {
                        canswap = 0;
                        break;
                    }
                }

                if (canswap) {
                    scale[k] = (f32)j;
                    if (j != k) {
                        cblas_cswap(l + 1, &A[0 + j * lda], 1, &A[0 + k * lda], 1);
                        cblas_cswap(n - k, &A[j + k * lda], lda, &A[k + k * lda], lda);
                    }
                    noconv = 1;

                    k++;
                }
            }
        }
    }

    /* Initialize SCALE for non-permuted submatrix */
    for (i = k; i <= l; i++) {
        scale[i] = ONE;
    }

    /* If we only had to permute, we are done */
    if (job[0] == 'P' || job[0] == 'p') {
        *ilo = k;
        *ihi = l;
        return;
    }

    /* Balance the submatrix in rows k to l */

    /* Iterative loop for norm reduction */
    sfmin1 = slamch("S") / slamch("P");
    sfmax1 = ONE / sfmin1;
    sfmin2 = sfmin1 * SCLFAC;
    sfmax2 = ONE / sfmin2;

    noconv = 1;
    while (noconv) {
        noconv = 0;

        for (i = k; i <= l; i++) {
            c = cblas_scnrm2(l - k + 1, &A[k + i * lda], 1);
            r = cblas_scnrm2(l - k + 1, &A[i + k * lda], lda);
            ica = cblas_icamax(l + 1, &A[0 + i * lda], 1);
            ca = cabsf(A[ica + i * lda]);
            ira = cblas_icamax(n - k, &A[i + k * lda], lda);
            ra = cabsf(A[i + (ira + k) * lda]);

            /* Guard against zero C or R due to underflow */
            if (c == ZERO || r == ZERO) continue;

            /* Exit if NaN to avoid infinite loop */
            if (sisnan(c + ca + r + ra)) {
                *info = -3;
                xerbla("CGEBAL", -(*info));
                return;
            }

            g = r / SCLFAC;
            f = ONE;
            s = c + r;

            while (c < g) {
                f32 maxfcca = (f > c) ? f : c;
                maxfcca = (maxfcca > ca) ? maxfcca : ca;
                f32 minrgra = (r < g) ? r : g;
                minrgra = (minrgra < ra) ? minrgra : ra;
                if (!(maxfcca < sfmax2 && minrgra > sfmin2)) break;

                f = f * SCLFAC;
                c = c * SCLFAC;
                ca = ca * SCLFAC;
                r = r / SCLFAC;
                g = g / SCLFAC;
                ra = ra / SCLFAC;
            }

            g = c / SCLFAC;

            while (g >= r) {
                f32 maxrra = (r > ra) ? r : ra;
                f32 minfcgca = (f < c) ? f : c;
                minfcgca = (minfcgca < g) ? minfcgca : g;
                minfcgca = (minfcgca < ca) ? minfcgca : ca;
                if (!(maxrra < sfmax2 && minfcgca > sfmin2)) break;

                f = f / SCLFAC;
                c = c / SCLFAC;
                g = g / SCLFAC;
                ca = ca / SCLFAC;
                r = r * SCLFAC;
                ra = ra * SCLFAC;
            }

            /* Now balance */
            if ((c + r) >= FACTOR * s) continue;
            if (f < ONE && scale[i] < ONE) {
                if (f * scale[i] <= sfmin1) continue;
            }
            if (f > ONE && scale[i] > ONE) {
                if (scale[i] >= sfmax1 / f) continue;
            }
            g = ONE / f;
            scale[i] = scale[i] * f;
            noconv = 1;

            cblas_csscal(n - k, g, &A[i + k * lda], lda);
            cblas_csscal(l + 1, f, &A[0 + i * lda], 1);
        }
    }

    *ilo = k;
    *ihi = l;
}
