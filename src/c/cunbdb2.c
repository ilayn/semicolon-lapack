/**
 * @file cunbdb2.c
 * @brief CUNBDB2 simultaneously bidiagonalizes the blocks of a tall and
 *        skinny matrix X with orthonormal columns.
 */

#include "semicolon_lapack_complex_single.h"
#include "semicolon_cblas.h"
#include <complex.h>
#include <math.h>

/**
 * CUNBDB2 simultaneously bidiagonalizes the blocks of a tall and skinny
 * matrix X with orthonormal columns:
 * @rst
 * .. code-block:: text
 *
 *                                [ B11 ]
 *          [ X11 ]   [ P1 |    ] [  0  ]
 *          [-----] = [---------] [-----] Q1**T .
 *          [ X21 ]   [    | P2 ] [ B21 ]
 *                                [  0  ]
 * @endrst
 * X11 is `p`-by-`q`, and X21 is (`m-p`)-by-`q`. `p` must be no larger than `m-p`,
 * `q`, or `m-q`. Routines CUNBDB1, CUNBDB3, and CUNBDB4 handle cases in
 * which `p` is not the minimum dimension.
 *
 * The unitary matrices P1, P2, and Q1 are `p`-by-`p`, (`m-p`)-by-(`m-p`),
 * and (`m-q`)-by-(`m-q`), respectively. They are represented implicitly by
 * Householder vectors.
 *
 * B11 and B12 are `p`-by-`p` bidiagonal matrices represented implicitly by
 * angles `theta`, `phi`.
 *
 * @param[in]     m       The number of rows in X11 plus the number of rows in X21.
 * @param[in]     p       The number of rows in X11. `0<=p<=min(m-p,q,m-q)`.
 * @param[in]     q       The number of columns in X11 and X21. `0<=q<=m`.
 * @param[in,out] X11     Array of dimension (`ldx11`,`q`).
 *                        On entry, the top block of the matrix X to be reduced. On
 *                        exit, the columns of tril(X11) specify reflectors for P1 and
 *                        the rows of triu(X11,1) specify reflectors for Q1.
 * @param[in]     ldx11   The leading dimension of `X11`. `ldx11>=max(1,p)`.
 * @param[in,out] X21     Array of dimension (`ldx21`,`q`).
 *                        On entry, the bottom block of the matrix X to be reduced. On
 *                        exit, the columns of tril(X21) specify reflectors for P2.
 * @param[in]     ldx21   The leading dimension of `X21`. `ldx21>=max(1,m-p)`.
 * @param[out]    theta   Array of dimension (`q`).
 *                        The entries of the bidiagonal blocks B11, B21 are defined by
 *                        `theta` and `phi`. See Further Details.
 * @param[out]    phi     Array of dimension (`q-1`).
 *                        The entries of the bidiagonal blocks B11, B21 are defined by
 *                        `theta` and `phi`. See Further Details.
 * @param[out]    taup1   Array of dimension (`p-1`).
 *                        The scalar factors of the elementary reflectors that define
 *                        P1.
 * @param[out]    taup2   Array of dimension (`q`).
 *                        The scalar factors of the elementary reflectors that define
 *                        P2.
 * @param[out]    tauq1   Array of dimension (`q`).
 *                        The scalar factors of the elementary reflectors that define
 *                        Q1.
 * @param[out]    work    Array of dimension (`lwork`).
 * @param[in]     lwork   The dimension of the array `work`. `lwork>=max(p,m-p+1,q)`.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` array, returns
 *                        this value as the first entry of the `work` array, and no error
 *                        message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *
 * @par Further Details:
 * @rst
 * The upper-bidiagonal blocks B11, B21 are represented implicitly by
 * angles ``theta[0]``, ..., ``theta[q-1]`` and ``phi[0]``, ..., ``phi[q-2]``. Every
 * entry in each bidiagonal band is a product of a sine or cosine of a ``theta``
 * with a sine or cosine of a ``phi``. See [1] or CUNCSD for details.
 *
 * P1, P2, and Q1 are represented as products of elementary reflectors.
 * See CUNCSD2BY1 for details on generating P1, P2, and Q1 using CUNGQR
 * and CUNGLQ.
 * @endrst
 *
 * @par References:
 * @rst
 * [1] Brian D. Sutton. Computing the complete CS decomposition. Numer.
 * Algorithms, 50(1):33-65, 2009.
 * @endrst
 */
void cunbdb2(const INT m, const INT p, const INT q,
             c64* restrict X11, const INT ldx11,
             c64* restrict X21, const INT ldx21,
             f32* restrict theta,
             f32* restrict phi,
             c64* restrict taup1,
             c64* restrict taup2,
             c64* restrict tauq1,
             c64* restrict work, const INT lwork,
             INT* info)
{
    const c64 NEGONE = CMPLXF(-1.0f, 0.0f);

    f32 c, s;
    INT childinfo, i, ilarf, iorbdb5, llarf, lorbdb5, lworkmin, lworkopt;
    INT lquery;

    *info = 0;
    lquery = (lwork == -1);

    if (m < 0) {
        *info = -1;
    } else if (p < 0 || p > m - p) {
        *info = -2;
    } else if (q < 0 || q < p || m - q < p) {
        *info = -3;
    } else if (ldx11 < (1 > p ? 1 : p)) {
        *info = -5;
    } else if (ldx21 < (1 > (m - p) ? 1 : (m - p))) {
        *info = -7;
    }

    if (*info == 0) {
        ilarf = 1;
        llarf = p - 1;
        if (m - p > llarf) llarf = m - p;
        if (q - 1 > llarf) llarf = q - 1;
        iorbdb5 = 1;
        lorbdb5 = q - 1;
        lworkopt = ilarf + llarf;
        if (iorbdb5 + lorbdb5 > lworkopt)
            lworkopt = iorbdb5 + lorbdb5;
        lworkmin = lworkopt;
        work[0] = CMPLXF(sroundup_lwork(lworkopt), 0.0f);
        if (lwork < lworkmin && !lquery) {
            *info = -14;
        }
    }
    if (*info != 0) {
        xerbla("CUNBDB2", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Reduce rows 1, ..., P of X11 and X21 */

    for (i = 0; i < p; i++) {

        if (i > 0) {
            cblas_csrot(q - i, &X11[i + i * ldx11], ldx11,
                       &X21[(i - 1) + i * ldx21], ldx21, c, s);
        }
        clacgv(q - i, &X11[i + i * ldx11], ldx11);
        clarfgp(q - i, &X11[i + i * ldx11],
                &X11[i + (i + 1) * ldx11], ldx11, &tauq1[i]);
        c = crealf(X11[i + i * ldx11]);
        clarf1f("R", p - i - 1, q - i, &X11[i + i * ldx11], ldx11,
                tauq1[i], &X11[(i + 1) + i * ldx11], ldx11,
                &work[ilarf]);
        clarf1f("R", m - p - i, q - i, &X11[i + i * ldx11], ldx11,
                tauq1[i], &X21[i + i * ldx21], ldx21,
                &work[ilarf]);
        clacgv(q - i, &X11[i + i * ldx11], ldx11);
        f32 nrm1 = cblas_scnrm2(p - i - 1, &X11[(i + 1) + i * ldx11], 1);
        f32 nrm2 = cblas_scnrm2(m - p - i, &X21[i + i * ldx21], 1);
        s = sqrtf(nrm1 * nrm1 + nrm2 * nrm2);
        theta[i] = atan2f(s, c);

        cunbdb5(p - i - 1, m - p - i, q - i - 1,
                &X11[(i + 1) + i * ldx11], 1,
                &X21[i + i * ldx21], 1,
                &X11[(i + 1) + (i + 1) * ldx11], ldx11,
                &X21[i + (i + 1) * ldx21], ldx21,
                &work[iorbdb5], lorbdb5, &childinfo);
        cblas_cscal(p - i - 1, &NEGONE, &X11[(i + 1) + i * ldx11], 1);
        clarfgp(m - p - i, &X21[i + i * ldx21],
                &X21[(i + 1) + i * ldx21], 1, &taup2[i]);
        if (i < p - 1) {
            clarfgp(p - i - 1, &X11[(i + 1) + i * ldx11],
                    &X11[(i + 2) + i * ldx11], 1, &taup1[i]);
            phi[i] = atan2f(crealf(X11[(i + 1) + i * ldx11]),
                           crealf(X21[i + i * ldx21]));
            c = cosf(phi[i]);
            s = sinf(phi[i]);
            {
                c64 conjtaup1 = conjf(taup1[i]);
                clarf1f("L", p - i - 1, q - i - 1,
                        &X11[(i + 1) + i * ldx11], 1, conjtaup1,
                        &X11[(i + 1) + (i + 1) * ldx11], ldx11,
                        &work[ilarf]);
            }
        }
        {
            c64 conjtaup2 = conjf(taup2[i]);
            clarf1f("L", m - p - i, q - i - 1,
                    &X21[i + i * ldx21], 1, conjtaup2,
                    &X21[i + (i + 1) * ldx21], ldx21,
                    &work[ilarf]);
        }

    }

    /* Reduce the bottom-right portion of X21 to the identity matrix */

    for (i = p; i < q; i++) {
        clarfgp(m - p - i, &X21[i + i * ldx21],
                &X21[(i + 1) + i * ldx21], 1, &taup2[i]);
        {
            c64 conjtaup2 = conjf(taup2[i]);
            clarf1f("L", m - p - i, q - i - 1,
                    &X21[i + i * ldx21], 1, conjtaup2,
                    &X21[i + (i + 1) * ldx21], ldx21,
                    &work[ilarf]);
        }
    }
}
