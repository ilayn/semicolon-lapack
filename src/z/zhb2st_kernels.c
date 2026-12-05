/**
 * @file zhb2st_kernels.c
 * @brief ZHB2ST_KERNELS is an internal routine used by the ZHETRD_HB2ST subroutine.
 */

#include <complex.h>
#include "semicolon_lapack_complex_double.h"

/**
 * ZHB2ST_KERNELS is an internal routine used by the ZHETRD_HB2ST
 * subroutine.
 *
 * @param[in]     uplo
 * @param[in]     wantz Indicates if eigenvalues only are requested, or both
 *                      eigenvalues and eigenvectors.
 * @param[in]     ttype
 * @param[in]     st    Internal parameter for indices.
 * @param[in]     ed    Internal parameter for indices.
 * @param[in]     sweep Internal parameter for indices.
 * @param[in]     n     The order of the matrix A.
 * @param[in]     nb    The size of the band.
 * @param[in]     ib
 * @param[in,out] A     A pointer to the matrix A.
 * @param[in]     lda   The leading dimension of the matrix A.
 * @param[out]    V     Array of dimension `2*n` if eigenvalues only are
 *                      requested or to be queried for vectors.
 * @param[out]    TAU   Array of dimension (`2*n`).
 *                      The scalar factors of the Householder reflectors are
 *                      stored in this array.
 * @param[in]     ldvt
 * @param[out]    WORK  Array. Workspace of size `nb`.
 *
 * @par Further Details:
 * @rst
 * All details are available on technical report, SC11, SC13 papers.
 *
 * Azzam Haidar, Hatem Ltaief, and Jack Dongarra.
 * Parallel reduction to condensed forms for symmetric eigenvalue problems
 * using aggregated fine-grained and memory-aware kernels. In Proceedings
 * of 2011 International Conference for High Performance Computing,
 * Networking, Storage and Analysis (SC '11), New York, NY, USA,
 * Article 8 , 11 pages.
 * https://doi.org/10.1145/2063384.2063394
 *
 * A. Haidar, J. Kurzak, P. Luszczek, 2013.
 * An improved parallel singular value algorithm and its implementation
 * for multicore hardware, In Proceedings of 2013 International Conference
 * for High Performance Computing, Networking, Storage and Analysis (SC '13).
 * Denver, Colorado, USA, 2013.
 * Article 90, 12 pages.
 * https://doi.org/10.1145/2503210.2503292
 *
 * A. Haidar, R. Solca, S. Tomov, T. Schulthess and J. Dongarra.
 * A novel hybrid CPU-GPU generalized eigensolver for electronic structure
 * calculations based on fine-grained memory aware tasks.
 * International Journal of High Performance Computing Applications.
 * Volume 28 Issue 2, Pages 196-209, May 2014.
 * https://doi.org/10.1177/1094342013502097
 * @endrst
 */
void zhb2st_kernels(
    const char* uplo,
    const INT wantz,
    const INT ttype,
    const INT st,
    const INT ed,
    const INT sweep,
    const INT n,
    const INT nb,
    const INT ib,
    c128* restrict A,
    const INT lda,
    c128* restrict V,
    c128* restrict TAU,
    const INT ldvt,
    c128* restrict WORK)
{
    const c128 ZERO = CMPLX(0.0, 0.0);
    const c128 ONE = CMPLX(1.0, 0.0);

    (void)wantz; (void)ib; (void)ldvt;

    INT upper;
    INT i, j1, j2, lm, ln, vpos, taupos, dpos, ofdpos;
    c128 ctmp;

    upper = (uplo[0] == 'U' || uplo[0] == 'u');

    if (upper) {
        dpos   = 2 * nb;
        ofdpos = 2 * nb - 1;
    } else {
        dpos   = 0;
        ofdpos = 1;
    }

    /*
     * Upper case
     */
    if (upper) {

        vpos   = (sweep % 2) * n + st;
        taupos = (sweep % 2) * n + st;

        if (ttype == 1) {
            lm = ed - st + 1;

            V[vpos] = ONE;
            for (i = 1; i <= lm - 1; i++) {
                V[vpos + i]                              = conj(A[(ofdpos - i) + (st + i) * lda]);
                A[(ofdpos - i) + (st + i) * lda]     = ZERO;
            }
            ctmp = conj(A[ofdpos + st * lda]);
            zlarfg(lm, &ctmp, &V[vpos + 1], 1, &TAU[taupos]);
            A[ofdpos + st * lda] = ctmp;

            lm = ed - st + 1;
            zlarfy(uplo, lm, &V[vpos], 1,
                   conj(TAU[taupos]),
                   &A[dpos + st * lda], lda - 1, WORK);
        }

        if (ttype == 3) {

            lm = ed - st + 1;
            zlarfy(uplo, lm, &V[vpos], 1,
                   conj(TAU[taupos]),
                   &A[dpos + st * lda], lda - 1, WORK);
        }

        if (ttype == 2) {
            j1 = ed + 1;
            j2 = (ed + nb < n - 1) ? ed + nb : n - 1;
            ln = ed - st + 1;
            lm = j2 - j1 + 1;
            if (lm > 0) {
                zlarfx("Left", ln, lm, &V[vpos],
                       conj(TAU[taupos]),
                       &A[(dpos - nb) + j1 * lda], lda - 1, WORK);

                vpos   = (sweep % 2) * n + j1;
                taupos = (sweep % 2) * n + j1;

                V[vpos] = ONE;
                for (i = 1; i <= lm - 1; i++) {
                    V[vpos + i]                               = conj(A[(dpos - nb - i) + (j1 + i) * lda]);
                    A[(dpos - nb - i) + (j1 + i) * lda]   = ZERO;
                }
                ctmp = conj(A[(dpos - nb) + j1 * lda]);
                zlarfg(lm, &ctmp, &V[vpos + 1], 1, &TAU[taupos]);
                A[(dpos - nb) + j1 * lda] = ctmp;

                zlarfx("Right", ln - 1, lm, &V[vpos],
                       TAU[taupos],
                       &A[(dpos - nb + 1) + j1 * lda], lda - 1, WORK);
            }
        }

    /*
     * Lower case
     */
    } else {

        vpos   = (sweep % 2) * n + st;
        taupos = (sweep % 2) * n + st;

        if (ttype == 1) {
            lm = ed - st + 1;

            V[vpos] = ONE;
            for (i = 1; i <= lm - 1; i++) {
                V[vpos + i]                          = A[(ofdpos + i) + (st - 1) * lda];
                A[(ofdpos + i) + (st - 1) * lda]     = ZERO;
            }
            zlarfg(lm, &A[ofdpos + (st - 1) * lda], &V[vpos + 1], 1,
                   &TAU[taupos]);

            lm = ed - st + 1;

            zlarfy(uplo, lm, &V[vpos], 1,
                   conj(TAU[taupos]),
                   &A[dpos + st * lda], lda - 1, WORK);

        }

        if (ttype == 3) {
            lm = ed - st + 1;

            zlarfy(uplo, lm, &V[vpos], 1,
                   conj(TAU[taupos]),
                   &A[dpos + st * lda], lda - 1, WORK);

        }

        if (ttype == 2) {
            j1 = ed + 1;
            j2 = (ed + nb < n - 1) ? ed + nb : n - 1;
            ln = ed - st + 1;
            lm = j2 - j1 + 1;

            if (lm > 0) {
                zlarfx("Right", lm, ln, &V[vpos],
                       TAU[taupos], &A[(dpos + nb) + st * lda],
                       lda - 1, WORK);

                vpos   = (sweep % 2) * n + j1;
                taupos = (sweep % 2) * n + j1;

                V[vpos] = ONE;
                for (i = 1; i <= lm - 1; i++) {
                    V[vpos + i]                      = A[(dpos + nb + i) + st * lda];
                    A[(dpos + nb + i) + st * lda]     = ZERO;
                }
                zlarfg(lm, &A[(dpos + nb) + st * lda], &V[vpos + 1], 1,
                       &TAU[taupos]);

                zlarfx("Left", lm, ln - 1, &V[vpos],
                       conj(TAU[taupos]),
                       &A[(dpos + nb - 1) + (st + 1) * lda], lda - 1, WORK);

            }
        }
    }

    return;
}
