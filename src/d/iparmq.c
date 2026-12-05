/**
 * @file iparmq.c
 * @brief IPARMQ returns problem and machine dependent parameters for HSEQR.
 */

#include <math.h>
#include "semicolon_lapack_double.h"

/**
 * This program sets problem and machine dependent parameters
 * useful for xHSEQR and related subroutines for eigenvalue
 * problems. It is called whenever
 * IPARMQ is called with `12<=ispec<=16`
 *
 * @param[in]     ispec  `ispec` specifies which tunable parameter IPARMQ should
 *                       return.
 *                       - `ispec=12`: (INMIN) Matrices of order nmin or less
 *                         are sent directly to xLAHQR, the implicit
 *                         double shift QR algorithm. NMIN must be
 *                         at least 11.
 *                       - `ispec=13`: (INWIN) Size of the deflation window.
 *                         This is best set greater than or equal to
 *                         the number of simultaneous shifts NS.
 *                         Larger matrices benefit from larger deflation
 *                         windows.
 *                       - `ispec=14`: (INIBL) Determines when to stop nibbling and
 *                         invest in an (expensive) multi-shift QR sweep.
 *                         If the aggressive early deflation subroutine
 *                         finds LD converged eigenvalues from an order
 *                         NW deflation window and `LD>(NW*NIBBLE)/100`,
 *                         then the next QR sweep is skipped and early
 *                         deflation is applied immediately to the
 *                         remaining active diagonal block. Setting
 *                         `IPARMQ(ISPEC=14)=0` causes TTQRE to skip a
 *                         multi-shift QR sweep whenever early deflation
 *                         finds a converged eigenvalue. Setting
 *                         `IPARMQ(ISPEC=14)` greater than or equal to 100
 *                         prevents TTQRE from skipping a multi-shift
 *                         QR sweep.
 *                       - `ispec=15`: (NSHFTS) The number of simultaneous shifts in
 *                         a multi-shift QR iteration.
 *                       - `ispec=16`: (IACC22) IPARMQ is set to 0, 1 or 2 with the
 *                         following meanings.
 *                         - 0: During the multi-shift QR/QZ sweep,
 *                           blocked eigenvalue reordering, blocked
 *                           Hessenberg-triangular reduction,
 *                           reflections and/or rotations are not
 *                           accumulated when updating the
 *                           far-from-diagonal matrix entries.
 *                         - 1: During the multi-shift QR/QZ sweep,
 *                           blocked eigenvalue reordering, blocked
 *                           Hessenberg-triangular reduction,
 *                           reflections and/or rotations are
 *                           accumulated, and matrix-matrix
 *                           multiplication is used to update the
 *                           far-from-diagonal matrix entries.
 *                         - 2: During the multi-shift QR/QZ sweep,
 *                           blocked eigenvalue reordering, blocked
 *                           Hessenberg-triangular reduction,
 *                           reflections and/or rotations are
 *                           accumulated, and 2-by-2 block structure
 *                           is exploited during matrix-matrix
 *                           multiplies.
 *                         .
 *                         (If xTRMM is slower than xGEMM, then
 *                         `IPARMQ(ISPEC=16)=1` may be more efficient than
 *                         `IPARMQ(ISPEC=16)=2` despite the greater level of
 *                         arithmetic work implied by the latter choice.)
 *                       - `ispec=17`: (ICOST) An estimate of the relative cost of flops
 *                         within the near-the-diagonal shift chase compared
 *                         to flops within the BLAS calls of a QZ sweep.
 * @param[in]     name   Name of the calling subroutine
 * @param[in]     opts   This is a concatenation of the string arguments to
 *                       TTQRE.
 * @param[in]     n      `n` is the order of the Hessenberg matrix H.
 * @param[in]     ilo
 * @param[in]     ihi    It is assumed that H is already upper triangular
 *                       in rows and columns `1:ilo-1` and `ihi+1:n` (1-based).
 * @param[in]     lwork  The amount of workspace available.
 *
 * @return The requested parameter value, or -1 if `ispec` is invalid.
 *
 * @par Further Details:
 * @rst
 * Little is known about how best to choose these parameters.
 * It is possible to use different values of the parameters
 * for each of CHSEQR, DHSEQR, SHSEQR and ZHSEQR.
 *
 * It is probably best to choose different parameters for
 * different matrices and different parameters at different
 * times during the iteration, but this has not been
 * implemented --- yet.
 *
 * The best choices of most of the parameters depend
 * in an ill-understood way on the relative execution
 * rate of xLAQR3 and xLAQR5 and on the nature of each
 * particular eigenvalue problem. Experiment may be the
 * only practical way to determine which choices are most
 * effective.
 *
 * Following is a list of default values supplied by IPARMQ.
 * These defaults may be adjusted in order to attain better
 * performance in any particular computational environment.
 *
 * .. code-block:: text
 *
 *     IPARMQ(ISPEC=12) The xLAHQR vs xLAQR0 crossover point.
 *                      Default: 75. (Must be at least 11.)
 *
 *     IPARMQ(ISPEC=13) Recommended deflation window size.
 *                      This depends on ILO, IHI and NS, the
 *                      number of simultaneous shifts returned
 *                      by IPARMQ(ISPEC=15).  The default for
 *                      (IHI-ILO+1) <= 500 is NS.  The default
 *                      for (IHI-ILO+1) > 500 is 3*NS/2.
 *
 *     IPARMQ(ISPEC=14) Nibble crossover point.  Default: 14.
 *
 *     IPARMQ(ISPEC=15) Number of simultaneous shifts, NS.
 *                      a multi-shift QR iteration.
 *
 *                      If IHI-ILO+1 is ...
 *
 *                      greater than      ...but less    ... the
 *                      or equal to ...      than        default is
 *
 *                              0               30       NS =   2+
 *                             30               60       NS =   4+
 *                             60              150       NS =  10
 *                            150              590       NS =  **
 *                            590             3000       NS =  64
 *                           3000             6000       NS = 128
 *                           6000             infinity   NS = 256
 *
 *                  (+)  By default matrices of this order are
 *                       passed to the implicit double shift routine
 *                       xLAHQR.  See IPARMQ(ISPEC=12) above.   These
 *                       values of NS are used only in case of a rare
 *                       xLAHQR failure.
 *
 *                  (**) The asterisks (**) indicate an ad-hoc
 *                       function increasing from 10 to 64.
 *
 *     IPARMQ(ISPEC=16) Select structured matrix multiply.
 *                      (See ISPEC=16 above for details.)
 *                      Default: 3.
 *
 *     IPARMQ(ISPEC=17) Relative cost heuristic for blocksize selection.
 *                      Expressed as a percentage.
 *                      Default: 10.
 * @endrst
 */
INT iparmq(
    const INT ispec,
    const char* name,
    const char* opts,
    const INT n,
    const INT ilo,
    const INT ihi,
    const INT lwork)
{
    const INT INMIN = 12;
    const INT INWIN = 13;
    const INT INIBL = 14;
    const INT ISHFTS = 15;
    const INT IACC22 = 16;
    const INT ICOST = 17;

    const INT NMIN = 75;
    const INT K22MIN = 14;
    const INT KACMIN = 14;
    const INT NIBBLE = 14;
    const INT KNWSWP = 500;
    const INT RCOST = 10;
    const f64 TWO = 2.0;

    INT nh = 0, ns = 0;
    INT result;

    (void)opts;
    (void)n;
    (void)lwork;

    /* Set the number simultaneous shifts */
    if (ispec == ISHFTS || ispec == INWIN || ispec == IACC22) {
        nh = ihi - ilo + 1;
        ns = 2;
        if (nh >= 30) {
            ns = 4;
        }
        if (nh >= 60) {
            ns = 10;
        }
        if (nh >= 150) {
            INT log2_nh = (INT)(log((f64)nh) / log(TWO) + 0.5);
            ns = nh / log2_nh;
            if (ns < 10) {
                ns = 10;
            }
        }
        if (nh >= 590) {
            ns = 64;
        }
        if (nh >= 3000) {
            ns = 128;
        }
        if (nh >= 6000) {
            ns = 256;
        }
        ns = ns - (ns % 2);
        if (ns < 2) {
            ns = 2;
        }
    }

    if (ispec == INMIN) {
        /* Matrices of order smaller than NMIN get sent
         * to xLAHQR, the classic double shift algorithm.
         * This must be at least 11. */
        result = NMIN;

    } else if (ispec == INIBL) {
        /* INIBL: skip a multi-shift qr iteration and
         * whenever aggressive early deflation finds
         * at least (NIBBLE*(window size)/100) deflations. */
        result = NIBBLE;

    } else if (ispec == ISHFTS) {
        /* NSHFTS: The number of simultaneous shifts */
        result = ns;

    } else if (ispec == INWIN) {
        /* NW: deflation window size. */
        if (nh <= KNWSWP) {
            result = ns;
        } else {
            result = 3 * ns / 2;
        }

    } else if (ispec == IACC22) {
        /* IACC22: Whether to accumulate reflections
         * before updating the far-from-diagonal elements
         * and whether to use 2-by-2 block structure while
         * doing it.  A small amount of work could be saved
         * by making this choice dependent also upon the
         * NH=IHI-ILO+1. */
        result = 0;

        /* Convert NAME to upper case if the first character is lower case. */
        char subnam[7];
        INT i;
        for (i = 0; i < 6 && name[i] != '\0'; i++) {
            subnam[i] = name[i];
        }
        for (; i < 6; i++) {
            subnam[i] = ' ';
        }
        subnam[6] = '\0';

        /* ASCII character set */
        if (subnam[0] >= 'a' && subnam[0] <= 'z') {
            subnam[0] = subnam[0] - 32;
            for (i = 1; i < 6; i++) {
                if (subnam[i] >= 'a' && subnam[i] <= 'z') {
                    subnam[i] = subnam[i] - 32;
                }
            }
        }

        if ((subnam[1] == 'G' && subnam[2] == 'G' && subnam[3] == 'H' &&
             subnam[4] == 'R' && subnam[5] == 'D') ||
            (subnam[1] == 'G' && subnam[2] == 'G' && subnam[3] == 'H' &&
             subnam[4] == 'D' && subnam[5] == '3')) {
            result = 1;
            if (nh >= K22MIN) {
                result = 2;
            }
        }
        else if (subnam[3] == 'E' && subnam[4] == 'X' && subnam[5] == 'C') {
            if (nh >= KACMIN) {
                result = 1;
            }
            if (nh >= K22MIN) {
                result = 2;
            }
        }
        else if ((subnam[1] == 'H' && subnam[2] == 'S' && subnam[3] == 'E' &&
                  subnam[4] == 'Q' && subnam[5] == 'R') ||
                 (subnam[1] == 'L' && subnam[2] == 'A' && subnam[3] == 'Q' &&
                  subnam[4] == 'R')) {
            if (ns >= KACMIN) {
                result = 1;
            }
            if (ns >= K22MIN) {
                result = 2;
            }
        }

    } else if (ispec == ICOST) {
        /* Relative cost of near-the-diagonal chase vs
         * BLAS updates */
        result = RCOST;

    } else {
        /* invalid value of ispec */
        result = -1;
    }

    return result;
}
