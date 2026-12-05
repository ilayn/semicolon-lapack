/**
 * @file cgesvd.c
 * @brief CGESVD computes the singular value decomposition (SVD) of a complex matrix.
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"

/**
 * CGESVD computes the singular value decomposition (SVD) of a complex
 * `m`-by-`n` matrix `A`, optionally computing the left and/or right singular
 * vectors. The SVD is written
 * @rst
 * .. code-block:: text
 *
 *     A = U * SIGMA * conjugate-transpose(V)
 * @endrst
 * where SIGMA is an `m`-by-`n` matrix which is zero except for its
 * `min(m,n)` diagonal elements, U is an `m`-by-`m` unitary matrix, and
 * V is an `n`-by-`n` unitary matrix. The diagonal elements of SIGMA
 * are the singular values of `A`; they are real and non-negative, and
 * are returned in descending order. The first `min(m,n)` columns of
 * U and V are the left and right singular vectors of `A`.
 *
 * Note that the routine returns `V**H`, not V.
 *
 * @param[in]     jobu   Specifies options for computing all or part of the matrix U:
 *                       - `'A'`: all `m` columns of U are returned in array `U`;
 *                       - `'S'`: the first `min(m,n)` columns of U (the left singular
 *                         vectors) are returned in the array `U`;
 *                       - `'O'`: the first `min(m,n)` columns of U (the left singular
 *                         vectors) are overwritten on the array `A`;
 *                       - `'N'`: no columns of U (no left singular vectors) are
 *                         computed.
 * @param[in]     jobvt  Specifies options for computing all or part of the matrix
 *                       `V**H`:
 *                       - `'A'`: all `n` rows of `V**H` are returned in the array `VT`;
 *                       - `'S'`: the first `min(m,n)` rows of `V**H` (the right singular
 *                         vectors) are returned in the array `VT`;
 *                       - `'O'`: the first `min(m,n)` rows of `V**H` (the right singular
 *                         vectors) are overwritten on the array `A`;
 *                       - `'N'`: no rows of `V**H` (no right singular vectors) are
 *                         computed.
 *                       .
 *                       `jobvt` and `jobu` cannot both be `'O'`.
 * @param[in]     m      The number of rows of the input matrix `A`. `m>=0`.
 * @param[in]     n      The number of columns of the input matrix `A`. `n>=0`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the `m`-by-`n` matrix `A`.
 *                       On exit,
 *                       if `jobu='O'`, `A` is overwritten with the first `min(m,n)`
 *                       columns of U (the left singular vectors,
 *                       stored columnwise);
 *                       if `jobvt='O'`, `A` is overwritten with the first `min(m,n)`
 *                       rows of `V**H` (the right singular vectors,
 *                       stored rowwise);
 *                       if `jobu!='O'` and `jobvt!='O'`, the contents of `A`
 *                       are destroyed.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    S      Array of dimension (`min(m,n)`).
 *                       The singular values of `A`, sorted so that `S[i]>=S[i+1]`.
 * @param[out]    U      Array of dimension (`ldu`, UCOL).
 *                       (`ldu`, `m`) if `jobu='A'` or (`ldu`, `min(m,n)`) if `jobu='S'`.
 *                       If `jobu='A'`, `U` contains the `m`-by-`m` unitary matrix U;
 *                       if `jobu='S'`, `U` contains the first `min(m,n)` columns of U
 *                       (the left singular vectors, stored columnwise);
 *                       if `jobu='N'` or `'O'`, `U` is not referenced.
 * @param[in]     ldu    The leading dimension of the array `U`. `ldu>=1`; if
 *                       `jobu='S'` or `'A'`, `ldu>=m`.
 * @param[out]    VT     Array of dimension (`ldvt`, `n`).
 *                       If `jobvt='A'`, `VT` contains the `n`-by-`n` unitary matrix
 *                       `V**H`;
 *                       if `jobvt='S'`, `VT` contains the first `min(m,n)` rows of
 *                       `V**H` (the right singular vectors, stored rowwise);
 *                       if `jobvt='N'` or `'O'`, `VT` is not referenced.
 * @param[in]     ldvt   The leading dimension of the array `VT`. `ldvt>=1`; if
 *                       `jobvt='A'`, `ldvt>=n`; if `jobvt='S'`, `ldvt>=min(m,n)`.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`. `lwork>=max(1,2*min(m,n)+max(m,n))`.
 *                       For good performance, `lwork` should generally be larger.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork  Array of dimension (5*`min(m,n)`).
 *                       On exit, if `info>0`, `rwork[0:min(m,n)-2]` contains the
 *                       unconverged superdiagonal elements of an upper bidiagonal
 *                       matrix B whose diagonal is in `S` (not necessarily sorted).
 *                       B satisfies `A = U * B * VT`, so it has the same singular
 *                       values as `A`, and singular vectors related by `U` and `VT`.
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info>0`: if CBDSQR did not converge, `info` specifies how many
 *                         superdiagonals of an intermediate bidiagonal form B
 *                         did not converge to zero. See the description of `rwork`
 *                         above for details.
 */
void cgesvd(const char* jobu, const char* jobvt,
            const INT m, const INT n,
            c64* restrict A, const INT lda,
            f32* restrict S,
            c64* restrict U, const INT ldu,
            c64* restrict VT, const INT ldvt,
            c64* restrict work, const INT lwork,
            f32* restrict rwork, INT* info)
{
    static const f32 ZERO = 0.0f;
    static const f32 ONE = 1.0f;
    static const c64 CZERO = CMPLXF(0.0f, 0.0f);
    static const c64 CONE = CMPLXF(1.0f, 0.0f);

    #define MAX3(a, b, c) ((a) > (b) ? ((a) > (c) ? (a) : (c)) : ((b) > (c) ? (b) : (c)))

    INT wntua, wntus, wntuas, wntuo, wntun;
    INT wntva, wntvs, wntvas, wntvo, wntvn;
    INT lquery, minmn, mnthr;
    INT minwrk, maxwrk, wrkbl = 0;
    INT lwork_zgeqrf, lwork_zungqr_n, lwork_zungqr_m;
    INT lwork_zgebrd, lwork_zungbr_p, lwork_zungbr_q;
    INT lwork_zgelqf, lwork_zunglq_n, lwork_zunglq_m;
    INT ie = 0, irwork, itau, itauq, itaup, iwork, ir, iu, chunk, blk;
    INT i, ierr, iscl, ncu, ncvt, nru, nrvt;
    INT ldwrkr, ldwrku;
    f32 anrm, bignum, eps, smlnum;
    f32 dum[1];
    c64 cdum[1];

    wntua = (jobu[0] == 'A' || jobu[0] == 'a');
    wntus = (jobu[0] == 'S' || jobu[0] == 's');
    wntuas = wntua || wntus;
    wntuo = (jobu[0] == 'O' || jobu[0] == 'o');
    wntun = (jobu[0] == 'N' || jobu[0] == 'n');

    wntva = (jobvt[0] == 'A' || jobvt[0] == 'a');
    wntvs = (jobvt[0] == 'S' || jobvt[0] == 's');
    wntvas = wntva || wntvs;
    wntvo = (jobvt[0] == 'O' || jobvt[0] == 'o');
    wntvn = (jobvt[0] == 'N' || jobvt[0] == 'n');

    lquery = (lwork == -1);
    minmn = (m < n) ? m : n;

    /* Test the input arguments */
    *info = 0;
    if (!(wntua || wntus || wntuo || wntun)) {
        *info = -1;
    } else if (!(wntva || wntvs || wntvo || wntvn) || (wntvo && wntuo)) {
        *info = -2;
    } else if (m < 0) {
        *info = -3;
    } else if (n < 0) {
        *info = -4;
    } else if (lda < ((1 > m) ? 1 : m)) {
        *info = -6;
    } else if (ldu < 1 || (wntuas && ldu < m)) {
        *info = -9;
    } else if (ldvt < 1 || (wntva && ldvt < n) || (wntvs && ldvt < minmn)) {
        *info = -11;
    }

    /* Compute workspace */
    if (*info == 0) {
        minwrk = 1;
        maxwrk = 1;

        if (m >= n && minmn > 0) {
            mnthr = lapack_get_mnthr("GESVD", m, n);

            /* Compute space needed for CGEQRF */
            cgeqrf(m, n, NULL, lda, NULL, cdum, -1, &ierr);
            lwork_zgeqrf = (INT)crealf(cdum[0]);
            cungqr(m, n, n, NULL, lda, NULL, cdum, -1, &ierr);
            lwork_zungqr_n = (INT)crealf(cdum[0]);
            cungqr(m, m, n, NULL, lda, NULL, cdum, -1, &ierr);
            lwork_zungqr_m = (INT)crealf(cdum[0]);
            cgebrd(n, n, NULL, lda, NULL, NULL, NULL, NULL, cdum, -1, &ierr);
            lwork_zgebrd = (INT)crealf(cdum[0]);
            cungbr("P", n, n, n, NULL, lda, NULL, cdum, -1, &ierr);
            lwork_zungbr_p = (INT)crealf(cdum[0]);
            cungbr("Q", n, n, n, NULL, lda, NULL, cdum, -1, &ierr);
            lwork_zungbr_q = (INT)crealf(cdum[0]);

            if (m >= mnthr) {
                if (wntun) {
                    /* Path 1 (M much larger than N, JOBU='N') */
                    maxwrk = n + lwork_zgeqrf;
                    maxwrk = (maxwrk > 2*n + lwork_zgebrd) ? maxwrk : 2*n + lwork_zgebrd;
                    if (wntvo || wntvas) {
                        maxwrk = (maxwrk > 2*n + lwork_zungbr_p) ? maxwrk : 2*n + lwork_zungbr_p;
                    }
                    minwrk = 3*n;
                } else if (wntuo && wntvn) {
                    /* Path 2 (M much larger than N, JOBU='O', JOBVT='N') */
                    wrkbl = n + lwork_zgeqrf;
                    wrkbl = (wrkbl > n + lwork_zungqr_n) ? wrkbl : n + lwork_zungqr_n;
                    wrkbl = (wrkbl > 2*n + lwork_zgebrd) ? wrkbl : 2*n + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_q) ? wrkbl : 2*n + lwork_zungbr_q;
                    maxwrk = (n*n + wrkbl > n*n + m*n) ? n*n + wrkbl : n*n + m*n;
                    minwrk = 2*n + m;
                } else if (wntuo && wntvas) {
                    /*
                     * Path 3 (M much larger than N, JOBU='O', JOBVT='S' or
                     * 'A')
                     */
                    wrkbl = n + lwork_zgeqrf;
                    wrkbl = (wrkbl > n + lwork_zungqr_n) ? wrkbl : n + lwork_zungqr_n;
                    wrkbl = (wrkbl > 2*n + lwork_zgebrd) ? wrkbl : 2*n + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_q) ? wrkbl : 2*n + lwork_zungbr_q;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_p) ? wrkbl : 2*n + lwork_zungbr_p;
                    maxwrk = (n*n + wrkbl > n*n + m*n) ? n*n + wrkbl : n*n + m*n;
                    minwrk = 2*n + m;
                } else if (wntus && wntvn) {
                    /* Path 4 (M much larger than N, JOBU='S', JOBVT='N') */
                    wrkbl = n + lwork_zgeqrf;
                    wrkbl = (wrkbl > n + lwork_zungqr_n) ? wrkbl : n + lwork_zungqr_n;
                    wrkbl = (wrkbl > 2*n + lwork_zgebrd) ? wrkbl : 2*n + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_q) ? wrkbl : 2*n + lwork_zungbr_q;
                    maxwrk = n*n + wrkbl;
                    minwrk = 2*n + m;
                } else if (wntus && wntvo) {
                    /* Path 5 (M much larger than N, JOBU='S', JOBVT='O') */
                    wrkbl = n + lwork_zgeqrf;
                    wrkbl = (wrkbl > n + lwork_zungqr_n) ? wrkbl : n + lwork_zungqr_n;
                    wrkbl = (wrkbl > 2*n + lwork_zgebrd) ? wrkbl : 2*n + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_q) ? wrkbl : 2*n + lwork_zungbr_q;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_p) ? wrkbl : 2*n + lwork_zungbr_p;
                    maxwrk = 2*n*n + wrkbl;
                    minwrk = 2*n + m;
                } else if (wntus && wntvas) {
                    /*
                     * Path 6 (M much larger than N, JOBU='S', JOBVT='S' or
                     * 'A')
                     */
                    wrkbl = n + lwork_zgeqrf;
                    wrkbl = (wrkbl > n + lwork_zungqr_n) ? wrkbl : n + lwork_zungqr_n;
                    wrkbl = (wrkbl > 2*n + lwork_zgebrd) ? wrkbl : 2*n + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_q) ? wrkbl : 2*n + lwork_zungbr_q;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_p) ? wrkbl : 2*n + lwork_zungbr_p;
                    maxwrk = n*n + wrkbl;
                    minwrk = 2*n + m;
                } else if (wntua && wntvn) {
                    /* Path 7 (M much larger than N, JOBU='A', JOBVT='N') */
                    wrkbl = n + lwork_zgeqrf;
                    wrkbl = (wrkbl > n + lwork_zungqr_m) ? wrkbl : n + lwork_zungqr_m;
                    wrkbl = (wrkbl > 2*n + lwork_zgebrd) ? wrkbl : 2*n + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_q) ? wrkbl : 2*n + lwork_zungbr_q;
                    maxwrk = n*n + wrkbl;
                    minwrk = 2*n + m;
                } else if (wntua && wntvo) {
                    /* Path 8 (M much larger than N, JOBU='A', JOBVT='O') */
                    wrkbl = n + lwork_zgeqrf;
                    wrkbl = (wrkbl > n + lwork_zungqr_m) ? wrkbl : n + lwork_zungqr_m;
                    wrkbl = (wrkbl > 2*n + lwork_zgebrd) ? wrkbl : 2*n + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_q) ? wrkbl : 2*n + lwork_zungbr_q;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_p) ? wrkbl : 2*n + lwork_zungbr_p;
                    maxwrk = 2*n*n + wrkbl;
                    minwrk = 2*n + m;
                } else if (wntua && wntvas) {
                    /*
                     * Path 9 (M much larger than N, JOBU='A', JOBVT='S' or
                     * 'A')
                     */
                    wrkbl = n + lwork_zgeqrf;
                    wrkbl = (wrkbl > n + lwork_zungqr_m) ? wrkbl : n + lwork_zungqr_m;
                    wrkbl = (wrkbl > 2*n + lwork_zgebrd) ? wrkbl : 2*n + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_q) ? wrkbl : 2*n + lwork_zungbr_q;
                    wrkbl = (wrkbl > 2*n + lwork_zungbr_p) ? wrkbl : 2*n + lwork_zungbr_p;
                    maxwrk = n*n + wrkbl;
                    minwrk = 2*n + m;
                }
            } else {
                /* Path 10 (M at least N, but not much larger) */
                cgebrd(m, n, NULL, lda, NULL, NULL, NULL, NULL, cdum, -1, &ierr);
                lwork_zgebrd = (INT)crealf(cdum[0]);
                maxwrk = 2*n + lwork_zgebrd;
                if (wntus || wntuo) {
                    cungbr("Q", m, n, n, NULL, lda, NULL, cdum, -1, &ierr);
                    lwork_zungbr_q = (INT)crealf(cdum[0]);
                    maxwrk = (maxwrk > 2*n + lwork_zungbr_q) ? maxwrk : 2*n + lwork_zungbr_q;
                }
                if (wntua) {
                    cungbr("Q", m, m, n, NULL, lda, NULL, cdum, -1, &ierr);
                    lwork_zungbr_q = (INT)crealf(cdum[0]);
                    maxwrk = (maxwrk > 2*n + lwork_zungbr_q) ? maxwrk : 2*n + lwork_zungbr_q;
                }
                if (!wntvn) {
                    maxwrk = (maxwrk > 2*n + lwork_zungbr_p) ? maxwrk : 2*n + lwork_zungbr_p;
                }
                minwrk = 2*n + m;
            }
        } else if (minmn > 0) {
            mnthr = lapack_get_mnthr("GESVD", m, n);

            /* Compute space needed for CGELQF */
            cgelqf(m, n, NULL, lda, NULL, cdum, -1, &ierr);
            lwork_zgelqf = (INT)crealf(cdum[0]);
            cunglq(n, n, m, NULL, n, NULL, cdum, -1, &ierr);
            lwork_zunglq_n = (INT)crealf(cdum[0]);
            cunglq(m, n, m, NULL, lda, NULL, cdum, -1, &ierr);
            lwork_zunglq_m = (INT)crealf(cdum[0]);
            cgebrd(m, m, NULL, lda, NULL, NULL, NULL, NULL, cdum, -1, &ierr);
            lwork_zgebrd = (INT)crealf(cdum[0]);
            cungbr("P", m, m, m, NULL, n, NULL, cdum, -1, &ierr);
            lwork_zungbr_p = (INT)crealf(cdum[0]);
            cungbr("Q", m, m, m, NULL, n, NULL, cdum, -1, &ierr);
            lwork_zungbr_q = (INT)crealf(cdum[0]);

            if (n >= mnthr) {
                if (wntvn) {
                    /* Path 1t(N much larger than M, JOBVT='N') */
                    maxwrk = m + lwork_zgelqf;
                    maxwrk = (maxwrk > 2*m + lwork_zgebrd) ? maxwrk : 2*m + lwork_zgebrd;
                    if (wntuo || wntuas) {
                        maxwrk = (maxwrk > 2*m + lwork_zungbr_q) ? maxwrk : 2*m + lwork_zungbr_q;
                    }
                    minwrk = 3*m;
                } else if (wntvo && wntun) {
                    /* Path 2t(N much larger than M, JOBU='N', JOBVT='O') */
                    wrkbl = m + lwork_zgelqf;
                    wrkbl = (wrkbl > m + lwork_zunglq_m) ? wrkbl : m + lwork_zunglq_m;
                    wrkbl = (wrkbl > 2*m + lwork_zgebrd) ? wrkbl : 2*m + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_p) ? wrkbl : 2*m + lwork_zungbr_p;
                    maxwrk = (m*m + wrkbl > m*m + m*n) ? m*m + wrkbl : m*m + m*n;
                    minwrk = 2*m + n;
                } else if (wntvo && wntuas) {
                    /*
                     * Path 3t(N much larger than M, JOBU='S' or 'A',
                     * JOBVT='O')
                     */
                    wrkbl = m + lwork_zgelqf;
                    wrkbl = (wrkbl > m + lwork_zunglq_m) ? wrkbl : m + lwork_zunglq_m;
                    wrkbl = (wrkbl > 2*m + lwork_zgebrd) ? wrkbl : 2*m + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_p) ? wrkbl : 2*m + lwork_zungbr_p;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_q) ? wrkbl : 2*m + lwork_zungbr_q;
                    maxwrk = (m*m + wrkbl > m*m + m*n) ? m*m + wrkbl : m*m + m*n;
                    minwrk = 2*m + n;
                } else if (wntvs && wntun) {
                    /* Path 4t(N much larger than M, JOBU='N', JOBVT='S') */
                    wrkbl = m + lwork_zgelqf;
                    wrkbl = (wrkbl > m + lwork_zunglq_m) ? wrkbl : m + lwork_zunglq_m;
                    wrkbl = (wrkbl > 2*m + lwork_zgebrd) ? wrkbl : 2*m + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_p) ? wrkbl : 2*m + lwork_zungbr_p;
                    maxwrk = m*m + wrkbl;
                    minwrk = 2*m + n;
                } else if (wntvs && wntuo) {
                    /* Path 5t(N much larger than M, JOBU='O', JOBVT='S') */
                    wrkbl = m + lwork_zgelqf;
                    wrkbl = (wrkbl > m + lwork_zunglq_m) ? wrkbl : m + lwork_zunglq_m;
                    wrkbl = (wrkbl > 2*m + lwork_zgebrd) ? wrkbl : 2*m + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_p) ? wrkbl : 2*m + lwork_zungbr_p;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_q) ? wrkbl : 2*m + lwork_zungbr_q;
                    maxwrk = 2*m*m + wrkbl;
                    minwrk = 2*m + n;
                } else if (wntvs && wntuas) {
                    /*
                     * Path 6t(N much larger than M, JOBU='S' or 'A',
                     * JOBVT='S')
                     */
                    wrkbl = m + lwork_zgelqf;
                    wrkbl = (wrkbl > m + lwork_zunglq_m) ? wrkbl : m + lwork_zunglq_m;
                    wrkbl = (wrkbl > 2*m + lwork_zgebrd) ? wrkbl : 2*m + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_p) ? wrkbl : 2*m + lwork_zungbr_p;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_q) ? wrkbl : 2*m + lwork_zungbr_q;
                    maxwrk = m*m + wrkbl;
                    minwrk = 2*m + n;
                } else if (wntva && wntun) {
                    /* Path 7t(N much larger than M, JOBU='N', JOBVT='A') */
                    wrkbl = m + lwork_zgelqf;
                    wrkbl = (wrkbl > m + lwork_zunglq_n) ? wrkbl : m + lwork_zunglq_n;
                    wrkbl = (wrkbl > 2*m + lwork_zgebrd) ? wrkbl : 2*m + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_p) ? wrkbl : 2*m + lwork_zungbr_p;
                    maxwrk = m*m + wrkbl;
                    minwrk = 2*m + n;
                } else if (wntva && wntuo) {
                    /* Path 8t(N much larger than M, JOBU='O', JOBVT='A') */
                    wrkbl = m + lwork_zgelqf;
                    wrkbl = (wrkbl > m + lwork_zunglq_n) ? wrkbl : m + lwork_zunglq_n;
                    wrkbl = (wrkbl > 2*m + lwork_zgebrd) ? wrkbl : 2*m + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_p) ? wrkbl : 2*m + lwork_zungbr_p;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_q) ? wrkbl : 2*m + lwork_zungbr_q;
                    maxwrk = 2*m*m + wrkbl;
                    minwrk = 2*m + n;
                } else if (wntva && wntuas) {
                    /*
                     * Path 9t(N much larger than M, JOBU='S' or 'A',
                     * JOBVT='A')
                     */
                    wrkbl = m + lwork_zgelqf;
                    wrkbl = (wrkbl > m + lwork_zunglq_n) ? wrkbl : m + lwork_zunglq_n;
                    wrkbl = (wrkbl > 2*m + lwork_zgebrd) ? wrkbl : 2*m + lwork_zgebrd;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_p) ? wrkbl : 2*m + lwork_zungbr_p;
                    wrkbl = (wrkbl > 2*m + lwork_zungbr_q) ? wrkbl : 2*m + lwork_zungbr_q;
                    maxwrk = m*m + wrkbl;
                    minwrk = 2*m + n;
                }
            } else {
                /* Path 10t (N greater than M, but not much larger) */
                cgebrd(m, n, NULL, lda, NULL, NULL, NULL, NULL, cdum, -1, &ierr);
                lwork_zgebrd = (INT)crealf(cdum[0]);
                maxwrk = 2*m + lwork_zgebrd;
                if (wntvs || wntvo) {
                    cungbr("P", m, n, m, NULL, n, NULL, cdum, -1, &ierr);
                    lwork_zungbr_p = (INT)crealf(cdum[0]);
                    maxwrk = (maxwrk > 2*m + lwork_zungbr_p) ? maxwrk : 2*m + lwork_zungbr_p;
                }
                if (wntva) {
                    cungbr("P", n, n, m, NULL, n, NULL, cdum, -1, &ierr);
                    lwork_zungbr_p = (INT)crealf(cdum[0]);
                    maxwrk = (maxwrk > 2*m + lwork_zungbr_p) ? maxwrk : 2*m + lwork_zungbr_p;
                }
                if (!wntun) {
                    maxwrk = (maxwrk > 2*m + lwork_zungbr_q) ? maxwrk : 2*m + lwork_zungbr_q;
                }
                minwrk = 2*m + n;
            }
        }
        maxwrk = (maxwrk > minwrk) ? maxwrk : minwrk;
        work[0] = CMPLXF(sroundup_lwork(maxwrk), 0.0f);

        if (lwork < minwrk && !lquery) {
            *info = -13;
        }
    }

    if (*info != 0) {
        xerbla("CGESVD", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (m == 0 || n == 0) {
        return;
    }

    /* Get machine constants */
    eps = slamch("P");
    smlnum = sqrtf(slamch("S")) / eps;
    bignum = ONE / smlnum;

    /* Scale A if max element outside range [SMLNUM, BIGNUM] */
    anrm = clange("M", m, n, A, lda, dum);
    iscl = 0;
    if (anrm > ZERO && anrm < smlnum) {
        iscl = 1;
        clascl("G", 0, 0, anrm, smlnum, m, n, A, lda, &ierr);
    } else if (anrm > bignum) {
        iscl = 1;
        clascl("G", 0, 0, anrm, bignum, m, n, A, lda, &ierr);
    }

    mnthr = lapack_get_mnthr("GESVD", m, n);

    if (m >= n) {
        /*
         * A has at least as many rows as columns. If A has sufficiently
         * more rows than columns, first reduce using the QR
         * decomposition (if sufficient workspace available)
         */
        if (m >= mnthr) {
            if (wntun) {
                /*
                 * Path 1 (M much larger than N, JOBU='N')
                 * No left singular vectors to be computed
                 */
                itau = 0;
                iwork = itau + n;

                cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                if (n > 1) {
                    claset("L", n - 1, n - 1, CZERO, CZERO, &A[1], lda);
                }
                ie = 0;
                itauq = 0;
                itaup = itauq + n;
                iwork = itaup + n;

                cgebrd(n, n, A, lda, S, &rwork[ie], &work[itauq], &work[itaup],
                       &work[iwork], lwork - iwork, &ierr);
                ncvt = 0;
                if (wntvo || wntvas) {
                    cungbr("P", n, n, n, A, lda, &work[itaup], &work[iwork],
                           lwork - iwork, &ierr);
                    ncvt = n;
                }
                irwork = ie + n;

                cbdsqr("U", n, ncvt, 0, 0, S, &rwork[ie], A, lda,
                       NULL, 1, NULL, 1, &rwork[irwork], info);

                if (wntvas) {
                    clacpy("F", n, n, A, lda, VT, ldvt);
                }
            } else if (wntuo && wntvn) {
                /*
                 * Path 2 (M much larger than N, JOBU='O', JOBVT='N')
                 * N left singular vectors to be overwritten on A and
                 * no right singular vectors to be computed
                 */
                if (lwork >= n*n + 3*n) {
                    ir = 0;
                    if (lwork >= ((wrkbl > lda*n) ? wrkbl : lda*n) + lda*n) {
                        ldwrku = lda;
                        ldwrkr = lda;
                    } else if (lwork >= ((wrkbl > lda*n) ? wrkbl : lda*n) + n*n) {
                        ldwrku = lda;
                        ldwrkr = n;
                    } else {
                        ldwrku = (lwork - n*n) / n;
                        ldwrkr = n;
                    }
                    itau = ir + ldwrkr * n;
                    iwork = itau + n;

                    cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                    clacpy("U", n, n, A, lda, &work[ir], ldwrkr);
                    claset("L", n - 1, n - 1, CZERO, CZERO, &work[ir + 1], ldwrkr);
                    cungqr(m, n, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                    ie = 0;
                    itauq = itau;
                    itaup = itauq + n;
                    iwork = itaup + n;

                    cgebrd(n, n, &work[ir], ldwrkr, S, &rwork[ie], &work[itauq],
                           &work[itaup], &work[iwork], lwork - iwork, &ierr);
                    cungbr("Q", n, n, n, &work[ir], ldwrkr, &work[itauq],
                           &work[iwork], lwork - iwork, &ierr);
                    irwork = ie + n;

                    cbdsqr("U", n, 0, n, 0, S, &rwork[ie], NULL, 1,
                           &work[ir], ldwrkr, NULL, 1, &rwork[irwork], info);
                    iu = itauq;

                    for (i = 0; i < m; i += ldwrku) {
                        chunk = ((m - i) < ldwrku) ? (m - i) : ldwrku;
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    chunk, n, n, &CONE, &A[i], lda,
                                    &work[ir], ldwrkr, &CZERO, &work[iu], ldwrku);
                        clacpy("F", chunk, n, &work[iu], ldwrku, &A[i], lda);
                    }
                } else {
                    ie = 0;
                    itauq = 0;
                    itaup = itauq + n;
                    iwork = itaup + n;

                    cgebrd(m, n, A, lda, S, &rwork[ie], &work[itauq],
                           &work[itaup], &work[iwork], lwork - iwork, &ierr);
                    cungbr("Q", m, n, n, A, lda, &work[itauq],
                           &work[iwork], lwork - iwork, &ierr);
                    irwork = ie + n;

                    cbdsqr("U", n, 0, m, 0, S, &rwork[ie], NULL, 1,
                           A, lda, NULL, 1, &rwork[irwork], info);
                }
            } else if (wntuo && wntvas) {
                /*
                 * Path 3 (M much larger than N, JOBU='O', JOBVT='S' or 'A')
                 * N left singular vectors to be overwritten on A and
                 * N right singular vectors to be computed in VT
                 */
                if (lwork >= n*n + 3*n) {
                    ir = 0;
                    if (lwork >= ((wrkbl > lda*n) ? wrkbl : lda*n) + lda*n) {
                        ldwrku = lda;
                        ldwrkr = lda;
                    } else if (lwork >= ((wrkbl > lda*n) ? wrkbl : lda*n) + n*n) {
                        ldwrku = lda;
                        ldwrkr = n;
                    } else {
                        ldwrku = (lwork - n*n) / n;
                        ldwrkr = n;
                    }
                    itau = ir + ldwrkr * n;
                    iwork = itau + n;

                    cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                    clacpy("U", n, n, A, lda, VT, ldvt);
                    if (n > 1) {
                        claset("L", n - 1, n - 1, CZERO, CZERO, &VT[1], ldvt);
                    }
                    cungqr(m, n, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                    ie = 0;
                    itauq = itau;
                    itaup = itauq + n;
                    iwork = itaup + n;

                    cgebrd(n, n, VT, ldvt, S, &rwork[ie], &work[itauq],
                           &work[itaup], &work[iwork], lwork - iwork, &ierr);
                    clacpy("L", n, n, VT, ldvt, &work[ir], ldwrkr);
                    cungbr("Q", n, n, n, &work[ir], ldwrkr, &work[itauq],
                           &work[iwork], lwork - iwork, &ierr);
                    cungbr("P", n, n, n, VT, ldvt, &work[itaup],
                           &work[iwork], lwork - iwork, &ierr);
                    irwork = ie + n;

                    cbdsqr("U", n, n, n, 0, S, &rwork[ie], VT, ldvt,
                           &work[ir], ldwrkr, NULL, 1, &rwork[irwork], info);
                    iu = itauq;

                    for (i = 0; i < m; i += ldwrku) {
                        chunk = ((m - i) < ldwrku) ? (m - i) : ldwrku;
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    chunk, n, n, &CONE, &A[i], lda,
                                    &work[ir], ldwrkr, &CZERO, &work[iu], ldwrku);
                        clacpy("F", chunk, n, &work[iu], ldwrku, &A[i], lda);
                    }
                } else {
                    itau = 0;
                    iwork = itau + n;

                    cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                    clacpy("U", n, n, A, lda, VT, ldvt);
                    if (n > 1) {
                        claset("L", n - 1, n - 1, CZERO, CZERO, &VT[1], ldvt);
                    }
                    cungqr(m, n, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                    ie = 0;
                    itauq = itau;
                    itaup = itauq + n;
                    iwork = itaup + n;

                    cgebrd(n, n, VT, ldvt, S, &rwork[ie], &work[itauq],
                           &work[itaup], &work[iwork], lwork - iwork, &ierr);
                    cunmbr("Q", "R", "N", m, n, n, VT, ldvt, &work[itauq],
                           A, lda, &work[iwork], lwork - iwork, &ierr);
                    cungbr("P", n, n, n, VT, ldvt, &work[itaup],
                           &work[iwork], lwork - iwork, &ierr);
                    irwork = ie + n;

                    cbdsqr("U", n, n, m, 0, S, &rwork[ie], VT, ldvt,
                           A, lda, NULL, 1, &rwork[irwork], info);
                }
            } else if (wntus) {
                if (wntvn) {
                    /*
                     * Path 4 (M much larger than N, JOBU='S', JOBVT='N')
                     * N left singular vectors to be computed in U and
                     * no right singular vectors to be computed
                     */
                    if (lwork >= n*n + 3*n) {
                        ir = 0;
                        ldwrkr = (lwork >= wrkbl + lda*n) ? lda : n;
                        itau = ir + ldwrkr * n;
                        iwork = itau + n;

                        cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", n, n, A, lda, &work[ir], ldwrkr);
                        claset("L", n - 1, n - 1, CZERO, CZERO, &work[ir + 1], ldwrkr);
                        cungqr(m, n, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;

                        cgebrd(n, n, &work[ir], ldwrkr, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cungbr("Q", n, n, n, &work[ir], ldwrkr, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + n;

                        cbdsqr("U", n, 0, n, 0, S, &rwork[ie], NULL, 1,
                               &work[ir], ldwrkr, NULL, 1, &rwork[irwork], info);

                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n, n, &CONE, A, lda, &work[ir], ldwrkr, &CZERO, U, ldu);
                    } else {
                        itau = 0;
                        iwork = itau + n;

                        cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, n, A, lda, U, ldu);
                        cungqr(m, n, n, U, ldu, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;

                        if (n > 1) {
                            claset("L", n - 1, n - 1, CZERO, CZERO, &A[1], lda);
                        }
                        cgebrd(n, n, A, lda, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cunmbr("Q", "R", "N", m, n, n, A, lda, &work[itauq],
                               U, ldu, &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + n;

                        cbdsqr("U", n, 0, m, 0, S, &rwork[ie], NULL, 1,
                               U, ldu, NULL, 1, &rwork[irwork], info);
                    }
                } else if (wntvo) {
                    /*
                     * Path 5 (M much larger than N, JOBU='S', JOBVT='O')
                     * N left singular vectors to be computed in U and
                     * N right singular vectors to be overwritten on A
                     */
                    if (lwork >= 2*n*n + 3*n) {
                        iu = 0;
                        if (lwork >= wrkbl + 2*lda*n) {
                            ldwrku = lda;
                            ir = iu + ldwrku * n;
                            ldwrkr = lda;
                        } else if (lwork >= wrkbl + (lda + n)*n) {
                            ldwrku = lda;
                            ir = iu + ldwrku * n;
                            ldwrkr = n;
                        } else {
                            ldwrku = n;
                            ir = iu + ldwrku * n;
                            ldwrkr = n;
                        }
                        itau = ir + ldwrkr * n;
                        iwork = itau + n;

                        cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", n, n, A, lda, &work[iu], ldwrku);
                        claset("L", n - 1, n - 1, CZERO, CZERO, &work[iu + 1], ldwrku);
                        cungqr(m, n, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;

                        cgebrd(n, n, &work[iu], ldwrku, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", n, n, &work[iu], ldwrku, &work[ir], ldwrkr);
                        cungbr("Q", n, n, n, &work[iu], ldwrku, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        cungbr("P", n, n, n, &work[ir], ldwrkr, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + n;

                        cbdsqr("U", n, n, n, 0, S, &rwork[ie], &work[ir], ldwrkr,
                               &work[iu], ldwrku, NULL, 1, &rwork[irwork], info);

                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n, n, &CONE, A, lda, &work[iu], ldwrku, &CZERO, U, ldu);
                        clacpy("F", n, n, &work[ir], ldwrkr, A, lda);
                    } else {
                        itau = 0;
                        iwork = itau + n;

                        cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, n, A, lda, U, ldu);
                        cungqr(m, n, n, U, ldu, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;

                        if (n > 1) {
                            claset("L", n - 1, n - 1, CZERO, CZERO, &A[1], lda);
                        }
                        cgebrd(n, n, A, lda, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cunmbr("Q", "R", "N", m, n, n, A, lda, &work[itauq],
                               U, ldu, &work[iwork], lwork - iwork, &ierr);
                        cungbr("P", n, n, n, A, lda, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + n;

                        cbdsqr("U", n, n, m, 0, S, &rwork[ie], A, lda,
                               U, ldu, NULL, 1, &rwork[irwork], info);
                    }
                } else if (wntvas) {
                    /*
                     * Path 6 (M much larger than N, JOBU='S', JOBVT='S'
                     * or 'A')
                     * N left singular vectors to be computed in U and
                     * N right singular vectors to be computed in VT
                     */
                    if (lwork >= n*n + 3*n) {
                        iu = 0;
                        ldwrku = (lwork >= wrkbl + lda*n) ? lda : n;
                        itau = iu + ldwrku * n;
                        iwork = itau + n;

                        cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", n, n, A, lda, &work[iu], ldwrku);
                        claset("L", n - 1, n - 1, CZERO, CZERO, &work[iu + 1], ldwrku);
                        cungqr(m, n, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;

                        cgebrd(n, n, &work[iu], ldwrku, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", n, n, &work[iu], ldwrku, VT, ldvt);
                        cungbr("Q", n, n, n, &work[iu], ldwrku, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        cungbr("P", n, n, n, VT, ldvt, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + n;

                        cbdsqr("U", n, n, n, 0, S, &rwork[ie], VT, ldvt,
                               &work[iu], ldwrku, NULL, 1, &rwork[irwork], info);

                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n, n, &CONE, A, lda, &work[iu], ldwrku, &CZERO, U, ldu);
                    } else {
                        itau = 0;
                        iwork = itau + n;

                        cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, n, A, lda, U, ldu);
                        cungqr(m, n, n, U, ldu, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        clacpy("U", n, n, A, lda, VT, ldvt);
                        if (n > 1) {
                            claset("L", n - 1, n - 1, CZERO, CZERO, &VT[1], ldvt);
                        }

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;

                        cgebrd(n, n, VT, ldvt, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cunmbr("Q", "R", "N", m, n, n, VT, ldvt, &work[itauq],
                               U, ldu, &work[iwork], lwork - iwork, &ierr);
                        cungbr("P", n, n, n, VT, ldvt, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + n;

                        cbdsqr("U", n, n, m, 0, S, &rwork[ie], VT, ldvt,
                               U, ldu, NULL, 1, &rwork[irwork], info);
                    }
                }
            } else if (wntua) {
                if (wntvn) {
                    /*
                     * Path 7 (M much larger than N, JOBU='A', JOBVT='N')
                     * M left singular vectors to be computed in U and
                     * no right singular vectors to be computed
                     */
                    if (lwork >= n*n + ((n + m > 3*n) ? n + m : 3*n)) {
                        ir = 0;
                        ldwrkr = (lwork >= wrkbl + lda*n) ? lda : n;
                        itau = ir + ldwrkr * n;
                        iwork = itau + n;

                        cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, n, A, lda, U, ldu);
                        clacpy("U", n, n, A, lda, &work[ir], ldwrkr);
                        claset("L", n - 1, n - 1, CZERO, CZERO, &work[ir + 1], ldwrkr);
                        cungqr(m, m, n, U, ldu, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;

                        cgebrd(n, n, &work[ir], ldwrkr, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cungbr("Q", n, n, n, &work[ir], ldwrkr, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + n;

                        cbdsqr("U", n, 0, n, 0, S, &rwork[ie], NULL, 1,
                               &work[ir], ldwrkr, NULL, 1, &rwork[irwork], info);

                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n, n, &CONE, U, ldu, &work[ir], ldwrkr, &CZERO, A, lda);
                        clacpy("F", m, n, A, lda, U, ldu);
                    } else {
                        itau = 0;
                        iwork = itau + n;

                        cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, n, A, lda, U, ldu);
                        cungqr(m, m, n, U, ldu, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;

                        if (n > 1) {
                            claset("L", n - 1, n - 1, CZERO, CZERO, &A[1], lda);
                        }
                        cgebrd(n, n, A, lda, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cunmbr("Q", "R", "N", m, n, n, A, lda, &work[itauq],
                               U, ldu, &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + n;

                        cbdsqr("U", n, 0, m, 0, S, &rwork[ie], NULL, 1,
                               U, ldu, NULL, 1, &rwork[irwork], info);
                    }
                } else if (wntvo) {
                    /*
                     * Path 8 (M much larger than N, JOBU='A', JOBVT='O')
                     * M left singular vectors to be computed in U and
                     * N right singular vectors to be overwritten on A
                     */
                    if (lwork >= 2*n*n + ((n + m > 3*n) ? n + m : 3*n)) {
                        iu = 0;
                        if (lwork >= wrkbl + 2*lda*n) {
                            ldwrku = lda;
                            ir = iu + ldwrku * n;
                            ldwrkr = lda;
                        } else if (lwork >= wrkbl + (lda + n)*n) {
                            ldwrku = lda;
                            ir = iu + ldwrku * n;
                            ldwrkr = n;
                        } else {
                            ldwrku = n;
                            ir = iu + ldwrku * n;
                            ldwrkr = n;
                        }
                        itau = ir + ldwrkr * n;
                        iwork = itau + n;

                        cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, n, A, lda, U, ldu);
                        cungqr(m, m, n, U, ldu, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", n, n, A, lda, &work[iu], ldwrku);
                        claset("L", n - 1, n - 1, CZERO, CZERO, &work[iu + 1], ldwrku);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;

                        cgebrd(n, n, &work[iu], ldwrku, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", n, n, &work[iu], ldwrku, &work[ir], ldwrkr);
                        cungbr("Q", n, n, n, &work[iu], ldwrku, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        cungbr("P", n, n, n, &work[ir], ldwrkr, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + n;

                        cbdsqr("U", n, n, n, 0, S, &rwork[ie], &work[ir], ldwrkr,
                               &work[iu], ldwrku, NULL, 1, &rwork[irwork], info);

                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n, n, &CONE, U, ldu, &work[iu], ldwrku, &CZERO, A, lda);
                        clacpy("F", m, n, A, lda, U, ldu);
                        clacpy("F", n, n, &work[ir], ldwrkr, A, lda);
                    } else {
                        itau = 0;
                        iwork = itau + n;

                        cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, n, A, lda, U, ldu);
                        cungqr(m, m, n, U, ldu, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;

                        if (n > 1) {
                            claset("L", n - 1, n - 1, CZERO, CZERO, &A[1], lda);
                        }
                        cgebrd(n, n, A, lda, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cunmbr("Q", "R", "N", m, n, n, A, lda, &work[itauq],
                               U, ldu, &work[iwork], lwork - iwork, &ierr);
                        cungbr("P", n, n, n, A, lda, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + n;

                        cbdsqr("U", n, n, m, 0, S, &rwork[ie], A, lda,
                               U, ldu, NULL, 1, &rwork[irwork], info);
                    }
                } else if (wntvas) {
                    /*
                     * Path 9 (M much larger than N, JOBU='A', JOBVT='S'
                     * or 'A')
                     * M left singular vectors to be computed in U and
                     * N right singular vectors to be computed in VT
                     */
                    if (lwork >= n*n + ((n + m > 3*n) ? n + m : 3*n)) {
                        iu = 0;
                        ldwrku = (lwork >= wrkbl + lda*n) ? lda : n;
                        itau = iu + ldwrku * n;
                        iwork = itau + n;

                        cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, n, A, lda, U, ldu);
                        cungqr(m, m, n, U, ldu, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", n, n, A, lda, &work[iu], ldwrku);
                        claset("L", n - 1, n - 1, CZERO, CZERO, &work[iu + 1], ldwrku);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;

                        cgebrd(n, n, &work[iu], ldwrku, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", n, n, &work[iu], ldwrku, VT, ldvt);
                        cungbr("Q", n, n, n, &work[iu], ldwrku, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        cungbr("P", n, n, n, VT, ldvt, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + n;

                        cbdsqr("U", n, n, n, 0, S, &rwork[ie], VT, ldvt,
                               &work[iu], ldwrku, NULL, 1, &rwork[irwork], info);

                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n, n, &CONE, U, ldu, &work[iu], ldwrku, &CZERO, A, lda);
                        clacpy("F", m, n, A, lda, U, ldu);
                    } else {
                        itau = 0;
                        iwork = itau + n;

                        cgeqrf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, n, A, lda, U, ldu);
                        cungqr(m, m, n, U, ldu, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        clacpy("U", n, n, A, lda, VT, ldvt);
                        if (n > 1) {
                            claset("L", n - 1, n - 1, CZERO, CZERO, &VT[1], ldvt);
                        }

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;

                        cgebrd(n, n, VT, ldvt, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cunmbr("Q", "R", "N", m, n, n, VT, ldvt, &work[itauq],
                               U, ldu, &work[iwork], lwork - iwork, &ierr);
                        cungbr("P", n, n, n, VT, ldvt, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + n;

                        cbdsqr("U", n, n, m, 0, S, &rwork[ie], VT, ldvt,
                               U, ldu, NULL, 1, &rwork[irwork], info);
                    }
                }
            }
        } else {
            /*
             * M .LT. MNTHR
             *
             * Path 10 (M at least N, but not much larger)
             * Reduce to bidiagonal form without QR decomposition
             */
            ie = 0;
            itauq = 0;
            itaup = itauq + n;
            iwork = itaup + n;

            cgebrd(m, n, A, lda, S, &rwork[ie], &work[itauq], &work[itaup],
                   &work[iwork], lwork - iwork, &ierr);

            if (wntuas) {
                clacpy("L", m, n, A, lda, U, ldu);
                ncu = wntus ? n : m;
                cungbr("Q", m, ncu, n, U, ldu, &work[itauq], &work[iwork],
                       lwork - iwork, &ierr);
            }
            if (wntvas) {
                clacpy("U", n, n, A, lda, VT, ldvt);
                cungbr("P", n, n, n, VT, ldvt, &work[itaup], &work[iwork],
                       lwork - iwork, &ierr);
            }
            if (wntuo) {
                cungbr("Q", m, n, n, A, lda, &work[itauq], &work[iwork],
                       lwork - iwork, &ierr);
            }
            if (wntvo) {
                cungbr("P", n, n, n, A, lda, &work[itaup], &work[iwork],
                       lwork - iwork, &ierr);
            }

            irwork = ie + n;
            nru = (wntuas || wntuo) ? m : 0;
            ncvt = (wntvas || wntvo) ? n : 0;

            if (!wntuo && !wntvo) {
                cbdsqr("U", n, ncvt, nru, 0, S, &rwork[ie], VT, ldvt,
                       U, ldu, NULL, 1, &rwork[irwork], info);
            } else if (!wntuo && wntvo) {
                cbdsqr("U", n, ncvt, nru, 0, S, &rwork[ie], A, lda,
                       U, ldu, NULL, 1, &rwork[irwork], info);
            } else {
                cbdsqr("U", n, ncvt, nru, 0, S, &rwork[ie], VT, ldvt,
                       A, lda, NULL, 1, &rwork[irwork], info);
            }
        }
    } else {
        /*
         * A has more columns than rows. If A has sufficiently more
         * columns than rows, first reduce using the LQ decomposition (if
         * sufficient workspace available)
         */
        if (n >= mnthr) {
            if (wntvn) {
                /*
                 * Path 1t(N much larger than M, JOBVT='N')
                 * No right singular vectors to be computed
                 */
                itau = 0;
                iwork = itau + m;

                cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                claset("U", m - 1, m - 1, CZERO, CZERO, &A[lda], lda);
                ie = 0;
                itauq = 0;
                itaup = itauq + m;
                iwork = itaup + m;

                cgebrd(m, m, A, lda, S, &rwork[ie], &work[itauq], &work[itaup],
                       &work[iwork], lwork - iwork, &ierr);

                if (wntuo || wntuas) {
                    cungbr("Q", m, m, m, A, lda, &work[itauq], &work[iwork],
                           lwork - iwork, &ierr);
                }
                irwork = ie + m;
                nru = (wntuo || wntuas) ? m : 0;

                cbdsqr("U", m, 0, nru, 0, S, &rwork[ie], NULL, 1,
                       A, lda, NULL, 1, &rwork[irwork], info);

                if (wntuas) {
                    clacpy("F", m, m, A, lda, U, ldu);
                }
            } else if (wntvo && wntun) {
                /*
                 * Path 2t(N much larger than M, JOBU='N', JOBVT='O')
                 * M right singular vectors to be overwritten on A and
                 * no left singular vectors to be computed
                 */
                if (lwork >= m*m + 3*m) {
                    ir = 0;
                    if (lwork >= ((wrkbl > lda*n) ? wrkbl : lda*n) + lda*m) {
                        ldwrku = lda;
                        chunk = n;
                        ldwrkr = lda;
                    } else if (lwork >= ((wrkbl > lda*n) ? wrkbl : lda*n) + m*m) {
                        ldwrku = lda;
                        chunk = n;
                        ldwrkr = m;
                    } else {
                        ldwrku = m;
                        chunk = (lwork - m*m) / m;
                        ldwrkr = m;
                    }
                    itau = ir + ldwrkr * m;
                    iwork = itau + m;

                    cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                    clacpy("L", m, m, A, lda, &work[ir], ldwrkr);
                    claset("U", m - 1, m - 1, CZERO, CZERO, &work[ir + ldwrkr], ldwrkr);
                    cunglq(m, n, m, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                    ie = 0;
                    itauq = itau;
                    itaup = itauq + m;
                    iwork = itaup + m;

                    cgebrd(m, m, &work[ir], ldwrkr, S, &rwork[ie], &work[itauq],
                           &work[itaup], &work[iwork], lwork - iwork, &ierr);
                    cungbr("P", m, m, m, &work[ir], ldwrkr, &work[itaup],
                           &work[iwork], lwork - iwork, &ierr);
                    irwork = ie + m;

                    cbdsqr("U", m, m, 0, 0, S, &rwork[ie], &work[ir], ldwrkr,
                           NULL, 1, NULL, 1, &rwork[irwork], info);
                    iu = itauq;

                    for (i = 0; i < n; i += chunk) {
                        blk = ((n - i) < chunk) ? (n - i) : chunk;
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, blk, m, &CONE, &work[ir], ldwrkr,
                                    &A[i * (long)lda], lda, &CZERO, &work[iu], ldwrku);
                        clacpy("F", m, blk, &work[iu], ldwrku, &A[i * (long)lda], lda);
                    }
                } else {
                    ie = 0;
                    itauq = 0;
                    itaup = itauq + m;
                    iwork = itaup + m;

                    cgebrd(m, n, A, lda, S, &rwork[ie], &work[itauq],
                           &work[itaup], &work[iwork], lwork - iwork, &ierr);
                    cungbr("P", m, n, m, A, lda, &work[itaup],
                           &work[iwork], lwork - iwork, &ierr);
                    irwork = ie + m;

                    cbdsqr("L", m, n, 0, 0, S, &rwork[ie], A, lda,
                           NULL, 1, NULL, 1, &rwork[irwork], info);
                }
            } else if (wntvo && wntuas) {
                /*
                 * Path 3t(N much larger than M, JOBU='S' or 'A', JOBVT='O')
                 * M right singular vectors to be overwritten on A and
                 * M left singular vectors to be computed in U
                 */
                if (lwork >= m*m + 3*m) {
                    ir = 0;
                    if (lwork >= ((wrkbl > lda*n) ? wrkbl : lda*n) + lda*m) {
                        ldwrku = lda;
                        chunk = n;
                        ldwrkr = lda;
                    } else if (lwork >= ((wrkbl > lda*n) ? wrkbl : lda*n) + m*m) {
                        ldwrku = lda;
                        chunk = n;
                        ldwrkr = m;
                    } else {
                        ldwrku = m;
                        chunk = (lwork - m*m) / m;
                        ldwrkr = m;
                    }
                    itau = ir + ldwrkr * m;
                    iwork = itau + m;

                    cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                    clacpy("L", m, m, A, lda, U, ldu);
                    if (m > 1) {
                        claset("U", m - 1, m - 1, CZERO, CZERO, &U[ldu], ldu);
                    }
                    cunglq(m, n, m, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                    ie = 0;
                    itauq = itau;
                    itaup = itauq + m;
                    iwork = itaup + m;

                    cgebrd(m, m, U, ldu, S, &rwork[ie], &work[itauq],
                           &work[itaup], &work[iwork], lwork - iwork, &ierr);
                    clacpy("U", m, m, U, ldu, &work[ir], ldwrkr);
                    cungbr("P", m, m, m, &work[ir], ldwrkr, &work[itaup],
                           &work[iwork], lwork - iwork, &ierr);
                    cungbr("Q", m, m, m, U, ldu, &work[itauq],
                           &work[iwork], lwork - iwork, &ierr);
                    irwork = ie + m;

                    cbdsqr("U", m, m, m, 0, S, &rwork[ie], &work[ir], ldwrkr,
                           U, ldu, NULL, 1, &rwork[irwork], info);
                    iu = itauq;

                    for (i = 0; i < n; i += chunk) {
                        blk = ((n - i) < chunk) ? (n - i) : chunk;
                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, blk, m, &CONE, &work[ir], ldwrkr,
                                    &A[i * (long)lda], lda, &CZERO, &work[iu], ldwrku);
                        clacpy("F", m, blk, &work[iu], ldwrku, &A[i * (long)lda], lda);
                    }
                } else {
                    itau = 0;
                    iwork = itau + m;

                    cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                    clacpy("L", m, m, A, lda, U, ldu);
                    if (m > 1) {
                        claset("U", m - 1, m - 1, CZERO, CZERO, &U[ldu], ldu);
                    }
                    cunglq(m, n, m, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                    ie = 0;
                    itauq = itau;
                    itaup = itauq + m;
                    iwork = itaup + m;

                    cgebrd(m, m, U, ldu, S, &rwork[ie], &work[itauq],
                           &work[itaup], &work[iwork], lwork - iwork, &ierr);
                    cunmbr("P", "L", "C", m, n, m, U, ldu, &work[itaup],
                           A, lda, &work[iwork], lwork - iwork, &ierr);
                    cungbr("Q", m, m, m, U, ldu, &work[itauq],
                           &work[iwork], lwork - iwork, &ierr);
                    irwork = ie + m;

                    cbdsqr("U", m, n, m, 0, S, &rwork[ie], A, lda,
                           U, ldu, NULL, 1, &rwork[irwork], info);
                }
            } else if (wntvs) {
                if (wntun) {
                    /*
                     * Path 4t(N much larger than M, JOBU='N', JOBVT='S')
                     * M right singular vectors to be computed in VT and
                     * no left singular vectors to be computed
                     */
                    if (lwork >= m*m + 3*m) {
                        ir = 0;
                        ldwrkr = (lwork >= wrkbl + lda*m) ? lda : m;
                        itau = ir + ldwrkr * m;
                        iwork = itau + m;

                        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, m, A, lda, &work[ir], ldwrkr);
                        claset("U", m - 1, m - 1, CZERO, CZERO, &work[ir + ldwrkr], ldwrkr);
                        cunglq(m, n, m, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;

                        cgebrd(m, m, &work[ir], ldwrkr, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cungbr("P", m, m, m, &work[ir], ldwrkr, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + m;

                        cbdsqr("U", m, m, 0, 0, S, &rwork[ie], &work[ir], ldwrkr,
                               NULL, 1, NULL, 1, &rwork[irwork], info);

                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n, m, &CONE, &work[ir], ldwrkr, A, lda, &CZERO, VT, ldvt);
                    } else {
                        itau = 0;
                        iwork = itau + m;

                        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", m, n, A, lda, VT, ldvt);
                        cunglq(m, n, m, VT, ldvt, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;

                        claset("U", m - 1, m - 1, CZERO, CZERO, &A[lda], lda);
                        cgebrd(m, m, A, lda, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cunmbr("P", "L", "C", m, n, m, A, lda, &work[itaup],
                               VT, ldvt, &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + m;

                        cbdsqr("U", m, n, 0, 0, S, &rwork[ie], VT, ldvt,
                               NULL, 1, NULL, 1, &rwork[irwork], info);
                    }
                } else if (wntuo) {
                    /*
                     * Path 5t(N much larger than M, JOBU='O', JOBVT='S')
                     * M right singular vectors to be computed in VT and
                     * M left singular vectors to be overwritten on A
                     */
                    if (lwork >= 2*m*m + 3*m) {
                        iu = 0;
                        if (lwork >= wrkbl + 2*lda*m) {
                            ldwrku = lda;
                            ir = iu + ldwrku * m;
                            ldwrkr = lda;
                        } else if (lwork >= wrkbl + (lda + m)*m) {
                            ldwrku = lda;
                            ir = iu + ldwrku * m;
                            ldwrkr = m;
                        } else {
                            ldwrku = m;
                            ir = iu + ldwrku * m;
                            ldwrkr = m;
                        }
                        itau = ir + ldwrkr * m;
                        iwork = itau + m;

                        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, m, A, lda, &work[iu], ldwrku);
                        claset("U", m - 1, m - 1, CZERO, CZERO, &work[iu + ldwrku], ldwrku);
                        cunglq(m, n, m, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;

                        cgebrd(m, m, &work[iu], ldwrku, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, m, &work[iu], ldwrku, &work[ir], ldwrkr);
                        cungbr("P", m, m, m, &work[iu], ldwrku, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        cungbr("Q", m, m, m, &work[ir], ldwrkr, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + m;

                        cbdsqr("U", m, m, m, 0, S, &rwork[ie], &work[iu], ldwrku,
                               &work[ir], ldwrkr, NULL, 1, &rwork[irwork], info);

                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n, m, &CONE, &work[iu], ldwrku, A, lda, &CZERO, VT, ldvt);
                        clacpy("F", m, m, &work[ir], ldwrkr, A, lda);
                    } else {
                        itau = 0;
                        iwork = itau + m;

                        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", m, n, A, lda, VT, ldvt);
                        cunglq(m, n, m, VT, ldvt, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;

                        claset("U", m - 1, m - 1, CZERO, CZERO, &A[lda], lda);
                        cgebrd(m, m, A, lda, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cunmbr("P", "L", "C", m, n, m, A, lda, &work[itaup],
                               VT, ldvt, &work[iwork], lwork - iwork, &ierr);
                        cungbr("Q", m, m, m, A, lda, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + m;

                        cbdsqr("U", m, n, m, 0, S, &rwork[ie], VT, ldvt,
                               A, lda, NULL, 1, &rwork[irwork], info);
                    }
                } else if (wntuas) {
                    /*
                     * Path 6t(N much larger than M, JOBU='S' or 'A',
                     * JOBVT='S')
                     * M right singular vectors to be computed in VT and
                     * M left singular vectors to be computed in U
                     */
                    if (lwork >= m*m + 3*m) {
                        iu = 0;
                        ldwrku = (lwork >= wrkbl + lda*m) ? lda : m;
                        itau = iu + ldwrku * m;
                        iwork = itau + m;

                        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, m, A, lda, &work[iu], ldwrku);
                        claset("U", m - 1, m - 1, CZERO, CZERO, &work[iu + ldwrku], ldwrku);
                        cunglq(m, n, m, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;

                        cgebrd(m, m, &work[iu], ldwrku, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, m, &work[iu], ldwrku, U, ldu);
                        cungbr("P", m, m, m, &work[iu], ldwrku, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        cungbr("Q", m, m, m, U, ldu, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + m;

                        cbdsqr("U", m, m, m, 0, S, &rwork[ie], &work[iu], ldwrku,
                               U, ldu, NULL, 1, &rwork[irwork], info);

                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n, m, &CONE, &work[iu], ldwrku, A, lda, &CZERO, VT, ldvt);
                    } else {
                        itau = 0;
                        iwork = itau + m;

                        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", m, n, A, lda, VT, ldvt);
                        cunglq(m, n, m, VT, ldvt, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        clacpy("L", m, m, A, lda, U, ldu);
                        if (m > 1) {
                            claset("U", m - 1, m - 1, CZERO, CZERO, &U[ldu], ldu);
                        }

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;

                        cgebrd(m, m, U, ldu, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cunmbr("P", "L", "C", m, n, m, U, ldu, &work[itaup],
                               VT, ldvt, &work[iwork], lwork - iwork, &ierr);
                        cungbr("Q", m, m, m, U, ldu, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + m;

                        cbdsqr("U", m, n, m, 0, S, &rwork[ie], VT, ldvt,
                               U, ldu, NULL, 1, &rwork[irwork], info);
                    }
                }
            } else if (wntva) {
                if (wntun) {
                    /*
                     * Path 7t(N much larger than M, JOBU='N', JOBVT='A')
                     * N right singular vectors to be computed in VT and
                     * no left singular vectors to be computed
                     */
                    if (lwork >= m*m + ((n + m > 3*m) ? n + m : 3*m)) {
                        ir = 0;
                        ldwrkr = (lwork >= wrkbl + lda*m) ? lda : m;
                        itau = ir + ldwrkr * m;
                        iwork = itau + m;

                        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", m, n, A, lda, VT, ldvt);
                        clacpy("L", m, m, A, lda, &work[ir], ldwrkr);
                        claset("U", m - 1, m - 1, CZERO, CZERO, &work[ir + ldwrkr], ldwrkr);
                        cunglq(n, n, m, VT, ldvt, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;

                        cgebrd(m, m, &work[ir], ldwrkr, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cungbr("P", m, m, m, &work[ir], ldwrkr, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + m;

                        cbdsqr("U", m, m, 0, 0, S, &rwork[ie], &work[ir], ldwrkr,
                               NULL, 1, NULL, 1, &rwork[irwork], info);

                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n, m, &CONE, &work[ir], ldwrkr, VT, ldvt, &CZERO, A, lda);
                        clacpy("F", m, n, A, lda, VT, ldvt);
                    } else {
                        itau = 0;
                        iwork = itau + m;

                        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", m, n, A, lda, VT, ldvt);
                        cunglq(n, n, m, VT, ldvt, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;

                        claset("U", m - 1, m - 1, CZERO, CZERO, &A[lda], lda);
                        cgebrd(m, m, A, lda, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cunmbr("P", "L", "C", m, n, m, A, lda, &work[itaup],
                               VT, ldvt, &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + m;

                        cbdsqr("U", m, n, 0, 0, S, &rwork[ie], VT, ldvt,
                               NULL, 1, NULL, 1, &rwork[irwork], info);
                    }
                } else if (wntuo) {
                    /*
                     * Path 8t(N much larger than M, JOBU='O', JOBVT='A')
                     * N right singular vectors to be computed in VT and
                     * M left singular vectors to be overwritten on A
                     */
                    if (lwork >= 2*m*m + ((n + m > 3*m) ? n + m : 3*m)) {
                        iu = 0;
                        if (lwork >= wrkbl + 2*lda*m) {
                            ldwrku = lda;
                            ir = iu + ldwrku * m;
                            ldwrkr = lda;
                        } else if (lwork >= wrkbl + (lda + m)*m) {
                            ldwrku = lda;
                            ir = iu + ldwrku * m;
                            ldwrkr = m;
                        } else {
                            ldwrku = m;
                            ir = iu + ldwrku * m;
                            ldwrkr = m;
                        }
                        itau = ir + ldwrkr * m;
                        iwork = itau + m;

                        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", m, n, A, lda, VT, ldvt);
                        cunglq(n, n, m, VT, ldvt, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, m, A, lda, &work[iu], ldwrku);
                        claset("U", m - 1, m - 1, CZERO, CZERO, &work[iu + ldwrku], ldwrku);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;

                        cgebrd(m, m, &work[iu], ldwrku, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, m, &work[iu], ldwrku, &work[ir], ldwrkr);
                        cungbr("P", m, m, m, &work[iu], ldwrku, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        cungbr("Q", m, m, m, &work[ir], ldwrkr, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + m;

                        cbdsqr("U", m, m, m, 0, S, &rwork[ie], &work[iu], ldwrku,
                               &work[ir], ldwrkr, NULL, 1, &rwork[irwork], info);

                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n, m, &CONE, &work[iu], ldwrku, VT, ldvt, &CZERO, A, lda);
                        clacpy("F", m, n, A, lda, VT, ldvt);
                        clacpy("F", m, m, &work[ir], ldwrkr, A, lda);
                    } else {
                        itau = 0;
                        iwork = itau + m;

                        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", m, n, A, lda, VT, ldvt);
                        cunglq(n, n, m, VT, ldvt, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;

                        claset("U", m - 1, m - 1, CZERO, CZERO, &A[lda], lda);
                        cgebrd(m, m, A, lda, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cunmbr("P", "L", "C", m, n, m, A, lda, &work[itaup],
                               VT, ldvt, &work[iwork], lwork - iwork, &ierr);
                        cungbr("Q", m, m, m, A, lda, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + m;

                        cbdsqr("U", m, n, m, 0, S, &rwork[ie], VT, ldvt,
                               A, lda, NULL, 1, &rwork[irwork], info);
                    }
                } else if (wntuas) {
                    /*
                     * Path 9t(N much larger than M, JOBU='S' or 'A',
                     * JOBVT='A')
                     * N right singular vectors to be computed in VT and
                     * M left singular vectors to be computed in U
                     */
                    if (lwork >= m*m + ((n + m > 3*m) ? n + m : 3*m)) {
                        iu = 0;
                        ldwrku = (lwork >= wrkbl + lda*m) ? lda : m;
                        itau = iu + ldwrku * m;
                        iwork = itau + m;

                        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", m, n, A, lda, VT, ldvt);
                        clacpy("L", m, m, A, lda, &work[iu], ldwrku);
                        claset("U", m - 1, m - 1, CZERO, CZERO, &work[iu + ldwrku], ldwrku);
                        cunglq(n, n, m, VT, ldvt, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;

                        cgebrd(m, m, &work[iu], ldwrku, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        clacpy("L", m, m, &work[iu], ldwrku, U, ldu);
                        cungbr("P", m, m, m, &work[iu], ldwrku, &work[itaup],
                               &work[iwork], lwork - iwork, &ierr);
                        cungbr("Q", m, m, m, U, ldu, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + m;

                        cbdsqr("U", m, m, m, 0, S, &rwork[ie], &work[iu], ldwrku,
                               U, ldu, NULL, 1, &rwork[irwork], info);

                        cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                    m, n, m, &CONE, &work[iu], ldwrku, VT, ldvt, &CZERO, A, lda);
                        clacpy("F", m, n, A, lda, VT, ldvt);
                    } else {
                        itau = 0;
                        iwork = itau + m;

                        cgelqf(m, n, A, lda, &work[itau], &work[iwork], lwork - iwork, &ierr);
                        clacpy("U", m, n, A, lda, VT, ldvt);
                        cunglq(n, n, m, VT, ldvt, &work[itau], &work[iwork], lwork - iwork, &ierr);

                        clacpy("L", m, m, A, lda, U, ldu);
                        if (m > 1) {
                            claset("U", m - 1, m - 1, CZERO, CZERO, &U[ldu], ldu);
                        }

                        ie = 0;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;

                        cgebrd(m, m, U, ldu, S, &rwork[ie], &work[itauq],
                               &work[itaup], &work[iwork], lwork - iwork, &ierr);
                        cunmbr("P", "L", "C", m, n, m, U, ldu, &work[itaup],
                               VT, ldvt, &work[iwork], lwork - iwork, &ierr);
                        cungbr("Q", m, m, m, U, ldu, &work[itauq],
                               &work[iwork], lwork - iwork, &ierr);
                        irwork = ie + m;

                        cbdsqr("U", m, n, m, 0, S, &rwork[ie], VT, ldvt,
                               U, ldu, NULL, 1, &rwork[irwork], info);
                    }
                }
            }
        } else {
            /*
             * N .LT. MNTHR
             *
             * Path 10t(N greater than M, but not much larger)
             * Reduce to bidiagonal form without LQ decomposition
             */
            ie = 0;
            itauq = 0;
            itaup = itauq + m;
            iwork = itaup + m;

            cgebrd(m, n, A, lda, S, &rwork[ie], &work[itauq], &work[itaup],
                   &work[iwork], lwork - iwork, &ierr);

            if (wntuas) {
                clacpy("L", m, m, A, lda, U, ldu);
                cungbr("Q", m, m, n, U, ldu, &work[itauq], &work[iwork],
                       lwork - iwork, &ierr);
            }
            if (wntvas) {
                clacpy("U", m, n, A, lda, VT, ldvt);
                nrvt = wntva ? n : m;
                cungbr("P", nrvt, n, m, VT, ldvt, &work[itaup], &work[iwork],
                       lwork - iwork, &ierr);
            }
            if (wntuo) {
                cungbr("Q", m, m, n, A, lda, &work[itauq], &work[iwork],
                       lwork - iwork, &ierr);
            }
            if (wntvo) {
                cungbr("P", m, n, m, A, lda, &work[itaup], &work[iwork],
                       lwork - iwork, &ierr);
            }

            irwork = ie + m;
            nru = (wntuas || wntuo) ? m : 0;
            ncvt = (wntvas || wntvo) ? n : 0;

            if (!wntuo && !wntvo) {
                cbdsqr("L", m, ncvt, nru, 0, S, &rwork[ie], VT, ldvt,
                       U, ldu, NULL, 1, &rwork[irwork], info);
            } else if (!wntuo && wntvo) {
                cbdsqr("L", m, ncvt, nru, 0, S, &rwork[ie], A, lda,
                       U, ldu, NULL, 1, &rwork[irwork], info);
            } else {
                cbdsqr("L", m, ncvt, nru, 0, S, &rwork[ie], VT, ldvt,
                       A, lda, NULL, 1, &rwork[irwork], info);
            }
        }
    }

    /* Undo scaling if necessary */
    if (iscl == 1) {
        if (anrm > bignum) {
            slascl("G", 0, 0, bignum, anrm, minmn, 1, S, minmn, &ierr);
        }
        if (*info != 0 && anrm > bignum) {
            slascl("G", 0, 0, bignum, anrm, minmn - 1, 1, &rwork[ie], minmn, &ierr);
        }
        if (anrm < smlnum) {
            slascl("G", 0, 0, smlnum, anrm, minmn, 1, S, minmn, &ierr);
        }
        if (*info != 0 && anrm < smlnum) {
            slascl("G", 0, 0, smlnum, anrm, minmn - 1, 1, &rwork[ie], minmn, &ierr);
        }
    }

    /* Return optimal workspace */
    work[0] = CMPLXF(sroundup_lwork(maxwrk), 0.0f);

    #undef MAX3
}
