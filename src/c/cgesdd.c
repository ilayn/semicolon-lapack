/**
 * @file cgesdd.c
 * @brief CGESDD computes the singular value decomposition (SVD) of a complex
 *        M-by-N matrix using a divide-and-conquer algorithm.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>
#include <stdlib.h>
#include <math.h>
#include "semicolon_cblas.h"

static const f32 ZERO = 0.0f;
static const f32 ONE = 1.0f;
static const c64 CZERO = CMPLXF(0.0f, 0.0f);
static const c64 CONE = CMPLXF(1.0f, 0.0f);

/**
 * CGESDD computes the singular value decomposition (SVD) of a complex
 * `m`-by-`n` matrix `A`, optionally computing the left and/or right singular
 * vectors, by using divide-and-conquer method. The SVD is written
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
 * Note that the routine returns `VT = V**H`, not V.
 *
 * @param[in]     jobz    Specifies options for computing all or part of the matrix U:
 *                        - `'A'`: all `m` columns of U and all `n` rows of `V**H` are
 *                          returned in the arrays `U` and `VT`;
 *                        - `'S'`: the first `min(m,n)` columns of U and the first
 *                          `min(m,n)` rows of `V**H` are returned in the arrays `U`
 *                          and `VT`;
 *                        - `'O'`: If `m>=n`, the first `n` columns of U are overwritten
 *                          in the array `A` and all rows of `V**H` are returned in
 *                          the array `VT`;
 *                          otherwise, all columns of U are returned in the
 *                          array `U` and the first `m` rows of `V**H` are overwritten
 *                          in the array `A`;
 *                        - `'N'`: no columns of U or rows of `V**H` are computed.
 * @param[in]     m       The number of rows of the input matrix `A`. `m>=0`.
 * @param[in]     n       The number of columns of the input matrix `A`. `n>=0`.
 * @param[in,out] A       Array of dimension `(lda,n)`.
 *                        On entry, the `m`-by-`n` matrix `A`.
 *                        On exit,
 *                        if `jobz='O'`, `A` is overwritten with the first `n` columns
 *                        of U (the left singular vectors, stored
 *                        columnwise) if `m>=n`;
 *                        `A` is overwritten with the first `m` rows
 *                        of `V**H` (the right singular vectors, stored
 *                        rowwise) otherwise.
 *                        If `jobz!='O'`, the contents of `A` are destroyed.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[out]    S       Array of dimension `min(m,n)`.
 *                        The singular values of `A`, sorted so that `S[i]>=S[i+1]`.
 * @param[out]    U       Array of dimension `(ldu,UCOL)`.
 *                        UCOL = `m` if `jobz='A'` or `jobz='O'` and `m<n`;
 *                        UCOL = `min(m,n)` if `jobz='S'`.
 *                        If `jobz='A'` or `jobz='O'` and `m<n`, `U` contains the
 *                        `m`-by-`m` unitary matrix U;
 *                        if `jobz='S'`, `U` contains the first `min(m,n)` columns of U
 *                        (the left singular vectors, stored columnwise);
 *                        if `jobz='O'` and `m>=n`, or `jobz='N'`, `U` is not referenced.
 * @param[in]     ldu     The leading dimension of the array `U`. `ldu>=1`;
 *                        if `jobz='S'` or `'A'` or `jobz='O'` and `m<n`, `ldu>=m`.
 * @param[out]    VT      Array of dimension `(ldvt,n)`.
 *                        If `jobz='A'` or `jobz='O'` and `m>=n`, `VT` contains the
 *                        `n`-by-`n` unitary matrix `V**H`;
 *                        if `jobz='S'`, `VT` contains the first `min(m,n)` rows of
 *                        `V**H` (the right singular vectors, stored rowwise);
 *                        if `jobz='O'` and `m<n`, or `jobz='N'`, `VT` is not referenced.
 * @param[in]     ldvt    The leading dimension of the array `VT`. `ldvt>=1`;
 *                        if `jobz='A'` or `jobz='O'` and `m>=n`, `ldvt>=n`;
 *                        if `jobz='S'`, `ldvt>=min(m,n)`.
 * @param[out]    work    Array of dimension `max(1,lwork)`.
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The dimension of the array `work`. `lwork>=1`.
 *                        If `lwork=-1`, a workspace query is assumed. The optimal
 *                        size for the `work` array is calculated and stored in `work[0]`,
 *                        and no other work except argument checking is performed.
 *                        @rst
 *                        Let ``mx = max(m,n)`` and ``mn = min(m,n)``.
 *
 *                        .. code-block:: text
 *
 *                            If jobz = 'N', lwork >= 2*mn + mx.
 *                            If jobz = 'O', lwork >= 2*mn*mn + 2*mn + mx.
 *                            If jobz = 'S', lwork >=   mn*mn + 3*mn.
 *                            If jobz = 'A', lwork >=   mn*mn + 2*mn + mx.
 *
 *                        These are not tight minimums in all cases; see comments inside code.
 *                        @endrst
 *                        For good performance, `lwork` should generally be larger;
 *                        a query is recommended.
 * @param[out]    rwork   Array of dimension `max(1,lrwork)`.
 *                        @rst
 *                        Let ``mx = max(m,n)`` and ``mn = min(m,n)``.
 *
 *                        .. code-block:: text
 *
 *                            If jobz = 'N',    lrwork >= 5*mn (LAPACK <= 3.6 needs 7*mn);
 *                            else if mx >> mn, lrwork >= 5*mn*mn + 5*mn;
 *                            else              lrwork >= max( 5*mn*mn + 5*mn,
 *                                                             2*mx*mn + 2*mn*mn + mn ).
 *                        @endrst
 * @param[out]    iwork   Array of dimension `8*min(m,n)`.
 * @param[out]    info
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                        - `info=-4`: if `A` had a NaN or an infinite entry, or an entry
 *                          whose absolute value overflows.
 *                        - `info>0`: The updating process of SBDSDC did not converge.
 *                        - `info=0`: successful exit.
 */
void cgesdd(const char* jobz, const INT m, const INT n,
            c64* restrict A, const INT lda,
            f32* restrict S,
            c64* restrict U, const INT ldu,
            c64* restrict VT, const INT ldvt,
            c64* restrict work, const INT lwork,
            f32* restrict rwork, INT* restrict iwork, INT* info)
{
    INT lquery, wntqa, wntqas, wntqn, wntqo, wntqs;
    INT blk, chunk, i, ie, ierr, il, ir, iru, irvt;
    INT iscl, itau, itaup, itauq, iu, ivt, ldwkvt;
    INT ldwrkl, ldwrkr, ldwrku, maxwrk, minmn, minwrk;
    INT mnthr1, mnthr2, nrwork, nwork, wrkbl;
    INT lwork_zgebrd_mn, lwork_zgebrd_mm, lwork_zgebrd_nn;
    INT lwork_zgelqf_mn, lwork_zgeqrf_mn;
    INT lwork_zungbr_p_mn, lwork_zungbr_p_nn;
    INT lwork_zungbr_q_mn, lwork_zungbr_q_mm;
    INT lwork_zunglq_mn, lwork_zunglq_nn;
    INT lwork_zungqr_mm, lwork_zungqr_mn;
    INT lwork_zunmbr_prc_mm, lwork_zunmbr_qln_mm;
    INT lwork_zunmbr_prc_mn, lwork_zunmbr_qln_mn;
    INT lwork_zunmbr_prc_nn, lwork_zunmbr_qln_nn;
    f32 anrm, bignum, eps, smlnum;
    f32 dum[1];
    c64 wkopt[1];

    *info = 0;
    minmn = (m < n) ? m : n;
    mnthr1 = (INT)(minmn * 17.0f / 9.0f);
    mnthr2 = (INT)(minmn * 5.0f / 3.0f);
    wntqa = (jobz[0] == 'A' || jobz[0] == 'a');
    wntqs = (jobz[0] == 'S' || jobz[0] == 's');
    wntqas = wntqa || wntqs;
    wntqo = (jobz[0] == 'O' || jobz[0] == 'o');
    wntqn = (jobz[0] == 'N' || jobz[0] == 'n');
    lquery = (lwork == -1);
    minwrk = 1;
    maxwrk = 1;

    if (!(wntqa || wntqs || wntqo || wntqn)) {
        *info = -1;
    } else if (m < 0) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (lda < (m > 1 ? m : 1)) {
        *info = -5;
    } else if (ldu < 1 || (wntqas && ldu < m) || (wntqo && m < n && ldu < m)) {
        *info = -8;
    } else if (ldvt < 1 || (wntqa && ldvt < n) || (wntqs && ldvt < minmn) ||
               (wntqo && m >= n && ldvt < n)) {
        *info = -10;
    }

    if (*info == 0) {
        minwrk = 1;
        maxwrk = 1;
        if (m >= n && minmn > 0) {

            cgebrd(m, n, NULL, m, NULL, NULL, NULL, NULL, wkopt, -1, &ierr);
            lwork_zgebrd_mn = (INT)crealf(wkopt[0]);

            cgebrd(n, n, NULL, n, NULL, NULL, NULL, NULL, wkopt, -1, &ierr);
            lwork_zgebrd_nn = (INT)crealf(wkopt[0]);

            cgeqrf(m, n, NULL, m, NULL, wkopt, -1, &ierr);
            lwork_zgeqrf_mn = (INT)crealf(wkopt[0]);

            cungbr("P", n, n, n, NULL, n, NULL, wkopt, -1, &ierr);
            lwork_zungbr_p_nn = (INT)crealf(wkopt[0]);

            cungbr("Q", m, m, n, NULL, m, NULL, wkopt, -1, &ierr);
            lwork_zungbr_q_mm = (INT)crealf(wkopt[0]);

            cungbr("Q", m, n, n, NULL, m, NULL, wkopt, -1, &ierr);
            lwork_zungbr_q_mn = (INT)crealf(wkopt[0]);

            cungqr(m, m, n, NULL, m, NULL, wkopt, -1, &ierr);
            lwork_zungqr_mm = (INT)crealf(wkopt[0]);

            cungqr(m, n, n, NULL, m, NULL, wkopt, -1, &ierr);
            lwork_zungqr_mn = (INT)crealf(wkopt[0]);

            cunmbr("P", "R", "C", n, n, n, NULL, n, NULL, NULL, n, wkopt, -1, &ierr);
            lwork_zunmbr_prc_nn = (INT)crealf(wkopt[0]);

            cunmbr("Q", "L", "N", m, m, n, NULL, m, NULL, NULL, m, wkopt, -1, &ierr);
            lwork_zunmbr_qln_mm = (INT)crealf(wkopt[0]);

            cunmbr("Q", "L", "N", m, n, n, NULL, m, NULL, NULL, m, wkopt, -1, &ierr);
            lwork_zunmbr_qln_mn = (INT)crealf(wkopt[0]);

            cunmbr("Q", "L", "N", n, n, n, NULL, n, NULL, NULL, n, wkopt, -1, &ierr);
            lwork_zunmbr_qln_nn = (INT)crealf(wkopt[0]);

            if (m >= mnthr1) {
                if (wntqn) {

                    /* Path 1 (M >> N, JOBZ='N') */
                    maxwrk = n + lwork_zgeqrf_mn;
                    maxwrk = (maxwrk > 2 * n + lwork_zgebrd_nn) ? maxwrk : 2 * n + lwork_zgebrd_nn;
                    minwrk = 3 * n;
                } else if (wntqo) {

                    /* Path 2 (M >> N, JOBZ='O') */
                    wrkbl = n + lwork_zgeqrf_mn;
                    wrkbl = (wrkbl > n + lwork_zungqr_mn) ? wrkbl : n + lwork_zungqr_mn;
                    wrkbl = (wrkbl > 2 * n + lwork_zgebrd_nn) ? wrkbl : 2 * n + lwork_zgebrd_nn;
                    wrkbl = (wrkbl > 2 * n + lwork_zunmbr_qln_nn) ? wrkbl : 2 * n + lwork_zunmbr_qln_nn;
                    wrkbl = (wrkbl > 2 * n + lwork_zunmbr_prc_nn) ? wrkbl : 2 * n + lwork_zunmbr_prc_nn;
                    maxwrk = m * n + n * n + wrkbl;
                    minwrk = 2 * n * n + 3 * n;
                } else if (wntqs) {

                    /* Path 3 (M >> N, JOBZ='S') */
                    wrkbl = n + lwork_zgeqrf_mn;
                    wrkbl = (wrkbl > n + lwork_zungqr_mn) ? wrkbl : n + lwork_zungqr_mn;
                    wrkbl = (wrkbl > 2 * n + lwork_zgebrd_nn) ? wrkbl : 2 * n + lwork_zgebrd_nn;
                    wrkbl = (wrkbl > 2 * n + lwork_zunmbr_qln_nn) ? wrkbl : 2 * n + lwork_zunmbr_qln_nn;
                    wrkbl = (wrkbl > 2 * n + lwork_zunmbr_prc_nn) ? wrkbl : 2 * n + lwork_zunmbr_prc_nn;
                    maxwrk = n * n + wrkbl;
                    minwrk = n * n + 3 * n;
                } else if (wntqa) {

                    /* Path 4 (M >> N, JOBZ='A') */
                    wrkbl = n + lwork_zgeqrf_mn;
                    wrkbl = (wrkbl > n + lwork_zungqr_mm) ? wrkbl : n + lwork_zungqr_mm;
                    wrkbl = (wrkbl > 2 * n + lwork_zgebrd_nn) ? wrkbl : 2 * n + lwork_zgebrd_nn;
                    wrkbl = (wrkbl > 2 * n + lwork_zunmbr_qln_nn) ? wrkbl : 2 * n + lwork_zunmbr_qln_nn;
                    wrkbl = (wrkbl > 2 * n + lwork_zunmbr_prc_nn) ? wrkbl : 2 * n + lwork_zunmbr_prc_nn;
                    maxwrk = n * n + wrkbl;
                    minwrk = n * n + ((3 * n > n + m) ? 3 * n : n + m);
                }
            } else if (m >= mnthr2) {

                /* Path 5 (M >> N, but not as much as MNTHR1) */
                maxwrk = 2 * n + lwork_zgebrd_mn;
                minwrk = 2 * n + m;
                if (wntqo) {
                    /* Path 5o (M >> N, JOBZ='O') */
                    maxwrk = (maxwrk > 2 * n + lwork_zungbr_p_nn) ? maxwrk : 2 * n + lwork_zungbr_p_nn;
                    maxwrk = (maxwrk > 2 * n + lwork_zungbr_q_mn) ? maxwrk : 2 * n + lwork_zungbr_q_mn;
                    maxwrk = maxwrk + m * n;
                    minwrk = minwrk + n * n;
                } else if (wntqs) {
                    /* Path 5s (M >> N, JOBZ='S') */
                    maxwrk = (maxwrk > 2 * n + lwork_zungbr_p_nn) ? maxwrk : 2 * n + lwork_zungbr_p_nn;
                    maxwrk = (maxwrk > 2 * n + lwork_zungbr_q_mn) ? maxwrk : 2 * n + lwork_zungbr_q_mn;
                } else if (wntqa) {
                    /* Path 5a (M >> N, JOBZ='A') */
                    maxwrk = (maxwrk > 2 * n + lwork_zungbr_p_nn) ? maxwrk : 2 * n + lwork_zungbr_p_nn;
                    maxwrk = (maxwrk > 2 * n + lwork_zungbr_q_mm) ? maxwrk : 2 * n + lwork_zungbr_q_mm;
                }
            } else {

                /* Path 6 (M >= N, but not much larger) */
                maxwrk = 2 * n + lwork_zgebrd_mn;
                minwrk = 2 * n + m;
                if (wntqo) {
                    /* Path 6o (M >= N, JOBZ='O') */
                    maxwrk = (maxwrk > 2 * n + lwork_zunmbr_prc_nn) ? maxwrk : 2 * n + lwork_zunmbr_prc_nn;
                    maxwrk = (maxwrk > 2 * n + lwork_zunmbr_qln_mn) ? maxwrk : 2 * n + lwork_zunmbr_qln_mn;
                    maxwrk = maxwrk + m * n;
                    minwrk = minwrk + n * n;
                } else if (wntqs) {
                    /* Path 6s (M >= N, JOBZ='S') */
                    maxwrk = (maxwrk > 2 * n + lwork_zunmbr_qln_mn) ? maxwrk : 2 * n + lwork_zunmbr_qln_mn;
                    maxwrk = (maxwrk > 2 * n + lwork_zunmbr_prc_nn) ? maxwrk : 2 * n + lwork_zunmbr_prc_nn;
                } else if (wntqa) {
                    /* Path 6a (M >= N, JOBZ='A') */
                    maxwrk = (maxwrk > 2 * n + lwork_zunmbr_qln_mm) ? maxwrk : 2 * n + lwork_zunmbr_qln_mm;
                    maxwrk = (maxwrk > 2 * n + lwork_zunmbr_prc_nn) ? maxwrk : 2 * n + lwork_zunmbr_prc_nn;
                }
            }
        } else if (minmn > 0) {

            cgebrd(m, n, NULL, m, NULL, NULL, NULL, NULL, wkopt, -1, &ierr);
            lwork_zgebrd_mn = (INT)crealf(wkopt[0]);

            cgebrd(m, m, NULL, m, NULL, NULL, NULL, NULL, wkopt, -1, &ierr);
            lwork_zgebrd_mm = (INT)crealf(wkopt[0]);

            cgelqf(m, n, NULL, m, NULL, wkopt, -1, &ierr);
            lwork_zgelqf_mn = (INT)crealf(wkopt[0]);

            cungbr("P", m, n, m, NULL, m, NULL, wkopt, -1, &ierr);
            lwork_zungbr_p_mn = (INT)crealf(wkopt[0]);

            cungbr("P", n, n, m, NULL, n, NULL, wkopt, -1, &ierr);
            lwork_zungbr_p_nn = (INT)crealf(wkopt[0]);

            cungbr("Q", m, m, n, NULL, m, NULL, wkopt, -1, &ierr);
            lwork_zungbr_q_mm = (INT)crealf(wkopt[0]);

            cunglq(m, n, m, NULL, m, NULL, wkopt, -1, &ierr);
            lwork_zunglq_mn = (INT)crealf(wkopt[0]);

            cunglq(n, n, m, NULL, n, NULL, wkopt, -1, &ierr);
            lwork_zunglq_nn = (INT)crealf(wkopt[0]);

            cunmbr("P", "R", "C", m, m, m, NULL, m, NULL, NULL, m, wkopt, -1, &ierr);
            lwork_zunmbr_prc_mm = (INT)crealf(wkopt[0]);

            cunmbr("P", "R", "C", m, n, m, NULL, m, NULL, NULL, m, wkopt, -1, &ierr);
            lwork_zunmbr_prc_mn = (INT)crealf(wkopt[0]);

            cunmbr("P", "R", "C", n, n, m, NULL, n, NULL, NULL, n, wkopt, -1, &ierr);
            lwork_zunmbr_prc_nn = (INT)crealf(wkopt[0]);

            cunmbr("Q", "L", "N", m, m, m, NULL, m, NULL, NULL, m, wkopt, -1, &ierr);
            lwork_zunmbr_qln_mm = (INT)crealf(wkopt[0]);

            if (n >= mnthr1) {
                if (wntqn) {

                    /* Path 1t (N >> M, JOBZ='N') */
                    maxwrk = m + lwork_zgelqf_mn;
                    maxwrk = (maxwrk > 2 * m + lwork_zgebrd_mm) ? maxwrk : 2 * m + lwork_zgebrd_mm;
                    minwrk = 3 * m;
                } else if (wntqo) {

                    /* Path 2t (N >> M, JOBZ='O') */
                    wrkbl = m + lwork_zgelqf_mn;
                    wrkbl = (wrkbl > m + lwork_zunglq_mn) ? wrkbl : m + lwork_zunglq_mn;
                    wrkbl = (wrkbl > 2 * m + lwork_zgebrd_mm) ? wrkbl : 2 * m + lwork_zgebrd_mm;
                    wrkbl = (wrkbl > 2 * m + lwork_zunmbr_qln_mm) ? wrkbl : 2 * m + lwork_zunmbr_qln_mm;
                    wrkbl = (wrkbl > 2 * m + lwork_zunmbr_prc_mm) ? wrkbl : 2 * m + lwork_zunmbr_prc_mm;
                    maxwrk = m * n + m * m + wrkbl;
                    minwrk = 2 * m * m + 3 * m;
                } else if (wntqs) {

                    /* Path 3t (N >> M, JOBZ='S') */
                    wrkbl = m + lwork_zgelqf_mn;
                    wrkbl = (wrkbl > m + lwork_zunglq_mn) ? wrkbl : m + lwork_zunglq_mn;
                    wrkbl = (wrkbl > 2 * m + lwork_zgebrd_mm) ? wrkbl : 2 * m + lwork_zgebrd_mm;
                    wrkbl = (wrkbl > 2 * m + lwork_zunmbr_qln_mm) ? wrkbl : 2 * m + lwork_zunmbr_qln_mm;
                    wrkbl = (wrkbl > 2 * m + lwork_zunmbr_prc_mm) ? wrkbl : 2 * m + lwork_zunmbr_prc_mm;
                    maxwrk = m * m + wrkbl;
                    minwrk = m * m + 3 * m;
                } else if (wntqa) {

                    /* Path 4t (N >> M, JOBZ='A') */
                    wrkbl = m + lwork_zgelqf_mn;
                    wrkbl = (wrkbl > m + lwork_zunglq_nn) ? wrkbl : m + lwork_zunglq_nn;
                    wrkbl = (wrkbl > 2 * m + lwork_zgebrd_mm) ? wrkbl : 2 * m + lwork_zgebrd_mm;
                    wrkbl = (wrkbl > 2 * m + lwork_zunmbr_qln_mm) ? wrkbl : 2 * m + lwork_zunmbr_qln_mm;
                    wrkbl = (wrkbl > 2 * m + lwork_zunmbr_prc_mm) ? wrkbl : 2 * m + lwork_zunmbr_prc_mm;
                    maxwrk = m * m + wrkbl;
                    minwrk = m * m + ((3 * m > m + n) ? 3 * m : m + n);
                }
            } else if (n >= mnthr2) {

                /* Path 5t (N >> M, but not as much as MNTHR1) */
                maxwrk = 2 * m + lwork_zgebrd_mn;
                minwrk = 2 * m + n;
                if (wntqo) {
                    /* Path 5to (N >> M, JOBZ='O') */
                    maxwrk = (maxwrk > 2 * m + lwork_zungbr_q_mm) ? maxwrk : 2 * m + lwork_zungbr_q_mm;
                    maxwrk = (maxwrk > 2 * m + lwork_zungbr_p_mn) ? maxwrk : 2 * m + lwork_zungbr_p_mn;
                    maxwrk = maxwrk + m * n;
                    minwrk = minwrk + m * m;
                } else if (wntqs) {
                    /* Path 5ts (N >> M, JOBZ='S') */
                    maxwrk = (maxwrk > 2 * m + lwork_zungbr_q_mm) ? maxwrk : 2 * m + lwork_zungbr_q_mm;
                    maxwrk = (maxwrk > 2 * m + lwork_zungbr_p_mn) ? maxwrk : 2 * m + lwork_zungbr_p_mn;
                } else if (wntqa) {
                    /* Path 5ta (N >> M, JOBZ='A') */
                    maxwrk = (maxwrk > 2 * m + lwork_zungbr_q_mm) ? maxwrk : 2 * m + lwork_zungbr_q_mm;
                    maxwrk = (maxwrk > 2 * m + lwork_zungbr_p_nn) ? maxwrk : 2 * m + lwork_zungbr_p_nn;
                }
            } else {

                /* Path 6t (N > M, but not much larger) */
                maxwrk = 2 * m + lwork_zgebrd_mn;
                minwrk = 2 * m + n;
                if (wntqo) {
                    /* Path 6to (N > M, JOBZ='O') */
                    maxwrk = (maxwrk > 2 * m + lwork_zunmbr_qln_mm) ? maxwrk : 2 * m + lwork_zunmbr_qln_mm;
                    maxwrk = (maxwrk > 2 * m + lwork_zunmbr_prc_mn) ? maxwrk : 2 * m + lwork_zunmbr_prc_mn;
                    maxwrk = maxwrk + m * n;
                    minwrk = minwrk + m * m;
                } else if (wntqs) {
                    /* Path 6ts (N > M, JOBZ='S') */
                    maxwrk = (maxwrk > 2 * m + lwork_zunmbr_qln_mm) ? maxwrk : 2 * m + lwork_zunmbr_qln_mm;
                    maxwrk = (maxwrk > 2 * m + lwork_zunmbr_prc_mn) ? maxwrk : 2 * m + lwork_zunmbr_prc_mn;
                } else if (wntqa) {
                    /* Path 6ta (N > M, JOBZ='A') */
                    maxwrk = (maxwrk > 2 * m + lwork_zunmbr_qln_mm) ? maxwrk : 2 * m + lwork_zunmbr_qln_mm;
                    maxwrk = (maxwrk > 2 * m + lwork_zunmbr_prc_nn) ? maxwrk : 2 * m + lwork_zunmbr_prc_nn;
                }
            }
        }
        maxwrk = (maxwrk > minwrk) ? maxwrk : minwrk;
    }
    if (*info == 0) {
        work[0] = CMPLXF(sroundup_lwork(maxwrk), 0.0f);
        if (lwork < minwrk && !lquery) {
            *info = -12;
        }
    }

    if (*info != 0) {
        xerbla("CGESDD", -(*info));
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

    /* Scale A if max element outside range [SMLNUM,BIGNUM] */
    anrm = clange("M", m, n, A, lda, dum);
    if (isnan(anrm) || anrm > slamch("O")) {
        *info = -4;
        return;
    }
    iscl = 0;
    if (anrm > ZERO && anrm < smlnum) {
        iscl = 1;
        clascl("G", 0, 0, anrm, smlnum, m, n, A, lda, &ierr);
    } else if (anrm > bignum) {
        iscl = 1;
        clascl("G", 0, 0, anrm, bignum, m, n, A, lda, &ierr);
    }

    if (m >= n) {

        if (m >= mnthr1) {

            if (wntqn) {

                /* Path 1 (M >> N, JOBZ='N') */
                itau = 0;
                nwork = itau + n;

                cgeqrf(m, n, A, lda, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);

                claset("L", n - 1, n - 1, CZERO, CZERO, &A[1], lda);
                ie = 0;
                itauq = 0;
                itaup = itauq + n;
                nwork = itaup + n;

                cgebrd(n, n, A, lda, S, &rwork[ie], &work[itauq],
                       &work[itaup], &work[nwork], lwork - nwork, &ierr);
                nrwork = ie + n;

                sbdsdc("U", "N", n, S, &rwork[ie], NULL, 1, NULL, 1,
                       NULL, NULL, &rwork[nrwork], iwork, info);

            } else if (wntqo) {

                /* Path 2 (M >> N, JOBZ='O') */
                iu = 0;

                ldwrku = n;
                ir = iu + ldwrku * n;
                if (lwork >= m * n + n * n + 3 * n) {
                    ldwrkr = m;
                } else {
                    ldwrkr = (lwork - n * n - 3 * n) / n;
                }
                itau = ir + ldwrkr * n;
                nwork = itau + n;

                cgeqrf(m, n, A, lda, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);

                clacpy("U", n, n, A, lda, &work[ir], ldwrkr);
                claset("L", n - 1, n - 1, CZERO, CZERO, &work[ir + 1],
                       ldwrkr);

                cungqr(m, n, n, A, lda, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);
                ie = 0;
                itauq = itau;
                itaup = itauq + n;
                nwork = itaup + n;

                cgebrd(n, n, &work[ir], ldwrkr, S, &rwork[ie],
                       &work[itauq], &work[itaup], &work[nwork],
                       lwork - nwork, &ierr);

                iru = ie + n;
                irvt = iru + n * n;
                nrwork = irvt + n * n;
                sbdsdc("U", "I", n, S, &rwork[ie], &rwork[iru],
                       n, &rwork[irvt], n, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacp2("F", n, n, &rwork[iru], n, &work[iu], ldwrku);
                cunmbr("Q", "L", "N", n, n, n, &work[ir], ldwrkr,
                       &work[itauq], &work[iu], ldwrku,
                       &work[nwork], lwork - nwork, &ierr);

                clacp2("F", n, n, &rwork[irvt], n, VT, ldvt);
                cunmbr("P", "R", "C", n, n, n, &work[ir], ldwrkr,
                       &work[itaup], VT, ldvt, &work[nwork],
                       lwork - nwork, &ierr);

                for (i = 0; i < m; i += ldwrkr) {
                    chunk = ((m - i) < ldwrkr) ? (m - i) : ldwrkr;
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                chunk, n, n, &CONE, &A[i], lda, &work[iu], ldwrku,
                                &CZERO, &work[ir], ldwrkr);
                    clacpy("F", chunk, n, &work[ir], ldwrkr, &A[i], lda);
                }

            } else if (wntqs) {

                /* Path 3 (M >> N, JOBZ='S') */
                ir = 0;

                ldwrkr = n;
                itau = ir + ldwrkr * n;
                nwork = itau + n;

                cgeqrf(m, n, A, lda, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);

                clacpy("U", n, n, A, lda, &work[ir], ldwrkr);
                claset("L", n - 1, n - 1, CZERO, CZERO, &work[ir + 1],
                       ldwrkr);

                cungqr(m, n, n, A, lda, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);
                ie = 0;
                itauq = itau;
                itaup = itauq + n;
                nwork = itaup + n;

                cgebrd(n, n, &work[ir], ldwrkr, S, &rwork[ie],
                       &work[itauq], &work[itaup], &work[nwork],
                       lwork - nwork, &ierr);

                iru = ie + n;
                irvt = iru + n * n;
                nrwork = irvt + n * n;
                sbdsdc("U", "I", n, S, &rwork[ie], &rwork[iru],
                       n, &rwork[irvt], n, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacp2("F", n, n, &rwork[iru], n, U, ldu);
                cunmbr("Q", "L", "N", n, n, n, &work[ir], ldwrkr,
                       &work[itauq], U, ldu, &work[nwork],
                       lwork - nwork, &ierr);

                clacp2("F", n, n, &rwork[irvt], n, VT, ldvt);
                cunmbr("P", "R", "C", n, n, n, &work[ir], ldwrkr,
                       &work[itaup], VT, ldvt, &work[nwork],
                       lwork - nwork, &ierr);

                clacpy("F", n, n, U, ldu, &work[ir], ldwrkr);
                cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                            m, n, n, &CONE, A, lda, &work[ir], ldwrkr,
                            &CZERO, U, ldu);

            } else if (wntqa) {

                /* Path 4 (M >> N, JOBZ='A') */
                iu = 0;

                ldwrku = n;
                itau = iu + ldwrku * n;
                nwork = itau + n;

                cgeqrf(m, n, A, lda, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);
                clacpy("L", m, n, A, lda, U, ldu);

                cungqr(m, m, n, U, ldu, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);

                claset("L", n - 1, n - 1, CZERO, CZERO, &A[1], lda);
                ie = 0;
                itauq = itau;
                itaup = itauq + n;
                nwork = itaup + n;

                cgebrd(n, n, A, lda, S, &rwork[ie], &work[itauq],
                       &work[itaup], &work[nwork], lwork - nwork, &ierr);
                iru = ie + n;
                irvt = iru + n * n;
                nrwork = irvt + n * n;

                sbdsdc("U", "I", n, S, &rwork[ie], &rwork[iru],
                       n, &rwork[irvt], n, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacp2("F", n, n, &rwork[iru], n, &work[iu], ldwrku);
                cunmbr("Q", "L", "N", n, n, n, A, lda,
                       &work[itauq], &work[iu], ldwrku,
                       &work[nwork], lwork - nwork, &ierr);

                clacp2("F", n, n, &rwork[irvt], n, VT, ldvt);
                cunmbr("P", "R", "C", n, n, n, A, lda,
                       &work[itaup], VT, ldvt, &work[nwork],
                       lwork - nwork, &ierr);

                cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                            m, n, n, &CONE, U, ldu, &work[iu], ldwrku,
                            &CZERO, A, lda);

                clacpy("F", m, n, A, lda, U, ldu);

            }

        } else if (m >= mnthr2) {

            /* Path 5 (M >> N, but not as much as MNTHR1) */
            ie = 0;
            nrwork = ie + n;
            itauq = 0;
            itaup = itauq + n;
            nwork = itaup + n;

            cgebrd(m, n, A, lda, S, &rwork[ie], &work[itauq],
                   &work[itaup], &work[nwork], lwork - nwork, &ierr);
            if (wntqn) {

                /* Path 5n (M >> N, JOBZ='N') */
                sbdsdc("U", "N", n, S, &rwork[ie], NULL, 1, NULL, 1,
                       NULL, NULL, &rwork[nrwork], iwork, info);
            } else if (wntqo) {
                iu = nwork;
                iru = nrwork;
                irvt = iru + n * n;
                nrwork = irvt + n * n;

                /* Path 5o (M >> N, JOBZ='O') */
                clacpy("U", n, n, A, lda, VT, ldvt);
                cungbr("P", n, n, n, VT, ldvt, &work[itaup],
                       &work[nwork], lwork - nwork, &ierr);

                cungbr("Q", m, n, n, A, lda, &work[itauq],
                       &work[nwork], lwork - nwork, &ierr);

                if (lwork >= m * n + 3 * n) {
                    ldwrku = m;
                } else {
                    ldwrku = (lwork - 3 * n) / n;
                }

                sbdsdc("U", "I", n, S, &rwork[ie], &rwork[iru],
                       n, &rwork[irvt], n, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clarcm(n, n, &rwork[irvt], n, VT, ldvt,
                       &work[iu], ldwrku, &rwork[nrwork]);
                clacpy("F", n, n, &work[iu], ldwrku, VT, ldvt);

                nrwork = irvt;
                for (i = 0; i < m; i += ldwrku) {
                    chunk = ((m - i) < ldwrku) ? (m - i) : ldwrku;
                    clacrm(chunk, n, &A[i], lda, &rwork[iru],
                           n, &work[iu], ldwrku, &rwork[nrwork]);
                    clacpy("F", chunk, n, &work[iu], ldwrku,
                           &A[i], lda);
                }

            } else if (wntqs) {

                /* Path 5s (M >> N, JOBZ='S') */
                clacpy("U", n, n, A, lda, VT, ldvt);
                cungbr("P", n, n, n, VT, ldvt, &work[itaup],
                       &work[nwork], lwork - nwork, &ierr);

                clacpy("L", m, n, A, lda, U, ldu);
                cungbr("Q", m, n, n, U, ldu, &work[itauq],
                       &work[nwork], lwork - nwork, &ierr);

                iru = nrwork;
                irvt = iru + n * n;
                nrwork = irvt + n * n;
                sbdsdc("U", "I", n, S, &rwork[ie], &rwork[iru],
                       n, &rwork[irvt], n, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clarcm(n, n, &rwork[irvt], n, VT, ldvt, A, lda,
                       &rwork[nrwork]);
                clacpy("F", n, n, A, lda, VT, ldvt);

                nrwork = irvt;
                clacrm(m, n, U, ldu, &rwork[iru], n, A, lda,
                       &rwork[nrwork]);
                clacpy("F", m, n, A, lda, U, ldu);
            } else {

                /* Path 5a (M >> N, JOBZ='A') */
                clacpy("U", n, n, A, lda, VT, ldvt);
                cungbr("P", n, n, n, VT, ldvt, &work[itaup],
                       &work[nwork], lwork - nwork, &ierr);

                clacpy("L", m, n, A, lda, U, ldu);
                cungbr("Q", m, m, n, U, ldu, &work[itauq],
                       &work[nwork], lwork - nwork, &ierr);

                iru = nrwork;
                irvt = iru + n * n;
                nrwork = irvt + n * n;
                sbdsdc("U", "I", n, S, &rwork[ie], &rwork[iru],
                       n, &rwork[irvt], n, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clarcm(n, n, &rwork[irvt], n, VT, ldvt, A, lda,
                       &rwork[nrwork]);
                clacpy("F", n, n, A, lda, VT, ldvt);

                nrwork = irvt;
                clacrm(m, n, U, ldu, &rwork[iru], n, A, lda,
                       &rwork[nrwork]);
                clacpy("F", m, n, A, lda, U, ldu);
            }

        } else {

            /* Path 6 (M >= N, but not much larger) */
            ie = 0;
            nrwork = ie + n;
            itauq = 0;
            itaup = itauq + n;
            nwork = itaup + n;

            cgebrd(m, n, A, lda, S, &rwork[ie], &work[itauq],
                   &work[itaup], &work[nwork], lwork - nwork, &ierr);
            if (wntqn) {

                /* Path 6n (M >= N, JOBZ='N') */
                sbdsdc("U", "N", n, S, &rwork[ie], NULL, 1, NULL, 1,
                       NULL, NULL, &rwork[nrwork], iwork, info);
            } else if (wntqo) {
                iu = nwork;
                iru = nrwork;
                irvt = iru + n * n;
                nrwork = irvt + n * n;
                if (lwork >= m * n + 3 * n) {
                    ldwrku = m;
                } else {
                    ldwrku = (lwork - 3 * n) / n;
                }
                nwork = iu + ldwrku * n;

                /* Path 6o (M >= N, JOBZ='O') */
                sbdsdc("U", "I", n, S, &rwork[ie], &rwork[iru],
                       n, &rwork[irvt], n, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacp2("F", n, n, &rwork[irvt], n, VT, ldvt);
                cunmbr("P", "R", "C", n, n, n, A, lda,
                       &work[itaup], VT, ldvt, &work[nwork],
                       lwork - nwork, &ierr);

                if (lwork >= m * n + 3 * n) {

                    /* Path 6o-fast */
                    claset("F", m, n, CZERO, CZERO, &work[iu], ldwrku);
                    clacp2("F", n, n, &rwork[iru], n, &work[iu], ldwrku);
                    cunmbr("Q", "L", "N", m, n, n, A, lda,
                           &work[itauq], &work[iu], ldwrku,
                           &work[nwork], lwork - nwork, &ierr);
                    clacpy("F", m, n, &work[iu], ldwrku, A, lda);
                } else {

                    /* Path 6o-slow */
                    cungbr("Q", m, n, n, A, lda, &work[itauq],
                           &work[nwork], lwork - nwork, &ierr);

                    nrwork = irvt;
                    for (i = 0; i < m; i += ldwrku) {
                        chunk = ((m - i) < ldwrku) ? (m - i) : ldwrku;
                        clacrm(chunk, n, &A[i], lda, &rwork[iru],
                               n, &work[iu], ldwrku, &rwork[nrwork]);
                        clacpy("F", chunk, n, &work[iu], ldwrku,
                               &A[i], lda);
                    }
                }

            } else if (wntqs) {

                /* Path 6s (M >= N, JOBZ='S') */
                iru = nrwork;
                irvt = iru + n * n;
                nrwork = irvt + n * n;
                sbdsdc("U", "I", n, S, &rwork[ie], &rwork[iru],
                       n, &rwork[irvt], n, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                claset("F", m, n, CZERO, CZERO, U, ldu);
                clacp2("F", n, n, &rwork[iru], n, U, ldu);
                cunmbr("Q", "L", "N", m, n, n, A, lda,
                       &work[itauq], U, ldu, &work[nwork],
                       lwork - nwork, &ierr);

                clacp2("F", n, n, &rwork[irvt], n, VT, ldvt);
                cunmbr("P", "R", "C", n, n, n, A, lda,
                       &work[itaup], VT, ldvt, &work[nwork],
                       lwork - nwork, &ierr);
            } else {

                /* Path 6a (M >= N, JOBZ='A') */
                iru = nrwork;
                irvt = iru + n * n;
                nrwork = irvt + n * n;
                sbdsdc("U", "I", n, S, &rwork[ie], &rwork[iru],
                       n, &rwork[irvt], n, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                claset("F", m, m, CZERO, CZERO, U, ldu);
                if (m > n) {
                    claset("F", m - n, m - n, CZERO, CONE,
                           &U[n + n * ldu], ldu);
                }

                clacp2("F", n, n, &rwork[iru], n, U, ldu);
                cunmbr("Q", "L", "N", m, m, n, A, lda,
                       &work[itauq], U, ldu, &work[nwork],
                       lwork - nwork, &ierr);

                clacp2("F", n, n, &rwork[irvt], n, VT, ldvt);
                cunmbr("P", "R", "C", n, n, n, A, lda,
                       &work[itaup], VT, ldvt, &work[nwork],
                       lwork - nwork, &ierr);
            }

        }

    } else {

        if (n >= mnthr1) {

            if (wntqn) {

                /* Path 1t (N >> M, JOBZ='N') */
                itau = 0;
                nwork = itau + m;

                cgelqf(m, n, A, lda, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);

                claset("U", m - 1, m - 1, CZERO, CZERO, &A[lda], lda);
                ie = 0;
                itauq = 0;
                itaup = itauq + m;
                nwork = itaup + m;

                cgebrd(m, m, A, lda, S, &rwork[ie], &work[itauq],
                       &work[itaup], &work[nwork], lwork - nwork, &ierr);
                nrwork = ie + m;

                sbdsdc("U", "N", m, S, &rwork[ie], NULL, 1, NULL, 1,
                       NULL, NULL, &rwork[nrwork], iwork, info);

            } else if (wntqo) {

                /* Path 2t (N >> M, JOBZ='O') */
                ivt = 0;
                ldwkvt = m;

                il = ivt + ldwkvt * m;
                if (lwork >= m * n + m * m + 3 * m) {
                    ldwrkl = m;
                    chunk = n;
                } else {
                    ldwrkl = m;
                    chunk = (lwork - m * m - 3 * m) / m;
                }
                itau = il + ldwrkl * chunk;
                nwork = itau + m;

                cgelqf(m, n, A, lda, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);

                clacpy("L", m, m, A, lda, &work[il], ldwrkl);
                claset("U", m - 1, m - 1, CZERO, CZERO,
                       &work[il + ldwrkl], ldwrkl);

                cunglq(m, n, m, A, lda, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);
                ie = 0;
                itauq = itau;
                itaup = itauq + m;
                nwork = itaup + m;

                cgebrd(m, m, &work[il], ldwrkl, S, &rwork[ie],
                       &work[itauq], &work[itaup], &work[nwork],
                       lwork - nwork, &ierr);

                iru = ie + m;
                irvt = iru + m * m;
                nrwork = irvt + m * m;
                sbdsdc("U", "I", m, S, &rwork[ie], &rwork[iru],
                       m, &rwork[irvt], m, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacp2("F", m, m, &rwork[iru], m, U, ldu);
                cunmbr("Q", "L", "N", m, m, m, &work[il], ldwrkl,
                       &work[itauq], U, ldu, &work[nwork],
                       lwork - nwork, &ierr);

                clacp2("F", m, m, &rwork[irvt], m, &work[ivt], ldwkvt);
                cunmbr("P", "R", "C", m, m, m, &work[il], ldwrkl,
                       &work[itaup], &work[ivt], ldwkvt,
                       &work[nwork], lwork - nwork, &ierr);

                for (i = 0; i < n; i += chunk) {
                    blk = ((n - i) < chunk) ? (n - i) : chunk;
                    cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                m, blk, m, &CONE, &work[ivt], m,
                                &A[i * lda], lda, &CZERO, &work[il], ldwrkl);
                    clacpy("F", m, blk, &work[il], ldwrkl, &A[i * lda], lda);
                }

            } else if (wntqs) {

                /* Path 3t (N >> M, JOBZ='S') */
                il = 0;

                ldwrkl = m;
                itau = il + ldwrkl * m;
                nwork = itau + m;

                cgelqf(m, n, A, lda, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);

                clacpy("L", m, m, A, lda, &work[il], ldwrkl);
                claset("U", m - 1, m - 1, CZERO, CZERO,
                       &work[il + ldwrkl], ldwrkl);

                cunglq(m, n, m, A, lda, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);
                ie = 0;
                itauq = itau;
                itaup = itauq + m;
                nwork = itaup + m;

                cgebrd(m, m, &work[il], ldwrkl, S, &rwork[ie],
                       &work[itauq], &work[itaup], &work[nwork],
                       lwork - nwork, &ierr);

                iru = ie + m;
                irvt = iru + m * m;
                nrwork = irvt + m * m;
                sbdsdc("U", "I", m, S, &rwork[ie], &rwork[iru],
                       m, &rwork[irvt], m, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacp2("F", m, m, &rwork[iru], m, U, ldu);
                cunmbr("Q", "L", "N", m, m, m, &work[il], ldwrkl,
                       &work[itauq], U, ldu, &work[nwork],
                       lwork - nwork, &ierr);

                clacp2("F", m, m, &rwork[irvt], m, VT, ldvt);
                cunmbr("P", "R", "C", m, m, m, &work[il], ldwrkl,
                       &work[itaup], VT, ldvt, &work[nwork],
                       lwork - nwork, &ierr);

                clacpy("F", m, m, VT, ldvt, &work[il], ldwrkl);
                cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                            m, n, m, &CONE, &work[il], ldwrkl,
                            A, lda, &CZERO, VT, ldvt);

            } else if (wntqa) {

                /* Path 4t (N >> M, JOBZ='A') */
                ivt = 0;

                ldwkvt = m;
                itau = ivt + ldwkvt * m;
                nwork = itau + m;

                cgelqf(m, n, A, lda, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);
                clacpy("U", m, n, A, lda, VT, ldvt);

                cunglq(n, n, m, VT, ldvt, &work[itau], &work[nwork],
                       lwork - nwork, &ierr);

                claset("U", m - 1, m - 1, CZERO, CZERO, &A[lda], lda);
                ie = 0;
                itauq = itau;
                itaup = itauq + m;
                nwork = itaup + m;

                cgebrd(m, m, A, lda, S, &rwork[ie], &work[itauq],
                       &work[itaup], &work[nwork], lwork - nwork, &ierr);

                iru = ie + m;
                irvt = iru + m * m;
                nrwork = irvt + m * m;
                sbdsdc("U", "I", m, S, &rwork[ie], &rwork[iru],
                       m, &rwork[irvt], m, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacp2("F", m, m, &rwork[iru], m, U, ldu);
                cunmbr("Q", "L", "N", m, m, m, A, lda,
                       &work[itauq], U, ldu, &work[nwork],
                       lwork - nwork, &ierr);

                clacp2("F", m, m, &rwork[irvt], m, &work[ivt], ldwkvt);
                cunmbr("P", "R", "C", m, m, m, A, lda,
                       &work[itaup], &work[ivt], ldwkvt,
                       &work[nwork], lwork - nwork, &ierr);

                cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                            m, n, m, &CONE, &work[ivt], ldwkvt,
                            VT, ldvt, &CZERO, A, lda);

                clacpy("F", m, n, A, lda, VT, ldvt);

            }

        } else if (n >= mnthr2) {

            /* Path 5t (N >> M, but not as much as MNTHR1) */
            ie = 0;
            nrwork = ie + m;
            itauq = 0;
            itaup = itauq + m;
            nwork = itaup + m;

            cgebrd(m, n, A, lda, S, &rwork[ie], &work[itauq],
                   &work[itaup], &work[nwork], lwork - nwork, &ierr);

            if (wntqn) {

                /* Path 5tn (N >> M, JOBZ='N') */
                sbdsdc("L", "N", m, S, &rwork[ie], NULL, 1, NULL, 1,
                       NULL, NULL, &rwork[nrwork], iwork, info);
            } else if (wntqo) {
                irvt = nrwork;
                iru = irvt + m * m;
                nrwork = iru + m * m;
                ivt = nwork;

                /* Path 5to (N >> M, JOBZ='O') */
                clacpy("L", m, m, A, lda, U, ldu);
                cungbr("Q", m, m, n, U, ldu, &work[itauq],
                       &work[nwork], lwork - nwork, &ierr);

                cungbr("P", m, n, m, A, lda, &work[itaup],
                       &work[nwork], lwork - nwork, &ierr);

                ldwkvt = m;
                if (lwork >= m * n + 3 * m) {
                    chunk = n;
                } else {
                    chunk = (lwork - 3 * m) / m;
                }

                sbdsdc("L", "I", m, S, &rwork[ie], &rwork[iru],
                       m, &rwork[irvt], m, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacrm(m, m, U, ldu, &rwork[iru], m,
                       &work[ivt], ldwkvt, &rwork[nrwork]);
                clacpy("F", m, m, &work[ivt], ldwkvt, U, ldu);

                nrwork = iru;
                for (i = 0; i < n; i += chunk) {
                    blk = ((n - i) < chunk) ? (n - i) : chunk;
                    clarcm(m, blk, &rwork[irvt], m, &A[i * lda],
                           lda, &work[ivt], ldwkvt, &rwork[nrwork]);
                    clacpy("F", m, blk, &work[ivt], ldwkvt,
                           &A[i * lda], lda);
                }
            } else if (wntqs) {

                /* Path 5ts (N >> M, JOBZ='S') */
                clacpy("L", m, m, A, lda, U, ldu);
                cungbr("Q", m, m, n, U, ldu, &work[itauq],
                       &work[nwork], lwork - nwork, &ierr);

                clacpy("U", m, n, A, lda, VT, ldvt);
                cungbr("P", m, n, m, VT, ldvt, &work[itaup],
                       &work[nwork], lwork - nwork, &ierr);

                irvt = nrwork;
                iru = irvt + m * m;
                nrwork = iru + m * m;
                sbdsdc("L", "I", m, S, &rwork[ie], &rwork[iru],
                       m, &rwork[irvt], m, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacrm(m, m, U, ldu, &rwork[iru], m, A, lda,
                       &rwork[nrwork]);
                clacpy("F", m, m, A, lda, U, ldu);

                nrwork = iru;
                clarcm(m, n, &rwork[irvt], m, VT, ldvt, A, lda,
                       &rwork[nrwork]);
                clacpy("F", m, n, A, lda, VT, ldvt);
            } else {

                /* Path 5ta (N >> M, JOBZ='A') */
                clacpy("L", m, m, A, lda, U, ldu);
                cungbr("Q", m, m, n, U, ldu, &work[itauq],
                       &work[nwork], lwork - nwork, &ierr);

                clacpy("U", m, n, A, lda, VT, ldvt);
                cungbr("P", n, n, m, VT, ldvt, &work[itaup],
                       &work[nwork], lwork - nwork, &ierr);

                irvt = nrwork;
                iru = irvt + m * m;
                nrwork = iru + m * m;
                sbdsdc("L", "I", m, S, &rwork[ie], &rwork[iru],
                       m, &rwork[irvt], m, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacrm(m, m, U, ldu, &rwork[iru], m, A, lda,
                       &rwork[nrwork]);
                clacpy("F", m, m, A, lda, U, ldu);

                nrwork = iru;
                clarcm(m, n, &rwork[irvt], m, VT, ldvt, A, lda,
                       &rwork[nrwork]);
                clacpy("F", m, n, A, lda, VT, ldvt);
            }

        } else {

            /* Path 6t (N > M, but not much larger) */
            ie = 0;
            nrwork = ie + m;
            itauq = 0;
            itaup = itauq + m;
            nwork = itaup + m;

            cgebrd(m, n, A, lda, S, &rwork[ie], &work[itauq],
                   &work[itaup], &work[nwork], lwork - nwork, &ierr);
            if (wntqn) {

                /* Path 6tn (N > M, JOBZ='N') */
                sbdsdc("L", "N", m, S, &rwork[ie], NULL, 1, NULL, 1,
                       NULL, NULL, &rwork[nrwork], iwork, info);
            } else if (wntqo) {
                /* Path 6to (N > M, JOBZ='O') */
                ldwkvt = m;
                ivt = nwork;
                if (lwork >= m * n + 3 * m) {
                    claset("F", m, n, CZERO, CZERO, &work[ivt], ldwkvt);
                    nwork = ivt + ldwkvt * n;
                } else {
                    chunk = (lwork - 3 * m) / m;
                    nwork = ivt + ldwkvt * chunk;
                }

                irvt = nrwork;
                iru = irvt + m * m;
                nrwork = iru + m * m;
                sbdsdc("L", "I", m, S, &rwork[ie], &rwork[iru],
                       m, &rwork[irvt], m, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacp2("F", m, m, &rwork[iru], m, U, ldu);
                cunmbr("Q", "L", "N", m, m, n, A, lda,
                       &work[itauq], U, ldu, &work[nwork],
                       lwork - nwork, &ierr);

                if (lwork >= m * n + 3 * m) {

                    /* Path 6to-fast */
                    clacp2("F", m, m, &rwork[irvt], m, &work[ivt],
                           ldwkvt);
                    cunmbr("P", "R", "C", m, n, m, A, lda,
                           &work[itaup], &work[ivt], ldwkvt,
                           &work[nwork], lwork - nwork, &ierr);
                    clacpy("F", m, n, &work[ivt], ldwkvt, A, lda);
                } else {

                    /* Path 6to-slow */
                    cungbr("P", m, n, m, A, lda, &work[itaup],
                           &work[nwork], lwork - nwork, &ierr);

                    nrwork = iru;
                    for (i = 0; i < n; i += chunk) {
                        blk = ((n - i) < chunk) ? (n - i) : chunk;
                        clarcm(m, blk, &rwork[irvt], m, &A[i * lda],
                               lda, &work[ivt], ldwkvt,
                               &rwork[nrwork]);
                        clacpy("F", m, blk, &work[ivt], ldwkvt,
                               &A[i * lda], lda);
                    }
                }
            } else if (wntqs) {

                /* Path 6ts (N > M, JOBZ='S') */
                irvt = nrwork;
                iru = irvt + m * m;
                nrwork = iru + m * m;
                sbdsdc("L", "I", m, S, &rwork[ie], &rwork[iru],
                       m, &rwork[irvt], m, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacp2("F", m, m, &rwork[iru], m, U, ldu);
                cunmbr("Q", "L", "N", m, m, n, A, lda,
                       &work[itauq], U, ldu, &work[nwork],
                       lwork - nwork, &ierr);

                claset("F", m, n, CZERO, CZERO, VT, ldvt);
                clacp2("F", m, m, &rwork[irvt], m, VT, ldvt);
                cunmbr("P", "R", "C", m, n, m, A, lda,
                       &work[itaup], VT, ldvt, &work[nwork],
                       lwork - nwork, &ierr);
            } else {

                /* Path 6ta (N > M, JOBZ='A') */
                irvt = nrwork;
                iru = irvt + m * m;
                nrwork = iru + m * m;

                sbdsdc("L", "I", m, S, &rwork[ie], &rwork[iru],
                       m, &rwork[irvt], m, NULL, NULL,
                       &rwork[nrwork], iwork, info);

                clacp2("F", m, m, &rwork[iru], m, U, ldu);
                cunmbr("Q", "L", "N", m, m, n, A, lda,
                       &work[itauq], U, ldu, &work[nwork],
                       lwork - nwork, &ierr);

                claset("F", n, n, CZERO, CONE, VT, ldvt);

                clacp2("F", m, m, &rwork[irvt], m, VT, ldvt);
                cunmbr("P", "R", "C", n, n, m, A, lda,
                       &work[itaup], VT, ldvt, &work[nwork],
                       lwork - nwork, &ierr);
            }

        }

    }

    /* Undo scaling if necessary */
    if (iscl == 1) {
        if (anrm > bignum) {
            slascl("G", 0, 0, bignum, anrm, minmn, 1, S, minmn, &ierr);
        }
        if (*info != 0 && anrm > bignum) {
            slascl("G", 0, 0, bignum, anrm, minmn - 1, 1,
                   &rwork[ie], minmn, &ierr);
        }
        if (anrm < smlnum) {
            slascl("G", 0, 0, smlnum, anrm, minmn, 1, S, minmn, &ierr);
        }
        if (*info != 0 && anrm < smlnum) {
            slascl("G", 0, 0, smlnum, anrm, minmn - 1, 1,
                   &rwork[ie], minmn, &ierr);
        }
    }

    /* Return optimal workspace in WORK(1) */
    work[0] = CMPLXF(sroundup_lwork(maxwrk), 0.0f);
}
