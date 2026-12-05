/**
 * @file cggsvp3.c
 * @brief CGGSVP3 computes unitary matrices U, V, Q for GSVD preprocessing.
 */

#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CGGSVP3 computes unitary matrices U, V and Q such that
 * @rst
 * .. code-block:: text
 *
 *                        N-K-L  K    L
 *      U**H*A*Q =     K ( 0    A12  A13 )  if M-K-L >= 0;
 *                     L ( 0     0   A23 )
 *                 M-K-L ( 0     0    0  )
 *
 *                      N-K-L  K    L
 *             =     K ( 0    A12  A13 )  if M-K-L < 0;
 *                 M-K ( 0     0   A23 )
 *
 *                      N-K-L  K    L
 *      V**H*B*Q =   L ( 0     0   B13 )
 *                 P-L ( 0     0    0  )
 * @endrst
 * where the `k`-by-`k` matrix A12 and `l`-by-`l` matrix B13 are nonsingular
 * upper triangular; A23 is `l`-by-`l` upper triangular if `m-k-l >= 0`,
 * otherwise A23 is (`m-k`)-by-`l` upper trapezoidal.  `k+l` = the effective
 * numerical rank of the (`m+p`)-by-`n` matrix (A**H,B**H)**H.
 *
 * This decomposition is the preprocessing step for computing the
 * Generalized Singular Value Decomposition (GSVD), see subroutine
 * CGGSVD3.
 *
 * @param[in]     jobu
 *                        - `'U'`: Unitary matrix U is computed;
 *                        - `'N'`: U is not computed.
 * @param[in]     jobv
 *                        - `'V'`: Unitary matrix V is computed;
 *                        - `'N'`: V is not computed.
 * @param[in]     jobq
 *                        - `'Q'`: Unitary matrix Q is computed;
 *                        - `'N'`: Q is not computed.
 * @param[in]     m       The number of rows of the matrix `A`.  `m>=0`.
 * @param[in]     p       The number of rows of the matrix `B`.  `p>=0`.
 * @param[in]     n       The number of columns of the matrices `A` and `B`.  `n>=0`.
 * @param[in,out] A       Array of dimension (`lda`, `n`).
 *                        On entry, the `m`-by-`n` matrix `A`.
 *                        On exit, `A` contains the triangular (or trapezoidal) matrix
 *                        described in the Purpose section.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in,out] B       Array of dimension (`ldb`, `n`).
 *                        On entry, the `p`-by-`n` matrix `B`.
 *                        On exit, `B` contains the triangular matrix described in
 *                        the Purpose section.
 * @param[in]     ldb     The leading dimension of the array `B`. `ldb>=max(1,p)`.
 * @param[in]     tola
 * @param[in]     tolb    `tola` and `tolb` are the thresholds to determine the effective
 *                        numerical rank of matrix `B` and a subblock of `A`. Generally,
 *                        they are set to
 *                        @rst
 *                        .. code-block:: text
 *
 *                            tola = max(m,n)*norm(A)*MACHEPS,
 *                            tolb = max(p,n)*norm(B)*MACHEPS.
 *                        @endrst
 *                        The size of `tola` and `tolb` may affect the size of backward
 *                        errors of the decomposition.
 * @param[out]    k
 * @param[out]    l       On exit, `k` and `l` specify the dimension of the subblocks
 *                        described in Purpose section.
 *                        `k + l` = effective numerical rank of (A**H,B**H)**H.
 * @param[out]    U       Array of dimension (`ldu`, `m`).
 *                        If `jobu='U'`, `U` contains the unitary matrix U.
 *                        If `jobu='N'`, `U` is not referenced.
 * @param[in]     ldu     The leading dimension of the array `U`. `ldu>=max(1,m)` if
 *                        `jobu='U'`; `ldu>=1` otherwise.
 * @param[out]    V       Array of dimension (`ldv`, `p`).
 *                        If `jobv='V'`, `V` contains the unitary matrix V.
 *                        If `jobv='N'`, `V` is not referenced.
 * @param[in]     ldv     The leading dimension of the array `V`. `ldv>=max(1,p)` if
 *                        `jobv='V'`; `ldv>=1` otherwise.
 * @param[out]    Q       Array of dimension (`ldq`, `n`).
 *                        If `jobq='Q'`, `Q` contains the unitary matrix Q.
 *                        If `jobq='N'`, `Q` is not referenced.
 * @param[in]     ldq     The leading dimension of the array `Q`. `ldq>=max(1,n)` if
 *                        `jobq='Q'`; `ldq>=1` otherwise.
 * @param[out]    iwork   Workspace array of dimension (`n`).
 * @param[out]    rwork   Workspace array of dimension (`2*n`).
 * @param[out]    tau     Array of dimension (`n`).
 * @param[out]    work    Array of dimension (`max(1,lwork)`).
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The dimension of the array `work`.
 *                        If `n>0` and `max(m,p)>0`, `lwork>=max(m,p,n+1)` if
 *                        `jobv='V'`, and `lwork>=max(m,n+1)` otherwise.
 *                        `lwork>=1` if `n=0` or `max(m,p)=0`.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` array, returns
 *                        this value as the first entry of the `work` array, and no error
 *                        message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                        - `info=0`: successful exit
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *
 * @par Further Details:
 * @rst
 * The subroutine uses LAPACK subroutine CGEQP3 for the QR factorization
 * with column pivoting to detect the effective numerical rank of the
 * a matrix. It may be replaced by a better rank determination strategy.
 *
 * CGGSVP3 replaces the deprecated subroutine ZGGSVP.
 * @endrst
 */
void cggsvp3(const char* jobu, const char* jobv, const char* jobq,
             const INT m, const INT p, const INT n,
             c64* restrict A, const INT lda,
             c64* restrict B, const INT ldb,
             const f32 tola, const f32 tolb,
             INT* k, INT* l,
             c64* restrict U, const INT ldu,
             c64* restrict V, const INT ldv,
             c64* restrict Q, const INT ldq,
             INT* restrict iwork,
             f32* restrict rwork,
             c64* restrict tau,
             c64* restrict work, const INT lwork,
             INT* info)
{
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 CONE = CMPLXF(1.0f, 0.0f);

    INT wantu, wantv, wantq, lquery;
    INT forwrd = 1;
    INT i, j, lwkopt, lwmin;
    INT minval, ierr;

    wantu = (jobu[0] == 'U' || jobu[0] == 'u');
    wantv = (jobv[0] == 'V' || jobv[0] == 'v');
    wantq = (jobq[0] == 'Q' || jobq[0] == 'q');
    lquery = (lwork == -1);
    lwkopt = 1;

    /* CGEQP3 needs N+1, the unblocked QR, RQ and
     * unitary-transformation routines need M or N, and
     * CUNG2R needs P to form V. */
    if (n > 0 && (m > p ? m : p) > 0) {
        if (wantv) {
            lwmin = (m > p) ? m : p;
            lwmin = (lwmin > n + 1) ? lwmin : n + 1;
        } else {
            lwmin = (m > n + 1) ? m : n + 1;
        }
    } else {
        lwmin = 1;
    }

    *info = 0;
    if (!wantu && !(jobu[0] == 'N' || jobu[0] == 'n')) {
        *info = -1;
    } else if (!wantv && !(jobv[0] == 'N' || jobv[0] == 'n')) {
        *info = -2;
    } else if (!wantq && !(jobq[0] == 'N' || jobq[0] == 'n')) {
        *info = -3;
    } else if (m < 0) {
        *info = -4;
    } else if (p < 0) {
        *info = -5;
    } else if (n < 0) {
        *info = -6;
    } else if (lda < (1 > m ? 1 : m)) {
        *info = -8;
    } else if (ldb < (1 > p ? 1 : p)) {
        *info = -10;
    } else if (ldu < 1 || (wantu && ldu < m)) {
        *info = -16;
    } else if (ldv < 1 || (wantv && ldv < p)) {
        *info = -18;
    } else if (ldq < 1 || (wantq && ldq < n)) {
        *info = -20;
    } else if (lwork < lwmin && !lquery) {
        *info = -25;
    }

    if (*info == 0) {
        cgeqp3(p, n, B, ldb, iwork, tau, work, -1, rwork, &ierr);
        lwkopt = (INT)crealf(work[0]);
        if (wantv) {
            if (p > lwkopt) lwkopt = p;
        }
        minval = n < p ? n : p;
        if (minval > lwkopt) lwkopt = minval;
        if (m > lwkopt) lwkopt = m;
        if (wantq) {
            if (n > lwkopt) lwkopt = n;
        }
        cgeqp3(m, n, A, lda, iwork, tau, work, -1, rwork, &ierr);
        lwkopt = (lwkopt > (INT)crealf(work[0])) ? lwkopt : (INT)crealf(work[0]);
        lwkopt = (lwmin > lwkopt) ? lwmin : lwkopt;
        work[0] = CMPLXF((f32)lwkopt, 0.0f);
    }

    if (*info != 0) {
        xerbla("CGGSVP3", -(*info));
        return;
    }
    if (lquery) {
        return;
    }

    for (i = 0; i < n; i++) {
        iwork[i] = 0;
    }
    cgeqp3(p, n, B, ldb, iwork, tau, work, lwork, rwork, info);

    clapmt(forwrd, m, n, A, lda, iwork);

    *l = 0;
    minval = p < n ? p : n;
    for (i = 0; i < minval; i++) {
        if (cabsf(B[i + i * ldb]) > tolb) {
            (*l)++;
        }
    }

    if (wantv) {
        claset("F", p, p, CZERO, CZERO, V, ldv);
        if (p > 1) {
            clacpy("L", p - 1, n, &B[1], ldb, &V[1], ldv);
        }
        minval = p < n ? p : n;
        cung2r(p, p, minval, V, ldv, tau, work, &ierr);
    }

    for (j = 0; j < *l - 1; j++) {
        for (i = j + 1; i < *l; i++) {
            B[i + j * ldb] = CZERO;
        }
    }
    if (p > *l) {
        claset("F", p - *l, n, CZERO, CZERO, &B[*l], ldb);
    }

    if (wantq) {
        claset("F", n, n, CZERO, CONE, Q, ldq);
        clapmt(forwrd, n, n, Q, ldq, iwork);
    }

    if (p >= *l && n != *l) {
        cgerq2(*l, n, B, ldb, tau, work, &ierr);

        cunmr2("R", "C", m, n, *l, B, ldb, tau, A, lda, work, &ierr);

        if (wantq) {
            cunmr2("R", "C", n, n, *l, B, ldb, tau, Q, ldq, work, &ierr);
        }

        claset("F", *l, n - *l, CZERO, CZERO, B, ldb);
        for (j = n - *l; j < n; j++) {
            for (i = j - n + *l + 1; i < *l; i++) {
                B[i + j * ldb] = CZERO;
            }
        }
    }

    for (i = 0; i < n - *l; i++) {
        iwork[i] = 0;
    }
    cgeqp3(m, n - *l, A, lda, iwork, tau, work, lwork, rwork, info);

    *k = 0;
    minval = m < n - *l ? m : n - *l;
    for (i = 0; i < minval; i++) {
        if (cabsf(A[i + i * lda]) > tola) {
            (*k)++;
        }
    }

    minval = m < n - *l ? m : n - *l;
    cunm2r("L", "C", m, *l, minval, A, lda, tau, &A[(n - *l) * lda], lda, work, &ierr);

    if (wantu) {
        claset("F", m, m, CZERO, CZERO, U, ldu);
        if (m > 1) {
            clacpy("L", m - 1, n - *l, &A[1], lda, &U[1], ldu);
        }
        minval = m < n - *l ? m : n - *l;
        cung2r(m, m, minval, U, ldu, tau, work, &ierr);
    }

    if (wantq) {
        clapmt(forwrd, n, n - *l, Q, ldq, iwork);
    }

    for (j = 0; j < *k - 1; j++) {
        for (i = j + 1; i < *k; i++) {
            A[i + j * lda] = CZERO;
        }
    }
    if (m > *k) {
        claset("F", m - *k, n - *l, CZERO, CZERO, &A[*k], lda);
    }

    if (n - *l > *k) {
        cgerq2(*k, n - *l, A, lda, tau, work, &ierr);

        if (wantq) {
            cunmr2("R", "C", n, n - *l, *k, A, lda, tau, Q, ldq, work, &ierr);
        }

        claset("F", *k, n - *l - *k, CZERO, CZERO, A, lda);
        for (j = n - *l - *k; j < n - *l; j++) {
            for (i = j - n + *l + *k + 1; i < *k; i++) {
                A[i + j * lda] = CZERO;
            }
        }
    }

    if (m > *k) {
        cgeqr2(m - *k, *l, &A[*k + (n - *l) * lda], lda, tau, work, &ierr);

        if (wantu) {
            minval = m - *k < *l ? m - *k : *l;
            cunm2r("R", "N", m, m - *k, minval,
                   &A[*k + (n - *l) * lda], lda, tau, &U[*k * ldu], ldu, work, &ierr);
        }

        for (j = n - *l; j < n; j++) {
            for (i = j - n + *k + *l + 1; i < m; i++) {
                A[i + j * lda] = CZERO;
            }
        }
    }

    work[0] = CMPLXF((f32)lwkopt, 0.0f);
}
