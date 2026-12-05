/**
 * @file sggsvp3.c
 * @brief SGGSVP3 computes orthogonal matrices U, V, Q for GSVD preprocessing.
 */

#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_single.h"

/**
 * SGGSVP3 computes orthogonal matrices U, V and Q such that
 * @rst
 * .. code-block:: text
 *
 *                        N-K-L  K    L
 *      U**T*A*Q =     K ( 0    A12  A13 )  if M-K-L >= 0;
 *                     L ( 0     0   A23 )
 *                 M-K-L ( 0     0    0  )
 *
 *                      N-K-L  K    L
 *             =     K ( 0    A12  A13 )  if M-K-L < 0;
 *                 M-K ( 0     0   A23 )
 *
 *                      N-K-L  K    L
 *      V**T*B*Q =   L ( 0     0   B13 )
 *                 P-L ( 0     0    0  )
 * @endrst
 * where the `k`-by-`k` matrix A12 and `l`-by-`l` matrix B13 are nonsingular
 * upper triangular; A23 is `l`-by-`l` upper triangular if `m-k-l >= 0`,
 * otherwise A23 is (`m-k`)-by-`l` upper trapezoidal.  `k+l` = the effective
 * numerical rank of the (`m+p`)-by-`n` matrix (A**T,B**T)**T.
 *
 * This decomposition is the preprocessing step for computing the
 * Generalized Singular Value Decomposition (GSVD), see subroutine
 * SGGSVD3.
 *
 * @param[in]     jobu
 *                        - `'U'`: Orthogonal matrix U is computed;
 *                        - `'N'`: U is not computed.
 * @param[in]     jobv
 *                        - `'V'`: Orthogonal matrix V is computed;
 *                        - `'N'`: V is not computed.
 * @param[in]     jobq
 *                        - `'Q'`: Orthogonal matrix Q is computed;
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
 *                        `k + l` = effective numerical rank of (A**T,B**T)**T.
 * @param[out]    U       Array of dimension (`ldu`, `m`).
 *                        If `jobu='U'`, `U` contains the orthogonal matrix U.
 *                        If `jobu='N'`, `U` is not referenced.
 * @param[in]     ldu     The leading dimension of the array `U`. `ldu>=max(1,m)` if
 *                        `jobu='U'`; `ldu>=1` otherwise.
 * @param[out]    V       Array of dimension (`ldv`, `p`).
 *                        If `jobv='V'`, `V` contains the orthogonal matrix V.
 *                        If `jobv='N'`, `V` is not referenced.
 * @param[in]     ldv     The leading dimension of the array `V`. `ldv>=max(1,p)` if
 *                        `jobv='V'`; `ldv>=1` otherwise.
 * @param[out]    Q       Array of dimension (`ldq`, `n`).
 *                        If `jobq='Q'`, `Q` contains the orthogonal matrix Q.
 *                        If `jobq='N'`, `Q` is not referenced.
 * @param[in]     ldq     The leading dimension of the array `Q`. `ldq>=max(1,n)` if
 *                        `jobq='Q'`; `ldq>=1` otherwise.
 * @param[out]    iwork   Workspace array of dimension (`n`).
 * @param[out]    tau     Array of dimension (`n`).
 * @param[out]    work    Array of dimension (`max(1,lwork)`).
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The dimension of the array `work`.
 *                        If `n>0` and `max(m,p)>0`, `lwork>=max(m,p,3*n+1)` if
 *                        `jobv='V'`, and `lwork>=max(m,3*n+1)` otherwise.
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
 * The subroutine uses LAPACK subroutine SGEQP3 for the QR factorization
 * with column pivoting to detect the effective numerical rank of the
 * a matrix. It may be replaced by a better rank determination strategy.
 *
 * SGGSVP3 replaces the deprecated subroutine DGGSVP.
 * @endrst
 */
void sggsvp3(const char* jobu, const char* jobv, const char* jobq,
             const INT m, const INT p, const INT n,
             f32* restrict A, const INT lda,
             f32* restrict B, const INT ldb,
             const f32 tola, const f32 tolb,
             INT* k, INT* l,
             f32* restrict U, const INT ldu,
             f32* restrict V, const INT ldv,
             f32* restrict Q, const INT ldq,
             INT* restrict iwork,
             f32* restrict tau,
             f32* restrict work, const INT lwork,
             INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;

    INT wantu, wantv, wantq, lquery;
    INT forwrd = 1;
    INT i, j, lwkopt, lwmin;
    INT minval, ierr;

    wantu = (jobu[0] == 'U' || jobu[0] == 'u');
    wantv = (jobv[0] == 'V' || jobv[0] == 'v');
    wantq = (jobq[0] == 'Q' || jobq[0] == 'q');
    lquery = (lwork == -1);
    lwkopt = 1;

    /* SGEQP3 needs 3*N+1, the unblocked QR, RQ and
     * orthogonal-transformation routines need M or N, and
     * SORG2R needs P to form V. */
    if (n > 0 && (m > p ? m : p) > 0) {
        if (wantv) {
            lwmin = (m > p) ? m : p;
            lwmin = (lwmin > 3 * n + 1) ? lwmin : 3 * n + 1;
        } else {
            lwmin = (m > 3 * n + 1) ? m : 3 * n + 1;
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
        *info = -24;
    }

    if (*info == 0) {
        sgeqp3(p, n, B, ldb, iwork, tau, work, -1, &ierr);
        lwkopt = (INT)work[0];
        if (wantv) {
            if (p > lwkopt) lwkopt = p;
        }
        minval = n < p ? n : p;
        if (minval > lwkopt) lwkopt = minval;
        if (m > lwkopt) lwkopt = m;
        if (wantq) {
            if (n > lwkopt) lwkopt = n;
        }
        sgeqp3(m, n, A, lda, iwork, tau, work, -1, &ierr);
        lwkopt = (lwkopt > (INT)work[0]) ? lwkopt : (INT)work[0];
        lwkopt = (lwmin > lwkopt) ? lwmin : lwkopt;
        work[0] = sroundup_lwork(lwkopt);
    }

    if (*info != 0) {
        xerbla("SGGSVP3", -(*info));
        return;
    }
    if (lquery) {
        return;
    }

    for (i = 0; i < n; i++) {
        iwork[i] = 0;
    }
    sgeqp3(p, n, B, ldb, iwork, tau, work, lwork, info);

    slapmt(forwrd, m, n, A, lda, iwork);

    *l = 0;
    minval = p < n ? p : n;
    for (i = 0; i < minval; i++) {
        if (fabsf(B[i + i * ldb]) > tolb) {
            (*l)++;
        }
    }

    if (wantv) {
        slaset("F", p, p, ZERO, ZERO, V, ldv);
        if (p > 1) {
            slacpy("L", p - 1, n, &B[1], ldb, &V[1], ldv);
        }
        minval = p < n ? p : n;
        sorg2r(p, p, minval, V, ldv, tau, work, &ierr);
    }

    for (j = 0; j < *l - 1; j++) {
        for (i = j + 1; i < *l; i++) {
            B[i + j * ldb] = ZERO;
        }
    }
    if (p > *l) {
        slaset("F", p - *l, n, ZERO, ZERO, &B[*l], ldb);
    }

    if (wantq) {
        slaset("F", n, n, ZERO, ONE, Q, ldq);
        slapmt(forwrd, n, n, Q, ldq, iwork);
    }

    if (p >= *l && n != *l) {
        sgerq2(*l, n, B, ldb, tau, work, &ierr);

        sormr2("R", "T", m, n, *l, B, ldb, tau, A, lda, work, &ierr);

        if (wantq) {
            sormr2("R", "T", n, n, *l, B, ldb, tau, Q, ldq, work, &ierr);
        }

        slaset("F", *l, n - *l, ZERO, ZERO, B, ldb);
        for (j = n - *l; j < n; j++) {
            for (i = j - n + *l + 1; i < *l; i++) {
                B[i + j * ldb] = ZERO;
            }
        }
    }

    for (i = 0; i < n - *l; i++) {
        iwork[i] = 0;
    }
    sgeqp3(m, n - *l, A, lda, iwork, tau, work, lwork, info);

    *k = 0;
    minval = m < n - *l ? m : n - *l;
    for (i = 0; i < minval; i++) {
        if (fabsf(A[i + i * lda]) > tola) {
            (*k)++;
        }
    }

    minval = m < n - *l ? m : n - *l;
    sorm2r("L", "T", m, *l, minval, A, lda, tau, &A[(n - *l) * lda], lda, work, &ierr);

    if (wantu) {
        slaset("F", m, m, ZERO, ZERO, U, ldu);
        if (m > 1) {
            slacpy("L", m - 1, n - *l, &A[1], lda, &U[1], ldu);
        }
        minval = m < n - *l ? m : n - *l;
        sorg2r(m, m, minval, U, ldu, tau, work, &ierr);
    }

    if (wantq) {
        slapmt(forwrd, n, n - *l, Q, ldq, iwork);
    }

    for (j = 0; j < *k - 1; j++) {
        for (i = j + 1; i < *k; i++) {
            A[i + j * lda] = ZERO;
        }
    }
    if (m > *k) {
        slaset("F", m - *k, n - *l, ZERO, ZERO, &A[*k], lda);
    }

    if (n - *l > *k) {
        sgerq2(*k, n - *l, A, lda, tau, work, &ierr);

        if (wantq) {
            sormr2("R", "T", n, n - *l, *k, A, lda, tau, Q, ldq, work, &ierr);
        }

        slaset("F", *k, n - *l - *k, ZERO, ZERO, A, lda);
        for (j = n - *l - *k; j < n - *l; j++) {
            for (i = j - n + *l + *k + 1; i < *k; i++) {
                A[i + j * lda] = ZERO;
            }
        }
    }

    if (m > *k) {
        sgeqr2(m - *k, *l, &A[*k + (n - *l) * lda], lda, tau, work, &ierr);

        if (wantu) {
            minval = m - *k < *l ? m - *k : *l;
            sorm2r("R", "N", m, m - *k, minval,
                   &A[*k + (n - *l) * lda], lda, tau, &U[*k * ldu], ldu, work, &ierr);
        }

        for (j = n - *l; j < n; j++) {
            for (i = j - n + *k + *l + 1; i < m; i++) {
                A[i + j * lda] = ZERO;
            }
        }
    }

    work[0] = sroundup_lwork(lwkopt);
}
