/**
 * @file cggsvd3.c
 * @brief CGGSVD3 computes the generalized singular value decomposition.
 */

#include <complex.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CGGSVD3 computes the generalized singular value decomposition (GSVD)
 * of an `m`-by-`n` complex matrix A and `p`-by-`n` complex matrix B:
 * @rst
 * .. code-block:: text
 *
 *     U**H*A*Q = D1*( 0 R ),    V**H*B*Q = D2*( 0 R )
 * @endrst
 * where U, V and Q are unitary matrices.
 * Let K+L = the effective numerical rank of the
 * matrix (A**H,B**H)**H, then R is a (K+L)-by-(K+L) nonsingular upper
 * triangular matrix, D1 and D2 are M-by-(K+L) and P-by-(K+L) "diagonal"
 * matrices and of the following structures, respectively:
 *
 * If M-K-L >= 0,
 * @rst
 * .. code-block:: text
 *
 *                        K  L
 *           D1 =     K ( I  0 )
 *                    L ( 0  C )
 *                M-K-L ( 0  0 )
 *
 *                      K  L
 *           D2 =   L ( 0  S )
 *                P-L ( 0  0 )
 *
 *                    N-K-L  K    L
 *      ( 0 R ) = K (  0   R11  R12 )
 *                L (  0    0   R22 )
 *
 * where
 *
 * .. code-block:: text
 *
 *     C = diag( alpha[k], ... , alpha[k+l-1] ),
 *     S = diag( beta[k],  ... , beta[k+l-1] ),
 *     C**2 + S**2 = I.
 *
 * R is stored in ``A[0:k+l-1, n-k-l:n-1]`` on exit.
 * @endrst
 * If M-K-L < 0,
 * @rst
 * .. code-block:: text
 *
 *                      K M-K K+L-M
 *           D1 =   K ( I  0    0   )
 *                M-K ( 0  C    0   )
 *
 *                        K M-K K+L-M
 *           D2 =   M-K ( 0  S    0  )
 *                K+L-M ( 0  0    I  )
 *                  P-L ( 0  0    0  )
 *
 *                       N-K-L  K   M-K  K+L-M
 *      ( 0 R ) =     K ( 0    R11  R12  R13  )
 *                  M-K ( 0     0   R22  R23  )
 *                K+L-M ( 0     0    0   R33  )
 *
 * where
 *
 * .. code-block:: text
 *
 *     C = diag( alpha[k], ... , alpha[m-1] ),
 *     S = diag( beta[k],  ... , beta[m-1] ),
 *     C**2 + S**2 = I.
 *
 *     (R11 R12 R13 ) is stored in A[0:m-1, n-k-l:n-1], and R33 is stored
 *     ( 0  R22 R23 )
 *     in B[m-k:l-1, n+m-k-l:n-1] on exit.
 * @endrst
 * The routine computes C, S, R, and optionally the unitary
 * transformation matrices U, V and Q.
 *
 * In particular, if B is an `n`-by-`n` nonsingular matrix, then the GSVD of
 * A and B implicitly gives the SVD of A*inv(B):
 * @rst
 * .. code-block:: text
 *
 *     A*inv(B) = U*(D1*inv(D2))*V**H.
 * @endrst
 * If ( A**H,B**H)**H has orthonormal columns, then the GSVD of A and B is also
 * equal to the CS decomposition of A and B. Furthermore, the GSVD can
 * be used to derive the solution of the eigenvalue problem:
 * @rst
 * .. code-block:: text
 *
 *     A**H*A x = lambda* B**H*B x.
 * @endrst
 * In some literature, the GSVD of A and B is presented in the form
 * @rst
 * .. code-block:: text
 *
 *     U**H*A*X = ( 0 D1 ),   V**H*B*X = ( 0 D2 )
 * @endrst
 * where U and V are orthogonal and X is nonsingular, and D1 and D2 are
 * "diagonal". The former GSVD form can be converted to the latter
 * form by taking the nonsingular matrix X as
 * @rst
 * .. code-block:: text
 *
 *     X = Q*(  I   0    )
 *           (  0 inv(R) )
 * @endrst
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
 * @param[in]     m       The number of rows of the matrix `A`. `m>=0`.
 * @param[in]     n       The number of columns of the matrices `A` and `B`. `n>=0`.
 * @param[in]     p       The number of rows of the matrix `B`. `p>=0`.
 * @param[out]    k       On exit, `k` and `l` specify the dimension of the subblocks
 *                        described in Purpose.
 *                        K + L = effective numerical rank of (A**H,B**H)**H.
 * @param[out]    l       On exit, `k` and `l` specify the dimension of the subblocks
 *                        described in Purpose.
 *                        K + L = effective numerical rank of (A**H,B**H)**H.
 * @param[in,out] A       Array of dimension `(lda,n)`.
 *                        On entry, the `m`-by-`n` matrix `A`.
 *                        On exit, `A` contains the triangular matrix R, or part of R.
 *                        See Purpose for details.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in,out] B       Array of dimension `(ldb,n)`.
 *                        On entry, the `p`-by-`n` matrix `B`.
 *                        On exit, `B` contains part of the triangular matrix R if
 *                        M-K-L < 0. See Purpose for details.
 * @param[in]     ldb     The leading dimension of the array `B`. `ldb>=max(1,p)`.
 * @param[out]    alpha   Array of dimension `n`.
 *                        On exit, `alpha` and `beta` contain the generalized singular
 *                        value pairs of A and B;
 *                        @rst
 *                        .. code-block:: text
 *
 *                              alpha[0:k-1] = 1,
 *                              beta[0:k-1]  = 0,
 *                            and if M-K-L >= 0,
 *                              alpha[k:k+l-1] = C,
 *                              beta[k:k+l-1]  = S,
 *                            or if M-K-L < 0,
 *                              alpha[k:m-1]=C, alpha[m:k+l-1]=0
 *                              beta[k:m-1] =S, beta[m:k+l-1] =1
 *                            and
 *                              alpha[k+l:n-1] = 0
 *                              beta[k+l:n-1]  = 0
 *                        @endrst
 * @param[out]    beta    Array of dimension `n`.
 *                        See `alpha`.
 * @param[out]    U       Array of dimension `(ldu,m)`.
 *                        If `jobu='U'`, `U` contains the `m`-by-`m` unitary matrix U.
 *                        If `jobu='N'`, `U` is not referenced.
 * @param[in]     ldu     The leading dimension of the array `U`. `ldu>=max(1,m)` if
 *                        `jobu='U'`; `ldu>=1` otherwise.
 * @param[out]    V       Array of dimension `(ldv,p)`.
 *                        If `jobv='V'`, `V` contains the `p`-by-`p` unitary matrix V.
 *                        If `jobv='N'`, `V` is not referenced.
 * @param[in]     ldv     The leading dimension of the array `V`. `ldv>=max(1,p)` if
 *                        `jobv='V'`; `ldv>=1` otherwise.
 * @param[out]    Q       Array of dimension `(ldq,n)`.
 *                        If `jobq='Q'`, `Q` contains the `n`-by-`n` unitary matrix Q.
 *                        If `jobq='N'`, `Q` is not referenced.
 * @param[in]     ldq     The leading dimension of the array `Q`. `ldq>=max(1,n)` if
 *                        `jobq='Q'`; `ldq>=1` otherwise.
 * @param[out]    work    Array of dimension `max(1,lwork)`.
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The dimension of the array `work`.
 *                        If `n>0` and `max(m,p)>0`, `lwork>=n+max(m,p,n+1)` if
 *                        `jobv='V'`, and `lwork>=n+max(m,n+1)` otherwise.
 *                        `lwork>=max(1,2*n)` if `n=0` or `max(m,p)=0`.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` array, returns
 *                        this value as the first entry of the `work` array, and no error
 *                        message related to `lwork` is issued by XERBLA.
 * @param[out]    rwork   Array of dimension `2*n`.
 * @param[out]    iwork   Array of dimension `n`.
 *                        On exit, `iwork` stores the sorting information. More
 *                        precisely, the following loop will sort `alpha`
 *                        @rst
 *                        .. code-block:: text
 *
 *                            for i = k, min(m,k+l)-1
 *                                swap alpha[i] and alpha[iwork[i]]
 *                            endfor
 *                        @endrst
 *                        such that `alpha[0]>=alpha[1]>=...>=alpha[n-1]`.
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                        - `info>0`: if `info=1`, the Jacobi-type procedure failed to
 *                          converge. For further details, see subroutine CTGSJA.
 *
 * @par Internal Parameters:
 * @rst
 * .. code-block:: text
 *
 *     TOLA
 *     TOLB    TOLA and TOLB are the thresholds to determine the effective
 *             rank of (A**H,B**H)**H. Generally, they are set to
 *                      TOLA = MAX(M,N)*norm(A)*MACHEPS,
 *                      TOLB = MAX(P,N)*norm(B)*MACHEPS.
 *             The size of TOLA and TOLB may affect the size of backward
 *             errors of the decomposition.
 * @endrst
 *
 * @par Further Details:
 * @rst
 * CGGSVD3 replaces the deprecated subroutine CGGSVD.
 * @endrst
 */
void cggsvd3(const char* jobu, const char* jobv, const char* jobq,
             const INT m, const INT n, const INT p,
             INT* k, INT* l,
             c64* restrict A, const INT lda,
             c64* restrict B, const INT ldb,
             f32* restrict alpha, f32* restrict beta,
             c64* restrict U, const INT ldu,
             c64* restrict V, const INT ldv,
             c64* restrict Q, const INT ldq,
             c64* restrict work, const INT lwork,
             f32* restrict rwork,
             INT* restrict iwork, INT* info)
{
    INT wantu, wantv, wantq, lquery;
    INT i, j, ibnd, isub, ncycle, lwkopt, lwmin;
    f32 anorm, bnorm, smax, temp, tola = 0.0f, tolb = 0.0f, ulp, unfl;

    wantu = (jobu[0] == 'U' || jobu[0] == 'u');
    wantv = (jobv[0] == 'V' || jobv[0] == 'v');
    wantq = (jobq[0] == 'Q' || jobq[0] == 'q');
    lquery = (lwork == -1);
    lwkopt = 1;

    /* work[0:n-1] holds the TAU of CGGSVP3, which gets work[n:lwork-1]
     * as its workspace, and CTGSJA uses work[0:2*n-1]. */
    if (n > 0 && (m > p ? m : p) > 0) {
        if (wantv) {
            lwmin = (m > p) ? m : p;
            lwmin = n + ((lwmin > n + 1) ? lwmin : n + 1);
        } else {
            lwmin = n + ((m > n + 1) ? m : n + 1);
        }
    } else {
        lwmin = (1 > 2 * n) ? 1 : 2 * n;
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
    } else if (n < 0) {
        *info = -5;
    } else if (p < 0) {
        *info = -6;
    } else if (lda < (1 > m ? 1 : m)) {
        *info = -10;
    } else if (ldb < (1 > p ? 1 : p)) {
        *info = -12;
    } else if (ldu < 1 || (wantu && ldu < m)) {
        *info = -16;
    } else if (ldv < 1 || (wantv && ldv < p)) {
        *info = -18;
    } else if (ldq < 1 || (wantq && ldq < n)) {
        *info = -20;
    } else if (lwork < lwmin && !lquery) {
        *info = -22;
    }

    if (*info == 0) {
        cggsvp3(jobu, jobv, jobq, m, p, n, A, lda, B, ldb,
                tola, tolb, k, l, U, ldu, V, ldv, Q, ldq,
                iwork, rwork, NULL, work, -1, info);
        lwkopt = n + (INT)crealf(work[0]);
        if (2 * n > lwkopt) lwkopt = 2 * n;
        lwkopt = (lwmin > lwkopt) ? lwmin : lwkopt;
        work[0] = CMPLXF((f32)lwkopt, 0.0f);
    }

    if (*info != 0) {
        xerbla("CGGSVD3", -(*info));
        return;
    }
    if (lquery) {
        return;
    }

    anorm = clange("1", m, n, A, lda, rwork);
    bnorm = clange("1", p, n, B, ldb, rwork);

    ulp = slamch("P");
    unfl = slamch("S");
    tola = (m > n ? m : n) * (anorm > unfl ? anorm : unfl) * ulp;
    tolb = (p > n ? p : n) * (bnorm > unfl ? bnorm : unfl) * ulp;

    cggsvp3(jobu, jobv, jobq, m, p, n, A, lda, B, ldb,
            tola, tolb, k, l, U, ldu, V, ldv, Q, ldq,
            iwork, rwork, work, &work[n], lwork - n, info);

    ctgsja(jobu, jobv, jobq, m, p, n, *k, *l, A, lda, B, ldb,
           tola, tolb, alpha, beta, U, ldu, V, ldv, Q, ldq,
           work, &ncycle, info);

    cblas_scopy(n, alpha, 1, rwork, 1);
    ibnd = *l;
    if (m - *k < ibnd) ibnd = m - *k;
    for (i = 0; i < ibnd; i++) {
        isub = i;
        smax = rwork[*k + i];
        for (j = i + 1; j < ibnd; j++) {
            temp = rwork[*k + j];
            if (temp > smax) {
                isub = j;
                smax = temp;
            }
        }
        if (isub != i) {
            rwork[*k + isub] = rwork[*k + i];
            rwork[*k + i] = smax;
            iwork[*k + i] = *k + isub;
        } else {
            iwork[*k + i] = *k + i;
        }
    }

    work[0] = CMPLXF((f32)lwkopt, 0.0f);
}
