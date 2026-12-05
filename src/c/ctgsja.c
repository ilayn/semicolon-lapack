/**
 * @file ctgsja.c
 * @brief CTGSJA computes the GSVD of two upper triangular matrices.
 */

#include <complex.h>
#include <math.h>
#include <float.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

#define MAXIT 40

/**
 * CTGSJA computes the generalized singular value decomposition (GSVD)
 * of two complex upper triangular (or trapezoidal) matrices A and B.
 *
 * On entry, it is assumed that matrices A and B have the following
 * forms, which may be obtained by the preprocessing subroutine ZGGSVP
 * from a general `m`-by-`n` matrix A and `p`-by-`n` matrix B:
 * @rst
 * .. code-block:: text
 *
 *                  N-K-L  K    L
 *        A =    K ( 0    A12  A13 ) if M-K-L >= 0;
 *               L ( 0     0   A23 )
 *           M-K-L ( 0     0    0  )
 *
 *                N-K-L  K    L
 *        A =  K ( 0    A12  A13 ) if M-K-L < 0;
 *           M-K ( 0     0   A23 )
 *
 *                N-K-L  K    L
 *        B =  L ( 0     0   B13 )
 *           P-L ( 0     0    0  )
 * @endrst
 * where the `k`-by-`k` matrix A12 and `l`-by-`l` matrix B13 are nonsingular
 * upper triangular; A23 is `l`-by-`l` upper triangular if `m-k-l >= 0`,
 * otherwise A23 is (`m-k`)-by-`l` upper trapezoidal.
 *
 * On exit,
 * @rst
 * .. code-block:: text
 *
 *     U**H *A*Q = D1*( 0 R ),    V**H *B*Q = D2*( 0 R ),
 * @endrst
 * where U, V and Q are unitary matrices.
 * R is a nonsingular upper triangular matrix, and D1 and D2 are
 * "diagonal" matrices, which are of the following structures:
 *
 * If `m-k-l >= 0`,
 * @rst
 * .. code-block:: text
 *
 *                         K  L
 *            D1 =     K ( I  0 )
 *                     L ( 0  C )
 *                 M-K-L ( 0  0 )
 *
 *                       K  L
 *            D2 = L   ( 0  S )
 *                 P-L ( 0  0 )
 *
 *                    N-K-L  K    L
 *       ( 0 R ) = K (  0   R11  R12 ) K
 *                 L (  0    0   R22 ) L
 *
 *     where
 *
 *       C = diag( alpha[k], ... , alpha[k+l-1] ),
 *       S = diag( beta[k],  ... , beta[k+l-1] ),
 *       C**2 + S**2 = I.
 *
 *       R is stored in A[0:k+l-1, n-k-l:n-1] on exit.
 * @endrst
 * If `m-k-l < 0`,
 * @rst
 * .. code-block:: text
 *
 *                    K M-K K+L-M
 *         D1 =   K ( I  0    0   )
 *              M-K ( 0  C    0   )
 *
 *                      K M-K K+L-M
 *         D2 =   M-K ( 0  S    0   )
 *              K+L-M ( 0  0    I   )
 *                P-L ( 0  0    0   )
 *
 *                    N-K-L  K   M-K  K+L-M
 *     ( 0 R ) =    K ( 0    R11  R12  R13  )
 *               M-K ( 0     0   R22  R23  )
 *             K+L-M ( 0     0    0   R33  )
 *
 *     where
 *     C = diag( alpha[k], ... , alpha[m-1] ),
 *     S = diag( beta[k],  ... , beta[m-1] ),
 *     C**2 + S**2 = I.
 *
 *     R = ( R11 R12 R13 ) is stored in A[0:m-1, n-k-l:n-1] and R33 is stored
 *         (  0  R22 R23 )
 *     in B[m-k:l-1, n+m-k-l:n-1] on exit.
 * @endrst
 * The computation of the unitary transformation matrices U, V or Q
 * is optional.  These matrices may either be formed explicitly, or they
 * may be postmultiplied into input matrices U1, V1, or Q1.
 *
 * @param[in]     jobu
 *                        - `'U'`: `U` must contain a unitary matrix U1 on entry, and
 *                          the product U1*U is returned;
 *                        - `'I'`: `U` is initialized to the unit matrix, and the
 *                          unitary matrix U is returned;
 *                        - `'N'`: U is not computed.
 * @param[in]     jobv
 *                        - `'V'`: `V` must contain a unitary matrix V1 on entry, and
 *                          the product V1*V is returned;
 *                        - `'I'`: `V` is initialized to the unit matrix, and the
 *                          unitary matrix V is returned;
 *                        - `'N'`: V is not computed.
 * @param[in]     jobq
 *                        - `'Q'`: `Q` must contain a unitary matrix Q1 on entry, and
 *                          the product Q1*Q is returned;
 *                        - `'I'`: `Q` is initialized to the unit matrix, and the
 *                          unitary matrix Q is returned;
 *                        - `'N'`: Q is not computed.
 * @param[in]     m       The number of rows of the matrix `A`.  `m>=0`.
 * @param[in]     p       The number of rows of the matrix `B`.  `p>=0`.
 * @param[in]     n       The number of columns of the matrices `A` and `B`.  `n>=0`.
 * @param[in]     k
 * @param[in]     l       `k` and `l` specify the subblocks in the input matrices A and B:
 *                        `A23 = A[k:min(k+l,m)-1, n-l:n-1]` and `B13 = B[0:l-1, n-l:n-1]`
 *                        of A and B, whose GSVD is going to be computed by CTGSJA.
 *                        See Further Details.
 * @param[in,out] A       Array of dimension (`lda`, `n`).
 *                        On entry, the `m`-by-`n` matrix `A`.
 *                        On exit, `A[0:min(k+l,m)-1, n-k-l:n-1]` contains the triangular
 *                        matrix R or part of R.  See Purpose for details.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in,out] B       Array of dimension (`ldb`, `n`).
 *                        On entry, the `p`-by-`n` matrix `B`.
 *                        On exit, if necessary, `B[m-k:l-1, n+m-k-l:n-1]` contains
 *                        a part of R.  See Purpose for details.
 * @param[in]     ldb     The leading dimension of the array `B`. `ldb>=max(1,p)`.
 * @param[in]     tola
 * @param[in]     tolb    `tola` and `tolb` are the convergence criteria for the Jacobi-
 *                        Kogbetliantz iteration procedure. Generally, they are the
 *                        same as used in the preprocessing step, say
 *                        @rst
 *                        .. code-block:: text
 *
 *                            tola = max(m,n)*norm(A)*MACHEPS,
 *                            tolb = max(p,n)*norm(B)*MACHEPS.
 *                        @endrst
 * @param[out]    alpha   Array of dimension (`n`).
 * @param[out]    beta    Array of dimension (`n`).
 *                        On exit, `alpha` and `beta` contain the generalized singular
 *                        value pairs of A and B;
 *                        @rst
 *                        .. code-block:: text
 *
 *                              alpha[0:k-1] = 1,
 *                              beta[0:k-1]  = 0,
 *                            and if m-k-l >= 0,
 *                              alpha[k:k+l-1] = diag(C),
 *                              beta[k:k+l-1]  = diag(S),
 *                            or if m-k-l < 0,
 *                              alpha[k:m-1] = C, alpha[m:k+l-1] = 0
 *                              beta[k:m-1]  = S, beta[m:k+l-1]  = 1.
 *                            Furthermore, if k+l < n,
 *                              alpha[k+l:n-1] = 0 and
 *                              beta[k+l:n-1]  = 0.
 *                        @endrst
 * @param[in,out] U       Array of dimension (`ldu`, `m`).
 *                        On entry, if `jobu='U'`, `U` must contain a matrix U1 (usually
 *                        the unitary matrix returned by ZGGSVP).
 *                        On exit,
 *                        if `jobu='I'`, `U` contains the unitary matrix U;
 *                        if `jobu='U'`, `U` contains the product U1*U.
 *                        If `jobu='N'`, `U` is not referenced.
 * @param[in]     ldu     The leading dimension of the array `U`. `ldu>=max(1,m)` if
 *                        `jobu='U'` or `jobu='I'`; `ldu>=1` otherwise.
 * @param[in,out] V       Array of dimension (`ldv`, `p`).
 *                        On entry, if `jobv='V'`, `V` must contain a matrix V1 (usually
 *                        the unitary matrix returned by ZGGSVP).
 *                        On exit,
 *                        if `jobv='I'`, `V` contains the unitary matrix V;
 *                        if `jobv='V'`, `V` contains the product V1*V.
 *                        If `jobv='N'`, `V` is not referenced.
 * @param[in]     ldv     The leading dimension of the array `V`. `ldv>=max(1,p)` if
 *                        `jobv='V'` or `jobv='I'`; `ldv>=1` otherwise.
 * @param[in,out] Q       Array of dimension (`ldq`, `n`).
 *                        On entry, if `jobq='Q'`, `Q` must contain a matrix Q1 (usually
 *                        the unitary matrix returned by ZGGSVP).
 *                        On exit,
 *                        if `jobq='I'`, `Q` contains the unitary matrix Q;
 *                        if `jobq='Q'`, `Q` contains the product Q1*Q.
 *                        If `jobq='N'`, `Q` is not referenced.
 * @param[in]     ldq     The leading dimension of the array `Q`. `ldq>=max(1,n)` if
 *                        `jobq='Q'` or `jobq='I'`; `ldq>=1` otherwise.
 * @param[out]    work    Workspace array of dimension (`2*n`).
 * @param[out]    ncycle  The number of cycles required for convergence.
 * @param[out]    info
 *                        - `info=0`: successful exit
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                        - `info=1`: the procedure does not converge after MAXIT cycles.
 *
 * @par Internal Parameters:
 * @rst
 * ``MAXIT`` specifies the total loops that the iterative procedure
 * may take. If after ``MAXIT`` cycles, the routine fails to
 * converge, we return ``info=1``.
 * @endrst
 *
 * @par Further Details:
 * @rst
 * CTGSJA essentially uses a variant of Kogbetliantz algorithm to reduce
 * min(l,m-k)-by-l triangular (or trapezoidal) matrix A23 and l-by-l
 * matrix B13 to the form:
 *
 * .. code-block:: text
 *
 *     U1**H *A13*Q1 = C1*R1; V1**H *B13*Q1 = S1*R1,
 *
 * where U1, V1 and Q1 are unitary matrix.
 * C1 and S1 are diagonal matrices satisfying
 *
 * .. code-block:: text
 *
 *     C1**2 + S1**2 = I,
 *
 * and R1 is an l-by-l nonsingular upper triangular matrix.
 * @endrst
 */
void ctgsja(const char* jobu, const char* jobv, const char* jobq,
            const INT m, const INT p, const INT n, const INT k, const INT l,
            c64* restrict A, const INT lda,
            c64* restrict B, const INT ldb,
            const f32 tola, const f32 tolb,
            f32* restrict alpha, f32* restrict beta,
            c64* restrict U, const INT ldu,
            c64* restrict V, const INT ldv,
            c64* restrict Q, const INT ldq,
            c64* restrict work, INT* ncycle, INT* info)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 HUGENUM = FLT_MAX;
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 CONE = CMPLXF(1.0f, 0.0f);

    INT initu, wantu, initv, wantv, initq, wantq;
    INT upper;
    INT i, j, kcycle;
    f32 a1, a3, b1, b3;
    f32 csu, csv, csq;
    c64 a2, b2, snu, snv, snq;
    f32 error, gamma, rwk, ssmin;
    INT minval;

    initu = (jobu[0] == 'I' || jobu[0] == 'i');
    wantu = initu || (jobu[0] == 'U' || jobu[0] == 'u');

    initv = (jobv[0] == 'I' || jobv[0] == 'i');
    wantv = initv || (jobv[0] == 'V' || jobv[0] == 'v');

    initq = (jobq[0] == 'I' || jobq[0] == 'i');
    wantq = initq || (jobq[0] == 'Q' || jobq[0] == 'q');

    *info = 0;
    if (!initu && !wantu && !(jobu[0] == 'N' || jobu[0] == 'n')) {
        *info = -1;
    } else if (!initv && !wantv && !(jobv[0] == 'N' || jobv[0] == 'n')) {
        *info = -2;
    } else if (!initq && !wantq && !(jobq[0] == 'N' || jobq[0] == 'n')) {
        *info = -3;
    } else if (m < 0) {
        *info = -4;
    } else if (p < 0) {
        *info = -5;
    } else if (n < 0) {
        *info = -6;
    } else if (lda < (1 > m ? 1 : m)) {
        *info = -10;
    } else if (ldb < (1 > p ? 1 : p)) {
        *info = -12;
    } else if (ldu < 1 || (wantu && ldu < m)) {
        *info = -18;
    } else if (ldv < 1 || (wantv && ldv < p)) {
        *info = -20;
    } else if (ldq < 1 || (wantq && ldq < n)) {
        *info = -22;
    }
    if (*info != 0) {
        xerbla("CTGSJA", -(*info));
        return;
    }

    if (initu) {
        claset("F", m, m, CZERO, CONE, U, ldu);
    }
    if (initv) {
        claset("F", p, p, CZERO, CONE, V, ldv);
    }
    if (initq) {
        claset("F", n, n, CZERO, CONE, Q, ldq);
    }

    upper = 0;
    for (kcycle = 0; kcycle < MAXIT; kcycle++) {
        upper = !upper;

        for (i = 0; i < l - 1; i++) {
            for (j = i + 1; j < l; j++) {
                a1 = ZERO;
                a2 = CZERO;
                a3 = ZERO;
                if (k + i < m) {
                    a1 = crealf(A[(k + i) + (n - l + i) * lda]);
                }
                if (k + j < m) {
                    a3 = crealf(A[(k + j) + (n - l + j) * lda]);
                }

                b1 = crealf(B[i + (n - l + i) * ldb]);
                b3 = crealf(B[j + (n - l + j) * ldb]);

                if (upper) {
                    if (k + i < m) {
                        a2 = A[(k + i) + (n - l + j) * lda];
                    }
                    b2 = B[i + (n - l + j) * ldb];
                } else {
                    if (k + j < m) {
                        a2 = A[(k + j) + (n - l + i) * lda];
                    }
                    b2 = B[j + (n - l + i) * ldb];
                }

                clags2(upper, a1, a2, a3, b1, b2, b3,
                       &csu, &snu, &csv, &snv, &csq, &snq);

                if (k + j < m) {
                    crot(l, &A[(k + j) + (n - l) * lda], lda,
                         &A[(k + i) + (n - l) * lda], lda, csu, conjf(snu));
                }

                crot(l, &B[j + (n - l) * ldb], ldb,
                     &B[i + (n - l) * ldb], ldb, csv, conjf(snv));

                minval = k + l;
                if (m < minval) minval = m;
                crot(minval, &A[(n - l + j) * lda], 1,
                     &A[(n - l + i) * lda], 1, csq, snq);

                crot(l, &B[(n - l + j) * ldb], 1,
                     &B[(n - l + i) * ldb], 1, csq, snq);

                if (upper) {
                    if (k + i < m) {
                        A[(k + i) + (n - l + j) * lda] = CZERO;
                    }
                    B[i + (n - l + j) * ldb] = CZERO;
                } else {
                    if (k + j < m) {
                        A[(k + j) + (n - l + i) * lda] = CZERO;
                    }
                    B[j + (n - l + i) * ldb] = CZERO;
                }

                if (k + i < m) {
                    A[(k + i) + (n - l + i) * lda] = crealf(A[(k + i) + (n - l + i) * lda]);
                }
                if (k + j < m) {
                    A[(k + j) + (n - l + j) * lda] = crealf(A[(k + j) + (n - l + j) * lda]);
                }
                B[i + (n - l + i) * ldb] = crealf(B[i + (n - l + i) * ldb]);
                B[j + (n - l + j) * ldb] = crealf(B[j + (n - l + j) * ldb]);

                if (wantu && k + j < m) {
                    crot(m, &U[(k + j) * ldu], 1,
                         &U[(k + i) * ldu], 1, csu, snu);
                }

                if (wantv) {
                    crot(p, &V[j * ldv], 1,
                         &V[i * ldv], 1, csv, snv);
                }

                if (wantq) {
                    crot(n, &Q[(n - l + j) * ldq], 1,
                         &Q[(n - l + i) * ldq], 1, csq, snq);
                }
            }
        }

        if (!upper) {
            error = ZERO;
            minval = l;
            if (m - k < minval) minval = m - k;
            for (i = 0; i < minval; i++) {
                cblas_ccopy(l - i, &A[(k + i) + (n - l + i) * lda], lda, work, 1);
                cblas_ccopy(l - i, &B[i + (n - l + i) * ldb], ldb, &work[l], 1);
                clapll(l - i, work, 1, &work[l], 1, &ssmin);
                error = (error > ssmin) ? error : ssmin;
            }

            if (fabsf(error) <= (tola < tolb ? tola : tolb)) {
                goto converged;
            }
        }
    }

    *info = 1;
    goto finish;

converged:
    for (i = 0; i < k; i++) {
        alpha[i] = ONE;
        beta[i] = ZERO;
    }

    minval = l;
    if (m - k < minval) minval = m - k;
    for (i = 0; i < minval; i++) {
        a1 = crealf(A[(k + i) + (n - l + i) * lda]);
        b1 = crealf(B[i + (n - l + i) * ldb]);
        gamma = b1 / a1;

        if (gamma <= HUGENUM && gamma >= -HUGENUM) {
            if (gamma < ZERO) {
                cblas_csscal(l - i, -ONE, &B[i + (n - l + i) * ldb], ldb);
                if (wantv) {
                    cblas_csscal(p, -ONE, &V[i * ldv], 1);
                }
            }

            slartg(fabsf(gamma), ONE, &beta[k + i], &alpha[k + i], &rwk);

            if (alpha[k + i] >= beta[k + i]) {
                cblas_csscal(l - i, ONE / alpha[k + i],
                             &A[(k + i) + (n - l + i) * lda], lda);
            } else {
                cblas_csscal(l - i, ONE / beta[k + i],
                             &B[i + (n - l + i) * ldb], ldb);
                cblas_ccopy(l - i, &B[i + (n - l + i) * ldb], ldb,
                            &A[(k + i) + (n - l + i) * lda], lda);
            }
        } else {
            alpha[k + i] = ZERO;
            beta[k + i] = ONE;
            cblas_ccopy(l - i, &B[i + (n - l + i) * ldb], ldb,
                        &A[(k + i) + (n - l + i) * lda], lda);
        }
    }

    for (i = m; i < k + l; i++) {
        alpha[i] = ZERO;
        beta[i] = ONE;
    }

    if (k + l < n) {
        for (i = k + l; i < n; i++) {
            alpha[i] = ZERO;
            beta[i] = ZERO;
        }
    }

finish:
    *ncycle = kcycle + 1;
}
