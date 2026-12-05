/**
 * @file cggglm.c
 * @brief CGGGLM solves a general Gauss-Markov linear model (GLM) problem.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CGGGLM solves a general Gauss-Markov linear model (GLM) problem:
 * @rst
 * .. code-block:: text
 *
 *     minimize || y ||_2   subject to   d = A*x + B*y
 *         x
 * @endrst
 * where A is an `n`-by-`m` matrix, B is an `n`-by-`p` matrix, and d is a
 * given `n`-vector. It is assumed that `m <= n <= m+p`, and
 * @rst
 * .. code-block:: text
 *
 *     rank(A) = M    and    rank( A B ) = N.
 * @endrst
 * Under these assumptions, the constrained equation is always
 * consistent, and there is a unique solution x and a minimal 2-norm
 * solution y, which is obtained using a generalized QR factorization
 * of the matrices (A, B) given by
 * @rst
 * .. code-block:: text
 *
 *     A = Q*(R),   B = Q*T*Z.
 *           (0)
 * @endrst
 * In particular, if matrix B is square nonsingular, then the problem
 * GLM is equivalent to the following weighted linear least squares
 * problem
 * @rst
 * .. code-block:: text
 *
 *     minimize || inv(B)*(d-A*x) ||_2
 *         x
 * @endrst
 * where `inv(B)` denotes the inverse of B.
 *
 * Callers of this subroutine should note that the singularity/rank-deficiency checks
 * implemented in this subroutine are rudimentary. The CTRTRS subroutine called by this
 * subroutine only signals a failure due to singularity if the problem is exactly singular.
 *
 * It is conceivable for one (or more) of the factors involved in the generalized QR
 * factorization of the pair (A, B) to be subnormally close to singularity without this
 * subroutine signalling an error. The solutions computed for such almost-rank-deficient
 * problems may be less accurate due to a loss of numerical precision.
 *
 * @param[in]     n      The number of rows of the matrices `A` and `B`. `n>=0`.
 * @param[in]     m      The number of columns of the matrix `A`. `0<=m<=n`.
 * @param[in]     p      The number of columns of the matrix `B`. `p>=n-m`.
 * @param[in,out] A      Array of dimension (`lda`, `m`).
 *                       On entry, the `n`-by-`m` matrix `A`.
 *                       On exit, the upper triangular part of the array `A` contains
 *                       the `m`-by-`m` upper triangular matrix R.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in,out] B      Array of dimension (`ldb`, `p`).
 *                       On entry, the `n`-by-`p` matrix `B`.
 *                       On exit, if `n<=p`, the upper triangle of the subarray
 *                       `B[0:n-1, p-n:p-1]` contains the `n`-by-`n` upper triangular matrix T;
 *                       if `n>p`, the elements on and above the (n-p)-th subdiagonal
 *                       contain the `n`-by-`p` upper trapezoidal matrix T.
 * @param[in]     ldb    The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[in,out] D      Array of dimension (`n`).
 *                       On entry, `D` is the left hand side of the GLM equation.
 *                       On exit, `D` is destroyed.
 * @param[out]    X      Array of dimension (`m`).
 * @param[out]    Y      Array of dimension (`p`).
 *                       On exit, `X` and `Y` are the solutions of the GLM problem.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`. `lwork>=max(1,n+m+p)`.
 *                       For optimum performance, `lwork>=m+min(n,p)+max(n,p)*nb`,
 *                       where nb is an upper bound for the optimal blocksizes for
 *                       CGEQRF, CGERQF, CUNMQR and CUNMRQ.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info=1`: the upper triangular factor R associated with A in the
 *                         generalized QR factorization of the pair (A, B) is exactly
 *                         singular, so that `rank(A) < m`; the least squares
 *                         solution could not be computed.
 *                       - `info=2`: the bottom (`n-m`)-by-(`n-m`) part of the upper
 *                         trapezoidal factor T associated with B in the generalized QR
 *                         factorization of the pair (A, B) is exactly singular, so that
 *                         `rank( A B ) < n`; the least squares solution could not
 *                         be computed.
 */
void cggglm(
    const INT n,
    const INT m,
    const INT p,
    c64* restrict A,
    const INT lda,
    c64* restrict B,
    const INT ldb,
    c64* restrict D,
    c64* restrict X,
    c64* restrict Y,
    c64* restrict work,
    const INT lwork,
    INT* info)
{
    const c64 zero = CMPLXF(0.0f, 0.0f);
    const c64 one = CMPLXF(1.0f, 0.0f);
    const c64 neg_one = CMPLXF(-1.0f, 0.0f);

    INT i, lopt, lwkmin, lwkopt, nb, nb1, nb2, nb3, nb4, np;
    INT ia, ib, ibig, id, isml, ka, kb, kd;
    f32 anrm, bignum, bnrm, dnrm, smlnum;
    f32 rwork[1];
    INT lquery;
    INT max_val;

    *info = 0;
    np = (n < p) ? n : p;
    lquery = (lwork == -1);

    if (n < 0) {
        *info = -1;
    } else if (m < 0 || m > n) {
        *info = -2;
    } else if (p < 0 || p < n - m) {
        *info = -3;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -5;
    } else if (ldb < (1 > n ? 1 : n)) {
        *info = -7;
    }

    if (*info == 0) {
        if (n == 0) {
            lwkmin = 1;
            lwkopt = 1;
        } else {
            nb1 = lapack_get_nb("GEQRF");
            nb2 = lapack_get_nb("GERQF");
            nb3 = lapack_get_nb("UNMQR");
            nb4 = lapack_get_nb("UNMRQ");
            nb = nb1;
            if (nb2 > nb) nb = nb2;
            if (nb3 > nb) nb = nb3;
            if (nb4 > nb) nb = nb4;
            lwkmin = m + n + p;
            max_val = (n > p) ? n : p;
            lwkopt = m + np + max_val * nb;
        }
        work[0] = (c64)sroundup_lwork(lwkopt);

        if (lwork < lwkmin && !lquery) {
            *info = -12;
        }
    }

    if (*info != 0) {
        xerbla("CGGGLM", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0) {
        for (i = 0; i < m; i++) {
            X[i] = zero;
        }
        for (i = 0; i < p; i++) {
            Y[i] = zero;
        }
        return;
    }

    /* Get machine parameters */
    smlnum = slamch("S") / slamch("P");
    bignum = 1.0f / smlnum;
    isml = ilogbf(smlnum) + 1;
    ibig = ilogbf(bignum);

    /* Scale A, B and d independently by powers of two 2**KA, 2**KB and
     * 2**KD so that their largest entries lie in [SMLNUM,BIGNUM), the
     * values whose exponent lies in [ISML,IBIG].  x is then scaled by
     * 2**(KD-KA) and y by 2**(KD-KB).  Scaling by a power of two is
     * exact.  A norm that is zero, infinite or NaN takes no part.
     * CLASCL is called with both endpoints at or above one so that
     * forming the factor raises no underflow. */
    anrm = clange("M", n, m, A, lda, rwork);
    ka = 0;
    if (anrm > 0.0f && anrm <= FLT_MAX) {
        ia = ilogbf(anrm) + 1;
        if (ia < isml) {
            ka = isml - ia;
        } else if (ia > ibig) {
            ka = ibig - ia;
        }
    }
    if (ka != 0) {
        clascl("G", 0, 0, ldexpf(1.0f, (int)(-ka > 0 ? -ka : 0)),
               ldexpf(1.0f, (int)(ka > 0 ? ka : 0)), n, m, A, lda, info);
    }

    bnrm = clange("M", n, p, B, ldb, rwork);
    kb = 0;
    if (bnrm > 0.0f && bnrm <= FLT_MAX) {
        ib = ilogbf(bnrm) + 1;
        if (ib < isml) {
            kb = isml - ib;
        } else if (ib > ibig) {
            kb = ibig - ib;
        }
    }
    if (kb != 0) {
        clascl("G", 0, 0, ldexpf(1.0f, (int)(-kb > 0 ? -kb : 0)),
               ldexpf(1.0f, (int)(kb > 0 ? kb : 0)), n, p, B, ldb, info);
    }

    dnrm = clange("M", n, 1, D, n, rwork);
    kd = 0;
    if (dnrm > 0.0f && dnrm <= FLT_MAX) {
        id = ilogbf(dnrm) + 1;
        if (id < isml) {
            kd = isml - id;
        } else if (id > ibig) {
            kd = ibig - id;
        }
    }
    if (kd != 0) {
        cblas_csscal(n, ldexpf(1.0f, (int)kd), D, 1);
    }

    cggqrf(n, m, p, A, lda, work, B, ldb, &work[m],
           &work[m + np], lwork - m - np, info);
    lopt = (INT)crealf(work[m + np]);

    cunmqr("L", "C", n, 1, m, A, lda, work, D,
           (1 > n ? 1 : n), &work[m + np], lwork - m - np, info);
    lopt = (lopt > (INT)crealf(work[m + np])) ? lopt : (INT)crealf(work[m + np]);

    if (n > m) {
        ctrtrs("U", "N", "N", n - m, 1,
               &B[m + (m + p - n) * ldb], ldb, &D[m], n - m, info);

        if (*info > 0) {
            *info = 1;
            return;
        }

        cblas_ccopy(n - m, &D[m], 1, &Y[m + p - n], 1);
    }

    for (i = 0; i < m + p - n; i++) {
        Y[i] = zero;
    }

    cblas_cgemv(CblasColMajor, CblasNoTrans, m, n - m, &neg_one,
                &B[0 + (m + p - n) * ldb], ldb, &Y[m + p - n], 1, &one, D, 1);

    if (m > 0) {
        ctrtrs("U", "N", "N", m, 1, A, lda, D, m, info);

        if (*info > 0) {
            *info = 2;
            return;
        }

        cblas_ccopy(m, D, 1, X, 1);
    }

    INT b_row_start = (1 > n - p + 1) ? 1 : (n - p + 1);
    b_row_start -= 1;

    cunmrq("L", "C", p, 1, np,
           &B[b_row_start + 0 * ldb], ldb, &work[m], Y,
           (1 > p ? 1 : p), &work[m + np], lwork - m - np, info);
    /* Undo scaling: x carries 2**(KD-KA) and y carries 2**(KD-KB) */
    if (ka != kd) {
        cblas_csscal(m, ldexpf(1.0f, (int)(ka - kd)), X, 1);
    }
    if (kb != kd) {
        cblas_csscal(p, ldexpf(1.0f, (int)(kb - kd)), Y, 1);
    }

    work[0] = (c64)(m + np + ((lopt > (INT)crealf(work[m + np])) ? lopt : (INT)crealf(work[m + np])));
}
