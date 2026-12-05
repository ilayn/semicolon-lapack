/**
 * @file cgglse.c
 * @brief CGGLSE solves the linear equality-constrained least squares (LSE) problem.
 */

#include <math.h>
#include <complex.h>
#include "semicolon_cblas.h"
#include "../include/lapack_tuning.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CGGLSE solves the linear equality-constrained least squares (LSE)
 * problem:
 * @rst
 * .. code-block:: text
 *
 *     minimize || c - A*x ||_2   subject to   B*x = d
 * @endrst
 * where A is an `m`-by-`n` matrix, B is a `p`-by-`n` matrix, c is a given
 * `m`-vector, and d is a given `p`-vector. It is assumed that
 * `p <= n <= m+p`, and
 * @rst
 * .. code-block:: text
 *
 *     rank(B) = P and  rank( (A) ) = N.
 *                          ( (B) )
 * @endrst
 * These conditions ensure that the LSE problem has a unique solution,
 * which is obtained using a generalized RQ factorization of the
 * matrices (B, A) given by
 * @rst
 * .. code-block:: text
 *
 *     B = (0 R)*Q,   A = Z*T*Q.
 * @endrst
 * Callers of this subroutine should note that the singularity/rank-deficiency checks
 * implemented in this subroutine are rudimentary. The CTRTRS subroutine called by this
 * subroutine only signals a failure due to singularity if the problem is exactly singular.
 *
 * It is conceivable for one (or more) of the factors involved in the generalized RQ
 * factorization of the pair (B, A) to be subnormally close to singularity without this
 * subroutine signalling an error. The solutions computed for such almost-rank-deficient
 * problems may be less accurate due to a loss of numerical precision.
 *
 * @param[in]     m      The number of rows of the matrix `A`. `m>=0`.
 * @param[in]     n      The number of columns of the matrices `A` and `B`. `n>=0`.
 * @param[in]     p      The number of rows of the matrix `B`. `0<=p<=n<=m+p`.
 * @param[in,out] A      Array of dimension (`lda`, `n`).
 *                       On entry, the `m`-by-`n` matrix `A`.
 *                       On exit, the elements on and above the diagonal of the array
 *                       contain the `min(m,n)`-by-`n` upper trapezoidal matrix T.
 * @param[in]     lda    The leading dimension of the array `A`. `lda>=max(1,m)`.
 * @param[in,out] B      Array of dimension (`ldb`, `n`).
 *                       On entry, the `p`-by-`n` matrix `B`.
 *                       On exit, the upper triangle of the subarray `B[0:p-1, n-p:n-1]`
 *                       contains the `p`-by-`p` upper triangular matrix R.
 * @param[in]     ldb    The leading dimension of the array `B`. `ldb>=max(1,p)`.
 * @param[in,out] C      Array of dimension (`m`).
 *                       On entry, `C` contains the right hand side vector for the
 *                       least squares part of the LSE problem.
 *                       On exit, the residual sum of squares for the solution
 *                       is given by the sum of squares of elements `n-p` to `m-1` of
 *                       vector `C`.
 * @param[in,out] D      Array of dimension (`p`).
 *                       On entry, `D` contains the right hand side vector for the
 *                       constrained equation.
 *                       On exit, `D` is destroyed.
 * @param[out]    X      Array of dimension (`n`).
 *                       On exit, `X` is the solution of the LSE problem.
 * @param[out]    work   Array of dimension (`max(1,lwork)`).
 *                       On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork  The dimension of the array `work`. `lwork>=max(1,m+n+p)`.
 *                       For optimum performance `lwork>=p+min(m,n)+max(m,n)*nb`,
 *                       where nb is an upper bound for the optimal blocksizes for
 *                       CGEQRF, CGERQF, CUNMQR and CUNMRQ.
 *                       If `lwork=-1`, then a workspace query is assumed; the routine
 *                       only calculates the optimal size of the `work` array, returns
 *                       this value as the first entry of the `work` array, and no error
 *                       message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                       - `info=0`: successful exit.
 *                       - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                       - `info=1`: the upper triangular factor R associated with B in the
 *                         generalized RQ factorization of the pair (B, A) is exactly
 *                         singular, so that `rank(B) < p`; the least squares
 *                         solution could not be computed.
 *                       - `info=2`: the (`n-p`)-by-(`n-p`) part of the upper trapezoidal
 *                         factor T associated with A in the generalized RQ factorization
 *                         of the pair (B, A) is exactly singular, so that
 *                         @rst
 *                         .. code-block:: text
 *
 *                             rank( (A) ) < N;
 *                                 ( (B) )
 *                         @endrst
 *                         the least squares solution could not be computed.
 */
void cgglse(
    const INT m,
    const INT n,
    const INT p,
    c64* restrict A,
    const INT lda,
    c64* restrict B,
    const INT ldb,
    c64* restrict C,
    c64* restrict D,
    c64* restrict X,
    c64* restrict work,
    const INT lwork,
    INT* info)
{
    const c64 cone = CMPLXF(1.0f, 0.0f);
    const c64 neg_cone = CMPLXF(-1.0f, 0.0f);

    INT lopt, lwkmin, lwkopt, mn, nb, nb1, nb2, nb3, nb4, nr;
    INT ia, ib, ibig, ic, id, isml, iu, ka, kb, kt;
    f32 anrm, bignum, bnrm, cnrm, dnrm, smlnum;
    f32 rwork[1];
    INT lquery;
    INT max_val;

    *info = 0;
    mn = (m < n) ? m : n;
    lquery = (lwork == -1);

    if (m < 0) {
        *info = -1;
    } else if (n < 0) {
        *info = -2;
    } else if (p < 0 || p > n || p < n - m) {
        *info = -3;
    } else if (lda < (1 > m ? 1 : m)) {
        *info = -5;
    } else if (ldb < (1 > p ? 1 : p)) {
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
            max_val = (m > n) ? m : n;
            lwkopt = p + mn + max_val * nb;
        }
        work[0] = (c64)sroundup_lwork(lwkopt);

        if (lwork < lwkmin && !lquery) {
            *info = -12;
        }
    }

    if (*info != 0) {
        xerbla("CGGLSE", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n == 0) {
        return;
    }

    /* Get machine parameters */
    smlnum = slamch("S") / slamch("P");
    bignum = 1.0f / smlnum;
    isml = ilogbf(smlnum) + 1;
    ibig = ilogbf(bignum);

    /* Scale A, B, c and d by powers of two so that their largest
     * entries lie in [SMLNUM,BIGNUM), the values whose exponent lies
     * in [ISML,IBIG].  A and B are scaled independently, by 2**KA and
     * 2**KB.  c is scaled by 2**(KA+KT) and d by 2**(KB+KT), which
     * keeps the constraint and the residual consistent and scales x by
     * 2**KT; KT brings the larger of the two right-hand sides into
     * range.  Scaling by a power of two is exact.  A norm that is zero,
     * infinite or NaN takes no part.  CLASCL is called with both
     * endpoints at or above one so that forming the factor raises no
     * underflow. */
    anrm = clange("M", m, n, A, lda, rwork);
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
               ldexpf(1.0f, (int)(ka > 0 ? ka : 0)), m, n, A, lda, info);
    }

    bnrm = clange("M", p, n, B, ldb, rwork);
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
               ldexpf(1.0f, (int)(kb > 0 ? kb : 0)), p, n, B, ldb, info);
    }

    cnrm = clange("M", m, 1, C, (1 > m ? 1 : m), rwork);
    dnrm = clange("M", p, 1, D, (1 > p ? 1 : p), rwork);
    ic = -INT32_MAX;
    if (cnrm > 0.0f && cnrm <= FLT_MAX) {
        ic = ilogbf(cnrm) + 1 + ka;
    }
    id = -INT32_MAX;
    if (dnrm > 0.0f && dnrm <= FLT_MAX) {
        id = ilogbf(dnrm) + 1 + kb;
    }
    iu = (ic > id) ? ic : id;
    kt = 0;
    if (iu > ibig) {
        kt = ibig - iu;
    } else if (iu < isml && iu != -INT32_MAX) {
        kt = isml - iu;
    }
    if (ka + kt != 0) {
        cblas_csscal(m, ldexpf(1.0f, (int)(ka + kt)), C, 1);
    }
    if (kb + kt != 0) {
        cblas_csscal(p, ldexpf(1.0f, (int)(kb + kt)), D, 1);
    }

    cggrqf(p, m, n, B, ldb, work, A, lda, &work[p],
           &work[p + mn], lwork - p - mn, info);
    lopt = (INT)crealf(work[p + mn]);

    cunmqr("L", "C", m, 1, mn, A, lda, &work[p],
           C, (1 > m ? 1 : m), &work[p + mn], lwork - p - mn, info);
    lopt = (lopt > (INT)crealf(work[p + mn])) ? lopt : (INT)crealf(work[p + mn]);

    if (p > 0) {
        ctrtrs("U", "N", "N", p, 1, &B[0 + (n - p) * ldb], ldb, D, p, info);

        if (*info > 0) {
            *info = 1;
            return;
        }

        cblas_ccopy(p, D, 1, &X[n - p], 1);

        cblas_cgemv(CblasColMajor, CblasNoTrans, n - p, p, &neg_cone,
                    &A[0 + (n - p) * lda], lda, D, 1, &cone, C, 1);
    }

    if (n > p) {
        ctrtrs("U", "N", "N", n - p, 1, A, lda, C, n - p, info);

        if (*info > 0) {
            *info = 2;
            return;
        }

        cblas_ccopy(n - p, C, 1, X, 1);
    }

    if (m < n) {
        nr = m + p - n;
        if (nr > 0) {
            cblas_cgemv(CblasColMajor, CblasNoTrans, nr, n - m, &neg_cone,
                        &A[(n - p) + m * lda], lda, &D[nr], 1, &cone, &C[n - p], 1);
        }
    } else {
        nr = p;
    }
    if (nr > 0) {
        cblas_ctrmv(CblasColMajor, CblasUpper, CblasNoTrans, CblasNonUnit,
                    nr, &A[(n - p) + (n - p) * lda], lda, D, 1);
        cblas_caxpy(nr, &neg_cone, D, 1, &C[n - p], 1);
    }

    cunmrq("L", "C", n, 1, p, B, ldb, work, X, n,
           &work[p + mn], lwork - p - mn, info);
    /* Undo scaling: x carries 2**KT and the residual in c(N-P+1:M)
     * carries 2**(KA+KT) */
    if (kt != 0) {
        cblas_csscal(n, ldexpf(1.0f, (int)(-kt)), X, 1);
    }
    if (ka + kt != 0 && m + p > n) {
        cblas_csscal(m + p - n, ldexpf(1.0f, (int)(-ka - kt)), &C[n - p], 1);
    }

    work[0] = (c64)(p + mn + ((lopt > (INT)crealf(work[p + mn])) ? lopt : (INT)crealf(work[p + mn])));
}
