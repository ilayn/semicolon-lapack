/**
 * @file ctgsna.c
 * @brief CTGSNA estimates reciprocal condition numbers for eigenvalues/eigenvectors.
 */

#include <complex.h>
#include <math.h>
#include "semicolon_cblas.h"
#include "semicolon_lapack_complex_single.h"

/**
 * CTGSNA estimates reciprocal condition numbers for specified
 * eigenvalues and/or eigenvectors of a matrix pair (A, B).
 *
 * (A, B) must be in generalized Schur canonical form, that is, A and
 * B are both upper triangular.
 *
 * @param[in]     job     Specifies whether condition numbers are required for
 *                        eigenvalues (`S`) or eigenvectors (`dif`):
 *                        - `'E'`: for eigenvalues only (`S`);
 *                        - `'V'`: for eigenvectors only (`dif`);
 *                        - `'B'`: for both eigenvalues and eigenvectors (`S` and `dif`).
 * @param[in]     howmny
 *                        - `'A'`: compute condition numbers for all eigenpairs;
 *                        - `'S'`: compute condition numbers for selected eigenpairs
 *                          specified by the array `select`.
 * @param[in]     select  Array of dimension (`n`).
 *                        If `howmny='S'`, `select` specifies the eigenpairs for which
 *                        condition numbers are required. To select condition numbers
 *                        for the corresponding j-th eigenvalue and/or eigenvector,
 *                        `select[j-1]` must be set to true.
 *                        If `howmny='A'`, `select` is not referenced.
 * @param[in]     n       The order of the square matrix pair (A, B). `n>=0`.
 * @param[in]     A       Array of dimension (`lda`, `n`).
 *                        The upper triangular matrix A in the pair (A,B).
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in]     B       Array of dimension (`ldb`, `n`).
 *                        The upper triangular matrix B in the pair (A, B).
 * @param[in]     ldb     The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[in]     VL      Array of dimension (`ldvl`, `m`).
 *                        If `job='E'` or `'B'`, `VL` must contain left eigenvectors of
 *                        (A, B), corresponding to the eigenpairs specified by `howmny`
 *                        and `select`. The eigenvectors must be stored in consecutive
 *                        columns of `VL`, as returned by CTGEVC.
 *                        If `job='V'`, `VL` is not referenced.
 * @param[in]     ldvl    The leading dimension of the array `VL`. `ldvl>=1`; and
 *                        If `job='E'` or `'B'`, `ldvl>=n`.
 * @param[in]     VR      Array of dimension (`ldvr`, `m`).
 *                        If `job='E'` or `'B'`, `VR` must contain right eigenvectors of
 *                        (A, B), corresponding to the eigenpairs specified by `howmny`
 *                        and `select`. The eigenvectors must be stored in consecutive
 *                        columns of `VR`, as returned by CTGEVC.
 *                        If `job='V'`, `VR` is not referenced.
 * @param[in]     ldvr    The leading dimension of the array `VR`. `ldvr>=1`;
 *                        If `job='E'` or `'B'`, `ldvr>=n`.
 * @param[out]    S       Array of dimension (`mm`).
 *                        If `job='E'` or `'B'`, the reciprocal condition numbers of the
 *                        selected eigenvalues, stored in consecutive elements of the
 *                        array.
 *                        If `job='V'`, `S` is not referenced.
 * @param[out]    dif     Array of dimension (`mm`).
 *                        If `job='V'` or `'B'`, the estimated reciprocal condition
 *                        numbers of the selected eigenvectors, stored in consecutive
 *                        elements of the array.
 *                        If the eigenvalues cannot be reordered to compute `dif[j]`,
 *                        `dif[j]` is set to 0; this can only occur when the true value
 *                        would be very small anyway.
 *                        For each eigenvalue/vector specified by `select`, `dif` stores
 *                        a Frobenius norm-based estimate of Difl.
 *                        If `job='E'`, `dif` is not referenced.
 * @param[in]     mm      The number of elements in the arrays `S` and `dif`. `mm>=m`.
 * @param[out]    m       The number of elements of the arrays `S` and `dif` used to store
 *                        the specified condition numbers; for each selected eigenvalue
 *                        one element is used. If `howmny='A'`, `m` is set to `n`.
 * @param[out]    work    Array of dimension (`max(1,lwork)`).
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The dimension of the array `work`. `lwork>=max(1,n)`.
 *                        If `job='V'` or `'B'`, `lwork>=max(1,2*n*n)`.
 * @param[out]    iwork   Array of dimension (`n+2`).
 *                        If `job='E'`, `iwork` is not referenced.
 * @param[out]    info
 *                        - `info=0`: Successful exit
 *                        - `info<0`: If `info=-i`, the i-th argument had an illegal value
 *
 * @par Further Details:
 * @rst
 * The reciprocal of the condition number of the i-th generalized
 * eigenvalue w = (a, b) is defined as
 *
 * .. code-block:: text
 *
 *     S[i-1] = (|v**HAu|**2 + |v**HBu|**2)**(1/2) / (norm(u)*norm(v))
 *
 * where u and v are the right and left eigenvectors of (A, B)
 * corresponding to w; ``|z|`` denotes the absolute value of the complex
 * number, and norm(u) denotes the 2-norm of the vector u. The pair
 * (a, b) corresponds to an eigenvalue w = a/b (= v**HAu/v**HBu) of the
 * matrix pair (A, B). If both a and b equal zero, then (A,B) is
 * singular and ``S[i-1] = -1`` is returned.
 *
 * An approximate error bound on the chordal distance between the i-th
 * computed generalized eigenvalue w and the corresponding exact
 * eigenvalue lambda is
 *
 * .. code-block:: text
 *
 *     chord(w, lambda) <=   EPS * norm(A, B) / S[i-1],
 *
 * where EPS is the machine precision.
 *
 * The reciprocal of the condition number of the right eigenvector u
 * and left eigenvector v corresponding to the generalized eigenvalue w
 * is defined as follows. Suppose
 *
 * .. code-block:: text
 *
 *     (A, B) = ( a   *  ) ( b  *  )  1
 *              ( 0  A22 ),( 0 B22 )  n-1
 *                1  n-1     1 n-1
 *
 * Then the reciprocal condition number ``dif[i-1]`` is
 *
 * .. code-block:: text
 *
 *     Difl[(a, b), (A22, B22)]  = sigma-min( Zl )
 *
 * where sigma-min(Zl) denotes the smallest singular value of
 *
 * .. code-block:: text
 *
 *     Zl = [ kron(a, In-1) -kron(1, A22) ]
 *          [ kron(b, In-1) -kron(1, B22) ].
 *
 * Here In-1 is the identity matrix of size n-1 and X**H is the conjugate
 * transpose of X. kron(X, Y) is the Kronecker product between the
 * matrices X and Y.
 *
 * We approximate the smallest singular value of Zl with an upper
 * bound. This is done by CLATDF.
 *
 * An approximate error bound for a computed eigenvector in column i of
 * ``VL`` or ``VR`` is given by
 *
 * .. code-block:: text
 *
 *     EPS * norm(A, B) / dif[i].
 *
 * See ref. [2-3] for more details and further references.
 * @endrst
 *
 * @par References:
 * @rst
 * [1] B. Kagstrom; A Direct Method for Reordering Eigenvalues in the
 * Generalized Real Schur Form of a Regular Matrix Pair (A, B), in
 * M.S. Moonen et al (eds), Linear Algebra for Large Scale and
 * Real-Time Applications, Kluwer Academic Publ. 1993, pp 195-218.
 * https://doi.org/10.1007/978-94-015-8196-7_11
 *
 * [2] B. Kagstrom and P. Poromaa; Computing Eigenspaces with Specified
 * Eigenvalues of a Regular Matrix Pair (A, B) and Condition
 * Estimation: Theory, Algorithms and Software, Report
 * UMINF - 94.04, Department of Computing Science, Umea University,
 * S-901 87 Umea, Sweden, 1994. Also as LAPACK Working Note 87.
 * To appear in Numerical Algorithms, 1996.
 * https://doi.org/10.1007/BF02142813
 *
 * [3] B. Kagstrom and P. Poromaa, LAPACK-Style Algorithms and Software
 * for Solving the Generalized Sylvester Equation and Estimating the
 * Separation between Regular Matrix Pairs, Report UMINF - 93.23,
 * Department of Computing Science, Umea University, S-901 87 Umea,
 * Sweden, December 1993, Revised April 1994, Also as LAPACK Working
 * Note 75.
 * To appear in ACM Trans. on Math. Software, Vol 22, No 1, 1996.
 * https://doi.org/10.1145/225545.225552
 * @endrst
 */
void ctgsna(
    const char* job,
    const char* howmny,
    const INT* restrict select,
    const INT n,
    const c64* restrict A,
    const INT lda,
    const c64* restrict B,
    const INT ldb,
    const c64* restrict VL,
    const INT ldvl,
    const c64* restrict VR,
    const INT ldvr,
    f32* restrict S,
    f32* restrict dif,
    const INT mm,
    INT* m,
    c64* restrict work,
    const INT lwork,
    INT* restrict iwork,
    INT* info)
{
    const INT IDIFJB = 3;
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    const c64 CZERO = CMPLXF(0.0f, 0.0f);

    INT lquery, somcon, wantbh, wantdf, wants;
    INT i, ierr, ilst, k, ks, lwmin, n1, n2;
    f32 cond, lnrm, rnrm, scale;
    c64 yhax, yhbx;
    c64 dummy[1], dummy1[1];

    wantbh = (job[0] == 'B' || job[0] == 'b');
    wants = (job[0] == 'E' || job[0] == 'e') || wantbh;
    wantdf = (job[0] == 'V' || job[0] == 'v') || wantbh;

    somcon = (howmny[0] == 'S' || howmny[0] == 's');

    *info = 0;
    lquery = (lwork == -1);

    if (!wants && !wantdf) {
        *info = -1;
    } else if (!(howmny[0] == 'A' || howmny[0] == 'a') && !somcon) {
        *info = -2;
    } else if (n < 0) {
        *info = -4;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -6;
    } else if (ldb < (1 > n ? 1 : n)) {
        *info = -8;
    } else if (wants && ldvl < n) {
        *info = -10;
    } else if (wants && ldvr < n) {
        *info = -12;
    } else {

        /* Set M to the number of eigenpairs for which condition numbers
           are required, and test MM. */
        if (somcon) {
            *m = 0;
            for (k = 0; k < n; k++) {
                if (select[k])
                    *m = *m + 1;
            }
        } else {
            *m = n;
        }

        if (n == 0) {
            lwmin = 1;
        } else if ((job[0] == 'V' || job[0] == 'v') ||
                   (job[0] == 'B' || job[0] == 'b')) {
            lwmin = 2 * n * n;
        } else {
            lwmin = n;
        }
        work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);

        if (mm < *m) {
            *info = -15;
        } else if (lwork < lwmin && !lquery) {
            *info = -18;
        }
    }

    if (*info != 0) {
        xerbla("CTGSNA", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    /* Quick return if possible */
    if (n == 0) {
        return;
    }

    ks = -1;

    for (k = 0; k < n; k++) {

        /* Determine whether condition numbers are required for the k-th
           eigenpair. */
        if (somcon) {
            if (!select[k])
                continue;
        }

        ks = ks + 1;

        if (wants) {

            /* Compute the reciprocal condition number of the k-th
               eigenvalue. */
            rnrm = cblas_scnrm2(n, &VR[0 + ks * ldvr], 1);
            lnrm = cblas_scnrm2(n, &VL[0 + ks * ldvl], 1);
            cblas_cgemv(CblasColMajor, CblasNoTrans, n, n, &CONE, A, lda,
                        &VR[0 + ks * ldvr], 1, &CZERO, work, 1);
            cblas_cdotc_sub(n, work, 1, &VL[0 + ks * ldvl], 1, &yhax);
            cblas_cgemv(CblasColMajor, CblasNoTrans, n, n, &CONE, B, ldb,
                        &VR[0 + ks * ldvr], 1, &CZERO, work, 1);
            cblas_cdotc_sub(n, work, 1, &VL[0 + ks * ldvl], 1, &yhbx);
            cond = slapy2(cabsf(yhax), cabsf(yhbx));
            if (cond == ZERO) {
                S[ks] = -ONE;
            } else {
                S[ks] = cond / (rnrm * lnrm);
            }
        }

        if (wantdf) {
            if (n == 1) {
                dif[ks] = slapy2(cabsf(A[0 + 0 * lda]), cabsf(B[0 + 0 * ldb]));
                continue;
            }

            /* Estimate the reciprocal condition number of the k-th
               eigenvectors. */

            /* Copy the matrix (A, B) to the array WORK and move the
               (k,k)th pair to the (1,1) position. */
            clacpy("F", n, n, A, lda, work, n);
            clacpy("F", n, n, B, ldb, &work[n * n], n);
            ilst = 0;

            ctgexc(0, 0, n, work, n, &work[n * n], n,
                   dummy, 1, dummy1, 1, k, &ilst, &ierr);

            if (ierr > 0) {

                /* Ill-conditioned problem - swap rejected. */
                dif[ks] = ZERO;
            } else {

                /* Reordering successful, solve generalized Sylvester
                   equation for R and L. */
                n1 = 1;
                n2 = n - n1;
                i = n * n;
                ctgsyl("N", IDIFJB, n2, n1,
                       &work[n * n1 + n1], n, work, n, &work[n1], n,
                       &work[n * n1 + n1 + i], n, &work[i], n,
                       &work[n1 + i], n, &scale, &dif[ks],
                       dummy, 1, iwork, &ierr);
            }
        }
    }
    work[0] = CMPLXF(sroundup_lwork(lwmin), 0.0f);
}
