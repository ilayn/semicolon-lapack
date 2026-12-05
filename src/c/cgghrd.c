/**
 * @file cgghrd.c
 * @brief CGGHRD reduces a pair of complex matrices (A,B) to generalized upper Hessenberg form.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>

/**
 * CGGHRD reduces a pair of complex matrices (A,B) to generalized upper
 * Hessenberg form using unitary transformations, where A is a
 * general matrix and B is upper triangular. The form of the
 * generalized eigenvalue problem is
 * @rst
 * .. code-block:: text
 *
 *     A*x = lambda*B*x,
 * @endrst
 * and B is typically made upper triangular by computing its QR
 * factorization and moving the unitary matrix Q to the left side
 * of the equation.
 *
 * This subroutine simultaneously reduces A to a Hessenberg matrix H:
 * @rst
 * .. code-block:: text
 *
 *     Q**H*A*Z = H
 * @endrst
 * and transforms B to another upper triangular matrix T:
 * @rst
 * .. code-block:: text
 *
 *     Q**H*B*Z = T
 * @endrst
 * in order to reduce the problem to its standard form
 * @rst
 * .. code-block:: text
 *
 *     H*y = lambda*T*y
 * @endrst
 * where `y = Z**H*x`.
 *
 * The unitary matrices Q and Z are determined as products of Givens
 * rotations. They may either be formed explicitly, or they may be
 * postmultiplied into input matrices Q1 and Z1, so that
 * @rst
 * .. code-block:: text
 *
 *     Q1 * A * Z1**H = (Q1*Q) * H * (Z1*Z)**H
 *     Q1 * B * Z1**H = (Q1*Q) * T * (Z1*Z)**H
 * @endrst
 * If Q1 is the unitary matrix from the QR factorization of B in the
 * original equation `A*x = lambda*B*x`, then CGGHRD reduces the original
 * problem to generalized Hessenberg form.
 *
 * @param[in]     compq
 *                        - `'N'`: do not compute Q;
 *                        - `'I'`: Q is initialized to the unit matrix, and the
 *                          unitary matrix Q is returned;
 *                        - `'V'`: Q must contain a unitary matrix Q1 on entry,
 *                          and the product Q1*Q is returned.
 * @param[in]     compz
 *                        - `'N'`: do not compute Z;
 *                        - `'I'`: Z is initialized to the unit matrix, and the
 *                          unitary matrix Z is returned;
 *                        - `'V'`: Z must contain a unitary matrix Z1 on entry,
 *                          and the product Z1*Z is returned.
 * @param[in]     n       The order of the matrices A and B. `n>=0`.
 * @param[in]     ilo
 * @param[in]     ihi     `ilo` and `ihi` mark the rows and columns of A which are to be
 *                        reduced. It is assumed that A is already upper triangular
 *                        in rows and columns 0:`ilo-1` and `ihi+1`:`n-1`. `ilo` and `ihi` are
 *                        normally set by a previous call to CGGBAL; otherwise they
 *                        should be set to 0 and `n-1` respectively.
 *                        `0<=ilo<=ihi<=n-1`, if `n>0`; `ilo=0` and `ihi=-1`, if `n=0`.
 * @param[in,out] A       Array of dimension (`lda`, `n`).
 *                        On entry, the `n`-by-`n` general matrix to be reduced.
 *                        On exit, the upper triangle and the first subdiagonal of A
 *                        are overwritten with the upper Hessenberg matrix H, and the
 *                        rest is set to zero.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in,out] B       Array of dimension (`ldb`, `n`).
 *                        On entry, the `n`-by-`n` upper triangular matrix B.
 *                        On exit, the upper triangular matrix `T = Q**H B Z`. The
 *                        elements below the diagonal are set to zero.
 * @param[in]     ldb     The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[in,out] Q       Array of dimension (`ldq`, `n`).
 *                        On entry, if `compq='V'`, the unitary matrix Q1,
 *                        typically from the QR factorization of B.
 *                        On exit, if `compq='I'`, the unitary matrix Q, and if
 *                        `compq='V'`, the product Q1*Q.
 *                        Not referenced if `compq='N'`.
 * @param[in]     ldq     The leading dimension of the array `Q`.
 *                        `ldq>=n` if `compq='V'` or `'I'`; `ldq>=1` otherwise.
 * @param[in,out] Z       Array of dimension (`ldz`, `n`).
 *                        On entry, if `compz='V'`, the unitary matrix Z1.
 *                        On exit, if `compz='I'`, the unitary matrix Z, and if
 *                        `compz='V'`, the product Z1*Z.
 *                        Not referenced if `compz='N'`.
 * @param[in]     ldz     The leading dimension of the array `Z`.
 *                        `ldz>=n` if `compz='V'` or `'I'`; `ldz>=1` otherwise.
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *
 * @par Further Details:
 * @rst
 * This routine reduces A to Hessenberg and B to triangular form by
 * an unblocked reduction, as described in *Matrix Computations*,
 * by Golub and van Loan (Johns Hopkins Press).
 * @endrst
 */
void cgghrd(
    const char* compq,
    const char* compz,
    const INT n,
    const INT ilo,
    const INT ihi,
    c64* restrict A,
    const INT lda,
    c64* restrict B,
    const INT ldb,
    c64* restrict Q,
    const INT ldq,
    c64* restrict Z,
    const INT ldz,
    INT* info)
{
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    const c64 CZERO = CMPLXF(0.0f, 0.0f);

    INT ilq, ilz;
    INT icompq, icompz, jcol, jrow;
    f32 c;
    c64 ctemp, s;

    if (compq[0] == 'N' || compq[0] == 'n') {
        ilq = 0;
        icompq = 1;
    } else if (compq[0] == 'V' || compq[0] == 'v') {
        ilq = 1;
        icompq = 2;
    } else if (compq[0] == 'I' || compq[0] == 'i') {
        ilq = 1;
        icompq = 3;
    } else {
        icompq = 0;
    }

    if (compz[0] == 'N' || compz[0] == 'n') {
        ilz = 0;
        icompz = 1;
    } else if (compz[0] == 'V' || compz[0] == 'v') {
        ilz = 1;
        icompz = 2;
    } else if (compz[0] == 'I' || compz[0] == 'i') {
        ilz = 1;
        icompz = 3;
    } else {
        icompz = 0;
    }

    *info = 0;
    if (icompq <= 0) {
        *info = -1;
    } else if (icompz <= 0) {
        *info = -2;
    } else if (n < 0) {
        *info = -3;
    } else if (ilo < 0) {
        *info = -4;
    } else if (ihi > n - 1 || ihi < ilo - 1) {
        *info = -5;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -7;
    } else if (ldb < (1 > n ? 1 : n)) {
        *info = -9;
    } else if ((ilq && ldq < n) || ldq < 1) {
        *info = -11;
    } else if ((ilz && ldz < n) || ldz < 1) {
        *info = -13;
    }
    if (*info != 0) {
        xerbla("CGGHRD", -(*info));
        return;
    }

    if (icompq == 3)
        claset("F", n, n, CZERO, CONE, Q, ldq);
    if (icompz == 3)
        claset("F", n, n, CZERO, CONE, Z, ldz);

    if (n <= 1)
        return;

    for (jcol = 0; jcol < n - 1; jcol++) {
        for (jrow = jcol + 1; jrow < n; jrow++) {
            B[jrow + jcol * ldb] = CZERO;
        }
    }

    for (jcol = ilo; jcol <= ihi - 2; jcol++) {
        for (jrow = ihi; jrow >= jcol + 2; jrow--) {

            ctemp = A[jrow - 1 + jcol * lda];
            clartg(ctemp, A[jrow + jcol * lda], &c, &s,
                   &A[jrow - 1 + jcol * lda]);
            A[jrow + jcol * lda] = CZERO;
            crot(n - jcol - 1, &A[jrow - 1 + (jcol + 1) * lda], lda,
                 &A[jrow + (jcol + 1) * lda], lda, c, s);
            crot(n + 2 - jrow - 1, &B[jrow - 1 + (jrow - 1) * ldb], ldb,
                 &B[jrow + (jrow - 1) * ldb], ldb, c, s);
            if (ilq)
                crot(n, &Q[(jrow - 1) * ldq], 1, &Q[jrow * ldq], 1, c,
                     conjf(s));

            ctemp = B[jrow + jrow * ldb];
            clartg(ctemp, B[jrow + (jrow - 1) * ldb], &c, &s,
                   &B[jrow + jrow * ldb]);
            B[jrow + (jrow - 1) * ldb] = CZERO;
            crot(ihi + 1, &A[jrow * lda], 1, &A[(jrow - 1) * lda], 1, c, s);
            crot(jrow, &B[jrow * ldb], 1, &B[(jrow - 1) * ldb], 1, c, s);
            if (ilz)
                crot(n, &Z[jrow * ldz], 1, &Z[(jrow - 1) * ldz], 1, c, s);
        }
    }
}
