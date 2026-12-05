/**
 * @file clasr.c
 * @brief CLASR applies a sequence of plane rotations to a general
 *        rectangular matrix.
 */

#include "semicolon_lapack_complex_single.h"
#include <complex.h>

/**
 * CLASR applies a sequence of real plane rotations to a complex matrix
 * A, from either the left or the right.
 *
 * When `side='L'`, the transformation takes the form
 * @rst
 * .. code-block:: text
 *
 *     A := P*A
 * @endrst
 * and when `side='R'`, the transformation takes the form
 * @rst
 * .. code-block:: text
 *
 *     A := A*P**T
 * @endrst
 * where P is an orthogonal matrix consisting of a sequence of z plane
 * rotations, with z = m when `side='L'` and z = n when `side='R'`,
 * and P**T is the transpose of P.
 *
 * When `direct='F'` (Forward sequence), then
 * @rst
 * .. code-block:: text
 *
 *     P = P(z-2) * ... * P(1) * P(0)
 * @endrst
 * and when `direct='B'` (Backward sequence), then
 * @rst
 * .. code-block:: text
 *
 *     P = P(0) * P(1) * ... * P(z-2)
 * @endrst
 * where P(k) is a plane rotation matrix defined by the 2-by-2 rotation
 * @rst
 * .. code-block:: text
 *
 *     R(k) = (  c(k)  s(k) )
 *          = ( -s(k)  c(k) ).
 * @endrst
 *
 * When `pivot='V'` (Variable pivot), the rotation is performed
 * for the plane (k,k+1), i.e., P(k) has the form
 * @rst
 * .. code-block:: text
 *
 *     P(k) = (  1                                            )
 *            (       ...                                     )
 *            (              1                                )
 *            (                   c(k)  s(k)                  )
 *            (                  -s(k)  c(k)                  )
 *            (                                1              )
 *            (                                     ...       )
 *            (                                            1  )
 * @endrst
 * where R(k) appears as a rank-2 modification to the identity matrix in
 * rows and columns k and k+1.
 *
 * When `pivot='T'` (Top pivot), the rotation is performed for the
 * plane (0,k+1), so P(k) has the form
 * @rst
 * .. code-block:: text
 *
 *     P(k) = (  c(k)                    s(k)                 )
 *            (         1                                     )
 *            (              ...                              )
 *            (                     1                         )
 *            ( -s(k)                    c(k)                 )
 *            (                                 1             )
 *            (                                      ...      )
 *            (                                             1 )
 * @endrst
 * where R(k) appears in rows and columns 0 and k+1.
 *
 * Similarly, when `pivot='B'` (Bottom pivot), the rotation is
 * performed for the plane (k,z-1), giving P(k) the form
 * @rst
 * .. code-block:: text
 *
 *     P(k) = ( 1                                             )
 *            (      ...                                      )
 *            (             1                                 )
 *            (                  c(k)                    s(k) )
 *            (                         1                     )
 *            (                              ...              )
 *            (                                     1         )
 *            (                 -s(k)                    c(k) )
 * @endrst
 * where R(k) appears in rows and columns k and z-1. The rotations are
 * performed without ever forming P(k) explicitly.
 *
 * @param[in]     side    Specifies whether the plane rotation matrix P is applied to
 *                        A on the left or the right.
 *                        - `'L'`: Left, compute A := P*A
 *                        - `'R'`: Right, compute A := A*P**T
 * @param[in]     pivot   Specifies the plane for which P(k) is a plane rotation
 *                        matrix.
 *                        - `'V'`: Variable pivot, the plane (k,k+1)
 *                        - `'T'`: Top pivot, the plane (0,k+1)
 *                        - `'B'`: Bottom pivot, the plane (k,z-1)
 * @param[in]     direct  Specifies whether P is a forward or backward sequence of
 *                        plane rotations.
 *                        - `'F'`: Forward, P = P(z-2)*...*P(1)*P(0)
 *                        - `'B'`: Backward, P = P(0)*P(1)*...*P(z-2)
 * @param[in]     m       The number of rows of the matrix A. If `m=0`, an immediate
 *                        return is effected.
 * @param[in]     n       The number of columns of the matrix A. If `n=0`, an
 *                        immediate return is effected.
 * @param[in]     C_rot   Array of dimension
 *                        (`m-1`) if `side='L'`,
 *                        (`n-1`) if `side='R'`.
 *                        The cosines c(k) of the plane rotations.
 * @param[in]     S_rot   Array of dimension
 *                        (`m-1`) if `side='L'`,
 *                        (`n-1`) if `side='R'`.
 *                        The sines s(k) of the plane rotations. The 2-by-2 plane
 *                        rotation part of the matrix P(k), R(k), has the form
 *                        @rst
 *                        .. code-block:: text
 *
 *                            R(k) = (  c(k)  s(k) )
 *                                   ( -s(k)  c(k) ).
 *                        @endrst
 * @param[in,out] A       Array of dimension (`lda`, `n`).
 *                        The m-by-n matrix A. On exit, A is overwritten by P*A if
 *                        `side='L'` or by A*P**T if `side='R'`.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,m)`.
 */
void clasr(const char* side, const char* pivot, const char* direct,
           const INT m, const INT n,
           const f32* restrict C_rot, const f32* restrict S_rot,
           c64* restrict A, const INT lda)
{
    INT i, j, info;
    f32 ctemp, stemp;
    c64 temp;

    /* Test the input parameters */
    info = 0;
    if (!(side[0] == 'L' || side[0] == 'l' ||
          side[0] == 'R' || side[0] == 'r')) {
        info = 1;
    } else if (!(pivot[0] == 'V' || pivot[0] == 'v' ||
                 pivot[0] == 'T' || pivot[0] == 't' ||
                 pivot[0] == 'B' || pivot[0] == 'b')) {
        info = 2;
    } else if (!(direct[0] == 'F' || direct[0] == 'f' ||
                 direct[0] == 'B' || direct[0] == 'b')) {
        info = 3;
    } else if (m < 0) {
        info = 4;
    } else if (n < 0) {
        info = 5;
    } else if (lda < (1 > m ? 1 : m)) {
        info = 9;
    }
    if (info != 0) {
        xerbla("CLASR ", info);
        return;
    }

    /* Quick return if possible */
    if (m == 0 || n == 0) return;

    if (side[0] == 'L' || side[0] == 'l') {
        /* Form P * A */
        if (pivot[0] == 'V' || pivot[0] == 'v') {
            if (direct[0] == 'F' || direct[0] == 'f') {
                for (j = 0; j < m - 1; j++) {
                    ctemp = C_rot[j];
                    stemp = S_rot[j];
                    if (ctemp != 1.0f || stemp != 0.0f) {
                        for (i = 0; i < n; i++) {
                            temp = A[(j + 1) + i * lda];
                            A[(j + 1) + i * lda] = ctemp * temp - stemp * A[j + i * lda];
                            A[j + i * lda] = stemp * temp + ctemp * A[j + i * lda];
                        }
                    }
                }
            } else {
                /* direct == 'B' */
                for (j = m - 2; j >= 0; j--) {
                    ctemp = C_rot[j];
                    stemp = S_rot[j];
                    if (ctemp != 1.0f || stemp != 0.0f) {
                        for (i = 0; i < n; i++) {
                            temp = A[(j + 1) + i * lda];
                            A[(j + 1) + i * lda] = ctemp * temp - stemp * A[j + i * lda];
                            A[j + i * lda] = stemp * temp + ctemp * A[j + i * lda];
                        }
                    }
                }
            }
        } else if (pivot[0] == 'T' || pivot[0] == 't') {
            if (direct[0] == 'F' || direct[0] == 'f') {
                for (j = 1; j < m; j++) {
                    ctemp = C_rot[j - 1];
                    stemp = S_rot[j - 1];
                    if (ctemp != 1.0f || stemp != 0.0f) {
                        for (i = 0; i < n; i++) {
                            temp = A[j + i * lda];
                            A[j + i * lda] = ctemp * temp - stemp * A[0 + i * lda];
                            A[0 + i * lda] = stemp * temp + ctemp * A[0 + i * lda];
                        }
                    }
                }
            } else {
                /* direct == 'B' */
                for (j = m - 1; j >= 1; j--) {
                    ctemp = C_rot[j - 1];
                    stemp = S_rot[j - 1];
                    if (ctemp != 1.0f || stemp != 0.0f) {
                        for (i = 0; i < n; i++) {
                            temp = A[j + i * lda];
                            A[j + i * lda] = ctemp * temp - stemp * A[0 + i * lda];
                            A[0 + i * lda] = stemp * temp + ctemp * A[0 + i * lda];
                        }
                    }
                }
            }
        } else if (pivot[0] == 'B' || pivot[0] == 'b') {
            if (direct[0] == 'F' || direct[0] == 'f') {
                for (j = 0; j < m - 1; j++) {
                    ctemp = C_rot[j];
                    stemp = S_rot[j];
                    if (ctemp != 1.0f || stemp != 0.0f) {
                        for (i = 0; i < n; i++) {
                            temp = A[j + i * lda];
                            A[j + i * lda] = stemp * A[(m - 1) + i * lda] + ctemp * temp;
                            A[(m - 1) + i * lda] = ctemp * A[(m - 1) + i * lda] - stemp * temp;
                        }
                    }
                }
            } else {
                /* direct == 'B' */
                for (j = m - 2; j >= 0; j--) {
                    ctemp = C_rot[j];
                    stemp = S_rot[j];
                    if (ctemp != 1.0f || stemp != 0.0f) {
                        for (i = 0; i < n; i++) {
                            temp = A[j + i * lda];
                            A[j + i * lda] = stemp * A[(m - 1) + i * lda] + ctemp * temp;
                            A[(m - 1) + i * lda] = ctemp * A[(m - 1) + i * lda] - stemp * temp;
                        }
                    }
                }
            }
        }
    } else if (side[0] == 'R' || side[0] == 'r') {
        /* Form A * P**T */
        if (pivot[0] == 'V' || pivot[0] == 'v') {
            if (direct[0] == 'F' || direct[0] == 'f') {
                for (j = 0; j < n - 1; j++) {
                    ctemp = C_rot[j];
                    stemp = S_rot[j];
                    if (ctemp != 1.0f || stemp != 0.0f) {
                        for (i = 0; i < m; i++) {
                            temp = A[i + (j + 1) * lda];
                            A[i + (j + 1) * lda] = ctemp * temp - stemp * A[i + j * lda];
                            A[i + j * lda] = stemp * temp + ctemp * A[i + j * lda];
                        }
                    }
                }
            } else {
                /* direct == 'B' */
                for (j = n - 2; j >= 0; j--) {
                    ctemp = C_rot[j];
                    stemp = S_rot[j];
                    if (ctemp != 1.0f || stemp != 0.0f) {
                        for (i = 0; i < m; i++) {
                            temp = A[i + (j + 1) * lda];
                            A[i + (j + 1) * lda] = ctemp * temp - stemp * A[i + j * lda];
                            A[i + j * lda] = stemp * temp + ctemp * A[i + j * lda];
                        }
                    }
                }
            }
        } else if (pivot[0] == 'T' || pivot[0] == 't') {
            if (direct[0] == 'F' || direct[0] == 'f') {
                for (j = 1; j < n; j++) {
                    ctemp = C_rot[j - 1];
                    stemp = S_rot[j - 1];
                    if (ctemp != 1.0f || stemp != 0.0f) {
                        for (i = 0; i < m; i++) {
                            temp = A[i + j * lda];
                            A[i + j * lda] = ctemp * temp - stemp * A[i + 0 * lda];
                            A[i + 0 * lda] = stemp * temp + ctemp * A[i + 0 * lda];
                        }
                    }
                }
            } else {
                /* direct == 'B' */
                for (j = n - 1; j >= 1; j--) {
                    ctemp = C_rot[j - 1];
                    stemp = S_rot[j - 1];
                    if (ctemp != 1.0f || stemp != 0.0f) {
                        for (i = 0; i < m; i++) {
                            temp = A[i + j * lda];
                            A[i + j * lda] = ctemp * temp - stemp * A[i + 0 * lda];
                            A[i + 0 * lda] = stemp * temp + ctemp * A[i + 0 * lda];
                        }
                    }
                }
            }
        } else if (pivot[0] == 'B' || pivot[0] == 'b') {
            if (direct[0] == 'F' || direct[0] == 'f') {
                for (j = 0; j < n - 1; j++) {
                    ctemp = C_rot[j];
                    stemp = S_rot[j];
                    if (ctemp != 1.0f || stemp != 0.0f) {
                        for (i = 0; i < m; i++) {
                            temp = A[i + j * lda];
                            A[i + j * lda] = stemp * A[i + (n - 1) * lda] + ctemp * temp;
                            A[i + (n - 1) * lda] = ctemp * A[i + (n - 1) * lda] - stemp * temp;
                        }
                    }
                }
            } else {
                /* direct == 'B' */
                for (j = n - 2; j >= 0; j--) {
                    ctemp = C_rot[j];
                    stemp = S_rot[j];
                    if (ctemp != 1.0f || stemp != 0.0f) {
                        for (i = 0; i < m; i++) {
                            temp = A[i + j * lda];
                            A[i + j * lda] = stemp * A[i + (n - 1) * lda] + ctemp * temp;
                            A[i + (n - 1) * lda] = ctemp * A[i + (n - 1) * lda] - stemp * temp;
                        }
                    }
                }
            }
        }
    }
}
