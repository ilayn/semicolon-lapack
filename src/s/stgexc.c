/**
 * @file stgexc.c
 * @brief STGEXC reorders the generalized real Schur decomposition.
 */

#include "semicolon_lapack_single.h"

/**
 * STGEXC reorders the generalized real Schur decomposition of a real
 * matrix pair (A,B) using an orthogonal equivalence transformation
 * @rst
 * .. code-block:: text
 *
 *     (A, B) = Q * (A, B) * Z**T,
 * @endrst
 * so that the diagonal block of (A, B) with row index `ifst` is moved
 * to row `ilst`.
 *
 * (A, B) must be in generalized real Schur canonical form (as returned
 * by SGGES), i.e. A is block upper triangular with 1-by-1 and 2-by-2
 * diagonal blocks. B is upper triangular.
 *
 * Optionally, the matrices Q and Z of generalized Schur vectors are
 * updated.
 * @rst
 * .. code-block:: text
 *
 *     Q(in) * A(in) * Z(in)**T = Q(out) * A(out) * Z(out)**T
 *     Q(in) * B(in) * Z(in)**T = Q(out) * B(out) * Z(out)**T
 * @endrst
 *
 * @param[in]     wantq
 *                        - nonzero: update the left transformation matrix Q;
 *                        - `0`: do not update Q.
 * @param[in]     wantz
 *                        - nonzero: update the right transformation matrix Z;
 *                        - `0`: do not update Z.
 * @param[in]     n       The order of the matrices A and B. `n>=0`.
 * @param[in,out] A       Array of dimension (`lda`, `n`).
 *                        On entry, the matrix A in generalized real Schur canonical
 *                        form.
 *                        On exit, the updated matrix A, again in generalized
 *                        real Schur canonical form.
 * @param[in]     lda     The leading dimension of the array `A`. `lda>=max(1,n)`.
 * @param[in,out] B       Array of dimension (`ldb`, `n`).
 *                        On entry, the matrix B in generalized real Schur canonical
 *                        form (A,B).
 *                        On exit, the updated matrix B, again in generalized
 *                        real Schur canonical form (A,B).
 * @param[in]     ldb     The leading dimension of the array `B`. `ldb>=max(1,n)`.
 * @param[in,out] Q       Array of dimension (`ldq`, `n`).
 *                        On entry, if `wantq` is nonzero, the orthogonal matrix Q.
 *                        On exit, the updated matrix Q.
 *                        If `wantq=0`, `Q` is not referenced.
 * @param[in]     ldq     The leading dimension of the array `Q`. `ldq>=1`.
 *                        If `wantq` is nonzero, `ldq>=n`.
 * @param[in,out] Z       Array of dimension (`ldz`, `n`).
 *                        On entry, if `wantz` is nonzero, the orthogonal matrix Z.
 *                        On exit, the updated matrix Z.
 *                        If `wantz=0`, `Z` is not referenced.
 * @param[in]     ldz     The leading dimension of the array `Z`. `ldz>=1`.
 *                        If `wantz` is nonzero, `ldz>=n`.
 * @param[in,out] ifst
 * @param[in,out] ilst    Specify the reordering of the diagonal blocks of (A, B).
 *                        The block with row index `ifst` is moved to row `ilst`, by a
 *                        sequence of swapping between adjacent blocks.
 *                        On exit, if `ifst` pointed on entry to the second row of
 *                        a 2-by-2 block, it is changed to point to the first row;
 *                        `ilst` always points to the first row of the block in its
 *                        final position (which may differ from its input value by
 *                        +1 or -1). `0<=ifst<=n-1`, `0<=ilst<=n-1`.
 * @param[out]    work    Array of dimension (`max(1,lwork)`).
 *                        On exit, if `info=0`, `work[0]` returns the optimal `lwork`.
 * @param[in]     lwork   The dimension of the array `work`.
 *                        `lwork>=1` when `n<=1`, otherwise `lwork>=4*n+16`.
 *                        If `lwork=-1`, then a workspace query is assumed; the routine
 *                        only calculates the optimal size of the `work` array, returns
 *                        this value as the first entry of the `work` array, and no error
 *                        message related to `lwork` is issued by XERBLA.
 * @param[out]    info
 *                        - `info=0`: successful exit.
 *                        - `info<0`: if `info=-i`, the i-th argument had an illegal value.
 *                        - `info=1`: The transformed matrix pair (A, B) would be too far
 *                          from generalized Schur form; the problem is ill-
 *                          conditioned. (A, B) may have been partially reordered,
 *                          and `ilst` points to the first row of the current
 *                          position of the block being moved.
 *
 * @par References:
 * @rst
 * [1] B. Kagstrom; A Direct Method for Reordering Eigenvalues in the
 * Generalized Real Schur Form of a Regular Matrix Pair (A, B), in
 * M.S. Moonen et al (eds), Linear Algebra for Large Scale and
 * Real-Time Applications, Kluwer Academic Publ. 1993, pp 195-218.
 * https://doi.org/10.1007/978-94-015-8196-7_11
 * @endrst
 */
void stgexc(
    const INT wantq,
    const INT wantz,
    const INT n,
    f32* restrict A,
    const INT lda,
    f32* restrict B,
    const INT ldb,
    f32* restrict Q,
    const INT ldq,
    f32* restrict Z,
    const INT ldz,
    INT* ifst,
    INT* ilst,
    f32* restrict work,
    const INT lwork,
    INT* info)
{
    const f32 ZERO = 0.0f;

    INT lquery;
    INT here, lwmin, nbf, nbl, nbnext;

    *info = 0;
    lquery = (lwork == -1);

    if (n < 0) {
        *info = -3;
    } else if (lda < (1 > n ? 1 : n)) {
        *info = -5;
    } else if (ldb < (1 > n ? 1 : n)) {
        *info = -7;
    } else if (ldq < 1 || (wantq && ldq < (1 > n ? 1 : n))) {
        *info = -9;
    } else if (ldz < 1 || (wantz && ldz < (1 > n ? 1 : n))) {
        *info = -11;
    } else if (*ifst < 0 || *ifst >= n) {
        *info = -12;
    } else if (*ilst < 0 || *ilst >= n) {
        *info = -13;
    }

    if (*info == 0) {
        if (n <= 1) {
            lwmin = 1;
        } else {
            lwmin = 4 * n + 16;
        }
        work[0] = (f32)lwmin;

        if (lwork < lwmin && !lquery) {
            *info = -15;
        }
    }

    if (*info != 0) {
        xerbla("STGEXC", -(*info));
        return;
    } else if (lquery) {
        return;
    }

    if (n <= 1) {
        return;
    }

    /* Determine the first row of the specified block and find out
       if it is 1-by-1 or 2-by-2. */
    if (*ifst > 0) {
        if (A[*ifst + (*ifst - 1) * lda] != ZERO) {
            *ifst = *ifst - 1;
        }
    }
    nbf = 1;
    if (*ifst < n - 1) {
        if (A[(*ifst + 1) + *ifst * lda] != ZERO) {
            nbf = 2;
        }
    }

    /* Determine the first row of the final block
       and find out if it is 1-by-1 or 2-by-2. */
    if (*ilst > 0) {
        if (A[*ilst + (*ilst - 1) * lda] != ZERO) {
            *ilst = *ilst - 1;
        }
    }
    nbl = 1;
    if (*ilst < n - 1) {
        if (A[(*ilst + 1) + *ilst * lda] != ZERO) {
            nbl = 2;
        }
    }
    if (*ifst == *ilst) {
        return;
    }

    if (*ifst < *ilst) {

        /* Update ILST. */
        if (nbf == 2 && nbl == 1) {
            *ilst = *ilst - 1;
        }
        if (nbf == 1 && nbl == 2) {
            *ilst = *ilst + 1;
        }

        here = *ifst;

        while (1) {

            /* Swap with next one below. */
            if (nbf == 1 || nbf == 2) {

                /* Current block either 1-by-1 or 2-by-2. */
                nbnext = 1;
                if (here + nbf + 1 <= n - 1) {
                    if (A[(here + nbf + 1) + (here + nbf) * lda] != ZERO) {
                        nbnext = 2;
                    }
                }
                stgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                       here, nbf, nbnext, work, lwork, info);
                if (*info != 0) {
                    *ilst = here;
                    return;
                }
                here = here + nbnext;

                /* Test if 2-by-2 block breaks into two 1-by-1 blocks. */
                if (nbf == 2) {
                    if (A[(here + 1) + here * lda] == ZERO) {
                        nbf = 3;
                    }
                }

            } else {

                /* Current block consists of two 1-by-1 blocks, each of which
                   must be swapped individually. */
                nbnext = 1;
                if (here + 3 <= n - 1) {
                    if (A[(here + 3) + (here + 2) * lda] != ZERO) {
                        nbnext = 2;
                    }
                }
                stgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                       here + 1, 1, nbnext, work, lwork, info);
                if (*info != 0) {
                    *ilst = here;
                    return;
                }
                if (nbnext == 1) {

                    /* Swap two 1-by-1 blocks. */
                    stgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                           here, 1, 1, work, lwork, info);
                    if (*info != 0) {
                        *ilst = here;
                        return;
                    }
                    here = here + 1;

                } else {

                    /* Recompute NBNEXT in case of 2-by-2 split. */
                    if (A[(here + 2) + (here + 1) * lda] == ZERO) {
                        nbnext = 1;
                    }
                    if (nbnext == 2) {

                        /* 2-by-2 block did not split. */
                        stgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                               here, 1, nbnext, work, lwork, info);
                        if (*info != 0) {
                            *ilst = here;
                            return;
                        }
                        here = here + 2;
                    } else {

                        /* 2-by-2 block did split. */
                        stgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                               here, 1, 1, work, lwork, info);
                        if (*info != 0) {
                            *ilst = here;
                            return;
                        }
                        here = here + 1;
                        stgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                               here, 1, 1, work, lwork, info);
                        if (*info != 0) {
                            *ilst = here;
                            return;
                        }
                        here = here + 1;
                    }

                }
            }
            if (here >= *ilst) {
                break;
            }
        }
    } else {
        here = *ifst;

        while (1) {

            /* Swap with next one above. */
            if (nbf == 1 || nbf == 2) {

                /* Current block either 1-by-1 or 2-by-2. */
                nbnext = 1;
                if (here >= 2) {
                    if (A[(here - 1) + (here - 2) * lda] != ZERO) {
                        nbnext = 2;
                    }
                }
                stgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                       here - nbnext, nbnext, nbf, work, lwork, info);
                if (*info != 0) {
                    *ilst = here;
                    return;
                }
                here = here - nbnext;

                /* Test if 2-by-2 block breaks into two 1-by-1 blocks. */
                if (nbf == 2) {
                    if (A[(here + 1) + here * lda] == ZERO) {
                        nbf = 3;
                    }
                }

            } else {

                /* Current block consists of two 1-by-1 blocks, each of which
                   must be swapped individually. */
                nbnext = 1;
                if (here >= 2) {
                    if (A[(here - 1) + (here - 2) * lda] != ZERO) {
                        nbnext = 2;
                    }
                }
                stgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                       here - nbnext, nbnext, 1, work, lwork, info);
                if (*info != 0) {
                    *ilst = here;
                    return;
                }
                if (nbnext == 1) {

                    /* Swap two 1-by-1 blocks. */
                    stgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                           here, nbnext, 1, work, lwork, info);
                    if (*info != 0) {
                        *ilst = here;
                        return;
                    }
                    here = here - 1;
                } else {

                    /* Recompute NBNEXT in case of 2-by-2 split. */
                    if (A[here + (here - 1) * lda] == ZERO) {
                        nbnext = 1;
                    }
                    if (nbnext == 2) {

                        /* 2-by-2 block did not split. */
                        stgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                               here - 1, 2, 1, work, lwork, info);
                        if (*info != 0) {
                            *ilst = here;
                            return;
                        }
                        here = here - 2;
                    } else {

                        /* 2-by-2 block did split. */
                        stgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                               here, 1, 1, work, lwork, info);
                        if (*info != 0) {
                            *ilst = here;
                            return;
                        }
                        here = here - 1;
                        stgex2(wantq, wantz, n, A, lda, B, ldb, Q, ldq, Z, ldz,
                               here, 1, 1, work, lwork, info);
                        if (*info != 0) {
                            *ilst = here;
                            return;
                        }
                        here = here - 1;
                    }
                }
            }
            if (here <= *ilst) {
                break;
            }
        }
    }

    *ilst = here;
    work[0] = sroundup_lwork(lwmin);
}
