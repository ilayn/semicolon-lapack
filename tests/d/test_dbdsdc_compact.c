/**
 * @file test_dbdsdc_compact.c
 * @brief DBDSDC with COMPQ = 'P' (singular vectors in compact form) and
 *        DLASDA.
 *
 * Each DBDSDC case builds a bidiagonal matrix B (UPLO = 'U' or 'L') and
 * calls DBDSDC with COMPQ = 'P', 'I' and 'N'. For every N the singular
 * values from COMPQ = 'P' must be non-negative, sorted in non-increasing
 * order (test 18 of DCHKBD) and agree with those from COMPQ = 'I' and 'N'
 * (the comparison of S in DDRVBD), IQ(N) must hold the UPLO indicator and
 * the recorded sorting permutation must be in range.
 *
 * The singular vectors are checked for N = 1 and for N > SMLSIZ when every
 * subproblem of the split matrix is larger than SMLSIZ, or is the trailing
 * 1-by-1 block that DBDSDC stores explicitly. Q and IQ then hold, at row
 * START of each subproblem, the compact factors of DLASDA (U, VT, DIFL,
 * DIFR, Z, C, S, POLES and GIVNUM in Q after QSTART-1 columns, K, GIVPTR,
 * PERM and GIVCOL in IQ after the sorting column). DLALSA applied to the
 * identity gives U**T (ICOMPQ = 0) and V (ICOMPQ = 1) of each subproblem;
 * the recorded sort is applied to the columns of U and the rows of VT and,
 * for UPLO = 'L', the rotations stored in Q to U. DBDT03 and DORT01 then
 * check B = U * S * VT and the orthogonality of U and VT (tests 15 to 17
 * of DCHKBD).
 *
 * With N <= SMLSIZ, DBDSDC stores U and VT at offsets N apart with
 * leading dimension N, and a split subproblem of size at most SMLSIZ
 * (other than the trailing 1-by-1) reaches DLASDA without initialised
 * U and VT, so those cases check the singular values only.
 *
 * The random matrices have |D(i)| in [2, 3] and |E(i)| in [0.1, 0.9], so
 * they split only where E has an exact zero. The constant matrices
 * (D = 2.5, E = 0.5) deflate by Givens rotations in DLASD7, because their
 * subproblems of equal size have equal singular values; at least one node
 * must have GIVPTR > 0.
 *
 * DLASDA is also called directly with ICOMPQ = 0 and 1 and SQRE = 0 and 1;
 * its singular values must agree with those of DLASDQ.
 */

#include "test_harness.h"
#include "test_rng.h"
#include "verify.h"
#include "lapack_tuning.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define THRESH 30.0

enum { TYPE_RANDOM, TYPE_CONSTANT, TYPE_SPLIT, TYPE_SPLIT_SMALL };

static const char* const type_names[] = {"random", "constant", "split",
                                         "split-small"};

static void gen_bidiag(const INT n, const INT type, f64* D, f64* E,
                       uint64_t rng_state[static 4])
{
    const INT smlsiz = LAPACK_SMLSIZ;
    for (INT i = 0; i < n; i++) {
        if (type == TYPE_CONSTANT) {
            D[i] = 2.5;
            E[i] = 0.5;
        } else {
            D[i] = 2.5 + 0.5 * rng_uniform_symmetric(rng_state);
            E[i] = 0.5 + 0.4 * rng_uniform_symmetric(rng_state);
            if (rng_uniform(rng_state) < 0.5) {
                D[i] = -D[i];
            }
            if (rng_uniform(rng_state) < 0.5) {
                E[i] = -E[i];
            }
        }
    }
    if (type == TYPE_SPLIT) {
        if (n >= 2 * smlsiz + 3) {
            E[n / 2 - 1] = 0.0;
        }
        E[n - 2] = 0.0;
    } else if (type == TYPE_SPLIT_SMALL) {
        E[smlsiz / 2 - 1] = 0.0;
        E[smlsiz / 2] = 0.0;
    }
    E[n - 1] = 0.0;
}

/**
 * Compare S with the singular values SSAV as DDRVBD does:
 * max |SSAV(i) - S(i)| / max(N * ULP * S(1), UNFL).
 */
static f64 compare_values(const INT n, const f64* SSAV, const f64* S)
{
    const f64 unfl = dlamch("S");
    const f64 ulp = dlamch("P");
    const f64 div = ((f64)n * ulp * S[0] > unfl) ? (f64)n * ulp * S[0] : unfl;
    f64 dif = 0.0;
    for (INT i = 0; i < n; i++) {
        const f64 t = fabs(SSAV[i] - S[i]) / div;
        dif = (dif > t) ? dif : t;
    }
    return dif;
}

/**
 * Form U and VT explicitly from the compact form returned by DBDSDC with
 * COMPQ = 'P'. E0 is the off-diagonal of B on entry; its exact zeros are
 * the only splits of the test matrices.
 */
static void expand_compact(const INT n, const char* uplo, const f64* E0,
                           const f64* Q, const INT* IQ, f64* U, f64* VT)
{
    const INT smlsiz = LAPACK_SMLSIZ;
    INT info;

    dlaset("A", n, n, 0.0, 0.0, U, n);
    dlaset("A", n, n, 0.0, 0.0, VT, n);
    if (n == 1) {
        U[0] = Q[0];
        VT[0] = Q[smlsiz * n];
        return;
    }

    const INT mlvl = (INT)(log((f64)n / (f64)(smlsiz + 1)) / log(2.0)) + 1;
    const INT qstart = (uplo[0] == 'U') ? 2 : 4;
    const INT iu = 0;
    const INT ivt = iu + smlsiz;
    const INT difl = ivt + smlsiz + 1;
    const INT difr = difl + mlvl;
    const INT z = difr + 2 * mlvl;
    const INT ic = z + mlvl;
    const INT is = ic + 1;
    const INT poles = is + 1;
    const INT givnum = poles + 2 * mlvl;
    const INT k = 1;
    const INT givptr = 2;
    const INT perm = 3;
    const INT givcol = perm + mlvl;

    f64* Id = malloc((size_t)n * n * sizeof(f64));
    f64* BX = malloc((size_t)n * n * sizeof(f64));
    f64* work = malloc((size_t)n * sizeof(f64));
    INT* iwork = malloc((size_t)3 * n * sizeof(INT));
    f64* rot = malloc((size_t)2 * (n - 1) * sizeof(f64));
    assert_non_null(Id); assert_non_null(BX); assert_non_null(work);
    assert_non_null(iwork); assert_non_null(rot);

    INT start = 0;
    for (INT i = 0; i < n - 1; i++) {
        if (E0[i] == 0.0 || i == n - 2) {
            INT nsize;
            if (i < n - 2) {
                nsize = i - start + 1;
            } else if (E0[i] != 0.0) {
                nsize = n - start;
            } else {
                nsize = i - start + 1;
                U[(n - 1) + (n - 1) * n] = Q[(n - 1) + qstart * n];
                VT[(n - 1) + (n - 1) * n] = Q[(n - 1) + (smlsiz + qstart) * n];
            }
            assert_true(nsize > smlsiz);
            for (INT icompq = 0; icompq <= 1; icompq++) {
                dlaset("A", nsize, nsize, 0.0, 1.0, Id, nsize);
                dlalsa(icompq, smlsiz, nsize, nsize, Id, nsize, BX, nsize,
                       &Q[start + (iu + qstart) * n], n,
                       &Q[start + (ivt + qstart) * n], &IQ[start + k * n],
                       &Q[start + (difl + qstart) * n],
                       &Q[start + (difr + qstart) * n],
                       &Q[start + (z + qstart) * n],
                       &Q[start + (poles + qstart) * n],
                       &IQ[start + givptr * n], &IQ[start + givcol * n], n,
                       &IQ[start + perm * n],
                       &Q[start + (givnum + qstart) * n],
                       &Q[start + (ic + qstart) * n],
                       &Q[start + (is + qstart) * n], work, iwork, &info);
                assert_info_success(info);
                f64* T = (icompq == 0) ? U : VT;
                for (INT jj = 0; jj < nsize; jj++) {
                    for (INT ii = 0; ii < nsize; ii++) {
                        T[(start + ii) + (start + jj) * n] = BX[jj + ii * nsize];
                    }
                }
            }
            start = i + 1;
        }
    }

    for (INT i = 0; i < n - 1; i++) {
        const INT kk = IQ[i];
        if (kk != i) {
            for (INT r = 0; r < n; r++) {
                f64 t = U[r + i * n];
                U[r + i * n] = U[r + kk * n];
                U[r + kk * n] = t;
                t = VT[i + r * n];
                VT[i + r * n] = VT[kk + r * n];
                VT[kk + r * n] = t;
            }
        }
    }

    if (uplo[0] == 'L') {
        for (INT i = 0; i < n - 1; i++) {
            rot[i] = Q[2 * n + i];
            rot[(n - 1) + i] = -Q[3 * n + i];
        }
        dlasr("L", "V", "B", n, n, rot, &rot[n - 1], U, n);
    }

    free(Id); free(BX); free(work); free(iwork); free(rot);
}

static void run_case(const INT n, const char* uplo, const INT type,
                     const uint64_t seed)
{
    const INT smlsiz = LAPACK_SMLSIZ;
    const INT lg = (INT)(log((f64)n / (f64)(smlsiz + 1)) / log(2.0));
    const INT ldq = n * (((uplo[0] == 'U') ? 13 : 15) + 2 * smlsiz + 8 * lg);
    const INT ldiq = (n > n * (6 + 3 * lg)) ? n : n * (6 + 3 * lg);
    const INT lwork = n * (n + 1);
    INT info;
    f64 udum[1], vtdum[1], qdum[1];
    INT iqdum[1];
    f64 result[3];
    uint64_t rng_state[4];
    char ctx[128];

    snprintf(ctx, sizeof(ctx), "dbdsdc_compact n=%d uplo=%s type=%s",
             (int)n, uplo, type_names[type]);
    set_test_context(ctx);

    f64* D0 = malloc((size_t)n * sizeof(f64));
    f64* E0 = malloc((size_t)n * sizeof(f64));
    f64* D = malloc((size_t)n * sizeof(f64));
    f64* S1 = malloc((size_t)n * sizeof(f64));
    f64* S2 = malloc((size_t)n * sizeof(f64));
    f64* E = malloc((size_t)n * sizeof(f64));
    f64* U = malloc((size_t)n * n * sizeof(f64));
    f64* VT = malloc((size_t)n * n * sizeof(f64));
    f64* Q = calloc((size_t)ldq, sizeof(f64));
    INT* IQ = calloc((size_t)ldiq, sizeof(INT));
    f64* work = malloc((size_t)(3 * n * n + 4 * n) * sizeof(f64));
    INT* iwork = malloc((size_t)8 * n * sizeof(INT));
    assert_non_null(D0); assert_non_null(E0); assert_non_null(D);
    assert_non_null(S1); assert_non_null(S2); assert_non_null(E);
    assert_non_null(U); assert_non_null(VT); assert_non_null(Q);
    assert_non_null(IQ); assert_non_null(work); assert_non_null(iwork);

    rng_seed(rng_state, seed);
    gen_bidiag(n, type, D0, E0, rng_state);

    memcpy(D, D0, (size_t)n * sizeof(f64));
    memcpy(E, E0, (size_t)n * sizeof(f64));
    dbdsdc(uplo, "P", n, D, E, udum, 1, vtdum, 1, Q, IQ, work, iwork, &info);
    assert_info_success(info);

    memcpy(S1, D0, (size_t)n * sizeof(f64));
    memcpy(E, E0, (size_t)n * sizeof(f64));
    dbdsdc(uplo, "I", n, S1, E, U, n, VT, n, qdum, iqdum, work, iwork, &info);
    assert_info_success(info);

    memcpy(S2, D0, (size_t)n * sizeof(f64));
    memcpy(E, E0, (size_t)n * sizeof(f64));
    dbdsdc(uplo, "N", n, S2, E, udum, 1, vtdum, 1, qdum, iqdum, work, iwork, &info);
    assert_info_success(info);

    for (INT i = 0; i < n - 1; i++) {
        assert_true(D[i] >= D[i + 1]);
    }
    assert_true(D[n - 1] >= 0.0);
    assert_residual_below(compare_values(n, S1, D), THRESH);
    assert_residual_below(compare_values(n, S2, D), THRESH);

    if (n > 1) {
        assert_int_equal(IQ[n - 1], (uplo[0] == 'U') ? 1 : 0);
        for (INT i = 0; i < n - 1; i++) {
            assert_true(IQ[i] >= i && IQ[i] < n);
        }
    }

    if (type == TYPE_CONSTANT) {
        const INT mlvl = (INT)(log((f64)n / (f64)(smlsiz + 1)) / log(2.0)) + 1;
        const INT nd = (1 << mlvl) - 1;
        INT ngiv = 0;
        for (INT i = 0; i < nd; i++) {
            ngiv += IQ[i + 2 * n];
        }
        assert_true(ngiv > 0);
    }

    if (n == 1 || (n > smlsiz && type != TYPE_SPLIT_SMALL)) {
        expand_compact(n, uplo, E0, Q, IQ, U, VT);
        dbdt03(uplo, n, 1, D0, E0, U, n, D, VT, n, work, &result[0]);
        dort01("Columns", n, n, U, n, work, lwork, &result[1]);
        dort01("Rows", n, n, VT, n, work, lwork, &result[2]);
        assert_residual_below(result[0], THRESH);
        assert_residual_below(result[1], THRESH);
        assert_residual_below(result[2], THRESH);
    }

    clear_test_context();
    free(D0); free(E0); free(D); free(S1); free(S2); free(E); free(U);
    free(VT); free(Q); free(IQ); free(work); free(iwork);
}

static void run_uplo(const char* uplo)
{
    static const INT rsizes[] = {1, 2, 3, 10, 25, 26, 40, 52, 53, 100, 211};
    static const INT csizes[] = {207, 211};
    static const INT ssizes[] = {27, 53, 100, 211};
    static const INT tsizes[] = {26, 40, 100};
    const INT nr = (INT)(sizeof(rsizes) / sizeof(rsizes[0]));
    const INT nc = (INT)(sizeof(csizes) / sizeof(csizes[0]));
    const INT ns = (INT)(sizeof(ssizes) / sizeof(ssizes[0]));
    const INT nt = (INT)(sizeof(tsizes) / sizeof(tsizes[0]));
    for (INT i = 0; i < nr; i++) {
        run_case(rsizes[i], uplo, TYPE_RANDOM, 0xBD5DC0ULL + (uint64_t)i);
    }
    for (INT i = 0; i < nc; i++) {
        run_case(csizes[i], uplo, TYPE_CONSTANT, 0);
    }
    for (INT i = 0; i < ns; i++) {
        run_case(ssizes[i], uplo, TYPE_SPLIT, 0xBD5DC1ULL + (uint64_t)i);
    }
    for (INT i = 0; i < nt; i++) {
        run_case(tsizes[i], uplo, TYPE_SPLIT_SMALL, 0xBD5DC2ULL + (uint64_t)i);
    }
}

static void test_upper(void** state)
{
    (void)state;
    run_uplo("U");
}

static void test_lower(void** state)
{
    (void)state;
    run_uplo("L");
}

static void run_dlasda(const INT n, const INT sqre, const INT icompq)
{
    const INT smlsiz = LAPACK_SMLSIZ;
    const INT m = n + sqre;
    const INT ldu = m;
    const INT ldgcol = n;
    const INT nlvl = (INT)(log((f64)n / (f64)(smlsiz + 1)) / log(2.0)) + 1;
    INT info;
    uint64_t rng_state[4];
    char ctx[128];

    snprintf(ctx, sizeof(ctx), "dlasda n=%d sqre=%d icompq=%d",
             (int)n, (int)sqre, (int)icompq);
    set_test_context(ctx);

    f64* D0 = malloc((size_t)n * sizeof(f64));
    f64* E0 = malloc((size_t)m * sizeof(f64));
    f64* D = malloc((size_t)n * sizeof(f64));
    f64* E = malloc((size_t)m * sizeof(f64));
    f64* S = malloc((size_t)n * sizeof(f64));
    f64* U = malloc((size_t)ldu * smlsiz * sizeof(f64));
    f64* VT = malloc((size_t)ldu * (smlsiz + 1) * sizeof(f64));
    INT* K = malloc((size_t)n * sizeof(INT));
    f64* DIFL = malloc((size_t)ldu * nlvl * sizeof(f64));
    f64* DIFR = malloc((size_t)ldu * 2 * nlvl * sizeof(f64));
    f64* Z = malloc((size_t)ldu * nlvl * sizeof(f64));
    f64* POLES = malloc((size_t)ldu * 2 * nlvl * sizeof(f64));
    INT* GIVPTR = malloc((size_t)n * sizeof(INT));
    INT* GIVCOL = malloc((size_t)ldgcol * 2 * nlvl * sizeof(INT));
    INT* PERM = malloc((size_t)ldgcol * nlvl * sizeof(INT));
    f64* GIVNUM = malloc((size_t)ldu * 2 * nlvl * sizeof(f64));
    f64* C = malloc((size_t)n * sizeof(f64));
    f64* Sv = malloc((size_t)n * sizeof(f64));
    f64* work = malloc((size_t)(6 * n + (smlsiz + 1) * (smlsiz + 1)) * sizeof(f64));
    INT* iwork = malloc((size_t)7 * n * sizeof(INT));
    assert_non_null(D0); assert_non_null(E0); assert_non_null(D);
    assert_non_null(E); assert_non_null(S); assert_non_null(U);
    assert_non_null(VT); assert_non_null(K); assert_non_null(DIFL);
    assert_non_null(DIFR); assert_non_null(Z); assert_non_null(POLES);
    assert_non_null(GIVPTR); assert_non_null(GIVCOL); assert_non_null(PERM);
    assert_non_null(GIVNUM); assert_non_null(C); assert_non_null(Sv);
    assert_non_null(work); assert_non_null(iwork);

    rng_seed(rng_state, 0xDA5DAULL + (uint64_t)(4 * n + 2 * sqre + icompq));
    for (INT i = 0; i < n; i++) {
        D0[i] = 2.5 + 0.5 * rng_uniform_symmetric(rng_state);
    }
    for (INT i = 0; i < m - 1; i++) {
        E0[i] = 0.5 + 0.4 * rng_uniform_symmetric(rng_state);
    }
    E0[m - 1] = 0.0;

    memcpy(D, D0, (size_t)n * sizeof(f64));
    memcpy(E, E0, (size_t)m * sizeof(f64));
    dlasda(icompq, smlsiz, n, sqre, D, E, U, ldu, VT, K, DIFL, DIFR, Z,
           POLES, GIVPTR, GIVCOL, ldgcol, PERM, GIVNUM, C, Sv, work, iwork,
           &info);
    assert_info_success(info);

    memcpy(S, D0, (size_t)n * sizeof(f64));
    memcpy(E, E0, (size_t)m * sizeof(f64));
    dlasdq("U", sqre, n, 0, 0, 0, S, E, NULL, 1, NULL, 1, NULL, 1, work, &info);
    assert_info_success(info);

    dlasrt("D", n, D, &info);
    assert_info_success(info);
    dlasrt("D", n, S, &info);
    assert_info_success(info);
    assert_true(D[n - 1] >= 0.0);
    assert_residual_below(compare_values(n, S, D), THRESH);

    clear_test_context();
    free(D0); free(E0); free(D); free(E); free(S); free(U); free(VT); free(K);
    free(DIFL); free(DIFR); free(Z); free(POLES); free(GIVPTR); free(GIVCOL);
    free(PERM); free(GIVNUM); free(C); free(Sv); free(work); free(iwork);
}

static void test_dlasda(void** state)
{
    (void)state;
    static const INT sizes[] = {26, 60, 211};
    const INT nsizes = (INT)(sizeof(sizes) / sizeof(sizes[0]));
    for (INT i = 0; i < nsizes; i++) {
        for (INT sqre = 0; sqre <= 1; sqre++) {
            for (INT icompq = 0; icompq <= 1; icompq++) {
                run_dlasda(sizes[i], sqre, icompq);
            }
        }
    }
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_upper),
        cmocka_unit_test(test_lower),
        cmocka_unit_test(test_dlasda),
    };
    (void)cmocka_run_group_tests_name("dbdsdc_compact", tests, NULL, NULL);
    return 0;
}
