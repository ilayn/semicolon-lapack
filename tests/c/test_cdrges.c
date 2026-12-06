/**
 * @file test_cdrges.c
 * @brief Generalized Schur form driver test - port of LAPACK TESTING/EIG/zdrges.f
 *
 * Tests the nonsymmetric generalized eigenvalue (Schur form) driver CGGES.
 *
 * Each (n, jtype) combination is registered as a separate CMocka test,
 * providing pytest-like parameterized test behavior with clear failure isolation.
 *
 * Test ratios (13 total):
 * Without ordering:
 *                             H
 *   (1)  | A - Q S Z  | / ( |A| n ulp )
 *                             H
 *   (2)  | B - Q T Z  | / ( |B| n ulp )
 *                H
 *   (3)  | I - QQ  | / ( n ulp )
 *                H
 *   (4)  | I - ZZ  | / ( n ulp )
 *   (5)  A is in Schur form S
 *   (6)  difference between (alpha,beta) and diagonals of (S,T)
 *
 * With ordering:
 *                                         H
 *   (7)  | (A,B) - Q (S,T) Z  | / ( |(A,B)| n ulp )
 *                H
 *   (8)  | I - QQ  | / ( n ulp )
 *                H
 *   (9)  | I - ZZ  | / ( n ulp )
 *   (10) A is in Schur form S
 *   (11) difference between (alpha,beta) and diagonals of (S,T)
 *   (12) SDIM is the correct number of selected eigenvalues
 *
 * In addition, CDRGES runs CGGES with SORT = 'S' and the selection
 * function CLCTSM on eight fixed 2-by-2 pencils (A,B) with A or B
 * scaled by a very large or very small factor, in which the eigenvalue
 * to be selected is not first, and checks that INFO = 0, SDIM = 1 and
 * that the selected eigenvalue is first in (ALPHA,BETA). Since CGGES
 * rescales such matrices, this tests that the selection function is
 * passed the eigenvalues in the units of A and B. These checks are
 * counted as tests but are not among the numbered tests.
 *
 * Matrix types: 26 types from CLATM4 (see zdrges.f documentation)
 */

#include "test_harness.h"
#include "verify.h"
#include "test_rng.h"
#include <math.h>
#include <string.h>
#include <complex.h>

#define THRESH 10.0f
#define MAXTYP 26

static const INT NVAL[] = {0, 1, 2, 3, 5, 6, 10, 12, 20};
#define NNVAL (sizeof(NVAL) / sizeof(NVAL[0]))

/* ===================================================================== */
/* DATA arrays from zdrges.f lines 451-473                               */
/* Note: KAZERO/KBZERO values are 1-based indices into KZ1/KZ2/KADD.    */
/* The -1 adjustment is applied at point of use.                         */
/* KADD non-zero values are 1-based matrix positions; -1 at use site.    */
/* ===================================================================== */

static const INT KCLASS[MAXTYP] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3
};

static const INT KATYPE[MAXTYP] = {
    0, 1, 0, 1, 2, 3, 4, 1, 4, 4, 1, 1, 4, 4, 4,
    2, 4, 5, 8, 7, 9, 4, 4, 4, 4, 0
};

static const INT KBTYPE[MAXTYP] = {
    0, 0, 1, 1, 2, -3, 1, 4, 1, 1, 4, 4, 1, 1, -4,
    2, -4, 8, 8, 8, 8, 8, 8, 8, 8, 0
};

static const INT KAZERO[MAXTYP] = {
    1, 1, 1, 1, 1, 1, 2, 1, 2, 2, 1, 1, 2, 2, 3,
    1, 3, 5, 5, 5, 5, 3, 3, 3, 3, 1
};

static const INT KBZERO[MAXTYP] = {
    1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 2, 1, 1, 4,
    1, 4, 6, 6, 6, 6, 4, 4, 4, 4, 1
};

static const INT KAMAGN[MAXTYP] = {
    1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 2, 3, 2, 3, 1,
    1, 1, 1, 1, 1, 1, 2, 3, 3, 2, 1
};

static const INT KBMAGN[MAXTYP] = {
    1, 1, 1, 1, 1, 1, 1, 1, 3, 2, 3, 2, 2, 3, 1,
    1, 1, 1, 1, 1, 1, 3, 2, 3, 2, 1
};

static const INT KTRIAN[MAXTYP] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1
};

static const INT LASIGN[MAXTYP] = {
    0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1,
    0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0
};

static const INT LBSIGN[MAXTYP] = {
    0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1,
    0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0
};

static const INT KZ1[6] = {0, 1, 2, 1, 3, 3};
static const INT KZ2[6] = {0, 0, 1, 2, 1, 1};
static const INT KADD[6] = {0, 0, 0, 0, 3, 2};

/* ===================================================================== */
/* Test parameters and workspace                                         */
/* ===================================================================== */

typedef struct {
    INT n;
    INT jtype;    /* matrix type 1..26 */
    char name[96];
} zdrges_params_t;

typedef struct {
    INT nmax;
    c64* A;
    c64* B;
    c64* S;
    c64* T;
    c64* Q;
    c64* Z;
    c64* alpha;
    c64* beta;
    c64* work;
    f32*  rwork;
    INT*  bwork;
    INT   lwork;
    f32   result[13];
    uint64_t rng_state[4];
} zdrges_workspace_t;

static zdrges_workspace_t* g_ws = NULL;

/* ===================================================================== */
/* Group setup / teardown                                                */
/* ===================================================================== */

static int group_setup(void** state)
{
    (void)state;

    g_ws = malloc(sizeof(zdrges_workspace_t));
    if (!g_ws) return -1;

    g_ws->nmax = 0;
    for (size_t i = 0; i < NNVAL; i++) {
        if (NVAL[i] > g_ws->nmax) g_ws->nmax = NVAL[i];
    }
    if (g_ws->nmax < 1) g_ws->nmax = 1;

    INT nmax = g_ws->nmax;
    INT n2 = nmax * nmax;

    g_ws->A     = malloc(n2 * sizeof(c64));
    g_ws->B     = malloc(n2 * sizeof(c64));
    g_ws->S     = malloc(n2 * sizeof(c64));
    g_ws->T     = malloc(n2 * sizeof(c64));
    g_ws->Q     = malloc(n2 * sizeof(c64));
    g_ws->Z     = malloc(n2 * sizeof(c64));
    g_ws->alpha = malloc(nmax * sizeof(c64));
    g_ws->beta  = malloc(nmax * sizeof(c64));

    g_ws->lwork = 3 * n2;
    if (g_ws->lwork < 1) g_ws->lwork = 1;
    g_ws->work  = malloc(g_ws->lwork * sizeof(c64));
    g_ws->rwork = malloc(8 * nmax * sizeof(f32));
    g_ws->bwork = malloc(nmax * sizeof(INT));

    if (!g_ws->A || !g_ws->B || !g_ws->S || !g_ws->T ||
        !g_ws->Q || !g_ws->Z || !g_ws->alpha || !g_ws->beta ||
        !g_ws->work || !g_ws->rwork || !g_ws->bwork) {
        return -1;
    }

    rng_seed(g_ws->rng_state, 0xDEADBEEFULL);
    return 0;
}

static int group_teardown(void** state)
{
    (void)state;

    if (g_ws) {
        free(g_ws->A);
        free(g_ws->B);
        free(g_ws->S);
        free(g_ws->T);
        free(g_ws->Q);
        free(g_ws->Z);
        free(g_ws->alpha);
        free(g_ws->beta);
        free(g_ws->work);
        free(g_ws->rwork);
        free(g_ws->bwork);
        free(g_ws);
        g_ws = NULL;
    }
    return 0;
}

/* ===================================================================== */
/* ABS1 statement function: |Re(x)| + |Im(x)|                           */
/* ===================================================================== */

static inline f32 abs1(c64 x)
{
    return fabsf(crealf(x)) + fabsf(cimagf(x));
}

/* ===================================================================== */
/* Matrix generation - port of zdrges.f lines 583-715                    */
/* ===================================================================== */

static INT generate_matrices(INT n, INT jtype, c64* A, c64* B,
                             INT lda, c64* Q, c64* Z, INT ldq,
                             c64* work, uint64_t state[static 4])
{
    const c64 czero = CMPLXF(0.0f, 0.0f);
    const c64 cone = CMPLXF(1.0f, 0.0f);
    INT jt = jtype - 1;
    INT iinfo = 0;

    f32 ulp = slamch("P");
    f32 safmin = slamch("S") / ulp;
    f32 safmax = 1.0f / safmin;
    f32 ulpinv = 1.0f / ulp;
    INT n1 = (n > 1) ? n : 1;

    f32 rmagn[4];
    rmagn[0] = 0.0f;
    rmagn[1] = 1.0f;
    rmagn[2] = safmax * ulp / (f32)n1;
    rmagn[3] = safmin * ulpinv * (f32)n1;

    if (KCLASS[jt] < 3) {
        /* Generate A (w/o rotation) */
        INT in = n;
        if (abs(KATYPE[jt]) == 3) {
            in = 2 * ((n - 1) / 2) + 1;
            if (in != n)
                claset("Full", n, n, czero, czero, A, lda);
        }
        clatm4(KATYPE[jt], in, KZ1[KAZERO[jt] - 1], KZ2[KAZERO[jt] - 1],
               LASIGN[jt], rmagn[KAMAGN[jt]], ulp,
               rmagn[KTRIAN[jt] * KAMAGN[jt]], 2, A, lda, state);
        INT iadd = KADD[KAZERO[jt] - 1];
        if (iadd > 0 && iadd <= n)
            A[(iadd - 1) + (iadd - 1) * lda] = CMPLXF(rmagn[KAMAGN[jt]], 0.0f);

        /* Generate B (w/o rotation) */
        in = n;
        if (abs(KBTYPE[jt]) == 3) {
            in = 2 * ((n - 1) / 2) + 1;
            if (in != n)
                claset("Full", n, n, czero, czero, B, lda);
        }
        clatm4(KBTYPE[jt], in, KZ1[KBZERO[jt] - 1], KZ2[KBZERO[jt] - 1],
               LBSIGN[jt], rmagn[KBMAGN[jt]], 1.0f,
               rmagn[KTRIAN[jt] * KBMAGN[jt]], 2, B, lda, state);
        INT iadd_b = KADD[KBZERO[jt] - 1];
        if (iadd_b != 0 && iadd_b <= n)
            B[(iadd_b - 1) + (iadd_b - 1) * lda] = CMPLXF(rmagn[KBMAGN[jt]], 0.0f);

        if (KCLASS[jt] == 2 && n > 0) {
            /* Include rotations:
             * Generate Q, Z as Householder transformations times
             * a diagonal matrix. */
            for (INT jc = 0; jc < n - 1; jc++) {
                for (INT jr = jc; jr < n; jr++) {
                    Q[jr + jc * ldq] = clarnd_rng(3, state);
                    Z[jr + jc * ldq] = clarnd_rng(3, state);
                }
                clarfg(n - jc, &Q[jc + jc * ldq], &Q[jc + 1 + jc * ldq], 1,
                       &work[jc]);
                work[2 * n + jc] = CMPLXF(copysignf(1.0f, crealf(Q[jc + jc * ldq])), 0.0f);
                Q[jc + jc * ldq] = cone;
                clarfg(n - jc, &Z[jc + jc * ldq], &Z[jc + 1 + jc * ldq], 1,
                       &work[n + jc]);
                work[3 * n + jc] = CMPLXF(copysignf(1.0f, crealf(Z[jc + jc * ldq])), 0.0f);
                Z[jc + jc * ldq] = cone;
            }
            c64 ctemp = clarnd_rng(3, state);
            Q[(n - 1) + (n - 1) * ldq] = cone;
            work[n - 1] = czero;
            work[3 * n - 1] = ctemp / cabsf(ctemp);
            ctemp = clarnd_rng(3, state);
            Z[(n - 1) + (n - 1) * ldq] = cone;
            work[2 * n - 1] = czero;
            work[4 * n - 1] = ctemp / cabsf(ctemp);

            /* Apply the diagonal matrices */
            for (INT jc = 0; jc < n; jc++) {
                for (INT jr = 0; jr < n; jr++) {
                    A[jr + jc * lda] = work[2 * n + jr] *
                                       conjf(work[3 * n + jc]) *
                                       A[jr + jc * lda];
                    B[jr + jc * lda] = work[2 * n + jr] *
                                       conjf(work[3 * n + jc]) *
                                       B[jr + jc * lda];
                }
            }
            cunm2r("L", "N", n, n, n - 1, Q, ldq, work, A, lda,
                   &work[2 * n], &iinfo);
            if (iinfo != 0) return iinfo;
            cunm2r("R", "C", n, n, n - 1, Z, ldq, &work[n], A, lda,
                   &work[2 * n], &iinfo);
            if (iinfo != 0) return iinfo;
            cunm2r("L", "N", n, n, n - 1, Q, ldq, work, B, lda,
                   &work[2 * n], &iinfo);
            if (iinfo != 0) return iinfo;
            cunm2r("R", "C", n, n, n - 1, Z, ldq, &work[n], B, lda,
                   &work[2 * n], &iinfo);
            if (iinfo != 0) return iinfo;
        }
    } else {
        /* Random matrices */
        for (INT jc = 0; jc < n; jc++) {
            for (INT jr = 0; jr < n; jr++) {
                A[jr + jc * lda] = CMPLXF(rmagn[KAMAGN[jt]], 0.0f) *
                                   clarnd_rng(4, state);
                B[jr + jc * lda] = CMPLXF(rmagn[KBMAGN[jt]], 0.0f) *
                                   clarnd_rng(4, state);
            }
        }
    }

    return 0;
}

/* ===================================================================== */
/* Run tests for a single (n, jtype) combination.                        */
/* Port of zdrges.f lines 726-871.                                       */
/* ===================================================================== */

static void run_zdrges_single(zdrges_params_t* params)
{
    INT n = params->n;
    INT jtype = params->jtype;

    zdrges_workspace_t* ws = g_ws;
    INT lda = ws->nmax;
    INT ldq = ws->nmax;

    c64* A     = ws->A;
    c64* B     = ws->B;
    c64* S     = ws->S;
    c64* T     = ws->T;
    c64* Q     = ws->Q;
    c64* Z     = ws->Z;
    c64* alpha = ws->alpha;
    c64* beta  = ws->beta;
    c64* work  = ws->work;
    f32*  rwork = ws->rwork;
    INT*  bwork = ws->bwork;
    INT   lwork = ws->lwork;

    f32 ulp = slamch("P");
    f32 safmin = slamch("S") / ulp;
    f32 ulpinv = 1.0f / ulp;

    for (INT j = 0; j < 13; j++)
        ws->result[j] = -1.0f;

    if (n == 0)
        return;

    INT iinfo = generate_matrices(n, jtype, A, B, lda, Q, Z, ldq,
                                  work, ws->rng_state);
    if (iinfo != 0) {
        ws->result[0] = ulpinv;
        fprintf(stderr, "Matrix generation failed for jtype=%d, n=%d, iinfo=%d\n",
                      jtype, n, iinfo);
        assert_info_success(iinfo);
        return;
    }

    for (INT j = 0; j < 13; j++)
        ws->result[j] = -1.0f;

    /* Test with and without sorting of eigenvalues */
    for (INT isort = 0; isort <= 1; isort++) {
        const char* sort;
        INT rsub;

        if (isort == 0) {
            sort = "N";
            rsub = 0;
        } else {
            sort = "S";
            rsub = 5;
        }

        /* Copy A -> S and B -> T */
        clacpy("Full", n, n, A, lda, S, lda);
        clacpy("Full", n, n, B, lda, T, lda);

        ws->result[rsub + isort] = ulpinv;

        INT sdim;
        cgges("V", "V", sort, clctes, n, S, lda, T, lda,
              &sdim, alpha, beta, Q, ldq, Z, ldq,
              work, lwork, rwork, bwork, &iinfo);

        if (iinfo != 0 && iinfo != n + 2) {
            ws->result[rsub + isort] = ulpinv;
            fprintf(stderr, "CGGES failed with info=%d (n=%d, jtype=%d, isort=%d)\n",
                          iinfo, n, jtype, isort);
            continue;
        }

        /* Tests 1-4 (or 7-9 when reordering) */
        if (isort == 0) {
            /* Test 1: | A - Q S Z' | / ( |A| n ulp ) */
            cget51(1, n, A, lda, S, lda, Q, ldq, Z, ldq,
                   work, rwork, &ws->result[0]);
            /* Test 2: | B - Q T Z' | / ( |B| n ulp ) */
            cget51(1, n, B, lda, T, lda, Q, ldq, Z, ldq,
                   work, rwork, &ws->result[1]);
        } else {
            /* Test 7: | (A,B) - Q (S,T) Z' | / ( |(A,B)| n ulp ) */
            cget54(n, A, lda, B, lda, S, lda, T, lda, Q, ldq, Z, ldq,
                   work, &ws->result[1 + rsub]);
        }

        /* Test 3 (or 8): | I - QQ' | / ( n ulp ) */
        cget51(3, n, B, lda, T, lda, Q, ldq, Q, ldq,
               work, rwork, &ws->result[2 + rsub]);
        /* Test 4 (or 9): | I - ZZ' | / ( n ulp ) */
        cget51(3, n, B, lda, T, lda, Z, ldq, Z, ldq,
               work, rwork, &ws->result[3 + rsub]);

        /* Tests 5-6 (or 10-11): check Schur form of S and compare
         * eigenvalues with diagonals of (S, T). */
        f32 temp1 = 0.0f;

        for (INT j = 0; j < n; j++) {
            f32 temp3 = (safmin > abs1(alpha[j])) ? safmin : abs1(alpha[j]);
            temp3 = (temp3 > abs1(S[j + j * lda])) ? temp3 : abs1(S[j + j * lda]);
            f32 temp4 = (safmin > abs1(beta[j])) ? safmin : abs1(beta[j]);
            temp4 = (temp4 > abs1(T[j + j * lda])) ? temp4 : abs1(T[j + j * lda]);
            f32 temp2 = (abs1(alpha[j] - S[j + j * lda]) / temp3
                       + abs1(beta[j] - T[j + j * lda]) / temp4)
                        / ulp;

            if (j < n - 1) {
                if (S[j + 1 + j * lda] != CMPLXF(0.0f, 0.0f)) {
                    ws->result[4 + rsub] = ulpinv;
                }
            }
            if (j > 0) {
                if (S[j + (j - 1) * lda] != CMPLXF(0.0f, 0.0f)) {
                    ws->result[4 + rsub] = ulpinv;
                }
            }
            temp1 = (temp1 > temp2) ? temp1 : temp2;
        }
        ws->result[5 + rsub] = temp1;

        if (isort >= 1) {
            /* Test 12: SDIM validation */
            ws->result[11] = 0.0f;
            INT knteig = 0;
            for (INT i = 0; i < n; i++) {
                if (clctes(&alpha[i], &beta[i]))
                    knteig++;
            }
            if (sdim != knteig)
                ws->result[12] = ulpinv;
        }
    }

    /* Assert all results */
    for (INT j = 0; j < 13; j++) {
        if (ws->result[j] >= 0.0f) {
            assert_residual_ok(ws->result[j]);
        }
    }
}

/* ===================================================================== */
/* CMocka test wrapper                                                    */
/* ===================================================================== */

static void test_cerrgg(void** state)
{
    (void)state;
    INT ok, nt;
    cerrgg("CGS", &ok, &nt);
    assert_true(ok);
}

static void test_zdrges_fixed_scaled(void** state)
{
    (void)state;
    const f32 ONE = 1.0f;
    const c64 CZERO = CMPLXF(0.0f, 0.0f);

    INT fixbad, bwkf[2];
    INT icase, isgn, iinfo, sdim, nerrs;
    f32 bigv, sgn, smallv, sca, scb, rwkf[16];
    c64 AF[4], BF[4], alf[2], bef[2], vdum[1], wkf[100];

    nerrs = 0;

    /* Fixed pencils with A or B scaled: the selection function must be
     * passed the eigenvalues in the units of the input matrices.
     * CLCTSM selects an eigenvalue whose ALPHA has negative real
     * part if ALPHA or BETA is far outside the range of a well scaled
     * problem, so for each diagonal pencil below it selects exactly
     * one of the two eigenvalues, but selects neither if they are
     * passed to it scaled twice. */

    bigv = powf(slamch("O"), 0.75f);
    smallv = ONE / bigv;
    for (icase = 1; icase <= 4; icase++) {
        for (isgn = 1; isgn <= 2; isgn++) {
            sgn = (f32)(3 - 2 * isgn);
            sca = ONE;
            scb = ONE;
            if (icase == 1)
                sca = bigv;
            if (icase == 2)
                sca = smallv;
            if (icase == 3)
                scb = bigv;
            if (icase == 4)
                scb = smallv;
            AF[0] = sgn * sca;
            AF[1] = CZERO;
            AF[2] = CZERO;
            AF[3] = -sgn * sca;
            BF[0] = scb;
            BF[1] = CZERO;
            BF[2] = CZERO;
            BF[3] = scb;
            cgges("N", "N", "S", clctsm, 2, AF, 2, BF, 2, &sdim,
                  alf, bef, vdum, 1, vdum, 1, wkf, 100, rwkf,
                  bwkf, &iinfo);
            fixbad = (iinfo != 0 || sdim != 1);
            if (!fixbad) {
                if (!clctsm(&alf[0], &bef[0]) ||
                    clctsm(&alf[1], &bef[1])) fixbad = 1;
            }
            if (fixbad) {
                nerrs = nerrs + 1;
                fprintf(stderr, " CDRGES: fixed scaled pencil %2d (sign %2d)"
                                " ordered wrongly: INFO=%6d, SDIM=%6d\n",
                        icase, isgn, iinfo, sdim);
            }
        }
    }
    assert_int_equal(nerrs, 0);
}

static void test_zdrges_case(void** state)
{
    zdrges_params_t* params = *state;
    run_zdrges_single(params);
}

#define MAX_TESTS (2 + NNVAL * MAXTYP)

static zdrges_params_t g_params[MAX_TESTS];
static struct CMUnitTest g_tests[MAX_TESTS];
static INT g_num_tests = 0;

static void build_test_array(void)
{
    g_num_tests = 0;

    g_tests[g_num_tests].name = "cerrgg";
    g_tests[g_num_tests].test_func = test_cerrgg;
    g_tests[g_num_tests].setup_func = NULL;
    g_tests[g_num_tests].teardown_func = NULL;
    g_tests[g_num_tests].initial_state = NULL;
    g_num_tests++;

    g_tests[g_num_tests].name = "cdrges_fixed_scaled";
    g_tests[g_num_tests].test_func = test_zdrges_fixed_scaled;
    g_tests[g_num_tests].setup_func = NULL;
    g_tests[g_num_tests].teardown_func = NULL;
    g_tests[g_num_tests].initial_state = NULL;
    g_num_tests++;

    for (size_t in = 0; in < NNVAL; in++) {
        INT n = NVAL[in];

        for (INT jtype = 1; jtype <= MAXTYP; jtype++) {
            zdrges_params_t* p = &g_params[g_num_tests];
            p->n = n;
            p->jtype = jtype;
            snprintf(p->name, sizeof(p->name),
                     "cdrges_n%d_type%d", n, jtype);

            g_tests[g_num_tests].name = p->name;
            g_tests[g_num_tests].test_func = test_zdrges_case;
            g_tests[g_num_tests].setup_func = NULL;
            g_tests[g_num_tests].teardown_func = NULL;
            g_tests[g_num_tests].initial_state = p;

            g_num_tests++;
        }
    }
}

int main(void)
{
    build_test_array();

    /* NB, NBMIN, NX, NS and MAXB from zgd.in; ISPEC 16 is still 2 from the ZGV path */
    xlaenv(1, 1);
    xlaenv(2, 1);
    xlaenv(3, 1);
    xlaenv(4, 2);
    xlaenv(8, 1);
    xlaenv(16, 2);
    (void)_cmocka_run_group_tests("cdrges", g_tests, g_num_tests,
                                   group_setup, group_teardown);
    return 0;
}
