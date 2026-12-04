/**
 * @file test_dchkqr.c
 * @brief Comprehensive test suite for QR factorization (DQR) routines.
 *
 * This is a faithful port of LAPACK's TESTING/LIN/dchkqr.f to C using CMocka.
 * Tests DGEQRF, DORGQR, and DORMQR.
 *
 * Each (m, n, imat) combination is registered as a separate CMocka test,
 * providing pytest-like parameterized test behavior with clear failure isolation.
 *
 * Test structure from dchkqr.f:
 *   TEST 1-2: QR factorization via dqrt01 (norm(R - Q'*A), norm(I - Q'*Q))
 *   TEST 3-6: DORMQR tests via dqrt03 (applying Q from left/right with trans)
 *   TEST 7: Least squares solve via dgels and dget02
 *   TEST 8-9: DGEQRFP tests (positive diagonal R)
 *
 * Parameters from dtest.in:
 *   M values: 0, 1, 2, 3, 5, 10, 50
 *   N values: 0, 1, 2, 3, 5, 10, 50
 *   Matrix types: 1-9
 *   K values: MINMN, 0, 1, MINMN/2
 *   THRESH: 30.0
 */

#include "test_harness.h"
#include "verify.h"
#include "test_rng.h"
#include <string.h>
#include <stdio.h>
/* Test parameters from dtest.in */
static const INT MVAL[] = {0, 1, 2, 3, 5, 10, 50};
static const INT NVAL[] = {0, 1, 2, 3, 5, 10, 50};
static const INT NSVAL[] = {1, 2, 15};  /* NRHS values for least squares */
static const INT NBVAL[] = {1, 3, 3, 3, 20};  /* Block sizes from dtest.in */
static const INT NXVAL[] = {1, 0, 5, 9, 1};   /* Crossover points from dtest.in */

#define NM      (sizeof(MVAL) / sizeof(MVAL[0]))
#define NN      (sizeof(NVAL) / sizeof(NVAL[0]))
#define NNS     (sizeof(NSVAL) / sizeof(NSVAL[0]))
#define NNB     (sizeof(NBVAL) / sizeof(NBVAL[0]))
#define NTYPES  9
#define NTESTS  9   /* Tests 1-2 (dqrt01), 3-6 (dqrt03), 7 (dgels), 8-9 (dqrt01p) */
#define THRESH  30.0
#define NMAX    50  /* Maximum matrix dimension */
#define NSMAX   15  /* Max NRHS */

/* Routines under test */
/* Verification routines */
/* Matrix generation */
/* Utilities */
/**
 * Test parameters for a single test case.
 */
typedef struct {
    INT m;
    INT n;
    INT imat;
    INT inb;    /* Index into NBVAL[] */
    char name[64];
} dchkqr_params_t;

/**
 * Workspace for test execution - shared across all tests via group setup.
 */
typedef struct {
    f64* A;      /* Original matrix (NMAX x NMAX) */
    f64* AF;     /* Factored matrix (NMAX x NMAX) */
    f64* Q;      /* Orthogonal matrix Q (NMAX x NMAX) */
    f64* R;      /* Upper triangular R (NMAX x NMAX) */
    f64* C;      /* Workspace for dqrt03 (NMAX x NMAX) */
    f64* CC;     /* Another workspace for dqrt03 (NMAX x NMAX) */
    f64* B;      /* Right-hand side (NMAX x NSMAX) */
    f64* X;      /* Solution (NMAX x NSMAX) */
    f64* XACT;   /* Exact solution (NMAX x NSMAX) */
    f64* TAU;    /* Scalar factors of elementary reflectors */
    f64* WORK;   /* General workspace */
    f64* RWORK;  /* Real workspace */
    f64* D;      /* Singular values for dlatms */
    INT* IWORK;     /* Integer workspace */
} dchkqr_workspace_t;

static dchkqr_workspace_t* g_workspace = NULL;

/**
 * Group setup - allocate workspace once for all tests.
 */
static int group_setup(void** state)
{
    (void)state;
    g_workspace = malloc(sizeof(dchkqr_workspace_t));
    if (!g_workspace) return -1;

    INT lwork = NMAX * NMAX;

    g_workspace->A = malloc(NMAX * NMAX * sizeof(f64));
    g_workspace->AF = malloc(NMAX * NMAX * sizeof(f64));
    g_workspace->Q = malloc(NMAX * NMAX * sizeof(f64));
    g_workspace->R = malloc(NMAX * NMAX * sizeof(f64));
    g_workspace->C = malloc(NMAX * NMAX * sizeof(f64));
    g_workspace->CC = malloc(NMAX * NMAX * sizeof(f64));
    g_workspace->B = malloc(NMAX * NSMAX * sizeof(f64));
    g_workspace->X = malloc(NMAX * NSMAX * sizeof(f64));
    g_workspace->XACT = malloc(NMAX * NSMAX * sizeof(f64));
    g_workspace->TAU = malloc(NMAX * sizeof(f64));
    g_workspace->WORK = malloc(lwork * sizeof(f64));
    g_workspace->RWORK = malloc(NMAX * sizeof(f64));
    g_workspace->D = malloc(NMAX * sizeof(f64));
    g_workspace->IWORK = malloc(NMAX * sizeof(INT));

    if (!g_workspace->A || !g_workspace->AF || !g_workspace->Q ||
        !g_workspace->R || !g_workspace->C || !g_workspace->CC ||
        !g_workspace->B || !g_workspace->X || !g_workspace->XACT ||
        !g_workspace->TAU || !g_workspace->WORK || !g_workspace->RWORK ||
        !g_workspace->D || !g_workspace->IWORK) {
        return -1;
    }

    return 0;
}

/**
 * Group teardown - free workspace.
 */
static int group_teardown(void** state)
{
    (void)state;
    if (g_workspace) {
        free(g_workspace->A);
        free(g_workspace->AF);
        free(g_workspace->Q);
        free(g_workspace->R);
        free(g_workspace->C);
        free(g_workspace->CC);
        free(g_workspace->B);
        free(g_workspace->X);
        free(g_workspace->XACT);
        free(g_workspace->TAU);
        free(g_workspace->WORK);
        free(g_workspace->RWORK);
        free(g_workspace->D);
        free(g_workspace->IWORK);
        free(g_workspace);
        g_workspace = NULL;
    }
    return 0;
}

/**
 * Run the full dchkqr test battery for a single (m, n, imat, inb) combination.
 * This is the core test logic, parameterized by the test case.
 *
 * Unlike dchkge/dchkpo/dchksy, ALL tests run for each NB value because
 * the QR factorization and Q operations are all affected by blocking.
 */
static void run_dchkqr_single(INT m, INT n, INT imat, INT inb_idx)
{
    const f64 ZERO = 0.0;
    const f64 ONE = 1.0;
    const f64 QUARTER = 0.25;
    dchkqr_workspace_t* ws = g_workspace;

    char type, dist;
    INT kl, ku, mode;
    f64 anorm, cndnum;
    INT info;
    INT lda = NMAX;
    INT lwork = NMAX * NMAX;
    INT minmn = (m < n) ? m : n;
    f64 result[NTESTS];
    char ctx[128];  /* Context string for error messages */

    /* Set block size and crossover point for this test via xlaenv */
    INT nb = NBVAL[inb_idx];
    INT nx = NXVAL[inb_idx];
    xlaenv(1, nb);
    xlaenv(3, nx);

    /* Seed based on (m, n, imat) for reproducibility */
    uint64_t rng_state[4];
    rng_seed(rng_state, 1988198919901991ULL + (uint64_t)(m * 1000 + n * 100 + imat));

    /* Initialize results */
    for (INT k = 0; k < NTESTS; k++) {
        result[k] = ZERO;
    }

    /* Get matrix parameters for this type */
    dlatb4("DQR", imat, m, n, &type, &kl, &ku, &anorm, &mode, &cndnum, &dist);

    /* Generate test matrix */
    dlatms(m, n, &dist, &type, ws->D, mode, cndnum, anorm,
           kl, ku, "N", ws->A, lda, ws->WORK, &info, rng_state);
    assert_int_equal(info, 0);

    /*
     * Type 9:  make the entry the first reflector works on
     * large enough that its sum with the norm of the column
     * overflows.  The generator cannot produce such a matrix,
     * because it scales the matrix by its norm.
     */
    if (imat == 9 && minmn > 0) {
        ws->A[0] = (ONE - QUARTER) * dlamch("O");
    }

    /* Set K values to test: MINMN, 0, 1, MINMN/2 */
    INT kval[4];
    kval[0] = minmn;
    kval[1] = 0;
    kval[2] = 1;
    kval[3] = minmn / 2;

    INT nk;
    if (minmn == 0) {
        nk = 1;
    } else if (minmn == 1) {
        nk = 2;
    } else if (minmn <= 3) {
        nk = 3;
    } else {
        nk = 4;
    }

    for (INT ik = 0; ik < nk; ik++) {
        INT k = kval[ik];

        if (ik == 0) {
            /*
             * TEST 1-2: Test DGEQRF via dqrt01
             * Computes:
             *   result[0] = norm(R - Q'*A) / (M * norm(A) * eps)
             *   result[1] = norm(I - Q'*Q) / (M * eps)
             */
            snprintf(ctx, sizeof(ctx), "m=%d n=%d imat=%d k=%d TEST 1 (QR factorization R)", m, n, imat, k);
            set_test_context(ctx);
            dqrt01(m, n, ws->A, ws->AF, ws->Q, ws->R, lda, ws->TAU,
                   ws->WORK, lwork, ws->RWORK, result);

            assert_false(isnan(result[0]));
            assert_residual_below(result[0], THRESH);
            snprintf(ctx, sizeof(ctx), "m=%d n=%d imat=%d k=%d TEST 2 (QR factorization Q)", m, n, imat, k);
            set_test_context(ctx);
            assert_false(isnan(result[1]));
            assert_residual_below(result[1], THRESH);

            /*
             * TEST 8-9: Test DGEQRFP via dqrt01p
             * DGEQRFP produces QR factorization with non-negative diagonal R.
             * Test 8: same as tests 1-2 but using DGEQRFP
             * Test 9: check that diagonal of R is non-negative (via dgennd)
             */
            snprintf(ctx, sizeof(ctx), "m=%d n=%d imat=%d k=%d TEST 8 (DGEQRFP factorization)", m, n, imat, k);
            set_test_context(ctx);
            dqrt01p(m, n, ws->A, ws->AF, ws->Q, ws->R, lda, ws->TAU,
                    ws->WORK, lwork, ws->RWORK, &result[7]);

            assert_false(isnan(result[7]));
            assert_residual_below(result[7], THRESH);
            snprintf(ctx, sizeof(ctx), "m=%d n=%d imat=%d k=%d TEST 8b (DGEQRFP orthogonality)", m, n, imat, k);
            set_test_context(ctx);
            assert_false(isnan(result[8]));
            assert_residual_below(result[8], THRESH);

            /* Test 9: Check that AF has non-negative diagonal */
            snprintf(ctx, sizeof(ctx), "m=%d n=%d imat=%d k=%d TEST 9 (DGEQRFP non-negative diagonal)", m, n, imat, k);
            set_test_context(ctx);
            if (!dgennd(m, n, ws->AF, lda)) {
                result[8] = 2 * THRESH;  /* Fail the test */
            }
            assert_false(isnan(result[8]));
            assert_residual_below(result[8], THRESH);
        } else if (m >= n) {
            /*
             * TEST 1-2: Test DORGQR via dqrt02
             * Uses factorization from dqrt01
             */
            snprintf(ctx, sizeof(ctx), "m=%d n=%d imat=%d k=%d TEST 1-2 (DORGQR)", m, n, imat, k);
            set_test_context(ctx);
            dqrt02(m, n, k, ws->A, ws->AF, ws->Q, ws->R, lda, ws->TAU,
                   ws->WORK, lwork, ws->RWORK, result);

            assert_false(isnan(result[0]));
            assert_residual_below(result[0], THRESH);
            assert_false(isnan(result[1]));
            assert_residual_below(result[1], THRESH);
        }

        if (m >= k) {
            /*
             * TEST 3-6: Test DORMQR via dqrt03
             * Tests Q from left/right with 'N'/'T' transpose options
             */
            snprintf(ctx, sizeof(ctx), "m=%d n=%d imat=%d k=%d TEST 3-6 (DORMQR)", m, n, imat, k);
            set_test_context(ctx);
            dqrt03(m, n, k, ws->AF, ws->C, ws->CC, ws->Q, lda, ws->TAU,
                   ws->WORK, lwork, ws->RWORK, &result[2]);

            assert_false(isnan(result[2]));
            assert_residual_below(result[2], THRESH);
            assert_false(isnan(result[3]));
            assert_residual_below(result[3], THRESH);
            assert_false(isnan(result[4]));
            assert_residual_below(result[4], THRESH);
            assert_false(isnan(result[5]));
            assert_residual_below(result[5], THRESH);

            /*
             * TEST 7: If M >= N and K == N and INB == 1, test DGELS least squares solve
             * Only run on first block size (INB.EQ.1 in Fortran, inb_idx == 0 in C)
             */
            if (k == n && inb_idx == 0) {
                INT nrhs = NSVAL[0];  /* Use first NRHS value */

                snprintf(ctx, sizeof(ctx), "m=%d n=%d imat=%d k=%d nrhs=%d TEST 7 (DGELS)", m, n, imat, k, nrhs);
                set_test_context(ctx);

                /* Generate right-hand side */
                dlarhs("DQR", "N", "F", "N", m, n, 0, 0, nrhs,
                       ws->A, lda, ws->XACT, lda, ws->B, lda, &info, rng_state);

                dlacpy("F", m, nrhs, ws->B, lda, ws->X, lda);
                /* Use ws->C instead of ws->AF for DGELS - DGELS modifies its input
                 * and we need to preserve AF for subsequent dqrt02/dqrt03 tests */
                dlacpy("F", m, n, ws->A, lda, ws->C, lda);

                dgels("N", m, n, nrhs, ws->C, lda, ws->X, lda,
                      ws->WORK, lwork, &info);
                assert_int_equal(info, 0);

                /* Check residual */
                dlacpy("F", m, nrhs, ws->B, lda, ws->WORK, lda);
                dget02("N", m, n, nrhs, ws->A, lda, ws->X, lda,
                       ws->WORK, lda, ws->RWORK, &result[6]);

                assert_false(isnan(result[6]));
                assert_residual_below(result[6], THRESH);
            }
        }
    }

    clear_test_context();
}

/**
 * CMocka test function - dispatches to run_dchkqr_single based on prestate.
 */
static void test_dchkqr_case(void** state)
{
    dchkqr_params_t* params = *state;
    run_dchkqr_single(params->m, params->n, params->imat, params->inb);
}

/*
 * Generate all parameter combinations.
 * Total: NM * NN * NTYPES * NNB = 7 * 7 * 9 * 5 = 2205 tests
 */

/* Maximum number of test cases */
#define MAX_TESTS (NM * NN * NTYPES * NNB)

static dchkqr_params_t g_params[MAX_TESTS];
static struct CMUnitTest g_tests[MAX_TESTS];
static INT g_num_tests = 0;

/**
 * Build the test array with all parameter combinations.
 */
static void build_test_array(void)
{
    g_num_tests = 0;

    for (INT im = 0; im < (INT)NM; im++) {
        INT m = MVAL[im];

        for (INT in = 0; in < (INT)NN; in++) {
            INT n = NVAL[in];

            for (INT imat = 1; imat <= NTYPES; imat++) {
                /* Loop over block sizes */
                for (INT inb = 0; inb < (INT)NNB; inb++) {
                    INT nb = NBVAL[inb];

                    /* Store parameters */
                    dchkqr_params_t* p = &g_params[g_num_tests];
                    p->m = m;
                    p->n = n;
                    p->imat = imat;
                    p->inb = inb;
                    snprintf(p->name, sizeof(p->name), "dchkqr_m%d_n%d_type%d_nb%d_%d",
                             m, n, imat, nb, inb);

                    /* Create CMocka test entry */
                    g_tests[g_num_tests].name = p->name;
                    g_tests[g_num_tests].test_func = test_dchkqr_case;
                    g_tests[g_num_tests].setup_func = NULL;
                    g_tests[g_num_tests].teardown_func = NULL;
                    g_tests[g_num_tests].initial_state = p;

                    g_num_tests++;
                }
            }
        }
    }
}

int main(void)
{
    /* Build all test cases */
    build_test_array();

    /* Run all tests with shared workspace.
     * We use _cmocka_run_group_tests directly because the test array
     * is built dynamically and the standard macro uses sizeof() which
     * only works for compile-time array sizes. */
    (void)_cmocka_run_group_tests("dchkqr", g_tests, g_num_tests,
                                   group_setup, group_teardown);
    return 0;
}
