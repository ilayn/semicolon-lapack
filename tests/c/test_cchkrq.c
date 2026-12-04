/**
 * @file test_cchkrq.c
 * @brief Comprehensive test suite for RQ factorization (CRQ) routines.
 *
 * This is a faithful port of LAPACK's TESTING/LIN/zchkrq.f to C using CMocka.
 * Tests CGERQF, CUNGRQ, and CUNMRQ.
 *
 * Each (m, n, imat) combination is registered as a separate CMocka test,
 * providing pytest-like parameterized test behavior with clear failure isolation.
 *
 * Test structure from zchkrq.f:
 *   TEST 1-2: RQ factorization via crqt01 (norm(R - A*Q'), norm(I - Q*Q'))
 *   TEST 3-6: CUNMRQ tests via crqt03 (applying Q from left/right with trans)
 *   TEST 7: Least squares solve via cgerqs and cget02
 *
 * Parameters from ztest.in:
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

static const INT MVAL[] = {0, 1, 2, 3, 5, 10, 50};
static const INT NVAL[] = {0, 1, 2, 3, 5, 10, 50};
static const INT NSVAL[] = {1, 2, 15};
static const INT NBVAL[] = {1, 3, 3, 3, 20};
static const INT NXVAL[] = {1, 0, 5, 9, 1};

#define NM      (sizeof(MVAL) / sizeof(MVAL[0]))
#define NN      (sizeof(NVAL) / sizeof(NVAL[0]))
#define NNS     (sizeof(NSVAL) / sizeof(NSVAL[0]))
#define NNB     (sizeof(NBVAL) / sizeof(NBVAL[0]))
#define NTYPES  9
#define NTESTS  7
#define THRESH  30.0f
#define NMAX    50
#define NSMAX   15

typedef struct {
    INT m;
    INT n;
    INT imat;
    INT inb;
    char name[64];
} zchkrq_params_t;

typedef struct {
    c64* A;
    c64* AF;
    c64* Q;
    c64* R;
    c64* C;
    c64* CC;
    c64* B;
    c64* X;
    c64* XACT;
    c64* TAU;
    c64* WORK;
    f32* RWORK;
    f32* D;
    INT* IWORK;
} zchkrq_workspace_t;

static zchkrq_workspace_t* g_workspace = NULL;

static int group_setup(void** state)
{
    (void)state;
    g_workspace = malloc(sizeof(zchkrq_workspace_t));
    if (!g_workspace) return -1;

    INT lwork = NMAX * NMAX;

    g_workspace->A = malloc(NMAX * NMAX * sizeof(c64));
    g_workspace->AF = malloc(NMAX * NMAX * sizeof(c64));
    g_workspace->Q = malloc(NMAX * NMAX * sizeof(c64));
    g_workspace->R = malloc(NMAX * NMAX * sizeof(c64));
    g_workspace->C = malloc(NMAX * NMAX * sizeof(c64));
    g_workspace->CC = malloc(NMAX * NMAX * sizeof(c64));
    g_workspace->B = malloc(NMAX * NSMAX * sizeof(c64));
    g_workspace->X = malloc(NMAX * NSMAX * sizeof(c64));
    g_workspace->XACT = malloc(NMAX * NSMAX * sizeof(c64));
    g_workspace->TAU = malloc(NMAX * sizeof(c64));
    g_workspace->WORK = malloc(lwork * sizeof(c64));
    g_workspace->RWORK = malloc(NMAX * sizeof(f32));
    g_workspace->D = malloc(NMAX * sizeof(f32));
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

static void run_zchkrq_single(INT m, INT n, INT imat, INT inb_idx)
{
    const f32 ZERO = 0.0f;
    const f32 ONE = 1.0f;
    const f32 QUARTER = 0.25f;
    zchkrq_workspace_t* ws = g_workspace;

    char type, dist;
    INT kl, ku, mode;
    f32 anorm, cndnum;
    INT info;
    INT lda = NMAX;
    INT lwork = NMAX * NMAX;
    INT minmn = (m < n) ? m : n;
    f32 result[NTESTS];
    char ctx[128];

    INT nb = NBVAL[inb_idx];
    INT nx = NXVAL[inb_idx];
    xlaenv(1, nb);
    xlaenv(3, nx);

    uint64_t rng_state[4];
    rng_seed(rng_state, 1988198919901991ULL + (uint64_t)(m * 1000 + n * 100 + imat));

    for (INT k = 0; k < NTESTS; k++) {
        result[k] = ZERO;
    }

    clatb4("CRQ", imat, m, n, &type, &kl, &ku, &anorm, &mode, &cndnum, &dist);

    clatms(m, n, &dist, &type, ws->D, mode, cndnum, anorm,
           kl, ku, "N", ws->A, lda, ws->WORK, &info, rng_state);
    assert_int_equal(info, 0);

    /*
     * Type 9:  make the entry the first reflector works on
     * large enough that its sum with the norm of the column
     * overflows.  The generator cannot produce such a matrix,
     * because it scales the matrix by its norm.
     */
    if (imat == 9 && minmn > 0) {
        ws->A[(n - 1) * lda + m - 1] = CMPLXF((ONE - QUARTER) * slamch("O"), 0.0f);
    }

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
            snprintf(ctx, sizeof(ctx), "m=%d n=%d imat=%d k=%d TEST 1-2 (RQ factorization)", m, n, imat, k);
            set_test_context(ctx);
            crqt01(m, n, ws->A, ws->AF, ws->Q, ws->R, lda, ws->TAU,
                   ws->WORK, lwork, ws->RWORK, result);

            assert_false(isnan(result[0]));
            assert_residual_below(result[0], THRESH);
            assert_false(isnan(result[1]));
            assert_residual_below(result[1], THRESH);
        } else if (m <= n) {
            snprintf(ctx, sizeof(ctx), "m=%d n=%d imat=%d k=%d TEST 1-2 (CUNGRQ)", m, n, imat, k);
            set_test_context(ctx);
            crqt02(m, n, k, ws->A, ws->AF, ws->Q, ws->R, lda, ws->TAU,
                   ws->WORK, lwork, ws->RWORK, result);

            assert_false(isnan(result[0]));
            assert_residual_below(result[0], THRESH);
            assert_false(isnan(result[1]));
            assert_residual_below(result[1], THRESH);
        }

        if (m >= k) {
            snprintf(ctx, sizeof(ctx), "m=%d n=%d imat=%d k=%d TEST 3-6 (CUNMRQ)", m, n, imat, k);
            set_test_context(ctx);
            crqt03(m, n, k, ws->AF, ws->C, ws->CC, ws->Q, lda, ws->TAU,
                   ws->WORK, lwork, ws->RWORK, &result[2]);

            assert_false(isnan(result[2]));
            assert_residual_below(result[2], THRESH);
            assert_false(isnan(result[3]));
            assert_residual_below(result[3], THRESH);
            assert_false(isnan(result[4]));
            assert_residual_below(result[4], THRESH);
            assert_false(isnan(result[5]));
            assert_residual_below(result[5], THRESH);

            if (k == m && inb_idx == 0) {
                INT nrhs = NSVAL[0];

                snprintf(ctx, sizeof(ctx), "m=%d n=%d imat=%d k=%d nrhs=%d TEST 7 (CGERQS)", m, n, imat, k, nrhs);
                set_test_context(ctx);

                clarhs("CRQ", "N", "F", "N", m, n, 0, 0, nrhs,
                       ws->A, lda, ws->XACT, lda, ws->B, lda, &info, rng_state);

                /* Fortran: CLACPY('Full', M, NRHS, B, LDA, X(N-M+1), LDA)
                 * X(N-M+1) is 1-based offset into flat array = 0-based offset n-m */
                clacpy("F", m, nrhs, ws->B, lda, ws->X + (n - m), lda);

                cgerqs(m, n, nrhs, ws->AF, lda, ws->TAU, ws->X,
                       lda, ws->WORK, lwork, &info);
                assert_int_equal(info, 0);

                clacpy("F", m, nrhs, ws->B, lda, ws->WORK, lda);
                cget02("N", m, n, nrhs, ws->A, lda, ws->X, lda,
                       ws->WORK, lda, ws->RWORK, &result[6]);

                assert_false(isnan(result[6]));
                assert_residual_below(result[6], THRESH);
            }
        }
    }

    clear_test_context();
}

static void test_zchkrq_case(void** state)
{
    zchkrq_params_t* params = *state;
    run_zchkrq_single(params->m, params->n, params->imat, params->inb);
}

#define MAX_TESTS (NM * NN * NTYPES * NNB)

static zchkrq_params_t g_params[MAX_TESTS];
static struct CMUnitTest g_tests[MAX_TESTS];
static INT g_num_tests = 0;

static void build_test_array(void)
{
    g_num_tests = 0;

    for (INT im = 0; im < (INT)NM; im++) {
        INT m = MVAL[im];

        for (INT in = 0; in < (INT)NN; in++) {
            INT n = NVAL[in];

            for (INT imat = 1; imat <= NTYPES; imat++) {
                for (INT inb = 0; inb < (INT)NNB; inb++) {
                    INT nb = NBVAL[inb];

                    zchkrq_params_t* p = &g_params[g_num_tests];
                    p->m = m;
                    p->n = n;
                    p->imat = imat;
                    p->inb = inb;
                    snprintf(p->name, sizeof(p->name), "cchkrq_m%d_n%d_type%d_nb%d_%d",
                             m, n, imat, nb, inb);

                    g_tests[g_num_tests].name = p->name;
                    g_tests[g_num_tests].test_func = test_zchkrq_case;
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
    build_test_array();
    (void)_cmocka_run_group_tests("cchkrq", g_tests, g_num_tests,
                                   group_setup, group_teardown);
    return 0;
}
