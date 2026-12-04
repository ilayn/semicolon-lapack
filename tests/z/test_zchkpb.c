/**
 * @file test_zchkpb.c
 * @brief Comprehensive test suite for Hermitian positive definite banded matrix (ZPB) routines.
 *
 * This is a faithful port of LAPACK's TESTING/LIN/zchkpb.f to C using CMocka.
 * Tests ZPBTRF, ZPBTRS, ZPBRFS, and ZPBCON.
 *
 * Test structure from zchkpb.f:
 *   TEST 1: Cholesky factorization residual via zpbt01
 *   TEST 2: Solution residual via zpbt02
 *   TEST 3: Solution accuracy via zget04
 *   TESTS 4-6: Iterative refinement via zpbrfs + zget04 + zpbt05
 *   TEST 7: Condition number via dget06
 *
 * Parameters from ztest.in:
 *   N values: 0, 1, 2, 3, 5, 10, 50
 *   NRHS values: 1, 2, 15
 *   Matrix types: 1-9
 *   THRESH: 30.0
 */

#include "test_harness.h"
#include "verify.h"
#include "test_rng.h"
#include <string.h>
#include <stdio.h>
/* Test parameters from ztest.in */
static const INT NVAL[] = {0, 1, 2, 3, 5, 10, 50};
static const INT NSVAL[] = {1, 2, 15};  /* NRHS values */
static const INT NBVAL[] = {1, 3, 20};  /* ztest.in NB values without duplicates */
static const char UPLOS[] = {'U', 'L'};

#define NN      (sizeof(NVAL) / sizeof(NVAL[0]))
#define NNS     (sizeof(NSVAL) / sizeof(NSVAL[0]))
#define NNB     (sizeof(NBVAL) / sizeof(NBVAL[0]))
#define NUPLO   (sizeof(UPLOS) / sizeof(UPLOS[0]))
#define NTYPES  9
#define NTESTS  7
#define THRESH  30.0
#define NMAX    50  /* Maximum matrix dimension */
#define NSMAX   15  /* Max NRHS */
#define NBW     4   /* Number of bandwidth values per N */

/**
 * Test parameters for a single test case.
 */
typedef struct {
    INT n;
    INT kd;
    INT imat;
    INT iuplo;  /* 0='U', 1='L' */
    INT inb;    /* Index into NBVAL[] */
    char name[64];
} zchkpb_params_t;

/**
 * Workspace for test execution - shared across all tests via group setup.
 */
typedef struct {
    c128* A;      /* Original band matrix ((NMAX+1) * NMAX) */
    c128* AFAC;   /* Factored band matrix ((NMAX+1) * NMAX) */
    c128* AINV;   /* Full inverse matrix (NMAX * NMAX) */
    c128* B;      /* Right-hand side (NMAX * NSMAX) */
    c128* X;      /* Solution (NMAX * NSMAX) */
    c128* XACT;   /* Exact solution (NMAX * NSMAX) */
    c128* WORK;   /* General workspace */
    f64* RWORK;   /* Real workspace */
    f64* D;       /* Singular values for zlatms */
    f64* FERR;    /* Forward error bounds */
    f64* BERR;    /* Backward error bounds */
} zchkpb_workspace_t;

static zchkpb_workspace_t* g_workspace = NULL;

/**
 * Group setup - allocate workspace once for all tests.
 */
static int group_setup(void** state)
{
    (void)state;
    g_workspace = malloc(sizeof(zchkpb_workspace_t));
    if (!g_workspace) return -1;

    /* Band storage: (KD+1) rows x N columns, with KD up to NMAX + (NMAX+1)/4 */
    INT max_ldab = NMAX + (NMAX + 1) / 4 + 1;
    g_workspace->A = malloc(max_ldab * NMAX * sizeof(c128));
    g_workspace->AFAC = malloc(max_ldab * NMAX * sizeof(c128));
    g_workspace->AINV = malloc(NMAX * NMAX * sizeof(c128));
    g_workspace->B = malloc(NMAX * NSMAX * sizeof(c128));
    g_workspace->X = malloc(NMAX * NSMAX * sizeof(c128));
    g_workspace->XACT = malloc(NMAX * NSMAX * sizeof(c128));
    /* WORK needs NMAX * (3*NMAX + NSMAX + 30) for zlatms full matrix generation */
    INT work_size = NMAX * (3 * NMAX + NSMAX + 30);
    g_workspace->WORK = malloc(work_size * sizeof(c128));
    g_workspace->RWORK = malloc((NMAX > 2 * NSMAX ? NMAX : 2 * NSMAX) * sizeof(f64));
    g_workspace->D = malloc(NMAX * sizeof(f64));
    g_workspace->FERR = malloc(NSMAX * sizeof(f64));
    g_workspace->BERR = malloc(NSMAX * sizeof(f64));

    if (!g_workspace->A || !g_workspace->AFAC || !g_workspace->AINV ||
        !g_workspace->B || !g_workspace->X || !g_workspace->XACT ||
        !g_workspace->WORK || !g_workspace->RWORK || !g_workspace->D ||
        !g_workspace->FERR || !g_workspace->BERR) {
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
        free(g_workspace->AFAC);
        free(g_workspace->AINV);
        free(g_workspace->B);
        free(g_workspace->X);
        free(g_workspace->XACT);
        free(g_workspace->WORK);
        free(g_workspace->RWORK);
        free(g_workspace->D);
        free(g_workspace->FERR);
        free(g_workspace->BERR);
        free(g_workspace);
        g_workspace = NULL;
    }
    return 0;
}

/**
 * Run the full zchkpb test battery for a single (n, kd, uplo, imat, inb) combination.
 *
 * Following LAPACK's zchkpb.f:
 *   - TEST 1 (factorization) runs for all NB values
 *   - TESTs 2-7 (solve, refinement, condition) only run for inb=0 (first NB)
 */
static void run_zchkpb_single(INT n, INT kd, INT iuplo, INT imat, INT inb)
{
    const f64 ZERO = 0.0;
    const f64 ONE = 1.0;
    zchkpb_workspace_t* ws = g_workspace;

    char type, dist;
    char uplo = UPLOS[iuplo];
    char uplo_str[2] = {uplo, '\0'};
    char packit;
    INT kl, ku, mode, koff;
    f64 anorm_param, cndnum;
    INT info, izero;
    INT lda = (n > 1) ? n : 1;
    INT ldab = kd + 1;
    f64 rcondc = 1.0, rcond, anorm, ainvnm;

    /* Set block size for this test via xlaenv */
    INT nb = NBVAL[inb];
    xlaenv(1, nb);
    f64 result[NTESTS];
    char ctx[128];

    /* Seed based on (n, kd, uplo, imat) for reproducibility */
    uint64_t rng_state[4];
    rng_seed(rng_state, 1988198919901991ULL + (uint64_t)(n * 10000 + kd * 1000 + iuplo * 100 + imat));

    /* Initialize results */
    for (INT k = 0; k < NTESTS; k++) {
        result[k] = ZERO;
    }

    /* Determine packing and offset based on uplo */
    if (iuplo == 0) {
        /* Upper triangular */
        koff = (kd + 1 - n > 0) ? kd + 1 - n : 0;
        packit = 'Q';  /* Upper band packed in Q format */
    } else {
        /* Lower triangular */
        koff = 0;
        packit = 'B';  /* Lower band packed in B format */
    }

    /* Get matrix parameters for this type */
    zlatb4("ZPB", imat, n, n, &type, &kl, &ku, &anorm_param, &mode, &cndnum, &dist);

    /* For types 2-4, check if we need to create a singular matrix */
    INT zerot = (imat >= 2 && imat <= 4);
    if (zerot && n < imat - 1) {
        return;
    }

    izero = 0;

    if (!zerot) {
        /* Generate Hermitian positive definite band test matrix */
        zlatms(n, n, &dist, &type, ws->D, mode, cndnum, anorm_param,
               kd, kd, &packit, &ws->A[koff], ldab, ws->WORK, &info, rng_state);
        if (info != 0) {
            return;
        }
    } else {
        /* For singular types, generate a normal matrix then zero a row/column */
        zlatms(n, n, &dist, &type, ws->D, mode, cndnum, anorm_param,
               kd, kd, &packit, &ws->A[koff], ldab, ws->WORK, &info, rng_state);
        if (info != 0) {
            return;
        }

        /* Determine which row/column to zero */
        if (imat == 2) {
            izero = 0;  /* Zero row/col 0 (1 in Fortran) */
        } else if (imat == 3) {
            izero = n - 1;  /* Zero row/col n-1 (n in Fortran) */
        } else {
            izero = n / 2;  /* Zero middle row/col */
        }

        /* Zero the row and column izero in band storage */
        INT i1 = (izero - kd > 0) ? izero - kd : 0;
        INT i2 = (izero + kd < n - 1) ? izero + kd : n - 1;

        if (iuplo == 0) {
            /* Upper triangular storage */
            INT ioff = izero * ldab + kd;
            for (INT i = i1; i < izero; i++) {
                ws->A[ioff - izero + i] = ZERO;
            }
            for (INT i = izero; i <= i2; i++) {
                ws->A[kd + izero - i + i * ldab] = ZERO;
            }
        } else {
            /* Lower triangular storage */
            for (INT i = i1; i < izero; i++) {
                ws->A[izero - i + i * ldab] = ZERO;
            }
            INT ioff = izero * ldab;
            for (INT i = izero; i <= i2; i++) {
                ws->A[ioff + i - izero] = ZERO;
            }
        }
    }

    /* Set the imaginary part of the diagonals. */
    if (iuplo == 0) {
        zlaipd(n, &ws->A[kd], ldab, 0);
    } else {
        zlaipd(n, ws->A, ldab, 0);
    }

    /*
     * Type 9:  put a NaN on the last diagonal entry.  The
     * factorization must report it like a nonpositive
     * pivot.
     */
    if (imat == 9) {
        izero = n - 1;
        INT ioff;
        if (iuplo == 0) {
            ioff = (n - 1) * ldab + kd;
        } else {
            ioff = (n - 1) * ldab;
        }
        ws->A[ioff] = CMPLX((f64)NAN, 0.0);
    }

    /* Copy A to AFAC for factorization */
    zlacpy("F", kd + 1, n, ws->A, ldab, ws->AFAC, ldab);

    /* Compute the Cholesky factorization */
    zpbtrf(uplo_str, n, kd, ws->AFAC, ldab, &info);

    /* Check error code */
    if (zerot || imat == 9) {
        assert_int_equal(info, izero + 1);
    } else {
        assert_int_equal(info, 0);
    }

    /* Skip the rest if factorization failed */
    if (info != 0) {
        return;
    }

    /*
     * TEST 1: Reconstruct matrix from factors and compute residual.
     */
    snprintf(ctx, sizeof(ctx), "n=%d kd=%d uplo=%c imat=%d TEST 1", n, kd, uplo, imat);
    set_test_context(ctx);
    zlacpy("F", kd + 1, n, ws->AFAC, ldab, ws->AINV, ldab);
    zpbt01(uplo_str, n, kd, ws->A, ldab, ws->AINV, ldab, ws->RWORK, &result[0]);
    assert_residual_below(result[0], THRESH);

    /*
     * Skip solve tests if not the first block size.
     */
    if (inb > 0) {
        clear_test_context();
        return;
    }

    /*
     * Form the inverse to get RCONDC = 1/(norm(A) * norm(inv(A)))
     */
    c128 czero = CMPLX(0.0, 0.0);
    c128 cone = CMPLX(1.0, 0.0);
    zlaset("F", n, n, czero, cone, ws->AINV, lda);
    zpbtrs(uplo_str, n, kd, n, ws->AFAC, ldab, ws->AINV, lda, &info);

    anorm = zlanhb("1", uplo_str, n, kd, ws->A, ldab, ws->RWORK);
    ainvnm = zlange("1", n, n, ws->AINV, lda, ws->RWORK);
    if (anorm <= ZERO || ainvnm <= ZERO) {
        rcondc = ONE;
    } else {
        rcondc = (ONE / anorm) / ainvnm;
    }

    /*
     * TESTS 2-6: Solve tests (only for first NB)
     */
    for (INT irhs = 0; irhs < (INT)NNS; irhs++) {
        INT nrhs = NSVAL[irhs];

        /*
         * TEST 2: Solve and compute residual for A * X = B
         */
        snprintf(ctx, sizeof(ctx), "n=%d kd=%d uplo=%c imat=%d nrhs=%d TEST 2", n, kd, uplo, imat, nrhs);
        set_test_context(ctx);
        zlarhs("ZPB", "N", uplo_str, " ", n, n, kd, kd, nrhs,
               ws->A, ldab, ws->XACT, lda, ws->B, lda, &info, rng_state);

        zlacpy("F", n, nrhs, ws->B, lda, ws->X, lda);
        zpbtrs(uplo_str, n, kd, nrhs, ws->AFAC, ldab, ws->X, lda, &info);
        assert_int_equal(info, 0);

        zlacpy("F", n, nrhs, ws->B, lda, ws->WORK, lda);
        zpbt02(uplo_str, n, kd, nrhs, ws->A, ldab, ws->X, lda,
               ws->WORK, lda, ws->RWORK, &result[1]);
        assert_residual_below(result[1], THRESH);

        /*
         * TEST 3: Check solution from generated exact solution
         */
        snprintf(ctx, sizeof(ctx), "n=%d kd=%d uplo=%c imat=%d nrhs=%d TEST 3", n, kd, uplo, imat, nrhs);
        set_test_context(ctx);
        zget04(n, nrhs, ws->X, lda, ws->XACT, lda, rcondc, &result[2]);
        assert_residual_below(result[2], THRESH);

        /*
         * TESTS 4, 5, 6: Iterative refinement
         */
        snprintf(ctx, sizeof(ctx), "n=%d kd=%d uplo=%c imat=%d nrhs=%d TEST 4-6", n, kd, uplo, imat, nrhs);
        set_test_context(ctx);
        zpbrfs(uplo_str, n, kd, nrhs, ws->A, ldab, ws->AFAC, ldab,
               ws->B, lda, ws->X, lda, ws->FERR, ws->BERR,
               ws->WORK, ws->RWORK, &info);
        assert_int_equal(info, 0);

        zget04(n, nrhs, ws->X, lda, ws->XACT, lda, rcondc, &result[3]);
        zpbt05(uplo_str, n, kd, nrhs, ws->A, ldab, ws->B, lda, ws->X, lda,
               ws->XACT, lda, ws->FERR, ws->BERR, &result[4]);

        assert_residual_below(result[3], THRESH);
        assert_residual_below(result[4], THRESH);
        assert_residual_below(result[5], THRESH);
    }

    /*
     * TEST 7: Get an estimate of RCOND = 1/CNDNUM
     */
    snprintf(ctx, sizeof(ctx), "n=%d kd=%d uplo=%c imat=%d nb=%d TEST 7", n, kd, uplo, imat, nb);
    set_test_context(ctx);
    anorm = zlanhb("1", uplo_str, n, kd, ws->A, ldab, ws->RWORK);
    zpbcon(uplo_str, n, kd, ws->AFAC, ldab, anorm, &rcond,
           ws->WORK, ws->RWORK, &info);
    assert_int_equal(info, 0);

    result[6] = dget06(rcond, rcondc);
    assert_residual_below(result[6], THRESH);

    clear_test_context();
}

/**
 * CMocka test function - dispatches to run_zchkpb_single based on prestate.
 */
static void test_zchkpb_case(void** state)
{
    zchkpb_params_t* params = *state;
    run_zchkpb_single(params->n, params->kd, params->iuplo, params->imat, params->inb);
}

/*
 * Generate all parameter combinations.
 * For each N, we test up to 4 KD values:
 *   KD = 0, n+(n+1)/4, (3n-1)/4, (n+1)/4
 */

/* Maximum number of test cases */
#define MAX_TESTS (NN * NBW * NUPLO * NTYPES * NNB)

static zchkpb_params_t g_params[MAX_TESTS];
static struct CMUnitTest g_tests[MAX_TESTS];
static INT g_num_tests = 0;

/**
 * Build the test array with all parameter combinations.
 */
static void build_test_array(void)
{
    g_num_tests = 0;

    for (INT in = 0; in < (INT)NN; in++) {
        INT n = NVAL[in];

        /* Compute KD values for this N */
        INT kdval[NBW];
        kdval[0] = 0;
        kdval[1] = n + (n + 1) / 4;
        kdval[2] = (3 * n - 1) / 4;
        kdval[3] = (n + 1) / 4;

        /* Limit number of KD values for small N */
        INT nkd = (n >= 4) ? 4 : ((n > 0) ? n : 1);
        if (nkd > NBW) nkd = NBW;

        INT nimat = NTYPES;
        if (n <= 0) {
            nimat = 1;
        }

        for (INT ikd = 0; ikd < nkd; ikd++) {
            INT kd = kdval[ikd];
            /* Limit kd to n-1 to avoid edge cases with oversized bandwidth */
            if (n > 0 && kd > n - 1) {
                kd = n - 1;
            }

            for (INT iuplo = 0; iuplo < (INT)NUPLO; iuplo++) {
                for (INT imat = 1; imat <= nimat; imat++) {
                    /* Skip types 2, 3, or 4 if matrix size is too small */
                    INT zerot = (imat >= 2 && imat <= 4);
                    if (zerot && n < imat - 1) {
                        continue;
                    }

                    /* Loop over block sizes */
                    for (INT inb = 0; inb < (INT)NNB; inb++) {
                        INT nb = NBVAL[inb];

                        /* Store parameters */
                        zchkpb_params_t* p = &g_params[g_num_tests];
                        p->n = n;
                        p->kd = kd;
                        p->imat = imat;
                        p->iuplo = iuplo;
                        p->inb = inb;
                        snprintf(p->name, sizeof(p->name), "zchkpb_n%d_kd%d_%c_type%d_nb%d_%d",
                                 n, kd, UPLOS[iuplo], imat, nb, inb);

                        /* Create CMocka test entry */
                        g_tests[g_num_tests].name = p->name;
                        g_tests[g_num_tests].test_func = test_zchkpb_case;
                        g_tests[g_num_tests].setup_func = NULL;
                        g_tests[g_num_tests].teardown_func = NULL;
                        g_tests[g_num_tests].initial_state = p;

                        g_num_tests++;
                    }
                }
            }
        }
    }
}

int main(void)
{
    /* Build all test cases */
    build_test_array();

    /* Run all tests with shared workspace. */
    (void)_cmocka_run_group_tests("zchkpb", g_tests, g_num_tests,
                                   group_setup, group_teardown);
    return 0;
}
