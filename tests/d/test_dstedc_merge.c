/**
 * @file test_dstedc_merge.c
 * @brief DSTEDC and DSYEVD above SMLSIZ, where DLAED0 merges subproblems
 *        (DLAED1/DLAED2/DLAED3 for COMPZ = 'I', DLAED7/DLAED8/DLAED9 for
 *        COMPZ = 'V').
 *
 * The sizes in sep.in stop at N = 20, below SMLSIZ = 25, so DCHKST and
 * DDRVST solve every tridiagonal problem in DSTEDC with DSTEQR and never
 * reach the divide and conquer merge. This test runs the DCHKST matrix
 * types of sep.in (1-8 and 10-22; type 23 is for DSTEMR only) and two
 * tridiagonal matrices with heavy deflation from test_dstedc_deflate (here
 * types 23 and 24: diagonal entries 1, 2 or 3 with off-diagonals of size
 * 0.1*sqrt(EPS), and a zero diagonal with unit off-diagonals) at N = 30,
 * 45 and 60 (one, one and two merge levels) with:
 *
 * - the DSTEDC tests 22-26 of DCHKST: COMPZ = 'I' and COMPZ = 'V' with
 *   Z = I checked with DSTT21, and COMPZ = 'N' compared with 'V';
 * - DSTEDC with COMPZ = 'V' and Z = the DORGTR matrix of the reduction,
 *   checked with DSYT21 against A;
 * - the DSYEVD tests of DDRVST for UPLO = 'U' and 'L': JOBZ = 'V' checked
 *   with DSYT21, JOBZ = 'N' compared with 'V'.
 *
 * The tridiagonal matrix is the one DSYTRD('U') computes from A.
 */

#include "test_harness.h"
#include "verify.h"
#include "test_rng.h"

/* Threshold value from sep.in */
#define THRESH 60.0
#define MAXTYP 22
#define NRES   13

static const INT NVAL[] = {30, 45, 60};
#define NNVAL (INT)(sizeof(NVAL) / sizeof(NVAL[0]))

/* Matrix type parameters (from dchkst.f DATA statements) */
static const INT KTYPE[MAXTYP] = {1,2,4,4,4,4,4,5,5,5,5,5,8,8,8,9,9,9,9,9,10,11};
static const INT KMAGN[MAXTYP] = {1,1,1,1,1,2,3,1,1,1,2,3,1,2,3,1,1,1,2,3, 1, 4};
static const INT KMODE[MAXTYP] = {0,0,4,3,1,4,4,4,3,1,4,4,0,0,0,4,3,1,4,4, 3, 0};

static const char* const RNAME[NRES] = {
    "DSTEDC(I) | S - Z D Z' |", "DSTEDC(I) | I - Z Z' |",
    "DSTEDC(V,Z=I) | S - Z D Z' |", "DSTEDC(V,Z=I) | I - Z Z' |",
    "DSTEDC(N) vs DSTEDC(V)",
    "DSTEDC(V,Z=U) | A - Z D Z' |", "DSTEDC(V,Z=U) | I - Z Z' |",
    "DSYEVD(V,U) | A - Z D Z' |", "DSYEVD(V,U) | I - Z Z' |",
    "DSYEVD(N,U) vs DSYEVD(V,U)",
    "DSYEVD(V,L) | A - Z D Z' |", "DSYEVD(V,L) | I - Z Z' |",
    "DSYEVD(N,L) vs DSYEVD(V,L)",
};

typedef struct {
    INT n;
    INT jtype;
} merge_params_t;

static f64 max2(const f64 a, const f64 b)
{
    return (a > b) ? a : b;
}

/**
 * Generate the DCHKST test matrix of type jtype (dchkst.f, "Compute A").
 */
static INT generate_matrix(const INT n, const INT jtype, f64* A, const INT lda,
                           f64* work, INT* iwork, uint64_t state[static 4])
{
    if (jtype > MAXTYP) {
        const f64 offd = 0.1 * sqrt(dlamch("E"));
        dlaset("F", lda, n, 0.0, 0.0, A, lda);
        for (INT i = 0; i < n; i++) {
            if (jtype == MAXTYP + 1) {
                A[i + i * lda] = (f64)(1 + (INT)(3.0 * rng_uniform(state)));
            }
            if (i < n - 1) {
                A[(i + 1) + i * lda] = (jtype == MAXTYP + 1)
                    ? offd * rng_uniform_symmetric(state) : 1.0;
                A[i + (i + 1) * lda] = A[(i + 1) + i * lda];
            }
        }
        return 0;
    }

    const INT itype = KTYPE[jtype - 1];
    const INT imode = KMODE[jtype - 1];
    const f64 ulp = dlamch("P");
    const f64 unfl = dlamch("S");
    const f64 ovfl = 1.0 / unfl;
    const f64 ulpinv = 1.0 / ulp;
    const f64 rtunfl = sqrt(unfl);
    const f64 rtovfl = sqrt(ovfl);
    const f64 aninv = 1.0 / (f64)(n > 1 ? n : 1);
    f64 anorm, cond;
    INT iinfo = 0;
    INT idumma[1] = {1};

    switch (KMAGN[jtype - 1]) {
        case 1: anorm = 1.0; break;
        case 2: anorm = (rtovfl * ulp) * aninv; break;
        case 3: anorm = rtunfl * n * ulpinv; break;
        default: anorm = rtunfl / sqrt(ulp); break;
    }

    dlaset("F", lda, n, 0.0, 0.0, A, lda);
    if (jtype <= 15) {
        cond = ulpinv;
    } else {
        cond = ulpinv * aninv / 10.0;
    }

    if (itype == 1) {
        iinfo = 0;
    } else if (itype == 2) {
        for (INT jc = 0; jc < n; jc++) {
            A[jc + jc * lda] = anorm;
        }
    } else if (itype == 4) {
        dlatms(n, n, "S", "S", work, imode, cond, anorm, 0, 0, "N", A, lda,
               work + n, &iinfo, state);
    } else if (itype == 5) {
        dlatms(n, n, "S", "S", work, imode, cond, anorm, n, n, "N", A, lda,
               work + n, &iinfo, state);
    } else if (itype == 8) {
        dlatmr(n, n, "S", "S", work, 6, 1.0, 1.0, "T", "N", work + n, 1, 1.0,
               work + 2 * n, 1, 1.0, "N", idumma, n, n, 0.0, anorm, "NO",
               A, lda, iwork, &iinfo, state);
    } else if (itype == 9) {
        dlatms(n, n, "S", "P", work, imode, cond, anorm, n, n, "N", A, lda,
               work + n, &iinfo, state);
    } else if (itype == 10) {
        dlatms(n, n, "S", "P", work, imode, cond, anorm, 1, 1, "N", A, lda,
               work + n, &iinfo, state);
        for (INT i = 1; i < n; i++) {
            const f64 temp1 = fabs(A[(i - 1) + i * lda]) /
                              sqrt(fabs(A[(i - 1) + (i - 1) * lda] * A[i + i * lda]));
            if (temp1 > 0.5) {
                A[(i - 1) + i * lda] = 0.5 * sqrt(fabs(A[(i - 1) + (i - 1) * lda] *
                                                       A[i + i * lda]));
                A[i + (i - 1) * lda] = A[(i - 1) + i * lda];
            }
        }
    } else if (itype == 11) {
        for (INT jc = 0; jc < n; jc++) {
            A[jc + jc * lda] = anorm;
        }
        for (INT jc = 0; jc < n - 1; jc++) {
            A[jc + (jc + 1) * lda] = anorm * (0.1 * sqrt(ulp));
            A[(jc + 1) + jc * lda] = A[jc + (jc + 1) * lda];
        }
    } else {
        iinfo = 1;
    }
    return iinfo;
}

/**
 * max | D1 - D2 | / max( unfl, ulp * max( |D1|, |D2| ) ), as DCHKST test 26.
 */
static f64 eig_compare(const INT n, const f64* D1, const f64* D2)
{
    const f64 ulp = dlamch("P");
    const f64 unfl = dlamch("S");
    f64 temp1 = 0.0, temp2 = 0.0;

    for (INT j = 0; j < n; j++) {
        temp1 = max2(temp1, max2(fabs(D1[j]), fabs(D2[j])));
        temp2 = max2(temp2, fabs(D1[j] - D2[j]));
    }
    return temp2 / max2(unfl, ulp * max2(temp1, temp2));
}

static void test_merge(void** state)
{
    const merge_params_t* p = *state;
    const INT n = p->n;
    const INT jtype = p->jtype;
    const INT lda = n, ldu = n;
    const f64 ulpinv = 1.0 / dlamch("P");
    const uint64_t seed = 0x5EDC3E26ULL + (uint64_t)(100 * n + jtype);
    uint64_t rng_state[4];
    f64 result[NRES];
    f64 dumma[1] = {0.0};
    f64 wq;
    INT iinfo, lwork, lgn, lwedc, liwedc, nfail = 0;

    for (INT j = 0; j < NRES; j++) {
        result[j] = 0.0;
    }

    /* Workspace sizes (dchkst.f and ddrvst.f) */
    lgn = (INT)(log((f64)n) / log(2.0));
    if ((1 << lgn) < n) lgn++;
    if ((1 << lgn) < n) lgn++;
    lwedc = 1 + 4 * n + 2 * n * lgn + 4 * n * n;
    liwedc = 6 + 6 * n + 5 * n * lgn;

    f64* A = malloc((size_t)lda * n * sizeof(f64));
    f64* U = malloc((size_t)ldu * n * sizeof(f64));
    f64* V = malloc((size_t)ldu * n * sizeof(f64));
    f64* Z = malloc((size_t)ldu * n * sizeof(f64));
    f64* TAU = malloc((size_t)n * sizeof(f64));
    f64* SD = malloc((size_t)n * sizeof(f64));
    f64* SE = malloc((size_t)n * sizeof(f64));
    f64* D1 = malloc((size_t)n * sizeof(f64));
    f64* D2 = malloc((size_t)n * sizeof(f64));
    INT* iwork = malloc((size_t)liwedc * sizeof(INT));
    assert_non_null(A); assert_non_null(U); assert_non_null(V);
    assert_non_null(Z); assert_non_null(TAU); assert_non_null(SD);
    assert_non_null(SE); assert_non_null(D1); assert_non_null(D2);
    assert_non_null(iwork);

    /* DSYTRD and DORGTR workspace from their queries */
    lwork = lwedc;
    dsytrd("U", n, V, ldu, SD, SE, TAU, &wq, -1, &iinfo);
    if ((INT)wq > lwork) lwork = (INT)wq;
    dorgtr("U", n, U, ldu, TAU, &wq, -1, &iinfo);
    if ((INT)wq > lwork) lwork = (INT)wq;
    f64* work = malloc((size_t)lwork * sizeof(f64));
    assert_non_null(work);

    rng_seed(rng_state, seed);
    iinfo = generate_matrix(n, jtype, A, lda, work, iwork, rng_state);
    if (iinfo != 0) {
        fail_msg("Generator: INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }

    /* Reduce A to tridiagonal form S = U' A U with DSYTRD('U') and DORGTR */
    dlacpy("U", n, n, A, lda, V, ldu);
    dsytrd("U", n, V, ldu, SD, SE, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fail_msg("DSYTRD(U): INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }
    dlacpy("U", n, n, V, ldu, U, ldu);
    dorgtr("U", n, U, ldu, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fail_msg("DORGTR(U): INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }

    /* DSTEDC(I): tests 22 and 23 of DCHKST */
    memcpy(D1, SD, (size_t)n * sizeof(f64));
    memcpy(work, SE, (size_t)(n - 1) * sizeof(f64));
    dlaset("F", n, n, 0.0, 1.0, Z, ldu);
    dstedc("I", n, D1, work, Z, ldu, work + n, lwedc - n, iwork, liwedc,
           &iinfo);
    if (iinfo != 0) {
        print_message("DSTEDC(I): INFO = %d\n", (int)iinfo);
        result[0] = ulpinv;
    } else {
        dstt21(n, 0, SD, SE, D1, dumma, Z, ldu, work, &result[0]);
    }

    /* DSTEDC(V) with Z = I: tests 24 and 25 of DCHKST */
    memcpy(D1, SD, (size_t)n * sizeof(f64));
    memcpy(work, SE, (size_t)(n - 1) * sizeof(f64));
    dlaset("F", n, n, 0.0, 1.0, Z, ldu);
    dstedc("V", n, D1, work, Z, ldu, work + n, lwedc - n, iwork, liwedc,
           &iinfo);
    if (iinfo != 0) {
        print_message("DSTEDC(V): INFO = %d\n", (int)iinfo);
        result[2] = ulpinv;
    } else {
        dstt21(n, 0, SD, SE, D1, dumma, Z, ldu, work, &result[2]);

        /* DSTEDC(N): test 26 of DCHKST */
        memcpy(D2, SD, (size_t)n * sizeof(f64));
        memcpy(work, SE, (size_t)(n - 1) * sizeof(f64));
        dstedc("N", n, D2, work, Z, ldu, work + n, lwedc - n, iwork, liwedc,
               &iinfo);
        if (iinfo != 0) {
            print_message("DSTEDC(N): INFO = %d\n", (int)iinfo);
            result[4] = ulpinv;
        } else {
            result[4] = eig_compare(n, D1, D2);
        }
    }

    /* DSTEDC(V) with Z = U: A = Z D Z' */
    memcpy(D1, SD, (size_t)n * sizeof(f64));
    memcpy(work, SE, (size_t)(n - 1) * sizeof(f64));
    dlacpy("F", n, n, U, ldu, Z, ldu);
    dstedc("V", n, D1, work, Z, ldu, work + n, lwedc - n, iwork, liwedc,
           &iinfo);
    if (iinfo != 0) {
        print_message("DSTEDC(V, Z = U): INFO = %d\n", (int)iinfo);
        result[5] = ulpinv;
    } else {
        dsyt21(1, "Upper", n, 0, A, lda, D1, dumma, Z, ldu, V, ldu, TAU,
               work, &result[5]);
    }

    /* DSYEVD(V) and DSYEVD(N) for UPLO = 'U' and 'L' (DDRVST) */
    for (INT iuplo = 0; iuplo < 2; iuplo++) {
        const char* uplo = (iuplo == 0) ? "U" : "L";
        const INT ir = 7 + 3 * iuplo;
        const INT lwevd = 1 + 4 * n + 2 * n * lgn + 4 * n * n;
        const INT liwevd = 3 + 5 * n;

        dlacpy("F", n, n, A, lda, Z, ldu);
        dsyevd("V", uplo, n, Z, ldu, D1, work, lwevd, iwork, liwevd, &iinfo);
        if (iinfo != 0) {
            print_message("DSYEVD(V,%s): INFO = %d\n", uplo, (int)iinfo);
            result[ir] = ulpinv;
            result[ir + 1] = ulpinv;
            result[ir + 2] = ulpinv;
            continue;
        }
        dsyt21(1, uplo, n, 0, A, lda, D1, dumma, Z, ldu, V, ldu, TAU, work,
               &result[ir]);

        dlacpy("F", n, n, A, lda, Z, ldu);
        dsyevd("N", uplo, n, Z, ldu, D2, work, lwevd, iwork, liwevd, &iinfo);
        if (iinfo != 0) {
            print_message("DSYEVD(N,%s): INFO = %d\n", uplo, (int)iinfo);
            result[ir + 2] = ulpinv;
            continue;
        }
        result[ir + 2] = eig_compare(n, D1, D2);
    }

    for (INT j = 0; j < NRES; j++) {
        if (!(result[j] < THRESH)) {
            print_message("N = %d, type = %d, seed = 0x%llx: %s = %.3e\n",
                          (int)n, (int)jtype, (unsigned long long)seed,
                          RNAME[j], (double)result[j]);
            nfail++;
        }
    }

    free(A); free(U); free(V); free(Z); free(TAU); free(SD); free(SE);
    free(D1); free(D2); free(work); free(iwork);
    assert_int_equal(nfail, 0);
}

#define NCASES (NNVAL * (MAXTYP + 2))

static merge_params_t g_params[NCASES];
static char g_names[NCASES][40];
static struct CMUnitTest g_tests[NCASES];

int main(void)
{
    size_t k = 0;

    for (INT in = 0; in < NNVAL; in++) {
        for (INT jtype = 1; jtype <= MAXTYP + 2; jtype++) {
            /* sep.in selects the types 1-8 and 10-23 */
            if (jtype == 9) continue;
            g_params[k].n = NVAL[in];
            g_params[k].jtype = jtype;
            snprintf(g_names[k], sizeof(g_names[k]), "n=%d type=%d",
                     (int)NVAL[in], (int)jtype);
            g_tests[k].name = g_names[k];
            g_tests[k].test_func = test_merge;
            g_tests[k].setup_func = NULL;
            g_tests[k].teardown_func = NULL;
            g_tests[k].initial_state = &g_params[k];
            k++;
        }
    }
    (void)_cmocka_run_group_tests("dstedc_merge", g_tests, k, NULL, NULL);
    return 0;
}
