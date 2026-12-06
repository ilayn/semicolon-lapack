/**
 * @file test_cstedc_merge.c
 * @brief CSTEDC and CHEEVD above SMLSIZ, where the divide and conquer
 *        merge runs (SLAED1/SLAED2/SLAED3 through SSTEDC for COMPZ = 'I',
 *        CLAED7/CLAED8/SLAED9 for COMPZ = 'V').
 *
 * The sizes in sep.in stop at N = 20, below SMLSIZ = 25, so ZCHKST and
 * ZDRVST solve every tridiagonal problem in CSTEDC with CSTEQR and never
 * reach the divide and conquer merge. This test runs the ZCHKST matrix
 * types of sep.in (1-8 and 10-22; type 23 is for CSTEMR only) and two
 * tridiagonal matrices with heavy deflation from test_zstedc_deflate (here
 * types 23 and 24: diagonal entries 1, 2 or 3 with off-diagonals of size
 * 0.1*sqrt(EPS), and a zero diagonal with unit off-diagonals) at N = 30,
 * 45 and 60 (one, one and two merge levels) with:
 *
 * - the CSTEDC tests 22-26 of ZCHKST: COMPZ = 'I' and COMPZ = 'V' with
 *   Z = I checked with CSTT21, and COMPZ = 'N' compared with 'V';
 * - CSTEDC with COMPZ = 'V' and Z = the CUNGTR matrix of the reduction,
 *   checked with CHET21 against A;
 * - the CHEEVD tests of ZDRVST for UPLO = 'U' and 'L': JOBZ = 'V' checked
 *   with CHET21, JOBZ = 'N' compared with 'V'.
 *
 * The tridiagonal matrix is the one CHETRD('U') computes from A.
 */

#include "test_harness.h"
#include "verify.h"
#include "test_rng.h"

/* Threshold value from sep.in */
#define THRESH 60.0f
#define MAXTYP 22
#define NRES   13

static const INT NVAL[] = {30, 45, 60};
#define NNVAL (INT)(sizeof(NVAL) / sizeof(NVAL[0]))

/* Matrix type parameters (from zchkst.f DATA statements) */
static const INT KTYPE[MAXTYP] = {1,2,4,4,4,4,4,5,5,5,5,5,8,8,8,9,9,9,9,9,10,11};
static const INT KMAGN[MAXTYP] = {1,1,1,1,1,2,3,1,1,1,2,3,1,2,3,1,1,1,2,3, 1, 4};
static const INT KMODE[MAXTYP] = {0,0,4,3,1,4,4,4,3,1,4,4,0,0,0,4,3,1,4,4, 3, 0};

static const char* const RNAME[NRES] = {
    "CSTEDC(I) | S - Z D Z' |", "CSTEDC(I) | I - Z Z' |",
    "CSTEDC(V,Z=I) | S - Z D Z' |", "CSTEDC(V,Z=I) | I - Z Z' |",
    "CSTEDC(N) vs CSTEDC(V)",
    "CSTEDC(V,Z=U) | A - Z D Z' |", "CSTEDC(V,Z=U) | I - Z Z' |",
    "CHEEVD(V,U) | A - Z D Z' |", "CHEEVD(V,U) | I - Z Z' |",
    "CHEEVD(N,U) vs CHEEVD(V,U)",
    "CHEEVD(V,L) | A - Z D Z' |", "CHEEVD(V,L) | I - Z Z' |",
    "CHEEVD(N,L) vs CHEEVD(V,L)",
};

typedef struct {
    INT n;
    INT jtype;
} merge_params_t;

static f32 max2(const f32 a, const f32 b)
{
    return (a > b) ? a : b;
}

/**
 * Generate the ZCHKST test matrix of type jtype (zchkst.f, "Compute A"),
 * or the tridiagonal deflation matrices for jtype = 23 and 24.
 */
static INT generate_matrix(const INT n, const INT jtype, c64* A, const INT lda,
                           c64* work, f32* rwork, INT* iwork,
                           uint64_t state[static 4])
{
    if (jtype > MAXTYP) {
        const f32 offd = 0.1f * sqrtf(slamch("E"));
        claset("F", lda, n, CMPLXF(0.0f, 0.0f), CMPLXF(0.0f, 0.0f), A, lda);
        for (INT i = 0; i < n; i++) {
            if (jtype == MAXTYP + 1) {
                A[i + i * lda] = (f32)(1 + (INT)(3.0f * rng_uniform_f32(state)));
            }
            if (i < n - 1) {
                A[(i + 1) + i * lda] = (jtype == MAXTYP + 1)
                    ? offd * rng_uniform_symmetric_f32(state) : 1.0f;
                A[i + (i + 1) * lda] = A[(i + 1) + i * lda];
            }
        }
        return 0;
    }

    const INT itype = KTYPE[jtype - 1];
    const INT imode = KMODE[jtype - 1];
    const f32 ulp = slamch("P");
    const f32 unfl = slamch("S");
    const f32 ovfl = 1.0f / unfl;
    const f32 ulpinv = 1.0f / ulp;
    const f32 rtunfl = sqrtf(unfl);
    const f32 rtovfl = sqrtf(ovfl);
    const f32 aninv = 1.0f / (f32)(n > 1 ? n : 1);
    f32 anorm, cond;
    INT iinfo = 0;
    INT idumma[1] = {1};

    switch (KMAGN[jtype - 1]) {
        case 1: anorm = 1.0f; break;
        case 2: anorm = (rtovfl * ulp) * aninv; break;
        case 3: anorm = rtunfl * n * ulpinv; break;
        default: anorm = rtunfl / sqrtf(ulp); break;
    }

    claset("F", lda, n, CMPLXF(0.0f, 0.0f), CMPLXF(0.0f, 0.0f), A, lda);
    if (jtype <= 15) {
        cond = ulpinv;
    } else {
        cond = ulpinv * aninv / 10.0f;
    }

    if (itype == 1) {
        iinfo = 0;
    } else if (itype == 2) {
        for (INT jc = 0; jc < n; jc++) {
            A[jc + jc * lda] = anorm;
        }
    } else if (itype == 4) {
        clatms(n, n, "S", "H", rwork, imode, cond, anorm, 0, 0, "N", A, lda,
               work, &iinfo, state);
    } else if (itype == 5) {
        clatms(n, n, "S", "H", rwork, imode, cond, anorm, n, n, "N", A, lda,
               work, &iinfo, state);
    } else if (itype == 8) {
        clatmr(n, n, "S", "H", work, 6, 1.0f, CMPLXF(1.0f, 0.0f), "T", "N",
               work + n, 1, 1.0f, work + 2 * n, 1, 1.0f, "N", idumma, n, n,
               0.0f, anorm, "NO", A, lda, iwork, &iinfo, state);
    } else if (itype == 9) {
        clatms(n, n, "S", "P", rwork, imode, cond, anorm, n, n, "N", A, lda,
               work, &iinfo, state);
    } else if (itype == 10) {
        clatms(n, n, "S", "P", rwork, imode, cond, anorm, 1, 1, "N", A, lda,
               work, &iinfo, state);
        for (INT i = 1; i < n; i++) {
            const f32 temp1 = cabsf(A[(i - 1) + i * lda]);
            const f32 temp2 = sqrtf(cabsf(A[(i - 1) + (i - 1) * lda] *
                                        A[i + i * lda]));
            if (temp1 > 0.5f * temp2) {
                A[(i - 1) + i * lda] = A[(i - 1) + i * lda] *
                                       (0.5f * temp2 / (unfl + temp1));
                A[i + (i - 1) * lda] = conjf(A[(i - 1) + i * lda]);
            }
        }
    } else if (itype == 11) {
        for (INT jc = 0; jc < n; jc++) {
            A[jc + jc * lda] = anorm;
        }
        for (INT jc = 0; jc < n - 1; jc++) {
            A[jc + (jc + 1) * lda] = anorm * (0.1f * sqrtf(ulp));
            A[(jc + 1) + jc * lda] = A[jc + (jc + 1) * lda];
        }
    } else {
        iinfo = 1;
    }
    return iinfo;
}

/**
 * max | D1 - D2 | / max( unfl, ulp * max( |D1|, |D2| ) ), as ZCHKST test 26.
 */
static f32 eig_compare(const INT n, const f32* D1, const f32* D2)
{
    const f32 ulp = slamch("P");
    const f32 unfl = slamch("S");
    f32 temp1 = 0.0f, temp2 = 0.0f;

    for (INT j = 0; j < n; j++) {
        temp1 = max2(temp1, max2(fabsf(D1[j]), fabsf(D2[j])));
        temp2 = max2(temp2, fabsf(D1[j] - D2[j]));
    }
    return temp2 / max2(unfl, ulp * max2(temp1, temp2));
}

static void test_merge(void** state)
{
    const merge_params_t* p = *state;
    const INT n = p->n;
    const INT jtype = p->jtype;
    const INT lda = n, ldu = n;
    const f32 ulpinv = 1.0f / slamch("P");
    const uint64_t seed = 0x5EDC3E26ULL + (uint64_t)(100 * n + jtype);
    uint64_t rng_state[4];
    f32 result[NRES];
    f32 dumma[1] = {0.0f};
    c64 wq;
    INT iinfo, lwork, lgn, lwedc, lrwedc, liwedc, nfail = 0;

    for (INT j = 0; j < NRES; j++) {
        result[j] = 0.0f;
    }

    /* Workspace sizes (zchkst.f and zdrvst.f) */
    lgn = (INT)(logf((f32)n) / logf(2.0f));
    if ((1 << lgn) < n) lgn++;
    if ((1 << lgn) < n) lgn++;
    lwedc = 1 + 4 * n + 2 * n * lgn + 4 * n * n;
    lrwedc = 1 + 3 * n + 2 * n * lgn + 4 * n * n;
    liwedc = 6 + 6 * n + 5 * n * lgn;

    c64* A = malloc((size_t)lda * n * sizeof(c64));
    c64* U = malloc((size_t)ldu * n * sizeof(c64));
    c64* V = malloc((size_t)ldu * n * sizeof(c64));
    c64* Z = malloc((size_t)ldu * n * sizeof(c64));
    c64* TAU = malloc((size_t)n * sizeof(c64));
    f32* SD = malloc((size_t)n * sizeof(f32));
    f32* SE = malloc((size_t)n * sizeof(f32));
    f32* D1 = malloc((size_t)n * sizeof(f32));
    f32* D2 = malloc((size_t)n * sizeof(f32));
    f32* rwork = malloc((size_t)(n + lrwedc) * sizeof(f32));
    INT* iwork = malloc((size_t)liwedc * sizeof(INT));
    assert_non_null(A); assert_non_null(U); assert_non_null(V);
    assert_non_null(Z); assert_non_null(TAU); assert_non_null(SD);
    assert_non_null(SE); assert_non_null(D1); assert_non_null(D2);
    assert_non_null(rwork); assert_non_null(iwork);

    /* CHETRD and CUNGTR workspace from their queries */
    lwork = lwedc;
    chetrd("U", n, V, ldu, SD, SE, TAU, &wq, -1, &iinfo);
    if ((INT)crealf(wq) > lwork) lwork = (INT)crealf(wq);
    cungtr("U", n, U, ldu, TAU, &wq, -1, &iinfo);
    if ((INT)crealf(wq) > lwork) lwork = (INT)crealf(wq);
    c64* work = malloc((size_t)lwork * sizeof(c64));
    assert_non_null(work);

    rng_seed(rng_state, seed);
    iinfo = generate_matrix(n, jtype, A, lda, work, rwork, iwork, rng_state);
    if (iinfo != 0) {
        fail_msg("Generator: INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }

    /* Reduce A to tridiagonal form S = U' A U with CHETRD('U') and CUNGTR */
    clacpy("U", n, n, A, lda, V, ldu);
    chetrd("U", n, V, ldu, SD, SE, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fail_msg("CHETRD(U): INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }
    clacpy("U", n, n, V, ldu, U, ldu);
    cungtr("U", n, U, ldu, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fail_msg("CUNGTR(U): INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }

    /* CSTEDC(I): tests 22 and 23 of ZCHKST */
    memcpy(D1, SD, (size_t)n * sizeof(f32));
    memcpy(rwork, SE, (size_t)(n - 1) * sizeof(f32));
    claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);
    cstedc("I", n, D1, rwork, Z, ldu, work, lwedc, rwork + n, lrwedc,
           iwork, liwedc, &iinfo);
    if (iinfo != 0) {
        print_message("CSTEDC(I): INFO = %d\n", (int)iinfo);
        result[0] = ulpinv;
    } else {
        cstt21(n, 0, SD, SE, D1, dumma, Z, ldu, work, rwork, &result[0]);
    }

    /* CSTEDC(V) with Z = I: tests 24 and 25 of ZCHKST */
    memcpy(D1, SD, (size_t)n * sizeof(f32));
    memcpy(rwork, SE, (size_t)(n - 1) * sizeof(f32));
    claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);
    cstedc("V", n, D1, rwork, Z, ldu, work, lwedc, rwork + n, lrwedc,
           iwork, liwedc, &iinfo);
    if (iinfo != 0) {
        print_message("CSTEDC(V): INFO = %d\n", (int)iinfo);
        result[2] = ulpinv;
    } else {
        cstt21(n, 0, SD, SE, D1, dumma, Z, ldu, work, rwork, &result[2]);

        /* CSTEDC(N): test 26 of ZCHKST */
        memcpy(D2, SD, (size_t)n * sizeof(f32));
        memcpy(rwork, SE, (size_t)(n - 1) * sizeof(f32));
        cstedc("N", n, D2, rwork, Z, ldu, work, lwedc, rwork + n, lrwedc,
               iwork, liwedc, &iinfo);
        if (iinfo != 0) {
            print_message("CSTEDC(N): INFO = %d\n", (int)iinfo);
            result[4] = ulpinv;
        } else {
            result[4] = eig_compare(n, D1, D2);
        }
    }

    /* CSTEDC(V) with Z = U: A = Z D Z' */
    memcpy(D1, SD, (size_t)n * sizeof(f32));
    memcpy(rwork, SE, (size_t)(n - 1) * sizeof(f32));
    clacpy("F", n, n, U, ldu, Z, ldu);
    cstedc("V", n, D1, rwork, Z, ldu, work, lwedc, rwork + n, lrwedc,
           iwork, liwedc, &iinfo);
    if (iinfo != 0) {
        print_message("CSTEDC(V, Z = U): INFO = %d\n", (int)iinfo);
        result[5] = ulpinv;
    } else {
        chet21(1, "Upper", n, 0, A, lda, D1, dumma, Z, ldu, V, ldu, TAU,
               work, rwork, &result[5]);
    }

    /* CHEEVD(V) and CHEEVD(N) for UPLO = 'U' and 'L' (ZDRVST) */
    for (INT iuplo = 0; iuplo < 2; iuplo++) {
        const char* uplo = (iuplo == 0) ? "U" : "L";
        const INT ir = 7 + 3 * iuplo;
        const INT lwevd = (2 * n + n * n > 2 * n * n) ? 2 * n + n * n
                                                       : 2 * n * n;
        const INT lrwevd = 1 + 4 * n + 2 * n * lgn + 3 * n * n;
        const INT liwevd = 3 + 5 * n;

        clacpy("F", n, n, A, lda, Z, ldu);
        cheevd("V", uplo, n, Z, ldu, D1, work, lwevd, rwork, lrwevd, iwork,
               liwevd, &iinfo);
        if (iinfo != 0) {
            print_message("CHEEVD(V,%s): INFO = %d\n", uplo, (int)iinfo);
            result[ir] = ulpinv;
            result[ir + 1] = ulpinv;
            result[ir + 2] = ulpinv;
            continue;
        }
        chet21(1, uplo, n, 0, A, lda, D1, dumma, Z, ldu, V, ldu, TAU, work,
               rwork, &result[ir]);

        clacpy("F", n, n, A, lda, Z, ldu);
        cheevd("N", uplo, n, Z, ldu, D2, work, lwevd, rwork, lrwevd, iwork,
               liwevd, &iinfo);
        if (iinfo != 0) {
            print_message("CHEEVD(N,%s): INFO = %d\n", uplo, (int)iinfo);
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
    free(D1); free(D2); free(rwork); free(work); free(iwork);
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
    (void)_cmocka_run_group_tests("cstedc_merge", g_tests, k, NULL, NULL);
    return 0;
}
