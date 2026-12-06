/**
 * @file test_zstedc_merge.c
 * @brief ZSTEDC and ZHEEVD above SMLSIZ, where the divide and conquer
 *        merge runs (DLAED1/DLAED2/DLAED3 through DSTEDC for COMPZ = 'I',
 *        ZLAED7/ZLAED8/DLAED9 for COMPZ = 'V').
 *
 * The sizes in sep.in stop at N = 20, below SMLSIZ = 25, so ZCHKST and
 * ZDRVST solve every tridiagonal problem in ZSTEDC with ZSTEQR and never
 * reach the divide and conquer merge. This test runs the ZCHKST matrix
 * types of sep.in (1-8 and 10-22; type 23 is for ZSTEMR only) and two
 * tridiagonal matrices with heavy deflation from test_zstedc_deflate (here
 * types 23 and 24: diagonal entries 1, 2 or 3 with off-diagonals of size
 * 0.1*sqrt(EPS), and a zero diagonal with unit off-diagonals) at N = 30,
 * 45 and 60 (one, one and two merge levels) with:
 *
 * - the ZSTEDC tests 22-26 of ZCHKST: COMPZ = 'I' and COMPZ = 'V' with
 *   Z = I checked with ZSTT21, and COMPZ = 'N' compared with 'V';
 * - ZSTEDC with COMPZ = 'V' and Z = the ZUNGTR matrix of the reduction,
 *   checked with ZHET21 against A;
 * - the ZHEEVD tests of ZDRVST for UPLO = 'U' and 'L': JOBZ = 'V' checked
 *   with ZHET21, JOBZ = 'N' compared with 'V'.
 *
 * The tridiagonal matrix is the one ZHETRD('U') computes from A.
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

/* Matrix type parameters (from zchkst.f DATA statements) */
static const INT KTYPE[MAXTYP] = {1,2,4,4,4,4,4,5,5,5,5,5,8,8,8,9,9,9,9,9,10,11};
static const INT KMAGN[MAXTYP] = {1,1,1,1,1,2,3,1,1,1,2,3,1,2,3,1,1,1,2,3, 1, 4};
static const INT KMODE[MAXTYP] = {0,0,4,3,1,4,4,4,3,1,4,4,0,0,0,4,3,1,4,4, 3, 0};

static const char* const RNAME[NRES] = {
    "ZSTEDC(I) | S - Z D Z' |", "ZSTEDC(I) | I - Z Z' |",
    "ZSTEDC(V,Z=I) | S - Z D Z' |", "ZSTEDC(V,Z=I) | I - Z Z' |",
    "ZSTEDC(N) vs ZSTEDC(V)",
    "ZSTEDC(V,Z=U) | A - Z D Z' |", "ZSTEDC(V,Z=U) | I - Z Z' |",
    "ZHEEVD(V,U) | A - Z D Z' |", "ZHEEVD(V,U) | I - Z Z' |",
    "ZHEEVD(N,U) vs ZHEEVD(V,U)",
    "ZHEEVD(V,L) | A - Z D Z' |", "ZHEEVD(V,L) | I - Z Z' |",
    "ZHEEVD(N,L) vs ZHEEVD(V,L)",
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
 * Generate the ZCHKST test matrix of type jtype (zchkst.f, "Compute A"),
 * or the tridiagonal deflation matrices for jtype = 23 and 24.
 */
static INT generate_matrix(const INT n, const INT jtype, c128* A, const INT lda,
                           c128* work, f64* rwork, INT* iwork,
                           uint64_t state[static 4])
{
    if (jtype > MAXTYP) {
        const f64 offd = 0.1 * sqrt(dlamch("E"));
        zlaset("F", lda, n, CMPLX(0.0, 0.0), CMPLX(0.0, 0.0), A, lda);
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

    zlaset("F", lda, n, CMPLX(0.0, 0.0), CMPLX(0.0, 0.0), A, lda);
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
        zlatms(n, n, "S", "H", rwork, imode, cond, anorm, 0, 0, "N", A, lda,
               work, &iinfo, state);
    } else if (itype == 5) {
        zlatms(n, n, "S", "H", rwork, imode, cond, anorm, n, n, "N", A, lda,
               work, &iinfo, state);
    } else if (itype == 8) {
        zlatmr(n, n, "S", "H", work, 6, 1.0, CMPLX(1.0, 0.0), "T", "N",
               work + n, 1, 1.0, work + 2 * n, 1, 1.0, "N", idumma, n, n,
               0.0, anorm, "NO", A, lda, iwork, &iinfo, state);
    } else if (itype == 9) {
        zlatms(n, n, "S", "P", rwork, imode, cond, anorm, n, n, "N", A, lda,
               work, &iinfo, state);
    } else if (itype == 10) {
        zlatms(n, n, "S", "P", rwork, imode, cond, anorm, 1, 1, "N", A, lda,
               work, &iinfo, state);
        for (INT i = 1; i < n; i++) {
            const f64 temp1 = cabs(A[(i - 1) + i * lda]);
            const f64 temp2 = sqrt(cabs(A[(i - 1) + (i - 1) * lda] *
                                        A[i + i * lda]));
            if (temp1 > 0.5 * temp2) {
                A[(i - 1) + i * lda] = A[(i - 1) + i * lda] *
                                       (0.5 * temp2 / (unfl + temp1));
                A[i + (i - 1) * lda] = conj(A[(i - 1) + i * lda]);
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
 * max | D1 - D2 | / max( unfl, ulp * max( |D1|, |D2| ) ), as ZCHKST test 26.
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
    c128 wq;
    INT iinfo, lwork, lgn, lwedc, lrwedc, liwedc, nfail = 0;

    for (INT j = 0; j < NRES; j++) {
        result[j] = 0.0;
    }

    /* Workspace sizes (zchkst.f and zdrvst.f) */
    lgn = (INT)(log((f64)n) / log(2.0));
    if ((1 << lgn) < n) lgn++;
    if ((1 << lgn) < n) lgn++;
    lwedc = 1 + 4 * n + 2 * n * lgn + 4 * n * n;
    lrwedc = 1 + 3 * n + 2 * n * lgn + 4 * n * n;
    liwedc = 6 + 6 * n + 5 * n * lgn;

    c128* A = malloc((size_t)lda * n * sizeof(c128));
    c128* U = malloc((size_t)ldu * n * sizeof(c128));
    c128* V = malloc((size_t)ldu * n * sizeof(c128));
    c128* Z = malloc((size_t)ldu * n * sizeof(c128));
    c128* TAU = malloc((size_t)n * sizeof(c128));
    f64* SD = malloc((size_t)n * sizeof(f64));
    f64* SE = malloc((size_t)n * sizeof(f64));
    f64* D1 = malloc((size_t)n * sizeof(f64));
    f64* D2 = malloc((size_t)n * sizeof(f64));
    f64* rwork = malloc((size_t)(n + lrwedc) * sizeof(f64));
    INT* iwork = malloc((size_t)liwedc * sizeof(INT));
    assert_non_null(A); assert_non_null(U); assert_non_null(V);
    assert_non_null(Z); assert_non_null(TAU); assert_non_null(SD);
    assert_non_null(SE); assert_non_null(D1); assert_non_null(D2);
    assert_non_null(rwork); assert_non_null(iwork);

    /* ZHETRD and ZUNGTR workspace from their queries */
    lwork = lwedc;
    zhetrd("U", n, V, ldu, SD, SE, TAU, &wq, -1, &iinfo);
    if ((INT)creal(wq) > lwork) lwork = (INT)creal(wq);
    zungtr("U", n, U, ldu, TAU, &wq, -1, &iinfo);
    if ((INT)creal(wq) > lwork) lwork = (INT)creal(wq);
    c128* work = malloc((size_t)lwork * sizeof(c128));
    assert_non_null(work);

    rng_seed(rng_state, seed);
    iinfo = generate_matrix(n, jtype, A, lda, work, rwork, iwork, rng_state);
    if (iinfo != 0) {
        fail_msg("Generator: INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }

    /* Reduce A to tridiagonal form S = U' A U with ZHETRD('U') and ZUNGTR */
    zlacpy("U", n, n, A, lda, V, ldu);
    zhetrd("U", n, V, ldu, SD, SE, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fail_msg("ZHETRD(U): INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }
    zlacpy("U", n, n, V, ldu, U, ldu);
    zungtr("U", n, U, ldu, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fail_msg("ZUNGTR(U): INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }

    /* ZSTEDC(I): tests 22 and 23 of ZCHKST */
    memcpy(D1, SD, (size_t)n * sizeof(f64));
    memcpy(rwork, SE, (size_t)(n - 1) * sizeof(f64));
    zlaset("F", n, n, CMPLX(0.0, 0.0), CMPLX(1.0, 0.0), Z, ldu);
    zstedc("I", n, D1, rwork, Z, ldu, work, lwedc, rwork + n, lrwedc,
           iwork, liwedc, &iinfo);
    if (iinfo != 0) {
        print_message("ZSTEDC(I): INFO = %d\n", (int)iinfo);
        result[0] = ulpinv;
    } else {
        zstt21(n, 0, SD, SE, D1, dumma, Z, ldu, work, rwork, &result[0]);
    }

    /* ZSTEDC(V) with Z = I: tests 24 and 25 of ZCHKST */
    memcpy(D1, SD, (size_t)n * sizeof(f64));
    memcpy(rwork, SE, (size_t)(n - 1) * sizeof(f64));
    zlaset("F", n, n, CMPLX(0.0, 0.0), CMPLX(1.0, 0.0), Z, ldu);
    zstedc("V", n, D1, rwork, Z, ldu, work, lwedc, rwork + n, lrwedc,
           iwork, liwedc, &iinfo);
    if (iinfo != 0) {
        print_message("ZSTEDC(V): INFO = %d\n", (int)iinfo);
        result[2] = ulpinv;
    } else {
        zstt21(n, 0, SD, SE, D1, dumma, Z, ldu, work, rwork, &result[2]);

        /* ZSTEDC(N): test 26 of ZCHKST */
        memcpy(D2, SD, (size_t)n * sizeof(f64));
        memcpy(rwork, SE, (size_t)(n - 1) * sizeof(f64));
        zstedc("N", n, D2, rwork, Z, ldu, work, lwedc, rwork + n, lrwedc,
               iwork, liwedc, &iinfo);
        if (iinfo != 0) {
            print_message("ZSTEDC(N): INFO = %d\n", (int)iinfo);
            result[4] = ulpinv;
        } else {
            result[4] = eig_compare(n, D1, D2);
        }
    }

    /* ZSTEDC(V) with Z = U: A = Z D Z' */
    memcpy(D1, SD, (size_t)n * sizeof(f64));
    memcpy(rwork, SE, (size_t)(n - 1) * sizeof(f64));
    zlacpy("F", n, n, U, ldu, Z, ldu);
    zstedc("V", n, D1, rwork, Z, ldu, work, lwedc, rwork + n, lrwedc,
           iwork, liwedc, &iinfo);
    if (iinfo != 0) {
        print_message("ZSTEDC(V, Z = U): INFO = %d\n", (int)iinfo);
        result[5] = ulpinv;
    } else {
        zhet21(1, "Upper", n, 0, A, lda, D1, dumma, Z, ldu, V, ldu, TAU,
               work, rwork, &result[5]);
    }

    /* ZHEEVD(V) and ZHEEVD(N) for UPLO = 'U' and 'L' (ZDRVST) */
    for (INT iuplo = 0; iuplo < 2; iuplo++) {
        const char* uplo = (iuplo == 0) ? "U" : "L";
        const INT ir = 7 + 3 * iuplo;
        const INT lwevd = (2 * n + n * n > 2 * n * n) ? 2 * n + n * n
                                                       : 2 * n * n;
        const INT lrwevd = 1 + 4 * n + 2 * n * lgn + 3 * n * n;
        const INT liwevd = 3 + 5 * n;

        zlacpy("F", n, n, A, lda, Z, ldu);
        zheevd("V", uplo, n, Z, ldu, D1, work, lwevd, rwork, lrwevd, iwork,
               liwevd, &iinfo);
        if (iinfo != 0) {
            print_message("ZHEEVD(V,%s): INFO = %d\n", uplo, (int)iinfo);
            result[ir] = ulpinv;
            result[ir + 1] = ulpinv;
            result[ir + 2] = ulpinv;
            continue;
        }
        zhet21(1, uplo, n, 0, A, lda, D1, dumma, Z, ldu, V, ldu, TAU, work,
               rwork, &result[ir]);

        zlacpy("F", n, n, A, lda, Z, ldu);
        zheevd("N", uplo, n, Z, ldu, D2, work, lwevd, rwork, lrwevd, iwork,
               liwevd, &iinfo);
        if (iinfo != 0) {
            print_message("ZHEEVD(N,%s): INFO = %d\n", uplo, (int)iinfo);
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
    (void)_cmocka_run_group_tests("zstedc_merge", g_tests, k, NULL, NULL);
    return 0;
}
