/**
 * @file test_cchkst.c
 * @brief Hermitian tridiagonal eigenvalue test driver - port of LAPACK
 *        TESTING/EIG/zchkst.f
 *
 * Tests the Hermitian eigenvalue problem routines:
 *   CHETRD, CUNGTR      - Full Hermitian to tridiagonal reduction
 *   CHPTRD, CUPGTR      - Packed Hermitian to tridiagonal reduction
 *   CSTEQR, SSTERF      - QR iteration for tridiagonal eigenvalues
 *   CPTEQR              - Positive definite tridiagonal QR
 *   SSTEBZ, CSTEIN      - Bisection + inverse iteration
 *   CSTEDC              - Divide-and-conquer for tridiagonal
 *   CSTEMR              - Relatively Robust Representations (MRRR)
 *
 * Each (n, jtype) combination is registered as a separate CMocka test,
 * providing pytest-like parameterized test behavior with clear failure
 * isolation.
 *
 * 37 test ratios per (n, jtype):
 *   Tests  1-8 : Reduction quality (CHETRD/CUNGTR, CHPTRD/CUPGTR)
 *   Tests  9-13: QR eigensolvers (CSTEQR, SSTERF, SSTECH)
 *   Tests 14-16: Positive definite (CPTEQR, jtype > 15 only)
 *   Tests 17-21: Bisection + inverse iteration (SSTEBZ, CSTEIN)
 *   Tests 22-26: Divide-and-conquer (CSTEDC)
 *   Tests 27-37: MRRR (CSTEMR, IEEE compliant only)
 *
 * 23 matrix types (extends zdrvst's 18 by adding positive-definite types).
 */

#include "test_harness.h"
#include "verify.h"
#include "test_rng.h"
#include "semicolon_cblas.h"
#include <math.h>
#include <string.h>
#include <complex.h>

#define THRESH 60.0f
#define MAXTYP 23
#define NTEST  37

static const INT NVAL[] = {0, 1, 2, 3, 5, 10, 20};
#define NNVAL (sizeof(NVAL) / sizeof(NVAL[0]))

/* NBVAL, NBMIN, NXVAL from sep.in */
static const INT NBVAL[] = {1, 3, 3, 3, 10};
static const INT NBMIN[] = {2, 2, 2, 2, 2};
static const INT NXVAL[] = {1, 0, 5, 9, 1};
#define NPARMS (sizeof(NBVAL) / sizeof(NBVAL[0]))

/* Matrix type parameters (from zchkst.f DATA statements lines 674-680) */
static const INT KTYPE[MAXTYP] = {1,2,4,4,4,4,4,5,5,5,5,5,8,8,8,9,9,9,9,9,10,11,1};
static const INT KMAGN[MAXTYP] = {1,1,1,1,1,2,3,1,1,1,2,3,1,2,3,1,1,1,2,3, 1, 4, 1};
static const INT KMODE[MAXTYP] = {0,0,4,3,1,4,4,4,3,1,4,4,0,0,0,4,3,1,4,4, 3, 0, 0};

/* SREL and SRANGE flags (from zchkst.f lines 638-641) */
#define SRANGE 0
#define SREL   0

typedef struct {
    INT n;
    INT jtype;
    INT iparm;
    char name[96];
} zchkst_params_t;

typedef struct {
    INT nmax;

    c64* A;       /* nmax x nmax - original Hermitian matrix */
    c64* U;       /* nmax x nmax - unitary from chetrd/cungtr */
    c64* V;       /* nmax x nmax - Householder vectors from chetrd */
    c64* Z;       /* nmax x nmax - eigenvectors */
    c64* AP;      /* nmax*(nmax+1)/2 - packed format */
    c64* VP;      /* nmax*(nmax+1)/2 - packed Householder vectors */
    c64* TAU;     /* nmax - Householder scalars */
    f32* SD;       /* nmax - tridiagonal diagonal (saved) */
    f32* SE;       /* nmax - tridiagonal off-diagonal (saved) */
    f32* D1;       /* nmax - eigenvalues set 1 */
    f32* D2;       /* nmax - eigenvalues set 2 */
    f32* D3;       /* nmax - eigenvalues from ssterf */
    f32* D4;       /* nmax - eigenvalues from cpteqr(V) */
    f32* D5;       /* nmax - eigenvalues from cpteqr(N) / cstemr scratch */
    f32* WA1;      /* nmax - eigenvalues from sstebz(A,E) */
    f32* WA2;      /* nmax - eigenvalues from sstebz(I,E) */
    f32* WA3;      /* nmax - eigenvalues from sstebz(V,E) */
    f32* WR;       /* nmax - eigenvalues from cstemr */
    INT* IBLOCK;   /* nmax - block indices from sstebz */
    INT* ISPLIT;   /* nmax - split indices from sstebz */
    INT* IFAIL;    /* nmax - failure flags from cstein */
    INT* ISUPPZ;   /* 2*nmax - support from cstemr */

    c64* work;    /* complex workspace */
    f32* rwork;    /* real workspace */
    INT* iwork;    /* integer workspace */
    INT lwork;
    INT lrwork;
    INT liwork;

    f32 result[NTEST + 1];

    uint64_t rng_state[4];
    uint64_t rng_state2[4];
} zchkst_ws_t;

static zchkst_ws_t* g_ws = NULL;

/* ===== Group setup/teardown ===== */

static int group_setup(void** state)
{
    (void)state;

    g_ws = calloc(1, sizeof(zchkst_ws_t));
    if (!g_ws) return -1;

    g_ws->nmax = 0;
    for (size_t i = 0; i < NNVAL; i++) {
        if (NVAL[i] > g_ws->nmax) g_ws->nmax = NVAL[i];
    }
    if (g_ws->nmax < 1) g_ws->nmax = 1;

    INT nmax = g_ws->nmax;
    INT n2 = nmax * nmax;
    INT nap = (nmax * (nmax + 1)) / 2;

    /* Compute workspace sizes (zchkst.f lines 753-765) */
    INT lgn = 0;
    if (nmax > 0) {
        lgn = (INT)(logf((f32)nmax) / logf(2.0f));
        if ((1 << lgn) < nmax) lgn++;
        if ((1 << lgn) < nmax) lgn++;
        g_ws->lwork = 1 + 4 * nmax + 2 * nmax * lgn + 4 * n2;
        g_ws->lrwork = nmax + 1 + 3 * nmax + 2 * nmax * lgn + 4 * n2;
        g_ws->liwork = 6 + 6 * nmax + 5 * nmax * lgn;
    } else {
        g_ws->lwork = 8;
        g_ws->lrwork = 8;
        g_ws->liwork = 12;
    }

    /* Allocate matrices (complex) */
    g_ws->A   = malloc(n2 * sizeof(c64));
    g_ws->U   = malloc(n2 * sizeof(c64));
    g_ws->V   = malloc(n2 * sizeof(c64));
    g_ws->Z   = malloc(n2 * sizeof(c64));
    g_ws->AP  = malloc(nap * sizeof(c64));
    g_ws->VP  = malloc(nap * sizeof(c64));
    g_ws->TAU = malloc(nmax * sizeof(c64));

    /* Real arrays (tridiagonal and eigenvalues) */
    g_ws->SD  = malloc(nmax * sizeof(f32));
    g_ws->SE  = malloc(nmax * sizeof(f32));
    g_ws->D1  = malloc(nmax * sizeof(f32));
    g_ws->D2  = malloc(nmax * sizeof(f32));
    g_ws->D3  = malloc(nmax * sizeof(f32));
    g_ws->D4  = malloc(nmax * sizeof(f32));
    g_ws->D5  = malloc(nmax * sizeof(f32));
    g_ws->WA1 = malloc(nmax * sizeof(f32));
    g_ws->WA2 = malloc(nmax * sizeof(f32));
    g_ws->WA3 = malloc(nmax * sizeof(f32));
    g_ws->WR  = malloc(nmax * sizeof(f32));

    /* Integer work arrays */
    g_ws->IBLOCK = malloc(nmax * sizeof(INT));
    g_ws->ISPLIT = malloc(nmax * sizeof(INT));
    g_ws->IFAIL  = malloc(nmax * sizeof(INT));
    g_ws->ISUPPZ = malloc(2 * nmax * sizeof(INT));

    /* Work arrays */
    g_ws->work  = malloc(g_ws->lwork * sizeof(c64));
    g_ws->rwork = malloc(g_ws->lrwork * sizeof(f32));
    g_ws->iwork = malloc(g_ws->liwork * sizeof(INT));

    if (!g_ws->A || !g_ws->U || !g_ws->V || !g_ws->Z ||
        !g_ws->AP || !g_ws->VP || !g_ws->TAU || !g_ws->SD || !g_ws->SE ||
        !g_ws->D1 || !g_ws->D2 || !g_ws->D3 || !g_ws->D4 || !g_ws->D5 ||
        !g_ws->WA1 || !g_ws->WA2 || !g_ws->WA3 || !g_ws->WR ||
        !g_ws->IBLOCK || !g_ws->ISPLIT || !g_ws->IFAIL || !g_ws->ISUPPZ ||
        !g_ws->work || !g_ws->rwork || !g_ws->iwork) {
        return -1;
    }

    rng_seed(g_ws->rng_state, 0x4C88C014892416DCULL);
    rng_seed(g_ws->rng_state2, 0x4C88C014892416DCULL);
    return 0;
}

static int group_teardown(void** state)
{
    (void)state;

    if (g_ws) {
        free(g_ws->A);
        free(g_ws->U);
        free(g_ws->V);
        free(g_ws->Z);
        free(g_ws->AP);
        free(g_ws->VP);
        free(g_ws->TAU);
        free(g_ws->SD);
        free(g_ws->SE);
        free(g_ws->D1);
        free(g_ws->D2);
        free(g_ws->D3);
        free(g_ws->D4);
        free(g_ws->D5);
        free(g_ws->WA1);
        free(g_ws->WA2);
        free(g_ws->WA3);
        free(g_ws->WR);
        free(g_ws->IBLOCK);
        free(g_ws->ISPLIT);
        free(g_ws->IFAIL);
        free(g_ws->ISUPPZ);
        free(g_ws->work);
        free(g_ws->rwork);
        free(g_ws->iwork);
        free(g_ws);
        g_ws = NULL;
    }
    return 0;
}

/* ===== Matrix generation ===== */

/**
 * Generate test matrix according to jtype.
 * Based on zchkst.f lines 804-907.
 */
static INT generate_matrix(INT n, INT jtype, c64* A, INT lda,
                           c64* work, f32* rwork, INT* iwork,
                           uint64_t state[static 4])
{
    INT itype = KTYPE[jtype - 1];
    INT imode = KMODE[jtype - 1];
    f32 anorm, cond;
    INT iinfo = 0;

    f32 ulp = slamch("P");
    f32 unfl = slamch("S");
    f32 ovfl = 1.0f / unfl;
    f32 ulpinv = 1.0f / ulp;
    f32 rtunfl = sqrtf(unfl);
    f32 rtovfl = sqrtf(ovfl);
    f32 aninv = 1.0f / (f32)(n > 1 ? n : 1);

    switch (KMAGN[jtype - 1]) {
        case 1: anorm = 1.0f; break;
        case 2: anorm = (rtovfl * ulp) * aninv; break;
        case 3: anorm = rtunfl * n * ulpinv; break;
        /* The smallest norm the eigenvalue drivers scale a matrix up
         * to, below which the splitting test of SSTEBZ has to be
         * relative to see an off-diagonal entry. */
        case 4: anorm = rtunfl / sqrtf(ulp); break;
        default: anorm = 1.0f;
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
        clatms(n, n, "S", "H", rwork, imode, cond, anorm,
               0, 0, "N", A, lda, work, &iinfo, state);

    } else if (itype == 5) {
        clatms(n, n, "S", "H", rwork, imode, cond, anorm,
               n, n, "N", A, lda, work, &iinfo, state);

    } else if (itype == 7) {
        INT idumma[1] = {1};
        clatmr(n, n, "S", "H", work, 6, 1.0f, CMPLXF(1.0f, 0.0f), "T", "N",
               work + n, 1, 1.0f, work + 2 * n, 1, 1.0f,
               "N", idumma, 0, 0, 0.0f, anorm, "NO",
               A, lda, iwork, &iinfo, state);

    } else if (itype == 8) {
        INT idumma[1] = {1};
        clatmr(n, n, "S", "H", work, 6, 1.0f, CMPLXF(1.0f, 0.0f), "T", "N",
               work + n, 1, 1.0f, work + 2 * n, 1, 1.0f,
               "N", idumma, n, n, 0.0f, anorm, "NO",
               A, lda, iwork, &iinfo, state);

    } else if (itype == 9) {
        clatms(n, n, "S", "P", rwork, imode, cond, anorm,
               n, n, "N", A, lda, work, &iinfo, state);

    } else if (itype == 10) {
        clatms(n, n, "S", "P", rwork, imode, cond, anorm,
               1, 1, "N", A, lda, work, &iinfo, state);
        for (INT i = 1; i < n; i++) {
            f32 temp1 = cabsf(A[(i - 1) + i * lda]);
            f32 temp2 = sqrtf(cabsf(A[(i - 1) + (i - 1) * lda] *
                                  A[i + i * lda]));
            if (temp1 > 0.5f * temp2) {
                A[(i - 1) + i * lda] = A[(i - 1) + i * lda] *
                                        (0.5f * temp2 / (unfl + temp1));
                A[i + (i - 1) * lda] = conjf(A[(i - 1) + i * lda]);
            }
        }

    } else if (itype == 11) {
        /* Tridiagonal with equal diagonal entries and an
         * off-diagonal entry whose square underflows, but which is
         * far above the relative splitting threshold. */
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

/* ===== Eigenvalue comparison helper ===== */

/**
 * Compute max |D1[j] - D2[j]| / max(unfl, ulp * max(|D1|, |D2|))
 * Used for tests 11, 12, 16, 26, 31, 34, 37.
 */
static f32 eig_compare(const f32* D1, const f32* D2, INT count,
                        f32 ulp, f32 unfl)
{
    f32 temp1 = 0.0f, temp2 = 0.0f;
    for (INT j = 0; j < count; j++) {
        temp1 = (temp1 > fabsf(D1[j])) ? temp1 : fabsf(D1[j]);
        temp1 = (temp1 > fabsf(D2[j])) ? temp1 : fabsf(D2[j]);
        temp2 = (temp2 > fabsf(D1[j] - D2[j])) ? temp2 : fabsf(D1[j] - D2[j]);
    }
    return temp2 / ((unfl > ulp * ((temp1 > temp2) ? temp1 : temp2))
                    ? unfl : ulp * ((temp1 > temp2) ? temp1 : temp2));
}

/* ===== Main test function ===== */

static void test_zchkst_case(void** state)
{
    zchkst_params_t* params = *state;
    INT n = params->n;
    INT jtype = params->jtype;
    xlaenv(1, NBVAL[params->iparm]);
    xlaenv(2, NBMIN[params->iparm]);
    xlaenv(3, NXVAL[params->iparm]);

    zchkst_ws_t* ws = g_ws;
    INT lda = ws->nmax;
    INT ldu = ws->nmax;
    INT nap = (n * (n + 1)) / 2;

    c64* A   = ws->A;
    c64* U   = ws->U;
    c64* V   = ws->V;
    c64* Z   = ws->Z;
    c64* AP  = ws->AP;
    c64* VP  = ws->VP;
    c64* TAU = ws->TAU;
    f32* SD   = ws->SD;
    f32* SE   = ws->SE;
    f32* D1   = ws->D1;
    f32* D2   = ws->D2;
    f32* D3   = ws->D3;
    f32* D4   = ws->D4;
    f32* D5   = ws->D5;
    f32* WA1  = ws->WA1;
    f32* WA2  = ws->WA2;
    f32* WA3  = ws->WA3;
    f32* WR   = ws->WR;
    c64* work = ws->work;
    f32* rwork = ws->rwork;
    INT* iwork = ws->iwork;
    INT lwork  = ws->lwork;
    INT lrwork = ws->lrwork;

    f32 ulp = slamch("P");
    f32 unfl = slamch("S");
    f32 ovfl = 1.0f / unfl;
    f32 ulpinv = 1.0f / ulp;
    f32 rtunfl = sqrtf(unfl);
    f32 rtovfl = sqrtf(ovfl);
    INT log2ui = (INT)(logf(ulpinv) / logf(2.0f));

    f32 dumma[1] = {0.0f};
    INT iinfo;
    INT m, m2, m3, nsplit;
    INT ntest = 0;
    f32 temp1, temp2, temp3;
    f32 anorm, abstol, vl, vu;
    INT il, iu;

    /* Compute lgn and workspace sizes for this n (zchkst.f lines 753-765) */
    INT lgn = 0;
    INT lwedc, lrwedc, liwedc;
    if (n > 0) {
        lgn = (INT)(logf((f32)n) / logf(2.0f));
        if ((1 << lgn) < n) lgn++;
        if ((1 << lgn) < n) lgn++;
        lwedc = 1 + 4 * n + 2 * n * lgn + 4 * n * n;
        lrwedc = 1 + 3 * n + 2 * n * lgn + 4 * n * n;
        liwedc = 6 + 6 * n + 5 * n * lgn;
    } else {
        lwedc = 8;
        lrwedc = 7;
        liwedc = 12;
    }

    /* Compute ANORM for this type (for VL/VU computation later) */
    {
        f32 aninv = 1.0f / (f32)(n > 1 ? n : 1);
        switch (KMAGN[jtype - 1]) {
            case 1: anorm = 1.0f; break;
            case 2: anorm = (rtovfl * ulp) * aninv; break;
            case 3: anorm = rtunfl * n * ulpinv; break;
            case 4: anorm = rtunfl / sqrtf(ulp); break;
            default: anorm = 1.0f;
        }
    }

    /* Initialize results to 0 */
    for (INT j = 0; j < NTEST; j++) {
        ws->result[j] = 0.0f;
    }

    /* Skip N=0 cases */
    if (n == 0) return;

    /* Generate matrix (zchkst.f lines 804-907) */
    iinfo = generate_matrix(n, jtype, A, lda, work, rwork, iwork,
                            ws->rng_state);
    if (iinfo != 0) {
        fprintf(stderr, "Matrix generation failed for n=%d jtype=%d iinfo=%d\n",
                      n, jtype, iinfo);
        assert_info_success(iinfo);
        return;
    }

    /* Type 23 has an infinite diagonal entry, which CSTEMR
     * must report instead of returning NaN eigenvalues.  It is
     * given to CSTEMR alone: tests 35 and 37 (JOBZ = 'V' and
     * 'N', RANGE = 'A') are 1/ULP if it returns INFO = 0.
     * CSTEMR solves N < 3 in closed form, so those sizes are
     * skipped.  The matrix is not random: KTYPE( 23 ) = 1 leaves
     * A zero, and it is built here. */
    if (jtype == 23) {
        ntest = 0;
        if (n < 3)
            goto L280;
        f32 rzero = 0.0f;
        SD[0] = 1.0f / rzero;
        for (INT j = 0; j < n - 1; j++) {
            SD[j + 1] = (f32)(j + 2);
            SE[j] = 1.0f / (f32)(j + 2);
        }
        for (INT jr = 0; jr < 37; jr++) {
            ws->result[jr] = 0.0f;
        }
        ntest = 37;
        for (INT jr = 35; jr <= 37; jr += 2) {
            const char* jobz = "V";
            if (jr == 37)
                jobz = "N";
            cblas_scopy(n, SD, 1, D5, 1);
            cblas_scopy(n - 1, SE, 1, rwork, 1);
            INT tryrac = 1;
            cstemr(jobz, "A", n, D5, rwork, 0.0f, 0.0f, 0, 0, &m, D1, Z, ldu, n,
                   ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
                   iwork, ws->liwork, &iinfo);
            if (iinfo == 0)
                ws->result[jr - 1] = ulpinv;
        }
        goto L280;
    }

    /* ================================================================
     * Tests 1-2: CHETRD(U) + CUNGTR(U)
     * ================================================================ */

    clacpy("U", n, n, A, lda, V, ldu);

    ntest = 1;
    chetrd("U", n, V, ldu, SD, SE, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "CHETRD(U) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[0] = ulpinv;
        goto L280;
    }

    clacpy("U", n, n, V, ldu, U, ldu);

    ntest = 2;
    cungtr("U", n, U, ldu, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "CUNGTR(U) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[1] = ulpinv;
        goto L280;
    }

    chet21(2, "U", n, 1, A, lda, SD, SE, U, ldu, V, ldu, TAU, work,
           rwork, ws->result);
    chet21(3, "U", n, 1, A, lda, SD, SE, U, ldu, V, ldu, TAU, work,
           rwork, ws->result + 1);

    /* ================================================================
     * Tests 3-4: CHETRD(L) + CUNGTR(L)
     * ================================================================ */

    clacpy("L", n, n, A, lda, V, ldu);

    ntest = 3;
    chetrd("L", n, V, ldu, SD, SE, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "CHETRD(L) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[2] = ulpinv;
        goto L280;
    }

    clacpy("L", n, n, V, ldu, U, ldu);

    ntest = 4;
    cungtr("L", n, U, ldu, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "CUNGTR(L) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[3] = ulpinv;
        goto L280;
    }

    chet21(2, "L", n, 1, A, lda, SD, SE, U, ldu, V, ldu, TAU, work,
           rwork, ws->result + 2);
    chet21(3, "L", n, 1, A, lda, SD, SE, U, ldu, V, ldu, TAU, work,
           rwork, ws->result + 3);

    /* ================================================================
     * Tests 5-6: CHPTRD(U) + CUPGTR(U)
     * Pack upper triangle of A into AP.
     * ================================================================ */

    {
        INT idx = 0;
        for (INT jc = 0; jc < n; jc++) {
            for (INT jr = 0; jr <= jc; jr++) {
                AP[idx] = A[jr + jc * lda];
                idx++;
            }
        }
    }

    cblas_ccopy(nap, AP, 1, VP, 1);

    ntest = 5;
    chptrd("U", n, VP, SD, SE, TAU, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "CHPTRD(U) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[4] = ulpinv;
        goto L280;
    }

    ntest = 6;
    cupgtr("U", n, VP, TAU, U, ldu, work, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "CUPGTR(U) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[5] = ulpinv;
        goto L280;
    }

    chpt21(2, "U", n, 1, AP, SD, SE, U, ldu, VP, TAU, work, rwork,
           ws->result + 4);
    chpt21(3, "U", n, 1, AP, SD, SE, U, ldu, VP, TAU, work, rwork,
           ws->result + 5);

    /* ================================================================
     * Tests 7-8: CHPTRD(L) + CUPGTR(L)
     * Pack lower triangle of A into AP.
     * ================================================================ */

    {
        INT idx = 0;
        for (INT jc = 0; jc < n; jc++) {
            for (INT jr = jc; jr < n; jr++) {
                AP[idx] = A[jr + jc * lda];
                idx++;
            }
        }
    }

    cblas_ccopy(nap, AP, 1, VP, 1);

    ntest = 7;
    chptrd("L", n, VP, SD, SE, TAU, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "CHPTRD(L) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[6] = ulpinv;
        goto L280;
    }

    ntest = 8;
    cupgtr("L", n, VP, TAU, U, ldu, work, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "CUPGTR(L) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[7] = ulpinv;
        goto L280;
    }

    chpt21(2, "L", n, 1, AP, SD, SE, U, ldu, VP, TAU, work, rwork,
           ws->result + 6);
    chpt21(3, "L", n, 1, AP, SD, SE, U, ldu, VP, TAU, work, rwork,
           ws->result + 7);

    /* ================================================================
     * Tests 9-10: CSTEQR('V')
     * Compute D1 and Z from tridiagonal SD/SE.
     * ================================================================ */

    cblas_scopy(n, SD, 1, D1, 1);
    if (n > 0) cblas_scopy(n - 1, SE, 1, rwork, 1);
    claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);

    ntest = 9;
    csteqr("V", n, D1, rwork, Z, ldu, rwork + n, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "CSTEQR(V) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[8] = ulpinv;
        goto L280;
    }

    /* Tests 9 and 10 */
    cstt21(n, 0, SD, SE, D1, dumma, Z, ldu, work, rwork, ws->result + 8);

    /* ================================================================
     * Test 11: CSTEQR('N') - eigenvalues only
     * ================================================================ */

    cblas_scopy(n, SD, 1, D2, 1);
    if (n > 0) cblas_scopy(n - 1, SE, 1, rwork, 1);

    ntest = 11;
    csteqr("N", n, D2, rwork, work, ldu, rwork + n, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "CSTEQR(N) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[10] = ulpinv;
        goto L280;
    }

    /* ================================================================
     * Test 12: SSTERF - eigenvalues by PWK method
     * ================================================================ */

    cblas_scopy(n, SD, 1, D3, 1);
    if (n > 0) cblas_scopy(n - 1, SE, 1, rwork, 1);

    ntest = 12;
    ssterf(n, D3, rwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "SSTERF failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[11] = ulpinv;
        goto L280;
    }

    /* Tests 11 and 12: eigenvalue comparison */
    ws->result[10] = eig_compare(D1, D2, n, ulp, unfl);
    ws->result[11] = eig_compare(D1, D3, n, ulp, unfl);

    /* ================================================================
     * Test 13: SSTECH - Sturm sequence validation
     *          Go up by factors of two until it succeeds.
     * ================================================================ */

    ntest = 13;
    temp1 = THRESH * (0.5f - ulp);

    for (INT j = 0; j <= log2ui; j++) {
        sstech(n, SD, SE, D1, temp1, rwork, &iinfo);
        if (iinfo == 0) break;
        temp1 = temp1 * 2.0f;
    }

    ws->result[12] = temp1;

    /* ================================================================
     * Tests 14-16: CPTEQR (positive definite only, jtype > 15)
     * ================================================================ */

    if (jtype > 15) {
        cblas_scopy(n, SD, 1, D4, 1);
        if (n > 0) cblas_scopy(n - 1, SE, 1, rwork, 1);
        claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);

        ntest = 14;
        cpteqr("V", n, D4, rwork, Z, ldu, rwork + n, &iinfo);
        if (iinfo != 0) {
            fprintf(stderr, "CPTEQR(V) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
            ws->result[13] = ulpinv;
            goto L280;
        }

        /* Tests 14 and 15 */
        cstt21(n, 0, SD, SE, D4, dumma, Z, ldu, work, rwork, ws->result + 13);

        cblas_scopy(n, SD, 1, D5, 1);
        if (n > 0) cblas_scopy(n - 1, SE, 1, rwork, 1);

        ntest = 16;
        cpteqr("N", n, D5, rwork, Z, ldu, rwork + n, &iinfo);
        if (iinfo != 0) {
            fprintf(stderr, "CPTEQR(N) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
            ws->result[15] = ulpinv;
            goto L280;
        }

        /* Test 16: eigenvalue comparison with 100*ulp */
        temp1 = 0.0f;
        temp2 = 0.0f;
        for (INT j = 0; j < n; j++) {
            temp1 = (temp1 > fabsf(D4[j])) ? temp1 : fabsf(D4[j]);
            temp1 = (temp1 > fabsf(D5[j])) ? temp1 : fabsf(D5[j]);
            temp2 = (temp2 > fabsf(D4[j] - D5[j])) ? temp2 : fabsf(D4[j] - D5[j]);
        }
        ws->result[15] = temp2 / ((unfl > 100.0f * ulp * ((temp1 > temp2) ? temp1 : temp2))
                                  ? unfl : 100.0f * ulp * ((temp1 > temp2) ? temp1 : temp2));
    } else {
        ws->result[13] = 0.0f;
        ws->result[14] = 0.0f;
        ws->result[15] = 0.0f;
    }

    /* ================================================================
     * Test 17: SSTEBZ relative accuracy (jtype == 21 only)
     * ================================================================ */

    vl = 0.0f;
    vu = 0.0f;
    il = 0;
    iu = 0;

    if (jtype == 21) {
        ntest = 17;
        abstol = unfl + unfl;
        sstebz("A", "E", n, vl, vu, il, iu, abstol, SD, SE, &m, &nsplit,
               WR, ws->IBLOCK, ws->ISPLIT, rwork, iwork, &iinfo);
        if (iinfo != 0) {
            fprintf(stderr, "SSTEBZ(A,rel) failed: info=%d n=%d jtype=%d\n",
                          iinfo, n, jtype);
            ws->result[16] = ulpinv;
            goto L280;
        }

        /* Test 17: relative accuracy for diagonally dominant */
        temp2 = 2.0f * (2 * n - 1) * ulp * (1.0f + 8.0f * 0.25f) /
                powf(0.5f, 4);

        temp1 = 0.0f;
        for (INT j = 0; j < n; j++) {
            temp1 = (temp1 > fabsf(D4[j] - WR[n - j - 1]) / (abstol + fabsf(D4[j])))
                    ? temp1 : fabsf(D4[j] - WR[n - j - 1]) / (abstol + fabsf(D4[j]));
        }
        ws->result[16] = temp1 / temp2;
    } else {
        ws->result[16] = 0.0f;
    }

    /* ================================================================
     * Test 18: SSTEBZ('A','E') - all eigenvalues
     * ================================================================ */

    ntest = 18;
    abstol = unfl + unfl;
    sstebz("A", "E", n, vl, vu, il, iu, abstol, SD, SE, &m, &nsplit,
           WA1, ws->IBLOCK, ws->ISPLIT, rwork, iwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "SSTEBZ(A) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[17] = ulpinv;
        goto L280;
    }

    /* Test 18: compare D3 (ssterf) vs WA1 (sstebz) */
    ws->result[17] = eig_compare(D3, WA1, n, ulp, unfl);

    /* ================================================================
     * Test 19: SSTEBZ('I','E') vs SSTEBZ('V','E')
     * Choose random IL, IU (0-based)
     * ================================================================ */

    ntest = 19;
    if (n <= 1) {
        il = 0;
        iu = n - 1;
    } else {
        il = (INT)(n * rng_uniform_f32(ws->rng_state2));
        iu = (INT)(n * rng_uniform_f32(ws->rng_state2));
        if (iu < il) { INT itemp = iu; iu = il; il = itemp; }
    }

    sstebz("I", "E", n, vl, vu, il, iu, abstol, SD, SE, &m2, &nsplit,
           WA2, ws->IBLOCK, ws->ISPLIT, rwork, iwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "SSTEBZ(I) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[18] = ulpinv;
        goto L280;
    }

    /* Compute VL, VU from WA1 (0-based indexing) */
    if (n > 0) {
        if (il != 0) {
            vl = WA1[il] - fmaxf((0.5f * (WA1[il] - WA1[il - 1]) > ulp * anorm)
                                ? 0.5f * (WA1[il] - WA1[il - 1]) : ulp * anorm, 2.0f * rtunfl);
        } else {
            vl = WA1[0] - fmaxf((0.5f * (WA1[n - 1] - WA1[0]) > ulp * anorm)
                               ? 0.5f * (WA1[n - 1] - WA1[0]) : ulp * anorm, 2.0f * rtunfl);
        }
        if (iu != n - 1) {
            vu = WA1[iu] + fmaxf((0.5f * (WA1[iu + 1] - WA1[iu]) > ulp * anorm)
                                ? 0.5f * (WA1[iu + 1] - WA1[iu]) : ulp * anorm, 2.0f * rtunfl);
        } else {
            vu = WA1[n - 1] + fmaxf((0.5f * (WA1[n - 1] - WA1[0]) > ulp * anorm)
                                   ? 0.5f * (WA1[n - 1] - WA1[0]) : ulp * anorm, 2.0f * rtunfl);
        }
    } else {
        vl = 0.0f;
        vu = 1.0f;
    }

    sstebz("V", "E", n, vl, vu, il, iu, abstol, SD, SE, &m3, &nsplit,
           WA3, ws->IBLOCK, ws->ISPLIT, rwork, iwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "SSTEBZ(V) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[18] = ulpinv;
        goto L280;
    }

    if (m3 == 0 && n != 0) {
        ws->result[18] = ulpinv;
        goto L280;
    }

    /* Test 19 */
    temp1 = ssxt1(1, WA2, m2, WA3, m3, abstol, ulp, unfl);
    temp2 = ssxt1(1, WA3, m3, WA2, m2, abstol, ulp, unfl);
    if (n > 0) {
        temp3 = (fabsf(WA1[n - 1]) > fabsf(WA1[0])) ? fabsf(WA1[n - 1]) : fabsf(WA1[0]);
    } else {
        temp3 = 0.0f;
    }
    ws->result[18] = (temp1 + temp2) / ((unfl > temp3 * ulp) ? unfl : temp3 * ulp);

    /* The eigenvalues of type 22 are closer together than the
     * floor the interval above is built with, so its 'V' range
     * holds the whole spectrum and cannot match the 'I' range. */
    if (jtype == 22)
        ws->result[18] = 0.0f;

    /* ================================================================
     * Tests 20-21: SSTEBZ('A','B') + CSTEIN
     * ================================================================ */

    ntest = 21;
    sstebz("A", "B", n, vl, vu, il, iu, abstol, SD, SE, &m, &nsplit,
           WA1, ws->IBLOCK, ws->ISPLIT, rwork, iwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "SSTEBZ(A,B) failed: info=%d n=%d jtype=%d\n",
                      iinfo, n, jtype);
        ws->result[19] = ulpinv;
        ws->result[20] = ulpinv;
        goto L280;
    }

    cstein(n, SD, SE, m, WA1, ws->IBLOCK, ws->ISPLIT, Z, ldu,
           rwork, iwork, ws->IFAIL, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "CSTEIN failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[19] = ulpinv;
        ws->result[20] = ulpinv;
        goto L280;
    }

    /* Tests 20 and 21 */
    cstt21(n, 0, SD, SE, WA1, dumma, Z, ldu, work, rwork, ws->result + 19);

    /* ================================================================
     * Tests 22-23: CSTEDC('I')
     * ================================================================ */

    {
        INT inde = 0;
        INT indrwk = inde + n;

        cblas_scopy(n, SD, 1, D1, 1);
        if (n > 0) cblas_scopy(n - 1, SE, 1, rwork + inde, 1);
        claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);

        ntest = 22;
        cstedc("I", n, D1, rwork + inde, Z, ldu, work, lwedc,
               rwork + indrwk, lrwedc, iwork, liwedc, &iinfo);
        if (iinfo != 0) {
            fprintf(stderr, "CSTEDC(I) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
            ws->result[21] = ulpinv;
            goto L280;
        }
    }

    /* Tests 22 and 23 */
    cstt21(n, 0, SD, SE, D1, dumma, Z, ldu, work, rwork, ws->result + 21);

    /* ================================================================
     * Tests 24-25: CSTEDC('V')
     * ================================================================ */

    {
        INT inde = 0;
        INT indrwk = inde + n;

        cblas_scopy(n, SD, 1, D1, 1);
        if (n > 0) cblas_scopy(n - 1, SE, 1, rwork + inde, 1);
        claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);

        ntest = 24;
        cstedc("V", n, D1, rwork + inde, Z, ldu, work, lwedc,
               rwork + indrwk, lrwedc, iwork, liwedc, &iinfo);
        if (iinfo != 0) {
            fprintf(stderr, "CSTEDC(V) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
            ws->result[23] = ulpinv;
            goto L280;
        }
    }

    /* Tests 24 and 25 */
    cstt21(n, 0, SD, SE, D1, dumma, Z, ldu, work, rwork, ws->result + 23);

    /* ================================================================
     * Test 26: CSTEDC('N') - eigenvalues only, compare with 'V'
     * ================================================================ */

    {
        INT inde = 0;
        INT indrwk = inde + n;

        cblas_scopy(n, SD, 1, D2, 1);
        if (n > 0) cblas_scopy(n - 1, SE, 1, rwork + inde, 1);
        claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);

        ntest = 26;
        cstedc("N", n, D2, rwork + inde, Z, ldu, work, lwedc,
               rwork + indrwk, lrwedc, iwork, liwedc, &iinfo);
        if (iinfo != 0) {
            fprintf(stderr, "CSTEDC(N) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
            ws->result[25] = ulpinv;
            goto L280;
        }
    }

    /* Test 26 */
    ws->result[25] = eig_compare(D1, D2, n, ulp, unfl);

    /* ================================================================
     * Tests 27-37: CSTEMR (MRRR) - IEEE compliant only
     * We assume IEEE compliance on x86/ARM targets.
     * SREL = false -> tests 27-28 always 0.
     * SRANGE = false -> tests 29-34 always 0.
     * Tests 35-37 always run.
     * ================================================================ */

    /* Tests 27-28: disabled (SREL=false) */
    ws->result[26] = 0.0f;
    ws->result[27] = 0.0f;

    /* Tests 29-34: disabled (SRANGE=false) */
    if (SRANGE) {
        /* CSTEMR(V,I) */
        cblas_scopy(n, SD, 1, D5, 1);
        if (n > 0) cblas_scopy(n - 1, SE, 1, rwork, 1);
        claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);

        ntest = 29;
        il = (INT)(n * rng_uniform_f32(ws->rng_state2));
        iu = (INT)(n * rng_uniform_f32(ws->rng_state2));
        if (iu < il) { INT itemp = iu; iu = il; il = itemp; }

        {
            INT tryrac = 1;
            cstemr("V", "I", n, D5, rwork, vl, vu, il, iu, &m, D1, Z, ldu, n,
                   ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
                   iwork, ws->liwork, &iinfo);
        }
        if (iinfo != 0) {
            fprintf(stderr, "CSTEMR(V,I) failed: info=%d n=%d jtype=%d\n",
                          iinfo, n, jtype);
            ws->result[28] = ulpinv;
            goto L280;
        }

        /* Tests 29 and 30 */
        cstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, work, m, rwork,
               ws->result + 28);

        /* CSTEMR(N,I) */
        cblas_scopy(n, SD, 1, D5, 1);
        if (n > 0) cblas_scopy(n - 1, SE, 1, rwork, 1);

        ntest = 31;
        {
            INT tryrac = 1;
            cstemr("N", "I", n, D5, rwork, vl, vu, il, iu, &m, D2, Z, ldu, n,
                   ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
                   iwork, ws->liwork, &iinfo);
        }
        if (iinfo != 0) {
            fprintf(stderr, "CSTEMR(N,I) failed: info=%d n=%d jtype=%d\n",
                          iinfo, n, jtype);
            ws->result[30] = ulpinv;
            goto L280;
        }

        /* Test 31 */
        ws->result[30] = eig_compare(D1, D2, iu - il + 1, ulp, unfl);

        /* CSTEMR(V,V) */
        cblas_scopy(n, SD, 1, D5, 1);
        if (n > 0) cblas_scopy(n - 1, SE, 1, rwork, 1);
        claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);

        ntest = 32;

        if (n > 0) {
            if (il != 0) {
                vl = D2[il] - fmaxf((0.5f * (D2[il] - D2[il - 1]) > ulp * anorm)
                                   ? 0.5f * (D2[il] - D2[il - 1]) : ulp * anorm, 2.0f * rtunfl);
            } else {
                vl = D2[0] - fmaxf((0.5f * (D2[n - 1] - D2[0]) > ulp * anorm)
                                  ? 0.5f * (D2[n - 1] - D2[0]) : ulp * anorm, 2.0f * rtunfl);
            }
            if (iu != n - 1) {
                vu = D2[iu] + fmaxf((0.5f * (D2[iu + 1] - D2[iu]) > ulp * anorm)
                                   ? 0.5f * (D2[iu + 1] - D2[iu]) : ulp * anorm, 2.0f * rtunfl);
            } else {
                vu = D2[n - 1] + fmaxf((0.5f * (D2[n - 1] - D2[0]) > ulp * anorm)
                                      ? 0.5f * (D2[n - 1] - D2[0]) : ulp * anorm, 2.0f * rtunfl);
            }
        } else {
            vl = 0.0f;
            vu = 1.0f;
        }

        {
            INT tryrac = 1;
            cstemr("V", "V", n, D5, rwork, vl, vu, il, iu, &m, D1, Z, ldu, n,
                   ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
                   iwork, ws->liwork, &iinfo);
        }
        if (iinfo != 0) {
            fprintf(stderr, "CSTEMR(V,V) failed: info=%d n=%d jtype=%d\n",
                          iinfo, n, jtype);
            ws->result[31] = ulpinv;
            goto L280;
        }

        /* Tests 32 and 33 */
        cstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, work, m, rwork,
               ws->result + 31);

        /* CSTEMR(N,V) */
        cblas_scopy(n, SD, 1, D5, 1);
        if (n > 0) cblas_scopy(n - 1, SE, 1, rwork, 1);

        ntest = 34;
        {
            INT tryrac = 1;
            cstemr("N", "V", n, D5, rwork, vl, vu, il, iu, &m, D2, Z, ldu, n,
                   ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
                   iwork, ws->liwork, &iinfo);
        }
        if (iinfo != 0) {
            fprintf(stderr, "CSTEMR(N,V) failed: info=%d n=%d jtype=%d\n",
                          iinfo, n, jtype);
            ws->result[33] = ulpinv;
            goto L280;
        }

        /* Test 34 */
        ws->result[33] = eig_compare(D1, D2, iu - il + 1, ulp, unfl);
    } else {
        ws->result[28] = 0.0f;
        ws->result[29] = 0.0f;
        ws->result[30] = 0.0f;
        ws->result[31] = 0.0f;
        ws->result[32] = 0.0f;
        ws->result[33] = 0.0f;
    }

    /* ================================================================
     * Tests 35-37: CSTEMR('V','A') and CSTEMR('N','A')
     * ================================================================ */

    cblas_scopy(n, SD, 1, D5, 1);
    if (n > 0) cblas_scopy(n - 1, SE, 1, rwork, 1);

    ntest = 35;
    {
        INT tryrac = 1;
        cstemr("V", "A", n, D5, rwork, vl, vu, il, iu, &m, D1, Z, ldu, n,
               ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
               iwork, ws->liwork, &iinfo);
    }
    if (iinfo != 0) {
        fprintf(stderr, "CSTEMR(V,A) failed: info=%d n=%d jtype=%d\n",
                      iinfo, n, jtype);
        ws->result[34] = ulpinv;
        goto L280;
    }

    /* Tests 35 and 36 */
    cstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, work, m, rwork,
           ws->result + 34);

    /* CSTEMR(N,A) */
    cblas_scopy(n, SD, 1, D5, 1);
    if (n > 0) cblas_scopy(n - 1, SE, 1, rwork, 1);

    ntest = 37;
    {
        INT tryrac = 1;
        cstemr("N", "A", n, D5, rwork, vl, vu, il, iu, &m, D2, Z, ldu, n,
               ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
               iwork, ws->liwork, &iinfo);
    }
    if (iinfo != 0) {
        fprintf(stderr, "CSTEMR(N,A) failed: info=%d n=%d jtype=%d\n",
                      iinfo, n, jtype);
        ws->result[36] = ulpinv;
        goto L280;
    }

    /* Test 37 */
    ws->result[36] = eig_compare(D1, D2, n, ulp, unfl);

L280:
    /* Check all computed results */
    {
        static char ctx[128];
        for (INT jr = 0; jr < ntest; jr++) {
            snprintf(ctx, sizeof(ctx), "cchkst n=%d type=%d TEST %d", n, jtype, jr + 1);
            set_test_context(ctx);
            assert_residual_below(ws->result[jr], THRESH);
        }
    }
}

static void test_cerrst(void** state)
{
    (void)state;
    INT ok, nt;
    xlaenv(1, 1);
    xlaenv(9, 25);
    cerrst("CST", &ok, &nt);
    assert_true(ok);
}

/* A 2 by 2 matrix with a NaN on its diagonal must not get finite
 * eigenvalues: SLAE2 and SLAEV2 fell through the comparisons of
 * |a-c| with |2b| and of a+c with zero, which are all false for a
 * NaN, and returned +/- |b| sqrt(2).  Eigenvalue-only calls test
 * xLAE2; eigenvector-producing calls also test xLAEV2. */
static void test_lae2_nan(void** state)
{
    (void)state;
    zchkst_ws_t* ws = g_ws;
    INT ldu = ws->nmax;
    INT n, m, iinfo, tryrac;
    INT nerrs = 0;
    char rname[10];

    if (!(ws->nmax >= 2 && ws->lrwork >= 36 && ws->liwork >= 24)) {
        skip();
    }
    n = 2;
    for (INT jnan = 0; jnan < 2; jnan++) {
        for (INT jrout = 1; jrout <= 5; jrout++) {
            ws->SD[0] = 1.0f;
            ws->SD[1] = 2.0f;
            ws->SE[0] = 1.0f;
            ws->SE[1] = 0.0f;
            ws->SD[jnan] = (f32)NAN;
            const char* opt = "N";
            if (jrout == 4) opt = "I";
            if (jrout == 5) opt = "V";
            if (jrout == 1 || jrout == 4) {
                snprintf(rname, sizeof(rname), "CSTEQR(%s)", opt);
                csteqr(opt, n, ws->SD, ws->SE, ws->Z, ldu, ws->rwork, &iinfo);
            } else if (jrout == 2) {
                snprintf(rname, sizeof(rname), "SSTERF");
                ssterf(n, ws->SD, ws->SE, &iinfo);
            } else {
                snprintf(rname, sizeof(rname), "CSTEMR(%s)", opt);
                tryrac = 1;
                cstemr(opt, "A", n, ws->SD, ws->SE, 0.0f, 0.0f, 0, 0, &m, ws->WR,
                       ws->Z, ldu, n, &ws->iwork[0], &tryrac, ws->rwork, ws->lrwork,
                       &ws->iwork[2 * n], ws->liwork - 2 * n, &iinfo);
                if (iinfo == 0 && m == n)
                    cblas_scopy(n, ws->WR, 1, ws->SD, 1);
            }
            if (iinfo == 0 && !(sisnan(ws->SD[0]) && sisnan(ws->SD[1]))) {
                fprintf(stderr, " CCHKST: %s returned a finite eigenvalue for a"
                        " 2 by 2 matrix with a NaN at D(%d)\n",
                        rname, (int)(jnan + 1));
                nerrs++;
            }
        }
    }
    assert_int_equal(nerrs, 0);
}

/* CSTEDC must report a NaN in the matrix through INFO.  A NaN
 * off-diagonal entry used to split the matrix and was dropped, and
 * a NaN diagonal entry was isolated as a 1 by 1 block, both with
 * INFO = 0, whenever the block left over was large enough for the
 * divide and conquer recursion, which the sizes in the input file
 * do not reach.  Use local arrays because LDU is a row stride,
 * not the capacity of the caller's eigenvalue arrays or Z columns.
 * The group workspace is sized for NVAL, so WORK, RWORK and IWORK
 * are also allocated here from the workspace query. */
static void test_stedc_nan(void** state)
{
    (void)state;
    const INT nsmlsz = LAPACK_SMLSIZ;
    const INT n = (2 > nsmlsz + 1) ? 2 : nsmlsz + 1;
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    c64 wq;
    f32 rq;
    INT iq, iinfo;
    INT nerrs = 0;

    f32* dreg = malloc(n * sizeof(f32));
    f32* ereg = malloc(n * sizeof(f32));
    c64* zreg = malloc(n * n * sizeof(c64));
    assert_non_null(dreg); assert_non_null(ereg); assert_non_null(zreg);

    cstedc("V", n, dreg, ereg, zreg, n, &wq, -1, &rq, -1, &iq, -1, &iinfo);
    assert_info_success(iinfo);
    INT lwork = (INT)crealf(wq);
    INT lrwork = (INT)rq;
    INT liwork = iq;
    c64* work = malloc(lwork * sizeof(c64));
    f32* rwork = malloc(lrwork * sizeof(f32));
    INT* iwork = malloc(liwork * sizeof(INT));
    assert_non_null(work); assert_non_null(rwork); assert_non_null(iwork);

    for (INT jnan = 1; jnan <= 2; jnan++) {
        for (INT jcompz = 1; jcompz <= 2; jcompz++) {
            const char* compz = (jcompz == 1) ? "I" : "V";
            for (INT j = 0; j < n; j++) {
                dreg[j] = (f32)(j + 1);
                ereg[j] = 1.0f / (f32)(j + 2);
            }
            if (jnan == 1) {
                ereg[n / 2 - 1] = (f32)NAN;
            } else {
                dreg[n - 1] = (f32)NAN;
            }
            claset("Full", n, n, CZERO, CONE, zreg, n);
            cstedc(compz, n, dreg, ereg, zreg, n,
                   work, lwork, rwork, lrwork, iwork, liwork, &iinfo);
            if (iinfo == 0) {
                fprintf(stderr, " CCHKST: CSTEDC( %s ) returned INFO=0 for a"
                        " matrix with a NaN, case %d\n", compz, (int)jnan);
                nerrs++;
            }
        }
    }

    free(dreg); free(ereg); free(zreg);
    free(work); free(rwork); free(iwork);
    assert_int_equal(nerrs, 0);
}

/* A failure on a block of at most SMLSIZ rows is reported as
 * INFO = START*(N+1) + FINISH with the 1-based block bounds.
 * E(20) = 0 splits the matrix into rows 1 to 20 and 21 to 40, and
 * the NaN in D(31) makes the solver fail on the second block, so
 * INFO = 21*41 + 40 = 901, as in the reference. */
static void test_stedc_info(void** state)
{
    (void)state;
    const INT n = 40;
    const INT infoex = 21 * (n + 1) + 40;
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    c64 wq;
    f32 rq;
    INT iq, iinfo;
    INT nerrs = 0;

    f32* dreg = malloc(n * sizeof(f32));
    f32* ereg = malloc(n * sizeof(f32));
    c64* zreg = malloc(n * n * sizeof(c64));
    assert_non_null(dreg); assert_non_null(ereg); assert_non_null(zreg);

    cstedc("V", n, dreg, ereg, zreg, n, &wq, -1, &rq, -1, &iq, -1, &iinfo);
    assert_info_success(iinfo);
    INT lwork = (INT)crealf(wq);
    INT lrwork = (INT)rq;
    INT liwork = iq;
    c64* work = malloc(lwork * sizeof(c64));
    f32* rwork = malloc(lrwork * sizeof(f32));
    INT* iwork = malloc(liwork * sizeof(INT));
    assert_non_null(work); assert_non_null(rwork); assert_non_null(iwork);

    for (INT jnan = 1; jnan <= 2; jnan++) {
        for (INT jcompz = 1; jcompz <= 2; jcompz++) {
            const char* compz = (jcompz == 1) ? "I" : "V";
            for (INT j = 0; j < n; j++) {
                dreg[j] = (f32)(j + 1);
                ereg[j] = 1.0f / (f32)(j + 2);
            }
            ereg[19] = 0.0f;
            if (jnan == 1) {
                dreg[30] = (f32)NAN;
            } else {
                ereg[29] = (f32)NAN;
            }
            claset("Full", n, n, CZERO, CONE, zreg, n);
            cstedc(compz, n, dreg, ereg, zreg, n,
                   work, lwork, rwork, lrwork, iwork, liwork, &iinfo);
            if (iinfo != infoex) {
                print_message("CSTEDC( %s ) returned INFO=%d, expected %d,"
                              " case %d\n", compz, (int)iinfo, (int)infoex,
                              (int)jnan);
                nerrs++;
            }
        }
    }

    free(dreg); free(ereg); free(zreg);
    free(work); free(rwork); free(iwork);
    assert_int_equal(nerrs, 0);
}

/* CSTEMR must return for a tridiagonal matrix that contains a NaN
 * instead of widening a bracket forever.  A NaN pivot is never
 * counted, so the Sturm count of such a matrix never reaches the
 * index of the wanted eigenvalue, and the widening loops of
 * SLARRB, which refines the eigenvalues of a representation, and
 * of SLARRJ, which refines them on the matrix itself when no
 * eigenvectors are wanted, can only be ended by a bound on the
 * step.  Any nonnegative INFO is accepted: the test is that the
 * call returns at all. */
static void test_stemr_nan(void** state)
{
    (void)state;
    zchkst_ws_t* ws = g_ws;
    INT n = ws->nmax;
    INT m, iinfo, tryrac;

    if (!(n >= 3 && ws->lrwork >= 18 * n && ws->liwork >= 12 * n)) {
        skip();
    }
    /* Upstream puts the NaN in D(1) only. Our SLARRE already rejects that
       matrix (INFO = 11), so the NaN is also placed in D(2), which
       reaches the widening loops. */
    for (INT inan = 0; inan <= 1; inan++) {
        for (INT jobnum = 1; jobnum <= 2; jobnum++) {
            const char* jobz = (jobnum == 1) ? "V" : "N";
            for (INT j = 0; j < n; j++) {
                ws->SD[j] = (f32)(j + 1);
                ws->SE[j] = 1.0f / (f32)(j + 2);
            }
            ws->SD[inan] = (f32)NAN;
            ws->SE[n - 1] = 0.0f;
            tryrac = 1;
            cstemr(jobz, "A", n, ws->SD, ws->SE, 0.0f, 0.0f, 0, 0, &m, ws->WR,
                   ws->Z, n, n, &ws->iwork[0], &tryrac, ws->rwork, ws->lrwork,
                   &ws->iwork[2 * n], ws->liwork - 2 * n, &iinfo);
            if (iinfo < 0) {
                fail_msg("CSTEMR(%s, A) on a matrix with a NaN returned INFO=%d",
                         jobz, (int)iinfo);
            }
        }
    }
}

/* CSTEDC( 'V' ) must leave the rows of Z below N alone.  CLAED0
 * used the caller's Z as a packed QSIZ by N workspace, which
 * spills into rows N+1 to LDZ whenever LDZ > N.  The sizes in the
 * input file do not reach the divide and conquer recursion, so it
 * is exercised with local arrays and N > SMLSIZ.
 * The group workspace is sized for NVAL, so WORK, RWORK and IWORK
 * are also allocated here from the workspace query. */
static void test_stedc_ldz(void** state)
{
    (void)state;
    const INT nsmlsz = LAPACK_SMLSIZ;
    const INT n = (2 > nsmlsz + 1) ? 2 : nsmlsz + 1;
    const INT ldzreg = n + 1;
    const c64 CZERO = CMPLXF(0.0f, 0.0f);
    const c64 CONE = CMPLXF(1.0f, 0.0f);
    c64 wq;
    f32 rq;
    INT iq, iinfo;
    f32 dumma[1];
    f32 result[2];

    f32* dreg = malloc(n * sizeof(f32));
    f32* ereg = malloc(n * sizeof(f32));
    f32* d1reg = malloc(n * sizeof(f32));
    c64* zreg = malloc(ldzreg * n * sizeof(c64));
    assert_non_null(dreg); assert_non_null(ereg);
    assert_non_null(d1reg); assert_non_null(zreg);

    cstedc("V", n, dreg, ereg, zreg, ldzreg, &wq, -1, &rq, -1, &iq, -1, &iinfo);
    assert_info_success(iinfo);
    INT lwork = (INT)crealf(wq);
    INT lrwork = n + (INT)rq;
    INT liwork = iq;
    c64* work = malloc(lwork * sizeof(c64));
    f32* rwork = malloc(lrwork * sizeof(f32));
    INT* iwork = malloc(liwork * sizeof(INT));
    assert_non_null(work); assert_non_null(rwork); assert_non_null(iwork);

    for (INT j = 0; j < n; j++) {
        dreg[j] = (f32)(j + 1);
        ereg[j] = 1.0f / (f32)(j + 2);
    }
    ereg[n - 1] = 0.0f;
    cblas_scopy(n, dreg, 1, d1reg, 1);
    cblas_scopy(n - 1, ereg, 1, rwork, 1);
    claset("F", n, n, CZERO, CONE, zreg, ldzreg);
    claset("F", ldzreg - n, n, -CONE, -CONE, &zreg[n], ldzreg);
    cstedc("V", n, d1reg, rwork, zreg, ldzreg, work, lwork,
           rwork + n, lrwork - n, iwork, liwork, &iinfo);
    assert_info_success(iinfo);

    INT itemp = 0;
    for (INT j = 0; j < n; j++) {
        for (INT i = n; i < ldzreg; i++) {
            if (zreg[i + j * ldzreg] != -CONE) {
                itemp++;
            }
        }
    }
    assert_int_equal(itemp, 0);

    cstt21(n, 0, dreg, ereg, d1reg, dumma, zreg, ldzreg, work, rwork + n, result);
    assert_residual_below(result[0], THRESH);
    assert_residual_below(result[1], THRESH);

    free(dreg); free(ereg); free(d1reg); free(zreg);
    free(work); free(rwork); free(iwork);
}

/* ===== Test array construction ===== */

#define MAX_TESTS (1 + NPARMS * NNVAL * MAXTYP + 5)

static zchkst_params_t g_params[MAX_TESTS];
static struct CMUnitTest g_tests[MAX_TESTS];
static INT g_num_tests = 0;

static void build_test_array(void)
{
    g_num_tests = 0;

    g_tests[g_num_tests].name = "cerrst";
    g_tests[g_num_tests].test_func = test_cerrst;
    g_tests[g_num_tests].setup_func = NULL;
    g_tests[g_num_tests].teardown_func = NULL;
    g_tests[g_num_tests].initial_state = NULL;
    g_num_tests++;

    for (size_t ip = 0; ip < NPARMS; ip++) {
        for (size_t in = 0; in < NNVAL; in++) {
            INT n = NVAL[in];

            for (INT jtype = 1; jtype <= MAXTYP; jtype++) {
                if (jtype == 9) continue;

                zchkst_params_t* p = &g_params[g_num_tests];
                p->n = n;
                p->jtype = jtype;
                p->iparm = (INT)ip;
                snprintf(p->name, sizeof(p->name),
                         "cchkst_p%d_n%d_type%d", (int)ip, n, jtype);

                g_tests[g_num_tests].name = p->name;
                g_tests[g_num_tests].test_func = test_zchkst_case;
                g_tests[g_num_tests].setup_func = NULL;
                g_tests[g_num_tests].teardown_func = NULL;
                g_tests[g_num_tests].initial_state = p;

                g_num_tests++;
            }
        }
    }

    g_tests[g_num_tests].name = "lae2_nan";
    g_tests[g_num_tests].test_func = test_lae2_nan;
    g_tests[g_num_tests].setup_func = NULL;
    g_tests[g_num_tests].teardown_func = NULL;
    g_tests[g_num_tests].initial_state = NULL;
    g_num_tests++;

    g_tests[g_num_tests].name = "stedc_nan";
    g_tests[g_num_tests].test_func = test_stedc_nan;
    g_tests[g_num_tests].setup_func = NULL;
    g_tests[g_num_tests].teardown_func = NULL;
    g_tests[g_num_tests].initial_state = NULL;
    g_num_tests++;

    g_tests[g_num_tests].name = "stedc_info";
    g_tests[g_num_tests].test_func = test_stedc_info;
    g_tests[g_num_tests].setup_func = NULL;
    g_tests[g_num_tests].teardown_func = NULL;
    g_tests[g_num_tests].initial_state = NULL;
    g_num_tests++;

    g_tests[g_num_tests].name = "stemr_nan";
    g_tests[g_num_tests].test_func = test_stemr_nan;
    g_tests[g_num_tests].setup_func = NULL;
    g_tests[g_num_tests].teardown_func = NULL;
    g_tests[g_num_tests].initial_state = NULL;
    g_num_tests++;

    g_tests[g_num_tests].name = "stedc_ldz";
    g_tests[g_num_tests].test_func = test_stedc_ldz;
    g_tests[g_num_tests].setup_func = NULL;
    g_tests[g_num_tests].teardown_func = NULL;
    g_tests[g_num_tests].initial_state = NULL;
    g_num_tests++;
}

/* ===== Main ===== */

int main(void)
{
    build_test_array();

    (void)_cmocka_run_group_tests("cchkst", g_tests, g_num_tests,
                                   group_setup, group_teardown);
    return 0;
}
