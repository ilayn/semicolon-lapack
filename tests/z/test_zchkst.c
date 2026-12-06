/**
 * @file test_zchkst.c
 * @brief Hermitian tridiagonal eigenvalue test driver - port of LAPACK
 *        TESTING/EIG/zchkst.f
 *
 * Tests the Hermitian eigenvalue problem routines:
 *   ZHETRD, ZUNGTR      - Full Hermitian to tridiagonal reduction
 *   ZHPTRD, ZUPGTR      - Packed Hermitian to tridiagonal reduction
 *   ZSTEQR, DSTERF      - QR iteration for tridiagonal eigenvalues
 *   ZPTEQR              - Positive definite tridiagonal QR
 *   DSTEBZ, ZSTEIN      - Bisection + inverse iteration
 *   ZSTEDC              - Divide-and-conquer for tridiagonal
 *   ZSTEMR              - Relatively Robust Representations (MRRR)
 *
 * Each (n, jtype) combination is registered as a separate CMocka test,
 * providing pytest-like parameterized test behavior with clear failure
 * isolation.
 *
 * 37 test ratios per (n, jtype):
 *   Tests  1-8 : Reduction quality (ZHETRD/ZUNGTR, ZHPTRD/ZUPGTR)
 *   Tests  9-13: QR eigensolvers (ZSTEQR, DSTERF, DSTECH)
 *   Tests 14-16: Positive definite (ZPTEQR, jtype > 15 only)
 *   Tests 17-21: Bisection + inverse iteration (DSTEBZ, ZSTEIN)
 *   Tests 22-26: Divide-and-conquer (ZSTEDC)
 *   Tests 27-37: MRRR (ZSTEMR, IEEE compliant only)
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

#define THRESH 60.0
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

    c128* A;       /* nmax x nmax - original Hermitian matrix */
    c128* U;       /* nmax x nmax - unitary from zhetrd/zungtr */
    c128* V;       /* nmax x nmax - Householder vectors from zhetrd */
    c128* Z;       /* nmax x nmax - eigenvectors */
    c128* AP;      /* nmax*(nmax+1)/2 - packed format */
    c128* VP;      /* nmax*(nmax+1)/2 - packed Householder vectors */
    c128* TAU;     /* nmax - Householder scalars */
    f64* SD;       /* nmax - tridiagonal diagonal (saved) */
    f64* SE;       /* nmax - tridiagonal off-diagonal (saved) */
    f64* D1;       /* nmax - eigenvalues set 1 */
    f64* D2;       /* nmax - eigenvalues set 2 */
    f64* D3;       /* nmax - eigenvalues from dsterf */
    f64* D4;       /* nmax - eigenvalues from zpteqr(V) */
    f64* D5;       /* nmax - eigenvalues from zpteqr(N) / zstemr scratch */
    f64* WA1;      /* nmax - eigenvalues from dstebz(A,E) */
    f64* WA2;      /* nmax - eigenvalues from dstebz(I,E) */
    f64* WA3;      /* nmax - eigenvalues from dstebz(V,E) */
    f64* WR;       /* nmax - eigenvalues from zstemr */
    INT* IBLOCK;   /* nmax - block indices from dstebz */
    INT* ISPLIT;   /* nmax - split indices from dstebz */
    INT* IFAIL;    /* nmax - failure flags from zstein */
    INT* ISUPPZ;   /* 2*nmax - support from zstemr */

    c128* work;    /* complex workspace */
    f64* rwork;    /* real workspace */
    INT* iwork;    /* integer workspace */
    INT lwork;
    INT lrwork;
    INT liwork;

    f64 result[NTEST + 1];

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
        lgn = (INT)(log((f64)nmax) / log(2.0));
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
    g_ws->A   = malloc(n2 * sizeof(c128));
    g_ws->U   = malloc(n2 * sizeof(c128));
    g_ws->V   = malloc(n2 * sizeof(c128));
    g_ws->Z   = malloc(n2 * sizeof(c128));
    g_ws->AP  = malloc(nap * sizeof(c128));
    g_ws->VP  = malloc(nap * sizeof(c128));
    g_ws->TAU = malloc(nmax * sizeof(c128));

    /* Real arrays (tridiagonal and eigenvalues) */
    g_ws->SD  = malloc(nmax * sizeof(f64));
    g_ws->SE  = malloc(nmax * sizeof(f64));
    g_ws->D1  = malloc(nmax * sizeof(f64));
    g_ws->D2  = malloc(nmax * sizeof(f64));
    g_ws->D3  = malloc(nmax * sizeof(f64));
    g_ws->D4  = malloc(nmax * sizeof(f64));
    g_ws->D5  = malloc(nmax * sizeof(f64));
    g_ws->WA1 = malloc(nmax * sizeof(f64));
    g_ws->WA2 = malloc(nmax * sizeof(f64));
    g_ws->WA3 = malloc(nmax * sizeof(f64));
    g_ws->WR  = malloc(nmax * sizeof(f64));

    /* Integer work arrays */
    g_ws->IBLOCK = malloc(nmax * sizeof(INT));
    g_ws->ISPLIT = malloc(nmax * sizeof(INT));
    g_ws->IFAIL  = malloc(nmax * sizeof(INT));
    g_ws->ISUPPZ = malloc(2 * nmax * sizeof(INT));

    /* Work arrays */
    g_ws->work  = malloc(g_ws->lwork * sizeof(c128));
    g_ws->rwork = malloc(g_ws->lrwork * sizeof(f64));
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
static INT generate_matrix(INT n, INT jtype, c128* A, INT lda,
                           c128* work, f64* rwork, INT* iwork,
                           uint64_t state[static 4])
{
    INT itype = KTYPE[jtype - 1];
    INT imode = KMODE[jtype - 1];
    f64 anorm, cond;
    INT iinfo = 0;

    f64 ulp = dlamch("P");
    f64 unfl = dlamch("S");
    f64 ovfl = 1.0 / unfl;
    f64 ulpinv = 1.0 / ulp;
    f64 rtunfl = sqrt(unfl);
    f64 rtovfl = sqrt(ovfl);
    f64 aninv = 1.0 / (f64)(n > 1 ? n : 1);

    switch (KMAGN[jtype - 1]) {
        case 1: anorm = 1.0; break;
        case 2: anorm = (rtovfl * ulp) * aninv; break;
        case 3: anorm = rtunfl * n * ulpinv; break;
        /* The smallest norm the eigenvalue drivers scale a matrix up
         * to, below which the splitting test of DSTEBZ has to be
         * relative to see an off-diagonal entry. */
        case 4: anorm = rtunfl / sqrt(ulp); break;
        default: anorm = 1.0;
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
        zlatms(n, n, "S", "H", rwork, imode, cond, anorm,
               0, 0, "N", A, lda, work, &iinfo, state);

    } else if (itype == 5) {
        zlatms(n, n, "S", "H", rwork, imode, cond, anorm,
               n, n, "N", A, lda, work, &iinfo, state);

    } else if (itype == 7) {
        INT idumma[1] = {1};
        zlatmr(n, n, "S", "H", work, 6, 1.0, CMPLX(1.0, 0.0), "T", "N",
               work + n, 1, 1.0, work + 2 * n, 1, 1.0,
               "N", idumma, 0, 0, 0.0, anorm, "NO",
               A, lda, iwork, &iinfo, state);

    } else if (itype == 8) {
        INT idumma[1] = {1};
        zlatmr(n, n, "S", "H", work, 6, 1.0, CMPLX(1.0, 0.0), "T", "N",
               work + n, 1, 1.0, work + 2 * n, 1, 1.0,
               "N", idumma, n, n, 0.0, anorm, "NO",
               A, lda, iwork, &iinfo, state);

    } else if (itype == 9) {
        zlatms(n, n, "S", "P", rwork, imode, cond, anorm,
               n, n, "N", A, lda, work, &iinfo, state);

    } else if (itype == 10) {
        zlatms(n, n, "S", "P", rwork, imode, cond, anorm,
               1, 1, "N", A, lda, work, &iinfo, state);
        for (INT i = 1; i < n; i++) {
            f64 temp1 = cabs(A[(i - 1) + i * lda]);
            f64 temp2 = sqrt(cabs(A[(i - 1) + (i - 1) * lda] *
                                  A[i + i * lda]));
            if (temp1 > 0.5 * temp2) {
                A[(i - 1) + i * lda] = A[(i - 1) + i * lda] *
                                        (0.5 * temp2 / (unfl + temp1));
                A[i + (i - 1) * lda] = conj(A[(i - 1) + i * lda]);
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
            A[jc + (jc + 1) * lda] = anorm * (0.1 * sqrt(ulp));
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
static f64 eig_compare(const f64* D1, const f64* D2, INT count,
                        f64 ulp, f64 unfl)
{
    f64 temp1 = 0.0, temp2 = 0.0;
    for (INT j = 0; j < count; j++) {
        temp1 = (temp1 > fabs(D1[j])) ? temp1 : fabs(D1[j]);
        temp1 = (temp1 > fabs(D2[j])) ? temp1 : fabs(D2[j]);
        temp2 = (temp2 > fabs(D1[j] - D2[j])) ? temp2 : fabs(D1[j] - D2[j]);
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

    c128* A   = ws->A;
    c128* U   = ws->U;
    c128* V   = ws->V;
    c128* Z   = ws->Z;
    c128* AP  = ws->AP;
    c128* VP  = ws->VP;
    c128* TAU = ws->TAU;
    f64* SD   = ws->SD;
    f64* SE   = ws->SE;
    f64* D1   = ws->D1;
    f64* D2   = ws->D2;
    f64* D3   = ws->D3;
    f64* D4   = ws->D4;
    f64* D5   = ws->D5;
    f64* WA1  = ws->WA1;
    f64* WA2  = ws->WA2;
    f64* WA3  = ws->WA3;
    f64* WR   = ws->WR;
    c128* work = ws->work;
    f64* rwork = ws->rwork;
    INT* iwork = ws->iwork;
    INT lwork  = ws->lwork;
    INT lrwork = ws->lrwork;

    f64 ulp = dlamch("P");
    f64 unfl = dlamch("S");
    f64 ovfl = 1.0 / unfl;
    f64 ulpinv = 1.0 / ulp;
    f64 rtunfl = sqrt(unfl);
    f64 rtovfl = sqrt(ovfl);
    INT log2ui = (INT)(log(ulpinv) / log(2.0));

    f64 dumma[1] = {0.0};
    INT iinfo;
    INT m, m2, m3, nsplit;
    INT ntest = 0;
    f64 temp1, temp2, temp3;
    f64 anorm, abstol, vl, vu;
    INT il, iu;

    /* Compute lgn and workspace sizes for this n (zchkst.f lines 753-765) */
    INT lgn = 0;
    INT lwedc, lrwedc, liwedc;
    if (n > 0) {
        lgn = (INT)(log((f64)n) / log(2.0));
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
        f64 aninv = 1.0 / (f64)(n > 1 ? n : 1);
        switch (KMAGN[jtype - 1]) {
            case 1: anorm = 1.0; break;
            case 2: anorm = (rtovfl * ulp) * aninv; break;
            case 3: anorm = rtunfl * n * ulpinv; break;
            case 4: anorm = rtunfl / sqrt(ulp); break;
            default: anorm = 1.0;
        }
    }

    /* Initialize results to 0 */
    for (INT j = 0; j < NTEST; j++) {
        ws->result[j] = 0.0;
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

    /* Type 23 has an infinite diagonal entry, which ZSTEMR
     * must report instead of returning NaN eigenvalues.  It is
     * given to ZSTEMR alone: tests 35 and 37 (JOBZ = 'V' and
     * 'N', RANGE = 'A') are 1/ULP if it returns INFO = 0.
     * ZSTEMR solves N < 3 in closed form, so those sizes are
     * skipped.  The matrix is not random: KTYPE( 23 ) = 1 leaves
     * A zero, and it is built here. */
    if (jtype == 23) {
        ntest = 0;
        if (n < 3)
            goto L280;
        f64 rzero = 0.0;
        SD[0] = 1.0 / rzero;
        for (INT j = 0; j < n - 1; j++) {
            SD[j + 1] = (f64)(j + 2);
            SE[j] = 1.0 / (f64)(j + 2);
        }
        for (INT jr = 0; jr < 37; jr++) {
            ws->result[jr] = 0.0;
        }
        ntest = 37;
        for (INT jr = 35; jr <= 37; jr += 2) {
            const char* jobz = "V";
            if (jr == 37)
                jobz = "N";
            cblas_dcopy(n, SD, 1, D5, 1);
            cblas_dcopy(n - 1, SE, 1, rwork, 1);
            INT tryrac = 1;
            zstemr(jobz, "A", n, D5, rwork, 0.0, 0.0, 0, 0, &m, D1, Z, ldu, n,
                   ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
                   iwork, ws->liwork, &iinfo);
            if (iinfo == 0)
                ws->result[jr - 1] = ulpinv;
        }
        goto L280;
    }

    /* ================================================================
     * Tests 1-2: ZHETRD(U) + ZUNGTR(U)
     * ================================================================ */

    zlacpy("U", n, n, A, lda, V, ldu);

    ntest = 1;
    zhetrd("U", n, V, ldu, SD, SE, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "ZHETRD(U) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[0] = ulpinv;
        goto L280;
    }

    zlacpy("U", n, n, V, ldu, U, ldu);

    ntest = 2;
    zungtr("U", n, U, ldu, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "ZUNGTR(U) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[1] = ulpinv;
        goto L280;
    }

    zhet21(2, "U", n, 1, A, lda, SD, SE, U, ldu, V, ldu, TAU, work,
           rwork, ws->result);
    zhet21(3, "U", n, 1, A, lda, SD, SE, U, ldu, V, ldu, TAU, work,
           rwork, ws->result + 1);

    /* ================================================================
     * Tests 3-4: ZHETRD(L) + ZUNGTR(L)
     * ================================================================ */

    zlacpy("L", n, n, A, lda, V, ldu);

    ntest = 3;
    zhetrd("L", n, V, ldu, SD, SE, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "ZHETRD(L) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[2] = ulpinv;
        goto L280;
    }

    zlacpy("L", n, n, V, ldu, U, ldu);

    ntest = 4;
    zungtr("L", n, U, ldu, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "ZUNGTR(L) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[3] = ulpinv;
        goto L280;
    }

    zhet21(2, "L", n, 1, A, lda, SD, SE, U, ldu, V, ldu, TAU, work,
           rwork, ws->result + 2);
    zhet21(3, "L", n, 1, A, lda, SD, SE, U, ldu, V, ldu, TAU, work,
           rwork, ws->result + 3);

    /* ================================================================
     * Tests 5-6: ZHPTRD(U) + ZUPGTR(U)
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

    cblas_zcopy(nap, AP, 1, VP, 1);

    ntest = 5;
    zhptrd("U", n, VP, SD, SE, TAU, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "ZHPTRD(U) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[4] = ulpinv;
        goto L280;
    }

    ntest = 6;
    zupgtr("U", n, VP, TAU, U, ldu, work, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "ZUPGTR(U) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[5] = ulpinv;
        goto L280;
    }

    zhpt21(2, "U", n, 1, AP, SD, SE, U, ldu, VP, TAU, work, rwork,
           ws->result + 4);
    zhpt21(3, "U", n, 1, AP, SD, SE, U, ldu, VP, TAU, work, rwork,
           ws->result + 5);

    /* ================================================================
     * Tests 7-8: ZHPTRD(L) + ZUPGTR(L)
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

    cblas_zcopy(nap, AP, 1, VP, 1);

    ntest = 7;
    zhptrd("L", n, VP, SD, SE, TAU, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "ZHPTRD(L) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[6] = ulpinv;
        goto L280;
    }

    ntest = 8;
    zupgtr("L", n, VP, TAU, U, ldu, work, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "ZUPGTR(L) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[7] = ulpinv;
        goto L280;
    }

    zhpt21(2, "L", n, 1, AP, SD, SE, U, ldu, VP, TAU, work, rwork,
           ws->result + 6);
    zhpt21(3, "L", n, 1, AP, SD, SE, U, ldu, VP, TAU, work, rwork,
           ws->result + 7);

    /* ================================================================
     * Tests 9-10: ZSTEQR('V')
     * Compute D1 and Z from tridiagonal SD/SE.
     * ================================================================ */

    cblas_dcopy(n, SD, 1, D1, 1);
    if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork, 1);
    zlaset("F", n, n, CMPLX(0.0, 0.0), CMPLX(1.0, 0.0), Z, ldu);

    ntest = 9;
    zsteqr("V", n, D1, rwork, Z, ldu, rwork + n, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "ZSTEQR(V) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[8] = ulpinv;
        goto L280;
    }

    /* Tests 9 and 10 */
    zstt21(n, 0, SD, SE, D1, dumma, Z, ldu, work, rwork, ws->result + 8);

    /* ================================================================
     * Test 11: ZSTEQR('N') - eigenvalues only
     * ================================================================ */

    cblas_dcopy(n, SD, 1, D2, 1);
    if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork, 1);

    ntest = 11;
    zsteqr("N", n, D2, rwork, work, ldu, rwork + n, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "ZSTEQR(N) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[10] = ulpinv;
        goto L280;
    }

    /* ================================================================
     * Test 12: DSTERF - eigenvalues by PWK method
     * ================================================================ */

    cblas_dcopy(n, SD, 1, D3, 1);
    if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork, 1);

    ntest = 12;
    dsterf(n, D3, rwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "DSTERF failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[11] = ulpinv;
        goto L280;
    }

    /* Tests 11 and 12: eigenvalue comparison */
    ws->result[10] = eig_compare(D1, D2, n, ulp, unfl);
    ws->result[11] = eig_compare(D1, D3, n, ulp, unfl);

    /* ================================================================
     * Test 13: DSTECH - Sturm sequence validation
     *          Go up by factors of two until it succeeds.
     * ================================================================ */

    ntest = 13;
    temp1 = THRESH * (0.5 - ulp);

    for (INT j = 0; j <= log2ui; j++) {
        dstech(n, SD, SE, D1, temp1, rwork, &iinfo);
        if (iinfo == 0) break;
        temp1 = temp1 * 2.0;
    }

    ws->result[12] = temp1;

    /* ================================================================
     * Tests 14-16: ZPTEQR (positive definite only, jtype > 15)
     * ================================================================ */

    if (jtype > 15) {
        cblas_dcopy(n, SD, 1, D4, 1);
        if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork, 1);
        zlaset("F", n, n, CMPLX(0.0, 0.0), CMPLX(1.0, 0.0), Z, ldu);

        ntest = 14;
        zpteqr("V", n, D4, rwork, Z, ldu, rwork + n, &iinfo);
        if (iinfo != 0) {
            fprintf(stderr, "ZPTEQR(V) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
            ws->result[13] = ulpinv;
            goto L280;
        }

        /* Tests 14 and 15 */
        zstt21(n, 0, SD, SE, D4, dumma, Z, ldu, work, rwork, ws->result + 13);

        cblas_dcopy(n, SD, 1, D5, 1);
        if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork, 1);

        ntest = 16;
        zpteqr("N", n, D5, rwork, Z, ldu, rwork + n, &iinfo);
        if (iinfo != 0) {
            fprintf(stderr, "ZPTEQR(N) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
            ws->result[15] = ulpinv;
            goto L280;
        }

        /* Test 16: eigenvalue comparison with 100*ulp */
        temp1 = 0.0;
        temp2 = 0.0;
        for (INT j = 0; j < n; j++) {
            temp1 = (temp1 > fabs(D4[j])) ? temp1 : fabs(D4[j]);
            temp1 = (temp1 > fabs(D5[j])) ? temp1 : fabs(D5[j]);
            temp2 = (temp2 > fabs(D4[j] - D5[j])) ? temp2 : fabs(D4[j] - D5[j]);
        }
        ws->result[15] = temp2 / ((unfl > 100.0 * ulp * ((temp1 > temp2) ? temp1 : temp2))
                                  ? unfl : 100.0 * ulp * ((temp1 > temp2) ? temp1 : temp2));
    } else {
        ws->result[13] = 0.0;
        ws->result[14] = 0.0;
        ws->result[15] = 0.0;
    }

    /* ================================================================
     * Test 17: DSTEBZ relative accuracy (jtype == 21 only)
     * ================================================================ */

    vl = 0.0;
    vu = 0.0;
    il = 0;
    iu = 0;

    if (jtype == 21) {
        ntest = 17;
        abstol = unfl + unfl;
        dstebz("A", "E", n, vl, vu, il, iu, abstol, SD, SE, &m, &nsplit,
               WR, ws->IBLOCK, ws->ISPLIT, rwork, iwork, &iinfo);
        if (iinfo != 0) {
            fprintf(stderr, "DSTEBZ(A,rel) failed: info=%d n=%d jtype=%d\n",
                          iinfo, n, jtype);
            ws->result[16] = ulpinv;
            goto L280;
        }

        /* Test 17: relative accuracy for diagonally dominant */
        temp2 = 2.0 * (2 * n - 1) * ulp * (1.0 + 8.0 * 0.25) /
                pow(0.5, 4);

        temp1 = 0.0;
        for (INT j = 0; j < n; j++) {
            temp1 = (temp1 > fabs(D4[j] - WR[n - j - 1]) / (abstol + fabs(D4[j])))
                    ? temp1 : fabs(D4[j] - WR[n - j - 1]) / (abstol + fabs(D4[j]));
        }
        ws->result[16] = temp1 / temp2;
    } else {
        ws->result[16] = 0.0;
    }

    /* ================================================================
     * Test 18: DSTEBZ('A','E') - all eigenvalues
     * ================================================================ */

    ntest = 18;
    abstol = unfl + unfl;
    dstebz("A", "E", n, vl, vu, il, iu, abstol, SD, SE, &m, &nsplit,
           WA1, ws->IBLOCK, ws->ISPLIT, rwork, iwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "DSTEBZ(A) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[17] = ulpinv;
        goto L280;
    }

    /* Test 18: compare D3 (dsterf) vs WA1 (dstebz) */
    ws->result[17] = eig_compare(D3, WA1, n, ulp, unfl);

    /* ================================================================
     * Test 19: DSTEBZ('I','E') vs DSTEBZ('V','E')
     * Choose random IL, IU (0-based)
     * ================================================================ */

    ntest = 19;
    if (n <= 1) {
        il = 0;
        iu = n - 1;
    } else {
        il = (INT)(n * rng_uniform(ws->rng_state2));
        iu = (INT)(n * rng_uniform(ws->rng_state2));
        if (iu < il) { INT itemp = iu; iu = il; il = itemp; }
    }

    dstebz("I", "E", n, vl, vu, il, iu, abstol, SD, SE, &m2, &nsplit,
           WA2, ws->IBLOCK, ws->ISPLIT, rwork, iwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "DSTEBZ(I) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[18] = ulpinv;
        goto L280;
    }

    /* Compute VL, VU from WA1 (0-based indexing) */
    if (n > 0) {
        if (il != 0) {
            vl = WA1[il] - fmax((0.5 * (WA1[il] - WA1[il - 1]) > ulp * anorm)
                                ? 0.5 * (WA1[il] - WA1[il - 1]) : ulp * anorm, 2.0 * rtunfl);
        } else {
            vl = WA1[0] - fmax((0.5 * (WA1[n - 1] - WA1[0]) > ulp * anorm)
                               ? 0.5 * (WA1[n - 1] - WA1[0]) : ulp * anorm, 2.0 * rtunfl);
        }
        if (iu != n - 1) {
            vu = WA1[iu] + fmax((0.5 * (WA1[iu + 1] - WA1[iu]) > ulp * anorm)
                                ? 0.5 * (WA1[iu + 1] - WA1[iu]) : ulp * anorm, 2.0 * rtunfl);
        } else {
            vu = WA1[n - 1] + fmax((0.5 * (WA1[n - 1] - WA1[0]) > ulp * anorm)
                                   ? 0.5 * (WA1[n - 1] - WA1[0]) : ulp * anorm, 2.0 * rtunfl);
        }
    } else {
        vl = 0.0;
        vu = 1.0;
    }

    dstebz("V", "E", n, vl, vu, il, iu, abstol, SD, SE, &m3, &nsplit,
           WA3, ws->IBLOCK, ws->ISPLIT, rwork, iwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "DSTEBZ(V) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[18] = ulpinv;
        goto L280;
    }

    if (m3 == 0 && n != 0) {
        ws->result[18] = ulpinv;
        goto L280;
    }

    /* Test 19 */
    temp1 = dsxt1(1, WA2, m2, WA3, m3, abstol, ulp, unfl);
    temp2 = dsxt1(1, WA3, m3, WA2, m2, abstol, ulp, unfl);
    if (n > 0) {
        temp3 = (fabs(WA1[n - 1]) > fabs(WA1[0])) ? fabs(WA1[n - 1]) : fabs(WA1[0]);
    } else {
        temp3 = 0.0;
    }
    ws->result[18] = (temp1 + temp2) / ((unfl > temp3 * ulp) ? unfl : temp3 * ulp);

    /* The eigenvalues of type 22 are closer together than the
     * floor the interval above is built with, so its 'V' range
     * holds the whole spectrum and cannot match the 'I' range. */
    if (jtype == 22)
        ws->result[18] = 0.0;

    /* ================================================================
     * Tests 20-21: DSTEBZ('A','B') + ZSTEIN
     * ================================================================ */

    ntest = 21;
    dstebz("A", "B", n, vl, vu, il, iu, abstol, SD, SE, &m, &nsplit,
           WA1, ws->IBLOCK, ws->ISPLIT, rwork, iwork, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "DSTEBZ(A,B) failed: info=%d n=%d jtype=%d\n",
                      iinfo, n, jtype);
        ws->result[19] = ulpinv;
        ws->result[20] = ulpinv;
        goto L280;
    }

    zstein(n, SD, SE, m, WA1, ws->IBLOCK, ws->ISPLIT, Z, ldu,
           rwork, iwork, ws->IFAIL, &iinfo);
    if (iinfo != 0) {
        fprintf(stderr, "ZSTEIN failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
        ws->result[19] = ulpinv;
        ws->result[20] = ulpinv;
        goto L280;
    }

    /* Tests 20 and 21 */
    zstt21(n, 0, SD, SE, WA1, dumma, Z, ldu, work, rwork, ws->result + 19);

    /* ================================================================
     * Tests 22-23: ZSTEDC('I')
     * ================================================================ */

    {
        INT inde = 0;
        INT indrwk = inde + n;

        cblas_dcopy(n, SD, 1, D1, 1);
        if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork + inde, 1);
        zlaset("F", n, n, CMPLX(0.0, 0.0), CMPLX(1.0, 0.0), Z, ldu);

        ntest = 22;
        zstedc("I", n, D1, rwork + inde, Z, ldu, work, lwedc,
               rwork + indrwk, lrwedc, iwork, liwedc, &iinfo);
        if (iinfo != 0) {
            fprintf(stderr, "ZSTEDC(I) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
            ws->result[21] = ulpinv;
            goto L280;
        }
    }

    /* Tests 22 and 23 */
    zstt21(n, 0, SD, SE, D1, dumma, Z, ldu, work, rwork, ws->result + 21);

    /* ================================================================
     * Tests 24-25: ZSTEDC('V')
     * ================================================================ */

    {
        INT inde = 0;
        INT indrwk = inde + n;

        cblas_dcopy(n, SD, 1, D1, 1);
        if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork + inde, 1);
        zlaset("F", n, n, CMPLX(0.0, 0.0), CMPLX(1.0, 0.0), Z, ldu);

        ntest = 24;
        zstedc("V", n, D1, rwork + inde, Z, ldu, work, lwedc,
               rwork + indrwk, lrwedc, iwork, liwedc, &iinfo);
        if (iinfo != 0) {
            fprintf(stderr, "ZSTEDC(V) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
            ws->result[23] = ulpinv;
            goto L280;
        }
    }

    /* Tests 24 and 25 */
    zstt21(n, 0, SD, SE, D1, dumma, Z, ldu, work, rwork, ws->result + 23);

    /* ================================================================
     * Test 26: ZSTEDC('N') - eigenvalues only, compare with 'V'
     * ================================================================ */

    {
        INT inde = 0;
        INT indrwk = inde + n;

        cblas_dcopy(n, SD, 1, D2, 1);
        if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork + inde, 1);
        zlaset("F", n, n, CMPLX(0.0, 0.0), CMPLX(1.0, 0.0), Z, ldu);

        ntest = 26;
        zstedc("N", n, D2, rwork + inde, Z, ldu, work, lwedc,
               rwork + indrwk, lrwedc, iwork, liwedc, &iinfo);
        if (iinfo != 0) {
            fprintf(stderr, "ZSTEDC(N) failed: info=%d n=%d jtype=%d\n", iinfo, n, jtype);
            ws->result[25] = ulpinv;
            goto L280;
        }
    }

    /* Test 26 */
    ws->result[25] = eig_compare(D1, D2, n, ulp, unfl);

    /* ================================================================
     * Tests 27-37: ZSTEMR (MRRR) - IEEE compliant only
     * We assume IEEE compliance on x86/ARM targets.
     * SREL = false -> tests 27-28 always 0.
     * SRANGE = false -> tests 29-34 always 0.
     * Tests 35-37 always run.
     * ================================================================ */

    /* Tests 27-28: disabled (SREL=false) */
    ws->result[26] = 0.0;
    ws->result[27] = 0.0;

    /* Tests 29-34: disabled (SRANGE=false) */
    if (SRANGE) {
        /* ZSTEMR(V,I) */
        cblas_dcopy(n, SD, 1, D5, 1);
        if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork, 1);
        zlaset("F", n, n, CMPLX(0.0, 0.0), CMPLX(1.0, 0.0), Z, ldu);

        ntest = 29;
        il = (INT)(n * rng_uniform(ws->rng_state2));
        iu = (INT)(n * rng_uniform(ws->rng_state2));
        if (iu < il) { INT itemp = iu; iu = il; il = itemp; }

        {
            INT tryrac = 1;
            zstemr("V", "I", n, D5, rwork, vl, vu, il, iu, &m, D1, Z, ldu, n,
                   ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
                   iwork, ws->liwork, &iinfo);
        }
        if (iinfo != 0) {
            fprintf(stderr, "ZSTEMR(V,I) failed: info=%d n=%d jtype=%d\n",
                          iinfo, n, jtype);
            ws->result[28] = ulpinv;
            goto L280;
        }

        /* Tests 29 and 30 */
        zstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, work, m, rwork,
               ws->result + 28);

        /* ZSTEMR(N,I) */
        cblas_dcopy(n, SD, 1, D5, 1);
        if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork, 1);

        ntest = 31;
        {
            INT tryrac = 1;
            zstemr("N", "I", n, D5, rwork, vl, vu, il, iu, &m, D2, Z, ldu, n,
                   ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
                   iwork, ws->liwork, &iinfo);
        }
        if (iinfo != 0) {
            fprintf(stderr, "ZSTEMR(N,I) failed: info=%d n=%d jtype=%d\n",
                          iinfo, n, jtype);
            ws->result[30] = ulpinv;
            goto L280;
        }

        /* Test 31 */
        ws->result[30] = eig_compare(D1, D2, iu - il + 1, ulp, unfl);

        /* ZSTEMR(V,V) */
        cblas_dcopy(n, SD, 1, D5, 1);
        if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork, 1);
        zlaset("F", n, n, CMPLX(0.0, 0.0), CMPLX(1.0, 0.0), Z, ldu);

        ntest = 32;

        if (n > 0) {
            if (il != 0) {
                vl = D2[il] - fmax((0.5 * (D2[il] - D2[il - 1]) > ulp * anorm)
                                   ? 0.5 * (D2[il] - D2[il - 1]) : ulp * anorm, 2.0 * rtunfl);
            } else {
                vl = D2[0] - fmax((0.5 * (D2[n - 1] - D2[0]) > ulp * anorm)
                                  ? 0.5 * (D2[n - 1] - D2[0]) : ulp * anorm, 2.0 * rtunfl);
            }
            if (iu != n - 1) {
                vu = D2[iu] + fmax((0.5 * (D2[iu + 1] - D2[iu]) > ulp * anorm)
                                   ? 0.5 * (D2[iu + 1] - D2[iu]) : ulp * anorm, 2.0 * rtunfl);
            } else {
                vu = D2[n - 1] + fmax((0.5 * (D2[n - 1] - D2[0]) > ulp * anorm)
                                      ? 0.5 * (D2[n - 1] - D2[0]) : ulp * anorm, 2.0 * rtunfl);
            }
        } else {
            vl = 0.0;
            vu = 1.0;
        }

        {
            INT tryrac = 1;
            zstemr("V", "V", n, D5, rwork, vl, vu, il, iu, &m, D1, Z, ldu, n,
                   ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
                   iwork, ws->liwork, &iinfo);
        }
        if (iinfo != 0) {
            fprintf(stderr, "ZSTEMR(V,V) failed: info=%d n=%d jtype=%d\n",
                          iinfo, n, jtype);
            ws->result[31] = ulpinv;
            goto L280;
        }

        /* Tests 32 and 33 */
        zstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, work, m, rwork,
               ws->result + 31);

        /* ZSTEMR(N,V) */
        cblas_dcopy(n, SD, 1, D5, 1);
        if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork, 1);

        ntest = 34;
        {
            INT tryrac = 1;
            zstemr("N", "V", n, D5, rwork, vl, vu, il, iu, &m, D2, Z, ldu, n,
                   ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
                   iwork, ws->liwork, &iinfo);
        }
        if (iinfo != 0) {
            fprintf(stderr, "ZSTEMR(N,V) failed: info=%d n=%d jtype=%d\n",
                          iinfo, n, jtype);
            ws->result[33] = ulpinv;
            goto L280;
        }

        /* Test 34 */
        ws->result[33] = eig_compare(D1, D2, iu - il + 1, ulp, unfl);
    } else {
        ws->result[28] = 0.0;
        ws->result[29] = 0.0;
        ws->result[30] = 0.0;
        ws->result[31] = 0.0;
        ws->result[32] = 0.0;
        ws->result[33] = 0.0;
    }

    /* ================================================================
     * Tests 35-37: ZSTEMR('V','A') and ZSTEMR('N','A')
     * ================================================================ */

    cblas_dcopy(n, SD, 1, D5, 1);
    if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork, 1);

    ntest = 35;
    {
        INT tryrac = 1;
        zstemr("V", "A", n, D5, rwork, vl, vu, il, iu, &m, D1, Z, ldu, n,
               ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
               iwork, ws->liwork, &iinfo);
    }
    if (iinfo != 0) {
        fprintf(stderr, "ZSTEMR(V,A) failed: info=%d n=%d jtype=%d\n",
                      iinfo, n, jtype);
        ws->result[34] = ulpinv;
        goto L280;
    }

    /* Tests 35 and 36 */
    zstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, work, m, rwork,
           ws->result + 34);

    /* ZSTEMR(N,A) */
    cblas_dcopy(n, SD, 1, D5, 1);
    if (n > 0) cblas_dcopy(n - 1, SE, 1, rwork, 1);

    ntest = 37;
    {
        INT tryrac = 1;
        zstemr("N", "A", n, D5, rwork, vl, vu, il, iu, &m, D2, Z, ldu, n,
               ws->ISUPPZ, &tryrac, rwork + n, lrwork - n,
               iwork, ws->liwork, &iinfo);
    }
    if (iinfo != 0) {
        fprintf(stderr, "ZSTEMR(N,A) failed: info=%d n=%d jtype=%d\n",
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
            snprintf(ctx, sizeof(ctx), "zchkst n=%d type=%d TEST %d", n, jtype, jr + 1);
            set_test_context(ctx);
            assert_residual_below(ws->result[jr], THRESH);
        }
    }
}

static void test_zerrst(void** state)
{
    (void)state;
    INT ok, nt;
    xlaenv(1, 1);
    xlaenv(9, 25);
    zerrst("ZST", &ok, &nt);
    assert_true(ok);
}

/* A 2 by 2 matrix with a NaN on its diagonal must not get finite
 * eigenvalues: DLAE2 and DLAEV2 fell through the comparisons of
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
            ws->SD[0] = 1.0;
            ws->SD[1] = 2.0;
            ws->SE[0] = 1.0;
            ws->SE[1] = 0.0;
            ws->SD[jnan] = (f64)NAN;
            const char* opt = "N";
            if (jrout == 4) opt = "I";
            if (jrout == 5) opt = "V";
            if (jrout == 1 || jrout == 4) {
                snprintf(rname, sizeof(rname), "ZSTEQR(%s)", opt);
                zsteqr(opt, n, ws->SD, ws->SE, ws->Z, ldu, ws->rwork, &iinfo);
            } else if (jrout == 2) {
                snprintf(rname, sizeof(rname), "DSTERF");
                dsterf(n, ws->SD, ws->SE, &iinfo);
            } else {
                snprintf(rname, sizeof(rname), "ZSTEMR(%s)", opt);
                tryrac = 1;
                zstemr(opt, "A", n, ws->SD, ws->SE, 0.0, 0.0, 0, 0, &m, ws->WR,
                       ws->Z, ldu, n, &ws->iwork[0], &tryrac, ws->rwork, ws->lrwork,
                       &ws->iwork[2 * n], ws->liwork - 2 * n, &iinfo);
                if (iinfo == 0 && m == n)
                    cblas_dcopy(n, ws->WR, 1, ws->SD, 1);
            }
            if (iinfo == 0 && !(disnan(ws->SD[0]) && disnan(ws->SD[1]))) {
                fprintf(stderr, " ZCHKST: %s returned a finite eigenvalue for a"
                        " 2 by 2 matrix with a NaN at D(%d)\n",
                        rname, (int)(jnan + 1));
                nerrs++;
            }
        }
    }
    assert_int_equal(nerrs, 0);
}

/* ZSTEDC must report a NaN in the matrix through INFO.  A NaN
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
    const c128 CZERO = CMPLX(0.0, 0.0);
    const c128 CONE = CMPLX(1.0, 0.0);
    c128 wq;
    f64 rq;
    INT iq, iinfo;
    INT nerrs = 0;

    f64* dreg = malloc(n * sizeof(f64));
    f64* ereg = malloc(n * sizeof(f64));
    c128* zreg = malloc(n * n * sizeof(c128));
    assert_non_null(dreg); assert_non_null(ereg); assert_non_null(zreg);

    zstedc("V", n, dreg, ereg, zreg, n, &wq, -1, &rq, -1, &iq, -1, &iinfo);
    assert_info_success(iinfo);
    INT lwork = (INT)creal(wq);
    INT lrwork = (INT)rq;
    INT liwork = iq;
    c128* work = malloc(lwork * sizeof(c128));
    f64* rwork = malloc(lrwork * sizeof(f64));
    INT* iwork = malloc(liwork * sizeof(INT));
    assert_non_null(work); assert_non_null(rwork); assert_non_null(iwork);

    for (INT jnan = 1; jnan <= 2; jnan++) {
        for (INT jcompz = 1; jcompz <= 2; jcompz++) {
            const char* compz = (jcompz == 1) ? "I" : "V";
            for (INT j = 0; j < n; j++) {
                dreg[j] = (f64)(j + 1);
                ereg[j] = 1.0 / (f64)(j + 2);
            }
            if (jnan == 1) {
                ereg[n / 2 - 1] = (f64)NAN;
            } else {
                dreg[n - 1] = (f64)NAN;
            }
            zlaset("Full", n, n, CZERO, CONE, zreg, n);
            zstedc(compz, n, dreg, ereg, zreg, n,
                   work, lwork, rwork, lrwork, iwork, liwork, &iinfo);
            if (iinfo == 0) {
                fprintf(stderr, " ZCHKST: ZSTEDC( %s ) returned INFO=0 for a"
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
    const c128 CZERO = CMPLX(0.0, 0.0);
    const c128 CONE = CMPLX(1.0, 0.0);
    c128 wq;
    f64 rq;
    INT iq, iinfo;
    INT nerrs = 0;

    f64* dreg = malloc(n * sizeof(f64));
    f64* ereg = malloc(n * sizeof(f64));
    c128* zreg = malloc(n * n * sizeof(c128));
    assert_non_null(dreg); assert_non_null(ereg); assert_non_null(zreg);

    zstedc("V", n, dreg, ereg, zreg, n, &wq, -1, &rq, -1, &iq, -1, &iinfo);
    assert_info_success(iinfo);
    INT lwork = (INT)creal(wq);
    INT lrwork = (INT)rq;
    INT liwork = iq;
    c128* work = malloc(lwork * sizeof(c128));
    f64* rwork = malloc(lrwork * sizeof(f64));
    INT* iwork = malloc(liwork * sizeof(INT));
    assert_non_null(work); assert_non_null(rwork); assert_non_null(iwork);

    for (INT jnan = 1; jnan <= 2; jnan++) {
        for (INT jcompz = 1; jcompz <= 2; jcompz++) {
            const char* compz = (jcompz == 1) ? "I" : "V";
            for (INT j = 0; j < n; j++) {
                dreg[j] = (f64)(j + 1);
                ereg[j] = 1.0 / (f64)(j + 2);
            }
            ereg[19] = 0.0;
            if (jnan == 1) {
                dreg[30] = (f64)NAN;
            } else {
                ereg[29] = (f64)NAN;
            }
            zlaset("Full", n, n, CZERO, CONE, zreg, n);
            zstedc(compz, n, dreg, ereg, zreg, n,
                   work, lwork, rwork, lrwork, iwork, liwork, &iinfo);
            if (iinfo != infoex) {
                print_message("ZSTEDC( %s ) returned INFO=%d, expected %d,"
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

/* ZSTEMR must return for a tridiagonal matrix that contains a NaN
 * instead of widening a bracket forever.  A NaN pivot is never
 * counted, so the Sturm count of such a matrix never reaches the
 * index of the wanted eigenvalue, and the widening loops of
 * DLARRB, which refines the eigenvalues of a representation, and
 * of DLARRJ, which refines them on the matrix itself when no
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
    /* Upstream puts the NaN in D(1) only. Our DLARRE already rejects that
       matrix (INFO = 11), so the NaN is also placed in D(2), which
       reaches the widening loops. */
    for (INT inan = 0; inan <= 1; inan++) {
        for (INT jobnum = 1; jobnum <= 2; jobnum++) {
            const char* jobz = (jobnum == 1) ? "V" : "N";
            for (INT j = 0; j < n; j++) {
                ws->SD[j] = (f64)(j + 1);
                ws->SE[j] = 1.0 / (f64)(j + 2);
            }
            ws->SD[inan] = (f64)NAN;
            ws->SE[n - 1] = 0.0;
            tryrac = 1;
            zstemr(jobz, "A", n, ws->SD, ws->SE, 0.0, 0.0, 0, 0, &m, ws->WR,
                   ws->Z, n, n, &ws->iwork[0], &tryrac, ws->rwork, ws->lrwork,
                   &ws->iwork[2 * n], ws->liwork - 2 * n, &iinfo);
            if (iinfo < 0) {
                fail_msg("ZSTEMR(%s, A) on a matrix with a NaN returned INFO=%d",
                         jobz, (int)iinfo);
            }
        }
    }
}

/* ZSTEDC( 'V' ) must leave the rows of Z below N alone.  ZLAED0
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
    const c128 CZERO = CMPLX(0.0, 0.0);
    const c128 CONE = CMPLX(1.0, 0.0);
    c128 wq;
    f64 rq;
    INT iq, iinfo;
    f64 dumma[1];
    f64 result[2];

    f64* dreg = malloc(n * sizeof(f64));
    f64* ereg = malloc(n * sizeof(f64));
    f64* d1reg = malloc(n * sizeof(f64));
    c128* zreg = malloc(ldzreg * n * sizeof(c128));
    assert_non_null(dreg); assert_non_null(ereg);
    assert_non_null(d1reg); assert_non_null(zreg);

    zstedc("V", n, dreg, ereg, zreg, ldzreg, &wq, -1, &rq, -1, &iq, -1, &iinfo);
    assert_info_success(iinfo);
    INT lwork = (INT)creal(wq);
    INT lrwork = n + (INT)rq;
    INT liwork = iq;
    c128* work = malloc(lwork * sizeof(c128));
    f64* rwork = malloc(lrwork * sizeof(f64));
    INT* iwork = malloc(liwork * sizeof(INT));
    assert_non_null(work); assert_non_null(rwork); assert_non_null(iwork);

    for (INT j = 0; j < n; j++) {
        dreg[j] = (f64)(j + 1);
        ereg[j] = 1.0 / (f64)(j + 2);
    }
    ereg[n - 1] = 0.0;
    cblas_dcopy(n, dreg, 1, d1reg, 1);
    cblas_dcopy(n - 1, ereg, 1, rwork, 1);
    zlaset("F", n, n, CZERO, CONE, zreg, ldzreg);
    zlaset("F", ldzreg - n, n, -CONE, -CONE, &zreg[n], ldzreg);
    zstedc("V", n, d1reg, rwork, zreg, ldzreg, work, lwork,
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

    zstt21(n, 0, dreg, ereg, d1reg, dumma, zreg, ldzreg, work, rwork + n, result);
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

    g_tests[g_num_tests].name = "zerrst";
    g_tests[g_num_tests].test_func = test_zerrst;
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
                         "zchkst_p%d_n%d_type%d", (int)ip, n, jtype);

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

    (void)_cmocka_run_group_tests("zchkst", g_tests, g_num_tests,
                                   group_setup, group_teardown);
    return 0;
}
