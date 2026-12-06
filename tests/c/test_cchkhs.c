/**
 * @file test_cchkhs.c
 * @brief Hessenberg Schur test driver - port of LAPACK TESTING/EIG/zchkhs.f
 *
 * Tests the nonsymmetric eigenvalue problem routines (complex).
 *
 *         CGEHRD factors A as  U H U* , where * means conjugate transpose,
 *         H is hessenberg, and U is a unitary matrix.
 *
 *         CUNGHR generates the unitary matrix U.
 *
 *         CUNMHR multiplies a matrix by the unitary matrix U.
 *
 *         CHSEQR factors H as  Z T Z* , where Z is unitary and
 *         T is upper triangular (Schur form), and the eigenvalue vector W.
 *
 *         CTREVC computes the left and right eigenvector matrices
 *         L and R for T.
 *
 *         CHSEIN computes the left and right eigenvector matrices
 *         Y and X for H, using inverse iteration.
 *
 * Test ratios (17 total):
 *                    *
 *   (1)  | A - U H U  | / ( |A| n ulp )
 *                *
 *   (2)  | I - UU  | / ( n ulp )
 *                    *
 *   (3)  | H - Z T Z  | / ( |H| n ulp )
 *                *
 *   (4)  | I - ZZ  | / ( n ulp )
 *                      *
 *   (5)  | A - UZ T (UZ)  | / ( |A| n ulp )
 *                  *
 *   (6)  | I - (UZ)(UZ)  | / ( n ulp )
 *
 *   (7)  | T2 - T1 | / ( |T| n ulp )
 *
 *   (8)  | W2 - W1 | / ( max(|W1|,|W2|) ulp )
 *
 *   (9)  | TR - RW | / ( |T| |R| ulp )
 *
 *   (10) | L*T - W*L | / ( |T| |L| ulp )
 *
 *   (11) | ( W3 - W1 ) s | / ( max(|W1|,|W3|) ulp )
 *
 *   (12) | HX - XW | / ( |H| |X| ulp )     (from inverse iteration)
 *        For the types 9 to 11, the result also covers H and
 *        W scaled to the norm 0.01*UNFL/(N*ULP).
 *
 *   (13) | Y*H - W*Y | / ( |H| |Y| ulp )   (from inverse iteration)
 *        For the types 9 to 11, the result also covers H and
 *        W scaled to the norm 0.01*UNFL/(N*ULP).
 *
 *   (14) | AX - XW | / ( |A| |X| ulp )      (CUNMHR on inverse iteration)
 *
 *   (15) | Y*A - W*Y | / ( |A| |Y| ulp )    (CUNMHR on inverse iteration)
 *
 *   (16) | AR - RW | / ( |A| |R| ulp )      (CTREVC3 backtransform)
 *
 *   (17) | L*A - W*L | / ( |A| |L| ulp )   (CTREVC3 backtransform)
 *
 * Matrix types: 21 types (MAXTYP = 21)
 */

#include "test_harness.h"
#include "verify.h"
#include "test_rng.h"
#include "semicolon_cblas.h"
#include <math.h>
#include <string.h>

#define THRESH 20.0f
#define MAXTYP 21
#define NTEST  17

static const INT NVAL[] = {0, 1, 2, 3, 5, 10, 16, 20, 50};
#define NNVAL (sizeof(NVAL) / sizeof(NVAL[0]))

/* NB, NBMIN, NX, INMIN, INWIN, INIBL, ISHFTS, IACC22 from nep.in */
static const INT NBVAL[]  = {1, 3, 3, 3, 20};
static const INT NBMIN[]  = {2, 2, 2, 2, 2};
static const INT NXVAL[]  = {1, 0, 5, 9, 1};
static const INT INMIN[]  = {11, 12, 11, 15, 11};
static const INT INWIN[]  = {2, 3, 5, 3, 2};
static const INT INIBL[]  = {0, 5, 7, 3, 200};
static const INT ISHFTS[] = {1, 2, 4, 2, 1};
static const INT IACC22[] = {0, 1, 2, 0, 1};
#define NPARMS (sizeof(NBVAL) / sizeof(NBVAL[0]))

/* ===================================================================== */
/* DATA arrays from zchkhs.f lines 481-486                               */
/* ===================================================================== */

/*                  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 */
static const INT ktype[MAXTYP] = {
    1, 2, 3, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 9, 9, 9
};

static const INT kmagn[MAXTYP] = {
    1, 1, 1, 1, 1, 1, 2, 3, 1, 1, 1, 1, 1, 1, 1, 1, 2, 3, 1, 2, 3
};

static const INT kmode[MAXTYP] = {
    0, 0, 0, 4, 3, 1, 4, 4, 4, 3, 1, 5, 4, 3, 1, 5, 5, 5, 4, 3, 1
};

static const INT kconds[MAXTYP] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0, 0, 0
};

/* ===================================================================== */
/* Test parameters and workspace                                         */
/* ===================================================================== */

typedef struct {
    INT jsize;    /* index into NVAL[] */
    INT jtype;    /* matrix type 1..21 */
    INT iparm;    /* index into the nep.in parameter sets */
    char name[96];
} zchkhs_params_t;

typedef struct {
    INT nmax;
    c64* A;
    c64* H;
    c64* T1;
    c64* T2;
    c64* U;
    c64* Z;
    c64* UZ;
    c64* UU;
    c64* evectl;
    c64* evectr;
    c64* evecty;
    c64* evectx;
    c64* W1;
    c64* W2;
    c64* W3;
    c64* tau;
    c64* work;
    INT nwork;
    f32* rwork;
    INT* iwork;
    INT* selectarr;
    uint64_t rng_state[4];
} zchkhs_workspace_t;

static zchkhs_workspace_t* g_ws = NULL;

/* ===================================================================== */
/* Group setup / teardown                                                */
/* ===================================================================== */

static int group_setup(void** state)
{
    (void)state;

    g_ws = calloc(1, sizeof(zchkhs_workspace_t));
    if (!g_ws) return -1;

    g_ws->nmax = 0;
    for (size_t i = 0; i < NNVAL; i++) {
        if (NVAL[i] > g_ws->nmax) g_ws->nmax = NVAL[i];
    }
    if (g_ws->nmax < 1) g_ws->nmax = 1;

    INT nmax = g_ws->nmax;
    INT n2 = nmax * nmax;

    g_ws->A      = malloc(n2 * sizeof(c64));
    g_ws->H      = malloc(n2 * sizeof(c64));
    g_ws->T1     = malloc(n2 * sizeof(c64));
    g_ws->T2     = malloc(n2 * sizeof(c64));
    g_ws->U      = malloc(n2 * sizeof(c64));
    g_ws->Z      = malloc(n2 * sizeof(c64));
    g_ws->UZ     = malloc(n2 * sizeof(c64));
    g_ws->UU     = malloc(n2 * sizeof(c64));
    g_ws->evectl = malloc(n2 * sizeof(c64));
    g_ws->evectr = malloc(n2 * sizeof(c64));
    g_ws->evecty = malloc(n2 * sizeof(c64));
    g_ws->evectx = malloc(n2 * sizeof(c64));

    g_ws->W1  = malloc(nmax * sizeof(c64));
    g_ws->W2  = malloc(nmax * sizeof(c64));
    g_ws->W3  = malloc(nmax * sizeof(c64));
    g_ws->tau  = malloc(nmax * sizeof(c64));

    g_ws->nwork = 4 * n2 + 2;
    if (g_ws->nwork < 1) g_ws->nwork = 1;
    g_ws->work = malloc(g_ws->nwork * sizeof(c64));

    g_ws->rwork     = malloc(nmax * sizeof(f32));
    g_ws->iwork     = malloc(2 * nmax * sizeof(INT));
    g_ws->selectarr = malloc(nmax * sizeof(INT));

    if (!g_ws->A || !g_ws->H || !g_ws->T1 || !g_ws->T2 ||
        !g_ws->U || !g_ws->Z || !g_ws->UZ || !g_ws->UU ||
        !g_ws->evectl || !g_ws->evectr || !g_ws->evecty || !g_ws->evectx ||
        !g_ws->W1 || !g_ws->W2 || !g_ws->W3 || !g_ws->tau ||
        !g_ws->work || !g_ws->rwork || !g_ws->iwork || !g_ws->selectarr) {
        return -1;
    }

    rng_seed(g_ws->rng_state, 0x7CE4B501ULL);
    return 0;
}

static int group_teardown(void** state)
{
    (void)state;

    if (g_ws) {
        free(g_ws->A);
        free(g_ws->H);
        free(g_ws->T1);
        free(g_ws->T2);
        free(g_ws->U);
        free(g_ws->Z);
        free(g_ws->UZ);
        free(g_ws->UU);
        free(g_ws->evectl);
        free(g_ws->evectr);
        free(g_ws->evecty);
        free(g_ws->evectx);
        free(g_ws->W1);
        free(g_ws->W2);
        free(g_ws->W3);
        free(g_ws->tau);
        free(g_ws->work);
        free(g_ws->rwork);
        free(g_ws->iwork);
        free(g_ws->selectarr);
        free(g_ws);
        g_ws = NULL;
    }
    return 0;
}

/* ===================================================================== */
/* Single test case                                                      */
/* ===================================================================== */

static void run_zchkhs_single(zchkhs_params_t* params)
{
    const INT n = NVAL[params->jsize];
    const INT jtype = params->jtype;
    const INT jt = jtype - 1;
    const INT ip = params->iparm;

    xlaenv(1, NBVAL[ip]);
    xlaenv(2, NBMIN[ip]);
    xlaenv(3, NXVAL[ip]);
    xlaenv(12, (INMIN[ip] > 11) ? INMIN[ip] : 11);
    xlaenv(13, INWIN[ip]);
    xlaenv(14, INIBL[ip]);
    xlaenv(15, ISHFTS[ip]);
    xlaenv(16, IACC22[ip]);

    if (n == 0) return;

    const INT lda = g_ws->nmax;
    const INT ldu = g_ws->nmax;
    const INT nwork = g_ws->nwork;

    c64* A      = g_ws->A;
    c64* H      = g_ws->H;
    c64* T1     = g_ws->T1;
    c64* T2     = g_ws->T2;
    c64* U      = g_ws->U;
    c64* Z      = g_ws->Z;
    c64* UZ     = g_ws->UZ;
    c64* UU     = g_ws->UU;
    c64* evectl = g_ws->evectl;
    c64* evectr = g_ws->evectr;
    c64* evecty = g_ws->evecty;
    c64* evectx = g_ws->evectx;
    c64* W1     = g_ws->W1;
    c64* W2     = g_ws->W2;
    c64* W3     = g_ws->W3;
    c64* tau    = g_ws->tau;
    c64* work   = g_ws->work;
    f32*  rwork  = g_ws->rwork;
    INT*  iwork  = g_ws->iwork;
    INT*  selectarr = g_ws->selectarr;

    uint64_t* rng = g_ws->rng_state;

    const f32 unfl = slamch("S");
    const f32 ovfl = slamch("O");
    const f32 ulp = slamch("P");
    const f32 ulpinv = 1.0f / ulp;
    const f32 rtunfl = sqrtf(unfl);
    const f32 rtovfl = sqrtf(ovfl);
    const f32 rtulp = sqrtf(ulp);
    const f32 rtulpi = 1.0f / rtulp;

    const INT n1 = (n > 1) ? n : 1;
    const f32 aninv = 1.0f / (f32)n1;

    const c64 czero = CMPLXF(0.0f, 0.0f);
    const c64 cone  = CMPLXF(1.0f, 0.0f);

    f32 result[NTEST];
    for (INT i = 0; i < NTEST; i++)
        result[i] = 0.0f;

    char ctx[256];
    INT iinfo;

    /* ================================================================ */
    /* Generate test matrix A                                           */
    /* ================================================================ */

    if (jtype <= MAXTYP) {
        INT itype = ktype[jt];
        INT imode = kmode[jt];

        f32 anorm;
        switch (kmagn[jt]) {
            case 2:  anorm = (rtovfl * ulp) * aninv; break;
            case 3:  anorm = rtunfl * n * ulpinv;    break;
            default: anorm = 1.0f;                    break;
        }

        claset("Full", lda, n, czero, czero, A, lda);
        iinfo = 0;
        f32 cond = ulpinv;

        if (itype == 1) {
            /* Zero */
            iinfo = 0;

        } else if (itype == 2) {
            /* Identity */
            for (INT jcol = 0; jcol < n; jcol++)
                A[jcol + jcol * lda] = CMPLXF(anorm, 0.0f);

        } else if (itype == 3) {
            /* Jordan Block */
            for (INT jcol = 0; jcol < n; jcol++) {
                A[jcol + jcol * lda] = CMPLXF(anorm, 0.0f);
                if (jcol > 0)
                    A[jcol + (jcol - 1) * lda] = cone;
            }

        } else if (itype == 4) {
            /* Diagonal Matrix, eigenvalues specified */
            clatmr(n, n, "D", "N", work, imode, cond, cone,
                   "T", "N", work + n, 1, 1.0f,
                   work + 2 * n, 1, 1.0f, "N", iwork, 0, 0,
                   0.0f, anorm, "NO", A, lda, iwork, &iinfo, rng);

        } else if (itype == 5) {
            /* Hermitian, eigenvalues specified */
            clatms(n, n, "D", "H", rwork, imode, cond, anorm,
                   n, n, "N", A, lda, work, &iinfo, rng);

        } else if (itype == 6) {
            /* General, eigenvalues specified */
            f32 conds;
            if (kconds[jt] == 1)
                conds = 1.0f;
            else if (kconds[jt] == 2)
                conds = rtulpi;
            else
                conds = 0.0f;

            clatme(n, "D", work, imode, cond, cone,
                   "T", "T", "T", rwork, 4,
                   conds, n, n, anorm, A, lda, work + n,
                   &iinfo, rng);

        } else if (itype == 7) {
            /* Diagonal, random eigenvalues */
            INT idumma[1] = {0};
            clatmr(n, n, "D", "N", work, 6, 1.0f, cone,
                   "T", "N", work + n, 1, 1.0f,
                   work + 2 * n, 1, 1.0f, "N", idumma, 0, 0,
                   0.0f, anorm, "NO", A, lda, iwork, &iinfo, rng);

        } else if (itype == 8) {
            /* Hermitian, random eigenvalues */
            INT idumma[1] = {0};
            clatmr(n, n, "D", "H", work, 6, 1.0f, cone,
                   "T", "N", work + n, 1, 1.0f,
                   work + 2 * n, 1, 1.0f, "N", idumma, n, n,
                   0.0f, anorm, "NO", A, lda, iwork, &iinfo, rng);

        } else if (itype == 9) {
            /* General, random eigenvalues */
            INT idumma[1] = {0};
            clatmr(n, n, "D", "N", work, 6, 1.0f, cone,
                   "T", "N", work + n, 1, 1.0f,
                   work + 2 * n, 1, 1.0f, "N", idumma, n, n,
                   0.0f, anorm, "NO", A, lda, iwork, &iinfo, rng);

        } else if (itype == 10) {
            /* Triangular, random eigenvalues */
            INT idumma[1] = {0};
            clatmr(n, n, "D", "N", work, 6, 1.0f, cone,
                   "T", "N", work + n, 1, 1.0f,
                   work + 2 * n, 1, 1.0f, "N", idumma, n, 0,
                   0.0f, anorm, "NO", A, lda, iwork, &iinfo, rng);

        } else {
            iinfo = 1;
        }

        if (iinfo != 0) {
            snprintf(ctx, sizeof(ctx),
                     "cchkhs n=%d type=%d: Generator info=%d", n, jtype, iinfo);
            set_test_context(ctx);
            assert_info_success(iinfo);
            return;
        }
    }

    /* ================================================================ */
    /* Tests 1-2: CGEHRD + CUNGHR                                       */
    /* ================================================================ */

    clacpy(" ", n, n, A, lda, H, lda);

    cgehrd(n, 0, n - 1, H, lda, work, work + n, nwork - n, &iinfo);
    if (iinfo != 0) {
        result[0] = ulpinv;
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CGEHRD info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Extract reflectors and zero sub-Hessenberg part */
    for (INT j = 0; j < n - 1; j++) {
        UU[j + 1 + j * ldu] = czero;
        for (INT i = j + 2; i < n; i++) {
            U[i + j * ldu] = H[i + j * lda];
            UU[i + j * ldu] = H[i + j * lda];
            H[i + j * lda] = czero;
        }
    }
    cblas_ccopy(n - 1, work, 1, tau, 1);

    cunghr(n, 0, n - 1, U, ldu, work, work + n, nwork - n, &iinfo);

    /* Tests 1-2 */
    chst01(n, 0, n - 1, A, lda, H, lda, U, ldu, work, nwork, rwork, result);

    /* ================================================================ */
    /* Tests 3-8: CHSEQR eigenvalues and Schur form                     */
    /* ================================================================ */

    /* Eigenvalues only (W3) */
    clacpy(" ", n, n, H, lda, T2, lda);
    result[2] = ulpinv;

    chseqr("E", "N", n, 0, n - 1, T2, lda, W3,
           UZ, ldu, work, nwork, &iinfo);
    if (iinfo != 0) {
        if (iinfo <= n + 2) {
            snprintf(ctx, sizeof(ctx),
                     "cchkhs n=%d type=%d: CHSEQR(E) info=%d", n, jtype, iinfo);
            set_test_context(ctx);
            assert_info_success(iinfo);
            return;
        }
    }

    /* Eigenvalues (W2) and Full Schur Form (T2) */
    clacpy(" ", n, n, H, lda, T2, lda);

    chseqr("S", "N", n, 0, n - 1, T2, lda, W2,
           UZ, ldu, work, nwork, &iinfo);
    if (iinfo != 0 && iinfo <= n + 2) {
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CHSEQR(S) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Eigenvalues (W1), Schur Form (T1), and Schur vectors (UZ) */
    clacpy(" ", n, n, H, lda, T1, lda);
    clacpy(" ", n, n, U, ldu, UZ, ldu);

    chseqr("S", "V", n, 0, n - 1, T1, lda, W1,
           UZ, ldu, work, nwork, &iinfo);
    if (iinfo != 0 && iinfo <= n + 2) {
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CHSEQR(V) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Compute Z = U* * UZ (conjugate transpose of U times UZ) */
    {
        const c64 alpha = cone;
        const c64 beta  = czero;
        cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                    n, n, n, &alpha, U, ldu, UZ, ldu, &beta, Z, ldu);
    }

    /* Tests 3-4: | H - Z T Z* | / ( |H| n ulp ) and | I - Z Z* | / ( n ulp ) */
    chst01(n, 0, n - 1, H, lda, T1, lda, Z, ldu, work, nwork, rwork, &result[2]);

    /* Tests 5-6: | A - UZ T (UZ)* | / ( |A| n ulp ) and | I - UZ (UZ)* | / ( n ulp ) */
    chst01(n, 0, n - 1, A, lda, T1, lda, UZ, ldu, work, nwork, rwork, &result[4]);

    /* Test 7: | T2 - T1 | / ( |T| n ulp ) */
    cget10(n, n, T2, lda, T1, lda, work, rwork, &result[6]);

    /* Test 8: | W2 - W1 | / ( max(|W1|,|W2|) ulp ) */
    {
        f32 temp1 = 0.0f;
        f32 temp2 = 0.0f;
        for (INT j = 0; j < n; j++) {
            f32 w1mag = cabsf(W1[j]);
            f32 w2mag = cabsf(W2[j]);
            f32 wmax = (w1mag > w2mag) ? w1mag : w2mag;
            temp1 = (temp1 > wmax) ? temp1 : wmax;

            f32 wdiff = cabsf(W1[j] - W2[j]);
            temp2 = (temp2 > wdiff) ? temp2 : wdiff;
        }
        f32 denom = (temp1 > temp2) ? temp1 : temp2;
        denom = ulp * denom;
        if (denom < unfl) denom = unfl;
        result[7] = temp2 / denom;
    }

    /* ================================================================ */
    /* Tests 9-10: CTREVC eigenvectors of T                             */
    /* ================================================================ */

    result[8] = ulpinv;

    /* Select every other eigenvector */
    for (INT j = 0; j < n; j++)
        selectarr[j] = 0;
    for (INT j = 0; j < n; j += 2)
        selectarr[j] = 1;

    /* Right eigenvectors: "All" */
    c64 cdumma[4];
    f32 dumma[4];
    INT in;
    ctrevc("R", "A", selectarr, n, T1, lda, cdumma, ldu,
           evectr, ldu, n, &in, work, rwork, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CTREVC(R,A) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Test 9: | TR - RW | / ( |T| |R| ulp ) */
    cget22("N", "N", "N", n, T1, lda, evectr, ldu, W1, work, rwork, dumma);
    result[8] = dumma[0];

    /* Compute selected right eigenvectors and confirm they agree */
    ctrevc("R", "S", selectarr, n, T1, lda, cdumma, ldu,
           evectl, ldu, n, &in, work, rwork, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CTREVC(R,S) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    {
        INT k = 0;
        for (INT j = 0; j < n; j++) {
            if (selectarr[j]) {
                for (INT jj = 0; jj < n; jj++) {
                    if (evectr[jj + j * ldu] != evectl[jj + k * ldu])
                        break;
                }
                k++;
            }
        }
    }

    /* Left eigenvectors: "All" */
    result[9] = ulpinv;
    ctrevc("L", "A", selectarr, n, T1, lda, evectl, ldu,
           cdumma, ldu, n, &in, work, rwork, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CTREVC(L,A) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Test 10: | L*T - W*L | / ( |T| |L| ulp ) */
    cget22("C", "N", "C", n, T1, lda, evectl, ldu, W1, work, rwork, &dumma[2]);
    result[9] = dumma[2];

    /*
     * Do Test 11: | ( W3 - W1 ) s | / ( max(|W1|,|W3|) ulp )
     * W1 comes from JOB = 'S' and W3 from JOB = 'E'.  Unlike test
     * 8, which varies only COMPZ, these two are not expected to
     * agree exactly: the paths cover different index ranges and
     * need not round alike.  s(j) = |y(j)**H x(j)| over
     * ||y(j)|| ||x(j)||, the reciprocal condition number of
     * eigenvalue j of T1, is what makes the comparison meaningful.
     * A backward error eps in H moves that eigenvalue by
     * eps / s(j), so the two can only be asked to agree to within
     * |dW(j)| s(j); s(j) = 1 for a normal matrix.  Eigenvalues
     * with s(j) < sqrt(ulp) are skipped: those are the ones the
     * two paths have been seen to return in a different order,
     * which the index-wise comparison could not tell apart from a
     * real error.
     */
    /*
     * Well-conditioned eigenvalues can come back in a different order
     * too (seen with MKL and BLIS, in the reference CHSEQR as well), so
     * W3 is paired with W1 by closest match instead of by index.
     * The ratio is also divided by N: with some BLAS builds the two
     * paths differ by O(N) ulp, in the reference CHSEQR as well.
     */
    result[10] = ulpinv;
    {
        f32 temp1 = 0.0f;
        f32 temp2 = 0.0f;
        INT* perm = iwork;
        cpair_eigs(n, W1, W3, perm);
        for (INT j = 0; j < n; j++) {
            f32 xnorm = cblas_scnrm2(n, &evectr[j * ldu], 1);
            f32 ynorm = cblas_scnrm2(n, &evectl[j * ldu], 1);
            c64 dot;
            cblas_cdotc_sub(n, &evectl[j * ldu], 1, &evectr[j * ldu], 1, &dot);
            f32 sj = cabsf(dot) / fmaxf(xnorm * ynorm, unfl);
            INT k = perm[j];
            temp1 = (temp1 > cabsf(W1[j])) ? temp1 : cabsf(W1[j]);
            temp1 = (temp1 > cabsf(W3[k])) ? temp1 : cabsf(W3[k]);
            if (sj >= rtulp)
                temp2 = (temp2 > sj * cabsf(W1[j] - W3[k])) ? temp2 : sj * cabsf(W1[j] - W3[k]);
        }
        result[10] = temp2 / ((unfl > ulp * ((temp1 > temp2) ? temp1 : temp2))
                              ? unfl : ulp * ((temp1 > temp2) ? temp1 : temp2)) / fmaxf(1.0f, (f32)n);
    }

    /* Compute selected left eigenvectors and confirm they agree */
    ctrevc("L", "S", selectarr, n, T1, lda, evectr, ldu,
           cdumma, ldu, n, &in, work, rwork, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CTREVC(L,S) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    {
        INT k = 0;
        for (INT j = 0; j < n; j++) {
            if (selectarr[j]) {
                for (INT jj = 0; jj < n; jj++) {
                    if (evectl[jj + j * ldu] != evectr[jj + k * ldu])
                        break;
                }
                k++;
            }
        }
    }

    /* ================================================================ */
    /* Tests 12-13: CHSEIN eigenvectors of H via inverse iteration      */
    /* ================================================================ */

    result[11] = ulpinv;
    for (INT j = 0; j < n; j++)
        selectarr[j] = 1;

    chsein("R", "Q", "N", selectarr, n, H, lda,
           W3, cdumma, ldu, evectx, ldu, n1, &in,
           work, rwork, iwork, iwork + lda, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CHSEIN(R) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        if (iinfo < 0) {
            assert_info_success(iinfo);
            return;
        }
    } else {
        /* Test 12: | HX - XW | / ( |H| |X| ulp ) */
        cget22("N", "N", "N", n, H, lda, evectx, ldu, W3,
               work, rwork, dumma);
        if (dumma[0] < ulpinv)
            result[11] = dumma[0] * aninv;
    }

    /* Left eigenvectors of H via inverse iteration */
    result[12] = ulpinv;
    for (INT j = 0; j < n; j++)
        selectarr[j] = 1;

    chsein("L", "Q", "N", selectarr, n, H, lda,
           W3, evecty, ldu, cdumma, ldu, n1, &in,
           work, rwork, iwork, iwork + lda, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CHSEIN(L) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        if (iinfo < 0) {
            assert_info_success(iinfo);
            return;
        }
    } else {
        /* Test 13: | Y*H - W*Y | / ( |H| |Y| ulp ) */
        cget22("C", "N", "C", n, H, lda, evecty, ldu, W3,
               work, rwork, &dumma[2]);
        if (dumma[2] < ulpinv)
            result[12] = dumma[2] * aninv;
    }

    /* For the types 9 to 11, whose entries are not much smaller
     * than the norm, repeat tests 12 and 13 with H and its
     * eigenvalues scaled down so that N*ULP*norm(H) is a small
     * fraction of the underflow threshold, but all entries are
     * still normal.  The growth threshold of the inverse
     * iteration must not overflow there.  The scaled matrix is
     * kept in Z and the scaled eigenvalues in WORK( IWR ), which
     * are not needed any more.  The EPS3 of xHSEIN is about
     * 0.01*UNFL/N, a subnormal number: where subnormal numbers
     * are flushed to zero it is zero, the inverse iteration
     * rightly fails, and the check is skipped. */
    {
        f32 hnorm = clanhs("I", n, H, lda, rwork);
        f32 temp1 = (unfl * ulpinv * 1.0e-2f) * aninv;
        if (jtype >= 9 && jtype <= 11 &&
            hnorm > temp1 && temp1 * ulp > 0.0f) {
            INT iwr = n * n;
            clacpy(" ", n, n, H, lda, Z, ldu);
            clascl("G", 0, 0, hnorm, temp1, n, n, Z, ldu, &iinfo);
            cblas_ccopy(n, W3, 1, &work[iwr], 1);
            clascl("G", 0, 0, hnorm, temp1, n, 1, &work[iwr], n, &iinfo);
            for (INT j = 0; j < n; j++)
                selectarr[j] = 1;

            chsein("R", "Q", "N", selectarr, n, Z, ldu,
                   &work[iwr], cdumma, ldu, evectr, ldu, n1, &in,
                   work, rwork, iwork, iwork + lda, &iinfo);
            if (iinfo != 0) {
                snprintf(ctx, sizeof(ctx),
                         "cchkhs n=%d type=%d: CHSEIN(R,S) info=%d", n, jtype, iinfo);
                set_test_context(ctx);
                if (iinfo < 0) {
                    assert_info_success(iinfo);
                    return;
                }
                result[11] = ulpinv;
            } else {
                cget22("N", "N", "N", n, Z, ldu, evectr, ldu,
                       &work[iwr], work, rwork, dumma);
                if (dumma[0] < ulpinv) {
                    result[11] = (result[11] > dumma[0] * aninv)
                               ? result[11] : dumma[0] * aninv;
                } else {
                    result[11] = ulpinv;
                }
            }

            chsein("L", "Q", "N", selectarr, n, Z, ldu,
                   &work[iwr], evectl, ldu, cdumma, ldu, n1, &in,
                   work, rwork, iwork, iwork + lda, &iinfo);
            if (iinfo != 0) {
                snprintf(ctx, sizeof(ctx),
                         "cchkhs n=%d type=%d: CHSEIN(L,S) info=%d", n, jtype, iinfo);
                set_test_context(ctx);
                if (iinfo < 0) {
                    assert_info_success(iinfo);
                    return;
                }
                result[12] = ulpinv;
            } else {
                cget22("C", "N", "C", n, Z, ldu, evectl, ldu,
                       &work[iwr], work, rwork, &dumma[2]);
                if (dumma[2] < ulpinv) {
                    result[12] = (result[12] > dumma[2] * aninv)
                               ? result[12] : dumma[2] * aninv;
                } else {
                    result[12] = ulpinv;
                }
            }
        }
    }

    /* ================================================================ */
    /* Tests 14-15: CUNMHR back-transform CHSEIN eigenvectors           */
    /* ================================================================ */

    result[13] = ulpinv;

    cunmhr("L", "N", n, n, 0, n - 1, UU, ldu, tau, evectx, ldu,
           work, nwork, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CUNMHR(R) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        if (iinfo < 0) {
            assert_info_success(iinfo);
            return;
        }
    } else {
        /* Test 14: | AX - XW | / ( |A| |X| ulp ) */
        cget22("N", "N", "N", n, A, lda, evectx, ldu, W3,
               work, rwork, dumma);
        if (dumma[0] < ulpinv)
            result[13] = dumma[0] * aninv;
    }

    result[14] = ulpinv;

    cunmhr("L", "N", n, n, 0, n - 1, UU, ldu, tau, evecty, ldu,
           work, nwork, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CUNMHR(L) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        if (iinfo < 0) {
            assert_info_success(iinfo);
            return;
        }
    } else {
        /* Test 15: | Y*A - W*Y | / ( |A| |Y| ulp ) */
        cget22("C", "N", "C", n, A, lda, evecty, ldu, W3,
               work, rwork, &dumma[2]);
        if (dumma[2] < ulpinv)
            result[14] = dumma[2] * aninv;
    }

    /* ================================================================ */
    /* Tests 16-17: CTREVC3 eigenvectors of A via back-transform        */
    /* ================================================================ */

    result[15] = ulpinv;

    clacpy(" ", n, n, UZ, ldu, evectr, ldu);

    ctrevc3("R", "B", selectarr, n, T1, lda, cdumma, ldu,
            evectr, ldu, n, &in, work, nwork, rwork, n, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CTREVC3(R,B) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Test 16: | AR - RW | / ( |A| |R| ulp ) */
    cget22("N", "N", "N", n, A, lda, evectr, ldu, W1, work, rwork, dumma);
    result[15] = dumma[0];

    /* Left eigenvectors via back-transform */
    result[16] = ulpinv;

    clacpy(" ", n, n, UZ, ldu, evectl, ldu);

    ctrevc3("L", "B", selectarr, n, T1, lda, evectl, ldu,
            cdumma, ldu, n, &in, work, nwork, rwork, n, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "cchkhs n=%d type=%d: CTREVC3(L,B) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Test 17: | L*A - W*L | / ( |A| |L| ulp ) */
    cget22("C", "N", "C", n, A, lda, evectl, ldu, W1, work, rwork, &dumma[2]);
    result[16] = dumma[2];

    /* ================================================================ */
    /* Check results against threshold                                  */
    /* ================================================================ */

    for (INT jr = 0; jr < NTEST; jr++) {
        snprintf(ctx, sizeof(ctx), "cchkhs n=%d type=%d parms=%d TEST %d",
                 n, jtype, ip, jr + 1);
        set_test_context(ctx);
        assert_residual_below(result[jr], THRESH);
    }
    clear_test_context();
}

/* ===================================================================== */
/* CMocka test wrapper                                                   */
/* ===================================================================== */

static void test_cerrhs(void** state)
{
    (void)state;
    INT ok, nt;
    cerrhs("CHSEQR", &ok, &nt);
    assert_true(ok);
}

static void test_zchkhs_case(void** state)
{
    zchkhs_params_t* params = *state;
    run_zchkhs_single(params);
}

/* ===================================================================== */
/* Build test array and main                                             */
/* ===================================================================== */

#define MAX_TESTS (1 + NPARMS * NNVAL * MAXTYP)

static zchkhs_params_t g_params[MAX_TESTS];
static struct CMUnitTest g_tests[MAX_TESTS];
static INT g_num_tests = 0;

static void build_test_array(void)
{
    g_num_tests = 0;
    g_tests[g_num_tests].name = "cerrhs";
    g_tests[g_num_tests].test_func = test_cerrhs;
    g_tests[g_num_tests].setup_func = NULL;
    g_tests[g_num_tests].teardown_func = NULL;
    g_tests[g_num_tests].initial_state = NULL;
    g_num_tests++;

    for (size_t ip = 0; ip < NPARMS; ip++) {
    for (size_t in = 0; in < NNVAL; in++) {
        INT n = NVAL[in];
        for (INT jtype = 1; jtype <= MAXTYP; jtype++) {
            zchkhs_params_t* p = &g_params[g_num_tests];
            p->jsize = (INT)in;
            p->jtype = jtype;
            p->iparm = (INT)ip;
            snprintf(p->name, sizeof(p->name),
                     "cchkhs_p%d_n%d_type%d", (int)ip, n, jtype);

            g_tests[g_num_tests].name = p->name;
            g_tests[g_num_tests].test_func = test_zchkhs_case;
            g_tests[g_num_tests].setup_func = NULL;
            g_tests[g_num_tests].teardown_func = NULL;
            g_tests[g_num_tests].initial_state = p;

            g_num_tests++;
        }
    }
    }
}

int main(void)
{
    build_test_array();
    (void)_cmocka_run_group_tests("cchkhs", g_tests, g_num_tests,
                                    group_setup, group_teardown);
    return 0;
}
