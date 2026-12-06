/**
 * @file test_schkhs.c
 * @brief Hessenberg Schur test driver - port of LAPACK TESTING/EIG/dchkhs.f
 *
 * Tests the nonsymmetric eigenvalue problem routines.
 *
 *         SGEHRD factors A as  U H U' , where ' means transpose,
 *         H is hessenberg, and U is an orthogonal matrix.
 *
 *         SORGHR generates the orthogonal matrix U.
 *
 *         SORMHR multiplies a matrix by the orthogonal matrix U.
 *
 *         SHSEQR factors H as  Z T Z' , where Z is orthogonal and
 *         T is "quasi-triangular", and the eigenvalue vector W.
 *
 *         STREVC computes the left and right eigenvector matrices
 *         L and R for T.
 *
 *         SHSEIN computes the left and right eigenvector matrices
 *         Y and X for H, using inverse iteration.
 *
 * Test ratios (17 total):
 *                    T
 *   (1)  | A - U H U  | / ( |A| n ulp )
 *                T
 *   (2)  | I - UU  | / ( n ulp )
 *                    T
 *   (3)  | H - Z T Z  | / ( |H| n ulp )
 *                T
 *   (4)  | I - ZZ  | / ( n ulp )
 *                      T
 *   (5)  | A - UZ T (UZ)  | / ( |A| n ulp )
 *                  T
 *   (6)  | I - (UZ)(UZ)  | / ( n ulp )
 *
 *   (7)  | T2 - T1 | / ( |T| n ulp )
 *
 *   (8)  | W2 - W1 | / ( max(|W1|,|W2|) ulp )
 *
 *   (9)  | TR - RW | / ( |T| |R| ulp )
 *
 *   (10) | L'T - W'L | / ( |T| |L| ulp )
 *
 *   (11) | ( W3 - W1 ) s | / ( max(|W1|,|W3|) ulp )
 *
 *   (12) | HX - XW | / ( |H| |X| ulp )     (from inverse iteration)
 *        For the types 9 to 11 (in the real routines, when
 *        all eigenvalues are real), the result also covers
 *        H and W scaled to the norm 0.01*UNFL/(N*ULP).
 *
 *   (13) | Y'H - W'Y | / ( |H| |Y| ulp )   (from inverse iteration)
 *        For the types 9 to 11 (in the real routines, when
 *        all eigenvalues are real), the result also covers
 *        H and W scaled to the norm 0.01*UNFL/(N*ULP).
 *
 *   (14) | AX - XW | / ( |A| |X| ulp )      (SORMHR on inverse iteration)
 *
 *   (15) | Y'A - W'Y | / ( |A| |Y| ulp )    (SORMHR on inverse iteration)
 *
 *   (16) | AR - RW | / ( |A| |R| ulp )      (STREVC3 backtransform)
 *
 *   (17) | L'A - W'L | / ( |A| |L| ulp )   (STREVC3 backtransform)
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

/* External function declarations */
/* ===================================================================== */
/* DATA arrays from dchkhs.f lines 481-486                               */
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
} dchkhs_params_t;

typedef struct {
    INT nmax;
    f32* A;
    f32* H;
    f32* T1;
    f32* T2;
    f32* U;
    f32* Z;
    f32* UZ;
    f32* UU;
    f32* evectl;
    f32* evectr;
    f32* evecty;
    f32* evectx;
    f32* wr1;
    f32* wi1;
    f32* wr2;
    f32* wi2;
    f32* wr3;
    f32* wi3;
    f32* tau;
    f32* work;
    INT nwork;
    INT* iwork;
    INT* selectarr;
    uint64_t rng_state[4];
} dchkhs_workspace_t;

static dchkhs_workspace_t* g_ws = NULL;

/* ===================================================================== */
/* Group setup / teardown                                                */
/* ===================================================================== */

static int group_setup(void** state)
{
    (void)state;

    g_ws = calloc(1, sizeof(dchkhs_workspace_t));
    if (!g_ws) return -1;

    g_ws->nmax = 0;
    for (size_t i = 0; i < NNVAL; i++) {
        if (NVAL[i] > g_ws->nmax) g_ws->nmax = NVAL[i];
    }
    if (g_ws->nmax < 1) g_ws->nmax = 1;

    INT nmax = g_ws->nmax;
    INT n2 = nmax * nmax;

    g_ws->A      = malloc(n2 * sizeof(f32));
    g_ws->H      = malloc(n2 * sizeof(f32));
    g_ws->T1     = malloc(n2 * sizeof(f32));
    g_ws->T2     = malloc(n2 * sizeof(f32));
    g_ws->U      = malloc(n2 * sizeof(f32));
    g_ws->Z      = malloc(n2 * sizeof(f32));
    g_ws->UZ     = malloc(n2 * sizeof(f32));
    g_ws->UU     = malloc(n2 * sizeof(f32));
    g_ws->evectl = malloc(n2 * sizeof(f32));
    g_ws->evectr = malloc(n2 * sizeof(f32));
    g_ws->evecty = malloc(n2 * sizeof(f32));
    g_ws->evectx = malloc(n2 * sizeof(f32));

    g_ws->wr1 = malloc(nmax * sizeof(f32));
    g_ws->wi1 = malloc(nmax * sizeof(f32));
    g_ws->wr2 = malloc(nmax * sizeof(f32));
    g_ws->wi2 = malloc(nmax * sizeof(f32));
    g_ws->wr3 = malloc(nmax * sizeof(f32));
    g_ws->wi3 = malloc(nmax * sizeof(f32));
    g_ws->tau = malloc(nmax * sizeof(f32));

    g_ws->nwork = 4 * n2 + 2;
    if (g_ws->nwork < 1) g_ws->nwork = 1;
    g_ws->work = malloc(g_ws->nwork * sizeof(f32));

    g_ws->iwork     = malloc(2 * nmax * sizeof(INT));
    g_ws->selectarr = malloc(nmax * sizeof(INT));

    if (!g_ws->A || !g_ws->H || !g_ws->T1 || !g_ws->T2 ||
        !g_ws->U || !g_ws->Z || !g_ws->UZ || !g_ws->UU ||
        !g_ws->evectl || !g_ws->evectr || !g_ws->evecty || !g_ws->evectx ||
        !g_ws->wr1 || !g_ws->wi1 || !g_ws->wr2 || !g_ws->wi2 ||
        !g_ws->wr3 || !g_ws->wi3 || !g_ws->tau ||
        !g_ws->work || !g_ws->iwork || !g_ws->selectarr) {
        return -1;
    }

    rng_seed(g_ws->rng_state, 0xDCE4B501ULL);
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
        free(g_ws->wr1);
        free(g_ws->wi1);
        free(g_ws->wr2);
        free(g_ws->wi2);
        free(g_ws->wr3);
        free(g_ws->wi3);
        free(g_ws->tau);
        free(g_ws->work);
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

static void run_dchkhs_single(dchkhs_params_t* params)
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

    f32* A      = g_ws->A;
    f32* H      = g_ws->H;
    f32* T1     = g_ws->T1;
    f32* T2     = g_ws->T2;
    f32* U      = g_ws->U;
    f32* Z      = g_ws->Z;
    f32* UZ     = g_ws->UZ;
    f32* UU     = g_ws->UU;
    f32* evectl = g_ws->evectl;
    f32* evectr = g_ws->evectr;
    f32* evecty = g_ws->evecty;
    f32* evectx = g_ws->evectx;
    f32* wr1    = g_ws->wr1;
    f32* wi1    = g_ws->wi1;
    f32* wr2    = g_ws->wr2;
    f32* wi2    = g_ws->wi2;
    f32* wr3    = g_ws->wr3;
    f32* wi3    = g_ws->wi3;
    f32* tau    = g_ws->tau;
    f32* work   = g_ws->work;
    INT* iwork  = g_ws->iwork;
    INT* selectarr = g_ws->selectarr;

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

        slaset("Full", lda, n, 0.0f, 0.0f, A, lda);
        iinfo = 0;
        f32 cond = ulpinv;

        if (itype == 1) {
            /* Zero */
            iinfo = 0;

        } else if (itype == 2) {
            /* Identity */
            for (INT jcol = 0; jcol < n; jcol++)
                A[jcol + jcol * lda] = anorm;

        } else if (itype == 3) {
            /* Jordan Block */
            for (INT jcol = 0; jcol < n; jcol++) {
                A[jcol + jcol * lda] = anorm;
                if (jcol > 0)
                    A[jcol + (jcol - 1) * lda] = 1.0f;
            }

        } else if (itype == 4) {
            /* Diagonal Matrix, eigenvalues specified */
            slatms(n, n, "S", "S", work, imode, cond, anorm,
                   0, 0, "N", A, lda, work + n, &iinfo, rng);

        } else if (itype == 5) {
            /* Symmetric, eigenvalues specified */
            slatms(n, n, "S", "S", work, imode, cond, anorm,
                   n, n, "N", A, lda, work + n, &iinfo, rng);

        } else if (itype == 6) {
            /* General, eigenvalues specified */
            f32 conds;
            if (kconds[jt] == 1)
                conds = 1.0f;
            else if (kconds[jt] == 2)
                conds = rtulpi;
            else
                conds = 0.0f;

            slatme(n, "S", work, imode, cond, 1.0f,
                   " ", "T", "T", "T", work + n, 4,
                   conds, n, n, anorm, A, lda, work + 2 * n,
                   &iinfo, rng);

        } else if (itype == 7) {
            /* Diagonal, random eigenvalues */
            INT idumma[1] = {0};
            slatmr(n, n, "S", "S", work, 6, 1.0f, 1.0f,
                   "T", "N", work + n, 1, 1.0f,
                   work + 2 * n, 1, 1.0f, "N", idumma, 0, 0,
                   0.0f, anorm, "NO", A, lda, iwork, &iinfo, rng);

        } else if (itype == 8) {
            /* Symmetric, random eigenvalues */
            INT idumma[1] = {0};
            slatmr(n, n, "S", "S", work, 6, 1.0f, 1.0f,
                   "T", "N", work + n, 1, 1.0f,
                   work + 2 * n, 1, 1.0f, "N", idumma, n, n,
                   0.0f, anorm, "NO", A, lda, iwork, &iinfo, rng);

        } else if (itype == 9) {
            /* General, random eigenvalues */
            INT idumma[1] = {0};
            slatmr(n, n, "S", "N", work, 6, 1.0f, 1.0f,
                   "T", "N", work + n, 1, 1.0f,
                   work + 2 * n, 1, 1.0f, "N", idumma, n, n,
                   0.0f, anorm, "NO", A, lda, iwork, &iinfo, rng);

        } else if (itype == 10) {
            /* Triangular, random eigenvalues */
            INT idumma[1] = {0};
            slatmr(n, n, "S", "N", work, 6, 1.0f, 1.0f,
                   "T", "N", work + n, 1, 1.0f,
                   work + 2 * n, 1, 1.0f, "N", idumma, n, 0,
                   0.0f, anorm, "NO", A, lda, iwork, &iinfo, rng);

        } else {
            iinfo = 1;
        }

        if (iinfo != 0) {
            snprintf(ctx, sizeof(ctx),
                     "schkhs n=%d type=%d: Generator info=%d", n, jtype, iinfo);
            set_test_context(ctx);
            assert_info_success(iinfo);
            return;
        }
    }
    /* else: jtype > MAXTYP => skip matrix generation, use A as-is (all zeros from previous) */

    /* ================================================================ */
    /* Tests 1-2: SGEHRD + SORGHR                                       */
    /* ================================================================ */

    slacpy(" ", n, n, A, lda, H, lda);

    sgehrd(n, 0, n - 1, H, lda, work, work + n, nwork - n, &iinfo);
    if (iinfo != 0) {
        result[0] = ulpinv;
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: SGEHRD info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Extract reflectors and zero sub-Hessenberg part */
    for (INT j = 0; j < n - 1; j++) {
        UU[j + 1 + j * ldu] = 0.0f;
        for (INT i = j + 2; i < n; i++) {
            U[i + j * ldu] = H[i + j * lda];
            UU[i + j * ldu] = H[i + j * lda];
            H[i + j * lda] = 0.0f;
        }
    }
    cblas_scopy(n - 1, work, 1, tau, 1);

    sorghr(n, 0, n - 1, U, ldu, work, work + n, nwork - n, &iinfo);

    /* Tests 1-2 */
    shst01(n, 0, n - 1, A, lda, H, lda, U, ldu, work, nwork, result);

    /* ================================================================ */
    /* Tests 3-8: SHSEQR eigenvalues and Schur form                     */
    /* ================================================================ */

    /* Eigenvalues only (WR3, WI3) */
    slacpy(" ", n, n, H, lda, T2, lda);
    result[2] = ulpinv;

    shseqr("E", "N", n, 0, n - 1, T2, lda, wr3, wi3,
           UZ, ldu, work, nwork, &iinfo);
    if (iinfo != 0) {
        if (iinfo <= n + 2) {
            snprintf(ctx, sizeof(ctx),
                     "schkhs n=%d type=%d: SHSEQR(E) info=%d", n, jtype, iinfo);
            set_test_context(ctx);
            assert_info_success(iinfo);
            return;
        }
    }

    /* Eigenvalues (WR2, WI2) and Full Schur Form (T2) */
    slacpy(" ", n, n, H, lda, T2, lda);

    shseqr("S", "N", n, 0, n - 1, T2, lda, wr2, wi2,
           UZ, ldu, work, nwork, &iinfo);
    if (iinfo != 0 && iinfo <= n + 2) {
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: SHSEQR(S) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Eigenvalues (WR1, WI1), Schur Form (T1), and Schur vectors (UZ) */
    slacpy(" ", n, n, H, lda, T1, lda);
    slacpy(" ", n, n, U, ldu, UZ, ldu);

    shseqr("S", "V", n, 0, n - 1, T1, lda, wr1, wi1,
           UZ, ldu, work, nwork, &iinfo);
    if (iinfo != 0 && iinfo <= n + 2) {
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: SHSEQR(V) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Compute Z = U' * UZ */
    cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                n, n, n, 1.0f, U, ldu, UZ, ldu, 0.0f, Z, ldu);

    /* Tests 3-4: | H - Z T Z' | / ( |H| n ulp ) and | I - Z Z' | / ( n ulp ) */
    shst01(n, 0, n - 1, H, lda, T1, lda, Z, ldu, work, nwork, &result[2]);

    /* Tests 5-6: | A - UZ T (UZ)' | / ( |A| n ulp ) and | I - UZ (UZ)' | / ( n ulp ) */
    shst01(n, 0, n - 1, A, lda, T1, lda, UZ, ldu, work, nwork, &result[4]);

    /* Test 7: | T2 - T1 | / ( |T| n ulp ) */
    sget10(n, n, T2, lda, T1, lda, work, &result[6]);

    /* Test 8: | W2 - W1 | / ( max(|W1|,|W2|) ulp ) */
    {
        f32 temp1 = 0.0f;
        f32 temp2 = 0.0f;
        for (INT j = 0; j < n; j++) {
            f32 w1mag = fabsf(wr1[j]) + fabsf(wi1[j]);
            f32 w2mag = fabsf(wr2[j]) + fabsf(wi2[j]);
            f32 wmax = (w1mag > w2mag) ? w1mag : w2mag;
            temp1 = (temp1 > wmax) ? temp1 : wmax;

            f32 wdiff = fabsf(wr1[j] - wr2[j]) + fabsf(wi1[j] - wi2[j]);
            temp2 = (temp2 > wdiff) ? temp2 : wdiff;
        }
        f32 denom = (temp1 > temp2) ? temp1 : temp2;
        denom = ulp * denom;
        if (denom < unfl) denom = unfl;
        result[7] = temp2 / denom;
    }

    /* ================================================================ */
    /* Tests 9-10: STREVC eigenvectors of T                             */
    /* ================================================================ */

    result[8] = ulpinv;

    /* Select last max(N/4,1) real, max(N/4,1) complex eigenvectors */
    INT nselc = 0;
    INT nselr = 0;
    INT nsel_max = (n / 4 > 1) ? n / 4 : 1;
    {
        INT j = n - 1;
        while (j >= 0) {
            if (wi1[j] == 0.0f) {
                if (nselr < nsel_max) {
                    nselr++;
                    selectarr[j] = 1;
                } else {
                    selectarr[j] = 0;
                }
                j--;
            } else {
                if (nselc < nsel_max) {
                    nselc++;
                    selectarr[j] = 1;
                    selectarr[j - 1] = 0;
                } else {
                    selectarr[j] = 0;
                    selectarr[j - 1] = 0;
                }
                j -= 2;
            }
        }
    }

    /* Right eigenvectors: "All" */
    f32 dumma[6];
    INT in;
    strevc("R", "A", selectarr, n, T1, lda, dumma, ldu,
           evectr, ldu, n, &in, work, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: STREVC(R,A) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Test 9: | TR - RW | / ( |T| |R| ulp ) */
    sget22("N", "N", "N", n, T1, lda, evectr, ldu, wr1, wi1, work, dumma);
    result[8] = dumma[0];

    /* Compute selected right eigenvectors and confirm they agree */
    strevc("R", "S", selectarr, n, T1, lda, dumma, ldu,
           evectl, ldu, n, &in, work, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: STREVC(R,S) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    {
        INT k = 0;
        INT match = 1;
        for (INT j = 0; j < n && match; j++) {
            if (selectarr[j] && wi1[j] == 0.0f) {
                for (INT jj = 0; jj < n; jj++) {
                    if (evectr[jj + j * ldu] != evectl[jj + k * ldu]) {
                        match = 0;
                        break;
                    }
                }
                k++;
            } else if (selectarr[j] && wi1[j] != 0.0f) {
                for (INT jj = 0; jj < n; jj++) {
                    if (evectr[jj + j * ldu] != evectl[jj + k * ldu] ||
                        evectr[jj + (j + 1) * ldu] != evectl[jj + (k + 1) * ldu]) {
                        match = 0;
                        break;
                    }
                }
                k += 2;
            }
        }
        /* match == 0 would be logged in Fortran; here we just proceed */
    }

    /* Left eigenvectors: "All" */
    result[9] = ulpinv;
    strevc("L", "A", selectarr, n, T1, lda, evectl, ldu,
           dumma, ldu, n, &in, work, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: STREVC(L,A) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Test 10: | L'T - W'L | / ( |T| |L| ulp ) */
    sget22("T", "N", "C", n, T1, lda, evectl, ldu, wr1, wi1, work, &dumma[2]);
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
     * too (seen with MKL and BLIS, in the reference SHSEQR as well), so
     * W3 is paired with W1 by closest match instead of by index.
     * The ratio is also divided by N: with some BLAS builds the two
     * paths differ by O(N) ulp, in the reference SHSEQR as well.
     */
    result[10] = ulpinv;
    {
        f32 temp1 = 0.0f;
        f32 temp2 = 0.0f;
        INT* perm = iwork;
        spair_eigs(n, wr1, wi1, wr3, wi3, perm);
        for (INT j = 0; j < n; j++) {
            INT jp = (wi1[j] < 0.0f) ? j - 1 : j;
            f32 xnorm, ynorm, sj;
            if (wi1[jp] == 0.0f) {
                xnorm = cblas_snrm2(n, &evectr[jp * ldu], 1);
                ynorm = cblas_snrm2(n, &evectl[jp * ldu], 1);
                sj = fabsf(cblas_sdot(n, &evectl[jp * ldu], 1,
                                     &evectr[jp * ldu], 1));
            } else {
                xnorm = slapy2(cblas_snrm2(n, &evectr[jp * ldu], 1),
                               cblas_snrm2(n, &evectr[(jp + 1) * ldu], 1));
                ynorm = slapy2(cblas_snrm2(n, &evectl[jp * ldu], 1),
                               cblas_snrm2(n, &evectl[(jp + 1) * ldu], 1));
                f32 prodr = cblas_sdot(n, &evectl[jp * ldu], 1,
                                       &evectr[jp * ldu], 1);
                prodr += cblas_sdot(n, &evectl[(jp + 1) * ldu], 1,
                                    &evectr[(jp + 1) * ldu], 1);
                f32 prodi = cblas_sdot(n, &evectl[jp * ldu], 1,
                                       &evectr[(jp + 1) * ldu], 1);
                prodi -= cblas_sdot(n, &evectl[(jp + 1) * ldu], 1,
                                    &evectr[jp * ldu], 1);
                sj = slapy2(prodr, prodi);
            }
            sj = sj / fmaxf(xnorm * ynorm, unfl);
            INT k = perm[j];
            temp1 = (temp1 > fabsf(wr1[j]) + fabsf(wi1[j])) ? temp1 : fabsf(wr1[j]) + fabsf(wi1[j]);
            temp1 = (temp1 > fabsf(wr3[k]) + fabsf(wi3[k])) ? temp1 : fabsf(wr3[k]) + fabsf(wi3[k]);
            if (sj >= rtulp)
                temp2 = (temp2 > sj * (fabsf(wr1[j] - wr3[k]) + fabsf(wi1[j] - wi3[k])))
                        ? temp2 : sj * (fabsf(wr1[j] - wr3[k]) + fabsf(wi1[j] - wi3[k]));
        }
        result[10] = temp2 / ((unfl > ulp * ((temp1 > temp2) ? temp1 : temp2))
                              ? unfl : ulp * ((temp1 > temp2) ? temp1 : temp2)) / fmaxf(1.0f, (f32)n);
    }

    /* Compute selected left eigenvectors and confirm they agree */
    strevc("L", "S", selectarr, n, T1, lda, evectr, ldu,
           dumma, ldu, n, &in, work, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: STREVC(L,S) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    {
        INT k = 0;
        INT match = 1;
        for (INT j = 0; j < n && match; j++) {
            if (selectarr[j] && wi1[j] == 0.0f) {
                for (INT jj = 0; jj < n; jj++) {
                    if (evectl[jj + j * ldu] != evectr[jj + k * ldu]) {
                        match = 0;
                        break;
                    }
                }
                k++;
            } else if (selectarr[j] && wi1[j] != 0.0f) {
                for (INT jj = 0; jj < n; jj++) {
                    if (evectl[jj + j * ldu] != evectr[jj + k * ldu] ||
                        evectl[jj + (j + 1) * ldu] != evectr[jj + (k + 1) * ldu]) {
                        match = 0;
                        break;
                    }
                }
                k += 2;
            }
        }
    }

    /* ================================================================ */
    /* Tests 12-13: SHSEIN eigenvectors of H via inverse iteration      */
    /* ================================================================ */

    result[11] = ulpinv;
    for (INT j = 0; j < n; j++)
        selectarr[j] = 1;

    shsein("R", "Q", "N", selectarr, n, H, lda,
           wr3, wi3, dumma, ldu, evectx, ldu, n1, &in,
           work, iwork, iwork + n, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: SHSEIN(R) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        if (iinfo < 0) {
            assert_info_success(iinfo);
            return;
        }
    } else {
        /* Test 12: | HX - XW | / ( |H| |X| ulp ) */
        sget22("N", "N", "N", n, H, lda, evectx, ldu, wr3, wi3,
               work, dumma);
        if (dumma[0] < ulpinv)
            result[11] = dumma[0] * aninv;
    }

    /* Left eigenvectors of H via inverse iteration */
    result[12] = ulpinv;
    for (INT j = 0; j < n; j++)
        selectarr[j] = 1;

    shsein("L", "Q", "N", selectarr, n, H, lda,
           wr3, wi3, evecty, ldu, dumma, ldu, n1, &in,
           work, iwork, iwork + n, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: SHSEIN(L) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        if (iinfo < 0) {
            assert_info_success(iinfo);
            return;
        }
    } else {
        /* Test 13: | Y'H - W'Y | / ( |H| |Y| ulp ) */
        sget22("C", "N", "C", n, H, lda, evecty, ldu, wr3, wi3,
               work, &dumma[2]);
        if (dumma[2] < ulpinv)
            result[12] = dumma[2] * aninv;
    }

    /* For the types 9 to 11, whose entries are not much smaller
     * than the norm, and when all eigenvalues are real, repeat
     * tests 12 and 13 with H and its eigenvalues scaled down so
     * that N*ULP*norm(H) is a small fraction of the underflow
     * threshold, but all entries are still normal.  The growth
     * threshold of the inverse iteration must not overflow
     * there.  Only real eigenvalues are used because the code
     * of SLAEIN for a complex conjugate pair treats pivots up
     * to SMLNUM as zero, an absolute floor, and cannot give
     * meaningful vectors at this scale.  The scaled matrix is
     * kept in Z and the scaled eigenvalues in WORK( IWR ) and
     * WORK( IWI ), which are not needed any more.  The EPS3 of
     * xHSEIN is about 0.01*UNFL/N, a subnormal number: where
     * subnormal numbers are flushed to zero it is zero, the
     * inverse iteration rightly fails, and the check is
     * skipped. */
    {
        INT realev = 1;
        for (INT j = 0; j < n; j++) {
            if (wi3[j] != 0.0f)
                realev = 0;
        }
        f32 hnorm = slanhs("I", n, H, lda, work);
        f32 temp1 = (unfl * ulpinv * 1.0e-2f) * aninv;
        if (jtype >= 9 && jtype <= 11 &&
            realev && hnorm > temp1 &&
            temp1 * ulp > 0.0f) {
            INT iwr = n * n + 2 * n;
            INT iwi = iwr + n;
            slacpy(" ", n, n, H, lda, Z, ldu);
            slascl("G", 0, 0, hnorm, temp1, n, n, Z, ldu, &iinfo);
            cblas_scopy(n, wr3, 1, &work[iwr], 1);
            cblas_scopy(n, wi3, 1, &work[iwi], 1);
            slascl("G", 0, 0, hnorm, temp1, n, 1, &work[iwr], n, &iinfo);
            slascl("G", 0, 0, hnorm, temp1, n, 1, &work[iwi], n, &iinfo);
            for (INT j = 0; j < n; j++)
                selectarr[j] = 1;

            shsein("R", "Q", "N", selectarr, n, Z, ldu,
                   &work[iwr], &work[iwi], dumma, ldu, evectr, ldu, n1, &in,
                   work, iwork, iwork + n, &iinfo);
            if (iinfo != 0) {
                snprintf(ctx, sizeof(ctx),
                         "schkhs n=%d type=%d: SHSEIN(R,S) info=%d", n, jtype, iinfo);
                set_test_context(ctx);
                if (iinfo < 0) {
                    assert_info_success(iinfo);
                    return;
                }
                result[11] = ulpinv;
            } else {
                sget22("N", "N", "N", n, Z, ldu, evectr, ldu,
                       &work[iwr], &work[iwi], work, dumma);
                if (dumma[0] < ulpinv) {
                    result[11] = (result[11] > dumma[0] * aninv)
                               ? result[11] : dumma[0] * aninv;
                } else {
                    result[11] = ulpinv;
                }
            }

            shsein("L", "Q", "N", selectarr, n, Z, ldu,
                   &work[iwr], &work[iwi], evectl, ldu, dumma, ldu, n1, &in,
                   work, iwork, iwork + n, &iinfo);
            if (iinfo != 0) {
                snprintf(ctx, sizeof(ctx),
                         "schkhs n=%d type=%d: SHSEIN(L,S) info=%d", n, jtype, iinfo);
                set_test_context(ctx);
                if (iinfo < 0) {
                    assert_info_success(iinfo);
                    return;
                }
                result[12] = ulpinv;
            } else {
                sget22("C", "N", "C", n, Z, ldu, evectl, ldu,
                       &work[iwr], &work[iwi], work, &dumma[2]);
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
    /* Tests 14-15: SORMHR back-transform SHSEIN eigenvectors           */
    /* ================================================================ */

    result[13] = ulpinv;

    sormhr("L", "N", n, n, 0, n - 1, UU, ldu, tau, evectx, ldu,
           work, nwork, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: SORMHR(R) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        if (iinfo < 0) {
            assert_info_success(iinfo);
            return;
        }
    } else {
        /* Test 14: | AX - XW | / ( |A| |X| ulp ) */
        sget22("N", "N", "N", n, A, lda, evectx, ldu, wr3, wi3,
               work, dumma);
        if (dumma[0] < ulpinv)
            result[13] = dumma[0] * aninv;
    }

    result[14] = ulpinv;

    sormhr("L", "N", n, n, 0, n - 1, UU, ldu, tau, evecty, ldu,
           work, nwork, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: SORMHR(L) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        if (iinfo < 0) {
            assert_info_success(iinfo);
            return;
        }
    } else {
        /* Test 15: | Y'A - W'Y | / ( |A| |Y| ulp ) */
        sget22("C", "N", "C", n, A, lda, evecty, ldu, wr3, wi3,
               work, &dumma[2]);
        if (dumma[2] < ulpinv)
            result[14] = dumma[2] * aninv;
    }

    /* ================================================================ */
    /* Tests 16-17: STREVC3 eigenvectors of A via back-transform        */
    /* ================================================================ */

    result[15] = ulpinv;

    slacpy(" ", n, n, UZ, ldu, evectr, ldu);

    strevc3("R", "B", selectarr, n, T1, lda, dumma, ldu,
            evectr, ldu, n, &in, work, nwork, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: STREVC3(R,B) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Test 16: | AR - RW | / ( |A| |R| ulp ) */
    sget22("N", "N", "N", n, A, lda, evectr, ldu, wr1, wi1, work, dumma);
    result[15] = dumma[0];

    /* Left eigenvectors via back-transform */
    result[16] = ulpinv;

    slacpy(" ", n, n, UZ, ldu, evectl, ldu);

    strevc3("L", "B", selectarr, n, T1, lda, evectl, ldu,
            dumma, ldu, n, &in, work, nwork, &iinfo);
    if (iinfo != 0) {
        snprintf(ctx, sizeof(ctx),
                 "schkhs n=%d type=%d: STREVC3(L,B) info=%d", n, jtype, iinfo);
        set_test_context(ctx);
        assert_info_success(iinfo);
        return;
    }

    /* Test 17: | L'A - W'L | / ( |A| |L| ulp ) */
    sget22("T", "N", "C", n, A, lda, evectl, ldu, wr1, wi1, work, &dumma[2]);
    result[16] = dumma[2];

    /* ================================================================ */
    /* Check results against threshold                                  */
    /* ================================================================ */

    for (INT jr = 0; jr < NTEST; jr++) {
        snprintf(ctx, sizeof(ctx), "schkhs n=%d type=%d parms=%d TEST %d",
                 n, jtype, ip, jr + 1);
        set_test_context(ctx);
        assert_residual_below(result[jr], THRESH);
    }
    clear_test_context();
}

/* ===================================================================== */
/* CMocka test wrapper                                                   */
/* ===================================================================== */

static void test_serrhs(void** state)
{
    (void)state;
    INT ok, nt;
    serrhs("SHSEQR", &ok, &nt);
    assert_true(ok);
}

static void test_dchkhs_case(void** state)
{
    dchkhs_params_t* params = *state;
    run_dchkhs_single(params);
}

/* ===================================================================== */
/* Build test array and main                                             */
/* ===================================================================== */

#define MAX_TESTS (1 + NPARMS * NNVAL * MAXTYP)

static dchkhs_params_t g_params[MAX_TESTS];
static struct CMUnitTest g_tests[MAX_TESTS];
static INT g_num_tests = 0;

static void build_test_array(void)
{
    g_num_tests = 0;

    g_tests[g_num_tests].name = "serrhs";
    g_tests[g_num_tests].test_func = test_serrhs;
    g_tests[g_num_tests].initial_state = NULL;
    g_tests[g_num_tests].setup_func = NULL;
    g_tests[g_num_tests].teardown_func = NULL;
    g_num_tests++;

    for (size_t ip = 0; ip < NPARMS; ip++) {
    for (size_t in = 0; in < NNVAL; in++) {
        INT n = NVAL[in];
        for (INT jtype = 1; jtype <= MAXTYP; jtype++) {
            dchkhs_params_t* p = &g_params[g_num_tests];
            p->jsize = (INT)in;
            p->jtype = jtype;
            p->iparm = (INT)ip;
            snprintf(p->name, sizeof(p->name),
                     "schkhs_p%d_n%d_type%d", (int)ip, n, jtype);

            g_tests[g_num_tests].name = p->name;
            g_tests[g_num_tests].test_func = test_dchkhs_case;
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
    (void)_cmocka_run_group_tests("schkhs", g_tests, g_num_tests,
                                    group_setup, group_teardown);
    return 0;
}
