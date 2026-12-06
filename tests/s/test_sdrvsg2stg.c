/**
 * @file test_sdrvsg2stg.c
 * @brief DDRVSG2STG checks the real symmetric generalized eigenproblem drivers
 *        including SSYGV_2STAGE.
 *
 * Port of LAPACK TESTING/EIG/ddrvsg2stg.f
 */

#include "test_harness.h"
#include "verify.h"
#include "test_rng.h"
#include <math.h>
#include <string.h>

#define THRESH 20.0f
#define MAXTYP 21
/* NMAX of DCHKEE, which sizes the WORK and IWORK it passes to DDRVSG2STG */
#define CHKEE_NMAX 132

static const INT NVAL[] = {0, 1, 2, 3, 5, 10, 16, 20};
#define NNVAL (sizeof(NVAL) / sizeof(NVAL[0]))

/* NBVAL, NBMIN, NXVAL from dsg.in */
static const INT NBVAL[] = {1, 3, 20};
static const INT NBMIN[] = {2, 2, 2};
static const INT NXVAL[] = {1, 1, 1};
#define NPARMS (sizeof(NBVAL) / sizeof(NBVAL[0]))

/* Generalized symmetric eigenvalue routines */
/* Packed storage variants */
/* Banded storage variants */
/* Utility routines */
typedef struct {
    INT n;
    INT jtype;
    INT iparm;
    char name[96];
} ddrvsg2stg_params_t;

typedef struct {
    INT nmax;

    f32* A;
    f32* B;
    f32* Z;
    f32* AB;
    f32* BB;
    f32* AP;
    f32* BP;
    f32* D;
    f32* D2;

    f32* work;
    INT* iwork;
    INT nwork;
    INT liwork;

    f32 result[80];

    uint64_t rng_state[4];
    uint64_t rng_state2[4];
} ddrvsg2stg_workspace_t;

static ddrvsg2stg_workspace_t* g_ws = NULL;

/*
 * ka9/kb9 cycling state for banded types (16-21).
 * Reset per size, advanced per jtype==9 (KTYPE==9).
 */
static INT g_ka9 = 0;
static INT g_kb9 = 0;
static INT g_last_n = -1;

static const INT KTYPE[MAXTYP] = {1, 2, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 8, 8, 8, 9, 9, 9, 9, 9, 9};
static const INT KMAGN[MAXTYP] = {1, 1, 1, 1, 1, 2, 3, 1, 1, 1, 2, 3, 1, 2, 3, 1, 1, 1, 1, 1, 1};
static const INT KMODE[MAXTYP] = {0, 0, 4, 3, 1, 4, 4, 4, 3, 1, 4, 4, 0, 0, 0, 4, 4, 4, 4, 4, 4};

static int group_setup(void** state)
{
    (void)state;

    g_ws = malloc(sizeof(ddrvsg2stg_workspace_t));
    if (!g_ws) return -1;

    g_ws->nmax = 0;
    for (size_t i = 0; i < NNVAL; i++) {
        if (NVAL[i] > g_ws->nmax) g_ws->nmax = NVAL[i];
    }
    if (g_ws->nmax < 1) g_ws->nmax = 1;

    INT nmax = g_ws->nmax;
    INT n2 = nmax * nmax;

    g_ws->nwork = CHKEE_NMAX * (5 * CHKEE_NMAX + 5) + 1;
    g_ws->liwork = CHKEE_NMAX * (5 * CHKEE_NMAX + 20);

    g_ws->A  = malloc(n2 * sizeof(f32));
    g_ws->B  = malloc(n2 * sizeof(f32));
    g_ws->Z  = malloc(n2 * sizeof(f32));
    g_ws->AB = malloc(n2 * sizeof(f32));
    g_ws->BB = malloc(n2 * sizeof(f32));
    /* AP/BP need n^2: AP for packed storage, BP doubles as Q workspace for SSBGVX */
    g_ws->AP = malloc(n2 * sizeof(f32));
    g_ws->BP = malloc(n2 * sizeof(f32));
    g_ws->D  = malloc(nmax * sizeof(f32));
    g_ws->D2 = malloc(nmax * sizeof(f32));

    g_ws->work  = malloc(g_ws->nwork * sizeof(f32));
    g_ws->iwork = malloc(g_ws->liwork * sizeof(INT));

    if (!g_ws->A || !g_ws->B || !g_ws->Z || !g_ws->AB || !g_ws->BB ||
        !g_ws->AP || !g_ws->BP || !g_ws->D || !g_ws->D2 ||
        !g_ws->work || !g_ws->iwork) {
        return -1;
    }

    rng_seed(g_ws->rng_state, 0xB47C2D935F81A06EULL);
    rng_seed(g_ws->rng_state2, 0xB47C2D935F81A06EULL);

    g_ka9 = 0;
    g_kb9 = 0;
    g_last_n = -1;

    return 0;
}

static int group_teardown(void** state)
{
    (void)state;

    if (g_ws) {
        free(g_ws->A);
        free(g_ws->B);
        free(g_ws->Z);
        free(g_ws->AB);
        free(g_ws->BB);
        free(g_ws->AP);
        free(g_ws->BP);
        free(g_ws->D);
        free(g_ws->D2);
        free(g_ws->work);
        free(g_ws->iwork);
        free(g_ws);
        g_ws = NULL;
    }
    return 0;
}

/*
 * Pack upper or lower triangle of dense A into packed storage AP.
 */
static void pack_symmetric(INT n, const char* uplo, const f32* A, INT lda,
                           f32* AP)
{
    INT ij = 0;
    if (uplo[0] == 'U' || uplo[0] == 'u') {
        for (INT j = 0; j < n; j++) {
            for (INT i = 0; i <= j; i++) {
                AP[ij] = A[i + j * lda];
                ij++;
            }
        }
    } else {
        for (INT j = 0; j < n; j++) {
            for (INT i = j; i < n; i++) {
                AP[ij] = A[i + j * lda];
                ij++;
            }
        }
    }
}

/*
 * Convert dense matrix to LAPACK band storage.
 */
static void dense_to_band(INT n, INT kd, const char* uplo, const f32* A,
                          INT lda, f32* AB, INT ldab)
{
    if (uplo[0] == 'U' || uplo[0] == 'u') {
        for (INT j = 0; j < n; j++) {
            INT imin = (j - kd > 0) ? j - kd : 0;
            for (INT i = imin; i <= j; i++) {
                AB[(kd + i - j) + j * ldab] = A[i + j * lda];
            }
        }
    } else {
        for (INT j = 0; j < n; j++) {
            INT imax = (j + kd < n - 1) ? j + kd : n - 1;
            for (INT i = j; i <= imax; i++) {
                AB[(i - j) + j * ldab] = A[i + j * lda];
            }
        }
    }
}

/*
 * Generate matrix A for the given jtype.
 * Port of ddrvsg2stg.f lines 544-632.
 * Returns 0 on success, nonzero on failure.
 * Sets *ka_out and *kb_out to the half-bandwidths of A and B.
 */
static INT generate_A(INT n, INT jtype,
                      f32* A, INT lda,
                      f32* work, INT* iwork,
                      uint64_t rng[static 4],
                      INT* ka_out, INT* kb_out)
{
    INT itype = KTYPE[jtype - 1];
    INT imode = KMODE[jtype - 1];
    INT iinfo = 0;

    f32 ulp = slamch("P");
    f32 unfl = slamch("S");
    f32 ovfl = 1.0f / unfl;
    f32 ulpinv = 1.0f / ulp;
    f32 rtunfl = sqrtf(unfl);
    f32 rtovfl = sqrtf(ovfl);
    f32 aninv = 1.0f / (f32)(n > 1 ? n : 1);

    f32 anorm;
    switch (KMAGN[jtype - 1]) {
        case 1: anorm = 1.0f; break;
        case 2: anorm = (rtovfl * ulp) * aninv; break;
        case 3: anorm = rtunfl * n * ulpinv; break;
        default: anorm = 1.0f;
    }

    f32 cond = ulpinv;
    INT ka, kb;

    slaset("F", lda, n, 0.0f, 0.0f, A, lda);

    if (itype == 1) {
        ka = 0;
        kb = 0;

    } else if (itype == 2) {
        ka = 0;
        kb = 0;
        for (INT jcol = 0; jcol < n; jcol++) {
            A[jcol + jcol * lda] = anorm;
        }

    } else if (itype == 4) {
        ka = 0;
        kb = 0;
        slatms(n, n, "S", "S", work, imode, cond, anorm,
               0, 0, "N", A, lda, work + n, &iinfo, rng);

    } else if (itype == 5) {
        ka = (n - 1 > 0) ? n - 1 : 0;
        kb = ka;
        slatms(n, n, "S", "S", work, imode, cond, anorm,
               n, n, "N", A, lda, work + n, &iinfo, rng);

    } else if (itype == 7) {
        ka = 0;
        kb = 0;
        INT idumma[1] = {1};
        slatmr(n, n, "S", "S", work, 6, 1.0f, 1.0f, "T", "N",
               work + n, 1, 1.0f, work + 2 * n, 1, 1.0f,
               "N", idumma, 0, 0, 0.0f, anorm, "NO",
               A, lda, iwork, &iinfo, rng);

    } else if (itype == 8) {
        ka = (n - 1 > 0) ? n - 1 : 0;
        kb = ka;
        INT idumma[1] = {1};
        slatmr(n, n, "S", "H", work, 6, 1.0f, 1.0f, "T", "N",
               work + n, 1, 1.0f, work + 2 * n, 1, 1.0f,
               "N", idumma, n, n, 0.0f, anorm, "NO",
               A, lda, iwork, &iinfo, rng);

    } else if (itype == 9) {
        g_kb9 = g_kb9 + 1;
        if (g_kb9 > g_ka9) {
            g_ka9 = g_ka9 + 1;
            g_kb9 = 1;
        }
        ka = (n - 1 > 0) ? ((g_ka9 < n - 1) ? g_ka9 : n - 1) : 0;
        kb = (n - 1 > 0) ? ((g_kb9 < n - 1) ? g_kb9 : n - 1) : 0;
        slatms(n, n, "S", "S", work, imode, cond, anorm,
               ka, ka, "N", A, lda, work + n, &iinfo, rng);

    } else {
        iinfo = 1;
        ka = 0;
        kb = 0;
    }

    *ka_out = ka;
    *kb_out = kb;
    return iinfo;
}

/*
 * Run all tests for a single (n, jtype) combination.
 * Port of ddrvsg2stg.f lines 478-1295.
 */
static void run_ddrvsg2stg_single(ddrvsg2stg_params_t* params)
{
    INT n = params->n;
    INT jtype = params->jtype;
    xlaenv(1, NBVAL[params->iparm]);
    xlaenv(2, NBMIN[params->iparm]);
    xlaenv(3, NXVAL[params->iparm]);

    ddrvsg2stg_workspace_t* ws = g_ws;
    INT nmax = ws->nmax;
    INT lda = (nmax > 1) ? nmax : 1;

    f32* A    = ws->A;
    f32* B    = ws->B;
    f32* Z    = ws->Z;
    f32* AB   = ws->AB;
    f32* BB   = ws->BB;
    f32* AP   = ws->AP;
    f32* BP   = ws->BP;
    f32* D    = ws->D;
    f32* D2   = ws->D2;
    f32* work = ws->work;
    INT* iwork = ws->iwork;
    INT nwork = ws->nwork;
    INT liwork = ws->liwork;

    const f32 GUARD = -1.0e+37f;
    f32 ulp = slamch("P");
    f32 unfl = slamch("S");
    f32 ovfl = 1.0f / unfl;
    f32 ulpinv = 1.0f / ulp;
    f32 rtunfl = sqrtf(unfl);
    f32 rtovfl = sqrtf(ovfl);
    (void)rtunfl; (void)rtovfl; (void)ovfl;

    INT ntest = 0;
    INT iinfo;
    INT m;
    f32 vl = 0.0f, vu = 0.0f;
    f32 anorm;

    /* Reset ka9/kb9 cycling per size */
    if (n != g_last_n) {
        g_ka9 = 0;
        g_kb9 = 0;
        g_last_n = n;
    }

    if (n == 0) {
        return;
    }

    /* Compute anorm for VL/VU bounds in RANGE='V' tests */
    {
        f32 aninv = 1.0f / (f32)(n > 1 ? n : 1);
        switch (KMAGN[jtype - 1]) {
            case 1: anorm = 1.0f; break;
            case 2: anorm = (rtovfl * ulp) * aninv; break;
            case 3: anorm = rtunfl * n * ulpinv; break;
            default: anorm = 1.0f;
        }
    }

    /* Generate A */
    INT ka, kb;
    iinfo = generate_A(n, jtype, A, lda, work, iwork, ws->rng_state,
                       &ka, &kb);
    if (iinfo != 0) {
        fprintf(stderr, "  Generator returned info=%d for n=%d jtype=%d\n",
                      iinfo, n, jtype);
        fail_msg("Matrix generator failed");
        return;
    }

    /* Compute IL, IU (0-based) */
    f32 abstol = unfl + unfl;
    INT il, iu;
    if (n <= 1) {
        il = 0;
        iu = n - 1;
    } else {
        il = (INT)(n * rng_uniform_f32(ws->rng_state2));
        iu = (INT)(n * rng_uniform_f32(ws->rng_state2));
        if (il > iu) {
            INT itemp = il;
            il = iu;
            iu = itemp;
        }
    }

    memset(ws->result, 0, sizeof(ws->result));

    for (INT ibtype = 1; ibtype <= 3; ibtype++) {
        for (INT ibuplo = 0; ibuplo < 2; ibuplo++) {
            const char* uplo = (ibuplo == 0) ? "U" : "L";

            /* Generate B: well-conditioned positive definite */
            iinfo = 0;
            slatms(n, n, "U", "P", work, 5, 10.0f, 1.0f,
                   kb, kb, uplo, B, lda, work + n, &iinfo, ws->rng_state);
            if (iinfo != 0) {
                fprintf(stderr, "  B generator returned info=%d\n", iinfo);
                fail_msg("B matrix generator failed");
                return;
            }

            /* ============ Test SSYGV ============ */
            ntest++;

            slacpy(" ", n, n, A, lda, Z, lda);
            slacpy(uplo, n, n, B, lda, BB, lda);

            ssygv(ibtype, "V", uplo, n, Z, lda, BB, lda, D,
                  work, nwork, &iinfo);
            if (iinfo != 0) {
                fprintf(stderr, "  SSYGV(V,%s) info=%d n=%d jtype=%d ibtype=%d\n",
                              uplo, iinfo, n, jtype, ibtype);
                if (iinfo < 0) {
                    fail_msg("SSYGV returned negative info");
                    return;
                }
                ws->result[ntest - 1] = ulpinv;
                goto L100;
            }

            ssgt01(ibtype, uplo, n, n, A, lda, B, lda, Z, lda,
                   D, work, &ws->result[ntest - 1]);

            /* ============ Test SSYGV_2STAGE ============ */
            ntest++;

            slacpy(" ", n, n, A, lda, Z, lda);
            slacpy(uplo, n, n, B, lda, BB, lda);

            ssygv_2stage(ibtype, "N", uplo, n, Z, lda, BB, lda, D2,
                         work, nwork, &iinfo);
            if (iinfo != 0) {
                fprintf(stderr, "  SSYGV_2STAGE(N,%s) info=%d n=%d jtype=%d ibtype=%d\n",
                              uplo, iinfo, n, jtype, ibtype);
                if (iinfo < 0) {
                    fail_msg("SSYGV_2STAGE returned negative info");
                    return;
                }
                ws->result[ntest - 1] = ulpinv;
                goto L100;
            }

            /* | D1 - D2 | / ( |D1| ulp )
             * D1 computed using the standard 1-stage reduction as reference
             * D2 computed using the 2-stage reduction */
            {
                f32 temp1 = 0.0f, temp2 = 0.0f;
                for (INT j = 0; j < n; j++) {
                    temp1 = (temp1 > fabsf(D[j])) ? temp1 : fabsf(D[j]);
                    temp1 = (temp1 > fabsf(D2[j])) ? temp1 : fabsf(D2[j]);
                    temp2 = (temp2 > fabsf(D[j] - D2[j])) ? temp2 : fabsf(D[j] - D2[j]);
                }
                ws->result[ntest - 1] = temp2 / ((unfl > ulp * ((temp1 > temp2) ? temp1 : temp2))
                                                 ? unfl : ulp * ((temp1 > temp2) ? temp1 : temp2));
            }

            /* ============ Test SSYGVD ============ */
            ntest++;

            slacpy(" ", n, n, A, lda, Z, lda);
            slacpy(uplo, n, n, B, lda, BB, lda);

            ssygvd(ibtype, "V", uplo, n, Z, lda, BB, lda, D,
                   work, nwork, iwork, liwork, &iinfo);
            if (iinfo != 0) {
                fprintf(stderr, "  SSYGVD(V,%s) info=%d n=%d jtype=%d ibtype=%d\n",
                              uplo, iinfo, n, jtype, ibtype);
                if (iinfo < 0) {
                    fail_msg("SSYGVD returned negative info");
                    return;
                }
                ws->result[ntest - 1] = ulpinv;
                goto L100;
            }

            ssgt01(ibtype, uplo, n, n, A, lda, B, lda, Z, lda,
                   D, work, &ws->result[ntest - 1]);

            /* ============ Test SSYGVX (RANGE='A') ============ */
            ntest++;

            slacpy(" ", n, n, A, lda, AB, lda);
            slacpy(uplo, n, n, B, lda, BB, lda);

            ssygvx(ibtype, "V", "A", uplo, n, AB, lda, BB, lda,
                   vl, vu, il, iu, abstol, &m, D, Z, lda,
                   work, nwork, iwork + n, iwork, &iinfo);
            if (iinfo != 0) {
                fprintf(stderr, "  SSYGVX(V,A,%s) info=%d n=%d jtype=%d ibtype=%d\n",
                              uplo, iinfo, n, jtype, ibtype);
                if (iinfo < 0) {
                    fail_msg("SSYGVX returned negative info");
                    return;
                }
                ws->result[ntest - 1] = ulpinv;
                goto L100;
            }

            ssgt01(ibtype, uplo, n, n, A, lda, B, lda, Z, lda,
                   D, work, &ws->result[ntest - 1]);

            /* ============ Test SSYGVX (RANGE='V') ============ */
            ntest++;

            slacpy(" ", n, n, A, lda, AB, lda);
            slacpy(uplo, n, n, B, lda, BB, lda);

            vl = 0.0f;
            vu = anorm;
            ssygvx(ibtype, "V", "V", uplo, n, AB, lda, BB, lda,
                   vl, vu, il, iu, abstol, &m, D, Z, lda,
                   work, nwork, iwork + n, iwork, &iinfo);
            if (iinfo != 0) {
                fprintf(stderr, "  SSYGVX(V,V,%s) info=%d n=%d jtype=%d ibtype=%d\n",
                              uplo, iinfo, n, jtype, ibtype);
                if (iinfo < 0) {
                    fail_msg("SSYGVX returned negative info");
                    return;
                }
                ws->result[ntest - 1] = ulpinv;
                goto L100;
            }

            ssgt01(ibtype, uplo, n, m, A, lda, B, lda, Z, lda,
                   D, work, &ws->result[ntest - 1]);

            /* ============ Test SSYGVX (RANGE='I') ============ */
            ntest++;

            slacpy(" ", n, n, A, lda, AB, lda);
            slacpy(uplo, n, n, B, lda, BB, lda);

            ssygvx(ibtype, "V", "I", uplo, n, AB, lda, BB, lda,
                   vl, vu, il, iu, abstol, &m, D, Z, lda,
                   work, nwork, iwork + n, iwork, &iinfo);
            if (iinfo != 0) {
                fprintf(stderr, "  SSYGVX(V,I,%s) info=%d n=%d jtype=%d ibtype=%d\n",
                              uplo, iinfo, n, jtype, ibtype);
                if (iinfo < 0) {
                    fail_msg("SSYGVX returned negative info");
                    return;
                }
                ws->result[ntest - 1] = ulpinv;
                goto L100;
            }

            ssgt01(ibtype, uplo, n, m, A, lda, B, lda, Z, lda,
                   D, work, &ws->result[ntest - 1]);

L100:
            /* ============ Test SSPGV ============ */
            ntest++;

            pack_symmetric(n, uplo, A, lda, AP);
            pack_symmetric(n, uplo, B, lda, BP);

            sspgv(ibtype, "V", uplo, n, AP, BP, D, Z, lda,
                  work, &iinfo);
            if (iinfo != 0) {
                fprintf(stderr, "  SSPGV(V,%s) info=%d n=%d jtype=%d ibtype=%d\n",
                              uplo, iinfo, n, jtype, ibtype);
                if (iinfo < 0) {
                    fail_msg("SSPGV returned negative info");
                    return;
                }
                ws->result[ntest - 1] = ulpinv;
                goto L310;
            }

            ssgt01(ibtype, uplo, n, n, A, lda, B, lda, Z, lda,
                   D, work, &ws->result[ntest - 1]);

            /* ============ Test SSPGVD ============ */
            ntest++;

            pack_symmetric(n, uplo, A, lda, AP);
            pack_symmetric(n, uplo, B, lda, BP);

            sspgvd(ibtype, "V", uplo, n, AP, BP, D, Z, lda,
                   work, nwork, iwork, liwork, &iinfo);
            if (iinfo != 0) {
                fprintf(stderr, "  SSPGVD(V,%s) info=%d n=%d jtype=%d ibtype=%d\n",
                              uplo, iinfo, n, jtype, ibtype);
                if (iinfo < 0) {
                    fail_msg("SSPGVD returned negative info");
                    return;
                }
                ws->result[ntest - 1] = ulpinv;
                goto L310;
            }

            ssgt01(ibtype, uplo, n, n, A, lda, B, lda, Z, lda,
                   D, work, &ws->result[ntest - 1]);

            /* ============ Test SSPGVX (RANGE='A') ============ */
            ntest++;

            pack_symmetric(n, uplo, A, lda, AP);
            pack_symmetric(n, uplo, B, lda, BP);

            sspgvx(ibtype, "V", "A", uplo, n, AP, BP,
                   vl, vu, il, iu, abstol, &m, D, Z, lda,
                   work, iwork + n, iwork, &iinfo);
            if (iinfo != 0) {
                fprintf(stderr, "  SSPGVX(V,A,%s) info=%d n=%d jtype=%d ibtype=%d\n",
                              uplo, iinfo, n, jtype, ibtype);
                if (iinfo < 0) {
                    fail_msg("SSPGVX returned negative info");
                    return;
                }
                ws->result[ntest - 1] = ulpinv;
                goto L310;
            }

            ssgt01(ibtype, uplo, n, m, A, lda, B, lda, Z, lda,
                   D, work, &ws->result[ntest - 1]);

            /* ============ Test SSPGVX (RANGE='V') ============ */
            ntest++;

            pack_symmetric(n, uplo, A, lda, AP);
            pack_symmetric(n, uplo, B, lda, BP);

            vl = 0.0f;
            vu = anorm;
            sspgvx(ibtype, "V", "V", uplo, n, AP, BP,
                   vl, vu, il, iu, abstol, &m, D, Z, lda,
                   work, iwork + n, iwork, &iinfo);
            if (iinfo != 0) {
                fprintf(stderr, "  SSPGVX(V,V,%s) info=%d n=%d jtype=%d ibtype=%d\n",
                              uplo, iinfo, n, jtype, ibtype);
                if (iinfo < 0) {
                    fail_msg("SSPGVX returned negative info");
                    return;
                }
                ws->result[ntest - 1] = ulpinv;
                goto L310;
            }

            ssgt01(ibtype, uplo, n, m, A, lda, B, lda, Z, lda,
                   D, work, &ws->result[ntest - 1]);

            /* ============ Test SSPGVX (RANGE='I') ============ */
            ntest++;

            pack_symmetric(n, uplo, A, lda, AP);
            pack_symmetric(n, uplo, B, lda, BP);

            sspgvx(ibtype, "V", "I", uplo, n, AP, BP,
                   vl, vu, il, iu, abstol, &m, D, Z, lda,
                   work, iwork + n, iwork, &iinfo);
            if (iinfo != 0) {
                fprintf(stderr, "  SSPGVX(V,I,%s) info=%d n=%d jtype=%d ibtype=%d\n",
                              uplo, iinfo, n, jtype, ibtype);
                if (iinfo < 0) {
                    fail_msg("SSPGVX returned negative info");
                    return;
                }
                ws->result[ntest - 1] = ulpinv;
                goto L310;
            }

            ssgt01(ibtype, uplo, n, m, A, lda, B, lda, Z, lda,
                   D, work, &ws->result[ntest - 1]);

L310:
            /* ============ Banded tests (IBTYPE=1 only) ============ */

            if (ibtype == 1) {

                /* ============ Test SSBGV ============ */
                ntest++;

                /* Fortran uses LDA as band leading dimension */
                slaset("F", lda, n, 0.0f, 0.0f, AB, lda);
                slaset("F", lda, n, 0.0f, 0.0f, BB, lda);
                dense_to_band(n, ka, uplo, A, lda, AB, lda);
                dense_to_band(n, kb, uplo, B, lda, BB, lda);

                ssbgv("V", uplo, n, ka, kb, AB, lda, BB, lda,
                      D, Z, lda, work, &iinfo);
                if (iinfo != 0) {
                    fprintf(stderr, "  SSBGV(V,%s) info=%d n=%d jtype=%d\n",
                                  uplo, iinfo, n, jtype);
                    if (iinfo < 0) {
                        fail_msg("SSBGV returned negative info");
                        return;
                    }
                    ws->result[ntest - 1] = ulpinv;
                    goto L620;
                }

                ssgt01(ibtype, uplo, n, n, A, lda, B, lda, Z, lda,
                       D, work, &ws->result[ntest - 1]);

                /* ============ Test SSBGVD ============ */
                ntest++;

                slaset("F", lda, n, 0.0f, 0.0f, AB, lda);
                slaset("F", lda, n, 0.0f, 0.0f, BB, lda);
                dense_to_band(n, ka, uplo, A, lda, AB, lda);
                dense_to_band(n, kb, uplo, B, lda, BB, lda);

                /* Give SSBGVD exactly the workspace that its
                 * workspace query asks for, followed by a guard
                 * that the call must leave unchanged. */
                ssbgvd("V", uplo, n, ka, kb, AB, lda, BB, lda,
                       D, Z, lda, work, -1, iwork, liwork, &iinfo);
                INT lwq = (INT)work[0];
                INT nguard = (4 * n + 4 < nwork - lwq) ? 4 * n + 4 : nwork - lwq;
                for (INT j = lwq; j < lwq + nguard; j++) {
                    work[j] = GUARD;
                }
                ssbgvd("V", uplo, n, ka, kb, AB, lda, BB, lda,
                       D, Z, lda, work, lwq, iwork, liwork, &iinfo);
                if (iinfo != 0) {
                    fprintf(stderr, "  SSBGVD(V,%s) info=%d n=%d jtype=%d\n",
                                  uplo, iinfo, n, jtype);
                    if (iinfo < 0) {
                        fail_msg("SSBGVD returned negative info");
                        return;
                    }
                    ws->result[ntest - 1] = ulpinv;
                    goto L620;
                }
                for (INT j = lwq; j < lwq + nguard; j++) {
                    if (work[j] != GUARD) {
                        fprintf(stderr, "  SSBGVD(V,%s) wrote past the workspace size that"
                                        " its workspace query returned. n=%d jtype=%d\n",
                                      uplo, n, jtype);
                        ws->result[ntest - 1] = ulpinv;
                        goto L620;
                    }
                }

                ssgt01(ibtype, uplo, n, n, A, lda, B, lda, Z, lda,
                       D, work, &ws->result[ntest - 1]);

                /* ============ Test SSBGVX (RANGE='A') ============ */
                ntest++;

                slaset("F", lda, n, 0.0f, 0.0f, AB, lda);
                slaset("F", lda, n, 0.0f, 0.0f, BB, lda);
                dense_to_band(n, ka, uplo, A, lda, AB, lda);
                dense_to_band(n, kb, uplo, B, lda, BB, lda);

                INT ldq = (n > 1) ? n : 1;
                ssbgvx("V", "A", uplo, n, ka, kb, AB, lda, BB, lda,
                       BP, ldq, vl, vu, il, iu, abstol, &m, D, Z, lda,
                       work, iwork + n, iwork, &iinfo);
                if (iinfo != 0) {
                    fprintf(stderr, "  SSBGVX(V,A,%s) info=%d n=%d jtype=%d\n",
                                  uplo, iinfo, n, jtype);
                    if (iinfo < 0) {
                        fail_msg("SSBGVX returned negative info");
                        return;
                    }
                    ws->result[ntest - 1] = ulpinv;
                    goto L620;
                }

                ssgt01(ibtype, uplo, n, m, A, lda, B, lda, Z, lda,
                       D, work, &ws->result[ntest - 1]);

                /* ============ Test SSBGVX (RANGE='V') ============ */
                ntest++;

                slaset("F", lda, n, 0.0f, 0.0f, AB, lda);
                slaset("F", lda, n, 0.0f, 0.0f, BB, lda);
                dense_to_band(n, ka, uplo, A, lda, AB, lda);
                dense_to_band(n, kb, uplo, B, lda, BB, lda);

                vl = 0.0f;
                vu = anorm;
                ssbgvx("V", "V", uplo, n, ka, kb, AB, lda, BB, lda,
                       BP, ldq, vl, vu, il, iu, abstol, &m, D, Z, lda,
                       work, iwork + n, iwork, &iinfo);
                if (iinfo != 0) {
                    fprintf(stderr, "  SSBGVX(V,V,%s) info=%d n=%d jtype=%d\n",
                                  uplo, iinfo, n, jtype);
                    if (iinfo < 0) {
                        fail_msg("SSBGVX returned negative info");
                        return;
                    }
                    ws->result[ntest - 1] = ulpinv;
                    goto L620;
                }

                ssgt01(ibtype, uplo, n, m, A, lda, B, lda, Z, lda,
                       D, work, &ws->result[ntest - 1]);

                /* ============ Test SSBGVX (RANGE='I') ============ */
                ntest++;

                slaset("F", lda, n, 0.0f, 0.0f, AB, lda);
                slaset("F", lda, n, 0.0f, 0.0f, BB, lda);
                dense_to_band(n, ka, uplo, A, lda, AB, lda);
                dense_to_band(n, kb, uplo, B, lda, BB, lda);

                ssbgvx("V", "I", uplo, n, ka, kb, AB, lda, BB, lda,
                       BP, ldq, vl, vu, il, iu, abstol, &m, D, Z, lda,
                       work, iwork + n, iwork, &iinfo);
                if (iinfo != 0) {
                    fprintf(stderr, "  SSBGVX(V,I,%s) info=%d n=%d jtype=%d\n",
                                  uplo, iinfo, n, jtype);
                    if (iinfo < 0) {
                        fail_msg("SSBGVX returned negative info");
                        return;
                    }
                    ws->result[ntest - 1] = ulpinv;
                    goto L620;
                }

                ssgt01(ibtype, uplo, n, m, A, lda, B, lda, Z, lda,
                       D, work, &ws->result[ntest - 1]);

            } /* end if ibtype == 1 */

L620:
            ; /* continue to next ibuplo */
        } /* end ibuplo loop */
    } /* end ibtype loop */

    /* Check results against threshold */
    for (INT j = 0; j < ntest; j++) {
        if (ws->result[j] >= THRESH) {
            fprintf(stderr, "  Test %d: ratio = %.6e (THRESH=%.1f) n=%d jtype=%d ka=%d kb=%d\n",
                          j + 1, (double)ws->result[j], (double)THRESH, n, jtype, ka, kb);
        }
        assert_residual_below(ws->result[j], THRESH);
    }
}

static void test_ddrvsg2stg_case(void** state)
{
    ddrvsg2stg_params_t* params = *state;
    run_ddrvsg2stg_single(params);
}

#define MAX_TESTS (NPARMS * NNVAL * MAXTYP)

static ddrvsg2stg_params_t g_params[MAX_TESTS];
static struct CMUnitTest g_tests[MAX_TESTS];
static INT g_num_tests = 0;

static void build_test_array(void)
{
    g_num_tests = 0;

    for (size_t ip = 0; ip < NPARMS; ip++) {
        for (size_t in = 0; in < NNVAL; in++) {
            INT n = NVAL[in];

            for (INT jtype = 1; jtype <= MAXTYP; jtype++) {
                ddrvsg2stg_params_t* p = &g_params[g_num_tests];
                p->n = n;
                p->jtype = jtype;
                p->iparm = (INT)ip;
                snprintf(p->name, sizeof(p->name),
                         "sdrvsg2stg_p%d_n%d_type%d", (int)ip, n, jtype);

                g_tests[g_num_tests].name = p->name;
                g_tests[g_num_tests].test_func = test_ddrvsg2stg_case;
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

    (void)_cmocka_run_group_tests("sdrvsg2stg", g_tests, g_num_tests,
                                   group_setup, group_teardown);
    return 0;
}
