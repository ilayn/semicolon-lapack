/**
 * @file test_cstemr_range.c
 * @brief CSTEMR and CSTEGR with RANGE = 'I' and 'V' (SLARRD) and on
 *        matrices with eigenvalue clusters (SLARRF through CLARRV), and
 *        CHEEVR on a clustered spectrum.
 *
 * ZCHKST has the CSTEMR tests for RANGE = 'I' and 'V' (tests 29-34) behind
 * CRANGE = .FALSE., and CHEEVR calls CSTEMR only for the whole spectrum, so
 * SLARRE never calls SLARRD in the LAPACK test drivers. CLARRV calls SLARRF
 * only for a cluster of eigenvalues.
 *
 * - The CSTEMR tests 29-37 (RANGE = 'I', 'V' and 'A', checked with CSTT22
 *   and by comparing JOBZ = 'N' with JOBZ = 'V') on the ZCHKST matrix types
 *   of sep.in at N = 30, 45 and 60, IL and IU drawn as in ZCHKST. VL and VU
 *   come from all N eigenvalues (SSTERF), see test_dstemr_range.c. The same
 *   'I' and 'V' calls are repeated with CSTEGR. For 'I' and 'V', tests 31
 *   and 34 compare eigenvalues relative to the largest eigenvalue magnitude
 *   of T, and the CSTT22 results for a range of M eigenvectors are
 *   multiplied by M/N; test_dstemr_range.c gives the reasons.
 * - The same tests on k = 2, 3 copies of the Wilkinson matrix W21+
 *   (diagonal |10 - i|, i = 0, ..., 20, off-diagonals 1) glued by
 *   off-diagonals 0.1*sqrt(ULP) (the off-diagonal ratio of ZCHKST type
 *   22), for the whole spectrum and its top 4k eigenvalues. A single W21+
 *   (k = 1) is not tested, see test_dstemr_range.c.
 * - CHEEVR with RANGE = 'A' and with RANGE = 'I', IL = 0, IU = N-1 (both
 *   use CSTEMR), UPLO = 'U' and 'L', checked with CHET21 as in ZDRVST, on
 *   P*T*P**H for the glued matrix T with k = 2 and a diagonal P of random
 *   entries of modulus one, and on a matrix with the same eigenvalues built
 *   by CLAGHE.
 */

#include "test_harness.h"
#include "verify.h"
#include "test_rng.h"

/* Threshold value from sep.in */
#define THRESH 60.0f
#define MAXTYP 22

static const INT NVAL[] = {30, 45, 60};
#define NNVAL (INT)(sizeof(NVAL) / sizeof(NVAL[0]))

/* Matrix type parameters (from zchkst.f DATA statements) */
static const INT KTYPE[MAXTYP] = {1,2,4,4,4,4,4,5,5,5,5,5,8,8,8,9,9,9,9,9,10,11};
static const INT KMAGN[MAXTYP] = {1,1,1,1,1,2,3,1,1,1,2,3,1,2,3,1,1,1,2,3, 1, 4};
static const INT KMODE[MAXTYP] = {0,0,4,3,1,4,4,4,3,1,4,4,0,0,0,4,3,1,4,4, 3, 0};

/* Order of the Wilkinson matrix W21+ */
#define NWILK 21

#define NRES 13
static const char* const RNAME[NRES] = {
    "CSTEMR(V,I) | S - Z D Z' |", "CSTEMR(V,I) | I - Z Z' |",
    "CSTEMR(N,I) vs CSTEMR(V,I)",
    "CSTEMR(V,V) | S - Z D Z' |", "CSTEMR(V,V) | I - Z Z' |",
    "CSTEMR(N,V) vs CSTEMR(V,V)",
    "CSTEMR(V,A) | S - Z D Z' |", "CSTEMR(V,A) | I - Z Z' |",
    "CSTEMR(N,A) vs CSTEMR(V,A)",
    "CSTEGR(V,I) | S - Z D Z' |", "CSTEGR(V,I) | I - Z Z' |",
    "CSTEGR(V,V) | S - Z D Z' |", "CSTEGR(V,V) | I - Z Z' |",
};

#define NRES_EVR 6
static const char* const RNAME_EVR[NRES_EVR] = {
    "CHEEVR(V,A) | A - Z D Z' |", "CHEEVR(V,A) | I - Z Z' |",
    "CHEEVR(N,A) vs CHEEVR(V,A)",
    "CHEEVR(V,I) | A - Z D Z' |", "CHEEVR(V,I) | I - Z Z' |",
    "CHEEVR(N,I) vs CHEEVR(V,I)",
};

typedef struct {
    INT n;
    INT jtype;
} range_params_t;

static f32 max2(const f32 a, const f32 b)
{
    return (a > b) ? a : b;
}

/**
 * Generate the ZCHKST test matrix of type jtype (zchkst.f, "Compute A").
 */
static INT generate_matrix(const INT n, const INT jtype, c64* A, const INT lda,
                           c64* work, f32* rwork, INT* iwork, f32* anorm,
                           uint64_t state[static 4])
{
    const INT itype = KTYPE[jtype - 1];
    const INT imode = KMODE[jtype - 1];
    const f32 ulp = slamch("P");
    const f32 unfl = slamch("S");
    const f32 ovfl = 1.0f / unfl;
    const f32 ulpinv = 1.0f / ulp;
    const f32 rtunfl = sqrtf(unfl);
    const f32 rtovfl = sqrtf(ovfl);
    const f32 aninv = 1.0f / (f32)(n > 1 ? n : 1);
    f32 cond;
    INT iinfo = 0;
    INT idumma[1] = {1};

    switch (KMAGN[jtype - 1]) {
        case 1: *anorm = 1.0f; break;
        case 2: *anorm = (rtovfl * ulp) * aninv; break;
        case 3: *anorm = rtunfl * n * ulpinv; break;
        default: *anorm = rtunfl / sqrtf(ulp); break;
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
            A[jc + jc * lda] = *anorm;
        }
    } else if (itype == 4) {
        clatms(n, n, "S", "H", rwork, imode, cond, *anorm, 0, 0, "N", A, lda,
               work, &iinfo, state);
    } else if (itype == 5) {
        clatms(n, n, "S", "H", rwork, imode, cond, *anorm, n, n, "N", A, lda,
               work, &iinfo, state);
    } else if (itype == 8) {
        clatmr(n, n, "S", "H", work, 6, 1.0f, CMPLXF(1.0f, 0.0f), "T", "N",
               work + n, 1, 1.0f, work + 2 * n, 1, 1.0f, "N", idumma, n, n,
               0.0f, *anorm, "NO", A, lda, iwork, &iinfo, state);
    } else if (itype == 9) {
        clatms(n, n, "S", "P", rwork, imode, cond, *anorm, n, n, "N", A, lda,
               work, &iinfo, state);
    } else if (itype == 10) {
        clatms(n, n, "S", "P", rwork, imode, cond, *anorm, 1, 1, "N", A, lda,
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
            A[jc + jc * lda] = *anorm;
        }
        for (INT jc = 0; jc < n - 1; jc++) {
            A[jc + (jc + 1) * lda] = *anorm * (0.1f * sqrtf(ulp));
            A[(jc + 1) + jc * lda] = A[jc + (jc + 1) * lda];
        }
    } else {
        iinfo = 1;
    }
    return iinfo;
}

/**
 * k copies of W21+ glued by off-diagonals 0.1*sqrt(ULP); n = 21*k.
 */
static void glued_wilkinson(const INT k, f32* SD, f32* SE)
{
    const INT n = NWILK * k;
    const f32 glue = 0.1f * sqrtf(slamch("P"));

    for (INT c = 0; c < k; c++) {
        for (INT i = 0; i < NWILK; i++) {
            SD[c * NWILK + i] = fabsf((f32)((NWILK - 1) / 2 - i));
        }
    }
    for (INT i = 0; i < n - 1; i++) {
        SE[i] = ((i + 1) % NWILK == 0) ? glue : 1.0f;
    }
    SE[n - 1] = 0.0f;
}

/**
 * max | D1 - D2 | / max( unfl, ulp * max( tnorm, |D1|, |D2| ) ), as ZCHKST
 * tests 31, 34 and 37 with tnorm = 0. For a range of eigenvalues, tnorm is
 * the largest eigenvalue magnitude of T.
 */
static f32 eig_compare(const INT n, const f32* D1, const f32* D2,
                       const f32 tnorm)
{
    const f32 ulp = slamch("P");
    const f32 unfl = slamch("S");
    f32 temp1 = tnorm, temp2 = 0.0f;

    for (INT j = 0; j < n; j++) {
        temp1 = max2(temp1, max2(fabsf(D1[j]), fabsf(D2[j])));
        temp2 = max2(temp2, fabsf(D1[j] - D2[j]));
    }
    return temp2 / max2(unfl, ulp * max2(temp1, temp2));
}

/**
 * ZCHKST tests 29-37 for the tridiagonal matrix (SD, SE) and the index
 * range il:iu, then CSTEGR with the same 'I' and 'V' ranges. Returns the
 * number of results at or above THRESH.
 */
static INT check_mrrr(const char* label, const INT n, const f32* SD,
                      const f32* SE, const INT il, const INT iu,
                      const f32 anorm)
{
    const f32 ulp = slamch("P");
    const f32 unfl = slamch("S");
    const f32 ulpinv = 1.0f / ulp;
    const f32 rtunfl = sqrtf(unfl);
    const f32 abstol = unfl + unfl;
    const INT lwork = 18 * n;
    const INT liwork = 10 * n;
    const INT ldu = n;
    f32 result[NRES];
    f32 dumma[1] = {0.0f};
    f32 vl = 0.0f, vu = 0.0f, tnorm = 0.0f;
    INT m, iinfo, tryrac, nfail = 0;

    for (INT j = 0; j < NRES; j++) {
        result[j] = 0.0f;
    }

    f32* D5 = malloc((size_t)n * sizeof(f32));
    f32* E5 = malloc((size_t)n * sizeof(f32));
    f32* D1 = malloc((size_t)n * sizeof(f32));
    f32* D2 = malloc((size_t)n * sizeof(f32));
    f32* WALL = malloc((size_t)n * sizeof(f32));
    c64* Z = malloc((size_t)ldu * n * sizeof(c64));
    c64* wchk = malloc((size_t)n * (n + 1) * sizeof(c64));
    f32* rwchk = malloc((size_t)n * sizeof(f32));
    f32* work = malloc((size_t)lwork * sizeof(f32));
    INT* isuppz = malloc((size_t)2 * n * sizeof(INT));
    INT* iwork = malloc((size_t)liwork * sizeof(INT));
    assert_non_null(D5); assert_non_null(E5); assert_non_null(D1);
    assert_non_null(D2); assert_non_null(WALL); assert_non_null(Z);
    assert_non_null(wchk); assert_non_null(rwchk); assert_non_null(work);
    assert_non_null(isuppz); assert_non_null(iwork);

    /* All eigenvalues, for the scale of T and for VL and VU */
    memcpy(WALL, SD, (size_t)n * sizeof(f32));
    memcpy(E5, SE, (size_t)n * sizeof(f32));
    ssterf(n, WALL, E5, &iinfo);
    if (iinfo != 0) {
        print_message("%s: SSTERF INFO = %d\n", label, (int)iinfo);
        result[0] = ulpinv;
        goto done;
    }
    tnorm = max2(fabsf(WALL[0]), fabsf(WALL[n - 1]));

    /* CSTEMR(V,I): tests 29 and 30 */
    memcpy(D5, SD, (size_t)n * sizeof(f32));
    memcpy(E5, SE, (size_t)n * sizeof(f32));
    claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);
    tryrac = 1;
    cstemr("V", "I", n, D5, E5, vl, vu, il, iu, &m, D1, Z, ldu, n, isuppz,
           &tryrac, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: CSTEMR(V,I) INFO = %d\n", label, (int)iinfo);
        result[0] = ulpinv;
        goto done;
    }
    cstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, wchk, (m > 1) ? m : 1,
           rwchk, &result[0]);
    result[0] *= (f32)m / (f32)n;
    result[1] *= (f32)m / (f32)n;

    /* CSTEMR(N,I): test 31 */
    memcpy(D5, SD, (size_t)n * sizeof(f32));
    memcpy(E5, SE, (size_t)n * sizeof(f32));
    tryrac = 1;
    cstemr("N", "I", n, D5, E5, vl, vu, il, iu, &m, D2, Z, ldu, n, isuppz,
           &tryrac, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: CSTEMR(N,I) INFO = %d\n", label, (int)iinfo);
        result[2] = ulpinv;
        goto done;
    }
    result[2] = eig_compare(iu - il + 1, D1, D2, tnorm);

    /* CSTEMR(V,V): tests 32 and 33, with VL and VU from all eigenvalues */
    if (il != 0) {
        vl = WALL[il] - max2(0.5f * (WALL[il] - WALL[il - 1]),
                             max2(ulp * anorm, 2.0f * rtunfl));
    } else {
        vl = WALL[0] - max2(0.5f * (WALL[n - 1] - WALL[0]),
                            max2(ulp * anorm, 2.0f * rtunfl));
    }
    if (iu != n - 1) {
        vu = WALL[iu] + max2(0.5f * (WALL[iu + 1] - WALL[iu]),
                             max2(ulp * anorm, 2.0f * rtunfl));
    } else {
        vu = WALL[n - 1] + max2(0.5f * (WALL[n - 1] - WALL[0]),
                                max2(ulp * anorm, 2.0f * rtunfl));
    }

    memcpy(D5, SD, (size_t)n * sizeof(f32));
    memcpy(E5, SE, (size_t)n * sizeof(f32));
    claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);
    tryrac = 1;
    cstemr("V", "V", n, D5, E5, vl, vu, il, iu, &m, D1, Z, ldu, n, isuppz,
           &tryrac, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: CSTEMR(V,V) INFO = %d\n", label, (int)iinfo);
        result[3] = ulpinv;
        goto done;
    }
    cstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, wchk, (m > 1) ? m : 1,
           rwchk, &result[3]);
    result[3] *= (f32)m / (f32)n;
    result[4] *= (f32)m / (f32)n;

    /* CSTEMR(N,V): test 34 */
    memcpy(D5, SD, (size_t)n * sizeof(f32));
    memcpy(E5, SE, (size_t)n * sizeof(f32));
    tryrac = 1;
    cstemr("N", "V", n, D5, E5, vl, vu, il, iu, &m, D2, Z, ldu, n, isuppz,
           &tryrac, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: CSTEMR(N,V) INFO = %d\n", label, (int)iinfo);
        result[5] = ulpinv;
        goto done;
    }
    result[5] = eig_compare(iu - il + 1, D1, D2, tnorm);

    /* CSTEMR(V,A): tests 35 and 36 */
    memcpy(D5, SD, (size_t)n * sizeof(f32));
    memcpy(E5, SE, (size_t)n * sizeof(f32));
    tryrac = 1;
    cstemr("V", "A", n, D5, E5, vl, vu, il, iu, &m, D1, Z, ldu, n, isuppz,
           &tryrac, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: CSTEMR(V,A) INFO = %d\n", label, (int)iinfo);
        result[6] = ulpinv;
        goto done;
    }
    cstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, wchk, (m > 1) ? m : 1,
           rwchk, &result[6]);

    /* CSTEMR(N,A): test 37 */
    memcpy(D5, SD, (size_t)n * sizeof(f32));
    memcpy(E5, SE, (size_t)n * sizeof(f32));
    tryrac = 1;
    cstemr("N", "A", n, D5, E5, vl, vu, il, iu, &m, D2, Z, ldu, n, isuppz,
           &tryrac, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: CSTEMR(N,A) INFO = %d\n", label, (int)iinfo);
        result[8] = ulpinv;
        goto done;
    }
    result[8] = eig_compare(n, D1, D2, 0.0f);

    /* CSTEGR(V,I) and CSTEGR(V,V) */
    memcpy(D5, SD, (size_t)n * sizeof(f32));
    memcpy(E5, SE, (size_t)n * sizeof(f32));
    claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);
    cstegr("V", "I", n, D5, E5, vl, vu, il, iu, abstol, &m, D1, Z, ldu,
           isuppz, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: CSTEGR(V,I) INFO = %d\n", label, (int)iinfo);
        result[9] = ulpinv;
        goto done;
    }
    cstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, wchk, (m > 1) ? m : 1,
           rwchk, &result[9]);
    result[9] *= (f32)m / (f32)n;
    result[10] *= (f32)m / (f32)n;

    memcpy(D5, SD, (size_t)n * sizeof(f32));
    memcpy(E5, SE, (size_t)n * sizeof(f32));
    claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(1.0f, 0.0f), Z, ldu);
    cstegr("V", "V", n, D5, E5, vl, vu, il, iu, abstol, &m, D1, Z, ldu,
           isuppz, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: CSTEGR(V,V) INFO = %d\n", label, (int)iinfo);
        result[11] = ulpinv;
        goto done;
    }
    cstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, wchk, (m > 1) ? m : 1,
           rwchk, &result[11]);
    result[11] *= (f32)m / (f32)n;
    result[12] *= (f32)m / (f32)n;

done:
    for (INT j = 0; j < NRES; j++) {
        if (!(result[j] < THRESH)) {
            print_message("%s, IL = %d, IU = %d: %s = %.3e\n", label, (int)il,
                          (int)iu, RNAME[j], (double)result[j]);
            nfail++;
        }
    }
    free(D5); free(E5); free(D1); free(D2); free(WALL); free(Z); free(wchk);
    free(rwchk); free(work); free(isuppz); free(iwork);
    return nfail;
}

static void test_zchkst_types(void** state)
{
    const range_params_t* p = *state;
    const INT n = p->n;
    const INT jtype = p->jtype;
    const INT lda = n;
    const uint64_t seed = 0x3E3A26E5ULL + (uint64_t)(100 * n + jtype);
    uint64_t rng_state[4], rng_state2[4];
    char label[96];
    f32 anorm;
    c64 wq;
    INT iinfo, il, iu, lwork;

    c64* A = malloc((size_t)lda * n * sizeof(c64));
    f32* SD = malloc((size_t)n * sizeof(f32));
    f32* SE = malloc((size_t)n * sizeof(f32));
    c64* TAU = malloc((size_t)n * sizeof(c64));
    f32* rwork = malloc((size_t)n * sizeof(f32));
    INT* iwork = malloc((size_t)n * sizeof(INT));
    assert_non_null(A); assert_non_null(SD); assert_non_null(SE);
    assert_non_null(TAU); assert_non_null(rwork); assert_non_null(iwork);

    /* The generator needs 3*N for CLATMS and CLATMR */
    lwork = 3 * n;
    chetrd("U", n, A, lda, SD, SE, TAU, &wq, -1, &iinfo);
    if ((INT)crealf(wq) > lwork) lwork = (INT)crealf(wq);
    c64* work = malloc((size_t)lwork * sizeof(c64));
    assert_non_null(work);

    rng_seed(rng_state, seed);
    rng_seed(rng_state2, seed);
    iinfo = generate_matrix(n, jtype, A, lda, work, rwork, iwork, &anorm,
                            rng_state);
    if (iinfo != 0) {
        fail_msg("Generator: INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }
    chetrd("U", n, A, lda, SD, SE, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fail_msg("CHETRD(U): INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }
    SE[n - 1] = 0.0f;

    il = (INT)(n * rng_uniform_f32(rng_state2));
    iu = (INT)(n * rng_uniform_f32(rng_state2));
    if (iu < il) {
        const INT itemp = iu;
        iu = il;
        il = itemp;
    }

    snprintf(label, sizeof(label), "N = %d, type = %d, seed = 0x%llx",
             (int)n, (int)jtype, (unsigned long long)seed);
    const INT nfail = check_mrrr(label, n, SD, SE, il, iu, anorm);

    free(A); free(SD); free(SE); free(TAU); free(rwork); free(iwork);
    free(work);
    assert_int_equal(nfail, 0);
}

static void test_glued_wilkinson(void** state)
{
    const INT k = *(const INT*)*state;
    const INT n = NWILK * k;
    char label[96];
    INT nfail = 0;

    f32* SD = malloc((size_t)n * sizeof(f32));
    f32* SE = malloc((size_t)n * sizeof(f32));
    assert_non_null(SD); assert_non_null(SE);

    glued_wilkinson(k, SD, SE);
    const f32 anorm = slanst("1", n, SD, SE);

    snprintf(label, sizeof(label), "glued W21+, k = %d, N = %d", (int)k,
             (int)n);
    nfail += check_mrrr(label, n, SD, SE, 0, n - 1, anorm);
    nfail += check_mrrr(label, n, SD, SE, n - 4 * k, n - 1, anorm);

    free(SD); free(SE);
    assert_int_equal(nfail, 0);
}

/**
 * CHEEVR tests of ZDRVST (RANGE = 'A', and RANGE = 'I' with IL = 0,
 * IU = N-1) for UPLO = 'U' and 'L' on the dense matrix A.
 */
static INT check_zheevr(const char* label, const INT n, const c64* A,
                        const INT lda)
{
    const f32 ulpinv = 1.0f / slamch("P");
    const f32 abstol = slamch("S") + slamch("S");
    const INT ldu = n;
    const INT lwork = 2 * n;
    const INT lrwork = 24 * n;
    const INT liwork = 10 * n;
    f32 result[NRES_EVR];
    f32 dumma[1] = {0.0f};
    INT m, m2, iinfo, nfail = 0;

    c64* V = malloc((size_t)ldu * n * sizeof(c64));
    c64* Z = malloc((size_t)ldu * n * sizeof(c64));
    f32* W1 = malloc((size_t)n * sizeof(f32));
    f32* W2 = malloc((size_t)n * sizeof(f32));
    c64* TAU = malloc((size_t)n * sizeof(c64));
    c64* wchk = malloc((size_t)2 * n * n * sizeof(c64));
    c64* work = malloc((size_t)lwork * sizeof(c64));
    f32* rwork = malloc((size_t)lrwork * sizeof(f32));
    INT* isuppz = malloc((size_t)2 * n * sizeof(INT));
    INT* iwork = malloc((size_t)liwork * sizeof(INT));
    assert_non_null(V); assert_non_null(Z); assert_non_null(W1);
    assert_non_null(W2); assert_non_null(TAU); assert_non_null(wchk);
    assert_non_null(work); assert_non_null(rwork); assert_non_null(isuppz);
    assert_non_null(iwork);

    for (INT iuplo = 0; iuplo < 2; iuplo++) {
        const char* uplo = (iuplo == 0) ? "U" : "L";

        for (INT j = 0; j < NRES_EVR; j++) {
            result[j] = 0.0f;
        }
        for (INT irange = 0; irange < 2; irange++) {
            const char* range = (irange == 0) ? "A" : "I";
            const INT ir = 3 * irange;

            clacpy("F", n, n, A, lda, V, ldu);
            cheevr("V", range, uplo, n, V, ldu, 0.0f, 0.0f, 0, n - 1, abstol,
                   &m, W1, Z, ldu, isuppz, work, lwork, rwork, lrwork,
                   iwork, liwork, &iinfo);
            if (iinfo != 0 || m != n) {
                print_message("%s: CHEEVR(V,%s,%s) INFO = %d, M = %d\n",
                              label, range, uplo, (int)iinfo, (int)m);
                result[ir] = ulpinv;
                continue;
            }
            chet21(1, uplo, n, 0, A, lda, W1, dumma, Z, ldu, V, ldu, TAU,
                   wchk, rwork, &result[ir]);

            clacpy("F", n, n, A, lda, V, ldu);
            cheevr("N", range, uplo, n, V, ldu, 0.0f, 0.0f, 0, n - 1, abstol,
                   &m2, W2, Z, ldu, isuppz, work, lwork, rwork, lrwork,
                   iwork, liwork, &iinfo);
            if (iinfo != 0 || m2 != n) {
                print_message("%s: CHEEVR(N,%s,%s) INFO = %d, M = %d\n",
                              label, range, uplo, (int)iinfo, (int)m2);
                result[ir + 2] = ulpinv;
                continue;
            }
            result[ir + 2] = eig_compare(n, W1, W2, 0.0f);
        }
        for (INT j = 0; j < NRES_EVR; j++) {
            if (!(result[j] < THRESH)) {
                print_message("%s, UPLO = %s: %s = %.3e\n", label, uplo,
                              RNAME_EVR[j], (double)result[j]);
                nfail++;
            }
        }
    }

    free(V); free(Z); free(W1); free(W2); free(TAU); free(wchk);
    free(work); free(rwork); free(isuppz); free(iwork);
    return nfail;
}

static void test_zheevr_clustered(void** state)
{
    (void)state;
    const INT k = 2;
    const INT n = NWILK * k;
    const INT lda = n;
    const uint64_t seed = 0x3E3A26E5ULL;
    uint64_t rng_state[4];
    INT iinfo, nfail = 0;

    c64* A = malloc((size_t)lda * n * sizeof(c64));
    c64* P = malloc((size_t)n * sizeof(c64));
    f32* SD = malloc((size_t)n * sizeof(f32));
    f32* SE = malloc((size_t)n * sizeof(f32));
    c64* work = malloc((size_t)2 * n * sizeof(c64));
    assert_non_null(A); assert_non_null(P); assert_non_null(SD);
    assert_non_null(SE); assert_non_null(work);

    /* P * T * P**H for the glued matrix T and a random unitary diagonal P */
    rng_seed(rng_state, seed);
    glued_wilkinson(k, SD, SE);
    for (INT i = 0; i < n; i++) {
        P[i] = clarnd_rng(5, rng_state);
    }
    claset("F", n, n, CMPLXF(0.0f, 0.0f), CMPLXF(0.0f, 0.0f), A, lda);
    for (INT i = 0; i < n; i++) {
        A[i + i * lda] = SD[i];
    }
    for (INT i = 0; i < n - 1; i++) {
        A[(i + 1) + i * lda] = P[i + 1] * SE[i] * conjf(P[i]);
        A[i + (i + 1) * lda] = conjf(A[(i + 1) + i * lda]);
    }
    nfail += check_zheevr("P*T*P' for the glued W21+, k = 2", n, A, lda);

    /* U * diag(eigenvalues of the glued matrix) * U' with CLAGHE */
    ssterf(n, SD, SE, &iinfo);
    assert_info_success(iinfo);
    claghe(n, n - 1, SD, A, lda, work, &iinfo, rng_state);
    assert_info_success(iinfo);
    nfail += check_zheevr("CLAGHE with the glued W21+ spectrum, k = 2", n, A,
                          lda);

    free(A); free(P); free(SD); free(SE); free(work);
    assert_int_equal(nfail, 0);
}

#define NCASES (NNVAL * MAXTYP + 3)

static range_params_t g_params[NNVAL * MAXTYP];
static INT g_glue[2] = {2, 3};
static char g_names[NCASES][40];
static struct CMUnitTest g_tests[NCASES];

int main(void)
{
    size_t k = 0;

    for (INT in = 0; in < NNVAL; in++) {
        for (INT jtype = 1; jtype <= MAXTYP; jtype++) {
            /* sep.in selects the types 1-8 and 10-23 */
            if (jtype == 9) continue;
            g_params[k].n = NVAL[in];
            g_params[k].jtype = jtype;
            snprintf(g_names[k], sizeof(g_names[k]), "n=%d type=%d",
                     (int)NVAL[in], (int)jtype);
            g_tests[k].name = g_names[k];
            g_tests[k].test_func = test_zchkst_types;
            g_tests[k].setup_func = NULL;
            g_tests[k].teardown_func = NULL;
            g_tests[k].initial_state = &g_params[k];
            k++;
        }
    }
    for (INT ig = 0; ig < 2; ig++) {
        snprintf(g_names[k], sizeof(g_names[k]), "glued W21+ k=%d",
                 (int)g_glue[ig]);
        g_tests[k].name = g_names[k];
        g_tests[k].test_func = test_glued_wilkinson;
        g_tests[k].setup_func = NULL;
        g_tests[k].teardown_func = NULL;
        g_tests[k].initial_state = &g_glue[ig];
        k++;
    }
    g_tests[k].name = "cheevr clustered";
    g_tests[k].test_func = test_zheevr_clustered;
    g_tests[k].setup_func = NULL;
    g_tests[k].teardown_func = NULL;
    g_tests[k].initial_state = NULL;
    k++;

    (void)_cmocka_run_group_tests("cstemr_range", g_tests, k, NULL, NULL);
    return 0;
}
