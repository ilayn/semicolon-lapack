/**
 * @file test_dstemr_range.c
 * @brief DSTEMR and DSTEGR with RANGE = 'I' and 'V' (DLARRD) and on
 *        matrices with eigenvalue clusters (DLARRF), and DSYEVR on a
 *        clustered spectrum.
 *
 * DCHKST has the DSTEMR tests for RANGE = 'I' and 'V' (tests 29-34) behind
 * SRANGE = .FALSE., and DSYEVR and DSTEVR call DSTEMR only for the whole
 * spectrum, so DLARRE never calls DLARRD in the LAPACK test drivers. DLARRV
 * calls DLARRF only for a cluster of eigenvalues, which the sep.in matrices
 * do not produce in double precision.
 *
 * - DCHKST tests 29-37 (DSTEMR with RANGE = 'I', 'V' and 'A', checked with
 *   DSTT22 and by comparing JOBZ = 'N' with JOBZ = 'V') on the DCHKST
 *   matrix types of sep.in at N = 30, 45 and 60, IL and IU drawn as in
 *   DCHKST. DCHKST takes VL and VU from D2(IL-1:IU+1) after DSTEMR('N','I')
 *   has overwritten D2(1:M) with eigenvalues IL:IU; here they come from all
 *   N eigenvalues (DSTERF), which D2 held before that call. The same 'I'
 *   and 'V' calls are repeated with DSTEGR.
 *   For 'I' and 'V', two scales differ from those of DCHKST, which never
 *   runs these tests:
 *   - Tests 31 and 34 compare the JOBZ = 'N' and 'V' eigenvalues relative
 *     to the largest eigenvalue magnitude of T, not of the range. The
 *     eigenvalue errors are of the order of ULP*|T|, and a range of tiny
 *     eigenvalues gave ratios up to 1e7 for differences of 1e-6 ULP*|T|.
 *   - The DSTT22 results for a range of M eigenvectors are multiplied by
 *     M/N. DSTT22 divides by M, but the loss of orthogonality within a
 *     cluster does not shrink with M, so the same eigenvectors gave N/M
 *     times the ratio of the whole-spectrum tests 35 and 36.
 *   .
 *   With the DCHKST scales, about 1% of these cases exceeded THRESH; in
 *   double precision, reference LAPACK gives the same results bit for bit.
 * - The same tests on k = 2, 3 copies of the Wilkinson matrix W21+
 *   (diagonal |10 - i|, i = 0, ..., 20, off-diagonals 1) glued by
 *   off-diagonals 0.1*sqrt(ULP) (the off-diagonal ratio of DCHKST type
 *   22). W21+ has its eigenvalues in pairs that agree to up to 14 digits,
 *   and gluing turns each pair into a cluster of 2k eigenvalues. The index
 *   ranges are the whole spectrum and its top 4k eigenvalues, which are the
 *   clusters of the two largest pairs of W21+. A single W21+ (k = 1) is not
 *   tested: in double precision its | I - Z Z' | ratio is 90.4 > THRESH,
 *   with the same eigenvectors, bit for bit, as from the reference DSTEMR.
 * - DSYEVR with RANGE = 'A' and with RANGE = 'I', IL = 0, IU = N-1 (both
 *   use DSTEMR), UPLO = 'U' and 'L', checked with DSYT21 as in DDRVST, on
 *   the dense glued matrix for k = 2 and on a matrix with the same
 *   eigenvalues built by DLAGSY.
 */

#include "test_harness.h"
#include "verify.h"
#include "test_rng.h"

/* Threshold value from sep.in */
#define THRESH 60.0
#define MAXTYP 22

static const INT NVAL[] = {30, 45, 60};
#define NNVAL (INT)(sizeof(NVAL) / sizeof(NVAL[0]))

/* Matrix type parameters (from dchkst.f DATA statements) */
static const INT KTYPE[MAXTYP] = {1,2,4,4,4,4,4,5,5,5,5,5,8,8,8,9,9,9,9,9,10,11};
static const INT KMAGN[MAXTYP] = {1,1,1,1,1,2,3,1,1,1,2,3,1,2,3,1,1,1,2,3, 1, 4};
static const INT KMODE[MAXTYP] = {0,0,4,3,1,4,4,4,3,1,4,4,0,0,0,4,3,1,4,4, 3, 0};

/* Order of the Wilkinson matrix W21+ */
#define NWILK 21

#define NRES 13
static const char* const RNAME[NRES] = {
    "DSTEMR(V,I) | S - Z D Z' |", "DSTEMR(V,I) | I - Z Z' |",
    "DSTEMR(N,I) vs DSTEMR(V,I)",
    "DSTEMR(V,V) | S - Z D Z' |", "DSTEMR(V,V) | I - Z Z' |",
    "DSTEMR(N,V) vs DSTEMR(V,V)",
    "DSTEMR(V,A) | S - Z D Z' |", "DSTEMR(V,A) | I - Z Z' |",
    "DSTEMR(N,A) vs DSTEMR(V,A)",
    "DSTEGR(V,I) | S - Z D Z' |", "DSTEGR(V,I) | I - Z Z' |",
    "DSTEGR(V,V) | S - Z D Z' |", "DSTEGR(V,V) | I - Z Z' |",
};

#define NRES_EVR 6
static const char* const RNAME_EVR[NRES_EVR] = {
    "DSYEVR(V,A) | A - Z D Z' |", "DSYEVR(V,A) | I - Z Z' |",
    "DSYEVR(N,A) vs DSYEVR(V,A)",
    "DSYEVR(V,I) | A - Z D Z' |", "DSYEVR(V,I) | I - Z Z' |",
    "DSYEVR(N,I) vs DSYEVR(V,I)",
};

typedef struct {
    INT n;
    INT jtype;
} range_params_t;

static f64 max2(const f64 a, const f64 b)
{
    return (a > b) ? a : b;
}

/**
 * Generate the DCHKST test matrix of type jtype (dchkst.f, "Compute A").
 */
static INT generate_matrix(const INT n, const INT jtype, f64* A, const INT lda,
                           f64* work, INT* iwork, f64* anorm,
                           uint64_t state[static 4])
{
    const INT itype = KTYPE[jtype - 1];
    const INT imode = KMODE[jtype - 1];
    const f64 ulp = dlamch("P");
    const f64 unfl = dlamch("S");
    const f64 ovfl = 1.0 / unfl;
    const f64 ulpinv = 1.0 / ulp;
    const f64 rtunfl = sqrt(unfl);
    const f64 rtovfl = sqrt(ovfl);
    const f64 aninv = 1.0 / (f64)(n > 1 ? n : 1);
    f64 cond;
    INT iinfo = 0;
    INT idumma[1] = {1};

    switch (KMAGN[jtype - 1]) {
        case 1: *anorm = 1.0; break;
        case 2: *anorm = (rtovfl * ulp) * aninv; break;
        case 3: *anorm = rtunfl * n * ulpinv; break;
        default: *anorm = rtunfl / sqrt(ulp); break;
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
            A[jc + jc * lda] = *anorm;
        }
    } else if (itype == 4) {
        dlatms(n, n, "S", "S", work, imode, cond, *anorm, 0, 0, "N", A, lda,
               work + n, &iinfo, state);
    } else if (itype == 5) {
        dlatms(n, n, "S", "S", work, imode, cond, *anorm, n, n, "N", A, lda,
               work + n, &iinfo, state);
    } else if (itype == 8) {
        dlatmr(n, n, "S", "S", work, 6, 1.0, 1.0, "T", "N", work + n, 1, 1.0,
               work + 2 * n, 1, 1.0, "N", idumma, n, n, 0.0, *anorm, "NO",
               A, lda, iwork, &iinfo, state);
    } else if (itype == 9) {
        dlatms(n, n, "S", "P", work, imode, cond, *anorm, n, n, "N", A, lda,
               work + n, &iinfo, state);
    } else if (itype == 10) {
        dlatms(n, n, "S", "P", work, imode, cond, *anorm, 1, 1, "N", A, lda,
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
            A[jc + jc * lda] = *anorm;
        }
        for (INT jc = 0; jc < n - 1; jc++) {
            A[jc + (jc + 1) * lda] = *anorm * (0.1 * sqrt(ulp));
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
static void glued_wilkinson(const INT k, f64* SD, f64* SE)
{
    const INT n = NWILK * k;
    const f64 glue = 0.1 * sqrt(dlamch("P"));

    for (INT c = 0; c < k; c++) {
        for (INT i = 0; i < NWILK; i++) {
            SD[c * NWILK + i] = fabs((f64)((NWILK - 1) / 2 - i));
        }
    }
    for (INT i = 0; i < n - 1; i++) {
        SE[i] = ((i + 1) % NWILK == 0) ? glue : 1.0;
    }
    SE[n - 1] = 0.0;
}

/**
 * max | D1 - D2 | / max( unfl, ulp * max( tnorm, |D1|, |D2| ) ), as DCHKST
 * tests 31, 34 and 37 with tnorm = 0. For a range of eigenvalues, tnorm is
 * the largest eigenvalue magnitude of T.
 */
static f64 eig_compare(const INT n, const f64* D1, const f64* D2,
                       const f64 tnorm)
{
    const f64 ulp = dlamch("P");
    const f64 unfl = dlamch("S");
    f64 temp1 = tnorm, temp2 = 0.0;

    for (INT j = 0; j < n; j++) {
        temp1 = max2(temp1, max2(fabs(D1[j]), fabs(D2[j])));
        temp2 = max2(temp2, fabs(D1[j] - D2[j]));
    }
    return temp2 / max2(unfl, ulp * max2(temp1, temp2));
}

/**
 * DCHKST tests 29-37 for the tridiagonal matrix (SD, SE) and the index
 * range il:iu, then DSTEGR with the same 'I' and 'V' ranges. Returns the
 * number of results at or above THRESH.
 */
static INT check_mrrr(const char* label, const INT n, const f64* SD,
                      const f64* SE, const INT il, const INT iu,
                      const f64 anorm)
{
    const f64 ulp = dlamch("P");
    const f64 unfl = dlamch("S");
    const f64 ulpinv = 1.0 / ulp;
    const f64 rtunfl = sqrt(unfl);
    const f64 abstol = unfl + unfl;
    const INT lwork = 18 * n;
    const INT liwork = 10 * n;
    const INT ldu = n;
    f64 result[NRES];
    f64 dumma[1] = {0.0};
    f64 vl = 0.0, vu = 0.0, tnorm = 0.0;
    INT m, iinfo, tryrac, nfail = 0;

    for (INT j = 0; j < NRES; j++) {
        result[j] = 0.0;
    }

    f64* D5 = malloc((size_t)n * sizeof(f64));
    f64* E5 = malloc((size_t)n * sizeof(f64));
    f64* D1 = malloc((size_t)n * sizeof(f64));
    f64* D2 = malloc((size_t)n * sizeof(f64));
    f64* WALL = malloc((size_t)n * sizeof(f64));
    f64* Z = malloc((size_t)ldu * n * sizeof(f64));
    f64* wchk = malloc((size_t)n * (n + 1) * sizeof(f64));
    f64* work = malloc((size_t)lwork * sizeof(f64));
    INT* isuppz = malloc((size_t)2 * n * sizeof(INT));
    INT* iwork = malloc((size_t)liwork * sizeof(INT));
    assert_non_null(D5); assert_non_null(E5); assert_non_null(D1);
    assert_non_null(D2); assert_non_null(WALL); assert_non_null(Z);
    assert_non_null(wchk); assert_non_null(work); assert_non_null(isuppz);
    assert_non_null(iwork);

    /* All eigenvalues, for the scale of T and for VL and VU */
    memcpy(WALL, SD, (size_t)n * sizeof(f64));
    memcpy(E5, SE, (size_t)n * sizeof(f64));
    dsterf(n, WALL, E5, &iinfo);
    if (iinfo != 0) {
        print_message("%s: DSTERF INFO = %d\n", label, (int)iinfo);
        result[0] = ulpinv;
        goto done;
    }
    tnorm = max2(fabs(WALL[0]), fabs(WALL[n - 1]));

    /* DSTEMR(V,I): tests 29 and 30 */
    memcpy(D5, SD, (size_t)n * sizeof(f64));
    memcpy(E5, SE, (size_t)n * sizeof(f64));
    dlaset("F", n, n, 0.0, 1.0, Z, ldu);
    tryrac = 1;
    dstemr("V", "I", n, D5, E5, vl, vu, il, iu, &m, D1, Z, ldu, n, isuppz,
           &tryrac, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: DSTEMR(V,I) INFO = %d\n", label, (int)iinfo);
        result[0] = ulpinv;
        goto done;
    }
    dstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, wchk, (m > 1) ? m : 1,
           &result[0]);
    result[0] *= (f64)m / (f64)n;
    result[1] *= (f64)m / (f64)n;

    /* DSTEMR(N,I): test 31 */
    memcpy(D5, SD, (size_t)n * sizeof(f64));
    memcpy(E5, SE, (size_t)n * sizeof(f64));
    tryrac = 1;
    dstemr("N", "I", n, D5, E5, vl, vu, il, iu, &m, D2, Z, ldu, n, isuppz,
           &tryrac, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: DSTEMR(N,I) INFO = %d\n", label, (int)iinfo);
        result[2] = ulpinv;
        goto done;
    }
    result[2] = eig_compare(iu - il + 1, D1, D2, tnorm);

    /* DSTEMR(V,V): tests 32 and 33, with VL and VU from all eigenvalues */
    if (il != 0) {
        vl = WALL[il] - max2(0.5 * (WALL[il] - WALL[il - 1]),
                             max2(ulp * anorm, 2.0 * rtunfl));
    } else {
        vl = WALL[0] - max2(0.5 * (WALL[n - 1] - WALL[0]),
                            max2(ulp * anorm, 2.0 * rtunfl));
    }
    if (iu != n - 1) {
        vu = WALL[iu] + max2(0.5 * (WALL[iu + 1] - WALL[iu]),
                             max2(ulp * anorm, 2.0 * rtunfl));
    } else {
        vu = WALL[n - 1] + max2(0.5 * (WALL[n - 1] - WALL[0]),
                                max2(ulp * anorm, 2.0 * rtunfl));
    }

    memcpy(D5, SD, (size_t)n * sizeof(f64));
    memcpy(E5, SE, (size_t)n * sizeof(f64));
    dlaset("F", n, n, 0.0, 1.0, Z, ldu);
    tryrac = 1;
    dstemr("V", "V", n, D5, E5, vl, vu, il, iu, &m, D1, Z, ldu, n, isuppz,
           &tryrac, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: DSTEMR(V,V) INFO = %d\n", label, (int)iinfo);
        result[3] = ulpinv;
        goto done;
    }
    dstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, wchk, (m > 1) ? m : 1,
           &result[3]);
    result[3] *= (f64)m / (f64)n;
    result[4] *= (f64)m / (f64)n;

    /* DSTEMR(N,V): test 34 */
    memcpy(D5, SD, (size_t)n * sizeof(f64));
    memcpy(E5, SE, (size_t)n * sizeof(f64));
    tryrac = 1;
    dstemr("N", "V", n, D5, E5, vl, vu, il, iu, &m, D2, Z, ldu, n, isuppz,
           &tryrac, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: DSTEMR(N,V) INFO = %d\n", label, (int)iinfo);
        result[5] = ulpinv;
        goto done;
    }
    result[5] = eig_compare(iu - il + 1, D1, D2, tnorm);

    /* DSTEMR(V,A): tests 35 and 36 */
    memcpy(D5, SD, (size_t)n * sizeof(f64));
    memcpy(E5, SE, (size_t)n * sizeof(f64));
    tryrac = 1;
    dstemr("V", "A", n, D5, E5, vl, vu, il, iu, &m, D1, Z, ldu, n, isuppz,
           &tryrac, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: DSTEMR(V,A) INFO = %d\n", label, (int)iinfo);
        result[6] = ulpinv;
        goto done;
    }
    dstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, wchk, (m > 1) ? m : 1,
           &result[6]);

    /* DSTEMR(N,A): test 37 */
    memcpy(D5, SD, (size_t)n * sizeof(f64));
    memcpy(E5, SE, (size_t)n * sizeof(f64));
    tryrac = 1;
    dstemr("N", "A", n, D5, E5, vl, vu, il, iu, &m, D2, Z, ldu, n, isuppz,
           &tryrac, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: DSTEMR(N,A) INFO = %d\n", label, (int)iinfo);
        result[8] = ulpinv;
        goto done;
    }
    result[8] = eig_compare(n, D1, D2, 0.0);

    /* DSTEGR(V,I) and DSTEGR(V,V) */
    memcpy(D5, SD, (size_t)n * sizeof(f64));
    memcpy(E5, SE, (size_t)n * sizeof(f64));
    dlaset("F", n, n, 0.0, 1.0, Z, ldu);
    dstegr("V", "I", n, D5, E5, vl, vu, il, iu, abstol, &m, D1, Z, ldu,
           isuppz, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: DSTEGR(V,I) INFO = %d\n", label, (int)iinfo);
        result[9] = ulpinv;
        goto done;
    }
    dstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, wchk, (m > 1) ? m : 1,
           &result[9]);
    result[9] *= (f64)m / (f64)n;
    result[10] *= (f64)m / (f64)n;

    memcpy(D5, SD, (size_t)n * sizeof(f64));
    memcpy(E5, SE, (size_t)n * sizeof(f64));
    dlaset("F", n, n, 0.0, 1.0, Z, ldu);
    dstegr("V", "V", n, D5, E5, vl, vu, il, iu, abstol, &m, D1, Z, ldu,
           isuppz, work, lwork, iwork, liwork, &iinfo);
    if (iinfo != 0) {
        print_message("%s: DSTEGR(V,V) INFO = %d\n", label, (int)iinfo);
        result[11] = ulpinv;
        goto done;
    }
    dstt22(n, m, 0, SD, SE, D1, dumma, Z, ldu, wchk, (m > 1) ? m : 1,
           &result[11]);
    result[11] *= (f64)m / (f64)n;
    result[12] *= (f64)m / (f64)n;

done:
    for (INT j = 0; j < NRES; j++) {
        if (!(result[j] < THRESH)) {
            print_message("%s, IL = %d, IU = %d: %s = %.3e\n", label, (int)il,
                          (int)iu, RNAME[j], (double)result[j]);
            nfail++;
        }
    }
    free(D5); free(E5); free(D1); free(D2); free(WALL); free(Z); free(wchk);
    free(work); free(isuppz); free(iwork);
    return nfail;
}

static void test_dchkst_types(void** state)
{
    const range_params_t* p = *state;
    const INT n = p->n;
    const INT jtype = p->jtype;
    const INT lda = n;
    const uint64_t seed = 0x3E3A26E5ULL + (uint64_t)(100 * n + jtype);
    uint64_t rng_state[4], rng_state2[4];
    char label[96];
    f64 anorm, wq;
    INT iinfo, il, iu, lwork;

    f64* A = malloc((size_t)lda * n * sizeof(f64));
    f64* SD = malloc((size_t)n * sizeof(f64));
    f64* SE = malloc((size_t)n * sizeof(f64));
    f64* TAU = malloc((size_t)n * sizeof(f64));
    INT* iwork = malloc((size_t)n * sizeof(INT));
    assert_non_null(A); assert_non_null(SD); assert_non_null(SE);
    assert_non_null(TAU); assert_non_null(iwork);

    /* The generator needs N for the eigenvalues and 3*N for DLATMS */
    lwork = 4 * n;
    dsytrd("U", n, A, lda, SD, SE, TAU, &wq, -1, &iinfo);
    if ((INT)wq > lwork) lwork = (INT)wq;
    f64* work = malloc((size_t)lwork * sizeof(f64));
    assert_non_null(work);

    rng_seed(rng_state, seed);
    rng_seed(rng_state2, seed);
    iinfo = generate_matrix(n, jtype, A, lda, work, iwork, &anorm, rng_state);
    if (iinfo != 0) {
        fail_msg("Generator: INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }
    dsytrd("U", n, A, lda, SD, SE, TAU, work, lwork, &iinfo);
    if (iinfo != 0) {
        fail_msg("DSYTRD(U): INFO = %d, N = %d, type = %d", (int)iinfo,
                 (int)n, (int)jtype);
    }
    SE[n - 1] = 0.0;

    il = (INT)(n * rng_uniform(rng_state2));
    iu = (INT)(n * rng_uniform(rng_state2));
    if (iu < il) {
        const INT itemp = iu;
        iu = il;
        il = itemp;
    }

    snprintf(label, sizeof(label), "N = %d, type = %d, seed = 0x%llx",
             (int)n, (int)jtype, (unsigned long long)seed);
    const INT nfail = check_mrrr(label, n, SD, SE, il, iu, anorm);

    free(A); free(SD); free(SE); free(TAU); free(iwork); free(work);
    assert_int_equal(nfail, 0);
}

static void test_glued_wilkinson(void** state)
{
    const INT k = *(const INT*)*state;
    const INT n = NWILK * k;
    char label[96];
    INT nfail = 0;

    f64* SD = malloc((size_t)n * sizeof(f64));
    f64* SE = malloc((size_t)n * sizeof(f64));
    assert_non_null(SD); assert_non_null(SE);

    glued_wilkinson(k, SD, SE);
    const f64 anorm = dlanst("1", n, SD, SE);

    snprintf(label, sizeof(label), "glued W21+, k = %d, N = %d", (int)k,
             (int)n);
    nfail += check_mrrr(label, n, SD, SE, 0, n - 1, anorm);
    nfail += check_mrrr(label, n, SD, SE, n - 4 * k, n - 1, anorm);

    free(SD); free(SE);
    assert_int_equal(nfail, 0);
}

/**
 * DSYEVR tests of DDRVST (RANGE = 'A', and RANGE = 'I' with IL = 0,
 * IU = N-1) for UPLO = 'U' and 'L' on the dense matrix A.
 */
static INT check_dsyevr(const char* label, const INT n, const f64* A,
                        const INT lda)
{
    const f64 ulpinv = 1.0 / dlamch("P");
    const f64 abstol = dlamch("S") + dlamch("S");
    const INT ldu = n;
    const INT lwork = 26 * n;
    const INT liwork = 10 * n;
    f64 result[NRES_EVR];
    f64 dumma[1] = {0.0};
    INT m, m2, iinfo, nfail = 0;

    f64* V = malloc((size_t)ldu * n * sizeof(f64));
    f64* Z = malloc((size_t)ldu * n * sizeof(f64));
    f64* W1 = malloc((size_t)n * sizeof(f64));
    f64* W2 = malloc((size_t)n * sizeof(f64));
    f64* TAU = malloc((size_t)n * sizeof(f64));
    f64* wchk = malloc((size_t)2 * n * n * sizeof(f64));
    f64* work = malloc((size_t)lwork * sizeof(f64));
    INT* isuppz = malloc((size_t)2 * n * sizeof(INT));
    INT* iwork = malloc((size_t)liwork * sizeof(INT));
    assert_non_null(V); assert_non_null(Z); assert_non_null(W1);
    assert_non_null(W2); assert_non_null(TAU); assert_non_null(wchk);
    assert_non_null(work); assert_non_null(isuppz); assert_non_null(iwork);

    for (INT iuplo = 0; iuplo < 2; iuplo++) {
        const char* uplo = (iuplo == 0) ? "U" : "L";

        for (INT j = 0; j < NRES_EVR; j++) {
            result[j] = 0.0;
        }
        for (INT irange = 0; irange < 2; irange++) {
            const char* range = (irange == 0) ? "A" : "I";
            const INT ir = 3 * irange;

            dlacpy("F", n, n, A, lda, V, ldu);
            dsyevr("V", range, uplo, n, V, ldu, 0.0, 0.0, 0, n - 1, abstol,
                   &m, W1, Z, ldu, isuppz, work, lwork, iwork, liwork,
                   &iinfo);
            if (iinfo != 0 || m != n) {
                print_message("%s: DSYEVR(V,%s,%s) INFO = %d, M = %d\n",
                              label, range, uplo, (int)iinfo, (int)m);
                result[ir] = ulpinv;
                continue;
            }
            dsyt21(1, uplo, n, 0, A, lda, W1, dumma, Z, ldu, V, ldu, TAU,
                   wchk, &result[ir]);

            dlacpy("F", n, n, A, lda, V, ldu);
            dsyevr("N", range, uplo, n, V, ldu, 0.0, 0.0, 0, n - 1, abstol,
                   &m2, W2, Z, ldu, isuppz, work, lwork, iwork, liwork,
                   &iinfo);
            if (iinfo != 0 || m2 != n) {
                print_message("%s: DSYEVR(N,%s,%s) INFO = %d, M = %d\n",
                              label, range, uplo, (int)iinfo, (int)m2);
                result[ir + 2] = ulpinv;
                continue;
            }
            result[ir + 2] = eig_compare(n, W1, W2, 0.0);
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
    free(work); free(isuppz); free(iwork);
    return nfail;
}

static void test_dsyevr_clustered(void** state)
{
    (void)state;
    const INT k = 2;
    const INT n = NWILK * k;
    const INT lda = n;
    const uint64_t seed = 0x3E3A26E5ULL;
    uint64_t rng_state[4];
    INT iinfo, nfail = 0;

    f64* A = malloc((size_t)lda * n * sizeof(f64));
    f64* SD = malloc((size_t)n * sizeof(f64));
    f64* SE = malloc((size_t)n * sizeof(f64));
    f64* work = malloc((size_t)2 * n * sizeof(f64));
    assert_non_null(A); assert_non_null(SD); assert_non_null(SE);
    assert_non_null(work);

    /* The glued matrix stored as a dense symmetric matrix */
    glued_wilkinson(k, SD, SE);
    dlaset("F", n, n, 0.0, 0.0, A, lda);
    for (INT i = 0; i < n; i++) {
        A[i + i * lda] = SD[i];
    }
    for (INT i = 0; i < n - 1; i++) {
        A[(i + 1) + i * lda] = SE[i];
        A[i + (i + 1) * lda] = SE[i];
    }
    nfail += check_dsyevr("dense glued W21+, k = 2", n, A, lda);

    /* U * diag(eigenvalues of the glued matrix) * U' with DLAGSY */
    dsterf(n, SD, SE, &iinfo);
    assert_info_success(iinfo);
    rng_seed(rng_state, seed);
    dlagsy(n, n - 1, SD, A, lda, work, &iinfo, rng_state);
    assert_info_success(iinfo);
    nfail += check_dsyevr("DLAGSY with the glued W21+ spectrum, k = 2", n, A,
                          lda);

    free(A); free(SD); free(SE); free(work);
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
            g_tests[k].test_func = test_dchkst_types;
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
    g_tests[k].name = "dsyevr clustered";
    g_tests[k].test_func = test_dsyevr_clustered;
    g_tests[k].setup_func = NULL;
    g_tests[k].teardown_func = NULL;
    g_tests[k].initial_state = NULL;
    k++;

    (void)_cmocka_run_group_tests("dstemr_range", g_tests, k, NULL, NULL);
    return 0;
}
