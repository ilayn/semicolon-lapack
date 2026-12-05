/**
 * @file test_clauum_variants.c
 * @brief CLAUUM, CLAUUM_BLOCKED and CLAUUM_RECURSIVE against the plain product.
 *
 * For each UPLO and order n the three routines overwrite a random
 * triangular factor with U * U**H or L**H * L. The factor has a real
 * diagonal, as a Cholesky factor does (CLAUU2 uses only the real part of
 * the diagonal). The stored triangle must match the product formed column
 * by column, with max|C - R| / (n * max|R| * eps) < THRESH, and the other
 * triangle, which holds a sentinel, must be left untouched.
 *
 * The orders include n >= 64, where CLAUUM_RECURSIVE recurses instead of
 * calling CLAUU2 (NX = 64); the LAPACK test drivers stop at n = 50.
 */

#include "test_harness.h"
#include "test_rng.h"

#define THRESH   30.0f
#define NMAX     129
#define SENTINEL 777.0f

typedef void (*lauum_fn)(const char*, const INT, c64* restrict, const INT, INT*);

static INT check(const char* name, const char* uplo, const INT n,
                 const c64* T, lauum_fn fn)
{
    static c64 A[NMAX * NMAX], R[NMAX * NMAX];
    const INT lda = n;
    const INT upper = (uplo[0] == 'U');
    INT info;
    f32 diff = 0.0f, rmax = 0.0f;

    for (INT j = 0; j < n; j++) {
        for (INT i = 0; i < n; i++) {
            const INT stored = upper ? (i <= j) : (i >= j);
            A[i + j * lda] = stored ? T[i + j * n] : SENTINEL;
        }
    }
    /* R = U * U**H or L**H * L, using only the stored triangle of T */
    for (INT j = 0; j < n; j++) {
        for (INT i = 0; i < n; i++) {
            c64 s = 0.0f;
            for (INT p = 0; p < n; p++) {
                if (upper) {
                    const c64 a = (i <= p) ? T[i + p * n] : 0.0f;
                    const c64 b = (j <= p) ? T[j + p * n] : 0.0f;
                    s += a * conjf(b);
                } else {
                    const c64 a = (p >= i) ? T[p + i * n] : 0.0f;
                    const c64 b = (p >= j) ? T[p + j * n] : 0.0f;
                    s += conjf(a) * b;
                }
            }
            R[i + j * n] = s;
        }
    }

    fn(uplo, n, A, lda, &info);
    if (info != 0) {
        print_message("%s(%s), n = %d: INFO = %d\n", name, uplo, (int)n, (int)info);
        return 1;
    }

    INT untouched = 1;
    for (INT j = 0; j < n; j++) {
        for (INT i = 0; i < n; i++) {
            const INT stored = upper ? (i <= j) : (i >= j);
            if (stored) {
                const f32 d = cabsf(A[i + j * lda] - R[i + j * n]);
                if (d > diff) diff = d;
                if (cabsf(R[i + j * n]) > rmax) rmax = cabsf(R[i + j * n]);
            } else if (A[i + j * lda] != SENTINEL) {
                untouched = 0;
            }
        }
    }
    const f32 ratio = (rmax > 0.0f) ? diff / ((f32)n * rmax * FLT_EPSILON) : diff;
    if (ratio >= THRESH || !untouched) {
        print_message("%s(%s), n = %d: ratio = %g, other triangle %s\n", name,
                      uplo, (int)n, (double)ratio, untouched ? "untouched" : "MODIFIED");
        return 1;
    }
    return 0;
}

static void test_variants(void** state)
{
    (void)state;
    static c64 T[NMAX * NMAX];
    const INT ns[] = {1, 2, 5, 63, 64, 65, 100, 129};
    const char* uplos[] = {"U", "L"};
    uint64_t rng[4];
    INT nfail = 0;

    rng_seed(rng, 20261205);
    for (size_t in = 0; in < sizeof(ns) / sizeof(ns[0]); in++) {
        const INT n = ns[in];
        for (INT j = 0; j < n; j++) {
            for (INT i = 0; i < n; i++) {
                const f32 re = rng_uniform_symmetric_f32(rng);
                const f32 im = rng_uniform_symmetric_f32(rng);
                T[i + j * n] = (i == j) ? CMPLXF(re, 0.0f) : CMPLXF(re, im);
            }
        }
        for (INT iu = 0; iu < 2; iu++) {
            nfail += check("CLAUUM", uplos[iu], n, T, clauum);
            nfail += check("CLAUUM_BLOCKED", uplos[iu], n, T, clauum_blocked);
            nfail += check("CLAUUM_RECURSIVE", uplos[iu], n, T, clauum_recursive);
        }
    }
    assert_int_equal(nfail, 0);
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_variants),
    };
    (void)cmocka_run_group_tests_name("clauum_variants", tests, NULL, NULL);
    return 0;
}
