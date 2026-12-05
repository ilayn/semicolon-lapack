/**
 * @file test_dlauum_variants.c
 * @brief DLAUUM, DLAUUM_BLOCKED and DLAUUM_RECURSIVE against the plain product.
 *
 * For each UPLO and order n the three routines overwrite a random
 * triangular factor with U * U**T or L**T * L. The stored triangle must
 * match the product formed column by column, with
 * max|C - R| / (n * max|R| * eps) < THRESH, and the other triangle, which
 * holds a sentinel, must be left untouched.
 *
 * The orders include n >= 64, where DLAUUM_RECURSIVE recurses instead of
 * calling DLAUU2 (NX = 64); the LAPACK test drivers stop at n = 50.
 */

#include "test_harness.h"
#include "test_rng.h"

#define THRESH   30.0
#define NMAX     129
#define SENTINEL 777.0

typedef void (*lauum_fn)(const char*, const INT, f64* restrict, const INT, INT*);

static INT check(const char* name, const char* uplo, const INT n,
                 const f64* T, lauum_fn fn)
{
    static f64 A[NMAX * NMAX], R[NMAX * NMAX];
    const INT lda = n;
    const INT upper = (uplo[0] == 'U');
    INT info;
    f64 diff = 0.0, rmax = 0.0;

    for (INT j = 0; j < n; j++) {
        for (INT i = 0; i < n; i++) {
            const INT stored = upper ? (i <= j) : (i >= j);
            A[i + j * lda] = stored ? T[i + j * n] : SENTINEL;
        }
    }
    /* R = U * U**T or L**T * L, using only the stored triangle of T */
    for (INT j = 0; j < n; j++) {
        for (INT i = 0; i < n; i++) {
            f64 s = 0.0;
            for (INT p = 0; p < n; p++) {
                const f64 a = upper ? ((i <= p) ? T[i + p * n] : 0.0)
                                    : ((p >= i) ? T[p + i * n] : 0.0);
                const f64 b = upper ? ((j <= p) ? T[j + p * n] : 0.0)
                                    : ((p >= j) ? T[p + j * n] : 0.0);
                s += a * b;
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
                const f64 d = fabs(A[i + j * lda] - R[i + j * n]);
                if (d > diff) diff = d;
                if (fabs(R[i + j * n]) > rmax) rmax = fabs(R[i + j * n]);
            } else if (A[i + j * lda] != SENTINEL) {
                untouched = 0;
            }
        }
    }
    const f64 ratio = (rmax > 0.0) ? diff / ((f64)n * rmax * DBL_EPSILON) : diff;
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
    static f64 T[NMAX * NMAX];
    const INT ns[] = {1, 2, 5, 63, 64, 65, 100, 129};
    const char* uplos[] = {"U", "L"};
    uint64_t rng[4];
    INT nfail = 0;

    rng_seed(rng, 20261205);
    for (size_t in = 0; in < sizeof(ns) / sizeof(ns[0]); in++) {
        const INT n = ns[in];
        for (INT i = 0; i < n * n; i++) {
            T[i] = rng_uniform_symmetric(rng);
        }
        for (INT iu = 0; iu < 2; iu++) {
            nfail += check("DLAUUM", uplos[iu], n, T, dlauum);
            nfail += check("DLAUUM_BLOCKED", uplos[iu], n, T, dlauum_blocked);
            nfail += check("DLAUUM_RECURSIVE", uplos[iu], n, T, dlauum_recursive);
        }
    }
    assert_int_equal(nfail, 0);
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_variants),
    };
    (void)cmocka_run_group_tests_name("dlauum_variants", tests, NULL, NULL);
    return 0;
}
