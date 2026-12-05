/**
 * @file test_zheevr_isuppz.c
 * @brief ZHEEVR: the support ISUPPZ is 0-based on every path, including N = 1.
 *
 * For each eigenvector j the support isuppz[2*j] .. isuppz[2*j+1] must lie
 * in 0 .. n-1 and Z must be zero outside it. A diagonal matrix keeps the
 * reduction to tridiagonal form trivial, so its supports are those of the
 * columns of Z.
 *
 * - N = 1 with RANGE = 'A', 'V' and 'I' (the quick return).
 * - N = 3, diagonal, with RANGE = 'A' and with RANGE = 'I' covering the
 *   whole spectrum (the ZSTEMR path).
 */

#include "test_harness.h"

#define NMAX 3

static INT check_support(const INT n, const INT m, const c128* Z,
                         const INT ldz, const INT* isuppz)
{
    INT nfail = 0;

    for (INT j = 0; j < m; j++) {
        const INT lo = isuppz[2 * j];
        const INT hi = isuppz[2 * j + 1];
        if (lo < 0 || hi > n - 1 || lo > hi) {
            print_message("N = %d, column %d: ISUPPZ = (%d, %d) outside 0..%d\n",
                          (int)n, (int)j, (int)lo, (int)hi, (int)(n - 1));
            nfail++;
            continue;
        }
        for (INT i = 0; i < n; i++) {
            if ((i < lo || i > hi) && Z[i + j * ldz] != 0.0) {
                print_message("N = %d, column %d: Z(%d) is nonzero outside "
                              "ISUPPZ = (%d, %d)\n", (int)n, (int)j, (int)i,
                              (int)lo, (int)hi);
                nfail++;
            }
        }
    }
    return nfail;
}

static INT run(const char* range, const INT n, const c128* Ain, const f64 vl,
               const f64 vu, const INT il, const INT iu, const INT mexp)
{
    c128 A[NMAX * NMAX], Z[NMAX * NMAX];
    c128 work[2 * NMAX];
    f64 W[NMAX], rwork[24 * NMAX];
    INT iwork[10 * NMAX], isuppz[2 * NMAX];
    INT m = -1, info;

    for (INT i = 0; i < n * n; i++) {
        A[i] = Ain[i];
    }
    for (INT i = 0; i < 2 * NMAX; i++) {
        isuppz[i] = -7;
    }
    zheevr("V", range, "L", n, A, n, vl, vu, il, iu, 0.0, &m, W, Z, n,
           isuppz, work, 2 * n, rwork, 24 * n, iwork, 10 * n, &info);
    if (info != 0 || m != mexp) {
        print_message("RANGE = %s, N = %d: INFO = %d, M = %d (expected 0, %d)\n",
                      range, (int)n, (int)info, (int)m, (int)mexp);
        return 1;
    }
    return check_support(n, m, Z, n, isuppz);
}

static void test_n1(void** state)
{
    (void)state;
    const c128 A[1] = {2.5};
    INT nfail = 0;

    nfail += run("A", 1, A, 0.0, 0.0, 0, 0, 1);
    nfail += run("V", 1, A, 0.0, 5.0, 0, 0, 1);
    nfail += run("I", 1, A, 0.0, 0.0, 0, 0, 1);
    assert_int_equal(nfail, 0);
}

static void test_diagonal(void** state)
{
    (void)state;
    const c128 A[NMAX * NMAX] = {3.0, 0.0, 0.0,
                                 0.0, 1.0, 0.0,
                                 0.0, 0.0, 2.0};
    INT nfail = 0;

    nfail += run("A", NMAX, A, 0.0, 0.0, 0, 0, NMAX);
    nfail += run("I", NMAX, A, 0.0, 0.0, 0, NMAX - 1, NMAX);
    assert_int_equal(nfail, 0);
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_n1),
        cmocka_unit_test(test_diagonal),
    };
    (void)cmocka_run_group_tests_name("zheevr_isuppz", tests, NULL, NULL);
    return 0;
}
