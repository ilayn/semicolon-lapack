/**
 * @file test_clatrs_growth.c
 * @brief CLATRS, CLATPS and CLATBS on small systems whose solution must be scaled.
 *
 * Each system is solved with the dense, packed and band routine for
 * every TRANS. The solution and SCALE must be finite and the residual
 * of CTRT03, CTPT03 or CTBT03 must be below THRESH.
 *
 * - An upper bidiagonal matrix with off-diagonal entries of
 *   overflow/1e18, whose unscaled solution overflows. CLATBS used to
 *   return an infinite entry here.
 * - A 2 by 2 upper triangular matrix with a subnormal pivot. CLATRS
 *   and CLATPS used to return NaN here.
 */

#include "test_harness.h"
#include "verify.h"
#include "semicolon_cblas.h"

#define THRESH 30.0f
#define NMAX   3

static INT solve_all(const INT n, const c64* A, const c64* b)
{
    const char* transs[] = {"N", "T", "C"};
    const char* rnames[] = {"CLATRS", "CLATPS", "CLATBS"};
    const INT kd = 1;
    const INT ldab = kd + 1;
    c64 AP[NMAX * (NMAX + 1) / 2];
    c64 AB[(NMAX + 1) * NMAX];
    c64 x[NMAX], work[NMAX];
    f32 cnorm[NMAX];
    f32 scale, resid;
    INT info;
    INT nfail = 0;

    for (INT j = 0; j < n; j++) {
        for (INT i = 0; i <= j; i++) {
            AP[i + j * (j + 1) / 2] = A[i + j * n];
        }
        for (INT i = 0; i < ldab; i++) {
            AB[i + j * ldab] = CMPLXF(0.0f, 0.0f);
        }
        for (INT i = (j - kd > 0) ? j - kd : 0; i <= j; i++) {
            AB[kd + i - j + j * ldab] = A[i + j * n];
        }
    }

    for (INT it = 0; it < (INT)(sizeof(transs) / sizeof(transs[0])); it++) {
        const char* trans = transs[it];
        for (INT ir = 0; ir < 3; ir++) {
            cblas_ccopy(n, b, 1, x, 1);
            if (ir == 0) {
                clatrs("U", trans, "N", "N", n, A, n, x, &scale, cnorm, &info);
                ctrt03("U", trans, "N", n, 1, A, n, scale, cnorm, 1.0f,
                       x, n, b, n, work, &resid);
            } else if (ir == 1) {
                clatps("U", trans, "N", "N", n, AP, x, &scale, cnorm, &info);
                ctpt03("U", trans, "N", n, 1, AP, scale, cnorm, 1.0f,
                       x, n, b, n, work, &resid);
            } else {
                clatbs("U", trans, "N", "N", n, kd, AB, ldab, x, &scale,
                       cnorm, &info);
                ctbt03("U", trans, "N", n, kd, 1, AB, ldab, scale, cnorm, 1.0f,
                       x, n, b, n, work, &resid);
            }
            INT finite = isfinite(scale) && scale > 0.0f;
            for (INT i = 0; i < n; i++) {
                finite = finite && isfinite(crealf(x[i])) && isfinite(cimagf(x[i]));
            }
            if (info != 0 || !finite || !(resid < THRESH)) {
                print_message("%s( TRANS = %s ), N = %d: INFO = %d,"
                              " SCALE = %.3e, finite = %d, ratio = %.3e\n",
                              rnames[ir], trans, (int)n, (int)info,
                              (double)scale, (int)finite, (double)resid);
                nfail++;
            }
        }
    }
    return nfail;
}

static void test_large_offdiag(void** state)
{
    (void)state;
    const INT n = 3;
    const f32 big = slamch("O") / 1.0e18f;
    c64 A[NMAX * NMAX] = {0};
    c64 b[NMAX];

    for (INT j = 0; j < n; j++) {
        A[j + j * n] = CMPLXF(1.0f, 0.0f);
        if (j > 0) {
            A[j - 1 + j * n] = CMPLXF(big, 0.0f);
        }
        b[j] = CMPLXF(1.0f, 0.0f);
    }
    assert_int_equal(solve_all(n, A, b), 0);
}

static void test_subnormal_pivot(void** state)
{
    (void)state;
    const INT n = 2;
    const f32 sfmin = slamch("S");
    c64 A[NMAX * NMAX] = {0};
    c64 b[NMAX];

    A[0] = CMPLXF(1.0f, 0.0f);
    A[0 + 1 * n] = CMPLXF(0.5f, 0.0f);
    A[1 + 1 * n] = CMPLXF(sfmin * 1.0e-2f, 0.0f);
    b[0] = CMPLXF(sfmin * 1.0e8f, 0.0f);
    b[1] = CMPLXF(sfmin * 1.0e8f, 0.0f);
    assert_int_equal(solve_all(n, A, b), 0);
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_large_offdiag),
        cmocka_unit_test(test_subnormal_pivot),
    };
    (void)cmocka_run_group_tests_name("clatrs_growth", tests, NULL, NULL);
    return 0;
}
