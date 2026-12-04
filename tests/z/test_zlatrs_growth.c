/**
 * @file test_zlatrs_growth.c
 * @brief ZLATRS, ZLATPS and ZLATBS on small systems whose solution must be scaled.
 *
 * Each system is solved with the dense, packed and band routine for
 * every TRANS. The solution and SCALE must be finite and the residual
 * of ZTRT03, ZTPT03 or ZTBT03 must be below THRESH.
 *
 * - An upper bidiagonal matrix with off-diagonal entries of
 *   overflow/1e18, whose unscaled solution overflows. ZLATBS used to
 *   return an infinite entry here.
 * - A 2 by 2 upper triangular matrix with a subnormal pivot. ZLATRS
 *   and ZLATPS used to return NaN here.
 */

#include "test_harness.h"
#include "verify.h"
#include "semicolon_cblas.h"

#define THRESH 30.0
#define NMAX   3

static INT solve_all(const INT n, const c128* A, const c128* b)
{
    const char* transs[] = {"N", "T", "C"};
    const char* rnames[] = {"ZLATRS", "ZLATPS", "ZLATBS"};
    const INT kd = 1;
    const INT ldab = kd + 1;
    c128 AP[NMAX * (NMAX + 1) / 2];
    c128 AB[(NMAX + 1) * NMAX];
    c128 x[NMAX], work[NMAX];
    f64 cnorm[NMAX];
    f64 scale, resid;
    INT info;
    INT nfail = 0;

    for (INT j = 0; j < n; j++) {
        for (INT i = 0; i <= j; i++) {
            AP[i + j * (j + 1) / 2] = A[i + j * n];
        }
        for (INT i = 0; i < ldab; i++) {
            AB[i + j * ldab] = CMPLX(0.0, 0.0);
        }
        for (INT i = (j - kd > 0) ? j - kd : 0; i <= j; i++) {
            AB[kd + i - j + j * ldab] = A[i + j * n];
        }
    }

    for (INT it = 0; it < (INT)(sizeof(transs) / sizeof(transs[0])); it++) {
        const char* trans = transs[it];
        for (INT ir = 0; ir < 3; ir++) {
            cblas_zcopy(n, b, 1, x, 1);
            if (ir == 0) {
                zlatrs("U", trans, "N", "N", n, A, n, x, &scale, cnorm, &info);
                ztrt03("U", trans, "N", n, 1, A, n, scale, cnorm, 1.0,
                       x, n, b, n, work, &resid);
            } else if (ir == 1) {
                zlatps("U", trans, "N", "N", n, AP, x, &scale, cnorm, &info);
                ztpt03("U", trans, "N", n, 1, AP, scale, cnorm, 1.0,
                       x, n, b, n, work, &resid);
            } else {
                zlatbs("U", trans, "N", "N", n, kd, AB, ldab, x, &scale,
                       cnorm, &info);
                ztbt03("U", trans, "N", n, kd, 1, AB, ldab, scale, cnorm, 1.0,
                       x, n, b, n, work, &resid);
            }
            INT finite = isfinite(scale) && scale > 0.0;
            for (INT i = 0; i < n; i++) {
                finite = finite && isfinite(creal(x[i])) && isfinite(cimag(x[i]));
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
    const f64 big = dlamch("O") / 1.0e18;
    c128 A[NMAX * NMAX] = {0};
    c128 b[NMAX];

    for (INT j = 0; j < n; j++) {
        A[j + j * n] = CMPLX(1.0, 0.0);
        if (j > 0) {
            A[j - 1 + j * n] = CMPLX(big, 0.0);
        }
        b[j] = CMPLX(1.0, 0.0);
    }
    assert_int_equal(solve_all(n, A, b), 0);
}

static void test_subnormal_pivot(void** state)
{
    (void)state;
    const INT n = 2;
    const f64 sfmin = dlamch("S");
    c128 A[NMAX * NMAX] = {0};
    c128 b[NMAX];

    A[0] = CMPLX(1.0, 0.0);
    A[0 + 1 * n] = CMPLX(0.5, 0.0);
    A[1 + 1 * n] = CMPLX(sfmin * 1.0e-2, 0.0);
    b[0] = CMPLX(sfmin * 1.0e8, 0.0);
    b[1] = CMPLX(sfmin * 1.0e8, 0.0);
    assert_int_equal(solve_all(n, A, b), 0);
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_large_offdiag),
        cmocka_unit_test(test_subnormal_pivot),
    };
    (void)cmocka_run_group_tests_name("zlatrs_growth", tests, NULL, NULL);
    return 0;
}
