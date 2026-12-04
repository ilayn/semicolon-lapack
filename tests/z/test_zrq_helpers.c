/**
 * @file test_zrq_helpers.c
 * @brief Regression tests for the RQ solve and residual test helpers.
 *
 * Port of LAPACK's TESTING/LIN/ztest_rq_helpers.f90.
 */

#include "test_harness.h"
#include "verify.h"

static void set_x(c128* x)
{
    for (INT i = 0; i < 6; i++) x[i] = CMPLX(0.0, 0.0);
    x[1 + 0 * 3] = CMPLX(1.0, 0.0);
    x[2 + 0 * 3] = CMPLX(-0.95, 0.95);
    x[1 + 1 * 3] = CMPLX(2.0, 0.0);
    x[2 + 1 * 3] = CMPLX(0.5, 0.0);
}

static void check_solution(const c128* b, const c128* x, const char* label)
{
    for (INT i = 0; i < 6; i++) {
        if (!(cabs(b[i] - x[i]) <= 8.0 * DBL_EPSILON)) {
            fail_msg("%s: |b - x| = %.6e at entry %lld", label,
                     (double)cabs(b[i] - x[i]), (long long)i);
        }
    }
}

/*
 * R has both ends of the normal range in one right-hand side.
 * Uniform scaling of B would lose the first solution component.
 */
static void test_gerqs_range(void** state)
{
    (void)state;
    c128 a[2 * 3], b[3 * 2], x[3 * 2], tau[2], work[128];
    INT info;
    f64 large = 0.75 * DBL_MAX;
    f64 smallnum = DBL_MIN;

    for (INT i = 0; i < 6; i++) a[i] = CMPLX(0.0, 0.0);
    a[0 + 1 * 2] = CMPLX(smallnum, 0.0);
    a[1 + 2 * 2] = CMPLX(large, 0.0);
    tau[0] = CMPLX(0.0, 0.0);
    tau[1] = CMPLX(0.0, 0.0);
    for (INT i = 0; i < 6; i++) b[i] = CMPLX(0.0, 0.0);
    b[1 + 0 * 3] = CMPLX(smallnum, 0.0);
    b[2 + 0 * 3] = CMPLX(-0.95 * large, 0.95 * large);
    b[1 + 1 * 3] = CMPLX(2.0 * smallnum, 0.0);
    b[2 + 1 * 3] = CMPLX(0.5 * large, 0.0);
    set_x(x);
    zgerqs(2, 3, 2, a, 2, tau, b, 3, work, 128, &info);
    assert_info_success(info);
    check_solution(b, x, "range ends");
}

/*
 * Check ordinary magnitudes as well.
 */
static void test_gerqs_ordinary(void** state)
{
    (void)state;
    c128 a[2 * 3], b[3 * 2], x[3 * 2], tau[2], work[128];
    INT info;

    for (INT i = 0; i < 6; i++) a[i] = CMPLX(0.0, 0.0);
    a[0 + 1 * 2] = CMPLX(2.0, 0.0);
    a[1 + 2 * 2] = CMPLX(4.0, 0.0);
    tau[0] = CMPLX(0.0, 0.0);
    tau[1] = CMPLX(0.0, 0.0);
    set_x(x);
    for (INT i = 0; i < 6; i++) b[i] = CMPLX(0.0, 0.0);
    for (INT j = 0; j < 2; j++) {
        b[1 + j * 3] = 2.0 * x[1 + j * 3];
        b[2 + j * 3] = 4.0 * x[2 + j * 3];
    }
    zgerqs(2, 3, 2, a, 2, tau, b, 3, work, 128, &info);
    assert_info_success(info);
    check_solution(b, x, "ordinary");
}

static void test_get02_nonfinite(void** state)
{
    (void)state;
    static const char* trans[3] = {"N", "T", "C"};
    const f64 bad[2] = {(f64)NAN, (f64)INFINITY};
    c128 a[2 * 3], x[3 * 2], b[3 * 2];
    f64 rwork[3], resid;

    for (INT k = 0; k < 3; k++) {
        for (INT j = 0; j < 3; j++) {
            for (INT i = 0; i < 2; i++) {
                for (INT l = 0; l < 6; l++) a[l] = CMPLX(1.0, 0.0);
                for (INT l = 0; l < 6; l++) x[l] = CMPLX(1.0, 0.0);
                for (INT l = 0; l < 6; l++) b[l] = CMPLX(1.0, 0.0);
                if (j == 0) a[0] = CMPLX(bad[i], 0.0);
                if (j == 1) x[0] = CMPLX(bad[i], 0.0);
                if (j == 2) b[0] = CMPLX(bad[i], 0.0);
                zget02(trans[k], 1, 1, 1, a, 2, x, 3, b, 3, rwork, &resid);
                if (!(resid > 30.0)) {
                    fail_msg("trans=%s, %s(1,1) = %s: RESID = %.6e, expected > 30",
                             trans[k], (j == 0) ? "A" : (j == 1) ? "X" : "B",
                             (i == 0) ? "NaN" : "+Inf", (double)resid);
                }
            }
        }
        for (INT l = 0; l < 6; l++) a[l] = CMPLX(1.0, 0.0);
        for (INT l = 0; l < 6; l++) x[l] = CMPLX(1.0, 0.0);
        for (INT l = 0; l < 6; l++) b[l] = CMPLX(1.0, 0.0);
        zget02(trans[k], 1, 1, 1, a, 2, x, 3, b, 3, rwork, &resid);
        if (resid != 0.0) {
            fail_msg("trans=%s, all ones: RESID = %.6e, expected 0",
                     trans[k], (double)resid);
        }
    }
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_gerqs_range),
        cmocka_unit_test(test_gerqs_ordinary),
        cmocka_unit_test(test_get02_nonfinite),
    };
    (void)cmocka_run_group_tests_name("zrq_helpers", tests, NULL, NULL);
    return 0;
}
