/**
 * @file test_crq_helpers.c
 * @brief Regression tests for the RQ solve and residual test helpers.
 *
 * Port of LAPACK's TESTING/LIN/ztest_rq_helpers.f90.
 */

#include "test_harness.h"
#include "verify.h"

static void set_x(c64* x)
{
    for (INT i = 0; i < 6; i++) x[i] = CMPLXF(0.0f, 0.0f);
    x[1 + 0 * 3] = CMPLXF(1.0f, 0.0f);
    x[2 + 0 * 3] = CMPLXF(-0.95f, 0.95f);
    x[1 + 1 * 3] = CMPLXF(2.0f, 0.0f);
    x[2 + 1 * 3] = CMPLXF(0.5f, 0.0f);
}

static void check_solution(const c64* b, const c64* x, const char* label)
{
    for (INT i = 0; i < 6; i++) {
        if (!(cabsf(b[i] - x[i]) <= 8.0f * FLT_EPSILON)) {
            fail_msg("%s: |b - x| = %.6e at entry %lld", label,
                     (double)cabsf(b[i] - x[i]), (long long)i);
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
    c64 a[2 * 3], b[3 * 2], x[3 * 2], tau[2], work[128];
    INT info;
    f32 large = 0.75f * FLT_MAX;
    f32 smallnum = FLT_MIN;

    for (INT i = 0; i < 6; i++) a[i] = CMPLXF(0.0f, 0.0f);
    a[0 + 1 * 2] = CMPLXF(smallnum, 0.0f);
    a[1 + 2 * 2] = CMPLXF(large, 0.0f);
    tau[0] = CMPLXF(0.0f, 0.0f);
    tau[1] = CMPLXF(0.0f, 0.0f);
    for (INT i = 0; i < 6; i++) b[i] = CMPLXF(0.0f, 0.0f);
    b[1 + 0 * 3] = CMPLXF(smallnum, 0.0f);
    b[2 + 0 * 3] = CMPLXF(-0.95f * large, 0.95f * large);
    b[1 + 1 * 3] = CMPLXF(2.0f * smallnum, 0.0f);
    b[2 + 1 * 3] = CMPLXF(0.5f * large, 0.0f);
    set_x(x);
    cgerqs(2, 3, 2, a, 2, tau, b, 3, work, 128, &info);
    assert_info_success(info);
    check_solution(b, x, "range ends");
}

/*
 * Check ordinary magnitudes as well.
 */
static void test_gerqs_ordinary(void** state)
{
    (void)state;
    c64 a[2 * 3], b[3 * 2], x[3 * 2], tau[2], work[128];
    INT info;

    for (INT i = 0; i < 6; i++) a[i] = CMPLXF(0.0f, 0.0f);
    a[0 + 1 * 2] = CMPLXF(2.0f, 0.0f);
    a[1 + 2 * 2] = CMPLXF(4.0f, 0.0f);
    tau[0] = CMPLXF(0.0f, 0.0f);
    tau[1] = CMPLXF(0.0f, 0.0f);
    set_x(x);
    for (INT i = 0; i < 6; i++) b[i] = CMPLXF(0.0f, 0.0f);
    for (INT j = 0; j < 2; j++) {
        b[1 + j * 3] = 2.0f * x[1 + j * 3];
        b[2 + j * 3] = 4.0f * x[2 + j * 3];
    }
    cgerqs(2, 3, 2, a, 2, tau, b, 3, work, 128, &info);
    assert_info_success(info);
    check_solution(b, x, "ordinary");
}

static void test_get02_nonfinite(void** state)
{
    (void)state;
    static const char* trans[3] = {"N", "T", "C"};
    const f32 bad[2] = {(f32)NAN, (f32)INFINITY};
    c64 a[2 * 3], x[3 * 2], b[3 * 2];
    f32 rwork[3], resid;

    for (INT k = 0; k < 3; k++) {
        for (INT j = 0; j < 3; j++) {
            for (INT i = 0; i < 2; i++) {
                for (INT l = 0; l < 6; l++) a[l] = CMPLXF(1.0f, 0.0f);
                for (INT l = 0; l < 6; l++) x[l] = CMPLXF(1.0f, 0.0f);
                for (INT l = 0; l < 6; l++) b[l] = CMPLXF(1.0f, 0.0f);
                if (j == 0) a[0] = CMPLXF(bad[i], 0.0f);
                if (j == 1) x[0] = CMPLXF(bad[i], 0.0f);
                if (j == 2) b[0] = CMPLXF(bad[i], 0.0f);
                cget02(trans[k], 1, 1, 1, a, 2, x, 3, b, 3, rwork, &resid);
                if (!(resid > 30.0f)) {
                    fail_msg("trans=%s, %s(1,1) = %s: RESID = %.6e, expected > 30",
                             trans[k], (j == 0) ? "A" : (j == 1) ? "X" : "B",
                             (i == 0) ? "NaN" : "+Inf", (double)resid);
                }
            }
        }
        for (INT l = 0; l < 6; l++) a[l] = CMPLXF(1.0f, 0.0f);
        for (INT l = 0; l < 6; l++) x[l] = CMPLXF(1.0f, 0.0f);
        for (INT l = 0; l < 6; l++) b[l] = CMPLXF(1.0f, 0.0f);
        cget02(trans[k], 1, 1, 1, a, 2, x, 3, b, 3, rwork, &resid);
        if (resid != 0.0f) {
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
    (void)cmocka_run_group_tests_name("crq_helpers", tests, NULL, NULL);
    return 0;
}
