/**
 * @file test_csvd_range_boundaries.c
 * @brief Check RANGE='V' endpoint selection for the complex dense SVDs.
 *
 * Port of TESTING/EIG/test_csvd_range_boundaries.f90 (upstream issue 1492),
 * without the CGESVDMR3 cases, which are not ported. The documented interval
 * is [VL,VU).
 */

#include "test_harness.h"
#include "verify.h"
#include <math.h>

#define LWORK 1000

static void test_range_boundaries(void** state)
{
    (void)state;
    const f32 canary = 12345.0f;
    c64 a[2 * 2], u[2 * 2], vt[2 * 2], work[LWORK], original;
    f32 s_guard[4], rwork[LWORK], vl, vu, tol;
    INT iwork[LWORK], n, ns, info, expected_ns;
    INT failures = 0;
    const char* jobz;

    tol = 100.0f * slamch("P");
    for (INT icase = 1; icase <= 4; icase++) {
        for (INT i = 0; i < 4; i++) {
            a[i] = CMPLXF(0.0f, 0.0f);
            u[i] = CMPLXF(0.0f, 0.0f);
            vt[i] = CMPLXF(0.0f, 0.0f);
            s_guard[i] = canary;
        }
        n = 1;
        expected_ns = 1;
        vl = 2.0f;
        vu = 3.0f;
        jobz = "N";
        original = CMPLXF(0.0f, 2.0f);
        a[0] = original;

        if (icase == 2) {
            /* The upper endpoint is excluded. */
            vl = 1.0f;
            vu = 2.0f;
            expected_ns = 0;
        } else if (icase == 3) {
            /* Zero is included when VL is zero. */
            n = 2;
            vl = 0.0f;
            vu = 1.0f;
            expected_ns = 1;
            a[0] = CMPLXF(0.0f, 0.0f);
            a[1 + 1 * 2] = CMPLXF(2.0f, 0.0f);
        } else if (icase == 4) {
            /* The 1x1 complex singular vectors reconstruct the input. */
            jobz = "V";
        }

        cgesvdx(jobz, jobz, "V", n, n, a, 2, vl, vu, 0, n - 1, &ns,
                &s_guard[1], u, 2, vt, 2, work, LWORK, rwork, iwork, &info);

        if (info != 0 || ns != expected_ns) {
            print_message("CGESVDX case=%d INFO=%d NS=%d expected NS=%d\n",
                          (int)icase, (int)info, (int)ns, (int)expected_ns);
            failures = failures + 1;
        }
        INT guard_ok = (s_guard[0] == canary);
        for (INT i = n + 1; i < 4; i++) {
            if (s_guard[i] != canary) guard_ok = 0;
        }
        if (!guard_ok) {
            print_message("CGESVDX wrote beyond S, case=%d\n", (int)icase);
            failures = failures + 1;
        }
        if (info != 0 || ns != expected_ns) continue;
        if (icase == 3) {
            if (fabsf(s_guard[1]) > tol) {
                print_message("CGESVDX wrong zero-range values\n");
                failures = failures + 1;
            }
        } else if (ns == 1) {
            if (fabsf(s_guard[1] - 2.0f) > tol) {
                print_message("CGESVDX wrong endpoint value, case=%d\n", (int)icase);
                failures = failures + 1;
            }
        }
        if (icase == 4 && ns == 1) {
            if (cabsf(u[0] * CMPLXF(s_guard[1], 0.0f) * vt[0] - original) > tol ||
                fabsf(cabsf(u[0]) - 1.0f) > tol ||
                fabsf(cabsf(vt[0]) - 1.0f) > tol) {
                print_message("CGESVDX wrong 1x1 vectors\n");
                failures = failures + 1;
            }
        }
    }
    assert_int_equal(failures, 0);
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_range_boundaries),
    };
    (void)cmocka_run_group_tests_name("csvd_range_boundaries", tests, NULL, NULL);
    return 0;
}
