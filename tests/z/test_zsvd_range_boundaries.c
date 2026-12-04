/**
 * @file test_zsvd_range_boundaries.c
 * @brief Check RANGE='V' endpoint selection for the complex*16 dense SVDs.
 *
 * Port of TESTING/EIG/test_zsvd_range_boundaries.f90 (upstream issue 1492),
 * without the ZGESVDMR3 cases, which are not ported. The documented interval
 * is [VL,VU).
 */

#include "test_harness.h"
#include "verify.h"
#include <math.h>

#define LWORK 1000

static void test_range_boundaries(void** state)
{
    (void)state;
    const f64 canary = 12345.0;
    c128 a[2 * 2], u[2 * 2], vt[2 * 2], work[LWORK], original;
    f64 s_guard[4], rwork[LWORK], vl, vu, tol;
    INT iwork[LWORK], n, ns, info, expected_ns;
    INT failures = 0;
    const char* jobz;

    tol = 100.0 * dlamch("P");
    for (INT icase = 1; icase <= 4; icase++) {
        for (INT i = 0; i < 4; i++) {
            a[i] = CMPLX(0.0, 0.0);
            u[i] = CMPLX(0.0, 0.0);
            vt[i] = CMPLX(0.0, 0.0);
            s_guard[i] = canary;
        }
        n = 1;
        expected_ns = 1;
        vl = 2.0;
        vu = 3.0;
        jobz = "N";
        original = CMPLX(0.0, 2.0);
        a[0] = original;

        if (icase == 2) {
            /* The upper endpoint is excluded. */
            vl = 1.0;
            vu = 2.0;
            expected_ns = 0;
        } else if (icase == 3) {
            /* Zero is included when VL is zero. */
            n = 2;
            vl = 0.0;
            vu = 1.0;
            expected_ns = 1;
            a[0] = CMPLX(0.0, 0.0);
            a[1 + 1 * 2] = CMPLX(2.0, 0.0);
        } else if (icase == 4) {
            /* The 1x1 complex singular vectors reconstruct the input. */
            jobz = "V";
        }

        zgesvdx(jobz, jobz, "V", n, n, a, 2, vl, vu, 0, n - 1, &ns,
                &s_guard[1], u, 2, vt, 2, work, LWORK, rwork, iwork, &info);

        if (info != 0 || ns != expected_ns) {
            print_message("ZGESVDX case=%d INFO=%d NS=%d expected NS=%d\n",
                          (int)icase, (int)info, (int)ns, (int)expected_ns);
            failures = failures + 1;
        }
        INT guard_ok = (s_guard[0] == canary);
        for (INT i = n + 1; i < 4; i++) {
            if (s_guard[i] != canary) guard_ok = 0;
        }
        if (!guard_ok) {
            print_message("ZGESVDX wrote beyond S, case=%d\n", (int)icase);
            failures = failures + 1;
        }
        if (info != 0 || ns != expected_ns) continue;
        if (icase == 3) {
            if (fabs(s_guard[1]) > tol) {
                print_message("ZGESVDX wrong zero-range values\n");
                failures = failures + 1;
            }
        } else if (ns == 1) {
            if (fabs(s_guard[1] - 2.0) > tol) {
                print_message("ZGESVDX wrong endpoint value, case=%d\n", (int)icase);
                failures = failures + 1;
            }
        }
        if (icase == 4 && ns == 1) {
            if (cabs(u[0] * CMPLX(s_guard[1], 0.0) * vt[0] - original) > tol ||
                fabs(cabs(u[0]) - 1.0) > tol ||
                fabs(cabs(vt[0]) - 1.0) > tol) {
                print_message("ZGESVDX wrong 1x1 vectors\n");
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
    (void)cmocka_run_group_tests_name("zsvd_range_boundaries", tests, NULL, NULL);
    return 0;
}
