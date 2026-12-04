/**
 * @file test_ssvd_range_boundaries.c
 * @brief Check RANGE='V' endpoint selection for the bidiagonal and dense SVDs.
 *
 * Port of TESTING/EIG/test_ssvd_range_boundaries.f90 (upstream issue 1492),
 * without the SBDSVDMR3/SGESVDMR3 cases, which are not ported. The documented
 * interval is [VL,VU). Dense drivers also reach bidiagonal order 1 for
 * one-row and one-column matrices.
 */

#include "test_harness.h"
#include "verify.h"
#include <math.h>

#define LWORK 1000

static void test_range_boundaries(void** state)
{
    (void)state;
    f32 diagonal[2], d[2], e[2], s[2], z[4 * 3];
    f32 a[3 * 3], u[3 * 3], vt[3 * 3], work[LWORK];
    f32 vl = 0.0f, vu = 0.0f, expected_s = 0.0f, tol;
    INT iwork[LWORK];
    INT m = 0, n = 0, k, ns, info, expected_ns = 0;
    INT failures = 0;
    const f32 eps = slamch("P");

    for (INT icase = 1; icase <= 3; icase++) {
        if (icase == 1) {
            /* The lower endpoint is included. */
            diagonal[0] = 2.0f;
            diagonal[1] = 4.0f;
            vl = 2.0f;
            vu = 3.0f;
            expected_ns = 1;
            expected_s = 2.0f;
        } else if (icase == 2) {
            /* The upper endpoint is excluded. */
            diagonal[0] = 2.0f;
            diagonal[1] = 4.0f;
            vl = 1.0f;
            vu = 2.0f;
            expected_ns = 0;
            expected_s = 0.0f;
        } else {
            /* Zero is included when VL is zero. */
            diagonal[0] = 0.0f;
            diagonal[1] = 2.0f;
            vl = 0.0f;
            vu = 1.0f;
            expected_ns = 1;
            expected_s = 0.0f;
        }

        for (INT ishape = 1; ishape <= 4; ishape++) {
            if (ishape == 1) {
                m = 1; n = 1;
            } else if (ishape == 2) {
                m = 2; n = 2;
            } else if (ishape == 3) {
                m = 3; n = 1;
            } else {
                m = 1; n = 3;
            }
            k = (m < n) ? m : n;
            INT first_routine = 1;
            if (ishape >= 3) first_routine = 3;
            for (INT iroutine = first_routine; iroutine <= 3; iroutine += 2) {
                const char* routine;
                d[0] = diagonal[0];
                d[1] = diagonal[1];
                e[0] = 0.0f;
                e[1] = 0.0f;
                for (INT i = 0; i < 9; i++) a[i] = 0.0f;
                a[0] = diagonal[0];
                if (ishape == 2) a[1 + 1 * 3] = diagonal[1];
                s[0] = -1.0f;
                s[1] = -1.0f;
                ns = -1;
                info = -1;

                if (iroutine == 1) {
                    routine = "SBDSVDX";
                    sbdsvdx("U", "N", "V", k, d, e, vl, vu, 0, k - 1, &ns, s,
                            z, 4, work, iwork, &info);
                } else {
                    routine = "SGESVDX";
                    sgesvdx("N", "N", "V", m, n, a, 3, vl, vu, 0, k - 1, &ns, s,
                            u, 3, vt, 3, work, LWORK, iwork, &info);
                }

                if (info != 0 || ns != expected_ns) {
                    print_message("%s case=%d m=%d n=%d INFO=%d NS=%d expected NS=%d\n",
                                  routine, (int)icase, (int)m, (int)n,
                                  (int)info, (int)ns, (int)expected_ns);
                    failures = failures + 1;
                } else if (ns > 0) {
                    tol = 10.0f * eps * ((1.0f > expected_s) ? 1.0f : expected_s);
                    if (!(fabsf(s[0] - expected_s) <= tol)) {
                        print_message("%s case=%d m=%d n=%d S(1)=%g expected=%g\n",
                                      routine, (int)icase, (int)m, (int)n,
                                      (double)s[0], (double)expected_s);
                        failures = failures + 1;
                    }
                }
            }
        }
    }
    assert_int_equal(failures, 0);
}

static void test_singleton_vectors(void** state)
{
    (void)state;
    f32 d[1], e[1], s[1], z[2 * 2];
    f32 w[LWORK], tol;
    INT iw[LWORK], ns, info;

    tol = 100.0f * slamch("P");
    d[0] = 2.0f;
    e[0] = 0.0f;
    for (INT i = 0; i < 4; i++) z[i] = 0.0f;
    sbdsvdx("U", "V", "V", 1, d, e, 2.0f, 3.0f, 0, 0, &ns, s, z, 2, w, iw, &info);
    assert_info_success(info);
    assert_int_equal(ns, 1);
    if (fabsf(s[0] - 2.0f) > tol) {
        fail_msg("Singleton singular value S(1)=%g", (double)s[0]);
    }
    if (fabsf(z[0] * z[1] - 1.0f) > tol) {
        fail_msg("Singleton vectors Z(1,1)*Z(2,1)=%g", (double)(z[0] * z[1]));
    }
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_range_boundaries),
        cmocka_unit_test(test_singleton_vectors),
    };
    (void)cmocka_run_group_tests_name("ssvd_range_boundaries", tests, NULL, NULL);
    return 0;
}
