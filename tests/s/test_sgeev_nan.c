/**
 * @file test_sgeev_nan.c
 * @brief SGEEV regression test for a matrix that contains a NaN or an infinity.
 *
 * SGEEV must reject the matrix with INFO = -4, without calling XERBLA,
 * instead of passing it on to SGEBAL.
 */

#include "test_harness.h"
#include "verify.h"
#include <math.h>
#include <string.h>

#define NMAX 3
#define LW (4 * NMAX)

static void run_case(const f32 bad)
{
    f32 A[NMAX * NMAX], wr[NMAX], wi[NMAX], VL[NMAX * NMAX], VR[NMAX * NMAX];
    f32 work[LW];
    INT info, lerr;

    for (INT j = 0; j < NMAX; j++) {
        for (INT i = 0; i < NMAX; i++) {
            A[i + j * NMAX] = (i == j) ? 2.0f : 1.0f;
        }
    }
    A[1 + 1 * NMAX] = bad;

    strcpy(xerbla_srnamt, "SGEEV");
    xerbla_infot = 0;
    xerbla_lerr = 0;
    xerbla_ok = 1;
    sgeev("V", "V", NMAX, A, NMAX, wr, wi, VL, NMAX, VR, NMAX, work, LW, &info);
    lerr = xerbla_lerr;
    xerbla_srnamt[0] = '\0';
    xerbla_lerr = 0;
    xerbla_ok = 1;

    assert_int_equal(info, -4);
    assert_false(lerr);
}

static void test_nan(void** state)
{
    (void)state;
    run_case((f32)NAN);
}

static void test_inf(void** state)
{
    (void)state;
    run_case((f32)INFINITY);
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_nan),
        cmocka_unit_test(test_inf),
    };
    (void)cmocka_run_group_tests_name("sgeev_nan", tests, NULL, NULL);
    return 0;
}
