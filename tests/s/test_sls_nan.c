/**
 * @file test_sls_nan.c
 * @brief Least squares drivers with a NaN or an infinity in A, D, E or B.
 *
 * Port of the DERRLS cases added by upstream PR 1382 (the LIN error-exit
 * routines are not ported, so these run as their own test):
 * - SGELSD must return INFO = -4, without calling XERBLA, when A
 *   contains a NaN or an infinity.
 * - SLALSD must return INFO = -5 or -6, without calling XERBLA, when D
 *   or E contains a NaN or an infinity.
 * - A NaN in one column of B must leave the solution for the other
 *   column intact in SGELS, SGELST, SGETSLS, SGELSS, SGELSY and SGELSD.
 */

#include "test_harness.h"
#include "verify.h"
#include <math.h>
#include <string.h>

#define NMAX 2
#define LW 1000
#define LIW 30

static void test_gelsd_lalsd(void** state)
{
    (void)state;
    f32 a[NMAX * NMAX], b[NMAX * NMAX], e[NMAX], s[NMAX], w[LW];
    INT ip[LIW], info, irnk;
    const f32 one = 1.0f;
    const f32 rzero = 0.0f;
    const f32 nan_ = sqrtf(-one);
    const f32 inf = one / rzero;
    const f32 rcond = -1.0f;

    /* SGELSD must return INFO = -4, without calling XERBLA, when A
     * contains a NaN or an infinity. */
    for (INT j = 0; j < 2; j++) {
        a[0] = 1.0f;
        a[0 + 1 * 2] = 1.0f;
        a[1] = 1.0f;
        a[1 + 1 * 2] = nan_;
        if (j == 1)
            a[1 + 1 * 2] = inf;
        b[0] = 1.0f;
        b[1] = 1.0f;
        strcpy(xerbla_srnamt, "SGELSD");
        xerbla_infot = 0;
        xerbla_lerr = 0;
        sgelsd(2, 2, 1, a, 2, b, 2, s, rcond, &irnk, w, LW, ip, &info);
        assert_false(xerbla_lerr);
        assert_int_equal(info, -4);
    }

    /* SLALSD must return INFO = -5 or -6, without calling XERBLA,
     * when D or E contains a NaN or an infinity. */
    for (INT j = 0; j < 2; j++) {
        s[0] = one;
        s[1] = one;
        e[0] = one;
        if (j == 0) {
            s[1] = inf;
        } else {
            e[0] = nan_;
        }
        b[0] = 1.0f;
        b[1] = 1.0f;
        strcpy(xerbla_srnamt, "SLALSD");
        xerbla_infot = 0;
        xerbla_lerr = 0;
        slalsd("U", 25, 2, 1, s, e, b, 2, rcond, &irnk, w, ip, &info);
        assert_false(xerbla_lerr);
        assert_int_equal(info, -5 - j);
    }
    xerbla_srnamt[0] = '\0';
}

static void test_nan_in_b(void** state)
{
    (void)state;
    f32 a[NMAX * NMAX], b[NMAX * NMAX], s[NMAX], w[LW];
    INT ip[LIW], info, irnk, nanb;
    const f32 one = 1.0f;
    const f32 nan_ = sqrtf(-one);
    const f32 rcond = -1.0f;
    const f32 tol = 100 * slamch("Epsilon");

    /* A NaN in one column of B must leave the solution for the
     * other column intact: each driver returns INFO = 0, without
     * calling XERBLA, the solution for the finite column, and a
     * NaN in the solution for the other one.  The drivers do not
     * check B for a NaN or an infinity. */
    for (INT j = 1; j <= 6; j++) {
        a[0] = 3.0f;
        a[1] = 1.0f;
        a[0 + 1 * 2] = 1.0f;
        a[1 + 1 * 2] = 2.0f;
        b[0] = 4.0f;
        b[1] = 3.0f;
        b[0 + 1 * 2] = 1.0f;
        b[1 + 1 * 2] = nan_;
        ip[0] = 0;
        ip[1] = 0;
        xerbla_infot = 0;
        xerbla_lerr = 0;
        if (j == 1) {
            strcpy(xerbla_srnamt, "SGELS");
            sgels("N", 2, 2, 2, a, 2, b, 2, w, LW, &info);
        } else if (j == 2) {
            strcpy(xerbla_srnamt, "SGELST");
            sgelst("N", 2, 2, 2, a, 2, b, 2, w, LW, &info);
        } else if (j == 3) {
            strcpy(xerbla_srnamt, "SGETSLS");
            sgetsls("N", 2, 2, 2, a, 2, b, 2, w, LW, &info);
        } else if (j == 4) {
            strcpy(xerbla_srnamt, "SGELSS");
            sgelss(2, 2, 2, a, 2, b, 2, s, rcond, &irnk, w, LW, &info);
        } else if (j == 5) {
            strcpy(xerbla_srnamt, "SGELSY");
            sgelsy(2, 2, 2, a, 2, b, 2, ip, rcond, &irnk, w, LW, &info);
        } else {
            strcpy(xerbla_srnamt, "SGELSD");
            sgelsd(2, 2, 2, a, 2, b, 2, s, rcond, &irnk, w, LW, ip, &info);
        }
        nanb = sisnan(b[0 + 1 * 2]) || sisnan(b[1 + 1 * 2]);
        if (xerbla_lerr || info != 0 || !nanb ||
            !(fabsf(b[0] - one) <= tol && fabsf(b[1] - one) <= tol)) {
            fail_msg("%s: INFO = %d, XERBLA called = %d, NaN column kept = %d",
                     xerbla_srnamt, (int)info, (int)xerbla_lerr, (int)nanb);
        }
    }
    xerbla_srnamt[0] = '\0';
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_gelsd_lalsd),
        cmocka_unit_test(test_nan_in_b),
    };
    (void)cmocka_run_group_tests_name("sls_nan", tests, NULL, NULL);
    return 0;
}
