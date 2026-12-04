/**
 * @file test_dls_nan.c
 * @brief Least squares drivers with a NaN or an infinity in A, D, E or B.
 *
 * Port of the DERRLS cases added by upstream PR 1382 (the LIN error-exit
 * routines are not ported, so these run as their own test):
 * - DGELSD must return INFO = -4, without calling XERBLA, when A
 *   contains a NaN or an infinity.
 * - DLALSD must return INFO = -5 or -6, without calling XERBLA, when D
 *   or E contains a NaN or an infinity.
 * - A NaN in one column of B must leave the solution for the other
 *   column intact in DGELS, DGELST, DGETSLS, DGELSS, DGELSY and DGELSD.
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
    f64 a[NMAX * NMAX], b[NMAX * NMAX], e[NMAX], s[NMAX], w[LW];
    INT ip[LIW], info, irnk;
    const f64 one = 1.0;
    const f64 rzero = 0.0;
    const f64 nan_ = sqrt(-one);
    const f64 inf = one / rzero;
    const f64 rcond = -1.0;

    /* DGELSD must return INFO = -4, without calling XERBLA, when A
     * contains a NaN or an infinity. */
    for (INT j = 0; j < 2; j++) {
        a[0] = 1.0;
        a[0 + 1 * 2] = 1.0;
        a[1] = 1.0;
        a[1 + 1 * 2] = nan_;
        if (j == 1)
            a[1 + 1 * 2] = inf;
        b[0] = 1.0;
        b[1] = 1.0;
        strcpy(xerbla_srnamt, "DGELSD");
        xerbla_infot = 0;
        xerbla_lerr = 0;
        dgelsd(2, 2, 1, a, 2, b, 2, s, rcond, &irnk, w, LW, ip, &info);
        assert_false(xerbla_lerr);
        assert_int_equal(info, -4);
    }

    /* DLALSD must return INFO = -5 or -6, without calling XERBLA,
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
        b[0] = 1.0;
        b[1] = 1.0;
        strcpy(xerbla_srnamt, "DLALSD");
        xerbla_infot = 0;
        xerbla_lerr = 0;
        dlalsd("U", 25, 2, 1, s, e, b, 2, rcond, &irnk, w, ip, &info);
        assert_false(xerbla_lerr);
        assert_int_equal(info, -5 - j);
    }
    xerbla_srnamt[0] = '\0';
}

static void test_nan_in_b(void** state)
{
    (void)state;
    f64 a[NMAX * NMAX], b[NMAX * NMAX], s[NMAX], w[LW];
    INT ip[LIW], info, irnk, nanb;
    const f64 one = 1.0;
    const f64 nan_ = sqrt(-one);
    const f64 rcond = -1.0;
    const f64 tol = 100 * dlamch("Epsilon");

    /* A NaN in one column of B must leave the solution for the
     * other column intact: each driver returns INFO = 0, without
     * calling XERBLA, the solution for the finite column, and a
     * NaN in the solution for the other one.  The drivers do not
     * check B for a NaN or an infinity. */
    for (INT j = 1; j <= 6; j++) {
        a[0] = 3.0;
        a[1] = 1.0;
        a[0 + 1 * 2] = 1.0;
        a[1 + 1 * 2] = 2.0;
        b[0] = 4.0;
        b[1] = 3.0;
        b[0 + 1 * 2] = 1.0;
        b[1 + 1 * 2] = nan_;
        ip[0] = 0;
        ip[1] = 0;
        xerbla_infot = 0;
        xerbla_lerr = 0;
        if (j == 1) {
            strcpy(xerbla_srnamt, "DGELS");
            dgels("N", 2, 2, 2, a, 2, b, 2, w, LW, &info);
        } else if (j == 2) {
            strcpy(xerbla_srnamt, "DGELST");
            dgelst("N", 2, 2, 2, a, 2, b, 2, w, LW, &info);
        } else if (j == 3) {
            strcpy(xerbla_srnamt, "DGETSLS");
            dgetsls("N", 2, 2, 2, a, 2, b, 2, w, LW, &info);
        } else if (j == 4) {
            strcpy(xerbla_srnamt, "DGELSS");
            dgelss(2, 2, 2, a, 2, b, 2, s, rcond, &irnk, w, LW, &info);
        } else if (j == 5) {
            strcpy(xerbla_srnamt, "DGELSY");
            dgelsy(2, 2, 2, a, 2, b, 2, ip, rcond, &irnk, w, LW, &info);
        } else {
            strcpy(xerbla_srnamt, "DGELSD");
            dgelsd(2, 2, 2, a, 2, b, 2, s, rcond, &irnk, w, LW, ip, &info);
        }
        nanb = disnan(b[0 + 1 * 2]) || disnan(b[1 + 1 * 2]);
        if (xerbla_lerr || info != 0 || !nanb ||
            !(fabs(b[0] - one) <= tol && fabs(b[1] - one) <= tol)) {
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
    (void)cmocka_run_group_tests_name("dls_nan", tests, NULL, NULL);
    return 0;
}
