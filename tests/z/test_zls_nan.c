/**
 * @file test_zls_nan.c
 * @brief Least squares drivers with a NaN or an infinity in A, D, E or B.
 *
 * Port of the ZERRLS cases added by upstream PR 1382 (the LIN error-exit
 * routines are not ported, so these run as their own test):
 * - ZGELSD must return INFO = -4, without calling XERBLA, when A
 *   contains a NaN or an infinity.
 * - ZLALSD must return INFO = -5 or -6, without calling XERBLA, when D
 *   or E contains a NaN or an infinity.
 * - A NaN in one column of B must leave the solution for the other
 *   column intact in ZGELS, ZGELST, ZGETSLS, ZGELSS, ZGELSY and ZGELSD.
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
    c128 a[NMAX * NMAX], b[NMAX * NMAX], w[LW];
    f64 e[NMAX], rw[LW], s[NMAX];
    INT ip[LIW], info, irnk;
    const f64 one = 1.0;
    const f64 rzero = 0.0;
    const f64 nan_ = sqrt(-one);
    const f64 inf = one / rzero;
    const f64 rcond = -1.0;

    /* ZGELSD must return INFO = -4, without calling XERBLA, when A
     * contains a NaN or an infinity. */
    for (INT j = 0; j < 2; j++) {
        a[0] = CMPLX(1.0, 0.0);
        a[0 + 1 * 2] = CMPLX(1.0, 0.0);
        a[1] = CMPLX(1.0, 0.0);
        a[1 + 1 * 2] = nan_;
        if (j == 1)
            a[1 + 1 * 2] = inf;
        b[0] = CMPLX(1.0, 0.0);
        b[1] = CMPLX(1.0, 0.0);
        strcpy(xerbla_srnamt, "ZGELSD");
        xerbla_infot = 0;
        xerbla_lerr = 0;
        zgelsd(2, 2, 1, a, 2, b, 2, s, rcond, &irnk, w, LW, rw, ip, &info);
        assert_false(xerbla_lerr);
        assert_int_equal(info, -4);
    }

    /* ZLALSD must return INFO = -5 or -6, without calling XERBLA,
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
        b[0] = CMPLX(1.0, 0.0);
        b[1] = CMPLX(1.0, 0.0);
        strcpy(xerbla_srnamt, "ZLALSD");
        xerbla_infot = 0;
        xerbla_lerr = 0;
        zlalsd("U", 25, 2, 1, s, e, b, 2, rcond, &irnk, w, rw, ip, &info);
        assert_false(xerbla_lerr);
        assert_int_equal(info, -5 - j);
    }
    xerbla_srnamt[0] = '\0';
}

static void test_nan_in_b(void** state)
{
    (void)state;
    c128 a[NMAX * NMAX], b[NMAX * NMAX], w[LW];
    f64 rw[LW], s[NMAX];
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
        a[0] = CMPLX(3.0, 0.0);
        a[1] = CMPLX(1.0, 0.0);
        a[0 + 1 * 2] = CMPLX(1.0, 0.0);
        a[1 + 1 * 2] = CMPLX(2.0, 0.0);
        b[0] = CMPLX(4.0, 0.0);
        b[1] = CMPLX(3.0, 0.0);
        b[0 + 1 * 2] = CMPLX(1.0, 0.0);
        b[1 + 1 * 2] = nan_;
        ip[0] = 0;
        ip[1] = 0;
        xerbla_infot = 0;
        xerbla_lerr = 0;
        if (j == 1) {
            strcpy(xerbla_srnamt, "ZGELS");
            zgels("N", 2, 2, 2, a, 2, b, 2, w, LW, &info);
        } else if (j == 2) {
            strcpy(xerbla_srnamt, "ZGELST");
            zgelst("N", 2, 2, 2, a, 2, b, 2, w, LW, &info);
        } else if (j == 3) {
            strcpy(xerbla_srnamt, "ZGETSLS");
            zgetsls("N", 2, 2, 2, a, 2, b, 2, w, LW, &info);
        } else if (j == 4) {
            strcpy(xerbla_srnamt, "ZGELSS");
            zgelss(2, 2, 2, a, 2, b, 2, s, rcond, &irnk, w, LW, rw, &info);
        } else if (j == 5) {
            strcpy(xerbla_srnamt, "ZGELSY");
            zgelsy(2, 2, 2, a, 2, b, 2, ip, rcond, &irnk, w, LW, rw, &info);
        } else {
            strcpy(xerbla_srnamt, "ZGELSD");
            zgelsd(2, 2, 2, a, 2, b, 2, s, rcond, &irnk, w, LW, rw, ip, &info);
        }
        nanb = disnan(creal(b[0 + 1 * 2])) || disnan(cimag(b[0 + 1 * 2])) ||
               disnan(creal(b[1 + 1 * 2])) || disnan(cimag(b[1 + 1 * 2]));
        if (xerbla_lerr || info != 0 || !nanb ||
            !(cabs(b[0] - one) <= tol && cabs(b[1] - one) <= tol)) {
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
    (void)cmocka_run_group_tests_name("zls_nan", tests, NULL, NULL);
    return 0;
}
