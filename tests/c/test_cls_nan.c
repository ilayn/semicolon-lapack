/**
 * @file test_cls_nan.c
 * @brief Least squares drivers with a NaN or an infinity in A, D, E or B.
 *
 * Port of the ZERRLS cases added by upstream PR 1382 (the LIN error-exit
 * routines are not ported, so these run as their own test):
 * - CGELSD must return INFO = -4, without calling XERBLA, when A
 *   contains a NaN or an infinity.
 * - CLALSD must return INFO = -5 or -6, without calling XERBLA, when D
 *   or E contains a NaN or an infinity.
 * - A NaN in one column of B must leave the solution for the other
 *   column intact in CGELS, CGELST, CGETSLS, CGELSS, CGELSY and CGELSD.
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
    c64 a[NMAX * NMAX], b[NMAX * NMAX], w[LW];
    f32 e[NMAX], rw[LW], s[NMAX];
    INT ip[LIW], info, irnk;
    const f32 one = 1.0f;
    const f32 rzero = 0.0f;
    const f32 nan_ = sqrtf(-one);
    const f32 inf = one / rzero;
    const f32 rcond = -1.0f;

    /* CGELSD must return INFO = -4, without calling XERBLA, when A
     * contains a NaN or an infinity. */
    for (INT j = 0; j < 2; j++) {
        a[0] = CMPLXF(1.0f, 0.0f);
        a[0 + 1 * 2] = CMPLXF(1.0f, 0.0f);
        a[1] = CMPLXF(1.0f, 0.0f);
        a[1 + 1 * 2] = nan_;
        if (j == 1)
            a[1 + 1 * 2] = inf;
        b[0] = CMPLXF(1.0f, 0.0f);
        b[1] = CMPLXF(1.0f, 0.0f);
        strcpy(xerbla_srnamt, "CGELSD");
        xerbla_infot = 0;
        xerbla_lerr = 0;
        cgelsd(2, 2, 1, a, 2, b, 2, s, rcond, &irnk, w, LW, rw, ip, &info);
        assert_false(xerbla_lerr);
        assert_int_equal(info, -4);
    }

    /* CLALSD must return INFO = -5 or -6, without calling XERBLA,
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
        b[0] = CMPLXF(1.0f, 0.0f);
        b[1] = CMPLXF(1.0f, 0.0f);
        strcpy(xerbla_srnamt, "CLALSD");
        xerbla_infot = 0;
        xerbla_lerr = 0;
        clalsd("U", 25, 2, 1, s, e, b, 2, rcond, &irnk, w, rw, ip, &info);
        assert_false(xerbla_lerr);
        assert_int_equal(info, -5 - j);
    }
    xerbla_srnamt[0] = '\0';
}

static void test_nan_in_b(void** state)
{
    (void)state;
    c64 a[NMAX * NMAX], b[NMAX * NMAX], w[LW];
    f32 rw[LW], s[NMAX];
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
        a[0] = CMPLXF(3.0f, 0.0f);
        a[1] = CMPLXF(1.0f, 0.0f);
        a[0 + 1 * 2] = CMPLXF(1.0f, 0.0f);
        a[1 + 1 * 2] = CMPLXF(2.0f, 0.0f);
        b[0] = CMPLXF(4.0f, 0.0f);
        b[1] = CMPLXF(3.0f, 0.0f);
        b[0 + 1 * 2] = CMPLXF(1.0f, 0.0f);
        b[1 + 1 * 2] = nan_;
        ip[0] = 0;
        ip[1] = 0;
        xerbla_infot = 0;
        xerbla_lerr = 0;
        if (j == 1) {
            strcpy(xerbla_srnamt, "CGELS");
            cgels("N", 2, 2, 2, a, 2, b, 2, w, LW, &info);
        } else if (j == 2) {
            strcpy(xerbla_srnamt, "CGELST");
            cgelst("N", 2, 2, 2, a, 2, b, 2, w, LW, &info);
        } else if (j == 3) {
            strcpy(xerbla_srnamt, "CGETSLS");
            cgetsls("N", 2, 2, 2, a, 2, b, 2, w, LW, &info);
        } else if (j == 4) {
            strcpy(xerbla_srnamt, "CGELSS");
            cgelss(2, 2, 2, a, 2, b, 2, s, rcond, &irnk, w, LW, rw, &info);
        } else if (j == 5) {
            strcpy(xerbla_srnamt, "CGELSY");
            cgelsy(2, 2, 2, a, 2, b, 2, ip, rcond, &irnk, w, LW, rw, &info);
        } else {
            strcpy(xerbla_srnamt, "CGELSD");
            cgelsd(2, 2, 2, a, 2, b, 2, s, rcond, &irnk, w, LW, rw, ip, &info);
        }
        nanb = sisnan(crealf(b[0 + 1 * 2])) || sisnan(cimagf(b[0 + 1 * 2])) ||
               sisnan(crealf(b[1 + 1 * 2])) || sisnan(cimagf(b[1 + 1 * 2]));
        if (xerbla_lerr || info != 0 || !nanb ||
            !(cabsf(b[0] - one) <= tol && cabsf(b[1] - one) <= tol)) {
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
    (void)cmocka_run_group_tests_name("cls_nan", tests, NULL, NULL);
    return 0;
}
