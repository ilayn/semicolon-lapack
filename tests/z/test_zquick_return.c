/**
 * @file test_zquick_return.c
 * @brief Regression tests for the outputs of the N = 0 and N = 1 quick returns.
 *
 * ZGEESX and ZGGESX with N = 0 set the reciprocal condition numbers that
 * SENSE asks for (RCONDE = 1, RCONDV = 0). ZHBEVX, ZHEEVX and ZHPEVX with
 * N = 1 and JOBZ = 'V' set IFAIL (to -1, "converged"), and ZHBEVX also sets
 * Q to the identity. ZHPGVX with N = 0 sets M = 0.
 */

#include "test_harness.h"
#include "verify.h"

static INT select_none1(const c128* w)
{
    (void)w;
    return 0;
}

static INT select_none2(const c128* alpha, const c128* beta)
{
    (void)alpha;
    (void)beta;
    return 0;
}

static void test_geesx_n0(void** state)
{
    (void)state;
    c128 A[1], VS[1], W[1], work[16];
    f64 rwork[1], rconde, rcondv;
    INT bwork[1], sdim, info;

    rconde = -7.0;
    rcondv = -7.0;
    sdim = 99;
    zgeesx("V", "S", select_none1, "B", 0, A, 1, &sdim, W, VS, 1,
           &rconde, &rcondv, work, 16, rwork, bwork, &info);
    assert_info_success(info);
    assert_int_equal(sdim, 0);
    assert_true(rconde == 1.0);
    assert_true(rcondv == 0.0);

    rconde = -7.0;
    rcondv = -7.0;
    zgeesx("V", "S", select_none1, "E", 0, A, 1, &sdim, W, VS, 1,
           &rconde, &rcondv, work, 16, rwork, bwork, &info);
    assert_info_success(info);
    assert_true(rconde == 1.0);
    assert_true(rcondv == -7.0);

    rconde = -7.0;
    rcondv = -7.0;
    zgeesx("V", "S", select_none1, "V", 0, A, 1, &sdim, W, VS, 1,
           &rconde, &rcondv, work, 16, rwork, bwork, &info);
    assert_info_success(info);
    assert_true(rconde == -7.0);
    assert_true(rcondv == 0.0);
}

static void test_ggesx_n0(void** state)
{
    (void)state;
    c128 A[1], B[1], VSL[1], VSR[1], alpha[1], beta[1], work[64];
    f64 rwork[16], rconde[2], rcondv[2];
    INT iwork[16], bwork[1], sdim, info;

    rconde[0] = rconde[1] = -7.0;
    rcondv[0] = rcondv[1] = -7.0;
    sdim = 99;
    zggesx("V", "V", "S", select_none2, "B", 0, A, 1, B, 1, &sdim,
           alpha, beta, VSL, 1, VSR, 1, rconde, rcondv,
           work, 64, rwork, iwork, 16, bwork, &info);
    assert_info_success(info);
    assert_int_equal(sdim, 0);
    assert_true(rconde[0] == 1.0);
    assert_true(rconde[1] == 1.0);
    assert_true(rcondv[0] == 0.0);
    assert_true(rcondv[1] == 0.0);
}

static void test_hbevx_n1(void** state)
{
    (void)state;
    c128 AB[1], Q[1], Z[1], work[1];
    f64 W[1], rwork[7];
    INT iwork[5], ifail[1], m, info;

    AB[0] = CMPLX(3.0, 0.0);
    Q[0] = CMPLX(-7.0, 0.0);
    Z[0] = CMPLX(-7.0, 0.0);
    ifail[0] = 99;
    zhbevx("V", "A", "U", 1, 0, AB, 1, Q, 1, 0.0, 0.0, 0, 0, 0.0, &m,
           W, Z, 1, work, rwork, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0);
    assert_true(Z[0] == CMPLX(1.0, 0.0));
    assert_true(Q[0] == CMPLX(1.0, 0.0));
    assert_int_equal(ifail[0], -1);

    AB[0] = CMPLX(3.0, 0.0);
    Q[0] = CMPLX(-7.0, 0.0);
    zhbevx("V", "V", "U", 1, 0, AB, 1, Q, 1, 5.0, 6.0, 0, 0, 0.0, &m,
           W, Z, 1, work, rwork, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 0);
    assert_true(Q[0] == CMPLX(1.0, 0.0));
}

static void test_heevx_n1(void** state)
{
    (void)state;
    c128 A[1], Z[1], work[2];
    f64 W[1], rwork[7];
    INT iwork[5], ifail[1], m, info;

    A[0] = CMPLX(3.0, 0.0);
    Z[0] = CMPLX(-7.0, 0.0);
    ifail[0] = 99;
    zheevx("V", "A", "U", 1, A, 1, 0.0, 0.0, 0, 0, 0.0, &m, W, Z, 1,
           work, 2, rwork, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0);
    assert_true(Z[0] == CMPLX(1.0, 0.0));
    assert_int_equal(ifail[0], -1);

    A[0] = CMPLX(3.0, 0.0);
    ifail[0] = 99;
    zheevx("V", "V", "U", 1, A, 1, 5.0, 6.0, 0, 0, 0.0, &m, W, Z, 1,
           work, 2, rwork, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 0);
    assert_int_equal(ifail[0], -1);
}

static void test_hpevx_n1(void** state)
{
    (void)state;
    c128 AP[1], Z[1], work[2];
    f64 W[1], rwork[7];
    INT iwork[5], ifail[1], m, info;

    AP[0] = CMPLX(3.0, 0.0);
    Z[0] = CMPLX(-7.0, 0.0);
    ifail[0] = 99;
    zhpevx("V", "A", "U", 1, AP, 0.0, 0.0, 0, 0, 0.0, &m, W, Z, 1,
           work, rwork, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0);
    assert_true(Z[0] == CMPLX(1.0, 0.0));
    assert_int_equal(ifail[0], -1);
}

static void test_hpgvx_n0(void** state)
{
    (void)state;
    c128 AP[1], BP[1], Z[1], work[2];
    f64 W[1], rwork[7];
    INT iwork[5], ifail[1], m, info;

    m = 99;
    zhpgvx(1, "V", "A", "U", 0, AP, BP, 0.0, 0.0, 0, 0, 0.0, &m, W, Z, 1,
           work, rwork, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 0);
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_geesx_n0),
        cmocka_unit_test(test_ggesx_n0),
        cmocka_unit_test(test_hbevx_n1),
        cmocka_unit_test(test_heevx_n1),
        cmocka_unit_test(test_hpevx_n1),
        cmocka_unit_test(test_hpgvx_n0),
    };
    (void)cmocka_run_group_tests_name("zquick_return", tests, NULL, NULL);
    return 0;
}
