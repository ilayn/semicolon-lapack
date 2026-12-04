/**
 * @file test_cquick_return.c
 * @brief Regression tests for the outputs of the N = 0 and N = 1 quick returns.
 *
 * CGEESX and CGGESX with N = 0 set the reciprocal condition numbers that
 * SENSE asks for (RCONDE = 1, RCONDV = 0). CHBEVX, CHEEVX and CHPEVX with
 * N = 1 and JOBZ = 'V' set IFAIL (to -1, "converged"), and CHBEVX also sets
 * Q to the identity. CHPGVX with N = 0 sets M = 0.
 */

#include "test_harness.h"
#include "verify.h"

static INT select_none1(const c64* w)
{
    (void)w;
    return 0;
}

static INT select_none2(const c64* alpha, const c64* beta)
{
    (void)alpha;
    (void)beta;
    return 0;
}

static void test_geesx_n0(void** state)
{
    (void)state;
    c64 A[1], VS[1], W[1], work[16];
    f32 rwork[1], rconde, rcondv;
    INT bwork[1], sdim, info;

    rconde = -7.0f;
    rcondv = -7.0f;
    sdim = 99;
    cgeesx("V", "S", select_none1, "B", 0, A, 1, &sdim, W, VS, 1,
           &rconde, &rcondv, work, 16, rwork, bwork, &info);
    assert_info_success(info);
    assert_int_equal(sdim, 0);
    assert_true(rconde == 1.0f);
    assert_true(rcondv == 0.0f);

    rconde = -7.0f;
    rcondv = -7.0f;
    cgeesx("V", "S", select_none1, "E", 0, A, 1, &sdim, W, VS, 1,
           &rconde, &rcondv, work, 16, rwork, bwork, &info);
    assert_info_success(info);
    assert_true(rconde == 1.0f);
    assert_true(rcondv == -7.0f);

    rconde = -7.0f;
    rcondv = -7.0f;
    cgeesx("V", "S", select_none1, "V", 0, A, 1, &sdim, W, VS, 1,
           &rconde, &rcondv, work, 16, rwork, bwork, &info);
    assert_info_success(info);
    assert_true(rconde == -7.0f);
    assert_true(rcondv == 0.0f);
}

static void test_ggesx_n0(void** state)
{
    (void)state;
    c64 A[1], B[1], VSL[1], VSR[1], alpha[1], beta[1], work[64];
    f32 rwork[16], rconde[2], rcondv[2];
    INT iwork[16], bwork[1], sdim, info;

    rconde[0] = rconde[1] = -7.0f;
    rcondv[0] = rcondv[1] = -7.0f;
    sdim = 99;
    cggesx("V", "V", "S", select_none2, "B", 0, A, 1, B, 1, &sdim,
           alpha, beta, VSL, 1, VSR, 1, rconde, rcondv,
           work, 64, rwork, iwork, 16, bwork, &info);
    assert_info_success(info);
    assert_int_equal(sdim, 0);
    assert_true(rconde[0] == 1.0f);
    assert_true(rconde[1] == 1.0f);
    assert_true(rcondv[0] == 0.0f);
    assert_true(rcondv[1] == 0.0f);
}

static void test_hbevx_n1(void** state)
{
    (void)state;
    c64 AB[1], Q[1], Z[1], work[1];
    f32 W[1], rwork[7];
    INT iwork[5], ifail[1], m, info;

    AB[0] = CMPLXF(3.0f, 0.0f);
    Q[0] = CMPLXF(-7.0f, 0.0f);
    Z[0] = CMPLXF(-7.0f, 0.0f);
    ifail[0] = 99;
    chbevx("V", "A", "U", 1, 0, AB, 1, Q, 1, 0.0f, 0.0f, 0, 0, 0.0f, &m,
           W, Z, 1, work, rwork, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0f);
    assert_true(Z[0] == CMPLXF(1.0f, 0.0f));
    assert_true(Q[0] == CMPLXF(1.0f, 0.0f));
    assert_int_equal(ifail[0], -1);

    AB[0] = CMPLXF(3.0f, 0.0f);
    Q[0] = CMPLXF(-7.0f, 0.0f);
    chbevx("V", "V", "U", 1, 0, AB, 1, Q, 1, 5.0f, 6.0f, 0, 0, 0.0f, &m,
           W, Z, 1, work, rwork, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 0);
    assert_true(Q[0] == CMPLXF(1.0f, 0.0f));
}

static void test_heevx_n1(void** state)
{
    (void)state;
    c64 A[1], Z[1], work[2];
    f32 W[1], rwork[7];
    INT iwork[5], ifail[1], m, info;

    A[0] = CMPLXF(3.0f, 0.0f);
    Z[0] = CMPLXF(-7.0f, 0.0f);
    ifail[0] = 99;
    cheevx("V", "A", "U", 1, A, 1, 0.0f, 0.0f, 0, 0, 0.0f, &m, W, Z, 1,
           work, 2, rwork, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0f);
    assert_true(Z[0] == CMPLXF(1.0f, 0.0f));
    assert_int_equal(ifail[0], -1);

    A[0] = CMPLXF(3.0f, 0.0f);
    ifail[0] = 99;
    cheevx("V", "V", "U", 1, A, 1, 5.0f, 6.0f, 0, 0, 0.0f, &m, W, Z, 1,
           work, 2, rwork, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 0);
    assert_int_equal(ifail[0], -1);
}

static void test_hpevx_n1(void** state)
{
    (void)state;
    c64 AP[1], Z[1], work[2];
    f32 W[1], rwork[7];
    INT iwork[5], ifail[1], m, info;

    AP[0] = CMPLXF(3.0f, 0.0f);
    Z[0] = CMPLXF(-7.0f, 0.0f);
    ifail[0] = 99;
    chpevx("V", "A", "U", 1, AP, 0.0f, 0.0f, 0, 0, 0.0f, &m, W, Z, 1,
           work, rwork, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0f);
    assert_true(Z[0] == CMPLXF(1.0f, 0.0f));
    assert_int_equal(ifail[0], -1);
}

static void test_hpgvx_n0(void** state)
{
    (void)state;
    c64 AP[1], BP[1], Z[1], work[2];
    f32 W[1], rwork[7];
    INT iwork[5], ifail[1], m, info;

    m = 99;
    chpgvx(1, "V", "A", "U", 0, AP, BP, 0.0f, 0.0f, 0, 0, 0.0f, &m, W, Z, 1,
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
    (void)cmocka_run_group_tests_name("cquick_return", tests, NULL, NULL);
    return 0;
}
