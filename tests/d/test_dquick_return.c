/**
 * @file test_dquick_return.c
 * @brief Regression tests for the outputs of the N = 0 and N = 1 quick returns.
 *
 * DGEESX and DGGESX with N = 0 set the reciprocal condition numbers that
 * SENSE asks for (RCONDE = 1, RCONDV = 0). DSBEVX, DSYEVX, DSPEVX and
 * DSTEVX with N = 1 and JOBZ = 'V' set IFAIL (to -1, "converged"), and
 * DSBEVX also sets Q to the identity. DSPGVX with N = 0 sets M = 0.
 */

#include "test_harness.h"
#include "verify.h"

static INT select_none2(const f64* wr, const f64* wi)
{
    (void)wr;
    (void)wi;
    return 0;
}

static INT select_none3(const f64* ar, const f64* ai, const f64* b)
{
    (void)ar;
    (void)ai;
    (void)b;
    return 0;
}

static void test_geesx_n0(void** state)
{
    (void)state;
    f64 A[1], VS[1], wr[1], wi[1], work[16];
    f64 rconde, rcondv;
    INT iwork[16], bwork[1], sdim, info;

    rconde = -7.0;
    rcondv = -7.0;
    sdim = 99;
    dgeesx("V", "S", select_none2, "B", 0, A, 1, &sdim, wr, wi, VS, 1,
           &rconde, &rcondv, work, 16, iwork, 16, bwork, &info);
    assert_info_success(info);
    assert_int_equal(sdim, 0);
    assert_true(rconde == 1.0);
    assert_true(rcondv == 0.0);

    rconde = -7.0;
    rcondv = -7.0;
    dgeesx("V", "S", select_none2, "E", 0, A, 1, &sdim, wr, wi, VS, 1,
           &rconde, &rcondv, work, 16, iwork, 16, bwork, &info);
    assert_info_success(info);
    assert_true(rconde == 1.0);
    assert_true(rcondv == -7.0);

    rconde = -7.0;
    rcondv = -7.0;
    dgeesx("V", "S", select_none2, "V", 0, A, 1, &sdim, wr, wi, VS, 1,
           &rconde, &rcondv, work, 16, iwork, 16, bwork, &info);
    assert_info_success(info);
    assert_true(rconde == -7.0);
    assert_true(rcondv == 0.0);
}

static void test_ggesx_n0(void** state)
{
    (void)state;
    f64 A[1], B[1], VSL[1], VSR[1], alphar[1], alphai[1], beta[1], work[64];
    f64 rconde[2], rcondv[2];
    INT iwork[16], bwork[1], sdim, info;

    rconde[0] = rconde[1] = -7.0;
    rcondv[0] = rcondv[1] = -7.0;
    sdim = 99;
    dggesx("V", "V", "S", select_none3, "B", 0, A, 1, B, 1, &sdim,
           alphar, alphai, beta, VSL, 1, VSR, 1, rconde, rcondv,
           work, 64, iwork, 16, bwork, &info);
    assert_info_success(info);
    assert_int_equal(sdim, 0);
    assert_true(rconde[0] == 1.0);
    assert_true(rconde[1] == 1.0);
    assert_true(rcondv[0] == 0.0);
    assert_true(rcondv[1] == 0.0);
}

static void test_sbevx_n1(void** state)
{
    (void)state;
    f64 AB[1], Q[1], W[1], Z[1], work[7];
    INT iwork[5], ifail[1], m, info;

    AB[0] = 3.0;
    Q[0] = -7.0;
    Z[0] = -7.0;
    ifail[0] = 99;
    dsbevx("V", "A", "U", 1, 0, AB, 1, Q, 1, 0.0, 0.0, 0, 0, 0.0, &m,
           W, Z, 1, work, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0);
    assert_true(Z[0] == 1.0);
    assert_true(Q[0] == 1.0);
    assert_int_equal(ifail[0], -1);

    AB[0] = 3.0;
    Q[0] = -7.0;
    dsbevx("V", "V", "U", 1, 0, AB, 1, Q, 1, 5.0, 6.0, 0, 0, 0.0, &m,
           W, Z, 1, work, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 0);
    assert_true(Q[0] == 1.0);
}

static void test_syevx_n1(void** state)
{
    (void)state;
    f64 A[1], W[1], Z[1], work[8];
    INT iwork[5], ifail[1], m, info;

    A[0] = 3.0;
    Z[0] = -7.0;
    ifail[0] = 99;
    dsyevx("V", "A", "U", 1, A, 1, 0.0, 0.0, 0, 0, 0.0, &m, W, Z, 1,
           work, 8, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0);
    assert_true(Z[0] == 1.0);
    assert_int_equal(ifail[0], -1);

    A[0] = 3.0;
    ifail[0] = 99;
    dsyevx("V", "V", "U", 1, A, 1, 5.0, 6.0, 0, 0, 0.0, &m, W, Z, 1,
           work, 8, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 0);
    assert_int_equal(ifail[0], -1);
}

static void test_spevx_n1(void** state)
{
    (void)state;
    f64 AP[1], W[1], Z[1], work[8];
    INT iwork[5], ifail[1], m, info;

    AP[0] = 3.0;
    Z[0] = -7.0;
    ifail[0] = 99;
    dspevx("V", "A", "U", 1, AP, 0.0, 0.0, 0, 0, 0.0, &m, W, Z, 1,
           work, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0);
    assert_true(Z[0] == 1.0);
    assert_int_equal(ifail[0], -1);
}

static void test_stevx_n1(void** state)
{
    (void)state;
    f64 D[1], E[1], W[1], Z[1], work[5];
    INT iwork[5], ifail[1], m, info;

    D[0] = 3.0;
    E[0] = 0.0;
    Z[0] = -7.0;
    ifail[0] = 99;
    dstevx("V", "A", 1, D, E, 0.0, 0.0, 0, 0, 0.0, &m, W, Z, 1,
           work, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0);
    assert_true(Z[0] == 1.0);
    assert_int_equal(ifail[0], -1);
}

static void test_spgvx_n0(void** state)
{
    (void)state;
    f64 AP[1], BP[1], W[1], Z[1], work[8];
    INT iwork[5], ifail[1], m, info;

    m = 99;
    dspgvx(1, "V", "A", "U", 0, AP, BP, 0.0, 0.0, 0, 0, 0.0, &m, W, Z, 1,
           work, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 0);
}

int main(void)
{
    const struct CMUnitTest tests[] = {
        cmocka_unit_test(test_geesx_n0),
        cmocka_unit_test(test_ggesx_n0),
        cmocka_unit_test(test_sbevx_n1),
        cmocka_unit_test(test_syevx_n1),
        cmocka_unit_test(test_spevx_n1),
        cmocka_unit_test(test_stevx_n1),
        cmocka_unit_test(test_spgvx_n0),
    };
    (void)cmocka_run_group_tests_name("dquick_return", tests, NULL, NULL);
    return 0;
}
