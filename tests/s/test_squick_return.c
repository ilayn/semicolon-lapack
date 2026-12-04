/**
 * @file test_squick_return.c
 * @brief Regression tests for the outputs of the N = 0 and N = 1 quick returns.
 *
 * SGEESX and SGGESX with N = 0 set the reciprocal condition numbers that
 * SENSE asks for (RCONDE = 1, RCONDV = 0). SSBEVX, SSYEVX, SSPEVX and
 * SSTEVX with N = 1 and JOBZ = 'V' set IFAIL (to -1, "converged"), and
 * SSBEVX also sets Q to the identity. SSPGVX with N = 0 sets M = 0.
 */

#include "test_harness.h"
#include "verify.h"

static INT select_none2(const f32* wr, const f32* wi)
{
    (void)wr;
    (void)wi;
    return 0;
}

static INT select_none3(const f32* ar, const f32* ai, const f32* b)
{
    (void)ar;
    (void)ai;
    (void)b;
    return 0;
}

static void test_geesx_n0(void** state)
{
    (void)state;
    f32 A[1], VS[1], wr[1], wi[1], work[16];
    f32 rconde, rcondv;
    INT iwork[16], bwork[1], sdim, info;

    rconde = -7.0f;
    rcondv = -7.0f;
    sdim = 99;
    sgeesx("V", "S", select_none2, "B", 0, A, 1, &sdim, wr, wi, VS, 1,
           &rconde, &rcondv, work, 16, iwork, 16, bwork, &info);
    assert_info_success(info);
    assert_int_equal(sdim, 0);
    assert_true(rconde == 1.0f);
    assert_true(rcondv == 0.0f);

    rconde = -7.0f;
    rcondv = -7.0f;
    sgeesx("V", "S", select_none2, "E", 0, A, 1, &sdim, wr, wi, VS, 1,
           &rconde, &rcondv, work, 16, iwork, 16, bwork, &info);
    assert_info_success(info);
    assert_true(rconde == 1.0f);
    assert_true(rcondv == -7.0f);

    rconde = -7.0f;
    rcondv = -7.0f;
    sgeesx("V", "S", select_none2, "V", 0, A, 1, &sdim, wr, wi, VS, 1,
           &rconde, &rcondv, work, 16, iwork, 16, bwork, &info);
    assert_info_success(info);
    assert_true(rconde == -7.0f);
    assert_true(rcondv == 0.0f);
}

static void test_ggesx_n0(void** state)
{
    (void)state;
    f32 A[1], B[1], VSL[1], VSR[1], alphar[1], alphai[1], beta[1], work[64];
    f32 rconde[2], rcondv[2];
    INT iwork[16], bwork[1], sdim, info;

    rconde[0] = rconde[1] = -7.0f;
    rcondv[0] = rcondv[1] = -7.0f;
    sdim = 99;
    sggesx("V", "V", "S", select_none3, "B", 0, A, 1, B, 1, &sdim,
           alphar, alphai, beta, VSL, 1, VSR, 1, rconde, rcondv,
           work, 64, iwork, 16, bwork, &info);
    assert_info_success(info);
    assert_int_equal(sdim, 0);
    assert_true(rconde[0] == 1.0f);
    assert_true(rconde[1] == 1.0f);
    assert_true(rcondv[0] == 0.0f);
    assert_true(rcondv[1] == 0.0f);
}

static void test_sbevx_n1(void** state)
{
    (void)state;
    f32 AB[1], Q[1], W[1], Z[1], work[7];
    INT iwork[5], ifail[1], m, info;

    AB[0] = 3.0f;
    Q[0] = -7.0f;
    Z[0] = -7.0f;
    ifail[0] = 99;
    ssbevx("V", "A", "U", 1, 0, AB, 1, Q, 1, 0.0f, 0.0f, 0, 0, 0.0f, &m,
           W, Z, 1, work, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0f);
    assert_true(Z[0] == 1.0f);
    assert_true(Q[0] == 1.0f);
    assert_int_equal(ifail[0], -1);

    AB[0] = 3.0f;
    Q[0] = -7.0f;
    ssbevx("V", "V", "U", 1, 0, AB, 1, Q, 1, 5.0f, 6.0f, 0, 0, 0.0f, &m,
           W, Z, 1, work, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 0);
    assert_true(Q[0] == 1.0f);
}

static void test_syevx_n1(void** state)
{
    (void)state;
    f32 A[1], W[1], Z[1], work[8];
    INT iwork[5], ifail[1], m, info;

    A[0] = 3.0f;
    Z[0] = -7.0f;
    ifail[0] = 99;
    ssyevx("V", "A", "U", 1, A, 1, 0.0f, 0.0f, 0, 0, 0.0f, &m, W, Z, 1,
           work, 8, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0f);
    assert_true(Z[0] == 1.0f);
    assert_int_equal(ifail[0], -1);

    A[0] = 3.0f;
    ifail[0] = 99;
    ssyevx("V", "V", "U", 1, A, 1, 5.0f, 6.0f, 0, 0, 0.0f, &m, W, Z, 1,
           work, 8, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 0);
    assert_int_equal(ifail[0], -1);
}

static void test_spevx_n1(void** state)
{
    (void)state;
    f32 AP[1], W[1], Z[1], work[8];
    INT iwork[5], ifail[1], m, info;

    AP[0] = 3.0f;
    Z[0] = -7.0f;
    ifail[0] = 99;
    sspevx("V", "A", "U", 1, AP, 0.0f, 0.0f, 0, 0, 0.0f, &m, W, Z, 1,
           work, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0f);
    assert_true(Z[0] == 1.0f);
    assert_int_equal(ifail[0], -1);
}

static void test_stevx_n1(void** state)
{
    (void)state;
    f32 D[1], E[1], W[1], Z[1], work[5];
    INT iwork[5], ifail[1], m, info;

    D[0] = 3.0f;
    E[0] = 0.0f;
    Z[0] = -7.0f;
    ifail[0] = 99;
    sstevx("V", "A", 1, D, E, 0.0f, 0.0f, 0, 0, 0.0f, &m, W, Z, 1,
           work, iwork, ifail, &info);
    assert_info_success(info);
    assert_int_equal(m, 1);
    assert_true(W[0] == 3.0f);
    assert_true(Z[0] == 1.0f);
    assert_int_equal(ifail[0], -1);
}

static void test_spgvx_n0(void** state)
{
    (void)state;
    f32 AP[1], BP[1], W[1], Z[1], work[8];
    INT iwork[5], ifail[1], m, info;

    m = 99;
    sspgvx(1, "V", "A", "U", 0, AP, BP, 0.0f, 0.0f, 0, 0, 0.0f, &m, W, Z, 1,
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
    (void)cmocka_run_group_tests_name("squick_return", tests, NULL, NULL);
    return 0;
}
