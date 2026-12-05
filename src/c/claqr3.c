/**
 * @file claqr3.c
 * @brief CLAQR3 performs aggressive early deflation (recursive version).
 */

#include "semicolon_lapack_complex_single.h"
#include "lapack_tuning.h"
#include <complex.h>
#include "semicolon_cblas.h"
#include <math.h>

/**
 * Aggressive early deflation:
 *
 * CLAQR3 accepts as input an upper Hessenberg matrix
 * H and performs a unitary similarity transformation
 * designed to detect and deflate fully converged eigenvalues from
 * a trailing principal submatrix.  On output H has been
 * overwritten by a new Hessenberg matrix that is a perturbation of
 * a unitary similarity transformation of H.  It is to be
 * hoped that the final version of H has many zero subdiagonal
 * entries.
 *
 * @param[in]     wantt  If nonzero, then the Hessenberg matrix H is fully updated
 *                       so that the triangular Schur factor may be
 *                       computed (in cooperation with the calling subroutine).
 *                       If zero, then only enough of H is updated to preserve
 *                       the eigenvalues.
 * @param[in]     wantz  If nonzero, then the unitary matrix Z is updated so
 *                       that the unitary Schur factor may be computed
 *                       (in cooperation with the calling subroutine).
 *                       If zero, then `Z` is not referenced.
 * @param[in]     n      The order of the matrix H and (if `wantz` is nonzero) the
 *                       order of the unitary matrix Z.
 * @param[in]     ktop   It is assumed that either `ktop=0` or `H(ktop,ktop-1)=0`.
 *                       `kbot` and `ktop` together determine an isolated block
 *                       along the diagonal of the Hessenberg matrix.
 * @param[in]     kbot   It is assumed without a check that either
 *                       `kbot=n-1` or `H(kbot+1,kbot)=0`.  `kbot` and `ktop` together
 *                       determine an isolated block along the diagonal of the
 *                       Hessenberg matrix.
 * @param[in]     nw     Deflation window size.  `1<=nw<=(kbot-ktop+1)`.
 * @param[in,out] H      Array of dimension `(ldh,n)`.
 *                       On input the initial `n`-by-`n` section of `H` stores the
 *                       Hessenberg matrix undergoing aggressive early deflation.
 *                       On output `H` has been transformed by a unitary
 *                       similarity transformation, perturbed, and then returned
 *                       to Hessenberg form that (it is to be hoped) has some
 *                       zero subdiagonal entries.
 * @param[in]     ldh    Leading dimension of `H` just as declared in the calling
 *                       subroutine.  `n<=ldh`
 * @param[in]     iloz
 * @param[in]     ihiz   Specify the rows of Z to which transformations must be
 *                       applied if `wantz` is nonzero. `0<=iloz<=ihiz<=n-1`.
 * @param[in,out] Z      Array of dimension `(ldz,n)`.
 *                       If `wantz` is nonzero, then on output, the unitary
 *                       similarity transformation mentioned above has been
 *                       accumulated into `Z(iloz:ihiz,iloz:ihiz)` from the right.
 *                       If `wantz=0`, then `Z` is unreferenced.
 * @param[in]     ldz    The leading dimension of `Z` just as declared in the
 *                       calling subroutine.  `1<=ldz`.
 * @param[out]    ns     The number of unconverged (ie approximate) eigenvalues
 *                       returned in `SH` that may be used as shifts by the
 *                       calling subroutine.
 * @param[out]    nd     The number of converged eigenvalues uncovered by this
 *                       subroutine.
 * @param[out]    SH     Array of dimension `(kbot+1)`.
 *                       On output, approximate eigenvalues that may
 *                       be used for shifts are stored in `SH[kbot-nd-ns+1]`
 *                       through `SH[kbot-nd]`.  Converged eigenvalues are
 *                       stored in `SH[kbot-nd+1]` through `SH[kbot]`.
 * @param[out]    V      Array of dimension `(ldv,nw)`.
 *                       An `nw`-by-`nw` work array.
 * @param[in]     ldv    The leading dimension of `V` just as declared in the
 *                       calling subroutine.  `nw<=ldv`
 * @param[in]     nh     The number of columns of `T`.  `nh>=nw`.
 * @param[out]    T      Array of dimension `(ldt,nw)`.
 * @param[in]     ldt    The leading dimension of `T` just as declared in the
 *                       calling subroutine.  `nw<=ldt`
 * @param[in]     nv     The number of rows of work array `WV` available for
 *                       workspace.  `nv>=nw`.
 * @param[out]    WV     Array of dimension `(ldwv,nw)`.
 * @param[in]     ldwv   The leading dimension of `WV` just as declared in the
 *                       calling subroutine.  `nw<=ldwv`
 * @param[out]    work   Array of dimension `(lwork)`.
 *                       On exit, `work[0]` is set to an estimate of the optimal value
 *                       of `lwork` for the given values of `n`, `nw`, `ktop` and `kbot`.
 * @param[in]     lwork  The dimension of the work array `work`.  `lwork=2*nw`
 *                       suffices, but greater efficiency may result from larger
 *                       values of `lwork`.
 *                       If `lwork=-1`, then a workspace query is assumed; CLAQR3
 *                       only estimates the optimal workspace size for the given
 *                       values of `n`, `nw`, `ktop` and `kbot`.  The estimate is returned
 *                       in `work[0]`.  No error message related to `lwork` is issued
 *                       by XERBLA.  Neither `H` nor `Z` are accessed.
 */
void claqr3(const INT wantt, const INT wantz, const INT n,
            const INT ktop, const INT kbot, const INT nw,
            c64* H, const INT ldh,
            const INT iloz, const INT ihiz,
            c64* Z, const INT ldz,
            INT* ns, INT* nd,
            c64* SH,
            c64* V, const INT ldv,
            const INT nh, c64* T, const INT ldt,
            const INT nv, c64* WV, const INT ldwv,
            c64* work, const INT lwork)
{
    const c64 czero = 0.0f;
    const c64 cone = 1.0f;
    const f32 rzero = 0.0f;

    c64 s, tau;
    f32 foo, safmin, smlnum, ulp;
    INT i, ifst, ilst, info, infqr, j, jw, kcol, kln, knt;
    INT krow, kwtop, ltop, lwk1, lwk2, lwk3, lwkopt, nmin;

    /* Estimate optimal workspace */
    jw = nw < kbot - ktop + 1 ? nw : kbot - ktop + 1;
    if (jw <= 2) {
        lwkopt = 1;
    } else {
        cgehrd(jw, 0, jw - 2, T, ldt, work, work, -1, &info);
        lwk1 = (INT)crealf(work[0]);

        cunmhr("R", "N", jw, jw, 0, jw - 2, T, ldt, work, V, ldv,
               work, -1, &info);
        lwk2 = (INT)crealf(work[0]);

        claqr4(1, 1, jw, 0, jw - 1, T, ldt, SH, 0, jw - 1,
               V, ldv, work, -1, &infqr);
        lwk3 = (INT)crealf(work[0]);

        lwkopt = lwk1 > lwk2 ? lwk1 : lwk2;
        lwkopt = jw + lwkopt;
        if (lwk3 > lwkopt) lwkopt = lwk3;
    }

    if (lwork == -1) {
        work[0] = (f32)lwkopt;
        return;
    }

    *ns = 0;
    *nd = 0;
    work[0] = cone;
    if (ktop > kbot)
        return;
    if (nw < 1)
        return;

    safmin = slamch("Safe minimum");
    ulp = slamch("Precision");
    smlnum = safmin * ((f32)n / ulp);

    jw = nw < kbot - ktop + 1 ? nw : kbot - ktop + 1;
    kwtop = kbot - jw + 1;
    if (kwtop == ktop) {
        s = czero;
    } else {
        s = H[kwtop + (kwtop - 1) * ldh];
    }

    if (kbot == kwtop) {
        SH[kwtop] = H[kwtop + kwtop * ldh];
        *ns = 1;
        *nd = 0;
        if (cabs1f(s) <= (smlnum > ulp * cabs1f(H[kwtop + kwtop * ldh]) ?
                         smlnum : ulp * cabs1f(H[kwtop + kwtop * ldh]))) {
            *ns = 0;
            *nd = 1;
            if (kwtop > ktop)
                H[kwtop + (kwtop - 1) * ldh] = czero;
        }
        work[0] = cone;
        return;
    }

    /* Convert to spike-triangular form */
    clacpy("U", jw, jw, &H[kwtop + kwtop * ldh], ldh, T, ldt);
    cblas_ccopy(jw - 1, &H[(kwtop + 1) + kwtop * ldh], ldh + 1, &T[1], ldt + 1);

    claset("A", jw, jw, czero, cone, V, ldv);

    nmin = lapack_get_iparmq(12, "CLAQR3", "SV", jw, 1, jw, lwork);
    if (jw > nmin) {
        claqr4(1, 1, jw, 0, jw - 1, T, ldt, &SH[kwtop],
               0, jw - 1, V, ldv, work, lwork, &infqr);
    } else {
        clahqr(1, 1, jw, 0, jw - 1, T, ldt, &SH[kwtop],
               0, jw - 1, V, ldv, &infqr);
    }

    /* Deflation detection loop */
    *ns = jw;
    ilst = infqr;
    for (knt = infqr; knt < jw; knt++) {

        foo = cabs1f(T[(*ns - 1) + (*ns - 1) * ldt]);
        if (foo == rzero)
            foo = cabs1f(s);
        if (cabs1f(s) * cabs1f(V[(*ns - 1) * ldv]) <=
            (smlnum > ulp * foo ? smlnum : ulp * foo)) {
            (*ns)--;
        } else {
            ifst = *ns - 1;
            ctrexc("V", jw, T, ldt, V, ldv, ifst, ilst, &info);
            ilst++;
        }
    }

    if (*ns == 0)
        s = czero;

    if (*ns < jw) {
        /* Sorting the diagonal of T improves accuracy for graded matrices */
        for (i = infqr; i < *ns; i++) {
            ifst = i;
            for (j = i + 1; j < *ns; j++) {
                if (cabs1f(T[j + j * ldt]) > cabs1f(T[ifst + ifst * ldt]))
                    ifst = j;
            }
            ilst = i;
            if (ifst != ilst)
                ctrexc("V", jw, T, ldt, V, ldv, ifst, ilst, &info);
        }
    }

    /* Restore shift/eigenvalue array from T */
    for (i = infqr; i < jw; i++)
        SH[kwtop + i] = T[i + i * ldt];

    if (*ns < jw || s == czero) {
        if (*ns > 1 && s != czero) {
            /* Reflect spike back into lower triangle */
            cblas_ccopy(*ns, V, ldv, work, 1);
            for (i = 0; i < *ns; i++)
                work[i] = conjf(work[i]);
            clarfg(*ns, &work[0], &work[1], 1, &tau);

            claset("L", jw - 2, jw - 2, czero, czero, &T[2], ldt);

            clarf1f("L", *ns, jw, work, 1, conjf(tau), T, ldt, &work[jw]);
            clarf1f("R", *ns, *ns, work, 1, tau, T, ldt, &work[jw]);
            clarf1f("R", jw, *ns, work, 1, tau, V, ldv, &work[jw]);

            cgehrd(jw, 0, *ns - 1, T, ldt, work, &work[jw], lwork - jw, &info);
        }

        /* Copy updated reduced window into place */
        if (kwtop > 0)
            H[kwtop + (kwtop - 1) * ldh] = s * conjf(V[0]);
        clacpy("U", jw, jw, T, ldt, &H[kwtop + kwtop * ldh], ldh);
        cblas_ccopy(jw - 1, &T[1], ldt + 1, &H[(kwtop + 1) + kwtop * ldh], ldh + 1);

        /* Accumulate unitary matrix in order to update H and Z */
        if (*ns > 1 && s != czero)
            cunmhr("R", "N", jw, *ns, 0, *ns - 1, T, ldt, work, V, ldv,
                   &work[jw], lwork - jw, &info);

        /* Update vertical slab in H */
        if (wantt) {
            ltop = 0;
        } else {
            ltop = ktop;
        }
        for (krow = ltop; krow < kwtop; krow += nv) {
            kln = nv < kwtop - krow ? nv : kwtop - krow;
            cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                       kln, jw, jw, &cone, &H[krow + kwtop * ldh], ldh,
                       V, ldv, &czero, WV, ldwv);
            clacpy("A", kln, jw, WV, ldwv, &H[krow + kwtop * ldh], ldh);
        }

        /* Update horizontal slab in H */
        if (wantt) {
            for (kcol = kbot + 1; kcol < n; kcol += nh) {
                kln = nh < n - kcol ? nh : n - kcol;
                cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                           jw, kln, jw, &cone, V, ldv,
                           &H[kwtop + kcol * ldh], ldh, &czero, T, ldt);
                clacpy("A", jw, kln, T, ldt, &H[kwtop + kcol * ldh], ldh);
            }
        }

        /* Update vertical slab in Z */
        if (wantz) {
            for (krow = iloz; krow <= ihiz; krow += nv) {
                kln = nv < ihiz - krow + 1 ? nv : ihiz - krow + 1;
                cblas_cgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                           kln, jw, jw, &cone, &Z[krow + kwtop * ldz], ldz,
                           V, ldv, &czero, WV, ldwv);
                clacpy("A", kln, jw, WV, ldwv, &Z[krow + kwtop * ldz], ldz);
            }
        }
    }

    *nd = jw - *ns;

    *ns = *ns - infqr;

    work[0] = (f32)lwkopt;
}
