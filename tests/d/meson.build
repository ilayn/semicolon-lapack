# tests/d/meson.build
# Double precision test suite

# Build double precision test utilities (verification routines, matrix generators)
subdir('testutils')

# Include directories:
#   '..'       -> tests/ (for test_harness.h, test_rng.h)
#   'testutils' -> tests/d/testutils/ (for verify.h, dsx_testdata.h, dvx_testdata.h)
test_inc_d = include_directories('..', 'testutils')

# =============================================================================
# LAPACK Test Driver Ports (dchk*.f and ddrv*.f)
# Line-by-line translations of the official LAPACK test suite
# =============================================================================

lapack_tests_d = {
  # Comprehensive test drivers (dchk*.f ports)
  'dchkge': ['test_dchkge.c', 'lu'],         # General dense LU
  'dchkgb': ['test_dchkgb.c', 'band'],       # General banded
  'dchkpb': ['test_dchkpb.c', 'band'],       # Positive definite banded
  'dchkpo': ['test_dchkpo.c', 'cholesky'],   # Positive definite (Cholesky)
  'dchkpp': ['test_dchkpp.c', 'cholesky'],   # Positive definite packed
  'dchkps': ['test_dchkps.c', 'cholesky'],   # Positive semidefinite pivoted Cholesky
  'dchkgt': ['test_dchkgt.c', 'tridiag'],    # General tridiagonal
  'dchkpt': ['test_dchkpt.c', 'tridiag'],    # Positive definite tridiagonal
  'dchksy': ['test_dchksy.c', 'symmetric'],  # Symmetric indefinite
  'dchksy_aa': ['test_dchksy_aa.c', 'symmetric'],  # Symmetric indefinite (Aasen)
  'dchksy_aa_2stage': ['test_dchksy_aa_2stage.c', 'symmetric'],  # Symmetric indefinite (Aasen 2-stage)
  'dchksy_rk': ['test_dchksy_rk.c', 'symmetric'],  # Symmetric indefinite (RK/bounded BK pivot)
  'dchksy_rook': ['test_dchksy_rook.c', 'symmetric'],  # Symmetric indefinite (Rook pivoting)
  'dchksp': ['test_dchksp.c', 'symmetric'],    # Symmetric indefinite packed
  'dchkqr': ['test_dchkqr.c', 'qr'],         # QR factorization
  'dchklq': ['test_dchklq.c', 'qr'],         # LQ factorization
  'dchkql': ['test_dchkql.c', 'qr'],         # QL factorization
  'dchkrq': ['test_dchkrq.c', 'qr'],         # RQ factorization
  'dchkq3': ['test_dchkq3.c', 'qr'],         # QR with column pivoting
  'dchkqp3rk': ['test_dchkqp3rk.c', 'qr'],   # QR with column pivoting (rank-revealing)
  'dchktz': ['test_dchktz.c', 'qr'],         # RZ factorization
  'dchklqt': ['test_dchklqt.c', 'qr'],       # Blocked LQ (DGELQT/DGEMLQT)
  'dchklqtp': ['test_dchklqtp.c', 'qr'],     # Triangular-pentagonal LQ (DTPLQT/DTPMLQT)
  'dchkqrt': ['test_dchkqrt.c', 'qr'],       # Blocked QR (DGEQRT/DGEMQRT)
  'dchkqrtp': ['test_dchkqrtp.c', 'qr'],     # Triangular-pentagonal QR (DTPQRT/DTPMQRT)
  'dchkorhr_col': ['test_dchkorhr_col.c', 'qr'], # Householder reconstruction
  'dchktsqr': ['test_dchktsqr.c', 'qr'],    # Tall-skinny QR (DGEQR/DGELQ/DGEMQR/DGEMLQ)
  'dchktr': ['test_dchktr.c', 'triangular'], # Triangular matrices
  'dchktp': ['test_dchktp.c', 'triangular'], # Triangular packed matrices
  'dchktb': ['test_dchktb.c', 'triangular'], # Triangular banded matrices
  'dlatrs_growth': ['test_dlatrs_growth.c', 'triangular'],
  'dlauum_variants': ['test_dlauum_variants.c', 'triangular'],
  'dchkeq': ['test_dchkeq.c', 'condition'],  # Equilibration routines
  'dchkrfp': ['test_dchkrfp.c', 'rfp'],      # RFP (Rectangular Full Packed) format
  'dchkbl': ['test_dchkbl.c', 'eigen'],      # Balancing (DGEBAL)
  'dchkbk': ['test_dchkbk.c', 'eigen'],      # Back-transform of balanced matrix (DGEBAK)
  'dchkgl': ['test_dchkgl.c', 'eigen'],      # Generalized balancing (DGGBAL)
  'dchkgk': ['test_dchkgk.c', 'eigen'],      # Generalized balancing back-transform (DGGBAK)
  'dchkec': ['test_dchkec.c', 'eigen'],      # Eigencondition estimation (DLALN2..DTGEXC + error exits)
  'dchkgg': ['test_dchkgg.c', 'eigen'],      # Generalized eigenvalue (Hessenberg) (DGGHRD/DHGEQZ/DTGEVC)
  'dchkhs': ['test_dchkhs.c', 'eigen'],      # Hessenberg Schur (DGEHRD/DHSEQR/DTREVC)
  'dchkbb': ['test_dchkbb.c', 'eigen'],      # Band bidiagonal reduction (DGBBRD)
  'dchksb': ['test_dchksb.c', 'eigen'],      # Symmetric band tridiagonal reduction (DSBTRD)
  'dchksb2stg': ['test_dchksb2stg.c', 'eigen'], # Symmetric band 2-stage reduction (DSYTRD_SB2ST)
  'dchkbd': ['test_dchkbd.c', 'svd'],        # Bidiagonal SVD (DGEBRD/DBDSQR/DBDSDC/DBDSVDX)
  'dchkdmd': ['test_dchkdmd.c', 'eigen'],    # Dynamic Mode Decomposition (DGEDMD/DGEDMDQ)
  'dckcsd': ['test_dckcsd.c', 'eigen'],      # CS decomposition (DORCSD/DORCSD2BY1)

  # Expert driver tests (ddrv*.f ports)
  'ddrvgb': ['test_ddrvgb.c', 'band'],       # DGBSV/DGBSVX drivers
  'ddrvpb': ['test_ddrvpb.c', 'band'],       # DPBSV/DPBSVX drivers
  'ddrvge': ['test_ddrvge.c', 'lu'],         # DGESV/DGESVX drivers
  'ddrvpo': ['test_ddrvpo.c', 'cholesky'],   # DPOSV/DPOSVX drivers
  'ddrvpp': ['test_ddrvpp.c', 'cholesky'],   # DPPSV/DPPSVX drivers
  'ddrvsy': ['test_ddrvsy.c', 'symmetric'],  # DSYSV/DSYSVX drivers
  'ddrvsy_aa': ['test_ddrvsy_aa.c', 'symmetric'],  # DSYSV_AA driver
  'ddrvsy_aa_2stage': ['test_ddrvsy_aa_2stage.c', 'symmetric'],  # DSYSV_AA_2STAGE driver
  'ddrvsy_rk': ['test_ddrvsy_rk.c', 'symmetric'],  # DSYSV_RK driver
  'ddrvsy_rook': ['test_ddrvsy_rook.c', 'symmetric'],  # DSYSV_ROOK driver
  'ddrvsp': ['test_ddrvsp.c', 'symmetric'],  # DSPSV/DSPSVX drivers
  'ddrvgt': ['test_ddrvgt.c', 'tridiag'],    # DGTSV/DGTSVX drivers
  'ddrvpt': ['test_ddrvpt.c', 'tridiag'],    # DPTSV/DPTSVX drivers
  'ddrvls': ['test_ddrvls.c', 'ls'],         # Least squares drivers
  'ddrvbd': ['test_ddrvbd.c', 'svd'],        # SVD drivers
  'ddrves': ['test_ddrves.c', 'eigen'],      # Non-symmetric Schur (DGEES)
  'ddrvev': ['test_ddrvev.c', 'eigen'],      # Non-symmetric eigenvalue (DGEEV)
  'ddrvsx': ['test_ddrvsx.c', 'eigen'],      # Non-symmetric Schur form expert (DGEESX)
  'ddrvvx': ['test_ddrvvx.c', 'eigen'],      # Non-symmetric eigenvalue expert (DGEEVX)
  'ddrvst': ['test_ddrvst.c', 'eigen'],      # Symmetric eigenvalue drivers
  'dsyevr_isuppz': ['test_dsyevr_isuppz.c', 'eigen'],
  'ddrvst2stg': ['test_ddrvst2stg.c', 'eigen'], # 2-stage symmetric eigenvalue drivers
  'dchkst': ['test_dchkst.c', 'eigen'],      # Symmetric tridiagonal eigenvalue
  'dchkst2stg': ['test_dchkst2stg.c', 'eigen'], # Symmetric tridiagonal eigenvalue (2-stage)
  'dckglm': ['test_dckglm.c', 'glm'],       # GLM solver (DGGGLM)
  'dcklse': ['test_dcklse.c', 'lse'],       # LSE solver (DGGLSE)
  'dckgqr': ['test_dckgqr.c', 'gqr'],       # GQR/GRQ factorization (DGGQRF/DGGRQF)
  'dckgsv': ['test_dckgsv.c', 'gsv'],       # GSVD (DGGSVD3)
  'ddrvab': ['test_ddrvab.c', 'solve'],      # DSGESV mixed-precision solver
  'ddrvac': ['test_ddrvac.c', 'solve'],      # DSPOSV mixed-precision solver
  'ddrvrf1': ['test_ddrvrf1.c', 'rfp'],     # DLANSF (RFP norm)
  'ddrvrf2': ['test_ddrvrf2.c', 'rfp'],     # RFP conversion roundtrips
  'ddrvrf3': ['test_ddrvrf3.c', 'rfp'],     # DTFSM (RFP triangular solve)
  'ddrvrf4': ['test_ddrvrf4.c', 'rfp'],     # DSFRK (RFP rank-k update)
  'ddrgev': ['test_ddrgev.c', 'eigen'],      # Generalized eigenvalue (DGGEV)
  'ddrgev3': ['test_ddrgev3.c', 'eigen'],    # Generalized eigenvalue (DGGEV3)
  'ddrgvx': ['test_ddrgvx.c', 'eigen'],     # Generalized eigenvalue expert (DGGEVX)
  'ddrges': ['test_ddrges.c', 'eigen'],       # Generalized Schur form (DGGES)
  'ddrges3': ['test_ddrges3.c', 'eigen'],     # Generalized Schur form (DGGES3)
  'dgges3_scaling': ['test_dgges3_scaling.c', 'eigen'],  # DGGES3 QZ regressions (DLAQZ0/DLAQZ4)
  'dlaqz3_window': ['test_dlaqz3_window.c', 'eigen'],
  'dorcsd_work': ['test_dorcsd_work.c', 'eigen'],
  'dlaexc_bounds': ['test_dlaexc_bounds.c', 'eigen'],
  'dtrsyl3_swork': ['test_dtrsyl3_swork.c', 'eigen'],
  'dgesvj_emptsw': ['test_dgesvj_emptsw.c', 'eigen'],
  'dbdsvdx_split': ['test_dbdsvdx_split.c', 'svd'],
  'dsvd_range_boundaries': ['test_dsvd_range_boundaries.c', 'svd'],  # RANGE='V' endpoints (upstream issue 1492)
  'dbdsdc_compact': ['test_dbdsdc_compact.c', 'svd'],
  'dgejsv_l2pert': ['test_dgejsv_l2pert.c', 'svd'],
  'dgsvj0_sweeps': ['test_dgsvj0_sweeps.c', 'svd'],
  'dgesvdq_query': ['test_dgesvdq_query.c', 'svd'],
  'dgesvd_lwork': ['test_dgesvd_lwork.c', 'svd'],
  'dgelsy_nan': ['test_dgelsy_nan.c', 'ls'],
  'dls_nan': ['test_dls_nan.c', 'ls'],  # NaN/Inf in xGELSD, xLALSD and B (upstream PR 1382)
  'dstevx_scaling': ['test_dstevx_scaling.c', 'eigen'],
  'dstein_unconverged': ['test_dstein_unconverged.c', 'eigen'],
  'dstedc_deflate': ['test_dstedc_deflate.c', 'eigen'],
  'dstedc_merge': ['test_dstedc_merge.c', 'eigen'],
  'dstemr_range': ['test_dstemr_range.c', 'eigen'],
  'dstebz_discard': ['test_dstebz_discard.c', 'eigen'],
  'dgeqp3_fixed': ['test_dgeqp3_fixed.c', 'qr'],
  'dgeqp3rk_lwork': ['test_dgeqp3rk_lwork.c', 'qr'],
  'dtgsen_lwork': ['test_dtgsen_lwork.c', 'eigen'],
  'dsytrf_bounds': ['test_dsytrf_bounds.c', 'symmetric'],
  'dtprfb_rowfwd': ['test_dtprfb_rowfwd.c', 'qr'],
  'dlarf_incv': ['test_dlarf_incv.c', 'qr'],
  'dlarft': ['test_dlarft.c', 'qr'],
  'dlaed4_overshoot': ['test_dlaed4_overshoot.c', 'eigen'],
  'dgeev_nan': ['test_dgeev_nan.c', 'eigen'],
  'dquick_return': ['test_dquick_return.c', 'eigen'],
  'dbbcsd_restart': ['test_dbbcsd_restart.c', 'eigen'],
  'dbbcsd_noconv': ['test_dbbcsd_noconv.c', 'eigen'],
  'dsgesv_nrhs0': ['test_dsgesv_nrhs0.c', 'solve'],
  'dgeqrf_work': ['test_dgeqrf_work.c', 'qr'],
  'ddrgsx': ['test_ddrgsx.c', 'eigen'],      # Generalized Schur form expert (DGGESX)
  'ddrvsg': ['test_ddrvsg.c', 'eigen'],      # Generalized symmetric eigenvalue (DSYGV/DSPGV/DSBGV)
  'ddrvsg2stg': ['test_ddrvsg2stg.c', 'eigen'],  # 2-stage generalized symmetric eigenvalue (DSYGV_2STAGE)
}

# Build and register double precision test drivers
foreach name, info : lapack_tests_d
  src = info[0]
  suite = info[1]

  exe = executable('test_' + name,
    src,
    include_directories: test_inc_d,
    dependencies: [verify_dep_d, cmocka_dep],
  )

  test(name, exe,
    suite: suite,
    timeout: 120,
    is_parallel: true,
    protocol: 'tap',
    env: test_env,
  )
endforeach

# Smoke tests
subdir('smoke')
