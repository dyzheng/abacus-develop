# 2026-12-15 CPU AddressSanitizer build: tests + Fe2 SCF

## Test plan

Build CPU with `-DENABLE_ASAN=ON` (with `ENABLE_FLOAT_FFTW=ON`), run the 7
XC/charge/mixing unit tests and a small Fe2 single/double r2SCAN-L SCF under
AddressSanitizer + LeakSanitizer to find host-side memory errors/leaks.

## Test setup

- `accel` worktree (HEAD `3a9a0afe5`), `build_cpu_asan`:
  `CMAKE_BUILD_TYPE=RelWithDebInfo`, `USE_CUDA=OFF`, `ENABLE_FLOAT_FFTW=ON`,
  `ENABLE_ASAN=ON`, `BUILD_TESTING=ON`.
- Fe2 inputs: `tests/01_PW/038_PW_NC` geometry, FR `Fe.upf`, nspin4+lspinorb,
  r2SCAN-L, ecut=20, scf_nmax=3, `device cpu`, precision single and double.

## Findings from ASan

### Real production leaks found and fixed

1. `Charge_Mixing::~Charge_Mixing()` did not delete `mixing_tau_obj`
   (allocated in `init_mixing()` by the independent-tau mixer). Leaks in
   `charge_mixing` tests (line 338/346) and any nspin4 meta run.
   Fixed: delete `mixing_tau_obj` in the destructor.
2. `Charge::destroy()` did not free the per-spin arrays allocated by
   `Charge::init_final_scf()` (`rho[is]`, `rhog[is]`, `rho_save[is]`,
   `rhog_save[is]`). Fixed: when `allocate_rho_final_scf`, delete them before
   the pointer arrays (normal `allocate()` path points into `_space_*`).

### Real (test-code) ASan error fixed

3. `test_xc3.cpp`: `kvec_c_wrapper = new Vector3(...)` but destructor used
   `delete[]` -> AddressSanitizer alloc-dealloc-mismatch. Fixed to `new[]`
   and added fixture cleanup for `XCTest_GRADCORR` and `XCTest_GRADWFC`.

### Not memory-safety errors

- Remaining leaks in `XCTest_VXC` (`test_xc5.cpp` fixtures) and `libcuda.so` /
  UCX `libuct_ib.so` allocations (driver/MPI); no heap/stack/global buffer
  overflow, use-after-free, double-free, or invalid-free found anywhere.

## Results

- With `ASAN_OPTIONS=detect_leaks=0:halt_on_error=1`: 7/7 ctest pass.
- With `detect_leaks=1`: `charge_test`, `charge_mixing`, `GRADCORR`,
  `NCGGA_RADIAL`, `SCANL_LAPL`, `LAPL` pass clean; `XCTest_VXC` gtest 6/6 pass
  but LSan reports test-fixture + `libcuda`/UCX leaks only.
- Fe2 CPU ASan (single and double, scf_nmax=3): no ASan memory errors; only
  `libcuda.so` (260+20 B) and UCX `libuct_ib.so` (50600+24+56 B) leaks; ABACUS
  exited normally with `SCF NOT CONVERGED` (nmax=3) and wrote charge restart.

## Analysis

Production host-side paths exercised (charge mixing incl. new tau mixer,
charge destroy/init_final_scf, noncollinear meta XC stress/potential) are
memory-safe under ASan after the fixes; remaining leaks are in unit-test
fixtures and external WSL CUDA/UCX libraries.

## Next steps

- Optional: clean remaining `test_xc5.cpp` fixture leaks / suppress external
  leaks so `detect_leaks=1` is fully clean.
- GPU compute-sanitizer still requires a native Linux GPU machine (WSL
  sanitizer device instrumentation unsupported).
