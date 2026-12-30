"""Offline checks. Run python3 -B tools/test_dassp_profiles.py -v from the checkout."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import dassp_inputs as inputs
import dassp_profiles as profiles


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = TemporaryDirectory(prefix="dassp tests ")
        cls.addClassCleanup(scratch.cleanup)
        cls.root = Path(scratch.name).resolve()
        cls.cases = inputs.build_cases(cls.root / "cases")

    def setUp(self):
        self.work = self.root / self.id()
        self.work.mkdir()

    def test_both_methods_prepare_the_same_ten_inputs(self):
        self.assertEqual(set(profiles.CASES), set("12 15 16 18 21 26 27 28 e100 50".split()))
        for case in profiles.CASES:
            for method, mode, check in (("da", "0", "ENS_VERIFY"), ("ex", "5", "EX_RS")):
                with self.subTest(case=case, method=method):
                    recipe = profiles.profile(method, case, scf_nmax=63)
                    dest = profiles.prepare(self.work, self.cases, recipe)
                    env = json.loads((dest / "env.json").read_text())
                    self.assertEqual(env["ENS_EX"], mode)
                    self.assertGreater(float(env[check]), 0.)
                    self.assertNotIn("ENS_FROZEN", env)
                    self.assertEqual((dest / "PP_ORB").resolve(), (self.cases / "PP_ORB").resolve())
                    for name in ("STRU", "KPT"):
                        self.assertEqual((dest / name).read_bytes(), (self.cases / case / name).read_bytes())
                    text = (dest / "INPUT").read_text()
                    for key, value in (("scf_nmax", "63"), ("sc_lambda_strategy", "dassp")):
                        settings = [s.split() for s in text.splitlines() if s.startswith(key)]
                        self.assertEqual(settings, [[key, value]])

    def test_special_inputs(self):
        e100 = (self.cases / "e100" / "INPUT").read_text()
        self.assertRegex(e100, r"(?m)^ecutwfc\s+100$")
        self.assertRegex(e100, r"(?m)^mixing_beta\s+0\.2$")
        feo = (self.cases / "50" / "STRU").read_text()
        for sign in ("", "-"):
            self.assertIn(f"magmom  {sign}3.4641016151 0.0 {sign}2.0 sc 0 0 1", feo)

    def test_axis_release_is_optional_only_for_standard_e100(self):
        for strict, release in ((False, "0"), (True, "4")):
            env = profiles.profile("da", "e100", strict)["env"]
            self.assertEqual((env["ENS_AXIS"], env["ENS_START"], env["ENS_RELEASE"]), ("1", "3", release))
        for method, case in (("ex", "e100"), ("da", "12")):
            with self.assertRaises(ValueError):
                profiles.profile(method, case, strict=True)

    def test_reuse_only_unchanged_inputs_without_results(self):
        recipe = profiles.profile("da", "12")
        dest = profiles.prepare(self.work, self.cases, recipe)
        self.assertEqual(profiles.prepare(self.work, self.cases, recipe), dest)
        with self.assertRaises(FileExistsError):
            profiles.prepare(self.work, self.cases, dict(recipe, scf_nmax=5))
        log = dest / "out"
        log.write_text("existing result")
        with self.assertRaises(FileExistsError):
            profiles.prepare(self.work, self.cases, recipe)
        self.assertEqual(log.read_text(), "existing result")

    def test_numerical_changes_are_scoped_to_the_recipe(self):
        trial = profiles.profile("da", "e100")
        profiles.tune(trial, ["ABA_DASSP_BETA=2", "ENS_CAP=.5", "ENS_START=2"])
        self.assertEqual(trial["env"]["ENS_CAP"], "0.5")
        self.assertEqual(profiles.profile("da", "e100")["env"]["ENS_CAP"], "0.32")
        for item in ("ENS_START=1.5", "ENS_KKT=1", "ENS_CAP=nan", "ABA_DASSP_BETA=0", "ABA_DASSP_TAU=.5"):
            with self.assertRaises(ValueError):
                profiles.tune(profiles.profile("ex", "e100"), [item])

    def test_bad_basis_fails_before_output(self):
        (self.work / "Fe.upf").write_text("incomplete")
        with self.assertRaises(ValueError):
            inputs.build_cases(self.work / "cases", pp_orb=self.work)
        self.assertFalse((self.work / "cases").exists())

    def test_empty_run_is_not_converged_and_drops_inherited_flags(self):
        env = profiles.profile("da", "12")["env"]
        inherited = {"ENS_FROZEN": "1", "EX_AAFULL": "1"}
        with patch.dict(os.environ, inherited), patch("subprocess.run") as launch, patch("builtins.print"):
            launch.return_value.returncode = 0
            self.assertFalse(profiles.run("abacus", self.work, env))
        child = launch.call_args.kwargs["env"]
        self.assertNotIn("ENS_FROZEN", child)
        self.assertNotIn("EX_AAFULL", child)


# Allow direct execution without a test runner or ABACUS binary.
if __name__ == "__main__":
    unittest.main()
