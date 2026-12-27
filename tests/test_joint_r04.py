"""Revision 04's joint rules (scripts/joint_r04.py): exhaustive, disjoint, no cell can be dropped."""
import json, subprocess, sys, tempfile, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import joint_r04 as J  # noqa: E402

B1 = ("CONFIRMED", "REFUTED", "INCONCLUSIVE", "NOT EVALUABLE")
B2 = ("CONFIRMED", "REFUTED", "INCONCLUSIVE", "NOT EVALUABLE")


class TestJoint(unittest.TestCase):
    def test_c1_every_combination(self):
        import itertools
        for combo in itertools.product(B1, repeat=3):
            v = dict(zip(J.CELLS_R04, combo)); j = J.joint_c1(v)
            ev = [x for x in combo if x != "NOT EVALUABLE"]
            want = "NOT EVALUABLE" if not ev else "CONFIRMED" if set(ev) == {"CONFIRMED"} else "REFUTED" if set(ev) == {"REFUTED"} else "MIXED"
            self.assertEqual(j, want)

    def test_h1_evaluable_only_where_null_refutes(self):
        for h in ("CONFIRMED", "REFUTED", "INCONCLUSIVE"):
            self.assertEqual(J.h1_effective(h, "REFUTED"), h)
            for nb in ("CONFIRMED", "INCONCLUSIVE"):
                self.assertEqual(J.h1_effective(h, nb), "NOT EVALUABLE")

    def test_c2_every_combination(self):
        import itertools
        for combo in itertools.product(B2, repeat=3):
            v = dict(zip(J.CELLS_R04, combo)); j = J.joint_c2(v)
            ev = [x for x in combo if x != "NOT EVALUABLE"]
            want = "NOT EVALUABLE" if not ev else "CONFIRMED" if set(ev) == {"CONFIRMED"} else "REFUTED" if set(ev) == {"REFUTED"} else "MIXED"
            self.assertEqual(j, want)

    def test_missing_cell_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for c in J.CELLS_R04[:2]:
                (Path(d) / c).mkdir()
                (Path(d) / c / "v.json").write_text(json.dumps({"H1": {"verdict": "CONFIRMED"}, "H2": {"verdict": "REFUTED"},
                                                                "H1_null": {"branch_on_null": "REFUTED"}}))
            r = subprocess.run([sys.executable, str(HERE.parent / "scripts/joint_r04.py"), "--cells-root", d, "--name", "v.json",
                                "--out", str(Path(d) / "j.json")], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("missing cell verdicts", r.stderr)


if __name__ == "__main__":
    unittest.main()
