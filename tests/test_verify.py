import resource
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = """
#include "verify.hpp"
#include <cstring>

int main(int argc, char** argv) {
    int actual[] = {1, 2, 3};
    int expected[] = {1, 2, 3};
    if (argc > 1) {
        if (std::strcmp(argv[1], "equal") == 0) {
            expected[1] = 7;
            verify::equal(actual, expected);
        } else if (std::strcmp(argv[1], "near") == 0) {
            float values[] = {1.0f, 2.0f};
            verify::all_near(values, 1.0f, 0.5f);
        } else {
            verify::require(false);
        }
        return 0;
    }
    verify::equal(actual, expected);
    verify::equal(actual, expected, 2);
    verify::generated(actual, [](int i) { return i + 1; });
    verify::generated(actual + 1, 2, [](int i) { return i + 2; });
    int constant[] = {7, 7};
    verify::all_equal(constant, 7);
    verify::all_equal(constant, 2, 7);
    verify::all_of(actual, [](int value) { return value > 0; });
    verify::check_indices(3, [&](int i) { return actual[i] == i + 1; });
    verify::check_indices(1, 3, [&](int row, int col) { return row == 0 && actual[col] == col + 1; });
    float values[] = {1.0f, 1.01f};
    verify::all_near(values, 1.0f, 0.1f);
}
"""


def no_core_dump():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


@unittest.skipUnless(shutil.which("c++"), "C++ compiler unavailable")
class VerifyHeaderTests(unittest.TestCase):
    def test_header_passes_and_reports_mismatch_in_release_build(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "verify.cpp"
            binary = Path(folder) / "verify-test"
            source.write_text(SOURCE)
            subprocess.run(
                ["c++", "-std=c++17", "-DNDEBUG", "-Wall", "-Wextra", "-Werror",
                 "-I", str(ROOT / "include"), str(source), "-o", str(binary)], check=True
            )
            subprocess.run([str(binary)], check=True)
            for case in ("equal", "near", "require"):
                with self.subTest(case=case):
                    failed = subprocess.run(
                        [str(binary), case], capture_output=True, text=True, preexec_fn=no_core_dump
                    )
                    self.assertNotEqual(failed.returncode, 0)
                    self.assertIn("Verification failed", failed.stderr)
