from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

from tokenreducer.samples import CONFIG_JSON, PEOPLE_JSON

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*args: str, input_text: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tokenreducer", *args],
        input=input_text,
        text=True,
        capture_output=True,
        cwd=ROOT,
    )


class CliTests(unittest.TestCase):
    def test_compress_stdout_is_payload(self) -> None:
        proc = run("compress", "--tokenizer", "heuristic", input_text=CONFIG_JSON)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertLess(len(proc.stdout), len(CONFIG_JSON))
        self.assertIn("tokens", proc.stderr)

    def test_embed_then_decompress(self) -> None:
        proc = run(
            "compress",
            "--tokenizer",
            "heuristic",
            "--embed",
            "--quiet",
            input_text=PEOPLE_JSON,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(proc.stdout.startswith("TR1:"))
        restored = run("decompress", input_text=proc.stdout)
        self.assertEqual(restored.returncode, 0, restored.stderr)
        self.assertEqual(
            json.loads(restored.stdout), json.loads(PEOPLE_JSON)
        )

    def test_manifest_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = os.path.join(tmp, "m.json")
            proc = run(
                "compress",
                "--tokenizer",
                "heuristic",
                "--quiet",
                "--manifest",
                manifest_path,
                input_text=CONFIG_JSON,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            restored = run(
                "decompress",
                "--manifest",
                manifest_path,
                input_text=proc.stdout,
            )
            self.assertEqual(restored.returncode, 0, restored.stderr)
            self.assertEqual(json.loads(restored.stdout), json.loads(CONFIG_JSON))

    def test_pack_and_unpack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            packed = os.path.join(tmp, "data.trb")
            proc = run(
                "compress",
                "--tokenizer",
                "heuristic",
                "--quiet",
                "--pack",
                "gzip",
                "--out",
                packed,
                input_text=PEOPLE_JSON,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(os.path.exists(packed))
            restored = run("decompress", "--packed", packed)
            self.assertEqual(restored.returncode, 0, restored.stderr)
            self.assertEqual(json.loads(restored.stdout), json.loads(PEOPLE_JSON))

    def test_inspect_json(self) -> None:
        proc = run(
            "inspect",
            "--tokenizer",
            "heuristic",
            "--json",
            input_text=CONFIG_JSON,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = json.loads(proc.stdout)
        self.assertTrue(any(row["format"] == "toml" for row in rows))

    def test_bench(self) -> None:
        proc = run("bench", "--tokenizer", "heuristic")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("total", proc.stdout)

    def test_codecs(self) -> None:
        proc = run("codecs")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("identity", proc.stdout)
        self.assertIn("toml", proc.stdout)


if __name__ == "__main__":
    unittest.main()
