from __future__ import annotations

import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class OfflineTests(unittest.TestCase):
    def test_core_import_does_not_load_the_llm_client(self) -> None:
        # The compressor must remain usable without any model or network
        # client. ``tokenreducer.llm`` is only imported by ``tokenreducer eval``.
        code = (
            "import sys, tokenreducer; "
            "assert 'tokenreducer.llm' not in sys.modules, "
            "sorted(m for m in sys.modules if m.startswith('tokenreducer')); "
            "print(tokenreducer.compress('{\"a\":1,\"b\":2}', "
            "tokenizer='heuristic').matches('{\"a\":1,\"b\":2}'))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip(), "True")


if __name__ == "__main__":
    unittest.main()
