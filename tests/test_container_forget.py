from __future__ import annotations

import os
import unittest

from tools.check_container_forget import FORGOTTEN_NAME, is_reachable, run_check

OPT_IN_VARIABLE = "RUN_CONTAINER_TESTS"


@unittest.skipUnless(
    os.environ.get(OPT_IN_VARIABLE) == "1" and is_reachable(),
    f"resets the live container; set {OPT_IN_VARIABLE}=1 (never during a harness run) to include this check",
)
class ContainerForgetTest(unittest.TestCase):
    def test_forgotten_name_is_gone_from_the_container_database_bytes_and_answers(self) -> None:
        before, after, answer = run_check()
        self.assertGreater(before, 0, "the name must be visible before the forget or the check proves nothing")
        self.assertEqual(after, 0)
        self.assertNotIn(FORGOTTEN_NAME.lower(), answer.lower())


if __name__ == "__main__":
    unittest.main()
