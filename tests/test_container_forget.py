from __future__ import annotations

import unittest

from tools.check_container_forget import FORGOTTEN_NAME, is_reachable, run_check


@unittest.skipUnless(is_reachable(), "no container answering; run docker compose up --build -d to include this check")
class ContainerForgetTest(unittest.TestCase):
    def test_forgotten_name_is_gone_from_the_container_database_bytes_and_answers(self) -> None:
        before, after, answer = run_check()
        self.assertGreater(before, 0, "the name must be visible before the forget or the check proves nothing")
        self.assertEqual(after, 0)
        self.assertNotIn(FORGOTTEN_NAME.lower(), answer.lower())


if __name__ == "__main__":
    unittest.main()
