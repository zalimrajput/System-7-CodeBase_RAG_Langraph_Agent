import os
import unittest
from contextlib import contextmanager
from unittest.mock import patch

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test")

import app


class FakeCursor:
    def __init__(self):
        self.statements = []

    def execute(self, query, params=()):
        self.statements.append((query, params))

    def fetchall(self):
        return [{"content": "unchanged", "embedding": "[0.1,0.2]"}]


class AppChunkResumeTests(unittest.TestCase):
    def test_file_chunk_replacement_preserves_only_unchanged_successful_vectors(self):
        cursor = FakeCursor()

        @contextmanager
        def fake_db():
            yield cursor

        with (
            patch.object(app, "db", fake_db),
            patch.object(app.psycopg2.extras, "execute_values") as execute_values,
        ):
            app.replace_file_code_chunks(
                "repo",
                "file",
                [
                    (0, 1, "unchanged", None),
                    (1, 5, "new", [0.3, 0.4]),
                    (2, 9, "retry-failed", None),
                ],
            )

        self.assertIn("SELECT content, embedding::text AS embedding", cursor.statements[0][0])
        self.assertEqual(
            cursor.statements[1],
            ("DELETE FROM code_chunks WHERE file_id = %s", ("file",)),
        )
        self.assertEqual(
            execute_values.call_args.args[2],
            [
                ("repo", "file", 0, 1, "unchanged", "[0.1,0.2]"),
                ("repo", "file", 1, 5, "new", "[0.3,0.4]"),
                ("repo", "file", 2, 9, "retry-failed", None),
            ],
        )


if __name__ == "__main__":
    unittest.main()
