import os
import unittest
from unittest.mock import patch

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test")

import indexer


class IndexerTests(unittest.TestCase):
    def test_precreated_ingestion_job_is_marked_failed_on_early_lookup_error(self):
        with (
            patch.object(indexer.db, "get_repository", return_value=None),
            patch.object(indexer.db, "update_ingestion_job") as update_job,
            patch.object(indexer.db, "create_ingestion_job") as create_job,
        ):
            with self.assertRaisesRegex(ValueError, "not found"):
                indexer.index_repository("repo", "job-123")

        create_job.assert_not_called()
        self.assertEqual(update_job.call_args.args[0], "job-123")
        self.assertEqual(update_job.call_args.kwargs["status"], "failed")

    def test_unknown_text_extension_is_indexable(self):
        self.assertIsNone(
            indexer.file_exclusion_reason("modules/solver.customlang", 120)
        )
        self.assertIsNone(indexer.file_exclusion_reason("scripts/deploy", 120))

    def test_broad_text_indexing_keeps_configs_lockfiles_and_generated_source(self):
        self.assertIsNone(indexer.file_exclusion_reason(".prettierrc", 100))
        self.assertIsNone(indexer.file_exclusion_reason("yarn.lock", 100))
        self.assertIsNone(indexer.file_exclusion_reason("node_modules/pkg/index.js", 100))
        self.assertIsNone(indexer.file_exclusion_reason(".env.local.example", 100))
        self.assertEqual(indexer.file_exclusion_reason(".env.local", 100), "sensitive_file")
        self.assertEqual(indexer.file_exclusion_reason("assets/logo.png", 100), "binary_file")
        with patch.object(indexer, "MAX_FILE_BYTES", 100):
            self.assertEqual(
                indexer.file_exclusion_reason("modules/large.py", 101),
                "file_too_large",
            )

    def test_coverage_summary_reports_omitted_paths_and_reasons(self):
        summary = indexer._index_coverage_message(
            repository_file_count=8,
            eligible_file_count=3,
            indexed_file_count=2,
            excluded={
                "index_file_limit": {
                    "count": 1,
                    "examples": ["examples/demo.customlang"],
                },
                "file_too_large": {
                    "count": 5,
                    "examples": ["data/large.csv"],
                },
            },
            total_chunk_count=4,
            embedded_chunk_count=3,
            pending_chunk_count=1,
        )

        self.assertIn("indexed 2 of 3 eligible files", summary)
        self.assertIn("embeddings: 3/4 chunks; 1 pending", summary)
        self.assertIn("index file limit: 1", summary)
        self.assertIn("examples/demo.customlang", summary)
        self.assertIn("file too large: 5", summary)

    def test_indexing_uses_generic_file_budget_and_persists_coverage(self):
        tree = [
            {"path": "alpha/source.customlang", "size": 80, "sha": "a"},
            {"path": "beta/source.py", "size": 80, "sha": "b"},
            {"path": "assets/large.py", "size": 101, "sha": "c"},
        ]
        content = "value = 'a sufficiently long source line for chunk indexing'"

        with (
            patch.object(indexer, "MAX_FILES", 1),
            patch.object(indexer, "MAX_FILE_BYTES", 100),
            patch.object(indexer.db, "get_repository", return_value={
                "owner": "example",
                "name": "sample",
                "default_branch": "main",
            }),
            patch.object(indexer.db, "create_ingestion_job", return_value="job"),
            patch.object(indexer.db, "update_ingestion_job") as update_job,
            patch.object(indexer.db, "upsert_repository_file", return_value="file-id"),
            patch.object(indexer.db, "update_repository_file_structure"),
            patch.object(indexer.db, "get_embedded_chunk_contents", return_value=set()),
            patch.object(indexer.db, "replace_file_code_chunks"),
            patch.object(indexer.db, "prune_repository_files"),
            patch.object(indexer.db, "embedding_coverage", return_value={
                "total_chunks": 1,
                "embedded_chunks": 0,
                "pending_chunks": 1,
            }),
            patch.object(indexer.db, "set_indexed_commit"),
            patch.object(indexer.gh, "get_head_sha", return_value="head"),
            patch.object(indexer.gh, "get_tree", return_value=tree),
            patch.object(indexer.gh, "get_file_content", return_value=content),
            patch.object(indexer.gh, "list_branches", return_value=[]),
            patch.object(indexer.gh, "list_commits", return_value=[]),
            patch.object(indexer, "embed_texts", return_value=[None]),
        ):
            stats = indexer.index_repository("repo")

        self.assertEqual(stats["files"], 1)
        self.assertEqual(stats["eligible_files"], 2)
        self.assertEqual(stats["skipped_files"], 2)
        final_update = update_job.call_args_list[-1].kwargs
        self.assertEqual(final_update["status"], "completed")
        self.assertIn("index file limit", final_update["error_message"])
        self.assertIn("beta/source.py", final_update["error_message"])
        self.assertIn("file too large", final_update["error_message"])
        self.assertIn("embeddings: 0/1 chunks; 1 pending", final_update["error_message"])

    def test_zero_file_and_size_limits_include_all_readable_text_candidates(self):
        tree = [
            {"path": "src/main.py", "size": 80, "sha": "a"},
            {"path": "vendor/lib.js", "size": 80, "sha": "b"},
            {"path": "yarn.lock", "size": 80, "sha": "c"},
        ]
        content = "value = 'a sufficiently long source line for chunk indexing'"

        with (
            patch.object(indexer, "MAX_FILES", 0),
            patch.object(indexer, "MAX_FILE_BYTES", 0),
            patch.object(indexer.db, "get_repository", return_value={
                "owner": "example",
                "name": "sample",
                "default_branch": "main",
            }),
            patch.object(indexer.db, "create_ingestion_job", return_value="job"),
            patch.object(indexer.db, "update_ingestion_job"),
            patch.object(indexer.db, "upsert_repository_file", return_value="file-id"),
            patch.object(indexer.db, "update_repository_file_structure"),
            patch.object(indexer.db, "get_embedded_chunk_contents", return_value=set()),
            patch.object(indexer.db, "replace_file_code_chunks"),
            patch.object(indexer.db, "prune_repository_files"),
            patch.object(indexer.db, "embedding_coverage", return_value={
                "total_chunks": 3,
                "embedded_chunks": 0,
                "pending_chunks": 3,
            }),
            patch.object(indexer.db, "set_indexed_commit"),
            patch.object(indexer.gh, "get_head_sha", return_value="head"),
            patch.object(indexer.gh, "get_tree", return_value=tree),
            patch.object(indexer.gh, "get_file_content", return_value=content) as fetch,
            patch.object(indexer.gh, "list_branches", return_value=[]),
            patch.object(indexer.gh, "list_commits", return_value=[]),
            patch.object(indexer, "embed_texts", return_value=[None]),
        ):
            stats = indexer.index_repository("repo")

        self.assertEqual(stats["files"], 3)
        self.assertEqual(stats["eligible_files"], 3)
        self.assertEqual(fetch.call_count, 3)

    def test_reindex_skips_embedding_for_unchanged_successful_chunks(self):
        content = "value = 'a sufficiently long source line for chunk indexing'"
        tree = [{"path": "src/main.py", "size": 80, "sha": "a"}]

        with (
            patch.object(indexer, "MAX_FILES", 0),
            patch.object(indexer, "MAX_FILE_BYTES", 0),
            patch.object(indexer.db, "get_repository", return_value={
                "owner": "example",
                "name": "sample",
                "default_branch": "main",
            }),
            patch.object(indexer.db, "create_ingestion_job", return_value="job"),
            patch.object(indexer.db, "update_ingestion_job") as update_job,
            patch.object(indexer.db, "upsert_repository_file", return_value="file-id"),
            patch.object(indexer.db, "update_repository_file_structure"),
            patch.object(
                indexer.db,
                "get_embedded_chunk_contents",
                return_value={content},
            ),
            patch.object(indexer.db, "replace_file_code_chunks") as replace_chunks,
            patch.object(indexer.db, "prune_repository_files"),
            patch.object(indexer.db, "embedding_coverage", return_value={
                "total_chunks": 1,
                "embedded_chunks": 1,
                "pending_chunks": 0,
            }),
            patch.object(indexer.db, "set_indexed_commit"),
            patch.object(indexer.gh, "get_head_sha", return_value="head"),
            patch.object(indexer.gh, "get_tree", return_value=tree),
            patch.object(indexer.gh, "get_file_content", return_value=content),
            patch.object(indexer.gh, "list_branches", return_value=[]),
            patch.object(indexer.gh, "list_commits", return_value=[]),
            patch.object(indexer, "embed_texts") as embed,
        ):
            stats = indexer.index_repository("repo")

        embed.assert_not_called()
        self.assertEqual(
            replace_chunks.call_args.args[2],
            [(0, 1, content, None)],
        )
        self.assertEqual(stats["chunks"], 1)
        self.assertEqual(stats["embedded"], 1)
        self.assertEqual(stats["pending_chunks"], 0)
        self.assertIn(
            "embeddings: 1/1 chunks; 0 pending",
            update_job.call_args.kwargs["error_message"],
        )



    def test_indexing_reads_github_with_the_owning_users_token(self):
        with (
            patch.object(indexer.db, "get_repository", return_value={
                "owner": "example",
                "name": "sample",
                "default_branch": "main",
                "user_id": "user-1",
            }),
            patch.object(indexer.db, "get_github_account", return_value={
                "access_token": "user-token",
            }),
            patch.object(indexer.db, "update_ingestion_job"),
            patch.object(indexer.db, "embedding_coverage", return_value={
                "total_chunks": 0,
                "embedded_chunks": 0,
                "pending_chunks": 0,
            }),
            patch.object(indexer.gh, "get_head_sha", return_value="head") as head,
            patch.object(indexer.gh, "get_tree", return_value=[]) as tree,
        ):
            stats = indexer.index_repository("repo", "job-1")

        head.assert_called_once_with("example", "sample", "main", token="user-token")
        tree.assert_called_once_with("example", "sample", "head", token="user-token")
        self.assertEqual(stats["files"], 0)

if __name__ == "__main__":
    unittest.main()
