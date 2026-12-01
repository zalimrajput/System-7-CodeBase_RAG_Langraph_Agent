import unittest
from unittest.mock import patch

import agent
import intent_router

FILE_PATHS = [
    "README.md",
    "backend/agent.py",
    "backend/auth.py",
    "config/settings.json",
    "frontend/app/page.tsx",
    "frontend/lib/api.ts",
]


def chunk(path, start, lines, **extra):
    return {
        "id": f"chunk:{path}:{start}",
        "file_path": path,
        "line_number": start,
        "content": "\n".join(lines),
        **extra,
    }


class IntentDetectionTests(unittest.TestCase):
    def detect(self, question):
        return intent_router.detect_intent(question, FILE_PATHS)

    def test_index_metadata_questions_are_direct(self):
        for question in (
            "show the indexed metadata",
            "how many files are indexed?",
            "what is the embedding coverage?",
            "indexing status",
        ):
            with self.subTest(question=question):
                routing = self.detect(question)
                self.assertEqual(routing["intent"], "metadata")
                self.assertFalse(routing["requires_llm"])
                self.assertEqual(routing["route"], "direct_db")

    def test_how_many_files_in_a_folder_is_not_index_metadata(self):
        self.assertNotEqual(self.detect("how many files are in the frontend folder")["intent"], "metadata")

    def test_folder_and_file_listings_are_direct(self):
        self.assertEqual(self.detect("list the main folders")["intent"], "folder_listing")
        self.assertEqual(
            self.detect("what is the repository structure")["intent"],
            "folder_listing",
        )
        self.assertEqual(
            self.detect("show all files available in frontend folder")["intent"],
            "directory_listing",
        )
        self.assertEqual(
            self.detect("show all files available in frontend folder")["directories"],
            ["frontend"],
        )
        self.assertEqual(self.detect("list all files in the backend")["intent"], "directory_listing")
        self.assertEqual(self.detect("show all files")["intent"], "file_listing")

    def test_listing_filtered_by_behaviour_routes_to_the_agent(self):
        for question in (
            "show all files that handle authentication",
            "list all files in the backend that import app",
        ):
            with self.subTest(question=question):
                self.assertEqual(self.detect(question)["intent"], "agent")

    def test_listing_with_a_requested_explanation_stays_on_the_agent(self):
        routing = self.detect("List all the main folders and their purposes")
        self.assertEqual(routing["intent"], "agent")
        self.assertTrue(routing["requires_llm"])

    def test_complete_file_content_is_direct(self):
        routing = self.detect("show backend/auth.py")
        self.assertEqual(routing["intent"], "file_content")
        self.assertEqual(routing["file_path"], "backend/auth.py")
        self.assertFalse(routing["requires_llm"])

    def test_unindexed_file_is_still_a_deterministic_answer(self):
        routing = self.detect("show missing.py")
        self.assertEqual(routing["intent"], "file_content")
        self.assertIsNone(routing["file_path"])
        self.assertEqual(routing["file_reference"], "missing.py")

    def test_explaining_a_file_routes_to_the_agent(self):
        self.assertEqual(
            self.detect("explain the responsibilities of backend/agent.py")["intent"],
            "agent",
        )

    def test_mentioned_filename_with_spaces_is_resolved_from_the_index(self):
        routing = intent_router.detect_intent(
            "Show the complete Svm Clustring.md file.",
            ["notes/Neural Networks.md", "docs/Svm Clustring.md", "backend/auth.py"],
        )
        self.assertEqual(routing["intent"], "file_content")
        self.assertEqual(routing["file_path"], "docs/Svm Clustring.md")
        self.assertEqual(routing["file_reference"], "Svm Clustring.md")
        self.assertEqual(routing["file_candidates"], [])

    def test_mentioned_filename_matching_ignores_case_and_extra_spaces(self):
        paths = ["notes/Neural Networks.md"]
        for question in (
            "show neural  networks.md",
            "SHOW NEURAL NETWORKS.MD",
            "show Neural Networks.md contents",
        ):
            with self.subTest(question=question):
                routing = intent_router.detect_intent(question, paths)
                self.assertEqual(routing["intent"], "file_content")
                self.assertEqual(routing["file_path"], "notes/Neural Networks.md")

    def test_filename_containing_an_explanation_word_is_still_a_direct_read(self):
        # "networks" contains "work" and "show docs/app.py" contains "how do".
        routing = intent_router.detect_intent("show docs/app.py", ["docs/app.py"])
        self.assertEqual(routing["intent"], "file_content")
        self.assertEqual(routing["file_path"], "docs/app.py")

    def test_full_relative_path_wins_over_a_matching_basename(self):
        paths = ["docs/guide.md", "legacy/guide.md"]
        routing = intent_router.detect_intent("show legacy/guide.md", paths)
        self.assertEqual(routing["file_path"], "legacy/guide.md")

    def test_duplicate_basename_is_resolved_by_the_named_folder(self):
        paths = ["docs/guide.md", "legacy/guide.md"]
        routing = intent_router.detect_intent("show guide.md from legacy", paths)
        self.assertEqual(routing["intent"], "file_content")
        self.assertEqual(routing["file_path"], "legacy/guide.md")
        self.assertEqual(routing["file_candidates"], [])

    def test_duplicate_basename_without_a_folder_keeps_the_candidates(self):
        paths = ["docs/guide.md", "legacy/guide.md"]
        routing = intent_router.detect_intent("show guide.md", paths)
        self.assertEqual(routing["intent"], "file_content")
        self.assertIsNone(routing["file_path"])
        self.assertEqual(routing["file_candidates"], ["docs/guide.md", "legacy/guide.md"])

    def test_misspelled_filename_resolves_to_the_indexed_name(self):
        paths = ["notes/Svm Clustering.md", "notes/Neural Networks.md"]
        routing = intent_router.detect_intent(
            "Show the complete Svm Clustring.md file.", paths
        )
        self.assertEqual(routing["intent"], "file_content")
        self.assertEqual(routing["file_path"], "notes/Svm Clustering.md")
        self.assertEqual(routing["file_candidates"], [])

    def test_near_miss_needs_the_whole_name_not_just_some_words(self):
        paths = ["notes/Neural Networks.md"]
        routing = intent_router.detect_intent("show the networks diagram.md", paths)
        self.assertIsNone(routing["file_path"])
        self.assertEqual(routing["file_candidates"], [])

    def test_duplicate_name_reached_by_a_typo_asks_for_clarification(self):
        paths = ["docs/Svm Clustering.md", "legacy/Svm Clustering.md"]
        routing = intent_router.detect_intent("show Svm Clustring.md", paths)
        self.assertIsNone(routing["file_path"])
        self.assertEqual(
            routing["file_candidates"],
            ["docs/Svm Clustering.md", "legacy/Svm Clustering.md"],
        )

    def test_file_path_lookups_use_the_index(self):
        routing = self.detect("find the config files")
        self.assertEqual(routing["intent"], "file_paths")
        self.assertEqual(routing["path_matches"], ["config/settings.json"])

        routing = self.detect("where is settings.json")
        self.assertEqual(routing["intent"], "file_paths")
        self.assertEqual(routing["path_matches"], ["config/settings.json"])

    def test_symbol_location_stays_on_the_agent(self):
        self.assertEqual(self.detect("where is run_agent defined")["intent"], "agent")

    def test_explanations_and_flows_stay_on_the_agent(self):
        for question in (
            "trace the flow of a chat request",
            "how does the authentication work?",
            "show the full architecture of project",
            "which files handle authentication",
            "compare backend/auth.py and backend/agent.py",
        ):
            with self.subTest(question=question):
                routing = self.detect(question)
                self.assertEqual(routing["intent"], "agent")
                self.assertTrue(routing["requires_llm"])


class DirectAnswerTests(unittest.TestCase):
    def test_metadata_is_reported_from_the_index(self):
        routing = intent_router.detect_intent(
            "show indexed metadata", ["README.md", "backend/agent.py", "backend/auth.py"]
        )
        with (
            patch.object(
                intent_router.db,
                "get_repository",
                return_value={
                    "owner": "acme",
                    "name": "demo",
                    "default_branch": "main",
                    "indexed_commit_sha": "0123456789abcdef",
                },
            ),
            patch.object(
                intent_router.db,
                "embedding_coverage",
                return_value={"total_chunks": 10, "embedded_chunks": 9, "pending_chunks": 1},
            ),
            patch.object(
                intent_router.db,
                "latest_ingestion_job",
                return_value={"status": "completed", "progress": 100},
            ),
        ):
            result = intent_router.answer_direct(routing, "repo")

        self.assertIn("acme/demo", result["answer"])
        self.assertIn("Indexed files: 3", result["answer"])
        self.assertIn("Pending embeddings: 1", result["answer"])
        self.assertEqual(result["sources"], [])

    def test_directory_listing_uses_indexed_paths(self):
        routing = intent_router.detect_intent(
            "show all files available in frontend folder", FILE_PATHS
        )
        result = intent_router.answer_direct(routing, "repo")

        self.assertIn("frontend/app/page.tsx", result["answer"])
        self.assertIn("frontend/lib/api.ts", result["answer"])
        self.assertNotIn("backend/agent.py", result["answer"])

    def test_duplicate_basename_asks_which_file_instead_of_guessing(self):
        routing = intent_router.detect_intent(
            "show guide.md", ["docs/guide.md", "legacy/guide.md"]
        )
        with patch.object(intent_router.db, "chunks_for_file_paths") as chunks:
            result = intent_router.answer_direct(routing, "repo")

        chunks.assert_not_called()
        self.assertIn("which one did you mean", result["answer"].lower())
        self.assertIn("`docs/guide.md`", result["answer"])
        self.assertIn("`legacy/guide.md`", result["answer"])
        self.assertEqual(result["sources"], [])

    def test_file_content_returns_the_source_and_chunks(self):
        routing = intent_router.detect_intent("show backend/auth.py", FILE_PATHS)
        chunks = [chunk("backend/auth.py", 1, ["def login():", "    return True"])]
        with patch.object(intent_router.db, "chunks_for_file_paths", return_value=chunks):
            result = intent_router.answer_direct(routing, "repo")

        self.assertIn("def login():", result["answer"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["sources"][0]["file_path"], "backend/auth.py")


class RunAgentRoutingTests(unittest.TestCase):
    def test_direct_intent_never_invokes_the_graph_or_a_model(self):
        chunks = [chunk("backend/auth.py", 1, ["def login():", "    return True"])]
        with (
            patch.object(
                agent.db,
                "list_files",
                return_value=[{"file_path": "backend/auth.py"}],
            ),
            patch.object(agent.db, "chunks_for_file_paths", return_value=chunks),
            patch.object(agent.db, "create_agent_run", return_value="run-1"),
            patch.object(agent.db, "save_checkpoint") as checkpoint,
            patch.object(agent.db, "finish_agent_run") as finish,
            patch.object(agent, "get_graph") as graph,
            patch.object(agent, "_llm") as llm,
        ):
            result = agent.run_agent("repo", "show backend/auth.py", "user")

        graph.assert_not_called()
        llm.assert_not_called()
        self.assertEqual(result["intent"], "file_content")
        self.assertIn("def login()", result["answer"])
        self.assertEqual(result["tokens"], 0)
        self.assertEqual(finish.call_args.kwargs["metadata"]["route"], "direct_db")
        self.assertFalse(finish.call_args.kwargs["metadata"]["llm_used"])
        self.assertEqual(
            [call.args[1] for call in checkpoint.call_args_list],
            ["intent", "direct_retrieval", "answer"],
        )

    def test_reasoning_question_runs_the_langgraph_workflow(self):
        class FakeGraph:
            def invoke(self, initial, config):
                return {
                    **initial,
                    "answer": "It verifies tokens [backend/auth.py:4].",
                    "tokens": 12,
                    "retrieved": [chunk("backend/auth.py", 4, ["return verify(token)"])],
                }

        with (
            patch.object(
                agent.db,
                "list_files",
                return_value=[{"file_path": "backend/auth.py"}],
            ),
            patch.object(agent.db, "create_agent_run", return_value="run-2"),
            patch.object(agent.db, "save_checkpoint"),
            patch.object(agent.db, "finish_agent_run") as finish,
            patch.object(agent, "get_graph", return_value=FakeGraph()),
        ):
            result = agent.run_agent("repo", "how does authentication work?", "user")

        self.assertEqual(result["intent"], "agent")
        self.assertEqual(result["tokens"], 12)
        self.assertEqual(finish.call_args.kwargs["metadata"]["route"], "langgraph")
        self.assertTrue(finish.call_args.kwargs["metadata"]["llm_used"])
        self.assertEqual(finish.call_args.kwargs["retrieval_count"], 1)


if __name__ == "__main__":
    unittest.main()
