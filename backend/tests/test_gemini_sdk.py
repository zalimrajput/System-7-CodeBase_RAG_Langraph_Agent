import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost/test")

import agent
import indexer
from google.genai.errors import ClientError, ServerError
from google.genai import types


class GeminiSdkTests(unittest.TestCase):
    def setUp(self):
        # Model cooldowns are process-wide state; a test that exhausts a model
        # must not change which models the next test sees.
        self._cooldowns = dict(agent._model_cooldowns)
        agent._model_cooldowns.clear()

    def tearDown(self):
        agent._model_cooldowns.clear()
        agent._model_cooldowns.update(self._cooldowns)

    def test_source_fallback_renders_markdown_as_markdown(self):
        markdown = agent._format_source_chunk(
            {
                "file_path": "README.md",
                "line_number": 1,
                "content": "# Project overview",
            }
        )
        code = agent._format_source_chunk(
            {
                "file_path": "main.py",
                "line_number": 1,
                "content": "print('hello')",
            }
        )

        self.assertIn("# Project overview", markdown)
        self.assertNotIn("```", markdown)
        self.assertIn("```text", code)

    def test_answer_without_model_returns_the_indexed_source(self):
        hit = {
            "id": "source",
            "file_path": "backend/database.py",
            "line_number": 10,
            "content": "engine = create_engine(url)",
        }
        state = {
            "question": "Where is the database configured?",
            "repo_id": "repo",
            "run_id": "run",
            "retrieved": [hit],
            "question_plan": {"question_type": "concept", "required_evidence": []},
        }

        with (
            patch.object(agent, "_llm", return_value=None),
            patch.object(agent.db, "save_checkpoint"),
        ):
            result = agent.answer_node(state)

        self.assertNotIn("couldn't verify", result["answer"])
        self.assertIn("engine = create_engine(url)", result["answer"])
        self.assertIn("[backend/database.py:10]", result["answer"])
        self.assertFalse(result["answer_needs_verification"])

    def test_answer_without_model_quotes_the_chunk_holding_the_named_symbol(self):
        # The definition the question names lives in the second chunk, so the
        # source answer must not quote the file's first chunk instead.
        chunks = [
            {
                "id": "chunk-1",
                "file_path": "backend/pdf_extractor.py",
                "line_number": 1,
                "content": "import os\n\nclass ImageContent:\n    pass",
            },
            {
                "id": "chunk-2",
                "file_path": "backend/pdf_extractor.py",
                "line_number": 299,
                "content": "def extract_generic(data: bytes):\n    return data",
            },
        ]
        state = {
            "question": "what does extract_generic do",
            "repo_id": "repo",
            "run_id": "run",
            "retrieved": chunks,
            "question_plan": {
                "question_type": "symbol",
                "required_evidence": [],
                "requested_symbols": [
                    {
                        "name": "extract_generic",
                        "qualified_name": "extract_generic",
                        "file_path": "backend/pdf_extractor.py",
                        "start_line": 299,
                        "end_line": 300,
                    }
                ],
            },
        }

        with (
            patch.object(agent, "_llm", return_value=None),
            patch.object(agent.db, "save_checkpoint"),
        ):
            result = agent.answer_node(state)

        answer = result["answer"]
        self.assertIn("def extract_generic(data: bytes):", answer)
        self.assertIn("[backend/pdf_extractor.py:299]", answer)
        self.assertNotIn("class ImageContent:", answer)

    def test_file_content_request_returns_full_indexed_file_without_llm(self):
        chunks = [
            {
                "id": "chunk-1",
                "file_path": "backend/auth.py",
                "chunk_index": 0,
                "line_number": 1,
                "content": "def hash_password():\n    return 'hashed'\n\ndef verify_password():",
            },
            {
                "id": "chunk-2",
                "file_path": "backend/auth.py",
                "chunk_index": 1,
                "line_number": 4,
                "content": "def verify_password():\n    return 'valid'",
            },
        ]
        state = {
            "question": "show authentication code file",
            "repo_id": "repo",
            "run_id": "run",
            "file_content_request": True,
            "retrieved": [chunks[0]],
        }

        with (
            patch.object(agent.db, "chunks_for_file_paths", return_value=chunks) as get_chunks,
            patch.object(agent.db, "save_checkpoint"),
            patch.object(agent, "_llm") as llm,
        ):
            result = agent.answer_node(state)

        get_chunks.assert_called_once_with("repo", ["backend/auth.py"])
        llm.assert_not_called()
        self.assertEqual(result["answer"].count("def verify_password():"), 1)
        self.assertIn("return 'valid'", result["answer"])
        self.assertEqual(result["retrieved"], chunks)

    def test_explicit_file_request_retrieves_named_file_not_semantic_match(self):
        chunks = [
            {
                "id": "auth-1",
                "file_path": "backend/auth.py",
                "chunk_index": 0,
                "line_number": 1,
                "content": "def create_access_token(user_id):\n    return 'token'",
            },
        ]
        with (
            patch.object(agent.db, "list_files", return_value=[
                {"file_path": "README.md"},
                {"file_path": "backend/auth.py"},
            ]),
            patch.object(agent.db, "chunks_for_file_paths", return_value=chunks) as get_chunks,
            patch.object(agent.db, "similarity_search") as similarity_search,
            patch.object(agent.indexer, "embed_query") as embed_query,
            patch.object(agent.db, "save_checkpoint"),
        ):
            result = agent.retrieve_node(
                {
                    "question": "show auth.py file",
                    "repo_id": "repo",
                    "pending": ["show auth.py file"],
                    "attempts": 0,
                    "retrieved": [],
                    "notes": [],
                    "file_content_request": True,
                }
            )

        get_chunks.assert_called_once_with("repo", ["backend/auth.py"])
        similarity_search.assert_not_called()
        embed_query.assert_not_called()
        self.assertEqual(len(result["retrieved"]), 1)
        self.assertEqual(result["retrieved"][0]["id"], "auth-1")
        self.assertEqual(result["requested_file_path"], "backend/auth.py")

    def test_technical_question_about_file_uses_that_files_full_chunks(self):
        question = "What does auth.py handle?"
        chunks = [
            {
                "id": "auth-1",
                "file_path": "backend/auth.py",
                "chunk_index": 0,
                "line_number": 1,
                "content": "def create_access_token(user_id):\n    return 'token'",
            },
            {
                "id": "auth-2",
                "file_path": "backend/auth.py",
                "chunk_index": 1,
                "line_number": 4,
                "content": "def decode_token(token):\n    return user_id",
            },
        ]
        with (
            patch.object(agent.db, "list_files", return_value=[
                {"file_path": "README.md"},
                {"file_path": "backend/auth.py"},
            ]),
            patch.object(agent.db, "chunks_for_file_paths", return_value=chunks) as get_chunks,
            patch.object(agent.db, "similarity_search") as similarity_search,
            patch.object(agent.indexer, "embed_query") as embed_query,
            patch.object(agent.db, "save_checkpoint"),
            patch.object(agent, "_llm", return_value="It creates and decodes tokens.") as llm,
        ):
            state = agent.retrieve_node(
                {
                    "question": question,
                    "repo_id": "repo",
                    "pending": [question],
                    "attempts": 0,
                    "retrieved": [],
                    "notes": [],
                }
            )
            result = agent.answer_node(state)

        get_chunks.assert_called_once_with("repo", ["backend/auth.py"])
        similarity_search.assert_not_called()
        embed_query.assert_not_called()
        self.assertEqual(result["answer"], "It creates and decodes tokens.")
        prompt = llm.call_args.args[0]
        self.assertIn("def create_access_token", prompt)
        self.assertIn("def decode_token", prompt)

    def test_creates_client_from_the_maintained_sdk(self):
        previous_client = indexer._genai_client
        previous_ready = indexer._genai_ready
        try:
            with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
                client = indexer._genai()

            self.assertIsNotNone(client)
            self.assertTrue(hasattr(client, "models"))
        finally:
            indexer._genai_client = previous_client
            indexer._genai_ready = previous_ready

    def test_chat_uses_google_genai_client_and_configured_timeout(self):
        response = SimpleNamespace(text="Grounded answer")
        generate_content = Mock(return_value=response)
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

        with (
            patch.object(agent.indexer, "_genai", return_value=client),
            patch.object(agent, "_openrouter_llm") as openrouter,
        ):
            result = agent._llm("Explain this code")

        self.assertEqual(result, "Grounded answer")
        openrouter.assert_not_called()
        kwargs = generate_content.call_args.kwargs
        self.assertEqual(kwargs["model"], agent.CHAT_MODEL)
        self.assertEqual(kwargs["contents"], "Explain this code")
        self.assertEqual(kwargs["config"].http_options.timeout, agent.GEMINI_TIMEOUT * 1000)

    def test_chat_retries_gemini_gateway_timeout_once(self):
        response = SimpleNamespace(text="Recovered answer")
        generate_content = Mock(
            side_effect=[
                ServerError(504, {"error": {"message": "deadline expired"}}),
                response,
            ]
        )
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

        with (
            patch.object(agent.indexer, "_genai", return_value=client),
            patch.object(agent, "_openrouter_llm") as openrouter,
            patch.object(agent.time, "sleep"),
        ):
            result = agent._llm("Explain this code")

        self.assertEqual(result, "Recovered answer")
        self.assertEqual(generate_content.call_count, 2)
        openrouter.assert_not_called()

    def test_chat_retries_with_a_larger_budget_when_gemini_hits_the_output_limit(self):
        truncated = SimpleNamespace(
            text="` are not present in the provided source lines and could not",
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="MAX_TOKENS"))],
        )
        complete = SimpleNamespace(
            text="The full explanation [backend/auth.py:32].",
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))],
        )
        generate_content = Mock(side_effect=[truncated, complete])
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

        with (
            patch.object(agent.indexer, "_genai", return_value=client),
            patch.object(agent, "GEMINI_MAX_TOKENS", 2048),
            patch.object(agent, "_openrouter_llm") as openrouter,
        ):
            result = agent._llm("Explain this code")

        self.assertEqual(result, "The full explanation [backend/auth.py:32].")
        budgets = [
            call.kwargs["config"].max_output_tokens
            for call in generate_content.call_args_list
        ]
        self.assertEqual(budgets, [2048, 4096])
        openrouter.assert_not_called()

    def test_chat_never_returns_a_fragment_truncated_by_the_output_limit(self):
        truncated = SimpleNamespace(
            text="` are not present in the provided source lines",
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="MAX_TOKENS"))],
        )
        generate_content = Mock(return_value=truncated)
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

        with (
            patch.object(agent.indexer, "_genai", return_value=client),
            patch.object(agent, "_openrouter_llm", return_value="OpenRouter answer"),
            patch.object(agent, "GEMINI_CHAT_MODELS", ["gemini-3.8-flash"]),
        ):
            result = agent._llm("Explain this code")

        self.assertEqual(result, "OpenRouter answer")

    def test_chat_retries_gemini_service_unavailable_once(self):
        response = SimpleNamespace(text="Recovered answer")
        generate_content = Mock(
            side_effect=[
                ServerError(503, {"error": {"message": "temporarily unavailable"}}),
                response,
            ]
        )
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

        with (
            patch.object(agent.indexer, "_genai", return_value=client),
            patch.object(agent, "_openrouter_llm") as openrouter,
            patch.object(agent.time, "sleep"),
        ):
            result = agent._llm("Explain this code")

        self.assertEqual(result, "Recovered answer")
        self.assertEqual(generate_content.call_count, 2)
        openrouter.assert_not_called()

    def test_chat_falls_back_to_openrouter_after_gemini_failures(self):
        generate_content = Mock(
            side_effect=[
                ServerError(503, {"error": {"message": "temporarily unavailable"}}),
                ServerError(504, {"error": {"message": "deadline expired"}}),
            ]
        )
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

        with (
            patch.object(agent.indexer, "_genai", return_value=client),
            patch.object(agent, "GEMINI_CHAT_MODELS", ["gemini-3.8-flash"]),
            patch.object(agent, "_openrouter_llm", return_value="OpenRouter answer") as openrouter,
            patch.object(agent.time, "sleep"),
        ):
            result = agent._llm("Explain this code")

        self.assertEqual(result, "OpenRouter answer")
        self.assertEqual(generate_content.call_count, 2)
        openrouter.assert_called_once_with("Explain this code")

    def test_chat_tries_the_next_gemini_model_after_a_gateway_timeout(self):
        response = SimpleNamespace(text="Answer from the second model")
        generate_content = Mock(
            side_effect=[
                ServerError(504, {"error": {"message": "deadline expired"}}),
                ServerError(504, {"error": {"message": "deadline expired"}}),
                response,
            ]
        )
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
        previous = dict(agent._model_cooldowns)
        try:
            agent._model_cooldowns.clear()
            with (
                patch.object(agent.indexer, "_genai", return_value=client),
                patch.object(
                    agent, "GEMINI_CHAT_MODELS", ["gemini-3.8-flash", "gemini-3.5-flash"]
                ),
                patch.object(agent, "_openrouter_llm") as openrouter,
                patch.object(agent.time, "sleep"),
            ):
                result = agent._llm("Explain this code")

            self.assertEqual(result, "Answer from the second model")
            openrouter.assert_not_called()
            # A deadline on one model must not end the whole provider: the next
            # configured model gets the same question.
            self.assertEqual(
                [call.kwargs["model"] for call in generate_content.call_args_list],
                ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.5-flash"],
            )
        finally:
            agent._model_cooldowns.clear()
            agent._model_cooldowns.update(previous)

    def test_openrouter_uses_configured_free_model(self):
        response = Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": "Free model answer"}}]
        }

        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
            patch.object(agent, "OPENROUTER_MODELS", ["openrouter/free"]),
            patch.object(agent.requests, "post", return_value=response) as post,
        ):
            result = agent._openrouter_llm("Explain this code")

        self.assertEqual(result, "Free model answer")
        post.assert_called_once()
        self.assertEqual(post.call_args.kwargs["json"]["model"], "openrouter/free")

    def test_chat_tries_the_next_gemini_model_when_one_hits_its_quota(self):
        response = SimpleNamespace(text="Answer from the second model")
        generate_content = Mock(
            side_effect=[
                ClientError(
                    429,
                    {
                        "error": {
                            "code": 429,
                            "message": "quota",
                            "details": [{"retryDelay": "6307s"}],
                        }
                    },
                ),
                response,
            ]
        )
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
        previous = dict(agent._model_cooldowns)
        try:
            agent._model_cooldowns.clear()
            with (
                patch.object(agent.indexer, "_genai", return_value=client),
                patch.object(
                    agent,
                    "GEMINI_CHAT_MODELS",
                    ["gemini-3.8-flash", "gemini-3.5-flash"],
                ),
                patch.object(agent, "_openrouter_llm") as openrouter,
            ):
                result = agent._llm("Explain this code")

            self.assertEqual(result, "Answer from the second model")
            openrouter.assert_not_called()
            self.assertEqual(
                [call.kwargs["model"] for call in generate_content.call_args_list],
                ["gemini-3.8-flash", "gemini-3.5-flash"],
            )
            # The exhausted model is skipped until its own retry delay expires.
            self.assertFalse(agent._model_ready("gemini", "gemini-3.8-flash"))
            self.assertTrue(agent._model_ready("gemini", "gemini-3.5-flash"))
        finally:
            agent._model_cooldowns.clear()
            agent._model_cooldowns.update(previous)

    def test_chat_skips_a_model_that_is_still_cooling_down(self):
        response = SimpleNamespace(text="Answer from the second model")
        generate_content = Mock(return_value=response)
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
        previous = dict(agent._model_cooldowns)
        try:
            agent._model_cooldowns.clear()
            agent._cool_down("gemini", "gemini-3.8-flash", 900)
            with (
                patch.object(agent.indexer, "_genai", return_value=client),
                patch.object(
                    agent,
                    "GEMINI_CHAT_MODELS",
                    ["gemini-3.8-flash", "gemini-3.5-flash"],
                ),
            ):
                result = agent._llm("Explain this code")

            self.assertEqual(result, "Answer from the second model")
            self.assertEqual(
                [call.kwargs["model"] for call in generate_content.call_args_list],
                ["gemini-3.5-flash"],
            )
        finally:
            agent._model_cooldowns.clear()
            agent._model_cooldowns.update(previous)

    def test_openrouter_tries_the_next_model_after_a_rate_limit(self):
        limited = Mock(
            status_code=429,
            text='{"error": {"message": "rate limited", '
            '"metadata": {"retry_after_seconds": 30}}}',
        )
        answered = Mock(status_code=200)
        answered.json.return_value = {
            "choices": [{"message": {"content": "Second model answer"}}]
        }
        previous = dict(agent._model_cooldowns)
        try:
            agent._model_cooldowns.clear()
            with (
                patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                patch.object(
                    agent,
                    "OPENROUTER_MODELS",
                    ["openrouter/free", "openrouter/auto"],
                ),
                patch.object(
                    agent.requests, "post", side_effect=[limited, answered]
                ) as post,
            ):
                result = agent._openrouter_llm("Explain this code")

            self.assertEqual(result, "Second model answer")
            self.assertEqual(
                post.call_args.kwargs["json"]["model"], "openrouter/auto"
            )
            self.assertFalse(agent._model_ready("openrouter", "openrouter/free"))
        finally:
            agent._model_cooldowns.clear()
            agent._model_cooldowns.update(previous)

    def test_openrouter_embeddings_are_disabled_without_a_free_model(self):
        with (
            patch.object(indexer, "OPENROUTER_EMBEDDING_MODEL", ""),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
            patch.object(indexer.requests, "post") as post,
        ):
            vectors = indexer._openrouter_vectors(["chunk"])

        self.assertEqual(vectors, [None])
        post.assert_not_called()

    def test_overview_plan_does_not_require_a_model_call(self):
        with (
            patch.object(agent.db, "list_files", return_value=[{"file_path": "README.md"}]),
            patch.object(agent.db, "codebase_map", return_value=[]),
            patch.object(agent, "_llm") as llm,
            patch.object(agent.db, "save_checkpoint"),
        ):
            state = agent.plan_node(
                {"question": "What is this repository about?", "repo_id": "repo"}
            )

        self.assertEqual(state["plan"], ["What is this repository about?"])
        llm.assert_not_called()

    def test_file_content_plan_does_not_require_a_model_call(self):
        question = "show authentication code file"
        with (
            patch.object(agent.db, "list_files", return_value=[{"file_path": "backend/auth.py"}]),
            patch.object(agent.db, "codebase_map", return_value=[]),
            patch.object(agent, "_llm") as llm,
            patch.object(agent.db, "save_checkpoint"),
        ):
            state = agent.plan_node({"question": question, "repo_id": "repo"})

        self.assertTrue(state["file_content_request"])
        self.assertEqual(state["plan"], [question])
        llm.assert_not_called()

    def test_explicit_file_question_skips_model_query_planning(self):
        question = "What does auth.py handle?"
        with (
            patch.object(agent.db, "list_files", return_value=[{"file_path": "backend/auth.py"}]),
            patch.object(agent.db, "codebase_map", return_value=[]),
            patch.object(agent, "_llm") as llm,
            patch.object(agent.db, "save_checkpoint"),
        ):
            state = agent.plan_node({"question": question, "repo_id": "repo"})

        self.assertEqual(state["plan"], [question])
        llm.assert_not_called()

    def test_folder_listing_plan_sets_intent_without_a_model_call(self):
        question = "List all the main folders and their purposes"
        with (
            patch.object(
                agent.db,
                "list_files",
                return_value=[
                    {"file_path": "README.md"},
                    {"file_path": "backend/agent.py"},
                ],
            ),
            patch.object(agent.db, "codebase_map", return_value=[]),
            patch.object(agent, "_llm") as llm,
            patch.object(agent.db, "save_checkpoint"),
        ):
            state = agent.plan_node({"question": question, "repo_id": "repo"})

        self.assertTrue(state["folder_listing"])
        self.assertEqual(state["plan"], [question])
        llm.assert_not_called()

    def test_directory_file_listing_uses_indexed_paths_without_llm_or_search(self):
        question = "show all files available in frontend folder"
        files = [
            {"file_path": "README.md"},
            {"file_path": "frontend/app/page.tsx"},
            {"file_path": "frontend/lib/api.ts"},
            {"file_path": "backend/auth.py"},
        ]
        with (
            patch.object(agent.db, "list_files", return_value=files),
            patch.object(agent.db, "codebase_map", return_value=[]),
            patch.object(agent.db, "similarity_search") as similarity_search,
            patch.object(agent.indexer, "embed_query") as embed_query,
            patch.object(agent.db, "save_checkpoint"),
            patch.object(agent, "_llm") as llm,
        ):
            planned = agent.plan_node({"question": question, "repo_id": "repo"})
            state = agent.retrieve_node(
                {
                    **planned,
                    "repo_id": "repo",
                    "attempts": 0,
                    "retrieved": [],
                    "notes": [],
                }
            )
            result = agent.answer_node(state)

        self.assertTrue(planned["directory_file_listing"])
        self.assertEqual(
            state["listed_file_paths"],
            ["frontend/app/page.tsx", "frontend/lib/api.ts"],
        )
        self.assertIn("frontend/app/page.tsx", result["answer"])
        self.assertIn("frontend/lib/api.ts", result["answer"])
        self.assertNotIn("README.md", result["answer"])
        similarity_search.assert_not_called()
        embed_query.assert_not_called()
        llm.assert_not_called()

    def test_planner_generates_multiple_distinct_queries_with_question(self):
        question = "Trace chat request from frontend to database"
        with (
            patch.object(agent.db, "list_files", return_value=[]),
            patch.object(agent.db, "codebase_map", return_value=[]),
            patch.object(agent.db, "save_checkpoint"),
            patch.object(
                agent,
                "_llm",
                return_value="frontend api call\nbackend route and handler\ndatabase persistence",
            ) as llm,
        ):
            state = agent.plan_node({"question": question, "repo_id": "repo"})

        self.assertEqual(
            state["plan"],
            [
                question,
                "frontend api call",
                "backend route and handler",
                "database persistence",
            ],
        )
        self.assertEqual(state["question_plan"]["question_type"], "flow")
        self.assertEqual(len(state["pending"]), 3)
        self.assertIn("database/model layer", llm.call_args.args[0])

    def test_reflection_waits_for_all_planned_search_queries(self):
        state = {
            "question": "Trace chat request",
            "pending": ["backend route"],
            "attempts": 1,
            "retrieved": [],
        }
        with (
            patch.object(agent, "_llm") as llm,
            patch.object(agent.db, "save_checkpoint"),
        ):
            result = agent.reflect_node(state)

        self.assertFalse(result["enough"])
        self.assertEqual(result["pending"], ["backend route"])
        llm.assert_not_called()

    def test_reflection_asks_the_model_for_evidence_status_at_most_once(self):
        state = {
            "question": "Explain the review flow",
            "attempts": 1,
            "retrieved": [
                {
                    "id": "hit",
                    "file_path": "backend/routers/review.py",
                    "line_number": 1,
                    "content": "def submit_review(): ...",
                }
            ],
            "evidence_reviews": 1,
            "question_plan": {
                "question_type": "concept",
                "requested_files": [],
                "requested_symbols": [],
                "relationships": [],
                "priority_files": [],
            },
        }
        with (
            patch.object(agent, "_llm") as llm,
            patch.object(agent.db, "save_checkpoint"),
        ):
            result = agent.reflect_node(state)

        # One model review per question: free-tier calls are the scarce resource.
        llm.assert_not_called()
        self.assertTrue(result["enough"])

    def test_reranker_prefers_symbol_match_over_unrelated_rrf_hit(self):
        code_map = [
            {
                "file_path": "backend/auth.py",
                "structure": {
                    "symbols": [
                        {
                            "name": "verify_password",
                            "qualified_name": "AuthService.verify_password",
                            "signature": "verify_password(password, hash)",
                        }
                    ]
                },
            }
        ]
        hits = [
            {
                "id": "unrelated",
                "file_path": "README.md",
                "content": "Project overview",
                "rrf_score": 0.04,
            },
            {
                "id": "symbol",
                "file_path": "backend/auth.py",
                "content": "def verify_password(password, hash):",
                "rrf_score": 0.01,
            },
        ]

        with patch.object(agent.cross_encoder, "score_pairs", return_value=None):
            ranked = agent._rerank_hits("explain verify_password", hits, code_map)

        self.assertEqual(ranked[0]["id"], "symbol")

    def test_expansion_adds_imported_local_source(self):
        page_chunk = {
            "id": "page",
            "file_path": "frontend/app/page.tsx",
            "line_number": 1,
            "chunk_index": 0,
            "content": "import { chat } from '../lib/api';",
        }
        api_chunk = {
            "id": "api",
            "file_path": "frontend/lib/api.ts",
            "line_number": 1,
            "chunk_index": 0,
            "content": "export function chat() { return fetch('/api/chat'); }",
        }
        code_map = [
            {
                "file_path": "frontend/app/page.tsx",
                "structure": {
                    "imports": [{"module": "../lib/api"}],
                    "symbols": [{"name": "Page", "qualified_name": "Page"}],
                    "calls": [{"callee": "chat"}],
                },
            },
            {
                "file_path": "frontend/lib/api.ts",
                "structure": {
                    "imports": [],
                    "symbols": [{"name": "chat", "qualified_name": "chat"}],
                    "calls": [],
                },
            },
        ]
        with (
            patch.object(agent.db, "chunks_for_file_paths", return_value=[page_chunk, api_chunk]) as chunks,
            patch.object(agent.db, "save_checkpoint"),
        ):
            result = agent.expand_node(
                {
                    "question": "Trace the chat request",
                    "repo_id": "repo",
                    "retrieved": [page_chunk],
                    "code_map": code_map,
                }
            )

        chunks.assert_called_once_with(
            "repo",
            ["frontend/app/page.tsx", "frontend/lib/api.ts"],
        )
        self.assertEqual(
            {hit["file_path"] for hit in result["retrieved"]},
            {"frontend/app/page.tsx", "frontend/lib/api.ts"},
        )

    def test_answer_verification_falls_back_when_citation_is_outside_evidence(self):
        hit = {
            "id": "source",
            "file_path": "backend/database.py",
            "line_number": 10,
            "content": "engine = create_engine(url)",
        }
        state = {
            "question": "Where is the database configured?",
            "answer": "It uses SQLite [backend/database.py:99].",
            "context_hits": [hit],
            "answer_needs_verification": True,
        }
        with (
            patch.object(
                agent,
                "_llm",
                return_value='{"supported": true, "answer": "It uses SQLite [backend/database.py:99].", "unsupported_claims": []}',
            ),
            patch.object(agent.db, "save_checkpoint"),
        ):
            result = agent.verify_node(state)

        self.assertNotIn("It uses SQLite", result["answer"])
        self.assertIn("engine = create_engine(url)", result["answer"])
        self.assertIn("[backend/database.py:10]", result["answer"])
        self.assertFalse(result["answer_needs_verification"])

    def test_answer_verification_keeps_a_valid_draft_when_the_rewrite_cites_nothing_supplied(self):
        hit = {
            "id": "source",
            "file_path": "backend/database.py",
            "line_number": 10,
            "content": "engine = create_engine(url)",
        }
        draft = "The engine is created in this file [backend/database.py:10]."
        state = {
            "question": "Where is the database configured?",
            "answer": draft,
            "context_hits": [hit],
            "answer_needs_verification": True,
        }
        with (
            patch.object(
                agent,
                "_llm",
                return_value=json.dumps(
                    {
                        "supported": True,
                        "answer": "It is configured elsewhere [backend/database.py:99].",
                        "unsupported_claims": [],
                    }
                ),
            ),
            patch.object(agent.db, "save_checkpoint"),
        ):
            result = agent.verify_node(state)

        # A bad reviewer rewrite must not throw away an answer that already
        # cites supplied lines and replace it with raw excerpts.
        self.assertEqual(result["answer"], draft)
        self.assertFalse(result["answer_needs_verification"])

    def test_answer_verification_accepts_supported_exact_citation(self):
        hit = {
            "id": "source",
            "file_path": "backend/database.py",
            "line_number": 10,
            "content": "engine = create_engine(url)",
        }
        answer = "The engine is created in this file [backend/database.py:10]."
        state = {
            "question": "Where is the database configured?",
            "answer": answer,
            "context_hits": [hit],
            "answer_needs_verification": True,
        }
        with (
            patch.object(
                agent,
                "_llm",
                return_value=json.dumps(
                    {"supported": True, "answer": answer, "unsupported_claims": []}
                ),
            ),
            patch.object(agent.db, "save_checkpoint"),
        ):
            result = agent.verify_node(state)

        self.assertEqual(result["answer"], answer)
        self.assertFalse(result["answer_needs_verification"])

    def test_first_retrieval_runs_every_planned_query(self):
        def search(repo_id=None, embedding=None, query_text=None, top_k=None):
            return [
                {
                    "id": query_text,
                    "file_path": "backend/routers/review.py",
                    "line_number": 1,
                    "content": query_text,
                }
            ]

        with (
            patch.object(agent.indexer, "embed_query", return_value=None),
            patch.object(
                agent.db, "similarity_search", side_effect=search
            ) as similarity_search,
            patch.object(agent.db, "save_checkpoint"),
        ):
            state = agent.retrieve_node(
                {
                    "question": "Explain the review flow",
                    "repo_id": "repo",
                    "question_plan": {
                        "question_type": "flow",
                        "requested_files": [],
                        "requested_symbols": [],
                        "priority_files": [],
                        "relationships": [],
                        "exhaustive": False,
                    },
                    "plan": ["Explain the review flow", "review session", "rating"],
                    "attempts": 0,
                    "retrieved": [],
                    "notes": [],
                }
            )

        self.assertEqual(
            [call.kwargs["query_text"] for call in similarity_search.call_args_list],
            ["Explain the review flow", "review session", "rating"],
        )
        # Planned searches already ran, so reflection must not repeat them.
        self.assertEqual(state["pending"], [])
        self.assertEqual(len(state["retrieved"]), 3)

    def test_folder_retrieval_loads_a_representative_from_each_main_folder(self):
        question = "List all the main folders and their purposes"
        file_paths = [
            "README.md",
            "day-17-svm-clustering/SVM Clustering.md",
            "day-18-pca-pipelines/PCA.md",
            "day-19-neural-networks/Neural Networks.md",
        ]
        files = [{"file_path": path} for path in file_paths]
        path_hits = [
            {
                "id": path,
                "file_path": path,
                "line_number": 1,
                "content": "Representative indexed documentation",
            }
            for path in file_paths
        ]
        with (
            patch.object(agent.indexer, "embed_query", return_value=None) as embed_query,
            patch.object(agent.db, "similarity_search", return_value=[]) as similarity_search,
            patch.object(agent.db, "list_files", return_value=files),
            patch.object(agent.db, "first_chunks_for_file_paths", return_value=path_hits) as first_chunks,
            patch.object(agent.db, "save_checkpoint"),
        ):
            state = agent.retrieve_node(
                {
                    "question": question,
                    "repo_id": "repo",
                    "pending": [question],
                    "attempts": 0,
                    "retrieved": [],
                    "notes": [],
                    "exhaustive": True,
                    "folder_listing": True,
                    "overview": False,
                }
            )

        first_chunks.assert_called_once_with("repo", file_paths)
        embed_query.assert_not_called()
        similarity_search.assert_not_called()
        self.assertEqual(
            {hit["file_path"].split("/", 1)[0] for hit in state["retrieved"] if "/" in hit["file_path"]},
            {
                "day-17-svm-clustering",
                "day-18-pca-pipelines",
                "day-19-neural-networks",
            },
        )

    def test_embedding_maps_batch_to_google_genai_vectors(self):
        class FakeModels:
            def embed_content(self, *, model, contents, config):
                self.model = model
                self.contents = contents
                self.config = config
                return types.EmbedContentResponse(
                    embeddings=[
                        types.ContentEmbedding(values=[0.25] * indexer.EMBEDDING_DIM)
                        for _ in contents
                    ]
                )

        models = FakeModels()
        client = SimpleNamespace(models=models)
        with patch.object(indexer, "EMBEDDING_MODEL", "models/gemini-embedding-001"):
            vectors = indexer._gemini_vectors(client, ["file chunk"], "retrieval_document")

        self.assertEqual(models.model, "gemini-embedding-001")
        self.assertEqual(models.contents, ["file chunk"])
        self.assertEqual(models.config.task_type, "RETRIEVAL_DOCUMENT")
        self.assertEqual(models.config.output_dimensionality, indexer.EMBEDDING_DIM)
        self.assertEqual(len(vectors[0]), indexer.EMBEDDING_DIM)

    def test_embedding_retries_a_gemini_rate_limit_using_the_provider_delay(self):
        class QuotaError(Exception):
            code = 429

            def __str__(self):
                return "429 RESOURCE_EXHAUSTED; Please retry in 19s."

        vector = [0.1] * indexer.EMBEDDING_DIM
        with (
            patch.object(indexer, "_genai", return_value=object()),
            patch.object(
                indexer,
                "_gemini_vectors",
                side_effect=[QuotaError(), [vector]],
            ) as embed,
            patch.object(indexer, "_reserve_gemini_embedding_budget"),
            patch.object(indexer, "_openrouter_vectors") as openrouter,
            patch.object(indexer.time, "sleep") as sleep,
        ):
            result = indexer.embed_texts(["a small code chunk"])

        self.assertEqual(result, [vector])
        self.assertEqual(embed.call_count, 2)
        sleep.assert_called_once_with(19)
        openrouter.assert_not_called()

    def test_embedding_batches_stay_within_configured_batch_count(self):
        with patch.object(indexer, "EMBEDDING_BATCH", 2):
            batches = indexer._embedding_batches(["one", "two", "three"])

        self.assertEqual(batches, [["one", "two"], ["three"]])


if __name__ == "__main__":
    unittest.main()
