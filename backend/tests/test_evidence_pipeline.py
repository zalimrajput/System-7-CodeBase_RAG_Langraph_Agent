import unittest
from unittest.mock import patch

import agent


def chunk(path, start, lines, **extra):
    return {
        "id": f"chunk:{path}:{start}",
        "file_path": path,
        "line_number": start,
        "content": "\n".join(lines),
        "rrf_score": 0.01,
        **extra,
    }


class FormatEvidenceTests(unittest.TestCase):
    def test_merges_overlapping_chunks_into_one_numbered_run(self):
        hits = [
            chunk("a.py", 1, [f"line_{i}" for i in range(1, 8)]),
            chunk("a.py", 5, [f"line_{i}" for i in range(5, 12)]),
        ]

        text, included = agent._format_evidence(hits)

        self.assertEqual(len(included), 1)
        self.assertEqual(included[0]["line_number"], 1)
        self.assertEqual(included[0]["end_line"], 11)
        self.assertEqual(text.count("7: line_7"), 1)
        self.assertIn("SOURCE a.py:1-11", text)

    def test_required_evidence_is_packed_first(self):
        hits = [
            chunk("low.py", 1, ["low_1", "low_2"]),
            chunk("exact.py", 40, ["def target():", "    return 1"], required=True),
        ]

        text, included = agent._format_evidence(hits)

        self.assertTrue(text.startswith("SOURCE exact.py:40-41"))
        self.assertEqual(included[0]["file_path"], "exact.py")

    def test_oversized_middle_run_does_not_drop_later_evidence(self):
        hits = [
            chunk("a.py", 1, ["a1", "a2"]),
            chunk("b.py", 1, ["b" * 500, "b2"]),
            chunk("c.py", 1, ["c1"]),
        ]

        _text, included = agent._format_evidence(hits, max_chars=160)

        self.assertEqual([hit["file_path"] for hit in included], ["a.py", "c.py"])

    def test_top_run_is_trimmed_to_a_complete_line(self):
        hits = [chunk("a.py", 1, [f"line_{i}" for i in range(1, 40)])]

        text, included = agent._format_evidence(hits, max_chars=120)

        kept = included[0]["content"].splitlines()
        self.assertEqual(kept[-1], "line_10")
        self.assertEqual(included[0]["end_line"], 10)
        self.assertTrue(text.startswith("SOURCE a.py:1-10"))
        self.assertTrue(agent._answer_citations_valid("see [a.py:10]", included))
        self.assertFalse(agent._answer_citations_valid("see [a.py:39]", included))

    def test_several_sources_in_one_bracket_are_all_checked(self):
        included = [
            {
                "file_path": "a.py",
                "line_number": 1,
                "content": "\n".join(f"line_{i}" for i in range(1, 20)),
            },
            {
                "file_path": "b.py",
                "line_number": 1,
                "content": "\n".join(f"line_{i}" for i in range(1, 20)),
            },
        ]

        self.assertTrue(
            agent._answer_citations_valid(
                "Both sides store it [a.py:10-12; b.py:4].", included
            )
        )
        self.assertFalse(
            agent._answer_citations_valid(
                "Both sides store it [a.py:10-12; b.py:99].", included
            )
        )

    def test_citation_to_a_path_with_brackets_is_parsed(self):
        included = [
            {
                "file_path": "frontend/src/app/review/[id]/page.tsx",
                "line_number": 24,
                "content": "\n".join(f"line_{i}" for i in range(24, 30)),
            }
        ]
        answer = (
            "Here is how the review page starts.\n\n"
            "It mounts and calls the API [frontend/src/app/review/[id]/page.tsx:24-26]."
        )

        self.assertTrue(agent._answer_citations_valid(answer, included))
        self.assertFalse(
            agent._answer_citations_valid(
                "It mounts [frontend/src/app/review/[id]/page.tsx:99].", included
            )
        )

    def test_only_the_opening_sentence_may_go_uncited(self):
        included = [
            {
                "file_path": "a.py",
                "line_number": 1,
                "content": "\n".join(f"line_{i}" for i in range(1, 20)),
            }
        ]
        answer = (
            "Here is the flow.\n\n"
            "The handler runs first [a.py:10].\n\n"
            "It then stores the result in the database."
        )

        self.assertFalse(agent._answer_citations_valid(answer, included))

    def test_backticked_citation_with_nested_detail_is_accepted(self):
        included = [
            {
                "file_path": "frontend/src/lib/types.ts",
                "line_number": 43,
                "content": "\n".join(f"line_{i}" for i in range(43, 50)),
            }
        ]
        answer = (
            "### `ReviewSession` definition\n\n"
            "* **Definition:** defined in `frontend/src/lib/types.ts:43-49` with:\n"
            "  * `deck_id: number`\n"
            "  * `deck_name: string`\n"
        )

        self.assertTrue(agent._answer_citations_valid(answer, included))

    def test_section_headings_do_not_need_their_own_citation(self):
        included = [
            {
                "file_path": "a.py",
                "line_number": 1,
                "content": "\n".join(f"line_{i}" for i in range(1, 20)),
            }
        ]
        answer = (
            "**Engine creation**\n\n"
            "The engine is built at startup [a.py:10].\n\n"
            "What the evidence shows:\n\n"
            "- It uses the configured URL [a.py:11]."
        )

        self.assertTrue(agent._answer_citations_valid(answer, included))

    def test_empty_input_is_safe(self):
        self.assertEqual(agent._format_evidence([]), ("", []))


class ArchitectureFallbackTests(unittest.TestCase):
    def test_architecture_fallback_uses_repository_map_not_one_ranked_document(self):
        hits = [
            chunk("README.md", 1, ["# StudyBuddy", "Frontend and backend application."]),
            chunk("DEPLOY_FAABLE.md", 51, ["Deployment command and hosting instructions."]),
        ]
        code_map = [
            {
                "file_path": "backend/main.py",
                "structure": {
                    "symbols": [
                        {
                            "name": "create_app",
                            "kind": "function",
                            "start_line": 10,
                            "end_line": 20,
                        }
                    ],
                    "endpoints": [
                        {
                            "method": "POST",
                            "path": "/api/chat",
                            "handler": "chat",
                            "line": 40,
                        }
                    ],
                },
            },
            {
                "file_path": "frontend/app/page.tsx",
                "structure": {"symbols": [], "endpoints": []},
            },
        ]

        answer = agent._source_answer(
            "show the full architecture of project",
            hits,
            code_map,
            {"architecture": True},
        )

        self.assertIn("deterministic map", answer)
        self.assertIn("`backend/main.py`", answer)
        self.assertIn("`frontend/app/page.tsx`", answer)
        self.assertIn("`POST /api/chat`", answer)
        self.assertIn("[backend/main.py:40]", answer)
        self.assertNotIn("Best indexed match", answer)


class RerankTests(unittest.TestCase):
    @staticmethod
    def _hits():
        return [
            chunk("README.md", 1, ["Project overview"], rrf_score=0.04),
            chunk(
                "backend/auth.py",
                12,
                ["def verify_password(password, hash):", "    return check(password)"],
                rrf_score=0.01,
            ),
        ]

    def test_cross_encoder_decides_the_shortlist_order(self):
        captured = {}

        def fake_scores(question, passages):
            captured["question"] = question
            captured["passages"] = passages
            # Blend order is README first; the cross-encoder disagrees.
            return [-9.0, 3.5]

        stats = {}
        with patch.object(agent.cross_encoder, "score_pairs", side_effect=fake_scores):
            ranked = agent._rerank_hits(
                "where is verify_password defined", self._hits(), [], {}, stats
            )

        self.assertEqual(ranked[0]["file_path"], "backend/auth.py")
        self.assertEqual(ranked[0]["cross_score"], 3.5)
        self.assertEqual(ranked[1]["file_path"], "README.md")
        self.assertTrue(stats["method"].startswith("cross-encoder:"))
        self.assertEqual(stats["scored"], 2)
        # The reranker reads the path and line anchor with the excerpt.
        self.assertIn("backend/auth.py:12", captured["passages"][1])

    def test_cross_encoder_failure_falls_back_to_the_blend_order(self):
        stats = {}
        with patch.object(agent.cross_encoder, "score_pairs", return_value=None):
            ranked = agent._rerank_hits(
                "where is verify_password defined", self._hits(), [], {}, stats
            )

        self.assertEqual(ranked[0]["file_path"], "README.md")
        self.assertNotIn("cross_score", ranked[0])
        self.assertEqual(stats["method"], "blend")

    def test_required_symbol_span_outranks_lexical_hits(self):
        code_map = [
            {
                "file_path": "backend/agent.py",
                "structure": {
                    "symbols": [
                        {
                            "name": "run_agent",
                            "qualified_name": "run_agent",
                            "signature": "run_agent(repo_id, question, user_id)",
                            "start_line": 1160,
                            "end_line": 1190,
                        }
                    ],
                    "imports": [],
                    "calls": [{"caller": "run_agent", "callee": "get_graph", "line": 1170}],
                    "endpoints": [],
                },
            },
            {"file_path": "backend/other.py", "structure": {"symbols": [], "calls": []}},
        ]
        plan = {
            "requested_symbols": [
                {
                    "name": "run_agent",
                    "qualified_name": "run_agent",
                    "file_path": "backend/agent.py",
                    "start_line": 1160,
                    "end_line": 1190,
                }
            ],
            "priority_files": ["backend/agent.py"],
        }
        hits = [
            chunk("backend/other.py", 1, ["agent helper"], rrf_score=0.03),
            chunk(
                "backend/agent.py",
                1160,
                ["def run_agent(repo_id, question, user_id):", "    ..."],
                required=True,
                structural=True,
            ),
        ]

        with patch.object(agent.cross_encoder, "score_pairs", return_value=None):
            ranked = agent._rerank_hits("how does run_agent work", hits, code_map, plan)

        self.assertEqual(ranked[0]["file_path"], "backend/agent.py")
        self.assertGreater(ranked[0]["rerank_score"], ranked[1]["rerank_score"])


class StageTests(unittest.TestCase):
    def test_expand_runs_the_targeted_lookup_reflect_asked_for(self):
        found = chunk("backend/auth.py", 12, ["def verify_password(pw, h):", "    ..."])
        with (
            patch.object(
                agent,
                "_execute_action",
                return_value=([found], [], "find_symbol: verify_password"),
            ),
            patch.object(agent, "_expansion_spans", return_value=[]),
            patch.object(agent.db, "chunks_for_file_paths", return_value=[]),
            patch.object(agent.db, "save_checkpoint"),
        ):
            result = agent.expand_node(
                {
                    "question": "where is verify_password",
                    "repo_id": "repo",
                    "retrieved": [chunk("README.md", 1, ["overview"])],
                    "next_actions": [
                        {"action": "find_symbol", "target": "verify_password"}
                    ],
                    "attempts": 1,
                }
            )

        self.assertEqual(
            {hit["file_path"] for hit in result["retrieved"]},
            {"README.md", "backend/auth.py"},
        )
        self.assertEqual(result["attempted_actions"], ["find_symbol:verify_password"])
        self.assertEqual(result["next_actions"], [])
        self.assertEqual(result["attempts"], 2)

    def test_reflect_routes_to_expand_until_evidence_is_enough(self):
        self.assertEqual(
            agent._route_after_reflect({"enough": False, "attempts": 1}), "expand"
        )
        self.assertEqual(
            agent._route_after_reflect({"enough": False, "attempts": agent.MAX_ATTEMPTS}),
            "assemble",
        )
        self.assertEqual(
            agent._route_after_reflect(
                {"enough": True, "file_content_request": True}
            ),
            "assemble",
        )

    def test_assemble_builds_the_numbered_block_used_by_answer_and_verify(self):
        hits = [
            chunk("a.py", 1, [f"line_{i}" for i in range(1, 4)]),
            chunk("a.py", 3, [f"line_{i}" for i in range(3, 6)]),
        ]
        with patch.object(agent.db, "save_checkpoint") as checkpoint:
            state = agent.assemble_node({"retrieved": hits, "run_id": "run"})

        self.assertTrue(state["evidence_text"].startswith("SOURCE a.py:1-5"))
        self.assertEqual(len(state["context_hits"]), 1)
        checkpoint.assert_called_once()

    def test_answer_uses_the_assembled_evidence_instead_of_reformatting(self):
        hit = chunk("a.py", 1, ["x = 1"])
        state = {
            "question": "where is x set",
            "retrieved": [hit],
            "evidence_text": "SOURCE a.py:1-1\n1: x = 1",
            "context_hits": [hit],
        }
        with (
            patch.object(agent, "_format_evidence", side_effect=AssertionError("reassembled")),
            patch.object(agent, "_llm", return_value="x is set at [a.py:1].") as llm,
            patch.object(agent.db, "save_checkpoint"),
        ):
            result = agent.answer_node(state)

        self.assertIn("SOURCE a.py:1-1", llm.call_args.args[0])
        self.assertEqual(result["answer"], "x is set at [a.py:1].")
        self.assertTrue(result["answer_needs_verification"])


class GraphShapeTests(unittest.TestCase):
    def test_pipeline_order_matches_the_documented_flow(self):
        edges = {
            (edge.source, edge.target)
            for edge in agent.build_graph().get_graph().edges
        }

        self.assertEqual(
            edges,
            {
                ("__start__", "plan"),
                ("plan", "retrieve"),
                ("retrieve", "rerank"),
                ("rerank", "reflect"),
                ("reflect", "expand"),
                ("reflect", "assemble"),
                ("expand", "rerank"),
                ("assemble", "answer"),
                ("answer", "verify"),
                ("verify", "__end__"),
            },
        )


class EvidenceGapTests(unittest.TestCase):
    plan = {
        "question_type": "symbol",
        "requested_files": ["backend/agent.py"],
        "requested_symbols": [
            {
                "name": "run_agent",
                "qualified_name": "run_agent",
                "file_path": "backend/agent.py",
                "start_line": 100,
                "end_line": 120,
            }
        ],
        "relationships": [],
        "identifiers": ["run_agent"],
        "priority_files": ["backend/agent.py"],
    }

    def test_reports_missing_symbol_when_only_other_lines_are_retrieved(self):
        hits = [chunk("backend/agent.py", 1, ["import app"])]

        gaps = agent._evidence_gaps(self.plan, hits, [])

        self.assertEqual([gap["kind"] for gap in gaps], ["symbol"])
        self.assertEqual(gaps[0]["target"], "run_agent")

    def test_no_gap_when_the_exact_span_is_present(self):
        hits = [
            chunk(
                "backend/agent.py",
                100,
                [f"line_{i}" for i in range(100, 121)],
                required=True,
                structural=True,
            )
        ]

        self.assertEqual(agent._evidence_gaps(self.plan, hits, []), [])

    def test_missing_evidence_turns_into_structured_action(self):
        actions = agent._actions_from_missing(
            [{"kind": "symbol", "target": "run_agent", "reason": "definition missing"}]
        )

        self.assertEqual(actions[0]["action"], "find_symbol")
        self.assertEqual(actions[0]["target"], "run_agent")


if __name__ == "__main__":
    unittest.main()
