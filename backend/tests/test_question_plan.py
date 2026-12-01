import unittest

from question_plan import analyze_question, referenced_identifiers, resolve_symbols


CODE_MAP = [
    {
        "file_path": "backend/agent.py",
        "structure": {
            "symbols": [
                {
                    "name": "run_agent",
                    "qualified_name": "run_agent",
                    "kind": "function",
                    "start_line": 1160,
                    "end_line": 1190,
                },
                {
                    "name": "plan_node",
                    "qualified_name": "plan_node",
                    "kind": "function",
                    "start_line": 700,
                    "end_line": 760,
                },
            ],
            "imports": [{"module": "app", "names": ["db"]}],
            "calls": [{"caller": "run_agent", "callee": "get_graph", "line": 1170}],
            "endpoints": [],
        },
    },
    {
        "file_path": "frontend/app/page.tsx",
        "structure": {
            "symbols": [
                {
                    "name": "Home",
                    "qualified_name": "Home",
                    "kind": "function",
                    "start_line": 30,
                    "end_line": 90,
                }
            ],
            "imports": [],
            "calls": [],
            "endpoints": [],
        },
    },
]

FILE_PATHS = [
    "README.md",
    "backend/agent.py",
    "frontend/app/page.tsx",
    "frontend/lib/api.ts",
    "labs/phase-2/exercises/solve.py",
]


class QuestionPlanTests(unittest.TestCase):
    def plan(self, question):
        return analyze_question(question, FILE_PATHS, CODE_MAP)

    def test_resolves_symbol_mention_to_exact_span(self):
        plan = self.plan("How does run_agent work?")

        self.assertEqual(plan["question_type"], "symbol")
        self.assertEqual(
            plan["requested_symbols"],
            [
                {
                    "name": "run_agent",
                    "qualified_name": "run_agent",
                    "kind": "function",
                    "file_path": "backend/agent.py",
                    "start_line": 1160,
                    "end_line": 1190,
                    "truncated": False,
                }
            ],
        )
        self.assertTrue(plan["anchored"])
        self.assertIn(
            {
                "kind": "symbol",
                "target": "run_agent",
                "file_path": "backend/agent.py",
                "start_line": 1160,
                "end_line": 1190,
                "description": "definition of run_agent (backend/agent.py:1160-1190)",
            },
            plan["required_evidence"],
        )

    def test_requested_symbol_span_obeys_the_configured_line_limit(self):
        code_map = [
            {
                "file_path": "modules/large.py",
                "structure": {
                    "symbols": [
                        {
                            "name": "large_function",
                            "qualified_name": "large_function",
                            "kind": "function",
                            "start_line": 10,
                            "end_line": 900,
                        }
                    ]
                },
            }
        ]

        plan = analyze_question(
            "Explain large_function",
            ["modules/large.py"],
            code_map,
        )

        symbol = plan["requested_symbols"][0]
        self.assertEqual(symbol["end_line"], 10 + 200 - 1)
        self.assertTrue(symbol["truncated"])

    def test_plural_folders_lists_the_named_directory(self):
        plan = self.plan("List all the main folders and files in the backend.")

        self.assertEqual(plan["question_type"], "directory_listing")
        self.assertEqual(plan["directory"], "backend")
        self.assertIn("backend/agent.py", plan["directory_files"])
        self.assertNotIn("frontend/app/page.tsx", plan["directory_files"])

    def test_list_files_in_a_named_path_lists_that_folder(self):
        plan = self.plan("list files in frontend/")

        self.assertEqual(plan["question_type"], "directory_listing")
        self.assertEqual(plan["directory"], "frontend")
        self.assertEqual(
            plan["directory_files"],
            ["frontend/app/page.tsx", "frontend/lib/api.ts"],
        )

    def test_a_request_naming_two_directories_lists_both(self):
        plan = self.plan("show backend and frontend files and folders")

        self.assertEqual(plan["question_type"], "directory_listing")
        self.assertEqual(plan["directories"], ["backend", "frontend"])
        self.assertIn("backend/agent.py", plan["directory_files"])
        self.assertIn("frontend/app/page.tsx", plan["directory_files"])

    def test_a_question_naming_two_files_anchors_both(self):
        plan = self.plan("Explain the responsibilities of agent.py and page.tsx.")

        self.assertEqual(
            plan["requested_files"], ["backend/agent.py", "frontend/app/page.tsx"]
        )
        required = {
            item["target"] for item in plan["required_evidence"] if item["kind"] == "file"
        }
        self.assertEqual(required, {"backend/agent.py", "frontend/app/page.tsx"})

    def test_what_a_named_file_contains_is_a_file_content_request(self):
        plan = self.plan("What does backend/agent.py contain?")

        self.assertEqual(plan["question_type"], "file_content")
        self.assertEqual(plan["requested_files"], ["backend/agent.py"])
        self.assertTrue(plan["file_content"])

    def test_matches_symbol_name_through_underscores_and_camel_case(self):
        names = [symbol["name"] for symbol in resolve_symbols("explain run agent", CODE_MAP)]
        self.assertEqual(names, ["run_agent"])

        self.assertEqual(referenced_identifiers("what does `Home` render?"), ["Home"])

    def test_ignores_generic_symbol_words(self):
        plan = self.plan("how do I get the file list")
        self.assertEqual(plan["requested_symbols"], [])
        self.assertNotEqual(plan["question_type"], "symbol")

    def test_detects_caller_relationship(self):
        plan = self.plan("who calls run_agent?")

        self.assertEqual(plan["question_type"], "symbol")
        self.assertIn("callers", plan["relationships"])
        self.assertTrue(
            any(item["kind"] == "caller" for item in plan["required_evidence"])
        )

    def test_detects_flow_question_and_requires_callers_and_callees(self):
        plan = self.plan("trace the request flow for chat")

        self.assertEqual(plan["question_type"], "flow")
        self.assertEqual(plan["relationships"], ["callers", "callees"])
        kinds = {item["kind"] for item in plan["required_evidence"]}
        self.assertIn("entry_point", kinds)
        self.assertIn("implementation", kinds)

    def test_multi_step_question_plans_stage_searches_over_a_prose_symbol(self):
        code_map = [
            {
                "file_path": "frontend/src/lib/types.ts",
                "structure": {
                    "symbols": [
                        {
                            "name": "ReviewSession",
                            "qualified_name": "ReviewSession",
                            "kind": "interface",
                            "start_line": 43,
                            "end_line": 49,
                        }
                    ],
                    "imports": [],
                    "calls": [],
                    "endpoints": [],
                },
            }
        ]
        plan = analyze_question(
            "Explain how the SM-2 spaced repetition algorithm works, from starting a "
            "review session to submitting a rating and updating the next review date.",
            FILE_PATHS,
            code_map,
        )

        # "review session" is ordinary prose here, so the question is a flow and
        # its stages are searched instead of being narrowed to one type.
        self.assertEqual(plan["question_type"], "flow")
        self.assertIn("entry_point", {item["kind"] for item in plan["required_evidence"]})
        self.assertIn("review session", plan["search_queries"])
        self.assertIn("rating", plan["search_queries"])
        self.assertIn("next review date", plan["search_queries"])
        self.assertNotIn("callers of ReviewSession", plan["search_queries"])
        self.assertLessEqual(len(plan["search_queries"]), 4)

    def test_flow_question_keeps_the_exact_symbol_span_it_names(self):
        plan = self.plan("Trace how run_agent runs from start to finish")

        self.assertEqual(plan["question_type"], "flow")
        self.assertIn(
            "run_agent", [symbol["name"] for symbol in plan["requested_symbols"]]
        )

    def test_a_named_symbol_question_stays_a_symbol_question(self):
        self.assertEqual(self.plan("How does run_agent work?")["question_type"], "symbol")

    def test_overview_selects_documentation_anchors(self):
        plan = self.plan("What is this repository about?")

        self.assertEqual(plan["question_type"], "overview")
        self.assertEqual(plan["anchor_files"], ["README.md"])

    def test_architecture_overview_anchors_each_discovered_top_level_component(self):
        plan = self.plan("show the full architecture of project")

        self.assertEqual(plan["question_type"], "overview")
        self.assertTrue(plan["architecture"])
        self.assertEqual(
            set(plan["anchor_files"]),
            {
                "README.md",
                "backend/agent.py",
                "frontend/app/page.tsx",
                "labs/phase-2/exercises/solve.py",
            },
        )

    def test_folder_listing_uses_one_file_per_folder(self):
        plan = self.plan("List all the main folders and their purposes")

        self.assertEqual(plan["question_type"], "folder_listing")
        self.assertIn("README.md", plan["anchor_files"])
        self.assertIn("backend/agent.py", plan["anchor_files"])

    def test_directory_listing_returns_files_in_that_folder(self):
        plan = self.plan("show all files available in frontend folder")

        self.assertEqual(plan["question_type"], "directory_listing")
        self.assertEqual(plan["directory"], "frontend")
        self.assertEqual(
            plan["directory_files"], ["frontend/app/page.tsx", "frontend/lib/api.ts"]
        )

    def test_exhaustive_collection_uses_the_named_repository_folder(self):
        plan = self.plan("show all exercises in phase two")

        self.assertEqual(plan["question_type"], "exhaustive")
        self.assertEqual(
            plan["anchor_files"], ["labs/phase-2/exercises/solve.py"]
        )

    def test_explicit_file_content_request_anchors_on_that_file(self):
        plan = self.plan("Show the contents of backend/agent.py")

        self.assertEqual(plan["question_type"], "file_content")
        self.assertEqual(plan["requested_files"], ["backend/agent.py"])
        self.assertEqual(plan["anchor_files"], ["backend/agent.py"])

    def test_unresolved_file_reference_is_kept_for_reporting(self):
        plan = self.plan("show auth.py")

        self.assertEqual(plan["question_type"], "file_content")
        self.assertEqual(plan["requested_files"], [])
        self.assertEqual(plan["file_references"], ["auth.py"])

    def test_concept_question_falls_through_with_planned_searches(self):
        plan = self.plan("How is the repository indexed?")

        self.assertEqual(plan["question_type"], "concept")
        self.assertGreaterEqual(len(plan["search_queries"]), 1)
        self.assertEqual(plan["search_queries"][0], "How is the repository indexed?")


if __name__ == "__main__":
    unittest.main()
