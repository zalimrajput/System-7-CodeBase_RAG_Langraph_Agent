import unittest
from types import SimpleNamespace

from code_structure import _flatten_structure, extract_code_structure
from indexer import language_for, should_index


class IndexScopeTests(unittest.TestCase):
    """Which files a repository of any language contributes to the index."""

    def test_indexes_source_in_languages_the_map_does_not_name(self):
        for path in (
            "analysis/train.R",
            "experiments/model.jl",
            "app/lib/main.dart",
            "lib/app.ex",
            "ui/src/App.vue",
            "ml/training/train.py",
            "cmd/server/main.go",
        ):
            self.assertTrue(should_index(path, 1000), path)

    def test_indexes_unlisted_text_extensions(self):
        self.assertTrue(should_index("analysis/notes.sas", 500))
        self.assertTrue(should_index("docs/PROTOCOL.txt", 500))

    def test_includes_text_data_and_generated_source_but_skips_binaries(self):
        for path in (
            "data/train.csv",
            "web/app.min.js",
            "node_modules/left-pad/index.js",
            ".venv/lib/site.py",
            "package-lock.json",
        ):
            self.assertTrue(should_index(path, 1000), path)

        for path in (
            "data/embeddings.npy",
            "weights/model.pt",
            "assets/logo.png",
        ):
            self.assertFalse(should_index(path, 1000), path)

    def test_keeps_extensionless_project_files(self):
        for path in ("Makefile", "Dockerfile", "LICENSE", "CMakeLists.txt"):
            self.assertTrue(should_index(path, 100), path)

    def test_language_labels_cover_common_stacks(self):
        self.assertEqual(language_for("src/App.vue"), "vue")
        self.assertEqual(language_for("analysis/model.R"), "r")
        self.assertEqual(language_for("infra/main.tf"), "terraform")
        self.assertEqual(language_for("notebooks/eda.ipynb"), "jupyter")


class CodeStructureTests(unittest.TestCase):
    def test_unnamed_structure_node_does_not_hide_named_children(self):
        child = SimpleNamespace(
            name="visible",
            span=SimpleNamespace(start_line=2, end_line=3),
            kind="Function",
            signature="visible()",
            doc_comment="",
            children=[],
        )
        unnamed = SimpleNamespace(
            name=None,
            span=SimpleNamespace(start_line=0, end_line=4),
            kind="Module",
            signature="",
            doc_comment="",
            children=[child],
        )

        symbols = _flatten_structure([unnamed], "")

        self.assertEqual([symbol["qualified_name"] for symbol in symbols], ["visible"])

    def test_extracts_python_symbols_imports_calls_and_fastapi_routes(self):
        source = (
            "from fastapi import APIRouter\n"
            "router = APIRouter()\n"
            "@router.post('/api/items')\n"
            "def create_item():\n"
            "    return service.save_item()\n"
            "class ItemService:\n"
            "    def save_item(self):\n"
            "        return 1\n"
        )

        result = extract_code_structure("backend/routes.py", source)

        self.assertEqual(result["parser_language"], "python")
        self.assertEqual(result["imports"][0]["module"], "fastapi")
        self.assertIn("create_item", [symbol["name"] for symbol in result["symbols"]])
        self.assertIn("ItemService.save_item", [symbol["qualified_name"] for symbol in result["symbols"]])
        self.assertIn(
            {"method": "POST", "path": "/api/items", "handler": "create_item", "line": 3},
            result["endpoints"],
        )
        self.assertTrue(
            any(call["callee"] == "service.save_item" for call in result["calls"])
        )

    def test_extracts_typescript_imports_exports_and_calls(self):
        source = (
            'import { api } from "./api";\n'
            "export async function listItems() {\n"
            '  return api.get("/items");\n'
            "}\n"
        )

        result = extract_code_structure("frontend/lib/items.ts", source)

        self.assertEqual(result["parser_language"], "typescript")
        self.assertEqual(result["imports"][0]["module"], "./api")
        self.assertIn("listItems", result["exports"])
        self.assertTrue(any(call["callee"] == "api.get" for call in result["calls"]))
        self.assertIn(
            {"method": "GET", "path": "/items", "handler": "listItems", "line": 3},
            result["endpoints"],
        )

    def test_reads_imports_from_non_python_languages(self):
        go = (
            'package store\n\nimport (\n    "context"\n    "database/sql"\n)\n'
            "func Save() error { return nil }\n"
        )
        rust = "use std::collections::HashMap;\n\nfn main() {}\n"
        c = '#include <stdio.h>\n#include "local.h"\nint main(void) { return 0; }\n'

        self.assertEqual(
            [i["module"] for i in extract_code_structure("internal/store.go", go)["imports"]],
            ["context", "database/sql"],
        )
        self.assertEqual(
            [i["module"] for i in extract_code_structure("src/main.rs", rust)["imports"]],
            ["std::collections::HashMap"],
        )
        self.assertEqual(
            [i["module"] for i in extract_code_structure("src/main.c", c)["imports"]],
            ["stdio.h", "local.h"],
        )

    def test_recovers_the_name_of_an_assigned_function(self):
        source = (
            'library(analysis)\n\nsource("helpers.R")\n\n'
            "train_model <- function(df, epochs = 10) {\n"
            "  scale_features(df)\n"
            "}\n"
        )

        result = extract_code_structure("R/train.R", source)

        self.assertIn("train_model", [symbol["name"] for symbol in result["symbols"]])
        self.assertEqual([i["module"] for i in result["imports"]], ["analysis"])

    def test_unsupported_file_returns_explicit_empty_structure(self):
        result = extract_code_structure("assets/logo.png", "binary")

        self.assertIsNone(result["parser_language"])
        self.assertIsNone(result["parse_error"])
        self.assertEqual(result["symbols"], [])


if __name__ == "__main__":
    unittest.main()
