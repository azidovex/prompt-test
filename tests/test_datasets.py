"""Unit and end-to-end tests for prompt_test.datasets.load_dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import prompt_test
from prompt_test import DatasetCase, DatasetError, PromptTestError, load_dataset
from prompt_test.reporting import render_html_report, render_junit_xml
from prompt_test.types import RunSummary


class TestLoadDatasetJsonl:
    """Verify JSONL loading, ids, and validation errors."""

    def test_loads_rows_in_order(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text(
            "\n".join(
                [
                    json.dumps({"id": "greeting", "prompt": "hi", "expected": "hello"}),
                    "",
                    json.dumps({"id": "farewell", "prompt": "bye", "expected": "goodbye"}),
                ]
            ),
            encoding="utf-8",
        )

        cases = load_dataset(path)

        assert [case.id for case in cases] == ["greeting", "farewell"]
        assert all(isinstance(case, DatasetCase) for case in cases)
        assert cases[0].data == {"id": "greeting", "prompt": "hi", "expected": "hello"}
        assert cases[1].data["expected"] == "goodbye"

    def test_id_field_selects_id_and_keeps_data(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text(
            json.dumps({"case_id": "billing-1", "prompt": "charged twice"}) + "\n",
            encoding="utf-8",
        )

        cases = load_dataset(path, id_field="case_id")

        assert cases[0].id == "billing-1"
        assert cases[0].data["case_id"] == "billing-1"

    def test_without_id_field_or_id_uses_row_number(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text('{"prompt": "a"}\n{"prompt": "b"}\n', encoding="utf-8")

        cases = load_dataset(path)

        assert [case.id for case in cases] == ["1", "2"]

    def test_integer_id_becomes_string(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text('{"id": 42, "prompt": "a"}\n', encoding="utf-8")

        cases = load_dataset(path)

        assert cases[0].id == "42"

    def test_accepts_str_path(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text('{"id": "one", "prompt": "a"}\n', encoding="utf-8")

        cases = load_dataset(str(path))

        assert cases[0].id == "one"

    def test_malformed_json_names_file_and_line(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text('{"id": "one"}\n{"id": "two",}\n', encoding="utf-8")

        with pytest.raises(DatasetError, match=r"Malformed JSON in .*cases\.jsonl at line 2"):
            load_dataset(path)

    def test_non_object_row_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text('["not", "an", "object"]\n', encoding="utf-8")

        with pytest.raises(DatasetError, match=r"at line 1: expected a JSON object"):
            load_dataset(path)

    def test_empty_file_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text("\n\n", encoding="utf-8")

        with pytest.raises(DatasetError, match="contains no rows"):
            load_dataset(path)


class TestLoadDatasetCsv:
    """Verify CSV loading and header/row validation."""

    def test_loads_rows_with_header(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.csv"
        path.write_text(
            'id,prompt,expected\ngreeting,hi,hello\nfarewell,"bye, now",goodbye\n',
            encoding="utf-8",
        )

        cases = load_dataset(path)

        assert [case.id for case in cases] == ["greeting", "farewell"]
        assert cases[1].data == {"id": "farewell", "prompt": "bye, now", "expected": "goodbye"}

    def test_id_field_column_sets_id(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.csv"
        path.write_text("case_id,prompt\nbilling-1,charged twice\n", encoding="utf-8")

        cases = load_dataset(path, id_field="case_id")

        assert cases[0].id == "billing-1"
        assert cases[0].data["prompt"] == "charged twice"

    def test_without_id_column_uses_row_number(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.csv"
        path.write_text("prompt\nfirst\nsecond\n", encoding="utf-8")

        cases = load_dataset(path)

        assert [case.id for case in cases] == ["1", "2"]

    def test_missing_id_field_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.csv"
        path.write_text("prompt\nfirst\n", encoding="utf-8")

        with pytest.raises(
            DatasetError, match=r"Missing id_field 'case_id' in .*cases\.csv at line 2"
        ):
            load_dataset(path, id_field="case_id")

    def test_row_with_too_many_values_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.csv"
        path.write_text("id,prompt\none,hi,extra\n", encoding="utf-8")

        with pytest.raises(DatasetError, match=r"at line 2: it has more values"):
            load_dataset(path)

    def test_row_with_missing_values_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.csv"
        path.write_text("id,prompt,expected\none,hi\n", encoding="utf-8")

        with pytest.raises(DatasetError, match=r"at line 2: missing values for columns: expected"):
            load_dataset(path)

    def test_empty_header_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.csv"
        path.write_text("", encoding="utf-8")

        with pytest.raises(DatasetError, match="contains no header row"):
            load_dataset(path)

    def test_duplicate_header_names_are_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.csv"
        path.write_text("id,prompt,prompt\none,hi,hello\n", encoding="utf-8")

        with pytest.raises(DatasetError, match=r"duplicate column names.*prompt"):
            load_dataset(path)

    def test_header_only_file_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.csv"
        path.write_text("id,prompt\n", encoding="utf-8")

        with pytest.raises(DatasetError, match="contains no rows"):
            load_dataset(path)


class TestLoadDatasetValidation:
    """Verify shared validation: file type, file access, ids, duplicates."""

    @pytest.mark.parametrize("filename", ["cases.json", "cases.txt", "cases"])
    def test_unsupported_extension_is_rejected(self, tmp_path: Path, filename: str) -> None:
        path = tmp_path / filename
        path.write_text("{}", encoding="utf-8")

        with pytest.raises(DatasetError, match="Unsupported dataset file type"):
            load_dataset(path)

    def test_extension_check_is_case_insensitive(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.CSV"
        path.write_text("id,prompt\none,hi\n", encoding="utf-8")

        assert load_dataset(path)[0].id == "one"

    def test_missing_file_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match="Unable to read dataset file"):
            load_dataset(tmp_path / "missing.jsonl")

    def test_invalid_utf8_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_bytes(b"\xff\xfe\x00")

        with pytest.raises(DatasetError, match="not valid UTF-8"):
            load_dataset(path)

    @pytest.mark.parametrize("raw_id", [None, "", "   ", True])
    def test_invalid_id_is_rejected(self, tmp_path: Path, raw_id: object) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text(json.dumps({"id": raw_id, "prompt": "a"}) + "\n", encoding="utf-8")

        with pytest.raises(DatasetError, match=r"Invalid case id in .*cases\.jsonl at line 1"):
            load_dataset(path)

    def test_missing_id_field_in_jsonl_row_is_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text('{"case_id": "one"}\n{"other": "two"}\n', encoding="utf-8")

        with pytest.raises(
            DatasetError, match=r"Missing id_field 'case_id' in .*cases\.jsonl at line 2"
        ):
            load_dataset(path, id_field="case_id")

    def test_duplicate_ids_are_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text('{"id": "dup"}\n{"id": "other"}\n{"id": "dup"}\n', encoding="utf-8")

        with pytest.raises(
            DatasetError, match=r"Duplicate case id 'dup' in .*cases\.jsonl at line 3"
        ):
            load_dataset(path)

    def test_error_is_prompt_test_error(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text("{bad}\n", encoding="utf-8")

        with pytest.raises(PromptTestError):
            load_dataset(path)

    def test_public_exports(self) -> None:
        assert prompt_test.load_dataset is load_dataset
        assert "load_dataset" in prompt_test.__all__
        assert "DatasetCase" in prompt_test.__all__
        assert "DatasetError" in prompt_test.__all__

    def test_case_name_is_id_for_pytest(self, tmp_path: Path) -> None:
        path = tmp_path / "cases.jsonl"
        path.write_text('{"id": "greeting", "prompt": "hi"}\n', encoding="utf-8")

        case = load_dataset(path)[0]

        assert case.__name__ == "greeting"
        assert isinstance(case, DatasetCase)


class TestLoadDatasetWithPytest:
    """Verify readable node IDs flow into pytest output and reports."""

    def test_parametrize_uses_readable_ids_and_reports_them(
        self, pytester: pytest.Pytester
    ) -> None:
        dataset = pytester.path / "golden.jsonl"
        dataset.write_text(
            "\n".join(
                [
                    json.dumps({"case_id": "greeting", "prompt": "hi"}),
                    json.dumps({"case_id": "farewell", "prompt": "bye"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        report_file = pytester.path / "run_summary.json"
        pytester.makepyfile(
            """
            import pytest
            from prompt_test import load_dataset

            CASES = load_dataset("golden.jsonl", id_field="case_id")

            @pytest.mark.parametrize("case", CASES)
            def test_prompt(case, prompt_runner):
                result = prompt_runner.run(case.data["prompt"])
                result.assert_contains(case.data["prompt"])
            """
        )

        result = pytester.runpytest(
            "--prompt-model",
            "mock:echo",
            "--prompt-cache-dir",
            str(pytester.path / "cache"),
            "--prompt-report-json",
            str(report_file),
            "-v",
        )

        result.assert_outcomes(passed=2)
        output = result.stdout.str()
        assert "test_prompt[greeting] PASSED" in output
        assert "test_prompt[farewell] PASSED" in output

        summary = RunSummary.model_validate_json(report_file.read_text(encoding="utf-8"))
        test_ids = [trial.test_id for trial in summary.trials]
        assert any("test_prompt[greeting]" in test_id for test_id in test_ids)
        assert any("test_prompt[farewell]" in test_id for test_id in test_ids)

        html_doc = render_html_report(summary)
        junit_xml = render_junit_xml(summary)
        assert "test_prompt[greeting]" in html_doc
        assert "test_prompt[farewell]" in junit_xml
