"""The revision check's formatting and command line (src/revision.py).

The verdict rules themselves are tested in test_verify_revision.py; this file
checks loading a brief back from JSON, the summary, the table, and the CLI's
output and exit codes. No API key and no network.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.brief import export_json, load_json
from src.models import RevisionCheckReport, RowCheck
from src.revision import REPORT_COLUMNS, _main, format_report, summary_line, to_dataframe
from src.stages.verify_revision import check_revision

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
SAMPLE_BRIEF = SAMPLES / "sample_output" / "revision_brief.json"
ORIGINAL = SAMPLES / "example_artwork.pdf"
GOOD = SAMPLES / "example_artwork_v2_good.pdf"
MISTAKES = SAMPLES / "example_artwork_v2_mistakes.pdf"


class TestLoadJson:
    def test_reads_the_sample_brief(self):
        brief = load_json(SAMPLE_BRIEF)
        assert len(brief.rows) == 16
        assert len(brief.do_not_change) == 9
        assert brief.rows[0].id == "R1"

    def test_round_trips_through_export_json(self, tmp_path):
        brief = load_json(SAMPLE_BRIEF)
        again = load_json(export_json(brief, tmp_path / "copy.json"))
        assert again == brief


def _check(verdict: str) -> RowCheck:
    return RowCheck(
        row_id="R1", element="E", current_value="a", new_value="b", verdict=verdict, evidence="x"
    )


class TestFormatting:
    def test_summary_lists_the_worst_first(self):
        report = RevisionCheckReport(rows=[_check("done"), _check("missed"), _check("done")])
        assert summary_line(report) == "1 missed, 2 done"

    def test_summary_of_an_empty_report(self):
        assert summary_line(RevisionCheckReport()) == "nothing to check"

    def test_the_table_has_one_line_per_check(self, artwork, revised_mistakes):
        report = check_revision(load_json(SAMPLE_BRIEF), artwork, revised_mistakes)
        table = to_dataframe(report)
        assert list(table.columns) == REPORT_COLUMNS
        assert len(table) == 16 + 9
        assert set(table["Check"]) == {"Brief row", "Do not change"}

    def test_the_text_report_puts_problems_first(self, artwork, revised_mistakes):
        text = format_report(check_revision(load_json(SAMPLE_BRIEF), artwork, revised_mistakes))
        attention = text.index("NEEDS ATTENTION (3)")
        assert attention < text.index("MADE WITH REAL HONEY") < text.index("EVERYTHING ELSE")

    def test_a_flat_revision_is_called_out(self):
        text = format_report(RevisionCheckReport(revised_has_live_text=False))
        assert "no live text layer" in text


class TestCommandLine:
    def test_a_good_revision_exits_0(self, capsys):
        assert _main(["x", str(SAMPLE_BRIEF), str(ORIGINAL), str(GOOD)]) == 0
        assert "Nothing - every checkable item matches the brief." in capsys.readouterr().out

    def test_a_revision_with_problems_exits_1(self, capsys):
        assert _main(["x", str(SAMPLE_BRIEF), str(ORIGINAL), str(MISTAKES)]) == 1
        out = capsys.readouterr().out
        assert "[Missed] R4 Honey claim (front)" in out
        assert "[Changed without being asked] Do not change: High in fibre claim" in out

    def test_csv_option_writes_the_table(self, tmp_path, capsys):
        out = tmp_path / "check.csv"
        _main(["x", str(SAMPLE_BRIEF), str(ORIGINAL), str(MISTAKES), "--csv", str(out)])
        table = pd.read_csv(out)
        assert list(table.columns) == REPORT_COLUMNS
        assert (table["Verdict"] == "Missed").sum() == 2

    def test_wrong_arguments_print_usage_and_exit_2(self, capsys):
        assert _main(["x", str(SAMPLE_BRIEF)]) == 2
        assert "usage:" in capsys.readouterr().out
        assert _main(["x", "a", "b", "c", "--csv"]) == 2


class TestUnrequestedInTheReport:
    def test_they_are_listed_and_counted_in_the_summary(self, artwork):
        report = check_revision(load_json(SAMPLE_BRIEF), artwork, artwork)
        assert "CHANGES NOBODY ASKED FOR (0)" in format_report(report)

        sneaky = artwork.model_copy(deep=True)
        for span in sneaky.pages[0].spans:
            span.text = span.text.replace("Best before: see top of pack.", "Best before: see base.")
        report = check_revision(load_json(SAMPLE_BRIEF), artwork, sneaky)
        text = format_report(report)
        assert "CHANGES NOBODY ASKED FOR (2)" in text
        assert summary_line(report).startswith("2 change(s) nobody asked for")


class TestRoundsOnTheCommandLine:
    def test_two_revisions_are_compared_as_rounds(self, capsys):
        _main(["x", str(SAMPLE_BRIEF), str(ORIGINAL), str(MISTAKES), str(GOOD)])
        out = capsys.readouterr().out
        assert "ROUND 2 COMPARED WITH ROUND 1" in out
        assert "  Fixed (4)" in out and "  Still open (1)" in out and "  New this round (1)" in out
