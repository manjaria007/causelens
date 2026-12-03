"""Task 10: the investigation console (Requirement 8.3, and 8.2 and 8.4 for what it shows).

The console is checked on real investigations through the real MCP server: the reference run, a run that stops at the first step, a run
with no supported candidate, a dataset without an event log, and a dataset whose event name is hostile HTML. The invariants are about
what a reader sees: every number traces to a logged call, uncertainty and evidence strength are never dropped, alternatives and
data-quality warnings stay visible, and the page carries no script and no unescaped text.
"""
from __future__ import annotations

import asyncio
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import ClassVar

import pytest
from agents_support import request, run, write_frames
from hypothesis import given
from hypothesis import strategies as st
from mcp_reference import reference_files
from mcp_support import RunningServer
from scenarios import scenario_data

import causelens.ui.__main__ as cli
from causelens.agents import (
    Investigation,
    McpToolClient,
    TraceError,
    investigate,
    verify_traces,
)
from causelens.agents.trace import CAUSAL_WORDS, Traced, TracedInterval, iter_traced
from causelens.eval.runner import dataset_files
from causelens.mcp import DatasetConfig, DatasetRegistry
from causelens.sim.generate import generate
from causelens.ui import STEP_KEYS, build_view, render_html, wording
from causelens.ui import render as render_module
from causelens.ui import view as view_module
from causelens.ui.format import exact, fmt_bounds, fmt_traced
from causelens.ui.render import forest_svg, timeline_svg
from causelens.ui.view import MAX_WATERFALL_ROWS, TimelinePanel

ROOT = Path(__file__).resolve().parents[1]
CHECKOUT, HERO = "Checkout v4.2", "Homepage hero refresh"


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    return reference_files(tmp_path_factory)


@pytest.fixture(scope="module")
def reference_run(files) -> Investigation:
    return run(*files)


@pytest.fixture(scope="module")
def reference_view(reference_run):
    return build_view(reference_run)


@pytest.fixture(scope="module")
def reference_page(reference_view) -> str:
    return render_html(reference_view)


class Text(HTMLParser):
    """The text a reader sees (and the accessible titles and descriptions), plus the tags and attributes."""

    VOID: ClassVar[set[str]] = {"meta", "br", "hr", "img", "input", "link", "line", "rect", "circle", "path"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text: list[str] = []
        self.tags: list[str] = []
        self.attrs: list[tuple[str, str, str | None]] = []
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.sources: list[str] = []
        self._skip = 0
        self._in_src = 0

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs += [(tag, k, v) for k, v in attrs]
        if tag == "style":
            self._skip += 1
        if tag == "sup" and ("class", "src") in attrs:
            self._in_src += 1
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs += [(tag, k, v) for k, v in attrs]

    def handle_endtag(self, tag):
        if tag == "style":
            self._skip -= 1
        if tag == "sup" and self._in_src:
            self._in_src -= 1
        if tag in self.VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}> with {self.stack[-3:]}")
        else:
            self.stack.pop()

    def handle_data(self, data):
        if self._skip or not data.strip():
            return
        (self.sources if self._in_src else self.text).append(data)


def parse(page: str) -> Text:
    p = Text()
    p.feed(page)
    p.close()
    return p


NUMBER = re.compile(r"\d+(?:[.,]\d+)*(?:e-?\d+)?")


def tokens(text: str) -> set[str]:
    out: set[str] = set()
    for m in NUMBER.findall(text):
        out.add(m)
        out.update(NUMBER.findall(m.replace(",", " ").replace(".", " ")))
    return out


def allowed_tokens(view, state) -> set[str]:
    """Every number token the page may show: formatted traced values, tool text, validated statements, call and step numbers."""
    allowed: set[str] = {str(i) for i in range(8)} | {str(c.seq) for c in state.log}
    for item in iter_traced(view):
        if isinstance(item, Traced):
            allowed |= tokens(fmt_traced(item)) | tokens(str(item.value))
        else:
            allowed |= tokens(" ".join(fmt_bounds(item)))
    for step in view.steps:
        for s in step.statements:
            allowed |= tokens(s)
    for note in view.notes:
        allowed |= tokens(note)
    return allowed


# --------------------------------------------------------------------------- the six steps

def test_the_console_has_the_six_steps_in_order(reference_view):
    assert [s.key for s in reference_view.steps] == list(STEP_KEYS) == ["detect", "locate", "localize", "test", "estimate", "recommend"]
    assert [s.number for s in reference_view.steps] == [1, 2, 3, 4, 5, 6]
    assert all(s.status == "done" for s in reference_view.steps)


def test_each_step_lists_the_calls_that_produced_its_evidence(reference_view, reference_run):
    by_step = {s.key: s.calls for s in reference_view.steps}
    tools = {k: [reference_run.state.call(c).tool for c in calls] for k, calls in by_step.items()}
    assert tools == {
        "detect": ["list_datasets", "check_data_quality", "confirm_change"], "locate": ["detect_change_point", "match_event_candidates", "daily_series"],
        "localize": ["decompose_change"], "test": ["test_candidates"],
        "estimate": ["estimate_did", "check_pre_trends", "run_placebo", "project_impact"], "recommend": ["design_experiment"],
    }
    assert sorted(c for calls in by_step.values() for c in calls) == [c.seq for c in reference_run.state.log]


def test_every_traced_number_in_the_view_is_reread_from_the_log(reference_view, reference_run):
    assert verify_traces(reference_view, reference_run.state) > 250
    forged = next(i for i in iter_traced(reference_view) if isinstance(i, TracedInterval))
    with pytest.raises(TraceError):
        verify_traces(forged.model_copy(update={"estimate": forged.estimate + 1.0}), reference_run.state)


# --------------------------------------------------------------------------- evidence panels

def test_the_timeline_panel_shows_the_window_levels_the_change_point_events_and_excluded_days(reference_view, reference_run):
    p = next(s for s in reference_view.steps if s.key == "locate").timeline
    confirm = reference_run.state.last("confirm_change").result
    assert (p.pre.level.estimate, p.post.level.estimate) == (confirm["pre"]["conversion"]["estimate"], confirm["post"]["conversion"]["estimate"])
    assert (p.pre.level.lower, p.pre.level.upper) == (confirm["pre"]["conversion"]["lower"], confirm["pre"]["conversion"]["upper"])
    assert p.best_date.value == "2026-10-15" and [d.value for d in p.plausible] == ["2026-10-14", "2026-10-15"]
    assert [d.value for d in p.excluded] == ["2026-09-20"]
    assert {(e.name.value, e.verdict.value) for e in p.events} == {(CHECKOUT, "supported"), (HERO, "rejected")}
    assert p.caveat == "" and len(p.points) == 92  # a daily series, one point per day


def test_the_waterfall_panel_is_the_localized_partition_with_the_tools_own_contributions(reference_view, reference_run):
    w = next(s for s in reference_view.steps if s.key == "localize").waterfall
    doc = reference_run.state.last("decompose_change").result
    part = next(p for p in doc["partitions"] if p["name"] == w.partition.value)
    assert w.partition.value == "device × browser" and w.overall_change.value == doc["change_pp"] and w.residual.value == part["residual_pp"]
    ranked = sorted(part["segments"], key=lambda s: s["rank"])[:MAX_WATERFALL_ROWS]
    assert [r.label.value for r in w.rows] == [s["label"] for s in ranked]
    assert [r.contribution.value for r in w.rows] == [s["contribution_pp"] for s in ranked]
    assert [r.rate_effect.value for r in w.rows] == [s["rate_effect_pp"] for s in ranked]
    assert [r.label.value for r in w.rows if r.localized] == ["device=mobile, browser=safari"]
    first = w.rows[0]
    assert first.q_value.value < 0.05 and first.significant.value is True  # the FDR-adjusted q is shown, not a raw p
    assert "not added across partitions" in w.caveat


def test_the_did_and_placebo_panels_carry_intervals_samples_and_assumptions(reference_view, reference_run):
    block = next(s for s in reference_view.steps if s.key == "estimate").estimates[0]
    e, placebo = block.estimate, block.placebo
    did = reference_run.state.last("estimate_did").result
    assert e.effect_pp.estimate == did["effect_pp"]["estimate"] and (e.effect_pp.lower, e.effect_pp.upper) == (did["effect_pp"]["lower"], did["effect_pp"]["upper"])
    assert [n.value for n in e.effect_pp.n][:1] == [did["n_obs"]] and e.assumptions and e.pre_trend_status.value == "pass"
    plc = reference_run.state.last("run_placebo").result["placebos"]
    assert [r.effect.estimate for r in placebo.rows] == [p["effect_pp"]["estimate"] for p in plc]
    assert [r.p_holm.value for r in placebo.rows] == [p["p_value_holm"] for p in plc]
    assert placebo.real_effect == e.effect_pp and placebo.status.value == "pass" and "sample size per placebo" in placebo.caveat


def test_alternatives_rejection_grounds_and_share_sets_survive_into_the_test_step(reference_view, reference_run):
    step = next(s for s in reference_view.steps if s.key == "test")
    assert len(step.alternatives) >= 2 and [a.value for a in step.alternatives] == [a.value for a in reference_run.result.alternatives_considered]
    hero = next(c for c in step.candidates if c.event.value == HERO)
    assert hero.rejection_grounds and hero.share_confidence_set.available.value is True and hero.lag_sensitivity
    assert "does not show that the event contributed nothing" in hero.why


# --------------------------------------------------------------------------- the page

def test_the_page_is_well_formed_and_self_contained(reference_page):
    p = parse(reference_page)
    assert p.errors == [] and p.stack == []
    assert "script" not in p.tags and "iframe" not in p.tags and "link" not in p.tags and "img" not in p.tags
    for tag, name, value in p.attrs:
        assert not name.startswith("on"), (tag, name)
        if name in ("href", "src"):
            assert value.startswith("#"), (tag, name, value)  # no external resource and no external link
    csp = next(v for t, n, v in p.attrs if t == "meta" and n == "content" and "default-src" in (v or ""))
    assert "default-src 'none'" in csp and "script-src" not in csp


def test_each_guardrail_is_shown_with_its_detail(reference_page, reference_run):
    visible = " ".join(parse(reference_page).text)
    pairs = reference_run.result.recommended_experiment.guardrails
    assert pairs and len(pairs) % 2 == 0
    for name, detail in zip(pairs[::2], pairs[1::2], strict=True):
        assert re.search(re.escape(str(name.value)) + r"\s*\d*\s*:\s*" + re.escape(str(detail.value)[:40]), visible)


def css_rules(page: str) -> dict[str, str]:
    """The page's CSS as {selector list: declarations}, whitespace removed (the stylesheet has no @media nesting except one block)."""
    css = re.search(r"<style>(.*?)</style>", page, re.DOTALL).group(1).replace("\n", "").replace(" ", "")
    css = re.sub(r"@media[^{]*\{(.*)\}\s*$", r"\1", css)
    return {sel: body for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)}


def test_nothing_on_the_page_is_hidden_except_the_source_superscripts(reference_page):
    p = parse(reference_page)
    assert not [(t, n, v) for t, n, v in p.attrs if n in ("hidden", "aria-hidden", "style")]
    hiding = {sel for sel, body in css_rules(reference_page).items() if "display:none" in body or "visibility:hidden" in body}
    assert hiding == {"sup.src", ".headlinesup.src,#show-src:checked~header.headlinesup.src"}, hiding


def test_the_source_toggle_is_a_native_checkbox_off_by_default_before_the_page_content(reference_page):
    p = parse(reference_page)
    attrs = {n: v for t, n, v in p.attrs if t == "input"}
    assert p.tags.count("input") == 1 and attrs == {"type": "checkbox", "id": "show-src"}, attrs  # no "checked": off by default
    assert {n: v for t, n, v in p.attrs if t == "label"} == {"for": "show-src"} and wording.SHOW_SOURCES == "Show source references"
    body = reference_page.split("<body>", 1)[1]
    assert body.startswith('<input type="checkbox" id="show-src"><label for="show-src">Show source references</label><header>')
    # header, main and footer are later siblings of the checkbox, so "#show-src:checked ~" reaches all three
    assert re.fullmatch(r"<input[^>]*><label[^>]*>[^<]*</label><header>.*</header><main>.*</main><footer>.*</footer></body></html>", body, re.DOTALL)
    assert "show-src" not in reference_page.split("<body>", 1)[1].split("</label>", 1)[1]  # no other element reuses the id or the state


def test_css_alone_shows_source_superscripts_when_checked_and_never_in_the_headline(reference_page):
    rules = css_rules(reference_page)
    assert "display:none" in rules["sup.src"]  # off by default
    assert rules["#show-src:checked~headersup.src,#show-src:checked~mainsup.src,#show-src:checked~footersup.src"] == "display:inline"
    headline = ".headlinesup.src,#show-src:checked~header.headlinesup.src"
    assert rules[headline] == "display:none"
    order = list(rules)
    assert order.index(headline) > order.index("#show-src:checked~headersup.src,#show-src:checked~mainsup.src,#show-src:checked~footersup.src")
    assert "#show-src:focus-visible" in rules and "outline" in rules["#show-src:focus-visible"]  # a visible keyboard focus ring
    assert ":has(" not in reference_page and "<script" not in reference_page.lower()
    assert not re.search(r"localStorage|sessionStorage|location\.hash|:target", reference_page)


def test_the_provenance_markup_links_tooltips_and_call_table_are_all_kept(reference_page, reference_view):
    sups = re.findall(r'<sup class="src"><a href="#call-(\d+)" aria-label="source: tool call \1">\1</a></sup>', reference_page)
    assert len(sups) == reference_page.count('<sup class="src">') > 100
    headline = re.search(r'<div class="headline".*?</div>', reference_page, re.DOTALL).group(0)
    assert headline.count('<sup class="src">') >= 2  # still in the markup; only CSS hides it
    assert reference_page.count('title="exact: ') > 100
    calls = re.findall(r'<tr id="call-(\d+)">', reference_page)
    assert calls == [str(c.seq) for c in reference_view.calls] and set(sups) <= set(calls)


def test_validated_statements_sit_under_the_step_they_are_about(reference_view):
    by = {s.key: " ".join(s.statements) for s in reference_view.steps}
    assert "excluded from the estimates" in by["detect"] and "Conversion moved by" in by["detect"]
    assert "most plausibly began" in by["locate"] and "coincide in time" in by["locate"]
    assert "concentrated in" in by["localize"] and "concentrated in" not in by["detect"]
    assert "Alternative considered" in by["test"] and "supported under the immediate-effect" in by["test"]
    assert "By difference-in-differences" in by["estimate"] and "By difference-in-differences" not in by["test"]
    assert "Recommended experiment" in by["recommend"]


def test_the_waterfall_draws_only_the_highest_ranked_segments(monkeypatch, reference_run):
    monkeypatch.setattr(view_module, "MAX_WATERFALL_ROWS", 3)
    w = next(s for s in build_view(reference_run).steps if s.key == "localize").waterfall
    assert [r.rank.value for r in w.rows] == [1, 2, 3]


def series_svg(page: str) -> str:
    start = page.index('aria-labelledby="tl-t tl-d"')
    return page[start : page.index("</svg>", start)]


def test_the_series_panel_draws_every_logged_day(reference_view, reference_run, reference_page):
    panel = next(s for s in reference_view.steps if s.key == "locate").timeline
    logged = reference_run.state.last("daily_series").result["points"]
    assert len(panel.points) == len(logged) == 92
    assert [p.date.value for p in panel.points] == [q["date"] for q in logged]
    assert [p.conversion.value for p in panel.points] == [q["conversion"] for q in logged]
    assert [(p.sessions.value, p.orders.value) for p in panel.points] == [(q["sessions"], q["orders"]) for q in logged]
    svg = series_svg(reference_page)
    assert svg.count('r="2.4"') == 91 and svg.count('r="4.5"') == 1  # 91 ordinary days and the one excluded day
    assert '<circle cx=' in svg and 'stroke="#b3261e" stroke-width="2"><title>2026-09-20:' in svg
    assert svg.count("<polyline") == 2  # the excluded day breaks the line
    vertices = sum(len(m.split()) for m in re.findall(r'<polyline points="([^"]+)"', svg))
    assert vertices == 91


def test_every_day_has_a_tooltip_with_its_recorded_counts(reference_view, reference_page):
    panel = next(s for s in reference_view.steps if s.key == "locate").timeline
    svg = series_svg(reference_page)
    for p in panel.points[:5] + [q for q in panel.points if q.status.value == "excluded"]:
        assert f"{fmt_traced(p.date)}: {fmt_traced(p.conversion)} ({fmt_traced(p.orders)} orders of {fmt_traced(p.sessions)} sessions)" in svg
    assert "excluded day" in svg


def test_the_highest_and_lowest_ordinary_days_are_labelled_with_their_logged_values(reference_view, reference_page):
    panel = next(s for s in reference_view.steps if s.key == "locate").timeline
    ordinary = [p for p in panel.points if p.status.value == "ok"]
    hi, lo = max(ordinary, key=lambda p: p.conversion.value), min(ordinary, key=lambda p: p.conversion.value)
    svg = series_svg(reference_page)
    assert f"{fmt_traced(hi.conversion)} on {fmt_traced(hi.date)}" in svg and f"{fmt_traced(lo.conversion)} on {fmt_traced(lo.date)}" in svg
    assert (lo.conversion.value, lo.date.value) != (hi.conversion.value, hi.date.value)


def test_the_series_panel_names_its_source_call(reference_page, reference_run):
    seq = reference_run.state.last("daily_series").seq
    assert "Daily values were read from tool call" in " ".join(parse(reference_page).text) and f'href="#call-{seq}"' in reference_page


def test_without_the_daily_tool_the_panel_says_it_shows_only_window_levels(reference_run):
    state = reference_run.state.model_copy(deep=True)
    call = state.last("daily_series")
    state.log[call.seq - 1] = call.model_copy(update={"result": {**call.result, "status": "insufficient_data"}})
    view = build_view(Investigation(state=state, result=reference_run.result))
    panel = next(s for s in view.steps if s.key == "locate").timeline
    page = render_html(view)
    assert panel.points == [] and wording.NO_DAILY_VALUES == panel.caveat
    assert "<polyline" not in page and "not a daily series" in " ".join(parse(page).text)
    assert shown_numbers(page) <= allowed_tokens(view, state)


def test_every_chart_mark_has_a_tooltip(reference_page):
    assert not re.findall(r"<(?:circle|rect|path)\b[^>]*(?<!/)>(?!<title>)", reference_page)
    assert not re.findall(r"<(?:circle|rect|path)\b[^>]*/>", reference_page)
    assert "the estimate being checked: " in reference_page and "contribution " in reference_page


def test_the_page_reflows_on_a_narrow_screen(reference_page):
    css = reference_page[reference_page.index("<style>") : reference_page.index("</style>")]
    assert "@media (max-width:640px)" in css and "grid-template-columns:1fr" in css and "overflow-x:auto" in css
    assert not re.search(r"\btd\b[^{}]*\{[^}]*overflow-wrap:anywhere", css) and 'name="viewport"' in reference_page


def test_the_page_says_which_data_it_is_about(reference_page, reference_run):
    visible = " ".join(parse(reference_page).text)
    catalog = reference_run.state.call(1).result["datasets"][0]
    assert catalog["metrics_sha256"] in visible and catalog["events_sha256"] in visible and "5,888" in visible
    assert catalog["date_range"][0] in visible and catalog["date_range"][1] in visible


def test_every_step_has_a_section_and_every_source_link_has_a_target(reference_page):
    ids = set(re.findall(r'id="([^"]+)"', reference_page))
    assert {f"step-{k}" for k in STEP_KEYS} <= ids
    hrefs = set(re.findall(r'href="#([^"]+)"', reference_page))
    assert hrefs <= ids and {f"call-{n}" for n in range(1, 14)} <= hrefs
    assert reference_page.count("<section") == 7 and reference_page.count("<h1") == 1  # six steps and the summary; one page heading


def shown_numbers(page: str) -> set[str]:
    """Number tokens a reader sees, other than step numbers ("Step 4") and the call numbers in source superscripts."""
    visible = re.sub(r"\bStep \d\b", "Step", " ".join(parse(page).text))
    return tokens(visible)


def test_every_number_on_the_page_is_a_traced_value_and_call_numbers_appear_only_as_sources(reference_page, reference_view, reference_run):
    assert shown_numbers(reference_page) - allowed_tokens(reference_view, reference_run.state) == set()
    p = parse(reference_page)
    calls = {str(c.seq) for c in reference_run.state.log}
    assert p.sources and set(p.sources) <= calls and {str(n) for n in range(1, 14)} == set(p.sources)


def test_a_number_that_was_not_in_the_log_would_be_caught(reference_page, reference_view, reference_run):
    tampered = reference_page.replace("Step 5", "Step 5 and 0.123456 pp", 1)
    assert shown_numbers(tampered) - allowed_tokens(reference_view, reference_run.state) == {"0.123456", "123456"}


def test_uncertainty_is_never_dropped_every_interval_is_shown_with_its_level_and_bounds(reference_page, reference_view):
    visible = " ".join(parse(reference_page).text)
    intervals = [i for i in iter_traced(reference_view) if isinstance(i, TracedInterval)]
    assert len(intervals) >= 8
    for i in intervals:
        _, lo, hi, level = fmt_bounds(i)
        assert f"{lo} to {hi}" in visible and level in visible, i.label


def test_samples_sit_next_to_estimates(reference_page, reference_view):
    visible = " ".join(parse(reference_page).text)
    did = next(s for s in reference_view.steps if s.key == "estimate").estimates[0].estimate.effect_pp
    assert did.n and all(re.search(re.escape(n.label) + r"\s+" + re.escape(fmt_traced(n)), visible) for n in did.n)


def test_evidence_strength_alternatives_and_data_quality_are_on_the_page(reference_page, reference_view, reference_run):
    visible = " ".join(parse(reference_page).text)
    r = reference_run.result
    assert f"Evidence strength: {r.evidence.strength}" in visible and r.evidence.reason in visible
    assert all(t.value in visible for t in r.evidence.reasons)
    assert "Alternatives considered" in visible and all(a.value in visible for a in r.alternatives_considered)
    assert "Data-quality warning" in visible and "2026-09-20" in visible and "tracking break is a valid explanation" in visible
    assert "Flags raised" in visible and all(f.reason.value in visible for f in r.data_quality.flags)
    assert "Assumptions this estimate rests on" in visible and all(a.value in visible for a in r.causal_estimates[0].assumptions)
    assert "What remains unexplained" in visible and "not forced" in visible


def test_the_causal_claim_is_labelled_and_the_attribution_is_separate(reference_page, reference_run):
    visible = " ".join(parse(reference_page).text)
    assert "Causal claim: allowed" in visible and "separate, labelled claim" in visible
    claim = next(s.text for s in reference_run.result.statements if s.kind == "causal_claim")
    assert claim in visible


def test_the_headline_names_only_the_supported_event_and_its_focal_segment(reference_view):
    text = " ".join(" ".join(parse(render_module.headline_html(reference_view)).text).split())
    assert "Likely cause: Checkout v4.2 · mobile Safari" in text
    assert "Difference-in-differences, conditional on evaluated lag 0" in text and "evidence strength: moderate" in text
    candidate = next(c for c in reference_view.result.candidates if c.verdict.value == "supported")
    assert candidate.attribution_note.value in text
    assert "Assumptions behind this attribution" in text


def test_the_headline_does_not_name_a_cause_when_identification_checks_did_not_pass(reference_view):
    estimate = reference_view.result.causal_estimates[0]
    unchecked = estimate.model_copy(update={"claim": estimate.claim.model_copy(update={"allowed": False})})
    result = reference_view.result.model_copy(update={"causal_estimates": [unchecked]})
    text = " ".join(parse(render_module.headline_html(reference_view.model_copy(update={"result": result}))).text)
    assert "Attribution not established" in text and "Likely cause:" not in text and CHECKOUT not in text


def test_the_headline_is_neutral_when_the_investigation_did_not_complete(reference_view):
    result = reference_view.result.model_copy(update={"status": "stopped_tool_error"})
    text = " ".join(parse(render_module.headline_html(reference_view.model_copy(update={"result": result}))).text)
    assert "Investigation incomplete" in text and "Likely cause:" not in text


@pytest.mark.parametrize("case", ["no_estimate", "multiple_supported", "insufficient_strength"])
def test_the_headline_does_not_turn_incomplete_attribution_evidence_into_a_cause(reference_view, case):
    r = reference_view.result
    if case == "no_estimate":
        r = r.model_copy(update={"causal_estimates": []})
    elif case == "multiple_supported":
        candidates = [c.model_copy(update={"verdict": c.verdict.model_copy(update={"value": "supported"})}) for c in r.candidates]
        r = r.model_copy(update={"candidates": candidates})
    else:
        r = r.model_copy(update={"evidence": r.evidence.model_copy(update={"strength": "insufficient"})})
    text = " ".join(parse(render_module.headline_html(reference_view.model_copy(update={"result": r}))).text)
    assert "Likely cause:" not in text


def test_the_headline_reads_the_event_name_instead_of_hardcoding_the_reference_answer(reference_view):
    r = reference_view.result
    candidate = next(c for c in r.candidates if c.verdict.value == "supported")
    event = candidate.event.model_copy(update={"value": "Another checkout release"})
    candidate = candidate.model_copy(update={"event": event})
    estimate = r.causal_estimates[0]
    estimate = estimate.model_copy(update={"event": event, "claim": estimate.claim.model_copy(update={"event": event.value})})
    result = r.model_copy(update={"candidates": [candidate], "causal_estimates": [estimate]})
    headline = render_module.headline_html(reference_view.model_copy(update={"result": result}))
    text = " ".join(parse(headline.split("</p>", 1)[0]).text)  # the attribution notes deliberately retain the original fixture's event names
    assert "Another checkout release" in text and CHECKOUT not in text


def test_the_headline_falls_back_to_the_localized_label_and_keeps_broader_segments_broad(reference_view):
    r = reference_view.result
    estimate = r.causal_estimates[0]
    empty = estimate.model_copy(update={"focal": estimate.focal.model_copy(update={"value": ""})})
    browser = r.localization.segments[0].model_copy(update={"value": "browser=safari"})
    result = r.model_copy(update={"causal_estimates": [empty], "localization": r.localization.model_copy(update={"segments": [browser]})})
    text = " ".join(" ".join(parse(render_module.headline_html(reference_view.model_copy(update={"result": result}))).text).split())
    assert "Likely cause: Checkout v4.2 · Safari" in text and "mobile Safari" not in text
    unusual = browser.model_copy(update={"value": "browser=safari, secure"})
    assert "browser=safari, secure" in " ".join(parse(render_module._headline_segment(unusual)).text)


def test_static_wording_follows_the_scientist_rules(reference_page, reference_view, reference_run):
    # The separately tested headline may use causal wording only when the same identification checks allow its attribution.
    # The cause tile follows the headline's rule (render.attribution), so it is set aside the same way.
    page = reference_page.replace(render_module.headline_html(reference_view), "", 1).replace(render_module.cause_tile(reference_view), "", 1)
    visible = " ".join(parse(page).text)
    # strip everything a tool or a validated reasoner wrote, then check what the console itself says
    sources = [str(t.value) for t in iter_traced(reference_view) if isinstance(t, Traced) and isinstance(t.value, str)]
    sources += [s.text for s in reference_run.result.statements]
    sources += [reference_run.result.evidence.reason, reference_run.result.causal_estimates[0].attribution_label, reference_run.result.causal_estimates[0].claim.reason]
    sources += [c.why for c in reference_run.result.candidates] + [reference_run.result.unexplained.note]
    sources += [n for s in reference_view.steps for n in s.stage_notes]
    for text in sorted(set(sources), key=len, reverse=True):
        visible = visible.replace(text, " ")
    assert not CAUSAL_WORDS.search(visible), CAUSAL_WORDS.search(visible).group(0)


def test_the_consoles_fixed_phrases_have_no_digits_or_cause_asserting_words():
    phrases = [v for k, v in vars(wording).items() if k.isupper() and isinstance(v, str)]
    phrases += list(view_module.STEP_TITLES.values()) + list(view_module.STEP_INTRO.values())
    assert phrases
    for text in phrases:
        assert not re.search(r"\d", text) and not CAUSAL_WORDS.search(text), text


def test_rendering_is_deterministic(reference_run):
    assert render_html(build_view(reference_run)) == render_html(build_view(reference_run))


def test_the_console_never_reads_the_answer_key():
    for path in (ROOT / "causelens" / "ui").glob("*.py"):
        assert "ground_truth" not in path.read_text(), path


# --------------------------------------------------------------------------- other investigations

def test_an_unconfirmed_change_shows_the_stop_and_the_steps_that_did_not_run(tmp_path):
    for seed in range(1, 6):
        m, e = scenario_data(seed, "none")
        inv = run(*write_frames(tmp_path, m, e))
        if inv.result.status == "stopped_change_not_confirmed":
            break
    else:
        pytest.fail("no seed stopped")
    view = build_view(inv)
    assert [s.status for s in view.steps] == ["stopped", "not_run", "not_run", "not_run", "not_run", "not_run"]
    page = render_html(view)
    visible = " ".join(parse(page).text)
    assert 'class="banner stop"' in page and inv.result.stopped_reason in visible and "Evidence strength: insufficient" in visible
    assert visible.count("This step did not run") == 5 and "No experiment designed" in visible and "No causal estimate" in visible
    assert shown_numbers(page) <= allowed_tokens(view, inv.state)
    assert parse(page).errors == []


def test_with_no_supported_candidate_the_page_says_so_and_still_recommends_an_experiment(tmp_path):
    metrics, events, _ = dataset_files(tmp_path, 43)
    inv = run(metrics, events)
    r = inv.result
    assert not any(c.verdict.value == "supported" for c in r.candidates) and r.evidence.strength == "insufficient"
    view = build_view(inv)
    visible = " ".join(parse(render_html(view)).text)
    assert "Evidence strength: insufficient" in visible and "No causal estimate." in visible and r.causal_estimate_note in visible
    assert "No supported explanation" in visible and "Likely cause:" not in visible
    assert "Alternatives considered" in visible
    assert all(a.value in visible for a in r.alternatives_considered) and "Causal claim" not in visible
    assert view.steps[5].experiment is not None and view.steps[5].experiment.purpose.value == "settle"
    assert shown_numbers(render_html(view)) <= allowed_tokens(view, inv.state)


def test_a_dataset_without_an_event_log_shows_the_skipped_steps(files):
    inv = run(files[0], None)
    view = build_view(inv)
    status = {s.key: s.status for s in view.steps}
    assert status["test"] == "skipped" and status["estimate"] == "skipped" and status["recommend"] == "skipped"
    visible = " ".join(parse(render_html(view)).text)
    assert "No candidate explanation was tested" in visible and "no event log" in visible
    assert "Evidence strength: insufficient" in visible


def test_text_from_the_data_is_escaped(tmp_path):
    metrics, events, _ = generate(42)
    hostile = '<img src=x onerror=alert(1)> & "quotes"'
    events = events.copy()
    events.loc[events.name == HERO, "name"] = hostile
    inv = run(*write_frames(tmp_path, metrics, events))
    page = render_html(build_view(inv))
    assert hostile not in page and "&lt;img src=x onerror=alert(1)&gt;" in page
    p = parse(page)
    assert "img" not in p.tags and not any(n.startswith("on") for _, n, _ in p.attrs) and p.errors == []
    assert hostile in " ".join(p.text)  # shown to the reader as text


def test_the_page_over_streamable_http_matches_in_process(files, reference_page):
    server = RunningServer(DatasetRegistry([DatasetConfig("reference", files[0], files[1])]))
    try:
        async def go():
            async with McpToolClient(server.url) as client:
                return await investigate(request(), client)

        over_http = asyncio.run(go())
    finally:
        server.stop()
    assert render_html(build_view(over_http)) == reference_page


# --------------------------------------------------------------------------- geometry

@given(st.floats(-1e6, 1e6, allow_nan=False), st.floats(-1e6, 1e6, allow_nan=False), st.floats(1, 2000), st.floats(0, 100))
def test_the_chart_scale_is_monotone_and_never_divides_by_zero(a, b, width, left):
    lo, hi = min(a, b), max(a, b)
    f = render_module._scale(lo, hi, width, left)
    assert f(lo) == pytest.approx(left) and f(hi) == pytest.approx(left + width if hi > lo else left)
    assert f(lo) <= f(hi)


def interval(est, lo, hi) -> TracedInterval:
    n = Traced(label="days", value=10, unit="days", call=1, path="/n")
    return TracedInterval(label="x", estimate=est, lower=lo, upper=hi, level=0.95, unit="pp", call=1, path="/x", n=[n])


def test_degenerate_charts_do_not_crash():
    assert "svg" in forest_svg([("zero", interval(0.0, 0.0, 0.0))], "z", "title")
    assert forest_svg([], "z", "title") == ""
    assert timeline_svg(TimelinePanel(first=None, last=None, pre=None, post=None, best_date=None, plausible=[], events=[], excluded=[], caveat="")) == ""


@given(st.lists(st.tuples(st.floats(-5, 5, allow_nan=False), st.floats(0, 5, allow_nan=False)), min_size=1, max_size=6))
def test_forest_charts_draw_any_set_of_intervals(rows):
    svg = forest_svg([(f"row{i}", interval(c, c - w, c + w)) for i, (c, w) in enumerate(rows)], "f", "t")
    assert svg.count("<circle") == len(rows) and "nan" not in svg and "inf" not in svg


# --------------------------------------------------------------------------- the command

def test_the_command_writes_the_page_and_reports_the_outcome(files, tmp_path, capsys):
    out = tmp_path / "console.html"
    assert cli.main(["--metrics", str(files[0]), "--events", str(files[1]), "--out", str(out)]) == 0
    assert "evidence strength: moderate" in capsys.readouterr().out
    page = out.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>") and "Step 6" in page and parse(page).errors == []


def test_the_command_reports_missing_data_and_bad_windows_as_usage_errors(tmp_path, capsys):
    assert cli.main(["--metrics", str(tmp_path / "absent.csv"), "--out", str(tmp_path / "x.html")]) == 2
    assert "python -m causelens.sim.generate" in capsys.readouterr().err
    assert cli.main(["--pre", "2026-8-1", "2026-10-13", "--out", str(tmp_path / "x.html")]) == 2
    assert "ISO date" in capsys.readouterr().err
    assert not (tmp_path / "x.html").exists()


def test_the_command_can_use_a_running_server(files, tmp_path, capsys):
    server = RunningServer(DatasetRegistry([DatasetConfig("reference", files[0], files[1])]))
    try:
        assert cli.main(["--server", server.url, "--out", str(tmp_path / "h.html")]) == 0
    finally:
        server.stop()
    assert "Evidence strength: moderate" in " ".join(parse((tmp_path / "h.html").read_text()).text)
    assert "status: completed" in capsys.readouterr().out


def test_the_command_runs_without_an_event_log(files, tmp_path, capsys):
    assert cli.main(["--metrics", str(files[0]), "--no-events", "--out", str(tmp_path / "n.html")]) == 0
    assert "evidence strength: insufficient" in capsys.readouterr().out



# --------------------------------------------------------------------------- review of PR #11: gaps in the series

def _point(day: str, value: float, call: int = 6) -> view_module.SeriesPoint:
    t = lambda label, v, unit: Traced(label=label, value=v, unit=unit, call=call, path="/p")
    return view_module.SeriesPoint(date=t("day", day, "date"), sessions=t("s", 1000, "sessions"), orders=t("o", 30, "orders"),
                                   conversion=t("c", value, "fraction"), status=t("st", "ok", "text"))


def _panel(days: list[str]) -> TimelinePanel:
    pts = [_point(d, 0.03 + 0.001 * i) for i, d in enumerate(days)]
    return TimelinePanel(points=pts, first=pts[0].date, last=pts[-1].date, pre=None, post=None, best_date=None, plausible=[], events=[],
                         excluded=[], caveat="")


def _lines(svg: str) -> list[int]:
    return [len(m.split()) for m in re.findall(r'<polyline points="([^"]+)"', svg)]


def test_the_line_does_not_bridge_a_missing_day():
    assert _lines(timeline_svg(_panel(["2026-08-01", "2026-08-02", "2026-08-04", "2026-08-05"]))) == [2, 2]
    assert _lines(timeline_svg(_panel(["2026-08-01", "2026-08-02", "2026-08-03", "2026-08-04"]))) == [4]


def test_a_longer_gap_and_several_gaps_each_break_the_line():
    days = ["2026-08-01", "2026-08-02", "2026-08-03", "2026-08-10", "2026-08-11", "2026-08-13", "2026-08-14", "2026-08-15"]
    assert _lines(timeline_svg(_panel(days))) == [3, 2, 3]


def test_a_lone_day_between_gaps_is_a_dot_without_a_line():
    svg = timeline_svg(_panel(["2026-08-01", "2026-08-03", "2026-08-05"]))
    assert _lines(svg) == [] and svg.count('r="2.4"') == 3


def test_the_line_also_breaks_across_a_missing_day_next_to_an_excluded_one():
    pts = [_point("2026-08-01", 0.03), _point("2026-08-02", 0.031), _point("2026-08-04", 0.029), _point("2026-08-05", 0.03)]
    pts[2] = pts[2].model_copy(update={"status": Traced(label="st", value="excluded", unit="text", call=6, path="/p")})
    panel = _panel(["2026-08-01", "2026-08-02", "2026-08-04", "2026-08-05"]).model_copy(update={"points": pts})
    svg = timeline_svg(panel)
    assert _lines(svg) == [2] and svg.count('r="4.5"') == 1 and svg.count('r="2.4"') == 3


def test_a_date_with_no_data_is_listed_on_the_page_and_the_line_stops_there(tmp_path):
    metrics, events, _ = generate(42)
    metrics = metrics[metrics["date"] != "2026-09-05"]
    inv = run(*write_frames(tmp_path, metrics, events))
    view = build_view(inv)
    panel = next(s for s in view.steps if s.key == "locate").timeline
    assert [d.value for d in panel.missing] == ["2026-09-05"] and len(panel.points) == 91
    page = render_html(view)
    visible = " ".join(parse(page).text)
    assert "Dates with no data:" in visible and "2026-09-05" in visible and "not drawn across" in visible
    svg = series_svg(page)
    assert svg.count("<polyline") == 3 and sum(len(m.split()) for m in re.findall(r'<polyline points="([^"]+)"', svg)) == 90  # two breaks: 20 Sep and 5 Sep
    assert shown_numbers(page) <= allowed_tokens(view, inv.state)
    clean = " ".join(parse(render_html(build_view(run(*write_frames(tmp_path, *generate(42)[:2]))))).text)
    assert "Dates with no data" not in clean


# --------------------------------------------------------------------------- the summary at the top of the page

def summary_part(page: str) -> str:
    return re.search(r'<section class="summary".*?</section>', page, re.DOTALL).group(0)


def tile(page: str, label: str) -> str:
    return re.search(r'<div class="tile"><h2>' + re.escape(label) + r"</h2>.*?</div>", summary_part(page), re.DOTALL).group(0)


def plain_text(html: str) -> str:
    """Visible text with source superscripts removed and no space left before punctuation where one stood."""
    return re.sub(r"\s+([:.,;)])", r"\1", " ".join(" ".join(parse(html).text).split()))


def tile_value(page: str, label: str) -> str:
    return plain_text(tile(page, label).split("</h2>", 1)[1])


def sources_in(html: str) -> list[int]:
    return [int(n) for n in re.findall(r'<sup class="src"><a href="#call-(\d+)"', html)]


def test_the_summary_comes_first_with_the_page_title_and_the_recorded_question(reference_page, reference_run):
    header = reference_page.split("<header>", 1)[1]
    assert header.startswith('<section class="summary" aria-labelledby="summary-title"><h1 id="summary-title">CauseLens · Metric Autopsy</h1>')
    assert f'<p class="subtitle">{reference_run.result.question}</p>' in summary_part(reference_page)
    assert reference_run.result.question == "Why did checkout conversion fall?"
    assert "<title>CauseLens · Metric Autopsy</title>" in reference_page
    # the rest of the header follows unchanged, the question now as a second-level heading
    assert summary_part(reference_page) + f"<h2>{reference_run.result.question}</h2>" + render_module.headline_html(build_view(reference_run)) in reference_page


def test_the_change_tile_is_the_recorded_before_and_after_rate(reference_page, reference_run):
    c = reference_run.result.confirmed_change
    html = tile(reference_page, "What changed")
    text = tile_value(reference_page, "What changed")
    assert text.startswith(f"{fmt_bounds(c.pre_conversion)[0]} → {fmt_bounds(c.post_conversion)[0]}")
    assert sources_in(html) == [c.pre_conversion.call, c.post_conversion.call]
    assert f"exact: {c.pre_conversion.estimate!r};" in html and f"exact: {c.post_conversion.estimate!r};" in html


def test_the_where_tile_is_the_recorded_top_segment(reference_page, reference_run):
    seg = reference_run.result.localization.segments[0]
    html = tile(reference_page, "Where")
    assert str(seg.value) == "device=mobile, browser=safari" and "mobile Safari" in " ".join(parse(html).text)
    assert f"exact: {exact(seg.value)}; {seg.path}" in html and sources_in(html) == [seg.call]


def test_the_cause_tile_is_the_eligible_candidate_with_its_tool_reported_strength(reference_page, reference_run, reference_view):
    candidate = next(c for c in reference_run.result.candidates if c.verdict.value == "supported")
    html = tile(reference_page, "Most likely cause")
    text = tile_value(reference_page, "Most likely cause")
    assert text == f"{candidate.event.value} Evidence strength: {candidate.evidence_strength.value}"
    assert candidate.evidence_strength.value == reference_run.result.evidence.strength == "moderate"
    assert sources_in(html) == [candidate.event.call, candidate.evidence_strength.call]
    assert render_module.attribution(reference_view)[0] is candidate  # the headline's rule picked the same event


def test_the_next_step_tile_is_the_recorded_experiment_and_its_duration(reference_page, reference_run):
    x = reference_run.result.recommended_experiment
    html = tile(reference_page, "Recommended next step")
    text = tile_value(reference_page, "Recommended next step")
    assert text == f"{x.intervention.value} Expected duration: {x.duration_days.value} days of observed traffic"
    assert x.duration_days.path.endswith("/plan/duration_days") and sources_in(html) == [x.intervention.call, x.duration_days.call]


@pytest.mark.parametrize("case", ["incomplete", "no_estimate"])
def test_the_cause_tile_stays_neutral_whenever_the_headline_does(reference_view, case):
    r = reference_view.result
    if case == "incomplete":
        r = r.model_copy(update={"status": "stopped_change_not_confirmed"})
    else:
        r = r.model_copy(update={"causal_estimates": []})
    v = reference_view.model_copy(update={"result": r})
    neutral = render_module.attribution(v)
    assert isinstance(neutral, str)
    html = render_module.cause_tile(v)
    text = " ".join(parse(html).text)
    assert "Leading explanation" in text and neutral in text and "Checkout v4.2" not in text and "cause" not in text.lower()
    assert neutral in " ".join(parse(render_module.headline_html(v)).text)
    assert "Evidence strength is" not in render_module.summary_html(v)


def test_the_strength_sentence_restates_the_tools_ambiguity_note_in_plain_words(reference_page, reference_run):
    candidate = next(c for c in reference_run.result.candidates if c.verdict.value == "supported")
    note = str(candidate.attribution_note.value)
    assert note.startswith("release attribution is ambiguous: Homepage hero refresh at lag 1 and Checkout v4.2 at lag 0 both begin on 2026-10-14")
    html = re.search(r'<p class="plain">Evidence strength is .*?</p>', summary_part(reference_page)).group(0)
    text = plain_text(html)
    assert text == ("Evidence strength is moderate: Homepage hero refresh may have taken effect on the same day as Checkout v4.2 (2026-10-14), "
                    "so the data cannot tell the two apart.")
    for part in ("Homepage hero refresh", "Checkout v4.2", "2026-10-14"):
        assert part in note  # every name and the date come from the tool's note
    assert sources_in(html) == [candidate.evidence_strength.call, candidate.attribution_note.call]
    assert not CAUSAL_WORDS.search(text) and "lag" not in text.lower() and "difference-in-differences" not in text.lower()


def test_an_ambiguity_note_of_another_form_is_quoted_rather_than_rewritten(reference_run):
    candidate = next(c for c in reference_run.result.candidates if c.verdict.value == "supported")
    odd = candidate.model_copy(update={"attribution_note": candidate.attribution_note.model_copy(update={"value": "release attribution is ambiguous in some other way"})})
    text = " ".join(parse(render_module.strength_sentence(odd)).text)
    assert "release attribution is ambiguous in some other way" in text and "may have taken effect" not in text
    plain = candidate.model_copy(update={"attribution_ambiguous": candidate.attribution_ambiguous.model_copy(update={"value": False})})
    assert render_module.strength_sentence(plain) == ""


def test_the_technical_wording_sits_in_the_assumptions_section_only(reference_page, reference_view):
    headline = render_module.headline_html(reference_view)
    outside, details = headline.split("<details>", 1)
    assert "Difference-in-differences" not in outside and "lag" not in outside
    assert "Difference-in-differences, conditional on evaluated lag" in details and "Assumptions behind this attribution" in details
    summary_text = " ".join(parse(summary_part(reference_page)).text).lower()
    assert "difference-in-differences" not in summary_text and not re.search(r"\blag\b", summary_text)


def test_the_summary_chart_reuses_the_timeline_with_the_flagged_day_and_release_dates_marked(reference_page, reference_view):
    panel = next(s.timeline for s in reference_view.steps if s.timeline is not None and s.timeline.points)
    fig = re.search(r"<figure>.*?</figure>", summary_part(reference_page), re.DOTALL).group(0)
    assert fig.startswith("<figure>" + timeline_svg(panel, uid="sum", compact=True))
    assert 'aria-labelledby="sum-t sum-d"' in fig and 'id="sum-t"' in fig
    ids = re.findall(r'id="([^"]+)"', reference_page)
    assert len(ids) == len(set(ids)), "no duplicated id"
    points = [pt for pt in panel.points if pt.conversion is not None]
    assert fig.count("<circle") == len(points)  # every logged day, the excluded one included
    for d in panel.excluded:
        assert f"{wording.EXCLUDED_DAY} {fmt_traced(d)}" in fig and f"{wording.FLAGGED_DAY} " in fig
    for k, ev in enumerate(panel.events):
        assert f"<title>{chr(ord('A') + k)}: {fmt_traced(ev.name)}, {fmt_traced(ev.event_date)}" in fig
    caption = plain_text(fig.split("</svg>", 1)[1])
    assert caption == "Daily conversion. A: Homepage hero refresh on 2026-10-13; B: Checkout v4.2 on 2026-10-14; flagged data-quality day 2026-09-20."
    assert "change point" not in fig  # the compact chart leaves the change point and window bands to step 2


def test_every_summary_value_carries_a_source_reference_that_the_toggle_controls(reference_page, reference_run):
    summary = summary_part(reference_page)
    assert len(sources_in(summary)) >= 12 and set(sources_in(summary)) <= {c.seq for c in reference_run.state.log}
    assert reference_page.index('<input type="checkbox" id="show-src">') < reference_page.index('<section class="summary"') < reference_page.index("</header>")
    assert '<div class="headline"' not in summary  # summary superscripts are not headline superscripts: the toggle shows them
