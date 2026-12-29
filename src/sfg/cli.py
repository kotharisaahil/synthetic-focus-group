"""Command line interface, in the order people use it:

new (write a study), check (see the room, the questions, and the cost), run (resume
if it was interrupted), ask (follow up).
"""

from __future__ import annotations

import json
import os
import random
import re
import shlex
import shutil
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from . import __version__
from .agents import analyze
from .config import AnyScale, CategoricalDim, Study, load_study
from .cost import PRICES_CHECKED, actual_cost, estimate
from .llm import LLM, LLMError, make_provider, read_calls
from .metrics import compute_metrics
from .personas import recruit
from .interview import Interview, RunNotFound, find_participant, load_run
from .panel import Panel, PanelError, category_order, load_panel, read_panel_file
from .report import panel_text, rewrite_report, spec_text, write_run
from .review import ai_review, quick_notes
from .sampling import format_attr, format_value
from .session import estimate_calls, ratings_digest, run_study

app = typer.Typer(
    add_completion=False,
    help="Run a focus group with AI participants, on any topic. Start with: sfg new my-study.yaml",
)
panel_app = typer.Typer(help="Work with panels: files of people to recruit participants from.")
app.add_typer(panel_app, name="panel")
console = Console()


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40]


def _find_dotenv(study_file: Path) -> Optional[Path]:
    """Look for .env in the current directory, then in the study file's folder and its parents."""
    candidates = [Path.cwd() / ".env"]
    folder = study_file.resolve().parent
    candidates += [d / ".env" for d in (folder, *folder.parents)]
    return next((c for c in candidates if c.is_file()), None)


def _load_dotenv(path: Optional[Path]) -> None:
    """Minimal .env loader so the tool has no extra dependency for it."""
    if path is None:
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def _load(path: Path) -> Study:
    try:
        return load_study(path)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f" near line {mark.line + 1}" if mark else ""
        console.print(f"[red]Can't read {path}[/red]: there's a formatting mistake{where}. Text with a colon, question mark, or quotes often needs quotation marks around it.")
        raise typer.Exit(1)
    except ValidationError as e:
        console.print(f"[red]Study file has problems:[/red] {path}")
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"])
            console.print(f"  • {loc}: {err['msg']}")
        raise typer.Exit(1)
    except FileNotFoundError:
        console.print(f"[red]No such file:[/red] {path}")
        raise typer.Exit(1)


def _load_panel(study: Study, seats: int) -> Optional[Panel]:
    """Open the study's panel, if it has one, and make sure it can fill every seat."""
    if not study.panel:
        return None
    try:
        panel = load_panel(study)
        panel.recruit(seats, random.Random(study.seed))
        return panel
    except PanelError as e:
        console.print(f"[red]Panel problem:[/red] {e}")
        raise typer.Exit(1)


def _person(study: Study, attributes: dict) -> str:
    """One person in one line. Values that mean nothing alone ('7 of 11', 'yes') keep their label."""
    parts = []
    for d in study.population:
        value = format_attr(d, attributes[d.name])
        bare = isinstance(d, AnyScale) or len(value) <= 3
        parts.append(f"{d.display}: {value}" if bare else value)
    return "; ".join(parts)


def _show_room(study: Study, panel: Optional[Panel]) -> None:
    draws, names = recruit(study, random.Random(study.seed), panel)
    if panel:
        console.print(panel_text({**panel.info(), "citation": ""}))
    if len(draws) <= ROOM_LIST_LIMIT:
        for i, (draw, name) in enumerate(zip(draws, names)):
            if i % study.group_size == 0:
                console.print(f"  [bold]Group {i // study.group_size + 1}[/bold]")
            console.print(f"  • [cyan]{name}[/cyan]: {_person(study, draw.attributes)}")
    else:
        console.print(f"{len(draws)} people in {study.groups} groups.")
        _show_mix(study, [d.attributes for d in draws])


def _show_mix(study: Study, people: list[dict]) -> None:
    summary = Table()
    summary.add_column("Attribute")
    summary.add_column("Asked for")
    summary.add_column("In the room")
    for d in study.population:
        vals = [a[d.name] for a in people]
        if isinstance(d, CategoricalDim):
            got = ", ".join(f"{k} {vals.count(k) / len(vals):.0%}" for k in d.options)
        elif d.type == "panel_category":
            got = ", ".join(f"{k} {vals.count(k) / len(vals):.0%}" for k in category_order(set(vals)))
        else:
            got = f"median {format_value(d, statistics.median(vals))}, range {format_value(d, min(vals))} to {format_value(d, max(vals))}"
        summary.add_row(d.display, spec_text(d), got)
    console.print(summary)


ROOM_LIST_LIMIT = 24  # above this, show the mix instead of every person


@app.command()
def new(
    study_file: Path = typer.Argument(Path("my-study.yaml"), help="Where to save the study"),
) -> None:
    """Start here: answer a few questions and get a study file you can run."""
    from .starter import Answers, parse_people, write_study

    if study_file.exists():
        console.print(f"[red]{study_file} already exists.[/red] Pick another name, so nothing gets overwritten.")
        raise typer.Exit(1)

    def required(question: str) -> str:
        while True:
            answer = typer.prompt(question, default="", show_default=False, prompt_suffix=" ").strip()
            if answer:
                return answer
            console.print("This one is needed.")

    console.print("[bold]1. Your question[/bold]")
    objective = required("What do you want to find out?")
    topic = required("In a few plain words, what is the group about? (for example: getting to work)")
    stimulus = typer.prompt(
        "Is there something for them to react to, like an idea, a policy, or a product? Describe it, or press Enter to skip:",
        default="", show_default=False, prompt_suffix=" ",
    ).strip()

    console.print("\n[bold]2. Who should be in the room?[/bold]")
    console.print("  1  People I describe (for example: nurses 60, doctors 40)")
    console.print("  2  People from my own list (a CSV with an id column)")
    console.print("  3  Everyday US adults (real survey profiles that come with the tool)")
    answers = Answers(objective=objective, topic=topic, stimulus=stimulus or None)
    choice = 0
    while choice not in (1, 2, 3):
        choice = typer.prompt("Choose 1, 2, or 3", type=int)
    while True:
        try:
            if choice == 1:
                answers.people = parse_people(required("Who, and in what shares?"))
            elif choice == 2:
                listed = Path(required("Path to the CSV")).expanduser().resolve()
                read_panel_file(listed)
                answers.panel_file = str(listed)
            else:
                answers.panel_file = "us-adults"
            break
        except (ValueError, PanelError) as e:
            console.print(f"[red]{e}[/red]")

    console.print("\n[bold]3. What should the moderator ask?[/bold]")
    console.print("One question at a time, in order. Press Enter on an empty line when you're done, or right away for a standard set.")
    while len(answers.questions) < 12:
        q = typer.prompt(f"Question {len(answers.questions) + 1}", default="", show_default=False).strip()
        if not q:
            break
        answers.questions.append(q)

    try:
        write_study(answers, study_file)
    except (ValidationError, PanelError) as e:
        study_file.unlink(missing_ok=True)
        console.print(f"[red]Couldn't build a study from those answers:[/red] {e}")
        raise typer.Exit(1)
    console.print(f"\n[green]Saved[/green] {study_file}. It's a plain text file, so you can change anything in it.")
    console.print(f"Next: [bold]sfg check {shlex.quote(str(study_file))}[/bold]")


@app.command()
def check(
    study_file: Path = typer.Argument(..., help="Path to a study YAML"),
    review: bool = typer.Option(False, "--review", help="Also have the AI review the plan (one model call, usually a few cents)"),
    provider: Optional[str] = typer.Option(None, help="anthropic, openai, or mock (overrides the study file)"),
) -> None:
    """See who will be in the room, problems with the questions, and the cost. Free unless you add --review."""
    _load_dotenv(_find_dotenv(study_file))
    s = _load(study_file)
    panel = _load_panel(s, s.groups * s.group_size)
    prov = provider or s.models.provider

    console.print(f"[bold]{s.title}[/bold]")
    console.print(f"To find out: {s.objective.strip()}")
    console.print(f"They react to: {s.stimulus.strip()}" if s.stimulus else "Nothing to react to: they talk from experience.")

    console.print(f"\n[bold]Who's in the room[/bold] ({s.groups} group{'' if s.groups == 1 else 's'} of {s.group_size})")
    _show_room(s, panel)
    console.print("[dim]Different people: change seed in the study file. Different kinds of people: change population.[/dim]")

    console.print("\n[bold]What the moderator asks[/bold]")
    for i, t in enumerate(s.guide, 1):
        console.print(f"  {i}. {t.question.strip()}")
    if not s.ratings:
        console.print("  No private ratings, so the report won't show how opinions moved.")
    notes = quick_notes(s)
    for n in notes:
        console.print(f"  [yellow]•[/yellow] {n.where}: {n.problem}")
    if review:
        try:
            llm = LLM(make_provider(prov), s.models.resolved(prov))
            with console.status("Reviewing the plan..."):
                r = ai_review(s, llm)
        except LLMError as e:
            console.print(f"[red]Review stopped:[/red] {e}")
            raise typer.Exit(1)
        console.print(f"\n[bold]AI review[/bold]\n  {r.verdict}\n  Audience: {r.audience}")
        for issue in r.issues:
            console.print(f"  [yellow]•[/yellow] {issue.where}: {issue.problem}\n    Try: {issue.suggestion}")
    elif s.language.strip().lower() != "english":
        console.print("  The wording rules only cover English. Add --review to have the AI read it.")
    elif not notes:
        console.print("  [green]No obvious wording problems.[/green] Add --review for a proper read by the AI.")
    else:
        console.print("  [dim]These are simple rules, so use your judgment. Add --review for a proper read by the AI.[/dim]")

    if prov != "mock":
        console.print(f"\n[bold]Cost[/bold]\n  {estimate(s, prov).text()}")
        console.print(f"  [dim]List prices checked {PRICES_CHECKED}.[/dim]")
    console.print(f"\nNext: [bold]sfg run {shlex.quote(str(study_file))}[/bold]   (add --mock for a free practice run, --quick for a small paid one)")


def _confirm(s: Study, panel: Optional[Panel], prov: str) -> Study:
    """Show what is about to happen and wait for a yes. 'again' draws different people."""
    cost = estimate(s, prov).text()
    while True:
        console.print(f"[bold]{s.title}[/bold]: who's in the room")
        _show_room(s, panel)
        console.print(f"Cost: {cost}")
        try:
            answer = typer.prompt("Start? (yes, no, or again for different people)", default="no", prompt_suffix=" ").strip().lower()
        except typer.Abort:
            console.print("\nNothing was run. Use --yes to start without being asked.")
            raise typer.Exit(1)
        if answer in ("y", "yes"):
            return s
        if answer in ("a", "again"):
            s = s.model_copy(update={"seed": s.seed + 1})
            continue
        console.print("Nothing was run.")
        raise typer.Exit(0)


@app.command()
def run(
    study_file: Path = typer.Argument(..., help="Path to a study YAML"),
    provider: Optional[str] = typer.Option(None, help="anthropic, openai, or mock (overrides the study file)"),
    mock: bool = typer.Option(False, "--mock", help="Shortcut for --provider mock (offline, no API key)"),
    out: Path = typer.Option(Path("runs"), help="Where to write run folders"),
    groups: Optional[int] = typer.Option(None, help="Override the number of groups"),
    size: Optional[int] = typer.Option(None, help="Override participants per group"),
    seed: Optional[int] = typer.Option(None, help="Override the sampling seed"),
    quick: bool = typer.Option(
        False, "--quick", help="Cheap preflight: 1 group of 3, first topic only. Exercises every agent for a few cents."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Start without asking first (for scripts)"),
) -> None:
    """Show the room and the cost, then run the focus group and write a report."""
    _load_dotenv(_find_dotenv(study_file))
    s = _load(study_file)
    updates = {k: v for k, v in {"groups": groups, "group_size": size, "seed": seed}.items() if v is not None}
    if quick:
        first = s.guide[0].model_copy(update={"max_turns": min(s.guide[0].max_turns, 4)})
        updates.update({"groups": 1, "group_size": 3, "guide": [first.model_dump()]})
    if updates:
        try:
            s = Study.model_validate({**s.model_dump(), **updates})
        except ValidationError as e:
            console.print("[red]Those options don't fit the study:[/red]")
            for err in e.errors():
                loc = ".".join(str(x) for x in err["loc"])
                console.print(f"  • {loc}: {err['msg']}")
            raise typer.Exit(1)
    panel = _load_panel(s, s.groups * s.group_size)
    prov = "mock" if mock else (provider or s.models.provider)

    try:
        provider_obj = make_provider(prov)
    except LLMError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    if prov != "mock" and not yes:
        s = _confirm(s, panel, prov)

    # The run folder exists from the start, with the study it's running and a call log that fills
    # in live. That's everything "sfg resume" needs if the run is cut short.
    run_dir = out / f"{_slug(s.title)}-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {"provider": prov, "study": s.model_dump(mode="json"), "study_file": str(study_file.resolve()), "quick": quick}
    (run_dir / RUN_SETTINGS).write_text(json.dumps(settings, indent=2), encoding="utf-8")
    _go(s, prov, LLM(provider_obj, s.models.resolved(prov), log_path=run_dir / "calls.jsonl"), run_dir, study_file if quick else None)


RUN_SETTINGS = "run.json"


def _go(s: Study, prov: str, llm: LLM, run_dir: Path, full_study: Optional[Path] = None) -> None:
    """Run the session, write the report, and say what happened. If it's cut short, say how to carry on."""

    def slowed(limit: str) -> None:
        console.print(
            f"[yellow]{prov} is limiting how fast your account can go{f' ({limit})' if limit else ''}.[/yellow] "
            "Still going, just slowly. You can leave it running."
        )

    llm.on_slowed = slowed
    llm.on_offline = lambda: console.print("[yellow]Lost the connection.[/yellow] Trying again until it's back.")
    started = time.monotonic()

    total = s.groups * s.group_size
    console.print(f"[bold]{s.title}[/bold] · {prov} · {s.groups} × {s.group_size} participants · {len(s.guide)} topic{'' if len(s.guide) == 1 else 's'}")
    est = estimate_calls(s)
    console.print(f"Writing to {run_dir} · about {est['total']:,} model calls")
    carry_on = "To carry on from here: [bold]sfg resume[/bold]"

    def progress(msg: str) -> None:
        status.update(f"{msg} · {len(llm.calls)} of about {est['total']:,} calls")

    try:
        with console.status("Starting...") as status:
            result = run_study(s, llm, progress=progress)
    except LLMError as e:
        console.print(f"[red]Run stopped:[/red] {e}")
        (run_dir / "error.txt").write_text(f"{datetime.now():%Y-%m-%d %H:%M}  {e}\n", encoding="utf-8")
        if llm.calls:
            failed = run_dir.with_name(run_dir.name + "-failed")
            run_dir.rename(failed)
            console.print(f"The {len(llm.calls)} calls made so far are saved in {failed}")
            console.print(carry_on)
        else:
            shutil.rmtree(run_dir)
        raise typer.Exit(1)
    except KeyboardInterrupt:
        console.print(f"Stopped. The {len(llm.calls)} calls made so far are saved in {run_dir}")
        console.print(carry_on)
        sys.stdout.flush()
        os._exit(130)  # other calls may be waiting on a rate limit, and a normal exit would wait for them

    metrics = compute_metrics(result)
    paths = write_run(result, metrics, llm.calls, run_dir)

    console.print(f"[green]Done.[/green] {total} participants, {len(result.turns)} turns, {len(llm.calls)} model calls")
    if prov != "mock":
        for model, u in result.usage.items():
            console.print(f"  {model}: {u['calls']} calls, {u['input']:,} input / {u['output']:,} output tokens")
        spent = actual_cost(result.usage)
        if spent is not None:
            console.print(f"  About ${spent:.2f} at list prices")
    if llm.reused:
        console.print(f"  {llm.reused} of those calls were kept from before the run was interrupted")
    if llm.slowed:
        minutes = (time.monotonic() - started) / 60
        line = f"  Took {minutes:.0f} minutes because of your account's rate limit."
        if full_study:
            whole = estimate_calls(_load(full_study))["total"]
            line += f" At this pace the full study would take about {minutes * whole / max(len(llm.calls), 1):.0f} minutes."
        console.print(line)
    warns = [f for f in metrics.flags if f.level == "warn"]
    if warns:
        console.print(f"[yellow]{len(warns)} reliability warning{'' if len(warns) == 1 else 's'}:[/yellow]")
        for f in warns:
            console.print(f"  • {f.message}")
    console.print(f"Report: [link=file://{paths['report_html'].resolve()}]{paths['report_html']}[/link]")
    console.print(f"Next: read the report, then follow up with anyone: [bold]sfg ask {shlex.quote(str(run_dir))} -p \"{result.personas[0].name}\"[/bold]")


def _open_run(run_dir: Path):
    try:
        return load_run(run_dir)
    except RunNotFound as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)


def _unfinished(out: Path) -> list[Path]:
    """Interrupted runs that can be carried on, newest first."""
    found = [f.parent for f in out.glob(f"*/{RUN_SETTINGS}") if not (f.parent / "data.json").exists() and (f.parent / "calls.jsonl").exists()]
    return sorted(found, key=lambda d: (d / "calls.jsonl").stat().st_mtime, reverse=True)


@app.command()
def resume(
    run_dir: Optional[Path] = typer.Argument(None, help="The interrupted run folder (default: the most recent one)"),
    out: Path = typer.Option(Path("runs"), help="Where to look for run folders"),
) -> None:
    """Carry on with a run that was interrupted, without paying again for what's already done."""
    if run_dir is None:
        waiting = _unfinished(out)
        if not waiting:
            console.print(f"There's no interrupted run to carry on with in {out}.")
            raise typer.Exit(1)
        run_dir = waiting[0]
    if (run_dir / "data.json").exists():
        console.print(f"{run_dir} already finished. Its report is {run_dir / 'report.html'}")
        raise typer.Exit(1)
    if not (run_dir / RUN_SETTINGS).exists() or not (run_dir / "calls.jsonl").exists():
        console.print(f"[red]{run_dir} can't be resumed.[/red] It didn't save its settings. Start again with sfg run.")
        raise typer.Exit(1)
    settings = json.loads((run_dir / RUN_SETTINGS).read_text(encoding="utf-8"))
    study_file = Path(settings["study_file"])
    _load_dotenv(_find_dotenv(study_file))
    s, prov = Study.model_validate(settings["study"]), settings["provider"]
    _load_panel(s, s.groups * s.group_size)
    try:
        provider_obj = make_provider(prov)
    except LLMError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    log = run_dir / "calls.jsonl"
    earlier = read_calls(log)
    log.write_text("".join(json.dumps(c) + "\n" for c in earlier), encoding="utf-8")  # drops a half-written last line
    (run_dir / "error.txt").unlink(missing_ok=True)
    if run_dir.name.endswith("-failed"):
        run_dir = run_dir.rename(run_dir.with_name(run_dir.name[: -len("-failed")]))
    console.print(f"Carrying on after {len(earlier)} calls.")
    llm = LLM(provider_obj, s.models.resolved(prov), log_path=run_dir / "calls.jsonl", earlier_calls=earlier)
    _go(s, prov, llm, run_dir, study_file if settings.get("quick") and study_file.exists() else None)


@app.command()
def ask(
    run_dir: Path = typer.Argument(..., help="A finished run folder, e.g. runs/settling-in-...-20261229-165825"),
    question: Optional[str] = typer.Argument(None, help="Question to ask. Leave out for a live conversation."),
    participant: Optional[list[str]] = typer.Option(None, "--participant", "-p", help="Who to interview (repeatable)"),
    everyone: bool = typer.Option(False, "--all", help="Put the question to every participant, one by one"),
    provider: Optional[str] = typer.Option(None, help="Override the provider used for the original run"),
) -> None:
    """Interview participants one-on-one after the session.

    Each participant remembers their group's whole discussion and their own private ratings.
    Interviews are saved under the run folder in interviews/.
    """
    result = _open_run(run_dir)
    _load_dotenv(_find_dotenv(run_dir / "data.json"))
    prov = provider or result.provider
    models = result.models if prov == result.provider else result.study.models.resolved(prov)

    if everyone:
        people = list(result.personas)
    elif participant:
        people = []
        for name in participant:
            p = find_participant(result, name)
            if p is None:
                console.print(f"[red]No participant named {name}.[/red] In this run: {', '.join(x.name for x in result.personas)}")
                raise typer.Exit(1)
            people.append(p)
    else:
        console.print("Choose who to interview with --participant NAME, or --all.")
        console.print("Participants: " + ", ".join(f"{p.name} (group {p.group})" for p in result.personas))
        raise typer.Exit(1)
    if len(people) > 1 and not question:
        console.print("[red]Give a question when interviewing more than one person.[/red]")
        raise typer.Exit(1)

    try:
        llm = LLM(make_provider(prov), models, log_path=run_dir / "calls.jsonl")
    except LLMError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    try:
        if question:
            for p in people:
                iv = Interview(result, p, llm)
                reply = iv.ask(question)
                console.print(f"\n[bold]{p.name}[/bold] [dim]({p.summary(result.study)})[/dim]\n{reply}")
                iv.save(run_dir)
            console.print(f"\n[dim]Saved to {run_dir / 'interviews'}[/dim]")
            return
        p = people[0]
        iv = Interview(result, p, llm)
        console.print(f"Interviewing [bold]{p.name}[/bold] ({p.summary(result.study)}). Empty line to finish.")
        while True:
            q = console.input("[bold cyan]You:[/bold cyan] ").strip()
            if not q:
                break
            console.print(f"[bold]{p.name}:[/bold] {iv.ask(q)}")
        if iv.history:
            console.print(f"[dim]Saved to {iv.save(run_dir)}[/dim]")
    except LLMError as e:
        console.print(f"[red]Interview stopped:[/red] {e}")
        raise typer.Exit(1)


@app.command()
def report(
    run_dir: Path = typer.Argument(..., help="A finished run folder"),
    new_findings: bool = typer.Option(
        False, "--new-findings", help="Have the analyst read the same conversation again and rewrite the findings (a few model calls)"
    ),
) -> None:
    """Rebuild a finished run's report. No model calls unless you ask for new findings."""
    result = _open_run(run_dir)
    if new_findings:
        _load_dotenv(_find_dotenv(run_dir / "data.json"))
        try:
            llm = LLM(make_provider(result.provider), result.models, log_path=run_dir / "calls.jsonl")
            with console.status("Reading the conversation again...") as status:
                result.analysis = analyze(
                    result.study, llm, result.turns, [p.name for p in result.personas],
                    ratings_digest(result.study, result.ratings), lambda msg: status.update(msg),
                )
        except LLMError as e:
            console.print(f"[red]Stopped:[/red] {e}\nThe existing report hasn't been changed.")
            raise typer.Exit(1)
        for model, used in llm.usage().items():
            total = result.usage.setdefault(model, {"calls": 0, "input": 0, "output": 0})
            for k, v in used.items():
                total[k] += v
    paths = rewrite_report(result, compute_metrics(result), run_dir)
    console.print(f"[green]Done.[/green] Report: {paths['report_html']}" if new_findings else f"Report: {paths['report_html']}")


@panel_app.command("show")
def panel_show(file: Path = typer.Argument(..., help="Path to a panel CSV, or us-adults for the people that come with the tool")) -> None:
    """List a panel's columns and the values you can filter on."""
    try:
        p = read_panel_file(file)
    except PanelError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    kind = {True: "real survey respondents", False: "invented people, for demonstration only"}.get(p.real_people, "people")
    console.print(f"[bold]{p.name}[/bold]: {len(p.rows):,} {kind}")
    if p.citation:
        console.print(p.citation)
    table = Table()
    table.add_column("Column")
    table.add_column("Filled", justify="right")
    table.add_column("Values")
    for c in p.columns:
        vals = [r[c] for r in p.rows if r.get(c)]
        distinct = category_order(set(vals))
        if len(distinct) <= 12:
            shown = ", ".join(f"{v} ({vals.count(v)})" for v in distinct)
        else:
            shown = f"{len(distinct):,} different values, e.g. {distinct[0][:60]}"
        table.add_row(c, f"{len(vals) / len(p.rows):.0%}", shown)
    console.print(table)


@panel_app.command("import-twins")
def panel_import_twins(
    out: Path = typer.Option(Path("panels/twin-2k-500.csv"), help="Where to write the panel"),
) -> None:
    """Download Twin-2K-500 (2,058 real US adults) and save it as a panel."""
    from .twins import download, load_files, write_panel

    try:
        with console.status("Downloading about 6.5 MB from Hugging Face..."):
            paths = download()
        rows = load_files(paths)
        filled = write_panel(rows, out)
    except PanelError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    except Exception as e:  # the download library raises many types; none of them deserve a traceback
        console.print(f"[red]Couldn't import the dataset:[/red] {type(e).__name__}: {e}")
        console.print("Check your connection and that huggingface.co isn't blocked, then try again.")
        raise typer.Exit(1)
    gaps = [f"{c} ({share:.0%} filled)" for c, share in filled.items() if share < 0.95]
    if gaps:
        console.print(f"[yellow]Some columns have gaps:[/yellow] {', '.join(gaps)}. People missing a value your study uses are skipped.")
    console.print(f"[green]Saved[/green] {len(rows):,} people to {out}. See what's in it with: sfg panel show {out}")


@app.command()
def version() -> None:
    """Print the version."""
    console.print(__version__)


if __name__ == "__main__":  # pragma: no cover
    app()
