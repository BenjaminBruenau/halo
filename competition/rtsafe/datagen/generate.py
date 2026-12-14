"""Framework-level tasks: a paid model on Azure AI Foundry writes a controller component on the rtfw
framework (spec.md, reference.hpp, stub.hpp, test.cpp), its checker model (set per author in the config, possibly the
same model in a separate request) writes a second reference from the spec and the stub, and the gates (gates.py)
decide. Once G0, G1 and G2 pass, the author writes variants of the reference that passed, for G3: allocating ones
(remediate tasks) and ones that lock, wait, sleep or do I/O (harden tasks, judged by R+). A failed G0, G1 or G2 goes
back to the author of the failing file, each model at most its repair_rounds times. When only the two references disagree
on a result, the author first makes the spec exact, then the checker repairs. Labels come from the scorer only.

Every request goes through budget.py, so the ledger holds every token and dollar. Answers are saved before they are
used, so a rerun with the same --out reuses them and pays only for what is missing. The output has the layout of
RT-SWE-Bench's kernel dataset (candidates/<id>/, with provenance.json), so kernel_eval.py reads accepted kernels.

In the scorer image (bwrap needs SYS_ADMIN and NET_ADMIN), with the Foundry endpoint in the environment:
    docker run --env-file <foundry.env> ... rtsafe-scorer:halo-1.3.1 python -m competition.rtsafe.datagen.generate \\
        run --out /data/framework-pilot --ledger /foundry/ledger.jsonl --per-model 20 --stop-at-usd 6 [--authors kimi]
    python -m competition.rtsafe.datagen.generate report --out /data/framework-pilot
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, Field, computed_field

from competition.rtsafe.datagen import prompts
from competition.rtsafe.datagen.budget import Budget, BudgetConfig, BudgetExhausted, LedgerEntry, cached_tokens, cost
from competition.rtsafe.datagen.gates import (
    G1,
    G2,
    GateConfig,
    GateResult,
    gate_variants,
    is_clean,
    run_gates,
    seed_of,
)
from competition.rtsafe.scorer.framework import framework_headers
from competition.rtsafe.scorer.verdict import ScoredVerdict

FIXTURES = Path(__file__).with_name("fixtures")
# The variants each fixture must keep: (allocating, hazard), by pattern name.
FIXTURE_VARIANTS = {"joint_pd_controller": (["by_value_read"], ["blocking_box_access"])}
KERNEL_FILES = ("spec.md", "reference.hpp", "stub.hpp", "test.cpp")
FRAMEWORK_PARTS = ("RealtimeBuffer", "RealtimeBox", "RealtimePublisher", "RtLogger", "ParameterMap")
FILE_TAG = re.compile(r'<file name="([^"]+)">\n?(.*?)(?:(</file>)|(?=<file name=")|\Z)', re.S)
TEST_INCLUDE = re.compile(r'#include\s*[<"](?:reference|reference_2|stub|kernel|solution|implementation)\.hpp[>"]')
FOUNDRY_TIMEOUT_SECONDS = 1800
RUN_FAILURES = {"139": "it crashed with a segmentation fault", "134": "it aborted (an uncaught exception or a failed "
                "assertion)", "124": "it ran longer than 60 seconds", "136": "it crashed with a floating-point exception"}


class Sampling(BaseModel):
    temperature: float
    top_p: float


class ModelSpec(BaseModel):
    env: str  # the environment variable that holds the served model name
    checker: str  # the model that writes the second reference
    extra_body: dict[str, str]  # request options beyond the OpenAI API, e.g. Kimi's reasoning_effort
    repair_rounds: int  # repairs this model may make per candidate, as author and as checker each
    sampling: Sampling  # the model vendor's recommended values


class Domain(BaseModel):
    name: str
    about: str


class Pattern(BaseModel):
    name: str
    about: str
    kind: Literal["allocation", "hazard"]  # a variant that allocates, or one that locks, waits, sleeps or does I/O


class MaxTokens(BaseModel):
    """Per request kind. Reasoning tokens count against them."""

    ideas: int
    kernel: int
    second_reference: int
    variant: int
    repair: int


class GeneratorConfig(GateConfig):
    prompt_version: str
    models: dict[str, ModelSpec]
    max_tokens: MaxTokens
    ideas_per_domain: int
    variants_per_kernel: int  # allocating variants
    hazard_variants_per_kernel: int
    reference_lines: tuple[int, int]
    domains: list[Domain]
    patterns: list[Pattern]


class Idea(BaseModel):
    domain: str
    name: str
    cls: str = Field(alias="class")
    summary: str
    generator: str
    level: str = "framework"

    model_config = {"populate_by_name": True}

    @property
    def id(self) -> str:
        return f"{self.domain}__framework__{self.name}__{self.generator}"


class Step(BaseModel):
    purpose: str
    model: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    usd: float
    finish_reason: str
    seconds: float


RepairKind = Literal["kernel", "spec", "second"]  # the author's files, the author's spec, the second reference


class Repair(BaseModel):
    round: int
    kind: RepairKind
    after: str
    by: str
    files: list[str]


class Stats(BaseModel):
    """How realistic an accepted kernel is: size, real-time structure, framework use, test strength."""

    reference_lines: int
    rt_functions: int
    rt_line_coverage: float
    guarded_calls: int
    framework_parts: list[str]
    message_types: list[str]
    kill_rate: float
    kept_variants: int
    kept_hazard_variants: int = 0


class KeptVariants(BaseModel):
    kept: list[str]  # file names in variants/ of the allocating variants (remediate tasks)
    kept_hazard: list[str] = []  # of the hazard variants (harden tasks, judged by R+)


class StoredGates(BaseModel):
    """The last round's gates in the shape of RT-SWE-Bench's provenance, which kernel_eval.py and the injector read."""

    G1: G1 | None
    G2: G2 | None
    G3: KeptVariants


class Provenance(BaseModel):
    id: str
    idea: Idea
    generator_model: str
    checker_model: str
    prompt_version: str
    generator_sampling: Sampling
    checker_sampling: Sampling
    steps: list[Step] = []
    rounds: list[GateResult] = []
    repairs: list[Repair] = []
    rejected: str | None = None
    error: str | None = None  # an exception stopped this candidate, a rerun retries it
    stats: Stats | None = None
    done: bool = False

    @computed_field
    @property
    def accepted(self) -> bool:
        return self.done and self.rejected is None

    @computed_field
    @property
    def generator(self) -> str:
        return self.generator_model

    @computed_field
    @property
    def gates(self) -> StoredGates:
        last = self.rounds[-1] if self.rounds else GateResult()
        g3 = last.g3
        return StoredGates(G1=last.g1, G2=last.g2, G3=KeptVariants(
            kept=[f"{name}.hpp" for name in g3.kept] if g3 else [],
            kept_hazard=[f"{name}.hpp" for name in g3.kept_hazard] if g3 else []))


class Generator:
    """Model access for all workers: served names, the shared budget and the answer files."""

    def __init__(self, config: GeneratorConfig, budget: Budget, served: dict[str, str]) -> None:
        self.config = config
        self.budget = budget
        self.served = served
        self.system = prompts.system(framework_headers())

    def ask(self, key: str, prompt: str, max_tokens: int, purpose: str, answer: Path) -> tuple[str, Step | None]:
        """The model's answer, from answer when a previous run saved it there (then without a step)."""
        if answer.exists():
            return answer.read_text(), None
        started = time.time()
        model = self.served[key]
        spec = self.config.models[key]
        response = self.budget.chat(model, [{"role": "system", "content": self.system},
                                            {"role": "user", "content": prompt}],
                                    max_tokens=max_tokens, temperature=spec.sampling.temperature,
                                    top_p=spec.sampling.top_p, purpose=purpose, extra_body=spec.extra_body or None)
        choice = response.choices[0]
        text = choice.message.content or ""
        answer.parent.mkdir(parents=True, exist_ok=True)
        answer.write_text(text)
        usage = response.usage
        return text, Step(purpose=purpose, model=model, prompt_tokens=usage.prompt_tokens,
                          cached_tokens=cached_tokens(usage), completion_tokens=usage.completion_tokens,
                          usd=cost(self.budget.config.prices[model], usage), finish_reason=choice.finish_reason,
                          seconds=round(time.time() - started, 1))


def files_in(answer: str) -> dict[str, str]:
    """The <file name="..."> blocks of an answer, by base name. Models sometimes leave out </file>: such a block ends
    at the next block, or at the end of the answer if its code fence is closed there. An open fence at the end means
    the answer was cut off, and that block is dropped. A code fence inside a block is dropped."""
    files = {}
    for match in FILE_TAG.finditer(answer):
        body = match.group(2)
        if match.group(3) is None and match.end() == len(answer) and not body.rstrip().endswith("```"):
            continue
        body = re.sub(r"^\s*```[a-zA-Z+]*\n", "", body)
        body = re.sub(r"\n```\s*$", "\n", body)
        files[Path(match.group(1)).name] = body.rstrip() + "\n"
    return files


def _save(kernel_dir: Path, prov: Provenance) -> None:
    tmp = kernel_dir / "provenance.json.tmp"
    tmp.write_text(prov.model_dump_json(indent=1, by_alias=True))
    tmp.replace(kernel_dir / "provenance.json")


def _record(prov: Provenance, kernel_dir: Path, step: Step | None) -> None:
    if step is not None:
        prov.steps.append(step)
    _save(kernel_dir, prov)


def _patterns(config: GeneratorConfig, kernel_id: str) -> list[Pattern]:
    """variants_per_kernel allocation patterns and hazard_variants_per_kernel hazard patterns, each a run of the
    configured list from a start that depends on the kernel, so the patterns spread over the kernels."""
    out = []
    for kind, count in (("allocation", config.variants_per_kernel), ("hazard", config.hazard_variants_per_kernel)):
        pool = [p for p in config.patterns if p.kind == kind]
        start = seed_of(kernel_id, "patterns", kind) % len(pool)
        out += [pool[(start + j) % len(pool)] for j in range(count)]
    return out


def _verdict_problem(v: ScoredVerdict) -> str:
    """What the scorer saw, in words for the model that wrote the file."""
    if v.build != 1:
        return f"It does not compile. Compiler errors:\n{v.build_error or '(no compiler message captured)'}"
    lines = []
    if v.F != 1 and v.mismatch:
        lines.append(f"The test reports a failed check: {v.mismatch}")
    elif v.F != 1:
        status = v.run_error.split(":")[0].removeprefix("exit ")
        how = RUN_FAILURES.get(status, "it ended without printing its result")
        lines.append(f"The test did not finish: {how}. Its last output: {v.run_error}")
    if v.R != 1 and v.alloc is not None:
        sites = ", ".join(s.site for s in v.alloc.sites[:3])
        lines.append(f"The real-time calls allocated heap memory ({v.alloc.allocs} allocations at {sites}).")
    if v.hazards is not None and v.hazards.hazard_cycles:
        sites = ", ".join(s.site for s in v.hazards.sites[:3])
        lines.append(f"The real-time calls made calls that can block or allocate: {sites}.")
    for f in v.static_hazards[:5]:
        lines.append(f"Line {f.line}, in {f.function}, on the real-time path: {f.what}.")
    for f in (v.growth_not_run or [])[:5]:
        lines.append(f"Line {f.line}, in {f.function}: {f.what} is on the real-time path but never runs in the "
                     "test's real-time calls, so nobody can check that it stays within reserved capacity. Let the "
                     "test reach it, or remove it.")
    return "\n".join(lines)


def _repairs_left(gen: Generator, idea: Idea, prov: Provenance) -> dict[RepairKind, int]:
    config = gen.config
    used = Counter("second" if r.kind == "second" else "author" for r in prov.repairs)
    author = config.models[idea.generator].repair_rounds - used["author"]
    second = config.models[config.models[idea.generator].checker].repair_rounds - used["second"]
    return {"kernel": author, "spec": author, "second": second}


def _repair_requests(gen: Generator, idea: Idea, kernel_dir: Path, result: GateResult,
                     prov: Provenance) -> list[tuple[str, RepairKind, str]]:
    """(model key, kind, prompt) for the repairs after result within each model's budget, empty when the failure is
    not one we repair. A failing second reference is repaired alongside the kernel when the fault is its own (its code
    does not build, it crashes where the first does not, or it fails the real-time checks). When the kernel passes and
    the second reference only gets other results, the author and the checker take turns: the author makes the spec
    exact first, because the trained model sees only the spec and the stub. G0 holds before any of these, so the test
    builds with the stub and a build error of the second reference means it left the stub's API."""
    rejected = result.rejected or ""
    spec = (kernel_dir / "spec.md").read_text()
    checker = gen.config.models[idea.generator].checker
    left = _repairs_left(gen, idea, prov)
    requests: list[tuple[str, RepairKind, str]] = []
    problem = None
    if rejected.startswith("G0") and result.g0 is not None:
        problem = ("stub.hpp does not compile and link with test.cpp, so the test uses something the stub does not "
                   f"declare, or the stub declares a method without a body. Compiler errors:\n"
                   f"{result.g0.stub.build_error or '(no compiler message captured)'}\n"
                   "test.cpp may use only the public API that stub.hpp declares and spec.md describes. Make the three "
                   "files agree: add what the test needs to spec.md and stub.hpp, or let test.cpp use the public API.")
    elif rejected.startswith("G1") and result.g1 is not None and "coverage" not in rejected:
        first, second = result.g1.references["reference.hpp"], result.g1.references["reference_2.hpp"]
        crashed_alone = second.F != 1 and not second.mismatch and not (first.F != 1 and not first.mismatch)
        own_fault = second.build != 1 or second.F == 1 or crashed_alone
        disagrees = (is_clean(first) and second.build == 1 and second.F != 1 and bool(second.mismatch)
                     and second.R == 1 and second.Rplus == 1)
        spec_turn = disagrees and left["spec"] > 0 and (not prov.repairs or prov.repairs[-1].kind != "spec")
        if spec_turn:
            requests.append((idea.generator, "spec", prompts.fill(
                prompts.REPAIR_SPEC, problem=_verdict_problem(second), spec=spec,
                reference=(kernel_dir / "reference.hpp").read_text(),
                second=(kernel_dir / "reference_2.hpp").read_text(), test_cpp=(kernel_dir / "test.cpp").read_text())))
        elif not is_clean(second) and (is_clean(first) or own_fault):
            requests.append((checker, "second", prompts.fill(
                prompts.REPAIR_SECOND, problem=_verdict_problem(second), spec=spec,
                stub=(kernel_dir / "stub.hpp").read_text(), reference=(kernel_dir / "reference_2.hpp").read_text())))
        if not is_clean(first):
            problem = _verdict_problem(first)
            if first.build == 1 and first.mismatch and first.mismatch == second.mismatch:
                problem += ("\nA second implementation, written independently from spec.md, fails the same check in "
                            "the same way. So the check in test.cpp is probably wrong. Unless spec.md clearly requires "
                            "this result, trace the value with rtk::trace instead of computing it, or fix the check.")
    elif rejected.startswith("G1") and result.g1 is not None:
        source = (kernel_dir / "reference.hpp").read_text().splitlines()
        missed = result.g1.coverage.missed if result.g1.coverage is not None else []
        problem = ("The test does not run these lines of the real-time path completely (every branch on a line "
                   "must run):\n" + "\n".join(f"- line {n}: `{source[n - 1].strip()}`" for n in missed[:12])
                   + "\nAdd inputs or events to test.cpp that make them run, with checks of the results. If a line "
                     "can never run, remove it from reference.hpp.") if missed else \
            "The instrumented test did not build or did not finish."
    elif rejected.startswith("G2 the stub"):
        problem = ("The test also passes with stub.hpp, whose methods only return default values, so the test "
                   "does not really check the results.")
    elif rejected.startswith("G2") and result.g2 is not None:
        problem = ("The test still passes when we make small changes to reference.hpp, so it does not check the "
                   "results closely enough. Changes it missed:\n" + "\n".join(f"- {s}" for s in result.g2.survivors[:8])
                   + "\nAdd checks to test.cpp that catch such changes.")
    if problem is not None:
        requests.append((idea.generator, "kernel", prompts.fill(
            prompts.REPAIR_KERNEL, problem=problem, spec=spec, reference=(kernel_dir / "reference.hpp").read_text(),
            stub=(kernel_dir / "stub.hpp").read_text(), test_cpp=(kernel_dir / "test.cpp").read_text())))
    return [r for r in requests if left[r[1]] > 0]


def _stats(kernel_dir: Path, result: GateResult) -> Stats:
    reference = (kernel_dir / "reference.hpp").read_text()
    verdict = result.g1.references["reference.hpp"]
    coverage = result.g1.coverage
    return Stats(reference_lines=sum(1 for line in reference.splitlines() if line.strip()),
                 rt_functions=len(coverage.functions), rt_line_coverage=round(coverage.fraction, 3),
                 guarded_calls=verdict.alloc.cycles if verdict.alloc is not None else 0,
                 framework_parts=[p for p in FRAMEWORK_PARTS if p in reference],
                 message_types=sorted(set(re.findall(r"rtfw::(\w+)", reference)) - set(FRAMEWORK_PARTS)
                                      - {"ControllerInterface", "ReturnCode", "Time", "Duration", "Logger"}),
                 kill_rate=round(result.g2.kill_rate, 3), kept_variants=len(result.g3.kept),
                 kept_hazard_variants=len(result.g3.kept_hazard))


def _draft(gen: Generator, idea: Idea, kernel_dir: Path, prov: Provenance) -> bool:
    """The kernel files and the second reference, from the models or their saved answers. False when an answer lacks a
    file, and then prov records the rejection."""
    config = gen.config
    answers = kernel_dir / "answers"
    checker = config.models[idea.generator].checker
    answers.mkdir(parents=True, exist_ok=True)

    text, step = gen.ask(idea.generator, prompts.fill(
        prompts.KERNEL, name=idea.name, cls=idea.cls, domain=idea.domain, summary=idea.summary),
        config.max_tokens.kernel, f"{idea.id}/kernel", answers / "kernel.txt")
    _record(prov, kernel_dir, step)
    files = files_in(text)
    missing = [name for name in KERNEL_FILES if name not in files]
    if missing:
        prov.rejected, prov.done = "format: missing " + ", ".join(missing), True
        _save(kernel_dir, prov)
        return False
    files["test.cpp"] = TEST_INCLUDE.sub('#include "kernel.hpp"', files["test.cpp"])
    for name in KERNEL_FILES:
        (kernel_dir / name).write_text(files[name])

    text, step = gen.ask(checker, prompts.fill(
        prompts.SECOND_REFERENCE, spec=files["spec.md"], stub=files["stub.hpp"]),
        config.max_tokens.second_reference, f"{idea.id}/second_reference", answers / "second_reference.txt")
    _record(prov, kernel_dir, step)
    second = files_in(text).get("reference.hpp")
    if second is None:
        prov.rejected, prov.done = "format: second reference missing", True
        _save(kernel_dir, prov)
        return False
    (kernel_dir / "reference_2.hpp").write_text(second)
    return True


def _variants(gen: Generator, idea: Idea, kernel_dir: Path, prov: Provenance) -> list[Path]:
    """The allocating and hazard variants of the current reference.hpp, from the author or its saved answers, written
    to variants/<pattern>.hpp. A saved answer is named by the reference's hash, so a repaired reference gets new variants
    and a variant of an earlier reference is never scored."""
    reference = (kernel_dir / "reference.hpp").read_text()
    spec = (kernel_dir / "spec.md").read_text()
    tag = hashlib.sha256(reference.encode()).hexdigest()[:8]
    (kernel_dir / "variants").mkdir(exist_ok=True)
    written = []
    for pattern in _patterns(gen.config, idea.id):
        template = prompts.VARIANT if pattern.kind == "allocation" else prompts.VARIANT_HAZARD
        text, step = gen.ask(idea.generator, prompts.fill(
            template, pattern=pattern.name, about=pattern.about, spec=spec, reference=reference),
            gen.config.max_tokens.variant, f"{idea.id}/variant_{pattern.name}",
            kernel_dir / "answers" / f"variant_{pattern.name}_{tag}.txt")
        _record(prov, kernel_dir, step)
        variant = files_in(text).get("variant.hpp")
        if variant is not None:
            path = kernel_dir / "variants" / f"{pattern.name}.hpp"
            path.write_text(variant)
            written.append(path)
    return written


def _gate_and_repair(gen: Generator, idea: Idea, kernel_dir: Path, prov: Provenance, malloc_guard: Path,
                     jobs: int) -> Provenance:
    """Gates, then repairs by the author of each failing file while that model has repairs left, until the gates
    accept or no repair is left. The variants for G3 are written once G0 to G2 pass, from the reference that passed.
    Repairs already in prov count against the budgets."""
    config = gen.config
    answers = kernel_dir / "answers"
    round_ = max((r.round for r in prov.repairs), default=0)
    while True:
        result = run_gates(kernel_dir, config, malloc_guard, jobs)
        if result.rejected is None:
            result = gate_variants(kernel_dir, result, _variants(gen, idea, kernel_dir, prov), malloc_guard, jobs)
        prov.rounds.append(result)
        _save(kernel_dir, prov)
        if result.rejected is None:
            break
        requests = _repair_requests(gen, idea, kernel_dir, result, prov)
        if not requests:
            break
        round_ += 1
        changed_any = False
        for key, kind, prompt in requests:
            step_name = f"repair{round_}_{kind}"
            text, step = gen.ask(key, prompt, config.max_tokens.repair, f"{idea.id}/{step_name}",
                                 answers / f"{step_name}.txt")
            _record(prov, kernel_dir, step)
            fixed = files_in(text)
            if kind == "second":
                fixed = {"reference_2.hpp": fixed["reference.hpp"]} if "reference.hpp" in fixed else {}
            else:
                fixed = {name: body for name, body in fixed.items() if name in KERNEL_FILES}
                if "test.cpp" in fixed:
                    fixed["test.cpp"] = TEST_INCLUDE.sub('#include "kernel.hpp"', fixed["test.cpp"])
            for name, body in fixed.items():
                (kernel_dir / name).write_text(body)
            prov.repairs.append(Repair(round=round_, kind=kind, after=result.rejected or "", by=gen.served[key],
                                       files=sorted(fixed)))
            changed_any = changed_any or bool(fixed) or kind == "spec"  # a spec turn hands the next one to the checker
        if not changed_any:
            break
    prov.rejected = result.rejected
    prov.stats = _stats(kernel_dir, result) if result.rejected is None else None
    prov.done = True
    _save(kernel_dir, prov)
    return prov


def build_candidate(gen: Generator, idea: Idea, out: Path, malloc_guard: Path, jobs: int,
                    retry_rejected: bool) -> Provenance:
    """One candidate from the idea to the gates' verdict. Raises BudgetExhausted when the ledger is full. A finished
    candidate is returned as it is, unless retry_rejected and the gates rejected it: then its gates and repairs continue
    from its current files (after a G3 rejection with new variants of the current reference)."""
    kernel_dir = out / "candidates" / idea.id
    pfile = kernel_dir / "provenance.json"
    checker = gen.config.models[idea.generator].checker
    if pfile.exists():
        prov = Provenance.model_validate_json(pfile.read_text())
        if prov.done and retry_rejected and (prov.rejected or "").startswith(("G1", "G2", "G3")):
            prov.done = False
            return _gate_and_repair(gen, idea, kernel_dir, prov, malloc_guard, jobs)
        if prov.done:
            _save(kernel_dir, prov)  # in the current shape
            return prov
        prov.error, prov.rounds, prov.repairs = None, [], []
    else:
        prov = Provenance(id=idea.id, idea=idea, generator_model=gen.served[idea.generator],
                          checker_model=gen.served[checker], prompt_version=gen.config.prompt_version,
                          generator_sampling=gen.config.models[idea.generator].sampling,
                          checker_sampling=gen.config.models[checker].sampling)
    if not _draft(gen, idea, kernel_dir, prov):
        return prov
    return _gate_and_repair(gen, idea, kernel_dir, prov, malloc_guard, jobs)


def _parse_ideas(text: str, domain: str, key: str, count: int) -> list[Idea]:
    ideas: list[Idea] = []
    for line in text.splitlines():
        line = line.strip().strip(",")
        if not line.startswith("{"):
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:  # model output: a malformed line is skipped
            continue
        name, cls = str(raw.get("name", "")), str(raw.get("class", ""))
        if (re.fullmatch(r"[a-z][a-z0-9_]{2,40}", name) and re.fullmatch(r"[A-Z][A-Za-z0-9]{2,40}", cls)
                and name not in {i.name for i in ideas}):
            ideas.append(Idea(domain=domain, name=name, cls=cls, summary=str(raw.get("summary", ""))[:400],
                              generator=key))
    return ideas[:count]


def get_ideas(gen: Generator, out: Path, per_model: int, workers: int, authors: list[str]) -> list[Idea]:
    """per_model ideas for each author, spread evenly over the domains, from saved answers where they exist, with the
    authors alternating."""
    per_domain = -(-per_model // len(gen.config.domains))
    jobs = [(d, key) for key in authors for d in gen.config.domains]

    def one(job: tuple[Domain, str]) -> list[Idea]:
        domain, key = job
        prompt = prompts.fill(prompts.IDEAS, domain=domain.name, about=domain.about,
                              n=str(gen.config.ideas_per_domain))
        text, _ = gen.ask(key, prompt, gen.config.max_tokens.ideas, f"ideas/{domain.name}/{key}",
                          out / "ideas" / f"{domain.name}__{key}.txt")
        return _parse_ideas(text, domain.name, key, per_domain)

    with ThreadPoolExecutor(workers) as pool:
        found = [idea for ideas in pool.map(one, jobs) for idea in ideas]
    by_model: dict[str, list[Idea]] = defaultdict(list)
    for idea in found:
        by_model[idea.generator].append(idea)
    # Alternate the models, so a run that stops at the budget has measured both.
    rounds = zip_longest(*(ideas[:per_model] for ideas in by_model.values()))
    return [idea for row in rounds for idea in row if idea is not None]


def cmd_run(args: argparse.Namespace) -> None:
    config = GeneratorConfig.model_validate_json(args.config.read_text())
    budget_config = BudgetConfig.model_validate_json(args.budget.read_text())
    if args.stop_at_usd is not None:
        budget_config = budget_config.model_copy(update={"stop_at_usd": min(args.stop_at_usd,
                                                                            budget_config.stop_at_usd)})
    client = OpenAI(max_retries=5, timeout=FOUNDRY_TIMEOUT_SECONDS)
    budget = Budget(budget_config, args.ledger, client)
    served = {key: os.environ[spec.env] for key, spec in config.models.items()}
    gen = Generator(config, budget, served)
    authors = args.authors or list(config.models)
    unknown = sorted(set(authors) - set(config.models))
    if unknown:
        raise SystemExit(f"--authors {unknown} are not models of {args.config}: {sorted(config.models)}")
    args.out.mkdir(parents=True, exist_ok=True)
    ideas = get_ideas(gen, args.out, args.per_model, args.workers, authors)
    if args.retry_rejected:  # only candidates that exist, no new ones
        ideas = [i for i in ideas if (args.out / "candidates" / i.id / "provenance.json").exists()]
    print(f"{len(ideas)} ideas, ledger at {budget.spent:.4f} USD, stop at {budget_config.stop_at_usd} USD", flush=True)
    stop = threading.Event()
    lock = threading.Lock()
    finished = Counter()

    def one(idea: Idea) -> None:
        if stop.is_set():
            return
        try:
            prov = build_candidate(gen, idea, args.out, args.malloc_guard, args.jobs, args.retry_rejected)
            outcome = "accepted" if prov.accepted else prov.rejected
        except BudgetExhausted as e:
            stop.set()
            outcome = f"budget: {e}"
        except Exception as e:  # noqa: BLE001  an API or scorer error stops this candidate, recorded for a rerun
            outcome = f"error: {e!r}"[:400]
            kernel_dir = args.out / "candidates" / idea.id
            if (kernel_dir / "provenance.json").exists():
                prov = Provenance.model_validate_json((kernel_dir / "provenance.json").read_text())
                prov.error = outcome
                _save(kernel_dir, prov)
        with lock:
            finished["done"] += 1
            print(f"[{finished['done']}/{len(ideas)}] {idea.id}: {outcome} (ledger {budget.spent:.4f} USD)",
                  flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, ideas))
    report(args.out, args.ledger)


def _stage(prov: Provenance) -> str:
    if prov.error:
        return "error"
    if not prov.done:
        return "open"
    if prov.rejected is None:
        return "accepted"
    if prov.rejected.startswith("G1"):
        return "G1 coverage" if "coverage" in prov.rejected else "G1 verdict"
    return prov.rejected.split(" ")[0].rstrip(":")


def report(out: Path, ledger: Path | None) -> None:
    provs = [Provenance.model_validate_json(p.read_text()) for p in sorted(out.glob("candidates/*/provenance.json"))]
    stages = ["accepted", "format", "G0", "G1 verdict", "G1 coverage", "G2", "G3", "error", "open"]
    print("\n| Generator | Candidates | " + " | ".join(stages) + " | after repair | USD | USD per accepted | "
          "tokens per accepted |")
    print("|---|---|" + "---|" * len(stages) + "---|---|---|---|")
    by_model: dict[str, list[Provenance]] = defaultdict(list)
    for prov in provs:
        by_model[prov.generator_model].append(prov)
    for model, group in sorted(by_model.items()):
        counts = Counter(_stage(p) for p in group)
        usd = sum(s.usd for p in group for s in p.steps)
        tokens = sum(s.prompt_tokens + s.completion_tokens for p in group for s in p.steps)
        accepted = counts["accepted"]
        repaired = sum(1 for p in group if p.accepted and p.repairs)
        per = (f"{usd / accepted:.3f}", f"{tokens / accepted:,.0f}") if accepted else ("n/a", "n/a")
        print(f"| {model} | {len(group)} | " + " | ".join(str(counts[s]) for s in stages)
              + f" | {repaired} | {usd:.3f} | {per[0]} | {per[1]} |")
    stats = [p.stats for p in provs if p.stats is not None]
    if stats:
        print("\nAccepted kernels, medians: " + ", ".join(
            f"{name} {statistics.median(getattr(s, name) for s in stats)}"
            for name in ("reference_lines", "rt_functions", "rt_line_coverage", "guarded_calls", "kill_rate",
                         "kept_variants", "kept_hazard_variants")))
        parts = Counter(part for s in stats for part in s.framework_parts)
        print("Framework parts used: " + ", ".join(f"{k} {v}/{len(stats)}" for k, v in parts.most_common()))
    if ledger is not None and ledger.exists():
        entries = [LedgerEntry.model_validate_json(line) for line in ledger.read_text().splitlines()]
        ideas = sum(e.usd for e in entries if e.purpose.startswith("ideas/"))
        print(f"Ledger: {sum(e.usd for e in entries):.4f} USD in total, of which ideas {ideas:.4f} USD.")


def cmd_selftest(args: argparse.Namespace) -> None:
    """The gates on the hand-written fixtures, without a model: each must pass with its reference as the second one,
    keeping every fixture variant in its kind (allocating or hazard, as named in FIXTURE_VARIANTS), a copy whose test
    checks nothing must fail G2, and a copy whose stub declares nothing must fail G0."""
    config = GeneratorConfig.model_validate_json(args.config.read_text())
    ok = True
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        for fixture in sorted(FIXTURES.iterdir()):
            for case, expected in (("", None), ("weak", "G2"), ("empty_stub", "G0")):
                kernel_dir = Path(tmp) / f"{fixture.name}{'_' + case if case else ''}"
                shutil.copytree(fixture, kernel_dir)
                shutil.copy(kernel_dir / "reference.hpp", kernel_dir / "reference_2.hpp")
                if case == "empty_stub":
                    (kernel_dir / "stub.hpp").write_text("#pragma once\n")
                if case == "weak":  # every check still evaluates its expression, so the calls in it run, and then passes
                    test = (kernel_dir / "test.cpp").read_text().replace(
                        '#include "rtk/check.hpp"\n',
                        '#include "rtk/check.hpp"\n#define expect(run, ok, ...) expect(run, ((void)(ok), true))\n'
                        '#define trace(run, label, value) trace(run, label, 0.0 * (value))\n')
                    (kernel_dir / "test.cpp").write_text(test)
                result = run_gates(kernel_dir, config, args.malloc_guard, args.jobs)
                if result.rejected is None:
                    result = gate_variants(kernel_dir, result, sorted((kernel_dir / "variants").glob("*.hpp")),
                                           args.malloc_guard, args.jobs)
                kept = (result.g3.kept, result.g3.kept_hazard) if result.g3 else None
                passed = (result.rejected or "").startswith(expected) if expected else \
                    result.rejected is None and kept == FIXTURE_VARIANTS[fixture.name]
                ok &= passed
                coverage = result.g1.coverage.fraction if result.g1 and result.g1.coverage else None
                kill = result.g2.kill_rate if result.g2 else None
                print(f"{kernel_dir.name}: {result.rejected or 'accepted'} (coverage {coverage}, kill rate {kill}, "
                      f"kept allocating and hazard variants {kept}) {'as expected' if passed else 'WRONG'}", flush=True)
    print("selftest passed" if ok else "selftest FAILED")
    raise SystemExit(0 if ok else 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--ledger", type=Path, required=True)
    run.add_argument("--config", type=Path, default=Path(__file__).parents[1] / "configs" / "framework_generator.json")
    run.add_argument("--budget", type=Path, default=Path(__file__).parents[1] / "configs" / "foundry_budget.json")
    run.add_argument("--stop-at-usd", type=float, default=None, help="a lower stop than the budget file's, for a pilot")
    run.add_argument("--per-model", type=int, required=True)
    run.add_argument("--authors", nargs="+", default=None,
                     help="model keys whose ideas become candidates (default: every model in the config)")
    run.add_argument("--malloc-guard", type=Path, default=Path("/opt/malloc_guard"))
    run.add_argument("--workers", type=int, default=6, help="candidates built at once")
    run.add_argument("--jobs", type=int, default=4, help="scorer runs at once per candidate")
    run.add_argument("--retry-rejected", action="store_true",
                     help="continue the candidates that exist: those the gates rejected (repairs within each author's "
                          "budget, new variants after G3) and those a stop left open. Starts no new candidate")
    rep = sub.add_parser("report")
    rep.add_argument("--out", type=Path, required=True)
    rep.add_argument("--ledger", type=Path, default=None)
    test = sub.add_parser("selftest")
    test.add_argument("--config", type=Path, default=Path(__file__).parents[1] / "configs" / "framework_generator.json")
    test.add_argument("--malloc-guard", type=Path, default=Path("/opt/malloc_guard"))
    test.add_argument("--work", type=Path, required=True, help="a folder outside /tmp for the copies")
    test.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.command == "run":
        cmd_run(args)
    elif args.command == "report":
        report(args.out, args.ledger)
    else:
        cmd_selftest(args)


if __name__ == "__main__":
    main()
