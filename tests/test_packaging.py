"""Checks on pyproject.toml: the declared dependencies and the pytest configuration."""

import ast
import importlib.util
import os
import re
import sys
import tomllib
import warnings

import numba.core.errors
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Import names that differ from the name of the distribution providing them.
DISTRIBUTIONS = {"cirq": "cirq-core"}


def _third_party_imports(package_dir):
    names = set()
    for root, _, files in os.walk(package_dir):
        for name in files:
            if name.endswith(".py"):
                with open(os.path.join(root, name), encoding="utf-8") as f:
                    tree = ast.parse(f.read())
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        names.update(alias.name.split(".")[0] for alias in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.level == 0:
                        names.add(node.module.split(".")[0])
    return names - set(sys.stdlib_module_names) - {"sdim"}


def test_declared_dependencies_are_the_ones_sdim_imports():
    """pyproject.toml used to require Diophantine and networkx, which nothing imports, and the cirq
    metapackage with its vendor packages, where `import cirq` only needs cirq-core. Each dependency
    has a plain floor, which the floors job in tests.yml installs."""
    with open(os.path.join(REPO, "pyproject.toml"), "rb") as f:
        dependencies = tomllib.load(f)["project"]["dependencies"]
    for dep in dependencies:
        assert re.fullmatch(r"[A-Za-z0-9._-]+>=[0-9][0-9.]*", dep), dep
    declared = {dep.split(">=")[0].lower() for dep in dependencies}
    imported = {DISTRIBUTIONS.get(name, name) for name in _third_party_imports(os.path.join(REPO, "sdim"))}
    assert declared == imported


def test_the_licenses_of_the_linked_libraries_are_shipped():
    """The wheels link nanobind and robin-map, whose licenses ask for their notices in binary copies."""
    with open(os.path.join(REPO, "pyproject.toml"), "rb") as f:
        config = tomllib.load(f)
    assert config["project"]["license-files"] == ["LICENSE", "THIRD_PARTY_NOTICES.txt"]
    assert not {"/LICENSE", "/THIRD_PARTY_NOTICES.txt"} & set(config["tool"]["scikit-build"]["sdist"]["exclude"])
    with open(os.path.join(REPO, "THIRD_PARTY_NOTICES.txt"), encoding="utf-8") as f:
        text = f.read()
    for notice in ("Copyright (c) 2022 Wenzel Jakob", "Redistributions in binary form must reproduce",
                   "Copyright (c) 2017 Thibaut Goetghebuer-Planchon", "MIT License"):
        assert notice in text


@pytest.mark.parametrize("module", ["sdim", "sdim.dem", "sdim.tableau.tableau_prime"])
def test_warnings_from_sdim_modules_are_errors(module):
    """A dependency's DeprecationWarning about a call that sdim makes is attributed to the sdim
    module making it; the filterwarnings setting turns it into a test failure."""
    with pytest.raises(DeprecationWarning):
        warnings.warn_explicit("deprecated", DeprecationWarning, module.replace(".", "/") + ".py", 1,
                               module=module)


@pytest.mark.parametrize("category", ["NumbaDeprecationWarning", "NumbaPendingDeprecationWarning"])
def test_numba_deprecations_are_errors(category):
    """numba re-emits a warning about a jitted function from its own files (for example a reflected
    list argument, reported from numba/core/ir_utils.py), which the sdim module filter misses."""
    category = getattr(numba.core.errors, category)
    with pytest.raises(category):
        warnings.warn_explicit("deprecated", category, numba.core.errors.__file__, 1)


def _workflow_jobs(name):
    """The text of each job of .github/workflows/<name>, by job id."""
    with open(os.path.join(REPO, ".github", "workflows", name), encoding="utf-8") as f:
        body = f.read().split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([\w-]+):\n", body, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


def test_every_uploaded_distribution_is_installed_and_tested_before_its_upload():
    """publish.yml uploads every dist-* artifact of wheels.yml. cibuildwheel tests the binary
    wheels. The job that uploads the sdist and the pure-Python wheel must install each of those
    files, not the checkout, and run the tests on it before the upload."""
    jobs = _workflow_jobs("wheels.yml")
    assert {name for name, text in jobs.items() if "name: dist-" in text} == {"binary", "pure"}
    assert "pypa/cibuildwheel@" in jobs["binary"]
    pure = jobs["pure"]
    upload = pure.index("actions/upload-artifact@")
    installs = [pure.find("pip install " + f) for f in ("dist/sdim-*-py3-none-any.whl", "dist/sdim-*.tar.gz")]
    assert all(0 <= i < upload for i in installs), installs
    for start, end in zip(sorted(installs), sorted(installs)[1:] + [upload]):
        assert "-m pytest" in pure[start:end]


WORKFLOWS = os.path.join(REPO, ".github", "workflows")


def _workflow(name):
    with open(os.path.join(WORKFLOWS, name), encoding="utf-8") as f:
        return f.read()


def _workflow_names():
    return sorted(n for n in os.listdir(WORKFLOWS) if n.endswith((".yml", ".yaml")))


def _triggers(name):
    """The `on:` block of a workflow, up to the next top-level key."""
    return re.search(r"^on:\n(.*?)^\S", _workflow(name), re.M | re.S).group(1)


def _steps(job_text):
    """The steps of a job, each as its text, in order."""
    return re.split(r"^      - ", job_text.split("\n    steps:\n", 1)[1], flags=re.M)[1:]


@pytest.mark.parametrize("name", _workflow_names())
def test_workflows_grant_least_privilege(name):
    """Every workflow reads the repository at most, and a job asks for more only where it needs
    it: the Pages deployment of docs.yml writes Pages with an OIDC token, and the release job of
    publish.yml makes tags and releases. The uploads to PyPI and TestPyPI use an API token, so no
    other job gets id-token."""
    allowed = {("docs.yml", "deploy"): {"pages", "id-token"}, ("publish.yml", "github-release"): {"contents"}}
    text = _workflow(name)
    header = text.split("\njobs:\n", 1)[0]
    assert re.search(r"^permissions:(?: \{\}\n|\n  contents: read\n(?!  ))", header, re.M), name
    for job, body in _workflow_jobs(name).items():
        writes = set(re.findall(r"^\s+([\w-]+): write$", body, re.M))
        assert writes == allowed.get((name, job), set()), (name, job)
        block = re.search(r"^    permissions:\n((?:      .*\n)+)", body, re.M)
        if block:
            assert set(re.findall(r"^      [\w-]+: (\w+)$", block.group(1), re.M)) <= {"read", "write"}
    assert "id-token" not in text or name == "docs.yml"


def test_actions_images_and_tools_are_pinned():
    """Every action is pinned to a full commit SHA with its tag in a comment, every container
    image to a digest, and every package a workflow installs by name to an exact version.
    Dependabot keeps the actions current."""
    for name in _workflow_names():
        text = _workflow(name)
        for ref in re.findall(r"^\s*(?:- )?uses: (.*)$", text, re.M):
            assert (re.fullmatch(r"\./\.github/workflows/[\w-]+\.yml", ref)
                    or re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40} # v\d+(\.\d+)*", ref)), (name, ref)
        for image in re.findall(r"^\s+container: (\S+)", text, re.M):
            assert re.search(r"@sha256:[0-9a-f]{64}$", image), (name, image)
        # Commands, not the comments or the quoted step labels that name them.
        code = re.sub(r"^\s*#.*$", "", text, flags=re.M)
        for command in re.findall(r"(?<![\"`])pip install ([^\n&;|]*)", code):
            words = iter(command.split())
            for word in words:
                if word in ("-r", "--requirement"):
                    next(words)
                elif not (word.startswith(("-", ".", '"', "'", "$")) or "/" in word):
                    assert re.fullmatch(r"[\w.-]+==[\w.]+", word), (name, command)
    with open(os.path.join(REPO, ".github", "dependabot.yml"), encoding="utf-8") as f:
        assert re.search(r'package-ecosystem: "?github-actions"?', f.read())
    # What cibuildwheel installs to test the wheels, for every platform and override.
    with open(os.path.join(REPO, "pyproject.toml"), "rb") as f:
        cibw = tomllib.load(f)["tool"]["cibuildwheel"]
    tables = [cibw] + [cibw[p] for p in ("linux", "macos", "windows") if p in cibw] + cibw.get("overrides", [])
    requires = [r for table in tables for r in table.get("test-requires", [])]
    assert requires and all(re.fullmatch(r"[\w.-]+==[\w.]+", r) for r in requires), requires


def test_publish_checks_the_version_before_uploading():
    """The version check blocks, then the comparison with PyPI decides whether a push to main
    uploads, and the upload resumes a partial one with --skip-existing."""
    steps = _steps(_workflow_jobs("publish.yml")["publish"])
    at = {key: next(i for i, s in enumerate(steps) if key in s)
          for key in ("bash .github/scripts/bump_version.sh --check\n", "pypi_release_state.py",
                      "actions/download-artifact@", "twine upload")}
    order = sorted(at, key=at.get)
    assert order.index("bash .github/scripts/bump_version.sh --check\n") < order.index("twine upload")
    assert at["actions/download-artifact@"] < at["pypi_release_state.py"] < at["twine upload"]
    compare = steps[at["pypi_release_state.py"]]
    assert "id: pypi" in compare and "if:" not in compare
    assert "--mode \"$MODE\" --before \"$BEFORE\" dist" in compare
    assert "MODE: ${{ github.event_name == 'push' && 'push' || 'pr' }}" in compare
    # The commit before the push reaches the script through the environment only.
    assert "BEFORE: ${{ github.event.before }}" in compare
    assert "${{" not in compare.split("run:", 1)[1]
    upload = steps[at["twine upload"]]
    assert "steps.pypi.outputs.upload == 'true'" in upload and "--skip-existing" in upload
    assert "--pypi" not in _workflow("publish.yml")


@pytest.mark.parametrize("name", ["publish.yml", "publish_test.yml"])
def test_uploads_wait_for_every_test_and_wheel_job_of_the_same_run(name):
    """The upload job needs the jobs that call tests.yml and wheels.yml in the same run, and
    no job of either may fail without failing the call."""
    jobs = _workflow_jobs(name)
    callers = {re.search(r"^    uses: \./\.github/workflows/(\S+)$", body, re.M).group(1): job
               for job, body in jobs.items() if re.search(r"^    uses: ", body, re.M)}
    assert set(callers) == {"tests.yml", "wheels.yml"}, callers
    upload = [job for job, body in jobs.items() if "twine upload" in body]
    assert len(upload) == 1
    needs = re.search(r"^    needs: \[(.*)\]$", jobs[upload[0]], re.M).group(1)
    assert {n.strip() for n in needs.split(",")} >= set(callers.values())
    assert not re.search(r"^    if:", jobs[upload[0]], re.M)
    for called in callers:
        assert re.search(r"^  workflow_call:", _triggers(called), re.M), called
        assert "continue-on-error" not in _workflow(called), called


def test_publish_runs_as_a_dry_run_on_pull_requests_into_main():
    """Pull requests into main run the whole chain, version check included, and only a push to
    main uploads."""
    assert re.search(r"^  pull_request:\n    branches: \[main\]$", _triggers("publish.yml"), re.M)
    assert re.search(r"^  push:\n    branches: \[main\]$", _triggers("publish.yml"), re.M)
    steps = _steps(_workflow_jobs("publish.yml")["publish"])
    uploads = [s for s in steps if "twine upload" in s]
    assert len(uploads) == 1
    assert "if: github.event_name == 'push' && github.ref == 'refs/heads/main' && " in uploads[0]
    assert all("if:" not in s for s in steps if "twine upload" not in s)


def test_only_the_release_job_of_the_repository_itself_may_write():
    """A push to main makes the missing GitHub releases once the upload is through, and a pull request
    only shows them. Forks do neither."""
    assert re.search(r"^permissions:\n  contents: read$", _workflow("publish.yml"), re.M)
    jobs = _workflow_jobs("publish.yml")
    assert [job for job, body in jobs.items() if ": write" in body] == ["github-release"]
    for job, event in (("github-release", "push"), ("github-release-dry-run", "pull_request")):
        body = jobs[job]
        assert re.search(r"^    needs: \[publish\]$", body, re.M)
        condition = re.search(r"^    if: (.*)$", body, re.M).group(1)
        assert f"github.event_name == '{event}'" in condition and "github.repository == 'events555/sdim'" in condition
        assert "persist-credentials: false" in body and "fetch-depth: 0" in body
        steps = [s for s in _steps(body) if "GH_TOKEN" in s]
        assert len(steps) == 1 and "github_releases.py" in steps[0] and "--current-is-published" in steps[0]
        assert "STATE: ${{ needs.publish.outputs.state }}" in steps[0] and '--state "$STATE"' in steps[0]
        assert ("--dry-run" in steps[0]) == (event == "pull_request")
    assert "github.ref == 'refs/heads/main'" in jobs["github-release"]
    assert "      state: ${{ steps.pypi.outputs.state }}\n" in jobs["publish"]


def test_testpypi_upload_skips_existing_files():
    upload = [s for s in _steps(_workflow_jobs("publish_test.yml")["publish"]) if "twine upload" in s]
    assert len(upload) == 1 and "--skip-existing" in upload[0]


@pytest.mark.parametrize("name", ["tests.yml", "wheels.yml"])
def test_a_push_to_main_or_dev_runs_tests_and_wheels_once(name):
    """publish.yml and publish_test.yml call tests.yml and wheels.yml on main and dev and on
    pull requests into main, so their own triggers leave those out. Every other branch, tag and
    pull request still runs them directly."""
    triggers = _triggers(name)
    assert re.search(r"^  push:\n    branches-ignore: \[main, dev\]\n    tags: \[\"\*\*\"\]$", triggers, re.M)
    assert re.search(r"^  pull_request:\n    branches-ignore: \[main\]$", triggers, re.M)


def test_docs_deploy_only_the_api_site_one_at_a_time():
    docs = _workflow("docs.yml")
    assert re.search(r"^concurrency:\n  group: pages\n  cancel-in-progress: false$", docs, re.M)
    out = re.search(r"pdoc .*--output-dir (\S+?)/? sdim$", docs, re.M).group(1)
    assert out.strip("./") not in ("", "docs")
    assert re.search(r"^          path: %s/?$" % re.escape(out), docs, re.M)


def test_tomography_runs_on_main_without_naming_another_branch():
    tests = _workflow("tests.yml")
    assert set(re.findall(r"refs/heads/([\w./-]+)", tests)) <= {"main"}
    step = next(s for s in _steps(_workflow_jobs("tests.yml")["test"]) if "tests/test_tomography.py\n" in s + "\n"
                and "--ignore" not in s)
    assert "github.event_name == 'push' && github.ref == 'refs/heads/main'" in step
    assert "github.event_name == 'pull_request' && github.base_ref == 'main'" in step


def _trigger_filters(name):
    """Each event of a workflow's `on:` with its filters, e.g. {"push": {"branches": ["main"]}}."""
    events, event, key = {}, None, None
    for line in _triggers(name).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if m := re.fullmatch(r"  ([\w-]+):\s*", line):
            event = m.group(1)
            events[event] = {}
        elif m := re.fullmatch(r"    ([\w-]+):\s*(?:\[(.*)\])?\s*", line):
            key = m.group(1)
            events[event][key] = [v.strip().strip("\"'") for v in m.group(2).split(",")] if m.group(2) else []
        elif m := re.fullmatch(r"      - (.*)", line):
            events[event][key].append(m.group(1).strip().strip("\"'"))
    return events


def _runs(kind, ref):
    """How many times each workflow runs for one event: a push of branch `ref` ("push"), of tag
    `ref` ("tag"), or a pull request into branch `ref` ("pull_request"), counting the workflows
    that a triggered workflow calls."""
    import collections
    import fnmatch
    runs = collections.Counter()
    for name in _workflow_names():
        filters = _trigger_filters(name).get("push" if kind == "tag" else kind)
        if filters is None:
            continue
        match = lambda key: any(fnmatch.fnmatchcase(ref, p) for p in filters[key])
        if kind == "tag":
            hit = not filters or ("tags" in filters and match("tags"))
        elif "branches" in filters:
            hit = match("branches")
        elif "branches-ignore" in filters:
            hit = not match("branches-ignore")
        else:
            hit = "tags" not in filters
        if hit:
            runs[name] += 1
            for called in re.findall(r"^    uses: \./\.github/workflows/(\S+)$", _workflow(name), re.M):
                assert not re.search(r"^    uses: \./", _workflow(called), re.M), called
                runs[called] += 1
    return dict(runs)


@pytest.mark.parametrize("kind, ref, expected", [
    ("pull_request", "main", {"publish.yml": 1, "tests.yml": 1, "wheels.yml": 1, "canary.yml": 1}),
    ("pull_request", "feature", {"tests.yml": 1, "wheels.yml": 1, "canary.yml": 1}),
    ("push", "main", {"publish.yml": 1, "tests.yml": 1, "wheels.yml": 1, "canary.yml": 1, "docs.yml": 1}),
    ("push", "dev", {"publish_test.yml": 1, "tests.yml": 1, "wheels.yml": 1, "canary.yml": 1}),
    ("push", "feature", {"tests.yml": 1, "wheels.yml": 1, "canary.yml": 1}),
    ("tag", "v9.9.9", {"tests.yml": 1, "wheels.yml": 1, "canary.yml": 1}),
])
def test_every_event_runs_the_tests_and_wheels_once(kind, ref, expected):
    """A pull request into main runs tests.yml and wheels.yml once, inside publish.yml's dry run,
    and a push to main or dev once, inside the publish workflow. Every other branch, pull request
    and tag runs them directly, as before the publish workflows called them."""
    assert _runs(kind, ref) == expected


def test_lint_job_audits_the_workflows():
    """The lint job fails on any actionlint finding (with shellcheck) and any zizmor finding of
    its offline audits at the default persona, except the rules .github/zizmor.yml accepts, each
    with a comment that says why."""
    lint = _workflow_jobs("tests.yml")["lint"]
    runs = [s.strip() for s in re.findall(r"^      - run: (.*)$", lint, re.M)]
    assert "actionlint" in runs and "zizmor --offline .github" in runs
    install = next(r for r in runs if r.startswith("pip install"))
    for tool in ("actionlint-py==", "shellcheck-py==", "zizmor=="):
        assert tool in install
    assert "--persona" not in lint and "--no-exit-codes" not in lint and "continue-on-error" not in lint
    with open(os.path.join(REPO, ".github", "zizmor.yml"), encoding="utf-8") as f:
        config = f.read()
    rules = re.findall(r"^  ([\w-]+):$", config, re.M)
    assert rules == ["use-trusted-publishing", "self-repository"]
    for rule in rules:
        assert re.search(r"^  # .*\n(?:  # .*\n)*  %s:$" % rule, config, re.M), rule
    assert "disable" not in config


def test_the_container_digest_says_who_updates_it():
    wheels = _workflow("wheels.yml")
    at = wheels.index("container: python:")
    assert "Dependabot does not update" in wheels[wheels.rindex("\n\n", 0, at):at]


def _audit_pins():
    spec = importlib.util.spec_from_file_location("audit_pins", os.path.join(REPO, ".github", "scripts", "audit_pins.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PIN_FILE = re.compile(r"(requirements.*|.*constraints.*|.*installed)\.txt|.*\.lock|pylock.*\.toml|Pipfile")


def test_every_pin_file_is_audited_or_a_listed_record():
    """A lock, requirements, constraints or freeze file is either audited by the lint job, which
    fails on a known vulnerability, or a frozen record that audit_pins.py lists with its reason."""
    audit = _audit_pins()
    found = set()
    for top, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if not (d.startswith(".") or d in ("build", "dist", "__pycache__", "node_modules")
                                           or os.path.exists(os.path.join(top, d, "pyvenv.cfg")))]
        found.update(os.path.relpath(os.path.join(top, f), REPO).replace(os.sep, "/")
                     for f in files if PIN_FILE.fullmatch(f))
    assert found <= set(audit.LIVE) | set(audit.RECORDS), found - set(audit.LIVE) - set(audit.RECORDS)
    assert all(os.path.exists(os.path.join(REPO, r)) for r in audit.RECORDS)


def test_the_audit_reads_every_live_pin():
    pins = _audit_pins().live_pins()
    with open(os.path.join(REPO, "poetry.lock"), "rb") as f:
        lock = tomllib.load(f)["package"]
    assert set(pins["poetry.lock"]) == {f"{p['name']}=={p['version']}" for p in lock}
    for name in _workflow_names():
        code = re.sub(r"^\s*#.*$", "", _workflow(name), flags=re.M)
        installed = set(re.findall(r"[\w.-]+==[\w.]+", " ".join(re.findall(r"pip install ([^\n&;|]*)", code))))
        assert installed == set(pins.get(f".github/workflows/{name}", [])), name
    assert {"pymatching==2.4.0", "numpy==1.23.2", "numba==0.59"} <= set(pins["pyproject.toml"])


def test_an_accepted_advisory_fails_again_with_a_fix_a_new_pin_or_a_past_date():
    audit = _audit_pins()
    pins = {p.replace("==", " ") for ps in audit.live_pins().values() for p in ps}
    for line, (until, reason) in audit.ACCEPTED.items():
        name, version, advisory = line.split(" ")[:3]
        # Nothing is accepted that has a fix or that no live pin has any more.
        assert line == f"{name} {version} {advisory} (fixed in no fix)" and f"{name} {version}" in pins
        assert re.fullmatch(r"\d{4}-\d\d-\d\d", until) and reason
        assert audit.split_accepted([line], until) == ([], [line])
        assert audit.split_accepted([line], "9999-12-31") == ([line], [])
        for other in (line.replace("no fix", "99.0"), line.replace(version, "99.0", 1), line.replace(advisory, "CVE-0")):
            assert audit.split_accepted([other], until) == ([other], [])


def test_lint_job_audits_the_pins():
    lint = _workflow_jobs("tests.yml")["lint"]
    assert "pip-audit==" in lint
    assert re.search(r"^      - run: python \.github/scripts/audit_pins\.py$", lint, re.M)
