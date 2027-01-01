"""release.sh against a fake gcloud: production traffic moves only after a passing candidate and a typed confirmation."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1]
COMMIT = "a" * 40
if not (ENGINE / "release.sh").exists() or not shutil.which("jq") or not shutil.which("bash"):
    pytest.skip("release.sh is not part of the image, and it needs bash and jq", allow_module_level=True)

GCLOUD = r'''#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
p = Path(os.environ["FAKE"]) / "cloud.json"; s = json.loads(p.read_text()); a = sys.argv[1:]
s["calls"].append(a)
def opt(n): return a[a.index(n) + 1] if n in a else None
if a[:3] == ["run", "services", "describe"]:
    print(json.dumps({"status": {"url": "https://svc-x.a.run.app", "latestCreatedRevisionName": s["revs"][-1]["name"],
        "traffic": [{"revisionName": r["name"], "tag": "t"} for r in s["revs"][1:]] + [{"revisionName": s["serving"], "percent": 100}]}}))
elif a[:3] == ["artifacts", "docker", "images"]:
    if s["image"]: print("sha256:" + "1" * 64)
    else: p.write_text(json.dumps(s)); sys.exit(1)
elif a[:2] == ["builds", "submit"]:
    if s.get("build_fails"): p.write_text(json.dumps(s)); sys.exit(1)
    s["image"] = True
elif a[:2] == ["run", "deploy"]:
    assert "--no-traffic" in a
    env = dict(s["revs"][-1]["env"])
    if opt("--update-env-vars"): k, v = opt("--update-env-vars").split("=", 1); env[k] = v
    if opt("--remove-env-vars"): env.pop(opt("--remove-env-vars"), None)
    s["revs"].append({"name": f"rev-{len(s['revs']) + 1}", "env": env, "image": opt("--image")})
elif a[:3] == ["run", "revisions", "describe"]:
    r = next(r for r in s["revs"] if r["name"] == a[3])
    print(json.dumps({"spec": {"containers": [{"env": [{"name": k, "value": v} for k, v in r["env"].items()]}]}}))
elif a[:3] == ["run", "services", "update-traffic"]: s["serving"] = opt("--to-revisions").split("=")[0]
elif a[:3] == ["secrets", "versions", "access"]: print("secret-key-value")
else: sys.exit("unexpected: " + " ".join(a))
p.write_text(json.dumps(s))
'''
ACCEPT = '''import json, os, sys, pathlib
a = sys.argv; required = json.loads(pathlib.Path(__file__).with_name("required.json").read_text())
if a[1:] == ["--list"]: print(json.dumps(required)); sys.exit(0)
out = pathlib.Path(a[a.index("--out") + 1]); out.mkdir(parents=True)
assert os.environ["KAIROS_API_KEY"] == "secret-key-value"
ok = os.environ.get("ACCEPT", "1") == "1"
(out / "manifest.json").write_text(json.dumps({"all_passed": ok, "expected_revision": a[a.index("--revision") + 1],
    "expected_commit": a[a.index("--commit") + 1], "runs": [{"id": q, "checks": [{"passed": ok}]} for q in json.loads(os.environ.get("ASKED") or json.dumps(required))], "url": a[1]}))
sys.exit(0 if ok else 1)
'''


@pytest.fixture
def cloud(tmp_path):
    src = tmp_path / "src"
    (src / "engine" / "tests").mkdir(parents=True)
    shutil.copy(ENGINE / "release.sh", src / "engine" / "release.sh")
    (src / "engine" / "cloudbuild.yaml").write_text("")
    (src / "engine" / "tests" / "accept_answers.py").write_text(ACCEPT)
    required = src / "engine" / "tests" / "required.json"
    required.write_text(json.dumps(["q1", "q2", "q3"]))
    (src / "SOURCE_COMMIT").write_text(COMMIT + "\n")
    (tmp_path / "bin").mkdir()
    g = tmp_path / "bin" / "gcloud"
    g.write_text(GCLOUD)
    g.chmod(0o755)
    f = tmp_path / "cloud.json"
    f.write_text(json.dumps({"calls": [], "image": False, "serving": "rev-1", "revs": [{"name": "rev-1", "env": {"KAIROS_SERVICE_URL": "x"}}]}))

    class Cloud:
        out = tmp_path / "release"

        def require(self, *questions):
            required.write_text(json.dumps(questions))

        def evidence(self, edit):
            m = next(self.out.rglob("acceptance-candidate-1/manifest.json"))
            d = json.loads(m.read_text())
            edit(d)
            m.write_text(json.dumps(d))

        def run(self, step, stdin="", **env):
            return subprocess.run(["bash", str(src / "engine" / "release.sh"), step], input=stdin, text=True, capture_output=True, cwd=tmp_path,
                                  env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "FAKE": str(tmp_path),
                                       "KAIROS_RELEASE_DIR": str(self.out), **env})

        def state(self, **change):
            s = json.loads(f.read_text())
            if change:
                f.write_text(json.dumps({**s, **change}))
            return s
    return Cloud()


def test_a_candidate_gets_no_traffic_and_runs_its_own_jobs(cloud):
    r = cloud.run("candidate")
    s = cloud.state()
    assert r.returncode == 0, r.stderr
    assert s["serving"] == "rev-1" and s["revs"][-1]["env"]["KAIROS_ALLOWED_SERVICE_URLS"] == "https://cov-aaaaaaa---svc-x.a.run.app"
    build = next(c for c in s["calls"] if c[:2] == ["builds", "submit"])
    assert f"_TAG=cov-aaaaaaa,_COMMIT={COMMIT}" in build and "@sha256:" in s["revs"][-1]["image"]


def test_promotion_uses_the_same_image_without_the_allowlist_after_a_typed_yes(cloud):
    assert cloud.run("candidate").returncode == 0
    r = cloud.run("promote", stdin="promote\n")
    s = cloud.state()
    assert r.returncode == 0, r.stderr
    assert s["serving"] == "rev-3" and "KAIROS_ALLOWED_SERVICE_URLS" not in s["revs"][2]["env"] and s["revs"][2]["image"] == s["revs"][1]["image"]
    assert s["revs"][2]["env"]["KAIROS_SERVICE_URL"] == "x"
    assert cloud.run("rollback").returncode == 0 and cloud.state()["serving"] == "rev-1"


@pytest.mark.parametrize("answer", ["", "y\n", "yes\n"])
def test_anything_but_the_word_leaves_production_alone(cloud, answer):
    cloud.run("candidate")
    assert cloud.run("promote", stdin=answer).returncode != 0 and cloud.state()["serving"] == "rev-1"


def test_nothing_is_promoted_without_a_passing_candidate(cloud):
    assert cloud.run("promote", stdin="promote\n").returncode != 0
    r = cloud.run("candidate", ACCEPT="0")
    assert r.returncode != 0 and "production is unchanged" in r.stderr
    assert cloud.run("promote", stdin="promote\n").returncode != 0 and cloud.state()["serving"] == "rev-1"


@pytest.mark.parametrize("asked", [["q1", "q2"], ["q1", "q2", "q3", "q9"], ["q1", "q2", "q9"], ["q1", "q2", "q2"], ["q1", "q2", "q3", "q3"], []],
                         ids=("one-missing", "one-unknown", "one-replaced", "one-twice-for-another", "one-twice", "none"))
def test_a_candidate_with_another_set_of_questions_is_not_accepted(cloud, asked):
    """The number of questions is not in release.sh. It was, and the sixth question would have blocked every promotion."""
    r = cloud.run("candidate", ASKED=json.dumps(asked))
    assert r.returncode != 0 and "not complete; production is unchanged" in r.stderr
    assert cloud.run("promote", stdin="promote\n").returncode != 0 and cloud.state()["serving"] == "rev-1"


@pytest.mark.parametrize("required", [["q1", "q2", "q3", "q4"], ["q1", "q2"]], ids=("one-added", "one-removed"))
def test_a_required_question_added_or_removed_after_the_candidate_stops_the_promotion(cloud, required):
    assert cloud.run("candidate").returncode == 0
    cloud.require(*required)
    r = cloud.run("promote", stdin="promote\n")
    assert r.returncode != 0 and "did not pass" in r.stderr and cloud.state()["serving"] == "rev-1"


@pytest.mark.parametrize("edit", [lambda d: d["runs"].pop(), lambda d: d["runs"].append({"id": "q9", "checks": [{"passed": True}]}), lambda d: d["runs"][0].update(checks=[]),
                                  lambda d: d["runs"][0]["checks"][0].update(passed=False), lambda d: d.update(all_passed=False)], ids=("missing", "unknown", "unchecked", "failed-check", "failed"))
def test_evidence_that_is_not_complete_promotes_nothing(cloud, edit):
    assert cloud.run("candidate").returncode == 0
    cloud.evidence(edit)
    r = cloud.run("promote", stdin="promote\n")
    assert r.returncode != 0 and "did not pass" in r.stderr and cloud.state()["serving"] == "rev-1"


def test_any_number_of_questions_can_be_promoted(cloud):
    cloud.require(*(f"q{i}" for i in range(12)))
    assert cloud.run("candidate").returncode == 0 and cloud.run("promote", stdin="promote\n").returncode == 0 and cloud.state()["serving"] == "rev-3"


def test_release_reads_the_list_of_the_real_acceptance_run():
    import sys
    script = ENGINE / "tests" / "accept_answers.py"
    listed = json.loads(subprocess.run([sys.executable, str(script), "--list"], capture_output=True, text=True, check=True, env={"PATH": os.environ["PATH"]}).stdout)
    sys.path.insert(0, str(script.parent))
    from accept_answers import CHECKS, QUESTIONS
    text = (ENGINE / "release.sh").read_text()
    assert listed == list(QUESTIONS) == list(CHECKS) and 'accept_answers.py" --list' in text and "length)==" not in text


def test_a_failed_build_deploys_nothing(cloud):
    cloud.state(build_fails=True)
    assert cloud.run("candidate").returncode != 0 and len(cloud.state()["revs"]) == 1


def test_traffic_moved_by_someone_else_stops_the_promotion(cloud):
    cloud.run("candidate")
    cloud.state(serving="rev-9")
    r = cloud.run("promote", stdin="promote\n")
    assert r.returncode != 0 and "traffic moved" in r.stderr and cloud.state()["serving"] == "rev-9"


def test_the_key_is_never_printed_or_stored(cloud):
    a = cloud.run("candidate")
    b = cloud.run("promote", stdin="promote\n")
    files = "".join(p.read_text() for p in cloud.out.rglob("*") if p.is_file())
    assert "secret-key-value" not in a.stdout + a.stderr + b.stdout + b.stderr + files
