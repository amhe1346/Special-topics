"""Exercise batch orchestration with a fake Apptainer, without GPUs or Slurm."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


PROJECT = Path(__file__).resolve().parents[1]

FAKE_APPTAINER = r'''#!/usr/bin/env python3
import json
import os
from pathlib import Path
import socket
import sys
import time
import types

args = sys.argv[1:]
assert args[:4] == ["exec", "--cleanenv", "--nv", "--bind"]
args = args[6:]
python, *args = args
assert python.endswith("/bin/python")
events = Path(os.environ["FAKE_EVENTS"])
def event(value):
    with events.open("a") as f:
        f.write(json.dumps(value) + "\n")
if args[0] == "-u":
    port = int(args[args.index("--port") + 1])
    name = "fine-tuned" if "--checkpoint" in args else "original"
    checkpoint = args[args.index("--checkpoint") + 1] if name == "fine-tuned" else "gs://openpi-assets/checkpoints/pi05_droid"
    metadata = {"evaluation_server": "stage-c-policy-server-v1", "config": "pi05_droid_finetune" if name == "fine-tuned" else "pi05_droid", "checkpoint": checkpoint, "openpi_revision": "test"}
    if os.environ.get("FAKE_BAD_METADATA") == name:
        metadata["checkpoint"] = "unexpected"
    Path(os.environ["FAKE_METADATA"]).write_text(json.dumps(metadata))
    event(["server", name, os.getpid()])
    if os.environ.get("FAKE_SERVER_FAIL") == name:
        sys.exit(7)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
        sock.listen()
        while True:
            conn, _ = sock.accept()
            conn.close()
elif args[0] == "-c":
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        print(sock.getsockname()[1])
elif args[0] == "-":
    code = sys.stdin.read()
    sys.argv = args
    provenance = types.ModuleType("integrations.replay_provenance")
    provenance.replay_provenance = lambda: json.loads(Path("results/stage_c_oracle_v2/manifest.json").read_text())["replay_provenance"]
    sys.modules["integrations.replay_provenance"] = provenance
    preview = types.ModuleType("run_pi05_preview")
    class Client:
        def __init__(self, port):
            self.metadata = json.loads(Path(os.environ["FAKE_METADATA"]).read_text())
        def close(self):
            pass
    preview.LocalOpenPiPolicy = Client
    sys.modules["run_pi05_preview"] = preview
    exec(code, {"__name__": "__main__"})
elif args[0] == "evaluate_pi05.workspace-20261124.py":
    name = Path(args[args.index("--output") + 1]).name
    event(["evaluate", name, args])
    if os.environ.get("FAKE_EVAL_FAIL") == name:
        sys.exit(8)
    directory = Path(args[args.index("--output") + 1])
    directory.mkdir()
    metadata = json.loads(Path(os.environ["FAKE_METADATA"]).read_text())
    report = {"schema": "stage-c-policy-evaluation-v1", "status": "complete",
              "source_manifest_sha256": "abc", "split": "validation", "seeds": [100],
              "repeats": 3, "randomization": {}, "rollout_config": {"open_loop_horizon": 8},
              "prompt": "test", "replay_provenance": {"version": "test"},
              "record_trajectories": True, "trajectory_state_spec": "mjSTATE_INTEGRATION", "policy_metadata": metadata,
              "trials": [{"seed": 100, "repeat": r, "fixture_position": [1], "fixture_quaternion": [1],
                          "trajectory_file": f"trace-{r}.npz"} for r in range(3)],
              "summary": {"successes": 0, "trials": 3, "outcomes": {"timeout": 3}}}
    for trial in report["trials"]:
        (directory / trial["trajectory_file"]).touch()
    if os.environ.get("FAKE_MISMATCH") == name:
        report["trials"][0]["fixture_position"] = [2]
    (directory / "report.json").write_text(json.dumps(report))
else:
    raise SystemExit(f"unexpected fake apptainer args: {args}")
'''


class MatchedValidationJobTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.work = root / "private"
        self.work.mkdir(mode=0o700)
        self.project = self.work / "project"
        self.project.mkdir()
        for path in (
            "project/.openpi/.venv/pyvenv.cfg", "evaluation-venv/pyvenv.cfg",
            "checkpoints/peg_oracle_pi05_droid/oracle-smoke-2gpu-20261119-135446/99/params/_METADATA",
            "checkpoints/peg_oracle_pi05_droid/oracle-smoke-2gpu-20261119-135446/99/params/manifest.ocdbt",
            "checkpoints/peg_oracle_pi05_droid/oracle-smoke-2gpu-20261119-135446/99/assets/droid/norm_stats.json",
            "model-cache/openpi-assets/checkpoints/pi05_droid/params/_METADATA",
            "model-cache/openpi-assets/checkpoints/pi05_droid/params/manifest.ocdbt",
            "container.sif",
        ):
            target = self.work / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
        (self.project / "results/stage_c_oracle_v2").mkdir(parents=True)
        for source, target in (
            ("evaluate_pi05.py", "evaluate_pi05.workspace-20261124.py"),
            ("run_openpi_local_server.py", "run_openpi_local_server.matched.py"),
            ("results/stage_c_oracle_v2/manifest.json", "results/stage_c_oracle_v2/manifest.json"),
        ):
            shutil.copyfile(PROJECT / source, self.project / target)
        subprocess.run(["git", "init", "-q", str(self.project / ".openpi")], check=True)
        subprocess.run(["git", "-C", str(self.project / ".openpi"), "-c", "user.name=Test",
                        "-c", "user.email=test@example.invalid", "commit", "-q", "--allow-empty",
                        "-m", "test"], check=True)
        self.bin = root / "bin"
        self.bin.mkdir()
        fake = self.bin / "apptainer"
        fake.write_text(FAKE_APPTAINER)
        fake.chmod(0o755)
        self.events = root / "events"
        self.env = {
            **os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}",
            "PRIVATE_WORK_DIR": str(self.work), "CONTAINER_IMAGE": str(self.work / "container.sif"),
            "CHECKPOINT_SMOKE_PASSED": "yes", "CUDA_VISIBLE_DEVICES": "0,1", "SLURM_JOB_ID": "123",
            "FAKE_EVENTS": str(self.events), "FAKE_METADATA": str(root / "metadata.json"),
        }

    def tearDown(self):
        self.temp.cleanup()

    def run_job(self):
        # The job pins one Alpine evaluator snapshot; pin the staged test copy instead.
        script = (PROJECT / "alpine_matched_validation.slurm").read_text()
        staged = hashlib.sha256((self.project / "evaluate_pi05.workspace-20261124.py").read_bytes()).hexdigest()
        script = re.sub(r"[0-9a-f]{64}(  evaluate_pi05\.workspace-20261124\.py)", staged + r"\1", script)
        job = Path(self.temp.name) / "alpine_matched_validation.slurm"
        job.write_text(script)
        return subprocess.run(
            ["bash", str(job)], env=self.env,
            capture_output=True, text=True, timeout=30,
        )

    def test_runs_both_models_with_matched_settings_and_does_not_overwrite(self):
        result = self.run_job()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        events = [json.loads(line) for line in self.events.read_text().splitlines()]
        self.assertEqual([(e[0], e[1]) for e in events], [
            ("server", "original"), ("evaluate", "original"),
            ("server", "fine-tuned"), ("evaluate", "fine-tuned"),
        ])
        for _, _, args in (e for e in events if e[0] == "evaluate"):
            self.assertIn("--record-trajectories", args)
            self.assertEqual(args[args.index("--repeats") + 1], "3")
            self.assertEqual(args[args.index("--open-loop-horizon") + 1], "8")
        for event in (e for e in events if e[0] == "server"):
            with self.assertRaises(ProcessLookupError):
                os.kill(event[2], 0)
        rerun = self.run_job()
        self.assertNotEqual(rerun.returncode, 0)

    def test_failed_original_evaluation_stops_before_fine_tuned(self):
        self.env["FAKE_EVAL_FAIL"] = "original"
        result = self.run_job()
        self.assertNotEqual(result.returncode, 0)
        events = [json.loads(line) for line in self.events.read_text().splitlines()]
        self.assertEqual([(e[0], e[1]) for e in events], [
            ("server", "original"), ("evaluate", "original"),
        ])
        with self.assertRaises(ProcessLookupError):
            os.kill(events[0][2], 0)

    def test_requires_smoke_confirmation_and_matching_staged_files(self):
        self.env["CHECKPOINT_SMOKE_PASSED"] = "no"
        self.assertNotEqual(self.run_job().returncode, 0)
        self.env["CHECKPOINT_SMOKE_PASSED"] = "yes"
        (self.project / "run_openpi_local_server.matched.py").write_text("wrong")
        self.assertNotEqual(self.run_job().returncode, 0)
        self.assertFalse(self.events.exists())

    def test_server_metadata_mismatch_stops_before_evaluation(self):
        self.env["FAKE_BAD_METADATA"] = "original"
        result = self.run_job()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unexpected policy server metadata", result.stderr)
        events = [json.loads(line) for line in self.events.read_text().splitlines()]
        self.assertEqual([(e[0], e[1]) for e in events], [("server", "original")])
        with self.assertRaises(ProcessLookupError):
            os.kill(events[0][2], 0)

    def test_mismatched_fixtures_fail_comparison(self):
        self.env["FAKE_MISMATCH"] = "fine-tuned"
        result = self.run_job()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("mismatched fixture conditions", result.stderr)

    def test_checkpoint_directory_can_be_overridden_inside_private_directory(self):
        other = self.work / "checkpoints/peg_oracle_pi05_droid/new-run/2999"
        for path in ("params/_METADATA", "params/manifest.ocdbt", "assets/droid/norm_stats.json"):
            (other / path).parent.mkdir(parents=True, exist_ok=True)
            (other / path).touch()
        self.env["CHECKPOINT_DIR"] = str(other)
        result = self.run_job()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(f"Fine-tuned checkpoint: {other}", result.stdout)

    def test_checkpoint_directory_outside_private_directory_is_rejected(self):
        for value in ("/tmp/elsewhere", f"{self.work}/../elsewhere"):
            self.env["CHECKPOINT_DIR"] = value
            result = self.run_job()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("CHECKPOINT_DIR must be a path inside PRIVATE_WORK_DIR", result.stderr)
        self.assertFalse(self.events.exists())


if __name__ == "__main__":
    unittest.main()
