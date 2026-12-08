import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1]


class InklingServerTests(unittest.TestCase):
    def test_gpu_layout_sets_matching_context_parallelism_and_client_profile(self):
        cases = [
            ("GPU-small 1 32768", "32768", "1", "opencode-inkling.json"),
            ("GPU-large 1 81920", "262144", "1", "opencode-inkling-262k.json"),
            ("GPU-one,GPU-two 2 40536", "262144", "2", "opencode-inkling-262k.json"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tools = root / "envs/inkling-vllm/bin"
            tools.mkdir(parents=True)
            for command, body in {
                "python": "exit 0",
                "python3": 'printf "%s\\n" "$GPU_SELECTION"',
                "vllm": 'printf "%s " "$@"',
            }.items():
                executable = tools / command
                executable.write_text("#!/bin/bash\n" + body + "\n")
                executable.chmod(0o700)
            revision = next(
                line.split("=", 1)[1] for line in (SCRIPTS.parent / "env/inkling-pins.sh").read_text().splitlines()
                if line.startswith("INKLING_REVISION=")
            )
            model = root / "models" / f"Inkling-2-Mini-{revision}"
            model.mkdir(parents=True)
            (model / ".local-agent-revision").write_text(revision + "\n")
            env = {key: value for key, value in os.environ.items() if not key.startswith("INKLING_")}
            env.update(LOCAL_AGENT_ROOT=str(root), LOCAL_AGENT_SCRATCH=str(root / "cache"),
                       PATH=f"{tools}:{os.environ['PATH']}", SLURM_JOB_ID="42", CUDA_VISIBLE_DEVICES="0")
            for selection, context, count, profile in cases:
                with self.subTest(selection=selection):
                    result = subprocess.run(["bash", str(SCRIPTS / "serve-inkling.sh")],
                                            env=dict(env, GPU_SELECTION=selection),
                                            capture_output=True, text=True, timeout=5, check=True)
                    self.assertIn(f"--tensor-parallel-size {count} --max-model-len {context}", result.stdout)
                    self.assertIn(profile, result.stdout)
