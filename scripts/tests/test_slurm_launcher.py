import os
from pathlib import Path
import subprocess
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[1] / "serve-local-agent.sh"


class SlurmLauncherTests(unittest.TestCase):
    def run_launcher(self, started_step=None, step_exit=42, model="muse", options=(),
                     partition="gpu", inventory=None):
        with tempfile.TemporaryDirectory() as directory:
            fixtures = Path(directory)
            commands = {
                "sinfo": 'printf "%s\\n" "$INVENTORY"',
                "salloc": """printf 'salloc %s\n' "${*//$'\n'/ }" >> "$COMMAND_LOG"
case "$*" in
  *"$STARTED_STEP"*) ;;
  *) exit 1 ;;
esac
while [[ $1 != bash ]]; do shift; done
exec "$@"
""",
                "srun": """printf 'srun %s\n' "$*" >> "$COMMAND_LOG"
[[ $* == *--gres=* ]] || exit "$STEP_EXIT"
""",
            }
            for name, body in commands.items():
                script = fixtures / name
                script.write_text("#!/bin/bash\n" + body)
                script.chmod(0o700)
            log = fixtures / "commands"
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith(("SLURM_", "LOCAL_AGENT_"))}
            env.update(PATH=f"{fixtures}:{os.environ['PATH']}", COMMAND_LOG=str(log),
                       STARTED_STEP=started_step or "never-start", STEP_EXIT=str(step_exit),
                       LOCAL_AGENT_GPU_PARTITION=partition,
                       INVENTORY=inventory or "gpu|gpu:a100:2|a100-80gb,gpu\ngpu|gpu:a100:2|a100-40gb,gpu")
            result = subprocess.run(["bash", str(LAUNCHER), *([model] if model else []), *options], env=env,
                                    capture_output=True, text=True, timeout=5)
            return result, log.read_text().splitlines()

    def test_unavailable_large_and_dual_requests_fall_back_to_one(self):
        result, commands = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(commands), 3)
        self.assertIn("--gres=gpu:a100:1 --constraint=a100-80gb", commands[0])
        self.assertIn("--gres=gpu:2", commands[1])
        self.assertTrue(commands[2].startswith("srun "))
        self.assertIn("--gres=gpu:1", commands[2])

    def test_a_started_jobs_error_is_returned_without_allocating_again(self):
        result, commands = self.run_launcher(started_step="--constraint=a100-80gb")
        self.assertEqual(result.returncode, 42, result.stderr)
        self.assertEqual(len(commands), 2)
        self.assertTrue(commands[1].startswith("srun "))

    def test_misclassified_allocation_retries_with_two_then_one_gpu(self):
        result, commands = self.run_launcher(started_step="--constraint=a100-80gb", step_exit=79)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(commands), 4)
        self.assertTrue(commands[1].endswith(" large"))
        self.assertIn("--gres=gpu:2", commands[2])
        self.assertIn("--gres=gpu:1", commands[3])

    def test_inkling_is_default_and_uses_the_adaptive_allocation_order(self):
        result, commands = self.run_launcher(model=None, options=("--account=project",))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(commands), 3)
        self.assertIn("--gres=gpu:a100:1 --constraint=a100-80gb", commands[0])
        self.assertIn("--gres=gpu:2", commands[1])
        self.assertIn("--gres=gpu:1", commands[2])
        for command in commands:
            self.assertIn("--account=project", command)
            self.assertIn("serve-inkling.sh", command)

    def test_discovery_uses_gpu_partitions_and_untyped_requests(self):
        inventory = "compute*|(null)|(null)\naccelerators|gpu:2|(null)\nshared|gpu:l40s:2|(null)"
        result, commands = self.run_launcher(model=None, partition="", inventory=inventory)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--partition=accelerators,shared --gres=gpu:2", commands[0])
        self.assertIn("--partition=accelerators,shared --gres=gpu:1", commands[1])

    def test_large_candidate_uses_its_advertised_partition(self):
        inventory = "compute*|(null)|(null)\nlarge|gpu:a100:2|a100-80gb\nshared|gpu:2|(null)"
        result, commands = self.run_launcher(model=None, partition="", inventory=inventory)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--partition=large --gres=gpu:a100:1 --constraint=a100-80gb", commands[0])
        self.assertIn("--partition=large,shared --gres=gpu:2", commands[1])

    def test_explicit_partition_limits_discovery_and_fallback(self):
        inventory = "large|gpu:a100:2|a100-80gb\nshared|gpu:2|(null)"
        result, commands = self.run_launcher(model=None, partition="", inventory=inventory,
                                             options=("--partition", "shared"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(commands), 2)
        for command in commands:
            self.assertIn("--partition=shared", command)
            self.assertNotIn("--partition=large", command)

    def test_one_shared_partition_can_offer_untyped_gpus(self):
        result, commands = self.run_launcher(model=None, partition="",
                                             inventory="work*|gpu:1|(null)")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--partition=work --gres=gpu:1", commands[-1])
