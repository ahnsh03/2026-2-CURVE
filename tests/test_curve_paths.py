"""Exercise the launchers from unrelated working directories without Docker."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


class CurvePaths(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.temp = Path(tmp.name).resolve()
        self.env = {k: v for k, v in os.environ.items()
                    if not k.startswith(("ML_", "MORAI_", "PERCEPTION_", "ROS_", "GIT_"))}
        self.config = self.temp / "local.env"
        self.log = self.temp / "docker.txt"
        docker = self.temp / "docker"
        docker.write_text("""#!/bin/bash
printf '%s\\n' "$@" >>"$CALLS"
case $1 in
  image) echo test-id ;;
  inspect) exit 1 ;;
esac
""")
        docker.chmod(0o755)
        self.env.update(PATH=str(self.temp) + os.pathsep + os.environ["PATH"], CALLS=str(self.log),
                        ML_GPU_PROFILE="rtx50", ML_LOCAL_ENV=str(self.config), ML_WS=str(self.temp))
        self.link = self.temp / "alternate checkout"
        self.link.symlink_to(ROOT, target_is_directory=True)

    def script(self, name, *args, success=True):
        result = subprocess.run(["bash", self.link / "scripts" / name, *args], env=self.env,
                                cwd=self.temp, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode == 0, success, result.stderr)
        return result

    def test_stale_session_volume_prevents_docker(self):
        missing = self.temp / "absent"
        self.config.write_text(f'ML_SHADOW_ROOT="{missing}"\n')
        self.script("curve_online.sh", "up", success=False)
        self.assertFalse(self.log.exists())
        self.assertFalse(missing.exists())

    def test_capture_uses_physical_paths_and_licensed_sdk_is_read_only(self):
        sdk = self.temp / "external/morai_grpc_proto"
        sdk.mkdir(parents=True)
        (self.temp / "data").mkdir()
        self.config.touch()
        self.script("run_ros.sh", "up")
        calls = self.log.read_text().splitlines()
        self.assertIn(f"type=bind,src={ROOT},dst=/ml", calls)
        self.assertIn(f"type=bind,src={sdk},dst=/opt/morai_grpc_proto,readonly", calls)
        self.assertIn(f"type=bind,src={self.temp}/data,dst=/data", calls)
        self.assertNotIn(str(self.link), self.log.read_text())

    def test_b2_worker_and_build_are_independent_of_cwd(self):
        self.script("experiments/b2_drive/worker.sh", "--example")
        self.script("build_perception_image.sh", "rtx40")
        calls = self.log.read_text().splitlines()
        self.assertIn(f"type=bind,src={ROOT},dst=/repo,readonly", calls)
        self.assertIn(str(ROOT / "docker/perception/Dockerfile.rtx40"), calls)

    def test_monitor_does_not_stop_a_live_session(self):
        self.config.write_text(f'ML_SHADOW_ROOT="{self.temp}"\n')
        (self.temp / "docker").write_text("""#!/bin/bash
echo "$1" >> "$CALLS"
case $1 in
  inspect) echo true ;;
  top) echo "123 /bin/python quality_monitor_node.py" ;;
esac
""")
        result = self.script("curve_online.sh", "stop", success=False)
        self.assertIn("Ctrl+C", result.stderr)
        self.assertNotIn("compose", self.log.read_text())

    def test_package_names_remain_compatible(self):
        for name in ("data_collection", "ml_quality_monitor"):
            meta = ET.parse(ROOT / "ros/src" / name / "package.xml")
            self.assertEqual(meta.findtext("name"), name)
            self.assertEqual(meta.findtext("maintainer"), "CURVE Team")

    @unittest.skipUnless(shutil.which("git"), "Git is only needed on the host")
    def test_linked_worktree_uses_its_code_and_main_workspace(self):
        main = self.temp / "workspace/renamed"
        tree = self.temp / "elsewhere/second checkout"
        main.mkdir(parents=True)
        (main / "scripts").mkdir()
        (main / "src/quality_estimation").mkdir(parents=True)
        (main / "src/quality_estimation/.keep").touch()
        for name in ["curve_paths.sh", "gpu_profiles.sh"]:
            shutil.copy(ROOT / "scripts" / name, main / "scripts")

        def git(*args):
            subprocess.run(["git", "-C", main, *args], env=self.env, check=True, capture_output=True)

        git("init")
        git("add", ".")
        git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-m", "paths")
        git("worktree", "add", "--detach", tree)
        (main / "config").mkdir()
        (main / "config/local.env").write_text("ML_GPU_PROFILE=rtx40\n")
        del self.env["ML_WS"], self.env["ML_LOCAL_ENV"]
        cmd = 'source "$1"; curve_load_env; printf "%s\\n" "$ML_REPO" "$ML_WS" "$CURVE_ENV" "$ML_GPU_PROFILE"'
        actual = subprocess.check_output(["bash", "-euc", cmd, "_", tree / "scripts/curve_paths.sh"],
                                         cwd=self.temp, env=self.env, text=True)
        self.assertEqual(actual.splitlines(), [str(tree), str(main.parent), str(main / "config/local.env"), "rtx50"])
