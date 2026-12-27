"""Tests for DERISKED=0|1 model selection across config, launcher, download, and Docker scripts."""

from __future__ import annotations

import os
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STOCK_REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
DERISKED_REPO = "Blackfrost-Research/NemoChonk-Nano-95B-A7B-Preview-Derisked"


def _find_bash() -> str | None:
    if os.name == "nt":
        for candidate in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ):
            if os.path.isfile(candidate):
                return candidate
    return shutil.which("bash")


BASH = _find_bash()


@unittest.skipUnless(BASH, "bash not available")
class DeriskedConfigTest(unittest.TestCase):
    def _run_bash(self, script: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "NC_NO_LOCAL": "1",
        }
        if os.name == "nt":
            for k in ("SYSTEMROOT", "TEMP", "TMP"):
                if k in os.environ:
                    env[k] = os.environ[k]
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [BASH, "-c", script],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def _source_and_print(self, extra_env: dict[str, str] | None = None, pre_script: str = "") -> tuple[int, dict[str, str], str]:
        script = f"""
set -euo pipefail
HOME="$(mktemp -d)"
trap 'rm -rf "$HOME"' EXIT
export HOME
{pre_script}
source scripts/config.sh
resolve_model_dir
printf 'HOME=%s\\n' "$HOME"
printf 'DERISKED=%s\\n' "$DERISKED"
printf 'HF_REPO_ID=%s\\n' "$HF_REPO_ID"
printf 'DEFAULT_MODEL_DIR=%s\\n' "$DEFAULT_MODEL_DIR"
printf 'MODEL_DIR=%s\\n' "$MODEL_DIR"
printf 'MODEL_DIR_SOURCE=%s\\n' "$MODEL_DIR_SOURCE"
printf 'MODEL_NAME=%s\\n' "$MODEL_NAME"
printf 'PCA_SIDECAR=%s\\n' "$PCA_SIDECAR"
printf 'EXPORTED_HF_REPO_ID=%s\\n' "$(printenv HF_REPO_ID || true)"
printf 'EXPORTED_DERISKED=%s\\n' "$(printenv DERISKED || true)"
"""
        res = self._run_bash(script, extra_env=extra_env)
        vals: dict[str, str] = {}
        for line in res.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                vals[k] = v
        return res.returncode, vals, res.stderr

    def test_default_stock_model(self):
        rc, vals, err = self._source_and_print()
        self.assertEqual(rc, 0, err)
        home = vals["HOME"]
        self.assertEqual(vals["DERISKED"], "0")
        self.assertEqual(vals["HF_REPO_ID"], STOCK_REPO)
        self.assertEqual(vals["DEFAULT_MODEL_DIR"], f"{home}/models/hf/NemoChonk-Nano-95B-A7B-Preview")
        self.assertEqual(vals["MODEL_DIR"], f"{home}/models/hf/NemoChonk-Nano-95B-A7B-Preview")
        self.assertEqual(vals["MODEL_NAME"], "NemoChonk-Nano")
        self.assertEqual(vals["EXPORTED_HF_REPO_ID"], STOCK_REPO)
        self.assertEqual(vals["EXPORTED_DERISKED"], "0")

    def test_derisked_enabled(self):
        rc, vals, err = self._source_and_print({"DERISKED": "1"})
        self.assertEqual(rc, 0, err)
        home = vals["HOME"]
        expected_dir = f"{home}/models/hf/NemoChonk-Nano-95B-A7B-Preview-Derisked"
        self.assertEqual(vals["DERISKED"], "1")
        self.assertEqual(vals["HF_REPO_ID"], DERISKED_REPO)
        self.assertEqual(vals["DEFAULT_MODEL_DIR"], expected_dir)
        self.assertEqual(vals["MODEL_DIR"], expected_dir)
        self.assertEqual(vals["MODEL_NAME"], "NemoChonk-Nano-Derisked")
        self.assertEqual(vals["PCA_SIDECAR"], f"{expected_dir}/nc_pca256.bin")
        self.assertEqual(vals["EXPORTED_HF_REPO_ID"], DERISKED_REPO)
        self.assertEqual(vals["EXPORTED_DERISKED"], "1")

    def test_derisked_explicit_overrides_win(self):
        rc, vals, err = self._source_and_print(
            {
                "DERISKED": "1",
                "MODEL_NAME": "my-custom-derisked",
                "HF_REPO_ID": "custom-org/custom-repo",
                "MODEL_DIR": "/tmp/custom-derisked-dir",
            }
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(vals["MODEL_NAME"], "my-custom-derisked")
        self.assertEqual(vals["HF_REPO_ID"], "custom-org/custom-repo")
        self.assertEqual(vals["MODEL_DIR"], "/tmp/custom-derisked-dir")
        self.assertEqual(vals["MODEL_DIR_SOURCE"], "env")

    def test_derisked_invalid_value_rejected(self):
        rc, _, err = self._source_and_print({"DERISKED": "2"})
        self.assertNotEqual(rc, 0)
        self.assertIn("DERISKED must be 0 or 1", err)

    def test_derisked_blocks_reusing_stock_model_dir(self):
        rc, _, err = self._source_and_print(
            {"DERISKED": "1"},
            pre_script='export MODEL_DIR="$HOME/models/hf/NemoChonk-Nano-95B-A7B-Preview"',
        )
        self.assertNotEqual(rc, 0)
        self.assertIn("cannot reuse the stock MODEL_DIR", err)

    def test_derisked_resolves_hf_cache_snapshot(self):
        pre = """
snap="$HOME/.cache/huggingface/hub/models--Blackfrost-Research--NemoChonk-Nano-95B-A7B-Preview-Derisked/snapshots/rev123"
mkdir -p "$snap" "$HOME/.cache/huggingface/hub/models--Blackfrost-Research--NemoChonk-Nano-95B-A7B-Preview-Derisked/refs"
printf 'rev123\\n' > "$HOME/.cache/huggingface/hub/models--Blackfrost-Research--NemoChonk-Nano-95B-A7B-Preview-Derisked/refs/main"
for f in params.json tekken.json \
  consolidated-00001-of-00004.safetensors \
  consolidated-00002-of-00004.safetensors \
  consolidated-00003-of-00004.safetensors \
  consolidated-00004-of-00004.safetensors; do
  : > "$snap/$f"
done
"""
        rc, vals, err = self._source_and_print({"DERISKED": "1"}, pre_script=pre)
        self.assertEqual(rc, 0, err)
        self.assertEqual(vals["MODEL_DIR_SOURCE"], "hf-cache")
        self.assertTrue(vals["MODEL_DIR"].endswith("/snapshots/rev123"), vals["MODEL_DIR"])

    def test_dry_run_start_sh_derisked(self):
        script = """
set -euo pipefail
HOME="$(mktemp -d)"
trap 'rm -rf "$HOME"' EXIT
export HOME
DRY_RUN=1 NO_ANIM=1 NO_COLOR=1 DERISKED=1 ./start.sh
"""
        res = self._run_bash(script)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(f"DERISKED        = 1 ({DERISKED_REPO}, model_name=NemoChonk-Nano-Derisked)", res.stdout)
        self.assertIn("NemoChonk-Nano-95B-A7B-Preview-Derisked", res.stdout)
        self.assertIn("--model-name NemoChonk-Nano-Derisked", res.stdout)

    def test_download_model_sh_rejects_invalid_derisked(self):
        res = self._run_bash("DERISKED=invalid bash scripts/download_model.sh")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("DERISKED must be 0 or 1", res.stderr)

    def test_docker_entrypoint_switches_baked_default_dir_for_derisked(self):
        script = """
set -euo pipefail
HOME="$(mktemp -d)"
trap 'rm -rf "$HOME"' EXIT
export HOME
export DERISKED=1
export DEFAULT_MODEL_DIR=/models/NemoChonk-Nano-95B-A7B-Preview
if [[ "${DERISKED:-0}" == "1" && "${DEFAULT_MODEL_DIR:-}" == "/models/NemoChonk-Nano-95B-A7B-Preview" ]]; then
  DEFAULT_MODEL_DIR="/models/NemoChonk-Nano-95B-A7B-Preview-Derisked"
fi
source scripts/config.sh
resolve_model_dir
printf '%s|%s|%s\\n' "$HF_REPO_ID" "$MODEL_DIR" "$MODEL_NAME"
"""
        res = self._run_bash(script)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(
            res.stdout.strip(),
            f"{DERISKED_REPO}|/models/NemoChonk-Nano-95B-A7B-Preview-Derisked|NemoChonk-Nano-Derisked",
        )

    def test_shell_scripts_syntax_and_forwarding(self):
        for rel in (
            "start.sh",
            "scripts/config.sh",
            "scripts/start.sh",
            "scripts/download_model.sh",
            "docker/start.sh",
            "docker/entrypoint.sh",
        ):
            res = self._run_bash(f"bash -n {rel}")
            self.assertEqual(res.returncode, 0, f"syntax error in {rel}: {res.stderr}")
        bat = (ROOT / "start.bat").read_text(encoding="utf-8")
        self.assertIn(":DERISKED:", bat)
        self.assertIn(":MODEL_NAME:", bat)
        docker_start = (ROOT / "docker" / "start.sh").read_text(encoding="utf-8")
        self.assertIn("DERISKED", docker_start)


if __name__ == "__main__":
    unittest.main()
