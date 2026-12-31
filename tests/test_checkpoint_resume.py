"""Tests for 2-hour HF Hub checkpoint sync and auto-resume across 12-hour Kaggle cutoffs."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from verisql.training.callbacks import HFCheckpointSyncManager, find_latest_local_checkpoint


class FakeHfApi:
    """In-memory directory-backed mock of huggingface_hub.HfApi."""

    def __init__(self, remote_store: Path) -> None:
        self.store = remote_store
        self.store.mkdir(parents=True, exist_ok=True)
        self.repos_created: list[str] = []

    def create_repo(self, repo_id: str, **kwargs: Any) -> None:
        del kwargs
        self.repos_created.append(repo_id)

    def upload_folder(self, folder_path: str, path_in_repo: str, **kwargs: Any) -> None:
        del kwargs
        dst = self.store / path_in_repo
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(folder_path, dst)

    def upload_file(self, path_or_fileobj: str, path_in_repo: str, **kwargs: Any) -> None:
        del kwargs
        dst = self.store / path_in_repo
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path_or_fileobj, dst)

    def hf_hub_download(self, filename: str, **kwargs: Any) -> str:
        del kwargs
        src = self.store / filename
        if not src.exists():
            raise FileNotFoundError(filename)
        return str(src)

    def snapshot_download(self, allow_patterns: list[str], local_dir: str, **kwargs: Any) -> str:
        del kwargs
        prefix = allow_patterns[0].removesuffix("/**")
        src = self.store / prefix
        dst = Path(local_dir) / prefix
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        return local_dir


def test_push_and_auto_resume_on_fresh_vm(tmp_path: Path) -> None:
    remote_store = tmp_path / "fake_hf_hub"
    api = FakeHfApi(remote_store)

    # VM 1 trains to step 200 and pushes checkpoint-200
    vm1_out = tmp_path / "vm1_outputs" / "run_4_drgrpo_shaped"
    ckpt_200 = vm1_out / "checkpoint-200"
    ckpt_200.mkdir(parents=True)
    (ckpt_200 / "adapter_model.safetensors").write_text("fake_weights_200", encoding="utf-8")
    (ckpt_200 / "trainer_state.json").write_text('{"global_step": 200}', encoding="utf-8")

    mgr_vm1 = HFCheckpointSyncManager(
        repo_id="user/verisql-checkpoints", run_id="run_4_drgrpo_shaped", token="hf_test", api=api
    )
    assert mgr_vm1.push_checkpoint(ckpt_200, step=200, reason="2h_timer")

    # VM 2 boots clean after 12h cutoff -> auto-resumes from remote checkpoint-200
    vm2_out = tmp_path / "vm2_outputs" / "run_4_drgrpo_shaped"
    mgr_vm2 = HFCheckpointSyncManager(
        repo_id="user/verisql-checkpoints", run_id="run_4_drgrpo_shaped", token="hf_test", api=api
    )
    resumed = mgr_vm2.resolve_resume_checkpoint(vm2_out)
    assert resumed is not None
    resumed_path = Path(resumed)
    assert resumed_path.name == "checkpoint-200"
    assert (resumed_path / "adapter_model.safetensors").read_text(encoding="utf-8") == "fake_weights_200"

    # If VM 2 has a newer local checkpoint-350, local takes priority over older remote step 200
    ckpt_350 = vm2_out / "checkpoint-350"
    ckpt_350.mkdir(parents=True)
    (ckpt_350 / "trainer_state.json").write_text('{"global_step": 350}', encoding="utf-8")
    latest_local, step = find_latest_local_checkpoint(vm2_out)
    assert latest_local == ckpt_350 and step == 350

    resumed_again = mgr_vm2.resolve_resume_checkpoint(vm2_out)
    assert resumed_again == str(ckpt_350)
