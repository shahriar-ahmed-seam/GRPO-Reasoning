"""Export winning VeriSQL-3B LoRA checkpoint to quantized GGUF + Ollama Modelfile + HF Hub."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from rich.console import Console

from verisql.prompts import SYSTEM_PROMPT

console = Console()


def write_ollama_modelfile(gguf_filename: str, output_dir: Path) -> Path:
    """Create a drop-in Ollama Modelfile wired with the VeriSQL system prompt and ChatML template."""
    modelfile_content = f'''FROM ./{gguf_filename}

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"

TEMPLATE """{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{- end }}}}
{{{{- range .Messages }}}}
<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{- end }}}}
<|im_start|>assistant
"""

SYSTEM """{SYSTEM_PROMPT}"""
'''
    path = output_dir / "Modelfile"
    path.write_text(modelfile_content, encoding="utf-8")
    return path


def export_adapter_to_gguf(
    adapter_dir: str | Path,
    output_dir: str | Path,
    quantizations: Iterable[str] = ("q4_k_m", "q8_0"),
    max_seq_length: int = 2048,
    push_repo_id: str | None = None,
) -> Path:
    """Merge Unsloth LoRA adapter and quantize to GGUF files + Modelfile."""
    from unsloth import FastLanguageModel

    adapter_path = Path(adapter_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    quants = list(quantizations)

    console.print(f"[cyan]Loading adapter from {adapter_path} for GGUF export ({quants})...[/cyan]")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_path),
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )

    for q in quants:
        console.print(f"[cyan]Exporting {q.upper()} GGUF -> {out_path}[/cyan]")
        model.save_pretrained_gguf(str(out_path), tokenizer, quantization_method=q)

    # Remove giant intermediate fp16 safetensors shards so only crisp GGUF + Modelfile remain
    for shard in out_path.glob("model*.safetensors"):
        shard.unlink(missing_ok=True)
    for idx_file in out_path.glob("*.safetensors.index.json"):
        idx_file.unlink(missing_ok=True)

    # Locate primary Q4_K_M GGUF for Modelfile
    gguf_files = sorted(out_path.glob("*.gguf"))
    preferred = next((f.name for f in gguf_files if "q4_k_m" in f.name.lower()), None)
    if preferred is None and gguf_files:
        preferred = gguf_files[0].name
    if preferred:
        mf = write_ollama_modelfile(preferred, out_path)
        console.print(f"[green]Generated Ollama Modelfile at {mf}[/green]")

    if push_repo_id:
        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN")
        api = HfApi(token=token)
        api.create_repo(repo_id=push_repo_id, repo_type="model", exist_ok=True)
        console.print(f"[green]Uploading GGUF artifacts to hf://{push_repo_id}...[/green]")
        api.upload_folder(
            folder_path=str(out_path),
            repo_id=push_repo_id,
            repo_type="model",
            allow_patterns=["*.gguf", "Modelfile", "README.md"],
            commit_message="Upload VeriSQL-3B quantized GGUF weights and Ollama Modelfile",
        )

    return out_path
