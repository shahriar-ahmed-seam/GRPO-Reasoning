# Tier 3 Zero-Backend Browser Demo (SQLite WASM + WebGPU / Local Ollama)

[`index.html`](./index.html) is a standalone, zero-backend web application running **SQLite compiled to WebAssembly (`sql.js`)** directly inside the browser tab.

## Features
1. **Live Verified Benchmark Showdown (Instant on any browser):** Executes verbatim SQL queries from our held-out Spider-Dev and zero-shot BIRD Mini-Dev evaluations (`Run4-DrGRPO-Shaped-3B` vs `Run1-SFT-3B` vs `Vanilla Llama-3.1-8B`) live in SQLite WASM so visitors see the real result tables and failure modes immediately.
2. **Interactive SQLite Sandbox + WebGPU / Ollama:** Edit and run SQL live against `company_ops.sqlite` in WASM, generate SQL on your local browser GPU via `@mlc-ai/web-llm`, or connect directly to your local quantized **`verisql-3b`** Ollama GGUF (`OLLAMA_ORIGINS="*" ollama serve`).
3. **Full 8-Model Leaderboard:** Responsive, accessible tables comparing all 5 post-training ablations against `Base-3B`, `Vanilla-Qwen2.5-7B`, and `Vanilla-Llama-3.1-8B`.

## Run Locally or Publish to GitHub Pages
```bash
python3 -m http.server 8080 --directory demos/tier3_webgpu_browser
# Open http://localhost:8080
```
To host permanently for free: in GitHub repo **Settings → Pages**, deploy `demos/tier3_webgpu_browser/` or serve via GitHub Pages.
