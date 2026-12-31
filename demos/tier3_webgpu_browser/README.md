# Tier 3 Stretch Demo: 100% Client-Side Browser App (WebGPU + sql.js WASM)

**Unlock Gate:** Build and publish this static zero-backend demo once `VeriSQL-3B` beats vanilla `Llama-3.1-8B-Instruct` / `Qwen2.5-7B-Instruct` on held-out **Spider-Dev** or **BIRD Mini-Dev** Execution Accuracy (`EX@1`).

## Target Architecture
1. **In-Browser LLM Runtime:** Convert merged `VeriSQL-3B` to `MLC-LLM` (`q4f16_1`) or `ONNX/Transformers.js` (`q4`) hosted on Hugging Face Hub and loaded via WebGPU (`@mlc-ai/web-llm`).
2. **In-Browser Live SQLite Engine:** Bundle `sql.js` (SQLite compiled to WebAssembly) with 3 compact showcase `.sqlite` DBs (`company_ops`, a Spider multi-join DB, and a BIRD analytical DB).
3. **Zero Hosting Cost:** Deploy static HTML/JS bundle directly to GitHub Pages or a Hugging Face Static Space—visitors run both the 3B reasoning specialist and live SQLite execution entirely on their own laptop GPU.
