# Real-model arm (Google Colab)

`real_model_faults.ipynb` runs qchecks against real quantized weights and real llama.cpp
misconfigurations on a free Colab T4 GPU. It needs no tokens or keys and takes about 60–90
minutes. This is amendment 5 in [../HYPOTHESES.md](../HYPOTHESES.md).

1. Open the notebook in Colab (File → Upload notebook, or open it from GitHub).
2. Runtime → Change runtime type → **T4 GPU**.
3. If the repository is not at `https://github.com/i-shantt/qchecks`, edit `REPO_URL` in the first
   code cell, or set `QCHECKS_SOURCE = "upload"` and upload a wheel (`pip wheel . -w dist`) or a
   zip of the repository when asked.
4. Runtime → Run all. At the end the browser downloads `qchecks_colab_results.json`,
   `qchecks_colab_results.md` and a zip with the server logs.

What it serves: Qwen3-4B-Instruct-2507 GGUF files from `unsloth/Qwen3-4B-Instruct-2507-GGUF`
(pinned revision and SHA-256), with llama.cpp release b12930 (prebuilt CUDA build, verified by
SHA-256; if it cannot see the GPU, the notebook builds `llama-server` for the T4 from the pinned
commit, which adds 10–20 minutes). The listing declares Q8_0; F16 is the reference endpoint.

| Config | What changes | Predicted check |
|---|---|---|
| clean-q8_0 | nothing | none |
| q2_k, q3_k_s | weights served under the Q8_0 declaration | Q7 (strength unknown) |
| no-jinja | legacy template path: no tool-call template or parser | Q1, Q2 |
| wrong-template | a Llama-2 `[INST]` template instead of the model's | Q1, Q2, Q8 |
| ctx-half | server context half the declared 16,384 | Q5 |
| q4_k_m | Q4_K_M under the Q8_0 declaration (reported, not scored) | none |

`DRY_RUN = True` exercises the whole notebook against a mock server without a GPU; the test
suite does this in CI (`tests/test_notebook.py`).
