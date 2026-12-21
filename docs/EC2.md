# LeafLens on EC2 with Docker

Build from the project folder on your Docker host. The image runs Streamlit, MobileNet, DINOv2 and the optional Qwen3-VL agents in one Linux container. No laptop, GPU, Ollama, AWS credentials or model API key is required at runtime. The build needs internet access for Python packages, model weights and the inference engine. The repository includes both languages of the static voice guidance.

Use a current Docker release with BuildKit. If a model download is interrupted, rerun the same build on the same host to reuse the download cache. Every model is verified against a pinned checksum.

## Choose the build

Check the instance with `free -h`, `uname -m` and `df -h`. If your existing container has a separate memory limit, check that too.

| Build | Command |
| --- | --- |
| Full agent review | `docker build -t leaflens:agents .` |
| Smaller scanner with both classifiers and crop identification | `docker build --build-arg AI_AGENTS=0 -t leaflens:scanner .` |

The full build adds roughly 1.6 GB of model downloads. Allow space for Docker layers and build cache. Start with 2 vCPUs and at least 4 GiB of RAM for the full build. Actual performance depends on other processes and the instance's available CPU time. Linux x86-64 and ARM64 use different binaries, so build for the target architecture.

The app checks host and container memory before loading the agents. If less than 2.5 GiB appears available, it keeps the regular scanner active and skips the extra review. This is an estimate. A memory spike from another process can still interrupt a review. For small instances, choose the scanner build. Do not set `FIELD_CHECK=0` if you need identification or agents.

## Verify without changing your live service

Run a disposable self-test without a network connection or a published port.

```bash
docker run --rm --network none leaflens:agents python src/check_container.py
```

For the full CPU inference check, add `--agents` after the script name. This can take a minute or more. Use `leaflens:scanner` for the smaller image and omit `--agents`.

The application listens on container port **8501** unless `PORT` is provided. The Docker health check uses `/_stcore/health`. Keep the current reverse proxy, TLS and port mapping when updating your existing service. The internal agent endpoint is temporary and bound to loopback. Only the Streamlit app should receive traffic. Camera capture in a remote browser generally requires HTTPS.

## Demonstrate the feature

Choose **English → Examples → Tomato · D → Run AI agents**. The agents inspect a region, retrieve local symptom checks, compare suggestions and can withhold a priority. Open **See what the agents checked** to inspect the evidence. One model performs all four roles. Its output is a prompt for inspection, not a confirmed diagnosis. The agent never prescribes treatment or replaces the original scan. User observations stay distinct from model observations.

Agent reviews run one at a time per process. Photos are processed on the app server. The model process exits after each review. Results stay in that Streamlit session. Generating missing speech online sends guidance text to gTTS separately.

## Components

- [Qwen3-VL 2B Instruct GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF) with Q4_K_M language weights and Q8_0 vision projector.
- [llama.cpp CPU release b13565](https://github.com/ggml-org/llama.cpp/releases/tag/b13565). The build verifies pinned downloads using SHA-256.
- [DINOv2 ONNX encoder](https://huggingface.co/onnx-community/dinov2-small-ONNX) and the two small classifier heads in the project.
- [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset), Singh et al., CC BY 4.0, for bundled field examples and the review exercise.
