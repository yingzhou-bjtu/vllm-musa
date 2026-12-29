# MAGI-2 on MTT S5000

## Overview

Generate a ten-second video with stereo audio from a text prompt on eight
MTT S5000 GPUs. Start with the [MAGI-2](https://huggingface.co/sand-ai/MAGI-2)
BF16 checkpoint and the [vLLM-Omni S5000 configuration](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-MUSA-MTTS5000.md).

## At a glance

| Setting | Value |
|---|---|
| Image | vLLM-Omni built by `docker/build_omni_image.sh` |
| Hardware | 8x S5000 (80 GiB each) |
| Precision | BF16, W8A8 FP8, W4A16 (prebuilt image only) |
| Tensor parallelism | TP1 |
| Sequence parallelism | Ulysses degree 8 |
| Offload | Distributed layerwise offload (DLO) |
| Denoising steps | 16 |
| Resolution | 1280x720 |
| Duration | 10 seconds at 25 fps |
| Endpoint | `POST /v1/videos` |

## Preparing the checkpoint

Follow the [MAGI-2 checkpoint instructions](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/README.md#prepare-the-checkpoint)
to assemble the five components. Mount the parent directory containing `base/`,
`text_encoder/`, `vae/`, `ear_vae/` and `turbo_vae/`. The transformer shards,
their index and `audio_latent_stats.safetensors` belong in `base/`.

## Preparing the container

On a host with the MThreads container runtime, set `VLLM_MUSA_IMAGE` to your
vLLM-MUSA base image. From the repository root, build vLLM-Omni from
`origin/main`.

```bash
bash docker/build_omni_image.sh --base "${VLLM_MUSA_IMAGE:?Set VLLM_MUSA_IMAGE}" --tag vllm-omni-musa:origin-main
```

Set `MODEL_DIR` to the absolute path of the assembled checkpoint and open a
shell in the container. If you already have the `vllm-omni:magi-2` image,
skip the build, set `MAGI2_IMAGE` to its full image reference and follow the
[prebuilt image instructions](#prebuilt-image) after opening the shell.

```bash
docker run --rm -it --runtime=mthreads --network=host --ipc=host \
  -e MTHREADS_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  --mount "type=bind,src=${MODEL_DIR:-/models/MAGI-2},dst=/models/MAGI-2,readonly" \
  --entrypoint /bin/bash "${MAGI2_IMAGE:-vllm-omni-musa:origin-main}"
```

## Launching the server

Run this command inside the container built from upstream vLLM-Omni.

```bash
VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=21600 VLLM_WORKER_MULTIPROC_METHOD=spawn \
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --stage-init-timeout 1200 --init-timeout 1800
```

For W8A8 FP8, mount an assembled checkpoint with serialized 128x128 blocks
and inverse scales. Keep TP1 and append the following option to `vllm serve`.

```text
--diffusion-quantization-config '{"transformer":{"method":"fp8","is_checkpoint_fp8_serialized":true,"activation_scheme":"dynamic","weight_block_size":[128,128]}}'
```

### Prebuilt image

The `vllm-omni:magi-2` image uses `Magi2BasePipeline`. In that container,
run the following command instead. Set `PRECISION` to `bf16`, `fp8` or
`w4a16` to match the mounted checkpoint. W4A16 uses INT4 groups of 128.
The loader detects `magi2-s4-g128-v1` under `base/` and restores paired
`.qweight` and `.scale` tensors to BF16. It cannot read `.weight_packed`
checkpoints.

```bash
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=21600 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_DLO_ASYNC_PREFETCH=1
quant=()
case "${PRECISION:-bf16}" in
  bf16|w4a16) grouped=1; fp8=0 ;;
  fp8)
    grouped=0
    fp8=1
    quant=(--diffusion-quantization-config '{"transformer":{"method":"fp8","is_checkpoint_fp8_serialized":true,"activation_scheme":"dynamic","weight_block_size":[128,128]}}')
    ;;
  *) echo 'Choose bf16, fp8 or w4a16' >&2; exit 1 ;;
esac

export MAGI2_MUSA_QKV=$grouped MAGI2_MUSA_ROUTE=$grouped MAGI2_MUSA_GROUPED_MOE=$grouped
export MAGI2_MUSA_W8A8_ATTN=$fp8 MAGI2_MUSA_MOE_FUSED=$fp8
export MAGI2_MUSA_SAGE=$fp8 MAGI2_MUSA_SAGE_SINGLE_QUANT=$fp8

vllm serve /models/MAGI-2 --omni --model-class-name Magi2BasePipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  "${quant[@]}" --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --stage-init-timeout 1200 --init-timeout 1800
```

## Generating a video

Open a second terminal on the same host. Once `/health` returns HTTP 200,
submit the [ten-second D05 caption](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-requests.md#text-variations)
with curl 7.76 or later. Use a fresh output directory for each request.

```bash
curl --noproxy localhost -fsS http://localhost:8000/health
```

```bash
curl -fsSL -H 'Accept: application/vnd.github.raw+json' \
  'https://api.github.com/repos/vllm-project/vllm-omni/contents/tests/e2e/accuracy/magi2/inputs/sample_enhanced_t2v.json?ref=main' \
  -o caption.json &&
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=<caption.json' -F 'seconds=10' -F 'size=1280x720' \
  -F 'fps=25' -F 'num_inference_steps=16' -F 'seed=42' \
  -o t2va.job.json
```

### Poll and download

Replace `VIDEO_ID` with the `id` from `t2va.job.json` in both commands.
Poll again after a few seconds while the job is `queued` or `in_progress`.

```bash
curl --noproxy localhost -fsS http://localhost:8000/v1/videos/VIDEO_ID
```

When the status is `completed`, download the video before stopping the server.

```bash
curl --noproxy localhost -fsS http://localhost:8000/v1/videos/VIDEO_ID/content -o output.mp4
```

## Checking the output

Use FFmpeg to inspect and decode both streams. Expect 250 H.264 frames at
1280x720 and 25 fps, plus 44.1 kHz stereo AAC audio. Play the clip and check
that the barista sets a cup on a saucer. Stop the server with Ctrl+C in the
first terminal before changing checkpoints.

```bash
ffprobe -v error -count_frames -show_entries \
  stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,duration,sample_rate,channels \
  -of json output.mp4
ffmpeg -nostdin -v error -xerror -i output.mp4 -map 0:v:0 -map 0:a:0 -f null -
```

## Validation

The prebuilt image produced one decodable D05 video with stereo audio per
profile (BF16 development weights, block-128 FP8 and group-128 INT4) on eight
S5000 GPUs with 2 TiB of host RAM, MUSA 5.2 and MATE 0.2.9. Those runs used
`aspect_ratio=16:9` and `generate_sound=true`. The released BF16 checkpoint
was checked for tensor names, shapes and data types only. The upstream build
and the request shown here still need an end-to-end run on S5000.
