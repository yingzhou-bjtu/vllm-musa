# MAGI-2 Base on MTT S5000

## Overview

Generate a ten-second video with stereo audio from a text prompt using
vLLM-Omni on eight MTT S5000 GPUs. The server distributes the video sequence
across the eight GPUs and offloads transformer layers to host memory. Start
with BF16 or use a compatible offline FP8 or INT4 checkpoint.

## At a glance

| Setting | Value |
|---|---|
| Image | MUSA-enabled vLLM-Omni with `Magi2BasePipeline` |
| Hardware | 8x S5000 (80 GiB each), one host with 2 TiB RAM in the validation run |
| Precision | BF16, W8A8 FP8, W4A16 |
| Tensor parallelism | TP1 |
| Sequence parallelism | Ulysses degree 8 |
| Offload | Distributed layerwise offload (DLO) with asynchronous prefetch |
| Endpoint | `POST /v1/videos` |
| Request | 1280x720, 10 seconds at 25 fps, 16 denoising steps, seed 42 |

## Preparing the checkpoint

Follow the [MAGI-2 checkpoint instructions](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/README.md#prepare-the-checkpoint)
to assemble the five components. Mount the parent directory containing `base/`,
`text_encoder/`, `vae/`, `ear_vae/` and `turbo_vae/`. The transformer shards,
their index and `audio_latent_stats.safetensors` belong in `base/`.

Select the profile that matches the transformer weights. Keep the matching
encoder, decoders and audio statistics when using a quantized transformer.

| `PRECISION` | Transformer weights in `base/` |
|---|---|
| `bf16` | BF16 weights, loaded directly |
| `fp8` | Serialized W8A8 FP8, 128x128 blocks with inverse scales |
| `w4a16` | INT4 weights in groups of 128, with paired `.qweight` and `.scale` tensors in `magi2-s4-g128-v1` format |

The W4A16 loader in this image restores the weights to BF16 at load time.
It cannot read checkpoints with `.weight_packed` tensors. All three profiles
use `--dtype bfloat16`.

## Launching the server

Use Bash on a host with the MThreads container runtime. Set `MAGI2_IMAGE` to
the image available on your host and `MODEL_DIR` to the absolute path of the
assembled checkpoint. This command targets the `Magi2BasePipeline` interface.
For builds exposing `Magi2VideoPipeline`, follow the
[upstream S5000 guide](https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-MUSA-MTTS5000.md).

```bash
set -euo pipefail
: "${MAGI2_IMAGE:?Set MAGI2_IMAGE to your vLLM-Omni image}"
MODEL_DIR=${MODEL_DIR:-/models/MAGI-2}
PRECISION=${PRECISION:-bf16}
quant=()
case "$PRECISION" in
  bf16|w4a16) grouped=1; fp8=0 ;;
  fp8)
    grouped=0
    fp8=1
    quant=(--diffusion-quantization-config '{"transformer":{"method":"fp8","is_checkpoint_fp8_serialized":true,"activation_scheme":"dynamic","weight_block_size":[128,128]}}')
    ;;
  *) echo 'Choose bf16, fp8 or w4a16' >&2; exit 1 ;;
esac

docker run --rm --init --runtime=mthreads --network=host --ipc=host --shm-size=64g \
  -e MTHREADS_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=21600 -e VLLM_DLO_ASYNC_PREFETCH=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e PYTHONUNBUFFERED=1 \
  -e MAGI2_DETERMINISTIC=0 -e MAGI2_MUSA_W8A8=0 \
  -e MAGI2_MUSA_QKV="$grouped" -e MAGI2_MUSA_ROUTE="$grouped" \
  -e MAGI2_MUSA_GROUPED_MOE="$grouped" -e MAGI2_MUSA_W8A8_ATTN="$fp8" \
  -e MAGI2_MUSA_MOE_FUSED="$fp8" -e MAGI2_MUSA_SAGE="$fp8" \
  -e MAGI2_MUSA_SAGE_SINGLE_QUANT="$fp8" \
  --mount "type=bind,src=$MODEL_DIR,dst=/models/MAGI-2,readonly" \
  "$MAGI2_IMAGE" vllm serve /models/MAGI-2 --omni \
  --model-class-name Magi2BasePipeline --num-gpus 8 \
  --tensor-parallel-size 1 --ulysses-degree 8 \
  --enable-distributed-layerwise-offload --dlo-no-use-allgather \
  "${quant[@]}" --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --stage-init-timeout 1200 --init-timeout 1800 --host 127.0.0.1 --port 18000
```

## Generating a video

Open a second terminal on the same host. Use a fresh output directory for
each request. Once the server is ready, submit the café scene from the
vLLM-Omni examples. The server returns a job ID before generation finishes.

```bash
set -euo pipefail
curl --noproxy '*' -fsS http://127.0.0.1:18000/health
curl -fsSL -H 'Accept: application/vnd.github.raw+json' \
  'https://api.github.com/repos/vllm-project/vllm-omni/contents/tests/e2e/accuracy/magi2/inputs/sample_enhanced_t2v.json?ref=c4ae66d61b79359426bee4c1d8afcbedf36d836a' \
  -o prompt.json
curl --noproxy '*' -fsS http://127.0.0.1:18000/v1/videos \
  -F 'prompt=<prompt.json' -F seconds=10 -F fps=25 -F aspect_ratio=16:9 \
  -F num_inference_steps=16 -F seed=42 -F generate_sound=true -o job.json
```

Use `jq` to read the saved ID. If polling is interrupted, rerun this block
from the same directory to resume the download without submitting another job.

```bash
set -euo pipefail
job_id=$(jq -er '.id' job.json)
url="http://127.0.0.1:18000/v1/videos/$job_id"
deadline=$((SECONDS + 3000))
while true; do
  curl --noproxy '*' -fsS --max-time 60 "$url" -o result.json
  status=$(jq -er --arg id "$job_id" 'select(.id == $id) | .status' result.json)
  case "$status" in
    completed) break ;;
    queued|in_progress) ;;
    *) cat result.json >&2; exit 1 ;;
  esac
  if (( SECONDS >= deadline )); then
    echo "Timed out waiting for $job_id" >&2
    exit 1
  fi
  sleep 10
done
curl --noproxy '*' -fsS --max-time 180 "$url/content" -o output.mp4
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

The BF16 development checkpoint, block-128 FP8 and group-128 INT4 each
produced one decodable video with stereo audio on eight S5000 GPUs using
MUSA 5.2 and MATE 0.2.9. The released
[`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) BF16 checkpoint
was checked for tensor names, shapes and data types only. Its shard contents
differ from the development checkpoint used for generation.
