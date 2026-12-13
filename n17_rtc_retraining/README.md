# Retrain on GR00T N1.7 with LeRobot and serve with RTC

Goal: replace the Isaac-GR00T N1.6 model and the custom ZMQ client (`gr00t_client/eval_so101.py`) with a GR00T N1.7 policy trained by `lerobot-train`. The policy runs on Brev behind `lerobot-policy-server`, and the Mac drives the arm with `lerobot-rollout --inference.type=remote` using guided RTC (real-time chunking).

The existing N1.6 workflow (`training_on_brev.txt`, `inference_on_brev.txt`, `gr00t_client/`) stays untouched and keeps working, so either setup can be run while this one is being validated.

Researched against **LeRobot v0.7.0** (released 2026-11-05) and its docs on `main`.

## Status and risks

| Item | Status |
| --- | --- |
| GR00T N1.7 training in LeRobot | Supported (`--policy.type=groot`). N1.6 and Isaac-GR00T checkpoints are not supported, so this is a fresh fine-tune. |
| Remote inference (`lerobot-policy-server`) | Released in v0.7.0. |
| GR00T over remote inference | Declared supported, but LeRobot's support table says "full supplied checkpoint/HW acceptance pending". Nobody has reported it working on a real robot yet. |
| GR00T guided RTC | Declared supported, **but only for absolute-action checkpoints**. With `use_relative_actions=true`, LeRobot logs "Disabling native GR00T RTC prefix for relative-action policy" and silently runs without RTC. This plan therefore trains with `use_relative_actions=false`, which differs from LeRobot's SO-101 example. |
| Remote inference through an SSH tunnel to a hosted GPU | LeRobot says this topology "has not been validated yet". |
| GPU memory for N1.7 | The plan uses batch 32 with 2 gradient accumulation steps, which fit for N1.6. N1.7 has a different backbone, so whether it fits is unverified. Step 3 has a smaller fallback. |

## Dataset compatibility

Both datasets were checked from their Hugging Face metadata. Summary: **compatible an optional (recommended) video downscale.**

| Check | Result |
| --- | --- |
| Format | `codebase_version: v3.0`, the same version LeRobot v0.7.0 uses. No conversion needed (unlike the Isaac-GR00T flow, which needed `convert_v3_to_v2.py` and `modality.json`). |
| Features | Both datasets have identical `action` / `observation.state` (6 joints, same names and order) and three cameras `observation.images.{overhead,base,wrist}`, so they can be merged. |
| Units | Joints are in degrees (ranges go past ±100, for example shoulder_lift min -104.9 and elbow_flex max 101.5) and the gripper is 0–100. That matches `so101-degrees-gripper-percent-v1` and `--robot.use_degrees=true`, the default in the LeRobot 0.5.1 you recorded with. |
| Stats | `meta/stats.json` already has `q01`/`q99` quantiles, which GR00T N1.7 normalization uses. |
| FPS | 30, matching `action_fps: 30`. |
| Video | 1920×1080 AV1. Decoding 1080p was the training bottleneck before, so step 2 downscales to 640×360. |
| **Task labels** | `pick_and_place_spam_left_task_v2` had episodes **26 and 27** labeled `"slide spam for pick up"`. Fixed in place on 2026-11-29 (step 1); all 50 episodes are now `"pick and place spam"`. `slide_spam_for_pick_up_left_task_v1` was checked the same day: all 50 episodes and all 33,724 frames are `"slide spam for pick up"`, and its motions all look like slides (none rotate the wrist the way every pick-and-place episode does). |

Training on both tasks in one model is the natural fit for N1.7: the language instruction (`--task`) picks the behavior. This replaces the earlier approach of fine-tuning one task on top of the other.

## Names used below

```bash
export HF_USER="klcantrell"
export PICK_PLACE_REPO="${HF_USER}/so101_spam_musubi_pick_and_place_spam_left_task_v2"
export SLIDE_REPO="${HF_USER}/so101_spam_musubi_slide_spam_for_pick_up_left_task_v1"
export MERGED_REPO="${HF_USER}/so101_spam_musubi_left_tasks_merged_v1"
export MODEL_REPO="${HF_USER}/groot17-so101_spam_musubi_left_tasks_v1"

# keep datasets on persistent storage on the training machine
export HF_LEROBOT_HOME="/mnt/alletra/klcantrell/datasets/musubi-robot/lerobot_home"
export MERGED_ROOT="${HF_LEROBOT_HOME}/${MERGED_REPO}"
```

## Step 0: Install LeRobot v0.7.0

Use a separate environment on each machine, so the existing 0.5.1 conda env and the N1.6 setup keep working.

**Why uv instead of conda.** LeRobot's installation guide still lists conda as its recommended default and supports uv as an equal alternative. This plan uses `uv sync --locked` because that's what the remote inference docs use: it installs exactly the package versions in LeRobot's lockfile (torch 2.15.0, Zenoh 1.10.1, and so on), which is the combination LeRobot tests. A conda env with `pip install` resolves versions itself, so it can end up on a different, untested combination.

The one thing conda does that uv doesn't is install `ffmpeg` inside the environment. With uv, LeRobot's video decoder (TorchCodec) uses the system-wide `ffmpeg`, which works with PyTorch 2.10 or newer (the lockfile has 2.15.0). Make sure it's installed on both machines:

```bash
brew install ffmpeg        # Mac
sudo apt install ffmpeg    # Brev; skip if `ffmpeg -version` already works
```

If you'd rather stay with conda, the equivalent is `conda create -y -n lerobot07 python=3.12`, `conda activate lerobot07`, `conda install ffmpeg -c conda-forge`, then `pip install -e ".[groot,training,remote,dataset]"` (Brev) or `pip install -e ".[remote,core_scripts,feetech]"` (Mac) from the v0.7.0 checkout. Then drop the `uv run --no-sync` prefix from the commands below.

**Brev (GPU, training and serving):**

```bash
git clone --branch v0.7.0 https://github.com/huggingface/lerobot.git ~/lerobot
cd ~/lerobot
uv python pin 3.12   # see the Python version note below
uv sync --locked --extra groot --extra training --extra remote --extra dataset
source .venv/bin/activate
hf auth login
```

GR00T N1.7 loads its vision-language backbone from [`nvidia/Cosmos-Reason2-2B`](https://huggingface.co/nvidia/Cosmos-Reason2-2B), which is a gated repo. Before training, open that page while signed in as the account you logged in with above and request access. Without it, `lerobot-train` fails with "You are trying to access a gated repo". If you use a fine-grained token, it also needs "Read access to contents of all public gated repos you can access". To check access from the instance:

```bash
hf download nvidia/Cosmos-Reason2-2B config.json
hf download nvidia/GR00T-N1.7-3B config.json
```

**Mac (robot client):**

```bash
git clone --branch v0.7.0 https://github.com/huggingface/lerobot.git ~/dev/lerobot-0.7.0
cd ~/dev/lerobot-0.7.0
uv python pin 3.12
uv sync --locked --extra remote --extra core_scripts --extra feetech
```

**Use Python 3.12, not newer.** LeRobot only declares `>=3.12`, so without the pin uv picks the newest Python installed (3.14 on this Mac). On 3.14 every LeRobot CLI command fails at argument parsing with `TypeError: typing.List[int] | None is not callable`. Python 3.14's `argparse` now rejects the type hints that LeRobot's config parser (draccus 0.11.6) passes to it. LeRobot's CI tests on 3.12. If an environment was already created on the wrong version, run `rm -rf .venv` and repeat the pin and sync.

Calibration files live in `~/.cache/huggingface/lerobot/calibration/` and are keyed by `--robot.id`, so the new install should pick up the existing `partabot_so101_follower_1` calibration. If it asks to recalibrate, stop and check before overwriting.

## Step 1: Fix the task labels (Mac, existing 0.5.1 env)

First look at the two episodes:

```bash
lerobot-dataset-viz --repo-id=${PICK_PLACE_REPO} --episode-index=26
lerobot-dataset-viz --repo-id=${PICK_PLACE_REPO} --episode-index=27
```

- If they are **pick-and-place** demos, relabel them. Run this from the v0.7.0 checkout, since `modify_tasks` may not exist in 0.5.1:

  ```bash
  uv run --no-sync lerobot-edit-dataset \
      --repo_id ${PICK_PLACE_REPO} \
      --operation.type modify_tasks \
      --operation.episode_tasks '{"26": "pick and place spam", "27": "pick and place spam"}' \
      --push_to_hub true
  ```

  **`modify_tasks` edits the dataset in place.** Unlike `delete_episodes` and `merge`, it ignores `--new_repo_id` (it logs a warning saying so) and pushes the change back to the same Hub repo, moving the `v3.0` tag to the new commit. The original labels stay in the repo's Hub commit history.

- If they are **slide** demos, the labels are correct and merging puts them with the other slide data. Nothing to do.

- If they are bad takes, delete them with `--operation.type delete_episodes --operation.episode_indices "[26, 27]"`, following the same pattern as `pick_place_commands.txt`.

## Step 2: Merge and downscale (Brev, v0.7.0 env)

```bash
cd ~/lerobot && source .venv/bin/activate

# The merge writes each concatenated video to a temp file, then moves it into
# HF_LEROBOT_HOME. With /tmp on a different filesystem than /mnt/alletra, the move
# can't be a rename and its copy fallback can fail (or fill /tmp with 1080p video).
# Keep temp files on the same mount.
export TMPDIR="/mnt/alletra/klcantrell/tmp"
mkdir -p "${TMPDIR}"

lerobot-edit-dataset \
    --new_repo_id ${MERGED_REPO} \
    --operation.type merge \
    --operation.repo_ids "['${PICK_PLACE_REPO}', '${SLIDE_REPO}']"

lerobot-edit-dataset --repo_id ${MERGED_REPO} --operation.type info
```

Expect 100 episodes, about 68.9k frames, and 2 tasks.

Next, downscale to 640×360. This is the same idea as `training_on_brev.txt`, applied to the v3.0 files (no conversion step). LeRobot's `reencode_videos` operation can change the codec but not the resolution, so use ffmpeg directly.

Compared with the ffmpeg command in `training_on_brev.txt`, this one adds `-pix_fmt yuv420p -g 2 -crf 30`. Those are the encoder settings LeRobot itself records with (`VideoEncoderConfig` in v0.7.0), so the shrunk videos are encoded the same way as the originals, just smaller. The older command left them at the encoder's defaults.

| Option | What it does | Why it's set |
| --- | --- | --- |
| `-g 2` | A keyframe every 2 frames. Frames between keyframes are stored as changes from earlier frames, so decoding any frame means starting from the previous keyframe. | **This is the important one.** Training reads frames in random order, so with `-g 2` each frame needs at most 2 decodes. The encoder's default is usually a keyframe every few seconds, which at 30 fps can mean decoding dozens to hundreds of frames per sample. The older command probably did this, slowing data loading and partly undoing the gain from shrinking the videos. The cost is larger files. |
| `-crf 30` | Quality level. Lower is better quality and larger files. | LeRobot's default, so the shrunk videos get the same compression quality as the recordings rather than the encoder's own default. |
| `-pix_fmt yuv420p` | How color is stored. | Already the format of the datasets (`video.pix_fmt` in `info.json`). Stating it guarantees the output matches the metadata. In practice it changes nothing. |
| `-loglevel error` | Hides ffmpeg's progress output. | Keeps the output readable while 4 encodes run in parallel. |

To check the keyframe spacing of a video, count keyframes in its first 300 frames (10 s). A `-g 2` encode reports about 150. An encoder default of a few seconds between keyframes reports only a few. This is optional and changes nothing; it works before or after the downscale below.

```bash
VIDEO=$(find "${MERGED_ROOT}/videos" -name '*.mp4' | head -n 1)
echo "${VIDEO}"
ffprobe -v error -select_streams v:0 -show_entries frame=key_frame -of csv=p=0 \
    -read_intervals "%+#300" "${VIDEO}" | grep -c 1
```

```bash
find "${MERGED_ROOT}/videos" -name '*.mp4' -print0 | \
    xargs -0 -P 4 -I{} sh -c '
        ffmpeg -y -loglevel error -i "$1" -vf scale=640:360 \
            -c:v libsvtav1 -pix_fmt yuv420p -g 2 -crf 30 -f mp4 "$1.tmp" && mv "$1.tmp" "$1"
    ' _ {}

python - <<'EOF'
import json, os
p = os.path.join(os.environ["MERGED_ROOT"], "meta/info.json")
info = json.load(open(p))
for name, feat in info["features"].items():
    if name.startswith("observation.images."):
        feat["shape"] = [360, 640, 3]
        feat["info"]["video.height"] = 360
        feat["info"]["video.width"] = 640
json.dump(info, open(p, "w"), indent=4)
print("updated", p)
EOF
```

Then check that frames still decode at the right timestamps. A timestamp mismatch raises an error here rather than in the middle of training:

```bash
python - <<'EOF'
import os, random
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset(os.environ["MERGED_REPO"], root=os.environ["MERGED_ROOT"])
for i in random.sample(range(len(ds)), 20) + [0, len(ds) - 1]:
    item = ds[i]
print("ok", {k: tuple(v.shape) for k, v in item.items() if k.startswith("observation.images.")})
EOF
```

Expected output: `(3, 360, 640)` for each camera.

Pushing the downscaled dataset to the Hub is optional. Training reads it from `--dataset.root`. If you do push it with `hf upload`, also create the `v3.0` tag (`hf repo tag create ${MERGED_REPO} v3.0 --repo-type dataset`), because LeRobot downloads datasets by codebase-version tag.

Finally, undo the `TMPDIR` setting from the start of this step. Only the merge needed it. Left set, Python and PyTorch would keep writing scratch files to the network mount, or fail once the folder is gone. `rmdir` only removes an empty folder; if it reports "Directory not empty", the files are leftovers from a failed merge and can be deleted.

```bash
unset TMPDIR
rmdir /mnt/alletra/klcantrell/tmp
```

## Step 3: Train (Brev)

The augmentation below is the same color jitter as the N1.6 run (`--color_jitter_params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08`). A ColorJitter value `x` means a factor range of `[1 - x, 1 + x]` (hue: `[-x, x]`), so those become the ranges below. The `tfs` JSON replaces LeRobot's default transform list rather than adding to it, so its sharpness and affine transforms are not used. `max_num_transforms=4` with four entries applies all four to every frame, and `random_order=true` shuffles their order per frame, as ColorJitter does.

One difference can't be configured away. Isaac-GR00T N1.6 (albumentations `ColorJitter` with `p=1.0` inside a `ReplayCompose`) draws one set of jitter values per sample and reuses it for all three cameras. LeRobot applies the transforms to each camera separately, so each camera gets its own values. The policy itself (`use_albumentations_transforms`, on by default for N1.7) still applies Isaac-GR00T's random crop with one window shared across cameras, as N1.6 did.

```bash
export OUTPUT_DIR="/mnt/alletra/klcantrell/models/musubi-robot/groot17_so101_spam_musubi_left_tasks_v1"

IMAGE_TRANSFORMS='{
  "brightness": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"brightness": [0.7, 1.3]}},
  "contrast":   {"weight": 1.0, "type": "ColorJitter", "kwargs": {"contrast":   [0.6, 1.4]}},
  "saturation": {"weight": 1.0, "type": "ColorJitter", "kwargs": {"saturation": [0.5, 1.5]}},
  "hue":        {"weight": 1.0, "type": "ColorJitter", "kwargs": {"hue":        [-0.08, 0.08]}}
}'

lerobot-train \
  --dataset.repo_id=${MERGED_REPO} \
  --dataset.root=${MERGED_ROOT} \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.max_num_transforms=4 \
  --dataset.image_transforms.random_order=true \
  --dataset.image_transforms.tfs="${IMAGE_TRANSFORMS}" \
  --policy.type=groot \
  --policy.device=cuda \
  --policy.base_model_path=nvidia/GR00T-N1.7-3B \
  --policy.embodiment_tag=new_embodiment \
  --policy.chunk_size=40 \
  --policy.n_action_steps=40 \
  --policy.use_relative_actions=false \
  --policy.use_bf16=true \
  --policy.push_to_hub=true \
  --policy.repo_id=${MODEL_REPO} \
  --seed=42 \
  --batch_size=32 \
  --accelerator.gradient_accumulation.steps=2 \
  --num_workers=6 \
  --steps=40000 \
  --policy.max_steps=40000 \
  --save_checkpoint=true \
  --save_freq=10000 \
  --save_checkpoint_to_hub=true \
  --use_policy_training_preset=true \
  --env_eval_freq=0 \
  --eval_steps=0 \
  --log_freq=10 \
  --output_dir=${OUTPUT_DIR} \
  --job_name=groot17_spam_musubi_left_tasks_v1 \
  --trackio.enable=true \
  --trackio.disable_artifact=true
```

Choices that differ from LeRobot's SO-101 example:

- **`use_relative_actions=false`.** Required for GR00T RTC in v0.7.0 (see Status and risks). If you would rather keep relative actions, which LeRobot's example uses and which may generalize better, skip RTC and use aligned chunks with blending in step 6. That still runs inference in the background, so it is smooth, just without RTC's seam correction.
- **`chunk_size=40`.** This is N1.7's native horizon (`action_horizon: 40` in the base model) and the policy default. The example uses 16. Over a network tunnel, a longer chunk leaves more time for the next request to arrive, and how often the robot replans is controlled at rollout time, not by the chunk length.

**Batch size and step count.** These match your last Isaac-GR00T run (`--global_batch_size 32 --gradient_accumulation_steps 2`): 32 samples per pass, with gradients from 2 passes combined into each weight update, so each update sees 64 samples. The startup log should show `Effective batch size: 32 x 1 dp workers x 2 grad accum = 64`.

`lerobot-train` counts `--steps` in passes (micro-batches), not weight updates; the learning-rate schedule and `--save_freq` count passes too. Isaac-GR00T's `--max_steps` counted weight updates. So:
- `--steps=40000` gives the same 20,000 weight updates as before.
- `--save_freq=10000` saves at the same points as `--save_steps 5000` did (every 5,000 updates).

**Keep `--policy.max_steps` equal to `--steps`.** The GR00T preset sizes its learning-rate warmup as 5% of `policy.max_steps`, and `lerobot-train` doesn't copy `--steps` into it (v0.7.0, `configuration_groot.py`). Without the flag it stays at its default of 10,000, so warmup would be 500 passes instead of 2,000 (5% of 40,000, the same 5% your N1.6 run used). The rest of the preset already matches the N1.6 run: learning rate 1e-4, weight decay 1e-5, cosine schedule.

If it still runs out of memory, use `--batch_size=16 --accelerator.gradient_accumulation.steps=4` and double `--steps`, `--policy.max_steps` and `--save_freq` to 80000, 80000 and 20000.

**Uploads to the Hub.** Two flags push to `${MODEL_REPO}`, and both are on:
- `--save_checkpoint_to_hub=true` uploads each checkpoint as it is saved, to `checkpoints/<step>/` in the repo, and tags that commit with the step (for example `010000`). A crash or a lost instance then still leaves the checkpoints on the Hub. Training pauses while each upload runs. The upload includes the optimizer state needed to resume, so it is larger than the model alone.
- `--policy.push_to_hub=true` uploads the final model to the top of the repo, only once training finishes. That's what `server.yaml` loads.

A new repo is public unless your account defaults to private. Add `--policy.private=true` to keep it private.

To resume after an interruption, use the same command with `--resume=true --config_path=${OUTPUT_DIR}/checkpoints/last/pretrained_model/train_config.json`.

## Step 4: Start the server (Brev)

Copy `n17_rtc_retraining/server.yaml` to the instance. If you are testing a mid-training checkpoint, set `model.repo_or_path` to `${OUTPUT_DIR}/checkpoints/<step>/pretrained_model`.

```bash
cd ~/lerobot && source .venv/bin/activate
uv run --no-sync lerobot-policy-server --config_path=server.yaml 2>&1 | tee -i server.log
```

Wait for `Policy server ready: deployment=spam-musubi ...`.

**Mac, separate terminal:**

```bash
brev port-forward <instance_name> -p 7447:7447
```

## Step 5: Baseline run without RTC (Mac)

First get plain background inference working (aligned chunks), so any RTC problems can be told apart from setup problems.

```bash
cd ~/dev/lerobot-0.7.0
uv run --no-sync lerobot-rollout \
  --inference.type=remote \
  --inference.endpoint=tcp/127.0.0.1:7447 \
  --inference.deployment=spam-musubi \
  --inference.mode=chunk \
  --inference.chunk_merge=aligned \
  --inference.semantics=so101-degrees-gripper-percent-v1 \
  --inference.encoding=jpeg \
  --inference.jpeg_quality=90 \
  --robot.type=so101_follower \
  --robot.port=/dev/tty.usbmodem5A7A0585801 \
  --robot.id=partabot_so101_follower_1 \
  --robot.use_degrees=true \
  --robot.cameras="{ overhead: {type: opencv, index_or_path: 1, width: 640, height: 360, fps: 30, rotation: ROTATE_180}, base: {type: opencv, index_or_path: 2, width: 640, height: 360, fps: 30}, wrist: {type: opencv, index_or_path: 0, width: 640, height: 360, fps: 30, rotation: ROTATE_180} }" \
  --fps=30 \
  --task="pick and place spam" \
  --interactive=true
```

- Type `/start` to run and `/stop` to end. Use `--task="slide spam for pick up"` for the other task.
- Camera indices are copied from `inference_on_brev.txt`. They differ from the recording commands (overhead 2 and base 1 there), so confirm with `lerobot-find-cameras opencv`.
- To see timing, drop `--interactive=true` (interactive mode mutes logs below ERROR), add `--duration=60`, and check the turnaround and "effective refill" in the logs.

**Success criteria:** the arm moves continuously, the logs show no waiting or action-exhaustion warnings, and turnaround is well under the 1.33 s chunk.

## Step 6: Turn on guided RTC

**Brev:** restart the server with RTC enabled.

```bash
uv run --no-sync lerobot-policy-server --config_path=server.yaml \
  --execution.supported_modes='[rtc_guided]' \
  --execution.rtc.enabled=true \
  --execution.rtc.mode=guided \
  --execution.rtc.execution_horizon=15 \
  2>&1 | tee -i server.log
```

**Mac:** run the same rollout command as step 5, replacing `--inference.mode=chunk --inference.chunk_merge=aligned` with:

```bash
  --inference.mode=rtc_guided \
```

Guidance adds work per request, so re-check turnaround. The 15-step `execution_horizon` is the docs' example value; the RTC docs suggest 8–12 as a typical range.

**Fallback if RTC misbehaves:** aligned chunks with a short blend on the arm joints (client-side only, no server restart):

```bash
  --inference.mode=chunk \
  --inference.chunk_merge=aligned \
  --inference.blend_steps=5 \
  --inference.blend_weight=0.5 \
  --inference.blend_components='[shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos, wrist_flex.pos, wrist_roll.pos]'
```

## Tuning and troubleshooting

| Symptom | Try |
| --- | --- |
| Rejected at admission (contract mismatch) | Compare `server.yaml` features, names, shapes and semantics with what the client reports. Camera names must be `overhead`/`base`/`wrist` at 640×360. If the server rejects the camera `semantics` labels, use the values it reports. |
| Repeated waiting or "action exhaustion" | Turnaround is too long for the chunk. Check the JPEG encoding is on and check the tunnel speed. `lerobot-policy-server` has no policy overrides, so if model time itself is the problem, the remaining lever is a local copy of the checkpoint with `num_inference_timesteps` lowered in its `config.json` (N1.7 default 4). |
| Smooth but replans too often, task success drops | Lower `--inference.refill_seconds` (default 0.5). |
| Jerk at chunk seams in RTC mode | Check the server log for "Disabling native GR00T RTC prefix". If it appears, the checkpoint was trained with relative actions and RTC is off. |
| `BUSY` after restarting the client | Wait about 10 s (`idle_timeout_s`) for the server to drop the old session. |
| Connection lost mid-run | Not recovered automatically. Restart the rollout (and the port-forward if needed). |

## Open questions

- Whether GR00T over remote with RTC holds up on hardware. Steps 5 and 6 are effectively that acceptance test. If it fails in ways that look like LeRobot bugs, the custom client in `gr00t_client/eval_so101.py` with the N1.6 model remains the fallback.
