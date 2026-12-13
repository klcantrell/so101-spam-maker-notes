# How inference works (GR00T N1.6 client and server)

This explains how the robot gets its actions from the fine-tuned GR00T N1.6 model: first the original setup, then the two changes made to remove the stutter (JPEG camera frames and fetching chunks in the background).

Commands to start everything are in [`inference_on_brev.txt`](../inference_on_brev.txt). The planned replacement for this whole setup (GR00T N1.7 with LeRobot's remote inference and RTC) is in [`n17_rtc_retraining/`](../n17_rtc_retraining/README.md).

## The pieces

```
 Mac (robot computer)                                     Brev instance (L4 GPU)
┌──────────────────────────────┐                        ┌──────────────────────────────┐
│ gr00t_client/eval_so101.py   │                        │ gr00t/eval/run_gr00t_server  │
│                              │   brev port-forward    │                              │
│  SO-101 arm (serial)         │   localhost:5555  ───► │  PolicyServer (ZMQ REP)      │
│  3 cameras: overhead, base,  │   SSH tunnel over the  │   └─ Gr00tPolicy             │
│  wrist (640×360 @ 30 fps)    │   internet             │        └─ N1.6 checkpoint    │
│  PolicyClient (ZMQ REQ)      │ ◄───  action chunk     │                              │
└──────────────────────────────┘                        └──────────────────────────────┘
```

- **Client:** [`eval_so101.py`](eval_so101.py), run on the Mac. It reads the cameras and joint positions through LeRobot, sends them to the server, and sends the returned actions to the arm.
- **Server:** Isaac-GR00T's `run_gr00t_server.py`, run on Brev. It holds the model on the GPU and answers one request at a time.
- **Transport:** ZeroMQ request/reply. Each message is packed with msgpack. `PolicyClient` and `MsgSerializer` are in [`gr00t/policy/server_client.py`](gr00t/policy/server_client.py), a copy of the Isaac-GR00T code bundled with the client.
- **Network path:** `brev port-forward <instance> -p 5555:5555` makes the server reachable at `localhost:5555` on the Mac. Every request travels through that SSH tunnel and over the internet, so upload speed matters.

### One request

The client sends one observation. Each value has an added batch dimension and time dimension of size 1 (`So100Adapter.obs_to_policy_inputs`):

| Key | Contents | Shape |
| --- | --- | --- |
| `video.wrist`, `video.base`, `video.overhead` | Camera frames, RGB uint8 | (1, 1, 360, 640, 3) |
| `state.single_arm` | 5 arm joint positions (degrees) | (1, 1, 5) |
| `state.gripper` | Gripper position (0–100) | (1, 1, 1) |
| `language.annotation.human.task_description` | e.g. `"pick and place spam"` | [[str]] |

The server replies with an **action chunk**: the next **16** target positions for each joint, 0.53 s of movement at 30 Hz (`single_arm` (1, 16, 5) and `gripper` (1, 16, 1)). `So100Adapter.decode_action_chunk` turns each of the 16 steps into the `{"shoulder_pan.pos": ..., ...}` dict that `robot.send_action` expects.

### Where the time goes

The server was measured on the Brev instance itself, so these numbers leave out the trip over the internet:

| Stage | Time |
| --- | --- |
| Model inference | ~109 ms |
| Image preprocessing and batching | ~19 ms |
| Packing and unpacking messages | ~2 ms |
| Full round trip from the same machine | ~135 ms |
| First request after the server starts (warm-up) | ~616 ms |

From the Mac, the round trip also includes uploading the request through the tunnel. That upload is where most of the original delay came from (see below).

## Before: wait, then play

This is how the client worked originally. It is still available with `--async_inference=false --jpeg_quality=0` (`run_sync` in [`eval_so101.py`](eval_so101.py)).

```
loop:
    1. read cameras + joint positions
    2. send request, WAIT for the reply            ← the arm is not moving
    3. play the first 8 of the 16 actions at 30 Hz  (≈ 0.27 s of movement)
```

```
time ──────────────────────────────────────────────────────────────────►
arm:     ▓▓▓▓▓▓▓▓·············▓▓▓▓▓▓▓▓·············▓▓▓▓▓▓▓▓·············
         play 8   wait for     play 8   wait for     play 8   wait for
         (0.27 s) reply        (0.27 s) reply        (0.27 s) reply
```

That fixed rhythm is the even "move, freeze, move" stutter.

**Why each wait was so long:** each request carried three uncompressed frames, 3 × 640 × 360 × 3 bytes ≈ **2.1 MB**, packed as raw NumPy arrays. At typical home upload speeds of 10–30 Mbps, uploading that alone takes about 0.5–1.7 s, before the ~135 ms the server needs. That added up to roughly one freeze per second.

## After: two changes

The client changes are in [`eval_so101.py`](eval_so101.py). The server change is [`server-accept-jpeg-frames.patch`](../server-accept-jpeg-frames.patch) at the repo root. Both changes are on by default.

### Change 1: send camera frames as JPEG

`encode_jpeg_frames` compresses each frame at quality 90 before sending. Each camera entry becomes a small msgpack map instead of a raw array:

```
{"__jpeg_frames__": True, "shape": [1, 1], "color": "rgb", "frames": [<jpeg bytes>]}
```

On the server, the patch adds a branch to `MsgSerializer.decode_custom_classes` that turns this back into an RGB uint8 array of shape (1, 1, 360, 640, 3). The model receives exactly the input shape and type it did before.

- **Size:** about 30–70 KB per frame instead of 691 KB, so a request is about 0.1–0.2 MB instead of 2.1 MB. A synthetic test frame came out at 31 KB; real camera frames with more detail will be somewhat larger.
- **Quality:** the average pixel error in testing was 1.5 out of 255. The training videos were already compressed (AV1), so the model is used to compression artifacts.
- **Color order:** LeRobot cameras give RGB, while OpenCV encodes and decodes BGR. Both sides convert explicitly. If the server skipped that conversion, the model would see red and blue swapped and raise no error.
- **Compatibility:** the patched server still accepts raw arrays. An unpatched server cannot read JPEG frames, so run the client with `--jpeg_quality=0` against it.

Applying the patch on Brev (the server's virtual environment needs OpenCV):

```bash
cd ~/Isaac-GR00T            # wherever Isaac-GR00T is checked out on the instance
git apply /path/to/server-accept-jpeg-frames.patch
# then restart run_gr00t_server.py with the same arguments
```

### Change 2: fetch the next chunk in the background

`run_async` keeps the arm moving at 30 Hz while the next chunk is requested in a background thread:

```
time ──────────────────────────────────────────────────────────────────►
arm:      ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓
chunk:    [ chunk A ........ ][ chunk B ........ ][ chunk C ........ ]
requests:      └─ request B ─┘     └─ request C ─┘     └─ request D ─┘
               sent while A        sent while B
               is still playing    is still playing
```

How it works:

- **Global step counter.** Every 1/30 s tick has a number, `step`.
- **Chunks are anchored to the step their observation was taken.** A chunk requested with the observation from step `s` is meant to start at `s`: its action `k` is for step `s + k`.
- **When a chunk arrives, actions already in the past are skipped.** If the request took 9 steps (0.3 s), the arm continues from the new chunk's action 9. Starting at action 0 would replay where the arm was 0.3 s ago and make it jerk backward. The rest of the old chunk is discarded.
- **Requests are timed to arrive on schedule.** The client keeps a running average of the round-trip time and sends each request early enough that the new chunk arrives about when `--action_horizon` (default 8) actions of the current chunk have played ([`eval_so101.py:337-340`](eval_so101.py#L337-L340)). With the default, the model gets a fresh look about every 0.27 s.
- **Slow responses are absorbed.** If a reply is late, the arm keeps playing the current chunk, up to all 16 actions. If it runs out before the reply arrives, it holds its last position and logs `Ran out of actions before the next chunk arrived`.
- **Thread rules.** Only the main thread talks to the arm, which sits on one serial bus. Only the background thread uses `PolicyClient`, because a ZeroMQ socket must not be shared between threads.

**Limit:** this can only hide a round trip shorter than one chunk (16 actions ≈ 0.53 s). That's why change 1 matters: with 2.1 MB requests, round trips were often longer than that.

**What remains:** each chunk is predicted independently, so where one chunk hands over to the next, the two plans may not quite agree (for example, on exactly when the gripper closes). That shows up as a small bump at each switch instead of a freeze. Removing it needs RTC, which changes how the model generates each chunk; that is the purpose of the N1.7 plan.

## Running it

```bash
python gr00t_client/eval_so101.py \
  --robot.type=so101_follower \
  --robot.port=/dev/tty.usbmodem5A7A0585801 \
  --robot.id=partabot_so101_follower_1 \
  --robot.cameras="{ overhead: {type: opencv, index_or_path: 1, width: 640, height: 360, fps: 30, rotation: ROTATE_180}, base: {type: opencv, index_or_path: 2, width: 640, height: 360, fps: 30}, wrist: {type: opencv, index_or_path: 0, width: 640, height: 360, fps: 30, rotation: ROTATE_180} }" \
  --policy_host=localhost \
  --policy_port=5555 \
  --lang_instruction="pick and place spam"
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--async_inference` | `true` | `true`: fetch chunks in the background (change 2). `false`: the original wait-then-play loop. |
| `--jpeg_quality` | `90` | JPEG quality 1–100 (change 1). `0` sends raw arrays, which an unpatched server needs. |
| `--action_horizon` | `8` | Background mode: about how many actions play from each chunk before the next one takes over. Wait-then-play mode: actions played per request (`16` was the suggested setting there). |
| `--fps` | `30` | Control rate. Must match the 30 fps the model was trained on. |
| `--verbose_actions` | `false` | Print every action sent to the arm. |
| `--lang_instruction` | | The task instruction sent with every request. |

### Choosing `--action_horizon` in background mode

- **8 (default):** replans about every 0.27 s and leaves about 8 actions (0.27 s) of buffer for a slow reply.
- **10–12:** fewer replans, if frequent replanning makes the motion wobbly. Less buffer.
- **16:** not recommended. The reply is timed to arrive on the chunk's last action, so any slow reply leaves the arm with nothing to play.

### What the logs show

| Log line | Meaning |
| --- | --- |
| `First inference round trip: N ms` | The blocking first request, which includes the server's warm-up if it just started. |
| `Inference round trip: last N ms, avg N ms; stalled steps so far: N` | Printed every 30 requests. The average should be well under ~530 ms (one chunk). |
| `Ran out of actions before the next chunk arrived; holding position.` | A reply was slower than the buffer. Lower `--action_horizon`, check that JPEG is on and the server is patched, or check the connection. |
| `Chunk arrived too late to use` | The reply took longer than a whole chunk, so it was discarded and a new request was sent. |
| `Inference round trip: N ms` (wait-then-play mode) | Printed for every request. This is the length of each freeze. |

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| Server error on the first request after enabling JPEG | Server not patched or not restarted. Apply the patch and restart it, or run with `--jpeg_quality=0`. |
| Model behaves oddly and colors look wrong | A red/blue swap somewhere in the JPEG path. Check that the server patch includes the `COLOR_BGR2RGB` conversion. |
| Still freezes regularly | Average round trip is longer than one chunk. Compare `--jpeg_quality=0` with `90` to confirm compression is working, then check the tunnel's upload speed. |
| Robot jerks backward at chunk switches | Shouldn't happen in background mode, because already-passed actions are skipped. If it does, check that `--fps` matches the real control rate. |
