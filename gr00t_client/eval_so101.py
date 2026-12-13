"""
SO100 Real-Robot Gr00T Policy Evaluation Script

This script runs closed-loop policy evaluation on the SO100 / SO101 robots
using the GR00T Policy API.

Major responsibilities:
    • Initialize robot hardware from a RobotConfig (LeRobot)
    • Convert robot observations into GR00T VLA inputs
    • Query the GR00T policy server (PolicyClient)
    • Decode multi-step (temporal) model actions back into robot motor commands
    • Stream actions to the real robot in real time

Two speedups over the reference client:
    • Camera frames are JPEG-encoded before sending (--jpeg_quality). This needs
      the matching decode on the server (see the "__jpeg_frames__" format below).
      Use --jpeg_quality=0 to send raw arrays to an unmodified server.
    • Action chunks are fetched in a background thread while the current chunk
      plays (--async_inference). When a new chunk arrives, playback jumps to the
      action matching "now", skipping the actions that would have run while the
      request was in flight.
"""

# =============================================================================
# Imports
# =============================================================================

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
import logging
import math
from pprint import pformat
import time
from typing import Any, Dict, List

import cv2
import draccus
from gr00t.policy.server_client import PolicyClient

# Importing various robot configs ensures CLI arg parsing works.
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.robots import (  # noqa: F401
    RobotConfig,
    make_robot_from_config,
)
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig  # noqa: F401
from lerobot.utils.utils import init_logging, log_say
import numpy as np


def recursive_add_extra_dim(obs: Dict) -> Dict:
    """
    Recursively add an extra dim to arrays or scalars.

    GR00T Policy Server expects:
        obs: (batch=1, time=1, ...)
    Calling this function twice achieves that.
    """
    for key, val in obs.items():
        if isinstance(val, np.ndarray):
            obs[key] = val[np.newaxis, ...]
        elif isinstance(val, dict):
            obs[key] = recursive_add_extra_dim(val)
        else:
            obs[key] = [val]  # scalar → [scalar]
    return obs


def encode_jpeg_frames(frames: np.ndarray, quality: int) -> Dict[str, Any]:
    """
    Encode a (B, T, H, W, 3) uint8 RGB array as JPEGs.

    Wire format (msgpack map), decoded by the server back to the same array:
        {
            "__jpeg_frames__": True,
            "shape": [B, T],
            "color": "rgb",
            "frames": [<jpeg bytes>, ...],   # B*T entries, row-major over (B, T)
        }
    """
    if frames.dtype != np.uint8 or frames.ndim != 5 or frames.shape[-1] != 3:
        raise ValueError(f"Expected (B, T, H, W, 3) uint8 frames, got {frames.shape} {frames.dtype}")
    b, t = frames.shape[:2]
    encoded = []
    for img in frames.reshape(-1, *frames.shape[2:]):
        # LeRobot cameras return RGB; OpenCV encodes from BGR.
        ok, buf = cv2.imencode(
            ".jpg",
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, quality],
        )
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        encoded.append(buf.tobytes())
    return {"__jpeg_frames__": True, "shape": [b, t], "color": "rgb", "frames": encoded}


class So100Adapter:
    """
    Adapter between:
        • Raw robot observation dictionary
        • GR00T VLA input format
        • GR00T action chunk → robot joint commands

    Responsible for:
        • Packaging camera frames as obs["video"]
        • Building obs["state"] for arm + gripper
        • Adding language instruction
        • Adding batch/time dimensions
        • Decoding model action chunks into real robot actions
    """

    def __init__(self, policy_client: PolicyClient, jpeg_quality: int = 0):
        self.policy = policy_client
        self.jpeg_quality = jpeg_quality

        # SO100 joint ordering used for BOTH training + robot execution
        self.robot_state_keys = [
            "shoulder_pan.pos",
            "shoulder_lift.pos",
            "elbow_flex.pos",
            "wrist_flex.pos",
            "wrist_roll.pos",
            "gripper.pos",
        ]

        self.camera_keys = ["wrist", "base", "overhead"]

    # -------------------------------------------------------------------------
    # Observation → Model Input
    # -------------------------------------------------------------------------
    def obs_to_policy_inputs(self, obs: Dict[str, Any]) -> Dict:
        """
        Convert raw robot observation dict into the structured GR00T VLA input.
        """
        model_obs = {}

        # (1) Cameras
        model_obs["video"] = {k: obs[k] for k in self.camera_keys}

        # (2) Arm + gripper state
        state = np.array([obs[k] for k in self.robot_state_keys], dtype=np.float32)
        model_obs["state"] = {
            "single_arm": state[:5],  # (5,)
            "gripper": state[5:6],  # (1,)
        }

        # (3) Language
        model_obs["language"] = {"annotation.human.task_description": obs["lang"]}

        # (4) Add (B=1, T=1) dims
        model_obs = recursive_add_extra_dim(model_obs)
        model_obs = recursive_add_extra_dim(model_obs)

        # (5) Optionally compress camera frames for the network
        if self.jpeg_quality > 0:
            model_obs["video"] = {
                k: encode_jpeg_frames(v, self.jpeg_quality) for k, v in model_obs["video"].items()
            }
        return model_obs

    # -------------------------------------------------------------------------
    # Model Action Chunk → Robot Motor Commands
    # -------------------------------------------------------------------------
    def decode_action_chunk(self, chunk: Dict, t: int) -> Dict[str, float]:
        """
        chunk["single_arm"]: (B, T, 5)
        chunk["gripper"]:    (B, T, 1)

        Convert to:
            {
                "shoulder_pan.pos": val,
                ...
            }
        for timestep t.
        """
        single_arm = chunk["single_arm"][0][t]  # (5,)
        gripper = chunk["gripper"][0][t]  # (1,)

        full = np.concatenate([single_arm, gripper], axis=0)  # (6,)

        return {joint_name: float(full[i]) for i, joint_name in enumerate(self.robot_state_keys)}

    def get_action(self, obs: Dict) -> List[Dict[str, float]]:
        """
        Returns a list of robot motor commands (one per model timestep).
        """
        model_input = self.obs_to_policy_inputs(obs)
        action_chunk, info = self.policy.get_action(model_input)

        # Determine horizon
        any_key = next(iter(action_chunk.keys()))
        horizon = action_chunk[any_key].shape[1]  # (B, T, D) → T

        return [self.decode_action_chunk(action_chunk, t) for t in range(horizon)]


# =============================================================================
# Evaluation Config
# =============================================================================


@dataclass
class EvalConfig:
    """
    Command-line configuration for real-robot policy evaluation.
    """

    robot: RobotConfig
    policy_host: str = "localhost"
    policy_port: int = 5555
    # Sync mode: actions played from each chunk before requesting the next.
    # Async mode: target number of actions played from each chunk before the
    # next chunk takes over (it can run longer if the server is slow).
    action_horizon: int = 8
    lang_instruction: str = "Grab markers and place into pen holder."
    play_sounds: bool = False
    timeout: int = 60
    fps: int = 30
    # JPEG quality (1-100) for camera frames. 0 sends raw arrays (works with an
    # unmodified server, but each request is ~2 MB instead of ~150 KB).
    jpeg_quality: int = 90
    # Fetch the next chunk in the background while the current one plays.
    async_inference: bool = True
    # Print every action sent to the robot.
    verbose_actions: bool = False


# =============================================================================
# Control loops
# =============================================================================


class RateKeeper:
    """Sleeps to hold a fixed loop rate without accumulating drift."""

    def __init__(self, fps: int):
        self.period = 1.0 / fps
        self.next_tick = time.perf_counter()

    def wait(self):
        self.next_tick += self.period
        delay = self.next_tick - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            # Fell behind; don't try to catch up with a burst of actions.
            self.next_tick = time.perf_counter()


def get_observation(robot, cfg: EvalConfig) -> Dict[str, Any]:
    obs = robot.get_observation()
    obs["lang"] = cfg.lang_instruction  # insert language
    return obs


def send(robot, action: Dict[str, float], cfg: EvalConfig, label: str):
    if cfg.verbose_actions:
        print(f"{label}: {action}")
    robot.send_action(action)


def run_sync(robot, policy: So100Adapter, cfg: EvalConfig):
    """Original behavior: request, wait, play a fixed number of actions, repeat."""
    rate = RateKeeper(cfg.fps)
    while True:
        obs = get_observation(robot, cfg)
        t0 = time.perf_counter()
        actions = policy.get_action(obs)
        logging.info(f"Inference round trip: {(time.perf_counter() - t0) * 1000:.0f} ms")

        rate.next_tick = time.perf_counter()
        for i, action in enumerate(actions[: cfg.action_horizon]):
            send(robot, action, cfg, f"action[{i}]")
            rate.wait()


def run_async(robot, policy: So100Adapter, cfg: EvalConfig):
    """
    Play the current chunk at cfg.fps while the next one is fetched in the background.

    Every control step has a global index `step`. A chunk requested with an
    observation captured at step s is "anchored" at s: its action k is meant for
    step s + k. When it arrives we keep playing it at index (step - s), which
    skips the actions that would have run while the request was in flight.

    Only the background worker touches the PolicyClient (its ZMQ socket isn't
    thread-safe). Only this thread touches the robot (one serial bus).
    """
    executor = ThreadPoolExecutor(max_workers=1)

    def fetch(obs):
        t0 = time.perf_counter()
        actions = policy.get_action(obs)
        return actions, time.perf_counter() - t0

    period = 1.0 / cfg.fps

    # First chunk: nothing to play yet, so wait for it.
    chunk, latency = executor.submit(fetch, get_observation(robot, cfg)).result()
    chunk_start = 0
    latency_ema = latency
    logging.info(f"First inference round trip: {latency * 1000:.0f} ms, chunk length {len(chunk)}")

    step = 0
    pending: Future | None = None
    pending_start = 0
    stalled_steps = 0
    n_requests = 0
    rate = RateKeeper(cfg.fps)

    while True:
        # (1) Switch to a newly arrived chunk.
        if pending is not None and pending.done():
            new_chunk, latency = pending.result()  # re-raises server/network errors
            pending = None
            n_requests += 1
            latency_ema = 0.7 * latency_ema + 0.3 * latency
            skipped = step - pending_start
            if skipped >= len(new_chunk):
                logging.warning(
                    f"Chunk arrived too late to use ({latency * 1000:.0f} ms, "
                    f"{skipped} steps); requesting another"
                )
            else:
                chunk, chunk_start = new_chunk, pending_start
            if n_requests % 30 == 0:
                logging.info(
                    f"Inference round trip: last {latency * 1000:.0f} ms, "
                    f"avg {latency_ema * 1000:.0f} ms; stalled steps so far: {stalled_steps}"
                )

        idx = step - chunk_start

        # (2) Request the next chunk early enough that it arrives around the
        # time we've played cfg.action_horizon actions of the current one.
        latency_steps = math.ceil(latency_ema / period) + 1
        if pending is None and idx >= cfg.action_horizon - latency_steps:
            pending = executor.submit(fetch, get_observation(robot, cfg))
            pending_start = step

        # (3) Play the action for this step, or hold position if we've run out.
        if idx < len(chunk):
            send(robot, chunk[idx], cfg, f"step {step} chunk[{idx}]")
        else:
            if stalled_steps == 0 or idx == len(chunk):
                logging.warning(
                    "Ran out of actions before the next chunk arrived; holding position. "
                    f"Avg round trip is {latency_ema * 1000:.0f} ms but a chunk only lasts "
                    f"{len(chunk) * period * 1000:.0f} ms."
                )
            stalled_steps += 1

        step += 1
        rate.wait()


# =============================================================================
# Main
# =============================================================================


@draccus.wrap()
def eval(cfg: EvalConfig):
    """
    Main entry point for real-robot policy evaluation.
    """
    init_logging()
    logging.info(pformat(asdict(cfg)))

    # -------------------------------------------------------------------------
    # 1. Initialize Robot Hardware
    # -------------------------------------------------------------------------
    robot = make_robot_from_config(cfg.robot)
    robot.connect()

    log_say("Initializing robot", cfg.play_sounds, blocking=True)

    # -------------------------------------------------------------------------
    # 2. Initialize Policy Wrapper + Client
    # -------------------------------------------------------------------------
    policy_client = PolicyClient(host=cfg.policy_host, port=cfg.policy_port)
    policy = So100Adapter(policy_client, jpeg_quality=cfg.jpeg_quality)

    log_say(
        f'Policy ready with instruction: "{cfg.lang_instruction}"',
        cfg.play_sounds,
        blocking=True,
    )

    # -------------------------------------------------------------------------
    # 3. Main real-time control loop
    # -------------------------------------------------------------------------
    if cfg.async_inference:
        run_async(robot, policy, cfg)
    else:
        run_sync(robot, policy, cfg)


if __name__ == "__main__":
    eval()
