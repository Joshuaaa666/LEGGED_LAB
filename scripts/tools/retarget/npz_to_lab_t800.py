"""Convert whole_body_tracking T800 .npz motion files to legged_lab .pkl format.

The whole_body_tracking .npz produced by csv_to_npz.py contains:
    fps            : int scalar stored as 1-element array
    joint_pos      : (N, 25)  T800 joint positions in T800_SDK order
    joint_vel      : (N, 25)
    body_pos_w     : (N, 30, 3)  world-frame body positions (T800_BODY_NAMES order)
    body_quat_w    : (N, 30, 4)  wxyz
    body_lin_vel_w : (N, 30, 3)
    body_ang_vel_w : (N, 30, 3)

The legged_lab .pkl requires:
    fps            : int
    root_pos       : (N, 3)   root position in world frame
    root_rot       : (N, 4)   root quaternion in (w, x, y, z) format
    dof_pos        : (N, 25)  joint positions
    loop_mode      : int      0 = clamp, 1 = wrap
    key_body_pos   : (N, 6, 3) world-frame positions of 6 key bodies

Usage:
    python scripts/tools/retarget/npz_to_lab_t800.py \\
        --input  /path/to/motion_50hz.npz \\
        --output source/legged_lab/legged_lab/data/MotionData/t800/amp/motion_name \\
        --loop wrap

    # Batch convert a whole directory:
    for f in /path/to/*.npz; do
        python scripts/tools/retarget/npz_to_lab_t800.py \\
            --input "$f" \\
            --output source/legged_lab/legged_lab/data/MotionData/t800/amp/$(basename "$f" .npz) \\
            --loop wrap
    done
"""

import argparse
import pickle
from pathlib import Path

import numpy as np

# T800 body names (30 links), same order as serial_t800.urdf DFS export.
T800_BODY_NAMES = [
    "LINK_BASE",
    "LINK_HIP_PITCH_L",
    "LINK_HIP_ROLL_L",
    "LINK_HIP_YAW_L",
    "LINK_KNEE_PITCH_L",
    "LINK_ANKLE_PITCH_L",
    "LINK_ANKLE_ROLL_L",
    "LINK_FOOT_L",
    "LINK_HIP_PITCH_R",
    "LINK_HIP_ROLL_R",
    "LINK_HIP_YAW_R",
    "LINK_KNEE_PITCH_R",
    "LINK_ANKLE_PITCH_R",
    "LINK_ANKLE_ROLL_R",
    "LINK_FOOT_R",
    "LINK_TORSO_YAW",
    "LINK_SHOULDER_PITCH_L",
    "LINK_SHOULDER_ROLL_L",
    "LINK_SHOULDER_YAW_L",
    "LINK_ELBOW_PITCH_L",
    "LINK_ELBOW_YAW_L",
    "LINK_WRIST_END_L",
    "LINK_SHOULDER_PITCH_R",
    "LINK_SHOULDER_ROLL_R",
    "LINK_SHOULDER_YAW_R",
    "LINK_ELBOW_PITCH_R",
    "LINK_ELBOW_YAW_R",
    "LINK_WRIST_END_R",
    "LINK_HEAD_PITCH",
    "LINK_HEAD_YAW",
]

# 6 key body names that must match KEY_BODY_NAMES in t800_amp_env_cfg.py
KEY_BODY_NAMES = [
    "LINK_ANKLE_ROLL_L",
    "LINK_ANKLE_ROLL_R",
    "LINK_WRIST_END_L",
    "LINK_WRIST_END_R",
    "LINK_SHOULDER_ROLL_L",
    "LINK_SHOULDER_ROLL_R",
]

LOOP_MODE = {"clamp": 0, "wrap": 1}


def convert(input_path: Path, output_path: Path, loop_mode: str) -> None:
    data = np.load(input_path)

    fps = int(data["fps"][0]) if data["fps"].ndim > 0 else int(data["fps"])
    body_pos_w  = data["body_pos_w"]   # (N, 30, 3)
    body_quat_w = data["body_quat_w"]  # (N, 30, 4)  wxyz
    joint_pos   = data["joint_pos"]    # (N, 25)

    # root state = body index 0 (LINK_BASE)
    root_pos = body_pos_w[:, 0, :]   # (N, 3)
    root_rot = body_quat_w[:, 0, :]  # (N, 4) already wxyz

    # key body positions
    key_indices = [T800_BODY_NAMES.index(n) for n in KEY_BODY_NAMES]
    key_body_pos = body_pos_w[:, key_indices, :]  # (N, 6, 3)

    out = {
        "fps":          fps,
        "root_pos":     root_pos.astype(np.float32),
        "root_rot":     root_rot.astype(np.float32),
        "dof_pos":      joint_pos.astype(np.float32),
        "loop_mode":    LOOP_MODE[loop_mode],
        "key_body_pos": key_body_pos.astype(np.float32),
    }

    output_path = output_path.with_suffix(".pkl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(out, f)

    print(f"[OK] {input_path.name}  →  {output_path}")
    print(f"     frames={root_pos.shape[0]}  fps={fps}  loop={loop_mode}")
    print(f"     dof_pos shape : {joint_pos.shape}")
    print(f"     key_body_pos  : {key_body_pos.shape}")


def main():
    parser = argparse.ArgumentParser(description="Convert T800 .npz → legged_lab .pkl")
    parser.add_argument("--input",  required=True, help="Path to input .npz file")
    parser.add_argument("--output", required=True, help="Output path (without extension)")
    parser.add_argument(
        "--loop", default="wrap", choices=["clamp", "wrap"],
        help="Loop mode: wrap (cyclic) or clamp (play once)"
    )
    args = parser.parse_args()

    convert(Path(args.input), Path(args.output), args.loop)


if __name__ == "__main__":
    main()
