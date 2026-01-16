# Grasping Force Investigation - Usage Guide

## Overview

The `grasp_release.py` script simulates a Franka Panda gripper grasping and releasing a pen object. It measures contact forces during the grasp cycle for calibration against experimental load cell data.

## Quick Start

```bash
# Run with Newton hydroelastic contact 
uv run python experiments/grasping_force_investigation/grasp_release.py --contact-mode hydroelastic --headless

# Run with visualization
uv run python experiments/grasping_force_investigation/grasp_release.py --contact-mode hydroelastic

# Run from a saved config
uv run python experiments/grasping_force_investigation/grasp_release.py --config runs/hydroelastic_pen_2026-01-16_13-31-11/config.json --headless
```

## Command Line Arguments

### Core Options

| Argument | Default | Description |
|----------|---------|-------------|
| `--headless` | False | Run without visualization (data collection mode) |
| `--config` | None | Path to JSON config file (overrides other args) |
| `--output-dir` | Auto | Output directory (default: `runs/{mode}_{timestamp}/`) |
| `--no-save` | False | Skip saving outputs |
| `--no-plot` | False | Skip showing/saving the plot |
| `--record` | False | Record simulation to MP4 video (requires display) |

### Contact Mode

| Argument | Default | Description |
|----------|---------|-------------|
| `--contact-mode` | `hydroelastic` | Contact model: `hydroelastic`, `point`, or `mujoco` |

Contact modes:
- **hydroelastic**: Newton SDF-based continuous contact (>100 contact points)
- **point**: Newton point contacts (>100 contact points)
- **mujoco**: MuJoCo native collision detection (1-3 contact points)

### Contact Parameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--k-hydro` | `1e11` | Hydroelastic stiffness |
| `--mu` | `0.5` | Friction coefficient |
| `--contact-ke` | `1e5` | Point/MuJoCo contact stiffness |
| `--contact-kd` | `1e3` | Point/MuJoCo contact damping |

### Gripper PD Gains

| Argument | Default | Description |
|----------|---------|-------------|
| `--ke` | `500.0` | Gripper joint P-gain |
| `--kd` | `100.0` | Gripper joint D-gain |

## Output Structure

Each run creates a timestamped directory under `runs/`:

```
runs/
└──hydroelastic_pen_2026-01-16_13-31-11/
    ├── config.json       # Experiment configuration
    ├── force_data.csv    # Raw force data (all timesteps)
    └── force_profile.png # Force profile visualization
```

### config.json

Full experiment configuration for reproducibility:

```json
{
  "contact_mode": "mujoco",
  "k_hydro": 100000000000.0,
  "mu": 0.5,
  "contact_ke": 100000.0,
  "contact_kd": 1000.0,
  "grip_closed": 1.0,
  "grip_loose": 0.76,
  "grip_open": 0.0,
  "joint_target_ke": 500.0,
  "joint_target_kd": 100.0,
  "fps": 50,
  "sim_substeps": 20,
  ...
}
```

## Experiment Protocol
The experiment runs 2 grasp-release loops:

1. **Loop 0 (With Pen)**: Gripper closes on pen, lifts, holds, then releases
2. **Loop 1 (Gripper Only)**: Same motion without pen contact

**Notes:**
- Video recording requires a display (opens OpenGL window)
- Saves `simulation.mp4` to the output directory
- Uses ffmpeg for video encoding (must be installed)
- Close the viewer window to finish recording and save the video
