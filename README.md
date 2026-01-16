# Newton Contact Model Validation

Contact model validation experiments for [Newton](https://github.com/newton-physics/newton) physics engine.

![Grasping Force Investigation](experiments/grasping_force_investigation/runs/hydroelastic_pen_2026-01-16_18-14-37/simulation.gif)

## Setup

```bash
git clone --recursive https://github.com/liuyangdh/newton-contact-validation.git
cd newton-contact-validation
uv sync
```

**Newton version**: [`4510337`](https://github.com/newton-physics/newton/commit/4510337a3a5a840225d55c17945455bae49e00ec) (beta-0.2.0 + 71 commits)

## Current Investigation

- **[Grasping Force Investigation](experiments/grasping_force_investigation/)** - Comparing contact force behavior across Newton's contact models (hydroelastic, point) and MuJoCo native contacts.
