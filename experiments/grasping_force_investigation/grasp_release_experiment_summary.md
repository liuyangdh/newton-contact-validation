# Pen Grasp Experiment Summary

*Yang Liu ([yang.liuu@epfl.ch](mailto:yang.liuu@epfl.ch)) — January 16, 2026*

---

## Summary

This experiment investigates contact forces for a Franka Panda gripper grasping a pen across three contact models: Newton Hydroelastic, Newton Point Contact, and MuJoCo.

**Key Results:**
1. Newton's 3rd law is satisfied for all contact modes
2. Hydroelastic: pen contacts both finger pad (force contribution 54%) and body (force contribution 46%); MuJoCo: pen contacts pad only
3. Newton Point Contact fails to grasp the pen
4. **Open issues**: (a) Force direction is unexpected - Z (vertical) dominates instead of Y (grip direction); (b) Hydroelastic force is highly oscillatory

---

## Experiment Setup

### Overview

Three contact models are compared:

1. **Newton Hydroelastic** - SDF-based continuous contact model
2. **Newton Point Contact** - Discrete point contact model
3. **MuJoCo (mujoco_warp)** - MuJoCo's native contact solver

### Simulation Configuration

Based on [example_robot_panda_hydro.py](https://github.com/newton-physics/newton/blob/main/newton/examples/robot/example_robot_panda_hydro.py).

- **Robot**: Franka Panda arm with parallel-jaw gripper
- **Object**: Pen (capsule shape)
  - Radius: 5 mm
  - Length: 140 mm
  - Density: 1000 kg/m³ (default)
  - Mass: ~11.5 grams
- **Finger pads**: Custom mesh gripper pads attached to fingers (oval-shaped)
- **Finger**: Box-shaped body where pad is installed
- **Table**: Box mesh as support surface

### Experiment Protocol

The experiment runs 2 loops of grasp-release cycles:
1. **Loop 1 (With Pen)**: Gripper closes on pen, holds, then opens
2. **Loop 2 (Gripper Only)**: Same motion without pen contact

### Contact Model Parameters

| Parameter | Hydroelastic | Point Contact | MuJoCo |
|-----------|-------------|---------------|--------|
| ke (stiffness) | k_hydro=1.0e+11 | 1.0e+05 | 1.0e+05 |
| kd (damping) | - | 1.0e+03 | 1.0e+03 |
| mu (friction) | 0.5 | 0.5 | 0.5 |
| joint_ke | 500.0 | 500.0 | 500.0 |
| joint_kd | 100.0 | 100.0 | 100.0 |

### Geometry Representation

| Mode | Finger Body (URDF) | Finger Pad (added mesh) | Object |
|------|-------------------|------------------------|--------|
| Hydroelastic | Original mesh | Original mesh (SDF) | Primitive (capsule/box) |
| Point Contact | Original mesh | Convex hull | Primitive (capsule/box) |
| MuJoCo | Original mesh | Convex hull | Primitive (capsule/box) |

**Note**: Point contact in Newton requires convex hull approximation for finger pad. Without this, the simulation becomes unstable (robot "tears apart"). Object primitives (pen=capsule, cube=box) work directly.

### Force Measurement Method

Normal force is measured using Newton's `SensorContact` class:

1. **Sensor Setup**: Multiple `SensorContact` instances are created:
   - **Finger Sensors**: Measure force ON finger FROM all contacts (includes pen in Loop 1, finger-to-finger in Loop 2)
   - **Pen Sensors**: Measure force ON pen FROM each finger (should satisfy Newton's 3rd law)
2. **Contact Extraction**: At each timestep, `populate_contacts()` extracts contact data from the solver
3. **Force Evaluation**: `sensor.eval(contacts)` computes forces on the sensing shapes
4. **Force Computation**: The net force vector is obtained via `sensor.net_force.numpy()`, summed across all sensing shapes

#### Sensor Groups

| Sensor | Sensing Shapes | Counterpart Shapes | Measures |
|--------|---------------|-------------------|----------|
| `left_sensor` | Left finger (pad + body) | All | Force ON left finger FROM all contacts |
| `right_sensor` | Right finger (pad + body) | All | Force ON right finger FROM all contacts |
| `left_from_pen_sensor` | Left finger (pad + body) | Pen | Force ON left finger FROM pen only |
| `right_from_pen_sensor` | Right finger (pad + body) | Pen | Force ON right finger FROM pen only |
| `object_from_left_sensor` | Pen | Left finger (pad + body) | Force ON pen FROM left finger |
| `object_from_right_sensor` | Pen | Right finger (pad + body) | Force ON pen FROM right finger |
| `object_from_left_pad_sensor` | Pen | Left pad only | Force ON pen FROM left pad |
| `object_from_right_pad_sensor` | Pen | Right pad only | Force ON pen FROM right pad |
| `object_from_left_body_sensor` | Pen | Left body only (URDF) | Force ON pen FROM left finger body |
| `object_from_right_body_sensor` | Pen | Right body only (URDF) | Force ON pen FROM right finger body |
| `pen_total_sensor` | Pen | Both fingers (all shapes) | Total force ON pen FROM both fingers |


**Sanity Check**: `obj_from_left = obj_from_left_pad + obj_from_left_body` (pen force comes from both pad and finger body)

**Newton's 3rd Law Verification**: `left_from_pen + obj_from_left = 0` and `right_from_pen + obj_from_right = 0`

---

## Results

### Plot Config
- **Coordinate System**: X = along palm, Y = gripper closing direction (grip force), Z = vertical
- **Loop 1 (With Pen)**: Finger sensors measure pen-to-finger forces
- **Loop 2 (Gripper Only)**: Finger sensors measure finger-to-finger contact forces (no pen present)

### Newton Hydroelastic Contact
![Hydroelastic Results](runs/hydroelastic_pen_2026-01-16_18-14-37/force_profile.png)

**Observations:**
- Force magnitude is highly oscillatory (0-40N range with large spikes)
- **Z force is dominant**: Left Z = -19 N, Right Z = +21 N (opposite signs, nearly cancel)
- Y force (grip direction) is small: +/-0.1 N (unexpected - should be the grip force)
- X force (along palm): +/-0.2 N (expected ~0)
- ~163 contact points per finger (dense SDF sampling)

### Newton Point Contact
![Point Contact Results](runs/point_pen_2026-01-16_18-19-46/force_profile.png)

**Observations:**
- ~128 contact points per finger
- **Issue**: Cannot grasp the object at all (zero force during hold period)
- Simulation runs noticeably slower

### MuJoCo (mujoco_warp)
![MuJoCo Results](runs/mujoco_pen_2026-01-16_18-21-07/force_profile.png)

**Observations:**
- Force magnitude is smooth and stable (0-15N range)
- **Z force is dominant**: Left Z = -9.4 N, Right Z = +9.3 N (opposite signs)
- Y force (grip direction) is small: +/-0.05 N (unexpected - should be the grip force)
- X force (along palm): ~1.5 N (expected ~0)
- Only ~2 contact points per finger
- **Issue**: Cannot hold the pen still, keeps pivoting in hand

---

## Verification (Stable Hold Period, t=4.9-5.9s)

### 1. Newton's 3rd Law Verification

Check: `force_on_finger_from_pen + force_on_pen_from_finger = 0`

Using pen-only finger sensors (`left_from_pen_sensor`, `right_from_pen_sensor`) paired with pen sensors (`obj_from_left_sensor`, `obj_from_right_sensor`).

| Mode | Left Finger Sum (X, Y, Z) | Right Finger Sum (X, Y, Z) |
|------|---------------------------|----------------------------|
| Hydroelastic | 0.000, 0.000, 0.000 | 0.000, 0.000, 0.000 |
| Point | 0.000, 0.000, 0.000 | 0.000, 0.000, 0.000 |
| MuJoCo | 0.000, 0.000, 0.000 | 0.000, 0.000, 0.000 |

**Result**: Newton's 3rd law satisfied for all contact modes.

### 2. Pad vs Body Force Breakdown

Check: `obj_from_left = obj_from_left_pad + obj_from_left_body`

During stable hold (4.9-5.9s), force ON pen FROM left finger:

| Mode | Total | From PAD | From BODY |
|------|-------|----------|-----------|
| Hydroelastic | 19.58 N | 10.56 N (54%) | 9.03 N (46%) |
| MuJoCo | 9.48 N | 9.48 N (100%) | 0.00 N (0%) |

**Result**: Vector sum `pad + body = total` holds exactly for both modes. Hydroelastic contacts both pad and finger body, while MuJoCo only contacts the pad.

### 3. Gravity Balance

Check: Total contact force on pen (Z component) should equal pen weight to maintain static equilibrium.

**Pen weight**: 0.113 N (upward force needed to balance gravity)

#### Force on Pen from Each Finger

| Mode | Finger | X (N) | Y (N) | Z (N) |
|------|--------|-------|-------|-------|
| Hydroelastic | Left | +0.16 | +0.09 | -19.58 |
| Hydroelastic | Right | -0.30 | -0.08 | +23.33 |
| MuJoCo | Left | +1.28 | +0.04 | -9.39 |
| MuJoCo | Right | +1.68 | +0.02 | +9.31 |
| Point | - | 0.00 | 0.00 | 0.00 (no grasp) |

#### Total Force on Pen (Sum of Both Fingers)

| Mode | X (N) | Y (N) | Z (N) | Expected Z | Status |
|------|-------|-------|-------|------------|--------|
| Hydroelastic | -0.14 | +0.01 | **+3.75** | +0.11 | ~34x pen weight |
| MuJoCo | +2.96 | +0.05 | **-0.08** | +0.11 | Wrong sign |
| Point | 0.00 | 0.00 | 0.00 | +0.11 | No grasp |

**Observations:**
- **Hydroelastic**: Z force (+3.75 N) is ~34x expected pen weight (+0.11 N)
- **MuJoCo**: Z force is negative (-0.08 N) instead of positive, may be due to pen pivoting
- **Point**: Zero contact force confirms failed grasp

---

## Open Issues

### 1. Unexpected Force Direction

**Coordinate System**: X = along palm, Y = gripper closing direction, Z = vertical

**Problem**: Z force is the dominant component, but Y (grip direction) should be dominant:
- Hydroelastic: Z = +/-19-21 N, Y = +/-0.1 N, X = +/-0.2 N
- MuJoCo: Z = +/-9 N, Y = +/-0.05 N, X = +/-1.5 N

**Expected** for horizontal grasp:
- Y force (grip direction) should be the dominant grip force
- X force (along palm) should be ~0
- Z force (vertical) should only balance pen weight (~0.1 N total)

**Observed**: Z force is ~100-200x larger than Y force.

**Possible causes**:
1. **Sensor frame ambiguity**: `SensorContact` may report forces in a local frame (e.g., contact normal frame) rather than world frame. There is no documentation on the measurement coordinate system.
2. **Contact geometry issue**: Contacts may be forming on top/bottom of pen rather than sides.
3. **Finger orientation**: The gripper fingers may not be aligned as expected.

**Action needed**: Investigate `SensorContact` implementation to understand the force measurement frame.

### 2. Newton Point Contact Failure

Point contact mode cannot establish pen contact during hold period, even with convex hull approximation enabled. May need different contact parameters.

### 3. Hydroelastic Force Variance

Force variance (std ~2.5 N) is high relative to pen weight (0.11 N). Possible causes:
- Contact point chattering (contacts appearing/disappearing rapidly)
- Is contact from both finger body and finger pad desired?

---

## Future Work

1. **Resolve force direction issue** - Investigate why Z force dominates instead of Y (grip direction):
   - Check `SensorContact` coordinate frame (world vs local)
   - Visualize contact points to verify they form on pen sides, not top/bottom
   - Verify finger/gripper orientation in simulation

2. **Run basic validation experiments from literature** - https://ieeexplore.ieee.org/document/10612225, e.g. block sticking-sliding on ground

3. **Change pen mass to investigate tangential force**:
   - Current pen mass: ~11.5g (density=1000 kg/m3)
   - Try heavier pen (e.g., 200 g, F_gravity = 2 N)
   - Compare measured tangential force vs expected gravity component
