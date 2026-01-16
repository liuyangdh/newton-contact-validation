"""
Gripper Release Experiment

Based on panda_hydro example: robot grasps object from table, lifts, then releases.
Measures normal force profile during gripper opening for calibration against
experimental load cell data.

FSM Waypoints:
1. Rest position (gripper open) - start position above object
2. Grasp position (gripper open) - move down to object
3. Grasp position (gripper closed) - close gripper on object
4. Rest position (gripper closed) - lift object
5. Rest position (gripper loose) - loosen grip
6. Rest position (gripper open) - fully release

Parameters to tune:
- k_hydro: Hydroelastic contact stiffness
- mu: Friction coefficient
- gripper_close_target: Closed grip position (grasp_pos=1.0 → 0.0m)
- gripper_open_target: Open grip position (no_grasp_pos=0.0 → 0.06m)
- joint_target_ke: Gripper joint PD P-gain
- joint_target_kd: Gripper joint PD D-gain

Usage:
    # With visualization (default)
    uv run python experiments/gripper_normal_force_calibration/gripper_release.py

    # Headless (data collection only)
    uv run python experiments/gripper_normal_force_calibration/gripper_release.py --headless

    # Parameter sweep
    uv run python experiments/gripper_normal_force_calibration/gripper_release.py --k-hydro 1e10 --mu 0.5 --headless
"""

import copy
import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum

import matplotlib.pyplot as plt
import numpy as np
import warp as wp
from pxr import Usd

import newton
import newton.examples
import newton.ik as ik
import newton.usd
import newton.utils
from newton import Contacts
from newton.geometry import SDFHydroelasticConfig, create_box_mesh
from newton.sensors import SensorContact, populate_contacts


class VideoRecorder:
    """Records OpenGL frames to MP4 video by piping directly to ffmpeg (fast)."""

    def __init__(self, output_path: str, fps: int = 50):
        self.output_path = output_path
        self.fps = fps
        self.width = None  # Determined from viewport on first frame
        self.height = None
        self.frame_count = 0
        self._gl_imported = False
        self._ffmpeg_proc = None

    def _start_ffmpeg(self):
        """Start ffmpeg process for piped input."""
        cmd = [
            'ffmpeg', '-y',
            '-f', 'rawvideo',
            '-vcodec', 'rawvideo',
            '-pix_fmt', 'rgb24',
            '-s', f'{self.width}x{self.height}',
            '-r', str(self.fps),
            '-i', '-',  # Read from stdin
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-crf', '23',
            '-preset', 'fast',  # Faster encoding
            self.output_path
        ]
        try:
            self._ffmpeg_proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE
            )
            return True
        except FileNotFoundError:
            print("ffmpeg not found - cannot record video")
            return False

    def capture_frame(self):
        """Capture current OpenGL framebuffer and pipe to ffmpeg."""
        if not self._gl_imported:
            from OpenGL.GL import GL_RGB, GL_UNSIGNED_BYTE, GL_VIEWPORT, glReadPixels, glGetIntegerv
            self._glReadPixels = glReadPixels
            self._glGetIntegerv = glGetIntegerv
            self._GL_RGB = GL_RGB
            self._GL_UNSIGNED_BYTE = GL_UNSIGNED_BYTE
            self._GL_VIEWPORT = GL_VIEWPORT
            self._gl_imported = True

        # Get viewport size on first frame
        if self.width is None:
            viewport = self._glGetIntegerv(self._GL_VIEWPORT)
            self.width = viewport[2]
            self.height = viewport[3]
            print(f"Video recording: {self.width}x{self.height} @ {self.fps}fps")

        # Start ffmpeg on first frame
        if self._ffmpeg_proc is None:
            if not self._start_ffmpeg():
                return

        # Read pixels from OpenGL framebuffer
        pixels = self._glReadPixels(0, 0, self.width, self.height, self._GL_RGB, self._GL_UNSIGNED_BYTE)

        # Flip vertically (OpenGL is bottom-up) using numpy for speed
        frame = np.frombuffer(pixels, dtype=np.uint8).reshape(self.height, self.width, 3)
        frame = np.flipud(frame)

        # Pipe to ffmpeg
        try:
            self._ffmpeg_proc.stdin.write(frame.tobytes())
            self.frame_count += 1
        except BrokenPipeError:
            print("ffmpeg pipe broken - stopping recording")
            self._ffmpeg_proc = None

    def save(self):
        """Finalize and save the video."""
        if self._ffmpeg_proc is None:
            if self.frame_count == 0:
                print("No frames recorded")
            return False

        # Close stdin to signal end of input
        self._ffmpeg_proc.stdin.close()
        _, stderr = self._ffmpeg_proc.communicate()

        if self._ffmpeg_proc.returncode == 0:
            print(f"Video saved to: {self.output_path} ({self.frame_count} frames)")
            return True
        else:
            print(f"ffmpeg error: {stderr.decode()}")
            return False

    def __del__(self):
        if self._ffmpeg_proc is not None and self._ffmpeg_proc.poll() is None:
            self._ffmpeg_proc.stdin.close()
            self._ffmpeg_proc.wait()


class ContactMode(Enum):
    """Contact detection modes."""
    HYDROELASTIC = "hydroelastic"  # Newton SDF-based hydroelastic (many distributed contacts)
    POINT = "point"                # Newton feature-based point contacts (few discrete contacts)
    MUJOCO = "mujoco"              # MuJoCo native collision detection


class ObjectType(Enum):
    """Object types for grasping."""
    PEN = "pen"      # Capsule (cylinder with hemispherical ends)
    CUBE = "cube"    # Box


def quat_to_vec4(q: wp.quat) -> wp.vec4:
    """Convert a quaternion to a vec4."""
    return wp.vec4(q[0], q[1], q[2], q[3])


@wp.kernel
def broadcast_ik_solution_kernel(
    ik_solution: wp.array2d(dtype=wp.float32),
    joint_targets: wp.array2d(dtype=wp.float32),
    gripper_value: float,
):
    world_idx = wp.tid()
    for j in range(7):
        joint_targets[world_idx, j] = ik_solution[0, j]
    joint_targets[world_idx, 7] = gripper_value
    joint_targets[world_idx, 8] = gripper_value


@dataclass
class ExperimentConfig:
    """Configuration for gripper release experiment."""

    # Contact mode
    contact_mode: ContactMode = ContactMode.HYDROELASTIC

    # Object type
    object_type: ObjectType = ObjectType.PEN

    # Contact parameters (hydroelastic)
    k_hydro: float = 1e11
    mu: float = 0.5

    # Contact parameters (point contact)
    contact_ke: float = 1e5  # Point contact stiffness
    contact_kd: float = 1e3  # Point contact damping

    # Gripper grip values (0.0 = closed/0m, 1.0 = open/0.06m)
    # These map to actual gripper position via: gripper_value = 0.06 * (1 - grip_value)
    grip_closed: float = 1.0   # Fully closed (0.0m gap)
    grip_loose: float = 0.76   # Slightly loose (like panda_hydro)
    grip_open: float = 0.0     # Fully open (0.06m gap)

    # PD gains for gripper joints
    joint_target_ke: float = 500.0
    joint_target_kd: float = 100.0

    # Simulation parameters
    fps: int = 50
    sim_substeps: int = 20
    collide_substeps: int = 1

    # Waypoint durations (seconds)
    approach_time: float = 1.0   # Move from rest to grasp position
    grasp_time: float = 1.0      # Close gripper
    lift_time: float = 1.0       # Lift to rest position
    hold_time: float = 3.0       # Hold at rest (steady state force) - longer for stabilization
    loosen_time: float = 0.5     # Loosen grip (key transition)
    release_time: float = 0.5    # Fully open gripper
    post_release_time: float = 0.5  # Continue recording after release

    # Number of loops (2 = grasp+drop pen, then gripper only)
    num_loops: int = 2

    def to_dict(self) -> dict:
        """Convert config to dictionary for JSON serialization."""
        d = asdict(self)
        d['contact_mode'] = self.contact_mode.value  # Convert enum to string
        d['object_type'] = self.object_type.value    # Convert enum to string
        return d

    @classmethod
    def from_dict(cls, d: dict) -> 'ExperimentConfig':
        """Create config from dictionary (e.g., loaded from JSON)."""
        d = d.copy()
        if 'contact_mode' in d:
            d['contact_mode'] = ContactMode(d['contact_mode'])
        if 'object_type' in d:
            d['object_type'] = ObjectType(d['object_type'])
        return cls(**d)

    @classmethod
    def from_json(cls, path: str) -> 'ExperimentConfig':
        """Load config from JSON file."""
        with open(path, 'r') as f:
            return cls.from_dict(json.load(f))

    def save_json(self, path: str):
        """Save config to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


def create_output_dir(config: ExperimentConfig, base_dir: str = None) -> str:
    """Create timestamped output directory for experiment results.

    Args:
        config: Experiment configuration
        base_dir: Base directory for runs (default: runs/ in experiment dir)

    Returns:
        Path to created output directory
    """
    if base_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        base_dir = os.path.join(script_dir, 'runs')

    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    dir_name = f"{config.contact_mode.value}_{config.object_type.value}_{timestamp}"
    output_dir = os.path.join(base_dir, dir_name)

    os.makedirs(output_dir, exist_ok=True)
    return output_dir


@dataclass
class ExperimentData:
    """Recorded data from experiment."""

    time: list = field(default_factory=list)
    # Force magnitudes (legacy - magnitude of summed force vector)
    left_finger_force: list = field(default_factory=list)
    right_finger_force: list = field(default_factory=list)
    # Force vectors (3D)
    left_finger_force_vec: list = field(default_factory=list)
    right_finger_force_vec: list = field(default_factory=list)
    # Force decomposition (projected onto finger normal)
    # Normal force: component perpendicular to finger face (grasping direction, positive = pushing into object)
    # Tangential force: component parallel to finger face (friction/shear)
    left_finger_normal_force: list = field(default_factory=list)
    left_finger_tangent_force: list = field(default_factory=list)
    right_finger_normal_force: list = field(default_factory=list)
    right_finger_tangent_force: list = field(default_factory=list)
    # Contact counts
    left_finger_contacts: list = field(default_factory=list)
    right_finger_contacts: list = field(default_factory=list)
    gripper_position_cmd: list = field(default_factory=list)  # Commanded position
    gripper_position_meas: list = field(default_factory=list)  # Measured position (from state)
    penetration_depth: list = field(default_factory=list)  # Max penetration from contact solver (negative = penetration)
    phase: list = field(default_factory=list)
    loop: list = field(default_factory=list)  # Which loop (0=with pen, 1=gripper only)
    # Debug: finger normal directions (for verifying decomposition)
    left_finger_normal_dir: list = field(default_factory=list)  # 3D unit vector
    right_finger_normal_dir: list = field(default_factory=list)  # 3D unit vector
    # Object sensor: force ON object FROM each finger (should be opposite to finger sensor by Newton's 3rd law)
    obj_force_from_left_vec: list = field(default_factory=list)  # 3D vector
    obj_force_from_right_vec: list = field(default_factory=list)  # 3D vector
    # Pad vs body breakdown: force ON object FROM pad only vs body only
    obj_from_left_pad_vec: list = field(default_factory=list)  # 3D vector (from pad mesh)
    obj_from_right_pad_vec: list = field(default_factory=list)  # 3D vector (from pad mesh)
    obj_from_left_body_vec: list = field(default_factory=list)  # 3D vector (from URDF finger body)
    obj_from_right_body_vec: list = field(default_factory=list)  # 3D vector (from URDF finger body)
    # Combined pen sensor: total force ON pen FROM both fingers
    pen_total_force_vec: list = field(default_factory=list)  # 3D vector
    # Newton's 3rd law verification: force ON finger FROM pen only
    left_from_pen_vec: list = field(default_factory=list)  # 3D vector
    right_from_pen_vec: list = field(default_factory=list)  # 3D vector


class GripperReleaseExperiment:
    """Gripper release experiment based on panda_hydro for force profile calibration."""

    def __init__(self, config: ExperimentConfig, viewer=None, video_recorder: VideoRecorder = None):
        self.config = config
        self.viewer = viewer
        self.video_recorder = video_recorder
        self.headless = viewer is None
        self.data = ExperimentData()
        self.num_worlds = 1

        self.fps = config.fps
        self.frame_dt = 1.0 / config.fps
        self.sim_substeps = config.sim_substeps
        self.collide_substeps = config.collide_substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0

        self._build_model()
        self._setup_solver()
        self._setup_ik()
        self._setup_waypoints()
        self._setup_contact_sensors()

        # Set up viewer if provided
        if self.viewer is not None:
            self.viewer.set_model(self.model)
            self.viewer.picking_enabled = False
            if hasattr(self.viewer, "renderer"):
                self.viewer.set_camera(wp.vec3(0.5, 0.0, 0.5), -15, -140)

        # Capture CUDA graphs for performance
        self.capture()
        self.capture_ik()

    def _build_model(self):
        """Build the simulation model - faithfully based on panda_hydro."""
        cfg = self.config
        use_hydroelastic = cfg.contact_mode == ContactMode.HYDROELASTIC

        # Shape config depends on contact mode
        if use_hydroelastic:
            shape_cfg = newton.ModelBuilder.ShapeConfig(
                k_hydro=cfg.k_hydro,
                mu=cfg.mu,
                sdf_max_resolution=64,
                is_hydroelastic=True,
                sdf_narrow_band_range=(-0.01, 0.01),
                contact_margin=0.01,
                torsional_friction=0.0,
                rolling_friction=0.0,
            )
        else:
            # Point contact or MuJoCo native
            shape_cfg = newton.ModelBuilder.ShapeConfig(
                is_hydroelastic=False,
                contact_margin=0.01,
                mu=cfg.mu,
                ke=cfg.contact_ke,
                kd=cfg.contact_kd,
            )

        builder = newton.ModelBuilder()
        builder.default_shape_cfg = shape_cfg

        # Load Panda arm - same position as panda_hydro
        builder.add_urdf(
            newton.utils.download_asset("franka_emika_panda") / "urdf/fr3_franka_hand.urdf",
            xform=wp.transform((-0.5, -0.5, 0.05), wp.quat_identity()),
            enable_self_collisions=False,
            parse_visuals_as_colliders=True,
        )

        # Find finger vs non-finger shapes
        finger_body_indices = {
            builder.body_key.index("fr3_leftfinger"),
            builder.body_key.index("fr3_rightfinger"),
            builder.body_key.index("fr3_hand"),
        }
        non_finger_shape_indices = []
        for shape_idx, body_idx in enumerate(builder.shape_body):
            if body_idx not in finger_body_indices:
                non_finger_shape_indices.append(shape_idx)
                # Disable hydroelastic flag on non-finger shapes (for hydroelastic mode)
                if use_hydroelastic:
                    builder.shape_flags[shape_idx] &= ~newton.ShapeFlags.HYDROELASTIC

        # Approximate non-finger URDF meshes with convex hulls (same for all modes)
        # This keeps finger collision geometry intact for accurate grasping
        builder.approximate_meshes(
            method="convex_hull", shape_indices=non_finger_shape_indices, keep_visual_shapes=True
        )

        # Initial arm configuration - same as panda_hydro
        init_q = [
            -3.6802115e-03,
            2.3901723e-02,
            3.6804110e-03,
            -2.3683236e00,
            -1.2918962e-04,
            2.3922248e00,
            7.8549200e-01,
        ]
        builder.joint_q[:9] = [*init_q, 0.05, 0.05]  # Gripper open initially
        builder.joint_target_pos[:9] = [*init_q, 1.0, 1.0]

        # Set PD gains
        builder.joint_target_ke[:9] = [500.0] * 9
        builder.joint_target_kd[:9] = [100.0] * 9
        # Override gripper PD gains from config
        builder.joint_target_ke[7:9] = [cfg.joint_target_ke] * 2
        builder.joint_target_kd[7:9] = [cfg.joint_target_kd] * 2
        builder.joint_effort_limit[:7] = [80.0] * 7
        builder.joint_effort_limit[7:9] = [20.0] * 2
        builder.joint_armature[:7] = [0.1] * 7
        builder.joint_armature[7:9] = [0.5] * 2

        # Store finger body indices for later
        self.left_finger_body_idx = builder.body_key.index("fr3_leftfinger")
        self.right_finger_body_idx = builder.body_key.index("fr3_rightfinger")

        # Add gripper pads - same as panda_hydro
        pad_asset_path = newton.utils.download_asset("manipulation_objects/pad")
        pad_stage = Usd.Stage.Open(str(pad_asset_path / "model.usda"))
        pad_mesh = newton.usd.get_mesh(
            pad_stage.GetPrimAtPath("/root/Model/Model"),
            load_normals=True,
            face_varying_normal_conversion="vertex_splitting",
        )
        pad_scale = newton.usd.get_scale(pad_stage.GetPrimAtPath("/root/Model"))
        # NOTE: The -π rotation around X causes pad surfaces to face -Z (downward)
        # This means contact forces appear in Z instead of Y (the squeeze direction)
        # The original panda_hydro example uses this orientation, so keeping it for consistency
        pad_xform = wp.transform(
            wp.vec3(0.0, 0.005, 0.045),
            wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -np.pi),
        )
        pad_shape_idx_start = len(builder.shape_body)
        builder.add_shape_mesh(
            body=self.left_finger_body_idx, mesh=pad_mesh, xform=pad_xform, scale=pad_scale, cfg=shape_cfg
        )
        builder.add_shape_mesh(
            body=self.right_finger_body_idx, mesh=pad_mesh, xform=pad_xform, scale=pad_scale, cfg=shape_cfg
        )
        pad_shape_indices = list(range(pad_shape_idx_start, len(builder.shape_body)))
        # Save pad shape indices for contact sensor filtering
        self.left_pad_shape_idx = pad_shape_idx_start
        self.right_pad_shape_idx = pad_shape_idx_start + 1

        # For point contact/MuJoCo, also approximate pad meshes with convex hulls
        # Point contact requires convex shapes for stability
        if not use_hydroelastic:
            builder.approximate_meshes(
                method="convex_hull", shape_indices=pad_shape_indices, keep_visual_shapes=True
            )

        # Table - same as panda_hydro
        box_size = 0.05
        table_half_extents = (box_size * 2, box_size * 2, box_size)
        table_vertices, table_indices = create_box_mesh(table_half_extents, duplicate_vertices=True)
        table_mesh = newton.Mesh(table_vertices, table_indices)
        builder.add_shape_mesh(
            body=-1,
            mesh=table_mesh,
            xform=wp.transform(wp.vec3(0.08, -0.5, box_size), wp.quat_identity()),
            cfg=shape_cfg,
        )

        # Object to manipulate - depends on object_type config
        object_cfg = copy.deepcopy(shape_cfg)

        if self.config.object_type == ObjectType.PEN:
            # Pen object - same as panda_hydro
            # Capsule shape with default density=1000 kg/m³
            # Volume = π*r²*length + (4/3)*π*r³ ≈ 1.15e-5 m³
            # Mass ≈ 0.0115 kg (11.5 grams)
            radius = 0.005  # 5 mm
            length = 0.14   # 140 mm
            self.object_pos = [0.0, -0.5, 2 * box_size + radius + 0.001]
            object_xform = wp.transform(
                wp.vec3(self.object_pos),
                wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), np.pi / 2),
            )
            self.object_body_local = builder.add_body(xform=object_xform, key="object")
            builder.add_shape_capsule(body=self.object_body_local, radius=radius, half_height=length / 2, cfg=object_cfg)
            self.grasping_offset = [-0.03, 0.0, 0.13]

        elif self.config.object_type == ObjectType.CUBE:
            # Cube object - same as panda_hydro cube scene
            # Box shape with default density=1000 kg/m³
            # Volume = size³ = 0.04³ = 6.4e-5 m³
            # Mass ≈ 0.064 kg (64 grams)
            size = 0.04  # 40 mm
            self.object_pos = [0.0, -0.5, 2 * box_size + 0.5 * size]
            object_xform = wp.transform(wp.vec3(self.object_pos), wp.quat_identity())
            self.object_body_local = builder.add_body(xform=object_xform, key="object")
            builder.add_shape_box(body=self.object_body_local, hx=size / 2, hy=size / 2, hz=size / 2, cfg=object_cfg)
            self.grasping_offset = [0.03, 0.0, 0.14]

        # Build model for IK (single world)
        self.model_single = copy.deepcopy(builder).finalize()

        # Store bodies per world before replication
        self.bodies_per_world = builder.body_count

        # Build final scene with ground plane
        scene = newton.ModelBuilder()
        scene.replicate(builder, self.num_worlds)
        scene.add_ground_plane()

        self.model = scene.finalize()
        self.device = self.model.device

        # Initialize states
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        # Find finger shapes for contact sensors
        self._find_finger_shapes()

    def _find_finger_shapes(self):
        """Find shape indices for left and right fingers, separating pad vs body shapes."""
        shape_body = self.model.shape_body.numpy()
        self.left_finger_shapes = []
        self.right_finger_shapes = []
        self.left_finger_body_shapes = []  # URDF body shapes only (no pad)
        self.right_finger_body_shapes = []  # URDF body shapes only (no pad)

        for shape_idx, body_idx in enumerate(shape_body):
            if body_idx == self.left_finger_body_idx:
                self.left_finger_shapes.append(shape_idx)
                if shape_idx != self.left_pad_shape_idx:
                    self.left_finger_body_shapes.append(shape_idx)
            elif body_idx == self.right_finger_body_idx:
                self.right_finger_shapes.append(shape_idx)
                if shape_idx != self.right_pad_shape_idx:
                    self.right_finger_body_shapes.append(shape_idx)

        print(f"Left finger shapes: {self.left_finger_shapes} (pad={self.left_pad_shape_idx}, body={self.left_finger_body_shapes})")
        print(f"Right finger shapes: {self.right_finger_shapes} (pad={self.right_pad_shape_idx}, body={self.right_finger_body_shapes})")

    def _setup_solver(self):
        """Set up collision pipeline and solver based on contact mode."""
        cfg = self.config
        use_mujoco_contacts = cfg.contact_mode == ContactMode.MUJOCO

        # Collision pipeline depends on contact mode
        self.show_isosurface = self.viewer is not None and hasattr(self.viewer, "renderer")

        if cfg.contact_mode == ContactMode.MUJOCO:
            # MuJoCo handles collision internally
            self.collision_pipeline = None
            self.contacts = None
        elif cfg.contact_mode == ContactMode.HYDROELASTIC:
            # Newton hydroelastic collision
            sdf_hydroelastic_config = SDFHydroelasticConfig(
                output_contact_surface=self.show_isosurface,
                sticky_contacts=0.0,
            )
            self.collision_pipeline = newton.CollisionPipelineUnified.from_model(
                self.model,
                reduce_contacts=True,
                rigid_contact_max=500,
                broad_phase_mode=newton.BroadPhaseMode.EXPLICIT,
                sdf_hydroelastic_config=sdf_hydroelastic_config,
            )
            self.contacts = self.model.collide(self.state_0, collision_pipeline=self.collision_pipeline)
        else:
            # Newton point contact collision
            self.collision_pipeline = newton.CollisionPipelineUnified.from_model(
                self.model,
                reduce_contacts=True,
                rigid_contact_max=500,
                broad_phase_mode=newton.BroadPhaseMode.EXPLICIT,
                sdf_hydroelastic_config=None,
            )
            self.contacts = self.model.collide(self.state_0, collision_pipeline=self.collision_pipeline)

        # MuJoCo solver
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            use_mujoco_contacts=use_mujoco_contacts,
            solver="newton",
            integrator="implicitfast",
            cone="elliptic",
            njmax=1000,
            nconmax=1000,
            iterations=15,
            ls_iterations=100,
            ls_parallel=True,
            impratio=1000.0,
        )

        # Control
        self.control = self.model.control()
        self.joint_target_shape = self.control.joint_target_pos.reshape((self.num_worlds, -1)).shape
        self.joint_targets_2d = wp.zeros(self.joint_target_shape, dtype=wp.float32)
        wp.copy(self.control.joint_target_pos[:9], self.model.joint_q[:9])

    def _setup_ik(self):
        """Set up inverse kinematics - same as panda_hydro."""
        # Initialize state for IK
        self.state_ik = self.model_single.state()
        newton.eval_fk(self.model_single, self.model.joint_q, self.model.joint_qd, self.state_ik)

        self.ee_index = 10
        body_q_np = self.state_ik.body_q.numpy()
        self.ee_tf = wp.transform(*body_q_np[self.ee_index])

        # Position objective
        self.pos_obj = ik.IKPositionObjective(
            link_index=self.ee_index,
            link_offset=wp.vec3(0.0, 0.0, 0.0),
            target_positions=wp.array([wp.transform_get_translation(self.ee_tf)], dtype=wp.vec3),
        )

        # Rotation objective
        self.rot_obj = ik.IKRotationObjective(
            link_index=self.ee_index,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=wp.array([quat_to_vec4(wp.transform_get_rotation(self.ee_tf))], dtype=wp.vec4),
        )

        # Joint limit objective
        self.obj_joint_limits = ik.IKJointLimitObjective(
            joint_limit_lower=self.model_single.joint_limit_lower,
            joint_limit_upper=self.model_single.joint_limit_upper,
        )

        # Variables the solver will update
        self.joint_q_ik = wp.array(self.model_single.joint_q, shape=(1, self.model_single.joint_coord_count))

        self.ik_iters = 24
        self.ik_solver = ik.IKSolver(
            model=self.model_single,
            n_problems=1,
            objectives=[self.pos_obj, self.rot_obj, self.obj_joint_limits],
            lambda_initial=0.1,
            jacobian_mode=ik.IKJacobianMode.ANALYTIC,
        )

    def _setup_waypoints(self):
        """Set up waypoints for the FSM - based on panda_hydro but without cup."""
        cfg = self.config

        self.time_in_waypoint = 0.0
        self.current_waypoint = 0
        self.current_loop = 0
        self.experiment_done = False

        self.z_rest = 0.5
        grasping_pos = wp.vec3(self.object_pos) + wp.vec3(self.grasping_offset)
        resting_pos = wp.vec3([grasping_pos[0], grasping_pos[1], self.z_rest])

        grasp_pos = cfg.grip_closed     # 1.0 = closed
        loose_pos = cfg.grip_loose      # 0.76 = slightly loose
        no_grasp_pos = cfg.grip_open    # 0.0 = open
        rot_hand = 0.0

        # Waypoints: [position, duration, grip_value, rotation]
        # Note: grip interpolates from current waypoint to NEXT waypoint during duration
        # FSM: approach -> grasp -> lift -> hold -> release (linear open)
        self.waypoints = [
            # 1. Start at rest position, gripper open
            [resting_pos, cfg.approach_time, no_grasp_pos, rot_hand],
            # 2. Move down to grasping position, gripper still open
            [grasping_pos, cfg.grasp_time, no_grasp_pos, rot_hand],
            # 3. At grasping position, close gripper
            [grasping_pos, cfg.lift_time, grasp_pos, rot_hand],
            # 4. Lift to rest position, gripper stays closed
            [resting_pos, cfg.hold_time, grasp_pos, rot_hand],
            # 5. End of hold, gripper still closed (next WP triggers opening)
            [resting_pos, cfg.loosen_time + cfg.release_time, grasp_pos, rot_hand],
            # 6. At rest position, fully open
            [resting_pos, cfg.post_release_time, no_grasp_pos, rot_hand],
        ]

        print(f"Waypoints configured:")
        for i, wp_data in enumerate(self.waypoints):
            print(f"  {i}: pos={wp_data[0]}, dur={wp_data[1]:.1f}s, grip={wp_data[2]:.2f}")

    def _setup_contact_sensors(self):
        """Set up contact sensors for both gripper fingers and the object."""
        # Contacts object for sensor
        self.sensor_contacts = Contacts(0, 0)

        # Find shapes belonging to the object body (needed for counterpart filtering)
        shape_body = self.model.shape_body.numpy()
        self.object_shapes = [i for i, b in enumerate(shape_body) if b == self.object_body_local]
        print(f"Object shapes: {self.object_shapes}")

        # Left finger sensor - force ON left finger FROM all contacts
        # (includes pen in Loop 1, finger-to-finger in Loop 2)
        self.left_sensor = SensorContact(
            self.model,
            sensing_obj_shapes=[self.model.shape_key[i] for i in self.left_finger_shapes],
            include_total=False,
            verbose=False,
        )

        # Right finger sensor - force ON right finger FROM all contacts
        self.right_sensor = SensorContact(
            self.model,
            sensing_obj_shapes=[self.model.shape_key[i] for i in self.right_finger_shapes],
            include_total=False,
            verbose=False,
        )

        # Force on object from left finger
        self.object_from_left_sensor = SensorContact(
            self.model,
            sensing_obj_shapes=[self.model.shape_key[i] for i in self.object_shapes],
            counterpart_shapes=[self.model.shape_key[i] for i in self.left_finger_shapes],
            include_total=False,
            verbose=False,
        )

        # Force on object from right finger
        self.object_from_right_sensor = SensorContact(
            self.model,
            sensing_obj_shapes=[self.model.shape_key[i] for i in self.object_shapes],
            counterpart_shapes=[self.model.shape_key[i] for i in self.right_finger_shapes],
            include_total=False,
            verbose=False,
        )

        # Force on object from pad only (to verify pad vs body contact)
        self.object_from_left_pad_sensor = SensorContact(
            self.model,
            sensing_obj_shapes=[self.model.shape_key[i] for i in self.object_shapes],
            counterpart_shapes=[self.model.shape_key[self.left_pad_shape_idx]],
            include_total=False,
            verbose=False,
        )
        self.object_from_right_pad_sensor = SensorContact(
            self.model,
            sensing_obj_shapes=[self.model.shape_key[i] for i in self.object_shapes],
            counterpart_shapes=[self.model.shape_key[self.right_pad_shape_idx]],
            include_total=False,
            verbose=False,
        )

        # Force on object from finger body only (URDF shapes, no pad)
        self.object_from_left_body_sensor = SensorContact(
            self.model,
            sensing_obj_shapes=[self.model.shape_key[i] for i in self.object_shapes],
            counterpart_shapes=[self.model.shape_key[i] for i in self.left_finger_body_shapes],
            include_total=False,
            verbose=False,
        )
        self.object_from_right_body_sensor = SensorContact(
            self.model,
            sensing_obj_shapes=[self.model.shape_key[i] for i in self.object_shapes],
            counterpart_shapes=[self.model.shape_key[i] for i in self.right_finger_body_shapes],
            include_total=False,
            verbose=False,
        )

        # Combined pen sensor: total force ON pen FROM both fingers
        all_finger_shapes = self.left_finger_shapes + self.right_finger_shapes
        self.pen_total_sensor = SensorContact(
            self.model,
            sensing_obj_shapes=[self.model.shape_key[i] for i in self.object_shapes],
            counterpart_shapes=[self.model.shape_key[i] for i in all_finger_shapes],
            include_total=False,
            verbose=False,
        )
        print(f"Pen sensor: sensing {len(self.object_shapes)} object shapes, counterpart {len(all_finger_shapes)} finger shapes")

        # Newton's 3rd law verification sensors: force ON finger FROM pen only
        # These should satisfy: left_from_pen + obj_from_left = 0
        self.left_from_pen_sensor = SensorContact(
            self.model,
            sensing_obj_shapes=[self.model.shape_key[i] for i in self.left_finger_shapes],
            counterpart_shapes=[self.model.shape_key[i] for i in self.object_shapes],
            include_total=False,
            verbose=False,
        )
        self.right_from_pen_sensor = SensorContact(
            self.model,
            sensing_obj_shapes=[self.model.shape_key[i] for i in self.right_finger_shapes],
            counterpart_shapes=[self.model.shape_key[i] for i in self.object_shapes],
            include_total=False,
            verbose=False,
        )

    def capture(self):
        """Capture CUDA graph for simulation."""
        self.graph = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def capture_ik(self):
        """Capture CUDA graph for IK."""
        self.graph_ik = None
        with wp.ScopedCapture() as capture:
            self.ik_solver.step(self.joint_q_ik, self.joint_q_ik, iterations=self.ik_iters)
        self.graph_ik = capture.graph

    def set_joint_targets(self):
        """Update joint targets based on current waypoint - same logic as panda_hydro."""
        self.time_in_waypoint += self.frame_dt

        # Interpolate between waypoints
        t = self.time_in_waypoint / self.waypoints[self.current_waypoint][1]
        next_waypoint = (self.current_waypoint + 1) % len(self.waypoints)
        target_position = self.waypoints[self.current_waypoint][0] * (1 - t) + self.waypoints[next_waypoint][0] * t

        target_angle_z = self.waypoints[self.current_waypoint][-1] * (1 - t) + self.waypoints[next_waypoint][-1] * t
        target_rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), np.pi)
        target_rotation = wp.mul(target_rotation, wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), target_angle_z))

        self.pos_obj.set_target_positions(wp.array([target_position], dtype=wp.vec3))
        self.rot_obj.set_target_rotations(wp.array([quat_to_vec4(target_rotation)], dtype=wp.vec4))

        # Run IK
        if self.graph_ik is not None:
            wp.capture_launch(self.graph_ik)
        else:
            self.ik_solver.step(self.joint_q_ik, self.joint_q_ik, iterations=self.ik_iters)

        # Interpolate gripper value
        t_gripper = self.waypoints[self.current_waypoint][2] * (1 - t) + self.waypoints[next_waypoint][2] * t
        # Convert grip value to actual gripper position: 0.06 * (1 - grip_value)
        # grip=1.0 (closed) -> 0.0m, grip=0.0 (open) -> 0.06m
        gripper_value = 0.06 * (1 - t_gripper)
        self.current_gripper_value = gripper_value

        # Broadcast IK solution to all worlds
        wp.launch(
            broadcast_ik_solution_kernel,
            dim=self.num_worlds,
            inputs=[self.joint_q_ik, self.joint_targets_2d, gripper_value],
        )
        wp.copy(self.control.joint_target_pos, self.joint_targets_2d.flatten())

        # Advance waypoint if duration elapsed
        if self.time_in_waypoint >= self.waypoints[self.current_waypoint][1]:
            old_waypoint = self.current_waypoint
            self.current_waypoint = self.current_waypoint + 1
            self.time_in_waypoint = 0.0

            # Check if we completed a loop
            if self.current_waypoint >= len(self.waypoints):
                self.current_loop += 1
                print(f"t={self.sim_time:.2f}s: Completed loop {self.current_loop}/{self.config.num_loops}")
                if self.current_loop >= self.config.num_loops:
                    self.experiment_done = True
                    print(f"t={self.sim_time:.2f}s: Experiment complete after {self.config.num_loops} loops")
                else:
                    self.current_waypoint = 0  # Start next loop
            else:
                print(f"t={self.sim_time:.2f}s: Waypoint {old_waypoint} -> {self.current_waypoint}")

    def simulate(self):
        """Run simulation substeps."""
        self.state_0.clear_forces()
        self.state_1.clear_forces()

        for i in range(self.sim_substeps):
            # Skip collision if MuJoCo handles it internally
            if i % self.collide_substeps == 0 and self.collision_pipeline is not None:
                self.contacts = self.model.collide(self.state_0, collision_pipeline=self.collision_pipeline)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _get_finger_inward_normal(self, force_vec: np.ndarray) -> np.ndarray:
        """Get the contact normal direction from the force vector.

        For a stable grasp, the contact force is mostly normal to the contact surface.
        We use the force direction as an estimate of the contact normal direction.
        The "inward" normal points from finger toward object, which is opposite to
        the force direction (since force is reaction from object pushing on finger).

        Args:
            force_vec: The 3D force vector on this finger

        Returns:
            Unit normal vector pointing from finger toward object (grasping direction)
        """
        force_mag = np.linalg.norm(force_vec)
        if force_mag < 1e-6:
            # No force, return arbitrary direction
            return np.array([0.0, 0.0, 1.0])

        # Force points from object toward finger (reaction force)
        # Inward normal points from finger toward object (opposite)
        return -force_vec / force_mag

    def _record_data(self):
        """Record contact force data."""
        # Debug: print coordinate frame info once during hold phase
        if not hasattr(self, '_debug_printed') and self.current_waypoint == 3 and self.current_loop == 0:
            self._debug_printed = True
            gravity = self.model.gravity.numpy()[0]
            body_q = self.state_0.body_q.numpy()
            left_pos = body_q[self.left_finger_body_idx][:3]
            right_pos = body_q[self.right_finger_body_idx][:3]
            pen_pos = body_q[self.object_body_local][:3]
            print(f"\n=== Coordinate Frame Debug ===")
            print(f"Gravity: ({gravity[0]:.2f}, {gravity[1]:.2f}, {gravity[2]:.2f})")
            print(f"Pen body pos (from body_q): ({pen_pos[0]:.3f}, {pen_pos[1]:.3f}, {pen_pos[2]:.3f})")
            # Also check pen initial position for comparison
            print(f"Pen initial pos (config): {self.object_pos}")
            print(f"Pen radius=0.005, so pen top Z = pen_center_Z + 0.005")
            print(f"Left finger pos: ({left_pos[0]:.3f}, {left_pos[1]:.3f}, {left_pos[2]:.3f})")
            print(f"Right finger pos: ({right_pos[0]:.3f}, {right_pos[1]:.3f}, {right_pos[2]:.3f})")
            diff = right_pos - left_pos
            print(f"Finger-to-finger: ({diff[0]:.3f}, {diff[1]:.3f}, {diff[2]:.3f})")
            # Pad geometry analysis
            pad_offset_z = -0.045  # after -pi rotation around X
            pad_mesh_z_extent = 0.03  # from mesh analysis
            pad_origin_z = left_pos[2] + pad_offset_z
            pad_bottom_z = pad_origin_z - pad_mesh_z_extent
            pen_top_z = pen_pos[2] + 0.005
            print(f"Pad origin Z = finger_Z + offset = {left_pos[2]:.3f} + {pad_offset_z} = {pad_origin_z:.3f}")
            print(f"Pad bottom Z = {pad_bottom_z:.3f}, Pen top Z = {pen_top_z:.3f}")
            print(f"Gap (pad_bottom - pen_top) = {pad_bottom_z - pen_top_z:.3f} m")
            # Print raw contact normals from solver, grouped by finger
            populate_contacts(self.sensor_contacts, self.solver)
            n_contacts = self.sensor_contacts.rigid_contact_count.numpy()[0]
            print(f"Contact count: {n_contacts}")
            # Print contact separation (dist) if available
            if hasattr(self.sensor_contacts, 'separation'):
                separations = self.sensor_contacts.separation.numpy()[:n_contacts]
                print(f"Contact separations (dist): {separations}")
                print(f"  (negative = penetration, positive = gap within margin)")
            # Print shape geometry info
            if hasattr(self.model, 'shape_type'):
                shape_types = self.model.shape_type.numpy()
                print(f"\nNewton shape geometry types (GeoType enum):")
                # Correct GeoType enum from newton/geometry/types.py:
                # PLANE=0, (1=invalid), SPHERE=2, CAPSULE=3, CYLINDER=4, CONE=5, BOX=6, MESH=7, SDF=8, ELLIPSOID=9, CONVEX_MESH=10
                geo_names = {0: 'PLANE', 2: 'SPHERE', 3: 'CAPSULE', 4: 'CYLINDER', 5: 'CONE',
                             6: 'BOX', 7: 'MESH', 8: 'SDF', 9: 'ELLIPSOID', 10: 'CONVEX_MESH'}
                for i, st in enumerate(shape_types[:min(len(shape_types), 30)]):
                    name = geo_names.get(int(st), f'UNKNOWN({st})')
                    print(f"  Shape {i}: type={int(st)} ({name})")
            # Print MuJoCo geom types and margins if using MuJoCo solver
            if hasattr(self.solver, 'mjw_model'):
                if hasattr(self.solver.mjw_model, 'geom_type'):
                    mj_geom_types = self.solver.mjw_model.geom_type.numpy()
                    mj_geo_names = {0: 'PLANE', 2: 'SPHERE', 3: 'CAPSULE', 4: 'ELLIPSOID',
                                    5: 'CYLINDER', 6: 'BOX', 7: 'MESH'}
                    print(f"\nMuJoCo geom types:")
                    for i, gt in enumerate(mj_geom_types[:min(len(mj_geom_types), 30)]):
                        name = mj_geo_names.get(int(gt), f'UNKNOWN({gt})')
                        print(f"  Geom {i}: {name}")
                if hasattr(self.solver.mjw_model, 'geom_margin'):
                    margins = self.solver.mjw_model.geom_margin.numpy()
                    print(f"\nMuJoCo geom margins: {margins[0] if len(margins.shape) > 1 else margins}")
                    print(f"  (contacts detected when dist < sum of margins)")
                # Print MuJoCo geom positions and rotations
                if hasattr(self.solver, 'mjw_data') and hasattr(self.solver.mjw_data, 'geom_xpos'):
                    geom_xpos = self.solver.mjw_data.geom_xpos.numpy()
                    geom_xmat = self.solver.mjw_data.geom_xmat.numpy() if hasattr(self.solver.mjw_data, 'geom_xmat') else None
                    print(f"\nMuJoCo geom world positions (from mjw_data.geom_xpos):")
                    for i in range(min(len(geom_xpos[0]), 16)):
                        pos = geom_xpos[0, i]
                        print(f"  Geom {i}: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
                    # Print rotation matrices for pads (geom 12, 14)
                    if geom_xmat is not None:
                        print(f"\nGeom rotation matrices (pad geoms 12, 14):")
                        for geom_idx in [12, 14]:
                            mat = geom_xmat[0, geom_idx]
                            # Compute where local Z=-0.03 maps to in world frame
                            local_bottom = np.array([0, 0, -0.03])
                            world_bottom = mat @ local_bottom + geom_xpos[0, geom_idx]
                            local_top = np.array([0, 0, 0.03])
                            world_top = mat @ local_top + geom_xpos[0, geom_idx]
                            print(f"  Geom {geom_idx} rotation matrix:")
                            print(f"    Row 0: ({mat[0,0]:.3f}, {mat[0,1]:.3f}, {mat[0,2]:.3f})")
                            print(f"    Row 1: ({mat[1,0]:.3f}, {mat[1,1]:.3f}, {mat[1,2]:.3f})")
                            print(f"    Row 2: ({mat[2,0]:.3f}, {mat[2,1]:.3f}, {mat[2,2]:.3f})")
                            print(f"    Local Z=-0.03 → World: ({world_bottom[0]:.3f}, {world_bottom[1]:.3f}, {world_bottom[2]:.3f})")
                            print(f"    Local Z=+0.03 → World: ({world_top[0]:.3f}, {world_top[1]:.3f}, {world_top[2]:.3f})")
                # Print pen geom (15) size
                if hasattr(self.solver.mjw_model, 'geom_size'):
                    geom_size = self.solver.mjw_model.geom_size.numpy()
                    print(f"\nMuJoCo geom sizes:")
                    print(f"  Geom 15 (pen/CAPSULE) size: {geom_size[0, 15]}")
                    print(f"    (for capsule: size[0]=radius, size[1]=half-length, size[2]=unused)")
                    print(f"  Geom 12 (left pad/MESH) size: {geom_size[0, 12]}")
                    print(f"  Geom 14 (right pad/MESH) size: {geom_size[0, 14]}")
                # Print mesh vertex bounds for pad meshes (geom 12 and 14)
                if hasattr(self.solver.mjw_model, 'mesh_vert'):
                    mesh_vert = self.solver.mjw_model.mesh_vert.numpy()
                    mesh_vertadr = self.solver.mjw_model.mesh_vertadr.numpy() if hasattr(self.solver.mjw_model, 'mesh_vertadr') else None
                    mesh_vertnum = self.solver.mjw_model.mesh_vertnum.numpy() if hasattr(self.solver.mjw_model, 'mesh_vertnum') else None
                    geom_dataid = self.solver.mjw_model.geom_dataid.numpy() if hasattr(self.solver.mjw_model, 'geom_dataid') else None
                    print(f"\nMesh vertex data:")
                    print(f"  Total vertices: {len(mesh_vert)}")
                    if mesh_vertadr is not None and geom_dataid is not None:
                        for geom_idx in [12, 14, 15]:  # Pads and pen
                            if geom_idx < len(geom_dataid):
                                mesh_id = geom_dataid[geom_idx]
                                if mesh_id >= 0 and mesh_id < len(mesh_vertadr):
                                    adr = mesh_vertadr[mesh_id]
                                    num = mesh_vertnum[mesh_id] if mesh_vertnum is not None else 0
                                    verts = mesh_vert[adr:adr+num]
                                    z_vals = verts[:, 2] if len(verts) > 0 else []
                                    print(f"  Geom {geom_idx} mesh {mesh_id}: {num} verts, Z range [{min(z_vals):.4f}, {max(z_vals):.4f}]")
            if n_contacts > 0 and hasattr(self.sensor_contacts, 'normal'):
                normals = self.sensor_contacts.normal.numpy()[:n_contacts]
                pairs = self.sensor_contacts.pair.numpy()[:n_contacts]
                positions = self.sensor_contacts.position.numpy()[:n_contacts] if hasattr(self.sensor_contacts, 'position') else None
                # Get finger shape indices (stored during setup)
                left_shapes = set(self.left_finger_shapes)
                right_shapes = set(self.right_finger_shapes)
                # Group contacts by finger with detailed info
                left_contacts, right_contacts = [], []
                finger_to_finger = 0
                for i in range(n_contacts):
                    s0, s1 = pairs[i]
                    in_left = s0 in left_shapes or s1 in left_shapes
                    in_right = s0 in right_shapes or s1 in right_shapes
                    pos = positions[i] if positions is not None else None
                    info = {'normal': normals[i], 'pos': pos, 's0': s0, 's1': s1}
                    if in_left and not in_right:
                        left_contacts.append(info)
                    elif in_right and not in_left:
                        right_contacts.append(info)
                    elif in_left and in_right:
                        finger_to_finger += 1
                print(f"Finger-to-finger contacts: {finger_to_finger}")
                # Print individual contact details (first few)
                print(f"\nLeft finger contacts ({len(left_contacts)}):")
                for i, c in enumerate(left_contacts[:3]):
                    n = c['normal']
                    p = c['pos']
                    pos_str = f"pos=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})" if p is not None else "pos=N/A"
                    print(f"  [{i}] shapes=({c['s0']}, {c['s1']}), normal=({n[0]:.3f}, {n[1]:.3f}, {n[2]:.3f}), {pos_str}")
                print(f"\nRight finger contacts ({len(right_contacts)}):")
                for i, c in enumerate(right_contacts[:3]):
                    n = c['normal']
                    p = c['pos']
                    pos_str = f"pos=({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})" if p is not None else "pos=N/A"
                    print(f"  [{i}] shapes=({c['s0']}, {c['s1']}), normal=({n[0]:.3f}, {n[1]:.3f}, {n[2]:.3f}), {pos_str}")
                # Print summary
                if left_contacts:
                    avg = np.mean([c['normal'] for c in left_contacts], axis=0)
                    print(f"\nLeft avg normal: ({avg[0]:.3f}, {avg[1]:.3f}, {avg[2]:.3f})")
                if right_contacts:
                    avg = np.mean([c['normal'] for c in right_contacts], axis=0)
                    print(f"Right avg normal: ({avg[0]:.3f}, {avg[1]:.3f}, {avg[2]:.3f})")
            # Also print force vectors (evaluated below but we need to print here for debug)
            populate_contacts(self.sensor_contacts, self.solver)
            self.left_sensor.eval(self.sensor_contacts)
            self.right_sensor.eval(self.sensor_contacts)
            self.object_from_left_sensor.eval(self.sensor_contacts)
            self.object_from_right_sensor.eval(self.sensor_contacts)
            self.pen_total_sensor.eval(self.sensor_contacts)
            left_f = np.sum(self.left_sensor.net_force.numpy(), axis=(0, 1))
            right_f = np.sum(self.right_sensor.net_force.numpy(), axis=(0, 1))
            obj_left_f = np.sum(self.object_from_left_sensor.net_force.numpy(), axis=(0, 1))
            obj_right_f = np.sum(self.object_from_right_sensor.net_force.numpy(), axis=(0, 1))
            pen_total_f = np.sum(self.pen_total_sensor.net_force.numpy(), axis=(0, 1))
            print(f"\nForce ON finger FROM object:")
            print(f"  Left:  ({left_f[0]:.3f}, {left_f[1]:.3f}, {left_f[2]:.3f}) N")
            print(f"  Right: ({right_f[0]:.3f}, {right_f[1]:.3f}, {right_f[2]:.3f}) N")
            print(f"\nForce ON object FROM finger (should be opposite):")
            print(f"  From left:  ({obj_left_f[0]:.3f}, {obj_left_f[1]:.3f}, {obj_left_f[2]:.3f}) N")
            print(f"  From right: ({obj_right_f[0]:.3f}, {obj_right_f[1]:.3f}, {obj_right_f[2]:.3f}) N")
            print(f"\nTotal force ON pen FROM both fingers:")
            print(f"  Pen total: ({pen_total_f[0]:.3f}, {pen_total_f[1]:.3f}, {pen_total_f[2]:.3f}) N")
            print(f"================================\n")

        # Get contacts and evaluate force sensors
        # NOTE: All contact modes use MuJoCo solver, which computes contact forces
        # internally. The contact mode only affects collision detection (Newton vs MuJoCo).
        populate_contacts(self.sensor_contacts, self.solver)

        # Evaluate finger sensors (force ON finger FROM object)
        self.left_sensor.eval(self.sensor_contacts)
        self.right_sensor.eval(self.sensor_contacts)

        # Evaluate object sensors (force ON object FROM each finger)
        self.object_from_left_sensor.eval(self.sensor_contacts)
        self.object_from_right_sensor.eval(self.sensor_contacts)

        # Evaluate pad vs body sensors (to verify where pen force comes from)
        self.object_from_left_pad_sensor.eval(self.sensor_contacts)
        self.object_from_right_pad_sensor.eval(self.sensor_contacts)
        self.object_from_left_body_sensor.eval(self.sensor_contacts)
        self.object_from_right_body_sensor.eval(self.sensor_contacts)

        # Evaluate combined pen sensor (total force ON pen FROM both fingers)
        self.pen_total_sensor.eval(self.sensor_contacts)

        # Evaluate Newton's 3rd law verification sensors (force ON finger FROM pen only)
        self.left_from_pen_sensor.eval(self.sensor_contacts)
        self.right_from_pen_sensor.eval(self.sensor_contacts)

        # Get force vectors from finger sensors
        left_force = self.left_sensor.net_force.numpy()
        right_force = self.right_sensor.net_force.numpy()

        # Sum forces across all sensing shapes to get total force vector
        left_total = np.sum(left_force, axis=(0, 1))  # 3D vector
        right_total = np.sum(right_force, axis=(0, 1))  # 3D vector

        # Get force vectors from object sensors (force on object from each finger)
        obj_from_left = np.sum(self.object_from_left_sensor.net_force.numpy(), axis=(0, 1))
        obj_from_right = np.sum(self.object_from_right_sensor.net_force.numpy(), axis=(0, 1))

        # Get force on object from pad vs body separately
        obj_from_left_pad = np.sum(self.object_from_left_pad_sensor.net_force.numpy(), axis=(0, 1))
        obj_from_right_pad = np.sum(self.object_from_right_pad_sensor.net_force.numpy(), axis=(0, 1))
        obj_from_left_body = np.sum(self.object_from_left_body_sensor.net_force.numpy(), axis=(0, 1))
        obj_from_right_body = np.sum(self.object_from_right_body_sensor.net_force.numpy(), axis=(0, 1))

        # Get total force on pen from both fingers (from combined sensor)
        pen_total = np.sum(self.pen_total_sensor.net_force.numpy(), axis=(0, 1))

        # Get force on finger from pen only (for Newton's 3rd law verification)
        left_from_pen = np.sum(self.left_from_pen_sensor.net_force.numpy(), axis=(0, 1))
        right_from_pen = np.sum(self.right_from_pen_sensor.net_force.numpy(), axis=(0, 1))

        # Legacy: magnitude of force vector
        left_mag = np.linalg.norm(left_total)
        right_mag = np.linalg.norm(right_total)

        # Get finger inward normals from force direction (toward object)
        # For a stable grasp, force is mostly normal, so -force_direction ≈ inward_normal
        left_normal_dir = self._get_finger_inward_normal(left_total)
        right_normal_dir = self._get_finger_inward_normal(right_total)

        # Project force onto finger normal to get normal force (grasping force)
        # Positive = force pushing into object (reaction force from object pushing back on finger)
        # The sensor measures force ON the finger FROM the object
        # When grasping, object pushes back, so force direction is opposite to inward normal
        # Thus: normal_force = -dot(force, inward_normal) to get positive value when grasping
        left_normal_force = -np.dot(left_total, left_normal_dir)
        right_normal_force = -np.dot(right_total, right_normal_dir)

        # Tangential force (friction/shear) is the remainder
        left_tangent_vec = left_total - (-left_normal_force) * left_normal_dir
        right_tangent_vec = right_total - (-right_normal_force) * right_normal_dir
        left_tangent_force = np.linalg.norm(left_tangent_vec)
        right_tangent_force = np.linalg.norm(right_tangent_vec)

        # Count contacts
        n_contacts = self.sensor_contacts.rigid_contact_count.numpy()[0]

        # Get measured gripper position from state (joints 7 and 8 are gripper fingers)
        joint_q = self.state_0.joint_q.numpy()
        gripper_meas = (joint_q[7] + joint_q[8]) / 2.0  # Average of both fingers

        # Get penetration depth from contact solver
        # separation is distance between surfaces: negative = penetration
        max_penetration = 0.0
        if hasattr(self.sensor_contacts, 'separation') and n_contacts > 0:
            separations = self.sensor_contacts.separation.numpy()[:n_contacts]
            # Max penetration is the most negative separation
            max_penetration = -np.min(separations)  # Convert to positive penetration depth

        # Record
        self.data.time.append(self.sim_time)
        # Legacy magnitude
        self.data.left_finger_force.append(left_mag)
        self.data.right_finger_force.append(right_mag)
        # Force vectors
        self.data.left_finger_force_vec.append(left_total.copy())
        self.data.right_finger_force_vec.append(right_total.copy())
        # Force decomposition
        self.data.left_finger_normal_force.append(left_normal_force)
        self.data.left_finger_tangent_force.append(left_tangent_force)
        self.data.right_finger_normal_force.append(right_normal_force)
        self.data.right_finger_tangent_force.append(right_tangent_force)
        # Other data
        self.data.left_finger_contacts.append(n_contacts)
        self.data.right_finger_contacts.append(n_contacts)
        self.data.gripper_position_cmd.append(self.current_gripper_value)
        self.data.gripper_position_meas.append(gripper_meas)
        self.data.penetration_depth.append(max_penetration)
        self.data.phase.append(self.current_waypoint)
        self.data.loop.append(self.current_loop)
        # Debug: finger normal directions
        self.data.left_finger_normal_dir.append(left_normal_dir.copy())
        self.data.right_finger_normal_dir.append(right_normal_dir.copy())
        # Object sensor: force on object from each finger
        self.data.obj_force_from_left_vec.append(obj_from_left.copy())
        self.data.obj_force_from_right_vec.append(obj_from_right.copy())
        # Pad vs body breakdown: force on object from pad only vs body only
        self.data.obj_from_left_pad_vec.append(obj_from_left_pad.copy())
        self.data.obj_from_right_pad_vec.append(obj_from_right_pad.copy())
        self.data.obj_from_left_body_vec.append(obj_from_left_body.copy())
        self.data.obj_from_right_body_vec.append(obj_from_right_body.copy())
        # Combined pen sensor: total force on pen from both fingers
        self.data.pen_total_force_vec.append(pen_total.copy())
        # Newton's 3rd law verification: force on finger from pen only
        self.data.left_from_pen_vec.append(left_from_pen.copy())
        self.data.right_from_pen_vec.append(right_from_pen.copy())

    def step(self):
        """Run one frame - for newton.examples.run compatibility."""
        if self.experiment_done:
            return  # Stop updating after experiment completes

        self.set_joint_targets()

        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        self._record_data()
        self.sim_time += self.frame_dt

    def _render_contact_forces(self):
        """Render contact force vectors as arrows and contact positions as spheres."""
        # Get finger positions from body state
        body_q = self.state_0.body_q.numpy()
        left_pos = body_q[self.left_finger_body_idx][:3]
        right_pos = body_q[self.right_finger_body_idx][:3]

        # Evaluate sensors to get force vectors
        populate_contacts(self.sensor_contacts, self.solver)
        self.left_sensor.eval(self.sensor_contacts)
        self.right_sensor.eval(self.sensor_contacts)

        left_force = np.sum(self.left_sensor.net_force.numpy(), axis=(0, 1))
        right_force = np.sum(self.right_sensor.net_force.numpy(), axis=(0, 1))

        # Scale: 0.01 = 1N shows as 1cm arrow length
        scale = 0.01

        # Build line arrays for force visualization
        starts = wp.array(
            [wp.vec3(*left_pos), wp.vec3(*right_pos)],
            dtype=wp.vec3,
        )
        ends = wp.array(
            [
                wp.vec3(*(left_pos + left_force * scale)),
                wp.vec3(*(right_pos + right_force * scale)),
            ],
            dtype=wp.vec3,
        )
        colors = wp.array(
            [
                wp.vec3(1.0, 0.0, 0.0),  # Left = red
                wp.vec3(0.0, 0.0, 1.0),  # Right = blue
            ],
            dtype=wp.vec3,
        )

        self.viewer.log_lines("/contact_forces", starts, ends, colors, width=0.003)

        # Visualize contact positions as small spheres and normals as arrows
        n_contacts = self.sensor_contacts.rigid_contact_count.numpy()[0]
        if n_contacts > 0 and hasattr(self.sensor_contacts, 'position'):
            contact_positions = self.sensor_contacts.position.numpy()[:n_contacts]
            contact_normals = self.sensor_contacts.normal.numpy()[:n_contacts]
            contact_forces_scalar = self.sensor_contacts.force.numpy()[:n_contacts]

            # Contact position spheres
            points = wp.array([wp.vec3(*p) for p in contact_positions], dtype=wp.vec3)
            radii = wp.array([0.002] * n_contacts, dtype=wp.float32)  # 2mm spheres
            point_colors = wp.array([wp.vec3(1.0, 1.0, 0.0)] * n_contacts, dtype=wp.vec3)  # Yellow
            self.viewer.log_points("/contact_positions", points, radii, point_colors)

            # Contact normal arrows (scaled by force magnitude)
            normal_scale = 0.005  # 1N = 5mm arrow
            normal_starts = []
            normal_ends = []
            normal_colors = []
            for i in range(n_contacts):
                pos = contact_positions[i]
                normal = contact_normals[i]
                force_mag = abs(contact_forces_scalar[i])
                arrow_len = max(0.005, force_mag * normal_scale)  # Min 5mm for visibility
                normal_starts.append(wp.vec3(*pos))
                normal_ends.append(wp.vec3(*(pos + normal * arrow_len)))
                normal_colors.append(wp.vec3(0.0, 1.0, 0.0))  # Green

            if normal_starts:
                self.viewer.log_lines(
                    "/contact_normals",
                    wp.array(normal_starts, dtype=wp.vec3),
                    wp.array(normal_ends, dtype=wp.vec3),
                    wp.array(normal_colors, dtype=wp.vec3),
                    width=0.002,
                )
            else:
                self.viewer.log_lines("/contact_normals", None, None, None)
        else:
            # Clear visualizations when no contacts
            # log_lines handles None gracefully, but log_points doesn't - hide it instead
            self.viewer.log_lines("/contact_normals", None, None, None)
            if hasattr(self.viewer, 'objects') and "/contact_positions" in self.viewer.objects:
                self.viewer.objects["/contact_positions"].hidden = True

    def render(self):
        """Render the current state to the viewer."""
        if self.viewer is None:
            return
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        # Only log contacts if using Newton collision (not MuJoCo native)
        if self.contacts is not None and self.config.contact_mode != ContactMode.MUJOCO:
            self.viewer.log_contacts(self.contacts, self.state_0)
        if self.show_isosurface and self.collision_pipeline is not None:
            self.viewer.log_hydro_contact_surface(
                self.collision_pipeline.get_hydro_contact_surface(), penetrating_only=True
            )

        # Visualize contact forces as arrows
        self._render_contact_forces()

        self.viewer.end_frame()

        # Capture frame for video recording (after end_frame so OpenGL buffer is complete)
        if self.video_recorder is not None:
            self.video_recorder.capture_frame()

    def get_total_time(self):
        """Get total experiment duration for all loops."""
        single_loop_time = sum(wp[1] for wp in self.waypoints)
        return single_loop_time * self.config.num_loops

    def run(self):
        """Run the full experiment (headless mode)."""
        cfg = self.config
        total_time = self.get_total_time()
        n_frames = int(total_time * cfg.fps)

        print(f"Running experiment: {n_frames} frames ({total_time:.2f}s), {cfg.num_loops} loops")
        print(f"  k_hydro: {cfg.k_hydro:.2e}")
        print(f"  mu: {cfg.mu}")
        print(f"  PD gains: ke={cfg.joint_target_ke}, kd={cfg.joint_target_kd}")

        self.current_gripper_value = 0.06  # Initialize for first frame

        for frame in range(n_frames):
            if self.experiment_done:
                break
            self.step()

        print("Experiment complete!")
        return self.data

    def plot_results(self, save_path: str = None):
        """Plot the recorded force profiles."""
        fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)

        time = np.array(self.data.time)
        left_force = np.array(self.data.left_finger_force)
        right_force = np.array(self.data.right_finger_force)
        gripper_cmd = np.array(self.data.gripper_position_cmd)
        gripper_meas = np.array(self.data.gripper_position_meas)
        left_contacts = np.array(self.data.left_finger_contacts)
        right_contacts = np.array(self.data.right_finger_contacts)
        loop = np.array(self.data.loop)

        # Force vector components (X, Y, Z)
        left_force_vec = np.array(self.data.left_finger_force_vec)
        right_force_vec = np.array(self.data.right_finger_force_vec)
        # Force ON finger FROM pen only (for Loop 0)
        left_from_pen_vec = np.array(self.data.left_from_pen_vec)
        right_from_pen_vec = np.array(self.data.right_from_pen_vec)

        cfg = self.config

        # Find loop boundaries
        loop_boundaries = []
        for i in range(1, cfg.num_loops):
            mask = loop == i
            if mask.any():
                loop_boundaries.append(time[mask].min())

        # ===== Plot 1: Force Magnitude (legacy) vs Time =====
        ax = axes[0]
        for t_boundary in loop_boundaries:
            ax.axvline(t_boundary, color='red', linestyle='--', linewidth=2, alpha=0.7)
        for loop_idx in range(cfg.num_loops):
            mask = loop == loop_idx
            if mask.any():
                label_suffix = " (with pen)" if loop_idx == 0 else " (gripper only)"
                linestyle = '-' if loop_idx == 0 else '--'
                alpha = 1.0 if loop_idx == 0 else 0.7
                ax.plot(time[mask], left_force[mask], linestyle=linestyle, alpha=alpha,
                       label=f'Left finger{label_suffix}', linewidth=1.5)
                ax.plot(time[mask], right_force[mask], linestyle=linestyle, alpha=alpha,
                       label=f'Right finger{label_suffix}', linewidth=1.5)
        ax.set_ylabel('Force Magnitude (N)')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        # Title depends on contact mode
        if cfg.contact_mode == ContactMode.HYDROELASTIC:
            params = f'k_hydro={cfg.k_hydro:.1e}, μ={cfg.mu}'
        else:
            params = f'ke={cfg.contact_ke:.1e}, kd={cfg.contact_kd:.1e}, μ={cfg.mu}'
        ax.set_title(f'Gripper Release Force Profile ({cfg.num_loops} loops) - {cfg.contact_mode.value}\n'
                    f'{params}, joint_ke={cfg.joint_target_ke}, joint_kd={cfg.joint_target_kd}')

        # Add loop labels
        if loop_boundaries:
            single_loop_time = sum(wp[1] for wp in self.waypoints)
            for loop_idx in range(cfg.num_loops):
                t_mid = loop_idx * single_loop_time + single_loop_time / 2
                if t_mid < time.max():
                    object_name = cfg.object_type.value.capitalize()
                    label = f"With {object_name}" if loop_idx == 0 else "Gripper Only"
                    ax.text(t_mid, ax.get_ylim()[1] * 0.95, label,
                           ha='center', va='top', fontsize=9, fontweight='bold')

        # ===== Plot 2: Force Components (X, Y, Z) =====
        # Loop 0 (with pen): Force ON finger FROM pen only
        # Loop 1 (gripper only): Force ON finger FROM all contacts
        ax = axes[1]
        for t_boundary in loop_boundaries:
            ax.axvline(t_boundary, color='red', linestyle='--', linewidth=2, alpha=0.7)

        # Loop 0: Force ON finger FROM pen only (solid lines)
        mask0 = loop == 0
        if mask0.any():
            ax.plot(time[mask0], left_from_pen_vec[mask0, 0], 'r-', linewidth=1.5, alpha=0.7, label='Left X (from pen)')
            ax.plot(time[mask0], left_from_pen_vec[mask0, 1], 'g-', linewidth=1.5, alpha=0.7, label='Left Y (from pen)')
            ax.plot(time[mask0], left_from_pen_vec[mask0, 2], 'b-', linewidth=1.5, alpha=0.7, label='Left Z (from pen)')
            ax.plot(time[mask0], right_from_pen_vec[mask0, 0], 'r--', linewidth=1.2, alpha=0.7, label='Right X (from pen)')
            ax.plot(time[mask0], right_from_pen_vec[mask0, 1], 'g--', linewidth=1.2, alpha=0.7, label='Right Y (from pen)')
            ax.plot(time[mask0], right_from_pen_vec[mask0, 2], 'b--', linewidth=1.2, alpha=0.7, label='Right Z (from pen)')
            # Sum for Loop 0
            sum_from_pen = left_from_pen_vec[mask0] + right_from_pen_vec[mask0]
            ax.plot(time[mask0], sum_from_pen[:, 0], 'r-.', linewidth=2.0, alpha=0.6, label='Sum X')
            ax.plot(time[mask0], sum_from_pen[:, 1], 'g-.', linewidth=2.0, alpha=0.6, label='Sum Y')
            ax.plot(time[mask0], sum_from_pen[:, 2], 'b-.', linewidth=2.0, alpha=0.6, label='Sum Z')

        # Loop 1+: Force ON finger FROM all contacts (same style but slightly faded)
        for loop_idx in range(1, cfg.num_loops):
            mask = loop == loop_idx
            if mask.any():
                alpha = 0.5
                ax.plot(time[mask], left_force_vec[mask, 0], 'r-', linewidth=1.5, alpha=alpha)
                ax.plot(time[mask], left_force_vec[mask, 1], 'g-', linewidth=1.5, alpha=alpha)
                ax.plot(time[mask], left_force_vec[mask, 2], 'b-', linewidth=1.5, alpha=alpha)
                ax.plot(time[mask], right_force_vec[mask, 0], 'r--', linewidth=1.2, alpha=alpha)
                ax.plot(time[mask], right_force_vec[mask, 1], 'g--', linewidth=1.2, alpha=alpha)
                ax.plot(time[mask], right_force_vec[mask, 2], 'b--', linewidth=1.2, alpha=alpha)
                # Sum for Loop 1+
                sum_all = left_force_vec[mask] + right_force_vec[mask]
                ax.plot(time[mask], sum_all[:, 0], 'r-.', linewidth=2.0, alpha=0.4)
                ax.plot(time[mask], sum_all[:, 1], 'g-.', linewidth=2.0, alpha=0.4)
                ax.plot(time[mask], sum_all[:, 2], 'b-.', linewidth=2.0, alpha=0.4)

        # Add horizontal line for object weight (expected total Z force on fingers when holding)
        # Pen: ~0.0115 kg, Cube: ~0.064 kg (density=1000 kg/m³)
        if cfg.object_type == ObjectType.PEN:
            object_mass = 0.0115  # kg
        else:  # CUBE
            object_mass = 0.064  # kg
        object_weight = object_mass * 9.81
        ax.axhline(object_weight, color='gray', linestyle=':', linewidth=1.5, alpha=0.8,
                   label=f'Pen weight ({object_weight:.3f} N)')
        ax.axhline(-object_weight, color='gray', linestyle=':', linewidth=1.5, alpha=0.8)
        ax.set_ylabel('Force (N)')
        ax.legend(loc='upper right', fontsize=7, ncol=3)
        ax.grid(True, alpha=0.3)
        ax.set_title('Force ON Finger: Loop 0=FROM Pen, Loop 1+=FROM All (X=red, Y=green, Z=blue; solid=left, dashed=right, dot-dash=sum)')

        # ===== Plot 3: Contact Count =====
        ax = axes[2]
        for t_boundary in loop_boundaries:
            ax.axvline(t_boundary, color='red', linestyle='--', linewidth=2, alpha=0.7)
        ax.plot(time, left_contacts, 'b-', linewidth=1.0, alpha=0.8, label='Left finger contacts')
        ax.plot(time, right_contacts, 'orange', linewidth=1.0, alpha=0.8, label='Right finger contacts')
        ax.set_ylabel('Contact Count')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_title('Number of Contact Points per Finger')

        # ===== Plot 4: Gripper Position (Commanded vs Measured) =====
        ax = axes[3]
        for t_boundary in loop_boundaries:
            ax.axvline(t_boundary, color='red', linestyle='--', linewidth=2, alpha=0.7)
        ax.plot(time, gripper_cmd * 1000, 'b-', linewidth=1.5, label='Commanded')
        ax.plot(time, gripper_meas * 1000, 'g-', linewidth=1.5, label='Measured')
        ax.set_ylabel('Gripper Position (mm)')
        ax.set_xlabel('Time (s)')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_title('Gripper Position: Commanded vs Measured')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"Plot saved to {save_path}")
        plt.show()

        return fig

    def save_csv(self, save_path: str):
        """Save force data to CSV for analysis."""
        import csv

        # Convert force vectors to individual components
        left_force_vecs = np.array(self.data.left_finger_force_vec)
        right_force_vecs = np.array(self.data.right_finger_force_vec)
        left_normal_dirs = np.array(self.data.left_finger_normal_dir)
        right_normal_dirs = np.array(self.data.right_finger_normal_dir)
        obj_from_left_vecs = np.array(self.data.obj_force_from_left_vec)
        obj_from_right_vecs = np.array(self.data.obj_force_from_right_vec)
        obj_from_left_pad_vecs = np.array(self.data.obj_from_left_pad_vec)
        obj_from_right_pad_vecs = np.array(self.data.obj_from_right_pad_vec)
        obj_from_left_body_vecs = np.array(self.data.obj_from_left_body_vec)
        obj_from_right_body_vecs = np.array(self.data.obj_from_right_body_vec)
        pen_total_vecs = np.array(self.data.pen_total_force_vec)
        left_from_pen_vecs = np.array(self.data.left_from_pen_vec)
        right_from_pen_vecs = np.array(self.data.right_from_pen_vec)

        with open(save_path, 'w', newline='') as f:
            writer = csv.writer(f)
            # Header
            writer.writerow([
                'time', 'loop', 'phase',
                'left_force_mag', 'right_force_mag',
                'left_force_x', 'left_force_y', 'left_force_z',
                'right_force_x', 'right_force_y', 'right_force_z',
                'obj_from_left_x', 'obj_from_left_y', 'obj_from_left_z',
                'obj_from_right_x', 'obj_from_right_y', 'obj_from_right_z',
                'obj_from_left_pad_x', 'obj_from_left_pad_y', 'obj_from_left_pad_z',
                'obj_from_right_pad_x', 'obj_from_right_pad_y', 'obj_from_right_pad_z',
                'obj_from_left_body_x', 'obj_from_left_body_y', 'obj_from_left_body_z',
                'obj_from_right_body_x', 'obj_from_right_body_y', 'obj_from_right_body_z',
                'pen_total_x', 'pen_total_y', 'pen_total_z',
                'left_from_pen_x', 'left_from_pen_y', 'left_from_pen_z',
                'right_from_pen_x', 'right_from_pen_y', 'right_from_pen_z',
                'left_normal_force', 'left_tangent_force',
                'right_normal_force', 'right_tangent_force',
                'left_normal_dir_x', 'left_normal_dir_y', 'left_normal_dir_z',
                'right_normal_dir_x', 'right_normal_dir_y', 'right_normal_dir_z',
                'left_contacts', 'right_contacts',
                'gripper_cmd', 'gripper_meas', 'penetration_depth'
            ])
            # Data rows
            for i in range(len(self.data.time)):
                writer.writerow([
                    self.data.time[i], self.data.loop[i], self.data.phase[i],
                    self.data.left_finger_force[i], self.data.right_finger_force[i],
                    left_force_vecs[i, 0], left_force_vecs[i, 1], left_force_vecs[i, 2],
                    right_force_vecs[i, 0], right_force_vecs[i, 1], right_force_vecs[i, 2],
                    obj_from_left_vecs[i, 0], obj_from_left_vecs[i, 1], obj_from_left_vecs[i, 2],
                    obj_from_right_vecs[i, 0], obj_from_right_vecs[i, 1], obj_from_right_vecs[i, 2],
                    obj_from_left_pad_vecs[i, 0], obj_from_left_pad_vecs[i, 1], obj_from_left_pad_vecs[i, 2],
                    obj_from_right_pad_vecs[i, 0], obj_from_right_pad_vecs[i, 1], obj_from_right_pad_vecs[i, 2],
                    obj_from_left_body_vecs[i, 0], obj_from_left_body_vecs[i, 1], obj_from_left_body_vecs[i, 2],
                    obj_from_right_body_vecs[i, 0], obj_from_right_body_vecs[i, 1], obj_from_right_body_vecs[i, 2],
                    pen_total_vecs[i, 0], pen_total_vecs[i, 1], pen_total_vecs[i, 2],
                    left_from_pen_vecs[i, 0], left_from_pen_vecs[i, 1], left_from_pen_vecs[i, 2],
                    right_from_pen_vecs[i, 0], right_from_pen_vecs[i, 1], right_from_pen_vecs[i, 2],
                    self.data.left_finger_normal_force[i], self.data.left_finger_tangent_force[i],
                    self.data.right_finger_normal_force[i], self.data.right_finger_tangent_force[i],
                    left_normal_dirs[i, 0], left_normal_dirs[i, 1], left_normal_dirs[i, 2],
                    right_normal_dirs[i, 0], right_normal_dirs[i, 1], right_normal_dirs[i, 2],
                    self.data.left_finger_contacts[i], self.data.right_finger_contacts[i],
                    self.data.gripper_position_cmd[i], self.data.gripper_position_meas[i],
                    self.data.penetration_depth[i]
                ])
        print(f"CSV saved to {save_path}")


def main():
    # Use newton.examples parser for viewer support
    parser = newton.examples.create_parser()

    # Config file input
    parser.add_argument('--config', type=str, default=None,
                       help='Path to JSON config file (overrides other config args)')

    # Output directory
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory (default: auto-generated runs/{mode}_{timestamp}/)')

    # Contact mode
    parser.add_argument('--contact-mode', type=str, default='hydroelastic',
                       choices=['hydroelastic', 'point', 'mujoco'],
                       help='Contact mode: hydroelastic (Newton SDF), point (Newton discrete), mujoco (native)')

    # Object type
    parser.add_argument('--object', type=str, default='pen',
                       choices=['pen', 'cube'],
                       help='Object type to grasp: pen (capsule) or cube (box)')

    # Contact parameters (hydroelastic)
    parser.add_argument('--k-hydro', type=float, default=1e11,
                       help='Hydroelastic stiffness (default: 1e11)')
    parser.add_argument('--mu', type=float, default=0.5,
                       help='Friction coefficient (default: 0.5)')

    # Contact parameters (point contact / MuJoCo native - same ke/kd for both)
    parser.add_argument('--contact-ke', type=float, default=1e5,
                       help='Point/MuJoCo contact stiffness (default: 1e5)')
    parser.add_argument('--contact-kd', type=float, default=1e3,
                       help='Point/MuJoCo contact damping (default: 1e3)')

    # PD gains
    parser.add_argument('--ke', type=float, default=500.0,
                       help='Gripper joint P-gain (default: 500)')
    parser.add_argument('--kd', type=float, default=100.0,
                       help='Gripper joint D-gain (default: 100)')

    # Grip values (0=open, 1=closed)
    parser.add_argument('--grip-closed', type=float, default=1.0,
                       help='Closed grip value (default: 1.0)')
    parser.add_argument('--grip-loose', type=float, default=0.76,
                       help='Loose grip value (default: 0.76)')

    # Output options
    parser.add_argument('--no-plot', action='store_true',
                       help='Skip plotting')
    parser.add_argument('--no-save', action='store_true',
                       help='Skip saving outputs (plot, csv)')
    parser.add_argument('--record', action='store_true',
                       help='Record simulation to MP4 video (simulation.mp4 in output dir)')

    # Set defaults for this experiment (9.5s per loop * 2 loops * 50fps = 950 frames)
    parser.set_defaults(num_frames=950)

    # Pre-parse to check for --record flag
    args_preview, _ = parser.parse_known_args()
    if args_preview.record and args_preview.headless:
        print("Note: --record requires OpenGL viewer, overriding --headless")
        parser.set_defaults(headless=False)

    # Parse and initialize viewer
    viewer, args = newton.examples.init(parser)

    # Create config from JSON or CLI args
    if args.config:
        print(f"Loading config from: {args.config}")
        config = ExperimentConfig.from_json(args.config)
    else:
        # Parse contact mode
        contact_mode_map = {
            'hydroelastic': ContactMode.HYDROELASTIC,
            'point': ContactMode.POINT,
            'mujoco': ContactMode.MUJOCO,
        }
        contact_mode = contact_mode_map[args.contact_mode]

        # Parse object type
        object_type_map = {
            'pen': ObjectType.PEN,
            'cube': ObjectType.CUBE,
        }
        object_type = object_type_map[args.object]

        # Create config from CLI args
        config = ExperimentConfig(
            contact_mode=contact_mode,
            object_type=object_type,
            k_hydro=args.k_hydro,
            mu=args.mu,
            contact_ke=args.contact_ke,
            contact_kd=args.contact_kd,
            joint_target_ke=args.ke,
            joint_target_kd=args.kd,
            grip_closed=args.grip_closed,
            grip_loose=args.grip_loose,
        )

    print(f"Contact mode: {config.contact_mode.value}, Object: {config.object_type.value}")

    # Create output directory if saving is enabled
    output_dir = None
    if not args.no_save:
        if args.output_dir:
            output_dir = args.output_dir
            os.makedirs(output_dir, exist_ok=True)
        else:
            output_dir = create_output_dir(config)
        print(f"Output directory: {output_dir}")

        # Save config immediately
        config.save_json(os.path.join(output_dir, 'config.json'))
        print(f"Saved config to: {os.path.join(output_dir, 'config.json')}")

    # Set up video recorder if requested
    video_recorder = None
    if args.record:
        if output_dir:
            video_path = os.path.join(output_dir, 'simulation.mp4')
        else:
            video_path = 'simulation.mp4'
        video_recorder = VideoRecorder(video_path, fps=config.fps)
        print(f"Video recording enabled: {video_path}")

    # Create experiment with viewer and optional video recorder
    experiment = GripperReleaseExperiment(config, viewer=viewer, video_recorder=video_recorder)

    # Run with viewer (interactive) or headless
    if args.headless:
        # Headless mode - run experiment directly
        data = experiment.run()

        # Save outputs
        if output_dir and len(data.time) > 0:
            # Plot results
            if not args.no_plot:
                plot_path = os.path.join(output_dir, 'force_profile.png')
                experiment.plot_results(save_path=plot_path)

            # Save CSV
            csv_path = os.path.join(output_dir, 'force_data.csv')
            experiment.save_csv(csv_path)

        # Print summary
        print("\nSummary:")
        if data.left_finger_force:
            print(f"  Peak left finger force: {max(data.left_finger_force):.2f} N")
            print(f"  Peak right finger force: {max(data.right_finger_force):.2f} N")
            print(f"  Peak total force: {max(np.array(data.left_finger_force) + np.array(data.right_finger_force)):.2f} N")
    else:
        # Interactive mode - use newton.examples.run for viewer loop
        newton.examples.run(experiment, args)

        # Save video if recording was enabled
        if video_recorder is not None:
            video_recorder.save()

        # After viewer closes, save results
        if output_dir and len(experiment.data.time) > 0:
            # Plot results
            if not args.no_plot:
                plot_path = os.path.join(output_dir, 'force_profile.png')
                experiment.plot_results(save_path=plot_path)

            # Save CSV
            csv_path = os.path.join(output_dir, 'force_data.csv')
            experiment.save_csv(csv_path)


if __name__ == "__main__":
    main()
