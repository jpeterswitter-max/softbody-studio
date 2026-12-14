"""Standard-library Python interface for the softbody-sim Rust library."""

from __future__ import annotations

from collections.abc import Iterable
import ctypes as ct
from dataclasses import dataclass, replace
import math
from operator import index
import os
from pathlib import Path
import sys
from threading import Lock, RLock
import weakref


__all__ = [
    "AxialRollingState", "Batch", "Checkpoint", "ClothMaterial", "Collider", "CoupledHingeBlockResult",
    "CoupledIntervalResult", "CoupledSubstepInput", "CoupledWorldResult", "CouplingOptions", "Diagnostics",
    "HingeParameters", "HingeState", "MeshCollider", "MeshHinge", "MeshReaction", "MeshSlider",
    "InterfacePoint", "InterfaceReading", "ProjectedReading", "Observation", "PlaneContact", "PlaneReaction", "RodMaterial",
    "SimulationError", "Simulator", "SliderCouplingOptions", "SliderParameters", "SliderState", "SliderWorldResult",
    "SolidAdaptiveResult", "SolidDiagnostics", "SolidElasticResponse", "SolidElementResponse",
    "SolidMaterial", "SolidModel",
    "StepConfig", "TriangleMesh",
]

_SIZE_MAX = ct.c_size_t(-1).value
_ZERO_VELOCITY = (0.0, 0.0, 0.0)


class SimulationError(RuntimeError):
    """The native engine rejected an operation."""


class _Vec3(ct.Structure):
    _fields_ = [("x", ct.c_double), ("y", ct.c_double), ("z", ct.c_double)]

    def tuple(self):
        return self.x, self.y, self.z


def _vector(value):
    x, y, z = value
    return _Vec3(float(x), float(y), float(z))


def _size(value):
    value = index(value)
    if not 0 <= value <= _SIZE_MAX:
        raise ValueError(f"value {value} is outside the native index range")
    return value


class _RodMaterial(ct.Structure):
    _fields_ = [("axial_stiffness", ct.c_double), ("bending_stiffness", ct.c_double), ("radius", ct.c_double)]


@dataclass(frozen=True)
class RodMaterial:
    """Axial rigidity EA in N, bending rigidity EI in N·m², and radius in metres."""

    axial_stiffness: float
    bending_stiffness: float
    radius: float

    def _native(self):
        return _RodMaterial(self.axial_stiffness, self.bending_stiffness, self.radius)

    @classmethod
    def _from_native(cls, material):
        return cls(material.axial_stiffness, material.bending_stiffness, material.radius)


@dataclass(frozen=True)
class AxialRollingState:
    """Snapshot of the signed roll angle and angular velocity at each rod edge."""

    angles_rad: tuple[tuple[float, ...], ...]
    angular_velocities_rad_s: tuple[tuple[float, ...], ...]


class _ClothMaterial(ct.Structure):
    _fields_ = [
        ("area_density", ct.c_double), ("stretch_compliance", ct.c_double),
        ("shear_compliance", ct.c_double), ("bend_compliance", ct.c_double), ("collision_radius", ct.c_double),
    ]


@dataclass(frozen=True)
class ClothMaterial:
    """Surface density in kg/m² and compliant membrane and hinge parameters."""

    area_density: float = 0.3
    stretch_compliance: float = 5e-5
    shear_compliance: float = 2e-4
    bend_compliance: float = 20.0
    collision_radius: float = 0.001

    def _native(self):
        return _ClothMaterial(
            self.area_density, self.stretch_compliance, self.shear_compliance,
            self.bend_compliance, self.collision_radius,
        )

    @classmethod
    def _from_native(cls, material):
        return cls(
            material.area_density, material.stretch_compliance, material.shear_compliance,
            material.bend_compliance, material.collision_radius,
        )


class _SolidMaterial(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in ("density_kg_m3", "young_modulus_pa", "poisson_ratio", "radius_m")]


@dataclass(frozen=True)
class SolidMaterial:
    """Homogeneous tetrahedral material with SI mass, stiffness and contact radius."""

    density_kg_m3: float = 1000.0
    young_modulus_pa: float = 200_000.0
    poisson_ratio: float = 0.3
    radius_m: float = 0.001

    def _native(self):
        return _SolidMaterial(self.density_kg_m3, self.young_modulus_pa, self.poisson_ratio, self.radius_m)

    @classmethod
    def _from_native(cls, material):
        return cls(material.density_kg_m3, material.young_modulus_pa, material.poisson_ratio, material.radius_m)


def _material_rows(materials, worlds, material_type, native_type):
    if isinstance(materials, material_type):
        return (native_type * worlds)(*((materials._native(),) * worlds))
    rows = tuple(materials)
    if len(rows) != worlds:
        raise ValueError(f"material data must contain exactly one row per world ({worlds})")
    if any(not isinstance(row, material_type) for row in rows):
        raise TypeError(f"each material row must be a {material_type.__name__}")
    return (native_type * worlds)(*(row._native() for row in rows))


class _StepConfig(ct.Structure):
    _fields_ = [
        ("dt", ct.c_double), ("substeps", ct.c_size_t), ("iterations", ct.c_size_t),
        ("gravity", _Vec3), ("damping", ct.c_double),
    ]


@dataclass(frozen=True)
class StepConfig:
    """Duration of one control frame, solver budget, gravity and velocity decay rate."""

    dt: float = 1 / 60
    substeps: int = 8
    iterations: int = 2
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    damping: float = 0.5

    def _native(self):
        return _StepConfig(self.dt, _size(self.substeps), _size(self.iterations), _vector(self.gravity), self.damping)


class _InterfacePoint(ct.Structure):
    _fields_ = [("vertex", ct.c_size_t), ("face", ct.c_size_t * 3), ("weights", ct.c_double * 3)]


class _SolidInterface(ct.Structure):
    _fields_ = [("normal", _Vec3), ("friction", ct.c_double), ("max_offset_m", ct.c_double),
                ("tolerance_m", ct.c_double)]


class _InterfaceReading(ct.Structure):
    _fields_ = [("force_on_second_n", _Vec3), ("gap_m", ct.c_double), ("offset_m", ct.c_double)]


@dataclass(frozen=True)
class InterfacePoint:
    """First body's boundary vertex and a point on the second body's boundary triangle."""
    vertex: int
    face: tuple[int, int, int]
    weights: tuple[float, float, float]

    def _native(self):
        if len(self.face) != 3 or len(self.weights) != 3:
            raise ValueError("each interface point requires three face indices and three weights")
        return _InterfacePoint(_size(self.vertex), tuple(map(_size, self.face)), tuple(self.weights))


@dataclass(frozen=True)
class InterfaceReading:
    """Frame-average contact force and final normal clearance and tangential offset."""
    force_on_second_n: tuple[float, float, float]
    gap_m: float
    offset_m: float


class _ProjectedReading(ct.Structure):
    _fields_ = [("point", _InterfacePoint), ("reading", _InterfaceReading)]


@dataclass(frozen=True)
class ProjectedReading(InterfaceReading):
    """Final face and barycentric weights, with force averaged over the whole frame."""
    point: InterfacePoint


class _HingeParameters(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in (
        "inertia_kg_m2", "stiffness_nm_per_rad", "damping_nm_s_per_rad",
        "rest_angle_rad", "lower_rad", "upper_rad",
    )]


@dataclass(frozen=True)
class HingeParameters:
    """A passive fixed-axis hinge with a spring, damper and angular stops."""

    inertia_kg_m2: float
    stiffness_nm_per_rad: float
    damping_nm_s_per_rad: float
    rest_angle_rad: float
    lower_rad: float
    upper_rad: float

    def _native(self):
        return _HingeParameters(self.inertia_kg_m2, self.stiffness_nm_per_rad, self.damping_nm_s_per_rad,
                                self.rest_angle_rad, self.lower_rad, self.upper_rad)


class _HingeState(ct.Structure):
    _fields_ = [("angle_rad", ct.c_double), ("velocity_rad_s", ct.c_double)]


@dataclass(frozen=True)
class HingeState:
    angle_rad: float
    velocity_rad_s: float = 0.0

    def _native(self):
        return _HingeState(self.angle_rad, self.velocity_rad_s)


@dataclass(frozen=True)
class MeshHinge:
    """Attach a mesh from the world's list at a fixed world pivot and axis."""

    mesh_index: int
    pivot: tuple[float, float, float]
    axis: tuple[float, float, float]
    reference_angle_rad: float
    parameters: HingeParameters


class _CoupledOptions(ct.Structure):
    _fields_ = [("max_trials", ct.c_size_t), ("tolerance_rad", ct.c_double),
                ("trust_radius_rad", ct.c_double), ("require_convergence", ct.c_int32)]


@dataclass(frozen=True)
class CouplingOptions:
    """Budget and angular residual tolerance for each world's coupling solve."""

    max_trials: int = 12
    tolerance_rad: float = 1e-6
    trust_radius_rad: float = 0.1
    require_convergence: bool = True

    def _native(self):
        return _CoupledOptions(_size(self.max_trials), self.tolerance_rad, self.trust_radius_rad,
                               int(bool(self.require_convergence)))


@dataclass(frozen=True)
class CoupledWorldResult:
    """Reports the candidate and returns the committed hinge states."""

    accepted: bool
    states: tuple[HingeState, ...]
    contact_torques_nm: tuple[float, ...]
    residual_rad: float
    trials: int
    converged: bool

    @property
    def attempted(self):
        """Whether this world entered the coupling solver."""
        return self.trials != 0


@dataclass(frozen=True)
class SliderParameters:
    """Finite-mass spring drive in SI units, with inelastic travel limits."""

    mass_kg: float
    stiffness_n_m: float
    damping_n_s_m: float
    target_m: float
    lower_m: float
    upper_m: float


@dataclass(frozen=True)
class SliderState:
    position_m: float = 0.0
    speed_m_s: float = 0.0


@dataclass(frozen=True)
class MeshSlider:
    """Attach a mesh to a slider along a signed axis in world coordinates."""

    mesh_index: int
    axis: tuple[float, float, float]
    reference_position_m: float
    parameters: SliderParameters


@dataclass(frozen=True)
class SliderCouplingOptions:
    max_trials: int = 24
    tolerance_m: float = 1e-6
    trust_radius_m: float = 0.002


@dataclass(frozen=True)
class SliderWorldResult:
    """Committed slider states, with candidate diagnostics when available."""

    status: str
    states: tuple[SliderState, ...]
    contact_forces_n: tuple[float, ...] | None
    residual_m: float | None
    trials: int

    @property
    def accepted(self):
        return self.status == "advanced"


@dataclass(frozen=True)
class CoupledHingeBlockResult:
    """Committed step count, final attempt and mean accepted contact torque in one world."""

    steps_completed: int
    last_result: CoupledWorldResult
    mean_contact_torques_nm: tuple[float, ...] | None
    total_trials: int
    predictions_attempted: int = 0
    predictions_accepted: int = 0
    max_accepted_residual_rad: float | None = None


@dataclass(frozen=True)
class CoupledSubstepInput:
    """End poses and pin targets, with hinge inputs for one world's substep."""

    meshes: tuple[MeshCollider, ...] = ()
    hinges: tuple[MeshHinge, ...] = ()
    torques: tuple[float, ...] = ()
    anchors: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class CoupledIntervalResult:
    """Committed state and work counts for one world over a nominal interval."""

    attempted: bool
    accepted: bool
    states: tuple[HingeState, ...]
    accepted_substeps: int
    discarded_substeps: int
    rejected_attempts: int
    trials: int
    max_committed_residual_rad: float
    last_rejected_residual_rad: float | None


@dataclass
class _IntervalProgress:
    states: tuple[HingeState, ...]
    pending: list[tuple[float, float, int]]
    failed: bool = False
    completed: int = 0
    rejected_attempts: int = 0
    trials: int = 0
    max_residual: float = 0.0
    last_rejected_residual: float | None = None


class _Collider(ct.Structure):
    _fields_ = [("tag", ct.c_uint32), ("vector", _Vec3), ("parameter", ct.c_double), ("friction", ct.c_double)]


class Collider:
    """A static analytic plane or sphere used by every world in a batch."""

    def __init__(self, native):
        self._native = native

    @classmethod
    def plane(cls, normal, offset=0.0, friction=0.0):
        """Construct a plane at `unit_normal · x = offset`."""
        return cls(_Collider(1, _vector(normal), offset, friction))

    @classmethod
    def sphere(cls, center, radius, friction=0.0):
        return cls(_Collider(2, _vector(center), radius, friction))


class _MeshInstance(ct.Structure):
    _fields_ = [("mesh", ct.c_void_p), ("translation", _Vec3), ("rotation_wxyz", ct.c_double * 4),
                ("friction", ct.c_double), ("normal_compliance", ct.c_double)]


class _MovingMeshInstance(ct.Structure):
    _fields_ = [("pose", _MeshInstance), ("linear_velocity", _Vec3), ("angular_velocity", _Vec3)]


class _SliderParameters(ct.Structure):
    _fields_ = [("mass_kg", ct.c_double), ("stiffness_n_m", ct.c_double), ("damping_n_s_m", ct.c_double),
                ("target_m", ct.c_double), ("lower_m", ct.c_double), ("upper_m", ct.c_double)]


class _SliderState(ct.Structure):
    _fields_ = [("position_m", ct.c_double), ("speed_m_s", ct.c_double)]


class _CoupledSlider(ct.Structure):
    _fields_ = [("mesh_index", ct.c_size_t), ("axis", _Vec3), ("reference_position_m", ct.c_double),
                ("parameters", _SliderParameters), ("state", _SliderState), ("external_force_n", ct.c_double)]


class _SliderInput(ct.Structure):
    _fields_ = [("targets", ct.POINTER(_Vec3)), ("target_count", ct.c_size_t),
                ("colliders", ct.POINTER(_Collider)), ("collider_count", ct.c_size_t),
                ("meshes", ct.POINTER(_MovingMeshInstance)), ("mesh_count", ct.c_size_t),
                ("mesh_offsets", ct.POINTER(ct.c_size_t)), ("sliders", ct.POINTER(_CoupledSlider)),
                ("slider_count", ct.c_size_t), ("slider_offsets", ct.POINTER(ct.c_size_t)),
                ("offset_count", ct.c_size_t)]


class _SliderOptions(ct.Structure):
    _fields_ = [("max_trials", ct.c_size_t), ("tolerance_m", ct.c_double), ("trust_radius_m", ct.c_double)]


class _SliderResult(ct.Structure):
    _fields_ = [("state", _SliderState), ("contact_force_n", ct.c_double)]


class _SliderWorldResult(ct.Structure):
    _fields_ = [("residual_m", ct.c_double), ("trials", ct.c_size_t), ("status", ct.c_uint32)]


class _CoupledHinge(ct.Structure):
    _fields_ = [("mesh_index", ct.c_size_t), ("pivot", _Vec3), ("axis", _Vec3),
                ("reference_angle_rad", ct.c_double), ("parameters", _HingeParameters),
                ("state", _HingeState), ("external_torque_nm", ct.c_double)]


class _CoupledHingeResult(ct.Structure):
    _fields_ = [("state", _HingeState), ("contact_torque_nm", ct.c_double)]


class _CoupledWorldResult(ct.Structure):
    _fields_ = [("residual_rad", ct.c_double), ("trials", ct.c_size_t),
                ("accepted", ct.c_int32), ("converged", ct.c_int32)]


class _CoupledHingeBlockHingeResult(ct.Structure):
    _fields_ = [("last_result", _CoupledHingeResult), ("mean_contact_torque_nm", ct.c_double)]


class _CoupledHingeBlockWorldResult(ct.Structure):
    _fields_ = [("last_result", _CoupledWorldResult), ("steps_completed", ct.c_size_t), ("total_trials", ct.c_size_t)]


class _PredictedCoupledHingeBlockWorldResult(ct.Structure):
    _fields_ = [("block", _CoupledHingeBlockWorldResult), ("predictions_attempted", ct.c_size_t),
                ("predictions_accepted", ct.c_size_t), ("max_accepted_residual_rad", ct.c_double)]


class _CoupledInput(ct.Structure):
    _fields_ = [("targets", ct.POINTER(_Vec3)), ("target_count", ct.c_size_t),
                ("colliders", ct.POINTER(_Collider)), ("collider_count", ct.c_size_t),
                ("meshes", ct.POINTER(_MovingMeshInstance)), ("mesh_count", ct.c_size_t),
                ("mesh_offsets", ct.POINTER(ct.c_size_t)), ("hinges", ct.POINTER(_CoupledHinge)),
                ("hinge_count", ct.c_size_t), ("hinge_offsets", ct.POINTER(ct.c_size_t)),
                ("offset_count", ct.c_size_t)]


class TriangleMesh:
    """Immutable obstacle geometry with an acceleration structure shared by its instances."""

    def __init__(self, library, pointer):
        if not pointer:
            raise _failure(library)
        self._library = library
        self._pointer = pointer
        self._finalizer = weakref.finalize(self, library.sbs_mesh_destroy, pointer)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        raise TypeError("triangle mesh handles cannot be serialized; keep the vertices and triangles")

    def collider(self, translation=(0.0, 0.0, 0.0), friction=0.0, *, rotation_wxyz=(1.0, 0.0, 0.0, 0.0),
                 normal_compliance=0.0, linear_velocity=_ZERO_VELOCITY, angular_velocity=_ZERO_VELOCITY):
        """Place this mesh and optionally prescribe surface motion for contact response."""
        return MeshCollider(self, translation, friction, rotation_wxyz, normal_compliance,
                            linear_velocity, angular_velocity)


@dataclass(frozen=True)
class MeshCollider:
    mesh: TriangleMesh
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    friction: float = 0.0
    rotation_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    normal_compliance: float = 0.0
    linear_velocity: tuple[float, float, float] = _ZERO_VELOCITY
    angular_velocity: tuple[float, float, float] = _ZERO_VELOCITY

    def __post_init__(self):
        for name in ("linear_velocity", "angular_velocity"):
            value = getattr(self, name)
            if value is not _ZERO_VELOCITY:
                entries = tuple(map(float, value))
                if len(entries) != 3:
                    raise ValueError(f"mesh {name} must have three components")
                object.__setattr__(self, name, entries)

    def _has_velocity(self):
        return self.linear_velocity != _ZERO_VELOCITY or self.angular_velocity != _ZERO_VELOCITY

    def _native(self, library):
        if not isinstance(self.mesh, TriangleMesh) or self.mesh._library._handle != library._handle:
            raise ValueError("mesh geometry must come from this simulation library")
        rotation = tuple(self.rotation_wxyz)
        if len(rotation) != 4:
            raise ValueError("mesh rotation must be a wxyz quaternion")
        return _MeshInstance(self.mesh._pointer, _vector(self.translation), (ct.c_double * 4)(*rotation),
                             self.friction, self.normal_compliance)

    def _native_moving(self, library):
        return _MovingMeshInstance(self._native(library), _vector(self.linear_velocity),
                                   _vector(self.angular_velocity))


class _MeshReaction(ct.Structure):
    _fields_ = [("force_n", _Vec3), ("torque_nm", _Vec3)]


class _PlaneContact(ct.Structure):
    _fields_ = [("plane", ct.c_size_t), ("vertex", ct.c_size_t), *_MeshReaction._fields_]


@dataclass(frozen=True)
class PlaneContact:
    """One vertex's contribution to a plane wrench, about the world origin."""

    plane: int
    vertex: int
    force_n: tuple[float, float, float]
    torque_nm: tuple[float, float, float]


@dataclass(frozen=True)
class MeshReaction:
    force_n: tuple[float, float, float]
    torque_nm: tuple[float, float, float]


@dataclass(frozen=True)
class PlaneReaction:
    """XPBD frame-average wrench on the plane about world origin, in world axes."""

    force_n: tuple[float, float, float]
    torque_nm: tuple[float, float, float]


class _Diagnostics(ct.Structure):
    _fields_ = [
        ("max_abs_stretch", ct.c_double), ("max_bend_error_rad", ct.c_double),
        ("max_penetration_m", ct.c_double), ("active_contacts", ct.c_size_t),
        ("peak_tension_n", ct.c_double), ("peak_contact_force_n", ct.c_double),
    ]


@dataclass(frozen=True)
class Diagnostics:
    max_abs_stretch: float
    max_bend_error_rad: float
    max_penetration_m: float
    active_contacts: int
    peak_tension_n: float | None
    peak_contact_force_n: float | None

    @classmethod
    def _from_native(cls, result):
        def optional(value):
            return None if math.isnan(value) else value

        return cls(
            result.max_abs_stretch, result.max_bend_error_rad, result.max_penetration_m,
            result.active_contacts, optional(result.peak_tension_n), optional(result.peak_contact_force_n),
        )


class _SolidDiagnostics(ct.Structure):
    _fields_ = [
        ("max_abs_stretch", ct.c_double), ("max_abs_green_strain", ct.c_double),
        ("max_abs_volume_change", ct.c_double), ("min_volume_ratio", ct.c_double),
        ("max_penetration_m", ct.c_double), ("active_contacts", ct.c_size_t),
    ]


class _SolidAdaptiveReport(ct.Structure):
    _fields_ = [("status", ct.c_uint32), ("attempts", ct.c_size_t), ("substeps", ct.c_size_t)]


class _SolidAccuracyReport(ct.Structure):
    _fields_ = [*_SolidAdaptiveReport._fields_, ("comparisons", ct.c_size_t),
                ("estimated_position_error_m", ct.c_double)]


class _SolidVolumeReport(ct.Structure):
    _fields_ = [("adaptive", _SolidAccuracyReport), ("volume_projections", ct.c_size_t),
                ("minimum_substep_volume_ratio", ct.c_double)]


@dataclass(frozen=True)
class SolidAdaptiveResult:
    """Outcome of the selected solid's bounded full-frame retry."""

    attempted: bool
    accepted: bool
    attempts: int
    substeps: int
    reason: str | None
    comparisons: int = 0
    estimated_position_error_m: float | None = None
    volume_projections: int = 0
    minimum_substep_volume_ratio: float | None = None
    near_cap_attempts: int = 0

    @classmethod
    def _from_native(cls, row, comparisons=0, estimate=None, projections=0, volume=None):
        reasons = (None, None, "inverted_or_collapsed", "numerical_failure", "accuracy_tolerance",
                   "no_valid_comparison", "volume_floor", "mesh_contact_unresolved")
        if row.status >= len(reasons):
            raise SimulationError(f"unrecognized solid adaptive status {row.status}")
        return cls(row.status != 0, row.status == 1, row.attempts, row.substeps,
                   reasons[row.status], comparisons, estimate, projections, volume)

    @classmethod
    def _from_accuracy_native(cls, row):
        estimate = row.estimated_position_error_m
        return cls._from_native(row, row.comparisons, None if math.isnan(estimate) else estimate)

    @classmethod
    def _from_volume_native(cls, row):
        estimate = row.adaptive.estimated_position_error_m
        volume = row.minimum_substep_volume_ratio
        return cls._from_native(row.adaptive, row.adaptive.comparisons, None if math.isnan(estimate) else estimate,
                                row.volume_projections, None if math.isnan(volume) else volume)


@dataclass(frozen=True)
class SolidDiagnostics:
    """Principal distortion, element volume and analytic contact in a solid world."""

    max_abs_stretch: float
    max_abs_green_strain: float
    max_abs_volume_change: float
    min_volume_ratio: float
    max_penetration_m: float
    active_contacts: int

    @classmethod
    def _from_native(cls, row):
        return cls(row.max_abs_stretch, row.max_abs_green_strain, row.max_abs_volume_change,
                   row.min_volume_ratio, row.max_penetration_m, row.active_contacts)


class _SolidElementResponse(ct.Structure):
    _fields_ = [("cauchy_pa", ct.c_double * 6), ("strain_energy_j", ct.c_double),
                ("volume_ratio", ct.c_double)]


@dataclass(frozen=True)
class SolidElementResponse:
    """Cauchy stress (xx, yy, zz, xy, xz, yz), stored energy and signed volume ratio."""

    cauchy_pa: tuple[float, float, float, float, float, float]
    strain_energy_j: float
    volume_ratio: float


@dataclass(frozen=True)
class SolidElasticResponse:
    """Instantaneous tetrahedral fields and assembled restoring forces in input order."""

    elements: tuple[SolidElementResponse, ...]
    elastic_forces_n: tuple[tuple[float, float, float], ...]

    @property
    def strain_energy_j(self) -> float:
        return math.fsum(element.strain_energy_j for element in self.elements)


class Observation:
    """A reusable Python-owned snapshot of positions and velocities for all worlds."""

    def __init__(self, worlds, vertices):
        self._worlds = _size(worlds)
        self._vertices = _size(vertices)
        self._count = self._worlds * self._vertices
        self._positions = (_Vec3 * self._count)()
        self._velocities = (_Vec3 * self._count)()
        self._lock = Lock()

    @property
    def shape(self):
        return self._worlds, self._vertices, 3

    def _rows(self, data):
        with self._lock:
            return tuple(
                tuple(data[world * self._vertices + i].tuple() for i in range(self._vertices))
                for world in range(self._worlds)
            )

    @property
    def positions(self):
        """Positions as tuples indexed by world, vertex and coordinate."""
        return self._rows(self._positions)

    @property
    def velocities(self):
        """Velocities as tuples indexed by world, vertex and coordinate."""
        return self._rows(self._velocities)

    def numpy(self):
        """Return NumPy views of this snapshot. Synchronize direct access with refreshes."""
        import numpy as np

        return tuple(
            np.frombuffer(data, dtype=np.float64).reshape(self.shape)
            for data in (self._positions, self._velocities)
        )


def _library_path(path):
    if path is None:
        path = os.environ.get("SOFTBODY_SIM_LIB")
    if path:
        return Path(path).expanduser().resolve(strict=True)

    if os.name == "nt":
        filename = "softbody_sim.dll"
    elif sys.platform == "darwin":
        filename = "libsoftbody_sim.dylib"
    else:
        filename = "libsoftbody_sim.so"
    module = Path(__file__).resolve()
    colocated = module.with_name(filename)
    if colocated.is_file():
        return colocated
    crate = module.parents[1]
    directories = [crate / "target", crate.parent.parent / "build" / "softbody-sim"]
    if target := os.environ.get("CARGO_TARGET_DIR"):
        directories.insert(0, Path(target).expanduser().resolve())
    for profile in ("release", "debug"):
        for directory in directories:
            candidate = directory / profile / filename
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"Could not find {filename}. Build softbody-sim with Cargo and pass the library path "
        "to Simulator or set SOFTBODY_SIM_LIB."
    )


def _bind(library):
    def function(name, result, *args):
        routine = getattr(library, "sbs_" + name)
        routine.argtypes = args
        routine.restype = result

    function("abi_version", ct.c_uint32)
    if library.sbs_abi_version() != 1:
        raise SimulationError("softbody-sim library ABI must be 1")
    function("last_error", ct.c_char_p)
    if hasattr(library, "sbs_advance_hinges"):
        function("advance_hinges", ct.c_int, ct.c_double, ct.POINTER(_HingeParameters), ct.POINTER(_HingeState),
                 ct.POINTER(ct.c_double), ct.POINTER(_HingeState), ct.c_size_t)
    vectors = ct.POINTER(_Vec3)
    sizes = ct.POINTER(ct.c_size_t)
    function("rod_create", ct.c_void_p, vectors, ct.POINTER(ct.c_double), ct.c_size_t,
             sizes, ct.c_size_t, _RodMaterial, ct.c_size_t, ct.c_size_t)
    function("cloth_create", ct.c_void_p, vectors, ct.c_size_t, sizes, ct.c_size_t,
             sizes, ct.c_size_t, _ClothMaterial, ct.c_size_t, ct.c_size_t)
    if hasattr(library, "sbs_solid_create"):
        function("solid_create", ct.c_void_p, vectors, ct.c_size_t, sizes, ct.c_size_t,
                 sizes, ct.c_size_t, _SolidMaterial, ct.c_size_t, ct.c_size_t)
    if hasattr(library, "sbs_solid_model_create"):
        function("solid_model_create", ct.c_void_p, vectors, ct.c_size_t, sizes, ct.c_size_t,
                 sizes, ct.c_size_t, _SolidMaterial)
        function("solid_model_batch", ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_size_t)
        function("solid_model_destroy", None, ct.c_void_p)
    rod_materials = ct.POINTER(_RodMaterial)
    cloth_materials = ct.POINTER(_ClothMaterial)
    solid_materials = ct.POINTER(_SolidMaterial)
    if hasattr(library, "sbs_rod_create_materials"):
        function("rod_create_materials", ct.c_void_p, vectors, ct.POINTER(ct.c_double), ct.c_size_t,
                 sizes, ct.c_size_t, rod_materials, ct.c_size_t, ct.c_size_t, ct.c_size_t)
    if hasattr(library, "sbs_cloth_create_materials"):
        function("cloth_create_materials", ct.c_void_p, vectors, ct.c_size_t, sizes, ct.c_size_t,
                 sizes, ct.c_size_t, cloth_materials, ct.c_size_t, ct.c_size_t, ct.c_size_t)
    if hasattr(library, "sbs_solid_create_materials"):
        function("solid_create_materials", ct.c_void_p, vectors, ct.c_size_t, sizes, ct.c_size_t,
                 sizes, ct.c_size_t, solid_materials, ct.c_size_t, ct.c_size_t, ct.c_size_t)
    if hasattr(library, "sbs_solid_model_batch_materials"):
        function("solid_model_batch_materials", ct.c_void_p, ct.c_void_p, solid_materials,
                 ct.c_size_t, ct.c_size_t, ct.c_size_t)
    for kind, pointer in (("rod", rod_materials), ("cloth", cloth_materials), ("solid", solid_materials)):
        if hasattr(library, f"sbs_{kind}_reset_materials"):
            function(f"{kind}_reset_materials", ct.c_int32, ct.c_void_p, pointer, ct.c_size_t,
                     ct.POINTER(ct.c_uint8), ct.c_size_t)
        if hasattr(library, f"sbs_{kind}_materials"):
            function(f"{kind}_materials", ct.c_int32, ct.c_void_p, pointer, ct.c_size_t)
    if hasattr(library, "sbs_solid_set_elasticity"):
        function("solid_set_elasticity", ct.c_int32, ct.c_void_p, ct.c_uint32,
                 ct.POINTER(ct.c_uint8), ct.c_size_t)
    if hasattr(library, "sbs_solid_get_elasticity"):
        function("solid_get_elasticity", ct.c_int32, ct.c_void_p,
                 ct.POINTER(ct.c_uint32), ct.c_size_t)
    if hasattr(library, "sbs_solid_set_solver"):
        function("solid_set_solver", ct.c_int32, ct.c_void_p, ct.c_uint32,
                 ct.POINTER(ct.c_uint8), ct.c_size_t)
    if hasattr(library, "sbs_solid_get_solver"):
        function("solid_get_solver", ct.c_int32, ct.c_void_p,
                 ct.POINTER(ct.c_uint32), ct.c_size_t)
    if hasattr(library, "sbs_solid_set_mesh_contact"):
        function("solid_set_mesh_contact", ct.c_int32, ct.c_void_p, ct.c_uint32,
                 ct.POINTER(ct.c_uint8), ct.c_size_t)
    if hasattr(library, "sbs_solid_get_mesh_contact"):
        function("solid_get_mesh_contact", ct.c_int32, ct.c_void_p,
                 ct.POINTER(ct.c_uint32), ct.c_size_t)
    function("destroy", None, ct.c_void_p)
    function("reset", ct.c_int, ct.c_void_p, ct.c_size_t)
    if hasattr(library, "sbs_reset_selected"):
        function("reset_selected", ct.c_int32, ct.c_void_p, ct.POINTER(ct.c_uint8), ct.c_size_t)
    if hasattr(library, "sbs_set_persistent_workers"):
        function("set_persistent_workers", ct.c_int32, ct.c_void_p, ct.c_int32)
    if hasattr(library, "sbs_checkpoint_create"):
        function("checkpoint_create", ct.c_void_p, ct.c_void_p)
        function("checkpoint_restore", ct.c_int, ct.c_void_p, ct.c_void_p)
        function("checkpoint_destroy", None, ct.c_void_p)
    if hasattr(library, "sbs_checkpoint_restore_selected"):
        function("checkpoint_restore_selected", ct.c_int, ct.c_void_p, ct.c_void_p,
                 ct.POINTER(ct.c_uint8), ct.c_size_t)
    function("step", ct.c_int, ct.c_void_p, _StepConfig, vectors, ct.c_size_t, ct.POINTER(_Collider), ct.c_size_t)
    if hasattr(library, "sbs_step_solid_adaptive"):
        function("step_solid_adaptive", ct.c_int, ct.c_void_p, _StepConfig, vectors, ct.c_size_t,
                 ct.POINTER(_Collider), ct.c_size_t, ct.POINTER(ct.c_uint8), ct.c_size_t,
                 ct.c_size_t, ct.POINTER(_SolidAdaptiveReport), ct.c_size_t)
    if hasattr(library, "sbs_step_solid_adaptive_with_accuracy"):
        function("step_solid_adaptive_with_accuracy", ct.c_int, ct.c_void_p, _StepConfig, vectors, ct.c_size_t,
                 ct.POINTER(_Collider), ct.c_size_t, ct.POINTER(ct.c_uint8), ct.c_size_t,
                 ct.c_size_t, ct.c_double, ct.POINTER(_SolidAccuracyReport), ct.c_size_t)
    if hasattr(library, "sbs_step_solid_adaptive_with_volume_floor"):
        function("step_solid_adaptive_with_volume_floor", ct.c_int, ct.c_void_p, _StepConfig, vectors, ct.c_size_t,
                 ct.POINTER(_Collider), ct.c_size_t, ct.POINTER(ct.c_uint8), ct.c_size_t,
                 ct.c_size_t, ct.c_double, ct.c_double, ct.POINTER(_SolidVolumeReport), ct.c_size_t)
    if hasattr(library, "sbs_step_solid_adaptive_with_meshes"):
        function("step_solid_adaptive_with_meshes", ct.c_int, ct.c_void_p, _StepConfig, vectors, ct.c_size_t,
                 ct.POINTER(_Collider), ct.c_size_t, ct.POINTER(_MovingMeshInstance), ct.c_size_t,
                 sizes, ct.c_size_t, ct.POINTER(ct.c_uint8), ct.c_size_t, ct.c_size_t,
                 ct.c_double, ct.c_double, ct.POINTER(_SolidVolumeReport), ct.c_size_t)
    function("observe", ct.c_int, ct.c_void_p, vectors, vectors, ct.c_size_t)
    function("diagnostics", ct.c_int, ct.c_void_p, ct.POINTER(_Diagnostics), ct.c_size_t)
    if hasattr(library, "sbs_solid_diagnostics"):
        function("solid_diagnostics", ct.c_int, ct.c_void_p, ct.POINTER(_SolidDiagnostics), ct.c_size_t)
    if hasattr(library, "sbs_solid_elastic_response"):
        function("solid_element_count", ct.c_int, ct.c_void_p, sizes)
        function("solid_elastic_response", ct.c_int, ct.c_void_p, ct.POINTER(_SolidElementResponse),
                 ct.c_size_t, vectors, ct.c_size_t)
    for name in ("set_vertex_forces", "get_vertex_forces"):
        if hasattr(library, f"sbs_{name}"):
            function(name, ct.c_int, ct.c_void_p, ct.POINTER(ct.c_double), ct.c_size_t)
    if hasattr(library, "sbs_rod_forces"):
        function("rod_forces", ct.c_int, ct.c_void_p, ct.POINTER(ct.c_double), ct.c_size_t, vectors, ct.c_size_t)
    if hasattr(library, "sbs_set_rod_self_contact"):
        function("set_rod_self_contact", ct.c_int, ct.c_void_p, ct.c_int, ct.c_double)
    if hasattr(library, "sbs_set_rod_mesh_position_friction"):
        function("set_rod_mesh_position_friction", ct.c_int, ct.c_void_p, ct.c_int)
    if hasattr(library, "sbs_rod_batch_enable_axial_rolling"):
        function("rod_batch_enable_axial_rolling", ct.c_int32, ct.c_void_p, ct.c_double)
    for name in ("rod_batch_axial_rolling", "rod_batch_set_axial_rolling"):
        if hasattr(library, "sbs_" + name):
            function(name, ct.c_int32, ct.c_void_p, ct.POINTER(ct.c_double), ct.POINTER(ct.c_double), ct.c_size_t)
    for name in ("rod_batch_axial_torques_nm", "rod_batch_set_axial_torques_nm"):
        if hasattr(library, "sbs_" + name):
            function(name, ct.c_int32, ct.c_void_p, ct.POINTER(ct.c_double), ct.c_size_t)
    if hasattr(library, "sbs_rod_batch_enable_elastic_torsion"):
        function("rod_batch_enable_elastic_torsion", ct.c_int32, ct.c_void_p, ct.c_double)
    if hasattr(library, "sbs_rod_batch_elastic_torsion_strains"):
        function("rod_batch_elastic_torsion_strains", ct.c_int32, ct.c_void_p, ct.POINTER(ct.c_double), ct.c_size_t)
    if hasattr(library, "sbs_rod_batch_set_elastic_torsion_midpoint"):
        function("rod_batch_set_elastic_torsion_midpoint", ct.c_int32, ct.c_void_p, ct.c_int32)
    if hasattr(library, "sbs_set_cloth_self_contact"):
        function("set_cloth_self_contact", ct.c_int, ct.c_void_p, ct.c_int)
    if hasattr(library, "sbs_set_cloth_self_contact_friction"):
        function("set_cloth_self_contact_friction", ct.c_int, ct.c_void_p, ct.c_double)
    if hasattr(library, "sbs_set_cloth_weave"):
        function("set_cloth_weave", ct.c_int, ct.c_void_p, ct.POINTER(ct.c_double), ct.c_size_t, ct.c_double)
    if hasattr(library, "sbs_set_cloth_membrane_scales"):
        function("set_cloth_membrane_scales", ct.c_int, ct.c_void_p, ct.POINTER(ct.c_double), ct.c_size_t)
    if hasattr(library, "sbs_mesh_create"):
        function("mesh_create", ct.c_void_p, vectors, ct.c_size_t, sizes, ct.c_size_t)
        function("mesh_destroy", None, ct.c_void_p)
        function("step_with_meshes", ct.c_int, ct.c_void_p, _StepConfig, vectors, ct.c_size_t,
                 ct.POINTER(_Collider), ct.c_size_t, ct.POINTER(_MeshInstance), ct.c_size_t)
    if hasattr(library, "sbs_step_with_moving_meshes"):
        function("step_with_moving_meshes", ct.c_int, ct.c_void_p, _StepConfig, vectors, ct.c_size_t,
                 ct.POINTER(_Collider), ct.c_size_t, ct.POINTER(_MovingMeshInstance), ct.c_size_t)
    if hasattr(library, "sbs_step_with_world_meshes"):
        function("step_with_world_meshes", ct.c_int, ct.c_void_p, _StepConfig, vectors, ct.c_size_t,
                 ct.POINTER(_Collider), ct.c_size_t, ct.POINTER(_MovingMeshInstance), ct.c_size_t,
                 sizes, ct.c_size_t)
    if hasattr(library, "sbs_step_coupled_sliders"):
        function("step_coupled_sliders", ct.c_int32, ct.c_void_p, _StepConfig, ct.POINTER(_SliderInput),
                 _SliderOptions, ct.POINTER(ct.c_uint8), ct.c_size_t,
                 ct.POINTER(_SliderResult), ct.c_size_t, ct.POINTER(_SliderWorldResult), ct.c_size_t)
    if hasattr(library, "sbs_step_coupled_hinges"):
        function("step_coupled_hinges", ct.c_int, ct.c_void_p, _StepConfig, ct.POINTER(_CoupledInput),
                 _CoupledOptions, ct.POINTER(_CoupledHingeResult), ct.c_size_t,
                 ct.POINTER(_CoupledWorldResult), ct.c_size_t)
    if hasattr(library, "sbs_step_selected_coupled_hinges"):
        function("step_selected_coupled_hinges", ct.c_int, ct.c_void_p, _StepConfig, ct.POINTER(_CoupledInput),
                 _CoupledOptions, ct.POINTER(ct.c_uint8), ct.c_size_t,
                 ct.POINTER(_CoupledHingeResult), ct.c_size_t, ct.POINTER(_CoupledWorldResult), ct.c_size_t)
    coupled_block_inputs = (ct.c_void_p, _StepConfig, ct.POINTER(_CoupledInput), _CoupledOptions,
                            ct.c_size_t, ct.POINTER(ct.c_uint8), ct.c_size_t)
    if hasattr(library, "sbs_step_coupled_hinge_block"):
        function("step_coupled_hinge_block", ct.c_int32, *coupled_block_inputs,
                 ct.POINTER(_CoupledHingeBlockHingeResult), ct.c_size_t,
                 ct.POINTER(_CoupledHingeBlockWorldResult), ct.c_size_t)
    if hasattr(library, "sbs_step_coupled_hinge_block_with_prediction"):
        function("step_coupled_hinge_block_with_prediction", ct.c_int32, *coupled_block_inputs,
                 ct.POINTER(ct.c_double), ct.c_size_t, ct.POINTER(_CoupledHingeBlockHingeResult), ct.c_size_t,
                 ct.POINTER(_PredictedCoupledHingeBlockWorldResult), ct.c_size_t)
    if hasattr(library, "sbs_step_projected_interface"):
        function("step_projected_interface", ct.c_int, ct.c_void_p, ct.c_void_p, _StepConfig, _SolidInterface,
                 sizes, ct.c_size_t, ct.POINTER(ct.c_size_t * 3), ct.c_size_t,
                 vectors, ct.c_size_t, vectors, ct.c_size_t, ct.POINTER(_ProjectedReading), ct.c_size_t)
    if hasattr(library, "sbs_step_solid_interface"):
        function("step_solid_interface", ct.c_int, ct.c_void_p, ct.c_void_p, _StepConfig, _SolidInterface,
                 ct.POINTER(_InterfacePoint), ct.c_size_t, vectors, ct.c_size_t, vectors, ct.c_size_t,
                 ct.POINTER(_InterfaceReading), ct.c_size_t)
    if hasattr(library, "sbs_solid_plane_contacts"):
        function("solid_plane_contacts", ct.c_int, ct.c_void_p, sizes, ct.c_size_t,
                 ct.POINTER(_PlaneContact), ct.c_size_t)
    if hasattr(library, "sbs_solid_plane_reactions"):
        function("solid_plane_reaction_counts", ct.c_int, ct.c_void_p, sizes, ct.c_size_t)
        function("solid_plane_reactions", ct.c_int, ct.c_void_p, ct.POINTER(_MeshReaction), ct.c_size_t)
    if hasattr(library, "sbs_rod_mesh_reactions"):
        function("rod_mesh_reaction_count", ct.c_int, ct.c_void_p, sizes)
        function("rod_mesh_reactions", ct.c_int, ct.c_void_p, ct.POINTER(_MeshReaction), ct.c_size_t)
    if hasattr(library, "sbs_rod_mesh_reaction_counts"):
        function("rod_mesh_reaction_counts", ct.c_int, ct.c_void_p, sizes, ct.c_size_t)
    return library


def _failure(library):
    detail = library.sbs_last_error()
    return SimulationError(detail.decode("utf-8", errors="replace") if detail else "softbody-sim operation failed")


def _world_rows(values, count, name):
    rows = tuple(tuple(row) for row in values)
    if len(rows) != count:
        raise ValueError(f"{name} must contain one row per world")
    return rows


def _vertex_force_values(forces, shape):
    values_type = ct.c_double * math.prod(shape)
    try:
        buffer = memoryview(forces)
    except TypeError:
        buffer = None
    if buffer is not None:
        if buffer.shape != shape:
            raise ValueError(f"vertex forces must have shape {shape}")
        if buffer.c_contiguous and buffer.format == "d" and buffer.itemsize == ct.sizeof(ct.c_double):
            # The native call can release the GIL. Give it a private input snapshot.
            return values_type.from_buffer_copy(buffer)
    try:
        rows = tuple(tuple(tuple(vector) for vector in row) for row in forces)
    except TypeError as exc:
        raise ValueError(f"vertex forces must have shape {shape}") from exc
    worlds, vertices, coordinates = shape
    if (len(rows) != worlds or any(len(row) != vertices for row in rows)
            or any(len(vector) != coordinates for row in rows for vector in row)):
        raise ValueError(f"vertex forces must have shape {shape}")
    return values_type(*(float(axis) for row in rows for vector in row for axis in vector))


def _offsets(rows):
    offsets = [0]
    for row in rows:
        offsets.append(offsets[-1] + len(row))
    return (ct.c_size_t * len(offsets))(*offsets)


def _decode_coupled_result(output, hinges):
    states = tuple(HingeState(item.state.angle_rad, item.state.velocity_rad_s) for item in hinges)
    return CoupledWorldResult(bool(output.accepted), states, tuple(item.contact_torque_nm for item in hinges),
                              output.residual_rad, output.trials, bool(output.converged))


def _dimensions(worlds, threads):
    worlds = _size(worlds)
    threads = min(worlds, os.cpu_count() or 1) if threads is None else _size(threads)
    if worlds == 0 or threads == 0:
        raise ValueError("world and thread counts must be positive")
    return worlds, threads


def _triangle_indices(triangles):
    faces = tuple(tuple(map(_size, face)) for face in triangles)
    if any(len(face) != 3 for face in faces):
        raise ValueError("triangle faces must have three vertex indices")
    return (ct.c_size_t * (3 * len(faces)))(*(v for face in faces for v in face)), len(faces)


def _solid_geometry(positions, tetrahedra, pins):
    positions = tuple(map(_vector, positions))
    elements = tuple(tuple(map(_size, cell)) for cell in tetrahedra)
    if any(len(cell) != 4 for cell in elements):
        raise ValueError("tetrahedra must have four vertex indices")
    indices = (ct.c_size_t * (4 * len(elements)))(*(vertex for cell in elements for vertex in cell))
    pins = tuple(map(_size, pins))
    return (_Vec3 * len(positions))(*positions), indices, (ct.c_size_t * len(pins))(*pins)


_SOLID_ELASTICITIES = ("stvk", "stable_neo_hookean")
_SOLID_SOLVERS = ("xpbd", "vbd")
_SOLID_MESH_CONTACTS = ("vertex", "surface")


def _solid_elasticity_code(elasticity):
    if not isinstance(elasticity, str) or elasticity not in _SOLID_ELASTICITIES:
        raise ValueError("solid elasticity must be 'stvk' or 'stable_neo_hookean'")
    return _SOLID_ELASTICITIES.index(elasticity)


def _solid_solver_code(solver):
    if not isinstance(solver, str) or solver not in _SOLID_SOLVERS:
        raise ValueError("solid solver must be 'xpbd' or 'vbd'")
    return _SOLID_SOLVERS.index(solver)


def _solid_mesh_contact_code(mesh_contact):
    if not isinstance(mesh_contact, str) or mesh_contact not in _SOLID_MESH_CONTACTS:
        raise ValueError("solid mesh contact must be 'vertex' or 'surface'")
    return _SOLID_MESH_CONTACTS.index(mesh_contact)


def _solid_options(elasticity, solver, mesh_contact):
    law = _solid_elasticity_code(elasticity)
    method = _solid_solver_code(solver)
    if method and not law:
        raise ValueError("solid solver 'vbd' requires elasticity='stable_neo_hookean'")
    return law, method, _solid_mesh_contact_code(mesh_contact)


def _solid_batch(library, pointer, worlds, vertices, pins, law, method, contact):
    batch = Batch(library, pointer, worlds, vertices, pins)
    try:
        if law:
            batch.set_solid_elasticity(_SOLID_ELASTICITIES[law])
        if method:
            batch.set_solid_solver(_SOLID_SOLVERS[method])
        if contact:
            batch.set_solid_mesh_contact(_SOLID_MESH_CONTACTS[contact])
    except BaseException:
        batch.close()
        raise
    return batch


def _finite_pair_values(rows, message):
    try:
        values = [float(value) for first, second in rows for value in (first, second)]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not values or not all(map(math.isfinite, values)):
        raise ValueError(message)
    return values


class Simulator:
    """Load the native shared library and create independent simulations."""

    def __init__(self, library_path=None):
        self.library_path = _library_path(library_path)
        self._library = _bind(ct.CDLL(str(self.library_path)))

    def advance_hinges(self, parameters, states, torques, dt):
        """Return the next states for independent hinges under constant external torques in N·m."""
        if not hasattr(self._library, "sbs_advance_hinges"):
            raise SimulationError("passive hinges require a Softbody Sim 0.7 or newer library")
        parameters = tuple(parameters)
        states = tuple(states)
        torques = tuple(torques)
        count = len(parameters)
        if len(states) != count or len(torques) != count:
            raise ValueError("parameters, states and torques must have equal lengths")
        if any(not isinstance(item, HingeParameters) for item in parameters):
            raise TypeError("parameters must be HingeParameters instances")
        if any(not isinstance(item, HingeState) for item in states):
            raise TypeError("states must be HingeState instances")
        native_parameters = (_HingeParameters * count)(*(item._native() for item in parameters))
        native_states = (_HingeState * count)(*(item._native() for item in states))
        native_torques = (ct.c_double * count)(*torques)
        output = (_HingeState * count)()
        if self._library.sbs_advance_hinges(dt, native_parameters, native_states, native_torques, output, count):
            raise _failure(self._library)
        return tuple(HingeState(item.angle_rad, item.velocity_rad_s) for item in output)

    def triangle_mesh(self, positions, triangles):
        """Build obstacle geometry from vertices in metres and index triples."""
        if not hasattr(self._library, "sbs_mesh_create"):
            raise SimulationError("triangle mesh contact requires a Softbody Sim 0.3 or newer library")
        positions = tuple(map(_vector, positions))
        indices, face_count = _triangle_indices(triangles)
        pointer = self._library.sbs_mesh_create(
            (_Vec3 * len(positions))(*positions), len(positions), indices, face_count,
        )
        return TriangleMesh(self._library, pointer)

    def rod(self, positions, masses, pins, material, *, worlds=1, threads=None):
        """Create rod worlds sharing geometry, masses and pins, with one material or one per world."""
        worlds, threads = _dimensions(worlds, threads)
        positions = tuple(map(_vector, positions))
        masses = tuple(masses)
        pins = tuple(map(_size, pins))
        if len(masses) != len(positions):
            raise ValueError("rod masses must match the number of vertices")
        geometry = (
            (_Vec3 * len(positions))(*positions), (ct.c_double * len(masses))(*masses), len(positions),
            (ct.c_size_t * len(pins))(*pins), len(pins),
        )
        if isinstance(material, RodMaterial):
            pointer = self._library.sbs_rod_create(*geometry, material._native(), worlds, threads)
        else:
            if not hasattr(self._library, "sbs_rod_create_materials"):
                raise SimulationError("the native library does not support per-world rod materials")
            rows = _material_rows(material, worlds, RodMaterial, _RodMaterial)
            pointer = self._library.sbs_rod_create_materials(*geometry, rows, len(rows), worlds, threads)
        return Batch(self._library, pointer, worlds, len(positions), len(pins))

    def cloth(self, positions, triangles, pins=(), material=ClothMaterial(), *, worlds=1, threads=None):
        """Create cloth worlds sharing geometry and pins, with one material or one per world."""
        worlds, threads = _dimensions(worlds, threads)
        positions = tuple(map(_vector, positions))
        indices, face_count = _triangle_indices(triangles)
        pins = tuple(map(_size, pins))
        geometry = (
            (_Vec3 * len(positions))(*positions), len(positions), indices, face_count,
            (ct.c_size_t * len(pins))(*pins), len(pins),
        )
        if isinstance(material, ClothMaterial):
            pointer = self._library.sbs_cloth_create(*geometry, material._native(), worlds, threads)
        else:
            if not hasattr(self._library, "sbs_cloth_create_materials"):
                raise SimulationError("the native library does not support per-world cloth materials")
            rows = _material_rows(material, worlds, ClothMaterial, _ClothMaterial)
            pointer = self._library.sbs_cloth_create_materials(*geometry, rows, len(rows), worlds, threads)
        return Batch(self._library, pointer, worlds, len(positions), len(pins))

    def solid(self, positions, tetrahedra, pins=(), material=SolidMaterial(), *,
              worlds=1, threads=None, elasticity="stvk", solver="xpbd", mesh_contact="vertex"):
        """Create solid worlds with shared rest geometry and selected solver options."""
        options = _solid_options(elasticity, solver, mesh_contact)
        create = getattr(self._library, "sbs_solid_create", None)
        if create is None:
            raise SimulationError("tetrahedral solids require Softbody Sim 0.28 or newer")
        worlds, threads = _dimensions(worlds, threads)
        positions, indices, pins = _solid_geometry(positions, tetrahedra, pins)
        geometry = (positions, len(positions), indices, len(indices) // 4, pins, len(pins))
        if isinstance(material, SolidMaterial):
            pointer = create(*geometry, material._native(), worlds, threads)
        else:
            create_materials = getattr(self._library, "sbs_solid_create_materials", None)
            if create_materials is None:
                raise SimulationError("per-world solid materials require Softbody Sim 0.31 or newer")
            rows = _material_rows(material, worlds, SolidMaterial, _SolidMaterial)
            pointer = create_materials(*geometry, rows, len(rows), worlds, threads)
        return _solid_batch(self._library, pointer, worlds, len(positions), len(pins), *options)

    def solid_model(self, positions, tetrahedra, pins=(), material=SolidMaterial()):
        """Validate rest geometry and material once for reuse across solid batches."""
        create = getattr(self._library, "sbs_solid_model_create", None)
        if create is None:
            raise SimulationError("reusable solid models require Softbody Sim 0.30 or newer")
        if not isinstance(material, SolidMaterial):
            raise TypeError("solid material must be a SolidMaterial")
        positions, indices, pins = _solid_geometry(positions, tetrahedra, pins)
        pointer = create(positions, len(positions), indices, len(indices) // 4,
                         pins, len(pins), material._native())
        return SolidModel(self._library, pointer, len(positions), len(pins))


class SolidModel:
    """Immutable rest data shared by the independent solid batches it creates."""

    def __init__(self, library, pointer, vertices, pins):
        if not pointer:
            raise _failure(library)
        self._library = library
        self._pointer = pointer
        self._vertices = vertices
        self._pins = pins
        self._lock = Lock()
        self._finalizer = weakref.finalize(self, library.sbs_solid_model_destroy, pointer)

    def _handle(self):
        if self._pointer is None:
            raise RuntimeError("softbody-sim solid model is closed")
        return self._pointer

    def __enter__(self):
        with self._lock:
            self._handle()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def __reduce_ex__(self, protocol):
        raise TypeError("native solid models cannot be copied or serialized; keep the original inputs")

    def batch(self, *, worlds=1, threads=None, materials=None, elasticity="stvk", solver="xpbd",
              mesh_contact="vertex"):
        """Create worlds at rest with optional per-world materials and shared solver options."""
        options = _solid_options(elasticity, solver, mesh_contact)
        worlds, threads = _dimensions(worlds, threads)
        if materials is not None:
            create = getattr(self._library, "sbs_solid_model_batch_materials", None)
            if create is None:
                raise SimulationError("per-world solid materials require Softbody Sim 0.31 or newer")
            rows = _material_rows(materials, worlds, SolidMaterial, _SolidMaterial)
        with self._lock:
            handle = self._handle()
            if materials is None:
                pointer = self._library.sbs_solid_model_batch(handle, worlds, threads)
            else:
                pointer = create(handle, rows, len(rows), worlds, threads)
        return _solid_batch(self._library, pointer, worlds, self._vertices, self._pins, *options)

    def close(self):
        """Release this model handle. Existing batches retain their rest data."""
        with self._lock:
            self._finalizer()
            self._pointer = None


class Checkpoint:
    """Reusable in-memory state of an originating Batch. Use as a context manager."""

    def __init__(self, library, pointer):
        if not pointer:
            raise _failure(library)
        self._library = library
        self._pointer = pointer
        self._lock = Lock()
        self._finalizer = weakref.finalize(self, library.sbs_checkpoint_destroy, pointer)

    def __enter__(self):
        self._handle()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def __reduce_ex__(self, protocol):
        raise TypeError("native simulation checkpoints cannot be copied or serialized")

    def _handle(self):
        if self._pointer is None:
            raise RuntimeError("softbody-sim checkpoint is closed")
        return self._pointer

    def close(self):
        with self._lock:
            self._finalizer()
            self._pointer = None


class Batch:
    """Own a batch of independent simulation worlds. Use as a context manager."""

    def __init__(self, library, pointer, worlds, vertices, pins):
        if not pointer:
            raise _failure(library)
        self._library = library
        self._pointer = pointer
        self._worlds = worlds
        self._vertices = vertices
        self._pins = pins
        self._lock = RLock()
        self._finalizer = weakref.finalize(self, library.sbs_destroy, pointer)

    @property
    def worlds(self):
        return self._worlds

    @property
    def vertices(self):
        return self._vertices

    @property
    def pins(self):
        return self._pins

    def __enter__(self):
        self._handle()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def __reduce_ex__(self, protocol):
        raise TypeError("native simulation batches cannot be copied or serialized")

    def _handle(self):
        if self._pointer is None:
            raise RuntimeError("softbody-sim batch is closed")
        return self._pointer

    def _check(self, status):
        if status != 0:
            raise _failure(self._library)

    def close(self):
        with self._lock:
            self._finalizer()
            self._pointer = None

    def set_persistent_workers(self, enabled: bool = True) -> None:
        """Reuse the batch's worker threads across steps; one thread stays sequential."""
        flag = int(bool(enabled))
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_set_persistent_workers"):
                raise SimulationError("the native library does not support persistent workers")
            self._check(self._library.sbs_set_persistent_workers(handle, flag))

    def reset(self, world=None):
        """Reset one world, or every world if no index is given, retaining current materials."""
        if world is not None:
            world = _size(world)
            if world >= self.worlds:
                raise IndexError(f"invalid world index {world}")
        with self._lock:
            self._check(self._library.sbs_reset(self._handle(), _SIZE_MAX if world is None else world))

    def reset_selected(self, active_worlds=None):
        """Reset worlds selected by one flag per world while retaining solver options and materials.

        Pass None to reset every world. An all-false mask leaves the batch unchanged.
        """
        flags = self._world_mask(active_worlds)
        with self._lock:
            handle = self._handle()
            reset_selected = getattr(self._library, "sbs_reset_selected", None)
            if reset_selected is not None:
                self._check(reset_selected(handle, flags, 0 if flags is None else len(flags)))
            elif flags is None:
                self._check(self._library.sbs_reset(handle, _SIZE_MAX))
            else:
                for world, active in enumerate(flags):
                    if active:
                        self._check(self._library.sbs_reset(handle, world))

    def reset_rod_materials(self, materials, *, active_worlds=None):
        """Atomically set materials and reset selected rod worlds.

        Supply one RodMaterial to broadcast, or one row per world. Omitting
        active_worlds selects every world. Selected worlds return to rest
        with their original pins and solver options retained.
        """
        self._reset_materials(materials, active_worlds, "rod", RodMaterial, _RodMaterial)

    def reset_cloth_materials(self, materials, *, active_worlds=None):
        """Atomically set materials and reset selected cloth worlds.

        Supply one ClothMaterial to broadcast, or one row per world. Omitting
        active_worlds selects every world. With a mask, only selected worlds
        receive new materials and return to their rest state and original pins.
        """
        self._reset_materials(materials, active_worlds, "cloth", ClothMaterial, _ClothMaterial)

    def reset_solid_materials(self, materials, *, active_worlds=None):
        """Atomically set materials and reset selected solid worlds to their rest state.

        Supply one SolidMaterial to broadcast, or one row per world. Selected worlds
        restore their original pins and clear held loads, velocities and diagnostics.
        The rest mesh and worker configuration are reused.
        """
        self._reset_materials(materials, active_worlds, "solid", SolidMaterial, _SolidMaterial)

    def _reset_materials(self, materials, active_worlds, kind, material_type, native_type):
        flags = self._world_mask(active_worlds)
        with self._lock:
            handle = self._handle()
            reset = getattr(self._library, f"sbs_{kind}_reset_materials", None)
            if reset is None:
                raise SimulationError(f"the native library does not support {kind} material resets")
            rows = _material_rows(materials, self.worlds, material_type, native_type)
            self._check(reset(handle, rows, len(rows), flags, 0 if flags is None else len(flags)))

    def rod_materials(self) -> tuple[RodMaterial, ...]:
        """Return the current material of each rod world."""
        return self._read_materials("rod", RodMaterial, _RodMaterial)

    def cloth_materials(self) -> tuple[ClothMaterial, ...]:
        """Return the current material of each cloth world."""
        return self._read_materials("cloth", ClothMaterial, _ClothMaterial)

    def solid_materials(self) -> tuple[SolidMaterial, ...]:
        """Return the current material of each solid world."""
        return self._read_materials("solid", SolidMaterial, _SolidMaterial)

    def set_solid_elasticity(self, elasticity, *, active_worlds=None):
        """Switch selected solid worlds while preserving pose, velocity and loads."""
        code = _solid_elasticity_code(elasticity)
        set_elasticity = getattr(self._library, "sbs_solid_set_elasticity", None)
        if set_elasticity is None:
            raise SimulationError("solid elasticity selection requires Softbody Sim 0.36 or newer")
        flags = self._world_mask(active_worlds)
        with self._lock:
            self._check(set_elasticity(self._handle(), code, flags, 0 if flags is None else len(flags)))

    def solid_elasticity(self) -> tuple[str, ...]:
        """Return the current solid elasticity name of each world."""
        read = getattr(self._library, "sbs_solid_get_elasticity", None)
        if read is None:
            raise SimulationError("querying solid elasticity requires Softbody Sim 0.36 or newer")
        with self._lock:
            laws = (ct.c_uint32 * self.worlds)()
            self._check(read(self._handle(), laws, len(laws)))
            if any(code >= len(_SOLID_ELASTICITIES) for code in laws):
                raise SimulationError("the native library returned an unknown solid elasticity")
            return tuple(_SOLID_ELASTICITIES[code] for code in laws)

    def set_solid_solver(self, solver, *, active_worlds=None):
        """Switch selected solid worlds while preserving their current state and material."""
        code = _solid_solver_code(solver)
        set_solver = getattr(self._library, "sbs_solid_set_solver", None)
        if set_solver is None:
            raise SimulationError("solid solver selection requires Softbody Sim 0.37 or newer")
        flags = self._world_mask(active_worlds)
        with self._lock:
            self._check(set_solver(self._handle(), code, flags, 0 if flags is None else len(flags)))

    def solid_solver(self) -> tuple[str, ...]:
        """Return the active solid solver name for each world in batch order."""
        read = getattr(self._library, "sbs_solid_get_solver", None)
        if read is None:
            raise SimulationError("querying solid solvers requires Softbody Sim 0.37 or newer")
        with self._lock:
            methods = (ct.c_uint32 * self.worlds)()
            self._check(read(self._handle(), methods, len(methods)))
            if any(code >= len(_SOLID_SOLVERS) for code in methods):
                raise SimulationError("the native library returned an unknown solid solver")
            return tuple(_SOLID_SOLVERS[code] for code in methods)

    def set_solid_mesh_contact(self, mesh_contact, *, active_worlds=None):
        """Select solid mesh coverage. Surface mode requires a positive material radius."""
        code = _solid_mesh_contact_code(mesh_contact)
        setter = getattr(self._library, "sbs_solid_set_mesh_contact", None)
        if setter is None:
            raise SimulationError("solid surface contact requires Softbody Sim 0.39 or newer")
        flags = self._world_mask(active_worlds)
        with self._lock:
            self._check(setter(self._handle(), code, flags, 0 if flags is None else len(flags)))

    def solid_mesh_contact(self) -> tuple[str, ...]:
        """Return the mesh contact mode for each solid world in batch order."""
        read = getattr(self._library, "sbs_solid_get_mesh_contact", None)
        if read is None:
            raise SimulationError("solid mesh contact queries require Softbody Sim 0.39 or newer")
        with self._lock:
            modes = (ct.c_uint32 * self.worlds)()
            self._check(read(self._handle(), modes, len(modes)))
            if any(code >= len(_SOLID_MESH_CONTACTS) for code in modes):
                raise SimulationError("the native library returned an unknown solid mesh contact mode")
            return tuple(_SOLID_MESH_CONTACTS[code] for code in modes)

    def set_cloth_weave(self, uv=None, *, weft_compliance_ratio=1.0):
        """Set shared reference UVs and a weft-to-warp stretch compliance ratio.

        Provide one finite (u, v) pair per rest vertex. Increasing U at fixed V
        defines the warp. The orthogonal direction in the rest triangle defines
        the weft. The existing stretch compliance applies along the warp.
        Pass None to restore the default triangle material frames.
        """
        set_weave = getattr(self._library, "sbs_set_cloth_weave", None)
        if set_weave is None:
            raise SimulationError("cloth weave requires Softbody Sim 0.26 or newer")
        if uv is None:
            coordinates, count, ratio = None, 0, 1.0
        else:
            message = "cloth weave requires one finite (u, v) pair per vertex"
            values = _finite_pair_values(uv, message)
            if len(values) != 2 * self.vertices:
                raise ValueError(message)
            ratio = float(weft_compliance_ratio)
            if not math.isfinite(ratio) or ratio <= 0.0:
                raise ValueError("weft_compliance_ratio must be finite and positive")
            count = len(values)
            coordinates = (ct.c_double * count)(*values)
        with self._lock:
            self._check(set_weave(self._handle(), coordinates, count, ratio))

    def set_cloth_membrane_scales(self, scales=None):
        """Set positive stretch and shear compliance multipliers per triangle.

        Rows follow the authored triangle order and are shared by the batch.
        Each row scales the base material of its world. The stretch multiplier
        applies to both weave axes. Pass None to clear the entire map.
        """
        set_scales = getattr(self._library, "sbs_set_cloth_membrane_scales", None)
        if set_scales is None:
            raise SimulationError("cloth membrane scales require Softbody Sim 0.27 or newer")
        if scales is None:
            values, count = None, 0
        else:
            message = "cloth membrane scales need one finite positive stretch/shear pair per triangle"
            rows = _finite_pair_values(scales, message)
            if any(value <= 0.0 for value in rows):
                raise ValueError(message)
            count = len(rows)
            values = (ct.c_double * count)(*rows)
        with self._lock:
            self._check(set_scales(self._handle(), values, count))

    def _read_materials(self, kind, material_type, native_type):
        with self._lock:
            handle = self._handle()
            read = getattr(self._library, f"sbs_{kind}_materials", None)
            if read is None:
                raise SimulationError(f"the native library does not support querying {kind} materials")
            rows = (native_type * self.worlds)()
            self._check(read(handle, rows, len(rows)))
            return tuple(map(material_type._from_native, rows))

    def checkpoint(self):
        """Save all worlds, materials, solver options, pin targets and diagnostics."""
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_checkpoint_create"):
                raise SimulationError("checkpoints require a Softbody Sim 0.4 or newer library")
            return Checkpoint(self._library, self._library.sbs_checkpoint_create(handle))

    def restore(self, checkpoint, *, active_worlds=None):
        """Restore every world, or the worlds selected by a boolean mask."""
        if not isinstance(checkpoint, Checkpoint):
            raise TypeError("restore requires a Checkpoint")
        if checkpoint._library is not self._library:
            raise SimulationError("checkpoint belongs to a different batch")
        flags = None
        if active_worlds is not None:
            if not hasattr(self._library, "sbs_checkpoint_restore_selected"):
                raise SimulationError("selected checkpoint restore requires a Softbody Sim 0.9 or newer library")
            flags = self._world_mask(active_worlds)
        with self._lock, checkpoint._lock:
            inputs = (self._handle(), checkpoint._handle())
            if flags is None:
                self._check(self._library.sbs_checkpoint_restore(*inputs))
            else:
                self._check(self._library.sbs_checkpoint_restore_selected(*inputs, flags, len(flags)))

    def observe(self, reuse=None):
        """Copy world positions and velocities into a new or existing Observation."""
        if reuse is None:
            reuse = Observation(self.worlds, self.vertices)
        if not isinstance(reuse, Observation) or reuse.shape != (self.worlds, self.vertices, 3):
            raise ValueError("observation buffer shape does not match this batch")
        with self._lock, reuse._lock:
            self._check(self._library.sbs_observe(
                self._handle(), reuse._positions, reuse._velocities, reuse._count,
            ))
        return reuse

    def set_rod_self_contact(self, friction=0.0):
        """Enable rod self-contact in all worlds, or pass None to disable it."""
        enabled = friction is not None
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_set_rod_self_contact"):
                raise SimulationError("rod self-contact requires a Softbody Sim 0.2 or newer library")
            self._check(self._library.sbs_set_rod_self_contact(handle, int(enabled), float(friction) if enabled else 0.0))

    def set_rod_mesh_position_friction(self, enabled=True):
        """Switch all rod worlds between position-level and legacy velocity-level mesh friction."""
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_set_rod_mesh_position_friction"):
                raise SimulationError("position-level mesh friction requires a Softbody Sim 0.6 or newer library")
            self._check(self._library.sbs_set_rod_mesh_position_friction(handle, int(bool(enabled))))

    def enable_axial_rolling(self, inertia_factor: float = 0.5) -> None:
        """Enable edge spin in every rod world, preserving any existing angles and rates."""
        factor = float(inertia_factor)
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_rod_batch_enable_axial_rolling"):
                raise SimulationError("the native library does not support rod axial rolling")
            self._check(self._library.sbs_rod_batch_enable_axial_rolling(handle, factor))

    def axial_rolling(self) -> AxialRollingState:
        """Read a snapshot of angles and angular velocities with shape (worlds, vertices - 1)."""
        edges = self.vertices - 1
        count = self.worlds * edges
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_rod_batch_axial_rolling"):
                raise SimulationError("the native library does not support rod axial rolling")
            angles = (ct.c_double * count)()
            velocities = (ct.c_double * count)()
            self._check(self._library.sbs_rod_batch_axial_rolling(handle, angles, velocities, count))
        return AxialRollingState(
            tuple(tuple(angles[start:start + edges]) for start in range(0, count, edges)),
            tuple(tuple(velocities[start:start + edges]) for start in range(0, count, edges)),
        )

    def set_axial_rolling(
        self, angles_rad: Iterable[Iterable[float]], angular_velocities_rad_s: Iterable[Iterable[float]],
    ) -> None:
        """Replace all edge spin angles and rates atomically in world and edge order."""
        edges = self.vertices - 1
        count = self.worlds * edges
        angle_rows = _world_rows(angles_rad, self.worlds, "angles_rad")
        rate_rows = _world_rows(angular_velocities_rad_s, self.worlds, "angular_velocities_rad_s")
        if any(len(row) != edges for row in (*angle_rows, *rate_rows)):
            raise ValueError(f"angles_rad and angular_velocities_rad_s must have shape ({self.worlds}, {edges})")
        angles = (ct.c_double * count)(*(float(value) for row in angle_rows for value in row))
        velocities = (ct.c_double * count)(*(float(value) for row in rate_rows for value in row))
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_rod_batch_set_axial_rolling"):
                raise SimulationError("the native library does not support rod axial rolling")
            self._check(self._library.sbs_rod_batch_set_axial_rolling(handle, angles, velocities, count))

    def set_axial_torques_nm(self, torques: Iterable[Iterable[float]] | None = None) -> None:
        """Hold a torque in N·m on each rolling edge. Pass None to clear all commands."""
        values = None
        if torques is not None:
            edges = self.vertices - 1
            rows = _world_rows(torques, self.worlds, "torques")
            if any(len(row) != edges for row in rows):
                raise ValueError(f"torques must have shape ({self.worlds}, {edges})")
            values = (ct.c_double * (self.worlds * edges))(*(float(value) for row in rows for value in row))
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_rod_batch_set_axial_torques_nm"):
                raise SimulationError("the native library does not support commanded rod axial torques")
            self._check(self._library.sbs_rod_batch_set_axial_torques_nm(
                handle, values, len(values) if values is not None else 0,
            ))

    def axial_torques_nm(self) -> tuple[tuple[float, ...], ...]:
        """Read held torque commands by world and edge."""
        edges = self.vertices - 1
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_rod_batch_axial_torques_nm"):
                raise SimulationError("the native library does not support commanded rod axial torques")
            values = (ct.c_double * (self.worlds * edges))()
            self._check(self._library.sbs_rod_batch_axial_torques_nm(handle, values, len(values)))
        return tuple(tuple(values[world * edges:(world + 1) * edges]) for world in range(self.worlds))

    def enable_elastic_torsion(self, torsional_rigidity_nm2: float) -> None:
        """Set rod torsional rigidity in N·m². A positive value requires axial rolling; zero disables torsion."""
        rigidity = float(torsional_rigidity_nm2)
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_rod_batch_enable_elastic_torsion"):
                raise SimulationError("the native library does not support rod elastic torsion")
            self._check(self._library.sbs_rod_batch_enable_elastic_torsion(handle, rigidity))

    def set_elastic_torsion_midpoint(self, enabled: bool = True) -> None:
        """Choose implicit midpoint integration for worlds with elastic torsion enabled."""
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_rod_batch_set_elastic_torsion_midpoint"):
                raise SimulationError("the native library does not support elastic torsion midpoint mode")
            self._check(self._library.sbs_rod_batch_set_elastic_torsion_midpoint(handle, int(bool(enabled))))

    def elastic_torsion_strains(self) -> tuple[tuple[float, ...], ...]:
        """Read unwrapped elastic twist angles in radians, ordered by world and interior node."""
        interior_nodes = self.vertices - 2
        count = self.worlds * interior_nodes
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_rod_batch_elastic_torsion_strains"):
                raise SimulationError("the native library does not support rod elastic torsion")
            strains = (ct.c_double * count)()
            self._check(self._library.sbs_rod_batch_elastic_torsion_strains(handle, strains, count))
        return tuple(tuple(strains[world * interior_nodes:(world + 1) * interior_nodes]) for world in range(self.worlds))

    def set_cloth_self_contact(self, enabled=True, *, friction=0.0):
        """Enable cloth self-contact with a dimensionless Coulomb coefficient."""
        with self._lock:
            handle = self._handle()
            enabled = bool(enabled)
            friction = float(friction)
            if not math.isfinite(friction) or friction < 0.0:
                raise ValueError("cloth self-contact friction must be finite and nonnegative")
            if enabled and friction > 0.0:
                set_friction = getattr(self._library, "sbs_set_cloth_self_contact_friction", None)
                if set_friction is None:
                    raise SimulationError("cloth self-contact friction requires Softbody Sim 0.25 or newer")
                self._check(set_friction(handle, friction))
                return
            if not hasattr(self._library, "sbs_set_cloth_self_contact"):
                raise SimulationError("cloth self-contact requires a Softbody Sim 0.4 or newer library")
            self._check(self._library.sbs_set_cloth_self_contact(handle, int(enabled)))

    def diagnostics(self):
        """Read the most recent per-world diagnostics."""
        with self._lock:
            return self._diagnostics()

    def solid_diagnostics(self) -> tuple[SolidDiagnostics, ...]:
        """Read the last committed distortion, volume and contact data per solid world."""
        with self._lock:
            handle = self._handle()
            read = getattr(self._library, "sbs_solid_diagnostics", None)
            if read is None:
                raise SimulationError("solid diagnostics require Softbody Sim 0.28 or newer")
            rows = (_SolidDiagnostics * self.worlds)()
            self._check(read(handle, rows, len(rows)))
            return tuple(map(SolidDiagnostics._from_native, rows))

    def solid_plane_contacts(self) -> tuple[tuple[PlaneContact, ...], ...]:
        """Sparse frame-average contributions per world sorted by (plane, vertex)."""
        with self._lock:
            handle = self._handle()
            read = getattr(self._library, "sbs_solid_plane_contacts", None)
            if read is None:
                raise SimulationError("the loaded library lacks solid plane contacts")
            counts = (ct.c_size_t * self.worlds)()
            self._check(read(handle, counts, self.worlds, None, 0))
            output = (_PlaneContact * sum(counts))()
            if output:
                self._check(read(handle, counts, self.worlds, output, len(output)))
        offset = 0
        rows = []
        for count in counts:
            rows.append(tuple(PlaneContact(r.plane, r.vertex, r.force_n.tuple(), r.torque_nm.tuple())
                              for r in output[offset:offset + count]))
            offset += count
        return tuple(rows)

    def solid_plane_reactions(self) -> tuple[tuple[PlaneReaction, ...], ...]:
        """Return [world][plane] for the last accepted XPBD frame with only planes.

        Includes normal and friction corrections. Reset clears that world's rows.
        """
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_solid_plane_reactions"):
                raise SimulationError("the loaded library lacks solid plane reactions")
            counts = (ct.c_size_t * self.worlds)()
            self._check(self._library.sbs_solid_plane_reaction_counts(handle, counts, self.worlds))
            output = (_MeshReaction * sum(counts))()
            self._check(self._library.sbs_solid_plane_reactions(handle, output, len(output)))
        rows = iter(output)
        return tuple(tuple(PlaneReaction(r.force_n.tuple(), r.torque_nm.tuple())
                           for r in (next(rows) for _ in range(count))) for count in counts)

    def solid_elastic_response(self) -> tuple[SolidElasticResponse, ...]:
        """Evaluate elastic stress, energy and nodal force for each current solid world.

        Forces are the negative energy gradient, including at anchors. Contact,
        inertia, gravity, damping and applied loads are excluded.
        """
        with self._lock:
            handle = self._handle()
            read = getattr(self._library, "sbs_solid_elastic_response", None)
            if read is None:
                raise SimulationError("the native library does not support solid elastic response")
            count = ct.c_size_t()
            self._check(self._library.sbs_solid_element_count(handle, ct.byref(count)))
            cells = count.value
            rows = (_SolidElementResponse * (self.worlds * cells))()
            forces = (_Vec3 * (self.worlds * self.vertices))()
            self._check(read(handle, rows, len(rows), forces, len(forces)))
        return tuple(
            SolidElasticResponse(
                tuple(SolidElementResponse(tuple(row.cauchy_pa), row.strain_energy_j, row.volume_ratio)
                      for row in rows[w * cells:(w + 1) * cells]),
                tuple(f.tuple() for f in forces[w * self.vertices:(w + 1) * self.vertices]),
            )
            for w in range(self.worlds)
        )

    def set_vertex_forces(self, forces: Iterable[Iterable[Iterable[float]]] | None = None) -> None:
        """Hold force vectors in N across substeps and frames until changed or reset.

        Give one XYZ vector per vertex per world, including pinned vertices.
        Pinned entries are stored as commands and have no effect on motion.
        Pass None to clear the commands in every world.
        """
        set_forces = getattr(self._library, "sbs_set_vertex_forces", None)
        if set_forces is None:
            raise SimulationError("the native library does not support commanded vertex forces")
        values = None
        if forces is not None:
            values = _vertex_force_values(forces, (self.worlds, self.vertices, 3))
        with self._lock:
            self._check(set_forces(self._handle(), values, len(values) if values is not None else 0))

    def vertex_forces(self) -> tuple[tuple[tuple[float, float, float], ...], ...]:
        """Read held force commands in N as world, vertex and XYZ tuples."""
        with self._lock:
            handle = self._handle()
            get_forces = getattr(self._library, "sbs_get_vertex_forces", None)
            if get_forces is None:
                raise SimulationError("the native library does not support commanded vertex forces")
            stride = 3 * self.vertices
            values = (ct.c_double * (self.worlds * stride))()
            self._check(get_forces(handle, values, len(values)))
        return tuple(
            tuple(tuple(values[i:i + 3]) for i in range(start, start + stride, 3))
            for start in range(0, len(values), stride)
        )

    def rod_forces(self):
        """Return signed axial forces per edge and contact force vectors per vertex, in N."""
        edges = self.vertices - 1
        axial = (ct.c_double * (self.worlds * edges))()
        contact = (_Vec3 * (self.worlds * self.vertices))()
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_rod_forces"):
                raise SimulationError("rebuild the Rust library to read per-edge and per-vertex forces")
            self._check(self._library.sbs_rod_forces(handle, axial, len(axial), contact, len(contact)))
        return (
            tuple(tuple(axial[world * edges + i] for i in range(edges)) for world in range(self.worlds)),
            tuple(tuple(contact[world * self.vertices + i].tuple() for i in range(self.vertices))
                  for world in range(self.worlds)),
        )

    def rod_mesh_reactions(self):
        """Return `[world][mesh]` obstacle wrenches about each instance's translation."""
        with self._lock:
            handle = self._handle()
            if not hasattr(self._library, "sbs_rod_mesh_reactions"):
                raise SimulationError("rod mesh reactions require a Softbody Sim 0.3 or newer library")
            if hasattr(self._library, "sbs_rod_mesh_reaction_counts"):
                counts = (ct.c_size_t * self.worlds)()
                self._check(self._library.sbs_rod_mesh_reaction_counts(handle, counts, len(counts)))
            else:
                count = ct.c_size_t()
                self._check(self._library.sbs_rod_mesh_reaction_count(handle, ct.byref(count)))
                counts = (count.value,) * self.worlds
            output = (_MeshReaction * sum(counts))()
            self._check(self._library.sbs_rod_mesh_reactions(handle, output, len(output)))
        rows = []
        offset = 0
        for count in counts:
            rows.append(tuple(MeshReaction(row.force_n.tuple(), row.torque_nm.tuple())
                              for row in output[offset:offset + count]))
            offset += count
        return tuple(rows)

    def _diagnostics(self):
        rows = (_Diagnostics * self.worlds)()
        self._check(self._library.sbs_diagnostics(self._handle(), rows, self.worlds))
        return tuple(map(Diagnostics._from_native, rows))

    def _targets(self, anchors):
        if anchors is None:
            return ()
        rows = tuple(tuple(row) for row in anchors)
        if len(rows) != self.worlds or any(len(row) != self.pins for row in rows):
            raise ValueError(f"anchor targets must have shape ({self.worlds}, {self.pins}, 3)")
        return tuple(_vector(target) for row in rows for target in row)

    def _world_mask(self, active_worlds):
        if active_worlds is None:
            return None
        flags = tuple(map(bool, active_worlds))
        if len(flags) != self.worlds:
            raise ValueError("active_worlds must contain one flag per world")
        return (ct.c_uint8 * self.worlds)(*flags)

    def step_coupled_sliders(self, *, config, world_meshes, world_sliders, states, forces,
                             anchors=None, colliders=(), options=SliderCouplingOptions(), active_worlds=None):
        """Solve one rod physics substep with independent axial contact feedback in each world.

        Supply each mesh at its slider reference coordinate, at the carrier pose for
        the end of the substep. The carrier's surface velocity and slider motion are
        combined in the contact solve. Pass the returned slider states to the next
        call. Save them alongside the rod checkpoint when replaying a rollout.

        A rejection preserves its world's beginning states. A residual rejection
        includes candidate forces. A numerical failure has no candidate diagnostics.
        Invalid inputs raise an exception and preserve the whole batch.
        """
        if not hasattr(self._library, "sbs_step_coupled_sliders"):
            raise SimulationError("this library does not support batched slider coupling")
        mask = self._world_mask(active_worlds)
        meshes = _world_rows(world_meshes, self.worlds, "world_meshes")
        sliders = _world_rows(world_sliders, self.worlds, "world_sliders")
        state_rows = _world_rows(states, self.worlds, "states")
        force_rows = _world_rows(forces, self.worlds, "forces")
        flat_meshes = tuple(mesh for row in meshes for mesh in row)
        if any(not isinstance(mesh, MeshCollider) for mesh in flat_meshes):
            raise TypeError("meshes must be MeshCollider instances")
        entries = []
        for joints, incoming, loads in zip(sliders, state_rows, force_rows):
            if len(joints) != len(incoming) or len(joints) != len(loads):
                raise ValueError("states and forces must match the slider count in each world")
            for joint, state, force in zip(joints, incoming, loads):
                if not isinstance(joint, MeshSlider) or not isinstance(joint.parameters, SliderParameters):
                    raise TypeError("sliders must be MeshSlider instances with SliderParameters")
                if not isinstance(state, SliderState):
                    raise TypeError("states must be SliderState instances")
                drive = joint.parameters
                entries.append(_CoupledSlider(
                    _size(joint.mesh_index), _vector(joint.axis), joint.reference_position_m,
                    _SliderParameters(drive.mass_kg, drive.stiffness_n_m, drive.damping_n_s_m,
                                      drive.target_m, drive.lower_m, drive.upper_m),
                    _SliderState(state.position_m, state.speed_m_s), force,
                ))
        targets = self._targets(anchors)
        obstacles = tuple(collider._native for collider in colliders)
        native_meshes = (_MovingMeshInstance * len(flat_meshes))(*(
            mesh._native_moving(self._library) for mesh in flat_meshes
        ))
        offsets = _offsets(sliders)
        scene = _SliderInput(
            (_Vec3 * len(targets))(*targets), len(targets), (_Collider * len(obstacles))(*obstacles), len(obstacles),
            native_meshes, len(native_meshes), _offsets(meshes), (_CoupledSlider * len(entries))(*entries),
            len(entries), offsets, len(offsets),
        )
        slider_output = (_SliderResult * len(entries))()
        world_output = (_SliderWorldResult * self.worlds)()
        native_options = _SliderOptions(_size(options.max_trials), options.tolerance_m, options.trust_radius_m)
        with self._lock:
            self._check(self._library.sbs_step_coupled_sliders(
                self._handle(), config._native(), ct.byref(scene), native_options, mask, 0 if mask is None else len(mask),
                slider_output, len(slider_output), world_output, len(world_output),
            ))
        status_names = ("skipped", "advanced", "residual_tolerance", "numerical_failure")
        results = []
        for world, result in enumerate(world_output):
            row = slider_output[offsets[world]:offsets[world + 1]]
            has_candidate = result.status in (1, 2)
            results.append(SliderWorldResult(
                status_names[result.status],
                tuple(SliderState(item.state.position_m, item.state.speed_m_s) for item in row),
                tuple(item.contact_force_n for item in row) if has_candidate else None,
                result.residual_m if has_candidate else None, result.trials,
            ))
        return tuple(results)

    def _coupled_scene(self, anchors, colliders, world_meshes, world_hinges, states, torques):
        meshes = _world_rows(world_meshes, self.worlds, "world_meshes")
        hinges = _world_rows(world_hinges, self.worlds, "world_hinges")
        states = _world_rows(states, self.worlds, "states")
        torques = _world_rows(torques, self.worlds, "torques")
        flat_meshes = tuple(mesh for row in meshes for mesh in row)
        if any(not isinstance(mesh, MeshCollider) for mesh in flat_meshes):
            raise TypeError("meshes must be MeshCollider instances")
        entries = []
        for definitions, incoming, loads in zip(hinges, states, torques):
            if len(definitions) != len(incoming) or len(definitions) != len(loads):
                raise ValueError("states and torques must match the hinge count in each world")
            for hinge, state, torque in zip(definitions, incoming, loads):
                if not isinstance(hinge, MeshHinge) or not isinstance(hinge.parameters, HingeParameters):
                    raise TypeError("hinges must be MeshHinge instances with HingeParameters")
                if not isinstance(state, HingeState):
                    raise TypeError("states must be HingeState instances")
                entries.append(_CoupledHinge(_size(hinge.mesh_index), _vector(hinge.pivot), _vector(hinge.axis),
                                            hinge.reference_angle_rad, hinge.parameters._native(), state._native(), torque))
        targets = self._targets(anchors)
        obstacles = tuple(collider._native for collider in colliders)
        mesh_offsets, hinge_offsets = _offsets(meshes), _offsets(hinges)
        native_meshes = (_MovingMeshInstance * len(flat_meshes))(*(
            mesh._native_moving(self._library) for mesh in flat_meshes
        ))
        scene = _CoupledInput(
            (_Vec3 * len(targets))(*targets), len(targets), (_Collider * len(obstacles))(*obstacles), len(obstacles),
            native_meshes, len(native_meshes), mesh_offsets, (_CoupledHinge * len(entries))(*entries),
            len(entries), hinge_offsets, len(hinge_offsets),
        )
        # The C mesh instances hold raw pointers, so pin temporary mesh owners to the scene.
        scene._mesh_owners = flat_meshes
        return scene

    def step_coupled_hinges(self, *, config, anchors=None, colliders=(), world_meshes,
                            world_hinges, states, torques, options=CouplingOptions(), active_worlds=None):
        """Try one rod physics substep per world with independent hinge convergence tests.

        The mesh poses at hinged indices are authored at their reference angles.
        Tolerance rejections keep that world's rod and hinges at their starting
        states. Candidate torques and residuals remain available in the results.
        An optional per-world mask leaves skipped worlds intact and reports zero trials.
        An invalid input or solver error leaves the entire batch unchanged.
        """
        if not hasattr(self._library, "sbs_step_coupled_hinges"):
            raise SimulationError("batched hinge coupling requires a Softbody Sim 0.8 or newer library")
        if active_worlds is not None and not hasattr(self._library, "sbs_step_selected_coupled_hinges"):
            raise SimulationError("this library does not support selecting coupled worlds")
        mask = self._world_mask(active_worlds)
        scene = self._coupled_scene(anchors, colliders, world_meshes, world_hinges, states, torques)
        hinge_output = (_CoupledHingeResult * scene.hinge_count)()
        world_output = (_CoupledWorldResult * self.worlds)()
        with self._lock:
            prefix = (self._handle(), config._native(), ct.byref(scene), options._native())
            outputs = (hinge_output, len(hinge_output), world_output, len(world_output))
            if mask is None:
                self._check(self._library.sbs_step_coupled_hinges(*prefix, *outputs))
            else:
                self._check(self._library.sbs_step_selected_coupled_hinges(*prefix, mask, len(mask), *outputs))
        offsets = scene.hinge_offsets
        return tuple(_decode_coupled_result(output, hinge_output[offsets[world]:offsets[world + 1]])
                     for world, output in enumerate(world_output))

    def _coupled_prediction_seed(self, scene, previous_contact_torques_nm):
        if previous_contact_torques_nm is None:
            return None, 0
        rows = tuple(tuple(row) for row in previous_contact_torques_nm)
        if not rows:
            return None, 0
        offsets = scene.hinge_offsets
        if len(rows) != self.worlds or any(len(row) != offsets[i + 1] - offsets[i] for i, row in enumerate(rows)):
            raise ValueError("previous_contact_torques_nm must provide one torque per hinge in every world")
        seed = (ct.c_double * scene.hinge_count)(*(float(value) for row in rows for value in row))
        return seed, len(seed)

    def step_coupled_hinge_block(self, config, world_meshes, world_hinges, states, torques, *, steps: int,
                                 anchors=None, colliders=(), options=CouplingOptions(), active_worlds=None,
                                 predict_contact: bool = False,
                                 previous_contact_torques_nm: Iterable[Iterable[float]] | None = None,
                                 ) -> tuple[CoupledHingeBlockResult, ...]:
        """Hold commands over consecutive coupled physics substeps in each selected world.

        Each strict rejection stops its world at the last accepted substep.
        Mean torque includes accepted substeps only. A skipped world has zero
        trials and returns its input hinge states. An invalid input or solver
        error restores the entire batch to the start of the block.

        Opt into predicting contact from the last accepted torque with
        ``predict_contact=True``. Supply initial torques in world and hinge
        order, or start the first step cold. A prediction must meet the
        angular tolerance to commit. An attempted prediction can add one
        trial to the ordinary solve budget.
        """
        if not predict_contact and previous_contact_torques_nm is not None:
            raise ValueError("previous_contact_torques_nm requires predict_contact=True")
        if predict_contact:
            native_step = getattr(self._library, "sbs_step_coupled_hinge_block_with_prediction", None)
            if native_step is None:
                raise SimulationError("the native library does not support coupled hinge contact prediction")
            world_result_type = _PredictedCoupledHingeBlockWorldResult
        else:
            native_step = getattr(self._library, "sbs_step_coupled_hinge_block", None)
            if native_step is None:
                raise SimulationError("the native library does not support coupled hinge blocks")
            world_result_type = _CoupledHingeBlockWorldResult
        steps = _size(steps)
        if steps == 0:
            raise ValueError("a coupled hinge block requires at least one step")
        mask = self._world_mask(active_worlds)
        scene = self._coupled_scene(anchors, colliders, world_meshes, world_hinges, states, torques)
        seed = self._coupled_prediction_seed(scene, previous_contact_torques_nm) if predict_contact else ()
        hinge_output = (_CoupledHingeBlockHingeResult * scene.hinge_count)()
        world_output = (world_result_type * self.worlds)()
        with self._lock:
            self._check(native_step(
                self._handle(), config._native(), ct.byref(scene), options._native(), steps, mask,
                len(mask) if mask is not None else 0, *seed,
                hinge_output, len(hinge_output), world_output, len(world_output),
            ))
        results = []
        offsets = scene.hinge_offsets
        for world, output in enumerate(world_output):
            row = hinge_output[offsets[world]:offsets[world + 1]]
            block = output.block if predict_contact else output
            last = _decode_coupled_result(block.last_result, tuple(item.last_result for item in row))
            mean = tuple(item.mean_contact_torque_nm for item in row) if block.steps_completed else None
            fields = (block.steps_completed, last, mean, block.total_trials)
            if predict_contact:
                fields += (output.predictions_attempted, output.predictions_accepted,
                           output.max_accepted_residual_rad if block.steps_completed else None)
            results.append(CoupledHingeBlockResult(*fields))
        return tuple(results)

    def advance_coupled_interval(self, *, config, states, prepare, colliders=(),
                                 options=CouplingOptions(), retry_trial_budgets=(),
                                 max_halvings=0, start_times_s=None, active_worlds=None):
        """Retry or subdivide a nominal interval independently for each selected world.

        ``prepare(world, start_s, end_s, hinge_states)`` supplies a CoupledSubstepInput.
        It may inspect the batch and must leave it unchanged. Supply end poses and
        end targets for every pin, in pin order. An exhausted world rolls back its
        whole interval. An exception rolls back the selected worlds and propagates.
        """
        if not hasattr(self._library, "sbs_checkpoint_restore_selected"):
            raise SimulationError("adaptive coupling requires a Softbody Sim 0.9 or newer library")
        if config.substeps != 1:
            raise ValueError("adaptive coupling requires config.substeps=1")
        max_halvings = _size(max_halvings)
        minimum_dt = math.ldexp(config.dt, -max_halvings)
        if not math.isfinite(config.dt * config.dt) or minimum_dt <= 0 or minimum_dt * minimum_dt < sys.float_info.min:
            raise ValueError("nominal interval or minimum substep is outside the numerical range")
        budgets = tuple(map(_size, (options.max_trials, *retry_trial_budgets)))
        if not budgets[0] or any(right <= left for left, right in zip(budgets, budgets[1:])):
            raise ValueError("retry trial budgets must be strictly increasing positive integers")
        bases = (0.0,) * self.worlds if start_times_s is None else tuple(map(float, start_times_s))
        active = (True,) * self.worlds if active_worlds is None else tuple(map(bool, active_worlds))
        if len(bases) != self.worlds or len(active) != self.worlds:
            raise ValueError("start times and active flags must contain one entry per world")
        if any(not math.isfinite(t) or not math.isfinite(t + config.dt) or t + minimum_dt <= t for t in bases):
            raise ValueError("start times cannot resolve the requested substep")
        starting_states = _world_rows(states, self.worlds, "states")
        scene_colliders = tuple(colliders)
        progress = [_IntervalProgress(row, [(0.0, 1.0, 0)] if enabled else [])
                    for row, enabled in zip(starting_states, active)]
        if any(active):
            with self._lock, self.checkpoint() as checkpoint:
                try:
                    self._advance_coupled_intervals(config, prepare, bases, scene_colliders, options,
                                                    budgets, max_halvings, progress, checkpoint)
                except BaseException:
                    self.restore(checkpoint, active_worlds=active)
                    raise
        return tuple(CoupledIntervalResult(
            enabled, enabled and not row.failed, initial if row.failed else row.states,
            0 if row.failed else row.completed, row.completed if row.failed else 0,
            row.rejected_attempts, row.trials, 0.0 if row.failed else row.max_residual,
            row.last_rejected_residual,
        ) for enabled, initial, row in zip(active, starting_states, progress))

    def _advance_coupled_intervals(self, config, prepare, bases, colliders, options,
                                    budgets, max_halvings, progress, checkpoint):
        while any(row.pending for row in progress):
            depth = min(row.pending[-1][2] for row in progress if row.pending)
            intervals = {i: row.pending.pop() for i, row in enumerate(progress)
                         if row.pending and row.pending[-1][2] == depth}
            inputs = [CoupledSubstepInput(anchors=((0, 0, 0),) * self.pins) for _ in progress]
            states = [()] * self.worlds
            for i, (left, right, _) in intervals.items():
                states[i] = progress[i].states
                start_s, end_s = bases[i] + left * config.dt, bases[i] + right * config.dt
                if end_s <= start_s:
                    raise ValueError("start times cannot resolve the selected substep")
                supplied = prepare(i, start_s, end_s, states[i])
                if not isinstance(supplied, CoupledSubstepInput):
                    raise ValueError("prepare must return CoupledSubstepInput with every pin target for the world")
                targets = tuple(tuple(target) for target in supplied.anchors)
                if len(targets) != self.pins:
                    raise ValueError("prepare must return one target per pin")
                inputs[i] = CoupledSubstepInput(tuple(supplied.meshes), tuple(supplied.hinges),
                                               tuple(supplied.torques), targets)
            substep = replace(config, dt=math.ldexp(config.dt, -depth))
            pending = set(intervals)
            for budget in budgets:
                if not pending:
                    break
                results = self.step_coupled_hinges(
                    config=substep, colliders=colliders, anchors=[item.anchors for item in inputs],
                    world_meshes=[item.meshes for item in inputs], world_hinges=[item.hinges for item in inputs],
                    states=states, torques=[item.torques for item in inputs],
                    options=replace(options, max_trials=budget),
                    active_worlds=[i in pending for i in range(self.worlds)],
                )
                for i, result in enumerate(results):
                    if i not in pending:
                        continue
                    row = progress[i]
                    row.trials += result.trials
                    if result.accepted:
                        row.states = result.states
                        row.completed += 1
                        row.max_residual = max(row.max_residual, result.residual_rad)
                        pending.remove(i)
                    else:
                        row.rejected_attempts += 1
                        row.last_rejected_residual = result.residual_rad
            undo = [False] * self.worlds
            for i in sorted(pending):
                left, right, _ = intervals[i]
                row = progress[i]
                if depth == max_halvings:
                    row.failed = True
                    row.pending.clear()
                    undo[i] = row.completed > 0
                else:
                    middle = (left + right) * 0.5
                    row.pending.extend(((middle, right, depth + 1), (left, middle, depth + 1)))
            if any(undo):
                self.restore(checkpoint, active_worlds=undo)

    def _mesh_rows(self, meshes, world_meshes):
        meshes = tuple(meshes)
        offsets = []
        if world_meshes is not None:
            if meshes:
                raise ValueError("provide either shared meshes or world_meshes")
            per_world = tuple(tuple(row) for row in world_meshes)
            if len(per_world) != self.worlds:
                raise ValueError("world_meshes must contain one mesh list per world")
            offsets.append(0)
            for row in per_world:
                offsets.append(offsets[-1] + len(row))
            meshes = tuple(instance for row in per_world for instance in row)
        if any(not isinstance(instance, MeshCollider) for instance in meshes):
            raise TypeError("meshes must be MeshCollider instances")
        return meshes, offsets

    def step_projected_interface(self, other, *, vertices, faces, normal, max_offset_m, friction=0.,
                                 tolerance_m=1e-8, config=StepConfig(), anchors=None, other_anchors=None):
        """Reproject boundary probes onto a single-valued patch every XPBD substep.

        Supply a fixed world normal from self to other and triangle index triples
        on other. Leaving the patch or exceeding the substep limits rolls back both batches.
        """
        if (not isinstance(other, Batch) or other is self or self._library is not other._library
                or self.worlds != other.worlds):
            raise ValueError("need distinct equal-size batches from the same Simulator")
        step = getattr(self._library, "sbs_step_projected_interface", None)
        if step is None:
            raise SimulationError("the loaded library lacks projected interface support")
        indices = tuple(map(_size, vertices))
        triangles = tuple(tuple(map(_size, face)) for face in faces)
        if not indices or not triangles or any(len(f) != 3 for f in triangles):
            raise ValueError("supply at least one vertex and nonempty triangle triples")
        n, m = len(indices), len(triangles)
        patch = _SolidInterface(_vector(normal), friction, max_offset_m, tolerance_m)
        left, right = self._targets(anchors), other._targets(other_anchors)
        output = (_ProjectedReading * (n * self.worlds))()
        first, second = sorted((self, other), key=id)
        with first._lock, second._lock:
            self._check(step(self._handle(), other._handle(), config._native(), patch,
                             (ct.c_size_t * n)(*indices), n, ((ct.c_size_t * 3) * m)(*triangles), m,
                             (_Vec3 * len(left))(*left), len(left),
                             (_Vec3 * len(right))(*right), len(right), output, len(output)))

        def decode(row):
            r, p = row.reading, row.point
            return ProjectedReading(r.force_on_second_n.tuple(), r.gap_m, r.offset_m,
                                    InterfacePoint(p.vertex, tuple(p.face), tuple(p.weights)))
        return tuple(tuple(map(decode, output[i:i+n])) for i in range(0, len(output), n))

    def step_solid_interface(self, other, *, points, normal, max_offset_m, friction=0.,
                             tolerance_m=1e-8, config=StepConfig(), anchors=None, other_anchors=None):
        """Advance two XPBD batches atomically with a fixed small-sliding patch.

        The world normal points from this solid into other. Returns readings
        indexed by world and point. Both batches must use the same Simulator.
        """
        if (not isinstance(other, Batch) or other is self or self._library is not other._library
                or self.worlds != other.worlds):
            raise ValueError("need distinct equal-size batches from the same Simulator")
        step = getattr(self._library, "sbs_step_solid_interface", None)
        if step is None:
            raise SimulationError("the loaded library lacks solid interface support")
        patch = _SolidInterface(_vector(normal), friction, max_offset_m, tolerance_m)
        samples = tuple(p._native() for p in points)
        n = len(samples)
        if not n:
            raise ValueError("interface requires at least one point")
        left, right = self._targets(anchors), other._targets(other_anchors)
        output = (_InterfaceReading * (n * self.worlds))()
        first, second = sorted((self, other), key=id)
        with first._lock, second._lock:
            self._check(step(self._handle(), other._handle(), config._native(), patch,
                             (_InterfacePoint * n)(*samples), n,
                             (_Vec3 * len(left))(*left), len(left),
                             (_Vec3 * len(right))(*right), len(right), output, len(output)))
        return tuple(tuple(InterfaceReading(r.force_on_second_n.tuple(), r.gap_m, r.offset_m)
                           for r in output[i:i+n]) for i in range(0, len(output), n))

    def step(self, *, config=StepConfig(), anchors=None, colliders=(), meshes=(), world_meshes=None):
        """Advance one frame with shared obstacles or an independent mesh list per world."""
        targets = self._targets(anchors)
        obstacles = tuple(collider._native for collider in colliders)
        meshes, offsets = self._mesh_rows(meshes, world_meshes)
        with self._lock:
            arguments = (
                self._handle(), config._native(), (_Vec3 * len(targets))(*targets), len(targets),
                (_Collider * len(obstacles))(*obstacles), len(obstacles),
            )
            if offsets:
                if not hasattr(self._library, "sbs_step_with_world_meshes"):
                    raise SimulationError("world-specific meshes require a Softbody Sim 0.6 or newer library")
                instances = (_MovingMeshInstance * len(meshes))(*(
                    instance._native_moving(self._library) for instance in meshes
                ))
                native_offsets = (ct.c_size_t * len(offsets))(*offsets)
                self._check(self._library.sbs_step_with_world_meshes(
                    *arguments, instances, len(instances), native_offsets, len(native_offsets),
                ))
            elif meshes:
                if not hasattr(self._library, "sbs_step_with_meshes"):
                    raise SimulationError("triangle mesh contact requires a Softbody Sim 0.3 or newer library")
                if any(instance._has_velocity() for instance in meshes):
                    if not hasattr(self._library, "sbs_step_with_moving_meshes"):
                        raise SimulationError("moving mesh contact requires a Softbody Sim 0.5 or newer library")
                    instances = (_MovingMeshInstance * len(meshes))(*(
                        instance._native_moving(self._library) for instance in meshes
                    ))
                    self._check(self._library.sbs_step_with_moving_meshes(*arguments, instances, len(instances)))
                else:
                    instances = (_MeshInstance * len(meshes))(*(instance._native(self._library) for instance in meshes))
                    self._check(self._library.sbs_step_with_meshes(*arguments, instances, len(instances)))
            else:
                self._check(self._library.sbs_step(*arguments))
            return self._diagnostics()

    def step_solid_adaptive(self, *, config=StepConfig(), anchors=None, colliders=(),
                            meshes=(), world_meshes=None, active_worlds=None, max_halvings=2,
                            position_tolerance_m=None, minimum_volume_ratio=None,
                            near_cap_comparison=False) -> tuple[SolidAdaptiveResult, ...]:
        """Try one full frame per selected solid with at most eight timestep halvings.

        Retry inversion, collapse or unresolved surface contact from the entry state with doubled substeps.
        Each attempt uses the same frame duration, anchor targets, held forces and obstacles.
        Pass hard, static mesh colliders in ``meshes`` or one list per world in ``world_meshes``. Returns
        one result per world. A rejected world retains its entry state and diagnostics.
        Successful neighbors commit their own results. Read diagnostics with
        ``solid_diagnostics()``. ``substeps`` is the last tried budget.

        A positive ``position_tolerance_m`` requires at least one halving.
        The finer of two consecutive valid frames commits when their largest
        final nodal position difference meets the tolerance. The result
        reports this discrepancy in metres and counts each valid comparison.

        ``near_cap_comparison`` may compare 3/4 of the maximum budget (rounded
        down) with the maximum when the latter is valid but its preceding trial
        failed. If surface contact fails at the maximum, it may compare 1/2 and
        3/4 of that budget instead. Both solves use the same entry state. The tolerance scales by
        ``fine/coarse - 1``. Results count those solves in ``near_cap_attempts``
        and in ``attempts``. This discrepancy is a sensitivity estimate.

        ``minimum_volume_ratio`` enables a unilateral lower bound on signed
        tetrahedral volume divided by its rest volume, strictly between 0 and 1.
        It reports corrections and the minimum measured substep ratio in the last
        attempt. A rejected world preserves its entry state.
        """
        limit = index(max_halvings)
        if not 0 <= limit <= 8:
            raise ValueError("max_halvings must be between 0 and 8")
        if position_tolerance_m is not None:
            position_tolerance_m = float(position_tolerance_m)
            if not math.isfinite(position_tolerance_m) or position_tolerance_m <= 0:
                raise ValueError("position_tolerance_m must be positive and finite")
            if limit < 1:
                raise ValueError("a position tolerance requires at least one halving")
        if near_cap_comparison and position_tolerance_m is None:
            raise ValueError("near_cap_comparison requires position_tolerance_m")
        if minimum_volume_ratio is not None:
            minimum_volume_ratio = float(minimum_volume_ratio)
            if not 0 < minimum_volume_ratio < 1:
                raise ValueError("minimum_volume_ratio must be strictly between 0 and 1")
        meshes, offsets = self._mesh_rows(meshes, world_meshes)
        if meshes or near_cap_comparison:
            step = getattr(self._library, "sbs_step_solid_adaptive_with_meshes", None)
            if step is None:
                raise SimulationError("adaptive solid mesh contact requires Softbody Sim 0.38 or newer")
            rows = (_SolidVolumeReport * self.worlds)()
            options = (minimum_volume_ratio or 0.0, position_tolerance_m or 0.0)
            decode = SolidAdaptiveResult._from_volume_native
        elif minimum_volume_ratio is not None:
            step = getattr(self._library, "sbs_step_solid_adaptive_with_volume_floor", None)
            if step is None:
                raise SimulationError("solid volume floors require Softbody Sim 0.35 or newer")
            rows = (_SolidVolumeReport * self.worlds)()
            options = (minimum_volume_ratio, position_tolerance_m or 0.0)
            decode = SolidAdaptiveResult._from_volume_native
        elif position_tolerance_m is None:
            step = getattr(self._library, "sbs_step_solid_adaptive", None)
            if step is None:
                raise SimulationError("adaptive solid stepping requires Softbody Sim 0.33 or newer")
            rows = (_SolidAdaptiveReport * self.worlds)()
            options = ()
            decode = SolidAdaptiveResult._from_native
        else:
            step = getattr(self._library, "sbs_step_solid_adaptive_with_accuracy", None)
            if step is None:
                raise SimulationError("solid position tolerances require Softbody Sim 0.34 or newer")
            rows = (_SolidAccuracyReport * self.worlds)()
            options = (position_tolerance_m,)
            decode = SolidAdaptiveResult._from_accuracy_native
        targets = self._targets(anchors)
        targets = (_Vec3 * len(targets))(*targets)
        obstacles = tuple(collider._native for collider in colliders)
        obstacles = (_Collider * len(obstacles))(*obstacles)
        flags = self._world_mask(active_worlds)
        with self._lock:
            scene = ()
            if meshes or near_cap_comparison:
                instances = (_MovingMeshInstance * len(meshes))(*(
                    instance._native_moving(self._library) for instance in meshes
                ))
                scene = (instances, len(instances), (ct.c_size_t * len(offsets))(*offsets), len(offsets))

            def run(budget, mask, halvings, tolerances):
                self._check(step(
                    self._handle(), budget._native(), targets, len(targets), obstacles, len(obstacles),
                    *scene, mask, 0 if mask is None else len(mask), halvings, *tolerances, rows, len(rows),
                ))
                return tuple(map(decode, rows))

            reports = run(config, flags, limit, options)
            if not near_cap_comparison:
                return reports

            def fixed_trial(substeps, mask):
                return run(replace(config, substeps=substeps), self._world_mask(mask), 0, (options[0], 0.0))

            cap = config.substeps * 2**limit
            for reason, coarse, fine in (
                    ("no_valid_comparison", 3 * cap // 4, cap),
                    ("mesh_contact_unresolved", cap // 2, 3 * cap // 4)):
                selected = tuple(row.reason == reason and row.near_cap_attempts == 0 for row in reports)
                if fine > coarse and coarse > 0 and (coarse, fine) != (cap // 2, cap) and any(selected):
                    reports = self._complete_solid_near_cap(reports, selected, coarse, fine,
                                                            position_tolerance_m, fixed_trial)
            return reports

    def _complete_solid_near_cap(self, reports, bracket, coarse, fine, tolerance, fixed_trial):
        keep = [False] * self.worlds
        outcomes = list(reports)
        # Failed worlds have already rolled back, so the checkpoint also retains
        # successful neighbors at their newly committed states.
        with self.checkpoint() as entry:
            try:
                coarse_rows = fixed_trial(coarse, bracket)
                fine_mask = tuple(row.accepted for row in coarse_rows)
                if any(fine_mask):
                    coarse_positions = self.observe().positions
                    self.restore(entry, active_worlds=fine_mask)
                    fine_rows = fixed_trial(fine, fine_mask)
                    fine_positions = self.observe().positions
                for world, (selected, base, coarse_row) in enumerate(zip(bracket, reports, coarse_rows, strict=True)):
                    if not selected:
                        continue
                    last = fine_rows[world] if coarse_row.accepted else coarse_row
                    attempts = 1 + int(coarse_row.accepted)
                    reason = last.reason if last.reason == "numerical_failure" else base.reason
                    estimate = None
                    if last.accepted:
                        estimate = max(math.dist(a, b) for a, b in zip(coarse_positions[world], fine_positions[world],
                                                                      strict=True))
                        if not math.isfinite(estimate):
                            reason = "numerical_failure"
                            estimate = None
                        elif estimate > tolerance * (fine / coarse - 1.0):
                            if base.reason == "no_valid_comparison":
                                reason = "accuracy_tolerance"
                        else:
                            keep[world] = True
                            reason = None
                    outcomes[world] = replace(last, accepted=keep[world], reason=reason,
                                              attempts=base.attempts + attempts, near_cap_attempts=attempts,
                                              estimated_position_error_m=estimate,
                                              comparisons=base.comparisons + int(estimate is not None))
            except BaseException:
                self.restore(entry, active_worlds=bracket)
                raise
            undo = tuple(selected and not accepted for selected, accepted in zip(bracket, keep, strict=True))
            if any(undo):
                self.restore(entry, active_worlds=undo)
        return tuple(outcomes)
