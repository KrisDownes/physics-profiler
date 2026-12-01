"""Inverse-physics parameter identification modules (friction, restitution, inertia)."""

from .friction import FrictionEstimate, estimate_inclined_plane_friction
from .inertia import (
    InertiaEstimate,
    compute_point_mass_inertia,
    compute_primitive_inertia,
    estimate_from_balance_test,
    estimate_rigid_body_inertia,
    validate_inertia_parameters,
)
from .joint_sysid import DropObservation, JointContactEstimate, fit_joint_contact_model
from .online_filter import OnlineBouncePhysicsFilter, OnlinePosterior
from .restitution import (
    ApexProfile,
    RestitutionEstimate,
    detect_bounce_apexes,
    estimate_vertical_restitution,
    restitution_to_solref,
    solref_to_restitution,
)

__all__ = [
    "ApexProfile",
    "DropObservation",
    "FrictionEstimate",
    "InertiaEstimate",
    "JointContactEstimate",
    "OnlineBouncePhysicsFilter",
    "OnlinePosterior",
    "RestitutionEstimate",
    "compute_point_mass_inertia",
    "compute_primitive_inertia",
    "detect_bounce_apexes",
    "estimate_from_balance_test",
    "estimate_inclined_plane_friction",
    "estimate_rigid_body_inertia",
    "estimate_vertical_restitution",
    "fit_joint_contact_model",
    "restitution_to_solref",
    "solref_to_restitution",
    "validate_inertia_parameters",
]
