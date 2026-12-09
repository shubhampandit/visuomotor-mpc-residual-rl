"""Optimal control backends (Centroidal QP-MPC and optional Crocoddyl on Linux)."""

from hybrid_loco.control.centroidal_mpc import CentroidalMPC, MPCConfig

__all__ = ["CentroidalMPC", "MPCConfig"]
