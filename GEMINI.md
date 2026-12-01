# GEMINI.md — Engineering Rules for `physics-profiler`

1. **Core Stack Only (No Heavy ML Frameworks)**
   - Use pure Python, `numpy`, `scipy`, `mujoco`, `opencv-contrib-python`, and `matplotlib`.
   - Never introduce PyTorch, TensorFlow, JAX, transformers, or heavyweight vision/ML frameworks.

2. **Deterministic Seeds Everywhere**
   - Every stochastic operation (synthetic measurement noise, optimization restarts, sampling, test fixtures) must accept an explicit `seed: int` and use a local `np.random.Generator` (`np.random.default_rng(seed)`). Never rely on global unseeded RNG state.

3. **Strict Type Hints**
   - All public and private functions, methods, dataclass fields, and module constants must carry explicit Python type annotations (`from __future__ import annotations`, `numpy.typing.NDArray`, etc.).

4. **No Fabricated Physics Approximations**
   - Every physical model, coordinate transform, contact law, and MuJoCo parameter mapping must be derived from exact rigid-body mechanics or MuJoCo's documented contact solver equations.
   - Never substitute arbitrary heuristic fudge factors, unverified magic constants, or silent fallbacks for physical parameters. If a solver is not yet implemented, raise `NotImplementedError`.
