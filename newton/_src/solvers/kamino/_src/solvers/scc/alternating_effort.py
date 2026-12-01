# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Solve bounded drives with the bilateral block in Alternating SCC."""

from __future__ import annotations

import warp as wp

from ...core.types import vec6f
from ...linalg import LLTBlockedRCMSolver
from .apgd_kernels import dense_matvec
from .decoupling import coupled_rows_entry
from .kernels import (
    _find_bilateral_factor_row_start,
    _find_bilateral_factor_row_start_rcm,
    _solve_bilateral_unilateral_response,
    _solve_bilateral_unilateral_response_cooperative,
)
from .types import SCCConfigStruct

wp.set_module_options({"enable_backward": False})


@wp.struct
class _EffortLayout:
    count: wp.array[wp.int32]
    first: wp.array[wp.int32]
    matrix_offset: wp.array[wp.int32]
    response_offset: wp.array[wp.int32]


@wp.kernel
def _assemble_drive_columns(
    layout: _EffortLayout,
    njc: wp.array[wp.int32],
    bcgo: wp.array[wp.int32],
    dim: wp.array[wp.int32],
    vio: wp.array[wp.int32],
    dense: wp.array2d[wp.float32],
    has_coupled_rows: wp.bool,
    coupled_row: wp.array2d[wp.int32],
    coupled_coef: wp.array2d[wp.float32],
    row_scale: wp.array[wp.float32],
    regularization: wp.array[wp.float32],
    row_offsets: wp.array[wp.int32],
    row_starts: wp.array[wp.int32],
    row_entries: wp.array[wp.int32],
    coords: wp.array2d[wp.int32],
    weighted: wp.array[vec6f],
    jacobian: wp.array[vec6f],
    coupling: wp.array[wp.float32],
    drive_matrix: wp.array[wp.float32],
):
    """Extract the bilateral-drive columns and the direct drive block."""
    world, i, j = wp.tid()
    n = layout.count[world]
    b = njc[world]
    if i >= b + n or j >= n:
        return
    first = bcgo[world] + layout.first[world]
    row = i
    if i >= b:
        row = first + i - b
    col = first + j

    value = wp.float32(0.0)
    if dense:
        value = dense[world, row * dim[world] + col]
    else:
        base = row_offsets[world]
        for a in range(row_starts[base + row], row_starts[base + row + 1]):
            ka = row_entries[a]
            for c in range(row_starts[base + col], row_starts[base + col + 1]):
                kc = row_entries[c]
                if coords[ka, 1] == coords[kc, 1]:
                    value += wp.dot(weighted[ka], jacobian[kc])
        vector_base = vio[world]
        value *= row_scale[vector_base + col]
        if row == col:
            value += regularization[vector_base + row]
        elif has_coupled_rows:
            value += coupled_rows_entry(vector_base + row, vector_base, col, coupled_row, coupled_coef, row_scale)

    if i < b:
        coupling[layout.response_offset[world] + i * n + j] = value
    else:
        drive_matrix[layout.matrix_offset[world] + (i - b) * n + j] = value


@wp.kernel
def _reduce_drive_matrix(
    layout: _EffortLayout,
    njc: wp.array[wp.int32],
    coupling: wp.array[wp.float32],
    response: wp.array[wp.float32],
    drive_matrix: wp.array[wp.float32],
):
    world, i, j = wp.tid()
    n = layout.count[world]
    if i >= n or j > i:
        return
    offset = layout.matrix_offset[world]
    value = wp.float64(drive_matrix[offset + i * n + j])
    start = layout.response_offset[world]
    for k in range(njc[world]):
        value -= wp.float64(coupling[start + k * n + i]) * wp.float64(response[start + k * n + j])
    drive_matrix[offset + i * n + j] = wp.float32(value)
    drive_matrix[offset + j * n + i] = wp.float32(value)


@wp.kernel
def _solve_drive_box(
    layout: _EffortLayout,
    bcgo: wp.array[wp.int32],
    bcio: wp.array[wp.int32],
    vio: wp.array[wp.int32],
    config: wp.array[SCCConfigStruct],
    block_iteration: wp.int32,
    drive_matrix: wp.array[wp.float32],
    velocity: wp.array[wp.float32],
    bias: wp.array[wp.float32],
    lower: wp.array[wp.float32],
    upper: wp.array[wp.float32],
    impulse: wp.array[wp.float32],
    delta: wp.array[wp.float32],
    fixed_lower: wp.array[wp.float32],
    fixed_upper: wp.array[wp.float32],
):
    world = wp.tid()
    n = layout.count[world]
    if n == 0:
        return
    cfg = config[world]
    next_block = block_iteration + 1
    if block_iteration >= 0:
        if next_block >= cfg.max_alternating_iterations or next_block % cfg.bilateral_solve_interval != 0:
            return

    start = layout.first[world]
    bounds = bcio[world] + start
    vector = vio[world] + bcgo[world] + start
    matrix = layout.matrix_offset[world]

    # The incoming bilateral iterate already satisfies its shifted equations.
    # Solve the reduced box problem in increments about this feasible pair.
    for i in range(n):
        delta[bounds + i] = wp.clamp(impulse[vector + i], lower[bounds + i], upper[bounds + i]) - impulse[vector + i]
    # The drive block has its own convergence budget, independent of the
    # contact solver and its configured number of iterations.
    for _sweep in range(32):
        max_change = wp.float32(0.0)
        for i in range(n):
            row = matrix + i * n
            diagonal = drive_matrix[row + i]
            if diagonal > 0.0:
                gradient = wp.float64(velocity[vector + i]) + wp.float64(bias[vector + i])
                for j in range(n):
                    gradient += wp.float64(drive_matrix[row + j]) * wp.float64(delta[bounds + j])
                original = impulse[vector + i]
                previous = delta[bounds + i]
                updated = wp.clamp(
                    previous - wp.float32(gradient / wp.float64(diagonal)),
                    lower[bounds + i] - original,
                    upper[bounds + i] - original,
                )
                delta[bounds + i] = updated
                max_change = wp.max(max_change, wp.abs(updated - previous))
        if max_change <= wp.min(cfg.tolerance, wp.float32(1.0e-8)):
            break

    for i in range(n):
        original = impulse[vector + i]
        updated = wp.clamp(original + delta[bounds + i], lower[bounds + i], upper[bounds + i])
        delta[bounds + i] = updated - original
        impulse[vector + i] = updated
        fixed_lower[bounds + i] = updated
        fixed_upper[bounds + i] = updated


@wp.kernel
def _recover_joint_response(
    layout: _EffortLayout,
    njc: wp.array[wp.int32],
    bcio: wp.array[wp.int32],
    vio: wp.array[wp.int32],
    active_dim: wp.array[wp.int32],
    bilateral_vio: wp.array[wp.int32],
    bilateral_scale: wp.array[wp.float32],
    response: wp.array[wp.float32],
    delta: wp.array[wp.float32],
    impulse: wp.array[wp.float32],
    bilateral_solution: wp.array[wp.float32],
):
    world, row = wp.tid()
    n = layout.count[world]
    if n == 0 or row >= njc[world]:
        return
    if active_dim and row >= active_dim[world]:
        return
    start = bcio[world] + layout.first[world]
    base = layout.response_offset[world] + row * n
    correction = wp.float64(0.0)
    for i in range(n):
        correction += wp.float64(response[base + i]) * wp.float64(delta[start + i])
    index = vio[world] + row
    value = impulse[index] - wp.float32(correction)
    impulse[index] = value
    # A later masked joint solve may scatter the cached solution for this world.
    joint_index = bilateral_vio[world] + row
    bilateral_solution[joint_index] = value / bilateral_scale[joint_index]


class AlternatingEffortBlock:
    """Eliminate the joint response only for bounded motor drives.

    With contacts and limits fixed, factor the joint equations as usual and
    store the responses H^-1 F_m to the drive columns. The small projected
    solve uses U_mm - F_m^T H^-1 F_m. The remaining inequalities see fixed
    drive and bilateral impulses in their own solve.
    """

    def __init__(self, model, data, solver, joint_counts):
        self.device = model.device
        self.size = model.size
        self.data = data
        self.solver = solver
        counts = model.info.num_joint_effort_cts.numpy().tolist()
        self.max_drives = max(counts)
        self.max_joints = self.size.max_of_num_bilateral_joint_cts
        matrix_offsets = []
        response_offsets = []
        matrix_size = response_size = 0
        for n, b in zip(counts, joint_counts, strict=True):
            matrix_offsets.append(matrix_size)
            response_offsets.append(response_size)
            matrix_size += n * n
            response_size += n * b

        self.layout = _EffortLayout()
        self.layout.count = model.info.num_joint_effort_cts
        self.layout.first = model.info.num_joint_friction_cts
        self.layout.matrix_offset = wp.array(matrix_offsets, dtype=wp.int32, device=self.device)
        self.layout.response_offset = wp.array(response_offsets, dtype=wp.int32, device=self.device)
        self.response_dim = wp.array(
            [n + b for n, b in zip(counts, joint_counts, strict=True)], dtype=wp.int32, device=self.device
        )
        self.matrix = wp.empty(matrix_size, dtype=wp.float32, device=self.device)
        self.coupling = wp.empty(max(1, response_size), dtype=wp.float32, device=self.device)
        self.response = wp.empty_like(self.coupling)
        self.factor_response = wp.empty_like(self.coupling)
        self.factor_row_start = wp.empty(
            data.bilateral_operator.info.total_vec_size, dtype=wp.int32, device=self.device
        )
        self.velocity = wp.empty_like(data.solution.lambdas)
        self.delta = wp.empty(self.size.sum_of_num_bounded_joint_cts, dtype=wp.float32, device=self.device)
        self.lower = wp.empty_like(self.delta)
        self.upper = wp.empty_like(self.delta)

    @property
    def fixed_bounds(self):
        return self.lower, self.upper

    def prepare(self, problem, sparse_path=None):
        """Build the constant drive block once per physics step, after factoring H."""
        d = problem.data
        if problem.sparse:
            op = problem.delassus
            if op._needs_update:
                op.update()
            sparse_inputs = [
                *sparse_path.decoupled_rows.inputs(problem),
                op.regularization,
                *sparse_path.bilateral_row_nzb_topology,
                op.bsm.nzb_coords,
                op.bsm.nzb_values,
                op.constraint_jacobian.nzb_values,
            ]
        else:
            sparse_inputs = [False, *([None] * 10)]
        wp.launch(
            _assemble_drive_columns,
            dim=(self.size.num_worlds, self.max_joints + self.max_drives, self.max_drives),
            inputs=[
                self.layout,
                d.njc,
                d.bcgo,
                d.dim,
                d.vio,
                None if problem.sparse else d.D,
                *sparse_inputs,
                self.coupling,
                self.matrix,
            ],
            device=self.device,
        )
        info = self.data.bilateral_operator.info
        solver = self.solver
        permuted = isinstance(solver, LLTBlockedRCMSolver)
        response_inputs = [
            self.response_dim,
            d.njc,
            info.maxdim,
            info.vio,
            self.data.state.bilateral_preconditioner,
            solver.L,
            solver.P if permuted else None,
            permuted,
            self.layout.response_offset,
            self.layout.count,
            self.coupling,
            self.factor_response,
            self.response,
        ]
        if self.device.is_cuda:
            wp.launch(
                _find_bilateral_factor_row_start_rcm if permuted else _find_bilateral_factor_row_start,
                dim=(self.size.num_worlds, self.max_joints),
                inputs=[
                    d.njc,
                    info.maxdim,
                    info.vio,
                    solver.L,
                    self.factor_row_start,
                    *([solver.tile_pattern_offsets, solver.tile_pattern, solver.block_size] if permuted else []),
                ],
                device=self.device,
            )
            tasks = min(32, (self.max_drives + 1) // 2)
            wp.launch(
                _solve_bilateral_unilateral_response_cooperative,
                dim=self.size.num_worlds * tasks * 32,
                inputs=[*response_inputs, 0, tasks, False, self.factor_row_start, False],
                block_dim=128,
                device=self.device,
            )
        else:
            wp.launch(
                _solve_bilateral_unilateral_response,
                dim=self.size.num_worlds,
                inputs=response_inputs,
                block_dim=1,
                device=self.device,
            )
        wp.launch(
            _reduce_drive_matrix,
            dim=(self.size.num_worlds, self.max_drives, self.max_drives),
            inputs=[self.layout, d.njc, self.coupling, self.response, self.matrix],
            device=self.device,
        )
        wp.copy(self.lower, d.bound_lower)
        wp.copy(self.upper, d.bound_upper)

    def solve(self, problem, world_mask, *, block_iteration=-1, active_dim=None):
        """Refresh bounded drives and their joint reaction after a bilateral solve."""
        d = problem.data
        impulses = self.data.solution.lambdas
        if problem.sparse:
            problem.delassus.matvec(impulses, self.velocity, world_mask)
        else:
            wp.launch(
                dense_matvec,
                dim=(self.size.num_worlds, self.size.max_of_max_total_cts),
                inputs=[d.dim, d.vio, d.D, world_mask, impulses, self.velocity],
                device=self.device,
            )
        wp.launch(
            _solve_drive_box,
            dim=self.size.num_worlds,
            inputs=[
                self.layout,
                d.bcgo,
                d.bcio,
                d.vio,
                self.data.config,
                block_iteration,
                self.matrix,
                self.velocity,
                d.v_f,
                d.bound_lower,
                d.bound_upper,
                impulses,
                self.delta,
                self.lower,
                self.upper,
            ],
            device=self.device,
        )
        wp.launch(
            _recover_joint_response,
            dim=(self.size.num_worlds, self.max_joints),
            inputs=[
                self.layout,
                d.njc,
                d.bcio,
                d.vio,
                active_dim,
                self.data.bilateral_operator.info.vio,
                self.data.state.bilateral_preconditioner,
                self.response,
                self.delta,
                impulses,
                self.data.state.bilateral_solution,
            ],
            device=self.device,
        )
