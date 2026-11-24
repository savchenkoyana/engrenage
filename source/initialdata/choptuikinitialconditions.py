"""
Set the initial conditions for all the variables for Choptuik's scalar field collapse.
"""

import numpy as np
from scipy.interpolate import interp1d

from bssn.tensoralgebra import *
from core.grid import Grid
from bssn.bssnstatevariables import *
from backgrounds.sphericalbackground import *


def get_initial_state(
    grid: Grid,
    background: FlatSphericalBackground,
    collapse: bool,
    ic_isotropic: bool,
):
    if ic_isotropic:
        return get_initial_state_isotropic(grid, background, collapse)

    return get_initial_state_areal_polar(grid, background, collapse)


def get_initial_state_areal_polar(
    grid: Grid,
    background: FlatSphericalBackground,
    collapse: bool,
):
    assert grid.NUM_VARS == 14, "NUM_VARS not correct for bssn + scalar field"    
    
    # For readability
    r = grid.r
    N = grid.num_points
    dr = grid.min_dr
    NUM_VARS = grid.NUM_VARS
    
    initial_state = np.zeros((NUM_VARS, N))
    (
        phi, hrr, htt, hpp,
        K, arr, att, app,
        lambdar, shiftr, br, lapse,         
        u, v
    ) = initial_state
    
    # Time symmetric data for the lapse, the conformal factor phi and the field u, for a pulse which
    # collapses to a BH, or a slightly smaller one which disperses, in columns r, alpha(r), a(r), u(r)
    file_name = "coll.csv" if collapse else "disp.csv"
    data = np.loadtxt(
        "../source/initialdata/choptuik/areal_polar/" + file_name, delimiter=",", comments="#"
    )

    R = data[:, 0]

    assert np.max(np.abs(r)) < R[-1], "your grid extends beyond the data, use a smaller r_max!"
    dR = np.min(R[1:] - R[:-1])
    assert dR < dr, "your dr is smaller than the data, use fewer points!"

    # find interpolating functions for the data
    f_lapse = interp1d(R, data[:, 1], kind="cubic")
    f_grr   = interp1d(R, data[:, 2] ** 2, kind="cubic")
    f_u     = interp1d(R, data[:, 3], kind="cubic")

    # set the (non zero) scalar field values
    u[:] = f_u(np.abs(r))
    
    # lapse and spatial metric
    # lapse[:] = f_lapse(np.abs(r))
    lapse[:] = 1.0
    grr = f_grr(np.abs(r))
    gtt_over_r2 = 1.0
    gpp_over_r2sintheta = gtt_over_r2
    phys_gamma_over_r4sin2theta = grr * gtt_over_r2 * gpp_over_r2sintheta

    # Work out the rescaled quantities
    # Note sign error in Baumgarte eqn (2), conformal factor
    phi[:] = 1.0/12.0 * np.log(phys_gamma_over_r4sin2theta)
    em4phi = np.exp(-4.0*phi)
    hrr[:] = em4phi * grr - 1.0
    htt[:] = em4phi * gtt_over_r2 - 1.0
    hpp[:] = em4phi * gpp_over_r2sintheta - 1.0
    
    # overwrite inner cells using parity under r -> - r
    grid.fill_inner_boundary(initial_state)

    # Set up matrices
    zeros = np.zeros_like(hrr)
    h_LL = np.array([[hrr, zeros, zeros],[zeros, htt, zeros],[zeros, zeros, hpp]])
    h_LL = np.moveaxis(h_LL, -1, 0) 
    first_derivative_indices = [idx_hrr, idx_htt, idx_hpp]
    dstate_dr = grid.get_first_derivative(initial_state, first_derivative_indices)
    (dhrr_dr, dhtt_dr, dhpp_dr) = dstate_dr[first_derivative_indices]

    # This is d h_ij / dx^k = dh_dx[x,i,j,k]
    d1_h_dx = np.zeros([N, SPACEDIM, SPACEDIM, SPACEDIM])
    d1_h_dx[:,i_r,i_r, i_r]  = dhrr_dr
    d1_h_dx[:,i_t,i_t, i_r]  = dhtt_dr
    d1_h_dx[:,i_p,i_p, i_r]  = dhpp_dr

    # (unscaled) \bar\gamma_ij and \bar\gamma^ij
    bar_gamma_LL = get_bar_gamma_LL(r, h_LL, background)
    bar_gamma_UU = get_bar_gamma_UU(r, h_LL, background)
        
    # The connections Delta^i, Delta^i_jk and Delta_ijk
    Delta_U, Delta_ULL, Delta_LLL  = get_tensor_connections(r, h_LL, d1_h_dx, background)
    lambdar[:]   = Delta_U[:,i_r]

    # Fill boundary cells for lambdar
    grid.fill_outer_boundary(initial_state, [idx_lambdar])

    # overwrite inner cells using parity under r -> - r
    grid.fill_inner_boundary(initial_state, [idx_lambdar])
            
    return initial_state.reshape(-1)


def get_initial_state_isotropic(
    grid: Grid,
    background: FlatSphericalBackground,
    collapse: bool,
):
    assert grid.NUM_VARS == 14, "NUM_VARS not correct for bssn + scalar field"

    # For readability
    r = grid.r
    dr = grid.min_dr
    N = grid.num_points
    NUM_VARS = grid.NUM_VARS

    initial_state = np.zeros((NUM_VARS, N))
    (
        phi, hrr, htt, hpp,
        K, arr, att, app,
        lambdar, shiftr, br, lapse,
        u, v
    ) = initial_state

    # Time symmetric data for the conformal factor phi and the field u, for a pulse which
    # collapses to a BH, or a slightly smaller one which disperses, in columns r, phi(r), psi(r), u(r)
    file_name = "coll.csv" if collapse else "disp.csv"
    data = np.loadtxt(
        "../source/initialdata/choptuik/isotropic/" + file_name, delimiter=",", comments="#"
    )

    R = data[:, 0]

    assert np.max(np.abs(r)) < R[-1], "your grid extends beyond the data, use a smaller r_max!"
    dR = np.min(R[1:] - R[:-1])
    assert dR < dr, "your dr is smaller than the data, use fewer points!"
    # find interpolating functions for the data, which are even in r
    f_phi = interp1d(R, data[:,1], kind="cubic")
    f_u   = interp1d(R, data[:,3], kind="cubic")

    # set the (non zero) scalar field values
    # the data use rho = (du/dr)^2 / (32 pi), so rescale u to the normalisation of ScalarMatter
    u[:] = f_u(np.abs(r))

    # the metric is conformally flat, and the lapse is initially one
    phi[:] = f_phi(np.abs(r))
    lapse.fill(1.0)
    #lapse[:] = np.exp(-4.0*phi)  # optional, to pre collapse the lapse

    # overwrite inner cells using parity under r -> - r
    grid.fill_inner_boundary(initial_state)

    return initial_state.reshape(-1)
