# A heuristic gap can be negative when an alternating oracle misses a better atom.
# Do not interpret that as a convergence certificate.
function _early_stop(; gap_tol::Real=1e-7, target_primal::Real=1e-10, callback=nothing)
    isfinite(gap_tol) && gap_tol >= 0 || throw(ArgumentError("gap_tol must be finite and nonnegative"))
    isfinite(target_primal) && target_primal >= 0 ||
        throw(ArgumentError("target_primal must be finite and nonnegative"))
    return function stop(state, args...)
        proceed = callback === nothing || callback(state, args...) !== false
        primal, gap = state.primal, state.dual_gap
        return proceed && !(isfinite(primal) && primal <= target_primal) &&
               !(isfinite(gap) && 0 <= gap <= gap_tol)
    end
end
