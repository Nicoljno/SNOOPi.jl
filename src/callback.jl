# A heuristic gap can be negative when an alternating oracle misses a better atom.
# Do not interpret that as a convergence certificate.
# Function updated to include the stopping criteria pirmal > shortcut_scale * gap
function _early_stop(;
    gap_tol::Real = 1e-7,
    target_primal::Real = 1e-10,
    shortcut::Bool = true,
    shortcut_scale::Real = 5,
    callback = nothing,
)
    isfinite(gap_tol) && gap_tol >= 0 ||
        throw(ArgumentError("gap_tol must be finite and nonnegative"))
    isfinite(target_primal) && target_primal >= 0 ||
        throw(ArgumentError("target_primal must be finite and nonnegative"))
    isfinite(shortcut_scale) && shortcut_scale >= 1 ||
        throw(ArgumentError("shortcut_scale must be finite and at least 1"))

    return function stop(state, args...)
        if callback !== nothing && callback(state, args...) === false
            return false
        end

        primal, gap = state.primal, state.dual_gap
        valid_gap = isfinite(gap) && gap >= 0

        small_primal = isfinite(primal) && primal <= target_primal
        small_gap = valid_gap && gap <= gap_tol
        shortcut_stop = shortcut && isfinite(primal) && valid_gap &&
                        primal > shortcut_scale * gap

        return !(small_primal || small_gap || shortcut_stop)
    end
end