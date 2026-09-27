function _early_stop(; gap_tol::T = 1e-6, target_primal::T = 1e-8) where {T<:Real}
    return function callback(state, args...)
        primal = state.primal
        dual_gap = state.dual_gap

        if dual_gap < gap_tol || primal < target_primal
            return false
        end
        return true
    end

end