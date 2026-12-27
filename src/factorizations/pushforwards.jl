# The pushforwards loop over the blocks of the tangent `Δt` of the input, as the pullbacks do. In
# a sector in which the input has no block, the outputs of a full factorization or a null space can
# still have a block, which does not depend on the input (see `_missing_block!`), such that its
# tangent vanishes.

# zero the blocks of the tangents `ΔF` of the outputs in the sectors in which the input has none
_zero_blocks_without_input!(Δtblocks, ΔFblocks::Tuple) =
    foreach(x -> _zero_blocks_without_input!(Δtblocks, x), ΔFblocks)
_zero_blocks_without_input!(Δtblocks, ΔFblocks) = nothing
@noinline function _zero_blocks_without_input!(Δtblocks, ΔFblocks::AbstractBlockIterator)
    for (c, b) in ΔFblocks
        hasblock(Δtblocks, c) || MAK.zero!(b)
    end
    return nothing
end

for pushforward! in (
        :qr_pushforward!, :lq_pushforward!, :left_polar_pushforward!, :right_polar_pushforward!,
    )
    @eval function MAK.$pushforward!(
            Δt::AbstractTensorMap, t, F, ΔF; kwargs...
        )
        Δtblocks, tblocks = blocks(Δt), _blockiter(t)
        Fblocks, ΔFblocks = map(_blockiter, F), map(_blockiter, ΔF)
        _foreach_input_block(Δtblocks) do c, Δb
            MAK.$pushforward!(Δb, _argblock(tblocks, c), _argblocks(Fblocks, c), _argblocks(ΔFblocks, c); kwargs...)
            return nothing
        end
        _zero_blocks_without_input!(Δtblocks, ΔFblocks)
        return Δt
    end
end
# the null space has no block in a sector where the input has full rank, and then no tangent
for pushforward! in (:qr_null_pushforward!, :lq_null_pushforward!)
    @eval function MAK.$pushforward!(
            Δt::AbstractTensorMap, t, F, ΔF; kwargs...
        )
        Δtblocks, tblocks, Fblocks, ΔFblocks = blocks(Δt), _blockiter(t), _blockiter(F), _blockiter(ΔF)
        _foreach_input_block(Δtblocks) do c, Δb
            Ftoken = _argtoken(Fblocks, c)
            first(Ftoken) || return nothing
            Fc = _argblock(Fblocks, Ftoken, c)
            MAK.$pushforward!(Δb, _argblock(tblocks, c), Fc, _argblock(ΔFblocks, c); kwargs...)
            return nothing
        end
        _zero_blocks_without_input!(Δtblocks, ΔFblocks)
        return Δt
    end
end

for pushforward! in (:eig_vals_pushforward!, :eigh_vals_pushforward!)
    @eval function MAK.$pushforward!(
            Δt::AbstractTensorMap, t, DV::Tuple{Diagonal, <:AbstractTensorMap}, ΔD, inds;
            kwargs...
        )
        return MAK.$pushforward!(Δt, t, (MAK.diagonal(parent(DV[1])), DV[2]), ΔD, inds; kwargs...)
    end
end
function MAK.svd_vals_pushforward!(
        Δt::AbstractTensorMap, t, USVᴴ::Tuple{<:AbstractTensorMap, Diagonal, <:AbstractTensorMap}, ΔS, ind;
        kwargs...
    )
    return MAK.svd_vals_pushforward!(Δt, t, (USVᴴ[1], MAK.diagonal(parent(USVᴴ[2])), USVᴴ[3]), ΔS, ind; kwargs...)
end

# the outputs of the eigenvalue decompositions have the same block sectors as the input
for pushforward! in (:eig_pushforward!, :eigh_pushforward!)
    @eval function MAK.$pushforward!(
            Δt::AbstractTensorMap, t, F, ΔF;
            kwargs...
        )
        tblocks, Fblocks, ΔFblocks = _blockiter(t), map(_blockiter, F), map(_blockiter, ΔF)
        _foreach_input_block(blocks(Δt)) do c, Δb
            MAK.$pushforward!(Δb, _argblock(tblocks, c), _argblocks(Fblocks, c), _argblocks(ΔFblocks, c); kwargs...)
            return nothing
        end
        return Δt
    end
end
function MAK.svd_pushforward!(
        Δt::AbstractTensorMap, t, F, ΔF, inds = Colon();
        kwargs...
    )
    Δtblocks, tblocks = blocks(Δt), _blockiter(t)
    Fblocks, ΔFblocks = map(_blockiter, F), map(_blockiter, ΔF)
    _foreach_input_block(Δtblocks) do c, Δb
        ind = (inds isa Colon) ? inds : get(inds, c, nothing)
        isnothing(ind) && return nothing
        MAK.svd_pushforward!(Δb, _argblock(tblocks, c), _argblocks(Fblocks, c), _argblocks(ΔFblocks, c), ind; kwargs...)
        return nothing
    end
    _zero_blocks_without_input!(Δtblocks, ΔFblocks)
    return Δt
end
