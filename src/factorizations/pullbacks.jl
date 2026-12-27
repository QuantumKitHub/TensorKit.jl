# Block-wise pullbacks and pushforwards
# -------------------------------------
# These loop over the blocks of the tangent `Δt` of the input, behind a function barrier on its
# block iterator, and look up the blocks of the other arguments by sector, such that they are only
# compiled once per type of blocks. `Δt` has the same blocks as the input `t`, and the outputs of
# the factorization have a block wherever the input has one (see `_factorize_blocks!`), except
# where a rule documents otherwise. Sectors in which only the outputs have a block are those of
# `_missing_block!`, in which the outputs do not depend on the input.

# the blocks of an argument: a block iterator for a tensor, a `SectorVector` or a `Diagonal` of a
# `SectorVector`, and otherwise the argument itself, e.g. `nothing` or a zero tangent, which is
# then passed on as is for every block
_blockiter(x) = x
_blockiter(t::AbstractTensorMap) = blocks(t)
_blockiter(v::SectorVector) = blocks(v)
_blockiter(D::Diagonal{T, <:SectorVector{T}}) where {T} = blocks(MAK.diagonal(parent(D)))

# the result `(found, token)` of looking up sector `c` in the blocks `x` of an argument
_argtoken(x, c::Sector) = (true, nothing)
_argtoken(iter::AbstractBlockIterator, c::Sector) = gettoken(iter, c)

# the block of an argument in a sector `c` of the input, from the result `(found, token)` of
# looking it up, which it must have, unless it has no blocks at all: an output that is not
# computed, such as `Q` when only `R` of a QR decomposition is needed, gets `0 × 0` blocks,
# for which MatrixAlgebraKit checks that this is allowed
_argblock(x, (found, token)::Tuple{Bool, Any}, c::Sector) = x
function _argblock(iter::AbstractBlockIterator, (found, token)::Tuple{Bool, Any}, c::Sector)
    found && return gettokenvalue(iter, token)
    isempty(keys(iter)) || _missing_argument_error(c)
    return _emptyblock(iter, (0, 0))
end
_argblock(x, c::Sector) = _argblock(x, _argtoken(x, c), c)
# the blocks of a tuple of arguments
_argblocks(xs::Tuple, c::Sector) = map(x -> _argblock(x, c), xs)

@noinline _missing_argument_error(c::Sector) =
    throw(SpaceMismatch(lazy"argument has no block for sector $c, in which the input has a block"))

# call `f(c, Δb)` for every block `Δb` of the tangent of the input, with sector `c`
@noinline function _foreach_input_block(f, Δtblocks::AbstractBlockIterator)
    for (c, Δb) in Δtblocks
        f(c, Δb)
    end
    return nothing
end

for pullback! in (
        :qr_pullback!, :lq_pullback!, :left_polar_pullback!, :right_polar_pullback!,
    )
    @eval function MAK.$pullback!(
            Δt::AbstractTensorMap, t, F, ΔF; kwargs...
        )
        Fblocks, ΔFblocks = map(_blockiter, F), map(_blockiter, ΔF)
        _foreach_input_block(blocks(Δt)) do c, Δb
            MAK.$pullback!(Δb, nothing, _argblocks(Fblocks, c), _argblocks(ΔFblocks, c); kwargs...)
            return nothing
        end
        return Δt
    end
end
# the null space has no block in a sector where the input has full rank, and then no contribution
for pullback! in (:qr_null_pullback!, :lq_null_pullback!)
    @eval function MAK.$pullback!(
            Δt::AbstractTensorMap, t::AbstractTensorMap, F, ΔF; kwargs...
        )
        tblocks, Fblocks, ΔFblocks = blocks(t), _blockiter(F), _blockiter(ΔF)
        _foreach_input_block(blocks(Δt)) do c, Δb
            Ftoken = _argtoken(Fblocks, c)
            first(Ftoken) || return nothing
            Fc = _argblock(Fblocks, Ftoken, c)
            MAK.$pullback!(Δb, _argblock(tblocks, c), Fc, _argblock(ΔFblocks, c); kwargs...)
            return nothing
        end
        return Δt
    end
end

for pullback! in (:eig_vals_pullback!, :eigh_vals_pullback!)
    @eval function MAK.$pullback!(
            Δt::AbstractTensorMap, t, DV::Tuple{Diagonal, <:AbstractTensorMap}, ΔD, inds;
            kwargs...
        )
        return MAK.$pullback!(Δt, t, (MAK.diagonal(parent(DV[1])), DV[2]), ΔD, inds; kwargs...)
    end
end
function MAK.svd_vals_pullback!(
        Δt::AbstractTensorMap, t, USVᴴ::Tuple{<:AbstractTensorMap, Diagonal, <:AbstractTensorMap}, ΔS, inds;
        kwargs...
    )
    return MAK.svd_vals_pullback!(Δt, t, (USVᴴ[1], MAK.diagonal(parent(USVᴴ[2])), USVᴴ[3]), ΔS, inds; kwargs...)
end

# With `inds`, the cotangents `ΔF` are those of a truncated factorization, in which a sector `c`
# is kept with the indices `inds[c]`. A sector that is not kept has no cotangents, and therefore
# no contribution.
for pullback! in (:svd_pullback!, :eig_pullback!, :eigh_pullback!)
    @eval function MAK.$pullback!(
            Δt::AbstractTensorMap, t, F, ΔF, inds = Colon();
            kwargs...
        )
        tblocks, Fblocks, ΔFblocks = _blockiter(t), map(_blockiter, F), map(_blockiter, ΔF)
        _foreach_input_block(blocks(Δt)) do c, Δb
            ind = (inds isa Colon) ? inds : get(inds, c, nothing)
            isnothing(ind) && return nothing
            ΔFtokens = map(x -> _argtoken(x, c), ΔFblocks)
            inds isa Colon || all(first, ΔFtokens) || return nothing
            ΔFc = map((x, token) -> _argblock(x, token, c), ΔFblocks, ΔFtokens)
            MAK.$pullback!(Δb, _argblock(tblocks, c), _argblocks(Fblocks, c), ΔFc, ind; kwargs...)
            return nothing
        end
        return Δt
    end
end

# The outputs `F` of a truncated factorization have no block in a sector that is truncated away
# completely, which then has no contribution.
for pullback_trunc! in (:svd_trunc_pullback!, :eig_trunc_pullback!, :eigh_trunc_pullback!)
    @eval function MAK.$pullback_trunc!(
            Δt::AbstractTensorMap, t, F, ΔF; kwargs...
        )
        tblocks, Fblocks, ΔFblocks = _blockiter(t), map(_blockiter, F), map(_blockiter, ΔF)
        _foreach_input_block(blocks(Δt)) do c, Δb
            Ftokens = map(x -> _argtoken(x, c), Fblocks)
            all(first, Ftokens) || return nothing
            Fc = map((x, token) -> _argblock(x, token, c), Fblocks, Ftokens)
            MAK.$pullback_trunc!(Δb, _argblock(tblocks, c), Fc, _argblocks(ΔFblocks, c); kwargs...)
            return nothing
        end
        return Δt
    end
end

# zero the block of `iter` with lookup result `(found, token)`, if there is one
function _zero_block!(iter, (found, token)::Tuple{Bool, Any})
    found && MAK.zero!(gettokenvalue(iter, token))
    return nothing
end

# In a sector in which the input `A` has no block (or the singular values `S` none), the outputs
# do not depend on it, such that their cotangents carry no gauge-invariant information, and are
# set to zero, as MatrixAlgebraKit does for blocks in which the input has a vanishing dimension.
for f in (:qr, :lq)
    remove_f_gauge_dependence! = Symbol(:remove_, f, :_gauge_dependence!)
    @eval function MAK.$remove_f_gauge_dependence!(
            ΔF₁::AbstractTensorMap, ΔF₂::AbstractTensorMap, A, F₁, F₂;
            kwargs...
        )
        iters = map(_blockiter, (ΔF₁, ΔF₂, A, F₁, F₂))
        foreachsector(iters...) do c, tokens
            if first(tokens[3])
                Δf₁, Δf₂, a, f₁, f₂ = map((x, token) -> _argblock(x, token, c), iters, tokens)
                MAK.$remove_f_gauge_dependence!(Δf₁, Δf₂, a, f₁, f₂; kwargs...)
            else
                _zero_block!(iters[1], tokens[1])
                _zero_block!(iters[2], tokens[2])
            end
            return nothing
        end
        return ΔF₁, ΔF₂
    end
    # Already captured by MAK implementation
    # @eval function MAK.$remove_f_null_gauge_dependence!(ΔN::AbstractTensorMap, A, N; kwargs...)
    #     foreachblock(ΔN, A, N) do _, (Δn, a, n)
    #         $remove_f_gauge_dependence!(Δn, a, n)
    #     end
    #     return ΔN
    # end
end

for f in (:eig, :eigh)
    remove_f_gauge_dependence! = Symbol(:remove_, f, :_gauge_dependence!)
    @eval function MAK.$remove_f_gauge_dependence!(ΔV::AbstractTensorMap, D, V; kwargs...)
        foreachblock(map(_blockiter, (ΔV, D, V))...) do _, (Δv, d, v)
            MAK.$remove_f_gauge_dependence!(Δv, d, v; kwargs...)
            return nothing
        end
        return ΔV
    end
end
function MAK.remove_svd_gauge_dependence!(
        ΔU::AbstractTensorMap, ΔVᴴ::AbstractTensorMap, U, S, Vᴴ; kwargs...
    )
    iters = map(_blockiter, (ΔU, ΔVᴴ, U, S, Vᴴ))
    foreachsector(iters...) do c, tokens
        if first(tokens[4])
            Δu, Δvᴴ, u, s, vᴴ = map((x, token) -> _argblock(x, token, c), iters, tokens)
            MAK.remove_svd_gauge_dependence!(Δu, Δvᴴ, u, s, vᴴ; kwargs...)
        else
            _zero_block!(iters[1], tokens[1])
            _zero_block!(iters[2], tokens[2])
        end
        return nothing
    end
    return ΔU, ΔVᴴ
end

MAK.has_equal_storage(A::AbstractTensorMap, B::AbstractTensorMap) = A === B
MAK.has_equal_storage(A::AbstractTensorMap, B::SectorVector) = false
MAK.has_equal_storage(A::SectorVector, B::AbstractTensorMap) = false
