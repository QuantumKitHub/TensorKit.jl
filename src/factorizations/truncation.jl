# Strategies
# ----------
"""
    TruncationSpace(V::ElementarySpace, by::Function, rev::Bool)

Truncation strategy to keep the first values for each sector when sorted according to `by` and `rev`,
such that the resulting vector space is no greater than `V`.

See also [`truncspace`](@ref).
"""
struct TruncationSpace{S <: ElementarySpace, F} <: TruncationStrategy
    space::S
    by::F
    rev::Bool
end

"""
    truncspace(space::ElementarySpace; by=abs, rev::Bool=true)

Truncation strategy to keep the first values for each sector when sorted according to `by` and `rev`,
such that the resulting vector space is no greater than `V`.
"""
function truncspace(space::ElementarySpace; by = abs, rev::Bool = true)
    isdual(space) && throw(ArgumentError("truncation space should not be dual"))
    return TruncationSpace(space, by, rev)
end

TensorKit.spacetype(::Type{<:TruncationSpace{S}}) where {S} = S

# truncate!
# ---------
_blocklength(d::Integer, ind) = _blocklength(Base.OneTo(d), ind)
_blocklength(ax, ind) = length(ax[ind])
_blocklength(ax::Base.OneTo, ind::AbstractVector{<:Integer}) = length(ind)
_blocklength(ax::Base.OneTo, ind::AbstractVector{Bool}) = count(ind)

function truncate_space(V::ElementarySpace, inds)
    @assert !isdual(V)
    return spacetype(V)(c => _blocklength(dim(V, c), ind) for (c, ind) in pairs(inds))
end
function truncate_space(V::TupleGradedSpace{I, N}, inds) where {I <: Sector, N}
    @assert !isdual(V)
    vals = values(I)
    # `inds` has a key for every sector with nonzero `dim(V, c)`, so zero-dim sectors are skipped rather than looked up.
    newdims = ntuple(N) do n
        d = V.dims[n]
        return iszero(d) ? 0 : _blocklength(d, inds[vals[n]])
    end
    return typeof(V)(newdims, false)
end
function truncate_space(V::DictGradedSpace{I}, inds) where {I <: Sector}
    @assert !isdual(V)
    # `inds` (a `SectorDict` or `SectorVector`, depending on the truncation strategy) always
    # iterates in sorted order by sector, so no need to sort again here.
    ks, vs = Vector{I}(undef, 0), Vector{Int}(undef, 0)
    sizehint!(ks, length(inds))
    sizehint!(vs, length(inds))
    for (c, ind) in pairs(inds)
        len = _blocklength(dim(V, c), ind)
        if !iszero(len)
            push!(ks, c)
            push!(vs, len)
        end
    end
    return typeof(V)(SectorDict{I, Int}(ks, vs), false)
end

# call `f(b, bsrc, ind)` for every block `b` of `tdst`, with `bsrc` the block of `tsrc` in the same
# sector `c` and `ind = inds[c]` the indices of `bsrc` that are kept; a sector that is truncated
# away completely has no block in `tdst`
function _foreach_truncated_block(f, tdst, tsrc, inds)
    dst, src = blocks(tdst), blocks(tsrc)
    foreachsector(dst, src) do c, ((found, token), (foundsrc, tokensrc))
        found || return nothing
        foundsrc || throw(KeyError(c))
        f(gettokenvalue(dst, token), gettokenvalue(src, tokensrc), inds[c])
        return nothing
    end
    return nothing
end

function truncate_domain!(tdst::AbstractTensorMap, tsrc::AbstractTensorMap, inds)
    _foreach_truncated_block(tdst, tsrc, inds) do b, bsrc, ind
        b .= view(bsrc, :, ind)
        return nothing
    end
    return tdst
end
function truncate_codomain!(tdst::AbstractTensorMap, tsrc::AbstractTensorMap, inds)
    _foreach_truncated_block(tdst, tsrc, inds) do b, bsrc, ind
        b .= view(bsrc, ind, :)
        return nothing
    end
    return tdst
end
function truncate_diagonal!(Ddst::DiagonalTensorMap, Dsrc::DiagonalTensorMap, inds)
    _foreach_truncated_block(Ddst, Dsrc, inds) do b, bsrc, ind
        diagview(b) .= view(diagview(bsrc), ind)
        return nothing
    end
    return Ddst
end

function MAK.truncate(
        ::typeof(svd_trunc!), (U, S, Vᴴ)::NTuple{3, AbstractTensorMap},
        strategy::TruncationStrategy
    )
    inds = MAK.findtruncated_svd(diagview(S), strategy)
    V_truncated = truncate_space(space(S, 1), inds)

    Ũ = similar(U, codomain(U) ← V_truncated)
    truncate_domain!(Ũ, U, inds)
    S̃ = similar_diagonal(S, V_truncated)
    truncate_diagonal!(S̃, S, inds)
    Ṽᴴ = similar(Vᴴ, V_truncated ← domain(Vᴴ))
    truncate_codomain!(Ṽᴴ, Vᴴ, inds)

    return (Ũ, S̃, Ṽᴴ), inds
end

function MAK.truncate(
        ::typeof(left_null!), (U, S)::NTuple{2, AbstractTensorMap}, strategy::TruncationStrategy
    )
    extended_S = zerovector!(SectorVector{eltype(S), sectortype(S), storagetype(S)}(undef, fuse(codomain(U))))
    for (c, b) in blocks(S)
        copyto!(extended_S[c], diagview(b)) # copyto! since `b` might be shorter
    end
    inds = MAK.findtruncated(extended_S, strategy)
    V_truncated = truncate_space(space(S, 1), inds)
    Ũ = similar(U, codomain(U) ← V_truncated)
    truncate_domain!(Ũ, U, inds)
    return Ũ, inds
end
function MAK.truncate(
        ::typeof(right_null!), (S, Vᴴ)::NTuple{2, AbstractTensorMap}, strategy::TruncationStrategy
    )
    extended_S = zerovector!(SectorVector{eltype(S), sectortype(S), storagetype(S)}(undef, fuse(domain(Vᴴ))))
    for (c, b) in blocks(S)
        copyto!(extended_S[c], diagview(b)) # copyto! since `b` might be shorter
    end
    inds = MAK.findtruncated(extended_S, strategy)
    V_truncated = truncate_space(dual(space(S, 2)), inds)
    Ṽᴴ = similar(Vᴴ, V_truncated ← domain(Vᴴ))
    truncate_codomain!(Ṽᴴ, Vᴴ, inds)
    return Ṽᴴ, inds
end

# special case `NoTruncation` for null: should keep exact zeros due to rectangularity
# need to specialize to avoid ambiguity with special case in MatrixAlgebraKit
function MAK.truncate(
        ::typeof(left_null!), (U, S)::NTuple{2, AbstractTensorMap}, strategy::NoTruncation
    )
    inds = SectorDict(c => (size(b, 2) + 1):size(b, 1) for (c, b) in blocks(S))
    V_truncated = truncate_space(space(S, 1), inds)
    Ũ = similar(U, codomain(U) ← V_truncated)
    truncate_domain!(Ũ, U, inds)
    return Ũ, inds
end
function MAK.truncate(
        ::typeof(right_null!), (S, Vᴴ)::NTuple{2, AbstractTensorMap}, strategy::NoTruncation
    )
    inds = SectorDict(c => (size(b, 1) + 1):size(b, 2) for (c, b) in blocks(S))
    V_truncated = truncate_space(dual(space(S, 2)), inds)
    Ṽᴴ = similar(Vᴴ, V_truncated ← domain(Vᴴ))
    truncate_codomain!(Ṽᴴ, Vᴴ, inds)
    return Ṽᴴ, inds
end

for f! in (:eig_trunc!, :eigh_trunc!)
    @eval function MAK.truncate(
            ::typeof($f!),
            (D, V)::Tuple{DiagonalTensorMap, AbstractTensorMap},
            strategy::TruncationStrategy
        )
        inds = MAK.findtruncated(diagview(D), strategy)
        V_truncated = truncate_space(space(D, 1), inds)

        D̃ = similar_diagonal(D, V_truncated)
        truncate_diagonal!(D̃, D, inds)

        Ṽ = similar(V, codomain(V) ← V_truncated)
        truncate_domain!(Ṽ, V, inds)

        return (D̃, Ṽ), inds
    end
end

# findtruncated
# -------------
# auxiliary functions
rtol_to_atol(S, p, atol, rtol) = rtol == 0 ? atol : max(atol, norm(S, p) * rtol)

# Generic fallback
function MAK.findtruncated_svd(values::SectorVector, strategy::TruncationStrategy)
    return MAK.findtruncated(values, strategy)
end

function MAK.findtruncated(values::SectorVector, ::NoTruncation)
    return SectorDict(c => Colon() for c in keys(values))
end

# Need to select the first k values here after sorting across blocks, weighted by quantum dimension
# The strategy is therefore to sort all values, and then use a logical array to indicate
# which ones to keep.
# For GenericFusion, we additionally keep a vector of the quantum dimensions to provide the
# correct weight
function MAK.findtruncated(values::SectorVector, strategy::TruncationByOrder)
    I = sectortype(values)

    # dimensions are all 1 so no need to account for weight
    if FusionStyle(I) isa UniqueFusion
        howmany = min(length(parent(values)), strategy.howmany)
        perm = partialsortperm(parent(values), 1:howmany; strategy.by, strategy.rev)
        result = similar(values, Bool)
        fill!(parent(result), false)
        parent(result)[perm] .= true
        return result
    end

    # allocate vector of weights for each value
    dims = similar(values, Base.promote_op(dim, I))
    for (c, v) in pairs(dims)
        fill!(v, dim(c))
    end

    # allocate logical array for the output
    result = similar(values, Bool)
    fill!(parent(result), false)

    # loop over sorted values and mark as to keep until dimension is reached
    totaldim = 0
    for i in sortperm(parent(values); strategy.by, strategy.rev)
        totaldim += dims[i]
        totaldim > strategy.howmany && break
        result[i] = true
    end

    return result
end
# disambiguate
MAK.findtruncated_svd(values::SectorVector, strategy::TruncationByOrder) =
    MAK.findtruncated(values, strategy)

function MAK.findtruncated(values::SectorVector, strategy::TruncationByFilter)
    return SectorDict(c => findall(strategy.filter, d) for (c, d) in pairs(values))
end

function MAK.findtruncated(values::SectorVector, strategy::TruncationByValue)
    atol = rtol_to_atol(values, strategy.p, strategy.atol, strategy.rtol)
    strategy′ = trunctol(; atol, strategy.by, strategy.keep_below)
    return SectorDict(c => MAK.findtruncated(d, strategy′) for (c, d) in pairs(values))
end
function MAK.findtruncated_svd(values::SectorVector, strategy::TruncationByValue)
    atol = rtol_to_atol(values, strategy.p, strategy.atol, strategy.rtol)
    strategy′ = trunctol(; atol, strategy.by, strategy.keep_below)
    return SectorDict(c => MAK.findtruncated_svd(d, strategy′) for (c, d) in pairs(values))
end

# Need to select the first k values here after sorting by error across blocks,
# where k is determined by the cumulative truncation error of these values.
# The strategy is therefore to sort all values, and then use a logical array to indicate
# which ones to keep.
function MAK.findtruncated(values::SectorVector, strategy::TruncationByError)
    (isfinite(strategy.p) && strategy.p > 0) ||
        throw(ArgumentError(lazy"p-norm with p = $(strategy.p) is currently not supported."))
    ϵᵖmax = max(strategy.atol^strategy.p, strategy.rtol^strategy.p * norm(values, strategy.p))
    ϵᵖ = similar(values, typeof(ϵᵖmax))

    # dimensions are all 1 so no need to account for weight
    if FusionStyle(sectortype(values)) isa UniqueFusion
        parent(ϵᵖ) .= abs.(parent(values)) .^ strategy.p
    else
        for (c, v) in pairs(values)
            v′ = ϵᵖ[c]
            v′ .= abs.(v) .^ strategy.p .* dim(c)
        end
    end

    # allocate logical array for the output
    result = similar(values, Bool)
    fill!(parent(result), true)

    # loop over sorted values and mark as to discard until maximal error is reached
    totalerr = zero(eltype(ϵᵖ))
    for i in sortperm(parent(values); by = abs, rev = false)
        totalerr += ϵᵖ[i]
        totalerr > ϵᵖmax && break
        result[i] = false
    end

    return result
end
# disambiguate
MAK.findtruncated_svd(values::SectorVector, strategy::TruncationByError) =
    MAK.findtruncated(values, strategy)

function MAK.findtruncated(values::SectorVector, strategy::TruncationSpace)
    sectortype(values) == sectortype(strategy) || throw(SectorMismatch("sectortype of truncation strategy does not match values"))
    blockstrategy(c) = truncrank(dim(strategy.space, c); strategy.by, strategy.rev)
    return SectorDict(c => MAK.findtruncated(d, blockstrategy(c)) for (c, d) in pairs(values))
end
function MAK.findtruncated_svd(values::SectorVector, strategy::TruncationSpace)
    sectortype(values) == sectortype(strategy) || throw(SectorMismatch("sectortype of truncation strategy does not match values"))
    blockstrategy(c) = truncrank(dim(strategy.space, c); strategy.by, strategy.rev)
    return SectorDict(c => MAK.findtruncated_svd(d, blockstrategy(c)) for (c, d) in pairs(values))
end

# The implementations below assume that the `SectorDict` always contains an entry for every block sector
# for example, if a block gets fully truncated, inds[c] = Int[].
# This is always the case in the implementations above.

function MAK.findtruncated(values::SectorVector, strategy::TruncationIntersection)
    inds = map(Base.Fix1(MAK.findtruncated, values), strategy.components)
    @assert TensorKit._allequal(keys, inds) "missing blocks are not supported right now"
    sectors = keys(first(inds))
    vals = map(keys(first(inds))) do c
        mapreduce(Base.Fix2(getindex, c), MatrixAlgebraKit._ind_intersect, inds)
    end
    return SectorDict{eltype(sectors), eltype(vals)}(sectors, vals)
end
function MAK.findtruncated_svd(values::SectorVector, strategy::TruncationIntersection)
    inds = map(Base.Fix1(MAK.findtruncated_svd, values), strategy.components)
    @assert TensorKit._allequal(keys, inds) "missing blocks are not supported right now"
    sectors = keys(first(inds))
    vals = map(keys(first(inds))) do c
        mapreduce(Base.Fix2(getindex, c), MatrixAlgebraKit._ind_intersect, inds)
    end
    return SectorDict{eltype(sectors), eltype(vals)}(sectors, vals)
end
function MAK.findtruncated(values::SectorVector, strategy::TruncationUnion)
    inds = map(Base.Fix1(MAK.findtruncated, values), strategy.components)
    @assert TensorKit._allequal(keys, inds) "missing blocks are not supported right now"
    sectors = keys(first(inds))
    vals = map(keys(first(inds))) do c
        mapreduce(Base.Fix2(getindex, c), MatrixAlgebraKit._ind_union, inds)
    end
    return SectorDict{eltype(sectors), eltype(vals)}(sectors, vals)
end
function MAK.findtruncated_svd(values::SectorVector, strategy::TruncationUnion)
    inds = map(Base.Fix1(MAK.findtruncated_svd, values), strategy.components)
    @assert TensorKit._allequal(keys, inds) "missing blocks are not supported right now"
    sectors = keys(first(inds))
    vals = map(keys(first(inds))) do c
        mapreduce(Base.Fix2(getindex, c), MatrixAlgebraKit._ind_union, inds)
    end
    return SectorDict{eltype(sectors), eltype(vals)}(sectors, vals)
end

# Degenerate values can occur in different blocks, for example when the sectors are related by
# a symmetry, so groups of degenerate values are determined across all blocks simultaneously.
function MAK.findtruncated(values::SectorVector, strategy::TruncationMultiplets)
    return _findtruncated_multiplets(values, MAK.findtruncated(values, strategy.trunc), strategy)
end
function MAK.findtruncated_svd(values::SectorVector, strategy::TruncationMultiplets)
    return _findtruncated_multiplets(values, MAK.findtruncated_svd(values, strategy.trunc), strategy)
end

function _findtruncated_multiplets(values::SectorVector, inds, strategy::TruncationMultiplets)
    keep = similar(values, Bool)
    to_keep = collect(parent(_ind_to_mask!(keep, inds)))
    kept_values = collect(parent(values))
    perm = sortperm(kept_values; by = abs, rev = true)
    MAK._keep_multiplets!(to_keep, kept_values, perm, strategy)
    copyto!(parent(keep), to_keep)
    return keep
end

function _ind_to_mask!(keep::SectorVector{Bool}, inds::SectorVector{Bool})
    copyto!(parent(keep), parent(inds))
    return keep
end
function _ind_to_mask!(keep::SectorVector{Bool}, inds::SectorDict)
    fill!(parent(keep), false)
    for (c, ind) in pairs(inds)
        keep[c][ind] .= true
    end
    return keep
end

# Truncation error
# ----------------
MAK.truncation_error(values::SectorVector, ind) = MAK.truncation_error!(copy(values), ind)

function MAK.truncation_error!(values::SectorVector, ind)
    for (c, ind_c) in pairs(ind)
        v = values[c]
        v[ind_c] .= zero(eltype(v))
    end
    return norm(values)
end
