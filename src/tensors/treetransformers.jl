"""
    TreeTransformer

Supertype for structures containing the data for a tree transformation.

The transformers only store how subblocks map onto each other in terms of their positions in
[`StridedSubblocks`](@ref) (the canonical order of [`fusiontrees`](@ref)), together with the recoupling
coefficients, and are therefore independent of the sectortype once constructed. The
transformation is that of `permutedims(conjsrc ? conj(tsrc) : tsrc, p)` where `p` indexes the legs
of `tsrc` itself; when `conjsrc` is `true` the fusion trees that are transformed are those of
`adjoint(space(tsrc))`, which read the subblocks of `tsrc` with the tree pair swapped.
"""
abstract type TreeTransformer end

# `StridedSubblocks` report their storage as the `StridedView` parent type, which is `Memory` there;
# `PtrArray` is the storage of `TensorOperations.ManualAllocator` temporaries
@static if isdefined(Core, :Memory)
    const CPUStorage{T} = Union{Array{T}, Memory{T}, PtrArray{T}}
else
    const CPUStorage{T} = Union{Array{T}, PtrArray{T}}
end

"""
    recoupling_scalartype(A::Type{<:AbstractVector}, Tₛ::Type{<:Number}) -> Type{<:Number}

Scalar type used to store the recoupling coefficients with sector scalar type `Tₛ` in the
transformers for destination tensors with storagetype `A`. For storage with BLAS scalars, this is
the precision of the storage, where real coefficients are kept real also for complex storage, such
that they can be applied to the real and imaginary parts at once.
"""
function recoupling_scalartype(::Type{A}, ::Type{Tₛ}) where {A, Tₛ <: Number}
    T = scalartype(A)
    T <: BlasFloat || return Tₛ
    return Tₛ <: Real ? real(T) : complex(T)
end

"""
    SubblockGroup{T}

Small subblocks of equal size and strides, which are transformed by a single loop over all of them
rather than by one `tensoradd!` call per subblock. Entry `k` of a subblock lies at `rel_dst[k]`
and `rel_src[k]` relative to the offsets of the destination and source subblock, where the source
strides are permuted such that both refer to the same entry. Term `n` then computes
`dst[offset_dst[n] .+ rel_dst] = α * coeff[n] * src[offset_src[n] .+ rel_src] + b * dst[offset_dst[n] .+ rel_dst]`,
with `b = β` for the first term into every destination subblock and `b = 1` for the groups of
further recoupling terms, which have `accumulate` set and are applied after all others.
The terms are sorted by `offset_dst`. Offsets and relative positions are `Int32`; tensors with more
than `typemax(Int32)` entries are not grouped.
"""
struct SubblockGroup{T}
    rel_dst::Vector{Int32}
    rel_src::Vector{Int32}
    offset_dst::Vector{Int32}
    offset_src::Vector{Int32}
    coeff::Vector{T}
    accumulate::Bool
end

# subblocks up to this length are transformed in `SubblockGroup`s
const SUBBLOCKGROUP_MAXLENGTH = 1024

# (coefficient, destination position, source position)
const UniqueTransformerData{T} = Tuple{T, Int, Int}

# the minimal number of fusion tree pairs per task of `UniqueTreeTransformer`
const UNIQUE_TRANSFORM_MINPAIRS = 1024

"""
    UniqueTreeTransformer{T, N} <: TreeTransformer

Tree transformation for `UniqueFusion` sectors, where every source subblock maps onto a single
destination subblock with a scalar coefficient, stored as `(coeff, idst, isrc)`. The subblock
structures of the destination and source spaces are kept alongside, such that the
[`StridedSubblocks`](@ref) of both tensors can be created without further lookups. The small
subblocks are also collected in [`SubblockGroup`](@ref)s, and `large` holds the positions in
`data` of the others.
"""
struct UniqueTreeTransformer{T, N} <: TreeTransformer
    data::Vector{UniqueTransformerData{T}}
    structure_dst::Vector{StridedStructure{N}}
    structure_src::Vector{StridedStructure{N}}
    groups::Vector{SubblockGroup{T}}
    large::Vector{Int}
end

# (recoupling matrix, destination positions, source positions)
const GenericTransformerData{T} = Tuple{Matrix{T}, Vector{Int}, Vector{Int}}

"""
    GenericTreeTransformer{T, N} <: TreeTransformer

Tree transformation for sectors with multiple fusion channels, where the subblocks of a
[`FusionTreeBlock`](@ref) map onto the subblocks of the transformed block through a recoupling
matrix, stored as `(U, inds_dst, inds_src)`, where `U[j, i]` maps source `i` onto destination `j`.
The subblock structures of the destination and source spaces are kept alongside, such that the
[`StridedSubblocks`](@ref) of both tensors can be created without further lookups. The blocks of
small subblocks are also collected in [`SubblockGroup`](@ref)s, and `large` holds the positions in
`data` of the others.
"""
struct GenericTreeTransformer{T, N} <: TreeTransformer
    data::Vector{GenericTransformerData{T}}
    structure_dst::Vector{StridedStructure{N}}
    structure_src::Vector{StridedStructure{N}}
    groups::Vector{SubblockGroup{T}}
    large::Vector{Int}
end

# Both structure arrays are retained by the transformer, even when another cache also
# holds them. Within an entry, identical source/destination arrays are counted only once.
_cache_structure_size(t) = sizeof(t.structure_src) +
    (t.structure_src === t.structure_dst ? 0 : sizeof(t.structure_dst))

# The subblock groups hold their own offset and coefficient vectors; their relative positions are shared with
# other transformers and counted by the cache of `subblockpositions`.
function _cache_groups_size(t)
    bytes = sizeof(t.groups) + sizeof(t.large)
    for g in t.groups
        bytes += sizeof(g.offset_dst) + sizeof(g.offset_src) + _cache_payload_size(g.coeff)
    end
    return bytes
end

MemoizationKit.cachesize(t::UniqueTreeTransformer) =
    sizeof(t) + _cache_payload_size(t.data) + _cache_structure_size(t) + _cache_groups_size(t)

# The recoupling matrices are shared with other transformers and counted by the cache of `recouplingmatrix`.
MemoizationKit.cachesize(t::GenericTreeTransformer) = _cache_generic_size(t; matrices = false) + _cache_groups_size(t)

function _cache_generic_size(t; matrices::Bool = true)
    bytes = sizeof(t) + sizeof(t.data) + _cache_structure_size(t)
    for (U, inds_dst, inds_src) in t.data
        bytes += (matrices ? _cache_payload_size(U) : 0) + sizeof(inds_src) +
            (inds_src === inds_dst ? 0 : sizeof(inds_dst))
    end
    return bytes
end

function UniqueTreeTransformer(::Type{A}, transform, p, Vdst::HomSpace, Vsrc::HomSpace, conjsrc::Bool) where {A}
    t₀ = Base.time()

    spacecheck_transform(permute, Vdst, Vsrc, p, conjsrc)

    src_trees, dst_trees = fusiontrees(Vsrc), fusiontrees(Vdst)
    T = recoupling_scalartype(A, sectorscalartype(sectortype(Vdst)))
    data = Vector{UniqueTransformerData{T}}(undef, length(src_trees))

    # the pairs are split into one equal range per task, with enough pairs in every range
    ntasks = clamp(length(data) ÷ UNIQUE_TRANSFORM_MINPAIRS, 1, get_num_manipulation_threads())
    chunks = Iterators.partition(eachindex(data), max(cld(length(data), ntasks), 1))
    @timeit_debug GLOBAL_TIMER "symmetry: tree transform" begin
        taskforeach(chunks, ntasks) do isrcs
            for isrc in isrcs
                f₁, f₂ = gettokenvalue(src_trees, isrc)
                f_dst, coeff = transform(conjsrc ? (f₂, f₁) : (f₁, f₂))
                _, (_, idst) = gettoken(dst_trees, f_dst)
                data[isrc] = (convert(T, coeff), idst, isrc)
            end
        end
    end

    structure_dst = degeneracystructure(Vdst).subblockstructure
    structure_src = degeneracystructure(Vsrc).subblockstructure
    groups, large = @timeit_debug GLOBAL_TIMER "bookkeeping: subblock groups" subblockgroups(
        T, data, structure_dst, structure_src, linearize(p)
    )
    transformer = UniqueTreeTransformer(data, structure_dst, structure_src, groups, large)

    Δt = Base.time() - t₀
    @debug(lazy"Treetransformer for $Vsrc to $Vdst via $p", conjsrc, nblocks = length(data), Δt)

    return transformer
end

function GenericTreeTransformer(::Type{A}, transform, p, Vdst::HomSpace, Vsrc::HomSpace, conjsrc::Bool) where {A}
    t₀ = Base.time()
    spacecheck_transform(permute, Vdst, Vsrc, p, conjsrc)
    # the fusion blocks that are transformed are those of the adjoint space for a conjugated source
    Vsrc′ = conjsrc ? Vsrc' : Vsrc
    src_trees, dst_trees = fusiontrees(Vsrc), fusiontrees(Vdst)
    structure_dst = degeneracystructure(Vdst).subblockstructure
    structure_src = degeneracystructure(Vsrc).subblockstructure
    T = recoupling_scalartype(A, sectorscalartype(sectortype(Vsrc)))

    fblocks = @timeit_debug GLOBAL_TIMER "bookkeeping: fusionblocks" fusionblocks(Vsrc′)
    nblocks = length(fblocks)
    data = Vector{GenericTransformerData{T}}(undef, nblocks)
    weights = Vector{Int}(undef, nblocks)

    nthreads = get_num_manipulation_threads()
    @timeit_debug GLOBAL_TIMER "symmetry: recoupling matrices" begin
        taskforeach(1:nblocks, nthreads) do i
            fs_src = fblocks[i]
            fs_dst, U = transform(fs_src)
            @timeit_debug GLOBAL_TIMER "bookkeeping: subblock positions" begin
                # the token into the fusion tree `Indices` is the subblock position
                inds_src = map(fusiontrees(fs_src)) do (f₁, f₂)
                    _, (_, isrc) = gettoken(src_trees, conjsrc ? (f₂, f₁) : (f₁, f₂))
                    return isrc
                end
                inds_dst = map(fusiontrees(fs_dst)) do f
                    _, (_, idst) = gettoken(dst_trees, f)
                    return idst
                end
            end
            data[i] = (convert(Matrix{T}, U), inds_dst, inds_src)
            # cost model: L input blocks each going to L output blocks of a given length
            weights[i] = length(U) * prod(structure_dst[first(inds_dst)][1])

            @debug(
                lazy"Created recoupling block for uncoupled: $(fs_src.uncoupled)",
                sz = size(U), sparsity = count(!iszero, U) / length(U)
            )
        end
    end

    # sort by (approximate) weight to facilitate multi-threading strategies
    @timeit_debug GLOBAL_TIMER "bookkeeping: sort" Base.permute!(data, sortperm(weights; rev = true))
    groups, large = @timeit_debug GLOBAL_TIMER "bookkeeping: subblock groups" subblockgroups(
        T, data, structure_dst, structure_src, linearize(p)
    )
    transformer = GenericTreeTransformer{T, numind(Vdst)}(data, structure_dst, structure_src, groups, large)

    Δt = Base.time() - t₀
    @debug(
        lazy"TreeTransformer for $Vsrc to $Vdst via $p", conjsrc,
        nblocks = nblocks,
        sz_median = nblocks > 0 ? size(data[cld(end, 2)][1], 1) : 0,
        sz_max = nblocks > 0 ? size(data[1][1], 1) : 0,
        Δt
    )

    return transformer
end

"""
    subblockgroups(T, data, structure_dst, structure_src, p) -> (groups, large)

Collect the terms of the transformer `data` that act on subblocks with at most
`SUBBLOCKGROUP_MAXLENGTH` entries into [`SubblockGroup`](@ref)s by size and strides, with the
accumulating groups last, and return them together with the positions in `data` of the other entries.
"""
function subblockgroups(::Type{T}, data, structure_dst::Vector{StridedStructure{N}}, structure_src, p) where {T, N}
    terms = Tuple{T, Int, Int, Bool}[]
    large = Int[]
    # positions are stored as `Int32`
    (_lastindex(structure_dst) > typemax(Int32) || _lastindex(structure_src) > typemax(Int32)) &&
        return SubblockGroup{T}[], collect(eachindex(data))
    for (n, (U, inds_dst, inds_src)) in enumerate(data)
        if prod(first(structure_dst[first(inds_dst)])) > SUBBLOCKGROUP_MAXLENGTH
            push!(large, n)
        else
            _push_terms!(terms, U, inds_dst, inds_src)
        end
    end
    sort!(terms; by = term -> structure_dst[term[2]][3])

    # strides of dimensions of size 1 are irrelevant, and set to zero to obtain fewer groups
    groups = Dict{Tuple{Bool, NTuple{3, NTuple{N, Int}}}, SubblockGroup{T}}()
    for (coeff, idst, isrc, accumulate) in terms
        sz, strides_dst, offset_dst = structure_dst[idst]
        _, strides_src, offset_src = structure_src[isrc]
        strides_dst = map((n, s) -> n == 1 ? 0 : s, sz, strides_dst)
        strides_src′ = map((n, s) -> n == 1 ? 0 : s, sz, TupleTools.getindices(strides_src, p))
        group = get!(groups, (accumulate, (sz, strides_dst, strides_src′))) do
            rel_dst, rel_src = subblockpositions(sz, strides_dst), subblockpositions(sz, strides_src′)
            return SubblockGroup(rel_dst, rel_src, Int32[], Int32[], T[], accumulate)
        end
        push!(group.offset_dst, offset_dst)
        push!(group.offset_src, offset_src)
        push!(group.coeff, coeff)
    end
    # `copy` drops the spare capacity that `push!` leaves
    groups′ = [
        SubblockGroup(g.rel_dst, g.rel_src, copy(g.offset_dst), copy(g.offset_src), copy(g.coeff), g.accumulate)
            for g in values(groups)
    ]
    return sort!(groups′; by = group -> group.accumulate), copy(large)
end

# the positions of the entries of a subblock relative to its offset, shared by all groups with the same shape and strides
@cached function subblockpositions(sz::NTuple{N, Int}, strides::NTuple{N, Int})::Vector{Int32} where {N}
    return vec(Int32[1 + sum((Tuple(I) .- 1) .* strides; init = 0) for I in CartesianIndices(sz)])
end
MemoizationKit.default_cache_settings(::typeof(subblockpositions)) = (; measure = "bytes", maxsize = 2^28)

# the largest position addressed by the subblocks of `structure`
_lastindex(structure) = maximum(((sz, str, offset),) -> offset + sum((sz .- 1) .* str; init = 0) + 1, structure; init = 0)

_push_terms!(terms, coeff::Number, idst::Int, isrc::Int) = push!(terms, (coeff, idst, isrc, false))
function _push_terms!(terms, U::AbstractMatrix, inds_dst, inds_src)
    for (i, idst) in enumerate(inds_dst)
        js = findall(!iszero, view(U, i, :))
        isempty(js) && push!(js, 1) # such that β is still applied
        for j in js
            push!(terms, (U[i, j], idst, inds_src[j], j != first(js)))
        end
    end
    return terms
end

"""
    buffersize(transformer::TreeTransformer) -> Int

Compute the workspace size required to pack, recouple and unpack the largest multi-tree
block, i.e. `prod(sz_src) * (rows + cols)` where `(rows, cols) = size(U)` is the size of
the recoupling matrix.
"""
buffersize(::UniqueTreeTransformer) = 0
function buffersize(transformer::GenericTreeTransformer)
    structure_src = transformer.structure_src
    return maximum(transformer.data; init = 0) do (U, _, inds_src)
        return length(U) == 1 ? 0 : prod(structure_src[first(inds_src)][1]) * sum(size(U))
    end
end

function treetransformertype(::Type{A}, Vdst, Vsrc) where {A}
    I = sectortype(Vdst)
    T = recoupling_scalartype(A, sectorscalartype(I))
    N = numind(Vdst)
    return FusionStyle(I) == UniqueFusion() ? UniqueTreeTransformer{T, N} : GenericTreeTransformer{T, N}
end

function TreeTransformer(
        ::Type{A}, transform::Function, p, Vdst::HomSpace{S}, Vsrc::HomSpace{S}, conjsrc::Bool
    ) where {A, S}
    I = sectortype(Vdst)
    return FusionStyle(I) == UniqueFusion() ?
        UniqueTreeTransformer(A, transform, p, Vdst, Vsrc, conjsrc) :
        GenericTreeTransformer(A, transform, p, Vdst, Vsrc, conjsrc)
end

# the recoupling coefficients `U` followed by the twist factor `θ`; a twisted recoupling matrix
# only depends on the sectors as well, so it is shared through `recouplingmatrix` like `U` itself
_twistrecoupling(U::Number, θ::Number) = U * θ
function _twistrecoupling(U::Matrix{T}, θ::Number) where {T}
    isone(θ) && return U
    return recouplingmatrix(scale(U, convert(T, θ)))
end

# braid is special because it has levels; the destination legs in `twistmask` are twisted afterwards,
# which is diagonal in the fusion tree basis and therefore folded into the recoupling coefficients
@cached function treebraider(
        A::Type{TA}, Vdst::TensorMapSpace, Vsrc::TensorMapSpace, p::Index2Tuple, conjsrc::Bool, levels::IndexTuple,
        twistmask::NTuple{N, Bool}
    )::treetransformertype(A, Vdst, Vsrc) where {TA, N}
    Vsrc′, p′ = conjsrc ? (Vsrc', adjointtensorindices(Vsrc, p)) : (Vsrc, p)
    # levels are attached to the legs, so they follow the same relabeling as the permutation
    levels′ = conjsrc ? TupleTools.getindices(levels, adjointtensorindices(Vsrc′, allind(Vsrc′))) : levels
    levels″ = (TupleTools.getindices(levels′, codomainind(Vsrc′)), TupleTools.getindices(levels′, domainind(Vsrc′)))
    T = recoupling_scalartype(A, sectorscalartype(sectortype(Vdst)))
    function fusiontreebraider(f)
        f′, U = _braid(T, f, p′, levels″)
        any(twistmask) || return f′, U
        return f′, _twistrecoupling(U, last(twist(f′, twistmask)))
    end
    return TreeTransformer(A, fusiontreebraider, p, Vdst, Vsrc, conjsrc)
end

@cached function treetransposer(
        A::Type{TA}, Vdst::TensorMapSpace, Vsrc::TensorMapSpace, p::Index2Tuple, conjsrc::Bool
    )::treetransformertype(A, Vdst, Vsrc) where {TA}
    p′ = conjsrc ? adjointtensorindices(Vsrc, p) : p
    T = recoupling_scalartype(A, sectorscalartype(sectortype(Vdst)))
    fusiontreetransform(f) = _transpose(T, f, p′)
    return TreeTransformer(A, fusiontreetransform, p, Vdst, Vsrc, conjsrc)
end


"""
    TraceTransformer{T, N₁, N₂}

Planar trace of a tensor with `N₂` indices into a tensor with `N₁` indices, stored as
`(U, inds_dst, inds_src)` where `U[j, i]` is the coefficient with which the trace of source
subblock `inds_src[i]` contributes to destination subblock `inds_dst[j]`. The data is grouped by
destination, such that every destination subblock appears in exactly one entry, where those
without contributions have no source subblocks. The subblock structures of the destination and source
spaces are kept alongside, such that the [`StridedSubblocks`](@ref) of both tensors can be
created without further lookups.
"""
struct TraceTransformer{T, N₁, N₂}
    data::Vector{GenericTransformerData{T}}
    structure_dst::Vector{StridedStructure{N₁}}
    structure_src::Vector{StridedStructure{N₂}}
end

MemoizationKit.cachesize(t::TraceTransformer) = _cache_generic_size(t)

VectorInterface.scalartype(
    ::Type{<:Union{UniqueTreeTransformer{T}, GenericTreeTransformer{T}, TraceTransformer{T}}}
) where {T} = T

function TraceTransformer(::Type{A}, Vdst::HomSpace, Vsrc::HomSpace, p::Index2Tuple, q::Index2Tuple) where {A}
    t₀ = Base.time()
    src_trees, dst_trees = fusiontrees(Vsrc), fusiontrees(Vdst)
    T = recoupling_scalartype(A, sectorscalartype(sectortype(Vdst)))

    # destination positions => (columns of the recoupling matrix, source positions)
    groups = Dict{Vector{Int}, Tuple{Vector{Vector{T}}, Vector{Int}}}()
    function addcolumn!(inds_dst, u, isrc)
        any(!iszero, u) || return nothing
        us, inds_src = get!(() -> (Vector{T}[], Int[]), groups, inds_dst)
        push!(us, u)
        push!(inds_src, isrc)
        return nothing
    end
    @timeit_debug GLOBAL_TIMER "symmetry: trace coefficients" if FusionStyle(sectortype(Vdst)) isa UniqueFusion
        for (isrc, f) in enumerate(src_trees)
            trace_sectors_match(f, q) || continue
            f′, coeff = planar_trace(f, p, q)
            _, (_, idst) = gettoken(dst_trees, f′)
            addcolumn!([idst], [convert(T, coeff)], isrc)
        end
    else
        for fs_src in fusionblocks(Vsrc)
            trace_sectors_match(fs_src, q) || continue
            fs_dst, U = planar_trace(fs_src, p, q)
            inds_dst = map(fusiontrees(fs_dst)) do f
                _, (_, idst) = gettoken(dst_trees, f)
                return idst
            end
            for (i, f) in enumerate(fusiontrees(fs_src))
                _, (_, isrc) = gettoken(src_trees, f)
                addcolumn!(inds_dst, convert(Vector{T}, U[:, i]), isrc)
            end
        end
    end
    data = GenericTransformerData{T}[(reduce(hcat, us), inds_dst, inds_src) for (inds_dst, (us, inds_src)) in groups]
    # destination subblocks without contributions are only scaled
    covered = falses(length(dst_trees))
    foreach(inds_dst -> covered[inds_dst] .= true, keys(groups))
    for idst in findall(!, covered)
        push!(data, (zeros(T, 1, 0), [idst], Int[]))
    end

    structure_dst = degeneracystructure(Vdst).subblockstructure
    structure_src = degeneracystructure(Vsrc).subblockstructure
    # sort by (approximate) weight to facilitate multi-threading strategies
    weights = map(data) do (U, inds_dst, _)
        return length(U) * prod(structure_dst[first(inds_dst)][1])
    end
    Base.permute!(data, sortperm(weights; rev = true))
    transformer = TraceTransformer(data, structure_dst, structure_src)

    Δt = Base.time() - t₀
    @debug("TraceTransformer for $Vsrc to $Vdst via $p and $q", nblocks = length(data), Δt)

    return transformer
end

"""
    buffersize(transformer::TraceTransformer) -> Int

Compute the workspace size required to trace, recouple and unpack the largest block with
multiple destination subblocks, i.e. `prod(sz_dst) * (rows + cols)` where `(rows, cols) = size(U)`.
"""
function buffersize(transformer::TraceTransformer)
    structure_dst = transformer.structure_dst
    return maximum(transformer.data; init = 0) do (U, inds_dst, _)
        return size(U, 1) == 1 ? 0 : prod(structure_dst[first(inds_dst)][1]) * sum(size(U))
    end
end

function tracetransformertype(::Type{A}, Vdst, Vsrc) where {A}
    T = recoupling_scalartype(A, sectorscalartype(sectortype(Vdst)))
    return TraceTransformer{T, numind(Vdst), numind(Vsrc)}
end

@cached function treetracer(
        A::Type{TA}, Vdst::TensorMapSpace, Vsrc::TensorMapSpace, p::Index2Tuple, q::Index2Tuple
    )::tracetransformertype(A, Vdst, Vsrc) where {TA}
    return TraceTransformer(A, Vdst, Vsrc, p, q)
end

# a twist maps every tree pair onto itself, so this is a `UniqueTreeTransformer` for all sectors,
# where `p` only relabels the legs of a conjugated source
@cached function treetwister(
        A::Type{TA}, Vdst::TensorMapSpace, Vsrc::TensorMapSpace, p::Index2Tuple, conjsrc::Bool,
        twistmask::NTuple{N, Bool}, inv::Bool
    )::UniqueTreeTransformer{recoupling_scalartype(A, sectorscalartype(sectortype(Vdst))), N} where {TA, N}
    # the twist mask is attached to the legs, so it follows the same relabeling as the levels in `treebraider`
    Vsrc′ = conjsrc ? Vsrc' : Vsrc
    twistmask′ = conjsrc ? TupleTools.getindices(twistmask, adjointtensorindices(Vsrc′, allind(Vsrc′))) : twistmask
    fusiontreetwister(f) = twist(f, twistmask′; inv)
    return UniqueTreeTransformer(A, fusiontreetwister, p, Vdst, Vsrc, conjsrc)
end

"""
    device_treebraider(A, Vdst, Vsrc, p, conjsrc, levels, twistmask)
    device_treetransposer(A, Vdst, Vsrc, p, conjsrc)
    device_treetracer(A, Vdst, Vsrc, p, q)
    device_treetwister(A, Vdst, Vsrc, p, conjsrc, twistmask, inv)

Tree transformers for device storage types `A`, to which `treebraider`, `treetransposer`,
`treetracer` and `treetwister` forward. Their methods are added by package extensions. Being
separate functions, the device transformers have their own caches, which can be configured
independently of the host ones.
"""
function device_treebraider end
function device_treetransposer end
function device_treetracer end
function device_treetwister end
@doc (@doc device_treebraider) device_treetransposer
@doc (@doc device_treebraider) device_treetracer
@doc (@doc device_treebraider) device_treetwister

# Keep TensorKit's profiling categories for the phases instrumented by MemoizationKit.
const TensorKitCachedFunction = Union{
    typeof(fusiontreebraid), typeof(fusiontreetranspose),
    typeof(treebraider), typeof(treetransposer), typeof(treetracer), typeof(treetwister),
    typeof(device_treebraider), typeof(device_treetransposer), typeof(device_treetracer), typeof(device_treetwister),
    typeof(sectorstructure), typeof(degeneracystructure),
}
MemoizationKit.instrument_label(f::TensorKitCachedFunction, ::Val{:lookup}) = "bookkeeping: cache $(nameof(f))"
MemoizationKit.instrument_label(f::TensorKitCachedFunction, ::Val{:compute}) = "symmetry: compute $(nameof(f))"
