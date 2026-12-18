"""
    TreeTransformer

Supertype for structures containing the data for a tree transformation.

Dense CPU transformers store executable traversals and coefficients. Other transformers
describe the mapping by position in [`fusiontrees`](@ref) for backend-specific kernels. The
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

# Terms in a group share a traversal. Offsets address the current tensor buffers,
# so the cache holds no tensor storage. Apply β only on the first term of a row.
struct TransformTerm{T}
    coeff::T
    dst::Int
    src::Int
end

struct TransformGroup{T, N}
    plan::Strided.MapPlan{N, 2}
    initial::Vector{TransformTerm{T}}
    updates::Vector{TransformTerm{T}}
end

# A column transfer refers to a shared layout plan and an offset in the tensor.
struct ColumnTransfer
    plan::Int
    offset::Int
end

struct BufferedTransform{T}
    U::Matrix{T}
    blocksize::Int
    pack::Vector{ColumnTransfer}
    unpack::Vector{ColumnTransfer}
end

# The cache key distinguishes executable CPU layouts from the positional
# transformers used for device packing and other backends.
struct DenseLayout{D, S} end
VectorInterface.scalartype(::Type{DenseLayout{D, S}}) where {D, S} = D

struct DenseTreeTransformer{T, N} <: TreeTransformer
    groups::Vector{TransformGroup{T, N}}
    buffered::Vector{BufferedTransform{T}}
    transfers::Vector{Strided.MapPlan{N, 2}}
    bufsize::Int
    conjsrc::Bool
end

_prepare_transform(::Type, transformer, p, conjsrc) = transformer
function _prepare_transform(::Type{DenseLayout{D, S}}, transformer, p, conjsrc) where {D, S}
    elsizes = (Base.elsize(Vector{D}), Base.elsize(Vector{S}))
    return DenseTreeTransformer(
        scalartype(transformer), transformer.data, transformer.structure_dst,
        transformer.structure_src, linearize(p), conjsrc, elsizes
    )
end

function DenseTreeTransformer(
        ::Type{T}, data, dst::Vector{StridedStructure{N}}, src, perm, conjsrc, elsizes
    ) where {T, N}
    groups = TransformGroup{T, N}[]
    lookup = Dict{NTuple{3, Dims{N}}, Int}()
    buffered = BufferedTransform{T}[]
    transfers = Strided.MapPlan{N, 2}[]
    transfer_ids = empty(lookup)
    bufsize = 0
    for (U, rows, cols) in data
        dims = dst[first(rows)][1]
        # Recoupling matrices are square. Beyond 2×2, pack once per input
        # and unpack once per output instead of traversing every pair.
        if U isa AbstractMatrix && length(U) > 4
            blocksize = prod(dims)
            bufsize = max(bufsize, blocksize * sum(size(U)))
            contiguous = Base.size_to_strides(1, dims...)
            pack = map(cols) do i
                _, ss, os = src[i]
                aligned = ntuple(d -> ss[perm[d]], Val(N))
                _column_transfer!(transfers, transfer_ids, dims, contiguous, aligned, os, elsizes)
            end
            unpack = map(rows) do j
                _, sd, od = dst[j]
                _column_transfer!(transfers, transfer_ids, dims, sd, contiguous, od, (elsizes[1], elsizes[1]))
            end
            push!(buffered, BufferedTransform(U, blocksize, pack, unpack))
            continue
        end
        for (j, idst) in enumerate(rows)
            _, sd, od = dst[idst]
            # Strides of singleton axes do not distinguish traversals.
            sd = map((n, s) -> n == 1 ? 0 : s, dims, sd)
            initial = true
            for (i, isrc) in enumerate(cols)
                c = U isa Number ? U : U[j, i]
                U isa AbstractMatrix && iszero(c) && continue
                _, ss, os = src[isrc]
                aligned = ntuple(d -> dims[d] == 1 ? 0 : ss[perm[d]], Val(N))
                key = (dims, sd, aligned)
                index = get!(lookup, key) do
                    plan = Strided.MapPlan(dims, (sd, aligned); elsizes)
                    push!(groups, TransformGroup(plan, TransformTerm{T}[], TransformTerm{T}[]))
                    return length(groups)
                end
                group = groups[index]
                push!(initial ? group.initial : group.updates, TransformTerm{T}(c, od, os))
                initial = false
            end
        end
    end
    # The vectors live for the lifetime of the transformer cache. Drop spare
    # capacity from incremental construction, especially for small groups.
    for (i, g) in pairs(groups)
        # Disjoint ranges of destination offsets can run in parallel.
        sort!(g.initial; by = _destination)
        sort!(g.updates; by = _destination)
        groups[i] = TransformGroup(g.plan, copy(g.initial), copy(g.updates))
    end
    return DenseTreeTransformer(groups, buffered, transfers, bufsize, conjsrc)
end

function _column_transfer!(plans, ids, dims, sd, ss, offset, elsizes)
    id = get!(ids, (dims, sd, ss)) do
        push!(plans, Strided.MapPlan(dims, (sd, ss); elsizes))
        return length(plans)
    end
    return ColumnTransfer(id, offset)
end

_destination(term::TransformTerm) = term.dst

function MemoizationKit.cachesize(t::DenseTreeTransformer)
    bytes = sizeof(t) + sizeof(t.groups) + sizeof(t.buffered) + sizeof(t.transfers)
    # Recoupling matrices are accounted for by the recouplingmatrix cache.
    for block in t.buffered
        bytes += sizeof(block.pack) + sizeof(block.unpack)
    end
    for group in t.groups
        bytes += _cache_payload_size(group.initial) + _cache_payload_size(group.updates)
    end
    return bytes
end

# (coefficient, destination position, source position)
const UniqueTransformerData{T} = Tuple{T, Int, Int}

# the minimal number of fusion tree pairs per task of `UniqueTreeTransformer`
const UNIQUE_TRANSFORM_MINPAIRS = 1024

"""
    UniqueTreeTransformer{T, N} <: TreeTransformer

Tree transformation for `UniqueFusion` sectors, where every source subblock maps onto a single
destination subblock with a scalar coefficient, stored as `(coeff, idst, isrc)`. The subblock
structures of the destination and source spaces are kept alongside, such that the
[`StridedSubblocks`](@ref) of both tensors can be created without further lookups.
"""
struct UniqueTreeTransformer{T, N} <: TreeTransformer
    data::Vector{UniqueTransformerData{T}}
    structure_dst::Vector{StridedStructure{N}}
    structure_src::Vector{StridedStructure{N}}
end

# (recoupling matrix, destination positions, source positions)
const GenericTransformerData{T} = Tuple{Matrix{T}, Vector{Int}, Vector{Int}}

"""
    GenericTreeTransformer{T, N} <: TreeTransformer

Tree transformation for sectors with multiple fusion channels, where the subblocks of a
[`FusionTreeBlock`](@ref) map onto the subblocks of the transformed block through a recoupling
matrix, stored as `(U, inds_dst, inds_src)`, where `U[j, i]` maps source `i` onto destination `j`.
The subblock structures of the destination and source spaces are kept alongside, such that the
[`StridedSubblocks`](@ref) of both tensors can be created without further lookups.
"""
struct GenericTreeTransformer{T, N} <: TreeTransformer
    data::Vector{GenericTransformerData{T}}
    structure_dst::Vector{StridedStructure{N}}
    structure_src::Vector{StridedStructure{N}}
end

# Both structure arrays are retained by the transformer, even when another cache also
# holds them. Within an entry, identical source/destination arrays are counted only once.
_cache_structure_size(t) = sizeof(t.structure_src) +
    (t.structure_src === t.structure_dst ? 0 : sizeof(t.structure_dst))

MemoizationKit.cachesize(t::UniqueTreeTransformer) = sizeof(t) + _cache_payload_size(t.data) + _cache_structure_size(t)

# The recoupling matrices are shared with other transformers and counted by the cache of `recouplingmatrix`.
MemoizationKit.cachesize(t::GenericTreeTransformer) = _cache_generic_size(t; matrices = false)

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
    transformer = UniqueTreeTransformer(data, structure_dst, structure_src)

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
    transformer = GenericTreeTransformer{T, numind(Vdst)}(data, structure_dst, structure_src)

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
    buffersize(transformer::TreeTransformer) -> Int

Compute the workspace size required to pack, recouple and unpack the largest buffered
block, i.e. `prod(sz_src) * (rows + cols)` where `(rows, cols) = size(U)` is the size of
the recoupling matrix. Dense CPU transformers handle matrices up to 2×2 directly
and need no workspace for those blocks.
"""
buffersize(::UniqueTreeTransformer) = 0
buffersize(t::DenseTreeTransformer) = t.bufsize
function buffersize(transformer::GenericTreeTransformer)
    structure_src = transformer.structure_src
    return maximum(transformer.data; init = 0) do (U, _, inds_src)
        return length(U) == 1 ? 0 : prod(structure_src[first(inds_src)][1]) * sum(size(U))
    end
end

function treetransformertype(::Type{A}, Vdst, Vsrc, unique = FusionStyle(sectortype(Vdst)) == UniqueFusion()) where {A}
    I = sectortype(Vdst)
    T = recoupling_scalartype(A, sectorscalartype(I))
    N = numind(Vdst)
    A <: DenseLayout && return DenseTreeTransformer{T, N}
    return unique ? UniqueTreeTransformer{T, N} : GenericTreeTransformer{T, N}
end

function TreeTransformer(
        ::Type{A}, transform::Function, p, Vdst::HomSpace{S}, Vsrc::HomSpace{S}, conjsrc::Bool
    ) where {A, S}
    I = sectortype(Vdst)
    positional = FusionStyle(I) == UniqueFusion() ?
        UniqueTreeTransformer(A, transform, p, Vdst, Vsrc, conjsrc) :
        GenericTreeTransformer(A, transform, p, Vdst, Vsrc, conjsrc)
    return _prepare_transform(A, positional, p, conjsrc)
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
    ::Type{<:Union{DenseTreeTransformer{T}, UniqueTreeTransformer{T}, GenericTreeTransformer{T}, TraceTransformer{T}}}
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
    )::treetransformertype(A, Vdst, Vsrc, true) where {TA, N}
    # the twist mask is attached to the legs, so it follows the same relabeling as the levels in `treebraider`
    Vsrc′ = conjsrc ? Vsrc' : Vsrc
    twistmask′ = conjsrc ? TupleTools.getindices(twistmask, adjointtensorindices(Vsrc′, allind(Vsrc′))) : twistmask
    fusiontreetwister(f) = twist(f, twistmask′; inv)
    positional = UniqueTreeTransformer(A, fusiontreetwister, p, Vdst, Vsrc, conjsrc)
    return _prepare_transform(A, positional, p, conjsrc)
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
