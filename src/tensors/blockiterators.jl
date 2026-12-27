"""
    abstract type AbstractBlockIterator

Supertype of the iterators returned by [`blocks`](@ref), over `sector => block` pairs.

Next to iteration, the blocks can be looked up by sector, with the token interface of
Dictionaries.jl: `gettoken(iter, c)` returns whether there is a block for `c`, together with a token
from which `gettokenvalue(iter, token)` retrieves that block without looking up `c` again.
Subtypes implement `iterate`, `length`, `eltype`, `gettoken` and `gettokenvalue`; `iter[c]` and
`hasblock(iter, c)` then follow.

Unlike [`block(t, c)`](@ref), which returns an empty block of the right size, `iter[c]` throws a
`KeyError` if there is no block for `c`.
"""
abstract type AbstractBlockIterator end

Base.IteratorSize(::AbstractBlockIterator) = Base.HasLength()
Base.IteratorEltype(::AbstractBlockIterator) = Base.HasEltype()
hasblock(iter::AbstractBlockIterator, c::Sector) = first(gettoken(iter, c))
function Base.getindex(iter::AbstractBlockIterator, c::Sector)
    found, token = gettoken(iter, c)
    found || throw(KeyError(c))
    return gettokenvalue(iter, token)
end

"""
    struct BlockIterator{T,S} <: AbstractBlockIterator

Iterate over `sector => block` pairs.

By default, `t` is a tensor and `structure` lists its sectors. A `TensorMap` stores only
its data vector and block layout here, so tensors of different ranks can share the same
iterator type.
"""
struct BlockIterator{T, S} <: AbstractBlockIterator
    t::T
    structure::S
end

Base.eltype(::Type{<:BlockIterator{T}}) where {T} = Pair{sectortype(T), blocktype(T)}
Base.length(iter::BlockIterator) = length(iter.structure)
Base.isdone(iter::BlockIterator, state...) = Base.isdone(iter.structure, state...)

# default: the tensor and its block sectors
function Base.iterate(iter::BlockIterator{<:AbstractTensorMap}, state...)
    next = iterate(iter.structure, state...)
    isnothing(next) && return next
    c, newstate = next
    return c => block(iter.t, c), newstate
end

# Block iterators without tokens of their own use the sector as token, following the fallback of
# Dictionaries.jl for containers that are not tokenizable.
Dictionaries.istokenizable(::BlockIterator) = false
Dictionaries.tokentype(iter::BlockIterator) = sectortype(iter.t)
Dictionaries.gettoken(iter::BlockIterator, c::Sector) = hasblock(iter.t, c), c
Dictionaries.gettokenvalue(iter::BlockIterator, c) = block(iter.t, c)
function Dictionaries.iteratetoken(iter::BlockIterator, state...)
    next = iterate(iter, state...)
    isnothing(next) && return nothing
    (c, _), newstate = next
    return c, newstate
end

# The default sector list supports lookup by position.
const SectorBlocks = BlockIterator{<:Any, <:Indices}
Dictionaries.istokenizable(::SectorBlocks) = true
Dictionaries.tokentype(iter::SectorBlocks) = Dictionaries.tokentype(iter.structure)
Dictionaries.gettoken(iter::SectorBlocks, c::Sector) = gettoken(iter.structure, c)
Dictionaries.iteratetoken(iter::SectorBlocks, state...) = Dictionaries.iteratetoken(iter.structure, state...)
function Dictionaries.gettokenvalue(iter::SectorBlocks, token)
    c = gettokenvalue(iter.structure, token)
    return block(iter.t, c)
end

"""
    struct AdjointBlockIterator{I} <: AbstractBlockIterator

Iterator over the blocks of an adjoint tensor, i.e. the adjoints of the blocks in the iterator
`parent::I` over the blocks of its parent.
"""
struct AdjointBlockIterator{I <: AbstractBlockIterator} <: AbstractBlockIterator
    parent::I
end

function Base.eltype(::Type{AdjointBlockIterator{I}}) where {I}
    K, V = fieldtypes(eltype(I))
    return Pair{K, Base.promote_op(adjoint, V)}
end
Base.length(iter::AdjointBlockIterator) = length(iter.parent)
Base.isdone(iter::AdjointBlockIterator, state...) = Base.isdone(iter.parent, state...)

function Base.iterate(iter::AdjointBlockIterator, state...)
    next = iterate(iter.parent, state...)
    isnothing(next) && return next
    (c, b), newstate = next
    return c => adjoint(b), newstate
end
Dictionaries.istokenizable(iter::AdjointBlockIterator) = Dictionaries.istokenizable(iter.parent)
Dictionaries.tokentype(iter::AdjointBlockIterator) = Dictionaries.tokentype(iter.parent)
Dictionaries.iteratetoken(iter::AdjointBlockIterator, state...) = Dictionaries.iteratetoken(iter.parent, state...)
Dictionaries.gettoken(iter::AdjointBlockIterator, c::Sector) = gettoken(iter.parent, c)
Dictionaries.gettokenvalue(iter::AdjointBlockIterator, token) = adjoint(gettokenvalue(iter.parent, token))

# The block of `c`, or an empty `0 × 0` block of the same type if there is none, with
# `_emptyblock(iter, c)` implemented by each block iterator. Factorizations use these as outputs
# that are not computed.
function _block_or_empty(iter::AbstractBlockIterator, c::Sector)
    found, token = gettoken(iter, c)
    return found ? gettokenvalue(iter, token) : _emptyblock(iter, c)
end
# the same, from the result `(found, token)` of looking up `c`
_block_or_empty(iter::AbstractBlockIterator, (found, token)::Tuple{Bool, Any}, c::Sector) =
    found ? gettokenvalue(iter, token) : _emptyblock(iter, c)
_emptyblock(iter::BlockIterator{<:AbstractTensorMap}, c::Sector) = reshape(block(iter.t, c), (0, 0))
_emptyblock(iter::AdjointBlockIterator, c::Sector) = adjoint(_emptyblock(iter.parent, c))

"""
    foreachsector(f, iters::AbstractBlockIterator...)

Call `f(c, tokens)` for every sector `c` in which at least one of the block iterators `iters`
has a block, where `tokens` holds `gettoken(iter, c)`, i.e. a pair `(found, token)`, for each
iterator. `f` decides what a missing block means, and builds the blocks it needs with
`gettokenvalue(iter, token)`.

The loop is behind a function barrier on the block iterators: for a `TensorMap`, it only depends
on the type of its blocks, and not on its spaces or number of indices.
"""
@noinline function foreachsector(f, iters::Vararg{AbstractBlockIterator, N}) where {N}
    for c in _sectorunion(map(keys, iters))
        f(c, map(iter -> gettoken(iter, c), iters))
    end
    return nothing
end

"""
    SortedSectorUnion(sectors::Tuple)

Lazy iterator over the sorted union of the collections of sectors in `sectors`, each of which is
sorted, as the block sectors of a tensor are. It merges them without allocating: its state holds
the next element of each collection.
"""
struct SortedSectorUnion{I <: Sector, T <: Tuple}
    sectors::T
end
SortedSectorUnion(sectors::Tuple) = SortedSectorUnion{eltype(first(sectors)), typeof(sectors)}(sectors)

Base.IteratorSize(::Type{<:SortedSectorUnion}) = Base.SizeUnknown()
Base.eltype(::Type{<:SortedSectorUnion{I}}) where {I} = I

@inline Base.iterate(u::SortedSectorUnion) = _iterate_union(u, map(iterate, u.sectors))
@inline Base.iterate(u::SortedSectorUnion, nexts) = _iterate_union(u, nexts)
@inline function _iterate_union(u::SortedSectorUnion, nexts::Tuple)
    c = _minhead(nexts)
    isnothing(c) && return nothing
    # advance every collection whose next element is `c`
    nexts′ = map(u.sectors, nexts) do cs, next
        @inline
        return (!isnothing(next) && isequal(first(next), c)) ? iterate(cs, last(next)) : next
    end
    return c, nexts′
end
# the smallest next element of the collections, or `nothing` if they are all exhausted
@inline _minhead(::Tuple{}) = nothing
@inline function _minhead(nexts::Tuple)
    a = _minhead(Base.tail(nexts))
    next = first(nexts)
    isnothing(next) && return a
    b = first(next)
    return (isnothing(a) || isless(b, a)) ? b : a
end

# the sorted union of the sorted collections of sectors in `sectors`: a single collection is
# iterated directly, which avoids the state of `SortedSectorUnion`, whose elements may be
# `nothing`, and on which Enzyme otherwise reports a runtime activity error
_sectorunion(sectors::Tuple{Any}) = only(sectors)
_sectorunion(sectors::Tuple) = SortedSectorUnion(sectors)

# the sectors of a block iterator, sorted, without building its blocks
Base.keys(iter::AbstractBlockIterator) = (c for (c, _) in iter)
Base.keys(iter::BlockIterator{<:AbstractTensorMap}) = blocksectors(iter.t)
Base.keys(iter::AdjointBlockIterator) = keys(iter.parent)

"""
    foreachblock(f, iters::AbstractBlockIterator...)

Call `f(c, blocks)` for every sector `c` in which the block iterators `iters` have a block, with
`blocks` the tuple of their blocks for `c`. This is [`foreachsector`](@ref) for iterators over
the blocks of tensors with the same block sectors: it throws a `KeyError` if one of them has no
block for a sector of another.
"""
function foreachblock(f, iters::Vararg{AbstractBlockIterator, N}) where {N}
    foreachsector(iters...) do c, tokens
        f(c, _gettokenvalues(c, iters, tokens))
        return nothing
    end
    return nothing
end

"""
    mapreduceblock(f, op, init, iters::AbstractBlockIterator...)

Reduce `f(c, blocks)` over the sectors `c` of the block iterators `iters` with `op`, starting
from `init`, with `blocks` as in [`foreachblock`](@ref).
"""
@noinline function mapreduceblock(f, op, init, iters::Vararg{AbstractBlockIterator, N}) where {N}
    acc = init
    for c in _sectorunion(map(keys, iters))
        acc = op(acc, f(c, map(iter -> iter[c], iters)))
    end
    return acc
end

"""
    allblocks(f, iters::AbstractBlockIterator...)

Whether `f(c, blocks)` holds for all sectors `c` of the block iterators `iters`, with `blocks` as
in [`foreachblock`](@ref), stopping at the first sector for which it does not.
"""
@noinline function allblocks(f, iters::Vararg{AbstractBlockIterator, N}) where {N}
    for c in _sectorunion(map(keys, iters))
        f(c, map(iter -> iter[c], iters)) || return false
    end
    return true
end

# the blocks of `iters` for sector `c`, from the results `tokens` of looking it up
function _gettokenvalues(c::Sector, iters::Tuple, tokens::Tuple)
    return map(iters, tokens) do iter, (found, token)
        found || throw(KeyError(c))
        return gettokenvalue(iter, token)
    end
end

# TODO: implement scheduler
"""
    foreachblock(f, ts::AbstractTensorMap...; [scheduler])

Apply `f` to each block of `t` and the corresponding blocks of `ts`.
Optionally, `scheduler` can be used to parallelize the computation.
This function is equivalent to the following loop:

```julia
for c in union(blocksectors.(ts)...)
    bs = map(t -> block(t, c), ts)
    f(c, bs)
end
```
"""
function foreachblock(f, t, ts::Vararg{Any, N}; scheduler = nothing) where {N}
    tensors = (t, ts...)
    allsectors = union(map(blocksectors, tensors)...)
    foreach(allsectors) do c
        return f(c, map(x -> block(x, c), tensors))
    end
    return nothing
end
function foreachblock(f, t; scheduler = nothing)
    foreach(blocks(t)) do (c, b)
        return f(c, (b,))
    end
    return nothing
end

function show_blocks(io, mime::MIME"text/plain", iter; maytruncate::Bool = true)
    if maytruncate && get(io, :limit, false)
        numlinesleft, numcols = get(io, :displaysize, displaysize(io))::Tuple{Int, Int}
        numlinesleft -= 2 # lines of headers have already been subtracted, but not the 2 spare lines for old and new prompts
        minlinesperblock = 7 # aim to have at least this many lines per printed block (= 5 lines for the actual matrix)
        minnumberofblocks = clamp(length(iter), 1, 3) # aim to show at least this many blocks
        truncateblocks = sum(cb -> min(size(cb[2], 1) + 2, minlinesperblock), iter; init = 0) > numlinesleft
        maxnumlinesperblock = max(div(numlinesleft - 2 * truncateblocks, minnumberofblocks), minlinesperblock)
        # aim to show at least minnumberofblocks, but not if this means that there would be less than minlinesperblock
        # deduct two lines for a truncation message (and newline) if needed
        for (n, (c, b)) in enumerate(iter)
            n == 1 || print(io, "\n\n")
            numlinesneeded = min(size(b, 1) + 2, maxnumlinesperblock)
            if numlinesleft >= numlinesneeded + 2 * truncateblocks
                # we can still print at least this block, and have two lines for
                # the truncation message (and its newline) if it is required
                print(io, " * ", c, " => ")
                newio = IOContext(io, :displaysize => (maxnumlinesperblock - 1 + 3, numcols))
                # subtract 1 line for the newline, but add 3 because of how matrices are printed
                show(newio, mime, b)
                numlinesleft -= numlinesneeded
            else
                print(io, " * ", "  \u2026   [output of ", length(iter) - n + 1, " more block(s) truncated]")
                break
            end
        end
    else
        first = true
        for (c, b) in iter
            first || print(io, "\n\n")
            print(io, " * ", c, " => ")
            show(io, mime, b)
            first = false
        end
    end
    return nothing
end

function show_blocks(io, iter)
    print(io, "(")
    Base.join(io, iter, ", ")
    print(io, ")")
    return nothing
end

function Base.summary(io::IO, b::BlockIterator)
    print(io, "blocks(")
    Base.showarg(io, b.t, false)
    print(io, ")")
    return nothing
end

function Base.summary(io::IO, b::AdjointBlockIterator)
    print(io, "adjoint of ")
    summary(io, b.parent)
    return nothing
end

function Base.show(io::IO, mime::MIME"text/plain", b::AbstractBlockIterator)
    summary(io, b)
    println(io, ":")
    (numlines, numcols) = get(io, :displaysize, displaysize(io))::Tuple{Int, Int}
    newio = IOContext(io, :displaysize => (numlines - 1, numcols))
    show_blocks(newio, mime, b; maytruncate = false)
    return nothing
end

# Positional subblock collections
# -------------------------------
# These address subblocks by their position in the canonical order of `fusiontrees(space(t))`,
# hoisting the space-level lookups out of the individual accesses.

"""
    struct SubblockIterator{T <: AbstractTensorMap, S}
    SubblockIterator(t::AbstractTensorMap)

Collection of the subblocks of a tensor of type `T`, indexable both by fusion tree pair and by
token, i.e. by the position in the canonical order of [`fusiontrees`](@ref), and iterating over
`(f₁, f₂) => subblock` pairs. This is what [`subblocks`](@ref) returns.

This object additionally has a `structure` field which can be used to precompute data that facilitates
fast indexing/iteration. By default this only holds the fusion tree pairs, but it can be any dictionary
mapping those onto the data needed to address the relevant subblocks, as `TensorMap` does.
"""
struct SubblockIterator{T <: AbstractTensorMap, S}
    t::T
    structure::S
end

# default just holds the set of fusiontrees for fast iteration and mapping index to fusiontree
SubblockIterator(t::AbstractTensorMap) = SubblockIterator(t, fusiontrees(t))

storagetype(::Type{<:SubblockIterator{T}}) where {T} = storagetype(T)

Base.IteratorSize(::SubblockIterator) = Base.HasLength()
Base.IteratorEltype(::SubblockIterator) = Base.HasEltype()
Base.eltype(::Type{<:SubblockIterator{T}}) where {T} = Pair{fusiontreetype(T), subblocktype(T)}
Base.length(iter::SubblockIterator) = length(iter.structure)
Base.firstindex(::SubblockIterator) = 1
Base.lastindex(iter::SubblockIterator) = length(iter)
Base.isdone(iter::SubblockIterator, i::Int = 1) = i > length(iter)

@propagate_inbounds Base.getindex(iter::SubblockIterator, i::Int) =
    subblock(iter.t, gettokenvalue(keys(iter.structure), i))
@propagate_inbounds Base.getindex(iter::SubblockIterator, f::FusionTreePair) = subblock(iter.t, f)

function Base.iterate(iter::SubblockIterator, i::Int = 1)
    i > length(iter) && return nothing
    @inbounds return gettokenvalue(keys(iter.structure), i) => iter[i], i + 1
end

function Base.showarg(io::IO, iter::SubblockIterator, toplevel::Bool)
    print(io, "subblocks(")
    Base.showarg(io, iter.t, false)
    print(io, ")")
    return nothing
end
function Base.summary(io::IO, iter::SubblockIterator)
    Base.showarg(io, iter, true)
    return nothing
end

function show_subblocks(io::IO, mime::MIME"text/plain", iter::SubblockIterator)
    if FusionStyle(sectortype(iter.t)) isa UniqueFusion
        first = true
        for ((f₁, f₂), b) in iter
            first || print(io, "\n\n")
            print(io, " * ", f₁.uncoupled, " ← ", f₂.uncoupled, " => ")
            show(io, mime, b)
            first = false
        end
    else
        first = true
        for ((f₁, f₂), b) in iter
            first || print(io, "\n\n")
            print(io, " * ", (f₁, f₂), " => ")
            show(io, mime, b)
            first = false
        end
    end
    return nothing
end

function Base.show(io::IO, mime::MIME"text/plain", iter::SubblockIterator)
    summary(io, iter)
    println(io, ":")
    show_subblocks(io, mime, iter)
    return nothing
end

"""
    struct StridedSubblocks{A <: DenseVector, N}
    StridedSubblocks(t::TensorMap)

Sector-independent, integer-indexable collection of the subblocks of a `TensorMap`, as `StridedView`s into its flat data vector.
Subblock `i` corresponds to the `i`th fusion tree pair in the canonical order of [`fusiontrees`](@ref).

This is the data structure consumed by the index manipulation kernels, whose type does not depend on the sectortype of `t`:
it only carries the storage type `A` of the flat data vector and the number of indices `N` of the subblocks.
As a result, the kernels do not have to be recompiled for each new symmetry type.
"""
struct StridedSubblocks{A <: DenseVector, N}
    data::A
    structure::Vector{StridedStructure{N}}
    # store the data as `StridedView` parents it, so that `A` is also the parent type of the views
    function StridedSubblocks(data::DenseVector, structure::Vector{StridedStructure{N}}) where {N}
        data′ = parent(StridedView(data))
        return new{typeof(data′), N}(data′, structure)
    end
end

storagetype(::Type{StridedSubblocks{A, N}}) where {A, N} = A

Base.length(s::StridedSubblocks) = length(s.structure)
Base.firstindex(s::StridedSubblocks) = 1
Base.lastindex(s::StridedSubblocks) = length(s)
Base.eltype(::Type{StridedSubblocks{A, N}}) where {A, N} = StridedView{eltype(A), N, A, typeof(identity)}

Base.@propagate_inbounds function Base.getindex(s::StridedSubblocks, i::Int)
    sz, str, offset = s.structure[i]
    return StridedView(s.data, sz, str, offset)
end

function Base.iterate(s::StridedSubblocks, i::Int = 1)
    i > length(s) && return nothing
    return @inbounds(s[i]), i + 1
end
