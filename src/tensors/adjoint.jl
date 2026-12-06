# AdjointTensorMap: lazy adjoint
#==========================================================#
"""
    struct AdjointTensorMap{T <: Number, S <: IndexSpace, N₁, N₂, TT <: AbstractTensorMap} <: AbstractTensorMap{T, S, N₁, N₂}

Specific subtype of [`AbstractTensorMap`](@ref) that is a lazy wrapper for representing the
adjoint of an instance of [`AbstractTensorMap`](@ref).
"""
struct AdjointTensorMap{T <: Number, S <: IndexSpace, N₁, N₂, TT <: AbstractTensorMap{T, S, N₂, N₁}} <:
    AbstractTensorMap{T, S, N₁, N₂}
    parent::TT
end
Base.parent(t::AdjointTensorMap) = t.parent
parenttype(t::AdjointTensorMap) = parenttype(typeof(t))
parenttype(::Type{AdjointTensorMap{T, S, N₁, N₂, TT}}) where {T, S, N₁, N₂, TT} = TT
parenttype(::Type{Union{}}) = throw(MethodError(parenttype, (Union{},)))

# Constructor: construct from taking adjoint of a tensor
Base.adjoint(t::AdjointTensorMap) = parent(t)
Base.adjoint(t::AbstractTensorMap) = AdjointTensorMap(t)

# Properties
space(t::AdjointTensorMap) = adjoint(space(parent(t)))
dim(t::AdjointTensorMap) = dim(parent(t))
storagetype(::Type{AdjointTensorMap{T, S, N₁, N₂, TT}}) where {T, S, N₁, N₂, TT} = storagetype(TT)

# Blocks and subblocks
#----------------------
block(t::AdjointTensorMap, s::Sector) = block(parent(t), s)'

blocks(t::AdjointTensorMap) = BlockIterator(adjoint, blocks(parent(t)))

function blocktype(::Type{AdjointTensorMap{T, S, N₁, N₂, TT}}) where {T, S, N₁, N₂, TT}
    return Base.promote_op(adjoint, blocktype(TT))
end

function Base.eltype(::Type{<:BlockIterator{typeof(adjoint), B}}) where {B}
    P = eltype(B)
    return Pair{fieldtype(P, :first), Base.promote_op(adjoint, fieldtype(P, :second))}
end

function Base.iterate(iter::BlockIterator{typeof(adjoint)}, state...)
    next = iterate(iter.structure, state...)
    isnothing(next) && return next
    (c, b), newstate = next
    return c => adjoint(b), newstate
end

function Base.getindex(iter::BlockIterator{typeof(adjoint)}, c::Sector)
    return adjoint(Base.getindex(iter.structure, c))
end

function _findblock(iter::BlockIterator{typeof(adjoint)}, c::Sector)
    b = _findblock(iter.structure, c)
    return isnothing(b) ? nothing : adjoint(b)
end

function Base.summary(io::IO, b::BlockIterator{typeof(adjoint)})
    print(io, "adjoint of ")
    summary(io, b.structure)
    return nothing
end

Base.@propagate_inbounds function subblock(t::AdjointTensorMap, (f₁, f₂)::Tuple{FusionTree, FusionTree})
    tp = parent(t)
    data = subblock(tp, (f₂, f₁))
    return permutedims(conj(data), (domainind(tp)..., codomainind(tp)...))
end

Adapt.adapt_structure(to, x::AdjointTensorMap) = adjoint(Adapt.adapt(to, parent(x)))

LinearAlgebra.norm(t::AdjointTensorMap, p::Real = 2) = norm(parent(t), p)

# Show
#------
function Base.showarg(io::IO, t::AdjointTensorMap, toplevel::Bool)
    print(io, "adjoint(")
    Base.showarg(io, parent(t), false)
    print(io, ")")
    return nothing
end
