# Tensor factorization
#----------------------
# using submodule here to import MatrixAlgebraKit functions without polluting namespace
module Factorizations

export copy_oftype, factorisation_scalartype, one!, truncspace

using ..TensorKit
using ..TensorKit: AbstractBlockIterator, AdjointTensorMap, DictGradedSpace, SectorDict, SectorVector,
    TupleGradedSpace,
    blocktype, foreachblock, foreachsector, hasblock, one!, _block_or_empty, _emptyblock,
    similar_diagonal, similarstoragetype
using ..TensorKit: GLOBAL_TIMER
using Dictionaries: gettoken, gettokenvalue
using TimerOutputs: @timeit_debug

using LinearAlgebra: LinearAlgebra, BlasFloat, Diagonal,
    svdvals, svdvals!, eigen, eigen!,
    isposdef, isposdef!

using TensorOperations: Index2Tuple

using MatrixAlgebraKit
import MatrixAlgebraKit as MAK
using MatrixAlgebraKit: AbstractAlgorithm, TruncatedAlgorithm, DiagonalAlgorithm
using MatrixAlgebraKit: TruncationStrategy, NoTruncation, TruncationByValue, TruncationByError,
    TruncationIntersection, TruncationUnion, TruncationByFilter, TruncationByOrder,
    TruncationMultiplets
using MatrixAlgebraKit: diagview

include("utility.jl")
include("matrixalgebrakit.jl")
include("truncation.jl")
include("adjoint.jl")
include("diagonal.jl")
include("pullbacks.jl")
include("pushforwards.jl")

TensorKit.one!(A::AbstractMatrix) = MatrixAlgebraKit.one!(A)

#------------------------------#
# LinearAlgebra overloads
#------------------------------#

function LinearAlgebra.eigen(t::AbstractTensorMap; kwargs...)
    return LinearAlgebra.ishermitian(t) ? eigh_full(t; kwargs...) : eig_full(t; kwargs...)
end
function LinearAlgebra.eigen!(t::AbstractTensorMap; kwargs...)
    return LinearAlgebra.ishermitian(t) ? eigh_full!(t; kwargs...) : eig_full!(t; kwargs...)
end

function LinearAlgebra.eigvals(t::AbstractTensorMap; kwargs...)
    tcopy = copy_oftype(t, factorisation_scalartype(LinearAlgebra.eigen, t))
    return LinearAlgebra.eigvals!(tcopy; kwargs...)
end
LinearAlgebra.eigvals!(t::AbstractTensorMap; kwargs...) = eig_vals!(t)

function LinearAlgebra.svdvals(t::AbstractTensorMap)
    tcopy = copy_oftype(t, factorisation_scalartype(svd_vals!, t))
    return LinearAlgebra.svdvals!(tcopy)
end
LinearAlgebra.svdvals!(t::AbstractTensorMap) = svd_vals!(t)

#--------------------------------------------------#
# Checks for hermiticity and positive definiteness #
#--------------------------------------------------#
function _blockmap(f; kwargs...)
    return function ((c, b))
        return f(b; kwargs...)
    end
end

function MAK.ishermitian(t::AbstractTensorMap; kwargs...)
    return InnerProductStyle(t) === EuclideanInnerProduct() &&
        domain(t) == codomain(t) &&
        all(_blockmap(MAK.ishermitian; kwargs...), blocks(t))
end
function MAK.isantihermitian(t::AbstractTensorMap; kwargs...)
    return InnerProductStyle(t) === EuclideanInnerProduct() &&
        domain(t) == codomain(t) &&
        all(_blockmap(MAK.isantihermitian; kwargs...), blocks(t))
end
LinearAlgebra.ishermitian(t::AbstractTensorMap) = MAK.ishermitian(t)

function LinearAlgebra.checksquare(t::AbstractTensorMap)
    dom = domain(t)
    cod = codomain(t)
    dom == cod || throw(SpaceMismatch(lazy"tensor is not square: codomain $cod ≠ domain $dom"))
    return dom
end

function LinearAlgebra.isposdef(t::AbstractTensorMap)
    return isposdef!(copy_oftype(t, factorisation_scalartype(isposdef, t)))
end
function LinearAlgebra.isposdef!(t::AbstractTensorMap)
    domain(t) == codomain(t) ||
        throw(SpaceMismatch("`isposdef` requires domain and codomain to be the same"))
    InnerProductStyle(spacetype(t)) === EuclideanInnerProduct() || return false
    return all(_blockmap(isposdef!), blocks(t))
end

# TODO: tolerances are per-block, not global or weighted - does that matter?
function MAK.is_left_isometric(t::AbstractTensorMap; kwargs...)
    domain(t) ≾ codomain(t) || return false
    return all(_blockmap(MAK.is_left_isometric; kwargs...), blocks(t))
end
function MAK.is_right_isometric(t::AbstractTensorMap; kwargs...)
    domain(t) ≿ codomain(t) || return false
    return all(_blockmap(MAK.is_right_isometric; kwargs...), blocks(t))
end

end
