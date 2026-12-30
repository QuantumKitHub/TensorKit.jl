TensorKit.block(t::ZeroTangent, c::Sector) = t

ChainRulesCore.ProjectTo(::T) where {T <: AbstractTensorMap} = ProjectTo{T}()
function (::ProjectTo{T1})(x::T2) where {
        S, N1, N2, T1 <: AbstractTensorMap{<:Any, S, N1, N2}, T2 <: AbstractTensorMap{<:Any, S, N1, N2},
    }
    T1 === T2 && return x
    y = similar(x, scalartype(T1))
    _project_blocks!(y, x)
    return y
end

function (::ProjectTo{DiagonalTensorMap{T, S, A}})(x::AbstractTensorMap) where {T, S, A}
    x isa DiagonalTensorMap{T, S, A} && return x
    V = space(x, 1)
    space(x) == (V ← V) || throw(SpaceMismatch())
    y = DiagonalTensorMap{T, S, A}(undef, V)
    _project_blocks!(y, x)
    return y
end

# project the blocks of `x` onto those of `y`, which has the same blocks
function _project_blocks!(y::AbstractTensorMap, x::AbstractTensorMap)
    foreachblock(blocks(y), blocks(x)) do _, (by, bx)
        by .= ProjectTo(by)(bx)
        return nothing
    end
    return y
end

@non_differentiable TensorKit.degeneracystructure(::Any)
