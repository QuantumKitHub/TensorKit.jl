module TensorKitEnzymeTestUtilsExt

using TensorKit
using EnzymeTestUtils
using EnzymeTestUtils: Enzyme
import EnzymeTestUtils: to_vec, from_vec, rand_tangent

function EnzymeTestUtils.to_vec(x::TensorMap, seen_vecs::EnzymeTestUtils.AliasDict)
    has_seen = haskey(seen_vecs, x)
    is_const = Enzyme.Compiler.guaranteed_const(Core.Typeof(x))
    x_vec, back = if has_seen || is_const
        Float32[], nothing
    else
        vec_of_vecs = [b * TensorKit.sqrtdim(c) for (c, b) in blocks(x)]
        result = to_vec(vec_of_vecs)
        seen_vecs[x] = first(result)
        result
    end
    function TensorMap_from_vec(x_vec_new::AbstractVector, seen_xs::EnzymeTestUtils.AliasDict)
        if xor(has_seen, haskey(seen_xs, x))
            throw(ErrorException("Arrays must be reconstructed in the same order as they are vectorized."))
        end
        has_seen && return seen_xs[x]
        is_const && return x

        x_new = similar(x)
        xvec_of_vecs = back(x_vec_new)
        for (i, (c, b)) in enumerate(blocks(x_new))
            scale!(b, xvec_of_vecs[i], TensorKit.invsqrtdim(c))
        end
        if Core.Typeof(x_new) != Core.Typeof(x)
            x_new = Core.Typeof(x)(x_new)
        end
        seen_xs[x] = x_new
        return x_new
    end
    return x_vec, TensorMap_from_vec
end
function EnzymeTestUtils.to_vec(t::TensorKit.AdjointTensorMap, seen_vecs::EnzymeTestUtils.AliasDict)
    parent_vec, parent_t = to_vec(parent(t), seen_vecs)
    return parent_vec, adjoint ∘ parent_t
end
function EnzymeTestUtils.to_vec(t::TensorKit.DiagonalTensorMap, seen_vecs::EnzymeTestUtils.AliasDict)
    parent_vec, parent_t = to_vec(TensorMap(t), seen_vecs)
    return parent_vec, TensorKit.DiagonalTensorMap ∘ parent_t
end
function EnzymeTestUtils.to_vec(v::TensorKit.SectorVector, seen_vecs::EnzymeTestUtils.AliasDict)
    has_seen = haskey(seen_vecs, v)
    is_const = Enzyme.Compiler.guaranteed_const(Core.Typeof(v))
    v_vec, back = if has_seen || is_const
        Float32[], nothing
    else
        vec_of_vecs = [b * TensorKit.sqrtdim(c) for (c, b) in pairs(v)]
        result = to_vec(vec_of_vecs)
        seen_vecs[v] = first(result)
        result
    end
    function SectorVector_from_vec(v_vec_new::AbstractVector, seen_xs::EnzymeTestUtils.AliasDict)
        if xor(has_seen, haskey(seen_xs, v))
            throw(ErrorException("Arrays must be reconstructed in the same order as they are vectorized."))
        end
        has_seen && return seen_xs[v]
        is_const && return v

        v_new = similar(v)
        vvec_of_vecs = back(v_vec_new)
        for (i, (c, b)) in enumerate(pairs(v_new))
            scale!(b, vvec_of_vecs[i], TensorKit.invsqrtdim(c))
        end
        seen_xs[v] = v_new
        return v_new
    end
    return v_vec, SectorVector_from_vec
end

# generate random tangents for testing
function EnzymeTestUtils.rand_tangent(rng, t::TensorMap)
    return TensorMap(EnzymeTestUtils.rand_tangent(rng, t.data), space(t))
end

function EnzymeTestUtils.rand_tangent(rng, t::TensorKit.AdjointTensorMap)
    return adjoint(rand_tangent(rng, parent(t)))
end

function EnzymeTestUtils.rand_tangent(rng, t::DiagonalTensorMap)
    return DiagonalTensorMap(EnzymeTestUtils.rand_tangent(rng, t.data), space(t, 1))
end

function EnzymeTestUtils.map_fields_recursive(f::typeof(Base.copyto!), y::TensorKit.SortedVectorDict{K, V}, x::TensorKit.SortedVectorDict{K, V}) where {K, V}
    copyto!(y.keys, x.keys)
    copyto!(y.values, x.values)
    return y
end

end
