function factorisation_scalartype(t::AbstractTensorMap)
    T = scalartype(t)
    return promote_type(Float32, typeof(zero(T) / sqrt(abs2(one(T)))))
end
factorisation_scalartype(f, t) = factorisation_scalartype(t)

function copy_oftype(t::AbstractTensorMap, T::Type{<:Number})
    return copy!(similar(t, T), t)
end

function _reverse!(t::AbstractTensorMap; dims = :)
    foreachblock(t) do _, (b,)
        reverse!(b; dims)
        return nothing
    end
    return t
end

MAK.diagview(t::AbstractTensorMap) = SectorDict(c => diagview(b) for (c, b) in blocks(t))
