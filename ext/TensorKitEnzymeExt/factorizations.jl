function EnzymeRules.forward(
        config::EnzymeRules.FwdConfigWidth{1},
        func::Const{typeof(svd_trunc_no_error!)},
        ::Type{RT},
        A::Annotation{<:AbstractTensorMap},
        USVᴴ::Annotation,
        alg::Annotation{<:MatrixAlgebraKit.TruncatedAlgorithm},
    ) where {RT}
    USVᴴc = svd_compact!(A.val, USVᴴ.val, alg.val.alg)
    dUSVᴴc = is_inactive(config, USVᴴ) ? Enzyme.make_zero(USVᴴc) : USVᴴ.dval
    if !is_inactive(config, A)
        MatrixAlgebraKit.svd_pushforward!(A.dval, A.val, USVᴴc, dUSVᴴc)
        Enzyme.make_zero!(A.dval)
    end
    (Ũ, S̃, Ṽᴴ), ind = MatrixAlgebraKit.truncate(svd_trunc!, USVᴴc, alg.val.trunc)
    primal = (Ũ, S̃, Ṽᴴ)
    shadow = if EnzymeRules.needs_shadow(config)
        dU, dS, dVᴴ = dUSVᴴc
        (
            truncate_domain!(similar(Ũ), dU, ind),
            truncate_diagonal!(similar(S̃), dS, ind),
            truncate_codomain!(similar(Ṽᴴ), dVᴴ, ind),
        )
    else
        nothing
    end
    if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
        return Duplicated(primal, shadow)
    elseif EnzymeRules.needs_primal(config)
        return primal
    elseif EnzymeRules.needs_shadow(config)
        return shadow
    else
        return nothing
    end
end

for (f!, trunc_f!, full_f!, pf!) in (
        (:eigh_trunc_no_error!, :eigh_trunc!, :eigh_full!, :eigh_pushforward!),
        (:eig_trunc_no_error!, :eig_trunc!, :eig_full!, :eig_pushforward!),
    )
    @eval function EnzymeRules.forward(
            config::EnzymeRules.FwdConfigWidth{1},
            func::Const{typeof($f!)},
            ::Type{RT},
            A::Annotation{<:AbstractTensorMap},
            DV::Annotation,
            alg::Annotation{<:MatrixAlgebraKit.TruncatedAlgorithm},
        ) where {RT}
        # A is used in the pushforward and overwritten in the primal call
        Ac = copy(A.val)
        DVf = $full_f!(A.val, DV.val, alg.val.alg)
        dDVf = is_inactive(config, DV) ? Enzyme.make_zero(DVf) : DV.dval
        if !is_inactive(config, A)
            MatrixAlgebraKit.$pf!(A.dval, Ac, DVf, dDVf)
            Enzyme.make_zero!(A.dval)
        end
        (D̃, Ṽ), ind = MatrixAlgebraKit.truncate($trunc_f!, DVf, alg.val.trunc)
        primal = (D̃, Ṽ)
        shadow = if EnzymeRules.needs_shadow(config)
            dD, dV = dDVf
            (
                truncate_diagonal!(similar(D̃), dD, ind),
                truncate_domain!(similar(Ṽ), dV, ind),
            )
        else
            nothing
        end
        if EnzymeRules.needs_primal(config) && EnzymeRules.needs_shadow(config)
            return Duplicated(primal, shadow)
        elseif EnzymeRules.needs_primal(config)
            return primal
        elseif EnzymeRules.needs_shadow(config)
            return shadow
        else
            return nothing
        end
    end
end
