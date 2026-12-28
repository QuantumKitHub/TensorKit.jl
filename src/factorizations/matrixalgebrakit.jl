# Algorithm selection
# -------------------
for f in
    [
        :svd_compact, :svd_full, :svd_vals,
        :qr_compact, :qr_full, :qr_null,
        :lq_compact, :lq_full, :lq_null,
        :eig_full, :eig_vals, :eigh_full, :eigh_vals,
        :left_polar, :right_polar,
        :project_hermitian, :project_antihermitian, :project_isometric,
        :exponential,
    ]
    f! = Symbol(f, :!)
    @eval function MAK.default_algorithm(::typeof($f!), ::Type{T}; kwargs...) where {T <: AbstractTensorMap}
        return MAK.default_algorithm($f!, blocktype(T); kwargs...)
    end
    @eval function MAK.copy_input(::typeof($f), t::AbstractTensorMap)
        return @timeit_debug GLOBAL_TIMER "alloc: copy_input" copy_oftype(
            t, factorisation_scalartype($f, t)
        )
    end
end

MAK.default_algorithm(::typeof(exponential!), ::Type{Tuple{E, T}}; kwargs...) where {E <: Number, T <: AbstractTensorMap} =
    MAK.default_algorithm(exponential!, blocktype(T); kwargs...)
MAK.copy_input(::typeof(exponential), (τ, t)::Tuple{E, T}) where {E <: Number, T <: AbstractTensorMap} =
    (τ, copy_oftype(t, (E <: Complex ? complex : identity)(factorisation_scalartype(exponential, t))))

_select_truncation(f, ::AbstractTensorMap, trunc::TruncationStrategy) = trunc
function _select_truncation(::typeof(left_null!), ::AbstractTensorMap, trunc::NamedTuple)
    return MAK.null_truncation_strategy(; trunc...)
end

# Generic Implementations
# -----------------------
# The factorizations are applied to the blocks of `t` and the corresponding blocks of the outputs,
# behind a function barrier on the block iterators, which for a `TensorMap` do not depend on its
# spaces or number of indices, such that this is only compiled once per type of blocks.
#
# Apart from the null spaces, every nonempty output must have a block in each input sector.
# Passing an empty tensor, e.g. `Q` in `left_orth!` to only compute `R`, passes empty `0 × 0`
# blocks to MatrixAlgebraKit, which checks that this is allowed. Where `t` has no block, it is
# `m × 0` or `0 × n`, and an output may still have a block, which `_missing_block!` fills in.

# the block `b` of the `k`th output, for a sector in which `t` has no block
function _missing_block!(f!, ::Val{k}, c, b) where {k}
    throw(ArgumentError(lazy"output $k of `$f!` has a block in sector $c, but its input has none"))
end
# t = Q * R with t m × 0: Q is any unitary m × m matrix
_missing_block!(::typeof(qr_full!), ::Val{1}, c, Q) = one!(Q)
# t = L * Q with t 0 × n: Q is any unitary n × n matrix
_missing_block!(::typeof(lq_full!), ::Val{2}, c, Q) = one!(Q)
# t = U * S * Vᴴ with t m × 0 or 0 × n: U or Vᴴ is any unitary matrix
_missing_block!(::typeof(svd_full!), ::Union{Val{1}, Val{3}}, c, U) = one!(U)
# t = W * P with t 0 × n, or t = P * Wᴴ with t m × 0: P = √(t' * t) or √(t * t') vanishes
_missing_block!(::typeof(left_polar!), ::Val{2}, c, P) = fill!(P, zero(eltype(P)))
_missing_block!(::typeof(right_polar!), ::Val{1}, c, P) = fill!(P, zero(eltype(P)))
# the null space of t m × 0 or 0 × n is the full space
_missing_block!(::Union{typeof(qr_null!), typeof(lq_null!)}, ::Val{1}, c, N) = one!(N)

# Both methods assume that the caller has already checked that each nonempty
# output contains every input sector. Equal block counts then imply identical
# sector sets, so only outputs with more blocks need to be scanned.
function _missing_blocks!(f!::Fn, tblocks, iter, k::Val) where {Fn}
    length(iter) > length(tblocks) || return nothing
    for (c, b) in iter
        hasblock(tblocks, c) || _missing_block!(f!, k, c, b)
    end
    return nothing
end
function _missing_blocks!(f!::Fn, tblocks, Fblocks::Tuple{Vararg{Any, N}}) where {Fn, N}
    map(Fblocks, ntuple(Val, Val(N))) do iter, k
        return _missing_blocks!(f!, tblocks, iter, k)
    end
    return nothing
end

function _factorize_block!(f!, alg, tblock, Fbs)
    @timeit_debug GLOBAL_TIMER "dense: MatrixAlgebraKit" begin
        Fbs′ = f!(tblock, Fbs, alg)
        # deal with the case where the output is not in-place
        for (b′, b) in zip(Fbs′, Fbs)
            b === b′ || copy!(b, b′)
        end
    end
    return nothing
end

# Factorize only the input blocks, then handle sectors present only in the outputs.
@noinline function _factorize_blocks!(f!::Fn, alg, tblocks, Fblocks::Tuple) where {Fn}
    for (c, tblock) in tblocks
        Fbs = map(iter -> _required_block(f!, iter, c), Fblocks)
        _factorize_block!(f!, alg, tblock, Fbs)
    end
    _missing_blocks!(f!, tblocks, Fblocks)
    return nothing
end

# In full QR/LQ and polar decompositions, Q or P covers every sector that needs
# work. If the caller omitted this factor, the input covers the remaining work.
@noinline function _factorize_blocks!(f!::Fn, alg, tblocks, Fblocks::Tuple{Any, Any}, ::Val{k}) where {Fn, k}
    driver, other = Fblocks[k], Fblocks[3 - k]
    iszero(length(driver)) && return _factorize_blocks!(f!, alg, tblocks, Fblocks)

    nfound = 0
    for (c, b) in driver
        found, token = gettoken(tblocks, c)
        if !found
            _missing_block!(f!, Val(k), c, b)
            continue
        end
        nfound += 1
        b′ = _required_block(f!, other, c)
        Fbs = k == 1 ? (b, b′) : (b′, b)
        _factorize_block!(f!, alg, gettokenvalue(tblocks, token), Fbs)
    end
    nfound == length(tblocks) || _missing_output_error(f!, tblocks, driver)
    _missing_blocks!(f!, tblocks, other, Val(3 - k))
    return nothing
end

# a single output with a block in every sector of `t`, such as the eigenvalues or a projection:
# loop over the blocks of `t` and look up the output block by sector
function _factorize_blocks!(f!::Fn, alg, tblocks, Nblocks) where {Fn}
    _factorize_blocks_of_input!(f!, alg, tblocks, Nblocks)
    return nothing
end
@noinline function _factorize_blocks_of_input!(f!::Fn, alg, tblocks, Nblocks) where {Fn}
    for (c, b) in tblocks
        Nblock = _required_block(f!, Nblocks, c)
        @timeit_debug GLOBAL_TIMER "dense: MatrixAlgebraKit" begin
            Nblock′ = f!(b, Nblock, alg)
            # deal with the case where the output is not the same as the input
            Nblock === Nblock′ || copy!(Nblock, Nblock′)
        end
    end
    return nothing
end
# Iterate over the requested null space. A sector with no input block contributes
# the full space, and a sector with no null vectors needs no factorization.
@noinline function _factorize_null_blocks!(f!::Fn, alg, tblocks, Nblocks) where {Fn}
    for (c, Nblock) in Nblocks
        tfound, ttoken = gettoken(tblocks, c)
        if !tfound
            _missing_block!(f!, Val(1), c, Nblock)
            continue
        end
        @timeit_debug GLOBAL_TIMER "dense: MatrixAlgebraKit" begin
            Nblock′ = f!(gettokenvalue(tblocks, ttoken), Nblock, alg)
            Nblock === Nblock′ || copy!(Nblock, Nblock′)
        end
    end
    return nothing
end

# An output must have a block in sector `c` of `t` unless it has no blocks at all.
# An empty output, such as `Q` when only `R` is needed, gets `0 × 0` blocks, which
# MatrixAlgebraKit does not compute.
function _required_block(f!, iter, c::Sector)
    found, token = gettoken(iter, c)
    found && return gettokenvalue(iter, token)
    isempty(keys(iter)) || _missing_output_error(f!, c)
    return _emptyblock(iter, c)
end
@noinline function _missing_output_error(f!, tblocks, iter)
    c = first(c for c in keys(tblocks) if !hasblock(iter, c))
    return _missing_output_error(f!, c)
end
@noinline _missing_output_error(f!, c::Sector) =
    throw(SpaceMismatch(lazy"output of `$f!` has no block for sector $c, in which the input has a block"))

# the blocks of `t` and the corresponding blocks of the outputs, collected in a vector per tensor,
# for the batched factorizations
@noinline function _collect_blocks(f!, tblocks, Fblocks...)
    return [b for (_, b) in tblocks],
        map(iter -> [_required_block(f!, iter, c) for (c, _) in tblocks], Fblocks)...
end

for f! in (:qr_compact!, :lq_compact!, :eig_full!, :eigh_full!)
    @eval function MAK.$f!(t::AbstractTensorMap, F, alg::AbstractAlgorithm)
        $(f! in (:eig_full!, :eigh_full!) && :(LinearAlgebra.checksquare(t)))
        @timeit_debug GLOBAL_TIMER $(string(f!)) _factorize_blocks!($f!, alg, blocks(t), map(blocks, F))
        return F
    end
end

# k is the position of Q or P in the output tuple.
for (f!, k) in ((:qr_full!, 1), (:lq_full!, 2), (:left_polar!, 2), (:right_polar!, 1))
    @eval function MAK.$f!(t::AbstractTensorMap, F, alg::AbstractAlgorithm)
        @timeit_debug GLOBAL_TIMER $(string(f!)) _factorize_blocks!($f!, alg, blocks(t), map(blocks, F), Val($k))
        return F
    end
end

# these have batched versions, use them if the driver supports it
# which blocks are worth batching, and how to pack them, is decided by MatrixAlgebraKit
for (f!, bf!) in ((:svd_compact!, :batched_svd_compact!), (:svd_full!, :batched_svd_full!))
    @eval function MAK.$f!(t::AbstractTensorMap, F, alg::AbstractAlgorithm)
        @timeit_debug GLOBAL_TIMER $(string(f!)) begin
            driver = get(alg.kwargs, :driver, MAK.DefaultDriver())
            # no `return` inside `@timeit_debug`: it lowers to `try/finally`, and multiple
            # returns through the `finally` make inference add a spurious `Nothing`
            if MAK.supports_ragged_batch(MAK.$f!, alg, driver, storagetype(t))
                As, Us, Ss, Vᴴs = _collect_blocks($f!, blocks(t), map(blocks, F)...)
                isempty(As) ||
                    @timeit_debug GLOBAL_TIMER "batched: MatrixAlgebraKit" MAK.$bf!(As, (Us, Ss, Vᴴs), alg)
                _missing_blocks!($f!, blocks(t), map(blocks, F))
            else
                _factorize_blocks!($f!, alg, blocks(t), map(blocks, F))
            end
        end
        return F
    end
end

# Handle these separately because single output instead of tuple
for f! in (:qr_null!, :lq_null!)
    @eval function MAK.$f!(t::AbstractTensorMap, N, alg::AbstractAlgorithm)
        @timeit_debug GLOBAL_TIMER $(string(f!)) _factorize_null_blocks!($f!, alg, blocks(t), blocks(N))
        return N
    end
end
for f! in (:eig_vals!, :eigh_vals!)
    @eval function MAK.$f!(t::AbstractTensorMap, N, alg::AbstractAlgorithm)
        LinearAlgebra.checksquare(t)
        @timeit_debug GLOBAL_TIMER $(string(f!)) _factorize_blocks!($f!, alg, blocks(t), blocks(N))
        return N
    end
end
# these map a tensor to a tensor in the same space
for f! in (:project_hermitian!, :project_antihermitian!, :project_isometric!, :exponential!)
    @eval function MAK.$f!(t::AbstractTensorMap, N, alg::AbstractAlgorithm)
        $(f! !== :project_isometric! && :(LinearAlgebra.checksquare(t)))
        _check_samespace($f!, t, N)
        @timeit_debug GLOBAL_TIMER $(string(f!)) _factorize_blocks!($f!, alg, blocks(t), blocks(N))
        return N
    end
end
function _check_samespace(f!, t, N)
    space(N) == space(t) ||
        throw(SpaceMismatch(lazy"output of `$f!` has space $(space(N)) instead of the space $(space(t)) of the input"))
    return nothing
end

# Handle these separately because single output instead of tuple AND batching is supported
for (f!, bf!) in ((:svd_vals!, :batched_svd_vals!),)
    @eval function MAK.$f!(t::AbstractTensorMap, S, alg::AbstractAlgorithm)
        @timeit_debug GLOBAL_TIMER $(string(f!)) begin
            driver = get(alg.kwargs, :driver, MAK.DefaultDriver())
            if MAK.supports_ragged_batch(MAK.$f!, alg, driver, storagetype(t))
                As, Ss = _collect_blocks($f!, blocks(t), blocks(S))
                isempty(As) ||
                    @timeit_debug GLOBAL_TIMER "batched: MatrixAlgebraKit" MAK.$bf!(As, Ss, alg)
            else
                _factorize_blocks!($f!, alg, blocks(t), blocks(S))
            end
        end
        return S
    end
end

# Exponential with Tuple
function MAK.exponential!((τ, t)::Tuple{E, T}, N, alg::AbstractAlgorithm) where {E <: Number, T <: AbstractTensorMap}
    LinearAlgebra.checksquare(t)
    _check_samespace(exponential!, t, N)
    expτ! = (tblock, Nblock, alg) -> exponential!((τ, tblock), Nblock, alg)
    @timeit_debug GLOBAL_TIMER "exponential!" _factorize_blocks!(expτ!, alg, blocks(t), blocks(N))
    return N
end


MAK.zero!(t::AbstractTensorMap) = zerovector!(t)

# Default algorithm
# -----------------
for f in [
        :lq_full, :lq_compact, :lq_null,
        :qr_full, :qr_compact, :qr_null,
        :eig_full, :eig_vals, :eig_trunc, :eig_trunc_no_error,
        :eigh_full, :eigh_vals, :eigh_trunc, :eigh_trunc_no_error,
        :svd_full, :svd_compact, :svd_trunc, :svd_trunc_no_error, :svd_vals,
        :left_polar, :right_polar,
        :left_orth, :right_orth, :left_null, :right_null,
        :project_hermitian, :project_antihermitian, :project_isometric,
        :exponential,
    ]
    f! = Symbol(f, :!)
    @eval MAK.$f!(t::AbstractTensorMap, alg::DefaultAlgorithm) =
        MAK.$f!(t, MAK.select_algorithm(MAK.$f!, t, nothing; alg.kwargs...))
    @eval MAK.$f!(t::AbstractTensorMap, out, alg::DefaultAlgorithm) =
        MAK.$f!(t, out, MAK.select_algorithm(MAK.$f!, t, nothing; alg.kwargs...))

    # disambiguate
    @eval MAK.$f!(t::AdjointTensorMap, alg::DefaultAlgorithm) =
        MAK.$f!(t, MAK.select_algorithm(MAK.$f!, t, nothing; alg.kwargs...))
    @eval MAK.$f!(t::AdjointTensorMap, out, alg::DefaultAlgorithm) =
        MAK.$f!(t, out, MAK.select_algorithm(MAK.$f!, t, nothing; alg.kwargs...))

    @eval MAK.$f!(t::DiagonalTensorMap, alg::DefaultAlgorithm) =
        MAK.$f!(t, MAK.select_algorithm(MAK.$f!, t, nothing; alg.kwargs...))
    @eval MAK.$f!(t::DiagonalTensorMap, out, alg::DefaultAlgorithm) =
        MAK.$f!(t, out, MAK.select_algorithm(MAK.$f!, t, nothing; alg.kwargs...))
end

# resolve `DefaultAlgorithm` for the tuple form at the tensor level, mirroring the loop below
MAK.exponential!((τ, t)::Tuple{E, T}, alg::DefaultAlgorithm) where {E <: Number, T <: AbstractTensorMap} =
    MAK.exponential!((τ, t), MAK.select_algorithm(exponential!, t, nothing; alg.kwargs...))
MAK.exponential!((τ, t)::Tuple{E, T}, out, alg::DefaultAlgorithm) where {E <: Number, T <: AbstractTensorMap} =
    MAK.exponential!((τ, t), out, MAK.select_algorithm(exponential!, t, nothing; alg.kwargs...))


# Singular value decomposition
# ----------------------------
function MAK.initialize_output(::typeof(svd_full!), t::AbstractTensorMap, ::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_cod = fuse(codomain(t))
        V_dom = fuse(domain(t))
        U = similar(t, codomain(t) ← V_cod)
        S = similar(t, real(scalartype(t)), V_cod ← V_dom)
        Vᴴ = similar(t, V_dom ← domain(t))
        return U, S, Vᴴ
    end
end

function MAK.initialize_output(::typeof(svd_compact!), t::AbstractTensorMap, ::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_cod = V_dom = infimum(fuse(codomain(t)), fuse(domain(t)))
        U = similar(t, codomain(t) ← V_cod)
        S = similar_diagonal(t, real(scalartype(t)), V_cod)
        Vᴴ = similar(t, V_dom ← domain(t))
        return U, S, Vᴴ
    end
end

function MAK.initialize_output(::typeof(svd_vals!), t::AbstractTensorMap, alg::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_cod = infimum(fuse(codomain(t)), fuse(domain(t)))
        T = real(scalartype(t))
        A = similarstoragetype(t, T)
        return SectorVector{T, sectortype(t), A}(undef, V_cod)
    end
end

# Eigenvalue decomposition
# ------------------------
function MAK.initialize_output(::typeof(eigh_full!), t::AbstractTensorMap, ::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_D = fuse(domain(t))
        D = similar_diagonal(t, real(scalartype(t)), V_D)
        V = similar(t, codomain(t) ← V_D)
        return D, V
    end
end

function MAK.initialize_output(::typeof(eig_full!), t::AbstractTensorMap, ::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_D = fuse(domain(t))
        Tc = complex(scalartype(t))
        D = similar_diagonal(t, Tc, V_D)
        V = similar(t, Tc, codomain(t) ← V_D)
        return D, V
    end
end

function MAK.initialize_output(::typeof(eigh_vals!), t::AbstractTensorMap, alg::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_D = fuse(domain(t))
        T = real(scalartype(t))
        A = similarstoragetype(t, T)
        return SectorVector{T, sectortype(t), A}(undef, V_D)
    end
end

function MAK.initialize_output(::typeof(eig_vals!), t::AbstractTensorMap, alg::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_D = fuse(domain(t))
        Tc = complex(scalartype(t))
        A = similarstoragetype(t, Tc)
        return SectorVector{Tc, sectortype(t), A}(undef, V_D)
    end
end

# QR decomposition
# ----------------
function MAK.initialize_output(::typeof(qr_full!), t::AbstractTensorMap, ::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_Q = fuse(codomain(t))
        Q = similar(t, codomain(t) ← V_Q)
        R = similar(t, V_Q ← domain(t))
        return Q, R
    end
end

function MAK.initialize_output(::typeof(qr_compact!), t::AbstractTensorMap, ::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
        Q = similar(t, codomain(t) ← V_Q)
        R = similar(t, V_Q ← domain(t))
        return Q, R
    end
end

function MAK.initialize_output(::typeof(qr_null!), t::AbstractTensorMap, ::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
        V_N = ⊖(fuse(codomain(t)), V_Q)
        N = similar(t, codomain(t) ← V_N)
        return N
    end
end

# LQ decomposition
# ----------------
function MAK.initialize_output(::typeof(lq_full!), t::AbstractTensorMap, ::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_Q = fuse(domain(t))
        L = similar(t, codomain(t) ← V_Q)
        Q = similar(t, V_Q ← domain(t))
        return L, Q
    end
end

function MAK.initialize_output(::typeof(lq_compact!), t::AbstractTensorMap, ::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
        L = similar(t, codomain(t) ← V_Q)
        Q = similar(t, V_Q ← domain(t))
        return L, Q
    end
end

function MAK.initialize_output(::typeof(lq_null!), t::AbstractTensorMap, ::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
        V_N = ⊖(fuse(domain(t)), V_Q)
        N = similar(t, V_N ← domain(t))
        return N
    end
end

# Polar decomposition
# -------------------
function MAK.initialize_output(::typeof(left_polar!), t::AbstractTensorMap, ::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        W = similar(t, space(t))
        P = similar(t, domain(t) ← domain(t))
        return W, P
    end
end

function MAK.initialize_output(::typeof(right_polar!), t::AbstractTensorMap, ::AbstractAlgorithm)
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" begin
        P = similar(t, codomain(t) ← codomain(t))
        Wᴴ = similar(t, space(t))
        return P, Wᴴ
    end
end

# Projections
# -----------
MAK.initialize_output(::typeof(project_hermitian!), tsrc::AbstractTensorMap, ::AbstractAlgorithm) =
    tsrc
MAK.initialize_output(::typeof(project_antihermitian!), tsrc::AbstractTensorMap, ::AbstractAlgorithm) =
    tsrc
MAK.initialize_output(::typeof(project_isometric!), tsrc::AbstractTensorMap, ::AbstractAlgorithm) =
    @timeit_debug GLOBAL_TIMER "alloc: initialize_output" similar(tsrc)

# Exponential
# ----------------
MAK.initialize_output(::typeof(exponential!), t::AbstractTensorMap, ::AbstractAlgorithm) = t
MAK.initialize_output(::typeof(exponential!), (τ, t)::Tuple{Number, AbstractTensorMap}, ::AbstractAlgorithm) = t
MAK.initialize_output(::typeof(exponential!), (τ, t)::Tuple{T1, AbstractTensorMap{T2}}, ::AbstractAlgorithm) where {T1 <: Complex, T2 <: Real} = similar(t, complex(eltype(t)))
