using Adapt, CUDA, CUDA.cuRAND, cuTENSOR
using Test, TestExtras
using Random
using TensorKit, Combinatorics
using TensorOperations: TensorOperations as TO
ad = adapt(Array)
const CUDAExt = Base.get_extension(TensorKit, :TensorKitCUDAExt)
@assert !isnothing(CUDAExt)
const CuTensorMap = getglobal(CUDAExt, :CuTensorMap)
const GPUArraysExt = Base.get_extension(TensorKit, :TensorKitGPUArraysExt)

Random.seed!(123456)

spacelist = default_spacelist(fast_tests)

for V in spacelist
    I = sectortype(first(V))
    Istr = TensorKit.type_repr(I)
    println("---------------------------------------")
    println("CUDA Tensors with symmetry: $Istr")
    println("---------------------------------------")
    hasbraiding = BraidingStyle(I) isa HasBraiding
    symmetricbraiding = BraidingStyle(I) isa SymmetricBraiding
    @timedtestset "Tensors with symmetry: $Istr" verbose = true begin
        V1, V2, V3, V4, V5 = V
        @timedtestset "Basic tensor properties" begin
            W = V1 ⊗ V2 ⊗ V3 ⊗ V4 ⊗ V5
            # test default pass-throughs
            for f in (CUDA.zeros, CUDA.ones, cuRAND.rand, cuRAND.randn)
                t = @constinferred f(W)
                @test scalartype(t) == Float64
                @test codomain(t) == W
                @test space(t) == (W ← one(W))
                @test domain(t) == one(W)
                @test typeof(t) == TensorMap{Float64, spacetype(t), 5, 0, CuVector{Float64, CUDA.DeviceMemory}}
            end
            for f in (Base.ones, Base.zeros)
                t = @constinferred f(CuVector{Float64, CUDA.DeviceMemory}, W)
                @test scalartype(t) == Float64
                @test codomain(t) == W
                @test space(t) == (W ← one(W))
                @test domain(t) == one(W)
                @test typeof(t) == TensorMap{Float64, spacetype(t), 5, 0, CuVector{Float64, CUDA.DeviceMemory}}
            end
            for f in (rand, randn)
                t = @constinferred f(CuVector{Float64, CUDA.DeviceMemory}, W)
                @test scalartype(t) == Float64
                @test codomain(t) == W
                @test space(t) == (W ← one(W))
                @test domain(t) == one(W)
                @test typeof(t) == TensorMap{Float64, spacetype(t), 5, 0, CuVector{Float64, CUDA.DeviceMemory}}
            end
            for f! in (cuRAND.rand!, cuRAND.randn!)
                t = @constinferred CUDA.zeros(W)
                f!(t)
                @test scalartype(t) == Float64
                @test codomain(t) == W
                @test space(t) == (W ← one(W))
                @test domain(t) == one(W)
                @test typeof(t) == TensorMap{Float64, spacetype(t), 5, 0, CuVector{Float64, CUDA.DeviceMemory}}
            end
            for T in (Int, Float32, Float64, ComplexF32, ComplexF64)
                t = @constinferred CUDA.zeros(T, W)
                CUDA.@allowscalar begin
                    @test @constinferred(hash(t)) == hash(deepcopy(t))
                end
                @test scalartype(t) == T
                @test norm(t) == 0
                @test codomain(t) == W
                @test space(t) == (W ← one(W))
                @test domain(t) == one(W)
                @test typeof(t) == TensorMap{T, spacetype(t), 5, 0, CuVector{T, CUDA.DeviceMemory}}
                # blocks
                bs = @constinferred blocks(t)
                (c, b1), state = @constinferred Nothing iterate(bs)
                @test c == first(blocksectors(W))
                next = @constinferred Nothing iterate(bs, state)
                b2 = @constinferred block(t, first(blocksectors(t)))
                @test b1 == b2
                @test eltype(bs) === Pair{typeof(c), typeof(b1)}
                @test typeof(b1) === TensorKit.blocktype(t)
                @test typeof(c) === sectortype(t)
            end
        end
        @timedtestset "Conversion to/from host" begin
            W = V1 ⊗ V2 ⊗ V3 ⊗ V4 ⊗ V5
            for T in (Int, Float32, ComplexF64)
                h_t = @constinferred rand(T, W)
                t1 = convert(CuTensorMap{T}, h_t)
                @test collect(t1.data) == h_t.data
                @test space(t1) == space(h_t)
                @test scalartype(t1) == T
                @test codomain(t1) == W
                @test space(t1) == (W ← one(W))
                @test domain(t1) == one(W)
                t2 = CuTensorMap(h_t)
                @test collect(t2.data) == h_t.data
                @test space(t2) == space(h_t)
                @test scalartype(t2) == T
                @test codomain(t2) == W
                @test space(t2) == (W ← one(W))
                @test domain(t2) == one(W)
            end
        end
        @timedtestset "Adapt" begin
            W = V1 ⊗ V2 ⊗ V3 ← (V4 ⊗ V5)'
            for T in (Int, Float32, ComplexF64)
                t = rand(T, W)
                t_gpu = @constinferred adapt(CuArray, t)
                @test storagetype(t_gpu) <: CuArray{T}
                @test scalartype(t_gpu) === scalartype(t)
                @test collect(t_gpu.data) == t.data

                t_cpu = @constinferred adapt(Array, t_gpu)
                @test t_cpu == t
                @test storagetype(t_cpu) <: Array{T}
            end
        end
        @timedtestset "Adapt SectorVector" begin
            for T in (Float32, ComplexF64)
                v = TensorKit.SectorVector{T}(undef, V1)
                rand!(parent(v))
                v_gpu = @constinferred adapt(CuArray, v)
                @test v_gpu isa TensorKit.SectorVector{T, I, <:CuArray{T}}
                @test v_gpu.structure == v.structure
                v_cpu = @constinferred adapt(Array, v_gpu)
                @test v_cpu isa TensorKit.SectorVector{T, I, Vector{T}}
                @test parent(v_cpu) == parent(v)
                t = CUDA.randn(T, V1 ⊗ V2 ⊗ V3 ← (V4 ⊗ V5)')
                s = svd_vals(t)
                s_cpu = adapt(Array, s)
                @test parent(s_cpu) == collect(parent(s))
                @test all(c -> block(s_cpu, c) == collect(block(s, c)), blocksectors(s))
            end
        end
        @timedtestset "Tensor Dict conversion" begin
            W = V1 ⊗ V2 ← (V3 ⊗ V4 ⊗ V5)'
            for T in (Int, Float32, ComplexF64)
                t = @constinferred cuRAND.rand(T, W)
                d = convert(Dict, t)
                @test convert(Dict, adapt(Array, t)) == d
            end
        end
        symmetricbraiding && @timedtestset "Basic linear algebra" begin
            W = V1 ⊗ V2 ← (V3 ⊗ V4 ⊗ V5)'
            for T in (Float32, ComplexF64)
                t = @constinferred cuRAND.rand(T, W)
                @test scalartype(t) == T
                @test space(t) == W
                @test space(t') == W'
                @test dim(t) == dim(space(t))
                @test codomain(t) == codomain(W)
                @test domain(t) == domain(W)
                # blocks for adjoint
                bs = @constinferred blocks(t')
                (c, b1), state = @constinferred Nothing iterate(bs)
                @test c == first(blocksectors(W'))
                next = @constinferred Nothing iterate(bs, state)
                b2 = @constinferred block(t', first(blocksectors(t')))
                @test b1 == b2
                @test eltype(bs) === Pair{typeof(c), typeof(b1)}
                @test typeof(b1) === TensorKit.blocktype(t')
                @test typeof(c) === sectortype(t)
                # linear algebra
                @test isa(@constinferred(norm(t)), real(T))
                @test norm(t)^2 ≈ dot(t, t)
                α = rand(T)
                @test norm(α * t) ≈ abs(α) * norm(t)
                @test norm(t + t, 2) ≈ 2 * norm(t, 2)
                @test norm(t + t, 1) ≈ 2 * norm(t, 1)
                @test norm(t + t, Inf) ≈ 2 * norm(t, Inf)
                p = 3 * rand(Float64)
                @test norm(t + t, p) ≈ 2 * norm(t, p)
                @test norm(t) ≈ norm(t')
                for p in (1, 2, 3 * rand(Float64), Inf)
                    tn = @constinferred normalize(t, p)
                    @test storagetype(tn) == storagetype(t)
                    @test norm(tn, p) ≈ 1
                    @test tn ≈ t / norm(t, p)
                    @test normalize!(copy(t), p) ≈ tn
                    @test normalize(t', p) ≈ tn'
                    ta = copy(t)'
                    @test normalize!(ta, p) === ta
                    @test ta ≈ tn'
                end

                t2 = @constinferred rand!(similar(t))
                β = rand(T)
                #@test @constinferred(dot(β * t2, α * t)) ≈ conj(β) * α * conj(dot(t, t2)) # broken for Irrep[CU₁]
                @test dot(β * t2, α * t) ≈ conj(β) * α * conj(dot(t, t2))
                @test dot(t2, t) ≈ conj(dot(t, t2))
                @test dot(t2, t) ≈ conj(dot(t2', t'))
                @test dot(t2, t) ≈ dot(t', t2')

                i1 = @constinferred(isomorphism(CuVector{T, CUDA.DeviceMemory}, V1 ⊗ V2, V2 ⊗ V1))
                i2 = @constinferred(isomorphism(CuVector{T, CUDA.DeviceMemory}, V2 ⊗ V1, V1 ⊗ V2))
                @test i1 * i2 == @constinferred(id(CuVector{T, CUDA.DeviceMemory}, V1 ⊗ V2))
                @test i2 * i1 == @constinferred(id(CuVector{T, CUDA.DeviceMemory}, V2 ⊗ V1))
                w = @constinferred(isometry(CuVector{T, CUDA.DeviceMemory}, V1 ⊗ (oneunit(V1) ⊕ oneunit(V1)), V1))
                @test dim(w) == 2 * dim(V1 ← V1)
                @test w' * w == id(CuVector{T, CUDA.DeviceMemory}, V1)
                @test w * w' == (w * w')^2
            end
        end
        @timedtestset "Trivial space insertion and removal" begin
            W = V1 ⊗ V2 ← (V3 ⊗ V4 ⊗ V5)'
            for T in (Float32, ComplexF64)
                t = @constinferred cuRAND.rand(T, W)
                t2 = @constinferred insertleftunit(t)
                @test t2 == @constinferred insertrightunit(t)
                @test numind(t2) == numind(t) + 1
                @test space(t2) == insertleftunit(space(t))
                @test scalartype(t2) === T
                @test t.data === t2.data
                @test @constinferred(removeunit(t2, $(numind(t2)))) == t
                t3 = @constinferred insertleftunit(t; copy = true)
                @test t3 == @constinferred insertrightunit(t; copy = true)
                @test t.data !== t3.data
                for (c, b) in blocks(t)
                    @test b == block(t3, c)
                end
                @test @constinferred(removeunit(t3, $(numind(t3)))) == t
                t4 = @constinferred insertrightunit(t, 3; dual = true)
                @test_broken numin(t4) == numin(t) && numout(t4) == numout(t) + 1
                for (c, b) in blocks(t)
                    @test b == block(t4, c)
                end
                @test @constinferred(removeunit(t4, 4)) == t
                t5 = @constinferred insertleftunit(t, 4; dual = true)
                @test numin(t5) == numin(t) + 1 && numout(t5) == numout(t)
                for (c, b) in blocks(t)
                    @test b == block(t5, c)
                end
                @test @constinferred(removeunit(t5, 4)) == t
            end
        end
        if hasfusiontensor(I)
            @timedtestset "Basic linear algebra: test via CPU" begin
                W = V1 ⊗ V2 ⊗ V3 ← (V4 ⊗ V5)'
                for T in (Float32, ComplexF64)
                    t = cuRAND.rand(T, W)
                    t2 = @constinferred cuRAND.rand!(similar(t))
                    α = rand(T)
                    @test norm(t, 2) ≈ norm(adapt(Array, t), 2)
                    @test dot(t2, t) ≈ dot(adapt(Array, t2), adapt(Array, t))
                    @test adapt(Vector{T}, (α * t)) ≈ α * adapt(Vector{T}, t)
                    @test adapt(Vector{T}, (t + t)) ≈ 2 * adapt(Vector{T}, t)
                end
            end
            @timedtestset "Real and imaginary parts" begin
                W = V1 ⊗ V2
                for T in (Float64, ComplexF64, ComplexF32)
                    t = @constinferred cuRAND.randn(T, W, W)

                    tr = @constinferred real(t)
                    @test scalartype(tr) <: Real
                    @test real(adapt(Array, t)) == adapt(Array, tr)
                    @test storagetype(tr) == CuVector{real(T), CUDA.DeviceMemory}

                    ti = @constinferred imag(t)
                    @test scalartype(ti) <: Real
                    @test imag(adapt(Array, t)) == adapt(Array, ti)
                    @test storagetype(ti) == CuVector{real(T), CUDA.DeviceMemory}

                    tc = @inferred complex(t)
                    @test scalartype(tc) <: Complex
                    @test complex(adapt(Array, t)) == adapt(Array, tc)
                    @test storagetype(tc) == CuVector{complex(T), CUDA.DeviceMemory}

                    tc2 = @inferred complex(tr, ti)
                    @test tc2 ≈ tc
                    @test storagetype(tc2) == CuVector{complex(T), CUDA.DeviceMemory}
                end
            end
        end
        @timedtestset "Tensor conversion" begin
            W = V1 ⊗ V2
            t = @constinferred cuRAND.randn(W ← W)
            @test typeof(convert(typeof(t), t')) == typeof(t)
            @test typeof(adapt(Array, t')) == typeof(adapt(Array, t)')
            tc = complex(t)
            @test convert(typeof(tc), t) == tc
            @test typeof(convert(typeof(tc), t)) == typeof(tc)
            @test typeof(convert(typeof(tc), t')) == typeof(tc)
            @test Base.promote_typeof(t, tc) == typeof(tc)
            @test Base.promote_typeof(tc, t) == typeof(tc + t)
        end
        #=@timedtestset "diag/diagm" begin
            W = V1 ⊗ V2 ⊗ V3 ← V4 ⊗ V5
            t = cuRAND.randn(ComplexF64, W)
            d = LinearAlgebra.diag(t)
            # TODO find a way to use CUDA here
            D = LinearAlgebra.diagm(codomain(t), domain(t), d)
            @test LinearAlgebra.isdiag(D)
            @test LinearAlgebra.diag(D) == d
        end=#
        symmetricbraiding && @timedtestset "Permutations: test via inner product invariance" begin
            W = V1 ⊗ V2 ⊗ V3 ⊗ V4 ⊗ V5
            t = cuRAND.rand(ComplexF64, W)
            ht = adapt(Vector{ComplexF64}, t)
            t′ = cuRAND.randn!(similar(t))
            ht′ = adapt(Vector{ComplexF64}, t′)
            dot_htt′ = dot(ht′, ht)
            dot_tt′ = dot(t′, t)
            @test dot_tt′ ≈ dot_htt′
            norm_t = norm(t)
            for k in 0:5
                for p in permutations(1:5)
                    p1 = ntuple(n -> p[n], k)
                    p2 = ntuple(n -> p[k + n], 5 - k)
                    t2 = @constinferred permute(t, (p1, p2))
                    t2′ = permute(t′, (p1, p2))
                    @test norm(t2) ≈ norm_t
                    @test dot(t2′, t2) ≈ dot_tt′
                    @test dot(transpose(t2′), transpose(t2)) ≈ dot_tt′
                end
                t3 = @constinferred repartition(t, $k)
                t3 = repartition(t, k)
                @test norm(t3) ≈ norm(t)
                t3′ = @constinferred repartition!(similar(t3), t′)
                @test norm(t3′) ≈ norm(t′)
                @test dot(t′, t) ≈ dot(t3′, t3)
            end
        end
        symmetricbraiding && @timedtestset "Permutations: test via CPU" begin
            W = V1 ⊗ V2 ⊗ V3 ⊗ V4 ⊗ V5
            t = cuRAND.rand(ComplexF64, W)
            for k in 0:5
                for p in permutations(1:5)
                    p1 = ntuple(n -> p[n], k)
                    p2 = ntuple(n -> p[k + n], 5 - k)
                    dt2 = permute(t, (p1, p2))
                    ht2 = permute(adapt(Array, t), (p1, p2))
                    @test ht2 ≈ adapt(Array, dt2)
                end
                dt3 = repartition(t, k)
                ht3 = repartition(adapt(Array, t), k)
                @test ht3 ≈ adapt(Array, dt3)
            end
        end
        hasbraiding && @timedtestset "Twists: test via CPU" begin
            t = cuRAND.rand(ComplexF64, V1 ⊗ V2 ⊗ V3 ← (V4 ⊗ V5)')
            ht = adapt(Array, t)
            for inds in (1, (2, 4), [1, 3, 5]), inv in (false, true)
                ref = twist(ht, inds; inv)
                @test adapt(Array, twist(t, inds; inv)) ≈ ref
                @test adapt(Array, twist!(copy(t), inds; inv)) ≈ ref
                # adjoint operands
                @test adapt(Array, twist(t', inds; inv)) ≈ twist(copy(ht'), inds; inv)
                t2 = copy(t)
                twist!(t2', inds; inv)
                @test adapt(Array, t2)' ≈ twist(copy(ht'), inds; inv)
            end
            @test twist(twist(t, 2), 2; inv = true) ≈ t
            twistmask = (true, false, true, false, true)
            if !TensorKit.has_shared_twist(t, twistmask)
                p = (codomainind(t), domainind(t))
                twister = TensorKit.treetwister(storagetype(t), space(t), space(t), p, false, twistmask, false)
                @test twister isa getglobal(GPUArraysExt, :DeviceUniqueTreeTransformer)
                @test twister === TensorKit.treetwister(storagetype(t), space(t), space(t), p, false, twistmask, false)
            end
        end
        symmetricbraiding && @timedtestset "Full trace: test self-consistency" begin
            t = cuRAND.rand(ComplexF64, V1 ⊗ V2' ⊗ V2 ⊗ V1')
            t2 = permute(t, ((1, 2), (4, 3)))
            s = @constinferred tr(t2)
            @test conj(s) ≈ tr(t2')
            if !isdual(V1)
                t2 = twist!(t2, 1)
            end
            if isdual(V2)
                t2 = twist!(t2, 2)
            end
            ss = tr(t2)
            @tensor s2 = t[a, b, b, a]
            @tensor t3[a, b] := t[a, c, c, b]
            @tensor s3 = t3[a, a]
            @test ss ≈ s2
            @test ss ≈ s3
        end
        symmetricbraiding && @timedtestset "Partial trace: test self-consistency" begin
            t = cuRAND.rand(ComplexF64, V1 ⊗ V2' ⊗ V3 ⊗ V2 ⊗ V1' ⊗ V3')
            @tensor t2[a, b] := t[c, d, b, d, c, a]
            @tensor t4[a, b, c, d] := t[d, e, b, e, c, a]
            @tensor t5[a, b] := t4[a, b, c, c]
            @test t2 ≈ t5
        end
        symmetricbraiding && @timedtestset "Trace: test via conversion" begin
            t = cuRAND.rand(ComplexF64, V1 ⊗ V2' ⊗ V3 ⊗ V2 ⊗ V1' ⊗ V3')
            @tensor t2[a, b] := t[c, d, b, d, c, a]
            @tensor t3[a, b] := ad(t)[c, d, b, d, c, a]
            @test t3 ≈ ad(t2)
        end
        symmetricbraiding && @timedtestset "Trace and contraction" begin
            t1 = cuRAND.rand(ComplexF64, V1 ⊗ V2 ⊗ V3)
            t2 = cuRAND.rand(ComplexF64, V2' ⊗ V4 ⊗ V1')
            t3 = t1 ⊗ t2
            @tensor ta[a, b] := t1[x, y, a] * t2[y, b, x]
            @tensor tb[a, b] := t3[x, y, a, y, b, x]
            @test ta ≈ tb
        end
        if BraidingStyle(I) isa Bosonic && hasfusiontensor(I)
            @timedtestset "Tensor contraction: test via CPU" begin
                dA1 = cuRAND.randn(ComplexF64, V1' * V2', V3')
                dA2 = cuRAND.randn(ComplexF64, V3 * V4, V5)
                drhoL = cuRAND.randn(ComplexF64, V1, V1)
                drhoR = cuRAND.randn(ComplexF64, V5, V5)' # test adjoint tensor
                dH = cuRAND.randn(ComplexF64, V2 * V4, V2 * V4)
                @tensor dHrA12[a, s1, s2, c] := drhoL[a, a'] * conj(dA1[a', t1, b]) *
                    dA2[b, t2, c'] * drhoR[c', c] *
                    dH[s1, s2, t1, t2]
                @tensor hHrA12[a, s1, s2, c] := adapt(Array, drhoL)[a, a'] * conj(adapt(Array, dA1)[a', t1, b]) *
                    adapt(Array, dA2)[b, t2, c'] * adapt(Array, drhoR)[c', c] *
                    adapt(Array, dH)[s1, s2, t1, t2]
                @test adapt(Array, dHrA12) ≈ hHrA12
            end
        end
        hasbraiding && @timedtestset "Index flipping: test flipping inverse" begin
            t = cuRAND.rand(ComplexF64, V1 ⊗ V2 ⊗ V3 ← (V4 ⊗ V5)')
            for i in 1:5
                @test t ≈ flip(flip(t, i), i; inv = true)
                @test t ≈ flip(flip(t, i; inv = true), i)
            end
        end
        symmetricbraiding && @timedtestset "Index flipping: test via explicit flip" begin
            t = cuRAND.rand(ComplexF64, V1 ⊗ V1' ← V1' ⊗ V1)
            F1 = adapt(CuArray{ComplexF64}, unitary(flip(V1), V1))

            @tensor tf[a, b; c, d] := F1[a, a'] * t[a', b; c, d]
            @test flip(t, 1) ≈ tf
            @tensor tf[a, b; c, d] := conj(F1[b, b']) * t[a, b'; c, d]
            @test twist!(flip(t, 2), 2) ≈ tf
            @tensor tf[a, b; c, d] := F1[c, c'] * t[a, b; c', d]
            @test flip(t, 3) ≈ tf
            @tensor tf[a, b; c, d] := conj(F1[d, d']) * t[a, b; c, d']
            @test twist!(flip(t, 4), 4) ≈ tf
        end
        symmetricbraiding && @timedtestset "Index flipping: test via contraction" begin
            t1 = cuRAND.rand(ComplexF64, V1 ⊗ V2 ⊗ V3 ← V4)
            t2 = cuRAND.rand(ComplexF64, V2' ⊗ V5 ← V4' ⊗ V1)
            @tensor ta[a, b] := t1[x, y, a, z] * t2[y, b, z, x]
            @tensor tb[a, b] := flip(t1, 1)[x, y, a, z] * flip(t2, 4)[y, b, z, x]
            @test ta ≈ tb
            @tensor tb[a, b] := flip(t1, (2, 4))[x, y, a, z] * flip(t2, (1, 3))[y, b, z, x]
            @test ta ≈ tb
            @tensor tb[a, b] := flip(t1, (1, 2, 4))[x, y, a, z] * flip(t2, (1, 3, 4))[y, b, z, x]
            @tensor tb[a, b] := flip(t1, (1, 3))[x, y, a, z] * flip(t2, (2, 4))[y, b, z, x]
            @test flip(ta, (1, 2)) ≈ tb
        end
        @timedtestset "Multiplication of isometries: test properties" begin
            W1 = V1 ⊗ V2 ⊗ V3
            W2 = (V4 ⊗ V5)'
            for T in (Float64, ComplexF64)
                t1 = randisometry(CuMatrix{T}, W1, W2)
                t2 = randisometry(CuMatrix{T}, W2 ← W2)
                @test isisometric(t1)
                @test isunitary(t2)
                P = t1 * t1'
                @test P * P ≈ P
            end
        end
        @timedtestset "Multiplication and inverse: test compatibility" begin
            W1 = V1 ⊗ V2 ⊗ V3
            W2 = (V4 ⊗ V5)'
            for T in (Float64, ComplexF64)
                t1 = cuRAND.rand(T, W1, W1)
                t2 = cuRAND.rand(T, W2, W2)
                t = cuRAND.rand(T, W1, W2)
                @test t1 * (t1 \ t) ≈ t
                @test (t / t2) * t2 ≈ t
                @test t1 \ one(t1) ≈ inv(t1)
                @test one(t1) / t1 ≈ pinv(t1)
                @test_throws SpaceMismatch inv(t)
                @test_throws SpaceMismatch t2 \ t
                @test_throws SpaceMismatch t / t1
                tp = pinv(t) * t
                @test tp ≈ tp * tp
            end
        end
        @timedtestset "Multiplication and inverse: test via CPU" begin
            W1 = V1 ⊗ V2 ⊗ V3
            W2 = (V4 ⊗ V5)'
            for T in (Float32, Float64, ComplexF32, ComplexF64)
                t1 = cuRAND.rand(T, W1, W1)
                t2 = cuRAND.rand(T, W2, W2)
                t = cuRAND.rand(T, W1, W2)
                ht1 = adapt(Array, t1)
                ht2 = adapt(Array, t2)
                ht = adapt(Array, t)
                @test adapt(Array, t1 * t) ≈ ht1 * ht
                @test adapt(Array, t1' * t) ≈ ht1' * ht
                @test adapt(Array, t2 * t') ≈ ht2 * ht'
                @test adapt(Array, t2' * t') ≈ ht2' * ht'

                @test adapt(Array, inv(t1)) ≈ inv(ht1)
                @test adapt(Array, pinv(t)) ≈ pinv(ht)

                if T == Float32 || T == ComplexF32
                    continue
                end

                @test adapt(Array, t1 \ t) ≈ ht1 \ ht
                @test adapt(Array, t1' \ t) ≈ ht1' \ ht
                @test adapt(Array, t2 \ t') ≈ ht2 \ ht'
                @test adapt(Array, t2' \ t') ≈ ht2' \ ht'

                @test adapt(Array, t2 / t) ≈ ht2 / ht
                @test adapt(Array, t2' / t) ≈ ht2' / ht
                @test adapt(Array, t1 / t') ≈ ht1 / ht'
                @test adapt(Array, t1' / t') ≈ ht1' / ht'
            end
        end
        symmetricbraiding && @timedtestset "Tensor functions" begin
            W = V1 ⊗ V2
            for T in (Float64, ComplexF64)
                t = project_hermitian!(cuRAND.randn(T, W, W))
                s = dim(W)
                #@test (@constinferred sqrt(t))^2 ≈ t
                #@test adapt(Array, sqrt(t)) ≈ sqrt(adapt(Array, t))

                expt = @constinferred exp(t)
                @test adapt(Array, expt) ≈ exp(adapt(Array, t))

                # log doesn't work on CUDA yet (scalar indexing)
                #@test exp(@constinferred log(project_hermitian!(expt))) ≈ expt
                #@test adapt(Array, log(project_hermitian!(expt))) ≈ log(adapt(Array, expt))

                #=@test (@constinferred cos(t))^2 + (@constinferred sin(t))^2 ≈
                          id(storagetype(t), W)
                    @test (@constinferred tan(t)) ≈ sin(t) / cos(t)
                    @test (@constinferred cot(t)) ≈ cos(t) / sin(t)
                    @test (@constinferred cosh(t))^2 - (@constinferred sinh(t))^2 ≈
                          id(storagetype(t), W)
                    @test (@constinferred tanh(t)) ≈ sinh(t) / cosh(t)
                    @test (@constinferred coth(t)) ≈ cosh(t) / sinh(t)=# # TODO in CUDA

                #=t1 = sin(t)
                    @test sin(@constinferred asin(t1)) ≈ t1
                    t2 = cos(t)
                    @test cos(@constinferred acos(t2)) ≈ t2
                    t3 = sinh(t)
                    @test sinh(@constinferred asinh(t3)) ≈ t3
                    t4 = cosh(t)
                    @test cosh(@constinferred acosh(t4)) ≈ t4
                    t5 = tan(t)
                    @test tan(@constinferred atan(t5)) ≈ t5
                    t6 = cot(t)
                    @test cot(@constinferred acot(t6)) ≈ t6
                    t7 = tanh(t)
                    @test tanh(@constinferred atanh(t7)) ≈ t7
                    t8 = coth(t)
                    @test coth(@constinferred acoth(t8)) ≈ t8=#
                # TODO in CUDA
            end
        end
        # Sylvester not defined for CUDA
        # @timedtestset "Sylvester equation" begin
        #     for T in (Float32, ComplexF64)
        #         tA = cuRAND.rand(T, V1 ⊗ V3, V1 ⊗ V3)
        #         tB = cuRAND.rand(T, V2 ⊗ V4, V2 ⊗ V4)
        #         tA = 3 // 2 * leftorth(tA; alg=Polar())[1]
        #         tB = 1 // 5 * leftorth(tB; alg=Polar())[1]
        #         tC = cuRAND.rand(T, V1 ⊗ V3, V2 ⊗ V4)
        #         t = @constinferred sylvester(tA, tB, tC)
        #         @test codomain(t) == V1 ⊗ V3
        #         @test domain(t) == V2 ⊗ V4
        #         @test norm(tA * t + t * tB + tC) <
        #               (norm(tA) + norm(tB) + norm(tC)) * eps(real(T))^(2 / 3)
        #         if BraidingStyle(I) isa Bosonic && hasfusiontensor(I)
        #             matrix(x) = reshape(convert(Array, x), dim(codomain(x)), dim(domain(x)))
        #             @test matrix(t) ≈ sylvester(matrix(tA), matrix(tB), matrix(tC))
        #         end
        #     end
        # end
        #
        # TODO
        @timedtestset "Tensor product: test via norm preservation" begin
            for T in (ComplexF64,) # Float32 case broken because of cuTENSOR
                t1 = cuRAND.rand(T, V1, V5')
                t2 = cuRAND.rand(T, V2 ⊗ V3, V4')
                t = @constinferred (t1 ⊗ t2)
                @test norm(t) ≈ norm(t1) * norm(t2)
            end
        end
        symmetricbraiding && @timedtestset "Tensor product: test via conversion" begin
            for T in (Float32, ComplexF64)
                t1 = cuRAND.rand(T, V1, V5')
                t2 = cuRAND.rand(T, V2 ⊗ V3, V4')
                d1 = dim(codomain(t1))
                d2 = dim(codomain(t2))
                d3 = dim(domain(t1))
                d4 = dim(domain(t2))
                t = @constinferred (t1 ⊗ t2)
                At = ad(t)
                @test ad(t) ≈ ad(t1) ⊗ ad(t2)
            end
        end
        symmetricbraiding && @timedtestset "Tensor product: test via tensor contraction" begin
            for T in (Float32, ComplexF64)
                t1 = cuRAND.rand(T, V1, V5')
                t2 = cuRAND.rand(T, V2 ⊗ V3, V4')
                t = @constinferred (t1 ⊗ t2)
                @tensor t′[1 2 3; 4 5] := t1[1; 4] * t2[2 3; 5]
                @test t ≈ t′
            end
        end
    end
    TensorKit.empty_globalcaches!()
end

@timedtestset "Deligne tensor product: test via conversion" begin
    using .TestSetup: Vtr, VRepℤ₂, VRepSU₂, VRepA4
    @testset for Vlist1 in (Vtr, VRepSU₂), Vlist2 in (VRepℤ₂, VRepA4)
        V1, V2, V3, V4, V5 = Vlist1
        W1, W2, W3, W4, W5 = Vlist2
        for T in (Float32, ComplexF64)
            t1 = CUDA.rand(T, V2 ⊗ V3, (V4 ⊗ V5)')
            t2 = CUDA.rand(T, W2, (W3 ⊗ W4)')
            t = @constinferred (t1 ⊠ t2)
            d1 = dim(codomain(t1))
            d2 = dim(codomain(t2))
            d3 = dim(domain(t1))
            d4 = dim(domain(t2))
            At = convert(Array, adapt(Vector{T}, t))
            @test reshape(At, (d1, d2, d3, d4)) ≈
                reshape(convert(Array, adapt(Vector{T}, t1)), (d1, 1, d3, 1)) .*
                reshape(convert(Array, adapt(Vector{T}, t2)), (1, d2, 1, d4))
        end
    end
end

@timedtestset "DiagonalTensorMap index manipulations with domain $V: test via CPU" for V in (
        (ℂ^4)',
        Vect[Z2Irrep](0 => 2, 1 => 3),
        Vect[U1Irrep](0 => 2, 1 => 2, -1 => 1),
        Vect[FermionParity](0 => 2, 1 => 3),
        Vect[SU2Irrep](0 => 2, 1 => 1)',
    )
    function test_tensoradd(dst, d, p, conjd, α, β)
        cpu = TO.tensoradd!(adapt(Array, dst), adapt(Array, d), p, conjd, α, β, TO.DefaultBackend(), TO.DefaultAllocator())
        gpu = TO.tensoradd!(copy(dst), d, p, conjd, α, β, TO.DefaultBackend(), TO.DefaultAllocator())
        @test gpu isa typeof(dst)
        @test adapt(Array, gpu) ≈ cpu
        return nothing
    end
    diagonal(T, W) = DiagonalTensorMap(CuVector{T}(rand(T, reduceddim(W))), W)

    @testset "eltype $T" for T in (Float64, ComplexF64)
        d = diagonal(T, V)
        dcpu = adapt(Array, d)
        scalars = ((TensorKit.One(), TensorKit.Zero()), (T(2), T(3)))

        for p in (1, 2, 3 * rand(Float64), Inf)
            dn = @constinferred normalize(d, p)
            @test dn isa typeof(d)
            @test adapt(Array, dn) ≈ normalize(dcpu, p)
            @test adapt(Array, normalize!(copy(d), p)) ≈ normalize(dcpu, p)
        end

        for p in (((), (1, 2)), ((1, 2), ()), ((2, 1), ()), ((), (2, 1)), ((1,), (2,)), ((2,), (1,))), conjd in (false, true)
            W = TO.tensoradd_structure(dcpu, p, conjd)
            dst = adapt(CuVector{T}, randn(T, W))
            for (α, β) in scalars
                test_tensoradd(dst, d, p, conjd, α, β)
            end
        end
        for p in (((1,), (2,)), ((2,), (1,))), conjd in (false, true)
            W = domain(TO.tensoradd_structure(dcpu, p, conjd))[1]
            for (α, β) in scalars
                test_tensoradd(diagonal(T, W), d, p, conjd, α, β)
            end
        end
        for p in (((), (1, 2)), ((1, 2), ()), ((2, 1), ()), ((2,), (1,)))
            @test adapt(Array, permute(d, p)) ≈ permute(dcpu, p)
            @test adapt(Array, permute(d', p)) ≈ permute(dcpu', p)
        end
        for k in (0, 2)
            @test adapt(Array, repartition(d, k)) ≈ repartition(dcpu, k)
            @test adapt(Array, repartition(d', k)) ≈ repartition(dcpu', k)
        end
        for levels in ((1, 2), (2, 1))
            @test adapt(Array, braid(d, ((1, 2), ()), levels)) ≈ braid(dcpu, ((1, 2), ()), levels)
        end
        for inds in ((1,), (2,), (1, 2)), inv in (false, true)
            ref = twist(dcpu, inds; inv)
            @test twist(d, inds; inv) isa typeof(d)
            @test adapt(Array, twist(d, inds; inv)) ≈ ref
            @test adapt(Array, twist(d', inds; inv)) ≈ twist(dcpu', inds; inv)
            @test adapt(Array, twist!(copy(d), inds; inv)) ≈ ref
            dst = adapt(CuVector{T}, randn(T, space(dcpu)))
            @test adapt(Array, twist!(copy(dst), d, inds, T(2), T(3); inv)) ≈ 3 * adapt(Array, dst) + 2 * ref
            ddst = diagonal(T, V)
            @test adapt(Array, twist!(copy(ddst), d, inds, T(2), T(3); inv)) ≈ 3 * adapt(Array, ddst) + 2 * ref
        end
    end

    @testset "real source, complex destination" begin
        d = diagonal(Float64, V)
        p = ((1,), (2,))
        W = domain(TO.tensoradd_structure(adapt(Array, d), p, true))[1]
        test_tensoradd(diagonal(ComplexF64, W), d, p, true, TensorKit.One(), TensorKit.Zero())
        test_tensoradd(diagonal(ComplexF64, W), d, p, true, ComplexF64(2), ComplexF64(3))
    end

    @testset "contractions" begin
        d = diagonal(Float64, V)
        t = adapt(CuVector{ComplexF64}, randn(ComplexF64, V ⊗ V ← V))
        s = adapt(CuVector{Float64}, randn(Float64, V ← V))
        dcpu, tcpu, scpu = adapt(Array, d), adapt(Array, t), adapt(Array, s)

        @tensor gpu[-1 -2; -3] := t[-1 -2; 1] * d[1; -3]
        @tensor cpu[-1 -2; -3] := tcpu[-1 -2; 1] * dcpu[1; -3]
        @test adapt(Array, gpu) ≈ cpu

        @tensor gpu[-1 -2; -3] := d[-1; 1] * t[1 -2; -3]
        @tensor cpu[-1 -2; -3] := dcpu[-1; 1] * tcpu[1 -2; -3]
        @test adapt(Array, gpu) ≈ cpu

        @test (@tensor s[1; 2] * d[2; 1]) ≈ (@tensor scpu[1; 2] * dcpu[2; 1])
    end
end

@timedtestset "Contraction outside `@tensor` rewinds a CUDA buffer" begin
    using .TestSetup: VRepU₁, VfRepSU₂
    for V in (VRepU₁, VfRepSU₂)
        V1, V2, V3, V4 = V
        A = cuRAND.randn(Float64, V1 ⊗ V2 ⊗ V3)
        B = cuRAND.randn(Float64, V3' ⊗ V2' ⊗ V4)
        @tensor Cref[d; a] := A[a b c] * B[c b d]
        buffer = TO.CUDABufferAllocator()
        C = TO.tensorcontract(
            A, ((1,), (2, 3)), false, B, ((2, 1), (3,)), false, ((2,), (1,)), true,
            TO.DefaultBackend(), buffer
        )
        @test isempty(buffer)
        @test C ≈ Cref
        @test buffer.max_offset > 0
    end
end

@testset "Scaled contraction overwrites a permuted CUDA destination" begin
    V = U1Space(-1 => 1, 0 => 2, 1 => 1)
    p = ((1, 2), (3, 4))
    q = ((1, 3), (2, 4))
    # Exercise both the unique and generic fusion kernels.
    for (S, TA, T, TC) in (
            (V, Float64, Float64, Float64), (V, ComplexF64, ComplexF64, ComplexF64),
            (V, Float32, Float64, Float64), (V, Float32, Float64, Float32),
            (SU2Space(0 => 1, 1 // 2 => 1), Float64, Float64, Float64),
        )
        W = S ⊗ S
        A, B = randn(TA, W ← W), randn(T, W ← W)
        expected = 2 * permute(A * B, q)
        dA, dB = adapt(CuArray, A), adapt(CuArray, B)
        C = similar(dA, TC, space(expected))
        # Exercise the permutation kernels independently of the contraction.
        fill!(C.data, TC(NaN))
        permute!(C, dA, q, T(2), -zero(T))
        @test adapt(Array, C) ≈ 2 * permute(A, q)
        permute!(C, dA, q, T(2), T(0.5))
        @test adapt(Array, C) ≈ 3 * permute(A, q)

        fill!(C.data, TC(NaN))
        α = T(2)
        @tensor C[i k; j l] = α * dA[i j; a b] * dB[a b; k l]
        @test adapt(Array, C) ≈ expected

        for β in (zero(T), -zero(T))
            fill!(C.data, TC(NaN))
            TO.tensorcontract!(C, dA, p, false, dB, p, false, q, T(2), β)
            @test adapt(Array, C) ≈ expected
        end

        # A zero product coefficient must discard NaNs in the inputs as well.
        fill!(dA.data, TA(NaN))
        fill!(C.data, TC(NaN))
        TO.tensorcontract!(C, dA, p, false, dB, p, false, q, zero(T), zero(T))
        @test iszero(adapt(Array, C))
    end
end
