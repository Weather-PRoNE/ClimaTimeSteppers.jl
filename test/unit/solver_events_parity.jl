#=
No-observer parity: the state after two ARS343 steps (limited, explicit and
implicit tendencies; two Newton iterations) is bitwise equal to a baseline
recorded before the per-stage tendency events existed. The stored values are
the bit patterns of `state_vector`, printed by this file's problem on the
unmodified stage loop, in both precisions.
=#
using ClimaTimeSteppers, LinearAlgebra, Test
import ClimaTimeSteppers as CTS
import ClimaTimeSteppers: ODEProblem, ODEFunction

function parity_prob(::Type{FT}) where {FT}
    g = FT(0.4358665215084590)
    ODEProblem(
        ClimaODEFunction(;
            T_exp! = (du, u, p, t) -> (du .= 1 .+ t ./ 8),
            T_lim! = (du, u, p, t) -> (du .= .-u ./ 4),
            lim! = (U, p, t, u_ref) -> (U .= min.(U, u_ref .+ 1)),
            T_imp! = ODEFunction(
                (du, u, p, t) -> (du .= u ./ (2g));
                jac_prototype = zeros(FT, 2, 2),
                Wfact = (W, u, p, dtγ, t) -> (W .= (dtγ / (2g) - 1) .* I(2)),
            ),
        ),
        FT[1 // 3, -2 // 7],
        (zero(FT), FT(10)),
        nothing,
    )
end
function state_vector(::Type{FT}; kwargs...) where {FT}
    alg = IMEXAlgorithm(ARS343(), NewtonsMethod(; max_iters = 2))
    integrator = CTS.init(parity_prob(FT), alg; dt = FT(1 // 2), kwargs...)
    CTS.step!(integrator)
    CTS.step!(integrator)
    c = integrator.cache
    return vcat(
        integrator.u, integrator.t, c.U, c.temp,
        parent(c.T_exp)..., parent(c.T_lim)..., parent(c.T_imp)...,
    )
end

const BASELINE = Dict(
    Float32 => UInt32[
        0x401fb3bc,
        0x3f7d0043,
        0x3f800000,
        0x401d1812,
        0x3f7754da,
        0x3f718a6a,
        0x3e038412,
        0x3f880000,
        0x3f880000,
        0x3f8b7ca8,
        0x3f8b7ca8,
        0x3f8dbe54,
        0x3f8dbe54,
        0x3f900000,
        0x3f900000,
        0xbe94cdce,
        0xbd495c67,
        0xbee31d30,
        0xbe0e8021,
        0xbf1136f1,
        0xbe59c5d8,
        0xbf1d1812,
        0xbe7754da,
        0x4002440c,
        0x3f2377d1,
        0x402694dd,
        0x3f79d0e3,
        0x40343578,
        0x3f8ddca6,
    ],
    Float64 => UInt64[
        0x4003f67745fdd960,
        0x3fefa00878ca60a0,
        0x3ff0000000000000,
        0x4003a302113580ec,
        0x3feeea9b5aac8a38,
        0x3fee314d06587720,
        0x3fc070824001f927,
        0x3ff1000000000000,
        0x3ff1000000000000,
        0x3ff16f94f2c74cd4,
        0x3ff16f94f2c74cd4,
        0x3ff1b7ca7963a66a,
        0x3ff1b7ca7963a66a,
        0x3ff2000000000000,
        0x3ff2000000000000,
        0xbfd299b99dc019b5,
        0xbfa92b8cdf00be72,
        0xbfdc63a5e767dcba,
        0xbfc1d00427f17982,
        0xbfe226de0bdf097e,
        0xbfcb38bb1a6b41e0,
        0xbfe3a302113580ec,
        0xbfceea9b5aac8a38,
        0x400048816bf6acb9,
        0x3fe46efa54073204,
        0x4004d29bb79aff6b,
        0x3fef3a1c76cc1a42,
        0x400686aed5bbddfa,
        0x3ff1bb94ee8faa46,
    ],
)

@testset "two steps without an observer match the baseline bitwise ($FT)" for FT in
                                                                              (
    Float32,
    Float64,
)
    UT = FT === Float32 ? UInt32 : UInt64
    for kwargs in ((;), (; solver_observer = nothing))
        v = state_vector(FT; kwargs...)
        @test length(v) == 29
        @test collect(reinterpret(UT, v)) == BASELINE[FT]
    end
    # An observer adds events, not arithmetic.
    v = state_vector(FT; solver_observer = Returns(nothing))
    @test collect(reinterpret(UT, v)) == BASELINE[FT]
end
