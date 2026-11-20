#=
Per-stage tendency events in the IMEX ARK stage loop. Each executed call of the
fused explicit/limited tendency hook `T_exp_T_lim!` is bracketed by one
`Operation` pair (`site = :stage_tendency`, `role = :tendency_evaluation`) on
every stage that evaluates it, stage 1 included; an evaluation the tableau
guards out emits nothing.

ARS343 (src/solvers/imex_tableaus.jl): `b_exp[1] = 0` but `a_exp[2:4, 1] ≠ 0`,
so stage 1 evaluates the explicit tendency that later stages use. Every stage
evaluates it once: 4 hook calls, 4 entries and 4 exits per step.
=#
using ClimaTimeSteppers, LinearAlgebra, StaticArrays, Test
import ClimaTimeSteppers as CTS
import ClimaTimeSteppers: ODEProblem, ODEFunction

const γ = 0.4358665215084590

is_tendency(e) = e isa Operation && e.site === :stage_tendency
event_tag(e) = e isa Operation ? (e.site, e.phase) : nameof(typeof(e))

# Appends `(phase, step, stage, ids...)` for tendency events and
# `(tag, step, stage)` for every other event to a trace shared with the hook.
struct TraceObserver
    trace::Vector{Any}
end
function (o::TraceObserver)(e)
    c = e.ctx
    if is_tendency(e)
        ids = (objectid(e.state), objectid(e.extra[1]), objectid(e.extra[2]))
        push!(o.trace, (e.phase, c.step, c.stage, ids...))
        @assert e.role === :tendency_evaluation
    else
        push!(o.trace, (event_tag(e), c.step, c.stage))
    end
    return nothing
end
phases(trace) = [r[1] for r in trace if r[1] in (:entry, :hook, :exit)]
tendency_rows(trace, phase) = [(r[2], r[3]) for r in trace if r[1] === phase]

# ARS343 problem du/dt = 1 + u / (2γ); the explicit part is a fused hook that
# appends `(:hook, ids...)` to `trace` on every call.
function fused_prob(::Type{FT}, trace) where {FT}
    g = FT(γ)
    ODEProblem(
        ClimaODEFunction(;
            T_exp_T_lim! = (du_exp, du_lim, u, p, t) -> begin
                push!(trace, (:hook, objectid(u), objectid(du_exp), objectid(du_lim)))
                du_exp .= 1
                du_lim .= 0
            end,
            T_imp! = ODEFunction(
                (du, u, p, t) -> (du .= u ./ (2g));
                jac_prototype = zeros(FT, 1, 1),
                Wfact = (W, u, p, dtγ, t) -> (W .= dtγ / (2g) - 1),
            ),
        ),
        FT[0], (zero(FT), FT(10)), nothing,
    )
end
ars343() = IMEXAlgorithm(ARS343(), NewtonsMethod(; max_iters = 1))

function two_steps(prob, alg; kwargs...)
    integrator = CTS.init(prob, alg; dt = one(eltype(prob.u0)), kwargs...)
    CTS.step!(integrator)
    CTS.step!(integrator)
    return integrator
end

@testset "one tendency pair per ARS343 stage, stage 1 included ($FT)" for FT in
                                                                          (Float32, Float64)
    tab = CTS.IMEXTableau(ARS343())
    @test iszero(tab.b_exp.coeffs[1]) && !iszero(tab.a_exp.coeffs[2, 1])

    trace = Any[]
    integrator = two_steps(fused_prob(FT, trace), ars343(); solver_observer = TraceObserver(trace))
    @test count(r -> r[1] === :hook, trace) == 8
    @test count(r -> r[1] === :entry, trace) == 8
    @test count(r -> r[1] === :exit, trace) == 8
    @test phases(trace) == repeat([:entry, :hook, :exit], 8)
    stages = [(n, i) for n in 1:2 for i in 1:4]
    @test tendency_rows(trace, :entry) == stages
    @test tendency_rows(trace, :exit) == stages
    # Entry and exit carry the arrays the hook was called with (U, T_exp[i], T_lim[i]).
    rows = filter(r -> r[1] in (:entry, :hook, :exit), trace)
    for k in 1:3:length(rows)
        entry, hook, exit = rows[k], rows[k + 1], rows[k + 2]
        @test entry[4:6] == hook[2:4] == exit[4:6]
    end
    c = integrator.cache
    @test rows[end][4:6] == objectid.((c.U, c.T_exp[4], c.T_lim[4]))

    # The hook runs as often without an observer.
    silent = Any[]
    two_steps(fused_prob(FT, silent), ars343())
    @test count(r -> r[1] === :hook, silent) == 8
end

@testset "no tendency pair without a fused hook ($FT)" for FT in (Float32, Float64)
    g = FT(γ)
    prob = ODEProblem(
        ClimaODEFunction(;
            T_imp! = ODEFunction(
                (du, u, p, t) -> (du .= u ./ (2g));
                jac_prototype = zeros(FT, 1, 1),
                Wfact = (W, u, p, dtγ, t) -> (W .= dtγ / (2g) - 1),
            ),
        ),
        FT[1], (zero(FT), FT(10)), nothing,
    )
    trace = Any[]
    observed = two_steps(prob, ars343(); solver_observer = TraceObserver(trace))
    @test !isempty(trace)
    @test isempty(phases(trace))
    @test count(r -> r[1] === :StageBaseline, trace) == 6
    @test observed.u == two_steps(prob, ars343()).u
end

@testset "guarded-out evaluation emits nothing ($FT)" for FT in (Float32, Float64)
    # Heun's method with an inserted stage 2 whose explicit column and weight
    # are zero: stages 1 and 3 evaluate the tendency, stage 2 does not.
    tab = ExplicitTableau(;
        a = @SArray(FT[0 0 0; 1 0 0; 1 0 0]),
        b = @SArray(FT[1 // 2, 0, 1 // 2]),
    )
    hooks = Any[]
    prob = ODEProblem(
        ClimaODEFunction(;
            T_exp! = (du, u, p, t) -> (push!(hooks, objectid(u)); du .= 1 .- u),
        ),
        FT[0], (zero(FT), FT(10)), nothing,
    )
    trace = Any[]
    observed = two_steps(prob, ExplicitAlgorithm(tab); solver_observer = TraceObserver(trace))
    @test length(hooks) == 4
    @test tendency_rows(trace, :entry) == [(1, 1), (1, 3), (2, 1), (2, 3)]
    @test tendency_rows(trace, :exit) == [(1, 1), (1, 3), (2, 1), (2, 3)]
    @test phases(trace) == repeat([:entry, :exit], 4)
    # Stage 2 runs (its stage-construction events are present) without a pair.
    @test any(r -> r[3] == 2 && r[1] == (:stage_dss_pre, :entry), trace)

    empty!(hooks)
    silent = two_steps(prob, ExplicitAlgorithm(tab))
    @test length(hooks) == 4
    @test observed.u == silent.u
end
