"""
Consumer-resource model with cyclic supply, NS species, NR resources.

Vmax and K are drawn from a bivariate log-normal with Vmax-K correlation rho,
encoding the velocity-affinity tradeoff (Michaelis-Menten kinetics).

The joint prior / generating distribution stacks [log Vmax; log K] into a
2·NS·NR vector and uses the block covariance

  Σ = kron([[σ_v²,  ρσ_vσ_k],
            [ρσ_vσ_k, σ_k²]], I(NS·NR))

so each (i,j) pair is drawn from the same bivariate normal while pairs at
different (i,j) are independent.

Coexistence is promoted by cyclic resources with evenly-spaced phases
(storage effect). The spinup check verifies all species survive before
observations are collected.
"""

using DifferentialEquations;
using SciMLSensitivity;
using Turing;
using Distributions;
using LinearAlgebra;
using Printf;
using Random;
using Plots;

include("cr_de.jl");

Random.seed!(42);

# ── User-specified dimensions ──────────────────────────────────────────────────
const NS  = 5;    # number of species  (change freely)
const NR  = 5;     # number of resources (change freely)

# ── Vmax-K prior / generating distribution ─────────────────────────────────────
const RHO     = 0.9;     # Vmax-K correlation  (-1 < ρ < 1)
const MU_V    = log(1.0); # mean of log Vmax
const MU_K    = log(0.4); # mean of log K
const SIGMA_V = 0.30;    # std  of log Vmax
const SIGMA_K = 0.40;    # std  of log K

# 2×2 bivariate covariance block (one per species-resource pair)
const S2 = [SIGMA_V^2              RHO * SIGMA_V * SIGMA_K;
            RHO * SIGMA_V * SIGMA_K  SIGMA_K^2            ];

# Full 2·NS·NR × 2·NS·NR covariance  (kron with I so pairs are independent)
const N_PAIRS    = NS * NR;
const MU_PRIOR   = vcat(fill(MU_V, N_PAIRS), fill(MU_K, N_PAIRS));
const SIGMA_FULL = kron(S2, I(N_PAIRS));

# ── Shared ODE parameters ──────────────────────────────────────────────────────
const D   = 0.20;   # dilution rate  (day⁻¹)
const M   = 0.02;   # mortality rate (day⁻¹)  →  D + M = 0.22
const Y_MAT = fill(1.0, NS, NR);   # yield matrix

# ── Cyclic resource supply ──────────────────────────────────────────────────────
# S_j(t) = S_MEAN + A·(1 + cos(φ_j + 2π·t/ω))
# Evenly-spaced phases → each resource peaks at a distinct time (storage effect)
const S_MEAN = fill(2.0, NR);               # mean supply
const A_AMP  = fill(1.5, NR);               # amplitude  →  supply ∈ [0.5, 5.0]
const OMEGA  = fill(15.0, NR);              # period (days)
const PHI    = [j * 2π / NR for j in 0:NR-1];  # phases: 0, 2π/NR, ..., 2π(NR-1)/NR

# ── Sample true parameters from the generating distribution ────────────────────
theta_true    = rand(MvNormal(MU_PRIOR, SIGMA_FULL));
Vmax_true     = exp.(reshape(theta_true[1:N_PAIRS],         NS, NR));
K_true        = exp.(reshape(theta_true[N_PAIRS+1:end],     NS, NR));

println("── True parameters (Vmax  |  K) ──");
for i in 1:NS
    vstr = join([@sprintf("%.3f", Vmax_true[i, j]) for j in 1:NR], "  ");
    kstr = join([@sprintf("%.3f", K_true[i, j])    for j in 1:NR], "  ");
    @printf("  Species %2d:  Vmax=[%s]  K=[%s]\n", i, vstr, kstr);
end

# ── Assemble ODE parameter tuple ───────────────────────────────────────────────

p_true = (
    ns     = NS,
    nr     = NR,
    D      = D,
    m      = M,
    Y      = Y_MAT,
    K      = K_true,
    Vmax   = Vmax_true,
    S      = S_MEAN,
    cyclic = true,
    A      = A_AMP,
    phi    = PHI,
    omega  = OMEGA,
    trend  = 0.0,
);

# ── Spinup to cyclic attractor ─────────────────────────────────────────────────

x0 = vcat(fill(0.05, NS), fill(2.0, NR));   # small equal biomass; mid-supply resources

prob_spinup = ODEProblem(cr_de!, x0, (0.0, 300.0), p_true);
sol_spinup  = solve(prob_spinup, Tsit5(); abstol=1e-8, reltol=1e-8);
x_att       = sol_spinup[end];

# ── Coexistence check ──────────────────────────────────────────────────────────

b_att = x_att[1:NS];
println("\n── Biomass on attractor ──");
for i in 1:NS
    status = b_att[i] > 1e-3 ? "alive" : "EXTINCT";
    @printf("  Species %2d: %.5f  (%s)\n", i, b_att[i], status);
end

n_extinct = sum(b_att .≤ 1e-3);
if n_extinct > 0
    @warn "$n_extinct species went extinct. Re-run with a different seed or adjust MU_V / MU_K / RHO."
end

# ── Simulate observations ──────────────────────────────────────────────────────

const T_END = 45.0;    # observation window (days)  ≈ 3 oscillation cycles
const DT    = 2.0;     # sampling interval (days)
t_obs = collect(0.0:DT:T_END);

prob_obs = ODEProblem(cr_de!, x_att, (0.0, T_END), p_true);
sol_true = solve(prob_obs, Tsit5(); saveat=t_obs, abstol=1e-8, reltol=1e-8);

const CV_OBS = 0.05;   # coefficient of variation for observations (user-specified)
obs_B = max.(sol_true[1:NS,     :] .* (1.0 .+ CV_OBS .* randn(NS, length(t_obs))), 0.0);
obs_R = max.(sol_true[NS+1:end, :] .* (1.0 .+ CV_OBS .* randn(NR, length(t_obs))), 0.0);

@printf("\nSimulated %d time points × (%d species + %d resources).\n",
        length(t_obs), NS, NR);

#---- FIGURES ---------#
const N_COLS = min(NS, 5);
const N_ROWS = ceil(Int, (NS + NR) / N_COLS);
const PW     = 220;   # panel width  (px)
const PH     = 190;   # panel height (px)

"""
Return shared keyword args for a panel at linear index `idx` in the grid.
Only the bottom row gets an x-axis label.
"""
function panel_kwargs(idx::Int, title::String, ylabel::String)
    last_row = idx > (N_ROWS - 1) * N_COLS;
    return (
        title           = title,
        xlabel          = last_row ? "Time (days)" : "",
        ylabel          = ylabel,
        titlefontsize   = 8,
        guidefontsize   = 7,
        tickfontsize    = 6,
        legend          = false,
        left_margin     = 3Plots.mm,
        bottom_margin   = 3Plots.mm,
    );
end

# ── Figure 1: simulated system and generated data ──────────────────────────────

sim_panels = Vector{Plots.Plot}(undef, NS + NR);

for i in 1:NS
    p = plot(; panel_kwargs(i, "Species $i", "Biomass")...);
    plot!(p,    t_obs, sol_true[i, :];    color=:steelblue, lw=1.5);
    scatter!(p, t_obs, obs_B[i, :];       color=:steelblue, ms=3,
             alpha=0.7, markerstrokewidth=0);
    sim_panels[i] = p;
end

for j in 1:NR
    idx = NS + j;
    p   = plot(; panel_kwargs(idx, "Resource $j", "Conc.")...);
    plot!(p,    t_obs, sol_true[NS+j, :]; color=:coral, lw=1.5);
    scatter!(p, t_obs, obs_R[j, :];       color=:coral, ms=3,
             alpha=0.7, markerstrokewidth=0);
    sim_panels[idx] = p;
end

fig_sim = plot(sim_panels...; layout=(N_ROWS, N_COLS),
               size=(PW * N_COLS, PH * N_ROWS));
savefig(fig_sim, "simulated_data.pdf");
println("\nSaved simulated_data.pdf");






# ── Turing inference model ─────────────────────────────────────────────────────
# Prior:  theta = [log Vmax (NS·NR); log K (NS·NR)] ~ N(MU_PRIOR, SIGMA_FULL)
# This is the same distribution used to generate the true parameters.

p_base   = merge(p_true, (Vmax=fill(1.0, NS, NR), K=fill(1.0, NS, NR)));
prob_base = ODEProblem(cr_de!, x_att, (0.0, T_END), p_base);

@model function cr_inference(obs_B, obs_R, t_obs, prob_base,
                              mu_prior, Sigma_prior, ns, nr)
    theta ~ MvNormal(mu_prior, Sigma_prior);
    cv_b  ~ truncated(Normal(0.0, 0.2); lower=0.0);   # CV for biomass observations
    cv_r  ~ truncated(Normal(0.0, 0.2); lower=0.0);   # CV for resource observations

    n   = ns * nr;
    Vm  = exp.(reshape(theta[1:n],     ns, nr));
    Km  = exp.(reshape(theta[n+1:end], ns, nr));

    p_new = merge(prob_base.p, (Vmax=Vm, K=Km));
    prob  = remake(prob_base; p=p_new);
    sol   = solve(prob, Tsit5(); saveat=t_obs, abstol=1e-6, reltol=1e-6,
                  sensealg=ForwardDiffSensitivity());

    if sol.retcode != ReturnCode.Success || size(sol, 2) != length(t_obs)
        Turing.@addlogprob! -Inf;
        return;
    end

    pred_B = sol[1:ns,     :];
    pred_R = sol[ns+1:end, :];

    # Proportional noise: std = cv * |predicted state|
    for i in 1:ns, k in eachindex(t_obs)
        obs_B[i, k] ~ Normal(pred_B[i, k], cv_b * abs(pred_B[i, k]));
    end
    for j in 1:nr, k in eachindex(t_obs)
        obs_R[j, k] ~ Normal(pred_R[j, k], cv_r * abs(pred_R[j, k]));
    end
end

# ── Sample ─────────────────────────────────────────────────────────────────────

const N_WARMUP = 500;
const N_SAMP   = 1000;

model = cr_inference(obs_B, obs_R, t_obs, prob_base,
                     MU_PRIOR, SIGMA_FULL, NS, NR);

@printf("\nSampling NUTS (%d warmup + %d draws, %d parameters) …\n",
        N_WARMUP, N_SAMP, 2 * N_PAIRS + 2);   # theta (2·N_PAIRS) + cv_b + cv_r
chain = sample(model, NUTS(N_WARMUP, 0.65), N_SAMP; progress=true);
println("\n", chain);

# ── Posterior summaries ────────────────────────────────────────────────────────

theta_post = Array(group(chain, :theta));    # N_SAMP × 2·N_PAIRS
Vmax_post  = exp.(theta_post[:, 1:N_PAIRS]);
K_post     = exp.(theta_post[:, N_PAIRS+1:end]);

println("\n── Vmax: posterior mean vs truth ──");
for i in 1:NS, j in 1:NR
    idx    = (i - 1) * NR + j;
    μ      = mean(Vmax_post[:, idx]);
    lo, hi = quantile(Vmax_post[:, idx], [0.025, 0.975]);
    truth  = Vmax_true[i, j];
    hit    = lo ≤ truth ≤ hi ? "✓" : "✗";
    @printf("  Vmax[%2d,%d]: est=%.3f [%.3f, %.3f]  true=%.3f  %s\n",
            i, j, μ, lo, hi, truth, hit);
end

println("\n── K: posterior mean vs truth ──");
for i in 1:NS, j in 1:NR
    idx    = (i - 1) * NR + j;
    μ      = mean(K_post[:, idx]);
    lo, hi = quantile(K_post[:, idx], [0.025, 0.975]);
    truth  = K_true[i, j];
    hit    = lo ≤ truth ≤ hi ? "✓" : "✗";
    @printf("  K[%2d,%d]:    est=%.3f [%.3f, %.3f]  true=%.3f  %s\n",
            i, j, μ, lo, hi, truth, hit);
end

println("\n── Observation CVs: posterior mean vs truth ──");
for (sym, truth) in ((:cv_b, CV_OBS), (:cv_r, CV_OBS))
    vals   = vec(chain[sym].data);
    μ      = mean(vals);
    lo, hi = quantile(vals, [0.025, 0.975]);
    hit    = lo ≤ truth ≤ hi ? "✓" : "✗";
    @printf("  %s:  est=%.4f [%.4f, %.4f]  true=%.4f  %s\n",
            sym, μ, lo, hi, truth, hit);
end

# ── Plotting helpers ───────────────────────────────────────────────────────────














# ── Figure 2: posterior predictive check ──────────────────────────────────────

n_pp  = 150;
draws = sample(1:N_SAMP, n_pp; replace=false);

pp_sols = [];
for d in draws
    vm  = exp.(theta_post[d, 1:N_PAIRS]);
    km  = exp.(theta_post[d, N_PAIRS+1:end]);
    pp_p = merge(p_base, (Vmax=reshape(vm, NS, NR), K=reshape(km, NS, NR)));
    s   = solve(remake(prob_base; p=pp_p), Tsit5(); saveat=t_obs);
    s.retcode == ReturnCode.Success && push!(pp_sols, s);
end

pp_panels = Vector{Plots.Plot}(undef, NS + NR);

for i in 1:NS
    p = plot(; panel_kwargs(i, "Species $i", "Biomass")...);
    for s in pp_sols
        plot!(p, t_obs, s[i, :]; color=:steelblue, alpha=0.05, linewidth=0.5);
    end
    scatter!(p, t_obs, obs_B[i, :]; color=:black, ms=2, alpha=0.6,
             markerstrokewidth=0);
    plot!(p, t_obs, sol_true[i, :]; color=:black, lw=1.5);
    pp_panels[i] = p;
end

for j in 1:NR
    idx = NS + j;
    p   = plot(; panel_kwargs(idx, "Resource $j", "Conc.")...);
    for s in pp_sols
        plot!(p, t_obs, s[NS+j, :]; color=:coral, alpha=0.05, linewidth=0.5);
    end
    scatter!(p, t_obs, obs_R[j, :]; color=:black, ms=2, alpha=0.6,
             markerstrokewidth=0);
    plot!(p, t_obs, sol_true[NS+j, :]; color=:black, lw=1.5);
    pp_panels[idx] = p;
end

fig_pp = plot(pp_panels...; layout=(N_ROWS, N_COLS),
              size=(PW * N_COLS, PH * N_ROWS));
savefig(fig_pp, "posterior_predictive.pdf");
println("Saved posterior_predictive.pdf");
