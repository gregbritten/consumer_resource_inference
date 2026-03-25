"""
Consumer-resource ODE model with Monod (Michaelis-Menten) kinetics.

State vector: x = [b_1, ..., b_ns, r_1, ..., r_nr]
  b_i : biomass concentration of species i
  r_j : concentration of resource j

Resources are substitutable — each species' growth rate is the sum of
Monod terms across all resources.

Parameters (NamedTuple):
  ns      : number of species
  nr      : number of resources
  D       : dilution rate
  m       : biomass mortality rate
  Y       : yield matrix (ns × nr)
  K       : half-saturation matrix (ns × nr)
  Vmax    : max uptake rate matrix (ns × nr)
  S       : mean supply vector (nr)
  cyclic  : Bool — whether to apply periodic supply
  A       : amplitude vector (nr)
  phi     : phase vector (nr)
  omega   : period vector (nr)
  trend   : linear trend scalar
"""
function cr_de!(dx, x, p, t)
    ns, nr = p.ns, p.nr

    # Periodic resource supply
    S = if p.cyclic
        [p.S[j] + p.A[j] * (1.0 + cos(p.phi[j] + 2π * t / p.omega[j])) + p.trend * t
         for j in 1:nr]
    else
        p.S
    end

    b = @view x[1:ns]
    r = @view x[ns+1:end]

    # Growth rates: mu_i = Σ_j Vmax[i,j] * r[j] / (K[i,j] + r[j])
    for i in 1:ns
        mu_i = zero(eltype(x))
        for j in 1:nr
            mu_i += p.Vmax[i, j] * r[j] / (p.K[i, j] + r[j])
        end
        dx[i] = (mu_i - p.D - p.m) * b[i]
    end

    # Resource dynamics: dR_j/dt = D*(S_j - r_j) - Σ_i (v_ij * b_i / Y[i,j])
    for j in 1:nr
        consumption_j = zero(eltype(x))
        for i in 1:ns
            v_ij = p.Vmax[i, j] * r[j] / (p.K[i, j] + r[j])
            consumption_j += v_ij * b[i] / p.Y[i, j]
        end
        dx[ns + j] = p.D * (S[j] - r[j]) - consumption_j
    end
end
