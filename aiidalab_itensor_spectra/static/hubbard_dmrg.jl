# Local extended Hubbard DMRG. Native Electron sites and fermionic OpSum terms.
using ITensors, ITensorMPS, LinearAlgebra, Random, TOML, JLD2

function atomic_toml(path, data)
    open(path * ".tmp", "w") do io
        TOML.print(io, data)
    end
    mv(path * ".tmp", path; force=true)
end

function spin_squared(sites)
    terms = OpSum()
    for i in eachindex(sites)
        terms += 0.75, "Ntot", i
        terms += -1.5, "Nupdn", i
        for j in i+1:length(sites)
            terms += 2.0, "Sz", i, "Sz", j
            terms += 1.0, "S+", i, "S-", j
            terms += 1.0, "S-", i, "S+", j
        end
    end
    return MPO(terms, sites)
end

mutable struct HubbardObserver <: AbstractObserver
    rows::Vector{Dict{String,Any}}
    truncation::Float64
    started::Float64
    deadline::Float64
    output::String
    settings::Dict{String,Any}
    s2::MPO
    order::Vector{Int}
    data::Dict{String,Any}
end

function ITensorMPS.measure!(observer::HubbardObserver; kwargs...)
    observer.truncation = max(observer.truncation, kwargs[:spec].truncerr)
    time() < observer.deadline || error("Hubbard DMRG time budget reached; last complete sweep checkpoint is retained")
end

function ITensorMPS.checkdone!(observer::HubbardObserver; energy, psi, sweep, kwargs...)
    s2 = real(inner(psi', observer.s2, psi)) / real(inner(psi, psi))
    previous = isempty(observer.rows) ? nothing : observer.rows[end]
    row = Dict{String,Any}("sweep"=>sweep, "energy_eV"=>real(energy), "S2"=>s2,
        "delta_energy_eV"=>previous === nothing ? 0.0 : abs(real(energy)-previous["energy_eV"]),
        "delta_S2"=>previous === nothing ? 0.0 : abs(s2-previous["S2"]),
        "max_bond_dimension"=>maxlinkdim(psi), "maximum_truncation_error"=>observer.truncation,
        "elapsed_seconds"=>time()-observer.started)
    push!(observer.rows, row)
    atomic_toml(joinpath(observer.output, "progress.toml"), Dict("sweeps"=>observer.rows))
    checkpoint = joinpath(observer.output, "state.jld2")
    jldsave(checkpoint * ".tmp"; psi, order=observer.order, input=observer.data, sweep)
    mv(checkpoint * ".tmp", checkpoint; force=true)
    observer.truncation = 0.0
    return length(observer.rows) >= 3 && all(
        r["delta_energy_eV"] <= observer.settings["energy_tolerance_eV"] &&
        r["delta_S2"] <= observer.settings["spin_tolerance"] &&
        r["maximum_truncation_error"] <= observer.settings["cutoff"] * 10
        for r in observer.rows[end-1:end])
end

function solve_hubbard(input_path, output_dir)
    data = TOML.parsefile(input_path)
    settings, order = data["settings"], Int.(data["order"])
    count = length(data["U_eV"])
    sort(order) == collect(1:count) || error("Invalid site permutation")
    BLAS.set_num_threads(1)
    Random.seed!(settings["seed"])
    sites = siteinds("Electron", count; conserve_nf=true, conserve_sz=true)
    positions = invperm(order)
    terms = OpSum()
    for label in 1:count
        i = positions[label]
        data["U_eV"][label] != 0 && add!(terms, data["U_eV"][label], "Nupdn", i)
        data["epsilon_eV"][label] != 0 && add!(terms, data["epsilon_eV"][label], "Ntot", i)
    end
    for edge in get(data, "hoppings", [])
        i, j, t = positions[edge["i"]], positions[edge["j"]], edge["t_eV"]
        iszero(t) && continue
        for (create, destroy) in (("Cdagup", "Cup"), ("Cdagdn", "Cdn"))
            terms += -t, create, i, destroy, j
            terms += -t, create, j, destroy, i
        end
    end
    for edge in get(data, "interactions", [])
        iszero(edge["V_eV"]) && continue
        terms += edge["V_eV"], "Ntot", positions[edge["i"]], "Ntot", positions[edge["j"]]
    end
    constant_hamiltonian = isempty(terms)
    H = constant_hamiltonian ? 0.0 * MPO(sites, "Id") : MPO(terms, sites)
    s2 = spin_squared(sites)
    # Same physical occupation pattern for every MPS ordering.
    upcount = (data["electrons"] + data["two_sz"]) ÷ 2
    dncount = (data["electrons"] - data["two_sz"]) ÷ 2
    upsites = vcat(collect(1:2:count), collect(2:2:count))[1:upcount]
    dnsites = vcat(collect(2:2:count), collect(1:2:count))[1:dncount]
    states = [label in upsites ? (label in dnsites ? "UpDn" : "Up") : (label in dnsites ? "Dn" : "Emp") for label in order]
    psi0 = random_mps(sites, states; linkdims=2)
    started = time()
    observer = HubbardObserver(Dict{String,Any}[], 0.0, started,
        started+settings["timeout_seconds"], output_dir, settings, s2, order, data)
    schedule = [min(settings["max_bond"], 16*2^min(s-1,5)) for s in 1:settings["max_sweeps"]]
    if constant_hamiltonian
        psi = psi0
        ITensorMPS.checkdone!(observer; energy=0.0, psi, sweep=0)
    else
        _, psi = dmrg(H, psi0; nsweeps=settings["max_sweeps"], maxdim=schedule,
            cutoff=settings["cutoff"], noise=[1e-6,1e-7,1e-8,0.0],
            eigsolve_krylovdim=8, observer, outputlevel=1)
    end
    normalize!(psi)
    energy = real(inner(psi',H,psi))
    h2 = real(inner(H,psi,H,psi))
    variance = h2 - energy^2
    roundoff = 1e-12*max(1.0,abs(h2),energy^2)
    density = real.(expect(psi,"Ntot"))[positions]
    double = real.(expect(psi,"Nupdn"))[positions]
    mz = real.(expect(psi,"Sz"))[positions]
    zz = real.(correlation_matrix(psi,"Sz","Sz"))
    pm = real.(correlation_matrix(psi,"S+","S-"))
    mp = real.(correlation_matrix(psi,"S-","S+"))
    spin = (zz + (pm+mp)/2)[positions,positions]
    charge = real.(correlation_matrix(psi,"Ntot","Ntot"))[positions,positions]
    rdm = real.(correlation_matrix(psi,"Cdagup","Cup") + correlation_matrix(psi,"Cdagdn","Cdn"))[positions,positions]
    entropy = Float64[]
    work = copy(psi)
    for bond in 1:count-1
        orthogonalize!(work,bond)
        left = bond==1 ? (siteind(work,bond),) : (linkind(work,bond-1),siteind(work,bond))
        _,S,_ = svd(work[bond],left)
        probabilities = abs2.(diag(S))
        push!(entropy,-sum(p*log(p) for p in probabilities if p>0))
    end
    stable = length(observer.rows)>=3 && all(r["delta_energy_eV"]<=settings["energy_tolerance_eV"] && r["delta_S2"]<=settings["spin_tolerance"] for r in observer.rows[end-1:end])
    residual = sqrt(max(0,variance))
    truncation_ok = observer.rows[end]["maximum_truncation_error"] <= 10*settings["cutoff"]
    rows(matrix) = [collect(matrix[i,:]) for i in axes(matrix,1)]
    result = Dict{String,Any}("solver"=>"DMRG", "energy_eV"=>energy,
        "S2"=>real(inner(psi',s2,psi)), "density"=>density,"double_occupancy"=>double,
        "magnetization_Sz"=>mz,"spin_correlations"=>rows(spin),"charge_correlations"=>rows(charge),
        "one_particle_density_matrix"=>rows(rdm),"natural_occupations"=>reverse(eigvals(Hermitian(rdm))),
        "energy_variance_eV2"=>variance,"residual_eV"=>residual,
        "variance_roundoff_eV2"=>roundoff,"energy_and_spin_stable"=>stable,
        "diagnostics_passed"=>(stable || constant_hamiltonian) && truncation_ok && variance>=-roundoff && residual<=settings["residual_tolerance_eV"],
        "constant_hamiltonian"=>constant_hamiltonian,
        "bond_cap_hit"=>maxlinkdim(psi)>=settings["max_bond"],"max_bond_dimension"=>maxlinkdim(psi),
        "mpo_bond_dimension"=>maxlinkdim(H),"sweeps"=>observer.rows,
        "entanglement_entropy_nats"=>entropy,"order"=>order,"settings"=>settings,
        "elapsed_seconds"=>time()-started,"julia_version"=>string(VERSION),
        "itensors_version"=>string(pkgversion(ITensors)),"itensormps_version"=>string(pkgversion(ITensorMPS)),
        "blas_threads"=>BLAS.get_num_threads(),"julia_threads"=>Threads.nthreads(),
        "conserve_nf"=>true,"conserve_sz"=>true)
    atomic_toml(joinpath(output_dir,"result.toml"),result)
end

length(ARGS)==2 || error("Usage: hubbard_dmrg.jl INPUT.toml OUTPUT_DIR")
solve_hubbard(ARGS[1],ARGS[2])
