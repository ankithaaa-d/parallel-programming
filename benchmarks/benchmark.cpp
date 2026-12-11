#include <cassert>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "e2e_gpu.hpp"
#include "network_simulator.hpp"

namespace
{
struct BenchmarkCase
{
    std::string name;
    std::size_t neurons;
    std::size_t steps;
    std::size_t out_degree;
    unsigned int seed;
};

struct BenchmarkResult
{
    std::string name;
    std::size_t neurons;
    std::size_t steps;
    std::size_t edges;
    unsigned int seed;
    float dt;
    snn::NeuronParameters params;
    snn::NeuronState init_state;
    std::size_t active_stim_pulses;
    double cpu_ms;
    float gpu_e2e_ms;
    double gpu_wall_ms;
    double speedup_e2e;
    std::size_t cpu_spikes;
    std::size_t gpu_spikes;
    float init_mean_w;
    float cpu_mean_w;
    float gpu_mean_w;
    float max_dv;
    float max_du;
    float max_dw;
    bool spikes_match;
};

// Build a random directed sparse graph in CSR format with uniform random weights.
snn::CSRConnectivity buildRandomGraph(
    std::size_t neuron_count,
    std::size_t out_degree,
    std::mt19937& rng)
{
    std::uniform_int_distribution<std::size_t> target_dist(0, neuron_count - 1);
    std::uniform_real_distribution<float> weight_dist(0.2f, 3.0f);

    std::vector<snn::SynapticConnection> conns;
    conns.reserve(neuron_count * out_degree);

    for (std::size_t src = 0; src < neuron_count; ++src)
    {
        for (std::size_t k = 0; k < out_degree; ++k)
        {
            std::size_t dst = target_dist(rng);
            if (dst == src && neuron_count > 1)
            {
                dst = (dst + 1) % neuron_count;
            }

            conns.push_back({
                static_cast<snn::NeuronId>(src),
                static_cast<snn::NeuronId>(dst),
                weight_dist(rng)
            });
        }
    }

    return snn::buildCSR(neuron_count, conns);
}

float meanVec(const std::vector<float>& vals)
{
    if (vals.empty()) return 0.0f;
    double sum = 0.0;
    for (float v : vals) sum += static_cast<double>(v);
    return static_cast<float>(sum / static_cast<double>(vals.size()));
}

// Run one benchmark case on both CPU and GPU using identical per-case random inputs.
BenchmarkResult runCase(const BenchmarkCase& cfg)
{
    using namespace snn;

    std::mt19937 rng(cfg.seed);
    std::uniform_real_distribution<float> dt_dist(0.0005f, 0.002f);
    std::uniform_real_distribution<float> a_dist(0.015f, 0.1f);
    std::uniform_real_distribution<float> b_dist(0.15f, 0.25f);
    std::uniform_real_distribution<float> c_dist(-68.0f, -62.0f);
    std::uniform_real_distribution<float> d_dist(4.0f, 10.0f);
    std::uniform_real_distribution<float> v0_dist(-70.0f, -60.0f);
    std::uniform_real_distribution<float> u0_dist(-16.0f, -10.0f);
    std::uniform_real_distribution<float> current_dist(0.0f, 3000.0f);
    std::bernoulli_distribution active_step_dist(0.45);
    std::bernoulli_distribution active_neuron_dist(0.25);

    const float dt = dt_dist(rng);
    NeuronParameters default_params{a_dist(rng), b_dist(rng), c_dist(rng), d_dist(rng)};
    NeuronState default_init_state{v0_dist(rng), u0_dist(rng)};

    STDPParameters cpu_stdp{0.01f, 0.012f, 20.0f, 20.0f, 0.0f, 10.0f};
    STDPParams gpu_stdp{0.01f, 0.012f, 20.0f, 20.0f, 0.0f, 10.0f};

    CSRConnectivity base_csr = buildRandomGraph(cfg.neurons, cfg.out_degree, rng);
    float init_mean_w = meanVec(base_csr.weights);

    std::size_t active_stim_pulses = 0;
    std::vector<std::vector<float>> ext_currents(
        cfg.steps, std::vector<float>(cfg.neurons, 0.0f));
    for (std::size_t s = 0; s < cfg.steps; ++s)
    {
        if (active_step_dist(rng))
        {
            for (std::size_t n = 0; n < cfg.neurons; ++n)
            {
                if (active_neuron_dist(rng))
                {
                    ext_currents[s][n] = current_dist(rng);
                    ++active_stim_pulses;
                }
            }
        }
    }

    std::vector<NeuronState> cpu_states(cfg.neurons, default_init_state);
    std::vector<NeuronParameters> cpu_params(cfg.neurons, default_params);

    CSRConnectivity cpu_csr = base_csr;
    ConnectivityMapping cpu_mapping = convertCSRtoCSC(cpu_csr, cfg.neurons);
    STDPState cpu_stdp_state = createSTDPState(cfg.neurons);

    SimulationConfig sim_cfg;
    sim_cfg.neuron_count = cfg.neurons;
    sim_cfg.simulation_steps = cfg.steps;
    sim_cfg.time_step = dt;

    auto cpu_start = std::chrono::high_resolution_clock::now();
    std::vector<SpikeEvent> cpu_spikes = simulateNetworkWithSTDP(
        cpu_states,
        cpu_params,
        ext_currents,
        sim_cfg,
        cpu_csr,
        cpu_mapping,
        cpu_stdp,
        cpu_stdp_state);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    E2EInputs gpu_inputs;
    gpu_inputs.config.neuron_count = cfg.neurons;
    gpu_inputs.config.simulation_steps = cfg.steps;
    gpu_inputs.config.time_step = dt;
    gpu_inputs.config.mode = static_cast<int>(E2ESimulationMode::FullSimulation);
    gpu_inputs.config.initial_neuron_state = default_init_state;
    gpu_inputs.config.default_neuron_params = default_params;
    gpu_inputs.config.stdp_params = gpu_stdp;
    gpu_inputs.csr = base_csr;
    gpu_inputs.mapping = convertCSRtoCSC(gpu_inputs.csr, cfg.neurons);
    gpu_inputs.external_currents = ext_currents;

    E2EOutputs gpu_out;
    std::string err_msg;

    auto gpu_start = std::chrono::high_resolution_clock::now();
    cudaError_t err = runE2EGPU(gpu_inputs, gpu_out, &err_msg);
    auto gpu_end = std::chrono::high_resolution_clock::now();
    if (err != cudaSuccess)
    {
        std::cerr << "GPU benchmark failed on " << cfg.name << ": " << err_msg << "\n";
        std::exit(1);
    }
    double gpu_wall_ms = std::chrono::duration<double, std::milli>(gpu_end - gpu_start).count();

    float max_dv = 0.0f;
    float max_du = 0.0f;
    for (std::size_t i = 0; i < cfg.neurons; ++i)
    {
        float dv = std::fabs(cpu_states[i].voltage - gpu_out.final_states[i].voltage);
        float du = std::fabs(cpu_states[i].recovery - gpu_out.final_states[i].recovery);
        if (dv > max_dv) max_dv = dv;
        if (du > max_du) max_du = du;
    }

    float max_dw = 0.0f;
    for (std::size_t i = 0; i < cpu_csr.weights.size(); ++i)
    {
        float dw = std::fabs(cpu_csr.weights[i] - gpu_out.final_weights[i]);
        if (dw > max_dw) max_dw = dw;
    }

    double denom = gpu_out.elapsed_ms > 0.0f ? static_cast<double>(gpu_out.elapsed_ms) : gpu_wall_ms;
    double speedup = denom > 0.0 ? (cpu_ms / denom) : 0.0;

    return {
        cfg.name,
        cfg.neurons,
        cfg.steps,
        base_csr.weights.size(),
        cfg.seed,
        dt,
        default_params,
        default_init_state,
        active_stim_pulses,
        cpu_ms,
        gpu_out.elapsed_ms,
        gpu_wall_ms,
        speedup,
        cpu_spikes.size(),
        gpu_out.output_spikes.size(),
        init_mean_w,
        meanVec(cpu_csr.weights),
        meanVec(gpu_out.final_weights),
        max_dv,
        max_du,
        max_dw,
        cpu_spikes.size() == gpu_out.output_spikes.size()
    };
}
} // namespace

int main()
{
    std::random_device rd;
    std::mt19937 master_rng(rd());
    std::uniform_int_distribution<std::size_t> n_dist(128, 1024);
    std::uniform_int_distribution<std::size_t> step_dist(100, 400);
    std::uniform_int_distribution<std::size_t> deg_dist(4, 12);
    std::uniform_int_distribution<unsigned int> seed_dist(1u, 999999u);

    const std::vector<BenchmarkCase> cases = {
        {"rand_case_1", n_dist(master_rng), step_dist(master_rng), deg_dist(master_rng), seed_dist(master_rng)},
        {"rand_case_2", n_dist(master_rng), step_dist(master_rng), deg_dist(master_rng), seed_dist(master_rng)},
        {"rand_case_3", n_dist(master_rng), step_dist(master_rng), deg_dist(master_rng), seed_dist(master_rng)}
    };

    std::vector<BenchmarkResult> results;
    results.reserve(cases.size());
    bool all_spikes_equal = true;

    for (const auto& c : cases)
    {
        BenchmarkResult r = runCase(c);
        all_spikes_equal = all_spikes_equal && r.spikes_match;
        results.push_back(r);
    }

    std::cout << "\n========================================================================================================\n";
    std::cout << " SNN CPU vs GPU RANDOMIZED BENCHMARK (simulateNetworkWithSTDP vs runE2EGPU)\n";
    std::cout << "========================================================================================================\n";
    std::cout << " Sampled Random Parameters Per Case:\n";
    for (const auto& r : results)
    {
        std::cout << "  - " << std::left << std::setw(12) << r.name
                  << " | seed=" << r.seed
                  << " | N=" << r.neurons
                  << " | step=" << r.steps
                  << " | deg=" << (r.edges / (r.neurons > 0 ? r.neurons : 1))
                  << " | dt=" << std::fixed << std::setprecision(4) << r.dt
                  << " | params(a=" << std::setprecision(3) << r.params.a
                  << ",b=" << r.params.b
                  << ",c=" << std::setprecision(1) << r.params.c
                  << ",d=" << r.params.d << ")"
                  << " | init(v0=" << r.init_state.voltage
                  << ",u0=" << r.init_state.recovery << ")"
                  << " | stim_pulses=" << r.active_stim_pulses << "\n";
    }
    std::cout << "--------------------------------------------------------------------------------------------------------\n\n";

    std::cout << std::left
              << std::setw(12) << "Case"
              << std::right
              << std::setw(6)  << "N"
              << std::setw(6)  << "Step"
              << std::setw(7)  << "Edges"
              << std::setw(8)  << "CPU(ms)"
              << std::setw(8)  << "GPU(ms)"
              << std::setw(8)  << "Spdup"
              << std::setw(9)  << "Spikes"
              << std::setw(7)  << "W_ini"
              << std::setw(7)  << "W_cpu"
              << std::setw(7)  << "W_gpu"
              << std::setw(9)  << "Max|dv|"
              << std::setw(9)  << "Max|du|"
              << std::setw(9)  << "Max|dw|"
              << std::setw(6)  << "EQ" << "\n";
    std::cout << std::string(106, '-') << "\n";

    for (const auto& r : results)
    {
        std::string spikes_cg = std::to_string(r.cpu_spikes) + "/" + std::to_string(r.gpu_spikes);

        std::cout << std::left
                  << std::setw(12) << r.name
                  << std::right
                  << std::setw(6)  << r.neurons
                  << std::setw(6)  << r.steps
                  << std::setw(7)  << r.edges
                  << std::setw(8)  << std::fixed << std::setprecision(2) << r.cpu_ms
                  << std::setw(8)  << std::fixed << std::setprecision(2) << r.gpu_e2e_ms
                  << std::setw(7)  << std::fixed << std::setprecision(2) << r.speedup_e2e << "x"
                  << std::setw(9)  << spikes_cg
                  << std::setw(7)  << std::fixed << std::setprecision(2) << r.init_mean_w
                  << std::setw(7)  << std::fixed << std::setprecision(2) << r.cpu_mean_w
                  << std::setw(7)  << std::fixed << std::setprecision(2) << r.gpu_mean_w
                  << std::setw(9)  << std::scientific << std::setprecision(1) << r.max_dv
                  << std::setw(9)  << std::scientific << std::setprecision(1) << r.max_du
                  << std::setw(9)  << std::scientific << std::setprecision(1) << r.max_dw
                  << std::setw(6)  << (r.spikes_match ? "YES" : "NO") << "\n";
    }

    std::cout << std::string(106, '-') << "\n";
    std::cout << " Result Check: Spike counts across CPU and GPU are "
              << (all_spikes_equal ? "IDENTICAL (100% match) on every random case." : "DIFFERENT on one or more cases.") << "\n";
    std::cout << " Metrics     : W_ini/W_cpu/W_gpu = mean weight | Max|dv|, Max|du|, Max|dw| = max final |CPU - GPU|\n\n";
    return 0;
}
