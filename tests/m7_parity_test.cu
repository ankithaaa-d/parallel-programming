#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "e2e_gpu.hpp"
#include "network_simulator.hpp"

int main()
{
    using namespace snn;

    const std::size_t n_neurons = 4;
    const std::size_t n_steps = 120;
    const float dt = 0.001f;

    NeuronParameters params{0.02f, 0.2f, -65.0f, 8.0f};
    NeuronState init_state{-65.0f, -13.0f};

    // Ring topology: 0->1, 1->2, 2->3, 3->0
    CSRConnectivity csr_base;
    csr_base.row_offsets = {0, 1, 2, 3, 4};
    csr_base.column_indices = {1, 2, 3, 0};
    csr_base.weights = {2.0f, 2.0f, 2.0f, 2.0f};

    std::vector<std::vector<float>> ext_currents(
        n_steps, std::vector<float>(n_neurons, 0.0f));
    for (std::size_t step = 0; step < 60; ++step)
    {
        ext_currents[step][0] = 2500.0f;
    }

    // 1. CPU reference run with non-zero STDP
    std::vector<NeuronState> cpu_states(n_neurons, init_state);
    std::vector<NeuronParameters> cpu_params(n_neurons, params);
    CSRConnectivity cpu_csr = csr_base;
    ConnectivityMapping cpu_mapping = convertCSRtoCSC(cpu_csr, n_neurons);

    STDPParameters cpu_stdp_params{0.01f, 0.012f, 20.0f, 20.0f, 0.0f, 10.0f};
    STDPState cpu_stdp_state = createSTDPState(n_neurons);

    SimulationConfig sim_cfg;
    sim_cfg.neuron_count = n_neurons;
    sim_cfg.simulation_steps = n_steps;
    sim_cfg.time_step = dt;

    std::vector<SpikeEvent> cpu_spikes = simulateNetworkWithSTDP(
        cpu_states,
        cpu_params,
        ext_currents,
        sim_cfg,
        cpu_csr,
        cpu_mapping,
        cpu_stdp_params,
        cpu_stdp_state);

    // 2. GPU E2E run on identical inputs
    E2EInputs gpu_inputs;
    gpu_inputs.config.neuron_count = n_neurons;
    gpu_inputs.config.simulation_steps = n_steps;
    gpu_inputs.config.time_step = dt;
    gpu_inputs.config.mode = static_cast<int>(E2ESimulationMode::FullSimulation);
    gpu_inputs.config.initial_neuron_state = init_state;
    gpu_inputs.config.default_neuron_params = params;
    gpu_inputs.config.stdp_params = STDPParams{0.01f, 0.012f, 20.0f, 20.0f, 0.0f, 10.0f};
    gpu_inputs.csr = csr_base;
    gpu_inputs.mapping = convertCSRtoCSC(gpu_inputs.csr, n_neurons);
    gpu_inputs.external_currents = ext_currents;

    E2EOutputs gpu_out;
    std::string err_msg;
    cudaError_t err = runE2EGPU(gpu_inputs, gpu_out, &err_msg);
    if (err != cudaSuccess)
    {
        std::cerr << "GPU error: " << err_msg << "\n";
        return 1;
    }

    std::cout << "CPU spikes: " << cpu_spikes.size()
              << " | GPU spikes: " << gpu_out.output_spikes.size()
              << " | GPU time: " << gpu_out.elapsed_ms << " ms\n";

    assert(cpu_spikes.size() == gpu_out.output_spikes.size());
    for (std::size_t i = 0; i < cpu_spikes.size(); ++i)
    {
        assert(cpu_spikes[i].neuron_id == gpu_out.output_spikes[i].neuron_id);
        assert(cpu_spikes[i].time_step == gpu_out.output_spikes[i].time_step);
    }

    float max_v_diff = 0.0f;
    float max_u_diff = 0.0f;
    for (std::size_t i = 0; i < n_neurons; ++i)
    {
        float dv = std::fabs(cpu_states[i].voltage - gpu_out.final_states[i].voltage);
        float du = std::fabs(cpu_states[i].recovery - gpu_out.final_states[i].recovery);
        if (dv > max_v_diff) max_v_diff = dv;
        if (du > max_u_diff) max_u_diff = du;
        assert(dv < 1e-4f);
        assert(du < 1e-4f);
    }

    assert(cpu_csr.weights.size() == gpu_out.final_weights.size());
    float max_w_diff = 0.0f;
    for (std::size_t i = 0; i < cpu_csr.weights.size(); ++i)
    {
        float dw = std::fabs(cpu_csr.weights[i] - gpu_out.final_weights[i]);
        if (dw > max_w_diff) max_w_diff = dw;
        assert(dw < 1e-4f);
    }

    std::cout << "Max |dv|: " << max_v_diff
              << ", Max |du|: " << max_u_diff
              << ", Max |dw|: " << max_w_diff << "\n";
    std::cout << "M7 CPU-vs-GPU parity test passed!\n";
    return 0;
}
