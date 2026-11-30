#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include "e2e_gpu.hpp"

int main()
{
    using namespace snn;

    E2EInputs inputs;
    inputs.config.neuron_count = 4;
    inputs.config.simulation_steps = 200;
    inputs.config.time_step = 0.5f;
    inputs.config.mode = static_cast<int>(E2ESimulationMode::FullSimulation);
    inputs.config.initial_neuron_state = NeuronState{-65.0f, -13.0f};
    inputs.config.default_neuron_params = NeuronParameters{0.02f, 0.2f, -65.0f, 8.0f};

    // Ring connectivity: 0->1, 1->2, 2->3, 3->0
    inputs.csr.row_offsets = {0, 1, 2, 3, 4};
    inputs.csr.column_indices = {1, 2, 3, 0};
    inputs.csr.weights = {2.0f, 2.0f, 2.0f, 2.0f};
    inputs.mapping = convertCSRtoCSC(inputs.csr, inputs.config.neuron_count);

    // Sustained drive on neuron 0 over 100 steps (50 ms)
    inputs.external_currents.assign(
        inputs.config.simulation_steps,
        std::vector<float>(inputs.config.neuron_count, 0.0f));
    for (std::size_t step = 0; step < 100; ++step)
    {
        inputs.external_currents[step][0] = 15.0f;
    }

    inputs.input_spikes = {
        SpikeEvent{0, 0}
    };

    E2EOutputs out_full;
    std::string err_msg;
    cudaError_t err = runE2EGPU(inputs, out_full, &err_msg);
    assert(err == cudaSuccess);
    assert(out_full.final_states.size() == 4);
    assert(out_full.final_weights.size() == 4);
    assert(!out_full.output_spikes.empty());

    bool any_weight_changed = false;
    for (std::size_t i = 0; i < out_full.final_weights.size(); ++i)
    {
        const float w = out_full.final_weights[i];
        assert(w >= inputs.config.stdp_params.w_min && w <= inputs.config.stdp_params.w_max);
        if (std::fabs(w - inputs.csr.weights[i]) > 1e-6f)
        {
            any_weight_changed = true;
        }
    }
    assert(any_weight_changed);

    assert(saveOutputSpikesCSV("D:\\nvcc_tmp\\m6_output_spikes.csv", out_full.output_spikes, &err_msg));
    assert(saveFinalNeuronsCSV("D:\\nvcc_tmp\\m6_final_neurons.csv", out_full.final_states, &err_msg));
    assert(saveFinalWeightsCSV("D:\\nvcc_tmp\\m6_final_weights.csv", inputs.csr, out_full.final_weights, &err_msg));

    // Mode 0 (STDPReplay): neuron states must remain unchanged
    E2EInputs replay_inputs = inputs;
    replay_inputs.config.mode = static_cast<int>(E2ESimulationMode::STDPReplay);
    replay_inputs.initial_states = {
        NeuronState{-60.0f, -10.0f},
        NeuronState{-61.0f, -11.0f},
        NeuronState{-62.0f, -12.0f},
        NeuronState{-63.0f, -13.0f}
    };

    E2EOutputs out_replay;
    err = runE2EGPU(replay_inputs, out_replay, &err_msg);
    assert(err == cudaSuccess);
    for (std::size_t i = 0; i < 4; ++i)
    {
        assert(std::fabs(out_replay.final_states[i].voltage - replay_inputs.initial_states[i].voltage) < 1e-6f);
        assert(std::fabs(out_replay.final_states[i].recovery - replay_inputs.initial_states[i].recovery) < 1e-6f);
    }

    std::cout << "M6 E2E test passed! Full runtime: " << out_full.elapsed_ms
              << " ms, spikes emitted: " << out_full.output_spikes.size() << "\n";
    return 0;
}
