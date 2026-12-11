#ifndef E2E_GPU_HPP
#define E2E_GPU_HPP

#include <cstddef>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "common_types.hpp"
#include "connectivity.hpp"
#include "current_accumulation.hpp"
#include "stdp_gpu.hpp"
#include "synaptic_events.hpp"

namespace snn
{
    enum class E2ESimulationMode : int
    {
        STDPReplay = 0,
        FullSimulation = 1
    };

    struct E2EConfig
    {
        std::size_t neuron_count = 0;
        std::size_t simulation_steps = 0;
        float time_step = 1.0e-5f;
        int mode = static_cast<int>(E2ESimulationMode::FullSimulation);
        int threads_per_block = 256;
        CurrentAccumulationStrategy accumulation_strategy = CurrentAccumulationStrategy::Atomic;

        NeuronParameters default_neuron_params{0.02f, 0.2f, -65.0f, 8.0f};
        NeuronState initial_neuron_state{-65.0f, -13.0f};
        STDPParams stdp_params{};
    };

    struct E2EInputs
    {
        E2EConfig config;
        std::vector<NeuronState> initial_states;
        std::vector<NeuronParameters> neuron_params;
        std::vector<std::vector<float>> external_currents; // [step][neuron]
        std::vector<SpikeEvent> input_spikes;               // sorted by time_step, neuron_id
        CSRConnectivity csr;
        ConnectivityMapping mapping;
    };

    struct E2EOutputs
    {
        std::vector<SpikeEvent> output_spikes;
        std::vector<NeuronState> final_states;
        std::vector<float> final_weights;
        float elapsed_ms = 0.0f;
    };

    bool loadSimConfig(const std::string& path, E2EConfig& config, std::string* error_msg = nullptr);
    bool loadCSRGraph(const std::string& path, CSRConnectivity& csr, ConnectivityMapping* mapping = nullptr, std::string* error_msg = nullptr);
    bool loadInputSpikesCSV(const std::string& path, std::vector<SpikeEvent>& spikes, std::string* error_msg = nullptr);

    bool saveOutputSpikesCSV(const std::string& path, const std::vector<SpikeEvent>& spikes, std::string* error_msg = nullptr);
    bool saveFinalNeuronsCSV(const std::string& path, const std::vector<NeuronState>& states, std::string* error_msg = nullptr);
    bool saveFinalWeightsCSV(const std::string& path, const CSRConnectivity& csr, const std::vector<float>& weights, std::string* error_msg = nullptr);

    cudaError_t runE2EGPU(const E2EInputs& inputs, E2EOutputs& outputs, std::string* error_msg = nullptr);
}

#endif
