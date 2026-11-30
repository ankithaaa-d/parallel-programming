
#ifndef NETWORK_SIMULATOR_HPP
#define NETWORK_SIMULATOR_HPP

#include "common_types.hpp"
#include "stdp.hpp"

#include <vector>

namespace snn
{
    // Existing sequential CPU simulator.
    std::vector<SpikeEvent> simulateNetwork(
        std::vector<NeuronState>& states,
        const std::vector<NeuronParameters>& parameters,
        const std::vector<std::vector<float>>& input_currents,
        const SimulationConfig& config
    );

    // Integrated CPU simulator with synaptic current
    // propagation and pair-based trace STDP.
    std::vector<SpikeEvent> simulateNetworkWithSTDP(
        std::vector<NeuronState>& states,
        const std::vector<NeuronParameters>& parameters,
        const std::vector<std::vector<float>>& input_currents,
        const SimulationConfig& config,
        CSRConnectivity& csr,
        ConnectivityMapping& mapping,
        const STDPParameters& stdp_parameters,
        STDPState& stdp_state
    );
}

#endif
