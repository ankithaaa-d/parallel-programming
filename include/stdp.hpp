
#ifndef STDP_HPP
#define STDP_HPP

#include "connectivity.hpp"

#include <cstddef>
#include <vector>

namespace snn
{
    // Parameters controlling pair-based trace STDP.
    struct STDPParameters
    {
        float a_plus;
        float a_minus;

        float tau_pre;
        float tau_post;

        float min_weight;
        float max_weight;
    };

    // Maintains the spike history of every neuron.
    struct STDPState
    {
        std::vector<float> pre_trace;
        std::vector<float> post_trace;
    };

    // Initialize all spike traces to zero.
    STDPState createSTDPState(std::size_t neuron_count);

    // Apply pair-based trace STDP for one simulation time step.
    void applyPairBasedTraceSTDP(
        CSRConnectivity& csr,
        ConnectivityMapping& mapping,
        const std::vector<NeuronId>& spiking_neurons,
        const STDPParameters& parameters,
        float time_step,
        STDPState& state
    );
}

#endif
