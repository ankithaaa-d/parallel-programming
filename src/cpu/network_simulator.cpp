
#include "network_simulator.hpp"
#include "neuron_model.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace snn
{
    // --------------------------------------------------
    // Existing sequential CPU simulator (M2)
    // --------------------------------------------------

    std::vector<SpikeEvent> simulateNetwork(
        std::vector<NeuronState>& states,
        const std::vector<NeuronParameters>& parameters,
        const std::vector<std::vector<float>>& input_currents,
        const SimulationConfig& config
    )
    {
        if (states.size() != config.neuron_count ||
            parameters.size() != config.neuron_count)
        {
            throw std::invalid_argument(
                "Neuron states and parameters must match neuron count."
            );
        }

        if (input_currents.size() != config.simulation_steps)
        {
            throw std::invalid_argument(
                "Input currents must match simulation steps."
            );
        }

        if (!std::isfinite(config.time_step) ||
            config.time_step <= 0.0f)
        {
            throw std::invalid_argument(
                "Time step must be positive and finite."
            );
        }

        std::vector<SpikeEvent> spike_events;

        for (TimeStep step = 0;
             step < config.simulation_steps;
             ++step)
        {
            if (input_currents[step].size() != config.neuron_count)
            {
                throw std::invalid_argument(
                    "Each time step must contain one current per neuron."
                );
            }

            for (NeuronId neuron = 0;
                 neuron < config.neuron_count;
                 ++neuron)
            {
                const bool spiked = updateNeuron(
                    states[neuron],
                    parameters[neuron],
                    input_currents[step][neuron],
                    config.time_step
                );

                if (spiked)
                {
                    spike_events.push_back({neuron, step});
                }
            }
        }

        return spike_events;
    }


    // --------------------------------------------------
    // Integrated sequential CPU simulator (M5)
    // Synaptic current propagation + STDP
    // --------------------------------------------------

    std::vector<SpikeEvent> simulateNetworkWithSTDP(
        std::vector<NeuronState>& states,
        const std::vector<NeuronParameters>& parameters,
        const std::vector<std::vector<float>>& input_currents,
        const SimulationConfig& config,
        CSRConnectivity& csr,
        ConnectivityMapping& mapping,
        const STDPParameters& stdp_parameters,
        STDPState& stdp_state
    )
    {
        // 1. Validate neuron data.

        if (states.size() != config.neuron_count ||
            parameters.size() != config.neuron_count)
        {
            throw std::invalid_argument(
                "Neuron states and parameters must match neuron count."
            );
        }

        if (input_currents.size() != config.simulation_steps)
        {
            throw std::invalid_argument(
                "Input currents must match simulation steps."
            );
        }

        if (!std::isfinite(config.time_step) ||
            config.time_step <= 0.0f)
        {
            throw std::invalid_argument(
                "Time step must be positive and finite."
            );
        }

        // 2. Validate CSR connectivity.

        const std::size_t neuron_count = config.neuron_count;
        const std::size_t edge_count = csr.weights.size();

        if (csr.row_offsets.size() != neuron_count + 1 ||
            csr.column_indices.size() != edge_count ||
            csr.row_offsets.empty() ||
            csr.row_offsets[0] != 0 ||
            csr.row_offsets.back() != edge_count)
        {
            throw std::invalid_argument(
                "Invalid CSR connectivity dimensions."
            );
        }

        for (std::size_t i = 0; i < neuron_count; ++i)
        {
            if (csr.row_offsets[i] > csr.row_offsets[i + 1])
            {
                throw std::invalid_argument(
                    "CSR row offsets must be non-decreasing."
                );
            }
        }

        for (std::size_t edge = 0; edge < edge_count; ++edge)
        {
            if (csr.column_indices[edge] >= neuron_count)
            {
                throw std::invalid_argument(
                    "CSR contains an invalid destination neuron."
                );
            }

            if (!std::isfinite(csr.weights[edge]))
            {
                throw std::invalid_argument(
                    "CSR contains a non-finite weight."
                );
            }
        }

        // 3. Check STDP state dimensions.

        if (stdp_state.pre_trace.size() != neuron_count ||
            stdp_state.post_trace.size() != neuron_count)
        {
            throw std::invalid_argument(
                "STDP trace sizes must match neuron count."
            );
        }

        // 4. Previous timestep's spikes are used to
        //    calculate the current timestep's synaptic input.

        std::vector<NeuronId> previous_spikes;

        std::vector<SpikeEvent> spike_events;

        // 5. Process every simulation timestep.

        for (TimeStep step = 0;
             step < config.simulation_steps;
             ++step)
        {
            if (input_currents[step].size() != neuron_count)
            {
                throw std::invalid_argument(
                    "Each time step must contain one current per neuron."
                );
            }

            // Calculate synaptic currents.

            std::vector<float> synaptic_currents(
                neuron_count, 0.0f
            );

            for (NeuronId source : previous_spikes)
            {
                for (std::size_t edge = csr.row_offsets[source];
                     edge < csr.row_offsets[source + 1];
                     ++edge)
                {
                    const NeuronId destination =
                        csr.column_indices[edge];

                    synaptic_currents[destination] +=
                        csr.weights[edge];
                }
            }

            // Store spikes generated at this timestep.

            std::vector<NeuronId> current_spikes;

            // Update every neuron using external and
            // synaptic input currents.

            for (NeuronId neuron = 0;
                 neuron < neuron_count;
                 ++neuron)
            {
                const float total_current =
                    input_currents[step][neuron] +
                    synaptic_currents[neuron];

                const bool spiked = updateNeuron(
                    states[neuron],
                    parameters[neuron],
                    total_current,
                    config.time_step
                );

                if (spiked)
                {
                    spike_events.push_back({neuron, step});

                    current_spikes.push_back(neuron);
                }
            }

            // Apply STDP after all neurons have been updated.
            // This also decays traces when no neurons spike.

            applyPairBasedTraceSTDP(
                csr,
                mapping,
                current_spikes,
                stdp_parameters,
                config.time_step,
                stdp_state
            );

            // Current spikes become previous spikes for
            // the next timestep.

            previous_spikes = std::move(current_spikes);
        }

        return spike_events;
    }
}
