
#include "stdp.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace snn
{
    STDPState createSTDPState(std::size_t neuron_count)
    {
        STDPState state;

        state.pre_trace.assign(neuron_count, 0.0f);
        state.post_trace.assign(neuron_count, 0.0f);

        return state;
    }

    void applyPairBasedTraceSTDP(
        CSRConnectivity& csr,
        ConnectivityMapping& mapping,
        const std::vector<NeuronId>& spiking_neurons,
        const STDPParameters& parameters,
        float time_step,
        STDPState& state)
    {
        const std::size_t neuron_count =
            state.pre_trace.size();

        const std::size_t nnz =
            csr.column_indices.size();

        // Validate STDP parameters.
        if (!std::isfinite(parameters.a_plus) ||
            !std::isfinite(parameters.a_minus) ||
            parameters.a_plus < 0.0f ||
            parameters.a_minus < 0.0f ||
            !std::isfinite(parameters.tau_pre) ||
            !std::isfinite(parameters.tau_post) ||
            parameters.tau_pre <= 0.0f ||
            parameters.tau_post <= 0.0f ||
            !std::isfinite(parameters.min_weight) ||
            !std::isfinite(parameters.max_weight) ||
            parameters.min_weight > parameters.max_weight)
        {
            throw std::invalid_argument(
                "Invalid STDP parameters."
            );
        }

        if (!std::isfinite(time_step) || time_step <= 0.0f)
        {
            throw std::invalid_argument(
                "Time step must be positive and finite."
            );
        }

        if (state.post_trace.size() != neuron_count ||
            csr.row_offsets.size() != neuron_count + 1 ||
            mapping.csc.column_offsets.size() != neuron_count + 1 ||
            csr.weights.size() != nnz ||
            mapping.csc.row_indices.size() != nnz ||
            mapping.csc.weights.size() != nnz ||
            mapping.csc_to_csr.size() != nnz)
        {
            throw std::invalid_argument(
                "Incompatible STDP state or connectivity dimensions."
            );
        }

        if (csr.row_offsets.front() != 0 ||
            csr.row_offsets.back() != nnz ||
            mapping.csc.column_offsets.front() != 0 ||
            mapping.csc.column_offsets.back() != nnz)
        {
            throw std::invalid_argument(
                "Invalid CSR or CSC offsets."
            );
        }

        for (std::size_t i = 0; i < neuron_count; ++i)
        {
            if (csr.row_offsets[i] > csr.row_offsets[i + 1] ||
                mapping.csc.column_offsets[i] >
                    mapping.csc.column_offsets[i + 1])
            {
                throw std::invalid_argument(
                    "Connectivity offsets must be non-decreasing."
                );
            }
        }

        // Verify the CSR-to-CSC mapping.
        std::vector<bool> mapped_positions(nnz, false);

        for (NeuronId destination = 0;
             destination < neuron_count;
             ++destination)
        {
            for (std::size_t csc_index =
                     mapping.csc.column_offsets[destination];
                 csc_index <
                     mapping.csc.column_offsets[destination + 1];
                 ++csc_index)
            {
                const NeuronId source =
                    mapping.csc.row_indices[csc_index];

                const std::size_t csr_index =
                    mapping.csc_to_csr[csc_index];

                if (source >= neuron_count ||
                    csr_index >= nnz ||
                    mapped_positions[csr_index])
                {
                    throw std::invalid_argument(
                        "Invalid CSR-to-CSC mapping."
                    );
                }

                if (csr_index < csr.row_offsets[source] ||
                    csr_index >= csr.row_offsets[source + 1] ||
                    csr.column_indices[csr_index] != destination)
                {
                    throw std::invalid_argument(
                        "CSR and CSC connections do not match."
                    );
                }

                mapped_positions[csr_index] = true;
            }
        }

        // Validate neuron IDs and reject duplicate spike events.
        std::vector<bool> has_spiked(neuron_count, false);

        for (NeuronId neuron : spiking_neurons)
        {
            if (neuron >= neuron_count)
            {
                throw std::invalid_argument(
                    "Invalid spiking neuron ID."
                );
            }

            if (has_spiked[neuron])
            {
                throw std::invalid_argument(
                    "Duplicate spiking neuron ID."
                );
            }

            has_spiked[neuron] = true;
        }

        // Step 1: Decay pre- and postsynaptic traces.
        const float pre_decay =
            std::exp(-time_step / parameters.tau_pre);

        const float post_decay =
            std::exp(-time_step / parameters.tau_post);

        for (std::size_t neuron = 0;
             neuron < neuron_count;
             ++neuron)
        {
            state.pre_trace[neuron] *= pre_decay;
            state.post_trace[neuron] *= post_decay;
        }

        // Step 2: LTD using outgoing CSR connections.
        // Use postsynaptic traces before current-step increments.
        for (NeuronId source : spiking_neurons)
        {
            for (std::size_t csr_index = csr.row_offsets[source];
                 csr_index < csr.row_offsets[source + 1];
                 ++csr_index)
            {
                const NeuronId destination =
                    csr.column_indices[csr_index];

                const float weight_change =
                    parameters.a_minus *
                    state.post_trace[destination];

                csr.weights[csr_index] = std::clamp(
                    csr.weights[csr_index] - weight_change,
                    parameters.min_weight,
                    parameters.max_weight
                );
            }
        }

        // Step 3: LTP using incoming CSC connections.
        // Use presynaptic traces before current-step increments.
        for (NeuronId destination : spiking_neurons)
        {
            for (std::size_t csc_index =
                     mapping.csc.column_offsets[destination];
                 csc_index <
                     mapping.csc.column_offsets[destination + 1];
                 ++csc_index)
            {
                const NeuronId source =
                    mapping.csc.row_indices[csc_index];

                const std::size_t csr_index =
                    mapping.csc_to_csr[csc_index];

                const float weight_change =
                    parameters.a_plus *
                    state.pre_trace[source];

                csr.weights[csr_index] = std::clamp(
                    csr.weights[csr_index] + weight_change,
                    parameters.min_weight,
                    parameters.max_weight
                );
            }
        }

        // Step 4: Increment traces after all weight updates.
        for (NeuronId neuron : spiking_neurons)
        {
            state.pre_trace[neuron] += 1.0f;
            state.post_trace[neuron] += 1.0f;
        }

        // Step 5: Synchronize CSC's weight copy with CSR.
        for (std::size_t csc_index = 0;
             csc_index < nnz;
             ++csc_index)
        {
            const std::size_t csr_index =
                mapping.csc_to_csr[csc_index];

            mapping.csc.weights[csc_index] =
                csr.weights[csr_index];
        }
    }
}
