
#ifndef CONNECTIVITY_HPP
#define CONNECTIVITY_HPP

#include "common_types.hpp"

#include <cstddef>
#include <vector>

namespace snn
{
    struct SynapticConnection
    {
        NeuronId source;
        NeuronId target;
        float weight;
    };

    // Compressed Sparse Row representation.
    struct CSRConnectivity
    {
        std::vector<std::size_t> row_offsets;
        std::vector<NeuronId> column_indices;
        std::vector<float> weights;

        std::size_t neuron_count() const;
        std::size_t connection_count() const;
    };

    // Compressed Sparse Column representation.
    struct CSCConnectivity
    {
        std::vector<std::size_t> column_offsets;
        std::vector<NeuronId> row_indices;
        std::vector<float> weights;

        std::size_t neuron_count() const;
        std::size_t connection_count() const;
    };

    // Maintains the correspondence between CSC and CSR weights.
    struct ConnectivityMapping
    {
        CSCConnectivity csc;

        // Maps each CSC weight position to its CSR weight position.
        std::vector<std::size_t> csc_to_csr;
    };

    // Build CSR connectivity.
    CSRConnectivity buildCSR(
        std::size_t neuron_count,
        const std::vector<SynapticConnection>& connections
    );

    // Build CSC connectivity directly.
    CSCConnectivity buildCSC(
        std::size_t neuron_count,
        const std::vector<SynapticConnection>& connections
    );

    // Convert CSR to CSC and maintain weight-position mapping.
    ConnectivityMapping convertCSRtoCSC(
        const CSRConnectivity& csr,
        std::size_t neuron_count
    );

    // Process active spikes using CSR connectivity.
    void processActiveSpikes(
        const CSRConnectivity& connectivity,
        const std::vector<SpikeEvent>& active_spikes,
        std::vector<float>& synaptic_currents
    );
}

#endif
