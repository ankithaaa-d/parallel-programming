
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
        NeuronId destination;
        float weight;
    };

    // Compressed Sparse Row representation.
    struct CSRConnectivity
    {
        std::vector<std::size_t> row_offsets;
        std::vector<NeuronId> column_indices;
        std::vector<float> weights;
    };

    // Compressed Sparse Column representation.
    struct CSCConnectivity
    {
        std::vector<std::size_t> column_offsets;
        std::vector<NeuronId> row_indices;
        std::vector<float> weights;
    };

    struct ConnectivityMapping
    {
        CSCConnectivity csc;
        std::vector<std::size_t> csc_to_csr;
    };

    CSRConnectivity buildCSR(
        std::size_t neuron_count,
        const std::vector<SynapticConnection>& connections
    );

    ConnectivityMapping convertCSRtoCSC(
        const CSRConnectivity& csr,
        std::size_t neuron_count
    );
}

#endif
