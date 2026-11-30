
#include "connectivity.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace snn
{
std::size_t CSRConnectivity::neuron_count() const
{
    return row_offsets.empty() ? 0 : (row_offsets.size() - 1);
}

std::size_t CSRConnectivity::connection_count() const
{
    return weights.size();
}

std::size_t CSCConnectivity::neuron_count() const
{
    return column_offsets.empty() ? 0 : (column_offsets.size() - 1);
}

std::size_t CSCConnectivity::connection_count() const
{
    return weights.size();
}
    CSRConnectivity buildCSR(
        std::size_t neuron_count,
        const std::vector<SynapticConnection>& connections)
    {
        std::vector<SynapticConnection> sorted_connections = connections;

        // Validate connections.
        for (const auto& connection : sorted_connections)
        {
            if (connection.source >= neuron_count ||
                connection.target >= neuron_count)
            {
                throw std::invalid_argument(
                    "Connection contains an invalid neuron ID."
                );
            }

            if (!std::isfinite(connection.weight))
            {
                throw std::invalid_argument(
                    "Connection weight must be finite."
                );
            }
        }

        // Sort by source neuron, then destination neuron.
        std::sort(
            sorted_connections.begin(),
            sorted_connections.end(),
            [](const SynapticConnection& first,
               const SynapticConnection& second)
            {
                if (first.source != second.source)
                    return first.source < second.source;

                return first.target < second.target;
            }
        );

        CSRConnectivity csr;

        csr.row_offsets.assign(neuron_count + 1, 0);

        // Count outgoing connections for each neuron.
        for (const auto& connection : sorted_connections)
        {
            ++csr.row_offsets[connection.source + 1];
        }

        // Calculate cumulative row offsets.
        for (std::size_t i = 1; i <= neuron_count; ++i)
        {
            csr.row_offsets[i] += csr.row_offsets[i - 1];
        }

        // Store destinations and weights.
        for (const auto& connection : sorted_connections)
        {
            csr.column_indices.push_back(connection.target);
            csr.weights.push_back(connection.weight);
        }

        return csr;
    }

    ConnectivityMapping convertCSRtoCSC(
        const CSRConnectivity& csr,
        std::size_t neuron_count)
    {
        const std::size_t nnz = csr.column_indices.size();

        if (csr.row_offsets.size() != neuron_count + 1 ||
            csr.weights.size() != nnz ||
            csr.row_offsets.empty() ||
            csr.row_offsets.front() != 0 ||
            csr.row_offsets.back() != nnz)
        {
            throw std::invalid_argument(
                "Invalid CSR structure."
            );
        }

        for (std::size_t row = 0; row < neuron_count; ++row)
        {
            if (csr.row_offsets[row] > csr.row_offsets[row + 1])
            {
                throw std::invalid_argument(
                    "CSR row offsets must be non-decreasing."
                );
            }
        }

        for (std::size_t i = 0; i < nnz; ++i)
        {
            if (csr.column_indices[i] >= neuron_count ||
                !std::isfinite(csr.weights[i]))
            {
                throw std::invalid_argument(
                    "Invalid CSR column index or weight."
                );
            }
        }

        ConnectivityMapping result;

        CSCConnectivity& csc = result.csc;

        csc.column_offsets.assign(neuron_count + 1, 0);
        csc.row_indices.resize(nnz);
        csc.weights.resize(nnz);
        result.csc_to_csr.resize(nnz);

        // Count incoming connections for each destination.
        for (NeuronId destination : csr.column_indices)
        {
            ++csc.column_offsets[destination + 1];
        }

        // Calculate cumulative column offsets.
        for (std::size_t i = 1; i <= neuron_count; ++i)
        {
            csc.column_offsets[i] += csc.column_offsets[i - 1];
        }

        // Temporary positions used while filling CSC.
        std::vector<std::size_t> next_position =
            csc.column_offsets;

        // Traverse CSR and fill CSC.
        for (NeuronId source = 0;
             source < neuron_count;
             ++source)
        {
            for (std::size_t csr_index = csr.row_offsets[source];
                 csr_index < csr.row_offsets[source + 1];
                 ++csr_index)
            {
                const NeuronId destination =
                    csr.column_indices[csr_index];

                const std::size_t csc_index =
                    next_position[destination]++;

                csc.row_indices[csc_index] = source;
                csc.weights[csc_index] = csr.weights[csr_index];

                result.csc_to_csr[csc_index] = csr_index;
            }
        }

        return result;
    }
}


