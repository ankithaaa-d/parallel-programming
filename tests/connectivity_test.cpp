
#include "connectivity.hpp"

#include <iostream>
#include <vector>
#include <cmath>

int main()
{
    // Define five connections between four neurons.
    std::vector<snn::SynapticConnection> connections =
    {
        {0, 1, 0.5f},
        {0, 3, 0.8f},
        {1, 2, 0.4f},
        {2, 1, 0.7f},
        {3, 0, 0.9f}
    };

    const std::size_t neuron_count = 4;

    // Build CSR.
    snn::CSRConnectivity csr =
        snn::buildCSR(neuron_count, connections);

    // Convert CSR to CSC.
    snn::ConnectivityMapping result =
        snn::convertCSRtoCSC(csr, neuron_count);

    const snn::CSCConnectivity& csc = result.csc;

    std::cout << "CSR Connectivity\n";

    for (auto value : csr.row_offsets)
        std::cout << value << " ";

    std::cout << "\n";

    for (auto value : csr.column_indices)
        std::cout << value << " ";

    std::cout << "\n";

    std::cout << "\nCSC Connectivity\n";

    for (auto value : csc.column_offsets)
        std::cout << value << " ";

    std::cout << "\n";

    for (auto value : csc.row_indices)
        std::cout << value << " ";

    std::cout << "\n";

    std::cout << "\nCSC-to-CSR Mapping\n";

    for (auto value : result.csc_to_csr)
        std::cout << value << " ";

    std::cout << "\n";

    // Expected CSR structure.
    const std::vector<std::size_t> expected_csr_offsets =
        {0, 2, 3, 4, 5};

    const std::vector<snn::NeuronId> expected_csr_columns =
        {1, 3, 2, 1, 0};

    // Expected CSC structure.
    const std::vector<std::size_t> expected_csc_offsets =
        {0, 1, 3, 4, 5};

    const std::vector<snn::NeuronId> expected_csc_rows =
        {3, 0, 2, 1, 0};

    const std::vector<std::size_t> expected_mapping =
        {4, 0, 3, 2, 1};

    if (csr.row_offsets != expected_csr_offsets ||
        csr.column_indices != expected_csr_columns ||
        csc.column_offsets != expected_csc_offsets ||
        csc.row_indices != expected_csc_rows ||
        result.csc_to_csr != expected_mapping)
    {
        std::cerr << "TEST FAILED: Connectivity structure mismatch.\n";
        return 1;
    }

    // Verify that every CSC weight matches its CSR weight.
    for (std::size_t i = 0; i < csc.weights.size(); ++i)
    {
        if (std::fabs(
                csc.weights[i] -
                csr.weights[result.csc_to_csr[i]]
            ) > 1e-6f)
        {
            std::cerr << "TEST FAILED: Weight mapping mismatch.\n";
            return 1;
        }
    }

    std::cout << "\nTEST PASSED\n";

    return 0;
}
