
#include "connectivity.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

bool checkEqual(float a, float b)
{
    return std::fabs(a - b) < 1e-5f;
}

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template <typename Function>
void expectException(Function function, const char* message)
{
    bool thrown = false;

    try
    {
        function();
    }
    catch (const std::exception&)
    {
        thrown = true;
    }

    require(thrown, message);
}

int main()
{
    try
    {
        constexpr std::size_t neuron_count = 4;

        // 1. CPU CSR-to-CSC conversion and weight mapping.
        const std::vector<snn::SynapticConnection> cpu_connections =
        {
            {0, 1, 0.5f},
            {0, 3, 0.8f},
            {1, 2, 0.4f},
            {2, 1, 0.7f},
            {3, 0, 0.9f}
        };

        const auto csr =
            snn::buildCSR(neuron_count, cpu_connections);

        const auto mapping =
            snn::convertCSRtoCSC(csr, neuron_count);

        const auto& csc = mapping.csc;

        require(
            csr.row_offsets ==
                std::vector<std::size_t>{0, 2, 3, 4, 5},
            "CSR offsets incorrect.");

        require(
            csr.column_indices ==
                std::vector<snn::NeuronId>{1, 3, 2, 1, 0},
            "CSR connection indices incorrect.");

        require(
            csc.column_offsets ==
                std::vector<std::size_t>{0, 1, 3, 4, 5},
            "CSC offsets incorrect.");

        require(
            csc.row_indices ==
                std::vector<snn::NeuronId>{3, 0, 2, 1, 0},
            "CSC connection indices incorrect.");

        require(
            mapping.csc_to_csr ==
                std::vector<std::size_t>{4, 0, 3, 2, 1},
            "CSC-to-CSR mapping incorrect.");

        for (std::size_t i = 0; i < csc.weights.size(); ++i)
        {
            const std::size_t csr_index =
                mapping.csc_to_csr[i];

            require(
                csr_index < csr.weights.size(),
                "CSC-to-CSR mapping out of bounds.");

            require(
                checkEqual(csc.weights[i], csr.weights[csr_index]),
                "CSR-CSC weight synchronization failed.");
        }

        std::cout
            << "CPU CSR-to-CSC conversion and weight mapping: PASS\n";

        // 2. Direct CSR construction and weight validation.
        const std::vector<snn::SynapticConnection> connections =
        {
            {0, 1, 0.5f},
            {0, 2, 1.5f},
            {2, 1, 2.0f},
            {3, 0, 4.0f}
        };

        const auto csr2 =
            snn::buildCSR(neuron_count, connections);

        require(
            csr2.row_offsets ==
                std::vector<std::size_t>{0, 2, 2, 3, 4},
            "CSR offsets incorrect.");

        require(
            csr2.column_indices ==
                std::vector<snn::NeuronId>{1, 2, 1, 0},
            "CSR connection indices incorrect.");

        const std::vector<float> expected_csr_weights =
            {0.5f, 1.5f, 2.0f, 4.0f};

        for (std::size_t i = 0; i < expected_csr_weights.size(); ++i)
        {
            require(
                checkEqual(csr2.weights[i], expected_csr_weights[i]),
                "CSR weights incorrect.");
        }

        require(csr2.neuron_count() == neuron_count,
                "CSR neuron count incorrect.");

        require(csr2.connection_count() == connections.size(),
                "CSR connection count incorrect.");

        std::cout << "CSR construction and validation: PASS\n";

        // 3. Direct CSC construction.
        const auto direct_csc =
            snn::buildCSC(neuron_count, connections);

        require(
            direct_csc.column_offsets ==
                std::vector<std::size_t>{0, 1, 3, 4, 4},
            "Direct CSC offsets incorrect.");

        require(
            direct_csc.row_indices ==
                std::vector<snn::NeuronId>{3, 0, 2, 0},
            "Direct CSC indices incorrect.");

        const std::vector<float> expected_csc_weights =
            {4.0f, 0.5f, 2.0f, 1.5f};

        for (std::size_t i = 0; i < expected_csc_weights.size(); ++i)
        {
            require(
                checkEqual(direct_csc.weights[i],
                           expected_csc_weights[i]),
                "Direct CSC weights incorrect.");
        }

        require(direct_csc.neuron_count() == neuron_count,
                "CSC neuron count incorrect.");

        require(direct_csc.connection_count() == connections.size(),
                "CSC connection count incorrect.");

        // Verify direct CSC agrees with CSR-to-CSC conversion.
        const auto mapping2 =
            snn::convertCSRtoCSC(csr2, neuron_count);

        require(
            direct_csc.column_offsets ==
                mapping2.csc.column_offsets,
            "Direct CSC and converted CSC offsets differ.");

        require(
            direct_csc.row_indices ==
                mapping2.csc.row_indices,
            "Direct CSC and converted CSC indices differ.");

        for (std::size_t i = 0; i < direct_csc.weights.size(); ++i)
        {
            require(
                checkEqual(
                    direct_csc.weights[i],
                    mapping2.csc.weights[i]
                ),
                "Direct CSC and converted CSC weights differ.");
        }

        std::cout << "Direct CSC construction and validation: PASS\n";

        // 4. Active spike processing.
        const std::vector<snn::SpikeEvent> active_spikes =
        {
            {0, 0},
            {2, 0}
        };

        std::vector<float> currents(neuron_count, 0.0f);

        snn::processActiveSpikes(
            csr2,
            active_spikes,
            currents
        );

        const std::vector<float> expected_currents =
            {0.0f, 2.5f, 1.5f, 0.0f};

        for (std::size_t i = 0; i < neuron_count; ++i)
        {
            require(
                checkEqual(currents[i], expected_currents[i]),
                "Synaptic current mismatch.");
        }

        std::cout << "Active spike processing: PASS\n";

        // 5. Empty connectivity.
        const std::vector<snn::SynapticConnection> empty_connections;

        const auto empty_csr =
            snn::buildCSR(neuron_count, empty_connections);

        const auto empty_csc =
            snn::buildCSC(neuron_count, empty_connections);

        require(
            empty_csr.row_offsets ==
                std::vector<std::size_t>{0, 0, 0, 0, 0},
            "Empty CSR offsets incorrect.");

        require(
            empty_csc.column_offsets ==
                std::vector<std::size_t>{0, 0, 0, 0, 0},
            "Empty CSC offsets incorrect.");

        require(empty_csr.connection_count() == 0,
                "Empty CSR should contain no connections.");

        require(empty_csc.connection_count() == 0,
                "Empty CSC should contain no connections.");

        require(empty_csc.weights.empty(),
                "Empty CSC weights should be empty.");

        const auto empty_mapping =
            snn::convertCSRtoCSC(empty_csr, neuron_count);

        require(empty_mapping.csc_to_csr.empty(),
                "Empty CSC mapping should be empty.");

        std::cout << "Empty connectivity: PASS\n";

        // 6. Invalid neuron IDs.
        const std::vector<snn::SynapticConnection> invalid_connections =
        {
            {0, neuron_count, 1.0f}
        };

        expectException(
            [&]()
            {
                snn::buildCSR(neuron_count, invalid_connections);
            },
            "CSR accepted an invalid neuron ID.");

        expectException(
            [&]()
            {
                snn::buildCSC(neuron_count, invalid_connections);
            },
            "CSC accepted an invalid neuron ID.");

        std::cout << "Invalid neuron ID validation: PASS\n";

        // 7. Invalid synaptic weights.
        const std::vector<snn::SynapticConnection> invalid_weights =
        {
            {0, 1, std::numeric_limits<float>::quiet_NaN()}
        };

        expectException(
            [&]()
            {
                snn::buildCSR(neuron_count, invalid_weights);
            },
            "CSR accepted a NaN weight.");

        expectException(
            [&]()
            {
                snn::buildCSC(neuron_count, invalid_weights);
            },
            "CSC accepted a NaN weight.");

        std::cout << "Invalid weight validation: PASS\n";

        // 8. Invalid active spike.
        const std::vector<snn::SpikeEvent> invalid_spikes =
        {
            {neuron_count, 0}
        };

        std::vector<float> test_currents(
            neuron_count, 0.0f
        );

        expectException(
            [&]()
            {
                snn::processActiveSpikes(
                    csr2,
                    invalid_spikes,
                    test_currents
                );
            },
            "Active spike processing accepted an invalid neuron ID.");

        std::cout << "Invalid active spike validation: PASS\n";

        std::cout << "\nOVERALL RESULT: PASS\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "\nTEST FAILED: "
                  << error.what() << '\n';

        return 1;
    }

    return 0;
}
