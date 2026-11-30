
#include "network_simulator.hpp"
#include "connectivity.hpp"
#include "stdp.hpp"

#include <cmath>
#include <iostream>
#include <vector>

int main()
{
    try
    {
        // Two neurons and two simulation steps.
        snn::SimulationConfig config{
            2,
            2,
            1.0f
        };

        // Initial neuron states.
        std::vector<snn::NeuronState> states{
            {-65.0f, -13.0f},
            {-65.0f, -13.0f}
        };

        // Izhikevich neuron parameters.
        std::vector<snn::NeuronParameters> parameters{
            {0.02f, 0.2f, -65.0f, 8.0f},
            {0.02f, 0.2f, -65.0f, 8.0f}
        };

        // External current:
        // Neuron 0 receives a strong current at step 0.
        std::vector<std::vector<float>> input_currents{
            {1000.0f, 0.0f},
            {0.0f, 0.0f}
        };

        // Create a connection from neuron 0 to neuron 1.
        std::vector<snn::SynapticConnection> connections{
            {0, 1, 1000.0f}
        };

        snn::CSRConnectivity csr =
            snn::buildCSR(2, connections);

        snn::ConnectivityMapping mapping =
            snn::convertCSRtoCSC(csr, 2);

        // STDP parameters.
        snn::STDPParameters stdp_parameters{
            0.001f,
            0.001f,
            10.0f,
            10.0f,
            0.0f,
            2000.0f
        };

        snn::STDPState stdp_state =
            snn::createSTDPState(2);

        // Run integrated CPU simulation.
        std::vector<snn::SpikeEvent> spikes =
            snn::simulateNetworkWithSTDP(
                states,
                parameters,
                input_currents,
                config,
                csr,
                mapping,
                stdp_parameters,
                stdp_state
            );

        // Verify expected spikes.
        if (spikes.size() != 2 ||
            spikes[0].neuron_id != 0 ||
            spikes[0].time_step != 0 ||
            spikes[1].neuron_id != 1 ||
            spikes[1].time_step != 1)
        {
            std::cerr << "FAIL: Unexpected spike events.\n";
            return 1;
        }

        // Verify STDP weight update.
        const float expected_weight =
            1000.0f + 0.001f * std::exp(-0.1f);

        if (std::fabs(csr.weights[0] - expected_weight) > 0.0001f)
        {
            std::cerr << "FAIL: Unexpected STDP weight.\n";
            std::cerr << "Expected: " << expected_weight << '\n';
            std::cerr << "Actual: " << csr.weights[0] << '\n';
            return 1;
        }

        // Verify CSR and CSC weights remain synchronized.
        if (std::fabs(
                csr.weights[0] - mapping.csc.weights[0]
            ) > 0.000001f)
        {
            std::cerr << "FAIL: CSR and CSC weights are not synchronized.\n";
            return 1;
        }

        std::cout << "Integrated CPU simulation results\n";

        for (const auto& spike : spikes)
        {
            std::cout
                << "Spike: neuron "
                << spike.neuron_id
                << " at time step "
                << spike.time_step
                << '\n';
        }

        std::cout << "\nFinal synaptic weight: "
                  << csr.weights[0] << '\n';

        std::cout << "CSC weight: "
                  << mapping.csc.weights[0] << '\n';

        std::cout << "\nTEST PASSED\n";

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "TEST FAILED: "
                  << error.what() << '\n';

        return 1;
    }
}
