
#include "stdp.hpp"

#include <cmath>
#include <iostream>
#include <vector>

bool approximatelyEqual(float actual, float expected)
{
    return std::fabs(actual - expected) < 1e-5f;
}

int main()
{
    // Network with one connection: neuron 0 -> neuron 1.
    std::vector<snn::SynapticConnection> connections =
    {
        {0, 1, 0.5f}
    };

    snn::CSRConnectivity csr =
        snn::buildCSR(2, connections);

    snn::ConnectivityMapping mapping =
        snn::convertCSRtoCSC(csr, 2);

    snn::STDPParameters parameters
    {
        0.1f,   // A+
        0.12f,  // A-
        10.0f,  // Pre trace time constant
        10.0f,  // Post trace time constant
        0.0f,   // Minimum weight
        1.0f    // Maximum weight
    };

    snn::STDPState state = snn::createSTDPState(2);

    const float dt = 1.0f;

    // Step 0: Presynaptic neuron 0 spikes.
    snn::applyPairBasedTraceSTDP(
        csr, mapping, {0}, parameters, dt, state
    );

    if (!approximatelyEqual(csr.weights[0], 0.5f))
    {
        std::cerr << "FAILED: Unexpected weight after pre spike.\n";
        return 1;
    }

    // Step 1: Postsynaptic neuron 1 spikes.
    // This should cause LTP.
    snn::applyPairBasedTraceSTDP(
        csr, mapping, {1}, parameters, dt, state
    );

    const float expected_after_ltp =
        0.5f + 0.1f * std::exp(-dt / 10.0f);

    if (!approximatelyEqual(
            csr.weights[0], expected_after_ltp))
    {
        std::cerr << "FAILED: LTP weight update incorrect.\n";
        return 1;
    }

    // Check that CSC contains the same updated weight.
    if (!approximatelyEqual(
            mapping.csc.weights[0], csr.weights[0]))
    {
        std::cerr << "FAILED: CSC weight synchronization incorrect.\n";
        return 1;
    }

    // Step 2: Presynaptic neuron 0 spikes again.
    // This should cause LTD.
    snn::applyPairBasedTraceSTDP(
        csr, mapping, {0}, parameters, dt, state
    );

    const float expected_after_ltd =
        expected_after_ltp -
        0.12f * std::exp(-dt / 10.0f);

    if (!approximatelyEqual(
            csr.weights[0], expected_after_ltd))
    {
        std::cerr << "FAILED: LTD weight update incorrect.\n";
        return 1;
    }

    // Verify presynaptic trace.
    const float expected_pre_trace =
        1.0f + std::exp(-2.0f * dt / 10.0f);

    if (!approximatelyEqual(
            state.pre_trace[0], expected_pre_trace))
    {
        std::cerr << "FAILED: Presynaptic trace incorrect.\n";
        return 1;
    }

    // Verify postsynaptic trace.
    const float expected_post_trace =
        std::exp(-dt / 10.0f);

    if (!approximatelyEqual(
            state.post_trace[1], expected_post_trace))
    {
        std::cerr << "FAILED: Postsynaptic trace incorrect.\n";
        return 1;
    }

    // Verify final CSR and CSC weights remain synchronized.
    if (!approximatelyEqual(
            mapping.csc.weights[0], csr.weights[0]))
    {
        std::cerr << "FAILED: Final CSC weight synchronization incorrect.\n";
        return 1;
    }

    // Test simultaneous pre- and postsynaptic spikes.
    std::vector<snn::SynapticConnection> simultaneous_connections =
    {
        {0, 1, 0.5f}
    };

    snn::CSRConnectivity simultaneous_csr =
        snn::buildCSR(2, simultaneous_connections);

    snn::ConnectivityMapping simultaneous_mapping =
        snn::convertCSRtoCSC(simultaneous_csr, 2);

    snn::STDPState simultaneous_state =
        snn::createSTDPState(2);

    // Both neurons spike during the same time step.
    snn::applyPairBasedTraceSTDP(
        simultaneous_csr,
        simultaneous_mapping,
        {0, 1},
        parameters,
        dt,
        simultaneous_state
    );

    // Weight must remain unchanged.
    if (!approximatelyEqual(
            simultaneous_csr.weights[0], 0.5f))
    {
        std::cerr << "FAILED: Simultaneous spikes changed the weight.\n";
        return 1;
    }

    // Both traces should be incremented after weight updates.
    if (!approximatelyEqual(
            simultaneous_state.pre_trace[0], 1.0f) ||
        !approximatelyEqual(
            simultaneous_state.post_trace[1], 1.0f))
    {
        std::cerr << "FAILED: Simultaneous spike traces incorrect.\n";
        return 1;
    }

    std::cout << "Simultaneous spike test: PASSED\n";

    // Test weight clamping at the maximum and minimum limits.

    snn::STDPParameters clamp_parameters
    {
        0.5f,   // A+
        0.5f,   // A-
        10.0f,  // Pre trace time constant
        10.0f,  // Post trace time constant
        0.0f,   // Minimum weight
        1.0f    // Maximum weight
    };

    // Maximum weight test: LTP must not exceed 1.0.
    std::vector<snn::SynapticConnection> upper_connections =
    {
        {0, 1, 0.95f}
    };

    snn::CSRConnectivity upper_csr =
        snn::buildCSR(2, upper_connections);

    snn::ConnectivityMapping upper_mapping =
        snn::convertCSRtoCSC(upper_csr, 2);

    snn::STDPState upper_state =
        snn::createSTDPState(2);

    snn::applyPairBasedTraceSTDP(
        upper_csr, upper_mapping, {0},
        clamp_parameters, dt, upper_state
    );

    snn::applyPairBasedTraceSTDP(
        upper_csr, upper_mapping, {1},
        clamp_parameters, dt, upper_state
    );

    if (!approximatelyEqual(upper_csr.weights[0], 1.0f))
    {
        std::cerr << "FAILED: Maximum weight clamping.\n";
        return 1;
    }

    // Minimum weight test: LTD must not go below 0.0.
    std::vector<snn::SynapticConnection> lower_connections =
    {
        {0, 1, 0.05f}
    };

    snn::CSRConnectivity lower_csr =
        snn::buildCSR(2, lower_connections);

    snn::ConnectivityMapping lower_mapping =
        snn::convertCSRtoCSC(lower_csr, 2);

    snn::STDPState lower_state =
        snn::createSTDPState(2);

    snn::applyPairBasedTraceSTDP(
        lower_csr, lower_mapping, {1},
        clamp_parameters, dt, lower_state
    );

    snn::applyPairBasedTraceSTDP(
        lower_csr, lower_mapping, {0},
        clamp_parameters, dt, lower_state
    );

    if (!approximatelyEqual(lower_csr.weights[0], 0.0f))
    {
        std::cerr << "FAILED: Minimum weight clamping.\n";
        return 1;
    }

    std::cout << "Weight clamping test: PASSED\n";


    // Test STDP with multiple neurons and multiple connections.
    std::vector<snn::SynapticConnection> multi_connections =
    {
        {0, 1, 0.5f},
        {0, 2, 0.6f},
        {1, 2, 0.4f},
        {2, 3, 0.7f},
        {3, 0, 0.8f}
    };

    snn::CSRConnectivity multi_csr =
        snn::buildCSR(4, multi_connections);

    snn::ConnectivityMapping multi_mapping =
        snn::convertCSRtoCSC(multi_csr, 4);

    snn::STDPState multi_state =
        snn::createSTDPState(4);

    // Step 0: Neurons 0 and 1 spike simultaneously.
    snn::applyPairBasedTraceSTDP(
        multi_csr, multi_mapping, {0, 1},
        parameters, dt, multi_state
    );

    // Step 1: Neurons 2 and 3 spike simultaneously.
    snn::applyPairBasedTraceSTDP(
        multi_csr, multi_mapping, {2, 3},
        parameters, dt, multi_state
    );

    // Verify the exact expected weight of every connection.
    const float decay = std::exp(-dt / 10.0f);

    const std::vector<float> expected_multi_weights =
    {
        0.5f,                       // 0 -> 1: unchanged
        0.6f + 0.1f * decay,       // 0 -> 2: LTP
        0.4f + 0.1f * decay,       // 1 -> 2: LTP
        0.7f,                       // 2 -> 3: unchanged
        0.8f - 0.12f * decay       // 3 -> 0: LTD
    };

    for (std::size_t i = 0;
         i < expected_multi_weights.size();
         ++i)
    {
        if (!approximatelyEqual(
                multi_csr.weights[i],
                expected_multi_weights[i]))
        {
            std::cerr
                << "FAILED: Incorrect weight for connection "
                << i << '\n';

            std::cerr << "Actual: "
                      << multi_csr.weights[i]
                      << ", Expected: "
                      << expected_multi_weights[i] << '\n';

            return 1;
        }
    }

    std::cout << "Exact multiple-connection weight test: PASSED\n";


    // Verify all five connections still exist.
    if (multi_csr.weights.size() != 5 ||
        multi_mapping.csc.weights.size() != 5 ||
        multi_mapping.csc_to_csr.size() != 5)
    {
        std::cerr << "FAILED: Multiple connection count mismatch.\n";
        return 1;
    }

    // Verify all weights remain within configured limits.
    for (float weight : multi_csr.weights)
    {
        if (weight < parameters.min_weight ||
            weight > parameters.max_weight)
        {
            std::cerr << "FAILED: Multiple connection weight out of bounds.\n";
            return 1;
        }
    }

    // Verify every CSC weight matches its CSR counterpart.
    for (std::size_t i = 0;
         i < multi_mapping.csc.weights.size();
         ++i)
    {
        const std::size_t csr_index =
            multi_mapping.csc_to_csr[i];

        if (!approximatelyEqual(
                multi_mapping.csc.weights[i],
                multi_csr.weights[csr_index]))
        {
            std::cerr << "FAILED: Multiple connection mapping mismatch.\n";
            return 1;
        }
    }

    std::cout << "Multiple-neuron connectivity test: PASSED\n";



    std::cout << "STDP test results\n";

    std::cout << "Weight after LTP: "
              << expected_after_ltp << '\n';

    std::cout << "Weight after LTD: "
              << csr.weights[0] << '\n';

    std::cout << "Pre trace: "
              << state.pre_trace[0] << '\n';

    std::cout << "Post trace: "
              << state.post_trace[1] << '\n';

    std::cout << "\nTEST PASSED\n";

    return 0;
}
