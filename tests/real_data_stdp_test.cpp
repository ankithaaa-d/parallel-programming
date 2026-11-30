
#include "dataset_loader.hpp"
#include "connectivity.hpp"
#include "stdp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

int main()
{
    try
    {
        // 1. Load CRCNS Area 17 recording.
        const std::filesystem::path dataset_directory =
            "real_data/crcns_pvc3_cat_recordings/"
            "crcns_pvc3_cat_recordings/"
            "spont_activity/spike_data_area17";

        snn::RealDataset dataset =
            snn::loadSpikeDataset(dataset_directory);

        snn::calculateDatasetStatistics(dataset, 540.0);

        const std::size_t neuron_count =
            dataset.neurons.size();

        if (neuron_count == 0)
        {
            throw std::runtime_error(
                "The dataset contains no neurons."
            );
        }

        // 2. Convert recorded spikes using the dataset's
        //    10-microsecond timestamp precision.
        const double simulation_step_seconds = 0.00001;

        std::vector<snn::SpikeEvent> events =
            snn::convertDatasetToSpikeEvents(
                dataset,
                simulation_step_seconds
            );

        if (events.empty())
        {
            throw std::runtime_error(
                "The dataset contains no spike events."
            );
        }

        // 3. Construct a reproducible ring network.
        std::vector<snn::SynapticConnection> connections;

        for (std::size_t neuron = 0;
             neuron < neuron_count;
             ++neuron)
        {
            const std::size_t next =
                (neuron + 1) % neuron_count;

            connections.push_back({
                neuron,
                next,
                0.5f
            });
        }

        snn::CSRConnectivity csr =
            snn::buildCSR(neuron_count, connections);

        snn::ConnectivityMapping mapping =
            snn::convertCSRtoCSC(csr, neuron_count);

        // 4. Configure pair-based trace STDP.
        snn::STDPParameters parameters
        {
            0.01f,  // A+
            0.012f, // A-
            20.0f,  // Pre trace time constant (seconds)
            20.0f,  // Post trace time constant (seconds)
            0.0f,   // Minimum weight
            1.0f    // Maximum weight
        };

        snn::STDPState state =
            snn::createSTDPState(neuron_count);

        const std::vector<float> initial_weights =
            csr.weights;

        // 5. Process events in chronological order.
        //
        // The STDP function decays traces by the dt supplied
        // on each call. Therefore, pass the elapsed time
        // since the previous event timestep, not a fixed
        // timestep for every event group.
        //
        // Multiple spikes from the same neuron in one
        // timestep are counted and represented as one
        // spike for this timestep because the current
        // STDP implementation accepts unique neuron IDs.

        std::size_t event_index = 0;
        std::size_t duplicate_events_collapsed = 0;

        bool first_event_group = true;
        std::size_t previous_step = 0;

        while (event_index < events.size())
        {
            const std::size_t current_step =
                events[event_index].time_step;

            std::vector<snn::NeuronId> spiking_neurons;

            while (event_index < events.size() &&
                   events[event_index].time_step == current_step)
            {
                const snn::NeuronId neuron_id =
                    events[event_index].neuron_id;

                if (spiking_neurons.empty() ||
                    spiking_neurons.back() != neuron_id)
                {
                    spiking_neurons.push_back(neuron_id);
                }
                else
                {
                    ++duplicate_events_collapsed;
                }

                ++event_index;
            }

            // Events are sorted by timestep and then neuron ID.
            // Calculate elapsed time since the previous group.
            double elapsed_seconds;

            if (first_event_group)
            {
                // Traces start at zero, so the initial interval
                // cannot change their values.
                elapsed_seconds =
                    static_cast<double>(current_step) *
                    simulation_step_seconds;

                first_event_group = false;
            }
            else
            {
                if (current_step < previous_step)
                {
                    throw std::runtime_error(
                        "Spike events are not chronologically sorted."
                    );
                }

                elapsed_seconds =
                    static_cast<double>(
                        current_step - previous_step
                    ) * simulation_step_seconds;
            }

            // The STDP function requires a positive timestep.
            // If two consecutive groups somehow have the same
            // timestep, this indicates an unexpected grouping issue.
            if (elapsed_seconds <= 0.0)
            {
                throw std::runtime_error(
                    "Non-positive elapsed time between spike groups."
                );
            }

            snn::applyPairBasedTraceSTDP(
                csr,
                mapping,
                spiking_neurons,
                parameters,
                static_cast<float>(elapsed_seconds),
                state
            );

            previous_step = current_step;
        }

        // 6. Validate learned weights and count changes.
        std::size_t increased_weights = 0;
        std::size_t decreased_weights = 0;
        std::size_t unchanged_weights = 0;

        for (std::size_t i = 0; i < csr.weights.size(); ++i)
        {
            const float weight = csr.weights[i];

            if (!std::isfinite(weight) ||
                weight < parameters.min_weight ||
                weight > parameters.max_weight)
            {
                throw std::runtime_error(
                    "Invalid learned synaptic weight."
                );
            }

            if (weight > initial_weights[i])
            {
                ++increased_weights;
            }
            else if (weight < initial_weights[i])
            {
                ++decreased_weights;
            }
            else
            {
                ++unchanged_weights;
            }
        }

        // 7. Validate CSR-CSC weight synchronization.
        for (std::size_t i = 0;
             i < mapping.csc.weights.size();
             ++i)
        {
            const std::size_t csr_index =
                mapping.csc_to_csr[i];

            if (std::fabs(
                    mapping.csc.weights[i] -
                    csr.weights[csr_index]
                ) > 1e-5f)
            {
                throw std::runtime_error(
                    "CSR-CSC weight synchronization failed."
                );
            }
        }

        // 8. Report experiment results.
        std::cout << "CRCNS REAL-DATA STDP EXPERIMENT\n";
        std::cout << "-------------------------------\n";

        std::cout << "Dataset: CRCNS PVC-3 Area 17\n";
        std::cout << "Neurons: "
                  << neuron_count << '\n';

        std::cout << "Recorded spike events: "
                  << events.size() << '\n';

        std::cout << "Simulation timestep: "
                  << simulation_step_seconds
                  << " seconds\n";

        std::cout << "Duplicate events collapsed within timestep: "
                  << duplicate_events_collapsed << '\n';

        std::cout << "Synaptic connections: "
                  << csr.weights.size() << '\n';

        std::cout << "\nWeight change summary:\n";
        std::cout << "Increased weights: "
                  << increased_weights << '\n';

        std::cout << "Decreased weights: "
                  << decreased_weights << '\n';

        std::cout << "Unchanged weights: "
                  << unchanged_weights << '\n';

        std::cout << "\nLearned weights:\n";

        // CSR is sorted by source and destination.
        // Use CSR arrays to report the correct connections.
        for (std::size_t source = 0;
             source < neuron_count;
             ++source)
        {
            for (std::size_t i = csr.row_offsets[source];
                 i < csr.row_offsets[source + 1];
                 ++i)
            {
                const std::size_t destination =
                    csr.column_indices[i];

                std::cout << source
                          << " -> "
                          << destination
                          << " | Initial: "
                          << initial_weights[i]
                          << " | Final: "
                          << csr.weights[i]
                          << " | Change: "
                          << csr.weights[i] - initial_weights[i]
                          << '\n';
            }
        }

        std::cout << "\nCSR-CSC synchronization: PASSED\n";
        std::cout << "Weight bounds validation: PASSED\n";
        std::cout << "Real-data STDP experiment: PASSED\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "\nTEST FAILED: "
                  << error.what() << '\n';

        return 1;
    }

    return 0;
}
