
#include "dataset_loader.hpp"
#include "connectivity.hpp"
#include "stdp.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <chrono>
#include <numeric>

int main()
{
    try
    {
        // 1. Load CRCNS Area 18 recording.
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

        // 2. Convert recorded spikes using 10-microsecond precision.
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

        const std::vector<float> initial_weights =
            csr.weights;

        // 5. CPU benchmark configuration.
        const std::size_t benchmark_runs = 15;

        std::vector<double> execution_times_ms;
        execution_times_ms.reserve(benchmark_runs);

        std::size_t duplicate_events_collapsed = 0;

        // Every run starts with identical weights and fresh traces.
        for (std::size_t run = 0;
             run < benchmark_runs;
             ++run)
        {
            csr.weights = initial_weights;

            snn::STDPState state =
                snn::createSTDPState(neuron_count);

            std::size_t event_index = 0;
            std::size_t run_duplicates = 0;

            bool first_event_group = true;
            std::size_t previous_step = 0;

            const auto cpu_start =
                std::chrono::steady_clock::now();

            // Replay recorded events in chronological order.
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
                        ++run_duplicates;
                    }

                    ++event_index;
                }

                // Calculate elapsed time since previous event group.
                double elapsed_seconds;

                if (first_event_group)
                {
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

            const auto cpu_end =
                std::chrono::steady_clock::now();

            const double cpu_execution_time_ms =
                std::chrono::duration<double, std::milli>(
                    cpu_end - cpu_start
                ).count();

            execution_times_ms.push_back(cpu_execution_time_ms);

            duplicate_events_collapsed = run_duplicates;

            std::cout << "Run "
                      << (run + 1)
                      << ": "
                      << cpu_execution_time_ms
                      << " ms\n";
        }

        // 6. Calculate benchmark statistics.
        const double average_time_ms =
            std::accumulate(
                execution_times_ms.begin(),
                execution_times_ms.end(),
                0.0
            ) / benchmark_runs;

        const double minimum_time_ms =
            *std::min_element(
                execution_times_ms.begin(),
                execution_times_ms.end()
            );

        const double maximum_time_ms =
            *std::max_element(
                execution_times_ms.begin(),
                execution_times_ms.end()
            );

        double squared_difference_sum = 0.0;

        for (double time_ms : execution_times_ms)
        {
            const double difference =
                time_ms - average_time_ms;

            squared_difference_sum +=
                difference * difference;
        }

        // Population standard deviation across all 15 runs.
        const double standard_deviation_ms =
            std::sqrt(
                squared_difference_sum / benchmark_runs
            );

        // 7. Validate learned weights from the final run.
        std::size_t increased_weights = 0;
        std::size_t decreased_weights = 0;
        std::size_t unchanged_weights = 0;

        for (std::size_t i = 0;
             i < csr.weights.size();
             ++i)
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

        // 8. Validate CSR-CSC weight synchronization.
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

        // 9. Report experiment and benchmark results.
        std::cout << "\n";
        std::cout << "CRCNS REAL-DATA STDP CPU BENCHMARK\n";
        std::cout << "----------------------------------\n";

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

        std::cout << "Benchmark repetitions: "
                  << benchmark_runs << '\n';

        std::cout << "\nCPU Benchmark Statistics:\n";

        std::cout << "Average execution time: "
                  << average_time_ms
                  << " ms\n";

        std::cout << "Minimum execution time: "
                  << minimum_time_ms
                  << " ms\n";

        std::cout << "Maximum execution time: "
                  << maximum_time_ms
                  << " ms\n";

        std::cout << "Standard deviation: "
                  << standard_deviation_ms
                  << " ms\n";

        std::cout << "\nWeight change summary (final run):\n";

        std::cout << "Increased weights: "
                  << increased_weights << '\n';

        std::cout << "Decreased weights: "
                  << decreased_weights << '\n';

        std::cout << "Unchanged weights: "
                  << unchanged_weights << '\n';

        std::cout << "\nLearned weights (final run):\n";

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
        std::cout << "15-run CPU benchmark: PASSED\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "\nTEST FAILED: "
                  << error.what() << '\n';

        return 1;
    }

    return 0;
}
