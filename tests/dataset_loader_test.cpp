
#include "dataset_loader.hpp"

#include <iostream>
#include <stdexcept>
#include <cmath>

int main()
{
    try
    {
        const std::filesystem::path dataset_directory =
            "real_data/crcns_pvc3_cat_recordings/"
            "crcns_pvc3_cat_recordings/"
            "spont_activity/spike_data_area17";

        snn::RealDataset dataset =
            snn::loadSpikeDataset(dataset_directory);

        std::cout << "CRCNS Area 17 Dataset Results\n";
        std::cout << "-----------------------------\n";

        std::cout << "Number of neuron files: "
                  << dataset.neurons.size() << '\n';

        if (dataset.neurons.size() != 25)
        {
            throw std::runtime_error(
                "Expected 25 Area 17 spike files."
            );
        }

        const double recording_duration_seconds = 540.0;

        snn::calculateDatasetStatistics(
            dataset,
            recording_duration_seconds
        );

        for (const auto& neuron : dataset.neurons)
        {
            std::cout << neuron.filename
                      << " | Spikes: "
                      << neuron.timestamps.size()
                      << " | Firing rate: "
                      << neuron.firing_rate_hz
                      << " Hz\n";
        }

        std::cout << "\nTotal spikes: "
                  << dataset.total_spikes << '\n';

        std::cout << "Earliest observed spike: "
                  << dataset.earliest_spike_microseconds
                  << " microseconds\n";

        std::cout << "Latest observed spike: "
                  << dataset.latest_spike_microseconds
                  << " microseconds\n";

        std::cout << "Approximate recording duration: "
                  << dataset.recording_duration_seconds
                  << " seconds\n";

        std::cout << "Average population firing rate: "
                  << dataset.population_firing_rate_hz
                  << " Hz per neuron\n";

        if (dataset.total_spikes != 30145)
        {
            throw std::runtime_error(
                "Unexpected Area 17 total spike count."
            );
        }

        const double expected_rate =
            30145.0 / (25.0 * recording_duration_seconds);

        if (std::abs(
                dataset.population_firing_rate_hz -
                expected_rate
            ) > 1e-9)
        {
            throw std::runtime_error(
                "Population firing-rate calculation failed."
            );
        }

        const std::size_t converted_step =
            snn::timestampToTimeStep(1000000, 0.001);

        if (converted_step != 1000)
        {
            throw std::runtime_error(
                "Timestamp conversion test failed."
            );
        }

        std::cout << "\nTimestamp conversion test: PASSED\n";
        std::cout << "Dataset statistics test: PASSED\n";
        std::cout << "Dataset loading test: PASSED\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "\nTEST FAILED: "
                  << error.what() << '\n';

        return 1;
    }

    return 0;
}
