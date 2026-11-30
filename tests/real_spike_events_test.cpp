
#include "dataset_loader.hpp"

#include <iostream>
#include <stdexcept>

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
        snn::calculateDatasetStatistics(dataset, 540.0);

        const double simulation_step_seconds = 0.001;

        std::vector<snn::SpikeEvent> events =
            snn::convertDatasetToSpikeEvents(
                dataset,
                simulation_step_seconds
            );

        std::cout << "CRCNS Real Spike Event Test\n";
        std::cout << "---------------------------\n";

        std::cout << "Neuron files: "
                  << dataset.neurons.size() << '\n';

        std::cout << "Original spike count: "
                  << dataset.total_spikes << '\n';

        std::cout << "Converted spike events: "
                  << events.size() << '\n';

        if (events.size() != 30145)
        {
            throw std::runtime_error(
                "Converted event count does not match original spikes."
            );
        }

        // Verify chronological ordering.
        for (std::size_t i = 1; i < events.size(); ++i)
        {
            if (events[i].time_step < events[i - 1].time_step)
            {
                throw std::runtime_error(
                    "Spike events are not sorted by timestep."
                );
            }
        }

        std::cout << "\nFirst 10 converted events:\n";

        for (std::size_t i = 0;
             i < 10 && i < events.size();
             ++i)
        {
            std::cout << "Neuron "
                      << events[i].neuron_id
                      << " | Timestep "
                      << events[i].time_step
                      << '\n';
        }

        std::cout << "\nSpike event conversion test: PASSED\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << "\nTEST FAILED: "
                  << error.what() << '\n';

        return 1;
    }

    return 0;
}
