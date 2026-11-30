
#ifndef DATASET_LOADER_HPP
#define DATASET_LOADER_HPP

#include <cstdint>
#include <filesystem>
#include <vector>
#include <cstddef>
#include <string>
#include <cstdint>
#include "common_types.hpp"

namespace snn
{
    struct NeuronSpikeTrain
    {
        std::string filename;
        std::vector<std::int64_t> timestamps;

        double firing_rate_hz = 0.0;
    };

    struct RealDataset
    {
        std::vector<NeuronSpikeTrain> neurons;

        std::size_t total_spikes = 0;

        std::int64_t earliest_spike_microseconds = 0;
        std::int64_t latest_spike_microseconds = 0;

        double recording_duration_seconds = 0.0;
        double population_firing_rate_hz = 0.0;
    };

    // Load all .spk files from a recording directory.
    // Timestamps are retained in their original microsecond units.
    RealDataset loadSpikeDataset(
        const std::filesystem::path& directory
    );
        // Convert recorded spike timestamps into simulation events.
    std::vector<SpikeEvent> convertDatasetToSpikeEvents(
        const RealDataset& dataset,
        double simulation_step_seconds
    );

    // Calculate recording statistics using the actual
    // recording duration in seconds.
    void calculateDatasetStatistics(
        RealDataset& dataset,
        double recording_duration_seconds
    );

    // Convert a timestamp in microseconds into a simulation timestep.
    std::size_t timestampToTimeStep(
        std::int64_t timestamp_microseconds,
        double simulation_step_seconds
    );
}

#endif
