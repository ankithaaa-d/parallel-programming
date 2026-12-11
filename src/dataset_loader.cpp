
#include "dataset_loader.hpp"
#include "network_simulator.hpp"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <queue>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <limits>
#include <utility>

namespace snn
{
    namespace
    {
        // Read one little-endian signed 64-bit integer.
        bool readLittleEndianInt64(
            std::ifstream& file,
            std::int64_t& value
        )
        {
            unsigned char bytes[8];

            file.read(
                reinterpret_cast<char*>(bytes),
                sizeof(bytes)
            );

            if (file.gcount() == 0 && file.eof())
            {
                return false;
            }

            if (file.gcount() != 8)
            {
                throw std::runtime_error(
                    "Incomplete 64-bit timestamp in spike file."
                );
            }

            std::uint64_t raw = 0;

            for (int i = 0; i < 8; ++i)
            {
                raw |=
                    static_cast<std::uint64_t>(bytes[i])
                    << (8 * i);
            }

            value = static_cast<std::int64_t>(raw);

            return true;
        }
    }

    RealDataset loadSpikeDataset(
        const std::filesystem::path& directory
    )
    {
        if (!std::filesystem::exists(directory) ||
            !std::filesystem::is_directory(directory))
        {
            throw std::invalid_argument(
                "Spike dataset directory does not exist."
            );
        }

        RealDataset dataset;

        for (const auto& entry :
             std::filesystem::directory_iterator(directory))
        {
            if (!entry.is_regular_file() ||
                entry.path().extension() != ".spk")
            {
                continue;
            }

            NeuronSpikeTrain neuron;

            neuron.filename = entry.path().filename().string();

            std::ifstream file(
                entry.path(),
                std::ios::binary
            );

            if (!file.is_open())
            {
                throw std::runtime_error(
                    "Could not open spike file: " +
                    neuron.filename
                );
            }

            std::int64_t timestamp = 0;

            while (readLittleEndianInt64(file, timestamp))
            {
                if (timestamp < 0)
                {
                    throw std::runtime_error(
                        "Negative spike timestamp in: " +
                        neuron.filename
                    );
                }

                if (!neuron.timestamps.empty() &&
                    timestamp < neuron.timestamps.back())
                {
                    throw std::runtime_error(
                        "Spike timestamps are not sorted in: " +
                        neuron.filename
                    );
                }

                neuron.timestamps.push_back(timestamp);
            }

            dataset.neurons.push_back(
                std::move(neuron)
            );
        }

        // Keep files in predictable filename order.
        std::cerr << "stage2_loop_done_sort_start\n";
        std::sort(
            dataset.neurons.begin(),
            dataset.neurons.end(),
            [](const NeuronSpikeTrain& a,
               const NeuronSpikeTrain& b)
            {
                return a.filename < b.filename;
            }
        );

        if (dataset.neurons.empty())
        {
            throw std::runtime_error(
                "No .spk files found in dataset directory."
            );
        }

        return dataset;
    }
        std::vector<SpikeEvent> convertDatasetToSpikeEvents(
        RealDataset& dataset,
        double simulation_step_seconds
    )
    {
        if (!std::isfinite(simulation_step_seconds) ||
            simulation_step_seconds <= 0.0)
        {
            throw std::invalid_argument(
                "Simulation time step must be positive and finite."
            );
        }

        std::size_t total_spikes = 0;
        for (const auto& neuron : dataset.neurons)
        {
            total_spikes += neuron.timestamps.size();
        }

        constexpr std::uint64_t kNeuronMask = (1ULL << 20) - 1ULL;
        const std::size_t num_neurons = dataset.neurons.size();

        std::vector<std::uint64_t> packed_events;
        if (total_spikes > 0)
        {
            try
            {
                packed_events.reserve(total_spikes);
            }
            catch (const std::bad_alloc&)
            {
            }
        }

        for (std::size_t neuron_id = 0; neuron_id < num_neurons; ++neuron_id)
        {
            if (static_cast<std::uint64_t>(neuron_id) > kNeuronMask)
            {
                throw std::overflow_error("neuron_id exceeds 20-bit packed sort range.");
            }

            auto& ts = dataset.neurons[neuron_id].timestamps;
            for (const std::int64_t timestamp : ts)
            {
                const std::size_t time_step =
                    timestampToTimeStep(timestamp, simulation_step_seconds);
                const std::uint64_t key =
                    (static_cast<std::uint64_t>(time_step) << 20) |
                    static_cast<std::uint64_t>(neuron_id);
                packed_events.push_back(key);
            }
            std::vector<std::int64_t>().swap(ts);
        }

        std::sort(packed_events.begin(), packed_events.end());

        const char* tmp_path = "snn_events_stream.bin";
        std::FILE* out = std::fopen(tmp_path, "wb");
        if (!out)
        {
            throw std::runtime_error("Failed to open temporary spike event file.");
        }

        const std::size_t count = packed_events.size();
        const std::size_t written =
            count > 0 ? std::fwrite(packed_events.data(), sizeof(std::uint64_t), count, out) : 0;
        std::fclose(out);
        std::vector<std::uint64_t>().swap(packed_events);

        if (written != count)
        {
            std::remove(tmp_path);
            throw std::runtime_error("Failed to write spike events to temporary file.");
        }

        std::FILE* in = std::fopen(tmp_path, "rb");
        if (!in)
        {
            std::remove(tmp_path);
            throw std::runtime_error("Failed to open temporary spike event file for reading.");
        }

        std::vector<SpikeEvent> events;
        constexpr std::size_t kChunk = 65536;
        std::vector<std::uint64_t> buf(kChunk);

        try
        {
            while (true)
            {
                const std::size_t got = std::fread(buf.data(), sizeof(std::uint64_t), kChunk, in);
                if (got == 0)
                {
                    break;
                }
                for (std::size_t i = 0; i < got; ++i)
                {
                    const std::uint64_t key = buf[i];
                    const std::size_t time_step = static_cast<std::size_t>(key >> 20);
                    const std::size_t neuron_id = static_cast<std::size_t>(key & kNeuronMask);
                    events.push_back({neuron_id, time_step});
                }
            }
        }
        catch (...)
        {
            std::fclose(in);
            std::remove(tmp_path);
            throw;
        }

        std::fclose(in);
        std::remove(tmp_path);
        return events;
    }

    void calculateDatasetStatistics(
        RealDataset& dataset,
        double recording_duration_seconds
    )
    {
        if (!std::isfinite(recording_duration_seconds) ||
            recording_duration_seconds <= 0.0)
        {
            throw std::invalid_argument(
                "Recording duration must be positive and finite."
            );
        }

        if (dataset.neurons.empty())
        {
            throw std::invalid_argument(
                "Dataset contains no neurons."
            );
        }

        dataset.total_spikes = 0;
        dataset.earliest_spike_microseconds = 0;
        dataset.latest_spike_microseconds = 0;

        bool found_spike = false;

        for (auto& neuron : dataset.neurons)
        {
            const std::size_t spike_count =
                neuron.timestamps.size();

            if (spike_count >
                std::numeric_limits<std::size_t>::max() -
                dataset.total_spikes)
            {
                throw std::overflow_error(
                    "Total spike count overflow."
                );
            }

            dataset.total_spikes += spike_count;

            neuron.firing_rate_hz =
                static_cast<double>(spike_count) /
                recording_duration_seconds;

            for (const std::int64_t timestamp :
                 neuron.timestamps)
            {
                if (!found_spike)
                {
                    dataset.earliest_spike_microseconds =
                        timestamp;

                    dataset.latest_spike_microseconds =
                        timestamp;

                    found_spike = true;
                }
                else
                {
                    dataset.earliest_spike_microseconds =
                        std::min(
                            dataset.earliest_spike_microseconds,
                            timestamp
                        );

                    dataset.latest_spike_microseconds =
                        std::max(
                            dataset.latest_spike_microseconds,
                            timestamp
                        );
                }
            }
        }

        dataset.recording_duration_seconds =
            recording_duration_seconds;

        dataset.population_firing_rate_hz =
            static_cast<double>(dataset.total_spikes) /
            (
                static_cast<double>(dataset.neurons.size()) *
                recording_duration_seconds
            );
    }

    std::size_t timestampToTimeStep(
        std::int64_t timestamp_microseconds,
        double simulation_step_seconds
    )
    {
        if (timestamp_microseconds < 0)
        {
            throw std::invalid_argument(
                "Timestamp cannot be negative."
            );
        }

        if (!std::isfinite(simulation_step_seconds) ||
            simulation_step_seconds <= 0.0)
        {
            throw std::invalid_argument(
                "Simulation time step must be positive and finite."
            );
        }

        const double timestamp_seconds =
            static_cast<double>(timestamp_microseconds) * 1e-6;

        const double step =
            timestamp_seconds / simulation_step_seconds;

        if (step >
            static_cast<double>(
                std::numeric_limits<std::size_t>::max()
            ))
        {
            throw std::overflow_error(
                "Timestamp exceeds simulation timestep range."
            );
        }

        return static_cast<std::size_t>(
            std::llround(step)
        );
    }
}
