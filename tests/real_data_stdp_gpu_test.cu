#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common_types.hpp"
#include "connectivity.hpp"
#include "synaptic_events.hpp"
#include "dataset_loader.hpp"
#include "stdp_gpu.hpp"


namespace
{
    void checkCuda(cudaError_t err, const char* msg)
    {
        if (err != cudaSuccess)
        {
            throw std::runtime_error(
                std::string(msg) + ": " + cudaGetErrorString(err));
        }
    }

    void runDatasetGPUBenchmark(
        const std::string& label,
        const std::string& dataset_directory,
        double recording_duration_seconds,
        std::size_t repetitions)
    {
        std::cerr << "stage1_load_start\n"; snn::RealDataset dataset = snn::loadSpikeDataset(dataset_directory); std::cerr << "stage1_load_ok\n";
        snn::calculateDatasetStatistics(dataset, recording_duration_seconds);

        const std::size_t neuron_count = dataset.neurons.size();
        if (neuron_count == 0)
        {
            throw std::runtime_error("The dataset contains no neurons.");
        }

        const double simulation_step_seconds = 0.00001;
        std::cerr << "stage2_convert_start\n"; std::vector<snn::SpikeEvent> events =
            snn::convertDatasetToSpikeEvents(dataset, simulation_step_seconds);

        for (auto& n : dataset.neurons) { std::vector<std::int64_t>().swap(n.timestamps); }
        if (events.empty())
        {
            throw std::runtime_error("The dataset contains no spike events.");
        }

        std::vector<snn::SynapticConnection> connections;
        connections.reserve(neuron_count);
        for (std::size_t neuron = 0; neuron < neuron_count; ++neuron)
        {
            const std::size_t next = (neuron + 1) % neuron_count;
            connections.push_back({neuron, next, 0.5f});
        }

        snn::CSRConnectivity base_csr = snn::buildCSR(neuron_count, connections);
        snn::ConnectivityMapping base_mapping = snn::convertCSRtoCSC(base_csr, neuron_count);
        const std::vector<float> initial_weights = base_csr.weights;

        snn::STDPParams params;
        params.a_plus = 0.01f;
        params.a_minus = 0.012f;
        params.tau_plus = 20.0f;
        params.tau_minus = 20.0f;
        params.w_min = 0.0f;
        params.w_max = 1.0f;

        const int threads_per_block = 256;
        const int max_events = static_cast<int>(neuron_count * 4 + 64);

        snn::DeviceCSR dev_csr{};
        snn::DeviceCSC dev_csc{};
        checkCuda(snn::uploadCSRToDevice(base_csr, dev_csr), "uploadCSRToDevice failed");
        checkCuda(snn::uploadCSCToDevice(base_mapping.csc, dev_csc), "uploadCSCToDevice failed");

        if (!base_mapping.csc_to_csr.empty())
        {
            std::vector<int> h_csc_to_csr(base_mapping.csc_to_csr.size());
            for (std::size_t i = 0; i < base_mapping.csc_to_csr.size(); ++i)
            {
                h_csc_to_csr[i] = static_cast<int>(base_mapping.csc_to_csr[i]);
            }
            checkCuda(
                cudaMemcpy(
                    dev_csc.d_csc_to_csr,
                    h_csc_to_csr.data(),
                    h_csc_to_csr.size() * sizeof(int),
                    cudaMemcpyHostToDevice),
                "cudaMemcpy d_csc_to_csr failed");
        }

        float* d_x_pre = nullptr;
        float* d_x_post = nullptr;
        int* d_active_spike_ids = nullptr;
        snn::SynapticEventRecord* d_events = nullptr;
        int* d_event_count = nullptr;

        checkCuda(cudaMalloc(&d_x_pre, neuron_count * sizeof(float)), "cudaMalloc d_x_pre failed");
        checkCuda(cudaMalloc(&d_x_post, neuron_count * sizeof(float)), "cudaMalloc d_x_post failed");
        checkCuda(
            cudaMalloc(&d_active_spike_ids, neuron_count * sizeof(int)),
            "cudaMalloc d_active_spike_ids failed");
        checkCuda(
            cudaMalloc(&d_events, static_cast<std::size_t>(max_events) * sizeof(snn::SynapticEventRecord)),
            "cudaMalloc d_events failed");
        checkCuda(cudaMalloc(&d_event_count, sizeof(int)), "cudaMalloc d_event_count failed");

        cudaEvent_t start_event{};
        cudaEvent_t stop_event{};
        checkCuda(cudaEventCreate(&start_event), "cudaEventCreate start failed");
        checkCuda(cudaEventCreate(&stop_event), "cudaEventCreate stop failed");

        std::size_t duplicate_events_collapsed = 0;
        std::vector<float> final_weights(base_csr.weights.size(), 0.0f);
        std::vector<double> run_times_ms;
        run_times_ms.reserve(repetitions);

        try
        {
            for (std::size_t run = 1; run <= repetitions; ++run)
            {
                checkCuda(
                    cudaMemcpy(
                        dev_csr.d_weights,
                        initial_weights.data(),
                        initial_weights.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
                    "cudaMemcpy initial weights failed");
                checkCuda(cudaMemset(d_x_pre, 0, neuron_count * sizeof(float)), "cudaMemset d_x_pre failed");
                checkCuda(cudaMemset(d_x_post, 0, neuron_count * sizeof(float)), "cudaMemset d_x_post failed");
                checkCuda(cudaDeviceSynchronize(), "pre-run sync failed");

                duplicate_events_collapsed = 0;

                checkCuda(cudaEventRecord(start_event, 0), "cudaEventRecord start failed");

                std::size_t event_index = 0;
                bool first_event_group = true;
                std::size_t previous_step = 0;

                while (event_index < events.size())
                {
                    const std::size_t current_step = events[event_index].time_step;
                    std::vector<int> spiking_neurons;

                    while (event_index < events.size() &&
                           events[event_index].time_step == current_step)
                    {
                        const int neuron_id = static_cast<int>(events[event_index].neuron_id);
                        if (spiking_neurons.empty() || spiking_neurons.back() != neuron_id)
                        {
                            spiking_neurons.push_back(neuron_id);
                        }
                        else
                        {
                            ++duplicate_events_collapsed;
                        }
                        ++event_index;
                    }

                    double elapsed_seconds = 0.0;
                    if (first_event_group)
                    {
                        elapsed_seconds =
                            static_cast<double>(current_step) * simulation_step_seconds;
                        first_event_group = false;
                    }
                    else
                    {
                        if (current_step < previous_step)
                        {
                            throw std::runtime_error("Spike events are not chronologically sorted.");
                        }
                        elapsed_seconds =
                            static_cast<double>(current_step - previous_step) *
                            simulation_step_seconds;
                    }

                    if (elapsed_seconds <= 0.0)
                    {
                        throw std::runtime_error("Non-positive elapsed time between spike groups.");
                    }

                    const float dt_step = static_cast<float>(elapsed_seconds);
                    checkCuda(
                        snn::decaySTDPTracesGPU(
                            d_x_pre,
                            d_x_post,
                            static_cast<int>(neuron_count),
                            dt_step,
                            params.tau_plus,
                            params.tau_minus,
                            threads_per_block),
                        "decaySTDPTracesGPU failed");

                    const int active_count = static_cast<int>(spiking_neurons.size());
                    checkCuda(
                        cudaMemcpy(
                            d_active_spike_ids,
                            spiking_neurons.data(),
                            static_cast<std::size_t>(active_count) * sizeof(int),
                            cudaMemcpyHostToDevice),
                        "cudaMemcpy active spikes failed");

                    checkCuda(cudaMemset(d_event_count, 0, sizeof(int)), "cudaMemset d_event_count failed");

                    checkCuda(
                        snn::processActiveSpikesGPU(
                            dev_csr,
                            dev_csc,
                            d_active_spike_ids,
                            active_count,
                            d_x_pre,
                            d_x_post,
                            params.a_plus,
                            params.a_minus,
                            d_events,
                            d_event_count,
                            max_events,
                            threads_per_block),
                        "processActiveSpikesGPU failed");

                    int h_event_count = 0;
                    checkCuda(
                        cudaMemcpy(
                            &h_event_count,
                            d_event_count,
                            sizeof(int),
                            cudaMemcpyDeviceToHost),
                        "cudaMemcpy event_count failed");

                    if (h_event_count > max_events)
                    {
                        throw std::runtime_error("Exceeded max_events buffer on GPU.");
                    }

                    if (h_event_count > 0)
                    {
                        checkCuda(
                            snn::applySTDPWeightUpdatesGPU(
                                d_events,
                                h_event_count,
                                dev_csr.d_weights,
                                dev_csr.connection_count,
                                params.w_min,
                                params.w_max,
                                threads_per_block),
                            "applySTDPWeightUpdatesGPU failed");
                    }

                    checkCuda(
                        snn::incrementSTDPTracesGPU(
                            d_x_pre,
                            d_x_post,
                            d_active_spike_ids,
                            active_count,
                            1.0f,
                            1.0f,
                            threads_per_block),
                        "incrementSTDPTracesGPU failed");

                    previous_step = current_step;
                }

                checkCuda(cudaEventRecord(stop_event, 0), "cudaEventRecord stop failed");
                checkCuda(cudaEventSynchronize(stop_event), "cudaEventSynchronize stop failed");

                float elapsed_gpu_ms = 0.0f;
                checkCuda(
                    cudaEventElapsedTime(&elapsed_gpu_ms, start_event, stop_event),
                    "cudaEventElapsedTime failed");

                const double elapsed_ms = static_cast<double>(elapsed_gpu_ms);
                run_times_ms.push_back(elapsed_ms);
                std::cout << std::flush; std::cout << "Run " << run << ": " << elapsed_ms << " ms\n";
            }

            checkCuda(
                cudaMemcpy(
                    final_weights.data(),
                    dev_csr.d_weights,
                    final_weights.size() * sizeof(float),
                    cudaMemcpyDeviceToHost),
                "cudaMemcpy final weights failed");
        }
        catch (...)
        {
            cudaEventDestroy(start_event);
            cudaEventDestroy(stop_event);
            cudaFree(d_event_count);
            cudaFree(d_events);
            cudaFree(d_active_spike_ids);
            cudaFree(d_x_post);
            cudaFree(d_x_pre);
            snn::freeDeviceCSC(dev_csc);
            snn::freeDeviceCSR(dev_csr);
            throw;
        }

        cudaEventDestroy(start_event);
        cudaEventDestroy(stop_event);
        cudaFree(d_event_count);
        cudaFree(d_events);
        cudaFree(d_active_spike_ids);
        cudaFree(d_x_post);
        cudaFree(d_x_pre);
        snn::freeDeviceCSC(dev_csc);
        snn::freeDeviceCSR(dev_csr);

        double sum_ms = 0.0;
        double min_ms = run_times_ms.front();
        double max_ms = run_times_ms.front();
        for (double t : run_times_ms)
        {
            sum_ms += t;
            if (t < min_ms) min_ms = t;
            if (t > max_ms) max_ms = t;
        }
        const double avg_ms = sum_ms / static_cast<double>(run_times_ms.size());

        double sq_diff_sum = 0.0;
        for (double t : run_times_ms)
        {
            const double diff = t - avg_ms;
            sq_diff_sum += diff * diff;
        }
        const double stddev_ms =
            std::sqrt(sq_diff_sum / static_cast<double>(run_times_ms.size()));

        std::size_t increased_weights = 0;
        std::size_t decreased_weights = 0;
        std::size_t unchanged_weights = 0;

        for (std::size_t i = 0; i < final_weights.size(); ++i)
        {
            const float weight = final_weights[i];
            if (!std::isfinite(weight) ||
                weight < params.w_min ||
                weight > params.w_max)
            {
                throw std::runtime_error("Invalid learned synaptic weight.");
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

        std::cout << std::flush; std::cout << "\nCRCNS REAL-DATA STDP GPU BENCHMARK\n";
        std::cout << std::flush; std::cout << "----------------------------------\n";
        std::cout << std::flush; std::cout << "Dataset: " << label << "\n";
        std::cout << std::flush; std::cout << "Neurons: " << neuron_count << "\n";
        std::cout << std::flush; std::cout << "Recorded spike events: " << events.size() << "\n";
        std::cout << std::flush; std::cout << "Simulation timestep: " << simulation_step_seconds << " seconds\n";
        std::cout << std::flush; std::cout << "Duplicate events collapsed within timestep: "
                  << duplicate_events_collapsed << "\n";
        std::cout << std::flush; std::cout << "Synaptic connections: " << final_weights.size() << "\n";
        std::cout << std::flush; std::cout << "Benchmark repetitions: " << repetitions << "\n\n";

        std::cout << std::flush; std::cout << "GPU Benchmark Statistics:\n";
        std::cout << std::flush; std::cout << "Average execution time: " << avg_ms << " ms\n";
        std::cout << std::flush; std::cout << "Minimum execution time: " << min_ms << " ms\n";
        std::cout << std::flush; std::cout << "Maximum execution time: " << max_ms << " ms\n";
        std::cout << std::flush; std::cout << "Standard deviation: " << stddev_ms << " ms\n\n";

        std::cout << std::flush; std::cout << "Weight change summary (final run):\n";
        std::cout << std::flush; std::cout << "Increased weights: " << increased_weights << "\n";
        std::cout << std::flush; std::cout << "Decreased weights: " << decreased_weights << "\n";
        std::cout << std::flush; std::cout << "Unchanged weights: " << unchanged_weights << "\n\n";

        std::cout << std::flush; std::cout << "Learned weights (final run):\n";
        for (std::size_t source = 0; source < neuron_count; ++source)
        {
            for (std::size_t i = base_csr.row_offsets[source];
                 i < base_csr.row_offsets[source + 1];
                 ++i)
            {
                const std::size_t destination = base_csr.column_indices[i];
                std::cout << std::flush; std::cout << source << " -> " << destination
                          << " | Initial: " << initial_weights[i]
                          << " | Final: " << final_weights[i]
                          << " | Change: " << (final_weights[i] - initial_weights[i]) << "\n";
            }
        }

        std::cout << std::flush; std::cout << "\nWeight bounds validation: PASSED\n";
        std::cout << std::flush; std::cout << repetitions << "-run GPU benchmark: PASSED\n\n";
    }
}

int main()
{
    try
    {
        /*
        runDatasetGPUBenchmark(
            "CRCNS v1v2-1 (Driven V1/V2)",
            "C:/Users/bhava/PP-CPU/data/v1v2-1/spk_v1v2/driven",
            1.28,
            15);
        */
        runDatasetGPUBenchmark(
            "CRCNS PVC-3 Area 17",
            "D:/datasetspvc-3/crcns_pvc3_cat_recordings/spont_activity/spike_data_area17",
            540.0,
            15);
        runDatasetGPUBenchmark(
            "CRCNS PVC-3 Area 18",
            "D:/datasetspvc-3/crcns_pvc3_cat_recordings/spont_activity/spike_data_area18",
            540.0,
            15);
    }
    catch (const std::exception& error)
    {
        std::cerr << "\nTEST FAILED: " << error.what() << "\n";
        return 1;
    }

    return 0;
}