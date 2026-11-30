#include "e2e_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace snn
{
    extern __global__ void neuronUpdateKernel(
        NeuronState* states,
        const NeuronParameters* parameters,
        const float* input_currents,
        int* spike_flags,
        std::size_t neuron_count,
        float time_step);

    extern cudaError_t compactSpikesInclusive(
        const int* d_spike_flags,
        int* d_prefix_sum,
        int* d_active_spike_ids,
        int* d_active_spike_count,
        int neuron_count,
        int threads_per_block);

    namespace
    {
        inline void setErr(std::string* msg, const std::string& text)
        {
            if (msg != nullptr)
            {
                *msg = text;
            }
        }

        std::string trim(const std::string& s)
        {
            const std::size_t first = s.find_first_not_of(" \t\r\n");
            if (first == std::string::npos)
            {
                return "";
            }
            const std::size_t last = s.find_last_not_of(" \t\r\n");
            return s.substr(first, last - first + 1);
        }

        bool parseSizeTList(const std::string& line, std::vector<std::size_t>& out)
        {
            out.clear();
            std::stringstream ss(line);
            std::string token;
            while (std::getline(ss, token, ','))
            {
                const std::string t = trim(token);
                if (t.empty())
                {
                    continue;
                }
                out.push_back(static_cast<std::size_t>(std::stoull(t)));
            }
            return true;
        }

        bool parseFloatList(const std::string& line, std::vector<float>& out)
        {
            out.clear();
            std::stringstream ss(line);
            std::string token;
            while (std::getline(ss, token, ','))
            {
                const std::string t = trim(token);
                if (t.empty())
                {
                    continue;
                }
                out.push_back(std::stof(t));
            }
            return true;
        }
    } // namespace

    bool loadSimConfig(const std::string& path, E2EConfig& config, std::string* error_msg)
    {
        std::ifstream file(path);
        if (!file.is_open())
        {
            setErr(error_msg, "Failed to open sim_config file: " + path);
            return false;
        }

        std::string line;
        while (std::getline(file, line))
        {
            const std::string clean = trim(line);
            if (clean.empty() || clean[0] == '#')
            {
                continue;
            }

            std::size_t sep = clean.find('=');
            if (sep == std::string::npos)
            {
                sep = clean.find(':');
            }
            if (sep == std::string::npos)
            {
                continue;
            }

            const std::string key = trim(clean.substr(0, sep));
            const std::string val = trim(clean.substr(sep + 1));

            if (key == "num_neurons" || key == "neuron_count")
            {
                config.neuron_count = static_cast<std::size_t>(std::stoull(val));
            }
            else if (key == "num_steps" || key == "simulation_steps")
            {
                config.simulation_steps = static_cast<std::size_t>(std::stoull(val));
            }
            else if (key == "dt" || key == "time_step")
            {
                config.time_step = std::stof(val);
            }
            else if (key == "mode")
            {
                config.mode = std::stoi(val);
            }
            else if (key == "threads_per_block")
            {
                config.threads_per_block = std::stoi(val);
            }
            else if (key == "v_init")
            {
                config.initial_neuron_state.voltage = std::stof(val);
            }
            else if (key == "u_init")
            {
                config.initial_neuron_state.recovery = std::stof(val);
            }
            else if (key == "neuron_a")
            {
                config.default_neuron_params.a = std::stof(val);
            }
            else if (key == "neuron_b")
            {
                config.default_neuron_params.b = std::stof(val);
            }
            else if (key == "neuron_c")
            {
                config.default_neuron_params.c = std::stof(val);
            }
            else if (key == "neuron_d")
            {
                config.default_neuron_params.d = std::stof(val);
            }
            else if (key == "a_plus")
            {
                config.stdp_params.a_plus = std::stof(val);
            }
            else if (key == "a_minus")
            {
                config.stdp_params.a_minus = std::stof(val);
            }
            else if (key == "tau_pre" || key == "tau_plus")
            {
                config.stdp_params.tau_plus = std::stof(val);
            }
            else if (key == "tau_post" || key == "tau_minus")
            {
                config.stdp_params.tau_minus = std::stof(val);
            }
            else if (key == "w_min" || key == "min_weight")
            {
                config.stdp_params.w_min = std::stof(val);
            }
            else if (key == "w_max" || key == "max_weight")
            {
                config.stdp_params.w_max = std::stof(val);
            }
        }

        return true;
    }

    bool loadCSRGraph(const std::string& path, CSRConnectivity& csr, ConnectivityMapping* mapping, std::string* error_msg)
    {
        std::ifstream file(path);
        if (!file.is_open())
        {
            setErr(error_msg, "Failed to open csr_graph file: " + path);
            return false;
        }

        std::size_t n = 0;
        std::size_t e = 0;
        std::vector<std::size_t> row_offsets;
        std::vector<std::size_t> col_indices_raw;
        std::vector<float> weights;
        std::vector<std::size_t> csc_to_csr;

        std::string line;
        while (std::getline(file, line))
        {
            const std::string clean = trim(line);
            if (clean.empty() || clean[0] == '#')
            {
                continue;
            }

            std::size_t sep = clean.find('=');
            if (sep == std::string::npos)
            {
                sep = clean.find(':');
            }
            if (sep == std::string::npos)
            {
                continue;
            }

            const std::string key = trim(clean.substr(0, sep));
            const std::string val = trim(clean.substr(sep + 1));

            if (key == "num_neurons" || key == "neuron_count")
            {
                n = static_cast<std::size_t>(std::stoull(val));
            }
            else if (key == "num_edges" || key == "connection_count")
            {
                e = static_cast<std::size_t>(std::stoull(val));
            }
            else if (key == "row_offsets")
            {
                parseSizeTList(val, row_offsets);
            }
            else if (key == "col_indices" || key == "column_indices")
            {
                parseSizeTList(val, col_indices_raw);
            }
            else if (key == "weights")
            {
                parseFloatList(val, weights);
            }
            else if (key == "csc_to_csr")
            {
                parseSizeTList(val, csc_to_csr);
            }
        }

        if (n == 0 && !row_offsets.empty())
        {
            n = row_offsets.size() - 1;
        }
        if (e == 0 && !weights.empty())
        {
            e = weights.size();
        }

        if (row_offsets.size() != n + 1 || col_indices_raw.size() != e || weights.size() != e)
        {
            setErr(error_msg, "Invalid CSR dimensions in csr_graph file: " + path);
            return false;
        }

        csr.row_offsets = row_offsets;
        csr.column_indices.resize(e);
        for (std::size_t i = 0; i < e; ++i)
        {
            csr.column_indices[i] = static_cast<NeuronId>(col_indices_raw[i]);
        }
        csr.weights = weights;

        if (mapping != nullptr)
        {
            *mapping = convertCSRtoCSC(csr, n);
            if (!csc_to_csr.empty())
            {
                mapping->csc_to_csr = csc_to_csr;
            }
        }

        return true;
    }

    bool loadInputSpikesCSV(const std::string& path, std::vector<SpikeEvent>& spikes, std::string* error_msg)
    {
        std::ifstream file(path);
        if (!file.is_open())
        {
            setErr(error_msg, "Failed to open input_spikes CSV: " + path);
            return false;
        }

        spikes.clear();
        std::string line;
        while (std::getline(file, line))
        {
            const std::string clean = trim(line);
            if (clean.empty() || clean[0] == '#')
            {
                continue;
            }
            if (clean.find("neuron_id") != std::string::npos)
            {
                continue; // CSV header
            }

            std::stringstream ss(clean);
            std::string col_neuron, col_step;
            if (!std::getline(ss, col_neuron, ',') || !std::getline(ss, col_step, ','))
            {
                continue;
            }

            SpikeEvent ev;
            ev.neuron_id = static_cast<NeuronId>(std::stoull(trim(col_neuron)));
            ev.time_step = static_cast<TimeStep>(std::stoull(trim(col_step)));
            spikes.push_back(ev);
        }

        std::stable_sort(spikes.begin(), spikes.end(), [](const SpikeEvent& a, const SpikeEvent& b) {
            if (a.time_step != b.time_step)
            {
                return a.time_step < b.time_step;
            }
            return a.neuron_id < b.neuron_id;
        });

        return true;
    }

    bool saveOutputSpikesCSV(const std::string& path, const std::vector<SpikeEvent>& spikes, std::string* error_msg)
    {
        std::ofstream file(path);
        if (!file.is_open())
        {
            setErr(error_msg, "Failed to write output_spikes CSV: " + path);
            return false;
        }

        file << "neuron_id,time_step\n";
        for (const auto& sp : spikes)
        {
            file << sp.neuron_id << "," << sp.time_step << "\n";
        }
        return true;
    }

    bool saveFinalNeuronsCSV(const std::string& path, const std::vector<NeuronState>& states, std::string* error_msg)
    {
        std::ofstream file(path);
        if (!file.is_open())
        {
            setErr(error_msg, "Failed to write final_neurons CSV: " + path);
            return false;
        }

        file << "neuron_id,v,u\n";
        for (std::size_t i = 0; i < states.size(); ++i)
        {
            file << i << "," << states[i].voltage << "," << states[i].recovery << "\n";
        }
        return true;
    }

    bool saveFinalWeightsCSV(const std::string& path, const CSRConnectivity& csr, const std::vector<float>& weights, std::string* error_msg)
    {
        std::ofstream file(path);
        if (!file.is_open())
        {
            setErr(error_msg, "Failed to write final_weights CSV: " + path);
            return false;
        }

        file << "edge_idx,src,dst,weight\n";
        const std::size_t n = csr.neuron_count();
        const std::size_t e = weights.size();
        std::size_t src = 0;
        for (std::size_t edge = 0; edge < e; ++edge)
        {
            while (src + 1 < csr.row_offsets.size() && edge >= csr.row_offsets[src + 1])
            {
                ++src;
            }
            const std::size_t dst = (edge < csr.column_indices.size()) ? csr.column_indices[edge] : 0;
            const std::size_t safe_src = (src < n) ? src : 0;
            file << edge << "," << safe_src << "," << dst << "," << weights[edge] << "\n";
        }
        return true;
    }

    cudaError_t runE2EGPU(const E2EInputs& inputs, E2EOutputs& outputs, std::string* error_msg)
    {
        const E2EConfig& cfg = inputs.config;
        const int num_neurons = static_cast<int>(cfg.neuron_count);
        const int num_connections = static_cast<int>(inputs.csr.weights.size());
        const int tpb = (cfg.threads_per_block > 0) ? cfg.threads_per_block : 256;

        if (num_neurons <= 0)
        {
            setErr(error_msg, "neuron_count must be greater than 0");
            return cudaErrorInvalidValue;
        }

        std::vector<NeuronState> h_states = inputs.initial_states;
        if (h_states.size() != cfg.neuron_count)
        {
            h_states.assign(cfg.neuron_count, cfg.initial_neuron_state);
        }

        std::vector<NeuronParameters> h_params = inputs.neuron_params;
        if (h_params.size() != cfg.neuron_count)
        {
            h_params.assign(cfg.neuron_count, cfg.default_neuron_params);
        }

        CSRConnectivity host_csr = inputs.csr;
        if (host_csr.row_offsets.size() != cfg.neuron_count + 1)
        {
            host_csr.row_offsets.assign(cfg.neuron_count + 1, 0);
        }

        ConnectivityMapping host_mapping = inputs.mapping;
        if (host_mapping.csc.column_offsets.size() != cfg.neuron_count + 1 ||
            host_mapping.csc_to_csr.size() != host_csr.weights.size())
        {
            host_mapping = convertCSRtoCSC(host_csr, cfg.neuron_count);
        }

        std::unordered_map<std::size_t, std::vector<int>> spikes_by_step;
        spikes_by_step.reserve(inputs.input_spikes.size() / 4 + 1);
        for (const auto& sp : inputs.input_spikes)
        {
            if (sp.neuron_id < cfg.neuron_count)
            {
                spikes_by_step[static_cast<std::size_t>(sp.time_step)].push_back(static_cast<int>(sp.neuron_id));
            }
        }

        DeviceCSR dev_csr{};
        DeviceCSC dev_csc{};
        cudaError_t err = cudaSuccess;
        if (num_connections > 0)
        {
            err = uploadCSRToDevice(host_csr, dev_csr);
            if (err != cudaSuccess)
            {
                setErr(error_msg, "uploadCSRToDevice failed");
                return err;
            }
            err = uploadCSCToDevice(host_mapping.csc, dev_csc);
            if (err != cudaSuccess)
            {
                freeDeviceCSR(dev_csr);
                setErr(error_msg, "uploadCSCToDevice failed");
                return err;
            }
        }
        else
        {
            dev_csr.neuron_count = num_neurons;
            dev_csc.neuron_count = num_neurons;
        }

        NeuronState* d_states = nullptr;
        NeuronParameters* d_params = nullptr;
        float* d_ext_current = nullptr;
        float* d_syn_current = nullptr;
        float* d_total_current = nullptr;
        int* d_spike_flags = nullptr;
        int* d_prefix_sum = nullptr;
        int* d_active_spike_ids = nullptr;
        int* d_active_spike_count = nullptr;
        float* d_x_pre = nullptr;
        float* d_x_post = nullptr;
        SynapticEventRecord* d_events = nullptr;
        int* d_event_count = nullptr;

        const std::size_t max_active_spikes = static_cast<std::size_t>(num_neurons) + inputs.input_spikes.size() + 1;
        const std::size_t max_events = std::max<std::size_t>(
            1024,
            max_active_spikes * static_cast<std::size_t>(std::max(1, num_connections)) * 2 + 16);

        auto cleanup = [&]() {
            if (d_states) cudaFree(d_states);
            if (d_params) cudaFree(d_params);
            if (d_ext_current) cudaFree(d_ext_current);
            if (d_syn_current) cudaFree(d_syn_current);
            if (d_total_current) cudaFree(d_total_current);
            if (d_spike_flags) cudaFree(d_spike_flags);
            if (d_prefix_sum) cudaFree(d_prefix_sum);
            if (d_active_spike_ids) cudaFree(d_active_spike_ids);
            if (d_active_spike_count) cudaFree(d_active_spike_count);
            if (d_x_pre) cudaFree(d_x_pre);
            if (d_x_post) cudaFree(d_x_post);
            if (d_events) cudaFree(d_events);
            if (d_event_count) cudaFree(d_event_count);
            if (num_connections > 0)
            {
                freeDeviceCSC(dev_csc);
                freeDeviceCSR(dev_csr);
            }
        };

        err = cudaMalloc(&d_states, cfg.neuron_count * sizeof(NeuronState));
        if (err == cudaSuccess) err = cudaMalloc(&d_params, cfg.neuron_count * sizeof(NeuronParameters));
        if (err == cudaSuccess) err = cudaMalloc(&d_ext_current, cfg.neuron_count * sizeof(float));
        if (err == cudaSuccess) err = cudaMalloc(&d_syn_current, cfg.neuron_count * sizeof(float));
        if (err == cudaSuccess) err = cudaMalloc(&d_total_current, cfg.neuron_count * sizeof(float));
        if (err == cudaSuccess) err = cudaMalloc(&d_spike_flags, cfg.neuron_count * sizeof(int));
        if (err == cudaSuccess) err = cudaMalloc(&d_prefix_sum, cfg.neuron_count * sizeof(int));
        if (err == cudaSuccess) err = cudaMalloc(&d_active_spike_ids, max_active_spikes * sizeof(int));
        if (err == cudaSuccess) err = cudaMalloc(&d_active_spike_count, sizeof(int));
        if (err == cudaSuccess) err = cudaMalloc(&d_x_pre, cfg.neuron_count * sizeof(float));
        if (err == cudaSuccess) err = cudaMalloc(&d_x_post, cfg.neuron_count * sizeof(float));
        if (err == cudaSuccess) err = cudaMalloc(&d_events, max_events * sizeof(SynapticEventRecord));
        if (err == cudaSuccess) err = cudaMalloc(&d_event_count, sizeof(int));

        if (err != cudaSuccess)
        {
            cleanup();
            setErr(error_msg, "Device allocation failed in runE2EGPU");
            return err;
        }

        err = cudaMemcpy(d_states, h_states.data(), cfg.neuron_count * sizeof(NeuronState), cudaMemcpyHostToDevice);
        if (err == cudaSuccess) err = cudaMemcpy(d_params, h_params.data(), cfg.neuron_count * sizeof(NeuronParameters), cudaMemcpyHostToDevice);
        if (err == cudaSuccess) err = cudaMemset(d_syn_current, 0, cfg.neuron_count * sizeof(float));
        if (err == cudaSuccess) err = cudaMemset(d_x_pre, 0, cfg.neuron_count * sizeof(float));
        if (err == cudaSuccess) err = cudaMemset(d_x_post, 0, cfg.neuron_count * sizeof(float));

        if (err != cudaSuccess)
        {
            cleanup();
            setErr(error_msg, "Initial host-to-device copy failed");
            return err;
        }

        cudaEvent_t start_ev{}, stop_ev{};
        cudaEventCreate(&start_ev);
        cudaEventCreate(&stop_ev);
        cudaEventRecord(start_ev);

        outputs.output_spikes.clear();
        const int blocks_neurons = (num_neurons + tpb - 1) / tpb;
        const float dt_ms = cfg.time_step * 1000.0f;

        for (std::size_t step = 0; step < cfg.simulation_steps; ++step)
        {
            err = decaySTDPTracesGPU(
                d_x_pre,
                d_x_post,
                num_neurons,
                dt_ms,
                cfg.stdp_params.tau_plus,
                cfg.stdp_params.tau_minus,
                tpb);
            if (err != cudaSuccess) break;

            std::vector<int> step_spikes;
            auto it = spikes_by_step.find(step);
            if (it != spikes_by_step.end())
            {
                step_spikes = it->second;
            }

            if (cfg.mode == static_cast<int>(E2ESimulationMode::STDPReplay))
            {
                int active_count = static_cast<int>(step_spikes.size());
                if (active_count > 0 && num_connections > 0)
                {
                    err = cudaMemcpy(
                        d_active_spike_ids,
                        step_spikes.data(),
                        static_cast<std::size_t>(active_count) * sizeof(int),
                        cudaMemcpyHostToDevice);
                    if (err != cudaSuccess) break;

                    err = processActiveSpikesGPU(
                        dev_csr,
                        dev_csc,
                        d_active_spike_ids,
                        active_count,
                        d_x_pre,
                        d_x_post,
                        cfg.stdp_params.a_plus,
                        cfg.stdp_params.a_minus,
                        d_events,
                        d_event_count,
                        static_cast<int>(max_events),
                        tpb);
                    if (err != cudaSuccess) break;

                    int ev_count = 0;
                    err = cudaMemcpy(&ev_count, d_event_count, sizeof(int), cudaMemcpyDeviceToHost);
                    if (err != cudaSuccess) break;

                    if (ev_count > 0)
                    {
                        err = applySTDPWeightUpdatesGPU(
                            d_events,
                            ev_count,
                            dev_csr.d_weights,
                            num_connections,
                            cfg.stdp_params.w_min,
                            cfg.stdp_params.w_max,
                            tpb);
                        if (err != cudaSuccess) break;
                    }

                    err = incrementSTDPTracesGPU(
                        d_x_pre,
                        d_x_post,
                        d_active_spike_ids,
                        active_count,
                        cfg.stdp_params.a_plus,
                        cfg.stdp_params.a_minus,
                        tpb);
                    if (err != cudaSuccess) break;

                    for (int nid : step_spikes)
                    {
                        outputs.output_spikes.push_back(SpikeEvent{static_cast<NeuronId>(nid), static_cast<TimeStep>(step)});
                    }
                }
            }
            else
            {
                std::vector<float> h_ext(cfg.neuron_count, 0.0f);
                if (step < inputs.external_currents.size() && inputs.external_currents[step].size() == cfg.neuron_count)
                {
                    h_ext = inputs.external_currents[step];
                }
                for (int nid : step_spikes)
                {
                    if (nid >= 0 && nid < num_neurons)
                    {
                        h_ext[static_cast<std::size_t>(nid)] += 20.0f;
                    }
                }

                err = cudaMemcpy(d_ext_current, h_ext.data(), cfg.neuron_count * sizeof(float), cudaMemcpyHostToDevice);
                if (err != cudaSuccess) break;

                std::vector<float> h_syn(cfg.neuron_count, 0.0f);
                if (num_connections > 0)
                {
                    err = cudaMemcpy(h_syn.data(), d_syn_current, cfg.neuron_count * sizeof(float), cudaMemcpyDeviceToHost);
                    if (err != cudaSuccess) break;
                }
                for (std::size_t i = 0; i < cfg.neuron_count; ++i)
                {
                    h_ext[i] += h_syn[i];
                }
                err = cudaMemcpy(d_total_current, h_ext.data(), cfg.neuron_count * sizeof(float), cudaMemcpyHostToDevice);
                if (err != cudaSuccess) break;

                neuronUpdateKernel<<<blocks_neurons, tpb>>>(
                    d_states,
                    d_params,
                    d_total_current,
                    d_spike_flags,
                    cfg.neuron_count,
                    cfg.time_step);
                err = cudaGetLastError();
                if (err != cudaSuccess) break;

                int active_count = 0;
                err = compactSpikesInclusive(
                    d_spike_flags,
                    d_prefix_sum,
                    d_active_spike_ids,
                    d_active_spike_count,
                    num_neurons,
                    tpb);
                if (err != cudaSuccess) break;

                err = cudaMemcpy(&active_count, d_active_spike_count, sizeof(int), cudaMemcpyDeviceToHost);
                if (err != cudaSuccess) break;

                err = cudaMemset(d_syn_current, 0, cfg.neuron_count * sizeof(float));
                if (err != cudaSuccess) break;

                if (active_count > 0)
                {
                    std::vector<int> h_active_ids(static_cast<std::size_t>(active_count));
                    err = cudaMemcpy(
                        h_active_ids.data(),
                        d_active_spike_ids,
                        static_cast<std::size_t>(active_count) * sizeof(int),
                        cudaMemcpyDeviceToHost);
                    if (err != cudaSuccess) break;

                    for (int nid : h_active_ids)
                    {
                        outputs.output_spikes.push_back(SpikeEvent{static_cast<NeuronId>(nid), static_cast<TimeStep>(step)});
                    }

                    if (num_connections > 0)
                    {
                        err = processActiveSpikesGPU(
                            dev_csr,
                            dev_csc,
                            d_active_spike_ids,
                            active_count,
                            d_x_pre,
                            d_x_post,
                            cfg.stdp_params.a_plus,
                            cfg.stdp_params.a_minus,
                            d_events,
                            d_event_count,
                            static_cast<int>(max_events),
                            tpb);
                        if (err != cudaSuccess) break;

                        int ev_count = 0;
                        err = cudaMemcpy(&ev_count, d_event_count, sizeof(int), cudaMemcpyDeviceToHost);
                        if (err != cudaSuccess) break;

                        if (ev_count > 0)
                        {
                            err = accumulatePostsynapticCurrentsGPU(
                                cfg.accumulation_strategy,
                                dev_csr,
                                dev_csc,
                                d_spike_flags,
                                d_events,
                                ev_count,
                                d_syn_current,
                                tpb);
                            if (err != cudaSuccess) break;

                            err = applySTDPWeightUpdatesGPU(
                                d_events,
                                ev_count,
                                dev_csr.d_weights,
                                num_connections,
                                cfg.stdp_params.w_min,
                                cfg.stdp_params.w_max,
                                tpb);
                            if (err != cudaSuccess) break;
                        }

                        err = incrementSTDPTracesGPU(
                            d_x_pre,
                            d_x_post,
                            d_active_spike_ids,
                            active_count,
                            cfg.stdp_params.a_plus,
                            cfg.stdp_params.a_minus,
                            tpb);
                        if (err != cudaSuccess) break;
                    }
                }
            }
        }

        cudaEventRecord(stop_ev);
        cudaEventSynchronize(stop_ev);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start_ev, stop_ev);
        outputs.elapsed_ms = ms;
        cudaEventDestroy(start_ev);
        cudaEventDestroy(stop_ev);

        if (err != cudaSuccess)
        {
            cleanup();
            setErr(error_msg, "Error during M6 simulation loop: " + std::string(cudaGetErrorString(err)));
            return err;
        }

        if (cfg.mode == static_cast<int>(E2ESimulationMode::STDPReplay))
        {
            outputs.final_states = h_states;
        }
        else
        {
            outputs.final_states.resize(cfg.neuron_count);
            err = cudaMemcpy(
                outputs.final_states.data(),
                d_states,
                cfg.neuron_count * sizeof(NeuronState),
                cudaMemcpyDeviceToHost);
        }

        outputs.final_weights.resize(host_csr.weights.size(), 0.0f);
        if (err == cudaSuccess && num_connections > 0)
        {
            err = cudaMemcpy(
                outputs.final_weights.data(),
                dev_csr.d_weights,
                static_cast<std::size_t>(num_connections) * sizeof(float),
                cudaMemcpyDeviceToHost);
        }

        cleanup();
        return err;
    }
}
