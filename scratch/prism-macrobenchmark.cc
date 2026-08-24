/*
 * PRISM NS-3 macrobenchmark simulator.
 *
 * This scratch program replays PRISM traces on a packet-level spine-leaf
 * topology.  It follows the event-driven style of simmoe_retrans-master while
 * modeling PRISM-specific semantics: DLT worker traffic, INA root selection,
 * explicit root-directed routing, and DSCP/TOS priority control.
 */

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/traffic-control-module.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("PrismNs3Macrobenchmark");

namespace
{

struct JobRecord
{
    uint32_t jobId = 0;
    double submitSec = 0.0;
    double runSec = 0.0;
    double rateGbps = 1.0;
    uint32_t tos = 0;
    uint32_t srcNode = 0;
    uint32_t dstNode = 0;
    uint32_t numWorkers = 0;
    uint32_t totalGpu = 0;
    double intensity = 1.0;
    std::vector<uint32_t> workerNodes;
    double confidence = -1.0;
    double predictedDeltaSec = 0.0;
    uint32_t predictedGpuBucket = 0;
    uint32_t predictedTotalGpu = 0;
    uint32_t predictedModel = 0;
    double sigmaDeltaSec = 0.0;
    double ciLowSec = 0.0;
    double ciHighSec = 0.0;
};

struct ScheduleRecord
{
    uint32_t jobId = 0;
    std::string action = "DEPLOY";
    double effectiveStartSec = 0.0;
    std::vector<uint32_t> workerNodes;
    std::string rootType = "spine";
    uint32_t rootId = 0;
    uint32_t priorityLevel = 0;
    uint32_t tos = 0;
    std::string decision = "SCHEDULE_REPLAY";
    double confidence = -1.0;
    double placementCost = 0.0;
    double routingCost = 0.0;
    double inaCost = 0.0;
    double totalCost = 0.0;
    double admissionDelaySec = 0.0;
};

struct ActiveRoot
{
    double startSec = 0.0;
    double endSec = 0.0;
    uint32_t spine = 0;
    double rateGbps = 0.0;
};

struct ActiveLeafLoad
{
    double startSec = 0.0;
    double endSec = 0.0;
    uint32_t leaf = 0;
    double rateGbps = 0.0;
};

struct ActiveLinkLoad
{
    double startSec = 0.0;
    double endSec = 0.0;
    std::string link;
    double weightedLoad = 0.0;
};

struct ActiveGpuReservation
{
    double startSec = 0.0;
    double endSec = 0.0;
    uint32_t host = 0;
    uint32_t gpus = 0;
};

struct PlannedJob
{
    JobRecord job;
    std::vector<uint32_t> workers;
    uint32_t psHost = 0;
    bool prismMode = false;
    bool rootIsSpine = false;
    uint32_t rootLeaf = 0;
    uint32_t rootSpine = 0;
    Ipv4Address rootAddress = Ipv4Address::GetZero();
    Ptr<Node> rootNode;
    uint16_t port = 0;
    uint32_t tos = 0;
    std::string rootName;
    std::string decisionMode = "REACTIVE";
    bool predictionAvailable = false;
    bool predictionTrusted = false;
    double confidence = -1.0;
    double ciWidthSec = 0.0;
    double placementCost = 0.0;
    double routingCost = 0.0;
    double inaCost = 0.0;
    double totalCost = 0.0;
    double admissionDelaySec = 0.0;
    double effectiveStartSec = 0.0;
    double uplinkStopSec = 0.0;
    double downlinkStopSec = 0.0;
    uint32_t priorityLevel = 0;
};

struct JobStats
{
    uint32_t jobId = 0;
    uint32_t workers = 0;
    uint32_t tos = 0;
    double start = 0.0;
    double stop = 0.0;
    double intensity = 1.0;
    std::string rootName;
    std::string decisionMode = "REACTIVE";
    double confidence = -1.0;
    double totalCost = 0.0;
    double admissionDelaySec = 0.0;
    double effectiveStartSec = 0.0;
    double completionSec = 0.0;
    uint32_t priorityLevel = 0;
    uint64_t rxBytes = 0;
    uint64_t downlinkRxBytes = 0;
    uint64_t txBytes = 0;
};

std::string
Trim(const std::string& value)
{
    std::size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin])))
    {
        ++begin;
    }
    std::size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1])))
    {
        --end;
    }
    return value.substr(begin, end - begin);
}

std::vector<std::string>
SplitCsvLine(const std::string& line)
{
    std::vector<std::string> fields;
    std::string current;
    bool inQuotes = false;
    for (char ch : line)
    {
        if (ch == '"')
        {
            inQuotes = !inQuotes;
        }
        else if (ch == ',' && !inQuotes)
        {
            fields.push_back(Trim(current));
            current.clear();
        }
        else
        {
            current.push_back(ch);
        }
    }
    fields.push_back(Trim(current));
    return fields;
}

bool
HasColumn(const std::unordered_map<std::string, std::size_t>& header, const std::string& name)
{
    return header.find(name) != header.end();
}

std::string
GetString(const std::vector<std::string>& fields,
          const std::unordered_map<std::string, std::size_t>& header,
          const std::string& name,
          const std::string& fallback = "")
{
    auto it = header.find(name);
    if (it == header.end() || it->second >= fields.size())
    {
        return fallback;
    }
    if (fields[it->second].empty())
    {
        return fallback;
    }
    return fields[it->second];
}

double
GetDouble(const std::vector<std::string>& fields,
          const std::unordered_map<std::string, std::size_t>& header,
          const std::string& name,
          double fallback = 0.0)
{
    std::string value = GetString(fields, header, name, "");
    if (value.empty())
    {
        return fallback;
    }
    try
    {
        return std::stod(value);
    }
    catch (const std::exception&)
    {
        return fallback;
    }
}

uint32_t
GetUint(const std::vector<std::string>& fields,
        const std::unordered_map<std::string, std::size_t>& header,
        const std::string& name,
        uint32_t fallback = 0)
{
    double value = GetDouble(fields, header, name, static_cast<double>(fallback));
    if (value < 0)
    {
        return fallback;
    }
    return static_cast<uint32_t>(value);
}

std::vector<uint32_t>
ParseNodeList(const std::string& value)
{
    std::vector<uint32_t> nodes;
    std::string current;
    for (char ch : value)
    {
        if (ch == ';' || ch == '|' || ch == ' ')
        {
            if (!current.empty())
            {
                try
                {
                    nodes.push_back(static_cast<uint32_t>(std::stoul(current)));
                }
                catch (const std::exception&)
                {
                }
                current.clear();
            }
        }
        else
        {
            current.push_back(ch);
        }
    }
    if (!current.empty())
    {
        try
        {
            nodes.push_back(static_cast<uint32_t>(std::stoul(current)));
        }
        catch (const std::exception&)
        {
        }
    }
    return nodes;
}

std::vector<JobRecord>
LoadTrace(const std::string& path, uint32_t maxJobs, double timeScale, double rateScale)
{
    std::ifstream input(path);
    if (!input)
    {
        throw std::runtime_error("could not open trace: " + path);
    }

    std::string line;
    if (!std::getline(input, line))
    {
        throw std::runtime_error("empty trace: " + path);
    }

    std::vector<std::string> columns = SplitCsvLine(line);
    std::unordered_map<std::string, std::size_t> header;
    for (std::size_t i = 0; i < columns.size(); ++i)
    {
        header[columns[i]] = i;
    }

    const char* required[] = {"job_id", "submit_sec", "run_sec", "rate_gbps", "tos", "src_node", "dst_node"};
    for (const char* column : required)
    {
        if (!HasColumn(header, column))
        {
            throw std::runtime_error(std::string("trace missing required column: ") + column);
        }
    }

    std::vector<JobRecord> jobs;
    while (std::getline(input, line))
    {
        if (Trim(line).empty())
        {
            continue;
        }
        std::vector<std::string> fields = SplitCsvLine(line);
        JobRecord job;
        job.jobId = GetUint(fields, header, "job_id");
        job.submitSec = GetDouble(fields, header, "submit_sec") * timeScale;
        job.runSec = std::max(1e-6, GetDouble(fields, header, "run_sec", 1.0) * timeScale);
        job.rateGbps = std::max(1e-9, GetDouble(fields, header, "rate_gbps", 1.0) * rateScale);
        job.tos = GetUint(fields, header, "tos");
        job.srcNode = GetUint(fields, header, "src_node");
        job.dstNode = GetUint(fields, header, "dst_node");
        job.numWorkers = GetUint(fields, header, "num_workers", 0);
        if (job.numWorkers == 0)
        {
            job.numWorkers = GetUint(fields, header, "workers", 0);
        }
        job.totalGpu = GetUint(fields, header, "total_gpu", job.numWorkers * 4);
        job.intensity = GetDouble(fields, header, "intensity", std::max(1.0, static_cast<double>(job.totalGpu) / 8.0));
        job.workerNodes = ParseNodeList(GetString(fields, header, "worker_nodes", ""));
        job.confidence = GetDouble(fields, header, "confidence", -1.0);
        job.predictedDeltaSec = GetDouble(fields, header, "predicted_delta_sec", 0.0);
        job.predictedGpuBucket = GetUint(fields, header, "predicted_gpu_bucket", 0);
        job.predictedTotalGpu = GetUint(fields, header, "predicted_total_gpu", 0);
        job.predictedModel = GetUint(fields, header, "predicted_model", 0);
        job.sigmaDeltaSec = GetDouble(fields, header, "sigma_delta_sec", 0.0);
        job.ciLowSec = GetDouble(fields, header, "ci_low_sec", 0.0);
        job.ciHighSec = GetDouble(fields, header, "ci_high_sec", 0.0);
        jobs.push_back(job);
        if (maxJobs > 0 && jobs.size() >= maxJobs)
        {
            break;
        }
    }

    std::sort(jobs.begin(), jobs.end(), [](const JobRecord& lhs, const JobRecord& rhs) {
        if (lhs.submitSec == rhs.submitSec)
        {
            return lhs.jobId < rhs.jobId;
        }
        return lhs.submitSec < rhs.submitSec;
    });
    return jobs;
}

std::map<uint32_t, ScheduleRecord>
LoadSchedule(const std::string& path)
{
    std::ifstream input(path);
    if (!input)
    {
        throw std::runtime_error("could not open schedule: " + path);
    }

    std::string line;
    if (!std::getline(input, line))
    {
        throw std::runtime_error("empty schedule: " + path);
    }

    std::vector<std::string> columns = SplitCsvLine(line);
    std::unordered_map<std::string, std::size_t> header;
    for (std::size_t i = 0; i < columns.size(); ++i)
    {
        header[columns[i]] = i;
    }

    const char* required[] = {"job_id",
                              "action",
                              "effective_start_sec",
                              "worker_nodes",
                              "ina_root_type",
                              "ina_root_id",
                              "priority_level",
                              "tos",
                              "decision"};
    for (const char* column : required)
    {
        if (!HasColumn(header, column))
        {
            throw std::runtime_error(std::string("schedule missing required column: ") + column);
        }
    }

    std::map<uint32_t, ScheduleRecord> records;
    while (std::getline(input, line))
    {
        if (Trim(line).empty())
        {
            continue;
        }
        std::vector<std::string> fields = SplitCsvLine(line);
        ScheduleRecord record;
        record.jobId = GetUint(fields, header, "job_id");
        record.action = GetString(fields, header, "action", "DEPLOY");
        record.effectiveStartSec = GetDouble(fields, header, "effective_start_sec", 0.0);
        record.workerNodes = ParseNodeList(GetString(fields, header, "worker_nodes", ""));
        record.rootType = GetString(fields, header, "ina_root_type", "spine");
        record.rootId = GetUint(fields, header, "ina_root_id", 0);
        record.priorityLevel = GetUint(fields, header, "priority_level", 0);
        record.tos = GetUint(fields, header, "tos", 0);
        record.decision = GetString(fields, header, "decision", "SCHEDULE_REPLAY");
        record.confidence = GetDouble(fields, header, "confidence", -1.0);
        record.placementCost = GetDouble(fields, header, "placement_cost", 0.0);
        record.routingCost = GetDouble(fields, header, "routing_cost", 0.0);
        record.inaCost = GetDouble(fields, header, "ina_cost", 0.0);
        record.totalCost = GetDouble(fields, header, "total_cost", 0.0);
        record.admissionDelaySec = GetDouble(fields, header, "admission_delay_sec", 0.0);
        records[record.jobId] = record;
    }
    return records;
}

uint32_t
LeafOfHost(uint32_t host, uint32_t hostsPerLeaf)
{
    return host / hostsPerLeaf;
}

uint32_t
StableHash(uint32_t value)
{
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    value ^= value >> 16;
    return value;
}

std::vector<uint32_t>
BuildWorkers(uint32_t srcNode, uint32_t psHost, uint32_t workerCount, uint32_t hostCount)
{
    std::vector<uint32_t> workers;
    if (hostCount == 0)
    {
        return workers;
    }
    uint32_t candidate = srcNode % hostCount;
    uint32_t attempts = 0;
    while (workers.size() < workerCount && attempts < hostCount * 2)
    {
        if (candidate != psHost || hostCount == 1)
        {
            workers.push_back(candidate);
        }
        candidate = (candidate + 1) % hostCount;
        ++attempts;
    }
    if (workers.empty())
    {
        workers.push_back(srcNode % hostCount);
    }
    return workers;
}

std::vector<uint32_t>
NormalizeWorkers(const std::vector<uint32_t>& input, uint32_t workerCount, uint32_t hostCount)
{
    std::vector<uint32_t> workers;
    if (hostCount == 0)
    {
        return workers;
    }
    for (uint32_t host : input)
    {
        uint32_t normalized = host % hostCount;
        workers.push_back(normalized);
        if (workers.size() >= workerCount)
        {
            break;
        }
    }
    return workers;
}

std::vector<uint32_t>
BuildRandomWorkers(uint32_t seed, uint32_t psHost, uint32_t workerCount, uint32_t hostCount)
{
    std::vector<uint32_t> workers;
    std::set<uint32_t> seen;
    for (uint32_t i = 0; workers.size() < workerCount && i < hostCount * 4; ++i)
    {
        uint32_t candidate = StableHash(seed + i * 2654435761U) % hostCount;
        if ((candidate != psHost || hostCount == 1) && seen.insert(candidate).second)
        {
            workers.push_back(candidate);
        }
    }
    if (workers.empty())
    {
        workers.push_back(seed % hostCount);
    }
    return workers;
}

std::vector<uint32_t>
BuildGreedyWorkers(uint32_t firstLeaf,
                   uint32_t psHost,
                   uint32_t workerCount,
                   uint32_t hostCount,
                   uint32_t hostsPerLeaf,
                   const std::vector<double>& leafLoad)
{
    std::vector<uint32_t> leafOrder(leafLoad.size());
    std::iota(leafOrder.begin(), leafOrder.end(), 0);
    std::stable_sort(leafOrder.begin(), leafOrder.end(), [&](uint32_t lhs, uint32_t rhs) {
        if (leafLoad[lhs] == leafLoad[rhs])
        {
            if (lhs == firstLeaf)
            {
                return true;
            }
            if (rhs == firstLeaf)
            {
                return false;
            }
            return lhs < rhs;
        }
        return leafLoad[lhs] < leafLoad[rhs];
    });

    std::vector<uint32_t> workers;
    for (uint32_t leaf : leafOrder)
    {
        uint32_t begin = leaf * hostsPerLeaf;
        uint32_t end = std::min(hostCount, begin + hostsPerLeaf);
        for (uint32_t host = begin; host < end && workers.size() < workerCount; ++host)
        {
            if (host != psHost || hostCount == 1)
            {
                workers.push_back(host);
            }
        }
        if (workers.size() >= workerCount)
        {
            break;
        }
    }
    if (workers.empty())
    {
        workers.push_back(firstLeaf * hostsPerLeaf);
    }
    return workers;
}

uint32_t
GpuPerWorker(uint32_t totalGpu, uint32_t workerCount, uint32_t gpusPerHost)
{
    if (workerCount == 0)
    {
        return 1;
    }
    uint32_t gpus = static_cast<uint32_t>(std::ceil(static_cast<double>(std::max<uint32_t>(1, totalGpu)) /
                                                    static_cast<double>(workerCount)));
    return std::max<uint32_t>(1, std::min(gpus, std::max<uint32_t>(1, gpusPerHost)));
}

std::map<uint32_t, uint32_t>
UsedGpusAt(const std::vector<ActiveGpuReservation>& activeReservations, double nowSec)
{
    std::map<uint32_t, uint32_t> used;
    for (const ActiveGpuReservation& active : activeReservations)
    {
        if (active.startSec <= nowSec && nowSec < active.endSec)
        {
            used[active.host] += active.gpus;
        }
    }
    return used;
}

bool
CanAddWorker(uint32_t host,
             uint32_t psHost,
             uint32_t hostCount,
             uint32_t gpusPerHost,
             uint32_t gpuPerWorker,
             const std::map<uint32_t, uint32_t>& usedGpus,
             const std::map<uint32_t, uint32_t>& tentativeGpus)
{
    if (hostCount > 1 && host == psHost)
    {
        return false;
    }
    uint32_t used = 0;
    auto usedIt = usedGpus.find(host);
    if (usedIt != usedGpus.end())
    {
        used += usedIt->second;
    }
    auto tentativeIt = tentativeGpus.find(host);
    if (tentativeIt != tentativeGpus.end())
    {
        used += tentativeIt->second;
    }
    return used + gpuPerWorker <= gpusPerHost;
}

std::vector<uint32_t>
MakeCapacityAwareWorkers(const std::vector<uint32_t>& preferred,
                         uint32_t srcNode,
                         uint32_t psHost,
                         uint32_t workerCount,
                         uint32_t hostCount,
                         uint32_t gpusPerHost,
                         uint32_t gpuPerWorker,
                         const std::map<uint32_t, uint32_t>& usedGpus)
{
    std::vector<uint32_t> workers;
    std::map<uint32_t, uint32_t> tentativeGpus;
    if (hostCount == 0)
    {
        return workers;
    }
    for (uint32_t host : preferred)
    {
        uint32_t normalized = host % hostCount;
        if (CanAddWorker(normalized, psHost, hostCount, gpusPerHost, gpuPerWorker, usedGpus, tentativeGpus))
        {
            workers.push_back(normalized);
            tentativeGpus[normalized] += gpuPerWorker;
            if (workers.size() >= workerCount)
            {
                return workers;
            }
        }
    }

    uint32_t candidate = srcNode % hostCount;
    for (uint32_t attempts = 0; workers.size() < workerCount && attempts < hostCount * 2; ++attempts)
    {
        if (CanAddWorker(candidate, psHost, hostCount, gpusPerHost, gpuPerWorker, usedGpus, tentativeGpus))
        {
            workers.push_back(candidate);
            tentativeGpus[candidate] += gpuPerWorker;
        }
        candidate = (candidate + 1) % hostCount;
    }
    return workers;
}

std::vector<double>
LeafLoadAt(const std::vector<ActiveLeafLoad>& activeLeafLoads, uint32_t leafCount, double nowSec)
{
    std::vector<double> leafLoad(leafCount, 0.0);
    for (const ActiveLeafLoad& active : activeLeafLoads)
    {
        if (active.leaf < leafLoad.size() && active.startSec <= nowSec && nowSec < active.endSec)
        {
            leafLoad[active.leaf] += active.rateGbps;
        }
    }
    return leafLoad;
}

double
FindNextCapacityTime(const std::vector<ActiveGpuReservation>& activeReservations, double nowSec)
{
    double nextTime = std::numeric_limits<double>::infinity();
    for (const ActiveGpuReservation& active : activeReservations)
    {
        if (active.endSec > nowSec && active.endSec < nextTime)
        {
            nextTime = active.endSec;
        }
    }
    return nextTime;
}

bool
UsesSwitchRoot(const std::string& mode)
{
    return mode == "PRISM" || mode == "Trace" || mode == "ECMP" || mode == "RandomRouting" ||
           mode == "CruxLite";
}

bool
UsesPriority(const std::string& mode)
{
    return mode == "PRISM" || mode == "Trace" || mode == "CruxLite";
}

uint32_t
PriorityTos(uint32_t level, uint32_t priorityLevels)
{
    if (priorityLevels <= 1 || level == 0)
    {
        return 0;
    }
    double normalized = static_cast<double>(level) / static_cast<double>(priorityLevels - 1);
    if (normalized >= 0.75)
    {
        return 0xb8; // DSCP EF 46.
    }
    if (normalized >= 0.50)
    {
        return 0x80; // DSCP CS4.
    }
    return 0x40; // DSCP CS2.
}

uint32_t
CompressedPriorityLevel(double score, double lowScore, double highScore, uint32_t priorityLevels)
{
    if (priorityLevels <= 1 || score <= lowScore)
    {
        return 0;
    }
    if (score >= highScore)
    {
        return priorityLevels - 1;
    }
    double ratio = (score - lowScore) / std::max(1e-9, highScore - lowScore);
    return std::min(priorityLevels - 1, static_cast<uint32_t>(std::floor(ratio * priorityLevels)));
}

std::string
HostLeafLink(uint32_t leaf)
{
    std::ostringstream out;
    out << "hostleaf:" << leaf;
    return out.str();
}

std::string
LeafSpineLink(uint32_t leaf, uint32_t spine)
{
    std::ostringstream out;
    out << "leafspine:" << leaf << ":" << spine;
    return out.str();
}

double
LinkWeight(const std::vector<ActiveLinkLoad>& activeLinks, const std::string& link, double nowSec, double epsilon)
{
    double weight = epsilon;
    for (const ActiveLinkLoad& active : activeLinks)
    {
        if (active.link == link && active.startSec <= nowSec && nowSec < active.endSec)
        {
            weight += active.weightedLoad;
        }
    }
    return weight;
}

std::set<uint32_t>
WorkerLeafSet(const std::vector<uint32_t>& workers, uint32_t hostsPerLeaf)
{
    std::set<uint32_t> leafs;
    for (uint32_t worker : workers)
    {
        leafs.insert(LeafOfHost(worker, hostsPerLeaf));
    }
    return leafs;
}

double
PlacementCost(const std::vector<uint32_t>& workers, uint32_t hostsPerLeaf)
{
    if (workers.empty())
    {
        return 1e9;
    }
    std::set<uint32_t> leafs = WorkerLeafSet(workers, hostsPerLeaf);
    std::set<uint32_t> uniqueHosts(workers.begin(), workers.end());
    double rackFragmentation = static_cast<double>(leafs.size() - 1);
    double hostFragmentation = static_cast<double>(uniqueHosts.size()) / std::max<double>(1.0, workers.size());
    return rackFragmentation + 0.1 * hostFragmentation;
}

double
RoutingCost(const std::vector<uint32_t>& workers,
            uint32_t hostsPerLeaf,
            bool rootIsSpine,
            uint32_t rootSpine,
            const std::vector<ActiveLinkLoad>& activeLinks,
            double nowSec,
            double epsilon)
{
    std::set<uint32_t> leafs = WorkerLeafSet(workers, hostsPerLeaf);
    double cost = 0.0;
    for (uint32_t leaf : leafs)
    {
        cost += LinkWeight(activeLinks, HostLeafLink(leaf), nowSec, epsilon);
        if (rootIsSpine)
        {
            cost += LinkWeight(activeLinks, LeafSpineLink(leaf, rootSpine), nowSec, epsilon);
        }
    }
    return cost;
}

std::string
RateString(double gbps)
{
    std::ostringstream out;
    out << std::fixed << std::setprecision(6) << gbps << "Gbps";
    return out.str();
}

std::string
NodeName(const std::string& prefix, uint32_t id)
{
    std::ostringstream out;
    out << prefix << "_" << id;
    return out.str();
}

} // namespace

int
main(int argc, char* argv[])
{
    std::string trace = "traces/sample_prism_trace.csv";
    std::string schedule = "";
    std::string mode = "PRISM";
    uint32_t hostCount = 64;
    uint32_t leafCount = 8;
    uint32_t spineCount = 4;
    uint32_t gpusPerHost = 8;
    std::string hostRate = "100Gbps";
    std::string spineRate = "10Gbps";
    std::string hostDelay = "1us";
    std::string spineDelay = "1us";
    std::string queueDisc = "ns3::PfifoFastQueueDisc";
    std::string queueSize = "10000p";
    uint32_t packetSize = 1200;
    uint32_t maxJobs = 0;
    double timeScale = 1.0;
    double rateScale = 1.0;
    double simLimit = 0.0;
    double stopSlack = 1.0;
    bool honorTraceTos = true;
    bool verbosePlan = false;
    double confidenceThreshold = 0.5;
    double proactiveLookaheadSec = 60.0;
    double alphaPlacement = 1.0;
    double betaRouting = 1.0;
    double gammaIna = 0.5;
    double epsilonLink = 1e-3;
    bool enableDownlink = true;
    double aggregationDelaySec = 0.0005;
    double aggregationRatio = 0.1;
    uint32_t priorityLevels = 4;
    uint16_t basePort = 9000;

    CommandLine cmd(__FILE__);
    cmd.AddValue("trace", "CSV trace path", trace);
    cmd.AddValue("schedule", "Offline schedule CSV for ScheduleReplay mode", schedule);
    cmd.AddValue("mode", "Baseline, FirstFit, Greedy, ECMP, RandomRouting, CruxLite, PRISM, or Trace", mode);
    cmd.AddValue("hosts", "Number of hosts", hostCount);
    cmd.AddValue("leafs", "Number of leaf switches", leafCount);
    cmd.AddValue("spines", "Number of spine switches", spineCount);
    cmd.AddValue("gpusPerHost", "GPU capacity of each simulated host", gpusPerHost);
    cmd.AddValue("hostRate", "Host-leaf link data rate", hostRate);
    cmd.AddValue("spineRate", "Leaf-spine link data rate", spineRate);
    cmd.AddValue("hostDelay", "Host-leaf link delay", hostDelay);
    cmd.AddValue("spineDelay", "Leaf-spine link delay", spineDelay);
    cmd.AddValue("queueDisc", "Root queue disc type", queueDisc);
    cmd.AddValue("queueSize", "Root queue size", queueSize);
    cmd.AddValue("packetSize", "UDP packet payload size", packetSize);
    cmd.AddValue("maxJobs", "Maximum trace jobs to replay, 0 means all", maxJobs);
    cmd.AddValue("timeScale", "Scale factor applied to submit/run times", timeScale);
    cmd.AddValue("rateScale", "Scale factor applied to traffic rates", rateScale);
    cmd.AddValue("simLimit", "Hard stop time in seconds, 0 derives from trace", simLimit);
    cmd.AddValue("stopSlack", "Drain time after the final job stops", stopSlack);
    cmd.AddValue("honorTraceTos", "Use nonzero trace TOS in PRISM/Trace mode", honorTraceTos);
    cmd.AddValue("verbosePlan", "Print per-job PRISM placement and root decisions", verbosePlan);
    cmd.AddValue("confidenceThreshold", "Confidence threshold tau for proactive PRISM decisions", confidenceThreshold);
    cmd.AddValue("proactiveLookaheadSec", "Prediction horizon used for proactive branch admission", proactiveLookaheadSec);
    cmd.AddValue("alphaPlacement", "Placement cost weight alpha", alphaPlacement);
    cmd.AddValue("betaRouting", "Routing cost weight beta", betaRouting);
    cmd.AddValue("gammaIna", "INA root cost weight gamma", gammaIna);
    cmd.AddValue("epsilonLink", "Base epsilon in link weight formula", epsilonLink);
    cmd.AddValue("enableDownlink", "Enable INA root-to-worker downlink broadcast phase", enableDownlink);
    cmd.AddValue("aggregationDelaySec", "Simulated INA processing delay before downlink", aggregationDelaySec);
    cmd.AddValue("aggregationRatio", "Downlink duration ratio relative to uplink duration", aggregationRatio);
    cmd.AddValue("priorityLevels", "Number of compressed priority levels", priorityLevels);
    cmd.Parse(argc, argv);

    if (hostCount == 0 || leafCount == 0 || spineCount == 0)
    {
        NS_ABORT_MSG("hosts, leafs, and spines must all be positive");
    }
    if (gpusPerHost == 0)
    {
        NS_ABORT_MSG("gpusPerHost must be positive");
    }
    if (hostCount % leafCount != 0)
    {
        NS_ABORT_MSG("hosts must be divisible by leafs for deterministic PRISM placement");
    }
    if (packetSize < 32)
    {
        NS_ABORT_MSG("packetSize must be at least 32 bytes");
    }

    std::vector<JobRecord> jobs = LoadTrace(trace, maxJobs, timeScale, rateScale);
    if (jobs.empty())
    {
        NS_ABORT_MSG("trace contains no jobs after filtering");
    }
    const bool scheduleReplay = mode == "ScheduleReplay";
    std::map<uint32_t, ScheduleRecord> scheduleByJob;
    if (scheduleReplay)
    {
        if (schedule.empty())
        {
            NS_ABORT_MSG("ScheduleReplay requires --schedule");
        }
        scheduleByJob = LoadSchedule(schedule);
    }

    uint32_t hostsPerLeaf = hostCount / leafCount;

    NodeContainer hosts;
    NodeContainer leafs;
    NodeContainer spines;
    hosts.Create(hostCount);
    leafs.Create(leafCount);
    spines.Create(spineCount);

    InternetStackHelper stack;
    stack.Install(hosts);
    stack.Install(leafs);
    stack.Install(spines);

    PointToPointHelper hostLeaf;
    hostLeaf.SetDeviceAttribute("DataRate", StringValue(hostRate));
    hostLeaf.SetChannelAttribute("Delay", StringValue(hostDelay));
    hostLeaf.SetQueue("ns3::DropTailQueue", "MaxSize", StringValue("1000p"));

    PointToPointHelper leafSpine;
    leafSpine.SetDeviceAttribute("DataRate", StringValue(spineRate));
    leafSpine.SetChannelAttribute("Delay", StringValue(spineDelay));
    leafSpine.SetQueue("ns3::DropTailQueue", "MaxSize", StringValue("1000p"));

    TrafficControlHelper tch;
    tch.SetRootQueueDisc(queueDisc, "MaxSize", StringValue(queueSize));

    Ipv4AddressHelper address;
    std::vector<Ipv4InterfaceContainer> hostLeafIfs(hostCount);
    std::vector<std::vector<Ipv4InterfaceContainer>> leafSpineIfs(
        leafCount, std::vector<Ipv4InterfaceContainer>(spineCount));
    std::vector<QueueDiscContainer> qdiscs;

    uint32_t netA = 10;
    uint32_t netB = 1;
    auto nextNetwork = [&]() {
        std::ostringstream base;
        base << netA << "." << netB << ".0.0";
        address.SetBase(Ipv4Address(base.str().c_str()), "255.255.255.0");
        ++netB;
        if (netB == 255)
        {
            ++netA;
            netB = 1;
        }
    };

    for (uint32_t h = 0; h < hostCount; ++h)
    {
        uint32_t leaf = LeafOfHost(h, hostsPerLeaf);
        NetDeviceContainer devices = hostLeaf.Install(hosts.Get(h), leafs.Get(leaf));
        qdiscs.push_back(tch.Install(devices));
        nextNetwork();
        hostLeafIfs[h] = address.Assign(devices);
    }

    for (uint32_t l = 0; l < leafCount; ++l)
    {
        for (uint32_t s = 0; s < spineCount; ++s)
        {
            NetDeviceContainer devices = leafSpine.Install(leafs.Get(l), spines.Get(s));
            qdiscs.push_back(tch.Install(devices));
            nextNetwork();
            leafSpineIfs[l][s] = address.Assign(devices);
        }
    }

    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    ApplicationContainer allSinks;
    ApplicationContainer allSources;
    std::map<uint32_t, Ptr<PacketSink>> sinkByJob;
    std::map<uint32_t, std::vector<Ptr<PacketSink>>> downlinkSinksByJob;
    std::map<uint32_t, JobStats> statsByJob;
    std::vector<ActiveRoot> activeSpines;
    std::vector<ActiveLeafLoad> activeLeafLoads;
    std::vector<ActiveLinkLoad> activeLinkLoads;
    std::vector<ActiveGpuReservation> activeGpuReservations;
    std::vector<PlannedJob> plans;

    uint16_t port = basePort;
    double lastStop = 0.0;

    for (const JobRecord& rawJob : jobs)
    {
        JobRecord job = rawJob;
        job.srcNode %= hostCount;
        job.dstNode %= hostCount;
        if (job.numWorkers == 0)
        {
            job.numWorkers = std::max<uint32_t>(2, static_cast<uint32_t>(std::ceil(job.rateGbps / 2.5)));
        }
        job.numWorkers = std::max<uint32_t>(1, std::min(job.numWorkers, hostCount));
        if (job.totalGpu == 0)
        {
            job.totalGpu = job.numWorkers * 4;
        }

        PlannedJob plan;
        plan.job = job;
        plan.port = port++;
        plan.psHost = job.dstNode;
        plan.prismMode = UsesSwitchRoot(mode);

        activeLeafLoads.erase(std::remove_if(activeLeafLoads.begin(),
                                             activeLeafLoads.end(),
                                             [&](const ActiveLeafLoad& active) {
                                                 return active.endSec <= job.submitSec;
                                             }),
                              activeLeafLoads.end());
        activeLinkLoads.erase(std::remove_if(activeLinkLoads.begin(),
                                             activeLinkLoads.end(),
                                             [&](const ActiveLinkLoad& active) {
                                                 return active.endSec <= job.submitSec;
                                             }),
                              activeLinkLoads.end());
        activeGpuReservations.erase(std::remove_if(activeGpuReservations.begin(),
                                                   activeGpuReservations.end(),
                                                   [&](const ActiveGpuReservation& active) {
                                                       return active.endSec <= job.submitSec;
                                                   }),
                                    activeGpuReservations.end());

        bool predictionAwareMode = mode == "PRISM" || mode == "CruxLite";
        plan.predictionAvailable = predictionAwareMode && job.confidence >= 0.0;
        plan.predictionTrusted = plan.predictionAvailable && job.confidence >= confidenceThreshold &&
                                 (job.predictedDeltaSec <= 0.0 || job.predictedDeltaSec <= proactiveLookaheadSec);
        plan.confidence = job.confidence;
        plan.ciWidthSec = std::max(0.0, job.ciHighSec - job.ciLowSec);
        plan.decisionMode = predictionAwareMode ? (plan.predictionTrusted ? "PROACTIVE" : "REACTIVE_FALLBACK")
                                                : "BASELINE";
        plan.effectiveStartSec = job.submitSec;
        uint32_t predictedGpuDemand = job.predictedTotalGpu;
        if (predictedGpuDemand == 0)
        {
            const uint32_t bucketToGpu[] = {8, 32, 128, 512};
            predictedGpuDemand = bucketToGpu[std::min<uint32_t>(job.predictedGpuBucket, 3)];
        }
        if (mode == "PRISM" && plan.predictionTrusted && predictedGpuDemand > job.totalGpu)
        {
            double freeGpuAfterCurrent =
                static_cast<double>(hostCount * 8) - static_cast<double>(job.totalGpu);
            double futureCost = static_cast<double>(predictedGpuDemand) /
                                std::max(1.0, std::max(0.0, job.predictedDeltaSec));
            double currentGain = job.intensity * job.rateGbps;
            bool wouldPressureFuture = freeGpuAfterCurrent < static_cast<double>(predictedGpuDemand);
            if (wouldPressureFuture && futureCost > currentGain)
            {
                plan.admissionDelaySec =
                    std::max(0.0, std::min(job.predictedDeltaSec, proactiveLookaheadSec) * timeScale);
                plan.effectiveStartSec += plan.admissionDelaySec;
                plan.decisionMode = "PROACTIVE_DELAY";
            }
        }
        plan.uplinkStopSec = plan.effectiveStartSec + job.runSec;
        double downlinkDuration = enableDownlink ? job.runSec * std::max(0.0, aggregationRatio) : 0.0;
        plan.downlinkStopSec = plan.uplinkStopSec + (enableDownlink ? aggregationDelaySec + downlinkDuration : 0.0);
        uint32_t gpuPerWorker = GpuPerWorker(job.totalGpu, job.numWorkers, gpusPerHost);
        std::map<uint32_t, uint32_t> usedGpus = UsedGpusAt(activeGpuReservations, plan.effectiveStartSec);
        std::vector<double> leafLoad = LeafLoadAt(activeLeafLoads, leafCount, plan.effectiveStartSec);
        auto capacityAware = [&](const std::vector<uint32_t>& preferred) {
            return MakeCapacityAwareWorkers(preferred,
                                            job.srcNode,
                                            plan.psHost,
                                            job.numWorkers,
                                            hostCount,
                                            gpusPerHost,
                                            gpuPerWorker,
                                            usedGpus);
        };

        if (scheduleReplay)
        {
            auto scheduleIt = scheduleByJob.find(job.jobId);
            if (scheduleIt == scheduleByJob.end())
            {
                NS_ABORT_MSG("ScheduleReplay missing schedule row for job " << job.jobId);
            }
            const ScheduleRecord& record = scheduleIt->second;
            if (record.action != "DEPLOY" && record.action != "DELAY")
            {
                NS_ABORT_MSG("ScheduleReplay invalid action for job " << job.jobId << ": " << record.action);
            }
            plan.workers = NormalizeWorkers(record.workerNodes, job.numWorkers, hostCount);
            if (plan.workers.size() != job.numWorkers)
            {
                NS_ABORT_MSG("ScheduleReplay worker count mismatch for job " << job.jobId);
            }
            plan.effectiveStartSec = std::max(0.0, record.effectiveStartSec);
            plan.uplinkStopSec = plan.effectiveStartSec + job.runSec;
            plan.downlinkStopSec =
                plan.uplinkStopSec + (enableDownlink ? aggregationDelaySec + downlinkDuration : 0.0);
            plan.admissionDelaySec = std::max(0.0, record.admissionDelaySec);
            plan.decisionMode = record.decision;
            plan.confidence = record.confidence;
            plan.placementCost = record.placementCost;
            plan.routingCost = record.routingCost;
            plan.inaCost = record.inaCost;
            plan.totalCost = record.totalCost;
            plan.priorityLevel = record.priorityLevel;
            plan.tos = record.tos;
            if (record.rootType == "host")
            {
                if (record.rootId >= hostCount)
                {
                    NS_ABORT_MSG("ScheduleReplay host root out of range for job " << job.jobId);
                }
                plan.prismMode = false;
                plan.psHost = record.rootId;
            }
            else if (record.rootType == "leaf")
            {
                if (record.rootId >= leafCount)
                {
                    NS_ABORT_MSG("ScheduleReplay leaf root out of range for job " << job.jobId);
                }
                plan.prismMode = true;
                plan.rootIsSpine = false;
                plan.rootLeaf = record.rootId;
            }
            else if (record.rootType == "spine")
            {
                if (record.rootId >= spineCount)
                {
                    NS_ABORT_MSG("ScheduleReplay spine root out of range for job " << job.jobId);
                }
                plan.prismMode = true;
                plan.rootIsSpine = true;
                plan.rootSpine = record.rootId;
            }
            else
            {
                NS_ABORT_MSG("ScheduleReplay invalid root type for job " << job.jobId << ": " << record.rootType);
            }
            usedGpus = UsedGpusAt(activeGpuReservations, plan.effectiveStartSec);
            leafLoad = LeafLoadAt(activeLeafLoads, leafCount, plan.effectiveStartSec);
        }
        else if (mode == "Greedy")
        {
            uint32_t firstLeaf = LeafOfHost(job.srcNode, hostsPerLeaf);
            plan.psHost = std::min(hostCount - 1, firstLeaf * hostsPerLeaf + hostsPerLeaf - 1);
            plan.workers = capacityAware(
                BuildGreedyWorkers(firstLeaf, plan.psHost, job.numWorkers, hostCount, hostsPerLeaf, leafLoad));
        }
        else if (mode == "RandomRouting")
        {
            plan.workers = capacityAware(BuildRandomWorkers(job.jobId, plan.psHost, job.numWorkers, hostCount));
        }
        else if ((mode == "PRISM" || mode == "Trace" || mode == "ECMP" || mode == "CruxLite") &&
                 !job.workerNodes.empty())
        {
            plan.workers = capacityAware(NormalizeWorkers(job.workerNodes, job.numWorkers, hostCount));
            if (plan.workers.empty())
            {
                plan.workers = capacityAware(BuildWorkers(job.srcNode, plan.psHost, job.numWorkers, hostCount));
            }
        }
        else
        {
            plan.workers = capacityAware(BuildWorkers(job.srcNode, plan.psHost, job.numWorkers, hostCount));
        }

        if (!scheduleReplay && (mode == "PRISM" || mode == "CruxLite") && plan.predictionTrusted)
        {
            std::vector<std::vector<uint32_t>> candidateSets;
            if (!plan.workers.empty())
            {
                candidateSets.push_back(plan.workers);
            }
            uint32_t firstLeaf = LeafOfHost(job.srcNode, hostsPerLeaf);
            candidateSets.push_back(capacityAware(
                BuildGreedyWorkers(firstLeaf, plan.psHost, job.numWorkers, hostCount, hostsPerLeaf, leafLoad)));
            candidateSets.push_back(capacityAware(BuildWorkers(job.srcNode, plan.psHost, job.numWorkers, hostCount)));

            double bestCost = std::numeric_limits<double>::infinity();
            for (const std::vector<uint32_t>& candidateWorkers : candidateSets)
            {
                if (candidateWorkers.size() < job.numWorkers)
                {
                    continue;
                }
                std::set<uint32_t> candidateLeafs = WorkerLeafSet(candidateWorkers, hostsPerLeaf);
                double cPlacement = PlacementCost(candidateWorkers, hostsPerLeaf);

                std::vector<std::pair<bool, uint32_t>> rootCandidates;
                if (candidateLeafs.size() == 1)
                {
                    rootCandidates.push_back({false, *candidateLeafs.begin()});
                }
                for (uint32_t spine = 0; spine < spineCount; ++spine)
                {
                    rootCandidates.push_back({true, spine});
                }

                for (const auto& rootCandidate : rootCandidates)
                {
                    bool rootIsSpine = rootCandidate.first;
                    uint32_t rootId = rootCandidate.second;
                    double cRouting =
                        RoutingCost(candidateWorkers,
                                    hostsPerLeaf,
                                    rootIsSpine,
                                    rootId,
                                    activeLinkLoads,
                                    plan.effectiveStartSec,
                                    epsilonLink);
                    double cIna = rootIsSpine ? 2.0 : 1.0;
                    if (predictedGpuDemand > 0 && predictedGpuDemand >= job.totalGpu)
                    {
                        cIna += 0.001 * static_cast<double>(predictedGpuDemand);
                    }
                    double totalCost = alphaPlacement * cPlacement + betaRouting * cRouting + gammaIna * cIna;
                    if (totalCost < bestCost)
                    {
                        bestCost = totalCost;
                        plan.workers = candidateWorkers;
                        plan.rootIsSpine = rootIsSpine;
                        if (rootIsSpine)
                        {
                            plan.rootSpine = rootId;
                        }
                        else
                        {
                            plan.rootLeaf = rootId;
                        }
                        plan.placementCost = cPlacement;
                        plan.routingCost = cRouting;
                        plan.inaCost = cIna;
                        plan.totalCost = totalCost;
                    }
                }
            }
        }
        else if (!scheduleReplay && mode == "PRISM" && plan.predictionAvailable && !plan.predictionTrusted)
        {
            uint32_t firstLeaf = LeafOfHost(job.srcNode, hostsPerLeaf);
            plan.workers = capacityAware(
                BuildGreedyWorkers(firstLeaf, plan.psHost, job.numWorkers, hostCount, hostsPerLeaf, leafLoad));
        }

        if (!scheduleReplay && plan.workers.size() < job.numWorkers)
        {
            std::vector<uint32_t> preferred = plan.workers;
            if (preferred.empty())
            {
                preferred = BuildWorkers(job.srcNode, plan.psHost, job.numWorkers, hostCount);
            }
            bool placedAfterWait = false;
            for (uint32_t waitAttempt = 0; waitAttempt < 1024; ++waitAttempt)
            {
                double nextTime = FindNextCapacityTime(activeGpuReservations, plan.effectiveStartSec);
                if (!std::isfinite(nextTime))
                {
                    break;
                }
                plan.effectiveStartSec = nextTime + 1e-9;
                plan.uplinkStopSec = plan.effectiveStartSec + job.runSec;
                plan.downlinkStopSec =
                    plan.uplinkStopSec + (enableDownlink ? aggregationDelaySec + downlinkDuration : 0.0);
                usedGpus = UsedGpusAt(activeGpuReservations, plan.effectiveStartSec);
                leafLoad = LeafLoadAt(activeLeafLoads, leafCount, plan.effectiveStartSec);
                plan.workers = MakeCapacityAwareWorkers(preferred,
                                                        job.srcNode,
                                                        plan.psHost,
                                                        job.numWorkers,
                                                        hostCount,
                                                        gpusPerHost,
                                                        gpuPerWorker,
                                                        usedGpus);
                if (plan.workers.size() >= job.numWorkers)
                {
                    placedAfterWait = true;
                    break;
                }
            }
            if (placedAfterWait)
            {
                plan.admissionDelaySec = std::max(plan.admissionDelaySec, plan.effectiveStartSec - job.submitSec);
                if (plan.decisionMode == "BASELINE")
                {
                    plan.decisionMode = "BASELINE_RESOURCE_WAIT";
                }
                else if (plan.decisionMode.find("RESOURCE_WAIT") == std::string::npos)
                {
                    plan.decisionMode += "_RESOURCE_WAIT";
                }
            }
            else
            {
                NS_ABORT_MSG("could not find capacity-feasible placement for job " << job.jobId);
            }
        }

        uint32_t traceTos = job.tos;
        if (scheduleReplay)
        {
            // ScheduleReplay uses the TOS selected by the offline scheduler.
        }
        else if (!UsesPriority(mode))
        {
            plan.tos = 0;
        }
        else if (mode == "Trace")
        {
            plan.tos = traceTos;
        }
        else if (mode == "PRISM")
        {
            if (plan.predictionTrusted || plan.decisionMode == "PROACTIVE_DELAY")
            {
                double score = job.intensity * std::max(0.0, job.confidence);
                if (job.numWorkers <= 8 || job.totalGpu <= 32)
                {
                    score += 2.0;
                }
                if (predictedGpuDemand >= 128)
                {
                    score += 1.0;
                }
                plan.priorityLevel = CompressedPriorityLevel(score, 1.0, 12.0, priorityLevels);
                plan.tos = honorTraceTos && traceTos != 0 ? traceTos : PriorityTos(plan.priorityLevel, priorityLevels);
            }
            else
            {
                plan.priorityLevel = 0;
                plan.tos = 0;
            }
        }
        else
        {
            bool highPriority = (honorTraceTos && traceTos != 0) || job.numWorkers <= 8 ||
                                job.totalGpu <= 32 || job.intensity > 10.0;
            plan.priorityLevel = highPriority ? priorityLevels - 1 : 0;
            plan.tos = highPriority ? (traceTos != 0 && honorTraceTos ? traceTos : PriorityTos(plan.priorityLevel, priorityLevels)) : 0;
        }

        if (!plan.prismMode)
        {
            plan.rootNode = hosts.Get(plan.psHost);
            plan.rootAddress = hostLeafIfs[plan.psHost].GetAddress(0);
            plan.rootName = NodeName("host", plan.psHost);
        }
        else if (scheduleReplay)
        {
            if (plan.rootIsSpine)
            {
                uint32_t ingressLeaf = LeafOfHost(plan.workers.front(), hostsPerLeaf);
                plan.rootNode = spines.Get(plan.rootSpine);
                plan.rootAddress = leafSpineIfs[ingressLeaf][plan.rootSpine].GetAddress(1);
                plan.rootName = NodeName("spine", plan.rootSpine);
                activeSpines.push_back({plan.effectiveStartSec, plan.downlinkStopSec, plan.rootSpine, job.rateGbps});
            }
            else
            {
                plan.rootNode = leafs.Get(plan.rootLeaf);
                uint32_t firstWorker = plan.workers.front();
                plan.rootAddress = hostLeafIfs[firstWorker].GetAddress(1);
                plan.rootName = NodeName("leaf", plan.rootLeaf);
            }
        }
        else
        {
            std::set<uint32_t> workerLeafs;
            for (uint32_t worker : plan.workers)
            {
                workerLeafs.insert(LeafOfHost(worker, hostsPerLeaf));
            }

            activeSpines.erase(std::remove_if(activeSpines.begin(),
                                              activeSpines.end(),
                                              [&](const ActiveRoot& active) {
                                                  return active.endSec <= job.submitSec;
                                              }),
                               activeSpines.end());

            if ((mode == "PRISM" || mode == "CruxLite") && plan.predictionTrusted)
            {
                if (plan.rootIsSpine)
                {
                    uint32_t ingressLeaf = LeafOfHost(plan.workers.front(), hostsPerLeaf);
                    plan.rootNode = spines.Get(plan.rootSpine);
                    plan.rootAddress = leafSpineIfs[ingressLeaf][plan.rootSpine].GetAddress(1);
                    plan.rootName = NodeName("spine", plan.rootSpine);
                    activeSpines.push_back({plan.effectiveStartSec, plan.downlinkStopSec, plan.rootSpine, job.rateGbps});
                }
                else
                {
                    plan.rootNode = leafs.Get(plan.rootLeaf);
                    uint32_t firstWorker = plan.workers.front();
                    plan.rootAddress = hostLeafIfs[firstWorker].GetAddress(1);
                    plan.rootName = NodeName("leaf", plan.rootLeaf);
                }
            }
            else if (workerLeafs.size() == 1)
            {
                plan.rootIsSpine = false;
                plan.rootLeaf = *workerLeafs.begin();
                plan.rootNode = leafs.Get(plan.rootLeaf);
                uint32_t firstWorker = plan.workers.front();
                plan.rootAddress = hostLeafIfs[firstWorker].GetAddress(1);
                plan.rootName = NodeName("leaf", plan.rootLeaf);
            }
            else
            {
                std::vector<double> spineLoad(spineCount, 0.0);
                for (const ActiveRoot& active : activeSpines)
                {
                    if (active.spine < spineLoad.size() && active.startSec <= plan.effectiveStartSec &&
                        plan.effectiveStartSec < active.endSec)
                    {
                        spineLoad[active.spine] += active.rateGbps;
                    }
                }
                plan.rootIsSpine = true;
                if (mode == "ECMP")
                {
                    plan.rootSpine = StableHash(job.jobId) % spineCount;
                }
                else if (mode == "RandomRouting")
                {
                    plan.rootSpine = StableHash(job.jobId ^ 0x9e3779b9U) % spineCount;
                }
                else
                {
                    plan.rootSpine = static_cast<uint32_t>(
                        std::distance(spineLoad.begin(), std::min_element(spineLoad.begin(), spineLoad.end())));
                }
                uint32_t ingressLeaf = LeafOfHost(plan.workers.front(), hostsPerLeaf);
                plan.rootNode = spines.Get(plan.rootSpine);
                plan.rootAddress = leafSpineIfs[ingressLeaf][plan.rootSpine].GetAddress(1);
                plan.rootName = NodeName("spine", plan.rootSpine);
                activeSpines.push_back({plan.effectiveStartSec, plan.downlinkStopSec, plan.rootSpine, job.rateGbps});
            }
        }

        double perWorkerLoad = job.rateGbps / std::max<double>(1.0, static_cast<double>(plan.workers.size()));
        std::map<uint32_t, uint32_t> workersPerLeaf;
        for (uint32_t worker : plan.workers)
        {
            uint32_t leaf = LeafOfHost(worker, hostsPerLeaf);
            workersPerLeaf[leaf]++;
        }
        for (const auto& entry : workersPerLeaf)
        {
            activeLeafLoads.push_back(
                {plan.effectiveStartSec, plan.uplinkStopSec, entry.first, perWorkerLoad * static_cast<double>(entry.second)});
            activeLinkLoads.push_back({plan.effectiveStartSec,
                                       plan.uplinkStopSec,
                                       HostLeafLink(entry.first),
                                       job.intensity * perWorkerLoad * static_cast<double>(entry.second)});
            if (plan.rootIsSpine)
            {
                activeLinkLoads.push_back({plan.effectiveStartSec,
                                           plan.uplinkStopSec,
                                           LeafSpineLink(entry.first, plan.rootSpine),
                                           job.intensity * perWorkerLoad * static_cast<double>(entry.second)});
            }
        }
        if (enableDownlink && aggregationRatio > 0.0 && plan.downlinkStopSec > plan.uplinkStopSec + aggregationDelaySec)
        {
            double downlinkStartSec = plan.uplinkStopSec + aggregationDelaySec;
            std::set<uint32_t> uniqueWorkers(plan.workers.begin(), plan.workers.end());
            double perWorkerDownlinkLoad =
                job.rateGbps / std::max<double>(1.0, static_cast<double>(uniqueWorkers.size()));
            std::map<uint32_t, uint32_t> uniqueWorkersPerLeaf;
            for (uint32_t worker : uniqueWorkers)
            {
                uniqueWorkersPerLeaf[LeafOfHost(worker, hostsPerLeaf)]++;
            }
            for (const auto& entry : uniqueWorkersPerLeaf)
            {
                double leafRate = perWorkerDownlinkLoad * static_cast<double>(entry.second);
                activeLeafLoads.push_back({downlinkStartSec, plan.downlinkStopSec, entry.first, leafRate});
                activeLinkLoads.push_back(
                    {downlinkStartSec, plan.downlinkStopSec, HostLeafLink(entry.first), job.intensity * leafRate});
                if (plan.rootIsSpine)
                {
                    activeLinkLoads.push_back({downlinkStartSec,
                                               plan.downlinkStopSec,
                                               LeafSpineLink(entry.first, plan.rootSpine),
                                               job.intensity * leafRate});
                }
            }
        }
        for (uint32_t worker : plan.workers)
        {
            activeGpuReservations.push_back({plan.effectiveStartSec, plan.downlinkStopSec, worker, gpuPerWorker});
        }

        Address sinkLocal(InetSocketAddress(Ipv4Address::GetAny(), plan.port));
        PacketSinkHelper sinkHelper("ns3::UdpSocketFactory", sinkLocal);
        ApplicationContainer sinkApps = sinkHelper.Install(plan.rootNode);
        sinkApps.Start(Seconds(std::max(0.0, plan.effectiveStartSec - 0.001)));
        sinkApps.Stop(Seconds(plan.downlinkStopSec + stopSlack));
        allSinks.Add(sinkApps);
        sinkByJob[job.jobId] = DynamicCast<PacketSink>(sinkApps.Get(0));

        double perWorkerRateGbps = job.rateGbps / static_cast<double>(plan.workers.size());
        for (uint32_t worker : plan.workers)
        {
            OnOffHelper onoff("ns3::UdpSocketFactory", Address());
            Address remote(InetSocketAddress(plan.rootAddress, plan.port));
            onoff.SetAttribute("Remote", AddressValue(remote));
            onoff.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=1]"));
            onoff.SetAttribute("OffTime", StringValue("ns3::ConstantRandomVariable[Constant=0]"));
            onoff.SetAttribute("PacketSize", UintegerValue(packetSize));
            onoff.SetAttribute("DataRate", StringValue(RateString(perWorkerRateGbps)));
            onoff.SetAttribute("Tos", UintegerValue(plan.tos));
            ApplicationContainer sourceApp = onoff.Install(hosts.Get(worker));
            sourceApp.Start(Seconds(plan.effectiveStartSec));
            sourceApp.Stop(Seconds(plan.uplinkStopSec));
            allSources.Add(sourceApp);
        }

        if (enableDownlink && aggregationRatio > 0.0)
        {
            uint16_t downlinkPort = static_cast<uint16_t>(plan.port + 20000);
            std::set<uint32_t> uniqueWorkers(plan.workers.begin(), plan.workers.end());
            double downlinkRateGbps =
                job.rateGbps / std::max<double>(1.0, static_cast<double>(uniqueWorkers.size()));
            for (uint32_t worker : uniqueWorkers)
            {
                PacketSinkHelper workerSink("ns3::UdpSocketFactory",
                                            InetSocketAddress(Ipv4Address::GetAny(), downlinkPort));
                ApplicationContainer workerSinkApps = workerSink.Install(hosts.Get(worker));
                workerSinkApps.Start(Seconds(std::max(0.0, plan.uplinkStopSec + aggregationDelaySec - 0.001)));
                workerSinkApps.Stop(Seconds(plan.downlinkStopSec + stopSlack));
                allSinks.Add(workerSinkApps);
                downlinkSinksByJob[job.jobId].push_back(DynamicCast<PacketSink>(workerSinkApps.Get(0)));

                OnOffHelper downlink("ns3::UdpSocketFactory", Address());
                Address workerRemote(InetSocketAddress(hostLeafIfs[worker].GetAddress(0), downlinkPort));
                downlink.SetAttribute("Remote", AddressValue(workerRemote));
                downlink.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=1]"));
                downlink.SetAttribute("OffTime", StringValue("ns3::ConstantRandomVariable[Constant=0]"));
                downlink.SetAttribute("PacketSize", UintegerValue(packetSize));
                downlink.SetAttribute("DataRate", StringValue(RateString(downlinkRateGbps)));
                downlink.SetAttribute("Tos", UintegerValue(plan.tos));
                ApplicationContainer downlinkApp = downlink.Install(plan.rootNode);
                downlinkApp.Start(Seconds(plan.uplinkStopSec + aggregationDelaySec));
                downlinkApp.Stop(Seconds(plan.downlinkStopSec));
                allSources.Add(downlinkApp);
            }
        }

        JobStats js;
        js.jobId = job.jobId;
        js.workers = static_cast<uint32_t>(plan.workers.size());
        js.tos = plan.tos;
        js.start = job.submitSec;
        js.stop = plan.downlinkStopSec;
        js.intensity = job.intensity;
        js.rootName = plan.rootName;
        js.decisionMode = plan.decisionMode;
        js.confidence = plan.confidence;
        js.totalCost = plan.totalCost;
        js.admissionDelaySec = plan.admissionDelaySec;
        js.effectiveStartSec = plan.effectiveStartSec;
        js.completionSec = plan.downlinkStopSec;
        js.priorityLevel = plan.priorityLevel;
        double txBytes = job.rateGbps * 1e9 / 8.0 * job.runSec *
                         (1.0 + (enableDownlink ? std::max(0.0, aggregationRatio) : 0.0));
        js.txBytes = static_cast<uint64_t>(std::max(0.0, txBytes));
        statsByJob[job.jobId] = js;

        lastStop = std::max(lastStop, plan.downlinkStopSec);
        plans.push_back(plan);

        if (verbosePlan)
        {
            std::cout << "PRISM_PLAN job_id=" << job.jobId << " mode=" << mode
                      << " start=" << job.submitSec << " run=" << job.runSec
                      << " workers=" << plan.workers.size() << " rate_gbps=" << job.rateGbps
                      << " tos=0x" << std::hex << plan.tos << std::dec
                      << " root=" << plan.rootName << " root_ip=" << plan.rootAddress
                      << " decision=" << plan.decisionMode
                      << " confidence=" << std::fixed << std::setprecision(6) << plan.confidence
                      << " ci_width_sec=" << plan.ciWidthSec
                      << " priority_level=" << plan.priorityLevel
                      << " admission_delay_sec=" << plan.admissionDelaySec
                      << " effective_start_sec=" << plan.effectiveStartSec
                      << " uplink_stop_sec=" << plan.uplinkStopSec
                      << " downlink_stop_sec=" << plan.downlinkStopSec
                      << " cost_placement=" << plan.placementCost
                      << " cost_routing=" << plan.routingCost
                      << " cost_ina=" << plan.inaCost
                      << " total_cost=" << plan.totalCost << std::endl;
        }
    }

    FlowMonitorHelper flowmon;
    Ptr<FlowMonitor> monitor = flowmon.InstallAll();

    double stopTime = simLimit > 0.0 ? simLimit : (lastStop + stopSlack);
    Simulator::Stop(Seconds(stopTime));

    std::cout << "PRISM_SIM_START trace=" << trace << " mode=" << mode << " jobs=" << plans.size()
              << " hosts=" << hostCount << " leafs=" << leafCount << " spines=" << spineCount
              << " stop=" << stopTime << " queue_disc=" << queueDisc << std::endl;

    Simulator::Run();

    uint64_t totalRxBytes = 0;
    double weightedGoodput = 0.0;
    for (auto& item : statsByJob)
    {
        uint32_t jobId = item.first;
        JobStats& js = item.second;
        auto sinkIt = sinkByJob.find(jobId);
        if (sinkIt != sinkByJob.end() && sinkIt->second)
        {
            js.rxBytes = sinkIt->second->GetTotalRx();
        }
        auto downlinkIt = downlinkSinksByJob.find(jobId);
        if (downlinkIt != downlinkSinksByJob.end())
        {
            for (const Ptr<PacketSink>& sink : downlinkIt->second)
            {
                if (sink)
                {
                    js.downlinkRxBytes += sink->GetTotalRx();
                }
            }
        }
        uint64_t jobRxBytes = js.rxBytes + js.downlinkRxBytes;
        totalRxBytes += jobRxBytes;
        double duration = std::max(1e-9, js.stop - js.start);
        double goodputGbps = static_cast<double>(jobRxBytes) * 8.0 / duration / 1e9;
        weightedGoodput += goodputGbps * js.intensity;
        double delivery = js.txBytes > 0 ? static_cast<double>(jobRxBytes) / static_cast<double>(js.txBytes) : 0.0;
        std::cout << "PRISM_JOB_RESULT job_id=" << jobId << " root=" << js.rootName
                  << " workers=" << js.workers << " tos=0x" << std::hex << js.tos << std::dec
                  << " decision=" << js.decisionMode
                  << " confidence=" << std::fixed << std::setprecision(6) << js.confidence
                  << " total_cost=" << js.totalCost
                  << " priority_level=" << js.priorityLevel
                  << " admission_delay_sec=" << js.admissionDelaySec
                  << " effective_start_sec=" << js.effectiveStartSec
                  << " completion_sec=" << js.completionSec
                  << " jct_sec=" << (js.completionSec - js.start)
                  << " tx_bytes=" << js.txBytes << " rx_bytes=" << jobRxBytes
                  << " uplink_rx_bytes=" << js.rxBytes
                  << " downlink_rx_bytes=" << js.downlinkRxBytes
                  << " delivery=" << std::fixed << std::setprecision(6) << delivery
                  << " goodput_gbps=" << goodputGbps << " weighted_goodput=" << goodputGbps * js.intensity
                  << std::endl;
    }

    monitor->CheckForLostPackets();
    Ptr<Ipv4FlowClassifier> classifier = DynamicCast<Ipv4FlowClassifier>(flowmon.GetClassifier());
    std::map<FlowId, FlowMonitor::FlowStats> flowStats = monitor->GetFlowStats();
    uint64_t flowRxBytes = 0;
    uint64_t qdiscDropPackets = 0;
    uint64_t qdiscDropBytes = 0;

    for (const auto& entry : flowStats)
    {
        Ipv4FlowClassifier::FiveTuple tuple = classifier->FindFlow(entry.first);
        const FlowMonitor::FlowStats& st = entry.second;
        flowRxBytes += st.rxBytes;
        if (st.packetsDropped.size() > Ipv4FlowProbe::DROP_QUEUE_DISC)
        {
            qdiscDropPackets += st.packetsDropped[Ipv4FlowProbe::DROP_QUEUE_DISC];
            qdiscDropBytes += st.bytesDropped[Ipv4FlowProbe::DROP_QUEUE_DISC];
        }
        std::cout << "PRISM_FLOW id=" << entry.first << " src=" << tuple.sourceAddress
                  << " dst=" << tuple.destinationAddress << " sport=" << tuple.sourcePort
                  << " dport=" << tuple.destinationPort << " tx_packets=" << st.txPackets
                  << " rx_packets=" << st.rxPackets << " tx_bytes=" << st.txBytes
                  << " rx_bytes=" << st.rxBytes;
        auto dscpCounts = classifier->GetDscpCounts(entry.first);
        for (auto dscp : dscpCounts)
        {
            std::cout << " dscp_0x" << std::hex << static_cast<uint32_t>(dscp.first) << std::dec
                      << "=" << dscp.second;
        }
        std::cout << std::endl;
    }

    uint64_t queueDiscDrops = 0;
    uint64_t queueDiscDropBytes = 0;
    for (const QueueDiscContainer& container : qdiscs)
    {
        for (uint32_t i = 0; i < container.GetN(); ++i)
        {
            QueueDisc::Stats st = container.Get(i)->GetStats();
            queueDiscDrops += st.GetNDroppedPackets(QueueDisc::INTERNAL_QUEUE_DROP);
            queueDiscDropBytes += st.GetNDroppedBytes(QueueDisc::INTERNAL_QUEUE_DROP);
        }
    }

    uint32_t proactiveDecisions = 0;
    uint32_t reactiveDecisions = 0;
    uint32_t predictedDecisions = 0;
    for (const PlannedJob& plan : plans)
    {
        if (plan.predictionAvailable)
        {
            ++predictedDecisions;
        }
        if (plan.decisionMode.rfind("PROACTIVE", 0) == 0 || plan.decisionMode.rfind("RH_PROACTIVE", 0) == 0 ||
            plan.decisionMode == "MILP_ORACLE")
        {
            ++proactiveDecisions;
        }
        else if (plan.decisionMode.rfind("REACTIVE_FALLBACK", 0) == 0 ||
                 plan.decisionMode.rfind("RH_REACTIVE_FALLBACK", 0) == 0 ||
                 plan.decisionMode.rfind("RH_FALLBACK", 0) == 0)
        {
            ++reactiveDecisions;
        }
    }

    std::cout << "PRISM_SUMMARY mode=" << mode << " jobs=" << plans.size()
              << " total_sink_rx_bytes=" << totalRxBytes << " total_flow_rx_bytes=" << flowRxBytes
              << " weighted_goodput=" << std::fixed << std::setprecision(6) << weightedGoodput
              << " predictions_available=" << predictedDecisions
              << " proactive_decisions=" << proactiveDecisions
              << " reactive_decisions=" << reactiveDecisions
              << " flow_qdisc_drop_packets=" << qdiscDropPackets
              << " flow_qdisc_drop_bytes=" << qdiscDropBytes
              << " queue_disc_drop_packets=" << queueDiscDrops
              << " queue_disc_drop_bytes=" << queueDiscDropBytes
              << " sim_time=" << Simulator::Now().GetSeconds() << std::endl;

    Simulator::Destroy();
    return 0;
}
