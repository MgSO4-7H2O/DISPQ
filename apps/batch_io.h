#pragma once

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include "eval_memory.h"

namespace ann::eval::run_eval {

class BatchIO {
  using Path = std::filesystem::path;
  using Value = std::optional<uint64_t>;
  using IO = std::array<Value, 4>;
  using Counters = std::map<std::string, IO>;

  struct Mount {
    std::string id, device, root, point, type, source;
  };

  static std::string Unescape(std::string s) {
    // /proc/self/mountinfo uses octal escapes, including for backslash itself.
    for (size_t i = 0; i + 3 < s.size(); ++i) {
      if (s[i] != '\\' || s.find_first_not_of("01234567", i + 1) < i + 4) continue;
      char c = (s[i + 1] - '0') * 64 + (s[i + 2] - '0') * 8 + s[i + 3] - '0';
      s.replace(i, 4, 1, c);
    }
    return s;
  }

  static std::vector<Mount> Mounts() {
    std::ifstream file("/proc/self/mountinfo");
    std::vector<Mount> mounts;
    std::string line;
    while (std::getline(file, line)) {
      Mount m;
      std::istringstream in(line);
      std::string token;
      in >> m.id >> token >> m.device >> m.root >> m.point;
      while (in >> token && token != "-") {}
      if (!(in >> m.type >> m.source)) continue;
      m.root = Unescape(m.root);
      m.point = Unescape(m.point);
      m.source = Unescape(m.source);
      mounts.push_back(std::move(m));
    }
    return mounts;
  }

  static Path Cgroup() {
    std::ifstream file("/proc/self/cgroup");
    if (!file) {
      const int error = errno;
      std::cerr << "[SSD_STATS] /proc/self/cgroup: " << std::strerror(error) << '\n';
      return {};
    }
    std::string line;
    while (std::getline(file, line)) {
      if (line.compare(0, 3, "0::") != 0) continue;
      const std::string path = line.substr(3);
      if (path.empty() || path == "/.." || path.find("/../") != std::string::npos) break;
      const auto mounts = Mounts();
      for (const auto& m : mounts) {
        if (m.type != "cgroup2") continue;
        // Account for bind mounts of a subtree and namespace-relative membership.
        auto relative = path;
        if (m.root != "/" && (path == m.root || path.find(m.root + "/") == 0))
          relative.erase(0, m.root.size());
        Path dir = Path(m.point) / Path(relative).relative_path();
        if (access((dir / "cgroup.procs").c_str(), F_OK) != 0) continue;
        if (m.root == "/" || relative != path) return dir;
        // A namespace-relative path can also exist under an unrelated bind mount.
        std::ifstream procs(dir / "cgroup.procs");
        pid_t pid;
        while (procs >> pid) if (pid == getpid()) return dir;
      }
      std::cerr << "[SSD_STATS] No visible cgroup2 mount for " << path << '\n';
      return {};
    }
    std::cerr << "[SSD_STATS] No usable v2 membership in /proc/self/cgroup\n";
    return {};
  }

  static std::string Json(const std::string& value) {
    if (value.empty()) return "null";
    std::string out = eval_memory::JsonEscape(value);
    for (size_t i = 0; i < out.size(); ++i) {
      if (out[i] == '\t') out.replace(i, 1, "\\t");
      else if (out[i] == '\r') out.replace(i, 1, "\\r");
    }
    return '"' + out + '"';
  }

  static std::string Token(const Path& path) {
    std::string token;
    std::ifstream(path) >> token;
    return token;
  }

  // A partition is normally accounted to its whole disk. Follow dm/md slaves
  // to the bottom, deduplicating disks shared by multiple paths or partitions.
  using Disks = std::map<std::string, Path>;
  static void BackingDisks(Path node, Disks& disks) {
    std::error_code ec;
    node = std::filesystem::canonical(node, ec);
    if (ec) return;
    if (std::filesystem::exists(node / "partition", ec)) node = node.parent_path();
    bool has_slaves = false;
    std::filesystem::directory_iterator it(node / "slaves", ec), end;
    for (; !ec && it != end; it.increment(ec)) {
      has_slaves = true;
      BackingDisks(it->path(), disks);
    }
    if (!has_slaves && !ec) {
      auto id = Token(node / "dev");
      if (!id.empty()) disks.emplace(id, node);
    }
  }

  Path dir_;
  std::optional<Counters> start_;
  Counters device_start_;
  std::vector<std::string> stat_ids_;
  Value sampled_peak_;
  std::string device_, whole_disk_;
  Disks disks_;
  std::vector<std::string> mappings_;
  bool new_mapping_ = false;

  Value Memory(const char* name, bool report = false) const {
    if (dir_.empty()) return {};
    auto path = dir_ / name;
    std::ifstream file(path);
    const int error = errno;
    uint64_t n;
    if (file >> n) return n;
    if (report)
      std::cerr << "[SSD_STATS] " << path << ": "
                << (file.is_open() ? "invalid or unreadable counter" : std::strerror(error)) << '\n';
    return {};
  }

  std::optional<Counters> ReadIO(bool report = false) const {
    const Path path = dir_ / "io.stat";
    std::ifstream file(path);
    if (!file) {
      if (report) {
        const int error = errno;
        std::cerr << "[SSD_STATS] " << path << ": " << std::strerror(error);
        if (error == ENOENT) {
          std::string controllers;
          std::ifstream available(dir_ / "cgroup.controllers");
          std::getline(available, controllers);
          std::cerr << ". Check parent cgroup.subtree_control (+io). Available controllers: "
                    << controllers;
        }
        std::cerr << ". Will try whole-device statistics.\n";
      }
      return {};
    }
    Counters counters;
    std::string line, id, token;
    const char* keys[] = {"rbytes=", "wbytes=", "rios=", "wios="};
    while (std::getline(file, line)) {
      std::istringstream row(line);
      if (!(row >> id)) continue;
      while (row >> token) {
        for (size_t i = 0; i < 4; ++i) {
          if (token.find(keys[i]) != 0) continue;
          uint64_t n;
          if (std::istringstream(token.substr(token.find('=') + 1)) >> n)
            counters[id][i] = n;
        }
      }
    }
    if (file.bad() || (counters.empty() && !id.empty())) {
      if (report) std::cerr << "[SSD_STATS] Cannot parse device counters in " << path << '\n';
      return {};
    }
    return counters;  // An idle cgroup may have no device rows yet.
  }

  // Linux block stat fields 1, 3, 5 and 7. Sector counts use 512-byte units
  // regardless of the device's logical or physical sector size.
  static IO DeviceStat(const std::string& id) {
    std::ifstream file(Path("/sys/dev/block") / id / "stat");
    uint64_t reads, read_sectors, writes, write_sectors, skip;
    if (!(file >> reads >> skip >> read_sectors >> skip >> writes >> skip >> write_sectors))
      return {};
    return {read_sectors, write_sectors, reads, writes};
  }

  static bool AddDelta(IO& total, const IO& current, const IO& base) {
    for (size_t i = 0; i < total.size(); ++i) {
      if (!base[i] || !current[i] || *current[i] < *base[i]) return false;
      *total[i] += *current[i] - *base[i];
    }
    return true;
  }

  IO DeviceDeltas() const {
    if (stat_ids_.empty()) return {};
    IO delta{0, 0, 0, 0};
    for (const auto& id : stat_ids_) {
      if (!AddDelta(delta, DeviceStat(id), device_start_.at(id))) return {};
    }
    *delta[0] *= 512;
    *delta[1] *= 512;
    return delta;
  }

  IO CgroupDeltas(std::vector<std::string>& ids) const {
    if (!start_ || device_.empty()) return {};
    auto now = ReadIO();
    if (!now) return {};
    // Choose one accounting layer. Never add a mapped device to its slaves,
    // or a partition to its parent. Do not substitute an ancestor cgroup.
    if (now->count(device_)) ids.push_back(device_);
    else if (now->count(whole_disk_)) ids.push_back(whole_disk_);
    else {
      for (const auto& disk : disks_) {
        if (!now->count(disk.first)) { ids.clear(); return {}; }
        ids.push_back(disk.first);
      }
    }
    if (ids.empty()) return {};
    IO delta{0, 0, 0, 0};
    for (const auto& id : ids) {
      const auto& current = now->at(id);
      auto it = start_->find(id);
      // A device first listed after a successful baseline read starts at 0.
      const IO base = it == start_->end() ? IO{0, 0, 0, 0} : it->second;
      if (!AddDelta(delta, current, base)) return {};
    }
    return delta;
  }

 public:
  BatchIO() : dir_(Cgroup()) {
    if (dir_.empty()) return;
    std::cout << "[SSD_STATS] cgroup=" << dir_ << '\n';
    Memory("memory.current", true);
    if (!Memory("memory.peak", true))
      std::cerr << "[SSD_STATS] Kernel peak unavailable. Reporting sampled peak separately.\n";
    start_ = ReadIO(true);  // Before the dataset, index or temporary files are opened.
  }

  void Mapping(int fd, const std::string& name) {
    const auto number = std::to_string(fd);
    std::error_code ec;
    auto path = std::filesystem::read_symlink("/proc/self/fd/" + number, ec);
    if (ec) path = std::filesystem::canonical(name, ec);
    struct stat st{};
    device_.clear();
    if (fstat(fd, &st) == 0)
      device_ = std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
    else std::cerr << "[SSD_STATS] fstat: " << std::strerror(errno) << '\n';

    std::ifstream info("/proc/self/fdinfo/" + number);
    std::string key, mount_id;
    while (info >> key) {
      if (key == "mnt_id:") { info >> mount_id; break; }
    }
    Mount mount;
    for (const auto& m : Mounts()) {
      if (m.id == mount_id) { mount = m; break; }
      if (m.device == device_ && m.point.size() > mount.point.size() &&
          (m.point == "/" || path.string().find(m.point + "/") == 0)) mount = m;
    }

    whole_disk_.clear();
    disks_.clear();
    std::string device_name = mount.source;
    if (!device_.empty()) {
      auto node = std::filesystem::canonical(Path("/sys/dev/block") / device_, ec);
      if (!ec) {
        device_name = node.filename().string();
        if (std::filesystem::exists(node / "partition", ec)) node = node.parent_path();
        whole_disk_ = Token(node / "dev");
        BackingDisks(node, disks_);
      }
    }
    // Capture the fallback baseline before ftruncate/mmap, even if io.stat
    // is available now. Rebuilds on the same disks retain the first baseline.
    stat_ids_.clear();
    for (const auto& disk : disks_) stat_ids_.push_back(disk.first);
    if (stat_ids_.empty() && !whole_disk_.empty()) stat_ids_.push_back(whole_disk_);
    for (const auto& id : stat_ids_) {
      if (device_start_.count(id)) continue;
      auto baseline = DeviceStat(id);
      if (!baseline[0])
        std::cerr << "[SSD_STATS] Cannot read /sys/dev/block/" << id << "/stat\n";
      device_start_.emplace(id, baseline);
    }
    std::ostringstream out;
    out << "{\"generation\":" << mappings_.size()
        << ",\"path\":" << Json(path.string()) << ",\"mount_point\":" << Json(mount.point)
        << ",\"filesystem\":" << Json(mount.type) << ",\"mount_source\":" << Json(mount.source)
        << ",\"device\":" << Json(device_name) << ",\"major_minor\":" << Json(device_)
        << ",\"physical_devices\":[";
    for (const auto& disk : disks_) {
      const auto rotation = Token(disk.second / "queue/rotational");
      if (disk.first != disks_.begin()->first) out << ',';
      out << "{\"name\":" << Json(disk.second.filename().string())
          << ",\"major_minor\":" << Json(disk.first) << ",\"rotational\":"
          << (rotation == "0" || rotation == "1" ? rotation : "null") << '}';
    }
    out << "]}";
    mappings_.push_back(out.str());
    new_mapping_ = true;
    std::cout << "[SSD_MAPPING] " << mappings_.back() << std::endl;
    if (disks_.empty())
      std::cerr << "[SSD_STATS] No physical device resolved in sysfs for " << device_ << '\n';
  }

  std::string Mappings() const {
    std::ostringstream out;
    out << "\"ssd_mappings\": [";
    for (size_t i = 0; i < mappings_.size(); ++i)
      out << (i ? ", " : "") << mappings_[i];
    out << "], ";
    return out.str();
  }

  std::string Sample(uint64_t main, uint64_t rebuilding, uint64_t delta) {
    Value anon, file;
    if (!dir_.empty()) {
      std::ifstream stats(dir_ / "memory.stat");
      std::string key;
      uint64_t n;
      while (stats >> key >> n) {
        if (key == "anon") anon = n;
        if (key == "file") file = n;
      }
    }
    std::ostringstream out;
    auto field = [&](const char* name, Value n) {
      out << '"' << name << "\": ";
      if (n) out << *n;
      else out << "null";
      out << ", ";
    };
    const auto current = Memory("memory.current");
    if (current && (!sampled_peak_ || *current > *sampled_peak_)) sampled_peak_ = current;
    field("cgroup_memory_current_bytes", current);
    field("cgroup_memory_peak_bytes", Memory("memory.peak"));
    field("cgroup_memory_sampled_peak_bytes", sampled_peak_);
    field("cgroup_memory_anon_bytes", anon);
    field("cgroup_memory_file_bytes", file);
    field("ssd_main_vector_bytes", main);
    field("ssd_rebuild_vector_bytes", rebuilding);
    field("delta_vector_bytes", delta);
    std::vector<std::string> ids;
    auto io = CgroupDeltas(ids);
    std::string source = "cgroup";
    if (!io[0]) {
      ids.clear();
      io = DeviceDeltas();
      source = io[0] ? "device_stat" : "unavailable";
      if (io[0]) ids = stat_ids_;
    }
    if (new_mapping_) {
      out << "\"ssd_mapping_created\": " << mappings_.back() << ", ";
      std::cout << "[SSD_STATS] ssd_io_source=" << source;
      if (ids.empty()) std::cout << " (no usable counters for " << device_ << ")";
      else if (source == "device_stat")
        std::cout << " (whole-device I/O, all processes)";
      std::cout << '\n';
      new_mapping_ = false;
    }
    out << "\"ssd_io_source\": \"" << source << "\", ";
    out << "\"ssd_io_devices\": [";
    for (size_t i = 0; i < ids.size(); ++i) out << (i ? ", " : "") << Json(ids[i]);
    out << "], ";
    const char* names[] = {"ssd_read_bytes", "ssd_write_bytes", "ssd_read_ios", "ssd_write_ios"};
    for (size_t i = 0; i < io.size(); ++i) field(names[i], io[i]);
    return out.str();
  }
};

}  // namespace ann::eval::run_eval
