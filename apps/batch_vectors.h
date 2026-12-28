#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "batch_gt_cache.h"
#include "batch_io.h"
#include "common/vector_accessor.h"
#include "eval_memory.h"

namespace ann::eval::run_eval {

// One instance per generation. Unlink at creation so a killed run cannot leave
// a large stale file, even when a rebuild has two mappings open.
class MainMapping {
 public:
  MainMapping() = default;
  MainMapping(const MainMapping&) = delete;
  MainMapping& operator=(const MainMapping&) = delete;
  ~MainMapping() {
    if (data_) munmap(data_, capacity_);
    if (fd_ >= 0) close(fd_);
  }

  Status Open(const std::filesystem::path& dir, uint32_t rows, uint32_t dim, BatchIO* io) {
    static_assert(sizeof(off_t) >= 8 && sizeof(size_t) >= 8);
    if (!rows || !dim || rows > std::numeric_limits<off_t>::max() / sizeof(float) / dim)
      return Status::InvalidArgument("Invalid Main SSD capacity");
    dim_ = dim;
    capacity_ = uint64_t(rows) * dim * sizeof(float);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return Status::IOError("SSD directory " + dir.string() + ": " + ec.message());
    path_ = (dir / "main-XXXXXX").string();
    fd_ = mkstemp(path_.data());
    if (fd_ < 0) {
      const int error = errno;
      return Status::IOError("Main SSD mkstemp in " + dir.string() + ": " + std::strerror(error));
    }
    if (io) io->Mapping(fd_, path_);
    if (unlink(path_.c_str()) != 0) return FileError("unlink", errno);
    if (ftruncate(fd_, capacity_) != 0) return FileError("ftruncate", errno);
    void* addr = mmap(nullptr, capacity_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (addr == MAP_FAILED) return FileError("mmap", errno);
    data_ = static_cast<float*>(addr);
    return Status::OK();
  }

  uint32_t rows() const { return rows_; }
  uint64_t bytes() const { return uint64_t(rows_) * dim_ * sizeof(float); }
  Eigen::Map<const MatrixRM> view() const { return {data_, rows_, dim_}; }

  Status Append(Eigen::Ref<const MatrixRM> block) {
    const uint64_t length = uint64_t(block.size()) * sizeof(float);
    if (block.cols() != dim_ || length > capacity_ - bytes())
      return Status::InvalidArgument("Main SSD append outside mapping");
    if (!length) return Status::OK();
    // Reserve just the written extent before faulting in shared writable pages.
    int error = posix_fallocate(fd_, bytes(), length);
    if (error) return FileError("posix_fallocate", error);
    Eigen::Map<MatrixRM> dst(data_ + uint64_t(rows_) * dim_, block.rows(), dim_);
    dst = block;
    rows_ += block.rows();
    return Status::OK();
  }

  Status Flush() const {
    if (fdatasync(fd_) != 0) return FileError("fdatasync", errno);
    return Status::OK();
  }

  void ReleasePages() const {
    if (!bytes()) return;
    madvise(data_, bytes(), MADV_DONTNEED);
    posix_fadvise(fd_, 0, bytes(), POSIX_FADV_DONTNEED);
  }

  void SetRandomAccess(bool random) const {
    madvise(data_, capacity_, random ? MADV_RANDOM : MADV_NORMAL);
  }

 private:
  Status FileError(const char* operation, int error) const {
    return Status::IOError(std::string("Main SSD ") + operation + " " + path_ + ": " +
                           std::strerror(error));
  }

  std::string path_;  // Retain the original name for diagnostics after unlink.
  int fd_{-1};
  float* data_{nullptr};
  uint64_t capacity_{0};
  uint32_t dim_{0}, rows_{0};
};

// Delta spans include pending training rows. Their physical boundaries follow
// DocIDs, not the live counts (sliding-window deletion can leave holes).
class BatchVectors final : public VectorAccessor {
  BatchIO* io_;
  const Eigen::VectorXf* norms_{nullptr};

 public:
  explicit BatchVectors(BatchIO* io = nullptr) : io_(io) {}

  MainMapping main;
  MatrixRM active, frozen;
  uint32_t active_begin{0}, end{0};
  uint64_t prefix{14695981039346656037ULL};

  uint32_t dim() const override { return main.view().cols(); }
  uint64_t DeltaBytes() const {
    return eval_memory::MatrixBytes(active) + eval_memory::MatrixBytes(frozen);
  }
  void Hash(Eigen::Ref<const MatrixRM> block) {
    prefix = BatchFingerprint(block.data(), block.size() * sizeof(float), prefix);
  }
  void AppendDelta(MatrixRM&& block, bool fingerprint) {
    if (fingerprint) Hash(block);
    const uint32_t used = end - active_begin;
    end += block.rows();
    if (!used) {
      active = std::move(block);
      return;
    }
    const Eigen::Index needed = end - active_begin;
    if (active.rows() < needed)
      active.conservativeResize(std::max(needed, active.rows() + active.rows() / 4), dim());
    active.middleRows(used, block.rows()) = block;
  }
  void Freeze() {
    frozen.swap(active);
    active_begin = end;
  }
  Status CommitFrozen() {
    auto st = main.Append(frozen.topRows(active_begin - main.rows()));
    if (!st.ok()) return st;
    st = main.Flush();
    if (st.ok()) frozen.resize(0, 0);
    return st;
  }

  // Uses one row expression type for both resident spans.
  auto DeltaRow(DocId id) const {
    return id >= active_begin ? active.row(id - active_begin) : frozen.row(id - main.rows());
  }
  Result<Eigen::VectorXf> GetVector(DocId id) const override {
    if (id >= end) return Status::InvalidArgument("Batch DocID outside visible prefix");
    if (id < main.rows()) return Eigen::VectorXf(main.view().row(id).transpose());
    return Eigen::VectorXf(DeltaRow(id).transpose());
  }
  Result<float> GetNorm(DocId id) const override {
    if (id >= end) return Status::InvalidArgument("Batch DocID outside visible prefix");
    if (norms_) return (*norms_)(id);
    return VectorAccessor::GetNorm(id);
  }

  // Sorted DocIDs are in page/offset order for contiguous fixed-width rows.
  // Materialize callers (GT and concurrent partition workers) own their scratch.
  Status Gather(const DocId* ids, size_t count, MatrixRM* out,
                std::vector<size_t>& order) const {
    out->resize(count, dim());
    order.clear();
    order.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      if (ids[i] >= end) return Status::InvalidArgument("Invalid batch DocID");
      if (ids[i] < main.rows()) order.push_back(i);
      else out->row(i) = DeltaRow(ids[i]);
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ids[a] < ids[b]; });
    const auto mapped = main.view();
    size_t previous = count;
    for (size_t i : order) {
      if (previous != count && ids[previous] == ids[i]) out->row(i) = out->row(previous);
      else out->row(i) = mapped.row(ids[i]);
      previous = i;
    }
    return Status::OK();
  }
  Status Materialize(const std::vector<DocId>& ids, MatrixRM* out) const override {
    if (!out || ids.size() > kVectorAccessorMaterializeChunkRows)
      return Status::InvalidArgument("Invalid Batch materialization buffer or chunk size");
    std::vector<size_t> order;
    return Gather(ids.data(), ids.size(), out, order);
  }

  // Only blocks straddling a span boundary need a copy.
  Eigen::Map<const MatrixRM> Range(uint32_t begin, uint32_t count, MatrixRM& scratch) const {
    const float* data = nullptr;
    uint32_t limit = end;
    if (begin < main.rows()) {
      data = main.view().row(begin).data();
      limit = main.rows();
    } else {
      data = DeltaRow(begin).data();
      if (begin < active_begin) limit = active_begin;
    }
    if (count <= limit - begin) return {data, count, dim()};
    scratch.resize(count, dim());
    const uint32_t first = limit - begin;
    scratch.topRows(first) = Eigen::Map<const MatrixRM>(data, first, dim());
    for (uint32_t i = first; i < count; ++i) scratch.row(i) = DeltaRow(begin + i);
    return {scratch.data(), count, dim()};
  }

  Status SaveDense(const std::filesystem::path& dir, uint32_t block_rows) const {
    std::ofstream out(dir / "whitened_vectors.bin", std::ios::binary);
    const uint32_t cols = dim();
    out.write(reinterpret_cast<const char*>(&end), sizeof(end));
    out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
    MatrixRM scratch;
    for (uint32_t begin = 0; begin < end;) {
      const uint32_t n = std::min(block_rows, end - begin);
      auto block = Range(begin, n, scratch);
      out.write(reinterpret_cast<const char*>(block.data()), block.size() * sizeof(float));
      begin += n;
    }
    out.close();
    return out ? Status::OK() : Status::IOError("Failed to save cached vector blocks");
  }

  Result<VersionId> Fit(uint32_t block_rows, VersionId old_version,
                        const std::shared_ptr<WhiteningModel>& whitening) const {
    eval_memory::WhiteningMomentAccumulator acc(dim());
    MatrixRM scratch;
    for (uint32_t begin = 0; begin < end;) {
      const auto count = std::min(block_rows, end - begin);
      auto raw = whitening->InverseTransformBatch(Range(begin, count, scratch), old_version);
      if (!raw.ok()) return raw.status();
      auto status = acc.AddRawBatch(raw.value());
      if (!status.ok()) return status;
      begin += count;
    }
    return acc.FitInto(whitening);
  }

  // Shared initial build, prebuilt load and second rebuild pass. Preserve the
  // original transform block boundaries even when Main ends mid-block.
  Status Populate(const std::filesystem::path& dir, const eval_memory::BaseVectorSource& source,
                  uint32_t main_rows, uint32_t seen, uint32_t block_rows, const Config& cfg,
                  const std::shared_ptr<WhiteningModel>& whitening, VersionId version,
                  Eigen::VectorXf* norms, const BatchVectors* old = nullptr,
                  VersionId old_version = 0, std::istream* cached = nullptr) {
    const auto mapping_dir = cfg.main_vector_ssd_dir.empty()
                                 ? dir : std::filesystem::path(cfg.main_vector_ssd_dir);
    auto st = main.Open(mapping_dir, source.rows, source.dim, io_);
    if (!st.ok()) return st;
    active_begin = main_rows;
    end = seen;
    active.resize(seen - main_rows, source.dim);
    norms_ = norms;
    if (norms) norms->resize(seen);
    MatrixRM scratch;
    for (uint32_t begin = 0; begin < seen;) {
      const uint32_t count = std::min(block_rows, seen - begin);
      auto transform = [&]() -> Result<MatrixRM> {
        if (cached) {
          MatrixRM block(count, source.dim);
          if (!cached->read(reinterpret_cast<char*>(block.data()), block.size() * sizeof(float)))
            return Status::IOError("Truncated cached vector block");
          return block;
        }
        if (old && cfg.use_whitening && !cfg.use_cosine) {
          auto raw = whitening->InverseTransformBatch(old->Range(begin, count, scratch), old_version);
          if (!raw.ok()) return raw.status();
          return whitening->TransformBatch(raw.value(), version);
        }
        return eval_memory::TransformSourceRangeToIndexSpace(
            source, begin, count, cfg.use_whitening, version, whitening, cfg.use_cosine);
      };
      auto result = transform();
      if (!result.ok()) return result.status();
      const auto& block = result.value();
      if (cfg.batch_cache_mode != "off") Hash(block);
      if (norms) norms->segment(begin, count) = block.rowwise().squaredNorm();
      const uint32_t disk = begin < main_rows ? std::min(count, main_rows - begin) : 0;
      if (disk) {
        st = main.Append(block.topRows(disk));
        if (!st.ok()) return st;
      }
      if (disk < count)
        active.middleRows(begin + disk - main_rows, count - disk) = block.bottomRows(count - disk);
      begin += count;
    }
    return main.Flush();
  }
};

// One bounded gather shared by a query block. DocIDs stay attached to their
// original candidates, so neither deduplication nor tie-breaking changes.
struct RerankRows {
  const BatchVectors& vectors;
  std::vector<DocId> ids;
  MatrixRM gathered;

  explicit RerankRows(const BatchVectors& storage) : vectors(storage) {}
  uint32_t rows() const { return vectors.end; }

  void Fetch(const std::vector<SearchResult>& pools) {
    ids.clear();
    for (const auto& pool : pools)
      for (const auto& c : pool.topk)
        if (c.doc_id < vectors.main.rows()) ids.push_back(c.doc_id);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (gathered.rows() < static_cast<Eigen::Index>(ids.size()))
      gathered.resize(ids.size(), vectors.dim());
    const auto mapped = vectors.main.view();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(ids.size()); ++i)
      gathered.row(i) = mapped.row(ids[i]);
  }

  Eigen::Map<const Eigen::RowVectorXf> row(DocId id) const {
    if (id >= vectors.main.rows()) return {vectors.DeltaRow(id).data(), vectors.dim()};
    const auto i = std::lower_bound(ids.begin(), ids.end(), id) - ids.begin();
    return {gathered.row(i).data(), vectors.dim()};
  }
};

inline Eigen::Map<const MatrixRM> MainView(const BatchVectors* ssd, const MatrixRM& ram,
                                            uint32_t rows) {
  if (ssd) return ssd->main.view();
  return {ram.data(), rows, ram.cols()};
}

}  // namespace ann::eval::run_eval
