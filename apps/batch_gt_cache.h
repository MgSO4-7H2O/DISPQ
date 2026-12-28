#pragma once

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>

#include "common/config.h"
#include "common/prebuilt_index.h"
#include "index/ivf.h"
#include "whitening/whitening.h"

namespace ann::eval::run_eval {

// Bind the GT stream to the serialized Main and the requested build parameters.
inline uint64_t BatchFingerprint(const void* data, size_t n,
                                 uint64_t h = 14695981039346656037ULL) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) h = (h ^ bytes[i]) * 1099511628211ULL;
  return h;
}

inline uint64_t BatchMainFingerprint(const PrebuiltMainIndexArtifact& artifact) {
  return BatchFingerprint(artifact.index_bytes.data(), artifact.index_bytes.size(),
      BatchFingerprint(artifact.whitening_bytes.data(), artifact.whitening_bytes.size()));
}

inline Status SaveBatchMain(const std::string& dir, const PrebuiltMainIndexMetadata& metadata,
                            std::shared_ptr<IVFIndex>& index, WhiteningModel& whitening,
                            uint64_t* fingerprint, bool ssd) {
  PrebuiltMainIndexArtifact artifact;
  artifact.metadata = metadata;
  auto bytes = index->Serialize();
  if (!bytes.ok()) return bytes.status();
  artifact.index_bytes = std::move(bytes.value());
  if (metadata.use_whitening) {
    auto model = whitening.Serialize();
    if (!model.ok()) return model.status();
    artifact.whitening_bytes = std::move(model.value());
  }
  *fingerprint = BatchMainFingerprint(artifact);
  auto saved = SavePrebuiltMainIndex(dir, artifact);
  if (!saved.ok()) return saved.status();
  // Deserialize reconstructs the inverse transform used by later rebuilds.
  // Start both passes with the exact same serialized representation.
  if (metadata.use_whitening) {
    auto status = whitening.Deserialize(artifact.whitening_bytes);
    if (!status.ok()) return status;
  }
  if (ssd) index = CreateBatchSSDMainIndex(metadata.total_rows);
  return index->Deserialize(artifact.index_bytes);
}

class BatchGTCache {
 public:
  using Rows = std::vector<std::vector<DocId>>;
  bool preparing = false;
  Rows last;

  Status Open(const Config& config, bool prepare, uint64_t fingerprint) {
    const auto& dir = config.batch_cache_dir;
    preparing = prepare;
    path_ = std::filesystem::path(dir) / "snapshot_gt.bin";
    temp_ = path_;
    temp_ += ".tmp";
    file_.open(prepare ? temp_ : path_, std::ios::binary |
        (prepare ? std::ios::out | std::ios::trunc : std::ios::in));
    if (!file_) return Status::IOError("Cannot open batch GT in " + dir);
    using Signature = std::array<uint64_t, 9>;
    const Signature signature{fingerprint, config.ivf_nlist, config.pq_enable, config.pq_m,
                              config.pq_nbits, config.pq_residual, config.use_cosine,
                              config.pq_codebook_dimension_major, config.pq_codes_subquantizer_major};
    if (prepare) {
      file_.write(reinterpret_cast<const char*>(signature.data()), sizeof(signature));
    } else {
      Signature stored{};
      file_.read(reinterpret_cast<char*>(stored.data()), sizeof(stored));
      if (stored != signature)
        return Status::InvalidArgument("Batch GT and initial Main/config mismatch. Prepare again.");
    }
    if (!file_) return Status::IOError("Cannot access batch GT header");
    return Status::OK();
  }

  // Binary records in evaluation order. Validate the actual transformed inputs,
  // including the live ID set (pending Delta rows may be absent).
  Status Transfer(uint32_t seen, VersionId version, const MatrixRM& x, const MatrixRM& q,
                  uint32_t k, size_t live_rows, const std::vector<uint8_t>& mask,
                  const uint64_t* generated_prefix = nullptr) {
    if (version != version_ || seen < hashed_) {
      version_ = version;
      hashed_ = 0;
      prefix_ = seed;
    }
    if (generated_prefix) {
      prefix_ = *generated_prefix;
      hashed_ = seen;
    } else if (seen > hashed_) {
      prefix_ = BatchFingerprint(x.data() + static_cast<size_t>(hashed_) * x.cols(),
                     static_cast<size_t>(seen - hashed_) * x.cols() * sizeof(float), prefix_);
      hashed_ = seen;
    }
    const size_t width = std::min<size_t>(k, live_rows);
    const size_t nq = static_cast<size_t>(q.rows());
    using Header = std::array<uint64_t, 10>;
    Header header{0x4453505147540001ULL, seen, version, static_cast<uint64_t>(q.cols()),
                  nq, k, live_rows, prefix_, BatchFingerprint(q.data(), q.size() * sizeof(float)),
                  BatchFingerprint(mask.data(), mask.size())};
    const std::string label = "batch GT at base_rows=" + std::to_string(seen);
    if (preparing) {
      if (last.size() != nq) return Status::Internal("Invalid " + label);
      file_.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
    } else {
      Header stored{};
      file_.read(reinterpret_cast<char*>(stored.data()), sizeof(stored));
      if (!file_ || stored != header)
        return Status::InvalidArgument("Missing or incompatible " + label + ". Prepare again.");
      last.assign(nq, std::vector<DocId>(width));
    }
    uint64_t checksum = seed;
    for (auto& row : last) {
      if (row.size() != width) return Status::Internal("Invalid width for " + label);
      auto* bytes = reinterpret_cast<char*>(row.data());
      const size_t len = width * sizeof(DocId);
      if (preparing) file_.write(bytes, len);
      else file_.read(bytes, len);
      if (!file_) return Status::IOError("Incomplete " + label);
      checksum = BatchFingerprint(bytes, len, checksum);
      if (!preparing) {
        for (DocId id : row)
          if (id >= seen || !(mask[id / 8] & (1u << (id % 8))))
            return Status::InvalidArgument("Non-live ID in " + label);
      }
    }
    if (preparing) {
      file_.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
    } else {
      uint64_t stored = 0;
      file_.read(reinterpret_cast<char*>(&stored), sizeof(stored));
      if (stored != checksum) return Status::InvalidArgument("Corrupt " + label);
    }
    if (!file_) return Status::IOError("Incomplete " + label);
    std::cout << "[BATCH_GT] " << (preparing ? "prepared " : "loaded ") << label << std::endl;
    return Status::OK();
  }

  Status Finish() {
    if (last.empty()) return Status::InvalidArgument("No batch GT snapshots");
    if (!preparing && file_.peek() != std::char_traits<char>::eof())
      return Status::InvalidArgument("Unexpected extra batch GT snapshots");
    file_.close();
    if (file_.fail()) return Status::IOError("Failed to close batch GT");
    if (preparing) {
      std::error_code ec;
      std::filesystem::rename(temp_, path_, ec);
      if (ec) return Status::IOError("Cannot publish batch GT: " + ec.message());
    }
    return Status::OK();
  }

 private:
  static constexpr uint64_t seed = 14695981039346656037ULL;
  std::fstream file_;
  std::filesystem::path path_, temp_;
  uint32_t hashed_ = 0;
  VersionId version_ = 0;
  uint64_t prefix_ = seed;
};

}  // namespace ann::eval::run_eval
