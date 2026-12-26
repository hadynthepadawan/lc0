/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with the Advanced Micro Devices (AMD) HIP Runtime Library
  or a modified version of that library, containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

#include "lc0ex_hip.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "utils/exception.h"

namespace lczero {
namespace lc0ex {
namespace {

constexpr std::uint32_t kMagic = 0x1c0e;
constexpr std::uint32_t kFormat = 1;

[[noreturn]] void ThrowHip(hipError_t status, const char* expression,
                           const char* file, int line) {
  const char* name = hipGetErrorName(status);
  const char* description = hipGetErrorString(status);

  std::string message = expression;
  message += " failed at ";
  message += file;
  message += ":";
  message += std::to_string(line);
  message += ": ";
  message += name ? name : "unknown HIP error";
  if (description) {
    message += " (";
    message += description;
    message += ")";
  }
  throw Exception(message);
}

#define LC0EX_HIP_CHECK(expression)                            \
  do {                                                          \
    const hipError_t lc0ex_status = (expression);               \
    if (lc0ex_status != hipSuccess)                             \
      ThrowHip(lc0ex_status, #expression, __FILE__, __LINE__);  \
  } while (false)

void IgnoreHip(hipError_t status) { (void)status; }

void* HostSource(const void* source) { return const_cast<void*>(source); }

std::size_t ElementSize(pblczero::Buffer::DataType type) {
  switch (type) {
    case pblczero::Buffer::DATA_TYPE_F32:
      return sizeof(float);
    case pblczero::Buffer::DATA_TYPE_U8:
      return sizeof(std::uint8_t);
    case pblczero::Buffer::DATA_TYPE_F16:
      return sizeof(std::uint16_t);
    case pblczero::Buffer::DATA_TYPE_U64:
      return sizeof(std::uint64_t);
    case pblczero::Buffer::DATA_TYPE_BF16:
      return sizeof(std::uint16_t);
    case pblczero::Buffer::DATA_TYPE_UNKNOWN:
      break;
  }
  throw Exception("Unsupported or unknown buffer data type.");
}

std::uint64_t BufferSize(const pblczero::Buffer& buffer) {
  std::uint64_t elements = 1;
  for (const auto dimension : buffer.shape()) {
    elements *= dimension;
  }
  return elements * ElementSize(buffer.data_type());
}

std::vector<std::int64_t> DefaultStrides(
    const std::vector<std::uint64_t>& shape) {
  std::vector<std::int64_t> strides(shape.size(), 1);
  if (shape.empty()) return strides;
  for (std::size_t i = shape.size() - 1; i > 0; --i) {
    strides[i - 1] = strides[i] * static_cast<std::int64_t>(shape[i]);
  }
  return strides;
}

BufferInfo MakeBufferInfo(const pblczero::Buffer& buffer) {
  std::vector<std::uint64_t> shape(buffer.shape().begin(),
                                   buffer.shape().end());
  std::vector<std::int64_t> strides;
  if (buffer.has_layout() && buffer.layout().strides_size() > 0) {
    strides.assign(buffer.layout().strides().begin(),
                   buffer.layout().strides().end());
  } else {
    strides = DefaultStrides(shape);
  }
  return {
      std::string(buffer.name()),
      buffer.data_type(),
      std::move(shape),
      std::move(strides),
      BufferSize(buffer),
      buffer.offset(),
  };
}

void CopyStridedHtoD(const std::vector<std::uint64_t>& shape,
                     const std::vector<std::int64_t>& dst_strides,
                     const std::vector<std::int64_t>& src_strides,
                     std::size_t elem_size, const std::byte* src,
                     hipDeviceptr_t dst) {
  if (shape.empty()) {
    LC0EX_HIP_CHECK(hipMemcpyHtoD(dst, HostSource(src), elem_size));
    return;
  }
  std::size_t contiguous_dim = shape.size();
  std::size_t contiguous_bytes = elem_size;
  while (contiguous_dim > 0) {
    std::size_t dim = contiguous_dim - 1;
    if (dim == shape.size() - 1) {
      if (dst_strides[dim] == 1 && src_strides[dim] == 1) {
        contiguous_bytes *= shape[dim];
        contiguous_dim = dim;
      } else {
        break;
      }
    } else {
      if (dst_strides[dim] ==
              dst_strides[dim + 1] *
                  static_cast<std::int64_t>(shape[dim + 1]) &&
          src_strides[dim] ==
              src_strides[dim + 1] *
                  static_cast<std::int64_t>(shape[dim + 1])) {
        contiguous_bytes *= shape[dim];
        contiguous_dim = dim;
      } else {
        break;
      }
    }
  }

  auto copy_dim = [&](auto& self, std::size_t dim, const std::byte* s,
                      hipDeviceptr_t d) -> void {
    if (dim >= contiguous_dim) {
      LC0EX_HIP_CHECK(hipMemcpyHtoD(d, HostSource(s), contiguous_bytes));
      return;
    }
    for (std::uint64_t i = 0; i < shape[dim]; ++i) {
      self(self, dim + 1, s + i * src_strides[dim] * elem_size,
           d + i * dst_strides[dim] * elem_size);
    }
  };
  copy_dim(copy_dim, 0, src, dst);
}

void CopyStridedDtoH(const std::vector<std::uint64_t>& shape,
                     const std::vector<std::int64_t>& dst_strides,
                     const std::vector<std::int64_t>& src_strides,
                     std::size_t elem_size, hipDeviceptr_t src,
                     std::byte* dst) {
  if (shape.empty()) {
    LC0EX_HIP_CHECK(hipMemcpyDtoH(dst, src, elem_size));
    return;
  }
  std::size_t contiguous_dim = shape.size();
  std::size_t contiguous_bytes = elem_size;
  while (contiguous_dim > 0) {
    std::size_t dim = contiguous_dim - 1;
    if (dim == shape.size() - 1) {
      if (dst_strides[dim] == 1 && src_strides[dim] == 1) {
        contiguous_bytes *= shape[dim];
        contiguous_dim = dim;
      } else {
        break;
      }
    } else {
      if (dst_strides[dim] ==
              dst_strides[dim + 1] *
                  static_cast<std::int64_t>(shape[dim + 1]) &&
          src_strides[dim] ==
              src_strides[dim + 1] *
                  static_cast<std::int64_t>(shape[dim + 1])) {
        contiguous_bytes *= shape[dim];
        contiguous_dim = dim;
      } else {
        break;
      }
    }
  }

  auto copy_dim = [&](auto& self, std::size_t dim, hipDeviceptr_t s,
                      std::byte* d) -> void {
    if (dim >= contiguous_dim) {
      LC0EX_HIP_CHECK(hipMemcpyDtoH(d, s, contiguous_bytes));
      return;
    }
    for (std::uint64_t i = 0; i < shape[dim]; ++i) {
      self(self, dim + 1, s + i * src_strides[dim] * elem_size,
           d + i * dst_strides[dim] * elem_size);
    }
  };
  copy_dim(copy_dim, 0, src, dst);
}

std::array<unsigned int, 3> LaunchDimensions(
    const std::vector<std::uint32_t>& dimensions) {
  std::array<unsigned int, 3> result = {1, 1, 1};
  for (std::size_t i = 0; i < dimensions.size(); ++i) {
    result[i] = dimensions[i];
  }
  return result;
}

std::pair<hipDeviceptr_t, hipDeviceptr_t> AllocateDeviceMemory(
    std::uint64_t size_bytes, std::uint64_t alignment_bytes) {
  const auto allocation_size = size_bytes + alignment_bytes - 1;

  hipDeviceptr_t base = 0;
  LC0EX_HIP_CHECK(hipMalloc(&base, static_cast<std::size_t>(allocation_size)));

  // HIP's hipDeviceptr_t is a void*, unlike CUDA's integer CUdeviceptr, so the
  // pointer/address conversions need reinterpret_cast.
  const auto base_address = reinterpret_cast<std::uint64_t>(base);
  const auto aligned_address =
      (base_address + alignment_bytes - 1) & ~(alignment_bytes - 1);
  return {base, reinterpret_cast<hipDeviceptr_t>(aligned_address)};
}

struct Lc0exHipAllocation {
  std::uint64_t size_bytes_ = 0;
  std::uint64_t alignment_bytes_ = 0;
  hipDeviceptr_t base_ = 0;
  hipDeviceptr_t address_ = 0;
};

struct Lc0exHipBufferPlan {
  std::uint64_t offset_bytes_ = 0;
};

struct Lc0exHipKernel {
  hipFunction_t function_ = nullptr;
  std::string name_;
  std::vector<pblczero::ParameterType> parameters_;
};

struct Lc0exHipArgument {
  enum class Kind { kAllocation, kSymbol, kParameter, kNullPointer };

  Kind kind_ = Kind::kAllocation;
  std::size_t index_ = 0;
  pblczero::Node::Argument::AllocationLocation::AllocationKind allocation_kind_ =
      pblczero::Node::Argument::AllocationLocation::ALLOCATION_UNKNOWN;
  std::uint64_t offset_ = 0;
  hipDeviceptr_t symbol_ = 0;
};

struct Lc0exHipNode {
  hipFunction_t function_ = nullptr;
  std::string name_;
  std::array<unsigned int, 3> grid_ = {1, 1, 1};
  std::array<unsigned int, 3> block_ = {1, 1, 1};
  unsigned int dynamic_shared_memory_bytes_ = 0;
  std::vector<Lc0exHipArgument> arguments_;
  std::vector<std::size_t> dependencies_;
};

// LC0EX_PROFILE=1 per-node timing (graph=off). Aggregated by node index, which
// is stable across artifacts built from the same network, so baseline and
// winners can be diffed node-for-node. Printed to stderr at exit.
struct Lc0exHipNodeTiming {
  std::string name;
  std::array<unsigned int, 3> grid = {1, 1, 1};
  double ms = 0.0;
  int count = 0;
};

void Lc0exHipProfilePrint();

bool Lc0exHipProfileEnabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("LC0EX_PROFILE");
    const bool on = v != nullptr && std::string(v) != "0";
    if (on) std::atexit(Lc0exHipProfilePrint);
    return on;
  }();
  return enabled;
}

std::vector<Lc0exHipNodeTiming>& Lc0exHipNodeProfile() {
  static std::vector<Lc0exHipNodeTiming> timings;
  return timings;
}

void Lc0exHipProfileAdd(std::size_t node_index, const Lc0exHipNode& node,
                        double ms) {
  auto& timings = Lc0exHipNodeProfile();
  if (timings.size() <= node_index) timings.resize(node_index + 1);
  auto& t = timings[node_index];
  if (t.name.empty()) {
    t.name = node.name_;
    t.grid = node.grid_;
  }
  t.ms += ms;
  t.count += 1;
}

void Lc0exHipProfilePrint() {
  auto& timings = Lc0exHipNodeProfile();
  if (timings.empty()) return;
  double total = 0.0;
  for (const auto& t : timings) total += t.ms;
  std::fprintf(stderr, "LC0EX_PROFILE per-node totals (total %.3f ms):\n",
               total);
  for (std::size_t i = 0; i < timings.size(); ++i) {
    const auto& t = timings[i];
    if (t.count == 0) continue;
    std::fprintf(stderr,
                 "  [%3zu] %-40s grid=%u,%u,%u x%-5d %10.3f ms (%5.2f%%)\n",
                 i, t.name.c_str(), t.grid[0], t.grid[1], t.grid[2], t.count,
                 t.ms, total > 0 ? 100.0 * t.ms / total : 0.0);
  }
}

class Lc0exHipExecutable;
class Lc0exHipExecution;
class Lc0exHipProgram;

struct Lc0exHipExecutionSlot {
  Lc0exHipAllocation allocation_;
  hipStream_t stream_ = nullptr;
  bool in_use_ = false;
};

// The instantiated graph belongs to the Execution, not the slot. Upstream keyed
// it on the slot and rebuilt it whenever the slot's program changed; with
// sibling executions sharing one slot, every batch-size change would rebuild it.
// One graph per (slot, program) Execution is built once and kept.
void DestroyExecutionSlot(Lc0exHipExecutionSlot& slot) {
  if (slot.stream_) IgnoreHip(hipStreamSynchronize(slot.stream_));
  if (slot.allocation_.base_) IgnoreHip(hipFree(slot.allocation_.base_));
  if (slot.stream_) IgnoreHip(hipStreamDestroy(slot.stream_));
}

class Lc0exHipProgram final : public Program {
 public:
  const ProgramInfo& GetInfo() const override { return info_; }

  std::span<const BufferInfo> GetBuffers() const override {
    return {buffer_infos_.data(), buffer_infos_.size()};
  }

  const BufferInfo* FindBuffer(std::string_view name) const override {
    const auto iter = buffer_indices_.find(std::string(name));
    return iter == buffer_indices_.end() ? nullptr
                                         : &buffer_infos_[iter->second];
  }

  std::span<const ParameterInfo> GetParameters() const override {
    return {parameters_.data(), parameters_.size()};
  }

  ProgramInfo info_;
  std::vector<ParameterInfo> parameters_;
  std::unordered_map<std::string, std::size_t> parameter_indices_;
  Lc0exHipAllocation execution_allocation_;
  std::vector<BufferInfo> buffer_infos_;
  std::vector<Lc0exHipBufferPlan> buffer_plans_;
  std::unordered_map<std::string, std::size_t> buffer_indices_;
  std::vector<Lc0exHipNode> nodes_;
};

class Lc0exHipBuffer final : public Buffer {
 public:
  Lc0exHipBuffer(Lc0exHipExecutable* executable, const BufferInfo* info,
                 hipDeviceptr_t address, hipStream_t stream = nullptr)
      : executable_(executable),
        info_(info),
        address_(address),
        stream_(stream) {}
  ~Lc0exHipBuffer() override;

  const BufferInfo& GetInfo() const override { return *info_; }
  void CopyFromHost(std::span<const std::byte> source,
                    std::optional<std::size_t> size_bytes) override;
  void CopyToHost(std::span<std::byte> destination,
                  std::optional<std::size_t> size_bytes) const override;
  void CopyFromHostAsync(std::span<const std::byte> source,
                         std::optional<std::size_t> size_bytes) override;
  void CopyToHostAsync(std::span<std::byte> destination,
                       std::optional<std::size_t> size_bytes) override;

  // Copies the staged bytes of a completed CopyToHostAsync into the caller's
  // destination. Called by Lc0exHipExecution::Synchronize().
  void CompletePendingRead();

  Lc0exHipExecutable* executable_;
  const BufferInfo* info_;
  hipDeviceptr_t address_;
  // Null for persistent buffers, which have no execution stream and therefore
  // fall back to the synchronous path.
  hipStream_t stream_ = nullptr;

 private:
  // Grows the pinned staging area to at least `size_bytes` and returns it.
  std::byte* Staging(std::size_t size_bytes);

  std::byte* staging_ = nullptr;
  std::size_t staging_size_ = 0;
  std::span<std::byte> pending_destination_;
  std::size_t pending_size_ = 0;
};

class Lc0exHipParameter final : public Parameter {
 public:
  Lc0exHipParameter(Lc0exHipExecution* execution, std::size_t slot,
                    pblczero::ParameterType type)
      : execution_(execution), slot_(slot), type_(type) {}

  const ParameterInfo& GetInfo() const override;
  bool IsSet() const override { return is_set_; }
  void Set(std::uint32_t value) override;
  void Set(const Buffer& buffer) override;
  void Reset() override;

  void* ArgumentAddress() {
    switch (type_) {
      case pblczero::ParameterType_PARAMETER_TYPE_U32:
        return &u32_;
      case pblczero::ParameterType_PARAMETER_TYPE_POINTER:
        return &pointer_;
      case pblczero::ParameterType_PARAMETER_TYPE_NULL_POINTER:
        throw Exception("Null pointer is not a runtime parameter.");
      case pblczero::ParameterType_PARAMETER_TYPE_UNKNOWN:
        break;
    }
    throw Exception("Unknown parameter type.");
  }

  Lc0exHipExecution* execution_;
  std::size_t slot_;
  pblczero::ParameterType type_;
  bool is_set_ = false;
  std::uint32_t u32_ = 0;
  hipDeviceptr_t pointer_ = 0;
};

class Lc0exHipExecutable final : public Executable {
 public:
  Lc0exHipExecutable(hipDevice_t device, GraphMode graph_mode)
      : device_(device), graph_mode_(graph_mode) {}
  GraphMode GetGraphMode() const { return graph_mode_; }
  ~Lc0exHipExecutable() override;

  const TargetInfo& GetTarget() const override { return target_; }
  std::string_view GetMetadata() const override { return metadata_; }
  std::span<const BufferInfo> GetBuffers() const override {
    return {buffer_infos_.data(), buffer_infos_.size()};
  }
  std::span<const ParameterInfo> GetParameters() const override {
    return {parameters_.data(), parameters_.size()};
  }
  std::span<const ProgramInfo> GetPrograms() const override {
    return {program_infos_.data(), program_infos_.size()};
  }

  const BufferInfo* FindBuffer(std::string_view name) const override {
    const auto iter = buffer_indices_.find(std::string(name));
    return iter == buffer_indices_.end() ? nullptr
                                         : &buffer_infos_[iter->second];
  }

  const ParameterInfo* FindParameter(std::string_view name) const override {
    const auto iter = parameter_indices_.find(std::string(name));
    return iter == parameter_indices_.end() ? nullptr
                                             : &parameters_[iter->second];
  }

  const Program* FindProgram(std::string_view name) const override {
    const auto iter = program_indices_.find(std::string(name));
    return iter == program_indices_.end() ? nullptr : &programs_[iter->second];
  }

  std::size_t GetPersistentAllocationSize() const override {
    return persistent_allocation_.size_bytes_;
  }

  void CopyPersistentFromHost(
      std::span<const std::byte> source,
      std::optional<std::size_t> size_bytes = std::nullopt) override {
    const std::size_t copy_size = size_bytes.value_or(source.size());
    if (copy_size == 0 || !persistent_allocation_.address_) return;

    SetCurrent();
    LC0EX_HIP_CHECK(hipMemcpyHtoD(persistent_allocation_.address_,
                                  HostSource(source.data()), copy_size));
  }

  Buffer& GetBuffer(const BufferInfo& info) override;

  std::unique_ptr<Execution> CreateExecution(const Program& program) override;
  std::unique_ptr<Execution> CreateExecution(const Program& program,
                                             Execution* sibling) override;

  Lc0exHipExecutionSlot* AcquireExecutionSlot();
  void ReleaseExecutionSlot(Lc0exHipExecutionSlot* slot);

  void Initialize() {
    LC0EX_HIP_CHECK(hipDevicePrimaryCtxRetain(&context_, device_));
    context_retained_ = true;
    LC0EX_HIP_CHECK(hipCtxSetCurrent(context_));
  }

  void SetCurrent() const { LC0EX_HIP_CHECK(hipCtxSetCurrent(context_)); }

  hipDevice_t device_ = 0;
  hipCtx_t context_ = nullptr;
  bool context_retained_ = false;
  GraphMode graph_mode_ = GraphMode::kDag;

  TargetInfo target_;
  std::string metadata_;

  std::vector<hipModule_t> modules_;

  Lc0exHipAllocation persistent_allocation_;

  std::vector<ParameterInfo> parameters_;
  std::unordered_map<std::string, std::size_t> parameter_indices_;

  std::vector<BufferInfo> buffer_infos_;
  std::vector<Lc0exHipBufferPlan> buffer_plans_;
  std::vector<std::unique_ptr<Lc0exHipBuffer>> persistent_buffers_;
  std::unordered_map<std::string, std::size_t> buffer_indices_;

  std::vector<Lc0exHipKernel> kernels_;

  std::vector<Lc0exHipProgram> programs_;
  std::vector<ProgramInfo> program_infos_;
  std::unordered_map<std::string, std::size_t> program_indices_;

  // This is the maximum execution allocation required by any program. Slots
  // use it so that sequential executions can reuse device memory.
  Lc0exHipAllocation execution_pool_allocation_{0, 1, 0, 0};
  std::mutex execution_slots_mutex_;
  std::vector<std::unique_ptr<Lc0exHipExecutionSlot>> execution_slots_;
};

class Lc0exHipExecution final : public Execution {
 public:
  Lc0exHipExecution(Lc0exHipExecutable* executable,
                    const Lc0exHipProgram* program)
      : executable_(executable), program_(program) {}
  ~Lc0exHipExecution() override;

  Buffer& GetBuffer(const BufferInfo& info) override {
    return *buffers_[program_->buffer_indices_.find(info.name)->second];
  }

  Parameter& GetParameter(std::string_view name) override {
    return parameters_[program_->parameter_indices_.find(std::string(name))
                            ->second];
  }

  void ResetParameters() override {
    for (auto& parameter : parameters_) parameter.Reset();
  }

  void Initialize(Lc0exHipExecutionSlot* shared_slot = nullptr) {
    executable_->SetCurrent();
    if (shared_slot != nullptr) {
      slot_ = shared_slot;
      owns_slot_ = false;
    } else {
      slot_ = executable_->AcquireExecutionSlot();
    }

    buffers_.resize(program_->buffer_plans_.size());
    for (std::size_t i = 0; i < program_->buffer_plans_.size(); ++i) {
      const auto& plan = program_->buffer_plans_[i];
      auto address = slot_->allocation_.address_;
      address += plan.offset_bytes_;
      buffers_[i] = std::make_unique<Lc0exHipBuffer>(
          executable_, &program_->buffer_infos_[i], address, slot_->stream_);
    }

    parameters_.reserve(program_->parameters_.size());
    for (std::size_t i = 0; i < program_->parameters_.size(); ++i) {
      parameters_.emplace_back(this, i, program_->parameters_[i].type);
    }

    launch_arguments_.resize(program_->nodes_.size());
    allocation_argument_values_.resize(program_->nodes_.size());
    for (std::size_t node_index = 0; node_index < program_->nodes_.size();
         ++node_index) {
      const auto& node = program_->nodes_[node_index];
      auto& arguments = launch_arguments_[node_index];
      auto& allocation_values = allocation_argument_values_[node_index];
      arguments.resize(node.arguments_.size());
      allocation_values.resize(node.arguments_.size());
      for (std::size_t argument_index = 0;
           argument_index < node.arguments_.size(); ++argument_index) {
        const auto& argument = node.arguments_[argument_index];
        auto& value = allocation_values[argument_index];
        switch (argument.kind_) {
          case Lc0exHipArgument::Kind::kNullPointer:
            value = 0;
            arguments[argument_index] = &value;
            break;
          case Lc0exHipArgument::Kind::kParameter:
            arguments[argument_index] =
                parameters_[argument.index_].ArgumentAddress();
            break;
          case Lc0exHipArgument::Kind::kSymbol:
            value = argument.symbol_;
            arguments[argument_index] = &value;
            break;
          case Lc0exHipArgument::Kind::kAllocation:
            value = argument.allocation_kind_ ==
                            pblczero::Node::Argument::AllocationLocation::
                                ALLOCATION_PERSISTENT
                        ? executable_->persistent_allocation_.address_
                        : slot_->allocation_.address_;
            value += argument.offset_;
            arguments[argument_index] = &value;
            break;
        }
      }
    }
  }

  void LaunchNodes() {
    const bool prof = Lc0exHipProfileEnabled();
    std::vector<hipEvent_t> starts, ends;
    if (prof) {
      const std::size_t n = program_->nodes_.size();
      starts.resize(n);
      ends.resize(n);
      for (std::size_t i = 0; i < n; ++i) {
        hipEventCreate(&starts[i]);
        hipEventCreate(&ends[i]);
      }
    }
    for (std::size_t i = 0; i < program_->nodes_.size(); ++i) {
      const auto& node = program_->nodes_[i];
      if (prof) hipEventRecord(starts[i], slot_->stream_);
      LC0EX_HIP_CHECK(
          hipModuleLaunchKernel(node.function_, node.grid_[0], node.grid_[1],
                                node.grid_[2], node.block_[0], node.block_[1],
                                node.block_[2], node.dynamic_shared_memory_bytes_,
                                slot_->stream_, launch_arguments_[i].data(), nullptr));
      if (prof) hipEventRecord(ends[i], slot_->stream_);
    }
    if (prof) {
      hipStreamSynchronize(slot_->stream_);
      for (std::size_t i = 0; i < program_->nodes_.size(); ++i) {
        float ms = 0.0f;
        hipEventElapsedTime(&ms, starts[i], ends[i]);
        Lc0exHipProfileAdd(i, program_->nodes_[i], ms);
        hipEventDestroy(starts[i]);
        hipEventDestroy(ends[i]);
      }
    }
  }

  // Upstream's graph: edges are the node dependencies, so independent kernels
  // may be co-scheduled. R22 priced this at +25 % with one execution slot in
  // flight and -9 % with two, hence GraphMode.
  bool BuildDagGraph() {
    hipGraph_t graph = nullptr;
    LC0EX_HIP_CHECK(hipGraphCreate(&graph, 0));

    std::vector<hipGraphNode_t> graph_nodes(program_->nodes_.size(), nullptr);
    for (std::size_t i = 0; i < program_->nodes_.size(); ++i) {
      const auto& node = program_->nodes_[i];

      hipKernelNodeParams params{};
      params.func = reinterpret_cast<void*>(node.function_);
      params.gridDim = dim3(node.grid_[0], node.grid_[1], node.grid_[2]);
      params.blockDim = dim3(node.block_[0], node.block_[1], node.block_[2]);
      params.sharedMemBytes = node.dynamic_shared_memory_bytes_;
      params.kernelParams = const_cast<void**>(launch_arguments_[i].data());
      params.extra = nullptr;

      std::vector<hipGraphNode_t> deps;
      deps.reserve(node.dependencies_.size());
      for (const auto dep_idx : node.dependencies_) {
        deps.push_back(graph_nodes[dep_idx]);
      }

      LC0EX_HIP_CHECK(hipGraphAddKernelNode(&graph_nodes[i], graph, deps.data(),
                                            deps.size(), &params));
    }

    const hipError_t status = hipGraphInstantiateWithFlags(&graph_exec_, graph, 0);
    IgnoreHip(hipGraphDestroy(graph));
    if (status != hipSuccess) {
      graph_exec_ = nullptr;
      graph_failed_ = true;
      return false;
    }
    IgnoreHip(hipGraphUpload(graph_exec_, slot_->stream_));
    return true;
  }

  // Stream capture of the plain launch loop: a linear graph, so no cross-kernel
  // concurrency, only the per-launch host cost removed. Note that capture
  // *records* rather than runs, so a failed instantiate still owes the work.
  bool CaptureLinearGraph() {
    hipGraph_t graph = nullptr;
    LC0EX_HIP_CHECK(hipStreamBeginCapture(
        slot_->stream_, hipStreamCaptureModeThreadLocal));
    LaunchNodes();
    LC0EX_HIP_CHECK(hipStreamEndCapture(slot_->stream_, &graph));
    const hipError_t status = hipGraphInstantiateWithFlags(&graph_exec_, graph, 0);
    IgnoreHip(hipGraphDestroy(graph));
    if (status != hipSuccess) {
      graph_exec_ = nullptr;
      graph_failed_ = true;
      LaunchNodes();
      return false;
    }
    IgnoreHip(hipGraphUpload(graph_exec_, slot_->stream_));
    return true;
  }

  void Run() override {
    executable_->SetCurrent();
    in_flight_ = true;
    if (graph_exec_ != nullptr) {
      LC0EX_HIP_CHECK(hipGraphLaunch(graph_exec_, slot_->stream_));
      return;
    }
    // A graph freezes kernel argument values at instantiate time, so a program
    // that declares parameters is never captured.
    if (!graph_failed_ && parameters_.empty()) {
      switch (executable_->GetGraphMode()) {
        case GraphMode::kDag:
          if (BuildDagGraph()) {
            LC0EX_HIP_CHECK(hipGraphLaunch(graph_exec_, slot_->stream_));
            return;
          }
          break;
        case GraphMode::kLinear:
          // Capture recorded the work rather than running it; on success the
          // graph still has to be launched, on failure LaunchNodes already ran.
          if (CaptureLinearGraph()) {
            LC0EX_HIP_CHECK(hipGraphLaunch(graph_exec_, slot_->stream_));
          }
          return;
        case GraphMode::kOff:
          break;
      }
    }
    LaunchNodes();
  }

  void Synchronize() override {
    if (!in_flight_) return;
    executable_->SetCurrent();
    LC0EX_HIP_CHECK(hipStreamSynchronize(slot_->stream_));
    in_flight_ = false;
    for (auto& buffer : buffers_) buffer->CompletePendingRead();
  }

  Lc0exHipExecutable* executable_;
  const Lc0exHipProgram* program_;
  hipGraphExec_t graph_exec_ = nullptr;
  bool graph_failed_ = false;
  Lc0exHipExecutionSlot* slot_ = nullptr;
  bool owns_slot_ = true;
  bool in_flight_ = false;
  std::vector<std::unique_ptr<Lc0exHipBuffer>> buffers_;
  std::vector<Lc0exHipParameter> parameters_;
  std::vector<std::vector<void*>> launch_arguments_;
  std::vector<std::vector<hipDeviceptr_t>> allocation_argument_values_;
};

const ParameterInfo& Lc0exHipParameter::GetInfo() const {
  return execution_->program_->parameters_[slot_];
}

void Lc0exHipParameter::Set(std::uint32_t value) {
  u32_ = value;
  is_set_ = true;
}

void Lc0exHipParameter::Set(const Buffer& buffer) {
  pointer_ = static_cast<const Lc0exHipBuffer&>(buffer).address_;
  is_set_ = true;
}

void Lc0exHipParameter::Reset() {
  is_set_ = false;
  u32_ = 0;
  pointer_ = 0;
}

void Lc0exHipBuffer::CopyFromHost(std::span<const std::byte> source,
                                  std::optional<std::size_t> size_bytes) {
  const std::size_t copy_size = size_bytes.value_or(source.size());
  if (copy_size == 0) return;

  executable_->SetCurrent();
  const auto default_strides = DefaultStrides(info_->shape);
  if (info_->strides == default_strides) {
    LC0EX_HIP_CHECK(hipMemcpyHtoD(address_, HostSource(source.data()), copy_size));
    return;
  }

  const auto elem_size = ElementSize(info_->data_type);
  CopyStridedHtoD(info_->shape, info_->strides, default_strides, elem_size,
                  source.data(), address_);
}

void Lc0exHipBuffer::CopyToHost(std::span<std::byte> destination,
                                std::optional<std::size_t> size_bytes) const {
  const std::size_t copy_size = size_bytes.value_or(destination.size());
  if (copy_size == 0) return;

  executable_->SetCurrent();
  const auto default_strides = DefaultStrides(info_->shape);
  if (info_->strides == default_strides) {
    LC0EX_HIP_CHECK(hipMemcpyDtoH(destination.data(), address_, copy_size));
    return;
  }

  const auto elem_size = ElementSize(info_->data_type);
  CopyStridedDtoH(info_->shape, default_strides, info_->strides, elem_size,
                  address_, destination.data());
}

Lc0exHipExecutable::~Lc0exHipExecutable() {
  if (!context_retained_) return;
  if (hipCtxSetCurrent(context_) == hipSuccess) {
    absl::c_for_each(execution_slots_,
                     [](const auto& slot) { DestroyExecutionSlot(*slot); });
    if (persistent_allocation_.base_) {
      IgnoreHip(hipFree(persistent_allocation_.base_));
    }
    for (auto& module : modules_) {
      if (module) IgnoreHip(hipModuleUnload(module));
    }
  }
  IgnoreHip(hipDevicePrimaryCtxRelease(device_));
}

Lc0exHipBuffer::~Lc0exHipBuffer() {
  if (!staging_) return;
  if (executable_->context_retained_ &&
      hipCtxSetCurrent(executable_->context_) == hipSuccess) {
    IgnoreHip(hipFreeHost(staging_));
  }
  staging_ = nullptr;
}

std::byte* Lc0exHipBuffer::Staging(std::size_t size_bytes) {
  if (staging_size_ >= size_bytes) return staging_;
  if (staging_) {
    IgnoreHip(hipFreeHost(staging_));
    staging_ = nullptr;
    staging_size_ = 0;
  }
  void* host = nullptr;
  LC0EX_HIP_CHECK(hipHostAlloc(&host, size_bytes, hipHostAllocPortable));
  staging_ = static_cast<std::byte*>(host);
  staging_size_ = size_bytes;
  return staging_;
}

void Lc0exHipBuffer::CopyFromHostAsync(std::span<const std::byte> source,
                                       std::optional<std::size_t> size_bytes) {
  const std::size_t copy_size = size_bytes.value_or(source.size());
  if (copy_size == 0) return;
  if (stream_ == nullptr) {
    CopyFromHost(source, copy_size);
    return;
  }

  executable_->SetCurrent();
  std::byte* staging = Staging(copy_size);
  std::memcpy(staging, source.data(), copy_size);
  LC0EX_HIP_CHECK(hipMemcpyHtoDAsync(address_, staging, copy_size, stream_));
}

void Lc0exHipBuffer::CopyToHostAsync(std::span<std::byte> destination,
                                     std::optional<std::size_t> size_bytes) {
  const std::size_t copy_size = size_bytes.value_or(destination.size());
  if (copy_size == 0) return;
  if (stream_ == nullptr) {
    CopyToHost(destination, copy_size);
    return;
  }

  executable_->SetCurrent();
  std::byte* staging = Staging(copy_size);
  LC0EX_HIP_CHECK(hipMemcpyDtoHAsync(staging, address_, copy_size, stream_));
  pending_destination_ = destination;
  pending_size_ = copy_size;
}

void Lc0exHipBuffer::CompletePendingRead() {
  if (pending_size_ == 0) return;
  std::memcpy(pending_destination_.data(), staging_, pending_size_);
  pending_size_ = 0;
  pending_destination_ = {};
}

Lc0exHipExecution::~Lc0exHipExecution() {
  if (!executable_ || !slot_ || !executable_->context_retained_) return;
  if (hipCtxSetCurrent(executable_->context_) == hipSuccess) {
    IgnoreHip(hipStreamSynchronize(slot_->stream_));
    if (graph_exec_) {
      IgnoreHip(hipGraphExecDestroy(graph_exec_));
      graph_exec_ = nullptr;
    }
    // Buffers hold pinned staging tied to this context; free them while it is
    // still current, and before a shared slot can be handed to anyone else.
    buffers_.clear();
    if (owns_slot_) executable_->ReleaseExecutionSlot(slot_);
    slot_ = nullptr;
  }
}

Buffer& Lc0exHipExecutable::GetBuffer(const BufferInfo& info) {
  return *persistent_buffers_[buffer_indices_.find(info.name)->second];
}

Lc0exHipExecutionSlot* Lc0exHipExecutable::AcquireExecutionSlot() {
  std::lock_guard<std::mutex> lock(execution_slots_mutex_);
  const auto free_slot = absl::c_find_if(
      execution_slots_, [](const auto& slot) { return !slot->in_use_; });
  if (free_slot != execution_slots_.end()) {
    (*free_slot)->in_use_ = true;
    return free_slot->get();
  }

  auto slot = std::make_unique<Lc0exHipExecutionSlot>();
  slot->allocation_.size_bytes_ = execution_pool_allocation_.size_bytes_;
  slot->allocation_.alignment_bytes_ =
      execution_pool_allocation_.alignment_bytes_;

  SetCurrent();
  // Non-blocking: a default-flag stream serialises against the legacy default
  // stream, which defeats the overlap the async copy path exists for.
  LC0EX_HIP_CHECK(hipStreamCreateWithFlags(&slot->stream_, hipStreamNonBlocking));
  if (slot->allocation_.size_bytes_ != 0) {
    const auto memory = AllocateDeviceMemory(
        slot->allocation_.size_bytes_, slot->allocation_.alignment_bytes_);
    slot->allocation_.base_ = memory.first;
    slot->allocation_.address_ = memory.second;
  }
  auto* result = slot.get();
  execution_slots_.push_back(std::move(slot));
  result->in_use_ = true;
  return result;
}

void Lc0exHipExecutable::ReleaseExecutionSlot(Lc0exHipExecutionSlot* slot) {
  std::lock_guard<std::mutex> lock(execution_slots_mutex_);
  slot->in_use_ = false;
}

std::unique_ptr<Execution> Lc0exHipExecutable::CreateExecution(
    const Program& program) {
  return CreateExecution(program, nullptr);
}

std::unique_ptr<Execution> Lc0exHipExecutable::CreateExecution(
    const Program& program, Execution* sibling) {
  const auto* hip_program = static_cast<const Lc0exHipProgram*>(&program);
  auto execution = std::make_unique<Lc0exHipExecution>(this, hip_program);
  execution->Initialize(
      sibling == nullptr
          ? nullptr
          : static_cast<Lc0exHipExecution*>(sibling)->slot_);
  return execution;
}

void BuildModules(Lc0exHipExecutable& executable,
                  const pblczero::NeuralExecutable& source) {
  executable.modules_.reserve(source.binaries_size());
  for (const auto& binary : source.binaries()) {
    hipModule_t module = nullptr;
    LC0EX_HIP_CHECK(hipModuleLoadData(&module, binary.data().data()));
    executable.modules_.push_back(module);
  }
}

void BuildAllocation(Lc0exHipAllocation& destination,
                     const pblczero::Allocation& source) {
  destination.size_bytes_ = source.size_bytes();
  destination.alignment_bytes_ = source.alignment_bytes();
}

void BuildPersistentAllocation(Lc0exHipExecutable& executable,
                               const pblczero::NeuralExecutable& source) {
  if (source.has_persistent_allocation()) {
    BuildAllocation(executable.persistent_allocation_,
                    source.persistent_allocation());
    const auto memory = AllocateDeviceMemory(
        executable.persistent_allocation_.size_bytes_,
        executable.persistent_allocation_.alignment_bytes_);
    executable.persistent_allocation_.base_ = memory.first;
    executable.persistent_allocation_.address_ = memory.second;
  }
}

void BuildParameters(Lc0exHipExecutable& executable,
                     const pblczero::NeuralExecutable& source) {
  executable.parameters_.reserve(source.parameters_size());
  executable.parameter_indices_.reserve(source.parameters_size());
  for (const auto& parameter : source.parameters()) {
    if (parameter.type() ==
        pblczero::ParameterType_PARAMETER_TYPE_NULL_POINTER) {
      throw Exception("Null pointer is not a runtime parameter.");
    }
    const auto name = std::string(parameter.name());
    executable.parameters_.push_back({name, parameter.type()});
    executable.parameter_indices_.emplace(executable.parameters_.back().name,
                                          executable.parameters_.size() - 1);
  }
}

void BuildPersistentBuffers(Lc0exHipExecutable& executable,
                            const pblczero::NeuralExecutable& source) {
  executable.buffer_infos_.reserve(source.buffers_size());
  executable.buffer_plans_.reserve(source.buffers_size());
  executable.buffer_indices_.reserve(source.buffers_size());
  for (const auto& buffer : source.buffers()) {
    auto info = MakeBufferInfo(buffer);
    Lc0exHipBufferPlan plan{buffer.offset()};

    executable.buffer_infos_.push_back(std::move(info));
    executable.buffer_plans_.push_back(std::move(plan));
    executable.buffer_indices_.emplace(executable.buffer_infos_.back().name,
                                       executable.buffer_infos_.size() - 1);
  }

  executable.persistent_buffers_.resize(executable.buffer_plans_.size());
  for (std::size_t i = 0; i < executable.buffer_plans_.size(); ++i) {
    const auto& plan = executable.buffer_plans_[i];
    auto address = executable.persistent_allocation_.address_;
    address += plan.offset_bytes_;
    executable.persistent_buffers_[i] = std::make_unique<Lc0exHipBuffer>(
        &executable, &executable.buffer_infos_[i], address);
  }
}

void BuildProgramBuffers(Lc0exHipProgram& program,
                         const pblczero::Program& source) {
  program.buffer_infos_.reserve(source.buffers_size());
  program.buffer_plans_.reserve(source.buffers_size());
  program.buffer_indices_.reserve(source.buffers_size());
  for (const auto& buffer : source.buffers()) {
    auto info = MakeBufferInfo(buffer);

    program.buffer_infos_.push_back(std::move(info));
    program.buffer_plans_.push_back({buffer.offset()});
    program.buffer_indices_.emplace(program.buffer_infos_.back().name,
                                    program.buffer_infos_.size() - 1);
  }
}

void BuildKernels(Lc0exHipExecutable& executable,
                  const pblczero::NeuralExecutable& source) {
  executable.kernels_.reserve(source.kernels_size());
  for (const auto& kernel : source.kernels()) {
    hipFunction_t function = nullptr;
    LC0EX_HIP_CHECK(
        hipModuleGetFunction(&function, executable.modules_[kernel.binary_idx()],
                             std::string(kernel.function()).c_str()));

    Lc0exHipKernel plan;
    plan.function_ = function;
    plan.name_ = std::string(kernel.function());
    plan.parameters_.assign(kernel.parameters().begin(),
                            kernel.parameters().end());

    executable.kernels_.push_back(std::move(plan));
  }
}

Lc0exHipArgument BuildParameterArgument(
    Lc0exHipExecutable& executable, Lc0exHipProgram& program,
    const pblczero::Node::Argument& source) {
  const auto& global_parameter = executable.parameters_[
      executable.parameter_indices_.at(std::string(source.parameter_name()))];
  const auto [local_iter, inserted] = program.parameter_indices_.try_emplace(
      global_parameter.name, program.parameters_.size());
  if (inserted) program.parameters_.push_back(global_parameter);

  Lc0exHipArgument argument;
  argument.kind_ = Lc0exHipArgument::Kind::kParameter;
  argument.index_ = local_iter->second;
  return argument;
}

Lc0exHipArgument BuildAllocationArgument(
    const pblczero::Node::Argument& source) {
  const auto& location = source.allocation();
  Lc0exHipArgument argument;
  argument.kind_ = Lc0exHipArgument::Kind::kAllocation;
  argument.allocation_kind_ = location.kind();
  argument.offset_ = location.offset();
  return argument;
}

Lc0exHipArgument BuildSymbolArgument(
    Lc0exHipExecutable& executable, const pblczero::Node::Argument& source) {
  const auto& symbol = source.symbol();
  Lc0exHipArgument argument;
  argument.kind_ = Lc0exHipArgument::Kind::kSymbol;
  std::size_t symbol_size = 0;
  const std::string symbol_name(symbol.symbol_name());
  LC0EX_HIP_CHECK(hipModuleGetGlobal(
      &argument.symbol_, &symbol_size,
      executable.modules_[symbol.binary_idx()], symbol_name.c_str()));
  return argument;
}

Lc0exHipArgument BuildArgument(
    Lc0exHipExecutable& executable, Lc0exHipProgram& program,
    const pblczero::Node::Argument& source) {
  if (source.has_allocation()) {
    return BuildAllocationArgument(source);
  }
  if (source.has_symbol()) {
    return BuildSymbolArgument(executable, source);
  }
  return BuildParameterArgument(executable, program, source);
}

void BuildArguments(Lc0exHipExecutable& executable,
                    Lc0exHipProgram& program,
                    const pblczero::Node& source,
                    const Lc0exHipKernel& kernel,
                    Lc0exHipNode* destination) {
  auto source_argument = source.arguments().begin();
  destination->arguments_.reserve(kernel.parameters_.size());
  for (const auto parameter_type : kernel.parameters_) {
    switch (parameter_type) {
      case pblczero::ParameterType_PARAMETER_TYPE_NULL_POINTER: {
        Lc0exHipArgument argument;
        argument.kind_ = Lc0exHipArgument::Kind::kNullPointer;
        destination->arguments_.push_back(argument);
        break;
      }
      case pblczero::ParameterType_PARAMETER_TYPE_U32:
      case pblczero::ParameterType_PARAMETER_TYPE_POINTER:
        destination->arguments_.push_back(
            BuildArgument(executable, program, *source_argument++));
        break;
      case pblczero::ParameterType_PARAMETER_TYPE_UNKNOWN:
        throw Exception("The lc0ex kernel has an unknown parameter type.");
    }
  }
}

void BuildProgram(Lc0exHipExecutable& executable,
                  const pblczero::Program& source,
                  Lc0exHipProgram* destination) {
  destination->info_.name = std::string(source.name());
  destination->info_.metadata = source.metadata();
  if (source.has_execution_allocation()) {
    BuildAllocation(destination->execution_allocation_,
                    source.execution_allocation());
  }
  BuildProgramBuffers(*destination, source);

  destination->nodes_.reserve(source.nodes_size());
  for (std::size_t node_index = 0; node_index < source.nodes_size();
       ++node_index) {
    const auto& node = source.nodes(node_index);
    const auto& kernel = executable.kernels_[node.kernel_idx()];

    Lc0exHipNode plan;
    plan.function_ = kernel.function_;
    plan.name_ = kernel.name_;
    plan.grid_ = LaunchDimensions(node.grid());
    plan.block_ = LaunchDimensions(node.block());
    plan.dynamic_shared_memory_bytes_ = node.dynamic_shared_memory_bytes();
    if (plan.dynamic_shared_memory_bytes_ != 0) {
      LC0EX_HIP_CHECK(hipFuncSetAttribute(
          reinterpret_cast<const void*>(plan.function_),
          hipFuncAttributeMaxDynamicSharedMemorySize,
          plan.dynamic_shared_memory_bytes_));
    }
    BuildArguments(executable, *destination, node, kernel, &plan);
    plan.dependencies_.assign(node.dependencies().begin(),
                              node.dependencies().end());

    destination->nodes_.push_back(std::move(plan));
  }
}

void BuildPrograms(Lc0exHipExecutable& executable,
                   const pblczero::NeuralExecutable& source) {
  executable.programs_.reserve(source.programs_size());
  executable.program_infos_.reserve(source.programs_size());
  executable.program_indices_.reserve(source.programs_size());
  for (const auto& program : source.programs()) {
    const auto name = std::string(program.name());

    Lc0exHipProgram plan;
    BuildProgram(executable, program, &plan);
    executable.execution_pool_allocation_.size_bytes_ =
        std::max(executable.execution_pool_allocation_.size_bytes_,
                 plan.execution_allocation_.size_bytes_);
    executable.execution_pool_allocation_.alignment_bytes_ =
        std::max(executable.execution_pool_allocation_.alignment_bytes_,
                 plan.execution_allocation_.alignment_bytes_);
    executable.program_infos_.push_back(plan.info_);
    executable.programs_.push_back(std::move(plan));
    executable.program_indices_.emplace(name, executable.programs_.size() - 1);
  }
}

class Lc0exHipRuntime final : public Runtime {
 public:
  Lc0exHipRuntime(int device_ordinal, GraphMode graph_mode)
      : graph_mode_(graph_mode) {
    LC0EX_HIP_CHECK(hipInit(0));
    LC0EX_HIP_CHECK(hipDeviceGet(&device_, device_ordinal));
  }

  std::unique_ptr<Executable> Load(
      const pblczero::NeuralExecutable& source) override {
    if (source.magic() != kMagic) throw Exception("Invalid lc0ex magic.");
    if (source.format() != kFormat) {
      throw Exception("Unsupported lc0ex format generation.");
    }
    // hipModuleLoadData consumes AMDGPU code objects and cannot load an NVIDIA
    // CUBIN blob. Reject a clearly NVIDIA-targeted executable here so the user
    // gets an actionable message instead of a cryptic module-load failure.
    // VENDOR_AMD and VENDOR_UNKNOWN fall through to the driver, which decides.
    if (source.target().vendor() == pblczero::Target::VENDOR_NVIDIA) {
      throw Exception(std::string("The lc0ex executable was compiled for NVIDIA "
                                  "GPUs (target '")
                      + std::string(source.target().architecture())
                      + "'); lc0ex-hip requires an AMD executable (vendor "
                        "VENDOR_AMD, architecture e.g. gfx1201).");
    }

    auto executable = std::make_unique<Lc0exHipExecutable>(device_, graph_mode_);
    executable->Initialize();
    executable->target_.vendor = pblczero::Target::VENDOR_AMD;
    executable->target_.architecture =
        std::string(source.target().architecture());
    executable->metadata_ = source.metadata();

    BuildModules(*executable, source);
    BuildPersistentAllocation(*executable, source);
    BuildParameters(*executable, source);
    BuildPersistentBuffers(*executable, source);
    BuildKernels(*executable, source);
    BuildPrograms(*executable, source);
    return executable;
  }

 private:
  hipDevice_t device_ = 0;
  GraphMode graph_mode_ = GraphMode::kDag;
};

}  // namespace

std::unique_ptr<Runtime> CreateLc0exHipRuntime(int device_ordinal,
                                              GraphMode graph_mode) {
  return std::make_unique<Lc0exHipRuntime>(device_ordinal, graph_mode);
}

}  // namespace lc0ex
}  // namespace lczero
