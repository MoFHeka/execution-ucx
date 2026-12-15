/*Copyright 2025 He Jia <mofhejia@163.com>. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "axon/axon_worker.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <expected>
#include <format>
#include <memory>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include <unifex/create.hpp>
#include <unifex/defer.hpp>
#include <unifex/get_stop_token.hpp>
#include <unifex/into_variant.hpp>
#include <unifex/just.hpp>
#include <unifex/just_error.hpp>
#include <unifex/just_from.hpp>
#include <unifex/let_done.hpp>
#include <unifex/let_value.hpp>
#include <unifex/let_value_with.hpp>
#include <unifex/on.hpp>
#include <unifex/repeat_effect_until.hpp>
#include <unifex/spawn_detached.hpp>
#include <unifex/spawn_future.hpp>
#include <unifex/stop_when.hpp>
#include <unifex/sync_wait.hpp>
#include <unifex/then.hpp>
#include <unifex/upon_error.hpp>
#include <unifex/with_query_value.hpp>

#include "axon/errors/error_types.hpp"
#include "axon/utils/axon_message.hpp"
#include "axon/utils/hash.hpp"
#include "rpc_core/rpc_dispatcher.hpp"
#include "rpc_core/rpc_payload_types.hpp"
#include "rpc_core/rpc_status.hpp"
#include "ucx_context/ucx_am_context/ucx_am_context.hpp"
#include "ucx_context/ucx_context_data.hpp"
#include "ucx_context/ucx_memory_resource.hpp"

namespace eux {
namespace axon {

std::expected<ucxx::UcxBufferVec, errors::TensorListError>
detail::PlaceEagerTensorList(
  ucxx::UcxMemoryResourceManager& mr, ucxx::UcxBuffer payload,
  utils::TensorMetaSpan metas, std::optional<ucxx::UcxBufferVec> destination) {
  std::vector<size_t> sizes;
  sizes.reserve(metas.size());
  size_t remaining = payload.size();
  bool needs_copy = payload.has_release_callback();
  for (const auto& meta : metas) {
    const auto size = rpc::utils::CalculateTensorSize(meta);
    if (size > remaining) {
      return std::unexpected(errors::TensorListError{
        rpc::RpcErrc::INVALID_ARGUMENT,
        "Tensor list exceeds the received payload"});
    }
    const auto address = reinterpret_cast<uintptr_t>(payload.data())
                         + (payload.size() - remaining);
    // Preserve the alignment available from an independently allocated buffer.
    if (size && address % alignof(uint64_t) != 0) {
      needs_copy = true;
    }
    sizes.push_back(size);
    remaining -= size;
  }
  if (remaining != 0) {
    return std::unexpected(errors::TensorListError{
      rpc::RpcErrc::INVALID_ARGUMENT,
      "Tensor list does not cover the received payload"});
  }
  // TODO: Copy-free design is needed
  if (!destination) {
    if (!needs_copy) {
      return std::move(payload).to_buffer_vec(sizes);
    }
    destination.emplace(mr, ucx_memory_type::HOST, sizes);
  }
  if (destination->size() != sizes.size()) {
    return std::unexpected(errors::TensorListError{
      rpc::RpcErrc::INVALID_ARGUMENT,
      "Memory policy returned the wrong tensor count"});
  }
  for (size_t i = 0; i < sizes.size(); ++i) {
    const auto& segment = (*destination)[i];
    if (segment.size != sizes[i] || (segment.size && !segment.data)) {
      return std::unexpected(errors::TensorListError{
        rpc::RpcErrc::INVALID_ARGUMENT,
        "Memory policy returned an incompatible tensor buffer"});
    }
  }
  const auto* src = static_cast<const std::byte*>(payload.data());
  for (const auto& segment : *destination) {
    if (segment.size) {
      mr.memcpy(
        destination->type(), segment.data, payload.type(), src, segment.size);
      src += segment.size;
    }
  }
  return std::move(*destination);
}

AxonWorker::AxonWorker(
  std::reference_wrapper<ucxx::UcxMemoryResourceManager> mr,
  const std::string& worker_name, size_t thread_pool_size,
  std::chrono::milliseconds timeout,
  std::unique_ptr<ucxx::UcxAutoDeviceContext> auto_device_context)
  : mr_(mr),
    worker_name_(worker_name),
    worker_id_(utils::StringHash(worker_name_)),
    timeout_(timeout),
    hlc_(rpc::utils::HybridLogicalClock::Now()),
    auto_device_context_(std::move(auto_device_context)),
    dispatcher_(cista::offset::string(worker_name_)),
    thread_pool_(thread_pool_size) {
  // Activate device context for the ENTIRE constructor to ensure UCX CUDA
  // components are initialized with a valid CUDA context.
  std::unique_ptr<ucxx::OperationRAII> init_op;
  if (auto_device_context_) {
    init_op = (*auto_device_context_)(nullptr, nullptr);
  }

  if (common_ucp_context_ == nullptr) {
    auto ec = ucxx::ucx_am_context::init_ucp_context(
      worker_name_, &common_ucp_context_,
      /*mtWorkersShared=*/true, /*printConfig=*/false);
    if (ec) {
      throw std::runtime_error(
        "UCX Context initialization failed: " + ec.message());
    }
  }
  storage_ = std::make_unique<storage::AxonStorage>();
  client_ctx_ = std::make_unique<ucxx::ucx_am_context>(
    mr_, common_ucp_context_, worker_name_, timeout_, /*handleErr*/ false,
    /*clientId=*/worker_id_.high(), auto_device_context_->clone());
  server_ctx_ = std::make_unique<ucxx::ucx_am_context>(
    mr_, common_ucp_context_, worker_name_, timeout_, /*handleErr*/ false,
    /*clientId=*/worker_id_.low(), auto_device_context_->clone());
}

AxonWorker::~AxonWorker() {
  Stop();
  // Ensure contexts using common_ucp_context_ are destroyed first
  server_ctx_.reset();
  client_ctx_.reset();

  if (common_ucp_context_) {
    ucxx::ucx_am_context::destroy_ucp_context(common_ucp_context_);
    common_ucp_context_ = nullptr;
  }
}

std::expected<void, errors::AxonErrorContext> AxonWorker::Start() {
  auto server_result = StartServer();
  if (!server_result.has_value()) {
    return server_result;
  }
  auto client_result = StartClient();
  if (!client_result.has_value()) {
    return client_result;
  }
  return {};
}

void AxonWorker::StopServer() {
  // Use exchange to ensure idempotency and prevent double-join crash
  if (server_stopped_.exchange(true)) {
    return;
  }

  bool was_running = server_running_.exchange(false);
  if (!was_running) {
    unifex::sync_wait(server_async_scope_.join());
    return;
  }

  // Serialize cancellation with receive setup. A stop callback arriving
  // before the receive enters the pending queue can otherwise be lost.
  unifex::sync_wait(unifex::on(
    server_ctx_->get_scheduler(),
    unifex::just_from([this]() { server_stop_source_.request_stop(); })));

  if (server_future_.has_value()) {
    unifex::sync_wait(std::move(server_future_.value()));
    server_future_.reset();
  }
  unifex::sync_wait(server_async_scope_.join());

  server_context_stop_source_.request_stop();
  if (server_thread_.joinable()) {
    server_thread_.join();
  }
}

void AxonWorker::StopClient() {
  if (client_stopped_.exchange(true)) {
    return;
  }

  bool was_running = client_running_.exchange(false);

  if (!was_running) {
    unifex::sync_wait(client_async_scope_.join());
    return;
  }

  // Serialize cancellation with receive setup. A stop callback arriving
  // before the receive enters the pending queue can otherwise be lost.
  unifex::sync_wait(unifex::on(
    client_ctx_->get_scheduler(),
    unifex::just_from([this]() { client_stop_source_.request_stop(); })));

  if (client_future_.has_value()) {
    unifex::sync_wait(std::move(client_future_.value()));
    client_future_.reset();
  }

  // Cancel all pending RPCs to unblock tasks waiting for responses
  std::vector<std::pair<rpc::request_id_t, rpc::session_id_t>> pending_requests;

  for (auto it = pending_rpcs_.begin(); it != pending_rpcs_.end(); ++it) {
    auto entry = *it;
    pending_requests.emplace_back(
      rpc::request_id_t{entry.request_id}, entry.session_id);
  }

  for (const auto& [req_id, sess_id] : pending_requests) {
    auto handler_opt = PopPendingRpcResponseHandler_(req_id, sess_id);
    if (handler_opt) {
      (*handler_opt.value())(std::unexpected(errors::AxonErrorContext{
        .status = rpc::RpcStatus(std::make_error_code(rpc::RpcErrc::CANCELLED)),
        .what = "Client stopped",
        .hlc = hlc_,
      }));
    }
  }

  // Stop the context AFTER cancelling pending RPCs
  client_context_stop_source_.request_stop();

  // Wait for tasks to complete. Tasks should respond to stop signals
  // and complete quickly after context is stopped.
  unifex::sync_wait(client_async_scope_.join());

  if (client_thread_.joinable()) {
    client_thread_.join();
  }
}

void AxonWorker::Stop() {
  stopping_.store(true, std::memory_order_relaxed);
  StopServer();
  StopClient();
}

std::vector<std::byte> AxonWorker::GetLocalAddress() {
  std::vector<std::byte> addr;
  if (auto ec = server_ctx_->get_ucp_address(addr)) {
    return {};
  }
  return addr;
}

cista::byte_buf AxonWorker::GetLocalSignatures() const {
  return dispatcher_.GetAllSignatures();
}

std::expected<uint64_t, errors::AxonErrorContext> AxonWorker::ConnectEndpoint(
  std::vector<std::byte> ucp_address, std::string_view worker_name) {
  try {
    auto res =
      ConnectEndpointAsync(std::move(ucp_address), std::move(worker_name))
      | unifex::sync_wait();
    if (!res.has_value()) {
      return std::unexpected(errors::AxonErrorContext{
        .status = rpc::RpcStatus(
          std::make_error_code(errors::AxonErrc::CoordinatorError)),
        .what =
          "ConnectEndpoint failed: ConnectEndpointAsync returned no value",
        .hlc = hlc_,
      });
    }
    auto expected_res = res.value();
    if (expected_res.has_value()) {
      return expected_res.value();
    } else {
      return std::unexpected(expected_res.error());
    }
  } catch (const std::exception& e) {
    return std::unexpected(errors::AxonErrorContext{
      .status = rpc::RpcStatus(
        std::make_error_code(errors::AxonErrc::CoordinatorError)),
      .what = std::format("ConnectEndpoint failed: {}", e.what()),
      .hlc = hlc_,
    });
  }
}

void AxonWorker::AssociateConnection(
  const std::string& worker_name, uint64_t conn_id) {
  auto key_it = remote_workers_slot_.find(worker_name);
  if (key_it != remote_workers_slot_.end()) {
    if (auto* worker_info = remote_workers_.access(key_it->second)) {
      worker_info->conn_id = conn_id;
    }
    return;
  }
  auto key =
    remote_workers_.emplace(worker_name, FunctionSignaturesMap({}), conn_id);
  remote_workers_slot_[worker_name] = key;
}

#define AXON_NAME_INVOKE_RPC_OPT(PayloadT, RespBufferT, MemPolicyT)        \
  template auto AxonWorker::InvokeRpc<PayloadT, RespBufferT, MemPolicyT>(  \
    std::string_view worker_name, rpc::RpcRequestHeader && request_header, \
    std::optional<PayloadT> && payload, MemPolicyT mem_policy);

AXON_NAME_INVOKE_RPC_OPT(ucxx::UcxBuffer, ucxx::UcxBuffer, AlwaysOnHostPolicy)
AXON_NAME_INVOKE_RPC_OPT(
  ucxx::UcxBuffer, ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>)
AXON_NAME_INVOKE_RPC_OPT(
  ucxx::UcxBuffer, ucxx::UcxBufferVec, AlwaysOnHostPolicy)
AXON_NAME_INVOKE_RPC_OPT(
  ucxx::UcxBuffer, ucxx::UcxBufferVec, CustomMemoryPolicy<ucxx::UcxBufferVec>)
AXON_NAME_INVOKE_RPC_OPT(
  ucxx::UcxBufferVec, ucxx::UcxBuffer, AlwaysOnHostPolicy)
AXON_NAME_INVOKE_RPC_OPT(
  ucxx::UcxBufferVec, ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>)
AXON_NAME_INVOKE_RPC_OPT(
  ucxx::UcxBufferVec, ucxx::UcxBufferVec, AlwaysOnHostPolicy)
AXON_NAME_INVOKE_RPC_OPT(
  ucxx::UcxBufferVec, ucxx::UcxBufferVec,
  CustomMemoryPolicy<ucxx::UcxBufferVec>)

#undef AXON_NAME_INVOKE_RPC_OPT_EXTERN

#define AXON_KEY_INVOKE_RPC_OPT(PayloadT, RespBufferT, MemPolicyT)        \
  template auto AxonWorker::InvokeRpc<PayloadT, RespBufferT, MemPolicyT>( \
    WorkerKey worker_key, rpc::RpcRequestHeader && request_header,        \
    std::optional<PayloadT> && payload, MemPolicyT mem_policy);

AXON_KEY_INVOKE_RPC_OPT(
  ucxx::UcxBuffer, ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>)
AXON_KEY_INVOKE_RPC_OPT(ucxx::UcxBuffer, ucxx::UcxBufferVec, AlwaysOnHostPolicy)
AXON_KEY_INVOKE_RPC_OPT(
  ucxx::UcxBuffer, ucxx::UcxBufferVec, CustomMemoryPolicy<ucxx::UcxBufferVec>)
AXON_KEY_INVOKE_RPC_OPT(ucxx::UcxBufferVec, ucxx::UcxBuffer, AlwaysOnHostPolicy)
AXON_KEY_INVOKE_RPC_OPT(
  ucxx::UcxBufferVec, ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>)
AXON_KEY_INVOKE_RPC_OPT(
  ucxx::UcxBufferVec, ucxx::UcxBufferVec, AlwaysOnHostPolicy)
AXON_KEY_INVOKE_RPC_OPT(
  ucxx::UcxBufferVec, ucxx::UcxBufferVec,
  CustomMemoryPolicy<ucxx::UcxBufferVec>)

#undef AXON_KEY_INVOKE_RPC_OPT_EXTERN

#define AXON_NAME_INVOKE_RPC(PayloadT, RespBufferT, MemPolicyT)            \
  template auto AxonWorker::InvokeRpc<PayloadT, RespBufferT, MemPolicyT>(  \
    std::string_view worker_name, rpc::RpcRequestHeader && request_header, \
    PayloadT && payload, MemPolicyT mem_policy);

AXON_NAME_INVOKE_RPC(ucxx::UcxBuffer, ucxx::UcxBuffer, AlwaysOnHostPolicy)
AXON_NAME_INVOKE_RPC(
  ucxx::UcxBuffer, ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>)
AXON_NAME_INVOKE_RPC(ucxx::UcxBuffer, ucxx::UcxBufferVec, AlwaysOnHostPolicy)
AXON_NAME_INVOKE_RPC(
  ucxx::UcxBuffer, ucxx::UcxBufferVec, CustomMemoryPolicy<ucxx::UcxBufferVec>)
AXON_NAME_INVOKE_RPC(ucxx::UcxBufferVec, ucxx::UcxBuffer, AlwaysOnHostPolicy)
AXON_NAME_INVOKE_RPC(
  ucxx::UcxBufferVec, ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>)
AXON_NAME_INVOKE_RPC(ucxx::UcxBufferVec, ucxx::UcxBufferVec, AlwaysOnHostPolicy)
AXON_NAME_INVOKE_RPC(
  ucxx::UcxBufferVec, ucxx::UcxBufferVec,
  CustomMemoryPolicy<ucxx::UcxBufferVec>)

#undef AXON_NAME_INVOKE_RPC_EXTERN

#define AXON_KEY_INVOKE_RPC(PayloadT, RespBufferT, MemPolicyT)            \
  template auto AxonWorker::InvokeRpc<PayloadT, RespBufferT, MemPolicyT>( \
    WorkerKey worker_key, rpc::RpcRequestHeader && request_header,        \
    PayloadT && payload, MemPolicyT mem_policy);

AXON_KEY_INVOKE_RPC(
  ucxx::UcxBuffer, ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>)
AXON_KEY_INVOKE_RPC(ucxx::UcxBuffer, ucxx::UcxBufferVec, AlwaysOnHostPolicy)
AXON_KEY_INVOKE_RPC(
  ucxx::UcxBuffer, ucxx::UcxBufferVec, CustomMemoryPolicy<ucxx::UcxBufferVec>)
AXON_KEY_INVOKE_RPC(ucxx::UcxBufferVec, ucxx::UcxBuffer, AlwaysOnHostPolicy)
AXON_KEY_INVOKE_RPC(
  ucxx::UcxBufferVec, ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>)
AXON_KEY_INVOKE_RPC(ucxx::UcxBufferVec, ucxx::UcxBufferVec, AlwaysOnHostPolicy)
AXON_KEY_INVOKE_RPC(
  ucxx::UcxBufferVec, ucxx::UcxBufferVec,
  CustomMemoryPolicy<ucxx::UcxBufferVec>)

#undef AXON_KEY_INVOKE_RPC_EXTERN

#define AXON_INVOKE_RPC_IMPL(PayloadT, RespBufferT, MemPolicyT)   \
  template unifex::any_sender_of<                                 \
    std::pair<rpc::ResponseHeaderUniquePtr, RespBufferT>>         \
  AxonWorker::InvokeRpcImpl<PayloadT, RespBufferT, MemPolicyT>(   \
    std::expected<uint64_t, std::error_code> conn_id,             \
    rpc::RpcRequestHeader && request_header, PayloadT && payload, \
    MemPolicyT mem_policy);

AXON_INVOKE_RPC_IMPL(ucxx::UcxBuffer, ucxx::UcxBuffer, AlwaysOnHostPolicy)
AXON_INVOKE_RPC_IMPL(
  ucxx::UcxBuffer, ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>)
AXON_INVOKE_RPC_IMPL(ucxx::UcxBuffer, ucxx::UcxBufferVec, AlwaysOnHostPolicy)
AXON_INVOKE_RPC_IMPL(
  ucxx::UcxBuffer, ucxx::UcxBufferVec, CustomMemoryPolicy<ucxx::UcxBufferVec>)
AXON_INVOKE_RPC_IMPL(ucxx::UcxBufferVec, ucxx::UcxBuffer, AlwaysOnHostPolicy)
AXON_INVOKE_RPC_IMPL(
  ucxx::UcxBufferVec, ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>)
AXON_INVOKE_RPC_IMPL(ucxx::UcxBufferVec, ucxx::UcxBufferVec, AlwaysOnHostPolicy)
AXON_INVOKE_RPC_IMPL(
  ucxx::UcxBufferVec, ucxx::UcxBufferVec,
  CustomMemoryPolicy<ucxx::UcxBufferVec>)

#undef AXON_INVOKE_RPC_IMPL

std::expected<AxonWorker::WorkerKey, errors::AxonErrorContext>
AxonWorker::RegisterEndpointSignatures(
  std::string_view worker_name, const cista::byte_buf& signatures_blob) {
  // Try to deserialize the remote worker signatures. Any failure (including
  // overflow) is treated as INVALID_ARGUMENT.
  const data::vector<rpc::RpcFunctionSignature>* signatures = nullptr;
  try {
    signatures = cista::deserialize<
      data::vector<rpc::RpcFunctionSignature>, rpc::utils::SerializerMode>(
      signatures_blob);
  } catch (const std::exception& e) {
    return std::unexpected(errors::AxonErrorContext{
      .status =
        rpc::RpcStatus(std::make_error_code(rpc::RpcErrc::INVALID_ARGUMENT)),
      .what = std::format("Failed to deserialize signatures: {}", e.what()),
      .hlc = hlc_,
    });
  }

  if (signatures == nullptr) {
    return std::unexpected(errors::AxonErrorContext{
      .status =
        rpc::RpcStatus(std::make_error_code(rpc::RpcErrc::INVALID_ARGUMENT)),
      .what = "Failed to deserialize signatures: null result",
      .hlc = hlc_,
    });
  }

  auto key_it = remote_workers_slot_.find(worker_name);
  if (key_it == remote_workers_slot_.end()) {
    return std::unexpected(errors::AxonErrorContext{
      .status =
        rpc::RpcStatus(std::make_error_code(errors::AxonErrc::WorkerNotFound)),
      .what = std::format("Worker '{}' not found", worker_name),
      .hlc = hlc_,
    });
  }

  if (auto* worker_info = remote_workers_.access(key_it->second)) {
    for (auto& sig : *signatures) {
      worker_info->signatures[sig.id] = sig;
    }
  } else {
    return std::unexpected(errors::AxonErrorContext{
      .status =
        rpc::RpcStatus(std::make_error_code(errors::AxonErrc::WorkerNotFound)),
      .what = std::format("Worker '{}' not accessible", worker_name),
      .hlc = hlc_,
    });
  }

  return key_it->second;
}

template <typename ReceivedBufferT, typename MemPolicyT, typename MsgLcPolicyT>
  requires detail::ValidRegisterBuffer<ReceivedBufferT>
           && detail::ValidRegisterMemPolicy<MemPolicyT, ReceivedBufferT>
           && is_message_lifecycle_policy_v<MsgLcPolicyT>
void AxonWorker::RegisterFunction(
  rpc::function_id_t id, const data::string& name,
  const data::vector<rpc::ParamType>& param_types,
  const data::vector<rpc::ParamType>& return_types,
  rpc::PayloadType input_payload_type, rpc::PayloadType return_payload_type,
  rpc::DynamicAsyncRpcFunction&& func, MemPolicyT mem_policy,
  MsgLcPolicyT lc_policy) {
  dispatcher_.RegisterFunction(
    id, name, param_types, return_types, input_payload_type,
    return_payload_type, std::forward<rpc::DynamicAsyncRpcFunction>(func));

  registered_handlers_.emplace(
    id,
    ServerMakeFullRequestHandler_<ReceivedBufferT, MemPolicyT, MsgLcPolicyT>(
      std::move(mem_policy), std::move(lc_policy)));
}

#define AXON_REGISTER_FUNCTION_TEMPLATE(PayloadT, MemPolicyT, LcPolicyT)       \
  template void AxonWorker::RegisterFunction<PayloadT, MemPolicyT, LcPolicyT>( \
    rpc::function_id_t id, const data::string& name,                           \
    const data::vector<rpc::ParamType>& param_types,                           \
    const data::vector<rpc::ParamType>& return_types,                          \
    rpc::PayloadType input_payload_type, rpc::PayloadType return_payload_type, \
    rpc::DynamicAsyncRpcFunction&& func, MemPolicyT mem_policy,                \
    LcPolicyT lc_policy);

AXON_REGISTER_FUNCTION_TEMPLATE(
  std::monostate, AlwaysOnHostPolicy, TransientPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  std::monostate, AlwaysOnHostPolicy, RetentionPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  ucxx::UcxBuffer, AlwaysOnHostPolicy, TransientPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>, TransientPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  ucxx::UcxBuffer, AlwaysOnHostPolicy, RetentionPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>, RetentionPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  ucxx::UcxBufferVec, AlwaysOnHostPolicy, TransientPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  ucxx::UcxBufferVec, CustomMemoryPolicy<ucxx::UcxBufferVec>, TransientPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  ucxx::UcxBufferVec, AlwaysOnHostPolicy, RetentionPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  ucxx::UcxBufferVec, CustomMemoryPolicy<ucxx::UcxBufferVec>, RetentionPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  rpc::PayloadVariant, AlwaysOnHostPolicy, TransientPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  rpc::PayloadVariant, CustomMemoryPolicy<rpc::PayloadVariant>, TransientPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  rpc::PayloadVariant, AlwaysOnHostPolicy, RetentionPolicy)
AXON_REGISTER_FUNCTION_TEMPLATE(
  rpc::PayloadVariant, CustomMemoryPolicy<rpc::PayloadVariant>, RetentionPolicy)

#undef AXON_REGISTER_FUNCTION_TEMPLATE

void AxonWorker::SetTimeout(std::chrono::milliseconds timeout) {
  timeout_ = timeout;
}

void AxonWorker::SetRejectMessages(bool reject) {
  reject_messages_.store(reject, std::memory_order_release);
}

void AxonWorker::SetServerErrorObserver(errors::ErrorObserver obs) {
  server_err_observer_ = std::move(obs);
}

void AxonWorker::SetClientErrorObserver(errors::ErrorObserver obs) {
  client_err_observer_ = std::move(obs);
}

void AxonWorker::SetServerMetricsObserver(metrics::MetricsObserver obs) {
  server_metrics_observer_ = std::move(obs);
}

void AxonWorker::SetClientMetricsObserver(metrics::MetricsObserver obs) {
  client_metrics_observer_ = std::move(obs);
}

bool AxonWorker::IsRejectingMessages() const noexcept {
  return reject_messages_.load(std::memory_order_acquire);
}

storage::AxonStorage& AxonWorker::GetStorage() { return *storage_; }

rpc::AsyncRpcDispatcher& AxonWorker::GetDispatcher() { return dispatcher_; }

AxonWorker::UcxSendCombinedSender AxonWorker::ServerHandleSendResponse_(
  uint64_t conn_id, const rpc::RpcResponseHeader& resp_header,
  const rpc::ReturnedPayload& resp_payload) {
  const size_t resp_buf_required_size =
    rpc::utils::GetSerializedSize(resp_header);
  auto&& send_sched = server_ctx_->get_scheduler();

  auto serialize_fn = [&](std::byte* base) {
    rpc::utils::FixedBufferWriter writer(base, resp_buf_required_size);
    rpc::RpcDispatcher::SerializeResponse(resp_header, writer);
  };

  UcxSendCombinedSender send_sender = std::visit(
    [&](const auto& payload) -> UcxSendCombinedSender {
      using T = std::decay_t<decltype(payload)>;
      // TODO(He Jia): Add a function to use mem_h(ucp_mem_h)
      if constexpr (std::is_same_v<T, ucxx::UcxBufferVec>) {
        // Collect buffer sizes from payload
        const auto& src_bufs = payload.buffers();
        std::vector<size_t> buffer_sizes;
        buffer_sizes.reserve(src_bufs.size());
        for (const auto& buf : src_bufs) {
          buffer_sizes.push_back(buf.size);
        }
        ucxx::UcxAmIovec iov_data(
          mr_.get(), resp_buf_required_size, buffer_sizes, payload.type(),
          /*own_header=*/true, /*own_buffer=*/false);
        serialize_fn(static_cast<std::byte*>(iov_data.get()->header.data));
        if (payload.size() > 0 && iov_data.get()->buffer_vec != nullptr) {
          auto& dest_vec = iov_data.get()->buffer_vec;
          const size_t n = payload.size();
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#elif defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
          for (size_t i = 0; i < n; ++i) {
            dest_vec[i].data = src_bufs[i].data;
            dest_vec[i].size = src_bufs[i].size;
          }
        }
        return ucxx::connection_send(send_sched, conn_id, std::move(iov_data));
      } else if constexpr (std::is_same_v<T, ucxx::UcxBuffer>) {
        const size_t payload_size = payload.size();
        const void* payload_data = payload.get()->data;
        ucxx::UcxAmData data(
          mr_.get(), resp_buf_required_size, payload_size, payload.type(),
          /*own_header=*/true, /*own_buffer=*/false);
        serialize_fn(static_cast<std::byte*>(data.get()->header.data));
        data.get()->buffer.data = const_cast<void*>(payload_data);
        return ucxx::connection_send(send_sched, conn_id, std::move(data));
      } else {  // monostate
        ucxx::UcxAmData data(
          mr_.get(), resp_buf_required_size, 0, ucx_memory_type::HOST,
          /*own_header=*/true, /*own_buffer=*/false);
        serialize_fn(static_cast<std::byte*>(data.get()->header.data));
        return ucxx::connection_send(send_sched, conn_id, std::move(data));
      }
    },
    resp_payload);

  return send_sender;
}

void AxonWorker::ReportServerError_(
  const errors::AxonErrorContext& ctx) noexcept {
  if (server_err_observer_) {
    server_err_observer_->OnError(std::move(ctx));
  }
}

void AxonWorker::ReportClientError_(
  const errors::AxonErrorContext& ctx) noexcept {
  if (client_err_observer_) [[unlikely]] {
    client_err_observer_->OnError(std::move(ctx));
  }
}

auto AxonWorker::ServerHandleSendErrorResponse_(
  uint64_t conn_id, const rpc::RpcRequestHeader& request_header,
  std::error_code ec) {
  return unifex::let_value([this, &request_header, ec, conn_id]() {
    // TODO(He Jia): Make metrics report more accurate
    ++client_pipe_failed_count_;
    // Set HLC for error response
    hlc_.TickLocal();
    auto header = rpc::RpcResponseHeader{
      /*.session_id = */ request_header.session_id,
      /*.request_id = */ request_header.request_id,
      /*.hlc = */ hlc_,
      /*.workflow_id = */ request_header.workflow_id,
      /*.status = */ rpc::RpcStatus(ec),
      /*.results = */ {},
    };
    auto header_buffer_size = rpc::utils::GetSerializedSize(header);
    ucxx::UcxAmData am_data(
      mr_.get(), header_buffer_size, 0, ucx_memory_type::HOST);
    auto writer = rpc::utils::FixedBufferWriter(
      static_cast<std::byte*>(am_data.get()->header.data), header_buffer_size);
    rpc::RpcDispatcher::SerializeResponse(header, writer);
    return ucxx::connection_send(
      server_ctx_->get_scheduler(), conn_id, std::move(am_data));
  });
}

auto AxonWorker::ServerHandleSendErrorResponse_(
  const errors::AxonErrorContext& error_ctx) {
  // TODO(He Jia): Make metrics report more accurate
  ++client_pipe_failed_count_;

  // Set HLC for error response
  hlc_.TickLocal();
  auto header = rpc::RpcResponseHeader{
    /*.session_id = */ rpc::session_id_t(error_ctx.session_id),
    /*.request_id = */ rpc::request_id_t(error_ctx.request_id),
    /*.hlc = */ hlc_,
    /*.workflow_id = */ rpc::workflow_id_t(error_ctx.workflow_id),
    /*.status = */ std::move(error_ctx.status),
    /*.results = */
    {rpc::ParamMeta{
      .type = rpc::ParamType::STRING,
      .value = data::string(error_ctx.what),
      .name = {},
    }},
  };
  auto header_buffer_size = rpc::utils::GetSerializedSize(header);
  ucxx::UcxAmData am_data(
    mr_.get(), header_buffer_size, 0, ucx_memory_type::HOST);
  auto writer = rpc::utils::FixedBufferWriter(
    static_cast<std::byte*>(am_data.get()->header.data), header_buffer_size);
  rpc::RpcDispatcher::SerializeResponse(header, writer);
  return ucxx::connection_send(
    server_ctx_->get_scheduler(), error_ctx.conn_id, std::move(am_data));
}

template <typename PayloadT, typename MsgLcPolicyT>
  requires(std::is_same_v<PayloadT, rpc::PayloadVariant>
           || rpc::is_payload_v<PayloadT>)
          && is_message_lifecycle_policy_v<MsgLcPolicyT>
AxonWorker::AnySender AxonWorker::ServerDispatchAndManageLifecycle_(
  uint64_t conn_id, const rpc::RpcRequestHeader* req_header_ptr,
  PayloadT&& payload, MsgLcPolicyT lc_policy) {
  std::shared_ptr<std::string> func_name_ptr;
  if (server_metrics_observer_) {
    auto func_sig_opt = dispatcher_.GetSignature(req_header_ptr->function_id);
    if (func_sig_opt) {
      func_name_ptr = std::make_shared<std::string>(
        func_sig_opt->function_name.data(), func_sig_opt->function_name.size());
    }
  }

  auto handle_result_sender = unifex::let_value(
    [this, conn_id, req_header_ptr, func_name_ptr](
      const rpc::RpcInvokeResult<rpc::ReturnedPayload>& result) -> AnySender {
      if (server_metrics_observer_) {
        server_metrics_observer_->OnDispatchComplete(
          metrics::RpcMetricsContext{
            .conn_id = conn_id,
            .session_id = cista::to_idx(req_header_ptr->session_id),
            .request_id = cista::to_idx(req_header_ptr->request_id),
            .function_id = cista::to_idx(req_header_ptr->function_id),
            .function_name = func_name_ptr ? *func_name_ptr : "",
            .hlc = req_header_ptr->hlc,
            .workflow_id = cista::to_idx(req_header_ptr->workflow_id),
          },
          std::chrono::steady_clock::now());
      }
      if (rpc::HasRequestFlag(
            req_header_ptr->request_flags, rpc::RequestFlagType::ONEWAY)) {
        return AnySender{unifex::just()};
      } else {
        return AnySender{
          ServerHandleSendResponse_(conn_id, result.header, result.payload)
          | unifex::let_error(TransformErrorToRpcException_{})};
      }
    });

  auto server_metrics_fn = [this, conn_id, req_header_ptr, func_name_ptr]() {
    if (server_metrics_observer_) {
      server_metrics_observer_->OnDispatchStart(
        metrics::RpcMetricsContext{
          .conn_id = conn_id,
          .session_id = cista::to_idx(req_header_ptr->session_id),
          .request_id = cista::to_idx(req_header_ptr->request_id),
          .function_id = cista::to_idx(req_header_ptr->function_id),
          .function_name = func_name_ptr ? *func_name_ptr : "",
          .hlc = req_header_ptr->hlc,
          .workflow_id = cista::to_idx(req_header_ptr->workflow_id),
        },
        std::chrono::steady_clock::now());
    }
  };

  if constexpr (std::is_same_v<MsgLcPolicyT, RetentionPolicy>) {
    auto dispatch_sender_fn =
      [this, req_header_ptr](
        std::reference_wrapper<rpc::PayloadVariant> payload) mutable {
        if constexpr (rpc::is_payload_v<PayloadT>) {
          return dispatcher_.Dispatch(
            *req_header_ptr, std::get<PayloadT>(payload.get()),
            response_builder_);
        } else {
          return dispatcher_.Dispatch(
            *req_header_ptr, payload.get(), response_builder_);
        }
      };
    auto retention_fn = [this, req_header_ptr, lc_policy = std::move(lc_policy),
                         payload = std::move(payload)]() mutable {
      // Use HLC as the request ID for now.
      // It must be obtained before the header is moved.
      const utils::AxonMessageID req_id = GetMessageID(*req_header_ptr);
      // Convert payload to PayloadVariant for AxonRequest construction
      rpc::PayloadVariant payload_variant;
      if constexpr (std::is_same_v<PayloadT, rpc::PayloadVariant>) {
        payload_variant = std::move(payload);
      } else {
        payload_variant = rpc::PayloadVariant(std::move(payload));
      }
      auto req_ptr = std::make_shared<utils::AxonRequest>(
        std::move(const_cast<rpc::RpcRequestHeader&>(*req_header_ptr)),
        std::move(payload_variant));
      auto status = (*lc_policy)(req_ptr, req_id);
      if (status == LifecycleStatus::Preserve) {
        auto it = storage_->emplace(req_ptr);
        request_id_to_iterator_.emplace(req_id, it);
      }
      return std::ref(req_ptr->GetPayload());
    };
    if (server_metrics_observer_) {
      return unifex::just_from(
               [server_metrics_fn = std::move(server_metrics_fn),
                retention_fn = std::move(retention_fn)]() mutable {
                 server_metrics_fn();
                 return retention_fn();
               })
             | unifex::let_value(std::move(dispatch_sender_fn))
             | std::move(handle_result_sender)
             | unifex::let_error(TransformErrorToRpcException_{});
    } else {
      return unifex::just_from(std::move(retention_fn))
             | unifex::let_value(std::move(dispatch_sender_fn))
             | std::move(handle_result_sender)
             | unifex::let_error(TransformErrorToRpcException_{});
    }
  } else {
    auto dispatch_sender_fn = [this, req_header_ptr,
                               payload = std::move(payload)]() mutable {
      return unifex::just(std::move(payload))
             | unifex::let_value(
               [this, req_header_ptr](const PayloadT& payload) mutable {
                 return dispatcher_.Dispatch(
                   *req_header_ptr, payload, response_builder_);
               });
    };
    if (server_metrics_observer_) {
      return unifex::just_from(std::move(server_metrics_fn))
             | unifex::let_value(std::move(dispatch_sender_fn))
             | std::move(handle_result_sender)
             | unifex::let_error(TransformErrorToRpcException_{});
    } else {
      return dispatch_sender_fn() | std::move(handle_result_sender)
             | unifex::let_error(TransformErrorToRpcException_{});
    }
  }
}

#define AXON_DISPATCH_AND_MANAGE_LIFECYCLE_TEMPLATE(PayloadT, LcPolicyT) \
  template AxonWorker::AnySender                                         \
  AxonWorker::ServerDispatchAndManageLifecycle_<PayloadT, LcPolicyT>(    \
    uint64_t conn_id, const rpc::RpcRequestHeader* req_header_ptr,       \
    PayloadT&& payload, LcPolicyT lc_policy);

AXON_DISPATCH_AND_MANAGE_LIFECYCLE_TEMPLATE(
  rpc::PayloadVariant, TransientPolicy)
AXON_DISPATCH_AND_MANAGE_LIFECYCLE_TEMPLATE(
  rpc::PayloadVariant, RetentionPolicy)
AXON_DISPATCH_AND_MANAGE_LIFECYCLE_TEMPLATE(ucxx::UcxBuffer, TransientPolicy)
AXON_DISPATCH_AND_MANAGE_LIFECYCLE_TEMPLATE(ucxx::UcxBuffer, RetentionPolicy)
AXON_DISPATCH_AND_MANAGE_LIFECYCLE_TEMPLATE(ucxx::UcxBufferVec, TransientPolicy)
AXON_DISPATCH_AND_MANAGE_LIFECYCLE_TEMPLATE(ucxx::UcxBufferVec, RetentionPolicy)

#undef AXON_DISPATCH_AND_MANAGE_LIFECYCLE_TEMPLATE

// Helper function to handle variant buffer bundle
template <typename MsgLcPolicyT>
AxonWorker::AnySender AxonWorker::ServerHandleVariantBufferBundle_(
  uint64_t conn_id, const rpc::RpcRequestHeader* req_header_ptr,
  BufferBundleVariant&& buffer_bundle, MsgLcPolicyT lc_policy) {
  return std::visit(
    [this, conn_id, req_header_ptr,
     lc_policy = std::move(lc_policy)](auto&& bundle) mutable -> AnySender {
      using BundleType = std::decay_t<decltype(bundle)>;
      constexpr bool IsUcxBufferBundle =
        std::is_same_v<BundleType, ucxx::active_message_buffer_bundle>;
      constexpr bool IsUcxBufferVecBundle =
        std::is_same_v<BundleType, ucxx::active_message_iovec_buffer_bundle>;

      if constexpr (IsUcxBufferBundle) {
        return ServerDispatchAndManageLifecycle_<ucxx::UcxBuffer, MsgLcPolicyT>(
          conn_id, req_header_ptr, std::move(bundle.move_buffer()),
          std::move(lc_policy));
      } else if constexpr (IsUcxBufferVecBundle) {
        return ServerDispatchAndManageLifecycle_<
          ucxx::UcxBufferVec, MsgLcPolicyT>(
          conn_id, req_header_ptr, std::move(bundle.move_buffer()),
          std::move(lc_policy));
      } else {
        static_assert(
          !(IsUcxBufferBundle || IsUcxBufferVecBundle),
          "Invalid buffer bundle type in variant");
        return unifex::just_error(std::make_exception_ptr(
          rpc::RpcException(rpc::RpcErrc::INVALID_ARGUMENT)));
      }
    },
    std::forward<BufferBundleVariant>(buffer_bundle));
}

// Helper function to handle concrete buffer bundle
template <typename BundleType, typename MsgLcPolicyT>
AxonWorker::AnySender AxonWorker::ServerHandleConcreteBufferBundle_(
  uint64_t conn_id, const rpc::RpcRequestHeader* req_header_ptr,
  BundleType&& buffer_bundle, MsgLcPolicyT lc_policy) {
  constexpr bool IsUcxBufferBundle = std::is_same_v<
    std::decay_t<BundleType>, ucxx::active_message_buffer_bundle>;
  constexpr bool IsUcxBufferVecBundle = std::is_same_v<
    std::decay_t<BundleType>, ucxx::active_message_iovec_buffer_bundle>;

  if constexpr (IsUcxBufferBundle) {
    return ServerDispatchAndManageLifecycle_<ucxx::UcxBuffer, MsgLcPolicyT>(
      conn_id, req_header_ptr, std::move(buffer_bundle.move_buffer()),
      std::move(lc_policy));
  } else if constexpr (IsUcxBufferVecBundle) {
    return ServerDispatchAndManageLifecycle_<ucxx::UcxBufferVec, MsgLcPolicyT>(
      conn_id, req_header_ptr, std::move(buffer_bundle.move_buffer()),
      std::move(lc_policy));
  } else {
    // Always false, but dependent on template parameter
    static_assert(
      std::is_same_v<BundleType, void>, "Invalid buffer bundle type");
    return unifex::just_error(std::make_exception_ptr(
      rpc::RpcException(rpc::RpcErrc::INVALID_ARGUMENT)));
  }
}

// Unified entry point for processing buffer bundles
template <typename BundleType, typename MsgLcPolicyT>
AxonWorker::AnySender AxonWorker::ServerProcessBufferBundle_(
  uint64_t conn_id, const rpc::RpcRequestHeader* req_header_ptr,
  BundleType&& buffer_bundle, MsgLcPolicyT lc_policy) {
  using DecayedType = std::decay_t<BundleType>;
  constexpr bool IsVariant = std::is_same_v<DecayedType, BufferBundleVariant>;

  if constexpr (IsVariant) {
    return ServerHandleVariantBufferBundle_(
      conn_id, req_header_ptr, std::forward<BundleType>(buffer_bundle),
      std::move(lc_policy));
  } else {
    return ServerHandleConcreteBufferBundle_(
      conn_id, req_header_ptr, std::forward<BundleType>(buffer_bundle),
      std::move(lc_policy));
  }
}

template <typename ErrorT>
auto AxonWorker::TransformErrorToRpcException_::operator()(
  ErrorT error) const noexcept
  -> decltype(unifex::just_error(std::declval<std::exception_ptr>())) {
  using DecayedErrorT = std::decay_t<ErrorT>;
  if constexpr (kIsStdErrorCode<DecayedErrorT>) {
    return unifex::just_error(
      std::make_exception_ptr(rpc::RpcException(std::forward<ErrorT>(error))));
  } else if constexpr (kIsAxonErrorContext<DecayedErrorT>) {
    return unifex::just_error(
      errors::MakeExceptionPtr(std::forward<ErrorT>(error)));
  } else {
    return unifex::just_error(std::forward<ErrorT>(error));
  }
}

// Explicit template instantiations for
// TransformErrorToRpcException_::operator()
#define AXON_TRANSFORM_ERROR_TO_RPC_EXCEPTION(ErrorType)                      \
  template auto                                                               \
  AxonWorker::TransformErrorToRpcException_::operator()<ErrorType>(ErrorType) \
    const noexcept                                                            \
    -> decltype(unifex::just_error(std::declval<std::exception_ptr>()));

AXON_TRANSFORM_ERROR_TO_RPC_EXCEPTION(std::error_code)
AXON_TRANSFORM_ERROR_TO_RPC_EXCEPTION(std::exception_ptr)
AXON_TRANSFORM_ERROR_TO_RPC_EXCEPTION(errors::AxonErrorContext)
AXON_TRANSFORM_ERROR_TO_RPC_EXCEPTION(errors::AxonErrorContext&)
AXON_TRANSFORM_ERROR_TO_RPC_EXCEPTION(const errors::AxonErrorContext&)
AXON_TRANSFORM_ERROR_TO_RPC_EXCEPTION(errors::AxonErrorContext&&)

#undef AXON_TRANSFORM_ERROR_TO_RPC_EXCEPTION

auto AxonWorker::BufferBundleProcessor_::operator()(auto&& buffer_bundle)
  -> AxonWorker::AnySender {
  return std::visit(
    [this,                                      //
     buffer_bundle = std::move(buffer_bundle)]  //
    (auto&& lc_policy) mutable {
      using BundleT = std::decay_t<decltype(buffer_bundle)>;
      using LcPolicyT = std::decay_t<decltype(lc_policy)>;
      return worker->ServerProcessBufferBundle_<BundleT, LcPolicyT>(
        conn_id, req_header_ptr, std::move(buffer_bundle),
        std::move(lc_policy));
    },
    lc_policy_variant);
}

auto AxonWorker::ReturnTimeoutErrorContextHelper_::operator()() const noexcept
  -> decltype(unifex::just_error(std::declval<errors::AxonErrorContext>())) {
  return unifex::just_error(std::move(error_ctx));
}

auto AxonWorker::ReturnTimeoutErrorContextHelper_::operator()(
  auto&& /* ignored_error */) const noexcept
  -> decltype(unifex::just_error(std::declval<errors::AxonErrorContext>())) {
  return unifex::just_error(std::move(error_ctx));
}

template <typename ErrorT>
auto AxonWorker::RethrowErrorContextHelper_::operator()(
  ErrorT error) const noexcept
  -> decltype(unifex::just_error(std::declval<errors::AxonErrorContext>())) {
  using ErrorType = std::decay_t<ErrorT>;
  if constexpr (kIsStdErrorCode<ErrorType>) {
    error_ctx.status = rpc::RpcStatus(std::forward<ErrorT>(error));
    error_ctx.what = error.message();
    return unifex::just_error(std::move(error_ctx));
  } else if constexpr (kIsStdExceptionPtr<ErrorType>) {
    try {
      std::rethrow_exception(std::forward<ErrorT>(error));
    } catch (const rpc::RpcException& e) {
      error_ctx.status = rpc::RpcStatus(e.code());
      error_ctx.what = e.what();
      return unifex::just_error(std::move(error_ctx));
    } catch (const errors::AxonErrorException& e) {
      return unifex::just_error(e.context());
    } catch (const std::exception& e) {
      error_ctx.status =
        rpc::RpcStatus(std::make_error_code(rpc::RpcErrc::INTERNAL));
      error_ctx.what = e.what();
      return unifex::just_error(std::move(error_ctx));
    } catch (...) {
      error_ctx.status =
        rpc::RpcStatus(std::make_error_code(rpc::RpcErrc::INTERNAL));
      error_ctx.what = "Unknown error in RethrowErrorContextHelper_";
      return unifex::just_error(std::move(error_ctx));
    }
  } else if constexpr (kIsAxonErrorContext<ErrorType>) {
    return unifex::just_error(std::forward<ErrorT>(error));
  } else {
    return unifex::just_error(std::move(error_ctx));
  }
}

// Explicit template instantiations for RethrowErrorContextHelper_::operator()
#define AXON_RETHROW_ERROR_CONTEXT_HELPER(ErrorType)                           \
  template auto AxonWorker::RethrowErrorContextHelper_::operator()<ErrorType>( \
    ErrorType) const noexcept                                                  \
    -> decltype(unifex::just_error(std::declval<errors::AxonErrorContext>()));

AXON_RETHROW_ERROR_CONTEXT_HELPER(std::error_code)
AXON_RETHROW_ERROR_CONTEXT_HELPER(std::exception_ptr)
AXON_RETHROW_ERROR_CONTEXT_HELPER(errors::AxonErrorContext)
AXON_RETHROW_ERROR_CONTEXT_HELPER(errors::AxonErrorContext&)
AXON_RETHROW_ERROR_CONTEXT_HELPER(const errors::AxonErrorContext&)
AXON_RETHROW_ERROR_CONTEXT_HELPER(errors::AxonErrorContext&&)

#undef AXON_RETHROW_ERROR_CONTEXT_HELPER

template <typename RequestHandlerInputT>
auto AxonWorker::ServerProcessValidMessage_(
  FullRequestHandlerView handler, uint64_t conn_id,
  const rpc::RpcRequestHeader* req_header_ptr,
  RequestHandlerInputT payload_or_key) -> ServerProcessValidMessageSenderType {
  auto handle_sender =
    (*handler)(
      conn_id, req_header_ptr,
      std::forward<RequestHandlerInputT>(payload_or_key))
    | unifex::let_error(RethrowErrorContextHelper_{.error_ctx{
      .conn_id = conn_id,
      .session_id = cista::to_idx(req_header_ptr->session_id),
      .request_id = cista::to_idx(req_header_ptr->request_id),
      .function_id = cista::to_idx(req_header_ptr->function_id),
      .hlc = hlc_,
      .workflow_id = cista::to_idx(req_header_ptr->workflow_id)}});

  auto process_sender =
    unifex::stop_when(
      unifex::on(thread_pool_.get_scheduler(), std::move(handle_sender)),
      unifex::on(GetTimeContextScheduler(), unifex::schedule_after(timeout_)))
    | unifex::let_done(ReturnTimeoutErrorContextHelper_{.error_ctx{
      .conn_id = conn_id,
      .session_id = cista::to_idx(req_header_ptr->session_id),
      .request_id = cista::to_idx(req_header_ptr->request_id),
      .function_id = cista::to_idx(req_header_ptr->function_id),
      .status =
        rpc::RpcStatus(std::make_error_code(rpc::RpcErrc::DEADLINE_EXCEEDED)),
      .what = std::format(
        "Deadline exceeded {} milliseconds when executing "
        "registered function: {}",
        timeout_.count(), cista::to_idx(req_header_ptr->function_id)),
      .hlc = hlc_,
      .workflow_id = cista::to_idx(req_header_ptr->workflow_id),
    }});

  return process_sender;
}

template auto AxonWorker::ServerProcessValidMessage_<ucxx::UcxBuffer&&>(
  FullRequestHandlerView handler, uint64_t conn_id,
  const rpc::RpcRequestHeader* req_header_ptr, ucxx::UcxBuffer&& payload_or_key)
  -> ServerProcessValidMessageSenderType;

template auto AxonWorker::ServerProcessValidMessage_<size_t>(
  FullRequestHandlerView handler, uint64_t conn_id,
  const rpc::RpcRequestHeader* req_header_ptr, size_t payload_or_key)
  -> ServerProcessValidMessageSenderType;

std::expected<
  std::pair<const rpc::RpcRequestHeader*, AxonWorker::FullRequestHandlerView>,
  errors::AxonErrorContext>
AxonWorker::ServerProcessHeader_(
  uint64_t conn_id, std::string_view header_bytes) {
  const rpc::RpcRequestHeader* req_header_ptr;
  try {
    req_header_ptr =
      cista::deserialize<rpc::RpcRequestHeader, rpc::utils::SerializerMode>(
        header_bytes);
  } catch (const std::exception& e) {
    return std::unexpected(errors::AxonErrorContext{
      .conn_id = conn_id,
      .status = rpc::RpcStatus(
        std::make_error_code(errors::AxonErrc::DeserializeError)),
      .what = std::format("Invalid request header: {}", e.what()),
      .hlc = hlc_,
    });
  }

  // Update Hybrid Logical Clock
  hlc_.Merge(req_header_ptr->hlc);

  bool is_rejecting = IsRejectingMessages();

  // Check if this function_id is allowed to bypass backpressure
  bool can_bypass = false;
  if (is_rejecting && bypass_backpressure_checker_.has_value()) {
    can_bypass = (*bypass_backpressure_checker_)(
      rpc::function_id_t{req_header_ptr->function_id});
  }

  if (is_rejecting && !can_bypass) [[unlikely]] {
    return std::unexpected(errors::AxonErrorContext{
      .conn_id = conn_id,
      .session_id = cista::to_idx(req_header_ptr->session_id),
      .request_id = cista::to_idx(req_header_ptr->request_id),
      .function_id = cista::to_idx(req_header_ptr->function_id),
      .status = rpc::RpcStatus(
        std::make_error_code(errors::AxonErrc::StorageBackpressure)),
      .what = "Message rejected by server context",
      .hlc = hlc_,
      .workflow_id = cista::to_idx(req_header_ptr->workflow_id),
    });
  }

  auto handler_it = registered_handlers_.find(req_header_ptr->function_id);
  if (handler_it == registered_handlers_.end()) {
    return std::unexpected(errors::AxonErrorContext{
      .conn_id = conn_id,
      .session_id = cista::to_idx(req_header_ptr->session_id),
      .request_id = cista::to_idx(req_header_ptr->request_id),
      .function_id = cista::to_idx(req_header_ptr->function_id),
      .status = rpc::RpcStatus(std::make_error_code(rpc::RpcErrc::NOT_FOUND)),
      .what = "Function not registered",
      .hlc = hlc_,
      .workflow_id = cista::to_idx(req_header_ptr->workflow_id),
    });
  }

  return std::make_pair(
    req_header_ptr, AxonWorker::FullRequestHandlerView(handler_it->second));
}

template <typename ReceivedBufferT, typename MemPolicyT>
  requires std::is_same_v<ReceivedBufferT, rpc::PayloadVariant>
           && is_receiver_memory_policy_v<MemPolicyT, ReceivedBufferT>
AxonWorker::UcxRecvBufferCombinedSender AxonWorker::ProcessRndvBuffer_(
  WorkerScheduler scheduler, uint64_t am_desc_key, MemPolicyT mem_policy,
  utils::TensorMetaSpan tensor_metas) {
  constexpr const bool IsOnHost =
    std::is_same_v<MemPolicyT, AlwaysOnHostPolicy>;
  constexpr const bool IsCustomMemory =
    std::is_same_v<MemPolicyT, CustomMemoryPolicy<ReceivedBufferT>>;
  auto recv_sender_fn = [&]() {
    if constexpr (IsOnHost) {
      return ucxx::connection_recv_buffer(
        scheduler, am_desc_key, ucx_memory_type::HOST);
    } else if constexpr (IsCustomMemory) {
      std::vector<size_t> sizes;
      sizes.reserve(tensor_metas.size());
      ucx_memory_type_t mem_type = ucx_memory_type::HOST;
      for (const auto& meta : tensor_metas) {
        sizes.push_back(rpc::utils::CalculateTensorSize(meta));
        mem_type = GetMemoryType(meta.device);
      }
      auto payload_buffer =
        (*mem_policy)(std::span<const size_t>(sizes), mem_type);
      return std::visit(
        [this, scheduler, am_desc_key](auto&& arg) {
          return ucxx::connection_recv_buffer(
            scheduler, am_desc_key, std::move(arg));
        },
        std::move(payload_buffer));
    }
  };
  return recv_sender_fn();
}

namespace {
template <
  typename ReceivedBufferT, typename MemPolicyT, typename BufferReceiverFn>
auto ProcessRndvBufferImpl_(
  BufferReceiverFn&& buffer_receiver_fn, MemPolicyT mem_policy,
  rpc::utils::TensorMetaSpan tensor_metas) {
  constexpr const bool IsOnHost =
    std::is_same_v<MemPolicyT, AlwaysOnHostPolicy>;
  // In the RNDV path, when RespBufferT = rpc::PayloadVariant, the code will
  // select and call ProcessRndvBuffer_<ucxx::UcxBuffer> or
  // ProcessRndvBuffer_<ucxx::UcxBufferVec> based on the tensor metadata tag.
  // However, MemPolicyT remains CustomMemoryPolicy<rpc::PayloadVariant>.
  constexpr const bool IsCustomMemory =
    std::is_same_v<MemPolicyT, CustomMemoryPolicy<ReceivedBufferT>>
    || std::is_same_v<MemPolicyT, CustomMemoryPolicy<rpc::PayloadVariant>>;
  if constexpr (IsOnHost) {
    return buffer_receiver_fn(ucx_memory_type::HOST);
  } else if constexpr (IsCustomMemory) {
    auto payload_buffer = (*mem_policy)(tensor_metas);

    if constexpr (std::is_same_v<
                    std::decay_t<decltype(payload_buffer)>,
                    rpc::PayloadVariant>) {
      // payload_buffer is PayloadVariant
      return std::visit(
        [&](auto&& arg) -> decltype(buffer_receiver_fn(
                          std::declval<ReceivedBufferT>())) {
          using ArgT = std::decay_t<decltype(arg)>;
          if constexpr (std::is_same_v<ArgT, ReceivedBufferT>) {
            return buffer_receiver_fn(std::forward<decltype(arg)>(arg));
          } else if constexpr (
            std::is_same_v<ReceivedBufferT, ucxx::UcxBufferVec>
            && std::is_same_v<ArgT, ucxx::UcxBuffer>) {
            if (tensor_metas.size() == 1) {
              return buffer_receiver_fn(ReceivedBufferT(std::move(arg)));
            }
          }
          throw std::runtime_error(
            "Memory policy returned incompatible buffer type");
        },
        std::move(payload_buffer));
    } else {
      // payload_buffer is ucx_context compatible (UcxBuffer or UcxBufferVec)
      return buffer_receiver_fn(std::move(payload_buffer));
    }
  }

  return buffer_receiver_fn(ucx_memory_type::HOST);
}
}  // namespace

template <typename ReceivedBufferT, typename MemPolicyT>
  requires std::is_same_v<ReceivedBufferT, ucxx::UcxBuffer>
           && (is_receiver_memory_policy_v<MemPolicyT, ReceivedBufferT> || is_receiver_memory_policy_v<MemPolicyT, rpc::PayloadVariant>)
auto AxonWorker::ProcessRndvBuffer_(
  WorkerScheduler scheduler, uint64_t am_desc_key, MemPolicyT mem_policy,
  utils::TensorMetaSpan tensor_metas)
  -> ucxx::ucx_am_context::recv_buffer_sender {
  return ProcessRndvBufferImpl_<ucxx::UcxBuffer>(
    [&](auto&& arg) {
      return ucxx::connection_recv_buffer(
        scheduler, am_desc_key, std::forward<decltype(arg)>(arg));
    },
    std::move(mem_policy), tensor_metas);
}

template <typename ReceivedBufferT, typename MemPolicyT>
  requires std::is_same_v<ReceivedBufferT, ucxx::UcxBufferVec>
           && (is_receiver_memory_policy_v<MemPolicyT, ReceivedBufferT> || is_receiver_memory_policy_v<MemPolicyT, rpc::PayloadVariant>)
auto AxonWorker::ProcessRndvBuffer_(
  WorkerScheduler scheduler, uint64_t am_desc_key, MemPolicyT mem_policy,
  utils::TensorMetaSpan tensor_metas)
  -> ucxx::ucx_am_context::recv_iovec_buffer_sender {
  return ProcessRndvBufferImpl_<ucxx::UcxBufferVec>(
    [&](auto&& arg) {
      using ArgType = std::decay_t<decltype(arg)>;
      if constexpr (std::is_same_v<ArgType, ucx_memory_type>) {
        std::vector<size_t> sizes;
        sizes.reserve(tensor_metas.size());
        for (const auto& meta : tensor_metas) {
          sizes.push_back(rpc::utils::CalculateTensorSize(meta));
        }
        auto empty_buffer_vec = ucxx::UcxBufferVec(mr_.get(), arg, sizes);
        return ucxx::connection_recv_buffer(
          scheduler, am_desc_key, std::move(empty_buffer_vec));
      } else {
        return ucxx::connection_recv_buffer(
          scheduler, am_desc_key, std::forward<decltype(arg)>(arg));
      }
    },
    std::move(mem_policy), tensor_metas);
}

#define AXON_PROCESS_RNDV_BUFFER_TEMPLATE(BufferT, MemPolicyT)              \
  template auto AxonWorker::ProcessRndvBuffer_<BufferT, MemPolicyT>(        \
    WorkerScheduler scheduler, uint64_t am_desc_key, MemPolicyT mem_policy, \
    utils::TensorMetaSpan tensor_metas)                                     \
    ->std::conditional_t<                                                   \
      std::is_same_v<BufferT, ucxx::UcxBuffer>,                             \
      ucxx::ucx_am_context::recv_buffer_sender,                             \
      ucxx::ucx_am_context::recv_iovec_buffer_sender>;

AXON_PROCESS_RNDV_BUFFER_TEMPLATE(ucxx::UcxBuffer, AlwaysOnHostPolicy)
AXON_PROCESS_RNDV_BUFFER_TEMPLATE(
  ucxx::UcxBuffer, CustomMemoryPolicy<ucxx::UcxBuffer>)
AXON_PROCESS_RNDV_BUFFER_TEMPLATE(
  ucxx::UcxBuffer, CustomMemoryPolicy<rpc::PayloadVariant>)
AXON_PROCESS_RNDV_BUFFER_TEMPLATE(ucxx::UcxBufferVec, AlwaysOnHostPolicy)
AXON_PROCESS_RNDV_BUFFER_TEMPLATE(
  ucxx::UcxBufferVec, CustomMemoryPolicy<ucxx::UcxBufferVec>)
AXON_PROCESS_RNDV_BUFFER_TEMPLATE(
  ucxx::UcxBufferVec, CustomMemoryPolicy<rpc::PayloadVariant>)

#undef AXON_PROCESS_RNDV_BUFFER_TEMPLATE

auto AxonWorker::ServerProcessMessage_(const RecvVariant& message) noexcept {
  auto handler = std::visit(
    [this](const auto& message) -> ServerMessageHandlerSender {
      constexpr bool IsRndvPath = std::is_same_v<
        std::decay_t<decltype(message)>, std::pair<size_t, ucxx::UcxHeader>>;
      constexpr bool IsEagerPath = std::is_same_v<
        std::decay_t<decltype(message)>,
        ucxx::active_message_header_buffer_bundle>;
      if constexpr (IsRndvPath) {
        auto& [am_desc_key, header] = message;
        std::string_view header_bytes{
          reinterpret_cast<const char*>(header.data()), header.size()};
        uint64_t conn_id = 0;
        auto am_desc_opt = server_ctx_->view_pending_am_desc(am_desc_key);
        if (am_desc_opt.has_value()) {
          conn_id = am_desc_opt.value().get().conn_id;
        } else {
          return unifex::just_error(errors::AxonErrorContext{
            .status = rpc::RpcStatus(rpc::RpcErrc::NOT_FOUND),
            .what = "AM descriptor not found",
            .hlc = hlc_,
          });
        }
        const auto req_header_and_handler =
          ServerProcessHeader_(conn_id, header_bytes);
        if (req_header_and_handler.has_value()) {
          auto [req_header_ptr, handler] = req_header_and_handler.value();
          return ServerProcessValidMessage_<size_t>(
            handler, conn_id, req_header_ptr, am_desc_key);
        } else {
          // When rejecting RNDV message, we need to release the AM descriptor
          // to avoid resource leak and deadlock
          auto popped_desc = server_ctx_->pop_pending_am_desc(am_desc_key);
          if (popped_desc.has_value()) {
            // Release the RNDV AM descriptor (header and descriptor)
            // Header ownership is transferred to the caller, so we don't need
            // to release the header
            server_ctx_->release_rndv_am_desc(
              std::move(popped_desc.value()), mr_, /*release_header=*/false);
          }
          return unifex::just_error(std::move(req_header_and_handler.error()));
        }
      } else if constexpr (IsEagerPath) {
        const auto& header = message.header();
        const auto conn_id = message.connection().id();
        std::string_view header_bytes{
          reinterpret_cast<const char*>(header.data()), header.size()};
        const auto req_header_and_handler =
          ServerProcessHeader_(conn_id, header_bytes);
        if (req_header_and_handler.has_value()) {
          auto& [req_header_ptr, handler] = req_header_and_handler.value();
          // User policies and memory resources can throw before a sender
          // exists.
          try {
            return ServerProcessValidMessage_<ucxx::UcxBuffer&&>(
              handler, conn_id, req_header_ptr,
              const_cast<ucxx::active_message_header_buffer_bundle&>(message)
                .move_buffer());
          } catch (const std::exception& error) {
            return unifex::just_error(errors::AxonErrorContext{
              .conn_id = conn_id,
              .session_id = cista::to_idx(req_header_ptr->session_id),
              .request_id = cista::to_idx(req_header_ptr->request_id),
              .function_id = cista::to_idx(req_header_ptr->function_id),
              .status = rpc::RpcStatus(rpc::RpcErrc::INVALID_ARGUMENT),
              .what = error.what(),
              .hlc = hlc_,
              .workflow_id = cista::to_idx(req_header_ptr->workflow_id),
            });
          }
        } else {
          return unifex::just_error(std::move(req_header_and_handler.error()));
        }
      } else {
        return unifex::just_error(errors::AxonErrorContext{
          .status = rpc::RpcStatus(rpc::RpcErrc::INVALID_ARGUMENT),
          .what = "Invalid received message type",
          .hlc = hlc_,
        });
      }
    },
    message);

  return handler;
}

inline void AxonWorker::ServerCtxLoopSpawnImpl_(
  std::reference_wrapper<unifex::inplace_stop_source> stop_source,
  RecvVariant&& header_or_bundle) {
  auto stop_token = stop_source.get().get_token();
  auto header_or_bundle_ptr =
    std::make_shared<RecvVariant>(std::move(header_or_bundle));
  auto process_sender = unifex::let_value_with(
    [header_or_bundle_ptr]() { return std::move(*header_or_bundle_ptr); },
    [this](const RecvVariant& header_or_bundle) noexcept {
      auto message_processor_sender =
        ServerProcessMessage_(header_or_bundle)
        | unifex::let_error([this](auto&& error) noexcept {
            using ErrorT = std::decay_t<decltype(error)>;
            if constexpr (kIsAxonErrorContext<ErrorT>) {
              ReportServerError_(error);
              return ServerHandleSendErrorResponse_(error);
            } else {
              return unifex::just_error(std::forward<ErrorT>(error));
            }
          })
        | unifex::upon_error(
          [this](std::variant<
                 std::error_code, std::exception_ptr,
                 errors::AxonErrorContext>&& error) noexcept {
            std::visit(
              [this](auto&& error) {
                using ErrorType = std::decay_t<decltype(error)>;
                if constexpr (kIsAxonErrorContext<ErrorType>) {
                  ReportServerError_(error);
                } else {
                  auto error_ctx = errors::AxonErrorContext{
                    .hlc = this->hlc_, .workflow_id = 0};
                  if constexpr (kIsStdErrorCode<ErrorType>) {
                    error_ctx.status = rpc::RpcStatus(std::move(error));
                    error_ctx.what = std::format(
                      "ServerCtxLoopImpl_ failed: {}", error.message());
                  } else if constexpr (kIsStdExceptionPtr<ErrorType>) {
                    try {
                      std::rethrow_exception(error);
                    } catch (const rpc::RpcException& e) {
                      error_ctx.status = rpc::RpcStatus(e.code());
                      error_ctx.what = e.what();
                    } catch (const std::exception& e) {
                      error_ctx.status = rpc::RpcStatus(
                        std::make_error_code(rpc::RpcErrc::INTERNAL));
                      error_ctx.what =
                        std::format("ServerCtxLoopImpl_ failed: {}", e.what());
                    } catch (...) {
                      error_ctx.status = rpc::RpcStatus(
                        std::make_error_code(rpc::RpcErrc::INTERNAL));
                      error_ctx.what = "Unknown error in ServerCtxLoopImpl_";
                    }
                  }
                  ReportServerError_(error_ctx);
                }
              },
              std::move(error));
          });
      return message_processor_sender;
    });

  // TIP(He Jia): if use &stop_token here may cause deadlock. I don't know why.
  unifex::spawn_detached(
    unifex::with_query_value(
      std::move(process_sender), unifex::get_stop_token, std::move(stop_token)),
    server_async_scope_);
}

auto AxonWorker::ServerCtxLoopImpl_(
  std::reference_wrapper<unifex::inplace_stop_source> stop_source) {
  return ucxx::connection_recv_header(server_ctx_->get_scheduler())
         | unifex::then([this, stop_source](auto&& header_or_bundle) {
             ++server_pipe_invoked_count_;
             ServerCtxLoopSpawnImpl_(stop_source, std::move(header_or_bundle));
           });
}

auto AxonWorker::ServerCtxLoop_(
  std::reference_wrapper<unifex::inplace_stop_source> stop_source) {
  auto stop_token = stop_source.get().get_token();
  auto defer_fn = unifex::defer([this, stop_source]() {
    return ServerCtxLoopImpl_(stop_source)
           | unifex::upon_error(
             [this](std::variant<std::error_code, std::exception_ptr>&&
                      error) mutable {
               std::visit(
                 [this](auto&& error) {
                   using ErrorType = std::decay_t<decltype(error)>;
                   std::error_code ec_value;
                   std::string what;
                   if constexpr (kIsStdErrorCode<ErrorType>) {
                     ec_value = std::move(error);
                     what = std::format(
                       "ServerCtxLoop_ failed: {}", ec_value.message());
                   } else if constexpr (kIsStdExceptionPtr<ErrorType>) {
                     try {
                       std::rethrow_exception(error);
                     } catch (const std::exception& e) {
                       ec_value = std::make_error_code(rpc::RpcErrc::INTERNAL);
                       what =
                         std::format("ServerCtxLoop_ failed: {}", e.what());
                     } catch (...) {
                       ec_value = std::make_error_code(rpc::RpcErrc::INTERNAL);
                       what = "Unknown error in ServerCtxLoop_";
                     }
                   }

                   ++server_pipe_failed_count_;
                   ReportServerError_(errors::AxonErrorContext{
                     .status = rpc::RpcStatus(ec_value),
                     .what = std::move(what),
                     .hlc = this->hlc_});
                 },
                 std::move(error));
             });
  });
  return unifex::repeat_effect_until(
    unifex::with_query_value(
      std::move(defer_fn), unifex::get_stop_token, std::move(stop_token)),
    [stop_source]() { return stop_source.get().stop_requested(); });
}

namespace {
template <typename T>
struct is_variant : std::false_type {};

template <typename... Args>
struct is_variant<std::variant<Args...>> : std::true_type {};
}  // namespace

template <typename PayloadT>
AxonWorker::UcxSendCombinedSender AxonWorker::ClientSendRequest_(
  std::expected<uint64_t, std::error_code> conn_id,
  const cista::byte_buf& header_buf, const PayloadT& payload) {
  if (!conn_id.has_value()) {
    return unifex::just_error(conn_id.error());
  }
  auto send_sched = client_ctx_->get_scheduler();
  auto visitor = [&](auto&& payload) -> UcxSendCombinedSender {
    using T = std::decay_t<decltype(payload)>;
    if constexpr (std::is_same_v<T, ucxx::UcxBufferVec>) {
      ucx_am_iovec_t iov_data{
        .header{
          .data = const_cast<unsigned char*>(header_buf.data()),
          .size = header_buf.size(),
        },
        .buffer_vec = const_cast<ucx_buffer_t*>(payload.buffers().data()),
        .buffer_count = payload.size(),
        .buffer_type = payload.type(),
        .mem_h = nullptr,
      };
      return eux::ucxx::connection_send(
        send_sched, *conn_id,
        ucxx::UcxAmIovec(
          mr_.get(), std::move(iov_data), /*own_header=*/false,
          /*own_buffer=*/false));
    } else if constexpr (std::is_same_v<T, ucxx::UcxBuffer>) {
      ucx_am_data send_data{
        .header{
          .data = const_cast<unsigned char*>(header_buf.data()),
          .size = header_buf.size(),
        },
        .buffer = *payload.get(),
        .buffer_type = payload.type(),
        .mem_h = nullptr,
      };
      return eux::ucxx::connection_send(
        send_sched, *conn_id,
        ucxx::UcxAmData(
          mr_.get(), std::move(send_data), /*own_header=*/false,
          /*own_buffer=*/false));
    } else {
      ucx_am_data send_data{
        .header{
          .data = const_cast<unsigned char*>(header_buf.data()),
          .size = header_buf.size(),
        },
        .buffer{
          .data = nullptr,
          .size = 0,
        },
        .buffer_type = ucx_memory_type::HOST,
        .mem_h = nullptr,
      };
      auto sender = eux::ucxx::connection_send(
        send_sched, *conn_id,
        ucxx::UcxAmData(
          mr_.get(), std::move(send_data), /*own_header=*/false,
          /*own_buffer=*/false));
      return sender;
    }
  };
  if constexpr (is_variant<PayloadT>::value) {
    return std::visit(visitor, payload);
  } else {
    return visitor(payload);
  }
}

#define AXON_SEND_REQUEST_TEMPLATE(PayloadT)          \
  template AxonWorker::UcxSendCombinedSender          \
  AxonWorker::ClientSendRequest_<PayloadT>(           \
    std::expected<uint64_t, std::error_code> conn_id, \
    const cista::byte_buf& header_buf, const PayloadT& payload);

AXON_SEND_REQUEST_TEMPLATE(rpc::PayloadVariant)
AXON_SEND_REQUEST_TEMPLATE(ucxx::UcxBufferVec)
AXON_SEND_REQUEST_TEMPLATE(ucxx::UcxBuffer)
AXON_SEND_REQUEST_TEMPLATE(std::monostate)

#undef AXON_SEND_REQUEST_TEMPLATE

std::optional<AxonWorker::RpcResponseHandler>
AxonWorker::PopPendingRpcResponseHandler_(
  rpc::request_id_t request_id, rpc::session_id_t session_id) {
  size_t resp_handler_idx =
    pending_rpcs_.find(cista::to_idx(request_id), session_id);

  if (resp_handler_idx == kPendingRpcBufferSize) {
    return std::nullopt;
  }

  auto resp_handler = std::move(pending_rpcs_.at(resp_handler_idx));
  pending_rpcs_.erase(cista::to_idx(request_id));
  return std::move(resp_handler);
}

std::expected<
  std::pair<rpc::ResponseHeaderUniquePtr, AxonWorker::RpcResponseHandler>,
  errors::AxonErrorContext>
AxonWorker::ClientProcessHeader_(ucxx::UcxHeader&& header) {
  rpc::ResponseHeaderUniquePtr response_ptr;

  try {
    response_ptr = rpc::RpcDispatcher::DeerializeResponse(std::move(header));
  } catch (const std::exception& e) {
    return std::unexpected(errors::AxonErrorContext{
      .status = rpc::RpcStatus(
        std::make_error_code(errors::AxonErrc::DeserializeError)),
      .what = std::format("Invalid response header: {}", e.what()),
      .hlc = hlc_,
    });
  }

  // Update Hybrid Logical Clock
  hlc_.Merge(response_ptr->hlc);

  auto resp_handler_opt = PopPendingRpcResponseHandler_(
    response_ptr->request_id, response_ptr->session_id);
  if (!resp_handler_opt.has_value()) {
    return std::unexpected(errors::AxonErrorContext{
      .session_id = cista::to_idx(response_ptr->session_id),
      .request_id = cista::to_idx(response_ptr->request_id),
      .status = rpc::RpcStatus(std::make_error_code(rpc::RpcErrc::NOT_FOUND)),
      .what = "Response handler not found",
      .hlc = hlc_,
      .workflow_id = cista::to_idx(response_ptr->workflow_id),
    });
  }

  return std::make_pair(
    std::move(response_ptr), std::move(resp_handler_opt.value()));
}

inline void AxonWorker::ClientProcessExpectedResponseMessage_(
  RpcResponseHandler&& resp_handler,
  RpcResponseHandlerExpectedType&& resp_handler_expected) {
  (*resp_handler)(std::move(resp_handler_expected));
}

auto AxonWorker::ClientProcessResponseMessage_(RecvVariant&& message) noexcept {
  return std::visit(
    [this](auto& message) {
      constexpr bool IsRndvPath = std::is_same_v<
        std::decay_t<decltype(message)>, std::pair<size_t, ucxx::UcxHeader>>;
      constexpr bool IsEagerPath = std::is_same_v<
        std::decay_t<decltype(message)>,
        ucxx::active_message_header_buffer_bundle>;

      if constexpr (IsRndvPath) {
        auto&& [am_desc_key, header] = std::move(message);
        auto resp_header_ptr_and_handler =
          ClientProcessHeader_(std::move(header));
        if (!resp_header_ptr_and_handler.has_value()) [[unlikely]] {
          ReportClientError_(resp_header_ptr_and_handler.error());
          return;
        }
        auto&& [resp_header_ptr, resp_handler] =
          std::move(resp_header_ptr_and_handler.value());
        return ClientProcessExpectedResponseMessage_(
          std::move(resp_handler),
          RpcResponseHandlerExpectedType(
            std::in_place,
            std::make_pair(std::move(resp_header_ptr), am_desc_key)));
      } else if constexpr (IsEagerPath) {
        auto&& header = message.move_header();
        auto resp_header_ptr_and_handler =
          ClientProcessHeader_(std::move(header));
        if (!resp_header_ptr_and_handler.has_value()) [[unlikely]] {
          ReportClientError_(resp_header_ptr_and_handler.error());
          return;
        }
        auto&& [resp_header_ptr, resp_handler] =
          std::move(resp_header_ptr_and_handler.value());
        return ClientProcessExpectedResponseMessage_(
          std::move(resp_handler),
          RpcResponseHandlerExpectedType(
            std::in_place,
            std::make_pair(std::move(resp_header_ptr), message.move_buffer())));
      } else {
        ReportClientError_(errors::AxonErrorContext{
          .status = rpc::RpcStatus(rpc::RpcErrc::INVALID_ARGUMENT),
          .what = "Invalid received response message type",
          .hlc = hlc_,
        });
        return;
      }
    },
    message);
}

auto AxonWorker::ClientCtxLoopImpl_() {
  return ucxx::connection_recv_header(client_ctx_->get_scheduler())
         | unifex::then([this](auto&& header_or_bundle) -> void {
             ClientProcessResponseMessage_(std::move(header_or_bundle));
           });
}

auto AxonWorker::ClientCtxLoop_(
  std::reference_wrapper<unifex::inplace_stop_source> stop_source) {
  auto stop_token = stop_source.get().get_token();
  auto defer_fn = unifex::defer([this]() {
    return ClientCtxLoopImpl_()
           | unifex::upon_error(
             [this](std::variant<std::error_code, std::exception_ptr>&&
                      error) mutable {
               std::visit(
                 [this](auto&& error) {
                   using ErrorType = std::decay_t<decltype(error)>;
                   std::error_code ec_value;
                   std::string what;
                   if constexpr (kIsStdErrorCode<ErrorType>) {
                     ec_value = std::move(error);
                     what = std::format(
                       "ClientCtxLoop_ failed: {}", ec_value.message());
                   } else if constexpr (kIsStdExceptionPtr<ErrorType>) {
                     try {
                       std::rethrow_exception(error);
                     } catch (const std::exception& e) {
                       ec_value = std::make_error_code(rpc::RpcErrc::INTERNAL);
                       what =
                         std::format("ClientCtxLoop_ failed: {}", e.what());
                     } catch (...) {
                       ec_value = std::make_error_code(rpc::RpcErrc::INTERNAL);
                       what = "Unknown error in ClientCtxLoop_";
                     }
                   }

                   ++client_pipe_failed_count_;
                   ReportClientError_(errors::AxonErrorContext{
                     .status = rpc::RpcStatus(ec_value),
                     .what = std::move(what),
                     .hlc = this->hlc_});
                 },
                 std::move(error));
             });
  });
  return unifex::repeat_effect_until(
    unifex::with_query_value(
      std::move(defer_fn), unifex::get_stop_token, std::move(stop_token)),
    [stop_source]() {
      bool requested = stop_source.get().stop_requested();
      return requested;
    });
}

std::expected<void, errors::AxonErrorContext> AxonWorker::StartServer() {
  if (server_running_.exchange(true)) {
    return {};
  }
  try {
    server_thread_ = std::thread(
      [this]() { server_ctx_->run(server_context_stop_source_.get_token()); });

    // The recv_loop is started in the recv_thread
    server_future_ = unifex::spawn_future(
      unifex::on(
        server_ctx_->get_scheduler(), ServerCtxLoop_(server_stop_source_)),
      server_async_scope_);
  } catch (const std::exception& e) {
    server_running_.exchange(false);
    return std::unexpected(errors::AxonErrorContext{
      .status = rpc::RpcStatus(
        std::make_error_code(errors::AxonErrc::WorkerStartFailed)),
      .what = std::format("StartServer failed: {}", e.what()),
      .hlc = hlc_,
    });
  }

  return {};
}

std::expected<void, errors::AxonErrorContext> AxonWorker::StartClient() {
  if (client_running_.exchange(true)) {
    return {};
  }
  try {
    client_thread_ = std::thread(
      [this]() { client_ctx_->run(client_context_stop_source_.get_token()); });

    // The send_loop is started in the send_thread
    client_future_ = unifex::spawn_future(
      unifex::on(
        client_ctx_->get_scheduler(), ClientCtxLoop_(client_stop_source_)),
      client_async_scope_);
  } catch (const std::exception& e) {
    client_running_.exchange(false);
    return std::unexpected(errors::AxonErrorContext{
      .status = rpc::RpcStatus(
        std::make_error_code(errors::AxonErrc::WorkerStartFailed)),
      .what = std::format("StartClient failed: {}", e.what()),
      .hlc = hlc_,
    });
  }

  return {};
}

std::expected<void, errors::AxonErrorContext>
AxonWorker::ProcessSingleStoredRequest(
  StorageRequestIt storage_it, rpc::DynamicAsyncRpcFunctionView func,
  RequestVisitor& visitor) {
  auto executor = pro::make_proxy<ExecutorFacade>(
    [this, storage_it,
     &func]() mutable -> unifex::any_sender_of<rpc::DynamicFunctionReturnType> {
      auto& req_ptr = *storage_it;
      auto sig_opt = dispatcher_.GetSignature(req_ptr->header.function_id);
      if (!sig_opt) {
        return unifex::just_error(std::make_exception_ptr(rpc::RpcException(
          std::make_error_code(rpc::RpcErrc::NOT_FOUND),
          "Function not found")));
      }

      rpc::RpcContextPtr context_ptr(
        std::holds_alternative<std::monostate>(req_ptr->payload)
          ? nullptr
          : &req_ptr->payload,
        [](void*) {});

      return dispatcher_.DispatchAdhoc(
               func, sig_opt->input_payload_type, req_ptr->header,
               std::move(context_ptr), response_builder_)
             | unifex::then([&](auto&& result_pair) {
                 auto& [response_header, payload] = result_pair;
                 return std::make_pair(
                   std::move(response_header.results), std::move(payload));
               });
    });
  auto lifecycle_status = (*visitor)(std::move(executor));
  if (
    lifecycle_status == LifecycleStatus::Discard
    || lifecycle_status == LifecycleStatus::Error) {
    auto axon_req_id = GetMessageID((*storage_it)->header);
    const auto& req_header = (*storage_it)->header;
    request_id_to_iterator_.erase(axon_req_id);
    storage_->erase(storage_it);
    if (lifecycle_status == LifecycleStatus::Error) {
      return std::unexpected(errors::AxonErrorContext{
        .session_id = cista::to_idx(req_header.session_id),
        .request_id = cista::to_idx(req_header.request_id),
        .function_id = cista::to_idx(req_header.function_id),
        .status = rpc::RpcStatus(std::make_error_code(rpc::RpcErrc::INTERNAL)),
        .what = "Error processing single stored request",
        .hlc = hlc_,
        .workflow_id = cista::to_idx(req_header.workflow_id),
      });
    }
  }
  return std::expected<void, errors::AxonErrorContext>(std::in_place);
}

std::expected<void, errors::AxonErrorContext> AxonWorker::ProcessStoredRequests(
  AxonRequestID req_id, StorageIteratorVisitor visitor) {
  auto it = request_id_to_iterator_.find(req_id);
  if (it == request_id_to_iterator_.end()) {
    // If request not found, we can't extract header info, use default values
    return std::unexpected(errors::AxonErrorContext{
      .request_id = static_cast<uint32_t>(req_id),
      .status = rpc::RpcStatus(std::make_error_code(rpc::RpcErrc::NOT_FOUND)),
      .what = "Request not found in storage",
      .hlc = hlc_,
    });
  }
  // Call visitor with storage iterator and process the lifecycle status with
  // default implementation
  auto lifecycle_status = (*visitor)(it->second);
  auto [result, next_it] =
    ProcessLifecycleStatus_(it->second, lifecycle_status);
  return result;
}

std::expected<void, errors::AxonErrorContext> AxonWorker::ProcessStoredRequests(
  StorageIteratorVisitor visitor) {
  for (auto it = storage_->begin(); it != storage_->end();) {
    auto current = it;
    // We increment 'it' speculatively, but will override if erased.
    ++it;

    auto lifecycle_status = (*visitor)(current);
    auto [result, next_it] = ProcessLifecycleStatus_(current, lifecycle_status);
    if (!result) {
      return result;
    }

    if (next_it) {
      it = *next_it;
    }
  }
  return std::expected<void, errors::AxonErrorContext>(std::in_place);
}

std::expected<void, errors::AxonErrorContext> AxonWorker::ProcessStoredRequests(
  AxonRequestID req_id, rpc::DynamicAsyncRpcFunctionView func,
  RequestVisitor visitor) {
  auto it = request_id_to_iterator_.find(req_id);
  if (it == request_id_to_iterator_.end()) {
    // If request not found, we can't extract header info, use default values
    return std::unexpected(errors::AxonErrorContext{
      .request_id = static_cast<uint32_t>(req_id),
      .status = rpc::RpcStatus(std::make_error_code(rpc::RpcErrc::NOT_FOUND)),
      .what = "Request not found in storage",
      .hlc = hlc_,
    });
  }
  return ProcessSingleStoredRequest(it->second, func, visitor);
}

std::expected<void, errors::AxonErrorContext> AxonWorker::ProcessStoredRequests(
  rpc::DynamicAsyncRpcFunctionView func, RequestVisitor visitor) {
  for (auto it = storage_->begin(); it != storage_->end();) {
    auto current = it++;
    auto result = ProcessSingleStoredRequest(current, func, visitor);
    if (!result) {
      return result;
    }
  }
  return std::expected<void, errors::AxonErrorContext>(std::in_place);
}

void AxonWorker::EraseStoredRequest(StorageRequestIt&& it) {
  request_id_to_iterator_.erase(GetMessageID((*it)->header));
  storage_->erase(it);
}

std::optional<AxonWorker::AxonRequestPtr> AxonWorker::FindStoredRequest(
  AxonWorker::AxonRequestID request_id) {
  auto it = request_id_to_iterator_.find(request_id);
  if (it != request_id_to_iterator_.end()) {
    return *(it->second);
  }
  return std::nullopt;
}

void AxonWorker::ReportServerMetrics() {
  if (server_metrics_observer_) {
    size_t pending_count = pending_rpcs_.size();
    server_metrics_observer_->OnWorkerStats(metrics::WorkerMetrics{
      .pending_rpcs_count = pending_count,
      .client_pipe_failed_count = client_pipe_failed_count_,
      .server_pipe_failed_count = server_pipe_failed_count_,
    });
  }
}

void AxonWorker::ReportClientMetrics() {
  if (client_metrics_observer_) {
    size_t pending_count = pending_rpcs_.size();
    client_metrics_observer_->OnWorkerStats(metrics::WorkerMetrics{
      .pending_rpcs_count = pending_count,
      .client_pipe_failed_count = client_pipe_failed_count_,
      .server_pipe_failed_count = server_pipe_failed_count_,
    });
  }
}

AxonWorker::AxonRequestID AxonWorker::GetMessageID(
  const rpc::RpcRequestHeader& request_header) {
  return (request_header.hlc).Raw();
}

auto AxonWorker::GetTimeContextScheduler()
  -> decltype(std::declval<unifex::timed_single_thread_context>()
                .get_scheduler()) {
  return time_ctx_.get_scheduler();
}

inline auto AxonWorker::GetNowNanoseconds() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::high_resolution_clock::now().time_since_epoch());
}
inline auto AxonWorker::GetNowMicroseconds() {
  return std::chrono::duration_cast<std::chrono::microseconds>(
    std::chrono::high_resolution_clock::now().time_since_epoch());
}
inline auto AxonWorker::GetNowMilliseconds() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
    std::chrono::high_resolution_clock::now().time_since_epoch());
}

/*
.get() means it's a std::reference_wrapper<ucxx::UcxBuffer>
If function was registered with ucxx::UcxBufferVec, we need to
convert it to ucxx::UcxBufferVec
*/
ucxx::UcxBufferVec AxonWorker::DefaultMemoryProvider(
  std::reference_wrapper<ucxx::UcxMemoryResourceManager> mr,
  const utils::TensorMetaSpan tensor_metas) {
  std::vector<size_t> sizes;
  sizes.reserve(tensor_metas.size());
  ucx_memory_type_t memory_type = ucx_memory_type::HOST;
  for (const auto& meta : tensor_metas) {
    sizes.push_back(rpc::utils::CalculateTensorSize(meta));
  }
  return ucxx::UcxBufferVec(mr.get(), memory_type, sizes);
}

ucxx::UcxBuffer AxonWorker::DefaultMemoryProvider(
  std::reference_wrapper<ucxx::UcxMemoryResourceManager> mr,
  const rpc::utils::TensorMeta& tensor_meta) {
  size_t size = rpc::utils::CalculateTensorSize(tensor_meta);
  ucx_memory_type_t memory_type = GetMemoryType(tensor_meta.device);
  return ucxx::UcxBuffer(mr.get(), memory_type, size);
}

std::reference_wrapper<ucxx::UcxMemoryResourceManager>
AxonWorker::GetMemoryResourceManager() const {
  return mr_;
}

// Helper function to convert DLDevice to ucx_memory_type
constexpr inline ucx_memory_type GetMemoryType(DLDevice device) {
  switch (device.device_type) {
    case kDLCPU:
      return ucx_memory_type::HOST;
    case kDLCUDA:
    case kDLCUDAHost:
      return ucx_memory_type::CUDA;
    case kDLROCM:
      return ucx_memory_type::ROCM;
    default:
      // Default to HOST for unknown device types
      return ucx_memory_type::HOST;
  }
}

namespace {
// Helper struct to register the UCX error category at static initialization
// time.
struct UcxErrorCategoryRegistrar {
  UcxErrorCategoryRegistrar() {
    rpc::RpcCategoryRegistry::GetInstance().RegisterCategory(
      ucxx::ucx_error_category());
  }
};
static UcxErrorCategoryRegistrar ucx_category_registrar_;

// Helper struct to register the std::system_error category at static
// initialization time.
struct SystemErrorCategoryRegistrar {
  SystemErrorCategoryRegistrar() {
    rpc::RpcCategoryRegistry::GetInstance().RegisterCategory(
      std::generic_category());
  }
};
static SystemErrorCategoryRegistrar system_error_category_registrar_;
}  // namespace

}  // namespace axon
}  // namespace eux
