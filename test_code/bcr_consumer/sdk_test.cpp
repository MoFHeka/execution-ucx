#include "axon/axon_runtime.hpp"

int main() {
  eux::rpc::RpcRequestHeader request{};
  request.hlc = eux::rpc::utils::HybridLogicalClock::Now();
  return eux::axon::AxonRuntime::GetMessageID(request) == request.hlc.Raw() ? 0
                                                                            : 1;
}
