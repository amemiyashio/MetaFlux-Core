set(metaflux_runtime_contract_targets)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(
  METAFLUX_TRANSPORT_SCHEMA_HEADER
  "${CMAKE_CURRENT_BINARY_DIR}/generated/include/metaflux/transport/generated.h"
)
add_custom_command(
  OUTPUT "${METAFLUX_TRANSPORT_SCHEMA_HEADER}"
  COMMAND
    Python3::Interpreter
    "${PROJECT_SOURCE_DIR}/tools/validate-transport-schema.py"
    --root "${PROJECT_SOURCE_DIR}"
    --generate-header "${METAFLUX_TRANSPORT_SCHEMA_HEADER}"
    --generate-json "${CMAKE_CURRENT_BINARY_DIR}/generated/transport_golden_bytes.json"
  DEPENDS
    "${PROJECT_SOURCE_DIR}/tools/validate-transport-schema.py"
    "${PROJECT_SOURCE_DIR}/contracts/protocol/transport/v1/schema/manifest.json"
    "${PROJECT_SOURCE_DIR}/contracts/protocol/device/v1/schema/descriptor.json"
    "${PROJECT_SOURCE_DIR}/contracts/shared/device/v1/schema/ring.json"
    "${PROJECT_SOURCE_DIR}/contracts/protocol/transport/v1/schema/negotiation.json"
    "${PROJECT_SOURCE_DIR}/contracts/protocol/transport/v1/schema/vfio_user.json"
    "${PROJECT_SOURCE_DIR}/contracts/driver/linux/v1/schema/uapi.json"
  VERBATIM
)
add_custom_target(metaflux_transport_schema ALL DEPENDS "${METAFLUX_TRANSPORT_SCHEMA_HEADER}")
add_library(metaflux_transport_schema_projection INTERFACE)
add_library(MetaFlux::TransportSchema ALIAS metaflux_transport_schema_projection)
add_dependencies(metaflux_transport_schema_projection metaflux_transport_schema)

set(
  METAFLUX_VFIO_USER_PROFILE_HEADER
  "${CMAKE_CURRENT_BINARY_DIR}/generated/include/metaflux/transport/vfio_user_profile.h"
)
add_custom_command(
  OUTPUT "${METAFLUX_VFIO_USER_PROFILE_HEADER}"
  COMMAND
    Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/validate-vfio-user-profile.py"
    --root "${PROJECT_SOURCE_DIR}"
    --manifest "${PROJECT_SOURCE_DIR}/contracts/protocol/transport/v1/schema/manifest.json"
    --generate-header "${METAFLUX_VFIO_USER_PROFILE_HEADER}"
  DEPENDS
    "${PROJECT_SOURCE_DIR}/tools/validate-vfio-user-profile.py"
    "${PROJECT_SOURCE_DIR}/contracts/protocol/transport/v1/schema/manifest.json"
    "${PROJECT_SOURCE_DIR}/contracts/protocol/transport/v1/schema/vfio_user.json"
  VERBATIM
)
add_custom_target(
  metaflux_vfio_user_profile
  ALL
  DEPENDS "${METAFLUX_VFIO_USER_PROFILE_HEADER}"
)
add_dependencies(metaflux_transport_schema_projection metaflux_vfio_user_profile)

set(
  METAFLUX_PCI_GUEST_PROFILE_HEADER
  "${CMAKE_CURRENT_BINARY_DIR}/generated/include/metaflux/pci/generated_guest_profile.h"
)
add_custom_command(
  OUTPUT "${METAFLUX_PCI_GUEST_PROFILE_HEADER}"
  COMMAND
    Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/generate-pci-guest-profile.py"
    --root "${PROJECT_SOURCE_DIR}"
    --generate-header "${METAFLUX_PCI_GUEST_PROFILE_HEADER}"
  DEPENDS
    "${PROJECT_SOURCE_DIR}/tools/generate-pci-guest-profile.py"
    "${PROJECT_SOURCE_DIR}/tools/validate-vfio-user-profile.py"
    "${PROJECT_SOURCE_DIR}/tools/validate-vroot-profile.py"
    "${PROJECT_SOURCE_DIR}/contracts/protocol/transport/v1/schema/manifest.json"
    "${PROJECT_SOURCE_DIR}/contracts/protocol/transport/v1/schema/vfio_user.json"
    "${PROJECT_SOURCE_DIR}/contracts/protocol/transport/v1/schema/extensions/vroot/v1/manifest.json"
    "${PROJECT_SOURCE_DIR}/contracts/protocol/transport/v1/schema/extensions/vroot/v1/profile.json"
    "${PROJECT_SOURCE_DIR}/contracts/protocol/transport/v1/schema/extensions/lifecycle/v1/manifest.json"
    "${PROJECT_SOURCE_DIR}/contracts/protocol/transport/v1/schema/extensions/lifecycle/v1/model.json"
  VERBATIM
)
add_custom_target(
  metaflux_pci_guest_profile
  ALL
  DEPENDS "${METAFLUX_PCI_GUEST_PROFILE_HEADER}"
)
add_dependencies(metaflux_transport_schema_projection metaflux_pci_guest_profile)
list(APPEND metaflux_runtime_contract_targets metaflux_transport_schema_projection)

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_test(
    NAME metaflux.contract.transport-measurement-validator
    COMMAND
      "${Python3_EXECUTABLE}" -B
      "${PROJECT_SOURCE_DIR}/tools/validate-transport-measurement.py"
      --root "${PROJECT_SOURCE_DIR}"
  )
  set_tests_properties(
    metaflux.contract.transport-measurement-validator
    PROPERTIES LABELS "abi;contract"
  )
  add_test(
    NAME metaflux.contract.transport-measurement-selftest
    COMMAND
      "${Python3_EXECUTABLE}" -B
      "${PROJECT_SOURCE_DIR}/tests/performance/test-transport-measurement.py"
  )
  set_tests_properties(
    metaflux.contract.transport-measurement-selftest
    PROPERTIES LABELS "abi;contract"
  )
endif()
target_include_directories(
  metaflux_transport_schema_projection
  INTERFACE
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated/include>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/shared/device/v1/include>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/driver/linux/v1/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
install(
  FILES
    "${METAFLUX_TRANSPORT_SCHEMA_HEADER}"
    "${METAFLUX_VFIO_USER_PROFILE_HEADER}"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/metaflux/transport"
  COMPONENT Runtime
)
install(
  FILES "${METAFLUX_PCI_GUEST_PROFILE_HEADER}"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/metaflux/pci"
  COMPONENT Runtime
)
install(
  DIRECTORY driver/linux/v1/include/
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT Runtime
)

set(METAFLUX_BUILD_SHARED_DEVICE_LAYOUT ON)
metaflux_add_component(
  ID contracts.shared-device-layout
  ROLE shared-device-layout
  OPTION METAFLUX_BUILD_SHARED_DEVICE_LAYOUT
  DIRECTORY shared/device/v1
  TARGET metaflux_shared_device_layout
  LANGUAGE C
)
list(APPEND metaflux_runtime_contract_targets metaflux_shared_device_layout)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/hal/v1/include/metaflux/contracts/hal/api.h")
  add_library(metaflux_backend_plugin_api INTERFACE)
  add_library(MetaFlux::BackendPluginApi ALIAS metaflux_backend_plugin_api)
  add_library(MetaFlux::ContractsHal ALIAS metaflux_backend_plugin_api)
  set_target_properties(
    metaflux_backend_plugin_api
    PROPERTIES EXPORT_NAME BackendPluginApi
  )
  metaflux_register_component_graph_entry(
    metaflux_backend_plugin_api
    contracts.backend-plugin-api
    backend-plugin-api
    C
  )
  target_include_directories(
    metaflux_backend_plugin_api
    INTERFACE
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/hal/v1/include>"
      "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  )
  list(APPEND metaflux_runtime_contract_targets metaflux_backend_plugin_api)
  install(
    DIRECTORY hal/v1/include/
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    COMPONENT Runtime
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/protocol/client/v1/include/metaflux/contracts/protocol/client.h")
  add_library(metaflux_client_protocol INTERFACE)
  add_library(MetaFlux::ClientProtocol ALIAS metaflux_client_protocol)
  add_library(MetaFlux::ContractsClient ALIAS metaflux_client_protocol)
  set_target_properties(metaflux_client_protocol PROPERTIES EXPORT_NAME ClientProtocol)
  metaflux_register_component_graph_entry(
    metaflux_client_protocol
    contracts.client-protocol
    client-protocol
    C
  )
  target_include_directories(
    metaflux_client_protocol
    INTERFACE
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/protocol/client/v1/include>"
      "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  )
  list(APPEND metaflux_runtime_contract_targets metaflux_client_protocol)
  install(
    DIRECTORY protocol/client/v1/include/
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    COMPONENT Runtime
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/operator/v1/include/metaflux/contracts/operator/operator.h")
  add_library(metaflux_operator_contract INTERFACE)
  add_library(MetaFlux::OperatorContract ALIAS metaflux_operator_contract)
  add_library(MetaFlux::ContractsOperator ALIAS metaflux_operator_contract)
  set_target_properties(metaflux_operator_contract PROPERTIES EXPORT_NAME OperatorContract)
  metaflux_register_component_graph_entry(
    metaflux_operator_contract
    contracts.operator
    operator-contract
    C
  )
  target_include_directories(
    metaflux_operator_contract
    INTERFACE
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/operator/v1/include>"
      "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  )
  list(APPEND metaflux_runtime_contract_targets metaflux_operator_contract)
  install(
    DIRECTORY operator/v1/include/
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    COMPONENT Runtime
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/storage/v1/include/metaflux/contracts/storage/storage.h")
  add_library(metaflux_kvtier_contract INTERFACE)
  add_library(MetaFlux::KvTierContract ALIAS metaflux_kvtier_contract)
  add_library(MetaFlux::ContractsStorage ALIAS metaflux_kvtier_contract)
  set_target_properties(metaflux_kvtier_contract PROPERTIES EXPORT_NAME KvTierContract)
  metaflux_register_component_graph_entry(
    metaflux_kvtier_contract
    contracts.kvtier
    backend-plugin-api
    C
  )
  target_include_directories(
    metaflux_kvtier_contract
    INTERFACE
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/storage/v1/include>"
      "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  )
  list(APPEND metaflux_runtime_contract_targets metaflux_kvtier_contract)
  install(
    DIRECTORY storage/v1/include/
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    COMPONENT Runtime
  )
endif()

if(
  TARGET metaflux_backend_plugin_api
  AND TARGET metaflux_client_protocol
  AND TARGET metaflux_shared_device_layout
)
  add_library(metaflux_contracts INTERFACE)
  add_library(MetaFlux::Contracts ALIAS metaflux_contracts)
  set_target_properties(metaflux_contracts PROPERTIES EXPORT_NAME Contracts)
  target_link_libraries(
    metaflux_contracts
    INTERFACE
      MetaFlux::BackendPluginApi
      MetaFlux::ClientProtocol
      MetaFlux::SharedDeviceLayout
  )
  if(TARGET metaflux_operator_contract)
    target_link_libraries(metaflux_contracts INTERFACE MetaFlux::OperatorContract)
  endif()
  list(APPEND metaflux_runtime_contract_targets metaflux_contracts)
endif()

if(metaflux_runtime_contract_targets)
  install(
    TARGETS ${metaflux_runtime_contract_targets}
    EXPORT MetaFluxRuntimeTargets
    COMPONENT Runtime
  )
endif()

if(BUILD_TESTING AND METAFLUX_BUILD_TESTS)
  add_subdirectory(protocol/transport/v1/tests)
  add_subdirectory(shared/device/v1/tests)
  add_subdirectory(protocol/client/v1/tests)
  add_subdirectory(hal/v1/tests)
  if(TARGET metaflux_kvtier_contract)
    add_subdirectory(storage/v1/tests)
  endif()
endif()
