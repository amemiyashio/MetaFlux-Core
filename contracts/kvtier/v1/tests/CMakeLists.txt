add_executable(metaflux_contract_kvtier_v1_test kvtier_contract_test.c)
target_link_libraries(metaflux_contract_kvtier_v1_test PRIVATE MetaFlux::KvTierContract)
metaflux_configure_target(metaflux_contract_kvtier_v1_test C)

add_test(
  NAME metaflux.contract.kvtier.v1
  COMMAND metaflux_contract_kvtier_v1_test
)
set_tests_properties(
  metaflux.contract.kvtier.v1
  PROPERTIES LABELS "abi;contract;check:contract-kvtier-v1"
)
