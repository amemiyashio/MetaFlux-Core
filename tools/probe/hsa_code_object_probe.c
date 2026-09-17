#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hsa/hsa.h>

static hsa_status_t find_gpu(hsa_agent_t agent, void *data) {
    hsa_device_type_t type;
    hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (type == HSA_DEVICE_TYPE_GPU) {
        *(hsa_agent_t *)data = agent;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t print_symbol(hsa_executable_t exec, hsa_agent_t agent, hsa_executable_symbol_t symbol, void *data) {
    uint32_t name_len = 0;
    hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH, &name_len);
    char *name = malloc(name_len + 1);
    hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_NAME, name);
    name[name_len] = 0;

    uint64_t code_handle = 0;
    hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &code_handle);

    uint32_t kernarg_size = 0;
    hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &kernarg_size);

    printf("  Symbol: %s, kernel_object = 0x%llx, kernarg_size = %u\n",
           name, (unsigned long long)code_handle, kernarg_size);
    free(name);
    return HSA_STATUS_SUCCESS;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <code_object_path>\n", argv[0]);
        return 1;
    }

    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 1; }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = malloc(size);
    fread(buf, 1, size, f);
    fclose(f);

    hsa_init();
    hsa_agent_t gpu = {0};
    hsa_iterate_agents(find_gpu, &gpu);

    hsa_code_object_reader_t reader = {0};
    hsa_status_t status = hsa_code_object_reader_create_from_memory(buf, size, &reader);
    if (status != HSA_STATUS_SUCCESS) {
        printf("code_object_reader_create_from_memory failed: 0x%x\n", status);
        return 1;
    }

    hsa_executable_t exec = {0};
    status = hsa_executable_create_alt(HSA_PROFILE_BASE, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &exec);
    if (status != HSA_STATUS_SUCCESS) {
        printf("executable_create_alt failed: 0x%x\n", status);
        return 1;
    }

    status = hsa_executable_load_agent_code_object(exec, gpu, reader, NULL, NULL);
    if (status != HSA_STATUS_SUCCESS) {
        printf("executable_load_agent_code_object failed: 0x%x\n", status);
        return 1;
    }

    status = hsa_executable_freeze(exec, NULL);
    if (status != HSA_STATUS_SUCCESS) {
        printf("executable_freeze failed: 0x%x\n", status);
        return 1;
    }

    printf("Executable loaded successfully! Iterating symbols:\n");
    hsa_executable_iterate_agent_symbols(exec, gpu, print_symbol, NULL);

    hsa_executable_destroy(exec);
    hsa_code_object_reader_destroy(reader);
    free(buf);
    hsa_shut_down();
    return 0;
}
