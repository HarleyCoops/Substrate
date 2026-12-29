# 08-intellect4-pi5: Handwritten ARMv8.2-A + dotprod assembly inference engine for INTELLECT-4
# Target: Raspberry Pi 5 (4x Cortex-A76, ARMv8.2-A + NEON + dotprod, no SVE/i8mm/bf16), zero libc.

HOST_ARCH := $(shell uname -m)
ifeq ($(HOST_ARCH),aarch64)
CROSS ?=
QEMU  ?=
else
CROSS ?= aarch64-linux-gnu-
QEMU  ?= qemu-aarch64 -cpu cortex-a76
endif

ifeq ($(origin AS),default)
AS      := $(CROSS)as
endif
ifeq ($(origin LD),default)
LD      := $(CROSS)ld
endif
READELF ?= $(CROSS)readelf
OBJDUMP ?= $(CROSS)objdump
PYTHON  ?= python3

ASFLAGS ?= -march=armv8.2-a+dotprod --fatal-warnings -Iengine
LDFLAGS ?= -static -z noexecstack

BUILD_DIR := build
ENGINE_BIN := $(BUILD_DIR)/intellect4-pi5
TEST_KERNELS_BIN := $(BUILD_DIR)/test_kernels

ENGINE_COMMON_SRCS := \
	engine/syscalls.S \
	engine/math.S \
	engine/iq_tables.S \
	engine/kernels_q8.S \
	engine/kernels_iq.S \
	engine/hc.S \
	engine/store.S \
	engine/patch.S \
	engine/uring.S \
	engine/cache.S \
	engine/router.S \
	engine/attention.S \
	engine/kv_state.S \
	engine/sampler.S

ENGINE_COMMON_OBJS := $(patsubst engine/%.S,$(BUILD_DIR)/%.o,$(ENGINE_COMMON_SRCS))
MAIN_OBJ := $(BUILD_DIR)/main.o
TEST_KERNELS_OBJ := $(BUILD_DIR)/test_kernels.o

.PHONY: all check test-measure test-store test-patch test-kernels test-parity test-agent test clean

all: $(ENGINE_BIN)

$(BUILD_DIR)/%.o: engine/%.S engine/constants.inc
	@mkdir -p $(BUILD_DIR)
	$(AS) $(ASFLAGS) $< -o $@

$(TEST_KERNELS_OBJ): tests/test_kernels.S engine/constants.inc
	@mkdir -p $(BUILD_DIR)
	$(AS) $(ASFLAGS) $< -o $@

$(ENGINE_BIN): $(ENGINE_COMMON_OBJS) $(MAIN_OBJ)
	$(LD) $(LDFLAGS) $^ -o $@

$(TEST_KERNELS_BIN): $(ENGINE_COMMON_OBJS) $(TEST_KERNELS_OBJ)
	$(LD) $(LDFLAGS) $^ -o $@

check: $(ENGINE_BIN)
	! $(READELF) -d $(ENGINE_BIN) | grep -q NEEDED
	! $(OBJDUMP) -d $(ENGINE_BIN) | grep -E -q '\b(smmla|ummla|usmmla|bfdot|bfmmla|bfcvt)\b'

test-measure:
	cd baseline && $(PYTHON) -m unittest -v test_measure

test-store:
	$(PYTHON) tests/test_store.py -v

test-patch: $(ENGINE_BIN) check
	QEMU="$(QEMU)" $(PYTHON) tests/test_patch.py -v

test-kernels: $(TEST_KERNELS_BIN)
	QEMU="$(QEMU)" $(PYTHON) tests/test_kernels.py -v

test-parity: $(ENGINE_BIN) check
	QEMU="$(QEMU)" $(PYTHON) tests/test_parity.py -v

test-agent: $(ENGINE_BIN) check
	$(PYTHON) -m unittest discover -v -s tests -p test_tool_budget.py
	QEMU="$(QEMU)" $(PYTHON) tests/test_gate4_agent.py -v

test: test-measure test-store test-patch test-kernels test-parity test-agent

clean:
	rm -rf $(BUILD_DIR)

.PHONY: test-renderer
test-renderer: $(ENGINE_BIN) check
	QEMU="$(QEMU)" $(PYTHON) tests/test_intellect4_renderer.py -v
