# 09-looped-wsp-pi5: Freestanding ARMv8.2-A FP64 sparse assembly inference engine
# for Looped Weight-Space Programming (arXiv:2612.41432).
# Target: Raspberry Pi 5 (4x Cortex-A76, ARMv8.2-A + NEON, zero libc).

HOST_ARCH := $(shell uname -m)
ifeq ($(HOST_ARCH),aarch64)
CROSS ?=
QEMU  ?=
else
CROSS ?= aarch64-linux-gnu-
QEMU  ?= qemu-aarch64 -cpu cortex-a76
endif

ifeq ($(origin AS),default)
AS := $(CROSS)as
endif
ifeq ($(origin LD),default)
LD := $(CROSS)ld
endif
READELF ?= $(CROSS)readelf
OBJDUMP ?= $(CROSS)objdump
PYTHON  ?= python3

ASFLAGS ?= -march=armv8.2-a --fatal-warnings -Iengine
LDFLAGS ?= -static -z noexecstack

BUILD_DIR := build
ENGINE_BIN := $(BUILD_DIR)/wsp-pi5
DAKOTA_RIGGS_BIN := $(BUILD_DIR)/dakota-riggs-pi5
TEST_KERNELS_BIN := $(BUILD_DIR)/test_kernels

ENGINE_COMMON_SRCS := \
	engine/syscalls.S \
	engine/math.S \
	engine/store.S \
	engine/kernels_sp.S \
	engine/attention.S

ENGINE_COMMON_OBJS := $(patsubst engine/%.S,$(BUILD_DIR)/%.o,$(ENGINE_COMMON_SRCS))
MAIN_OBJ := $(BUILD_DIR)/main.o
DAKOTA_RIGGS_OBJ := $(BUILD_DIR)/dakota_riggs_main.o
TEST_KERNELS_OBJ := $(BUILD_DIR)/test_kernels.o

.PHONY: all dakota-riggs check check-dakota-riggs test-store test-kernels test-parity test clean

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

$(DAKOTA_RIGGS_OBJ): engine/dakota_riggs_main.S engine/constants.inc $(BUILD_DIR)/stores/dakota_lexicon.wsp $(BUILD_DIR)/stores/riggs_payload.bin
	@mkdir -p $(BUILD_DIR)
	$(AS) $(ASFLAGS) engine/dakota_riggs_main.S -o $@

$(DAKOTA_RIGGS_BIN): $(ENGINE_COMMON_OBJS) $(DAKOTA_RIGGS_OBJ)
	$(LD) $(LDFLAGS) $^ -o $@

dakota-riggs: $(DAKOTA_RIGGS_BIN) check-dakota-riggs

check: $(ENGINE_BIN)
	! $(READELF) -d $(ENGINE_BIN) | grep -q NEEDED
	! $(OBJDUMP) -d $(ENGINE_BIN) | grep -E -q '\b(smmla|ummla|usmmla|bfdot|bfmmla|bfcvt|sve)\b'

check-dakota-riggs: $(DAKOTA_RIGGS_BIN)
	! $(READELF) -d $(DAKOTA_RIGGS_BIN) | grep -q NEEDED
	! $(OBJDUMP) -d $(DAKOTA_RIGGS_BIN) | grep -E -q '\b(smmla|ummla|usmmla|bfdot|bfmmla|bfcvt|sve)\b'

test-store:
	$(PYTHON) tests/test_store.py -v

test-kernels: $(TEST_KERNELS_BIN)
	QEMU="$(QEMU)" $(PYTHON) tests/test_kernels.py -v

test-parity: $(ENGINE_BIN) check
	QEMU="$(QEMU)" $(PYTHON) tests/test_parity.py -v

test: test-store test-kernels test-parity

clean:
	rm -rf $(BUILD_DIR)
