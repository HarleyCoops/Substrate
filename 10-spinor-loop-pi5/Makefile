PYTHON ?= python3
WSP := ../09-looped-wsp-pi5/engine
EL1 := ../02-baremetal-os/arm64
ASFLAGS := --fatal-warnings -march=armv8-a
LDOPT := --fatal-warnings -z noexecstack
SEEDS := 42 43 44
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1

B := build
ifeq ($(VARIABLE),1)
B := build/variable
ANCHOR := --defsym ANCHOR=1
MODE := --variable
endif
CORE := $(B)/loop.o build/step.o build/math.o build/score.o

.PHONY: all train test test-boot bench
all: $(SEEDS:%=$(B)/linux%) $(SEEDS:%=$(B)/kernel%.elf)
train: | $(B)
	$(PYTHON) -Bu train.py $(MODE)
build build/variable:
	mkdir -p $@
build/%.o: %.S | build
	as $(ASFLAGS) -o $@ $<
$(B)/loop.o: loop.S | $(B)
	as $(ASFLAGS) $(ANCHOR) -o $@ $<
build/math.o: $(WSP)/math.S $(WSP)/constants.inc | build
	as $(ASFLAGS) -I$(WSP) -o $@ $<
build/boot.o: $(EL1)/boot.S | build
	as $(ASFLAGS) -o $@ $<
build/guest.o: driver.S | build
	as $(ASFLAGS) --defsym GUEST=1 -o $@ $<
$(B)/image%.o: $(B)/seed%.bin image.S
	as $(ASFLAGS) --defsym SEED=$* -I$(B) -o $@ image.S
$(B)/linux%: build/driver.o $(CORE) $(B)/image%.o
	ld $(LDOPT) -static -o $@ $^
$(B)/kernel%.elf: build/boot.o build/guest.o $(CORE) $(B)/image%.o $(EL1)/linker.ld
	ld $(LDOPT) -T $(EL1)/linker.ld -o $@ $(filter %.o,$^)

# Shared objects exist only to test the kernels against PyTorch via ctypes.
build/step.so: build/step.o
$(B)/loop.so: $(CORE)
build/score.so: build/score.o build/math.o
build/%.so:
	ld $(LDOPT) -shared -Bsymbolic -o $@ $^
test: build/step.so build/score.so
	$(MAKE) VARIABLE=0 build/loop.so
	$(MAKE) VARIABLE=1 build/variable/loop.so
	$(PYTHON) -B test_spinor.py -v
test-boot: all
	$(PYTHON) -B test_boot.py -v $(MODE)
bench: all
	$(PYTHON) -Bu bench.py $(MODE)
.SECONDARY:
