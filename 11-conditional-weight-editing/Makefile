BASE := ../08-intellect4-pi5
PARTS := syscalls math iq_tables kernels_q8 kernels_iq hc store patch uring cache router attention kv_state sampler main
OBJS := $(addprefix $(BASE)/build/,$(addsuffix .o,$(PARTS)))
PYTHON ?= python3
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export TOKENIZERS_PARALLELISM := false
.PHONY: all test
all:
	$(MAKE) -C $(BASE) all check
	mkdir -p build
	as --fatal-warnings -march=armv8.2-a+dotprod -I$(BASE)/engine gate.S -o build/gate.o
	ld --fatal-warnings -static -z noexecstack --wrap=patch_apply_shared_down $(OBJS) build/gate.o -o build/i4-gated
	test -z "$$(nm -u build/i4-gated)"
test: all
	$(PYTHON) -B -m unittest discover -s . -v
