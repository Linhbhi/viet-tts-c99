CC           ?= gcc
CFLAGS       ?= -std=c99 -O3 -Wall -Wextra -Werror -ffast-math -fno-finite-math-only -DVTTS_USE_THREADS
NATIVE_FLAGS ?= -march=native
LDFLAGS      ?= -lm -pthread

BUILD_DIR := build
CORE_SRCS := csrc/g2p_vi.c csrc/ops.c csrc/istft.c csrc/vtts.c
FLAGS_STAMP := $(BUILD_DIR)/.cflags
ARCH_CFLAGS := $(filter -march=% -mcpu=% -mtune=% -mavx% -mfma,$(CFLAGS))

.PHONY: all native scalar clean test wasm force_cflags

all: $(BUILD_DIR)/vtts

native:
	$(MAKE) CFLAGS="$(CFLAGS) $(NATIVE_FLAGS)" all

force_cflags:

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(FLAGS_STAMP): force_cflags | $(BUILD_DIR)
	@printf '%s\n' '$(CFLAGS)' | cmp -s - $@ || printf '%s\n' '$(CFLAGS)' > $@

$(BUILD_DIR)/vtts: $(CORE_SRCS) csrc/main.c $(FLAGS_STAMP) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CORE_SRCS) csrc/main.c -o $@ $(LDFLAGS)
	strip $@ 2>/dev/null || true
	@ls -lh $@

scalar: $(CORE_SRCS) csrc/main.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -DVTTS_SCALAR_ONLY $(CORE_SRCS) csrc/main.c -o $(BUILD_DIR)/vtts-scalar $(LDFLAGS)
	@ls -lh $(BUILD_DIR)/vtts-scalar

$(BUILD_DIR)/test_g2p_cli: csrc/g2p_vi.c tests/test_g2p_cli.c | $(BUILD_DIR)
	$(CC) -std=c99 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all \
		csrc/g2p_vi.c tests/test_g2p_cli.c -o $@

$(BUILD_DIR)/test_kernels: $(CORE_SRCS) tests/test_kernels.c $(FLAGS_STAMP) | $(BUILD_DIR)
	$(CC) -std=c99 -O2 -Wall -Wextra -Werror $(ARCH_CFLAGS) -fsanitize=undefined -fno-sanitize-recover=all \
		$(CORE_SRCS) tests/test_kernels.c -o $@ $(LDFLAGS)

test:
	$(MAKE) CFLAGS="$(CFLAGS) $(NATIVE_FLAGS)" $(BUILD_DIR)/vtts $(BUILD_DIR)/test_kernels
	$(MAKE) scalar $(BUILD_DIR)/test_g2p_cli
	@echo "=== [1/6] G2P Parity Test (Python vs C99) ==="
	python3 tests/test_g2p_parity.py
	@echo "=== [2/6] Kernel SIMD + Loader Fuzz + WAV Tests (UBSan) ==="
	./$(BUILD_DIR)/test_kernels
	@echo "=== [3/6] End-to-End Model Parity & Speed Benchmark (v5 FP32/Q8/Q4Q8/Q4) ==="
	python3 tests/test_e2e_parity.py
	@echo "=== [4/6] End-to-End Model Parity & Speed Benchmark (v7 MB-iSTFT-VITS-Lite) ==="
	python3 tests/test_e2e_v7_parity.py
	@echo "=== [5/6] End-to-End Model Parity & Speed Benchmark (v8 5-Speaker Distilled) ==="
	python3 tests/test_e2e_v8_parity.py
	@echo "=== [6/6] End-to-End Model Parity & Speed Benchmark (v9 5-Speaker HiFT+NSF) ==="
	python3 tests/test_e2e_v9_parity.py

wasm: | $(BUILD_DIR)
	emcc -std=c99 -O3 -msimd128 -DVTTS_NO_MMAP \
		$(CORE_SRCS) wasm/vtts_wasm.c \
		-s MODULARIZE=1 -s EXPORT_NAME=createVttsModule \
		-s ALLOW_MEMORY_GROWTH=1 -s STACK_SIZE=524288 \
		-s EXPORTED_FUNCTIONS='["_vtts_wasm_alloc","_vtts_wasm_free","_vtts_wasm_init","_vtts_wasm_set_speaker","_vtts_wasm_sample_rate","_vtts_wasm_synthesize","_vtts_wasm_pcm_ptr"]' \
		-s EXPORTED_RUNTIME_METHODS='["HEAPU8","HEAPF32"]' \
		-o $(BUILD_DIR)/vtts.js

clean:
	rm -rf $(BUILD_DIR)
