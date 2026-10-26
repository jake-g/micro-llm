# micro-llm Workspace Makefile (sensor branch)
# ESP32-S3 onboard die-temperature sensor TinyLLM demo firmware, colored
# non-resetting serial tailing, model fingerprinting, and host llama2.c runner.

SHELL := /bin/bash
.DEFAULT_GOAL := help

PYTHON ?= python3
FW_DIR := esp32-llm
SENSOR_DATA_DIR := $(FW_DIR)/data_sensor
CACHE_DIR := .cache
LOG ?= $(CACHE_DIR)/serial.log
LINES ?= 60
BAUD ?= 115200
RESET ?=
DURATION ?=

# Prefer ESP-IDF v6.1 (used by esp32-llm), falling back to ~/.espressif/esp-idf.
IDF_SCRIPT := $(shell [ -f "$$HOME/esp/esp-idf-v6.1/export.sh" ] && \
  echo "$$HOME/esp/esp-idf-v6.1/export.sh" || \
  echo "$$HOME/.espressif/esp-idf/export.sh")
IDF_EXPORT := unset VIRTUAL_ENV PYTHONHOME PYTHONPATH IDF_PYTHON_ENV_PATH; \
  export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"; \
  source "$(IDF_SCRIPT)" >/dev/null 2>&1

# Auto-detect Espressif USB CDC/JTAG port (VID 0x303A = 12346), falling back
# to /dev/cu.usbmodem* or /dev/ttyACM*; never touch /dev/cu.usbserial-*.
ESPRESSIF_PORT := $(shell ioreg -r -c IOUSBHostDevice -l -w0 2>/dev/null | \
  awk '/"idVendor" = 12346/{f=1} /"idVendor" = / && !/12346/{f=0} f && /"IOCalloutDevice"/{gsub(/.*= "|"/, ""); print; exit}')
DETECTED_PORT := $(if $(ESPRESSIF_PORT),$(ESPRESSIF_PORT),$(shell ls /dev/cu.usbmodem* /dev/ttyACM* 2>/dev/null | head -n 1))
PORT ?= $(if $(ESP32_LLM_PORT),$(ESP32_LLM_PORT),$(if $(DETECTED_PORT),$(DETECTED_PORT),/dev/cu.usbmodem1101))

RUN ?= mcu-self-v3
SENSOR_PROMPT ?= MCU T=39.5 DT=+0.2 CPU=4 RAM=172 FRAG=18 PSRAM=541 RSSI=-52 APS=6 TPS=18.5 RST=USB UP=120 >
SENSOR_STEPS ?= 128
MCU_PROJECT_DIR := $(CURDIR)/mcu_sensor
TINYLLM_PY := tinyllm-training/.venv/bin/python

MODEL ?= $(SENSOR_DATA_DIR)/model.bin
TOK ?= $(SENSOR_DATA_DIR)/tokenizer.bin
PROMPT ?= $(SENSOR_PROMPT)
STEPS ?= $(SENSOR_STEPS)
TEMP ?= 0.0

.PHONY: help port stage build flash flash-tail tail reset-tail log-tail \
  stream identify monitor flash-monitor verify size menuconfig clean \
  host-run dataset remote-train remote-status remote-fetch eval params test status

help:
	@printf "\n\033[1mmicro-llm Makefile [sensor branch]\033[0m (PORT=%s RUN=%s)\n\n" "$(PORT)" "$(RUN)"
	@printf "\033[1mESP32-S3 Self-Aware TinyLLM Firmware ($(FW_DIR)/):\033[0m\n"
	@printf "  make stage          Stage $(RUN) model + golden selftest into $(SENSOR_DATA_DIR)/\n"
	@printf "  make build          Stage $(RUN) and build esp32-llm self-aware + RGB LED firmware\n"
	@printf "  make flash          Stage $(RUN), build, and flash to $(PORT)\n"
	@printf "  make flash-tail     Stage $(RUN), build, flash, and stream live serial output\n"
	@printf "  make verify         Reset board and verify greedy golden self-test\n"
	@printf "  make size           Print static RAM and Flash breakdown\n"
	@printf "  make menuconfig     Open ESP-IDF menuconfig\n"
	@printf "  make clean          Clean firmware build, staged sensor data, and local cache\n\n"
	@printf "\033[1mSerial Observation & Model Probing:\033[0m\n"
	@printf "  make tail           Stream live colored serial output without resetting\n"
	@printf "  make reset-tail     Reset board and stream boot + generations from start\n"
	@printf "  make log-tail       Follow saved serial log file (LINES=$(LINES) LOG=$(LOG))\n"
	@printf "  make stream         Interactive serial stream + model summary on exit\n"
	@printf "  make identify       Identify firmware and exact flashed checkpoint on $(PORT)\n"
	@printf "  make monitor        Open interactive idf.py serial monitor on $(PORT)\n"
	@printf "  make flash-monitor  Stage $(RUN), flash, and open idf.py monitor on $(PORT)\n"
	@printf "  make port           Show detected native USB TinyLLM serial device\n\n"
	@printf "\033[1mHost Inference, Dataset, Remote GPU Training & Tests:\033[0m\n"
	@printf "  make dataset        Build ESP32-S3 self-awareness dataset + tok512 shards\n"
	@printf "  make remote-train   Sync mcu_sensor and launch GPU training (RUN=$(RUN))\n"
	@printf "  make remote-status  Check remote GPU training status for RUN=$(RUN)\n"
	@printf "  make remote-fetch   Fetch exported model.bin + tok512.bin from training PC\n"
	@printf "  make eval           Evaluate $(RUN) on held-out test split with host run.c\n"
	@printf "  make host-run       Run llama2.c on host (MODEL=... TOK=... PROMPT=...)\n"
	@printf "  make params         Print tinyllm-training config parameter and byte sizes\n"
	@printf "  make test           Run offline Python unit tests\n"
	@printf "  make status         Show git, submodule, staged model, and serial port status\n\n"

# ---------------------------------------------------------------------------
# Sensor Checkpoint Staging & ESP32-S3 Firmware (esp32-llm/)
# ---------------------------------------------------------------------------

stage: $(CACHE_DIR)/run
	@EXPORT_DIR=""; \
	for d in "mcu_sensor/runs/$(RUN)/export" \
	         "tinyllm-training/runs/$(RUN)/export" \
	         "tinyllm-training/remote_mirror/runs/$(RUN)/export"; do \
	  if [ -f "$$d/model.bin" ]; then EXPORT_DIR="$$d"; break; fi; \
	done; \
	if [ -z "$$EXPORT_DIR" ]; then \
	  echo "Run $(RUN) export not found under mcu_sensor/runs/ or tinyllm-training/"; exit 1; \
	fi; \
	MODEL_SUM=$$(cksum "$$EXPORT_DIR/model.bin" | awk '{print $$1 ":" $$2}'); \
	STAGE_KEY="$(RUN)|$$MODEL_SUM|$(SENSOR_PROMPT)|$(SENSOR_STEPS)"; \
	CURRENT_KEY=$$(cat "$(CACHE_DIR)/staged_run" 2>/dev/null || true); \
	if [ "$$CURRENT_KEY" = "$$STAGE_KEY" ] && \
	   [ -f "$(SENSOR_DATA_DIR)/model.bin" ] && \
	   [ -f "$(SENSOR_DATA_DIR)/tokenizer.bin" ] && \
	   [ -f "$(SENSOR_DATA_DIR)/selftest.txt" ]; then \
	  exit 0; \
	fi; \
	TOK_SRC=$$(ls "$$EXPORT_DIR"/tok*.bin "$$EXPORT_DIR"/tokenizer.bin 2>/dev/null | head -n 1); \
	mkdir -p "$(SENSOR_DATA_DIR)" "$(CACHE_DIR)"; \
	cp "$$EXPORT_DIR/model.bin" "$(SENSOR_DATA_DIR)/model.bin"; \
	cp "$$TOK_SRC" "$(SENSOR_DATA_DIR)/tokenizer.bin"; \
	GOLDEN=$$(./$(CACHE_DIR)/run "$(SENSOR_DATA_DIR)/model.bin" -z "$(SENSOR_DATA_DIR)/tokenizer.bin" \
	  -t 0 -n $(SENSOR_STEPS) -i "$(SENSOR_PROMPT)" | head -n 1 | tr -d '\r'); \
	printf "%s\n%s\n%s\n" "$(SENSOR_STEPS)" "$(SENSOR_PROMPT)" "$$GOLDEN" > "$(SENSOR_DATA_DIR)/selftest.txt"; \
	printf "%s" "$$STAGE_KEY" > "$(CACHE_DIR)/staged_run"; \
	echo "Staged Sensor model $(RUN) ($$EXPORT_DIR/model.bin) in $(SENSOR_DATA_DIR)/"

build: stage
	$(IDF_EXPORT) && idf.py -C $(FW_DIR) build

flash: stage
	$(IDF_EXPORT) && idf.py -C $(FW_DIR) -p "$(PORT)" flash

flash-tail: flash
	$(PYTHON) scripts/serial_tail.py --port "$(PORT)" --baud $(BAUD) \
	  $(if $(DURATION),--duration $(DURATION)) --log "$(LOG)"

monitor:
	$(IDF_EXPORT) && idf.py -C $(FW_DIR) -p "$(PORT)" monitor

flash-monitor: stage
	$(IDF_EXPORT) && idf.py -C $(FW_DIR) -p "$(PORT)" flash monitor

size: stage
	$(IDF_EXPORT) && idf.py -C $(FW_DIR) size

menuconfig:
	$(IDF_EXPORT) && idf.py -C $(FW_DIR) menuconfig

verify:
	$(IDF_EXPORT) && python $(FW_DIR)/scripts/verify_board.py --port "$(PORT)"

clean:
	rm -rf "$(CACHE_DIR)" "$(SENSOR_DATA_DIR)"
	@if [ -d "$(FW_DIR)/build" ]; then $(IDF_EXPORT) && idf.py -C $(FW_DIR) clean; fi

# ---------------------------------------------------------------------------
# Serial Observation & Model Probing
# ---------------------------------------------------------------------------

port:
	@ls -l /dev/cu.usbmodem* /dev/ttyACM* 2>/dev/null || \
	  echo "No /dev/cu.usbmodem* or /dev/ttyACM* device connected."

tail:
	@mkdir -p "$(dir $(LOG))"
	$(PYTHON) scripts/serial_tail.py --port "$(PORT)" --baud $(BAUD) \
	  $(if $(RESET),--reset) $(if $(DURATION),--duration $(DURATION)) --log "$(LOG)"

reset-tail:
	@$(MAKE) --no-print-directory tail RESET=1

log-tail:
	@mkdir -p "$(dir $(LOG))" && touch "$(LOG)"
	tail -n $(LINES) -f "$(LOG)"

stream:
	@mkdir -p "$(dir $(LOG))"
	$(PYTHON) scripts/stream_board.py --port "$(PORT)" --baud $(BAUD) --log "$(LOG)"

identify:
	$(PYTHON) scripts/stream_board.py --port "$(PORT)" --baud $(BAUD) --reset --identify --quiet

# ---------------------------------------------------------------------------
# Host Inference, Dataset, Remote GPU Training & Tests
# ---------------------------------------------------------------------------

$(CACHE_DIR)/run: third_party/llama2.c/run.c
	@mkdir -p "$(CACHE_DIR)"
	cc -O3 -o "$@" "$<" -lm

host-run: stage $(CACHE_DIR)/run
	./$(CACHE_DIR)/run "$(MODEL)" -z "$(TOK)" -t $(TEMP) -n $(STEPS) -i "$(PROMPT)"

dataset:
	TINYLLM_PROJECT_DIR="$(MCU_PROJECT_DIR)" \
	PYTHONPATH="$(CURDIR)/tinyllm-training:$(MCU_PROJECT_DIR)" \
	  $(TINYLLM_PY) -m tinyllm.data.build_dataset --plugin mcu_self.plugin
	TINYLLM_PROJECT_DIR="$(MCU_PROJECT_DIR)" \
	PYTHONPATH="$(CURDIR)/tinyllm-training:$(MCU_PROJECT_DIR)" \
	  $(TINYLLM_PY) -m tinyllm.train.tokenizer --vocab 512
	TINYLLM_PROJECT_DIR="$(MCU_PROJECT_DIR)" \
	PYTHONPATH="$(CURDIR)/tinyllm-training:$(MCU_PROJECT_DIR)" \
	  $(TINYLLM_PY) -m tinyllm.train.pretokenize --vocab 512

remote-train:
	$(TINYLLM_PY) -m tinyllm.remote.remote --project "$(MCU_PROJECT_DIR)" sync
	$(TINYLLM_PY) -m tinyllm.remote.remote --project "$(MCU_PROJECT_DIR)" train \
	  --config s260k --run "$(RUN)" --set n_layers=6 --max-iters 7000

remote-status:
	$(TINYLLM_PY) -m tinyllm.remote.remote --project "$(MCU_PROJECT_DIR)" status --run "$(RUN)"

remote-fetch:
	$(TINYLLM_PY) -m tinyllm.remote.remote --project "$(MCU_PROJECT_DIR)" fetch --run "$(RUN)"

eval:
	TINYLLM_PROJECT_DIR="$(MCU_PROJECT_DIR)" \
	PYTHONPATH="$(CURDIR)/tinyllm-training:$(MCU_PROJECT_DIR)" \
	  $(TINYLLM_PY) -m tinyllm.eval.evaluate --run "$(RUN)" --split test --limit 240 --backend runc --plugin mcu_self.plugin

params:
	$(MAKE) -C tinyllm-training params

test:
	$(PYTHON) -m unittest discover -s scripts -p "test_*.py" -v
	$(PYTHON) -m unittest discover -s $(FW_DIR)/scripts -p "test_*.py" -v
	$(TINYLLM_PY) -m unittest discover -s mcu_sensor/tests -p "test_*.py" -v

status:
	@echo "Detected PORT: $(PORT)"
	@echo "Staged RUN: $$(cat $(CACHE_DIR)/staged_run 2>/dev/null || echo none)"
	@echo "Sensor data in $(SENSOR_DATA_DIR)/: $$(ls $(SENSOR_DATA_DIR) 2>/dev/null || echo empty)"
	@git status -sb
	@git submodule status

