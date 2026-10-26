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

# Auto-detect native USB CDC TinyLLM port (/dev/cu.usbmodem* or /dev/ttyACM*);
# never auto-select /dev/cu.usbserial-* (owned by external UART boards).
DETECTED_PORT := $(shell ls /dev/cu.usbmodem* /dev/ttyACM* 2>/dev/null | head -n 1)
PORT ?= $(if $(ESP32_LLM_PORT),$(ESP32_LLM_PORT),$(if $(DETECTED_PORT),$(DETECTED_PORT),/dev/cu.usbmodem1101))

RUN ?= s260k-l6-v6
SENSOR_PROMPT ?= T=38.4 RH=NA P=NA L=NA V=NA S=NA >
SENSOR_STEPS ?= 64

MODEL ?= $(SENSOR_DATA_DIR)/model.bin
TOK ?= $(SENSOR_DATA_DIR)/tokenizer.bin
PROMPT ?= $(SENSOR_PROMPT)
STEPS ?= $(SENSOR_STEPS)
TEMP ?= 0.0

.PHONY: help port stage build flash flash-tail tail reset-tail log-tail \
  stream identify monitor flash-monitor verify size menuconfig clean \
  host-run params test status

help:
	@printf "\n\033[1mmicro-llm Makefile [sensor branch]\033[0m (PORT=%s RUN=%s)\n\n" "$(PORT)" "$(RUN)"
	@printf "\033[1mESP32-S3 Sensor TinyLLM Firmware ($(FW_DIR)/):\033[0m\n"
	@printf "  make stage          Stage $(RUN) model + golden selftest into $(SENSOR_DATA_DIR)/\n"
	@printf "  make build          Stage $(RUN) and build esp32-llm sensor firmware\n"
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
	@printf "\033[1mHost Inference, Training, Tests:\033[0m\n"
	@printf "  make host-run       Run llama2.c on host (MODEL=... TOK=... PROMPT=...)\n"
	@printf "  make params         Print tinyllm-training config parameter and byte sizes\n"
	@printf "  make test           Run offline Python unit tests\n"
	@printf "  make status         Show git, submodule, staged model, and serial port status\n\n"

# ---------------------------------------------------------------------------
# Sensor Checkpoint Staging & ESP32-S3 Firmware (esp32-llm/)
# ---------------------------------------------------------------------------

stage: $(CACHE_DIR)/run
	@CURRENT_RUN=$$(cat "$(CACHE_DIR)/staged_run" 2>/dev/null || true); \
	if [ "$$CURRENT_RUN" = "$(RUN)" ] && \
	   [ -f "$(SENSOR_DATA_DIR)/model.bin" ] && \
	   [ -f "$(SENSOR_DATA_DIR)/tokenizer.bin" ] && \
	   [ -f "$(SENSOR_DATA_DIR)/selftest.txt" ]; then \
	  exit 0; \
	fi; \
	EXPORT_DIR=""; \
	for d in "tinyllm-training/runs/$(RUN)/export" \
	         "tinyllm-training/remote_mirror/runs/$(RUN)/export"; do \
	  if [ -f "$$d/model.bin" ]; then EXPORT_DIR="$$d"; break; fi; \
	done; \
	if [ -z "$$EXPORT_DIR" ]; then \
	  echo "Run $(RUN) export not found under tinyllm-training/"; exit 1; \
	fi; \
	TOK_SRC=$$(ls "$$EXPORT_DIR"/tok*.bin "$$EXPORT_DIR"/tokenizer.bin 2>/dev/null | head -n 1); \
	mkdir -p "$(SENSOR_DATA_DIR)" "$(CACHE_DIR)"; \
	cp "$$EXPORT_DIR/model.bin" "$(SENSOR_DATA_DIR)/model.bin"; \
	cp "$$TOK_SRC" "$(SENSOR_DATA_DIR)/tokenizer.bin"; \
	GOLDEN=$$(./$(CACHE_DIR)/run "$(SENSOR_DATA_DIR)/model.bin" -z "$(SENSOR_DATA_DIR)/tokenizer.bin" \
	  -t 0 -n $(SENSOR_STEPS) -i "$(SENSOR_PROMPT)" | head -n 1 | tr -d '\r'); \
	printf "%s\n%s\n%s\n" "$(SENSOR_STEPS)" "$(SENSOR_PROMPT)" "$$GOLDEN" > "$(SENSOR_DATA_DIR)/selftest.txt"; \
	printf "%s" "$(RUN)" > "$(CACHE_DIR)/staged_run"; \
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
# Host Inference, Training, Tests
# ---------------------------------------------------------------------------

$(CACHE_DIR)/run: third_party/llama2.c/run.c
	@mkdir -p "$(CACHE_DIR)"
	cc -O3 -o "$@" "$<" -lm

host-run: stage $(CACHE_DIR)/run
	./$(CACHE_DIR)/run "$(MODEL)" -z "$(TOK)" -t $(TEMP) -n $(STEPS) -i "$(PROMPT)"

params:
	$(MAKE) -C tinyllm-training params

test:
	$(PYTHON) -m unittest discover -s scripts -p "test_*.py" -v
	$(PYTHON) -m unittest discover -s $(FW_DIR)/scripts -p "test_*.py" -v

status:
	@echo "Detected PORT: $(PORT)"
	@echo "Staged RUN: $$(cat $(CACHE_DIR)/staged_run 2>/dev/null || echo none)"
	@echo "Sensor data in $(SENSOR_DATA_DIR)/: $$(ls $(SENSOR_DATA_DIR) 2>/dev/null || echo empty)"
	@git status -sb
	@git submodule status
