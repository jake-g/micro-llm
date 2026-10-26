# micro-llm Workspace Makefile
# ESP32-S3 TinyStories (stories260K) firmware build/flash/verify, colored
# non-resetting serial tailing, and host llama2.c runner.

SHELL := /bin/bash
.DEFAULT_GOAL := help

PYTHON ?= python3
FW_DIR := esp32-llm
DATA_DIR := $(FW_DIR)/data
CACHE_DIR := .cache
LOG ?= $(CACHE_DIR)/serial.log
LINES ?= 60
BAUD ?= 115200
RESET ?=
DURATION ?=

# Prefer ESP-IDF v6.1 (used by esp32-llm), falling back to ~/.espressif/esp-idf.
# Reset PATH and unset VIRTUAL_ENV so an active Python .venv never shadows the
# ESP-IDF Python environment required by export.sh.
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

MODEL ?= $(DATA_DIR)/stories260K.bin
TOK ?= $(DATA_DIR)/tok512_stories.bin
PROMPT ?= Once upon a time
STEPS ?= 120
TEMP ?= 0.0

.PHONY: help port build flash flash-tail tail reset-tail log-tail \
  monitor flash-monitor verify size menuconfig clean \
  host-run params test status

help:
	@printf "\n\033[1mmicro-llm Makefile\033[0m (PORT=%s)\n\n" "$(PORT)"
	@printf "\033[1mESP32-S3 TinyStories Firmware ($(FW_DIR)/):\033[0m\n"
	@printf "  make build          Build esp32-llm firmware via ESP-IDF\n"
	@printf "  make flash          Build and flash esp32-llm to $(PORT)\n"
	@printf "  make flash-tail     Build, flash, and stream live colored serial output\n"
	@printf "  make verify         Reset board and verify greedy golden self-test\n"
	@printf "  make size           Print static RAM and Flash breakdown\n"
	@printf "  make menuconfig     Open ESP-IDF menuconfig\n"
	@printf "  make clean          Clean firmware build and local cache\n\n"
	@printf "\033[1mSerial Observation:\033[0m\n"
	@printf "  make tail           Stream live colored serial output without resetting\n"
	@printf "  make reset-tail     Reset board and stream boot + generations from start\n"
	@printf "  make log-tail       Follow saved serial log file (LINES=$(LINES) LOG=$(LOG))\n"
	@printf "  make monitor        Open interactive idf.py serial monitor on $(PORT)\n"
	@printf "  make flash-monitor  Build, flash, and open idf.py monitor on $(PORT)\n"
	@printf "  make port           Show detected native USB TinyLLM serial device\n\n"
	@printf "\033[1mHost Inference, Training, Tests:\033[0m\n"
	@printf "  make host-run       Run llama2.c on host (MODEL=... TOK=... PROMPT=...)\n"
	@printf "  make params         Print tinyllm-training config parameter and byte sizes\n"
	@printf "  make test           Run offline Python unit tests\n"
	@printf "  make status         Show git, submodule, data, and serial port status\n\n"

# ---------------------------------------------------------------------------
# ESP32-S3 Firmware (esp32-llm/)
# ---------------------------------------------------------------------------

build:
	$(IDF_EXPORT) && idf.py -C $(FW_DIR) build

flash:
	$(IDF_EXPORT) && idf.py -C $(FW_DIR) -p "$(PORT)" flash

flash-tail: flash
	$(PYTHON) scripts/serial_tail.py --port "$(PORT)" --baud $(BAUD) \
	  $(if $(DURATION),--duration $(DURATION)) --log "$(LOG)"

monitor:
	$(IDF_EXPORT) && idf.py -C $(FW_DIR) -p "$(PORT)" monitor

flash-monitor:
	$(IDF_EXPORT) && idf.py -C $(FW_DIR) -p "$(PORT)" flash monitor

size:
	$(IDF_EXPORT) && idf.py -C $(FW_DIR) size

menuconfig:
	$(IDF_EXPORT) && idf.py -C $(FW_DIR) menuconfig

verify:
	$(IDF_EXPORT) && python $(FW_DIR)/scripts/verify_board.py --port "$(PORT)"

clean:
	rm -rf "$(CACHE_DIR)"
	@if [ -d "$(FW_DIR)/build" ]; then $(IDF_EXPORT) && idf.py -C $(FW_DIR) clean; fi

# ---------------------------------------------------------------------------
# Serial Observation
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

# ---------------------------------------------------------------------------
# Host Inference, Training, Tests
# ---------------------------------------------------------------------------

$(CACHE_DIR)/run: third_party/llama2.c/run.c
	@mkdir -p "$(CACHE_DIR)"
	cc -O3 -o "$@" "$<" -lm

host-run: $(CACHE_DIR)/run
	./$(CACHE_DIR)/run "$(MODEL)" -z "$(TOK)" -t $(TEMP) -n $(STEPS) -i "$(PROMPT)"

params:
	$(MAKE) -C tinyllm-training params

test:
	$(PYTHON) -m unittest discover -s scripts -p "test_*.py" -v
	$(PYTHON) -m unittest discover -s $(FW_DIR)/scripts -p "test_*.py" -v

status:
	@echo "Detected PORT: $(PORT)"
	@echo "Data in $(DATA_DIR)/: $$(ls $(DATA_DIR))"
	@git status -sb
	@git submodule status
