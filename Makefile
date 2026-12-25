SHELL := /bin/bash
SCENARIO ?= test_environment
HEADLESS ?= false
RECORD_MCAP ?= false
RUNTIME_DIR ?= $(HOME)/forest_runtime
WS_DIR := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))

.PHONY: bootstrap export-model worlds build test sim clean

bootstrap:
	bash "$(WS_DIR)/scripts/bootstrap_wsl.sh"

export-model:
	source $(RUNTIME_DIR)/venv/bin/activate && \
	if [ -d /usr/lib/wsl/lib ]; then export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$${LD_LIBRARY_PATH:-}"; fi && \
	python3 "$(WS_DIR)/scripts/export_models.py" --benchmark

worlds:
	source $(RUNTIME_DIR)/venv/bin/activate && \
	python3 "$(WS_DIR)/scripts/generate_assets_and_world.py" --all

build:
	source /opt/ros/jazzy/setup.bash && \
	source $(RUNTIME_DIR)/ws_install/setup.bash && \
	cd "$(WS_DIR)" && \
	colcon build --base-paths src \
	  --build-base $(RUNTIME_DIR)/ws_build \
	  --install-base $(RUNTIME_DIR)/ws_install \
	  --symlink-install

test:
	source $(RUNTIME_DIR)/venv/bin/activate && \
	PYTHONPATH="$(WS_DIR)/src/forest_vio_bridge:$(WS_DIR)/src/forest_perception:$(WS_DIR)/src/forest_target_tracker:$(WS_DIR)/src/forest_lattice_planner:$${PYTHONPATH:-}" \
	pytest -v "$(WS_DIR)/tests"

sim:
	source /opt/ros/jazzy/setup.bash && \
	source $(RUNTIME_DIR)/ws_install/setup.bash && \
	source $(RUNTIME_DIR)/venv/bin/activate && \
	if grep -qi microsoft /proc/version 2>/dev/null; then export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA LD_LIBRARY_PATH="/usr/lib/wsl/lib:$${LD_LIBRARY_PATH:-}"; fi && \
	ros2 launch forest_sim_bringup mission.launch.py scenario:=$(SCENARIO) headless:=$(HEADLESS) record_mcap:=$(RECORD_MCAP)

clean:
	rm -rf $(RUNTIME_DIR)/ws_build $(RUNTIME_DIR)/logs/*
