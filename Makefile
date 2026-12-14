HIPCC ?= hipcc
GPU_ARCH ?= gfx1151
HIPFLAGS = -O3 -std=c++17 --offload-arch=$(GPU_ARCH) -Wall -Wno-unused-result
LDFLAGS  = -lhipfft

all: build/keeler_sim build/test_physics

build:
	mkdir -p build

build/keeler_sim: src/main.hip src/sim_types.hpp src/spatial_grid.hpp src/collisions.hpp src/pppm_gravity.hpp src/shearing_box.hpp src/diagnostics.hpp src/upstream_inflow.hpp | build
	$(HIPCC) $(HIPFLAGS) src/main.hip $(LDFLAGS) -o $@

build/test_physics: tests/test_physics.hip src/sim_types.hpp src/spatial_grid.hpp src/collisions.hpp src/pppm_gravity.hpp src/shearing_box.hpp src/upstream_inflow.hpp | build
	$(HIPCC) $(HIPFLAGS) tests/test_physics.hip $(LDFLAGS) -o $@

test: build/test_physics
	./build/test_physics

clean:
	rm -rf build

.PHONY: all test clean
