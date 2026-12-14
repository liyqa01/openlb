# Isolated verification builds; config.mk and prior research binaries are untouched.
PYTHON ?= python3
PORTABLE_BUILD ?= $(abspath build/upstream)
PORTABLE_OUTPUT ?= $(abspath build/upstream-results)

.PHONY: all build check integration parameters example mpi-example performance safety
all: build
build:
	$(PYTHON) build_portable.py --output $(PORTABLE_BUILD) --target all

check: build
	$(PYTHON) compile_checks.py --output $(PORTABLE_OUTPUT)/compile-api
	$(PYTHON) verify.py --binary-dir $(PORTABLE_BUILD) --output $(PORTABLE_OUTPUT)/local
	$(PYTHON) independent.py --binary-dir $(PORTABLE_BUILD) --configuration debug --output $(PORTABLE_OUTPUT)/independent-o0
	$(PYTHON) independent.py --binary-dir $(PORTABLE_BUILD) --configuration optimized --output $(PORTABLE_OUTPUT)/independent-o3

integration:
	$(PYTHON) integration_portable.py --configuration optimized --output-dir $(PORTABLE_OUTPUT)/integration

parameters:
	$(PYTHON) test_parameters.py --configuration release --output $(PORTABLE_OUTPUT)/parameters

example:
	$(PYTHON) build_portable.py --target example --output $(PORTABLE_BUILD)/example

mpi-example:
	$(PYTHON) build_portable.py --target example --mpi --output $(PORTABLE_BUILD)/example-mpi

safety:
	$(PYTHON) safety.py --mpi --kf3 --output $(PORTABLE_OUTPUT)/safety

# performance.cpp is a short arithmetic benchmark, not a long CFD job.
performance:
	@printf '%s\n' 'See README.md for isolated before/after timing instructions.'
