# Thin wrapper around SwiftPM.
CONFIG ?= release

.PHONY: all ink clean
all: ink

ink:
	swift build -c $(CONFIG) --product ink
	@echo "built .build/$(CONFIG)/ink"

clean:
	rm -rf .build
