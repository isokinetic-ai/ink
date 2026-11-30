# Thin wrapper around SwiftPM.
CONFIG ?= release

.PHONY: all ink ink-server clean
all: ink ink-server

ink:
	swift build -c $(CONFIG) --product ink
	@echo "built .build/$(CONFIG)/ink"

ink-server:
	swift build -c $(CONFIG) --product ink-server
	@echo "built .build/$(CONFIG)/ink-server"

clean:
	rm -rf .build
