# Thin wrapper around SwiftPM.
CONFIG ?= release

.PHONY: all ink ink-server ink-tool clean
all: ink-python ink-server ink-tool

ink:
	swift build -c $(CONFIG) --product ink
	@echo "built .build/$(CONFIG)/ink"

ink-server:
	swift build -c $(CONFIG) --product ink-server
	@echo "built .build/$(CONFIG)/ink-server"

ink-tool:
	swift build -c $(CONFIG) --product ink-tool
	@echo "built .build/$(CONFIG)/ink-tool"

clean:
	rm -rf .build

.PHONY: ink-python
ink-python: ink
	bash tools/package_python.sh $(CONFIG)
