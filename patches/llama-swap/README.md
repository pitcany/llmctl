# llama-swap patch

Apply `v278.patch` to upstream commit `c86d9139654b011f94b0118ac147a3aa21d4d6a6` (v278). From that checkout, run:

```sh
test "$(git rev-parse HEAD)" = c86d9139654b011f94b0118ac147a3aa21d4d6a6
git apply --check /path/to/llmctl/patches/llama-swap/v278.patch
git apply /path/to/llmctl/patches/llama-swap/v278.patch
go test -race ./internal/router/...
```

The patch has two parts.

1. Compatibility fix in `internal/router/base.go`. A planned eviction that fails, or that leaves a victim in a state other than stopped, aborts the target start.
2. Protected actuator. `llama-swap -llmctl-manifest /absolute/manifest.json` starts an isolated Linux actuator for one dedicated envelope. It is the native side of the `llmctl lease` commands. Read `docs/kb/guides/operations/protected-llmctl.md` in the patched tree and `docs/LEASE-AND-RECOVERY-CONTRACT.md` in this repository.

Without `-llmctl-manifest` the binary behaves like v278 with the eviction fix. The protected actuator accepts only direct, pinned `llama-server` GGUF recipes in transient systemd user services. It refuses to start on macOS. It does not certify GPU placement. Check section 7 of the contract before you use it for real workloads.

Build the actuator from the patched checkout:

```sh
CGO_ENABLED=0 go build -trimpath -o llama-swap-protected .
```

CI applies the patch to clean v278, runs `go test -race ./internal/router/...` and builds the binary.
