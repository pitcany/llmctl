# llama-swap patch

Apply `v278.patch` to upstream commit `c86d9139654b011f94b0118ac147a3aa21d4d6a6` (v278). From that checkout, run:

```sh
test "$(git rev-parse HEAD)" = c86d9139654b011f94b0118ac147a3aa21d4d6a6
git apply --check /path/to/llmctl/patches/llama-swap/v278.patch
git apply /path/to/llmctl/patches/llama-swap/v278.patch
go test -race ./internal/router/...
```

A planned eviction that fails or leaves the victim in a non-stopped process state aborts the target start. This patch alone does not implement the protected transaction protocol. Keep the deployed compatibility scheduler until the lease and recovery acceptance tests pass.
